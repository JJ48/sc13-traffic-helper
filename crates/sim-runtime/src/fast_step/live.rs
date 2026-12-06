//! The live front ends (x86 Windows): five naked entry detours, the Rust
//! slow paths they call, the trampolines they jump to, and the frame-scope
//! calls of the slot-8 / slot-37 hooks.
//!
//! Register and stack rules ([V] listings of 2026-12-03):
//!
//! - every pass-through jumps to the trampoline with `esp` as on entry and
//!   `ecx` / `edx` as on entry (the find and `operator[]` pass-throughs may
//!   change `eax`, which both originals overwrite in their first
//!   instruction; the erase, clear and curve pass-throughs keep `eax` too);
//! - the find hit returns exactly the original's found state: `*out =
//!   {node, &bucket}`, `eax = out`, `edx = node`, `ecx = &bucket`, `ret 8`;
//! - the `operator[]` hit returns `eax = node + 4`, `ret 4` (no SEH frame);
//! - the curve hit and slow path return `eax = entry_esp - 0xc`, `ecx =
//!   bez`, `edx` and `xmm7` as on entry, the x87 stack untouched (the hit
//!   never runs the relocated `fldz`), `ret 8`; the `on` hit path of
//!   `dest` (§36.22) and `content_big` (§36.24) is hand-written and
//!   call-free and uses only `xmm0..xmm5`, which the original clobbers
//!   too, and `eax`, `ecx`, `edx`, `esi`, `edi` (the last three restored);
//! - the slow paths save `xmm0..xmm7` (find, `operator[]`) or `xmm7`
//!   (curve) around the Rust call, so Rust code never changes a vector
//!   register the original keeps.

use core::mem::offset_of;
use core::sync::atomic::{AtomicPtr, AtomicU32, Ordering};

use super::{
    AGENT, AGENT_FACTS, AGENT_KEYS, AgentCell, AgentMemo, AgentSlot, CURVE, CURVE_BIG_SETS,
    CURVE_BIG_WAYS, CURVE_CSR_TAG, CURVE_DEST_MUL, CURVE_FACTS, CURVE_HASH_MUL, CURVE_HASH_ROT,
    CURVE_HASH_SEED_A, CURVE_HASH_SEED_B, CURVE_IN_WORDS, CURVE_OUT_WORDS, CURVE_SETS,
    CURVE_VICTIMS, CURVE_WAYS, CurveCell, CurveIndex, CurveMemo, CurveSlot, FP_WATCH, FastIdent,
    FastMode, FpSite, IDENT, curve_args_unusable, scope,
};

/// A cell that is never tripped (the default target of [`KILL_CELL`]).
static NEVER_TRIPPED: AtomicU32 = AtomicU32::new(0);
/// The kill switch's reason word, as the front ends read it (`!= 0` =
/// tripped). Bound to `crate::runtime::KILL` at install; the x86 tests
/// point it at their own cell.
pub static KILL_CELL: AtomicPtr<AtomicU32> =
    AtomicPtr::new(&NEVER_TRIPPED as *const AtomicU32 as *mut AtomicU32);

/// Trampoline of the find `0x7232d0` (8 relocated bytes + `E9` to `+8`).
/// Written before the detour is installed and never cleared.
pub static FIND_TRAMP: AtomicU32 = AtomicU32::new(0);
/// Trampoline of `operator[]` `0x728e30`.
pub static INDEX_TRAMP: AtomicU32 = AtomicU32::new(0);
/// Trampoline of the erase `0x726460` (7 relocated bytes + `E9` to `+7`).
pub static ERASE_TRAMP: AtomicU32 = AtomicU32::new(0);
/// Trampoline of the clear `0x725950` (7 relocated bytes + `E9` to `+7`).
pub static CLEAR_TRAMP: AtomicU32 = AtomicU32::new(0);
/// Trampoline of the curve table `0x6c68e0`.
pub static CURVE_TRAMP: AtomicU32 = AtomicU32::new(0);

/// Binds the kill switch's reason word.
pub fn bind_kill(cell: &'static AtomicU32) {
    KILL_CELL.store(core::ptr::from_ref(cell).cast_mut(), Ordering::Release);
}

/// `true` if the bound kill switch is tripped.
#[must_use]
pub fn kill_tripped() -> bool {
    let p = KILL_CELL.load(Ordering::Acquire);
    // SAFETY: always a pointer to a `'static` cell (initial value or
    // `bind_kill`).
    unsafe { &*p }.load(Ordering::Acquire) != 0
}

/// The TEB thread id (`fs:[0x24]`), as the front ends compare it.
#[must_use]
pub fn current_tid() -> u32 {
    let t: u32;
    // SAFETY: reads the current thread's TEB (always mapped on Win32 x86).
    unsafe {
        core::arch::asm!(
            "mov {t}, dword ptr fs:[0x24]",
            t = out(reg) t,
            options(nostack, readonly, preserves_flags)
        );
    }
    t
}

/// MXCSR now (a control-register store; changes nothing).
#[must_use]
pub fn read_mxcsr() -> u32 {
    let mut v: u32 = 0;
    // SAFETY: `stmxcsr` writes 4 bytes to `v`.
    unsafe {
        core::arch::asm!(
            "stmxcsr dword ptr [{p}]",
            p = in(reg) &raw mut v,
            options(nostack, preserves_flags)
        );
    }
    v
}

/// The x87 stack top (status word bits 11..13; `fnstsw` changes nothing).
#[must_use]
pub fn x87_top() -> u32 {
    let sw: u16;
    // SAFETY: `fnstsw ax` (no-wait form) only reads the status word.
    unsafe {
        core::arch::asm!(
            "fnstsw ax",
            out("ax") sw,
            options(nomem, nostack, preserves_flags)
        );
    }
    (u32::from(sw) >> 11) & 7
}

// Offsets the front ends address the statics by.
const ACTIVE: usize = offset_of!(AgentMemo, active);
const GEN: usize = offset_of!(AgentMemo, epoch);
const SAVED_B: usize = offset_of!(AgentMemo, buckets);
const SAVED_C: usize = offset_of!(AgentMemo, count);
const POISON: usize = offset_of!(AgentMemo, poison);
const TABLE: usize = offset_of!(AgentMemo, table);
const S_NODE: usize = TABLE + offset_of!(AgentSlot, node);
const S_BUCKET: usize = TABLE + offset_of!(AgentSlot, bucket);
const S_GEN: usize = TABLE + offset_of!(AgentSlot, epoch);
const fn acell(c: AgentCell) -> usize {
    offset_of!(AgentMemo, cells) + 4 * c as usize
}
const C_ACTIVE: usize = offset_of!(CurveMemo, active);
const C_INDEX: usize = offset_of!(CurveMemo, index);
const C_EPOCH: usize = offset_of!(CurveMemo, epoch);
const C_CSR: usize = offset_of!(CurveMemo, mxcsr);
const C_VICTIM: usize = offset_of!(CurveMemo, victim);
const C_SLOTS: usize = offset_of!(CurveMemo, slots);
const SLOT: usize = size_of::<CurveSlot>();
const SLOT_VAL: usize = offset_of!(CurveSlot, val);
const SLOT_EPOCH: usize = offset_of!(CurveSlot, epoch);
const fn ccell(c: CurveCell) -> usize {
    offset_of!(CurveMemo, cells) + 4 * c as usize
}
// The hit path: four unrolled ways, 32-aligned slots (aligned 16-byte
// loads of the key at +0/+16/+32 and the value at +48/+64), the key and
// value layout of `CurveSlot`, the way cells contiguous.
const _: () = assert!(CURVE_WAYS == 4 && SLOT == 96 && C_SLOTS == 0);
const _: () = assert!(align_of::<CurveMemo>() >= 32 && align_of::<CurveSlot>() >= 32);
const _: () = assert!(SLOT_VAL == 48 && SLOT_EPOCH == 88);
const _: () = assert!(CURVE_IN_WORDS * 4 == 48 && CURVE_OUT_WORDS * 4 == 40);
const _: () = assert!(CURVE_SETS == 1 << 12);
const _: () = assert!(CurveIndex::Dest as u32 == 0 && FastMode::On as u32 == 1);
// `content_big` shares the four unrolled ways, the slot layout and the
// pointer array (indexed by the set, `edi`).
const _: () = assert!(CURVE_BIG_WAYS == CURVE_WAYS && CURVE_BIG_SETS <= CURVE_VICTIMS);
const _: () = assert!(CURVE_SETS <= CURVE_VICTIMS);
const ID_MAP: usize = offset_of!(FastIdent, car_map);
const ID_TID: usize = offset_of!(FastIdent, main_tid);

const _: () = assert!(TABLE == 0 && size_of::<AgentSlot>() == 16);
const _: () = assert!(AGENT_KEYS.is_power_of_two());

/// The find `0x7232d0` / its trampoline: `__thiscall(map; iter* out,
/// const u32* key)`, `ret 8`, `eax = out`.
pub type FindFn = unsafe extern "thiscall" fn(map: u32, out: u32, key: u32) -> u32;
/// `operator[]` `0x728e30` / its trampoline: `__thiscall(map; const u32*
/// key)`, `ret 4`, `eax = node + 4`.
pub type IndexFn = unsafe extern "thiscall" fn(map: u32, key: u32) -> u32;
/// The curve table `0x6c68e0` / its trampoline: `(const f32* bez, f32*
/// out)`, callee pops 8.
pub type CurveFn = unsafe extern "stdcall" fn(bez: u32, out: u32) -> u32;

/// Entry detour of the find `0x7232d0`.
///
/// Passes through (tail jump to [`FIND_TRAMP`], `esp` / `ecx` / `edx`
/// as on entry) unless the memo is active, the kill switch clear, `ecx`
/// the car map and the thread the main thread. `verify` goes to
/// [`find_slow`]. `on`: with the saved map words equal, the key in range,
/// a current-generation entry and `[node] == key`, writes the entry and
/// returns as the original's found path (no call); otherwise
/// [`find_slow`].
///
/// # Safety
/// Never called from Rust except by the x86 tests: only its address is
/// written into the game's code, entered with `0x7232d0`'s frame.
#[unsafe(naked)]
pub unsafe extern "C" fn find_detour() {
    core::arch::naked_asm!(
        "cmp dword ptr [{m} + {active}], 0",
        "je 7f",
        "mov eax, dword ptr [{kill}]",
        "cmp dword ptr [eax], 0",
        "jne 7f",
        "cmp ecx, dword ptr [{id} + {idmap}]",
        "jne 8f",
        "mov eax, dword ptr fs:[0x24]",
        "cmp eax, dword ptr [{id} + {idtid}]",
        "jne 9f",
        "cmp dword ptr [{m} + {active}], {on}",
        "jne 5f",
        "mov eax, dword ptr [ecx + {mb}]",
        "cmp eax, dword ptr [{m} + {sb}]",
        "jne 5f",
        "mov eax, dword ptr [ecx + {mc}]",
        "cmp eax, dword ptr [{m} + {sc}]",
        "jne 5f",
        "mov edx, dword ptr [esp + 8]",
        "mov edx, dword ptr [edx]",
        "cmp edx, {keys}",
        "jae 6f",
        "mov eax, edx",
        "shl eax, 4",
        "mov ecx, dword ptr [{m} + eax + {sgen}]",
        "cmp ecx, dword ptr [{m} + {epoch}]",
        "jne 4f",
        "mov ecx, dword ptr [{m} + eax + {snode}]",
        "cmp edx, dword ptr [ecx + {nkey}]",
        "jne 3f",
        "mov edx, ecx",
        "mov ecx, dword ptr [{m} + eax + {sbucket}]",
        "mov eax, dword ptr [esp + 4]",
        "mov dword ptr [eax], edx",
        "mov dword ptr [eax + 4], ecx",
        "inc dword ptr [{m} + {c_hit}]",
        "ret {pop}",
        // `[node] != key`: counted, then the slow path compares.
        "3:",
        "inc dword ptr [{m} + {c_insane}]",
        "4:",
        "mov ecx, dword ptr [{id} + {idmap}]",
        "5:",
        "sub esp, 128",
        "movdqu xmmword ptr [esp], xmm0",
        "movdqu xmmword ptr [esp + 16], xmm1",
        "movdqu xmmword ptr [esp + 32], xmm2",
        "movdqu xmmword ptr [esp + 48], xmm3",
        "movdqu xmmword ptr [esp + 64], xmm4",
        "movdqu xmmword ptr [esp + 80], xmm5",
        "movdqu xmmword ptr [esp + 96], xmm6",
        "movdqu xmmword ptr [esp + 112], xmm7",
        "push dword ptr [esp + 136]",
        "push dword ptr [esp + 136]",
        "call {slow}",
        "movdqu xmm0, xmmword ptr [esp]",
        "movdqu xmm1, xmmword ptr [esp + 16]",
        "movdqu xmm2, xmmword ptr [esp + 32]",
        "movdqu xmm3, xmmword ptr [esp + 48]",
        "movdqu xmm4, xmmword ptr [esp + 64]",
        "movdqu xmm5, xmmword ptr [esp + 80]",
        "movdqu xmm6, xmmword ptr [esp + 96]",
        "movdqu xmm7, xmmword ptr [esp + 112]",
        "add esp, 128",
        "ret {pop}",
        "6:",
        "inc dword ptr [{m} + {c_range}]",
        "jmp dword ptr [{tramp}]",
        "7:",
        "lock inc dword ptr [{m} + {c_inactive}]",
        "jmp dword ptr [{tramp}]",
        "8:",
        "lock inc dword ptr [{m} + {c_other}]",
        "jmp dword ptr [{tramp}]",
        "9:",
        "lock inc dword ptr [{m} + {c_thread}]",
        "jmp dword ptr [{tramp}]",
        m = sym AGENT,
        id = sym IDENT,
        kill = sym KILL_CELL,
        tramp = sym FIND_TRAMP,
        slow = sym find_slow,
        active = const ACTIVE,
        epoch = const GEN,
        sb = const SAVED_B,
        sc = const SAVED_C,
        sgen = const S_GEN,
        snode = const S_NODE,
        sbucket = const S_BUCKET,
        idmap = const ID_MAP,
        idtid = const ID_TID,
        on = const FastMode::On as u32,
        mb = const AGENT_FACTS.buckets_offset,
        mc = const AGENT_FACTS.count_offset,
        nkey = const AGENT_FACTS.node_key_offset,
        keys = const AGENT_KEYS,
        pop = const AGENT_FACTS.find_stack_bytes,
        c_hit = const acell(AgentCell::FindHit),
        c_insane = const acell(AgentCell::FindInsane),
        c_range = const acell(AgentCell::FindRange),
        c_inactive = const acell(AgentCell::FindInactive),
        c_other = const acell(AgentCell::FindOtherMap),
        c_thread = const acell(AgentCell::FindThread),
    )
}

/// Entry detour of `operator[]` `0x728e30`: as [`find_detour`], but a hit
/// returns `eax = node + 4` with `ret 4` (the original's SEH frame and
/// 0x3c0-byte locals are skipped), a miss jumps to the trampoline (the
/// original's own find call fills the table), and `verify` goes to
/// [`index_slow`].
///
/// # Safety
/// As [`find_detour`], with `0x728e30`'s frame.
#[unsafe(naked)]
pub unsafe extern "C" fn index_detour() {
    core::arch::naked_asm!(
        "cmp dword ptr [{m} + {active}], 0",
        "je 7f",
        "mov eax, dword ptr [{kill}]",
        "cmp dword ptr [eax], 0",
        "jne 7f",
        "cmp ecx, dword ptr [{id} + {idmap}]",
        "jne 8f",
        "mov eax, dword ptr fs:[0x24]",
        "cmp eax, dword ptr [{id} + {idtid}]",
        "jne 9f",
        "cmp dword ptr [{m} + {active}], {on}",
        "jne 5f",
        "mov eax, dword ptr [ecx + {mb}]",
        "cmp eax, dword ptr [{m} + {sb}]",
        "jne 4f",
        "mov eax, dword ptr [ecx + {mc}]",
        "cmp eax, dword ptr [{m} + {sc}]",
        "jne 4f",
        "mov edx, dword ptr [esp + 4]",
        "mov edx, dword ptr [edx]",
        "cmp edx, {keys}",
        "jae 6f",
        "mov eax, edx",
        "shl eax, 4",
        "mov ecx, dword ptr [{m} + eax + {sgen}]",
        "cmp ecx, dword ptr [{m} + {epoch}]",
        "jne 2f",
        "mov eax, dword ptr [{m} + eax + {snode}]",
        "cmp edx, dword ptr [eax + {nkey}]",
        "jne 3f",
        "add eax, {nval}",
        "mov ecx, dword ptr [{id} + {idmap}]",
        "inc dword ptr [{m} + {c_hit}]",
        "ret {pop}",
        "3:",
        "inc dword ptr [{m} + {c_insane}]",
        "2:",
        "mov ecx, dword ptr [{id} + {idmap}]",
        "4:",
        "inc dword ptr [{m} + {c_miss}]",
        "jmp dword ptr [{tramp}]",
        "5:",
        "sub esp, 128",
        "movdqu xmmword ptr [esp], xmm0",
        "movdqu xmmword ptr [esp + 16], xmm1",
        "movdqu xmmword ptr [esp + 32], xmm2",
        "movdqu xmmword ptr [esp + 48], xmm3",
        "movdqu xmmword ptr [esp + 64], xmm4",
        "movdqu xmmword ptr [esp + 80], xmm5",
        "movdqu xmmword ptr [esp + 96], xmm6",
        "movdqu xmmword ptr [esp + 112], xmm7",
        "push dword ptr [esp + 132]",
        "call {slow}",
        "movdqu xmm0, xmmword ptr [esp]",
        "movdqu xmm1, xmmword ptr [esp + 16]",
        "movdqu xmm2, xmmword ptr [esp + 32]",
        "movdqu xmm3, xmmword ptr [esp + 48]",
        "movdqu xmm4, xmmword ptr [esp + 64]",
        "movdqu xmm5, xmmword ptr [esp + 80]",
        "movdqu xmm6, xmmword ptr [esp + 96]",
        "movdqu xmm7, xmmword ptr [esp + 112]",
        "add esp, 128",
        "ret {pop}",
        "6:",
        "inc dword ptr [{m} + {c_range}]",
        "jmp dword ptr [{tramp}]",
        "7:",
        "lock inc dword ptr [{m} + {c_inactive}]",
        "jmp dword ptr [{tramp}]",
        "8:",
        "lock inc dword ptr [{m} + {c_other}]",
        "jmp dword ptr [{tramp}]",
        "9:",
        "lock inc dword ptr [{m} + {c_thread}]",
        "jmp dword ptr [{tramp}]",
        m = sym AGENT,
        id = sym IDENT,
        kill = sym KILL_CELL,
        tramp = sym INDEX_TRAMP,
        slow = sym index_slow,
        active = const ACTIVE,
        epoch = const GEN,
        sb = const SAVED_B,
        sc = const SAVED_C,
        sgen = const S_GEN,
        snode = const S_NODE,
        idmap = const ID_MAP,
        idtid = const ID_TID,
        on = const FastMode::On as u32,
        mb = const AGENT_FACTS.buckets_offset,
        mc = const AGENT_FACTS.count_offset,
        nkey = const AGENT_FACTS.node_key_offset,
        nval = const AGENT_FACTS.node_value_offset,
        keys = const AGENT_KEYS,
        pop = const AGENT_FACTS.index_stack_bytes,
        c_hit = const acell(AgentCell::IndexHit),
        c_miss = const acell(AgentCell::IndexMiss),
        c_insane = const acell(AgentCell::IndexInsane),
        c_range = const acell(AgentCell::IndexRange),
        c_inactive = const acell(AgentCell::IndexInactive),
        c_other = const acell(AgentCell::IndexOtherMap),
        c_thread = const acell(AgentCell::IndexThread),
    )
}

/// Entry detour of the erase `0x726460` (`__thiscall(map; const u32*
/// key)`, `ret 4`). Always a tail jump to [`ERASE_TRAMP`] with every
/// register and the stack as on entry. Before it, when `ecx` is the car
/// map: on the main thread the key's entry is emptied; on another thread
/// the memo goes inactive, the table is flushed and poisoned (the next
/// cartraffic frame flushes again before it activates). Runs whatever the
/// kill switch and the mode: it only keeps our table true.
///
/// # Safety
/// As [`find_detour`], with `0x726460`'s frame.
#[unsafe(naked)]
pub unsafe extern "C" fn erase_detour() {
    core::arch::naked_asm!(
        "lock inc dword ptr [{m} + {c_calls}]",
        "cmp ecx, dword ptr [{id} + {idmap}]",
        "jne 9f",
        "push eax",
        "lock inc dword ptr [{m} + {c_car}]",
        "mov eax, dword ptr fs:[0x24]",
        "cmp eax, dword ptr [{id} + {idtid}]",
        "jne 8f",
        "mov eax, dword ptr [esp + 8]",
        "mov eax, dword ptr [eax]",
        "cmp eax, {keys}",
        "jae 7f",
        "shl eax, 4",
        "mov dword ptr [{m} + eax + {sgen}], 0",
        "7:",
        "pop eax",
        "9:",
        "jmp dword ptr [{tramp}]",
        "8:",
        "mov dword ptr [{m} + {active}], 0",
        "lock inc dword ptr [{m} + {epoch}]",
        "mov dword ptr [{m} + {poison}], 1",
        "lock inc dword ptr [{m} + {c_foreign}]",
        "pop eax",
        "jmp dword ptr [{tramp}]",
        m = sym AGENT,
        id = sym IDENT,
        tramp = sym ERASE_TRAMP,
        active = const ACTIVE,
        epoch = const GEN,
        poison = const POISON,
        sgen = const S_GEN,
        idmap = const ID_MAP,
        idtid = const ID_TID,
        keys = const AGENT_KEYS,
        c_calls = const acell(AgentCell::EraseCalls),
        c_car = const acell(AgentCell::EraseCar),
        c_foreign = const acell(AgentCell::EraseForeign),
    )
}

/// Entry detour of the clear `DoFreeNodes(buckets, count)` `0x725950`
/// (`ret 8`; `ecx` not read, but every caller loads the map into it).
/// Always a tail jump to [`CLEAR_TRAMP`] with every register and the stack
/// as on entry. Before it, when `ecx` is the car map or `[esp + 4]` the
/// saved bucket array: on the main thread every entry is invalidated
/// (generation + 1) and the saved map words are forgotten; on another
/// thread as [`erase_detour`].
///
/// # Safety
/// As [`find_detour`], with `0x725950`'s frame.
#[unsafe(naked)]
pub unsafe extern "C" fn clear_detour() {
    core::arch::naked_asm!(
        "lock inc dword ptr [{m} + {c_calls}]",
        "push eax",
        "mov eax, dword ptr [{id} + {idmap}]",
        "test eax, eax",
        "jz 9f",
        "cmp ecx, eax",
        "je 2f",
        "mov eax, dword ptr [esp + 8]",
        "test eax, eax",
        "jz 9f",
        "cmp eax, dword ptr [{m} + {sb}]",
        "jne 9f",
        "2:",
        "lock inc dword ptr [{m} + {c_car}]",
        "mov eax, dword ptr fs:[0x24]",
        "cmp eax, dword ptr [{id} + {idtid}]",
        "jne 8f",
        "lock inc dword ptr [{m} + {epoch}]",
        "mov dword ptr [{m} + {sb}], 0",
        "mov dword ptr [{m} + {sc}], 0",
        "9:",
        "pop eax",
        "jmp dword ptr [{tramp}]",
        "8:",
        "mov dword ptr [{m} + {active}], 0",
        "lock inc dword ptr [{m} + {epoch}]",
        "mov dword ptr [{m} + {poison}], 1",
        "lock inc dword ptr [{m} + {c_foreign}]",
        "pop eax",
        "jmp dword ptr [{tramp}]",
        m = sym AGENT,
        id = sym IDENT,
        tramp = sym CLEAR_TRAMP,
        active = const ACTIVE,
        epoch = const GEN,
        poison = const POISON,
        sb = const SAVED_B,
        sc = const SAVED_C,
        idmap = const ID_MAP,
        idtid = const ID_TID,
        c_calls = const acell(AgentCell::ClearCalls),
        c_car = const acell(AgentCell::ClearCar),
        c_foreign = const acell(AgentCell::ClearForeign),
    )
}

/// Entry detour of the curve table `0x6c68e0` (`(bez, out)`, `ret 8`).
/// Passes through (tail jump to [`CURVE_TRAMP`], every register as on
/// entry) unless the memo is active, the kill switch clear and the thread
/// the main thread.
///
/// `on` with [`CurveIndex::Dest`] (§36.22) or [`CurveIndex::ContentBig`]
/// (§36.24) first tries the hand-written hit path, with no call: the
/// tagged MXCSR control bits equal the ones the entries were computed
/// under, both pointers at or above 64 KiB and the two ranges apart (a
/// wrapping test, a superset of [`curve_args_unusable`]), the set (`dest`:
/// `((out >> 2) * M) >> 20`; `content_big`: the text of
/// `curve_big_hash_asm!`, the same as [`super::curve_big_set`]), and in
/// one of its 4 ways a current-generation entry whose 48 key bytes equal
/// `bez`'s (three 16-byte `pcmpeqd`). Any other index word (`content`, or
/// an unknown one) goes to the Rust body. A hit copies the 40 bytes to
/// `out`, moves the set's replacement pointer off the way, counts the hit
/// and its way and returns as the original does. Anything else restores `edx`, `esi`,
/// `edi` and goes to [`curve_body`], which answers (`content` / slow
/// hit) or runs the original (miss, `verify`). The front end then returns
/// as the original does: `eax = entry_esp - 0xc`, `ecx = bez`, `edx` and
/// `xmm7` kept.
///
/// # Safety
/// As [`find_detour`], with `0x6c68e0`'s frame.
#[unsafe(naked)]
pub unsafe extern "C" fn curve_detour() {
    core::arch::naked_asm!(
        "cmp dword ptr [{c} + {active}], 0",
        "je 7f",
        "push eax",
        "mov eax, dword ptr [{kill}]",
        "cmp dword ptr [eax], 0",
        "jne 6f",
        "mov eax, dword ptr fs:[0x24]",
        "cmp eax, dword ptr [{id} + {idtid}]",
        "jne 5f",
        "pop eax",
        // The hit path: `on`, destination or big content index.
        "cmp dword ptr [{c} + {active}], {on}",
        "jne 4f",
        "cmp dword ptr [{c} + {index}], {content}",
        "je 4f",
        "push edx",
        "push esi",
        "push edi",
        // [esp] edi, +4 esi, +8 edx, +12 ret, +16 bez, +20 out.
        "sub esp, 4",
        "stmxcsr dword ptr [esp]",
        "pop eax",
        "and eax, {csr_mask}",
        "or eax, {csr_tag}",
        "cmp eax, dword ptr [{c} + {csr}]",
        "jne 3f",
        "mov ecx, dword ptr [esp + 16]",
        "mov edx, dword ptr [esp + 20]",
        "cmp ecx, 0x10000",
        "jb 3f",
        "cmp edx, 0x10000",
        "jb 3f",
        "mov eax, ecx",
        "sub eax, edx",
        "cmp eax, {out_bytes}",
        "jb 3f",
        "mov eax, edx",
        "sub eax, ecx",
        "cmp eax, {in_bytes}",
        "jb 3f",
        // The set, in `edi`: by the content (`content_big`) or by `out`
        // (`dest`); any other index word: the Rust body.
        "mov eax, dword ptr [{c} + {index}]",
        "cmp eax, {big}",
        "je 13f",
        "cmp eax, {dest}",
        "jne 3f",
        "mov edi, edx",
        "shr edi, 2",
        "imul edi, edi, {mul}",
        "shr edi, {shift}",
        "jmp 12f",
        "13:",
        curve_big_hash_asm!(),
        "12:",
        "imul esi, edi, {set_bytes}",
        "lea esi, [esi + {c}]",
        "movdqu xmm0, xmmword ptr [ecx]",
        "movdqu xmm1, xmmword ptr [ecx + 16]",
        "movdqu xmm2, xmmword ptr [ecx + 32]",
        "mov eax, dword ptr [{c} + {epoch}]",
        "test eax, eax",
        "jz 3f",
        // Way 0.
        "cmp eax, dword ptr [esi + {s_epoch}]",
        "jne 22f",
        "movdqa xmm3, xmmword ptr [esi]",
        "pcmpeqd xmm3, xmm0",
        "movdqa xmm4, xmmword ptr [esi + 16]",
        "pcmpeqd xmm4, xmm1",
        "movdqa xmm5, xmmword ptr [esi + 32]",
        "pcmpeqd xmm5, xmm2",
        "pand xmm3, xmm4",
        "pand xmm3, xmm5",
        "pmovmskb ecx, xmm3",
        "cmp ecx, 0xFFFF",
        "jne 22f",
        "xor eax, eax",
        "jmp 9f",
        // Way 1.
        "22:",
        "add esi, {slot}",
        "cmp eax, dword ptr [esi + {s_epoch}]",
        "jne 23f",
        "movdqa xmm3, xmmword ptr [esi]",
        "pcmpeqd xmm3, xmm0",
        "movdqa xmm4, xmmword ptr [esi + 16]",
        "pcmpeqd xmm4, xmm1",
        "movdqa xmm5, xmmword ptr [esi + 32]",
        "pcmpeqd xmm5, xmm2",
        "pand xmm3, xmm4",
        "pand xmm3, xmm5",
        "pmovmskb ecx, xmm3",
        "cmp ecx, 0xFFFF",
        "jne 23f",
        "mov eax, 1",
        "jmp 9f",
        // Way 2.
        "23:",
        "add esi, {slot}",
        "cmp eax, dword ptr [esi + {s_epoch}]",
        "jne 24f",
        "movdqa xmm3, xmmword ptr [esi]",
        "pcmpeqd xmm3, xmm0",
        "movdqa xmm4, xmmword ptr [esi + 16]",
        "pcmpeqd xmm4, xmm1",
        "movdqa xmm5, xmmword ptr [esi + 32]",
        "pcmpeqd xmm5, xmm2",
        "pand xmm3, xmm4",
        "pand xmm3, xmm5",
        "pmovmskb ecx, xmm3",
        "cmp ecx, 0xFFFF",
        "jne 24f",
        "mov eax, 2",
        "jmp 9f",
        // Way 3.
        "24:",
        "add esi, {slot}",
        "cmp eax, dword ptr [esi + {s_epoch}]",
        "jne 3f",
        "movdqa xmm3, xmmword ptr [esi]",
        "pcmpeqd xmm3, xmm0",
        "movdqa xmm4, xmmword ptr [esi + 16]",
        "pcmpeqd xmm4, xmm1",
        "movdqa xmm5, xmmword ptr [esi + 32]",
        "pcmpeqd xmm5, xmm2",
        "pand xmm3, xmm4",
        "pand xmm3, xmm5",
        "pmovmskb ecx, xmm3",
        "cmp ecx, 0xFFFF",
        "jne 3f",
        "mov eax, 3",
        // Hit: eax = way, esi = its slot, edi = set, edx = out.
        "9:",
        "movdqa xmm3, xmmword ptr [esi + {s_val}]",
        "movdqa xmm4, xmmword ptr [esi + {s_val} + 16]",
        "movq xmm5, qword ptr [esi + {s_val} + 32]",
        "movdqu xmmword ptr [edx], xmm3",
        "movdqu xmmword ptr [edx + 16], xmm4",
        "movq qword ptr [edx + 32], xmm5",
        "cmp dword ptr [{c} + {victim} + edi*4], eax",
        "jne 8f",
        "lea ecx, [eax + 1]",
        "and ecx, {way_mask}",
        "mov dword ptr [{c} + {victim} + edi*4], ecx",
        "8:",
        "inc dword ptr [{c} + {c_hit}]",
        "inc dword ptr [{c} + {c_way0} + eax*4]",
        "pop edi",
        "pop esi",
        "pop edx",
        "lea eax, [esp - {below}]",
        "mov ecx, dword ptr [esp + 4]",
        "ret {pop}",
        // Not a hit here: registers back, the Rust body decides.
        "3:",
        "pop edi",
        "pop esi",
        "pop edx",
        "4:",
        "push edx",
        "sub esp, 16",
        "movdqu xmmword ptr [esp], xmm7",
        "push dword ptr [esp + 28]",
        "push dword ptr [esp + 28]",
        "call {body}",
        "movdqu xmm7, xmmword ptr [esp]",
        "add esp, 16",
        "pop edx",
        "lea eax, [esp - {below}]",
        "mov ecx, dword ptr [esp + 4]",
        "ret {pop}",
        "5:",
        "pop eax",
        "lock inc dword ptr [{c} + {c_thread}]",
        "jmp dword ptr [{tramp}]",
        "6:",
        "pop eax",
        "7:",
        "lock inc dword ptr [{c} + {c_inactive}]",
        "jmp dword ptr [{tramp}]",
        c = sym CURVE,
        id = sym IDENT,
        kill = sym KILL_CELL,
        tramp = sym CURVE_TRAMP,
        body = sym curve_body,
        active = const C_ACTIVE,
        index = const C_INDEX,
        epoch = const C_EPOCH,
        csr = const C_CSR,
        victim = const C_VICTIM,
        on = const FastMode::On as u32,
        dest = const CurveIndex::Dest as u32,
        content = const CurveIndex::Content as u32,
        big = const CurveIndex::ContentBig as u32,
        csr_mask = const CURVE_FACTS.mxcsr_control_mask,
        csr_tag = const CURVE_CSR_TAG,
        out_bytes = const CURVE_OUT_WORDS * 4,
        in_bytes = const CURVE_IN_WORDS * 4,
        mul = const CURVE_DEST_MUL as i32,
        shift = const 32 - CURVE_SETS.trailing_zeros(),
        h_seed_a = const CURVE_HASH_SEED_A,
        h_seed_b = const CURVE_HASH_SEED_B,
        h_rot = const CURVE_HASH_ROT,
        h_mul = const CURVE_HASH_MUL as i32,
        h_shift = const 32 - CURVE_BIG_SETS.trailing_zeros(),
        set_bytes = const SLOT * CURVE_WAYS,
        slot = const SLOT,
        s_val = const SLOT_VAL,
        s_epoch = const SLOT_EPOCH,
        way_mask = const CURVE_WAYS - 1,
        idtid = const ID_TID,
        below = const CURVE_FACTS.eax_below_entry_esp,
        pop = const CURVE_FACTS.stack_bytes,
        c_hit = const ccell(CurveCell::Hit),
        c_way0 = const ccell(CurveCell::HitWay0),
        c_thread = const ccell(CurveCell::Thread),
        c_inactive = const ccell(CurveCell::Inactive),
    )
}

#[inline]
fn rd(a: u32) -> u32 {
    // SAFETY: every caller reads only words the original reads for the
    // same call (the key, `[map + 4]`, `[map + 8]`, `*out` it just wrote,
    // the 48 input bytes), so they are mapped.
    unsafe { core::ptr::read_unaligned(a as usize as *const u32) }
}

/// Slow path of [`find_detour`] (`verify`, a miss, changed map words, a
/// failed `[node] == key`): reads the key and the map words, runs the
/// original through the trampoline, and lets [`AgentMemo::after_find`]
/// count, compare and store. Returns the original's `eax`.
///
/// # Safety
/// Only called by [`find_detour`] with `0x7232d0`'s arguments.
unsafe extern "thiscall" fn find_slow(map: u32, out: u32, key_ptr: u32) -> u32 {
    let tramp = FIND_TRAMP.load(Ordering::Acquire);
    // SAFETY: the trampoline replays the 8 relocated bytes and jumps to
    // `0x7232d8`: exactly the original, same ABI; never freed. Written
    // before the detour went live.
    let f = unsafe { core::mem::transmute::<usize, FindFn>(tramp as usize) };
    if FastMode::from_word(AGENT.active.load(Ordering::Acquire)) == FastMode::Off {
        // A foreign-thread erase / clear switched the memo off meanwhile.
        // SAFETY: as above.
        return unsafe { f(map, out, key_ptr) };
    }
    let key = rd(key_ptr);
    let buckets = rd(map.wrapping_add(AGENT_FACTS.buckets_offset));
    let count = rd(map.wrapping_add(AGENT_FACTS.count_offset));
    let b = AGENT.before_call(key, buckets, count);
    // SAFETY: as above, the game's own arguments.
    let eax = unsafe { f(map, out, key_ptr) };
    let got = (rd(out), rd(out.wrapping_add(4)));
    AGENT.after_find(&b, map, key, buckets, count, got, eax == out);
    eax
}

/// `verify` path of [`index_detour`]: runs the original `operator[]`
/// through the trampoline and compares its `eax` with the table entry
/// seen before. Returns the original's `eax`.
///
/// # Safety
/// Only called by [`index_detour`] with `0x728e30`'s arguments.
unsafe extern "thiscall" fn index_slow(map: u32, key_ptr: u32) -> u32 {
    let tramp = INDEX_TRAMP.load(Ordering::Acquire);
    // SAFETY: the trampoline replays the 8 relocated bytes (`mov eax,
    // fs:[0]; push -1`) and jumps to `0x728e38`; never freed.
    let f = unsafe { core::mem::transmute::<usize, IndexFn>(tramp as usize) };
    if FastMode::from_word(AGENT.active.load(Ordering::Acquire)) == FastMode::Off {
        // SAFETY: as above.
        return unsafe { f(map, key_ptr) };
    }
    let key = rd(key_ptr);
    let buckets = rd(map.wrapping_add(AGENT_FACTS.buckets_offset));
    let count = rd(map.wrapping_add(AGENT_FACTS.count_offset));
    let b = AGENT.before_call(key, buckets, count);
    // SAFETY: as above, the game's own arguments.
    let eax = unsafe { f(map, key_ptr) };
    AGENT.after_index(&b, map, key, eax);
    eax
}

fn read_words<const N: usize>(a: u32) -> [u32; N] {
    let mut w = [0u32; N];
    for (i, d) in (0u32..).zip(w.iter_mut()) {
        *d = rd(a.wrapping_add(4 * i));
    }
    w
}

/// Body of [`curve_detour`] (`stdcall`, pops 8; the front end fixes up
/// `eax` / `ecx`). Reached by `verify`, by `content`, and by every `on`
/// `dest` / `content_big` call the hit path did not answer. `on` with a
/// valid entry:
/// copies the 40 cached bytes to `out` (integer moves) and returns 1,
/// without running the original.
/// Otherwise runs the original through the trampoline and lets
/// [`CurveMemo::after`] count, compare and store; returns 0. Pointers
/// that overlap or lie below 64 KiB go to the original, counted. No
/// floating-point operation: `stmxcsr` / `fnstsw` only read state.
///
/// # Safety
/// Only called by [`curve_detour`] with `0x6c68e0`'s arguments.
unsafe extern "stdcall" fn curve_body(bez: u32, out: u32) -> u32 {
    let tramp = CURVE_TRAMP.load(Ordering::Acquire);
    // SAFETY: the trampoline replays the 8 relocated bytes (`sub esp,
    // 0x20; fldz; xorps xmm0, xmm0`) and jumps to `0x6c68e8`; never freed.
    let f = unsafe { core::mem::transmute::<usize, CurveFn>(tramp as usize) };
    let mode = FastMode::from_word(CURVE.active.load(Ordering::Acquire));
    if mode == FastMode::Off || curve_args_unusable(bez, out) {
        if mode != FastMode::Off {
            CURVE.bump(CurveCell::Overlap);
        }
        // SAFETY: as above, the game's own arguments.
        unsafe { f(bez, out) };
        return 0;
    }
    let _ = CURVE.check_mxcsr(read_mxcsr());
    let key: [u32; CURVE_IN_WORDS] = read_words(bez);
    let cached = CURVE.lookup(&key, out);
    if mode == FastMode::On
        && let Some(h) = cached
    {
        for (i, x) in (0u32..).zip(h.val) {
            // SAFETY: `out` is the game's 40-byte table, which the
            // original writes in full (checked not to overlap `bez`).
            unsafe {
                core::ptr::write_unaligned(out.wrapping_add(4 * i) as usize as *mut u32, x);
            }
        }
        CURVE.on_hit(h.way);
        return 1;
    }
    let verify = mode == FastMode::Verify;
    let top0 = if verify { x87_top() } else { 0 };
    // SAFETY: as above.
    unsafe { f(bez, out) };
    let x87_moved = verify && x87_top() != top0;
    let got: [u32; CURVE_OUT_WORDS] = read_words(out);
    let input_changed = verify && read_words::<CURVE_IN_WORDS>(bez) != key;
    CURVE.after(&key, out, cached, &got, x87_moved, input_changed);
    0
}

/// The detour address of each front end.
#[must_use]
pub fn detours() -> [u32; 5] {
    let a = |f: unsafe extern "C" fn()| f as usize as u32;
    [
        a(find_detour),
        a(index_detour),
        a(erase_detour),
        a(clear_detour),
        a(curve_detour),
    ]
}

/// `true` if either memo is armed (one or two atomic loads).
#[must_use]
pub fn bound() -> bool {
    scope().bound()
}

/// Slot-8 hook, before the cartraffic original: activates the memos (see
/// [`super::FrameScope::begin`]) and, when the slot-37 hook is not
/// installed (`slot37 == false`), samples the game's FP environment for
/// the FP watch. Cheap when no memo is bound (one or two atomic loads).
pub fn frame_begin(this: u32, slot37: bool) -> bool {
    let s = scope();
    if !s.bound() {
        return false;
    }
    let began = s.begin(this, current_tid(), kill_tripped());
    if began && !slot37 {
        let (mxcsr, cw) = crate::hooks::read_fp_env();
        FP_WATCH.sample(mxcsr, cw, FpSite::DtUpdate);
    }
    began
}

/// Slot-37 stub, cartraffic plan: the FP environment read at the stub's
/// entry (before our FP guard), and the identity.
pub fn on_car_step(this: u32, fp: Option<(u32, u16)>) {
    if let Some((mxcsr, cw)) = fp {
        FP_WATCH.sample(mxcsr, cw, FpSite::Slot37);
    }
    observe(this, IDENT.car_handler.load(Ordering::Acquire));
}

/// Slot-8 hook, after the original: inactive, cells folded.
pub fn frame_end(began: bool) {
    if began {
        scope().end(true);
    }
}

/// Slot-8 hook post-tick (handler read) and slot-37 stub (cartraffic
/// plan): records the cartraffic identity.
pub fn observe(this: u32, handler: u32) {
    let s = scope();
    if s.bound() {
        let _ = s.observe(this, handler, current_tid());
    }
}

#[cfg(test)]
pub(crate) mod tests;
