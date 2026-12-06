//! The live delay-count stubs (x86 Windows), their Rust bodies and the
//! frame-scope calls of the slot-8 hook.
//!
//! Register, flag and FP rules (SPEC_COUNT §A.0, §0 fact 1, image only,
//! not yet checked live):
//!
//! - every original runs for real with its stack arguments re-pushed and
//!   `ecx` as on entry, and pops them itself; the stub returns with the
//!   same pop and the original's `eax`;
//! - `edx` is live across `0x733f53` and `0x734362` (the flags word kept
//!   in `edx` and stored after the call): **every** generic stub saves
//!   `edx` before anything of ours runs and restores it before `ret`, and
//!   hands the original the `edx` it had at entry;
//! - `ebx` / `esi` / `edi` / `ebp` are never written; EFLAGS and
//!   `xmm0..7` are dead after every site [V]; `ecx` is dead after every
//!   site but `0x733ada`, where it is live (the gate of 6c9e5b6: `0x733b2e`
//!   calls `0x720d90` with the `ecx` set before the speed update) and the
//!   stub restores it on every exit; the x87 stack is never
//!   touched by the stubs, and the bodies have no float arithmetic on it
//!   (SSE only; checked in the release listing);
//! - a pass-through (inactive, kill switch, another thread; another
//!   `this` at the two sites that check it) is a tail jump to the
//!   original: nothing of ours stays on the stack.
//!
//! Memory: the bodies read the agent and entry the game is using at that
//! very call (`esi` / `ebx` of pass C, or the call's own arguments) raw,
//! after a pointer-plausibility check (no `VirtualQuery` per car).

use core::mem::offset_of;
use core::sync::atomic::{AtomicPtr, AtomicU32, Ordering};

use super::{
    C_INACTIVE, C_OTHER_THIS, C_THREAD, CELLS_LIVE, CUR, Current, DelayCells, DelayState, FACTS,
    IDENT, RECS, Recs, Regs, SITES, STATE, Site, live_state,
};
use crate::fast_step::FastIdent;
use crate::profiles::DELAY_SITES;

/// A cell that is never tripped (the default target of [`KILL_CELL`]).
static NEVER_TRIPPED: AtomicU32 = AtomicU32::new(0);
/// The kill switch's reason word, as the stubs read it (`!= 0` =
/// tripped). Bound to `crate::runtime::KILL` at install; the x86 tests
/// point it at their own cell.
pub static KILL_CELL: AtomicPtr<AtomicU32> =
    AtomicPtr::new(&NEVER_TRIPPED as *const AtomicU32 as *mut AtomicU32);
/// The verified callee of every site ([`Site`] order), written before the
/// sites are patched and never cleared.
pub static ORIG: [AtomicU32; SITES] = [const { AtomicU32::new(0) }; SITES];
/// The verified `0x71db30` (written with [`ORIG`], never replaced): the
/// speed-update stub's pass-throughs (outside the frame, the kill switch,
/// another thread or `this`) go here, never to a callee published with
/// [`set_move_callee`].
pub static MOVE_BASE: AtomicU32 = AtomicU32::new(0);

/// The one hook point for a second feature at `0x733ada` (see
/// [`move_stub`]): replaces the callee of step 2 with `f` and returns the
/// previous value (the verified `0x71db30` after the install). `f` must
/// have the ABI of `0x71db30` (`thiscall(veh; A, rec)`, `ret 8`, `ebx` /
/// `esi` / `edi` / `ebp` kept); it may change `eax`, `ecx`, `edx`, `xmm`
/// and EFLAGS: the STUB guarantees the game its `ecx` (live after the
/// site: `0x733b2e` calls `0x720d90` with it) and the callee-saved
/// registers. After the site `eax`, `edx`, `xmm0..7` and EFLAGS are dead.
/// Publish it after the delay count is installed and before its stubs are
/// active; restore the returned value before the replacement goes away.
pub fn set_move_callee(f: u32) -> u32 {
    ORIG[Site::Move as usize].swap(f, Ordering::AcqRel)
}

/// Binds the kill switch's reason word.
pub fn bind_kill(cell: &'static AtomicU32) {
    KILL_CELL.store(core::ptr::from_ref(cell).cast_mut(), Ordering::Release);
}

/// `true` if the bound kill switch is tripped.
#[must_use]
pub fn kill_tripped() -> bool {
    let p = KILL_CELL.load(Ordering::Acquire);
    // SAFETY: always a pointer to a `'static` cell.
    unsafe { &*p }.load(Ordering::Acquire) != 0
}

const ACTIVE: usize = offset_of!(DelayState, active);
const RECORDS: usize = offset_of!(DelayState, records);
const ID_THIS: usize = offset_of!(FastIdent, car_this);
const ID_TID: usize = offset_of!(FastIdent, main_tid);
const CUR_AGENT: usize = offset_of!(Current, agent);
const CUR_TI: usize = offset_of!(Current, ti);
const OPEN: usize = offset_of!(Recs, open);
const fn cell(i: usize) -> usize {
    offset_of!(DelayCells, cells) + 4 * i
}
const fn orig(s: Site) -> usize {
    4 * s as usize
}
const fn nargs(s: Site) -> usize {
    DELAY_SITES[s as usize].stack_bytes as usize / 4
}
/// The flag bits that send a moving car to the `0x733ada` body: stop mode
/// (the snap), leader binding, stop-line binding.
const LEAN_MASK: u32 = 0x15;

/// Words of the generic frame below the return address: cookie, result,
/// `esi`, `ebx`, `edi`, `ebp`, `ecx`, `edx`.
const FRAME_WORDS: usize = 8;

/// The stub at `0x7360b7` (#6 → `0x735d90`, the pre-pass; `ecx` = veh, no
/// stack argument, `ret`): the serial body, then a tail jump to the
/// original.
///
/// ```text
/// active? kill switch clear? ecx == cartraffic? main thread?  else count, jmp [ORIG]
/// push ecx; push ecx; call serial_body@4; pop ecx
/// jmp [ORIG]                                     ; the pre-pass, for real
/// ```
///
/// # Safety
/// Never called from Rust except by the x86 tests: only its address is
/// written into the game's code, entered with `0x735d90`'s frame.
#[unsafe(naked)]
pub unsafe extern "C" fn serial_stub() {
    core::arch::naked_asm!(
        "cmp dword ptr [{st} + {active}], 0",
        "je 7f",
        "mov eax, dword ptr [{kill}]",
        "cmp dword ptr [eax], 0",
        "jne 7f",
        "cmp ecx, dword ptr [{id} + {idthis}]",
        "jne 8f",
        "mov eax, dword ptr fs:[0x24]",
        "cmp eax, dword ptr [{id} + {idtid}]",
        "jne 9f",
        "push ecx",
        "push ecx",
        "call {body}",
        "pop ecx",
        "jmp dword ptr [{orig} + {o}]",
        "7:",
        "lock inc dword ptr [{cells} + {c_inactive}]",
        "jmp dword ptr [{orig} + {o}]",
        "8:",
        "lock inc dword ptr [{cells} + {c_other}]",
        "jmp dword ptr [{orig} + {o}]",
        "9:",
        "lock inc dword ptr [{cells} + {c_thread}]",
        "jmp dword ptr [{orig} + {o}]",
        st = sym STATE,
        kill = sym KILL_CELL,
        id = sym IDENT,
        cells = sym CELLS_LIVE,
        orig = sym ORIG,
        body = sym serial_body,
        active = const ACTIVE,
        idthis = const ID_THIS,
        idtid = const ID_TID,
        o = const orig(Site::Serial),
        c_inactive = const cell(C_INACTIVE),
        c_other = const cell(C_OTHER_THIS),
        c_thread = const cell(C_THREAD),
    )
}

/// The stub at `0x733ada` (`call 0x71db30`, the speed update of pass C;
/// `ecx` = veh, arguments `(A, rec)`, `ret 8`; `esi` = A and `ebx` = the
/// entry in pass C).
///
/// **Three separate steps**, so that a second feature can share the site
/// without a second stub: (1) read `v` and `t` before the call; (2) **the
/// call**: one `call [ORIG[Site::Move]]` with `ecx` and the two arguments
/// exactly as the game passed them; (3) read the car after the call (the
/// lean test, or [`move_body`] → `Delay::on_move`). A feature that wants
/// to replace the speed update for some cars publishes its own function of
/// the same ABI (`thiscall(veh; A, rec)`, `ret 8`, `ebx` / `esi` / `edi`
/// / `ebp` kept) with [`set_move_callee`]; that function calls the
/// verified `0x71db30` (the value it replaced) for the other cars. Step 3
/// then sees whatever the replacement left in the agent, which is the
/// real result of that sub-step.
///
/// **`ecx` is live after the call** (gate of 6c9e5b6, read in the image):
/// pass C sets `ecx = veh` at `0x733ad8` and reaches `call 0x720d90`
/// (thiscall) at `0x733b2e` on the wait-bit path without reloading it.
/// The stub therefore saves `ecx` right after the scope tests and restores
/// it on every exit, whatever the callee of step 2 or the body does; a
/// pass-through is a tail jump that leaves `ecx` to the original (which
/// never writes it). After the site `eax`, `edx`, `xmm0..7` and EFLAGS are
/// dead; `ecx`, `ebx`, `esi`, `edi`, `ebp` are not.
///
/// ```text
/// active? kill switch clear? ecx == cartraffic? main thread?  else count, jmp [MOVE_BASE]
/// push ecx                                       ; kept for the game
/// mov eax,[esp+8]; push [eax+0x15c]; push [eax+0x184]  ; v and t before
/// push [esp+20] x2; call [ORIG]                  ; the speed update, for real
/// records off (micro step only) -> add esp,8; pop ecx; ret 8
/// lean: flags & 0x15 == 0, v' > 0, v > 0, ebx plausible, transIdx < 16384,
///       CUR = {A, transIdx}, state byte 0 -> push transIdx; push esp+4;
///       call lean_body@8 (§36.47 A); add esp,8; pop ecx; ret 8
/// body: push ebx; push esi; push esp+8; call move_body@12; add esp,8;
///       pop ecx; ret 8
/// ```
///
/// # Safety
/// As [`serial_stub`], at `0x733ada` with `0x71db30`'s frame.
#[unsafe(naked)]
pub unsafe extern "C" fn move_stub() {
    core::arch::naked_asm!(
        "cmp dword ptr [{st} + {active}], 0",
        "je 7f",
        "mov eax, dword ptr [{kill}]",
        "cmp dword ptr [eax], 0",
        "jne 7f",
        "cmp ecx, dword ptr [{id} + {idthis}]",
        "jne 8f",
        "mov eax, dword ptr fs:[0x24]",
        "cmp eax, dword ptr [{id} + {idtid}]",
        "jne 9f",
        "push ecx",
        "mov eax, dword ptr [esp + 8]",
        "push dword ptr [eax + {speed}]",
        "push dword ptr [eax + {stood}]",
        "push dword ptr [esp + 20]",
        "push dword ptr [esp + 20]",
        "call dword ptr [{orig} + {o}]",
        "cmp dword ptr [{st} + {records}], 0",
        "je 3f",
        "mov eax, dword ptr [esp + 16]",
        "test dword ptr [eax + {flags}], {lean}",
        "jnz 2f",
        "mov edx, dword ptr [eax + {speed}]",
        "dec edx",
        "cmp edx, 0x7f7fffff",
        "ja 2f",
        "mov edx, dword ptr [esp + 4]",
        "dec edx",
        "cmp edx, 0x7f7fffff",
        "ja 2f",
        "lea edx, [ebx - {min_ptr}]",
        "cmp edx, {ptr_span}",
        "jae 2f",
        "test bl, 3",
        "jnz 2f",
        "mov edx, dword ptr [ebx + {ti}]",
        "cmp edx, {max_idx}",
        "jae 2f",
        "mov dword ptr [{cur} + {cur_agent}], eax",
        "mov dword ptr [{cur} + {cur_ti}], edx",
        "cmp byte ptr [{recs} + edx + {open}], 0",
        "jne 2f",
        "mov eax, esp",
        "push edx",
        "push eax",
        "call {leanbody}",
        "3:",
        "add esp, 8",
        "pop ecx",
        "ret 8",
        "2:",
        "mov edx, esp",
        "push ebx",
        "push esi",
        "push edx",
        "call {body}",
        "add esp, 8",
        "pop ecx",
        "ret 8",
        "7:",
        "lock inc dword ptr [{cells} + {c_inactive}]",
        "jmp dword ptr [{base}]",
        "8:",
        "lock inc dword ptr [{cells} + {c_other}]",
        "jmp dword ptr [{base}]",
        "9:",
        "lock inc dword ptr [{cells} + {c_thread}]",
        "jmp dword ptr [{base}]",
        st = sym STATE,
        kill = sym KILL_CELL,
        id = sym IDENT,
        cells = sym CELLS_LIVE,
        orig = sym ORIG,
        base = sym MOVE_BASE,
        records = const RECORDS,
        cur = sym CUR,
        recs = sym RECS,
        body = sym move_body,
        leanbody = sym lean_body,
        active = const ACTIVE,
        idthis = const ID_THIS,
        idtid = const ID_TID,
        speed = const FACTS.speed,
        stood = const FACTS.stood,
        flags = const FACTS.flags,
        ti = const FACTS.trans_idx,
        lean = const LEAN_MASK,
        min_ptr = const super::MIN_PTR,
        ptr_span = const super::MAX_PTR - super::MIN_PTR,
        max_idx = const super::MAX_IDX,
        cur_agent = const CUR_AGENT,
        cur_ti = const CUR_TI,
        open = const OPEN,
        o = const orig(Site::Move),
        c_inactive = const cell(C_INACTIVE),
        c_other = const cell(C_OTHER_THIS),
        c_thread = const cell(C_THREAD),
    )
}

/// The generic call-through stub of one site (every site but the serial
/// and the speed update).
///
/// ```text
/// active? kill switch clear? main thread?        else count, jmp [ORIG]
/// push edx; push ecx; push ebp; push edi; push ebx; push esi; push 0; push 0
///                                                ; F: cookie, result, esi, ebx, edi, ebp, ecx, edx, ret, args
/// push esp; push SITE; call pre@8; mov [esp],eax ; the cookie
/// mov ecx,[esp+24]; mov edx,[esp+28]             ; as on entry
/// push [esp+32+4n] x n; call [ORIG]              ; the original, for real
/// mov [esp+4],eax                                ; the result
/// push esp; push SITE; call post@8               ; eax = the value to return (the original's)
/// mov edx,[esp+28]; add esp,32; ret 4n           ; edx as on entry
/// ```
macro_rules! gen_stub {
    ($(#[$m:meta])* $name:ident, $site:expr) => {
        $(#[$m])*
        ///
        /// # Safety
        /// Never called from Rust except by the x86 tests: only its address
        /// is written into the game's code, entered with the callee's
        /// frame.
        #[unsafe(naked)]
        pub unsafe extern "C" fn $name() {
            core::arch::naked_asm!(
                "cmp dword ptr [{st} + {active}], 0",
                "je 7f",
                "mov eax, dword ptr [{kill}]",
                "cmp dword ptr [eax], 0",
                "jne 7f",
                "mov eax, dword ptr fs:[0x24]",
                "cmp eax, dword ptr [{id} + {idtid}]",
                "jne 9f",
                "push edx",
                "push ecx",
                "push ebp",
                "push edi",
                "push ebx",
                "push esi",
                "push 0",
                "push 0",
                "push esp",
                "push {site}",
                "call {pre}",
                "mov dword ptr [esp], eax",
                "mov ecx, dword ptr [esp + 24]",
                "mov edx, dword ptr [esp + 28]",
                ".rept {n}",
                "push dword ptr [esp + {top}]",
                ".endr",
                "call dword ptr [{orig} + {o}]",
                "mov dword ptr [esp + 4], eax",
                "push esp",
                "push {site}",
                "call {post}",
                "mov edx, dword ptr [esp + 28]",
                "add esp, {frame}",
                "ret {pop}",
                "7:",
                "lock inc dword ptr [{cells} + {c_inactive}]",
                "jmp dword ptr [{orig} + {o}]",
                "9:",
                "lock inc dword ptr [{cells} + {c_thread}]",
                "jmp dword ptr [{orig} + {o}]",
                st = sym STATE,
                kill = sym KILL_CELL,
                id = sym IDENT,
                cells = sym CELLS_LIVE,
                orig = sym ORIG,
                pre = sym pre,
                post = sym post,
                active = const ACTIVE,
                idtid = const ID_TID,
                site = const $site as u32,
                n = const nargs($site),
                top = const 4 * FRAME_WORDS + 4 * nargs($site),
                frame = const 4 * FRAME_WORDS,
                pop = const 4 * nargs($site),
                o = const orig($site),
                c_inactive = const cell(C_INACTIVE),
                c_thread = const cell(C_THREAD),
            )
        }
    };
}

gen_stub!(
    /// `0x7343dd` → `0x6c74a0` (green test, `ret 8`).
    green_stub,
    Site::Green
);
gen_stub!(
    /// `0x73411b` → `0x6c74a0` (yield test, `ret 8`).
    yield_stub,
    Site::Yield
);
gen_stub!(
    /// `0x733f1d` → `0x72c3a0` (all-way decision, `ret 0x10`).
    allway_stub,
    Site::Allway
);
gen_stub!(
    /// `0x733fb8` → `0x6c7030` (opposing approach, `ret 8`).
    stop_noopp_stub,
    Site::StopNoOpp
);
gen_stub!(
    /// `0x73401b` → `0x72e6d0` (upstream search, `ret 0x1c`).
    stop_empty_stub,
    Site::StopEmpty
);
gen_stub!(
    /// `0x733f53` → `0x71f7f0` (release crossing test, `ret 0x10`, `edx`
    /// live).
    cross_stub,
    Site::Cross
);
gen_stub!(
    /// `0x734362` → `0x71f7f0` (right turn on red, `ret 0x10`, `edx` live).
    rtor_stub,
    Site::Rtor
);
gen_stub!(
    /// `0x733cf5` → `0x72f9c0` (merge test, `ret 0x14`).
    merge_stub,
    Site::Merge
);
gen_stub!(
    /// `0x730051` → exitClear `0x72bd10` (`ret 0x10`).
    exit_pre_stub,
    Site::ExitPre
);
gen_stub!(
    /// `0x72f9e1` → exitClear `0x72bd10` (`ret 0x10`).
    exit_turn_stub,
    Site::ExitTurn
);
gen_stub!(
    /// `0x733f0a` → exitClear `0x72bd10` (`ret 0x10`).
    exit_allway_stub,
    Site::ExitAllway
);
gen_stub!(
    /// `0x733f9b` → exitClear `0x72bd10` (`ret 0x10`).
    exit_stop_stub,
    Site::ExitStop
);
gen_stub!(
    /// `0x72bf2f` → `0x720a60` (a box car's lane, `ret 0xc`; `eax` live).
    exit_lane_stub,
    Site::ExitLane
);
gen_stub!(
    /// `0x72ade8` → box entry `0x731ec0` (`ret 0x20`; `eax` live at `0x72ade8`).
    enter0_stub,
    Site::Enter0
);
gen_stub!(
    /// `0x733f87` → box entry `0x731ec0` (`ret 0x20`; `eax` live at `0x72ade8`).
    enter1_stub,
    Site::Enter1
);
gen_stub!(
    /// `0x734396` → box entry `0x731ec0` (`ret 0x20`; `eax` live at `0x72ade8`).
    enter2_stub,
    Site::Enter2
);
gen_stub!(
    /// `0x7346c0` → box entry `0x731ec0` (`ret 0x20`; `eax` live at `0x72ade8`).
    enter3_stub,
    Site::Enter3
);
gen_stub!(
    /// `0x734769` → box entry `0x731ec0` (`ret 0x20`; `eax` live at `0x72ade8`).
    enter4_stub,
    Site::Enter4
);
gen_stub!(
    /// `0x734826` → box entry `0x731ec0` (`ret 0x20`; `eax` live at `0x72ade8`).
    enter5_stub,
    Site::Enter5
);
gen_stub!(
    /// `0x732394` → box exit `0x72e4e0` (`ret 0x18`; `eax` live): the
    /// zero-time exit.
    zero_exit_stub,
    Site::ZeroExit
);
gen_stub!(
    /// `0x734979` → box exit `0x72e4e0` (`ret 0x18`): the C' exit.
    box_exit_stub,
    Site::BoxExit
);

/// A raw read of a field of the agent or entry the game is using at this
/// call (after the bodies' pointer check).
fn rd(a: u32) -> u32 {
    // SAFETY: only called by the bodies on `plausible` pointers plus a
    // field offset: the agent / entry pass C (or the call's own
    // arguments) is using at this very call, on this thread.
    unsafe { core::ptr::read_unaligned(a as usize as *const u32) }
}

/// Reads the generic frame at `f` of `site`.
fn regs(f: u32, site: Site) -> (u32, Regs) {
    let w = |i: usize| -> u32 {
        // SAFETY: the stub's own frame (FRAME_WORDS words, the return
        // address and the call's stack arguments), on this thread.
        unsafe { core::ptr::read_unaligned((f as usize + 4 * i) as *const u32) }
    };
    let mut r = Regs {
        eax: w(1),
        esi: w(2),
        ebx: w(3),
        edi: w(4),
        ebp: w(5),
        ecx: w(6),
        args: [0; 8],
        caller: [0; 2],
    };
    for (i, a) in r.args.iter_mut().enumerate().take(nargs_of(site)) {
        *a = w(FRAME_WORDS + 1 + i);
    }
    if site == Site::ExitLane {
        // SPEC_COUNT §1.3: at the stub's entry (`esp` = the return
        // address, F + 32) the exit lane is `[esp+0x38]`, the from-link
        // `[esp+0x2c]` (the caller's `[esp+0x28]` / `[esp+0x1c]`).
        r.caller = [w(FRAME_WORDS + 0x38 / 4), w(FRAME_WORDS + 0x2c / 4)];
    }
    (w(0), r)
}

const fn nargs_of(s: Site) -> usize {
    nargs(s)
}

/// The serial stub's body (`stdcall`, pops 4): one car sub-step. No
/// allocation, lock, panic path or logging.
///
/// # Safety
/// Only called by [`serial_stub`] with the cartraffic object.
unsafe extern "stdcall" fn serial_body(veh: u32) {
    live_state().substep(rd(veh.wrapping_add(FACTS.veh_h)));
}

/// The speed-update stub's body (`stdcall`, pops 12): `f` = `[t, v, ecx,
/// ret, A, rec]` (the words the stub pushed, the saved `ecx`, its return
/// address and the call's arguments).
///
/// # Safety
/// Only called by [`move_stub`].
unsafe extern "stdcall" fn move_body(f: u32, esi: u32, ebx: u32) {
    let w = |i: usize| -> u32 {
        // SAFETY: the stub's own frame and, above its return address
        // (`f + 12`), pass C's frame, on this thread.
        unsafe { core::ptr::read_unaligned((f as usize + 4 * i) as *const u32) }
    };
    // §36.47: C's `link` / `dir` at the stub's entry `[esp+0x78]` /
    // `[esp+0x7c]` (Q16 §4.2), and the `rec` argument.
    let at = super::flow::MoveAt {
        link: w(3 + super::flow::STACK_LINK as usize / 4),
        dir: w(3 + super::flow::STACK_DIR as usize / 4),
        rec: w(5),
    };
    let _ = live_state().on_move_at(&rd, w(4), esi, ebx, w(0), w(1), &at);
    if crate::decision_census::frame_on() {
        // §36.58: the car's states, the snap, the first move, the wait
        // bits gained (count only).
        crate::decision_census::live_state().on_move_entry(&rd, w(4), ebx, w(0), w(1));
    }
}

/// The speed-update stub's lean body (`stdcall`, pops 8; §36.47 A): `f`
/// = `[t, v, ecx, ret, A, rec]` as for [`move_body`], `ti` the `transIdx`
/// the stub read. No allocation, lock, panic path or logging.
///
/// # Safety
/// Only called by [`move_stub`] on its lean path.
unsafe extern "stdcall" fn lean_body(f: u32, ti: u32) {
    let w = |i: usize| -> u32 {
        // SAFETY: the stub's own frame, on this thread.
        unsafe { core::ptr::read_unaligned((f as usize + 4 * i) as *const u32) }
    };
    live_state().on_lean(&rd, w(4), w(5), ti);
    if crate::decision_census::frame_on() {
        // §36.58: as in `move_body` (the stub checked `ti`).
        crate::decision_census::live_state().on_move(&rd, w(4), ti, w(0), w(1));
    }
}

/// The generic stubs' pre body (`stdcall`, pops 8): the cookie.
///
/// # Safety
/// Only called by a generic stub with its frame.
unsafe extern "stdcall" fn pre(site: u32, f: u32) -> u32 {
    let Some(s) = Site::from_word(site) else {
        return 0;
    };
    let (_, r) = regs(f, s);
    live_state().pre(&LiveGame, s, &r)
}

/// The live game calls of the bodies: raw reads and the dry exitClear.
struct LiveGame;

/// exitClear `0x72bd10`: `__thiscall(veh; e, A, link, dir)`, `ret 0x10`,
/// `al` (SPEC_COUNT §1.1 [V]).
type ExitClearFn = unsafe extern "thiscall" fn(u32, u32, u32, u32, u32) -> u32;

impl super::Game for LiveGame {
    fn rd(&self, a: u32) -> u32 {
        rd(a)
    }

    fn exit_clear(&self, this: u32, args: &[u32; 4]) -> u32 {
        let f = ORIG[Site::ExitPre as usize].load(Ordering::Acquire);
        if f == 0 {
            return 0;
        }
        // SAFETY: `f` is the verified callee of the exitClear sites
        // (`0x72bd10`, the same for all four, published before the sites
        // went live); `this` and the arguments are the ones the game just
        // passed to it on this thread, and the call happens after that call
        // returned (SPEC_COUNT §1.4: no stores outside its own frame).
        unsafe {
            let g = core::mem::transmute::<usize, ExitClearFn>(f as usize);
            g(this, args[0], args[1], args[2], args[3])
        }
    }
}

/// The generic stubs' post body (`stdcall`, pops 8): the value the stub
/// returns (the original's).
///
/// # Safety
/// Only called by a generic stub with its frame.
unsafe extern "stdcall" fn post(site: u32, f: u32) -> u32 {
    let Some(s) = Site::from_word(site) else {
        // SAFETY: the stub's own frame.
        return unsafe { core::ptr::read_unaligned((f as usize + 4) as *const u32) };
    };
    let (cookie, mut r) = regs(f, s);
    if crate::decision_census::frame_on() {
        return census_post(s, &mut r, cookie);
    }
    live_state().post(&LiveGame, s, &r, cookie)
}

/// The delay count's cells a census event is read from (before and after
/// the delay count's post body).
#[derive(Clone, Copy)]
struct EventCells {
    rel: [u32; super::KINDS],
    path: [u32; super::PATHS],
    entry: u32,
}

impl EventCells {
    fn read(s: Site) -> Self {
        let c = &CELLS_LIVE;
        let mut e = Self {
            rel: [0; super::KINDS],
            path: [0; super::PATHS],
            entry: 0,
        };
        match s {
            Site::Cross | Site::Rtor | Site::Merge => {
                for (k, v) in e.rel.iter_mut().enumerate() {
                    *v = c.get(super::C_REL + k);
                }
                for (p, v) in e.path.iter_mut().enumerate() {
                    *v = c.get(super::C_REL_PATH + p);
                }
            }
            Site::Enter0
            | Site::Enter1
            | Site::Enter2
            | Site::Enter3
            | Site::Enter4
            | Site::Enter5 => {
                e.entry = c.get(super::C_BOX_ENTRY + (s as usize - Site::Enter0 as usize));
            }
            _ => {}
        }
        e
    }
}

/// §36.58: the generic post with the decision census armed: the census of
/// the site's test (the original's answer), the delay count's post body,
/// then the census events the delay count recorded in it (a release by
/// kind and path, a box entry) and the box exits. Returns the delay
/// count's value: the original's `eax`, or with §36.58.11
/// `SC13_DECISION_FREEZE` at a piece after the first a forced hold (the
/// delay count's post body sees that answer, as the game does).
#[inline(never)]
fn census_post(s: Site, r: &mut Regs, cookie: u32) -> u32 {
    let cen = crate::decision_census::live_state();
    r.eax = cen.on_delay_post(&rd, s, r);
    let before = EventCells::read(s);
    let out = live_state().post(&LiveGame, s, r, cookie);
    let after = EventCells::read(s);
    match s {
        Site::Cross | Site::Rtor | Site::Merge => {
            let k = before.rel.iter().zip(after.rel).position(|(a, b)| *a != b);
            let p = before
                .path
                .iter()
                .zip(after.path)
                .position(|(a, b)| *a != b);
            if let (Some(k), Some(p)) = (k, p) {
                let (e, a) = if s == Site::Merge {
                    (r.args[0], r.args[1])
                } else {
                    (r.ebx, r.esi)
                };
                cen.release(&rd, e, a, k, p);
            }
        }
        Site::Enter0 | Site::Enter1 | Site::Enter2 | Site::Enter3 | Site::Enter4 | Site::Enter5 => {
            if after.entry != before.entry {
                let k = s as usize - Site::Enter0 as usize;
                cen.box_entry(&rd, r.args[0], r.args[1], k);
            }
        }
        Site::ZeroExit => cen.box_exit(&rd, r.args[0], r.args[1], true),
        Site::BoxExit => cen.box_exit(&rd, r.args[0], r.args[1], false),
        _ => {}
    }
    out
}

/// Every stub's address in [`Site`] order.
#[must_use]
pub fn stubs() -> [u32; SITES] {
    let f: [unsafe extern "C" fn(); SITES] = [
        serial_stub,
        green_stub,
        yield_stub,
        allway_stub,
        stop_noopp_stub,
        stop_empty_stub,
        cross_stub,
        rtor_stub,
        merge_stub,
        move_stub,
        exit_pre_stub,
        exit_turn_stub,
        exit_allway_stub,
        exit_stop_stub,
        exit_lane_stub,
        enter0_stub,
        enter1_stub,
        enter2_stub,
        enter3_stub,
        enter4_stub,
        enter5_stub,
        zero_exit_stub,
        box_exit_stub,
    ];
    f.map(|p| p as usize as u32)
}

/// `true` while armed (one atomic load).
#[must_use]
pub fn bound() -> bool {
    STATE.armed()
}

/// Slot-8 hook, before the cartraffic original. One atomic load when not
/// armed.
pub fn frame_begin(this: u32) -> bool {
    if !STATE.armed() {
        return false;
    }
    live_state().begin(this, crate::fast_step::live::current_tid(), kill_tripped())
}

/// Slot-8 hook, after the original: inactive, cells folded (only for the
/// frame that began).
pub fn frame_end(began: bool) {
    if began {
        live_state().end(true);
        // §36.42: the micro step's cells, folded with the frame whose
        // scope its callee shares.
        if crate::micro_step::installed() {
            crate::micro_step::live_state().fold();
        }
        // §36.43: likewise the late admission's.
        crate::late_admission::fold_live();
        // §36.58: the census's frame finalized and folded (one atomic
        // load when off).
        crate::decision_census::live_frame_end();
        // §36.59: the class time's cells folded (one atomic load when off).
        crate::class_time::live_frame_end();
    }
}

/// Slot-8 hook post-tick (handler read) and slot-37 stub: records the
/// cartraffic identity.
pub fn observe(this: u32, handler: u32) {
    if STATE.armed() {
        live_state().observe(this, handler, crate::fast_step::live::current_tid());
    }
}

/// Slot-37 stub, cartraffic plan.
pub fn on_car_step(this: u32) {
    observe(this, IDENT.car_handler.load(Ordering::Acquire));
}

#[cfg(test)]
pub(crate) mod tests;
