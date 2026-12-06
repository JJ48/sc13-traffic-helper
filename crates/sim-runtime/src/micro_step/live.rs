//! The live micro-step stubs (x86 Windows): the R1 callee published at
//! `0x733ada` through the delay instrument's stub, and the R2 stub at
//! `0x73452c`.
//!
//! Register rules (SPEC_MICRO_STEP §2.2, the gate of 6c9e5b6):
//!
//! - **R1** ([`move_callee`]) has `0x71db30`'s ABI (`thiscall(veh; A,
//!   rec)`, `ret 8`, `ebx` / `esi` / `edi` / `ebp` kept). It may change
//!   `eax`, `ecx`, `edx`: the delay instrument's stub saves `ecx` (live
//!   after `0x733ada`) and restores it on every exit; `eax`, `edx`,
//!   `xmm0..7` and EFLAGS are dead after the site. It is called only when
//!   the delay stub's scope tests passed (inside the cartraffic frame, the
//!   kill switch clear, `ecx` = cartraffic, the main thread); its own
//!   pass-through (mode off, a car it does not handle) is a tail jump to
//!   the verified `0x71db30` with every register as it came.
//! - **R2** ([`final_stub`], `call 0x6c6810`, `ret 0xc`, the result in
//!   `st0`): which registers are live after this call is **to be checked
//!   at the Windows gate**; the stub therefore keeps EVERY general register
//!   and EFLAGS-independent state: it saves `eax` and `edx` around its own
//!   work, never touches `ecx`, `ebx`, `esi`, `edi`, `ebp` or the x87
//!   stack, and always ends in a tail jump to the original with the
//!   original's stack frame. EFLAGS are changed before the jump (a callee
//!   never reads incoming flags; `DF` stays clear).

use core::mem::offset_of;
use core::sync::atomic::{AtomicU32, Ordering};

use super::{
    C_R2_SEEN, C_R2_WRITTEN, MicroCells, MicroState, STATE, T_DS, T_VBAR, TRACK, f, live_state,
};

/// The callee R1 replaces (the verified `0x71db30`, returned by
/// `set_move_callee`).
pub static ORIG_MOVE: AtomicU32 = AtomicU32::new(0);
/// The verified `0x6c6810` (R2's original).
pub static ORIG_FINAL: AtomicU32 = AtomicU32::new(0);

const MODE: usize = offset_of!(MicroState, mode);
const LAST_AGENT: usize = offset_of!(MicroState, last_agent);
const LAST_TI: usize = offset_of!(MicroState, last_ti);
const SLOT_WRITE: usize = offset_of!(MicroState, slot_write);
const SLOT_VFINAL: usize = offset_of!(MicroState, slot_vfinal);
const fn cell(i: usize) -> usize {
    offset_of!(MicroCells, cells) + 4 * i
}

/// R1, the callee of the delay stub's step 2 at `0x733ada`.
///
/// ```text
/// mode == off?                       jmp [ORIG_MOVE]
/// push ecx; push ebx; push rec; push A; push ecx (veh)
/// call r1_body@16                    ; 1 = done, 0 = run the original
/// pop ecx                            ; as it came
/// test eax,eax; jz -> jmp [ORIG_MOVE]; ret 8
/// ```
///
/// 13 instructions when the body hands the car back (plus the body); 2
/// when off.
///
/// # Safety
/// Only its address is published (`set_move_callee`); entered with
/// `0x71db30`'s frame by the delay stub.
#[unsafe(naked)]
pub unsafe extern "C" fn move_callee() {
    core::arch::naked_asm!(
        "cmp dword ptr [{st} + {mode}], 0",
        "je 7f",
        "push ecx",
        "push ebx",
        "push dword ptr [esp + 16]",
        "push dword ptr [esp + 16]",
        "push ecx",
        "call {body}",
        "pop ecx",
        "test eax, eax",
        "jz 7f",
        "ret 8",
        "7:",
        "jmp dword ptr [{orig}]",
        st = sym STATE,
        orig = sym ORIG_MOVE,
        body = sym r1_body,
        mode = const MODE,
    )
}

/// R2, the stub at `0x73452c` (`call 0x6c6810(param, link, fromEnd)`,
/// `ret 0xc`, `ecx` = the geometry, `esi` = the agent of this per-car
/// body [V]).
///
/// ```text
/// mode == off? kill switch? esi != last_agent?          jmp [ORIG_FINAL]
/// push eax; push edx
/// last_agent = 0
/// TRACK[last_ti].vbar = [esi+0x15c]                     ; v̄ = the move speed
///                                                       ; (ds/h unless in a lane
///                                                       ; change: R1 marked the row)
/// TRACK[last_ti].ds = [esp+0x40]                        ; §36.49: pass C's frame
///                                                       ; ds, [esp+0x28] at the call
/// slot_write? -> slot_write = 0; [esi+0x15c] = v_final; count
/// count; pop edx; pop eax; jmp [ORIG_FINAL]
/// ```
///
/// **§36.49 stack contract (Q18 §1, for the Windows gate).** At
/// `0x73452c` pass C's per-car body `0x7339e0` holds the move `ds` in its
/// frame slot `[esp+0x28]` (stored at `0x733d1d`, rewritten by the lane
/// step through the pointer taken at `0x733d3e`, read by the move at
/// `0x734531` `fadd [esp+0x28]` after this call returns with `ret 0xc`).
/// The call pushes three arguments and the return address, so on the
/// stub's entry the slot is `[esp+0x38]`; after the stub's `push eax` /
/// `push edx` it is `[esp+0x40]`. The stub only READS it (into the row's
/// [`T_DS`]); no register or flag the original sees changes.
///
/// # Safety
/// Only its address is written into the game's code, entered with
/// `0x6c6810`'s frame.
#[unsafe(naked)]
pub unsafe extern "C" fn final_stub() {
    core::arch::naked_asm!(
        "cmp dword ptr [{st} + {mode}], 0",
        "je 7f",
        "cmp esi, dword ptr [{st} + {last}]",
        "jne 7f",
        "push eax",
        "push edx",
        "mov eax, dword ptr [{kill}]",
        "cmp dword ptr [eax], 0",
        "jne 6f",
        "mov dword ptr [{st} + {last}], 0",
        "mov eax, dword ptr [{st} + {ti}]",
        "shl eax, {shift}",
        "mov edx, dword ptr [esi + {speed}]",
        "mov dword ptr [{track} + eax + {vbar}], edx",
        "mov edx, dword ptr [esp + 0x40]",
        "mov dword ptr [{track} + eax + {ds}], edx",
        "lock inc dword ptr [{cells} + {c_seen}]",
        "cmp dword ptr [{st} + {write}], 0",
        "je 6f",
        "mov dword ptr [{st} + {write}], 0",
        "mov edx, dword ptr [{st} + {vfinal}]",
        "mov dword ptr [esi + {speed}], edx",
        "lock inc dword ptr [{cells} + {c_written}]",
        "6:",
        "pop edx",
        "pop eax",
        "7:",
        "jmp dword ptr [{orig}]",
        st = sym STATE,
        kill = sym crate::delay_count::live::KILL_CELL,
        track = sym TRACK,
        cells = sym super::CELLS_LIVE,
        orig = sym ORIG_FINAL,
        mode = const MODE,
        last = const LAST_AGENT,
        ti = const LAST_TI,
        write = const SLOT_WRITE,
        vfinal = const SLOT_VFINAL,
        speed = const f::V,
        vbar = const 4 * T_VBAR,
        ds = const 4 * T_DS,
        shift = const super::TRACK_SHIFT,
        c_seen = const cell(C_R2_SEEN),
        c_written = const cell(C_R2_WRITTEN),
    )
}

/// §36.56: the verified `0x6c6810` of the three arc calls of exitClear's
/// stopped branch (`unblock`'s original; the same callee as R2's).
pub static ORIG_ARC: AtomicU32 = AtomicU32::new(0);

const UB_IN: usize =
    offset_of!(super::unblock::Walk, call) + offset_of!(super::unblock::Call, in_walk);
const fn ub(o: usize) -> usize {
    offset_of!(super::unblock::Walk, call) + o
}
const UB_SET: usize = ub(offset_of!(super::unblock::Call, set));
const UB_AGENT: usize = ub(offset_of!(super::unblock::Call, agent));
const UB_BSTAR: usize = ub(offset_of!(super::unblock::Call, bstar));
const UB_CURSOR: usize = ub(offset_of!(super::unblock::Call, cursor));
const UB_BID: usize = ub(offset_of!(super::unblock::Call, bid));
const UB_OCC: usize = ub(offset_of!(super::unblock::Call, occ));
const UB_ROOM: usize = ub(offset_of!(super::unblock::Call, room));
const UB_NEEDED: usize = ub(offset_of!(super::unblock::Call, needed));
const UB_ARC_END: usize = ub(offset_of!(super::unblock::Call, arc_end));
const UB_REAR: usize = ub(offset_of!(super::unblock::Call, rear));
const UB_ARC: usize = ub(offset_of!(super::unblock::Call, arc));

/// §36.56, the stub of the three arc calls `0x72c205` / `0x72c259` /
/// `0x72c28b` (`call 0x6c6810(pos_B*, link, end)`, `__thiscall`, `ecx` =
/// the geometry, `ret 0xc`, the arc in `st0`; Q19 §1).
///
/// ```text
/// in_walk == 0?                        jmp [ORIG_ARC]   ; every register as it came
/// push [esp+12] x3; call [ORIG_ARC]    ; the arc, for real (esp back as at entry)
/// fs:[0x24] != the main thread?        ret 0xc
/// B* = ebp; A = [esp+0x64]; cursor = [esp+0x2c]; id = [cursor-4];
/// occ = [esp+0x24]; room = [esp+0x3c]; needed = [esp+0x44];
/// arc_end = [esp+0x48]; rear = [ebp+0x170]
/// fstp tbyte [arc]; fld tbyte [arc]    ; st0 kept, bit for bit
/// inc [set]; ret 0xc
/// ```
///
/// Facts relied on (each [V Q19] unless marked):
/// - the three sites' only way in is the stopped branch, so `ebp` is B\*
///   at each (§1.3) and the frame offsets are the same at the three (§2.1;
///   the stub's `esp` = exitClear's body `esp` − 0x10), and after the call
///   `esp` is back at the stub's entry value (`ret 0xc` pops the three
///   pushed words), so the offsets hold after it too;
/// - after the call `eax`, `ecx`, `edx`, EFLAGS and `xmm0..7` are dead;
///   `st0`, `ebp`, `ebx`, `esi`, `edi` and the frame slots are live (§1):
///   the stub writes only `eax`, `edx` and EFLAGS and returns `ebx`,
///   `esi`, `edi`, `ebp` untouched; the tail jump hands `ecx` and the
///   arguments to the original as they came (EFLAGS changed before it: a
///   callee never reads incoming flags; `DF` stays clear);
/// - **x87**: `st0` is stored with `fstp tbyte` and reloaded with `fld
///   tbyte`: an 80-bit store and load are exact (no exception flag can be
///   set; neither raises #IA for a signalling NaN in the 80-bit format), and
///   TOP, the register's value and its tag are as before. The only x87 bit
///   that can change is the condition code C1, which the caller's next x87
///   instruction `fadd [esp+0x14]` (`0x72c294`, §1.3) rewrites before any
///   read (to be checked at the Windows gate: nothing between the call and
///   `0x72c294` reads the status word);
/// - `[cursor-4]` and `[ebp+0x170]` are words exitClear itself reads on
///   this path (the id at `cursor-4` §2.1, `+0x170` at `0x72c2a2`);
/// - the flag is set only by the `0x730051` stub's pre body (the main
///   thread, inside the cartraffic `DtUpdate`) and cleared by its post
///   body before any dry call; the thread test keeps another thread's
///   exitClear out of the slot.
///
/// # Safety
/// Only its address is written into the game's code, entered with
/// `0x6c6810`'s frame at one of the three sites.
#[unsafe(naked)]
pub unsafe extern "C" fn arc_stub() {
    core::arch::naked_asm!(
        "cmp dword ptr [{w} + {inw}], 0",
        "jne 2f",
        "jmp dword ptr [{orig}]",
        "2:",
        "push dword ptr [esp + 12]",
        "push dword ptr [esp + 12]",
        "push dword ptr [esp + 12]",
        "call dword ptr [{orig}]",
        "mov eax, dword ptr fs:[0x24]",
        "cmp eax, dword ptr [{id} + {idtid}]",
        "jne 3f",
        "mov dword ptr [{w} + {bstar}], ebp",
        "mov eax, dword ptr [esp + 0x64]",
        "mov dword ptr [{w} + {agent}], eax",
        "mov eax, dword ptr [esp + 0x2c]",
        "mov dword ptr [{w} + {cursor}], eax",
        "mov edx, dword ptr [eax - 4]",
        "mov dword ptr [{w} + {bid}], edx",
        "mov eax, dword ptr [esp + 0x24]",
        "mov dword ptr [{w} + {occ}], eax",
        "mov eax, dword ptr [esp + 0x3c]",
        "mov dword ptr [{w} + {room}], eax",
        "mov eax, dword ptr [esp + 0x44]",
        "mov dword ptr [{w} + {needed}], eax",
        "mov eax, dword ptr [esp + 0x48]",
        "mov dword ptr [{w} + {arc_end}], eax",
        "mov eax, dword ptr [ebp + {rear}]",
        "mov dword ptr [{w} + {rear_o}], eax",
        "fstp tbyte ptr [{w} + {arc}]",
        "fld tbyte ptr [{w} + {arc}]",
        "inc dword ptr [{w} + {set}]",
        "3:",
        "ret 12",
        w = sym super::UB,
        id = sym crate::delay_count::IDENT,
        orig = sym ORIG_ARC,
        inw = const UB_IN,
        idtid = const ID_TID,
        set = const UB_SET,
        agent = const UB_AGENT,
        bstar = const UB_BSTAR,
        cursor = const UB_CURSOR,
        bid = const UB_BID,
        occ = const UB_OCC,
        room = const UB_ROOM,
        needed = const UB_NEEDED,
        arc_end = const UB_ARC_END,
        rear = const 0x170,
        rear_o = const UB_REAR,
        arc = const UB_ARC,
    )
}

/// The verified `0x72e2c0` (R3's original, the horizon option).
pub static ORIG_HZ: AtomicU32 = AtomicU32::new(0);
/// The verified agent-map find `0x7232d0` (R3's body).
pub static FIND: AtomicU32 = AtomicU32::new(0);

const HZ: usize = offset_of!(MicroState, horizon);
const D_ACTIVE: usize = offset_of!(crate::delay_count::DelayState, active);
const ID_THIS: usize = offset_of!(crate::fast_step::FastIdent, car_this);
const ID_TID: usize = offset_of!(crate::fast_step::FastIdent, main_tid);

/// R3, the horizon option's stub at `0x735ecc` (`call 0x72e2c0(entry,
/// link, dir)`, `ret 0xc`, `ecx` = veh; the pre-pass of link cars). Which
/// registers are live after this call is **to be checked at the Windows
/// gate** (Q7 / §36.28: `xmm0..7` and EFLAGS dead): the stub returns
/// `eax`, `ecx` and `edx` exactly as the original left them and keeps
/// `ebx` / `esi` / `edi` / `ebp`; every pass-through is a tail jump with
/// every register as it came (the scope tests save `eax` around their
/// reads).
///
/// ```text
/// mode off? horizon off? delay frame inactive? kill switch? ecx != cartraffic?
/// other thread?                                         jmp [ORIG_HZ]
/// push ecx; push args x3; call [ORIG_HZ]                ; the writer, for real
/// push eax; push ecx; push edx
/// push entry; push veh; call hz_body@8                  ; the envelope
/// pop edx; pop ecx; pop eax; add esp,4; ret 0xc
/// ```
///
/// # Safety
/// Only its address is written into the game's code, entered with
/// `0x72e2c0`'s frame.
#[unsafe(naked)]
pub unsafe extern "C" fn horizon_stub() {
    core::arch::naked_asm!(
        "cmp dword ptr [{st} + {mode}], 0",
        "je 7f",
        "cmp dword ptr [{st} + {hz}], 0",
        "je 7f",
        "cmp dword ptr [{dst} + {dactive}], 0",
        "je 7f",
        "cmp ecx, dword ptr [{id} + {idthis}]",
        "jne 7f",
        "push eax",
        "mov eax, dword ptr [{kill}]",
        "cmp dword ptr [eax], 0",
        "pop eax",
        "jne 7f",
        "push eax",
        "mov eax, dword ptr fs:[0x24]",
        "cmp eax, dword ptr [{id} + {idtid}]",
        "pop eax",
        "jne 7f",
        "push ecx",
        "push dword ptr [esp + 16]",
        "push dword ptr [esp + 16]",
        "push dword ptr [esp + 16]",
        "call dword ptr [{orig}]",
        "push eax",
        "push ecx",
        "push edx",
        "push dword ptr [esp + 20]",
        "push dword ptr [esp + 16]",
        "call {body}",
        "pop edx",
        "pop ecx",
        "pop eax",
        "add esp, 4",
        "ret 12",
        "7:",
        "jmp dword ptr [{orig}]",
        st = sym STATE,
        dst = sym crate::delay_count::STATE,
        id = sym crate::delay_count::IDENT,
        kill = sym crate::delay_count::live::KILL_CELL,
        orig = sym ORIG_HZ,
        body = sym hz_body,
        mode = const MODE,
        hz = const HZ,
        dactive = const D_ACTIVE,
        idthis = const ID_THIS,
        idtid = const ID_TID,
    )
}

/// The agent-map find: `__thiscall(map; out[2], &key)` (§36.19 [V]).
type FindFn = unsafe extern "thiscall" fn(u32, *mut [u32; 2], *const u32) -> u32;

/// R3's body (`stdcall`, pops 8): after the horizon writer, the car of
/// `entry` (dropped by the writer: `transIdx < 0`, skipped) through the
/// find, its trip record `[[veh+0xc]+0x14] + transIdx·0x5c`, then the
/// envelope. No allocation, lock, panic path or logging.
///
/// # Safety
/// Only called by [`horizon_stub`] with the call's `ecx` and first
/// argument, after the original returned.
unsafe extern "stdcall" fn hz_body(veh: u32, entry: u32) {
    use crate::horizon::FACTS as HF;
    let m = Raw;
    let rd = |a: u32| super::Mem::rd(&m, a);
    if !crate::delay_count::plausible(entry) || !crate::delay_count::plausible(veh) {
        return;
    }
    let ti = rd(entry.wrapping_add(HF.entry_idx));
    if ti as i32 >= 0 {
        let find = |map: u32, key: u32| -> [u32; 2] {
            let f = FIND.load(Ordering::Acquire);
            let mut out = [0u32; 2];
            if f != 0 {
                // SAFETY: `f` is the verified find (published before the
                // site went live); `map` is the cartraffic agent map whose
                // words `find_agent` checked; `out` / `key` are locals.
                unsafe {
                    let g = core::mem::transmute::<usize, FindFn>(f as usize);
                    let _ = g(map, &raw mut out, &raw const key);
                }
            }
            out
        };
        let trips = rd(veh.wrapping_add(HF.veh_trips));
        let rec = if crate::delay_count::plausible(trips) {
            rd(trips.wrapping_add(HF.trips_base)).wrapping_add(ti.wrapping_mul(HF.rec_stride))
        } else {
            0
        };
        let agent = crate::horizon::find_agent(&rd, &find, veh, ti).unwrap_or(0);
        live_state().horizon_after(&m, veh, agent, rec);
    }
}

/// Raw memory of the agent / record / entry the game is using at this very
/// call (after the bodies' plausibility checks).
struct Raw;

impl super::Mem for Raw {
    fn rd(&self, a: u32) -> u32 {
        // SAFETY: the bodies read only the agent and record the game passed
        // to `0x71db30`, the entry in `ebx` (checked plausible) and `veh`,
        // plus a field offset, on this thread.
        unsafe { core::ptr::read_unaligned(a as usize as *const u32) }
    }

    fn wr(&self, a: u32, v: u32) {
        // SAFETY: only fields of the agent and record of this call (in
        // place of what `0x71db30` itself writes), on this thread.
        unsafe { core::ptr::write_unaligned(a as usize as *mut u32, v) }
    }
}

/// `0x71db30`: `__thiscall(veh; A, rec)`, `ret 8`.
type MoveFn = unsafe extern "thiscall" fn(u32, u32, u32);

/// The R1 body (`stdcall`, pops 16). `1`: done; `0`: the stub runs the
/// original. No allocation, lock, panic path or logging.
///
/// # Safety
/// Only called by [`move_callee`] with the call's `ecx` and arguments and
/// pass C's `ebx`.
unsafe extern "stdcall" fn r1_body(veh: u32, agent: u32, rec: u32, ebx: u32) -> u32 {
    if !crate::delay_count::plausible(agent) || !crate::delay_count::plausible(rec) {
        return 0;
    }
    let orig = || {
        let g = ORIG_MOVE.load(Ordering::Acquire);
        if g != 0 {
            // SAFETY: `g` is the verified `0x71db30` (published before the
            // callee was); the same `ecx` and arguments as the game's call.
            unsafe {
                let h = core::mem::transmute::<usize, MoveFn>(g as usize);
                h(veh, agent, rec);
            }
        }
    };
    // The generation: the sub-step serial of `0x7360b7` (the delay
    // instrument's serial stub; installed with the standing start).
    let stamp = crate::delay_count::CLOCK.now().1;
    if crate::class_time::on() {
        // §36.59: the class time around R1 (count only: R1 runs with the
        // history's sink, which only records; a car R1 hands back gets the
        // original from here, the call the tail jump would make).
        crate::class_time::live::around_r1(veh, agent, ebx, stamp, &orig, |acc| {
            live_state().r1_acc(&Raw, &orig, veh, agent, rec, ebx, stamp, acc)
        });
        return 1;
    }
    u32::from(live_state().r1_at(&Raw, &orig, veh, agent, rec, ebx, stamp))
}

#[cfg(test)]
pub(crate) mod tests;
