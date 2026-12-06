//! The live head-release stubs (x86 Windows): the three lean stubs at the
//! redirected calls of the pre-pass stop-line walk `0x72fbc0`, the Rust
//! body they call for a standing candidate, and the frame-scope and piece
//! calls of the slot-8 / slot-37 hooks.
//!
//! Register, flag and FP rules (SPEC_DISCHARGE.md §4 D3, liveness [V] from
//! the image, not yet checked live):
//!
//! - at all three sites only the return register is live after the call
//!   (`al` at `0x73017b` and `0x7301b3`, `eax` at `0x730190`); EFLAGS,
//!   `ecx`, `edx` and `xmm0..7` are dead. So the stubs keep only `ebx` /
//!   `esi` / `edi` / `ebp`, the stack and the original's `eax`: no EFLAGS,
//!   `ecx`, `edx` or `xmm` save (the lean style of §36.26);
//! - every original runs for real with its stack arguments re-pushed and
//!   `ecx` as on entry, and pops them itself (`ret 8` / `ret 8` /
//!   `ret 0x14`); the stub then returns with the same pop;
//! - a pass-through (inactive, kill switch, another `this`, another
//!   thread) is a tail jump to the original: nothing of ours stays on the
//!   stack;
//! - the x87 stack is never touched: the Rust body has no float
//!   arithmetic (integer bit tests only; checked in the release listing);
//! - §36.58: with the decision census armed, the stop-query and turn stubs
//!   call a census body right after the original (`stdcall`, its arguments
//!   pushed from the stub's frame); it returns the `eax` the stub goes on
//!   with (the original's), so the head release sees the same answer; it
//!   may clobber `ecx` / `edx` / EFLAGS (dead), the stack is balanced
//!   before the stub's own code goes on.
//!
//! Memory: the agent pointer is the one the game dereferences in the same
//! walk iteration (`[ebp+0x40]` at `0x73014f`), so the stubs and the body
//! read `[A+0x15c]` / `[A+0x40]` raw and write `[A+0x40]` raw (no
//! `VirtualQuery` per car, `docs/validation_speed.md`). Only the follow-up
//! (a handful per piece) uses the fail-closed reader.

use core::mem::offset_of;
use core::sync::atomic::{AtomicPtr, AtomicU32, Ordering};

use super::{
    CELLS_LIVE, FACTS, GoRecord, HeadCell, HeadCells, HeadState, IDENT, Path, REC, RING_LIVE,
    STATE, release, scope,
};
use crate::fast_step::FastIdent;

/// A cell that is never tripped (the default target of [`KILL_CELL`]).
static NEVER_TRIPPED: AtomicU32 = AtomicU32::new(0);
/// The kill switch's reason word, as the stubs read it (`!= 0` =
/// tripped). Bound to `crate::runtime::KILL` at install; the x86 tests
/// point it at their own cell.
pub static KILL_CELL: AtomicPtr<AtomicU32> =
    AtomicPtr::new(&NEVER_TRIPPED as *const AtomicU32 as *mut AtomicU32);
/// The verified stop query `0x6c74a0`, written before the site is patched
/// and never cleared.
pub static ORIG_STOP: AtomicU32 = AtomicU32::new(0);
/// The verified control type `0x6c72e0` (likewise).
pub static ORIG_CTYPE: AtomicU32 = AtomicU32::new(0);
/// The verified turn / merge test `0x72f9c0` (likewise).
pub static ORIG_TURN: AtomicU32 = AtomicU32::new(0);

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

const ACTIVE: usize = offset_of!(HeadState, active);
const GEOM: usize = offset_of!(HeadState, geom);
const RED: usize = offset_of!(HeadState, red);
const ID_THIS: usize = offset_of!(FastIdent, car_this);
const ID_TID: usize = offset_of!(FastIdent, main_tid);
const R_AGENT: usize = offset_of!(GoRecord, agent);
const R_LEG: usize = offset_of!(GoRecord, leg);
/// §36.58: the decision census's switch (one `cmp` after each original).
const CEN_ON: usize = offset_of!(crate::decision_census::CensusState, on);
const fn cell(c: HeadCell) -> usize {
    offset_of!(HeadCells, cells) + 4 * c as usize
}
const _: () = assert!(R_AGENT == 0 && R_LEG == 4);
const _: () = assert!(FACTS.stop_pop == 8 && FACTS.ctype_pop == 8 && FACTS.turn_pop == 0x14);
const _: () = assert!(FACTS.turn_agent_at == 8 && FACTS.turn_leg_at == 0x14);

/// The stub at `0x730176` (`call 0x6c74a0`, the stop query; `ecx` = the
/// geometry `[veh+0xdc]`, 2 stack arguments, `ret 8`, `al == 0` = go).
///
/// ```text
/// cmp [STATE.active],0; je pass                  ; not in a cartraffic frame
/// mov eax,[KILL_CELL]; cmp [eax],0; jne pass     ; kill switch
/// cmp ecx,[STATE.geom]; jne other                ; another geometry object
/// mov eax,fs:[0x24]; cmp eax,[IDENT.main_tid]; jne thread
/// push [esp+8] x2; call [ORIG_STOP]              ; the original, for real
/// cmp [CENSUS.on],0; je 31f                      ; §36.58 census off
/// push eax; push [esp+12] x2; push ebp           ; eax, link, nd, agent
/// call walk_stop_body@16                         ; eax = the value to return
/// 31: inc [queries]; test al,al; jnz stop
/// inc [go]; mov edx,[esp+0x28]; dec edx          ; the walk's leg counter - 1
/// mov [REC.leg],edx; mov [REC.agent],ebp         ; the record
/// jnz 3f; inc [go leg 0]
/// 3: ret 8
/// stop: mov [REC.agent],0
///       cmp [STATE.red],0; je 21f               ; §36.52 redline off: 2 more
///       push eax; push [esp+0x2c]; push ebp      ; the leg counter, the agent
///       call red_body@8; pop eax                 ; the mark; al as it came
/// 21:   ret 8
/// pass / other: mov [REC.agent],0; lock inc [cell]; jmp [ORIG_STOP]
/// thread: lock inc [thread]; jmp [ORIG_STOP]     ; another thread never touches the record
/// ```
///
/// # Safety
/// Never called from Rust except by the x86 tests: only its address is
/// written into the game's code, entered with `0x6c74a0`'s frame at
/// `0x730176`.
#[unsafe(naked)]
pub unsafe extern "C" fn stop_query_stub() {
    core::arch::naked_asm!(
        "cmp dword ptr [{st} + {active}], 0",
        "je 7f",
        "mov eax, dword ptr [{kill}]",
        "cmp dword ptr [eax], 0",
        "jne 7f",
        "cmp ecx, dword ptr [{st} + {geom}]",
        "jne 8f",
        "mov eax, dword ptr fs:[0x24]",
        "cmp eax, dword ptr [{id} + {idtid}]",
        "jne 9f",
        "push dword ptr [esp + 8]",
        "push dword ptr [esp + 8]",
        "call dword ptr [{orig}]",
        "cmp dword ptr [{cen} + {cen_on}], 0",
        "je 31f",
        "push eax",
        "push dword ptr [esp + 12]",
        "push dword ptr [esp + 12]",
        "push ebp",
        "call {cen_stop}",
        "31:",
        "inc dword ptr [{cells} + {c_queries}]",
        "test al, al",
        "jnz 2f",
        "inc dword ptr [{cells} + {c_go}]",
        "mov edx, dword ptr [esp + {leg_at}]",
        "dec edx",
        "mov dword ptr [{rec} + {r_leg}], edx",
        "mov dword ptr [{rec} + {r_agent}], ebp",
        "jnz 3f",
        "inc dword ptr [{cells} + {c_go0}]",
        "3:",
        "ret {pop}",
        "2:",
        "mov dword ptr [{rec} + {r_agent}], 0",
        "cmp dword ptr [{st} + {red}], 0",
        "je 21f",
        "push eax",
        "push dword ptr [esp + {leg_at4}]",
        "push ebp",
        "call {red_body}",
        "pop eax",
        "21:",
        "ret {pop}",
        "7:",
        "mov dword ptr [{rec} + {r_agent}], 0",
        "lock inc dword ptr [{cells} + {c_inactive}]",
        "jmp dword ptr [{orig}]",
        "8:",
        "mov dword ptr [{rec} + {r_agent}], 0",
        "lock inc dword ptr [{cells} + {c_other}]",
        "jmp dword ptr [{orig}]",
        "9:",
        "lock inc dword ptr [{cells} + {c_thread}]",
        "jmp dword ptr [{orig}]",
        orig = sym ORIG_STOP,
        st = sym STATE,
        kill = sym KILL_CELL,
        id = sym IDENT,
        cells = sym CELLS_LIVE,
        rec = sym REC,
        red_body = sym red_body,
        cen = sym crate::decision_census::STATE,
        cen_stop = sym crate::decision_census::live::walk_stop_body,
        cen_on = const CEN_ON,
        active = const ACTIVE,
        geom = const GEOM,
        red = const RED,
        idtid = const ID_TID,
        r_agent = const R_AGENT,
        r_leg = const R_LEG,
        leg_at = const FACTS.stop_leg_at,
        leg_at4 = const FACTS.stop_leg_at + 4,
        pop = const FACTS.stop_pop,
        c_queries = const cell(HeadCell::Queries),
        c_go = const cell(HeadCell::Go),
        c_go0 = const cell(HeadCell::GoLeg0),
        c_inactive = const cell(HeadCell::Inactive),
        c_other = const cell(HeadCell::OtherThis),
        c_thread = const cell(HeadCell::Thread),
    )
}

/// The stub at `0x73018b` (`call 0x6c72e0`, the control type; `ecx` = the
/// geometry, 2 stack arguments, `ret 8`, result in `eax`).
///
/// ```text
/// (scope tests as the stop-query stub)
/// push [esp+8] x2; call [ORIG_CTYPE]
/// inc [ctype calls]; mov edx,[REC.agent]; test edx,edx; jz no-record
/// cmp eax,4; je keep; cmp eax,5; je keep         ; 0x7301ae decides; the record stays
/// mov [REC.agent],0                              ; consumed
/// cmp edx,ebp; jne no-record
/// cmp [REC.leg],0; jne leg>0
/// test [ebp+0x15c],0x7fffffff; jnz moving        ; v != ±0.0
/// push eax; push 0; push ebp; call body          ; Path::Plain; stdcall
/// pop eax; ret 8
/// keep / no-record / leg>0 / moving: inc [cell]; ret 8
/// ```
///
/// # Safety
/// As [`stop_query_stub`], at `0x73018b` with `0x6c72e0`'s frame.
#[unsafe(naked)]
pub unsafe extern "C" fn ctype_stub() {
    core::arch::naked_asm!(
        "cmp dword ptr [{st} + {active}], 0",
        "je 7f",
        "mov eax, dword ptr [{kill}]",
        "cmp dword ptr [eax], 0",
        "jne 7f",
        "cmp ecx, dword ptr [{st} + {geom}]",
        "jne 8f",
        "mov eax, dword ptr fs:[0x24]",
        "cmp eax, dword ptr [{id} + {idtid}]",
        "jne 9f",
        "push dword ptr [esp + 8]",
        "push dword ptr [esp + 8]",
        "call dword ptr [{orig}]",
        "inc dword ptr [{cells} + {c_ctype}]",
        "mov edx, dword ptr [{rec} + {r_agent}]",
        "test edx, edx",
        "jz 5f",
        "cmp eax, {ct4}",
        "je 4f",
        "cmp eax, {ct5}",
        "je 4f",
        "mov dword ptr [{rec} + {r_agent}], 0",
        "cmp edx, ebp",
        "jne 5f",
        "cmp dword ptr [{rec} + {r_leg}], 0",
        "jne 6f",
        "test dword ptr [ebp + {speed}], 0x7fffffff",
        "jnz 3f",
        "push eax",
        "push {plain}",
        "push ebp",
        "call {body}",
        "pop eax",
        "ret {pop}",
        "3:",
        "inc dword ptr [{cells} + {c_moving}]",
        "ret {pop}",
        "4:",
        "inc dword ptr [{cells} + {c_ct45}]",
        "ret {pop}",
        "5:",
        "inc dword ptr [{cells} + {c_norec}]",
        "ret {pop}",
        "6:",
        "inc dword ptr [{cells} + {c_leg}]",
        "ret {pop}",
        "7:",
        "mov dword ptr [{rec} + {r_agent}], 0",
        "lock inc dword ptr [{cells} + {c_inactive}]",
        "jmp dword ptr [{orig}]",
        "8:",
        "mov dword ptr [{rec} + {r_agent}], 0",
        "lock inc dword ptr [{cells} + {c_other}]",
        "jmp dword ptr [{orig}]",
        "9:",
        "lock inc dword ptr [{cells} + {c_thread}]",
        "jmp dword ptr [{orig}]",
        orig = sym ORIG_CTYPE,
        st = sym STATE,
        kill = sym KILL_CELL,
        id = sym IDENT,
        cells = sym CELLS_LIVE,
        rec = sym REC,
        body = sym body,
        active = const ACTIVE,
        geom = const GEOM,
        idtid = const ID_TID,
        r_agent = const R_AGENT,
        r_leg = const R_LEG,
        ct4 = const FACTS.ctype_turn[0],
        ct5 = const FACTS.ctype_turn[1],
        speed = const FACTS.speed,
        plain = const Path::Plain as u32,
        pop = const FACTS.ctype_pop,
        c_ctype = const cell(HeadCell::CtypeCalls),
        c_ct45 = const cell(HeadCell::Ctype45),
        c_norec = const cell(HeadCell::NoRecord),
        c_leg = const cell(HeadCell::LegNot0),
        c_moving = const cell(HeadCell::Moving),
        c_inactive = const cell(HeadCell::Inactive),
        c_other = const cell(HeadCell::OtherThis),
        c_thread = const cell(HeadCell::Thread),
    )
}

/// The stub at `0x7301ae` (`call 0x72f9c0`, the turn / merge test; `ecx` =
/// the vehicle, 5 stack arguments `(entry, A, link, dir, leg)`, `ret
/// 0x14`, `al == 0` = clear).
///
/// ```text
/// (scope tests as the stop-query stub, but ecx == IDENT.car_this)
/// push [esp+0x14] x5; call [ORIG_TURN]
/// cmp [CENSUS.on],0; je 31f                      ; §36.58 census off
/// push eax; push [esp+20] x4                     ; eax, dir, link, A, e
/// call walk_gate_body@20                         ; eax = the value to return
/// 31: inc [turn calls]; mov edx,[REC.agent]; mov [REC.agent],0   ; consumed
/// test edx,edx; jz no-record; cmp edx,[esp+8]; jne no-record
/// cmp edx,ebp; je 2f; inc [agent != ebp]         ; counted only
/// 2: cmp [esp+0x14],0; jne leg>0
/// test al,al; jnz blocked
/// cmp [REC.leg],0; jne leg disagree
/// test [edx+0x15c],0x7fffffff; jnz moving
/// push eax; push 1; push edx; call body          ; Path::Turn; stdcall
/// pop eax; ret 0x14
/// no-record / leg>0 / blocked / leg disagree / moving: inc [cell]; ret 0x14
/// ```
///
/// # Safety
/// As [`stop_query_stub`], at `0x7301ae` with `0x72f9c0`'s frame.
#[unsafe(naked)]
pub unsafe extern "C" fn turn_stub() {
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
        ".rept 5",
        "push dword ptr [esp + {top}]",
        ".endr",
        "call dword ptr [{orig}]",
        "cmp dword ptr [{cen} + {cen_on}], 0",
        "je 31f",
        "push eax",
        ".rept 4",
        "push dword ptr [esp + 20]",
        ".endr",
        "call {cen_gate}",
        "31:",
        "inc dword ptr [{cells} + {c_turn}]",
        "mov edx, dword ptr [{rec} + {r_agent}]",
        "mov dword ptr [{rec} + {r_agent}], 0",
        "test edx, edx",
        "jz 6f",
        "cmp edx, dword ptr [esp + {agent_at}]",
        "jne 6f",
        "cmp edx, ebp",
        "je 2f",
        "inc dword ptr [{cells} + {c_notebp}]",
        "2:",
        "cmp dword ptr [esp + {leg_at}], 0",
        "jne 23f",
        "test al, al",
        "jnz 5f",
        "cmp dword ptr [{rec} + {r_leg}], 0",
        "jne 4f",
        "test dword ptr [edx + {speed}], 0x7fffffff",
        "jnz 3f",
        "push eax",
        "push {turn}",
        "push edx",
        "call {body}",
        "pop eax",
        "ret {pop}",
        "3:",
        "inc dword ptr [{cells} + {c_moving}]",
        "ret {pop}",
        "4:",
        "inc dword ptr [{cells} + {c_disagree}]",
        "ret {pop}",
        "5:",
        "inc dword ptr [{cells} + {c_blocked}]",
        "ret {pop}",
        "6:",
        "inc dword ptr [{cells} + {c_norec}]",
        "ret {pop}",
        "23:",
        "inc dword ptr [{cells} + {c_leg}]",
        "ret {pop}",
        "7:",
        "mov dword ptr [{rec} + {r_agent}], 0",
        "lock inc dword ptr [{cells} + {c_inactive}]",
        "jmp dword ptr [{orig}]",
        "8:",
        "mov dword ptr [{rec} + {r_agent}], 0",
        "lock inc dword ptr [{cells} + {c_other}]",
        "jmp dword ptr [{orig}]",
        "9:",
        "lock inc dword ptr [{cells} + {c_thread}]",
        "jmp dword ptr [{orig}]",
        orig = sym ORIG_TURN,
        st = sym STATE,
        kill = sym KILL_CELL,
        id = sym IDENT,
        cells = sym CELLS_LIVE,
        rec = sym REC,
        body = sym body,
        cen = sym crate::decision_census::STATE,
        cen_gate = sym crate::decision_census::live::walk_gate_body,
        cen_on = const CEN_ON,
        active = const ACTIVE,
        idthis = const ID_THIS,
        idtid = const ID_TID,
        r_agent = const R_AGENT,
        r_leg = const R_LEG,
        top = const FACTS.turn_pop,
        agent_at = const FACTS.turn_agent_at,
        leg_at = const FACTS.turn_leg_at,
        speed = const FACTS.speed,
        turn = const Path::Turn as u32,
        pop = const FACTS.turn_pop,
        c_turn = const cell(HeadCell::TurnCalls),
        c_norec = const cell(HeadCell::NoRecord),
        c_notebp = const cell(HeadCell::AgentNotEbp),
        c_leg = const cell(HeadCell::LegNot0),
        c_blocked = const cell(HeadCell::Blocked),
        c_disagree = const cell(HeadCell::LegDisagree),
        c_moving = const cell(HeadCell::Moving),
        c_inactive = const cell(HeadCell::Inactive),
        c_other = const cell(HeadCell::OtherThis),
        c_thread = const cell(HeadCell::Thread),
    )
}

/// A raw read of a field of the agent the walk is using in this iteration.
fn rd(a: u32) -> u32 {
    // SAFETY: only called by `release` on `[A+0x40]` / `[A+0x15c]` after
    // its pointer check; the game dereferenced `A` (`[ebp+0x40]` at
    // `0x73014f`) in this very walk iteration, on this thread.
    unsafe { core::ptr::read_unaligned(a as usize as *const u32) }
}

/// The one game write: the agent's flags word.
fn wr(a: u32, v: u32) {
    // SAFETY: only called by `release` on `[A+0x40]` of the agent read
    // just before (see `rd`), on the thread that runs the walk.
    unsafe { core::ptr::write_unaligned(a as usize as *mut u32, v) }
}

/// The fail-closed read (the per-tick `VirtualQuery` cache): the
/// follow-up and the geometry pointer only, never per car.
fn rd_checked(a: u32) -> Option<u32> {
    crate::memory::live::with_tick_memory(|m| crate::memory::EngineMemoryExt::read_pod::<u32>(m, a))
}

/// The stubs' Rust body (`stdcall`, pops 8): [`release`] with the live
/// statics and the mode now. Called only for a standing car (the stub's
/// speed test) at leg 0 with a fresh record (and, on the turn path, a
/// clear `0x72f9c0`). No allocation, lock, panic path, logging or float
/// arithmetic.
///
/// # Safety
/// Only called by [`ctype_stub`] / [`turn_stub`] with the walk's agent.
unsafe extern "stdcall" fn body(agent: u32, path: u32) {
    let _ = release(
        &rd,
        &wr,
        agent,
        Path::from_word(path),
        STATE.mode(),
        &CELLS_LIVE,
        &RING_LIVE,
    );
}

/// §36.52: the stop-query stub's body for a stop answer when
/// [`HeadState::red`] is set (`stdcall`, pops 8): `agent` = `ebp`,
/// `counter` = the walk's leg counter `[esp+0x28]` at the stub's entry.
/// The micro step's red mark of this sub-step (the serial of `0x7360b7`)
/// at leg 0, counted otherwise ([`crate::micro_step::redline::on_stop`]).
/// No allocation, lock, panic path, logging or float arithmetic; `eax`
/// is saved by the stub, `ecx` / `edx` / EFLAGS / `xmm` are dead after the
/// site (§36.37 liveness), `ebx` / `esi` / `edi` / `ebp` are kept.
///
/// # Safety
/// Only called by [`stop_query_stub`].
unsafe extern "stdcall" fn red_body(agent: u32, counter: u32) {
    crate::micro_step::redline::on_stop(
        &crate::micro_step::RED,
        &crate::micro_step::CELLS_LIVE,
        agent,
        counter,
        crate::delay_count::CLOCK.now().1,
    );
}

/// The three stubs' addresses: stop query, control type, turn test.
#[must_use]
pub fn stubs() -> [u32; 3] {
    let a: unsafe extern "C" fn() = stop_query_stub;
    let b: unsafe extern "C" fn() = ctype_stub;
    let c: unsafe extern "C" fn() = turn_stub;
    [a as usize as u32, b as usize as u32, c as usize as u32]
}

/// `true` while armed (one atomic load).
#[must_use]
pub fn bound() -> bool {
    STATE.armed()
}

/// Slot-8 hook, before the cartraffic original: active when armed, `this`
/// the recorded cartraffic object on the main thread and the kill switch
/// clear; the geometry `[this+0xdc]` read once (fail-closed). One atomic
/// load when not armed.
pub fn frame_begin(this: u32) -> bool {
    if !STATE.armed() {
        return false;
    }
    scope().begin(
        this,
        crate::fast_step::live::current_tid(),
        kill_tripped(),
        || rd_checked(this.wrapping_add(FACTS.veh_geom)).unwrap_or(0),
    )
}

/// Slot-8 hook, after the original: inactive; the follow-up of the ring
/// (checked at the frame end); cells folded (only for the frame that
/// began).
pub fn frame_end(began: bool) {
    if began {
        scope().end(true, &rd_checked);
    }
}

/// Slot-37 stub, before a car piece (split plans): no record survives
/// into it. One atomic load when not armed.
pub fn piece_begin() {
    if STATE.armed() {
        scope().piece_begin();
    }
}

/// Slot-37 stub, after a car piece (its integrator has run): the
/// follow-up of its releases. One atomic load when not armed.
pub fn piece_end() {
    if STATE.armed() {
        scope().piece_end(&rd_checked);
    }
}

/// Slot-8 hook post-tick (handler read) and slot-37 stub: records the
/// cartraffic identity.
pub fn observe(this: u32, handler: u32) {
    if STATE.armed() {
        scope().observe(this, handler, crate::fast_step::live::current_tid());
    }
}

/// Slot-37 stub, cartraffic plan.
pub fn on_car_step(this: u32) {
    observe(this, IDENT.car_handler.load(Ordering::Acquire));
}

#[cfg(test)]
pub(crate) mod tests;
