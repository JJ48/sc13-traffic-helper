//! The live class-time callee and bodies (x86 Windows).
//!
//! - [`class_callee`]: the callee of the delay instrument's stub at
//!   `0x733ada` (published with `delay_count::live::set_move_callee` when
//!   the micro step is not installed). It has `0x71db30`'s ABI
//!   (`thiscall(veh; A, rec)`, `ret 8`, `ebx` / `esi` / `edi` / `ebp`
//!   kept): the delay stub restores `ecx` on every exit (live after the
//!   site), and `eax`, `edx`, `xmm0..7` and EFLAGS are dead after it. The
//!   stub calls it only after its own scope tests (inside the cartraffic
//!   frame, the kill switch clear, `ecx` = cartraffic, the main thread).
//!   Its body reads the car, calls the verified `0x71db30` (from
//!   [`ORIG_MOVE`], the value `set_move_callee` replaced) with the same
//!   `ecx` and arguments, reads the car again; the x87 stack is empty on
//!   both sides of the call, as the Rust ABI keeps it.
//! - [`forced_body`]: the stdcall the leader-gap stub at `0x73557a` makes
//!   (after its original, with `st0` spilled and `xmm0..7` saved) when
//!   [`super::ClassState::forced`] is set; the look-ahead probe's Rust body
//!   at `0x735547` calls the portable [`super::Classes::binding`] itself.
//!
//! No allocation, lock, panic path or logging in the bodies.

use core::sync::atomic::{AtomicU32, Ordering};

use super::live_state;

/// The verified `0x71db30` (the callee [`class_callee`] replaced), written
/// before the callee is published and never cleared.
pub static ORIG_MOVE: AtomicU32 = AtomicU32::new(0);

/// A raw read of a field of the agent, entry or `veh` of this call.
fn rd(a: u32) -> u32 {
    // SAFETY: only called by the bodies on `plausible` pointers plus a
    // field offset: the agent and entry pass C (or car-following) passed
    // to the call the stub wraps, and `veh`, on this thread.
    unsafe { core::ptr::read_unaligned(a as usize as *const u32) }
}

/// `0x71db30`: `__thiscall(veh; A, rec)`, `ret 8`.
type MoveFn = unsafe extern "thiscall" fn(u32, u32, u32);

/// Calls the verified `0x71db30` with the game's `ecx` and arguments.
fn orig_move(veh: u32, agent: u32, rec: u32) {
    let g = ORIG_MOVE.load(Ordering::Acquire);
    if g != 0 {
        // SAFETY: `g` is the verified `0x71db30` (published before the
        // callee was); the same `ecx` and arguments as the game's call.
        unsafe {
            let h = core::mem::transmute::<usize, MoveFn>(g as usize);
            h(veh, agent, rec);
        }
    }
}

/// The callee of the delay stub's step 2 at `0x733ada` (without the micro
/// step).
///
/// ```text
/// push ecx; push ebx; push rec; push A; push ecx (veh)
/// call class_body@16                 ; reads, 0x71db30 for real, reads
/// pop ecx; ret 8                     ; ecx as it came
/// ```
///
/// # Safety
/// Only its address is published (`set_move_callee`); entered with
/// `0x71db30`'s frame by the delay stub.
#[unsafe(naked)]
pub unsafe extern "C" fn class_callee() {
    core::arch::naked_asm!(
        "push ecx",
        "push ebx",
        "push dword ptr [esp + 16]",
        "push dword ptr [esp + 16]",
        "push ecx",
        "call {body}",
        "pop ecx",
        "ret 8",
        body = sym class_body,
    )
}

/// The callee's body (`stdcall`, pops 16): `ebx` = pass C's entry. The
/// original always runs, exactly once.
///
/// # Safety
/// Only called by [`class_callee`] with the call's `ecx` and arguments.
unsafe extern "stdcall" fn class_body(veh: u32, agent: u32, rec: u32, ebx: u32) {
    let ct = live_state();
    if !ct.state.on() || !crate::delay_count::plausible(agent) {
        if ct.state.on() {
            ct.unread();
        }
        orig_move(veh, agent, rec);
        return;
    }
    let x = ct.before(&rd, veh, agent, ebx);
    orig_move(veh, agent, rec);
    ct.after(&rd, &x, agent, crate::delay_count::CLOCK.now().1, None);
}

/// With the micro step: the class time around the helper's R1 (called by
/// `micro_step::live::r1_body` when [`super::on`]). `r1` runs R1 into the
/// history sink and returns its result; when R1 hands the car back,
/// `orig` (the micro step's call of the verified `0x71db30` with the same
/// `ecx` and arguments: the call the R1 callee's tail jump would make)
/// runs here. Always done.
pub fn around_r1(
    veh: u32,
    agent: u32,
    ebx: u32,
    serial: u32,
    orig: &impl Fn(),
    r1: impl FnOnce(&mut crate::micro_step::history::Acc) -> bool,
) {
    let ct = live_state();
    let x = ct.before(&rd, veh, agent, ebx);
    let mut acc = crate::micro_step::history::Acc::default();
    let done = r1(&mut acc);
    if !done {
        orig();
    }
    ct.after(&rd, &x, agent, serial, Some(super::help_of(done, &acc)));
}

/// The leader-gap stub's forced-brake body (`stdcall`, pops 4): `args`
/// points to the call's stack arguments (`e`, `A`, ...). Entered with the
/// x87 stack as at the game's call and `xmm0..7` saved by the stub.
///
/// # Safety
/// Only called by the `0x73557a` stub with its own argument pointer.
pub unsafe extern "stdcall" fn forced_body(args: u32) {
    // SAFETY: the stub's own incoming stack arguments.
    let (e, a) = unsafe {
        (
            core::ptr::read_unaligned(args as usize as *const u32),
            core::ptr::read_unaligned((args as usize + 4) as *const u32),
        )
    };
    live_state().binding(&rd, e, a, crate::delay_count::CLOCK.now().1);
}

/// The look-ahead probe's body hook (`0x735547`): the call's arguments
/// `e`, `A` (one atomic load when off).
pub fn at_lookahead(e: u32, a: u32) {
    if super::forced_on() {
        live_state().binding(&rd, e, a, crate::delay_count::CLOCK.now().1);
    }
}

/// The callee's address.
#[must_use]
pub fn callee() -> u32 {
    let f: unsafe extern "C" fn() = class_callee;
    f as usize as u32
}

#[cfg(test)]
pub(crate) mod tests;
