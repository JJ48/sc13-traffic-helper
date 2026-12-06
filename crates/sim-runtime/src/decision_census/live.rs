//! The live census bodies the §36.37 head-release stubs call after their
//! original (x86 Windows): the walk's stop query `0x730176` and its turn /
//! merge gate `0x7301ae`. Each is `stdcall`, returns the `eax` the stub
//! goes on with (the original's; with the §36.58.11 walk freeze, at a piece
//! after the first, possibly a forced hold), and is entered only while
//! [`super::CensusState::on`] is set (one `cmp` in the stub).
//!
//! Register rules (§36.37 liveness, [V] from the image): at both sites
//! only the return register is live after the call; `ecx`, `edx`, EFLAGS
//! and `xmm0..7` are dead, so the stdcall body may clobber them; `ebx` /
//! `esi` / `edi` / `ebp` are kept by the Rust ABI. No x87 arithmetic, no
//! allocation, no lock, no panic path, no logging.
//!
//! The delay count's bodies (`delay_count::live::post`, `move_body`,
//! `lean_body`) call the portable census directly.

use super::live_state;

/// A raw read of a field of the entry the walk is using at this call
/// (after the body's pointer check).
fn rd(a: u32) -> u32 {
    // SAFETY: only called by the census on `plausible` pointers plus a
    // field offset: the gate's own entry argument, which the game
    // dereferences in this very call, on this thread.
    unsafe { core::ptr::read_unaligned(a as usize as *const u32) }
}

/// The stop query's census body (`stdcall`, pops 16): `agent` = `ebp`,
/// `nd` / `link` = the call's two arguments, `eax` = the original's
/// result. Returns the `eax` the stub returns: the original's, or with
/// `SC13_DECISION_FREEZE=walk` a forced hold (`al = 1`, upper bytes kept).
///
/// # Safety
/// Only called by `head_release::live::stop_query_stub`.
pub unsafe extern "stdcall" fn walk_stop_body(agent: u32, nd: u32, link: u32, eax: u32) -> u32 {
    live_state().walk_stop(agent, nd, link, eax)
}

/// The gate's census body (`stdcall`, pops 20): the call's first four
/// arguments `(e, A, link, dir)` and the original's `eax`. Returns the
/// `eax` the stub returns (as [`walk_stop_body`]).
///
/// # Safety
/// Only called by `head_release::live::turn_stub`.
pub unsafe extern "stdcall" fn walk_gate_body(
    e: u32,
    agent: u32,
    link: u32,
    dir: u32,
    eax: u32,
) -> u32 {
    live_state().walk_gate(&rd, e, agent, (link, dir), eax)
}
