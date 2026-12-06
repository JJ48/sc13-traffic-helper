//! The live look-ahead probe stub (x86 Windows) at `0x735547` (`call
//! 0x730fb0`), its Rust body and the frame-scope calls.
//!
//! Register, flag and FP rules (as the §36.21 stub at `0x73557a`):
//!
//! - the original `0x730fb0` runs for real through [`ORIG`] with the six
//!   stack arguments re-pushed and `ecx` as on entry (`ret 0x18`);
//! - on return `st0` holds its gap and `eax`, `ecx`, `edx`, EFLAGS and
//!   `xmm0..7` are what it left: the stub saves `eax` / `ecx` / `edx` /
//!   EFLAGS on the stack and `xmm0..7` around the Rust body and restores
//!   them all before `ret 0x18`; `ebx` / `esi` / `edi` / `ebp` are never
//!   written. Which registers are live after `0x735547` (the next
//!   instruction is `0x73554c jmp 0x73557f`, then `fstp [esp+0x1c]`) is
//!   **to be checked at the Windows gate**; the stub keeps every one;
//! - the x87 stack: the result is spilled (`fst dword` for the body,
//!   `fstp tbyte`, 80 bits) before the Rust call, so Rust runs with the
//!   x87 stack as the caller had it at the call, and reloaded (`fld
//!   tbyte`) after it: the stub returns exactly one value more than at its
//!   entry, bit for bit the original's. That the original always returns
//!   one value in `st0` (every path ends in `fld; ret 0x18`) is [V] for the
//!   path at `0x73193f` and **to be checked at the Windows gate** for any
//!   other return.

use core::mem::offset_of;
use core::sync::atomic::{AtomicPtr, AtomicU32, Ordering};

use super::{
    C_CALLS, C_INACTIVE, C_OTHER, C_THREAD, CELLS_LIVE, IDENT, LookCells, LookState, STATE,
    classify, f, record, scope,
};
use crate::fast_step::FastIdent;

/// A cell that is never tripped (the default target of [`KILL_CELL`]).
static NEVER_TRIPPED: AtomicU32 = AtomicU32::new(0);
/// The kill switch's reason word, as the stub reads it.
pub static KILL_CELL: AtomicPtr<AtomicU32> =
    AtomicPtr::new(&NEVER_TRIPPED as *const AtomicU32 as *mut AtomicU32);
/// The verified `0x730fb0`, written before the site is patched and never
/// cleared.
pub static ORIG: AtomicU32 = AtomicU32::new(0);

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

const ACTIVE: usize = offset_of!(LookState, active);
const ID_THIS: usize = offset_of!(FastIdent, car_this);
const ID_TID: usize = offset_of!(FastIdent, main_tid);
const fn cell(i: usize) -> usize {
    offset_of!(LookCells, cells) + 4 * i
}
/// Stack bytes of the arguments.
const POP: usize = f::STACK_BYTES as usize;
/// After `push ecx` the last argument is at `[esp + TOP]`.
const TOP: usize = 4 + POP;
/// After the call and `pushfd; push eax; push edx; push ecx`: `this`, then
/// the return address, then the arguments.
const S_THIS: usize = 16;
const S_ARGS: usize = S_THIS + 8;
/// Then `sub esp, LOCALS`: `[esp]` the result's `f32` bits, `[esp+4]` the
/// 80-bit result.
const LOCALS: usize = 16;
/// Then `sub esp, XMM` around the Rust call.
const XMM: usize = 128;
const X_BITS: usize = XMM;
const X_THIS: usize = XMM + LOCALS + S_THIS;
const X_ARGS: usize = XMM + LOCALS + S_ARGS;
const _: () = assert!(TOP == 28 && POP == 4 * f::ARGS && X_ARGS == 168);

/// The stub at the redirected `call 0x730fb0` (`0x735547`).
///
/// ```text
/// push ecx; push [esp+28] ×6; call [ORIG]        ; the original, for real
/// pushfd; push eax; push edx; push ecx           ; what it left
/// active? kill switch clear? ecx == cartraffic? main thread?  else count, out
/// inc calls; sub esp,16; fst dword [esp]; fstp tbyte [esp+4]
/// save xmm0..7; body(this, &args, result bits)   ; stdcall
/// restore xmm0..7; fld tbyte [esp+4]; add esp,16
/// out: pop ecx; pop edx; pop eax; popfd; lea esp,[esp+4]; ret 0x18
/// ```
///
/// # Safety
/// Never called from Rust except by the x86 tests: only its address is
/// written into the game's code, entered with `0x730fb0`'s frame.
#[unsafe(naked)]
pub unsafe extern "C" fn lookahead_stub() {
    core::arch::naked_asm!(
        "push ecx",
        ".rept {args}",
        "push dword ptr [esp + {top}]",
        ".endr",
        "call dword ptr [{orig}]",
        "pushfd",
        "push eax",
        "push edx",
        "push ecx",
        "cmp dword ptr [{st} + {active}], 0",
        "je 7f",
        "mov eax, dword ptr [{kill}]",
        "cmp dword ptr [eax], 0",
        "jne 7f",
        "mov eax, dword ptr [esp + {s_this}]",
        "cmp eax, dword ptr [{id} + {idthis}]",
        "jne 8f",
        "mov eax, dword ptr fs:[0x24]",
        "cmp eax, dword ptr [{id} + {idtid}]",
        "jne 9f",
        "inc dword ptr [{cells} + {c_calls}]",
        "sub esp, {locals}",
        "fst dword ptr [esp]",
        "fstp tbyte ptr [esp + 4]",
        "sub esp, {xmm}",
        "movdqu xmmword ptr [esp], xmm0",
        "movdqu xmmword ptr [esp + 16], xmm1",
        "movdqu xmmword ptr [esp + 32], xmm2",
        "movdqu xmmword ptr [esp + 48], xmm3",
        "movdqu xmmword ptr [esp + 64], xmm4",
        "movdqu xmmword ptr [esp + 80], xmm5",
        "movdqu xmmword ptr [esp + 96], xmm6",
        "movdqu xmmword ptr [esp + 112], xmm7",
        "push dword ptr [esp + {x_bits}]",
        "lea eax, [esp + {x_args4}]",
        "push eax",
        "push dword ptr [esp + {x_this8}]",
        "call {body}",
        "movdqu xmm0, xmmword ptr [esp]",
        "movdqu xmm1, xmmword ptr [esp + 16]",
        "movdqu xmm2, xmmword ptr [esp + 32]",
        "movdqu xmm3, xmmword ptr [esp + 48]",
        "movdqu xmm4, xmmword ptr [esp + 64]",
        "movdqu xmm5, xmmword ptr [esp + 80]",
        "movdqu xmm6, xmmword ptr [esp + 96]",
        "movdqu xmm7, xmmword ptr [esp + 112]",
        "add esp, {xmm}",
        "fld tbyte ptr [esp + 4]",
        "add esp, {locals}",
        "4:",
        "pop ecx",
        "pop edx",
        "pop eax",
        "popfd",
        "lea esp, [esp + 4]",
        "ret {pop}",
        "7:",
        "lock inc dword ptr [{cells} + {c_inactive}]",
        "jmp 4b",
        "8:",
        "lock inc dword ptr [{cells} + {c_other}]",
        "jmp 4b",
        "9:",
        "lock inc dword ptr [{cells} + {c_thread}]",
        "jmp 4b",
        orig = sym ORIG,
        st = sym STATE,
        kill = sym KILL_CELL,
        id = sym IDENT,
        cells = sym CELLS_LIVE,
        body = sym body,
        args = const f::ARGS,
        top = const TOP,
        active = const ACTIVE,
        idthis = const ID_THIS,
        idtid = const ID_TID,
        s_this = const S_THIS,
        locals = const LOCALS,
        xmm = const XMM,
        x_bits = const X_BITS,
        // After one push (the bits): +4; after two (bits, &args): +8.
        x_args4 = const X_ARGS + 4,
        x_this8 = const X_THIS + 8,
        pop = const POP,
        c_calls = const cell(C_CALLS),
        c_inactive = const cell(C_INACTIVE),
        c_other = const cell(C_OTHER),
        c_thread = const cell(C_THREAD),
    )
}

/// A raw read (§36.25 Part C: no `VirtualQuery` per car). The body reads
/// the follower `A` and its entry, which `0x735300` dereferenced a moment
/// ago and passed to the look-ahead, `veh`, and the agent map's buckets
/// and nodes (each checked plausible first), which the look-ahead's own
/// caller walked in this pass (`0x728e30` at `0x7353f6`).
fn rd(a: u32) -> u32 {
    // SAFETY: see above; on the game's main thread, inside its call.
    unsafe { core::ptr::read_unaligned(a as usize as *const u32) }
}

/// The stub's Rust body (`stdcall`, pops 12): classifies and counts. No
/// allocation, lock, panic path or logging.
///
/// # Safety
/// Only called by [`lookahead_stub`] with `ecx` of the call, a pointer to
/// the call's six stack arguments and the result's `f32` bits.
unsafe extern "stdcall" fn body(this: u32, at: u32, bits: u32) {
    let mut a = [0u32; f::ARGS];
    for (i, d) in (0u32..).zip(a.iter_mut()) {
        // SAFETY: the stub's own incoming stack arguments.
        *d = unsafe { core::ptr::read_unaligned((at + 4 * i) as usize as *const u32) };
    }
    let o = classify(&rd, this, &a, bits, &crate::micro_step::helped_last);
    record(&CELLS_LIVE, &o);
    // §36.59 Part 2: bits 15 / 16 of the follower (`e`, `A` = the first two
    // arguments; one atomic load when the class time is off).
    crate::class_time::live::at_lookahead(a[0], a[1]);
}

/// The stub's address.
#[must_use]
pub fn stub() -> u32 {
    let f: unsafe extern "C" fn() = lookahead_stub;
    f as usize as u32
}

/// `true` while armed.
#[must_use]
pub fn bound() -> bool {
    STATE.armed()
}

/// Slot-8 hook, before the cartraffic original.
pub fn frame_begin(this: u32) -> bool {
    if !STATE.armed() {
        return false;
    }
    scope().begin(this, crate::fast_step::live::current_tid(), kill_tripped())
}

/// Slot-8 hook, after the original.
pub fn frame_end(began: bool) {
    if began {
        scope().end(true);
    }
}

/// Slot-8 hook post-tick and slot-37 stub: records the cartraffic
/// identity.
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
