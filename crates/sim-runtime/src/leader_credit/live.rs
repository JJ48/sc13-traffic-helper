//! The live leader-credit stub (x86 Windows): the naked stub at the
//! redirected call `0x73557a`, the Rust body it calls, and the frame-scope
//! calls of the slot-8 / slot-37 hooks.
//!
//! Register, flag and FP rules (§36.21):
//!
//! - the original `0x71f170` runs for real through [`ORIG`] with the
//!   eight stack arguments re-pushed and `ecx` as on entry;
//! - on return `st0` holds its gap and `eax`, `ecx`, `edx`, EFLAGS and
//!   `xmm0..7` are what it left: the stub saves `eax` / `ecx` / `edx` /
//!   EFLAGS on the stack and `xmm0..7` around the Rust body, and restores
//!   them all before `ret 0x20`; `ebx` / `esi` / `edi` / `ebp` are never
//!   written;
//! - the x87 stack: the gap is spilled (`fstp tbyte`, 80 bits) before the
//!   Rust call, so Rust runs with the x87 stack as the caller had it at the
//!   call (the ABI's state), and reloaded (`fld tbyte`) after it; the
//!   stub returns exactly one value more than at its entry, as the
//!   original does;
//! - `Keep` returns the original's 80-bit value bit for bit; `Add` adds
//!   the `f32` credit (`fadd`); `Drop` replaces it with `FLT_MAX`
//!   (`fstp st(0)`, `fld dword`) and writes `-1` through `pOut`, exactly
//!   the state the original leaves when it finds no leader [V].

use core::mem::offset_of;
use core::sync::atomic::{AtomicPtr, AtomicU32, Ordering};

use super::verify::{self, verify_block};
use super::{
    AFTER, AFTER_KEYS, ARGS, Action, CELLS_LIVE, FACTS, IDENT, LeaderCell, LeaderCells,
    LeaderState, MIN_PTR, STATE, evaluate_block, scope,
};
use crate::alt_block::ALT;
use crate::fast_step::FastIdent;

/// A cell that is never tripped (the default target of [`KILL_CELL`]).
static NEVER_TRIPPED: AtomicU32 = AtomicU32::new(0);
/// The kill switch's reason word, as the stub reads it (`!= 0` =
/// tripped). Bound to `crate::runtime::KILL` at install; the x86 tests
/// point it at their own cell.
pub static KILL_CELL: AtomicPtr<AtomicU32> =
    AtomicPtr::new(&NEVER_TRIPPED as *const AtomicU32 as *mut AtomicU32);
/// The verified original callee (`0x71f170`), written before the site is
/// patched and never cleared, so a stub that is still running keeps a
/// valid target.
pub static ORIG: AtomicU32 = AtomicU32::new(0);
/// `FLT_MAX` (`0x7F7FFFFF`), the value the original loads from
/// `0xd26ab0` when it finds no leader; the `Drop` path loads it from here.
pub static FLT_MAX_CELL: AtomicU32 = AtomicU32::new(FACTS.flt_max_bits);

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

// Offsets the stub addresses the statics and its own frame by.
const ACTIVE: usize = offset_of!(LeaderState, active);
const ID_THIS: usize = offset_of!(FastIdent, car_this);
const ID_TID: usize = offset_of!(FastIdent, main_tid);
const fn cell(c: LeaderCell) -> usize {
    offset_of!(LeaderCells, cells) + 4 * c as usize
}
/// `[esp + ARG_TOP]` is the last stack argument after `push ecx`.
const ARG_TOP: u32 = 4 + FACTS.stack_bytes;
/// Frame after the call and `pushfd; push eax; push edx; push ecx`.
const SAVED: usize = 16;
/// Then `sub esp, LOCALS`: `[esp]` gap bits / credit, `[esp+4]` the 80-bit
/// gap.
const LOCALS: usize = 16;
/// Then `sub esp, XMM` around the Rust call.
const XMM: usize = 128;
/// `this` (pushed first) and the stack arguments, with the locals.
const L_THIS: usize = LOCALS + SAVED;
const L_ARGS: usize = L_THIS + 8;
const L_OUT: usize = L_ARGS + 4 * FACTS.arg_out;
const L_ENTRY: usize = L_ARGS + 4 * FACTS.arg_entry;
/// With the `xmm` save area as well.
const X_BITS: usize = XMM;
const X_THIS: usize = XMM + L_THIS;
const X_ARGS: usize = XMM + L_ARGS;

const _: () = assert!(ARG_TOP == 36 && L_ARGS == 40 && L_OUT == 68 && X_ARGS == 168);
/// §36.59: the class time's forced-brake switch.
const CT_FORCED: usize = offset_of!(crate::class_time::ClassState, forced);
const _: () = assert!(ARGS == 8);

/// §36.30: one stub per body. The template is the §36.21 stub; only the
/// Rust body it calls differs, so the stub selected at install decides the
/// variant and no path tests a setting: [`leader_gap_stub`] (the §36.21
/// body, unchanged), [`leader_gap_stub_noalt`] (`SC13_LEADER_CREDIT_ALT=0`),
/// [`leader_gap_stub_verify`] and [`leader_gap_stub_verify_noalt`]
/// (`SC13_LEADER_CREDIT_VERIFY=1`).
macro_rules! gap_stub {
    ($(#[$doc:meta])* $name:ident, $body:ident) => {
        $(#[$doc])*
        #[unsafe(naked)]
        pub unsafe extern "C" fn $name() {
            core::arch::naked_asm!(
                "push ecx",
                "push dword ptr [esp + {top}]",
                "push dword ptr [esp + {top}]",
                "push dword ptr [esp + {top}]",
                "push dword ptr [esp + {top}]",
                "push dword ptr [esp + {top}]",
                "push dword ptr [esp + {top}]",
                "push dword ptr [esp + {top}]",
                "push dword ptr [esp + {top}]",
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
                "cmp dword ptr [esp], {fltmax}",
                "je 6f",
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
                // §36.59 Part 2: the class time's forced brakes (one cmp
                // when off; x87 spilled, xmm saved, eax / edx free).
                "cmp dword ptr [{ct} + {ct_forced}], 0",
                "je 31f",
                "lea eax, [esp + {x_args}]",
                "push eax",
                "call {fb}",
                "31:",
                "lea eax, [esp + {x_args}]",
                "push dword ptr [esp + {x_bits}]",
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
                "cmp edx, {act_add}",
                "je 2f",
                "cmp edx, {act_drop}",
                "jne 5f",
                "fstp st(0)",
                "fld dword ptr [{fmax}]",
                "mov eax, dword ptr [esp + {l_out}]",
                "mov dword ptr [eax], -1",
                "jmp 5f",
                "2:",
                "mov dword ptr [esp], eax",
                "fadd dword ptr [esp]",
                "5:",
                "add esp, {locals}",
                "4:",
                "pop ecx",
                "pop edx",
                "pop eax",
                "popfd",
                "lea esp, [esp + 4]",
                "ret {pop}",
                // No leader in reach: st0 untouched; the follower's last call was
                // not credited.
                "6:",
                // §36.59 Part 2 on the no-leader path too (block 3 below).
                "cmp dword ptr [{ct} + {ct_forced}], 0",
                "jne 3f",
                "60:",
                "inc dword ptr [{cells} + {c_fltmax}]",
                "mov eax, dword ptr [esp + {l_entry}]",
                "cmp eax, {minptr}",
                "jb 5b",
                "mov eax, dword ptr [eax + {eidx}]",
                "cmp eax, {keys}",
                "jae 5b",
                "mov byte ptr [{after} + eax], 0",
                "jmp 5b",
                "7:",
                "lock inc dword ptr [{cells} + {c_inactive}]",
                "jmp 4b",
                "8:",
                "lock inc dword ptr [{cells} + {c_other}]",
                "jmp 4b",
                "9:",
                "lock inc dword ptr [{cells} + {c_thread}]",
                "jmp 4b",
                // §36.59: the no-leader path with the forced brakes counted:
                // st0 spilled (80 bits) and reloaded, xmm0..7 kept.
                "3:",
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
                "lea eax, [esp + {x_args}]",
                "push eax",
                "call {fb}",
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
                "jmp 60b",
                orig = sym ORIG,
                st = sym STATE,
                kill = sym KILL_CELL,
                id = sym IDENT,
                cells = sym CELLS_LIVE,
                after = sym AFTER,
                fmax = sym FLT_MAX_CELL,
                body = sym $body,
                ct = sym crate::class_time::STATE,
                fb = sym crate::class_time::live::forced_body,
                ct_forced = const CT_FORCED,
                top = const ARG_TOP,
                active = const ACTIVE,
                idthis = const ID_THIS,
                idtid = const ID_TID,
                s_this = const SAVED,
                locals = const LOCALS,
                xmm = const XMM,
                x_args = const X_ARGS,
                x_bits = const X_BITS,
                // `this` is read after two pushes (gap bits, &args): +8.
                x_this8 = const X_THIS + 8,
                l_out = const L_OUT,
                l_entry = const L_ENTRY,
                fltmax = const FACTS.flt_max_bits,
                act_add = const Action::Add as u32,
                act_drop = const Action::Drop as u32,
                minptr = const MIN_PTR,
                eidx = const FACTS.entry_idx,
                keys = const AFTER_KEYS,
                pop = const FACTS.stack_bytes,
                c_calls = const cell(LeaderCell::Calls),
                c_fltmax = const cell(LeaderCell::FltMax),
                c_inactive = const cell(LeaderCell::Inactive),
                c_other = const cell(LeaderCell::OtherThis),
                c_thread = const cell(LeaderCell::Thread),
            )
        }
    };
}

gap_stub!(
    /// The stub at the redirected `call 0x71f170` (`0x73557a`).
    ///
    /// Entered with the original's exact frame: `ecx` = the vehicle, `[esp]`
    /// = the return address into `0x735300`, the eight arguments above it.
    ///
    /// ```text
    /// push ecx; push [esp+36] ×8; call [ORIG]      ; the original, for real
    /// pushfd; push eax; push edx; push ecx         ; what it left
    /// active? kill switch clear? ecx == cartraffic? main thread?  else count, out
    /// inc calls; sub esp,16; fst dword [esp]
    /// FLT_MAX? → (§36.59 forced on: fstp tbyte [esp+4]; save xmm0..7;
    ///            forced_body(&args); restore; fld tbyte [esp+4])
    ///            inc no-leader, clear the follower's after-credit byte, out
    /// fstp tbyte [esp+4]; save xmm0..7
    /// §36.59 forced on? forced_body(&args)          ; stdcall, bits 15 / 16
    /// edx:eax = body(this, &args, gap bits)        ; stdcall
    /// restore xmm0..7; fld tbyte [esp+4]
    /// edx = 1: fadd dword (eax)  |  edx = 2: fstp st0; fld FLT_MAX; [pOut] = -1
    /// out: pop ecx; pop edx; pop eax; popfd; lea esp,[esp+4]; ret 0x20
    /// ```
    ///
    /// # Safety
    /// Never called from Rust except by the x86 tests: only its address is
    /// written into the game's code.
    leader_gap_stub,
    body
);
gap_stub!(
    /// §36.30 [`leader_gap_stub`] calling [`body_noalt`]
    /// (`SC13_LEADER_CREDIT_ALT=0`: the credit in both phases).
    ///
    /// # Safety
    /// As [`leader_gap_stub`].
    leader_gap_stub_noalt,
    body_noalt
);
gap_stub!(
    /// §36.30 [`leader_gap_stub`] calling [`body_verify`]
    /// (`SC13_LEADER_CREDIT_VERIFY=1`).
    ///
    /// # Safety
    /// As [`leader_gap_stub`].
    leader_gap_stub_verify,
    body_verify
);
gap_stub!(
    /// §36.30 [`leader_gap_stub`] calling [`body_verify_noalt`] (both
    /// settings).
    ///
    /// # Safety
    /// As [`leader_gap_stub`].
    leader_gap_stub_verify_noalt,
    body_verify_noalt
);

/// A raw read of a field of an object the original has just used.
fn rd(a: u32) -> u32 {
    // SAFETY: only called by `evaluate` on the vehicle's, the agents' and
    // the entry's fields after its pointer checks; the original
    // `0x71f170` dereferenced these objects in this very call, on this
    // thread.
    unsafe { core::ptr::read_unaligned(a as usize as *const u32) }
}

/// The fail-closed read of the lane-end table word (the only memory the
/// original did not just use): the per-tick `VirtualQuery` cache.
fn rd_checked(a: u32) -> Option<u32> {
    crate::memory::live::with_tick_memory(|m| crate::memory::EngineMemoryExt::read_pod::<u32>(m, a))
}

/// The stub's Rust body (`stdcall`, pops 12): reads the arguments and the
/// fields, decides, counts. Returns `edx:eax` = (action, credit bits).
/// §36.27: in an OFF block with a strength above 0, the result untouched
/// ([`super::alt_off`], decided before the guards; §36.29: only the gap
/// classes are counted).
/// No allocation, lock, panic path or logging; runs with the x87 stack as
/// at the game's call and the game's MXCSR (SSE arithmetic only on values
/// checked finite and bounded).
///
/// # Safety
/// Only called by [`leader_gap_stub`] with the verified cartraffic `veh`
/// and a pointer to the call's eight stack arguments.
unsafe extern "stdcall" fn body(veh: u32, args: u32, gap_bits: u32) -> u64 {
    let mut a = [0u32; ARGS];
    for (i, d) in (0u32..).zip(a.iter_mut()) {
        // SAFETY: the stub's own incoming stack arguments.
        *d = unsafe { core::ptr::read_unaligned((args + 4 * i) as usize as *const u32) };
    }
    let s = STATE.settings();
    evaluate_block(
        ALT.is_off(),
        &CELLS_LIVE,
        &AFTER,
        &rd,
        &rd_checked,
        veh,
        &a,
        gap_bits,
        &s,
    )
    .encode()
}

/// The arguments of the call (the stub's own incoming stack words).
///
/// # Safety
/// `args` points to the call's eight stack arguments.
#[inline(always)]
unsafe fn args_of(args: u32) -> [u32; ARGS] {
    let mut a = [0u32; ARGS];
    for (i, d) in (0u32..).zip(a.iter_mut()) {
        // SAFETY: the stub's own incoming stack arguments.
        *d = unsafe { core::ptr::read_unaligned((args + 4 * i) as usize as *const u32) };
    }
    a
}

/// §36.30 [`body`] for `SC13_LEADER_CREDIT_ALT=0`: never the OFF path;
/// [`evaluate_block`] with `off = false` in both phases (the frame's phase
/// still labels the per-phase totals at the frame's end).
///
/// # Safety
/// As [`body`] (called by [`leader_gap_stub_noalt`]).
unsafe extern "stdcall" fn body_noalt(veh: u32, args: u32, gap_bits: u32) -> u64 {
    // SAFETY: as in `body`.
    let a = unsafe { args_of(args) };
    let s = STATE.settings();
    // Own closures: a separate instance of the generic path, so `body`'s
    // instance keeps its single caller and its §36.29 listing.
    evaluate_block(
        false,
        &CELLS_LIVE,
        &AFTER,
        &|x| rd(x),
        &|x| rd_checked(x),
        veh,
        &a,
        gap_bits,
        &s,
    )
    .encode()
}

/// §36.30: the verify bodies' common part ([`verify_block`]: the same
/// decision and cells as [`body`], then the comparison and the record).
///
/// # Safety
/// As [`body`].
#[inline(always)]
unsafe fn verify_body(off: bool, veh: u32, args: u32, gap_bits: u32) -> u64 {
    // SAFETY: as in `body`.
    let a = unsafe { args_of(args) };
    let s = STATE.settings();
    // Own closures, as in `body_noalt`.
    verify_block(
        &verify::scope(),
        off,
        &CELLS_LIVE,
        &AFTER,
        &|x| rd(x),
        &|x| rd_checked(x),
        veh,
        &a,
        gap_bits,
        &s,
    )
    .encode()
}

/// §36.30 [`body`] with the verify mode (the credit alternated).
///
/// # Safety
/// As [`body`] (called by [`leader_gap_stub_verify`]).
unsafe extern "stdcall" fn body_verify(veh: u32, args: u32, gap_bits: u32) -> u64 {
    // SAFETY: as in `body`.
    unsafe { verify_body(ALT.is_off(), veh, args, gap_bits) }
}

/// §36.30 [`body_noalt`] with the verify mode.
///
/// # Safety
/// As [`body`] (called by [`leader_gap_stub_verify_noalt`]).
unsafe extern "stdcall" fn body_verify_noalt(veh: u32, args: u32, gap_bits: u32) -> u64 {
    // SAFETY: as in `body`.
    unsafe { verify_body(false, veh, args, gap_bits) }
}

/// The stub's address (the §36.21 stub).
#[must_use]
pub fn stub() -> u32 {
    stub_for(false, true)
}

/// §36.30: the address of the stub variant for the verify mode and the
/// credit's alternation (`alt` = `SC13_LEADER_CREDIT_ALT`, default
/// `true`).
#[must_use]
pub fn stub_for(verify: bool, alt: bool) -> u32 {
    let f: unsafe extern "C" fn() = match (verify, alt) {
        (false, true) => leader_gap_stub,
        (false, false) => leader_gap_stub_noalt,
        (true, true) => leader_gap_stub_verify,
        (true, false) => leader_gap_stub_verify_noalt,
    };
    f as usize as u32
}

/// `true` while armed (one atomic load).
#[must_use]
pub fn bound() -> bool {
    STATE.armed()
}

/// Slot-8 hook, before the cartraffic original: active when armed, `this`
/// the recorded cartraffic object on the main thread and the kill switch
/// clear. One atomic load when not armed.
pub fn frame_begin(this: u32) -> bool {
    if !STATE.armed() {
        return false;
    }
    scope().begin(this, crate::fast_step::live::current_tid(), kill_tripped())
}

/// Slot-8 hook, after the original: inactive, cells folded (only for the
/// frame that began; another vehicle's frame on another thread never
/// touches the switch).
pub fn frame_end(began: bool) {
    if began {
        // §36.28: with the alternation, also into the frame's phase.
        let alt = &crate::alt_block::ALT;
        scope().end_phase(true, alt.configured().then(|| alt.is_off()));
        // §36.30: the verify cells, only while the verify mode is armed.
        if verify::live_on() {
            verify::scope().fold();
        }
    }
}

/// Slot-8 hook post-tick (handler read) and slot-37 stub (cartraffic
/// plan): records the cartraffic identity.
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
