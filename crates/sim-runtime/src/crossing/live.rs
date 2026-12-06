//! The live crossing-counter stub (x86 Windows) at `0x73478f` (`call
//! 0x71f7f0`), its Rust body and the frame-scope calls.
//!
//! The original runs for real with its four arguments re-pushed and `ecx`
//! as on entry; `eax` (the `al` result), `ecx`, `edx`, EFLAGS and
//! `xmm0..7` come back as it left them; `ebx` / `esi` / `edi` / `ebp` are
//! never written; the x87 stack is never touched (the body runs only when
//! the x87 depth is unchanged). `esi` is read at entry: at this one call
//! site it holds the car's agent [V].

use core::mem::offset_of;
use core::sync::atomic::{AtomicPtr, AtomicU32, Ordering};

use super::{
    ARGS, CELLS_LIVE, CrossingCell, CrossingCells, CrossingState, IDENT, STATE, classify, record,
    scope,
};
use crate::fast_step::FastIdent;

/// A cell that is never tripped (the default target of [`KILL_CELL`]).
static NEVER_TRIPPED: AtomicU32 = AtomicU32::new(0);
/// The kill switch's reason word, as the stub reads it.
pub static KILL_CELL: AtomicPtr<AtomicU32> =
    AtomicPtr::new(&NEVER_TRIPPED as *const AtomicU32 as *mut AtomicU32);
/// The verified `0x71f7f0`, written before the site is patched and never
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

const ACTIVE: usize = offset_of!(CrossingState, active);
const ID_THIS: usize = offset_of!(FastIdent, car_this);
const ID_TID: usize = offset_of!(FastIdent, main_tid);
const fn cell(c: CrossingCell) -> usize {
    offset_of!(CrossingCells, cells) + 4 * c as usize
}
const XMM: usize = 128;
const POP: usize = 4 * ARGS;
/// After `sub esp, 4; push esi; push ecx` the last argument is at
/// `[esp + TOP]`.
const TOP: usize = 12 + POP;
/// After the call and `pushfd; push eax; push edx; push ecx`.
const Q_EAX: usize = 8;
const Q_THIS: usize = 16;
const Q_ESI: usize = 20;
const Q_SW: usize = 24;
const Q_ARGS: usize = 32;
const _: () = assert!(TOP == 28 && POP == 16);

/// The crossing stub as one template: [`crossing_stub`] and
/// [`crossing_stub_headway`] differ only in the Rust body they call.
macro_rules! crossing_stub {
    ($(#[$m:meta])* $name:ident, $body:path) => {
        $(#[$m])*
        ///
        /// # Safety
        /// Never called from Rust except by the x86 tests: only its address
        /// is written into the game's code, entered with `0x71f7f0`'s frame.
        #[unsafe(naked)]
        pub unsafe extern "C" fn $name() {
            core::arch::naked_asm!(
                "sub esp, 4",
                "fnstsw word ptr [esp]",
                "push esi",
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
                "mov eax, dword ptr [esp + {q_this}]",
                "cmp eax, dword ptr [{id} + {idthis}]",
                "jne 8f",
                "mov eax, dword ptr fs:[0x24]",
                "cmp eax, dword ptr [{id} + {idtid}]",
                "jne 9f",
                "inc dword ptr [{cells} + {c_calls}]",
                "fnstsw ax",
                "xor ax, word ptr [esp + {q_sw}]",
                "test eax, 0x3800",
                "jnz 6f",
                "sub esp, {xmm}",
                "movdqu xmmword ptr [esp], xmm0",
                "movdqu xmmword ptr [esp + 16], xmm1",
                "movdqu xmmword ptr [esp + 32], xmm2",
                "movdqu xmmword ptr [esp + 48], xmm3",
                "movdqu xmmword ptr [esp + 64], xmm4",
                "movdqu xmmword ptr [esp + 80], xmm5",
                "movdqu xmmword ptr [esp + 96], xmm6",
                "movdqu xmmword ptr [esp + 112], xmm7",
                "push dword ptr [esp + {x_eax}]",
                "lea eax, [esp + {x_args4}]",
                "push eax",
                "push dword ptr [esp + {x_esi8}]",
                "push dword ptr [esp + {x_this12}]",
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
                "4:",
                "pop ecx",
                "pop edx",
                "pop eax",
                "popfd",
                "lea esp, [esp + 12]",
                "ret {pop}",
                "6:",
                "inc dword ptr [{cells} + {c_x87}]",
                "jmp 4b",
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
                body = sym $body,
                args = const ARGS,
                top = const TOP,
                active = const ACTIVE,
                idthis = const ID_THIS,
                idtid = const ID_TID,
                q_this = const Q_THIS,
                q_sw = const Q_SW,
                xmm = const XMM,
                x_eax = const XMM + Q_EAX,
                x_args4 = const XMM + Q_ARGS + 4,
                x_esi8 = const XMM + Q_ESI + 8,
                x_this12 = const XMM + Q_THIS + 12,
                pop = const POP,
                c_calls = const cell(CrossingCell::Calls),
                c_x87 = const cell(CrossingCell::X87),
                c_inactive = const cell(CrossingCell::Inactive),
                c_other = const cell(CrossingCell::OtherThis),
                c_thread = const cell(CrossingCell::Thread),
            )
        }
    };
}

crossing_stub!(
    /// The stub at `0x73478f`.
    ///
    /// ```text
    /// sub esp,4; fnstsw [esp]; push esi; push ecx    ; status word, the agent, this
    /// push [esp+28] ×4; call [ORIG]                  ; 0x71f7f0, for real
    /// pushfd; push eax; push edx; push ecx           ; what it left
    /// active? kill switch clear? this == cartraffic? main thread?  else count, out
    /// inc calls; x87 depth changed? count, out
    /// save xmm0..7; body(this, esi, &args, eax)      ; stdcall
    /// restore xmm0..7
    /// out: pop ecx; pop edx; pop eax; popfd; lea esp,[esp+12]; ret 0x10
    /// ```
    crossing_stub,
    body
);

crossing_stub!(
    /// §36.34: [`crossing_stub`] with [`body_headway`] (the same
    /// instructions; only the called body differs).
    crossing_stub_headway,
    body_headway
);

/// A raw read of the agent's words (§36.25 Part C: no `VirtualQuery` per
/// car). `classify` reads only after its pointer check (plausible,
/// aligned); [V, §36.23 "Crossing site"] the instruction before the
/// argument pushes at this one site is `movsx eax, byte ptr [esi+0x1d2]`,
/// so the game has just dereferenced `esi` as the agent, and the lane-byte
/// guard keeps a foreign `esi` a doubt.
fn rd(a: u32) -> Option<u32> {
    // SAFETY: see above; `a` = `esi` + a field offset of the agent the game
    // dereferenced a moment ago on this thread.
    Some(unsafe { core::ptr::read_unaligned(a as usize as *const u32) })
}

/// The stub's Rust body (`stdcall`, pops 16): classifies and counts. No
/// allocation, lock, panic path or logging.
///
/// # Safety
/// Only called by [`crossing_stub`] with a pointer to the call's stack
/// arguments.
unsafe extern "stdcall" fn body(_veh: u32, agent: u32, at: u32, result: u32) {
    let mut a = [0u32; ARGS];
    for (i, d) in (0u32..).zip(a.iter_mut()) {
        // SAFETY: the stub's own incoming stack arguments.
        *d = unsafe { core::ptr::read_unaligned((at + 4 * i) as usize as *const u32) };
    }
    let o = classify(&rd, agent, &a, result);
    record(&CELLS_LIVE, &o);
    if o.crossing {
        // §36.47 B: the crossing for the delay count's cars per green.
        let flags = rd(agent.wrapping_add(super::FACTS.flags)).unwrap_or(0);
        crate::delay_count::flow::live_crossing(&a, flags);
    }
}

/// §36.34: [`body`], then the crossing's headway
/// ([`super::headway::record_live`], nothing while the headway is unbound).
/// The same classification and counts as [`body`]; its own function, so
/// [`body`] keeps its single caller and its listing. No allocation, lock,
/// panic path or logging.
///
/// # Safety
/// Only called by [`crossing_stub_headway`] with a pointer to the call's
/// stack arguments.
unsafe extern "stdcall" fn body_headway(_veh: u32, agent: u32, at: u32, result: u32) {
    let mut a = [0u32; ARGS];
    for (i, d) in (0u32..).zip(a.iter_mut()) {
        // SAFETY: the stub's own incoming stack arguments.
        *d = unsafe { core::ptr::read_unaligned((at + 4 * i) as usize as *const u32) };
    }
    let o = classify(&rd, agent, &a, result);
    record(&CELLS_LIVE, &o);
    if o.crossing {
        // §36.34: the flags word `classify` has just read (bit 10: in a
        // box), raw for the same reason.
        let flags = rd(agent.wrapping_add(super::FACTS.flags)).unwrap_or(0);
        super::headway::record_live(&a, agent, flags, o.run);
        crate::delay_count::flow::live_crossing(&a, flags);
    }
}

/// The stub's address.
#[must_use]
pub fn stub() -> u32 {
    let f: unsafe extern "C" fn() = crossing_stub;
    f as usize as u32
}

/// §36.34: the stub to install (`headway`: [`crossing_stub_headway`]).
#[must_use]
pub fn stub_for(headway: bool) -> u32 {
    if headway {
        let f: unsafe extern "C" fn() = crossing_stub_headway;
        f as usize as u32
    } else {
        stub()
    }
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
        // §36.28: with the alternation, also into the frame's phase.
        let alt = &crate::alt_block::ALT;
        scope().end_phase(true, alt.configured().then(|| alt.is_off()));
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
