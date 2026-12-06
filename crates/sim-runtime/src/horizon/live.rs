//! The live horizon stubs (x86 Windows): the stage-1 stubs at the
//! pre-pass calls of `0x72e2c0` (reader `all`), the swap stubs around the
//! curve look-ahead `0x71f530` and the stop-line walk `0x72fbc0` (readers
//! `curve`, `stopline`, `stopline_box`), their Rust bodies, and the
//! frame-scope calls of the slot-8 / slot-37 hooks. §36.25: the links
//! stage-1 stub also takes the group speed sample, and is installed alone
//! (sample-only, never writing the horizon) when the sampler is on without
//! `all`; with `SC13_HORIZON_GROUPS=1` every body applies its reader only
//! to the cars of the reader's group.
//!
//! Register, flag and FP rules (§36.23):
//!
//! - every original runs for real with its stack arguments re-pushed and
//!   `ecx` as on entry; the swap stubs also give it `eax`, `edx` and EFLAGS
//!   as on entry;
//! - on return `eax`, `ecx`, `edx`, EFLAGS and `xmm0..7` are what the
//!   original left: saved on the stack, `xmm0..7` around every Rust call;
//!   `ebx` / `esi` / `edi` / `ebp` are never written;
//! - the x87 stack is never changed: the status word is stored at entry
//!   and compared after the original. The stage-1 body runs only when the
//!   x87 depth is unchanged; a swap stub that has swapped always restores,
//!   and if the depth changed it runs its restore body between `fnsave` /
//!   `frstor` (empty x87 stack for Rust, the original's x87 state back bit
//!   for bit). Every depth change is counted (`x87`).
//! - a swap's remembered bits and agent pointer live in the stub's own
//!   stack frame ([`SwapLocals`]), so nesting cannot mix them up.
//!
//! Memory reads (§36.25 Part C: no `VirtualQuery` on a per-car path): every
//! body reads the entry, the map words, the bucket sentinel, the node, the
//! agent and the vehicle's fields raw (the game uses each of them in this
//! very call), and `vmax` through the validated trip-record window
//! ([`super::TripWindow`], raw reads; its refresh, about once per frame, is
//! the only user of the fail-closed reader). The stop-line tripwire reads
//! raw too.
//!
//! §36.26 lean swap stubs (`SC13_HORIZON_STUB=lean`, the default): the
//! same sites and registry entries, other stub addresses ([`stubs`]).
//! They rely on the register-liveness facts [`super::LIVENESS`] and keep
//! only `ebx` / `esi` / `edi` / `ebp` and the stack: no EFLAGS, `eax`,
//! `edx` or `xmm` save, no x87 check, one Rust body before the call
//! ([`pre_lean_curve`], [`pre_lean_stop`], [`pre_lean_stop_box`]: the
//! decisions of [`super::lean`]), the restore of the game's bits in three
//! instructions after it, no stop-line tripwire. The x87 stack is empty
//! at the call by the ABI and the Rust bodies have no x87 instruction
//! (checked in the release listing).
//!
//! §36.28 `h` swap stubs (reader `all` with `SC13_HORIZON_STUB=lean` or
//! `verify`): at the boxes and links sites of `0x72e2c0` the stub writes
//! the cached reference step into `[veh+0x29c]`, calls the original for
//! real and puts the game's `h` back ([`swap_boxes_stub`],
//! [`swap_links_stub`]; with the check: [`swap_verify_boxes_stub`],
//! [`swap_verify_links_stub`]). The game's own code then stores `H(h_r)`.
//! One Rust call ([`swap_slow`]) per new `h`; the common path has no Rust
//! call and one plain `inc`. They rely on the liveness facts of §36.28:
//! `eax`, `edx`, EFLAGS and `xmm0..7` are dead at the callee's entry, and
//! `eax`, `ecx`, `edx`, EFLAGS and `xmm0..7` are dead after its return at
//! both sites.

use core::mem::offset_of;
use core::sync::atomic::{AtomicPtr, AtomicU32, Ordering};

use super::links::{ARG_DIR, ARG_LINK, LINK_TABLE};
use super::swap::{self, AllStub, CELLS_SWAP, STATS_SWAP, SwapCell, SwapCells};
use super::{
    AgentFrom, CELLS_CURVE, CELLS_LIVE, CELLS_STOP, CELLS_STOP_BOX, CURVE_FN, Decision, FACTS,
    GROUP_CELLS_LIVE, HORIZON_FN, HorizonCell, HorizonCells, HorizonState, IDENT, MAX_ARGS, Reader,
    STATE, STOPLINE_FN, Sample, StubSet, TRIP_WINDOW, cells, evaluate_block, evaluate_links_block,
    group_stats, lean, record, scope, still_there,
};
use crate::alt_block::{ALT, OFF_WORD};
use crate::fast_step::FastIdent;

/// A cell that is never tripped (the default target of [`KILL_CELL`]).
static NEVER_TRIPPED: AtomicU32 = AtomicU32::new(0);
/// The kill switch's reason word, as the stubs read it (`!= 0` =
/// tripped). Bound to `crate::runtime::KILL` at install; the x86 tests
/// point it at their own cell.
pub static KILL_CELL: AtomicPtr<AtomicU32> =
    AtomicPtr::new(&NEVER_TRIPPED as *const AtomicU32 as *mut AtomicU32);
/// The verified `0x72e2c0`, written before its sites are patched and never
/// cleared, so a stub that is still running keeps a valid target.
pub static ORIG: AtomicU32 = AtomicU32::new(0);
/// The verified `0x71f530` (likewise).
pub static ORIG_CURVE: AtomicU32 = AtomicU32::new(0);
/// The verified `0x72fbc0` (likewise; both stop-line sites).
pub static ORIG_STOP: AtomicU32 = AtomicU32::new(0);
/// The agent-map find (`0x7232d0`, verified at resolve), written before
/// any site is patched and never cleared.
pub static FIND: AtomicU32 = AtomicU32::new(0);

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

// Offsets the stubs address the statics and their own frames by.
const ACTIVE: usize = offset_of!(HorizonState, active);
const ID_THIS: usize = offset_of!(FastIdent, car_this);
const ID_TID: usize = offset_of!(FastIdent, main_tid);
const fn cell(c: HorizonCell) -> usize {
    offset_of!(HorizonCells, cells) + 4 * c as usize
}
/// The x87 `TOP` field of the status word.
const SW_TOP: u32 = 0x3800;
/// `sub esp, XMM` around a Rust call.
const XMM: usize = 128;
/// `fnsave` area.
const FPU: usize = 108;

// ---------------------------------------------------------------------------
// Stage 1 (`all`): after `0x72e2c0`.

/// Stack bytes `0x72e2c0` pops.
const POP: usize = 4 * HORIZON_FN.args;
/// After `sub esp, 4` (x87 status word) and `push ecx`, the last stack
/// argument is at `[esp + TOP]`; every push moves the next one there.
const TOP: usize = 8 + POP;
/// Frame after the call and `pushfd; push eax; push edx; push ecx`.
const SAVED: usize = 16;
const S_THIS: usize = SAVED;
const S_SW: usize = SAVED + 4;
const S_ARGS: usize = SAVED + 12;

const _: () = assert!(S_ARGS == 28 && TOP == 20 && POP == 12);

/// One stage-1 stub per pre-pass site (identical except for the call
/// cell and the body: boxes [`body_boxes`], links [`body_links`]).
///
/// ```text
/// sub esp,4; fnstsw [esp]; push ecx              ; entry status word, this
/// push [esp+TOP] ×3; call [ORIG]                 ; 0x72e2c0, for real
/// pushfd; push eax; push edx; push ecx           ; what it left
/// active? kill switch clear? this == cartraffic? main thread?  else count, out
/// inc calls[site]
/// fnstsw ax; xor ax,[esp+20]; test ax,0x3800     ; x87 depth changed? count, out
/// save xmm0..7; body(this, &args)                ; stdcall
/// restore xmm0..7
/// out: pop ecx; pop edx; pop eax; popfd; lea esp,[esp+8]; ret 0xc
/// ```
macro_rules! horizon_stub {
    ($name:ident, $site:expr, $body:ident) => {
        /// A stage-1 horizon call-site stub (see the module documentation).
        ///
        /// # Safety
        /// Never called from Rust except by the x86 tests: only its
        /// address is written into the game's code, entered with
        /// `0x72e2c0`'s frame.
        #[unsafe(naked)]
        pub unsafe extern "C" fn $name() {
            core::arch::naked_asm!(
                "sub esp, 4",
                "fnstsw word ptr [esp]",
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
                "fnstsw ax",
                "xor ax, word ptr [esp + {s_sw}]",
                "test eax, {swtop}",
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
                "lea eax, [esp + {x_args}]",
                "push eax",
                "push dword ptr [esp + {x_this4}]",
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
                "lea esp, [esp + 8]",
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
                args = const HORIZON_FN.args,
                top = const TOP,
                active = const ACTIVE,
                idthis = const ID_THIS,
                idtid = const ID_TID,
                s_this = const S_THIS,
                s_sw = const S_SW,
                swtop = const SW_TOP,
                xmm = const XMM,
                x_args = const XMM + S_ARGS,
                // `this` is read after one push (&args): +4.
                x_this4 = const XMM + S_THIS + 4,
                pop = const POP,
                c_calls = const cell(HorizonCell::Calls0) + 4 * ($site as usize),
                c_x87 = const cell(HorizonCell::X87),
                c_inactive = const cell(HorizonCell::Inactive),
                c_other = const cell(HorizonCell::OtherThis),
                c_thread = const cell(HorizonCell::Thread),
            )
        }
    };
}

horizon_stub!(horizon_stub_boxes, 0u32, body_boxes);
horizon_stub!(horizon_stub_links, 1u32, body_links);

// ---------------------------------------------------------------------------
// Swap stubs (`curve`, `stopline`, `stopline_box`).

/// A swap's state, in the stub's own stack frame.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SwapLocals {
    /// `&[A+0x164]` (0 = not swapped).
    pub target: u32,
    /// The stored `H` bits, restored after the call.
    pub saved: u32,
    /// The found node (stop-line readers; 0 for `curve`).
    pub node: u32,
    /// `transIdx`.
    pub idx: u32,
    /// The entry.
    pub entry: u32,
    /// `1` when the pre body ran (active, main thread, cartraffic).
    pub active: u32,
}

/// Locals plus the x87 status word slot.
const LOC: usize = core::mem::size_of::<SwapLocals>() + 4;
const L_TARGET: usize = offset_of!(SwapLocals, target);
const L_ACTIVE: usize = offset_of!(SwapLocals, active);
const L_SW: usize = core::mem::size_of::<SwapLocals>();
/// Pre-phase frame (`push ecx; pushfd; push eax; push edx`): `this`,
/// the locals, the return address and the arguments.
const P_THIS: usize = 12;
const P_LOC: usize = P_THIS + 4;
const P_ARGS: usize = P_LOC + LOC + 4;
/// Call-phase frame (`this` on top): the last of `n` arguments is at
/// `[esp + c_top(n)]`, and `this` at `[esp + 4n]` after the pushes.
const C_LOC: usize = 4;
const fn c_top(n: usize) -> usize {
    C_LOC + LOC + 4 + 4 * (n - 1)
}
/// Post-phase frame (`pushfd; push eax; push edx; push ecx`).
const Q_LOC: usize = 20;
const Q_ACTIVE: usize = Q_LOC + L_ACTIVE;
const Q_SW: usize = Q_LOC + L_SW;

const _: () = assert!(LOC == 28 && L_TARGET == 0 && L_ACTIVE == 20 && L_SW == 24);
const _: () = assert!(P_ARGS == 48 && Q_ACTIVE == 40 && Q_SW == 44);
const _: () = assert!(c_top(4) == 48 && c_top(3) == 44);

/// One swap stub.
///
/// ```text
/// sub esp,28; fnstsw [esp+24]; target = 0; active = 0; push ecx
/// pushfd; push eax; push edx                     ; the original gets them as on entry
/// active? kill switch clear? this == cartraffic? main thread?  else count, call
/// active = 1; inc calls; save xmm0..7
/// pre(this, &args, &locals)                      ; stdcall: may write H', fills locals
/// restore xmm0..7
/// call: pop edx; pop eax; popfd
/// push [esp+top] ×n; mov ecx,[esp+4n]; call [orig]
/// pushfd; push eax; push edx; push ecx           ; what it left
/// active == 0? out
/// fnstsw ax; xor ax,[esp+44]; test ax,0x3800; jnz x87
/// target == 0? out
/// save xmm0..7; post(&locals); restore           ; restores the stored bits
/// out: pop ecx; pop edx; pop eax; popfd; lea esp,[esp+32]; ret 4n
/// x87: inc x87; target == 0? out
///      sub esp,108; fnsave [esp]; save xmm; post(&locals); restore xmm;
///      frstor [esp]; add esp,108; out
/// ```
macro_rules! swap_stub {
    ($name:ident, $nargs:expr, $orig:ident, $cells:ident, $pre:ident, $post:ident) => {
        /// A horizon swap stub (see the module documentation).
        ///
        /// # Safety
        /// Never called from Rust except by the x86 tests: only its
        /// address is written into the game's code, entered with the
        /// redirected callee's frame.
        #[unsafe(naked)]
        pub unsafe extern "C" fn $name() {
            core::arch::naked_asm!(
                "sub esp, {loc}",
                "fnstsw word ptr [esp + {l_sw}]",
                "mov dword ptr [esp + {l_target}], 0",
                "mov dword ptr [esp + {l_active}], 0",
                "push ecx",
                "pushfd",
                "push eax",
                "push edx",
                "cmp dword ptr [{st} + {active}], 0",
                "je 7f",
                "mov eax, dword ptr [{kill}]",
                "cmp dword ptr [eax], 0",
                "jne 7f",
                "mov eax, dword ptr [esp + {p_this}]",
                "cmp eax, dword ptr [{id} + {idthis}]",
                "jne 8f",
                "mov eax, dword ptr fs:[0x24]",
                "cmp eax, dword ptr [{id} + {idtid}]",
                "jne 9f",
                "mov dword ptr [esp + {p_active}], 1",
                "inc dword ptr [{cells} + {c_calls}]",
                "sub esp, {xmm}",
                "movdqu xmmword ptr [esp], xmm0",
                "movdqu xmmword ptr [esp + 16], xmm1",
                "movdqu xmmword ptr [esp + 32], xmm2",
                "movdqu xmmword ptr [esp + 48], xmm3",
                "movdqu xmmword ptr [esp + 64], xmm4",
                "movdqu xmmword ptr [esp + 80], xmm5",
                "movdqu xmmword ptr [esp + 96], xmm6",
                "movdqu xmmword ptr [esp + 112], xmm7",
                "lea eax, [esp + {x_ploc}]",
                "push eax",
                "lea eax, [esp + {x_pargs4}]",
                "push eax",
                "push dword ptr [esp + {x_pthis8}]",
                "call {pre}",
                "movdqu xmm0, xmmword ptr [esp]",
                "movdqu xmm1, xmmword ptr [esp + 16]",
                "movdqu xmm2, xmmword ptr [esp + 32]",
                "movdqu xmm3, xmmword ptr [esp + 48]",
                "movdqu xmm4, xmmword ptr [esp + 64]",
                "movdqu xmm5, xmmword ptr [esp + 80]",
                "movdqu xmm6, xmmword ptr [esp + 96]",
                "movdqu xmm7, xmmword ptr [esp + 112]",
                "add esp, {xmm}",
                "3:",
                "pop edx",
                "pop eax",
                "popfd",
                ".rept {nargs}",
                "push dword ptr [esp + {ctop}]",
                ".endr",
                "mov ecx, dword ptr [esp + {cthis}]",
                "call dword ptr [{orig}]",
                "pushfd",
                "push eax",
                "push edx",
                "push ecx",
                "cmp dword ptr [esp + {q_active}], 0",
                "je 4f",
                "fnstsw ax",
                "xor ax, word ptr [esp + {q_sw}]",
                "test eax, {swtop}",
                "jnz 6f",
                "cmp dword ptr [esp + {q_loc}], 0",
                "je 4f",
                "sub esp, {xmm}",
                "movdqu xmmword ptr [esp], xmm0",
                "movdqu xmmword ptr [esp + 16], xmm1",
                "movdqu xmmword ptr [esp + 32], xmm2",
                "movdqu xmmword ptr [esp + 48], xmm3",
                "movdqu xmmword ptr [esp + 64], xmm4",
                "movdqu xmmword ptr [esp + 80], xmm5",
                "movdqu xmmword ptr [esp + 96], xmm6",
                "movdqu xmmword ptr [esp + 112], xmm7",
                "lea eax, [esp + {x_qloc}]",
                "push eax",
                "call {post}",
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
                "lea esp, [esp + {drop}]",
                "ret {pop}",
                "6:",
                "inc dword ptr [{cells} + {c_x87}]",
                "cmp dword ptr [esp + {q_loc}], 0",
                "je 4b",
                "sub esp, {fpu}",
                "fnsave [esp]",
                "sub esp, {xmm}",
                "movdqu xmmword ptr [esp], xmm0",
                "movdqu xmmword ptr [esp + 16], xmm1",
                "movdqu xmmword ptr [esp + 32], xmm2",
                "movdqu xmmword ptr [esp + 48], xmm3",
                "movdqu xmmword ptr [esp + 64], xmm4",
                "movdqu xmmword ptr [esp + 80], xmm5",
                "movdqu xmmword ptr [esp + 96], xmm6",
                "movdqu xmmword ptr [esp + 112], xmm7",
                "lea eax, [esp + {x_fqloc}]",
                "push eax",
                "call {post}",
                "movdqu xmm0, xmmword ptr [esp]",
                "movdqu xmm1, xmmword ptr [esp + 16]",
                "movdqu xmm2, xmmword ptr [esp + 32]",
                "movdqu xmm3, xmmword ptr [esp + 48]",
                "movdqu xmm4, xmmword ptr [esp + 64]",
                "movdqu xmm5, xmmword ptr [esp + 80]",
                "movdqu xmm6, xmmword ptr [esp + 96]",
                "movdqu xmm7, xmmword ptr [esp + 112]",
                "add esp, {xmm}",
                "frstor [esp]",
                "add esp, {fpu}",
                "jmp 4b",
                "7:",
                "lock inc dword ptr [{cells} + {c_inactive}]",
                "jmp 3b",
                "8:",
                "lock inc dword ptr [{cells} + {c_other}]",
                "jmp 3b",
                "9:",
                "lock inc dword ptr [{cells} + {c_thread}]",
                "jmp 3b",
                orig = sym $orig,
                st = sym STATE,
                kill = sym KILL_CELL,
                id = sym IDENT,
                cells = sym $cells,
                pre = sym $pre,
                post = sym $post,
                nargs = const $nargs,
                loc = const LOC,
                l_sw = const L_SW,
                l_target = const L_TARGET,
                l_active = const L_ACTIVE,
                active = const ACTIVE,
                idthis = const ID_THIS,
                idtid = const ID_TID,
                p_this = const P_THIS,
                p_active = const P_LOC + L_ACTIVE,
                xmm = const XMM,
                fpu = const FPU,
                x_ploc = const XMM + P_LOC,
                // After one push (&locals): +4; after two: +8.
                x_pargs4 = const XMM + P_ARGS + 4,
                x_pthis8 = const XMM + P_THIS + 8,
                ctop = const c_top($nargs),
                cthis = const 4 * $nargs,
                q_active = const Q_ACTIVE,
                q_sw = const Q_SW,
                q_loc = const Q_LOC,
                x_qloc = const XMM + Q_LOC,
                x_fqloc = const XMM + FPU + Q_LOC,
                swtop = const SW_TOP,
                drop = const C_LOC + LOC,
                pop = const 4 * $nargs,
                c_calls = const cell(HorizonCell::Calls0),
                c_x87 = const cell(HorizonCell::X87),
                c_inactive = const cell(HorizonCell::Inactive),
                c_other = const cell(HorizonCell::OtherThis),
                c_thread = const cell(HorizonCell::Thread),
            )
        }
    };
}

swap_stub!(
    curve_stub,
    4usize,
    ORIG_CURVE,
    CELLS_CURVE,
    pre_curve,
    post_curve
);
swap_stub!(
    stopline_stub,
    3usize,
    ORIG_STOP,
    CELLS_STOP,
    pre_stop,
    post_stop
);
swap_stub!(
    stopline_box_stub,
    3usize,
    ORIG_STOP,
    CELLS_STOP_BOX,
    pre_stop_box,
    post_stop_box
);

const _: () = assert!(CURVE_FN.args == 4 && STOPLINE_FN.args == 3);

// ---------------------------------------------------------------------------
// §36.26 lean swap stubs.

/// A lean swap's state, in the stub's own stack frame. The pre body
/// fills only `target` and `saved`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LeanLocals {
    /// `&[A+0x164]` (0 = not swapped; the stub stores 0 before the body).
    pub target: u32,
    /// The stored `H` bits, restored after the call.
    pub saved: u32,
    /// The callee's `this` (`ecx` at entry), reloaded for the original.
    pub this: u32,
}

const LL: usize = core::mem::size_of::<LeanLocals>();
const LL_TARGET: usize = offset_of!(LeanLocals, target);
const LL_SAVED: usize = offset_of!(LeanLocals, saved);
const LL_THIS: usize = offset_of!(LeanLocals, this);
/// After `sub esp, LL` and one push (`&locals`), the first stack argument
/// is at `[esp + LL_ARGS4]` (the push, the locals, the return address).
const LL_ARGS4: usize = 4 + LL + 4;
/// Call phase (locals on top): the last of `n` arguments is at `[esp +
/// ll_top(n)]`; every push moves the previous one there.
const fn ll_top(n: usize) -> usize {
    LL + 4 + 4 * (n - 1)
}

const _: () = assert!(LL == 12 && LL_TARGET == 0 && LL_SAVED == 4 && LL_THIS == 8);
const _: () = assert!(LL_ARGS4 == 20 && ll_top(4) == 28 && ll_top(3) == 24);

/// One lean swap stub (§36.26; `n` stack arguments, `ret 4n`).
///
/// ```text
/// cmp [STATE.active],0; je pass                  ; EFLAGS, eax, edx dead at the callee's entry
/// mov eax,[KILL_CELL]; cmp dword [eax],0; jne pass
/// cmp ecx,[IDENT.car_this]; jne other
/// mov eax,fs:[0x24]; cmp eax,[IDENT.main_tid]; jne thread
/// sub esp,12; mov [esp],0; mov [esp+8],ecx       ; target = 0, this
/// push esp; lea eax,[esp+20]; push eax; push ecx ; &locals, &args, this
/// call pre_lean_<reader>                         ; stdcall: may write H', fills target and saved
/// push [esp+top] ×n; mov ecx,[esp+4n+8]          ; the arguments again, this
/// call [ORIG]                                    ; the original, for real
/// mov eax,[esp]; test eax,eax; jz 1f             ; eax, edx, EFLAGS dead in the caller
/// mov edx,[esp+4]; mov [eax],edx                 ; the game's bits back
/// 1: add esp,12; ret 4n
/// pass:   lock inc [inactive]; jmp [ORIG]        ; nothing of ours on the stack: a tail jump
/// other:  lock inc [other this]; jmp [ORIG]
/// thread: lock inc [thread]; jmp [ORIG]
/// ```
macro_rules! lean_stub {
    ($name:ident, $nargs:expr, $orig:ident, $cells:ident, $pre:ident) => {
        /// A lean horizon swap stub (§36.26; see the module documentation).
        ///
        /// # Safety
        /// Never called from Rust except by the x86 tests: only its
        /// address is written into the game's code, entered with the
        /// redirected callee's frame at a site whose liveness is
        /// [`super::LIVENESS`].
        #[unsafe(naked)]
        pub unsafe extern "C" fn $name() {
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
                "sub esp, {loc}",
                "mov dword ptr [esp + {l_target}], 0",
                "mov dword ptr [esp + {l_this}], ecx",
                "push esp",
                "lea eax, [esp + {args4}]",
                "push eax",
                "push ecx",
                "call {pre}",
                ".rept {nargs}",
                "push dword ptr [esp + {top}]",
                ".endr",
                "mov ecx, dword ptr [esp + {cthis}]",
                "call dword ptr [{orig}]",
                "mov eax, dword ptr [esp + {l_target}]",
                "test eax, eax",
                "jz 2f",
                "mov edx, dword ptr [esp + {l_saved}]",
                "mov dword ptr [eax], edx",
                "2:",
                "add esp, {loc}",
                "ret {pop}",
                "7:",
                "lock inc dword ptr [{cells} + {c_inactive}]",
                "jmp dword ptr [{orig}]",
                "8:",
                "lock inc dword ptr [{cells} + {c_other}]",
                "jmp dword ptr [{orig}]",
                "9:",
                "lock inc dword ptr [{cells} + {c_thread}]",
                "jmp dword ptr [{orig}]",
                orig = sym $orig,
                st = sym STATE,
                kill = sym KILL_CELL,
                id = sym IDENT,
                cells = sym $cells,
                pre = sym $pre,
                nargs = const $nargs,
                loc = const LL,
                l_target = const LL_TARGET,
                l_saved = const LL_SAVED,
                l_this = const LL_THIS,
                active = const ACTIVE,
                idthis = const ID_THIS,
                idtid = const ID_TID,
                args4 = const LL_ARGS4,
                top = const ll_top($nargs),
                cthis = const 4 * $nargs + LL_THIS,
                pop = const 4 * $nargs,
                c_inactive = const cell(HorizonCell::Inactive),
                c_other = const cell(HorizonCell::OtherThis),
                c_thread = const cell(HorizonCell::Thread),
            )
        }
    };
}

lean_stub!(
    curve_lean_stub,
    4usize,
    ORIG_CURVE,
    CELLS_CURVE,
    pre_lean_curve
);
lean_stub!(
    stopline_lean_stub,
    3usize,
    ORIG_STOP,
    CELLS_STOP,
    pre_lean_stop
);
lean_stub!(
    stopline_box_lean_stub,
    3usize,
    ORIG_STOP,
    CELLS_STOP_BOX,
    pre_lean_stop_box
);

// ---------------------------------------------------------------------------
// The Rust bodies.

/// A raw read of a field of an object the game is using in this call.
fn rd(a: u32) -> u32 {
    // SAFETY: only called by `evaluate*` / the window / the tripwire on the
    // entry, the map words and the bucket array (sentinel included: the
    // array has `count + 1` slots [V] and the find reads it in this call),
    // the found node's key, the agent's and the vehicle's fields, after
    // their pointer checks; `[veh+0xc]` / `[owner+0x14]` / the record word
    // only as `TripWindow` validated them this frame. The game dereferences
    // these objects in this very call (`0x72e2c0` and its find just did;
    // the curve and stop-line callers pass the entry / agent and the
    // callees read them), on this thread.
    unsafe { core::ptr::read_unaligned(a as usize as *const u32) }
}

/// The fail-closed read (the per-tick `VirtualQuery` cache): only the trip
/// window's refresh (the slow path) uses it.
fn rd_checked(a: u32) -> Option<u32> {
    crate::memory::live::with_tick_memory(|m| crate::memory::EngineMemoryExt::read_pod::<u32>(m, a))
}

/// The readable bytes from `a`, capped (the window's refresh only).
fn readable(a: u32, cap: u32) -> u32 {
    crate::memory::live::with_tick_memory(|m| m.readable_len(a, cap))
}

/// `vmax` of the car `idx` through the trip window; a refresh is counted
/// in `c`.
fn trip(c: &HorizonCells, veh: u32, idx: u32) -> Option<u32> {
    TRIP_WINDOW.vmax(&rd, &rd_checked, &readable, veh, idx, &|| {
        c.bump(HorizonCell::Refresh);
    })
}

/// The game's find `0x7232d0`: `__thiscall(map; iter* out, const u32*
/// key)`, `ret 8` [V].
type FindFn = unsafe extern "thiscall" fn(map: u32, out: *mut [u32; 2], key: *const u32) -> u32;

/// Calls the find on `map` for `key` (through the §36.19 memo's detour
/// when that is installed). Never inserts.
fn find(map: u32, key: u32) -> [u32; 2] {
    let f = FIND.load(Ordering::Acquire);
    let mut it = [0u32; 2];
    if f == 0 {
        return [0, 0];
    }
    let k = key;
    // SAFETY: `f` is the verified find (written before the sites went
    // live); `map` is the cartraffic agent map, its words checked by
    // `evaluate`; `out` / `key` are locals of this frame.
    unsafe {
        let g = core::mem::transmute::<usize, FindFn>(f as usize);
        let _ = g(map, &raw mut it, &raw const k);
    }
    it
}

/// The call's `N` stack arguments.
fn args<const N: usize>(at: u32) -> [u32; MAX_ARGS] {
    let mut a = [0u32; MAX_ARGS];
    for (i, d) in (0u32..).zip(a.iter_mut().take(N)) {
        // SAFETY: the stub's own incoming stack arguments.
        *d = unsafe { core::ptr::read_unaligned((at + 4 * i) as usize as *const u32) };
    }
    a
}

/// Writes `H'` (raw `f32` store, as the slot-37 stub does for
/// `[veh+0x29c]`).
fn write_bits(target: u32, bits: u32) {
    // SAFETY: `target` = `&[A+0x164]` of the agent `evaluate` checked for
    // this car (pointer checked); the game wrote or read this very field
    // a moment ago in this call, on this thread.
    unsafe { (target as usize as *mut u32).write_unaligned(bits) };
}

/// Stage-1 body of the boxes site (`stdcall`, pops 8): after `0x72e2c0`,
/// writes `H'` for every reader when every check holds (and, with groups
/// on, the car is in `all`'s group), counts. Never samples. §36.27: in an
/// OFF block the horizon is kept (`alt off`, decided first).
///
/// # Safety
/// Only called by the boxes stage-1 stub with the verified cartraffic
/// `veh` and a pointer to the call's stack arguments.
unsafe extern "stdcall" fn body_boxes(veh: u32, at: u32) {
    let a = args::<{ HORIZON_FN.args }>(at);
    let s = STATE.settings();
    let d = evaluate_block(
        ALT.is_off(),
        &rd,
        &|v, i| trip(&CELLS_LIVE, v, i),
        &find,
        veh,
        a[HORIZON_FN.arg_entry],
        AgentFrom::Find,
        Reader::All,
        &s,
        STATE.mode().groups,
    );
    if d.skip.is_none() {
        write_bits(d.target, d.new_bits);
    }
    record(&CELLS_LIVE, &d);
}

/// Stage-1 body of the links site (`stdcall`, pops 8): one locate shared
/// by the §36.25 sample (taken first, from the values as the game left
/// them) and the `all` decision. Sample-only (`all` not installed): never
/// writes, records nothing in `all`'s skip cells. §36.27: in an OFF block
/// the sample is taken as at a sample-only site and `all` keeps the
/// horizon (`alt off`); a valid sample also goes into the per-link table
/// row of `(argument 2, argument 3, phase)`.
///
/// # Safety
/// As [`body_boxes`], for the links stub.
unsafe extern "stdcall" fn body_links(veh: u32, at: u32) {
    let a = args::<{ HORIZON_FN.args }>(at);
    let s = STATE.settings();
    let off = ALT.is_off();
    let o = evaluate_links_block(
        off,
        &rd,
        &|v, i| trip(&CELLS_LIVE, v, i),
        &find,
        veh,
        a[HORIZON_FN.arg_entry],
        &s,
        STATE.mode(),
    );
    GROUP_CELLS_LIVE.record(&o.sample);
    if let Sample::Valid(x) = &o.sample {
        LINK_TABLE.record(a[ARG_LINK], a[ARG_DIR], !off, x);
    }
    if let Some(d) = o.decision {
        if d.skip.is_none() {
            write_bits(d.target, d.new_bits);
        }
        record(&CELLS_LIVE, &d);
    }
}

/// The common pre body: decides, writes `H'` and fills the locals.
fn pre(veh: u32, a: &[u32; MAX_ARGS], l: &mut SwapLocals, reader: Reader) {
    let c = reader.call();
    let entry = a[c.arg_entry];
    let agent = match c.arg_agent {
        Some(i) => AgentFrom::Arg(a[i]),
        None => AgentFrom::Find,
    };
    let s = STATE.settings();
    let c = cells(reader);
    let d: Decision = evaluate_block(
        ALT.is_off(),
        &rd,
        &|v, i| trip(c, v, i),
        &find,
        veh,
        entry,
        agent,
        reader,
        &s,
        STATE.mode().groups,
    );
    if d.skip.is_none() {
        l.saved = d.old_bits;
        l.node = d.node;
        l.idx = d.idx;
        l.entry = entry;
        write_bits(d.target, d.new_bits);
        l.target = d.target;
    }
    record(c, &d);
}

/// # Safety
/// Only called by a swap stub with the verified cartraffic `veh`, a
/// pointer to the call's stack arguments and to its own [`SwapLocals`].
unsafe extern "stdcall" fn pre_curve(veh: u32, at: u32, l: *mut SwapLocals) {
    // SAFETY: the stub's own frame.
    let l = unsafe { &mut *l };
    pre(veh, &args::<{ CURVE_FN.args }>(at), l, Reader::Curve);
}

/// # Safety
/// As [`pre_curve`].
unsafe extern "stdcall" fn pre_stop(veh: u32, at: u32, l: *mut SwapLocals) {
    // SAFETY: the stub's own frame.
    let l = unsafe { &mut *l };
    pre(veh, &args::<{ STOPLINE_FN.args }>(at), l, Reader::Stopline);
}

/// # Safety
/// As [`pre_curve`].
unsafe extern "stdcall" fn pre_stop_box(veh: u32, at: u32, l: *mut SwapLocals) {
    // SAFETY: the stub's own frame.
    let l = unsafe { &mut *l };
    pre(
        veh,
        &args::<{ STOPLINE_FN.args }>(at),
        l,
        Reader::StoplineBox,
    );
}

/// # Safety
/// Only called by the curve stub after a swap (`target != 0`), with its
/// own [`SwapLocals`].
unsafe extern "stdcall" fn post_curve(l: *const SwapLocals) {
    // SAFETY: the stub's own frame.
    let l = unsafe { &*l };
    // `0x71f530` removes no car and never writes `+0x164` [V].
    write_bits(l.target, l.saved);
}

fn post_stopline(l: &SwapLocals, reader: Reader) {
    // `0x72fbc0` cannot remove its car [V]: the check is a tripwire only,
    // read raw (the entry is the caller's live argument; the restore below
    // writes the node's agent in any case).
    if !still_there(&|a| Some(rd(a)), l.entry, l.node, l.idx) {
        cells(reader).bump(HorizonCell::Tripwire);
    }
    write_bits(l.target, l.saved);
}

/// # Safety
/// As [`post_curve`], for the stop-line link stub.
unsafe extern "stdcall" fn post_stop(l: *const SwapLocals) {
    // SAFETY: the stub's own frame.
    post_stopline(unsafe { &*l }, Reader::Stopline);
}

/// # Safety
/// As [`post_curve`], for the stop-line box stub.
unsafe extern "stdcall" fn post_stop_box(l: *const SwapLocals) {
    // SAFETY: the stub's own frame.
    post_stopline(unsafe { &*l }, Reader::StoplineBox);
}

// ---------------------------------------------------------------------------
// §36.26 the lean bodies.

/// `vmax` of the car `idx` through the trip window, the hit path inline
/// (the refresh out of line, counted in `c`).
#[inline(always)]
fn trip_lean(c: &HorizonCells, veh: u32, idx: u32) -> Option<u32> {
    TRIP_WINDOW.vmax_lean(&rd, &rd_checked, &readable, veh, idx, &|| {
        c.bump(HorizonCell::Refresh);
    })
}

/// The live trip reader of one reader's cells (refreshes counted there).
struct LiveTrip(&'static HorizonCells);

impl lean::Trip for LiveTrip {
    #[inline(always)]
    fn vmax(&self, veh: u32, idx: u32) -> Option<u32> {
        trip_lean(self.0, veh, idx)
    }
}

/// One stack argument of the call.
#[inline(always)]
fn arg(at: u32, i: u32) -> u32 {
    // SAFETY: the stub's own incoming stack arguments (`i` < the callee's
    // argument count).
    unsafe { core::ptr::read_unaligned((at + 4 * i) as usize as *const u32) }
}

/// Writes `H'` and fills the locals after a swap decision.
#[inline(always)]
fn apply(s: lean::Swap, l: *mut LeanLocals) {
    if s.swapped {
        write_bits(s.target, s.new_bits);
        // SAFETY: the stub's own frame.
        unsafe {
            (*l).saved = s.old_bits;
            (*l).target = s.target;
        }
    }
}

/// The lean `curve` body (`stdcall`, pops 12): [`lean::curve`] with the
/// live state, cells and window; writes `H'` and fills `target` / `saved`
/// on a swap. Counts the call itself.
///
/// # Safety
/// Only called by the lean curve stub with the verified cartraffic `veh`,
/// a pointer to the call's 4 stack arguments and to its own
/// [`LeanLocals`] (`target` already 0).
unsafe extern "stdcall" fn pre_lean_curve(veh: u32, at: u32, l: *mut LeanLocals) {
    // §36.27: an OFF block first (nothing read).
    let s = lean::curve_block(
        ALT.is_off(),
        &rd,
        &LiveTrip(&CELLS_CURVE),
        &STATE,
        &CELLS_CURVE,
        veh,
        arg(at, CURVE_FN.arg_entry as u32),
        arg(at, 1),
    );
    apply(s, l);
}

const _: () = assert!(matches!(CURVE_FN.arg_agent, Some(1)));

/// The lean stop-line body of one reader's cells (`$cells`, a static).
macro_rules! pre_lean_stopline {
    ($veh:ident, $at:ident, $l:ident, $cells:ident) => {{
        // §36.27: an OFF block first (nothing read).
        let s = lean::stopline_block(
            ALT.is_off(),
            &rd,
            &LiveTrip(&$cells),
            &find,
            &STATE,
            &$cells,
            $veh,
            arg($at, STOPLINE_FN.arg_entry as u32),
        );
        apply(s, $l);
    }};
}

/// The lean stop-line link body (`stdcall`, pops 12): [`lean::stopline`]
/// with the live state, the `stopline` cells and the window.
///
/// # Safety
/// As [`pre_lean_curve`], for the lean stop-line link stub (3 arguments).
unsafe extern "stdcall" fn pre_lean_stop(veh: u32, at: u32, l: *mut LeanLocals) {
    pre_lean_stopline!(veh, at, l, CELLS_STOP);
}

/// The lean stop-line box body: as [`pre_lean_stop`] with the
/// `stopline_box` cells.
///
/// # Safety
/// As [`pre_lean_curve`], for the lean stop-line box stub (3 arguments).
unsafe extern "stdcall" fn pre_lean_stop_box(veh: u32, at: u32, l: *mut LeanLocals) {
    pre_lean_stopline!(veh, at, l, CELLS_STOP_BOX);
}

// ---------------------------------------------------------------------------
// §36.28 the `h` swap stubs of `all`.

const H_SEEN: usize = offset_of!(HorizonState, h_seen);
const H_REF: usize = offset_of!(HorizonState, h_ref);
const GROUPS: usize = offset_of!(HorizonState, groups);
const fn swap_cell(c: SwapCell) -> usize {
    offset_of!(SwapCells, cells) + 4 * c as usize
}
/// The displacement of `push dword ptr [esp + SWAP_TOP]` that copies the
/// three stack arguments with two locals pushed (walk at
/// [`swap_all_stub`]).
const SWAP_TOP: usize = 8 + 4 + 4 * (HORIZON_FN.args - 1);
/// The same with three locals (the verify stub).
const SWAPV_TOP: usize = SWAP_TOP + 4;
const _: () = assert!(SWAP_TOP == 20 && SWAPV_TOP == 24 && HORIZON_FN.args == 3);
const _: () = assert!(HORIZON_FN.arg_entry == 0);
const _: () = assert!(FACTS.veh_h == 0x29c && FACTS.entry_idx == 0x10);
const _: () = assert!(Reader::All.group_bit() == 1);
const _: () = assert!(swap_cell(SwapCell::Removed) == 28);

/// One `h` swap stub of `all` (§36.28; `$site` 0 boxes, 1 links).
///
/// ```text
/// cmp [STATE.active],0; je 7f                    ; eax, edx, EFLAGS dead at the callee's entry
/// mov eax,[KILL_CELL]; cmp dword [eax],0; jne 7f
/// cmp ecx,[IDENT.car_this]; jne 8f
/// mov eax,fs:[0x24]; cmp eax,[IDENT.main_tid]; jne 9f
/// cmp [ALT.off],0; jne 5f                        ; §36.27 OFF block: the game's h
/// cmp [STATE.groups],0; je 2f                    ; §36.25 group gate
/// mov eax,[esp+4]; mov eax,[eax+0x10]            ; transIdx (the callee reads it too)
/// test eax,eax; js 6f; test al,1; jz 4f
/// 2: mov eax,[ecx+0x29c]                         ; the game's h (bits)
/// mov edx,[STATE.h_ref]                          ; read BEFORE the compare (see below)
/// cmp eax,[STATE.h_seen]; jne 22f                ; the reference step is cached for this h
/// 3: push ecx; push eax                          ; locals: veh, the game's h
/// mov [ecx+0x29c],edx                            ; the reference step for the callee
/// push [esp+20] ×3; call [ORIG]                  ; 0x72e2c0, for real (ecx = veh)
/// pop eax; pop ecx; mov [ecx+0x29c],eax          ; the game's h back
/// inc [swapped(site)]; ret 0xc
/// 22: push ecx; push eax; call swap_slow         ; stdcall(h) -> eax = the reference step
///     mov edx,eax; pop ecx; mov eax,[ecx+0x29c]; jmp 3b
/// 4/5/6: inc [group / alt off / removed]; jmp [ORIG]  ; nothing of ours on the stack
/// 7/8/9: lock inc [inactive / other this / thread]; jmp [ORIG]
/// ```
///
/// Stack walk (offsets from the stub's `esp`; the site's `call` pushed
/// the return address, the three arguments are above it):
///
/// ```text
/// entry:            [esp] ret   [esp+4] a1 (entry)  [esp+8] a2  [esp+12] a3
/// push ecx:         [esp] veh   [esp+4] ret  [esp+8] a1  [esp+12] a2  [esp+16] a3
/// push eax:         [esp] h     [esp+4] veh  [esp+8] ret [esp+12] a1  [esp+16] a2  [esp+20] a3
/// push [esp+20]:    pushes a3;  now a2 is at [esp+20]
/// push [esp+20]:    pushes a2;  now a1 is at [esp+20]
/// push [esp+20]:    pushes a1;  [esp] a1  [esp+4] a2  [esp+8] a3  [esp+12] h  [esp+16] veh
/// call [ORIG]:      the callee sees ret, a1, a2, a3 and pops 12 (`ret 0xc`)
/// after the call:   [esp] h  [esp+4] veh  [esp+8] ret  -> pop eax = h, pop ecx = veh
/// ret 0xc:          returns to the site and pops a1..a3, as the original would
/// slow (22):        push ecx; push eax (= h, the argument); call: the callee pops
///                   4, so [esp] = veh again -> pop ecx; esp = entry again
/// ```
///
/// The slow path calls Rust: it may change `eax`, `ecx`, `edx`, EFLAGS and
/// `xmm0..7`; `ecx` is saved around it, `eax` reloaded, `edx` takes the
/// result, the rest are dead at the callee's entry (§36.28 fact 3); Rust
/// keeps `ebx` / `esi` / `edi` / `ebp`; the x87 stack is empty at the
/// site's call by the ABI. After the original returns, `eax`, `ecx`,
/// `edx`, EFLAGS and `xmm0..7` are dead at both sites (fact 4), so the
/// two pops and the `inc` change nothing the caller reads.
///
/// `h_ref` is read before `h_seen`, and [`HorizonState::invalidate_ref`]
/// stores `h_seen` before `h_ref` (x86 keeps both orders), so a stub that
/// sees its `h` in `h_seen` holds the step the main thread filled for it,
/// even when another thread disarms and invalidates in between.
macro_rules! swap_all_stub {
    ($name:ident, $site:expr) => {
        /// A §36.28 `h` swap stub of `all` (see the module documentation).
        ///
        /// # Safety
        /// Never called from Rust except by the x86 tests: only its
        /// address is written into the game's code at a pre-pass call of
        /// `0x72e2c0`, entered with its frame (`ecx` = veh, 3 arguments).
        #[unsafe(naked)]
        pub unsafe extern "C" fn $name() {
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
                "cmp dword ptr [{alt} + {altoff}], 0",
                "jne 5f",
                "cmp dword ptr [{st} + {groups}], 0",
                "je 2f",
                "mov eax, dword ptr [esp + 4]",
                "mov eax, dword ptr [eax + {eidx}]",
                "test eax, eax",
                "js 6f",
                "test al, {gbit}",
                "jz 4f",
                "2:",
                "mov eax, dword ptr [ecx + {vh}]",
                "mov edx, dword ptr [{st} + {href}]",
                "cmp eax, dword ptr [{st} + {seen}]",
                "jne 22f",
                "3:",
                "push ecx",
                "push eax",
                "mov dword ptr [ecx + {vh}], edx",
                ".rept {args}",
                "push dword ptr [esp + {top}]",
                ".endr",
                "call dword ptr [{orig}]",
                "pop eax",
                "pop ecx",
                "mov dword ptr [ecx + {vh}], eax",
                "inc dword ptr [{cells} + {c_swap}]",
                "ret {pop}",
                "22:",
                "push ecx",
                "push eax",
                "call {slow}",
                "mov edx, eax",
                "pop ecx",
                "mov eax, dword ptr [ecx + {vh}]",
                "jmp 3b",
                "4:",
                "inc dword ptr [{cells} + {c_group}]",
                "jmp dword ptr [{orig}]",
                "5:",
                "inc dword ptr [{cells} + {c_alt}]",
                "jmp dword ptr [{orig}]",
                "6:",
                "inc dword ptr [{cells} + {c_removed}]",
                "jmp dword ptr [{orig}]",
                "7:",
                "lock inc dword ptr [{cells} + {c_inactive}]",
                "jmp dword ptr [{orig}]",
                "8:",
                "lock inc dword ptr [{cells} + {c_other}]",
                "jmp dword ptr [{orig}]",
                "9:",
                "lock inc dword ptr [{cells} + {c_thread}]",
                "jmp dword ptr [{orig}]",
                orig = sym ORIG,
                st = sym STATE,
                kill = sym KILL_CELL,
                id = sym IDENT,
                alt = sym ALT,
                cells = sym CELLS_SWAP,
                slow = sym swap_slow,
                active = const ACTIVE,
                groups = const GROUPS,
                seen = const H_SEEN,
                href = const H_REF,
                altoff = const OFF_WORD,
                idthis = const ID_THIS,
                idtid = const ID_TID,
                eidx = const FACTS.entry_idx,
                gbit = const Reader::All.group_bit(),
                vh = const FACTS.veh_h,
                args = const HORIZON_FN.args,
                top = const SWAP_TOP,
                pop = const 4 * HORIZON_FN.args,
                c_swap = const swap_cell(SwapCell::Swap0) + 4 * ($site as usize),
                c_group = const swap_cell(SwapCell::Group),
                c_alt = const swap_cell(SwapCell::AltOff),
                c_removed = const swap_cell(SwapCell::Removed),
                c_inactive = const swap_cell(SwapCell::Inactive),
                c_other = const swap_cell(SwapCell::OtherThis),
                c_thread = const swap_cell(SwapCell::Thread),
            )
        }
    };
}

/// One verify `h` swap stub of `all` (§36.28 `SC13_HORIZON_STUB=verify`):
/// as [`swap_all_stub`], with the reference step it swapped in kept as a
/// third local, and after the restore one Rust call `$verify(veh, &args,
/// h_ref)` (stdcall; `eax`, `ecx`, `edx`, EFLAGS and `xmm0..7` are dead
/// after the return at both sites, the x87 stack is empty, Rust keeps
/// `ebx` / `esi` / `edi` / `ebp`).
///
/// ```text
/// (the same checks, gate, h_ref load and cache compare)
/// 3: push ecx; push eax; push edx                ; locals: veh, the game's h, h_ref
/// mov [ecx+0x29c],edx; push [esp+24] ×3; call [ORIG]
/// pop edx; pop eax; pop ecx; mov [ecx+0x29c],eax ; the game's h back
/// inc [swapped(site)]
/// push edx; lea eax,[esp+8]; push eax; push ecx; call verify   ; stdcall(veh, &a1, h_ref)
/// ret 0xc
/// ```
///
/// Stack walk: with three locals `[esp] h_ref [esp+4] h [esp+8] veh
/// [esp+12] ret [esp+16] a1 [esp+20] a2 [esp+24] a3`, so each `push
/// [esp+24]` copies a3, a2, a1 in turn. After the three pops `esp` is the
/// entry `esp` (`[esp+4]` = a1); `push edx` moves a1 to `[esp+8]`, which
/// `lea eax,[esp+8]` takes; the verify body pops its 12 bytes, so `ret
/// 0xc` finds the site's return address at `[esp]`.
macro_rules! swap_all_verify_stub {
    ($name:ident, $site:expr, $verify:ident) => {
        /// A §36.28 verify `h` swap stub of `all` (see the module
        /// documentation).
        ///
        /// # Safety
        /// As [`swap_boxes_stub`].
        #[unsafe(naked)]
        pub unsafe extern "C" fn $name() {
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
                "cmp dword ptr [{alt} + {altoff}], 0",
                "jne 5f",
                "cmp dword ptr [{st} + {groups}], 0",
                "je 2f",
                "mov eax, dword ptr [esp + 4]",
                "mov eax, dword ptr [eax + {eidx}]",
                "test eax, eax",
                "js 6f",
                "test al, {gbit}",
                "jz 4f",
                "2:",
                "mov eax, dword ptr [ecx + {vh}]",
                "mov edx, dword ptr [{st} + {href}]",
                "cmp eax, dword ptr [{st} + {seen}]",
                "jne 22f",
                "3:",
                "push ecx",
                "push eax",
                "push edx",
                "mov dword ptr [ecx + {vh}], edx",
                ".rept {args}",
                "push dword ptr [esp + {top}]",
                ".endr",
                "call dword ptr [{orig}]",
                "pop edx",
                "pop eax",
                "pop ecx",
                "mov dword ptr [ecx + {vh}], eax",
                "inc dword ptr [{cells} + {c_swap}]",
                "push edx",
                "lea eax, [esp + 8]",
                "push eax",
                "push ecx",
                "call {verify}",
                "ret {pop}",
                "22:",
                "push ecx",
                "push eax",
                "call {slow}",
                "mov edx, eax",
                "pop ecx",
                "mov eax, dword ptr [ecx + {vh}]",
                "jmp 3b",
                "4:",
                "inc dword ptr [{cells} + {c_group}]",
                "jmp dword ptr [{orig}]",
                "5:",
                "inc dword ptr [{cells} + {c_alt}]",
                "jmp dword ptr [{orig}]",
                "6:",
                "inc dword ptr [{cells} + {c_removed}]",
                "jmp dword ptr [{orig}]",
                "7:",
                "lock inc dword ptr [{cells} + {c_inactive}]",
                "jmp dword ptr [{orig}]",
                "8:",
                "lock inc dword ptr [{cells} + {c_other}]",
                "jmp dword ptr [{orig}]",
                "9:",
                "lock inc dword ptr [{cells} + {c_thread}]",
                "jmp dword ptr [{orig}]",
                orig = sym ORIG,
                st = sym STATE,
                kill = sym KILL_CELL,
                id = sym IDENT,
                alt = sym ALT,
                cells = sym CELLS_SWAP,
                slow = sym swap_slow,
                verify = sym $verify,
                active = const ACTIVE,
                groups = const GROUPS,
                seen = const H_SEEN,
                href = const H_REF,
                altoff = const OFF_WORD,
                idthis = const ID_THIS,
                idtid = const ID_TID,
                eidx = const FACTS.entry_idx,
                gbit = const Reader::All.group_bit(),
                vh = const FACTS.veh_h,
                args = const HORIZON_FN.args,
                top = const SWAPV_TOP,
                pop = const 4 * HORIZON_FN.args,
                c_swap = const swap_cell(SwapCell::Swap0) + 4 * ($site as usize),
                c_group = const swap_cell(SwapCell::Group),
                c_alt = const swap_cell(SwapCell::AltOff),
                c_removed = const swap_cell(SwapCell::Removed),
                c_inactive = const swap_cell(SwapCell::Inactive),
                c_other = const swap_cell(SwapCell::OtherThis),
                c_thread = const swap_cell(SwapCell::Thread),
            )
        }
    };
}

swap_all_stub!(swap_boxes_stub, 0u32);
swap_all_stub!(swap_links_stub, 1u32);
swap_all_verify_stub!(swap_verify_boxes_stub, 0u32, swap_verify_boxes);
swap_all_verify_stub!(swap_verify_links_stub, 1u32, swap_verify_links);

/// The slow path of the `h` swap stubs (`stdcall`, pops 4): the reference
/// step for the game's `h` bits `h`, stored in `STATE.h_seen` /
/// `STATE.h_ref` and returned in `eax` ([`HorizonState::ref_fill`];
/// counted in [`CELLS_SWAP`]).
///
/// # Safety
/// Only called by an `h` swap stub on the main thread inside the
/// cartraffic frame. Safe in itself (plain stores to statics).
unsafe extern "stdcall" fn swap_slow(h: u32) -> u32 {
    STATE.ref_fill(h, &CELLS_SWAP)
}

/// `vmax` through the trip window for the verify check (a refresh counted
/// in [`CELLS_SWAP`]).
fn trip_swap(veh: u32, idx: u32) -> Option<u32> {
    TRIP_WINDOW.vmax(&rd, &rd_checked, &readable, veh, idx, &|| {
        CELLS_SWAP.bump(SwapCell::Refresh);
    })
}

/// The verify check of one site: the stage-1 locate and inputs, the stored
/// horizon against `game_horizon(inputs, h_ref)` bit for bit, counted.
fn verify_at(veh: u32, at: u32, h_ref: u32, site: usize) {
    let v = swap::verify_stored(
        &rd,
        &trip_swap,
        &find,
        veh,
        arg(at, HORIZON_FN.arg_entry as u32),
        h_ref,
    );
    CELLS_SWAP.record_verify(site, v);
}

/// The verify body of the boxes site (`stdcall`, pops 12).
///
/// # Safety
/// Only called by the verify boxes stub after `0x72e2c0` returned and the
/// game's `h` is back, with the verified cartraffic `veh`, a pointer to
/// the call's 3 stack arguments and the reference step it swapped in.
unsafe extern "stdcall" fn swap_verify_boxes(veh: u32, at: u32, h_ref: u32) {
    verify_at(veh, at, h_ref, 0);
}

/// The verify body of the links site (`stdcall`, pops 12).
///
/// # Safety
/// As [`swap_verify_boxes`], for the links stub.
unsafe extern "stdcall" fn swap_verify_links(veh: u32, at: u32, h_ref: u32) {
    verify_at(veh, at, h_ref, 1);
}

/// The stub address of one site of `all` (`site` 0 boxes, 1 links).
#[must_use]
pub fn all_stub(s: AllStub, site: usize) -> u32 {
    let f: unsafe extern "C" fn() = match (s, site) {
        (AllStub::Stage1, 0) => horizon_stub_boxes,
        (AllStub::Stage1, _) => horizon_stub_links,
        (AllStub::Swap, 0) => swap_boxes_stub,
        (AllStub::Swap, _) => swap_links_stub,
        (AllStub::SwapVerify, 0) => swap_verify_boxes_stub,
        (AllStub::SwapVerify, _) => swap_verify_links_stub,
    };
    f as usize as u32
}

/// The stubs of an install with the stub set `set` and the group speed
/// sampler requested (`sampler`): `all`'s two sites by
/// [`swap::all_stubs`], the swap readers by [`stubs`] (`verify` is only
/// valid with `all`; its swap readers would be the lean ones).
#[must_use]
pub fn stubs_for(set: StubSet, sampler: bool) -> [u32; 5] {
    let mut s = stubs(set);
    for (i, a) in swap::all_stubs(set, sampler).into_iter().enumerate() {
        s[i] = all_stub(a, i);
    }
    s
}

/// The stubs' addresses for the swap stub set `set`: stage 1 (boxes,
/// links), curve, stopline (links), stopline_box. Stage 1 is the same in
/// every set here (the §36.28 `h` swap stubs of `all`: [`stubs_for`]);
/// `verify` has the lean swap readers.
#[must_use]
pub fn stubs(set: StubSet) -> [u32; 5] {
    let f: [unsafe extern "C" fn(); 5] = match set {
        StubSet::Full => [
            horizon_stub_boxes,
            horizon_stub_links,
            curve_stub,
            stopline_stub,
            stopline_box_stub,
        ],
        StubSet::Lean | StubSet::Verify => [
            horizon_stub_boxes,
            horizon_stub_links,
            curve_lean_stub,
            stopline_lean_stub,
            stopline_box_lean_stub,
        ],
    };
    f.map(|g| g as usize as u32)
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
    let began = scope().begin(this, crate::fast_step::live::current_tid(), kill_tripped());
    if began {
        // Validated again at least once per engine tick.
        TRIP_WINDOW.invalidate();
    }
    began
}

/// Slot-8 hook, after the original: inactive, cells folded (only for the
/// frame that began), the §36.25 group cells too when the sampler is on
/// (§36.27: into the totals of this frame's phase), and the §36.28 swap
/// cells.
pub fn frame_end(began: bool) {
    if began {
        scope().end(true);
        STATS_SWAP.fold(&CELLS_SWAP.take());
        if STATE.mode().sample {
            group_stats(ALT.is_off()).fold(&GROUP_CELLS_LIVE.take());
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
