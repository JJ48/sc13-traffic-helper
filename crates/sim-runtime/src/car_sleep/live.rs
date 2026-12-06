//! The live sleep stubs (x86 Windows): six call-site stubs and their Rust
//! bodies, and the frame / piece calls of the slot-37 stub.
//!
//! Register rules (SPEC_SKIP §2.3, §3, §5.4, Q7; [V] from the image, not
//! yet checked live):
//! - every stub tests `[PIECE.on]` first; outside a piece of a sleep frame
//!   it is a tail jump to the original (nothing of ours on the stack);
//! - every original runs for real with its own frame (a tail jump) or its
//!   stack arguments re-pushed and `ecx` as on entry, and pops them itself;
//! - `ebx`, `esi`, `edi`, `ebp` are never written, except `esi = A` on the
//!   two resume paths (H4 → `0x735ce1`, H3 → `0x734e35`), where the caller
//!   expects it (`0x7353fb mov esi,eax`; §3.4);
//! - the Rust bodies are `stdcall` and keep `ebx/esi/edi/ebp`; their float
//!   work is SSE single precision (the i686 target's SSE2 baseline); the
//!   x87 stack is never touched;
//! - per-car reads and writes are raw (no `VirtualQuery`): every address is
//!   one the game reads at that point (the agent the lookup returned, the
//!   entry and frame of the call, the trip record, the agent map).

use core::sync::atomic::{AtomicU32, Ordering};

use super::{CELLS_LIVE, Cell, H4Act, IntPre, PIECE, PieceState, RECS, Replays, SleepMem};

/// Raw memory of the game process.
#[derive(Clone, Copy, Debug)]
pub struct Raw;

impl SleepMem for Raw {
    #[inline(always)]
    unsafe fn rd(&self, a: u32) -> u32 {
        // SAFETY: the trait contract; an unaligned load is a plain `mov`.
        unsafe { (a as usize as *const u32).read_unaligned() }
    }
    #[inline(always)]
    unsafe fn rd8(&self, a: u32) -> u8 {
        // SAFETY: the trait contract.
        unsafe { (a as usize as *const u8).read() }
    }
    #[inline(always)]
    unsafe fn wr(&self, a: u32, v: u32) {
        // SAFETY: the trait contract.
        unsafe { (a as usize as *mut u32).write_unaligned(v) }
    }
    #[inline(always)]
    unsafe fn wr8(&self, a: u32, v: u8) {
        // SAFETY: the trait contract.
        unsafe { (a as usize as *mut u8).write(v) }
    }
}

/// The game's agent-map `operator[]` `0x728e30` (H3, H4), written before
/// the sites are patched and never cleared.
pub static LOOKUP_ORIG: AtomicU32 = AtomicU32::new(0);
/// The integrator `0x7339e0` (H5, #12).
pub static INT_ORIG: AtomicU32 = AtomicU32::new(0);
/// The horizon writer `0x72e2c0` (H1a).
pub static HORIZON_ORIG: AtomicU32 = AtomicU32::new(0);
/// The intents `0x72b690` (H1b).
pub static INTENTS_ORIG: AtomicU32 = AtomicU32::new(0);
/// The stop-line walk `0x72fbc0` (H2).
pub static WALK_ORIG: AtomicU32 = AtomicU32::new(0);
/// A's slot-write tail `0x735ce1` (the H4 resume).
pub static FOLLOW_RESUME: AtomicU32 = AtomicU32::new(0);
/// The lane pass's slot update `0x734e35` (the H3 resume).
pub static LANE_RESUME: AtomicU32 = AtomicU32::new(0);
/// Signal demand `0x720f60` (`thiscall(veh; A)`, `ret 4`).
pub static SIGNAL_FN: AtomicU32 = AtomicU32::new(0);
/// The reservation test `0x7250f0` (`thiscall(veh; A, rec, entry, link,
/// dir)`, `ret 0x14`, result in `al`).
pub static RESERVE_FN: AtomicU32 = AtomicU32::new(0);

type SignalFn = unsafe extern "thiscall" fn(u32, u32);
type ReserveFn = unsafe extern "thiscall" fn(u32, u32, u32, u32, u32, u32) -> u32;

/// The game's two replay calls.
#[derive(Clone, Copy, Debug)]
pub struct GameReplays;

impl Replays for GameReplays {
    unsafe fn signal(&self, veh: u32, a: u32) {
        let f = SIGNAL_FN.load(Ordering::Relaxed);
        if f == 0 {
            return;
        }
        // SAFETY: `f` is the profile's `0x720f60`, published before the
        // site went live; the call is the one A makes for this car.
        unsafe {
            let f = core::mem::transmute::<usize, SignalFn>(f as usize);
            f(veh, a);
        }
    }

    unsafe fn reserve(&self, veh: u32, a: u32, rec: u32, entry: u32, link: u32, dir: u32) -> bool {
        let f = RESERVE_FN.load(Ordering::Relaxed);
        if f == 0 {
            return false;
        }
        // SAFETY: as [`Self::signal`], `0x7250f0`.
        unsafe {
            let f = core::mem::transmute::<usize, ReserveFn>(f as usize);
            f(veh, a, rec, entry, link, dir) & 0xFF != 0
        }
    }
}

const ON: usize = core::mem::offset_of!(PieceState, on);

/// H4 (`0x7353f6`, `call 0x728e30` in car-following; `ecx` = the agent map
/// `veh + 0x1d0`, one stack argument `&entry.transIdx`, `ret 4`).
///
/// ```text
/// cmp [PIECE.on],0; je 9f
/// push ecx; push [esp+8]; call [LOOKUP_ORIG]   ; the real lookup: eax = A
/// pop ecx                                      ; esp = S again
/// push eax; lea edx,[esp+4]; push edx; push eax; push ecx
/// call h4_body                                 ; stdcall(map, A, S): 1 = skip
/// test eax,eax; pop eax                        ; eax = A
/// jnz 2f; ret 4                                ; run: back to 0x7353fb
/// 2: mov esi,eax; mov edx,[FOLLOW_RESUME]; mov [esp],edx; ret 4   ; 0x735ce1
/// 9: jmp [LOOKUP_ORIG]
/// ```
/// At `0x735ce1` `edi` (veh, kept), `esi = A` and `esp` = A's frame are
/// live; `eax`, `ebx`, `edx` are reloaded there (SPEC_SKIP §2.3).
///
/// # Safety
/// Never called from Rust except by the x86 tests: only its address is
/// written into the game's code.
#[unsafe(naked)]
pub unsafe extern "C" fn h4_stub() {
    core::arch::naked_asm!(
        "cmp dword ptr [{piece} + {on}], 0",
        "je 9f",
        "push ecx",
        "push dword ptr [esp + 8]",
        "call dword ptr [{orig}]",
        "pop ecx",
        "push eax",
        "lea edx, [esp + 4]",
        "push edx",
        "push eax",
        "push ecx",
        "call {body}",
        "test eax, eax",
        "pop eax",
        "jnz 2f",
        "ret 4",
        "2:",
        "mov esi, eax",
        "mov edx, dword ptr [{resume}]",
        "mov dword ptr [esp], edx",
        "ret 4",
        "9:",
        "jmp dword ptr [{orig}]",
        piece = sym PIECE,
        on = const ON,
        orig = sym LOOKUP_ORIG,
        body = sym h4_body,
        resume = sym FOLLOW_RESUME,
    )
}

/// H3 (`0x734c4a`, `call 0x728e30` in the lane pass; the same frame rules
/// as [`h4_stub`], resume at the slot update `0x734e35` with `esi = A`).
///
/// # Safety
/// As [`h4_stub`].
#[unsafe(naked)]
pub unsafe extern "C" fn h3_stub() {
    core::arch::naked_asm!(
        "cmp dword ptr [{piece} + {on}], 0",
        "je 9f",
        "push ecx",
        "push dword ptr [esp + 8]",
        "call dword ptr [{orig}]",
        "pop ecx",
        "push eax",
        "lea edx, [esp + 4]",
        "push edx",
        "push eax",
        "push ecx",
        "call {body}",
        "test eax, eax",
        "pop eax",
        "jnz 2f",
        "ret 4",
        "2:",
        "mov esi, eax",
        "mov edx, dword ptr [{resume}]",
        "mov dword ptr [esp], edx",
        "ret 4",
        "9:",
        "jmp dword ptr [{orig}]",
        piece = sym PIECE,
        on = const ON,
        orig = sym LOOKUP_ORIG,
        body = sym h3_body,
        resume = sym LANE_RESUME,
    )
}

macro_rules! prepass_stub {
    ($(#[$m:meta])* $name:ident, $body:ident, $orig:ident) => {
        $(#[$m])*
        ///
        /// ```text
        /// cmp [PIECE.on],0; je 9f
        /// push ecx; push [esp+8]; push ecx       ; veh, entry
        /// call body                              ; stdcall(veh, entry): 1 = skip
        /// pop ecx; test eax,eax; jnz 2f
        /// 9: jmp [ORIG]                          ; run: the frame untouched
        /// 2: ret 12                              ; skip (no live register after)
        /// ```
        ///
        /// # Safety
        /// Never called from Rust except by the x86 tests: only its address
        /// is written into the game's code.
        #[unsafe(naked)]
        pub unsafe extern "C" fn $name() {
            core::arch::naked_asm!(
                "cmp dword ptr [{piece} + {on}], 0",
                "je 9f",
                "push ecx",
                "push dword ptr [esp + 8]",
                "push ecx",
                "call {body}",
                "pop ecx",
                "test eax, eax",
                "jnz 2f",
                "9:",
                "jmp dword ptr [{orig}]",
                "2:",
                "ret 12",
                piece = sym PIECE,
                on = const ON,
                body = sym $body,
                orig = sym $orig,
            )
        }
    };
}

prepass_stub!(
    /// H1a (`0x735ecc`, `call 0x72e2c0(entry, link, dir)`, `ecx` = veh,
    /// `ret 0xc`; no live register after the call).
    h1a_stub,
    h1a_body,
    HORIZON_ORIG
);
prepass_stub!(
    /// H1b (`0x735ed6`, `call 0x72b690(entry, link, dir)`, `ecx` = veh,
    /// `ret 0xc`; no live register after the call).
    h1b_stub,
    h1b_body,
    INTENTS_ORIG
);
prepass_stub!(
    /// H2 (`0x73602b`, `call 0x72fbc0(entry, link, dir)`, `ecx` = veh,
    /// `ret 0xc`; `eax` / `ecx` reloaded after the call, Q7 item 3).
    h2_stub,
    h2_body,
    WALK_ORIG
);

/// `xmm0..7` around the post body.
const XMM: usize = 128;

/// H5 (#12 `0x736381`, `call 0x7339e0(linkRec, link, dir, vec)`, `ecx` =
/// veh, `ret 0x10`; `eax` reloaded at `0x736386`).
///
/// ```text
/// cmp [PIECE.on],0; je 9f
/// push ecx; lea eax,[esp+8]; push eax; push ecx
/// call int_pre_body            ; stdcall(veh, &args) -> word (0 = nothing after)
/// pop ecx; test eax,eax; jz 9f ; nothing marked or pending: tail jump
/// push eax                     ; the word
/// push [esp+20] x4; call [INT_ORIG]   ; the original; pops 16
/// push eax; sub esp,128; movdqu [esp..],xmm0..7
/// lea eax,[esp+140]; push [esp+132]; push eax
/// call int_post_body           ; stdcall(&args, word): restore, compare
/// movdqu xmm0..7,[esp..]; add esp,128; pop eax; add esp,4
/// ret 16
/// 9: jmp [INT_ORIG]
/// ```
///
/// # Safety
/// As [`h4_stub`].
#[unsafe(naked)]
pub unsafe extern "C" fn int_stub() {
    core::arch::naked_asm!(
        "cmp dword ptr [{piece} + {on}], 0",
        "je 9f",
        "push ecx",
        "lea eax, [esp + 8]",
        "push eax",
        "push ecx",
        "call {pre}",
        "pop ecx",
        "test eax, eax",
        "jz 9f",
        "push eax",
        ".rept 4",
        "push dword ptr [esp + 20]",
        ".endr",
        "call dword ptr [{orig}]",
        "push eax",
        "sub esp, {xmm}",
        "movdqu xmmword ptr [esp], xmm0",
        "movdqu xmmword ptr [esp + 16], xmm1",
        "movdqu xmmword ptr [esp + 32], xmm2",
        "movdqu xmmword ptr [esp + 48], xmm3",
        "movdqu xmmword ptr [esp + 64], xmm4",
        "movdqu xmmword ptr [esp + 80], xmm5",
        "movdqu xmmword ptr [esp + 96], xmm6",
        "movdqu xmmword ptr [esp + 112], xmm7",
        "lea eax, [esp + {args}]",
        "push dword ptr [esp + {word}]",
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
        "pop eax",
        "add esp, 4",
        "ret 16",
        "9:",
        "jmp dword ptr [{orig}]",
        piece = sym PIECE,
        on = const ON,
        pre = sym int_pre_body,
        post = sym int_post_body,
        orig = sym INT_ORIG,
        xmm = const XMM,
        // xmm, C's eax, the word, the return address.
        args = const XMM + 4 + 4 + 4,
        word = const XMM + 4,
    )
}

/// H4's decision: `1` = the body was replaced (resume at `0x735ce1`).
///
/// # Safety
/// Only called by [`h4_stub`] with the call's `ecx` (the map), the agent
/// the real lookup returned and the stub's `esp` at entry.
unsafe extern "stdcall" fn h4_body(map: u32, a: u32, s: u32) -> u32 {
    let now = PIECE.now();
    let this = PIECE.this.load(Ordering::Relaxed);
    // SAFETY: the stub's contract: A's frame at `0x7353f6` (SPEC_SKIP
    // §2.3), its agent and its vehicle.
    let act =
        unsafe { super::follow(&Raw, &GameReplays, &RECS, &CELLS_LIVE, now, this, map, a, s) };
    u32::from(act == H4Act::Skip)
}

/// H3's decision: `1` = the car's lane-pass part was replaced (resume at
/// `0x734e35`).
///
/// # Safety
/// Only called by [`h3_stub`] as [`h4_body`], at `0x734c4a`.
unsafe extern "stdcall" fn h3_body(map: u32, a: u32, s: u32) -> u32 {
    let now = PIECE.now();
    let this = PIECE.this.load(Ordering::Relaxed);
    // SAFETY: the stub's contract: the lane pass's frame (§3.4).
    u32::from(unsafe { super::lane(&Raw, &RECS, &CELLS_LIVE, now, this, map, a, s) })
}

/// H1a's decision.
///
/// # Safety
/// Only called by [`h1a_stub`] with the call's `ecx` and its first stack
/// argument.
unsafe extern "stdcall" fn h1a_body(veh: u32, entry: u32) -> u32 {
    let now = PIECE.now();
    let this = PIECE.this.load(Ordering::Relaxed);
    // SAFETY: the stub's contract.
    u32::from(unsafe { super::horizon(&Raw, &RECS, &CELLS_LIVE, now, this, veh, entry) })
}

/// H1b's decision.
///
/// # Safety
/// As [`h1a_body`], from [`h1b_stub`].
unsafe extern "stdcall" fn h1b_body(veh: u32, entry: u32) -> u32 {
    let now = PIECE.now();
    let this = PIECE.this.load(Ordering::Relaxed);
    // SAFETY: the stub's contract.
    u32::from(unsafe {
        super::granted(
            &Raw,
            &RECS,
            &CELLS_LIVE,
            now,
            this,
            veh,
            entry,
            Cell::H1bCalls,
            Cell::H1bSkip,
        )
    })
}

/// H2's decision.
///
/// # Safety
/// As [`h1a_body`], from [`h2_stub`].
unsafe extern "stdcall" fn h2_body(veh: u32, entry: u32) -> u32 {
    let now = PIECE.now();
    let this = PIECE.this.load(Ordering::Relaxed);
    // SAFETY: the stub's contract.
    u32::from(unsafe {
        super::granted(
            &Raw,
            &RECS,
            &CELLS_LIVE,
            now,
            this,
            veh,
            entry,
            Cell::H2Calls,
            Cell::H2Skip,
        )
    })
}

/// H5 before the call: the word for the post body (`0` = nothing after).
///
/// # Safety
/// Only called by [`int_stub`] with the call's `ecx` and a pointer to its
/// four stack arguments.
unsafe extern "stdcall" fn int_pre_body(veh: u32, at: u32) -> u32 {
    let now = PIECE.now();
    let this = PIECE.this.load(Ordering::Relaxed);
    // SAFETY: the stub's contract: argument 4 is the direction's vector.
    unsafe {
        let vec = Raw.rd(at.wrapping_add(12));
        super::integrate_pre(&Raw, &RECS, &CELLS_LIVE, now, this, veh, vec).word()
    }
}

/// H5 after the call.
///
/// # Safety
/// Only called by [`int_stub`] after the real call, with the arguments'
/// address and the pre body's word.
unsafe extern "stdcall" fn int_post_body(at: u32, word: u32) {
    let now = PIECE.now();
    let veh = PIECE.this.load(Ordering::Relaxed);
    // SAFETY: the stub's contract (the pre body checked `ecx` == this).
    unsafe {
        let vec = Raw.rd(at.wrapping_add(12));
        super::integrate_post(&Raw, &RECS, &CELLS_LIVE, now, veh, vec, IntPre::of(word));
    }
}

fn addr(f: unsafe extern "C" fn()) -> u32 {
    f as usize as u32
}

/// The stub addresses: `[H4, H3, H1a, H1b, H2, H5]`.
#[must_use]
pub fn stubs() -> [u32; 6] {
    [
        addr(h4_stub),
        addr(h3_stub),
        addr(h1a_stub),
        addr(h1b_stub),
        addr(h2_stub),
        addr(int_stub),
    ]
}

/// Start of a slot-37 call (main thread): `sleeps` = installed and a sleep
/// frame ([`super::eligible`]).
#[inline(never)]
pub fn frame_begin(this: u32, sleeps: bool) {
    PIECE.begin_frame(this, sleeps);
}

/// Start of a piece of the frame (`live`: armed, kill switch clear).
#[inline(never)]
pub fn piece_begin(live: bool) {
    PIECE.begin_piece(live);
}

/// End of the slot-37 call: no piece open; the cells are folded.
#[inline(never)]
pub fn end_frame() {
    let p = PIECE.end_frame();
    let c = CELLS_LIVE.take();
    super::STATS.record_frame(p, &c);
}

#[cfg(test)]
mod tests;
