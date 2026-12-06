//! §36.40 Standing cars sleep on the extra car steps
//! (`SC13_CAR_STEP_SLEEP`, `docs/re/SPEC_SKIP.md`).
//!
//! **Idea.** With the fixed fine car step (`SC13_CAR_STEP_MAX`) a frame
//! has `k` car sub-steps. At the peaks two thirds of the link cars do not
//! move in a given extra sub-step. A standing link car whose inputs did not
//! change since the previous sub-step of the same frame is left out of the
//! integrator `0x7339e0` (C), of car-following `0x735300` (A) and of the
//! pre-pass `0x735d90`, so that its state after the sub-step is bit for bit
//! what the game would have produced (SPEC_SKIP short answer 7: every skip
//! is exact on its own, and a late wake is always safe).
//!
//! **The rule** (SPEC_SKIP §5.1, decided at H4 for every link car on
//! sub-steps `n >= 2` of a frame):
//! - (b) `v`, target and brake are `+0.0` (bitwise), flags have bits 0 and 2
//!   and none of [`MUST_AWAKE`];
//! - (c) the path is not empty and `+0x1c4 <= 0`;
//! - (e) the lane slot has a car (`transIdx != -1`), and `+0x1c0` names it;
//! - (f) no lane-change try is eligible, or flag bit 14 refuses it;
//! - (a, d) the car ran H4 in sub-step `n - 1` of the frame, with the same
//!   agent and trip stamp, and the [`SNAP`]-word snapshot taken now equals
//!   the one taken then, bit for bit (the fixed point: one real evaluation
//!   mapped these inputs onto themselves, so it would again).
//!
//! Then:
//! - **H5** (#12 `0x736381`, before the call): if `0 < +0x180` and
//!   `fl(rec+0x58 + h) <= rec+0`, the timers are made up in the game's f32
//!   order (§5.3) and the entry gets the marker `+4 =` [`MARKER`] (C skips
//!   an entry with `+0 != +4`); after the call every marked entry gets
//!   `+4 = +0` back, before pose / commit copies `+4` into `+0`.
//! - **H4** (`0x7353f6`, the agent lookup in A; `c,a`): the body is skipped
//!   and the stub returns into A's own slot-write tail `0x735ce1` with
//!   `esi = A`, after replaying signal demand `0x720f60`, the reservation
//!   test `0x7250f0`, the left-try mark `+0x1d4 |= 0x40` and the clearing of
//!   flag bits 15 / 16 (§2.4).
//! - **Pre-pass** (`c,a,prepass`) in sub-step `n + 1` for a car that slept
//!   in A and C in `n`, with the same `h`: the horizon writer (H1a
//!   `0x735ecc`), the intents (H1b `0x735ed6`) and the stop-line walk (H2
//!   `0x73602b`) return at once; in the lane pass (H3 `0x734c4a`) the car's
//!   part returns into the slot update `0x734e35` with `+0x1d4 &= ~0x40`
//!   when its leader's flag bits 1 and 18 are unchanged (§3.5).
//!
//! **Verify** (`verify`, §5.5): every hook decides exactly as above but the
//! game always runs; the predictions are compared with what it did (misses
//! per field, must be 0).
//!
//! Everything here except [`live`] is portable and allocation-free.

use core::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use crate::car_step::add64;

/// Environment variable: `off` (or unset), `verify`, `c`, `c,a` or
/// `c,a,prepass` (trimmed, ASCII case-insensitive, spaces around the
/// commas allowed).
pub const CAR_STEP_SLEEP_ENV: &str = "SC13_CAR_STEP_SLEEP";

/// Mode bit: V0, predict and compare, change nothing.
pub const SLEEP_VERIFY: u32 = 1;
/// Mode bit: V1, the integrator skip (H5) for cars asleep at H4.
pub const SLEEP_C: u32 = 2;
/// Mode bit: V2, the car-following skip (H4) with the replays.
pub const SLEEP_A: u32 = 4;
/// Mode bit: V3, the pre-pass skips (H1a, H1b, H2, H3).
pub const SLEEP_PRE: u32 = 8;
/// Every skipping bit.
pub const SLEEP_SKIPS: u32 = SLEEP_C | SLEEP_A | SLEEP_PRE;

/// The mode bits this build accepts (the rollout stages of SPEC_SKIP
/// §5.6 were added one by one: V0 `verify`, V1 `c`, V2 `c,a`, V3
/// `c,a,prepass`).
pub const STAGES: u32 = SLEEP_VERIFY | SLEEP_SKIPS;

/// Parses [`CAR_STEP_SLEEP_ENV`]: `Some(0)` for `off`, the mode word for
/// `verify`, `c`, `c,a`, `c,a,prepass`; `None` otherwise (and for a value
/// outside [`STAGES`]).
#[must_use]
pub fn parse_mode(v: &str) -> Option<u32> {
    let t = v.trim();
    if t.eq_ignore_ascii_case("off") {
        return Some(0);
    }
    if t.eq_ignore_ascii_case("verify") {
        return (STAGES & SLEEP_VERIFY != 0).then_some(SLEEP_VERIFY);
    }
    let mut want = [("c", SLEEP_C), ("a", SLEEP_A), ("prepass", SLEEP_PRE)].into_iter();
    let mut m = 0u32;
    for item in t.split(',') {
        let (name, bit) = want.next()?;
        if !item.trim().eq_ignore_ascii_case(name) {
            return None;
        }
        m |= bit;
    }
    (m & !STAGES == 0).then_some(m)
}

/// The name of a mode word (`off`, `verify`, `c`, `c,a`, `c,a,prepass`).
#[derive(Clone, Copy, Debug)]
pub struct ModeName(pub u32);

impl core::fmt::Display for ModeName {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let m = self.0;
        f.write_str(if m == 0 {
            "off"
        } else if m & SLEEP_VERIFY != 0 {
            "verify"
        } else if m & SLEEP_PRE != 0 {
            "c,a,prepass"
        } else if m & SLEEP_A != 0 {
            "c,a"
        } else {
            "c"
        })
    }
}

/// `true` if `mode` needs the pre-pass hooks (H1a, H1b, H2, H3): verify
/// (to predict them) and `c,a,prepass`.
#[must_use]
pub const fn wants_prepass(mode: u32) -> bool {
    mode & (SLEEP_VERIFY | SLEEP_PRE) != 0
}

// ---------------------------------------------------------------------------
// Facts about the game's code (SPEC_SKIP; [V] = read in the image, not yet
// checked live). ONE place.

/// Agent `+0x40`: the flags word [V].
pub const A_FLAGS: u32 = 0x40;
/// Agent `+0x9c..+0xcb`: the legs (12 words) [V].
pub const A_LEGS: u32 = 0x9c;
/// Number of leg words.
pub const LEG_WORDS: u32 = 12;
/// Agent `+0xcc` / `+0xd0`: path begin / end (empty iff equal) [V].
pub const A_PATH_BEGIN: u32 = 0xcc;
/// See [`A_PATH_BEGIN`].
pub const A_PATH_END: u32 = 0xd0;
/// Agent `+0x15c`: `v` [V].
pub const A_V: u32 = 0x15c;
/// Agent `+0x160`: target speed [V].
pub const A_TGT: u32 = 0x160;
/// Agent `+0x164`: horizon `H` [V].
pub const A_H: u32 = 0x164;
/// Agent `+0x168`: brake per step [V].
pub const A_BRAKE: u32 = 0x168;
/// Agent `+0x174`: gap [V].
pub const A_GAP: u32 = 0x174;
/// Agent `+0x180`: stuck timer [V].
pub const A_T180: u32 = 0x180;
/// Agent `+0x184`: stood time [V].
pub const A_T184: u32 = 0x184;
/// Agent `+0x188`, `+0x18c`, `+0x190`: stop line and its two companions [V].
pub const A_STOP: u32 = 0x188;
/// Agent `+0x1a0`: reservation gap [V].
pub const A_RES: u32 = 0x1a0;
/// Agent `+0x1c0`: the leader's `transIdx` (or −1) [V].
pub const A_LEADER: u32 = 0x1c0;
/// Agent `+0x1c4`: pending reservation drain [V].
pub const A_DRAIN: u32 = 0x1c4;
/// Agent `+0x1d0..+0x1d3`: lane bytes (old, old, lane, target) [V].
pub const A_LANES: u32 = 0x1d0;
/// Agent `+0x1d2`: the lane byte [V].
pub const A_LANE: u32 = 0x1d2;
/// Agent `+0x1d4`: lane-try byte (`2` = try gate, `0x40` = left tried) [V].
pub const A_TRY: u32 = 0x1d4;
/// `+0x1d4` bit 1: lane tries allowed [V].
pub const TRY_GATE: u8 = 2;
/// `+0x1d4` bit 6: the left try was made [V].
pub const TRY_LEFT: u8 = 0x40;

/// `veh + 0x29c`: the car step `h` [V].
pub const V_H: u32 = 0x29c;
/// `veh + 0x1d0`: the agent hash map (`ecx` of `0x728e30`) [V].
pub const V_MAP: u32 = 0x1d0;
/// `veh + 0x1d4` / `+0x1d8`: its bucket array and bucket count [V].
pub const V_BUCKETS: u32 = 0x1d4;
/// See [`V_BUCKETS`].
pub const V_COUNT: u32 = 0x1d8;
/// `veh + 0xc`: the object holding the trip records [V].
pub const V_RECOBJ: u32 = 0xc;
/// `[veh + 0xc] + 0x14`: the trip record array [V].
pub const RECOBJ_ARRAY: u32 = 0x14;
/// Bytes per trip record [V].
pub const REC_STRIDE: u32 = 0x5c;
/// Trip record `+0`: the trip-time limit [V].
pub const REC_LIMIT: u32 = 0;
/// Trip record `+0x30`: the trip identity stamp ([I] as an identity) [V].
pub const REC_STAMP: u32 = 0x30;
/// Trip record `+0x54`: the speed limit [V].
pub const REC_VMAX: u32 = 0x54;
/// Trip record `+0x58`: the trip time [V].
pub const REC_T58: u32 = 0x58;
/// Agent-map node: `+0` key, agent at `+4`, next node at `+0x1dc` [V].
pub const NODE_AGENT: u32 = 4;
/// See [`NODE_AGENT`].
pub const NODE_NEXT: u32 = 0x1dc;
/// The longest bucket chain the raw lookup walks (a longer one is a miss:
/// the car stays awake).
pub const CHAIN_MAX: u32 = 64;

/// Entry `+0` / `+4` / `+0x10`: position, stepped position, `transIdx` [V].
pub const E_POS: u32 = 0;
/// See [`E_POS`].
pub const E_NEXT: u32 = 4;
/// See [`E_POS`].
pub const E_TIDX: u32 = 0x10;
/// Bytes per car-vector entry [V].
pub const ENTRY_BYTES: u32 = 20;
/// The most entries a direction's vector may hold (the §36.35 walk's
/// limit); more is a misread vector: nothing is made up.
pub const MAX_ENTRIES: u32 = 65_536;

/// H4 frame, relative to `S` = `esp` at the stub's entry (`S = F − 8`,
/// SPEC_SKIP §2.3) [V]: the entry pointer.
pub const S_ENTRY: u32 = 0x1c;
/// The trip record of the entry's car.
pub const S_REC: u32 = 0x20;
/// The lane slots: `{agent, transIdx, pos, param}` at `S + 0x58 + 16·l`.
pub const S_SLOT: u32 = 0x58;
/// Bytes per lane slot.
pub const SLOT_BYTES: u32 = 16;
/// Lane slots in A's frame (`F + 0x50 .. F + 0x8f`).
pub const SLOTS: u32 = 4;
/// `link`, `dir`, `laneCount` (A's stack arguments).
pub const S_LINK: u32 = 0xa0;
/// See [`S_LINK`].
pub const S_DIR: u32 = 0xa4;
/// See [`S_LINK`].
pub const S_LANES: u32 = 0xa8;
/// H3 frame (lane pass, `S' = F' − 8`, §3.4) [V]: the entry pointer.
pub const S3_ENTRY: u32 = 0x84;

/// SPEC_SKIP §5.1: flag bits that keep a car awake: 1, 3, 4, 5, 6, 7, 8,
/// 9, 10, 12, 13, 17, 18, 19, 20, 21, 22, 24.
pub const MUST_AWAKE: u32 = 0x017E_37FA;
/// Flag bits 0 (stop mode) and 2 (bound to the leader): both set.
pub const MUST_SET: u32 = 0x5;
/// `0x731dc0` refuses a lane try at once on these own flags (§2.4 step 6).
pub const REFUSE: u32 = 0x0142_37EA;
/// Flag bit 14: refuses a lane try too.
pub const BIT14: u32 = 0x4000;
/// Flag bits 15 / 16: set by another car's lane pass, cleared by A (§2.4
/// step 9): masked in the snapshot, replayed clear.
pub const BITS_15_16: u32 = 0x18000;
/// The leader's flag bits 1 and 18 (W3).
pub const LEADER_BITS: u32 = 0x40002;
/// The integrator marker: a quiet NaN (`ucomiss` sets PF, no #IA).
pub const MARKER: u32 = 0x7FC0_5A5A;
/// `FLT_MAX` (the reservation gap after a true `0x7250f0`).
pub const FLT_MAX_BITS: u32 = 0x7F7F_FFFF;
/// `10.0f32`: the signal-demand threshold on `+0x184` (§2.4 step 1).
pub const SIGNAL_T184: f32 = 10.0;

const _: () = assert!(REFUSE & !MUST_AWAKE == 0);
const _: () = assert!(CELLS == 109);
const _: () = assert!(MUST_AWAKE & MUST_SET == 0 && MUST_AWAKE & BITS_15_16 == 0);
const _: () = assert!(MUST_AWAKE & BIT14 == 0);

// ---------------------------------------------------------------------------
// Records (§5.2): a flat array indexed by `transIdx`.

/// The `transIdx` range of the records (`horizon::MAX_IDX`, the trip-record
/// range the code base already uses). A car at or above it never sleeps
/// (counted as an overflow).
pub const MAX_IDX: u32 = crate::horizon::MAX_IDX;

/// Words of the §5.1(d) snapshot.
pub const SNAP: usize = 35;
/// Snapshot word: entry `+0`.
pub const N_POS: usize = 0;
/// Snapshot word: entry `+0x10`.
pub const N_TIDX: usize = 1;
/// Snapshot word: flags with bits 15 / 16 masked.
pub const N_FLAGS: usize = 2;
/// Snapshot words 3..=13: `+0x15c`, `+0x160`, `+0x164`, `+0x168`,
/// `+0x174`, `+0x188`, `+0x18c`, `+0x190`, `+0x1a0`, `+0x1c0`, `+0x1c4`.
pub const N_FIELDS: usize = 3;
/// The agent offsets of [`N_FIELDS`], in order.
pub const FIELD_OFFS: [u32; 11] = [
    A_V, A_TGT, A_H, A_BRAKE, A_GAP, A_STOP, 0x18c, 0x190, A_RES, A_LEADER, A_DRAIN,
];
/// Snapshot word: the lane bytes `+0x1d0..+0x1d3`.
pub const N_LANES: usize = 14;
/// Snapshot word: `+0x1d4` with `0x40` masked.
pub const N_TRY: usize = 15;
/// Snapshot words 16..=27: the legs.
pub const N_LEGS: usize = 16;
/// Snapshot word: `+0xcc`.
pub const N_PATH: usize = 28;
/// Snapshot word: `h`.
pub const N_STEP: usize = 30;
/// Snapshot words: the slot `{agent, transIdx, pos}` of lane `+0x1d2`.
pub const N_SLOT: usize = 31;
/// Snapshot word: the leader's `flags & 0x40002`.
pub const N_LEADER: usize = 34;
const _: () = assert!(N_FIELDS + FIELD_OFFS.len() == N_LANES && N_LEGS + 12 == N_PATH);
const _: () = assert!(N_PATH + 2 == N_STEP && N_SLOT + 3 == N_LEADER && N_LEADER + 1 == SNAP);

/// Words of the pre-pass verify scratch (`+0x164`, `+0x188`, `+0x18c`,
/// `+0x190`, `+0x1c4`, flags, lane bytes, `+0x1d4`, entry `+0x10`).
pub const PV: usize = 9;

/// Record word: serial of the sub-step of the last H4 snapshot.
pub const R_H4: usize = 0;
/// Record word: serial of the sub-step in which A slept (or would sleep).
pub const R_SLEPT_A: usize = 1;
/// Record word: serial of the sub-step in which C slept (or would sleep).
pub const R_SLEPT_C: usize = 2;
/// Record word: serial of the sub-step in which H1a granted the pre-pass.
pub const R_PRE: usize = 3;
/// Record word: the agent at the last H4.
pub const R_AGENT: usize = 4;
/// Record word: the entry pointer at the H1a grant.
pub const R_ENTRY: usize = 5;
/// Record word: the trip stamp `rec + 0x30` at the last H4.
pub const R_STAMP: usize = 6;
/// Record words: the agent map's bucket array and count at the last H4.
pub const R_BUCKETS: usize = 7;
/// See [`R_BUCKETS`].
pub const R_COUNT: usize = 8;
/// Record word: the raw flags at the last H4 (verify).
pub const R_FLAGS: usize = 9;
/// Record word: the raw `+0x1d4` byte at the last H4, `| 0x100` if the left
/// try was eligible (verify).
pub const R_TRY: usize = 10;
/// Record words: the predicted `rec + 0x58`, `+0x180`, `+0x184` (verify).
pub const R_PRED: usize = 11;
/// Record word: serial of a pending integrator compare (verify).
pub const R_VCHECK: usize = 14;
/// Record word: serial of a pending pre-pass compare (verify).
pub const R_PREV: usize = 15;
/// Record words: the snapshot.
pub const R_SNAP: usize = 16;
/// Record words: the pre-pass verify scratch.
pub const R_PV: usize = R_SNAP + SNAP;
/// Words per record.
pub const REC_WORDS: usize = R_PV + PV;
/// `R_TRY` flag: the left try was eligible at H4.
pub const TRY_LEFT_ELIGIBLE: u32 = 0x100;

/// One car's record (main thread; plain loads and stores).
#[derive(Debug)]
#[repr(C)]
pub struct Rec {
    w: [AtomicU32; REC_WORDS],
}

impl Rec {
    const fn new() -> Self {
        Self {
            w: [const { AtomicU32::new(0) }; REC_WORDS],
        }
    }

    /// Word `i` (`0` out of range).
    #[inline(always)]
    #[must_use]
    pub fn get(&self, i: usize) -> u32 {
        self.w.get(i).map_or(0, |c| c.load(Ordering::Relaxed))
    }

    /// Sets word `i` (nothing out of range).
    #[inline(always)]
    pub fn set(&self, i: usize, v: u32) {
        if let Some(c) = self.w.get(i) {
            c.store(v, Ordering::Relaxed);
        }
    }
}

/// The records of every `transIdx` below [`MAX_IDX`] (`.bss`, no heap;
/// `MAX_IDX · REC_WORDS · 4` bytes = 3.75 MiB). Records are frame-local
/// through the sub-step serials: nothing is cleared per frame, and a
/// serial is never reused before [`Records::clear`] (bind, drain).
#[derive(Debug)]
#[repr(C)]
pub struct Records {
    r: [Rec; MAX_IDX as usize],
}

impl Default for Records {
    fn default() -> Self {
        Self::new()
    }
}

impl Records {
    /// Every record empty.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            r: [const { Rec::new() }; MAX_IDX as usize],
        }
    }

    /// The record of `t` (`None` at or above [`MAX_IDX`], or negative).
    #[inline(always)]
    #[must_use]
    pub fn get(&self, t: u32) -> Option<&Rec> {
        self.r.get(t as usize)
    }

    /// Clears every record.
    pub fn clear(&self) {
        for r in &self.r {
            for w in &r.w {
                w.store(0, Ordering::Relaxed);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// The sub-step state.

/// The sub-step serial and the piece of the frame (main thread). `on` is
/// what the stubs test first: non-zero only inside a piece of a sleep
/// frame (a split plan of `k >= 2` pieces of the cartraffic instance, the
/// hook armed and the kill switch clear at the piece's start).
#[derive(Debug)]
#[repr(C)]
pub struct PieceState {
    /// Non-zero inside a piece of a sleep frame.
    pub on: AtomicU32,
    /// The piece (1-based; 0 outside).
    pub piece: AtomicU32,
    /// The sub-step serial (never 0 inside a piece).
    pub serial: AtomicU32,
    /// The frame's vehicle (the slot-37 `this`).
    pub this: AtomicU32,
    /// The bound mode word (0 = not installed).
    pub mode: AtomicU32,
    /// `true` from the frame's start while its pieces may sleep.
    pub frame: AtomicU32,
}

impl Default for PieceState {
    fn default() -> Self {
        Self::new()
    }
}

/// The serial wraps before this (never 0 inside a piece).
const SERIAL_WRAP: u32 = u32::MAX - 8;

/// What a hook reads of the piece state, once per call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Now {
    /// The piece (1-based; 0 = inactive: every hook runs the game).
    pub piece: u32,
    /// The sub-step serial.
    pub serial: u32,
    /// The mode word.
    pub mode: u32,
}

impl PieceState {
    /// Off.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            on: AtomicU32::new(0),
            piece: AtomicU32::new(0),
            serial: AtomicU32::new(0),
            this: AtomicU32::new(0),
            mode: AtomicU32::new(0),
            frame: AtomicU32::new(0),
        }
    }

    /// The state a hook acts on.
    #[inline(always)]
    #[must_use]
    pub fn now(&self) -> Now {
        if self.on.load(Ordering::Relaxed) == 0 {
            return Now {
                piece: 0,
                serial: 0,
                mode: 0,
            };
        }
        Now {
            piece: self.piece.load(Ordering::Relaxed),
            serial: self.serial.load(Ordering::Relaxed),
            mode: self.mode.load(Ordering::Relaxed),
        }
    }

    /// Start of a slot-37 call: `sleeps` = a sleep frame (the cartraffic
    /// instance, a split plan of `k >= 2` pieces, installed). The serial
    /// jumps by 2, so no record of an earlier frame is "the previous
    /// sub-step" of this frame's first piece.
    pub fn begin_frame(&self, this: u32, sleeps: bool) {
        self.on.store(0, Ordering::Relaxed);
        self.piece.store(0, Ordering::Relaxed);
        self.frame.store(u32::from(sleeps), Ordering::Relaxed);
        if sleeps {
            self.this.store(this, Ordering::Relaxed);
            self.bump(2);
        }
    }

    fn bump(&self, by: u32) {
        let s = self.serial.load(Ordering::Relaxed);
        let s = if s >= SERIAL_WRAP { 1 } else { s + by };
        self.serial.store(s, Ordering::Relaxed);
    }

    /// Start of a piece: `live` = the hook still armed and the kill switch
    /// clear. A piece that is not live ends the sleep for the rest of the
    /// frame. Returns `true` if the piece is on.
    pub fn begin_piece(&self, live: bool) -> bool {
        if self.frame.load(Ordering::Relaxed) == 0 {
            return false;
        }
        if !live {
            self.frame.store(0, Ordering::Relaxed);
            self.on.store(0, Ordering::Relaxed);
            self.piece.store(0, Ordering::Relaxed);
            return false;
        }
        self.bump(1);
        let p = self.piece.load(Ordering::Relaxed).saturating_add(1);
        self.piece.store(p, Ordering::Relaxed);
        self.on.store(1, Ordering::Relaxed);
        true
    }

    /// End of the slot-37 call: no piece open. Returns the pieces run.
    pub fn end_frame(&self) -> u32 {
        self.on.store(0, Ordering::Relaxed);
        self.frame.store(0, Ordering::Relaxed);
        let p = self.piece.load(Ordering::Relaxed);
        self.piece.store(0, Ordering::Relaxed);
        p
    }
}

// ---------------------------------------------------------------------------
// Counters.

/// Per-frame counters (plain `u32`, folded into [`Stats`] once per frame).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Cell {
    /// H4 calls on piece 1 (W1: everyone runs).
    H4First,
    /// H4 calls on pieces 2..k.
    H4Later,
    /// Of those, asleep (A skipped, or would be in `verify` / `c`).
    H4Asleep,
    /// H4 calls whose vehicle is not the frame's.
    H4Other,
    /// H4 calls whose frame did not check (`[S+4] != [S+0x1c] + 0x10`, or
    /// the trip record in the frame is not `base + t·0x5c`): run.
    H4Frame,
    /// H4 calls of a car at or above [`MAX_IDX`]: run.
    H4Index,
    /// Awake on a later piece: not standing (`v`, target or brake not
    /// `+0.0`).
    WMoving,
    /// Awake: no snapshot of the previous sub-step (new to H4 this frame).
    WNoSnap,
    /// Awake: a snapshot word other than the ones below changed (the fixed
    /// point is not reached yet).
    WChanged,
    /// Awake W2: the slot changed, is empty, out of range, or is not the
    /// leader `+0x1c0`.
    W2,
    /// Awake W3: the leader's flag bits 1 / 18 changed.
    W3,
    /// Awake W4: own flags changed, a [`MUST_AWAKE`] bit, or bit 0 / 2
    /// missing.
    W4,
    /// Awake W7: `h` changed.
    W7,
    /// Awake W8: a lane try is eligible and not refused.
    W8,
    /// Awake W9: `+0x1c4 > 0` or the path is empty.
    W9,
    /// Awake W10: legs, path, lane bytes, agent or trip stamp changed.
    W10,
    /// Replay: signal demand `0x720f60` called.
    RSignal,
    /// Replay: the reservation test `0x7250f0` called.
    RReserve,
    /// Of those, true (`+0x1a0 = FLT_MAX` written).
    RReserveTrue,
    /// Replay: `+0x1d4 |= 0x40` (left try eligible).
    RLeft,
    /// #12 calls on pieces 2..k.
    IntCalls,
    /// #12 calls whose vehicle is not the frame's.
    IntOther,
    /// #12 calls whose vector did not check (nothing made up).
    IntShape,
    /// Live link entries (`transIdx` in range) seen at #12 on pieces 2..k.
    IntEntries,
    /// Of those, asleep at H4 in this sub-step.
    IntAsleep,
    /// Of those, made up and marked (C skipped, or would be in `verify`).
    CSkip,
    /// Awake at C, W5: the stuck test (`0 >= +0x180`).
    W5,
    /// Awake at C, W6: the trip timeout (`fl(rec+0x58 + h) > rec+0`).
    W6,
    /// Awake at C: the agent or the trip stamp cannot be confirmed (the map
    /// header changed, the node key, the stamp).
    CIdentity,
    /// Awake at C: a §1.2 precondition fails at C time (only possible
    /// when A ran), or `+4 != +0` already (C skips the entry anyway).
    CPre,
    /// Entries of a #12 call at or above [`MAX_IDX`].
    IntIndex,
    /// Markers restored after the call.
    Restored,
    /// Markers written but not found again after the call (must be 0).
    MarkerLost,
    /// H1a calls on pieces 2..k.
    H1aCalls,
    /// H1a calls returned at once (or would be in `verify`).
    H1aSkip,
    /// H1a: the car did not sleep in A and C in the previous sub-step.
    H1aNot,
    /// H1a: the agent (raw map lookup) or the trip stamp differ.
    H1aIdentity,
    /// H1a: `h` changed (W7).
    H1aW7,
    /// H1a: `+0x1c4 > 0` or the path is empty (W9).
    H1aW9,
    /// H1b calls on pieces 2..k.
    H1bCalls,
    /// H1b calls returned at once (or would be).
    H1bSkip,
    /// H2 calls on pieces 2..k.
    H2Calls,
    /// H2 calls returned at once (or would be).
    H2Skip,
    /// H3 calls on pieces 2..k.
    H3Calls,
    /// H3 calls returned into the slot update (or would).
    H3Skip,
    /// H3: no pre-pass grant for this car (run).
    H3Not,
    /// H3: the leader `+0x1c0` is −1, not found, or its bits 1 / 18 changed
    /// (run, W3).
    H3Leader,
    /// H3: the frame did not check (`[S+4] != [S+0x84] + 0x10`): run.
    H3Frame,
    /// Pre-pass hook calls whose vehicle is not the frame's.
    PreOther,
    /// Pre-pass hook calls of a car at or above [`MAX_IDX`].
    PreIndex,
    /// Verify: integrator compares made (would-skip cars after the real C).
    VChecked,
    /// Verify miss: `+4 != +0` or `+0xc != +8` after C (Q8).
    MissPos,
    /// Verify miss: `entry+0x10` became −1.
    MissDead,
    /// Verify miss: `+0x15c`.
    MissV,
    /// Verify miss: `+0x160`.
    MissTgt,
    /// Verify miss: `+0x164`.
    MissH,
    /// Verify miss: `+0x168`.
    MissBrake,
    /// Verify miss: `+0x174`.
    MissGap,
    /// Verify miss: `+0x188` / `+0x18c` / `+0x190`.
    MissStop,
    /// Verify miss: `+0x1a0` (neither the snapshot nor `FLT_MAX`).
    MissRes,
    /// Verify miss: `+0x1c0`.
    MissLeader,
    /// Verify miss: `+0x1c4`.
    MissDrain,
    /// Verify miss: `+0x1d0..+0x1d4`.
    MissLanes,
    /// Verify miss: legs, `+0xcc`, `+0xd0`.
    MissLegs,
    /// Verify miss: flags (bits 15 / 16 predicted clear).
    MissFlags,
    /// Verify miss: `+0x180`.
    MissT180,
    /// Verify miss: `+0x184`.
    MissT184,
    /// Verify miss: `rec + 0x58`.
    MissT58,
    /// Verify: pre-pass states saved at H1a (would-skip cars).
    PSaved,
    /// Verify: pre-pass compares made at H4.
    PChecked,
    /// Verify: pre-pass saves cancelled at H3 (the lane pass would run).
    PCancel,
    /// Verify pre-pass miss: `+0x164`.
    PMissH,
    /// Verify pre-pass miss: `+0x188` / `+0x18c` / `+0x190`.
    PMissStop,
    /// Verify pre-pass miss: `+0x1c4`.
    PMissDrain,
    /// Verify pre-pass miss: flag bits 3, 14, 21, 24.
    PMissBits,
    /// Verify pre-pass miss: `+0x1d0..+0x1d3`, `+0x1d4` (`0x40` predicted
    /// clear).
    PMissLane,
    /// Verify pre-pass miss: `entry + 0x10`.
    PMissDead,
    /// Verify: the xor of the flags miss, bit 0 (bits 1..31 follow).
    FlagBit0,
}

/// Number of cells: [`Cell::FlagBit0`] and the 31 flag bits after it.
pub const CELLS: usize = Cell::FlagBit0 as usize + 32;

/// Per-frame cells.
#[derive(Debug)]
#[repr(transparent)]
pub struct Cells {
    c: [AtomicU32; CELLS],
}

impl Default for Cells {
    fn default() -> Self {
        Self::new()
    }
}

impl Cells {
    /// Zeroed.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            c: [const { AtomicU32::new(0) }; CELLS],
        }
    }

    /// Adds `v` to `cell`.
    #[inline(always)]
    pub fn add(&self, cell: Cell, v: u32) {
        self.add_at(cell as usize, v);
    }

    /// Adds `v` to the cell at index `i`.
    #[inline(always)]
    pub fn add_at(&self, i: usize, v: u32) {
        if let Some(c) = self.c.get(i) {
            c.store(c.load(Ordering::Relaxed).wrapping_add(v), Ordering::Relaxed);
        }
    }

    /// Counts every set bit of `x` in the flag-bit cells.
    pub fn flag_bits(&self, x: u32) {
        let mut x = x;
        while x != 0 {
            let b = x.trailing_zeros() as usize;
            self.add_at(Cell::FlagBit0 as usize + b, 1);
            x &= x - 1;
        }
    }

    /// Takes (reads and zeroes) every cell.
    #[must_use]
    pub fn take(&self) -> [u32; CELLS] {
        let mut out = [0u32; CELLS];
        for (d, c) in out.iter_mut().zip(&self.c) {
            *d = c.swap(0, Ordering::Relaxed);
        }
        out
    }
}

/// 64-bit totals.
#[derive(Debug)]
pub struct Stats {
    frames: AtomicU64,
    pieces: AtomicU64,
    cells: [AtomicU64; CELLS],
}

impl Default for Stats {
    fn default() -> Self {
        Self::new()
    }
}

/// Plain copy of [`Stats`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Snapshot {
    /// Sleep frames.
    pub frames: u64,
    /// Their pieces.
    pub pieces: u64,
    /// The cells ([`Cell`] order).
    pub cells: [u64; CELLS],
}

impl Default for Snapshot {
    fn default() -> Self {
        Self {
            frames: 0,
            pieces: 0,
            cells: [0; CELLS],
        }
    }
}

impl Snapshot {
    /// Counters since `base` (saturating).
    #[must_use]
    pub fn since(&self, base: &Self) -> Self {
        let mut cells = [0u64; CELLS];
        for ((d, a), b) in cells.iter_mut().zip(&self.cells).zip(&base.cells) {
            *d = a.saturating_sub(*b);
        }
        Self {
            frames: self.frames.saturating_sub(base.frames),
            pieces: self.pieces.saturating_sub(base.pieces),
            cells,
        }
    }

    /// One cell.
    #[must_use]
    pub fn get(&self, c: Cell) -> u64 {
        self.at(c as usize)
    }

    /// The cell at index `i`.
    #[must_use]
    pub fn at(&self, i: usize) -> u64 {
        self.cells.get(i).copied().unwrap_or(0)
    }

    /// The sum of every integrator and pre-pass verify miss (must be 0).
    #[must_use]
    pub fn misses(&self) -> u64 {
        (Cell::MissPos as usize..=Cell::MissT58 as usize)
            .chain(Cell::PMissH as usize..=Cell::PMissDead as usize)
            .map(|i| self.at(i))
            .fold(0u64, u64::saturating_add)
    }
}

impl Stats {
    /// Zeroed.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            frames: AtomicU64::new(0),
            pieces: AtomicU64::new(0),
            cells: [const { AtomicU64::new(0) }; CELLS],
        }
    }

    /// Folds one slot-37 call: `pieces` > 0 for a sleep frame, and the
    /// cells it took. Never inlined; zero cells add nothing.
    #[inline(never)]
    pub fn record_frame(&self, pieces: u32, cells: &[u32; CELLS]) {
        if pieces > 0 {
            add64(&self.frames, 1);
            add64(&self.pieces, u64::from(pieces));
        }
        for (d, v) in self.cells.iter().zip(cells) {
            if *v != 0 {
                add64(d, u64::from(*v));
            }
        }
    }

    /// Current values.
    #[must_use]
    pub fn snapshot(&self) -> Snapshot {
        let l = |c: &AtomicU64| c.load(Ordering::Relaxed);
        let mut cells = [0u64; CELLS];
        for (d, c) in cells.iter_mut().zip(&self.cells) {
            *d = l(c);
        }
        Snapshot {
            frames: l(&self.frames),
            pieces: l(&self.pieces),
            cells,
        }
    }

    /// Zeroes every counter.
    pub fn reset(&self) {
        for c in [&self.frames, &self.pieces].into_iter().chain(&self.cells) {
            c.store(0, Ordering::Relaxed);
        }
    }
}

// ---------------------------------------------------------------------------
// Memory and the two game calls the rule needs (live: raw pointers and the
// game's functions; host tests: fakes).

/// The memory the hooks read and write. Every address is one the game
/// itself reads (or writes) at that point (SPEC_SKIP §2.3, §3, §5.3).
pub trait SleepMem {
    /// The word at `a`.
    ///
    /// # Safety
    /// `[a, a + 4)` is readable memory of the game.
    unsafe fn rd(&self, a: u32) -> u32;
    /// The byte at `a`.
    ///
    /// # Safety
    /// As [`Self::rd`].
    unsafe fn rd8(&self, a: u32) -> u8;
    /// Writes the word at `a`.
    ///
    /// # Safety
    /// `[a, a + 4)` is writable memory the game writes at this point.
    unsafe fn wr(&self, a: u32, v: u32);
    /// Writes the byte at `a`.
    ///
    /// # Safety
    /// As [`Self::wr`].
    unsafe fn wr8(&self, a: u32, v: u8);
}

/// The two calls the A skip replays (§2.4).
pub trait Replays {
    /// Signal demand `0x720f60(A)` (`thiscall`, `ecx = veh`, `ret 4`).
    ///
    /// # Safety
    /// `veh` and `a` are the live vehicle and agent.
    unsafe fn signal(&self, veh: u32, a: u32);
    /// The reservation test `0x7250f0(A, rec, entry, link, dir)`
    /// (`thiscall`, `ecx = veh`, `ret 0x14`); `true` if it returned 1 (`al`).
    ///
    /// # Safety
    /// As [`Self::signal`]; the arguments are the ones A passes.
    unsafe fn reserve(&self, veh: u32, a: u32, rec: u32, entry: u32, link: u32, dir: u32) -> bool;
}

/// A replay set that is never called (verify, `c`).
#[derive(Clone, Copy, Debug)]
pub struct NoReplays;

impl Replays for NoReplays {
    unsafe fn signal(&self, _veh: u32, _a: u32) {}
    unsafe fn reserve(
        &self,
        _veh: u32,
        _a: u32,
        _rec: u32,
        _entry: u32,
        _link: u32,
        _dir: u32,
    ) -> bool {
        false
    }
}

/// The agent of `key` in the vehicle's agent map, by a raw walk of the
/// bucket chain exactly as `0x7232d0` does it (`bucket = key % count`,
/// node `+0` key, next `+0x1dc`, chain end 0); `None` on a miss, an empty
/// or implausible map, or a chain longer than [`CHAIN_MAX`].
///
/// # Safety
/// The map of `veh` is the live agent map (the game walks it in the same
/// call).
#[inline]
pub unsafe fn lookup<M: SleepMem + ?Sized>(mem: &M, veh: u32, key: u32) -> Option<u32> {
    // SAFETY: the caller's contract.
    unsafe {
        let buckets = mem.rd(veh.wrapping_add(V_BUCKETS));
        let count = mem.rd(veh.wrapping_add(V_COUNT));
        let b = key.checked_rem(count)?;
        if buckets < 0x1_0000 {
            return None;
        }
        let mut node = mem.rd(buckets.wrapping_add(b.wrapping_mul(4)));
        let mut n = 0u32;
        while node != 0 && node != u32::MAX && n < CHAIN_MAX {
            if mem.rd(node) == key {
                return Some(node.wrapping_add(NODE_AGENT));
            }
            node = mem.rd(node.wrapping_add(NODE_NEXT));
            n += 1;
        }
        None
    }
}

/// The trip record array `[[veh + 0xc] + 0x14]`.
///
/// # Safety
/// `veh` is the live vehicle.
#[inline(always)]
pub unsafe fn rec_base<M: SleepMem + ?Sized>(mem: &M, veh: u32) -> u32 {
    // SAFETY: the caller's contract.
    unsafe {
        let obj = mem.rd(veh.wrapping_add(V_RECOBJ));
        mem.rd(obj.wrapping_add(RECOBJ_ARRAY))
    }
}

/// The trip record of `t`.
#[inline(always)]
#[must_use]
pub const fn rec_of(base: u32, t: u32) -> u32 {
    base.wrapping_add(t.wrapping_mul(REC_STRIDE))
}

// ---------------------------------------------------------------------------
// The rule.

/// §5.1(b) on the agent's words: standing (`v`, target, brake `+0.0`).
#[inline(always)]
#[must_use]
pub const fn standing(v: u32, tgt: u32, brake: u32) -> bool {
    v | tgt | brake == 0
}

/// §5.1(b): bits 0 and 2 set, no [`MUST_AWAKE`] bit.
#[inline(always)]
#[must_use]
pub const fn flags_may_sleep(flags: u32) -> bool {
    flags & MUST_SET == MUST_SET && flags & MUST_AWAKE == 0
}

/// §5.1(c): the path not empty and `+0x1c4 <= 0` (a NaN keeps it awake).
#[inline(always)]
#[must_use]
pub fn path_may_sleep(path_begin: u32, path_end: u32, drain: u32) -> bool {
    path_begin != path_end && f32::from_bits(drain) <= 0.0
}

/// The lane-try eligibility of §2.4 step 6: `(left, right)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tries {
    /// The left try is eligible.
    pub left: bool,
    /// The right try is eligible.
    pub right: bool,
}

/// §2.4 step 6 on the car's `+0x1d4` byte `try_byte`, lane `lane`, the
/// direction's `lanes`, the leader's flag bit 1, and the two speed limits
/// `own54` / `lead54` (`f32` bits, compared as the game does: a NaN is
/// never greater).
#[must_use]
pub fn tries(
    try_byte: u8,
    lane: u8,
    lanes: u32,
    leader_bit1: bool,
    own54: u32,
    lead54: u32,
) -> Tries {
    let gate = try_byte & TRY_GATE != 0 || leader_bit1;
    let own = f32::from_bits(own54);
    let lead = f32::from_bits(lead54);
    Tries {
        left: (gate || own > lead) && lane > 0 && try_byte & TRY_LEFT == 0,
        right: (gate || lead > own) && u32::from(lane) + 1 < lanes,
    }
}

/// §5.1(f): no try eligible, or every eligible try refuses on own flags
/// (`flags & 0x14237ea` or bit 14).
#[must_use]
pub const fn tries_may_sleep(t: Tries, flags: u32) -> bool {
    !(t.left || t.right) || flags & (REFUSE | BIT14) != 0
}

/// The reason a snapshot differs, from the first differing word.
#[must_use]
pub const fn diff_reason(i: usize) -> Cell {
    match i {
        N_SLOT..=33 => Cell::W2,
        N_LEADER => Cell::W3,
        N_FLAGS => Cell::W4,
        N_STEP => Cell::W7,
        N_LANES | N_LEGS..=29 => Cell::W10,
        _ => Cell::WChanged,
    }
}

/// The index of the first differing word of `a` and `b`, if any.
#[must_use]
pub fn first_diff(a: &[u32; SNAP], rec: &Rec) -> Option<usize> {
    a.iter()
        .enumerate()
        .find(|(i, w)| **w != rec.get(R_SNAP + *i))
        .map(|(i, _)| i)
}

/// What H4 found for one car (the pure part of the rule).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum H4Verdict {
    /// Asleep: A may be skipped (with the replays).
    Asleep,
    /// Awake, with the reason counted.
    Awake(Cell),
}

/// The H4 inputs of one car, read raw from the stub's frame and the agent.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FollowIn {
    /// The vehicle.
    pub veh: u32,
    /// The agent the real lookup returned.
    pub a: u32,
    /// The entry.
    pub entry: u32,
    /// The car's trip record (A's frame).
    pub rec: u32,
    /// `link`, `dir`, `laneCount` of the call.
    pub link: u32,
    /// See [`Self::link`].
    pub dir: u32,
    /// See [`Self::link`].
    pub lanes: u32,
    /// The car's `transIdx`.
    pub t: u32,
    /// `S` (the stub's `esp` at entry).
    pub s: u32,
}

/// Reads the H4 frame of the stub at `s` for agent `a` of vehicle `veh`
/// (`None` if the frame does not check: the lookup's argument is not
/// `entry + 0x10`, or the frame's trip record is not `base + t·0x5c`).
///
/// # Safety
/// `s` is the stub's `esp` at entry inside `0x735300` at `0x7353f6`, with
/// the frame of SPEC_SKIP §2.3; `veh` the live vehicle.
pub unsafe fn follow_in<M: SleepMem + ?Sized>(
    mem: &M,
    veh: u32,
    a: u32,
    s: u32,
) -> Option<FollowIn> {
    // SAFETY: the caller's contract (A's own frame and the vehicle).
    unsafe {
        let arg = mem.rd(s.wrapping_add(4));
        let entry = mem.rd(s.wrapping_add(S_ENTRY));
        if arg != entry.wrapping_add(E_TIDX) {
            return None;
        }
        let t = mem.rd(arg);
        let rec = mem.rd(s.wrapping_add(S_REC));
        if rec != rec_of(rec_base(mem, veh), t) {
            return None;
        }
        Some(FollowIn {
            veh,
            a,
            entry,
            rec,
            link: mem.rd(s.wrapping_add(S_LINK)),
            dir: mem.rd(s.wrapping_add(S_DIR)),
            lanes: mem.rd(s.wrapping_add(S_LANES)),
            t,
            s,
        })
    }
}

/// The snapshot of §5.1(d) and the facts the rule needs besides it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Taken {
    /// The snapshot words.
    pub snap: [u32; SNAP],
    /// The raw flags.
    pub flags: u32,
    /// The raw `+0x1d4` byte.
    pub try_byte: u8,
    /// The lane slot is usable: lane below `min(laneCount, 4)`, a car in
    /// it (`transIdx != -1`, agent not null) that `+0x1c0` names.
    pub slot_ok: bool,
    /// The lane-try eligibility (meaningful with `slot_ok`).
    pub tries: Tries,
}

/// Takes the snapshot of one car at H4.
///
/// # Safety
/// `x` came from [`follow_in`] in this call; `x.a` is the agent the real
/// lookup returned.
pub unsafe fn take<M: SleepMem + ?Sized>(mem: &M, x: &FollowIn) -> Taken {
    // SAFETY: the caller's contract: the agent, the entry, A's frame and
    // the trip records are what A reads for this car.
    unsafe {
        let a = x.a;
        let mut s = [0u32; SNAP];
        s[N_POS] = mem.rd(x.entry.wrapping_add(E_POS));
        s[N_TIDX] = mem.rd(x.entry.wrapping_add(E_TIDX));
        let flags = mem.rd(a.wrapping_add(A_FLAGS));
        s[N_FLAGS] = flags & !BITS_15_16;
        for (d, off) in s[N_FIELDS..N_LANES].iter_mut().zip(FIELD_OFFS) {
            *d = mem.rd(a.wrapping_add(off));
        }
        s[N_LANES] = mem.rd(a.wrapping_add(A_LANES));
        let try_byte = mem.rd8(a.wrapping_add(A_TRY));
        s[N_TRY] = u32::from(try_byte & !TRY_LEFT);
        for (i, d) in s[N_LEGS..N_PATH].iter_mut().enumerate() {
            *d = mem.rd(a.wrapping_add(A_LEGS + 4 * i as u32));
        }
        s[N_PATH] = mem.rd(a.wrapping_add(A_PATH_BEGIN));
        s[N_PATH + 1] = mem.rd(a.wrapping_add(A_PATH_END));
        s[N_STEP] = mem.rd(x.veh.wrapping_add(V_H));
        let lane = mem.rd8(a.wrapping_add(A_LANE));
        let mut slot_ok = false;
        let mut t = Tries {
            left: false,
            right: false,
        };
        if u32::from(lane) < x.lanes.min(SLOTS) {
            let sl = x.s.wrapping_add(S_SLOT + SLOT_BYTES * u32::from(lane));
            let la = mem.rd(sl);
            let lt = mem.rd(sl.wrapping_add(4));
            s[N_SLOT] = la;
            s[N_SLOT + 1] = lt;
            s[N_SLOT + 2] = mem.rd(sl.wrapping_add(8));
            if la != 0 && lt != u32::MAX && lt == s[N_FIELDS + 9] {
                let lf = mem.rd(la.wrapping_add(A_FLAGS));
                s[N_LEADER] = lf & LEADER_BITS;
                slot_ok = true;
                let base = x.rec.wrapping_sub(x.t.wrapping_mul(REC_STRIDE));
                let own54 = mem.rd(x.rec.wrapping_add(REC_VMAX));
                let lead54 = mem.rd(rec_of(base, lt).wrapping_add(REC_VMAX));
                t = tries(try_byte, lane, x.lanes, lf & 2 != 0, own54, lead54);
            }
        } else {
            s[N_SLOT + 1] = u32::MAX;
        }
        Taken {
            snap: s,
            flags,
            try_byte,
            slot_ok,
            tries: t,
        }
    }
}

/// The pure verdict of §5.1 for a car on piece `now.piece` with the
/// snapshot `tk` and its record `rec` (before the record is written),
/// the agent `a` and the trip stamp `stamp`.
#[must_use]
pub fn verdict(now: Now, tk: &Taken, rec: &Rec, a: u32, stamp: u32) -> H4Verdict {
    let s = &tk.snap;
    if now.piece < 2 {
        return H4Verdict::Awake(Cell::H4First);
    }
    if !standing(s[N_FIELDS], s[N_FIELDS + 1], s[N_FIELDS + 3]) {
        return H4Verdict::Awake(Cell::WMoving);
    }
    if !flags_may_sleep(tk.flags) {
        return H4Verdict::Awake(Cell::W4);
    }
    if !path_may_sleep(s[N_PATH], s[N_PATH + 1], s[N_FIELDS + 10]) {
        return H4Verdict::Awake(Cell::W9);
    }
    if !tk.slot_ok {
        return H4Verdict::Awake(Cell::W2);
    }
    if !tries_may_sleep(tk.tries, tk.flags) {
        return H4Verdict::Awake(Cell::W8);
    }
    if rec.get(R_H4) != now.serial.wrapping_sub(1) {
        return H4Verdict::Awake(Cell::WNoSnap);
    }
    if rec.get(R_AGENT) != a || rec.get(R_STAMP) != stamp {
        return H4Verdict::Awake(Cell::W10);
    }
    // One compare on the asleep path; on a difference, the first changed
    // word in the order of the causes (a changed `h` changes the horizon,
    // a moved leader the gap, a leader's bit 1 / 18 own bit 14): W7, W2,
    // W3, W10, W4, then the rest.
    let Some(first) = first_diff(s, rec) else {
        return H4Verdict::Asleep;
    };
    let differs = |r: core::ops::Range<usize>| {
        r.into_iter()
            .any(|i| s.get(i).copied() != Some(rec.get(R_SNAP + i)))
    };
    for (r, c) in [
        (N_STEP..N_STEP + 1, Cell::W7),
        (N_SLOT..N_LEADER, Cell::W2),
        (N_LEADER..SNAP, Cell::W3),
        (N_LEGS..N_STEP, Cell::W10),
        (N_LANES..N_LANES + 1, Cell::W10),
        (N_FLAGS..N_FLAGS + 1, Cell::W4),
    ] {
        if differs(r) {
            return H4Verdict::Awake(c);
        }
    }
    H4Verdict::Awake(diff_reason(first))
}

/// Stores the H4 snapshot and identity of one car.
fn store(rec: &Rec, now: Now, tk: &Taken, a: u32, stamp: u32, map: (u32, u32)) {
    for (i, w) in tk.snap.iter().enumerate() {
        rec.set(R_SNAP + i, *w);
    }
    rec.set(R_H4, now.serial);
    rec.set(R_AGENT, a);
    rec.set(R_STAMP, stamp);
    rec.set(R_BUCKETS, map.0);
    rec.set(R_COUNT, map.1);
    rec.set(R_FLAGS, tk.flags);
    rec.set(R_TRY, try_word(tk));
}

/// The verify word of `+0x1d4`: the raw byte, `| 0x100` if the left try is
/// eligible.
fn try_word(tk: &Taken) -> u32 {
    u32::from(tk.try_byte) | if tk.tries.left { TRY_LEFT_ELIGIBLE } else { 0 }
}

/// What the H4 stub does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum H4Act {
    /// Return `A` to `0x7353fb`: the body runs.
    Run,
    /// The body was replaced by the replays: resume at `0x735ce1`.
    Skip,
}

/// H4 (§2.3, §5.1): the decision for one car after the real lookup
/// returned `a`, with the stub's `esp` at entry `s` and the map `map`
/// (`veh + 0x1d0`). Writes the record, counts, does the pre-pass verify
/// compare (verify) and, in `c,a` mode for an asleep car, the replays.
///
/// # Safety
/// As [`follow_in`]; `rp` calls the game's functions with A's arguments.
#[allow(clippy::too_many_arguments)]
pub unsafe fn follow<M: SleepMem + ?Sized, P: Replays + ?Sized>(
    mem: &M,
    rp: &P,
    recs: &Records,
    cells: &Cells,
    now: Now,
    this: u32,
    map: u32,
    a: u32,
    s: u32,
) -> H4Act {
    if now.piece == 0 {
        return H4Act::Run;
    }
    let veh = map.wrapping_sub(V_MAP);
    if veh != this {
        cells.add(Cell::H4Other, 1);
        return H4Act::Run;
    }
    // SAFETY: the caller's contract.
    let Some(x) = (unsafe { follow_in(mem, veh, a, s) }) else {
        cells.add(Cell::H4Frame, 1);
        return H4Act::Run;
    };
    let Some(rec) = recs.get(x.t) else {
        cells.add(Cell::H4Index, 1);
        return H4Act::Run;
    };
    if now.mode & SLEEP_VERIFY != 0 && rec.get(R_PREV) == now.serial {
        // SAFETY: as above (the agent and the entry of this call).
        unsafe { prepass_compare(mem, cells, rec, a, x.entry) };
        rec.set(R_PREV, 0);
    }
    let count = |c: Cell| {
        if now.piece < 2 {
            cells.add(Cell::H4First, 1);
        } else {
            cells.add(Cell::H4Later, 1);
            cells.add(c, 1);
        }
    };
    // The cheap tests first: a car that is not standing, has a flag that
    // keeps it awake, or has no path / a drain cannot sleep in this
    // sub-step or the next (its snapshot would differ), so its record is
    // only invalidated (no snapshot taken: the common case costs a few
    // loads).
    // SAFETY: as above.
    let quick = unsafe {
        let r = |o: u32| mem.rd(a.wrapping_add(o));
        if !standing(r(A_V), r(A_TGT), r(A_BRAKE)) {
            Some(Cell::WMoving)
        } else if !flags_may_sleep(r(A_FLAGS)) {
            Some(Cell::W4)
        } else if !path_may_sleep(r(A_PATH_BEGIN), r(A_PATH_END), r(A_DRAIN)) {
            Some(Cell::W9)
        } else {
            None
        }
    };
    if let Some(c) = quick {
        rec.set(R_H4, 0);
        count(c);
        return H4Act::Run;
    }
    // SAFETY: as above.
    let (tk, stamp, hdr) = unsafe {
        (
            take(mem, &x),
            mem.rd(x.rec.wrapping_add(REC_STAMP)),
            (
                mem.rd(veh.wrapping_add(V_BUCKETS)),
                mem.rd(veh.wrapping_add(V_COUNT)),
            ),
        )
    };
    match verdict(now, &tk, rec, a, stamp) {
        H4Verdict::Awake(c) => {
            if matches!(c, Cell::W2 | Cell::W8) {
                // A slot or lane-try state that cannot sleep: as above.
                rec.set(R_H4, 0);
            } else {
                store(rec, now, &tk, a, stamp, hdr);
            }
            count(c);
            H4Act::Run
        }
        H4Verdict::Asleep => {
            // The snapshot, the agent and the stamp are equal; the map
            // header (H5 checks it) and the verify predictions are this
            // sub-step's.
            rec.set(R_H4, now.serial);
            rec.set(R_BUCKETS, hdr.0);
            rec.set(R_COUNT, hdr.1);
            rec.set(R_FLAGS, tk.flags);
            rec.set(R_TRY, try_word(&tk));
            count(Cell::H4Asleep);
            rec.set(R_SLEPT_A, now.serial);
            if now.mode & SLEEP_A == 0 {
                return H4Act::Run;
            }
            // SAFETY: as above; the replays of §2.4 in the game's order.
            unsafe { replay(mem, rp, cells, &x, &tk) };
            H4Act::Skip
        }
    }
}

/// The replays of §2.4 for an asleep car whose body is skipped: signal
/// demand, the reservation test, the left-try mark, bits 15 / 16 clear.
///
/// # Safety
/// As [`follow`].
unsafe fn replay<M: SleepMem + ?Sized, P: Replays + ?Sized>(
    mem: &M,
    rp: &P,
    cells: &Cells,
    x: &FollowIn,
    tk: &Taken,
) {
    let a = x.a;
    // SAFETY: the caller's contract.
    unsafe {
        let t184 = f32::from_bits(mem.rd(a.wrapping_add(A_T184)));
        if tk.try_byte & TRY_GATE != 0 && SIGNAL_T184 > t184 {
            rp.signal(x.veh, a);
            cells.add(Cell::RSignal, 1);
        }
        // The path is not empty (rule (c)).
        cells.add(Cell::RReserve, 1);
        if rp.reserve(x.veh, a, x.rec, x.entry, x.link, x.dir) {
            mem.wr(a.wrapping_add(A_RES), FLT_MAX_BITS);
            cells.add(Cell::RReserveTrue, 1);
        }
        if tk.tries.left {
            let b = mem.rd8(a.wrapping_add(A_TRY));
            mem.wr8(a.wrapping_add(A_TRY), b | TRY_LEFT);
            cells.add(Cell::RLeft, 1);
        }
        let f = mem.rd(a.wrapping_add(A_FLAGS));
        if f & BITS_15_16 != 0 {
            mem.wr(a.wrapping_add(A_FLAGS), f & !BITS_15_16);
        }
    }
}

/// The timer make-up of §5.3 in the game's order (`0x71db30`, single
/// precision): `Some((rec58', t180', t184'))` bits, or `None` if C must
/// run: the trip timeout `fl(rec58 + h) > limit` (W6) or the stuck test
/// `!(0 < t180)` (W5, before the subtraction; a NaN wakes, as the game's
/// `comiss` / `jb` runs the stuck branch only on an ordered `0 >= t180`:
/// a late wake is safe).
#[allow(clippy::neg_cmp_op_on_partial_ord)]
pub fn make_up(
    h: u32,
    limit: u32,
    rec58: u32,
    t180: u32,
    t184: u32,
) -> Result<(u32, u32, u32), Cell> {
    let h = f32::from_bits(h);
    let t = f32::from_bits(rec58) + h;
    if t > f32::from_bits(limit) {
        return Err(Cell::W6);
    }
    let s = f32::from_bits(t180);
    if !(0.0 < s) {
        return Err(Cell::W5);
    }
    Ok((
        t.to_bits(),
        (s - h).to_bits(),
        (h + f32::from_bits(t184)).to_bits(),
    ))
}

/// The vector `{begin, end}` at `vec`, if it checks (`end >= begin`, a
/// multiple of 20, at most [`MAX_ENTRIES`], `begin >= 64 KiB` when not
/// empty).
///
/// # Safety
/// `vec` is the `vec` argument of the #12 call (the direction's vector,
/// which C iterates).
#[inline]
pub unsafe fn vector<M: SleepMem + ?Sized>(mem: &M, vec: u32) -> Option<(u32, u32)> {
    // SAFETY: the caller's contract.
    let (b, e) = unsafe { (mem.rd(vec), mem.rd(vec.wrapping_add(4))) };
    let len = e.checked_sub(b)?;
    if len % ENTRY_BYTES != 0 || len / ENTRY_BYTES > MAX_ENTRIES || (len != 0 && b < 0x1_0000) {
        return None;
    }
    Some((b, e))
}

/// What the integrator pre-call did: the markers written (`c` and above)
/// and the compares pending (verify).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IntPre {
    /// Markers written.
    pub marked: u32,
    /// Verify compares pending.
    pub pending: u32,
}

impl IntPre {
    /// The word the stub passes to the post-call (`0` = no post-call).
    #[must_use]
    pub const fn word(self) -> u32 {
        self.marked | (self.pending << 16)
    }

    /// The inverse of [`Self::word`].
    #[must_use]
    pub const fn of(w: u32) -> Self {
        Self {
            marked: w & 0xFFFF,
            pending: w >> 16,
        }
    }
}

/// H5 before the #12 call `0x7339e0(linkRec, link, dir, vec)` of vehicle
/// `veh`: for every entry asleep at H4 in this sub-step, the §5.1 C-skip
/// test, then (C mode) the make-up and the marker, or (verify) the
/// prediction. Returns what was done (the post-call needs it).
///
/// # Safety
/// `vec` is the call's vector argument and `veh` its `ecx`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn integrate_pre<M: SleepMem + ?Sized>(
    mem: &M,
    recs: &Records,
    cells: &Cells,
    now: Now,
    this: u32,
    veh: u32,
    vec: u32,
) -> IntPre {
    let mut out = IntPre::default();
    if now.piece < 2 {
        return out;
    }
    cells.add(Cell::IntCalls, 1);
    if veh != this {
        cells.add(Cell::IntOther, 1);
        return out;
    }
    // SAFETY: the caller's contract.
    let Some((b, e)) = (unsafe { vector(mem, vec) }) else {
        cells.add(Cell::IntShape, 1);
        return out;
    };
    // SAFETY: as above: the vehicle C uses.
    let (base, h, hdr) = unsafe {
        (
            rec_base(mem, veh),
            mem.rd(veh.wrapping_add(V_H)),
            (
                mem.rd(veh.wrapping_add(V_BUCKETS)),
                mem.rd(veh.wrapping_add(V_COUNT)),
            ),
        )
    };
    let verify = now.mode & SLEEP_VERIFY != 0;
    let mut p = b;
    while p != e {
        // SAFETY: inside the vector C iterates.
        let t = unsafe { mem.rd(p.wrapping_add(E_TIDX)) };
        if let Some(rec) = recs.get(t) {
            cells.add(Cell::IntEntries, 1);
            if rec.get(R_SLEPT_A) == now.serial {
                cells.add(Cell::IntAsleep, 1);
                // SAFETY: as above; the agent is checked against the map
                // header saved at H4 and its node key before it is read.
                match unsafe { c_test(mem, rec, base, t, h, hdr, p) } {
                    Ok(m) => {
                        cells.add(Cell::CSkip, 1);
                        rec.set(R_SLEPT_C, now.serial);
                        if verify {
                            rec.set(R_PRED, m.0);
                            rec.set(R_PRED + 1, m.1);
                            rec.set(R_PRED + 2, m.2);
                            rec.set(R_VCHECK, now.serial);
                            out.pending += 1;
                        } else {
                            let a = rec.get(R_AGENT);
                            let r = rec_of(base, t);
                            // SAFETY: the fields 0x71db30 writes for this
                            // car, in its order; the marker C tests.
                            unsafe {
                                mem.wr(r.wrapping_add(REC_T58), m.0);
                                mem.wr(a.wrapping_add(A_T180), m.1);
                                mem.wr(a.wrapping_add(A_T184), m.2);
                                mem.wr(p.wrapping_add(E_NEXT), MARKER);
                            }
                            out.marked += 1;
                        }
                    }
                    Err(c) => cells.add(c, 1),
                }
            }
        } else if t != u32::MAX {
            cells.add(Cell::IntIndex, 1);
        }
        p = p.wrapping_add(ENTRY_BYTES);
    }
    out
}

/// The C-skip test of one asleep entry `p` of car `t` (§5.1, §1.2): the
/// identity, the §1.2 preconditions at C time, then [`make_up`].
///
/// # Safety
/// As [`integrate_pre`]; `p` inside the vector.
unsafe fn c_test<M: SleepMem + ?Sized>(
    mem: &M,
    rec: &Rec,
    base: u32,
    t: u32,
    h: u32,
    hdr: (u32, u32),
    p: u32,
) -> Result<(u32, u32, u32), Cell> {
    if hdr != (rec.get(R_BUCKETS), rec.get(R_COUNT)) {
        return Err(Cell::CIdentity);
    }
    let a = rec.get(R_AGENT);
    let r = rec_of(base, t);
    // SAFETY: the map did not change since H4 returned `a` for `t`, so its
    // node is live; the trip record of `t` is what C reads.
    unsafe {
        if mem.rd(a.wrapping_sub(NODE_AGENT)) != t
            || mem.rd(r.wrapping_add(REC_STAMP)) != rec.get(R_STAMP)
        {
            return Err(Cell::CIdentity);
        }
        if mem.rd(p.wrapping_add(E_NEXT)) != mem.rd(p.wrapping_add(E_POS))
            || h != rec.get(R_SNAP + N_STEP)
            || !standing(
                mem.rd(a.wrapping_add(A_V)),
                mem.rd(a.wrapping_add(A_TGT)),
                mem.rd(a.wrapping_add(A_BRAKE)),
            )
            || !flags_may_sleep(mem.rd(a.wrapping_add(A_FLAGS)))
            || mem.rd(a.wrapping_add(A_PATH_BEGIN)) == mem.rd(a.wrapping_add(A_PATH_END))
        {
            return Err(Cell::CPre);
        }
        make_up(
            h,
            mem.rd(r.wrapping_add(REC_LIMIT)),
            mem.rd(r.wrapping_add(REC_T58)),
            mem.rd(a.wrapping_add(A_T180)),
            mem.rd(a.wrapping_add(A_T184)),
        )
    }
}

/// H5 after the #12 call: puts `+4 = +0` back on every entry with the
/// marker (a rescan of the vector as it is now), and (verify) compares the
/// would-skip cars with the prediction.
///
/// # Safety
/// As [`integrate_pre`], right after the real call.
#[allow(clippy::too_many_arguments)]
pub unsafe fn integrate_post<M: SleepMem + ?Sized>(
    mem: &M,
    recs: &Records,
    cells: &Cells,
    now: Now,
    veh: u32,
    vec: u32,
    pre: IntPre,
) {
    // SAFETY: the caller's contract.
    let Some((b, e)) = (unsafe { vector(mem, vec) }) else {
        cells.add(Cell::MarkerLost, pre.marked);
        return;
    };
    // SAFETY: as above.
    let base = unsafe { rec_base(mem, veh) };
    let mut restored = 0u32;
    let mut p = b;
    while p != e {
        // SAFETY: inside the vector C just iterated.
        unsafe {
            if pre.marked != 0 && mem.rd(p.wrapping_add(E_NEXT)) == MARKER {
                mem.wr(p.wrapping_add(E_NEXT), mem.rd(p.wrapping_add(E_POS)));
                restored += 1;
            }
            if pre.pending != 0 {
                let t = mem.rd(p.wrapping_add(E_TIDX));
                if let Some(rec) = recs.get(t)
                    && rec.get(R_VCHECK) == now.serial
                {
                    rec.set(R_VCHECK, 0);
                    c_compare(mem, cells, rec, rec_of(base, t), p);
                }
            }
        }
        p = p.wrapping_add(ENTRY_BYTES);
    }
    cells.add(Cell::Restored, restored);
    cells.add(Cell::MarkerLost, pre.marked.saturating_sub(restored));
}

/// Verify (§5.5): the state of a would-skip car after the real A and C
/// against the prediction (the H4 snapshot with the replays, the timers
/// of §5.3).
///
/// # Safety
/// The agent of the record is live (the map did not change since H5's
/// pre-call checked it; C does not erase a standing car's agent on this
/// path) and `p` is its entry.
unsafe fn c_compare<M: SleepMem + ?Sized>(mem: &M, cells: &Cells, rec: &Rec, r: u32, p: u32) {
    cells.add(Cell::VChecked, 1);
    let a = rec.get(R_AGENT);
    let sn = |i: usize| rec.get(R_SNAP + i);
    // SAFETY: the caller's contract.
    unsafe {
        let rd = |o: u32| mem.rd(a.wrapping_add(o));
        let tidx = mem.rd(p.wrapping_add(E_TIDX));
        if tidx == u32::MAX {
            cells.add(Cell::MissDead, 1);
            return;
        }
        // Q8: C writes `+0xc` for a lane-change car (bits 12 / 13, never
        // asleep): a standing car leaves `+4 == +0` and `+0xc == +8`.
        if mem.rd(p.wrapping_add(E_NEXT)) != mem.rd(p.wrapping_add(E_POS))
            || mem.rd(p.wrapping_add(12)) != mem.rd(p.wrapping_add(8))
        {
            cells.add(Cell::MissPos, 1);
        }
        let f = |i: usize| rd(FIELD_OFFS[i]) != sn(N_FIELDS + i);
        let miss = [
            (f(0), Cell::MissV),
            (f(1), Cell::MissTgt),
            (f(2), Cell::MissH),
            (f(3), Cell::MissBrake),
            (f(4), Cell::MissGap),
            (f(5) || f(6) || f(7), Cell::MissStop),
            (
                rd(A_RES) != sn(N_FIELDS + 8) && rd(A_RES) != FLT_MAX_BITS,
                Cell::MissRes,
            ),
            (f(9), Cell::MissLeader),
            (f(10), Cell::MissDrain),
            (rd(A_T180) != rec.get(R_PRED + 1), Cell::MissT180),
            (rd(A_T184) != rec.get(R_PRED + 2), Cell::MissT184),
            (
                mem.rd(r.wrapping_add(REC_T58)) != rec.get(R_PRED),
                Cell::MissT58,
            ),
        ];
        for (m, c) in miss {
            if m {
                cells.add(c, 1);
            }
        }
        let tr = rec.get(R_TRY);
        let want_try = (tr & 0xFF) as u8
            | if tr & TRY_LEFT_ELIGIBLE != 0 {
                TRY_LEFT
            } else {
                0
            };
        if rd(A_LANES) != sn(N_LANES) || mem.rd8(a.wrapping_add(A_TRY)) != want_try {
            cells.add(Cell::MissLanes, 1);
        }
        let legs = (0..LEG_WORDS).any(|i| rd(A_LEGS + 4 * i) != sn(N_LEGS + i as usize))
            || rd(A_PATH_BEGIN) != sn(N_PATH)
            || rd(A_PATH_END) != sn(N_PATH + 1);
        if legs {
            cells.add(Cell::MissLegs, 1);
        }
        let x = rd(A_FLAGS) ^ (rec.get(R_FLAGS) & !BITS_15_16);
        if x != 0 {
            cells.add(Cell::MissFlags, 1);
            cells.flag_bits(x);
        }
    }
}

// ---------------------------------------------------------------------------
// The pre-pass (§3.5).

/// The flag bits the pre-pass verify compares (3, 14, 21, 24).
pub const PRE_BITS: u32 = (1 << 3) | (1 << 14) | (1 << 21) | (1 << 24);

/// H1a (`0x735ecc` → the horizon writer `0x72e2c0(entry, link, dir)`): the
/// pre-pass grant of the car of `entry` in this sub-step. `true` = return
/// at once (`c,a,prepass`); in verify the state is saved for the compare
/// at H4 and the call always runs.
///
/// # Safety
/// `veh` is the call's `ecx` and `entry` its first argument (both what the
/// writer reads).
#[allow(clippy::too_many_arguments)]
pub unsafe fn horizon<M: SleepMem + ?Sized>(
    mem: &M,
    recs: &Records,
    cells: &Cells,
    now: Now,
    this: u32,
    veh: u32,
    entry: u32,
) -> bool {
    if now.piece < 2 {
        return false;
    }
    cells.add(Cell::H1aCalls, 1);
    if veh != this {
        cells.add(Cell::PreOther, 1);
        return false;
    }
    // SAFETY: the caller's contract.
    let t = unsafe { mem.rd(entry.wrapping_add(E_TIDX)) };
    let Some(rec) = recs.get(t) else {
        if t != u32::MAX {
            cells.add(Cell::PreIndex, 1);
        }
        return false;
    };
    let prev = now.serial.wrapping_sub(1);
    if rec.get(R_SLEPT_A) != prev || rec.get(R_SLEPT_C) != prev {
        cells.add(Cell::H1aNot, 1);
        return false;
    }
    // SAFETY: as above; the writer looks the agent up in the same map and
    // reads its trip record.
    unsafe {
        if mem.rd(veh.wrapping_add(V_H)) != rec.get(R_SNAP + N_STEP) {
            cells.add(Cell::H1aW7, 1);
            return false;
        }
        let a = rec.get(R_AGENT);
        if lookup(mem, veh, t) != Some(a)
            || mem.rd(rec_of(rec_base(mem, veh), t).wrapping_add(REC_STAMP)) != rec.get(R_STAMP)
        {
            cells.add(Cell::H1aIdentity, 1);
            return false;
        }
        if !path_may_sleep(
            mem.rd(a.wrapping_add(A_PATH_BEGIN)),
            mem.rd(a.wrapping_add(A_PATH_END)),
            mem.rd(a.wrapping_add(A_DRAIN)),
        ) {
            cells.add(Cell::H1aW9, 1);
            return false;
        }
        rec.set(R_PRE, now.serial);
        rec.set(R_ENTRY, entry);
        cells.add(Cell::H1aSkip, 1);
        if now.mode & SLEEP_VERIFY != 0 {
            prepass_save(mem, rec, a, entry);
            cells.add(Cell::PSaved, 1);
            rec.set(R_PREV, now.serial);
            return false;
        }
    }
    now.mode & SLEEP_PRE != 0
}

/// H1b (`0x735ed6`, intents) and H2 (`0x73602b`, the stop-line walk): the
/// car of `entry` was granted by H1a in this sub-step. `true` = return at
/// once (`c,a,prepass`; never in verify).
///
/// # Safety
/// As [`horizon`].
#[allow(clippy::too_many_arguments)]
pub unsafe fn granted<M: SleepMem + ?Sized>(
    mem: &M,
    recs: &Records,
    cells: &Cells,
    now: Now,
    this: u32,
    veh: u32,
    entry: u32,
    calls: Cell,
    skip: Cell,
) -> bool {
    if now.piece < 2 {
        return false;
    }
    cells.add(calls, 1);
    if veh != this {
        cells.add(Cell::PreOther, 1);
        return false;
    }
    // SAFETY: the caller's contract.
    let t = unsafe { mem.rd(entry.wrapping_add(E_TIDX)) };
    let Some(rec) = recs.get(t) else {
        if t != u32::MAX {
            cells.add(Cell::PreIndex, 1);
        }
        return false;
    };
    if rec.get(R_PRE) != now.serial || rec.get(R_ENTRY) != entry {
        return false;
    }
    cells.add(skip, 1);
    now.mode & SLEEP_PRE != 0
}

/// H3 (`0x734c4a`, the agent lookup in the lane pass `0x734b80`), after
/// the real lookup returned `a` with the stub's `esp` at entry `s` and
/// the map `map`: `true` = the car's part is replaced by `+0x1d4 &= ~0x40`
/// and the slot update (`c,a,prepass`; the stub resumes at `0x734e35`).
///
/// # Safety
/// `s` is the stub's `esp` at entry with the lane pass's frame (§3.4),
/// `map` the call's `ecx` (`veh + 0x1d0`).
#[allow(clippy::too_many_arguments)]
pub unsafe fn lane<M: SleepMem + ?Sized>(
    mem: &M,
    recs: &Records,
    cells: &Cells,
    now: Now,
    this: u32,
    map: u32,
    a: u32,
    s: u32,
) -> bool {
    if now.piece < 2 {
        return false;
    }
    cells.add(Cell::H3Calls, 1);
    let veh = map.wrapping_sub(V_MAP);
    if veh != this {
        cells.add(Cell::PreOther, 1);
        return false;
    }
    // SAFETY: the caller's contract (the lane pass's own frame).
    let (arg, entry) = unsafe { (mem.rd(s.wrapping_add(4)), mem.rd(s.wrapping_add(S3_ENTRY))) };
    if arg != entry.wrapping_add(E_TIDX) {
        cells.add(Cell::H3Frame, 1);
        return false;
    }
    // SAFETY: as above.
    let t = unsafe { mem.rd(arg) };
    let Some(rec) = recs.get(t) else {
        if t != u32::MAX {
            cells.add(Cell::PreIndex, 1);
        }
        return false;
    };
    let pending = rec.get(R_PREV) == now.serial;
    if rec.get(R_PRE) != now.serial || rec.get(R_ENTRY) != entry || rec.get(R_AGENT) != a {
        cells.add(Cell::H3Not, 1);
        if pending {
            rec.set(R_PREV, 0);
            cells.add(Cell::PCancel, 1);
        }
        return false;
    }
    // SAFETY: as above; the lane pass looks the leader up by `+0x1c0` in
    // the same map (`0x735281`).
    let lead = unsafe {
        let lt = mem.rd(a.wrapping_add(A_LEADER));
        if lt == u32::MAX {
            None
        } else {
            lookup(mem, veh, lt).map(|la| mem.rd(la.wrapping_add(A_FLAGS)) & LEADER_BITS)
        }
    };
    if lead != Some(rec.get(R_SNAP + N_LEADER)) {
        cells.add(Cell::H3Leader, 1);
        if pending {
            rec.set(R_PREV, 0);
            cells.add(Cell::PCancel, 1);
        }
        return false;
    }
    cells.add(Cell::H3Skip, 1);
    if now.mode & SLEEP_PRE == 0 {
        return false;
    }
    // SAFETY: the lane pass's first write for every car (`0x734c54`).
    unsafe {
        let b = mem.rd8(a.wrapping_add(A_TRY));
        if b & TRY_LEFT != 0 {
            mem.wr8(a.wrapping_add(A_TRY), b & !TRY_LEFT);
        }
    }
    true
}

/// Verify: the pre-pass fields of agent `a` before its pre-pass.
///
/// # Safety
/// `a` is the live agent of `entry`.
unsafe fn prepass_save<M: SleepMem + ?Sized>(mem: &M, rec: &Rec, a: u32, entry: u32) {
    // SAFETY: the caller's contract.
    unsafe {
        for (i, w) in prepass_fields(mem, a, entry).iter().enumerate() {
            rec.set(R_PV + i, *w);
        }
    }
}

/// The pre-pass verify words of agent `a` (see [`PV`]).
///
/// # Safety
/// As [`prepass_save`].
unsafe fn prepass_fields<M: SleepMem + ?Sized>(mem: &M, a: u32, entry: u32) -> [u32; PV] {
    // SAFETY: the caller's contract.
    unsafe {
        [
            mem.rd(a.wrapping_add(A_H)),
            mem.rd(a.wrapping_add(A_STOP)),
            mem.rd(a.wrapping_add(0x18c)),
            mem.rd(a.wrapping_add(0x190)),
            mem.rd(a.wrapping_add(A_DRAIN)),
            mem.rd(a.wrapping_add(A_FLAGS)),
            mem.rd(a.wrapping_add(A_LANES)),
            u32::from(mem.rd8(a.wrapping_add(A_TRY))),
            mem.rd(entry.wrapping_add(E_TIDX)),
        ]
    }
}

/// Verify: the car's pre-pass fields at H4 (after its whole pre-pass)
/// against the ones saved at H1a (`+0x1d4` with `0x40` predicted clear:
/// the lane pass clears it for every car).
///
/// # Safety
/// As [`prepass_save`].
unsafe fn prepass_compare<M: SleepMem + ?Sized>(
    mem: &M,
    cells: &Cells,
    rec: &Rec,
    a: u32,
    entry: u32,
) {
    cells.add(Cell::PChecked, 1);
    // SAFETY: the caller's contract.
    let now = unsafe { prepass_fields(mem, a, entry) };
    let was = |i: usize| rec.get(R_PV + i);
    let miss = [
        (now[0] != was(0), Cell::PMissH),
        (
            now[1] != was(1) || now[2] != was(2) || now[3] != was(3),
            Cell::PMissStop,
        ),
        (now[4] != was(4), Cell::PMissDrain),
        ((now[5] ^ was(5)) & PRE_BITS != 0, Cell::PMissBits),
        (
            now[6] != was(6) || now[7] != was(7) & !u32::from(TRY_LEFT),
            Cell::PMissLane,
        ),
        (now[8] != was(8), Cell::PMissDead),
    ];
    for (m, c) in miss {
        if m {
            cells.add(c, 1);
        }
    }
}

// ---------------------------------------------------------------------------
// Statics and the install state.

/// The records.
pub static RECS: Records = Records::new();
/// The piece state.
pub static PIECE: PieceState = PieceState::new();
/// The per-frame cells.
pub static CELLS_LIVE: Cells = Cells::new();
/// The totals.
pub static STATS: Stats = Stats::new();

/// The installed mode (`0` = not installed).
#[must_use]
pub fn mode() -> u32 {
    PIECE.mode.load(Ordering::Acquire)
}

/// `true` while the current slot-37 call is a sleep frame (one load).
#[inline(always)]
#[must_use]
pub fn frame_on() -> bool {
    PIECE.frame.load(Ordering::Relaxed) != 0
}

/// Installs `mode`: clears the records and counters, then publishes it.
pub fn bind(mode: u32) {
    PIECE.end_frame();
    RECS.clear();
    let _ = CELLS_LIVE.take();
    STATS.reset();
    PIECE.serial.store(0, Ordering::Relaxed);
    PIECE.mode.store(mode, Ordering::Release);
}

/// Drain: unbinds and clears.
pub fn unbind() {
    PIECE.mode.store(0, Ordering::Release);
    PIECE.end_frame();
    let _ = CELLS_LIVE.take();
    RECS.clear();
}

/// `true` if `plan` is a sleep frame: the cartraffic instance, a split
/// plan of at least two pieces and no extra sub-steps.
#[must_use]
pub const fn eligible(plan: &crate::car_step::CarStepPlan) -> bool {
    plan.car
        && matches!(
            plan.kind,
            crate::car_step::PlanKind::Split { pieces, extra: 0, .. } if pieces.k >= 2
        )
}

// ---------------------------------------------------------------------------
// Lines.

fn pct(a: u64, b: u64) -> f64 {
    if b == 0 {
        0.0
    } else {
        a as f64 * 100.0 / b as f64
    }
}

/// The `car_step sleep` line: H4 and H5 (no allocation).
#[derive(Clone, Copy, Debug)]
pub struct Line<'a>(pub &'a Snapshot, pub u32);

impl core::fmt::Display for Line<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let s = self.0;
        let g = |c: Cell| s.get(c);
        write!(
            f,
            "mode {}; frames {} pieces {}; car-following (H4): piece 1 {}, later {}, asleep {} ({:.1} % of later), awake: moving {}, no snapshot {}, changed {}, W2 slot {}, W3 leader {}, W4 flags {}, W7 h {}, W8 lane try {}, W9 drain or path {}, W10 legs or identity {}; other this {}, frame mismatch {}, index overflow {}; replays: signal {}, reservation {} (true {}), left try {}; integrator (H5): calls {}, entries {}, asleep at H4 {}, made up {} ({:.1} % of entries), awake: W5 stuck {}, W6 timeout {}, identity {}, C-time state {}; other this {}, vector refused {}, index overflow {}; markers restored {}, lost {}",
            ModeName(self.1),
            s.frames,
            s.pieces,
            g(Cell::H4First),
            g(Cell::H4Later),
            g(Cell::H4Asleep),
            pct(g(Cell::H4Asleep), g(Cell::H4Later)),
            g(Cell::WMoving),
            g(Cell::WNoSnap),
            g(Cell::WChanged),
            g(Cell::W2),
            g(Cell::W3),
            g(Cell::W4),
            g(Cell::W7),
            g(Cell::W8),
            g(Cell::W9),
            g(Cell::W10),
            g(Cell::H4Other),
            g(Cell::H4Frame),
            g(Cell::H4Index),
            g(Cell::RSignal),
            g(Cell::RReserve),
            g(Cell::RReserveTrue),
            g(Cell::RLeft),
            g(Cell::IntCalls),
            g(Cell::IntEntries),
            g(Cell::IntAsleep),
            g(Cell::CSkip),
            pct(g(Cell::CSkip), g(Cell::IntEntries)),
            g(Cell::W5),
            g(Cell::W6),
            g(Cell::CIdentity),
            g(Cell::CPre),
            g(Cell::IntOther),
            g(Cell::IntShape),
            g(Cell::IntIndex),
            g(Cell::Restored),
            g(Cell::MarkerLost),
        )
    }
}

/// The `car_step sleep pre-pass` line (no allocation).
#[derive(Clone, Copy, Debug)]
pub struct PrepassLine<'a>(pub &'a Snapshot, pub u32);

impl core::fmt::Display for PrepassLine<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let s = self.0;
        let g = |c: Cell| s.get(c);
        write!(
            f,
            "mode {}; {}; horizon writer (H1a): calls {}, granted {}, run: not asleep in A and C {}, identity {}, W7 h {}, W9 drain or path {}; intents (H1b): calls {}, granted {}; stop-line walk (H2): calls {}, granted {}; lane pass (H3): calls {}, granted {}, run: no grant {}, leader {}, frame mismatch {}; other this {}, index overflow {}",
            ModeName(self.1),
            if self.1 & SLEEP_PRE != 0 {
                "granted calls return at once"
            } else {
                "granted calls run (verify)"
            },
            g(Cell::H1aCalls),
            g(Cell::H1aSkip),
            g(Cell::H1aNot),
            g(Cell::H1aIdentity),
            g(Cell::H1aW7),
            g(Cell::H1aW9),
            g(Cell::H1bCalls),
            g(Cell::H1bSkip),
            g(Cell::H2Calls),
            g(Cell::H2Skip),
            g(Cell::H3Calls),
            g(Cell::H3Skip),
            g(Cell::H3Not),
            g(Cell::H3Leader),
            g(Cell::H3Frame),
            g(Cell::PreOther),
            g(Cell::PreIndex),
        )
    }
}

/// The `car_step sleep verify` line (no allocation).
#[derive(Clone, Copy, Debug)]
pub struct VerifyLine<'a>(pub &'a Snapshot);

impl core::fmt::Display for VerifyLine<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let s = self.0;
        let g = |c: Cell| s.get(c);
        write!(
            f,
            "misses {} (must be 0); would have slept: A {} of {} later car-steps, C {} of {} entries; integrator compares {}: pos {} dead {} v {} target {} horizon {} brake {} gap {} stop {} reservation {} leader {} drain {} lanes {} legs {} flags {} t180 {} t184 {} trip {}; pre-pass: saved {} compared {} cancelled {} (lost {}): horizon {} stop {} drain {} bits {} lane {} dead {}; flag xor bits",
            s.misses(),
            g(Cell::H4Asleep),
            g(Cell::H4Later),
            g(Cell::CSkip),
            g(Cell::IntEntries),
            g(Cell::VChecked),
            g(Cell::MissPos),
            g(Cell::MissDead),
            g(Cell::MissV),
            g(Cell::MissTgt),
            g(Cell::MissH),
            g(Cell::MissBrake),
            g(Cell::MissGap),
            g(Cell::MissStop),
            g(Cell::MissRes),
            g(Cell::MissLeader),
            g(Cell::MissDrain),
            g(Cell::MissLanes),
            g(Cell::MissLegs),
            g(Cell::MissFlags),
            g(Cell::MissT180),
            g(Cell::MissT184),
            g(Cell::MissT58),
            g(Cell::PSaved),
            g(Cell::PChecked),
            g(Cell::PCancel),
            g(Cell::PSaved)
                .saturating_sub(g(Cell::PChecked))
                .saturating_sub(g(Cell::PCancel)),
            g(Cell::PMissH),
            g(Cell::PMissStop),
            g(Cell::PMissDrain),
            g(Cell::PMissBits),
            g(Cell::PMissLane),
            g(Cell::PMissDead),
        )?;
        let mut any = false;
        for b in 0..32usize {
            let n = s.at(Cell::FlagBit0 as usize + b);
            if n != 0 {
                write!(f, " {b}:{n}")?;
                any = true;
            }
        }
        if !any {
            f.write_str(" none")?;
        }
        Ok(())
    }
}

/// The install line (after `car_step sleep: `).
#[derive(Clone, Copy, Debug)]
pub struct InstallLine<'a>(pub u32, pub &'a str);

impl core::fmt::Display for InstallLine<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let m = self.0;
        write!(
            f,
            "{}; on pieces 2..k of a frame of k >= 2 pieces a standing link car sleeps when its H4 snapshot (entry +0 / +0x10, flags without bits 15 / 16, +0x15c..+0x1c4, lane bytes, legs, path, h, its lane slot and the leader's bits 1 / 18) equals the one of the previous sub-step bit for bit, with v, target and brake +0.0, flag bits 0 and 2 and none of {MUST_AWAKE:#x}, a path, +0x1c4 <= 0, a slot leader that +0x1c0 names, and no lane try that bit 14 does not refuse (SPEC_SKIP 5.1); ",
            ModeName(m)
        )?;
        if m & SLEEP_VERIFY != 0 {
            f.write_str(
                "verify: the game always runs, every prediction is compared (misses must be 0); ",
            )?;
        } else {
            f.write_str("integrator: asleep cars with 0 < +0x180 and fl(rec+0x58 + h) <= rec+0 get the timers made up in f32 (0x71db30's order) and +4 = 0x7fc05a5a before the call, +4 = +0 after it; ")?;
            if m & SLEEP_A != 0 {
                f.write_str("car-following: the body of an asleep car is skipped (resume at the slot write 0x735ce1) after the replays 0x720f60, 0x7250f0, +0x1d4 |= 0x40, bits 15 / 16 clear; ")?;
            } else {
                f.write_str("car-following runs (H4 decides only); ")?;
            }
            if m & SLEEP_PRE != 0 {
                f.write_str("pre-pass: a car asleep in A and C in the previous sub-step with the same h skips the horizon writer, the intents, the stop-line walk and (leader bits 1 / 18 unchanged) its lane-pass part; ")?;
            }
        }
        write!(
            f,
            "piece 1, one piece, pass-through, kill switch, disarm: everything runs; records {MAX_IDX} cars; sites:{}",
            self.1
        )
    }
}

#[cfg(target_arch = "x86")]
pub mod live;

#[cfg(test)]
mod tests;
