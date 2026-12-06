//! §36.34 crossing headway (`SC13_CROSSING_HEADWAY=1`): the game time
//! between consecutive cars crossing the same stop parameter, the discharge
//! headway of a queue. Count / time only: it changes no game decision and
//! no value.
//!
//! **Key.** The crossing call `0x71f7f0(link, dir, pos, lane)` (§36.23)
//! starts with `mov eax, [esp+4]; imul eax, eax, 0x4c; add eax,
//! [ecx+0x21c]` [V, its first 16 bytes]: `link` indexes the per-link
//! 0x4c-byte lane-end records of `[veh+0x21c]` (§28: `A[e][lane]` at `+0`,
//! `B[e][lane]` at `+0x20`, two ends of four lanes). `lane` is the agent's
//! lane byte (`movsx eax, byte ptr [esi+0x1d2]` right before the pushes
//! [V]). `dir` is the direction (named in the notes; [I] beyond the
//! listing). So the key is `(link, dir, lane)`: one stop parameter per lane
//! of a link direction, the finest the arguments allow. Links at or above
//! [`TABLE_LINKS`], `dir > 1` or a lane outside `0..4` are counted apart
//! (`beyond the table`).
//!
//! **Cars in a box.** The integrator `0x7339e0` runs for link directions
//! (#12) and for junction-box directions (#13) with the box index in the
//! `link` argument, and box `i` is indexed in parallel to link `i`
//! (§36.15.1). A crossing of a car with flag bit 10 (`in a box`, §36.21
//! [V]) is therefore counted apart (`in a box`) and never keyed, so a box
//! exit cannot share a key with the stop line of link `i`. The flags word
//! is the one the counter's classification has just read.
//!
//! **Game time.** A running sum of the car sub-step sizes of the cartraffic
//! instance in `dt` units (1 unit = 120 game seconds), kept in units of
//! 2^-24 in two plain 32-bit words and advanced by the slot-37 stub before
//! each sub-step it runs ([`on_substep`]) or passes through ([`on_pass`]),
//! so a crossing is stamped with the end of its sub-step. A pass-through
//! with `dt` in `(2^-16, 0.1]` is exactly one engine sub-step (§36.30.4);
//! above `0.1` the engine runs its own loop: the time advances by `dt` and
//! the sequence is marked unknown. A §36.16 extra piece advances by its
//! size and is unknown too ([`on_extra`]).
//!
//! **Sequence.** Each known sub-step and each unknown event gets the next
//! number (never `0`). The headway's number of car sub-steps between the
//! two crossings is the difference, unless an unknown event lies between
//! them (or one of them was stamped in an unknown frame): `unknown`. The
//! §36.30 sequence of the leader-credit verify mode is not reused: it runs
//! only while that mode is armed.
//!
//! Everything here is portable and allocation-free; the live body that
//! calls [`record_live`] is in `crossing::live`.

use core::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use crate::car_step::add64;
use crate::leader_credit::verify::{next_seq, one_substep};

/// Environment variable: `1` installs the headway with the crossing
/// counter (`0` = off). Needs `SC13_CROSSING_COUNT=1` and the slot-37 car
/// step hook (`SC13_CAR_STEP_SPLIT`, `SC13_CAR_STEP_MAX` or
/// `SC13_CAR_STEP_EXTRA`).
pub const CROSSING_HEADWAY_ENV: &str = "SC13_CROSSING_HEADWAY";

/// Links in the table (as the §36.33 two-rate table).
pub const TABLE_LINKS: u32 = 32_768;
/// Lanes per link direction (the 0x4c-byte record holds four lanes per
/// end, §28).
pub const LANES: u32 = 4;
/// Keys in the table.
pub const TABLE_KEYS: usize = (TABLE_LINKS * 2 * LANES) as usize;

/// Agent flag bit 10: the car is in a junction box (§36.21 [V]).
pub const IN_BOX: u32 = 1 << 10;

/// Clock quanta per `dt` unit (2^24).
pub const CLOCK_PER_DT: f32 = 16_777_216.0;
/// Stamp units per `dt` unit (2^16: a stamp is the clock `>> 8`).
pub const STAMP_PER_DT: u64 = 65_536;
/// Game seconds per `dt` unit (one unit = 2 game minutes, §36.23).
pub const SECONDS_PER_DT: u64 = 120;
/// A step at or above this is not added to the clock (`dt` units).
pub const MAX_ADVANCE: f32 = 256.0;

/// Upper edges of the headway bins in half game seconds (`[lo, hi)`).
pub const BIN_EDGES_HALF_S: [u64; 9] = [2, 3, 5, 7, 10, 14, 18, 26, 60];
/// Number of headway bins.
pub const BINS: usize = 10;
/// Bin names (game seconds).
pub const BIN_NAMES: [&str; BINS] = [
    "<1", "1-1.5", "1.5-2.5", "2.5-3.5", "3.5-5", "5-7", "7-9", "9-13", "13-30", ">=30",
];
/// Number of sub-step classes.
pub const STEP_CLASSES: usize = 7;
/// Sub-step class names.
pub const STEP_NAMES: [&str; STEP_CLASSES] = ["0", "1", "2", "3", "4-6", "7+", "unknown"];
/// The bin of `>= 30` s (not a queue discharge).
pub const BIN_LONG: usize = BINS - 1;

/// The bin of a headway of `d` stamp units (exact: `d · 120 / 65536` game
/// seconds compared with each edge in integers).
#[must_use]
pub fn bin(d: u32) -> usize {
    let x = u64::from(d) * 2 * SECONDS_PER_DT;
    BIN_EDGES_HALF_S
        .iter()
        .position(|&e| x < e * STAMP_PER_DT)
        .unwrap_or(BIN_LONG)
}

/// The class of a headway spanning `n` car sub-steps (`None` = unknown).
#[must_use]
pub const fn step_class(n: Option<u32>) -> usize {
    match n {
        None => 6,
        Some(0) => 0,
        Some(1) => 1,
        Some(2) => 2,
        Some(3) => 3,
        Some(4..=6) => 4,
        Some(_) => 5,
    }
}

/// The table index of `(link, dir, lane)` (`None` = beyond the table).
/// `lane` is the stack argument (a sign-extended byte): a negative lane is
/// beyond.
#[must_use]
pub const fn key(link: u32, dir: u32, lane: u32) -> Option<usize> {
    if link >= TABLE_LINKS || dir > 1 || lane >= LANES {
        return None;
    }
    Some((((link << 1) | dir) * LANES + lane) as usize)
}

/// §36.41 item 5: upper edges of the wide bins in game seconds (`[lo,
/// hi)`) for the headways at or above 30 s: 30-45, 45-60, 60-90, 90-120,
/// `>=120`.
pub const WIDE_EDGES_S: [u64; 4] = [45, 60, 90, 120];
/// Number of wide bins.
pub const WIDE_BINS: usize = 5;
/// Their names.
pub const WIDE_NAMES: [&str; WIDE_BINS] = ["30-45", "45-60", "60-90", "90-120", ">=120"];
/// §36.41: the wide window: headways below this many stamp units (120 game
/// s = one `dt` unit) get the wide classes and the stood split.
pub const WIDE_LIMIT: u32 = STAMP_PER_DT as u32;
/// §36.41: sub-step classes of the wide window: `0` to `15` (15 coarse
/// steps of 8 s = 120 s), `16+`, `unknown`.
pub const WSTEP_CLASSES: usize = 18;
/// Their names.
pub const WSTEP_NAMES: [&str; WSTEP_CLASSES] = [
    "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12", "13", "14", "15", "16+",
    "unknown",
];

/// The wide bin of a headway of `d` stamp units at or above 30 s (exact in
/// integers, as [`bin`]).
#[must_use]
pub fn wide_bin(d: u32) -> usize {
    let x = u64::from(d) * SECONDS_PER_DT;
    WIDE_EDGES_S
        .iter()
        .position(|&e| x < e * STAMP_PER_DT)
        .unwrap_or(WIDE_BINS - 1)
}

/// The wide sub-step class of `n` car sub-steps (`None` = unknown).
#[must_use]
pub const fn wstep_class(n: Option<u32>) -> usize {
    match n {
        None => WSTEP_CLASSES - 1,
        Some(k) if k <= 15 => k as usize,
        Some(_) => WSTEP_CLASSES - 2,
    }
}

/// The frame clock (§36.34.1, added 2026-12-03): classes of the cartraffic
/// slot-37 calls (frames) between the two crossings of a headway below
/// 120 s: `0` to `15`, `16+`.
pub const FSTEP_CLASSES: usize = 17;
/// Their names.
pub const FSTEP_NAMES: [&str; FSTEP_CLASSES] = [
    "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12", "13", "14", "15", "16+",
];

/// The frame class of `n` frames between two crossings.
#[must_use]
pub const fn fstep_class(n: u32) -> usize {
    if n <= 15 {
        n as usize
    } else {
        FSTEP_CLASSES - 1
    }
}

/// Game seconds of `d` stamp units.
#[must_use]
pub fn seconds(d: u64) -> f64 {
    d as f64 * SECONDS_PER_DT as f64 / STAMP_PER_DT as f64
}

// ---------------------------------------------------------------------------
// The clock.

/// The game clock of the cartraffic car sub-steps (plain words, main
/// thread).
#[derive(Debug)]
pub struct HeadwayClock {
    lo: AtomicU32,
    hi: AtomicU32,
    seq: AtomicU32,
    /// The sequence number of the latest unknown event (`0` = none since
    /// the reset).
    unknown: AtomicU32,
    /// The frame clock: the time stamp at the start of the current
    /// cartraffic slot-37 call (the clock when the previous call ended).
    frame_t: AtomicU32,
    /// The frame clock: the number of cartraffic slot-37 calls ended.
    frame_n: AtomicU32,
}

impl Default for HeadwayClock {
    fn default() -> Self {
        Self::new()
    }
}

/// The clock quanta of a step of `h` `dt` units (`None`: not finite, not
/// positive, or at least [`MAX_ADVANCE`]). Rounded to the nearest quantum.
#[must_use]
pub fn quanta(h: f32) -> Option<u32> {
    if !(h > 0.0 && h < MAX_ADVANCE) {
        return None;
    }
    Some((h * CLOCK_PER_DT + 0.5) as u32)
}

impl HeadwayClock {
    /// Time 0, sequence 1, no unknown event.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            lo: AtomicU32::new(0),
            hi: AtomicU32::new(0),
            seq: AtomicU32::new(1),
            unknown: AtomicU32::new(0),
            frame_t: AtomicU32::new(0),
            frame_n: AtomicU32::new(0),
        }
    }

    /// Back to [`Self::new`].
    pub fn reset(&self) {
        self.lo.store(0, Ordering::Relaxed);
        self.hi.store(0, Ordering::Relaxed);
        self.seq.store(1, Ordering::Relaxed);
        self.unknown.store(0, Ordering::Relaxed);
        self.frame_t.store(0, Ordering::Relaxed);
        self.frame_n.store(0, Ordering::Relaxed);
    }

    /// The frame clock: one cartraffic slot-37 call has ended. The next
    /// frame starts at the time now.
    pub fn end_frame(&self) {
        self.frame_t.store(self.now().0, Ordering::Relaxed);
        let n = self.frame_n.load(Ordering::Relaxed);
        self.frame_n.store(n.wrapping_add(1), Ordering::Relaxed);
    }

    /// The frame clock: (the time stamp at the start of the current frame,
    /// the frame number).
    #[must_use]
    pub fn frame(&self) -> (u32, u32) {
        (
            self.frame_t.load(Ordering::Relaxed),
            self.frame_n.load(Ordering::Relaxed),
        )
    }

    /// Adds `h` (`false` if it was not a valid step: nothing added).
    fn advance(&self, h: f32) -> bool {
        let Some(q) = quanta(h) else {
            return false;
        };
        let (lo, carry) = self.lo.load(Ordering::Relaxed).overflowing_add(q);
        self.lo.store(lo, Ordering::Relaxed);
        if carry {
            let hi = self.hi.load(Ordering::Relaxed);
            self.hi.store(hi.wrapping_add(1), Ordering::Relaxed);
        }
        true
    }

    fn next(&self) -> u32 {
        let s = next_seq(self.seq.load(Ordering::Relaxed));
        self.seq.store(s, Ordering::Relaxed);
        s
    }

    /// A known car sub-step of `h`.
    pub fn substep(&self, h: f32) {
        let _ = self.advance(h);
        let _ = self.next();
    }

    /// An event whose sub-steps are not known: advances by `d` (if valid)
    /// and marks the sequence.
    pub fn unknown(&self, d: f32) {
        let _ = self.advance(d);
        let s = self.next();
        self.unknown.store(s, Ordering::Relaxed);
    }

    /// The stamp now: (time in 2^-16 `dt` units, wrapping at 65,536 units
    /// = 91 game days; the sequence number).
    #[must_use]
    pub fn now(&self) -> (u32, u32) {
        let lo = self.lo.load(Ordering::Relaxed);
        let hi = self.hi.load(Ordering::Relaxed);
        ((hi << 24) | (lo >> 8), self.seq.load(Ordering::Relaxed))
    }

    /// `true` if an unknown event lies in `[then, now]` (sequence numbers,
    /// wrapping): the latest one is at or after `then`.
    #[must_use]
    pub fn unknown_since(&self, then: u32, now: u32) -> bool {
        let u = self.unknown.load(Ordering::Relaxed);
        u != 0 && now.wrapping_sub(u) <= now.wrapping_sub(then)
    }
}

// ---------------------------------------------------------------------------
// The table.

/// The last crossing per key: time stamp, sequence (`0` = empty), agent,
/// and the frame clock's stamp and frame number of that crossing.
#[derive(Debug)]
pub struct HeadwayTable {
    t: [AtomicU32; TABLE_KEYS],
    s: [AtomicU32; TABLE_KEYS],
    a: [AtomicU32; TABLE_KEYS],
    ft: [AtomicU32; TABLE_KEYS],
    fnum: [AtomicU32; TABLE_KEYS],
    /// §36.51: the last crossing per approach (link direction, every
    /// lane): sequence (`0` = empty), agent, frame stamp, frame number.
    ap_s: [AtomicU32; AP_KEYS],
    ap_a: [AtomicU32; AP_KEYS],
    ap_ft: [AtomicU32; AP_KEYS],
    ap_fn: [AtomicU32; AP_KEYS],
}

impl Default for HeadwayTable {
    fn default() -> Self {
        Self::new()
    }
}

impl HeadwayTable {
    /// Every key empty.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            t: [const { AtomicU32::new(0) }; TABLE_KEYS],
            s: [const { AtomicU32::new(0) }; TABLE_KEYS],
            a: [const { AtomicU32::new(0) }; TABLE_KEYS],
            ft: [const { AtomicU32::new(0) }; TABLE_KEYS],
            fnum: [const { AtomicU32::new(0) }; TABLE_KEYS],
            ap_s: [const { AtomicU32::new(0) }; AP_KEYS],
            ap_a: [const { AtomicU32::new(0) }; AP_KEYS],
            ap_ft: [const { AtomicU32::new(0) }; AP_KEYS],
            ap_fn: [const { AtomicU32::new(0) }; AP_KEYS],
        }
    }

    /// Empties every key.
    pub fn clear(&self) {
        for w in self
            .t
            .iter()
            .chain(&self.s)
            .chain(&self.a)
            .chain(&self.ft)
            .chain(&self.fnum)
            .chain(&self.ap_s)
            .chain(&self.ap_a)
            .chain(&self.ap_ft)
            .chain(&self.ap_fn)
        {
            w.store(0, Ordering::Relaxed);
        }
    }

    /// The keys in use.
    #[must_use]
    pub fn used(&self) -> usize {
        self.s
            .iter()
            .filter(|w| w.load(Ordering::Relaxed) != 0)
            .count()
    }
}

// ---------------------------------------------------------------------------
// Cells, totals, lines.

/// Crossings seen by the headway body (verified crossings).
pub const C_CROSSINGS: usize = 0;
/// Crossings of a key with no earlier crossing since the arm.
pub const C_FIRST: usize = 1;
/// The same agent again on the same key within 30 s: not a headway (the
/// earlier crossing is kept).
pub const C_SAME: usize = 2;
/// Keys beyond the table.
pub const C_BEYOND: usize = 3;
/// Crossings of cars in a box (flag bit 10): not keyed.
pub const C_BOX: usize = 4;
/// Headways (any length).
pub const C_HEADWAYS: usize = 5;
/// The bins ([`BINS`] cells).
pub const C_BIN: usize = 6;
/// The sum of the headways below 30 s (stamp units).
pub const C_SUM30: usize = C_BIN + BINS;
/// The sub-step classes of the headways below 30 s ([`STEP_CLASSES`]
/// cells).
pub const C_STEP: usize = C_SUM30 + 1;
/// Headways below 30 s whose later crossing is ordinary (not a run).
pub const C_ORD_N30: usize = C_STEP + STEP_CLASSES;
/// Their sum (stamp units).
pub const C_ORD_SUM30: usize = C_ORD_N30 + 1;
/// Known car sub-steps (clock).
pub const C_KNOWN: usize = C_ORD_SUM30 + 1;
/// Pass-through frames above `dt = 0.1` or with a non-finite `dt`
/// (clock, unknown).
pub const C_UNKNOWN: usize = C_KNOWN + 1;
/// §36.16 extra pieces (clock, unknown).
pub const C_EXTRA: usize = C_UNKNOWN + 1;
/// §36.41 item 5: the headways at or above 30 s by wide bin
/// ([`WIDE_BINS`] cells).
pub const C_WIDE: usize = C_EXTRA + 1;
/// §36.41: the headways below 120 s by wide sub-step class
/// ([`WSTEP_CLASSES`] cells).
pub const C_WSTEP: usize = C_WIDE + WIDE_BINS;
/// §36.41: the headways below 120 s by the follower's history since its
/// leader crossed: stood still at some time, kept moving, unknown (no
/// delay-count record; [`STOOD_CLASSES`] cells).
pub const C_STOOD_N: usize = C_WSTEP + WSTEP_CLASSES;
/// Their sums (stamp units).
pub const C_STOOD_SUM: usize = C_STOOD_N + STOOD_CLASSES;
/// The stood and the kept-moving headways below 120 s by wide sub-step
/// class (2 × [`WSTEP_CLASSES`] cells).
pub const C_STOOD_STEP: usize = C_STOOD_SUM + STOOD_CLASSES;
/// The frame clock: headways below 30 s when each crossing is stamped
/// with the start of its frame.
pub const C_FR_N30: usize = C_STOOD_STEP + 2 * WSTEP_CLASSES;
/// Their sum (stamp units).
pub const C_FR_SUM30: usize = C_FR_N30 + 1;
/// Of them, the ordinary crossings (not runs).
pub const C_FR_ORD_N30: usize = C_FR_SUM30 + 1;
/// Their sum (stamp units).
pub const C_FR_ORD_SUM30: usize = C_FR_ORD_N30 + 1;
/// The frame clock: headways at or above 30 s by wide bin ([`WIDE_BINS`]
/// cells).
pub const C_FR_WIDE: usize = C_FR_ORD_SUM30 + 1;
/// The frame clock: headways below 120 s by frames between
/// ([`FSTEP_CLASSES`] cells).
pub const C_FR_STEP: usize = C_FR_WIDE + WIDE_BINS;
/// §36.51: per lane index of the key, the headways counted ([`LANES`]
/// cells).
pub const C_LANE_X: usize = C_FR_STEP + FSTEP_CLASSES;
/// §36.51: of them below 30 s on the frame clock ([`LANES`] cells).
pub const C_LANE_N30: usize = C_LANE_X + LANES as usize;
/// §36.51: the approach (every lane of a link direction together), frame
/// clock: headways counted.
pub const C_AP_HEADWAYS: usize = C_LANE_N30 + LANES as usize;
/// The approach: headways below 30 s.
pub const C_AP_N30: usize = C_AP_HEADWAYS + 1;
/// The approach: their sum (stamps).
pub const C_AP_SUM30: usize = C_AP_N30 + 1;
/// The approach: headways at or above 30 s by wide bin ([`WIDE_BINS`]
/// cells).
pub const C_AP_WIDE: usize = C_AP_SUM30 + 1;
/// The approach: headways below 120 s by frames between
/// ([`FSTEP_CLASSES`] cells).
pub const C_AP_STEP: usize = C_AP_WIDE + WIDE_BINS;
/// The approach: the same car again within 30 s (not counted, as for a
/// key).
pub const C_AP_SAME: usize = C_AP_STEP + FSTEP_CLASSES;
/// Number of cells.
pub const CELLS: usize = C_AP_SAME + 1;
/// Approaches (link directions) in the table.
pub const AP_KEYS: usize = (TABLE_LINKS * 2) as usize;
/// The stood classes: stood, kept moving, unknown.
pub const STOOD_CLASSES: usize = 3;
/// Their names.
pub const STOOD_NAMES: [&str; STOOD_CLASSES] = ["stood", "kept moving", "unknown"];

/// The per-frame cells (plain words, main thread; taken once per
/// cartraffic slot-37 call).
#[derive(Debug)]
pub struct HeadwayCells {
    cells: [AtomicU32; CELLS],
}

impl Default for HeadwayCells {
    fn default() -> Self {
        Self::new()
    }
}

impl HeadwayCells {
    /// Zeroed.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            cells: [const { AtomicU32::new(0) }; CELLS],
        }
    }

    fn add(&self, i: usize, v: u32) {
        if let Some(c) = self.cells.get(i) {
            c.store(
                c.load(Ordering::Relaxed).saturating_add(v),
                Ordering::Relaxed,
            );
        }
    }

    fn bump(&self, i: usize) {
        self.add(i, 1);
    }

    /// One cell.
    #[must_use]
    pub fn get(&self, i: usize) -> u32 {
        self.cells.get(i).map_or(0, |c| c.load(Ordering::Relaxed))
    }

    /// Takes (reads and resets) every cell.
    #[must_use]
    pub fn take(&self) -> [u32; CELLS] {
        let mut out = [0u32; CELLS];
        for (d, c) in out.iter_mut().zip(&self.cells) {
            *d = c.swap(0, Ordering::AcqRel);
        }
        out
    }

    /// Resets every cell.
    pub fn reset(&self) {
        let _ = self.take();
    }
}

/// 64-bit totals.
#[derive(Debug)]
pub struct HeadwayStats {
    cells: [AtomicU64; CELLS],
    frames: AtomicU64,
}

impl Default for HeadwayStats {
    fn default() -> Self {
        Self::new()
    }
}

/// A copy of the totals.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeadwaySnapshot {
    /// The cells.
    pub cells: [u64; CELLS],
    /// Cartraffic slot-37 calls folded.
    pub frames: u64,
}

impl Default for HeadwaySnapshot {
    fn default() -> Self {
        Self {
            cells: [0; CELLS],
            frames: 0,
        }
    }
}

impl HeadwaySnapshot {
    /// One cell.
    #[must_use]
    pub fn get(&self, i: usize) -> u64 {
        self.cells.get(i).copied().unwrap_or(0)
    }

    /// `self - base` (saturating).
    #[must_use]
    pub fn since(&self, base: &Self) -> Self {
        let mut d = *self;
        for (x, b) in d.cells.iter_mut().zip(base.cells) {
            *x = x.saturating_sub(b);
        }
        d.frames = d.frames.saturating_sub(base.frames);
        d
    }

    /// Headways below 30 s (saturating).
    #[must_use]
    pub fn below30(&self) -> u64 {
        (0..BIN_LONG).fold(0u64, |n, b| n.saturating_add(self.get(C_BIN + b)))
    }
}

impl HeadwayStats {
    /// Zeroed.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            cells: [const { AtomicU64::new(0) }; CELLS],
            frames: AtomicU64::new(0),
        }
    }

    /// Folds one frame's cells. Never inlined; every 64-bit add goes
    /// through [`add64`]; zero cells add nothing.
    #[inline(never)]
    pub fn fold(&self, c: &[u32; CELLS]) {
        add64(&self.frames, 1);
        for (d, v) in self.cells.iter().zip(c) {
            if *v != 0 {
                add64(d, u64::from(*v));
            }
        }
    }

    /// The totals.
    #[must_use]
    pub fn snapshot(&self) -> HeadwaySnapshot {
        let mut s = HeadwaySnapshot::default();
        for (d, v) in s.cells.iter_mut().zip(&self.cells) {
            *d = v.load(Ordering::Relaxed);
        }
        s.frames = self.frames.load(Ordering::Relaxed);
        s
    }

    /// Zeroes everything.
    pub fn reset(&self) {
        for v in self.cells.iter().chain([&self.frames]) {
            v.store(0, Ordering::Relaxed);
        }
    }
}

/// A mean of `sum` stamp units over `n` headways in game seconds (`n/a`
/// when `n == 0`).
struct Mean(u64, u64);

impl core::fmt::Display for Mean {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        if self.1 == 0 {
            f.write_str("n/a")
        } else {
            write!(f, "{:.3} s", seconds(self.0) / self.1 as f64)
        }
    }
}

/// The body of the `crossing headway` lines.
pub struct HeadwayLine<'a>(pub &'a HeadwaySnapshot);

impl core::fmt::Display for HeadwayLine<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let s = self.0;
        let g = |i| s.get(i);
        write!(
            f,
            "frames {}; clock: known sub-steps {}, unknown frames {}, extra pieces {}; crossings {}: in a box {} (not keyed), beyond the table {}, first {}, same car {}, headways {}; headway (game s)",
            s.frames,
            g(C_KNOWN),
            g(C_UNKNOWN),
            g(C_EXTRA),
            g(C_CROSSINGS),
            g(C_BOX),
            g(C_BEYOND),
            g(C_FIRST),
            g(C_SAME),
            g(C_HEADWAYS),
        )?;
        for (i, n) in BIN_NAMES.iter().enumerate() {
            let sep = if i == 0 { " " } else { ", " };
            write!(f, "{sep}{n} {}", g(C_BIN + i))?;
        }
        let n30 = s.below30();
        write!(
            f,
            "; below 30 s: {n30}, mean {}; by car sub-steps between (below 30 s):",
            Mean(g(C_SUM30), n30)
        )?;
        for (i, n) in STEP_NAMES.iter().enumerate() {
            let sep = if i == 0 { " " } else { ", " };
            write!(f, "{sep}{n} {}", g(C_STEP + i))?;
        }
        write!(
            f,
            "; ordinary (not runs) below 30 s: {}, mean {}",
            g(C_ORD_N30),
            Mean(g(C_ORD_SUM30), g(C_ORD_N30))
        )
    }
}

/// §36.41 item 5: the body of the `crossing headway wide` lines.
pub struct WideLine<'a>(pub &'a HeadwaySnapshot);

impl core::fmt::Display for WideLine<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let s = self.0;
        let g = |i| s.get(i);
        f.write_str("headways at or above 30 s (game s):")?;
        for (i, n) in WIDE_NAMES.iter().enumerate() {
            let sep = if i == 0 { " " } else { ", " };
            write!(f, "{sep}{n} {}", g(C_WIDE + i))?;
        }
        let n120 = (0..WSTEP_CLASSES).fold(0u64, |n, k| n.saturating_add(g(C_WSTEP + k)));
        write!(f, "; below 120 s: {n120}, by car sub-steps between:")?;
        for (i, n) in WSTEP_NAMES.iter().enumerate() {
            let sep = if i == 0 { " " } else { ", " };
            write!(f, "{sep}{n} {}", g(C_WSTEP + i))?;
        }
        Ok(())
    }
}

/// §36.41 item 5: the body of the `crossing headway stood` lines.
pub struct StoodLine<'a>(pub &'a HeadwaySnapshot);

impl core::fmt::Display for StoodLine<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let s = self.0;
        let g = |i| s.get(i);
        f.write_str("below 120 s, by the follower since its leader crossed (SC13_DELAY_COUNT record: a standing sub-step after the key's previous crossing)")?;
        for (c, name) in STOOD_NAMES.iter().enumerate() {
            write!(
                f,
                "; {name} {}, mean {}",
                g(C_STOOD_N + c),
                Mean(g(C_STOOD_SUM + c), g(C_STOOD_N + c))
            )?;
            if c < 2 {
                f.write_str(", by car sub-steps")?;
                for (i, n) in WSTEP_NAMES.iter().enumerate() {
                    let sep = if i == 0 { " " } else { ", " };
                    write!(f, "{sep}{n} {}", g(C_STOOD_STEP + c * WSTEP_CLASSES + i))?;
                }
            }
        }
        Ok(())
    }
}

/// The body of the `crossing headway frame` lines: the same headways on
/// the frame clock (each crossing stamped with the start of its
/// cartraffic slot-37 call). With one car step per frame it repeats the
/// sub-step stamp; with several it is what a one-step run would stamp.
pub struct FrameLine<'a>(pub &'a HeadwaySnapshot);

impl core::fmt::Display for FrameLine<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let s = self.0;
        let g = |i| s.get(i);
        write!(
            f,
            "each crossing stamped with the start of its frame; headways {}; below 30 s: {}, mean {}; ordinary (not runs) below 30 s: {}, mean {}; at or above 30 s (game s):",
            g(C_HEADWAYS),
            g(C_FR_N30),
            Mean(g(C_FR_SUM30), g(C_FR_N30)),
            g(C_FR_ORD_N30),
            Mean(g(C_FR_ORD_SUM30), g(C_FR_ORD_N30)),
        )?;
        for (i, n) in WIDE_NAMES.iter().enumerate() {
            let sep = if i == 0 { " " } else { ", " };
            write!(f, "{sep}{n} {}", g(C_FR_WIDE + i))?;
        }
        f.write_str("; below 120 s by frames between:")?;
        for (i, n) in FSTEP_NAMES.iter().enumerate() {
            let sep = if i == 0 { " " } else { ", " };
            write!(f, "{sep}{n} {}", g(C_FR_STEP + i))?;
        }
        Ok(())
    }
}

/// §36.51: the body of the `crossing headway approach` lines: the
/// headways of a link direction with every lane together (frame clock),
/// and the keyed headways by lane index. A lane headway shortens when
/// cars gather in one lane; an approach headway does not.
pub struct ApproachLine<'a>(pub &'a HeadwaySnapshot);

impl core::fmt::Display for ApproachLine<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let s = self.0;
        let g = |i| s.get(i);
        write!(
            f,
            "every lane of a link direction together, each crossing stamped with the start of its frame; headways {}; below 30 s: {}, mean {}; at or above 30 s (game s):",
            g(C_AP_HEADWAYS),
            g(C_AP_N30),
            Mean(g(C_AP_SUM30), g(C_AP_N30)),
        )?;
        for (i, n) in WIDE_NAMES.iter().enumerate() {
            let sep = if i == 0 { " " } else { ", " };
            write!(f, "{sep}{n} {}", g(C_AP_WIDE + i))?;
        }
        f.write_str("; below 120 s by frames between:")?;
        for (i, n) in FSTEP_NAMES.iter().enumerate() {
            let sep = if i == 0 { " " } else { ", " };
            write!(f, "{sep}{n} {}", g(C_AP_STEP + i))?;
        }
        write!(
            f,
            "; the same car again (not counted) {}; per lane key by lane index, headways / below 30 s:",
            g(C_AP_SAME)
        )?;
        for i in 0..LANES as usize {
            let sep = if i == 0 { " " } else { ", " };
            write!(f, "{sep}{i} {} / {}", g(C_LANE_X + i), g(C_LANE_N30 + i))?;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// The scope.

/// §36.47 C: one headway as the table saw it, for the delay count.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Follow {
    /// The crossing car (the follower).
    pub agent: u32,
    /// The headway (stamps, sub-step clock).
    pub d: u32,
    /// The headway on the frame clock (stamps).
    pub df: u32,
    /// Cartraffic frames between the two crossings.
    pub nf: u32,
    /// The key's previous crossing (sequence).
    pub prev_s: u32,
    /// Now (sequence).
    pub now_s: u32,
}

/// The headway state, portable (the live one is [`live`]).
pub struct Headway<'a> {
    /// `1` while bound.
    pub on: &'a AtomicU32,
    /// The clock.
    pub clock: &'a HeadwayClock,
    /// The table.
    pub table: &'a HeadwayTable,
    /// The cells.
    pub cells: &'a HeadwayCells,
    /// The totals.
    pub stats: &'a HeadwayStats,
}

impl Headway<'_> {
    /// Clears the table, the clock, the cells and the totals, and binds.
    pub fn bind(&self) {
        self.on.store(0, Ordering::Release);
        self.table.clear();
        self.clock.reset();
        self.cells.reset();
        self.stats.reset();
        self.on.store(1, Ordering::Release);
    }

    /// Unbinds and clears the table, the clock and the cells (the totals
    /// stay for the drain line).
    pub fn unbind(&self) {
        self.on.store(0, Ordering::Release);
        self.table.clear();
        self.clock.reset();
        self.cells.reset();
    }

    /// `true` while bound.
    #[must_use]
    pub fn is_on(&self) -> bool {
        self.on.load(Ordering::Acquire) != 0
    }

    /// Slot-37 stub, cartraffic, before a pass-through original with `dt`.
    pub fn pass(&self, dt: f32) {
        if one_substep(dt) {
            self.clock.substep(dt);
            self.cells.bump(C_KNOWN);
        } else if dt.is_nan() || dt > crate::car_step::ENGINE_MAX_STEP {
            // The engine's own loop (or a NaN the stub cannot judge).
            self.clock.unknown(dt);
            self.cells.bump(C_UNKNOWN);
        }
        // `dt <= 2^-16` (pause included): the original runs no sub-step.
    }

    /// Slot-37 stub, cartraffic, before a sub-step of `h` it runs.
    pub fn substep(&self, h: f32) {
        self.clock.substep(h);
        self.cells.bump(C_KNOWN);
    }

    /// Slot-37 stub, cartraffic, before a §36.16 extra piece of `h`.
    pub fn extra(&self, h: f32) {
        self.clock.unknown(h);
        self.cells.bump(C_EXTRA);
    }

    /// One verified crossing of `(link, dir, lane)` by `agent` with the
    /// agent's `flags` (`run`: the counter classes it as a run). Main
    /// thread. The stood split is unknown ([`Self::record_with`]).
    pub fn record(&self, link: u32, dir: u32, lane: u32, agent: u32, flags: u32, run: bool) {
        self.record_with(link, dir, lane, agent, flags, run, &|_, _| None);
    }

    /// [`Self::record`] with `stood(prev, now)`: §36.41 item 5, whether
    /// the crossing car stood still at some car sub-step between the
    /// previous crossing of the key (sequence `prev`) and now (`now`);
    /// `None` = unknown.
    #[allow(clippy::too_many_arguments)]
    pub fn record_with(
        &self,
        link: u32,
        dir: u32,
        lane: u32,
        agent: u32,
        flags: u32,
        run: bool,
        stood: &impl Fn(u32, u32) -> Option<bool>,
    ) {
        self.record_full(link, dir, lane, agent, flags, run, stood, &|_| {});
    }

    /// [`Self::record_with`] with `follow`: §36.47 C, called once per
    /// headway (any length) with its [`Follow`]. Changes no cell.
    #[allow(clippy::too_many_arguments)]
    pub fn record_full(
        &self,
        link: u32,
        dir: u32,
        lane: u32,
        agent: u32,
        flags: u32,
        run: bool,
        stood: &impl Fn(u32, u32) -> Option<bool>,
        follow: &impl Fn(&Follow),
    ) {
        let c = self.cells;
        c.bump(C_CROSSINGS);
        if flags & IN_BOX != 0 {
            c.bump(C_BOX);
            return;
        }
        let Some(k) = key(link, dir, lane) else {
            c.bump(C_BEYOND);
            return;
        };
        let t = &self.table;
        let (Some(wt), Some(ws), Some(wa), Some(wft), Some(wfn)) = (
            t.t.get(k),
            t.s.get(k),
            t.a.get(k),
            t.ft.get(k),
            t.fnum.get(k),
        ) else {
            c.bump(C_BEYOND);
            return;
        };
        let (now_t, now_s) = self.clock.now();
        let (now_ft, now_fn) = self.clock.frame();
        // §36.51: the approach's headway, whatever this lane's key holds.
        self.approach(k / LANES as usize, agent, now_s, now_ft, now_fn);
        let prev_s = ws.load(Ordering::Relaxed);
        let store = || {
            wt.store(now_t, Ordering::Relaxed);
            ws.store(now_s, Ordering::Relaxed);
            wa.store(agent, Ordering::Relaxed);
            wft.store(now_ft, Ordering::Relaxed);
            wfn.store(now_fn, Ordering::Relaxed);
        };
        if prev_s == 0 {
            store();
            c.bump(C_FIRST);
            return;
        }
        let d = now_t.wrapping_sub(wt.load(Ordering::Relaxed));
        let b = bin(d);
        if wa.load(Ordering::Relaxed) == agent && b != BIN_LONG {
            c.bump(C_SAME);
            return;
        }
        // The frame clock: the key's previous crossing, before the store.
        let df = now_ft.wrapping_sub(wft.load(Ordering::Relaxed));
        let nf = now_fn.wrapping_sub(wfn.load(Ordering::Relaxed));
        store();
        follow(&Follow {
            agent,
            d,
            df,
            nf,
            prev_s,
            now_s,
        });
        c.bump(C_HEADWAYS);
        c.bump(C_BIN + b);
        // §36.51: `lane < LANES` (the key exists).
        let li = (lane as usize) % LANES as usize;
        c.bump(C_LANE_X + li);
        if df < WIDE_LIMIT {
            c.bump(C_FR_STEP + fstep_class(nf));
        }
        if bin(df) == BIN_LONG {
            c.bump(C_FR_WIDE + wide_bin(df));
        } else {
            c.bump(C_LANE_N30 + li);
            c.bump(C_FR_N30);
            c.add(C_FR_SUM30, df);
            if !run {
                c.bump(C_FR_ORD_N30);
                c.add(C_FR_ORD_SUM30, df);
            }
        }
        let n = (!self.clock.unknown_since(prev_s, now_s)).then(|| now_s.wrapping_sub(prev_s));
        if d < WIDE_LIMIT {
            // §36.41 item 5: the wide window.
            let k = wstep_class(n);
            c.bump(C_WSTEP + k);
            let class = match stood(prev_s, now_s) {
                Some(true) => 0,
                Some(false) => 1,
                None => 2,
            };
            c.bump(C_STOOD_N + class);
            c.add(C_STOOD_SUM + class, d);
            if class < 2 {
                c.bump(C_STOOD_STEP + class * WSTEP_CLASSES + k);
            }
        }
        if b == BIN_LONG {
            c.bump(C_WIDE + wide_bin(d));
            return;
        }
        c.add(C_SUM30, d);
        c.bump(C_STEP + step_class(n));
        if !run {
            c.bump(C_ORD_N30);
            c.add(C_ORD_SUM30, d);
        }
    }

    /// §36.51: one verified, keyed crossing of the approach `ka` (the link
    /// direction, every lane together) on the frame clock: the headway
    /// since the approach's previous crossing by another car, or by the
    /// same car 30 s or more ago (the key's own rule).
    fn approach(&self, ka: usize, agent: u32, now_s: u32, now_ft: u32, now_fn: u32) {
        let t = &self.table;
        let (Some(ws), Some(wa), Some(wft), Some(wfn)) = (
            t.ap_s.get(ka),
            t.ap_a.get(ka),
            t.ap_ft.get(ka),
            t.ap_fn.get(ka),
        ) else {
            return;
        };
        let c = self.cells;
        let prev = ws.load(Ordering::Relaxed);
        let df = now_ft.wrapping_sub(wft.load(Ordering::Relaxed));
        let nf = now_fn.wrapping_sub(wfn.load(Ordering::Relaxed));
        let long = bin(df) == BIN_LONG;
        if prev != 0 && wa.load(Ordering::Relaxed) == agent && !long {
            c.bump(C_AP_SAME);
            return;
        }
        ws.store(now_s, Ordering::Relaxed);
        wa.store(agent, Ordering::Relaxed);
        wft.store(now_ft, Ordering::Relaxed);
        wfn.store(now_fn, Ordering::Relaxed);
        if prev == 0 {
            return;
        }
        c.bump(C_AP_HEADWAYS);
        if df < WIDE_LIMIT {
            c.bump(C_AP_STEP + fstep_class(nf));
        }
        if long {
            c.bump(C_AP_WIDE + wide_bin(df));
        } else {
            c.bump(C_AP_N30);
            c.add(C_AP_SUM30, df);
        }
    }

    /// Slot-37 stub, once per cartraffic call: folds the cells and ends
    /// the frame on the frame clock.
    pub fn end_frame(&self) {
        let c = self.cells.take();
        self.stats.fold(&c);
        self.clock.end_frame();
    }
}

/// The live switch.
pub static ON: AtomicU32 = AtomicU32::new(0);
/// The live clock.
pub static CLOCK: HeadwayClock = HeadwayClock::new();
/// The live table (5 MiB of plain words).
pub static TABLE: HeadwayTable = HeadwayTable::new();
/// The live cells.
pub static CELLS_LIVE: HeadwayCells = HeadwayCells::new();
/// The live totals.
pub static STATS: HeadwayStats = HeadwayStats::new();

/// The live state.
#[must_use]
pub fn live() -> Headway<'static> {
    Headway {
        on: &ON,
        clock: &CLOCK,
        table: &TABLE,
        cells: &CELLS_LIVE,
        stats: &STATS,
    }
}

/// `true` while the live headway is bound (one atomic load).
#[must_use]
pub fn on() -> bool {
    ON.load(Ordering::Acquire) != 0
}

/// Slot-37 stub, cartraffic, before a pass-through original. The four
/// slot-37 entry points are never inlined: the stub only calls them, behind
/// one test of its `hw` flag.
#[inline(never)]
pub fn on_pass(dt: f32) {
    live().pass(dt);
}

/// Slot-37 stub, cartraffic, before each sub-step it runs.
#[inline(never)]
pub fn on_substep(h: f32) {
    live().substep(h);
}

/// Slot-37 stub, cartraffic, before each §36.16 extra piece.
#[inline(never)]
pub fn on_extra(h: f32) {
    live().extra(h);
}

/// Slot-37 stub, once per cartraffic call.
#[inline(never)]
pub fn end_frame() {
    live().end_frame();
}

/// The crossing body: one verified crossing with the call's stack
/// arguments (`link, dir, pos, lane`) and the agent's flags word. Nothing
/// while unbound. §36.41: the stood split from the delay count's record of
/// the car (unknown without `SC13_DELAY_COUNT`). §36.50: with the micro
/// step's history on, then the history's read of the car.
pub fn record_live(args: &[u32; super::ARGS], agent: u32, flags: u32, run: bool) {
    if !on() {
        return;
    }
    if crate::micro_step::history_on() {
        // §36.50: the headway of this crossing (if any) for the micro
        // step's history, which then reads and clears the car's row.
        let seen = core::cell::Cell::new(None);
        live().record_full(
            args[0],
            args[1],
            args[super::FACTS.arg_lane],
            agent,
            flags,
            run,
            &|prev, now| crate::delay_count::live_state().stood_since(agent, prev, now),
            &|x| {
                crate::delay_count::live_state().flow_headway(x);
                seen.set(Some(*x));
            },
        );
        crate::micro_step::history_crossing(agent, flags, seen.get());
        return;
    }
    live().record_full(
        args[0],
        args[1],
        args[super::FACTS.arg_lane],
        agent,
        flags,
        run,
        &|prev, now| crate::delay_count::live_state().stood_since(agent, prev, now),
        &|x| crate::delay_count::live_state().flow_headway(x),
    );
}

/// The install line (no allocation).
pub struct InstallLine;

impl core::fmt::Display for InstallLine {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "crossing headway: count / time only (changes nothing); key (link, dir, lane) = the 0x71f7f0 arguments 1, 2 and 4 (link indexes the 0x4c-byte lane-end records of [veh+0x21c], lane = the agent's lane byte); table {TABLE_LINKS} links x 2 dirs x {LANES} lanes (others: beyond the table); a car with flag bit 10 (in a box: the integrator also runs for box directions, box i parallel to link i) is counted apart and not keyed; per key the last crossing (time, car sub-step, agent); the same agent again within 30 s is not a headway (same car, the first crossing kept); game time = the sum of the cartraffic car sub-step sizes (1 dt unit = 120 game s, kept in 2^-24 units), advanced by the slot-37 stub before each sub-step it runs and before a pass-through (dt in (2^-16, 0.1]: one known sub-step; dt > 0.1 or NaN: the engine's own loop, advanced by dt, sequence unknown); a 36.16 extra piece: advanced by its size, sequence unknown; bins (game s)"
        )?;
        for (i, n) in BIN_NAMES.iter().enumerate() {
            let sep = if i == 0 { " " } else { ", " };
            write!(f, "{sep}{n}")?;
        }
        write!(
            f,
            " (>=30 is not a queue discharge); below 30 s also the sum (mean), the car sub-steps between the two crossings ("
        )?;
        for (i, n) in STEP_NAMES.iter().enumerate() {
            let sep = if i == 0 { "" } else { ", " };
            write!(f, "{sep}{n}")?;
        }
        f.write_str(") and the ordinary crossings (not runs); cleared at arm and at drain")
    }
}

#[cfg(test)]
mod tests;
