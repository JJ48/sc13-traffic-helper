//! §36.50 the history of each car's car-steps since it last stood
//! (`SC13_MICRO_HISTORY=1`, count only).
//!
//! **What it answers.** For a follower that crosses its line some frames
//! behind its leader, which of its own car-steps since it last stood (or
//! since its last crossing) were NOT the fine step's result. Each car has
//! one history word in our own table ([`History`], by `transIdx`, with the
//! agent as the row's owner check). At the speed update `0x733ada` (R1,
//! once per car and car sub-step), after the micro step has decided what it
//! does with the car, R1 ORs one or more bits into the word ([`HB_KNOWN`]
//! ...). At the car's crossing with a headway (the crossing counter's
//! `0x71f7f0`, §36.34), the word is read into cells by the headway's class
//! on the frame clock ([`class_of`]) and by the history group
//! ([`group_of`]), then cleared.
//!
//! **Reset.** The word, its notes and its two counters are cleared (a) at
//! R1 when the car stands: `[A+0x15c] & 0x7FFF_FFFF == 0` at the entry of
//! R1, i.e. the speed the previous sub-step's speed update (and R2's final
//! write) left is `±0`; the current sub-step's bits are then ORed in, so a
//! start by the standing start leaves exactly [`HB_START`]; (b) after the
//! car's crossing has been read (every verified crossing the headway body
//! sees, with a headway or not). A row whose owner is another agent is
//! taken over clear (counted).
//!
//! **A start by the game.** A car that stood at its last R1 without a
//! start by the standing start, and moves at this R1 (or crosses), was
//! started by the game's coarse step in its last sub-step: [`HB_GAME_START`]
//! plus the note of the reason its last standing R1 gave ([`HN_R_OWN_LANE`]
//! ...).
//!
//! Everything here is portable and allocation-free.

use core::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use super::{
    Bind, Kind, LeadWhy, MAX_IDX, Mem, Micro, MicroConfig, MicroEnvError, MicroEnvProblem,
    MicroMode, StartWhy, f,
};
use crate::car_step::add64;
use crate::crossing::headway::{Follow, IN_BOX, WIDE_LIMIT};

/// Environment variable: `1` records the history (`0` or unset: off). Only
/// with [`super::MICRO_STEP_ENV`] at a small step and with
/// `SC13_CROSSING_COUNT=1` and `SC13_CROSSING_HEADWAY=1`.
pub const MICRO_HISTORY_ENV: &str = "SC13_MICRO_HISTORY";

// ---------------------------------------------------------------------------
// The bits of the word (what R1 did with the car in one car sub-step).

/// Helped, bound to its leader, the leader's motion of this sub-step KNOWN
/// from its row (record or `v̄`; not through `lanelead`). Clean.
pub const HB_KNOWN: u32 = 1 << 0;
/// Started from a stand by the standing start (its hand-off written).
/// Clean.
pub const HB_START: u32 = 1 << 1;
/// Free (bit 0 clear, `v > 0`) and not accelerating or braking in the
/// game's coarse step (`0x71db30` from A's target `+0x160` and brake
/// `+0x168` keeps `v`): the coarse step is exact for the car. Clean.
pub const HB_FREE: u32 = 1 << 2;
/// Free and accelerating in the game's coarse step (the Euler gain: the
/// car AHEAD of the fine step). Not clean, apart from the misses.
pub const HB_ACCEL: u32 = 1 << 3;
/// Free and braking in the game's coarse step (the walk's turn-speed
/// zone: `ds = h·v'` travels less than the fine step, behind).
pub const HB_FREE_BRAKE: u32 = 1 << 4;
/// Helped, the leader a wall: not stepped (no R2 in this sub-step, or a
/// row of the previous one) or a stale row.
pub const HB_WALL_STALE: u32 = 1 << 5;
/// Helped, the leader a wall: in a lane change.
pub const HB_WALL_LANE: u32 = 1 << 6;
/// Helped, the leader a wall: no leader, or not ahead in this pass.
pub const HB_WALL_OTHER: u32 = 1 << 7;
/// Helped, the leader a wall: the prediction refused (`predict`).
pub const HB_WALL_PRED: u32 = 1 << 8;
/// Helped on a predicted leader (`predict`; the kind in the notes).
pub const HB_PRED: u32 = 1 << 9;
/// Helped, bound to its stop line (the line taken as seen from the first
/// small step without R3).
pub const HB_LINE: u32 = 1 << 10;
/// Helped, bound to the block gap (`+0x174 == 0`, the gap held for the
/// step).
pub const HB_BLOCK: u32 = 1 << 11;
/// Bound and moving, left to the game for its own lane change (bits 12 /
/// 13; with `lane`: a change that began in this sub-step, a bad curve, a
/// step that may finish the change).
pub const HB_OWN_LANE: u32 = 1 << 12;
/// Left to the game: stop mode without a binding kind.
pub const HB_NOBIND: u32 = 1 << 13;
/// Left to the game: another exclusion of `select()` (the mask, `k = 1`,
/// `noline`, `redline`; which one in the notes).
pub const HB_EXCL: u32 = 1 << 14;
/// The hand-off was the game's snap (`v_move <= 0.5` with bit 0).
pub const HB_SNAP: u32 = 1 << 15;
/// The hand-off was the deferred wait bit (line `d < 0.5`) or the stuck
/// stop line (`d >= 0.5`).
pub const HB_DEFER: u32 = 1 << 16;
/// A start from a stand that the standing start did not make (the game's
/// coarse step started the car; the reason in the notes).
pub const HB_GAME_START: u32 = 1 << 17;
/// §36.49 `lane`: helped or started in its own lane change.
pub const HB_RULE_LANE: u32 = 1 << 18;
/// §36.49 `lanelead`: helped or started on a changing leader's frame `ds`.
pub const HB_RULE_LANELEAD: u32 = 1 << 19;
/// §36.49 `startpredict`: started on a predicted leader.
pub const HB_RULE_STARTPRED: u32 = 1 << 20;
/// A speed at R1 that is neither `±0` nor above 0 (negative or NaN), or a
/// free car whose coarse step is not finite.
pub const HB_ODD: u32 = 1 << 21;
/// Main bits.
pub const BITS: usize = 22;
/// Their names, in bit order.
pub const BIT_NAMES: [&str; BITS] = [
    "known",
    "start",
    "free const",
    "free accel (ahead)",
    "free brake",
    "wall stale/not stepped",
    "wall lane change",
    "wall none/not ahead",
    "wall prediction refused",
    "predicted",
    "stop line",
    "block gap",
    "own lane change left",
    "no binding kind left",
    "excluded left",
    "game snap",
    "deferred wait/stuck line",
    "game start",
    "rule lane",
    "rule lanelead",
    "rule startpredict",
    "odd speed",
];
/// The clean bits: [`HB_KNOWN`], [`HB_START`], [`HB_FREE`].
pub const CLEAN: u32 = HB_KNOWN | HB_START | HB_FREE;
/// The bit that puts the car ahead of the fine step ([`HB_ACCEL`]).
pub const AHEAD: u32 = HB_ACCEL;

// ---------------------------------------------------------------------------
// The notes (detail of a bit, or of the approach).

/// The predicted leader was a coarse link mover.
pub const HN_PRED_LINK: u32 = 1 << 0;
/// A box mover.
pub const HN_PRED_BOX: u32 = 1 << 1;
/// The bound of a leader the helper will help later.
pub const HN_PRED_BOUND: u32 = 1 << 2;
/// A box leader clamped at its curve end inside the step.
pub const HN_PRED_CLAMP: u32 = 1 << 3;
/// Game start, its last standing R1's reason: own lane change (the
/// exclusion, or `lane`'s refusal).
pub const HN_R_OWN_LANE: u32 = 1 << 4;
/// Leader in a lane change.
pub const HN_R_LEAD_LANE: u32 = 1 << 5;
/// Leader row stale, missing or not stepped.
pub const HN_R_STALE: u32 = 1 << 6;
/// Foreign row (leg, lane, `k`).
pub const HN_R_FOREIGN: u32 = 1 << 7;
/// Held by the standing start (leader did not move, moved too little, the
/// tie): the fine step would not have started it in that sub-step.
pub const HN_R_HELD: u32 = 1 << 8;
/// Not a standing follower (bits 0 and 2 not both set: released by A, a
/// stop-line car, a free standing car).
pub const HN_R_NOT_FOLLOWER: u32 = 1 << 9;
/// The standing start off or in `count`.
pub const HN_R_START_OFF: u32 = 1 << 10;
/// Any other refusal (another exclusion, stuck timer, `k = 1`, bad entry,
/// no leader, snap).
pub const HN_R_OTHER: u32 = 1 << 11;
/// The stand that began this history ended an approach with the game's
/// snap ([`HB_SNAP`]).
pub const HN_STOOD_SNAP: u32 = 1 << 12;
/// ... with the deferred wait bit or the stuck line ([`HB_DEFER`]).
pub const HN_STOOD_DEFER: u32 = 1 << 13;
/// A helped leader-bound step with a blocked stop line set (`+0x188`,
/// taken as seen from the first small step without R3).
pub const HN_LEAD_LINE: u32 = 1 << 14;
/// A helped step with no hold from a helped previous step (its first
/// small step's bit-2 hold unknown).
pub const HN_HOLD_NONE: u32 = 1 << 15;
/// The history began at a crossing in a box (flag bit 10 at the crossing).
pub const HN_FROM_BOX: u32 = 1 << 16;
/// Excluded by the selection mask (moving, bit 0 set).
pub const HN_EX_MASK: u32 = 1 << 17;
/// Excluded: `k = 1`.
pub const HN_EX_K1: u32 = 1 << 18;
/// Excluded: `noline`.
pub const HN_EX_NOLINE: u32 = 1 << 19;
/// §36.52 Excluded: `redline` (line-bound, not marked red in this
/// sub-step: left to the game's coarse step).
pub const HN_EX_REDLINE: u32 = 1 << 20;
/// §36.56 A line-bound car released by `unblock` (its B\* flips in the
/// step: the line dropped from the small step after, B\* followed).
pub const HN_UNBLOCK: u32 = 1 << 21;
/// §36.57 A car with a stop line rolled by `rollhold` (it ends the step
/// moving, with room to stop at the line in the next one).
pub const HN_ROLLHOLD: u32 = 1 << 22;
/// §36.60 A helped car bound to its arrival stop (bit 18, the rule
/// `arrive`; its rest is the game's snap, [`HB_SNAP`]).
pub const HN_ARRIVE: u32 = 1 << 23;
/// Notes.
pub const NOTES: usize = 24;
/// Their names.
pub const NOTE_NAMES: [&str; NOTES] = [
    "predicted: coarse link mover",
    "predicted: box mover",
    "predicted: bound",
    "predicted: box leader clamped",
    "game start after: own lane change",
    "game start after: leader lane change",
    "game start after: stale row",
    "game start after: foreign row",
    "game start after: held",
    "game start after: not a standing follower",
    "game start after: start off/count",
    "game start after: other",
    "began after a snap",
    "began after a deferred wait/stuck line",
    "leader-bound with a line set",
    "no hold",
    "began at a box crossing",
    "excluded: mask",
    "excluded: k = 1",
    "excluded: noline",
    "excluded: redline (not red)",
    "stop line: released by unblock",
    "stop line: rolled by rollhold",
    "helped: arrival stop (arrive)",
];
/// The main bit each note details (0: none).
pub const NOTE_PARENT: [u32; NOTES] = [
    HB_PRED,
    HB_PRED,
    HB_PRED,
    HB_PRED,
    HB_GAME_START,
    HB_GAME_START,
    HB_GAME_START,
    HB_GAME_START,
    HB_GAME_START,
    HB_GAME_START,
    HB_GAME_START,
    HB_GAME_START,
    0,
    0,
    0,
    0,
    0,
    HB_EXCL,
    HB_EXCL,
    HB_EXCL,
    HB_EXCL,
    HB_LINE,
    HB_LINE,
    0,
];
/// Every note bit.
pub const NOTE_MASK: u32 = (1 << NOTES) - 1;
/// The notes of the reason of a game start.
pub const REASONS: u32 = 0xFF << 4;

/// The note of a standing start's refusal.
#[must_use]
pub const fn reason_of(w: StartWhy) -> u32 {
    match w {
        StartWhy::Missing | StartWhy::Stale | StartWhy::NotStepped => HN_R_STALE,
        StartWhy::Foreign => HN_R_FOREIGN,
        StartWhy::LeaderLane => HN_R_LEAD_LANE,
        StartWhy::NoMove | StartWhy::Tie | StartWhy::Little => HN_R_HELD,
        StartWhy::Stuck | StartWhy::K1 | StartWhy::Bad | StartWhy::NoLeader | StartWhy::Snap => {
            HN_R_OTHER
        }
    }
}

/// The bit of a helped leader-bound car's leader reason (`lanelead`: the
/// motion came through the rule, [`HB_RULE_LANELEAD`] is set instead of
/// [`HB_KNOWN`]).
#[must_use]
pub const fn lead_bit(why: LeadWhy, lanelead: bool) -> u32 {
    match why {
        LeadWhy::Known if lanelead => HB_RULE_LANELEAD,
        LeadWhy::Known => HB_KNOWN,
        LeadWhy::NotStepped | LeadWhy::Stale => HB_WALL_STALE,
        LeadWhy::LaneChange => HB_WALL_LANE,
        LeadWhy::None | LeadWhy::NotAhead | LeadWhy::Retired => HB_WALL_OTHER,
        LeadWhy::PredWall => HB_WALL_PRED,
        LeadWhy::PredLink | LeadWhy::PredBox | LeadWhy::PredBound => HB_PRED,
    }
}

/// The bit of a binding other than the leader.
#[must_use]
pub const fn bind_bit(b: Bind) -> u32 {
    match b {
        Bind::Leader => 0,
        Bind::Line => HB_LINE,
        Bind::Block => HB_BLOCK,
        // §36.60: the note [`HN_ARRIVE`] (no main bit: the small steps are
        // the fine step's; the rest is [`HB_SNAP`]).
        Bind::Arrive => 0,
    }
}

/// The bit of a hand-off kind (0: exact).
#[must_use]
pub const fn kind_bit(k: Kind) -> u32 {
    match k {
        Kind::GameSnaps => HB_SNAP,
        Kind::DeferredWait | Kind::StuckLine => HB_DEFER,
        Kind::Moving | Kind::Released | Kind::Stopped => 0,
    }
}

// ---------------------------------------------------------------------------
// The sink R1 writes into: nothing without the history (`()`, every call
// compiled away), the bits of this sub-step with it ([`Acc`]).

/// What R1 decided for one car in one sub-step.
pub trait Sink {
    /// `true` for [`Acc`]: guards the reads only the history needs.
    const ON: bool;
    /// ORs main bits.
    fn bit(&mut self, b: u32);
    /// ORs notes.
    fn note(&mut self, n: u32);
    /// A standing car not started by the standing start: the reason note.
    fn reason(&mut self, n: u32);
    /// The standing start started the car (its hand-off written).
    fn started(&mut self);
}

impl Sink for () {
    const ON: bool = false;
    #[inline(always)]
    fn bit(&mut self, _: u32) {}
    #[inline(always)]
    fn note(&mut self, _: u32) {}
    #[inline(always)]
    fn reason(&mut self, _: u32) {}
    #[inline(always)]
    fn started(&mut self) {}
}

/// The bits of one sub-step.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Acc {
    /// Main bits.
    pub bits: u32,
    /// Notes.
    pub notes: u32,
    /// The reason note of a standing car not started (0: none given).
    pub reason: u32,
    /// Started by the standing start.
    pub started: bool,
}

impl Sink for Acc {
    const ON: bool = true;
    fn bit(&mut self, b: u32) {
        self.bits |= b;
    }
    fn note(&mut self, n: u32) {
        self.notes |= n;
    }
    fn reason(&mut self, n: u32) {
        self.reason = n;
    }
    fn started(&mut self) {
        self.started = true;
    }
}

// ---------------------------------------------------------------------------
// Classes and groups.

/// Classes of the headway on the frame clock: frames between the two
/// crossings for a headway below 120 s (`0-1`, `2`, `3`, `4-5`, `6-8`,
/// `9+`), and `>= 120 s`.
pub const CLASSES: usize = 7;
/// Their names.
pub const CLASS_NAMES: [&str; CLASSES] = ["0-1", "2", "3", "4-5", "6-8", "9+", ">=120s"];

/// The class of a headway of `df` stamps on the frame clock spanning `nf`
/// frames (the frame line's classes, folded: `0` with `1`, `16+` below
/// 120 s with `9-15`).
#[must_use]
pub const fn class_of(df: u32, nf: u32) -> usize {
    if df >= WIDE_LIMIT {
        return CLASSES - 1;
    }
    match nf {
        0 | 1 => 0,
        2 => 1,
        3 => 2,
        4 | 5 => 3,
        6..=8 => 4,
        _ => 5,
    }
}

/// History groups: no history, clean, ahead only, one miss, several.
pub const GROUPS: usize = 5;
/// Their names.
pub const GROUP_NAMES: [&str; GROUPS] =
    ["no history", "clean", "ahead only", "one miss", "several"];
/// No row, a row of another car, or no R1 since the reset.
pub const G_NONE: usize = 0;
/// Only clean bits (or none).
pub const G_CLEAN: usize = 1;
/// Clean bits and [`HB_ACCEL`].
pub const G_AHEAD: usize = 2;
/// Exactly one miss bit (any bit but the clean ones and [`HB_ACCEL`]).
pub const G_ONE: usize = 3;
/// More than one miss bit.
pub const G_SEVERAL: usize = 4;

/// The group of a word (of a row with at least one R1 since its reset).
#[must_use]
pub const fn group_of(w: u32) -> usize {
    let nonclean = w & !CLEAN;
    if nonclean == 0 {
        G_CLEAN
    } else if nonclean == AHEAD {
        G_AHEAD
    } else if (nonclean & !AHEAD).count_ones() == 1 {
        G_ONE
    } else {
        G_SEVERAL
    }
}

// ---------------------------------------------------------------------------
// Cells.

/// Per class: crossings by group ([`GROUPS`]).
pub const K_N: usize = 0;
/// Per class and group: the history began with a start ([`HB_START`] or
/// [`HB_GAME_START`]).
pub const K_START: usize = K_N + GROUPS;
/// Per class and group: the delay record says the follower kept moving
/// since the leader crossed (`SC13_DELAY_COUNT`; 0 without it).
pub const K_KEPT: usize = K_START + GROUPS;
/// ... stood at some sub-step since the leader crossed.
pub const K_STOOD: usize = K_KEPT + GROUPS;
/// Per class and group: the sum of the car sub-steps since the reset.
pub const K_SUB: usize = K_STOOD + GROUPS;
/// ... and of those bound and moving (`v > 0` and bit 0 at R1).
pub const K_BM: usize = K_SUB + GROUPS;
/// Per class and main bit: crossings with the bit.
pub const K_WITH: usize = K_BM + GROUPS;
/// ... with the bit and no other bit than the clean ones.
pub const K_ONLY: usize = K_WITH + BITS;
/// Per class and note: crossings with the note.
pub const K_NWITH: usize = K_ONLY + BITS;
/// ... with the note and no other bit than the clean ones and the note's
/// parent ([`NOTE_PARENT`]).
pub const K_NONLY: usize = K_NWITH + NOTES;
/// Cells per class.
pub const PER_CLASS: usize = K_NONLY + NOTES;
/// Crossings with a headway read.
pub const X_READ: usize = CLASSES * PER_CLASS;
/// Crossings without a headway (first on the key, same car, in a box,
/// beyond the table): the row is only cleared.
pub const X_NOHW: usize = X_READ + 1;
/// Of all crossings, those in a box (flag bit 10).
pub const X_BOX: usize = X_NOHW + 1;
/// A game start completed at the crossing (the car stood at its last R1).
pub const X_PEND: usize = X_BOX + 1;
/// R1 calls recorded.
pub const X_STEPS: usize = X_PEND + 1;
/// R1 calls without a row (a bad entry or `transIdx` beyond the table).
pub const X_NOROW: usize = X_STEPS + 1;
/// Rows taken over by another agent (started clear).
pub const X_TAKEOVER: usize = X_NOROW + 1;
/// Cells.
pub const HCELLS: usize = X_TAKEOVER + 1;

/// Row words.
pub const HW_AGENT: usize = 0;
/// The main bits.
pub const HW_WORD: usize = 1;
/// The notes.
pub const HW_NOTE: usize = 2;
/// Sub-steps since the reset (bits 0–15) and of them bound and moving
/// (bits 16–31), both saturating at 65,535.
pub const HW_COUNT: usize = 3;
/// [`PEND`] when the car stood at its last R1 without a start by the
/// standing start, with the reason note in bits 0–19; 0 otherwise.
pub const HW_PEND: usize = 4;
/// Words per row.
pub const HWORDS: usize = 5;
/// [`HW_PEND`]: stood at its last R1, not started by the helper.
pub const PEND: u32 = 1 << 31;

/// The per-car rows, the cells and the totals.
#[derive(Debug)]
pub struct History {
    /// Rows by `transIdx`.
    pub rows: [[AtomicU32; HWORDS]; MAX_IDX as usize],
    /// The frame's cells.
    pub cells: [AtomicU32; HCELLS],
    /// The totals.
    pub stats: [AtomicU64; HCELLS],
    /// Frames folded.
    pub frames: AtomicU64,
}

impl Default for History {
    fn default() -> Self {
        Self::new()
    }
}

impl History {
    /// Empty.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            rows: [const { [const { AtomicU32::new(0) }; HWORDS] }; MAX_IDX as usize],
            cells: [const { AtomicU32::new(0) }; HCELLS],
            stats: [const { AtomicU64::new(0) }; HCELLS],
            frames: AtomicU64::new(0),
        }
    }

    /// Clears the rows, the cells and the totals.
    pub fn clear(&self) {
        for w in self.rows.iter().flatten().chain(&self.cells) {
            w.store(0, Ordering::Relaxed);
        }
        self.reset_stats();
    }

    /// Clears the totals.
    pub fn reset_stats(&self) {
        for w in self.stats.iter().chain([&self.frames]) {
            w.store(0, Ordering::Relaxed);
        }
    }

    /// Adds `v` to a cell (saturating).
    pub fn add(&self, i: usize, v: u32) {
        if let Some(c) = self.cells.get(i) {
            c.store(
                c.load(Ordering::Relaxed).saturating_add(v),
                Ordering::Relaxed,
            );
        }
    }

    /// Adds 1.
    pub fn bump(&self, i: usize) {
        self.add(i, 1);
    }

    /// One cell of the frame.
    #[must_use]
    pub fn get(&self, i: usize) -> u32 {
        self.cells.get(i).map_or(0, |c| c.load(Ordering::Relaxed))
    }

    /// Folds the frame's cells into the totals. Never inlined; [`add64`]
    /// only.
    #[inline(never)]
    pub fn fold(&self) {
        add64(&self.frames, 1);
        for (d, c) in self.stats.iter().zip(&self.cells) {
            let v = c.swap(0, Ordering::AcqRel);
            if v != 0 {
                add64(d, u64::from(v));
            }
        }
    }

    /// The totals.
    #[must_use]
    pub fn snapshot(&self) -> HistSnapshot {
        let mut s = HistSnapshot::default();
        for (d, v) in s.cells.iter_mut().zip(&self.stats) {
            *d = v.load(Ordering::Relaxed);
        }
        s.frames = self.frames.load(Ordering::Relaxed);
        s
    }

    /// The words of row `ti` (`None` beyond the table).
    #[must_use]
    pub fn row(&self, ti: u32) -> Option<[u32; HWORDS]> {
        let r = self.rows.get(ti as usize)?;
        Some(core::array::from_fn(|i| r[i].load(Ordering::Relaxed)))
    }
}

/// A copy of the totals.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HistSnapshot {
    /// The cells.
    pub cells: [u64; HCELLS],
    /// Frames folded.
    pub frames: u64,
}

impl Default for HistSnapshot {
    fn default() -> Self {
        Self {
            cells: [0; HCELLS],
            frames: 0,
        }
    }
}

impl HistSnapshot {
    /// One cell.
    #[must_use]
    pub fn get(&self, i: usize) -> u64 {
        self.cells.get(i).copied().unwrap_or(0)
    }

    /// The cell `k` of class `c`.
    #[must_use]
    pub fn at(&self, c: usize, k: usize) -> u64 {
        self.get(c * PER_CLASS + k)
    }

    /// `self - base` (saturating).
    #[must_use]
    pub fn delta(&self, base: &Self) -> Self {
        let mut d = *self;
        for (x, b) in d.cells.iter_mut().zip(base.cells) {
            *x = x.saturating_sub(b);
        }
        d.frames = d.frames.saturating_sub(base.frames);
        d
    }

    /// Every cell at `v` (line-length tests).
    #[must_use]
    pub fn all(v: u64) -> Self {
        Self {
            cells: [v; HCELLS],
            frames: v,
        }
    }
}

// ---------------------------------------------------------------------------
// The setting.

/// Reads [`MICRO_HISTORY_ENV`] (`micro`: the parsed micro-step setting;
/// `headway`: `SC13_CROSSING_COUNT=1` and `SC13_CROSSING_HEADWAY=1`).
///
/// # Errors
/// Not `0` / `1`; `1` without the micro step at a small step; `1` without
/// the crossing headway.
pub fn from_env(
    get: impl Fn(&str) -> Option<String>,
    micro: &MicroConfig,
    headway: bool,
) -> Result<bool, MicroEnvError> {
    let raw = get(MICRO_HISTORY_ENV);
    let err = |problem| MicroEnvError {
        value: raw.clone().unwrap_or_default(),
        problem,
    };
    match raw.as_deref().map(str::trim) {
        None | Some("0") => Ok(false),
        Some("1") => {
            if micro.mode != MicroMode::On {
                return Err(err(MicroEnvProblem::HistoryNeedsOn));
            }
            if !headway {
                return Err(err(MicroEnvProblem::HistoryNeedsHeadway));
            }
            Ok(true)
        }
        Some(_) => Err(err(MicroEnvProblem::HistoryValue)),
    }
}

// ---------------------------------------------------------------------------
// R1 and the crossing.

impl Micro<'_> {
    /// R1 with the history on: the car of this R1 (the row R1 recorded,
    /// [`super::MicroState::last_ti`]) gets this sub-step's bits; `v_bits`
    /// and `flags` are the agent's at R1's entry.
    pub fn hist_step(&self, agent: u32, v_bits: u32, flags: u32, acc: &Acc) {
        let h = self.hist;
        let st = self.state;
        let ti = st.last_ti.load(Ordering::Relaxed);
        let Some(row) = h.rows.get(ti as usize).filter(|_| ti < MAX_IDX) else {
            h.bump(X_NOROW);
            st.hist_agent.store(0, Ordering::Relaxed);
            return;
        };
        h.bump(X_STEPS);
        let ld = |i: usize| row[i].load(Ordering::Relaxed);
        let owner = ld(HW_AGENT);
        if owner != agent {
            if owner != 0 {
                h.bump(X_TAKEOVER);
            }
            for w in row {
                w.store(0, Ordering::Relaxed);
            }
            row[HW_AGENT].store(agent, Ordering::Relaxed);
        }
        let (mut word, mut note, mut count, pend) =
            (ld(HW_WORD), ld(HW_NOTE), ld(HW_COUNT), ld(HW_PEND));
        let standing = v_bits & 0x7FFF_FFFF == 0;
        let mut pend_next = 0;
        if standing {
            // The stand: a new history. Its cause is kept across the
            // standing sub-steps (`pend`: it stood at its last R1 too).
            let carry = if pend != 0 {
                note & (HN_STOOD_SNAP | HN_STOOD_DEFER)
            } else {
                (if word & HB_SNAP != 0 {
                    HN_STOOD_SNAP
                } else {
                    0
                }) | if word & HB_DEFER != 0 {
                    HN_STOOD_DEFER
                } else {
                    0
                }
            };
            (word, note, count) = (0, carry, 0);
            if !acc.started {
                let r = if acc.reason & REASONS != 0 {
                    acc.reason & REASONS
                } else {
                    HN_R_OTHER
                };
                pend_next = PEND | r;
            }
        } else if pend != 0 {
            // It stood at its last R1, was not started there by the
            // helper, and moves now: the game started it.
            word |= HB_GAME_START;
            note |= pend & REASONS;
        }
        word |= acc.bits;
        note |= acc.notes & NOTE_MASK;
        let sub = (count & 0xFFFF).saturating_add(1).min(0xFFFF);
        let bm_now = crate::delay_count::positive(v_bits) && flags & f::BIT_STOP != 0;
        let bm = ((count >> 16) + u32::from(bm_now)).min(0xFFFF);
        row[HW_WORD].store(word, Ordering::Relaxed);
        row[HW_NOTE].store(note, Ordering::Relaxed);
        row[HW_COUNT].store(sub | bm << 16, Ordering::Relaxed);
        row[HW_PEND].store(pend_next, Ordering::Relaxed);
        st.hist_ti.store(ti, Ordering::Relaxed);
        st.hist_agent.store(agent, Ordering::Relaxed);
    }

    /// The crossing of `agent` (flags `flags` at the crossing) as the
    /// headway body saw it: `fw` its headway (`None`: first, same car, in
    /// a box, beyond the table), `stood(prev, now)` the delay record's
    /// stood split. Reads the car's history into the cells of the
    /// headway's class (with a headway), then clears the row. Nothing
    /// while the history or the micro step is off.
    pub fn hist_crossing(
        &self,
        agent: u32,
        flags: u32,
        fw: Option<Follow>,
        stood: &impl Fn(u32, u32) -> Option<bool>,
    ) {
        let st = self.state;
        if st.history.load(Ordering::Relaxed) == 0
            || st.mode.load(Ordering::Acquire) == super::MODE_OFF
        {
            return;
        }
        let h = self.hist;
        let ti = st.hist_ti.load(Ordering::Relaxed);
        let row = (agent != 0 && st.hist_agent.load(Ordering::Relaxed) == agent)
            .then(|| h.rows.get(ti as usize))
            .flatten()
            .filter(|r| r[HW_AGENT].load(Ordering::Relaxed) == agent);
        if let Some(r) = row {
            let pend = r[HW_PEND].load(Ordering::Relaxed);
            if pend != 0 {
                // Stood at its last R1 and crosses: the game started it.
                h.bump(X_PEND);
                let w = &r[HW_WORD];
                w.store(w.load(Ordering::Relaxed) | HB_GAME_START, Ordering::Relaxed);
                let n = &r[HW_NOTE];
                n.store(
                    n.load(Ordering::Relaxed) | (pend & REASONS),
                    Ordering::Relaxed,
                );
            }
        }
        if flags & IN_BOX != 0 {
            h.bump(X_BOX);
        }
        match fw {
            Some(x) => {
                h.bump(X_READ);
                let words = row.map(|r| {
                    (
                        r[HW_WORD].load(Ordering::Relaxed),
                        r[HW_NOTE].load(Ordering::Relaxed),
                        r[HW_COUNT].load(Ordering::Relaxed),
                    )
                });
                self.hist_read(class_of(x.df, x.nf), words, stood(x.prev_s, x.now_s));
            }
            None => h.bump(X_NOHW),
        }
        if let Some(r) = row {
            r[HW_WORD].store(0, Ordering::Relaxed);
            let from_box = if flags & IN_BOX != 0 { HN_FROM_BOX } else { 0 };
            r[HW_NOTE].store(from_box, Ordering::Relaxed);
            r[HW_COUNT].store(0, Ordering::Relaxed);
            r[HW_PEND].store(0, Ordering::Relaxed);
        }
    }

    /// One read into the cells of class `class`: `words` = (main bits,
    /// notes, counters) of the car's row, `None` = no history.
    fn hist_read(&self, class: usize, words: Option<(u32, u32, u32)>, stood: Option<bool>) {
        let h = self.hist;
        let base = class.min(CLASSES - 1) * PER_CLASS;
        let at = |k: usize| base + k;
        let Some((w, n, cnt)) = words.filter(|x| x.2 & 0xFFFF != 0) else {
            h.bump(at(K_N + G_NONE));
            return;
        };
        let g = group_of(w);
        h.bump(at(K_N + g));
        if w & (HB_START | HB_GAME_START) != 0 {
            h.bump(at(K_START + g));
        }
        match stood {
            Some(true) => h.bump(at(K_STOOD + g)),
            Some(false) => h.bump(at(K_KEPT + g)),
            None => {}
        }
        h.add(at(K_SUB + g), cnt & 0xFFFF);
        h.add(at(K_BM + g), cnt >> 16);
        let nonclean = w & !CLEAN;
        // "Alone" for a miss: the only MISS of the history (the clean bits
        // and the ahead bit may be beside it: nearly every follower has an
        // accelerating free step, so with the ahead bit counted a miss was
        // almost never alone). For a clean bit and for the ahead bit:
        // nothing else that is not clean.
        let misses = nonclean & !AHEAD;
        for b in 0..BITS {
            let bit = 1u32 << b;
            if w & bit != 0 {
                h.bump(at(K_WITH + b));
                let rest = if bit & (CLEAN | AHEAD) != 0 {
                    nonclean & !bit
                } else {
                    misses & !bit
                };
                if rest == 0 {
                    h.bump(at(K_ONLY + b));
                }
            }
        }
        for (i, p) in NOTE_PARENT.iter().enumerate() {
            if n & (1 << i) != 0 {
                h.bump(at(K_NWITH + i));
                let rest = if p & (CLEAN | AHEAD) != 0 || *p == 0 {
                    nonclean & !p
                } else {
                    misses & !p
                };
                if rest == 0 {
                    h.bump(at(K_NONLY + i));
                }
            }
        }
    }

    /// R1, a car the selection did not take (`Select::No`): standing but
    /// not a standing follower, an odd speed, excluded by the mask, or
    /// free (its coarse step from A's target and brake: constant,
    /// accelerating, braking). `done`: the §36.49 host-only rule `free`
    /// wrote the free small steps (exact).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn hist_no(
        m: &impl Mem,
        veh: u32,
        agent: u32,
        flags: u32,
        v_bits: u32,
        done: bool,
        sk: &mut impl Sink,
    ) {
        if v_bits & 0x7FFF_FFFF == 0 {
            sk.reason(HN_R_NOT_FOLLOWER);
            return;
        }
        if !crate::delay_count::positive(v_bits) {
            sk.bit(HB_ODD);
            return;
        }
        if flags & f::BIT_STOP != 0 {
            sk.bit(HB_EXCL);
            sk.note(HN_EX_MASK);
            return;
        }
        if done {
            sk.bit(HB_FREE);
            return;
        }
        let rf = |a: u32| f32::from_bits(m.rd(a));
        let v = f32::from_bits(v_bits);
        let v1 = super::predict::speed_update(
            v,
            rf(agent.wrapping_add(super::predict::p::TGT)),
            rf(agent.wrapping_add(super::predict::p::BRAKE)),
            rf(agent.wrapping_add(f::ACCEL)),
            rf(veh.wrapping_add(f::VEH_H)),
        );
        sk.bit(if !(v.is_finite() && v1.is_finite()) {
            HB_ODD
        } else if v1 > v {
            HB_ACCEL
        } else if v1 < v {
            HB_FREE_BRAKE
        } else {
            HB_FREE
        });
    }
}

// ---------------------------------------------------------------------------
// The lines.

/// The columns, as each line names them.
struct Cols;

impl core::fmt::Display for Cols {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("columns = frames between the two crossings on the frame clock")?;
        for (i, n) in CLASS_NAMES.iter().enumerate() {
            f.write_str(if i == 0 { " [" } else { " " })?;
            f.write_str(n)?;
        }
        f.write_str("]")
    }
}

/// `[a b c d e f g]` of cell `k` over the classes.
struct Row<'a>(&'a HistSnapshot, usize);

impl core::fmt::Display for Row<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        for c in 0..CLASSES {
            let sep = if c == 0 { "[" } else { " " };
            write!(f, "{sep}{}", self.0.at(c, self.1))?;
        }
        f.write_str("]")
    }
}

/// The body of the `micro_step history` lines: the table, rows = history
/// group, columns = the classes.
pub struct HistLine<'a>(pub &'a HistSnapshot);

impl core::fmt::Display for HistLine<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let s = self.0;
        write!(
            f,
            "crossings with a headway by the follower's history since it last stood or crossed (rows), {}:",
            Cols
        )?;
        for (g, n) in GROUP_NAMES.iter().enumerate() {
            let sep = if g == 0 { " " } else { "; " };
            write!(f, "{sep}{n} {}", Row(s, K_N + g))?;
        }
        write!(
            f,
            "; frames {}, read {}, crossings without a headway {} (in a box, all {}), game starts completed at the crossing {}, car sub-steps recorded {}, without a row {}, rows taken over {}",
            s.frames,
            s.get(X_READ),
            s.get(X_NOHW),
            s.get(X_BOX),
            s.get(X_PEND),
            s.get(X_STEPS),
            s.get(X_NOROW),
            s.get(X_TAKEOVER),
        )
    }
}

/// Which split of the groups a [`SplitLine`] shows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Split {
    /// Began with a start.
    Start,
    /// The delay record's kept moving / stood.
    Stood,
    /// The sums of the sub-steps and of the bound-and-moving sub-steps.
    Length,
}

/// The body of the `micro_step history start`, `... stood` and `...
/// length` lines.
pub struct SplitLine<'a>(pub &'a HistSnapshot, pub Split);

impl core::fmt::Display for SplitLine<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let s = self.0;
        let parts: [(&str, usize); 2] = match self.1 {
            Split::Start => [
                ("began with a start (start or game start)", K_START),
                ("", 0),
            ],
            Split::Stood => [
                (
                    "kept moving since the leader crossed (delay record)",
                    K_KEPT,
                ),
                ("stood since the leader crossed (delay record)", K_STOOD),
            ],
            Split::Length => [
                ("sum of car sub-steps since the reset", K_SUB),
                ("of them bound and moving", K_BM),
            ],
        };
        write!(f, "{}", Cols)?;
        for (name, k) in parts {
            if name.is_empty() {
                continue;
            }
            write!(f, "; {name}:")?;
            for (g, n) in GROUP_NAMES.iter().enumerate().skip(G_CLEAN) {
                let sep = if g == G_CLEAN { " " } else { ", " };
                write!(f, "{sep}{n} {}", Row(s, k + g))?;
            }
        }
        Ok(())
    }
}

/// Entries of the bits lines: the main bits, then the notes.
pub const ENTRIES: usize = BITS + NOTES;
/// Entries per bits line.
pub const PER_LINE: usize = 4;
/// Bits lines.
pub const BIT_LINES: usize = ENTRIES.div_ceil(PER_LINE);

/// The body of the `micro_step history bits N` lines (`N` = 1 ..
/// [`BIT_LINES`]): per bit (then per note), the crossings with it and
/// with it alone: for a miss, the only miss of the history (clean and
/// ahead bits may be beside it); for a clean or the ahead bit, nothing
/// else that is not clean (a note: its parent bit takes the bit's place).
pub struct BitsLine<'a>(pub &'a HistSnapshot, pub usize);

impl core::fmt::Display for BitsLine<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let s = self.0;
        write!(
            f,
            "with / alone (a miss: the only miss; clean and ahead bits may be beside it), {}",
            Cols
        )?;
        let entries = BIT_NAMES
            .iter()
            .enumerate()
            .map(|(b, n)| (n, K_WITH + b, K_ONLY + b))
            .chain(
                NOTE_NAMES
                    .iter()
                    .enumerate()
                    .map(|(i, n)| (n, K_NWITH + i, K_NONLY + i)),
            );
        for (name, with, only) in entries.skip(self.1 * PER_LINE).take(PER_LINE) {
            write!(f, "; {name} {} / {}", Row(s, with), Row(s, only))?;
        }
        Ok(())
    }
}

/// The install line (no allocation).
pub struct HistInstallLine;

impl core::fmt::Display for HistInstallLine {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "count only (changes nothing); per car (transIdx, owner = the agent) a history word: at 0x733ada after the helper's decision the bits of what it did with the car in this car sub-step; cleared when [A+0x15c] is +-0 at R1's entry (the bits of that sub-step then ORed in) and after each crossing; read at a crossing with a headway (0x71f7f0, SC13_CROSSING_HEADWAY) by the frame-clock class (frames between: 0-1, 2, 3, 4-5, 6-8, 9+ below 120 s; >=120 s) and the group (no history, clean = only {}, {}, {}; ahead only = also {}; one miss; several); {BITS} bits, {NOTES} notes",
            BIT_NAMES[0], BIT_NAMES[1], BIT_NAMES[2], BIT_NAMES[3]
        )
    }
}
