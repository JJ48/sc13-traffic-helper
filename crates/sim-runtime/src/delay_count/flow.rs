//! §36.47 the flow measurements of the delay count (`SC13_DELAY_COUNT=1`),
//! all in GAME TIME on the instrument's clock (stamps of 2^-16 `dt`; 1 `dt`
//! = 120 game s) and all at sites the instrument already hooks. Count only.
//!
//! - **B. Cars per green** per lane key `(link, dir, lane)` (the §36.34
//!   headway key): a green starts at a green release (`0x733f53`, its own
//!   arguments give the key) of a car the speed update `0x733ada` saw
//!   with the signal wait bit 7 (it stood at a red); each crossing of the
//!   key (`0x73478f`, with `SC13_CROSSING_COUNT=1`) while the green is open
//!   is car `n` of it; the green ends when a car of the key newly shows
//!   bit 7 at `0x733ada` (cleared or not by that car's first stand on the
//!   link), at the next green start, or after [`GREEN_LIMIT`].
//! - **D. Gate episodes** per car: a run of car sub-steps (serials at most
//!   1 apart) in which a test refused the car: exitClear `0x72bd10` at its
//!   four callers, the gate `0x72f9c0` at C's merge `0x733cf5`, and A's
//!   gate as `0x733ada` sees it (a standing bit-9 car in stop mode alone
//!   with gap 0, Q16 §1.1 row 2). Its length in game time and sub-steps,
//!   by first cause, by first site, standing or moving at its start; and
//!   per crossing (box entry) the game time from the last refusal.
//! - **C. The discharge timeline** at a crossing with a headway (§36.34,
//!   `SC13_CROSSING_HEADWAY=1`): a follower that stood since its leader
//!   crossed gets the headway split at its last stand: leader's crossing →
//!   stand start → release (or its leader's first move) → own first move
//!   → crossing; per headway class on the frame clock and release kind.
//! - **A. Time by state**: at `0x733ada` (every car of the link and box
//!   passes, once per car sub-step: the body, or the lean path's small
//!   body [`Delay::on_lean`]) the sub-step's `h` goes to one state cell of
//!   the car ([`state_of`]), with the car-step count; an overlay for the
//!   lane-change bits 12 / 13 and the lane changes started.
//!
//! Storage: a per-key table of four words ([`GreenTable`], 4 MiB of
//! `.bss`) and the words `R_X_*` of the per-car record.
//!
//! Everything here is portable and allocation-free.

use core::sync::atomic::{AtomicU8, AtomicU32, AtomicU64, Ordering};

use super::{BIT_BOX, Delay, FACTS, MeanS, Path, R_AGENT, Rec, before, plausible};
use crate::car_step::add64;
use crate::crossing::headway::{STAMP_PER_DT, TABLE_KEYS, key};

// ---------------------------------------------------------------------------
// Facts.

/// Agent `+0x1d2`: the lane byte (signed; the crossing call's `lane`
/// argument is read from it, §36.23 [V]).
pub const AGENT_LANE: u32 = 0x1d2;
/// Flag bit 7: the signal wait bit [V].
pub const BIT_SIGNAL: u32 = 1 << 7;
/// Flag bits 17 and 22: on a curve / lot path (not on a lane).
pub const BIT_LOT: u32 = (1 << 17) | (1 << 22);
/// C's frame at `0x733ada` (Q16 §4.2 [V]): `link` at the stub's entry
/// `[esp+0x78]`, `dir` at `[esp+0x7c]`.
pub const STACK_LINK: u32 = 0x78;
/// See [`STACK_LINK`].
pub const STACK_DIR: u32 = 0x7c;

/// Agent `+0x174`: the gap A chose for the binding (Q16 §4.2 [V]).
pub const AGENT_GAP: u32 = 0x174;
/// D: the flag bits of A's gate test: stop mode, leader, line, the wait
/// bits 5..8, released, in a box, reservation / arrival 18..20, lot paths.
pub const GATE_MASK: u32 = 0x1 | 0x4 | 0x10 | 0x1e0 | 0x200 | BIT_BOX | 0x1c_0000 | BIT_LOT;
/// D: A's gate: stop mode and released, nothing else of [`GATE_MASK`].
pub const GATE_WANT: u32 = 0x1 | 0x200;

/// A green still open this long after its start is closed as `limit`
/// (8 `dt` = 960 game s: the longest green is 5.25 `dt`).
pub const GREEN_LIMIT: u32 = 8 * STAMP_PER_DT as u32;

/// What the speed-update stub knows besides the agent and the entry: C's
/// `link` and `dir` and the `rec` argument (`u32::MAX` / `0` = unknown).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MoveAt {
    /// C's `link` (`[esp+0x78]` at the stub's entry).
    pub link: u32,
    /// C's `dir` (`[esp+0x7c]`).
    pub dir: u32,
    /// The second argument of `0x71db30` (`rec`).
    pub rec: u32,
}

impl MoveAt {
    /// Nothing known (the host tests' `on_move`).
    pub const UNKNOWN: Self = Self {
        link: u32::MAX,
        dir: u32::MAX,
        rec: 0,
    };
}

// ---------------------------------------------------------------------------
// The per-car words (in [`super::Rec`], after the §36.41 words).

/// The flags at the last body visit.
pub const R_X_FLAGS: usize = 19;
/// `1` while the car shows bit 7 at the speed update since its last move.
pub const R_X_W7: usize = 20;
/// The serial of the car's first standing sub-step on this link (`0` =
/// none since the last box entry).
pub const R_X_Q: usize = 21;
/// The key + 1 the car is counted standing on (`0` = none).
pub const R_X_SKEY: usize = 22;
/// D: the serial of the open gate episode's first refused sub-step (`0` =
/// none).
pub const R_G_FIRST: usize = 23;
/// D: its stamp at the start of that sub-step.
pub const R_G_T0: usize = 24;
/// D: the serial of the car's last refused sub-step.
pub const R_G_LAST: usize = 25;
/// D: its stamp (end of that sub-step; kept after the episode closes,
/// until the car crosses).
pub const R_G_LAST_T: usize = 26;
/// D: the open episode's first cause, `| site << 4 | standing << 8`.
pub const R_G_INFO: usize = 27;
/// D: episodes on this link (since the last box entry).
pub const R_G_EPS: usize = 28;
/// C: the stamp at the start of the car's last stand (the start of its
/// first standing sub-step).
pub const R_X_STAND_T: usize = 29;
/// C: the stamp at the start of the sub-step of the car's last first move.
pub const R_X_MOVE_T: usize = 30;
/// C: the last release: its stamp and kind + 1 (`0` = none; never swept,
/// consumed by the first move).
pub const R_X_REL_T: usize = 31;
/// See [`R_X_REL_T`].
pub const R_X_REL_K: usize = 32;
/// C: the last stand's release (or its leader's first move): the stamp,
/// and the group + 1 ([`TGROUPS`]; `0` = the stand has no first move yet).
pub const R_X_R_T: usize = 33;
/// See [`R_X_R_T`].
pub const R_X_R_K: usize = 34;
/// Words used by the flow measurements (the record's length).
pub const R_X_END: usize = 35;

// ---------------------------------------------------------------------------
// The per-key table.

/// Per lane key: the open green's serial (`0` = none), its start stamp,
/// cars through (low 16 bits) and the standing queue at its start (high
/// 16), and the cars standing on the key now.
#[derive(Debug)]
pub struct GreenTable {
    serial: [AtomicU32; TABLE_KEYS],
    t: [AtomicU32; TABLE_KEYS],
    nq: [AtomicU32; TABLE_KEYS],
    stand: [AtomicU32; TABLE_KEYS],
}

impl Default for GreenTable {
    fn default() -> Self {
        Self::new()
    }
}

fn ld(w: &[AtomicU32], i: usize) -> u32 {
    w.get(i).map_or(0, |x| x.load(Ordering::Relaxed))
}

fn st(w: &[AtomicU32], i: usize, v: u32) {
    if let Some(x) = w.get(i) {
        x.store(v, Ordering::Relaxed);
    }
}

impl GreenTable {
    /// Every key empty.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            serial: [const { AtomicU32::new(0) }; TABLE_KEYS],
            t: [const { AtomicU32::new(0) }; TABLE_KEYS],
            nq: [const { AtomicU32::new(0) }; TABLE_KEYS],
            stand: [const { AtomicU32::new(0) }; TABLE_KEYS],
        }
    }

    /// Empties every key.
    pub fn clear(&self) {
        for w in self
            .serial
            .iter()
            .chain(&self.t)
            .chain(&self.nq)
            .chain(&self.stand)
        {
            w.store(0, Ordering::Relaxed);
        }
    }

    /// The cars standing on key `k` now.
    #[must_use]
    pub fn standing(&self, k: usize) -> u32 {
        ld(&self.stand, k)
    }

    /// The serial of the open green of `k` (`0` = none).
    #[must_use]
    pub fn open_serial(&self, k: usize) -> u32 {
        ld(&self.serial, k)
    }

    /// (cars through, queue at the start) of the open green of `k`.
    #[must_use]
    pub fn through(&self, k: usize) -> (u32, u32) {
        let w = ld(&self.nq, k);
        (w & 0xffff, w >> 16)
    }
}

// ---------------------------------------------------------------------------
// Cells.

/// B: green starts (a green release of a car seen with bit 7).
pub const G_STARTS: usize = 0;
/// B: green releases of a car never seen with bit 7 at the speed update
/// (it took bit 7 and was released in the same pass C: the light was
/// already green): not a start.
pub const G_RUNNING: usize = 1;
/// B: green releases not keyed (beyond the table, no record).
pub const G_NOKEY: usize = 2;
/// B: green ends per kind ([`GENDS`]).
pub const G_END: usize = 3;
/// Green end kinds: a wait bit with a car of the queue at the start still
/// waiting (not cleared), a wait bit of a car that came later (cleared),
/// the next green start, the limit.
pub const GENDS: usize = 4;
/// End: wait bit, not cleared.
pub const GE_NOT_CLEARED: usize = 0;
/// End: wait bit, cleared.
pub const GE_CLEARED: usize = 1;
/// End: the next green start.
pub const GE_NEXT: usize = 2;
/// End: [`GREEN_LIMIT`].
pub const GE_LIMIT: usize = 3;
/// Their names.
pub const GEND_NAMES: [&str; GENDS] = [
    "wait bit, not cleared",
    "wait bit, cleared",
    "next green",
    "limit",
];
/// Bins of a count `0..=15`, `16+`.
pub const NBINS: usize = 17;
/// B: cars through per ended green ([`NBINS`]).
pub const G_THRU: usize = G_END + GENDS;
/// Their sum.
pub const G_THRU_SUM: usize = G_THRU + NBINS;
/// B: cars through per not-cleared green ([`NBINS`]): the lane's capacity
/// per green.
pub const G_THRU_NC: usize = G_THRU_SUM + 1;
/// Their sum.
pub const G_THRU_NC_SUM: usize = G_THRU_NC + NBINS;
/// B: the green's length (start to end event) per ended green
/// ([`GLEN_BINS`]).
pub const G_LEN: usize = G_THRU_NC_SUM + 1;
/// Length bins (game s, `[lo, hi)`).
pub const GLEN_EDGES_S: [u64; 9] = [30, 60, 90, 120, 180, 240, 360, 480, 720];
/// Number of length bins.
pub const GLEN_BINS: usize = 10;
/// Their names.
pub const GLEN_NAMES: [&str; GLEN_BINS] = [
    "<30", "30-60", "60-90", "90-120", "120-180", "180-240", "240-360", "360-480", "480-720",
    ">=720",
];
/// Their sum (stamps).
pub const G_LEN_SUM: usize = G_LEN + GLEN_BINS;
/// The sum over the not-cleared greens (stamps).
pub const G_LEN_NC_SUM: usize = G_LEN_SUM + 1;
/// The n-th car of a green: `1..=12`, `13+`.
pub const NTH: usize = 13;
/// B: crossings as car `n` of a green ([`NTH`]).
pub const G_NTH: usize = G_LEN_NC_SUM + 1;
/// Their game time from the green's start (stamps).
pub const G_NTH_T: usize = G_NTH + NTH;
/// B: keyed crossings in an open green.
pub const G_CROSS_IN: usize = G_NTH_T + NTH;
/// B: keyed crossings with no open green.
pub const G_CROSS_OUT: usize = G_CROSS_IN + 1;
/// B: crossings of a car in a box (bit 10): not keyed.
pub const G_CROSS_BOX: usize = G_CROSS_OUT + 1;
/// B: crossings beyond the table.
pub const G_CROSS_BEYOND: usize = G_CROSS_BOX + 1;
/// B: the standing queue of the key at a green start ([`NBINS`]).
pub const G_QUEUE: usize = G_CROSS_BEYOND + 1;
/// Its sum.
pub const G_QUEUE_SUM: usize = G_QUEUE + NBINS;
/// B: bit 7 newly seen at the speed update on a key.
pub const G_W7: usize = G_QUEUE_SUM + 1;
/// Of them with no open green on the key.
pub const G_W7_NONE: usize = G_W7 + 1;
/// B: standing counts dropped by the sweep (a standing car not seen for
/// [`super::STALE_AFTER`] sub-steps) or a record taken over.
pub const G_STAND_LOST: usize = G_W7_NONE + 1;
/// B: green releases already past the line (path box): car 1 at time 0.
pub const G_BOX_PATH: usize = G_STAND_LOST + 1;
/// B: the speed update of a car standing with C's `link` / `dir` unknown
/// or beyond the table (not keyed).
pub const G_STAND_NOKEY: usize = G_BOX_PATH + 1;
/// End of the B cells.
pub const B_END: usize = G_STAND_NOKEY + 1;

/// D: first causes: a box car of another approach on our exit lane bound
/// for our exit link (exitClear's box loop), short exit room (exitClear,
/// no block), the gate `0x72f9c0` at C's merge refused with its exitClear
/// clear (turn intents or the merge search), A's gate seen at `0x733ada`
/// with no exitClear refusal in the sub-step (turn intents or the merge
/// search at A).
pub const GCAUSES: usize = 4;
/// Cause: box block.
pub const GC_BLOCK: u32 = 0;
/// Cause: exit room.
pub const GC_ROOM: u32 = 1;
/// Cause: the turn / merge test at C's merge.
pub const GC_TURN: u32 = 2;
/// Cause: A's gate.
pub const GC_GATE_A: u32 = 3;
/// Their names.
pub const GCAUSE_NAMES: [&str; GCAUSES] = [
    "box block",
    "exit room",
    "turn/merge test (C merge 0x733cf5, exitClear clear)",
    "A's gate (0x733ada: bit 9, stop mode alone, gap 0; no exitClear refusal)",
];
/// D: sites: the four exitClear rows of §36.41 item 3, C's merge
/// `0x733cf5`, A's gate seen at `0x733ada`.
pub const GSITES: usize = 7;
/// Site: C's merge call `0x733cf5`.
pub const GS_MERGE: u32 = 5;
/// Site: A's gate at `0x733ada`.
pub const GS_GATE_A: u32 = 6;
/// Their names.
pub const GSITE_NAMES: [&str; GSITES] = [
    "pre-pass 0x730051",
    "turn test (pre-pass or A) 0x72f9e1",
    "turn test (C merge) 0x72f9e1",
    "all-way 0x733f0a",
    "two-way stop 0x733f9b",
    "C merge 0x733cf5",
    "A's gate at 0x733ada",
];
/// Episode time bins (game s, `[lo, hi)`).
pub const ETIME_EDGES_S: [u64; 7] = [2, 5, 10, 20, 40, 80, 160];
/// Number of episode time bins.
pub const ETIME_BINS: usize = 8;
/// Their names.
pub const ETIME_NAMES: [&str; ETIME_BINS] = [
    "<2", "2-5", "5-10", "10-20", "20-40", "40-80", "80-160", ">=160",
];
/// Episode sub-step bins.
pub const ESTEP_BINS: usize = 5;
/// Their names.
pub const ESTEP_NAMES: [&str; ESTEP_BINS] = ["1", "2", "3", "4-8", "9+"];

/// The bin of an episode of `n >= 1` car sub-steps.
#[must_use]
pub const fn estep_bin(n: u32) -> usize {
    match n {
        0 | 1 => 0,
        2 => 1,
        3 => 2,
        4..=8 => 3,
        _ => 4,
    }
}

/// D: per cause: episodes, [`ETIME_BINS`], [`ESTEP_BINS`], the time sum
/// (stamps), the sub-step sum ([`DC_CELLS`] cells per cause).
pub const D_CAUSE: usize = B_END;
/// Cells per cause.
pub const DC_CELLS: usize = 1 + ETIME_BINS + ESTEP_BINS + 2;
/// D: per first site: episodes, time sum, of them standing at the start.
pub const D_SITE: usize = D_CAUSE + GCAUSES * DC_CELLS;
/// D: by the car at the start (standing, moving): episodes, time sum,
/// sub-step sum, [`ETIME_BINS`] ([`DS_CELLS`] each).
pub const D_START: usize = D_SITE + GSITES * 3;
/// Cells per start state.
pub const DS_CELLS: usize = 3 + ETIME_BINS;
/// D: ends: admitted (a sub-step without a refusal followed), crossed
/// right after a refusal, lost (record taken over).
pub const D_END: usize = D_START + 2 * DS_CELLS;
/// D end names.
pub const DEND_NAMES: [&str; 3] = ["admitted", "crossed", "lost"];
/// D: refused tests per site (calls, not episodes).
pub const D_REFUSED: usize = D_END + 3;
/// D: refusals without a record: implausible pointer or `transIdx` beyond
/// the table; the record holds another car.
pub const D_NOREC: usize = D_REFUSED + GSITES;
/// D: crossings (box entries not chained, with a record).
pub const D_X: usize = D_NOREC + 2;
/// D: of them with at least one episode on the link.
pub const D_X_REF: usize = D_X + 1;
/// D: their game time from the last refusal to the crossing (stamps).
pub const D_X_LAST_SUM: usize = D_X_REF + 1;
/// D: the same by [`ETIME_BINS`].
pub const D_X_LAST: usize = D_X_LAST_SUM + 1;
/// D: episodes per crossing (0, 1, 2, 3+).
pub const D_X_EPS: usize = D_X_LAST + ETIME_BINS;
/// End of the D cells.
pub const D_END_CELLS: usize = D_X_EPS + 4;

/// C: headway classes on the frame clock: cartraffic frames between the
/// two crossings 0, 1, 2, 3, 4-5, 6-8, 9-15, 16+ (below 120 s on the frame
/// clock), and at or above 120 s.
pub const HCLASSES: usize = 9;
/// Their names.
pub const HCLASS_NAMES: [&str; HCLASSES] =
    ["0", "1", "2", "3", "4-5", "6-8", "9-15", "16+", ">=120s"];
/// C: the release groups of a follower's last stand: by the release kind,
/// queued (no release; its leader's first move during the stand), unknown.
pub const TGROUPS: usize = 7;
/// Group: queued behind a leader.
pub const TG_QUEUED: u32 = 5;
/// Group: unknown.
pub const TG_UNKNOWN: u32 = 6;
/// Their names.
pub const TGROUP_NAMES: [&str; TGROUPS] = [
    "green",
    "rtor",
    "yield",
    "merge",
    "other release",
    "queued",
    "unknown",
];
/// Parts of the timeline: leader's crossing → stand start, stand start →
/// release, release → first move, first move → crossing.
pub const TPARTS: usize = 4;
/// C: per (class, group): followers, then the [`TPARTS`] sums (stamps).
pub const C_TL: usize = D_END_CELLS;
/// Cells per (class, group).
pub const TL_CELLS: usize = 1 + TPARTS;
/// C: followers that kept moving, per class: count, headway sum (stamps).
pub const C_MOV: usize = C_TL + HCLASSES * TGROUPS * TL_CELLS;
/// C: followers without a record of the speed update, per class.
pub const C_UNK: usize = C_MOV + 2 * HCLASSES;
/// C: followers with a gate episode on the link, per class: count, game
/// time from the last refusal to the crossing (stamps).
pub const C_REF: usize = C_UNK + HCLASSES;
/// C: stood followers whose last stand has no first move recorded.
pub const C_NOMOVE: usize = C_REF + 2 * HCLASSES;
/// C: stood followers whose last stand began before the leader crossed
/// (the first part is 0, the second starts at the leader's crossing).
pub const C_BEFORE: usize = C_NOMOVE + 1;
/// End of the C cells.
pub const C_END_CELLS: usize = C_BEFORE + 1;
/// A: the states of a car in a car sub-step, first match wins
/// ([`state_of`]).
pub const ASTATES: usize = 20;
/// State: in a junction box (bit 10).
pub const AS_BOX: usize = 0;
/// State: on a lot or curve path (bits 17, 22).
pub const AS_LOT: usize = 1;
/// State: standing, A's gate (released, stop mode alone, gap 0).
pub const AS_GATE: usize = 6;
/// State: free, `v'` below half the top speed.
pub const AS_FREE: usize = 16;
/// State: free, the top speed unknown (`rec` not readable, not positive).
pub const AS_FREE_UNKNOWN: usize = 19;
/// Their names.
pub const ASTATE_NAMES: [&str; ASTATES] = [
    "in a box",
    "lot/curve path",
    "standing signal wait",
    "standing yield wait",
    "standing all-way wait",
    "standing merge wait",
    "standing released, A's gate",
    "standing released, leader",
    "standing released, reservation",
    "standing released, nothing",
    "standing behind a leader",
    "standing line-bound",
    "standing other",
    "moving leader-bound",
    "moving line-bound",
    "moving other stop mode",
    "free <0.5 top",
    "free 0.5-0.9 top",
    "free >=0.9 top",
    "free top unknown",
];
/// A: the game time per state (stamps).
pub const A_T: usize = C_END_CELLS;
/// A: the car sub-steps per state.
pub const A_N: usize = A_T + ASTATES;
/// A: the overlay: game time with a lane-change bit (12 or 13), car
/// sub-steps, lane changes started (a bit newly set).
pub const A_LC: usize = A_N + ASTATES;
/// A: car sub-steps through the lean path (no record).
pub const A_LEAN: usize = A_LC + 3;
/// End of the A cells.
pub const A_END_CELLS: usize = A_LEAN + 1;
/// Number of cells.
pub const FCELLS: usize = A_END_CELLS;

/// `rec + 0x54`: the car's top speed on its road ("vmax / road target",
/// PSEUDO_CAR_STEP fields; the free target of A) [V].
pub const REC_VMAX: u32 = 0x54;
/// Flag bits 12 and 13: lane change [V].
pub const BIT_LC: u32 = 0x3000;
/// Flag bits 18..20: reservation / arrival.
pub const BIT_RES: u32 = 0x1c_0000;

/// A: the state of a car in this car sub-step: `flags` as A left them
/// (the speed update writes no `+0x40`, Q16 §4.2), `mv` = moved after the
/// snap (the motion of this sub-step, as the stand record), `gap_zero` =
/// `[A+0x174]` is 0 (read only for a standing released car), `v1` = `v'`
/// and `top` = the top speed (bits; `None` = unknown).
#[must_use]
pub fn state_of(
    flags: u32,
    mv: bool,
    gap_zero: impl FnOnce() -> bool,
    v1: u32,
    top: Option<u32>,
) -> usize {
    if flags & BIT_BOX != 0 {
        return AS_BOX;
    }
    if flags & BIT_LOT != 0 {
        return AS_LOT;
    }
    if !mv {
        return if flags & BIT_SIGNAL != 0 {
            2
        } else if flags & 0x40 != 0 {
            3
        } else if flags & 0x20 != 0 {
            4
        } else if flags & 0x100 != 0 {
            5
        } else if flags & 0x200 != 0 {
            if flags & 0x4 != 0 {
                7
            } else if flags & BIT_RES != 0 {
                8
            } else if flags & GATE_MASK == GATE_WANT && gap_zero() {
                AS_GATE
            } else {
                9
            }
        } else if flags & 0x5 == 0x5 {
            10
        } else if flags & 0x10 != 0 {
            11
        } else {
            12
        };
    }
    if flags & 0x4 != 0 {
        return 13;
    }
    if flags & 0x10 != 0 {
        return 14;
    }
    if flags & 0x1 != 0 {
        return 15;
    }
    let Some(top) = top.filter(|t| super::positive(*t)) else {
        return AS_FREE_UNKNOWN;
    };
    let (v, top) = (f32::from_bits(v1), f32::from_bits(top));
    if v < 0.5 * top {
        AS_FREE
    } else if v < 0.9 * top {
        AS_FREE + 1
    } else {
        AS_FREE + 2
    }
}

/// The class of a headway: `df` stamps and `nf` frames on the frame clock.
#[must_use]
pub const fn hclass(df: u32, nf: u32) -> usize {
    if df >= crate::crossing::headway::WIDE_LIMIT {
        return HCLASSES - 1;
    }
    match nf {
        0 => 0,
        1 => 1,
        2 => 2,
        3 => 3,
        4 | 5 => 4,
        6..=8 => 5,
        9..=15 => 6,
        _ => 7,
    }
}

/// The group of a release kind.
#[must_use]
pub const fn tgroup(k: super::Kind) -> u32 {
    match k {
        super::Kind::Green => 0,
        super::Kind::Rtor => 1,
        super::Kind::Yield => 2,
        super::Kind::Merge => 3,
        _ => 4,
    }
}

/// The bin of a count `n` (`0..=15`, `16+`).
#[must_use]
pub const fn nbin(n: u32) -> usize {
    if n < 16 { n as usize } else { NBINS - 1 }
}

/// The bin of a game-time span of `d` stamps on `edges` (game s,
/// `[lo, hi)`; exact in integers).
#[must_use]
pub fn time_bin(d: u32, edges: &[u64]) -> usize {
    let x = u64::from(d) * crate::crossing::headway::SECONDS_PER_DT;
    edges
        .iter()
        .position(|&e| x < e * STAMP_PER_DT)
        .unwrap_or(edges.len())
}

/// The per-frame cells (plain words, main thread).
#[derive(Debug)]
pub struct FlowCells {
    cells: [AtomicU32; FCELLS],
}

impl Default for FlowCells {
    fn default() -> Self {
        Self::new()
    }
}

impl FlowCells {
    /// Zeroed.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            cells: [const { AtomicU32::new(0) }; FCELLS],
        }
    }

    /// Adds `v` (saturating).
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

    /// One cell.
    #[must_use]
    pub fn get(&self, i: usize) -> u32 {
        self.cells.get(i).map_or(0, |c| c.load(Ordering::Relaxed))
    }

    /// Takes (reads and resets) every cell.
    #[must_use]
    pub fn take(&self) -> [u32; FCELLS] {
        let mut out = [0u32; FCELLS];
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

/// A copy of the totals.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FlowSnapshot {
    /// The cells, summed.
    pub cells: [u64; FCELLS],
}

impl Default for FlowSnapshot {
    fn default() -> Self {
        Self { cells: [0; FCELLS] }
    }
}

impl FlowSnapshot {
    /// One cell.
    #[must_use]
    pub fn get(&self, i: usize) -> u64 {
        self.cells.get(i).copied().unwrap_or(0)
    }

    /// `self - base` (saturating).
    #[must_use]
    pub fn delta(&self, base: &Self) -> Self {
        let mut d = *self;
        for (x, b) in d.cells.iter_mut().zip(base.cells) {
            *x = x.saturating_sub(b);
        }
        d
    }

    /// Every cell at `v` (line-length tests).
    #[must_use]
    pub fn all(v: u64) -> Self {
        Self { cells: [v; FCELLS] }
    }

    fn sum(&self, at: usize, n: usize) -> u64 {
        (at..at + n)
            .map(|i| self.get(i))
            .fold(0u64, u64::saturating_add)
    }
}

/// 64-bit totals.
#[derive(Debug)]
pub struct FlowStats {
    cells: [AtomicU64; FCELLS],
}

impl Default for FlowStats {
    fn default() -> Self {
        Self::new()
    }
}

impl FlowStats {
    /// Zeroed.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            cells: [const { AtomicU64::new(0) }; FCELLS],
        }
    }

    /// Folds one frame's cells (never inlined; zero cells add nothing).
    #[inline(never)]
    pub fn fold(&self, c: &[u32; FCELLS]) {
        for (d, v) in self.cells.iter().zip(c) {
            if *v != 0 {
                add64(d, u64::from(*v));
            }
        }
    }

    /// The totals.
    #[must_use]
    pub fn snapshot(&self) -> FlowSnapshot {
        let mut s = FlowSnapshot::default();
        for (d, v) in s.cells.iter_mut().zip(&self.cells) {
            *d = v.load(Ordering::Relaxed);
        }
        s
    }

    /// Zeroes everything.
    pub fn reset(&self) {
        for v in &self.cells {
            v.store(0, Ordering::Relaxed);
        }
    }
}

/// The flow state (fixed statics only).
#[derive(Debug)]
pub struct Flow {
    /// B: the per-key table.
    pub green: GreenTable,
    /// A: the lane-change bits (12, 13 as 0..3) of each `transIdx` at its
    /// last speed update (no identity: a new car on a `transIdx` may count
    /// one start more or less).
    pub lc: [AtomicU8; super::MAX_IDX as usize],
    /// Cells.
    pub cells: FlowCells,
    /// Totals.
    pub stats: FlowStats,
}

impl Default for Flow {
    fn default() -> Self {
        Self::new()
    }
}

impl Flow {
    /// Empty.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            green: GreenTable::new(),
            lc: [const { AtomicU8::new(0) }; super::MAX_IDX as usize],
            cells: FlowCells::new(),
            stats: FlowStats::new(),
        }
    }

    /// Clears the tables and the cells (the totals stay).
    pub fn clear_run(&self) {
        self.green.clear();
        for b in &self.lc {
            b.store(0, Ordering::Relaxed);
        }
        self.cells.reset();
    }

    /// Folds the frame's cells.
    pub fn fold(&self) {
        let c = self.cells.take();
        self.stats.fold(&c);
    }
}

/// The live flow state (§36.47; 4 MiB of `.bss` for the key table).
pub static FLOW: Flow = Flow::new();

// ---------------------------------------------------------------------------
// Bodies.

impl Delay<'_> {
    /// The record of `entry` / `agent` if it already holds `agent`
    /// (no take-over, nothing counted in the §36.41 cells).
    pub(super) fn rec_quiet(
        &self,
        rd: &impl Fn(u32) -> u32,
        entry: u32,
        agent: u32,
    ) -> Option<&Rec> {
        if !plausible(entry) || !plausible(agent) {
            return None;
        }
        let r = self.recs.rec(rd(entry.wrapping_add(FACTS.trans_idx)))?;
        (r.get(R_AGENT) == agent).then_some(r)
    }

    /// B: the green of `k` if one is open (one older than [`GREEN_LIMIT`]
    /// is closed as `limit` first).
    fn green_open(&self, k: usize, t: u32) -> bool {
        let g = &self.flow.green;
        if g.open_serial(k) == 0 {
            return false;
        }
        if t.wrapping_sub(ld(&g.t, k)) > GREEN_LIMIT {
            self.green_close(k, GE_LIMIT, t);
            return false;
        }
        true
    }

    /// B: closes the open green of `k` with `end` at stamp `t`.
    fn green_close(&self, k: usize, end: usize, t: u32) {
        let (g, c) = (&self.flow.green, &self.flow.cells);
        let (n, _) = g.through(k);
        let len = if end == GE_LIMIT {
            GREEN_LIMIT
        } else {
            t.wrapping_sub(ld(&g.t, k))
        };
        c.bump(G_END + end.min(GENDS - 1));
        c.bump(G_THRU + nbin(n));
        c.add(G_THRU_SUM, n);
        c.bump(G_LEN + time_bin(len, &GLEN_EDGES_S));
        c.add(G_LEN_SUM, len);
        if end == GE_NOT_CLEARED {
            c.bump(G_THRU_NC + nbin(n));
            c.add(G_THRU_NC_SUM, n);
            c.add(G_LEN_NC_SUM, len);
        }
        st(&g.serial, k, 0);
    }

    /// B: a green release at the crossing test `0x733f53` (`args` = its
    /// `link, dir, pos, lane`), after the release record.
    pub(super) fn flow_green(
        &self,
        rd: &impl Fn(u32) -> u32,
        entry: u32,
        agent: u32,
        args: &[u32; 8],
        path: Path,
    ) {
        let c = &self.flow.cells;
        let (Some(k), Some(r)) = (
            key(args[0], args[1], args[3]),
            self.rec_quiet(rd, entry, agent),
        ) else {
            c.bump(G_NOKEY);
            return;
        };
        if r.get(R_X_W7) == 0 {
            c.bump(G_RUNNING);
            return;
        }
        r.set(R_X_W7, 0);
        let (now, t) = self.now();
        if self.green_open(k, t) {
            self.green_close(k, GE_NEXT, t);
        }
        let g = &self.flow.green;
        let q = g.standing(k);
        st(&g.serial, k, now);
        st(&g.t, k, t);
        st(&g.nq, k, q.min(0xffff) << 16);
        c.bump(G_STARTS);
        c.bump(G_QUEUE + nbin(q));
        c.add(G_QUEUE_SUM, q);
        if path == Path::Box {
            // Already past the line: it enters the box now and never
            // reaches the crossing call 0x73478f.
            c.bump(G_BOX_PATH);
            self.green_cross(k, t);
        }
    }

    /// B: one crossing of key `k` at stamp `t`.
    fn green_cross(&self, k: usize, t: u32) {
        let (g, c) = (&self.flow.green, &self.flow.cells);
        if !self.green_open(k, t) {
            c.bump(G_CROSS_OUT);
            return;
        }
        let (n, q) = g.through(k);
        let n = (n + 1).min(0xffff);
        st(&g.nq, k, n | (q << 16));
        let i = (n as usize).clamp(1, NTH) - 1;
        c.bump(G_CROSS_IN);
        c.bump(G_NTH + i);
        c.add(G_NTH_T + i, t.wrapping_sub(ld(&g.t, k)));
    }

    /// B: a verified crossing at `0x73478f` (the crossing counter's body):
    /// `link, dir, lane` its arguments, `flags` the agent's.
    pub fn flow_crossing(&self, link: u32, dir: u32, lane: u32, flags: u32) {
        if !self.state.armed() || !self.state.records() {
            return;
        }
        let c = &self.flow.cells;
        if flags & BIT_BOX != 0 {
            c.bump(G_CROSS_BOX);
            return;
        }
        let Some(k) = key(link, dir, lane) else {
            c.bump(G_CROSS_BEYOND);
            return;
        };
        let (_, t) = self.now();
        self.green_cross(k, t);
    }

    /// B: moves the car's standing count to `want` (key + 1, `0` = not
    /// standing on a key).
    fn stand_key(&self, r: &Rec, want: u32) {
        let have = r.get(R_X_SKEY);
        if have == want {
            return;
        }
        let g = &self.flow.green;
        if have != 0 {
            let k = (have - 1) as usize;
            st(&g.stand, k, ld(&g.stand, k).saturating_sub(1));
        }
        if want != 0 {
            let k = (want - 1) as usize;
            st(&g.stand, k, ld(&g.stand, k).saturating_add(1));
        }
        r.set(R_X_SKEY, want);
    }

    /// The flow part of the `0x733ada` body: the car's record `r`, its
    /// flags, `mv` (moved after the snap), `at` (C's link / dir / rec).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn flow_move(
        &self,
        rd: &impl Fn(u32) -> u32,
        agent: u32,
        r: &Rec,
        ti: u32,
        flags: u32,
        v1: u32,
        mv: bool,
        at: &MoveAt,
    ) {
        let c = &self.flow.cells;
        let (now, t) = self.now();
        self.time_state(rd, agent, at.rec, ti, flags, v1, mv);
        // D: an episode with a whole sub-step without a refusal since its
        // last one (pass C's own tests come after this site): admitted.
        if r.get(R_G_FIRST) != 0 && now.wrapping_sub(r.get(R_G_LAST)) >= 2 {
            self.gate_close(r, 0);
        }
        // D: A's gate (Q16 §1.1 row 2): a standing released car in stop
        // mode alone (no leader, line, reservation or wait bit) with gap 0.
        if !mv
            && flags & GATE_MASK == GATE_WANT
            && rd(agent.wrapping_add(AGENT_GAP)) & 0x7fff_ffff == 0
        {
            self.flow.cells.bump(D_REFUSED + GS_GATE_A as usize);
            self.gate_refuse(r, GS_GATE_A, GC_GATE_A, true);
        }
        let prev = r.get(R_X_FLAGS);
        r.set(R_X_FLAGS, flags);
        if flags & (BIT_BOX | BIT_LOT) != 0 {
            // In a box or on a lot path: not on a lane of a link.
            r.set(R_X_Q, 0);
            r.set(R_X_W7, 0);
            self.stand_key(r, 0);
            return;
        }
        let lane = (rd(agent.wrapping_add(AGENT_LANE & !3)) >> (8 * (AGENT_LANE & 3))) & 0xff;
        let k = key(at.link, at.dir, lane);
        if mv {
            r.set(R_X_W7, 0);
            self.stand_key(r, 0);
            return;
        }
        if r.get(R_X_Q) == 0 {
            r.set(R_X_Q, now);
        }
        let Some(k) = k else {
            c.bump(G_STAND_NOKEY);
            self.stand_key(r, 0);
            return;
        };
        self.stand_key(r, k as u32 + 1);
        if flags & BIT_SIGNAL == 0 {
            return;
        }
        r.set(R_X_W7, 1);
        if prev & BIT_SIGNAL != 0 {
            return;
        }
        c.bump(G_W7);
        if !self.green_open(k, t) {
            c.bump(G_W7_NONE);
            return;
        }
        // Not cleared: this car stood on the link at or before the green's
        // start (it was in the queue the green had to serve).
        let q = r.get(R_X_Q);
        let end = if !before(self.flow.green.open_serial(k), q) {
            GE_NOT_CLEARED
        } else {
            GE_CLEARED
        };
        self.green_close(k, end, t);
    }

    /// A record taken over or a car gone: its flow state is dropped
    /// (counted).
    pub(super) fn flow_lost(&self, r: &Rec) {
        if r.get(R_X_SKEY) != 0 {
            self.flow.cells.bump(G_STAND_LOST);
            self.stand_key(r, 0);
        }
    }

    /// A: one car sub-step of the car of `agent` / `ti` (`rec` = the
    /// speed update's second argument).
    #[allow(clippy::too_many_arguments)]
    fn time_state(
        &self,
        rd: &impl Fn(u32) -> u32,
        agent: u32,
        rec: u32,
        ti: u32,
        flags: u32,
        v1: u32,
        mv: bool,
    ) {
        let c = &self.flow.cells;
        let h = self.h_stamp.load(Ordering::Relaxed);
        let top = plausible(rec).then(|| rd(rec.wrapping_add(REC_VMAX)));
        let st = state_of(
            flags,
            mv,
            || rd(agent.wrapping_add(AGENT_GAP)) & 0x7fff_ffff == 0,
            v1,
            top,
        );
        c.add(A_T + st, h);
        c.bump(A_N + st);
        let lc = ((flags & BIT_LC) >> 12) as u8;
        if lc != 0 {
            c.add(A_LC, h);
            c.bump(A_LC + 1);
        }
        if let Some(b) = self.flow.lc.get(ti as usize) {
            let prev = b.load(Ordering::Relaxed);
            if lc & !prev != 0 {
                c.bump(A_LC + 2);
            }
            if prev != lc {
                b.store(lc, Ordering::Relaxed);
            }
        }
    }

    /// A (and D): the lean path of `0x733ada`, a moving car with none of
    /// flag bits 0, 2, 4 and nothing open in its record: its time state,
    /// and the end of a gate episode of its record.
    pub fn on_lean(&self, rd: &impl Fn(u32) -> u32, agent: u32, rec: u32, ti: u32) {
        let flags = rd(agent.wrapping_add(FACTS.flags));
        let v1 = crate::micro_step::live_final(agent)
            .unwrap_or_else(|| rd(agent.wrapping_add(FACTS.speed)));
        self.flow.cells.bump(A_LEAN);
        self.time_state(rd, agent, rec, ti, flags, v1, super::moved(flags, v1));
        if let Some(r) = self.recs.rec(ti)
            && r.get(R_AGENT) == agent
            && r.get(R_G_FIRST) != 0
            && self.now().0.wrapping_sub(r.get(R_G_LAST)) >= 2
        {
            self.gate_close(r, 0);
        }
    }

    /// C: a stand begins (the first standing sub-step the body sees).
    pub(super) fn flow_stand_start(&self, r: &Rec) {
        let (_, t) = self.now();
        r.set(
            R_X_STAND_T,
            t.wrapping_sub(self.h_stamp.load(Ordering::Relaxed)),
        );
        r.set(R_X_R_K, 0);
    }

    /// C: the first move after a stand the body saw (before `first_move`
    /// and before the stand words are cleared): what ended the stand.
    pub(super) fn flow_first_move(&self, r: &Rec) {
        let (_, t) = self.now();
        let m = t.wrapping_sub(self.h_stamp.load(Ordering::Relaxed));
        let s = r.get(R_X_STAND_T);
        let within = |x: u32| (x.wrapping_sub(s) as i32) >= 0;
        let (rt, grp) = if r.get(R_X_REL_K) != 0 && within(r.get(R_X_REL_T)) {
            let k = super::Kind::from_word(r.get(R_X_REL_K).wrapping_sub(1));
            (r.get(R_X_REL_T), tgroup(k))
        } else {
            // Queued: the first move of the leader it stood behind, during
            // this stand (as the start lag).
            let since = r.get(super::R_STAND_SINCE);
            let lead = r.get(super::R_LEADER);
            let lr = (lead != 0)
                .then(|| self.recs.rec(lead.wrapping_sub(1)))
                .flatten();
            match lr {
                Some(lr)
                    if lr.get(super::R_FIRST_MOVE) != 0
                        && !before(lr.get(super::R_FIRST_MOVE), since) =>
                {
                    (lr.get(R_X_MOVE_T), TG_QUEUED)
                }
                _ => (m, TG_UNKNOWN),
            }
        };
        r.set(R_X_REL_K, 0);
        r.set(R_X_R_T, rt);
        r.set(R_X_R_K, grp + 1);
        r.set(R_X_MOVE_T, m);
    }

    /// C: a headway of the §36.34 table (the crossing of `x.agent`, whose
    /// speed update ran last).
    pub fn flow_headway(&self, x: &crate::crossing::headway::Follow) {
        if !self.state.armed() || !self.state.records() {
            return;
        }
        let c = &self.flow.cells;
        let class = hclass(x.df, x.nf);
        let rec = (self.cur.agent.load(Ordering::Relaxed) == x.agent && x.agent != 0)
            .then(|| self.recs.rec(self.cur.ti.load(Ordering::Relaxed)))
            .flatten()
            .filter(|r| r.get(R_AGENT) == x.agent);
        let Some(r) = rec else {
            c.bump(C_UNK + class);
            return;
        };
        let (_, t) = self.now();
        if r.get(R_G_EPS) != 0 {
            c.bump(C_REF + 2 * class);
            c.add(C_REF + 2 * class + 1, t.wrapping_sub(r.get(R_G_LAST_T)));
        }
        let last = r.get(super::R_LAST_STAND_HW);
        let stood = last != 0 && x.now_s.wrapping_sub(last) <= x.now_s.wrapping_sub(x.prev_s);
        if !stood {
            c.bump(C_MOV + 2 * class);
            c.add(C_MOV + 2 * class + 1, x.d);
            return;
        }
        // The parts, as offsets from the leader's crossing, each clamped
        // into [0, d] and kept in order: they sum to the headway.
        let d = x.d.min(i32::MAX as u32);
        let lc = t.wrapping_sub(d);
        let off = |y: u32| {
            let o = y.wrapping_sub(lc) as i32;
            if o < 0 { 0 } else { (o as u32).min(d) }
        };
        let grp = r.get(R_X_R_K);
        let (s, rr, m, g) = if grp == 0 {
            c.bump(C_NOMOVE);
            let s = off(r.get(R_X_STAND_T));
            (s, s, s, TG_UNKNOWN)
        } else {
            let s = off(r.get(R_X_STAND_T));
            let rr = off(r.get(R_X_R_T)).max(s);
            let m = off(r.get(R_X_MOVE_T)).max(rr);
            (s, rr, m, grp - 1)
        };
        if (r.get(R_X_STAND_T).wrapping_sub(lc) as i32) < 0 {
            c.bump(C_BEFORE);
        }
        let at = C_TL + (class * TGROUPS + (g as usize).min(TGROUPS - 1)) * TL_CELLS;
        c.bump(at);
        c.add(at + 1, s);
        c.add(at + 2, rr - s);
        c.add(at + 3, m - rr);
        c.add(at + 4, d - m);
    }

    /// A record taken over: its open episode is lost.
    pub(super) fn flow_taken_over(&self, r: &Rec) {
        self.flow_lost(r);
        if r.get(R_G_FIRST) != 0 {
            self.gate_close(r, 2);
        }
    }

    /// B, D: a box entry of the car (bit 10 after `0x731ec0`; `chained`:
    /// inside a box exit): the crossing (D: the last refusal), and the
    /// per-link state ends.
    pub(super) fn flow_box_entry(&self, r: &Rec, chained: bool) {
        r.set(R_X_Q, 0);
        r.set(R_X_W7, 0);
        self.stand_key(r, 0);
        let c = &self.flow.cells;
        let (now, t) = self.now();
        if r.get(R_G_FIRST) != 0 {
            let end = if now.wrapping_sub(r.get(R_G_LAST)) >= 2 {
                0
            } else {
                1
            };
            self.gate_close(r, end);
        }
        if !chained {
            let eps = r.get(R_G_EPS);
            c.bump(D_X);
            c.bump(D_X_EPS + (eps as usize).min(3));
            if eps != 0 {
                let d = t.wrapping_sub(r.get(R_G_LAST_T));
                c.bump(D_X_REF);
                c.add(D_X_LAST_SUM, d);
                c.bump(D_X_LAST + time_bin(d, &ETIME_EDGES_S));
            }
        }
        r.set(R_G_EPS, 0);
        r.set(R_G_LAST_T, 0);
    }

    /// D: the record of `entry` / `agent` for a refusal: the car's own, or
    /// an empty one claimed for it (nothing counted in the §36.41 cells).
    fn rec_claim(&self, rd: &impl Fn(u32) -> u32, entry: u32, agent: u32) -> Option<&Rec> {
        let c = &self.flow.cells;
        let r = if plausible(entry) && plausible(agent) {
            self.recs.rec(rd(entry.wrapping_add(FACTS.trans_idx)))
        } else {
            None
        };
        let Some(r) = r else {
            c.bump(D_NOREC);
            return None;
        };
        match r.get(R_AGENT) {
            a if a == agent => Some(r),
            0 => {
                r.set(R_AGENT, agent);
                Some(r)
            }
            _ => {
                c.bump(D_NOREC + 1);
                None
            }
        }
    }

    /// D: a refusal of the car of `entry` / `agent` at `site` with `cause`
    /// (`standing`: `v` at the test is not positive).
    pub(super) fn gate_refused(
        &self,
        rd: &impl Fn(u32) -> u32,
        entry: u32,
        agent: u32,
        site: u32,
        cause: u32,
    ) {
        self.flow
            .cells
            .bump(D_REFUSED + (site as usize).min(GSITES - 1));
        if let Some(r) = self.rec_claim(rd, entry, agent) {
            let v = rd(agent.wrapping_add(FACTS.speed));
            self.gate_refuse(r, site, cause, !super::positive(v));
        }
    }

    /// D: one refusal of the car of record `r`.
    fn gate_refuse(&self, r: &Rec, site: u32, cause: u32, standing: bool) {
        let (now, t) = self.now();
        if r.get(R_G_FIRST) != 0 {
            if now.wrapping_sub(r.get(R_G_LAST)) <= 1 {
                r.set(R_G_LAST, now);
                r.set(R_G_LAST_T, t);
                return;
            }
            self.gate_close(r, 0);
        }
        let h = self.h_stamp.load(Ordering::Relaxed);
        r.set(R_G_FIRST, now);
        r.set(R_G_T0, t.wrapping_sub(h));
        r.set(R_G_LAST, now);
        r.set(R_G_LAST_T, t);
        r.set(R_G_INFO, cause | (site << 4) | (u32::from(standing) << 8));
        r.set(R_G_EPS, r.get(R_G_EPS).saturating_add(1));
    }

    /// D: closes the open episode of `r` (`end`: 0 admitted, 1 crossed, 2
    /// lost).
    fn gate_close(&self, r: &Rec, end: usize) {
        let c = &self.flow.cells;
        let n = r
            .get(R_G_LAST)
            .wrapping_sub(r.get(R_G_FIRST))
            .wrapping_add(1);
        let len = r.get(R_G_LAST_T).wrapping_sub(r.get(R_G_T0));
        let info = r.get(R_G_INFO);
        let cause = ((info & 0xf) as usize).min(GCAUSES - 1);
        let site = ((info >> 4 & 0xf) as usize).min(GSITES - 1);
        let standing = info >> 8 & 1 != 0;
        let tb = time_bin(len, &ETIME_EDGES_S);
        let at = D_CAUSE + cause * DC_CELLS;
        c.bump(at);
        c.bump(at + 1 + tb);
        c.bump(at + 1 + ETIME_BINS + estep_bin(n));
        c.add(at + 1 + ETIME_BINS + ESTEP_BINS, len);
        c.add(at + 2 + ETIME_BINS + ESTEP_BINS, n);
        let at = D_SITE + site * 3;
        c.bump(at);
        c.add(at + 1, len);
        if standing {
            c.bump(at + 2);
        }
        let at = D_START + usize::from(!standing) * DS_CELLS;
        c.bump(at);
        c.add(at + 1, len);
        c.add(at + 2, n);
        c.bump(at + 3 + tb);
        c.bump(D_END + end.min(2));
        r.set(R_G_FIRST, 0);
    }
}

/// B: the crossing counter's bodies (`0x73478f`, a verified crossing) call
/// this with the call's arguments and the agent's flags. One atomic load
/// while the delay count is not armed.
pub fn live_crossing(args: &[u32; crate::crossing::ARGS], flags: u32) {
    if !super::STATE.armed() {
        return;
    }
    super::live_state().flow_crossing(
        args[0],
        args[1],
        args[crate::crossing::FACTS.arg_lane],
        flags,
    );
}

// ---------------------------------------------------------------------------
// Lines.

fn hist(
    f: &mut core::fmt::Formatter<'_>,
    s: &FlowSnapshot,
    at: usize,
    n: usize,
) -> core::fmt::Result {
    for i in 0..n {
        let sep = if i == 0 { "" } else { " " };
        write!(f, "{sep}{}", s.get(at + i))?;
    }
    Ok(())
}

/// A mean of a count sum over `n` (`n/a` when `n == 0`).
pub struct MeanN(pub u64, pub u64);

impl core::fmt::Display for MeanN {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        if self.1 == 0 {
            f.write_str("n/a")
        } else {
            write!(f, "{:.2}", self.0 as f64 / self.1 as f64)
        }
    }
}

/// The body of the `delay_count green` lines (B: starts, ends, crossings,
/// the queue at the start, the length).
pub struct GreenLine<'a>(pub &'a FlowSnapshot);

impl core::fmt::Display for GreenLine<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let s = self.0;
        let g = |i| s.get(i);
        let ended = s.sum(G_END, GENDS);
        write!(
            f,
            "per lane key (link, dir, lane): green starts {} (releases on a running green {}, not keyed {}, already past the line {}); ends {ended}:",
            g(G_STARTS),
            g(G_RUNNING),
            g(G_NOKEY),
            g(G_BOX_PATH),
        )?;
        for (e, name) in GEND_NAMES.iter().enumerate() {
            let sep = if e == 0 { " " } else { ", " };
            write!(f, "{sep}{name} {}", g(G_END + e))?;
        }
        write!(
            f,
            "; crossings (0x73478f) in a green {}, outside {}, in a box {}, beyond the table {}; bit 7 newly seen {} (no open green {}); standing not keyed {}, standing counts lost {}; queue standing at the start [",
            g(G_CROSS_IN),
            g(G_CROSS_OUT),
            g(G_CROSS_BOX),
            g(G_CROSS_BEYOND),
            g(G_W7),
            g(G_W7_NONE),
            g(G_STAND_NOKEY),
            g(G_STAND_LOST),
        )?;
        hist(f, s, G_QUEUE, NBINS)?;
        write!(
            f,
            "] (0..15, 16+) mean {}; length (start to end event, game s",
            MeanN(g(G_QUEUE_SUM), g(G_STARTS))
        )?;
        for n in GLEN_NAMES {
            write!(f, " {n}")?;
        }
        f.write_str(") [")?;
        hist(f, s, G_LEN, GLEN_BINS)?;
        write!(
            f,
            "] mean {}, not cleared mean {}",
            MeanS(g(G_LEN_SUM), ended),
            MeanS(g(G_LEN_NC_SUM), g(G_END + GE_NOT_CLEARED)),
        )
    }
}

/// The body of the `delay_count green cars` lines (B: cars through per
/// green, and the time of the n-th car).
pub struct GreenCarsLine<'a>(pub &'a FlowSnapshot);

impl core::fmt::Display for GreenCarsLine<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let s = self.0;
        let g = |i| s.get(i);
        let ended = s.sum(G_END, GENDS);
        f.write_str("cars through per ended green (0..15, 16+) [")?;
        hist(f, s, G_THRU, NBINS)?;
        write!(
            f,
            "] mean {}; not cleared (capacity per green) [",
            MeanN(g(G_THRU_SUM), ended)
        )?;
        hist(f, s, G_THRU_NC, NBINS)?;
        write!(
            f,
            "] mean {}; n-th car of a green: crossings, mean game s from the start:",
            MeanN(g(G_THRU_NC_SUM), g(G_END + GE_NOT_CLEARED))
        )?;
        for i in 0..NTH {
            let sep = if i == 0 { " " } else { ", " };
            let name = i + 1;
            let plus = if i + 1 == NTH { "+" } else { "" };
            write!(
                f,
                "{sep}{name}{plus} {} {}",
                g(G_NTH + i),
                MeanS(g(G_NTH_T + i), g(G_NTH + i))
            )?;
        }
        Ok(())
    }
}

/// The install lines of the flow measurements (no allocation): `.0 == 0`
/// B and D, `1` C and A.
pub struct FlowInstallLine(pub u32);

impl core::fmt::Display for FlowInstallLine {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        if self.0 != 0 {
            return f.write_str(FLOW_INSTALL_CA);
        }
        write!(
            f,
            "game time on the instrument's clock (1 dt = 120 game s); B cars per green per lane key (link, dir, lane): a green starts at a green release (0x733f53, key from its arguments) of a car seen with bit 7 at 0x733ada, car n = each crossing of the key at 0x73478f (needs SC13_CROSSING_COUNT=1) while open, ends when a car of the key newly shows bit 7 at 0x733ada (not cleared if that car first stood on the link at or before the start), at the next start, or after {} dt; queue at the start = the cars of the key standing at 0x733ada; D gate episodes per car (record by transIdx, an empty one claimed): a run of car sub-steps at most 1 apart with a refusal at exitClear 0x730051 / 0x72f9e1 / 0x733f0a / 0x733f9b (cause box block or room), the gate 0x72f9c0 at C's merge 0x733cf5 (cause turn/merge test) or A's gate seen at 0x733ada (bit 9 and stop mode alone, gap [A+0x174] = 0); closed admitted at the first speed update 2 sub-steps after its last refusal, crossed at a box entry, lost at a record take-over; length = the game time of its refused sub-steps; per crossing (box entry) the game time from the last refusal",
            GREEN_LIMIT / STAMP_PER_DT as u32
        )
    }
}

/// The second install line (C and A).
const FLOW_INSTALL_CA: &str = "game time on the instrument's clock; C discharge timeline at each headway of the 36.34 table (needs SC13_CROSSING_HEADWAY=1): a follower that stood since its leader crossed is split at its last stand into leader crossing -> stand start -> release (pending release of the stand, never swept) or its leader's first move (queued) -> own first move -> crossing, each clamped into the headway so the parts sum to it; per headway class on the frame clock (frames between 0, 1, 2, 3, 4-5, 6-8, 9-15, 16+, or >= 120 s) and release group (green, rtor, yield, merge, other, queued, unknown); kept moving, no record, and with a gate episode per class; A time by state at 0x733ada (the body, and a small body on the lean path): h of each car sub-step to one state, first match: box (10), lot / curve (17, 22), standing (v' 0 after the snap) with a wait bit 7 / 6 / 5 / 8, standing released (9) by leader (2) / reservation (18-20) / A's gate (stop mode alone, gap 0) / nothing, behind a leader (0+2), line-bound (4), other; moving leader-bound, line-bound, other stop mode, free by v' against the top speed [rec+0x54] (<0.5, 0.5-0.9, >=0.9, unknown); overlay lane change (12, 13) and changes started";

/// The body of the `delay_count gate` lines (D: episodes per first cause).
pub struct GateLine<'a>(pub &'a FlowSnapshot);

impl core::fmt::Display for GateLine<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let s = self.0;
        let g = |i| s.get(i);
        f.write_str("episodes (a run of car sub-steps, at most 1 apart, with a refused test) per first cause: episodes [game s")?;
        for n in ETIME_NAMES {
            write!(f, " {n}")?;
        }
        f.write_str("] [sub-steps")?;
        for n in ESTEP_NAMES {
            write!(f, " {n}")?;
        }
        f.write_str("] mean game s, mean sub-steps")?;
        for (k, name) in GCAUSE_NAMES.iter().enumerate() {
            let at = D_CAUSE + k * DC_CELLS;
            write!(f, "; {name} {} [", g(at))?;
            hist(f, s, at + 1, ETIME_BINS)?;
            f.write_str("] [")?;
            hist(f, s, at + 1 + ETIME_BINS, ESTEP_BINS)?;
            write!(
                f,
                "] {} {}",
                MeanS(g(at + 1 + ETIME_BINS + ESTEP_BINS), g(at)),
                MeanN(g(at + 2 + ETIME_BINS + ESTEP_BINS), g(at))
            )?;
        }
        Ok(())
    }
}

/// The body of the `delay_count gate site` lines (D: per first site, by
/// the car at the start, the ends, refused tests per site, checks).
pub struct GateSiteLine<'a>(pub &'a FlowSnapshot);

impl core::fmt::Display for GateSiteLine<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let s = self.0;
        let g = |i| s.get(i);
        f.write_str(
            "per first site: episodes (of them standing at the start), mean game s, refused tests",
        )?;
        for (k, name) in GSITE_NAMES.iter().enumerate() {
            let at = D_SITE + k * 3;
            write!(
                f,
                "; {name} {} ({}) {} {}",
                g(at),
                g(at + 2),
                MeanS(g(at + 1), g(at)),
                g(D_REFUSED + k)
            )?;
        }
        f.write_str("; by the car at the start: episodes, mean game s, mean sub-steps [game s")?;
        for n in ETIME_NAMES {
            write!(f, " {n}")?;
        }
        f.write_str("]")?;
        for (k, name) in ["standing", "moving"].iter().enumerate() {
            let at = D_START + k * DS_CELLS;
            write!(
                f,
                "; {name} {} {} {} [",
                g(at),
                MeanS(g(at + 1), g(at)),
                MeanN(g(at + 2), g(at))
            )?;
            hist(f, s, at + 3, ETIME_BINS)?;
            f.write_str("]")?;
        }
        f.write_str("; ends")?;
        for (k, name) in DEND_NAMES.iter().enumerate() {
            write!(f, " {name} {}", g(D_END + k))?;
        }
        write!(
            f,
            "; refusals without a record: bad pointer or beyond the table {}, another car's record {}",
            g(D_NOREC),
            g(D_NOREC + 1)
        )
    }
}

/// The body of the `delay_count gate crossing` lines (D: per crossing, the
/// last refusal).
pub struct GateCrossLine<'a>(pub &'a FlowSnapshot);

impl core::fmt::Display for GateCrossLine<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let s = self.0;
        let g = |i| s.get(i);
        write!(
            f,
            "crossings (box entries, not chained, with a record) {}: episodes on the link 0 {}, 1 {}, 2 {}, 3+ {}; with a refusal {}: game s from the last refusal to the crossing, mean {} [",
            g(D_X),
            g(D_X_EPS),
            g(D_X_EPS + 1),
            g(D_X_EPS + 2),
            g(D_X_EPS + 3),
            g(D_X_REF),
            MeanS(g(D_X_LAST_SUM), g(D_X_REF)),
        )?;
        for (i, n) in ETIME_NAMES.iter().enumerate() {
            let sep = if i == 0 { "" } else { ", " };
            write!(f, "{sep}{n} {}", g(D_X_LAST + i))?;
        }
        write!(
            f,
            "], sum {} (game s; an upper bound of what an admission inside the frame could gain the admitted car)",
            super::SecS(g(D_X_LAST_SUM))
        )
    }
}

/// The body of the `delay_count discharge <group>` lines (C: the timeline
/// of the followers that stood, one release group per line).
pub struct DischargeLine<'a>(pub &'a FlowSnapshot, pub usize);

impl core::fmt::Display for DischargeLine<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let (s, grp) = (self.0, self.1.min(TGROUPS - 1));
        let g = |i| s.get(i);
        write!(
            f,
            "followers that stood, last stand ended by {}; per headway class (frames between the crossings on the frame clock): n [leader crossing -> stand start, -> release or leader's first move, -> own first move, -> crossing] mean game s",
            TGROUP_NAMES[grp]
        )?;
        for (k, name) in HCLASS_NAMES.iter().enumerate() {
            let at = C_TL + (k * TGROUPS + grp) * TL_CELLS;
            let n = g(at);
            write!(f, "; {name} {n} [")?;
            for p in 0..TPARTS {
                let sep = if p == 0 { "" } else { " " };
                write!(f, "{sep}{}", Mean1(g(at + 1 + p), n))?;
            }
            f.write_str("]")?;
        }
        Ok(())
    }
}

/// A mean of `sum` stamps over `n` in game seconds with one decimal
/// (`n/a` when `n == 0`).
pub struct Mean1(pub u64, pub u64);

impl core::fmt::Display for Mean1 {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        if self.1 == 0 {
            f.write_str("n/a")
        } else {
            write!(
                f,
                "{:.1}",
                crate::crossing::headway::seconds(self.0) / self.1 as f64
            )
        }
    }
}

/// The body of the `delay_count discharge more` lines (C: the followers
/// that kept moving, without a record, with a gate episode).
pub struct DischargeMoreLine<'a>(pub &'a FlowSnapshot);

impl core::fmt::Display for DischargeMoreLine<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let s = self.0;
        let g = |i| s.get(i);
        f.write_str("per headway class (frames between on the frame clock): kept moving n mean headway s; no record n; with a gate episode on the link n mean s from the last refusal to the crossing")?;
        for (k, name) in HCLASS_NAMES.iter().enumerate() {
            write!(
                f,
                "; {name} {} {} {} {} {}",
                g(C_MOV + 2 * k),
                Mean1(g(C_MOV + 2 * k + 1), g(C_MOV + 2 * k)),
                g(C_UNK + k),
                g(C_REF + 2 * k),
                Mean1(g(C_REF + 2 * k + 1), g(C_REF + 2 * k)),
            )?;
        }
        write!(
            f,
            "; stood without a first move recorded {}; last stand began before the leader crossed {}",
            g(C_NOMOVE),
            g(C_BEFORE)
        )
    }
}

/// The body of the `delay_count time` lines (A: the car-time by state).
pub struct TimeLine<'a>(pub &'a FlowSnapshot);

impl core::fmt::Display for TimeLine<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let s = self.0;
        let g = |i| s.get(i);
        let hours = |x: u64| crate::crossing::headway::seconds(x) / 3600.0;
        let total = s.sum(A_T, ASTATES);
        write!(
            f,
            "car-time at 0x733ada, game car-hours and car sub-steps per state (first match; standing = v' 0 after the snap); total {:.2} h {}",
            hours(total),
            s.sum(A_N, ASTATES),
        )?;
        for (k, name) in ASTATE_NAMES.iter().enumerate() {
            write!(f, "; {name} {:.2} h {}", hours(g(A_T + k)), g(A_N + k))?;
        }
        write!(
            f,
            "; overlay lane change (bit 12 or 13) {:.2} h {}, started {}; lean path car sub-steps {}",
            hours(g(A_LC)),
            g(A_LC + 1),
            g(A_LC + 2),
            g(A_LEAN),
        )
    }
}
