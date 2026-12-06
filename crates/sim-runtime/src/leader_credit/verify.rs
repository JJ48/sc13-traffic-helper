//! §36.30 verify mode of the leader credit (`SC13_LEADER_CREDIT_VERIFY=1`):
//! count only. It checks the premise of the credit: the road it credits,
//! `C = c·h·v'`, is really vacated by the leader in the same car sub-step.
//!
//! **Record.** On every call in which the body computes the leader's
//! predicted move `ds = h·v_mode` (the `h·v'` of [`super::evaluate`], in
//! every mode and phase, credited or not, refused or not), the table
//! below stores, indexed by the FOLLOWER's `transIdx`: the follower and
//! leader pointers, the leader's `transIdx`, the link, the direction, the
//! leader's committed position (the call's `leaderPos`, a spline
//! parameter), `ds` (before the strength, the caps and the conversion), a
//! class (credited / refused by a guard / other), the refusing guard bits
//! and the car sub-step's sequence number.
//!
//! **Compare.** On the follower's next call, if the record is from the
//! immediately preceding car sub-step with the same follower, leader,
//! link and direction, the leader's observed move is the arc length
//! between its two committed positions, read through the link's
//! arc-length table (`[[veh+0xdc]+0xa0] + link·0x50`, ten cumulative
//! lengths at parameter steps of 0.1, §36.18.1 / §36.18.2 [V]):
//! `obs = s(now) − s(before)` in direction 0 (the cars run toward
//! parameter 1) and `s(before) − s(now)` in direction 1 (toward 0). Then
//! `ok` (`|obs − ds| <= 1 mm`), `short` (`obs < ds − 1 mm`: the follower
//! was credited road that was not vacated) or `long`.
//!
//! **Sequence.** [`SubstepSeq`] is advanced by the slot-37 car-step stub
//! before each car sub-step it runs, and before a pass-through original
//! whose `dt` gives exactly one sub-step (`2^-16 < dt <= 0.1`, the
//! original's own loop, §36.10 [V]); any other slot-37 call (more or no
//! sub-steps, the §36.16 extra pieces) makes the sequence unknown (`0`)
//! for its calls and breaks adjacency. Without the slot-37 hook the
//! sequence stays unknown and nothing is compared.
//!
//! Everything here is portable and allocation-free.

use core::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use super::{
    AFTER_KEYS, ARGS, AfterTable, CreditMode, Decision, Eval, FACTS, GUARD_LEADER, LEADER_TESTS,
    LeaderCells, MAX_FIELD, MAX_PTR, Settings, abi_ok, credit_speed, evaluate, evaluate_block,
    ptr_ok,
};
use crate::car_step::add64;

// ---------------------------------------------------------------------------
// Facts and rules.

/// The link arc-length tables (§36.18.1, §36.18.2 [V]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArcFacts {
    /// `veh + 0xdc`: the lane graph `lg` (`this` of `0x6c6810`) [V].
    pub veh_graph: u32,
    /// `lg + 0xa0`: the per-link records [V].
    pub tables: u32,
    /// `lg + 0x158`: the link count (`0 <= link < count`) [V].
    pub count: u32,
    /// Bytes per link record; its first ten `f32` are the table [V].
    pub stride: u32,
    /// Cumulative lengths (metres) at parameter 0.1, 0.2, …, 1.0 [V].
    pub points: u32,
}

/// The facts of 10.3.6.0.
pub const ARC: ArcFacts = ArcFacts {
    veh_graph: 0xdc,
    tables: 0xa0,
    count: 0x158,
    stride: 0x50,
    points: 10,
};

/// `|obs − ds|` up to this (metres) is `ok`.
pub const TOL_M: f32 = 0.001;
/// The `short` histogram bins above [`TOL_M`] (metres).
pub const SHORT_BINS: [f32; 2] = [0.1, 1.0];
/// The original's floor `0xd26ab4` (`2^-16`): a remainder at or below it
/// is not stepped (§36.10 [V]).
pub const STEP_FLOOR_BITS: u32 = 0x3780_0000;
/// The original's ceiling `0xd851a8` (`0.1`) (§36.10 [V]).
pub const STEP_CEIL_BITS: u32 = 0x3DCC_CCCD;

/// `true` if the original `0x7368e0` runs exactly one sub-step for `dt`:
/// `comiss dt, 0.1; jbe` then `comiss dt, 2^-16; jbe` steps once with
/// `h = dt`, and `dt − 0.1 <= 0` ends the loop (§36.10 [V]). A NaN, a
/// `dt` at or below the floor (no sub-step) or above `0.1` (two or more)
/// is `false`.
#[must_use]
pub fn one_substep(dt: f32) -> bool {
    dt > f32::from_bits(STEP_FLOOR_BITS) && dt <= f32::from_bits(STEP_CEIL_BITS)
}

/// The sequence number after `b` (never `0`, which means "unknown").
#[must_use]
pub const fn next_seq(b: u32) -> u32 {
    let n = b.wrapping_add(1);
    if n == 0 { 1 } else { n }
}

// ---------------------------------------------------------------------------
// Classes and cells.

/// The class of a stored record.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum Class {
    /// The call's result was changed (value credit or conversion): the
    /// follower received the credit.
    Credited = 0,
    /// A leader guard in the mask refused the credit.
    Refused = 1,
    /// Anything else evaluated: `probe`, an OFF block, `C = 0` (a leader
    /// that stops), `SC13_LEADER_CREDIT_VALUE=0` without a conversion.
    Other = 2,
}

/// Number of [`Class`]es.
pub const CLASSES: usize = 3;

impl Class {
    /// Every class, in line order.
    pub const ALL: [Self; CLASSES] = [Self::Credited, Self::Refused, Self::Other];

    /// The name in the line.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Credited => "credited",
            Self::Refused => "refused",
            Self::Other => "other",
        }
    }

    /// The class of a stored word (`Other` for anything unknown).
    #[must_use]
    pub const fn from_bits(v: u32) -> Self {
        match v {
            0 => Self::Credited,
            1 => Self::Refused,
            _ => Self::Other,
        }
    }

    /// The class of a call: `d` = what the stub returned, `p` = the
    /// evaluation that computed the prediction (`d` itself, or the probe
    /// evaluation of an OFF block).
    #[must_use]
    pub fn of(d: &Decision, p: &Decision) -> Self {
        if d.applied() {
            Self::Credited
        } else if p.refused != 0 {
            Self::Refused
        } else {
            Self::Other
        }
    }
}

/// The per-class counters (offsets inside a class block).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(usize)]
pub enum K {
    /// Records stored.
    Records = 0,
    /// `|obs − ds| <= 1 mm`.
    Ok,
    /// `obs < ds − 1 mm`.
    Short,
    /// Short by more than 0.1 m.
    ShortOver01,
    /// Short by more than 1 m.
    ShortOver1,
    /// Short with a move backwards (`obs < −1 mm`).
    Backward,
    /// `obs > ds + 1 mm`.
    Long,
    /// Not comparable: the record's or the call's sub-step is unknown.
    Sequence,
    /// Not comparable: the record is not from the preceding sub-step.
    NotPreceding,
    /// Not comparable: another leader `transIdx`.
    OtherLeader,
    /// Not comparable: another link or direction.
    OtherLink,
    /// Not comparable: the follower's or the leader's agent pointer
    /// changed under the same `transIdx` (removed, index reused).
    Removed,
    /// Not comparable: a position, the prediction or the arc-length
    /// table unreadable or non-finite.
    Unreadable,
}

/// Cells per class.
pub const PER: usize = K::Unreadable as usize + 1;
/// Calls with no record for the follower.
pub const NO_RECORD: usize = CLASSES * PER;
/// Calls that could not be looked up or trusted (the entry's `transIdx`
/// unreadable or `>= 16,384`, the ABI checks, a direction above 1).
pub const UNREAD_CALL: usize = NO_RECORD + 1;
/// Car sub-steps with a known sequence number.
pub const SUBSTEPS: usize = NO_RECORD + 2;
/// Slot-37 calls or pieces whose sub-steps are not known one by one.
pub const UNKNOWN: usize = NO_RECORD + 3;
/// `short` among refused records, per refusing guard bit (11 cells).
pub const GUARD_SHORT: usize = NO_RECORD + 4;
/// Plain counters.
pub const VCOUNTS: usize = GUARD_SHORT + LEADER_TESTS.len();
/// The largest shortfall per class (`f32` bits; `0` = none).
pub const MAX_SHORT: usize = VCOUNTS;
/// The largest excess per class.
pub const MAX_LONG: usize = VCOUNTS + CLASSES;
/// Maximum cells.
pub const VMAX: usize = 2 * CLASSES;
/// Every cell.
pub const VCELLS: usize = VCOUNTS + VMAX;
const _: () = assert!(VCOUNTS == 54 && VCELLS == 60);

/// The cell of counter `k` of class `c`.
#[must_use]
pub const fn at(c: Class, k: K) -> usize {
    c as usize * PER + k as usize
}

/// Main thread only: a plain read-modify-write.
#[inline]
fn bump(c: &AtomicU32) {
    c.store(c.load(Ordering::Relaxed).wrapping_add(1), Ordering::Relaxed);
}

/// The counter cells (main thread; the slot-37 stub bumps the sequence
/// cells, the leader body the rest).
#[derive(Debug)]
pub struct VerifyCells {
    /// Counters, then maxima.
    pub cells: [AtomicU32; VCELLS],
}

impl Default for VerifyCells {
    fn default() -> Self {
        Self::new()
    }
}

impl VerifyCells {
    /// Zeroed.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            cells: [const { AtomicU32::new(0) }; VCELLS],
        }
    }

    /// Increments cell `i`.
    pub fn bump(&self, i: usize) {
        if let Some(c) = self.cells.get(i) {
            bump(c);
        }
    }

    /// Cell `i`.
    #[must_use]
    pub fn get(&self, i: usize) -> u32 {
        self.cells.get(i).map_or(0, |c| c.load(Ordering::Relaxed))
    }

    /// Raises maximum cell `i` to `v` (`v` positive and finite).
    fn max(&self, i: usize, v: f32) {
        if let Some(c) = self.cells.get(i) {
            let b = v.to_bits();
            if b > c.load(Ordering::Relaxed) {
                c.store(b, Ordering::Relaxed);
            }
        }
    }

    /// Takes (reads and zeroes) every cell.
    #[must_use]
    pub fn take(&self) -> [u32; VCELLS] {
        let mut out = [0u32; VCELLS];
        for (d, c) in out.iter_mut().zip(&self.cells) {
            *d = c.swap(0, Ordering::AcqRel);
        }
        out
    }

    /// Zeroes every cell.
    pub fn reset(&self) {
        let _ = self.take();
    }
}

// ---------------------------------------------------------------------------
// The record table.

/// Words of one record.
pub const REC_WORDS: usize = 8;
/// Flags: present, direction 1, class (bits 0..1), refusing guard bits
/// (bits 8..18).
pub const W_FLAGS: usize = 0;
/// The car sub-step's sequence number (`0` = unknown).
pub const W_SEQ: usize = 1;
/// The follower agent.
pub const W_FOL: usize = 2;
/// The leader's `transIdx`.
pub const W_LIDX: usize = 3;
/// The leader agent.
pub const W_LEAD: usize = 4;
/// The link.
pub const W_LINK: usize = 5;
/// The leader's committed position (`leaderPos` bits).
pub const W_POS: usize = 6;
/// The predicted move `ds` (`f32` bits).
pub const W_PRED: usize = 7;
/// [`W_FLAGS`]: a record is present.
pub const PRESENT: u32 = 1 << 31;
/// [`W_FLAGS`]: direction 1.
pub const DIR1: u32 = 1 << 30;
/// [`W_FLAGS`]: the class.
pub const CLASS_MASK: u32 = 3;
/// [`W_FLAGS`]: the refusing guard bits, shifted.
pub const REFUSED_SHIFT: u32 = 8;

/// One record per follower `transIdx` below [`AFTER_KEYS`]: plain words,
/// main thread (512 KiB, zero-initialised `.bss`).
#[derive(Debug)]
pub struct VerifyTable {
    /// The records.
    pub recs: [[AtomicU32; REC_WORDS]; AFTER_KEYS as usize],
}

impl Default for VerifyTable {
    fn default() -> Self {
        Self::new()
    }
}

impl VerifyTable {
    /// Empty.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            recs: [const { [const { AtomicU32::new(0) }; REC_WORDS] }; AFTER_KEYS as usize],
        }
    }

    /// Clears every record.
    pub fn clear(&self) {
        for r in &self.recs {
            for w in r {
                w.store(0, Ordering::Relaxed);
            }
        }
    }

    /// The record of follower `idx`.
    #[must_use]
    pub fn get(&self, idx: u32) -> Option<&[AtomicU32; REC_WORDS]> {
        self.recs.get(idx as usize)
    }
}

// ---------------------------------------------------------------------------
// The sub-step sequence.

/// The car sub-step sequence: `base` advances once per slot-37 sub-step
/// (or per call whose sub-steps are not known one by one); `cur` is the
/// number of the sub-step now running, `0` when unknown.
#[derive(Debug, Default)]
pub struct SubstepSeq {
    /// Last number given out.
    pub base: AtomicU32,
    /// The running sub-step's number (`0` = unknown).
    pub cur: AtomicU32,
}

impl SubstepSeq {
    /// Zero.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            base: AtomicU32::new(0),
            cur: AtomicU32::new(0),
        }
    }

    /// Before one car sub-step the slot-37 stub runs itself.
    pub fn substep(&self, cells: &VerifyCells) {
        let b = next_seq(self.base.load(Ordering::Relaxed));
        self.base.store(b, Ordering::Relaxed);
        self.cur.store(b, Ordering::Relaxed);
        cells.bump(SUBSTEPS);
    }

    /// Before a slot-37 call or piece whose sub-steps are not known one
    /// by one: its calls get `0`, and the next known sub-step is not
    /// adjacent to the previous one.
    pub fn unknown(&self, cells: &VerifyCells) {
        let b = next_seq(self.base.load(Ordering::Relaxed));
        self.base.store(b, Ordering::Relaxed);
        self.cur.store(0, Ordering::Relaxed);
        cells.bump(UNKNOWN);
    }

    /// Before a pass-through original with `dt`.
    pub fn pass(&self, dt: f32, cells: &VerifyCells) {
        if one_substep(dt) {
            self.substep(cells);
        } else {
            self.unknown(cells);
        }
    }

    /// The running sub-step's number (`0` = unknown).
    #[must_use]
    pub fn current(&self) -> u32 {
        self.cur.load(Ordering::Relaxed)
    }

    /// Back to zero.
    pub fn reset(&self) {
        self.base.store(0, Ordering::Relaxed);
        self.cur.store(0, Ordering::Relaxed);
    }
}

// ---------------------------------------------------------------------------
// The pure part.

/// What one call predicts for its leader.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Prediction {
    /// The record's class.
    pub class: Class,
    /// The leader guard bits in the mask that refused.
    pub refused: u32,
    /// `h · v_mode` (metres; before the strength, the caps and the
    /// conversion).
    pub ds: f32,
}

/// The result of one comparison.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Outcome {
    /// `|obs − ds| <= 1 mm`.
    Ok,
    /// `obs < ds − 1 mm`, short by `by`; `backward`: `obs < −1 mm`.
    Short {
        /// `ds − obs` (metres).
        by: f32,
        /// The leader moved backwards.
        backward: bool,
    },
    /// `obs > ds + 1 mm`, by `by`.
    Long {
        /// `obs − ds` (metres).
        by: f32,
    },
    /// Not comparable, with the reason ([`K::Sequence`] ..
    /// [`K::Unreadable`]).
    NotComparable(K),
}

/// Compares an observed move with the predicted one.
#[must_use]
pub fn judge(obs: f32, ds: f32) -> Outcome {
    let d = obs - ds;
    if !d.is_finite() {
        Outcome::NotComparable(K::Unreadable)
    } else if d.abs() <= TOL_M {
        Outcome::Ok
    } else if d < 0.0 {
        Outcome::Short {
            by: -d,
            backward: obs < -TOL_M,
        }
    } else {
        Outcome::Long { by: d }
    }
}

/// The link's arc-length record (`[[veh+0xdc]+0xa0] + link·0x50`), or
/// `None` on any doubt. `[veh+0xdc]` is a raw read of the vehicle (the
/// body reads its fields raw); the lane graph's words go through the
/// FAIL-CLOSED `table_read`, as the lane-end table does.
#[must_use]
pub fn arc_record(
    read: &impl Fn(u32) -> u32,
    table_read: &impl Fn(u32) -> Option<u32>,
    veh: u32,
    link: u32,
) -> Option<u32> {
    let lg = read(veh.wrapping_add(ARC.veh_graph));
    if !ptr_ok(lg) || link > 0x00FF_FFFF {
        return None;
    }
    let base = table_read(lg.wrapping_add(ARC.tables))?;
    let count = table_read(lg.wrapping_add(ARC.count))?;
    if link >= count {
        return None;
    }
    let rec = base.checked_add(link.checked_mul(ARC.stride)?)?;
    if !ptr_ok(rec) || rec.checked_add(4 * ARC.points)? > MAX_PTR {
        return None;
    }
    Some(rec)
}

/// The arc length (metres) at parameter `p` from the table at `rec`, as
/// `0x6c4f50` computes it (fromEnd 0): `p >= 1` → `tbl[9]`; `p <= 0` →
/// 0; else `i = (int)(p·10)`, `f = (p − i·0.1)·10`, `tbl[i−1] + f·(tbl[i]
/// − tbl[i−1])` with `tbl[−1] = 0` (§36.18.2 [V]). `None` for a
/// non-finite `p` or an unreadable, non-finite or out-of-range word.
#[must_use]
pub fn arc_length(table_read: &impl Fn(u32) -> Option<u32>, rec: u32, p: f32) -> Option<f32> {
    if !p.is_finite() {
        return None;
    }
    let w = |i: u32| {
        table_read(rec.wrapping_add(4 * i))
            .map(f32::from_bits)
            .filter(|x| x.is_finite() && x.abs() <= MAX_FIELD)
    };
    if p >= 1.0 {
        return w(ARC.points - 1);
    }
    if p <= 0.0 {
        return Some(0.0);
    }
    // `p` in (0, 1): `p·10` in (0, 10]; f32 rounding can give 10.
    let mut i = (p * 10.0) as i32;
    i = i.clamp(0, ARC.points as i32 - 1);
    let iu = i.unsigned_abs();
    let lo = if iu == 0 { 0.0 } else { w(iu - 1)? };
    let hi = w(iu)?;
    let fr = (p - i as f32 * 0.1) * 10.0;
    Some(lo + fr * (hi - lo))
}

/// The leader's observed move (metres) along its direction between the
/// committed positions `before_bits` and `now_bits` on `link`: direction
/// 0 runs toward parameter 1 (`s(now) − s(before)`), direction 1 toward
/// parameter 0 (`s(before) − s(now)`, i.e. `fromEnd = 1`). `None` on any
/// doubt.
#[must_use]
pub fn observed_move(
    read: &impl Fn(u32) -> u32,
    table_read: &impl Fn(u32) -> Option<u32>,
    veh: u32,
    link: u32,
    dir: u32,
    before_bits: u32,
    now_bits: u32,
) -> Option<f32> {
    if dir > 1 {
        return None;
    }
    let before = f32::from_bits(before_bits);
    let now = f32::from_bits(now_bits);
    if !before.is_finite() || !now.is_finite() {
        return None;
    }
    let rec = arc_record(read, table_read, veh, link)?;
    let a = arc_length(table_read, rec, before)?;
    let b = arc_length(table_read, rec, now)?;
    Some(if dir == 0 { b - a } else { a - b })
}

/// The predicted move of an evaluated call in `mode`: `p.hv_next` for
/// `next`; otherwise `h · v_mode` from the leader's fields (raw reads of
/// the same fields [`evaluate`] just read). NaN if they are refused.
#[must_use]
pub fn predicted_move(
    read: &impl Fn(u32) -> u32,
    veh: u32,
    args: &[u32; ARGS],
    mode: CreditMode,
    p: &Decision,
) -> f32 {
    if mode == CreditMode::Next {
        return p.hv_next;
    }
    let f = FACTS;
    let lead = args.get(f.arg_leader).copied().unwrap_or(0);
    let lr = |o: u32| f32::from_bits(read(lead.wrapping_add(o)));
    let h = f32::from_bits(read(veh.wrapping_add(f.veh_h)));
    credit_speed(
        lr(f.speed),
        lr(f.target),
        lr(f.brake),
        lr(f.accel),
        lr(f.decel),
        read(lead.wrapping_add(f.flags)),
        h,
        mode,
    )
    .map_or(f32::NAN, |s| h * s)
}

// ---------------------------------------------------------------------------
// The scope: arm, observe, fold.

/// The verify state of one session (the live one: [`scope`]).
pub struct VerifyScope<'a> {
    /// `1` while the verify mode is armed (the slot-37 stub's test).
    pub on: &'a AtomicU32,
    /// The sub-step sequence.
    pub seq: &'a SubstepSeq,
    /// The cells.
    pub cells: &'a VerifyCells,
    /// The records.
    pub table: &'a VerifyTable,
    /// The totals.
    pub stats: &'a VerifyStats,
}

impl VerifyScope<'_> {
    /// Clears the table, the cells, the totals and the sequence, and arms.
    pub fn arm(&self) {
        self.on.store(0, Ordering::Release);
        self.table.clear();
        self.cells.reset();
        self.stats.reset();
        self.seq.reset();
        self.on.store(1, Ordering::Release);
    }

    /// Disarms and clears everything (drain, after the last line).
    pub fn reset(&self) {
        self.on.store(0, Ordering::Release);
        self.table.clear();
        self.cells.reset();
        self.stats.reset();
        self.seq.reset();
    }

    /// `true` while armed.
    #[must_use]
    pub fn is_on(&self) -> bool {
        self.on.load(Ordering::Relaxed) != 0
    }

    /// Folds the frame's cells into the totals.
    pub fn fold(&self) {
        self.stats.fold(&self.cells.take());
    }

    /// One call at the site: compares the follower's record with the
    /// leader's position now, then stores `now` (or clears the record when
    /// the call computed no prediction). `seq` = the running sub-step.
    #[allow(clippy::too_many_arguments)]
    pub fn observe(
        &self,
        read: &impl Fn(u32) -> u32,
        table_read: &impl Fn(u32) -> Option<u32>,
        veh: u32,
        args: &[u32; ARGS],
        seq: u32,
        now: Option<Prediction>,
    ) {
        let f = FACTS;
        let a = |i: usize| args.get(i).copied().unwrap_or(0);
        let entry = a(f.arg_entry);
        let idx = if ptr_ok(entry) {
            read(entry.wrapping_add(f.entry_idx))
        } else {
            u32::MAX
        };
        let Some(rec) = self.table.get(idx) else {
            self.cells.bump(UNREAD_CALL);
            return;
        };
        let dir = a(f.arg_dir);
        if dir > 1 || !abi_ok(read, args) {
            self.cells.bump(UNREAD_CALL);
            rec[W_FLAGS].store(0, Ordering::Relaxed);
            return;
        }
        let (fol, lead, lidx, pos, link) = (
            a(f.arg_follower),
            a(f.arg_leader),
            a(f.arg_leader_idx),
            a(f.arg_leader_pos),
            a(f.arg_link),
        );
        let flags = rec[W_FLAGS].load(Ordering::Relaxed);
        if flags & PRESENT == 0 {
            self.cells.bump(NO_RECORD);
        } else {
            let r = |w: usize| rec[w].load(Ordering::Relaxed);
            let rseq = r(W_SEQ);
            let o = if rseq == 0 || seq == 0 {
                Outcome::NotComparable(K::Sequence)
            } else if next_seq(rseq) != seq {
                Outcome::NotComparable(K::NotPreceding)
            } else if r(W_FOL) != fol {
                Outcome::NotComparable(K::Removed)
            } else if r(W_LIDX) != lidx {
                Outcome::NotComparable(K::OtherLeader)
            } else if r(W_LEAD) != lead {
                Outcome::NotComparable(K::Removed)
            } else if r(W_LINK) != link || (flags & DIR1 != 0) != (dir == 1) {
                Outcome::NotComparable(K::OtherLink)
            } else {
                let ds = f32::from_bits(r(W_PRED));
                match observed_move(read, table_read, veh, link, dir, r(W_POS), pos) {
                    Some(obs) if ds.is_finite() => judge(obs, ds),
                    _ => Outcome::NotComparable(K::Unreadable),
                }
            };
            self.count(
                Class::from_bits(flags & CLASS_MASK),
                (flags >> REFUSED_SHIFT) & GUARD_LEADER,
                o,
            );
        }
        match now {
            Some(p) => {
                rec[W_SEQ].store(seq, Ordering::Relaxed);
                rec[W_FOL].store(fol, Ordering::Relaxed);
                rec[W_LIDX].store(lidx, Ordering::Relaxed);
                rec[W_LEAD].store(lead, Ordering::Relaxed);
                rec[W_LINK].store(link, Ordering::Relaxed);
                rec[W_POS].store(pos, Ordering::Relaxed);
                rec[W_PRED].store(p.ds.to_bits(), Ordering::Relaxed);
                rec[W_FLAGS].store(
                    PRESENT
                        | if dir == 1 { DIR1 } else { 0 }
                        | p.class as u32
                        | ((p.refused & GUARD_LEADER) << REFUSED_SHIFT),
                    Ordering::Relaxed,
                );
                self.cells.bump(at(p.class, K::Records));
            }
            None => rec[W_FLAGS].store(0, Ordering::Relaxed),
        }
    }

    /// Counts one comparison of a record of class `c` (refusing bits
    /// `refused`).
    fn count(&self, c: Class, refused: u32, o: Outcome) {
        let cl = c as usize;
        match o {
            Outcome::Ok => self.cells.bump(at(c, K::Ok)),
            Outcome::Short { by, backward } => {
                self.cells.bump(at(c, K::Short));
                if by > SHORT_BINS[0] {
                    self.cells.bump(at(c, K::ShortOver01));
                }
                if by > SHORT_BINS[1] {
                    self.cells.bump(at(c, K::ShortOver1));
                }
                if backward {
                    self.cells.bump(at(c, K::Backward));
                }
                self.cells.max(MAX_SHORT + cl, by);
                if c == Class::Refused {
                    for (i, (bit, _, _)) in LEADER_TESTS.iter().enumerate() {
                        if refused & bit != 0 {
                            self.cells.bump(GUARD_SHORT + i);
                        }
                    }
                }
            }
            Outcome::Long { by } => {
                self.cells.bump(at(c, K::Long));
                self.cells.max(MAX_LONG + cl, by);
            }
            Outcome::NotComparable(k) => self.cells.bump(at(c, k)),
        }
    }
}

/// The body of the verify stubs: [`evaluate_block`] exactly as without
/// the verify mode (the same decision, cells and table), then the
/// comparison and the record. In an OFF block of a credit run (`off`,
/// strength above 0) the decision is the §36.29 OFF path, so the
/// prediction comes from a `probe` evaluation of the same call (no cell
/// counted, nothing returned to the game): the verify mode is never
/// alternated.
#[allow(clippy::too_many_arguments)]
pub fn verify_block(
    v: &VerifyScope<'_>,
    off: bool,
    cells: &LeaderCells,
    after: &AfterTable,
    read: &impl Fn(u32) -> u32,
    table_read: &impl Fn(u32) -> Option<u32>,
    veh: u32,
    args: &[u32; ARGS],
    gap_bits: u32,
    s: &Settings,
) -> Decision {
    let d = evaluate_block(off, cells, after, read, table_read, veh, args, gap_bits, s);
    let p = if off && s.c > 0.0 {
        evaluate(
            read,
            table_read,
            veh,
            args,
            gap_bits,
            &Settings { c: 0.0, ..*s },
        )
    } else {
        d
    };
    let now = (p.eval == Eval::Evaluated).then(|| Prediction {
        class: Class::of(&d, &p),
        refused: p.refused,
        ds: predicted_move(read, veh, args, s.mode, &p),
    });
    v.observe(read, table_read, veh, args, v.seq.current(), now);
    d
}

// ---------------------------------------------------------------------------
// Totals and the line.

/// A copy of the totals.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VerifySnapshot {
    /// Counters (cells `0..VCOUNTS`).
    pub counts: [u64; VCOUNTS],
    /// Maxima (`f32` bits, `0` = none): short per class, long per class.
    pub max: [u32; VMAX],
}

impl Default for VerifySnapshot {
    fn default() -> Self {
        Self {
            counts: [0; VCOUNTS],
            max: [0; VMAX],
        }
    }
}

impl VerifySnapshot {
    /// Counter `i`.
    #[must_use]
    pub fn n(&self, i: usize) -> u64 {
        self.counts.get(i).copied().unwrap_or(0)
    }

    /// Counter `k` of class `c`.
    #[must_use]
    pub fn of(&self, c: Class, k: K) -> u64 {
        self.n(at(c, k))
    }

    /// Comparisons of class `c` (`ok + short + long`).
    #[must_use]
    pub fn compared(&self, c: Class) -> u64 {
        self.of(c, K::Ok)
            .saturating_add(self.of(c, K::Short))
            .saturating_add(self.of(c, K::Long))
    }

    /// `self − base` for the counters (saturating); the maxima are
    /// `self`'s (the hourly line passes the hour's own).
    #[must_use]
    pub fn delta(&self, base: &Self) -> Self {
        let mut d = *self;
        for (x, b) in d.counts.iter_mut().zip(base.counts) {
            *x = x.saturating_sub(b);
        }
        d
    }
}

/// 64-bit totals, the run's maxima and the current hour's.
#[derive(Debug)]
pub struct VerifyStats {
    counts: [AtomicU64; VCOUNTS],
    max_run: [AtomicU32; VMAX],
    max_hour: [AtomicU32; VMAX],
}

impl Default for VerifyStats {
    fn default() -> Self {
        Self::new()
    }
}

impl VerifyStats {
    /// Zeroed.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            counts: [const { AtomicU64::new(0) }; VCOUNTS],
            max_run: [const { AtomicU32::new(0) }; VMAX],
            max_hour: [const { AtomicU32::new(0) }; VMAX],
        }
    }

    /// Folds one frame's cells. Never inlined; every 64-bit add goes
    /// through [`add64`]; zero cells add nothing.
    #[inline(never)]
    pub fn fold(&self, c: &[u32; VCELLS]) {
        for (d, v) in self.counts.iter().zip(c) {
            if *v != 0 {
                add64(d, u64::from(*v));
            }
        }
        for (k, (run, hour)) in self.max_run.iter().zip(&self.max_hour).enumerate() {
            let v = c.get(VCOUNTS + k).copied().unwrap_or(0);
            for x in [run, hour] {
                if v > x.load(Ordering::Relaxed) {
                    x.store(v, Ordering::Relaxed);
                }
            }
        }
    }

    /// The totals and the run's maxima.
    #[must_use]
    pub fn snapshot(&self) -> VerifySnapshot {
        let mut s = VerifySnapshot::default();
        for (d, v) in s.counts.iter_mut().zip(&self.counts) {
            *d = v.load(Ordering::Relaxed);
        }
        for (d, v) in s.max.iter_mut().zip(&self.max_run) {
            *d = v.load(Ordering::Relaxed);
        }
        s
    }

    /// The current hour's maxima; starts a new hour.
    #[must_use]
    pub fn take_hour_max(&self) -> [u32; VMAX] {
        let mut m = [0u32; VMAX];
        for (d, v) in m.iter_mut().zip(&self.max_hour) {
            *d = v.swap(0, Ordering::AcqRel);
        }
        m
    }

    /// Zeroes everything.
    pub fn reset(&self) {
        for v in &self.counts {
            v.store(0, Ordering::Relaxed);
        }
        for v in self.max_run.iter().chain(&self.max_hour) {
            v.store(0, Ordering::Relaxed);
        }
    }
}

/// A maximum for the log (`none` when empty).
pub struct MaxM(pub u32);

impl core::fmt::Display for MaxM {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let x = f32::from_bits(self.0);
        if self.0 == 0 {
            f.write_str("none")
        } else if x.abs() <= 1.0e7 {
            write!(f, "{x:.3}")
        } else {
            write!(f, "{x:.3e}")
        }
    }
}

/// The body of the `leader_credit verify (...)` lines.
pub struct VerifyReport<'a> {
    /// Counters (whole run, or a delta with the hour's maxima).
    pub s: &'a VerifySnapshot,
    /// The credit mode (what `ds` predicts).
    pub mode: CreditMode,
}

impl core::fmt::Display for VerifyReport<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let s = self.s;
        write!(
            f,
            "ds = h*v' of mode {}, tol 1 mm; sub-steps {} (unknown {}); no record {}, unreadable call {}",
            self.mode.name(),
            s.n(SUBSTEPS),
            s.n(UNKNOWN),
            s.n(NO_RECORD),
            s.n(UNREAD_CALL),
        )?;
        for c in Class::ALL {
            let k = |k: K| s.of(c, k);
            let cl = c as usize;
            write!(
                f,
                "; {}: records {}, ok {}, short {} (>0.1 m {}, >1 m {}, backward {}, max {} m), long {} (max {} m), n/c: sequence {}, not preceding {}, other leader {}, other link/dir {}, removed {}, unreadable {}",
                c.name(),
                k(K::Records),
                k(K::Ok),
                k(K::Short),
                k(K::ShortOver01),
                k(K::ShortOver1),
                k(K::Backward),
                MaxM(s.max.get(cl).copied().unwrap_or(0)),
                k(K::Long),
                MaxM(s.max.get(CLASSES + cl).copied().unwrap_or(0)),
                k(K::Sequence),
                k(K::NotPreceding),
                k(K::OtherLeader),
                k(K::OtherLink),
                k(K::Removed),
                k(K::Unreadable),
            )?;
        }
        f.write_str("; refused short by guard:")?;
        for (i, (_, _, name)) in LEADER_TESTS.iter().enumerate() {
            write!(
                f,
                "{} {} {}",
                if i == 0 { "" } else { "," },
                name,
                s.n(GUARD_SHORT + i)
            )?;
        }
        Ok(())
    }
}

/// The `leader_credit verify: ...` install line body: the rule.
pub struct InstallRule {
    /// The credit mode (what `ds` predicts).
    pub mode: CreditMode,
    /// The slot-37 car-step hook is installed (the sequence source).
    pub sequence: bool,
}

impl core::fmt::Display for InstallRule {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "count only, changes nothing, never alternated; every evaluated call records ds = h*v' of mode {} (before c, the caps and the conversion), the leader, link, dir and the leader's committed position, per follower transIdx < {}; the follower's next call compares if the record is from the preceding car sub-step ({}) with the same follower, leader, link and dir: obs = the arc length between the two committed positions through the link table [[veh+0xdc]+0xa0] + link*0x50 (read fail-closed; dir 0 toward param 1, dir 1 toward 0); ok |obs - ds| <= 1 mm, short obs < ds - 1 mm, long obs > ds + 1 mm; classes: credited (result changed), refused (a guard in the mask), other; acceptance: short among credited = 0",
            self.mode.name(),
            AFTER_KEYS,
            if self.sequence {
                "sequence from the slot-37 car step: each sub-step it runs, or a pass-through dt in (2^-16, 0.1]; anything else unknown"
            } else {
                "slot-37 car step NOT installed: the sequence is unknown, every pair is n/c sequence; set SC13_CAR_STEP_SPLIT=1"
            }
        )
    }
}

// ---------------------------------------------------------------------------
// The live statics (portable; the x86 stub and the slot-37 stub use them).

/// `1` while armed.
pub static ON: AtomicU32 = AtomicU32::new(0);
/// The live sub-step sequence.
pub static SEQ: SubstepSeq = SubstepSeq::new();
/// The live cells.
pub static CELLS_V: VerifyCells = VerifyCells::new();
/// The live records.
pub static TABLE: VerifyTable = VerifyTable::new();
/// The live totals.
pub static STATS_V: VerifyStats = VerifyStats::new();

/// The live scope.
#[must_use]
pub fn scope() -> VerifyScope<'static> {
    VerifyScope {
        on: &ON,
        seq: &SEQ,
        cells: &CELLS_V,
        table: &TABLE,
        stats: &STATS_V,
    }
}

/// `true` while the live verify mode is armed (one atomic load).
#[must_use]
pub fn live_on() -> bool {
    ON.load(Ordering::Relaxed) != 0
}

/// Slot-37 stub, cartraffic, before a sub-step it runs (split piece).
pub fn on_substep() {
    if live_on() {
        SEQ.substep(&CELLS_V);
    }
}

/// Slot-37 stub, cartraffic, before a §36.16 extra piece: unknown.
pub fn on_unknown() {
    if live_on() {
        SEQ.unknown(&CELLS_V);
    }
}

/// Slot-37 stub, cartraffic, before a pass-through original with `dt`.
pub fn on_pass(dt: f32) {
    if live_on() {
        SEQ.pass(dt, &CELLS_V);
    }
}

#[cfg(test)]
mod tests;
