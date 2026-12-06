//! Many-to-many `(Wealth, Education)` origin-destination assignment.
//!
//! GlassBox sends a worker to whatever open job its agent finds first. That
//! cannot express "this house sends 12 workers to the factory and 4 to the
//! nuclear plant", and it cannot give educated workers to the buildings that
//! need them.
//!
//! [`OdMatcher`] solves a capacity-constrained transportation problem per
//! wealth level with a fast greedy approximation:
//!
//! 1. Build a spatial grid of destinations with remaining capacity.
//! 2. Give each origin its `K` nearest candidate destinations.
//! 3. Run round-robin rounds: each origin takes a small chunk from its nearest
//!    candidate that still has capacity. Chunking spreads a building's
//!    workers over several workplaces (many-to-many splits) and keeps the
//!    result fair between buildings.
//! 4. Origins whose candidates are all full fall back to a ring search.
//!
//! Priority passes run first so that educated houses fill `requires_educated`
//! workplaces (Nuclear Plants, High-Tech factories) before anyone else.
//!
//! The output is a per-building split list (`Vec<OdSplit { target, quota }>`
//! semantics, stored as compact CSR), a mirrored evening return-home list, and
//! separate Student and Trade/Freight layers. [`ShiftDispatcher`] consumes the
//! quotas at spawn time and falls back instantly if a target is bulldozed.
//!
//! The grid tracks, per cell, how many destinations still have capacity.
//! Ring scans skip full cells, the grid is rebuilt from live destinations
//! once most are full, and a search stops at once when the bounding box of
//! the live destinations is out of range. Searches stay exact, so these
//! speedups never change the plan. [`OdMatcher::solve_with_cancel`] polls a
//! cancel callback and leaves the previous plan untouched when cancelled.
//!
//! [`IncrementalOd`] keeps a plan up to date from [`OdDelta`]s (demolished,
//! upgraded, downgraded and new buildings) without a full re-solve and
//! without moving the commutes of untouched buildings; see its module docs.
//! [`ShiftDispatcher::rebase`] carries a running shift over to the updated
//! plan.
//!
//! Distances are Manhattan metres between building positions. Phase 3 can swap
//! in flow-field costs without changing the outputs.
//!
//! [`OdMatcher::solve_with_economics`] is the opt-in economics-aware variant:
//! the same passes and outputs, but each origin ranks its candidate
//! workplaces by net job utility (salary minus the cheapest wealth-tiered
//! commute, see [`crate::commute_econ`]) instead of by distance.

use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::flow_field::SolveError;
use crate::graph::{EdgeHandle, GraphStamp};
use crate::util::{HeapBytes, to_u32};

mod econ;
mod incremental;

pub use econ::{
    CommuteModel, DistanceCommuteModel, EconInputs, EconMatchConfig, EconStats, WorkplaceEcon,
};
pub use incremental::{DeltaReport, IncrementalOd, OdDelta};

/// Process-wide plan epoch clock: every solved plan gets a new epoch, so a
/// dispatcher never consumes quotas of a plan it did not start.
static PLAN_EPOCH: AtomicU64 = AtomicU64::new(0);

fn next_plan_epoch() -> u64 {
    PLAN_EPOCH.fetch_add(1, Ordering::Relaxed).saturating_add(1)
}

/// Generational handle to a building.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct BuildingHandle {
    /// Slot in the building table.
    pub slot: u32,
    /// Slot generation.
    pub generation: u32,
}

impl BuildingHandle {
    /// "No building": owner of vacant rows. Never a live building.
    pub const NONE: Self = Self {
        slot: u32::MAX,
        generation: u32::MAX,
    };
}

/// Wealth level (`W1` = low, `W3` = high).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Wealth {
    /// Low wealth.
    W1 = 0,
    /// Medium wealth.
    W2 = 1,
    /// High wealth.
    W3 = 2,
}

impl Wealth {
    /// All wealth levels, low to high.
    pub const ALL: [Self; 3] = [Self::W1, Self::W2, Self::W3];

    /// Array index of the level.
    #[must_use]
    pub const fn index(self) -> usize {
        self as usize
    }

    const fn from_index(i: u8) -> Self {
        match i {
            0 => Self::W1,
            1 => Self::W2,
            _ => Self::W3,
        }
    }
}

/// Building-level education tier.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum EducationTier {
    /// No completed education.
    Uneducated = 0,
    /// High school.
    HighSchool = 1,
    /// University.
    University = 2,
}

/// A residential building (origin of workers and students).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Residence {
    /// Building handle.
    pub id: BuildingHandle,
    /// Road edge the building fronts.
    pub edge: EdgeHandle,
    /// Position in metres.
    pub pos: [i32; 2],
    /// Workers per wealth level (`W1`, `W2`, `W3`).
    pub workers: [u32; 3],
    /// Education tier of the building's workers.
    pub education: EducationTier,
    /// Students living in the building.
    pub students: u32,
}

/// Kind of workplace.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WorkplaceKind {
    /// Shops and services.
    Commercial,
    /// Factories.
    Industrial,
    /// Offices.
    Office,
    /// High-tech factories.
    HighTech,
    /// Nuclear power plants.
    NuclearPlant,
    /// City services (schools, hospitals, utilities).
    Civic,
}

/// A building that offers jobs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Workplace {
    /// Building handle.
    pub id: BuildingHandle,
    /// Road edge the building fronts.
    pub edge: EdgeHandle,
    /// Position in metres.
    pub pos: [i32; 2],
    /// Jobs per wealth level (`JobsW1`, `JobsW2`, `JobsW3`).
    pub jobs: [u32; 3],
    /// Kind of workplace.
    pub kind: WorkplaceKind,
    /// Educated workers get priority (Nuclear Plants, High-Tech).
    pub requires_educated: bool,
}

/// A school (destination of students).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct School {
    /// Building handle.
    pub id: BuildingHandle,
    /// Road edge the building fronts.
    pub edge: EdgeHandle,
    /// Position in metres.
    pub pos: [i32; 2],
    /// Student seats.
    pub seats: u32,
}

/// A producer of freight.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FreightSource {
    /// Building handle.
    pub id: BuildingHandle,
    /// Road edge the building fronts.
    pub edge: EdgeHandle,
    /// Position in metres.
    pub pos: [i32; 2],
    /// Good type.
    pub good: u8,
    /// Truckloads per shift.
    pub units: u32,
}

/// A consumer of freight.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FreightSink {
    /// Building handle.
    pub id: BuildingHandle,
    /// Road edge the building fronts.
    pub edge: EdgeHandle,
    /// Position in metres.
    pub pos: [i32; 2],
    /// Good type.
    pub good: u8,
    /// Truckloads wanted per shift.
    pub demand: u32,
}

/// One entry of a split list: send `quota` agents to `target`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OdSplit {
    /// Destination building.
    pub target: BuildingHandle,
    /// Index of the destination in the solver input slice.
    pub target_index: u32,
    /// Agents per shift.
    pub quota: u32,
    /// Wealth level of the agents (W1 for students and freight).
    pub wealth: Wealth,
}

/// Which layer of an [`OdPlan`] a [`SplitTable`] is.
///
/// All five tables of a plan share one epoch, so a [`ShiftDispatcher`]
/// checks the kind too: a shift started on `morning` never consumes
/// `evening` or `school_morning` quotas.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum TableKind {
    /// [`OdPlan::morning`].
    #[default]
    Morning,
    /// [`OdPlan::evening`].
    Evening,
    /// [`OdPlan::school_morning`].
    SchoolMorning,
    /// [`OdPlan::school_evening`].
    SchoolEvening,
    /// [`OdPlan::freight`].
    Freight,
}

/// Compact per-building split lists (CSR: one row per building).
///
/// Each table carries the epoch of the plan it belongs to, its
/// [`TableKind`] and the handle of the building that owns each row, so a
/// dispatcher can refuse quotas of an older plan, of another layer, or of a
/// demolished (or rebuilt) origin building.
#[derive(Clone, Debug, Default)]
pub struct SplitTable {
    offsets: Vec<u32>,
    splits: Vec<OdSplit>,
    row_owners: Vec<BuildingHandle>,
    epoch: u64,
    kind: TableKind,
    stamp: Option<GraphStamp>,
}

impl SplitTable {
    /// Layer of the plan this table is.
    #[must_use]
    pub fn kind(&self) -> TableKind {
        self.kind
    }

    /// Epoch of the plan this table belongs to (0 = never solved).
    #[must_use]
    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    /// Road-graph stamp the plan was made for, if the caller recorded one.
    #[must_use]
    pub fn stamp(&self) -> Option<GraphStamp> {
        self.stamp
    }

    /// Building that owns `row` (the origin of its splits).
    #[must_use]
    pub fn row_owner(&self, row: u32) -> Option<BuildingHandle> {
        self.row_owners.get(row as usize).copied()
    }

    /// Number of rows (buildings).
    #[must_use]
    pub fn rows(&self) -> u32 {
        to_u32(self.offsets.len().saturating_sub(1)).unwrap_or(0)
    }

    /// Index range of `row` in [`SplitTable::all`].
    #[must_use]
    pub fn row_range(&self, row: u32) -> Range<usize> {
        let r = row as usize;
        let Some(next) = r.checked_add(1) else {
            return 0..0;
        };
        match (self.offsets.get(r), self.offsets.get(next)) {
            (Some(&a), Some(&b)) if a <= b => a as usize..b as usize,
            _ => 0..0,
        }
    }

    /// Split list of `row`.
    #[must_use]
    pub fn splits_for(&self, row: u32) -> &[OdSplit] {
        self.splits.get(self.row_range(row)).unwrap_or(&[])
    }

    /// All splits, row-major.
    #[must_use]
    pub fn all(&self) -> &[OdSplit] {
        &self.splits
    }

    /// Sum of all quotas.
    #[must_use]
    pub fn total_quota(&self) -> u64 {
        self.splits.iter().map(|s| u64::from(s.quota)).sum()
    }

    /// Heap bytes owned.
    #[must_use]
    pub fn heap_bytes(&self) -> u64 {
        self.offsets.heap_bytes() + self.splits.heap_bytes() + self.row_owners.heap_bytes()
    }
}

/// Assignment statistics.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OdStats {
    /// Workers in all residences.
    pub workers_total: u64,
    /// Workers with an assigned workplace.
    pub workers_matched: u64,
    /// Jobs in all workplaces.
    pub jobs_total: u64,
    /// Jobs in `requires_educated` workplaces.
    pub educated_jobs_total: u64,
    /// `requires_educated` jobs filled by educated workers.
    pub educated_jobs_by_educated: u64,
    /// `requires_educated` jobs filled by uneducated workers (fallback pass).
    pub educated_jobs_by_uneducated: u64,
    /// Unmatched workers per wealth level.
    pub unmatched_by_wealth: [u64; 3],
    /// Students in all residences.
    pub students_total: u64,
    /// Students with a school seat.
    pub students_matched: u64,
    /// Freight units offered.
    pub freight_total: u64,
    /// Freight units with a consumer.
    pub freight_matched: u64,
}

/// All OD layers for one shift.
#[derive(Clone, Debug)]
pub struct OdPlan {
    /// Morning commute: one row per residence, targets are workplaces.
    pub morning: SplitTable,
    /// Evening return: one row per workplace, targets are residences.
    pub evening: SplitTable,
    /// Students: one row per residence, targets are schools.
    pub school_morning: SplitTable,
    /// Students returning: one row per school, targets are residences.
    pub school_evening: SplitTable,
    /// Freight: one row per source, targets are sinks.
    pub freight: SplitTable,
    /// Statistics.
    pub stats: OdStats,
    /// Monotonic, process-unique plan epoch (0 = never solved).
    pub epoch: u64,
    /// Road-graph stamp the plan was made for, if recorded.
    pub stamp: Option<GraphStamp>,
}

impl Default for OdPlan {
    fn default() -> Self {
        let mut plan = Self {
            morning: SplitTable::default(),
            evening: SplitTable::default(),
            school_morning: SplitTable::default(),
            school_evening: SplitTable::default(),
            freight: SplitTable::default(),
            stats: OdStats::default(),
            epoch: 0,
            stamp: None,
        };
        plan.set_kinds();
        plan
    }
}

impl OdPlan {
    /// Gives every table its layer kind.
    fn set_kinds(&mut self) {
        let kinds = [
            TableKind::Morning,
            TableKind::Evening,
            TableKind::SchoolMorning,
            TableKind::SchoolEvening,
            TableKind::Freight,
        ];
        for (t, kind) in self.tables_mut().into_iter().zip(kinds) {
            t.kind = kind;
        }
    }

    /// Records the road-graph stamp the plan was made for (on every table).
    pub fn set_stamp(&mut self, stamp: Option<GraphStamp>) {
        self.stamp = stamp;
        for t in self.tables_mut() {
            t.stamp = stamp;
        }
    }

    /// Gives every table a new process-unique epoch and clears the stamp.
    fn bump_epoch(&mut self) {
        self.epoch = next_plan_epoch();
        self.stamp = None;
        let epoch = self.epoch;
        for t in self.tables_mut() {
            t.epoch = epoch;
            t.stamp = None;
        }
        self.set_kinds();
    }

    fn tables_mut(&mut self) -> [&mut SplitTable; 5] {
        [
            &mut self.morning,
            &mut self.evening,
            &mut self.school_morning,
            &mut self.school_evening,
            &mut self.freight,
        ]
    }

    /// Heap bytes owned.
    #[must_use]
    pub fn heap_bytes(&self) -> u64 {
        self.morning.heap_bytes()
            + self.evening.heap_bytes()
            + self.school_morning.heap_bytes()
            + self.school_evening.heap_bytes()
            + self.freight.heap_bytes()
    }
}

/// Matcher settings.
#[derive(Clone, Copy, Debug)]
pub struct OdConfig {
    /// Agents an origin takes per round-robin turn.
    pub chunk: u32,
    /// Candidate destinations per origin.
    pub candidates: u32,
    /// Spatial grid cell size in metres.
    pub cell_m: i32,
    /// Origins never take a destination farther than this (Manhattan metres).
    pub max_distance_m: u32,
    /// Lowest tier that counts as educated.
    pub educated_threshold: EducationTier,
    /// Let uneducated workers fill leftover `requires_educated` jobs.
    pub allow_uneducated_fallback: bool,
}

impl Default for OdConfig {
    fn default() -> Self {
        Self {
            chunk: 4,
            candidates: 12,
            cell_m: 256,
            max_distance_m: 12_000,
            educated_threshold: EducationTier::HighSchool,
            allow_uneducated_fallback: true,
        }
    }
}

/// Origins between two cancel checks in the candidate and fallback loops.
const CANCEL_EVERY: usize = 256;

/// Optional candidate ranker of the worker passes:
/// `(residence index, workplace index, wealth tag) -> utility` (higher is
/// better). `None` keeps the plain nearest-first order.
type Ranker<'a, 'f> = Option<&'a mut (dyn FnMut(u32, u32, u8) -> f32 + 'f)>;

/// Grids with at most this many items are searched linearly.
const LINEAR_SCAN_MAX: usize = 64;

/// Cells per side of a coarse block (live counts for skipping empty areas).
const COARSE: i32 = 4;

#[derive(Clone, Copy, Debug)]
struct Assign {
    sup: u32,
    dem: u32,
    qty: u32,
    tag: u8,
}

/// Which side of a transportation pass acts as the origin.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Orient {
    /// Suppliers pick destinations (full solve).
    Supply,
    /// The side with less remaining quantity picks (incremental re-match):
    /// a few freed jobs pick their nearest idle workers, not the other way.
    Scarce,
}

/// Manhattan distance in metres.
fn manhattan(a: [i32; 2], b: [i32; 2]) -> u32 {
    a[0].abs_diff(b[0]).saturating_add(a[1].abs_diff(b[1]))
}

/// Keeps `out` as the `k` smallest `(distance, item)` pairs, ascending.
fn offer(out: &mut Vec<(u32, u32)>, k: usize, d: u32, item: u32) {
    if out.len() < k || out.last().is_some_and(|&last| (d, item) < last) {
        let at = out.partition_point(|&e| e < (d, item));
        out.insert(at, (d, item));
        out.truncate(k);
    }
}

/// Uniform grid over the destinations of one pass.
///
/// Each cell keeps its items with capacity left as a prefix of its item
/// range (`live` items long): [`SpatialGrid::deplete`] swaps a full item out
/// of the prefix in O(1), so ring scans touch live items only and skip empty
/// cells. When most items are full, [`SpatialGrid::compact_if_sparse`]
/// rebuilds the grid from the live items. Search results are exact (global
/// `(distance, index)` order), so neither step changes the plan.
#[derive(Clone, Debug, Default)]
struct SpatialGrid {
    origin: [i32; 2],
    hi: [i32; 2],
    cell: i32,
    cell_req: i32,
    w: i32,
    h: i32,
    start: Vec<u32>,
    items: Vec<u32>,
    /// Position of each item id in `items` (`u32::MAX` = not in the grid).
    at: Vec<u32>,
    live: Vec<u32>,
    live_total: usize,
    /// Coarse blocks per row, and live items per coarse block.
    cw: i32,
    clive: Vec<u32>,
    spare: Vec<u32>,
}

impl SpatialGrid {
    /// Builds the grid over `list`. Every item of `list` must have capacity.
    fn build(&mut self, list: &[u32], pos: &[[i32; 2]], cell_m: i32) {
        let mut lo = [i32::MAX; 2];
        let mut hi = [i32::MIN; 2];
        for &i in list {
            let p = pos[i as usize];
            for a in 0..2 {
                lo[a] = lo[a].min(p[a]);
                hi[a] = hi[a].max(p[a]);
            }
        }
        if list.is_empty() {
            lo = [0, 0];
            hi = [0, 0];
        }
        self.cell_req = cell_m.max(1);
        let mut cell = self.cell_req;
        // Keep the grid small (<= 2^20 cells) even for huge or sparse inputs.
        let span = |c: i32| {
            let w = (i64::from(hi[0]) - i64::from(lo[0])) / i64::from(c) + 1;
            let h = (i64::from(hi[1]) - i64::from(lo[1])) / i64::from(c) + 1;
            (w, h)
        };
        // Saturating: extreme coordinates span up to 2^32 cells per axis.
        while cell < i32::MAX && {
            let (w, h) = span(cell);
            w.saturating_mul(h) > 1 << 20
        } {
            cell = cell.saturating_mul(2);
        }
        let (w, h) = span(cell);
        self.origin = lo;
        self.hi = hi;
        self.cell = cell;
        // Both are <= 2^20 here.
        self.w = i32::try_from(w).unwrap_or(1);
        self.h = i32::try_from(h).unwrap_or(1);
        let cells = (self.w * self.h) as usize;
        self.start.clear();
        self.start.resize(cells + 1, 0);
        for &i in list {
            let c = self.cell_index(pos[i as usize]);
            self.start[c + 1] += 1;
        }
        self.live.clear();
        self.live.extend(self.start[1..].iter().copied());
        self.live_total = list.len();
        self.cw = (self.w + COARSE - 1) / COARSE;
        let ch = (self.h + COARSE - 1) / COARSE;
        self.clive.clear();
        self.clive.resize((self.cw * ch) as usize, 0);
        for &i in list {
            let (cx, cy) = self.cell_xy(pos[i as usize]);
            self.clive[((cy / COARSE) * self.cw + cx / COARSE) as usize] += 1;
        }
        for c in 0..cells {
            self.start[c + 1] += self.start[c];
        }
        self.items.clear();
        self.items.resize(list.len(), 0);
        // Fill using `start` as a cursor, then shift back.
        for &i in list {
            let c = self.cell_index(pos[i as usize]);
            let at = self.start[c] as usize;
            self.items[at] = i;
            self.start[c] += 1;
        }
        for c in (1..=cells).rev() {
            self.start[c] = self.start[c - 1];
        }
        self.start[0] = 0;
        self.at.clear();
        self.at.resize(pos.len(), u32::MAX);
        for (n, &i) in (0u32..).zip(&self.items) {
            if let Some(a) = self.at.get_mut(i as usize) {
                *a = n;
            }
        }
    }

    /// Records that `item` (at `p`) ran out of capacity: it leaves the live
    /// prefix of its cell.
    fn deplete(&mut self, item: u32, p: [i32; 2]) {
        let c = self.cell_index(p);
        let (Some(&from), Some(&live), Some(&n)) = (
            self.start.get(c),
            self.live.get(c),
            self.at.get(item as usize),
        ) else {
            return;
        };
        if live == 0 || n < from || n >= from + live {
            return;
        }
        let last = from + live - 1;
        let moved = self.items[last as usize];
        self.items.swap(n as usize, last as usize);
        self.at[moved as usize] = n;
        self.at[item as usize] = last;
        self.live[c] = live - 1;
        self.live_total = self.live_total.saturating_sub(1);
        let (cx, cy) = self.cell_xy(p);
        if let Some(l) = self
            .clive
            .get_mut(((cy / COARSE) * self.cw + cx / COARSE) as usize)
        {
            *l = l.saturating_sub(1);
        }
    }

    /// Rebuilds the grid from its live items once most of them are full.
    fn compact_if_sparse(&mut self, rem: &[u32], pos: &[[i32; 2]]) {
        if self.items.len() <= LINEAR_SCAN_MAX || self.live_total * 2 >= self.items.len() {
            return;
        }
        let mut spare = std::mem::take(&mut self.spare);
        spare.clear();
        spare.extend(self.items.iter().copied().filter(|&i| rem[i as usize] > 0));
        // Ascending ids keep the rebuilt cells in a canonical order.
        spare.sort_unstable();
        self.build(&spare, pos, self.cell_req);
        self.spare = spare;
    }

    fn cell_xy(&self, p: [i32; 2]) -> (i32, i32) {
        let cx = ((i64::from(p[0]) - i64::from(self.origin[0])) / i64::from(self.cell))
            .clamp(0, i64::from(self.w - 1));
        let cy = ((i64::from(p[1]) - i64::from(self.origin[1])) / i64::from(self.cell))
            .clamp(0, i64::from(self.h - 1));
        // Clamped into 0..w and 0..h, which are i32.
        (
            i32::try_from(cx).unwrap_or(0),
            i32::try_from(cy).unwrap_or(0),
        )
    }

    fn cell_index(&self, p: [i32; 2]) -> usize {
        let (cx, cy) = self.cell_xy(p);
        (cy * self.w + cx) as usize
    }

    /// Lower bound of the distance from `p` to any item (bounding box).
    fn box_distance(&self, p: [i32; 2]) -> u32 {
        let axis = |a: usize| {
            if p[a] < self.origin[a] {
                p[a].abs_diff(self.origin[a])
            } else if p[a] > self.hi[a] {
                p[a].abs_diff(self.hi[a])
            } else {
                0
            }
        };
        axis(0).saturating_add(axis(1))
    }

    /// Up to `k` nearest items with `rem > 0` within `max_dist`, ascending by
    /// `(distance, index)`.
    ///
    /// Rings of cells grow around the cell of `p` (clamped into the grid).
    /// Each side of a ring is cut to the cells whose rectangle is within the
    /// current search budget (a Manhattan diamond), and runs skip whole
    /// coarse blocks without live items.
    fn nearest(
        &self,
        p: [i32; 2],
        k: usize,
        pos: &[[i32; 2]],
        rem: &[u32],
        max_dist: u32,
        out: &mut Vec<(u32, u32)>,
    ) {
        out.clear();
        // Manhattan distance splits exactly at the box: for every item q,
        // d(p, q) = d(p, box) + d(clamp(p), q). Rings are counted from the
        // clamped cell, so `base` lifts every ring bound.
        let base = self.box_distance(p);
        if self.live_total == 0 || k == 0 || base > max_dist {
            return;
        }
        if self.items.len() <= LINEAR_SCAN_MAX {
            for &item in &self.items {
                if rem[item as usize] == 0 {
                    continue;
                }
                let d = manhattan(p, pos[item as usize]);
                if d <= max_dist {
                    offer(out, k, d, item);
                }
            }
            return;
        }
        let q = Query {
            p,
            k,
            pos,
            rem,
            max_dist,
        };
        let (cx, cy) = self.cell_xy(p);
        let max_r = self.w.max(self.h);
        for r in 0..=max_r {
            let ring =
                u32::try_from(i64::from(r - 1).max(0) * i64::from(self.cell)).unwrap_or(u32::MAX);
            if base.saturating_add(ring) > q.budget(out) {
                break;
            }
            // Top and bottom rows of the ring (one row for ring 0).
            let rows = if r == 0 { 1 } else { 2 };
            for y in [cy - r, cy + r].into_iter().take(rows) {
                if y < 0 || y >= self.h {
                    continue;
                }
                let budget = q.budget(out);
                let ly = self.axis_gap(p[1], y, 1);
                if ly > budget {
                    continue;
                }
                let span = budget - ly;
                let xa = (cx - r)
                    .max(0)
                    .max(self.cell_floor(p[0], -i64::from(span), 0));
                let xb = (cx + r)
                    .min(self.w - 1)
                    .min(self.cell_floor(p[0], i64::from(span), 0));
                self.scan_run(xa, xb, y, true, &q, out);
            }
            // Left and right columns, without the corners.
            if r == 0 {
                continue;
            }
            for x in [cx - r, cx + r] {
                if x < 0 || x >= self.w {
                    continue;
                }
                let budget = q.budget(out);
                let lx = self.axis_gap(p[0], x, 0);
                if lx > budget {
                    continue;
                }
                let span = budget - lx;
                let ya = (cy - r + 1)
                    .max(0)
                    .max(self.cell_floor(p[1], -i64::from(span), 1));
                let yb =
                    (cy + r - 1)
                        .min(self.h - 1)
                        .min(self.cell_floor(p[1], i64::from(span), 1));
                self.scan_run(ya, yb, x, false, &q, out);
            }
            // The ring covers the whole grid: nothing is left to scan.
            if cx - r <= 0 && cy - r <= 0 && cx + r >= self.w - 1 && cy + r >= self.h - 1 {
                break;
            }
        }
    }

    /// Gap between coordinate `v` and cell `i` along `axis` (0 if inside).
    fn axis_gap(&self, v: i32, i: i32, axis: usize) -> u32 {
        let lo = i64::from(self.origin[axis]) + i64::from(i) * i64::from(self.cell);
        let hi = lo + i64::from(self.cell) - 1;
        let v = i64::from(v);
        u32::try_from((lo - v).max(v - hi).max(0)).unwrap_or(u32::MAX)
    }

    /// Cell index of `v + delta` along `axis`, unclamped (saturated to i32).
    fn cell_floor(&self, v: i32, delta: i64, axis: usize) -> i32 {
        let c =
            (i64::from(v) + delta - i64::from(self.origin[axis])).div_euclid(i64::from(self.cell));
        i32::try_from(c.clamp(i64::from(i32::MIN), i64::from(i32::MAX))).unwrap_or(0)
    }

    /// Scans cells `a..=b` of row `fixed` (`along_x`) or column `fixed`,
    /// skipping coarse blocks without live items.
    fn scan_run(
        &self,
        a: i32,
        b: i32,
        fixed: i32,
        along_x: bool,
        q: &Query<'_>,
        out: &mut Vec<(u32, u32)>,
    ) {
        let mut i = a;
        while i <= b {
            let (x, y) = if along_x { (i, fixed) } else { (fixed, i) };
            let block = (y / COARSE) * self.cw + x / COARSE;
            if self.clive.get(block as usize).is_none_or(|&l| l == 0) {
                // Jump to the first cell of the next coarse block.
                i = (i / COARSE + 1) * COARSE;
                continue;
            }
            self.scan_cell(x, y, q, out);
            i += 1;
        }
    }

    fn scan_cell(&self, x: i32, y: i32, q: &Query<'_>, out: &mut Vec<(u32, u32)>) {
        let c = (y * self.w + x) as usize;
        let live = self.live.get(c).copied().unwrap_or(0) as usize;
        if live == 0 {
            return;
        }
        // Exact lower bound from `p` to the cell rectangle: skip cells that
        // cannot beat the current k-th best or are out of range.
        let lb = self
            .axis_gap(q.p[0], x, 0)
            .saturating_add(self.axis_gap(q.p[1], y, 1));
        if lb > q.budget(out) {
            return;
        }
        let from = self.start[c] as usize;
        for &item in &self.items[from..from + live] {
            if q.rem[item as usize] == 0 {
                continue;
            }
            let d = manhattan(q.p, q.pos[item as usize]);
            if d <= q.max_dist {
                offer(out, q.k, d, item);
            }
        }
    }
}

/// One nearest-items query.
struct Query<'a> {
    p: [i32; 2],
    k: usize,
    pos: &'a [[i32; 2]],
    rem: &'a [u32],
    max_dist: u32,
}

impl Query<'_> {
    /// Largest distance that can still enter `out`.
    fn budget(&self, out: &[(u32, u32)]) -> u32 {
        match out.last() {
            Some(&(d, _)) if out.len() >= self.k => d.min(self.max_dist),
            _ => self.max_dist,
        }
    }
}

/// Amounts already assigned per row and wealth level (index 0 for the
/// student and freight layers). The empty usage means "nothing assigned".
#[derive(Clone, Debug, Default)]
struct Usage {
    sup: Vec<[u32; 3]>,
    dem: Vec<[u32; 3]>,
}

impl Usage {
    fn sup(&self, i: usize, wi: usize) -> u32 {
        self.sup.get(i).map_or(0, |u| u[wi])
    }

    fn dem(&self, j: usize, wi: usize) -> u32 {
        self.dem.get(j).map_or(0, |u| u[wi])
    }

    fn heap_bytes(&self) -> u64 {
        self.sup.heap_bytes() + self.dem.heap_bytes()
    }
}

/// Reusable OD solver.
///
/// [`OdMatcher::solve_with_cancel`] runs the full assignment;
/// [`IncrementalOd`] keeps a plan and updates it from [`OdDelta`]s.
#[derive(Clone, Debug, Default)]
pub struct OdMatcher {
    sup_rem: Vec<u32>,
    dem_rem: Vec<u32>,
    sup_list: Vec<u32>,
    dem_list: Vec<u32>,
    sup_pos: Vec<[i32; 2]>,
    dem_pos: Vec<[i32; 2]>,
    grid: SpatialGrid,
    cand: Vec<u32>,
    cand_off: Vec<u32>,
    cursor: Vec<u32>,
    active: Vec<u32>,
    last: Vec<u32>,
    knn: Vec<(u32, u32)>,
    assigns: Vec<Assign>,
    work: Vec<Assign>,
    study: Vec<Assign>,
    freight: Vec<Assign>,
    /// `(utility, distance, target)` scratch of the economics ranker.
    ranked: Vec<(f32, u32, u32)>,
    /// Transit-option scratch of the economics ranker.
    econ_transit: Vec<crate::commute_econ::TransitOption>,
}

impl OdMatcher {
    /// Creates a matcher with empty scratch buffers.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Solves every OD layer into `out`, reusing its buffers.
    ///
    /// Convenience wrapper of [`OdMatcher::solve_with_cancel`] that never
    /// cancels.
    #[allow(clippy::too_many_arguments)]
    pub fn solve(
        &mut self,
        residences: &[Residence],
        workplaces: &[Workplace],
        schools: &[School],
        sources: &[FreightSource],
        sinks: &[FreightSink],
        cfg: &OdConfig,
        out: &mut OdPlan,
    ) {
        // A solve that never cancels cannot fail.
        let _ = self.solve_with_cancel(
            residences,
            workplaces,
            schools,
            sources,
            sinks,
            cfg,
            out,
            &|| false,
        );
    }

    /// Solves every OD layer into `out`, reusing its buffers, and polls
    /// `cancel` between passes and every few hundred origins.
    ///
    /// Row `i` of a table belongs to element `i` of the matching input slice,
    /// and `target_index` indexes the target slice.
    ///
    /// # Errors
    /// [`SolveError::Cancelled`] if `cancel` returned `true`. `out` is then
    /// left exactly as it was.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_with_cancel<C: Fn() -> bool + ?Sized>(
        &mut self,
        residences: &[Residence],
        workplaces: &[Workplace],
        schools: &[School],
        sources: &[FreightSource],
        sinks: &[FreightSink],
        cfg: &OdConfig,
        out: &mut OdPlan,
        cancel: &C,
    ) -> Result<(), SolveError> {
        self.solve_layers(
            residences, workplaces, schools, sources, sinks, cfg, out, None, cancel,
        )
    }

    /// Full solve of every layer; `rank` (if any) orders worker candidates.
    #[allow(clippy::too_many_arguments)]
    fn solve_layers<C: Fn() -> bool + ?Sized>(
        &mut self,
        residences: &[Residence],
        workplaces: &[Workplace],
        schools: &[School],
        sources: &[FreightSource],
        sinks: &[FreightSink],
        cfg: &OdConfig,
        out: &mut OdPlan,
        rank: Ranker<'_, '_>,
        cancel: &C,
    ) -> Result<(), SolveError> {
        let none = Usage::default();
        self.match_workers(
            residences,
            workplaces,
            cfg,
            &none,
            Orient::Supply,
            rank,
            cancel,
        )?;
        std::mem::swap(&mut self.assigns, &mut self.work);
        self.match_students(residences, schools, cfg, &none, Orient::Supply, cancel)?;
        std::mem::swap(&mut self.assigns, &mut self.study);
        self.match_freight(sources, sinks, cfg, &none, Orient::Supply, cancel)?;
        std::mem::swap(&mut self.assigns, &mut self.freight);
        let tables = Tables {
            residences,
            workplaces,
            schools,
            sources,
            sinks,
        };
        tables.write_workers(&self.work, cfg, out);
        tables.write_students(&self.study, out);
        tables.write_freight(&self.freight, out);
        out.bump_epoch();
        Ok(())
    }

    /// Matches workers left after `used` (all passes, every wealth level)
    /// into `self.assigns`.
    #[allow(clippy::too_many_arguments)]
    fn match_workers<C: Fn() -> bool + ?Sized>(
        &mut self,
        residences: &[Residence],
        workplaces: &[Workplace],
        cfg: &OdConfig,
        used: &Usage,
        orient: Orient,
        mut rank: Ranker<'_, '_>,
        cancel: &C,
    ) -> Result<(), SolveError> {
        self.assigns.clear();
        self.sup_pos.clear();
        self.sup_pos.extend(residences.iter().map(|r| r.pos));
        self.dem_pos.clear();
        self.dem_pos.extend(workplaces.iter().map(|w| w.pos));

        for wealth in Wealth::ALL {
            let wi = wealth.index();
            let tag = wealth as u8;
            self.sup_rem.clear();
            self.sup_rem.extend(
                (0..)
                    .zip(residences)
                    .map(|(i, r)| r.workers[wi].saturating_sub(used.sup(i, wi))),
            );
            self.dem_rem.clear();
            self.dem_rem.extend(
                (0..)
                    .zip(workplaces)
                    .map(|(j, w)| w.jobs[wi].saturating_sub(used.dem(j, wi))),
            );
            if self.sup_rem.iter().all(|&v| v == 0) || self.dem_rem.iter().all(|&v| v == 0) {
                continue;
            }

            // Pass A: educated tiers, highest first, into requires_educated jobs.
            for tier in [
                EducationTier::University,
                EducationTier::HighSchool,
                EducationTier::Uneducated,
            ] {
                if tier < cfg.educated_threshold {
                    break;
                }
                self.dem_list.clear();
                self.dem_list.extend(
                    index_range(workplaces.len())
                        .filter(|&j| workplaces[j as usize].requires_educated),
                );
                self.sup_list.clear();
                self.sup_list.extend(
                    index_range(residences.len())
                        .filter(|&i| residences[i as usize].education == tier),
                );
                self.run_pass(cfg, tag, orient, rank.as_deref_mut(), cancel)?;
            }

            // Pass B: everyone left into ordinary jobs.
            self.sup_list.clear();
            self.sup_list.extend(index_range(residences.len()));
            self.dem_list.clear();
            self.dem_list.extend(
                index_range(workplaces.len())
                    .filter(|&j| !workplaces[j as usize].requires_educated),
            );
            self.run_pass(cfg, tag, orient, rank.as_deref_mut(), cancel)?;

            // Pass C: optional fallback into leftover requires_educated jobs.
            if cfg.allow_uneducated_fallback {
                self.sup_list.clear();
                self.sup_list.extend(index_range(residences.len()));
                self.dem_list.clear();
                self.dem_list.extend(
                    index_range(workplaces.len())
                        .filter(|&j| workplaces[j as usize].requires_educated),
                );
                self.run_pass(cfg, tag, orient, rank.as_deref_mut(), cancel)?;
            }
        }
        Ok(())
    }

    /// Matches students left after `used` into `self.assigns`.
    fn match_students<C: Fn() -> bool + ?Sized>(
        &mut self,
        residences: &[Residence],
        schools: &[School],
        cfg: &OdConfig,
        used: &Usage,
        orient: Orient,
        cancel: &C,
    ) -> Result<(), SolveError> {
        self.assigns.clear();
        self.sup_pos.clear();
        self.sup_pos.extend(residences.iter().map(|r| r.pos));
        self.dem_pos.clear();
        self.dem_pos.extend(schools.iter().map(|s| s.pos));
        self.sup_rem.clear();
        self.sup_rem.extend(
            (0..)
                .zip(residences)
                .map(|(i, r)| r.students.saturating_sub(used.sup(i, 0))),
        );
        self.dem_rem.clear();
        self.dem_rem.extend(
            (0..)
                .zip(schools)
                .map(|(j, s)| s.seats.saturating_sub(used.dem(j, 0))),
        );
        self.sup_list.clear();
        self.sup_list.extend(index_range(residences.len()));
        self.dem_list.clear();
        self.dem_list.extend(index_range(schools.len()));
        self.run_pass(cfg, Wealth::W1 as u8, orient, None, cancel)
    }

    /// Matches freight left after `used` into `self.assigns`, per good.
    fn match_freight<C: Fn() -> bool + ?Sized>(
        &mut self,
        sources: &[FreightSource],
        sinks: &[FreightSink],
        cfg: &OdConfig,
        used: &Usage,
        orient: Orient,
        cancel: &C,
    ) -> Result<(), SolveError> {
        self.assigns.clear();
        self.sup_pos.clear();
        self.sup_pos.extend(sources.iter().map(|s| s.pos));
        self.dem_pos.clear();
        self.dem_pos.extend(sinks.iter().map(|s| s.pos));
        self.sup_rem.clear();
        self.sup_rem.extend(
            (0..)
                .zip(sources)
                .map(|(i, s)| s.units.saturating_sub(used.sup(i, 0))),
        );
        self.dem_rem.clear();
        self.dem_rem.extend(
            (0..)
                .zip(sinks)
                .map(|(j, s)| s.demand.saturating_sub(used.dem(j, 0))),
        );
        // Distinct goods with supply left, ascending, without a heap allocation.
        let mut present = [false; 256];
        for (s, &rem) in sources.iter().zip(&self.sup_rem) {
            if rem > 0 {
                present[usize::from(s.good)] = true;
            }
        }
        for good in (0..=u8::MAX).filter(|&g| present[usize::from(g)]) {
            self.sup_list.clear();
            self.sup_list
                .extend(index_range(sources.len()).filter(|&i| sources[i as usize].good == good));
            self.dem_list.clear();
            self.dem_list
                .extend(index_range(sinks.len()).filter(|&j| sinks[j as usize].good == good));
            self.run_pass(cfg, Wealth::W1 as u8, orient, None, cancel)?;
        }
        Ok(())
    }

    /// Exchanges the supply and demand sides.
    fn swap_roles(&mut self) {
        std::mem::swap(&mut self.sup_rem, &mut self.dem_rem);
        std::mem::swap(&mut self.sup_list, &mut self.dem_list);
        std::mem::swap(&mut self.sup_pos, &mut self.dem_pos);
    }

    /// One transportation pass from `sup_list` into `dem_list`.
    fn run_pass<C: Fn() -> bool + ?Sized>(
        &mut self,
        cfg: &OdConfig,
        tag: u8,
        orient: Orient,
        rank: Ranker<'_, '_>,
        cancel: &C,
    ) -> Result<(), SolveError> {
        if cancel() {
            return Err(SolveError::Cancelled);
        }
        let (sup_rem, dem_rem) = (&self.sup_rem, &self.dem_rem);
        self.dem_list.retain(|&j| dem_rem[j as usize] > 0);
        self.sup_list.retain(|&i| sup_rem[i as usize] > 0);
        if self.dem_list.is_empty() || self.sup_list.is_empty() {
            return Ok(());
        }
        let swap = orient == Orient::Scarce && {
            let total = |list: &[u32], rem: &[u32]| -> u64 {
                list.iter().map(|&i| u64::from(rem[i as usize])).sum()
            };
            total(&self.dem_list, dem_rem) < total(&self.sup_list, sup_rem)
        };
        if swap {
            self.swap_roles();
        }
        let result = self.run_oriented(cfg, tag, swap, rank, cancel);
        if swap {
            self.swap_roles();
        }
        result
    }

    /// The pass itself: `sup_*` are the origins, `dem_*` the targets. With
    /// `swap`, origins are demanders and assignments are recorded mirrored.
    ///
    /// With `rank`, each origin's `K` nearest candidates are reordered by
    /// utility (descending; ties by distance, then index). The fallback ring
    /// search stays nearest-first.
    fn run_oriented<C: Fn() -> bool + ?Sized>(
        &mut self,
        cfg: &OdConfig,
        tag: u8,
        swap: bool,
        mut rank: Ranker<'_, '_>,
        cancel: &C,
    ) -> Result<(), SolveError> {
        let Self {
            sup_rem,
            dem_rem,
            sup_list,
            dem_list,
            sup_pos,
            dem_pos,
            grid,
            cand,
            cand_off,
            cursor,
            active,
            last,
            knn,
            assigns,
            ranked,
            ..
        } = self;
        grid.build(dem_list, dem_pos, cfg.cell_m);
        let k = cfg.candidates.clamp(1, 64) as usize;

        cand.clear();
        cand_off.clear();
        cand_off.push(0);
        for (n, &s) in sup_list.iter().enumerate() {
            if n % CANCEL_EVERY == CANCEL_EVERY - 1 && cancel() {
                return Err(SolveError::Cancelled);
            }
            grid.nearest(
                sup_pos[s as usize],
                k,
                dem_pos,
                dem_rem,
                cfg.max_distance_m,
                knn,
            );
            if let Some(rank) = rank.as_deref_mut() {
                ranked.clear();
                for &(d, j) in knn.iter() {
                    let (ri, wj) = if swap { (j, s) } else { (s, j) };
                    let u = rank(ri, wj, tag);
                    ranked.push((if u.is_nan() { f32::NEG_INFINITY } else { u }, d, j));
                }
                ranked.sort_unstable_by(|a, b| {
                    b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2))
                });
                cand.extend(ranked.iter().map(|&(_, _, j)| j));
            } else {
                cand.extend(knn.iter().map(|&(_, j)| j));
            }
            cand_off.push(to_u32(cand.len()).unwrap_or(u32::MAX - 1));
        }
        cursor.clear();
        cursor.resize(sup_list.len(), 0);
        last.clear();
        last.resize(sup_list.len(), u32::MAX);
        // Origins with supply left and candidates not yet exhausted, in list
        // order. Finished origins leave the list for good: capacity only
        // shrinks during a pass.
        active.clear();
        active.extend(index_range(sup_list.len()));

        let chunk = cfg.chunk.max(1);
        let mut dem_left: u64 = dem_list
            .iter()
            .map(|&j| u64::from(dem_rem[j as usize]))
            .sum();
        // Round-robin rounds over each origin's candidate list.
        while !active.is_empty() && dem_left > 0 {
            if cancel() {
                return Err(SolveError::Cancelled);
            }
            let mut keep = 0;
            for at in 0..active.len() {
                let li = active[at] as usize;
                let s = sup_list[li];
                let su = s as usize;
                let list = &cand[cand_off[li] as usize..cand_off[li + 1] as usize];
                let c = &mut cursor[li];
                while (*c as usize) < list.len() && dem_rem[list[*c as usize] as usize] == 0 {
                    *c += 1;
                }
                let Some(&j) = list.get(*c as usize) else {
                    continue;
                };
                let ju = j as usize;
                let q = chunk.min(sup_rem[su]).min(dem_rem[ju]);
                sup_rem[su] -= q;
                dem_rem[ju] -= q;
                dem_left -= u64::from(q);
                if dem_rem[ju] == 0 {
                    grid.deplete(j, dem_pos[ju]);
                }
                record(assigns, &mut last[li], s, j, q, tag, swap);
                if sup_rem[su] > 0 {
                    active[keep] = active[at];
                    keep += 1;
                }
                if dem_left == 0 {
                    break;
                }
            }
            active.truncate(keep);
        }

        // Fallback: origins whose candidates are full take the nearest live
        // target anywhere within range. The grid drops full targets as it
        // goes, and an origin with nothing in range stops at once.
        if dem_left > 0 {
            grid.compact_if_sparse(dem_rem, dem_pos);
            for (li, &s) in sup_list.iter().enumerate() {
                if li % CANCEL_EVERY == CANCEL_EVERY - 1 && cancel() {
                    return Err(SolveError::Cancelled);
                }
                let su = s as usize;
                while sup_rem[su] > 0 {
                    grid.nearest(sup_pos[su], 1, dem_pos, dem_rem, cfg.max_distance_m, knn);
                    let Some(&(_, j)) = knn.first() else { break };
                    let ju = j as usize;
                    let q = sup_rem[su].min(dem_rem[ju]);
                    sup_rem[su] -= q;
                    dem_rem[ju] -= q;
                    dem_left -= u64::from(q);
                    if dem_rem[ju] == 0 {
                        grid.deplete(j, dem_pos[ju]);
                        grid.compact_if_sparse(dem_rem, dem_pos);
                    }
                    record(assigns, &mut last[li], s, j, q, tag, swap);
                }
                if dem_left == 0 {
                    break;
                }
            }
        }
        Ok(())
    }

    /// Heap bytes of the scratch buffers.
    #[must_use]
    pub fn heap_bytes(&self) -> u64 {
        self.sup_rem.heap_bytes()
            + self.dem_rem.heap_bytes()
            + self.sup_list.heap_bytes()
            + self.dem_list.heap_bytes()
            + self.sup_pos.heap_bytes()
            + self.dem_pos.heap_bytes()
            + self.grid.start.heap_bytes()
            + self.grid.items.heap_bytes()
            + self.grid.live.heap_bytes()
            + self.grid.at.heap_bytes()
            + self.grid.clive.heap_bytes()
            + self.grid.spare.heap_bytes()
            + self.cand.heap_bytes()
            + self.cand_off.heap_bytes()
            + self.cursor.heap_bytes()
            + self.active.heap_bytes()
            + self.last.heap_bytes()
            + self.knn.heap_bytes()
            + self.assigns.heap_bytes()
            + self.work.heap_bytes()
            + self.study.heap_bytes()
            + self.freight.heap_bytes()
            + self.ranked.heap_bytes()
            + self.econ_transit.heap_bytes()
    }
}

/// Appends an assignment, folding it into the origin's previous one when the
/// pair and level repeat (round-robin chunks of the same target).
fn record(
    assigns: &mut Vec<Assign>,
    last: &mut u32,
    origin: u32,
    target: u32,
    qty: u32,
    tag: u8,
    swap: bool,
) {
    let (sup, dem) = if swap {
        (target, origin)
    } else {
        (origin, target)
    };
    if let Some(a) = assigns.get_mut(*last as usize)
        && a.sup == sup
        && a.dem == dem
        && a.tag == tag
    {
        a.qty += qty;
        return;
    }
    *last = to_u32(assigns.len()).unwrap_or(u32::MAX);
    assigns.push(Assign { sup, dem, qty, tag });
}

fn index_range(len: usize) -> impl Iterator<Item = u32> {
    0..to_u32(len).unwrap_or(0)
}

/// Borrowed building tables of one plan (row `i` = element `i`).
#[derive(Clone, Copy)]
struct Tables<'a> {
    residences: &'a [Residence],
    workplaces: &'a [Workplace],
    schools: &'a [School],
    sources: &'a [FreightSource],
    sinks: &'a [FreightSink],
}

impl Tables<'_> {
    fn res_id(&self, i: usize) -> BuildingHandle {
        self.residences
            .get(i)
            .map_or(BuildingHandle::NONE, |r| r.id)
    }

    fn work_id(&self, j: usize) -> BuildingHandle {
        self.workplaces
            .get(j)
            .map_or(BuildingHandle::NONE, |w| w.id)
    }

    fn school_id(&self, j: usize) -> BuildingHandle {
        self.schools.get(j).map_or(BuildingHandle::NONE, |s| s.id)
    }

    fn source_id(&self, i: usize) -> BuildingHandle {
        self.sources.get(i).map_or(BuildingHandle::NONE, |s| s.id)
    }

    fn sink_id(&self, j: usize) -> BuildingHandle {
        self.sinks.get(j).map_or(BuildingHandle::NONE, |s| s.id)
    }

    /// Morning and evening tables and the worker statistics.
    fn write_workers(&self, work: &[Assign], cfg: &OdConfig, out: &mut OdPlan) {
        let rows = self.residences.len();
        let cols = self.workplaces.len();
        build_table(
            work,
            true,
            rows,
            |i| self.res_id(i),
            |j| self.work_id(j),
            &mut out.morning,
        );
        build_table(
            work,
            false,
            cols,
            |j| self.work_id(j),
            |i| self.res_id(i),
            &mut out.evening,
        );
        let s = &mut out.stats;
        s.workers_total = 0;
        s.workers_matched = 0;
        s.jobs_total = 0;
        s.educated_jobs_total = 0;
        s.educated_jobs_by_educated = 0;
        s.educated_jobs_by_uneducated = 0;
        let mut total = [0u64; 3];
        let mut matched = [0u64; 3];
        for r in self.residences {
            for (t, &w) in total.iter_mut().zip(&r.workers) {
                *t += u64::from(w);
            }
        }
        for w in self.workplaces {
            let jobs: u64 = w.jobs.iter().map(|&x| u64::from(x)).sum();
            s.jobs_total += jobs;
            if w.requires_educated {
                s.educated_jobs_total += jobs;
            }
        }
        for a in work {
            let (Some(r), Some(w)) = (
                self.residences.get(a.sup as usize),
                self.workplaces.get(a.dem as usize),
            ) else {
                continue;
            };
            let q = u64::from(a.qty);
            matched[usize::from(a.tag).min(2)] += q;
            if w.requires_educated {
                if r.education >= cfg.educated_threshold {
                    s.educated_jobs_by_educated += q;
                } else {
                    s.educated_jobs_by_uneducated += q;
                }
            }
        }
        s.workers_total = total.iter().sum();
        s.workers_matched = matched.iter().sum();
        for ((u, t), m) in s.unmatched_by_wealth.iter_mut().zip(total).zip(matched) {
            *u = t.saturating_sub(m);
        }
    }

    /// Student tables and statistics.
    fn write_students(&self, study: &[Assign], out: &mut OdPlan) {
        let rows = self.residences.len();
        let cols = self.schools.len();
        build_table(
            study,
            true,
            rows,
            |i| self.res_id(i),
            |j| self.school_id(j),
            &mut out.school_morning,
        );
        build_table(
            study,
            false,
            cols,
            |j| self.school_id(j),
            |i| self.res_id(i),
            &mut out.school_evening,
        );
        out.stats.students_total = self.residences.iter().map(|r| u64::from(r.students)).sum();
        out.stats.students_matched = study.iter().map(|a| u64::from(a.qty)).sum();
    }

    /// Freight table and statistics.
    fn write_freight(&self, freight: &[Assign], out: &mut OdPlan) {
        build_table(
            freight,
            true,
            self.sources.len(),
            |i| self.source_id(i),
            |j| self.sink_id(j),
            &mut out.freight,
        );
        out.stats.freight_total = self.sources.iter().map(|s| u64::from(s.units)).sum();
        out.stats.freight_matched = freight.iter().map(|a| u64::from(a.qty)).sum();
    }
}

/// Folds `assigns` into `out` with a counting sort by row (no global sort).
///
/// `by_supply`: rows are suppliers and targets are demanders (morning), else
/// the mirror (evening). Splits in a row are ordered by `(target, wealth)`,
/// and repeated pairs are merged, so the result does not depend on the order
/// of `assigns`.
fn build_table(
    assigns: &[Assign],
    by_supply: bool,
    rows: usize,
    row_id: impl Fn(usize) -> BuildingHandle,
    target_id: impl Fn(usize) -> BuildingHandle,
    out: &mut SplitTable,
) {
    out.row_owners.clear();
    out.row_owners.extend((0..rows).map(&row_id));
    let key = |a: &Assign| {
        if by_supply {
            (a.sup, a.dem)
        } else {
            (a.dem, a.sup)
        }
    };
    let len_u32 = |v: usize| to_u32(v).unwrap_or(u32::MAX - 1);
    // Count per row at offsets[row + 2], prefix-sum, then place with
    // offsets[row + 1] as the cursor: afterwards offsets[row] is the start.
    out.offsets.clear();
    out.offsets.resize(rows + 2, 0);
    for a in assigns {
        let (row, _) = key(a);
        if (row as usize) < rows && a.qty > 0 {
            out.offsets[row as usize + 2] += 1;
        }
    }
    for r in 2..out.offsets.len() {
        out.offsets[r] += out.offsets[r - 1];
    }
    let placeholder = OdSplit {
        target: BuildingHandle::NONE,
        target_index: 0,
        quota: 0,
        wealth: Wealth::W1,
    };
    out.splits.clear();
    out.splits
        .resize(out.offsets[rows + 1] as usize, placeholder);
    for a in assigns {
        let (row, target) = key(a);
        if (row as usize) >= rows || a.qty == 0 {
            continue;
        }
        let at = &mut out.offsets[row as usize + 1];
        out.splits[*at as usize] = OdSplit {
            target: target_id(target as usize),
            target_index: target,
            quota: a.qty,
            wealth: Wealth::from_index(a.tag),
        };
        *at += 1;
    }
    out.offsets.truncate(rows + 1);
    // Sort each row and merge repeated (target, wealth) pairs in place.
    let mut write = 0usize;
    for r in 0..rows {
        let (start, end) = (out.offsets[r] as usize, out.offsets[r + 1] as usize);
        out.offsets[r] = len_u32(write);
        let row = &mut out.splits[start..end];
        row.sort_unstable_by_key(|s| (s.target_index, s.wealth));
        let row_start = write;
        for i in start..end {
            let s = out.splits[i];
            if write > row_start
                && let Some(prev) = out.splits.get_mut(write - 1)
                && prev.target_index == s.target_index
                && prev.wealth == s.wealth
            {
                prev.quota += s.quota;
                continue;
            }
            out.splits[write] = s;
            write += 1;
        }
    }
    out.offsets[rows] = len_u32(write);
    out.splits.truncate(write);
}

/// Result of one dispatch request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DispatchOutcome {
    /// Send the agent to `target`.
    Target {
        /// Destination building.
        target: BuildingHandle,
        /// Index of the split in [`SplitTable::all`].
        split: u32,
    },
    /// The building's quota of this wealth level for this shift is used up.
    Exhausted,
    /// No valid plan entry for this request (stale plan, wrong origin, or no
    /// live target left for quota that is still owed): use vanilla.
    Fallback,
}

/// Dispatcher counters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DispatchStats {
    /// Agents sent to a planned target.
    pub dispatched: u64,
    /// Splits found dead (bulldozed target).
    pub dead_targets: u64,
    /// Quota moved from a dead split to a live split of the same building
    /// and wealth level.
    pub rerouted_quota: u64,
    /// Quota of dead splits that no heir could absorb (becomes fallbacks).
    pub orphaned_quota: u64,
    /// Agents handed back to vanilla behaviour.
    pub fallbacks: u64,
    /// Requests refused because the table is not the plan of this shift.
    pub stale_plan: u64,
    /// Requests refused because the origin does not own the row.
    pub origin_mismatch: u64,
}

/// Consumes split quotas at agent spawn time.
///
/// Each request names its origin building, row and wealth level, and picks
/// the live split *of that wealth level* that is most behind schedule
/// (largest `remaining / quota`), which interleaves targets in proportion to
/// their quotas (weighted round-robin).
///
/// Safety rules:
///
/// * The table must be the one passed to [`ShiftDispatcher::begin_shift`]
///   (same plan epoch and [`TableKind`]), and the origin must own the row
///   (same building generation). Otherwise the request falls back to
///   vanilla.
/// * A bulldozed target is detected at dispatch time. Its remaining quota
///   moves only to live splits of the *same* building and wealth level, and
///   each heir takes at most `reroute_cap_permille` of its own planned quota
///   on top (the plan filled every job, so heirs have little spare room).
///   The rest becomes vanilla fallbacks.
#[derive(Clone, Debug)]
pub struct ShiftDispatcher {
    remaining: Vec<u32>,
    sent: Vec<u32>,
    extra: Vec<u32>,
    dead: Vec<bool>,
    orphaned: Vec<u32>,
    /// Agents of each `(row, wealth)` that left this shift (planned targets
    /// and orphan fallbacks), across rebases.
    row_sent: Vec<u32>,
    plan_epoch: Option<u64>,
    plan_kind: Option<TableKind>,
    reroute_cap_permille: u32,
    stats: DispatchStats,
    scratch: RebaseScratch,
}

/// Reused buffers of [`ShiftDispatcher::rebase`].
#[derive(Clone, Debug, Default)]
struct RebaseScratch {
    remaining: Vec<u32>,
    sent: Vec<u32>,
    extra: Vec<u32>,
    dead: Vec<bool>,
    orphaned: Vec<u32>,
    row_sent: Vec<u32>,
    /// Old split matched by each new split of the row being rebased.
    matched: Vec<Option<usize>>,
}

impl Default for ShiftDispatcher {
    fn default() -> Self {
        Self {
            remaining: Vec::new(),
            sent: Vec::new(),
            extra: Vec::new(),
            dead: Vec::new(),
            orphaned: Vec::new(),
            row_sent: Vec::new(),
            plan_epoch: None,
            plan_kind: None,
            reroute_cap_permille: 1000,
            stats: DispatchStats::default(),
            scratch: RebaseScratch::default(),
        }
    }
}

impl ShiftDispatcher {
    /// Creates a dispatcher (heirs may take up to 100% extra quota).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets how much rerouted quota an heir may absorb, in permille of its
    /// own planned quota (0 disables rerouting).
    #[must_use]
    pub fn with_reroute_cap_permille(mut self, permille: u32) -> Self {
        self.reroute_cap_permille = permille;
        self
    }

    /// Resets all quotas for a new shift and records the plan epoch and the
    /// table kind.
    pub fn begin_shift(&mut self, table: &SplitTable) {
        let n = table.all().len();
        let row_slots = (table.rows() as usize).saturating_mul(Wealth::ALL.len());
        self.remaining.clear();
        self.remaining.extend(table.all().iter().map(|s| s.quota));
        self.sent.clear();
        self.sent.resize(n, 0);
        self.extra.clear();
        self.extra.resize(n, 0);
        self.dead.clear();
        self.dead.resize(n, false);
        self.orphaned.clear();
        self.orphaned.resize(row_slots, 0);
        self.row_sent.clear();
        self.row_sent.resize(row_slots, 0);
        self.plan_epoch = Some(table.epoch());
        self.plan_kind = Some(table.kind());
        self.stats = DispatchStats::default();
    }

    /// `true` if `table` is the plan table of the current shift.
    fn owns(&self, table: &SplitTable) -> bool {
        self.plan_epoch == Some(table.epoch()) && self.plan_kind == Some(table.kind())
    }

    /// Carries the running shift over from `old` to `new`, the next plan of
    /// the same city and the same [`TableKind`] (for example after
    /// [`IncrementalOd::apply_delta`], whose rows are stable).
    ///
    /// For rows with the same owner in `old` and `new`:
    ///
    /// * A split whose `(target, wealth)` pair exists in `old` keeps its
    ///   agents sent, its rerouted extra quota and its dead-target mark (a
    ///   target still dead is not granted its quota again): its remaining
    ///   quota is `quota + extra - sent` (0 if dead).
    /// * Other splits start with their full quota.
    /// * Per wealth level, the agents that already left this shift (to any
    ///   target, demolished ones included, or as orphan fallbacks) count
    ///   against the row's new total quota: the outstanding quota is cut to
    ///   `new quota - already sent`, trimming unused reroute extras first,
    ///   then new splits, then carried splits. Orphaned quota carries over
    ///   only up to the shortfall left after that.
    ///
    /// Rows with another owner start fresh. The counters continue. A
    /// steady-state rebase does not allocate (buffers are reused).
    ///
    /// Returns `false` (and starts a fresh shift on `new`) if `old` is not
    /// the plan table of the current shift or `new` is another kind.
    pub fn rebase(&mut self, old: &SplitTable, new: &SplitTable) -> bool {
        let old_slots = (old.rows() as usize).saturating_mul(Wealth::ALL.len());
        if !self.owns(old)
            || new.kind() != old.kind()
            || self.sent.len() != old.all().len()
            || self.remaining.len() != old.all().len()
            || self.orphaned.len() != old_slots
            || self.row_sent.len() != old_slots
        {
            let stats = self.stats;
            self.begin_shift(new);
            self.stats = stats;
            return false;
        }
        let n = new.all().len();
        let row_slots = (new.rows() as usize).saturating_mul(Wealth::ALL.len());
        let mut sc = std::mem::take(&mut self.scratch);
        sc.remaining.clear();
        sc.remaining.resize(n, 0);
        sc.sent.clear();
        sc.sent.resize(n, 0);
        sc.extra.clear();
        sc.extra.resize(n, 0);
        sc.dead.clear();
        sc.dead.resize(n, false);
        sc.orphaned.clear();
        sc.orphaned.resize(row_slots, 0);
        sc.row_sent.clear();
        sc.row_sent.resize(row_slots, 0);
        let new_splits = new.all();
        let old_splits = old.all();
        for row in 0..new.rows() {
            let range = new.row_range(row);
            if range.end > n {
                continue;
            }
            for i in range.clone() {
                sc.remaining[i] = new_splits[i].quota;
            }
            let old_range = old.row_range(row);
            if row >= old.rows()
                || old.row_owner(row) != new.row_owner(row)
                || old_range.end > old_splits.len()
            {
                continue;
            }
            sc.matched.clear();
            for i in range.clone() {
                let s = new_splits[i];
                let j = old_range.clone().find(|&j| {
                    let o = old_splits[j];
                    o.target == s.target && o.wealth == s.wealth
                });
                if let Some(j) = j {
                    sc.sent[i] = self.sent[j];
                    sc.extra[i] = self.extra[j];
                    sc.dead[i] = self.dead[j];
                    sc.remaining[i] = if self.dead[j] {
                        0
                    } else {
                        s.quota
                            .saturating_add(self.extra[j])
                            .saturating_sub(self.sent[j])
                    };
                }
                sc.matched.push(j);
            }
            let base = (row as usize).saturating_mul(Wealth::ALL.len());
            for wealth in Wealth::ALL {
                let idx = base + wealth.index();
                let already = self.row_sent.get(idx).copied().unwrap_or(0);
                sc.row_sent[idx] = already;
                let in_level = |i: usize| new_splits[i].wealth == wealth;
                let quota: u64 = range
                    .clone()
                    .filter(|&i| in_level(i))
                    .map(|i| u64::from(new_splits[i].quota))
                    .sum();
                let allowed = quota.saturating_sub(u64::from(already));
                let outstanding: u64 = range
                    .clone()
                    .filter(|&i| in_level(i))
                    .map(|i| u64::from(sc.remaining[i]))
                    .sum();
                let mut excess = outstanding.saturating_sub(allowed);
                // 1. Unused reroute extras, 2. new splits, 3. carried splits;
                // last split first.
                for pass in 0..3 {
                    for (k, i) in range.clone().enumerate().rev() {
                        if excess == 0 {
                            break;
                        }
                        if !in_level(i) {
                            continue;
                        }
                        let carried = sc.matched.get(k).copied().flatten().is_some();
                        let room = match pass {
                            0 => sc.remaining[i].min(sc.extra[i]),
                            1 if !carried => sc.remaining[i],
                            2 if carried => sc.remaining[i],
                            _ => 0,
                        };
                        let cut = u32::try_from(excess).unwrap_or(u32::MAX).min(room);
                        sc.remaining[i] -= cut;
                        excess -= u64::from(cut);
                    }
                }
                let left: u64 = range
                    .clone()
                    .filter(|&i| in_level(i))
                    .map(|i| u64::from(sc.remaining[i]))
                    .sum();
                let shortfall = allowed.saturating_sub(left);
                let orphan = self.orphaned.get(idx).copied().unwrap_or(0);
                sc.orphaned[idx] = u32::try_from(shortfall).unwrap_or(u32::MAX).min(orphan);
            }
        }
        std::mem::swap(&mut self.remaining, &mut sc.remaining);
        std::mem::swap(&mut self.sent, &mut sc.sent);
        std::mem::swap(&mut self.extra, &mut sc.extra);
        std::mem::swap(&mut self.dead, &mut sc.dead);
        std::mem::swap(&mut self.orphaned, &mut sc.orphaned);
        std::mem::swap(&mut self.row_sent, &mut sc.row_sent);
        self.scratch = sc;
        self.plan_epoch = Some(new.epoch());
        self.plan_kind = Some(new.kind());
        true
    }

    /// Kind of the plan table of the current shift.
    #[must_use]
    pub fn plan_kind(&self) -> Option<TableKind> {
        self.plan_kind
    }

    /// Epoch of the plan of the current shift.
    #[must_use]
    pub fn plan_epoch(&self) -> Option<u64> {
        self.plan_epoch
    }

    /// Counters of the current shift.
    #[must_use]
    pub fn stats(&self) -> DispatchStats {
        self.stats
    }

    fn fallback(&mut self) -> DispatchOutcome {
        self.stats.fallbacks += 1;
        DispatchOutcome::Fallback
    }

    /// Picks the destination of the next `wealth` agent leaving `origin`,
    /// which owns row `row` of `table`.
    ///
    /// `is_alive` must validate the target handle against the live building
    /// table (generation included).
    pub fn dispatch(
        &mut self,
        table: &SplitTable,
        origin: BuildingHandle,
        row: u32,
        wealth: Wealth,
        mut is_alive: impl FnMut(BuildingHandle) -> bool,
    ) -> DispatchOutcome {
        if !self.owns(table) {
            self.stats.stale_plan += 1;
            return self.fallback();
        }
        if table.row_owner(row) != Some(origin) {
            self.stats.origin_mismatch += 1;
            return self.fallback();
        }
        let range = table.row_range(row);
        let orphan_idx = (row as usize)
            .saturating_mul(Wealth::ALL.len())
            .saturating_add(wealth.index());
        let splits = table.all();
        if row >= table.rows()
            || range.end > self.remaining.len()
            || range.end > splits.len()
            || orphan_idx >= self.orphaned.len()
            || orphan_idx >= self.row_sent.len()
        {
            return self.fallback();
        }
        loop {
            let mut best: Option<usize> = None;
            for i in range.clone() {
                if splits[i].wealth != wealth || self.dead[i] || self.remaining[i] == 0 {
                    continue;
                }
                let better = best.is_none_or(|b| {
                    u64::from(self.remaining[i]) * u64::from(splits[b].quota.max(1))
                        > u64::from(self.remaining[b]) * u64::from(splits[i].quota.max(1))
                });
                if better {
                    best = Some(i);
                }
            }
            let Some(i) = best else {
                let o = &mut self.orphaned[orphan_idx];
                return if *o > 0 {
                    *o -= 1;
                    self.row_sent[orphan_idx] = self.row_sent[orphan_idx].saturating_add(1);
                    self.fallback()
                } else {
                    DispatchOutcome::Exhausted
                };
            };
            if !is_alive(splits[i].target) {
                self.dead[i] = true;
                self.stats.dead_targets += 1;
                let mut moved = std::mem::take(&mut self.remaining[i]);
                for j in range.clone() {
                    if moved == 0 {
                        break;
                    }
                    if j == i || self.dead[j] || splits[j].wealth != wealth {
                        continue;
                    }
                    let cap =
                        u64::from(splits[j].quota) * u64::from(self.reroute_cap_permille) / 1000;
                    let cap = u32::try_from(cap).unwrap_or(u32::MAX);
                    let give = cap.saturating_sub(self.extra[j]).min(moved);
                    self.remaining[j] += give;
                    self.extra[j] += give;
                    moved -= give;
                    self.stats.rerouted_quota += u64::from(give);
                }
                self.orphaned[orphan_idx] += moved;
                self.stats.orphaned_quota += u64::from(moved);
                continue;
            }
            self.remaining[i] -= 1;
            if let Some(n) = self.sent.get_mut(i) {
                *n += 1;
            }
            self.row_sent[orphan_idx] = self.row_sent[orphan_idx].saturating_add(1);
            self.stats.dispatched += 1;
            return DispatchOutcome::Target {
                target: splits[i].target,
                split: to_u32(i).unwrap_or(u32::MAX - 1),
            };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bh(slot: u32) -> BuildingHandle {
        BuildingHandle {
            slot,
            generation: 1,
        }
    }

    fn res(slot: u32, x: i32, workers: [u32; 3], education: EducationTier) -> Residence {
        Residence {
            id: bh(slot),
            edge: EdgeHandle::INVALID,
            pos: [x, 0],
            workers,
            education,
            students: 0,
        }
    }

    fn wp(slot: u32, x: i32, jobs: [u32; 3], requires_educated: bool) -> Workplace {
        let kind = if requires_educated {
            WorkplaceKind::NuclearPlant
        } else {
            WorkplaceKind::Industrial
        };
        Workplace {
            id: bh(slot),
            edge: EdgeHandle::INVALID,
            pos: [x, 0],
            jobs,
            kind,
            requires_educated,
        }
    }

    #[test]
    fn educated_houses_get_priority_for_nuclear_jobs() {
        // The uneducated house is closer to the plant, but the educated house
        // must still win the plant's jobs.
        let residences = [
            res(0, 100, [0, 20, 0], EducationTier::Uneducated),
            res(1, 3000, [0, 20, 0], EducationTier::University),
        ];
        let workplaces = [wp(10, 0, [0, 15, 0], true), wp(11, 200, [0, 30, 0], false)];
        let mut plan = OdPlan::default();
        OdMatcher::new().solve(
            &residences,
            &workplaces,
            &[],
            &[],
            &[],
            &OdConfig::default(),
            &mut plan,
        );
        let s = plan.stats;
        assert_eq!(s.educated_jobs_total, 15);
        assert_eq!(s.educated_jobs_by_educated, 15);
        assert_eq!(s.educated_jobs_by_uneducated, 0);
        let edu = plan.morning.splits_for(1);
        assert!(edu.iter().any(|x| x.target == bh(10) && x.quota == 15));
        assert!(
            plan.morning
                .splits_for(0)
                .iter()
                .all(|x| x.target != bh(10))
        );
        assert_eq!(s.workers_matched, 40);
    }

    #[test]
    fn uneducated_fallback_is_optional() {
        let residences = [res(0, 0, [10, 0, 0], EducationTier::Uneducated)];
        let workplaces = [wp(10, 0, [10, 0, 0], true)];
        let mut plan = OdPlan::default();
        let mut m = OdMatcher::new();
        let strict = OdConfig {
            allow_uneducated_fallback: false,
            ..OdConfig::default()
        };
        m.solve(&residences, &workplaces, &[], &[], &[], &strict, &mut plan);
        assert_eq!(plan.stats.workers_matched, 0);
        m.solve(
            &residences,
            &workplaces,
            &[],
            &[],
            &[],
            &OdConfig::default(),
            &mut plan,
        );
        assert_eq!(plan.stats.workers_matched, 10);
        assert_eq!(plan.stats.educated_jobs_by_uneducated, 10);
    }

    #[test]
    fn splits_are_many_to_many_and_conserve_counts() {
        // Three houses, three small workplaces: chunked round-robin must split
        // houses across workplaces.
        let residences = [
            res(0, 0, [10, 0, 0], EducationTier::Uneducated),
            res(1, 50, [10, 0, 0], EducationTier::HighSchool),
            res(2, 100, [10, 4, 0], EducationTier::University),
        ];
        let workplaces = [
            wp(10, 0, [8, 0, 0], false),
            wp(11, 60, [8, 0, 0], false),
            wp(12, 500, [20, 2, 0], false),
        ];
        let mut plan = OdPlan::default();
        OdMatcher::new().solve(
            &residences,
            &workplaces,
            &[],
            &[],
            &[],
            &OdConfig::default(),
            &mut plan,
        );
        assert!(plan.morning.splits_for(0).len() + plan.morning.splits_for(1).len() >= 3);
        for (i, r) in (0u32..).zip(&residences) {
            let sent: u32 = plan.morning.splits_for(i).iter().map(|s| s.quota).sum();
            assert!(sent <= r.workers.iter().sum::<u32>());
        }
        for (j, w) in (0u32..).zip(&workplaces) {
            for wealth in Wealth::ALL {
                let got: u32 = plan
                    .evening
                    .splits_for(j)
                    .iter()
                    .filter(|s| s.wealth == wealth)
                    .map(|s| s.quota)
                    .sum();
                assert!(got <= w.jobs[wealth.index()], "wealth must match job level");
            }
        }
        let s = plan.stats;
        assert_eq!(
            s.workers_matched + s.unmatched_by_wealth.iter().sum::<u64>(),
            s.workers_total
        );
        assert_eq!(plan.morning.total_quota(), s.workers_matched);
        assert_eq!(plan.evening.total_quota(), s.workers_matched);
        assert_eq!(s.workers_matched, 32, "all 32 jobs are reachable");
    }

    #[test]
    fn evening_is_exact_mirror_of_morning() {
        let residences: Vec<_> = (0..20)
            .map(|i| res(i, i as i32 * 97, [5, 3, 1], EducationTier::HighSchool))
            .collect();
        let workplaces: Vec<_> = (0..6)
            .map(|j| wp(100 + j, j as i32 * 311, [12, 8, 3], j == 2))
            .collect();
        let mut plan = OdPlan::default();
        OdMatcher::new().solve(
            &residences,
            &workplaces,
            &[],
            &[],
            &[],
            &OdConfig::default(),
            &mut plan,
        );
        let mut fwd = Vec::new();
        for i in 0..plan.morning.rows() {
            for s in plan.morning.splits_for(i) {
                fwd.push((i, s.target_index, s.wealth, s.quota));
            }
        }
        let mut back = Vec::new();
        for j in 0..plan.evening.rows() {
            for s in plan.evening.splits_for(j) {
                back.push((s.target_index, j, s.wealth, s.quota));
            }
        }
        fwd.sort_unstable();
        back.sort_unstable();
        assert_eq!(fwd, back);
        assert_eq!(plan.evening.rows(), 6);
        assert_eq!(plan.morning.rows(), 20);
    }

    #[test]
    fn student_and_freight_layers_are_separate() {
        let mut r = res(0, 0, [4, 0, 0], EducationTier::Uneducated);
        r.students = 30;
        let schools = [
            School {
                id: bh(50),
                edge: EdgeHandle::INVALID,
                pos: [100, 0],
                seats: 20,
            },
            School {
                id: bh(51),
                edge: EdgeHandle::INVALID,
                pos: [900, 0],
                seats: 20,
            },
        ];
        let sources = [
            FreightSource {
                id: bh(60),
                edge: EdgeHandle::INVALID,
                pos: [0, 0],
                good: 1,
                units: 10,
            },
            FreightSource {
                id: bh(61),
                edge: EdgeHandle::INVALID,
                pos: [0, 0],
                good: 2,
                units: 5,
            },
        ];
        let sinks = [
            FreightSink {
                id: bh(70),
                edge: EdgeHandle::INVALID,
                pos: [10, 0],
                good: 2,
                demand: 50,
            },
            FreightSink {
                id: bh(71),
                edge: EdgeHandle::INVALID,
                pos: [500, 0],
                good: 1,
                demand: 6,
            },
        ];
        let mut plan = OdPlan::default();
        OdMatcher::new().solve(
            &[r],
            &[],
            &schools,
            &sources,
            &sinks,
            &OdConfig::default(),
            &mut plan,
        );
        assert_eq!(plan.stats.students_matched, 30);
        assert_eq!(plan.school_morning.splits_for(0).len(), 2);
        assert_eq!(plan.school_evening.total_quota(), 30);
        assert_eq!(plan.stats.workers_matched, 0, "no workplaces");
        // Goods never cross: good 1 -> sink 71 only, good 2 -> sink 70 only.
        assert_eq!(
            plan.freight.splits_for(0),
            &[OdSplit {
                target: bh(71),
                target_index: 1,
                quota: 6,
                wealth: Wealth::W1
            }]
        );
        assert_eq!(
            plan.freight.splits_for(1),
            &[OdSplit {
                target: bh(70),
                target_index: 0,
                quota: 5,
                wealth: Wealth::W1
            }]
        );
        assert_eq!(plan.stats.freight_matched, 11);
    }

    #[test]
    fn distance_cap_leaves_far_jobs_unmatched() {
        let residences = [res(0, 0, [10, 0, 0], EducationTier::Uneducated)];
        let workplaces = [wp(10, 50_000, [10, 0, 0], false)];
        let mut plan = OdPlan::default();
        OdMatcher::new().solve(
            &residences,
            &workplaces,
            &[],
            &[],
            &[],
            &OdConfig::default(),
            &mut plan,
        );
        assert_eq!(plan.stats.workers_matched, 0);
        assert_eq!(plan.stats.unmatched_by_wealth[0], 10);
    }

    const HOME: BuildingHandle = BuildingHandle {
        slot: 500,
        generation: 1,
    };

    fn table_row(splits: &[(u32, Wealth)]) -> SplitTable {
        SplitTable {
            offsets: vec![0, to_u32(splits.len()).unwrap()],
            splits: splits
                .iter()
                .zip(0u32..)
                .map(|(&(quota, wealth), i)| OdSplit {
                    target: bh(i),
                    target_index: i,
                    quota,
                    wealth,
                })
                .collect(),
            row_owners: vec![HOME],
            epoch: next_plan_epoch(),
            kind: TableKind::Morning,
            stamp: None,
        }
    }

    fn table_one_row(quotas: &[u32]) -> SplitTable {
        let w: Vec<(u32, Wealth)> = quotas.iter().map(|&q| (q, Wealth::W1)).collect();
        table_row(&w)
    }

    #[test]
    fn dispatcher_interleaves_by_weight() {
        let table = table_one_row(&[6, 3, 1]);
        let mut d = ShiftDispatcher::new();
        d.begin_shift(&table);
        let mut seq = Vec::new();
        loop {
            match d.dispatch(&table, HOME, 0, Wealth::W1, |_| true) {
                DispatchOutcome::Target { target, .. } => seq.push(target.slot),
                DispatchOutcome::Exhausted => break,
                DispatchOutcome::Fallback => panic!("no fallback expected"),
            }
        }
        assert_eq!(seq.len(), 10);
        assert_eq!(seq.iter().filter(|&&s| s == 0).count(), 6);
        assert_eq!(seq.iter().filter(|&&s| s == 1).count(), 3);
        // Weighted interleave: the big split is not sent as one block.
        assert_ne!(&seq[..6], &[0, 0, 0, 0, 0, 0]);
        assert_eq!(d.stats().dispatched, 10);
    }

    #[test]
    fn dispatcher_reroutes_instantly_when_target_is_bulldozed() {
        let table = table_one_row(&[5, 5]);
        let mut d = ShiftDispatcher::new();
        d.begin_shift(&table);
        let mut alive = [true, true];
        let mut sent = [0u32; 2];
        for k in 0..10 {
            if k == 3 {
                alive[1] = false; // bulldozed mid-shift
            }
            match d.dispatch(&table, HOME, 0, Wealth::W1, |h| alive[h.slot as usize]) {
                DispatchOutcome::Target { target, .. } => {
                    assert!(
                        alive[target.slot as usize],
                        "never dispatch to a dead target"
                    );
                    sent[target.slot as usize] += 1;
                }
                other => panic!("unexpected {other:?}"),
            }
        }
        assert_eq!(sent[0] + sent[1], 10, "quota is conserved");
        assert_eq!(d.stats().dead_targets, 1);
        assert!(d.stats().rerouted_quota > 0);
        // Everything dead: the rest of the quota becomes vanilla fallbacks.
        let mut d2 = ShiftDispatcher::new();
        d2.begin_shift(&table);
        let mut outcomes = Vec::new();
        for _ in 0..11 {
            outcomes.push(d2.dispatch(&table, HOME, 0, Wealth::W1, |_| false));
        }
        assert_eq!(
            outcomes
                .iter()
                .filter(|o| **o == DispatchOutcome::Fallback)
                .count(),
            10
        );
        assert_eq!(outcomes[10], DispatchOutcome::Exhausted);
        assert_eq!(
            d2.dispatch(&table, HOME, 99, Wealth::W1, |_| true),
            DispatchOutcome::Fallback,
            "unknown row"
        );
    }

    #[test]
    fn dispatcher_never_crosses_wealth_levels() {
        // Row: W1 -> target 0 (5), W3 -> target 1 (5), W3 -> target 2 (2).
        let table = table_row(&[(5, Wealth::W1), (5, Wealth::W3), (2, Wealth::W3)]);
        let mut d = ShiftDispatcher::new();
        d.begin_shift(&table);
        let mut alive = [true, false, false];
        // Both W3 workplaces are gone: W3 workers fall back, never to W1 jobs.
        for _ in 0..7 {
            assert_eq!(
                d.dispatch(&table, HOME, 0, Wealth::W3, |h| alive[h.slot as usize]),
                DispatchOutcome::Fallback
            );
        }
        assert_eq!(
            d.dispatch(&table, HOME, 0, Wealth::W3, |h| alive[h.slot as usize]),
            DispatchOutcome::Exhausted
        );
        // Rerouting stayed inside W3 (target 1 -> target 2, both dead).
        assert_eq!(d.stats().rerouted_quota, 2);
        assert_eq!(d.stats().dispatched, 0);
        // W1 still gets its own planned quota.
        alive[1] = true;
        let mut w1 = 0;
        while let DispatchOutcome::Target { target, split } =
            d.dispatch(&table, HOME, 0, Wealth::W1, |h| alive[h.slot as usize])
        {
            assert_eq!(target, bh(0));
            assert_eq!(table.all()[split as usize].wealth, Wealth::W1);
            w1 += 1;
        }
        assert_eq!(w1, 5);
    }

    #[test]
    fn dispatcher_reroute_respects_heir_capacity() {
        // Same wealth: 6 to target 0 (dies at once), 2 to target 1.
        let table = table_row(&[(6, Wealth::W2), (2, Wealth::W2)]);
        let mut d = ShiftDispatcher::new();
        d.begin_shift(&table);
        let mut outcomes = Vec::new();
        for _ in 0..9 {
            outcomes.push(d.dispatch(&table, HOME, 0, Wealth::W2, |h| h.slot != 0));
        }
        let to_heir = outcomes
            .iter()
            .filter(|o| matches!(o, DispatchOutcome::Target { .. }))
            .count();
        assert_eq!(to_heir, 4, "own quota 2 + at most 100% extra");
        assert_eq!(d.stats().rerouted_quota, 2);
        assert_eq!(d.stats().orphaned_quota, 4);
        assert_eq!(
            outcomes
                .iter()
                .filter(|o| **o == DispatchOutcome::Fallback)
                .count(),
            4
        );
        assert_eq!(outcomes[8], DispatchOutcome::Exhausted);
        let mut strict = ShiftDispatcher::new().with_reroute_cap_permille(0);
        strict.begin_shift(&table);
        strict.dispatch(&table, HOME, 0, Wealth::W2, |h| h.slot != 0);
        assert_eq!(strict.stats().rerouted_quota, 0);
    }

    #[test]
    fn dispatcher_checks_plan_epoch_and_origin() {
        let table = table_one_row(&[3]);
        let newer = table_one_row(&[3]);
        assert!(newer.epoch() > table.epoch(), "epochs are monotonic");
        let mut d = ShiftDispatcher::new();
        d.begin_shift(&table);
        assert_eq!(
            d.dispatch(&newer, HOME, 0, Wealth::W1, |_| true),
            DispatchOutcome::Fallback,
            "table of another plan"
        );
        assert_eq!(d.stats().stale_plan, 1);
        let rebuilt = BuildingHandle {
            generation: 2,
            ..HOME
        };
        assert_eq!(
            d.dispatch(&table, rebuilt, 0, Wealth::W1, |_| true),
            DispatchOutcome::Fallback,
            "demolished and rebuilt origin"
        );
        assert_eq!(d.stats().origin_mismatch, 1);
        assert!(matches!(
            d.dispatch(&table, HOME, 0, Wealth::W1, |_| true),
            DispatchOutcome::Target { .. }
        ));
    }

    #[test]
    fn plans_carry_epochs_owners_and_stamps() {
        let residences = [
            res(3, 0, [4, 0, 0], EducationTier::Uneducated),
            res(4, 50, [4, 0, 0], EducationTier::Uneducated),
        ];
        let workplaces = [wp(10, 20, [8, 0, 0], false)];
        let mut plan = OdPlan::default();
        let mut m = OdMatcher::new();
        m.solve(
            &residences,
            &workplaces,
            &[],
            &[],
            &[],
            &OdConfig::default(),
            &mut plan,
        );
        let first = plan.epoch;
        assert!(first > 0);
        assert_eq!(plan.morning.epoch(), first);
        assert_eq!(plan.evening.epoch(), first);
        assert_eq!(plan.morning.row_owner(1), Some(bh(4)));
        assert_eq!(plan.evening.row_owner(0), Some(bh(10)));
        assert_eq!(plan.morning.row_owner(2), None);
        let stamp = GraphStamp {
            topology_rev: 9,
            city_gen: 2,
            lineage: 1,
        };
        plan.set_stamp(Some(stamp));
        assert_eq!(plan.freight.stamp(), Some(stamp));
        m.solve(
            &residences,
            &workplaces,
            &[],
            &[],
            &[],
            &OdConfig::default(),
            &mut plan,
        );
        assert!(plan.epoch > first);
        assert_eq!(plan.morning.stamp(), None, "a new plan has no stamp yet");
        assert!(plan.morning.splits_for(u32::MAX).is_empty());
        assert_eq!(plan.morning.row_range(u32::MAX), 0..0);
    }

    fn table_to(splits: &[(u32, u32)]) -> SplitTable {
        let mut t = table_one_row(&vec![0; splits.len()]);
        for (s, &(target, quota)) in t.splits.iter_mut().zip(splits) {
            s.target = bh(target);
            s.target_index = target;
            s.quota = quota;
        }
        t
    }

    /// Dispatches until `Exhausted`: (targets, fallbacks).
    fn drain(
        d: &mut ShiftDispatcher,
        t: &SplitTable,
        alive: impl Fn(BuildingHandle) -> bool,
    ) -> (u32, u32) {
        let (mut to, mut fb) = (0, 0);
        for _ in 0..1000 {
            match d.dispatch(t, HOME, 0, Wealth::W1, &alive) {
                DispatchOutcome::Target { target, .. } => {
                    assert!(alive(target));
                    to += 1;
                }
                DispatchOutcome::Fallback => fb += 1,
                DispatchOutcome::Exhausted => return (to, fb),
            }
        }
        panic!("never exhausted");
    }

    #[test]
    fn rebase_keeps_dead_targets_dead() {
        for cap in [0, 1000] {
            let old = table_to(&[(0, 5), (1, 5)]);
            let mut d = ShiftDispatcher::new().with_reroute_cap_permille(cap);
            d.begin_shift(&old);
            let alive = |h: BuildingHandle| h.slot != 1;
            let mut before = 0;
            for _ in 0..4 {
                assert_ne!(
                    d.dispatch(&old, HOME, 0, Wealth::W1, alive),
                    DispatchOutcome::Exhausted
                );
                before += 1;
            }
            assert_eq!(d.stats().dead_targets, 1);
            // The next plan still lists the dead target (not reported yet).
            let new = table_to(&[(0, 5), (1, 5)]);
            assert!(d.rebase(&old, &new));
            let (to, fb) = drain(&mut d, &new, alive);
            assert_eq!(before + to + fb, 10, "cap {cap}: no quota granted twice");
            assert_eq!(d.stats().dead_targets, 1, "dead mark carried over");
            if cap == 1000 {
                assert_eq!(fb, 0, "the reroute extra carried over");
            }
        }
    }

    #[test]
    fn rebase_counts_agents_sent_to_demolished_targets() {
        // Five workers already went to workplace 0, which is demolished and
        // replaced by workplace 7 in the next plan.
        let old = table_to(&[(0, 5)]);
        let mut d = ShiftDispatcher::new();
        d.begin_shift(&old);
        assert_eq!(drain(&mut d, &old, |_| true), (5, 0));
        let new = table_to(&[(7, 5)]);
        assert!(d.rebase(&old, &new));
        assert_eq!(
            d.dispatch(&new, HOME, 0, Wealth::W1, |_| true),
            DispatchOutcome::Exhausted,
            "nobody is sent twice"
        );
        // Partial: 3 of 5 left before the swap, 2 go to the replacement.
        let old = table_to(&[(0, 5)]);
        d.begin_shift(&old);
        for _ in 0..3 {
            d.dispatch(&old, HOME, 0, Wealth::W1, |_| true);
        }
        let new = table_to(&[(7, 5)]);
        assert!(d.rebase(&old, &new));
        assert_eq!(drain(&mut d, &new, |_| true), (2, 0));
        // A grown quota still adds the difference only.
        let old = table_to(&[(0, 5)]);
        d.begin_shift(&old);
        assert_eq!(drain(&mut d, &old, |_| true), (5, 0));
        let new = table_to(&[(7, 4), (8, 4)]);
        assert!(d.rebase(&old, &new));
        assert_eq!(drain(&mut d, &new, |_| true), (3, 0));
    }

    #[test]
    fn rebase_never_stacks_orphans_on_rematched_quota() {
        let old = table_to(&[(0, 5), (1, 5)]);
        let mut d = ShiftDispatcher::new().with_reroute_cap_permille(0);
        d.begin_shift(&old);
        let alive = |h: BuildingHandle| h.slot != 0;
        for _ in 0..3 {
            assert!(matches!(
                d.dispatch(&old, HOME, 0, Wealth::W1, alive),
                DispatchOutcome::Target { .. }
            ));
        }
        assert_eq!(d.stats().orphaned_quota, 5);
        // Workplace 0's five workers are re-matched to workplace 2.
        let new = table_to(&[(1, 5), (2, 5)]);
        assert!(d.rebase(&old, &new));
        let (to, fb) = drain(&mut d, &new, |_| true);
        assert_eq!((to, fb), (7, 0), "orphans are not granted on top");
        // Without a re-match, the shortfall is still served as fallbacks.
        let mut d = ShiftDispatcher::new().with_reroute_cap_permille(0);
        d.begin_shift(&old);
        for _ in 0..3 {
            d.dispatch(&old, HOME, 0, Wealth::W1, alive);
        }
        let shrunk = table_to(&[(1, 5), (3, 2)]);
        assert!(d.rebase(&old, &shrunk));
        let (to, fb) = drain(&mut d, &shrunk, |_| true);
        assert_eq!(to + fb + 3, 7, "bounded by the new row quota");
        assert_eq!((to, fb), (4, 0));
    }

    #[test]
    fn rebase_reuses_its_buffers() {
        let a = table_to(&[(0, 5), (1, 5), (2, 5)]);
        let b = table_to(&[(0, 5), (1, 5), (2, 5)]);
        let mut d = ShiftDispatcher::new();
        d.begin_shift(&a);
        d.dispatch(&a, HOME, 0, Wealth::W1, |_| true);
        // Warm up: both buffer sets exist after two rebases.
        assert!(d.rebase(&a, &b));
        assert!(d.rebase(&b, &a));
        let ptrs = |d: &ShiftDispatcher| {
            [
                d.remaining.as_ptr() as usize,
                d.scratch.remaining.as_ptr() as usize,
                d.row_sent.as_ptr() as usize,
                d.scratch.row_sent.as_ptr() as usize,
                d.dead.as_ptr() as usize,
                d.scratch.dead.as_ptr() as usize,
                d.scratch.matched.as_ptr() as usize,
            ]
        };
        let mut warm = ptrs(&d);
        warm[..6].sort_unstable();
        for k in 0..6 {
            let (from, to) = if k % 2 == 0 { (&a, &b) } else { (&b, &a) };
            assert!(d.rebase(from, to));
            let mut now = ptrs(&d);
            assert_eq!(now[6], warm[6], "matched buffer reused");
            now[..6].sort_unstable();
            assert_eq!(now, warm, "no new buffers on a steady-state rebase");
        }
        assert_eq!(d.stats().dispatched, 1);
    }

    #[test]
    fn dispatcher_checks_table_kind() {
        let residences = [res(3, 0, [4, 0, 0], EducationTier::Uneducated)];
        let workplaces = [wp(10, 20, [8, 0, 0], false)];
        let mut plan = OdPlan::default();
        assert_eq!(plan.evening.kind(), TableKind::Evening);
        OdMatcher::new().solve(
            &residences,
            &workplaces,
            &[],
            &[],
            &[],
            &OdConfig::default(),
            &mut plan,
        );
        assert_eq!(plan.morning.epoch(), plan.evening.epoch());
        let kinds = [
            plan.morning.kind(),
            plan.evening.kind(),
            plan.school_morning.kind(),
            plan.school_evening.kind(),
            plan.freight.kind(),
        ];
        for (i, a) in kinds.iter().enumerate() {
            for b in &kinds[i + 1..] {
                assert_ne!(a, b, "every table has its own kind");
            }
        }
        let mut d = ShiftDispatcher::new();
        d.begin_shift(&plan.morning);
        assert_eq!(d.plan_kind(), Some(TableKind::Morning));
        assert_eq!(
            d.dispatch(&plan.evening, bh(10), 0, Wealth::W1, |_| true),
            DispatchOutcome::Fallback
        );
        assert_eq!(
            d.dispatch(&plan.school_morning, bh(3), 0, Wealth::W1, |_| true),
            DispatchOutcome::Fallback
        );
        assert_eq!(d.stats().stale_plan, 2);
        assert!(matches!(
            d.dispatch(&plan.morning, bh(3), 0, Wealth::W1, |_| true),
            DispatchOutcome::Target { .. }
        ));
        // Rebasing a morning shift onto the evening table is refused.
        assert!(!d.rebase(&plan.morning, &plan.evening));
        assert_eq!(d.plan_kind(), Some(TableKind::Evening));
        assert!(!d.rebase(&plan.morning, &plan.morning), "no longer owned");
    }

    #[test]
    fn spatial_grid_is_exact_at_extreme_coordinates() {
        let mut rng = crate::rng::SplitMix64::new(7);
        let mut pos: Vec<[i32; 2]> = Vec::new();
        for i in 0..300u32 {
            let p = match i % 4 {
                0 => [i32::MIN, i32::MIN],
                1 => [i32::MAX, i32::MAX],
                _ => [
                    i32::from_ne_bytes(rng.next_u32().to_ne_bytes()),
                    i32::from_ne_bytes(rng.next_u32().to_ne_bytes()),
                ],
            };
            pos.push(p);
        }
        let list: Vec<u32> = (0..300).collect();
        let mut rem = vec![1u32; pos.len()];
        for i in (0..300).step_by(7) {
            rem[i] = 0;
        }
        let mut grid = SpatialGrid::default();
        grid.build(&list, &pos, 1);
        assert!(i64::from(grid.w) * i64::from(grid.h) <= 1 << 20);
        let mut out = Vec::new();
        let queries = [
            [0, 0],
            [i32::MIN, i32::MAX],
            [i32::MAX, i32::MAX],
            [i32::MIN, 0],
        ];
        for p in queries {
            for max_dist in [u32::MAX, u32::MAX - 1, 1 << 31, 1 << 20, 0] {
                for k in [1, 5, 40] {
                    grid.nearest(p, k, &pos, &rem, max_dist, &mut out);
                    let mut brute: Vec<(u32, u32)> = list
                        .iter()
                        .filter(|&&i| rem[i as usize] > 0)
                        .map(|&i| (manhattan(p, pos[i as usize]), i))
                        .filter(|&(d, _)| d <= max_dist)
                        .collect();
                    brute.sort_unstable();
                    brute.truncate(k);
                    assert_eq!(out, brute, "p {p:?} max {max_dist} k {k}");
                }
            }
        }
    }

    // ---- Incremental delta-matching, cancellation and rebase ----------------

    fn inc_with(
        cfg: OdConfig,
        residences: &[Residence],
        workplaces: &[Workplace],
    ) -> IncrementalOd {
        let mut o = IncrementalOd::new(cfg);
        o.rebuild(residences, workplaces, &[], &[], &[]);
        o.verify().unwrap();
        o
    }

    fn inc(residences: &[Residence], workplaces: &[Workplace]) -> IncrementalOd {
        inc_with(OdConfig::default(), residences, workplaces)
    }

    /// `(target, wealth, quota)` of a morning row, by handle.
    fn row_of(o: &IncrementalOd, id: BuildingHandle) -> Vec<(BuildingHandle, Wealth, u32)> {
        let row = o.residence_row(id).unwrap();
        o.plan()
            .morning
            .splits_for(row)
            .iter()
            .map(|s| (s.target, s.wealth, s.quota))
            .collect()
    }

    fn quota_to(o: &IncrementalOd, from: BuildingHandle, to: BuildingHandle) -> u32 {
        row_of(o, from)
            .iter()
            .filter(|s| s.0 == to)
            .map(|s| s.2)
            .sum()
    }

    fn apply(o: &mut IncrementalOd, delta: &OdDelta) -> DeltaReport {
        let epoch = o.plan().epoch;
        let rep = o.apply_delta(delta, &|| false).unwrap();
        o.verify().unwrap();
        assert!(o.plan().epoch > epoch, "every update is a new plan epoch");
        assert!(!o.has_pending_matches());
        rep
    }

    #[test]
    fn workplace_demolition_rematches_only_its_workers() {
        let residences = [
            res(0, 0, [10, 0, 0], EducationTier::Uneducated),
            res(1, 100, [10, 0, 0], EducationTier::Uneducated),
            res(2, 5000, [8, 0, 0], EducationTier::Uneducated),
        ];
        let workplaces = [
            wp(10, 50, [10, 0, 0], false),
            wp(11, 5050, [8, 0, 0], false),
            wp(12, 300, [30, 0, 0], false),
        ];
        let mut o = inc(&residences, &workplaces);
        assert_eq!(o.plan().stats.workers_matched, 28);
        let far_before = row_of(&o, bh(2));
        let to_w12 = [quota_to(&o, bh(0), bh(12)), quota_to(&o, bh(1), bh(12))];
        let rep = apply(
            &mut o,
            &OdDelta {
                demolished: vec![bh(10)],
                ..OdDelta::default()
            },
        );
        assert_eq!(rep.demolished, 1);
        assert_eq!(rep.dropped_quota, 10);
        assert_eq!(rep.matched_quota, 10, "freed workers move to the open jobs");
        assert_eq!(o.plan().stats.workers_matched, 28);
        assert_eq!(row_of(&o, bh(2)), far_before, "unrelated commute untouched");
        assert!(quota_to(&o, bh(0), bh(12)) >= to_w12[0]);
        assert!(quota_to(&o, bh(1), bh(12)) >= to_w12[1]);
        assert!(o.plan().morning.all().iter().all(|s| s.target != bh(10)));
        assert_eq!(o.workplace_row(bh(10)), None);
        assert_eq!(o.plan().evening.row_owner(0), Some(BuildingHandle::NONE));
        assert!(o.plan().evening.splits_for(0).is_empty());
    }

    #[test]
    fn residence_demolition_fills_freed_jobs_from_new_and_idle_houses() {
        let workplaces = [wp(10, 0, [20, 0, 0], false)];
        let residences = [
            res(0, 10, [15, 0, 0], EducationTier::Uneducated),
            res(1, 20, [15, 0, 0], EducationTier::Uneducated),
        ];
        let mut o = inc(&residences, &workplaces);
        assert_eq!(o.plan().stats.workers_matched, 20);
        let idle_before = quota_to(&o, bh(1), bh(10));
        assert!(idle_before < 15, "house 1 starts with idle workers");
        let new_house = res(2, 5, [6, 0, 0], EducationTier::Uneducated);
        let rep = apply(
            &mut o,
            &OdDelta {
                demolished: vec![bh(0)],
                residences: vec![new_house],
                ..OdDelta::default()
            },
        );
        assert_eq!((rep.demolished, rep.built), (1, 1));
        assert_eq!(o.residence_row(bh(0)), None);
        assert_eq!(o.residence_row(bh(2)), Some(0), "the vacant row is reused");
        assert_eq!(
            o.plan().stats.workers_matched,
            20,
            "every freed job is refilled"
        );
        assert_eq!(quota_to(&o, bh(2), bh(10)), 6, "the nearest house first");
        assert!(quota_to(&o, bh(1), bh(10)) >= idle_before);
        assert_eq!(quota_to(&o, bh(1), bh(10)), 14);
    }

    #[test]
    fn upgrades_keep_existing_splits_and_match_only_the_delta() {
        let residences = [
            res(0, 0, [0, 10, 0], EducationTier::HighSchool),
            res(1, 520, [0, 5, 0], EducationTier::HighSchool),
        ];
        let workplaces = [
            wp(10, 10, [0, 10, 0], false),
            wp(11, 500, [0, 20, 0], false),
        ];
        let mut o = inc(&residences, &workplaces);
        assert_eq!(row_of(&o, bh(0)), vec![(bh(10), Wealth::W2, 10)]);
        let other = row_of(&o, bh(1));
        let mut bigger = residences[0];
        bigger.workers = [0, 18, 0];
        let rep = apply(
            &mut o,
            &OdDelta {
                residences: vec![bigger],
                ..OdDelta::default()
            },
        );
        assert_eq!(
            (rep.upgraded, rep.trimmed_quota, rep.matched_quota),
            (1, 0, 8)
        );
        assert_eq!(
            row_of(&o, bh(0)),
            vec![(bh(10), Wealth::W2, 10), (bh(11), Wealth::W2, 8)]
        );
        assert_eq!(row_of(&o, bh(1)), other);

        // A workplace upgrade with no idle worker changes no split.
        let before: Vec<_> = o.plan().morning.all().to_vec();
        let mut more_jobs = workplaces[0];
        more_jobs.jobs = [0, 16, 0];
        let rep = apply(
            &mut o,
            &OdDelta {
                workplaces: vec![more_jobs],
                ..OdDelta::default()
            },
        );
        assert_eq!((rep.upgraded, rep.matched_quota), (1, 0));
        assert_eq!(o.plan().morning.all(), &before[..]);
        assert_eq!(o.plan().stats.jobs_total, 36);
    }

    #[test]
    fn downgrades_trim_farthest_excess_and_keep_mirrors() {
        let residences = [res(0, 0, [20, 0, 0], EducationTier::Uneducated)];
        let workplaces = [
            wp(10, 10, [10, 0, 0], false),
            wp(11, 900, [10, 0, 0], false),
        ];
        let mut o = inc(&residences, &workplaces);
        let mut smaller = residences[0];
        smaller.workers = [12, 0, 0];
        let rep = apply(
            &mut o,
            &OdDelta {
                residences: vec![smaller],
                ..OdDelta::default()
            },
        );
        assert_eq!((rep.downgraded, rep.trimmed_quota), (1, 8));
        assert_eq!(
            row_of(&o, bh(0)),
            vec![(bh(10), Wealth::W1, 10), (bh(11), Wealth::W1, 2)],
            "the far split is trimmed first"
        );
        assert_eq!(o.plan().evening.total_quota(), 12);

        // Workplace downgrade: the farthest house loses its excess.
        let residences = [
            res(0, 10, [6, 0, 0], EducationTier::Uneducated),
            res(1, 2000, [6, 0, 0], EducationTier::Uneducated),
        ];
        let workplaces = [wp(10, 0, [12, 0, 0], false)];
        let mut o = inc(&residences, &workplaces);
        let mut fewer = workplaces[0];
        fewer.jobs = [8, 0, 0];
        let rep = apply(
            &mut o,
            &OdDelta {
                workplaces: vec![fewer],
                ..OdDelta::default()
            },
        );
        assert_eq!((rep.downgraded, rep.trimmed_quota), (1, 4));
        assert_eq!(quota_to(&o, bh(0), bh(10)), 6);
        assert_eq!(quota_to(&o, bh(1), bh(10)), 2);
        assert_eq!(o.plan().stats.unmatched_by_wealth, [4, 0, 0]);
    }

    #[test]
    fn downgraded_nuclear_plant_drops_uneducated_fallback_first() {
        // One educated and one uneducated (fallback) worker group share the
        // plant; the uneducated group is nearer but is trimmed first.
        let residences = [
            res(0, 3000, [0, 6, 0], EducationTier::University),
            res(1, 10, [0, 6, 0], EducationTier::Uneducated),
        ];
        let workplaces = [wp(10, 0, [0, 12, 0], true)];
        let mut o = inc(&residences, &workplaces);
        assert_eq!(o.plan().stats.educated_jobs_by_uneducated, 6);
        let mut fewer = workplaces[0];
        fewer.jobs = [0, 8, 0];
        apply(
            &mut o,
            &OdDelta {
                workplaces: vec![fewer],
                ..OdDelta::default()
            },
        );
        assert_eq!(quota_to(&o, bh(0), bh(10)), 6);
        assert_eq!(quota_to(&o, bh(1), bh(10)), 2);
    }

    #[test]
    fn new_nuclear_plant_takes_freed_educated_workers_first() {
        // A big chunk makes the first house take all of the office's jobs.
        let cfg = OdConfig {
            chunk: 100,
            ..OdConfig::default()
        };
        let residences = [
            res(0, 3000, [0, 10, 0], EducationTier::University),
            res(1, 100, [0, 10, 0], EducationTier::Uneducated),
        ];
        let workplaces = [wp(10, 3000, [0, 10, 0], false)];
        let mut o = inc_with(cfg, &residences, &workplaces);
        assert_eq!(quota_to(&o, bh(0), bh(10)), 10);
        assert_eq!(o.plan().stats.unmatched_by_wealth[1], 10);
        let plant = wp(20, 100, [0, 10, 0], true);
        let rep = apply(
            &mut o,
            &OdDelta {
                demolished: vec![bh(10)],
                workplaces: vec![plant],
                ..OdDelta::default()
            },
        );
        assert_eq!(rep.matched_quota, 10);
        let s = o.plan().stats;
        assert_eq!(s.educated_jobs_by_educated, 10, "{s:?}");
        assert_eq!(s.educated_jobs_by_uneducated, 0);
        assert_eq!(quota_to(&o, bh(0), bh(20)), 10, "freed educated workers");
        assert!(
            row_of(&o, bh(1)).is_empty(),
            "the nearer uneducated house waits"
        );
    }

    #[test]
    fn rebuilt_and_regenerated_buildings_are_rematched() {
        let residences = [
            res(0, 0, [8, 0, 0], EducationTier::Uneducated),
            res(1, 50, [8, 0, 0], EducationTier::Uneducated),
        ];
        let workplaces = [wp(10, 20, [20, 0, 0], false)];
        let mut o = inc(&residences, &workplaces);
        // Same handle, new education: re-matched from scratch.
        let mut schooled = residences[0];
        schooled.education = EducationTier::University;
        let rep = apply(
            &mut o,
            &OdDelta {
                residences: vec![schooled],
                ..OdDelta::default()
            },
        );
        assert_eq!(
            (rep.rebuilt, rep.dropped_quota, rep.matched_quota),
            (1, 8, 8)
        );
        // Same slot, new generation: the old building is replaced in its row.
        let reborn = Residence {
            id: BuildingHandle {
                slot: 1,
                generation: 2,
            },
            workers: [3, 0, 0],
            ..residences[1]
        };
        let rep = apply(
            &mut o,
            &OdDelta {
                residences: vec![reborn],
                demolished: vec![bh(77)],
                ..OdDelta::default()
            },
        );
        assert_eq!((rep.demolished, rep.built, rep.unknown), (1, 1, 1));
        assert_eq!(o.residence_row(bh(1)), None);
        assert_eq!(o.residence_row(reborn.id), Some(1));
        assert_eq!(o.plan().morning.row_owner(1), Some(reborn.id));
        assert_eq!(o.plan().stats.workers_matched, 11);
    }

    #[test]
    fn regenerated_building_is_vacated_in_every_table() {
        let src = |slot: u32, generation: u32| FreightSource {
            id: BuildingHandle { slot, generation },
            edge: EdgeHandle::INVALID,
            pos: [20, 0],
            good: 1,
            units: 6,
        };
        let sink = |slot: u32, generation: u32| FreightSink {
            id: BuildingHandle { slot, generation },
            edge: EdgeHandle::INVALID,
            pos: [20, 0],
            good: 1,
            demand: 6,
        };
        let residences = [res(0, 0, [8, 0, 0], EducationTier::Uneducated)];
        // Slot 10 is a factory: workplace, freight source and freight sink.
        let workplaces = [wp(10, 20, [8, 0, 0], false)];
        let mut o = IncrementalOd::new(OdConfig::default());
        o.rebuild(
            &residences,
            &workplaces,
            &[],
            &[src(10, 1), src(30, 1)],
            &[sink(10, 1), sink(31, 1)],
        );
        o.verify().unwrap();
        assert!(o.plan().freight.total_quota() > 0);
        // The factory is regenerated in place: only its workplace row is
        // listed with the new generation.
        let reborn = Workplace {
            id: BuildingHandle {
                slot: 10,
                generation: 2,
            },
            ..workplaces[0]
        };
        let rep = apply(
            &mut o,
            &OdDelta {
                workplaces: vec![reborn],
                ..OdDelta::default()
            },
        );
        assert_eq!(rep.demolished, 3, "workplace, source and sink rows");
        assert_eq!(rep.built, 1);
        assert_eq!(o.workplace_row(reborn.id), Some(0));
        assert_eq!(o.freight_source_row(bh(10)), None, "old source is gone");
        assert_eq!(o.freight_sink_row(bh(10)), None, "old sink is gone");
        let old = bh(10);
        assert!(o.freight_sources().iter().all(|b| b.id != old));
        assert!(o.freight_sinks().iter().all(|b| b.id != old));
        assert!(o.plan().freight.all().iter().all(|s| s.target != old));
        for r in 0..o.plan().freight.rows() {
            assert_ne!(o.plan().freight.row_owner(r), Some(old));
        }
        assert_eq!(o.plan().stats.workers_matched, 8);
    }

    #[test]
    fn rebuild_ignores_counts_of_vacant_rows() {
        let vacant_house = Residence {
            id: BuildingHandle::NONE,
            ..res(0, 10, [9, 0, 0], EducationTier::Uneducated)
        };
        let vacant_work = Workplace {
            id: BuildingHandle::NONE,
            ..wp(0, 15, [9, 0, 0], false)
        };
        let vacant_school = School {
            id: BuildingHandle::NONE,
            edge: EdgeHandle::INVALID,
            pos: [5, 0],
            seats: 4,
        };
        let mut house = res(1, 0, [4, 0, 0], EducationTier::Uneducated);
        house.students = 2;
        let residences = [vacant_house, house];
        let workplaces = [vacant_work, wp(2, 20, [4, 0, 0], false)];
        let mut o = IncrementalOd::new(OdConfig::default());
        o.rebuild(&residences, &workplaces, &[vacant_school], &[], &[]);
        o.verify().unwrap();
        assert!(o.plan().morning.splits_for(0).is_empty());
        assert!(o.plan().evening.splits_for(0).is_empty());
        assert_eq!(o.plan().stats.workers_total, 4);
        assert_eq!(o.plan().stats.workers_matched, 4);
        assert_eq!(o.plan().stats.students_matched, 0);
        assert_eq!(o.residences()[0].workers, [0; 3]);
        // The vacant row is reused by the next new building.
        let rep = apply(
            &mut o,
            &OdDelta {
                residences: vec![res(5, 30, [1, 0, 0], EducationTier::Uneducated)],
                ..OdDelta::default()
            },
        );
        assert_eq!(rep.built, 1);
        assert_eq!(o.residence_row(bh(5)), Some(0));
    }

    /// A deterministic scattered city for solver-level tests.
    fn scattered(n: u32) -> (Vec<Residence>, Vec<Workplace>) {
        let mut rng = crate::rng::SplitMix64::new(42);
        let mut coord = || i32::try_from(rng.range(0, 6000)).unwrap();
        let residences = (0..n)
            .map(|i| {
                let tier = [
                    EducationTier::Uneducated,
                    EducationTier::HighSchool,
                    EducationTier::University,
                ][(i % 3) as usize];
                let mut r = res(i, 0, [6 + i % 7, 3 + i % 5, i % 3], tier);
                r.pos = [coord(), coord()];
                r
            })
            .collect();
        let workplaces = (0..n / 3)
            .map(|j| {
                let mut w = wp(10_000 + j, 0, [14, 9, 2], j % 9 == 0);
                w.pos = [coord(), coord()];
                w
            })
            .collect();
        (residences, workplaces)
    }

    fn table_rows(t: &SplitTable) -> Vec<(u32, Option<BuildingHandle>, Vec<OdSplit>)> {
        (0..t.rows())
            .map(|r| (r, t.row_owner(r), t.splits_for(r).to_vec()))
            .collect()
    }

    #[test]
    fn full_solve_is_deterministic_and_cancellable() {
        let (residences, workplaces) = scattered(600);
        let cfg = OdConfig::default();
        let mut a = OdPlan::default();
        let mut b = OdPlan::default();
        OdMatcher::new().solve(&residences, &workplaces, &[], &[], &[], &cfg, &mut a);
        let mut m = OdMatcher::new();
        m.solve(&residences, &workplaces, &[], &[], &[], &cfg, &mut b);
        assert_eq!(table_rows(&a.morning), table_rows(&b.morning));
        assert_eq!(table_rows(&a.evening), table_rows(&b.evening));
        assert_eq!(a.stats, b.stats);
        let s = a.stats;
        assert_eq!(
            s.workers_matched + s.unmatched_by_wealth.iter().sum::<u64>(),
            s.workers_total
        );
        assert!(s.workers_matched * 100 >= s.jobs_total * 95, "{s:?}");

        // Cancelled at once, or half-way: `b` keeps the previous plan.
        let epoch = b.epoch;
        for after in [0u32, 20] {
            let polls = std::cell::Cell::new(0u32);
            let cancel = || {
                polls.set(polls.get() + 1);
                polls.get() > after
            };
            let r = m.solve_with_cancel(
                &residences,
                &workplaces,
                &[],
                &[],
                &[],
                &cfg,
                &mut b,
                &cancel,
            );
            assert_eq!(r, Err(SolveError::Cancelled));
            assert_eq!(b.epoch, epoch);
            assert_eq!(table_rows(&b.morning), table_rows(&a.morning));
        }
        // The same matcher still solves the same plan afterwards.
        m.solve(&residences, &workplaces, &[], &[], &[], &cfg, &mut b);
        assert_eq!(table_rows(&a.morning), table_rows(&b.morning));
    }

    #[test]
    fn cancelled_delta_stays_valid_and_rematch_finishes_it() {
        let (residences, workplaces) = scattered(300);
        let mut o = inc(&residences, &workplaces);
        let delta = OdDelta {
            demolished: vec![workplaces[3].id, workplaces[7].id, residences[5].id],
            residences: vec![Residence {
                id: bh(5000),
                ..residences[9]
            }],
            workplaces: vec![Workplace {
                jobs: [40, 40, 10],
                ..workplaces[11]
            }],
            ..OdDelta::default()
        };
        let mut direct = o.clone();
        let want = direct.apply_delta(&delta, &|| false).unwrap();
        direct.verify().unwrap();

        let err = o.apply_delta(&delta, &|| true);
        assert_eq!(err, Err(SolveError::Cancelled));
        o.verify().unwrap();
        assert!(o.has_pending_matches());
        assert!(o.plan().stats.workers_matched < direct.plan().stats.workers_matched);
        let rep = o.rematch(&|| false).unwrap();
        o.verify().unwrap();
        assert!(!o.has_pending_matches());
        assert_eq!(rep.matched_quota, want.matched_quota);
        assert_eq!(
            table_rows(&o.plan().morning),
            table_rows(&direct.plan().morning)
        );
        assert_eq!(o.plan().stats, direct.plan().stats);
    }

    #[test]
    fn delta_never_moves_untouched_commutes() {
        let (residences, workplaces) = scattered(900);
        let mut o = inc(&residences, &workplaces);
        let before = o.plan().clone();
        let mut delta = OdDelta::default();
        for j in [2usize, 30, 61, 88] {
            delta.demolished.push(workplaces[j].id);
        }
        for i in [4usize, 50, 400] {
            delta.demolished.push(residences[i].id);
        }
        let mut up = residences[10];
        up.workers = up.workers.map(|w| w * 2);
        let mut down = workplaces[40];
        down.jobs = down.jobs.map(|j| j / 3);
        delta.residences.push(up);
        delta.workplaces.push(down);
        delta.workplaces.push(Workplace {
            id: bh(90_000),
            ..workplaces[5]
        });
        apply(&mut o, &delta);
        // Every split between two buildings the delta does not touch keeps
        // (at least) its quota, in the same row with the same target index.
        let mut kept = 0;
        for r in 0..before.morning.rows() {
            let Some(owner) = before.morning.row_owner(r) else {
                continue;
            };
            if delta.touches(owner) {
                continue;
            }
            for s in before.morning.splits_for(r) {
                if delta.touches(s.target) {
                    continue;
                }
                let now = o
                    .plan()
                    .morning
                    .splits_for(r)
                    .iter()
                    .find(|x| x.target_index == s.target_index && x.wealth == s.wealth)
                    .map_or(0, |x| x.quota);
                assert!(now >= s.quota, "row {r}: {s:?} -> {now}");
                kept += 1;
            }
        }
        assert!(kept > 1000, "{kept}");
    }

    #[test]
    fn dispatcher_rebase_carries_sent_agents_over() {
        let residences = [
            res(0, 0, [10, 0, 0], EducationTier::Uneducated),
            res(1, 4000, [6, 0, 0], EducationTier::Uneducated),
        ];
        let workplaces = [
            wp(10, 10, [10, 0, 0], false),
            wp(11, 4010, [6, 0, 0], false),
        ];
        let mut o = inc(&residences, &workplaces);
        let mut d = ShiftDispatcher::new();
        d.begin_shift(&o.plan().morning);
        for _ in 0..7 {
            assert!(matches!(
                d.dispatch(&o.plan().morning, bh(0), 0, Wealth::W1, |_| true),
                DispatchOutcome::Target { .. }
            ));
        }
        let old = o.plan().morning.clone();
        apply(
            &mut o,
            &OdDelta {
                demolished: vec![bh(11)],
                ..OdDelta::default()
            },
        );
        assert_eq!(
            d.dispatch(&o.plan().morning, bh(0), 0, Wealth::W1, |_| true),
            DispatchOutcome::Fallback,
            "old shift, new plan"
        );
        assert!(d.rebase(&old, &o.plan().morning));
        let mut more = 0;
        while let DispatchOutcome::Target { .. } =
            d.dispatch(&o.plan().morning, bh(0), 0, Wealth::W1, |_| true)
        {
            more += 1;
        }
        assert_eq!(more, 3, "7 of 10 were already sent");
        assert_eq!(d.stats().dispatched, 10);
        // A table of another plan cannot be rebased onto.
        assert!(!d.rebase(&old, &o.plan().morning));
    }
}
