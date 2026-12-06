//! Incremental OD delta-matching.
//!
//! [`IncrementalOd`] owns the building tables and the [`OdPlan`] of a city
//! and applies [`OdDelta`]s (demolitions, density changes, new buildings)
//! without a full re-solve:
//!
//! 1. Splits of demolished (or rebuilt) buildings are dropped. Their
//!    counterparts get the capacity back.
//! 2. A density *downgrade* trims only the excess quota of that building:
//!    farthest splits first, and at `requires_educated` workplaces the
//!    uneducated fallback workers first. The counterparts get the capacity
//!    back.
//! 3. A density *upgrade* keeps every split and adds only the new supply or
//!    demand.
//! 4. All remaining open supply (new houses, upgraded houses, freed and
//!    previously unmatched workers) is matched against the open capacity
//!    with the same `(Wealth, Education)` passes as the full solve. The
//!    scarcer side picks, so a few freed jobs take their nearest idle
//!    workers.
//!
//! Splits between buildings that the delta does not touch are never moved or
//! reduced. Rows are stable: a building keeps its row for life, so its
//! untouched splits keep their row and `target_index` too. Rows of
//! demolished buildings become vacant (owner [`BuildingHandle::NONE`]) and
//! are reused by later new buildings.

use std::borrow::Cow;
use std::collections::HashMap;

use super::{
    Assign, BuildingHandle, CommuteModel, EconInputs, EconStats, FreightSink, FreightSource,
    OdConfig, OdMatcher, OdPlan, Orient, Residence, School, SplitTable, Tables, Usage, Wealth,
    Workplace, manhattan,
};
use crate::flow_field::SolveError;
use crate::graph::EdgeHandle;
use crate::util::{HeapBytes, to_u32};

/// Building changes since the last plan update.
///
/// Demolitions apply first, to every table that holds the handle (an
/// industrial building can be a workplace, a freight source and a freight
/// sink). Then each listed building is inserted or updated by handle:
///
/// * Same handle, only counts changed (and maybe the road edge): density
///   upgrade or downgrade.
/// * Same handle, any other field changed (position, education,
///   `requires_educated`, kind, good): the building is re-matched from
///   scratch.
/// * Same slot, other generation: the old building is demolished (in every
///   table that holds it, like a listed demolition) and the new one is
///   built.
/// * Unknown slot: a new building.
#[derive(Clone, Debug, Default)]
pub struct OdDelta {
    /// Demolished buildings.
    pub demolished: Vec<BuildingHandle>,
    /// New or changed residences.
    pub residences: Vec<Residence>,
    /// New or changed workplaces.
    pub workplaces: Vec<Workplace>,
    /// New or changed schools.
    pub schools: Vec<School>,
    /// New or changed freight sources.
    pub freight_sources: Vec<FreightSource>,
    /// New or changed freight sinks.
    pub freight_sinks: Vec<FreightSink>,
}

impl OdDelta {
    /// Number of listed edits.
    #[must_use]
    pub fn len(&self) -> usize {
        self.demolished.len()
            + self.residences.len()
            + self.workplaces.len()
            + self.schools.len()
            + self.freight_sources.len()
            + self.freight_sinks.len()
    }

    /// `true` if the delta lists no edit.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Removes all edits, keeping the buffers.
    pub fn clear(&mut self) {
        self.demolished.clear();
        self.residences.clear();
        self.workplaces.clear();
        self.schools.clear();
        self.freight_sources.clear();
        self.freight_sinks.clear();
    }

    /// `true` if the delta demolishes or lists `id`.
    #[must_use]
    pub fn touches(&self, id: BuildingHandle) -> bool {
        self.demolished.contains(&id)
            || self.residences.iter().any(|b| b.id == id)
            || self.workplaces.iter().any(|b| b.id == id)
            || self.schools.iter().any(|b| b.id == id)
            || self.freight_sources.iter().any(|b| b.id == id)
            || self.freight_sinks.iter().any(|b| b.id == id)
    }
}

/// What one plan update did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DeltaReport {
    /// Table rows vacated by demolitions (once per table holding the
    /// building).
    pub demolished: u32,
    /// New table rows.
    pub built: u32,
    /// Buildings with higher counts and no lower count.
    pub upgraded: u32,
    /// Buildings with at least one lower count.
    pub downgraded: u32,
    /// Buildings re-matched from scratch (a non-count field changed).
    pub rebuilt: u32,
    /// Demolitions or updates of handles that are not in any table.
    pub unknown: u32,
    /// Quota dropped with demolished or rebuilt buildings.
    pub dropped_quota: u64,
    /// Quota trimmed by downgrades.
    pub trimmed_quota: u64,
    /// Quota matched by this update.
    pub matched_quota: u64,
}

/// A building row of one table.
trait Row: Copy {
    fn id(&self) -> BuildingHandle;
    fn vacant() -> Self;
    /// Same building apart from its counts and road edge.
    fn same_shape(&self, other: &Self) -> bool;
    fn counts(&self) -> [u32; 4];
}

impl Row for Residence {
    fn id(&self) -> BuildingHandle {
        self.id
    }

    fn vacant() -> Self {
        Self {
            id: BuildingHandle::NONE,
            edge: EdgeHandle::INVALID,
            pos: [0, 0],
            workers: [0; 3],
            education: super::EducationTier::Uneducated,
            students: 0,
        }
    }

    fn same_shape(&self, other: &Self) -> bool {
        self.pos == other.pos && self.education == other.education
    }

    fn counts(&self) -> [u32; 4] {
        [
            self.workers[0],
            self.workers[1],
            self.workers[2],
            self.students,
        ]
    }
}

impl Row for Workplace {
    fn id(&self) -> BuildingHandle {
        self.id
    }

    fn vacant() -> Self {
        Self {
            id: BuildingHandle::NONE,
            edge: EdgeHandle::INVALID,
            pos: [0, 0],
            jobs: [0; 3],
            kind: super::WorkplaceKind::Commercial,
            requires_educated: false,
        }
    }

    fn same_shape(&self, other: &Self) -> bool {
        self.pos == other.pos
            && self.kind == other.kind
            && self.requires_educated == other.requires_educated
    }

    fn counts(&self) -> [u32; 4] {
        [self.jobs[0], self.jobs[1], self.jobs[2], 0]
    }
}

impl Row for School {
    fn id(&self) -> BuildingHandle {
        self.id
    }

    fn vacant() -> Self {
        Self {
            id: BuildingHandle::NONE,
            edge: EdgeHandle::INVALID,
            pos: [0, 0],
            seats: 0,
        }
    }

    fn same_shape(&self, other: &Self) -> bool {
        self.pos == other.pos
    }

    fn counts(&self) -> [u32; 4] {
        [self.seats, 0, 0, 0]
    }
}

impl Row for FreightSource {
    fn id(&self) -> BuildingHandle {
        self.id
    }

    fn vacant() -> Self {
        Self {
            id: BuildingHandle::NONE,
            edge: EdgeHandle::INVALID,
            pos: [0, 0],
            good: 0,
            units: 0,
        }
    }

    fn same_shape(&self, other: &Self) -> bool {
        self.pos == other.pos && self.good == other.good
    }

    fn counts(&self) -> [u32; 4] {
        [self.units, 0, 0, 0]
    }
}

impl Row for FreightSink {
    fn id(&self) -> BuildingHandle {
        self.id
    }

    fn vacant() -> Self {
        Self {
            id: BuildingHandle::NONE,
            edge: EdgeHandle::INVALID,
            pos: [0, 0],
            good: 0,
            demand: 0,
        }
    }

    fn same_shape(&self, other: &Self) -> bool {
        self.pos == other.pos && self.good == other.good
    }

    fn counts(&self) -> [u32; 4] {
        [self.demand, 0, 0, 0]
    }
}

/// One building table with stable rows and a slot index.
#[derive(Clone, Debug)]
struct Table<T> {
    rows: Vec<T>,
    index: HashMap<u32, u32>,
    free: Vec<u32>,
    /// Rows whose splits must all be dropped in this update.
    reset: Vec<bool>,
    changed: bool,
}

impl<T> Default for Table<T> {
    fn default() -> Self {
        Self {
            rows: Vec::new(),
            index: HashMap::new(),
            free: Vec::new(),
            reset: Vec::new(),
            changed: false,
        }
    }
}

impl<T: Row> Table<T> {
    fn load(&mut self, src: &[T]) {
        self.rows.clear();
        self.rows.extend_from_slice(src);
        self.index.clear();
        self.free.clear();
        for (r, b) in (0u32..).zip(src) {
            let id = b.id();
            if id == BuildingHandle::NONE {
                self.free.push(r);
            } else {
                // A duplicated slot keeps its first row; later copies are
                // matched but cannot be addressed by a delta.
                self.index.entry(id.slot).or_insert(r);
            }
        }
        // Lowest vacant row is reused first.
        self.free.reverse();
        self.reset.clear();
        self.changed = false;
    }

    fn begin(&mut self) {
        self.reset.clear();
        self.reset.resize(self.rows.len(), false);
        self.changed = false;
    }

    fn row_of(&self, id: BuildingHandle) -> Option<u32> {
        let &r = self.index.get(&id.slot)?;
        (self.rows.get(r as usize)?.id() == id).then_some(r)
    }

    fn vacate(&mut self, r: u32) {
        let ru = r as usize;
        if let Some(b) = self.rows.get_mut(ru) {
            *b = T::vacant();
        }
        if let Some(f) = self.reset.get_mut(ru) {
            *f = true;
        }
        self.free.push(r);
        self.changed = true;
    }

    /// Vacates the row of another generation of `id`'s slot, if any (the
    /// building was regenerated in place).
    fn vacate_other_generation(&mut self, id: BuildingHandle) -> bool {
        let Some(&r) = self.index.get(&id.slot) else {
            return false;
        };
        match self.rows.get(r as usize).map(Row::id) {
            Some(old) if old != id => self.demolish(old),
            _ => false,
        }
    }

    fn demolish(&mut self, id: BuildingHandle) -> bool {
        let Some(r) = self.row_of(id) else {
            return false;
        };
        self.index.remove(&id.slot);
        self.vacate(r);
        true
    }

    fn put(&mut self, r: u32, b: T) {
        let ru = r as usize;
        if let Some(slot) = self.rows.get_mut(ru) {
            *slot = b;
        }
        if let Some(f) = self.reset.get_mut(ru) {
            *f = true;
        }
        self.changed = true;
    }

    fn upsert(&mut self, b: T, rep: &mut DeltaReport) {
        let id = b.id();
        if id == BuildingHandle::NONE {
            rep.unknown += 1;
            return;
        }
        match self.index.get(&id.slot).copied() {
            Some(r) if self.rows.get(r as usize).is_some_and(|o| o.id() == id) => {
                let Some(old) = self.rows.get(r as usize).copied() else {
                    return;
                };
                if !old.same_shape(&b) {
                    self.put(r, b);
                    rep.rebuilt += 1;
                    return;
                }
                let (was, now) = (old.counts(), b.counts());
                if was.iter().zip(&now).any(|(a, n)| n < a) {
                    rep.downgraded += 1;
                } else if was != now {
                    rep.upgraded += 1;
                }
                if let Some(slot) = self.rows.get_mut(r as usize) {
                    *slot = b;
                }
                self.changed |= was != now;
            }
            Some(r) => {
                // Same slot, other generation: the old building is gone.
                self.put(r, b);
                rep.demolished += 1;
                rep.built += 1;
            }
            None => {
                let r = match self.free.pop() {
                    Some(r) => r,
                    None => {
                        let Some(r) = to_u32(self.rows.len()) else {
                            rep.unknown += 1;
                            return;
                        };
                        self.rows.push(T::vacant());
                        self.reset.push(false);
                        r
                    }
                };
                self.index.insert(id.slot, r);
                self.put(r, b);
                rep.built += 1;
            }
        }
    }

    fn is_reset(&self, r: u32) -> bool {
        self.reset.get(r as usize).copied().unwrap_or(false)
    }

    fn heap_bytes(&self) -> u64 {
        let entry = std::mem::size_of::<(u32, u32)>() as u64 + 1;
        self.rows.heap_bytes()
            + (self.index.capacity() as u64).saturating_mul(entry)
            + self.free.heap_bytes()
            + self.reset.heap_bytes()
    }
}

/// Sort key of one trim candidate.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct TrimKey {
    row: u32,
    tag: u8,
    /// 0 = trim first (priority violation), 1 = normal.
    class: u8,
    /// Farthest first.
    far: std::cmp::Reverse<u32>,
    /// Highest counterpart index first.
    other: std::cmp::Reverse<u32>,
    idx: u32,
}

/// The three OD layers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Layer {
    Work = 0,
    Study = 1,
    Freight = 2,
}

/// Stateful OD plan with incremental delta-matching (see the module docs of
/// [`crate::od_matcher`]).
///
/// Row `r` of `plan().morning` belongs to `residences()[r]`, and
/// `target_index` indexes the target table, exactly like
/// [`OdMatcher::solve`] does for its input slices.
#[derive(Clone, Debug, Default)]
pub struct IncrementalOd {
    cfg: OdConfig,
    residences: Table<Residence>,
    workplaces: Table<Workplace>,
    schools: Table<School>,
    sources: Table<FreightSource>,
    sinks: Table<FreightSink>,
    plan: OdPlan,
    matcher: OdMatcher,
    cur: Vec<Assign>,
    usage: Usage,
    trim: Vec<TrimKey>,
    pending: [bool; 3],
}

impl IncrementalOd {
    /// An empty city with settings `cfg`.
    #[must_use]
    pub fn new(cfg: OdConfig) -> Self {
        Self {
            cfg,
            ..Self::default()
        }
    }

    /// Settings in use.
    #[must_use]
    pub fn config(&self) -> &OdConfig {
        &self.cfg
    }

    /// The current plan.
    #[must_use]
    pub fn plan(&self) -> &OdPlan {
        &self.plan
    }

    /// Records the road-graph stamp on the plan (see [`OdPlan::set_stamp`]).
    pub fn set_stamp(&mut self, stamp: Option<crate::graph::GraphStamp>) {
        self.plan.set_stamp(stamp);
    }

    /// Residences by row (vacant rows have owner [`BuildingHandle::NONE`]).
    #[must_use]
    pub fn residences(&self) -> &[Residence] {
        &self.residences.rows
    }

    /// Workplaces by row.
    #[must_use]
    pub fn workplaces(&self) -> &[Workplace] {
        &self.workplaces.rows
    }

    /// Schools by row.
    #[must_use]
    pub fn schools(&self) -> &[School] {
        &self.schools.rows
    }

    /// Freight sources by row.
    #[must_use]
    pub fn freight_sources(&self) -> &[FreightSource] {
        &self.sources.rows
    }

    /// Freight sinks by row.
    #[must_use]
    pub fn freight_sinks(&self) -> &[FreightSink] {
        &self.sinks.rows
    }

    /// Row of a residence (morning and school-morning row).
    #[must_use]
    pub fn residence_row(&self, id: BuildingHandle) -> Option<u32> {
        self.residences.row_of(id)
    }

    /// Row of a workplace (evening row).
    #[must_use]
    pub fn workplace_row(&self, id: BuildingHandle) -> Option<u32> {
        self.workplaces.row_of(id)
    }

    /// Row of a school (school-evening row).
    #[must_use]
    pub fn school_row(&self, id: BuildingHandle) -> Option<u32> {
        self.schools.row_of(id)
    }

    /// Row of a freight source (freight row).
    #[must_use]
    pub fn freight_source_row(&self, id: BuildingHandle) -> Option<u32> {
        self.sources.row_of(id)
    }

    /// Row of a freight sink.
    #[must_use]
    pub fn freight_sink_row(&self, id: BuildingHandle) -> Option<u32> {
        self.sinks.row_of(id)
    }

    /// `true` if a cancelled update left open supply unmatched; call
    /// [`IncrementalOd::rematch`].
    #[must_use]
    pub fn has_pending_matches(&self) -> bool {
        self.pending.iter().any(|&p| p)
    }

    /// Full solve of a new city. Rows follow the slices.
    ///
    /// Rows owned by [`BuildingHandle::NONE`] are vacant: their counts are
    /// ignored (treated as 0), so they never get splits.
    ///
    /// # Errors
    /// [`SolveError::Cancelled`]: the state (tables and plan) is unchanged.
    pub fn rebuild_with_cancel<C: Fn() -> bool + ?Sized>(
        &mut self,
        residences: &[Residence],
        workplaces: &[Workplace],
        schools: &[School],
        sources: &[FreightSource],
        sinks: &[FreightSink],
        cancel: &C,
    ) -> Result<(), SolveError> {
        let cfg = self.cfg;
        let residences = sanitize(residences);
        let workplaces = sanitize(workplaces);
        let schools = sanitize(schools);
        let sources = sanitize(sources);
        let sinks = sanitize(sinks);
        self.matcher.solve_with_cancel(
            &residences,
            &workplaces,
            &schools,
            &sources,
            &sinks,
            &cfg,
            &mut self.plan,
            cancel,
        )?;
        self.residences.load(&residences);
        self.workplaces.load(&workplaces);
        self.schools.load(&schools);
        self.sources.load(&sources);
        self.sinks.load(&sinks);
        self.pending = [false; 3];
        Ok(())
    }

    /// [`IncrementalOd::rebuild_with_cancel`] that never cancels.
    pub fn rebuild(
        &mut self,
        residences: &[Residence],
        workplaces: &[Workplace],
        schools: &[School],
        sources: &[FreightSource],
        sinks: &[FreightSink],
    ) {
        // A solve that never cancels cannot fail.
        let _ =
            self.rebuild_with_cancel(residences, workplaces, schools, sources, sinks, &|| false);
    }

    /// [`IncrementalOd::rebuild_with_cancel`] with the economics-aware
    /// worker ranking of [`OdMatcher::solve_with_economics`]
    /// (`workplace_econ` is indexed like `workplaces`). Later deltas keep
    /// every untouched split, so the economic commutes persist; new supply
    /// is matched by the usual incremental passes.
    ///
    /// # Errors
    /// [`SolveError::Cancelled`]: the state (tables and plan) is unchanged.
    #[allow(clippy::too_many_arguments)]
    pub fn rebuild_with_economics<M: CommuteModel + ?Sized, C: Fn() -> bool + ?Sized>(
        &mut self,
        residences: &[Residence],
        workplaces: &[Workplace],
        schools: &[School],
        sources: &[FreightSource],
        sinks: &[FreightSink],
        econ: &EconInputs<'_, M>,
        cancel: &C,
    ) -> Result<EconStats, SolveError> {
        let cfg = self.cfg;
        let residences = sanitize(residences);
        let workplaces = sanitize(workplaces);
        let schools = sanitize(schools);
        let sources = sanitize(sources);
        let sinks = sanitize(sinks);
        let stats = self.matcher.solve_with_economics(
            &residences,
            &workplaces,
            &schools,
            &sources,
            &sinks,
            &cfg,
            econ,
            &mut self.plan,
            cancel,
        )?;
        self.residences.load(&residences);
        self.workplaces.load(&workplaces);
        self.schools.load(&schools);
        self.sources.load(&sources);
        self.sinks.load(&sinks);
        self.pending = [false; 3];
        Ok(stats)
    }

    /// Applies `delta` and updates the plan without a full re-solve.
    ///
    /// Every table gets a new plan epoch (start the next shift, or carry the
    /// current one over with [`super::ShiftDispatcher::rebase`]), and the
    /// stamp is cleared.
    ///
    /// # Errors
    /// [`SolveError::Cancelled`] if `cancel` returned `true` while new splits
    /// were matched. The delta is then still applied: removals and trims are
    /// never cancelled, the plan is rebuilt with the splits matched so far
    /// (it stays conservation-exact), and [`IncrementalOd::rematch`] matches
    /// the rest later.
    pub fn apply_delta<C: Fn() -> bool + ?Sized>(
        &mut self,
        delta: &OdDelta,
        cancel: &C,
    ) -> Result<DeltaReport, SolveError> {
        let mut rep = DeltaReport::default();
        self.residences.begin();
        self.workplaces.begin();
        self.schools.begin();
        self.sources.begin();
        self.sinks.begin();
        for &id in &delta.demolished {
            let mut hits = 0;
            hits += u32::from(self.residences.demolish(id));
            hits += u32::from(self.workplaces.demolish(id));
            hits += u32::from(self.schools.demolish(id));
            hits += u32::from(self.sources.demolish(id));
            hits += u32::from(self.sinks.demolish(id));
            if hits == 0 {
                rep.unknown += 1;
            }
            rep.demolished += hits;
        }
        // A building regenerated in place (same slot, new generation) is
        // gone from every table, not only from the tables that list the new
        // generation: an industrial building can be a workplace, a freight
        // source and a freight sink at once.
        let listed = delta
            .residences
            .iter()
            .map(|b| b.id)
            .chain(delta.workplaces.iter().map(|b| b.id))
            .chain(delta.schools.iter().map(|b| b.id))
            .chain(delta.freight_sources.iter().map(|b| b.id))
            .chain(delta.freight_sinks.iter().map(|b| b.id));
        for id in listed {
            if id == BuildingHandle::NONE {
                continue;
            }
            rep.demolished += u32::from(self.residences.vacate_other_generation(id));
            rep.demolished += u32::from(self.workplaces.vacate_other_generation(id));
            rep.demolished += u32::from(self.schools.vacate_other_generation(id));
            rep.demolished += u32::from(self.sources.vacate_other_generation(id));
            rep.demolished += u32::from(self.sinks.vacate_other_generation(id));
        }
        for &b in &delta.residences {
            self.residences.upsert(b, &mut rep);
        }
        for &b in &delta.workplaces {
            self.workplaces.upsert(b, &mut rep);
        }
        for &b in &delta.schools {
            self.schools.upsert(b, &mut rep);
        }
        for &b in &delta.freight_sources {
            self.sources.upsert(b, &mut rep);
        }
        for &b in &delta.freight_sinks {
            self.sinks.upsert(b, &mut rep);
        }
        let dirty = [
            self.pending[0] || self.residences.changed || self.workplaces.changed,
            self.pending[1] || self.residences.changed || self.schools.changed,
            self.pending[2] || self.sources.changed || self.sinks.changed,
        ];
        let mut result = Ok(());
        for layer in [Layer::Work, Layer::Study, Layer::Freight] {
            if !dirty[layer as usize] {
                continue;
            }
            // After a cancel, later layers are only cleaned and trimmed.
            let matching = result.is_ok();
            let r = self.update_layer(layer, matching, cancel, &mut rep);
            self.pending[layer as usize] = !matching || r.is_err();
            if r.is_err() {
                result = r;
            }
        }
        self.plan.bump_epoch();
        result.map(|()| rep)
    }

    /// Matches all open supply against open capacity (after a cancelled
    /// update, or to fill capacity freed outside a delta).
    ///
    /// # Errors
    /// [`SolveError::Cancelled`], as for [`IncrementalOd::apply_delta`].
    pub fn rematch<C: Fn() -> bool + ?Sized>(
        &mut self,
        cancel: &C,
    ) -> Result<DeltaReport, SolveError> {
        self.pending = [true; 3];
        self.apply_delta(&OdDelta::default(), cancel)
    }

    /// Drops dead splits, trims downgrades, matches open supply (if
    /// `matching`) and rewrites the layer's tables.
    fn update_layer<C: Fn() -> bool + ?Sized>(
        &mut self,
        layer: Layer,
        matching: bool,
        cancel: &C,
        rep: &mut DeltaReport,
    ) -> Result<(), SolveError> {
        let (sup_reset, dem_reset): (&dyn Fn(u32) -> bool, &dyn Fn(u32) -> bool) = match layer {
            Layer::Work => (&|r| self.residences.is_reset(r), &|j| {
                self.workplaces.is_reset(j)
            }),
            Layer::Study => (&|r| self.residences.is_reset(r), &|j| {
                self.schools.is_reset(j)
            }),
            Layer::Freight => (&|r| self.sources.is_reset(r), &|j| self.sinks.is_reset(j)),
        };
        let table = match layer {
            Layer::Work => &self.plan.morning,
            Layer::Study => &self.plan.school_morning,
            Layer::Freight => &self.plan.freight,
        };
        rep.dropped_quota += load_assigns(table, sup_reset, dem_reset, &mut self.cur);

        let (nsup, ndem) = match layer {
            Layer::Work => (self.residences.rows.len(), self.workplaces.rows.len()),
            Layer::Study => (self.residences.rows.len(), self.schools.rows.len()),
            Layer::Freight => (self.sources.rows.len(), self.sinks.rows.len()),
        };
        fill_usage(&self.cur, nsup, ndem, &mut self.usage);

        let res = &self.residences.rows;
        let wps = &self.workplaces.rows;
        let schools = &self.schools.rows;
        let sources = &self.sources.rows;
        let sinks = &self.sinks.rows;
        let threshold = self.cfg.educated_threshold;
        let trimmed = match layer {
            Layer::Work => trim(
                &mut self.cur,
                &mut self.usage,
                &|i, w| res.get(i as usize).map_or(0, |r| r.workers[w]),
                &|j, w| wps.get(j as usize).map_or(0, |x| x.jobs[w]),
                &|i| res.get(i as usize).map_or([0, 0], |r| r.pos),
                &|j| wps.get(j as usize).map_or([0, 0], |x| x.pos),
                &|a| {
                    wps.get(a.dem as usize).is_some_and(|w| w.requires_educated)
                        && res
                            .get(a.sup as usize)
                            .is_some_and(|r| r.education < threshold)
                },
                &mut self.trim,
            ),
            Layer::Study => trim(
                &mut self.cur,
                &mut self.usage,
                &|i, _| res.get(i as usize).map_or(0, |r| r.students),
                &|j, _| schools.get(j as usize).map_or(0, |s| s.seats),
                &|i| res.get(i as usize).map_or([0, 0], |r| r.pos),
                &|j| schools.get(j as usize).map_or([0, 0], |s| s.pos),
                &|_| false,
                &mut self.trim,
            ),
            Layer::Freight => trim(
                &mut self.cur,
                &mut self.usage,
                &|i, _| sources.get(i as usize).map_or(0, |s| s.units),
                &|j, _| sinks.get(j as usize).map_or(0, |s| s.demand),
                &|i| sources.get(i as usize).map_or([0, 0], |s| s.pos),
                &|j| sinks.get(j as usize).map_or([0, 0], |s| s.pos),
                &|_| false,
                &mut self.trim,
            ),
        };
        rep.trimmed_quota += trimmed;
        self.cur.retain(|a| a.qty > 0);

        let tables = Tables {
            residences: res,
            workplaces: wps,
            schools,
            sources,
            sinks,
        };
        let cfg = self.cfg;
        let result = if matching {
            let m = &mut self.matcher;
            let r = match layer {
                Layer::Work => {
                    m.match_workers(res, wps, &cfg, &self.usage, Orient::Scarce, None, cancel)
                }
                Layer::Study => {
                    m.match_students(res, schools, &cfg, &self.usage, Orient::Scarce, cancel)
                }
                Layer::Freight => {
                    m.match_freight(sources, sinks, &cfg, &self.usage, Orient::Scarce, cancel)
                }
            };
            // Splits matched before a cancel are valid: keep them.
            rep.matched_quota += m.assigns.iter().map(|a| u64::from(a.qty)).sum::<u64>();
            self.cur.extend_from_slice(&m.assigns);
            m.assigns.clear();
            r
        } else {
            Ok(())
        };
        match layer {
            Layer::Work => tables.write_workers(&self.cur, &cfg, &mut self.plan),
            Layer::Study => tables.write_students(&self.cur, &mut self.plan),
            Layer::Freight => tables.write_freight(&self.cur, &mut self.plan),
        }
        result
    }

    /// Checks the plan invariants: exact evening mirrors, row owners and
    /// target handles match the tables, no building over capacity per
    /// wealth level, freight goods match, the education rule holds and the
    /// statistics add up. Meant for tests and benchmarks (allocates).
    ///
    /// # Errors
    /// A short description of the first violated invariant.
    pub fn verify(&self) -> Result<(), &'static str> {
        let p = &self.plan;
        let res = &self.residences.rows;
        let wps = &self.workplaces.rows;
        let schools = &self.schools.rows;
        let sources = &self.sources.rows;
        let sinks = &self.sinks.rows;
        let tables_epoch = [
            &p.morning,
            &p.evening,
            &p.school_morning,
            &p.school_evening,
            &p.freight,
        ];
        if tables_epoch.iter().any(|t| t.epoch() != p.epoch) {
            return Err("table epoch differs from plan epoch");
        }
        check_owners(&p.morning, res.iter().map(|r| r.id))?;
        check_owners(&p.evening, wps.iter().map(|w| w.id))?;
        check_owners(&p.school_morning, res.iter().map(|r| r.id))?;
        check_owners(&p.school_evening, schools.iter().map(|s| s.id))?;
        check_owners(&p.freight, sources.iter().map(|s| s.id))?;
        check_mirror(&p.morning, &p.evening)?;
        check_mirror(&p.school_morning, &p.school_evening)?;
        check_targets(&p.morning, |j| wps.get(j).map(|w| w.id))?;
        check_targets(&p.evening, |i| res.get(i).map(|r| r.id))?;
        check_targets(&p.school_morning, |j| schools.get(j).map(|s| s.id))?;
        check_targets(&p.freight, |j| sinks.get(j).map(|s| s.id))?;

        let mut used_w = vec![[0u64; 3]; wps.len()];
        let mut matched = [0u64; 3];
        for (r, house) in (0u32..).zip(res) {
            let mut sent = [0u64; 3];
            for s in p.morning.splits_for(r) {
                let wi = s.wealth.index();
                sent[wi] += u64::from(s.quota);
                matched[wi] += u64::from(s.quota);
                let w = wps.get(s.target_index as usize).ok_or("bad target")?;
                used_w[s.target_index as usize][wi] += u64::from(s.quota);
                if w.requires_educated
                    && !self.cfg.allow_uneducated_fallback
                    && house.education < self.cfg.educated_threshold
                {
                    return Err("uneducated worker in a requires_educated job");
                }
            }
            if (0..3).any(|wi| sent[wi] > u64::from(house.workers[wi])) {
                return Err("residence sends more workers than it has");
            }
        }
        for (w, used) in wps.iter().zip(&used_w) {
            if (0..3).any(|wi| used[wi] > u64::from(w.jobs[wi])) {
                return Err("workplace over its jobs");
            }
        }
        let s = &p.stats;
        let total: u64 = res.iter().flat_map(|r| r.workers).map(u64::from).sum();
        if s.workers_total != total
            || s.workers_matched != matched.iter().sum::<u64>()
            || s.workers_matched + s.unmatched_by_wealth.iter().sum::<u64>() != s.workers_total
            || p.morning.total_quota() != s.workers_matched
        {
            return Err("worker statistics do not add up");
        }

        let mut seats = vec![0u64; schools.len()];
        for (r, house) in (0u32..).zip(res) {
            let sent: u64 = p
                .school_morning
                .splits_for(r)
                .iter()
                .map(|x| u64::from(x.quota))
                .sum();
            if sent > u64::from(house.students) {
                return Err("residence sends more students than it has");
            }
            for x in p.school_morning.splits_for(r) {
                seats[x.target_index as usize] += u64::from(x.quota);
            }
        }
        if schools
            .iter()
            .zip(&seats)
            .any(|(sc, &n)| n > u64::from(sc.seats))
            || p.school_morning.total_quota() != s.students_matched
        {
            return Err("school over its seats");
        }

        let mut demand = vec![0u64; sinks.len()];
        for (r, src) in (0u32..).zip(sources) {
            let mut sent = 0u64;
            for x in p.freight.splits_for(r) {
                let sink = sinks.get(x.target_index as usize).ok_or("bad sink")?;
                if sink.good != src.good {
                    return Err("freight crosses goods");
                }
                sent += u64::from(x.quota);
                demand[x.target_index as usize] += u64::from(x.quota);
            }
            if sent > u64::from(src.units) {
                return Err("source ships more than it makes");
            }
        }
        if sinks
            .iter()
            .zip(&demand)
            .any(|(k, &n)| n > u64::from(k.demand))
            || p.freight.total_quota() != s.freight_matched
        {
            return Err("sink over its demand");
        }
        Ok(())
    }

    /// Heap bytes owned (tables, plan and scratch).
    #[must_use]
    pub fn heap_bytes(&self) -> u64 {
        self.residences.heap_bytes()
            + self.workplaces.heap_bytes()
            + self.schools.heap_bytes()
            + self.sources.heap_bytes()
            + self.sinks.heap_bytes()
            + self.plan.heap_bytes()
            + self.matcher.heap_bytes()
            + self.cur.heap_bytes()
            + self.usage.heap_bytes()
            + self.trim.heap_bytes()
    }
}

/// `rows` with every vacant row ([`BuildingHandle::NONE`]) replaced by an
/// empty one. Borrows when no vacant row has counts.
fn sanitize<T: Row>(rows: &[T]) -> Cow<'_, [T]> {
    let dirty = |b: &T| b.id() == BuildingHandle::NONE && b.counts() != [0; 4];
    if rows.iter().any(dirty) {
        Cow::Owned(
            rows.iter()
                .map(|b| if dirty(b) { T::vacant() } else { *b })
                .collect(),
        )
    } else {
        Cow::Borrowed(rows)
    }
}

/// Loads the splits of `table` as assignments, dropping (and counting) those
/// whose origin or target row was reset.
fn load_assigns(
    table: &SplitTable,
    sup_reset: &dyn Fn(u32) -> bool,
    dem_reset: &dyn Fn(u32) -> bool,
    out: &mut Vec<Assign>,
) -> u64 {
    out.clear();
    let mut dropped = 0u64;
    for r in 0..table.rows() {
        let origin_gone = sup_reset(r);
        for s in table.splits_for(r) {
            if origin_gone || dem_reset(s.target_index) {
                dropped += u64::from(s.quota);
                continue;
            }
            out.push(Assign {
                sup: r,
                dem: s.target_index,
                qty: s.quota,
                tag: s.wealth as u8,
            });
        }
    }
    dropped
}

fn fill_usage(cur: &[Assign], nsup: usize, ndem: usize, usage: &mut Usage) {
    usage.sup.clear();
    usage.sup.resize(nsup, [0; 3]);
    usage.dem.clear();
    usage.dem.resize(ndem, [0; 3]);
    for a in cur {
        let wi = usize::from(a.tag).min(2);
        if let Some(u) = usage.sup.get_mut(a.sup as usize) {
            u[wi] = u[wi].saturating_add(a.qty);
        }
        if let Some(u) = usage.dem.get_mut(a.dem as usize) {
            u[wi] = u[wi].saturating_add(a.qty);
        }
    }
}

/// Trims assignments of over-capacity rows: supply side first, then demand
/// side. Within a row and level, priority violations go first, then the
/// farthest pairs. Returns the trimmed quantity.
#[allow(clippy::too_many_arguments)]
fn trim(
    cur: &mut [Assign],
    usage: &mut Usage,
    sup_cap: &dyn Fn(u32, usize) -> u32,
    dem_cap: &dyn Fn(u32, usize) -> u32,
    sup_pos: &dyn Fn(u32) -> [i32; 2],
    dem_pos: &dyn Fn(u32) -> [i32; 2],
    violates: &dyn Fn(&Assign) -> bool,
    keys: &mut Vec<TrimKey>,
) -> u64 {
    let mut trimmed = 0u64;
    for supply_side in [true, false] {
        keys.clear();
        for (idx, a) in (0u32..).zip(cur.iter()) {
            let wi = usize::from(a.tag).min(2);
            let (row, other, used, cap) = if supply_side {
                (
                    a.sup,
                    a.dem,
                    usage.sup(a.sup as usize, wi),
                    sup_cap(a.sup, wi),
                )
            } else {
                (
                    a.dem,
                    a.sup,
                    usage.dem(a.dem as usize, wi),
                    dem_cap(a.dem, wi),
                )
            };
            if used > cap {
                keys.push(TrimKey {
                    row,
                    tag: a.tag,
                    class: u8::from(supply_side || !violates(a)),
                    far: std::cmp::Reverse(manhattan(sup_pos(a.sup), dem_pos(a.dem))),
                    other: std::cmp::Reverse(other),
                    idx,
                });
            }
        }
        keys.sort_unstable();
        for k in keys.iter() {
            let Some(a) = cur.get_mut(k.idx as usize) else {
                continue;
            };
            let wi = usize::from(a.tag).min(2);
            let (used, cap) = if supply_side {
                (usage.sup(a.sup as usize, wi), sup_cap(a.sup, wi))
            } else {
                (usage.dem(a.dem as usize, wi), dem_cap(a.dem, wi))
            };
            let t = used.saturating_sub(cap).min(a.qty);
            if t == 0 {
                continue;
            }
            a.qty -= t;
            if let Some(u) = usage.sup.get_mut(a.sup as usize) {
                u[wi] -= t;
            }
            if let Some(u) = usage.dem.get_mut(a.dem as usize) {
                u[wi] -= t;
            }
            trimmed += u64::from(t);
        }
    }
    trimmed
}

fn check_owners(
    table: &SplitTable,
    ids: impl ExactSizeIterator<Item = BuildingHandle>,
) -> Result<(), &'static str> {
    if table.rows() as usize != ids.len() {
        return Err("row count differs from the building table");
    }
    for (r, id) in (0u32..).zip(ids) {
        if table.row_owner(r) != Some(id) {
            return Err("row owner differs from the building table");
        }
        if id == BuildingHandle::NONE && !table.splits_for(r).is_empty() {
            return Err("vacant row has splits");
        }
    }
    Ok(())
}

fn check_targets(
    table: &SplitTable,
    id_of: impl Fn(usize) -> Option<BuildingHandle>,
) -> Result<(), &'static str> {
    for s in table.all() {
        let id = id_of(s.target_index as usize).ok_or("target index out of range")?;
        if id != s.target || id == BuildingHandle::NONE || s.quota == 0 {
            return Err("split target is stale, vacant or empty");
        }
    }
    Ok(())
}

fn check_mirror(fwd: &SplitTable, back: &SplitTable) -> Result<(), &'static str> {
    let mut a: Vec<(u32, u32, Wealth, u32)> = Vec::with_capacity(fwd.all().len());
    for r in 0..fwd.rows() {
        a.extend(
            fwd.splits_for(r)
                .iter()
                .map(|s| (r, s.target_index, s.wealth, s.quota)),
        );
    }
    let mut b: Vec<(u32, u32, Wealth, u32)> = Vec::with_capacity(back.all().len());
    for j in 0..back.rows() {
        b.extend(
            back.splits_for(j)
                .iter()
                .map(|s| (s.target_index, j, s.wealth, s.quota)),
        );
    }
    a.sort_unstable();
    b.sort_unstable();
    if a == b {
        Ok(())
    } else {
        Err("evening table is not an exact mirror")
    }
}
