//! Continuous BPR car congestion writer (Phase 2a).
//!
//! Vanilla `cVehiclePathPool::UpdateVertex` (`0x89f020`) prices a link as
//!
//! ```text
//! cost = extra[dir][link] + graph.length[link] + g(next)      (metres)
//! ```
//!
//! with `extra` = `cTransportVehicle +0x84 / +0x94`. Vanilla fills `extra`
//! sparsely (~10 of 858 link directions in Riverbend) in ~126-unit cliffs.
//! This writer replaces it with a smooth, EMA-damped BPR penalty for every
//! link direction:
//!
//! ```text
//! load    = CongestionEma(count[link][dir])                (traffic_solver)
//! factor  = congestion_factor(load / capacity)             (traffic_solver BPR)
//! penalty = clamp(scale * length * (factor - 1), 0, max)   (metres, ≥ 0)
//! ```
//!
//! `capacity` is the solver's critical (BPR) capacity of the mirrored edge
//! (`lanes * length / 7.5 m / 3`). Per tick it also publishes
//! [`EdgeCosts`] (deciseconds) for Phase 3 consumers.
//!
//! Writes are plain aligned `f32` stores on the main thread. A link is only
//! written when its live value leaves the hysteresis band around the target,
//! so steady traffic does not dirty vanilla's LPA\* every tick. Penalties are
//! never negative (vanilla LPA\* assumes non-negative link costs).
//!
//! The steady-state tick performs **no heap allocation** (all buffers are
//! sized on topology change; `tests/no_alloc.rs` asserts this with a counting
//! global allocator).
//!
//! When the kill switch trips, [`BprWriter::restore_vanilla`] zeroes exactly
//! the entries whose live value is still the one we wrote; entries vanilla
//! has since overwritten are left alone.
//!
//! ## Slot-63 replacement path (v4.1, Phase 1 §24.1)
//!
//! Vanilla's penalty writer is `cTransportVehicle` vtable slot 63
//! (`0x7210B0`, [`vanilla_extra_cost`]), called by slot 37 once per tick
//! before the vehicle sub-steps. It rewrites every `extra[d][i]` and a
//! 12-byte notify record (`+0x188/+0x198`, `{f32 ratio @0; i32 stamp @4;
//! u8 changed @8}`, §25 `[V]`) whose `changed` byte makes slot 42 run
//! `UpdateVertex`. [`BprWriter::apply_with_notify`] is meant to run right
//! after the original slot 63 returns (it has then already bumped the cursor
//! `+0x130`): owned link directions get our targets and, whenever the value
//! LPA\* was last told about moves out of the hysteresis band, `stamp =
//! cursor` + `changed = 1`, so `0x7210B0` auto-clears the flag one cursor
//! wrap later exactly as it does its own. Unowned links (bridges, excluded
//! links) keep vanilla's exact 2/6/16 values and records.

use traffic_solver::flow_field::{
    CongestionEma, CostParams, EdgeCosts, SolveError, congestion_factor,
};
use traffic_solver::graph::DynamicState;

use crate::memory::{EngineMemory, EngineMemoryExt};
use crate::mirror::{LinkLoads, NotifyView, RoadMirror, TransportView};

/// Live values within this many metres of our last write are ours (absorbs
/// `+0.0 / -0.0` and sub-epsilon float noise in the `foreign` count).
pub const FOREIGN_TOLERANCE_M: f32 = 1e-4;

/// Vanilla slot-63 band multipliers before the property overrides
/// (`0xD84CDC / 0xCF850C / 0xCF8AA0`).
pub const VANILLA_PENALTY_MULTS_DEFAULT: [f32; 3] = [1.0, 2.0, 3.0];
/// Live cartraffic band multipliers (props `0xF068668/704/708`, verified on
/// Twain: 649/650 link directions, §24.1).
pub const VANILLA_PENALTY_MULTS_CARTRAFFIC: [f32; 3] = [2.0, 6.0, 16.0];

/// One link direction as vanilla's slot-63 writer `0x7210B0` prices it.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct VanillaPenalty {
    /// `extra[d][i]` (metres).
    pub extra: f32,
    /// Stored occupancy ratio `clamp(cnt / cap, 0, 1)`.
    pub ratio: f32,
    /// Occupancy band: 0 (`<= 0.25`), 1, 2, 3 (`> 0.75`); `changed` is set
    /// when this band differs from the previous stamp.
    pub band: u8,
}

/// Exact vanilla congestion penalty (`0x7210B0`, Phase 1 §24.1):
///
/// ```text
/// cap  = laneInt * len * 0.1          (cap == 0 -> 1)
/// r    = cnt / cap
/// mult = r > 0.75 ? M3 : r > 0.5 ? M2 : r > 0.25 ? M1 : 1      (strict >)
/// extra = clamp(r, 0, 1) > 0.25 ? mult * len : 0
/// ```
///
/// `mults` = `[M1, M2, M3]` ([`VANILLA_PENALTY_MULTS_CARTRAFFIC`] live).
/// `lane_int` comes from [`crate::mirror::engine_lane_int`].
#[must_use]
pub fn vanilla_extra_cost(count: u32, lane_int: u8, len_m: f32, mults: [f32; 3]) -> VanillaPenalty {
    let len = if len_m.is_finite() { len_m } else { 0.0 };
    let mut cap = f32::from(lane_int) * len * 0.1;
    if cap == 0.0 || !cap.is_finite() {
        cap = 1.0;
    }
    #[allow(clippy::cast_precision_loss)]
    let r = count as f32 / cap;
    let (band, mult) = if r > 0.75 {
        (3, mults[2])
    } else if r > 0.5 {
        (2, mults[1])
    } else if r > 0.25 {
        (1, mults[0])
    } else {
        (0, 1.0)
    };
    let ratio = r.clamp(0.0, 1.0);
    VanillaPenalty {
        extra: if ratio > 0.25 { mult * len } else { 0.0 },
        ratio,
        band,
    }
}

/// Writer tunables.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BprConfig {
    /// BPR curve (`alpha`, `power`, `max_congestion_factor`); `red_wait_ds`
    /// is unused here (signals are not mapped yet).
    pub cost: CostParams,
    /// EMA weight of a new load sample (`0..=1`).
    pub ema_alpha: f32,
    /// Multiplier on the metre penalty.
    pub penalty_scale: f32,
    /// Penalties below this are written as exactly 0 (metres).
    pub min_penalty_m: f32,
    /// Absolute hysteresis band (metres).
    pub hysteresis_abs_m: f32,
    /// Relative hysteresis band (fraction of the target).
    pub hysteresis_rel: f32,
    /// Upper clamp (metres).
    pub max_penalty_m: f32,
    /// Sim seconds between writer ticks (the hook runs every engine tick).
    pub update_interval_s: f32,
    /// Skip pricing on graph bridges / cut edges (cul-de-sacs and single-exit
    /// regional highways), where penalties cannot reroute cars and only
    /// distort destination fields.
    pub skip_bridges: bool,
    /// v4.1: write through the slot-63 replacement path
    /// ([`BprWriter::apply_with_notify`]) and set the notify `changed`
    /// stamps, when the runtime verified and installed the slot-63 hook.
    /// `false` keeps the v4 post-`DtUpdate` writer.
    pub stamp_changed: bool,
}

impl Default for BprConfig {
    fn default() -> Self {
        Self {
            // Urban lane-aware quadratic BPR (`bpr_alpha = 0.45, bpr_power = 2`):
            // with real 2/3-lane capacities in `RoadMirror`, classic highway
            // `0.15 * (v/c)^4` shrinks 16x-81x and goes silent on moderate
            // multi-lane urban queues; `power = 2, alpha = 0.45` smoothly
            // prices queues >= 5-8 cars while preserving road hierarchy (1-lane
            // streets penalize ~4x-9x steeper than 2/3-lane avenues).
            cost: CostParams {
                bpr_alpha: 0.45,
                bpr_power: 2,
                ..CostParams::default()
            },
            ema_alpha: 0.20,
            penalty_scale: 1.0,
            min_penalty_m: 0.5,
            hysteresis_abs_m: 1.0,
            hysteresis_rel: 0.05,
            max_penalty_m: 5000.0,
            update_interval_s: 0.5,
            skip_bridges: true,
            stamp_changed: false,
        }
    }
}

impl BprConfig {
    /// v4.1: v4 pricing, written through the slot-63 replacement path with
    /// `changed` stamps (falls back to the v4 writer when the hook is not
    /// verified / installed).
    #[must_use]
    pub fn v4_1() -> Self {
        Self {
            stamp_changed: true,
            ..Self::default()
        }
    }
}

/// Writer failure (the tick writes nothing).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WriterError {
    /// The mirror is not synced with the engine graph.
    MirrorNotSynced,
    /// Mirror, loads and engine vectors disagree on the link count.
    LinkCount {
        /// Mirror links.
        mirror: u32,
        /// Load links.
        loads: u32,
        /// Engine extra-cost links.
        engine: u32,
    },
    /// The solver rejected the dynamic columns.
    Solver(SolveError),
    /// Engine extra-cost memory was unreadable.
    Unreadable(u32),
}

impl From<SolveError> for WriterError {
    fn from(e: SolveError) -> Self {
        Self::Solver(e)
    }
}

/// What one [`BprWriter::tick`] did.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TickReport {
    /// Link directions priced.
    pub priced: u32,
    /// Entries written this tick.
    pub written: u32,
    /// Entries left alone because the live value is within hysteresis.
    pub held: u32,
    /// Entries whose live value differed from our last write (another
    /// writer — vanilla — changed it since).
    pub foreign: u32,
    /// Write failures (unwritable memory).
    pub failed: u32,
    /// Targets > 0.
    pub nonzero: u32,
    /// Largest target (metres).
    pub max_penalty: f32,
    /// Sum of targets (metres).
    pub sum_penalty: f32,
    /// Link directions left entirely to vanilla (not owned, e.g. bridges).
    pub unowned: u32,
    /// Notify `changed` stamps set (slot-63 path only).
    pub stamped: u32,
}

/// What [`BprWriter::restore_vanilla`] did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RestoreReport {
    /// Entries reset to 0.
    pub zeroed: u32,
    /// Entries left alone (vanilla overwrote them since our write).
    pub left: u32,
}

/// The writer (one per city; owned by the main-thread session).
#[derive(Debug)]
pub struct BprWriter {
    cfg: BprConfig,
    ema: CongestionEma,
    dynamic: DynamicState,
    costs: EdgeCosts,
    /// `[link][dir]` target penalty (metres).
    target: Vec<[f32; 2]>,
    /// `[dir][link]` live engine values (read buffer).
    live: [Vec<f32>; 2],
    /// `[link][dir]` value we last wrote (`NaN` = never written / released).
    written: Vec<[f32; 2]>,
    /// Per link: `false` = left entirely to vanilla (never written).
    owned: Vec<bool>,
    /// `[link][dir]` value LPA\* was last notified of through a `changed`
    /// stamp (`NaN` = unknown).
    notified: Vec<[f32; 2]>,
    ticks: u64,
}

impl BprWriter {
    /// New writer.
    #[must_use]
    pub fn new(cfg: BprConfig) -> Self {
        Self {
            cfg,
            ema: CongestionEma::new(cfg.ema_alpha),
            dynamic: DynamicState::default(),
            costs: EdgeCosts::default(),
            target: Vec::new(),
            live: [Vec::new(), Vec::new()],
            written: Vec::new(),
            owned: Vec::new(),
            notified: Vec::new(),
            ticks: 0,
        }
    }

    /// Configuration.
    #[must_use]
    pub fn config(&self) -> &BprConfig {
        &self.cfg
    }

    /// Forgets all history (city change or re-arm after a kill).
    pub fn reset(&mut self) {
        let cfg = self.cfg;
        *self = Self::new(cfg);
    }

    /// Ticks so far.
    #[must_use]
    pub fn ticks(&self) -> u64 {
        self.ticks
    }

    /// Edge costs of the last tick (deciseconds, solver slots).
    #[must_use]
    pub fn edge_costs(&self) -> &EdgeCosts {
        &self.costs
    }

    /// Target penalty of `(link, dir)` after the last tick.
    #[must_use]
    pub fn target(&self, link: u32, dir: usize) -> Option<f32> {
        self.target
            .get(link as usize)
            .and_then(|t| t.get(dir))
            .copied()
    }

    /// Pure pricing step: fold `loads` into the EMA and compute targets,
    /// without touching engine memory. Allocates only when the topology
    /// (slot count) changed.
    ///
    /// # Errors
    /// [`WriterError::MirrorNotSynced`], [`WriterError::LinkCount`] or
    /// [`WriterError::Solver`].
    pub fn price(&mut self, mirror: &RoadMirror, loads: &LinkLoads) -> Result<(), WriterError> {
        if !mirror.is_synced() {
            return Err(WriterError::MirrorNotSynced);
        }
        let n = mirror.link_count();
        if loads.link_count() != n {
            return Err(WriterError::LinkCount {
                mirror: n,
                loads: loads.link_count(),
                engine: n,
            });
        }
        let graph = mirror.graph();
        if !self.dynamic.matches_graph(graph) {
            self.dynamic.reset_for(graph);
        }
        self.dynamic.edge_load.fill(0);
        for (link, c) in (0u32..).zip(&loads.counts) {
            for (dir, &count) in c.iter().enumerate() {
                if let Some(l) = mirror
                    .edge(link, dir)
                    .and_then(|h| self.dynamic.edge_load.get_mut(h.slot as usize))
                {
                    *l = count;
                }
            }
        }
        self.ema.update(graph, &self.dynamic)?;
        self.costs
            .compute(graph, &self.dynamic, Some(&self.ema), &self.cfg.cost)?;

        self.target.resize(n as usize, [0.0; 2]);
        self.owned.resize(n as usize, true);
        let cfg = &self.cfg;
        for ((link, t), owned) in (0u32..)
            .zip(self.target.iter_mut())
            .zip(self.owned.iter_mut())
        {
            // Skipped bridges AND unmirrored (excluded/non-routable) links are
            // left to vanilla entirely (never written): writing 0 would erase
            // vanilla's own penalty, e.g. the 11.6–30.9 km it keeps on
            // Riverbend's single highway entrance (Phase 1 §19), or clobber
            // excluded link slots.
            let has_edge = mirror.edge(link, 0).is_some() || mirror.edge(link, 1).is_some();
            let skip = !has_edge || (cfg.skip_bridges && mirror.is_bridge(link));
            *owned = !skip;
            for (dir, out) in t.iter_mut().enumerate() {
                *out = 0.0;
                if skip {
                    continue;
                }
                let (Some(h), Some(len)) = (mirror.edge(link, dir), mirror.length(link, dir))
                else {
                    continue;
                };
                let load = self.ema.smoothed_load(h.slot, h.generation).unwrap_or(0.0);
                if load <= 0.0 {
                    continue;
                }
                let cap = f32::from(graph.capacity(h.slot).max(1));
                let factor = congestion_factor(load / cap, &cfg.cost);
                let p = (cfg.penalty_scale * len * (factor - 1.0)).clamp(0.0, cfg.max_penalty_m);
                *out = if p.is_finite() && p >= cfg.min_penalty_m {
                    p
                } else {
                    0.0
                };
            }
        }
        Ok(())
    }

    fn within_band(&self, live: f32, target: f32) -> bool {
        let band = self
            .cfg
            .hysteresis_abs_m
            .max(self.cfg.hysteresis_rel * target);
        live.is_finite() && (live - target).abs() <= band && (target > 0.0 || live == 0.0)
    }

    /// One main-thread tick: [`Self::price`], then write the targets into
    /// the engine extra-cost vectors of `view`.
    ///
    /// # Errors
    /// As [`Self::price`], plus [`WriterError::LinkCount`] if the engine
    /// vectors disagree and [`WriterError::Unreadable`]. Nothing is written
    /// on error.
    pub fn tick(
        &mut self,
        mirror: &RoadMirror,
        loads: &LinkLoads,
        view: &TransportView,
        mem: &mut impl EngineMemory,
    ) -> Result<TickReport, WriterError> {
        if view.link_count != mirror.link_count() {
            return Err(WriterError::LinkCount {
                mirror: mirror.link_count(),
                loads: loads.link_count(),
                engine: view.link_count,
            });
        }
        self.price(mirror, loads)?;
        let r = self.apply(view, mem)?;
        self.ticks += 1;
        Ok(r)
    }

    /// Pricing pass without writing (slot-63 mode: the hook writes the
    /// targets on the engine's next tick). Same checks as [`Self::tick`];
    /// returns the target summary (`written == 0`).
    ///
    /// # Errors
    /// As [`Self::tick`].
    pub fn price_only(
        &mut self,
        mirror: &RoadMirror,
        loads: &LinkLoads,
        view: &TransportView,
    ) -> Result<TickReport, WriterError> {
        if view.link_count != mirror.link_count() {
            return Err(WriterError::LinkCount {
                mirror: mirror.link_count(),
                loads: loads.link_count(),
                engine: view.link_count,
            });
        }
        self.price(mirror, loads)?;
        self.ticks += 1;
        let mut r = TickReport::default();
        for (t, &owned) in self.target.iter().zip(&self.owned) {
            if !owned {
                r.unowned += 2;
                continue;
            }
            for &v in t {
                r.priced += 1;
                if v > 0.0 {
                    r.nonzero += 1;
                    r.sum_penalty += v;
                    r.max_penalty = r.max_penalty.max(v);
                }
            }
        }
        Ok(r)
    }

    /// Writes the current targets (from the last [`Self::price`]) into the
    /// engine wherever the live value left the hysteresis band. Vanilla's own
    /// writer (`cTransportVehicle` slot 63 `0x7210B0`, called from slot 37
    /// inside `DtUpdate`) rewrites these vectors every engine tick, so the
    /// runtime calls this after every `DtUpdate` and prices only every
    /// `update_interval_s`. Allocation-free once warm.
    ///
    /// # Errors
    /// [`WriterError::LinkCount`] if no targets exist for this link count,
    /// [`WriterError::Unreadable`]. Nothing is written on error.
    pub fn apply(
        &mut self,
        view: &TransportView,
        mem: &mut impl EngineMemory,
    ) -> Result<TickReport, WriterError> {
        self.apply_inner(view, None, mem)
    }

    /// Slot-63 replacement write: as [`Self::apply`], and additionally marks
    /// the notify record (`stamp = notify.cursor`, `changed = 1`) of every
    /// owned link direction whose
    /// engine value moved out of the hysteresis band around the value LPA\*
    /// was last notified of, so slot 42 (`0x7240A0`) runs `0x89F410 →
    /// UpdateVertex` on it. Call it right after the original `0x7210B0`
    /// returned: unowned links keep vanilla's exact values and stamps, and
    /// stamps are only ever set (never cleared). Allocation-free once warm.
    ///
    /// # Errors
    /// As [`Self::apply`], plus [`WriterError::LinkCount`] if `notify`
    /// disagrees with `view`. Nothing is written on error.
    pub fn apply_with_notify(
        &mut self,
        view: &TransportView,
        notify: &NotifyView,
        mem: &mut impl EngineMemory,
    ) -> Result<TickReport, WriterError> {
        if notify.link_count != view.link_count {
            return Err(WriterError::LinkCount {
                mirror: u32::try_from(self.target.len()).unwrap_or(u32::MAX),
                loads: notify.link_count,
                engine: view.link_count,
            });
        }
        self.apply_inner(view, Some(notify), mem)
    }

    fn apply_inner(
        &mut self,
        view: &TransportView,
        notify: Option<&NotifyView>,
        mem: &mut impl EngineMemory,
    ) -> Result<TickReport, WriterError> {
        let n = view.link_count as usize;
        if self.target.len() != n {
            return Err(WriterError::LinkCount {
                mirror: u32::try_from(self.target.len()).unwrap_or(u32::MAX),
                loads: u32::try_from(self.target.len()).unwrap_or(u32::MAX),
                engine: view.link_count,
            });
        }
        for (d, buf) in self.live.iter_mut().enumerate() {
            buf.resize(n, 0.0);
            if !mem.read_slice(view.extra[d].first, buf) {
                return Err(WriterError::Unreadable(view.extra[d].first));
            }
        }
        self.written.resize(n, [f32::NAN; 2]);
        self.notified.resize(n, [f32::NAN; 2]);

        let mut r = TickReport::default();
        for link in 0..n {
            if !self.owned.get(link).copied().unwrap_or(true) {
                // Not ours: never write, and forget any earlier write so it is
                // neither counted as foreign nor touched by restore.
                if let Some(w) = self.written.get_mut(link) {
                    *w = [f32::NAN; 2];
                }
                if let Some(w) = self.notified.get_mut(link) {
                    *w = [f32::NAN; 2];
                }
                r.unowned += 2;
                continue;
            }
            for dir in 0..2 {
                let target = self.target.get(link).map_or(0.0, |t| t[dir]);
                let live = self.live[dir].get(link).copied().unwrap_or(0.0);
                let prev = self.written.get(link).map_or(f32::NAN, |w| w[dir]);
                r.priced += 1;
                if target > 0.0 {
                    r.nonzero += 1;
                    r.sum_penalty += target;
                    r.max_penalty = r.max_penalty.max(target);
                }
                // Tolerance compare: `+0/-0` and sub-epsilon noise are ours;
                // a NaN live value is foreign.
                let foreign =
                    !prev.is_nan() && (live.is_nan() || (prev - live).abs() > FOREIGN_TOLERANCE_M);
                if foreign {
                    r.foreign += 1;
                }
                let now = if self.within_band(live, target) {
                    r.held += 1;
                    if foreign && let Some(w) = self.written.get_mut(link) {
                        // Adopt the held value so the same foreign write is
                        // counted once, not on every following tick.
                        w[dir] = live;
                    }
                    live
                } else {
                    let Some(addr) = view.extra_addr(link as u32, dir) else {
                        r.failed += 1;
                        continue;
                    };
                    if mem.write_pod(addr, target) {
                        if let Some(w) = self.written.get_mut(link) {
                            w[dir] = target;
                        }
                        r.written += 1;
                        target
                    } else {
                        r.failed += 1;
                        live
                    }
                };
                if let Some(nv) = notify {
                    self.stamp(nv, link, dir, live, now, mem, &mut r);
                }
            }
        }
        Ok(r)
    }

    /// Marks the notify record of `(link, dir)` (`stamp = cursor`,
    /// `changed = 1`, [`NotifyView::mark_changed`]) when the engine value
    /// `now` left the band around what LPA\* last saw (`notified`, or the
    /// value vanilla just wrote, `live`, when unknown).
    #[allow(clippy::too_many_arguments)]
    fn stamp(
        &mut self,
        nv: &NotifyView,
        link: usize,
        dir: usize,
        live: f32,
        now: f32,
        mem: &mut impl EngineMemory,
        r: &mut TickReport,
    ) {
        let known = self.notified.get(link).map_or(f32::NAN, |w| w[dir]);
        let reference = if known.is_nan() { live } else { known };
        let material = !(reference.is_finite() && self.within_band(reference, now));
        let mut seen = known;
        if material {
            if nv.mark_changed(mem, link as u32, dir) {
                r.stamped += 1;
                seen = now;
            } else {
                r.failed += 1;
            }
        } else if known.is_nan() {
            seen = now;
        }
        if let Some(w) = self.notified.get_mut(link) {
            w[dir] = seen;
        }
    }

    /// Kill-switch restore: zero every entry that still holds the value we
    /// last wrote, then forget all writes. Allocation-free.
    pub fn restore_vanilla(
        &mut self,
        view: &TransportView,
        mem: &mut impl EngineMemory,
    ) -> RestoreReport {
        let mut r = RestoreReport::default();
        for (link, w) in (0u32..).zip(self.written.iter_mut()) {
            for (dir, prev) in w.iter_mut().enumerate() {
                if prev.is_nan() {
                    continue;
                }
                let ours = *prev;
                *prev = f32::NAN;
                let Some(addr) = view.extra_addr(link, dir) else {
                    continue;
                };
                match mem.read_pod::<f32>(addr) {
                    Some(live) if live.to_bits() == ours.to_bits() => {
                        if ours != 0.0 && mem.write_pod(addr, 0.0f32) {
                            r.zeroed += 1;
                        }
                    }
                    _ => r.left += 1,
                }
            }
        }
        r
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mirror::{GraphSnapshot, Limits, MirrorConfig, read_graph, read_link_loads};
    use crate::profiles::EA_APP_10_3_6_0;
    use crate::testkit::FakeCity;

    struct Rig {
        city: FakeCity,
        mirror: RoadMirror,
        snap: GraphSnapshot,
        loads: LinkLoads,
        writer: BprWriter,
    }

    impl Rig {
        fn new(cfg: BprConfig) -> Self {
            Self {
                city: FakeCity::grid(4, 4, 300.0),
                mirror: RoadMirror::new(MirrorConfig::default(), 1),
                snap: GraphSnapshot::default(),
                loads: LinkLoads::default(),
                writer: BprWriter::new(cfg),
            }
        }

        fn view(&self) -> TransportView {
            let p = &EA_APP_10_3_6_0;
            TransportView::read(
                &self.city.mem,
                &p.transport,
                self.city.transport,
                self.city.vtable,
                &Limits::default(),
            )
            .unwrap()
        }

        fn tick(&mut self) -> TickReport {
            let p = &EA_APP_10_3_6_0;
            let l = Limits::default();
            let view = self.view();
            read_graph(
                &self.city.mem,
                &p.graph,
                view.graph,
                view.link_count,
                &l,
                &mut self.snap,
            )
            .unwrap();
            self.mirror.sync(&self.snap).unwrap();
            read_link_loads(&self.city.mem, &view, &l, false, &mut self.loads).unwrap();
            self.writer
                .tick(&self.mirror, &self.loads, &view, &mut self.city.mem)
                .unwrap()
        }

        fn tick_price_only(&mut self) -> TickReport {
            let p = &EA_APP_10_3_6_0;
            let l = Limits::default();
            let view = self.view();
            read_graph(
                &self.city.mem,
                &p.graph,
                view.graph,
                view.link_count,
                &l,
                &mut self.snap,
            )
            .unwrap();
            self.mirror.sync(&self.snap).unwrap();
            read_link_loads(&self.city.mem, &view, &l, false, &mut self.loads).unwrap();
            self.writer
                .price_only(&self.mirror, &self.loads, &view)
                .unwrap()
        }
    }

    fn instant() -> BprConfig {
        BprConfig {
            ema_alpha: 1.0,
            ..BprConfig::default()
        }
    }

    #[test]
    fn empty_city_writes_nothing() {
        let mut rig = Rig::new(instant());
        let r = rig.tick();
        assert_eq!(r.written, 0);
        assert_eq!(r.nonzero, 0);
        assert_eq!(r.priced, 2 * rig.city.link_count());
    }

    #[test]
    fn penalty_is_smooth_monotone_bpr_in_metres() {
        // 300 m, 1 lane: jam 40 veh, critical capacity 13.
        let mut rig = Rig::new(instant());
        let mut last = 0.0;
        let bpr_cost = rig.writer.config().cost;
        let min_p = rig.writer.config().min_penalty_m;
        for count in [4usize, 8, 13, 20, 30, 40] {
            rig.city.set_count(5, 0, count);
            rig.tick();
            let p = rig.city.extra(0, 5);
            let cap = f32::from(
                rig.mirror
                    .graph()
                    .capacity(rig.mirror.edge(5, 0).unwrap().slot),
            );
            let want = 300.0 * (congestion_factor(count as f32 / cap, &bpr_cost) - 1.0);
            let want = if want >= min_p { want } else { 0.0 };
            assert!((p - want).abs() < 1e-3, "count {count}: {p} vs {want}");
            assert!(p >= last, "monotone in load");
            last = p;
            assert_eq!(rig.city.extra(1, 5), 0.0, "other direction untouched");
        }
        // At the critical capacity BPR adds `alpha * length`.
        let crit_cap = usize::from(
            rig.mirror
                .graph()
                .capacity(rig.mirror.edge(5, 0).unwrap().slot),
        );
        rig.city.set_count(5, 0, crit_cap);
        rig.tick();
        assert!((rig.city.extra(0, 5) - 300.0 * bpr_cost.bpr_alpha).abs() < 0.5);
        // Jammed: factor capped at 8 → 7 × length.
        rig.city.set_count(5, 0, 400);
        rig.tick();
        assert!((rig.city.extra(0, 5) - 2100.0).abs() < 1e-2);
    }

    #[test]
    fn hysteresis_holds_small_changes_and_counts_foreign_writes() {
        let mut rig = Rig::new(instant());
        rig.city.set_count(3, 1, 30);
        let r1 = rig.tick();
        assert_eq!(r1.written, 1);
        let first = rig.city.extra(1, 3);
        // Same load → nothing written.
        let r2 = rig.tick();
        assert_eq!((r2.written, r2.foreign), (0, 0));
        // Vanilla writes its own cliff value → counted, then corrected.
        rig.city.set_extra(1, 3, 126.0);
        let r3 = rig.tick();
        assert_eq!((r3.foreign, r3.written), (1, 1));
        assert_eq!(rig.city.extra(1, 3), first);
        // Tiny vanilla perturbation inside the band → held, counted once.
        rig.city.set_extra(1, 3, first + 1.0);
        let r4 = rig.tick();
        assert_eq!((r4.foreign, r4.written), (1, 0));
        let r5 = rig.tick();
        assert_eq!((r5.foreign, r5.written, r5.held), (0, 0, r5.priced));
    }

    #[test]
    fn foreign_counter_ignores_signed_zero_and_float_noise() {
        let mut rig = Rig::new(instant());
        rig.city.set_count(3, 1, 30);
        rig.city.set_extra(0, 4, 50.0);
        let r1 = rig.tick();
        assert_eq!(r1.written, 2, "our target + clearing vanilla's 50 m");
        let first = rig.city.extra(1, 3);
        // `-0.0` where we wrote `+0.0` and a sub-epsilon perturbation of our
        // own value are not foreign writes, on any tick.
        rig.city.set_extra(0, 4, -0.0);
        rig.city.set_extra(1, 3, first + 2e-5);
        for _ in 0..3 {
            let r = rig.tick();
            assert_eq!((r.foreign, r.written), (0, 0), "{r:?}");
        }
        // A NaN in engine memory is foreign (and rewritten).
        rig.city.set_extra(0, 4, f32::NAN);
        let r = rig.tick();
        assert_eq!((r.foreign, r.written), (1, 1));
        assert_eq!(rig.city.extra(0, 4), 0.0);
        let r = rig.tick();
        assert_eq!(r.foreign, 0);
    }

    #[test]
    fn vanilla_slot63_formula_matches_section_24() {
        let m = VANILLA_PENALTY_MULTS_CARTRAFFIC;
        // Twain highway, rt 36 (laneInt 3), 1932 m: cap = 579.6.
        let lane = crate::mirror::engine_lane_int(36);
        assert_eq!(lane, 3);
        let hw = vanilla_extra_cost(450, lane, 1932.0, m);
        assert_eq!((hw.extra, hw.band), (30_912.0, 3));
        assert!((hw.ratio - 450.0 / 579.6).abs() < 1e-6);
        // Band edges are strict `>` on a 100 m, 1-lane link (cap 10).
        let at = |c| vanilla_extra_cost(c, 1, 100.0, m);
        assert_eq!((at(2).extra, at(2).band), (0.0, 0));
        // Exactly 0.25 / 0.5 / 0.75 stay in the lower band (40 m: cap 4).
        let edge = |c| vanilla_extra_cost(c, 1, 40.0, m);
        assert_eq!((edge(1).band, edge(1).extra), (0, 0.0));
        assert_eq!((edge(2).band, edge(2).extra), (1, 80.0));
        assert_eq!((edge(3).band, edge(3).extra), (2, 240.0));
        assert_eq!((at(3).extra, at(3).band), (200.0, 1));
        assert_eq!((at(5).extra, at(5).band), (200.0, 1));
        assert_eq!((at(6).extra, at(6).band), (600.0, 2));
        assert_eq!((at(8).extra, at(8).band), (1600.0, 3));
        assert_eq!(at(40).ratio, 1.0, "ratio is clamped");
        assert_eq!(at(40).extra, 1600.0);
        // Pre-override multipliers and a zero-length link (cap -> 1).
        assert_eq!(
            vanilla_extra_cost(1, 1, 100.0, VANILLA_PENALTY_MULTS_DEFAULT).extra,
            0.0
        );
        assert_eq!(
            vanilla_extra_cost(9, 1, 100.0, VANILLA_PENALTY_MULTS_DEFAULT).extra,
            300.0
        );
        assert_eq!(
            vanilla_extra_cost(1, 3, 0.0, m),
            VanillaPenalty {
                extra: 0.0,
                ratio: 1.0,
                band: 3,
            }
        );
    }

    fn notify_view(rig: &Rig) -> NotifyView {
        NotifyView::read(
            &rig.city.mem,
            &EA_APP_10_3_6_0.penalty_writer.unwrap(),
            rig.city.transport,
            rig.city.link_count(),
        )
        .unwrap()
    }

    /// Slot-63 path: vanilla's original just rewrote `extra` and cleared the
    /// stamps; we write owned targets and stamp only material changes.
    #[test]
    fn notify_path_stamps_changed_only_on_material_changes() {
        let mut rig = Rig::new(instant());
        rig.city.attach_notify_records();
        rig.city.set_count(3, 1, 30);
        let view = rig.view();
        let nv = notify_view(&rig);
        assert_eq!(nv.link_count, rig.city.link_count());
        // Price only (the hook writes later).
        let p = rig.tick_price_only();
        assert_eq!((p.written, p.nonzero), (0, 1));
        assert_eq!(rig.city.extra(1, 3), 0.0);

        let r1 = rig
            .writer
            .apply_with_notify(&view, &nv, &mut rig.city.mem)
            .unwrap();
        assert_eq!((r1.written, r1.stamped), (1, 1));
        assert_eq!(rig.city.notify_changed(1, 3), 1);
        assert_eq!(
            rig.city.notify_changed(0, 3),
            0,
            "other direction untouched"
        );
        let ours = rig.city.extra(1, 3);
        assert!(ours > 0.0);

        // Next engine tick: vanilla's slot 63 rewrites its 2/6/16 value and
        // clears the stamps. We restore ours but LPA* already knows it.
        rig.city.clear_notify_changed();
        rig.city.set_extra(1, 3, 600.0);
        let r2 = rig
            .writer
            .apply_with_notify(&view, &nv, &mut rig.city.mem)
            .unwrap();
        assert_eq!((r2.written, r2.stamped, r2.foreign), (1, 0, 1));
        assert_eq!(rig.city.extra(1, 3), ours);
        assert_eq!(rig.city.notify_changed(1, 3), 0);

        // Vanilla value on an empty owned link: cleared before anything
        // reads it; LPA* already knows 0, so no stamp.
        rig.city.set_extra(0, 7, 252.0);
        let r3 = rig
            .writer
            .apply_with_notify(&view, &nv, &mut rig.city.mem)
            .unwrap();
        assert_eq!((r3.written, r3.stamped), (1, 0));
        assert_eq!(rig.city.notify_changed(0, 7), 0);
        assert_eq!(rig.city.extra(0, 7), 0.0);

        // Load drops: the target moves materially → re-stamped.
        rig.city.clear_notify_changed();
        rig.city.set_count(3, 1, 0);
        rig.tick_price_only();
        let r4 = rig
            .writer
            .apply_with_notify(&view, &nv, &mut rig.city.mem)
            .unwrap();
        assert_eq!((r4.written, r4.stamped), (1, 1));
        assert_eq!(rig.city.extra(1, 3), 0.0);
        assert_eq!(rig.city.notify_changed(1, 3), 1);

        // Steady state: nothing written, nothing stamped.
        rig.city.clear_notify_changed();
        let r5 = rig
            .writer
            .apply_with_notify(&view, &nv, &mut rig.city.mem)
            .unwrap();
        assert_eq!((r5.written, r5.stamped, r5.foreign), (0, 0, 0));
    }

    /// §25 `[V]` record layout: a material change writes `stamp = cursor`
    /// at `+0x04` and `changed = 1` at `+0x08`, leaves `ratio` (`+0x00`) and
    /// the padding alone, and `0x7210B0`'s auto-clear rule (`changed` drops
    /// once `stamp == cursor` again after one wrap) then releases it.
    #[test]
    fn notify_stamp_writes_cursor_and_changed_at_verified_offsets() {
        let mut rig = Rig::new(instant());
        rig.city.attach_notify_records();
        // The original 0x7210B0 already bumped the cursor this tick.
        rig.city.set_notify_cursor(17);
        rig.city.set_count(3, 1, 30);
        let view = rig.view();
        let nv = notify_view(&rig);
        assert_eq!(nv.cursor, 17);
        assert_eq!(
            (nv.ratio_offset, nv.stamp_offset, nv.changed_offset),
            (0, 4, 8)
        );
        let rec = nv.ratio_addr(3, 1).unwrap();
        assert_eq!(nv.stamp_addr(3, 1), Some(rec + 4));
        assert_eq!(nv.changed_addr(3, 1), Some(rec + 8));
        // Vanilla's ratio, an old stamp and non-zero padding.
        rig.city.mem.poke(rec, 0.625f32);
        rig.city.mem.poke(rec + 4, 3i32);
        rig.city.mem.poke(rec + 9, [0xAAu8; 3]);
        // Unrelated record with vanilla's own stamp.
        let other = nv.ratio_addr(5, 0).unwrap();
        rig.city.mem.poke(other + 4, 9i32);

        rig.tick_price_only();
        let r = rig
            .writer
            .apply_with_notify(&view, &nv, &mut rig.city.mem)
            .unwrap();
        assert_eq!((r.written, r.stamped, r.failed), (1, 1, 0));
        assert_eq!(rig.city.mem.read_pod::<f32>(rec), Some(0.625), "ratio kept");
        assert_eq!(
            rig.city.mem.read_pod::<i32>(rec + 4),
            Some(17),
            "stamp = cursor"
        );
        assert_eq!(rig.city.notify_stamp(1, 3), 17);
        assert_eq!(rig.city.mem.read_pod::<u8>(rec + 8), Some(1), "changed = 1");
        assert_eq!(rig.city.mem.read_pod::<[u8; 3]>(rec + 9), Some([0xAA; 3]));
        assert_eq!(rig.city.notify_stamp(0, 5), 9, "untouched record");
        assert_eq!(rig.city.notify_changed(0, 5), 0);

        // Emulate 0x7210B0's auto-clear over one wrap of N = 4 cursor values:
        // the flag survives until the cursor comes back to the stamp.
        let clear = |mem: &mut crate::memory::SparseMemory, cursor: i32| {
            if mem.read_pod::<i32>(rec + 4) == Some(cursor) {
                mem.poke(rec + 8, 0u8);
            }
        };
        for cursor in [18, 19, 16] {
            clear(&mut rig.city.mem, cursor);
            assert_eq!(rig.city.notify_changed(1, 3), 1, "cursor {cursor}");
        }
        clear(&mut rig.city.mem, 17);
        assert_eq!(rig.city.notify_changed(1, 3), 0, "cleared after one wrap");

        // An unwritable record is counted as failed, never as stamped.
        let mut ro = nv;
        ro.vecs[1].first = 0x7fff_0000;
        rig.city.set_count(3, 1, 0);
        rig.tick_price_only();
        let r = rig
            .writer
            .apply_with_notify(&view, &ro, &mut rig.city.mem)
            .unwrap();
        assert_eq!((r.stamped, r.failed), (0, 1));
    }

    #[test]
    fn notify_path_leaves_bridges_to_vanilla() {
        use crate::mirror::GraphNode;
        let node = |x: f32, z: f32| GraphNode { x, y: 0.0, z };
        let nodes = [
            node(0.0, 0.0),
            node(300.0, 0.0),
            node(150.0, 260.0),
            node(150.0, 560.0),
        ];
        let links = [(0, 1), (1, 2), (2, 0), (2, 3)];
        let mut rig = Rig {
            city: FakeCity::from_parts(&nodes, &links, &[300.0; 4]),
            ..Rig::new(instant())
        };
        rig.city.attach_notify_records();
        rig.city.set_count(3, 0, 30);
        rig.tick_price_only();
        assert!(rig.mirror.is_bridge(3));
        // Vanilla's exact 2/6/16 value + its own band stamp on the bridge.
        let v = vanilla_extra_cost(30, 3, 300.0, VANILLA_PENALTY_MULTS_CARTRAFFIC);
        rig.city.set_extra(0, 3, v.extra);
        let pw = EA_APP_10_3_6_0.penalty_writer.unwrap();
        let nv = notify_view(&rig);
        rig.city.mem.poke(nv.changed_addr(3, 0).unwrap(), 1u8);
        rig.city.mem.poke(nv.stamp_addr(3, 0).unwrap(), 5i32);
        let view = rig.view();
        let r = rig
            .writer
            .apply_with_notify(&view, &nv, &mut rig.city.mem)
            .unwrap();
        assert_eq!(r.unowned, 2);
        assert_eq!(r.stamped, 0);
        assert_eq!(rig.city.extra(0, 3), v.extra, "vanilla value kept");
        assert_eq!(rig.city.notify_changed(0, 3), 1, "vanilla flag kept");
        assert_eq!(rig.city.notify_stamp(0, 3), 5, "vanilla stamp kept");
        assert_eq!(pw.notify_vecs(), [0x188, 0x198]);
    }

    #[test]
    fn notify_view_rejects_mismatched_records() {
        let mut rig = Rig::new(instant());
        let pw = EA_APP_10_3_6_0.penalty_writer.unwrap();
        let t = rig.city.transport;
        // Absent vectors (all-zero headers) are not accepted.
        assert!(NotifyView::read(&rig.city.mem, &pw, t, rig.city.link_count()).is_err());
        rig.city.attach_notify_records();
        let n = rig.city.link_count();
        assert!(NotifyView::read(&rig.city.mem, &pw, t, n).is_ok());
        assert!(matches!(
            NotifyView::read(&rig.city.mem, &pw, t, n + 1),
            Err(crate::mirror::MirrorError::CountMismatch { .. })
        ));
        let bad = crate::profiles::PenaltyWriterLayout {
            notify_changed_offset: 12,
            ..pw
        };
        assert!(NotifyView::read(&rig.city.mem, &bad, t, n).is_err());
        // Overlapping stamp / changed fields are refused.
        let overlap = crate::profiles::PenaltyWriterLayout {
            notify_changed_offset: 5,
            ..pw
        };
        assert!(NotifyView::read(&rig.city.mem, &overlap, t, n).is_err());
        // Unreadable cursor: fail closed (no stamp without a real cursor).
        let far = crate::profiles::PenaltyWriterLayout {
            notify_cursor_offset: 0xDFFF_F000,
            ..pw
        };
        assert!(matches!(
            NotifyView::read(&rig.city.mem, &far, t, n),
            Err(crate::mirror::MirrorError::Unreadable(_))
        ));
        // A notify view for another link count is refused by the writer.
        rig.tick_price_only();
        let view = rig.view();
        let mut nv = notify_view(&rig);
        nv.link_count += 1;
        assert!(matches!(
            rig.writer.apply_with_notify(&view, &nv, &mut rig.city.mem),
            Err(WriterError::LinkCount { .. })
        ));
    }

    #[test]
    fn v4_1_config_only_adds_notify_stamps() {
        let v = BprConfig::v4_1();
        assert!(v.stamp_changed);
        assert!(!BprConfig::default().stamp_changed);
        assert_eq!(
            BprConfig {
                stamp_changed: false,
                ..v
            },
            BprConfig::default()
        );
    }

    #[test]
    fn vanilla_penalties_on_empty_links_are_cleared() {
        let mut rig = Rig::new(instant());
        rig.city.set_extra(0, 7, 252.0);
        let r = rig.tick();
        assert_eq!(r.written, 1);
        assert_eq!(rig.city.extra(0, 7), 0.0);
    }

    #[test]
    fn ema_damps_load_spikes() {
        let mut rig = Rig::new(BprConfig {
            ema_alpha: 0.25,
            ..BprConfig::default()
        });
        rig.city.set_count(2, 0, 30);
        rig.tick(); // first sample initialises the EMA
        let steady = rig.city.extra(0, 2);
        rig.city.set_count(2, 0, 0);
        rig.tick();
        let after = rig.city.extra(0, 2);
        assert!(
            after > 0.0 && after < steady,
            "decays, not cliffs: {after} vs {steady}"
        );
    }

    #[test]
    fn restore_only_touches_our_values() {
        let mut rig = Rig::new(instant());
        rig.city.set_count(1, 0, 30);
        rig.city.set_count(2, 1, 30);
        rig.tick();
        assert!(rig.city.extra(0, 1) > 0.0 && rig.city.extra(1, 2) > 0.0);
        // Vanilla rewrites one of them before the kill.
        rig.city.set_extra(1, 2, 378.0);
        let view = rig.view();
        let r = rig.writer.restore_vanilla(&view, &mut rig.city.mem);
        assert_eq!(r, RestoreReport { zeroed: 1, left: 1 });
        assert_eq!(rig.city.extra(0, 1), 0.0);
        assert_eq!(rig.city.extra(1, 2), 378.0);
        // Idempotent.
        let r = rig.writer.restore_vanilla(&view, &mut rig.city.mem);
        assert_eq!(r, RestoreReport::default());
    }

    #[test]
    fn excluded_links_get_no_penalty() {
        let mut rig = Rig::new(instant());
        rig.city.set_count(4, 0, 40);
        rig.city.exclude_link(4);
        let r = rig.tick();
        assert_eq!(r.nonzero, 0);
        assert_eq!(rig.city.extra(0, 4), 0.0);
    }

    #[test]
    fn bridge_links_are_not_penalised_when_skip_bridges_enabled() {
        use crate::mirror::GraphNode;
        // Triangle (nodes 0-1-2: non-bridges) + bridge tail (2-3: cut edge).
        let nodes = [
            GraphNode {
                x: 0.0,
                y: 0.0,
                z: 0.0,
            },
            GraphNode {
                x: 300.0,
                y: 0.0,
                z: 0.0,
            },
            GraphNode {
                x: 150.0,
                y: 0.0,
                z: 260.0,
            },
            GraphNode {
                x: 150.0,
                y: 0.0,
                z: 560.0,
            },
        ];
        let links = [(0, 1), (1, 2), (2, 0), (2, 3)];
        let mut city = FakeCity::from_parts(&nodes, &links, &[300.0; 4]);
        city.set_count(0, 0, 30); // cycle link -> priced
        city.set_count(3, 0, 30); // bridge tail -> skipped
        // Vanilla's own penalty on the bridge (e.g. the highway entrance).
        city.set_extra(0, 3, 11_592.0);

        let mut mirror = RoadMirror::new(MirrorConfig::default(), 1);
        let mut snap = GraphSnapshot::default();
        let mut loads = LinkLoads::default();
        let mut writer = BprWriter::new(instant());
        let p = &EA_APP_10_3_6_0;
        let l = Limits::default();
        let view =
            TransportView::read(&city.mem, &p.transport, city.transport, city.vtable, &l).unwrap();
        read_graph(
            &city.mem,
            &p.graph,
            view.graph,
            view.link_count,
            &l,
            &mut snap,
        )
        .unwrap();
        mirror.sync(&snap).unwrap();
        assert_eq!(mirror.bridge_count(), 1);
        assert!(!mirror.is_bridge(0));
        assert!(mirror.is_bridge(3));

        read_link_loads(&city.mem, &view, &l, false, &mut loads).unwrap();
        writer.tick(&mirror, &loads, &view, &mut city.mem).unwrap();
        assert!(city.extra(0, 0) > 0.0, "cycle link must be priced");
        assert_eq!(
            city.extra(0, 3),
            11_592.0,
            "bridge link is left to vanilla (never written, never zeroed)"
        );
        assert_eq!(city.extra(1, 3), 0.0);
        // Re-apply passes must not touch it either.
        let r = writer.apply(&view, &mut city.mem).unwrap();
        assert_eq!(r.unowned, 2);
        assert_eq!(city.extra(0, 3), 11_592.0);
    }

    #[test]
    fn link_count_mismatch_writes_nothing() {
        let mut rig = Rig::new(instant());
        rig.tick();
        let view = TransportView {
            link_count: rig.mirror.link_count() + 1,
            ..rig.view()
        };
        assert!(matches!(
            rig.writer
                .tick(&rig.mirror, &rig.loads, &view, &mut rig.city.mem),
            Err(WriterError::LinkCount { .. })
        ));
    }
}
