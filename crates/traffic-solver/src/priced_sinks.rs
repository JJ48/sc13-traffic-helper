//! Auction-style basin balancing ("priced sinks").
//!
//! GlassBox sends every agent to the *nearest* open sink. For dynamic sinks
//! such as shops, this causes "musical chairs": every agent in a district
//! heads for the same shop, the shop fills, every agent U-turns to the next
//! shop, and the herd repeats.
//!
//! The balancer runs an ascending auction over sink prices (start costs in
//! deciseconds):
//!
//! 1. A two-label reverse Dijkstra finds, for every edge, the cheapest sink
//!    (its *basin*) and the cheapest *other* sink. The gap between the two is
//!    the edge's switching margin: the price rise that makes it change sinks.
//! 2. Basin demand is compared with `capacity * target_load`, where
//!    `target_load = max(1, total demand / total capacity)`.
//! 3. Each oversubscribed sink raises its price by exactly the margin needed
//!    to shed its excess demand (plus a small epsilon). Prices only go up
//!    inside one call after the first round, so basins cannot oscillate.
//! 4. Repeat until no basin is above `target_load * (1 + tolerance)`. The
//!    best evaluated price vector (lowest overflow, then lowest price sum) is
//!    published as an ordinary flow field.
//!
//! Prices persist between ticks (warm start). The *stepped* prices of the
//! last round are kept for the next tick, so a tick budget of one round
//! still makes progress over ticks. On the first round of a call, priced
//! sinks that are clearly under-used give back part of their price, so prices
//! also follow demand downwards (even when the call is already balanced). A
//! decay that has to be raised again in the same call backs off
//! exponentially (up to 32 calls), so a sink that sits just under its share
//! does not cost extra rounds every tick.
//!
//! Sink ids are owned by buildings ([`PricedSink::building`]): a building
//! with several fronting edges lists one entry per edge with the same id, and
//! their capacities add up. A new building on an old id starts unpriced.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use crate::flow_field::{
    EdgeCosts, FieldRequest, FieldWorkspace, FlowField, NO_SINK, Sink, SolveConfig, SolveError,
    solve_field,
};
use crate::graph::{ClassMask, EdgeHandle, RoadGraph};
use crate::od_matcher::BuildingHandle;
use crate::util::{HeapBytes, f32_to_u32_sat};

const INF: u32 = u32::MAX;

/// Settled edges between two cancel checks in the auction search.
const CANCEL_INTERVAL: u32 = 4096;

/// Longest wait (in calls) before a failed price decay is tried again.
const MAX_DECAY_BACKOFF: u8 = 32;

/// A capacity-limited sink entrance.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PricedSink {
    /// Building that owns the sink id (prices are kept per building).
    pub building: BuildingHandle,
    /// Edge an agent must reach.
    pub edge: EdgeHandle,
    /// Agents this entrance can serve this tick. 0 = closed (never seeded).
    pub capacity: u32,
    /// Stable sink id. Must not be [`NO_SINK`].
    pub sink_id: u16,
}

/// Balancer settings.
#[derive(Clone, Copy, Debug)]
pub struct PriceConfig {
    /// Maximum auction rounds (two-label searches) per call.
    pub max_iterations: u32,
    /// Accept a basin load up to `target * (1 + tolerance)`.
    pub tolerance: f32,
    /// Extra price added on top of the switching margin, in deciseconds.
    pub epsilon_ds: f32,
    /// Upper bound of a price in deciseconds.
    pub max_price_ds: f32,
    /// On the first round, prices of clearly under-used sinks (basin below
    /// `target * (1 - tolerance)`) are multiplied by this factor, so prices
    /// fall when demand falls, even in a balanced call.
    pub warm_decay: f32,
}

impl Default for PriceConfig {
    fn default() -> Self {
        Self {
            max_iterations: 12,
            tolerance: 0.15,
            epsilon_ds: 5.0,
            max_price_ds: 30_000.0,
            warm_decay: 0.5,
        }
    }
}

/// Outcome of one balancing call.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BalanceReport {
    /// Searches performed (auction rounds plus the final field solve).
    pub iterations: u32,
    /// `true` if open capacity exists for the demand, not all of the demand
    /// is unreachable, and every basin ended within tolerance of the target
    /// load.
    pub converged: bool,
    /// Total agent demand.
    pub total_demand: u64,
    /// Total capacity of eligible (open, live, class-allowed) sinks.
    pub total_capacity: u64,
    /// Target basin load: `max(1, demand / capacity)`.
    pub target_load: f32,
    /// Highest basin load (demand / capacity) before any price change.
    pub initial_max_load: f32,
    /// Highest basin load of the returned field.
    pub final_max_load: f32,
    /// Demand above `accepted load * capacity`, summed over sinks, before any
    /// price change (agents that would queue or U-turn at a full sink).
    pub initial_overflow: u64,
    /// Same as `initial_overflow`, for the returned field.
    pub final_overflow: u64,
    /// Demand on edges that cannot reach any sink.
    pub unreachable_demand: u64,
    /// Sinks skipped because their handle was stale, their id was invalid,
    /// or their id is claimed by another building in the same call.
    pub stale_sinks: u32,
    /// Entries that are live but not seeded (closed or class-banned).
    pub closed_sinks: u32,
    /// Prices lowered by the under-use decay in this call.
    pub decayed: u32,
}

/// Best and second-best (distinct) sink per edge.
#[derive(Debug, Default)]
struct TwoLabels {
    d1: Vec<u32>,
    s1: Vec<u16>,
    d2: Vec<u32>,
    s2: Vec<u16>,
    settled: Vec<u8>,
    heap: BinaryHeap<Reverse<u64>>,
}

#[inline]
fn pack(dist: u32, slot: u32) -> u64 {
    (u64::from(dist) << 32) | u64::from(slot)
}

#[inline]
#[allow(clippy::cast_possible_truncation)]
fn unpack(key: u64) -> (u32, u32) {
    ((key >> 32) as u32, key as u32)
}

impl TwoLabels {
    fn reset(&mut self, n: usize) {
        self.d1.clear();
        self.d1.resize(n, INF);
        self.s1.clear();
        self.s1.resize(n, NO_SINK);
        self.d2.clear();
        self.d2.resize(n, INF);
        self.s2.clear();
        self.s2.resize(n, NO_SINK);
        self.settled.clear();
        self.settled.resize(n, 0);
        self.heap.clear();
    }

    /// Offers label `(d, sink)` to edge `p`.
    fn offer(&mut self, p: u32, d: u32, sink: u16) {
        let pu = p as usize;
        match self.settled[pu] {
            0 => {
                if sink == self.s1[pu] {
                    if d < self.d1[pu] {
                        self.d1[pu] = d;
                        self.heap.push(Reverse(pack(d, p)));
                    }
                } else if d < self.d1[pu] {
                    // New best from another sink; the old best becomes second.
                    self.d2[pu] = self.d1[pu];
                    self.s2[pu] = self.s1[pu];
                    self.d1[pu] = d;
                    self.s1[pu] = sink;
                    self.heap.push(Reverse(pack(d, p)));
                } else if d < self.d2[pu] {
                    self.d2[pu] = d;
                    self.s2[pu] = sink;
                    self.heap.push(Reverse(pack(d, p)));
                }
            }
            1 if sink != self.s1[pu] && d < self.d2[pu] => {
                self.d2[pu] = d;
                self.s2[pu] = sink;
                self.heap.push(Reverse(pack(d, p)));
            }
            _ => {}
        }
    }

    fn search<C: Fn() -> bool + ?Sized>(
        &mut self,
        graph: &RoadGraph,
        costs: &[u32],
        vehicle: ClassMask,
        seeds: &[Sink],
        cancel: &C,
    ) -> Result<(), SolveError> {
        let n = graph.slot_count() as usize;
        self.reset(n);
        for s in seeds {
            if s.sink_id != NO_SINK
                && graph.validate(s.edge)
                && graph.class_mask(s.edge.slot).contains(vehicle)
            {
                self.offer(s.edge.slot, s.start_cost_ds.min(INF - 1), s.sink_id);
            }
        }
        let (rev_off, rev_from, rev_turn) = graph.reverse_columns();
        let (_, _, turn_pen, turn_mask) = graph.turn_columns();
        let mut pops = 0u32;
        while let Some(Reverse(key)) = self.heap.pop() {
            let (d, f) = unpack(key);
            let fu = f as usize;
            let sink = match self.settled[fu] {
                0 if d == self.d1[fu] => self.s1[fu],
                1 if d == self.d2[fu] => self.s2[fu],
                _ => continue,
            };
            self.settled[fu] += 1;
            pops = pops.wrapping_add(1);
            if pops.is_multiple_of(CANCEL_INTERVAL) && cancel() {
                return Err(SolveError::Cancelled);
            }
            for r in rev_off[fu] as usize..rev_off[fu + 1] as usize {
                let t = rev_turn[r] as usize;
                if !ClassMask(turn_mask[t]).contains(vehicle) {
                    continue;
                }
                let p = rev_from[r];
                let nd = d
                    .saturating_add(costs[p as usize])
                    .saturating_add(u32::from(turn_pen[t]));
                if nd < INF {
                    self.offer(p, nd, sink);
                }
            }
        }
        if cancel() {
            return Err(SolveError::Cancelled);
        }
        Ok(())
    }

    fn heap_bytes(&self) -> u64 {
        self.d1.heap_bytes()
            + self.s1.heap_bytes()
            + self.d2.heap_bytes()
            + self.s2.heap_bytes()
            + self.settled.heap_bytes()
            + self.heap.heap_bytes()
    }
}

/// Persistent auction state for one resource class.
#[derive(Debug, Default)]
pub struct PricedSinkSolver {
    prices: Vec<f32>,
    best_prices: Vec<f32>,
    stepped: Vec<f32>,
    owner: Vec<Option<BuildingHandle>>,
    /// Calls to wait before the next decay attempt of a sink.
    cooldown: Vec<u8>,
    /// Current back-off of a sink whose decay was undone by a re-raise.
    backoff: Vec<u8>,
    /// Per call: sinks decayed in round 0 and sinks raised afterwards.
    decayed_now: Vec<bool>,
    raised_now: Vec<bool>,
    claimed: Vec<bool>,
    sink_ok: Vec<bool>,
    /// Decayed in the previous call and not raised again since: a raise
    /// in this call undoes it (one-round budgets decay and raise in
    /// different calls).
    decayed_prev: Vec<bool>,
    capacity: Vec<u64>,
    /// Basins of the published field (read by `basin_demand`).
    basin: Vec<u64>,
    /// Basins of the call in progress (auction rounds and final tally).
    work_basin: Vec<u64>,
    labels: TwoLabels,
    shed: Vec<(u16, u32, u32)>,
    request: FieldRequest,
    ws: FieldWorkspace,
    /// Published field: replaced only by a final solve that succeeded.
    field: FlowField,
    /// Target of the final solve; swapped with `field` on success.
    back_field: FlowField,
}

impl PricedSinkSolver {
    /// Creates an empty balancer.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Current (next-tick) price of `sink_id` in deciseconds.
    #[must_use]
    pub fn price_ds(&self, sink_id: u16) -> f32 {
        self.prices
            .get(usize::from(sink_id))
            .copied()
            .unwrap_or(0.0)
    }

    /// Demand in the basin of `sink_id` for the returned field.
    #[must_use]
    pub fn basin_demand(&self, sink_id: u16) -> u64 {
        self.basin.get(usize::from(sink_id)).copied().unwrap_or(0)
    }

    /// The balanced field (winning sink per edge is tracked).
    #[must_use]
    pub fn field(&self) -> &FlowField {
        &self.field
    }

    /// Single eligibility rule for capacity tallies and seeding.
    fn eligible(graph: &RoadGraph, vehicle: ClassMask, s: &PricedSink) -> bool {
        s.sink_id != NO_SINK
            && s.capacity > 0
            && graph.validate(s.edge)
            && graph.class_mask(s.edge.slot).contains(vehicle)
    }

    /// Balances `sinks` against `demand` (agents per edge slot).
    ///
    /// `cancel` is polled inside every auction search and the final field
    /// solve. On cancellation the last published field stays readable.
    ///
    /// # Errors
    /// [`SolveError::StaleCosts`] if `costs` or `demand` do not match `graph`
    /// (`demand.len()` must equal the slot count),
    /// [`SolveError::InvalidRequest`] for an empty vehicle mask,
    /// [`SolveError::Cancelled`] if `cancel` returned `true`.
    #[allow(clippy::too_many_arguments)]
    pub fn balance<C: Fn() -> bool + ?Sized>(
        &mut self,
        graph: &RoadGraph,
        costs: &EdgeCosts,
        class: u16,
        vehicle: ClassMask,
        sinks: &[PricedSink],
        demand: &[u32],
        cfg: &PriceConfig,
        cancel: &C,
    ) -> Result<BalanceReport, SolveError> {
        let n_slots = graph.slot_count() as usize;
        if costs.stamp() != graph.stamp() || costs.len() != n_slots || demand.len() != n_slots {
            return Err(SolveError::StaleCosts);
        }
        if vehicle.is_empty() {
            return Err(SolveError::InvalidRequest);
        }
        let n_ids = sinks
            .iter()
            .filter(|s| s.sink_id != NO_SINK)
            .map(|s| usize::from(s.sink_id) + 1)
            .max()
            .unwrap_or(0);
        if self.prices.len() < n_ids {
            self.prices.resize(n_ids, 0.0);
            self.owner.resize(n_ids, None);
            self.cooldown.resize(n_ids, 0);
            self.backoff.resize(n_ids, 0);
            self.decayed_prev.resize(n_ids, false);
        }
        let n_ids = self.prices.len();
        for c in &mut self.cooldown {
            *c = c.saturating_sub(1);
        }
        self.decayed_now.clear();
        self.decayed_now.resize(n_ids, false);
        self.raised_now.clear();
        self.raised_now.resize(n_ids, false);
        self.capacity.clear();
        self.capacity.resize(n_ids, 0);
        self.work_basin.clear();
        self.work_basin.resize(n_ids, 0);
        self.claimed.clear();
        self.claimed.resize(n_ids, false);
        self.sink_ok.clear();

        let mut report = BalanceReport::default();
        for s in sinks {
            let id = usize::from(s.sink_id);
            if s.sink_id == NO_SINK || !graph.validate(s.edge) {
                report.stale_sinks += 1;
                self.sink_ok.push(false);
                continue;
            }
            let building = Some(s.building);
            if self.claimed[id] && self.owner[id] != building {
                // Two buildings claim one id in the same call: keep the first.
                report.stale_sinks += 1;
                self.sink_ok.push(false);
                continue;
            }
            if self.owner[id] != building {
                // A new building owns this id: forget the old price.
                self.owner[id] = building;
                self.prices[id] = 0.0;
                self.cooldown[id] = 0;
                self.backoff[id] = 0;
                self.decayed_prev[id] = false;
            }
            self.claimed[id] = true;
            let ok = Self::eligible(graph, vehicle, s);
            if ok {
                self.capacity[id] += u64::from(s.capacity);
            } else {
                report.closed_sinks += 1;
            }
            self.sink_ok.push(ok);
        }
        report.total_capacity = self.capacity.iter().sum();
        report.total_demand = demand.iter().map(|&d| u64::from(d)).sum();
        report.target_load = if report.total_capacity == 0 {
            1.0
        } else {
            (report.total_demand as f32 / report.total_capacity as f32).max(1.0)
        };
        let target = report.target_load;
        let accept = target * (1.0 + cfg.tolerance);

        let mut best_overflow = u64::MAX;
        let mut best_sum = f64::INFINITY;
        self.best_prices.clone_from(&self.prices);
        for it in 0..cfg.max_iterations.max(1) {
            self.fill_request(class, vehicle, sinks);
            self.labels.search(
                graph,
                costs.as_slice(),
                vehicle,
                &self.request.sinks,
                cancel,
            )?;
            let (max_load, unreachable, overflow) = self.tally(demand, accept, true);
            report.iterations = it + 1;
            report.unreachable_demand = unreachable;
            if it == 0 {
                report.initial_max_load = max_load;
                report.initial_overflow = overflow;
            }
            let sum = self.price_sum();
            if overflow < best_overflow || (overflow == best_overflow && sum < best_sum) {
                best_overflow = overflow;
                best_sum = sum;
                self.best_prices.clone_from(&self.prices);
            }
            let decayed = if it == 0 {
                self.decay_underused(target, cfg)
            } else {
                0
            };
            report.decayed += decayed;
            let balanced = max_load <= accept;
            if balanced && decayed == 0 {
                break;
            }
            let raised = !balanced && self.raise_prices(demand, target, cfg);
            if !raised && decayed == 0 {
                break;
            }
        }

        // A decay that had to be raised again (in this call, or in the call
        // after it: a one-round budget decays and raises in different calls)
        // was wrong: back off exponentially before trying it again. A decay
        // that held through the next call (with no new decay on top) resets
        // the back-off.
        for id in 0..n_ids {
            let decayed = self.decayed_now[id] || self.decayed_prev[id];
            if decayed && self.raised_now[id] {
                let b = self.backoff[id].clamp(1, MAX_DECAY_BACKOFF / 2) * 2;
                self.backoff[id] = b;
                self.cooldown[id] = b;
            } else if self.decayed_prev[id] && !self.decayed_now[id] {
                // The last decay held through a whole call with no new
                // decay stacked on top of it.
                self.backoff[id] = 0;
            }
            self.decayed_prev[id] = self.decayed_now[id] && !self.raised_now[id];
        }

        // Publish the best evaluated prices; keep the stepped ones for the
        // next tick so a budget of one round still converges over ticks.
        self.stepped.clone_from(&self.prices);
        self.prices.clone_from(&self.best_prices);
        self.fill_request(class, vehicle, sinks);
        self.prices.clone_from(&self.stepped);
        let solve_cfg = SolveConfig {
            hysteresis_permille: 0,
            ..SolveConfig::default()
        };
        // Solve into the back buffer: a cancel here leaves the published
        // field (and its basins) intact and readable.
        solve_field(
            graph,
            costs,
            &self.request,
            &solve_cfg,
            None,
            &mut self.ws,
            &mut self.back_field,
            cancel,
        )?;
        std::mem::swap(&mut self.field, &mut self.back_field);
        let (max_load, unreachable, overflow) = self.tally(demand, accept, false);
        std::mem::swap(&mut self.basin, &mut self.work_basin);
        report.iterations += 1;
        report.final_max_load = max_load;
        report.final_overflow = overflow;
        report.unreachable_demand = unreachable;
        // All demand unreachable is never "converged", even with open sinks
        // elsewhere in the city.
        let all_unreachable = report.total_demand > 0 && unreachable == report.total_demand;
        report.converged = (report.total_demand == 0 || report.total_capacity > 0)
            && !all_unreachable
            && max_load <= accept;
        Ok(report)
    }

    fn price_sum(&self) -> f64 {
        self.prices.iter().map(|&p| f64::from(p)).sum()
    }

    /// Lowers the price of every priced sink whose basin is clearly below
    /// the target load (or that is closed). Returns the number of prices
    /// lowered.
    fn decay_underused(&mut self, target: f32, cfg: &PriceConfig) -> u32 {
        let mut n = 0;
        let floor = target * (1.0 - cfg.tolerance);
        for (id, price) in self.prices.iter_mut().enumerate() {
            let cap = self.capacity.get(id).copied().unwrap_or(0);
            let basin = self.work_basin.get(id).copied().unwrap_or(0);
            let cooling = self.cooldown.get(id).is_some_and(|&c| c > 0);
            if *price > 0.0 && !cooling && (cap == 0 || (basin as f32) < cap as f32 * floor) {
                let next = *price * cfg.warm_decay.clamp(0.0, 1.0);
                *price = if next < 0.5 { 0.0 } else { next };
                if let Some(d) = self.decayed_now.get_mut(id) {
                    *d = true;
                }
                n += 1;
            }
        }
        n
    }

    /// One auction round. Returns `false` if no price can move.
    ///
    /// Every oversubscribed sink raises its price by the smallest margin that
    /// sheds its excess demand (edges sorted by switching margin).
    fn raise_prices(&mut self, demand: &[u32], target: f32, cfg: &PriceConfig) -> bool {
        let labels = &self.labels;
        self.shed.clear();
        for (slot, &d) in demand.iter().enumerate() {
            let s = labels.s1[slot];
            if d == 0 || labels.settled[slot] == 0 || s == NO_SINK {
                continue;
            }
            let id = usize::from(s);
            if (self.work_basin[id] as f32) <= self.capacity[id] as f32 * target {
                continue;
            }
            let margin = if labels.d2[slot] == INF {
                INF
            } else {
                labels.d2[slot] - labels.d1[slot]
            };
            self.shed.push((s, margin, d));
        }
        self.shed.sort_unstable();
        let mut moved = false;
        let mut i = 0;
        while i < self.shed.len() {
            let sink = self.shed[i].0;
            let id = usize::from(sink);
            let excess = self.work_basin[id] as f32 - self.capacity[id] as f32 * target;
            let mut cum = 0.0;
            let mut raise: Option<u32> = None;
            while i < self.shed.len() && self.shed[i].0 == sink {
                let (_, margin, d) = self.shed[i];
                if margin != INF && cum < excess {
                    cum += d as f32;
                    raise = Some(margin);
                }
                i += 1;
            }
            if let Some(m) = raise {
                let p = &mut self.prices[id];
                let next = (*p + m as f32 + cfg.epsilon_ds).min(cfg.max_price_ds);
                if next > *p {
                    *p = next;
                    moved = true;
                    if let Some(r) = self.raised_now.get_mut(id) {
                        *r = true;
                    }
                }
            }
        }
        moved
    }

    fn fill_request(&mut self, class: u16, vehicle: ClassMask, sinks: &[PricedSink]) {
        self.request.class = class;
        self.request.vehicle = vehicle;
        self.request.track_sinks = true;
        self.request.sinks.clear();
        let prices = &self.prices;
        self.request
            .sinks
            .extend(
                sinks
                    .iter()
                    .zip(&self.sink_ok)
                    .filter(|(_, ok)| **ok)
                    .map(|(s, _)| Sink {
                        edge: s.edge,
                        start_cost_ds: f32_to_u32_sat(
                            prices.get(usize::from(s.sink_id)).copied().unwrap_or(0.0),
                        ),
                        sink_id: s.sink_id,
                    }),
            );
    }

    /// Fills `work_basin` from the two-label search (`from_labels`) or from
    /// the published field, and returns `(max load, unreachable demand,
    /// overflow)`.
    fn tally(&mut self, demand: &[u32], accept: f32, from_labels: bool) -> (f32, u64, u64) {
        self.work_basin.iter_mut().for_each(|b| *b = 0);
        let mut unreachable = 0;
        for (slot, &d) in (0u32..).zip(demand) {
            if d == 0 {
                continue;
            }
            let sink = if from_labels {
                let s = self
                    .labels
                    .s1
                    .get(slot as usize)
                    .copied()
                    .unwrap_or(NO_SINK);
                let settled = self.labels.settled.get(slot as usize).copied().unwrap_or(0);
                (settled > 0 && s != NO_SINK).then_some(s)
            } else {
                self.field.raw_sink(slot)
            };
            match sink.and_then(|id| self.work_basin.get_mut(usize::from(id))) {
                Some(b) => *b += u64::from(d),
                None => unreachable += u64::from(d),
            }
        }
        let max_load = self
            .work_basin
            .iter()
            .zip(&self.capacity)
            .map(|(&b, &c)| match (b, c) {
                (0, _) => 0.0,
                (b, 0) => b as f32,
                (b, c) => b as f32 / c as f32,
            })
            .fold(0.0, f32::max);
        let overflow = self
            .work_basin
            .iter()
            .zip(&self.capacity)
            .map(|(&b, &c)| b.saturating_sub(u64::from(f32_to_u32_sat(c as f32 * accept))))
            .sum();
        (max_load, unreachable, overflow)
    }

    /// Heap bytes owned.
    #[must_use]
    pub fn heap_bytes(&self) -> u64 {
        self.prices.heap_bytes()
            + self.best_prices.heap_bytes()
            + self.stepped.heap_bytes()
            + self.owner.heap_bytes()
            + self.cooldown.heap_bytes()
            + self.backoff.heap_bytes()
            + self.decayed_now.heap_bytes()
            + self.raised_now.heap_bytes()
            + self.claimed.heap_bytes()
            + self.sink_ok.heap_bytes()
            + self.decayed_prev.heap_bytes()
            + self.capacity.heap_bytes()
            + self.basin.heap_bytes()
            + self.work_basin.heap_bytes()
            + self.labels.heap_bytes()
            + self.shed.heap_bytes()
            + self.request.sinks.heap_bytes()
            + self.ws.heap_bytes()
            + self.field.heap_bytes()
            + self.back_field.heap_bytes()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flow_field::CostParams;
    use crate::graph::{DynamicState, EdgeSpec, NodeId, TopologyEditor};

    const NEVER: fn() -> bool = || false;

    fn bh(slot: u32) -> BuildingHandle {
        BuildingHandle {
            slot,
            generation: 1,
        }
    }

    /// A two-way street of `n` blocks along x. Returns editor and the
    /// eastbound edges.
    fn street(n: u32) -> (TopologyEditor, Vec<EdgeHandle>, Vec<EdgeHandle>) {
        let mut ed = TopologyEditor::new(1);
        let nodes: Vec<NodeId> = (0..=n)
            .map(|i| ed.add_node(i as f32 * 100.0, 0.0).unwrap())
            .collect();
        let mut east = Vec::new();
        let mut west = Vec::new();
        for w in nodes.windows(2) {
            east.push(ed.add_edge(EdgeSpec::road(w[0], w[1], 100.0, 36)).unwrap());
            west.push(ed.add_edge(EdgeSpec::road(w[1], w[0], 100.0, 36)).unwrap());
        }
        (ed, east, west)
    }

    #[test]
    fn line_street_cannot_split_shared_corridor_but_never_worsens() {
        // On a line every agent shares one corridor, so basins flip together.
        // The balancer must still return its best field, never a worse one.
        let (ed, east, west) = street(20);
        let g = ed.freeze().unwrap();
        let c = costs(&g);
        let small = PricedSink {
            building: bh(101),
            edge: east[8],
            capacity: 10,
            sink_id: 0,
        };
        let big = PricedSink {
            building: bh(102),
            edge: east[19],
            capacity: 100,
            sink_id: 1,
        };
        let mut demand = vec![0u32; g.slot_count() as usize];
        for &h in east.iter().take(6).chain(west.iter().take(6)) {
            demand[h.slot as usize] = 5;
        }
        let mut solver = PricedSinkSolver::new();
        let r = solver
            .balance(
                &g,
                &c,
                3,
                ClassMask::CAR,
                &[small, big],
                &demand,
                &PriceConfig::default(),
                &NEVER,
            )
            .unwrap();
        assert!(r.final_max_load <= r.initial_max_load, "{r:?}");
        assert!(r.final_max_load <= 1.15, "{r:?}");
    }

    fn costs(g: &RoadGraph) -> EdgeCosts {
        let mut c = EdgeCosts::default();
        c.compute(g, &DynamicState::for_graph(g), None, &CostParams::default())
            .unwrap();
        c
    }

    /// `n x n` grid of two-way 100 m streets. Node id = `y * n + x`.
    fn grid(n: u32) -> TopologyEditor {
        let mut ed = TopologyEditor::new(1);
        for y in 0..n {
            for x in 0..n {
                ed.add_node(x as f32 * 100.0, y as f32 * 100.0).unwrap();
            }
        }
        for y in 0..n {
            for x in 0..n {
                let a = NodeId(y * n + x);
                for (nx, ny) in [(x + 1, y), (x, y + 1)] {
                    if nx < n && ny < n {
                        let b = NodeId(ny * n + nx);
                        ed.add_edge(EdgeSpec::road(a, b, 100.0, 36)).unwrap();
                        ed.add_edge(EdgeSpec::road(b, a, 100.0, 36)).unwrap();
                    }
                }
            }
        }
        ed
    }

    fn find(ed: &TopologyEditor, from: u32, to: u32) -> EdgeHandle {
        ed.live_specs()
            .find(|(_, s)| s.from.0 == from && s.to.0 == to)
            .unwrap()
            .0
    }

    #[test]
    fn prices_break_herding_onto_a_small_near_sink() {
        let n = 12;
        let ed = grid(n);
        let g = ed.freeze().unwrap();
        let c = costs(&g);
        // Small shop in the west (cap 10), big shop in the east (cap 100).
        let small = PricedSink {
            building: bh(103),
            edge: find(&ed, 6 * n + 3, 6 * n + 4),
            capacity: 10,
            sink_id: 0,
        };
        let big = PricedSink {
            building: bh(104),
            edge: find(&ed, 6 * n + 10, 6 * n + 11),
            capacity: 100,
            sink_id: 1,
        };
        // One shopper per edge around the small shop.
        let mut demand = vec![0u32; g.slot_count() as usize];
        for (h, spec) in ed.live_specs() {
            let (x, y) = (spec.from.0 % n, spec.from.0 / n);
            if (2..=5).contains(&x) && (4..=8).contains(&y) {
                demand[h.slot as usize] = 1;
            }
        }
        let mut solver = PricedSinkSolver::new();
        let r = solver
            .balance(
                &g,
                &c,
                3,
                ClassMask::CAR,
                &[small, big],
                &demand,
                &PriceConfig::default(),
                &NEVER,
            )
            .unwrap();
        assert!(r.total_demand < 110);
        assert!(r.initial_max_load >= 4.0, "nearest-sink herding: {r:?}");
        assert!(r.final_max_load <= 1.0 + 0.15, "balanced: {r:?}");
        assert!(r.converged);
        assert!(solver.price_ds(0) > 0.0);
        assert!(solver.basin_demand(1) >= r.total_demand - 12);

        // Warm start: the next tick converges in one solve.
        let r2 = solver
            .balance(
                &g,
                &c,
                3,
                ClassMask::CAR,
                &[small, big],
                &demand,
                &PriceConfig::default(),
                &NEVER,
            )
            .unwrap();
        assert!(r2.converged, "{r2:?}");
        assert_eq!(r2.final_overflow, 0);
        // A decay that is undone at once backs off, so most warm ticks need
        // one auction round plus the published solve.
        let mut cheap = 0;
        for _ in 0..8 {
            let last = solver
                .balance(
                    &g,
                    &c,
                    3,
                    ClassMask::CAR,
                    &[small, big],
                    &demand,
                    &PriceConfig::default(),
                    &NEVER,
                )
                .unwrap();
            assert!(last.converged && last.final_overflow == 0, "{last:?}");
            cheap += u32::from(last.iterations == 2);
        }
        assert!(cheap >= 6, "only {cheap} of 8 warm ticks were one round");
    }

    #[test]
    fn oversubscribed_city_targets_global_load_factor() {
        let (ed, east, _) = street(10);
        let g = ed.freeze().unwrap();
        let c = costs(&g);
        let a = PricedSink {
            building: bh(105),
            edge: east[1],
            capacity: 10,
            sink_id: 0,
        };
        let b = PricedSink {
            building: bh(106),
            edge: east[9],
            capacity: 10,
            sink_id: 1,
        };
        let mut demand = vec![0u32; g.slot_count() as usize];
        demand[east[0].slot as usize] = 40;
        demand[east[2].slot as usize] = 40;
        let mut solver = PricedSinkSolver::new();
        let r = solver
            .balance(
                &g,
                &c,
                3,
                ClassMask::CAR,
                &[a, b],
                &demand,
                &PriceConfig::default(),
                &NEVER,
            )
            .unwrap();
        assert!((r.target_load - 4.0).abs() < 1e-6);
        assert!(r.final_max_load <= r.initial_max_load);
        assert!(r.final_max_load <= 4.0 * 1.15, "{r:?}");
    }

    #[test]
    fn rebuilt_sink_resets_price_and_stale_sinks_are_skipped() {
        let (mut ed, east, _) = street(10);
        let g = ed.freeze().unwrap();
        let c = costs(&g);
        let a = PricedSink {
            building: bh(107),
            edge: east[2],
            capacity: 1,
            sink_id: 0,
        };
        let b = PricedSink {
            building: bh(108),
            edge: east[9],
            capacity: 100,
            sink_id: 1,
        };
        let mut demand = vec![0u32; g.slot_count() as usize];
        demand[east[0].slot as usize] = 50;
        let mut solver = PricedSinkSolver::new();
        solver
            .balance(
                &g,
                &c,
                3,
                ClassMask::CAR,
                &[a, b],
                &demand,
                &PriceConfig::default(),
                &NEVER,
            )
            .unwrap();
        assert!(solver.price_ds(0) > 0.0);
        // The shop on east[2] is bulldozed with its road; a new road reuses the
        // slot and a new shop takes sink id 0.
        let spec = *ed.spec(east[2]).unwrap();
        ed.remove_edge(east[2]).unwrap();
        let rebuilt = ed.add_edge(spec).unwrap();
        let g2 = ed.freeze().unwrap();
        let c2 = costs(&g2);
        let a2 = PricedSink {
            building: bh(109),
            edge: rebuilt,
            capacity: 1000,
            sink_id: 0,
        };
        let r = solver
            .balance(
                &g2,
                &c2,
                3,
                ClassMask::CAR,
                &[a, a2, b],
                &demand,
                &PriceConfig::default(),
                &NEVER,
            )
            .unwrap();
        assert_eq!(r.stale_sinks, 1, "old handle is skipped");
        assert!(r.converged);
        assert_eq!(solver.price_ds(0), 0.0, "new owner starts unpriced");
    }

    #[test]
    fn two_label_search_matches_brute_force() {
        let n = 7;
        let ed = grid(n);
        let g = ed.freeze().unwrap();
        let c = costs(&g);
        let sinks = [
            Sink {
                edge: find(&ed, n + 1, n + 2),
                start_cost_ds: 0,
                sink_id: 0,
            },
            Sink {
                edge: find(&ed, 5 * n + 5, 5 * n + 4),
                start_cost_ds: 120,
                sink_id: 1,
            },
            Sink {
                edge: find(&ed, 3 * n, 4 * n),
                start_cost_ds: 40,
                sink_id: 2,
            },
            Sink {
                edge: find(&ed, 6 * n + 6, 5 * n + 6),
                start_cost_ds: 0,
                sink_id: 3,
            },
        ];
        let mut labels = TwoLabels::default();
        labels
            .search(&g, c.as_slice(), ClassMask::CAR, &sinks, &NEVER)
            .unwrap();
        // One single-sink field per sink gives the exact per-sink cost.
        let per_sink: Vec<FlowField> = sinks
            .iter()
            .map(|s| {
                let req = FieldRequest {
                    class: 0,
                    vehicle: ClassMask::CAR,
                    sinks: vec![*s],
                    track_sinks: true,
                };
                let mut ws = FieldWorkspace::default();
                let mut f = FlowField::default();
                solve_field(
                    &g,
                    &c,
                    &req,
                    &SolveConfig::default(),
                    None,
                    &mut ws,
                    &mut f,
                    &|| false,
                )
                .unwrap();
                assert_eq!(f.quant_shift(), 0);
                f
            })
            .collect();
        for h in g.live_handles() {
            let mut opts: Vec<(u32, u16)> = per_sink
                .iter()
                .zip(&sinks)
                .filter_map(|(f, s)| f.lookup(&g, h).map(|e| (e.cost_ds, s.sink_id)))
                .collect();
            opts.sort_unstable();
            let slot = h.slot as usize;
            assert_eq!(labels.d1[slot], opts[0].0, "best cost of {h:?}");
            assert_eq!(labels.d2[slot], opts[1].0, "runner-up cost of {h:?}");
            assert_ne!(labels.s1[slot], labels.s2[slot]);
        }
    }

    /// 12x12 grid with a small shop (id 0) in the west and a big shop (id 1)
    /// in the east; one shopper per edge around the small shop.
    fn herding() -> (
        RoadGraph,
        EdgeCosts,
        Vec<PricedSink>,
        Vec<u32>,
        TopologyEditor,
    ) {
        let n = 12;
        let ed = grid(n);
        let g = ed.freeze().unwrap();
        let c = costs(&g);
        let sinks = vec![
            PricedSink {
                building: bh(1),
                edge: find(&ed, 6 * n + 3, 6 * n + 4),
                capacity: 10,
                sink_id: 0,
            },
            PricedSink {
                building: bh(2),
                edge: find(&ed, 6 * n + 10, 6 * n + 11),
                capacity: 100,
                sink_id: 1,
            },
        ];
        let mut demand = vec![0u32; g.slot_count() as usize];
        for (h, spec) in ed.live_specs() {
            let (x, y) = (spec.from.0 % n, spec.from.0 / n);
            if (2..=5).contains(&x) && (4..=8).contains(&y) {
                demand[h.slot as usize] = 1;
            }
        }
        (g, c, sinks, demand, ed)
    }

    fn run(
        solver: &mut PricedSinkSolver,
        g: &RoadGraph,
        c: &EdgeCosts,
        sinks: &[PricedSink],
        demand: &[u32],
        cfg: &PriceConfig,
    ) -> BalanceReport {
        solver
            .balance(g, c, 3, ClassMask::CAR, sinks, demand, cfg, &NEVER)
            .unwrap()
    }

    #[test]
    fn prices_decay_when_demand_drops_even_if_balanced() {
        let (g, c, sinks, demand, _) = herding();
        let mut solver = PricedSinkSolver::new();
        let r = run(
            &mut solver,
            &g,
            &c,
            &sinks,
            &demand,
            &PriceConfig::default(),
        );
        assert!(r.converged, "{r:?}");
        let high = solver.price_ds(0);
        assert!(high > 0.0);
        // Demand collapses: one shopper left. The call is balanced at once,
        // but the small shop's price must still fall.
        let mut low = vec![0u32; demand.len()];
        if let Some(i) = demand.iter().position(|&d| d > 0) {
            low[i] = 1;
        }
        let mut last = high;
        for _ in 0..8 {
            let r = run(&mut solver, &g, &c, &sinks, &low, &PriceConfig::default());
            assert!(r.converged, "{r:?}");
            let p = solver.price_ds(0);
            assert!(p <= last, "prices never rise while demand is low");
            last = p;
        }
        assert!(last < high * 0.05, "price decayed: {high} -> {last}");
    }

    #[test]
    fn one_round_budget_still_converges_over_ticks() {
        let (g, c, sinks, demand, _) = herding();
        let one = PriceConfig {
            max_iterations: 1,
            ..PriceConfig::default()
        };
        let mut solver = PricedSinkSolver::new();
        let first = run(&mut solver, &g, &c, &sinks, &demand, &one);
        assert!(!first.converged);
        assert!(solver.price_ds(0) > 0.0, "stepped price kept for next tick");
        let mut last = first;
        for _ in 0..12 {
            last = run(&mut solver, &g, &c, &sinks, &demand, &one);
            if last.converged {
                break;
            }
        }
        assert!(
            last.final_overflow < first.initial_overflow / 2,
            "progress over ticks: {first:?} -> {last:?}"
        );
    }

    #[test]
    fn multi_entrance_building_sums_capacity_and_keeps_its_price() {
        let (g, c, mut sinks, demand, ed) = herding();
        let n = 12;
        // The small shop gets a second entrance on a nearby street.
        sinks.push(PricedSink {
            building: bh(1),
            edge: find(&ed, 5 * n + 3, 5 * n + 4),
            capacity: 5,
            sink_id: 0,
        });
        let mut solver = PricedSinkSolver::new();
        let r1 = run(
            &mut solver,
            &g,
            &c,
            &sinks,
            &demand,
            &PriceConfig::default(),
        );
        assert_eq!(r1.total_capacity, 115);
        let p1 = solver.price_ds(0);
        assert!(p1 > 0.0, "{r1:?}");
        let r2 = run(
            &mut solver,
            &g,
            &c,
            &sinks,
            &demand,
            &PriceConfig::default(),
        );
        assert_eq!(
            r2.initial_overflow, r1.final_overflow,
            "warm start kept (no per-edge price reset): {r1:?} {r2:?}"
        );
        assert!(solver.price_ds(0) > 0.0);
        // A second building claiming the same id is refused, not thrashed.
        let mut clash = sinks.clone();
        clash.push(PricedSink {
            building: bh(9),
            ..sinks[0]
        });
        let r3 = run(
            &mut solver,
            &g,
            &c,
            &clash,
            &demand,
            &PriceConfig::default(),
        );
        assert_eq!(r3.stale_sinks, 1);
        assert!(solver.price_ds(0) > 0.0);
    }

    #[test]
    fn closed_shops_are_never_seeded_or_reported_converged() {
        let (g, c, mut sinks, demand, _) = herding();
        sinks[0].capacity = 0; // the small shop closes
        let mut solver = PricedSinkSolver::new();
        let r = run(
            &mut solver,
            &g,
            &c,
            &sinks,
            &demand,
            &PriceConfig::default(),
        );
        assert_eq!(r.closed_sinks, 1);
        assert_eq!(r.total_capacity, 100);
        assert_eq!(solver.basin_demand(0), 0, "nobody is sent to a closed shop");
        for h in g.live_handles() {
            assert_ne!(solver.field().raw_sink(h.slot), Some(0));
        }
        assert!(r.converged, "{r:?}");
        // Every shop closed: demand cannot be served, never "converged".
        sinks[1].capacity = 0;
        let r = run(
            &mut solver,
            &g,
            &c,
            &sinks,
            &demand,
            &PriceConfig::default(),
        );
        assert_eq!(r.total_capacity, 0);
        assert!(!r.converged, "{r:?}");
        assert_eq!(r.unreachable_demand, r.total_demand);
    }

    #[test]
    fn balance_validates_demand_and_honours_cancel() {
        let (g, c, sinks, demand, _) = herding();
        let mut solver = PricedSinkSolver::new();
        let short = &demand[..demand.len() - 1];
        assert_eq!(
            solver.balance(
                &g,
                &c,
                3,
                ClassMask::CAR,
                &sinks,
                short,
                &PriceConfig::default(),
                &NEVER
            ),
            Err(SolveError::StaleCosts)
        );
        assert_eq!(
            solver.balance(
                &g,
                &c,
                3,
                ClassMask::CAR,
                &sinks,
                &demand,
                &PriceConfig::default(),
                &|| true
            ),
            Err(SolveError::Cancelled)
        );
        assert!(!solver.field().is_solved());
        let r = run(
            &mut solver,
            &g,
            &c,
            &sinks,
            &demand,
            &PriceConfig::default(),
        );
        assert!(r.converged);
        // A cancel during the final solve (the last cancel poll of a call)
        // keeps the published field and its basins intact and readable.
        let polls = |solver: &mut PricedSinkSolver, cancel_at: u32| {
            let calls = std::cell::Cell::new(0u32);
            let cancel = || {
                calls.set(calls.get() + 1);
                calls.get() == cancel_at
            };
            let r = solver.balance(
                &g,
                &c,
                3,
                ClassMask::CAR,
                &sinks,
                &demand,
                &PriceConfig::default(),
                &cancel,
            );
            (r, calls.get())
        };
        // Two solvers with the same history poll identically: count the
        // polls of one call on a twin, then cancel the other at the last.
        let mut twin = PricedSinkSolver::new();
        run(&mut twin, &g, &c, &sinks, &demand, &PriceConfig::default());
        let mut real = PricedSinkSolver::new();
        run(&mut real, &g, &c, &sinks, &demand, &PriceConfig::default());
        let (ok, total) = polls(&mut twin, 0);
        assert!(ok.is_ok() && total > 1);
        let published = real.field().digest();
        let basins = [real.basin_demand(0), real.basin_demand(1)];
        let (late, at) = polls(&mut real, total);
        assert_eq!(
            late,
            Err(SolveError::Cancelled),
            "cancelled in the final solve"
        );
        assert_eq!(at, total);
        assert!(real.field().is_solved(), "published field survives");
        assert_eq!(real.field().digest(), published);
        assert_eq!([real.basin_demand(0), real.basin_demand(1)], basins);
        assert!(
            g.live_handles()
                .any(|h| real.field().lookup(&g, h).is_some())
        );
        // The next uncancelled call publishes normally again.
        assert!(run(&mut real, &g, &c, &sinks, &demand, &PriceConfig::default()).converged);
    }

    #[test]
    fn one_round_decay_then_raise_engages_back_off() {
        let (g, c, sinks, demand, _) = herding();
        let mut solver = PricedSinkSolver::new();
        let r = run(
            &mut solver,
            &g,
            &c,
            &sinks,
            &demand,
            &PriceConfig::default(),
        );
        assert!(r.converged, "{r:?}");
        let high = solver.price_ds(0);
        assert!(high > 0.0);
        let one = PriceConfig {
            max_iterations: 1,
            ..PriceConfig::default()
        };
        let mut low = vec![0u32; demand.len()];
        if let Some(i) = demand.iter().position(|&d| d > 0) {
            low[i] = 1;
        }
        // Call N: demand dips, the one round decays the price (balanced).
        let r = run(&mut solver, &g, &c, &sinks, &low, &one);
        assert!(r.decayed > 0, "{r:?}");
        assert!(solver.price_ds(0) < high);
        assert_eq!(solver.cooldown[0], 0);
        // Call N+1: demand is back and the one round raises it again. The
        // decay of the previous call was wrong: back off.
        let decayed = solver.price_ds(0);
        run(&mut solver, &g, &c, &sinks, &demand, &one);
        assert!(solver.price_ds(0) > decayed, "raised again");
        assert!(solver.backoff[0] >= 2, "back-off engaged across calls");
        assert!(solver.cooldown[0] >= 2);
        // Call N+2: demand dips again, but the sink is cooling down, so the
        // decay / raise limit cycle is broken.
        let before = solver.price_ds(0);
        let r = run(&mut solver, &g, &c, &sinks, &low, &one);
        assert_eq!(r.decayed, 0, "{r:?}");
        assert!(solver.price_ds(0) >= before);
        // Alternating demand with a one-round budget decays at most a few
        // times instead of every other call.
        let mut decays = 0;
        for k in 0..32 {
            let d = if k % 2 == 0 { &low } else { &demand };
            decays += run(&mut solver, &g, &c, &sinks, d, &one).decayed;
        }
        assert!(decays <= 6, "limit cycle broken: {decays} decays");
    }

    #[test]
    fn all_unreachable_demand_is_never_converged() {
        let n = 6;
        let mut ed = grid(n);
        // A separate one-way street with no road to any shop.
        let a = ed.add_node(5000.0, 5000.0).unwrap();
        let b = ed.add_node(5100.0, 5000.0).unwrap();
        let island = ed.add_edge(EdgeSpec::road(a, b, 100.0, 36)).unwrap();
        let g = ed.freeze().unwrap();
        let c = costs(&g);
        let sinks = vec![PricedSink {
            building: bh(1),
            edge: find(&ed, 1, 2),
            capacity: 100,
            sink_id: 0,
        }];
        let mut demand = vec![0u32; g.slot_count() as usize];
        demand[island.slot as usize] = 7;
        let mut solver = PricedSinkSolver::new();
        let r = run(
            &mut solver,
            &g,
            &c,
            &sinks,
            &demand,
            &PriceConfig::default(),
        );
        assert_eq!(r.total_capacity, 100);
        assert_eq!(r.unreachable_demand, r.total_demand);
        assert_eq!(r.final_max_load, 0.0);
        assert!(!r.converged, "{r:?}");
        // Some reachable demand: converged again.
        demand[find(&ed, 0, 1).slot as usize] = 1;
        let r = run(
            &mut solver,
            &g,
            &c,
            &sinks,
            &demand,
            &PriceConfig::default(),
        );
        assert!(r.converged, "{r:?}");
    }
}
