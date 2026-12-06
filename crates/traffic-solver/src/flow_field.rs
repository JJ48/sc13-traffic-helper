//! Parallel multi-source reverse Dijkstra flow-field solver.
//!
//! A *flow field* gives, for every directed edge, the cost-to-go to the
//! nearest sink of one resource class (workers, shoppers, freight, emergency,
//! utilities, ...) and the index of the turn an agent should take next.
//!
//! The search runs backwards from all sinks at once over the reverse turn
//! CSR of [`RoadGraph`]. The state is an edge, so turn bans and turn penalties
//! are exact. Fields for different classes are independent and are solved in
//! parallel with `rayon` on a caller-provided pool (never the global pool).
//!
//! Output per edge: `u16` quantised cost, `u8` next-turn index, an optional
//! `u16` winning sink id, plus the solve-time edge generation and next-hop
//! slot (8 bytes) that make [`FlowField::lookup_degraded`] and per-edge
//! hysteresis safe across topology edits.
//!
//! Stability features:
//!
//! * [`CongestionEma`] smooths edge loads before they become costs.
//! * Hysteresis keeps last tick's turn when it is within a threshold of the
//!   new best turn, which stops route flapping. It carries over per edge
//!   across topology edits of the same city (matching `(slot, generation)`
//!   of both the edge and its old next hop). A kept turn must still move
//!   strictly downhill in cost-to-go, so the field stays loop-free, and the
//!   published cost is the realized cost of the chosen route.
//! * [`FlowField::lookup`] validates `topology_rev`, `city_gen` and the
//!   `(slot, generation)` handle, and returns `None` on any mismatch.
//!   [`FlowField::lookup_degraded`] serves edges whose local route is
//!   unchanged by an edit while a new field is being solved.
//!
//! All cost arithmetic is plain IEEE `f32` / integer arithmetic (no `powi`,
//! no libm), so `i686` and `x86_64` produce bit-identical fields.

use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::sync::{Arc, Mutex, PoisonError};

use rayon::prelude::*;

use crate::graph::{ClassMask, DynamicState, EdgeHandle, GraphStamp, NO_SLOT, RoadGraph};
use crate::util::{HeapBytes, f32_to_u32_sat};

/// Quantised cost value for "no path to any sink".
pub const UNREACHABLE: u16 = u16::MAX;
/// Next-turn value for "no turn" (the edge is a sink, or unreachable).
pub const NO_TURN: u8 = u8::MAX;
/// Sink id value for "no sink".
pub const NO_SINK: u16 = u16::MAX;

const INF: u32 = u32::MAX;

/// Parameters of the edge cost model.
///
/// The volume / capacity ratio uses the *critical* capacity of an edge
/// ([`RoadGraph::capacity`], a third of the jam capacity). A bumper-to-bumper
/// edge has a ratio of about 3 and reaches `max_congestion_factor`.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "snapshot", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "snapshot", serde(default))]
pub struct CostParams {
    /// BPR alpha: `cost = free_flow * (1 + alpha * (load / capacity)^power)`.
    pub bpr_alpha: f32,
    /// BPR power (negative values count as 0).
    pub bpr_power: i32,
    /// Upper bound of the congestion factor.
    pub max_congestion_factor: f32,
    /// Wait added to a signalised edge while its light is red, in deciseconds.
    pub red_wait_ds: u32,
}

impl Default for CostParams {
    fn default() -> Self {
        Self {
            bpr_alpha: 0.15,
            bpr_power: 4,
            max_congestion_factor: 8.0,
            red_wait_ds: 150,
        }
    }
}

/// `x^n` by repeated squaring with a fixed operation order (no libm `powi`),
/// so the result is bit-identical on every IEEE target. `n < 0` counts as 0.
#[must_use]
pub fn pow_det(x: f32, n: i32) -> f32 {
    let mut e = n.max(0).unsigned_abs();
    let mut base = x;
    let mut acc = 1.0f32;
    while e > 0 {
        if e & 1 == 1 {
            acc *= base;
        }
        e >>= 1;
        if e > 0 {
            base *= base;
        }
    }
    acc
}

/// BPR congestion factor for a volume / capacity `ratio`.
#[must_use]
pub fn congestion_factor(ratio: f32, params: &CostParams) -> f32 {
    let r = ratio.max(0.0);
    (1.0 + params.bpr_alpha * pow_det(r, params.bpr_power)).min(params.max_congestion_factor)
}

/// Exponential moving average of edge loads (congestion damping).
///
/// The average of a slot resets when its generation changes, so a reused slot
/// never inherits the congestion history of a bulldozed edge. A dead slot is
/// stored with generation 0 (never issued), so the next edge in that slot
/// starts from its first load sample.
#[derive(Clone, Debug, Default)]
pub struct CongestionEma {
    alpha: f32,
    generation: Vec<u32>,
    smoothed: Vec<f32>,
}

impl CongestionEma {
    /// Creates an average with weight `alpha` (clamped to `0..=1`) for new
    /// samples.
    #[must_use]
    pub fn new(alpha: f32) -> Self {
        Self {
            alpha: alpha.clamp(0.0, 1.0),
            generation: Vec::new(),
            smoothed: Vec::new(),
        }
    }

    /// Folds the loads of `dynamic` into the average.
    ///
    /// # Errors
    /// [`SolveError::StaleDynamic`] if `dynamic` does not belong to `graph`
    /// (stamp or column length). The average is then unchanged.
    pub fn update(&mut self, graph: &RoadGraph, dynamic: &DynamicState) -> Result<(), SolveError> {
        if !dynamic.matches_graph(graph) {
            return Err(SolveError::StaleDynamic);
        }
        let n = graph.slot_count() as usize;
        self.generation.resize(n, 0);
        self.smoothed.resize(n, 0.0);
        for (slot, (g, s)) in (0u32..).zip(self.generation.iter_mut().zip(self.smoothed.iter_mut()))
        {
            let load = f32::from(dynamic.load(slot));
            if !graph.is_alive(slot) {
                *s = 0.0;
                *g = 0;
                continue;
            }
            let live_gen = graph.generation_at(slot);
            if *g != live_gen {
                *g = live_gen;
                *s = load;
            } else {
                *s += self.alpha * (load - *s);
            }
        }
        Ok(())
    }

    /// Smoothed load of `slot`, if the stored generation matches.
    #[must_use]
    pub fn smoothed_load(&self, slot: u32, generation: u32) -> Option<f32> {
        let s = slot as usize;
        if generation == 0 || self.generation.get(s) != Some(&generation) {
            return None;
        }
        self.smoothed.get(s).copied()
    }

    /// Heap bytes owned.
    #[must_use]
    pub fn heap_bytes(&self) -> u64 {
        self.generation.heap_bytes() + self.smoothed.heap_bytes()
    }
}

/// Per-tick traversal cost of every edge, in deciseconds.
///
/// Computed once per tick and shared read-only by all field solves.
#[derive(Clone, Debug, Default)]
pub struct EdgeCosts {
    stamp: GraphStamp,
    cost_ds: Vec<u32>,
}

impl EdgeCosts {
    /// Recomputes the costs for `graph` from free-flow time, (smoothed) load
    /// and signal state. Reuses the buffer.
    ///
    /// Runs on the calling thread (well under 1 ms at 80k edges), so it never
    /// touches rayon's global pool and its default-size stacks.
    ///
    /// # Errors
    /// [`SolveError::StaleDynamic`] if `dynamic` does not belong to `graph`.
    /// The previous costs are then unchanged.
    pub fn compute(
        &mut self,
        graph: &RoadGraph,
        dynamic: &DynamicState,
        ema: Option<&CongestionEma>,
        params: &CostParams,
    ) -> Result<(), SolveError> {
        if !dynamic.matches_graph(graph) {
            return Err(SolveError::StaleDynamic);
        }
        let n = graph.slot_count() as usize;
        self.stamp = graph.stamp();
        self.cost_ds.resize(n, INF);
        for (slot, c) in (0u32..).zip(self.cost_ds.iter_mut()) {
            *c = edge_cost(graph, dynamic, ema, params, slot);
        }
        Ok(())
    }

    /// Stamp of the graph the costs were computed for.
    #[must_use]
    pub fn stamp(&self) -> GraphStamp {
        self.stamp
    }

    /// Cost of `slot` in deciseconds (`u32::MAX` for dead edges).
    #[must_use]
    pub fn cost_ds(&self, slot: u32) -> u32 {
        self.cost_ds.get(slot as usize).copied().unwrap_or(INF)
    }

    /// All costs, indexed by slot.
    #[must_use]
    pub fn as_slice(&self) -> &[u32] {
        &self.cost_ds
    }

    /// Number of slots covered.
    #[must_use]
    pub fn len(&self) -> usize {
        self.cost_ds.len()
    }

    /// Returns `true` if no costs were computed.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.cost_ds.is_empty()
    }

    /// Heap bytes owned.
    #[must_use]
    pub fn heap_bytes(&self) -> u64 {
        self.cost_ds.heap_bytes()
    }
}

fn edge_cost(
    graph: &RoadGraph,
    dynamic: &DynamicState,
    ema: Option<&CongestionEma>,
    params: &CostParams,
    slot: u32,
) -> u32 {
    if !graph.is_alive(slot) {
        return INF;
    }
    let free_flow = graph.free_flow_ds(slot);
    let capacity = f32::from(graph.capacity(slot).max(1));
    let load = ema
        .and_then(|e| e.smoothed_load(slot, graph.generation_at(slot)))
        .unwrap_or_else(|| f32::from(dynamic.load(slot)));
    let factor = congestion_factor(load / capacity, params);
    let mut cost = f32_to_u32_sat(free_flow as f32 * factor);
    if graph.is_signalized(slot) && !dynamic.is_signal_open(slot) {
        // Red light: wait, do not disconnect.
        cost = cost.saturating_add(params.red_wait_ds);
    }
    cost.clamp(1, INF - 1)
}

/// One destination of a field.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "snapshot", derive(serde::Serialize, serde::Deserialize))]
pub struct Sink {
    /// Edge an agent must reach.
    pub edge: EdgeHandle,
    /// Cost already "paid" at this sink (priced sinks raise it), deciseconds.
    pub start_cost_ds: u32,
    /// Identifier reported as the winning sink. Must not be [`NO_SINK`].
    pub sink_id: u16,
}

/// Request for one resource-class field.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "snapshot", derive(serde::Serialize, serde::Deserialize))]
pub struct FieldRequest {
    /// Resource-class id (stable across ticks; used to match hysteresis).
    pub class: u16,
    /// Vehicle classes that must all be allowed on every turn of the route.
    /// Must not be empty. The default is [`ClassMask::ALL`] (the most
    /// restrictive choice).
    pub vehicle: ClassMask,
    /// Destinations.
    pub sinks: Vec<Sink>,
    /// Store the winning sink id per edge.
    pub track_sinks: bool,
}

impl Default for FieldRequest {
    fn default() -> Self {
        Self {
            class: 0,
            vehicle: ClassMask::ALL,
            sinks: Vec::new(),
            track_sinks: false,
        }
    }
}

/// Solver settings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "snapshot", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "snapshot", serde(default))]
pub struct SolveConfig {
    /// Keep last tick's turn when its cost is at most this many permille above
    /// the new best. 0 disables hysteresis.
    pub hysteresis_permille: u32,
    /// Check the cancel callback every this many settled edges.
    pub cancel_check_interval: u32,
}

impl Default for SolveConfig {
    fn default() -> Self {
        Self {
            hysteresis_permille: 50,
            cancel_check_interval: 4096,
        }
    }
}

/// Counters from one field solve.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SolveStats {
    /// Edges settled (reachable edges).
    pub settled: u32,
    /// Turn relaxations attempted.
    pub relaxed: u32,
    /// Sinks skipped because their handle was stale or their edge does not
    /// allow the vehicle class.
    pub stale_sinks: u32,
    /// Edges that kept last tick's turn because of hysteresis.
    pub hysteresis_kept: u32,
}

/// Errors from a field solve.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SolveError {
    /// The cost table (or demand vector) was computed for another topology.
    StaleCosts,
    /// The dynamic columns do not belong to the graph (stamp or length).
    StaleDynamic,
    /// The request is unusable (for example an empty vehicle mask).
    InvalidRequest,
    /// `Parallelism::Parallel` was asked for without a configured pool.
    MissingThreadPool,
    /// The cancel callback returned `true` (for example `topology_rev` moved).
    Cancelled,
}

impl std::fmt::Display for SolveError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::StaleCosts => write!(f, "edge costs do not match the graph topology"),
            Self::StaleDynamic => write!(f, "dynamic columns do not match the graph topology"),
            Self::InvalidRequest => write!(f, "field request is invalid (empty vehicle mask)"),
            Self::MissingThreadPool => {
                write!(f, "parallel solve requested without a solver thread pool")
            }
            Self::Cancelled => write!(f, "solve cancelled"),
        }
    }
}

impl std::error::Error for SolveError {}

/// Validated result of a field lookup.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FieldEntry {
    /// Cost-to-go in deciseconds (quantised).
    pub cost_ds: u32,
    /// Index of the next turn in the edge's turn list of the *live* graph
    /// (`None` at a sink).
    pub next_turn: Option<u8>,
    /// Handle of the edge the next turn leads to (`None` at a sink).
    pub next_edge: Option<EdgeHandle>,
    /// Winning sink id, if the field tracks sinks.
    pub sink_id: Option<u16>,
}

/// Result of following a field from an edge to its sink.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FollowOutcome {
    /// Reached a sink edge.
    Arrived {
        /// The sink edge reached.
        edge: EdgeHandle,
        /// Number of turns taken.
        steps: u32,
    },
    /// The start edge has no path to a sink.
    Unreachable,
    /// The field or the start handle does not match the live graph.
    Stale,
    /// The step limit was hit (would indicate a loop).
    StepLimit,
}

/// Compact cost-to-go field for one resource class.
#[derive(Clone, Debug, Default)]
pub struct FlowField {
    stamp: GraphStamp,
    class: u16,
    vehicle: ClassMask,
    solved: bool,
    quant_shift: u8,
    cost: Vec<u16>,
    next_turn: Vec<u8>,
    sink: Vec<u16>,
    /// Generation of every slot at solve time (0 for dead slots).
    edge_gen: Vec<u32>,
    /// Slot of the next-hop edge (`NO_SLOT` at sinks and unreachable edges).
    next_slot: Vec<u32>,
    stats: SolveStats,
}

impl FlowField {
    /// Stamp of the topology the field was solved on.
    #[must_use]
    pub fn stamp(&self) -> GraphStamp {
        self.stamp
    }

    /// Resource class.
    #[must_use]
    pub fn class(&self) -> u16 {
        self.class
    }

    /// Vehicle mask the field was solved for.
    #[must_use]
    pub fn vehicle(&self) -> ClassMask {
        self.vehicle
    }

    /// Returns `true` if the field holds a completed solve.
    #[must_use]
    pub fn is_solved(&self) -> bool {
        self.solved
    }

    /// Counters of the solve that produced the field.
    #[must_use]
    pub fn stats(&self) -> SolveStats {
        self.stats
    }

    /// Quantisation shift: `cost_ds = stored << shift`.
    #[must_use]
    pub fn quant_shift(&self) -> u8 {
        self.quant_shift
    }

    fn entry_parts(&self, slot: usize) -> Option<(u32, Option<u16>)> {
        let cost = *self.cost.get(slot)?;
        if cost == UNREACHABLE {
            return None;
        }
        let sink_id = self.sink.get(slot).copied().filter(|&s| s != NO_SINK);
        Some((u32::from(cost) << self.quant_shift, sink_id))
    }

    /// Validated lookup for an agent on edge `handle`.
    ///
    /// Returns `None` when the field was solved for a different
    /// `topology_rev` or `city_gen` than `live`, when `handle` is dead or from
    /// another generation, or when the edge cannot reach a sink. The caller
    /// then falls back to vanilla behaviour.
    #[must_use]
    pub fn lookup(&self, live: &RoadGraph, handle: EdgeHandle) -> Option<FieldEntry> {
        if !self.solved || self.stamp != live.stamp() || !live.validate(handle) {
            return None;
        }
        let slot = handle.slot as usize;
        let (cost_ds, sink_id) = self.entry_parts(slot)?;
        let nt = self.next_turn.get(slot).copied().unwrap_or(NO_TURN);
        let (next_turn, next_edge) = if nt == NO_TURN {
            (None, None)
        } else {
            let turns = live.turns(handle.slot);
            let turn = turns.start.checked_add(u32::from(nt))?;
            if turn >= turns.end {
                return None;
            }
            let to = live.turn_target(turn)?;
            (Some(nt), Some(live.handle_at(to)?))
        };
        Some(FieldEntry {
            cost_ds,
            next_turn,
            next_edge,
            sink_id,
        })
    }

    /// Per-edge lookup that tolerates topology edits elsewhere in the city.
    ///
    /// Use it while a new field for the edited topology is being solved. It
    /// returns `None` unless all of these hold:
    ///
    /// * the field is solved and comes from the same editor lineage and
    ///   `city_gen` as `live` ([`GraphStamp::same_city`]);
    /// * `handle` is live in `live` and has the generation the field was
    ///   solved with;
    /// * if the field names a next edge, that edge is still live with the
    ///   same generation, and `live` still has a turn `handle -> next` that
    ///   allows the field's vehicle mask.
    ///
    /// The cost is the solve-time cost and may be out of date. Only edges
    /// whose local turn was edited fall back to vanilla. For the same stamp
    /// this is exactly [`FlowField::lookup`].
    #[must_use]
    pub fn lookup_degraded(&self, live: &RoadGraph, handle: EdgeHandle) -> Option<FieldEntry> {
        if !self.solved || !self.stamp.same_city(&live.stamp()) || !live.validate(handle) {
            return None;
        }
        if self.stamp == live.stamp() {
            return self.lookup(live, handle);
        }
        let slot = handle.slot as usize;
        if self.edge_gen.get(slot) != Some(&handle.generation) {
            return None;
        }
        let (cost_ds, sink_id) = self.entry_parts(slot)?;
        let ns = *self.next_slot.get(slot)?;
        let (next_turn, next_edge) = if ns == NO_SLOT {
            // A sink (or dead-end) edge: the agent arrives here, so the edge
            // itself must still admit the field's vehicle class.
            if !live.class_mask(handle.slot).contains(self.vehicle) {
                return None;
            }
            (None, None)
        } else {
            let next = EdgeHandle::new(ns, *self.edge_gen.get(ns as usize)?);
            let t = live.find_turn_for(handle, next, self.vehicle)?;
            let idx = u8::try_from(t.checked_sub(live.turns(handle.slot).start)?).ok()?;
            (Some(idx), Some(next))
        };
        Some(FieldEntry {
            cost_ds,
            next_turn,
            next_edge,
            sink_id,
        })
    }

    /// Follows next turns from `start` until a sink, at most `max_steps` turns.
    #[must_use]
    pub fn follow(&self, live: &RoadGraph, start: EdgeHandle, max_steps: u32) -> FollowOutcome {
        if !self.solved || self.stamp != live.stamp() || !live.validate(start) {
            return FollowOutcome::Stale;
        }
        self.follow_with(start, max_steps, |h| self.lookup(live, h))
    }

    /// Like [`FlowField::follow`], with [`FlowField::lookup_degraded`]. A walk
    /// that reaches an edited edge returns `Unreachable` (vanilla fallback).
    #[must_use]
    pub fn follow_degraded(
        &self,
        live: &RoadGraph,
        start: EdgeHandle,
        max_steps: u32,
    ) -> FollowOutcome {
        if !self.solved || !self.stamp.same_city(&live.stamp()) || !live.validate(start) {
            return FollowOutcome::Stale;
        }
        self.follow_with(start, max_steps, |h| self.lookup_degraded(live, h))
    }

    fn follow_with(
        &self,
        start: EdgeHandle,
        max_steps: u32,
        lookup: impl Fn(EdgeHandle) -> Option<FieldEntry>,
    ) -> FollowOutcome {
        let mut here = start;
        for steps in 0..=max_steps {
            match lookup(here) {
                None => return FollowOutcome::Unreachable,
                Some(FieldEntry {
                    next_edge: None, ..
                }) => {
                    return FollowOutcome::Arrived { edge: here, steps };
                }
                Some(FieldEntry {
                    next_edge: Some(next),
                    ..
                }) => here = next,
            }
        }
        FollowOutcome::StepLimit
    }

    /// Raw quantised cost of `slot` (unvalidated; for solver internals).
    #[must_use]
    pub fn raw_cost(&self, slot: u32) -> u16 {
        self.cost.get(slot as usize).copied().unwrap_or(UNREACHABLE)
    }

    /// Raw winning sink of `slot` (unvalidated; for solver internals).
    #[must_use]
    pub fn raw_sink(&self, slot: u32) -> Option<u16> {
        self.sink
            .get(slot as usize)
            .copied()
            .filter(|&s| s != NO_SINK)
    }

    /// Raw next-turn index of `slot` (unvalidated; for solver internals).
    #[must_use]
    pub fn raw_next_turn(&self, slot: u32) -> u8 {
        self.next_turn
            .get(slot as usize)
            .copied()
            .unwrap_or(NO_TURN)
    }

    /// Deterministic digest of the stamp, settings and per-slot contents
    /// (for determinism checks). It depends on slot order, so equal digests
    /// mean bit-identical fields; it is not order-independent.
    #[must_use]
    pub fn digest(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mut mix = |v: u64| {
            h ^= v;
            h = h.wrapping_mul(0x0100_0000_01b3);
        };
        mix(self.stamp.topology_rev);
        mix(u64::from(self.stamp.city_gen));
        mix(u64::from(self.class));
        mix(u64::from(self.quant_shift));
        mix(u64::from(self.vehicle.0));
        for ((&c, &t), i) in self.cost.iter().zip(&self.next_turn).zip(0u64..) {
            mix(i ^ (u64::from(c) << 16) ^ (u64::from(t) << 40));
        }
        for &s in &self.sink {
            mix(u64::from(s));
        }
        h
    }

    /// Heap bytes owned.
    #[must_use]
    pub fn heap_bytes(&self) -> u64 {
        self.cost.heap_bytes()
            + self.next_turn.heap_bytes()
            + self.sink.heap_bytes()
            + self.edge_gen.heap_bytes()
            + self.next_slot.heap_bytes()
    }
}

/// Reusable scratch buffers for one solve.
#[derive(Debug, Default)]
pub struct FieldWorkspace {
    dist: Vec<u32>,
    best_turn: Vec<u32>,
    sink_of: Vec<u16>,
    order: Vec<u32>,
    heap: BinaryHeap<Reverse<u64>>,
}

impl FieldWorkspace {
    /// Pre-sizes the buffers for `slots` edges.
    #[must_use]
    pub fn with_capacity(slots: u32) -> Self {
        let n = slots as usize;
        Self {
            dist: Vec::with_capacity(n),
            best_turn: Vec::with_capacity(n),
            sink_of: Vec::with_capacity(n),
            order: Vec::with_capacity(n),
            heap: BinaryHeap::with_capacity(n / 4),
        }
    }

    /// Heap bytes owned.
    #[must_use]
    pub fn heap_bytes(&self) -> u64 {
        self.dist.heap_bytes()
            + self.best_turn.heap_bytes()
            + self.sink_of.heap_bytes()
            + self.order.heap_bytes()
            + self.heap.heap_bytes()
    }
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

/// Solves one field into `out`, reusing `ws` and `out` buffers.
///
/// `prev` is last tick's field for the same class. It is used for hysteresis
/// if it has the same editor lineage and `city_gen`, class and vehicle mask; across topology
/// edits it applies per edge (see the module docs).
///
/// `cancel` is polled every `cfg.cancel_check_interval` settled edges. On
/// error `out` is marked unsolved.
///
/// # Errors
/// [`SolveError::StaleCosts`] if `costs` belong to another topology,
/// [`SolveError::InvalidRequest`] for an empty vehicle mask,
/// [`SolveError::Cancelled`] if `cancel` returned `true`.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn solve_field<C: Fn() -> bool + ?Sized>(
    graph: &RoadGraph,
    costs: &EdgeCosts,
    req: &FieldRequest,
    cfg: &SolveConfig,
    prev: Option<&FlowField>,
    ws: &mut FieldWorkspace,
    out: &mut FlowField,
    cancel: &C,
) -> Result<SolveStats, SolveError> {
    out.solved = false;
    if costs.stamp() != graph.stamp() || costs.len() != graph.slot_count() as usize {
        return Err(SolveError::StaleCosts);
    }
    let vmask = req.vehicle;
    if vmask.is_empty() {
        return Err(SolveError::InvalidRequest);
    }
    let n = graph.slot_count() as usize;
    let mut stats = SolveStats::default();

    ws.dist.clear();
    ws.dist.resize(n, INF);
    ws.best_turn.clear();
    ws.best_turn.resize(n, NO_SLOT);
    ws.sink_of.clear();
    ws.sink_of.resize(n, NO_SINK);
    ws.order.clear();
    ws.heap.clear();

    for s in &req.sinks {
        if s.sink_id == NO_SINK
            || !graph.validate(s.edge)
            || !graph.class_mask(s.edge.slot).contains(vmask)
        {
            stats.stale_sinks += 1;
            continue;
        }
        let slot = s.edge.slot as usize;
        let d = s.start_cost_ds.min(INF - 1);
        if d < ws.dist[slot] {
            ws.dist[slot] = d;
            ws.sink_of[slot] = s.sink_id;
            ws.heap.push(Reverse(pack(d, s.edge.slot)));
        }
    }

    let edge_cost = &costs.cost_ds;
    let (turn_off, turn_to, turn_pen, turn_mask) = graph.turn_columns();
    let (rev_off, rev_from, rev_turn) = graph.reverse_columns();
    let interval = cfg.cancel_check_interval.max(1);

    while let Some(Reverse(key)) = ws.heap.pop() {
        let (d, f) = unpack(key);
        let fu = f as usize;
        if d > ws.dist[fu] {
            continue;
        }
        ws.order.push(f);
        stats.settled += 1;
        if stats.settled % interval == 0 && cancel() {
            return Err(SolveError::Cancelled);
        }
        let sink = ws.sink_of[fu];
        for r in rev_off[fu] as usize..rev_off[fu + 1] as usize {
            let t = rev_turn[r];
            let tu = t as usize;
            if !ClassMask(turn_mask[tu]).contains(vmask) {
                continue;
            }
            let p = rev_from[r] as usize;
            stats.relaxed += 1;
            let nd = d
                .saturating_add(edge_cost[p])
                .saturating_add(u32::from(turn_pen[tu]));
            if nd < ws.dist[p] {
                ws.dist[p] = nd;
                ws.best_turn[p] = t;
                ws.sink_of[p] = sink;
                ws.heap.push(Reverse(pack(nd, rev_from[r])));
            }
        }
    }
    if cancel() {
        return Err(SolveError::Cancelled);
    }

    // Hysteresis: keep last tick's next hop if it is nearly as good and still
    // strictly downhill (dist[target] < dist[edge] keeps the field acyclic).
    // It is matched per edge by (slot, generation) of the edge and of its
    // old next hop, so it survives edits elsewhere in the same city.
    if let Some(prev) = prev.filter(|p| {
        cfg.hysteresis_permille > 0
            && p.solved
            && p.stamp.same_city(&graph.stamp())
            && p.class == req.class
            && p.vehicle == vmask
    }) {
        let limit = 1000 + u64::from(cfg.hysteresis_permille);
        for &e in &ws.order {
            let eu = e as usize;
            let best = ws.best_turn[eu];
            if best == NO_SLOT {
                continue;
            }
            let Some(&old_target) = prev.next_slot.get(eu) else {
                continue;
            };
            if old_target == NO_SLOT
                || turn_to[best as usize] == old_target
                || prev.edge_gen.get(eu) != Some(&graph.generation_at(e))
                || !graph.is_alive(old_target)
                || prev.edge_gen.get(old_target as usize) != Some(&graph.generation_at(old_target))
            {
                continue;
            }
            let Some(t_old) = (turn_off[eu]..turn_off[eu + 1]).find(|&t| {
                turn_to[t as usize] == old_target
                    && ClassMask(turn_mask[t as usize]).contains(vmask)
            }) else {
                continue;
            };
            let tu = t_old as usize;
            let d_target = ws.dist[old_target as usize];
            if d_target == INF || d_target >= ws.dist[eu] {
                continue;
            }
            let via = u64::from(edge_cost[eu]) + u64::from(turn_pen[tu]) + u64::from(d_target);
            if via * 1000 <= u64::from(ws.dist[eu]) * limit {
                ws.best_turn[eu] = t_old;
                stats.hysteresis_kept += 1;
            }
        }
        if stats.hysteresis_kept > 0 {
            // Publish realized costs and winning sinks along the final turn
            // tree. `order` is ascending in the search cost, and every turn
            // target has a strictly lower search cost, so it is final first.
            for &e in &ws.order {
                let eu = e as usize;
                let bt = ws.best_turn[eu];
                if bt != NO_SLOT {
                    let tu = bt as usize;
                    let target = turn_to[tu] as usize;
                    ws.dist[eu] = ws.dist[target]
                        .saturating_add(edge_cost[eu])
                        .saturating_add(u32::from(turn_pen[tu]))
                        .min(INF - 1);
                    ws.sink_of[eu] = ws.sink_of[target];
                }
            }
        }
    }

    // Quantise.
    let max_cost = ws
        .order
        .iter()
        .map(|&e| ws.dist[e as usize])
        .max()
        .unwrap_or(0);
    let mut shift = 0u8;
    while (max_cost >> shift) >= u32::from(UNREACHABLE) {
        shift += 1;
    }
    out.stamp = graph.stamp();
    out.class = req.class;
    out.vehicle = vmask;
    out.quant_shift = shift;
    out.cost.clear();
    out.cost.extend(ws.dist.iter().map(|&d| {
        if d == INF {
            UNREACHABLE
        } else {
            u16::try_from(d >> shift).unwrap_or(UNREACHABLE - 1)
        }
    }));
    out.next_turn.clear();
    out.next_turn
        .extend(ws.best_turn.iter().zip(turn_off).map(|(&bt, &off)| {
            if bt == NO_SLOT {
                NO_TURN
            } else {
                u8::try_from(bt.wrapping_sub(off)).unwrap_or(NO_TURN)
            }
        }));
    out.next_slot.clear();
    out.next_slot.extend(ws.best_turn.iter().map(|&bt| {
        if bt == NO_SLOT {
            NO_SLOT
        } else {
            turn_to.get(bt as usize).copied().unwrap_or(NO_SLOT)
        }
    }));
    out.edge_gen.clear();
    out.edge_gen.extend((0..graph.slot_count()).map(|s| {
        if graph.is_alive(s) {
            graph.generation_at(s)
        } else {
            0
        }
    }));
    out.sink.clear();
    if req.track_sinks {
        out.sink.extend_from_slice(&ws.sink_of);
    }
    out.stats = stats;
    out.solved = true;
    Ok(stats)
}

/// Sequential or parallel execution of a multi-class solve.
///
/// `Parallel` runs only on the pool given to
/// [`FlowFieldSolver::with_thread_pool`] (use [`solver_thread_pool`] for small
/// worker stacks). Without a pool it fails with
/// [`SolveError::MissingThreadPool`]: rayon's global pool has 2 MiB stacks per
/// thread, which a 32-bit host cannot afford.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Parallelism {
    /// Solve classes one after another on the calling thread.
    Sequential,
    /// Solve classes in parallel on the configured pool.
    Parallel,
}

/// Builds a solver thread pool with small worker stacks, for a 32-bit host.
///
/// # Errors
/// Returns the rayon build error if the threads cannot be spawned.
pub fn solver_thread_pool(
    threads: usize,
    stack_bytes: usize,
) -> Result<rayon::ThreadPool, rayon::ThreadPoolBuildError> {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .stack_size(stack_bytes)
        .thread_name(|i| format!("sc13-solver-{i}"))
        .build()
}

#[derive(Debug, Default)]
struct WorkspacePool(Mutex<Vec<FieldWorkspace>>);

impl WorkspacePool {
    fn take(&self) -> FieldWorkspace {
        self.0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .pop()
            .unwrap_or_default()
    }

    fn give(&self, ws: FieldWorkspace) {
        self.0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(ws);
    }

    fn heap_bytes(&self) -> u64 {
        let pool = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        pool.iter().map(FieldWorkspace::heap_bytes).sum::<u64>() + pool.heap_bytes()
    }
}

/// Multi-class field solver with double-buffered outputs.
///
/// [`FlowFieldSolver::solve_all`] writes into the back buffers and swaps them
/// to the front only when every class succeeded, so a cancelled or failed
/// solve leaves the previous fields (and their count) readable.
#[derive(Debug, Default)]
pub struct FlowFieldSolver {
    cfg: SolveConfig,
    front: Vec<FlowField>,
    back: Vec<FlowField>,
    pool: WorkspacePool,
    thread_pool: Option<Arc<rayon::ThreadPool>>,
}

impl FlowFieldSolver {
    /// Creates a solver.
    #[must_use]
    pub fn new(cfg: SolveConfig) -> Self {
        Self {
            cfg,
            ..Self::default()
        }
    }

    /// Runs parallel solves on `pool`. Required for [`Parallelism::Parallel`].
    #[must_use]
    pub fn with_thread_pool(mut self, pool: Arc<rayon::ThreadPool>) -> Self {
        self.thread_pool = Some(pool);
        self
    }

    /// Returns `true` if a solver pool is configured.
    #[must_use]
    pub fn has_thread_pool(&self) -> bool {
        self.thread_pool.is_some()
    }

    /// Solver settings.
    #[must_use]
    pub fn config(&self) -> SolveConfig {
        self.cfg
    }

    /// Solves one field per request. Field `i` answers `requests[i]`.
    ///
    /// # Errors
    /// The first error of any class, or [`SolveError::MissingThreadPool`].
    /// The front fields are then unchanged (count and contents).
    pub fn solve_all<C: Fn() -> bool + Sync + ?Sized>(
        &mut self,
        graph: &RoadGraph,
        costs: &EdgeCosts,
        requests: &[FieldRequest],
        mode: Parallelism,
        cancel: &C,
    ) -> Result<(), SolveError> {
        let Self {
            cfg,
            front,
            back,
            pool,
            thread_pool,
        } = self;
        if mode == Parallelism::Parallel && thread_pool.is_none() {
            return Err(SolveError::MissingThreadPool);
        }
        back.resize_with(requests.len(), FlowField::default);
        let (cfg, front_ref, pool_ref) = (&*cfg, &*front, &*pool);
        let job = |(i, out): (usize, &mut FlowField)| -> Result<(), SolveError> {
            let req = requests.get(i).ok_or(SolveError::InvalidRequest)?;
            let mut ws = pool_ref.take();
            let prev = front_ref.get(i).filter(|f| f.class == req.class);
            let r = solve_field(graph, costs, req, cfg, prev, &mut ws, out, cancel);
            pool_ref.give(ws);
            r.map(|_| ())
        };
        match (mode, thread_pool) {
            (Parallelism::Parallel, Some(tp)) => {
                tp.install(|| back.par_iter_mut().enumerate().try_for_each(job))?;
            }
            (Parallelism::Parallel, None) => return Err(SolveError::MissingThreadPool),
            (Parallelism::Sequential, _) => back.iter_mut().enumerate().try_for_each(job)?,
        }
        std::mem::swap(front, back);
        Ok(())
    }

    /// Fields of the last successful solve.
    #[must_use]
    pub fn fields(&self) -> &[FlowField] {
        &self.front
    }

    /// Field of the last successful solve for `class`.
    #[must_use]
    pub fn field_for_class(&self, class: u16) -> Option<&FlowField> {
        self.front.iter().find(|f| f.solved && f.class == class)
    }

    /// Heap bytes owned (both field buffers and all pooled workspaces).
    #[must_use]
    pub fn heap_bytes(&self) -> u64 {
        let fields: u64 = self
            .front
            .iter()
            .chain(&self.back)
            .map(FlowField::heap_bytes)
            .sum();
        fields + self.front.heap_bytes() + self.back.heap_bytes() + self.pool.heap_bytes()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::{EdgeSpec, NodeId, TopologyEditor, TurnRule};

    const NEVER: fn() -> bool = || false;

    fn test_pool() -> Arc<rayon::ThreadPool> {
        Arc::new(solver_thread_pool(2, 256 * 1024).unwrap())
    }

    /// 3x3 grid of two-way streets, 100 m blocks.
    fn grid3() -> (TopologyEditor, Vec<Vec<EdgeHandle>>) {
        let mut ed = TopologyEditor::new(7);
        for y in 0..3 {
            for x in 0..3 {
                ed.add_node(x as f32 * 100.0, y as f32 * 100.0).unwrap();
            }
        }
        // by_node[from][..] = edges out of `from`.
        let mut by_node = vec![Vec::new(); 9];
        for y in 0..3u32 {
            for x in 0..3u32 {
                let a = y * 3 + x;
                for (dx, dy) in [(1, 0), (0, 1)] {
                    let (nx, ny) = (x + dx, y + dy);
                    if nx < 3 && ny < 3 {
                        let b = ny * 3 + nx;
                        let ab = ed
                            .add_edge(EdgeSpec::road(NodeId(a), NodeId(b), 100.0, 36))
                            .unwrap();
                        let ba = ed
                            .add_edge(EdgeSpec::road(NodeId(b), NodeId(a), 100.0, 36))
                            .unwrap();
                        by_node[a as usize].push(ab);
                        by_node[b as usize].push(ba);
                    }
                }
            }
        }
        (ed, by_node)
    }

    fn edge(ed: &TopologyEditor, from: u32, to: u32) -> EdgeHandle {
        ed.live_specs()
            .find(|(_, s)| s.from == NodeId(from) && s.to == NodeId(to))
            .map(|(h, _)| h)
            .unwrap()
    }

    fn costs_for(g: &RoadGraph) -> EdgeCosts {
        let mut c = EdgeCosts::default();
        c.compute(g, &DynamicState::for_graph(g), None, &CostParams::default())
            .unwrap();
        c
    }

    fn request(sinks: &[EdgeHandle]) -> FieldRequest {
        FieldRequest {
            class: 1,
            vehicle: ClassMask::CAR,
            sinks: sinks
                .iter()
                .zip(0u16..)
                .map(|(&edge, sink_id)| Sink {
                    edge,
                    start_cost_ds: 0,
                    sink_id,
                })
                .collect(),
            track_sinks: true,
        }
    }

    fn solve(g: &RoadGraph, costs: &EdgeCosts, req: &FieldRequest) -> FlowField {
        let mut ws = FieldWorkspace::default();
        let mut out = FlowField::default();
        solve_field(
            g,
            costs,
            req,
            &SolveConfig::default(),
            None,
            &mut ws,
            &mut out,
            &NEVER,
        )
        .unwrap();
        out
    }

    #[test]
    fn single_sink_costs_follow_free_flow_time() {
        let (ed, _) = grid3();
        let g = ed.freeze().unwrap();
        let costs = costs_for(&g);
        // 100 m at 36 km/h (10 m/s) = 10 s = 100 ds per edge.
        let sink = edge(&ed, 1, 2);
        let f = solve(&g, &costs, &request(&[sink]));
        assert_eq!(f.lookup(&g, sink).unwrap().cost_ds, 0);
        let e01 = edge(&ed, 0, 1);
        let entry = f.lookup(&g, e01).unwrap();
        assert_eq!(entry.cost_ds, 100, "traverse 0->1 then go straight");
        assert_eq!(entry.next_edge, Some(sink));
        match f.follow(&g, edge(&ed, 6, 3), 64) {
            FollowOutcome::Arrived { edge: e, .. } => assert_eq!(e, sink),
            other => panic!("unexpected {other:?}"),
        }
    }

    #[test]
    fn multi_source_labels_nearest_sink() {
        let (ed, _) = grid3();
        let g = ed.freeze().unwrap();
        let costs = costs_for(&g);
        let a = edge(&ed, 0, 1);
        let b = edge(&ed, 8, 7);
        let f = solve(&g, &costs, &request(&[a, b]));
        assert_eq!(f.lookup(&g, edge(&ed, 3, 0)).unwrap().sink_id, Some(0));
        assert_eq!(f.lookup(&g, edge(&ed, 5, 8)).unwrap().sink_id, Some(1));
    }

    #[test]
    fn turn_ban_forces_detour() {
        let (mut ed, _) = grid3();
        let into_centre = edge(&ed, 3, 4);
        let sink = edge(&ed, 4, 7);
        let g0 = ed.freeze().unwrap();
        let f0 = solve(&g0, &costs_for(&g0), &request(&[sink]));
        let direct = f0.lookup(&g0, into_centre).unwrap();
        assert_eq!(direct.next_edge, Some(sink));
        ed.set_turn_rule(into_centre, sink, TurnRule::Banned)
            .unwrap();
        let g1 = ed.freeze().unwrap();
        let f1 = solve(&g1, &costs_for(&g1), &request(&[sink]));
        let detour = f1.lookup(&g1, into_centre).unwrap();
        assert_ne!(detour.next_edge, Some(sink));
        assert!(detour.cost_ds > direct.cost_ds);
        // The old field must not answer for the new topology.
        assert!(f0.lookup(&g1, into_centre).is_none());
    }

    #[test]
    fn red_light_is_wait_not_disconnect() {
        let mut ed = TopologyEditor::new(1);
        let a = ed.add_node(0.0, 0.0).unwrap();
        let b = ed.add_node(100.0, 0.0).unwrap();
        let c = ed.add_node(200.0, 0.0).unwrap();
        let ab = ed
            .add_edge(EdgeSpec {
                signalized: true,
                ..EdgeSpec::road(a, b, 100.0, 36)
            })
            .unwrap();
        let bc = ed.add_edge(EdgeSpec::road(b, c, 100.0, 36)).unwrap();
        let g = ed.freeze().unwrap();
        let mut dynamic = DynamicState::for_graph(&g);
        let params = CostParams::default();
        let mut costs = EdgeCosts::default();
        costs.compute(&g, &dynamic, None, &params).unwrap();
        let green = solve(&g, &costs, &request(&[bc]))
            .lookup(&g, ab)
            .unwrap()
            .cost_ds;
        dynamic.set_signal_open(ab.slot, false);
        costs.compute(&g, &dynamic, None, &params).unwrap();
        let red = solve(&g, &costs, &request(&[bc])).lookup(&g, ab).unwrap();
        assert_eq!(red.cost_ds, green + params.red_wait_ds);
        assert_eq!(red.next_edge, Some(bc), "still connected");
    }

    #[test]
    fn vehicle_mask_excludes_banned_class() {
        let mut ed = TopologyEditor::new(1);
        let a = ed.add_node(0.0, 0.0).unwrap();
        let b = ed.add_node(100.0, 0.0).unwrap();
        let c = ed.add_node(200.0, 0.0).unwrap();
        let ab = ed.add_edge(EdgeSpec::road(a, b, 100.0, 36)).unwrap();
        let no_trucks = ClassMask::ALL.without(ClassMask::TRUCK);
        let bc = ed
            .add_edge(EdgeSpec {
                class_mask: no_trucks,
                ..EdgeSpec::road(b, c, 100.0, 36)
            })
            .unwrap();
        let cd = ed.add_node(300.0, 0.0).unwrap();
        let sink = ed.add_edge(EdgeSpec::road(c, cd, 100.0, 36)).unwrap();
        let g = ed.freeze().unwrap();
        let costs = costs_for(&g);
        let mut req = request(&[sink]);
        assert!(solve(&g, &costs, &req).lookup(&g, ab).is_some());
        req.vehicle = ClassMask::TRUCK;
        let f = solve(&g, &costs, &req);
        assert!(f.lookup(&g, ab).is_none(), "trucks cannot use b->c");
        assert!(f.lookup(&g, bc).is_none());
    }

    #[test]
    fn stale_handles_and_stamps_return_none() {
        let (mut ed, _) = grid3();
        let sink = edge(&ed, 0, 1);
        let victim = edge(&ed, 4, 5);
        let g0 = ed.freeze().unwrap();
        let f0 = solve(&g0, &costs_for(&g0), &request(&[sink]));
        assert!(f0.lookup(&g0, victim).is_some());
        ed.remove_edge(victim).unwrap();
        let reused = ed
            .add_edge(EdgeSpec::road(NodeId(5), NodeId(4), 100.0, 36))
            .unwrap();
        assert_eq!(reused.slot, victim.slot);
        let g1 = ed.freeze().unwrap();
        // Old field vs new graph: stamp mismatch.
        assert!(f0.lookup(&g1, reused).is_none());
        let f1 = solve(&g1, &costs_for(&g1), &request(&[sink]));
        // New field, old handle: generation mismatch (ABA).
        assert!(f1.lookup(&g1, victim).is_none());
        assert!(f1.lookup(&g1, reused).is_some());
        assert_eq!(f1.follow(&g1, victim, 10), FollowOutcome::Stale);
        // Costs from the old graph are refused.
        let mut ws = FieldWorkspace::default();
        let mut out = FlowField::default();
        let err = solve_field(
            &g1,
            &costs_for(&g0),
            &request(&[sink]),
            &SolveConfig::default(),
            None,
            &mut ws,
            &mut out,
            &NEVER,
        );
        assert_eq!(err, Err(SolveError::StaleCosts));
        assert!(!out.is_solved());
        // A sink given with a stale handle is skipped and counted.
        let f2 = solve(&g1, &costs_for(&g1), &request(&[victim, sink]));
        assert_eq!(f2.stats().stale_sinks, 1);
    }

    /// Symmetric diamond: X -> S, then S -> A -> T or S -> B -> T, then T -> U.
    /// Explicit turn rules give both branches the same penalties.
    fn diamond() -> (TopologyEditor, EdgeHandle, EdgeHandle) {
        let mut ed = TopologyEditor::new(1);
        let p = [
            [-100.0, 0.0],
            [0.0, 0.0],
            [100.0, 100.0],
            [100.0, -100.0],
            [200.0, 0.0],
            [300.0, 0.0],
        ];
        let n: Vec<NodeId> = p.iter().map(|q| ed.add_node(q[0], q[1]).unwrap()).collect();
        let mut add = |a: usize, b: usize, len: f32| {
            ed.add_edge(EdgeSpec::road(n[a], n[b], len, 36)).unwrap()
        };
        let xs = add(0, 1, 100.0);
        let sa = add(1, 2, 141.0);
        let sb = add(1, 3, 141.0);
        let at = add(2, 4, 141.0);
        let bt = add(3, 4, 141.0);
        let tu = add(4, 5, 100.0);
        let same = TurnRule::Allowed {
            mask: ClassMask::ALL,
            kind: crate::graph::TurnKind::Merge,
            penalty_ds: 10,
        };
        for (a, b) in [(xs, sa), (xs, sb), (sa, at), (sb, bt), (at, tu), (bt, tu)] {
            ed.set_turn_rule(a, b, same).unwrap();
        }
        (ed, xs, tu)
    }

    #[test]
    fn hysteresis_keeps_near_equal_turn_and_stays_acyclic() {
        let (ed, start, sink) = diamond();
        let g = ed.freeze().unwrap();
        let dynamic = DynamicState::for_graph(&g);
        let params = CostParams::default();
        let mut costs = EdgeCosts::default();
        costs.compute(&g, &dynamic, None, &params).unwrap();
        let req = request(&[sink]);
        let cfg = SolveConfig {
            hysteresis_permille: 100,
            ..SolveConfig::default()
        };
        let mut ws = FieldWorkspace::default();
        let mut prev = FlowField::default();
        solve_field(&g, &costs, &req, &cfg, None, &mut ws, &mut prev, &NEVER).unwrap();
        // Make the previously chosen branch a few percent slower.
        let chosen = prev.lookup(&g, start).unwrap().next_edge.unwrap();
        let mut loaded = dynamic.clone();
        // Two thirds of the critical capacity: about 3% slower.
        loaded.edge_load[chosen.slot as usize] = g.capacity(chosen.slot) * 2 / 3;
        costs.compute(&g, &loaded, None, &params).unwrap();
        let mut cold = FlowField::default();
        solve_field(&g, &costs, &req, &cfg, None, &mut ws, &mut cold, &NEVER).unwrap();
        let mut warm = FlowField::default();
        let stats = solve_field(
            &g,
            &costs,
            &req,
            &cfg,
            Some(&prev),
            &mut ws,
            &mut warm,
            &NEVER,
        )
        .unwrap();
        assert_ne!(
            cold.lookup(&g, start).unwrap().next_edge,
            Some(chosen),
            "new best differs"
        );
        assert_eq!(
            warm.lookup(&g, start).unwrap().next_edge,
            Some(chosen),
            "hysteresis keeps it"
        );
        assert!(stats.hysteresis_kept > 0);
        for h in g.live_handles() {
            assert!(
                matches!(warm.follow(&g, h, 64), FollowOutcome::Arrived { .. }),
                "edge {h:?} must reach the sink"
            );
        }
    }

    #[test]
    fn quantisation_shifts_for_large_costs() {
        let (ed, _) = grid3();
        let g = ed.freeze().unwrap();
        let costs = costs_for(&g);
        let mut req = request(&[edge(&ed, 0, 1)]);
        req.sinks[0].start_cost_ds = 1_000_000;
        let f = solve(&g, &costs, &req);
        assert!(f.quant_shift() > 0);
        let c = f.lookup(&g, edge(&ed, 0, 1)).unwrap().cost_ds;
        assert!(c.abs_diff(1_000_000) < (1 << f.quant_shift()));
    }

    #[test]
    fn cancellation_keeps_previous_front_fields() {
        let (ed, _) = grid3();
        let g = ed.freeze().unwrap();
        let costs = costs_for(&g);
        let reqs = vec![request(&[edge(&ed, 0, 1)])];
        let cfg = SolveConfig {
            cancel_check_interval: 1,
            ..SolveConfig::default()
        };
        let mut solver = FlowFieldSolver::new(cfg).with_thread_pool(test_pool());
        solver
            .solve_all(&g, &costs, &reqs, Parallelism::Sequential, &NEVER)
            .unwrap();
        let digest = solver.fields()[0].digest();
        let err = solver.solve_all(&g, &costs, &reqs, Parallelism::Parallel, &|| true);
        assert_eq!(err, Err(SolveError::Cancelled));
        assert_eq!(solver.fields()[0].digest(), digest);
        assert!(solver.field_for_class(1).is_some());
    }

    #[test]
    fn parallel_equals_sequential() {
        let (ed, _) = grid3();
        let g = ed.freeze().unwrap();
        let costs = costs_for(&g);
        let handles: Vec<_> = g.live_handles().collect();
        let reqs: Vec<_> = (0..6u16)
            .map(|c| {
                let mut r = request(&[handles[c as usize * 3], handles[c as usize * 2 + 1]]);
                r.class = c;
                r
            })
            .collect();
        let mut seq = FlowFieldSolver::new(SolveConfig::default());
        let mut par = FlowFieldSolver::new(SolveConfig::default()).with_thread_pool(test_pool());
        seq.solve_all(&g, &costs, &reqs, Parallelism::Sequential, &NEVER)
            .unwrap();
        par.solve_all(&g, &costs, &reqs, Parallelism::Parallel, &NEVER)
            .unwrap();
        for (a, b) in seq.fields().iter().zip(par.fields()) {
            assert_eq!(a.digest(), b.digest());
        }
    }

    #[test]
    fn ema_damps_and_resets_on_generation_change() {
        let (mut ed, _) = grid3();
        let e = edge(&ed, 0, 1);
        let g = ed.freeze().unwrap();
        let mut d = DynamicState::for_graph(&g);
        let mut ema = CongestionEma::new(0.25);
        ema.update(&g, &d).unwrap();
        d.edge_load[e.slot as usize] = 100;
        ema.update(&g, &d).unwrap();
        assert_eq!(ema.smoothed_load(e.slot, e.generation), Some(25.0));
        ed.remove_edge(e).unwrap();
        let fresh = ed
            .add_edge(EdgeSpec::road(NodeId(0), NodeId(1), 100.0, 36))
            .unwrap();
        let g2 = ed.freeze().unwrap();
        let mut d2 = DynamicState::for_graph(&g2);
        d2.edge_load[fresh.slot as usize] = 100;
        assert_eq!(ema.update(&g2, &d), Err(SolveError::StaleDynamic));
        ema.update(&g2, &d2).unwrap();
        assert_eq!(ema.smoothed_load(fresh.slot, fresh.generation), Some(100.0));
        assert_eq!(ema.smoothed_load(e.slot, e.generation), None);
    }

    #[test]
    fn ema_dead_slot_reinitialises_from_first_sample() {
        let (mut ed, _) = grid3();
        let e = edge(&ed, 0, 1);
        let g = ed.freeze().unwrap();
        let mut d = DynamicState::for_graph(&g);
        d.edge_load[e.slot as usize] = 40;
        let mut ema = CongestionEma::new(0.25);
        ema.update(&g, &d).unwrap();
        // The slot is dead for one update ...
        ed.remove_edge(e).unwrap();
        let g_dead = ed.freeze().unwrap();
        ema.update(&g_dead, &DynamicState::for_graph(&g_dead))
            .unwrap();
        assert_eq!(ema.smoothed_load(e.slot, e.generation + 1), None);
        // ... then a new edge reuses it with the bumped generation.
        let fresh = ed
            .add_edge(EdgeSpec::road(NodeId(0), NodeId(1), 100.0, 36))
            .unwrap();
        assert_eq!(fresh.generation, e.generation + 1);
        let g2 = ed.freeze().unwrap();
        let mut d2 = DynamicState::for_graph(&g2);
        d2.edge_load[fresh.slot as usize] = 60;
        ema.update(&g2, &d2).unwrap();
        assert_eq!(
            ema.smoothed_load(fresh.slot, fresh.generation),
            Some(60.0),
            "starts from the first live sample, not from a blend with 0"
        );
    }

    #[test]
    fn costs_reject_foreign_dynamic_state() {
        let (mut ed, _) = grid3();
        let g = ed.freeze().unwrap();
        let mut costs = costs_for(&g);
        let before = costs.as_slice().to_vec();
        ed.add_node(900.0, 900.0).unwrap();
        let g2 = ed.freeze().unwrap();
        let foreign = DynamicState::for_graph(&g2);
        assert_eq!(
            costs.compute(&g, &foreign, None, &CostParams::default()),
            Err(SolveError::StaleDynamic)
        );
        assert_eq!(costs.as_slice(), &before[..], "costs unchanged");
        assert_eq!(costs.stamp(), g.stamp());
    }

    #[test]
    fn deterministic_power_matches_naive_products() {
        for &x in &[0.0f32, 0.5, 1.0, 1.37, 2.0, 3.25] {
            assert_eq!(pow_det(x, 4), x * x * (x * x));
            assert_eq!(pow_det(x, 1), x);
            assert_eq!(pow_det(x, 0), 1.0);
            assert_eq!(pow_det(x, -3), 1.0, "negative powers count as 0");
        }
        let p = CostParams::default();
        assert!((congestion_factor(1.0, &p) - 1.15).abs() < 1e-6);
        assert_eq!(congestion_factor(3.0, &p), p.max_congestion_factor);
    }

    #[test]
    fn gridlocked_edge_reaches_the_cap_and_forces_a_detour() {
        // x -> s, then s -> t directly (100 m) or s -> m -> t (2 x 112 m).
        let mut ed = TopologyEditor::new(1);
        let p = ed.add_node(-100.0, 0.0).unwrap();
        let s = ed.add_node(0.0, 0.0).unwrap();
        let t = ed.add_node(100.0, 0.0).unwrap();
        let m = ed.add_node(50.0, 100.0).unwrap();
        let u = ed.add_node(200.0, 0.0).unwrap();
        let x = ed.add_edge(EdgeSpec::road(p, s, 100.0, 36)).unwrap();
        let direct = ed.add_edge(EdgeSpec::road(s, t, 100.0, 36)).unwrap();
        let up = ed.add_edge(EdgeSpec::road(s, m, 112.0, 36)).unwrap();
        ed.add_edge(EdgeSpec::road(m, t, 112.0, 36)).unwrap();
        let sink = ed.add_edge(EdgeSpec::road(t, u, 100.0, 36)).unwrap();
        let g = ed.freeze().unwrap();
        let params = CostParams::default();
        let mut d = DynamicState::for_graph(&g);
        let free = solve(&g, &costs_for(&g), &request(&[sink]));
        assert_eq!(free.lookup(&g, x).unwrap().next_edge, Some(direct));
        // Bumper to bumper on the direct edge.
        d.edge_load[direct.slot as usize] = g.jam_capacity(direct.slot);
        let mut costs = EdgeCosts::default();
        costs.compute(&g, &d, None, &params).unwrap();
        let ff = g.free_flow_ds(direct.slot) as f32;
        assert_eq!(
            costs.cost_ds(direct.slot),
            f32_to_u32_sat(ff * params.max_congestion_factor),
            "gridlock reaches the congestion cap"
        );
        let jammed = solve(&g, &costs, &request(&[sink]));
        assert_eq!(
            jammed.lookup(&g, x).unwrap().next_edge,
            Some(up),
            "traffic detours around the gridlock"
        );
        // At critical load the factor is the BPR value at ratio 1 (1.15).
        d.edge_load[direct.slot as usize] = g.capacity(direct.slot);
        costs.compute(&g, &d, None, &params).unwrap();
        assert_eq!(costs.cost_ds(direct.slot), f32_to_u32_sat(ff * 1.15));
    }

    #[test]
    fn default_request_is_all_classes_and_empty_mask_is_rejected() {
        assert_eq!(FieldRequest::default().vehicle, ClassMask::ALL);
        let (ed, _) = grid3();
        let g = ed.freeze().unwrap();
        let mut req = request(&[edge(&ed, 0, 1)]);
        req.vehicle = ClassMask::NONE;
        let mut ws = FieldWorkspace::default();
        let mut out = FlowField::default();
        let r = solve_field(
            &g,
            &costs_for(&g),
            &req,
            &SolveConfig::default(),
            None,
            &mut ws,
            &mut out,
            &NEVER,
        );
        assert_eq!(r, Err(SolveError::InvalidRequest));
        assert!(!out.is_solved());
    }

    #[test]
    fn parallel_without_pool_is_an_error() {
        let (ed, _) = grid3();
        let g = ed.freeze().unwrap();
        let reqs = vec![request(&[edge(&ed, 0, 1)])];
        let mut solver = FlowFieldSolver::new(SolveConfig::default());
        assert_eq!(
            solver.solve_all(&g, &costs_for(&g), &reqs, Parallelism::Parallel, &NEVER),
            Err(SolveError::MissingThreadPool)
        );
        assert!(solver.fields().is_empty());
    }

    #[test]
    fn failed_solve_all_keeps_front_count_and_contents() {
        let (ed, _) = grid3();
        let g = ed.freeze().unwrap();
        let costs = costs_for(&g);
        let one = vec![request(&[edge(&ed, 0, 1)])];
        let mut two = one.clone();
        let mut second = request(&[edge(&ed, 8, 7)]);
        second.class = 2;
        two.push(second);
        let cfg = SolveConfig {
            cancel_check_interval: 1,
            ..SolveConfig::default()
        };
        let mut solver = FlowFieldSolver::new(cfg).with_thread_pool(test_pool());
        solver
            .solve_all(&g, &costs, &one, Parallelism::Sequential, &NEVER)
            .unwrap();
        let digest = solver.fields()[0].digest();
        for mode in [Parallelism::Sequential, Parallelism::Parallel] {
            let err = solver.solve_all(&g, &costs, &two, mode, &|| true);
            assert_eq!(err, Err(SolveError::Cancelled));
            assert_eq!(solver.fields().len(), 1, "front count unchanged");
            assert_eq!(solver.fields()[0].digest(), digest);
        }
        solver
            .solve_all(&g, &costs, &two, Parallelism::Parallel, &NEVER)
            .unwrap();
        assert_eq!(solver.fields().len(), 2);
    }

    #[test]
    fn digest_covers_vehicle_and_quantisation() {
        let (ed, _) = grid3();
        let g = ed.freeze().unwrap();
        let costs = costs_for(&g);
        let req = request(&[edge(&ed, 0, 1)]);
        let mut truck = req.clone();
        truck.vehicle = ClassMask::TRUCK;
        // Same routes (no restrictions), different vehicle: different digest.
        assert_ne!(
            solve(&g, &costs, &req).digest(),
            solve(&g, &costs, &truck).digest()
        );
    }

    #[test]
    fn degraded_lookup_serves_unaffected_edges_only() {
        let (mut ed, _) = grid3();
        let sink = edge(&ed, 1, 2);
        let g0 = ed.freeze().unwrap();
        let f0 = solve(&g0, &costs_for(&g0), &request(&[sink]));
        let e01 = edge(&ed, 0, 1);
        let e34 = edge(&ed, 3, 4);
        let next34 = f0.lookup(&g0, e34).unwrap().next_edge.unwrap();
        // Bulldoze the next hop of e34 and an unrelated edge, then reuse a slot.
        ed.remove_edge(next34).unwrap();
        let victim = edge(&ed, 7, 8);
        ed.remove_edge(victim).unwrap();
        let reborn = ed
            .add_edge(EdgeSpec::road(NodeId(8), NodeId(7), 100.0, 36))
            .unwrap();
        assert_eq!(reborn.slot, victim.slot);
        let g1 = ed.freeze().unwrap();
        assert!(f0.lookup(&g1, e01).is_none(), "strict lookup refuses");
        let ok = f0.lookup_degraded(&g1, e01).unwrap();
        assert_eq!(ok.next_edge, Some(sink), "unaffected edge still served");
        assert!(
            f0.lookup_degraded(&g1, e34).is_none(),
            "edited next hop falls back"
        );
        assert!(f0.lookup_degraded(&g1, next34).is_none(), "dead handle");
        assert!(
            f0.lookup_degraded(&g1, reborn).is_none(),
            "reused slot (ABA)"
        );
        assert!(f0.lookup_degraded(&g1, sink).is_some(), "sink edge");
        match f0.follow_degraded(&g1, e01, 16) {
            FollowOutcome::Arrived { edge: e, .. } => assert_eq!(e, sink),
            other => panic!("unexpected {other:?}"),
        }
        // A turn ban on the old next hop also falls back.
        let e12_prev = edge(&ed, 0, 1);
        ed.set_turn_rule(e12_prev, sink, TurnRule::Banned).unwrap();
        let g2 = ed.freeze().unwrap();
        assert!(f0.lookup_degraded(&g2, e12_prev).is_none(), "banned turn");
        // Another city generation never matches.
        ed.reload_city();
        let g3 = ed.freeze().unwrap();
        assert!(f0.lookup_degraded(&g3, e01).is_none());
    }

    #[test]
    fn hysteresis_carries_over_topology_edits_with_realized_costs() {
        let (mut ed, start, sink) = diamond();
        let g = ed.freeze().unwrap();
        let params = CostParams::default();
        let req = request(&[sink]);
        let cfg = SolveConfig {
            hysteresis_permille: 100,
            ..SolveConfig::default()
        };
        let mut ws = FieldWorkspace::default();
        let mut prev = FlowField::default();
        let costs0 = costs_for(&g);
        solve_field(&g, &costs0, &req, &cfg, None, &mut ws, &mut prev, &NEVER).unwrap();
        let chosen = prev.lookup(&g, start).unwrap().next_edge.unwrap();
        // An unrelated edit elsewhere: new stamp, same city.
        let a = ed.add_node(900.0, 900.0).unwrap();
        let b = ed.add_node(950.0, 900.0).unwrap();
        ed.add_edge(EdgeSpec::road(a, b, 50.0, 36)).unwrap();
        let g1 = ed.freeze().unwrap();
        assert_ne!(g1.stamp(), g.stamp());
        let mut loaded = DynamicState::for_graph(&g1);
        loaded.edge_load[chosen.slot as usize] = 5;
        let mut costs = EdgeCosts::default();
        costs.compute(&g1, &loaded, None, &params).unwrap();
        let mut cold = FlowField::default();
        solve_field(&g1, &costs, &req, &cfg, None, &mut ws, &mut cold, &NEVER).unwrap();
        let mut warm = FlowField::default();
        let stats = solve_field(
            &g1,
            &costs,
            &req,
            &cfg,
            Some(&prev),
            &mut ws,
            &mut warm,
            &NEVER,
        )
        .unwrap();
        assert_ne!(cold.lookup(&g1, start).unwrap().next_edge, Some(chosen));
        let w = warm.lookup(&g1, start).unwrap();
        assert_eq!(w.next_edge, Some(chosen), "kept across the edit");
        assert!(stats.hysteresis_kept > 0);
        // The published cost is the cost of the kept route, not of the best.
        let t = g1.find_turn(start, chosen).unwrap();
        let via = costs.cost_ds(start.slot)
            + u32::from(g1.turn_penalty_ds(t))
            + warm.lookup(&g1, chosen).unwrap().cost_ds;
        assert_eq!(w.cost_ds, via);
        assert!(w.cost_ds > cold.lookup(&g1, start).unwrap().cost_ds);
        // A different vehicle mask never inherits hysteresis.
        let mut bus = req.clone();
        bus.vehicle = ClassMask::BUS;
        let s = solve_field(
            &g1,
            &costs,
            &bus,
            &cfg,
            Some(&prev),
            &mut ws,
            &mut warm,
            &NEVER,
        )
        .unwrap();
        assert_eq!(s.hysteresis_kept, 0);
    }

    #[test]
    fn degraded_lookup_checks_sink_class_and_editor_lineage() {
        let (mut ed, _) = grid3();
        let sink = edge(&ed, 1, 2);
        let e01 = edge(&ed, 0, 1);
        let g0 = ed.freeze().unwrap();
        let f0 = solve(&g0, &costs_for(&g0), &request(&[sink]));
        // A sink edge converted to bus-only: a car field must not arrive.
        let mut spec = *ed.spec(sink).unwrap();
        spec.class_mask = ClassMask::BUS;
        ed.update_edge(sink, spec).unwrap();
        let g1 = ed.freeze().unwrap();
        assert_ne!(g1.stamp(), g0.stamp());
        assert!(f0.lookup_degraded(&g0, sink).is_some());
        assert!(
            f0.lookup_degraded(&g1, sink).is_none(),
            "car field never returns Arrived on a bus-only edge"
        );
        assert!(!matches!(
            f0.follow_degraded(&g1, sink, 4),
            FollowOutcome::Arrived { .. }
        ));
        assert!(!matches!(
            f0.follow_degraded(&g1, e01, 16),
            FollowOutcome::Arrived { .. }
        ));
        // A brand-new editor with the same city_gen and identical handles is
        // another lineage: nothing of the old field is accepted.
        let (ed2, _) = grid3();
        let g2 = ed2.freeze().unwrap();
        assert_eq!(g2.stamp().city_gen, g0.stamp().city_gen);
        assert_ne!(g2.stamp().lineage, g0.stamp().lineage);
        assert!(g2.validate(e01) && g2.validate(sink));
        assert!(f0.lookup_degraded(&g2, e01).is_none());
        assert!(f0.lookup_degraded(&g2, sink).is_none());
        assert_eq!(f0.follow_degraded(&g2, e01, 16), FollowOutcome::Stale);
    }

    #[test]
    fn hysteresis_never_crosses_editor_lineages() {
        let edit = |ed: &mut TopologyEditor| {
            let a = ed.add_node(900.0, 900.0).unwrap();
            let b = ed.add_node(950.0, 900.0).unwrap();
            ed.add_edge(EdgeSpec::road(a, b, 50.0, 36)).unwrap();
        };
        let cfg = SolveConfig {
            hysteresis_permille: 100,
            ..SolveConfig::default()
        };
        let (mut ed, start, sink) = diamond();
        let g = ed.freeze().unwrap();
        let req = request(&[sink]);
        let mut ws = FieldWorkspace::default();
        let mut prev = FlowField::default();
        solve_field(
            &g,
            &costs_for(&g),
            &req,
            &cfg,
            None,
            &mut ws,
            &mut prev,
            &NEVER,
        )
        .unwrap();
        let chosen = prev.lookup(&g, start).unwrap().next_edge.unwrap();
        let warm_kept = |graph: &RoadGraph, ws: &mut FieldWorkspace| {
            let mut loaded = DynamicState::for_graph(graph);
            loaded.edge_load[chosen.slot as usize] = 5;
            let mut costs = EdgeCosts::default();
            costs
                .compute(graph, &loaded, None, &CostParams::default())
                .unwrap();
            let mut warm = FlowField::default();
            solve_field(
                graph,
                &costs,
                &req,
                &cfg,
                Some(&prev),
                ws,
                &mut warm,
                &NEVER,
            )
            .unwrap()
            .hysteresis_kept
        };
        // Same editor, unrelated edit: hysteresis carries over.
        edit(&mut ed);
        let g1 = ed.freeze().unwrap();
        assert!(warm_kept(&g1, &mut ws) > 0);
        // An identical city rebuilt in a new editor: same city_gen, same
        // handles, but another lineage, so nothing is inherited.
        let (mut ed2, start2, sink2) = diamond();
        assert_eq!((start2, sink2), (start, sink));
        edit(&mut ed2);
        let g2 = ed2.freeze().unwrap();
        assert_eq!(g2.stamp().city_gen, g1.stamp().city_gen);
        assert_eq!(warm_kept(&g2, &mut ws), 0);
    }
}
