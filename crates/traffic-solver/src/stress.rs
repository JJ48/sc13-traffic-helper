//! Stress scenarios shared by the integration tests and the benchmark.
//!
//! [`bulldoze_storm`] is the Phase 0 version of the roadmap's "bulldoze-storm
//! fuzz test". It runs random edge deletion, slot reuse (ABA), in-place road
//! upgrades, batched lazy-sync edits behind the dirty flag, turn bans,
//! building and residence churn, re-plans and city reloads, interleaved with
//! re-freezes and the full tick pipeline: EMA, edge costs, hysteresis field
//! solves on a small-stack pool, priced sinks and the async bridge.
//!
//! After every re-freeze it probes old and new fields with live and stale
//! handles (strict and degraded lookups) and counts every stale value that
//! would have been accepted. After a reload it re-captures the sinks through
//! the external key map and checks that live routes arrive again.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::bridge::AsyncBridge;
use crate::flow_field::{
    CongestionEma, CostParams, EdgeCosts, FieldRequest, FlowFieldSolver, FollowOutcome,
    Parallelism, SolveConfig, solver_thread_pool,
};
use crate::graph::{
    DynamicState, EdgeHandle, EdgeSpec, GraphStamp, NodeId, RoadGraph, TopologyEditor, TurnRule,
};
use crate::od_matcher::{
    BuildingHandle, DispatchOutcome, OdConfig, OdMatcher, OdPlan, Residence, ShiftDispatcher,
    Wealth, Workplace,
};
use crate::priced_sinks::{PriceConfig, PricedSink, PricedSinkSolver};
use crate::rng::SplitMix64;
use crate::synth::{SynthCity, class};

/// Storm settings.
#[derive(Clone, Copy, Debug)]
pub struct StormConfig {
    /// Topology / building operations to run.
    pub ops: u32,
    /// Re-freeze and re-solve after this many operations.
    pub refreeze_every: u32,
    /// Handle probes per re-freeze.
    pub probes: u32,
    /// Field walks (edge to sink) per re-freeze.
    pub walks: u32,
    /// Chance of a full city reload per operation, in permille.
    pub reload_permille: u32,
    /// Random seed.
    pub seed: u64,
}

impl Default for StormConfig {
    fn default() -> Self {
        Self {
            ops: 2000,
            refreeze_every: 25,
            probes: 256,
            walks: 32,
            reload_permille: 2,
            seed: 1,
        }
    }
}

/// Storm counters. A run is clean when [`StormReport::is_clean`] holds.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StormReport {
    /// Operations run.
    pub ops: u32,
    /// Edges bulldozed.
    pub removals: u32,
    /// Edges built.
    pub additions: u32,
    /// Edges built into a previously used slot (ABA candidates).
    pub slot_reuses: u32,
    /// In-place road upgrades (`update_edge`, generation kept).
    pub in_place_updates: u32,
    /// Turn bans added.
    pub turn_bans: u32,
    /// `clear_turn_rule` calls with a stale handle.
    pub aba_clear_probes: u32,
    /// Stale `clear_turn_rule` calls that cleared a rule (must be 0).
    pub aba_clear_accepted: u32,
    /// Lazy-sync windows (`mark_dirty` .. batch .. `clear_dirty`).
    pub dirty_windows: u32,
    /// Reads refused inside a dirty window (stamp or freeze checks).
    pub dirty_reads_blocked: u32,
    /// Reads served inside a dirty window (must be 0).
    pub dirty_reads_served: u32,
    /// Edit batches applied.
    pub batches: u32,
    /// Workplaces bulldozed or rebuilt.
    pub building_demolitions: u32,
    /// Residences bulldozed or rebuilt.
    pub residence_churn: u32,
    /// OD re-plans (new plan epoch).
    pub replans: u32,
    /// Dispatches with a table of an older plan that were refused.
    pub stale_plan_refused: u64,
    /// Dispatches with an older plan that were served (must be 0).
    pub stale_plan_accepted: u64,
    /// City reloads.
    pub reloads: u32,
    /// Re-freezes (each followed by a full multi-class solve).
    pub refreezes: u32,
    /// Field lookups with probe handles.
    pub lookups: u64,
    /// Lookups with a stale handle that correctly returned `None`.
    pub stale_rejected: u64,
    /// Lookups that returned data for a stale handle (must be 0).
    pub stale_accepted: u64,
    /// Lookups with a live handle that returned data.
    pub live_accepted: u64,
    /// Lookups of previous-topology fields against the new graph.
    pub old_field_probes: u64,
    /// Previous-topology lookups that returned data (must be 0).
    pub old_field_accepted: u64,
    /// Degraded lookups of previous fields against the edited graph.
    pub degraded_probes: u64,
    /// Degraded lookups that returned a route.
    pub degraded_served: u64,
    /// Degraded answers with a dead edge or an illegal turn (must be 0).
    pub degraded_bad: u64,
    /// Edges that kept their previous turn (hysteresis), summed.
    pub hysteresis_kept: u64,
    /// Priced-sink balancing runs.
    pub priced_runs: u32,
    /// Walks on the priced field that looped or went stale (must be 0).
    pub priced_walk_failures: u64,
    /// Jobs submitted to the async bridge.
    pub async_submits: u32,
    /// Async results served for the live stamp.
    pub async_served: u32,
    /// Async results served for another stamp (must be 0).
    pub async_stale_served: u32,
    /// Async jobs that did not answer within the wait budget.
    pub async_timeouts: u32,
    /// Field walks from live edges.
    pub walks: u64,
    /// Walks that looped or hit a stale edge (must be 0).
    pub walk_failures: u64,
    /// Post-reload route checks.
    pub post_reload_checks: u32,
    /// Sinks re-captured through the external key map after reloads.
    pub sinks_recaptured: u64,
    /// Walks that arrived in the first solve after a reload.
    pub post_reload_arrivals: u64,
    /// Post-reload checks where no walk arrived (must be 0).
    pub post_reload_dead: u32,
    /// OD dispatches.
    pub dispatches: u64,
    /// Dispatches to a demolished building (must be 0).
    pub dispatch_to_dead: u64,
    /// Dispatches from a churned origin (must be 0).
    pub dispatch_wrong_origin: u64,
    /// Dispatches to a split of another wealth level (must be 0).
    pub dispatch_wrong_wealth: u64,
    /// Dispatches refused because the origin was churned.
    pub origin_refused: u64,
    /// Dispatches handed back to vanilla.
    pub dispatch_fallbacks: u64,
    /// Solver or freeze errors (must be 0).
    pub solve_errors: u32,
    /// Panics caught by the `catch_unwind` barrier (must be 0).
    pub panics: u32,
}

impl StormReport {
    /// `true` if no stale handle was accepted and nothing failed.
    #[must_use]
    pub fn is_clean(&self) -> bool {
        self.stale_accepted == 0
            && self.old_field_accepted == 0
            && self.degraded_bad == 0
            && self.aba_clear_accepted == 0
            && self.dirty_reads_served == 0
            && self.stale_plan_accepted == 0
            && self.async_stale_served == 0
            && self.walk_failures == 0
            && self.priced_walk_failures == 0
            && self.post_reload_dead == 0
            && self.dispatch_to_dead == 0
            && self.dispatch_wrong_origin == 0
            && self.dispatch_wrong_wealth == 0
            && self.solve_errors == 0
            && self.panics == 0
    }
}

/// Job of the storm's async bridge.
struct StormJob {
    graph: Arc<RoadGraph>,
    dynamic: DynamicState,
    requests: Arc<Vec<FieldRequest>>,
}

impl Default for StormJob {
    fn default() -> Self {
        Self {
            graph: Arc::new(RoadGraph::default()),
            dynamic: DynamicState::default(),
            requests: Arc::new(Vec::new()),
        }
    }
}

/// Result of the storm's async bridge.
#[derive(Default)]
struct StormOut {
    stamp: GraphStamp,
    settled: u64,
}

/// Cross-tick worker state of the async bridge (lives in the worker).
#[derive(Default)]
struct StormWorker {
    ema: CongestionEma,
    costs: EdgeCosts,
    solver: FlowFieldSolver,
}

fn async_solve(
    job: &StormJob,
    w: &mut StormWorker,
    cancel: &(dyn Fn() -> bool + Sync),
    out: &mut StormOut,
) -> bool {
    if w.ema.update(&job.graph, &job.dynamic).is_err()
        || w.costs
            .compute(
                &job.graph,
                &job.dynamic,
                Some(&w.ema),
                &CostParams::default(),
            )
            .is_err()
        || w.solver
            .solve_all(
                &job.graph,
                &w.costs,
                &job.requests,
                Parallelism::Sequential,
                cancel,
            )
            .is_err()
    {
        return false;
    }
    out.stamp = job.graph.stamp();
    out.settled = w
        .solver
        .fields()
        .iter()
        .map(|f| u64::from(f.stats().settled))
        .sum();
    true
}

struct StormState {
    rng: SplitMix64,
    graph: Arc<RoadGraph>,
    dynamic: DynamicState,
    ema: CongestionEma,
    costs: EdgeCosts,
    solver: FlowFieldSolver,
    mode: Parallelism,
    held: Vec<EdgeHandle>,
    /// City requests with the original handles (their slots are the keys).
    base_requests: Vec<FieldRequest>,
    /// Requests remapped onto the live editor through the external keys.
    requests: Arc<Vec<FieldRequest>>,
    shops: Vec<PricedSink>,
    demand: Vec<u32>,
    priced: PricedSinkSolver,
    plan: OdPlan,
    dispatcher: ShiftDispatcher,
    /// Building generation per building slot (0 = demolished).
    bgen: Vec<u32>,
    bridge: Option<AsyncBridge<StormJob, StormOut>>,
    tick: u64,
    post_reload_pending: bool,
}

fn building_alive(bgen: &[u32], h: BuildingHandle) -> bool {
    bgen.get(h.slot as usize)
        .is_some_and(|&g| g != 0 && g == h.generation)
}

fn pick<T: Copy>(rng: &mut SplitMix64, v: &[T]) -> Option<T> {
    let n = u32::try_from(v.len()).unwrap_or(u32::MAX);
    if n == 0 {
        return None;
    }
    v.get(rng.below(n) as usize).copied()
}

/// Binds every live edge of the city to its city slot as external key.
fn bind_city_keys(ed: &mut TopologyEditor, city: &SynthCity, rebuilt: &[EdgeHandle]) {
    for ((orig, _), &h) in city.editor.live_specs().zip(rebuilt) {
        let _ = ed.bind_external(u64::from(orig.slot), h);
    }
}

/// Runs a bulldoze storm on a copy of `city`.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn bulldoze_storm(city: &SynthCity, cfg: &StormConfig) -> StormReport {
    let mut report = StormReport::default();
    let mut ed = city.editor.clone();
    let originals: Vec<EdgeHandle> = city.editor.live_handles().collect();
    bind_city_keys(&mut ed, city, &originals);
    let Ok(graph) = ed.freeze() else {
        report.solve_errors += 1;
        return report;
    };
    let pool = solver_thread_pool(2, 256 * 1024).ok().map(Arc::new);
    let (solver, mode) = match pool {
        Some(p) => (
            FlowFieldSolver::new(SolveConfig::default()).with_thread_pool(p),
            Parallelism::Parallel,
        ),
        None => (
            FlowFieldSolver::new(SolveConfig::default()),
            Parallelism::Sequential,
        ),
    };
    let mut worker = StormWorker::default();
    let bridge = AsyncBridge::spawn(
        512 * 1024,
        move |job: &StormJob, cancel, out: &mut StormOut| {
            async_solve(job, &mut worker, &|| cancel.is_cancelled(), out)
        },
    )
    .ok();
    let max_bslot = city
        .residences
        .iter()
        .map(|r| r.id.slot)
        .chain(city.workplaces.iter().map(|w| w.id.slot))
        .max()
        .map_or(0, |m| m as usize + 1);
    let base_requests = city.field_requests();
    let mut st = StormState {
        rng: SplitMix64::new(cfg.seed),
        dynamic: DynamicState::for_graph(&graph),
        graph: Arc::new(graph),
        ema: CongestionEma::new(0.3),
        costs: EdgeCosts::default(),
        solver,
        mode,
        held: ed.live_handles().collect(),
        requests: Arc::new(base_requests.clone()),
        base_requests,
        shops: city.shops.clone(),
        demand: Vec::new(),
        priced: PricedSinkSolver::new(),
        plan: OdPlan::default(),
        dispatcher: ShiftDispatcher::new(),
        bgen: vec![1; max_bslot],
        bridge,
        tick: 0,
        post_reload_pending: false,
    };
    replan(city, &mut st);
    refreeze_and_probe(&mut ed, city, &mut st, cfg, &mut report);
    let n = city.grid_n;
    let block = city.config.block_m;

    for op in 0..cfg.ops {
        let step = catch_unwind(AssertUnwindSafe(|| {
            let roll = st.rng.below(1000);
            if roll < cfg.reload_permille {
                reload(&mut ed, city, &mut st, &mut report);
            } else if roll < 300 {
                let slot = st.rng.below(ed.slot_count());
                if let Some(h) = ed.handle_at(slot)
                    && ed.remove_edge(h).is_ok()
                {
                    st.held.push(h);
                    report.removals += 1;
                }
            } else if roll < 340 {
                dirty_window(&mut ed, &mut st, &mut report);
            } else if roll < 640 {
                let (x, y) = (st.rng.below(n), st.rng.below(n));
                let (dx, dy) = [(1i64, 0i64), (-1, 0), (0, 1), (0, -1)][st.rng.below(4) as usize];
                let (nx, ny) = (i64::from(x) + dx, i64::from(y) + dy);
                if (0..i64::from(n)).contains(&nx) && (0..i64::from(n)).contains(&ny) {
                    let a = NodeId(y * n + x);
                    let b = NodeId(u32::try_from(ny * i64::from(n) + nx).unwrap_or(0));
                    if let Ok(h) = ed.add_edge(EdgeSpec::road(a, b, block, 40)) {
                        if h.generation > 1 {
                            report.slot_reuses += 1;
                        }
                        st.held.push(h);
                        report.additions += 1;
                    }
                }
            } else if roll < 760 {
                turn_rule_op(&mut ed, &mut st, &mut report);
            } else {
                building_op(city, &mut st, &mut report);
            }

            if (op + 1) % cfg.refreeze_every.max(1) == 0 {
                refreeze_and_probe(&mut ed, city, &mut st, cfg, &mut report);
            }
            if st.held.len() > 1 << 16 {
                st.held.drain(..1 << 15);
            }
        }));
        if step.is_err() {
            report.panics += 1;
        }
        report.ops += 1;
    }
    if let Some(mut b) = st.bridge.take() {
        b.shutdown();
    }
    report
}

/// Full reload: new `city_gen`, rebuild nodes and edges, re-bind keys.
fn reload(
    ed: &mut TopologyEditor,
    city: &SynthCity,
    st: &mut StormState,
    report: &mut StormReport,
) {
    ed.reload_city();
    let rebuilt: Vec<EdgeHandle> = ed.batch(|b| {
        for p in city.editor.node_positions() {
            let _ = b.add_node(p[0], p[1]);
        }
        city.editor
            .live_specs()
            .map(|(_, spec)| b.add_edge(*spec).unwrap_or(EdgeHandle::INVALID))
            .collect()
    });
    bind_city_keys(ed, city, &rebuilt);
    report.reloads += 1;
    st.post_reload_pending = true;
}

/// Engine bulldoze seen by the hook: mark dirty at once, check that every
/// read is refused, then apply the edits in one batch at the sync point.
fn dirty_window(ed: &mut TopologyEditor, st: &mut StormState, report: &mut StormReport) {
    ed.mark_dirty();
    report.dirty_windows += 1;
    if ed.is_synced_with(&st.graph) {
        report.dirty_reads_served += 1;
    } else {
        report.dirty_reads_blocked += 1;
    }
    if ed.freeze().is_ok() {
        report.dirty_reads_served += 1;
    } else {
        report.dirty_reads_blocked += 1;
    }
    let live = ed.stamp();
    if let Some(b) = st.bridge.as_mut() {
        if b.poll(live).is_some() {
            report.dirty_reads_served += 1;
        } else {
            report.dirty_reads_blocked += 1;
        }
    }
    // The sync point: apply the engine edits as one batch.
    let removals = st.rng.below(3);
    let slots: Vec<u32> = (0..4).map(|_| st.rng.below(ed.slot_count())).collect();
    let upgrade_speed = 30 + u16::try_from(st.rng.below(50)).unwrap_or(0);
    let mut removed = Vec::new();
    let mut upgraded = 0;
    ed.batch(|b| {
        for &slot in slots.iter().take(removals as usize) {
            if let Some(h) = b.handle_at(slot)
                && b.remove_edge(h).is_ok()
            {
                removed.push(h);
            }
        }
        if let Some(&slot) = slots.last()
            && let Some(h) = b.handle_at(slot)
            && let Some(&spec) = b.spec(h)
            && b.update_edge(
                h,
                EdgeSpec {
                    speed_kmh: upgrade_speed,
                    lanes: spec.lanes.max(1).saturating_add(1).min(4),
                    ..spec
                },
            )
            .is_ok()
        {
            upgraded += 1;
        }
    });
    report.removals += u32::try_from(removed.len()).unwrap_or(0);
    report.in_place_updates += upgraded;
    report.batches += 1;
    st.held.extend(removed);
    ed.clear_dirty();
}

fn turn_rule_op(ed: &mut TopologyEditor, st: &mut StormState, report: &mut StormReport) {
    let slot = st.rng.below(st.graph.slot_count());
    let Some(from) = ed.handle_at(slot) else {
        return;
    };
    let turns = st.graph.turns(slot);
    if turns.is_empty() {
        return;
    }
    let t = turns.start + st.rng.below(turns.end - turns.start);
    let Some(to) = st.graph.turn_target(t).and_then(|s| ed.handle_at(s)) else {
        return;
    };
    if ed.turn_kind(from, to).is_some() && ed.set_turn_rule(from, to, TurnRule::Banned).is_ok() {
        report.turn_bans += 1;
    }
    // ABA probe: clearing with a stale handle must never touch a rule.
    if let Some(stale) = pick(&mut st.rng, &st.held)
        && !ed.is_valid(stale)
    {
        report.aba_clear_probes += 1;
        let before = ed.stamp();
        if ed.clear_turn_rule(stale, to) || ed.clear_turn_rule(from, stale) {
            report.aba_clear_accepted += 1;
        }
        if ed.stamp() != before {
            report.aba_clear_accepted += 1;
        }
    }
}

/// Builds the plan from the current building generations.
fn replan(city: &SynthCity, st: &mut StormState) {
    let gen_of = |h: BuildingHandle| st.bgen.get(h.slot as usize).copied().unwrap_or(0);
    let residences: Vec<Residence> = city
        .residences
        .iter()
        .map(|r| {
            let g = gen_of(r.id);
            Residence {
                id: BuildingHandle {
                    generation: g,
                    ..r.id
                },
                workers: if g == 0 { [0; 3] } else { r.workers },
                ..*r
            }
        })
        .collect();
    let workplaces: Vec<Workplace> = city
        .workplaces
        .iter()
        .map(|w| {
            let g = gen_of(w.id);
            Workplace {
                id: BuildingHandle {
                    generation: g,
                    ..w.id
                },
                jobs: if g == 0 { [0; 3] } else { w.jobs },
                ..*w
            }
        })
        .collect();
    OdMatcher::new().solve(
        &residences,
        &workplaces,
        &[],
        &[],
        &[],
        &OdConfig::default(),
        &mut st.plan,
    );
    st.plan.set_stamp(Some(st.graph.stamp()));
    st.dispatcher.begin_shift(&st.plan.morning);
}

/// Workplace or residence churn, dispatches, and occasional re-plans.
fn building_op(city: &SynthCity, st: &mut StormState, report: &mut StormReport) {
    let churn_residence = st.rng.chance(0.5);
    let id = if churn_residence {
        pick(&mut st.rng, &city.residences).map(|r| r.id)
    } else {
        pick(&mut st.rng, &city.workplaces).map(|w| w.id)
    };
    if let Some(id) = id
        && let Some(g) = st.bgen.get_mut(id.slot as usize)
    {
        *g = if st.rng.chance(0.5) {
            0
        } else {
            g.wrapping_add(1).max(1)
        };
        if churn_residence {
            report.residence_churn += 1;
        } else {
            report.building_demolitions += 1;
        }
    }
    if st.rng.chance(0.08) {
        // A new plan: the previous table must be refused from now on.
        let old = st.plan.morning.clone();
        replan(city, st);
        report.replans += 1;
        let row = st.rng.below(old.rows().max(1));
        if let Some(origin) = old.row_owner(row) {
            match st
                .dispatcher
                .dispatch(&old, origin, row, Wealth::W1, |_| true)
            {
                DispatchOutcome::Fallback => report.stale_plan_refused += 1,
                _ => report.stale_plan_accepted += 1,
            }
        }
    }
    let rows = st.plan.morning.rows();
    for _ in 0..16 {
        let row = st.rng.below(rows);
        let Some(r) = city.residences.get(row as usize) else {
            continue;
        };
        let origin = BuildingHandle {
            slot: r.id.slot,
            generation: st.bgen.get(r.id.slot as usize).copied().unwrap_or(0),
        };
        let wealth = Wealth::ALL[st.rng.below(3) as usize];
        let churned = st.plan.morning.row_owner(row) != Some(origin);
        let bgen = &st.bgen;
        let outcome = st
            .dispatcher
            .dispatch(&st.plan.morning, origin, row, wealth, |h| {
                building_alive(bgen, h)
            });
        match outcome {
            DispatchOutcome::Target { target, split } => {
                report.dispatches += 1;
                if !building_alive(bgen, target) {
                    report.dispatch_to_dead += 1;
                }
                if churned {
                    report.dispatch_wrong_origin += 1;
                }
                if st
                    .plan
                    .morning
                    .all()
                    .get(split as usize)
                    .is_none_or(|s| s.wealth != wealth)
                {
                    report.dispatch_wrong_wealth += 1;
                }
            }
            DispatchOutcome::Fallback => {
                report.dispatch_fallbacks += 1;
                if churned {
                    report.origin_refused += 1;
                }
            }
            DispatchOutcome::Exhausted => {}
        }
    }
}

/// Re-maps the city's sinks onto the live editor through the external keys.
fn recapture_sinks(ed: &TopologyEditor, city: &SynthCity, st: &mut StormState) -> u64 {
    let remap = |h: EdgeHandle| {
        ed.edge_for_external(u64::from(h.slot))
            .unwrap_or(EdgeHandle::INVALID)
    };
    let mut live = 0u64;
    let mut requests = st.base_requests.clone();
    for r in &mut requests {
        for s in &mut r.sinks {
            s.edge = remap(s.edge);
            live += u64::from(ed.is_valid(s.edge));
        }
    }
    st.requests = Arc::new(requests);
    st.shops.clear();
    st.shops.extend(city.shops.iter().map(|s| PricedSink {
        edge: remap(s.edge),
        ..*s
    }));
    live
}

#[allow(clippy::too_many_lines)]
fn refreeze_and_probe(
    ed: &mut TopologyEditor,
    city: &SynthCity,
    st: &mut StormState,
    cfg: &StormConfig,
    report: &mut StormReport,
) {
    let mut new_graph = RoadGraph::default();
    if ed.freeze_into(&mut new_graph).is_err() {
        report.solve_errors += 1;
        return;
    }
    let recaptured = recapture_sinks(ed, city, st);
    report.refreezes += 1;

    // Fields of the previous topology: strict lookups must reject every
    // handle; degraded lookups may answer only with a still-legal route.
    for _ in 0..cfg.probes / 4 {
        let Some(h) = pick(&mut st.rng, &st.held) else {
            break;
        };
        let live_h = ed.handle_at(st.rng.below(ed.slot_count().max(1)));
        for f in st.solver.fields() {
            if f.stamp() != new_graph.stamp() {
                report.old_field_probes += 1;
                if f.lookup(&new_graph, h).is_some() {
                    report.old_field_accepted += 1;
                }
            }
            for probe in [Some(h), live_h].into_iter().flatten() {
                report.degraded_probes += 1;
                if let Some(e) = f.lookup_degraded(&new_graph, probe) {
                    report.degraded_served += 1;
                    let next_ok = e.next_edge.is_none_or(|nx| {
                        ed.is_valid(nx) && new_graph.find_turn_for(probe, nx, f.vehicle()).is_some()
                    });
                    if !ed.is_valid(probe) || !next_ok {
                        report.degraded_bad += 1;
                    }
                }
            }
        }
    }

    // The tick pipeline on the new topology: loads, EMA, costs, fields.
    st.graph = Arc::new(new_graph);
    st.dynamic.reset_for(&st.graph);
    for _ in 0..st.graph.slot_count() / 8 {
        let s = st.rng.below(st.graph.slot_count());
        st.dynamic.edge_load[s as usize] = u16::try_from(st.rng.below(30)).unwrap_or(0);
    }
    let params = CostParams::default();
    if st.ema.update(&st.graph, &st.dynamic).is_err()
        || st
            .costs
            .compute(&st.graph, &st.dynamic, Some(&st.ema), &params)
            .is_err()
    {
        report.solve_errors += 1;
        return;
    }
    if st
        .solver
        .solve_all(&st.graph, &st.costs, &st.requests, st.mode, &|| false)
        .is_err()
    {
        report.solve_errors += 1;
        return;
    }
    report.hysteresis_kept += st
        .solver
        .fields()
        .iter()
        .map(|f| u64::from(f.stats().hysteresis_kept))
        .sum::<u64>();

    for k in 0..cfg.probes {
        let h = match pick(&mut st.rng, &st.held) {
            Some(h) if k % 2 == 0 => h,
            _ => {
                let slot = st.rng.below(st.graph.slot_count());
                ed.handle_at(slot)
                    .unwrap_or(EdgeHandle::new(slot, st.rng.next_u32()))
            }
        };
        let valid = ed.is_valid(h);
        for f in st.solver.fields() {
            report.lookups += 1;
            match f.lookup(&st.graph, h) {
                Some(entry) => {
                    if valid {
                        report.live_accepted += 1;
                        if entry.next_edge.is_some_and(|nx| !ed.is_valid(nx)) {
                            report.stale_accepted += 1;
                        }
                    } else {
                        report.stale_accepted += 1;
                    }
                }
                None => {
                    if !valid {
                        report.stale_rejected += 1;
                    }
                }
            }
        }
    }

    let fields = st.solver.fields();
    for k in 0..cfg.walks {
        let slot = st.rng.below(st.graph.slot_count());
        let Some(h) = st.graph.handle_at(slot) else {
            continue;
        };
        let f = &fields[k as usize % fields.len().max(1)];
        report.walks += 1;
        match f.follow(&st.graph, h, st.graph.slot_count()) {
            FollowOutcome::Arrived { .. } | FollowOutcome::Unreachable => {}
            FollowOutcome::Stale | FollowOutcome::StepLimit => report.walk_failures += 1,
        }
    }

    // First solve after a reload: sinks were re-captured through the
    // external keys and live routes must arrive again.
    if st.post_reload_pending {
        st.post_reload_pending = false;
        report.post_reload_checks += 1;
        report.sinks_recaptured += recaptured;
        if let Some(commute) = st.solver.field_for_class(class::COMMUTE) {
            let mut arrived = 0u64;
            for _ in 0..64 {
                let slot = st.rng.below(st.graph.slot_count());
                if let Some(h) = st.graph.handle_at(slot)
                    && let FollowOutcome::Arrived { .. } =
                        commute.follow(&st.graph, h, st.graph.slot_count())
                {
                    arrived += 1;
                }
            }
            report.post_reload_arrivals += arrived;
            if arrived == 0 && recaptured > 0 {
                report.post_reload_dead += 1;
            }
        }
    }

    // Priced shopping sinks on the edited topology.
    st.demand.clear();
    st.demand.resize(st.graph.slot_count() as usize, 0);
    for (d, &c) in st.demand.iter_mut().zip(&city.shopping_demand) {
        *d = c;
    }
    let pcfg = PriceConfig {
        max_iterations: 2,
        ..PriceConfig::default()
    };
    match st.priced.balance(
        &st.graph,
        &st.costs,
        class::SHOPPING,
        crate::graph::ClassMask::CAR,
        &st.shops,
        &st.demand,
        &pcfg,
        &|| false,
    ) {
        Ok(_) => {
            report.priced_runs += 1;
            for _ in 0..8 {
                let slot = st.rng.below(st.graph.slot_count());
                if let Some(h) = st.graph.handle_at(slot) {
                    match st
                        .priced
                        .field()
                        .follow(&st.graph, h, st.graph.slot_count())
                    {
                        FollowOutcome::Arrived { .. } | FollowOutcome::Unreachable => {}
                        _ => report.priced_walk_failures += 1,
                    }
                }
            }
        }
        Err(_) => report.solve_errors += 1,
    }

    // Async bridge: submit this tick and wait (bounded) for its answer.
    st.tick += 1;
    let live = ed.stamp();
    if let Some(b) = st.bridge.as_mut() {
        let job = b.stage();
        job.graph = Arc::clone(&st.graph);
        job.dynamic.copy_from(&st.dynamic);
        job.requests = Arc::clone(&st.requests);
        let ticket = b.submit(st.graph.stamp(), st.tick);
        report.async_submits += 1;
        let start = Instant::now();
        loop {
            if let Some((t, out)) = b.poll(live) {
                if t.stamp != live || out.stamp != live {
                    report.async_stale_served += 1;
                }
                if t == ticket {
                    report.async_served += 1;
                    break;
                }
            }
            if start.elapsed() > Duration::from_secs(2) || !b.is_worker_alive() {
                report.async_timeouts += 1;
                break;
            }
            std::thread::sleep(Duration::from_micros(200));
        }
    }
}
