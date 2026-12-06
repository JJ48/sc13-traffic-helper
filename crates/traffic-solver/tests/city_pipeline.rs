//! End-to-end checks on a synthetic 2 km city: fields, priced sinks, OD
//! assignment, transit de-clumping and both bridge modes.

use std::sync::Arc;
use std::time::{Duration, Instant};

use traffic_solver::bridge::{AsyncBridge, LockstepBridge};
use traffic_solver::flow_field::{
    CongestionEma, CostParams, EdgeCosts, FieldRequest, FlowFieldSolver, FollowOutcome,
    Parallelism, SolveConfig, solver_thread_pool,
};
use traffic_solver::graph::{ClassMask, DynamicState, GraphStamp, RoadGraph};
use traffic_solver::od_matcher::{
    DispatchOutcome, IncrementalOd, OdConfig, OdMatcher, OdPlan, ShiftDispatcher, Wealth,
    WorkplaceKind,
};
use traffic_solver::priced_sinks::{PriceConfig, PricedSinkSolver};
use traffic_solver::synth::{SynthCity, SynthConfig, class};
use traffic_solver::transit::service_street_scenario;

fn city() -> SynthCity {
    SynthCity::generate(SynthConfig::km(2, 2026)).expect("city")
}

fn pool() -> Arc<rayon::ThreadPool> {
    Arc::new(solver_thread_pool(4, 256 * 1024).expect("pool"))
}

fn solver(cfg: SolveConfig) -> FlowFieldSolver {
    FlowFieldSolver::new(cfg).with_thread_pool(pool())
}

fn costs(c: &SynthCity) -> EdgeCosts {
    let mut ema = CongestionEma::new(0.3);
    ema.update(&c.graph, &c.dynamic).unwrap();
    let mut costs = EdgeCosts::default();
    costs
        .compute(&c.graph, &c.dynamic, Some(&ema), &CostParams::default())
        .unwrap();
    costs
}

#[test]
fn every_class_field_routes_almost_every_edge() {
    let c = city();
    let costs = costs(&c);
    let reqs = c.field_requests();
    let mut seq = FlowFieldSolver::new(SolveConfig::default());
    let mut par = solver(SolveConfig::default());
    seq.solve_all(&c.graph, &costs, &reqs, Parallelism::Sequential, &|| false)
        .unwrap();
    par.solve_all(&c.graph, &costs, &reqs, Parallelism::Parallel, &|| false)
        .unwrap();
    for ((a, b), req) in seq.fields().iter().zip(par.fields()).zip(&reqs) {
        assert_eq!(
            a.digest(),
            b.digest(),
            "parallel == sequential for class {}",
            a.class()
        );
        // Only edges open to the vehicle class can be routed.
        let eligible = c
            .graph
            .live_handles()
            .filter(|h| c.graph.class_mask(h.slot).contains(req.vehicle))
            .count();
        let reach = a.stats().settled as usize;
        assert!(
            reach * 100 >= eligible * 95,
            "class {} reaches {reach}/{eligible}",
            a.class()
        );
    }
    let commute = seq.field_for_class(class::COMMUTE).unwrap();
    for h in c.graph.live_handles().step_by(97) {
        match commute.follow(&c.graph, h, c.graph.slot_count()) {
            FollowOutcome::Arrived { edge, .. } => {
                assert!(
                    c.workplaces.iter().any(|w| w.edge == edge),
                    "arrives at a workplace"
                );
            }
            FollowOutcome::Unreachable => {}
            other => panic!("bad walk {other:?}"),
        }
    }
    // Trucks never get routed through a truck-banned turn.
    let freight = seq.field_for_class(class::FREIGHT).unwrap();
    for h in c.graph.live_handles() {
        if let Some(e) = freight.lookup(&c.graph, h)
            && let Some(nt) = e.next_turn
        {
            let t = c.graph.turns(h.slot).start + u32::from(nt);
            assert!(c.graph.turn_mask(t).contains(ClassMask::TRUCK));
        }
    }
}

#[test]
fn hysteresis_reduces_route_flapping_between_ticks() {
    let c = city();
    let reqs: Vec<FieldRequest> = c.field_requests().into_iter().take(2).collect();
    let mut flap_with = 0u64;
    let mut flap_without = 0u64;
    for (permille, flaps) in [(80, &mut flap_with), (0, &mut flap_without)] {
        let mut solver = solver(SolveConfig {
            hysteresis_permille: permille,
            ..SolveConfig::default()
        });
        let mut dynamic = c.dynamic.clone();
        let mut costs = EdgeCosts::default();
        let mut prev: Option<Vec<u8>> = None;
        for tick in 0..6u32 {
            // Small load noise every tick.
            for (i, l) in dynamic.edge_load.iter_mut().enumerate() {
                let wobble =
                    u16::try_from((i as u64 * 2654435761 + u64::from(tick) * 97) % 3).unwrap();
                *l = l.saturating_add(wobble).saturating_sub(1);
            }
            costs
                .compute(&c.graph, &dynamic, None, &CostParams::default())
                .unwrap();
            solver
                .solve_all(&c.graph, &costs, &reqs, Parallelism::Parallel, &|| false)
                .unwrap();
            let f = &solver.fields()[0];
            let turns: Vec<u8> = (0..c.graph.slot_count())
                .map(|s| f.raw_next_turn(s))
                .collect();
            if let Some(p) = &prev {
                *flaps += p.iter().zip(&turns).filter(|(a, b)| a != b).count() as u64;
            }
            prev = Some(turns);
        }
    }
    assert!(
        flap_with < flap_without,
        "hysteresis {flap_with} vs none {flap_without}"
    );
}

#[test]
fn priced_shopping_sinks_cut_overload() {
    let c = city();
    let costs = costs(&c);
    let mut solver = PricedSinkSolver::new();
    let r = solver
        .balance(
            &c.graph,
            &costs,
            class::SHOPPING,
            ClassMask::CAR,
            &c.shops,
            &c.shopping_demand,
            &PriceConfig::default(),
            &|| false,
        )
        .unwrap();
    assert!(
        r.initial_max_load > r.target_load * 1.5,
        "nearest-shop herding exists: {r:?}"
    );
    assert!(
        r.final_overflow * 2 < r.initial_overflow,
        "overflow at least halved: {r:?}"
    );
    assert!(r.final_max_load < r.initial_max_load, "{r:?}");
    let warm = solver
        .balance(
            &c.graph,
            &costs,
            class::SHOPPING,
            ClassMask::CAR,
            &c.shops,
            &c.shopping_demand,
            &PriceConfig::default(),
            &|| false,
        )
        .unwrap();
    assert!(
        warm.final_overflow <= r.final_overflow + r.final_overflow / 10,
        "warm start: {warm:?} vs {r:?}"
    );
}

#[test]
fn od_plan_prioritises_education_and_conserves_counts() {
    let c = city();
    let mut plan = OdPlan::default();
    OdMatcher::new().solve(
        &c.residences,
        &c.workplaces,
        &c.schools,
        &c.freight_sources,
        &c.freight_sinks,
        &OdConfig::default(),
        &mut plan,
    );
    let s = plan.stats;
    assert_eq!(
        s.workers_matched + s.unmatched_by_wealth.iter().sum::<u64>(),
        s.workers_total
    );
    assert_eq!(plan.morning.total_quota(), s.workers_matched);
    assert_eq!(plan.evening.total_quota(), s.workers_matched);
    assert!(s.workers_matched * 100 >= s.jobs_total * 95, "{s:?}");
    // Educated workers fill nearly all educated jobs.
    assert!(
        s.educated_jobs_by_educated * 100 >= s.educated_jobs_total * 95,
        "{s:?}"
    );
    // Per-building caps hold.
    for (i, r) in (0u32..).zip(&c.residences) {
        let sent: u64 = plan
            .morning
            .splits_for(i)
            .iter()
            .map(|x| u64::from(x.quota))
            .sum();
        assert!(sent <= r.workers.iter().map(|&w| u64::from(w)).sum::<u64>());
    }
    for (j, w) in (0u32..).zip(&c.workplaces) {
        let got: u64 = plan
            .evening
            .splits_for(j)
            .iter()
            .map(|x| u64::from(x.quota))
            .sum();
        assert!(got <= w.jobs.iter().map(|&x| u64::from(x)).sum::<u64>());
    }
    // Nuclear plants are staffed only by educated houses.
    for (j, w) in (0u32..).zip(&c.workplaces) {
        if w.kind == WorkplaceKind::NuclearPlant {
            for split in plan.evening.splits_for(j) {
                let r = &c.residences[split.target_index as usize];
                assert!(
                    r.education >= OdConfig::default().educated_threshold,
                    "{r:?}"
                );
            }
        }
    }
    let multi = (0..plan.morning.rows())
        .filter(|&i| plan.morning.splits_for(i).len() > 1)
        .count();
    assert!(
        multi * 4 > c.residences.len(),
        "many-to-many splits: {multi}"
    );
    assert!(s.students_matched > 0 && s.freight_matched > 0);

    // A full shift dispatches exactly the planned quota.
    let mut d = ShiftDispatcher::new();
    d.begin_shift(&plan.morning);
    let mut sent = 0u64;
    for (row, r) in (0..plan.morning.rows()).zip(&c.residences) {
        for wealth in Wealth::ALL {
            while let DispatchOutcome::Target { split, .. } =
                d.dispatch(&plan.morning, r.id, row, wealth, |_| true)
            {
                assert_eq!(plan.morning.all()[split as usize].wealth, wealth);
                sent += 1;
            }
        }
    }
    assert_eq!(sent, s.workers_matched);
}

#[test]
fn service_reservations_remove_clumps_and_ping_pong() {
    for seed in [1, 2, 3] {
        let naive = service_street_scenario(false, seed, 500);
        let fixed = service_street_scenario(true, seed, 500);
        assert!(naive.clumps > 0 && naive.ping_pongs > 0, "{naive:?}");
        assert_eq!((fixed.clumps, fixed.ping_pongs), (0, 0), "{fixed:?}");
    }
}

struct Job {
    graph: Arc<RoadGraph>,
    dynamic: DynamicState,
    requests: Arc<Vec<FieldRequest>>,
}

impl Default for Job {
    fn default() -> Self {
        Self {
            graph: Arc::new(RoadGraph::default()),
            dynamic: DynamicState::default(),
            requests: Arc::new(Vec::new()),
        }
    }
}

/// Cross-tick solver state (hysteresis). Owned by the worker closure, never
/// by recycled result buffers, so lockstep output cannot depend on timing.
struct WorkerState {
    costs: EdgeCosts,
    solver: FlowFieldSolver,
}

impl Default for WorkerState {
    fn default() -> Self {
        Self {
            costs: EdgeCosts::default(),
            solver: solver(SolveConfig::default()),
        }
    }
}

#[derive(Default)]
struct Out {
    digests: Vec<u64>,
}

fn solve_job(
    job: &Job,
    st: &mut WorkerState,
    out: &mut Out,
    cancel: &(dyn Fn() -> bool + Sync),
) -> bool {
    if st
        .costs
        .compute(&job.graph, &job.dynamic, None, &CostParams::default())
        .is_err()
    {
        return false;
    }
    if st
        .solver
        .solve_all(
            &job.graph,
            &st.costs,
            &job.requests,
            Parallelism::Parallel,
            cancel,
        )
        .is_err()
    {
        return false;
    }
    out.digests.clear();
    out.digests
        .extend(st.solver.fields().iter().map(|f| f.digest()));
    true
}

#[test]
fn lockstep_bridge_is_deterministic_with_real_solves() {
    let c = city();
    let graph = Arc::new(c.graph.clone());
    let requests = Arc::new(c.field_requests());
    let run = || {
        let mut st = WorkerState::default();
        let mut b: LockstepBridge<Job, Out> =
            LockstepBridge::spawn(2, 512 * 1024, move |job: &Job, out: &mut Out| {
                assert!(solve_job(job, &mut st, out, &|| false));
            })
            .unwrap();
        let mut seen = Vec::new();
        let mut dynamic = c.dynamic.clone();
        for tick in 0..8u64 {
            b.consume(tick, |e, r| seen.push((e, r.digests.clone())))
                .unwrap();
            for (i, l) in dynamic.edge_load.iter_mut().enumerate() {
                *l = u16::try_from((i as u64 + tick * 13) % 17).unwrap();
            }
            b.submit(tick, |job| {
                job.graph = Arc::clone(&graph);
                job.dynamic.copy_from(&dynamic);
                job.requests = Arc::clone(&requests);
            })
            .unwrap();
        }
        seen
    };
    let a = run();
    let b = run();
    assert_eq!(a.len(), 6);
    assert_eq!(a, b);
    // Same as solving the ticks synchronously with one persistent state.
    let mut st = WorkerState::default();
    let mut out = Out::default();
    let mut dynamic = c.dynamic.clone();
    for (tick, (applied_tick, digests)) in (0..6u64).zip(&a) {
        for (i, l) in dynamic.edge_load.iter_mut().enumerate() {
            *l = u16::try_from((i as u64 + tick * 13) % 17).unwrap();
        }
        let job = Job {
            graph: Arc::clone(&graph),
            dynamic: dynamic.clone(),
            requests: Arc::clone(&requests),
        };
        assert!(solve_job(&job, &mut st, &mut out, &|| false));
        assert_eq!(*applied_tick, tick);
        assert_eq!(digests, &out.digests, "tick {tick}");
    }
}

#[test]
fn async_bridge_serves_only_current_topology() {
    let c = city();
    let graph = Arc::new(c.graph.clone());
    let requests = Arc::new(c.field_requests());
    let mut st = WorkerState::default();
    let mut b: AsyncBridge<Job, Out> =
        AsyncBridge::spawn(512 * 1024, move |job: &Job, cancel, out: &mut Out| {
            solve_job(job, &mut st, out, &|| cancel.is_cancelled())
        })
        .unwrap();
    let stamp = graph.stamp();
    let job = b.stage();
    job.graph = Arc::clone(&graph);
    job.dynamic.copy_from(&c.dynamic);
    job.requests = Arc::clone(&requests);
    let ticket = b.submit(stamp, 1);
    let start = Instant::now();
    loop {
        if let Some((t, out)) = b.poll(stamp) {
            assert_eq!(t, ticket);
            assert_eq!(out.digests.len(), requests.len());
            break;
        }
        assert!(start.elapsed() < Duration::from_secs(20), "no result");
        std::thread::sleep(Duration::from_millis(1));
    }
    let next = GraphStamp {
        topology_rev: stamp.topology_rev + 1,
        ..stamp
    };
    b.notify_topology(next);
    assert!(
        b.poll(next).is_none(),
        "results for an old topology are never served"
    );
}

#[test]
fn incremental_od_delta_keeps_unrelated_commutes_and_matches_full_rules() {
    let c = city();
    let mut od = IncrementalOd::new(OdConfig::default());
    od.rebuild(
        &c.residences,
        &c.workplaces,
        &c.schools,
        &c.freight_sources,
        &c.freight_sinks,
    );
    od.verify().unwrap();
    let before = od.plan().clone();

    // Five rounds of 50 mixed edits (build, upgrade, downgrade, demolish).
    let mut total = traffic_solver::od_matcher::DeltaReport::default();
    for round in 0..5u64 {
        let delta = c.od_delta(50, 100 + round);
        let mut twin = od.clone();
        let rep = od.apply_delta(&delta, &|| false).unwrap();
        od.verify().unwrap();
        // Deterministic: the same delta on the same state gives the same plan.
        twin.apply_delta(&delta, &|| false).unwrap();
        assert_eq!(twin.plan().morning.all(), od.plan().morning.all());
        assert_eq!(twin.plan().freight.all(), od.plan().freight.all());
        assert_eq!(twin.plan().stats, od.plan().stats);
        total.demolished += rep.demolished;
        total.built += rep.built;
        total.upgraded += rep.upgraded;
        total.downgraded += rep.downgraded;
        total.matched_quota += rep.matched_quota;
        total.trimmed_quota += rep.trimmed_quota;
        if round == 0 {
            // Zero churn: splits between untouched buildings keep their row,
            // target index and (at least) their quota.
            for table in [
                (&before.morning, &od.plan().morning),
                (&before.school_morning, &od.plan().school_morning),
                (&before.freight, &od.plan().freight),
            ] {
                let (old, new) = table;
                for r in 0..old.rows() {
                    let owner = old.row_owner(r).unwrap();
                    if delta.touches(owner) {
                        continue;
                    }
                    assert_eq!(new.row_owner(r), Some(owner));
                    for s in old.splits_for(r) {
                        if delta.touches(s.target) {
                            continue;
                        }
                        let now = new
                            .splits_for(r)
                            .iter()
                            .find(|x| x.target == s.target && x.wealth == s.wealth)
                            .map_or(0, |x| x.quota);
                        assert!(now >= s.quota, "row {r}: {s:?} -> {now}");
                    }
                }
            }
        }
    }
    assert!(total.demolished > 0 && total.built > 0, "{total:?}");
    assert!(total.upgraded > 0 && total.downgraded > 0, "{total:?}");
    assert!(
        total.matched_quota > 0 && total.trimmed_quota > 0,
        "{total:?}"
    );
    let s = od.plan().stats;
    assert!(
        s.educated_jobs_by_educated * 100 >= s.educated_jobs_total * 90,
        "{s:?}"
    );

    // The incremental plan stays close to a full re-solve of the same city.
    let mut full = OdPlan::default();
    OdMatcher::new().solve(
        od.residences(),
        od.workplaces(),
        od.schools(),
        od.freight_sources(),
        od.freight_sinks(),
        &OdConfig::default(),
        &mut full,
    );
    let f = full.stats;
    assert!(
        s.workers_matched * 100 >= f.workers_matched * 97,
        "{s:?} vs {f:?}"
    );
    assert!(
        s.students_matched * 100 >= f.students_matched * 97,
        "{s:?} vs {f:?}"
    );
}
