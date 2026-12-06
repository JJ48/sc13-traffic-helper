//! Synthetic city stress benchmark.
//!
//! Run with `cargo run --release --example bench_cities`.
//!
//! For 2, 4, 6 and 8 km synthetic cities (1x1 to 4x4 vanilla tiles) it
//! reports: flow-field latency (single-threaded vs. parallel), priced-sink
//! balancing, OD matching (full solve and incremental delta-matching of 50
//! mixed building edits), solver buffer memory (accounted and allocator
//! peak), a bulldoze-storm fuzz run, service de-clumping and bridge
//! determinism.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use traffic_solver::bridge::{AsyncBridge, LockstepBridge};
use traffic_solver::flow_field::{
    CongestionEma, CostParams, EdgeCosts, FieldRequest, FieldWorkspace, FlowField, FlowFieldSolver,
    Parallelism, SolveConfig, solve_field, solver_thread_pool,
};
use traffic_solver::graph::{ClassMask, DynamicState, RoadGraph};
use traffic_solver::od_matcher::{
    IncrementalOd, OdConfig, OdDelta, OdMatcher, OdPlan, SplitTable, WorkplaceKind,
};
use traffic_solver::priced_sinks::{PriceConfig, PricedSinkSolver};
use traffic_solver::stress::{StormConfig, bulldoze_storm};
use traffic_solver::synth::{SynthCity, SynthConfig, class};
use traffic_solver::transit::service_street_scenario;
use traffic_solver::util::bytes_to_mib;

// ---------------------------------------------------------------------------
// Counting allocator: current bytes, peak bytes and allocation calls.

struct CountingAlloc;

static CURRENT: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);
static CALLS: AtomicUsize = AtomicUsize::new(0);

fn track_add(n: usize) {
    let now = CURRENT.fetch_add(n, Ordering::Relaxed) + n;
    PEAK.fetch_max(now, Ordering::Relaxed);
    CALLS.fetch_add(1, Ordering::Relaxed);
}

// SAFETY: every call is forwarded to `System` with the caller's arguments;
// the counters are only bookkeeping.
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: same contract as `GlobalAlloc::alloc`.
        let p = unsafe { System.alloc(layout) };
        if !p.is_null() {
            track_add(layout.size());
        }
        p
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        // SAFETY: same contract as `GlobalAlloc::alloc_zeroed`.
        let p = unsafe { System.alloc_zeroed(layout) };
        if !p.is_null() {
            track_add(layout.size());
        }
        p
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: `ptr` was allocated by `System` with `layout`.
        unsafe { System.dealloc(ptr, layout) };
        CURRENT.fetch_sub(layout.size(), Ordering::Relaxed);
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        // SAFETY: same contract as `GlobalAlloc::realloc`.
        let p = unsafe { System.realloc(ptr, layout, new_size) };
        if !p.is_null() {
            if new_size >= layout.size() {
                track_add(new_size - layout.size());
            } else {
                CURRENT.fetch_sub(layout.size() - new_size, Ordering::Relaxed);
                CALLS.fetch_add(1, Ordering::Relaxed);
            }
        }
        p
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn reset_peak() -> usize {
    let now = CURRENT.load(Ordering::Relaxed);
    PEAK.store(now, Ordering::Relaxed);
    now
}

// ---------------------------------------------------------------------------

fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1e3
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

fn time_n(n: usize, mut f: impl FnMut()) -> f64 {
    median(
        (0..n)
            .map(|_| {
                let t = Instant::now();
                f();
                ms(t.elapsed())
            })
            .collect(),
    )
}

fn pct(a: u64, b: u64) -> f64 {
    if b == 0 {
        100.0
    } else {
        a as f64 * 100.0 / b as f64
    }
}

struct CityRow {
    km: u32,
    edges: u32,
    turns: u32,
    residences: usize,
    workplaces: usize,
    nuclear: usize,
    high_tech: usize,
    shops: usize,
    schools: usize,
    gen_ms: f64,
}

struct FieldRow {
    km: u32,
    classes: usize,
    costs_ms: f64,
    seq_total_ms: f64,
    field_mean_ms: f64,
    field_max_ms: f64,
    par_total_ms: f64,
    allocs_per_tick: usize,
}

struct PriceRow {
    km: u32,
    shops: usize,
    load_factor: f32,
    max_before: f32,
    max_after: f32,
    overflow_before: u64,
    overflow_after: u64,
    rounds: u32,
    cold_ms: f64,
    warm_ms: f64,
    warm_overflow: u64,
}

struct OdRow {
    km: u32,
    workers: u64,
    matched_pct: f64,
    educated_jobs: u64,
    educated_by_educated_pct: f64,
    splits_per_res: f64,
    multi_split_pct: f64,
    students_pct: f64,
    freight_pct: f64,
    solve_ms: f64,
}

struct DeltaRow {
    km: u32,
    edits: usize,
    report: traffic_solver::od_matcher::DeltaReport,
    delta_ms: f64,
    full_ms: f64,
    unrelated: u64,
    moved_incremental: u64,
    moved_full: u64,
}

struct MemRow {
    km: u32,
    accounted_mib: f64,
    incremental_mib: f64,
    peak_mib: f64,
}

/// Counts the splits between two buildings untouched by `delta` in `old`,
/// and how many of them `new` moved or reduced (rows are stable).
fn churn(old: &SplitTable, new: &SplitTable, delta: &OdDelta) -> (u64, u64) {
    let (mut unrelated, mut moved) = (0, 0);
    for r in 0..old.rows() {
        let Some(owner) = old.row_owner(r) else {
            continue;
        };
        if delta.touches(owner) {
            continue;
        }
        for s in old.splits_for(r) {
            if delta.touches(s.target) {
                continue;
            }
            unrelated += 1;
            let now = new
                .splits_for(r)
                .iter()
                .find(|x| x.target == s.target && x.wealth == s.wealth)
                .map_or(0, |x| x.quota);
            if new.row_owner(r) != Some(owner) || now < s.quota {
                moved += 1;
            }
        }
    }
    (unrelated, moved)
}

struct StormRow {
    km: u32,
    report: traffic_solver::stress::StormReport,
    run_ms: f64,
}

fn main() {
    let threads = std::thread::available_parallelism().map_or(4, std::num::NonZeroUsize::get);
    let pool = Arc::new(solver_thread_pool(threads, 256 * 1024).expect("solver pool"));
    println!("# sc13-overhaul traffic-solver synthetic city benchmark\n");
    println!(
        "Host: {} {} | solver threads: {threads} (256 KiB stacks) | profile: {}\n",
        std::env::consts::OS,
        std::env::consts::ARCH,
        if cfg!(debug_assertions) {
            "debug"
        } else {
            "release"
        }
    );

    let mut cities = Vec::new();
    let mut fields = Vec::new();
    let mut prices = Vec::new();
    let mut ods = Vec::new();
    let mut deltas = Vec::new();
    let mut mems = Vec::new();
    let mut storms = Vec::new();

    for (km, reps) in [(2u32, 40usize), (4, 20), (6, 12), (8, 8)] {
        eprintln!("[bench] {km} km city ...");
        let t = Instant::now();
        let city = SynthCity::generate(SynthConfig::km(km, 2026)).expect("city");
        let gen_ms = ms(t.elapsed());
        let count = |k: WorkplaceKind| city.workplaces.iter().filter(|w| w.kind == k).count();
        cities.push(CityRow {
            km,
            edges: city.graph.live_edge_count(),
            turns: city.graph.turn_count(),
            residences: city.residences.len(),
            workplaces: city.workplaces.len(),
            nuclear: count(WorkplaceKind::NuclearPlant),
            high_tech: count(WorkplaceKind::HighTech),
            shops: city.shops.len(),
            schools: city.schools.len(),
            gen_ms,
        });

        let baseline = reset_peak();
        let mut accounted = city.graph.heap_bytes() + city.dynamic.heap_bytes();

        // Per-tick dynamic copy + EMA + edge costs.
        let mut tick_dyn = DynamicState::default();
        let mut ema = CongestionEma::new(0.3);
        let mut costs = EdgeCosts::default();
        let params = CostParams::default();
        let costs_ms = time_n(reps, || {
            tick_dyn.copy_from(&city.dynamic);
            ema.update(&city.graph, &tick_dyn).expect("ema");
            costs
                .compute(&city.graph, &tick_dyn, Some(&ema), &params)
                .expect("costs");
        });
        accounted += tick_dyn.heap_bytes() + ema.heap_bytes() + costs.heap_bytes();

        // Flow fields.
        let requests = city.field_requests();
        let cfg = SolveConfig::default();
        let never = || false;
        let mut seq = FlowFieldSolver::new(cfg);
        for _ in 0..2 {
            seq.solve_all(
                &city.graph,
                &costs,
                &requests,
                Parallelism::Sequential,
                &never,
            )
            .expect("solve");
        }
        let calls_before = CALLS.load(Ordering::Relaxed);
        seq.solve_all(
            &city.graph,
            &costs,
            &requests,
            Parallelism::Sequential,
            &never,
        )
        .expect("solve");
        let allocs_per_tick = CALLS.load(Ordering::Relaxed) - calls_before;
        let seq_total_ms = time_n(reps, || {
            seq.solve_all(
                &city.graph,
                &costs,
                &requests,
                Parallelism::Sequential,
                &never,
            )
            .expect("solve");
        });
        let mut per_field = Vec::new();
        let mut ws = FieldWorkspace::default();
        let mut out = FlowField::default();
        for req in &requests {
            per_field.push(time_n(reps, || {
                solve_field(
                    &city.graph,
                    &costs,
                    req,
                    &cfg,
                    None,
                    &mut ws,
                    &mut out,
                    &never,
                )
                .expect("solve");
            }));
        }
        let mut par = FlowFieldSolver::new(cfg).with_thread_pool(Arc::clone(&pool));
        for _ in 0..2 {
            par.solve_all(
                &city.graph,
                &costs,
                &requests,
                Parallelism::Parallel,
                &never,
            )
            .expect("solve");
        }
        let par_total_ms = time_n(reps, || {
            par.solve_all(
                &city.graph,
                &costs,
                &requests,
                Parallelism::Parallel,
                &never,
            )
            .expect("solve");
        });
        for (a, b) in seq.fields().iter().zip(par.fields()) {
            assert_eq!(
                a.digest(),
                b.digest(),
                "parallel and sequential fields differ"
            );
        }
        accounted += par.heap_bytes();
        fields.push(FieldRow {
            km,
            classes: requests.len(),
            costs_ms,
            seq_total_ms,
            field_mean_ms: per_field.iter().sum::<f64>() / per_field.len() as f64,
            field_max_ms: per_field.iter().copied().fold(0.0, f64::max),
            par_total_ms,
            allocs_per_tick,
        });

        // Priced sinks (shopping).
        let pcfg = PriceConfig::default();
        // Cold: a fresh solver (no carried prices), median of 5.
        let mut priced = PricedSinkSolver::new();
        let mut cold = None;
        let mut cold_times = Vec::new();
        for _ in 0..5 {
            priced = PricedSinkSolver::new();
            let t = Instant::now();
            cold = Some(
                priced
                    .balance(
                        &city.graph,
                        &costs,
                        class::SHOPPING,
                        ClassMask::CAR,
                        &city.shops,
                        &city.shopping_demand,
                        &pcfg,
                        &|| false,
                    )
                    .expect("balance"),
            );
            cold_times.push(ms(t.elapsed()));
        }
        let cold = cold.expect("at least one run");
        let cold_ms = median(cold_times);
        // Steady state: 5 more ticks with only 3 auction rounds each.
        let warm_cfg = PriceConfig {
            max_iterations: 3,
            ..pcfg
        };
        let mut warm = cold;
        let mut warm_times = Vec::new();
        for _ in 0..5 {
            let t = Instant::now();
            warm = priced
                .balance(
                    &city.graph,
                    &costs,
                    class::SHOPPING,
                    ClassMask::CAR,
                    &city.shops,
                    &city.shopping_demand,
                    &warm_cfg,
                    &|| false,
                )
                .expect("balance");
            warm_times.push(ms(t.elapsed()));
        }
        let warm_ms = median(warm_times);
        accounted += priced.heap_bytes();
        prices.push(PriceRow {
            km,
            shops: city.shops.len(),
            load_factor: cold.total_demand as f32 / cold.total_capacity.max(1) as f32,
            max_before: cold.initial_max_load,
            max_after: cold.final_max_load,
            overflow_before: cold.initial_overflow,
            overflow_after: cold.final_overflow,
            rounds: cold.iterations - 1,
            cold_ms,
            warm_ms,
            warm_overflow: warm.final_overflow,
        });

        // OD matching.
        let mut matcher = OdMatcher::new();
        let mut plan = OdPlan::default();
        let od_cfg = OdConfig::default();
        let solve_od = |matcher: &mut OdMatcher, plan: &mut OdPlan| {
            matcher.solve(
                &city.residences,
                &city.workplaces,
                &city.schools,
                &city.freight_sources,
                &city.freight_sinks,
                &od_cfg,
                plan,
            );
        };
        solve_od(&mut matcher, &mut plan);
        let od_ms = time_n(reps.min(10), || solve_od(&mut matcher, &mut plan));
        accounted += matcher.heap_bytes() + plan.heap_bytes();
        let s = plan.stats;
        let rows = plan.morning.rows();
        let with_any = (0..rows)
            .filter(|&i| !plan.morning.splits_for(i).is_empty())
            .count();
        let multi = (0..rows)
            .filter(|&i| plan.morning.splits_for(i).len() > 1)
            .count();
        ods.push(OdRow {
            km,
            workers: s.workers_total,
            matched_pct: pct(s.workers_matched, s.workers_total),
            educated_jobs: s.educated_jobs_total,
            educated_by_educated_pct: pct(s.educated_jobs_by_educated, s.educated_jobs_total),
            splits_per_res: plan.morning.all().len() as f64 / with_any.max(1) as f64,
            multi_split_pct: multi as f64 * 100.0 / with_any.max(1) as f64,
            students_pct: pct(s.students_matched, s.students_total),
            freight_pct: pct(s.freight_matched, s.freight_total),
            solve_ms: od_ms,
        });

        // Incremental OD: 50 mixed building edits on the solved city.
        let mut inc = IncrementalOd::new(od_cfg);
        inc.rebuild(
            &city.residences,
            &city.workplaces,
            &city.schools,
            &city.freight_sources,
            &city.freight_sinks,
        );
        inc.verify().expect("incremental plan");
        let delta = city.od_delta(50, u64::from(km));
        let mut delta_times = Vec::new();
        let mut updated = inc.clone();
        let mut report = None;
        for _ in 0..reps {
            updated = inc.clone();
            let t = Instant::now();
            report = Some(updated.apply_delta(&delta, &|| false).expect("delta"));
            delta_times.push(ms(t.elapsed()));
        }
        updated.verify().expect("updated plan");
        let mut full = OdPlan::default();
        let full_ms = time_n(reps.min(10), || {
            matcher.solve(
                updated.residences(),
                updated.workplaces(),
                updated.schools(),
                updated.freight_sources(),
                updated.freight_sinks(),
                &od_cfg,
                &mut full,
            );
        });
        let (unrelated, moved_incremental) =
            churn(&inc.plan().morning, &updated.plan().morning, &delta);
        let (_, moved_full) = churn(&inc.plan().morning, &full.morning, &delta);
        deltas.push(DeltaRow {
            km,
            edits: delta.len(),
            report: report.expect("at least one run"),
            delta_ms: median(delta_times),
            full_ms,
            unrelated,
            moved_incremental,
            moved_full,
        });

        let peak = PEAK.load(Ordering::Relaxed).saturating_sub(baseline);
        mems.push(MemRow {
            km,
            accounted_mib: bytes_to_mib(accounted),
            incremental_mib: bytes_to_mib(updated.heap_bytes()),
            peak_mib: bytes_to_mib(peak as u64),
        });
        drop((seq, par, priced, matcher, plan, inc, updated, full));

        // Bulldoze storm.
        eprintln!("[bench] {km} km bulldoze storm ...");
        let ops = match km {
            2 => 6000,
            4 => 4000,
            6 => 2500,
            _ => 1500,
        };
        let storm_cfg = StormConfig {
            ops,
            refreeze_every: 50,
            probes: 512,
            walks: 64,
            reload_permille: 2,
            seed: u64::from(km),
        };
        let t = Instant::now();
        let report = bulldoze_storm(&city, &storm_cfg);
        storms.push(StormRow {
            km,
            report,
            run_ms: ms(t.elapsed()),
        });
    }

    println!("## Synthetic cities\n");
    println!(
        "| City | Directed edges | Legal turns | Residences | Workplaces | Nuclear | High-tech | Shops | Schools | Generate (ms) |"
    );
    println!("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|");
    for c in &cities {
        println!(
            "| {} km | {} | {} | {} | {} | {} | {} | {} | {} | {:.1} |",
            c.km,
            c.edges,
            c.turns,
            c.residences,
            c.workplaces,
            c.nuclear,
            c.high_tech,
            c.shops,
            c.schools,
            c.gen_ms
        );
    }

    println!(
        "\n## Flow fields ({} resource classes, median ms)\n",
        fields.first().map_or(0, |f| f.classes)
    );
    println!(
        "| City | Tick costs + EMA | Per field (mean) | Per field (max) | All classes, 1 thread | All classes, {threads} threads | Speedup | Allocations / tick (steady) |"
    );
    println!("|---|---:|---:|---:|---:|---:|---:|---:|");
    for f in &fields {
        println!(
            "| {} km | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} | {:.2}x | {} |",
            f.km,
            f.costs_ms,
            f.field_mean_ms,
            f.field_max_ms,
            f.seq_total_ms,
            f.par_total_ms,
            f.seq_total_ms / f.par_total_ms,
            f.allocs_per_tick
        );
    }

    println!("\n## Priced sinks (shopping)\n");
    println!(
        "Cold = first call, 12 auction rounds. Warm = 5 later ticks with 3 rounds each (prices carried over).\n"
    );
    println!(
        "| City | Shops | Demand / capacity | Max basin load before -> after | Overflow agents before -> after (cold) | Rounds | Cold (ms) | Warm tick (ms) | Overflow after 5 warm ticks |"
    );
    println!("|---|---:|---:|---:|---:|---:|---:|---:|---:|");
    for p in &prices {
        println!(
            "| {} km | {} | {:.2} | {:.2} -> {:.2} | {} -> {} ({:.0}% less) | {} | {:.2} | {:.2} | {} |",
            p.km,
            p.shops,
            p.load_factor,
            p.max_before,
            p.max_after,
            p.overflow_before,
            p.overflow_after,
            100.0 - pct(p.overflow_after, p.overflow_before),
            p.rounds,
            p.cold_ms,
            p.warm_ms,
            p.warm_overflow
        );
    }

    println!("\n## OD assignment (Wealth x Education)\n");
    println!(
        "| City | Workers | Matched | Educated jobs | Filled by educated | Splits / house | Houses with 2+ splits | Students matched | Freight matched | Solve (ms) |"
    );
    println!("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|");
    for o in &ods {
        println!(
            "| {} km | {} | {:.1}% | {} | {:.1}% | {:.2} | {:.1}% | {:.1}% | {:.1}% | {:.2} |",
            o.km,
            o.workers,
            o.matched_pct,
            o.educated_jobs,
            o.educated_by_educated_pct,
            o.splits_per_res,
            o.multi_split_pct,
            o.students_pct,
            o.freight_pct,
            o.solve_ms
        );
    }

    println!("\n### Incremental OD delta-matching (50 mixed edits)\n");
    println!(
        "Edits from `SynthCity::od_delta`: demolitions, density upgrades and downgrades, new houses, shops, factories, nuclear plants and schools. Unrelated splits connect two buildings the delta does not touch; *moved* counts those that lost quota or changed row.\n"
    );
    println!(
        "| City | Edits | Demolished / built / upgraded / downgraded | Dropped / trimmed / new quota | Delta update (ms) | Full re-solve (ms) | Speedup | Unrelated splits | Moved: incremental | Moved: full re-solve |"
    );
    println!("|---|---:|---|---|---:|---:|---:|---:|---:|---:|");
    for d in &deltas {
        let r = &d.report;
        println!(
            "| {} km | {} | {} / {} / {} / {} | {} / {} / {} | {:.3} | {:.2} | {:.0}x | {} | {} | {} ({:.1}%) |",
            d.km,
            d.edits,
            r.demolished,
            r.built,
            r.upgraded,
            r.downgraded,
            r.dropped_quota,
            r.trimmed_quota,
            r.matched_quota,
            d.delta_ms,
            d.full_ms,
            d.full_ms / d.delta_ms.max(1e-9),
            d.unrelated,
            d.moved_incremental,
            d.moved_full,
            pct(d.moved_full, d.unrelated)
        );
    }

    println!("\n## Solver memory\n");
    println!(
        "| City | Accounted solver buffers (MiB) | Incremental OD state (MiB) | Allocator peak above city data (MiB) |"
    );
    println!("|---|---:|---:|---:|");
    for m in &mems {
        println!(
            "| {} km | {:.2} | {:.2} | {:.2} |",
            m.km, m.accounted_mib, m.incremental_mib, m.peak_mib
        );
    }

    println!("\n## Bulldoze-storm fuzz\n");
    println!(
        "| City | Ops | Removals | Builds | Slot reuses (ABA) | Turn bans | Reloads | Re-solves | Lookups | Stale rejected | Stale accepted | Old-field accepted | Dispatch to dead | Walk failures | Panics | Time (ms) |"
    );
    println!("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|");
    for s in &storms {
        let r = &s.report;
        println!(
            "| {} km | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {:.0} |",
            s.km,
            r.ops,
            r.removals,
            r.additions,
            r.slot_reuses,
            r.turn_bans,
            r.reloads,
            r.refreezes,
            r.lookups,
            r.stale_rejected,
            r.stale_accepted,
            r.old_field_accepted,
            r.dispatch_to_dead,
            r.walk_failures,
            r.panics,
            s.run_ms
        );
    }

    println!("\n### Storm: lazy sync, degraded reads and the tick pipeline under churn\n");
    println!(
        "| City | Dirty windows | Dirty reads blocked / served | Batches | In-place upgrades | Degraded served / probes | Degraded bad | Hysteresis kept | Priced runs | Async served / stale / timeouts | ABA clears refused / accepted |"
    );
    println!("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|");
    for s in &storms {
        let r = &s.report;
        println!(
            "| {} km | {} | {} / {} | {} | {} | {} / {} | {} | {} | {} | {} / {} / {} | {} / {} |",
            s.km,
            r.dirty_windows,
            r.dirty_reads_blocked,
            r.dirty_reads_served,
            r.batches,
            r.in_place_updates,
            r.degraded_served,
            r.degraded_probes,
            r.degraded_bad,
            r.hysteresis_kept,
            r.priced_runs,
            r.async_served,
            r.async_stale_served,
            r.async_timeouts,
            r.aba_clear_probes - r.aba_clear_accepted,
            r.aba_clear_accepted
        );
    }
    println!("\n### Storm: buildings, plans and reloads\n");
    println!(
        "| City | Workplace churn | Residence churn | Dispatches | Origin refused | Wrong origin | Wrong wealth | Re-plans | Stale plan refused / accepted | Post-reload checks | Sinks re-captured | Post-reload arrivals | Post-reload dead |"
    );
    println!("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|");
    for s in &storms {
        let r = &s.report;
        println!(
            "| {} km | {} | {} | {} | {} | {} | {} | {} | {} / {} | {} | {} | {} | {} |",
            s.km,
            r.building_demolitions,
            r.residence_churn,
            r.dispatches,
            r.origin_refused,
            r.dispatch_wrong_origin,
            r.dispatch_wrong_wealth,
            r.replans,
            r.stale_plan_refused,
            r.stale_plan_accepted,
            r.post_reload_checks,
            r.sinks_recaptured,
            r.post_reload_arrivals,
            r.post_reload_dead
        );
    }

    println!("\n## Service de-clumping (4 vehicles, 24 stops, 2000 steps)\n");
    println!(
        "| Policy | Clumped dispatches | A-B-A ping-pongs | Wasted trips | Served | Distinct stops |"
    );
    println!("|---|---:|---:|---:|---:|---:|");
    for (name, reserve) in [
        ("Vanilla nearest demand", false),
        ("Reservations + recent-stop ring", true),
    ] {
        let r = service_street_scenario(reserve, 11, 2000);
        println!(
            "| {name} | {} | {} | {} | {} | {} |",
            r.clumps, r.ping_pongs, r.wasted_trips, r.served, r.distinct_stops_served
        );
    }

    bridge_section(&pool);

    let clean = storms.iter().all(|s| s.report.is_clean());
    println!(
        "\nStorm result: {}",
        if clean {
            "CLEAN (zero stale acceptances, zero panics)"
        } else {
            "FAILED"
        }
    );
    if !clean {
        std::process::exit(1);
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

/// Cross-tick solver state (hysteresis needs last tick's fields). It lives in
/// the worker closure, never in the recycled result buffers.
struct WorkerState {
    costs: EdgeCosts,
    solver: FlowFieldSolver,
}

impl WorkerState {
    fn new(pool: &Arc<rayon::ThreadPool>) -> Self {
        Self {
            costs: EdgeCosts::default(),
            solver: FlowFieldSolver::new(SolveConfig::default()).with_thread_pool(Arc::clone(pool)),
        }
    }
}

/// Result buffer handed back to the sim thread.
#[derive(Default)]
struct Out {
    digest: u64,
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
    out.digest = st
        .solver
        .fields()
        .iter()
        .fold(0u64, |h, f| h.rotate_left(7) ^ f.digest());
    true
}

fn tick_loads(dynamic: &mut DynamicState, tick: u64) {
    for (i, l) in dynamic.edge_load.iter_mut().enumerate() {
        *l = u16::try_from(
            (i as u64)
                .wrapping_mul(2_654_435_761)
                .wrapping_add(tick * 977)
                % 23,
        )
        .unwrap_or(0);
    }
}

fn bridge_section(pool: &Arc<rayon::ThreadPool>) {
    let city = SynthCity::generate(SynthConfig::km(4, 2026)).expect("city");
    let graph = Arc::new(city.graph.clone());
    let requests = Arc::new(city.field_requests());
    const K: u64 = 2;
    const TICKS: u64 = 16;

    let run_lockstep = || {
        let mut st = WorkerState::new(pool);
        let mut b: LockstepBridge<Job, Out> =
            LockstepBridge::spawn(K, 512 * 1024, move |job: &Job, out: &mut Out| {
                assert!(solve_job(job, &mut st, out, &|| false));
            })
            .expect("lockstep");
        let mut dynamic = city.dynamic.clone();
        let mut applied = Vec::new();
        for tick in 0..TICKS {
            b.consume(tick, |e, r| applied.push((e, r.digest)))
                .expect("consume");
            tick_loads(&mut dynamic, tick);
            b.submit(tick, |job| {
                job.graph = Arc::clone(&graph);
                job.dynamic.copy_from(&dynamic);
                job.requests = Arc::clone(&requests);
            })
            .expect("submit");
        }
        applied
    };
    let a = run_lockstep();
    let b = run_lockstep();
    // Reference: the same ticks solved synchronously.
    let mut dynamic = city.dynamic.clone();
    let mut reference_state = WorkerState::new(pool);
    let mut reference = Out::default();
    let mut expected = Vec::new();
    for tick in 0..TICKS - K {
        tick_loads(&mut dynamic, tick);
        let job = Job {
            graph: Arc::clone(&graph),
            dynamic: dynamic.clone(),
            requests: Arc::clone(&requests),
        };
        assert!(solve_job(
            &job,
            &mut reference_state,
            &mut reference,
            &|| false
        ));
        expected.push((tick, reference.digest));
    }

    // Async mode: submit -> poll round trip, and stale-stamp rejection.
    let mut async_state = WorkerState::new(pool);
    let mut bridge: AsyncBridge<Job, Out> =
        AsyncBridge::spawn(512 * 1024, move |job: &Job, cancel, out: &mut Out| {
            solve_job(job, &mut async_state, out, &|| cancel.is_cancelled())
        })
        .expect("async");
    let stamp = graph.stamp();
    let mut trips = Vec::new();
    for tick in 0..20u64 {
        let job = bridge.stage();
        job.graph = Arc::clone(&graph);
        job.dynamic.copy_from(&city.dynamic);
        tick_loads(&mut job.dynamic, tick);
        job.requests = Arc::clone(&requests);
        let t = Instant::now();
        let ticket = bridge.submit(stamp, tick);
        while bridge.poll(stamp).map(|(t, _)| t) != Some(ticket) {
            std::hint::spin_loop();
        }
        trips.push(ms(t.elapsed()));
    }
    // Cost of one sim-thread poll (wait-free triple-buffer read + stamp check).
    const POLLS: u32 = 100_000;
    let t = Instant::now();
    let mut hits = 0u32;
    for _ in 0..POLLS {
        hits += u32::from(std::hint::black_box(bridge.poll(stamp)).is_some());
    }
    let poll_ns = t.elapsed().as_secs_f64() * 1e9 / f64::from(POLLS);
    assert_eq!(hits, POLLS);
    let next = traffic_solver::graph::GraphStamp {
        topology_rev: stamp.topology_rev + 1,
        ..stamp
    };
    bridge.notify_topology(next);
    let stale_served = bridge.poll(next).is_some();

    println!("\n## Bridge (4 km city, 8 classes per job)\n");
    println!("| Check | Result |");
    println!("|---|---|");
    println!(
        "| Lockstep e+{K}: two runs identical | {} ({} ticks applied) |",
        if a == b { "yes" } else { "NO" },
        a.len()
    );
    println!(
        "| Lockstep e+{K} equals synchronous solve | {} |",
        if a == expected { "yes" } else { "NO" }
    );
    println!(
        "| Async submit -> fresh result (median ms) | {:.3} |",
        median(trips)
    );
    println!("| Async sim-thread poll (mean ns, wait-free) | {poll_ns:.1} |");
    println!(
        "| Async result served after topology change | {} |",
        if stale_served {
            "YES (bug)"
        } else {
            "no (vanilla fallback)"
        }
    );
    println!(
        "| Async jobs completed / cancelled | {} / {} |",
        bridge.counters().completed,
        bridge.counters().cancelled
    );
}
