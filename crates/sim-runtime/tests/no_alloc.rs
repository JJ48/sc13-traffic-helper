//! The steady-state main-thread tick (mirror fingerprint check, load read,
//! EMA + BPR pricing, hysteresis writes) must not touch the heap, and neither
//! may the per-dispatch bus controller hooks, the v4.2a `ShiftRefill`
//! hysteresis decision, a v4.2a (BPR off, v4.1 signals) tick, the v4.2b
//! `lane_opt` entry-lane hook (cache hits, freeze-point decisions with the
//! room scan and claim count, commit / link-entry evictions), or the v4.2b
//! §30 stop-line timer nudge (hash-map lookups, gates, pool queries,
//! cooldown table, timer writes), alone or inside a v4.2b session tick, or
//! Ultra-Cheetah (cell arm / reset, live `App + 0x184` sync, guarded
//! straddling operand swap), or the Phase 3c OD persistence hot paths and
//! live wrappers (`SelectKey` pin, `ScanStop` filter, `ShiftRefill`
//! steering hook point, `Sc13OdStatus`, cargo-ID resolution, guarded
//! straddling `E8` swap), or the §36.10 car step split (plan, run,
//! counters, game clock, hourly delta, frame profile window), or the
//! §36.12 frame cap (pacing decision, sleep + spin wait on a fake clock,
//! counters, frame profile cap-wait bucket, hourly window), or the §36.14
//! car step time budget (budgeted plan, budget decision, estimator update,
//! budget counters, hourly window), or the §36.19 memos' Rust-side paths
//! (slow-path bookkeeping, flushes, invalidation, frame fold, log lines),
//! or the §36.21 leader credit's Rust-side paths (evaluate, record, frame
//! fold, hour minimums, log lines), or the §36.23 horizon diagnostic's
//! Rust-side paths (evaluate with the find, rewrite, record, frame fold,
//! hour maximum, log line), or the §36.37 head release's Rust-side paths
//! (decision, body, record, follow-up ring, frame scope, fold, log line),
//! or the §36.40 sleep's Rust-side paths (H4 with the replays, the H5
//! make-up, marker and restore, the pre-pass grant, H3, fold, log lines).

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use sim_runtime::bpr_writer::BprConfig;
use sim_runtime::bus_dispatch::{
    BusDispatchCall, BusDispatchConfig, BusDispatchController, BusHookDecision, BusLayout,
    BusShared, BusTarget, DispatchDecision, MID_BUS_T1, MID_BUS_T2, MID_COACH_T2, Sc13BusStatus,
    StopServiceOutcome, WaypointQueueItem, after_dispatch_to_waypoint, before_dispatch_to_waypoint,
    fnv1_lower,
};
use sim_runtime::hyst_replan::{
    HystConfig, HystDecision, HystShared, after_shift_refill, evaluate_shift_refill,
};
use sim_runtime::lane_opt::{LaneDecision, LanePhase, lookup_entry_lane, on_entry_lane};
use sim_runtime::memory::{EngineMemoryExt, SparseMemory};
use sim_runtime::mirror::EngineVec;
use sim_runtime::profiles::EA_APP_10_3_6_0;
use sim_runtime::session::{EngineSession, PenaltyHookOutcome, SessionConfig, TickOutcome};
use sim_runtime::signals::SignalConfig;
use sim_runtime::stopline_nudge::StopLineNudger;
use sim_runtime::testkit::FakeCity;
use sim_runtime::testkit::hyst::{FakeHystEngine, HystWorld, call, key, target};
use sim_runtime::testkit::lane;
use sim_runtime::testkit::stopline::{
    FakePoolEngine, StopWorld, VEH, agent_addr, target as stopline_target,
};
use sim_runtime::uturn_writer::{PoolIdentity, UturnConfig, UturnLayout, UturnWriter};
use traffic_solver::transit::VehicleHandle;

struct Counting;

thread_local! {
    static ACTIVE: Cell<bool> = const { Cell::new(false) };
    static ALLOCS: Cell<u64> = const { Cell::new(0) };
}

// SAFETY: forwards to the system allocator; the counters are const-init
// thread locals (no allocation, no re-entrancy).
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if ACTIVE.with(Cell::get) {
            ALLOCS.with(|c| c.set(c.get() + 1));
        }
        // SAFETY: caller upholds GlobalAlloc's contract.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: as above.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if ACTIVE.with(Cell::get) {
            ALLOCS.with(|c| c.set(c.get() + 1));
        }
        // SAFETY: as above.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

fn counted<R>(f: impl FnOnce() -> R) -> (R, u64) {
    ALLOCS.with(|c| c.set(0));
    ACTIVE.with(|a| a.set(true));
    let r = f();
    ACTIVE.with(|a| a.set(false));
    (r, ALLOCS.with(Cell::get))
}

fn run(read_speeds: bool) {
    run_with(read_speeds, SignalConfig::default());
}

fn run_with(read_speeds: bool, signals: SignalConfig) {
    let mut city = FakeCity::grid(12, 12, 250.0);
    let sig_count = city.attach_interior_signals();
    assert!(sig_count > 0);
    let n = city.link_count();
    let mut s = EngineSession::new(
        SessionConfig {
            bpr: BprConfig {
                update_interval_s: 0.5,
                ..BprConfig::default()
            },
            signals,
            read_speeds,
            ..SessionConfig::default()
        },
        &EA_APP_10_3_6_0,
        city.vtable,
    );
    let t = city.transport;
    // Warm-up: first city sync + buffers sized; also the busiest link.
    city.set_count(0, 0, 40);
    for _ in 0..3 {
        assert!(matches!(
            s.on_tick(&mut city.mem, t, 1.0),
            TickOutcome::Wrote { .. }
        ));
    }
    let mut total_written = 0;
    for step in 0..60u32 {
        // Moving traffic (test-side setup allocates; not counted).
        let link = (step * 7) % n;
        city.set_count(link, (step % 2) as usize, (step % 25) as usize);
        let (out, allocs) = counted(|| s.on_tick(&mut city.mem, t, 1.0));
        let TickOutcome::Wrote { report, sync, .. } = out else {
            panic!("tick {step} did not write: {out:?}");
        };
        assert!(sync.unchanged);
        total_written += report.written;
        assert_eq!(allocs, 0, "tick {step} allocated {allocs} times");

        // Every engine tick between pricing passes re-asserts the targets
        // after vanilla's rewrite (dt = 0 never reaches the interval).
        city.set_extra(0, link, 126.0);
        let (out, allocs) = counted(|| s.on_tick(&mut city.mem, t, 0.0));
        assert!(matches!(out, TickOutcome::Reapplied(_)), "{out:?}");
        assert_eq!(allocs, 0, "re-apply {step} allocated {allocs} times");
    }
    assert!(total_written > 0, "the test must exercise writes");
}

#[test]
fn steady_state_tick_is_allocation_free() {
    run(false);
}

#[test]
fn steady_state_tick_with_speed_reads_is_allocation_free() {
    run(true);
}

#[test]
fn steady_state_tick_with_v4_1_signals_is_allocation_free() {
    run_with(false, SignalConfig::v4_1());
}

/// v4.1 slot-63 path: pricing passes on `DtUpdate` plus the hook body
/// (owned writes + notify `changed` stamps) after vanilla's `0x7210B0`.
#[test]
fn slot63_notify_stamp_path_is_allocation_free() {
    let mut city = FakeCity::grid(12, 12, 250.0);
    assert!(city.attach_interior_signals() > 0);
    city.attach_notify_records();
    let n = city.link_count();
    let mut s = EngineSession::new(
        SessionConfig {
            bpr: BprConfig {
                update_interval_s: 0.5,
                ..BprConfig::v4_1()
            },
            signals: SignalConfig::v4_1(),
            ..SessionConfig::default()
        },
        &EA_APP_10_3_6_0,
        city.vtable,
    );
    s.set_penalty_hook(EA_APP_10_3_6_0.penalty_writer);
    assert!(s.penalty_hook_active());
    let t = city.transport;
    city.set_count(0, 0, 40);
    for _ in 0..3 {
        assert!(matches!(
            s.on_tick(&mut city.mem, t, 1.0),
            TickOutcome::Wrote { .. }
        ));
        assert!(matches!(
            s.on_penalty_writer(&mut city.mem, t),
            PenaltyHookOutcome::Wrote(_)
        ));
    }
    let (mut written, mut stamped) = (0, 0);
    for step in 0..60u32 {
        let link = (step * 7) % n;
        city.set_count(link, (step % 2) as usize, (step % 25) as usize);
        let (out, allocs) = counted(|| s.on_tick(&mut city.mem, t, 1.0));
        assert!(matches!(out, TickOutcome::Wrote { .. }), "{out:?}");
        assert_eq!(allocs, 0, "pricing pass {step} allocated {allocs} times");

        // Vanilla's slot 63: rewrites a value, clears the stamps and bumps
        // the cursor (`+0x130`) before our hook body runs.
        city.clear_notify_changed();
        city.set_extra(0, link, 126.0);
        let cursor = (step % 13) as i32;
        city.set_notify_cursor(cursor);
        let (out, allocs) = counted(|| s.on_penalty_writer(&mut city.mem, t));
        let PenaltyHookOutcome::Wrote(r) = out else {
            panic!("hook {step}: {out:?}");
        };
        assert_eq!(allocs, 0, "slot-63 hook {step} allocated {allocs} times");
        // Every record flagged this call carries `stamp = cursor`.
        let mut flagged = 0;
        for l in 0..n {
            for d in 0..2 {
                if city.notify_changed(d, l) == 1 {
                    assert_eq!(city.notify_stamp(d, l), cursor, "step {step} link {l}/{d}");
                    flagged += 1;
                }
            }
        }
        assert_eq!(flagged, r.stamped, "step {step}");
        written += r.written;
        stamped += r.stamped;
    }
    assert!(
        written > 0 && stamped > 0,
        "must exercise writes and stamps"
    );
}

#[test]
fn uturn_writer_is_allocation_free_after_new() {
    const POOLS: u32 = 64;
    let id = PoolIdentity {
        graph_ptr: 0x0500_0000,
        extra_ptr_0: 0x0600_0084,
        extra_ptr_1: 0x0600_0094,
    };
    let l = UturnLayout::EA_10_3_6_0;
    let addr = |i: u32| 0x1000_0000 + i * 0x1000;
    // Test-side setup allocates; not counted.
    let mut mem = SparseMemory::new();
    for i in 0..POOLS {
        let a = addr(i);
        mem.map_zeroed(a, 0x100);
        mem.poke(a + l.graph_ptr_offset, id.graph_ptr);
        mem.poke(a + l.extra_ptr_0_offset, id.extra_ptr_0);
        mem.poke(a + l.extra_ptr_1_offset, id.extra_ptr_1);
        mem.poke(a + l.jitter_offset, 0.25f32);
        // Every 4th pool already forbids U-turns (FLT_MAX) and is rejected.
        let v = if i % 4 == 3 { f32::MAX } else { 2.0f32 };
        mem.poke(a + l.uturn_penalty_offset, v);
        mem.poke(a + l.scale_offset, 1.0f32);
    }
    let mut w = UturnWriter::new(
        UturnConfig {
            enabled: true,
            ..UturnConfig::default()
        },
        l,
    );

    let (accepted, allocs) = counted(|| {
        (0..POOLS)
            .filter(|&i| w.register_pool(&mem, addr(i), id))
            .count()
    });
    assert_eq!(allocs, 0, "register_pool allocated {allocs} times");
    assert_eq!(accepted, 48);

    for round in 0..3 {
        // Vanilla resets one pool between rounds (re-applied below).
        mem.poke(addr(round) + l.uturn_penalty_offset, 2.0f32);
        let (r, allocs) = counted(|| w.apply(&mut mem, id));
        assert_eq!(allocs, 0, "apply {round} allocated {allocs} times");
        assert!(r.applied > 0);
    }
    assert_eq!(
        mem.read_pod::<f32>(addr(0) + l.uturn_penalty_offset),
        Some(60.0)
    );

    let (r, allocs) = counted(|| w.restore_vanilla(&mut mem, id));
    assert_eq!(allocs, 0, "restore_vanilla allocated {allocs} times");
    assert_eq!(r.restored, 48);
    assert_eq!(
        mem.read_pod::<f32>(addr(0) + l.uturn_penalty_offset),
        Some(2.0)
    );
    assert_eq!(
        mem.read_pod::<f32>(addr(3) + l.uturn_penalty_offset),
        Some(f32::MAX)
    );
}

#[test]
fn bus_dispatch_is_allocation_free_after_new() {
    const BUSES: u32 = 12;
    const STOPS: u32 = 16;
    let layout = BusLayout::EA_10_3_6_0;
    let agent = |b: u32| 0x2000_0000 + b * 0x1000;
    let q_base = |b: u32| agent(b) + 0x400;
    let stride = size_of::<WaypointQueueItem>() as u32;
    // Test-side setup allocates; not counted.
    let mut mem = SparseMemory::new();
    for b in 0..BUSES {
        mem.map_zeroed(agent(b), 0x200);
        mem.map_zeroed(q_base(b), STOPS as usize * stride as usize);
    }
    // GlassBox pushes a fresh ranked itinerary before each dispatch.
    let push_itinerary = |mem: &mut SparseMemory, b: u32, round: u32| {
        for k in 0..STOPS {
            let id = 100 + (k + b + round) % STOPS;
            let item = WaypointQueueItem {
                waypoint_id: id,
                half_edge: (id * 2) as i32,
                flags: 1,
            };
            assert!(mem.write_pod(q_base(b) + k * stride, item));
        }
        let vec = EngineVec {
            first: q_base(b),
            last: q_base(b) + STOPS * stride,
            end: q_base(b) + STOPS * stride,
        };
        assert!(mem.write_pod(agent(b) + layout.agent_queue_offset, vec));
    };
    let bus = |b: u32| VehicleHandle {
        slot: b,
        generation: 1,
    };

    for cfg in [
        BusDispatchConfig::default(),
        BusDispatchConfig::non_load_aware(),
    ] {
        let (mut ctrl, allocs) = counted(|| BusDispatchController::new(cfg));
        assert!(allocs > 0, "new() pre-allocates every table");
        let mut promoted = 0u64;
        let mut overflow_dispatches = 0u64;
        for round in 0..40u32 {
            for b in 0..BUSES {
                push_itinerary(&mut mem, b, round);
                let (decision, allocs) =
                    counted(|| ctrl.prepare_dispatch(&mut mem, &layout, agent(b), bus(b)));
                assert_eq!(allocs, 0, "prepare_dispatch {round}/{b} allocated");
                assert_ne!(decision, DispatchDecision::InvalidMemory);
                promoted += u64::from(matches!(decision, DispatchDecision::Promoted { .. }));
                let stop = match decision {
                    DispatchDecision::KeptHead { stop }
                    | DispatchDecision::Promoted { stop, .. } => 100 + stop % STOPS,
                    _ => 100 + (b + round) % STOPS,
                };
                // Alternate overloaded hub reports and clean drains.
                let left = if (b + round) % 3 == 0 { 0 } else { 90 };
                let ((), allocs) = counted(|| {
                    ctrl.on_stop_reached(bus(b), stop);
                    ctrl.on_bus_departed(bus(b), stop, 80, 80, Some(left));
                    ctrl.on_stop_served_with_load(
                        bus(b),
                        stop,
                        StopServiceOutcome::Overflowing {
                            extra_vehicles_needed: 2,
                        },
                    );
                    ctrl.on_stop_served(bus(b), stop);
                });
                assert_eq!(allocs, 0, "stop hooks {round}/{b} allocated");
            }
            overflow_dispatches = ctrl.stats().overflow_assigned;
        }
        let ((), allocs) = counted(|| ctrl.on_vehicle_despawn(bus(0)));
        assert_eq!(allocs, 0, "despawn allocated");
        assert!(promoted > 0, "the test must exercise promotions: {cfg:?}");
        if cfg.load_aware {
            assert!(
                overflow_dispatches > 0,
                "the test must exercise overflow slots: {:?}",
                ctrl.stats()
            );
            assert!(ctrl.fleet_pressure_permille() > 0);
        }
    }
}

/// v4.2a hot path: every `ShiftRefill` hook body (gates, pool query, `g`
/// reads, keep / switch, U-turn fallback, counters) is heap-free.
#[test]
fn hyst_shift_refill_decision_is_allocation_free() {
    let shared = HystShared::new();
    assert!(shared.configure(target(), &HystConfig::v4_2a()));
    shared.set_enabled(true);
    let spread = HystConfig::v4_2a().with_range(200.0, 600.0).unwrap();
    let w = HystWorld::new();
    let c = call();
    let mut e = FakeHystEngine::new(&w);
    // Warm-up (nothing to size, but keep the pattern).
    after_shift_refill(&shared, false, &w, &mut e, &c);
    let (mut kept, mut switched, mut fallbacks, mut gated) = (0, 0, 0, 0);
    for step in 0..400u32 {
        // Test-side setup (counted off): reset the committed hop and vary g.
        w.set_path(1, key(20, 0), if step % 11 == 0 { 8 } else { 3 });
        w.set_g(key(30, 1), 300.0 + (step % 9) as f32 * 100.0);
        e.replan_to = if step % 5 == 0 {
            [-1, key(10, 0)]
        } else {
            [key(30, 1), key(10, 0)]
        };
        let cfg = if step % 2 == 0 {
            HystConfig::v4_2a()
        } else {
            spread
        };
        let (d, allocs) = counted(|| {
            let a = after_shift_refill(&shared, step % 13 == 0, &w, &mut e, &c);
            let b = evaluate_shift_refill(&cfg, &target(), &w, &mut e, &c);
            (a, b)
        });
        assert_eq!(allocs, 0, "step {step} allocated {allocs} times: {d:?}");
        for x in [d.0, d.1] {
            match x {
                HystDecision::Kept { .. } => kept += 1,
                HystDecision::Switched { uturn_fallback, .. } => {
                    switched += 1;
                    fallbacks += u32::from(uturn_fallback);
                }
                HystDecision::Skipped(_) | HystDecision::Bypassed => gated += 1,
                HystDecision::Error(e) => panic!("step {step}: {e:?}"),
            }
        }
    }
    assert!(kept > 0 && switched > 0 && fallbacks > 0 && gated > 0);
    let st = shared.stats.snapshot();
    assert_eq!(st.calls, 401);
    assert!(st.bypassed > 0 && st.switched > 0 && st.errors == 0);
}

/// v4.2a session tick: mirror sync + loads + v4.1 signals, BPR off. Steady
/// state is heap-free and `+0x84/+0x94` stay byte-identical.
#[test]
fn v4_2a_session_tick_is_allocation_free_and_leaves_extra_costs() {
    let mut city = FakeCity::grid(12, 12, 250.0);
    assert!(city.attach_interior_signals() > 0);
    let n = city.link_count();
    for l in 0..n {
        city.set_extra(0, l, [0.0, 126.0, 378.0, 1008.0][(l % 4) as usize]);
    }
    let before: Vec<f32> = (0..n)
        .map(|l| city.extra(0, l) + city.extra(1, l))
        .collect();
    let mut s = EngineSession::new(
        SessionConfig {
            bpr: BprConfig {
                update_interval_s: 0.5,
                ..BprConfig::default()
            },
            ..SessionConfig::v4_2a()
        },
        &EA_APP_10_3_6_0,
        city.vtable,
    );
    let t = city.transport;
    city.set_count(0, 0, 40);
    for _ in 0..3 {
        assert!(matches!(
            s.on_tick(&mut city.mem, t, 1.0),
            TickOutcome::Wrote { .. }
        ));
    }
    for step in 0..60u32 {
        let link = (step * 7) % n;
        city.set_count(link, (step % 2) as usize, (step % 25) as usize);
        let (out, allocs) = counted(|| s.on_tick(&mut city.mem, t, 1.0));
        let TickOutcome::Wrote { report, sync, .. } = out else {
            panic!("tick {step}: {out:?}");
        };
        assert!(sync.unchanged);
        assert_eq!(report.written, 0);
        assert_eq!(allocs, 0, "tick {step} allocated {allocs} times");
        let (out, allocs) = counted(|| s.on_tick(&mut city.mem, t, 0.0));
        assert_eq!(out, TickOutcome::Waiting, "no re-apply without BPR");
        assert_eq!(
            allocs, 0,
            "between-pass tick {step} allocated {allocs} times"
        );
    }
    assert!(s.stats().signal_green_writes > 0, "signals exercised");
    let after: Vec<f32> = (0..n)
        .map(|l| city.extra(0, l) + city.extra(1, l))
        .collect();
    assert_eq!(after, before);
}

#[test]
fn lane_opt_entry_lane_hook_is_allocation_free() {
    let w = lane::LaneWorld::new();
    let s = lane::shared_armed();
    let l = lane::target().layout;
    // Other agents committed to the exit (claims scan + live validation).
    for i in 0..12u32 {
        let a = lane::OTHER + i * 0x200;
        w.set_agent(
            a,
            lane::key(lane::FROM, 0),
            lane::key(lane::EXIT, 1),
            2,
            1,
            0,
        );
    }
    let freeze = l.freeze_returns;
    let (mut hits, mut decisions, mut changed, mut misses) = (0u32, 0u32, 0u32, 0u32);
    for step in 0..600u32 {
        // Test-side setup (counted off): vary the exit occupancy and the
        // agent's lane so keys change and the table churns.
        let p = 0.05 + (step % 17) as f32 * 0.05;
        w.set_vehicles(lane::EXIT, 1, &[(0.1, 1.5), (p, 0.5), (0.3 + p * 0.5, 1.5)]);
        w.set_agent(
            lane::AGENT,
            lane::key(lane::FROM, 0),
            lane::key(lane::EXIT, 1),
            2,
            (step / 7 % 2) as u8,
            if step % 5 == 0 { 0x200 } else { 0 },
        );
        let vanilla = (step / 7 % 2) as i32;
        let (d, allocs) = counted(|| {
            // A freeze point, every kind of non-freeze caller, the commit,
            // an `idx != 0` prediction, a tripped call, and link entry.
            // A box reader first: misses (vanilla) until the freeze decides.
            let b = on_entry_lane(
                &s,
                false,
                &w,
                &lane::call(l.box_reader_returns[(step % 4) as usize], 0),
                vanilla,
            );
            let a = on_entry_lane(
                &s,
                false,
                &w,
                &lane::call(freeze[(step % 3) as usize], 0),
                vanilla,
            );
            let c = on_entry_lane(&s, false, &w, &lane::call(0x0073_12a2, 1), vanilla);
            let e = on_entry_lane(&s, step % 11 == 0, &w, &lane::call(0x0072_4866, 0), vanilla);
            let ph = lookup_entry_lane(&s, false, &w, &lane::call(0x0073_12a2, 0), vanilla);
            let f = if step % 3 == 2 {
                on_entry_lane(&s, false, &w, &lane::call(l.commit_return, 0), vanilla)
            } else {
                LaneDecision::Bypassed
            };
            if step % 13 == 0 {
                s.on_link_entry(lane::AGENT);
            }
            // Other cars' entries churn (insert + evict) too.
            let other = lane::OTHER + (step % 12) * 0x200;
            s.cache.insert(
                sim_runtime::lane_opt::LaneKey::new(
                    other,
                    lane::key(lane::FROM, 0),
                    lane::key(lane::EXIT, 1),
                    1,
                )
                .unwrap(),
                1,
            );
            if step % 4 == 0 {
                s.cache.evict_agent(lane::OTHER + ((step + 5) % 12) * 0x200);
            }
            [
                a,
                b,
                c,
                e,
                f,
                match ph {
                    LanePhase::Done(d) => d,
                    LanePhase::Freeze(_) => LaneDecision::Bypassed,
                },
            ]
        });
        assert_eq!(allocs, 0, "step {step} allocated {allocs} times: {d:?}");
        for x in d {
            match x {
                LaneDecision::Hit { .. } => hits += 1,
                LaneDecision::Decided { vanilla, lane, .. } => {
                    decisions += 1;
                    changed += u32::from(vanilla != lane);
                }
                LaneDecision::Miss { .. } => misses += 1,
                LaneDecision::Error(e) => panic!("step {step}: {e:?}"),
                LaneDecision::Bypassed | LaneDecision::Passthrough(_) => {}
            }
        }
    }
    assert!(
        hits > 0 && decisions > 0 && changed > 0 && misses > 0,
        "{hits} {decisions} {changed} {misses}"
    );
    let st = s.stats.snapshot();
    assert!(st.evictions > 0 && st.errors == 0 && st.cache_hits > 0);
}

/// §30 stop-line nudge pass: agent-map lookups, every gate, pool queries,
/// cooldown checks / marks and the `+0x180` write never touch the heap.
#[test]
fn stopline_nudge_pass_is_allocation_free() {
    let mut w = StopWorld::new();
    let mut e = FakePoolEngine::new();
    let mut n = StopLineNudger::new(); // the cooldown table is allocated here
    let cfg = HystConfig::v4_2b();
    let (loads, lengths) = (w.loads(), w.lengths());
    let t = stopline_target();
    let (mut nudges, mut cooling) = (0, 0);
    for step in 0..40u32 {
        // Vanilla re-armed and the leader is still stopped (setup, uncounted).
        w.city.mem.poke(agent_addr(0) + 0x180, 4.0f32);
        let (r, allocs) = counted(|| {
            let r = n.pass(&cfg, &t, w.mem(), &mut e, VEH, loads, &lengths);
            // 2.5 units clears the 2-unit cooldown, 0.5 does not.
            n.advance_clock(if step % 3 == 0 { 2.5 } else { 0.5 });
            r
        });
        assert_eq!(allocs, 0, "pass {step} allocated {allocs} times");
        assert_eq!((r.leaders, r.errors), (2, 0), "pass {step}");
        nudges += r.nudges;
        cooling += r.cooldown_skips;
    }
    let ((), allocs) = counted(|| n.reset());
    assert_eq!(allocs, 0, "reset is a fill");
    assert!(nudges > 5 && cooling > 5, "{nudges} {cooling}");
    let s = n.stats.snapshot();
    assert_eq!(s.errors, 0);
    assert_eq!(s.nudges, nudges as u64);
}

/// v4.2b session tick with the stop-line nudge armed: mirror sync + loads +
/// the nudge pass on every pricing pass, heap-free once warm.
#[test]
fn v4_2b_session_tick_with_stopline_nudge_is_allocation_free() {
    let mut w = StopWorld::new();
    let mut e = FakePoolEngine::new();
    let vt = w.city.vtable;
    let mut s = EngineSession::new(
        SessionConfig {
            bpr: BprConfig {
                update_interval_s: 0.5,
                ..BprConfig::default()
            },
            ..SessionConfig::v4_2b()
        },
        &EA_APP_10_3_6_0,
        vt,
    );
    s.set_stopline_target(Some(stopline_target()));
    assert!(s.stopline_armed());
    // Warm-up: first city sync + buffers sized.
    for _ in 0..3 {
        assert!(matches!(
            s.on_tick_with(w.mem(), VEH, 1.0, Some(&mut e)),
            TickOutcome::Wrote { .. }
        ));
    }
    for step in 0..60u32 {
        w.city.mem.poke(agent_addr(0) + 0x180, 4.0f32);
        let (out, allocs) = counted(|| s.on_tick_with(w.mem(), VEH, 0.5, Some(&mut e)));
        assert!(
            matches!(out, TickOutcome::Wrote { .. }),
            "tick {step}: {out:?}"
        );
        assert_eq!(allocs, 0, "tick {step} allocated {allocs} times");
        let (out, allocs) = counted(|| s.on_tick_with(w.mem(), VEH, 0.0, Some(&mut e)));
        assert_eq!(out, TickOutcome::Waiting);
        assert_eq!(
            allocs, 0,
            "between-pass tick {step} allocated {allocs} times"
        );
    }
    let st = s.stopline_stats();
    assert!(
        st.passes >= 60 && st.nudges > 10 && st.cooldown_skips > 10,
        "{st:?}"
    );
    assert_eq!(st.errors, 0);
}

#[test]
fn speed_mod_cell_live_sync_and_operand_swap_are_allocation_free() {
    use sim_runtime::hooks::swap_abs_operand;
    use sim_runtime::profiles::{SpeedModLayout, synthetic};
    use sim_runtime::speed_mod::{
        LiveSpeedOutcome, PipeRrCalls, SpeedCap, SpeedModConfig, SpeedSubstep,
        sync_live_cheetah_speed,
    };
    /// Deque emulation (sizes 2 / 2, pool `idx` at `base + idx * 0x1000`)
    /// counting calls without allocating.
    struct Calls {
        n: u32,
        rr: sim_runtime::profiles::PipeRrLayout,
    }
    impl PipeRrCalls for Calls {
        fn call(&mut self, f: u32, _this: u32, args: &[u32]) -> u32 {
            self.n += 1;
            match f {
                f if f == self.rr.a.size_va || f == self.rr.b.size_va => 2,
                f if f == self.rr.a.at_va => 0x3200_0000 + args[0] * 0x1000,
                f if f == self.rr.b.at_va => 0x3300_0000 + args[0] * 0x1000,
                _ => 0,
            }
        }
    }
    let l = SpeedModLayout::EA_10_3_6_0;
    let rr = l.pipe_rr;
    let mut m = synthetic::image_for(&EA_APP_10_3_6_0);
    synthetic::map_speed_mod(&mut m, &EA_APP_10_3_6_0);
    const APP: u32 = 0x2000_0000;
    const CELL: u32 = 0x1003_0040;
    m.map(l.app_singleton_va, APP.to_le_bytes().to_vec());
    m.map_zeroed(APP, 0x200);
    m.poke(APP, l.app_vtable);
    m.poke(APP + 0x184, 2.0f32);
    // A pipe with two pools per list, network version current.
    const PIPE: u32 = 0x3000_0000;
    const NET: u32 = 0x3100_0000;
    m.map_zeroed(PIPE, 0x200);
    m.poke(PIPE, rr.pipe_vtable);
    m.poke(PIPE + rr.net_offset, NET);
    m.map_zeroed(NET, 0x200);
    for (list, base) in [(rr.a, 0x3200_0000u32), (rr.b, 0x3300_0000)] {
        m.poke(PIPE + list.tail_offset, 1u32);
        for i in 0..2 {
            let p = base + i * 0x1000;
            m.map_zeroed(p, 0x200);
            m.poke(p, list.pool_vtable);
            m.poke(p + rr.route_offset, list.route_vtable);
        }
    }
    let mut calls = Calls { n: 0, rr };
    let cap = SpeedCap::new();
    let cfg = SpeedModConfig::new(4.0).unwrap();
    let sub = SpeedSubstep::new();
    sub.bind_app(&l);
    let (r, n) = counted(|| {
        sub.arm(&cfg);
        let a = swap_abs_operand(&mut m, l.clamp_insn_va, l.two_f32_va, CELL);
        let b = swap_abs_operand(&mut m, l.cheetah_insn_va, l.two_f32_va, CELL);
        cap.arm(&cfg);
        let boost = sync_live_cheetah_speed(&mut m, &l, cap.get(), true);
        let again = sync_live_cheetah_speed(&mut m, &l, cap.get(), true);
        // The adaptive plan the live `0xD27344` stub computes per
        // `cTransportPipe::DtUpdate` call (live speed 8.0, fast frame ->
        // one call + 3 round-robin refreshes), then the refreshes.
        let mut pipe_dt = 0.0f32;
        let plan = sub.plan(&m, 0.128, false);
        plan.run(|dt| pipe_dt += dt);
        let ran = sub.run_extra_rr(&mut m, &mut calls, PIPE, plan.extra_rr);
        // A slow frame splits by phase instead.
        let slow = sub.plan(&m, 2.0, false);
        let pipe = (
            plan.phase_steps,
            plan.extra_rr,
            pipe_dt,
            ran,
            slow.phase_steps,
        );
        sub.disarm();
        cap.reset();
        let restore = sync_live_cheetah_speed(&mut m, &l, cfg.cheetah_speed(), false);
        let c = swap_abs_operand(&mut m, l.cheetah_insn_va, CELL, l.two_f32_va);
        let d = swap_abs_operand(&mut m, l.clamp_insn_va, CELL, l.two_f32_va);
        (a, b, boost, again, restore, c, d, pipe)
    });
    assert_eq!(n, 0, "Ultra-Cheetah allocated {n} times");
    let (steps, extra_rr, pipe_dt, ran, slow_steps) = r.7;
    assert_eq!((steps, extra_rr), (1, 3), "8.0 live speed, dt 0.128");
    assert_eq!(pipe_dt.to_bits(), 0.128f32.to_bits());
    assert_eq!(ran, 3);
    assert_eq!(calls.n, 3 * 8, "size, at, refresh, route x 2 lists");
    assert_eq!(slow_steps, 3, "dt 2.0 -> ceil(2.0 / 0.95)");
    let st = sub.stats.snapshot();
    assert_eq!(
        (st.boosted_calls, st.phase_splits, st.extra_rr_runs),
        (2, 1, 3)
    );
    let r = (r.0, r.1, r.2, r.3, r.4, r.5, r.6);
    assert_eq!(
        r,
        (
            Ok(()),
            Ok(()),
            LiveSpeedOutcome::Boosted,
            LiveSpeedOutcome::Unchanged,
            LiveSpeedOutcome::Restored,
            Ok(()),
            Ok(())
        )
    );
    assert_eq!(m.read_pod::<f32>(APP + 0x184), Some(2.0));
}

/// Phase 3a live `0x733df0` bus de-clumping hook path (`before_dispatch_to_waypoint`,
/// `after_dispatch_to_waypoint`, `Sc13BusStatus::capture`) must never touch the
/// heap once configured — including for large simulator `trans_idx` (e.g. 12k+).
#[test]
fn bus_dispatch_live_hook_path_is_allocation_free() {
    const BUSES: u32 = 16;
    const STOPS: u32 = 12;
    const BASE_TRANS_IDX: u32 = 12_000;
    const N_TRANS: u32 = BASE_TRANS_IDX + BUSES + 4;
    let l = BusLayout::EA_10_3_6_0;
    let car_handler = EA_APP_10_3_6_0.car_handler_id;
    let veh_vtable = EA_APP_10_3_6_0.classes[0].vtable;

    let veh = 0x1100_0000u32;
    let sim = 0x1200_0000u32;
    let content = 0x1300_0000u32;
    let gen_base = 0x1400_0000u32;
    let trans_base = 0x1500_0000u32;
    let deque_map = 0x1600_0000u32;
    let blocks_base = 0x1700_0000u32;

    // Test-side setup allocates; not counted.
    let mut mem = SparseMemory::new();
    mem.map_zeroed(veh, 0x100);
    mem.poke(veh, veh_vtable);
    mem.poke(veh + l.vehicle_handler_offset, car_handler);
    mem.poke(veh + l.vehicle_sim_offset, sim);

    mem.map_zeroed(sim, 0x1700);
    mem.poke(sim, l.sim_vtable);
    mem.poke(sim + l.sim_content_offset, content);
    mem.poke(sim + l.sim_trans_gen_vec_offset, gen_base);
    mem.poke(sim + l.sim_trans_gen_vec_offset + 4, gen_base + N_TRANS * 4);
    mem.poke(sim + l.sim_trans_base_offset, trans_base);

    mem.map_zeroed(gen_base, (N_TRANS * 4) as usize);
    mem.map_zeroed(trans_base, (N_TRANS * l.trans_stride) as usize);

    let car_mid = fnv1_lower(b"cart1");
    let entries = [car_mid, MID_BUS_T1, MID_BUS_T2, MID_COACH_T2];
    let stride = l.transport_entry_stride;
    let blen = l.transport_entry_block_len;
    let bbytes = stride * blen;
    mem.map_zeroed(deque_map, 8);
    for b in 0..2u32 {
        let blk = blocks_base + b * 0x1000;
        mem.map_zeroed(blk, bbytes as usize);
        mem.poke(deque_map + b * 4, blk);
    }
    for (ei, &mid) in entries.iter().enumerate() {
        let blk = blocks_base + (ei as u32 / blen) * 0x1000;
        mem.poke(
            blk + (ei as u32 % blen) * stride + l.transport_entry_mid_offset,
            mid,
        );
    }
    mem.map_zeroed(content, 0x300);
    mem.poke(content, l.content_vtable);
    // Begin iterator at block 0 slot 0; end iterator at block 1 slot 0 (4 entries).
    let blk0 = blocks_base;
    let blk1 = blocks_base + 0x1000;
    mem.poke(
        content + l.transport_entries_begin_offset,
        [blk0, blk0, blk0 + bbytes, deque_map],
    );
    mem.poke(
        content + l.transport_entries_end_offset,
        [blk1, blk1, blk1 + bbytes, deque_map + 4],
    );

    let agent = |i: u32| 0x2000_0000 + i * 0x1000;
    let q_base = |i: u32| agent(i) + 0x400;
    let item_stride = size_of::<WaypointQueueItem>() as u32;
    for i in 0..=BUSES {
        let tidx = BASE_TRANS_IDX + i;
        mem.poke(gen_base + tidx * 4, 2u32);
        // i == BUSES is a non-bus car (entry 0); 0..BUSES rotate bus entries 1..=3.
        let entry = if i == BUSES { 0 } else { 1 + (i % 3) };
        mem.poke(trans_base + tidx * l.trans_stride, entry);
        mem.map_zeroed(agent(i), 0x200);
        mem.map_zeroed(q_base(i), (STOPS * item_stride) as usize);
    }

    let push_itinerary = |mem: &mut SparseMemory, i: u32, round: u32| {
        for k in 0..STOPS {
            let id = 100 + (k + round) % STOPS;
            let it = WaypointQueueItem {
                waypoint_id: id,
                half_edge: (id * 2) as i32,
                flags: 1,
            };
            assert!(mem.write_pod(q_base(i) + k * item_stride, it));
        }
        let vec = EngineVec {
            first: q_base(i),
            last: q_base(i) + STOPS * item_stride,
            end: q_base(i) + STOPS * item_stride,
        };
        assert!(mem.write_pod(agent(i) + l.agent_queue_offset, vec));
    };

    let shared = BusShared::new();
    let target = BusTarget {
        layout: l,
        car_handler,
        vehicle_vtable: veh_vtable,
    };
    assert!(shared.configure(target, BusDispatchConfig::load_aware()));
    shared.set_enabled(true);

    let (mut promoted, mut kept, mut non_bus, mut bypassed) = (0u64, 0u64, 0u64, 0u64);
    for round in 0..30u32 {
        for i in 0..=BUSES {
            push_itinerary(&mut mem, i, round);
            let call = BusDispatchCall {
                veh,
                agent: agent(i),
                rec: 0x1900_0000,
                trans_idx: (BASE_TRANS_IDX + i) as i32,
            };
            let tripped = (round + i) % 19 == 0;
            let ((decision, status), allocs) = counted(|| {
                let d = before_dispatch_to_waypoint(&shared, tripped, &mut mem, &call);
                after_dispatch_to_waypoint(&shared, &d, (round + i) % 7 != 0);
                let s = Sc13BusStatus::capture(&shared, 1, 0);
                (d, s)
            });
            assert_eq!(allocs, 0, "round {round}/{i} allocated {allocs} times");
            assert_eq!((status.size, status.version), (96, 1));
            match decision {
                BusHookDecision::BusPromoted { .. } => promoted += 1,
                BusHookDecision::BusKept { .. } | BusHookDecision::BusNoAlternative { .. } => {
                    kept += 1;
                }
                BusHookDecision::NonBus { .. } => non_bus += 1,
                BusHookDecision::Bypassed => bypassed += 1,
                other => panic!("unexpected decision at {round}/{i}: {other:?}"),
            }
        }
    }
    assert!(
        promoted > 0 && kept > 0 && non_bus > 0 && bypassed > 0,
        "promoted={promoted} kept={kept} non_bus={non_bus} bypassed={bypassed}"
    );
    let st = Sc13BusStatus::capture(&shared, 1, 0);
    assert_eq!(st.errors, 0);
    assert_eq!(st.promoted, promoted);
    assert_eq!(st.kept, kept);
    assert_eq!(st.non_bus_skipped, non_bus);
    assert_eq!(st.bypassed, bypassed);
}

/// Phase 3c (§29.3) OD persistence hot paths: `on_car_spawn`, `on_reserve_stops`,
/// `next_hop_for_pinned` (both route-cache hits AND reverse-Dijkstra misses / LRU
/// evictions), stale-stamp rejection, full-target fallback, and `status()` must
/// never touch the heap in steady state.
#[test]
fn od_persist_hot_paths_are_allocation_free() {
    use sim_runtime::od_persist::{
        CargoMap, OdMode, OdPersistConfig, OdPersistController, PickSteer, PinnedCosts,
        ReserveDecision, ReserveStopsRequest, SpawnDecision, SpawnRequest, SteerDecision,
        UnitEndpoint,
    };
    use traffic_solver::graph::{EdgeHandle, EdgeSpec, TopologyEditor};
    use traffic_solver::od_matcher::{
        BuildingHandle, EducationTier, Residence, Workplace, WorkplaceKind,
    };

    // Build a small 2x4 grid road network (test-side setup, uncounted).
    let mut ed = TopologyEditor::new(1);
    let mut nodes = Vec::new();
    for y in 0..2 {
        for x in 0..4 {
            nodes.push(ed.add_node((x * 100) as f32, (y * 100) as f32).unwrap());
        }
    }
    let idx = |x: usize, y: usize| nodes[y * 4 + x];
    for y in 0..2 {
        for x in 0..3 {
            ed.add_edge(EdgeSpec::road(idx(x, y), idx(x + 1, y), 100.0, 50))
                .unwrap();
            ed.add_edge(EdgeSpec::road(idx(x + 1, y), idx(x, y), 100.0, 50))
                .unwrap();
        }
    }
    for x in 0..4 {
        ed.add_edge(EdgeSpec::road(idx(x, 0), idx(x, 1), 100.0, 50))
            .unwrap();
        ed.add_edge(EdgeSpec::road(idx(x, 1), idx(x, 0), 100.0, 50))
            .unwrap();
    }
    let graph = ed.freeze().unwrap();
    let n_edges = graph.slot_count();
    assert!(n_edges >= 16);

    const CARGO_OUT: u16 = 10;
    const CARGO_RET: u16 = 20;
    let cfg = OdPersistConfig {
        enabled: true,
        mode: OdMode::VanillaPlus,
        max_transactions: 512,
        max_units: 64,
        max_assignments: 256,
        route_cache_slots: 3, // small so we exercise LRU evictions too!
        max_graph_edges: 64,
        cargo_map: CargoMap::new([CARGO_OUT, 11, 12], [CARGO_RET, 21, 22]),
        ..OdPersistConfig::default()
    };

    let (mut ctrl, init_allocs) = counted(|| OdPersistController::new(cfg));
    assert!(init_allocs > 0, "new() pre-allocates every table");

    // Cold-path setup: populate 4 residences and 4 workplaces on distinct edges.
    let residences: Vec<Residence> = (0..4u32)
        .map(|i| Residence {
            id: BuildingHandle {
                slot: i,
                generation: 1,
            },
            edge: EdgeHandle::INVALID,
            pos: [(i as i32) * 100, 0],
            workers: [8, 0, 0],
            education: EducationTier::HighSchool,
            students: 0,
        })
        .collect();
    let workplaces: Vec<Workplace> = (0..4u32)
        .map(|j| Workplace {
            id: BuildingHandle {
                slot: 10 + j,
                generation: 1,
            },
            edge: EdgeHandle::INVALID,
            pos: [(j as i32) * 100, 100],
            jobs: [8, 0, 0],
            kind: WorkplaceKind::Commercial,
            requires_educated: false,
        })
        .collect();
    let mut endpoints = Vec::new();
    for i in 0..4u32 {
        endpoints.push(UnitEndpoint::live(i, 1, 100 + i, (i * 2) as i32));
        endpoints.push(UnitEndpoint::live(10 + i, 1, 200 + i, ((4 + i) * 2) as i32));
    }
    ctrl.rebuild_vanilla_plus(&residences, &workplaces, &endpoints)
        .unwrap();
    let ((), sync_allocs) = counted(|| ctrl.sync_route_graph_identity(&graph));
    assert_eq!(
        sync_allocs, 0,
        "sync_route_graph_identity must not allocate"
    );

    let (mut pinned, mut matched, mut filtered, mut steered, mut fallbacks) = (0u64, 0, 0, 0, 0);
    for step in 0..200u32 {
        let trans_idx = step % 256;
        let tick = 1000 + step;
        let is_return = step % 2 == 1;
        let src = if is_return { 10 + (step % 4) } else { step % 4 };
        let cargo = if is_return { CARGO_RET } else { CARGO_OUT };
        let full_now = step >= 180;
        let mut cap = |_wp: u32, _he: i32| Some(if full_now { 0 } else { 4 });

        let ((sd, rd_other, rd_match, steer, st), allocs) = counted(|| {
            let sd = ctrl.on_car_spawn(
                &SpawnRequest {
                    trans_idx,
                    created_tick: tick,
                    source_unit: src,
                    cargo_id: cargo,
                },
                &mut cap,
            );
            let (rd_other, rd_match, steer) = match sd {
                SpawnDecision::Pinned(pin) => {
                    let other_link = ((pin.target_link_end as u32 >> 1) + 1) % (n_edges / 2);
                    let rd_other = ctrl.on_reserve_stops(
                        &ReserveStopsRequest {
                            trans_idx,
                            created_tick: tick,
                            link: other_link,
                            dir: 0,
                            candidate_wp: None,
                        },
                        &mut cap,
                    );
                    let steer =
                        ctrl.next_hop_for_pinned(trans_idx, tick, (other_link * 2) as i32, &graph);
                    if let SteerDecision::Steer { next_link_end, .. } = steer {
                        // Live-cost feed on the pricing cadence: the next
                        // lookup refreshes the cached field in place.
                        if step % 16 == 0 {
                            let rc = ctrl.route_cache_mut();
                            rc.set_live_extra(0, (step % 5) as f32 * 10.0);
                            rc.bump_cost_epoch();
                        }
                        // Second hop on the same target exercises the route-cache hit path.
                        let _ = ctrl.next_hop_for_pinned(trans_idx, tick, next_link_end, &graph);
                        // §34.4 PickNext substitution + H_i target costs.
                        let cur = (other_link * 2) as i32;
                        let cands = [next_link_end, cur ^ 1, -1, -1];
                        let ps = ctrl.steer_pick(trans_idx, tick, cur, &cands, cur ^ 1, &graph);
                        assert!(matches!(ps, PickSteer::Override(_) | PickSteer::Keep));
                        let mut costs = [0.0f32; 4];
                        let pc = ctrl.pinned_costs(
                            trans_idx,
                            tick,
                            cur,
                            &cands,
                            2,
                            next_link_end,
                            &mut costs,
                            &graph,
                        );
                        assert!(matches!(pc, PinnedCosts::Steered { .. }));
                    }
                    let rd_match = ctrl.on_reserve_stops(
                        &ReserveStopsRequest {
                            trans_idx,
                            created_tick: tick,
                            link: (pin.target_link_end as u32) >> 1,
                            dir: (pin.target_link_end as u32) & 1,
                            candidate_wp: Some(pin.target_wp),
                        },
                        &mut cap,
                    );
                    // Also exercise stale-stamp recycled lookup & trip completion.
                    let _ = ctrl.on_reserve_stops(
                        &ReserveStopsRequest {
                            trans_idx,
                            created_tick: tick + 9999,
                            link: 0,
                            dir: 0,
                            candidate_wp: None,
                        },
                        &mut cap,
                    );
                    ctrl.on_trip_finished(trans_idx);
                    (rd_other, rd_match, steer)
                }
                _ => (
                    ReserveDecision::PassThroughVanilla,
                    ReserveDecision::PassThroughVanilla,
                    SteerDecision::PassThroughVanilla,
                ),
            };
            let st = ctrl.status(4);
            (sd, rd_other, rd_match, steer, st)
        });
        assert_eq!(allocs, 0, "od_persist step {step} allocated {allocs} times");
        assert_eq!({ st.size }, 232);
        match sd {
            SpawnDecision::Pinned(_) => pinned += 1,
            SpawnDecision::FullTargetFallback { .. } => fallbacks += 1,
            _ => {}
        }
        if rd_other == ReserveDecision::RejectOtherStop {
            filtered += 1;
        }
        if matches!(rd_match, ReserveDecision::AllowTarget { .. }) {
            matched += 1;
        }
        if matches!(
            steer,
            SteerDecision::Steer { .. } | SteerDecision::AtTarget { .. }
        ) {
            steered += 1;
        }
    }

    assert!(pinned > 100 && matched > 100 && filtered > 100 && steered > 100 && fallbacks > 0);
    assert!(
        ctrl.route_cache().cache_hits() > 0
            && ctrl.route_cache().evictions() > 0
            && ctrl.route_cache().refreshes() > 0,
        "must exercise route cache hits ({}), live-cost refreshes ({}) and zero-alloc LRU evictions ({})",
        ctrl.route_cache().cache_hits(),
        ctrl.route_cache().refreshes(),
        ctrl.route_cache().evictions()
    );
    let ((), reset_allocs) = counted(|| {
        ctrl.begin_new_shift();
        ctrl.invalidate_routes();
        ctrl.reset_trip_pins();
    });
    assert_eq!(reset_allocs, 0, "shift/cache/pin resets must not allocate");
}

/// Phase 3c live wrappers (`SelectKey` pin with the live cargo / capacity
/// readers, `ScanStop` filter with the agent-map lookup and reject budget,
/// the `ShiftRefill` steering hook point, `Sc13OdStatus`, mirror sync,
/// per-city cargo-ID resolution) and the guarded straddling `E8`
/// displacement swap never touch the heap once `OdShared::configure`
/// pre-allocated the controller.
#[test]
fn od_persist_live_hook_wrappers_are_allocation_free() {
    use sim_runtime::hooks::swap_call_rel32;
    use sim_runtime::hyst_replan::PinnedSteer;
    use sim_runtime::mirror::{MirrorConfig, RoadMirror};
    use sim_runtime::od_persist::{
        CargoMap, OdMode, OdPersistConfig, OdRuntimeState, OdShared, OdSteer, PickDecision,
        PickNextCall, PinnedCosts, ReserveDecision, ScanStopCall, SelectKeyCall, SpawnDecision,
        SteerDecision, UnitEndpoint, after_pick_next, before_scan_stop, before_select_key,
        pinned_next_hop,
    };
    use sim_runtime::profiles::call_rel32;
    use sim_runtime::testkit::od::{
        CAR_IDS, MARKER_IDS, N_TRANS, OdWorld, VEH, WORKER_IDS, target,
    };

    /// Lists fixed candidates (the `pool->vt[0x1c]` stand-in).
    struct Cands([i32; 4], u32);
    impl sim_runtime::hyst_replan::HystEngine for Cands {
        fn get_pool(&mut self, _veh: u32, _key: u32) -> u32 {
            0
        }
        fn candidates(
            &mut self,
            _pool: u32,
            _link: u32,
            _dir: u32,
            keys: &mut [i32; 4],
            _costs: &mut [f32; 4],
        ) -> u32 {
            *keys = self.0;
            self.1
        }
        fn full_replan(
            &mut self,
            _call: &sim_runtime::hyst_replan::ShiftRefillCall,
            _rec: u32,
            _allow_u: bool,
        ) {
        }
    }
    use traffic_solver::graph::{EdgeHandle, EdgeSpec, TopologyEditor};
    use traffic_solver::od_matcher::{
        BuildingHandle, EducationTier, Residence, Workplace, WorkplaceKind,
    };

    // Test-side setup (uncounted): a 4-node corridor, one house, two jobs.
    let mut ed = TopologyEditor::new(1);
    let n: Vec<_> = (0..4)
        .map(|i| ed.add_node(i as f32 * 100.0, 0.0).unwrap())
        .collect();
    for w in n.windows(2) {
        ed.add_edge(EdgeSpec::road(w[0], w[1], 100.0, 50)).unwrap();
        ed.add_edge(EdgeSpec::road(w[1], w[0], 100.0, 50)).unwrap();
    }
    let graph = ed.freeze().unwrap();
    let shared = OdShared::new();
    let cfg = OdPersistConfig {
        mode: OdMode::VanillaPlus,
        max_transactions: 256,
        max_units: 64,
        max_assignments: 64,
        route_cache_slots: 2,
        max_graph_edges: 64,
        cargo_map: CargoMap::default(),
        ..OdPersistConfig::default()
    };
    let (ok, init_allocs) = counted(|| shared.configure(target(), cfg));
    assert!(ok && init_allocs > 0, "configure() pre-allocates");
    let res = |slot: u32, x: i32| Residence {
        id: BuildingHandle {
            slot,
            generation: 1,
        },
        edge: EdgeHandle::INVALID,
        pos: [x, 0],
        workers: [8, 0, 0],
        education: EducationTier::University,
        students: 0,
    };
    let job = |slot: u32, x: i32| Workplace {
        id: BuildingHandle {
            slot,
            generation: 1,
        },
        edge: EdgeHandle::INVALID,
        pos: [x, 0],
        jobs: [8, 0, 0],
        kind: WorkplaceKind::Commercial,
        requires_educated: false,
    };
    shared
        .try_with_state(|st| {
            st.graph = graph.clone();
            let OdRuntimeState { ctrl, graph, .. } = st;
            ctrl.sync_route_graph_identity(graph);
            ctrl.rebuild_vanilla_plus(
                &[res(1, 0)],
                &[job(11, 300), job(12, 100)],
                &[
                    UnitEndpoint::live(1, 1, 101, 1),
                    UnitEndpoint::live(11, 1, 201, 4),
                    UnitEndpoint::live(12, 1, 202, 2),
                ],
            )
            .unwrap();
        })
        .unwrap();
    shared.set_enabled(true);
    assert!(shared.set_steering(sim_runtime::testkit::hyst::target(), true));
    let mut w = OdWorld::new();
    // PickNext: the job pool (deque slot 1) with finite engine `g`.
    w.add_pool(5, 1, 10);
    w.set_pool_g(1, 2, 40.0);
    w.set_pool_g(1, 4, 40.0);
    let pool = OdWorld::pool_addr(1);
    for wp in [101, 201, 202] {
        w.set_waypoint(wp, 8, 1);
    }
    for i in 0..N_TRANS {
        w.add_trip(i, 1, 1000 + i, &[(WORKER_IDS[0], 1)]);
    }
    // The straddling `0x726f7e` ScanStop call site (displacement offset 7).
    const SITE: u32 = 0x0072_6f7e;
    const SCAN_STOP: u32 = 0x0072_4b30;
    let mut code = vec![0xccu8; 0x20];
    code[0xe] = 0xe8;
    code[0xf..0x13].copy_from_slice(&call_rel32(SITE, SCAN_STOP).to_le_bytes());
    w.mem.map(0x0072_6f70, code);
    let mirror = RoadMirror::new(MirrorConfig::default(), 1);
    // Per-city cargo-ID resolution (content DB scan) is heap-free too.
    let (map, allocs) = counted(|| shared.refresh_cargo_map(&w.mem, VEH));
    assert_eq!(allocs, 0, "cargo-ID resolution allocated {allocs} times");
    assert_eq!(map, Some(CargoMap::live(WORKER_IDS, CAR_IDS, MARKER_IDS)));

    let (mut pinned, mut filtered, mut matched, mut steered, mut picked) = (0u32, 0, 0, 0, 0);
    let mut sweeps = 0u32;
    for step in 0..300u32 {
        let idx = step % N_TRANS;
        // Test-side, uncounted: this trip's PickNext frame / path[0].
        let (frame, u_flag) = w.pick_frame(idx, 1 + step % 11, pool);
        w.set_path0(idx, (step % 7) as i16);
        // Test-side, uncounted: the far job fills up every 50th step.
        w.set_waypoint(201, 8, if step % 50 == 49 { 8 } else { 1 });
        w.set_waypoint(202, 8, if step % 50 == 49 { 8 } else { 1 });
        let m = &w.mem;
        let (out, allocs) = counted(|| {
            let sd = before_select_key(
                &shared,
                step % 37 == 36,
                m,
                &SelectKeyCall {
                    veh: VEH,
                    trans_idx: idx,
                    force_curb: 0,
                },
            );
            let call = |wp: u32| ScanStopCall {
                veh: VEH,
                agent: OdWorld::agent(idx),
                entry: OdWorld::entry(wp),
                reserve: true,
            };
            // §36.5 [R1]: a `reserve == 0` probe passes straight through.
            let probe = before_scan_stop(
                &shared,
                false,
                m,
                &ScanStopCall {
                    reserve: false,
                    ..call(201)
                },
            );
            let a = before_scan_stop(&shared, false, m, &call(201));
            let b = before_scan_stop(&shared, false, m, &call(202));
            let steer = pinned_next_hop(&shared, false, m, VEH, idx, 0);
            let mut costs = [0.0f32; 4];
            let hop = OdSteer {
                shared: &shared,
                mem: m,
                tripped: false,
            }
            .pinned_costs(VEH, idx, 0, &[2, 1, -1, -1], 2, 1, &mut costs);
            let pick = after_pick_next(
                &shared,
                false,
                m,
                &mut Cands([2, 4, -1, -1], 2),
                &PickNextCall {
                    veh: VEH,
                    esi: OdWorld::agent(idx),
                    frame,
                    pool,
                    u_flag,
                    link: 0,
                    dir: 0,
                    vanilla: 4,
                },
            );
            let st = shared.status(6, 0);
            let synced = shared.sync_with_mirror(&mirror);
            let again = shared.refresh_cargo_map(m, VEH);
            // Main-thread pin sweep (runs every PIN_SWEEP_TICKS calls).
            let swept = shared.sweep_pins(m, VEH);
            shared.try_with_state(|s| s.ctrl.on_trip_finished(idx));
            (sd, a, b, steer, hop, pick, st, synced, again, probe, swept)
        });
        assert_eq!(allocs, 0, "od live step {step} allocated {allocs} times");
        let (sd, a, b, steer, hop, pick, st, synced, again, probe, swept) = out;
        sweeps += u32::from(swept.is_some());
        assert_eq!(probe, ReserveDecision::PassThroughVanilla, "probe");
        picked += u32::from(matches!(pick, PickDecision::Override(2)));
        assert!(matches!(
            hop,
            PinnedCosts::Steered { .. } | PinnedCosts::NotPinned
        ));
        assert!(synced && st.is_some() && again.is_none());
        pinned += u32::from(matches!(sd, SpawnDecision::Pinned(_)));
        // Vanilla+ binds the near job (wp 202): one entry is the target,
        // the other is filtered (`al = 0`).
        for d in [a, b] {
            filtered += u32::from(d == ReserveDecision::RejectOtherStop);
            matched += u32::from(matches!(d, ReserveDecision::AllowTarget { .. }));
        }
        steered += u32::from(matches!(steer, SteerDecision::Steer { .. }));
        if step % 40 == 39 {
            // New shift (cold path, uncounted).
            shared.try_with_state(|s| s.ctrl.begin_new_shift());
        }
    }
    assert!(
        pinned > 0 && filtered > 0 && matched > 0 && steered > 0 && picked > 0,
        "{pinned} {filtered} {matched} {steered} {picked}"
    );
    assert!(sweeps >= 4, "the pin sweep ran {sweeps} times");
    let (r, allocs) = counted(|| {
        let a = swap_call_rel32(
            &mut w.mem,
            SITE,
            call_rel32(SITE, SCAN_STOP),
            call_rel32(SITE, 0x1000_5000),
        );
        let b = swap_call_rel32(
            &mut w.mem,
            SITE,
            call_rel32(SITE, 0x1000_5000),
            call_rel32(SITE, SCAN_STOP),
        );
        (a, b)
    });
    assert_eq!(r, (Ok(()), Ok(())));
    assert_eq!(
        allocs, 0,
        "guarded straddling call swap allocated {allocs} times"
    );
}

/// Phase 3c §34 live roster: once the first build sized the scratch
/// buffers, a dirty-triggered rebuild (pool waypoint map, unit roles, R + W
/// reverse fields, VMT-safe matching, CSR load) and the pricing-cadence
/// live-cost feed never touch the heap.
#[test]
fn od_persist_roster_rebuild_and_live_cost_feed_are_allocation_free() {
    use sim_runtime::mirror::EngineVec;
    use sim_runtime::od_persist::{OdMode, OdPersistConfig, OdRuntimeState, OdShared};
    use sim_runtime::testkit::od::{
        JOBS_IDS, NEEDED_IDS, OdWorld, RESIDENT_IDS, VEH, WORKER_IDS, target,
    };
    use traffic_solver::graph::{EdgeSpec, TopologyEditor};

    // Ring n0..n3 + diagonal (test-side, uncounted).
    let mut ed = TopologyEditor::new(1);
    let n: Vec<_> = [(0.0, 0.0), (100.0, 0.0), (100.0, 100.0), (0.0, 100.0)]
        .iter()
        .map(|&(x, y)| ed.add_node(x, y).unwrap())
        .collect();
    for (a, b) in [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)] {
        ed.add_edge(EdgeSpec::road(n[a], n[b], 100.0, 50)).unwrap();
        ed.add_edge(EdgeSpec::road(n[b], n[a], 100.0, 50)).unwrap();
    }
    let graph = ed.freeze().unwrap();
    let shared = OdShared::new();
    let cfg = OdPersistConfig {
        mode: OdMode::VanillaPlus,
        max_transactions: 64,
        max_units: 64,
        max_assignments: 64,
        route_cache_slots: 4,
        max_graph_edges: 64,
        ..OdPersistConfig::default()
    };
    assert!(shared.configure(target(), cfg));
    shared
        .try_with_state(|st| {
            st.graph = graph.clone();
            let OdRuntimeState { ctrl, graph, .. } = st;
            ctrl.sync_route_graph_identity(graph);
        })
        .unwrap();
    shared.set_enabled(true);
    let mut w = OdWorld::new();
    w.add_pool(3, 0, 10);
    w.add_pool(5, 1, 10);
    w.add_stop(3, 0, 0, 0, 101, 1);
    w.add_stop(3, 0, 3, 0, 102, 2);
    w.add_stop(5, 1, 1, 0, 202, 12);
    w.add_stop(5, 1, 2, 0, 201, 11);
    w.add_unit(1, &[(RESIDENT_IDS[0], 4, 4)], &[101]);
    w.add_unit(2, &[(RESIDENT_IDS[0], 3, 4)], &[102]);
    w.add_unit(12, &[(JOBS_IDS[0], 2, 9), (NEEDED_IDS[0], 1, 9)], &[202]);
    w.add_unit(11, &[(JOBS_IDS[0], 8, 9), (NEEDED_IDS[0], 1, 9)], &[201]);
    assert_eq!(
        shared
            .refresh_cargo_map(&w.mem, VEH)
            .map(|m| m.outbound_workers),
        Some(WORKER_IDS)
    );
    // First build sizes every scratch buffer (allowed to allocate).
    let first = shared.maintain_roster(&w.mem, VEH).unwrap().unwrap();
    assert_eq!(
        (first.residences, first.workplaces, first.wp_mapped),
        (2, 2, 4)
    );
    assert!(first.outbound > 0 && first.returns > 0);
    // Extra-cost vectors for the live-cost feed (5 links per direction).
    const EXTRA: u32 = 0x3300_0000;
    w.mem.map_zeroed(EXTRA, 0x40);
    for i in 0..5u32 {
        w.mem.poke(EXTRA + i * 4, i as f32 * 25.0);
    }
    let extra = [
        EngineVec {
            first: EXTRA,
            last: EXTRA + 20,
            end: EXTRA + 20,
        },
        EngineVec {
            first: EXTRA + 0x20,
            last: EXTRA + 0x34,
            end: EXTRA + 0x34,
        },
    ];
    for round in 0..4 {
        // Uncounted: 16 dirty units arm a rebuild, skip the interval.
        shared
            .try_with_state(|st| {
                for u in 40..56 {
                    st.ctrl.mark_unit_bulldozed(u);
                }
                st.roster_wait = 0;
            })
            .unwrap();
        let ((fed, rebuilt), allocs) = counted(|| {
            let fed = shared.update_live_costs(&w.mem, extra, 5);
            (fed, shared.maintain_roster(&w.mem, VEH))
        });
        assert_eq!(allocs, 0, "roster round {round} allocated {allocs} times");
        assert!(fed);
        let r = rebuilt.expect("dirty rebuild ran").expect("builds");
        assert_eq!((r.outbound, r.returns), (first.outbound, first.returns));
    }
    let s = shared.status(2, 0).unwrap();
    assert_eq!({ s.roster_builds }, 5);
}

/// §36.4 purpose-typed pools: once the first live build sized the scratch
/// buffers, the `SelectKey` hot path (multi-pool weighted round-robin with
/// the in-place `rec92 + 0xc` promotion, the `2677` bypass, recording a new
/// return pool group, the bounded mismatch diagnostic and its drain) and a
/// group-aware rebuild (live agent-map seeding walk included) never touch
/// the heap.
#[test]
fn od_persist_purpose_typed_pools_are_allocation_free() {
    use sim_runtime::od_persist::{
        OdMode, OdPersistConfig, OdRuntimeState, OdShared, SelectKeyCall, SpawnDecision,
        after_select_key, before_select_key, before_select_key_mut,
    };
    use sim_runtime::testkit::od::typed::{
        H1, J1, K_EMPTY, K_FUNNEL, K_JOB_A, K_JOB_B, K_RES_FALLBACK, K_RES_OTHER, K_RET_A, K_RET_B,
        OUT_W1, RET_W1, build, ring_graph, slot,
    };
    use sim_runtime::testkit::od::{OdWorld, VEH, target};

    let shared = OdShared::new();
    let cfg = OdPersistConfig {
        mode: OdMode::VanillaPlus,
        max_transactions: 64,
        max_units: 64,
        max_assignments: 256,
        route_cache_slots: 4,
        max_graph_edges: 64,
        ..OdPersistConfig::default()
    };
    assert!(shared.configure(target(), cfg));
    shared
        .try_with_state(|st| {
            st.graph = ring_graph();
            let OdRuntimeState { ctrl, graph, .. } = st;
            ctrl.sync_route_graph_identity(graph);
        })
        .unwrap();
    shared.set_enabled(true);
    assert!(shared.set_steering(sim_runtime::testkit::hyst::target(), true));
    let mut w = OdWorld::new();
    build(&mut w);
    assert!(shared.refresh_cargo_map(&w.mem, VEH).is_some());
    let job_keys = [K_JOB_A, K_JOB_B, K_RES_FALLBACK, K_FUNNEL];
    w.set_rec_keys(1, &job_keys, K_JOB_A);
    w.add_trip(1, H1, 900, &OUT_W1);
    // First build sizes every scratch buffer (allowed to allocate).
    let first = shared.maintain_roster(&w.mem, VEH).unwrap().unwrap();
    assert_eq!(first.groups_out, [1, 0, 0]);
    // Test-side, uncounted: outbound, `2677` and return trips.
    for idx in 10..18u32 {
        w.set_rec_keys(idx, &job_keys, 0);
        w.add_trip(idx, H1, 1000 + idx, &OUT_W1);
    }
    w.set_rec_keys(2, &[K_RES_OTHER, K_EMPTY, K_FUNNEL], 0);
    w.add_trip(2, H1, 901, &OUT_W1);
    w.set_rec_keys(20, &[K_RET_A, K_RET_B, K_FUNNEL], 0);
    w.add_trip(20, J1, 2000, &RET_W1);
    // A worker leaving a workplace for another job (a job pool among the
    // candidates): unclassified, return-traced.
    w.set_rec_keys(21, &[K_JOB_B, K_RET_A, K_FUNNEL], 0);
    w.add_trip(21, J1, 2001, &OUT_W1);
    // §36.7: the same cargo offered home pools only is the marker-less
    // evening commute.
    w.set_rec_keys(22, &[K_RET_A, K_RET_B, K_FUNNEL], 0);
    w.add_trip(22, J1, 2002, &OUT_W1);
    let call = |idx: u32| SelectKeyCall {
        veh: VEH,
        trans_idx: idx,
        force_curb: 0,
    };
    let ((pinned, bypassed, ret, drained, traced, status, ret_diag), allocs) = counted(|| {
        let mut pinned = 0u32;
        for idx in 10..18u32 {
            // The full stub sequence: promotion before the pin, vanilla
            // SelectKey (even: spawned, odd: `al == 0`), swap-back / cancel.
            let (d, undo) = before_select_key_mut(&shared, false, &mut w.mem, &call(idx));
            let _ = after_select_key(&shared, &mut w.mem, &undo, u32::from(idx % 2 == 0));
            pinned += u32::from(matches!(d, SpawnDecision::Pinned(_)));
        }
        let bypassed = before_select_key(&shared, false, &w.mem, &call(2));
        let ret = before_select_key(&shared, false, &w.mem, &call(20));
        let unclassified = before_select_key(&shared, false, &w.mem, &call(21));
        let keyed_ret = before_select_key(&shared, false, &w.mem, &call(22));
        let drained = shared.drain_pool_mismatch_diags(|_| {});
        let traced = shared.drain_sk_trace(|_| {});
        let mut ret_lines = [0u32; 4];
        let ret_traced = shared.drain_ret_trace(|t| {
            if let Some(s) = ret_lines.iter_mut().find(|s| **s == 0) {
                *s = t.trans_idx;
            }
        });
        let status = (shared.status(10, 0), shared.select_diag());
        let ret_diag = (
            (unclassified, keyed_ret),
            ret_traced,
            ret_lines,
            shared.unclassified_diag(),
        );
        (pinned, bypassed, ret, drained, traced, status, ret_diag)
    });
    assert_eq!(
        allocs, 0,
        "typed-pool SelectKey path allocated {allocs} times"
    );
    assert_eq!((pinned, drained), (8, 0));
    assert!(traced > 0 && status.0.is_some());
    assert_eq!(status.1.sk_calls, status.1.exits_total());
    assert_eq!(status.1.spawn_cancels, 4, "odd spawns failed");
    assert_eq!(status.1.swap_backs, status.1.swap_writes);
    assert_eq!(bypassed, SpawnDecision::Bypassed);
    assert!(matches!(ret, SpawnDecision::Pinned(p) if p.is_return_trip));
    // Return-trip diagnostics: the marker return (20), the job-bound
    // workplace worker (21, unclassified) and the marker-less return (22)
    // are all in the second ring, and bucketed.
    let ((unclassified, keyed_ret), ret_traced, ret_lines, u) = ret_diag;
    assert_eq!(unclassified, SpawnDecision::Bypassed);
    assert!(matches!(keyed_ret, SpawnDecision::Pinned(p) if p.is_return_trip));
    assert_eq!((ret_traced, &ret_lines[..3]), (3, &[20u32, 21, 22][..]));
    assert_eq!((u.wp_with_worker, u.total()), (1, 1));
    assert_eq!(
        shared.try_with_state(|st| st.ctrl.topology().is_dirty()),
        Some(true)
    );
    // The learned return group's rebuild (uncounted: sizes group buffers).
    let second = loop {
        if let Some(r) = shared.maintain_roster(&w.mem, VEH) {
            break r.unwrap();
        }
    };
    assert_eq!(second.groups_ret, [1, 0, 0]);
    for round in 0..3 {
        // Uncounted: 16 dirty units arm a rebuild, skip the interval.
        shared
            .try_with_state(|st| {
                for u in 40..56 {
                    st.ctrl.mark_unit_bulldozed(u);
                }
                st.roster_wait = 0;
            })
            .unwrap();
        let (r, allocs) = counted(|| shared.maintain_roster(&w.mem, VEH));
        assert_eq!(allocs, 0, "typed rebuild {round} allocated {allocs} times");
        let r = r.expect("dirty rebuild ran").expect("builds");
        assert_eq!(
            (r.outbound, r.returns, r.groups_out, r.groups_ret),
            (second.outbound, second.returns, [1, 0, 0], [1, 0, 0])
        );
    }
    // Mismatch (only the full job pool 921 offered) + bounded diagnostic.
    w.mem.poke(OdWorld::pool_addr(slot(K_JOB_B)) + 0x30, 0i32);
    w.set_rec_keys(30, &[K_JOB_B, K_RES_FALLBACK, K_FUNNEL], 0);
    w.add_trip(30, H1, 3000, &OUT_W1);
    let ((d, n), allocs) = counted(|| {
        let d = before_select_key(&shared, false, &w.mem, &call(30));
        let mut n = 0usize;
        shared.drain_pool_mismatch_diags(|diag| n += diag.cands().len());
        (d, n)
    });
    assert_eq!(allocs, 0, "mismatch diagnostic allocated {allocs} times");
    assert_eq!((d, n), (SpawnDecision::PoolMismatch, 3));
    // Stage 1c (05:48 -> 06:00): an empty-at-build pool (304) now has free
    // places; a commuter offered no target group marks the roles stale and
    // the debounced stale-role rebuild runs, all without touching the heap.
    w.mem.poke(OdWorld::pool_addr(slot(K_EMPTY)) + 0x30, 5i32);
    w.set_rec_keys(31, &[K_EMPTY, K_FUNNEL], 0);
    w.add_trip(31, H1, 3001, &OUT_W1);
    let ((d, stale, traced, rebuilt), allocs) = counted(|| {
        let d = before_select_key(&shared, false, &w.mem, &call(31));
        let stale = shared.try_with_state(|st| st.ctrl.topology().roles_stale());
        let mut traced = false;
        shared.drain_sk_trace(|t| traced |= t.trans_idx == 31 && t.roles_stale);
        let mut rebuilt = None;
        for _ in 0..=sim_runtime::od_persist::ROSTER_STALE_REBUILD_TICKS {
            if let Some(r) = shared.maintain_roster(&w.mem, VEH) {
                rebuilt = Some(r);
                break;
            }
        }
        (d, stale, traced, rebuilt)
    });
    assert_eq!(
        allocs, 0,
        "stale-role mark + rebuild allocated {allocs} times"
    );
    assert_eq!(
        (d, stale, traced),
        (SpawnDecision::Bypassed, Some(true), true)
    );
    let r = rebuilt.expect("stale-role rebuild ran").expect("builds");
    assert_eq!((r.roles_stale_hits, r.roles_stale_rebuilds), (1, 1));
}

/// §36.4 Phase 3a live city-bus de-clump: per-city `bust1` / `bust2`
/// resolution, the `ScanStop` clump redirect (pool scan, idle-stop ranking
/// on the live route field, pin), pinned rejects / target accept, the
/// `PickNext` bus steering and the queued-episode release never touch the
/// heap once `configure()` pre-allocated.
#[test]
fn bus_declump_scan_stop_and_pick_next_paths_are_allocation_free() {
    use sim_runtime::bus_dispatch::{BusHookStats, BusLayout};
    use sim_runtime::od_persist::{
        OdPersistConfig, OdRuntimeState, OdShared, PickDecision, PickNextCall, ReserveDecision,
        ScanStopCall, after_pick_next, before_scan_stop_with,
    };
    use sim_runtime::testkit::od::typed::ring_graph;
    use sim_runtime::testkit::od::{BUS_T1_ENTRY, BUS_T2_ENTRY, OdWorld, VEH, target};

    struct Cands([i32; 4], u32);
    impl sim_runtime::hyst_replan::HystEngine for Cands {
        fn get_pool(&mut self, _veh: u32, _key: u32) -> u32 {
            0
        }
        fn candidates(
            &mut self,
            _pool: u32,
            _link: u32,
            _dir: u32,
            keys: &mut [i32; 4],
            _costs: &mut [f32; 4],
        ) -> u32 {
            *keys = self.0;
            self.1
        }
        fn full_replan(
            &mut self,
            _call: &sim_runtime::hyst_replan::ShiftRefillCall,
            _rec: u32,
            _allow_u: bool,
        ) {
        }
    }

    const HUB: u32 = 175;
    const IDLE_A: u32 = 310;
    const IDLE_B: u32 = 311;
    const CAP: i32 = 125;
    // Test-side setup (uncounted).
    let shared = OdShared::new();
    let cfg = OdPersistConfig {
        max_transactions: 128,
        max_units: 64,
        max_assignments: 64,
        route_cache_slots: 4,
        max_graph_edges: 64,
        ..OdPersistConfig::default()
    };
    let (ok, init_allocs) = counted(|| shared.configure(target(), cfg));
    assert!(ok && init_allocs > 0, "configure() pre-allocates");
    shared
        .try_with_state(|st| {
            st.graph = ring_graph();
            let OdRuntimeState { ctrl, graph, .. } = st;
            ctrl.sync_route_graph_identity(graph);
        })
        .unwrap();
    assert!(shared.set_steering(sim_runtime::testkit::hyst::target(), true));
    assert!(shared.arm_bus(BusLayout::EA_10_3_6_0, true));
    let mut w = OdWorld::new();
    w.add_pool(36, 0, 10);
    w.add_stop(36, 0, 4, 0, HUB, 342);
    w.add_stop(36, 0, 3, 0, IDLE_A, 343);
    w.add_stop(36, 0, 2, 0, IDLE_B, 344);
    for he in [7, 8] {
        w.set_pool_g(0, he, 50.0);
    }
    let pool = OdWorld::pool_addr(0);
    let stats = BusHookStats::new();
    let (entries, allocs) = counted(|| shared.refresh_bus_entries(&w.mem, VEH));
    assert_eq!(allocs, 0, "bus entry resolution allocated {allocs} times");
    assert_eq!(entries, Some([BUS_T1_ENTRY, BUS_T2_ENTRY]));

    let (mut redirected, mut rejected, mut steered, mut released) = (0u32, 0, 0, 0);
    for step in 0..200u32 {
        // Test-side, uncounted: a fresh bus episode every step.
        let idx = 1 + step % 8;
        let entry = if step % 2 == 0 {
            BUS_T1_ENTRY
        } else {
            BUS_T2_ENTRY
        };
        w.add_transport_trip(idx, entry, 1000 + step);
        w.set_waypoint(HUB, CAP, 41);
        w.set_waypoint(IDLE_A, CAP, 0);
        w.set_waypoint(IDLE_B, CAP, i32::from(step % 3 == 0) * 7);
        w.set_path0(idx, (step % 5) as i16);
        let (frame, u_flag) = w.pick_frame(idx, 1 + step % 11, pool);
        let pick = PickNextCall {
            veh: VEH,
            esi: OdWorld::agent(idx),
            frame,
            pool,
            u_flag,
            link: 0,
            dir: 1,
            vanilla: 7,
        };
        let scan = |wp: u32| ScanStopCall {
            veh: VEH,
            agent: OdWorld::agent(idx),
            entry: OdWorld::entry(wp),
            reserve: true,
        };
        let m = &w.mem;
        let (out, allocs) = counted(|| {
            // §36.5 [R1]: a `reserve == 0` probe of the clumped hub is
            // never diverted (and creates no pin).
            let probe = before_scan_stop_with(
                &shared,
                Some(&stats),
                false,
                m,
                &ScanStopCall {
                    reserve: false,
                    ..scan(HUB)
                },
            );
            let clump = before_scan_stop_with(&shared, Some(&stats), false, m, &scan(HUB));
            let again = before_scan_stop_with(&shared, Some(&stats), false, m, &scan(HUB));
            let steer = after_pick_next(&shared, false, m, &mut Cands([7, 8, 0, -1], 3), &pick);
            let target = before_scan_stop_with(&shared, Some(&stats), false, m, &scan(IDLE_A));
            let snap = (
                shared.bus_declump_stats(),
                stats.snapshot(),
                shared.status(10, 0),
            );
            (clump, again, steer, target, snap, probe)
        });
        assert_eq!(
            allocs, 0,
            "bus declump step {step} allocated {allocs} times"
        );
        let (clump, again, steer, target, _, probe) = out;
        assert_eq!(probe, ReserveDecision::PassThroughVanilla, "probe");
        redirected += u32::from(clump == ReserveDecision::RejectOtherStop);
        rejected += u32::from(again == ReserveDecision::RejectOtherStop);
        steered += u32::from(matches!(steer, PickDecision::Override(8)));
        assert_eq!(target, ReserveDecision::PassThroughVanilla);
        // Test-side: vanilla queued the target; the next PickNext ends the
        // episode (counted).
        w.set_queue(idx, &[IDLE_A]);
        let m = &w.mem;
        let (end, allocs) =
            counted(|| after_pick_next(&shared, false, m, &mut Cands([7, 8, 0, -1], 3), &pick));
        assert_eq!(allocs, 0, "bus episode release allocated {allocs} times");
        released += u32::from(end == PickDecision::Vanilla);
        w.set_queue(idx, &[]);
    }
    assert!(
        redirected == 200 && rejected == 200 && steered == 200 && released == 200,
        "{redirected} {rejected} {steered} {released}"
    );
    assert_eq!(stats.snapshot().promoted, 200);
    assert_eq!(shared.select_diag().probe_skips, 200);
}

#[test]
fn car_step_plan_run_counters_and_hourly_window_are_allocation_free() {
    use sim_runtime::car_step::{
        CallTimes, CarStep, CarStepCalls, CarStepMode, GameClock, HourlyWindow, PlanKind,
    };
    use sim_runtime::frame_profile::FrameProfile;
    use sim_runtime::profiles::{CarStepLayout, ResolvedCarStep};
    /// Counts the game calls without allocating.
    #[derive(Default)]
    struct Calls {
        original: u32,
        cost: u32,
        substeps: u32,
        h_sum: f64,
    }
    impl CarStepCalls for Calls {
        fn original(&mut self, _dt: f32) {
            self.original += 1;
        }
        fn cost(&mut self, _f: u32) {
            self.cost += 1;
        }
        fn substep(&mut self, h: f32) {
            self.substeps += 1;
            self.h_sum += f64::from(h);
        }
    }
    const THIS: u32 = 0x2000_0000;
    const SIM: u32 = 0x3000_0000;
    let p = &EA_APP_10_3_6_0;
    let clock = GameClock::from_profile(p).unwrap();
    let vt = p.classes[0].vtable;
    let mut m = SparseMemory::new();
    m.map_zeroed(THIS, 0x400);
    m.poke(THIS, vt);
    m.poke(THIS + 0x30, p.car_handler_id);
    m.poke(THIS + clock.vehicle_sim_offset, SIM);
    m.map_zeroed(vt, 0x100);
    m.poke(vt + 0xFC, 0x0072_10B0u32);
    m.map_zeroed(SIM, 0x2000);
    m.poke(SIM, clock.sim_vtable);
    let l = CarStepLayout::EA_10_3_6_0;
    let r = ResolvedCarStep {
        layout: l,
        slot_addr: l.slot_va,
        original: l.car_step_va,
        vehicle_vtable: vt,
        handler_offset: 0x30,
        car_handler: p.car_handler_id,
    };
    let cs = CarStep::new();
    cs.bind(&r, CarStepMode::Split(2));
    cs.arm();
    let fp = FrameProfile::new();
    let mut win = HourlyWindow::new();
    let mut reports = 0u32;
    let mut calls = Calls::default();
    for frame in 0..2_000u32 {
        let minute = 60 + frame / 10;
        m.poke(SIM + clock.minutes_offset, minute);
        // Cheetah-like frames, a hitch every 100 frames, a zero-dt pause frame.
        let dt = match frame % 100 {
            0 => 0.25,
            50 => 0.0,
            _ => 0.023,
        };
        let mm = &m;
        let ((), allocs) = counted(|| {
            let plan = cs.plan(mm, THIS, dt, frame % 500 == 499);
            plan.run(dt, &mut calls);
            cs.stats.record(
                &plan,
                dt,
                CallTimes {
                    whole_ns: 10,
                    cost_ns: 20,
                    substep_ns: 30,
                    extra_ns: 0,
                },
            );
            fp.record(
                THIS,
                p.car_handler_id,
                dt,
                1_000,
                100,
                0,
                u64::from(frame) * 12,
            );
            if let Some(min) = clock.read(mm, THIS)
                && win.is_due(min)
            {
                let f = fp.snapshot_handler(p.car_handler_id);
                let car = cs.stats.snapshot();
                let rep = win.observe(
                    min,
                    u64::from(frame) * 12,
                    f.as_ref().map(|(_, s)| s),
                    &car,
                    sim_runtime::vehicle_split::UpdateCalls::default(),
                    || f.map_or(0.0, |(i, _)| fp.take_window_dt_max(i)),
                );
                if let Some(rep) = rep {
                    assert!(rep.frames > 0 && rep.car.car_calls > 0);
                    assert!(rep.frames_per_s() > 0.0 && rep.car.step_mean() > 0.0);
                    reports += 1;
                }
            }
            if let PlanKind::Split { pieces, .. } = plan.kind {
                assert!(pieces.k >= 2);
            }
        });
        assert_eq!(allocs, 0, "car step frame {frame} allocated {allocs} times");
    }
    // 2,000 frames over minutes 60..259: hours 1, 2, 3, 4 -> 3 closed windows.
    assert_eq!(reports, 3);
    let x = cs.stats.snapshot();
    assert_eq!(x.car_calls, 2_000);
    // Pause frames (dt 0) and tripped frames pass through.
    assert_eq!(calls.original as u64, x.pass_total());
    assert_eq!(calls.cost as u64, x.split_frames);
    assert!(calls.substeps as u64 >= 2 * x.split_frames);
}

#[test]
fn car_step_extra_plan_run_counters_and_hourly_window_are_allocation_free() {
    use sim_runtime::car_step::{
        CallTimes, CarStep, CarStepCalls, CarStepMode, EXTRA_STEP, HourlyWindow, PassReason,
        PlanKind,
    };
    use sim_runtime::profiles::{CarStepLayout, ResolvedCarStep};
    /// Counts the game calls without allocating.
    #[derive(Default)]
    struct Calls {
        original: u32,
        cost: u32,
        substeps: u32,
        extra: u32,
        h_sum: f64,
    }
    impl CarStepCalls for Calls {
        fn original(&mut self, _dt: f32) {
            self.original += 1;
        }
        fn cost(&mut self, _f: u32) {
            self.cost += 1;
        }
        fn substep(&mut self, h: f32) {
            self.substeps += 1;
            self.h_sum += f64::from(h);
        }
        fn extra_substep(&mut self, h: f32) {
            assert_eq!(h, EXTRA_STEP);
            self.extra += 1;
            self.h_sum += f64::from(h);
        }
    }
    const THIS: u32 = 0x2000_0000;
    let p = &EA_APP_10_3_6_0;
    let vt = p.classes[0].vtable;
    let mut m = SparseMemory::new();
    m.map_zeroed(THIS, 0x400);
    m.poke(THIS, vt);
    m.poke(THIS + 0x30, p.car_handler_id);
    m.map_zeroed(vt, 0x100);
    m.poke(vt + 0xFC, 0x0072_10B0u32);
    let l = CarStepLayout::EA_10_3_6_0;
    let r = ResolvedCarStep {
        layout: l,
        slot_addr: l.slot_va,
        original: l.car_step_va,
        vehicle_vtable: vt,
        handler_offset: 0x30,
        car_handler: p.car_handler_id,
    };
    let cs = CarStep::new();
    cs.bind(&r, CarStepMode::Split(2));
    cs.bind_extra(3);
    cs.arm();
    let mut win = HourlyWindow::new();
    let mut reports = 0u32;
    let mut calls = Calls::default();
    let mut dt_split = 0.0f64;
    for frame in 0..2_000u32 {
        // Cheetah-like frames, a hitch every 100 (extra_large), a tiny
        // frame every 100 (extra_small), a pause frame, a kill-switch frame.
        let dt = match frame % 100 {
            0 => 0.25,
            25 => 0.001,
            50 => 0.0,
            _ => 0.023,
        };
        let tripped = frame % 500 == 499;
        let mm = &m;
        let ((), allocs) = counted(|| {
            let plan = cs.plan(mm, THIS, dt, tripped);
            plan.run(dt, &mut calls);
            let extra = match plan.kind {
                PlanKind::Split { pieces, extra, .. } => {
                    assert_eq!((pieces.k, extra), (2, 3));
                    dt_split += f64::from(dt);
                    true
                }
                PlanKind::Pass(_) => false,
            };
            cs.stats.record(
                &plan,
                dt,
                CallTimes {
                    whole_ns: 10,
                    cost_ns: 20,
                    substep_ns: 30,
                    extra_ns: if extra { 9 } else { 0 },
                },
            );
            let car = cs.stats.snapshot();
            let min = 60 + frame / 10;
            if win.is_due(min) {
                let rep = win.observe(
                    min,
                    u64::from(frame) * 12,
                    None,
                    &car,
                    sim_runtime::vehicle_split::UpdateCalls::default(),
                    || 0.0,
                );
                if let Some(rep) = rep {
                    assert!(rep.car.extra_frames > 0);
                    assert!(rep.car.extra_per_frame() > 0.0 && rep.car.extra_us_per_call() > 0.0);
                    assert!(rep.car.physics_us_per_call() > 0.0 && rep.car.step_mean() > 0.0);
                    reports += 1;
                }
            }
        });
        assert_eq!(allocs, 0, "extra frame {frame} allocated {allocs} times");
    }
    assert_eq!(reports, 3);
    let x = cs.stats.snapshot();
    assert_eq!(x.car_calls, 2_000);
    assert_eq!(u64::from(calls.original), x.pass_total());
    assert_eq!(u64::from(calls.cost), x.split_frames);
    assert_eq!(x.extra_frames, x.split_frames);
    assert_eq!(u64::from(calls.extra), 3 * x.split_frames);
    assert_eq!(x.extra_substeps, 3 * x.split_frames);
    assert_eq!(u64::from(calls.substeps), 2 * x.split_frames);
    assert_eq!(x.extra_physics, 2 * x.split_frames);
    assert_eq!(x.pass[PassReason::ExtraLarge as usize], 20);
    assert_eq!(x.pass[PassReason::ExtraSmall as usize], 20);
    assert_eq!(x.pass[PassReason::Tripped as usize], 4);
    // The split frames' pieces add back to their dt.
    assert!(
        (calls.h_sum - dt_split).abs() < 1e-6 * dt_split,
        "{} {dt_split}",
        calls.h_sum
    );
}

/// §36.17: the slot-37 stub's per-frame work for the skips and the cull
/// counter (skip state, clearing the bits, the cull peek before the first
/// extra piece, taking the stub cells, folding them through `add64`) and
/// the hourly window over the new counters allocate nothing.
#[test]
fn car_step_substep_cells_fold_and_hourly_window_are_allocation_free() {
    use core::sync::atomic::Ordering;
    use sim_runtime::car_step::{CarStep, HourlyWindow};
    use sim_runtime::substep_skip::{
        CULL_CELLS, SKIP_ACTIVE, SKIP_CELLS, SUBSTEP, SkipGroup, clear_active, peek_cull,
        take_cells,
    };
    let cs = CarStep::new();
    let mask = SkipGroup::Follow.bit() | SkipGroup::Spawn.bit() | SkipGroup::Cull.bit();
    SUBSTEP.bind(mask, true, 0x2bc);
    let mut win = HourlyWindow::new();
    let mut reports = 0u32;
    for frame in 0..1_000u32 {
        let ((), allocs) = counted(|| {
            clear_active();
            let st = SUBSTEP.state();
            assert!(st.on && st.skip == mask && st.spawn_off == 0x2bc);
            // Physics pieces: two cull calls, one delivering 3 cars.
            CULL_CELLS[0].fetch_add(2, Ordering::Relaxed);
            CULL_CELLS[1].fetch_add(1, Ordering::Relaxed);
            CULL_CELLS[2].fetch_add(3, Ordering::Relaxed);
            let pre = peek_cull();
            // Extra pieces: bits set, #7 / #8 / #23 / #19 skipped.
            SKIP_ACTIVE.store(st.skip, Ordering::Release);
            for i in [5usize, 6, 6, 12, 13] {
                SKIP_CELLS[i].fetch_add(1, Ordering::Relaxed);
            }
            clear_active();
            let c = take_cells(Some(pre));
            if !c.is_empty() {
                cs.stats.record_cells(&c);
            }
            let car = cs.stats.snapshot();
            let min = 60 + frame / 10;
            if win.is_due(min) {
                let rep = win.observe(
                    min,
                    u64::from(frame) * 12,
                    None,
                    &car,
                    sim_runtime::vehicle_split::UpdateCalls::default(),
                    || 0.0,
                );
                if let Some(rep) = rep {
                    assert_eq!(rep.car.skips[SkipGroup::Follow as usize], 3 * 600);
                    assert_eq!(rep.car.cull_counts(0).cars, 3 * 600);
                    assert_eq!(rep.car.cull_counts(1).calls, 0);
                    reports += 1;
                }
            }
        });
        assert_eq!(allocs, 0, "frame {frame} allocated {allocs} times");
    }
    assert_eq!(reports, 1);
    let x = cs.stats.snapshot();
    assert_eq!(x.skips[SkipGroup::Follow as usize], 3_000);
    assert_eq!(x.skips[SkipGroup::Spawn as usize], 1_000);
    assert_eq!(x.skips[SkipGroup::Cull as usize], 1_000);
    let p = x.cull_counts(0);
    assert_eq!(
        (p.calls, p.delivering, p.cars, p.odd),
        (2_000, 1_000, 3_000, 0)
    );
    SUBSTEP.unbind();
    assert_eq!(SKIP_ACTIVE.load(Ordering::Relaxed), 0);
}

#[test]
fn car_step_time_budget_plan_estimators_and_counters_are_allocation_free() {
    use sim_runtime::car_budget::budget_pieces;
    use sim_runtime::car_step::{
        CallTimes, CarStep, CarStepCalls, CarStepMode, HourlyWindow, PassReason, PlanKind,
        engine_steps,
    };
    use sim_runtime::profiles::{CarStepLayout, ResolvedCarStep};
    /// Counts the pieces without allocating.
    #[derive(Default)]
    struct Calls {
        original: u32,
        substeps: u32,
    }
    impl CarStepCalls for Calls {
        fn original(&mut self, _dt: f32) {
            self.original += 1;
        }
        fn cost(&mut self, _f: u32) {}
        fn substep(&mut self, _h: f32) {
            self.substeps += 1;
        }
    }
    const THIS: u32 = 0x2000_0000;
    const MS: u64 = 1_000_000;
    let p = &EA_APP_10_3_6_0;
    let vt = p.classes[0].vtable;
    let mut m = SparseMemory::new();
    m.map_zeroed(THIS, 0x400);
    m.poke(THIS, vt);
    m.poke(THIS + 0x30, p.car_handler_id);
    m.map_zeroed(vt, 0x100);
    m.poke(vt + 0xFC, 0x0072_10B0u32);
    let l = CarStepLayout::EA_10_3_6_0;
    let r = ResolvedCarStep {
        layout: l,
        slot_addr: l.slot_va,
        original: l.car_step_va,
        vehicle_vtable: vt,
        handler_offset: 0x30,
        car_handler: p.car_handler_id,
    };
    let cs = CarStep::new();
    cs.bind(&r, CarStepMode::MaxStep(0.0083));
    cs.budget.bind(Some(0.3));
    cs.arm();
    let mut win = HourlyWindow::new();
    let mut calls = Calls::default();
    let mut t = 1_000 * MS;
    let mut prev = 9 * MS;
    let mut limited = 0u32;
    for frame in 0..3_000u32 {
        // A 4 dt/s game, 8 ms of base, 1.75 ms per sub-step; a hitch every
        // 500 frames, a pause frame every 700, a kill-switch frame at 2,000.
        let dt = match frame % 700 {
            350 => 0.0,
            _ => (4.0 * prev as f64 / 1e9) as f32,
        };
        let tripped = frame == 2_000;
        let mm = &m;
        let ((), allocs) = counted(|| {
            let bp = cs.plan_budgeted(mm, THIS, dt, tripped);
            let e = cs.budget.estimates();
            let _ = budget_pieces(bp.want, engine_steps(dt), e.c_q, e.base_q, 0.3, e.warm());
            bp.plan.run(dt, &mut calls);
            let k = match bp.plan.kind {
                PlanKind::Split { pieces, .. } => pieces.k,
                PlanKind::Pass(_) => engine_steps(dt).max(1),
            };
            let car = u64::from(k) * 1_750_000;
            let times = match bp.plan.kind {
                PlanKind::Split { .. } => CallTimes {
                    substep_ns: car,
                    cost_ns: 200_000,
                    ..CallTimes::default()
                },
                PlanKind::Pass(_) => CallTimes {
                    whole_ns: car,
                    ..CallTimes::default()
                },
            };
            cs.stats.record(&bp.plan, dt, times);
            cs.record_budget_frame(&bp, dt, t, times);
            if bp.plan.kind == PlanKind::Pass(PassReason::Budget) {
                limited += 1;
            }
            let hitch = if frame % 500 == 499 { 400 * MS } else { 0 };
            prev = 8 * MS + car + hitch;
            t += prev;
            let car_snap = cs.stats.snapshot();
            let min = 60 + frame / 20;
            if win.is_due(min) {
                let rep = win.observe(
                    min,
                    t / MS,
                    None,
                    &car_snap,
                    sim_runtime::vehicle_split::UpdateCalls::default(),
                    || 0.0,
                );
                if let Some(rep) = rep {
                    assert!(rep.car.budget_frames > 0);
                    assert!(rep.car.run_mean() <= rep.car.want_mean());
                }
            }
        });
        assert_eq!(allocs, 0, "budget frame {frame} allocated {allocs} times");
    }
    let x = cs.stats.snapshot();
    assert_eq!(x.car_calls, 3_000);
    assert!(x.budget_frames > 2_900 && x.budget_limited > 0);
    assert!(x.run_mean() < x.want_mean());
    assert!(cs.budget.estimates().warm());
    assert_eq!(u64::from(calls.original), x.pass_total());
    assert!(limited > 0 && calls.substeps > 0);
}

/// §36.38: the floor's planning (`plan_budgeted` with a floor and a share,
/// `plan_pieces`, `floor_pieces`), the entry read on a model clock with the
/// cycle counters, the observing path (`record_budget_frame_floor`, both
/// `W_min` estimates, the trust factor, the floor counters) and the frame
/// cap's last wait, over pauses, hitches, a failed cycle read and a
/// kill-switch frame.
#[test]
fn car_step_floor_plan_estimators_and_counters_are_allocation_free() {
    use sim_runtime::car_budget::{FloorClock, floor_pieces, plan_pieces, read_entry};
    use sim_runtime::car_step::{
        CallTimes, CarStep, CarStepCalls, CarStepMode, PassReason, PlanKind, engine_steps,
    };
    use sim_runtime::frame_cap::FrameCap;
    use sim_runtime::profiles::{CarStepLayout, ResolvedCarStep};
    #[derive(Default)]
    struct Calls {
        original: u32,
        substeps: u32,
    }
    impl CarStepCalls for Calls {
        fn original(&mut self, _dt: f32) {
            self.original += 1;
        }
        fn cost(&mut self, _f: u32) {}
        fn substep(&mut self, _h: f32) {
            self.substeps += 1;
        }
    }
    struct Clk {
        t: u64,
        busy: u64,
        fail: bool,
    }
    impl FloorClock for Clk {
        fn now_ns(&mut self) -> u64 {
            self.t
        }
        fn cycles(&mut self) -> Option<(u64, u64)> {
            (!self.fail).then_some((self.busy, self.t))
        }
    }
    const THIS: u32 = 0x2000_0000;
    const MS: u64 = 1_000_000;
    let p = &EA_APP_10_3_6_0;
    let vt = p.classes[0].vtable;
    let mut m = SparseMemory::new();
    m.map_zeroed(THIS, 0x400);
    m.poke(THIS, vt);
    m.poke(THIS + 0x30, p.car_handler_id);
    m.map_zeroed(vt, 0x100);
    m.poke(vt + 0xFC, 0x0072_10B0u32);
    let l = CarStepLayout::EA_10_3_6_0;
    let r = ResolvedCarStep {
        layout: l,
        slot_addr: l.slot_va,
        original: l.car_step_va,
        vehicle_vtable: vt,
        handler_offset: 0x30,
        car_handler: p.car_handler_id,
    };
    let cs = CarStep::new();
    cs.bind(&r, CarStepMode::MaxStep(0.0083));
    cs.budget.bind(Some(0.5));
    cs.budget.bind_floor(Some(60), 0, true);
    cs.arm();
    let cap = FrameCap::new();
    let mut calls = Calls::default();
    let mut clk = Clk {
        t: 1_000 * MS,
        busy: 0,
        fail: false,
    };
    let mut prev = 9 * MS;
    for frame in 0..3_000u32 {
        // A 4 dt/s game, 4 ms of work, 0.5 ms per sub-step, a hidden idle
        // wait of 3 ms; a hitch every 500 frames, a pause frame every 700, a
        // failed cycle read every 300, a kill-switch frame at 2,000.
        let dt = match frame % 700 {
            350 => 0.0,
            _ => (4.0 * prev as f64 / 1e9) as f32,
        };
        let tripped = frame == 2_000;
        clk.fail = frame % 300 == 7;
        let mm = &m;
        let ((), allocs) = counted(|| {
            let entry = read_entry(&mut clk, cs.budget.cpu_wanted());
            let bp = cs.plan_budgeted(mm, THIS, dt, tripped);
            let b = cs.budget.estimates();
            let f = cs.budget.floor_estimates();
            let _ = plan_pieces(
                bp.want,
                engine_steps(dt),
                &b,
                &f,
                Some(0.5),
                cs.budget.target_q(),
            );
            let _ = floor_pieces(
                bp.want,
                engine_steps(dt),
                f.c_q,
                f.w_q,
                f.p_q,
                cs.budget.target_q(),
                f.g(),
                f.warm(),
            );
            bp.plan.run(dt, &mut calls);
            let k = match bp.plan.kind {
                PlanKind::Split { pieces, .. } => pieces.k,
                PlanKind::Pass(_) => engine_steps(dt).max(1),
            };
            let car = u64::from(k) * MS / 2;
            let times = match bp.plan.kind {
                PlanKind::Split { .. } => CallTimes {
                    substep_ns: car,
                    cost_ns: 100_000,
                    ..CallTimes::default()
                },
                PlanKind::Pass(_) => CallTimes {
                    whole_ns: car,
                    ..CallTimes::default()
                },
            };
            cs.stats.record(&bp.plan, dt, times);
            cs.record_budget_frame_floor(&bp, dt, entry, times, cap.last_wait_ns());
            let hitch = if frame % 500 == 499 { 400 * MS } else { 0 };
            prev = 4 * MS + car + 3 * MS + hitch;
            clk.busy += 4 * MS + car;
            clk.t += prev;
        });
        assert_eq!(allocs, 0, "floor frame {frame} allocated {allocs} times");
    }
    let x = cs.stats.snapshot();
    assert_eq!(x.car_calls, 3_000);
    assert!(x.budget_frames > 2_900);
    assert!(x.floor_w > 2_500 && x.floor_w_cpu > 2_000, "{x:?}");
    assert!(x.floor_cpu_fail >= 5, "{}", x.floor_cpu_fail);
    assert!(x.pass[PassReason::Tripped as usize] == 1);
    assert!(cs.budget.floor_estimates().warm());
    assert_eq!(u64::from(calls.original), x.pass_total());
    assert!(calls.substeps > 0);
}

#[test]
fn vehicle_split_plan_run_counters_and_hourly_window_are_allocation_free() {
    use sim_runtime::car_step::{CarStepSnapshot, GameClock, HourlyWindow};
    use sim_runtime::frame_profile::FrameProfile;
    use sim_runtime::vehicle_split::{SplitKind, VehicleSplit, VehicleUpdateCalls};
    /// Counts the original `DtUpdate` calls without allocating.
    #[derive(Default)]
    struct Calls {
        updates: u32,
        dt_sum: f64,
    }
    impl VehicleUpdateCalls for Calls {
        fn update(&mut self, dt: f32) {
            self.updates += 1;
            self.dt_sum += f64::from(dt);
        }
    }
    const THIS: u32 = 0x2000_0000;
    const DRONE: u32 = 0x2100_0000;
    const SIM: u32 = 0x3000_0000;
    let p = &EA_APP_10_3_6_0;
    let clock = GameClock::from_profile(p).unwrap();
    let vt = p.classes[0].vtable;
    let mut m = SparseMemory::new();
    m.map_zeroed(THIS, 0x400);
    m.poke(THIS, vt);
    m.poke(THIS + 0x30, p.car_handler_id);
    m.poke(THIS + clock.vehicle_sim_offset, SIM);
    m.map_zeroed(DRONE, 0x100);
    m.poke(DRONE, vt);
    m.poke(DRONE + 0x30, 0xCAD3_7BD0u32);
    m.map_zeroed(SIM, 0x2000);
    m.poke(SIM, clock.sim_vtable);
    let vs = VehicleSplit::new();
    vs.bind(vt, p.transport.handler_id, p.car_handler_id, 2);
    vs.arm();
    let fp = FrameProfile::new();
    let mut win = HourlyWindow::new();
    let car = CarStepSnapshot::default();
    let mut reports = 0u32;
    let mut calls = Calls::default();
    let mut dt_total = 0.0f64;
    for frame in 0..2_000u32 {
        let minute = 60 + frame / 10;
        m.poke(SIM + clock.minutes_offset, minute);
        // Cheetah-like frames, a hitch, a pause frame, a tiny frame.
        let dt = match frame % 100 {
            0 => 0.25,
            50 => 0.0,
            75 => 2.0e-5,
            _ => 0.023,
        };
        let mm = &m;
        let ((), allocs) = counted(|| {
            let plan = vs.plan(mm, THIS, dt, frame % 500 == 499);
            plan.run(dt, &mut calls);
            vs.stats.record(&plan);
            let other = vs.plan(mm, DRONE, dt, false);
            vs.stats.record(&other);
            fp.record(
                THIS,
                p.car_handler_id,
                dt,
                1_000,
                100,
                0,
                u64::from(frame) * 12,
            );
            if let Some(min) = clock.read(mm, THIS)
                && win.is_due(min)
            {
                let f = fp.snapshot_handler(p.car_handler_id);
                let rep = win.observe(
                    min,
                    u64::from(frame) * 12,
                    f.as_ref().map(|(_, s)| s),
                    &car,
                    vs.stats.snapshot().update_calls(),
                    || f.map_or(0.0, |(i, _)| fp.take_window_dt_max(i)),
                );
                if let Some(rep) = rep {
                    assert!(rep.vehicle.frames > 0);
                    let cpf = rep.vehicle_calls_per_frame();
                    assert!(cpf > 1.9 && cpf <= 2.0, "{cpf}");
                    reports += 1;
                }
            }
            if let SplitKind::Split(pc) = plan.kind {
                assert_eq!(pc.k, 2);
            }
        });
        assert_eq!(
            allocs, 0,
            "vehicle split frame {frame} allocated {allocs} times"
        );
        dt_total += f64::from(dt);
    }
    assert_eq!(reports, 3);
    let x = vs.stats.snapshot();
    assert_eq!((x.car_frames, x.other_calls), (2_000, 2_000));
    assert_eq!(u64::from(calls.updates), x.car_updates);
    assert_eq!(
        x.car_updates,
        2 * x.split_frames + (x.car_frames - x.split_frames)
    );
    // Pause, tiny and tripped frames pass through: 20 + 20 + 4.
    assert_eq!(x.car_frames - x.split_frames, 44);
    assert!(
        (calls.dt_sum - dt_total).abs() < 1e-3,
        "pieces add back to dt"
    );
}

#[test]
fn frame_cap_pacing_wait_counters_and_profile_are_allocation_free() {
    use sim_runtime::car_step::{CarStepSnapshot, HourlyWindow};
    use sim_runtime::frame_cap::{CapOutcome, FrameCap, PaceClock};
    use sim_runtime::frame_profile::FrameProfile;
    use sim_runtime::vehicle_split::UpdateCalls;
    /// A fake monotonic clock: each read advances 2 us, each sleep 1 ms.
    struct Fake {
        t: u64,
        sleeps: u64,
    }
    impl PaceClock for Fake {
        fn now_ns(&mut self) -> u64 {
            self.t += 2_000;
            self.t
        }
        fn sleep_step(&mut self) {
            self.t += 1_000_000;
            self.sleeps += 1;
        }
    }
    const CAR: u32 = 0x54AB_DF8C;
    const DRONE: u32 = 0xCAD3_7BD0;
    const THIS: u32 = 0x2000_0000;
    let fc = FrameCap::new();
    fc.bind(CAR, 60);
    fc.arm();
    let fp = FrameProfile::new();
    let mut win = HourlyWindow::new();
    let car = CarStepSnapshot::default();
    let mut clock = Fake { t: 0, sleeps: 0 };
    let mut reports = 0u32;
    for frame in 0..2_000u32 {
        // 5 ms of engine work, a 3 s pause every 500 frames (resync), the
        // kill switch on one frame.
        clock.t += if frame % 500 == 250 {
            3_000_000_000
        } else {
            5_000_000
        };
        let tripped = frame % 700 == 699;
        let ((), allocs) = counted(|| {
            let t2 = clock.t;
            let out = fc.on_frame(CAR, tripped, &mut clock);
            let wait = clock.t - t2;
            assert!(out.wait_ns() <= wait);
            assert_eq!(fc.on_frame(DRONE, tripped, &mut clock).wait_ns(), 0);
            assert_eq!(fc.on_frame(0, tripped, &mut clock).wait_ns(), 0);
            fp.record(
                THIS,
                CAR,
                0.033,
                5_000_000,
                100_000,
                wait,
                clock.t / 1_000_000,
            );
            let minute = 60 + frame / 10;
            if win.is_due(minute) {
                let f = fp.snapshot_handler(CAR);
                let rep = win.observe(
                    minute,
                    clock.t / 1_000_000,
                    f.as_ref().map(|(_, s)| s),
                    &car,
                    UpdateCalls::default(),
                    || f.map_or(0.0, |(i, _)| fp.take_window_dt_max(i)),
                );
                if let Some(rep) = rep {
                    assert!(rep.wait_ns > 0 && rep.frames > 0);
                    reports += 1;
                }
            }
            let _ = fc.stats.snapshot();
            if let CapOutcome::Car { interval_ns, .. } = out {
                assert!(interval_ns < 2_000_000_000);
            }
        });
        assert_eq!(
            allocs, 0,
            "frame cap frame {frame} allocated {allocs} times"
        );
    }
    assert_eq!(reports, 3);
    let s = fc.stats.snapshot();
    assert!(s.capped > 1_900, "{s:?}");
    assert!(s.resyncs >= 3, "{s:?}");
    assert_eq!(s.other_calls, 2 * (2_000 - 2));
    assert!(clock.sleeps > 0);
    let p = s.mean_period_ms();
    assert!((16.66..16.8).contains(&p), "{p}");
}

/// §36.19: the memos' Rust-side paths (the slow-path bookkeeping of the
/// find, `operator[]` and curve front ends in `on` and `verify`, the
/// curve memo under the three set indexes of §36.22 and §36.24 with its
/// replacement order and per-way hit counts, the
/// flushes, the erase / clear / foreign-thread invalidation, the frame
/// scope with its fold, the snapshot delta and the log lines formatted
/// into a stack buffer) never touch the heap.
#[test]
fn fast_step_memo_bookkeeping_fold_and_lines_are_allocation_free() {
    use core::fmt::Write as _;
    use sim_runtime::fast_step::{
        AgentCell, AgentMemo, AgentReport, CurveCell, CurveIndex, CurveMemo, CurveReport,
        FastIdent, FastMode, FastStats, FpSite, FpWatch, FrameScope,
    };
    struct Buf {
        b: [u8; 2048],
        n: usize,
    }
    impl core::fmt::Write for Buf {
        fn write_str(&mut self, s: &str) -> core::fmt::Result {
            let end = self.n + s.len();
            if end > self.b.len() {
                return Err(core::fmt::Error);
            }
            self.b[self.n..end].copy_from_slice(s.as_bytes());
            self.n = end;
            Ok(())
        }
    }
    static A: AgentMemo = AgentMemo::new();
    static C: CurveMemo = CurveMemo::new();
    static C2: CurveMemo = CurveMemo::new();
    static C3: CurveMemo = CurveMemo::new();
    static I: FastIdent = FastIdent::new();
    static S: FastStats = FastStats::new();
    static W: FpWatch = FpWatch::new();
    let scope = FrameScope {
        agent: &A,
        curve: &C,
        ident: &I,
        stats: &S,
    };
    A.arm(FastMode::On);
    C.arm(FastMode::Verify, CurveIndex::Dest);
    C2.arm(FastMode::On, CurveIndex::Content);
    C3.arm(FastMode::On, CurveIndex::ContentBig);
    I.bind(0x54AB_DF8C);
    const THIS: u32 = 0x0300_0000;
    const BUCKETS: u32 = 0x0100_0000;
    let mut base = S.snapshot(&W);
    for frame in 0..2_000u32 {
        let ((), allocs) = counted(|| {
            let _ = scope.observe(THIS, 0x54AB_DF8C, 7);
            assert!(scope.begin(THIS, 7, false));
            W.sample(0x1F80, 0x027F, FpSite::Slot37);
            // A rehash every 500 frames.
            let count = 409 + 412 * (frame / 500);
            for key in 0..64u32 {
                let k = key * 37 + (frame % 3);
                let b = A.before_call(k, BUCKETS, count);
                let found = k % 5 != 0;
                let got = if found {
                    (0x0200_0000 + 0x1e0 * k, BUCKETS + 4 * (k % count))
                } else {
                    (0xFFFF_FFFF, BUCKETS + 4 * count)
                };
                A.after_find(&b, THIS + 0x1d0, k, BUCKETS, count, got, true);
                let b = A.before_call(k, BUCKETS, count);
                A.after_index(&b, THIS + 0x1d0, k, got.0.wrapping_add(4));
            }
            if frame % 7 == 0 {
                A.on_erase(frame % 64);
            }
            if frame % 101 == 0 {
                A.on_clear();
                A.on_foreign(frame % 2 == 0);
            }
            let key: [u32; 12] = core::array::from_fn(|i| 0x3F80_0000 + i as u32);
            let _ = C.check_mxcsr(0x1F80 | (frame & 1));
            // Per car (8 destinations): its own curve every frame and one
            // of six look-ahead curves, changing every 3 frames: hits,
            // stores, evictions, several ways.
            for car in 0..8u32 {
                let out = 0x2000_0138 + 0x1e0 * car;
                for curve in [0, 1 + (frame / 3) % 6] {
                    let k: [u32; 12] = core::array::from_fn(|i| key[i] ^ (curve << 24) ^ car);
                    let val: [u32; 10] = core::array::from_fn(|i| k[i] ^ 0x4000_0000);
                    let cached = C.lookup(&k, out);
                    let _ = C.peek(&k, out);
                    C.after(&k, out, cached, &val, false, false);
                    let _ = C2.check_mxcsr(0x1F80);
                    match C2.lookup(&k, out) {
                        Some(h) => C2.on_hit(h.way),
                        None => C2.after(&k, out, None, &val, false, false),
                    }
                    // §36.24: the big content table, the same input from
                    // every car, `on` (body hits) and `verify` (`after`).
                    let _ = C3.check_mxcsr(0x1F80);
                    let k3: [u32; 12] = core::array::from_fn(|i| k[i] ^ ((frame % 5) << 16));
                    match C3.lookup(&k3, out) {
                        Some(h) if car % 2 == 0 => C3.on_hit(h.way),
                        h => C3.after(&k3, out, h, &val, false, false),
                    }
                    let _ = C3.peek(&k3, out + 4);
                }
            }
            scope.end(true);
            let now = S.snapshot(&W);
            let d = now.delta(&base);
            base = now;
            let mut buf = Buf { b: [0; 2048], n: 0 };
            write!(
                buf,
                "{} | {}",
                AgentReport {
                    s: &d,
                    mode: FastMode::On
                },
                CurveReport {
                    s: &d,
                    mode: FastMode::Verify,
                    index: CurveIndex::Dest,
                }
            )
            .unwrap();
            let mut b3 = Buf { b: [0; 2048], n: 0 };
            write!(
                b3,
                "{}",
                CurveReport {
                    s: &d,
                    mode: FastMode::On,
                    index: CurveIndex::ContentBig,
                }
            )
            .unwrap();
            assert!(buf.n < 1500 * 2);
            if let Some(r) = A.record_at(0) {
                write!(buf, "{}", sim_runtime::fast_step::AgentRecordLine(r)).ok();
            }
            if frame % 500 == 499 {
                A.flush();
            }
        });
        assert_eq!(allocs, 0, "frame {frame} allocated {allocs} times");
    }
    let s = S.snapshot(&W);
    assert_eq!(s.frames, 2_000);
    assert!(s.a(AgentCell::FindHit) > 0 && s.a(AgentCell::IndexHit) > 0);
    assert!(s.a(AgentCell::BucketFlush) >= 4);
    assert_eq!(s.a(AgentCell::FindMismatch), 0);
    assert!(s.c(CurveCell::Hit) > 0 && s.c(CurveCell::Evict) > 0);
    let ways = [
        CurveCell::HitWay0,
        CurveCell::HitWay1,
        CurveCell::HitWay2,
        CurveCell::HitWay3,
    ]
    .map(|w| s.c(w));
    assert_eq!(ways.iter().sum::<u64>(), s.c(CurveCell::Hit), "{ways:?}");
    assert!(ways.iter().filter(|&&n| n > 0).count() >= 2, "{ways:?}");
    assert_eq!(s.c(CurveCell::Mismatch), 0);
    assert!(C2.cell(CurveCell::Hit) > 0);
    assert!(C3.cell(CurveCell::Hit) > 0 && C3.cell(CurveCell::BodyHit) > 0);
    assert!(
        C3.cell(CurveCell::Hit) > C3.cell(CurveCell::BodyHit),
        "verify hits too"
    );
    assert_eq!(C3.cell(CurveCell::Mismatch), 0);
    scope.disarm();
    C2.disarm();
    C3.disarm();
    I.unbind();
}

/// §36.21: the leader credit's Rust-side paths (the stub body's
/// `evaluate` with every outcome: value credit, conversion, probe, guard
/// refusals, lane-end lookup, ABI doubt, standstill; `record` into the
/// cells and the after-credit table; the frame scope with its fold; the
/// snapshot delta, the hour minimums and both log lines formatted into a
/// stack buffer) never touch the heap.
#[test]
fn leader_credit_evaluate_record_fold_and_lines_are_allocation_free() {
    use core::fmt::Write as _;
    use core::sync::atomic::Ordering;
    use sim_runtime::fast_step::FastIdent;
    use sim_runtime::leader_credit::{
        AfterTable, CreditMode, FACTS, GUARD_ALL, GUARD_DEFAULT, GuardReport, LeaderCell,
        LeaderCells, LeaderReport, LeaderScope, LeaderState, LeaderStats, Settings, evaluate,
        record,
    };
    struct Buf {
        b: [u8; 2048],
        n: usize,
    }
    impl core::fmt::Write for Buf {
        fn write_str(&mut self, s: &str) -> core::fmt::Result {
            let end = self.n + s.len();
            if end > self.b.len() {
                return Err(core::fmt::Error);
            }
            self.b[self.n..end].copy_from_slice(s.as_bytes());
            self.n = end;
            Ok(())
        }
    }
    // A flat fake memory: the vehicle, both agents, the entry and the
    // lane-end table in one zeroed array (no map, no allocation per read).
    const BASE: u32 = 0x0100_0000;
    const VEH: u32 = BASE;
    const FOL: u32 = BASE + 0x400;
    const LEAD: u32 = BASE + 0x600;
    const ENTRY: u32 = BASE + 0x800;
    const TABLE: u32 = BASE + 0x900;
    static MEM: [core::sync::atomic::AtomicU32; 0x400] =
        [const { core::sync::atomic::AtomicU32::new(0) }; 0x400];
    let put = |a: u32, v: u32| MEM[((a - BASE) / 4) as usize].store(v, Ordering::Relaxed);
    let read = |a: u32| {
        a.checked_sub(BASE)
            .map(|o| (o / 4) as usize)
            .and_then(|i| MEM.get(i))
            .map_or(0, |c| c.load(Ordering::Relaxed))
    };
    let table = |a: u32| {
        a.checked_sub(BASE)
            .map(|o| (o / 4) as usize)
            .and_then(|i| MEM.get(i))
            .map(|c| c.load(Ordering::Relaxed))
    };
    let f = FACTS;
    let fl = |x: f32| x.to_bits();
    put(VEH + f.veh_h, fl(0.05));
    put(VEH + f.veh_g, fl(3.0));
    put(VEH + f.veh_lane_end, TABLE);
    put(VEH + f.veh_lane_end_end, TABLE + 8 * f.lane_end_stride);
    put(FOL + f.horizon, fl(48.505));
    put(FOL + f.length, fl(4.5));
    put(FOL + f.prev_gap, fl(10.0));
    put(FOL + 0x1d0, 1 << 16);
    put(FOL + f.leader_slot, 321);
    put(LEAD + f.speed, fl(20.0));
    put(LEAD + f.target, fl(18.0));
    put(LEAD + f.brake, fl(0.2));
    put(LEAD + f.accel, fl(2.0));
    put(LEAD + f.decel, fl(5.0));
    put(LEAD + f.stop_line, f.flt_max_bits);
    put(ENTRY + f.entry_idx, 77);
    put(TABLE + 4 * f.lane_end_stride + 0x14, fl(90.0));
    let args = |pos: f32, out: u32| [ENTRY, FOL, LEAD, 321, fl(pos), 4, 0, out];

    static ST: LeaderState = LeaderState::new();
    static ID: FastIdent = FastIdent::new();
    static CE: LeaderCells = LeaderCells::new();
    static AF: AfterTable = AfterTable::new();
    static SS: LeaderStats = LeaderStats::new();
    let scope = LeaderScope {
        state: &ST,
        ident: &ID,
        cells: &CE,
        after: &AF,
        stats: &SS,
    };
    const THIS: u32 = 0x0300_0000;
    ID.bind(0x54AB_DF8C);
    scope.arm(&Settings {
        c: 1.0,
        mode: CreditMode::Next,
        value: true,
        guard: GUARD_DEFAULT,
    });
    let mut base = SS.snapshot();
    for frame in 0..1_000u32 {
        let ((), allocs) = counted(|| {
            scope.observe(THIS, 0x54AB_DF8C, 7);
            assert!(scope.begin(THIS, 7, false));
            let mut s = ST.settings();
            s.c = if frame % 3 == 0 { 0.0 } else { 1.0 };
            s.mode =
                [CreditMode::Next, CreditMode::Current, CreditMode::Floor][(frame % 3) as usize];
            s.guard = if frame % 5 == 0 {
                GUARD_ALL
            } else {
                GUARD_DEFAULT
            };
            for k in 0..64u32 {
                let gap = (k as f32) * 0.75 - 3.0;
                let pos = if k % 9 == 0 { 90.0 } else { 50.0 };
                let out = if k % 17 == 0 {
                    FOL + 0x1c4
                } else {
                    FOL + f.leader_slot
                };
                put(LEAD + f.flags, [0, 0x10, 0x1000, 5, 0x20][(k % 5) as usize]);
                put(FOL + f.flags, [0, 4, 0x40][(k % 3) as usize]);
                let d = evaluate(&read, &table, VEH, &args(pos, out), gap.to_bits(), &s);
                record(&CE, &AF, &d);
                let _ = d.encode();
            }
            scope.end(true);
            let now = SS.snapshot();
            let mut d = now.delta(&base);
            base = now;
            d.mins = SS.take_hour_mins();
            let mut buf = Buf { b: [0; 2048], n: 0 };
            write!(buf, "{}", LeaderReport { s: &d, cfg: s }).unwrap();
            assert!(buf.n < 1200);
            let mut buf = Buf { b: [0; 2048], n: 0 };
            write!(buf, "{}", GuardReport { s: &d, cfg: s }).unwrap();
            assert!(buf.n < 1200);
            // §36.45: the depth line.
            let mut buf = Buf { b: [0; 2048], n: 0 };
            write!(buf, "{}", sim_runtime::leader_credit::DepthReport(&d)).unwrap();
            assert!(buf.n < 1900);
        });
        assert_eq!(allocs, 0, "frame {frame} allocated {allocs} times");
    }
    let s = SS.snapshot();
    assert_eq!(s.frames, 1_000);
    assert!(s.n(LeaderCell::Evaluated) > 0 && s.n(LeaderCell::ValueAdds) > 0);
    assert!(s.n(LeaderCell::Flips) > 0 && s.n(LeaderCell::AbiMismatch) > 0);
    assert!(s.n(LeaderCell::Refused) > 0 && s.n(LeaderCell::SeenLaneEnd) > 0);
    assert!(s.n(LeaderCell::AfterCredit) > 0 && s.n(LeaderCell::Standstill) > 0);
    scope.disarm();
    ID.unbind();
}

/// §36.30: the verify mode's paths (the sub-step sequence, `verify_block`
/// with every outcome: no record, ok, short, long, each "not comparable"
/// reason, unreadable calls; the three classes; OFF blocks; the fold, the
/// delta, the hour maxima, the lines formatted into a stack buffer) and
/// `SC13_LEADER_CREDIT_ALT=0` (`credit_off`) never touch the heap.
#[test]
#[allow(clippy::too_many_lines)]
fn leader_credit_verify_paths_are_allocation_free() {
    use core::fmt::Write as _;
    use core::sync::atomic::{AtomicU32, Ordering};
    use sim_runtime::leader_credit::verify::{
        self, ARC, Class, InstallRule, K, SubstepSeq, VerifyCells, VerifyReport, VerifyScope,
        VerifyStats, VerifyTable,
    };
    use sim_runtime::leader_credit::{
        AfterTable, CreditMode, FACTS, GUARD_ALL, GUARD_DEFAULT, LeaderCells, Settings, credit_off,
    };
    struct Buf {
        b: [u8; 2048],
        n: usize,
    }
    impl core::fmt::Write for Buf {
        fn write_str(&mut self, s: &str) -> core::fmt::Result {
            let end = self.n + s.len();
            if end > self.b.len() {
                return Err(core::fmt::Error);
            }
            self.b[self.n..end].copy_from_slice(s.as_bytes());
            self.n = end;
            Ok(())
        }
    }
    const BASE: u32 = 0x0100_0000;
    const VEH: u32 = BASE;
    const FOL: u32 = BASE + 0x400;
    const LEAD: u32 = BASE + 0x600;
    const ENTRY: u32 = BASE + 0x800;
    const TABLE: u32 = BASE + 0x900;
    const LG: u32 = BASE + 0xC00;
    const ARCS: u32 = BASE + 0xE00;
    static MEM: [AtomicU32; 0x500] = [const { AtomicU32::new(0) }; 0x500];
    let put = |a: u32, v: u32| MEM[((a - BASE) / 4) as usize].store(v, Ordering::Relaxed);
    let read = |a: u32| {
        a.checked_sub(BASE)
            .map(|o| (o / 4) as usize)
            .and_then(|i| MEM.get(i))
            .map_or(0, |c| c.load(Ordering::Relaxed))
    };
    let table = |a: u32| {
        a.checked_sub(BASE)
            .map(|o| (o / 4) as usize)
            .and_then(|i| MEM.get(i))
            .map(|c| c.load(Ordering::Relaxed))
    };
    let f = FACTS;
    let fl = |x: f32| x.to_bits();
    put(VEH + f.veh_h, fl(0.05));
    put(VEH + f.veh_g, fl(3.0));
    put(VEH + f.veh_lane_end, TABLE);
    put(VEH + f.veh_lane_end_end, TABLE + 8 * f.lane_end_stride);
    put(VEH + ARC.veh_graph, LG);
    put(LG + ARC.tables, ARCS);
    // Links 0..6 have a table (100 m); link 7 is in range without one.
    put(LG + ARC.count, 8);
    for l in 0..7u32 {
        for i in 0..10u32 {
            put(ARCS + l * ARC.stride + 4 * i, fl(10.0 * (i + 1) as f32));
        }
    }
    for w in 0..8 * f.lane_end_stride / 4 {
        put(TABLE + 4 * w, fl(90.0));
    }
    put(FOL + f.horizon, fl(48.505));
    put(FOL + f.length, fl(4.5));
    put(FOL + f.prev_gap, fl(10.0));
    put(FOL + 0x1d0, 1 << 16);
    put(FOL + f.leader_slot, 321);
    put(LEAD + f.speed, fl(20.0));
    put(LEAD + f.target, fl(20.0));
    put(LEAD + f.accel, fl(2.0));
    put(LEAD + f.decel, fl(5.0));
    put(LEAD + f.stop_line, f.flt_max_bits);
    put(ENTRY + f.entry_idx, 77);
    let args =
        |pos: f32, link: u32, dir: u32, out: u32| [ENTRY, FOL, LEAD, 321, fl(pos), link, dir, out];

    static ON: AtomicU32 = AtomicU32::new(0);
    static SEQ: SubstepSeq = SubstepSeq::new();
    static VC: VerifyCells = VerifyCells::new();
    static VT: VerifyTable = VerifyTable::new();
    static VS: VerifyStats = VerifyStats::new();
    static CE: LeaderCells = LeaderCells::new();
    static AF: AfterTable = AfterTable::new();
    let v = VerifyScope {
        on: &ON,
        seq: &SEQ,
        cells: &VC,
        table: &VT,
        stats: &VS,
    };
    v.arm();
    let mut base = VS.snapshot();
    let mut pos = 0.1f32;
    for frame in 0..1_000u32 {
        let ((), allocs) = counted(|| {
            let mut s = Settings {
                c: if frame % 4 == 0 { 0.0 } else { 1.0 },
                mode: [CreditMode::Next, CreditMode::Current, CreditMode::Floor]
                    [(frame % 3) as usize],
                value: true,
                guard: if frame % 5 == 0 {
                    GUARD_ALL
                } else {
                    GUARD_DEFAULT
                },
            };
            // The frame's sub-steps: one pass-through, split 2, an
            // unknown pass-through, an extra piece.
            match frame % 4 {
                0 => SEQ.pass(0.05, &VC),
                1 => SEQ.pass(0.15, &VC),
                2 => SEQ.unknown(&VC),
                _ => SEQ.substep(&VC),
            }
            for k in 0..48u32 {
                // A new sub-step before most calls (two calls in one
                // sub-step: not preceding); none in the unknown frames.
                if k % 3 != 2 && frame % 4 != 1 {
                    SEQ.substep(&VC);
                }
                // Advance by about ds (1 m), less, more, or backwards.
                pos += [0.01, 0.005, 0.02, -0.003, 0.01][(k % 5) as usize];
                if !(0.05..0.95).contains(&pos) {
                    pos = 0.1;
                }
                let link = [4, 4, 4, 5, 7, 4][(k % 6) as usize];
                let dir = u32::from(k % 11 == 0) + u32::from(k == 47);
                let out = if k % 13 == 0 {
                    FOL + 0x1c4
                } else {
                    FOL + f.leader_slot
                };
                put(LEAD + f.flags, [0, 0x1000, 0x20, 0x10][(k % 4) as usize]);
                put(ENTRY + f.entry_idx, if k % 19 == 0 { 20_000 } else { 77 });
                let gap = (k as f32) * 0.9 - 4.0;
                s.value = k % 7 != 0;
                let off = credit_off(frame % 2 == 0, k % 3 == 0);
                let d = verify::verify_block(
                    &v,
                    off,
                    &CE,
                    &AF,
                    &read,
                    &table,
                    VEH,
                    &args(pos, link, dir, out),
                    gap.to_bits(),
                    &s,
                );
                let _ = d.encode();
            }
            put(ENTRY + f.entry_idx, 77);
            let _ = CE.take();
            v.fold();
            let now = VS.snapshot();
            let mut d = now.delta(&base);
            base = now;
            d.max = VS.take_hour_max();
            let mut buf = Buf { b: [0; 2048], n: 0 };
            write!(
                buf,
                "leader_credit verify hour (game min 1 -> 2): {}",
                VerifyReport {
                    s: &d,
                    mode: s.mode
                }
            )
            .unwrap();
            let mut buf = Buf { b: [0; 2048], n: 0 };
            write!(
                buf,
                "{}",
                InstallRule {
                    mode: s.mode,
                    sequence: frame % 2 == 0
                }
            )
            .unwrap();
        });
        assert_eq!(allocs, 0, "frame {frame} allocated {allocs} times");
    }
    let t = VS.snapshot();
    for c in Class::ALL {
        assert!(t.of(c, K::Records) > 0, "{c:?}");
    }
    let cr = Class::Credited;
    for k in [
        K::Ok,
        K::Short,
        K::Long,
        K::Sequence,
        K::NotPreceding,
        K::OtherLink,
    ] {
        assert!(t.of(cr, k) > 0, "{k:?}");
    }
    assert!(t.n(verify::NO_RECORD) > 0 && t.n(verify::UNREAD_CALL) > 0);
    assert!(t.n(verify::SUBSTEPS) > 0 && t.n(verify::UNKNOWN) > 0);
    v.reset();
}

/// §36.23: the horizon readers' Rust-side paths (the stubs' bodies'
/// `evaluate` for every reader, with a find or the agent argument, every
/// outcome: rewritten / swapped, removed, index, not found, trip record
/// unreadable, bit 4, guard, formula mismatch, below the speed threshold,
/// ABI doubt; the tripwire; `record` into the cells; the frame scope with
/// its fold of four readers; the snapshot delta, the hour maximum and the
/// log lines formatted into a stack buffer) and the crossing counter's
/// (`classify`, `record`, fold, line) never touch the heap.
#[test]
fn horizon_evaluate_record_fold_and_line_are_allocation_free() {
    use core::fmt::Write as _;
    use core::sync::atomic::{AtomicU32, Ordering};
    use sim_runtime::crossing::{
        self, CrossingCell, CrossingCells, CrossingReport, CrossingScope, CrossingState,
        CrossingStats, classify,
    };
    use sim_runtime::fast_step::FastIdent;
    use sim_runtime::horizon::{
        AgentFrom, FACTS, HorizonCell, HorizonCells, HorizonReport, HorizonScope, HorizonState,
        HorizonStats, Inputs, Reader, RefStep, Settings, evaluate, game_horizon, record,
        still_there,
    };
    struct Buf {
        b: [u8; 2048],
        n: usize,
    }
    impl core::fmt::Write for Buf {
        fn write_str(&mut self, s: &str) -> core::fmt::Result {
            let end = self.n + s.len();
            if end > self.b.len() {
                return Err(core::fmt::Error);
            }
            self.b[self.n..end].copy_from_slice(s.as_bytes());
            self.n = end;
            Ok(())
        }
    }
    // A flat fake memory: the vehicle (with its map), the entry, the
    // buckets, one node (with the agent) and the trip records.
    const BASE: u32 = 0x0100_0000;
    const VEH: u32 = BASE;
    const ENTRY: u32 = BASE + 0x400;
    const BUCKETS: u32 = BASE + 0x500;
    const NODE: u32 = BASE + 0x800;
    const TRIPS: u32 = BASE + 0xA00;
    const RECS: u32 = BASE + 0xB00;
    const COUNT: u32 = 7;
    const IDX: u32 = 9;
    static MEM: [AtomicU32; 0x800] = [const { AtomicU32::new(0) }; 0x800];
    let put = |a: u32, v: u32| MEM[((a - BASE) / 4) as usize].store(v, Ordering::Relaxed);
    let read = |a: u32| {
        a.checked_sub(BASE)
            .map(|o| (o / 4) as usize)
            .and_then(|i| MEM.get(i))
            .map_or(0, |c| c.load(Ordering::Relaxed))
    };
    let checked = |a: u32| {
        a.checked_sub(BASE)
            .map(|o| (o / 4) as usize)
            .and_then(|i| MEM.get(i))
            .map(|c| c.load(Ordering::Relaxed))
    };
    // The find as listed (chain walk, sentinel on a miss).
    let find = |map: u32, key: u32| {
        let b = read(map + 4);
        let c = read(map + 8);
        if c == 0 {
            return [0, 0];
        }
        let slot = b + 4 * (key % c);
        let mut n = read(slot);
        while n != 0 && n != 0xFFFF_FFFF {
            if read(n) == key {
                return [n, slot];
            }
            n = read(n + 0x1dc);
        }
        [read(b + 4 * c), b + 4 * c]
    };
    let f = FACTS;
    let fl = |x: f32| x.to_bits();
    let a = NODE + f.node_agent;
    let mut x = Inputs {
        h: 0.05,
        horizon: 0.0,
        v: 20.0,
        accel: 2.0,
        vmax: 30.0,
        inv_decel: 0.2,
        g: 3.0,
        length: 4.5,
    };
    x.horizon = game_horizon(&x, x.h);
    put(VEH + f.veh_map + f.map_buckets, BUCKETS);
    put(VEH + f.veh_map + f.map_count, COUNT);
    put(BUCKETS + 4 * COUNT, 0xFFFF_FFFF);
    put(BUCKETS + 4 * (IDX % COUNT), NODE);
    put(VEH + f.veh_h, fl(x.h));
    put(VEH + f.veh_g, fl(x.g));
    put(VEH + f.veh_trips, TRIPS);
    put(a + f.speed, fl(x.v));
    put(a + f.accel, fl(x.accel));
    put(a + f.inv_decel, fl(x.inv_decel));
    put(a + f.length, fl(x.length));
    put(a + 0x1d0, 2 << 16);

    static ST: HorizonState = HorizonState::new();
    static ID: FastIdent = FastIdent::new();
    static CE: [HorizonCells; 4] = [const { HorizonCells::new() }; 4];
    static SS: [HorizonStats; 4] = [const { HorizonStats::new() }; 4];
    let scope = HorizonScope {
        state: &ST,
        ident: &ID,
        cells: [&CE[0], &CE[1], &CE[2], &CE[3]],
        stats: [&SS[0], &SS[1], &SS[2], &SS[3]],
    };
    static XS: CrossingState = CrossingState::new();
    static XI: FastIdent = FastIdent::new();
    static XC: CrossingCells = CrossingCells::new();
    static XT: CrossingStats = CrossingStats::new();
    let xscope = CrossingScope {
        state: &XS,
        ident: &XI,
        cells: &XC,
        stats: &XT,
    };
    const THIS: u32 = 0x0300_0000;
    ID.bind(0x54AB_DF8C);
    XI.bind(0x54AB_DF8C);
    scope.arm(&Settings {
        rule: RefStep::Factor(0.5),
        stop_min: 0.5,
        min_v: 0.0,
    });
    xscope.arm();
    let mut base = [SS[0].snapshot(); 4];
    for frame in 0..1_000u32 {
        let ((), allocs) = counted(|| {
            scope.observe(THIS, 0x54AB_DF8C, 7);
            xscope.observe(THIS, 0x54AB_DF8C, 7);
            assert!(scope.begin(THIS, 7, false));
            assert!(xscope.begin(THIS, 7, false));
            let mut s = ST.settings();
            s.min_v = if frame % 4 == 0 { 25.0 } else { 0.0 };
            if frame % 3 == 1 {
                s.rule = RefStep::Step(0.02);
            }
            for k in 0..64u32 {
                let r = Reader::ALL[(k % 4) as usize];
                let from = if r == Reader::Curve {
                    AgentFrom::Arg(a)
                } else {
                    AgentFrom::Find
                };
                // Each probe starts from the game's own H.
                put(a + f.horizon, fl(x.horizon));
                put(a + f.flags, 0);
                put(ENTRY + f.entry_idx, IDX);
                put(RECS + IDX * f.rec_stride + f.rec_vmax, fl(x.vmax));
                put(NODE + f.node_key, IDX);
                put(TRIPS + f.trips_base, RECS);
                let mut entry = ENTRY;
                match (k / 4) % 10 {
                    1 => put(ENTRY + f.entry_idx, u32::MAX),
                    2 => put(ENTRY + f.entry_idx, 20_000),
                    3 => put(NODE + f.node_key, IDX + 1),
                    4 => put(TRIPS + f.trips_base, 0),
                    5 => put(RECS + IDX * f.rec_stride + f.rec_vmax, 0),
                    6 => put(a + f.horizon, fl(x.horizon) + 1),
                    7 => entry = 3,
                    8 => put(a + f.flags, 0x10),
                    _ => {}
                }
                let d = evaluate(&read, &checked, &find, VEH, entry, from, r, &s);
                if d.skip.is_none() {
                    put(d.target, d.new_bits);
                    if r != Reader::All && r != Reader::Curve {
                        let _ = still_there(&checked, entry, d.node, d.idx);
                    }
                    if r != Reader::All {
                        put(d.target, d.old_bits);
                    }
                }
                record(&CE[r as usize], &d);
                let o = classify(&checked, a, &[1, 0, 0, 2], k % 3);
                crossing::record(&XC, &o);
            }
            scope.end(true);
            xscope.end(true);
            for r in Reader::ALL {
                let i = r as usize;
                let now = SS[i].snapshot();
                let mut d = now.delta(&base[i]);
                base[i] = now;
                d.max_bits = SS[i].take_hour_max();
                let mut buf = Buf { b: [0; 2048], n: 0 };
                write!(
                    buf,
                    "{}",
                    HorizonReport {
                        reader: r,
                        s: &d,
                        cfg: s
                    }
                )
                .unwrap();
                assert!(buf.n < 1200);
            }
            let mut buf = Buf { b: [0; 2048], n: 0 };
            write!(buf, "{}", CrossingReport(&XT.snapshot())).unwrap();
            assert!(buf.n < 1200);
            // §36.45: the class and micro lines.
            let xs = XT.snapshot();
            let mut buf = Buf { b: [0; 2048], n: 0 };
            write!(buf, "{}", sim_runtime::crossing::ClassReport(&xs)).unwrap();
            assert!(buf.n < 1900);
            let mut buf = Buf { b: [0; 2048], n: 0 };
            write!(buf, "{}", sim_runtime::crossing::MicroReport(&xs)).unwrap();
            assert!(buf.n < 1900);
            let mut buf = Buf { b: [0; 2048], n: 0 };
            write!(buf, "{}", sim_runtime::crossing::MicroClassReport(&xs)).unwrap();
            assert!(buf.n < 1900);
        });
        assert_eq!(allocs, 0, "frame {frame} allocated {allocs} times");
    }
    for r in Reader::ALL {
        let s = SS[r as usize].snapshot();
        assert_eq!(s.frames, 1_000);
        for c in [
            HorizonCell::Rewritten,
            HorizonCell::Removed,
            HorizonCell::BadIndex,
            HorizonCell::TripUnreadable,
            HorizonCell::Guard,
            HorizonCell::Formula,
            HorizonCell::Slow,
            HorizonCell::Abi,
        ] {
            assert!(s.n(c) > 0, "{r:?} {c:?}");
        }
        assert!(s.reduced_mm > 0 && s.max_bits > 0);
        let stop = matches!(r, Reader::Stopline | Reader::StoplineBox);
        assert_eq!(s.n(HorizonCell::Bit4) > 0, stop, "{r:?}");
        assert_eq!(s.n(HorizonCell::NotFound) > 0, r != Reader::Curve, "{r:?}");
    }
    let x = XT.snapshot();
    assert!(x.n(CrossingCell::Zero) > 0 && x.n(CrossingCell::Crossings) > 0);
    scope.disarm();
    xscope.disarm();
    ID.unbind();
    XI.unbind();
}

/// §36.25: the in-run experiment's Rust-side paths (the group gate of every
/// reader, the links site's shared locate with the sampler in both modes,
/// the trip-record window with its refreshes, hits, misses and failed
/// refreshes, the per-group cells with their carries, the fold, the
/// snapshot delta and the group lines formatted into a stack buffer) and
/// the crossing counter's fast-run cell never touch the heap.
#[test]
fn horizon_groups_sampler_and_trip_window_are_allocation_free() {
    use core::fmt::Write as _;
    use core::sync::atomic::{AtomicU32, Ordering};
    use sim_runtime::crossing::{self, CrossingCells, classify};
    use sim_runtime::horizon::{
        AgentFrom, FACTS, GroupCells, GroupLine, GroupSnapshot, GroupStats, GroupSummary,
        HorizonCell, HorizonCells, Inputs, Mode, Reader, RefStep, SAMPLE_TARGET, Settings,
        TripWindow, evaluate_gated, evaluate_links, game_horizon, record,
    };
    struct Buf {
        b: [u8; 2048],
        n: usize,
    }
    impl core::fmt::Write for Buf {
        fn write_str(&mut self, s: &str) -> core::fmt::Result {
            let end = self.n + s.len();
            if end > self.b.len() {
                return Err(core::fmt::Error);
            }
            self.b[self.n..end].copy_from_slice(s.as_bytes());
            self.n = end;
            Ok(())
        }
    }
    const BASE: u32 = 0x0100_0000;
    const VEH: u32 = BASE;
    const ENTRY: u32 = BASE + 0x400;
    const BUCKETS: u32 = BASE + 0x500;
    const NODE: u32 = BASE + 0x800;
    const TRIPS: u32 = BASE + 0xA00;
    const RECS: u32 = BASE + 0xB00;
    const COUNT: u32 = 7;
    static MEM: [AtomicU32; 0x1000] = [const { AtomicU32::new(0) }; 0x1000];
    let put = |a: u32, v: u32| MEM[((a - BASE) / 4) as usize].store(v, Ordering::Relaxed);
    let read = |a: u32| {
        a.checked_sub(BASE)
            .map(|o| (o / 4) as usize)
            .and_then(|i| MEM.get(i))
            .map_or(0, |c| c.load(Ordering::Relaxed))
    };
    let checked = |a: u32| {
        a.checked_sub(BASE)
            .map(|o| (o / 4) as usize)
            .and_then(|i| MEM.get(i))
            .map(|c| c.load(Ordering::Relaxed))
    };
    // The readable bytes from RECS to the end of the fake memory.
    let readable = |a: u32, cap: u32| {
        if a == RECS {
            (BASE + 0x4000 - RECS).min(cap)
        } else {
            0
        }
    };
    let find = |map: u32, key: u32| {
        let b = read(map + 4);
        let c = read(map + 8);
        if c == 0 {
            return [0, 0];
        }
        let slot = b + 4 * (key % c);
        let mut n = read(slot);
        while n != 0 && n != 0xFFFF_FFFF {
            if read(n) == key {
                return [n, slot];
            }
            n = read(n + 0x1dc);
        }
        [read(b + 4 * c), b + 4 * c]
    };
    let f = FACTS;
    let fl = |x: f32| x.to_bits();
    let a = NODE + f.node_agent;
    let mut x = Inputs {
        h: 0.05,
        horizon: 0.0,
        v: 20.0,
        accel: 2.0,
        vmax: 30.0,
        inv_decel: 0.2,
        g: 3.0,
        length: 4.5,
    };
    x.horizon = game_horizon(&x, x.h);
    put(VEH + f.veh_map + f.map_buckets, BUCKETS);
    put(VEH + f.veh_map + f.map_count, COUNT);
    put(BUCKETS + 4 * COUNT, 0xFFFF_FFFF);
    put(VEH + f.veh_h, fl(x.h));
    put(VEH + f.veh_g, fl(x.g));
    put(VEH + f.veh_trips, TRIPS);
    put(a + f.speed, fl(x.v));
    put(a + f.accel, fl(x.accel));
    put(a + f.inv_decel, fl(x.inv_decel));
    put(a + f.length, fl(x.length));
    put(a + SAMPLE_TARGET, fl(25.0));
    // Records for transIdx 0..=40 (41·0x5c bytes from RECS).
    for i in 0..=40u32 {
        put(RECS + i * f.rec_stride + f.rec_vmax, fl(x.vmax));
    }

    static WIN: TripWindow = TripWindow::new();
    static CE: [HorizonCells; 4] = [const { HorizonCells::new() }; 4];
    static GC: GroupCells = GroupCells::new();
    static GS: GroupStats = GroupStats::new();
    static XC: CrossingCells = CrossingCells::new();
    let s = Settings {
        rule: RefStep::Factor(0.5),
        stop_min: 0.5,
        min_v: 0.0,
    };
    let mut base = GroupSnapshot::default();
    for frame in 0..500u32 {
        let ((), allocs) = counted(|| {
            WIN.invalidate();
            // Every few frames the trip object points elsewhere for a
            // while (failed refresh), or the array moves (base word).
            put(VEH + f.veh_trips, if frame % 7 == 3 { 0 } else { TRIPS });
            put(TRIPS + f.trips_base, RECS);
            for k in 0..64u32 {
                // transIdx 0..=39: every group, odd and even; k = 40 is
                // outside the window's 41 records (a miss).
                let idx = if k == 40 { 2_000 } else { (frame + k) % 40 };
                put(ENTRY + f.entry_idx, idx);
                put(BUCKETS + 4 * (idx % COUNT), NODE);
                put(NODE + f.node_key, idx);
                put(a + f.horizon, fl(x.horizon));
                put(
                    a + f.flags,
                    [0u32, 0x1, 0x4, 0x10, 0x20, 0x200][(k % 6) as usize],
                );
                let r = Reader::ALL[(k % 4) as usize];
                let c = &CE[r as usize];
                let trip = |v: u32, i: u32| {
                    WIN.vmax(&read, &checked, &readable, v, i, &|| {
                        c.bump(HorizonCell::Refresh);
                    })
                };
                let from = if r == Reader::Curve {
                    AgentFrom::Arg(a)
                } else {
                    AgentFrom::Find
                };
                let d = evaluate_gated(&read, &trip, &find, VEH, ENTRY, from, r, &s, k % 2 == 0);
                if d.skip.is_none() {
                    put(d.target, d.new_bits);
                    put(d.target, d.old_bits);
                }
                record(c, &d);
                let m = Mode {
                    groups: k % 3 == 0,
                    sample: true,
                    links_sample_only: k % 5 == 0,
                };
                let o = evaluate_links(&read, &trip, &find, VEH, ENTRY, &s, m);
                GC.record(&o.sample);
                if let Some(d) = o.decision {
                    record(c, &d);
                }
                let v = [12.5f32, 558.0][(k % 2) as usize];
                put(a + f.speed, fl(v));
                let xo = classify(&checked, a, &[1, 0, 0, 2], k % 3);
                crossing::record(&XC, &xo);
                put(a + f.speed, fl(x.v));
            }
            GS.fold(&GC.take());
            let now = GS.snapshot();
            let d = now.delta(&base);
            base = now;
            let mut buf = Buf { b: [0; 2048], n: 0 };
            write!(
                buf,
                "{}",
                GroupSummary {
                    s: &d,
                    mode: Mode::default()
                }
            )
            .unwrap();
            for g in 0..8 {
                write!(buf, "{}", GroupLine { g, s: &d }).unwrap();
            }
            assert!(buf.n < 2048);
            for c in &CE {
                let _ = c.take();
            }
            let _ = XC.take();
        });
        assert_eq!(allocs, 0, "frame {frame} allocated {allocs} times");
    }
    let t = GS.snapshot();
    assert_eq!(t.frames, 500);
    for (g, row) in t.g.iter().enumerate() {
        assert!(row[0] > 0, "group {g} sampled");
    }
    assert!(
        t.invalid > 0,
        "failed refreshes and misses give invalid samples"
    );
}

/// §36.26: the lean swap bodies (`horizon::lean::curve` and `::stopline`
/// with the live-shaped trip reader `TripWindow::vmax_lean`, every
/// outcome: swap, group, bit 4, removed, not found, formula, trip-record
/// misses and failed refreshes) never touch the heap.
#[test]
fn horizon_lean_bodies_are_allocation_free() {
    use core::sync::atomic::{AtomicU32, Ordering};
    use sim_runtime::horizon::{
        FACTS, HorizonCell, HorizonCells, HorizonState, Inputs, Mode, RefStep, Settings,
        TripWindow, game_horizon, lean,
    };
    const BASE: u32 = 0x0100_0000;
    const VEH: u32 = BASE;
    const ENTRY: u32 = BASE + 0x400;
    const BUCKETS: u32 = BASE + 0x500;
    const NODE: u32 = BASE + 0x800;
    const TRIPS: u32 = BASE + 0xA00;
    const RECS: u32 = BASE + 0xB00;
    const COUNT: u32 = 7;
    static MEM: [AtomicU32; 0x1000] = [const { AtomicU32::new(0) }; 0x1000];
    let put = |a: u32, v: u32| MEM[((a - BASE) / 4) as usize].store(v, Ordering::Relaxed);
    let read = |a: u32| {
        a.checked_sub(BASE)
            .map(|o| (o / 4) as usize)
            .and_then(|i| MEM.get(i))
            .map_or(0, |c| c.load(Ordering::Relaxed))
    };
    let checked = |a: u32| {
        a.checked_sub(BASE)
            .map(|o| (o / 4) as usize)
            .and_then(|i| MEM.get(i))
            .map(|c| c.load(Ordering::Relaxed))
    };
    let readable = |a: u32, cap: u32| {
        if a == RECS {
            (BASE + 0x4000 - RECS).min(cap)
        } else {
            0
        }
    };
    let find = |map: u32, key: u32| {
        let b = read(map + 4);
        let c = read(map + 8);
        if c == 0 {
            return [0, 0];
        }
        let slot = b + 4 * (key % c);
        let mut n = read(slot);
        while n != 0 && n != 0xFFFF_FFFF {
            if read(n) == key {
                return [n, slot];
            }
            n = read(n + 0x1dc);
        }
        [read(b + 4 * c), b + 4 * c]
    };
    let f = FACTS;
    let fl = |x: f32| x.to_bits();
    let a = NODE + f.node_agent;
    let mut x = Inputs {
        h: 0.05,
        horizon: 0.0,
        v: 20.0,
        accel: 2.0,
        vmax: 30.0,
        inv_decel: 0.2,
        g: 3.0,
        length: 4.5,
    };
    x.horizon = game_horizon(&x, x.h);
    put(VEH + f.veh_map + f.map_buckets, BUCKETS);
    put(VEH + f.veh_map + f.map_count, COUNT);
    put(BUCKETS + 4 * COUNT, 0xFFFF_FFFF);
    put(VEH + f.veh_h, fl(x.h));
    put(VEH + f.veh_g, fl(x.g));
    put(a + f.speed, fl(x.v));
    put(a + f.accel, fl(x.accel));
    put(a + f.inv_decel, fl(x.inv_decel));
    put(a + f.length, fl(x.length));
    for i in 0..=40u32 {
        put(RECS + i * f.rec_stride + f.rec_vmax, fl(x.vmax));
    }
    static WIN: TripWindow = TripWindow::new();
    static CE: [HorizonCells; 2] = [const { HorizonCells::new() }; 2];
    static ST: HorizonState = HorizonState::new();
    ST.set_settings(&Settings {
        rule: RefStep::Factor(0.5),
        stop_min: 0.5,
        min_v: 0.0,
    });
    for frame in 0..500u32 {
        let ((), allocs) = counted(|| {
            WIN.invalidate();
            put(VEH + f.veh_trips, if frame % 7 == 3 { 0 } else { TRIPS });
            put(TRIPS + f.trips_base, RECS);
            ST.set_mode(Mode {
                groups: frame % 2 == 0,
                ..Mode::default()
            });
            for k in 0..64u32 {
                let idx = match k {
                    40 => 2_000,
                    41 => u32::MAX,
                    _ => (frame + k) % 40,
                };
                put(ENTRY + f.entry_idx, idx);
                put(BUCKETS + 4 * (idx % COUNT), if k == 42 { 0 } else { NODE });
                put(NODE + f.node_key, idx);
                let off = u32::from(k % 9 == 4);
                put(a + f.horizon, fl(x.horizon) + off);
                put(a + f.flags, [0u32, 0x10, 0x4, 0][(k % 4) as usize]);
                for (i, c) in CE.iter().enumerate() {
                    let trip = |v: u32, j: u32| {
                        WIN.vmax_lean(&read, &checked, &readable, v, j, &|| {
                            c.bump(HorizonCell::Refresh);
                        })
                    };
                    let s = if i == 0 {
                        lean::curve(&read, &trip, &ST, c, VEH, ENTRY, a)
                    } else {
                        lean::stopline(&read, &trip, &find, &ST, c, VEH, ENTRY)
                    };
                    if s.swapped {
                        put(s.target, s.new_bits);
                        put(s.target, s.old_bits);
                    }
                }
            }
        });
        assert_eq!(allocs, 0, "frame {frame}");
    }
    for (i, c) in CE.iter().enumerate() {
        let t = c.take();
        let stop: &[HorizonCell] = if i == 1 {
            &[HorizonCell::Bit4, HorizonCell::NotFound]
        } else {
            &[]
        };
        for cell in [
            HorizonCell::Calls0,
            HorizonCell::Rewritten,
            HorizonCell::Group,
            HorizonCell::Removed,
            HorizonCell::Formula,
            HorizonCell::TripUnreadable,
            HorizonCell::Refresh,
        ]
        .iter()
        .chain(stop)
        {
            assert!(t[*cell as usize] > 0, "{i}: {cell:?}");
        }
    }
}

/// §36.27: the alternation paths never touch the heap: the phase of the
/// slot-8 hook (the frame read through the hourly clock, the counters),
/// the slot-37 plan and record in both phases, every horizon reader and
/// the links site in both phases (full and lean bodies), the leader credit
/// in both phases, the per-link table (record, rows, summary) and every
/// new line body.
#[test]
#[allow(clippy::too_many_lines)]
fn alt_block_paths_and_the_link_table_are_allocation_free() {
    use core::fmt::Write as _;
    use sim_runtime::alt_block::{AltLine, AltState};
    use sim_runtime::car_step::{CallTimes, CarStep, CarStepCalls, CarStepMode, GameClock};
    use sim_runtime::horizon::links::LinkTable;
    use sim_runtime::horizon::{
        AgentFrom, AltKept, GroupCells, GroupLineAlt, GroupSample, GroupStats, GroupSummaryAlt,
        HorizonCells, HorizonSnapshot, HorizonState, Mode, Reader, RefStep, Sample, Settings,
        evaluate_block, evaluate_links_block, lean, record,
    };
    use sim_runtime::leader_credit::{
        self, AfterTable, CreditMode, GUARD_ALL, LeaderCell, LeaderCells, LeaderStats,
    };
    use sim_runtime::profiles::{CarStepLayout, ResolvedCarStep};
    struct Buf {
        b: [u8; 2048],
        n: usize,
    }
    impl core::fmt::Write for Buf {
        fn write_str(&mut self, s: &str) -> core::fmt::Result {
            let end = self.n + s.len();
            if end > self.b.len() {
                return Err(core::fmt::Error);
            }
            self.b[self.n..end].copy_from_slice(s.as_bytes());
            self.n = end;
            Ok(())
        }
    }
    #[derive(Default)]
    struct Calls {
        original: u32,
        substeps: u32,
    }
    impl CarStepCalls for Calls {
        fn original(&mut self, _dt: f32) {
            self.original += 1;
        }
        fn cost(&mut self, _f: u32) {}
        fn substep(&mut self, _h: f32) {
            self.substeps += 1;
        }
    }
    const THIS: u32 = 0x2000_0000;
    const SIM: u32 = 0x3000_0000;
    let p = &EA_APP_10_3_6_0;
    let clock = GameClock::from_profile(p).unwrap();
    let vt = p.classes[0].vtable;
    let mut m = SparseMemory::new();
    m.map_zeroed(THIS, 0x400);
    m.poke(THIS, vt);
    m.poke(THIS + 0x30, p.car_handler_id);
    m.poke(THIS + clock.vehicle_sim_offset, SIM);
    m.map_zeroed(vt, 0x100);
    m.poke(vt + 0xFC, 0x0072_10B0u32);
    m.map_zeroed(SIM, 0x2000);
    m.poke(SIM, clock.sim_vtable);
    let l = CarStepLayout::EA_10_3_6_0;
    let r = ResolvedCarStep {
        layout: l,
        slot_addr: l.slot_va,
        original: l.car_step_va,
        vehicle_vtable: vt,
        handler_offset: 0x30,
        car_handler: p.car_handler_id,
    };
    let cs = CarStep::new();
    cs.bind(&r, CarStepMode::Split(2));
    cs.arm();
    static ALT: AltState = AltState::new();
    ALT.bind(5, 1, &clock);
    static LT: LinkTable<64> = LinkTable::new();
    static HC: HorizonCells = HorizonCells::new();
    static HS: HorizonState = HorizonState::new();
    static GC: GroupCells = GroupCells::new();
    static GS: [GroupStats; 2] = [GroupStats::new(), GroupStats::new()];
    static LC: LeaderCells = LeaderCells::new();
    static AF: AfterTable = AfterTable::new();
    static LS: LeaderStats = LeaderStats::new();
    let s = Settings {
        rule: RefStep::Factor(0.5),
        stop_min: 0.5,
        min_v: 0.0,
    };
    HS.set_settings(&s);
    let ls = leader_credit::Settings {
        c: 1.0,
        mode: CreditMode::Next,
        value: true,
        guard: GUARD_ALL,
    };
    // A plausible entry: idx 3 at +0x10; every other word reads 0 (the
    // bodies then stop at not found / abi, which is enough for the heap).
    let read = |a: u32| if a == 0x0200_0010 { 3 } else { 0 };
    // §36.29: a vehicle, follower and leader the leader credit accepts.
    let lf = leader_credit::FACTS;
    let lead_read = move |a: u32| -> u32 {
        let fl = |x: f32| x.to_bits();
        match a {
            0x0200_0010 => 3,
            x if x == 0x0100_0000 + lf.veh_h => fl(0.025),
            x if x == 0x0100_0000 + lf.veh_g => fl(3.0),
            x if x == 0x0400_0000 + lf.leader_slot => 9,
            x if x == 0x0400_0000 + lf.horizon => fl(48.5),
            x if x == 0x0400_0000 + lf.length => fl(4.5),
            x if x == 0x0400_0000 + lf.prev_gap => fl(10.0),
            x if x == 0x0500_0000 + lf.speed || x == 0x0500_0000 + lf.target => fl(20.0),
            x if x == 0x0500_0000 + lf.accel => fl(2.0),
            x if x == 0x0500_0000 + lf.decel => fl(5.0),
            x if x == 0x0500_0000 + lf.stop_line => lf.flt_max_bits,
            _ => 0,
        }
    };
    let trip = |_v: u32, _i: u32| Some(30.0f32.to_bits());
    let find = |_m: u32, _k: u32| [0u32, 0u32];
    let mut calls = Calls::default();
    let mut lines = 0usize;
    for frame in 0..600u32 {
        let minute = 60 + frame / 4;
        m.poke(SIM + clock.minutes_offset, minute);
        let mm = &m;
        let ((), allocs) = counted(|| {
            // The slot-8 hook: one frame read, the phase.
            let rd = if frame % 97 == 13 {
                sim_runtime::alt_block::ClockRead::Unreadable
            } else {
                clock.read_frame(mm, THIS)
            };
            ALT.begin_frame(rd);
            let off = ALT.is_off();
            // The slot-37 stub.
            let bp = cs.plan_alt(mm, THIS, 0.023, false, off);
            bp.plan.run(0.023, &mut calls);
            cs.stats.record(&bp.plan, 0.023, CallTimes::default());
            ALT.record_step(off, &bp.plan, 0.023, CallTimes::default());
            // The horizon readers, full and lean, and the links site.
            for rdr in Reader::ALL {
                let from = if rdr == Reader::Curve {
                    AgentFrom::Arg(0x0400_0004)
                } else {
                    AgentFrom::Find
                };
                let d = evaluate_block(
                    off,
                    &read,
                    &trip,
                    &find,
                    0x0100_0000,
                    0x0200_0000,
                    from,
                    rdr,
                    &s,
                    frame % 3 == 0,
                );
                record(&HC, &d);
            }
            let _ = lean::curve_block(
                off,
                &read,
                &trip,
                &HS,
                &HC,
                0x0100_0000,
                0x0200_0000,
                0x0400_0004,
            );
            let _ =
                lean::stopline_block(off, &read, &trip, &find, &HS, &HC, 0x0100_0000, 0x0200_0000);
            let o = evaluate_links_block(
                off,
                &read,
                &trip,
                &find,
                0x0100_0000,
                0x0200_0000,
                &s,
                Mode {
                    groups: false,
                    sample: true,
                    links_sample_only: frame % 2 == 0,
                },
            );
            if let Some(d) = o.decision {
                record(&HC, &d);
            }
            GC.record(&o.sample);
            // The link table: a valid sample on link `frame % 20`, and
            // out-of-range links / directions now and then.
            let x = GroupSample {
                group: (frame & 7) as usize,
                v_mm: 300_000 + frame,
                q16: 40_000,
                flags: if frame % 4 == 0 { 0x4 } else { 0 },
                below: false,
            };
            GC.record(&Sample::Valid(x));
            LT.record(frame % 20, frame & 1, !off, &x);
            if frame % 50 == 0 {
                LT.record(9_000, 0, !off, &x);
                LT.record(1, 7, !off, &x);
            }
            GS[usize::from(off)].fold(&GC.take());
            // The leader credit: an ABI doubt, then (§36.29) a plausible
            // call whose OFF path classifies the gap (evaluated, standstill,
            // overlap, non-finite and the drop gap in turn).
            let args = [0x0200_0000u32, 0x0400_0000, 0x0500_0000, 9, 0, 4, 0, 0];
            let _ = leader_credit::evaluate_block(
                off,
                &LC,
                &AF,
                &read,
                &|_| None,
                0x0100_0000,
                &args,
                20.0f32.to_bits(),
                &ls,
            );
            let mut ok = args;
            ok[7] = 0x0400_0000 + lf.leader_slot;
            let gap = [20.0f32, -4.0, 0.0, f32::NAN, 40.505][(frame % 5) as usize];
            let _ = leader_credit::evaluate_block(
                off,
                &LC,
                &AF,
                &lead_read,
                &|_| None,
                0x0100_0000,
                &ok,
                gap.to_bits(),
                &ls,
            );
            let lc = LC.take();
            LS.fold(&lc);
            LS.fold_phase(off, &lc);
            // The lines (once per "hour").
            if frame % 60 == 59 {
                let a = ALT.snapshot();
                let mut buf = Buf { b: [0; 2048], n: 0 };
                write!(
                    buf,
                    "{}",
                    AltLine {
                        block: 5,
                        phase: 1,
                        s: &a.since(&Default::default())
                    }
                )
                .unwrap();
                let on = GS[0].snapshot();
                let offs = GS[1].snapshot();
                let mut buf2 = Buf { b: [0; 2048], n: 0 };
                write!(
                    buf2,
                    "{}",
                    GroupSummaryAlt {
                        on: &on,
                        off: &offs,
                        mode: Mode::default()
                    }
                )
                .unwrap();
                for g in 0..8 {
                    let mut b = Buf { b: [0; 2048], n: 0 };
                    write!(
                        b,
                        "{}",
                        GroupLineAlt {
                            g,
                            on: true,
                            s: &on
                        }
                    )
                    .unwrap();
                    write!(
                        b,
                        "{}",
                        GroupLineAlt {
                            g,
                            on: false,
                            s: &offs
                        }
                    )
                    .unwrap();
                }
                let hs = HorizonSnapshot::default();
                let mut b = Buf { b: [0; 2048], n: 0 };
                write!(b, "{}", AltKept { on: true, s: &hs }).unwrap();
                let lsnap = LS.snapshot();
                write!(
                    b,
                    "{}",
                    leader_credit::AltKept {
                        on: true,
                        s: &lsnap
                    }
                )
                .unwrap();
                // The drain dump: the summary and every row, one stack
                // buffer per line.
                let mut b = Buf { b: [0; 2048], n: 0 };
                write!(b, "{}", LT.summary()).unwrap();
                for row in LT.rows() {
                    let mut b = Buf { b: [0; 2048], n: 0 };
                    write!(b, "{row}").unwrap();
                    lines += 1;
                }
            }
        });
        assert_eq!(allocs, 0, "frame {frame} allocated {allocs} times");
    }
    let a = ALT.snapshot();
    assert_eq!(a.frames[0] + a.frames[1], 600);
    assert!(a.frames[0] > 0 && a.frames[1] > 0 && a.switches > 0 && a.unreadable > 0);
    assert!(calls.original > 0 && calls.substeps > 0, "both phases ran");
    assert!(lines > 0);
    assert!(LT.out_of_range() > 0);
    assert!(HC.get(sim_runtime::horizon::HorizonCell::AltOff) > 0);
    // §36.29: the OFF phase of the credit run has its gap classes.
    let lp = LS.snapshot().phase;
    for k in [0, 1] {
        assert!(
            lp[k][0] > 0 && lp[k][1] > 0 && lp[k][2] > 0 && lp[k][3] > 0,
            "{lp:?}"
        );
    }
    assert!(LS.snapshot().n(LeaderCell::AltOff) > 0);
}

/// §36.28: the `h` swap paths never touch the heap: the reference-step
/// cache (lookup, slow fill with guard failures, invalidation), the verify
/// check (bit-equal, mismatch, not located, the trip window with its
/// refresh), the swap cells, fold, delta and lines, the per-site install
/// text, and the per-phase crossing and leader-credit totals with their
/// suffixes.
#[test]
#[allow(clippy::too_many_lines)]
fn horizon_swap_and_phase_counters_are_allocation_free() {
    use core::fmt::Write as _;
    use core::sync::atomic::{AtomicU32, Ordering};
    use sim_runtime::crossing::{
        CrossingAlt, CrossingCell, CrossingCells, CrossingReport, CrossingScope, CrossingState,
        CrossingStats,
    };
    use sim_runtime::fast_step::FastIdent;
    use sim_runtime::horizon::swap::{
        AllSites, SwapCell, SwapCells, SwapReport, SwapStats, Verify, all_stubs, sites_word,
        verify_stored,
    };
    use sim_runtime::horizon::{
        FACTS, HorizonState, Inputs, RefStep, Settings, StubSet, TripWindow, game_horizon,
    };
    use sim_runtime::leader_credit::{
        AfterTable, LeaderAlt, LeaderCell, LeaderCells, LeaderScope, LeaderState, LeaderStats,
    };
    struct Buf {
        b: [u8; 2048],
        n: usize,
    }
    impl core::fmt::Write for Buf {
        fn write_str(&mut self, s: &str) -> core::fmt::Result {
            let end = self.n + s.len();
            if end > self.b.len() {
                return Err(core::fmt::Error);
            }
            self.b[self.n..end].copy_from_slice(s.as_bytes());
            self.n = end;
            Ok(())
        }
    }
    const BASE: u32 = 0x0100_0000;
    const VEH: u32 = BASE;
    const ENTRY: u32 = BASE + 0x400;
    const BUCKETS: u32 = BASE + 0x500;
    const NODE: u32 = BASE + 0x800;
    const TRIPS: u32 = BASE + 0xA00;
    const RECS: u32 = BASE + 0xB00;
    const COUNT: u32 = 7;
    static MEM: [AtomicU32; 0x1000] = [const { AtomicU32::new(0) }; 0x1000];
    let put = |a: u32, v: u32| MEM[((a - BASE) / 4) as usize].store(v, Ordering::Relaxed);
    let read = |a: u32| {
        a.checked_sub(BASE)
            .map(|o| (o / 4) as usize)
            .and_then(|i| MEM.get(i))
            .map_or(0, |c| c.load(Ordering::Relaxed))
    };
    let checked = |a: u32| {
        a.checked_sub(BASE)
            .map(|o| (o / 4) as usize)
            .and_then(|i| MEM.get(i))
            .map(|c| c.load(Ordering::Relaxed))
    };
    let readable = |a: u32, cap: u32| {
        if a == RECS {
            (BASE + 0x4000 - RECS).min(cap)
        } else {
            0
        }
    };
    let find = |map: u32, key: u32| {
        let b = read(map + 4);
        let c = read(map + 8);
        if c == 0 {
            return [0, 0];
        }
        let slot = b + 4 * (key % c);
        let mut n = read(slot);
        while n != 0 && n != 0xFFFF_FFFF {
            if read(n) == key {
                return [n, slot];
            }
            n = read(n + 0x1dc);
        }
        [read(b + 4 * c), b + 4 * c]
    };
    let f = FACTS;
    let fl = |x: f32| x.to_bits();
    let a = NODE + f.node_agent;
    let x = Inputs {
        h: 0.05,
        horizon: 0.0,
        v: 20.0,
        accel: 2.0,
        vmax: 30.0,
        inv_decel: 0.2,
        g: 3.0,
        length: 4.5,
    };
    put(VEH + f.veh_map + f.map_buckets, BUCKETS);
    put(VEH + f.veh_map + f.map_count, COUNT);
    put(BUCKETS + 4 * COUNT, 0xFFFF_FFFF);
    put(VEH + f.veh_h, fl(x.h));
    put(VEH + f.veh_g, fl(x.g));
    put(VEH + f.veh_trips, TRIPS);
    put(TRIPS + f.trips_base, RECS);
    for i in 0..40u32 {
        put(RECS + i * f.rec_stride + f.rec_vmax, fl(x.vmax));
    }
    put(a + f.speed, fl(x.v));
    put(a + f.accel, fl(x.accel));
    put(a + f.inv_decel, fl(x.inv_decel));
    put(a + f.length, fl(x.length));
    static ST: HorizonState = HorizonState::new();
    static SC: SwapCells = SwapCells::new();
    static SS: SwapStats = SwapStats::new();
    static WIN: TripWindow = TripWindow::new();
    static XS: CrossingState = CrossingState::new();
    static XI: FastIdent = FastIdent::new();
    static XC: CrossingCells = CrossingCells::new();
    static XT: CrossingStats = CrossingStats::new();
    static LS: LeaderState = LeaderState::new();
    static LI: FastIdent = FastIdent::new();
    static LC: LeaderCells = LeaderCells::new();
    static LA: AfterTable = AfterTable::new();
    static LT: LeaderStats = LeaderStats::new();
    let xs = CrossingScope {
        state: &XS,
        ident: &XI,
        cells: &XC,
        stats: &XT,
    };
    let ls = LeaderScope {
        state: &LS,
        ident: &LI,
        cells: &LC,
        after: &LA,
        stats: &LT,
    };
    const CAR: u32 = 0x54AB_DF8C;
    XI.bind(CAR);
    LI.bind(CAR);
    xs.arm();
    ls.arm(&sim_runtime::leader_credit::Settings {
        c: 0.0,
        mode: sim_runtime::leader_credit::CreditMode::Next,
        value: true,
        guard: sim_runtime::leader_credit::GUARD_ALL,
    });
    xs.observe(VEH, CAR, 7);
    ls.observe(VEH, CAR, 7);
    let mut verdicts = [0u32; 3];
    let mut lines = 0u32;
    for frame in 0..500u32 {
        let ((), allocs) = counted(|| {
            ST.set_settings(&Settings {
                rule: if frame % 3 == 0 {
                    RefStep::Step(0.0125)
                } else {
                    RefStep::Factor(0.5)
                },
                stop_min: 0.5,
                min_v: 0.0,
            });
            ST.invalidate_ref();
            WIN.invalidate();
            let s = ST.settings();
            for k in 0..64u32 {
                // The step: mostly the same h, sometimes a split's h or a
                // value a guard refuses.
                let h = match k % 16 {
                    5 => 0.025f32.to_bits(),
                    9 => 0.2f32.to_bits(),
                    13 => f32::NAN.to_bits(),
                    _ => x.h.to_bits(),
                };
                let r = match ST.ref_cached(h) {
                    Some(r) => r,
                    None => ST.ref_fill(h, &SC),
                };
                SC.bump(SwapCell::Swap0);
                let idx = (frame + k) % 40;
                put(ENTRY + f.entry_idx, if k == 7 { u32::MAX } else { idx });
                put(BUCKETS + 4 * (idx % COUNT), if k == 11 { 0 } else { NODE });
                put(NODE + f.node_key, idx);
                let stored = game_horizon(&x, f32::from_bits(r)).to_bits();
                put(a + f.horizon, stored + u32::from(k % 10 == 3));
                let trip = |v: u32, i: u32| {
                    WIN.vmax(&read, &checked, &readable, v, i, &|| {
                        SC.bump(SwapCell::Refresh);
                    })
                };
                let v = verify_stored(&read, &trip, &find, VEH, ENTRY, r);
                SC.record_verify((k & 1) as usize, v);
                verdicts[match v {
                    Verify::Ok => 0,
                    Verify::Mismatch => 1,
                    Verify::Skipped => 2,
                }] += 1;
            }
            let base = SS.snapshot();
            SS.fold(&SC.take());
            let d = SS.snapshot().delta(&base);
            let mut b = Buf { b: [0; 2048], n: 0 };
            write!(
                b,
                "{}",
                SwapReport {
                    s: &d,
                    rule: s.rule,
                    sites: sites_word(all_stubs(StubSet::Verify, frame % 2 == 0)),
                }
            )
            .unwrap();
            let mut b = Buf { b: [0; 2048], n: 0 };
            write!(b, "{}", AllSites(all_stubs(StubSet::Lean, frame % 2 == 0))).unwrap();
            // The per-phase totals of the crossing counter and the leader
            // credit (None = no alternation; then OFF / ON).
            let phase = match frame % 3 {
                0 => None,
                1 => Some(true),
                _ => Some(false),
            };
            assert!(xs.begin(VEH, 7, false));
            for c in [
                CrossingCell::Crossings,
                CrossingCell::Runs,
                CrossingCell::FastRuns,
            ] {
                let cell = &XC.cells[c as usize];
                cell.store(
                    cell.load(Ordering::Relaxed) + 1 + frame % 2,
                    Ordering::Relaxed,
                );
            }
            xs.end_phase(true, phase);
            assert!(ls.begin(VEH, 7, false));
            LC.bump(LeaderCell::Evaluated);
            LC.bump(LeaderCell::Negative);
            LC.cells[LeaderCell::MinGap as usize]
                .store((-(frame as f32)).to_bits(), Ordering::Relaxed);
            ls.end_phase(true, phase);
            let xsnap = XT.snapshot();
            let mut b = Buf { b: [0; 2048], n: 0 };
            write!(
                b,
                "{}{}",
                CrossingReport(&xsnap),
                CrossingAlt {
                    on: true,
                    s: &xsnap
                }
            )
            .unwrap();
            let mut lsnap = LT.snapshot();
            lsnap.phase_min = LT.take_hour_phase_mins();
            let mut b = Buf { b: [0; 2048], n: 0 };
            write!(
                b,
                "{}",
                LeaderAlt {
                    on: true,
                    s: &lsnap
                }
            )
            .unwrap();
            lines += 4;
        });
        assert_eq!(allocs, 0, "frame {frame} allocated {allocs} times");
    }
    let t = SS.snapshot();
    assert!(t.n(SwapCell::Slow) > 0 && t.n(SwapCell::Kept) > 0);
    assert!(t.n(SwapCell::VerifyOk0) > 0 && t.n(SwapCell::VerifyBad1) > 0);
    assert!(t.n(SwapCell::Refresh) > 0);
    assert!(verdicts.iter().all(|n| *n > 0), "{verdicts:?}");
    assert!(lines > 0);
    let xp = XT.snapshot().phase;
    assert!(xp[0][0] > 0 && xp[1][0] > 0);
    let lp = LT.snapshot().phase;
    assert!(lp[0][0] > 0 && lp[1][0] > 0);
    xs.disarm();
    ls.disarm();
    XI.unbind();
    LI.unbind();
}

/// A fixed line buffer (formatting without the heap).
struct LineBuf {
    b: [u8; 2048],
    n: usize,
}

impl core::fmt::Write for LineBuf {
    fn write_str(&mut self, s: &str) -> core::fmt::Result {
        let end = self.n + s.len();
        if end > self.b.len() {
            return Err(core::fmt::Error);
        }
        self.b[self.n..end].copy_from_slice(s.as_bytes());
        self.n = end;
        Ok(())
    }
}

/// §36.32: the frozen-car census (vector census through the fail-closed
/// reader, record with the still-twice table, frame begin, take, fold,
/// snapshot delta, line) never touches the heap.
#[test]
fn substep_probe_census_paths_are_allocation_free() {
    use core::fmt::Write as _;
    use sim_runtime::substep_probe::{
        Bucket, CensusCells, FLAG_FROZEN, FrozenLine, LINKS, ProbeFrame, ProbeStats, SiteFrame,
        StillTable, census_vector,
    };
    const VEH: u32 = 0x0100_0000;
    const ARR: u32 = 0x0200_0000;
    const E: u32 = 0x0300_0000;
    let mut m = SparseMemory::new();
    m.map_zeroed(VEH, 0x240);
    m.poke(VEH + 0x110, ARR);
    m.poke(VEH + 0x114, ARR + 4 * 0x38);
    m.map_zeroed(ARR, 4 * 0x38);
    m.poke(ARR + 0x38 + 0x18, E);
    m.poke(ARR + 0x38 + 0x1c, E + 20 * 40);
    m.map_zeroed(E, 20 * 40);
    for i in 0..40u32 {
        let moved = if i % 5 == 0 { 2.0f32 } else { 1.0 };
        m.poke_slice(E + 20 * i, &[1.0f32.to_bits(), moved.to_bits(), 0, 0, i]);
    }
    let cells = CensusCells::new();
    let table = StillTable::new();
    let stats = ProbeStats::new();
    let mut base = stats.snapshot();
    for frame in 0..200u32 {
        let ((), allocs) = counted(|| {
            let mut f = ProbeFrame::new(FLAG_FROZEN);
            for _ in 0..3 {
                let b = f.begin_piece();
                table.begin();
                let r = census_vector(&m, &LINKS, VEH, 1, 0, ARR + 0x38 + 0x18);
                cells.record(&table, 0, b, 1, 0, r);
                let r = census_vector(&m, &LINKS, VEH, 1, 1, ARR + 0x38 + 0x18);
                cells.record(&table, 0, b, 1, 1, r);
                cells.record(
                    &table,
                    1,
                    b,
                    7,
                    0,
                    r.map(|mut c| {
                        c.moved = 0;
                        c
                    }),
                );
            }
            let mut g = ProbeFrame::new(FLAG_FROZEN);
            let b = g.begin_pass(0.25);
            assert_eq!(b, Bucket::Unknown);
            cells.outside(1);
            stats.record_frame(true, &f, &cells.take(), &SiteFrame::default());
            let now = stats.snapshot();
            let d = now.since(&base);
            base = now;
            let mut line = LineBuf { b: [0; 2048], n: 0 };
            assert!(
                write!(
                    line,
                    "car_step frozen hour (game min 1 -> 2): {}",
                    FrozenLine(&d)
                )
                .is_ok()
            );
            assert!(line.n > 100);
        });
        assert_eq!(allocs, 0, "frame {frame} allocated {allocs} times");
    }
    let s = stats.snapshot();
    // Per frame: 3 pieces of two link calls (dir 0 counted: 40 live, 8
    // moved; dir 1 refused for its shape: the argument is dir 0's vector)
    // and one still box call.
    assert_eq!(s.frames, 200);
    assert_eq!(s.substeps, [200, 400, 0]);
}

/// §36.35: the fast walk of the census and two-rate stepping (window
/// refresh, window hits, every `need`, the invalid-window fallback, the
/// checked setting) never touches the heap.
#[test]
fn car_step_walk_fast_paths_are_allocation_free() {
    use sim_runtime::substep_probe::{
        BOXES, CensusCells, LINKS, Need, StillTable, VecWindow, census_vector, walk_in,
    };
    const VEH: u32 = 0x0100_0000;
    const ARR: u32 = 0x0200_0000;
    const BOX: u32 = 0x0280_0000;
    const E: u32 = 0x0300_0000;
    let mut m = SparseMemory::new();
    m.map_zeroed(VEH, 0x240);
    m.poke(VEH + 0x110, ARR);
    m.poke(VEH + 0x114, ARR + 4 * 0x38);
    m.poke(VEH + 0x22c, BOX);
    m.poke(VEH + 0x230, BOX + 2 * 0x40);
    m.map_zeroed(ARR, 4 * 0x38);
    m.map_zeroed(BOX, 2 * 0x40);
    m.poke(ARR + 3 * 0x38 + 0x28, E);
    m.poke(ARR + 3 * 0x38 + 0x2c, E + 20 * 40);
    m.poke(BOX + 0x40 + 0x10, E);
    m.poke(BOX + 0x40 + 0x14, E + 20 * 40);
    m.map_zeroed(E, 20 * 40);
    for i in 0..40u32 {
        let moved = if i % 5 == 0 { 2.0f32 } else { 1.0 };
        m.poke_slice(E + 20 * i, &[1.0f32.to_bits(), moved.to_bits(), 0, 0, i]);
    }
    let mut bad = m.clone();
    bad.poke(VEH + 0x114, ARR + 3 * 0x38 + 4);
    fn readable(m: &SparseMemory) -> impl Fn(u32, u32) -> u32 + '_ {
        move |a, n| {
            let mut i = 0;
            while i < n && m.read_pod::<u8>(a.wrapping_add(i)).is_some() {
                i += 1;
            }
            i
        }
    }
    let (rm, rb) = (readable(&m), readable(&bad));
    let wins = [VecWindow::new(), VecWindow::new(), VecWindow::new()];
    let cells = CensusCells::new();
    let table = StillTable::new();
    let mut fell_total = 0u32;
    for frame in 0..200u32 {
        let ((), allocs) = counted(|| {
            for w in &wins {
                w.invalidate();
            }
            for _piece in 0..3 {
                for need in [Need::All, Need::Live, Need::AnyChanged, Need::MovedAndStill] {
                    for (kind, l, w, link, vec) in [
                        (0usize, &LINKS, &wins[0], 3u32, ARR + 3 * 0x38 + 0x28),
                        (1, &BOXES, &wins[1], 1, BOX + 0x40 + 0x10),
                    ] {
                        // SAFETY: host memory.
                        let (r, fell) = unsafe {
                            walk_in(
                                w,
                                &m,
                                true,
                                l,
                                (VEH, link, 1, vec),
                                need,
                                || w.refresh(&m, &rm, l, VEH),
                                || census_vector(&m, l, VEH, link, 1, vec),
                            )
                        };
                        assert!(!fell);
                        assert!(r.is_ok());
                        if need == Need::All {
                            cells.record(
                                &table,
                                kind,
                                sim_runtime::substep_probe::Bucket::First,
                                link,
                                1,
                                r,
                            );
                        }
                    }
                    // The invalid window: the checked path, counted.
                    let w = &wins[2];
                    // SAFETY: host memory.
                    let (r, fell) = unsafe {
                        walk_in(
                            w,
                            &bad,
                            true,
                            &LINKS,
                            (VEH, 2, 1, ARR + 2 * 0x38 + 0x28),
                            need,
                            || w.refresh(&bad, &rb, &LINKS, VEH),
                            || census_vector(&bad, &LINKS, VEH, 2, 1, ARR + 2 * 0x38 + 0x28),
                        )
                    };
                    assert!(fell && r.is_ok());
                    fell_total += 1;
                    cells.checked(0);
                    // The checked setting.
                    // SAFETY: host memory.
                    let (r, fell) = unsafe {
                        walk_in(
                            &wins[0],
                            &m,
                            false,
                            &LINKS,
                            (VEH, 3, 1, ARR + 3 * 0x38 + 0x28),
                            need,
                            || None,
                            || census_vector(&m, &LINKS, VEH, 3, 1, ARR + 3 * 0x38 + 0x28),
                        )
                    };
                    assert!(!fell && r.is_ok());
                }
            }
            let f = cells.take();
            assert_eq!(f.checked, [12, 0]);
        });
        assert_eq!(allocs, 0, "frame {frame} allocated {allocs} times");
    }
    assert_eq!(fell_total, 200 * 12);
    // One refresh per window per frame.
    assert_eq!(wins[0].take_refreshes(), 200);
    assert_eq!(wins[1].take_refreshes(), 200);
    assert_eq!(wins[2].take_refreshes(), 200);
}

/// §36.32: the part timing's Rust side (frame timing, site cells take,
/// fold, group sums, both lines) never touches the heap.
#[test]
fn substep_probe_part_time_paths_are_allocation_free() {
    use core::fmt::Write as _;
    use core::sync::atomic::Ordering;
    use sim_runtime::substep_probe::{
        Bucket, Calibration, CensusFrame, FLAG_PART_TIME, GroupsLine, PartsLine, ProbeFrame,
        ProbeStats, SITE_CALLS, SITE_LO, SLOTS, take_site_cells,
    };
    use sim_runtime::substep_skip::SkipGroup;
    let stats = ProbeStats::new();
    let _ = take_site_cells();
    let mut base = stats.snapshot();
    for frame in 0..200u32 {
        let ((), allocs) = counted(|| {
            let mut f = ProbeFrame::new(FLAG_PART_TIME);
            for _ in 0..4 {
                let b = f.begin_piece();
                f.add_whole(1_000);
                // What a timed stub leaves: one call of 120 ticks at #7.
                let i = 5 * SLOTS + b as usize;
                SITE_CALLS[i].fetch_add(1, Ordering::Relaxed);
                SITE_LO[i].fetch_add(120, Ordering::Relaxed);
            }
            let s = take_site_cells();
            stats.record_frame(true, &f, &CensusFrame::default(), &s);
            let now = stats.snapshot();
            let d = now.since(&base);
            base = now;
            let c = Calibration {
                arm: (0, 0),
                now: (4_000_000_000, 1_000_000_000),
            };
            let mut line = LineBuf { b: [0; 2048], n: 0 };
            assert!(write!(line, "car_step parts (hour): {}", PartsLine(&d, c)).is_ok());
            let mut line = LineBuf { b: [0; 2048], n: 0 };
            assert!(write!(line, "car_step parts groups (hour): {}", GroupsLine(&d, c)).is_ok());
        });
        assert_eq!(allocs, 0, "frame {frame} allocated {allocs} times");
    }
    let x = stats.snapshot();
    assert_eq!(x.whole_ticks, [200_000, 600_000, 0]);
    assert_eq!(x.group(SkipGroup::Follow, Bucket::Later), (600, 72_000));
}

/// §36.33: two-rate stepping's Rust side (piece begin, decision, integrator
/// skip test, move record, frame fold, line) never touches the heap.
#[test]
fn two_rate_paths_are_allocation_free() {
    use core::fmt::Write as _;
    use sim_runtime::substep_probe::VecCount;
    use sim_runtime::substep_probe::{LINKS, Win, locate};
    use sim_runtime::two_rate::{
        Cells, Decision, Frame, Line, PieceState, Stats, Table, after_integrator, cull_skips,
        decide, integrator_skips,
    };
    static TABLE: Table = Table::new();
    // §36.35.8: the cull decision (locate + cull_skips) on every piece.
    let win = Win {
        base: 0x0200_0000,
        count: 50_000,
    };
    let mut culls_skipped = 0u32;
    let cells = Cells::new();
    let st = PieceState::new();
    let stats = Stats::new();
    let still = Ok(VecCount {
        live: 3,
        begin: 0x100,
        end: 0x13c,
        ..VecCount::default()
    });
    let moving = Ok(VecCount {
        live: 2,
        changed: 1,
        begin: 0x200,
        end: 0x228,
        ..VecCount::default()
    });
    let mut skips = 0u32;
    let mut base = stats.snapshot();
    for frame in 0..300u32 {
        let ((), allocs) = counted(|| {
            let mut f = Frame::new(true);
            for _ in 0..6 {
                f.begin_piece(&st, &TABLE, true);
                for (link, s) in [(1u32, still), (2, moving), (40_000, still)] {
                    if decide(&TABLE, &cells, st.now(), link, 0, s) == Decision::Skip {
                        skips += 1;
                    }
                    if !integrator_skips(&TABLE, &cells, st.now(), link, 0) {
                        after_integrator(&TABLE, st.now(), link, 0, s);
                    }
                    let at = locate(win, &LINKS, win.base + link * 0x38 + 0x18);
                    if cull_skips(&TABLE, &cells, st.now(), None, at) {
                        culls_skipped += 1;
                    }
                }
            }
            st.end();
            stats.record_frame(true, &f, &cells.take());
            let now = stats.snapshot();
            let d = now.since(&base);
            base = now;
            let mut line = LineBuf { b: [0; 2048], n: 0 };
            assert!(
                write!(
                    line,
                    "car_step two-rate hour (game min 1 -> 2): {}",
                    Line(&d)
                )
                .is_ok()
            );
        });
        assert_eq!(allocs, 0, "frame {frame} allocated {allocs} times");
    }
    // Link 1 is still: skipped on pieces 2..6 of every frame (5 x 300);
    // its cull likewise.
    assert_eq!(skips, 1_500);
    assert_eq!(culls_skipped, 1_500);
    let x = stats.snapshot();
    assert_eq!((x.frames, x.pieces), (300, 1_800));
}

/// §36.33.7: the class rule's Rust side (class per frame, per-piece acts,
/// accumulators, hand-off counts, fold, line) never touches the heap.
#[test]
fn two_rate_class_paths_are_allocation_free() {
    use core::fmt::Write as _;
    use sim_runtime::substep_probe::VecCount;
    use sim_runtime::two_rate::{
        Act, CLASS_QUEUE, Cells, ClassLine, ClassNow, Frame, PieceState, Stats, Table,
        after_integrator_classes, follow_classes, follow_needs_walk, integrate_classes,
        prepass_classes,
    };
    static TABLE: Table = Table::new();
    let cells = Cells::new();
    let st = PieceState::new();
    let stats = Stats::new();
    let walk = |live, moved| {
        Ok(VecCount {
            live,
            moved,
            changed: moved,
            begin: 0x100,
            end: 0x100 + 20 * live,
        })
    };
    let dirs = [(1u32, walk(4, 2)), (2, walk(3, 3)), (3, walk(5, 0))];
    let mut base = stats.snapshot();
    let mut coarse = 0u32;
    for frame in 0..200u32 {
        let ((), allocs) = counted(|| {
            let mut f = Frame {
                on: true,
                mode: CLASS_QUEUE,
                dt_bits: 0.0667f32.to_bits(),
                k: 6,
                ..Frame::OFF
            };
            for _ in 0..6 {
                f.begin_piece(&st, &TABLE, true);
                let (piece, _) = st.now();
                let (fr, _, last) = st.frame();
                let now = ClassNow {
                    piece,
                    frame: fr,
                    last,
                    fine: CLASS_QUEUE,
                };
                for (link, w) in dirs {
                    let _ = prepass_classes(&TABLE, &cells, now, link, 0);
                    let sig = follow_needs_walk(&TABLE, &cells, now, link, 0).then_some(w);
                    let a = follow_classes(&TABLE, &cells, now, link, 0, sig);
                    let b = integrate_classes(&TABLE, &cells, now, link, 0);
                    assert_eq!(a, b);
                    if a == Act::Coarse {
                        coarse += 1;
                    }
                    if a != Act::Skip {
                        after_integrator_classes(&TABLE, &cells, now, link, 0, a == Act::Coarse, w);
                    }
                }
            }
            st.end();
            stats.record_frame(true, &f, &cells.take());
            let now = stats.snapshot();
            let d = now.since(&base);
            base = now;
            let mut line = LineBuf { b: [0; 2048], n: 0 };
            assert!(
                write!(
                    line,
                    "car_step two-rate classes hour (game min 1 -> 2): {}",
                    ClassLine(&d, CLASS_QUEUE)
                )
                .is_ok()
            );
        });
        assert_eq!(allocs, 0, "frame {frame} allocated {allocs} times");
    }
    // Frame 1 has no record (all fine); from frame 2 the flow and still
    // directions take one coarse call per frame: 2 x 199.
    assert_eq!(coarse, 2 * 199);
}

/// §36.36: the part paths of two-rate stepping (the plan of every piece,
/// the part decisions and counts, the box cars, the links writer with the
/// pre-pass coarse, the fold and the class line with the parts, the
/// install line) allocate nothing.
/// §36.39: the pre-pass by class (the walk and lane decisions, the
/// marks over a vector, the share rule) and its lines, 200 frames of 6
/// pieces: no allocation.
#[test]
fn two_rate_prepass_paths_are_allocation_free() {
    use core::fmt::Write as _;
    use sim_runtime::substep_probe::{Refusal, VecCount};
    use sim_runtime::two_rate::{
        Act, CLASS_FLOW, Cells, ClassNow, Frame, Marks, PREPASS_LANES, PREPASS_WALK, PieceState,
        PrepassAct, PrepassLine, Stats, Table, after_integrator_classes, follow_classes,
        integrate_classes, lane_call, note_present, note_standing, walk_call,
    };
    static TABLE: Table = Table::new();
    static MARKS: Marks = Marks::new();
    TABLE.set_flow_min(5_000);
    let cells = Cells::new();
    let st = PieceState::new();
    let stats = Stats::new();
    let mode = CLASS_FLOW | PREPASS_WALK | PREPASS_LANES;
    // Four entries: two standing (cars 3, 4), one moving (5), one dead.
    let base = 0x0010_0000u32;
    let mut mem = SparseMemory::new();
    let e: [[u32; 5]; 4] = [
        [0x40, 0x40, 1, 1, 3],
        [0x44, 0x44, 1, 1, 4],
        [0x48, 0x4c, 1, 1, 5],
        [0, 0, 0, 0, u32::MAX],
    ];
    mem.map(
        base,
        e.iter()
            .flat_map(|x| x.iter().flat_map(|w| w.to_le_bytes()))
            .collect(),
    );
    let w = Ok(VecCount {
        live: 3,
        moved: 1,
        changed: 1,
        begin: base,
        end: base + 80,
    });
    let mut base_snap = stats.snapshot();
    let mut skipped = 0u32;
    for frame in 0..200u32 {
        let ((), allocs) = counted(|| {
            let mut f = Frame {
                on: true,
                mode,
                dt_bits: 0.0667f32.to_bits(),
                k: 6,
                ..Frame::OFF
            };
            for _ in 0..6 {
                f.begin_piece(&st, &TABLE, true);
                let (piece, _) = st.now();
                let (fr, _, last) = st.frame();
                let now = ClassNow {
                    piece,
                    frame: fr,
                    last,
                    fine: CLASS_FLOW,
                };
                for x in &e {
                    let a = walk_call(
                        &st,
                        &TABLE,
                        &MARKS,
                        &cells,
                        frame % 50 != 7,
                        (4, 1),
                        (x[4], x[0]),
                    );
                    if a == PrepassAct::Skip {
                        skipped += 1;
                    }
                }
                let _ = lane_call(&st, &TABLE, &cells, true, (4, 1));
                let a = follow_classes(&TABLE, &cells, now, 4, 1, Some(w));
                if a == Act::Coarse {
                    // SAFETY: the mapped synthetic vector.
                    unsafe { note_present(&mem, &TABLE, &MARKS, fr, 4, 1, w, true) };
                }
                let b = integrate_classes(&TABLE, &cells, now, 4, 1);
                assert_eq!(a, b);
                if b != Act::Skip {
                    after_integrator_classes(&TABLE, &cells, now, 4, 1, b == Act::Coarse, w);
                    if b == Act::Coarse {
                        // SAFETY: as above.
                        unsafe {
                            note_standing(&mem, &TABLE, &MARKS, &cells, fr, 4, 1, w, true);
                            note_standing(
                                &mem,
                                &TABLE,
                                &MARKS,
                                &cells,
                                fr,
                                5,
                                1,
                                Err(Refusal::Read),
                                true,
                            );
                        }
                    }
                }
            }
            st.end();
            stats.record_frame(true, &f, &cells.take());
            let now = stats.snapshot();
            let d = now.since(&base_snap);
            base_snap = now;
            let mut line = LineBuf { b: [0; 2048], n: 0 };
            assert!(
                write!(
                    line,
                    "car_step two-rate pre-pass hour (game min 1 -> 2): {}",
                    PrepassLine(&d, mode, 5_000)
                )
                .is_ok()
            );
        });
        assert_eq!(allocs, 0, "frame {frame}");
    }
    // The direction is `queue` (1 of 3 moved < 0.5): coarse every frame;
    // cars 3 and 4 are skipped on pieces 2..6 of every frame after the
    // first marks (minus the other-this frames).
    assert!(skipped > 0);
    TABLE.set_flow_min(0);
}

#[test]
fn two_rate_part_paths_are_allocation_free() {
    use core::fmt::Write as _;
    use sim_runtime::substep_probe::{Refusal, VecCount};
    use sim_runtime::two_rate::{
        Act, COARSE_PARTS, Cells, ClassInstall, ClassLine, ClassNow, Frame, MODE_NONE, PARTS_FORM,
        PartSite, PieceState, Stats, Table, after_integrator_classes, box_cars, follow_classes,
        integrate_classes, part_call, plan_for, prepass_classes_parts,
    };
    static TABLE: Table = Table::new();
    let cells = Cells::new();
    let st = PieceState::new();
    let stats = Stats::new();
    let mode = MODE_NONE | PARTS_FORM | COARSE_PARTS;
    let w = Ok(VecCount {
        live: 3,
        moved: 0,
        changed: 0,
        begin: 0x100,
        end: 0x100 + 60,
    });
    let sites = [
        PartSite::Prepass,
        PartSite::BoxWriter,
        PartSite::BoxFollow,
        PartSite::BoxIntegrate,
        PartSite::LotFollow,
        PartSite::LotDrive,
        PartSite::LotDepart,
    ];
    let mut base = stats.snapshot();
    let mut ran = 0u32;
    for frame in 0..200u32 {
        let ((), allocs) = counted(|| {
            let mut f = Frame {
                on: true,
                mode,
                dt_bits: 0.0667f32.to_bits(),
                k: 6,
                ..Frame::OFF
            };
            for _ in 0..6 {
                f.begin_piece(&st, &TABLE, true);
                let plan = st.plan();
                let (piece, _) = st.now();
                assert_eq!(plan, plan_for(mode, piece));
                let (fr, _, last) = st.frame();
                let now = ClassNow {
                    piece,
                    frame: fr,
                    last,
                    fine: 0,
                };
                for site in sites {
                    if part_call(&cells, plan, frame % 50 != 7, site) != Act::Skip {
                        ran += 1;
                    }
                }
                box_cars(&cells, w, false);
                box_cars(&cells, Err(Refusal::Read), true);
                let _ = prepass_classes_parts(&TABLE, &cells, now, plan, 4, 1);
                let a = follow_classes(&TABLE, &cells, now, 4, 1, Some(w));
                let b = integrate_classes(&TABLE, &cells, now, 4, 1);
                assert_eq!(a, b);
                if b != Act::Skip {
                    after_integrator_classes(&TABLE, &cells, now, 4, 1, b == Act::Coarse, w);
                }
            }
            st.end();
            stats.record_frame(true, &f, &cells.take());
            let now = stats.snapshot();
            let d = now.since(&base);
            base = now;
            let mut line = LineBuf { b: [0; 2048], n: 0 };
            assert!(
                write!(
                    line,
                    "car_step two-rate classes hour (game min 1 -> 2): {}",
                    ClassLine(&d, mode)
                )
                .is_ok()
            );
            let mut line = LineBuf { b: [0; 2048], n: 0 };
            assert!(
                write!(
                    line,
                    "{}",
                    ClassInstall {
                        mode,
                        sites: " #6 0x7360b7->0x735d90 prepass ret 0x0 two-rate;",
                        walk: "walk fast",
                    }
                )
                .is_ok()
            );
        });
        assert_eq!(allocs, 0, "frame {frame} allocated {allocs} times");
    }
    // Per frame: piece 1 runs all 7 sites (other this or not); pieces 2..6
    // run none, except in the 4 frames with another object, where every
    // call runs at the fine step: 196 x 7 + 4 x 6 x 7.
    assert_eq!(ran, 196 * 7 + 4 * 6 * 7);
}

/// §36.34: the crossing headway (the slot-37 clock events of every kind,
/// the record of first crossings, headways, the same car, keys beyond the
/// table, the fold, the hour delta and the lines) never touches the heap.
#[test]
fn crossing_headway_paths_are_allocation_free() {
    use core::fmt::Write as _;
    use core::sync::atomic::AtomicU32;
    use sim_runtime::crossing::headway::{
        C_CROSSINGS, C_HEADWAYS, Headway, HeadwayCells, HeadwayClock, HeadwayLine, HeadwayStats,
        HeadwayTable, InstallLine, TABLE_LINKS,
    };
    static TABLE: HeadwayTable = HeadwayTable::new();
    static ON: AtomicU32 = AtomicU32::new(0);
    let clock = HeadwayClock::new();
    let cells = HeadwayCells::new();
    let stats = HeadwayStats::new();
    let hw = Headway {
        on: &ON,
        clock: &clock,
        table: &TABLE,
        cells: &cells,
        stats: &stats,
    };
    hw.bind();
    let mut base = stats.snapshot();
    for frame in 0..500u32 {
        let ((), allocs) = counted(|| {
            match frame % 4 {
                0 => hw.pass(0.02),
                1 => hw.pass(0.15),
                2 => hw.pass(f32::NAN),
                _ => {
                    for _ in 0..6 {
                        hw.substep(0.0125);
                    }
                    hw.extra(1.0 / 8192.0);
                }
            }
            for lane in 0..4u32 {
                let car = 0x0100_0000 + (frame % 3) * 0x100;
                hw.record(frame % 50, frame & 1, lane, car, 0, lane == 3);
                hw.record(frame % 50, frame & 1, lane, car, 0, false);
            }
            hw.record(TABLE_LINKS, 0, 0, 0x0100_0000, 0, false);
            hw.record(7, 0, 0, 0x0100_0000, 0x400, false);
            // §36.41 item 5: the stood split through the live delay state
            // (unarmed here: unknown) and a closure.
            hw.record_with(9, 0, 1, 0x0100_2000, 0, false, &|p, n| {
                sim_runtime::delay_count::live_state().stood_since(0x0100_2000, p, n)
            });
            hw.record_with(9, 0, 1, 0x0100_3000, 0, false, &|p, n| Some(p != n));
            hw.end_frame();
            let now = stats.snapshot();
            let d = now.since(&base);
            base = now;
            let mut line = LineBuf { b: [0; 2048], n: 0 };
            assert!(
                write!(
                    line,
                    "crossing headway hour (game min 1 -> 2): {}",
                    HeadwayLine(&d)
                )
                .is_ok()
            );
            let mut line = LineBuf { b: [0; 2048], n: 0 };
            assert!(write!(line, "{InstallLine}").is_ok());
            let mut line = LineBuf { b: [0; 2048], n: 0 };
            assert!(write!(line, "{}", sim_runtime::crossing::headway::WideLine(&d)).is_ok());
            let mut line = LineBuf { b: [0; 2048], n: 0 };
            assert!(write!(line, "{}", sim_runtime::crossing::headway::StoodLine(&d)).is_ok());
            let mut line = LineBuf { b: [0; 2048], n: 0 };
            assert!(write!(line, "{}", sim_runtime::crossing::headway::FrameLine(&d)).is_ok());
            let mut line = LineBuf { b: [0; 2048], n: 0 };
            assert!(write!(line, "{}", sim_runtime::crossing::headway::ApproachLine(&d)).is_ok());
        });
        assert_eq!(allocs, 0, "frame {frame} allocated {allocs} times");
    }
    let x = stats.snapshot();
    assert_eq!(x.frames, 500);
    assert_eq!(
        x.get(C_CROSSINGS),
        500 * 12,
        "10 + the two stood-split records"
    );
    assert!(x.get(C_HEADWAYS) > 0);
    let ((), allocs) = counted(|| hw.unbind());
    assert_eq!(allocs, 0);
}

/// §36.34: the pad (the frame rule, the wait on a fake clock with every
/// guard, the fold, the hour delta and the lines) never touches the heap.
#[test]
fn car_pad_paths_are_allocation_free() {
    use core::cell::Cell;
    use core::fmt::Write as _;
    use sim_runtime::car_pad::{
        InstallLine, MAX_MEASURED_NS, PadFrame, PadKind, PadLine, PadStats,
    };
    use sim_runtime::car_step::{CarStepPlan, PassReason, Pieces, PlanKind};
    let stats = PadStats::new();
    let split = CarStepPlan {
        car: true,
        kind: PlanKind::Split {
            pieces: Pieces {
                k: 6,
                step: 0.0125,
                last: 0.0125,
            },
            cost_fn: 0x0040_0000,
            extra: 0,
        },
    };
    let pass = CarStepPlan::pass(true, PassReason::Timing);
    let dead = CarStepPlan::pass(true, PassReason::Tripped);
    let now = Cell::new(0u64);
    let mut base = stats.snapshot();
    for frame in 0..500u32 {
        let ((), allocs) = counted(|| {
            let plan = match frame % 3 {
                0 => &split,
                1 => &pass,
                _ => &dead,
            };
            let mut f = PadFrame::of(3, plan);
            let read = || {
                now.set(now.get() + 900);
                now.get()
            };
            now.set(10_000);
            let _ = f.after(PadKind::Cost, 10_000, true, read);
            for _ in 0..6 {
                now.set(100_000);
                let _ = f.after(PadKind::Piece, 100_000, true, read);
            }
            now.set(500_000);
            let _ = f.after(PadKind::Pass, 500_000, true, read);
            let _ = f.after(PadKind::Piece, 0, true, read);
            let _ = f.after(PadKind::Piece, MAX_MEASURED_NS + 1, true, read);
            let _ = f.after(PadKind::Piece, 5, false, read);
            stats.record_frame(&f);
            let s = stats.snapshot();
            let d = s.since(&base);
            base = s;
            let mut line = LineBuf { b: [0; 2048], n: 0 };
            assert!(
                write!(
                    line,
                    "car_step pad hour (game min 1 -> 2): {}",
                    PadLine(&d, 3)
                )
                .is_ok()
            );
            let mut line = LineBuf { b: [0; 2048], n: 0 };
            assert!(write!(line, "{}", InstallLine(3)).is_ok());
        });
        assert_eq!(allocs, 0, "frame {frame} allocated {allocs} times");
    }
    let x = stats.snapshot();
    // Frames 0, 1 (mod 3) are padded (167 + 167), frames 2 (mod 3) are
    // dead (166).
    assert_eq!((x.frames, x.dead_frames), (334, 166));
    assert_eq!(x.pieces, 334 * 6);
    assert!(x.padded_ns >= 3 * x.measured_ns);
}

/// §36.37: the head release (the decision, the body with its write and its
/// counts, the record, the follow-up ring with overflow, the frame scope
/// with its piece calls, the fold, the hour delta and the line) never
/// touches the heap.
#[test]
fn head_release_paths_are_allocation_free() {
    use core::cell::Cell as StdCell;
    use core::fmt::Write as _;
    use sim_runtime::fast_step::FastIdent;
    use sim_runtime::head_release::{
        GoRecord, HeadCell, HeadCells, HeadMode, HeadReport, HeadScope, HeadState, HeadStats, Path,
        RING, ReleaseRing, decide, release,
    };
    static ST: HeadState = HeadState::new();
    static ID: FastIdent = FastIdent::new();
    static RC: GoRecord = GoRecord::new();
    static CL: HeadCells = HeadCells::new();
    static RG: ReleaseRing = ReleaseRing::new();
    static SS: HeadStats = HeadStats::new();
    let sc = HeadScope {
        state: &ST,
        ident: &ID,
        rec: &RC,
        cells: &CL,
        ring: &RG,
        stats: &SS,
    };
    const CAR: u32 = 0x54AB_DF8C;
    let (veh, tid) = (0x0300_0000u32, 9u32);
    ID.bind(CAR);
    sc.arm(HeadMode::Both);
    sc.observe(veh, CAR, tid);
    let flags = StdCell::new(0u32);
    let mut base = SS.snapshot();
    let modes = [
        HeadMode::Count,
        HeadMode::Signal,
        HeadMode::Merge,
        HeadMode::Both,
    ];
    for frame in 0..300u32 {
        let ((), allocs) = counted(|| {
            let mode = modes[(frame % 4) as usize];
            assert!(sc.begin(veh, tid, false, || 0x0611_0000));
            for piece in 0..3u32 {
                sc.piece_begin();
                for car in 0..(RING as u32 / 2 + 3) {
                    let a = 0x0500_0000 + car * 0x200;
                    RC.set(a, piece);
                    let _ = RC.leg_for(a);
                    flags.set(if car % 2 == 0 { 0x80 } else { 0x100 | 0x20 });
                    let v = if car % 5 == 0 { 3.0f32.to_bits() } else { 0 };
                    let rd = |x: u32| if x == a + 0x40 { flags.get() } else { v };
                    let wr = |_, x| flags.set(x);
                    let path = if car % 3 == 0 {
                        Path::Plain
                    } else {
                        Path::Turn
                    };
                    let _ = release(&rd, &wr, a, path, mode, &CL, &RG);
                    let _ = decide(flags.get(), v, path.kinds(), mode);
                    RC.clear();
                    CL.bump(HeadCell::Queries);
                }
                sc.piece_end(&|x| (x & 0x200 == 0).then_some(1.0f32.to_bits()));
            }
            let _ = RG.push(0x0500_0000);
            sc.end(true, &|_| None);
            let now = SS.snapshot();
            let d = now.delta(&base);
            base = now;
            let mut line = LineBuf { b: [0; 2048], n: 0 };
            assert!(
                write!(
                    line,
                    "head_release hour (game min 1 -> 2): {}",
                    HeadReport { s: &d, mode }
                )
                .is_ok()
            );
        });
        assert_eq!(allocs, 0, "frame {frame} allocated {allocs} times");
    }
    let x = SS.snapshot();
    assert_eq!(x.frames, 300);
    assert!(x.n(HeadCell::SignalTurn) + x.n(HeadCell::SignalPlain) > 0);
    assert!(x.n(HeadCell::MergeTurn) > 0 && x.n(HeadCell::RingFull) == 0);
    assert_eq!(x.n(HeadCell::AtFrameEnd), 300);
    let ((), allocs) = counted(|| sc.disarm());
    assert_eq!(allocs, 0);
}

/// §36.41: the delay count's bodies (the serial with its sweep, every
/// release site, the speed update with its table), the fold, the delta and
/// every line never touch the heap.
#[test]
fn delay_count_paths_are_allocation_free() {
    use core::fmt::Write as _;
    use core::sync::atomic::AtomicU32;
    use sim_runtime::crossing::headway::HeadwayClock;
    use sim_runtime::delay_count::{
        C_LD, C_SL, Current, Delay, DelayCells, DelayState, DelayStats, FACTS, Hint, KINDS,
        KINDS_LINE_1, LagLine, MainLine, PathLine, Recs, Regs, ReleaseLine, Site, StreakLine,
    };
    use sim_runtime::fast_step::FastIdent;
    static ST: DelayState = DelayState::new();
    static ID: FastIdent = FastIdent::new();
    static CK: HeadwayClock = HeadwayClock::new();
    static HS: AtomicU32 = AtomicU32::new(0);
    static RC: Recs = Recs::new();
    static HN: Hint = Hint::new();
    static CU: Current = Current::new();
    static EX: sim_runtime::delay_count::ExitCall = sim_runtime::delay_count::ExitCall::new();
    static CL: DelayCells = DelayCells::new();
    static SS: DelayStats = DelayStats::new();
    static LA: sim_runtime::late_admission::Late = sim_runtime::late_admission::Late::new();
    static FL: sim_runtime::delay_count::flow::Flow = sim_runtime::delay_count::flow::Flow::new();
    static UBW: sim_runtime::micro_step::unblock::Walk =
        sim_runtime::micro_step::unblock::Walk::new();
    let d = Delay {
        state: &ST,
        ident: &ID,
        clock: &CK,
        h_stamp: &HS,
        recs: &RC,
        hint: &HN,
        cur: &CU,
        ec: &EX,
        cells: &CL,
        stats: &SS,
        la: &LA,
        flow: &FL,
        ub: &UBW,
    };
    const CAR: u32 = 0x54AB_DF8C;
    let (veh, tid) = (0x0300_0000u32, 9u32);
    ID.bind(CAR);
    d.arm();
    d.observe(veh, CAR, tid);
    // 64 cars: agent i at 0x0100_0000 + 0x200 i, entry at 0x0200_0000 +
    // 0x20 i with transIdx 3 i; words in one flat vector (allocated here).
    const N: u32 = 64;
    let mem = std::cell::RefCell::new(vec![0u32; (N as usize) * 0x80 + (N as usize) * 8]);
    let idx = |a: u32| -> Option<usize> {
        if (0x0100_0000..0x0100_0000 + N * 0x200).contains(&a) {
            Some(((a - 0x0100_0000) / 4) as usize)
        } else if (0x0200_0000..0x0200_0000 + N * 0x20).contains(&a) {
            Some((N as usize) * 0x80 + ((a - 0x0200_0000) / 4) as usize)
        } else {
            None
        }
    };
    let rd = |a: u32| idx(a).map_or(0, |i| mem.borrow()[i]);
    let wr = |a: u32, v: u32| {
        if let Some(i) = idx(a) {
            mem.borrow_mut()[i] = v;
        }
    };
    for i in 0..N {
        wr(0x0200_0000 + 0x20 * i + FACTS.trans_idx, 3 * i);
    }
    let mut base = SS.snapshot();
    let mut fbase = FL.stats.snapshot();
    for frame in 0..400u32 {
        let ((), allocs) = counted(|| {
            assert!(d.begin(veh, tid, false));
            for _piece in 0..3 {
                d.substep(0.0125f32.to_bits());
                for i in 0..N {
                    let (a, e) = (0x0100_0000 + 0x200 * i, 0x0200_0000 + 0x20 * i);
                    let r = Regs {
                        esi: a,
                        ebx: e,
                        eax: (frame + i) % 2,
                        args: [e, a, 1, 0, 0, 0, 0, 0],
                        ..Regs::default()
                    };
                    let site = Site::ALL[((frame + i) as usize) % (Site::ALL.len() - 1) + 1];
                    let c = d.pre(&rd, site, &r);
                    if matches!(
                        site,
                        Site::ExitPre | Site::ExitTurn | Site::ExitAllway | Site::ExitStop
                    ) {
                        // The box loop inside the call, then the post (a
                        // refusal makes the closure reader's dry call).
                        let lane = Regs {
                            ebp: a,
                            ebx: e + 0x10,
                            esi: veh,
                            caller: [1, 0],
                            ..r
                        };
                        let _ = d.post(&rd, Site::ExitLane, &lane, 0);
                    }
                    let _ = d.post(&rd, site, &r, c);
                    let _ = d.post(&rd, Site::Cross, &r, 0);
                    let moving = (frame + i) % 3 == 0;
                    let bound = [0x200, 0x10, 0x5, 0x400][((frame / 2 + i) % 4) as usize];
                    wr(a + FACTS.flags, if moving { bound } else { 0x201 });
                    wr(a + FACTS.speed, if moving { 5.0f32 } else { 0.0 }.to_bits());
                    wr(
                        a + FACTS.leader,
                        if i == 0 { u32::MAX } else { 3 * (i - 1) },
                    );
                    let v0 = if (frame + i) % 3 == 1 { 0.0f32 } else { 9.0 };
                    // §36.47: C's link / dir known (a few keys), the bit-7
                    // sightings, green releases on the keys, crossings.
                    let at = sim_runtime::delay_count::flow::MoveAt {
                        link: i % 4,
                        dir: 1,
                        rec: 0,
                    };
                    if !moving && (frame + i) % 5 == 0 {
                        wr(a + FACTS.flags, 0x81);
                    }
                    let _ = d.on_move_at(&rd, a, a, e, 0.5f32.to_bits(), v0.to_bits(), &at);
                    let g = Regs {
                        args: [i % 4, 1, 0, 0, 0, 0, 0, 0],
                        eax: 0,
                        ..r
                    };
                    let _ = d.post(&rd, Site::Green, &g, 0);
                    let _ = d.post(&rd, Site::Cross, &g, 0);
                    d.flow_crossing(i % 4, 1, 0, 0);
                    d.on_lean(&rd, a, e, 3 * i);
                    d.flow_headway(&sim_runtime::crossing::headway::Follow {
                        agent: a,
                        d: 819 * (i + 1),
                        df: 819 * frame,
                        nf: frame % 20,
                        prev_s: 1,
                        now_s: d.now().0,
                    });
                }
            }
            d.end(true);
            let now = SS.snapshot();
            let dd = now.delta(&base);
            base = now;
            let mut line = LineBuf { b: [0; 2048], n: 0 };
            assert!(
                write!(
                    line,
                    "delay_count hour (game min 1 -> 2): {}",
                    MainLine(&dd)
                )
                .is_ok()
            );
            let mut line = LineBuf { b: [0; 2048], n: 0 };
            assert!(write!(line, "{}", ReleaseLine(&dd, 0..KINDS_LINE_1)).is_ok());
            let mut line = LineBuf { b: [0; 2048], n: 0 };
            assert!(write!(line, "{}", ReleaseLine(&dd, KINDS_LINE_1..KINDS)).is_ok());
            let mut line = LineBuf { b: [0; 2048], n: 0 };
            assert!(write!(line, "{}", PathLine(&dd)).is_ok());
            let mut line = LineBuf { b: [0; 2048], n: 0 };
            assert!(write!(line, "{}", StreakLine(&dd, C_SL)).is_ok());
            let mut line = LineBuf { b: [0; 2048], n: 0 };
            assert!(write!(line, "{}", StreakLine(&dd, C_LD)).is_ok());
            let mut line = LineBuf { b: [0; 2048], n: 0 };
            assert!(write!(line, "{}", LagLine(&dd)).is_ok());
            let mut line = LineBuf { b: [0; 2048], n: 0 };
            assert!(write!(line, "{}", sim_runtime::delay_count::ExitLine(&dd)).is_ok());
            let mut line = LineBuf { b: [0; 2048], n: 0 };
            assert!(write!(line, "{}", sim_runtime::delay_count::BoxLine(&dd)).is_ok());
            let fs = FL.stats.snapshot();
            let fd = fs.delta(&fbase);
            fbase = fs;
            let mut line = LineBuf { b: [0; 2048], n: 0 };
            assert!(write!(line, "{}", sim_runtime::delay_count::flow::GreenLine(&fd)).is_ok());
            let mut line = LineBuf { b: [0; 2048], n: 0 };
            assert!(
                write!(
                    line,
                    "{}",
                    sim_runtime::delay_count::flow::GreenCarsLine(&fd)
                )
                .is_ok()
            );
            let mut line = LineBuf { b: [0; 2048], n: 0 };
            assert!(write!(line, "{}", sim_runtime::delay_count::flow::GateLine(&fd)).is_ok());
            let mut line = LineBuf { b: [0; 2048], n: 0 };
            assert!(write!(line, "{}", sim_runtime::delay_count::flow::TimeLine(&fd)).is_ok());
            for g in 0..sim_runtime::delay_count::flow::TGROUPS {
                let mut line = LineBuf { b: [0; 2048], n: 0 };
                assert!(
                    write!(
                        line,
                        "{}",
                        sim_runtime::delay_count::flow::DischargeLine(&fd, g)
                    )
                    .is_ok()
                );
            }
            let mut line = LineBuf { b: [0; 2048], n: 0 };
            assert!(
                write!(
                    line,
                    "{}",
                    sim_runtime::delay_count::flow::DischargeMoreLine(&fd)
                )
                .is_ok()
            );
            let mut line = LineBuf { b: [0; 2048], n: 0 };
            assert!(
                write!(
                    line,
                    "{}",
                    sim_runtime::delay_count::flow::GateSiteLine(&fd)
                )
                .is_ok()
            );
            let mut line = LineBuf { b: [0; 2048], n: 0 };
            assert!(
                write!(
                    line,
                    "{}",
                    sim_runtime::delay_count::flow::GateCrossLine(&fd)
                )
                .is_ok()
            );
        });
        assert_eq!(allocs, 0, "frame {frame} allocated {allocs} times");
    }
    let x = SS.snapshot();
    assert_eq!(x.frames, 400);
    assert_eq!(x.get(sim_runtime::delay_count::C_SUBSTEPS), 1200);
    let moved: u64 = (0..KINDS)
        .map(|k| x.get(sim_runtime::delay_count::C_MOVED + k))
        .sum();
    assert!(moved > 0);
    assert!(x.get(sim_runtime::delay_count::C_FIRST) > 0);
    assert!(x.get(C_SL) + x.get(C_SL + sim_runtime::delay_count::STREAK_CELLS) > 0);
    let fx = FL.stats.snapshot();
    assert!(fx.get(sim_runtime::delay_count::flow::G_STARTS) > 0);
    assert!(fx.get(sim_runtime::delay_count::flow::G_CROSS_IN) > 0);
    assert!(fx.get(sim_runtime::delay_count::flow::A_LEAN) > 0);
    assert!(
        (0..sim_runtime::delay_count::flow::GSITES)
            .map(|k| fx.get(sim_runtime::delay_count::flow::D_REFUSED + k))
            .sum::<u64>()
            > 0
    );
    let ((), allocs) = counted(|| {
        d.disarm();
        d.unbind();
    });
    assert_eq!(allocs, 0);
}

/// §36.40: a flat little-endian memory for the sleep paths (allocated once,
/// before counting; reads and writes never allocate).
struct SleepFlat {
    base: u32,
    b: std::cell::RefCell<Vec<u8>>,
}

impl SleepFlat {
    fn at(&self, a: u32) -> usize {
        (a - self.base) as usize
    }
    fn put(&self, a: u32, v: u32) {
        let i = self.at(a);
        self.b.borrow_mut()[i..i + 4].copy_from_slice(&v.to_le_bytes());
    }
    fn get(&self, a: u32) -> u32 {
        let i = self.at(a);
        let b = self.b.borrow();
        u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]])
    }
}

impl sim_runtime::car_sleep::SleepMem for SleepFlat {
    unsafe fn rd(&self, a: u32) -> u32 {
        self.get(a)
    }
    unsafe fn rd8(&self, a: u32) -> u8 {
        self.b.borrow()[self.at(a)]
    }
    unsafe fn wr(&self, a: u32, v: u32) {
        self.put(a, v);
    }
    unsafe fn wr8(&self, a: u32, v: u8) {
        let i = self.at(a);
        self.b.borrow_mut()[i] = v;
    }
}

struct SleepReplays;

impl sim_runtime::car_sleep::Replays for SleepReplays {
    unsafe fn signal(&self, _veh: u32, _a: u32) {}
    unsafe fn reserve(&self, _v: u32, _a: u32, _r: u32, _e: u32, _l: u32, _d: u32) -> bool {
        false
    }
}

/// §36.40: the sleep's Rust-side paths (H4 with the replays, H5 make-up,
/// marker and restore, the pre-pass grant, H3, the fold, the lines) over
/// three cars standing behind a waiting head car, 200 frames of 6 pieces.
#[test]
fn car_sleep_paths_are_allocation_free() {
    use core::fmt::Write as _;
    use sim_runtime::car_sleep::*;
    static RECS: Records = Records::new();
    const B: u32 = 0x0100_0000;
    const VEH: u32 = B;
    const RECS_AT: u32 = B + 0x1000;
    const BUCKETS: u32 = B + 0x2000;
    const NODES: u32 = B + 0x3000;
    const VEC: u32 = B + 0x5000;
    const ENTRIES: u32 = B + 0x5100;
    const S: u32 = B + 0x6000;
    const S3: u32 = B + 0x6200;
    let mem = SleepFlat {
        base: B,
        b: std::cell::RefCell::new(vec![0u8; 0x7000]),
    };
    let f = |x: f32| x.to_bits();
    mem.put(VEH + V_RECOBJ, VEH + 0x800);
    mem.put(VEH + 0x800 + RECOBJ_ARRAY, RECS_AT);
    mem.put(VEH + V_BUCKETS, BUCKETS);
    mem.put(VEH + V_COUNT, 4);
    mem.put(VEH + V_H, f(0.011));
    mem.put(VEC, ENTRIES);
    mem.put(VEC + 4, ENTRIES + 4 * ENTRY_BYTES);
    let agent = |i: u32| NODES + i * 0x400 + NODE_AGENT;
    for i in 0..4u32 {
        let t = i + 1;
        let e = ENTRIES + i * ENTRY_BYTES;
        mem.put(e + E_POS, f(100.0 - 6.0 * i as f32));
        mem.put(e + E_NEXT, f(100.0 - 6.0 * i as f32));
        mem.put(e + E_TIDX, t);
        let n = NODES + i * 0x400;
        mem.put(n, t);
        mem.put(BUCKETS + 4 * (t % 4), n);
        let a = agent(i);
        mem.put(
            a + A_FLAGS,
            if i == 0 { 1 | 1 << 7 } else { MUST_SET | BIT14 },
        );
        mem.put(a + A_PATH_BEGIN, 0x10);
        mem.put(a + A_PATH_END, 0x20);
        mem.put(a + A_T180, f(5.0));
        mem.put(a + A_LEADER, if i == 0 { u32::MAX } else { i });
        let r = RECS_AT + t * REC_STRIDE;
        mem.put(r + REC_LIMIT, f(1e9));
        mem.put(r + REC_STAMP, 0x77 + t);
    }
    let cells = Cells::new();
    let st = PieceState::new();
    st.mode.store(
        SLEEP_C | SLEEP_A | SLEEP_PRE,
        core::sync::atomic::Ordering::Relaxed,
    );
    let stats = Stats::new();
    let mut line = LineBuf { b: [0; 2048], n: 0 };
    let mut base_snap = stats.snapshot();
    let mode = SLEEP_C | SLEEP_A | SLEEP_PRE;
    for frame in 0..200u32 {
        let ((), allocs) = counted(|| {
            st.begin_frame(VEH, true);
            for _ in 0..6 {
                assert!(st.begin_piece(true));
                let now = st.now();
                // SAFETY: the flat world (every address mapped).
                unsafe {
                    for i in 0..4u32 {
                        let e = ENTRIES + i * ENTRY_BYTES;
                        let _ = horizon(&mem, &RECS, &cells, now, VEH, VEH, e);
                        let _ = granted(
                            &mem,
                            &RECS,
                            &cells,
                            now,
                            VEH,
                            VEH,
                            e,
                            Cell::H1bCalls,
                            Cell::H1bSkip,
                        );
                        let _ = granted(
                            &mem,
                            &RECS,
                            &cells,
                            now,
                            VEH,
                            VEH,
                            e,
                            Cell::H2Calls,
                            Cell::H2Skip,
                        );
                        mem.put(S3 + 4, e + E_TIDX);
                        mem.put(S3 + S3_ENTRY, e);
                        let _ = lane(&mem, &RECS, &cells, now, VEH, VEH + V_MAP, agent(i), S3);
                    }
                    for l in 0..SLOTS {
                        mem.put(S + S_SLOT + SLOT_BYTES * l, 0);
                        mem.put(S + S_SLOT + SLOT_BYTES * l + 4, u32::MAX);
                    }
                    for i in 0..4u32 {
                        let e = ENTRIES + i * ENTRY_BYTES;
                        mem.put(S + 4, e + E_TIDX);
                        mem.put(S + S_ENTRY, e);
                        mem.put(S + S_REC, RECS_AT + (i + 1) * REC_STRIDE);
                        mem.put(S + S_LANES, 1);
                        let _ = follow(
                            &mem,
                            &SleepReplays,
                            &RECS,
                            &cells,
                            now,
                            VEH,
                            VEH + V_MAP,
                            agent(i),
                            S,
                        );
                        mem.put(S + S_SLOT, agent(i));
                        mem.put(S + S_SLOT + 4, i + 1);
                        mem.put(S + S_SLOT + 8, mem.get(e + E_POS));
                    }
                    let pre = integrate_pre(&mem, &RECS, &cells, now, VEH, VEH, VEC);
                    if pre.word() != 0 {
                        integrate_post(&mem, &RECS, &cells, now, VEH, VEC, pre);
                    }
                }
            }
            let p = st.end_frame();
            stats.record_frame(p, &cells.take());
            let now = stats.snapshot();
            let d = now.since(&base_snap);
            base_snap = now;
            line.n = 0;
            assert!(
                write!(
                    line,
                    "car_step sleep hour (game min 1 -> 2): {}",
                    Line(&d, mode)
                )
                .is_ok()
            );
            line.n = 0;
            assert!(
                write!(
                    line,
                    "car_step sleep pre-pass hour: {}",
                    PrepassLine(&d, mode)
                )
                .is_ok()
            );
            line.n = 0;
            assert!(write!(line, "car_step sleep verify hour: {}", VerifyLine(&d)).is_ok());
        });
        assert_eq!(allocs, 0, "frame {frame}");
    }
    let s = stats.snapshot();
    assert!(s.get(Cell::H4Asleep) > 1000, "{}", s.get(Cell::H4Asleep));
    assert!(s.get(Cell::CSkip) > 1000 && s.get(Cell::H1aSkip) > 1000 && s.get(Cell::H3Skip) > 1000);
    assert_eq!(s.get(Cell::MarkerLost), 0);
}

/// §36.42: the micro step's bodies (R1 in count and on with every binding
/// and the leader lookup, R2, the horizon option), the fold, the delta and
/// every line never touch the heap.
#[test]
fn micro_step_paths_are_allocation_free() {
    use core::fmt::Write as _;
    use core::sync::atomic::{AtomicU32, Ordering};
    use sim_runtime::micro_step::{
        DiffLine, Holds, HorizonLine, MainLine, Mem, Micro, MicroCells, MicroConfig, MicroMode,
        MicroState, MicroStats, PredictLine, RULE_FREE, RULE_FREECOUNT, RULE_WHY, RULES_ALL,
        RulesLine, StartLine, StartMode, Track, f, predict::p as pp,
    };
    /// A word memory over a fixed window (no allocation).
    struct Win(&'static [AtomicU32]);
    const BASE: u32 = 0x0100_0000;
    impl Mem for Win {
        fn rd(&self, a: u32) -> u32 {
            let i = (a.wrapping_sub(BASE) / 4) as usize;
            self.0.get(i).map_or(0, |w| w.load(Ordering::Relaxed))
        }
        fn wr(&self, a: u32, v: u32) {
            let i = (a.wrapping_sub(BASE) / 4) as usize;
            if let Some(w) = self.0.get(i) {
                w.store(v, Ordering::Relaxed);
            }
        }
    }
    static WORDS: [AtomicU32; 0x10000] = [const { AtomicU32::new(0) }; 0x10000];
    static ST: MicroState = MicroState::new();
    static TR: Track = Track::new();
    static HO: Holds = Holds::new();
    static CL: MicroCells = MicroCells::new();
    static SS: MicroStats = MicroStats::new();
    static HI: sim_runtime::micro_step::history::History =
        sim_runtime::micro_step::history::History::new();
    static RD: sim_runtime::micro_step::redline::RedMarks =
        sim_runtime::micro_step::redline::RedMarks::new();
    static UBW: sim_runtime::micro_step::unblock::Walk =
        sim_runtime::micro_step::unblock::Walk::new();
    let x = Micro {
        state: &ST,
        track: &TR,
        holds: &HO,
        cells: &CL,
        stats: &SS,
        hist: &HI,
        red: &RD,
        ub: &UBW,
    };
    let m = Win(&WORDS);
    let fw = |a: u32, v: f32| m.wr(a, v.to_bits());
    // veh at BASE, 64 cars: agent BASE + 0x1000 + 0x200·i, record BASE +
    // 0x9000 + 0x60·i, entries BASE + 0xc000 + 20·i (one vector).
    let veh = BASE;
    fw(veh + f::VEH_H, 1.0 / 15.0);
    fw(veh + f::VEH_G, 3.0);
    let agent = |i: u32| BASE + 0x1000 + 0x200 * i;
    let rec = |i: u32| BASE + 0x9000 + 0x60 * i;
    let entry = |i: u32| BASE + 0xc000 + 20 * i;
    for i in 0..64u32 {
        let a = agent(i);
        m.wr(entry(i) + f::TI, 100 + i);
        m.wr(a + f::LEG, 0x42);
        fw(a + f::ACCEL, 1000.0);
        fw(a + f::DECEL, 1800.0);
        fw(a + f::INV_D, 1.0 / 1800.0);
        fw(a + f::LEN, 4.2);
        fw(a + f::WDIST, 80.0);
        // §36.49: half of the cars with no zone below vmax (free cars the
        // rule `free` can take).
        fw(a + f::WSPEED, if i % 2 == 1 { 200.0 } else { 1000.0 });
        // §36.49: a lane-change curve of Lc 80 m, 5 m along.
        fw(a + f::LC_S0, 5.0);
        for t in 0..10u32 {
            fw(a + f::LC_TAB + 4 * t, 8.1 * (t + 1) as f32);
        }
        for (t, xc) in [0.0f32, 16.0, 48.0, 80.0].iter().enumerate() {
            fw(a + f::LC_X + 4 * t as u32, *xc);
        }
        fw(rec(i) + f::REC_VMAX, 605.0);
        m.wr(a + f::LEADER, if i == 0 { u32::MAX } else { 100 + i - 1 });
        m.wr(a + f::LANES, 1 << 16);
        fw(a + f::STUCK, 5.0);
        // §36.46: the agent map (one node per bucket, node = agent - 4) and
        // the fields a prediction reads.
        m.wr(a - 4, 100 + i);
        m.wr(BASE + 0xe000 + 4 * ((100 + i) % 64), a - 4);
        fw(a + pp::TGT, 605.0);
        fw(a + pp::BRAKE, 120.0);
        m.wr(a + pp::NEXT_LEG, 0x44);
        for t in 0..10u32 {
            fw(a + pp::CURVE + 4 * t, 2.0 * (t + 1) as f32);
        }
        fw(a + pp::PARAM, 0.2);
    }
    m.wr(veh + 0x1d4, BASE + 0xe000);
    m.wr(veh + 0x1d8, 64);
    m.wr(BASE + 0xe000 + 4 * 64, u32::MAX);
    for frame in 0..400u32 {
        let mode = if frame % 2 == 0 {
            MicroMode::On
        } else {
            MicroMode::Count
        };
        if frame % 100 == 0 {
            x.arm(&MicroConfig {
                mode,
                target: 1.0 / 90.0,
                horizon: true,
                // §36.44: the standing start on with the helper on, count
                // with count.
                start: if mode == MicroMode::On {
                    StartMode::On
                } else {
                    StartMode::Count
                },
                // §36.50: the history on every frame.
                history: true,
                ..MicroConfig::OFF
            });
            // §36.56: the walk records on (the arm follows the rule).
            UBW.arm(true);
        }
        x.state
            .mode
            .store(if mode == MicroMode::On { 2 } else { 1 }, Ordering::Relaxed);
        // §36.46: every rule (predict too) on half of the frames; §36.49:
        // the count-only rules with them.
        if frame % 4 >= 2 {
            x.state.rules.store(
                RULES_ALL | RULE_WHY | RULE_FREECOUNT | RULE_FREE,
                Ordering::Relaxed,
            );
        }
        // §36.52: `redline` on a quarter of the frames.
        if frame % 4 == 1 {
            x.state.rules.store(
                RULES_ALL | sim_runtime::micro_step::RULE_REDLINE,
                Ordering::Relaxed,
            );
        }
        // §36.56: `unblock` on an eighth of the frames.
        if frame % 8 == 6 {
            x.state.rules.store(
                RULES_ALL | sim_runtime::micro_step::RULE_UNBLOCK,
                Ordering::Relaxed,
            );
        }
        // §36.57: `rollhold` on a quarter of the frames (with `redline`
        // and `unblock` on half of them).
        if frame % 8 == 4 {
            x.state.rules.store(
                RULES_ALL | sim_runtime::micro_step::RULE_ROLLHOLD,
                Ordering::Relaxed,
            );
        }
        if frame % 8 == 5 {
            x.state.rules.store(
                RULES_ALL
                    | sim_runtime::micro_step::RULE_ROLLHOLD
                    | sim_runtime::micro_step::RULE_REDLINE
                    | sim_runtime::micro_step::RULE_UNBLOCK,
                Ordering::Relaxed,
            );
        }
        // §36.60: `arrive` added on an eighth of the frames (the
        // arrival-stop cars of kind 2 below come on a quarter: left to the
        // game on the other half).
        if frame % 8 == 7 {
            x.state.rules.store(
                RULES_ALL
                    | RULE_WHY
                    | RULE_FREECOUNT
                    | RULE_FREE
                    | sim_runtime::micro_step::RULE_ARRIVE,
                Ordering::Relaxed,
            );
        }
        x.state
            .start
            .store(if mode == MicroMode::On { 2 } else { 1 }, Ordering::Relaxed);
        let ((), allocs) = counted(|| {
            for sub in 0..3 {
                x.state.stamp.store(frame * 3 + sub + 1, Ordering::Relaxed);
                for i in 0..64u32 {
                    let a = agent(i);
                    let kind = (frame + i) % 8;
                    let (flags, v, gap, line) = match kind {
                        0 => (0x5u32, 300.0f32, 29.0f32, f32::MAX),
                        // §36.57: near its line on some frames (rolled;
                        // inside the envelope horizon's "seen").
                        1 if frame % 3 == 1 => (0x11, 40.0, 0.95, 0.95),
                        1 => (0x11, 250.0, 20.0, 20.0),
                        // §36.60: arrival-stop cars (bits 0 and 18) on a
                        // quarter of the frames: at rest inside the step,
                        // moving, or held at the stop.
                        2 if frame % 4 == 3 && i % 3 == 0 => (0x4_0001, 3.0, 0.05, f32::MAX),
                        2 if frame % 4 == 3 && i % 3 == 1 => (0x4_0001, 96.0, 4.0, f32::MAX),
                        2 if frame % 4 == 3 => (0x4_0001, 300.0, 0.0, f32::MAX),
                        2 => (0x1, 40.0, 0.0, f32::MAX),
                        3 => (0x5, 120.0, 4.0, 15.0),
                        // §36.44 standing followers (a start, a tie, an
                        // exclusion).
                        // §36.49: on some frames a standing car in its own
                        // lane change.
                        5 if frame % 5 == 0 => (0x1005, 0.0, 0.05, f32::MAX),
                        5 => (0x5, 0.0, 0.05, f32::MAX),
                        6 => (0x5, 0.0, 1.0, f32::MAX),
                        7 => (0x25, 0.0, 0.05, f32::MAX),
                        // §36.49: a moving car in its own lane change on
                        // odd frames; a free car on even ones.
                        4 if frame % 2 == 1 => (0x2005, 300.0, 29.0, f32::MAX),
                        _ => (0x0, 300.0, 0.0, f32::MAX),
                    };
                    m.wr(a + f::FLAGS, flags);
                    fw(a + f::V, v);
                    fw(a + f::GAP, gap);
                    fw(a + f::RES, gap);
                    fw(a + f::LINE, line);
                    // A started car leaves +0x1c0 = -1 (free): A writes it
                    // again every step. §36.46: every third frame the
                    // leader is the car behind in the pass (stepped later:
                    // predicted), a box car on odd ones.
                    let lead = if frame % 3 == 0 {
                        100 + (i + 1) % 64
                    } else if i == 0 {
                        u32::MAX
                    } else {
                        100 + i - 1
                    };
                    m.wr(a + f::LEADER, lead);
                    if frame % 3 == 0 && kind == 0 {
                        let b = agent((i + 1) % 64);
                        m.wr(b + f::FLAGS, if i % 2 == 1 { 1 << 10 } else { 0 });
                    }
                    fw(a + f::H, if i % 4 == 0 { 200.0 } else { 40.0 });
                    // §36.49: the envelope horizon would raise +0x164 to the
                    // envelope; a quarter of the cars keep the game's H (a
                    // free car the fine step may bind).
                    if i % 4 != 2 {
                        x.horizon_after(&m, veh, a, rec(i));
                    }
                    // §36.52: the stop query's red answers (leg 0 on most,
                    // leg 2 on some), marked before pass C.
                    if i % 2 == 0 {
                        sim_runtime::micro_step::redline::on_stop(
                            &RD,
                            &CL,
                            a,
                            if i % 6 == 0 { 3 } else { 1 },
                            frame * 3 + sub + 1,
                        );
                    }
                    // §36.56: the walk's exitClear call: a refusal behind
                    // the car ahead as B* (its slot written as the arc
                    // stub writes it), stored for R1.
                    if kind == 1 {
                        // Far from the line on some (the rule may release).
                        if (i / 8) % 2 == 0 {
                            fw(a + f::GAP, 150.0);
                        }
                        let c = &UBW.call;
                        UBW.walk_pre();
                        if c.in_walk.load(Ordering::Relaxed) != 0 {
                            // B*: the car three ahead in the pass (free
                            // on these frames: it flips at A).
                            let b = agent((i + 3) % 64);
                            c.set.store(1, Ordering::Relaxed);
                            c.agent.store(a, Ordering::Relaxed);
                            c.bstar.store(b, Ordering::Relaxed);
                            c.cursor
                                .store(entry((i + 3) % 64) + 0x14, Ordering::Relaxed);
                            c.bid.store(100 + (i + 3) % 64, Ordering::Relaxed);
                            for (w, v) in [
                                (&c.occ, 0.0f32),
                                (&c.room, 25.0),
                                (&c.needed, 9.0),
                                (&c.arc_end, 50.0),
                                (&c.rear, 2.0),
                            ] {
                                w.store(v.to_bits(), Ordering::Relaxed);
                            }
                            // 30.0 as an x87 80-bit value.
                            c.arc[0].store(0, Ordering::Relaxed);
                            c.arc[1].store(0xF000_0000, Ordering::Relaxed);
                            c.arc[2].store(0x4003, Ordering::Relaxed);
                            // The exit lane's vector M (leg 0x42: link
                            // 0x21, dir 0) holding B* alone.
                            let lt = BASE + 0x2_0000;
                            m.wr(veh + 0x110, lt);
                            m.wr(veh + 0x114, lt + 0x22 * 0x38);
                            m.wr(lt + 0x21 * 0x38 + 0x18, entry((i + 3) % 64));
                            m.wr(lt + 0x21 * 0x38 + 0x1c, entry((i + 3) % 64) + 20);
                        }
                        UBW.walk_post(a, 0, frame * 3 + sub + 1);
                    }
                    let orig = || fw(a + f::V, v * 0.5);
                    let _ = x.r1(&m, &orig, veh, a, rec(i), entry(i));
                    // §36.49: R2 with the frame's ds.
                    let ds = f32::from_bits(m.rd(a + f::V)) * (0.95 / 15.0);
                    x.r2_ds(&m, a, ds.to_bits());
                    // §36.50: a crossing of every fifth car, with a
                    // headway of 1 to 16 frames (or above 120 s), in a box
                    // on some.
                    if (frame + i + sub) % 5 == 0 {
                        let fw = (i % 3 != 0).then_some(sim_runtime::crossing::headway::Follow {
                            agent: a,
                            d: 1000 * i,
                            df: if i % 7 == 0 { 70_000 } else { 1000 * i },
                            nf: i % 17,
                            prev_s: 1,
                            now_s: 9,
                        });
                        let cf = if i % 11 == 0 { 1 << 10 } else { flags };
                        x.hist_crossing(a, cf, fw, &|_, _| (i % 4 != 0).then_some(i % 2 == 0));
                    }
                }
            }
            x.fold();
            let now = SS.snapshot();
            let dd = now.delta(&sim_runtime::micro_step::MicroSnapshot::default());
            let mut line = LineBuf { b: [0; 2048], n: 0 };
            assert!(write!(line, "micro_step hour (game min 1 -> 2): {}", MainLine(&dd)).is_ok());
            let mut line = LineBuf { b: [0; 2048], n: 0 };
            assert!(write!(line, "{}", DiffLine(&dd)).is_ok());
            let mut line = LineBuf { b: [0; 2048], n: 0 };
            assert!(write!(line, "{}", HorizonLine(&dd)).is_ok());
            let mut line = LineBuf { b: [0; 2048], n: 0 };
            assert!(write!(line, "{}", StartLine(&dd)).is_ok());
            let mut line = LineBuf { b: [0; 2048], n: 0 };
            assert!(write!(line, "{}", PredictLine(&dd)).is_ok());
            let mut line = LineBuf { b: [0; 2048], n: 0 };
            assert!(write!(line, "{}", RulesLine(&dd)).is_ok());
            // §36.52: the redline line.
            let mut line = LineBuf { b: [0; 2048], n: 0 };
            let red = sim_runtime::micro_step::redline::RedlineLine {
                s: &dd,
                q: 100,
                go: 50,
            };
            assert!(write!(line, "{red}").is_ok());
            // §36.56: the unblock line.
            let mut line = LineBuf { b: [0; 2048], n: 0 };
            assert!(
                write!(
                    line,
                    "{}",
                    sim_runtime::micro_step::unblock::UnblockLine(&dd)
                )
                .is_ok()
            );
            // §36.57: the rollhold line.
            let mut line = LineBuf { b: [0; 2048], n: 0 };
            assert!(
                write!(
                    line,
                    "{}",
                    sim_runtime::micro_step::rollhold::RollholdLine(&dd)
                )
                .is_ok()
            );
            // §36.60: the arrive line.
            let mut line = LineBuf { b: [0; 2048], n: 0 };
            assert!(write!(line, "{}", sim_runtime::micro_step::arrive::ArriveLine(&dd)).is_ok());
            // §36.50: the history lines.
            {
                use sim_runtime::micro_step::history::{
                    BIT_LINES, BitsLine, HistLine, HistSnapshot, Split, SplitLine,
                };
                let hs = HI.snapshot().delta(&HistSnapshot::default());
                let mut line = LineBuf { b: [0; 2048], n: 0 };
                assert!(write!(line, "{}", HistLine(&hs)).is_ok());
                for sp in [Split::Start, Split::Stood, Split::Length] {
                    let mut line = LineBuf { b: [0; 2048], n: 0 };
                    assert!(write!(line, "{}", SplitLine(&hs, sp)).is_ok());
                }
                for b in 0..BIT_LINES {
                    let mut line = LineBuf { b: [0; 2048], n: 0 };
                    assert!(write!(line, "{}", BitsLine(&hs, b)).is_ok());
                }
            }
        });
        assert_eq!(allocs, 0, "frame {frame} allocated {allocs} times");
    }
    let s = SS.snapshot();
    assert!(s.get(sim_runtime::micro_step::C_SEEN) > 0);
    assert!(
        s.get(sim_runtime::micro_step::C_LEAD_KNOWN) > 0,
        "leader known"
    );
    assert!(s.get(sim_runtime::micro_step::C_R2_WRITTEN) > 0);
    assert!(s.get(sim_runtime::micro_step::C_DIFF_N) > 0);
    assert!(s.get(sim_runtime::micro_step::C_HZ_EVAL) > 0);
    assert!(s.get(sim_runtime::micro_step::C_ST_SEEN) > 0);
    // §36.57: the rule ran and rolled.
    assert!(s.get(sim_runtime::micro_step::C_RH_SEEN) > 0);
    assert!(s.get(sim_runtime::micro_step::C_RH_ROLLED) > 0, "rolled");
    // §36.60: the rule ran: helped at rest, moving and held.
    {
        use sim_runtime::micro_step::arrive::End;
        use sim_runtime::micro_step::{C_AR_END, C_AR_HELPED};
        assert!(s.get(C_AR_HELPED) > 0, "arrive helped");
        for e in [End::Rest, End::Moving, End::Held] {
            assert!(s.get(C_AR_END + e as usize) > 0, "arrive {e:?}");
        }
    }
    // §36.49: the new paths ran.
    for (c, what) in [
        (sim_runtime::micro_step::C_LN_OWN, "own lane change helped"),
        (sim_runtime::micro_step::C_LN_LEAD_START, "lanelead"),
        (sim_runtime::micro_step::C_FR_FREE, "free"),
        (sim_runtime::micro_step::C_FR_MAYBIND, "free, may bind"),
        // §36.52: the red marks and R1's cases.
        (sim_runtime::micro_step::C_RL_MARKED, "red marked"),
        // §36.56: the walk's records and R1's probe.
        (
            sim_runtime::micro_step::C_UB_W + sim_runtime::micro_step::unblock::W_STORED,
            "unblock stored",
        ),
        (sim_runtime::micro_step::C_UB_REC, "unblock record at R1"),
        (sim_runtime::micro_step::C_UB_RELEASED, "unblock released"),
        (
            sim_runtime::micro_step::C_RL_OTHER_LEG,
            "red at another leg",
        ),
        (
            sim_runtime::micro_step::C_RL_HELPED,
            "line-bound red helped",
        ),
        (sim_runtime::micro_step::C_RL_LEFT, "line-bound left"),
        (sim_runtime::micro_step::C_RL_LEAD_RED, "leader-bound, red"),
        (
            sim_runtime::micro_step::C_RL_LEAD_NOT,
            "leader-bound, not red",
        ),
    ] {
        assert!(s.get(c) > 0, "{what}");
    }
    let started: u64 = (0..12)
        .map(|j| s.get(sim_runtime::micro_step::C_ST_PIECE + j))
        .sum();
    assert!(started > 0, "standing followers started");
    // §36.50: the history recorded, read and cleared.
    {
        use sim_runtime::micro_step::history as hy;
        let h = HI.snapshot();
        assert!(h.get(hy::X_STEPS) > 0 && h.get(hy::X_READ) > 0 && h.get(hy::X_NOHW) > 0);
        let read: u64 = (0..hy::CLASSES)
            .flat_map(|c| (0..hy::GROUPS).map(move |g| (c, g)))
            .map(|(c, g)| h.at(c, hy::K_N + g))
            .sum();
        assert_eq!(read, h.get(hy::X_READ));
    }
    let predicted: u64 = (0..sim_runtime::micro_step::PREDS)
        .map(|k| s.get(sim_runtime::micro_step::C_PR_KIND + k))
        .sum();
    assert!(predicted > 0, "leaders predicted");
}

/// §36.46 C: the look-ahead probe's body (the pure find, the classes, the
/// record), the fold and its three lines never touch the heap.
#[test]
fn lookahead_probe_paths_are_allocation_free() {
    use core::fmt::Write as _;
    use core::sync::atomic::{AtomicU32, Ordering};
    use sim_runtime::fast_step::FastIdent;
    use sim_runtime::lookahead::{
        B_CALLS, B_FOUND, InstallLine, KIND_BOX, KIND_LINK, KindLine, LookCells, LookScope,
        LookSnapshot, LookState, LookStats, MainLine, cell, classify, f, find_agent, record,
    };
    static WORDS: [AtomicU32; 0x4000] = [const { AtomicU32::new(0) }; 0x4000];
    const BASE: u32 = 0x0100_0000;
    let rd = |a: u32| {
        WORDS
            .get((a.wrapping_sub(BASE) / 4) as usize)
            .map_or(0, |w| w.load(Ordering::Relaxed))
    };
    let set = |a: u32, v: u32| {
        if let Some(w) = WORDS.get((a.wrapping_sub(BASE) / 4) as usize) {
            w.store(v, Ordering::Relaxed);
        }
    };
    // veh, a map of 8 buckets holding keys 0..16 (box cars for odd keys),
    // 16 followers with entries.
    let veh = BASE;
    let buckets = BASE + 0x1000;
    set(veh + f::VEH_G, 3.0f32.to_bits());
    set(veh + f::VEH_MAP + f::MAP_BUCKETS, buckets);
    set(veh + f::VEH_MAP + f::MAP_COUNT, 8);
    set(buckets + 32, u32::MAX);
    for k in 0..16u32 {
        let node = BASE + 0x2000 + 0x200 * k;
        let slot = buckets + 4 * (k % 8);
        set(node, k);
        set(node + f::NODE_NEXT, rd(slot));
        set(slot, node);
        set(node + f::NODE_AGENT + f::FLAGS, (k & 1) << 10);
    }
    let follower = |i: u32| BASE + 0x6000 + 0x200 * i;
    let entry = |i: u32| BASE + 0x8000 + 20 * i;
    static ST: LookState = LookState::new();
    static ID: FastIdent = FastIdent::new();
    static CL: LookCells = LookCells::new();
    static SS: LookStats = LookStats::new();
    let sc = LookScope {
        state: &ST,
        ident: &ID,
        cells: &CL,
        stats: &SS,
    };
    sc.arm();
    for frame in 0..200u32 {
        let ((), allocs) = counted(|| {
            for i in 0..16u32 {
                let a = follower(i);
                set(a + f::FLAGS, (i & 2) << 9);
                set(a + f::LEADER, (i + frame) % 18);
                set(entry(i) + f::ENTRY_TI, i);
                let args = [entry(i), a, 0, 3, 1, a + f::LEADER];
                let g = [f32::MAX, 12.0, -0.1, -4.5, f32::NAN][((i + frame) % 5) as usize];
                let o = classify(&rd, veh, &args, g.to_bits(), &|t| t % 3 == 0);
                record(&CL, &o);
                let _ = find_agent(&rd, veh, i);
            }
            sc.end(true);
            let s = SS.snapshot();
            let d = s.delta(&LookSnapshot::default());
            let mut line = LineBuf { b: [0; 2048], n: 0 };
            assert!(write!(line, "lookahead hour (game min 1 -> 2): {}", MainLine(&d)).is_ok());
            for k in [KIND_LINK, KIND_BOX] {
                let mut line = LineBuf { b: [0; 2048], n: 0 };
                assert!(write!(line, "{}", KindLine(&d, k)).is_ok());
            }
            let mut line = LineBuf { b: [0; 2048], n: 0 };
            assert!(write!(line, "{InstallLine}").is_ok());
        });
        assert_eq!(allocs, 0, "frame {frame} allocated {allocs} times");
    }
    let s = SS.snapshot();
    assert_eq!(s.frames, 200);
    assert!(s.get(cell(KIND_LINK, B_FOUND)) > 0 && s.get(cell(KIND_BOX, B_CALLS)) > 0);
}

/// §36.43: the late admission's paths in the shared exitClear bodies (the
/// box loop in `box` and in `count` with its dry call), the fold and the
/// line never touch the heap.
#[test]
fn late_admission_paths_are_allocation_free() {
    use core::fmt::Write as _;
    use core::sync::atomic::{AtomicU32, Ordering};
    use sim_runtime::crossing::headway::HeadwayClock;
    use sim_runtime::delay_count::{
        Current, Delay, DelayCells, DelayState, DelayStats, ExitCall, FACTS, Game, Hint, Recs,
        Regs, Site, leave,
    };
    use sim_runtime::fast_step::FastIdent;
    use sim_runtime::late_admission::{Late, LateLine, LateStats, MODE_BOX, MODE_COUNT};
    static ST: DelayState = DelayState::new();
    static ID: FastIdent = FastIdent::new();
    static CK: HeadwayClock = HeadwayClock::new();
    static HS: AtomicU32 = AtomicU32::new(0);
    static RC: Recs = Recs::new();
    static HN: Hint = Hint::new();
    static CU: Current = Current::new();
    static EX: ExitCall = ExitCall::new();
    static CL: DelayCells = DelayCells::new();
    static SS: DelayStats = DelayStats::new();
    static LA: Late = Late::new();
    static LS: LateStats = LateStats::new();
    static WORDS: [AtomicU32; 0x4000] = [const { AtomicU32::new(0) }; 0x4000];
    const BASE: u32 = 0x0100_0000;
    static FL: sim_runtime::delay_count::flow::Flow = sim_runtime::delay_count::flow::Flow::new();
    static UBW: sim_runtime::micro_step::unblock::Walk =
        sim_runtime::micro_step::unblock::Walk::new();
    let d = Delay {
        state: &ST,
        ident: &ID,
        clock: &CK,
        h_stamp: &HS,
        recs: &RC,
        hint: &HN,
        cur: &CU,
        ec: &EX,
        cells: &CL,
        stats: &SS,
        la: &LA,
        flow: &FL,
        ub: &UBW,
    };
    let rd = |a: u32| {
        WORDS
            .get((a.wrapping_sub(BASE) / 4) as usize)
            .map_or(0, |w| w.load(Ordering::Relaxed))
    };
    let set = |a: u32, v: u32| {
        if let Some(w) = WORDS.get((a.wrapping_sub(BASE) / 4) as usize) {
            w.store(v, Ordering::Relaxed);
        }
    };
    // veh, a box car leaving (another approach), its entry.
    let (veh, b, e) = (BASE, BASE + 0x1000, BASE + 0x2000);
    set(veh + FACTS.veh_h, 0.0125f32.to_bits());
    set(b + FACTS.flags, 1 << 10);
    set(b + FACTS.speed, 100.0f32.to_bits());
    set(b + leave::TARGET, 100.0f32.to_bits());
    set(b + leave::PARAM, 0.95f32.to_bits());
    for i in 0..10u32 {
        set(b + leave::CURVE + 4 * i, (i as f32 + 1.0).to_bits());
    }
    set(b + leave::LEG, 5 << 1);
    set(b + leave::NEXT_LEG, 7 << 1);
    set(e, 0.25f32.to_bits());
    set(e + 4, 0.25f32.to_bits());
    set(e + FACTS.trans_idx, 40);
    /// A model exitClear: the box loop's body on the one car, block unless
    /// it gets a fake lane.
    struct G<'d, 'a, R: Fn(u32) -> u32> {
        d: &'d Delay<'a>,
        rd: R,
        b: u32,
        e: u32,
        veh: u32,
    }
    impl<R: Fn(u32) -> u32> Game for G<'_, '_, R> {
        fn rd(&self, a: u32) -> u32 {
            (self.rd)(a)
        }
        fn exit_clear(&self, _: u32, _: &[u32; 4]) -> u32 {
            self.body()
        }
    }
    impl<R: Fn(u32) -> u32> G<'_, '_, R> {
        fn body(&self) -> u32 {
            let r = Regs {
                ebp: self.b,
                ebx: self.e + 0x10,
                edi: 7,
                esi: self.veh,
                eax: 2,
                caller: [2, 4],
                ..Regs::default()
            };
            u32::from(self.d.post(self, Site::ExitLane, &r, 0) != 2)
        }
    }
    let g = G {
        d: &d,
        rd,
        b,
        e,
        veh,
    };
    d.arm_with(false);
    for frame in 0..200u32 {
        LA.mode.store(
            if frame % 2 == 0 { MODE_BOX } else { MODE_COUNT },
            Ordering::Relaxed,
        );
        let ((), allocs) = counted(|| {
            for site in [
                Site::ExitPre,
                Site::ExitTurn,
                Site::ExitAllway,
                Site::ExitStop,
            ] {
                let r = Regs {
                    ecx: veh,
                    args: [e, b, 3, 1, 0, 0, 0, 0],
                    ..Regs::default()
                };
                let c = d.pre(&g, site, &r);
                let eax = g.body();
                let _ = d.post(&g, site, &Regs { eax, ..r }, c);
            }
            LS.fold(&LA.take());
            let s = LS.snapshot();
            let mut line = LineBuf { b: [0; 2048], n: 0 };
            assert!(
                write!(
                    line,
                    "late_admission hour (game min 1 -> 2): {}",
                    LateLine(&s)
                )
                .is_ok()
            );
        });
        assert_eq!(allocs, 0, "frame {frame} allocated {allocs} times");
    }
    let s = LS.snapshot();
    assert_eq!(s.frames, 200);
    assert!(s.get(sim_runtime::late_admission::R_ADMIT) > 0);
    assert!(s.get(sim_runtime::late_admission::C_DRY) > 0);
}

/// §36.58: the decision census (the frame clock, the C tests, the walk,
/// the states and events at the speed update, the finalize at the frame's
/// end, the fold, the snapshot delta and every line) never touches the
/// heap.
#[test]
fn decision_census_paths_are_allocation_free() {
    use core::fmt::Write as _;
    use core::sync::atomic::AtomicU32;
    use sim_runtime::decision_census::{
        Census, CensusCells, CensusState, CensusStats, Cursor, EVENT_LINES, EventLine, FrameClock,
        K_ALLWAY_ORDER, K_GREEN, KINDS, KindLine, MainLine, Recs, Touched,
    };
    use sim_runtime::delay_count::{FACTS, Regs, Site};
    static ST: CensusState = CensusState::new();
    static FC: FrameClock = FrameClock::new();
    static RC: Recs = Recs::new();
    static TO: Touched = Touched::new();
    static CU: Cursor = Cursor::new();
    static CK: AtomicU32 = AtomicU32::new(0);
    static CL: CensusCells = CensusCells::new();
    static SS: CensusStats = CensusStats::new();
    let c = Census {
        state: &ST,
        fc: &FC,
        recs: &RC,
        touched: &TO,
        cursor: &CU,
        clock: &CK,
        cells: &CL,
        stats: &SS,
    };
    // §36.58.11: with the freeze on (both parts), so its paths run too.
    c.arm_with(sim_runtime::decision_census::FREEZE_ALL);
    // 64 cars: agent i at 0x0100_0000 + 0x200 i, entry at 0x0200_0000 +
    // 0x20 i with transIdx 3 i; words in one flat vector (allocated here).
    const N: u32 = 64;
    let mem = std::cell::RefCell::new(vec![0u32; (N as usize) * 0x80 + (N as usize) * 8]);
    let idx = |a: u32| -> Option<usize> {
        if (0x0100_0000..0x0100_0000 + N * 0x200).contains(&a) {
            Some(((a - 0x0100_0000) / 4) as usize)
        } else if (0x0200_0000..0x0200_0000 + N * 0x20).contains(&a) {
            Some((N as usize) * 0x80 + ((a - 0x0200_0000) / 4) as usize)
        } else {
            None
        }
    };
    let rd = |a: u32| idx(a).map_or(0, |i| mem.borrow()[i]);
    let wr = |a: u32, v: u32| {
        if let Some(i) = idx(a) {
            mem.borrow_mut()[i] = v;
        }
    };
    for i in 0..N {
        wr(0x0200_0000 + 0x20 * i + FACTS.trans_idx, 3 * i);
    }
    let mut base = SS.snapshot();
    for frame in 0..200u32 {
        let ((), allocs) = counted(|| {
            c.frame_begin(true, 6, 6 * 0x1_0000);
            for piece in 0..6u32 {
                c.piece_begin(0x1_0000);
                for i in 0..N {
                    let (a, e) = (0x0100_0000 + 0x200 * i, 0x0200_0000 + 0x20 * i);
                    let flip = (frame + piece + i) % 3 == 0;
                    wr(a + 0x40, if flip { 0x81 } else { 0x200 });
                    wr(a + 0x15c, if flip { 0 } else { 3.0f32.to_bits() });
                    let r = Regs {
                        eax: u32::from(flip),
                        args: [e, a, 40 + i, 1, 0, 0, 0, 0],
                        ..Regs::default()
                    };
                    let _ = c.on_delay_post(&rd, Site::ExitPre, &r);
                    let _ = c.walk_stop(a, 0x77, 40 + i, u32::from(!flip));
                    let _ = c.walk_gate(&rd, e, a, (40 + i, 1), 0);
                    let _ = c.on_delay_post(&rd, Site::Allway, &r);
                    c.test(&rd, K_GREEN, e, a, u32::from(flip));
                    c.test(&rd, K_ALLWAY_ORDER, e, a, 1);
                    c.on_move(&rd, a, 3 * i, 0.5f32.to_bits(), 0);
                    c.release(&rd, e, a, 0, 1);
                    c.box_entry(&rd, e, a, 2);
                    c.box_exit(&rd, e, a, i % 2 == 0);
                }
            }
            c.frame_end();
            let now = SS.snapshot();
            let d = now.delta(&base);
            base = now;
            let mut line = LineBuf { b: [0; 2048], n: 0 };
            assert!(
                write!(
                    line,
                    "decision census hour (game min 1 -> 2): {}",
                    MainLine(&d)
                )
                .is_ok()
            );
            for (_, rows) in EVENT_LINES {
                let mut line = LineBuf { b: [0; 2048], n: 0 };
                assert!(write!(line, "{}", EventLine(&d, rows)).is_ok());
            }
            for k in 0..KINDS {
                let mut line = LineBuf { b: [0; 2048], n: 0 };
                assert!(write!(line, "{}", KindLine(&d, k)).is_ok());
            }
            for walk in [false, true] {
                let mut line = LineBuf { b: [0; 2048], n: 0 };
                let fl = sim_runtime::decision_census::FreezeLine(&d, walk, 3);
                assert!(write!(line, "{fl}").is_ok());
            }
        });
        assert_eq!(allocs, 0, "frame {frame} allocated {allocs} times");
    }
    let x = SS.snapshot();
    assert_eq!(x.frames, 200);
    assert_eq!(x.get(sim_runtime::decision_census::C_PIECES), 1200);
    assert_eq!(x.get(sim_runtime::decision_census::C_CAR_FRAMES), 200 * 64);
    let forced: u64 = (sim_runtime::decision_census::C_FZ..sim_runtime::decision_census::CELLS)
        .map(|i| x.get(i))
        .sum();
    assert!(forced > 0, "the freeze ran");
}

/// §36.59: the class time (the speed-update bodies with and without the
/// helper's outcome, the binding body and its marks, the fold, the
/// snapshot delta and every line) never touches the heap.
#[test]
fn class_time_paths_are_allocation_free() {
    use core::fmt::Write as _;
    use sim_runtime::class_time::{
        ClassCells, ClassConfig, ClassLine, ClassState, ClassStats, Classes, Focus, ForcedLine,
        HELPS, HelpLine, Marks, ROWS, TotalLine, f, row_used,
    };
    static ST: ClassState = ClassState::new();
    static FO: Focus = Focus::new();
    static MA: Marks = Marks::new();
    static CE: ClassCells = ClassCells::new();
    static SS: ClassStats = ClassStats::new();
    let c = Classes {
        state: &ST,
        focus: &FO,
        marks: &MA,
        cells: &CE,
        stats: &SS,
    };
    let mut cfg = ClassConfig {
        requested: true,
        ..ClassConfig::OFF
    };
    cfg.focus[0] = 35;
    cfg.n_focus = 1;
    c.arm(&cfg, true, true);
    // 64 cars: agent i at 0x0100_0000 + 0x200 i, entry at 0x0200_0000 +
    // 0x20 i with transIdx 3 i, veh at 0x0300_0000; one flat vector.
    const N: u32 = 64;
    let words = (N as usize) * 0x80 + (N as usize) * 8 + 0x100;
    let mem = std::cell::RefCell::new(vec![0u32; words]);
    let idx = |a: u32| -> Option<usize> {
        if (0x0100_0000..0x0100_0000 + N * 0x200).contains(&a) {
            Some(((a - 0x0100_0000) / 4) as usize)
        } else if (0x0200_0000..0x0200_0000 + N * 0x20).contains(&a) {
            Some((N as usize) * 0x80 + ((a - 0x0200_0000) / 4) as usize)
        } else if (0x0300_0000..0x0300_0400).contains(&a) {
            Some((N as usize) * 0x88 + ((a - 0x0300_0000) / 4) as usize)
        } else {
            None
        }
    };
    let rd = |a: u32| idx(a).map_or(0, |i| mem.borrow()[i]);
    let wr = |a: u32, v: u32| {
        if let Some(i) = idx(a) {
            mem.borrow_mut()[i] = v;
        }
    };
    const VEH: u32 = 0x0300_0000;
    wr(VEH + f::VEH_H, 0.0125f32.to_bits());
    for i in 0..N {
        wr(0x0200_0000 + 0x20 * i + f::TI, 3 * i);
    }
    let mut base = SS.snapshot();
    let mut serial = 1u32;
    for frame in 0..200u32 {
        let ((), allocs) = counted(|| {
            for _piece in 0..6u32 {
                serial += 1;
                for i in 0..N {
                    let (a, e) = (0x0100_0000 + 0x200 * i, 0x0200_0000 + 0x20 * i);
                    let k = frame + i;
                    let flags = [0x15, 0x11, 0x1, 0x0, 1 << 10, 1 << 5, 0x3000][(k % 7) as usize]
                        | if k % 5 == 0 { 1 << 15 } else { 0 };
                    wr(a + f::FLAGS, flags);
                    wr(a + f::V, ((k % 300) as f32).to_bits());
                    wr(a + f::LEG, 34 + i % 3);
                    c.binding(&rd, e, a, serial);
                    let x = c.before(&rd, VEH, a, e);
                    wr(a + f::V, (((k + 7) % 300) as f32).to_bits());
                    c.after(&rd, &x, a, serial, Some((k as usize) % HELPS));
                }
            }
            c.fold();
            let now = SS.snapshot();
            let d = now.delta(&base);
            base = now;
            let mut line = LineBuf { b: [0; 2048], n: 0 };
            assert!(write!(line, "class time hour (game min 1 -> 2): {}", TotalLine(&d)).is_ok());
            for r in (0..ROWS).filter(|r| row_used(&d, *r)) {
                let mut line = LineBuf { b: [0; 2048], n: 0 };
                assert!(write!(line, "{}", ClassLine(&d, r)).is_ok());
                let mut line = LineBuf { b: [0; 2048], n: 0 };
                assert!(write!(line, "{}", HelpLine(&d, r)).is_ok());
            }
            let mut line = LineBuf { b: [0; 2048], n: 0 };
            assert!(write!(line, "{}", ForcedLine(&d)).is_ok());
        });
        assert_eq!(allocs, 0, "frame {frame} allocated {allocs} times");
    }
    let x = SS.snapshot();
    assert_eq!(x.frames, 200);
    assert_eq!(x.get(sim_runtime::class_time::C_SUBSTEPS), 1200);
    assert_eq!(x.get(sim_runtime::class_time::C_BIND), 1200 * u64::from(N));
    assert!(x.get(sim_runtime::class_time::C_FB_MARKED) > 0);
}
