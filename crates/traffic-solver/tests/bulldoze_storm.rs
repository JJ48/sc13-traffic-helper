//! Bulldoze-storm fuzz: random edge deletion, slot reuse (ABA), in-place
//! upgrades, lazy-sync dirty windows with batched edits, turn bans, building
//! and residence churn, re-plans and city reloads must never let a stale
//! handle through and must never panic. The full tick pipeline (EMA,
//! hysteresis, priced sinks, async bridge) runs under the churn.

use traffic_solver::stress::{StormConfig, bulldoze_storm};
use traffic_solver::synth::{SynthCity, SynthConfig};

fn assert_clean(km: u32, seed: u64, ops: u32) {
    let city = SynthCity::generate(SynthConfig::km(km, seed)).expect("city");
    let cfg = StormConfig {
        ops,
        refreeze_every: 20,
        probes: 192,
        walks: 24,
        reload_permille: 3,
        seed,
    };
    let r = bulldoze_storm(&city, &cfg);
    assert!(r.is_clean(), "storm not clean: {r:#?}");
    assert_eq!(r.ops, ops);
    assert!(r.removals > ops / 5 && r.additions > ops / 5, "{r:#?}");
    assert!(r.slot_reuses > 0, "ABA path exercised: {r:#?}");
    assert!(r.turn_bans > 0, "{r:#?}");
    assert!(r.building_demolitions > 0 && r.dispatches > 0, "{r:#?}");
    assert!(r.stale_rejected > 0, "stale probes were made: {r:#?}");
    assert!(r.live_accepted > 0, "live probes still work: {r:#?}");
    assert!(r.old_field_probes > 0, "{r:#?}");
    assert!(r.walks > 0, "{r:#?}");
    // Lazy-sync windows and batched edits.
    assert!(r.dirty_windows > 0 && r.batches > 0, "{r:#?}");
    assert!(r.dirty_reads_blocked >= 2 * r.dirty_windows, "{r:#?}");
    assert!(r.in_place_updates > 0, "{r:#?}");
    // Degraded lookups of the previous field serve unaffected edges only.
    assert!(r.degraded_served > 0, "{r:#?}");
    assert!(r.degraded_served < r.degraded_probes, "{r:#?}");
    // Hysteresis, priced sinks and the async bridge ran under churn.
    assert!(r.hysteresis_kept > 0, "{r:#?}");
    assert!(r.priced_runs == r.refreezes, "{r:#?}");
    assert!(r.async_served > 0, "{r:#?}");
    // Residence churn, wealth isolation, plan epochs and ABA clears.
    assert!(r.residence_churn > 0 && r.origin_refused > 0, "{r:#?}");
    assert!(r.replans > 0 && r.stale_plan_refused > 0, "{r:#?}");
    assert!(r.aba_clear_probes > 0, "{r:#?}");
}

#[test]
fn storm_1km_seed_1() {
    assert_clean(1, 1, 3000);
}

#[test]
fn storm_1km_seed_2() {
    assert_clean(1, 2, 3000);
}

#[test]
fn storm_2km_with_reloads() {
    let city = SynthCity::generate(SynthConfig::km(2, 9)).expect("city");
    let cfg = StormConfig {
        ops: 1500,
        refreeze_every: 50,
        probes: 256,
        walks: 32,
        reload_permille: 6,
        seed: 9,
    };
    let r = bulldoze_storm(&city, &cfg);
    assert!(r.is_clean(), "storm not clean: {r:#?}");
    assert!(r.reloads > 0, "city_gen path exercised: {r:#?}");
    // Sinks are re-captured through the external key map after a reload,
    // and live routes arrive again.
    assert!(r.post_reload_checks > 0, "{r:#?}");
    assert!(r.sinks_recaptured > 0, "{r:#?}");
    assert!(r.post_reload_arrivals > 0, "{r:#?}");
}
