//! Vanilla vs. continuous BPR car congestion penalties on real Riverbend
//! loads (Phase 1 §12 capture: three samples 5 s apart, 429 links × 2
//! directions, vanilla `cTransportVehicle +0x84/+0x94` values next to live
//! per-link vehicle counts).
//!
//! The capture lives in the git-ignored `tools/windows-phase0/out/`; the test
//! is skipped (with a note) when the file is absent, e.g. on CI or a fresh
//! clone.
//!
//! Link lengths were not captured with the loads, so every link uses a
//! nominal 300 m, one lane per direction (critical capacity 13 vehicles).

use std::path::PathBuf;
use std::time::Instant;

use sim_runtime::bpr_writer::BprConfig;
use sim_runtime::mirror::GraphNode;
use sim_runtime::profiles::EA_APP_10_3_6_0;
use sim_runtime::session::{EngineSession, SessionConfig, TickOutcome};
use sim_runtime::testkit::FakeCity;

const NOMINAL_LEN: f32 = 300.0;

struct Sample {
    /// `[dir][link]` vanilla extra cost.
    vanilla: [Vec<f32>; 2],
    /// `[dir][link]` vehicle count.
    load: [Vec<u16>; 2],
}

fn fixture() -> Option<Vec<Sample>> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tools/windows-phase0/out/phase1-vehicle-cost-vs-load-riverbend.json");
    let Ok(text) = std::fs::read_to_string(&path) else {
        eprintln!("skipping: {} not found", path.display());
        return None;
    };
    let v: serde_json::Value = serde_json::from_str(&text).expect("fixture JSON");
    let samples = v
        .as_array()
        .expect("array of samples")
        .iter()
        .map(|s| {
            let extra = &s[0];
            let loads = s[1].as_array().expect("loads");
            let f = |d: usize| -> Vec<f32> {
                extra[d]
                    .as_array()
                    .expect("extra dir")
                    .iter()
                    .map(|x| x.as_f64().expect("f32") as f32)
                    .collect()
            };
            let l = |d: usize| -> Vec<u16> {
                loads
                    .iter()
                    .map(|rec| rec[d][0].as_u64().expect("count") as u16)
                    .collect()
            };
            Sample {
                vanilla: [f(0), f(1)],
                load: [l(0), l(1)],
            }
        })
        .collect();
    Some(samples)
}

/// Average ranks (ties share their mean rank).
fn ranks(x: &[f64]) -> Vec<f64> {
    let mut idx: Vec<usize> = (0..x.len()).collect();
    idx.sort_by(|&a, &b| x[a].total_cmp(&x[b]));
    let mut r = vec![0.0; x.len()];
    let mut i = 0;
    while i < idx.len() {
        let mut j = i;
        while j + 1 < idx.len() && x[idx[j + 1]] == x[idx[i]] {
            j += 1;
        }
        let avg = (i + j) as f64 / 2.0;
        for &k in &idx[i..=j] {
            r[k] = avg;
        }
        i = j + 1;
    }
    r
}

/// Spearman rank correlation.
fn spearman(x: &[f64], y: &[f64]) -> f64 {
    pearson(&ranks(x), &ranks(y))
}

/// Pairs where more cars got a strictly lower penalty (beyond `deadband`).
fn inversions(load: &[f64], pen: &[f64], deadband: f64) -> usize {
    let mut n = 0;
    for i in 0..load.len() {
        for j in 0..load.len() {
            if load[i] < load[j] && pen[i] > pen[j] + deadband {
                n += 1;
            }
        }
    }
    n
}

fn pearson(x: &[f64], y: &[f64]) -> f64 {
    let n = x.len() as f64;
    let (mx, my) = (x.iter().sum::<f64>() / n, y.iter().sum::<f64>() / n);
    let (mut sxy, mut sxx, mut syy) = (0.0, 0.0, 0.0);
    for (a, b) in x.iter().zip(y) {
        sxy += (a - mx) * (b - my);
        sxx += (a - mx) * (a - mx);
        syy += (b - my) * (b - my);
    }
    if sxx == 0.0 || syy == 0.0 {
        0.0
    } else {
        sxy / (sxx * syy).sqrt()
    }
}

#[test]
fn bpr_vs_vanilla_on_riverbend_loads() {
    let Some(samples) = fixture() else { return };
    let n = samples[0].load[0].len();
    assert_eq!(n, 429, "Riverbend has 429 graph links");

    // Disjoint links (BPR is per link direction; topology does not matter).
    let nodes: Vec<GraphNode> = (0..2 * n)
        .map(|i| GraphNode {
            x: (i / 2) as f32 * 10.0,
            y: 0.0,
            z: (i % 2) as f32 * NOMINAL_LEN,
        })
        .collect();
    let links: Vec<(i32, i32)> = (0..n as i32).map(|i| (2 * i, 2 * i + 1)).collect();
    let mut city = FakeCity::from_parts(&nodes, &links, &vec![NOMINAL_LEN; n]);
    let mut s = EngineSession::new(
        SessionConfig {
            bpr: BprConfig {
                update_interval_s: 0.0,
                skip_bridges: false,
                ..BprConfig::default()
            },
            ..SessionConfig::default()
        },
        &EA_APP_10_3_6_0,
        city.vtable,
    );
    let t = city.transport;

    println!(
        "\n{:>6} | {:>5} {:>5} | {:>7} {:>7} | {:>6} {:>6} | {:>6} {:>6} | {:>6} {:>6} | {:>6} {:>6} | {:>8}",
        "sample",
        "nz v",
        "nz b",
        "busy0 v",
        "busy0 b",
        "rho v",
        "rho b",
        "r v",
        "r b",
        "inv v",
        "inv b",
        "max v",
        "max b",
        "tick us"
    );
    println!(
        "(v = vanilla, b = BPR; busy0 = link dirs with >= 8 cars and 0 penalty; inv = load-order inversions)"
    );
    for (k, sample) in samples.iter().enumerate() {
        for d in 0..2 {
            for link in 0..n {
                city.set_count(link as u32, d, usize::from(sample.load[d][link]));
                city.set_extra(d, link as u32, sample.vanilla[d][link]);
            }
        }
        // Samples are 5 s apart; in game the writer ticks every 0.5 s, so
        // replay each sample as ten 0.5 s ticks (piecewise-constant load).
        let mut us = 0.0;
        for _ in 0..10 {
            let t0 = Instant::now();
            let out = s.on_tick(&mut city.mem, t, 0.5);
            us = t0.elapsed().as_secs_f64() * 1e6;
            assert!(matches!(out, TickOutcome::Wrote { .. }), "{out:?}");
        }

        let (mut load, mut van, mut bpr) = (Vec::new(), Vec::new(), Vec::new());
        let (mut nz_v, mut nz_b, mut busy_zero_v, mut busy_zero_b) = (0, 0, 0, 0);
        for d in 0..2 {
            for link in 0..n {
                let l = f64::from(sample.load[d][link]);
                let v = f64::from(sample.vanilla[d][link]);
                let b = f64::from(city.extra(d, link as u32));
                assert!(b >= 0.0 && b.is_finite());
                nz_v += usize::from(v > 0.0);
                nz_b += usize::from(b > 0.0);
                if l >= 8.0 {
                    busy_zero_v += usize::from(v == 0.0);
                    busy_zero_b += usize::from(b == 0.0);
                }
                if l == 0.0 && k == 0 {
                    assert_eq!(b, 0.0, "empty link {link}/{d} priced on first sample");
                }
                load.push(l);
                van.push(v);
                bpr.push(b);
            }
        }
        let r_v = pearson(&van, &load);
        let r_b = pearson(&bpr, &load);
        let rho_v = spearman(&van, &load);
        let rho_b = spearman(&bpr, &load);
        let bpr_deadband = if k == 0 {
            0.0
        } else {
            f64::from(BprConfig::default().hysteresis_abs_m)
        };
        let inv_v = inversions(&load, &van, 0.0);
        let inv_b = inversions(&load, &bpr, bpr_deadband);
        let max = |x: &[f64]| x.iter().copied().fold(0.0, f64::max);
        println!(
            "{k:>6} | {nz_v:>5} {nz_b:>5} | {busy_zero_v:>7} {busy_zero_b:>7} | {rho_v:>6.3} {rho_b:>6.3} | {r_v:>6.3} {r_b:>6.3} | {inv_v:>6} {inv_b:>6} | {:>6.0} {:>6.0} | {us:>8.1}",
            max(&van),
            max(&bpr)
        );
        // Continuous BPR prices every busy link (vanilla leaves most at 0) ...
        assert!(
            nz_b > nz_v,
            "BPR should price more link directions than vanilla"
        );
        assert_eq!(
            busy_zero_b, 0,
            "every link direction with >= 8 cars is priced"
        );
        // ... ranks link directions by load far better than vanilla's sparse
        // cliffs, and (with the EMA initialised at the live load) is an
        // exactly monotone function of load. BPR (power 4) is deliberately
        // convex, so linear r is reported but not asserted.
        assert!(
            rho_b > rho_v,
            "BPR should rank-correlate with load better than vanilla"
        );
        if k == 0 {
            assert_eq!(inv_b, 0, "BPR is monotone in load");
            assert!(inv_v > 0, "vanilla is not (equally busy links at 0)");
        } else {
            // Residual EMA memory of the previous sample (~3 %) may reorder a
            // few near-ties, never more than vanilla's cliffs do.
            assert!(inv_b < inv_v, "inversions: bpr {inv_b} vs vanilla {inv_v}");
        }
    }
}
