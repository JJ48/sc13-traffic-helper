//! Replays live-captured vanilla routing decisions through `traffic_solver::vanilla`
//! and requires 100% agreement.
//!
//! Fixtures come from read-only Frida captures of retail `SimCity.exe` EA App
//! 10.3.6.0 (`tools/windows-phase0/make_replay_fixture.py`): floats are stored
//! as IEEE-754 bit patterns, so agreement here is bit-exact.
#![cfg(feature = "snapshot")]

use serde_json::Value;
use traffic_solver::vanilla::{
    NextHopCandidate, NextHopParams, PoolRng, TurnFallbackInputs, TurnPath, dir_decide, next_hop,
    select_turn,
};

#[derive(Default, Debug)]
struct Score {
    table: (u32, u32),
    fallback: (u32, u32),
    rng_exact: (u32, u32),
    dir: (u32, u32),
}

fn u32_of(v: &Value) -> u32 {
    let raw = v
        .as_u64()
        .unwrap_or_else(|| panic!("expected u32, got {v}"));
    u32::try_from(raw).unwrap_or_else(|_| panic!("out of range u32: {raw}"))
}

fn i32_of(v: &Value) -> i32 {
    let raw = v
        .as_i64()
        .unwrap_or_else(|| panic!("expected i32, got {v}"));
    i32::try_from(raw).unwrap_or_else(|_| panic!("out of range i32: {raw}"))
}

fn f32_bits(v: &Value) -> f32 {
    f32::from_bits(u32_of(v))
}

fn bump(slot: &mut (u32, u32), ok: bool) {
    slot.1 += 1;
    if ok {
        slot.0 += 1;
    }
}

fn replay(name: &str) -> Score {
    let path = format!("{}/tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"));
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    let fx: Value = serde_json::from_str(&text).unwrap_or_else(|e| panic!("parse {path}: {e}"));
    assert_eq!(fx["version"], 1, "{name}: fixture version");

    let mut score = Score::default();
    for (i, r) in fx["select_turn"]
        .as_array()
        .into_iter()
        .flatten()
        .enumerate()
    {
        let keys: Vec<f32> = r["keys"]
            .as_array()
            .into_iter()
            .flatten()
            .map(f32_bits)
            .collect();
        let mask: Option<Vec<i32>> = r["mask"].as_array().map(|m| m.iter().map(i32_of).collect());
        let fallback = r["fallback"].as_object().map(|f| TurnFallbackInputs {
            w0: f32_bits(&f["w0"]),
            w1: f32_bits(&f["w1"]),
            cost_scale: f32_bits(&f["s80"]),
            jitter_weight: f32_bits(&f["s74"]),
            v0: f32_bits(&f["v0"]),
            v1: f32_bits(&f["v1"]),
        });
        let mut rng = PoolRng::new(u32_of(&r["rng_before"]));
        let x = f32_bits(&r["x"]);
        let expected = u32_of(&r["ret"]);
        let got = select_turn(
            i32_of(&r["entry_count"]),
            &keys,
            mask.as_deref(),
            x,
            fallback.as_ref(),
            &mut rng,
        );
        let Some((choice, path)) = got else {
            panic!("{name} record {i}: fallback inputs missing for a fallback call");
        };
        let ok = choice == expected;
        match path {
            TurnPath::Table => bump(&mut score.table, ok),
            TurnPath::Fallback => {
                bump(&mut score.fallback, ok);
                bump(&mut score.rng_exact, rng.state() == u32_of(&r["rng_after"]));
            }
        }
        assert!(
            ok,
            "{name} record {i}: model {choice} != game {expected} ({path:?}) {r}"
        );
    }
    for (i, r) in fx["dir_decide"]
        .as_array()
        .into_iter()
        .flatten()
        .enumerate()
    {
        let forced = (u32_of(&r["forced_flag"]) != 0).then(|| u32_of(&r["forced_dir"]));
        let choice = dir_decide(forced, f32_bits(&r["f0"]), f32_bits(&r["f1"]));
        let expected = u32_of(&r["ret"]);
        bump(&mut score.dir, choice == expected);
        assert_eq!(choice, expected, "{name} DirDecide record {i}: {r}");
    }
    assert_eq!(
        score.rng_exact.0, score.rng_exact.1,
        "{name}: RNG next-state mismatches"
    );
    score
}

#[test]
fn fork_city_selectturn_replays_100_percent() {
    let s = replay("selectturn_fork_city.json");
    assert_eq!(
        s.table.1 + s.fallback.1,
        4_299,
        "fork fixture size changed: {s:?}"
    );
    assert!(
        s.table.1 > 0 && s.fallback.1 > 0,
        "fork fixture must exercise both paths: {s:?}"
    );
}

#[test]
fn riverbend_selectturn_and_dirdecide_replay_100_percent() {
    let s = replay("selectturn_riverbend_100k.json");
    assert_eq!(
        s.table.1 + s.fallback.1,
        4_238,
        "Riverbend fixture size changed: {s:?}"
    );
    assert!(
        s.fallback.1 > s.table.1,
        "Riverbend is fallback-dominated: {s:?}"
    );
    assert_eq!(s.dir.1, 133, "Riverbend DirDecide count: {s:?}");
}

#[test]
fn twain_nexthop_peds_replays_100_percent() {
    let path = format!(
        "{}/../../tools/windows-phase0/fixtures/nexthop_twain_peds.json",
        env!("CARGO_MANIFEST_DIR")
    );
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    let fx: Value = serde_json::from_str(&text).unwrap_or_else(|e| panic!("parse {path}: {e}"));

    let pools: Vec<NextHopParams> = fx["pools"]
        .as_array()
        .expect("pools array")
        .iter()
        .map(|p| NextHopParams {
            jitter_weight: p["jitter"].as_f64().expect("jitter") as f32,
            uturn_penalty: p["uturn"].as_f64().expect("uturn") as f32,
            cost_scale: p["scale"].as_f64().expect("scale") as f32,
        })
        .collect();

    let calls = fx["calls"].as_array().expect("calls array");
    assert_eq!(calls.len(), 600, "expected 600 live NextHop calls");

    for (i, c) in calls.iter().enumerate() {
        let pool_id = usize::try_from(u32_of(&c["pool"])).unwrap();
        let params = pools[pool_id];
        let link = i32_of(&c["link"]);
        let mut rng = PoolRng::new(u32_of(&c["rng_in"]));
        let cands: Vec<NextHopCandidate> = c["cands"]
            .as_array()
            .expect("cands")
            .iter()
            .map(|row| {
                let a = row.as_array().expect("cand tuple");
                NextHopCandidate {
                    half_edge: i32_of(&a[0]),
                    in_mask: u32_of(&a[2]) != 0,
                    g_next: a[4].as_f64().expect("g_next") as f32,
                    dest_count: u32_of(&a[5]),
                    weight: a[6].as_f64().expect("w") as f32,
                }
            })
            .collect();
        let got = next_hop(link, &params, &cands, &mut rng);
        let expected = i32_of(&c["ret"]);
        assert_eq!(got, expected, "NextHop record {i} return mismatch");
        assert_eq!(
            rng.state(),
            u32_of(&c["rng_out"]),
            "NextHop record {i} RNG state mismatch"
        );
    }
}
