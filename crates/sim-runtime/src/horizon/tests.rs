//! Host tests of the §36.23 horizon readers (pure part, evaluate on a fake
//! memory, cells, fold, settings, frame scope, log lines).

use core::sync::atomic::Ordering;
use std::collections::HashMap;

use super::*;

/// The listing of `0x72e2c0` (`0x72e311..0x72e36b`), spelled out one SSE
/// operation at a time: `addss`, `comiss` / `jbe` (keep the left value when
/// it is <= vmax or unordered), `mulss`, then the sum in its order.
#[allow(clippy::too_many_arguments)]
fn listing(inv: f32, v: f32, accel: f32, vmax: f32, h: f32, g: f32, l: f32) -> f32 {
    let mut x = accel * h;
    x += v;
    let keep_left = x <= vmax || x.is_nan() || vmax.is_nan();
    let m = if keep_left { x } else { vmax };
    let step = h * m;
    let mut a = inv * v;
    a *= v;
    a *= 0.5;
    a += step;
    a += g;
    a += l;
    a
}

/// A cruising car: `h = 0.05`, `v = 20`, accel 2, `vmax = 30`, `1/decel =
/// 0.2`, `G = 3`, `L = 4.5`; `H` = the game's value.
fn cruiser() -> Inputs {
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
    x
}

fn factor(f: f32) -> Settings {
    Settings {
        rule: RefStep::Factor(f),
        stop_min: 0.5,
        min_v: 0.0,
    }
}

#[test]
fn the_recompute_is_the_listing_bit_for_bit() {
    let mut n = 0u32;
    for h in [0.001f32, 0.0125, 0.025, 1.0 / 60.0, 0.05, 0.0667, 0.1] {
        for v in [0.0f32, 0.3, 1.0, 5.0, 13.9, 20.0, 29.9, 45.0, 101.7] {
            for accel in [0.0f32, 0.5, 2.0, 6.3] {
                for vmax in [0.5f32, 10.0, 30.0, 60.0, 250.0] {
                    for inv in [0.05f32, 0.2, 0.333_333_34] {
                        for (g, l) in [(3.0f32, 4.5f32), (3.0, 12.25), (2.5, 0.0)] {
                            let mut x = Inputs {
                                h,
                                horizon: 0.0,
                                v,
                                accel,
                                vmax,
                                inv_decel: inv,
                                g,
                                length: l,
                            };
                            let want = listing(inv, v, accel, vmax, h, g, l);
                            assert_eq!(game_horizon(&x, h).to_bits(), want.to_bits(), "{x:?}");
                            // With h_r = h the rewrite is the stored value.
                            x.horizon = want;
                            let (new, red) = rewrite(&x, h, 0.0).unwrap();
                            assert_eq!(new.to_bits(), want.to_bits(), "{x:?}");
                            assert_eq!(red, 0.0);
                            // Any smaller h_r: never above the stored H.
                            for f in [0.05f32, 0.25, 0.5, 0.999] {
                                let (new, red) = rewrite(&x, f * h, 0.0).unwrap();
                                assert!(new <= x.horizon && red >= 0.0, "{x:?} {f}");
                            }
                            n += 1;
                        }
                    }
                }
            }
        }
    }
    assert_eq!(n, 7 * 9 * 4 * 5 * 3 * 3);
    // Unordered: the left value is kept (NaN vmax), like `jbe`.
    assert!(step_term(0.05, 20.0, 2.0, f32::NAN).is_finite());
    assert_eq!(
        step_term(0.05, 20.0, 2.0, f32::NAN).to_bits(),
        (0.05f32 * (2.0 * 0.05 + 20.0)).to_bits()
    );
}

#[test]
fn the_rewrite_is_the_full_recompute_with_h_r() {
    let x = cruiser();
    let (new, red) = rewrite(&x, 0.025, 0.0).unwrap();
    let want = listing(0.2, 20.0, 2.0, 30.0, 0.025, 3.0, 4.5);
    assert_eq!(new.to_bits(), want.to_bits());
    assert_eq!(red.to_bits(), (x.horizon - want).to_bits());
    assert!(red > 0.49 && red < 0.51, "half a step of 20/dt: {red}");
    // v = 0: only h·min(accel·h, vmax) changes.
    let mut z = cruiser();
    z.v = 0.0;
    z.horizon = game_horizon(&z, z.h);
    let (nz, _) = rewrite(&z, 0.025, 0.0).unwrap();
    let want = listing(0.2, 0.0, 2.0, 30.0, 0.025, 3.0, 4.5);
    assert_eq!(nz.to_bits(), want.to_bits());
}

#[test]
fn reference_steps_the_stop_line_floor_and_the_clamp() {
    // Factor.
    let s = factor(0.25);
    assert_eq!(s.h_for(Reader::All, 0.05), 0.0125);
    assert_eq!(s.h_for(Reader::Curve, 0.05), 0.0125);
    // Stop-line readers: max(h_r, m·h).
    assert_eq!(s.h_for(Reader::Stopline, 0.05), 0.025);
    assert_eq!(s.h_for(Reader::StoplineBox, 0.05), 0.025);
    let s = factor(0.75);
    assert_eq!(s.h_for(Reader::Stopline, 0.05), 0.75 * 0.05);
    let mut s = factor(0.25);
    s.stop_min = 0.0;
    assert_eq!(s.h_for(Reader::Stopline, 0.05), 0.0125, "no floor");
    s.stop_min = 1.0;
    assert_eq!(s.h_for(Reader::Stopline, 0.05), 0.05, "full step");
    // Absolute step: min(h, s), so never above h.
    let a = RefStep::Step(0.02);
    assert_eq!(a.h_ref(0.05), 0.02);
    assert_eq!(a.h_ref(0.0125), 0.0125, "clamped to h");
    assert_eq!(RefStep::Step(0.1).h_ref(0.05), 0.05);
    let st = Settings {
        rule: RefStep::Step(0.01),
        stop_min: 0.5,
        min_v: 0.0,
    };
    assert_eq!(st.h_for(Reader::Curve, 0.05), 0.01);
    assert_eq!(st.h_for(Reader::Stopline, 0.05), 0.025, "the floor wins");
    assert_eq!(st.h_for(Reader::Stopline, 0.016), 0.01, "h_r wins");
}

#[test]
fn every_guard_keeps_the_horizon() {
    let x = cruiser();
    let bad = |m: fn(&mut Inputs)| {
        let mut y = x;
        m(&mut y);
        rewrite(&y, 0.025, 0.0)
    };
    for (what, m) in [
        (
            "h nan",
            (|y: &mut Inputs| y.h = f32::NAN) as fn(&mut Inputs),
        ),
        ("h 0", |y| y.h = 0.0),
        ("h negative", |y| y.h = -0.05),
        ("h above 0.1", |y| y.h = 0.1001),
        ("H inf", |y| y.horizon = f32::INFINITY),
        ("H huge", |y| y.horizon = 2.0e6),
        ("v nan", |y| y.v = f32::NAN),
        ("v negative", |y| y.v = -0.001),
        ("accel inf", |y| y.accel = f32::NEG_INFINITY),
        ("vmax 0", |y| y.vmax = 0.0),
        ("vmax negative", |y| y.vmax = -3.0),
        ("vmax nan", |y| y.vmax = f32::NAN),
        ("inv decel nan", |y| y.inv_decel = f32::NAN),
        ("G inf", |y| y.g = f32::INFINITY),
        ("L nan", |y| y.length = f32::NAN),
    ] {
        assert_eq!(bad(m), Err(Skip::Guard), "{what}");
    }
    // h_r outside (0, h].
    for hr in [0.0f32, -0.01, 0.0501, f32::NAN, f32::INFINITY] {
        assert_eq!(rewrite(&x, hr, 0.0), Err(Skip::Guard), "h_r {hr}");
    }
    // A negative accel at v = 0 makes the step term negative.
    let mut y = x;
    y.v = 0.0;
    y.accel = -5.0;
    y.horizon = game_horizon(&y, y.h);
    assert_eq!(rewrite(&y, 0.025, 0.0), Err(Skip::Guard));
    // Not bit-equal to the recompute: another branch, a stale or an
    // already-rewritten H. One ulp is enough.
    let mut y = x;
    y.horizon = f32::from_bits(x.horizon.to_bits() + 1);
    assert_eq!(rewrite(&y, 0.025, 0.0), Err(Skip::Formula));
    let (once, _) = rewrite(&x, 0.025, 0.0).unwrap();
    y.horizon = once;
    assert_eq!(rewrite(&y, 0.025, 0.0), Err(Skip::Formula), "never twice");
    // The speed threshold (after the self-test).
    assert_eq!(rewrite(&x, 0.025, 20.5), Err(Skip::Slow));
    assert!(rewrite(&x, 0.025, 20.0).is_ok(), "v == min_v is rewritten");
    let mut y = x;
    y.horizon += 1.0;
    assert_eq!(
        rewrite(&y, 0.025, 20.5),
        Err(Skip::Formula),
        "self-test first"
    );
}

/// A fake game: a word map, the find with the verified contract, and a
/// reader that fails outside the map.
struct Fake {
    mem: HashMap<u32, u32>,
    unreadable: Vec<u32>,
}

const VEH: u32 = 0x0100_0000;
const ENTRY: u32 = 0x0200_0010;
const BUCKETS: u32 = 0x0300_0000;
const COUNT: u32 = 409;
const NODE: u32 = 0x0400_0000;
const AGENT: u32 = NODE + 4;
const TRIPS: u32 = 0x0500_0000;
const RECS: u32 = 0x0600_0000;
const IDX: u32 = 77;

impl Fake {
    fn new() -> Self {
        let f = FACTS;
        let mut m = HashMap::new();
        let x = cruiser();
        let fl = |v: f32| v.to_bits();
        m.insert(ENTRY + f.entry_idx, IDX);
        m.insert(VEH + f.veh_map + f.map_buckets, BUCKETS);
        m.insert(VEH + f.veh_map + f.map_count, COUNT);
        m.insert(BUCKETS + 4 * COUNT, 0xFFFF_FFFF);
        m.insert(BUCKETS + 4 * (IDX % COUNT), NODE);
        m.insert(NODE, IDX);
        m.insert(AGENT + f.horizon, fl(x.horizon));
        m.insert(AGENT + f.speed, fl(x.v));
        m.insert(AGENT + f.accel, fl(x.accel));
        m.insert(AGENT + f.inv_decel, fl(x.inv_decel));
        m.insert(AGENT + f.length, fl(x.length));
        m.insert(AGENT + f.flags, 0);
        m.insert(VEH + f.veh_h, fl(x.h));
        m.insert(VEH + f.veh_g, fl(x.g));
        m.insert(VEH + f.veh_trips, TRIPS);
        m.insert(TRIPS + f.trips_base, RECS);
        m.insert(RECS + IDX * f.rec_stride + f.rec_vmax, fl(x.vmax));
        Self {
            mem: m,
            unreadable: Vec::new(),
        }
    }

    fn read(&self, a: u32) -> u32 {
        self.mem.get(&a).copied().unwrap_or(0)
    }

    fn checked(&self, a: u32) -> Option<u32> {
        if self.unreadable.contains(&a) {
            return None;
        }
        self.mem.get(&a).copied()
    }

    /// The find as listed: walk the bucket chain (next at `+0x1dc`);
    /// found `{node, &buckets[k % count]}`, missing `{buckets[count],
    /// &buckets[count]}`.
    fn find(&self, map: u32, key: u32) -> [u32; 2] {
        let b = self.read(map + 4);
        let c = self.read(map + 8);
        let slot = b + 4 * (key % c);
        let mut n = self.read(slot);
        while n != 0 && n != 0xFFFF_FFFF {
            if self.read(n) == key {
                return [n, slot];
            }
            n = self.read(n + 0x1dc);
        }
        [self.read(b + 4 * c), b + 4 * c]
    }

    fn eval(&self, from: AgentFrom, r: Reader, st: &Settings) -> Decision {
        self.eval_entry(ENTRY, from, r, st)
    }

    fn eval_entry(&self, entry: u32, from: AgentFrom, r: Reader, st: &Settings) -> Decision {
        evaluate(
            &|a| self.read(a),
            &|a| self.checked(a),
            &|m, k| self.find(m, k),
            VEH,
            entry,
            from,
            r,
            st,
        )
    }
}

#[test]
fn evaluate_finds_or_takes_the_agent_per_reader() {
    let f = Fake::new();
    let s = factor(0.25);
    let x = cruiser();
    for (r, from, hr) in [
        (Reader::All, AgentFrom::Find, 0.0125f32),
        (Reader::Curve, AgentFrom::Arg(AGENT), 0.0125),
        (Reader::Stopline, AgentFrom::Find, 0.025),
        (Reader::StoplineBox, AgentFrom::Find, 0.025),
    ] {
        let d = f.eval(from, r, &s);
        assert_eq!(d.skip, None, "{r:?}");
        assert_eq!(d.target, AGENT + 0x164);
        let (new, red) = rewrite(&x, hr, 0.0).unwrap();
        assert_eq!((d.new_bits, d.reduction), (new.to_bits(), red), "{r:?}");
        assert_eq!(d.old_bits, x.horizon.to_bits());
        assert_eq!(d.idx, IDX);
        assert_eq!(d.node, if from == AgentFrom::Find { NODE } else { 0 });
    }
    // With factor 1 every reader writes back exactly the stored bits.
    for r in Reader::ALL {
        let from = if r == Reader::Curve {
            AgentFrom::Arg(AGENT)
        } else {
            AgentFrom::Find
        };
        let d = f.eval(from, r, &factor(1.0));
        assert_eq!(d.new_bits, x.horizon.to_bits(), "{r:?}: bit-identical");
        assert_eq!(d.reduction, 0.0);
    }
}

#[test]
fn evaluate_keeps_the_horizon_on_every_doubt() {
    type Case = (&'static str, Skip, fn(&mut Fake));
    // The bucket sentinel is read raw (the find reads the same array in
    // this call; §36.25 Part C), so an "unreadable sentinel" is no longer a
    // case: a miss is the find returning the sentinel ("not in the map").
    let cases: [Case; 11] = [
        ("removed", Skip::Removed, |f| {
            f.mem.insert(ENTRY + 0x10, 0xFFFF_FFFF);
        }),
        ("index", Skip::BadIndex, |f| {
            f.mem.insert(ENTRY + 0x10, 16_384);
        }),
        ("not in the map", Skip::NotFound, |f| {
            f.mem.insert(BUCKETS + 4 * (IDX % COUNT), 0);
        }),
        ("node key differs", Skip::NotFound, |f| {
            f.mem.insert(NODE, IDX + 1);
        }),
        ("count 0", Skip::NotFound, |f| {
            f.mem.insert(VEH + 0x1d8, 0);
        }),
        ("buckets null", Skip::NotFound, |f| {
            f.mem.insert(VEH + 0x1d4, 0);
        }),
        ("trip object unreadable", Skip::TripUnreadable, |f| {
            f.unreadable.push(VEH + 0xc);
        }),
        ("trip array null", Skip::TripUnreadable, |f| {
            f.mem.insert(TRIPS + 0x14, 0);
        }),
        ("vmax unreadable", Skip::TripUnreadable, |f| {
            f.unreadable.push(RECS + IDX * 0x5c + 0x54);
        }),
        ("vmax 0", Skip::Guard, |f| {
            f.mem.insert(RECS + IDX * 0x5c + 0x54, 0);
        }),
        ("H one ulp off", Skip::Formula, |f| {
            let a = AGENT + 0x164;
            let h = f.read(a) + 1;
            f.mem.insert(a, h);
        }),
    ];
    for (what, why, m) in cases {
        let mut f = Fake::new();
        m(&mut f);
        let d = f.eval(AgentFrom::Find, Reader::Stopline, &factor(0.5));
        assert_eq!(d.skip, Some(why), "{what}");
        assert_eq!((d.target, d.new_bits), (0, 0), "{what}: no write target");
    }
    // Flag bit 4: only the stop-line readers skip.
    let mut f = Fake::new();
    f.mem.insert(AGENT + 0x40, 0x10);
    for r in [Reader::Stopline, Reader::StoplineBox] {
        assert_eq!(
            f.eval(AgentFrom::Find, r, &factor(0.5)).skip,
            Some(Skip::Bit4)
        );
    }
    assert_eq!(
        f.eval(AgentFrom::Find, Reader::All, &factor(0.5)).skip,
        None
    );
    assert_eq!(
        f.eval(AgentFrom::Arg(AGENT), Reader::Curve, &factor(0.5))
            .skip,
        None
    );
    // A find that returns a node of another key (never the game's): kept.
    let f = Fake::new();
    let d = evaluate(
        &|a| if a == NODE { IDX + 1 } else { f.read(a) },
        &|a| f.checked(a),
        &|m, k| f.find(m, k),
        VEH,
        ENTRY,
        AgentFrom::Find,
        Reader::All,
        &factor(0.5),
    );
    assert_eq!(d.skip, Some(Skip::NotFound), "key check");
    // ABI doubt: the entry or the agent argument is not a pointer.
    for e in [0u32, 0x10, 0xFFFF_0000, ENTRY + 2] {
        let d = f.eval_entry(e, AgentFrom::Find, Reader::All, &factor(0.5));
        assert_eq!(d.skip, Some(Skip::Abi), "{e:#x}");
    }
    for a in [0u32, AGENT + 1, 0xFFFF_0004] {
        let d = f.eval(AgentFrom::Arg(a), Reader::Curve, &factor(0.5));
        assert_eq!(d.skip, Some(Skip::Abi), "{a:#x}");
    }
    // The speed threshold.
    let slow = Settings {
        min_v: 25.0,
        ..factor(0.5)
    };
    assert_eq!(
        f.eval(AgentFrom::Find, Reader::All, &slow).skip,
        Some(Skip::Slow)
    );
}

#[test]
fn the_still_there_tripwire() {
    let mut f = Fake::new();
    assert!(still_there(&|a| f.checked(a), ENTRY, NODE, IDX));
    f.mem.insert(ENTRY + 0x10, 0xFFFF_FFFF);
    assert!(!still_there(&|a| f.checked(a), ENTRY, NODE, IDX));
    let mut f = Fake::new();
    f.mem.insert(NODE, IDX + 1);
    assert!(!still_there(&|a| f.checked(a), ENTRY, NODE, IDX));
    let mut f = Fake::new();
    f.unreadable.push(NODE);
    assert!(!still_there(&|a| f.checked(a), ENTRY, NODE, IDX));
}

#[test]
fn record_fold_delta_and_lines() {
    let c = HorizonCells::new();
    let st = HorizonStats::new();
    let w = |red: f32| Decision {
        reduction: red,
        target: 0x1000,
        ..Decision::default()
    };
    record(&c, &w(0.5));
    record(&c, &w(0.25));
    record(&c, &w(0.0));
    for k in [
        Skip::Abi,
        Skip::Removed,
        Skip::Removed,
        Skip::BadIndex,
        Skip::NotFound,
        Skip::TripUnreadable,
        Skip::Bit4,
        Skip::Guard,
        Skip::Formula,
        Skip::Slow,
    ] {
        record(&c, &Decision::skip(k));
    }
    c.bump(HorizonCell::Calls0);
    c.bump(HorizonCell::Calls1);
    c.bump(HorizonCell::Calls1);
    c.bump(HorizonCell::Tripwire);
    assert_eq!(c.get(HorizonCell::Rewritten), 3);
    assert_eq!(c.get(HorizonCell::ReducedMmLo), 750);
    assert_eq!(c.get(HorizonCell::MaxReduction), 0.5f32.to_bits());
    st.fold(&c.take());
    assert_eq!(c.get(HorizonCell::Rewritten), 0, "taken");
    let a = st.snapshot();
    assert_eq!(a.frames, 1);
    assert_eq!(a.n(HorizonCell::Removed), 2);
    assert_eq!(a.n(HorizonCell::Bit4), 1);
    assert_eq!(a.n(HorizonCell::Tripwire), 1);
    assert_eq!(a.n(HorizonCell::Calls1), 2);
    assert_eq!(a.reduced_mm, 750);
    assert_eq!(a.max_bits, 0.5f32.to_bits());
    // The low word's carry.
    c.cells[HorizonCell::ReducedMmLo as usize].store(u32::MAX - 100, Ordering::Relaxed);
    record(&c, &w(1.0));
    assert_eq!(c.get(HorizonCell::ReducedMmHi), 1);
    assert_eq!(c.get(HorizonCell::ReducedMmLo), 899);
    record(&c, &w(2.0));
    st.fold(&c.take());
    let b = st.snapshot();
    let d = b.delta(&a);
    assert_eq!(d.reduced_mm, (1u64 << 32) + 899 + 2000);
    assert_eq!(d.n(HorizonCell::Rewritten), 2);
    assert_eq!(d.frames, 1);
    assert_eq!(b.max_bits, 2.0f32.to_bits());
    assert_eq!(st.take_hour_max(), 2.0f32.to_bits());
    assert_eq!(st.take_hour_max(), 0, "a new hour");
    let line = HorizonReport {
        reader: Reader::All,
        s: &d,
        cfg: factor(0.5),
    }
    .to_string();
    assert!(line.starts_with("factor 0.5 (h_r = f*h), stop-line floor 0.5*h"));
    assert!(line.contains("calls boxes 0 links 0"));
    assert!(line.contains("rewritten 2 (mean reduction "));
    let line = HorizonReport {
        reader: Reader::Stopline,
        s: &d,
        cfg: factor(0.5),
    }
    .to_string();
    assert!(line.contains("calls 0x73602b 0;") && line.contains("swapped 2"));
    // Every counter at its maximum: still well under 1,200 bytes.
    let big = HorizonSnapshot {
        counts: [u64::MAX; COUNTS],
        reduced_mm: u64::MAX,
        max_bits: f32::MAX.to_bits(),
        frames: u64::MAX,
    };
    for r in Reader::ALL {
        let line = HorizonReport {
            reader: r,
            s: &big,
            cfg: Settings {
                rule: RefStep::Step(0.012_345_679),
                stop_min: 0.123_456_79,
                min_v: 123_456.79,
            },
        }
        .to_string();
        assert!(line.len() < 1200, "{r:?}: {} bytes", line.len());
    }
    st.reset();
    assert_eq!(st.snapshot(), HorizonSnapshot::default());
}

#[test]
fn env_parsing_and_validation() {
    let env = |pairs: &[(&str, &str)]| {
        let pairs: Vec<(String, String)> = pairs
            .iter()
            .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
            .collect();
        HorizonConfig::from_env(move |k| pairs.iter().find(|(n, _)| n == k).map(|(_, v)| v.clone()))
    };
    let c = env(&[]).unwrap();
    assert!(!c.requested && !c.changes_game());
    assert_eq!(c.to_string(), "off");
    let c = env(&[(HORIZON_FACTOR_ENV, " 1 ")]).unwrap();
    assert!(c.requested && c.changes_game());
    assert_eq!(c.rule, RefStep::Factor(1.0));
    assert_eq!(c.readers, READERS_DEFAULT);
    assert_eq!((c.stop_min, c.min_v), (0.5, 0.0));
    assert_eq!(
        c.to_string(),
        "readers curve,stopline; factor 1 (h_r = f*h), stop-line floor 0.5*h (h_r_stop = max(h_r, m*h)), min v 0; swap stubs lean"
    );
    let c = env(&[
        (HORIZON_STEP_ENV, "0.0125"),
        (HORIZON_READERS_ENV, "STOPLINE_BOX , Curve"),
        (HORIZON_STOPLINE_MIN_ENV, "0"),
        (HORIZON_MIN_V_ENV, "12.5"),
    ])
    .unwrap();
    assert_eq!(c.rule, RefStep::Step(0.0125));
    assert_eq!(c.readers, Reader::Curve.bit() | Reader::StoplineBox.bit());
    assert_eq!((c.stop_min, c.min_v), (0.0, 12.5));
    assert_eq!(ReaderList(c.readers).to_string(), "curve,stopline_box");
    let c = env(&[(HORIZON_FACTOR_ENV, "0.5"), (HORIZON_READERS_ENV, "all")]).unwrap();
    assert_eq!(c.readers, Reader::All.bit());
    assert_eq!(parse_readers("curve,curve"), Some(Reader::Curve.bit()));
    for bad in [
        &[(HORIZON_FACTOR_ENV, "1.0001")][..],
        &[(HORIZON_FACTOR_ENV, "0")],
        &[(HORIZON_FACTOR_ENV, "-0.5")],
        &[(HORIZON_FACTOR_ENV, "nan")],
        &[(HORIZON_FACTOR_ENV, "half")],
        &[(HORIZON_STEP_ENV, "0.00009")],
        &[(HORIZON_STEP_ENV, "0.11")],
        &[(HORIZON_STEP_ENV, "inf")],
        &[(HORIZON_FACTOR_ENV, "0.5"), (HORIZON_STEP_ENV, "0.02")],
        &[(HORIZON_READERS_ENV, "curve")],
        &[(HORIZON_STOPLINE_MIN_ENV, "0.5")],
        &[(HORIZON_MIN_V_ENV, "3")],
        &[(HORIZON_FACTOR_ENV, "0.5"), (HORIZON_READERS_ENV, "")],
        &[
            (HORIZON_FACTOR_ENV, "0.5"),
            (HORIZON_READERS_ENV, "all,curve"),
        ],
        &[(HORIZON_FACTOR_ENV, "0.5"), (HORIZON_READERS_ENV, "curve,")],
        &[(HORIZON_FACTOR_ENV, "0.5"), (HORIZON_READERS_ENV, "follow")],
        &[
            (HORIZON_FACTOR_ENV, "0.5"),
            (HORIZON_READERS_ENV, "all"),
            (HORIZON_STOPLINE_MIN_ENV, "0.5"),
        ],
        &[
            (HORIZON_FACTOR_ENV, "0.5"),
            (HORIZON_STOPLINE_MIN_ENV, "1.1"),
        ],
        &[(HORIZON_FACTOR_ENV, "0.5"), (HORIZON_MIN_V_ENV, "-1")],
    ] {
        let e = env(bad).unwrap_err();
        assert!(e.to_string().contains("SC13_HORIZON_"), "{bad:?}: {e}");
    }
}

#[test]
fn scope_activates_only_in_the_cartraffic_frame_and_folds_every_reader() {
    static ST: HorizonState = HorizonState::new();
    static ID: FastIdent = FastIdent::new();
    static CE: [HorizonCells; 4] = [const { HorizonCells::new() }; 4];
    static SS: [HorizonStats; 4] = [const { HorizonStats::new() }; 4];
    let sc = HorizonScope {
        state: &ST,
        ident: &ID,
        cells: [&CE[0], &CE[1], &CE[2], &CE[3]],
        stats: [&SS[0], &SS[1], &SS[2], &SS[3]],
    };
    const CAR: u32 = 0x54AB_DF8C;
    ID.bind(CAR);
    sc.observe(0x0300_0000, CAR, 7);
    assert!(!sc.begin(0x0300_0000, 7, false), "not armed");
    let s = Settings {
        rule: RefStep::Step(0.02),
        stop_min: 0.25,
        min_v: 3.0,
    };
    sc.arm(&s);
    assert_eq!(ST.settings(), s);
    assert!(!sc.begin(0x0300_0000, 7, false), "identity not seen yet");
    sc.observe(0x0300_0000, CAR, 7);
    assert!(sc.begin(0x0300_0000, 7, false));
    assert_eq!(ST.active.load(Ordering::Acquire), 1);
    for (i, c) in CE.iter().enumerate() {
        for _ in 0..=i {
            c.bump(HorizonCell::Calls0);
        }
    }
    sc.end(true);
    assert_eq!(ST.active.load(Ordering::Acquire), 0);
    for (i, s) in SS.iter().enumerate() {
        assert_eq!(s.snapshot().n(HorizonCell::Calls0), i as u64 + 1);
        assert_eq!(s.snapshot().frames, 1);
    }
    assert!(!sc.begin(0x0300_0000, 8, false), "other thread");
    assert!(!sc.begin(0x0300_4000, 7, false), "other object");
    assert!(sc.begin(0x0300_0000, 7, true));
    assert_eq!(ST.active.load(Ordering::Acquire), 0, "tripped: inactive");
    sc.end(true);
    assert_eq!(SS[3].snapshot().frames, 2);
    sc.disarm();
    assert!(!sc.begin(0x0300_0000, 7, false));
    ID.unbind();
}

#[test]
fn facts_readers_and_cells_are_consistent() {
    assert_eq!((HORIZON_FN.args, HORIZON_FN.arg_entry), (3, 0));
    assert_eq!(
        (CURVE_FN.args, CURVE_FN.arg_entry, CURVE_FN.arg_agent),
        (4, 0, Some(1))
    );
    assert_eq!((STOPLINE_FN.args, STOPLINE_FN.arg_agent), (3, None));
    assert!(UNVERIFIED.is_empty());
    // §36.27: `AltOff` after `Refresh`.
    assert_eq!(CELLS, 23);
    assert_eq!(COUNTS, 20);
    assert_eq!(HorizonCell::AltOff as usize, 19);
    for (i, r) in Reader::ALL.iter().enumerate() {
        assert_eq!(r.bit(), 1 << i);
        assert_eq!(parse_readers(r.name()), Some(r.bit()));
    }
    assert_eq!(
        READERS_STOPLINE_MASK,
        Reader::Stopline.bit() | Reader::StoplineBox.bit()
    );
    assert_eq!(READERS_ALL_MASK, 0b1111);
    for (k, c) in [
        (Skip::Abi, HorizonCell::Abi),
        (Skip::Removed, HorizonCell::Removed),
        (Skip::BadIndex, HorizonCell::BadIndex),
        (Skip::NotFound, HorizonCell::NotFound),
        (Skip::TripUnreadable, HorizonCell::TripUnreadable),
        (Skip::Bit4, HorizonCell::Bit4),
        (Skip::Guard, HorizonCell::Guard),
        (Skip::Formula, HorizonCell::Formula),
        (Skip::Slow, HorizonCell::Slow),
        (Skip::Group, HorizonCell::Group),
        (Skip::AltOff, HorizonCell::AltOff),
    ] {
        assert_eq!(skip_cell(k), c);
    }
    assert_eq!(to_mm(0.0005), 1);
    assert_eq!(to_mm(-1.0), 0);
    assert_eq!(to_mm(f32::MAX), u32::MAX);
}

// ---------------------------------------------------------------------------
// §36.25 groups and the group speed sampler.

impl Fake {
    /// The same car under `transIdx = idx` (entry, node key, bucket, trip
    /// record).
    fn with_idx(idx: u32) -> Self {
        let mut f = Self::new();
        let vmax = f.read(RECS + IDX * 0x5c + 0x54);
        f.mem.remove(&(BUCKETS + 4 * (IDX % COUNT)));
        f.mem.insert(ENTRY + 0x10, idx);
        f.mem.insert(NODE, idx);
        f.mem.insert(BUCKETS + 4 * (idx % COUNT), NODE);
        f.mem.insert(RECS + idx * 0x5c + 0x54, vmax);
        f
    }

    /// [`evaluate_gated`] with a counting find: `(decision, finds)`.
    fn gated(&self, from: AgentFrom, r: Reader, st: &Settings, groups: bool) -> (Decision, u32) {
        let n = core::cell::Cell::new(0u32);
        let d = evaluate_gated(
            &|a| self.read(a),
            &|v, i| trip_vmax(&|a| self.checked(a), v, i),
            &|m, k| {
                n.set(n.get() + 1);
                self.find(m, k)
            },
            VEH,
            ENTRY,
            from,
            r,
            st,
            groups,
        );
        (d, n.get())
    }

    /// [`evaluate_links`] with a counting find: `(outcome, finds)`.
    fn links(&self, st: &Settings, m: Mode) -> (LinksOutcome, u32) {
        let n = core::cell::Cell::new(0u32);
        let o = evaluate_links(
            &|a| self.read(a),
            &|v, i| trip_vmax(&|a| self.checked(a), v, i),
            &|mp, k| {
                n.set(n.get() + 1);
                self.find(mp, k)
            },
            VEH,
            ENTRY,
            st,
            m,
        );
        (o, n.get())
    }
}

fn from_for(r: Reader) -> AgentFrom {
    if r == Reader::Curve {
        AgentFrom::Arg(AGENT)
    } else {
        AgentFrom::Find
    }
}

#[test]
fn the_group_gate_per_reader_and_group() {
    let s = factor(0.5);
    // The rule, spelled out: curve and all bit 0, the stop-line readers
    // bit 1; bit 2 never matters.
    let want = |r: Reader, g: u32| match r {
        Reader::All | Reader::Curve => g & 1 != 0,
        Reader::Stopline | Reader::StoplineBox => g & 2 != 0,
    };
    let mut applied = [0u32; 4];
    for r in Reader::ALL {
        for g in 0..8u32 {
            assert_eq!(r.applies_to(g), want(r, g), "{r:?} g={g}");
            assert_eq!(r.applies_to(g), r.applies_to(g ^ 4), "bit 2 is a replicate");
            for base in [0u32, 8, 16_376] {
                let idx = base + g;
                let f = Fake::with_idx(idx);
                // Groups off: every car is rewritten, as today.
                let (off, n_off) = f.gated(from_for(r), r, &s, false);
                assert_eq!(off.skip, None, "{r:?} idx {idx} off");
                assert_eq!(off.idx, idx);
                assert_eq!(n_off, u32::from(r != Reader::Curve));
                // Groups on.
                let (on, n_on) = f.gated(from_for(r), r, &s, true);
                if want(r, g) {
                    assert_eq!(on, off, "{r:?} idx {idx}: the same decision");
                    assert_eq!(n_on, n_off);
                    applied[r as usize] += 1;
                } else {
                    assert_eq!(on.skip, Some(Skip::Group), "{r:?} idx {idx}");
                    assert_eq!((on.target, on.new_bits), (0, 0));
                    assert_eq!(n_on, 0, "{r:?} idx {idx}: decided before the find");
                }
            }
        }
    }
    assert_eq!(applied, [12; 4], "half the groups per reader");
    // The gate comes after the index checks: a removed or bad index keeps
    // its own skip.
    let mut f = Fake::new();
    f.mem.insert(ENTRY + 0x10, 0xFFFF_FFFE);
    assert_eq!(
        f.gated(AgentFrom::Find, Reader::All, &s, true).0.skip,
        Some(Skip::Removed)
    );
    f.mem.insert(ENTRY + 0x10, 16_384);
    assert_eq!(
        f.gated(AgentFrom::Find, Reader::All, &s, true).0.skip,
        Some(Skip::BadIndex)
    );
    // ... and before the find: a gated-out car that is not in the map is
    // counted as not in the group (no find), an applying one as not found.
    // idx 6: outside all's group (bit 0 clear), inside stopline's (bit 1).
    let mut f = Fake::with_idx(6);
    f.mem.insert(NODE, 999);
    let (d, n) = f.gated(AgentFrom::Find, Reader::All, &s, true);
    assert_eq!((d.skip, n), (Some(Skip::Group), 0));
    let (d, n) = f.gated(AgentFrom::Find, Reader::Stopline, &s, true);
    assert_eq!((d.skip, n), (Some(Skip::NotFound), 1));
    // `evaluate` is `evaluate_gated` with groups off.
    let f = Fake::with_idx(6);
    for r in Reader::ALL {
        assert_eq!(
            f.eval(from_for(r), r, &s),
            f.gated(from_for(r), r, &s, false).0
        );
    }
}

#[test]
fn the_links_site_shares_one_locate_between_sample_and_rewrite() {
    let s = factor(0.25);
    let x = cruiser();
    let rewrite = Mode::default();
    let sample_only = Mode {
        sample: true,
        links_sample_only: true,
        ..Mode::default()
    };
    let with_all = Mode {
        sample: true,
        ..Mode::default()
    };
    let want_sample = Sample::Valid(GroupSample {
        group: (IDX & 7) as usize,
        v_mm: 20_000,
        q16: 43_691,
        flags: 0,
        below: true, // [A+0x160] reads 0 in the fake
    });
    // No sampler: exactly `evaluate_gated` for `all`, groups on and off, on
    // every doubt case.
    let cases: [fn(&mut Fake); 8] = [
        |_| {},
        |f| {
            f.mem.insert(ENTRY + 0x10, 0xFFFF_FFFF);
        },
        |f| {
            f.mem.insert(ENTRY + 0x10, 16_384);
        },
        |f| {
            f.mem.insert(NODE, IDX + 1);
        },
        |f| {
            f.unreadable.push(VEH + 0xc);
        },
        |f| {
            f.mem.insert(RECS + IDX * 0x5c + 0x54, 0);
        },
        |f| {
            let a = AGENT + 0x164;
            let h = f.read(a) + 1;
            f.mem.insert(a, h);
        },
        |f| {
            f.mem.insert(AGENT + 0x40, 0x10);
        },
    ];
    for (i, m) in cases.iter().enumerate() {
        for idx in [IDX, IDX + 1] {
            for groups in [false, true] {
                let mut f = Fake::with_idx(idx);
                m(&mut f);
                let (o, n) = f.links(&s, Mode { groups, ..rewrite });
                let (d, nd) = f.gated(AgentFrom::Find, Reader::All, &s, groups);
                assert_eq!(o.decision, Some(d), "case {i} idx {idx} groups {groups}");
                assert_eq!(o.sample, Sample::Off);
                assert_eq!(n, nd, "case {i}: the same finds");
            }
        }
    }
    let f = Fake::new();
    let (o, n) = f.links(&s, rewrite);
    let (new, _) = rewrite_ok(&x, 0.0125);
    assert_eq!(o.decision.unwrap().new_bits, new);
    assert_eq!(n, 1);
    // Sample-only: never a decision, one find, the sample.
    let (o, n) = f.links(&s, sample_only);
    assert_eq!((o.decision, o.sample, n), (None, want_sample, 1));
    // Sample and rewrite: one find for both.
    let (o, n) = f.links(&s, with_all);
    assert_eq!(o.sample, want_sample);
    assert_eq!(o.decision.unwrap().new_bits, new);
    assert_eq!(n, 1, "one locate");
    // Groups on, a car outside all's group (idx even): still sampled (the
    // find runs for the sample), the decision is Group.
    let f4 = Fake::with_idx(4);
    let (o, n) = f4.links(
        &s,
        Mode {
            groups: true,
            ..with_all
        },
    );
    assert_eq!(o.decision.unwrap().skip, Some(Skip::Group));
    assert!(matches!(o.sample, Sample::Valid(g) if g.group == 4));
    assert_eq!(n, 1);
    let (o, n) = f4.links(
        &s,
        Mode {
            groups: true,
            ..rewrite
        },
    );
    assert_eq!((o.decision.unwrap().skip, n), (Some(Skip::Group), 0));
    // Not located / vmax unreadable: Invalid; the decision keeps its skip.
    let mut f = Fake::new();
    f.mem.insert(ENTRY + 0x10, 0xFFFF_FFFF);
    let (o, n) = f.links(&s, with_all);
    assert_eq!((o.sample, n), (Sample::Invalid, 0));
    assert_eq!(o.decision.unwrap().skip, Some(Skip::Removed));
    assert_eq!(f.links(&s, sample_only).0.decision, None);
    let mut f = Fake::new();
    f.mem.insert(NODE, IDX + 1);
    let (o, n) = f.links(&s, with_all);
    assert_eq!((o.sample, n), (Sample::Invalid, 1));
    assert_eq!(o.decision.unwrap().skip, Some(Skip::NotFound));
    let mut f = Fake::new();
    f.unreadable.push(RECS + IDX * 0x5c + 0x54);
    let (o, _) = f.links(&s, with_all);
    assert_eq!(o.sample, Sample::Invalid);
    assert_eq!(o.decision.unwrap().skip, Some(Skip::TripUnreadable));
    // A formula mismatch keeps the horizon but the sample is taken.
    let mut f = Fake::new();
    let a = AGENT + 0x164;
    let h = f.read(a) + 1;
    f.mem.insert(a, h);
    let (o, _) = f.links(&s, with_all);
    assert_eq!(o.sample, want_sample);
    assert_eq!(o.decision.unwrap().skip, Some(Skip::Formula));
    // Off entirely: nothing, no find.
    let (o, n) = Fake::new().links(
        &s,
        Mode {
            links_sample_only: true,
            ..Mode::default()
        },
    );
    assert_eq!((o.decision, o.sample, n), (None, Sample::Off, 0));
}

fn rewrite_ok(x: &Inputs, hr: f32) -> (u32, f32) {
    let (n, r) = rewrite(x, hr, 0.0).unwrap();
    (n.to_bits(), r)
}

#[test]
fn sample_classification_q16_and_validity() {
    let ok = |idx, v, vmax, flags, target| match classify_sample(idx, v, vmax, flags, target) {
        Sample::Valid(g) => g,
        o => panic!("{o:?}"),
    };
    let g = ok(77, 20.0, 30.0, 0, 30.0);
    assert_eq!(
        g,
        GroupSample {
            group: 5,
            v_mm: 20_000,
            q16: 43_691,
            flags: 0,
            below: false
        }
    );
    // below: free, target finite and < 0.98·vmax (29.4).
    assert!(ok(1, 20.0, 30.0, 0, 29.0).below);
    assert!(!ok(1, 20.0, 30.0, 0, 29.5).below);
    assert!(!ok(1, 20.0, 30.0, 0, f32::NAN).below);
    assert!(!ok(1, 20.0, 30.0, 0, f32::NEG_INFINITY).below);
    for fl in [0x1u32, 0x4, 0x10, 0x20, 0x40, 0x80, 0x100] {
        assert!(!is_free(fl), "{fl:#x}");
        assert!(!ok(1, 20.0, 30.0, fl, 0.0).below, "not free: never below");
    }
    // Bits outside 0x1F5 keep a car free (bit 1, bit 3, bit 9, bit 10…).
    for fl in [0x2u32, 0x8, 0x200, 0x400, 0x8000_0000, !0x1F5] {
        assert!(is_free(fl), "{fl:#x}");
    }
    assert_eq!(FLAG_NOT_FREE, 0x1F5);
    // Validity.
    for (v, vmax) in [
        (f32::NAN, 30.0f32),
        (f32::INFINITY, 30.0),
        (-0.001, 30.0),
        (20.0, 0.0),
        (20.0, -1.0),
        (20.0, f32::NAN),
        (20.0, f32::INFINITY),
    ] {
        assert_eq!(
            classify_sample(0, v, vmax, 0, 0.0),
            Sample::Invalid,
            "{v} {vmax}"
        );
    }
    assert_eq!(ok(0, 0.0, 30.0, 0, 0.0).q16, 0, "v = 0 is a valid sample");
    // q16: rounding, the cap at 4, huge ratios.
    assert_eq!(q16(30.0, 30.0), 65_536);
    assert_eq!(q16(15.0, 30.0), 32_768);
    assert_eq!(q16(1.0, 3.0), 21_845); // 21845.33
    assert_eq!(q16(2.0, 3.0), 43_691); // 43690.67
    assert_eq!(q16(0.5, 65_536.0), 1, "half up");
    assert_eq!(q16(120.0, 30.0), 262_144);
    assert_eq!(q16(1_000.0, 30.0), 262_144, "capped at 4");
    assert_eq!(q16(1.0e30, 1.0e-30), 262_144, "an infinite ratio is capped");
    assert_eq!(q16(0.0, 30.0), 0);
    // The group is the low three bits.
    for idx in [0u32, 7, 8, 13, 16_383] {
        assert_eq!(ok(idx, 1.0, 2.0, 0, 0.0).group, (idx % 8) as usize);
    }
}

#[test]
fn group_cells_carry_fold_delta_and_lines() {
    use GroupCell as C;
    use GroupTotal as T;
    let c = GroupCells::new();
    let st = GroupStats::new();
    let smp = |group, v_mm, q16, flags, below| {
        Sample::Valid(GroupSample {
            group,
            v_mm,
            q16,
            flags,
            below,
        })
    };
    c.record(&Sample::Off);
    c.record(&Sample::Invalid);
    c.record(&Sample::Invalid);
    c.record(&smp(3, 20_000, 43_691, 0, true));
    c.record(&smp(3, 10_000, 30_000, 0x1 | 0x4, false));
    c.record(&smp(3, 0, 0, 0x10 | 0x20, false));
    c.record(&smp(6, 5, 7, 0x100, false));
    assert_eq!(c.get(3, C::N), 3);
    assert_eq!(c.get(3, C::VMmLo), 30_000);
    assert_eq!(c.get(3, C::QLo), 73_691);
    assert_eq!((c.get(3, C::Free), c.get(3, C::QFreeLo)), (1, 43_691));
    assert_eq!(
        (
            c.get(3, C::Stop),
            c.get(3, C::Lead),
            c.get(3, C::Line),
            c.get(3, C::Wait),
            c.get(3, C::Below)
        ),
        (1, 1, 1, 1, 1)
    );
    assert_eq!(
        (c.get(6, C::N), c.get(6, C::Wait), c.get(6, C::Free)),
        (1, 1, 0)
    );
    let f = c.take();
    assert_eq!(f.invalid, 2);
    assert_eq!(c.get(3, C::N), 0, "taken");
    st.fold(&f);
    let a = st.snapshot();
    assert_eq!((a.frames, a.invalid), (1, 2));
    assert_eq!(a.n(3, T::N), 3);
    assert_eq!(a.n(3, T::VMm), 30_000);
    assert_eq!(a.n(3, T::Q), 73_691);
    assert_eq!(a.n(3, T::QFree), 43_691);
    assert_eq!(a.n(6, T::Wait), 1);
    assert_eq!(a.n(0, T::N), 0);
    // The carries across 2^32, each sum on its own.
    c.cells[2][C::VMmLo as usize].store(u32::MAX - 100, Ordering::Relaxed);
    c.cells[2][C::QLo as usize].store(u32::MAX - 10, Ordering::Relaxed);
    c.cells[2][C::QFreeLo as usize].store(u32::MAX, Ordering::Relaxed);
    c.record(&smp(2, 20_000, 65_536, 0, false));
    assert_eq!((c.get(2, C::VMmHi), c.get(2, C::VMmLo)), (1, 19_899));
    assert_eq!((c.get(2, C::QHi), c.get(2, C::QLo)), (1, 65_525));
    assert_eq!((c.get(2, C::QFreeHi), c.get(2, C::QFreeLo)), (1, 65_535));
    // No carry without a wrap.
    c.record(&smp(2, 1, 1, 0x1, false));
    assert_eq!(
        (c.get(2, C::VMmHi), c.get(2, C::QHi), c.get(2, C::QFreeHi)),
        (1, 1, 1)
    );
    let f = c.take();
    let t = group_totals(&f.cells[2]);
    assert_eq!(t[T::VMm as usize], u64::from(u32::MAX) - 100 + 20_001);
    assert_eq!(t[T::Q as usize], u64::from(u32::MAX) - 10 + 65_537);
    assert_eq!(t[T::QFree as usize], u64::from(u32::MAX) + 65_536);
    assert_eq!(t[T::N as usize], 2);
    st.fold(&f);
    let b = st.snapshot();
    let d = b.delta(&a);
    assert_eq!(d.frames, 1);
    assert_eq!(d.invalid, 0);
    assert_eq!(d.n(2, T::VMm), (1u64 << 32) + 19_900);
    assert_eq!(d.n(3, T::N), 0);
    // The lines.
    let mut w = b;
    w.links_calls = 12;
    w.x87 = 1;
    assert_eq!(
        GroupLine { g: 3, s: &w }.to_string(),
        "g=3 n=3 v_mm=30000 q=73691 n_free=1 q_free=43691 stop=1 lead=1 line=1 wait=1 below=1"
    );
    assert_eq!(
        GroupSummary {
            s: &w,
            mode: Mode {
                groups: true,
                sample: true,
                links_sample_only: true
            }
        }
        .to_string(),
        "frames=2 invalid=2 links_calls=12 x87=1 refreshes=0 gate=on sampler=sample-only"
    );
    assert!(
        GroupSummary {
            s: &w,
            mode: Mode::default()
        }
        .to_string()
        .ends_with("gate=off sampler=with-all")
    );
    let big = GroupSnapshot {
        g: [[u64::MAX; GROUP_TOTALS]; GROUPS],
        invalid: u64::MAX,
        frames: u64::MAX,
        links_calls: u64::MAX,
        x87: u64::MAX,
        refreshes: u64::MAX,
    };
    for g in 0..GROUPS {
        assert!(GroupLine { g, s: &big }.to_string().len() < 400);
    }
    st.reset();
    assert_eq!(st.snapshot(), GroupSnapshot::default());
    // The reader line prints the new cell.
    let hc = HorizonCells::new();
    record(&hc, &Decision::skip(Skip::Group));
    let hs = HorizonStats::new();
    hs.fold(&hc.take());
    let line = HorizonReport {
        reader: Reader::Curve,
        s: &hs.snapshot(),
        cfg: factor(0.5),
    }
    .to_string();
    assert!(
        line.contains("below min v 0, not in group 1; swapped 0"),
        "{line}"
    );
}

#[test]
fn env_groups_and_sampler() {
    let env = |pairs: &[(&str, &str)]| {
        let pairs: Vec<(String, String)> = pairs
            .iter()
            .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
            .collect();
        HorizonConfig::from_env(move |k| pairs.iter().find(|(n, _)| n == k).map(|(_, v)| v.clone()))
    };
    // Defaults off; off keeps today's text.
    let c = env(&[(HORIZON_FACTOR_ENV, "0.5")]).unwrap();
    assert!(!c.groups && !c.group_speed);
    assert!(!c.to_string().contains("group"));
    const { assert!(!HorizonConfig::OFF.groups && !HorizonConfig::OFF.group_speed) };
    let c = env(&[
        (HORIZON_FACTOR_ENV, "0.5"),
        (HORIZON_GROUPS_ENV, "0"),
        (GROUP_SPEED_ENV, " 0 "),
    ])
    .unwrap();
    assert!(!c.groups && !c.group_speed);
    let c = env(&[
        (HORIZON_STEP_ENV, "0.0125"),
        (HORIZON_GROUPS_ENV, "1"),
        (GROUP_SPEED_ENV, "1"),
    ])
    .unwrap();
    assert!(c.groups && c.group_speed);
    let t = c.to_string();
    assert!(t.contains("; groups on (g = transIdx & 7; curve: bit 0; stopline: bit 1; all: bit 0; bit 2 = replicate)"), "{t}");
    assert!(
        t.ends_with("; group speed sampler on (links site 0x735ecc)"),
        "{t}"
    );
    // The sampler without groups, with any reader set.
    let c = env(&[
        (HORIZON_FACTOR_ENV, "1"),
        (HORIZON_READERS_ENV, "all"),
        (GROUP_SPEED_ENV, "1"),
    ])
    .unwrap();
    assert!(!c.groups && c.group_speed && c.readers == 1);
    for bad in [
        &[(HORIZON_GROUPS_ENV, "1")][..],
        &[(HORIZON_GROUPS_ENV, "0")],
        &[(GROUP_SPEED_ENV, "1")],
        &[(GROUP_SPEED_ENV, "0")],
        &[(HORIZON_FACTOR_ENV, "0.5"), (HORIZON_GROUPS_ENV, "2")],
        &[(HORIZON_FACTOR_ENV, "0.5"), (HORIZON_GROUPS_ENV, "on")],
        &[(HORIZON_FACTOR_ENV, "0.5"), (HORIZON_GROUPS_ENV, "")],
        &[(HORIZON_FACTOR_ENV, "0.5"), (HORIZON_GROUPS_ENV, "true")],
        &[(HORIZON_FACTOR_ENV, "0.5"), (GROUP_SPEED_ENV, "yes")],
        &[(HORIZON_FACTOR_ENV, "0.5"), (GROUP_SPEED_ENV, "-1")],
        &[(HORIZON_FACTOR_ENV, "0.5"), (GROUP_SPEED_ENV, "01")],
    ] {
        let e = env(bad).unwrap_err();
        assert!(
            e.var == HORIZON_GROUPS_ENV || e.var == GROUP_SPEED_ENV,
            "{bad:?}: {e}"
        );
    }
    assert_eq!(parse_switch(" 1"), Some(true));
    assert_eq!(parse_switch("0 "), Some(false));
}

#[test]
fn the_mode_word_round_trips() {
    let st = HorizonState::new();
    assert_eq!(st.mode(), Mode::default(), "off = today's behaviour");
    for bits in 0..8u32 {
        let m = Mode {
            groups: bits & 1 != 0,
            sample: bits & 2 != 0,
            links_sample_only: bits & 4 != 0,
        };
        st.set_mode(m);
        assert_eq!(st.mode(), m);
    }
}

/// The window over the fake's trip records: `(window, refreshes)` per
/// lookup through a counting `refreshed`.
fn win_vmax(w: &TripWindow, f: &Fake, idx: u32, limit_cap: u32) -> (Option<u32>, u32) {
    let n = core::cell::Cell::new(0u32);
    let v = w.vmax(
        &|a| f.read(a),
        &|a| f.checked(a),
        &|a, cap| if a == RECS { limit_cap.min(cap) } else { 0 },
        VEH,
        idx,
        &|| n.set(n.get() + 1),
    );
    (v, n.get())
}

#[test]
fn the_trip_window_refreshes_once_and_reads_raw() {
    let vmax = cruiser().vmax.to_bits();
    let w = TripWindow::new();
    let f = Fake::new();
    // Room for exactly the records 0..=IDX.
    let lim = (IDX + 1) * 0x5c;
    // First use: one refresh, then raw hits without refresh.
    assert_eq!(win_vmax(&w, &f, IDX, lim), (Some(vmax), 1));
    assert_eq!(win_vmax(&w, &f, IDX, lim), (Some(vmax), 0));
    assert_eq!(w.peek(), (1, RECS, lim));
    // The bound: the last word of record IDX ends exactly at `lim` (just
    // inside); record IDX + 1 is just outside: kept, no refresh.
    assert_eq!(win_vmax(&w, &f, IDX + 1, lim), (None, 0));
    let w2 = TripWindow::new();
    assert_eq!(
        win_vmax(&w2, &f, IDX, IDX * 0x5c + 0x54 + 3),
        (None, 1),
        "one byte short"
    );
    assert_eq!(
        win_vmax(&w2, &f, IDX, IDX * 0x5c + 0x54 + 3),
        (None, 0),
        "no second refresh for the same words"
    );
    // A changed base word: one refresh to the new array.
    let mut g = Fake::new();
    const RECS2: u32 = 0x0700_0000;
    g.mem.insert(TRIPS + 0x14, RECS2);
    g.mem.insert(RECS2 + IDX * 0x5c + 0x54, 7.0f32.to_bits());
    let n = core::cell::Cell::new(0u32);
    let v = w.vmax(
        &|a| g.read(a),
        &|a| g.checked(a),
        &|a, cap| if a == RECS2 { cap } else { 0 },
        VEH,
        IDX,
        &|| n.set(n.get() + 1),
    );
    assert_eq!((v, n.get()), (Some(7.0f32.to_bits()), 1));
    assert_eq!(w.peek(), (1, RECS2, WINDOW_CAP), "capped");
    // A changed owner word: one refresh.
    let mut h = Fake::new();
    const TRIPS2: u32 = 0x0800_0000;
    h.mem.insert(VEH + 0xc, TRIPS2);
    h.mem.insert(TRIPS2 + 0x14, RECS);
    assert_eq!(win_vmax(&w, &h, IDX, lim), (Some(vmax), 1));
    assert_eq!(win_vmax(&w, &h, IDX, lim), (Some(vmax), 0));
    // Another veh: refresh.
    let n = core::cell::Cell::new(0u32);
    let _ = w.vmax(
        &|a| h.read(a),
        &|a| h.checked(a),
        &|_, cap| cap,
        VEH + 0x1000,
        IDX,
        &|| n.set(n.get() + 1),
    );
    assert_eq!(n.get(), 1);
    // Invalidation (each frame begin): one refresh again.
    w.invalidate();
    assert_eq!(w.peek().0, 0);
    assert_eq!(win_vmax(&w, &f, IDX, lim), (Some(vmax), 1));
    // Failed refreshes: the owner word unreadable through the fail-closed
    // reader, a null base, nothing readable. Each keeps the car (None),
    // refreshes once and not again for the same owner word.
    for (what, m) in [
        (
            "owner unreadable",
            (|f: &mut Fake| f.unreadable.push(VEH + 0xc)) as fn(&mut Fake),
        ),
        ("base unreadable", |f| f.unreadable.push(TRIPS + 0x14)),
        ("base null", |f| {
            f.mem.insert(TRIPS + 0x14, 0);
        }),
        ("owner null", |f| {
            f.mem.insert(VEH + 0xc, 0);
        }),
    ] {
        let mut f = Fake::new();
        m(&mut f);
        let w = TripWindow::new();
        assert_eq!(win_vmax(&w, &f, IDX, lim), (None, 1), "{what}");
        assert_eq!(win_vmax(&w, &f, IDX, lim), (None, 0), "{what}: no storm");
        assert_eq!(w.peek().0, 2, "{what}: failed");
    }
    let w = TripWindow::new();
    assert_eq!(win_vmax(&w, &f, IDX, 0), (None, 1), "nothing readable");
    assert_eq!(win_vmax(&w, &f, 0, 0x5c), (None, 0));
    // The window agrees with the fail-closed reference.
    let w = TripWindow::new();
    assert_eq!(
        win_vmax(&w, &f, IDX, lim).0,
        trip_vmax(&|a| f.checked(a), VEH, IDX)
    );
}

#[test]
fn a_failed_window_keeps_the_horizon_and_counts_trip_record() {
    let f = Fake::new();
    let w = TripWindow::new();
    let refreshes = HorizonCells::new();
    let trip = |v: u32, i: u32| {
        w.vmax(&|a| f.read(a), &|a| f.checked(a), &|_, _| 0, v, i, &|| {
            refreshes.bump(HorizonCell::Refresh)
        })
    };
    let c = HorizonCells::new();
    for r in Reader::ALL {
        let d = evaluate_gated(
            &|a| f.read(a),
            &trip,
            &|m, k| f.find(m, k),
            VEH,
            ENTRY,
            from_for(r),
            r,
            &factor(0.5),
            false,
        );
        assert_eq!(d.skip, Some(Skip::TripUnreadable), "{r:?}");
        record(&c, &d);
    }
    assert_eq!(c.get(HorizonCell::TripUnreadable), 4);
    assert_eq!(
        refreshes.get(HorizonCell::Refresh),
        1,
        "one refresh, then misses"
    );
    // With a readable array the same calls rewrite, through raw reads.
    let w = TripWindow::new();
    let trip = |v: u32, i: u32| {
        w.vmax(
            &|a| f.read(a),
            &|a| f.checked(a),
            &|_, cap| cap,
            v,
            i,
            &|| {},
        )
    };
    for r in Reader::ALL {
        let d = evaluate_gated(
            &|a| f.read(a),
            &trip,
            &|m, k| f.find(m, k),
            VEH,
            ENTRY,
            from_for(r),
            r,
            &factor(0.5),
            false,
        );
        assert_eq!(
            d,
            f.eval(from_for(r), r, &factor(0.5)),
            "{r:?}: as the reference"
        );
    }
}

// ---------------------------------------------------------------------------
// §36.26 the lean bodies, old against new, and the stub setting.

/// Special values for every input field.
const SPECIALS: [f32; 22] = [
    0.0,
    -0.0,
    1.0e-45, // the smallest denormal
    -1.0e-45,
    1.0e-39, // a denormal
    1.0e-30,
    0.0125,
    0.05,
    0.1,
    1.0,
    20.0,
    -3.0,
    999_999.94,
    1.0e6,
    1.000_000_1e6, // the next f32 above 1e6
    -1.0e6,
    2.0e6,
    f32::MAX,
    f32::MIN_POSITIVE,
    f32::INFINITY,
    f32::NEG_INFINITY,
    f32::NAN,
];

/// A small deterministic generator (xorshift32).
struct Rng(u32);

impl Rng {
    fn next(&mut self) -> u32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.0 = x;
        x
    }

    fn pick<T: Copy>(&mut self, v: &[T]) -> T {
        v[self.next() as usize % v.len()]
    }

    /// A plausible value in `[lo, hi)`.
    fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * (self.next() >> 8) as f32 / (1u32 << 24) as f32
    }
}

/// `rewrite` and `lean::rewrite_lean` agree: the same outcome cell, and for
/// a rewrite the same `H'` and `H − H'` bits.
fn same_rewrite(x: &Inputs, hr: f32, min_v: f32) {
    let new = lean::rewrite_lean(x, hr, min_v);
    match rewrite(x, hr, min_v) {
        Ok((n, r)) => {
            assert_eq!(new.cell, HorizonCell::Rewritten, "{x:?} {hr} {min_v}");
            assert_eq!(new.new.to_bits(), n.to_bits(), "{x:?} {hr} {min_v}");
            assert_eq!(new.reduction.to_bits(), r.to_bits(), "{x:?} {hr} {min_v}");
            // The two checks the lean form drops hold on every rewrite.
            assert!(n.is_finite() && n <= x.horizon);
        }
        Err(s) => assert_eq!(new.cell, skip_cell(s), "{x:?} {hr} {min_v}"),
    }
}

#[test]
fn lean_rewrite_is_the_rewrite_bit_for_bit() {
    let mut n = 0u32;
    // The listing grid (11,340 cars), each with its game H, several h_r
    // and speed thresholds, and H one ulp off.
    for h in [0.001f32, 0.0125, 0.025, 1.0 / 60.0, 0.05, 0.0667, 0.1] {
        for v in [0.0f32, 0.3, 1.0, 5.0, 13.9, 20.0, 29.9, 45.0, 101.7] {
            for accel in [0.0f32, 0.5, 2.0, 6.3] {
                for vmax in [0.5f32, 10.0, 30.0, 60.0, 250.0] {
                    for inv in [0.05f32, 0.2, 0.333_333_34] {
                        for (g, l) in [(3.0f32, 4.5f32), (3.0, 12.25), (2.5, 0.0)] {
                            let mut x = Inputs {
                                h,
                                horizon: 0.0,
                                v,
                                accel,
                                vmax,
                                inv_decel: inv,
                                g,
                                length: l,
                            };
                            x.horizon = game_horizon(&x, h);
                            for hr in [h, 0.999 * h, 0.5 * h, 0.25 * h, 0.05 * h] {
                                for min_v in [0.0f32, 13.9, 1e6] {
                                    same_rewrite(&x, hr, min_v);
                                    n += 1;
                                }
                            }
                            let mut y = x;
                            y.horizon = f32::from_bits(x.horizon.to_bits() + 1);
                            same_rewrite(&y, 0.5 * h, 0.0);
                        }
                    }
                }
            }
        }
    }
    assert_eq!(n, 11_340 * 15);
    // Every guard case of `every_guard_keeps_the_horizon`, every bad h_r,
    // a negative step term (accel -5 at v = 0) and our own value.
    let x = cruiser();
    for hr in [
        0.0f32,
        -0.0,
        -0.01,
        1.0e-45,
        0.0501,
        0.05,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ] {
        same_rewrite(&x, hr, 0.0);
    }
    let mut y = x;
    y.v = 0.0;
    y.accel = -5.0;
    y.horizon = game_horizon(&y, y.h);
    same_rewrite(&y, 0.025, 0.0);
    assert_eq!(lean::rewrite_lean(&y, 0.025, 0.0).cell, HorizonCell::Guard);
    let (once, _) = rewrite(&x, 0.025, 0.0).unwrap();
    let mut y = x;
    y.horizon = once;
    same_rewrite(&y, 0.025, 0.0);
    // Each field through every special value, with the game H recomputed
    // (where finite) and as stored.
    for field in 0..8 {
        for sv in SPECIALS {
            let mut y = x;
            match field {
                0 => y.h = sv,
                1 => y.horizon = sv,
                2 => y.v = sv,
                3 => y.accel = sv,
                4 => y.vmax = sv,
                5 => y.inv_decel = sv,
                6 => y.g = sv,
                _ => y.length = sv,
            }
            for hr in [0.025f32, y.h, 0.5 * y.h, f32::NAN] {
                same_rewrite(&y, hr, 0.0);
                let mut z = y;
                if field != 1 {
                    z.horizon = game_horizon(&z, z.h);
                    same_rewrite(&z, hr, 0.0);
                    same_rewrite(&z, hr, 20.0);
                }
            }
        }
    }
    // Random cars: plausible values, sometimes a special one, H the game's
    // value or not, h_r from the rules or arbitrary.
    let mut rng = Rng(0x2545_F491);
    let mut swapped = 0u32;
    for _ in 0..200_000 {
        let f = |lo: f32, hi: f32, r: &mut Rng| {
            if r.next().is_multiple_of(16) {
                r.pick(&SPECIALS)
            } else {
                r.range(lo, hi)
            }
        };
        let mut z = Inputs {
            h: f(0.0, 0.12, &mut rng),
            horizon: 0.0,
            v: f(-1.0, 900.0, &mut rng),
            accel: f(-20.0, 20.0, &mut rng),
            vmax: f(-1.0, 900.0, &mut rng),
            inv_decel: f(0.0, 0.5, &mut rng),
            g: f(-1.0, 10.0, &mut rng),
            length: f(0.0, 20.0, &mut rng),
        };
        z.horizon = match rng.next() % 8 {
            0 => f(0.0, 1e4, &mut rng),
            1 => f32::from_bits(game_horizon(&z, z.h).to_bits() ^ 1),
            _ => game_horizon(&z, z.h),
        };
        let hr = match rng.next() % 6 {
            0 => f(0.0, 0.12, &mut rng),
            1 => z.h,
            _ => rng.range(0.01, 1.0) * z.h,
        };
        let min_v = if rng.next().is_multiple_of(4) {
            rng.range(0.0, 900.0)
        } else {
            0.0
        };
        same_rewrite(&z, hr, min_v);
        if lean::rewrite_lean(&z, hr, min_v).cell == HorizonCell::Rewritten {
            swapped += 1;
        }
    }
    assert!(
        swapped > 50_000,
        "the random cars reach the rewrite: {swapped}"
    );
}

#[test]
fn lean_integer_checks_are_the_float_and_pointer_checks() {
    let float_ok = |x: f32| x.is_finite() && x.abs() <= MAX_FIELD;
    let mut bits: Vec<u32> = Vec::new();
    // Every 65,537th pattern over the whole 32-bit space, and ±64 around
    // every boundary.
    let mut b = 0u64;
    while b <= u64::from(u32::MAX) {
        bits.push(b as u32);
        b += 65_537;
    }
    for edge in [
        0u32,
        0x8000_0000,
        lean::FIELD_MAX_BITS,
        lean::FIELD_MAX_BITS | 0x8000_0000,
        0x7F80_0000,
        0xFF80_0000,
        0x7FC0_0000,
        0xFFFF_FFFF,
        0x7FFF_FFFF,
        MIN_PTR,
        MAX_PTR,
        MIN_PTR + 0x4000_0000,
    ] {
        for d in 0..=128u32 {
            bits.push(edge.wrapping_add(d).wrapping_sub(64));
        }
    }
    for &x in &bits {
        let f = f32::from_bits(x);
        assert_eq!(lean::field_ok(f), float_ok(f), "{x:#x}");
        assert_eq!(lean::ptr_ok_lean(x), ptr_ok(x), "{x:#x}");
    }
    assert_eq!(lean::FIELD_MAX_BITS, MAX_FIELD.to_bits());
    // `fields_ok` = every field's guard (the eight positions).
    let x = cruiser();
    assert!(lean::fields_ok(&x));
    for i in 0..8 {
        for sv in SPECIALS {
            let mut a = [
                x.h,
                x.horizon,
                x.v,
                x.accel,
                x.vmax,
                x.inv_decel,
                x.g,
                x.length,
            ];
            a[i] = sv;
            let y = Inputs {
                h: a[0],
                horizon: a[1],
                v: a[2],
                accel: a[3],
                vmax: a[4],
                inv_decel: a[5],
                g: a[6],
                length: a[7],
            };
            assert_eq!(
                lean::fields_ok(&y),
                a.iter().all(|v| float_ok(*v)),
                "{i} {sv}"
            );
        }
    }
}

#[test]
fn lean_reference_steps_counters_and_mm_are_the_reference() {
    // h_r: the live words against `Settings::h_for`, every rule and floor.
    let st = HorizonState::new();
    let hs = [
        0.05f32,
        0.1,
        0.0167,
        0.001,
        0.0,
        -0.0,
        1.0e-40,
        0.2,
        -0.05,
        f32::NAN,
        f32::INFINITY,
    ];
    let mut rules = Vec::new();
    for f in [0.05f32, 0.25, 0.5, 0.75, 1.0] {
        rules.push(RefStep::Factor(f));
    }
    for s in [1.0e-4f32, 0.01, 0.0125, 0.05, 0.1] {
        rules.push(RefStep::Step(s));
    }
    for rule in rules {
        for stop_min in [0.0f32, 0.25, 0.5, 1.0] {
            let s = Settings {
                rule,
                stop_min,
                min_v: 0.0,
            };
            st.set_settings(&s);
            assert_eq!(st.settings(), s);
            for h in hs {
                assert_eq!(
                    lean::h_curve(&st, h).to_bits(),
                    s.h_for(Reader::Curve, h).to_bits(),
                    "{s:?} {h}"
                );
                for r in [Reader::Stopline, Reader::StoplineBox] {
                    assert_eq!(
                        lean::h_stopline(&st, h).to_bits(),
                        s.h_for(r, h).to_bits(),
                        "{s:?} {h}"
                    );
                }
            }
        }
    }
    // to_mm: every 4,099th non-negative pattern, ±0, and ±4096 ulps around
    // the 31-bit edge (x·1000 + 0.5 = 2^31) and the 32-bit saturation.
    let mut xs: Vec<f32> = vec![0.0, -0.0, f32::INFINITY, f32::MAX];
    let mut b = 0u32;
    while b < 0x7F80_0000 {
        xs.push(f32::from_bits(b));
        b += 4_099;
    }
    for edge in [2_147_483.6f32, 4_294_967.0, 1.0e-3, 5.0e-4] {
        for d in 0..=8_192u32 {
            xs.push(f32::from_bits((edge.to_bits() + d).wrapping_sub(4_096)));
        }
    }
    for x in xs {
        assert_eq!(lean::to_mm_lean(x), to_mm(x), "{x} ({:#x})", x.to_bits());
    }
    // record_swap = record_rewritten, carry and maximum included.
    let a = HorizonCells::new();
    let b = HorizonCells::new();
    for c in [&a, &b] {
        c.cells[HorizonCell::ReducedMmLo as usize].store(u32::MAX - 1_000, Ordering::Relaxed);
    }
    for red in [
        0.5f32,
        0.0,
        -0.0,
        1.0e-40,
        0.000_49,
        3.25,
        2.0,
        9.0e9,
        f32::INFINITY,
        1.0,
    ] {
        record_rewritten(&a, red);
        lean::record_swap(&b, red);
        assert_eq!(a.take(), b.take(), "{red}");
        for c in [&a, &b] {
            c.cells[HorizonCell::ReducedMmLo as usize].store(u32::MAX - 1_000, Ordering::Relaxed);
            c.cells[HorizonCell::MaxReduction as usize].store(2.5f32.to_bits(), Ordering::Relaxed);
        }
    }
}

/// One call old (`evaluate_gated` + `record` + the full stub's `Calls0`)
/// against new (`lean::curve` / `lean::stopline`) on the fake: the same
/// cells, the same swap, the same number of finds and trip reads.
fn same_lean(f: &Fake, r: Reader, s: &Settings, groups: bool, agent: u32, what: &str) {
    let st = HorizonState::new();
    st.set_settings(s);
    st.set_mode(Mode {
        groups,
        ..Mode::default()
    });
    let finds = core::cell::Cell::new(0u32);
    let trips = core::cell::Cell::new(0u32);
    let find = |m: u32, k: u32| {
        finds.set(finds.get() + 1);
        f.find(m, k)
    };
    let trip = |v: u32, i: u32| {
        trips.set(trips.get() + 1);
        trip_vmax(&|a| f.checked(a), v, i)
    };
    let read = |a: u32| f.read(a);
    let old = HorizonCells::new();
    old.bump(HorizonCell::Calls0);
    let from = if r == Reader::Curve {
        AgentFrom::Arg(agent)
    } else {
        AgentFrom::Find
    };
    let d = evaluate_gated(&read, &trip, &find, VEH, ENTRY, from, r, s, groups);
    record(&old, &d);
    let n_old = (finds.get(), trips.get());
    finds.set(0);
    trips.set(0);
    let new = HorizonCells::new();
    let sw = if r == Reader::Curve {
        lean::curve(&read, &trip, &st, &new, VEH, ENTRY, agent)
    } else {
        lean::stopline(&read, &trip, &find, &st, &new, VEH, ENTRY)
    };
    assert_eq!(
        new.take(),
        old.take(),
        "{what}: {r:?} groups {groups}: cells"
    );
    assert_eq!(
        (finds.get(), trips.get()),
        n_old,
        "{what}: {r:?}: side effects"
    );
    let want = if d.skip.is_none() {
        lean::Swap {
            swapped: true,
            target: d.target,
            new_bits: d.new_bits,
            old_bits: d.old_bits,
        }
    } else {
        lean::Swap::NONE
    };
    assert_eq!(sw, want, "{what}: {r:?} groups {groups}: swap");
}

#[test]
fn lean_bodies_are_evaluate_gated_bit_for_bit() {
    type Case = (&'static str, fn(&mut Fake));
    let cases: [Case; 18] = [
        ("cruiser", |_| {}),
        ("removed", |f| {
            f.mem.insert(ENTRY + 0x10, 0xFFFF_FFFF);
        }),
        ("removed -2", |f| {
            f.mem.insert(ENTRY + 0x10, 0x8000_0000);
        }),
        ("index", |f| {
            f.mem.insert(ENTRY + 0x10, 16_384);
        }),
        ("index max", |f| {
            f.mem.insert(ENTRY + 0x10, 0x7FFF_FFFF);
        }),
        ("not in the map", |f| {
            f.mem.insert(BUCKETS + 4 * (IDX % COUNT), 0);
        }),
        ("node key differs", |f| {
            f.mem.insert(NODE, IDX + 1);
        }),
        ("count 0", |f| {
            f.mem.insert(VEH + 0x1d8, 0);
        }),
        ("count huge", |f| {
            f.mem.insert(VEH + 0x1d8, (1 << 24) + 1);
        }),
        ("buckets null", |f| {
            f.mem.insert(VEH + 0x1d4, 0);
        }),
        ("buckets unaligned", |f| {
            f.mem.insert(VEH + 0x1d4, BUCKETS + 2);
        }),
        ("trip object unreadable", |f| f.unreadable.push(VEH + 0xc)),
        ("trip array null", |f| {
            f.mem.insert(TRIPS + 0x14, 0);
        }),
        ("vmax unreadable", |f| {
            f.unreadable.push(RECS + IDX * 0x5c + 0x54)
        }),
        ("vmax 0", |f| {
            f.mem.insert(RECS + IDX * 0x5c + 0x54, 0);
        }),
        ("H one ulp off", |f| {
            let a = AGENT + 0x164;
            let h = f.read(a) + 1;
            f.mem.insert(a, h);
        }),
        ("bit 4", |f| {
            f.mem.insert(AGENT + 0x40, 0x10);
        }),
        ("h nan", |f| {
            f.mem.insert(VEH + 0x29c, f32::NAN.to_bits());
        }),
    ];
    let settings = [
        factor(0.25),
        factor(1.0),
        factor(0.5),
        Settings {
            rule: RefStep::Step(0.0125),
            stop_min: 0.0,
            min_v: 0.0,
        },
        Settings {
            min_v: 25.0,
            ..factor(0.5)
        },
        Settings {
            rule: RefStep::Step(0.1),
            stop_min: 1.0,
            min_v: 20.0,
        },
    ];
    let mut n = 0u32;
    for (what, m) in cases {
        let mut f = Fake::new();
        m(&mut f);
        for s in &settings {
            for groups in [false, true] {
                for r in [Reader::Curve, Reader::Stopline, Reader::StoplineBox] {
                    same_lean(&f, r, s, groups, AGENT, what);
                    n += 1;
                }
                // The agent argument: not a pointer.
                for a in [0u32, AGENT + 1, AGENT + 2, 0xFFFF_0004, 0xFFFF_FFFC] {
                    same_lean(&f, Reader::Curve, s, groups, a, what);
                }
            }
        }
    }
    assert_eq!(n, 18 * 6 * 2 * 3);
    // The entry: not a pointer.
    for e in [0u32, 0x10, 0xFFFF_0000, ENTRY + 2] {
        let f = Fake::new();
        let st = HorizonState::new();
        st.set_settings(&factor(0.5));
        let c = HorizonCells::new();
        let trip = |v: u32, i: u32| trip_vmax(&|a| f.checked(a), v, i);
        let read = |a: u32| f.read(a);
        let s = lean::curve(&read, &trip, &st, &c, VEH, e, AGENT);
        assert_eq!(s, lean::Swap::NONE);
        let s = lean::stopline(&read, &trip, &|m, k| f.find(m, k), &st, &c, VEH, e);
        assert_eq!(s, lean::Swap::NONE);
        assert_eq!(c.get(HorizonCell::Abi), 2, "{e:#x}");
        assert_eq!(c.get(HorizonCell::Calls0), 2);
    }
    // Every group under three index bases, gate on and off (the §36.25
    // grid): the same decision, the gated-out cars without a find.
    for g in 0..8u32 {
        for base in [0u32, 8, 16_376] {
            let f = Fake::with_idx(base + g);
            for s in &settings[..3] {
                for groups in [false, true] {
                    for r in [Reader::Curve, Reader::Stopline, Reader::StoplineBox] {
                        same_lean(&f, r, s, groups, AGENT, "group grid");
                    }
                }
            }
        }
    }
    // A gated-out car not in the map: Group (no find); an applying one:
    // not found.
    let mut f = Fake::with_idx(5);
    f.mem.insert(NODE, 999);
    for r in [Reader::Curve, Reader::Stopline, Reader::StoplineBox] {
        same_lean(&f, r, &factor(0.5), true, AGENT, "idx 5 not in the map");
    }
}

#[test]
fn lean_trip_window_is_the_window() {
    // Two windows in lockstep: `vmax` on one, `vmax_lean` on the other,
    // through the scenarios of `the_trip_window_refreshes_once_and_reads_raw`.
    let lim = (IDX + 1) * 0x5c;
    let old = TripWindow::new();
    let new = TripWindow::new();
    let step = |f: &Fake, veh: u32, idx: u32, cap: u32, recs: u32| {
        let n_old = core::cell::Cell::new(0u32);
        let n_new = core::cell::Cell::new(0u32);
        let readable = |a: u32, c: u32| if a == recs { cap.min(c) } else { 0 };
        let a = old.vmax(
            &|x| f.read(x),
            &|x| f.checked(x),
            &readable,
            veh,
            idx,
            &|| n_old.set(n_old.get() + 1),
        );
        let b = new.vmax_lean(
            &|x| f.read(x),
            &|x| f.checked(x),
            &readable,
            veh,
            idx,
            &|| n_new.set(n_new.get() + 1),
        );
        assert_eq!((b, n_new.get()), (a, n_old.get()), "veh {veh:#x} idx {idx}");
        assert_eq!(new.peek(), old.peek());
        a
    };
    let f = Fake::new();
    let vmax = cruiser().vmax.to_bits();
    assert_eq!(step(&f, VEH, IDX, lim, RECS), Some(vmax));
    assert_eq!(step(&f, VEH, IDX, lim, RECS), Some(vmax));
    // Just inside, just outside, far outside, the largest index.
    for idx in [0u32, IDX, IDX + 1, 5_000, 16_383] {
        let _ = step(&f, VEH, idx, lim, RECS);
    }
    // One byte short, then no second refresh.
    for w in [&old, &new] {
        w.invalidate();
    }
    for _ in 0..2 {
        assert_eq!(step(&f, VEH, IDX, IDX * 0x5c + 0x54 + 3, RECS), None);
    }
    // The whole cap: every index, the last word at the cap.
    for w in [&old, &new] {
        w.invalidate();
    }
    for idx in [0u32, IDX, 16_383] {
        let _ = step(&f, VEH, idx, WINDOW_CAP, RECS);
    }
    // A changed base word, a changed owner word, another veh.
    let mut g = Fake::new();
    const RECS2: u32 = 0x0700_0000;
    g.mem.insert(TRIPS + 0x14, RECS2);
    g.mem.insert(RECS2 + IDX * 0x5c + 0x54, 7.0f32.to_bits());
    assert_eq!(step(&g, VEH, IDX, u32::MAX, RECS2), Some(7.0f32.to_bits()));
    let mut h = Fake::new();
    h.mem.insert(VEH + 0xc, 0x0800_0000);
    h.mem.insert(0x0800_0000 + 0x14, RECS);
    assert_eq!(step(&h, VEH, IDX, lim, RECS), Some(vmax));
    assert_eq!(step(&h, VEH, IDX, lim, RECS), Some(vmax));
    let _ = step(&h, VEH + 0x1000, IDX, lim, RECS);
    let _ = step(&h, VEH, IDX, lim, RECS);
    // Failed refreshes: no storm, the same state.
    for m in [
        (|f: &mut Fake| f.unreadable.push(VEH + 0xc)) as fn(&mut Fake),
        |f| f.unreadable.push(TRIPS + 0x14),
        |f| {
            f.mem.insert(TRIPS + 0x14, 0);
        },
        |f| {
            f.mem.insert(VEH + 0xc, 0);
        },
    ] {
        let mut f = Fake::new();
        m(&mut f);
        for w in [&old, &new] {
            w.invalidate();
        }
        assert_eq!(step(&f, VEH, IDX, lim, RECS), None);
        assert_eq!(step(&f, VEH, IDX, lim, RECS), None);
        // The good fake again: the same owner word after "base
        // unreadable" / "base null" (still failed, no refresh), a new one
        // after the other two (one refresh, a hit). Either way old = new.
        let _ = step(&Fake::new(), VEH, IDX, lim, RECS);
    }
    for w in [&old, &new] {
        w.invalidate();
    }
    assert_eq!(step(&f, VEH, IDX, 0, RECS), None, "nothing readable");
    assert_eq!(step(&f, VEH, 0, 0x5c, RECS), None);
}

#[test]
fn env_horizon_stub_set() {
    let env = |pairs: &[(&str, &str)]| {
        let pairs: Vec<(String, String)> = pairs
            .iter()
            .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
            .collect();
        HorizonConfig::from_env(move |k| pairs.iter().find(|(n, _)| n == k).map(|(_, v)| v.clone()))
    };
    // Default lean.
    let c = env(&[(HORIZON_FACTOR_ENV, "0.5")]).unwrap();
    assert_eq!(c.stub, StubSet::Lean);
    assert!(c.to_string().contains("; swap stubs lean"), "{c}");
    assert_eq!(HorizonConfig::OFF.stub, StubSet::Lean);
    assert_eq!(StubSet::default(), StubSet::Lean);
    for (v, want) in [
        ("lean", StubSet::Lean),
        (" LEAN ", StubSet::Lean),
        ("full", StubSet::Full),
        ("Full", StubSet::Full),
    ] {
        let c = env(&[(HORIZON_STEP_ENV, "0.0125"), (HORIZON_STUB_ENV, v)]).unwrap();
        assert_eq!(c.stub, want, "{v:?}");
        assert!(
            c.to_string()
                .contains(&format!("; swap stubs {}", want.name()))
        );
    }
    // With every reader set, `all` included (stage 1 ignores it).
    let c = env(&[
        (HORIZON_FACTOR_ENV, "1"),
        (HORIZON_READERS_ENV, "all"),
        (HORIZON_STUB_ENV, "full"),
    ])
    .unwrap();
    assert_eq!((c.readers, c.stub), (1, StubSet::Full));
    for bad in [
        &[(HORIZON_STUB_ENV, "lean")][..],
        &[(HORIZON_STUB_ENV, "full")],
        &[(HORIZON_STUB_ENV, "")],
        &[(HORIZON_FACTOR_ENV, "0.5"), (HORIZON_STUB_ENV, "")],
        &[(HORIZON_FACTOR_ENV, "0.5"), (HORIZON_STUB_ENV, "fast")],
        &[(HORIZON_FACTOR_ENV, "0.5"), (HORIZON_STUB_ENV, "lean,full")],
        &[(HORIZON_FACTOR_ENV, "0.5"), (HORIZON_STUB_ENV, "1")],
    ] {
        let e = env(bad).unwrap_err();
        assert_eq!(e.var, HORIZON_STUB_ENV, "{bad:?}: {e}");
    }
    assert_eq!(parse_stub("full"), Some(StubSet::Full));
    assert_eq!(parse_stub("lean "), Some(StubSet::Lean));
    assert_eq!(parse_stub("none"), None);
    assert_eq!(LIVENESS.len(), 5);
}

// ---------------------------------------------------------------------------
// §36.27 alternating blocks.

/// Counting accessors over a [`Fake`]: `(reads, finds, trips)`.
struct Counted<'a> {
    f: &'a Fake,
    reads: core::cell::Cell<u32>,
    finds: core::cell::Cell<u32>,
    trips: core::cell::Cell<u32>,
}

impl<'a> Counted<'a> {
    fn new(f: &'a Fake) -> Self {
        Self {
            f,
            reads: core::cell::Cell::new(0),
            finds: core::cell::Cell::new(0),
            trips: core::cell::Cell::new(0),
        }
    }
    fn read(&self, a: u32) -> u32 {
        self.reads.set(self.reads.get() + 1);
        self.f.read(a)
    }
    fn find(&self, m: u32, k: u32) -> [u32; 2] {
        self.finds.set(self.finds.get() + 1);
        self.f.find(m, k)
    }
    fn trip(&self, v: u32, i: u32) -> Option<u32> {
        self.trips.set(self.trips.get() + 1);
        trip_vmax(&|a| self.f.checked(a), v, i)
    }
    fn n(&self) -> (u32, u32, u32) {
        (self.reads.get(), self.finds.get(), self.trips.get())
    }
}

#[test]
fn alt_off_every_reader_keeps_the_horizon_and_reads_nothing() {
    let off_d = Decision {
        skip: Some(Skip::AltOff),
        ..Decision::default()
    };
    for s in [factor(0.25), factor(1.0)] {
        for groups in [false, true] {
            for idx in [IDX, IDX + 1, 6] {
                let f = Fake::with_idx(idx);
                for r in Reader::ALL {
                    // The full stubs' bodies (and stage 1): `evaluate_block`.
                    let c = Counted::new(&f);
                    let d = evaluate_block(
                        true,
                        &|a| c.read(a),
                        &|v, i| c.trip(v, i),
                        &|m, k| c.find(m, k),
                        VEH,
                        ENTRY,
                        from_for(r),
                        r,
                        &s,
                        groups,
                    );
                    assert_eq!(d, off_d, "{r:?} idx {idx}");
                    assert_eq!(c.n(), (0, 0, 0), "{r:?}: OFF reads nothing");
                    let cells = HorizonCells::new();
                    record(&cells, &d);
                    let mut want = [0u32; CELLS];
                    want[HorizonCell::AltOff as usize] = 1;
                    assert_eq!(cells.take(), want, "{r:?}: alt off only");
                    // ON: exactly `evaluate_gated`, with the same finds.
                    let c = Counted::new(&f);
                    let on = evaluate_block(
                        false,
                        &|a| c.read(a),
                        &|v, i| c.trip(v, i),
                        &|m, k| c.find(m, k),
                        VEH,
                        ENTRY,
                        from_for(r),
                        r,
                        &s,
                        groups,
                    );
                    let (today, finds) = f.gated(from_for(r), r, &s, groups);
                    assert_eq!(on, today, "{r:?} idx {idx}: ON = today");
                    assert_eq!(c.finds.get(), finds);
                }
                // The lean bodies.
                let st = HorizonState::new();
                st.set_settings(&s);
                st.set_mode(Mode {
                    groups,
                    ..Mode::default()
                });
                for stop in [false, true] {
                    for off in [true, false] {
                        let c = Counted::new(&f);
                        let cells = HorizonCells::new();
                        let trip = |v: u32, i: u32| c.trip(v, i);
                        let sw = if stop {
                            lean::stopline_block(
                                off,
                                &|a| c.read(a),
                                &trip,
                                &|m, k| c.find(m, k),
                                &st,
                                &cells,
                                VEH,
                                ENTRY,
                            )
                        } else {
                            lean::curve_block(
                                off,
                                &|a| c.read(a),
                                &trip,
                                &st,
                                &cells,
                                VEH,
                                ENTRY,
                                AGENT,
                            )
                        };
                        let got = cells.take();
                        if off {
                            assert_eq!(sw, lean::Swap::NONE);
                            assert_eq!(c.n(), (0, 0, 0), "lean OFF reads nothing");
                            let mut want = [0u32; CELLS];
                            want[HorizonCell::Calls0 as usize] = 1;
                            want[HorizonCell::AltOff as usize] = 1;
                            assert_eq!(got, want, "lean stop {stop}: Calls0 + alt off");
                        } else {
                            // ON: exactly the lean body of today.
                            let c2 = Counted::new(&f);
                            let cells2 = HorizonCells::new();
                            let trip2 = |v: u32, i: u32| c2.trip(v, i);
                            let today = if stop {
                                lean::stopline(
                                    &|a| c2.read(a),
                                    &trip2,
                                    &|m, k| c2.find(m, k),
                                    &st,
                                    &cells2,
                                    VEH,
                                    ENTRY,
                                )
                            } else {
                                lean::curve(
                                    &|a| c2.read(a),
                                    &trip2,
                                    &st,
                                    &cells2,
                                    VEH,
                                    ENTRY,
                                    AGENT,
                                )
                            };
                            assert_eq!(sw, today);
                            assert_eq!(got, cells2.take());
                            assert_eq!(c.n(), c2.n());
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn alt_off_at_the_links_site_samples_and_keeps_the_horizon() {
    let s = factor(0.25);
    let rewrite = Mode::default();
    let sample_only = Mode {
        sample: true,
        links_sample_only: true,
        ..Mode::default()
    };
    let with_all = Mode {
        sample: true,
        ..Mode::default()
    };
    let off_d = Some(Decision {
        skip: Some(Skip::AltOff),
        ..Decision::default()
    });
    let run = |f: &Fake, off: bool, m: Mode| {
        let c = Counted::new(f);
        let o = evaluate_links_block(
            off,
            &|a| c.read(a),
            &|v, i| c.trip(v, i),
            &|mp, k| c.find(mp, k),
            VEH,
            ENTRY,
            &s,
            m,
        );
        (o, c.n())
    };
    for idx in [IDX, 4, 6] {
        let mut f = Fake::with_idx(idx);
        f.mem.insert(AGENT + SAMPLE_TARGET, 25.0f32.to_bits());
        for groups in [false, true] {
            let g = |m: Mode| Mode { groups, ..m };
            // All, no sampler: alt off, nothing read.
            let (o, n) = run(&f, true, g(rewrite));
            assert_eq!((o.decision, o.sample, n), (off_d, Sample::Off, (0, 0, 0)));
            // With the sampler: the sample of a sample-only site, then alt
            // off; one find, one trip read.
            let (so, _) = f.links(&s, g(sample_only));
            let (o, n) = run(&f, true, g(with_all));
            assert_eq!(o.decision, off_d, "idx {idx} groups {groups}");
            assert_eq!(o.sample, so.sample);
            assert!(matches!(o.sample, Sample::Valid(x) if x.group == (idx & 7) as usize));
            assert_eq!((n.1, n.2), (1, 1));
            // Sample-only: no decision either way.
            let (o, n) = run(&f, true, g(sample_only));
            assert_eq!((o.decision, o.sample), (None, so.sample));
            assert_eq!((n.1, n.2), (1, 1));
            // ON: exactly `evaluate_links`.
            for m in [rewrite, sample_only, with_all] {
                let (o, n) = run(&f, false, g(m));
                let (today, finds) = f.links(&s, g(m));
                assert_eq!(o, today);
                assert_eq!(n.1, finds);
            }
        }
    }
    // A car the original dropped: Invalid in both phases.
    let mut f = Fake::new();
    f.mem.insert(ENTRY + 0x10, 0xFFFF_FFFF);
    let (o, _) = run(&f, true, with_all);
    assert_eq!((o.decision, o.sample), (off_d, Sample::Invalid));
}

#[test]
fn sampler_totals_by_phase_and_the_alt_lines() {
    assert!(core::ptr::eq(group_stats(false), &GROUP_STATS));
    assert!(core::ptr::eq(group_stats(true), &GROUP_STATS_OFF));
    // Frames folded by phase, as `live::frame_end` does: ON frames 0, 2,
    // OFF frame 1; one sample per frame into group 3 (v_mm 1000 · (i+1)).
    let cells = GroupCells::new();
    let stats = [GroupStats::new(), GroupStats::new()];
    for (i, off) in [false, true, false].into_iter().enumerate() {
        let v = 1000 * (i as u32 + 1);
        cells.record(&Sample::Valid(GroupSample {
            group: 3,
            v_mm: v,
            q16: 100,
            flags: if off { FLAG_LEAD } else { 0 },
            below: false,
        }));
        stats[usize::from(off)].fold(&cells.take());
    }
    let on = stats[0].snapshot();
    let off = stats[1].snapshot();
    assert_eq!((on.frames, off.frames), (2, 1));
    assert_eq!(on.n(3, GroupTotal::VMm), 4000);
    assert_eq!(off.n(3, GroupTotal::VMm), 2000);
    assert_eq!(
        (on.n(3, GroupTotal::Free), off.n(3, GroupTotal::Lead)),
        (2, 1)
    );
    let both = on.plus(&off);
    assert_eq!((both.frames, both.n(3, GroupTotal::N)), (3, 3));
    assert_eq!(both.n(3, GroupTotal::VMm), 6000);
    // The lines.
    assert_eq!(
        GroupLineAlt {
            g: 3,
            on: true,
            s: &on
        }
        .to_string(),
        "g=3 b=on n=2 v_mm=4000 q=200 n_free=2 q_free=200 stop=0 lead=0 line=0 wait=0 below=0"
    );
    assert_eq!(
        GroupLineAlt {
            g: 3,
            on: false,
            s: &off
        }
        .to_string(),
        "g=3 b=off n=1 v_mm=2000 q=100 n_free=0 q_free=0 stop=0 lead=1 line=0 wait=0 below=0"
    );
    // Without alternation the line is today's (no `b=`).
    assert_eq!(
        GroupLine { g: 3, s: &on }.to_string(),
        "g=3 n=2 v_mm=4000 q=200 n_free=2 q_free=200 stop=0 lead=0 line=0 wait=0 below=0"
    );
    let mut on_l = on;
    on_l.links_calls = 10;
    on_l.refreshes = 2;
    on_l.invalid = 1;
    let mut off_i = off;
    off_i.invalid = 4;
    let mode = Mode {
        groups: true,
        sample: true,
        links_sample_only: true,
    };
    assert_eq!(
        GroupSummaryAlt {
            on: &on_l,
            off: &off_i,
            mode
        }
        .to_string(),
        "frames=3 invalid=5 links_calls=10 x87=0 refreshes=2 gate=on sampler=sample-only alt_on_frames=2 alt_off_frames=1"
    );
    // The reader suffix: nothing without alternation.
    let mut hs = HorizonSnapshot::default();
    hs.counts[HorizonCell::AltOff as usize] = 7;
    assert_eq!(AltKept { on: false, s: &hs }.to_string(), "");
    assert_eq!(AltKept { on: true, s: &hs }.to_string(), "; alt off 7");
    let big = GroupSnapshot {
        g: [[u64::MAX; GROUP_TOTALS]; GROUPS],
        invalid: u64::MAX,
        frames: u64::MAX,
        links_calls: u64::MAX,
        x87: u64::MAX,
        refreshes: u64::MAX,
    };
    assert!(
        GroupLineAlt {
            g: 7,
            on: false,
            s: &big
        }
        .to_string()
        .len()
            < 400
    );
    assert!(
        GroupSummaryAlt {
            on: &big,
            off: &big,
            mode
        }
        .to_string()
        .len()
            < 400
    );
}

#[test]
fn link_table_indexing_bounds_carries_phase_lines_and_reset() {
    use links::{
        LINK_CAP, LINK_ROWS, LINK_TABLE, LINK_TABLE_BYTES, LinkCell as L, LinkRow, LinkSummary,
        LinkTable, LinkTotals, LiveLinkTable,
    };
    let sample = |v_mm: u32, q16: u32, flags: u32| GroupSample {
        group: 0,
        v_mm,
        q16,
        flags,
        below: false,
    };
    // The live table: 8,192 links, 1,048,580 bytes, the last row in range.
    assert_eq!(LiveLinkTable::CAP, LINK_CAP);
    assert_eq!(LINK_ROWS, 32_768);
    assert_eq!(LINK_TABLE_BYTES, 8192 * 2 * 2 * 8 * 4 + 4);
    assert_eq!(LiveLinkTable::index(8191, 1, true), LINK_ROWS - 1);
    assert_eq!(LiveLinkTable::index(0, 0, false), 0);
    assert_eq!(LiveLinkTable::index(0, 0, true), 1);
    assert_eq!(LiveLinkTable::index(0, 1, false), 2);
    assert_eq!(LiveLinkTable::index(1, 0, false), 4);
    assert_eq!(LINK_TABLE.out_of_range(), 0);
    // A small table: 4 links.
    let t = LinkTable::<16>::new();
    assert_eq!(LinkTable::<16>::CAP, 4);
    // Out of range: link 4, link u32::MAX, dir 2, dir u32::MAX.
    for (l, d) in [(4, 0), (u32::MAX, 1), (0, 2), (3, u32::MAX)] {
        t.record(l, d, true, &sample(1, 1, 0));
    }
    assert_eq!(t.out_of_range(), 4);
    assert_eq!(t.rows().count(), 0, "nothing stored");
    // (3, 1, ON): two free samples whose v_mm crosses 2^32.
    t.record(3, 1, true, &sample(u32::MAX - 1, 70_000, 0));
    t.record(3, 1, true, &sample(5, 70_000, 0));
    assert_eq!(t.get(3, 1, true, L::VMmLo), 3);
    assert_eq!(t.get(3, 1, true, L::VMmHi), 1);
    assert_eq!(t.get(3, 1, true, L::QLo), 140_000);
    assert_eq!(t.get(3, 1, true, L::QHi), 0);
    // (3, 1, OFF): q and q_free carry on their own; a non-free sample
    // leaves n_free / q_free.
    t.record(3, 1, false, &sample(10, u32::MAX, 0));
    t.record(3, 1, false, &sample(10, 2, 0));
    t.record(3, 1, false, &sample(10, 9, FLAG_STOP));
    assert_eq!(
        t.totals(3, 1, false),
        LinkTotals {
            n: 3,
            v_mm: 30,
            q: (1u64 << 32) + 10,
            n_free: 2,
            q_free: 1u64 << 32 | 1,
        }
    );
    assert_eq!(
        t.totals(3, 1, true),
        LinkTotals {
            n: 2,
            v_mm: (1u64 << 32) + 3,
            q: 140_000,
            n_free: 2,
            q_free: 140_000,
        }
    );
    // (0, 0, OFF) only.
    t.record(0, 0, false, &sample(7, 8, FLAG_LEAD));
    assert_eq!(t.totals(0, 0, true), LinkTotals::default());
    assert_eq!(t.totals(9, 0, true), LinkTotals::default(), "out of range");
    let rows: Vec<LinkRow> = t.rows().collect();
    assert_eq!(rows.len(), 2);
    assert_eq!((rows[0].link, rows[0].dir), (0, 0));
    assert_eq!((rows[1].link, rows[1].dir), (3, 1));
    assert_eq!(
        rows[0].to_string(),
        "l=0 d=0 on: n=0 v_mm=0 q=0 n_free=0 q_free=0 ; off: n=1 v_mm=7 q=8 n_free=0 q_free=0"
    );
    assert_eq!(
        rows[1].to_string(),
        "l=3 d=1 on: n=2 v_mm=4294967299 q=140000 n_free=2 q_free=140000 ; off: n=3 v_mm=30 q=4294967306 n_free=2 q_free=4294967297"
    );
    assert_eq!(
        t.summary(),
        LinkSummary {
            rows: 2,
            out_of_range: 4,
            cap: 4
        }
    );
    assert_eq!(t.summary().to_string(), "rows=2 out_of_range=4 cap=4");
    let big = LinkRow {
        link: 8191,
        dir: 1,
        on: LinkTotals {
            n: u64::MAX,
            v_mm: u64::MAX,
            q: u64::MAX,
            n_free: u64::MAX,
            q_free: u64::MAX,
        },
        off: LinkTotals {
            n: u64::MAX,
            v_mm: u64::MAX,
            q: u64::MAX,
            n_free: u64::MAX,
            q_free: u64::MAX,
        },
    };
    assert!(big.to_string().len() < 400);
    t.reset();
    assert_eq!((t.out_of_range(), t.rows().count()), (0, 0));
    assert_eq!(t.get(3, 1, true, L::VMmHi), 0);
}

// ---------------------------------------------------------------------------
// §36.28 reader `all` by swapping `h`.

/// The swap stub's cache step, as the asm does it: the compare with
/// `h_seen`, else the slow path (`ref_fill`).
fn swap_step(st: &HorizonState, c: &swap::SwapCells, h: u32) -> u32 {
    match st.ref_cached(h) {
        Some(r) => r,
        None => st.ref_fill(h, c),
    }
}

#[test]
fn swap_reference_step_cache_rule_guards_and_invalidation() {
    use swap::{H_NONE, SwapCell as S, SwapCells, h_ref_bits};
    let st = HorizonState::new();
    let c = SwapCells::new();
    assert_eq!(
        (
            st.h_seen.load(Ordering::Relaxed),
            st.h_ref.load(Ordering::Relaxed)
        ),
        (H_NONE, H_NONE),
        "empty at start"
    );
    assert_eq!(
        HorizonState::default().h_seen.load(Ordering::Relaxed),
        H_NONE
    );
    st.set_settings(&factor(0.5));
    let b = |x: f32| x.to_bits();
    // A new h: one slow call; the same h again: none.
    assert_eq!(swap_step(&st, &c, b(0.05)), b(0.025));
    assert_eq!((c.get(S::Slow), c.get(S::Kept)), (1, 0));
    for _ in 0..5 {
        assert_eq!(swap_step(&st, &c, b(0.05)), b(0.025));
    }
    assert_eq!(c.get(S::Slow), 1, "same h: no slow path");
    // A changed h (the split's sub-step): one slow call each time it
    // changes; the cache holds one value.
    assert_eq!(swap_step(&st, &c, b(0.025)), b(0.0125));
    assert_eq!(swap_step(&st, &c, b(0.025)), b(0.0125));
    assert_eq!(c.get(S::Slow), 2);
    assert_eq!(swap_step(&st, &c, b(0.05)), b(0.025));
    assert_eq!(c.get(S::Slow), 3);
    // Invalidation: the same h takes the slow path again.
    st.invalidate_ref();
    assert_eq!(st.ref_cached(b(0.05)), None);
    assert_eq!(swap_step(&st, &c, b(0.05)), b(0.025));
    assert_eq!(c.get(S::Slow), 4);
    // The NaN pattern of an empty cache: its own bits back, no slow call.
    st.invalidate_ref();
    assert_eq!(swap_step(&st, &c, H_NONE), H_NONE);
    assert_eq!(c.get(S::Slow), 4);
    // Guard failures: h_ref = h itself (the game's horizon), counted.
    let bad = [
        f32::NAN.to_bits(),
        0x7FC0_0001,
        f32::INFINITY.to_bits(),
        f32::NEG_INFINITY.to_bits(),
        0,
        (-0.0f32).to_bits(),
        b(-0.05),
        b(0.1000001),
        b(0.2),
        1, // the smallest denormal: 0.5·h rounds to 0 → h_r = 0
    ];
    for (i, h) in bad.into_iter().enumerate() {
        st.invalidate_ref();
        assert_eq!(swap_step(&st, &c, h), h, "{h:#x}");
        assert_eq!(c.get(S::Kept), i as u32 + 1, "{h:#x}");
        // Cached: the same bits again without a slow call.
        let slow = c.get(S::Slow);
        assert_eq!(swap_step(&st, &c, h), h);
        assert_eq!(c.get(S::Slow), slow);
    }
    assert_eq!(c.get(S::Slow), 4 + bad.len() as u32);
    // h = 0.1 exactly is valid.
    st.invalidate_ref();
    assert_eq!(swap_step(&st, &c, b(0.1)), b(0.05));
    // The rule is Settings::h_for(all, h) for every valid h.
    let rules = [
        RefStep::Factor(1.0),
        RefStep::Factor(0.5),
        RefStep::Factor(0.25),
        RefStep::Factor(0.333_333_3),
        RefStep::Step(0.0125),
        RefStep::Step(MIN_STEP),
        RefStep::Step(MAX_H),
    ];
    let hs = [
        1.0e-30f32,
        1.0e-4,
        0.001,
        0.0125,
        1.0 / 60.0,
        0.025,
        0.05,
        0.0667,
        0.1,
    ];
    for rule in rules {
        let s = Settings {
            rule,
            stop_min: 0.5,
            min_v: 0.0,
        };
        for h in hs {
            let want = s.h_for(Reader::All, h);
            assert_eq!(
                h_ref_bits(&s, h.to_bits()),
                Some(want.to_bits()),
                "{rule:?} {h}"
            );
            assert!(want > 0.0 && want <= h);
        }
    }
    // Factor 1: the game's own bits (bit-identical to the game).
    let one = factor(1.0);
    for h in hs {
        assert_eq!(h_ref_bits(&one, h.to_bits()), Some(h.to_bits()));
    }
    // The stop-line floor never applies to `all`.
    let floor = Settings {
        rule: RefStep::Factor(0.25),
        stop_min: 1.0,
        min_v: 0.0,
    };
    assert_eq!(h_ref_bits(&floor, b(0.05)), Some(b(0.0125)));
    // A step rule above h: min(h, s) = h.
    let step = Settings {
        rule: RefStep::Step(0.0125),
        stop_min: 0.5,
        min_v: 0.0,
    };
    assert_eq!(h_ref_bits(&step, b(0.01)), Some(b(0.01)));
}

#[test]
fn swap_cache_is_invalidated_by_arm_disarm_and_each_frame() {
    use swap::{H_NONE, SwapCells};
    static ST: HorizonState = HorizonState::new();
    static ID: FastIdent = FastIdent::new();
    static CE: [HorizonCells; 4] = [const { HorizonCells::new() }; 4];
    static SS: [HorizonStats; 4] = [const { HorizonStats::new() }; 4];
    let sc = HorizonScope {
        state: &ST,
        ident: &ID,
        cells: [&CE[0], &CE[1], &CE[2], &CE[3]],
        stats: [&SS[0], &SS[1], &SS[2], &SS[3]],
    };
    let c = SwapCells::new();
    let fill = || {
        let _ = ST.ref_fill(0.05f32.to_bits(), &c);
        assert!(ST.ref_cached(0.05f32.to_bits()).is_some());
    };
    let empty = |what: &str| {
        assert_eq!(
            (
                ST.h_seen.load(Ordering::Relaxed),
                ST.h_ref.load(Ordering::Relaxed)
            ),
            (H_NONE, H_NONE),
            "{what}"
        );
    };
    const CAR: u32 = 0x54AB_DF8C;
    ID.bind(CAR);
    fill();
    sc.arm(&factor(0.5));
    empty("arm");
    sc.observe(0x0300_0000, CAR, 7);
    fill();
    assert!(sc.begin(0x0300_0000, 7, false));
    empty("frame begin");
    fill();
    sc.end(true);
    assert!(ST.ref_cached(0.05f32.to_bits()).is_some(), "end keeps it");
    // A tripped frame still forgets it; another thread's frame does not.
    assert!(sc.begin(0x0300_0000, 7, true));
    empty("tripped frame begin");
    sc.end(true);
    fill();
    assert!(!sc.begin(0x0300_0000, 8, false));
    assert!(ST.ref_cached(0.05f32.to_bits()).is_some(), "other thread");
    sc.disarm();
    empty("disarm");
    fill();
    ST.invalidate_ref();
    empty("drain");
    ID.unbind();
}

#[test]
fn env_horizon_stub_verify_and_the_speed_threshold_with_the_swap() {
    let env = |pairs: &[(&str, &str)]| {
        let pairs: Vec<(String, String)> = pairs
            .iter()
            .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
            .collect();
        HorizonConfig::from_env(move |k| pairs.iter().find(|(n, _)| n == k).map(|(_, v)| v.clone()))
    };
    for v in ["verify", " VERIFY ", "Verify"] {
        let c = env(&[
            (HORIZON_FACTOR_ENV, "0.5"),
            (HORIZON_READERS_ENV, "all"),
            (HORIZON_STUB_ENV, v),
        ])
        .unwrap();
        assert_eq!((c.readers, c.stub), (Reader::All.bit(), StubSet::Verify));
        assert!(c.to_string().contains("; swap stubs verify"), "{c}");
    }
    assert_eq!(parse_stub("verify"), Some(StubSet::Verify));
    assert_eq!(StubSet::Verify.name(), "verify");
    // With the sampler and groups.
    let c = env(&[
        (HORIZON_STEP_ENV, "0.0125"),
        (HORIZON_READERS_ENV, "ALL"),
        (HORIZON_STUB_ENV, "verify"),
        (GROUP_SPEED_ENV, "1"),
        (HORIZON_GROUPS_ENV, "1"),
    ])
    .unwrap();
    assert!(c.group_speed && c.groups && c.stub == StubSet::Verify);
    // `all` defaults to lean (the h swap stubs).
    let c = env(&[(HORIZON_FACTOR_ENV, "0.5"), (HORIZON_READERS_ENV, "all")]).unwrap();
    assert_eq!(c.stub, StubSet::Lean);
    // verify without `all`: refused on the stub variable.
    for bad in [
        &[(HORIZON_FACTOR_ENV, "0.5"), (HORIZON_STUB_ENV, "verify")][..],
        &[
            (HORIZON_FACTOR_ENV, "0.5"),
            (HORIZON_READERS_ENV, "curve"),
            (HORIZON_STUB_ENV, "verify"),
        ],
        &[
            (HORIZON_FACTOR_ENV, "0.5"),
            (HORIZON_READERS_ENV, "curve,stopline,stopline_box"),
            (HORIZON_STUB_ENV, "verify"),
        ],
        &[(HORIZON_STUB_ENV, "verify")],
        &[
            (HORIZON_FACTOR_ENV, "0.5"),
            (HORIZON_STUB_ENV, "verify,lean"),
        ],
    ] {
        let e = env(bad).unwrap_err();
        assert_eq!(e.var, HORIZON_STUB_ENV, "{bad:?}: {e}");
    }
    // A speed threshold above 0 with `all` and the h swap stubs: refused
    // on the speed variable; 0 is accepted; full keeps it; the swap
    // readers keep it.
    for stub in [None, Some("lean"), Some("verify")] {
        let mut p = vec![
            (HORIZON_FACTOR_ENV, "0.5"),
            (HORIZON_READERS_ENV, "all"),
            (HORIZON_MIN_V_ENV, "3"),
        ];
        if let Some(s) = stub {
            p.push((HORIZON_STUB_ENV, s));
        }
        let e = env(&p).unwrap_err();
        assert_eq!(
            (e.var, e.value.as_str()),
            (HORIZON_MIN_V_ENV, "3"),
            "{stub:?}: {e}"
        );
        p[2] = (HORIZON_MIN_V_ENV, "0");
        assert_eq!(env(&p).unwrap().min_v, 0.0, "{stub:?}");
    }
    let c = env(&[
        (HORIZON_FACTOR_ENV, "0.5"),
        (HORIZON_READERS_ENV, "all"),
        (HORIZON_MIN_V_ENV, "3"),
        (HORIZON_STUB_ENV, "full"),
    ])
    .unwrap();
    assert_eq!((c.min_v, c.stub), (3.0, StubSet::Full));
    let c = env(&[(HORIZON_FACTOR_ENV, "0.5"), (HORIZON_MIN_V_ENV, "3")]).unwrap();
    assert_eq!((c.min_v, c.stub), (3.0, StubSet::Lean));
    // A bad stub value names verify in the message.
    let e = env(&[(HORIZON_FACTOR_ENV, "0.5"), (HORIZON_STUB_ENV, "fast")]).unwrap_err();
    assert_eq!(e.why, "expected lean, full or verify");
}

#[test]
fn swap_stub_choice_per_site_and_the_install_text() {
    use swap::{
        AllSites, AllStub as A, LOT_NOTE, SITE_BOXES, SITE_LINKS, SITE_VERIFY, SWAP_NOTE,
        all_stubs, sites_word,
    };
    assert_eq!(all_stubs(StubSet::Full, false), [A::Stage1, A::Stage1]);
    assert_eq!(all_stubs(StubSet::Full, true), [A::Stage1, A::Stage1]);
    assert_eq!(all_stubs(StubSet::Lean, false), [A::Swap, A::Swap]);
    assert_eq!(all_stubs(StubSet::Lean, true), [A::Swap, A::Stage1]);
    assert_eq!(
        all_stubs(StubSet::Verify, false),
        [A::SwapVerify, A::SwapVerify]
    );
    assert_eq!(all_stubs(StubSet::Verify, true), [A::SwapVerify, A::Stage1]);
    assert_eq!(sites_word([A::Stage1, A::Stage1]), 0);
    assert_eq!(sites_word([A::Swap, A::Swap]), SITE_BOXES | SITE_LINKS);
    assert_eq!(sites_word([A::Swap, A::Stage1]), SITE_BOXES);
    assert_eq!(
        sites_word([A::SwapVerify, A::SwapVerify]),
        SITE_BOXES | SITE_LINKS | SITE_VERIFY
    );
    assert_eq!(
        sites_word([A::SwapVerify, A::Stage1]),
        SITE_BOXES | SITE_VERIFY
    );
    assert_eq!(
        AllSites([A::Swap, A::Swap]).to_string(),
        format!(
            "boxes 0x735e29: h swap stub; links 0x735ecc: h swap stub; {SWAP_NOTE}; {LOT_NOTE}"
        )
    );
    assert_eq!(
        AllSites([A::Swap, A::Stage1]).to_string(),
        format!(
            "boxes 0x735e29: h swap stub; links 0x735ecc: stage-1 stub (the group speed sampler samples there); {SWAP_NOTE}; {LOT_NOTE}"
        )
    );
    assert_eq!(
        AllSites([A::SwapVerify, A::SwapVerify]).to_string(),
        format!(
            "boxes 0x735e29: h swap stub with the verify check; links 0x735ecc: h swap stub with the verify check; {SWAP_NOTE}; {LOT_NOTE}"
        )
    );
    assert_eq!(
        AllSites([A::Stage1, A::Stage1]).to_string(),
        format!("boxes 0x735e29: stage-1 stub; links 0x735ecc: stage-1 stub; {LOT_NOTE}")
    );
}

/// A [`Fake`] car as the game leaves it after a swapped call: `x` with
/// `[A+0x164] = stored`.
fn swap_fake(x: &Inputs, stored: u32) -> Fake {
    let f = FACTS;
    let mut k = Fake::new();
    let fl = |v: f32| v.to_bits();
    for (a, v) in [
        (AGENT + f.horizon, stored),
        (AGENT + f.speed, fl(x.v)),
        (AGENT + f.accel, fl(x.accel)),
        (AGENT + f.inv_decel, fl(x.inv_decel)),
        (AGENT + f.length, fl(x.length)),
        (VEH + f.veh_h, fl(x.h)),
        (VEH + f.veh_g, fl(x.g)),
        (RECS + IDX * f.rec_stride + f.rec_vmax, fl(x.vmax)),
    ] {
        k.mem.insert(a, v);
    }
    k
}

fn swap_verify(k: &Fake, h_ref: u32) -> swap::Verify {
    swap::verify_stored(
        &|a| k.read(a),
        &|v, i| trip_vmax(&|a| k.checked(a), v, i),
        &|m, key| k.find(m, key),
        VEH,
        ENTRY,
        h_ref,
    )
}

#[test]
fn swap_verify_is_bit_equal_on_the_grids_and_counts_a_mismatch() {
    use swap::Verify;
    let mut n = 0u32;
    // The 11,340-car listing grid × four reference steps: the game's store
    // with h swapped to h_r is the listing with h_r; verify finds it
    // bit-equal, and one ulp off (either way) a mismatch.
    for h in [0.001f32, 0.0125, 0.025, 1.0 / 60.0, 0.05, 0.0667, 0.1] {
        for v in [0.0f32, 0.3, 1.0, 5.0, 13.9, 20.0, 29.9, 45.0, 101.7] {
            for accel in [0.0f32, 0.5, 2.0, 6.3] {
                for vmax in [0.5f32, 10.0, 30.0, 60.0, 250.0] {
                    for inv in [0.05f32, 0.2, 0.333_333_34] {
                        for (g, l) in [(3.0f32, 4.5f32), (3.0, 12.25), (2.5, 0.0)] {
                            let x = Inputs {
                                h,
                                horizon: 0.0,
                                v,
                                accel,
                                vmax,
                                inv_decel: inv,
                                g,
                                length: l,
                            };
                            let mut k = swap_fake(&x, 0);
                            for f in [1.0f32, 0.5, 0.25, 0.1] {
                                let hr = f * h;
                                let want = listing(inv, v, accel, vmax, hr, g, l).to_bits();
                                let at = AGENT + FACTS.horizon;
                                k.mem.insert(at, want);
                                assert_eq!(swap_verify(&k, hr.to_bits()), Verify::Ok, "{x:?} {f}");
                                k.mem.insert(at, want + 1);
                                assert_eq!(swap_verify(&k, hr.to_bits()), Verify::Mismatch);
                                k.mem.insert(at, want - 1);
                                assert_eq!(swap_verify(&k, hr.to_bits()), Verify::Mismatch);
                                // The game's own horizon (h, not h_r) is a
                                // mismatch unless h_r = h.
                                let game = listing(inv, v, accel, vmax, h, g, l).to_bits();
                                k.mem.insert(at, game);
                                assert_eq!(
                                    swap_verify(&k, hr.to_bits()) == Verify::Ok,
                                    game == want,
                                    "{x:?} {f}"
                                );
                            }
                            n += 1;
                        }
                    }
                }
            }
        }
    }
    assert_eq!(n, 11_340);
    // Not located: skipped, nothing compared.
    let x = cruiser();
    let want = game_horizon(&x, 0.025).to_bits();
    let k = swap_fake(&x, want);
    assert_eq!(swap_verify(&k, 0.025f32.to_bits()), Verify::Ok);
    let mut r = swap_fake(&x, want);
    r.mem.insert(ENTRY + FACTS.entry_idx, u32::MAX);
    assert_eq!(
        swap_verify(&r, 0.025f32.to_bits()),
        Verify::Skipped,
        "removed"
    );
    let mut r = swap_fake(&x, want);
    r.mem.insert(ENTRY + FACTS.entry_idx, IDX + COUNT);
    assert_eq!(
        swap_verify(&r, 0.025f32.to_bits()),
        Verify::Skipped,
        "not found"
    );
    let mut r = swap_fake(&x, want);
    r.unreadable.push(TRIPS + FACTS.trips_base);
    assert_eq!(swap_verify(&r, 0.025f32.to_bits()), Verify::Skipped, "trip");
    let mut r = swap_fake(&x, want);
    r.mem.insert(ENTRY + FACTS.entry_idx, MAX_IDX);
    assert_eq!(
        swap_verify(&r, 0.025f32.to_bits()),
        Verify::Skipped,
        "index"
    );
    assert_eq!(
        swap::verify_stored(
            &|a| k.read(a),
            &|v, i| trip_vmax(&|a| k.checked(a), v, i),
            &|m, key| k.find(m, key),
            VEH,
            3,
            0.025f32.to_bits(),
        ),
        Verify::Skipped,
        "a bad entry pointer"
    );
}

#[test]
fn swap_cells_fold_delta_and_lines() {
    use swap::{
        SITE_BOXES, SITE_LINKS, SITE_VERIFY, SWAP_CELLS, SwapCell as S, SwapCells, SwapReport,
        SwapSnapshot, SwapStats, Verify,
    };
    let c = SwapCells::new();
    for _ in 0..3 {
        c.bump(S::Swap0);
    }
    c.bump(S::Swap1);
    c.bump(S::Group);
    c.record_verify(0, Verify::Ok);
    c.record_verify(0, Verify::Ok);
    c.record_verify(1, Verify::Mismatch);
    c.record_verify(1, Verify::Skipped);
    c.record_verify(0, Verify::Skipped);
    assert_eq!(c.get(S::VerifyOk0), 2);
    assert_eq!(c.get(S::VerifyBad1), 1);
    assert_eq!(c.get(S::VerifySkip0), 1);
    assert_eq!(c.get(S::VerifySkip1), 1);
    let st = SwapStats::new();
    st.fold(&c.take());
    assert_eq!(c.take(), [0; SWAP_CELLS], "taken");
    c.bump(S::Swap0);
    c.bump(S::Slow);
    c.bump(S::Kept);
    st.fold(&c.take());
    let s = st.snapshot();
    assert_eq!((s.frames, s.n(S::Swap0), s.n(S::Swap1)), (2, 4, 1));
    let d = s.delta(&SwapSnapshot {
        counts: {
            let mut a = [0; SWAP_CELLS];
            a[S::Swap0 as usize] = 3;
            a
        },
        frames: 1,
    });
    assert_eq!((d.frames, d.n(S::Swap0), d.n(S::Slow)), (1, 1, 1));
    // The carry of the 64-bit totals.
    let big = SwapStats::new();
    let mut cells = [0u32; SWAP_CELLS];
    cells[S::Swap1 as usize] = u32::MAX;
    big.fold(&cells);
    big.fold(&cells);
    assert_eq!(big.snapshot().n(S::Swap1), 2 * u64::from(u32::MAX));
    let line = SwapReport {
        s: &s,
        rule: RefStep::Factor(0.5),
        sites: SITE_BOXES | SITE_LINKS,
    }
    .to_string();
    assert_eq!(
        line,
        "stub lean; factor 0.5 (h_r = f*h); sites boxes 0x735e29 swap, links 0x735ecc swap; 2 cartraffic frames; swapped boxes 4 links 1; pass-throughs inactive/other this/thread 0/0/0; kept the game's h: alt off 0, not in group 1, removed 0; reference step computed 1 (guard failed, h kept 1); verify boxes ok 2 mismatch 0 skipped 1, links ok 0 mismatch 1 skipped 1; trip window refreshes 0"
    );
    let line = SwapReport {
        s: &s,
        rule: RefStep::Step(0.0125),
        sites: SITE_BOXES | SITE_VERIFY,
    }
    .to_string();
    assert!(
        line.starts_with(
            "stub verify; step 0.0125 (h_r = min(h, s)); sites boxes 0x735e29 swap, links 0x735ecc stage-1; "
        ),
        "{line}"
    );
    let max = SwapSnapshot {
        counts: [u64::MAX; SWAP_CELLS],
        frames: u64::MAX,
    };
    let line = SwapReport {
        s: &max,
        rule: RefStep::Factor(0.333_333_34),
        sites: 7,
    }
    .to_string();
    assert!(line.len() < 1200, "{} bytes", line.len());
    st.reset();
    assert_eq!(st.snapshot(), SwapSnapshot::default());
    // The stubs address the first eight cells by offset.
    assert_eq!(core::mem::size_of::<SwapCells>(), 4 * SWAP_CELLS);
}
