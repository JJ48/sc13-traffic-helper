//! §36.57: host tests of the rule `rollhold`: `need(v)` against its
//! derivation, the four proofs over 100,000 random states, the R1 wiring
//! (the hand-off, the counters, the next-step mark, the history note),
//! the parse rules and refusals, and the line.

use super::*;
use crate::micro_step::rollhold::{
    RollholdLine, V_MIN, WAIT_D, WHY_NAMES, WHYS, Why, apply, brake_dist, choose, exact_stop,
    line_d0, need,
};

/// The braking distance by the loop the closed form replaces: `b = D·τ`
/// per step, the snap (`v <= 0.5` → 0) before the move.
fn brake_loop(v: f32, dec: f32, tau: f32) -> f64 {
    let mut v = f64::from(v);
    let db = f64::from(dec) * f64::from(tau);
    let mut s = 0.0f64;
    loop {
        v -= db;
        if v <= 0.5 {
            return s;
        }
        s += f64::from(tau) * v;
    }
}

/// One random state of a helped car with a stop line.
#[derive(Clone, Copy, Debug)]
struct St {
    i: Inputs,
}

/// A random helped car with a stop line: `v` skewed toward slow cars, the
/// line where A binds it (`d <= v`, seen: `d + L <= H - G`), a quarter
/// leader-bound with the line in view (the leader nearer at the start and
/// moving on at a constant speed), a tenth with a turn-speed zone, `k`
/// and `h` mostly the test point's (6, 1/15), `D` varied.
fn state(r: &mut Rng) -> St {
    let (k, h) = if r.next() < 0.7 {
        (6, H)
    } else {
        (2 + (r.next() * 11.0) as u32, 1.0 / (8.0 + 32.0 * r.next()))
    };
    let dec = if r.next() < 0.7 {
        D
    } else {
        1200.0 + 1200.0 * r.next()
    };
    let u = r.next();
    let v = 1.0 + 604.0 * u * u;
    let vmax = v.max(300.0 + 305.0 * r.next());
    let mut i = inputs(v, Bind::Line, 0.0, k);
    i.h = h;
    i.decel = dec;
    i.inv_d = 1.0 / dec;
    i.vmax = vmax;
    i.accel = 950.0 + 100.0 * r.next();
    let dmax = v.min(horizon(&i, v, h) - G - L);
    let d0 = if r.next() < 0.02 {
        -0.5 * r.next()
    } else {
        dmax * r.next()
    };
    if r.next() < 0.1 {
        i.wdist = 200.0 * r.next();
        i.wspeed = 50.0 + 250.0 * r.next();
    }
    if r.next() < 0.25 {
        let hp = h / k as f32;
        let vl = 600.0 * r.next();
        i.bind = Bind::Leader;
        i.gap = d0 * r.next();
        i.line = d0;
        i.use_path = true;
        i.path = core::array::from_fn(|j| (j as f32 * hp) * vl);
    } else {
        i.gap = d0;
    }
    St { i }
}

/// The line distance and speed after one frame, for a car with only its
/// line ahead (the next frames of the proofs): `true` when it came to
/// rest. `helper`: A binds the line (seen, `d <= v`) → the helper (with
/// `roll`: the rule); anything else, and `helper = false`, the game's
/// coarse step (pre-pass horizon, A, the brake block, `0x71db30`, the
/// snap, the move).
fn frame(i0: &Inputs, d: &mut f32, v: &mut f32, helper: bool, roll: &mut Option<bool>) -> bool {
    let h = i0.h;
    let hz = horizon(i0, *v, h);
    let seen = *v != 0.0 && *d + L <= hz - G;
    let stop = seen && *d <= *v;
    if helper && stop {
        let i = Inputs {
            v: *v,
            gap: *d,
            bind: Bind::Line,
            line: f32::MAX,
            use_path: false,
            hold: None,
            release: None,
            roll: false,
            roll_stop: false,
            ..*i0
        };
        let mut o = run(&i);
        // `roll`: `Some(rolled in the last frame)`; not twice in a row
        // while the line stays blocked.
        if let Some(last) = roll {
            let was = *last;
            *last = false;
            if was {
                o = exact_stop(&i, &o);
            } else if let Ok(r) = apply(&i, &o) {
                o = r;
                *last = true;
            }
        }
        let x = handoff(h, &o);
        if x.kind == Kind::GameSnaps {
            *v = 0.0;
            return true;
        }
        *d -= o.s;
        if o.stop.is_some() {
            *v = 0.0;
            return true;
        }
        *v = x.v_final.unwrap_or(0.0);
        return false;
    }
    if let Some(last) = roll {
        *last = false;
    }
    let (vn, st) = law(i0, *v, h, hz, 0.0, stop, *d);
    if st && vn <= 0.5 {
        *v = 0.0;
        return true;
    }
    *v = vn;
    *d -= h * vn;
    false
}

/// Frames until rest from `(d, v)` (at most `cap`), the smallest line
/// distance on the way and the distance at rest.
fn to_rest(
    i0: &Inputs,
    d: f32,
    v: f32,
    helper: bool,
    roll: Option<bool>,
    cap: u32,
) -> (u32, f32, f32) {
    let (mut d, mut v) = (d, v);
    let mut dmin = d;
    let mut roll = roll;
    for n in 1..=cap {
        let rest = frame(i0, &mut d, &mut v, helper, &mut roll);
        dmin = dmin.min(d);
        if rest {
            return (n, dmin, d);
        }
    }
    (u32::MAX, dmin, d)
}

/// `need(v)`: the closed form equals the loop, and the whole of `need`
/// is above the line law's own stopping distance `v²/(2D)` (so the rate
/// `v²/(2d)` stays below the cap) for every speed and both steps.
#[test]
fn need_is_the_braking_distance_of_the_code() {
    let mut r = Rng(0x5EED_0057);
    for _ in 0..200_000 {
        let v = 700.0 * r.next();
        let dec = 1000.0 + 2000.0 * r.next();
        let tau = 1.0 / (5.0 + 1000.0 * r.next());
        let a = f64::from(brake_dist(v, dec, tau));
        let b = brake_loop(v, dec, tau);
        assert!(
            (a - b).abs() <= 1e-4 * (1.0 + b),
            "v {v} dec {dec} tau {tau}: {a} against {b}"
        );
        assert!(b <= f64::from(v) * f64::from(v) / (2.0 * f64::from(dec)) + 1e-6);
    }
    assert_eq!(brake_dist(0.5, D, H), 0.0, "the snap");
    assert_eq!(brake_dist(f32::NAN, D, H), f32::MAX);
    assert_eq!(brake_dist(100.0, 0.0, H), f32::MAX);
    assert_eq!(brake_dist(100.0, D, f32::INFINITY), f32::MAX);
    // The test point: one coarse step stops 120 m/dt without travel.
    assert_eq!(brake_dist(120.0, D, H), 0.0);
    assert!((brake_dist(240.0, D, H) - 8.0).abs() < 1e-4);
    assert!((brake_dist(240.0, D, H / 6.0) - 1320.0 / 90.0).abs() < 1e-3);
    let mut i = inputs(1.0, Bind::Line, 1.0, 6);
    for k in [2u32, 6, 12] {
        i.k = k;
        let hp = H / k as f32;
        for n in 0..6000 {
            let v = n as f32 * 0.1;
            let nd = need(&i, v, hp);
            assert!(nd >= v * v / (2.0 * D), "v {v} k {k}");
            assert!(nd >= WAIT_D + hp * v);
        }
    }
}

/// The rule's choice: no brake when rolling at `v` fits; the full brake
/// `D·h'` when nothing fits; otherwise the largest speed that fits.
#[test]
fn choose_keeps_the_most_speed_that_fits() {
    let i = inputs(300.0, Bind::Line, 0.0, 6);
    let hp = H / 6.0;
    // Far: keep v.
    assert_eq!(choose(&i, 300.0, 200.0, hp, 6), 300.0);
    // Near: the full brake.
    assert_eq!(choose(&i, 300.0, 5.0, hp, 6), 300.0 - D * hp);
    // Between: the largest u that fits, and a little more does not.
    let d = need(&i, 290.0, hp) + hp * 290.0 * 3.0;
    let u = choose(&i, 300.0, d, hp, 3);
    assert!((280.0..300.0).contains(&u), "{u}");
    assert!(d - hp * u * 3.0 >= need(&i, u, hp));
    let u2 = u + 0.01;
    assert!(d - hp * u2 * 3.0 < need(&i, u2, hp));
}

/// The four proofs over 100,000 random states (§36.57):
///
/// 1. a rolled car never crosses its line in the frame: its front stays
///    short of it by at least `need(v_end)` (and its travel is
///    monotone);
/// 2. from the end state it stops at or before the line under the
///    helper's small steps and under the game's coarse step (simulated to
///    rest), and the next frame's A puts it in stop mode with the line
///    seen;
/// 3. it is never further along than the fine step with the line not
///    blocked (the free or leader-bound run from the same state) at any
///    small step, and never slower than today's helper at the end;
/// 4. with a persistent block (line-bound states) it is at rest at the
///    line no later than one frame after today's helper.
#[test]
fn rollhold_proofs_over_random_states() {
    let mut r = Rng(0x0057_2026_1204);
    let n = 100_000;
    let mut why = [0u32; WHYS];
    let mut rolled = 0u32;
    let (mut next1_h, mut early, mut late1) = (0u32, 0u32, 0u32);
    let (mut rest_h, mut rest_c) = (f32::MAX, f32::MAX);
    let mut worst_ahead = f32::MIN;
    for _ in 0..n {
        let st = state(&mut r);
        let i = st.i;
        let today = run(&i);
        let o = match apply(&i, &today) {
            Ok(o) => o,
            Err(w) => {
                why[w as usize] += 1;
                continue;
            }
        };
        rolled += 1;
        let k = i.k as usize;
        let hp = i.h / k as f32;
        let d0 = line_d0(&i).unwrap();
        let (d, v) = (d0 - o.s, o.v);
        // 1.
        assert!(d >= need(&i, v, hp), "{i:?}: {d} < need({v})");
        assert!(d > WAIT_D);
        let mut last = 0.0f32;
        for &t in &o.trace[..k] {
            assert!(t >= last && t <= o.s, "{i:?}: trace");
            last = t;
        }
        assert!(o.stop.is_none() && o.rolled > 0 && v >= V_MIN);
        assert_eq!(handoff(i.h, &o).kind, Kind::Moving);
        // 2.
        assert!(d <= v, "{i:?}: d {d} > v {v}");
        assert!(d + L <= horizon(&i, v, i.h) - G, "{i:?}: not seen");
        // The helper's next frame with the line still blocked: the exact
        // stop, at rest in that frame within the wait-bit distance.
        let (fh, mh, dh) = to_rest(&i, d, v, true, Some(true), 1);
        assert!(
            fh == 1 && mh >= 0.0 && (0.0..WAIT_D).contains(&dh),
            "{i:?}: exact stop {fh} {mh} {dh}"
        );
        // The helper without the rule (today's line law) and the game's
        // coarse step: at rest at or before the line.
        let (fl, ml, dl) = to_rest(&i, d, v, true, None, 2000);
        assert!(
            fl != u32::MAX && ml >= 0.0 && dl >= 0.0,
            "{i:?}: helper {fl} {ml}"
        );
        let (fc, mc, dc) = to_rest(&i, d, v, false, None, 2000);
        assert!(
            fc != u32::MAX && mc >= 0.0 && dc >= 0.0,
            "{i:?}: coarse {fc} {mc}"
        );
        next1_h += u32::from(fl == 1);
        rest_h = rest_h.min(ml);
        rest_c = rest_c.min(mc);
        // 3.
        let unb = Inputs {
            line: f32::MAX,
            free: i.bind == Bind::Line,
            ..i
        };
        let u = run(&unb);
        for j in 0..k {
            let ahead = o.trace[j] - u.trace[j];
            worst_ahead = worst_ahead.max(ahead);
            assert!(
                ahead <= 1e-3 * (1.0 + u.trace[j].abs()),
                "{i:?}: small step {j}: {} ahead of the unblocked {}",
                o.trace[j],
                u.trace[j]
            );
        }
        assert!(v >= today.v, "{i:?}: slower than today");
        // 4.
        if i.bind == Bind::Line {
            let (ft, _, _) = to_rest(&i, i.gap, i.v, true, None, 4000);
            let (mut dd, mut vv) = (d, v);
            let mut last = Some(true);
            let mut fr = 1u32;
            loop {
                fr += 1;
                if frame(&i, &mut dd, &mut vv, true, &mut last) || fr > 4000 {
                    break;
                }
            }
            assert!(
                ft != u32::MAX && fr <= ft + 1,
                "{i:?}: rest at {fr} against {ft}"
            );
            early += u32::from(fr < ft);
            late1 += u32::from(fr == ft + 1);
        }
    }
    println!(
        "rollhold proofs: {n} states, rolled {rolled}; not rolled {why:?} ({WHY_NAMES:?}); next frame at rest under the helper {next1_h}; smallest line distance to rest: helper {rest_h}, coarse {rest_c}; largest lead over the unblocked run {worst_ahead}; persistent block: at rest earlier than today {early}, one frame later {late1}"
    );
    assert!(rolled > n / 20, "the rule applies: {rolled}");
}

/// A line-bound car the rule rolls at the test point (`k = 6`, `h =
/// 1/15`, `v = 40`): the nearest line distance it rolls from.
fn rolling_state() -> (f32, f32) {
    for n in 0..4000 {
        let d = 0.5 + n as f32 * 0.01;
        let i = inputs(40.0, Bind::Line, d, 6);
        if apply(&i, &run(&i)).is_ok() {
            return (40.0, d);
        }
    }
    panic!("no rolling state at v = 40");
}

/// Where today's helper brings a car to rest inside the frame, the rule
/// never applies (§36.57: today's line law stops a car in one frame only
/// from within about 0.3 m of the line, inside `need`): it acts in the
/// frames before.
#[test]
fn the_rule_never_rolls_where_today_stops_in_the_frame() {
    let (mut stops, mut rolled) = (0u32, 0u32);
    for vi in 1..60 {
        let v = vi as f32 * 5.0;
        for n in 0..2000 {
            let d = n as f32 * 0.0005 * v;
            if d > v {
                break;
            }
            let i = inputs(v, Bind::Line, d, 6);
            let t = run(&i);
            let r = apply(&i, &t);
            if t.stop.is_some() {
                stops += 1;
                assert!(r.is_err(), "v {v} d {d}");
            }
            rolled += u32::from(r.is_ok());
        }
    }
    assert!(stops > 100 && rolled > 1000, "{stops} {rolled}");
}

/// R1 with the rule: the rolled hand-off ("moving", `v_final` the rolled
/// end speed, no wait bit), the counters, the history note, the mark;
/// the next step with the line blocked again (the exact stop: the
/// deferred wait bit) and with the block gone; `count` sets no mark.
#[test]
fn r1_rolls_and_the_next_step_counts() {
    let (v0, d0) = rolling_state();
    let i = inputs(v0, Bind::Line, d0, 6);
    let today = run(&i);
    let want = apply(&i, &today).unwrap();
    assert!(want.v >= today.v, "never slower than today");
    let x = micro!();
    let m = FakeMem::default();
    veh(&m);
    let (a, rec, e, ti) = (0x0100_0000u32, 0x0200_0000u32, 0x0400_0014u32, 7u32);
    let put = |v: f32, d: f32, flags: u32| {
        car(&m, a, rec, e, ti);
        m.wr(a + f::FLAGS, flags);
        m.f(a + f::V, v);
        m.f(a + f::GAP, d);
        m.f(
            a + f::LINE,
            if flags & f::BIT_LINE != 0 {
                d
            } else {
                f32::MAX
            },
        );
    };
    x.arm(&MicroConfig {
        mode: MicroMode::On,
        target: 1.0 / 90.0,
        rules: RULES_DEFAULT | RULE_ROLLHOLD,
        history: true,
        ..MicroConfig::OFF
    });
    put(v0, d0, 0x11);
    let orig = || panic!("the original runs only for cars left to the game");
    assert!(x.r1_at(&m, &orig, VEH, a, rec, e, 5));
    assert_eq!(x.cells.get(C_RH_SEEN), 1);
    assert_eq!(x.cells.get(C_RH_ROLLED), 1);
    assert_eq!(x.cells.get(C_KIND + Kind::Moving as usize), 1);
    assert_eq!(x.cells.get(C_RH_VSUM), scaled(want.v, 100.0));
    assert_eq!(x.cells.get(C_RH_DSUM), scaled(d0 - want.s, 1000.0));
    assert_eq!(m.get_f(a + f::V), want.s / H, "v_move");
    assert_eq!(x.final_for(a), Some(want.v.to_bits()), "v_final");
    assert!(
        want.v > 0.5 && m.get_f(a + f::V) > 0.5,
        "no snap, no wait bit"
    );
    assert_eq!(m.rd(a + f::FLAGS), 0x11, "bit 0 kept, nothing cleared");
    assert_eq!(x.track.rows[ti as usize][T_ROLL].load(Ordering::Relaxed), a);
    let note = x.hist.rows[ti as usize][history::HW_NOTE].load(Ordering::Relaxed);
    assert_ne!(note & history::HN_ROLLHOLD, 0, "the history note");
    // The next step, the line blocked again: counted, not rolled twice,
    // the exact stop at the line (the deferred wait bit).
    let (v1, d1) = (want.v, d0 - want.s);
    put(v1, d1, 0x11);
    assert!(x.r1_at(&m, &orig, VEH, a, rec, e, 6));
    assert_eq!(x.cells.get(C_RH_AGAIN), 1);
    assert_eq!(x.cells.get(C_RH_NOT + Why::Again as usize), 1);
    assert_eq!(x.cells.get(C_RH_ROLLED), 1);
    assert_eq!(x.cells.get(C_KIND + Kind::DeferredWait as usize), 1);
    assert_eq!(x.final_for(a), Some(0.5f32.to_bits()));
    assert_eq!(x.track.rows[ti as usize][T_ROLL].load(Ordering::Relaxed), 0);
    // Rolled again from the start state, then the block gone at the next
    // step (free: no bit 4, no line): counted as gone, nothing else.
    put(v0, d0, 0x11);
    assert!(x.r1_at(&m, &orig, VEH, a, rec, e, 7));
    assert_eq!(x.cells.get(C_RH_ROLLED), 2);
    put(v1, d1, 0);
    let ran = core::cell::Cell::new(0);
    let orig2 = || ran.set(ran.get() + 1);
    assert!(
        !x.r1_at(&m, &orig2, VEH, a, rec, e, 8),
        "a free car: the game's"
    );
    assert_eq!(x.cells.get(C_RH_GONE), 1);
    assert_eq!(x.cells.get(C_RH_AGAIN), 1);
    // `count`: computed and counted, no mark.
    x.arm(&MicroConfig {
        mode: MicroMode::Count,
        target: 1.0 / 90.0,
        rules: RULES_DEFAULT | RULE_ROLLHOLD,
        ..MicroConfig::OFF
    });
    put(v0, d0, 0x11);
    assert!(x.r1_at(&m, &orig2, VEH, a, rec, e, 9));
    assert_eq!(x.cells.get(C_RH_ROLLED), 1);
    assert_eq!(x.track.rows[ti as usize][T_ROLL].load(Ordering::Relaxed), 0);
    // Without the rule the same car takes today's small steps.
    x.arm(&MicroConfig {
        mode: MicroMode::On,
        target: 1.0 / 90.0,
        ..MicroConfig::OFF
    });
    put(v0, d0, 0x11);
    assert!(x.r1_at(&m, &orig, VEH, a, rec, e, 10));
    assert_eq!(x.cells.get(C_RH_SEEN), 0);
    assert_eq!(x.final_for(a), Some(today.v.to_bits()));
}

/// With `redline`: a car marked red in this sub-step keeps today's exact
/// stop (counted "red mark"); an unmarked one is rolled instead of being
/// left to the game (the redline cells "left" are not bumped). With
/// `unblock`, a released car keeps the release (its reason is counted in
/// the unblock tests' scenario; here: no record, so it is examined).
#[test]
fn redline_keeps_the_red_stop_and_rolls_the_rest() {
    let (v0, d0) = rolling_state();
    let x = micro!();
    let m = FakeMem::default();
    veh(&m);
    let (a, rec, e, ti) = (0x0100_0000u32, 0x0200_0000u32, 0x0400_0014u32, 9u32);
    car(&m, a, rec, e, ti);
    m.wr(a + f::FLAGS, 0x11);
    m.f(a + f::V, v0);
    m.f(a + f::GAP, d0);
    m.f(a + f::LINE, d0);
    x.arm(&MicroConfig {
        mode: MicroMode::On,
        target: 1.0 / 90.0,
        rules: RULES_DEFAULT | RULE_REDLINE | RULE_ROLLHOLD | RULE_UNBLOCK,
        ..MicroConfig::OFF
    });
    let orig = || panic!("helped");
    assert!(x.red.mark(a, 3));
    assert!(x.r1_at(&m, &orig, VEH, a, rec, e, 3));
    assert_eq!(x.cells.get(C_RL_HELPED), 1);
    assert_eq!(x.cells.get(C_RH_NOT + Why::Red as usize), 1);
    assert_eq!(x.cells.get(C_RH_ROLLED), 0);
    let today = run(&inputs(v0, Bind::Line, d0, 6));
    assert_eq!(x.final_for(a), Some(today.v.to_bits()), "today's result");
    // The next sub-step: the mark is older, the car is rolled.
    m.wr(a + f::FLAGS, 0x11);
    m.f(a + f::V, v0);
    m.f(a + f::GAP, d0);
    assert!(x.r1_at(&m, &orig, VEH, a, rec, e, 4));
    assert_eq!(x.cells.get(C_RH_ROLLED), 1);
    assert_eq!(x.cells.get(C_RL_LEFT) + x.cells.get(C_RL_LEFT_OLD), 0);
    assert_eq!(x.cells.get(C_UB_NOREC), 2, "unblock first");
    assert_eq!(x.cells.get(C_RH_SEEN), 2);
}

/// The rule's name, its place outside `all`, its combinations, and the
/// refusal with `noline` verbatim.
#[test]
fn rollhold_parses_and_noline_is_refused() {
    assert_eq!(parse_rules("rollhold"), Ok(RULE_ROLLHOLD));
    assert_eq!(parse_rules("ROLLHOLD"), Ok(RULE_ROLLHOLD));
    assert_eq!(RULE_ROLLHOLD, 1 << 22);
    assert_eq!(RULES_ALL & RULE_ROLLHOLD, 0, "not in all");
    assert_eq!(RULES_DEFAULT & RULE_ROLLHOLD, 0, "not in the default");
    assert_ne!(RULES_KNOWN & RULE_ROLLHOLD, 0);
    assert_eq!(
        format!("{}", RuleList(RULE_GEN | RULE_UNBLOCK | RULE_ROLLHOLD)),
        "gen+unblock+rollhold"
    );
    let cs = crate::car_step::CarStepConfig::default();
    let p = |pairs: &[(&str, &str)]| MicroConfig::from_env(env(pairs), false, &cs, false);
    let live = crate::step_fix::LEVEL_RULES;
    for ok in [
        "rollhold".to_owned(),
        "gen,path,flags,rollhold".into(),
        "redline,rollhold".into(),
        "unblock,rollhold".into(),
        "unblock,redline,rollhold".into(),
        format!("{live},rollhold"),
    ] {
        let c = p(&[(MICRO_STEP_ENV, "0.0125"), (MICRO_RULES_ENV, &ok)]).unwrap();
        assert_ne!(c.rules & RULE_ROLLHOLD, 0, "{ok}");
    }
    let c = p(&[
        (MICRO_STEP_ENV, "0.0125"),
        (MICRO_RULES_ENV, "gen,rollhold"),
    ])
    .unwrap();
    assert_eq!(
        format!("{c}"),
        "on (small step 0.0125 dt), rules gen+rollhold"
    );
    for bad in ["noline,rollhold", "rollhold,noline", "gen,ROLLHOLD,NOLINE"] {
        let e = p(&[(MICRO_STEP_ENV, "0.0125"), (MICRO_RULES_ENV, bad)]).unwrap_err();
        assert_eq!(e.problem, MicroEnvProblem::RulesRollholdNoline, "{bad}");
        assert_eq!(
            e.to_string(),
            format!(
                "SC13_MICRO_RULES={bad:?}: rollhold and noline together are refused (noline leaves every line-bound car to the game; rollhold changes how the helper brakes them)"
            )
        );
    }
    let e = p(&[(MICRO_RULES_ENV, "rollhold")]).unwrap_err();
    assert_eq!(e.problem, MicroEnvProblem::RulesAlone);
    let e = p(&[(MICRO_STEP_ENV, "0.0125"), (MICRO_RULES_ENV, "rollholds")]).unwrap_err();
    assert_eq!(e.problem, MicroEnvProblem::RulesValue);
}

/// The line verbatim with an example, and its bound (every count at
/// `u64::MAX`: under 1,900 bytes).
#[test]
fn the_rollhold_line() {
    let mut s = MicroSnapshot::default();
    for (c, v) in [
        (C_RH_SEEN, 1000u64),
        (C_RH_ROLLED, 200),
        (C_RH_VSUM, 200 * 4123),
        (C_RH_DSUM, 200 * 1250),
        (C_RH_NOT, 100),
        (C_RH_NOT + 1, 50),
        (C_RH_NOT + 2, 150),
        (C_RH_NOT + 3, 300),
        (C_RH_NOT + 4, 20),
        (C_RH_NOT + 5, 30),
        (C_RH_NOT + 6, 40),
        (C_RH_NOT + 7, 110),
        (C_RH_AGAIN, 110),
        (C_RH_GONE, 85),
        (C_KIND + Kind::DeferredWait as usize, 400),
        (C_KIND + Kind::StuckLine as usize, 3),
    ] {
        s.cells[c] = v;
    }
    assert_eq!(WHYS, 8);
    assert_eq!(WHY_NAMES.len(), WHYS);
    assert_eq!(
        RollholdLine(&s).to_string(),
        "line-bound helped car-steps examined 1000: rolled 200 (end speed mean 41.23 m/dt, distance left to the line mean 1.250 m); not rolled: line never in stop mode 100, inside need 50, would stop / end state fails 150, beyond reach (not near its stop) 300, slower than today 20, red mark (redline) 30, released by unblock 40, rolled last step, block lasted (exact stop) 110; rolled cars at their next step: line blocked again 110, block gone 85; stopped-at-the-line hand-offs: deferred wait bit 400, stuck stop line 3"
    );
    let s = MicroSnapshot {
        cells: [u64::MAX; CELLS],
        ..MicroSnapshot::default()
    };
    let n = format!(
        "micro_step rollhold hour (game min 4294967295 -> 4294967295): {}",
        RollholdLine(&s)
    )
    .len();
    assert!(n < 1_900, "{n}");
}
