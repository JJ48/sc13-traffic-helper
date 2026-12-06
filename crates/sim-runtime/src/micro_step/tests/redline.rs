//! §36.52: host tests of the rule `redline` (the red marks of the stop
//! query `0x730176`, their expiry with the sub-step, R1's three cases, the
//! leader-bound count, the parse rules and the line).

use super::*;
use crate::micro_step::redline::{
    Red, RedMarks, RedlineLine, S_AGENT, S_SERIAL, SETS, SLOTS, WAYS, on_stop, set_of,
};

/// Agents of one set, `n` of them, from `start` on (4-byte aligned).
fn same_set(n: usize, start: u32) -> Vec<u32> {
    let want = set_of(start);
    (0..)
        .map(|i: u32| start + 4 * i)
        .filter(|a| set_of(*a) == want)
        .take(n)
        .collect()
}

/// A mark counts only in the sub-step of its serial; an older one is
/// `Older`; another agent's is not seen; a re-mark takes the agent's own
/// slot; a set full of this sub-step's marks refuses the next agent until
/// the next sub-step.
#[test]
fn the_mark_lives_one_sub_step() {
    static T: RedMarks = RedMarks::new();
    assert_eq!((SETS, WAYS, SLOTS), (4096, 4, 16_384));
    assert_eq!(core::mem::size_of::<RedMarks>(), 128 * 1024, ".bss");
    assert_eq!(core::mem::align_of::<RedMarks>(), 32, "a set on one line");
    let a = 0x0100_0000u32;
    let b = 0x0100_0200u32;
    assert_eq!(T.red(a, 5), Red::None);
    assert!(T.mark(a, 5));
    assert_eq!(T.red(a, 5), Red::Now);
    assert_eq!(T.red(a, 6), Red::Older, "the next sub-step");
    assert_eq!(T.red(a, 4), Red::Older, "any other serial");
    assert_eq!(T.red(b, 5), Red::None, "another agent");
    assert_eq!(T.red(0, 5), Red::None);
    // Re-marked in sub-step 6: the same slot, no second one.
    assert!(T.mark(a, 6));
    assert_eq!(T.red(a, 6), Red::Now);
    assert_eq!(T.set(a).len(), WAYS);
    let own: Vec<_> = T
        .set(a)
        .iter()
        .filter(|w| w[S_AGENT].load(Ordering::Relaxed) == a)
        .collect();
    assert_eq!(own.len(), 1);
    assert_eq!(own[0][S_SERIAL].load(Ordering::Relaxed), 6);
    // A full set.
    T.clear();
    let v = same_set(WAYS + 1, 0x0200_0000);
    for x in &v[..WAYS] {
        assert!(T.mark(*x, 9));
    }
    assert!(!T.mark(v[WAYS], 9), "full of this sub-step's marks");
    assert_eq!(T.red(v[WAYS], 9), Red::None);
    for x in &v[..WAYS] {
        assert_eq!(T.red(*x, 9), Red::Now);
    }
    // The next sub-step: the old marks are free slots.
    assert!(T.mark(v[WAYS], 10));
    assert_eq!(T.red(v[WAYS], 10), Red::Now);
    assert_eq!(T.red(v[0], 10), Red::None, "its slot was taken over");
    assert_eq!(T.red(v[1], 10), Red::Older);
    // An older mark of the agent itself is found even behind a free slot.
    T.clear();
    assert!(T.mark(v[0], 3));
    assert!(T.mark(v[1], 3));
    assert_eq!(T.set(v[1])[1][S_AGENT].load(Ordering::Relaxed), v[1]);
    T.set(v[1])[0][S_AGENT].store(0, Ordering::Relaxed);
    assert!(T.mark(v[1], 4));
    assert_eq!(T.set(v[1])[0][S_AGENT].load(Ordering::Relaxed), 0);
    let n = T
        .set(v[1])
        .iter()
        .filter(|w| w[S_AGENT].load(Ordering::Relaxed) == v[1])
        .count();
    assert_eq!(n, 1, "no duplicate");
    T.clear();
    assert!(
        T.sets
            .iter()
            .flat_map(|s| s.0.iter().flatten())
            .all(|w| w.load(Ordering::Relaxed) == 0)
    );
}

/// The site-1 body: leg 0 marks, another leg counts, an implausible agent
/// or serial 0 is "not stored".
#[test]
fn the_stop_body_marks_leg_0_only() {
    static T: RedMarks = RedMarks::new();
    static C: MicroCells = MicroCells::new();
    let a = 0x0100_0000u32;
    on_stop(&T, &C, a, 1, 7);
    assert_eq!(T.red(a, 7), Red::Now);
    on_stop(&T, &C, a + 0x200, 3, 7);
    assert_eq!(T.red(a + 0x200, 7), Red::None, "leg 2: not marked");
    on_stop(&T, &C, a + 0x400, 0, 7);
    assert_eq!(T.red(a + 0x400, 7), Red::None, "counter 0: leg -1");
    on_stop(&T, &C, 0x10, 1, 7);
    on_stop(&T, &C, a + 0x600, 1, 0);
    assert_eq!(T.red(a + 0x600, 0), Red::None);
    assert_eq!(
        (C.get(C_RL_MARKED), C.get(C_RL_OTHER_LEG), C.get(C_RL_FULL)),
        (1, 2, 2)
    );
}

fn line_car(m: &FakeMem, a: u32, rec: u32, e: u32) {
    veh(m);
    car(m, a, rec, e, 7);
    // Bits 0 and 4: bound to its stop line, moving.
    m.wr(a + f::FLAGS, 0x11);
    m.f(a + f::V, 300.0);
    m.f(a + f::GAP, 30.0);
}

fn arm(x: &Micro<'_>, rules: u32) {
    x.arm(&MicroConfig {
        mode: MicroMode::On,
        target: 1.0 / 90.0,
        rules,
        ..MicroConfig::OFF
    });
}

/// R1's three cases for a line-bound car: marked red in this sub-step
/// (helped), not marked (left to the game), marked in an older sub-step
/// (left, counted apart); without the rule the car is helped either way.
#[test]
fn r1_helps_a_line_bound_car_only_at_a_red_light() {
    let x = micro!();
    let m = FakeMem::default();
    let (a, rec, e) = (0x0100_0000u32, 0x0200_0000u32, 0x0400_0014u32);
    let orig = || {};
    arm(&x, RULES_DEFAULT | RULE_REDLINE);
    assert_eq!(
        x.state.rules.load(Ordering::Relaxed),
        RULES_DEFAULT | RULE_REDLINE
    );
    // Not marked: the game's coarse step, nothing written.
    line_car(&m, a, rec, e);
    assert!(!x.r1_at(&m, &orig, VEH, a, rec, e, 5));
    assert_eq!(m.get_f(a + f::V), 300.0, "nothing written");
    assert_eq!((x.cells.get(C_RL_LEFT), x.cells.get(C_RL_LEFT_OLD)), (1, 0));
    assert_eq!(x.cells.get(C_SEL + Bind::Line as usize), 0);
    assert_eq!(x.cells.get(C_LINE_SKIP), 0, "not the noline cell");
    // Marked in this sub-step: helped as today.
    assert!(x.red.mark(a, 6));
    assert!(x.r1_at(&m, &orig, VEH, a, rec, e, 6));
    assert_eq!(x.cells.get(C_RL_HELPED), 1);
    assert_eq!(x.cells.get(C_SEL + Bind::Line as usize), 1);
    assert_ne!(m.get_f(a + f::V), 300.0, "the hand-off written");
    // The mark of sub-step 6 in sub-step 7: left, counted as older.
    line_car(&m, a, rec, e);
    assert!(!x.r1_at(&m, &orig, VEH, a, rec, e, 7));
    assert_eq!(m.get_f(a + f::V), 300.0);
    assert_eq!((x.cells.get(C_RL_LEFT), x.cells.get(C_RL_LEFT_OLD)), (1, 1));
    // Without the rule: helped, no redline cell moves.
    arm(&x, RULES_DEFAULT);
    line_car(&m, a, rec, e);
    assert!(x.r1_at(&m, &orig, VEH, a, rec, e, 8));
    for c in C_RL_MARKED..CELLS {
        assert_eq!(x.cells.get(c), 0, "cell {c}");
    }
    // The arm forgot the marks.
    assert_eq!(x.red.red(a, 6), Red::None);
    // A leader-bound car without a line is helped as before.
    arm(&x, RULES_DEFAULT | RULE_REDLINE);
    line_car(&m, a, rec, e);
    m.wr(a + f::FLAGS, 0x5);
    m.f(a + f::GAP, 200.0);
    assert!(x.r1_at(&m, &orig, VEH, a, rec, e, 9));
    for c in C_RL_MARKED..CELLS {
        assert_eq!(x.cells.get(c), 0, "cell {c}");
    }
}

/// A leader-bound helped car with a blocked line in view is unchanged; it
/// is counted by red / not red and by whether the line won a small step.
#[test]
fn leader_bound_with_a_line_in_view_is_counted() {
    let x = micro!();
    let m = FakeMem::default();
    let (a, rec, e) = (0x0100_0000u32, 0x0200_0000u32, 0x0400_0014u32);
    let orig = || {};
    let lead = |line: f32, gap: f32| {
        line_car(&m, a, rec, e);
        m.wr(a + f::FLAGS, 0x5);
        m.f(a + f::GAP, gap);
        m.f(a + f::LINE, line);
    };
    // The same car with and without the rule: the same hand-off.
    arm(&x, RULES_DEFAULT);
    lead(20.0, 200.0);
    assert!(x.r1_at(&m, &orig, VEH, a, rec, e, 3));
    let v_without = m.get_f(a + f::V);
    arm(&x, RULES_DEFAULT | RULE_REDLINE);
    // Not red, the line (20 m) nearer than the leader (200 m): it wins.
    lead(20.0, 200.0);
    assert!(x.r1_at(&m, &orig, VEH, a, rec, e, 3));
    assert_eq!(m.get_f(a + f::V), v_without, "unchanged");
    // Red, the line wins.
    lead(20.0, 200.0);
    assert!(x.red.mark(a, 4));
    assert!(x.r1_at(&m, &orig, VEH, a, rec, e, 4));
    // Red, the leader (10 m) nearer than the line (500 m): no win.
    lead(500.0, 10.0);
    assert!(x.red.mark(a, 5));
    assert!(x.r1_at(&m, &orig, VEH, a, rec, e, 5));
    // Not red, no win.
    lead(500.0, 10.0);
    assert!(x.r1_at(&m, &orig, VEH, a, rec, e, 6));
    // No line in view: not counted.
    lead(f32::MAX, 10.0);
    assert!(x.r1_at(&m, &orig, VEH, a, rec, e, 7));
    assert_eq!(
        (
            x.cells.get(C_RL_LEAD_RED),
            x.cells.get(C_RL_LEAD_WIN_RED),
            x.cells.get(C_RL_LEAD_NOT),
            x.cells.get(C_RL_LEAD_WIN_NOT),
        ),
        (2, 1, 2, 1)
    );
    assert_eq!(
        x.cells.get(C_RL_HELPED) + x.cells.get(C_RL_LEFT) + x.cells.get(C_RL_LEFT_OLD),
        0
    );
}

/// The run's `line_won`: set when the line wins a small step.
#[test]
fn line_won_marks_a_line_win() {
    let m = FakeMem::default();
    let (a, rec, e) = (0x0100_0000u32, 0x0200_0000u32, 0x0400_0014u32);
    line_car(&m, a, rec, e);
    let o = run(&Micro::inputs(&m, VEH, a, rec, Bind::Line, 6));
    assert!(o.line_won);
    m.wr(a + f::FLAGS, 0x5);
    m.f(a + f::GAP, 10.0);
    let mut i = Micro::inputs(&m, VEH, a, rec, Bind::Leader, 6);
    i.line = 500.0;
    assert!(!run(&i).line_won);
    i.line = f32::MAX;
    assert!(!run(&i).line_won);
}

/// The name, its bit, `all`, the list shown, and the refusal with `noline`
/// verbatim.
#[test]
fn redline_parses_and_refuses_noline() {
    assert_eq!(RULE_REDLINE, 1 << 14, "after freecount");
    assert_eq!(parse_rules("redline"), Ok(RULE_REDLINE));
    assert_eq!(
        parse_rules("gen,path,flags,REDLINE"),
        Ok(RULES_DEFAULT | RULE_REDLINE)
    );
    assert_eq!(RULES_ALL & RULE_REDLINE, 0, "not in all");
    assert_eq!(RULES_DEFAULT & RULE_REDLINE, 0, "not in the default");
    assert_ne!(RULES_KNOWN & RULE_REDLINE, 0);
    assert_eq!(
        RULES_NEED_GEN & RULE_REDLINE,
        0,
        "the serial is always kept"
    );
    assert_eq!(
        format!("{}", RuleList(RULES_DEFAULT | RULE_REDLINE)),
        "gen+path+flags+redline"
    );
    let cs = crate::car_step::CarStepConfig::default();
    let p = |pairs: &[(&str, &str)]| MicroConfig::from_env(env(pairs), false, &cs, false);
    let c = p(&[
        (MICRO_STEP_ENV, "0.0125"),
        (MICRO_RULES_ENV, "gen,path,flags,redline"),
    ])
    .unwrap();
    assert_eq!(c.rules, RULES_DEFAULT | RULE_REDLINE);
    assert_eq!(
        format!("{c}"),
        "on (small step 0.0125 dt), rules gen+path+flags+redline"
    );
    let c = p(&[(MICRO_STEP_ENV, "count"), (MICRO_RULES_ENV, "redline")]).unwrap();
    assert_eq!(c.rules, RULE_REDLINE, "count takes it too");
    for bad in [
        "redline,noline",
        "gen,path,flags,noline,redline",
        "NOLINE,Redline",
    ] {
        let e = p(&[(MICRO_STEP_ENV, "0.0125"), (MICRO_RULES_ENV, bad)]).unwrap_err();
        assert_eq!(e.problem, MicroEnvProblem::RulesRedlineNoline, "{bad}");
        assert_eq!(
            e.to_string(),
            format!(
                "SC13_MICRO_RULES={bad:?}: redline and noline together are refused (noline leaves every line-bound car to the game; redline helps the ones the stop query 0x730176 found at a red light)"
            )
        );
    }
    let e = p(&[(MICRO_RULES_ENV, "redline")]).unwrap_err();
    assert_eq!(e.problem, MicroEnvProblem::RulesAlone);
}

/// The line verbatim with an example, and its bound (every count at
/// `u64::MAX`: under 1,900 bytes).
#[test]
fn the_redline_line() {
    let mut s = MicroSnapshot::default();
    for (c, v) in [
        (C_RL_MARKED, 900u64),
        (C_RL_FULL, 2),
        (C_RL_OTHER_LEG, 40),
        (C_RL_HELPED, 700),
        (C_RL_LEFT, 300),
        (C_RL_LEFT_OLD, 50),
        (C_RL_LEAD_RED, 80),
        (C_RL_LEAD_WIN_RED, 30),
        (C_RL_LEAD_NOT, 60),
        (C_RL_LEAD_WIN_NOT, 10),
    ] {
        s.cells[c] = v;
    }
    let l = RedlineLine {
        s: &s,
        q: 5000,
        go: 4058,
    };
    assert_eq!(
        l.to_string(),
        "stop queries at 0x730176 5000 (stop 942); stop at leg 0: marked red 900, not stored 2; stop at another leg (not marked) 40; line-bound at 0x733ada: helped (red in this sub-step) 700, left to the game (not red) 350 (red in an older sub-step 50, no mark 300); leader-bound helped with a blocked line in view: red 80 (the line won a small step 30), not red 60 (the line won a small step 10)"
    );
    let s = MicroSnapshot {
        cells: [u64::MAX; CELLS],
        ..MicroSnapshot::default()
    };
    let l = RedlineLine {
        s: &s,
        q: u64::MAX,
        go: 0,
    };
    let n = format!("micro_step redline hour (game min 4294967295 -> 4294967295): {l}").len();
    assert!(n < 1_900, "{n}");
}

/// §36.54: the diagnostic `boxstep` (a predicted box leader's whole step
/// from the second small step on): its name, its need of `predict`, and
/// the path it gives.
#[test]
fn boxstep_parses_and_gives_the_whole_step_early() {
    use crate::micro_step::predict::{early, spread};
    assert_eq!(parse_rules("boxstep").unwrap(), RULE_BOXSTEP);
    assert_ne!(RULES_KNOWN & RULE_BOXSTEP, 0);
    assert_eq!(RULES_ALL & RULE_BOXSTEP, 0, "a diagnostic: not in all");
    let cs = crate::car_step::CarStepConfig::default();
    let p = |pairs: &[(&str, &str)]| MicroConfig::from_env(env(pairs), false, &cs, false);
    let c = p(&[
        (MICRO_STEP_ENV, "0.0125"),
        (MICRO_RULES_ENV, "gen,path,other,flags,predict,boxstep"),
    ])
    .unwrap();
    assert_eq!(
        c.rules,
        RULE_GEN | RULE_PATH | RULE_OTHER | RULE_FLAGS | RULE_PREDICT | RULE_BOXSTEP
    );
    assert_eq!(
        format!("{c}"),
        "on (small step 0.0125 dt), rules gen+path+other+flags+predict+boxstep"
    );
    for bad in ["boxstep", "gen,path,flags,boxstep", "gen,other,BOXSTEP"] {
        let e = p(&[(MICRO_STEP_ENV, "0.0125"), (MICRO_RULES_ENV, bad)]).unwrap_err();
        assert_eq!(
            e.problem,
            MicroEnvProblem::RulesBoxstepNeedsPredict,
            "{bad}"
        );
        assert_eq!(
            e.to_string(),
            format!(
                "SC13_MICRO_RULES={bad:?}: boxstep needs predict (it changes only the path of a predicted junction-box leader)"
            )
        );
    }
    // The path: nothing in the first small step, then the whole travel;
    // equal to the spread path's end value at the step's end and never
    // below it inside the step.
    let (s, k) = (12.0f32, 6u32);
    let e = early(s, k);
    let l = spread(s, k);
    assert_eq!(e[0], 0.0);
    for j in 1..k as usize {
        assert_eq!(e[j], s, "{j}");
        assert!(e[j] >= l[j], "{j}");
    }
    for x in e.iter().skip(k as usize) {
        assert_eq!(*x, 0.0, "beyond k");
    }
    assert_eq!(
        early(s, 1),
        [0.0; MAX_K as usize],
        "one small step: no early part"
    );
}

/// §36.55: `boxexact`: its name and its need of `predict`; the exact
/// mapping on equal tables, the share of the own travel when the
/// follower's table cannot be used, and the leftover past the curve end.
#[test]
fn boxexact_parses_and_maps_a_box_leaders_travel() {
    use crate::micro_step::predict::{BOX_SHARE, CURVE_NEAR, box_travel, box_travel2, param_of};
    assert_eq!(parse_rules("boxexact").unwrap(), RULE_BOXEXACT);
    assert_ne!(RULES_KNOWN & RULE_BOXEXACT, 0);
    assert_eq!(
        RULES_ALL & RULE_BOXEXACT,
        0,
        "not in all until it is scored"
    );
    let cs = crate::car_step::CarStepConfig::default();
    let p = |pairs: &[(&str, &str)]| MicroConfig::from_env(env(pairs), false, &cs, false);
    let c = p(&[
        (MICRO_STEP_ENV, "0.0125"),
        (MICRO_RULES_ENV, "gen,path,other,flags,predict,boxexact"),
    ])
    .unwrap();
    assert_ne!(c.rules & RULE_BOXEXACT, 0);
    for bad in ["boxexact", "gen,path,flags,boxexact"] {
        let e = p(&[(MICRO_STEP_ENV, "0.0125"), (MICRO_RULES_ENV, bad)]).unwrap_err();
        assert_eq!(
            e.problem,
            MicroEnvProblem::RulesBoxexactNeedsPredict,
            "{bad}"
        );
        assert_eq!(
            e.to_string(),
            format!(
                "SC13_MICRO_RULES={bad:?}: boxexact needs predict (it changes only how a predicted junction-box leader's travel is taken)"
            )
        );
    }
    // A 20 m curve in ten equal segments, and one with unequal segments.
    let even: [f32; 10] = core::array::from_fn(|i| 2.0 * (i as f32 + 1.0));
    let bent: [f32; 10] = [1.0, 2.5, 4.5, 7.0, 9.5, 12.0, 14.5, 16.5, 18.5, 20.0];
    // The inverse of the arc.
    for &s in &[0.0f32, 0.5, 2.0, 7.3, 19.9, 20.0] {
        let u = param_of(s, &bent);
        let back = crate::delay_count::arc_at(u, &|i| bent[i]);
        assert!((back - s).abs() < 1e-4, "{s}: {u} -> {back}");
    }
    assert_eq!(param_of(-1.0, &bent), 0.0);
    assert_eq!(param_of(f32::NAN, &bent), 0.0);
    assert_eq!(param_of(25.0, &bent), 1.0);
    // Equal tables: one for one inside the curve (the old bound gives the
    // same), and the leftover goes on at the share instead of being cut.
    let (t, ho) = box_travel2(&even, &even, 0.25, 6.0).unwrap();
    assert!((t - 6.0).abs() < 1e-4 && !ho, "{t}");
    let (t0, _) = box_travel(&even, &even, 0.25, 6.0).unwrap();
    assert!((t - t0).abs() < 1e-4);
    let (t, ho) = box_travel2(&even, &even, 0.8, 10.0).unwrap();
    assert!(ho);
    assert!((t - (4.0 + 6.0 * BOX_SHARE)).abs() < 1e-4, "{t}");
    let (t0, ho0) = box_travel(&even, &even, 0.8, 10.0).unwrap();
    assert!(
        ho0 && (t0 - 4.0).abs() < 1e-4,
        "the old bound stops at the curve end"
    );
    // Unequal tables of the same length: the follower's own arc between
    // the two parameters, kept inside `[BOX_SHARE, 1]` of the leader's own
    // travel, and never below the old lower bound.
    let (mut inside, mut clamped) = (0, 0);
    for &(u, ds) in &[
        (0.05f32, 3.0f32),
        (0.3, 5.0),
        (0.55, 4.0),
        (0.0, 12.0),
        (0.0, 0.9),
        (0.42, 1.0),
        (0.9, 1.0),
    ] {
        let (t, _) = box_travel2(&bent, &even, u, ds).unwrap();
        let (lo, _) = box_travel(&bent, &even, u, ds).unwrap();
        assert!(t + 1e-4 >= lo, "{u} {ds}: {t} < {lo}");
        let u1 = param_of(crate::delay_count::arc_at(u, &|i| bent[i]) + ds, &bent);
        let exact = crate::delay_count::arc_at(u1, &|i| even[i])
            - crate::delay_count::arc_at(u, &|i| even[i]);
        let want = exact.clamp(ds * BOX_SHARE, ds);
        assert!((t - want).abs() < 1e-3, "{u} {ds}: {t} against {want}");
        assert!(
            t <= ds + 1e-4 && t + 1e-4 >= ds * BOX_SHARE,
            "{u} {ds}: {t}"
        );
        if (exact - want).abs() < 1e-4 {
            inside += 1;
        } else {
            clamped += 1;
        }
    }
    assert!(
        inside > 0 && clamped > 0,
        "both the mapping and the clamp ran"
    );
    // The follower's table is of another length (beyond CURVE_NEAR) or
    // failed its checks: the share of the leader's own travel, where the
    // old bound is a wall (a far longer table) or a ratio bound.
    let long: [f32; 10] = core::array::from_fn(|i| 9.0 * (i as f32 + 1.0));
    let mut bad = even;
    bad[4] = f32::NAN;
    for tf in [&long, &bad] {
        assert!(box_travel(&even, tf, 0.25, 6.0).is_none());
        let (t, ho) = box_travel2(&even, tf, 0.25, 6.0).unwrap();
        assert!((t - 6.0 * BOX_SHARE).abs() < 1e-4 && !ho, "{t}");
    }
    let near: [f32; 10] = core::array::from_fn(|i| 2.0 * CURVE_NEAR * 0.99 * (i as f32 + 1.0));
    let off: [f32; 10] = core::array::from_fn(|i| 2.0 * CURVE_NEAR * 1.05 * (i as f32 + 1.0));
    let (t, _) = box_travel2(&even, &near, 0.25, 6.0).unwrap();
    assert!(
        (t - 6.0).abs() < 1e-4,
        "a longer follower's arc is cut to the own travel: {t}"
    );
    let (t, _) = box_travel2(&even, &off, 0.25, 6.0).unwrap();
    assert!(
        (t - 6.0 * BOX_SHARE).abs() < 1e-4,
        "beyond the ratio: the share: {t}"
    );
    // The leader's own table, its parameter or its travel fail: a wall.
    assert!(box_travel2(&bad, &even, 0.25, 6.0).is_none());
    assert!(box_travel2(&even, &even, 1.5, 6.0).is_none());
    assert!(box_travel2(&even, &even, 0.25, f32::NAN).is_none());
    assert!(box_travel2(&even, &even, 0.25, -1.0).is_none());
    // Nothing to travel: 0, no hand-over.
    assert_eq!(box_travel2(&even, &even, 0.25, 0.0), Some((0.0, false)));
}
