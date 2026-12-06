//! §36.49: host tests of the rules `lane`, `lanelead`, `startpredict`,
//! `why`, `free` and `freecount`.

use super::*;

/// `[lo, hi)` from the tests' generator.
fn range(g: &mut Rng, lo: f32, hi: f32) -> f32 {
    lo + (hi - lo) * g.next()
}

/// A lane-change curve as `0x71f860` builds it (Q18 §1): x `(0, 0.2·Lc,
/// 0.6·Lc, Lc)`, y `(0, 0, w, w)`, the table of 10 cumulative chord
/// lengths at `t = 0.1 .. 1` (`0x6c68e0`), and the arc so far `s0`.
pub(super) fn curve(lc: f32, w: f32, s0: f32) -> Chord {
    let p = |t: f64| {
        let u = 1.0 - t;
        let (lc, w) = (f64::from(lc), f64::from(w));
        let x = 3.0 * u * u * t * 0.2 * lc + 3.0 * u * t * t * 0.6 * lc + t * t * t * lc;
        let y = 3.0 * u * t * t * w + t * t * t * w;
        (x, y)
    };
    let mut tab = [0.0f32; 10];
    let (mut acc, mut prev) = (0.0f64, p(0.0));
    for (i, d) in tab.iter_mut().enumerate() {
        let q = p(0.1 * (i + 1) as f64);
        acc += ((q.0 - prev.0).powi(2) + (q.1 - prev.1).powi(2)).sqrt();
        *d = acc as f32;
        prev = q;
    }
    Chord {
        s0,
        tab,
        x: [0.0, 0.2 * lc, 0.6 * lc, lc],
    }
}

/// Writes curve `c` into the agent at `a`.
pub(super) fn put_curve(m: &FakeMem, a: u32, c: &Chord) {
    m.f(a + f::LC_S0, c.s0);
    for (i, t) in c.tab.iter().enumerate() {
        m.f(a + f::LC_TAB + 4 * i as u32, *t);
    }
    for (i, x) in c.x.iter().enumerate() {
        m.f(a + f::LC_X + 4 * i as u32, *x);
    }
}

/// Q18 §1b: the chord per small step lies between 0.69 and 1.085 of the
/// arc (the table floor 0.912 for long curves), never backward; the
/// checks refuse curves that are not `0x71f860`'s.
#[test]
fn the_chord_of_the_lane_step() {
    for (lc, w, lo, hi) in [(7.5f32, 5.0f32, 0.66f32, 1.09f32), (80.0, 3.5, 0.88, 1.09)] {
        let c0 = curve(lc, w, 0.0);
        assert!(c0.valid(), "{c0:?}");
        let (mut mn, mut mx) = (f32::MAX, 0.0f32);
        let mut s0 = 0.0f32;
        while s0 + 0.05 < c0.tab[9] {
            let c = Chord { s0, ..c0 };
            let d = c.chord(0.05);
            assert!(d >= 0.0);
            mn = mn.min(d / 0.05);
            mx = mx.max(d / 0.05);
            s0 += 0.01;
        }
        assert!(
            mn >= lo && mn <= lo + 0.1 && mx <= hi,
            "{lc} {w}: {mn} {mx}"
        );
        // Cumulatively never ahead of the arc (Q18 §1d).
        let mut s = 0.0f32;
        while s < c0.tab[9] {
            assert!(c0.chord(s) <= s + 1e-4, "{s}");
            s += 0.1;
        }
        // Past the end: the chord to the end plus the arc.
        let end = c0.tab[9];
        assert!((c0.chord(end + 2.0) - (lc + 2.0)).abs() < 1e-3);
    }
    let good = curve(10.0, 5.0, 1.0);
    let mut bad = good;
    bad.x[1] = 3.0;
    assert!(!bad.valid());
    let mut bad = good;
    bad.tab[4] = bad.tab[3];
    assert!(!bad.valid());
    let mut bad = good;
    bad.s0 = good.tab[9] + 0.5;
    assert!(!bad.valid());
    let mut bad = good;
    bad.tab[9] = f32::NAN;
    assert!(!bad.valid());
    let mut bad = good;
    bad.x[3] = 0.0;
    assert!(!bad.valid());
    // The bounds bracket the move and finish only near the end.
    let long = curve(80.0, 5.0, 1.0);
    let o = Own::new(long, 100.0, A, VMAX, H);
    assert!(!o.may_finish);
    for s in [0.0f32, 0.3, 1.0, 3.0] {
        let ch = long.chord(s);
        assert!(o.lower(s) <= ch && ch <= o.upper(s), "{s}");
    }
    assert!(Own::new(good, 100.0, A, VMAX, H).may_finish, "a 10 m curve");
    assert!(
        Own::new(
            Chord {
                s0: long.tab[9] - 1.0,
                ..long
            },
            100.0,
            A,
            VMAX,
            H
        )
        .may_finish
    );
    // A car above its top speed keeps at most `v` (`0x71db30` only brakes
    // it), so the bound is `h·v`, not `h·vmax` (gate of 1888278): a step
    // that `h·vmax` would not finish but `h·v` does may finish.
    let v_over = VMAX * 3.0;
    let big = curve(H * VMAX * 4.0, 5.0, 1.0);
    assert!(big.valid());
    let near = Chord {
        s0: big.tab[9] - H * (VMAX * 2.0),
        ..big
    };
    assert!(near.s0 > 0.0, "the test curve is long enough");
    assert!(!Own::new(near, VMAX, A, VMAX, H).may_finish);
    assert!(Own::new(near, v_over, A, VMAX, H).may_finish);
}

/// One fine small step of a leader-bound car at `h'` (`run` with `k =
/// 1`), from link position `pos` with the leader's travel `lt` so far.
fn fine_piece(i: &Inputs, v: f32, g: f32, hold: Option<f32>) -> Outcome {
    let mut p = *i;
    p.v = v;
    p.gap = g;
    p.k = 1;
    p.h = i.h / i.k as f32;
    p.hold = hold;
    p.use_path = true;
    p.path = [0.0; MAX_K as usize];
    p.own = None;
    run(&p)
}

/// §36.49 `lane`, over random states: a car in its own lane change whose
/// step cannot finish the change, helped with the chord as its position,
/// ends where the fine step from the same state (each small step moved by
/// the lane step's chord, which telescopes) leaves it, within the chord
/// tolerance, and never ahead of it beyond it.
#[test]
fn own_lane_change_is_the_fine_step() {
    let mut g = Rng(0x4c41_4e45);
    let (mut n, mut flips, mut worst, mut ahead) = (0, 0, 0.0f32, f32::MIN);
    for _ in 0..4000 {
        let lc = range(&mut g, 7.5, 250.0);
        let w = range(&mut g, 3.0, 5.0);
        let c0 = curve(lc, w, 0.0);
        let c = Chord {
            s0: range(&mut g, 0.0, c0.tab[9]),
            ..c0
        };
        let v = range(&mut g, 10.0, VMAX);
        let own = Own::new(c, v, A, VMAX, H);
        if own.may_finish {
            continue;
        }
        let k = 6;
        let hp = H / k as f32;
        // The leader: standing, at constant speed or braking to a stop.
        let lv = range(&mut g, 0.0, VMAX);
        let kind = (g.next() * 3.0) as u32;
        let mut path = [0.0f32; MAX_K as usize];
        let mut lvj = lv;
        for j in 1..=k as usize {
            let step = match kind {
                0 => 0.0,
                1 => hp * lv,
                _ => {
                    lvj = (lvj - D * hp).max(0.0);
                    hp * lvj
                }
            };
            path[j] = path[j - 1] + step;
        }
        let mut i = inputs(v, Bind::Leader, range(&mut g, 0.0, 60.0), k);
        i.use_path = true;
        i.path = path;
        i.hold = None;
        let mut ih = i;
        ih.own = Some(own);
        let o = run(&ih);
        let game_end = c.chord(o.s);
        // Fine: piece by piece, each moved by the chord of its arc.
        let (mut fv, mut arc, mut pos, mut hold) = (v, 0.0f32, 0.0f32, None);
        for lt in &path[..k as usize] {
            let gj = (i.gap + lt) - pos;
            let p = fine_piece(&i, fv, gj, hold);
            fv = p.v;
            hold = p.hold;
            arc += p.s;
            pos = c.chord(arc);
        }
        n += 1;
        let d = game_end - pos;
        if d.abs() > 0.01 {
            // The chord tolerance can flip a strict found test that the
            // fine step passes by less than it (a knife edge): the helper
            // then brakes on that small step, behind fine.
            flips += 1;
        }
        worst = worst.max(d.abs());
        ahead = ahead.max(d);
        assert!(
            d <= 3.0 * CHORD_TOL,
            "ahead of fine by {d}: lc {lc} w {w} s0 {} v {v} {kind}",
            c.s0
        );
    }
    assert!(n > 2000, "{n}");
    assert!(flips * 100 < n, "{flips} of {n}");
    assert!(ahead <= 3.0 * CHORD_TOL && worst < 1.0, "{ahead} {worst}");
}

/// The R1 body for a moving car in its own lane change: refused without
/// the rule, when the change began in this sub-step, when the curve fails
/// its checks, when the step may finish it; helped otherwise, with its
/// record the chord (lower bound) and the row marked.
#[test]
fn lane_rule_in_the_body() {
    let x = micro!();
    let m = FakeMem::default();
    veh(&m);
    let (a, rec, e) = (0x0100_0000u32, 0x0200_0000u32, 0x0400_0014u32);
    let cfg = |rules| MicroConfig {
        mode: MicroMode::On,
        target: 1.0 / 90.0,
        rules,
        ..MicroConfig::OFF
    };
    let c = curve(60.0, 5.0, 5.0);
    let setup = |m: &FakeMem| {
        car(m, a, rec, e, 9);
        m.wr(a + f::FLAGS, 0x5 | 0x2000);
        m.f(a + f::V, 300.0);
        m.f(a + f::GAP, 30.0);
        put_curve(m, a, &c);
    };
    // Without the rule: left to the game.
    x.arm(&cfg(RULES_DEFAULT));
    setup(&m);
    assert!(!x.r1_at(&m, &|| {}, VEH, a, rec, e, 5));
    assert_eq!(x.cells.get(C_LANE_SKIP), 1);
    // With it, but the previous sub-step's row (5) is not stamp - 1 = 6:
    // the change began in this sub-step.
    x.arm(&cfg(RULES_DEFAULT | RULE_LANE));
    setup(&m);
    assert!(!x.r1_at(&m, &|| {}, VEH, a, rec, e, 7));
    assert_eq!((x.cells.get(C_LN_NEW), x.cells.get(C_LANE_SKIP)), (1, 1));
    // Now its row of 7 has the bits: in 8 it is helped.
    setup(&m);
    let mut i = Micro::inputs(&m, VEH, a, rec, Bind::Leader, 6);
    let own = Own::new(c, 300.0, A, VMAX, H);
    i.own = Some(own);
    let o = run(&i);
    assert!(x.r1_at(&m, &|| {}, VEH, a, rec, e, 8));
    assert_eq!(x.cells.get(C_LN_OWN), 1);
    let lw = x.track.rows[9][T_LANE].load(Ordering::Relaxed);
    assert_ne!(lw & LANE_CHORD, 0);
    assert_ne!(lane_lc(lw), 0);
    // The record is the chord's lower bound of its own small steps.
    let r1 = f32::from_bits(x.track.rows[9][T_PATH].load(Ordering::Relaxed));
    assert_eq!(r1, own.lower(o.trace[0]));
    assert_eq!(m.get_f(a + f::V), o.s / H, "v_move = S / h: the arc");
    // A new curve (`+0x198 = 0`: a change that started in this sub-step
    // after one that finished in the previous C) is refused as new. (The
    // call in 12 is itself new: the row before it is of 8.)
    setup(&m);
    assert!(!x.r1_at(&m, &|| {}, VEH, a, rec, e, 12));
    setup(&m);
    m.f(a + f::LC_S0, 0.0);
    assert!(!x.r1_at(&m, &|| {}, VEH, a, rec, e, 13));
    assert_eq!(x.cells.get(C_LN_NEW), 3);
    // A bad curve; a step that may finish the change.
    setup(&m);
    assert!(x.r1_at(&m, &|| {}, VEH, a, rec, e, 14));
    setup(&m);
    m.f(a + f::LC_X + 4, 1.0);
    assert!(!x.r1_at(&m, &|| {}, VEH, a, rec, e, 15));
    assert_eq!(x.cells.get(C_LN_BAD), 1);
    setup(&m);
    m.f(a + f::LC_S0, c.tab[9] - 2.0);
    assert!(!x.r1_at(&m, &|| {}, VEH, a, rec, e, 16));
    assert_eq!(x.cells.get(C_LN_FINISH), 1);
}

/// `lanelead`: R2 records the frame `ds`; a moving follower of a changing
/// leader of this sub-step takes it (spread over the small steps, or the
/// leader's chord record capped at it); an implausible `ds` or no rule is
/// the wall; a standing follower in the leader's source lane is accepted.
#[test]
fn lanelead_takes_the_frame_ds() {
    let x = micro!();
    let m = FakeMem::default();
    veh(&m);
    x.arm(&MicroConfig {
        mode: MicroMode::On,
        target: 1.0 / 90.0,
        start: StartMode::On,
        rules: RULES_DEFAULT | RULE_OTHER | RULE_LANELEAD,
        ..MicroConfig::OFF
    });
    let (la, lrec, le) = (0x0100_0000u32, 0x0200_0000u32, 0x0400_0000u32);
    let (fa, frec, fe) = (0x0110_0000u32, 0x0210_0000u32, 0x0400_0014u32);
    car(&m, la, lrec, le, 3);
    car(&m, fa, frec, fe, 4);
    // The leader: free (left to the game), changing from lane 1 to 2.
    m.wr(la + f::FLAGS, 0x2000);
    m.f(la + f::V, 200.0);
    m.wr(la + f::LANES, (2 << 16) | (1 << 8) | 1);
    m.wr(fa + f::LEADER, 3);
    assert!(!x.r1_at(&m, &|| {}, VEH, la, lrec, le, 5));
    assert_eq!(x.track.rows[3][T_DS].load(Ordering::Relaxed), VBAR_NONE);
    let ds = 0.93 * H * 200.0;
    x.r2_ds(&m, la, ds.to_bits());
    assert_eq!(x.track.rows[3][T_DS].load(Ordering::Relaxed), ds.to_bits());
    let y = x.motion(&m, VEH, fa, fe, 5, 6, H);
    assert_eq!((y.why, y.rec), (LeadWhy::Known, false));
    assert_eq!(y.path, predict::spread(ds, 6));
    assert_eq!(x.cells.get(C_LN_LEAD), 1);
    // Implausible (more than 1.09 h v̄): the wall.
    x.track.rows[3][T_DS].store((1.2 * H * 200.0f32).to_bits(), Ordering::Relaxed);
    assert_eq!(x.motion(&m, VEH, fa, fe, 5, 6, H).why, LeadWhy::LaneChange);
    assert_eq!(x.cells.get(C_LN_DS_BAD), 1);
    x.track.rows[3][T_DS].store(ds.to_bits(), Ordering::Relaxed);
    // A row of an earlier sub-step: the wall (no prediction rule).
    assert_eq!(x.motion(&m, VEH, fa, fe, 6, 6, H).why, LeadWhy::LaneChange);
    // Without the rule: the wall.
    x.state
        .rules
        .store(RULES_DEFAULT | RULE_OTHER, Ordering::Relaxed);
    assert_eq!(x.motion(&m, VEH, fa, fe, 5, 6, H).why, LeadWhy::LaneChange);
    // The standing start: the follower in lane 1 = the leader's source.
    x.state
        .rules
        .store(RULES_DEFAULT | RULE_LANELEAD, Ordering::Relaxed);
    m.wr(fa + f::LANES, 1 << 16);
    let (p, _) = x.leader_path(&m, fa, 5, 6, H).unwrap();
    assert_eq!(p, predict::spread(ds, 6));
    assert_eq!(
        (x.cells.get(C_LN_LEAD_START), x.cells.get(C_LN_SRC)),
        (1, 1)
    );
    // In the target lane too; in a third lane: foreign.
    m.wr(fa + f::LANES, 2 << 16);
    assert!(x.leader_path(&m, fa, 5, 6, H).is_ok());
    m.wr(fa + f::LANES, 3 << 16);
    assert_eq!(x.leader_path(&m, fa, 5, 6, H), Err(StartWhy::Foreign));
    // Without the rule: refused as before.
    x.state.rules.store(RULES_DEFAULT, Ordering::Relaxed);
    m.wr(fa + f::LANES, 1 << 16);
    assert_eq!(x.leader_path(&m, fa, 5, 6, H), Err(StartWhy::LeaderLane));
}

/// The agent map of the fake memory with one node: key `key` for the
/// agent at `a` (node = `a - 4`).
pub(super) fn map_one(m: &FakeMem, key: u32, a: u32) {
    let buckets = 0x0500_0000u32;
    m.wr(VEH + 0x1d4, buckets);
    m.wr(VEH + 0x1d8, 8);
    m.wr(buckets + 32, u32::MAX);
    m.wr(buckets + 4 * (key % 8), a - 4);
    m.wr(a - 4, key);
}

/// `startpredict`: a standing follower whose leader has no row of this
/// sub-step is started on the leader's prediction; a waiting leader is a
/// wall; without the rule, refused (`row missing`). `why` counts a
/// waiting `not stepped` leader and reruns an own-lane-change refusal.
#[test]
fn startpredict_and_why() {
    use super::super::predict::p as pp;
    let x = micro!();
    let m = FakeMem::default();
    veh(&m);
    let (la, lrec, le) = (0x0100_0004u32, 0x0200_0000u32, 0x0400_0000u32);
    let (fa, frec, fe) = (0x0110_0000u32, 0x0210_0000u32, 0x0400_0014u32);
    let setup = |m: &FakeMem| {
        car(m, la, lrec, le, 3);
        car(m, fa, frec, fe, 4);
        map_one(m, 3, la);
        m.wr(la + f::LANES, 1 << 16);
        m.wr(la + f::FLAGS, 0);
        m.f(la + f::V, 60.0);
        m.f(la + pp::TGT, VMAX);
        m.f(la + pp::BRAKE, D * H);
        m.wr(la + pp::NEXT_LEG, 0x44);
        m.wr(fa + f::FLAGS, 0x5);
        m.f(fa + f::V, 0.0);
        m.f(fa + f::GAP, 0.05);
        m.wr(fa + f::LEADER, 3);
        m.wr(fa + f::LANES, 1 << 16);
    };
    let arm = |rules| {
        x.arm(&MicroConfig {
            mode: MicroMode::On,
            target: 1.0 / 90.0,
            start: StartMode::On,
            rules,
            ..MicroConfig::OFF
        });
    };
    arm(RULES_DEFAULT);
    setup(&m);
    assert!(!x.r1_at(&m, &|| {}, VEH, fa, frec, fe, 5));
    assert_eq!(x.cells.get(C_ST_WHY + StartWhy::Missing as usize), 1);
    arm(RULES_DEFAULT | RULE_STARTPRED);
    setup(&m);
    assert!(x.r1_at(&m, &|| {}, VEH, fa, frec, fe, 5), "started");
    assert_eq!(x.cells.get(C_SP_KIND), 1, "a coarse link mover");
    assert!(m.get_f(fa + f::V) > 0.5);
    // A waiting leader: the prediction's wall, refused.
    arm(RULES_DEFAULT | RULE_STARTPRED);
    setup(&m);
    m.wr(la + f::FLAGS, 1 << 7);
    assert!(!x.r1_at(&m, &|| {}, VEH, fa, frec, fe, 5));
    assert_eq!(x.cells.get(C_SP_WALL), 1);
    // why: the waiting leader of this sub-step without R2 (not stepped).
    arm(RULES_DEFAULT | RULE_WHY);
    setup(&m);
    m.wr(la + f::FLAGS, 1 << 7);
    assert!(!x.r1_at(&m, &|| {}, VEH, la, lrec, le, 6));
    assert!(!x.r1_at(&m, &|| {}, VEH, fa, frec, fe, 6));
    assert_eq!(x.cells.get(C_ST_WHY + StartWhy::NotStepped as usize), 1);
    assert_eq!(x.cells.get(C_WHY_NS_WAIT), 1);
    // why: an own lane change refused (no `lane`) behind a moving leader
    // of this sub-step: it would have started.
    arm(RULES_DEFAULT | RULE_WHY);
    setup(&m);
    assert!(!x.r1_at(&m, &|| {}, VEH, la, lrec, le, 7));
    x.r2(&m, la);
    m.wr(fa + f::FLAGS, 0x5 | 0x1000);
    assert!(!x.r1_at(&m, &|| {}, VEH, fa, frec, fe, 7));
    assert_eq!(x.cells.get(C_ST_EXCL + START_EXCL - 1), 1);
    assert_eq!((x.cells.get(C_WHY_RUN), x.cells.get(C_WHY)), (1, 1));
}

/// The fine step of a free car: `k` small steps of the free branch.
fn fine_free(i: &Inputs) -> (f32, f32) {
    let (mut v, mut s) = (i.v, 0.0f32);
    for _ in 0..i.k {
        let mut p = *i;
        p.v = v;
        p.k = 1;
        p.h = i.h / i.k as f32;
        let o = run(&p);
        v = o.v;
        s += o.s;
    }
    (s, v)
}

/// `free` / `freecount`: a free car whose envelope is at or below `+0x164`
/// takes the free small steps (the fine step's result, less than the
/// coarse move when it accelerates); above it, counted and left; a target
/// that is not the free branch's from these fields is refused; `freecount`
/// counts and writes nothing.
#[test]
fn free_car_takes_the_fine_steps() {
    use super::super::predict::p as pp;
    let x = micro!();
    let m = FakeMem::default();
    veh(&m);
    let (a, rec, e) = (0x0100_0000u32, 0x0200_0000u32, 0x0400_0014u32);
    let setup = |m: &FakeMem, hz: f32| {
        car(m, a, rec, e, 9);
        m.wr(a + f::FLAGS, 0);
        m.f(a + f::V, 100.0);
        m.f(a + pp::TGT, VMAX);
        m.f(a + pp::BRAKE, D * H);
        m.f(a + f::H, hz);
    };
    let arm = |rules| {
        x.arm(&MicroConfig {
            mode: MicroMode::On,
            target: 1.0 / 90.0,
            rules,
            ..MicroConfig::OFF
        });
    };
    arm(RULE_FREE);
    setup(&m, 500.0);
    let mut i = Micro::inputs(&m, VEH, a, rec, Bind::Block, 6);
    i.free = true;
    let (sf, vf) = fine_free(&i);
    assert!(x.r1_at(&m, &|| {}, VEH, a, rec, e, 5));
    assert!(
        (m.get_f(a + f::V) * H - sf).abs() < 1e-4,
        "S = the fine travel"
    );
    assert!(sf < H * (A * H + 100.0) - 1.5, "the Euler gain removed");
    x.r2(&m, a);
    assert_eq!(m.get_f(a + f::V), vf, "v_final");
    assert_eq!((x.cells.get(C_FR_FREE), x.cells.get(C_FR_WRITTEN)), (1, 1));
    // The envelope above +0x164: the fine step may bind it; left.
    setup(&m, 10.0);
    assert!(!x.r1_at(&m, &|| {}, VEH, a, rec, e, 6));
    assert_eq!(x.cells.get(C_FR_MAYBIND), 1);
    assert_eq!(m.get_f(a + f::V), 100.0);
    // A target that the free branch would not give from these fields.
    setup(&m, 500.0);
    m.f(a + pp::TGT, 200.0);
    assert!(!x.r1_at(&m, &|| {}, VEH, a, rec, e, 7));
    assert_eq!(x.cells.get(C_FR_REFUSED), 1);
    // freecount: counted, nothing written.
    arm(RULE_FREECOUNT);
    setup(&m, 500.0);
    assert!(!x.r1_at(&m, &|| {}, VEH, a, rec, e, 8));
    assert_eq!((x.cells.get(C_FR_FREE), x.cells.get(C_FR_WRITTEN)), (1, 0));
    assert!(
        x.cells.get(C_FR_DS_NEG) > 1500,
        "about 1.8 m less than the game"
    );
    assert_eq!(m.get_f(a + f::V), 100.0);
    // A bound or lane-changing car is not a free car.
    setup(&m, 500.0);
    m.wr(a + f::FLAGS, 0x2000);
    assert!(!x.r1_at(&m, &|| {}, VEH, a, rec, e, 9));
    assert_eq!(x.cells.get(C_FR_FREE), 1);
}

/// The rules line stays under the log limit and shows the cells.
#[test]
fn rules_line() {
    let big = RulesLine(&MicroSnapshot::all(u64::MAX)).to_string();
    let line = format!("micro_step rules hour (game min 1000000 -> 1000060): {big}");
    assert!(line.len() < 1900, "{} bytes", line.len());
    let z = RulesLine(&MicroSnapshot::default()).to_string();
    println!("micro_step rules hour (game min 600 -> 660): {z}");
    assert!(
        z.starts_with("own lane change: helped 0, standing examined 0"),
        "{z}"
    );
    assert!(z.contains("free cars: envelope <= H 0 (free steps - game: travel n/a m"));
}
