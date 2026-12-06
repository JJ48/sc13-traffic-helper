//! §36.60: host tests of the rule `arrive`: the step counts of the game's
//! own law, the proofs over random states against the fine step (rest in
//! the same game time within one small step, never past the stop, never
//! ahead of the fine step), the R1 wiring (selection, the hand-off to the
//! game's snap, the counters, the history note, the class-time outcome),
//! the exclusions, the parse rules and the line.

use super::*;
use crate::micro_step::arrive::{
    ArriveLine, END_NAMES, ENDS, End, MASK, WHY_NAMES, WHYS, Why, arrival, check,
};

/// Bits 0 and 18: the flags of a car A bound to its arrival stop.
const ARR: u32 = 0x0004_0001;

/// An arrival-stop car at `v`, `gap` for `k` small steps of `h / k`.
fn arr_inputs(v: f32, gap: f32, h: f32, k: u32) -> Inputs {
    let mut i = inputs(v, Bind::Arrive, gap, k);
    i.flags = ARR;
    i.h = h;
    i
}

/// The game's own steps of `h` from `v` at `gap` (A measures the gap again
/// at every step: `gap − s`; A17 sets stop mode, the brake block and
/// `0x71db30` are the code's [`law`] with the step's horizon, then the snap
/// and `ds = h·v'`, nothing held at the stop): the step (1-based) whose
/// snap brings the car to rest, and the travel after each step (at the
/// rest: the travel before it).
fn game_steps(v0: f32, gap0: f32, h: f32, dec: f32, n_max: u32) -> (Option<u32>, Vec<f32>) {
    let (mut v, mut s) = (v0, 0.0f32);
    let mut trace = Vec::new();
    for n in 1..=n_max {
        let mut i = arr_inputs(v, gap0 - s, h, 1);
        i.decel = dec;
        i.inv_d = 1.0 / dec;
        let hz = horizon(&i, v, h);
        let (v1, stop) = law(&i, v, h, hz, 0.0, true, gap0 - s);
        if stop && v1 <= 0.5 {
            trace.push(s);
            return (Some(n), trace);
        }
        v = v1;
        s += h * v;
        trace.push(s);
    }
    (None, trace)
}

/// The fixed counts of the brief, from the code's own law: from 96 m/dt at
/// 4.0 m the game's step brings the car to rest after 9 steps of 1/15 dt,
/// 8 of 1/30 and 13 of 1/90 (float32, D = 1800).
#[test]
fn the_game_law_counts() {
    let count = |h: f32| game_steps(96.0, 4.0, h, D, 100).0;
    assert_eq!(count(1.0 / 15.0), Some(9));
    assert_eq!(count(1.0 / 30.0), Some(8));
    assert_eq!(count(1.0 / 90.0), Some(13));
    // `run` with k = 1 is the game's own step: the brake block's law
    // (`law`) and the snap, with nothing held at the stop.
    let (_, tr) = game_steps(96.0, 4.0, 1.0 / 90.0, D, 100);
    assert!(tr.iter().all(|s| *s <= 4.0), "{tr:?}");
    // The helper's small steps at k = 1 are the game's step.
    for h in [1.0f32 / 15.0, 1.0 / 30.0, 1.0 / 90.0] {
        let (n, tr) = game_steps(96.0, 4.0, h, D, 100);
        let (mut v, mut s) = (96.0f32, 0.0f32);
        for (j, want) in tr.iter().enumerate() {
            let o = run(&arr_inputs(v, 4.0 - s, h, 1));
            assert_eq!(o.held, 0);
            assert_eq!(o.last_win, WIN_ARRIVE);
            if o.stop.is_some() {
                assert_eq!(Some(j as u32 + 1), n);
                break;
            }
            s += o.s;
            v = o.v;
            assert_eq!(s, *want, "step {j} of {h}");
        }
    }
}

/// The coarse horizon A uses for A18 (`gRes > H` → not stop mode).
fn coarse_h(i: &Inputs, v: f32) -> f32 {
    horizon(i, v, i.h)
}

/// The helper at one coarse step of `h` per frame with `k` small steps,
/// the coarse A deciding stop mode at each frame (A18 with the coarse
/// `H`; a car not in stop mode takes the game's coarse step): the rest
/// time (dt), the travel at each frame end, frames left to the game, and
/// how the rest was handed off.
struct Helped {
    /// The rest in small steps of `h / k` from the start.
    rest: Option<u32>,
    ends: Vec<f32>,
    left: u32,
    slow: bool,
    held: u32,
    max_s: f32,
}

fn helped(v0: f32, gap0: f32, h: f32, k: u32, dec: f32, frames: u32) -> Helped {
    let (mut v, mut s) = (v0, 0.0f32);
    let mut out = Helped {
        rest: None,
        ends: Vec::new(),
        left: 0,
        slow: false,
        held: 0,
        max_s: 0.0,
    };
    for m in 0..frames {
        let mut i = arr_inputs(v, gap0 - s, h, k);
        i.decel = dec;
        i.inv_d = 1.0 / dec;
        if i.gap > coarse_h(&i, v) {
            // Not in stop mode at the coarse A: the game's coarse step.
            out.left += 1;
            i.k = 1;
        }
        let o = run(&i);
        let x = crate::micro_step::arrive::handoff(h, &o);
        if let Some(st) = o.stop {
            assert_eq!(x.kind, Kind::GameSnaps);
            assert_eq!(x.v_move, 0.0);
            assert_eq!(x.v_final, None);
            out.rest = Some(m * k + st.piece);
            out.max_s = out.max_s.max(s + o.s);
            return out;
        }
        if x.kind == Kind::GameSnaps {
            // S/h <= 0.5 with bit 0: the game snaps at this step.
            out.slow = true;
            out.rest = Some((m + 1) * k);
            return out;
        }
        out.held += u32::from(x.clear_bit0 && o.bound);
        s += o.s;
        v = o.v;
        out.max_s = out.max_s.max(s);
        out.ends.push(s);
    }
    out
}

/// A random state of a car A has just bound to its arrival stop: `v`
/// skewed to slow cars, the gap within the coarse horizon (A18: in stop
/// mode), mostly at or above the braking distance at the cap
/// (`v²/(2·1.1·D)`, from where the game's law stops the car before the
/// stop), a fifth below it (the fine step passes the stop; the helper is
/// held at it), `D` varied.
fn random_state(r: &mut Rng) -> (f32, f32, f32) {
    let dec = if r.next() < 0.6 {
        D
    } else {
        1200.0 + 1200.0 * r.next()
    };
    let u = r.next();
    let v = 1.0 + 399.0 * u * u;
    let mut i = arr_inputs(v, 0.0, H, 6);
    i.decel = dec;
    i.inv_d = 1.0 / dec;
    let hi = coarse_h(&i, v);
    let lo = (v * v) / (2.2 * dec);
    let gap = if r.next() < 0.2 {
        lo * r.next()
    } else {
        lo + (hi - lo) * r.next()
    };
    (v, gap, dec)
}

/// The proofs over random states: with `arrive` at one step of 1/15 dt per
/// frame and six small steps the car is at rest in the same game time as
/// the fine step (1/90 dt) within one small step; it never passes the
/// stop; it is never further along than the fine step at a frame end.
#[test]
fn arrive_proofs_over_random_states() {
    let mut r = Rng(0x5eed_a441);
    let hf: f32 = 1.0 / 90.0;
    let (mut n, mut left, mut slow, mut exact, mut held) = (0u32, 0u32, 0u32, 0u32, 0u32);
    for _ in 0..600 {
        let (v, gap, dec) = random_state(&mut r);
        let (fine, ftr) = game_steps(v, gap, hf, dec, 2000);
        let Some(nf) = fine else {
            panic!("the fine step never rests: v {v} gap {gap} D {dec}");
        };
        let hlp = helped(v, gap, H, 6, dec, 300);
        let th = hlp
            .rest
            .unwrap_or_else(|| panic!("never rests: v {v} gap {gap}"));
        // Small steps of 1/90 dt: the fine step's steps.
        assert!(
            th.abs_diff(nf) <= 1,
            "rest at small step {th} against fine {nf} (v {v} gap {gap} D {dec}, slow {}, left {})",
            hlp.slow,
            hlp.left
        );
        if th == nf {
            exact += 1;
        }
        // Never past the stop.
        assert!(
            hlp.max_s <= gap * (1.0 + 1e-6) + 1e-6,
            "{} past {gap}",
            hlp.max_s
        );
        // Never ahead of the fine step at a frame end (six fine steps per
        // frame; the fine car at rest keeps its travel).
        for (m, sh) in hlp.ends.iter().enumerate() {
            let j = 6 * (m + 1);
            let sf = ftr.get(j - 1).or(ftr.last()).copied().unwrap_or(0.0);
            assert!(
                *sh <= sf + 1e-4 * (1.0 + sf),
                "frame {m}: helper {sh} ahead of fine {sf} (v {v} gap {gap} D {dec})"
            );
        }
        n += 1;
        held += u32::from(hlp.held > 0);
        left += hlp.left;
        slow += u32::from(hlp.slow);
    }
    assert_eq!(n, 600);
    // The states are where A binds the car: the coarse A keeps it in stop
    // mode on every later frame, and every rest is a rest inside a step.
    assert_eq!(left, 0, "frames left to the game's coarse step");
    assert_eq!(slow, 0, "slow hand-offs");
    assert!(exact >= 590, "same small step: {exact} of {n}");
    assert!(held >= 10, "states held at the stop: {held}");
}

/// Below the braking distance at the cap the game's law passes the stop
/// (the fine step too); the helper holds the travel at the stop and rests
/// in the same small step as the fine step (the speeds are the law's).
#[test]
fn a_car_too_close_is_held_at_the_stop() {
    let (v, gap) = (300.0f32, 10.0f32);
    let (fine, ftr) = game_steps(v, gap, 1.0 / 90.0, D, 500);
    let nf = fine.unwrap();
    assert!(
        ftr.last().copied().unwrap() > gap,
        "the fine step passes it"
    );
    let hlp = helped(v, gap, H, 6, D, 50);
    assert!(hlp.max_s <= gap, "{}", hlp.max_s);
    assert!(!hlp.slow);
    assert!(hlp.held > 0, "a frame ended held at the stop, still moving");
    assert!(hlp.rest.unwrap().abs_diff(nf) <= 1, "{:?} {nf}", hlp.rest);
    // Never ahead of the fine step at a frame end.
    for (m, sh) in hlp.ends.iter().enumerate() {
        assert!(*sh <= ftr[6 * (m + 1) - 1].max(*ftr.last().unwrap()));
    }
    let o = run(&arr_inputs(v, gap, H, 6));
    assert!(o.held > 0);
    assert!(o.s <= gap);
    // At the stop already (gap 0): no travel, the law's braking.
    let o = run(&arr_inputs(50.0, 0.0, H, 6));
    assert_eq!(o.s, 0.0);
    assert!(o.stop.is_some());
}

/// A car the coarse step put in stop mode but the fine step would not
/// (`H(h') < gap <= H(h)`): the small steps run free while the stop lies
/// beyond the small step's horizon, then bind it again.
#[test]
fn beyond_the_small_horizon_the_small_steps_run_free() {
    let v = 200.0f32;
    let i = arr_inputs(v, 0.0, H, 6);
    let (hc, hf) = (horizon(&i, v, H), horizon(&i, v, H / 6.0));
    assert!(hf < hc);
    let gap = 0.5 * (hf + hc);
    let o = run(&arr_inputs(v, gap, H, 6));
    assert!(o.any_free, "a small step ran free");
    assert!(o.v >= v * 0.5);
    // The fine step from the same state: the same free small steps.
    let (_, ftr) = game_steps(v, gap, H / 6.0, D, 6);
    assert!(
        (o.s - ftr[5]).abs() <= 1e-3 * (1.0 + ftr[5]),
        "{} {}",
        o.s,
        ftr[5]
    );
}

/// The selection tests on the bits.
#[test]
fn the_selection_bits() {
    let v = 96.0f32.to_bits();
    let g = 4.0f32.to_bits();
    assert!(arrival(ARR, v));
    assert!(!arrival(1 << 18, v), "bit 18 without stop mode");
    assert!(!arrival(1, v), "stop mode without bit 18");
    assert!(!arrival(ARR, 0), "standing");
    assert!(!arrival(ARR, (-1.0f32).to_bits()));
    assert_eq!(MASK, f::SEL_MASK & !(1 << 18));
    assert_eq!(MASK & (1 << 19 | 1 << 20), 1 << 19 | 1 << 20);
    assert_eq!(check(ARR, g, g), Ok(()));
    for bit in [1, 5, 6, 7, 8, 10, 17, 19, 20, 22] {
        assert_eq!(check(ARR | 1 << bit, g, g), Err(Why::Excluded), "bit {bit}");
    }
    assert_eq!(check(ARR | 4, g, g), Err(Why::Bound));
    assert_eq!(check(ARR | 16, g, g), Err(Why::Bound));
    assert_eq!(check(ARR | 1 << 12, g, g), Err(Why::LaneChange));
    assert_eq!(check(ARR | 1 << 13, g, g), Err(Why::LaneChange));
    assert_eq!(check(ARR, g, 4.5f32.to_bits()), Err(Why::Gap));
    assert_eq!(
        check(ARR, f32::NAN.to_bits(), f32::NAN.to_bits()),
        Err(Why::Gap)
    );
    assert_eq!(check(ARR, f32::MAX.to_bits(), f32::MAX.to_bits()), Ok(()));
    let inf = f32::INFINITY.to_bits();
    assert_eq!(check(ARR, inf, inf), Err(Why::Gap));
    let neg = (-0.25f32).to_bits();
    assert_eq!(check(ARR, neg, neg), Err(Why::Gap));
    assert_eq!(check(ARR, 0, 0), Ok(()));
    // `select()` itself is unchanged: bit 18 stays excluded there.
    assert_eq!(select(ARR, v, g), Select::No);
    assert_eq!(WHY_NAMES.len(), WHYS);
    assert_eq!(END_NAMES.len(), ENDS);
}

/// An arrival-stop car in the fake memory.
fn arr_car(m: &FakeMem, a: u32, rec: u32, e: u32, v: f32, gap: f32) {
    car(m, a, rec, e, 7);
    m.wr(a + f::FLAGS, ARR);
    m.f(a + f::V, v);
    m.f(a + f::GAP, gap);
    m.f(a + f::RES, gap);
}

fn arr_cfg(mode: MicroMode, rules: u32) -> MicroConfig {
    MicroConfig {
        mode,
        target: 1.0 / 90.0,
        rules,
        ..MicroConfig::OFF
    }
}

/// R1 with `arrive`: a moving car is handed off moving; a car brought to
/// rest gets `[A+0x15c] = 0` (the game's snap), nothing at R2, its flags
/// untouched; the counters, the history note and the class-time outcome.
#[test]
fn r1_helps_an_arrival_stop_car() {
    let x = micro!();
    let m = FakeMem::default();
    veh(&m);
    let (a, rec, e) = (0x0100_0000u32, 0x0200_0000u32, 0x0400_0014u32);
    arr_car(&m, a, rec, e, 96.0, 4.0);
    x.arm(&arr_cfg(MicroMode::On, RULES_DEFAULT | RULE_ARRIVE));
    let ran = core::cell::Cell::new(0);
    let orig = || ran.set(ran.get() + 1);
    let mut acc = history::Acc::default();
    assert!(x.r1_acc(&m, &orig, VEH, a, rec, e, 1, &mut acc));
    assert_eq!(ran.get(), 0);
    assert_eq!(
        crate::class_time::help_of(true, &acc),
        crate::class_time::H_HELPED
    );
    assert_ne!(acc.notes & history::HN_ARRIVE, 0, "the history note");
    let mut i = arr_inputs(96.0, 4.0, H, 6);
    i.stuck = 5.0;
    let o = run(&i);
    assert!(o.stop.is_none(), "96 at 4 m: still moving after one frame");
    let hx = handoff(H, &o);
    assert_eq!(hx.kind, Kind::Moving);
    assert_eq!(m.get_f(a + f::V), hx.v_move);
    assert_eq!(x.final_for(a), Some(o.v.to_bits()));
    assert_eq!(m.rd(a + f::FLAGS), ARR, "flags untouched");
    assert_eq!(m.get_f(rec + f::REC_TRIP), 1.5 + H);
    assert_eq!(x.cells.get(C_AR_SEEN), 1);
    assert_eq!(x.cells.get(C_AR_HELPED), 1);
    assert_eq!(x.cells.get(C_AR_END + End::Moving as usize), 1);
    assert_eq!(x.cells.get(C_KIND + Kind::Moving as usize), 1);
    assert_eq!(x.cells.get(C_AR_DSUM), scaled(4.0 - o.s, 1000.0));
    for b in 0..BINDS {
        assert_eq!(x.cells.get(C_SEL + b), 0, "not in the main selection");
    }
    x.r2(&m, a);
    assert_eq!(m.get_f(a + f::V), o.v);
    // Close to the stop and slow: at rest inside the step.
    arr_car(&m, a, rec, e, 3.0, 0.05);
    assert!(x.r1(&m, &orig, VEH, a, rec, e));
    let mut i = arr_inputs(3.0, 0.05, H, 6);
    i.stuck = 5.0;
    let o = run(&i);
    let st = o.stop.expect("at rest");
    assert_eq!(st.bind, Bind::Arrive);
    assert_eq!(m.get_f(a + f::V), 0.0, "[A+0x15c] = 0: the game's snap");
    assert_eq!(x.final_for(a), None, "nothing at R2");
    assert_eq!(m.rd(a + f::FLAGS), ARR, "bits 0 and 18 kept for RESSTOP");
    assert_eq!(m.get_f(a + f::STUCK), o.stuck);
    assert_eq!(x.cells.get(C_AR_END + End::Rest as usize), 1);
    assert_eq!(x.cells.get(C_KIND + Kind::GameSnaps as usize), 1);
    assert_eq!(x.cells.get(C_AR_REST_PIECE), st.piece);
    assert_eq!(x.cells.get(C_AR_DROP), scaled(o.s, 1000.0));
    // The game's snap: bit 0 and v <= 0.5 → v = 0, bit 4 clear → RESSTOP.
    let fl = m.rd(a + f::FLAGS);
    assert!(fl & 1 != 0 && m.get_f(a + f::V) <= 0.5 && fl & 16 == 0 && fl & (1 << 18) != 0);
    // At the stop and fast (the law alone would pass it): held, still
    // moving: bit 0 cleared for the step, v_final = v' (no early snap).
    arr_car(&m, a, rec, e, 300.0, 0.0);
    assert!(x.r1(&m, &orig, VEH, a, rec, e));
    let o = run(&arr_inputs(300.0, 0.0, H, 6));
    assert_eq!((o.s, o.held), (0.0, 6));
    assert!(o.stop.is_none() && o.v > 0.5);
    assert_eq!(m.rd(a + f::FLAGS), ARR & !1, "bit 0 cleared, bit 18 kept");
    assert_eq!(m.get_f(a + f::V), 0.0);
    assert_eq!(x.final_for(a), Some(o.v.to_bits()));
    assert_eq!(x.cells.get(C_AR_END + End::Held as usize), 1);
    assert_eq!(x.cells.get(C_AR_HELD), 6);
    assert_eq!(x.cells.get(C_KIND + Kind::Released as usize), 1);
    // Count: computed and counted, the original runs.
    arr_car(&m, a, rec, e, 96.0, 4.0);
    x.arm(&arr_cfg(MicroMode::Count, RULES_DEFAULT | RULE_ARRIVE));
    assert!(x.r1(&m, &orig, VEH, a, rec, e));
    assert_eq!(ran.get(), 1);
    assert_eq!(m.get_f(a + f::V), 96.0, "count writes nothing");
    assert_eq!(x.cells.get(C_AR_HELPED), 1);
}

/// Without the rule nothing changes: the car is left to the game, no
/// arrival cell moves; with it, every excluded car is left to the game as
/// without it and counted by reason.
#[test]
fn exclusions_and_the_rule_off() {
    let x = micro!();
    let m = FakeMem::default();
    veh(&m);
    let (a, rec, e) = (0x0100_0000u32, 0x0200_0000u32, 0x0400_0014u32);
    let orig = || {};
    arr_car(&m, a, rec, e, 96.0, 4.0);
    x.arm(&arr_cfg(MicroMode::On, RULES_DEFAULT));
    let mut acc = history::Acc::default();
    assert!(!x.r1_acc(&m, &orig, VEH, a, rec, e, 1, &mut acc));
    assert_eq!(
        crate::class_time::help_of(false, &acc),
        crate::class_time::H_EXCL_BIT
    );
    assert_eq!(m.get_f(a + f::V), 96.0);
    let c = x.cells.take();
    assert!(c[C_AR_SEEN..CELLS].iter().all(|v| *v == 0));
    x.arm(&arr_cfg(MicroMode::On, RULES_DEFAULT | RULE_ARRIVE));
    for (fl, why) in [
        (ARR | 1 << 19, Some(Why::Excluded)),
        (ARR | 1 << 20, Some(Why::Excluded)),
        (ARR | 2, Some(Why::Excluded)),
        (ARR | 1 << 10, Some(Why::Excluded)),
        (ARR | 1 << 12, Some(Why::LaneChange)),
        (ARR | 4, Some(Why::Bound)),
        (1 << 18, None),
        (1 << 18 | 1 << 19, None),
    ] {
        arr_car(&m, a, rec, e, 96.0, 4.0);
        m.wr(a + f::FLAGS, fl);
        let mut acc = history::Acc::default();
        let done = x.r1_acc(&m, &orig, VEH, a, rec, e, 1, &mut acc);
        let c = x.cells.take();
        // Left to the game as without the rule (`select()` excludes 18).
        assert!(!done, "{fl:#x} left to the game");
        assert_eq!(m.get_f(a + f::V), 96.0, "{fl:#x}: nothing written");
        assert_eq!(c[..C_AR_SEEN].iter().sum::<u32>(), c[C_SEEN], "{fl:#x}");
        assert_eq!(c[C_AR_HELPED], 0, "{fl:#x}");
        match why {
            Some(w) => {
                assert_eq!(c[C_AR_SEEN], 1, "{fl:#x}");
                assert_eq!(c[C_AR_NOT + w as usize], 1, "{fl:#x}");
            }
            None => assert_eq!(c[C_AR_SEEN], 0, "{fl:#x}: not an arrival-stop car"),
        }
    }
    // +0x174 != +0x1a0: refused (fail closed).
    arr_car(&m, a, rec, e, 96.0, 4.0);
    m.f(a + f::RES, 4.5);
    assert!(!x.r1(&m, &orig, VEH, a, rec, e));
    assert_eq!(x.cells.get(C_AR_NOT + Why::Gap as usize), 1);
    // k = 1 (a small step of 0.1 dt at h = 1/15).
    x.cells.reset();
    arr_car(&m, a, rec, e, 96.0, 4.0);
    x.arm(&MicroConfig {
        target: 0.1,
        ..arr_cfg(MicroMode::On, RULES_DEFAULT | RULE_ARRIVE)
    });
    let mut acc = history::Acc::default();
    assert!(!x.r1_acc(&m, &orig, VEH, a, rec, e, 1, &mut acc));
    assert_eq!(x.cells.get(C_AR_NOT + Why::K1 as usize), 1);
    assert_eq!(x.cells.get(C_K1), 0);
    assert_eq!(
        crate::class_time::help_of(false, &acc),
        crate::class_time::H_K1
    );
    // A bad entry.
    x.arm(&arr_cfg(MicroMode::On, RULES_DEFAULT | RULE_ARRIVE));
    m.wr(e + f::TI, MAX_IDX);
    assert!(!x.r1(&m, &orig, VEH, a, rec, e));
    assert_eq!(x.cells.get(C_AR_NOT + Why::Bad as usize), 1);
    assert_eq!(x.cells.get(C_BAD), 0);
}

/// The other bindings are bit-identical with the rule on.
#[test]
fn other_cars_are_unchanged_with_the_rule() {
    let orig = || {};
    let mut outs = Vec::new();
    for rules in [RULES_ALL, RULES_ALL | RULE_ARRIVE] {
        let x = micro!();
        let m = FakeMem::default();
        veh(&m);
        let (a, rec, e) = (0x0100_0000u32, 0x0200_0000u32, 0x0400_0014u32);
        car(&m, a, rec, e, 7);
        x.arm(&arr_cfg(MicroMode::On, rules));
        let mut got = Vec::new();
        for (fl, v, gap) in [
            (0x11u32, 300.0f32, 30.0f32),
            (0x11, 40.0, 0.2),
            (0x5, 300.0, 200.0),
            (0x1, 100.0, 0.0),
            (0x0, 250.0, 0.0),
        ] {
            m.wr(a + f::FLAGS, fl);
            m.f(a + f::V, v);
            m.f(a + f::GAP, gap);
            let done = x.r1(&m, &orig, VEH, a, rec, e);
            got.push((done, m.rd(a + f::V), m.rd(a + f::FLAGS), x.final_for(a)));
        }
        let c = x.cells.take();
        assert!(c[C_AR_SEEN..CELLS].iter().all(|v| *v == 0));
        outs.push((got, c[..C_AR_SEEN].to_vec()));
    }
    assert_eq!(outs[0], outs[1]);
}

/// The rule's name, its place outside `all` and the level `helper`, the
/// refusal it shares with every rule (verbatim), and the line.
#[test]
fn arrive_parses_and_its_line() {
    assert_eq!(parse_rules("arrive"), Ok(RULE_ARRIVE));
    assert_eq!(RULE_ARRIVE, 1 << 23);
    assert_eq!(RULES_ALL & RULE_ARRIVE, 0);
    assert_eq!(RULES_DEFAULT & RULE_ARRIVE, 0);
    assert_ne!(RULES_KNOWN & RULE_ARRIVE, 0);
    let level = parse_rules(crate::step_fix::LEVEL_RULES).unwrap();
    assert_eq!(
        level & RULE_ARRIVE,
        RULE_ARRIVE,
        "in the level helper since 2026-12-05 (three interleaved rounds, docs/validation_speed.md)"
    );
    let arm2 = "gen,path,other,flags,predict,lane,lanelead,startpredict,boxexact,arrive";
    assert_eq!(parse_rules(arm2), Ok(level | RULE_ARRIVE));
    assert_eq!(
        RuleList(level | RULE_ARRIVE).to_string(),
        "gen+path+other+flags+predict+lane+lanelead+startpredict+boxexact+arrive"
    );
    let cs = crate::car_step::CarStepConfig::default();
    let p = |pairs: &[(&str, &str)]| MicroConfig::from_env(env(pairs), false, &cs, false);
    let c = p(&[
        (MICRO_STEP_ENV, "0.0125"),
        (MICRO_START_ENV, "1"),
        (MICRO_RULES_ENV, arm2),
    ])
    .unwrap();
    assert_eq!(c.rules, level | RULE_ARRIVE);
    for alone in ["arrive", "gen,arrive", "arrive,noline", "arrive,rollhold"] {
        assert!(p(&[(MICRO_STEP_ENV, "0.0125"), (MICRO_RULES_ENV, alone)]).is_ok());
    }
    assert_eq!(
        p(&[(MICRO_RULES_ENV, "arrive")]).unwrap_err().to_string(),
        "SC13_MICRO_RULES=\"arrive\": only with SC13_MICRO_STEP (count or a small step)"
    );
    assert_eq!(
        p(&[
            (MICRO_STEP_ENV, "count"),
            (MICRO_RULES_ENV, "arrive,arrival")
        ])
        .unwrap_err()
        .problem,
        MicroEnvProblem::RulesValue
    );
    // The install line names the rule only when it is on.
    let on = MicroConfig {
        mode: MicroMode::On,
        target: 0.0125,
        start: StartMode::On,
        rules: level | RULE_ARRIVE,
        ..MicroConfig::OFF
    };
    let l = InstallLine(&on).to_string();
    assert!(
        l.contains("; 36.60 arrive: also v > 0, bits 0 and 18, flags & 0x005a05e2 == 0"),
        "{l}"
    );
    // Without the rule (the level's list minus `arrive`) the install line
    // does not mention it.
    let off = MicroConfig {
        rules: level & !RULE_ARRIVE,
        ..on
    };
    assert!(!InstallLine(&off).to_string().contains("36.60"));
    // The line, at its longest under 1,900 bytes, and an example.
    let s = MicroSnapshot::all(u64::MAX);
    let line = format!(
        "micro_step arrive hour (game min 1000000 -> 1000060): {}",
        ArriveLine(&s)
    );
    assert!(line.len() < 1900, "{} bytes: {line}", line.len());
    let mut s = MicroSnapshot::default();
    s.cells[C_AR_SEEN] = 120;
    s.cells[C_AR_HELPED] = 112;
    s.cells[C_AR_END + End::Rest as usize] = 14;
    s.cells[C_AR_END + End::Moving as usize] = 96;
    s.cells[C_AR_END + End::Released as usize] = 2;
    s.cells[C_AR_REST_PIECE] = 49;
    s.cells[C_AR_DSUM] = 230_400;
    s.cells[C_AR_DROP] = 3_150;
    s.cells[C_AR_NOT + Why::Excluded as usize] = 5;
    s.cells[C_AR_NOT + Why::LaneChange as usize] = 3;
    assert_eq!(
        ArriveLine(&s).to_string(),
        "arrival-stop car steps (v > 0, bits 0 and 18) 120: helped 112: at rest inside the step (the game's snap and hand-over) 14, still moving 96, released in the last small step 2, held at the stop, still moving (bit 0 cleared for the step) 0; small step of the rest mean 3.50; distance left to the stop at the hand-off sum 230.400 m (mean 2.057 m); travel not moved by the snap at rest sum 3.150 m; small steps held at the stop 0; not helped: excluded bit (1, 5-8, 10, 17, 19, 20, 22) 5, bit 2 or 4 0, lane change (12 / 13) 3, gap check (+0x174 != +0x1a0, not finite or below 0) 0, k = 1 0, bad entry 0"
    );
}
