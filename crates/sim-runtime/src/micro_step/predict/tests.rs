#![allow(clippy::neg_cmp_op_on_partial_ord)]

use std::cell::RefCell;
use std::collections::HashMap;

use super::super::{Bind, Inputs, MAX_K, run, select};
use super::*;

const A: f32 = 1000.0;
const D: f32 = 1800.0;
const VMAX: f32 = 605.0;
const H: f32 = 1.0 / 15.0;

/// A small xorshift.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 40) as f32 / (1u64 << 24) as f32
    }
    fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.next()
    }
    fn pick(&mut self, n: u32) -> u32 {
        ((self.next() * n as f32) as u32).min(n - 1)
    }
}

/// `0x71db30` as the listing reads (SPEC_LEADER_PREDICT §2.1), each
/// operation rounded to `f32` from `f64` (the SSE result): compare `v` with
/// `tgt`; above: `v - b`, then the larger of that and `tgt`; below: `a·h`,
/// then `+ v`, then the smaller of that and `tgt`; equal: unchanged.
fn listing(v: f32, tgt: f32, b: f32, a: f32, h: f32) -> f32 {
    let r = |x: f64| x as f32;
    if v > tgt {
        let w = r(f64::from(v) - f64::from(b));
        if w < tgt { tgt } else { w }
    } else if v < tgt {
        let ah = r(f64::from(a) * f64::from(h));
        let w = r(f64::from(ah) + f64::from(v));
        if w > tgt { tgt } else { w }
    } else {
        v
    }
}

#[test]
fn the_speed_update_replica_follows_the_listing() {
    // Worked cases (h = 1/15, a 1000, D·h = 120).
    assert_eq!(speed_update(300.0, 0.0, 120.0, A, H), 180.0);
    assert_eq!(
        speed_update(100.0, 0.0, 120.0, A, H),
        0.0,
        "max(tgt, v - b)"
    );
    assert_eq!(speed_update(300.0, 605.0, 120.0, A, H), A * H + 300.0);
    assert_eq!(
        speed_update(600.0, 605.0, 120.0, A, H),
        605.0,
        "min(tgt, ...)"
    );
    assert_eq!(speed_update(250.0, 250.0, 120.0, A, H), 250.0, "no store");
    let mut g = Rng(0x9E37_79B9_7F4A_7C15);
    for _ in 0..200_000 {
        let v = g.range(0.0, VMAX);
        let tgt = if g.next() < 0.1 {
            v
        } else {
            g.range(0.0, VMAX)
        };
        let b = g.range(0.0, D * H);
        let h = [H, 1.0 / 30.0, 0.0125, 0.008][g.pick(4) as usize];
        let a = g.range(900.0, 1100.0);
        assert_eq!(
            speed_update(v, tgt, b, a, h).to_bits(),
            listing(v, tgt, b, a, h).to_bits(),
            "v {v} tgt {tgt} b {b} a {a} h {h}"
        );
    }
}

fn inputs(g: &mut Rng, k: u32) -> Inputs {
    let bind = [Bind::Leader, Bind::Line, Bind::Block][g.pick(3) as usize];
    let v = g.range(D * H + 0.5, VMAX);
    let gap = match bind {
        Bind::Block => 0.0,
        _ => g.range(-2.0, 80.0),
    };
    let zone = g.next() < 0.4;
    let wdist = if zone { g.range(0.5, 150.0) } else { f32::MAX };
    let mut path = [0.0f32; MAX_K as usize];
    let lv = g.range(0.0, VMAX);
    for (j, p) in path.iter_mut().enumerate().take(k as usize).skip(1) {
        *p = (j as f32 * (H / k as f32)) * lv;
    }
    Inputs {
        v,
        flags: [1u32, 5, 0x11][bind as usize],
        gap,
        line: if g.next() < 0.3 {
            g.range(0.0, 60.0)
        } else {
            f32::MAX
        },
        accel: g.range(950.0, 1050.0),
        decel: D,
        inv_d: 1.0 / D,
        len: 4.2,
        g: 3.0,
        vmax: VMAX,
        h: H,
        wdist,
        wspeed: if zone { g.range(30.0, 300.0) } else { f32::MAX },
        stuck: 5.0,
        stood: 0.0,
        bind,
        k,
        vbar_l: lv,
        hold: if g.next() < 0.5 {
            Some(g.range(0.0, 30.0))
        } else {
            None
        },
        path,
        use_path: g.next() < 0.5,
        envelope: g.next() < 0.3,
        own: None,
        free: false,
        release: None,
        roll: false,
        roll_stop: false,
        roll_cap: [f32::MAX; MAX_K as usize],
    }
}

/// SPEC_LEADER_PREDICT §4: the bound is never ahead of the helper's own
/// small steps (the helped leader's real travel), over random leader
/// states, at every small step and at the end of the step.
#[test]
fn the_bound_is_never_ahead_of_the_helped_leader() {
    let mut g = Rng(0x2545_F491_4F6C_DD1D);
    let mut n = 0u32;
    for _ in 0..60_000 {
        let k = 2 + g.pick(MAX_K - 1);
        let i = inputs(&mut g, k);
        let Some((b, bk)) = bound(i.v, i.decel, i.h, k) else {
            continue;
        };
        n += 1;
        let o = run(&i);
        for j in 1..k as usize {
            assert!(
                b[j] <= o.trace[j - 1] + 1e-3,
                "j {j}: bound {} > helped {} ({i:?})",
                b[j],
                o.trace[j - 1]
            );
        }
        assert!(bk <= o.s + 1e-3, "s_L(k) {bk} > S {}", o.s);
        // Not against the coarse move: `j·S/k` with `S = h·v1` puts the
        // whole step's braking on every piece, so the bound can be ahead of
        // it (`D·h'²·j(j+1)/2` against `D·h'²·j·k`). The bound is used only
        // for a leader the helper does help (see `predict`).
    }
    assert!(n > 50_000, "{n} cases");
    // At or below 0.5 after one step of D·h: none.
    assert!(bound(D * H + 0.5, D, H, 6).is_none());
    assert!(bound(D * H + 0.6, D, H, 6).is_some());
    assert!(bound(f32::NAN, D, H, 6).is_none());
}

/// A box curve's parameter at own arc `s` (`0x6c5060`'s inverse of
/// `arc_at`, f64), clamped to `[0, 1]`.
fn param_at(t: &[f32; 10], s: f64) -> f64 {
    let mut lo = 0.0f64;
    for (i, &hi) in t.iter().enumerate() {
        let hi = f64::from(hi);
        if s <= hi {
            let f = if hi > lo { (s - lo) / (hi - lo) } else { 0.0 };
            return ((i as f64 + f) / 10.0).clamp(0.0, 1.0);
        }
        lo = hi;
    }
    1.0
}

fn arc64(t: &[f32; 10], u: f64) -> f64 {
    if u >= 1.0 {
        return f64::from(t[9]);
    }
    if u <= 0.0 {
        return 0.0;
    }
    let i = ((u * 10.0) as usize).min(9);
    let lo = if i == 0 { 0.0 } else { f64::from(t[i - 1]) };
    lo + (u * 10.0 - i as f64) * (f64::from(t[i]) - lo)
}

/// SPEC_LEADER_PREDICT §3.2: the box leader's travel on the follower's axis
/// by the simple safe bound is never above the exact mapping (`u' =
/// toParamC_B(arcC_B(u) + x)`, `arcC_F(u') - arcC_F(u)`) at any small step,
/// over random pairs of tables of one movement (segments of B, F within a
/// few per cent, as the lateral offset gives), any parameter and speed,
/// hand-overs included (clamped at the curve end).
#[test]
fn the_box_bound_never_exceeds_the_exact_mapping() {
    let mut g = Rng(0x1234_5678_9ABC_DEF1);
    let mut cases = 0u32;
    let mut handovers = 0u32;
    for _ in 0..40_000 {
        let mut tb = [0.0f32; 10];
        let mut tf = [0.0f32; 10];
        let (mut sb, mut sf) = (0.0f32, 0.0f32);
        let spread_f = [0.03f32, 0.1, 0.2][g.pick(3) as usize];
        for i in 0..10 {
            let d = if g.next() < 0.05 {
                0.0
            } else {
                g.range(0.3, 4.0)
            };
            sb += d;
            sf += d * g.range(1.0 - spread_f, 1.0 + spread_f);
            tb[i] = sb;
            tf[i] = sf;
        }
        let u = g.next();
        let ds = g.range(0.0, 60.0);
        let k = 2 + g.pick(MAX_K - 1);
        let Some((t, handover)) = box_travel(&tb, &tf, u, ds) else {
            continue;
        };
        cases += 1;
        handovers += u32::from(handover);
        let pred = spread(t, k);
        let a0 = arc64(&tb, f64::from(u));
        let room = f64::from(tb[9]) - a0;
        for (j, &pj) in pred.iter().enumerate().take(k as usize + 1).skip(1) {
            let x = (f64::from(ds) * j as f64 / f64::from(k)).min(room.max(0.0));
            let uj = param_at(&tb, a0 + x);
            let exact = arc64(&tf, uj) - arc64(&tf, f64::from(u));
            assert!(
                f64::from(pj) <= exact + 2e-3,
                "j {j}: bound {pj} > exact {exact} (u {u}, ds {ds}, tb {tb:?}, tf {tf:?})"
            );
        }
        assert!(t <= ds + 1e-4, "never above its own travel");
        // With one table for both, the bound is the own travel.
        let (t2, _) = box_travel(&tb, &tb, u, ds).unwrap();
        let own = (f64::from(ds)).min(room.max(0.0));
        assert!((f64::from(t2) - own).abs() < 2e-3, "{t2} vs {own}");
    }
    assert!(cases > 30_000 && handovers > 1000, "{cases} / {handovers}");
    // Tables that fail: non-finite, decreasing, too long, of another
    // length, a parameter out of range.
    let tb: [f32; 10] = core::array::from_fn(|i| (i + 1) as f32 * 2.0);
    assert!(box_travel(&tb, &tb, 0.5, 10.0).is_some());
    let mut bad = tb;
    bad[4] = f32::NAN;
    assert!(box_travel(&bad, &tb, 0.5, 10.0).is_none());
    bad = tb;
    bad[4] = 1.0;
    assert!(box_travel(&tb, &bad, 0.5, 10.0).is_none());
    bad = tb.map(|x| x * 1000.0);
    assert!(box_travel(&bad, &bad, 0.5, 10.0).is_none());
    bad = tb.map(|x| x * 1.3);
    assert!(box_travel(&tb, &bad, 0.5, 10.0).is_none(), "another curve");
    assert!(box_travel(&tb, &tb, 1.5, 10.0).is_none());
    assert!(box_travel(&tb, &tb, f32::NAN, 10.0).is_none());
    assert_eq!(box_travel(&tb, &tb, 1.0, 10.0), Some((0.0, true)));
}

/// A word memory.
#[derive(Default)]
struct Mem(RefCell<HashMap<u32, u32>>);

impl Mem {
    fn w(&self, a: u32, v: u32) {
        self.0.borrow_mut().insert(a, v);
    }
    fn f(&self, a: u32, v: f32) {
        self.w(a, v.to_bits());
    }
    fn rd(&self) -> impl Fn(u32) -> u32 + '_ {
        |a| self.0.borrow().get(&a).copied().unwrap_or(0)
    }
}

const VEH: u32 = 0x0300_0000;
const BUCKETS: u32 = 0x0310_0000;
const NODE: u32 = 0x0320_0000;
const LA: u32 = NODE + 4;
const FA: u32 = 0x0330_0000;

/// §36.60: an arrival-stop leader (bits 0 and 18, `+0x174 == +0x1a0`) is
/// a wall with the rule `arrive` (it may rest inside the step and the
/// game's snap moves it by nothing); without the rule, as before (a coarse
/// mover); a leader the rule does not take (bit 19 too, or the gap check)
/// is unchanged.
#[test]
fn an_arrival_stop_leader_is_a_wall_with_arrive() {
    let m = world();
    m.w(LA + f::FLAGS, 0x0004_0001);
    m.f(LA + f::V, 96.0);
    m.f(LA + p::TGT, 0.0);
    m.f(LA + p::BRAKE, 76.8);
    m.f(LA + f::GAP, 4.0);
    m.f(LA + f::RES, 4.0);
    let pr = |arrive: bool| predict_with(&m.rd(), VEH, FA, 9, H, 6, false, arrive);
    let x = pr(false).unwrap();
    assert_eq!(x.kind, Kind::Link);
    assert_eq!(x.travel, predict(&m.rd(), VEH, FA, 9, H, 6).unwrap().travel);
    assert_eq!(pr(true), Err(Wall::Snap));
    m.f(LA + f::RES, 4.5);
    assert_eq!(pr(true), pr(false), "the gap check: not the rule's car");
    m.f(LA + f::RES, 4.0);
    m.w(LA + f::FLAGS, 0x0004_0000);
    assert_eq!(pr(true), pr(false), "bit 18 without stop mode");
    m.w(LA + f::FLAGS, 0x000C_0001);
    assert_eq!(pr(true), Err(Wall::LotEntry), "bit 19: the lot-entry wall");
}

/// One leader (key 9) in a map of 4 buckets; a free coarse mover at 300.
fn world() -> Mem {
    let m = Mem::default();
    m.w(VEH + 0x1d4, BUCKETS);
    m.w(VEH + 0x1d8, 4);
    m.w(BUCKETS + 16, u32::MAX);
    m.w(BUCKETS + 4, NODE);
    m.w(NODE, 9);
    m.w(LA + f::FLAGS, 0);
    m.f(LA + f::V, 300.0);
    m.f(LA + p::TGT, VMAX);
    m.f(LA + p::BRAKE, D * H);
    m.f(LA + f::ACCEL, A);
    m.f(LA + f::DECEL, D);
    m.w(LA + p::NEXT_LEG, 0x44);
    m
}

#[test]
fn the_recipe_and_every_wall() {
    let m = world();
    let pr = |m: &Mem| predict(&m.rd(), VEH, FA, 9, H, 6);
    // A free coarse mover: 0x71db30 → min(605, 1000/15 + 300); S = h·v1.
    let x = pr(&m).unwrap();
    let v1 = A * H + 300.0;
    assert_eq!(x.kind, Kind::Link);
    assert_eq!(x.travel, H * v1);
    assert_eq!(x.path, spread(H * v1, 6));
    assert_eq!(x.path[0], 0.0);
    // A link leader the helper will help (bit 0 + bit 2, v 300): the bound.
    m.w(LA + f::FLAGS, 5);
    assert!(matches!(select(5, 300.0f32.to_bits(), 0), Select::Bind(_)));
    let x = pr(&m).unwrap();
    assert_eq!(x.kind, Kind::Bound);
    assert_eq!(x.path, bound(300.0, D, H, 6).unwrap().0);
    // The same state with a transIdx the helper has no row for: it is not
    // helped, so its coarse move (not the bound, which can be ahead of it).
    m.w(NODE, super::super::MAX_IDX + 1);
    m.w(BUCKETS + 4 * ((super::super::MAX_IDX + 1) % 4), NODE);
    let y = predict(&m.rd(), VEH, FA, super::super::MAX_IDX + 1, H, 6).unwrap();
    assert_eq!(y.kind, Kind::Link);
    assert_eq!(y.travel, H * (A * H + 300.0), "its coarse move");
    m.w(NODE, 9);
    m.w(BUCKETS + 4, NODE);
    // Too slow for the bound: a wall.
    m.f(LA + f::V, D * H + 0.4);
    assert_eq!(pr(&m), Err(Wall::BoundLow));
    // Standing with bits 0 and 2: a wall.
    m.f(LA + f::V, 0.0);
    assert_eq!(pr(&m), Err(Wall::Standing));
    // A coarse mover in stop mode (bit 0 alone, braking to 0): the snap.
    m.w(LA + f::FLAGS, 1 << 4 | 1 | 1 << 1);
    m.f(LA + f::V, 100.0);
    m.f(LA + p::TGT, 0.0);
    assert_eq!(pr(&m), Err(Wall::Snap));
    // The flag classes.
    for (bit, w) in [
        (5, Wall::Wait),
        (6, Wall::Wait),
        (7, Wall::Wait),
        (12, Wall::Lane),
        (13, Wall::Lane),
        (17, Wall::Curve),
        (19, Wall::LotEntry),
        (20, Wall::LotEntry),
        (22, Wall::Lot),
    ] {
        m.w(LA + f::FLAGS, 1 << bit);
        assert_eq!(pr(&m), Err(w), "bit {bit}");
    }
    // Bad fields.
    m.w(LA + f::FLAGS, 0);
    m.f(LA + f::V, 300.0);
    m.f(LA + p::TGT, VMAX);
    m.f(LA + f::ACCEL, f32::INFINITY);
    assert_eq!(pr(&m), Err(Wall::Fields));
    m.f(LA + f::ACCEL, A);
    assert!(predict(&m.rd(), VEH, FA, 9, f32::NAN, 6).is_err());
    // No next leg.
    m.w(LA + p::NEXT_LEG, 0xFFFF);
    assert_eq!(pr(&m), Err(Wall::NoNextLeg));
    m.w(LA + p::NEXT_LEG, 0x44);
    // The find: a miss, a bad map.
    assert_eq!(predict(&m.rd(), VEH, FA, 13, H, 6), Err(Wall::Absent));
    m.w(VEH + 0x1d8, 0);
    assert_eq!(pr(&m), Err(Wall::BadPtr));
    m.w(VEH + 0x1d8, 4);
    // A box leader (bit 10) on one curve shared with the follower: S on
    // the follower's axis; another table length: a wall.
    m.w(LA + f::FLAGS, 1 << 10);
    for i in 0..10u32 {
        m.f(LA + p::CURVE + 4 * i, 2.0 * (i + 1) as f32);
        m.f(FA + p::CURVE + 4 * i, 2.0 * (i + 1) as f32);
    }
    m.f(LA + p::PARAM, 0.1);
    m.f(LA + f::V, 100.0);
    m.f(LA + p::TGT, 100.0);
    let x = pr(&m).unwrap();
    assert_eq!(x.kind, Kind::Box);
    assert!((x.travel - H * 100.0).abs() < 1e-4 && !x.handover);
    // Fast: past the end of its 20 m curve from 2 m: clamped at 18 m.
    m.f(LA + f::V, 600.0);
    m.f(LA + p::TGT, 600.0);
    let x = pr(&m).unwrap();
    assert!(x.handover && (x.travel - 18.0).abs() < 1e-4, "{x:?}");
    m.f(FA + p::CURVE + 36, 40.0);
    assert_eq!(pr(&m), Err(Wall::Table));
}
