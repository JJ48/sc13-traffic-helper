#![allow(clippy::neg_cmp_op_on_partial_ord)]

use core::cell::RefCell;
use std::collections::HashMap;

use super::*;

const A: f32 = 1000.0;
const D: f32 = 1800.0;
const VMAX: f32 = 605.0;
const G: f32 = 3.0;
const L: f32 = 4.2;
const H: f32 = 1.0 / 15.0;

fn inputs(v: f32, bind: Bind, gap: f32, k: u32) -> Inputs {
    Inputs {
        v,
        flags: 1,
        gap,
        line: f32::MAX,
        accel: A,
        decel: D,
        inv_d: 1.0 / D,
        len: L,
        g: G,
        vmax: VMAX,
        h: H,
        wdist: f32::MAX,
        wspeed: f32::MAX,
        stuck: 5.0,
        stood: 0.0,
        bind,
        k,
        vbar_l: 0.0,
        hold: None,
        path: [0.0; MAX_K as usize],
        use_path: false,
        envelope: false,
        own: None,
        free: false,
        release: None,
        roll: false,
        roll_stop: false,
        roll_cap: [f32::MAX; MAX_K as usize],
    }
}

// ---------------------------------------------------------------------------
// A reference model of the fine step: the stock game at h' (every decision
// on every piece), written independently in f64 from PSEUDO_CAR_STEP §1–§2
// (A's binding with the bit-2 hold, the brake block, 0x71db30, the snap,
// ds = h'·v'), one car with a leader moving at a constant step speed (its
// rear seen one piece late) and / or a blocked stop line.

struct Ref {
    v: f64,
    s: f64,
    stopped: bool,
    wait: bool,
}

#[allow(clippy::too_many_arguments)]
fn fine_ref(
    v0: f64,
    lead0: Option<f64>,
    vbar: f64,
    line0: Option<f64>,
    block: bool,
    k: u32,
    vmax: f64,
    envelope_seen: bool,
) -> Ref {
    let (a, d, g, l) = (f64::from(A), f64::from(D), f64::from(G), f64::from(L));
    let hp = f64::from(H) / f64::from(k);
    let (mut v, mut s) = (v0, 0.0f64);
    let mut hold = 0.0f64;
    let mut seen = !envelope_seen;
    for j in 0..k {
        let t = (a * hp + v).min(vmax);
        let hz = v * v / d * 0.5 + hp * t + g + l;
        let mut c: Vec<(u8, f64)> = Vec::new();
        if let Some(g0) = lead0 {
            let gj = g0 + f64::from(j) * hp * vbar - s;
            if gj + g + l < hz.max(hold) {
                c.push((0, gj));
            }
        }
        if let Some(d0) = line0 {
            let dj = d0 - s;
            if !seen {
                seen = dj + l <= hz - g;
            }
            if seen && v != 0.0 {
                c.push((1, dj));
            }
        }
        if block {
            c.push((2, 0.0));
        }
        let m = c.iter().map(|x| x.1).fold(f64::INFINITY, f64::min);
        let w: Vec<_> = c.iter().filter(|x| x.1 == m).collect();
        let bind = (w.len() == 1).then(|| *w[0]);
        hold = match bind {
            Some((0, gj)) => gj + g + l,
            _ => 0.0,
        };
        let (mut stop, gap) = match bind {
            Some((1, dj)) => (dj <= v, dj),
            Some((_, gj)) => (true, gj),
            None => (false, 0.0),
        };
        let (mut tgt, mut b);
        if stop {
            tgt = 0.0;
            let r = if v == 0.0 {
                0.0
            } else if gap <= 0.0 {
                d
            } else if gap > hz {
                stop = false;
                tgt = vmax;
                d
            } else {
                v * v / (2.0 * gap)
            };
            b = (r.min(1.1 * d) * hp).min(v);
        } else {
            tgt = vmax;
            b = d * hp;
        }
        b = b.min(d * hp);
        if v > tgt {
            v = (v - b).max(tgt);
        } else if tgt > v {
            v = (v + a * hp).min(tgt);
        }
        if stop && v <= 0.5 {
            return Ref {
                v: 0.0,
                s,
                stopped: true,
                wait: bind.is_some_and(|x| x.0 == 1 && x.1 < 0.5),
            };
        }
        s += hp * v;
    }
    Ref {
        v,
        s,
        stopped: false,
        wait: false,
    }
}

fn close(a: f32, b: f64, rel: f64, what: &str) {
    let d = (f64::from(a) - b).abs();
    assert!(
        d <= rel * b.abs().max(1.0),
        "{what}: helper {a} reference {b} (diff {d})"
    );
}

/// The small steps against the fine reference for each binding: a leader
/// (wall and moving), the blocked line, the block gap, a hard stop.
#[test]
fn small_steps_match_the_fine_reference() {
    for &(v0, g0, vbar) in &[
        (300.0f32, 29.0f32, 300.0f32),
        (300.0, 29.0, 0.0),
        (300.0, 20.0, 250.0),
        (450.0, 60.0, 450.0),
        (120.0, 4.0, 0.0),
        (300.0, 40.0, 0.0),
    ] {
        for k in [2u32, 6, 12] {
            let mut i = inputs(v0, Bind::Leader, g0, k);
            i.vbar_l = vbar;
            let o = run(&i);
            let r = fine_ref(
                f64::from(v0),
                Some(f64::from(g0)),
                f64::from(vbar),
                None,
                false,
                k,
                f64::from(VMAX),
                false,
            );
            let what = format!("leader v0 {v0} g0 {g0} vbar {vbar} k {k}");
            close(o.v, r.v, 1e-4, &what);
            close(o.s, r.s, 1e-4, &what);
            assert_eq!(o.stop.is_some(), r.stopped, "{what}");
        }
    }
    for &(v0, d0) in &[
        (300.0f32, 30.0f32),
        (200.0, 15.0),
        (100.0, 3.0),
        (450.0, 60.0),
    ] {
        for env in [false, true] {
            let mut i = inputs(v0, Bind::Line, d0, 6);
            i.envelope = env;
            let o = run(&i);
            let r = fine_ref(
                f64::from(v0),
                None,
                0.0,
                Some(f64::from(d0)),
                false,
                6,
                f64::from(VMAX),
                env,
            );
            let what = format!("line v0 {v0} d0 {d0} env {env}");
            close(o.v, r.v, 1e-4, &what);
            close(o.s, r.s, 1e-4, &what);
            assert_eq!(o.stop.is_some(), r.stopped, "{what}");
        }
    }
    // The block gap: full D per small step, stop when v <= D·h'.
    for v0 in [15.0f32, 60.0, 300.0] {
        let o = run(&inputs(v0, Bind::Block, 0.0, 6));
        let r = fine_ref(
            f64::from(v0),
            None,
            0.0,
            None,
            true,
            6,
            f64::from(VMAX),
            false,
        );
        close(o.v, r.v, 1e-4, "block");
        close(o.s, r.s, 1e-4, "block");
        assert_eq!(o.stop.is_some(), r.stopped, "block {v0}");
    }
    // A hard stop: the block gap at 15 m/dt (below D·h' = 20) stops on the
    // first small step with no travel.
    let o = run(&inputs(15.0, Bind::Block, 0.0, 6));
    let st = o.stop.expect("stopped");
    assert_eq!((st.piece, st.bind), (1, Bind::Block));
    assert!(o.s == 0.0 && o.v == 0.0);
    // A line 2 m ahead at 40 m/dt: the smooth approach stops it inside the
    // step at d < 0.5 (wait-eligible), as the fine reference.
    let o = run(&inputs(40.0, Bind::Line, 2.0, 12));
    let r = fine_ref(
        40.0,
        None,
        0.0,
        Some(2.0),
        false,
        12,
        f64::from(VMAX),
        false,
    );
    assert_eq!(o.stop.is_some(), r.stopped);
    if let Some(st) = o.stop {
        assert_eq!(st.bind, Bind::Line);
        assert_eq!(st.gap < 0.5, r.wait);
    }
    close(o.s, r.s, 1e-4, "line 2 m");
}

/// SPEC_MICRO_STEP §3, case (b) of Q9 with the envelope: 211.25 m/dt and
/// 17.41 m at 8 s; without the envelope the line is seen on piece 1.
#[test]
fn case_b_with_the_envelope() {
    let mut i = inputs(300.0, Bind::Line, 30.0, 6);
    i.envelope = true;
    let o = run(&i);
    assert!((o.v - 211.25).abs() < 0.01, "{}", o.v);
    assert!((o.s - 17.41).abs() < 0.01, "{}", o.s);
    assert!(o.any_free, "piece 1 runs free (line not seen)");
    i.envelope = false;
    let o2 = run(&i);
    assert!(o2.v < o.v && o2.s < o.s && !o2.any_free);
}

// ---------------------------------------------------------------------------
// The platoon of SPEC_MICRO_STEP §4: head at 300, four followers (vmax
// 605) 60 m behind each other; coarse A (h = 1/15, bit-2 hold on +0x174),
// the helper for the selected followers, the game's own coarse step for
// the others; positions committed at the end of the step.

#[derive(Clone, Copy, PartialEq)]
enum Lead {
    Coarse,
    Wall,
    Lag,
}

fn platoon(mode: Lead, frames: usize, carry_hold: bool, stop_at: Option<usize>) -> (f32, f32) {
    const N: usize = 5;
    let mut x = [0.0f32; N];
    let mut v = [300.0f32; N];
    let vmax = [300.0f32, VMAX, VMAX, VMAX, VMAX];
    for c in 1..N {
        x[c] = x[c - 1] - (60.0 + G + L);
    }
    let (mut bit2, mut gprev, mut hold) = ([false; N], [0.0f32; N], [None::<f32>; N]);
    let (mut gaps, mut n, mut min_bumper) = (0.0f64, 0u32, f32::MAX);
    for fr in 0..frames {
        let xc = x;
        let mut s = [0.0f32; N];
        v[0] = if stop_at.is_some_and(|t| fr >= t) {
            (v[0] - D * H).max(0.0)
        } else {
            (v[0] + A * H).min(vmax[0])
        };
        s[0] = H * v[0];
        for c in 1..N {
            let g = ((xc[c - 1] - xc[c]) - G) - L;
            let mut i = inputs(v[c], Bind::Leader, g, 6);
            i.vmax = vmax[c];
            let hc = horizon(&i, v[c], H);
            let reach = if bit2[c] {
                hc.max((gprev[c] + G) + L)
            } else {
                hc
            };
            let found = (g + G) + L < reach;
            bit2[c] = found;
            gprev[c] = g;
            let sel = found && !(g > hc) && v[c] > 0.0;
            if sel && mode != Lead::Coarse {
                i.vbar_l = if mode == Lead::Lag { s[c - 1] / H } else { 0.0 };
                i.hold = if carry_hold { hold[c] } else { None };
                let o = run(&i);
                let x2 = handoff(H, &o);
                match x2.v_final {
                    None => (v[c], s[c]) = (0.0, 0.0),
                    Some(vf) => (v[c], s[c]) = (vf, H * x2.v_move),
                }
                hold[c] = o.hold;
            } else {
                // The game's own coarse step.
                let vv = if found && !(g > hc) {
                    let r = if v[c] == 0.0 {
                        0.0
                    } else if !(g > 0.0) {
                        D
                    } else {
                        (v[c] * v[c]) / (g * 2.0)
                    };
                    let b = (r.min(D * 1.1) * H).min(v[c]).min(D * H);
                    let w = (v[c] - b).max(0.0);
                    if w <= 0.5 { 0.0 } else { w }
                } else {
                    (v[c] + A * H).min(vmax[c])
                };
                v[c] = vv;
                s[c] = H * vv;
                hold[c] = None;
            }
        }
        for c in 0..N {
            x[c] += s[c];
        }
        if (100..=150).contains(&fr) {
            for c in 1..N {
                gaps += f64::from(((x[c - 1] - x[c]) - G) - L);
                n += 1;
            }
        }
        for c in 1..N {
            min_bumper = min_bumper.min((x[c - 1] - x[c]) - L);
        }
    }
    let g = if n == 0 {
        0.0
    } else {
        (gaps / f64::from(n)) as f32
    };
    (g, min_bumper)
}

/// SPEC_MICRO_STEP §4: 29.15 m and 8.25 cars/dt with the lagged leader
/// (29.08 to 29.15 fine), 40 to 42 m with the wall, 55.6 to 56.7 coarse;
/// an emergency stop of the head car keeps a bumper gap of about 3 m.
#[test]
fn platoon_gaps_and_flow() {
    let q = |g: f32| 300.0 / ((g + G) + L);
    let (g, _) = platoon(Lead::Lag, 160, false, None);
    assert!((29.05..=29.25).contains(&g), "lag {g}");
    assert!((8.2..=8.3).contains(&q(g)), "lag q {}", q(g));
    let (g, _) = platoon(Lead::Lag, 160, true, None);
    assert!((28.95..=29.2).contains(&g), "lag with the hold {g}");
    let (g, _) = platoon(Lead::Wall, 160, true, None);
    assert!((39.5..=42.5).contains(&g), "wall {g}");
    assert!((6.0..=6.5).contains(&q(g)), "wall q {}", q(g));
    let (g, _) = platoon(Lead::Coarse, 160, true, None);
    assert!((55.0..=57.0).contains(&g), "coarse {g}");
    assert!((4.7..=4.85).contains(&q(g)), "coarse q {}", q(g));
    for mode in [Lead::Lag, Lead::Wall, Lead::Coarse] {
        let (_, b) = platoon(mode, 60, true, Some(40));
        assert!((2.9..=3.2).contains(&b), "emergency stop bumper gap {b}");
    }
}

// ---------------------------------------------------------------------------
// A blocked line held for good: the car never crosses, stops at d < 0.5
// with the wait bit deferred one coarse step (SPEC_MICRO_STEP §2.3).

/// Returns (frame of the wait bit, crossed).
fn blocked_line(v0: f32, d0: f32) -> (Option<usize>, bool) {
    let (mut v, mut d) = (v0, d0);
    let (mut bit4, mut gap) = (false, 0.0f32);
    for fr in 1..=40 {
        let i0 = inputs(v, Bind::Line, d, 6);
        // The walk (coarse): seen iff d + L < R (R = +0x174 + L with bit 4,
        // else H - G); +0x188 = FLT_MAX at v == 0.
        let r = if bit4 {
            gap + L
        } else {
            horizon(&i0, v, H) - G
        };
        let seen = v != 0.0 && d + L < r;
        if !seen {
            bit4 = false;
            let vv = (v + A * H).min(VMAX);
            v = vv;
            d -= H * vv;
            if d < 0.0 {
                return (None, true);
            }
            continue;
        }
        bit4 = true;
        gap = d;
        if !(d <= v) {
            // A clears bit 0: not selected, the game's free step.
            let vv = (v + A * H).min(VMAX);
            v = vv;
            d -= H * vv;
            if d < 0.0 {
                return (None, true);
            }
            continue;
        }
        let o = run(&i0);
        let x = handoff(H, &o);
        match x.kind {
            Kind::GameSnaps => {
                // The game snaps; the wait bit iff A's d < 0.5.
                return (if d < 0.5 { Some(fr) } else { None }, false);
            }
            _ => {
                d -= H * x.v_move;
                v = x.v_final.unwrap_or(0.0);
                if d < 0.0 {
                    return (None, true);
                }
            }
        }
    }
    (None, false)
}

#[test]
fn a_blocked_line_is_never_run_and_the_wait_bit_comes() {
    for &(v0, d0, max_frame) in &[
        (300.0f32, 30.0f32, 7usize),
        (300.0, 60.0, 8),
        (100.0, 30.0, 8),
        (200.0, 20.0, 8),
    ] {
        let (w, crossed) = blocked_line(v0, d0);
        assert!(!crossed, "v0 {v0} d0 {d0}: ran the line");
        let w = w.unwrap_or_else(|| panic!("v0 {v0} d0 {d0}: no wait bit"));
        assert!(w <= max_frame, "v0 {v0} d0 {d0}: wait bit at frame {w}");
    }
}

// ---------------------------------------------------------------------------
// Selection, k, hand-off.

#[test]
fn selection_mask() {
    let v = 300.0f32.to_bits();
    assert_eq!(select(0x5, v, 0), Select::Bind(Bind::Leader));
    assert_eq!(select(0x11, v, 0), Select::Bind(Bind::Line));
    assert_eq!(select(0x1, v, 0), Select::Bind(Bind::Block));
    assert_eq!(select(0x1, v, 0x8000_0000), Select::Bind(Bind::Block), "-0");
    assert_eq!(select(0x1, v, 5.0f32.to_bits()), Select::NoBinding);
    assert_eq!(select(0x4, v, 0), Select::No, "bit 0 clear");
    assert_eq!(select(0x5, 0, 0), Select::No, "v = 0");
    assert_eq!(select(0x5, (-1.0f32).to_bits(), 0), Select::No, "v < 0");
    assert_eq!(select(0x5, f32::NAN.to_bits(), 0), Select::No, "NaN");
    for bit in [1u32, 5, 6, 7, 8, 10, 17, 18, 19, 20, 22] {
        assert_eq!(select(0x5 | 1 << bit, v, 0), Select::No, "bit {bit}");
    }
    // Bits 12 / 13 (a lane change): left to the game (gate 929db5e C1),
    // whatever the binding.
    for bit in [12u32, 13] {
        assert_eq!(
            select(0x5 | 1 << bit, v, 0),
            Select::LaneChange,
            "bit {bit}"
        );
        assert_eq!(
            select(0x11 | 1 << bit, v, 0),
            Select::LaneChange,
            "bit {bit}"
        );
        assert_eq!(
            select(0x1 | 1 << bit, v, 0),
            Select::LaneChange,
            "bit {bit}"
        );
        assert_eq!(
            select(0x4 | 1 << bit, v, 0),
            Select::No,
            "bit {bit}, bit 0 clear"
        );
    }
    assert_eq!(f::LANE_CHANGE, 0x3000);
    for bit in [3u32, 9, 15, 16, 21, 24] {
        assert_eq!(
            select(0x5 | 1 << bit, v, 0),
            Select::Bind(Bind::Leader),
            "bit {bit} allowed"
        );
    }
    assert_eq!(f::SEL_MASK, 0x005E_05E2);
}

#[test]
fn k_from_the_setting() {
    assert_eq!(k_for(1.0 / 15.0, 1.0 / 90.0), 6);
    assert_eq!(k_for(1.0 / 15.0, 0.0111), 7);
    assert_eq!(k_for(1.0 / 90.0, 1.0 / 90.0), 1);
    assert_eq!(k_for(1.0 / 90.0, 0.0111), 2);
    assert_eq!(k_for(0.1, 0.0111), 10);
    assert_eq!(k_for(0.1, 0.001), MAX_K);
    assert_eq!(k_for(0.05, 0.1), 1);
    assert_eq!(k_for(0.0, 0.01), 1);
    assert_eq!(k_for(f32::NAN, 0.01), 1);
    assert_eq!(k_for(f32::INFINITY, 0.01), 1);
    assert_eq!(k_for(0.05, 0.0), 1);
    for (h, t) in [(1.0f32 / 15.0, 0.0111f32), (0.0335, 0.0111), (0.1, 0.03)] {
        let k = k_for(h, t);
        let q = f64::from(h) / f64::from(t);
        assert_eq!(f64::from(k), q.ceil().clamp(1.0, 12.0), "{h} {t}");
    }
}

#[test]
fn handoff_rules() {
    let o = |s: f32, v: f32, bound: bool, stop: Option<Stop>| Outcome {
        s,
        v,
        stuck: 5.0,
        stood: 0.0,
        bound,
        any_free: !bound,
        stop,
        hold: None,
        pieces: 6,
        ..Outcome::default()
    };
    // Moving and bound: v_move = S/h, v_final the end speed.
    let x = handoff(H, &o(15.0, 200.0, true, None));
    assert_eq!(x.kind, Kind::Moving);
    assert_eq!(x.v_move, 15.0 / H);
    assert_eq!(x.v_final, Some(200.0));
    assert!(!x.clear_bit0);
    // ds = h·v_move within 1 ulp of S.
    for s in [0.5f32, 3.3, 15.0, 17.408_918, 24.4, 40.33] {
        let vm = handoff(H, &o(s, 300.0, true, None)).v_move;
        let ds = H * vm;
        let ulp = f32::from_bits(s.to_bits() + 1) - s;
        assert!((ds - s).abs() <= ulp, "{s}: {ds}");
    }
    // Released.
    let x = handoff(H, &o(20.0, 330.0, false, None));
    assert_eq!(x.kind, Kind::Released);
    assert!(x.clear_bit0 && x.v_final == Some(330.0));
    // Stopped at the line, wait-eligible: 0.5, timers 5 / 0.
    let st = |bind, gap| {
        Some(Stop {
            piece: 4,
            bind,
            gap,
        })
    };
    let mut so = o(10.0, 0.0, true, st(Bind::Line, 0.2));
    so.stuck = 4.9;
    so.stood = 0.03;
    let x = handoff(H, &so);
    assert_eq!(x.kind, Kind::DeferredWait);
    assert_eq!((x.v_final, x.stuck, x.stood), (Some(0.5), 5.0, 0.0));
    // Stopped at the line at d >= 0.5: max(0.5, d).
    let x = handoff(H, &o(10.0, 0.0, true, st(Bind::Line, 2.0)));
    assert_eq!((x.kind, x.v_final), (Kind::StuckLine, Some(2.0)));
    let x = handoff(H, &o(10.0, 0.0, true, st(Bind::Line, 0.5)));
    assert_eq!((x.kind, x.v_final), (Kind::StuckLine, Some(0.5)));
    // Stopped behind a leader or a block gap: 0, the loop's timers.
    let mut so = o(10.0, 0.0, true, st(Bind::Leader, 1.0));
    so.stuck = 4.95;
    let x = handoff(H, &so);
    assert_eq!(
        (x.kind, x.v_final, x.stuck),
        (Kind::Stopped, Some(0.0), 4.95)
    );
    // v_move <= 0.5 with bit 0: the game snaps; nothing for R2.
    let x = handoff(H, &o(0.03, 0.0, true, st(Bind::Leader, 0.1)));
    assert_eq!((x.kind, x.v_final), (Kind::GameSnaps, None));
    let x = handoff(H, &o(0.033_333, 0.4, true, None));
    assert_eq!(x.kind, Kind::GameSnaps);
}

#[test]
fn timers_count_the_standing_small_steps() {
    // Block gap at 30: stops on piece 2 (30 - 20 = 10 > 0.5, then 0).
    let mut i = inputs(30.0, Bind::Block, 0.0, 6);
    i.stuck = 3.0;
    i.stood = 0.0;
    let o = run(&i);
    let st = o.stop.expect("stop");
    assert_eq!(st.piece, 2);
    let hp = H / 6.0;
    // Piece 1 moving: 5 / 0; piece 2 snaps after the timers ran on v > 0
    // (10 - 20 -> 0: v' = 0: counted); pieces 3..6 standing.
    assert!((o.stood - 5.0 * hp).abs() < 1e-6, "{}", o.stood);
    assert!((o.stuck - (5.0 - 5.0 * hp)).abs() < 1e-5, "{}", o.stuck);
    // Bit 1 (hold): the timers reset instead.
    i.flags |= f::BIT_HOLD;
    let o = run(&i);
    assert_eq!((o.stuck, o.stood), (5.0, 0.0));
}

#[test]
fn ties_and_zone() {
    // Leader and line at the same distance: no strict minimum -> free.
    let mut i = inputs(300.0, Bind::Leader, 20.0, 2);
    i.line = 20.0;
    let o = run(&i);
    assert!(o.any_free);
    // A free small step brakes toward the walk's turn speed.
    let mut i = inputs(300.0, Bind::Leader, 500.0, 6);
    i.wspeed = 100.0;
    i.wdist = 50.0;
    let o = run(&i);
    assert!(o.v < 300.0 && !o.bound, "zone brake {}", o.v);
    assert!(o.v >= 100.0);
    // The envelope horizon covers every small step's s + H.
    let i = inputs(300.0, Bind::Block, 0.0, 6);
    let e = envelope(&i);
    assert!(e > horizon(&i, 300.0, H / 6.0));
    // Above the coarse H (the coarse horizon misses the speed gained in the
    // step, Q9 4), by less than the free run's travel.
    let hc = horizon(&i, 300.0, H);
    assert!(e > hc && e < hc + 10.0, "envelope {e} coarse {hc}");
}

// ---------------------------------------------------------------------------
// The setting.

fn env(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<String> {
    let pairs: Vec<(String, String)> = pairs
        .iter()
        .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
        .collect();
    move |k| pairs.iter().find(|(n, _)| n == k).map(|(_, v)| v.clone())
}

#[test]
fn parse_and_rejections() {
    let cs = crate::car_step::CarStepConfig::default();
    let p = |pairs: &[(&str, &str)]| MicroConfig::from_env(env(pairs), false, &cs, false);
    assert_eq!(p(&[]).unwrap(), MicroConfig::OFF);
    assert_eq!(p(&[(MICRO_STEP_ENV, "off")]).unwrap(), MicroConfig::OFF);
    let c = p(&[(MICRO_STEP_ENV, "count")]).unwrap();
    assert_eq!((c.mode, c.target), (MicroMode::Count, COUNT_STEP));
    assert!(c.requested() && !c.changes_game());
    let c = p(&[(MICRO_STEP_ENV, " 0.0111 ")]).unwrap();
    assert_eq!((c.mode, c.target), (MicroMode::On, 0.0111));
    assert!(c.changes_game());
    assert_eq!(p(&[(MICRO_STEP_ENV, "0.1")]).unwrap().target, 0.1);
    for bad in ["0", "0.2", "-0.01", "abc", "", "nan", "inf"] {
        let e = p(&[(MICRO_STEP_ENV, bad)]).unwrap_err();
        assert_eq!(
            e.to_string(),
            format!("SC13_MICRO_STEP={bad:?}: expected off, count or a small step in (0, 0.1]")
        );
    }
    // Rejections.
    let e = MicroConfig::from_env(env(&[(MICRO_STEP_ENV, "count")]), true, &cs, false).unwrap_err();
    assert_eq!(
        e.to_string(),
        "SC13_MICRO_STEP=\"count\": not valid with SC13_LEADER_CREDIT at a strength above 0 (the credit moves a helped follower's leader wall to the leader's end-of-step position; SPEC_MICRO_STEP 4)"
    );
    let sleep = crate::car_step::CarStepConfig { sleep: 1, ..cs };
    let e = MicroConfig::from_env(env(&[(MICRO_STEP_ENV, "0.0111")]), false, &sleep, false)
        .unwrap_err();
    assert_eq!(e.problem, MicroEnvProblem::Sleep);
    let tr = crate::car_step::CarStepConfig { two_rate: 1, ..cs };
    let e =
        MicroConfig::from_env(env(&[(MICRO_STEP_ENV, "0.0111")]), false, &tr, false).unwrap_err();
    assert_eq!(e.problem, MicroEnvProblem::TwoRate);
    // Off is never rejected.
    assert!(MicroConfig::from_env(env(&[(MICRO_STEP_ENV, "off")]), true, &tr, true).is_ok());
    // The horizon option.
    let c = p(&[(MICRO_STEP_ENV, "0.0111"), (MICRO_STEP_HORIZON_ENV, "1")]).unwrap();
    assert!(c.horizon);
    let c = p(&[(MICRO_STEP_ENV, "count"), (MICRO_STEP_HORIZON_ENV, "0")]).unwrap();
    assert!(!c.horizon);
    let e = p(&[(MICRO_STEP_HORIZON_ENV, "1")]).unwrap_err();
    assert_eq!(
        e.to_string(),
        "SC13_MICRO_STEP_HORIZON=\"1\": only with SC13_MICRO_STEP (count or a small step)"
    );
    let e = p(&[(MICRO_STEP_ENV, "count"), (MICRO_STEP_HORIZON_ENV, "yes")]).unwrap_err();
    assert_eq!(
        e.to_string(),
        "SC13_MICRO_STEP_HORIZON=\"yes\": expected 0 or 1"
    );
    let e = MicroConfig::from_env(
        env(&[(MICRO_STEP_ENV, "count"), (MICRO_STEP_HORIZON_ENV, "1")]),
        false,
        &cs,
        true,
    )
    .unwrap_err();
    assert_eq!(
        e.to_string(),
        "SC13_MICRO_STEP_HORIZON=\"1\": not valid with the horizon settings (SC13_HORIZON_FACTOR, SC13_HORIZON_STEP and the group sampler redirect the pre-pass call 0x735ecc)"
    );
}

// ---------------------------------------------------------------------------
// The bodies on a fake memory.

#[derive(Default)]
struct FakeMem(RefCell<HashMap<u32, u32>>);

impl Mem for FakeMem {
    fn rd(&self, a: u32) -> u32 {
        self.0.borrow().get(&a).copied().unwrap_or(0)
    }
    fn wr(&self, a: u32, v: u32) {
        self.0.borrow_mut().insert(a, v);
    }
}

impl FakeMem {
    fn f(&self, a: u32, v: f32) {
        self.wr(a, v.to_bits());
    }
    fn get_f(&self, a: u32) -> f32 {
        f32::from_bits(self.rd(a))
    }
}

macro_rules! micro {
    () => {{
        static STATE: MicroState = MicroState::new();
        static TRACK: Track = Track::new();
        static HOLDS: Holds = Holds::new();
        static CELLS: MicroCells = MicroCells::new();
        static STATS: MicroStats = MicroStats::new();
        static HIST: history::History = history::History::new();
        static RED: crate::micro_step::redline::RedMarks =
            crate::micro_step::redline::RedMarks::new();
        static UB: crate::micro_step::unblock::Walk = crate::micro_step::unblock::Walk::new();
        Micro {
            state: &STATE,
            track: &TRACK,
            holds: &HOLDS,
            cells: &CELLS,
            stats: &STATS,
            hist: &HIST,
            red: &RED,
            ub: &UB,
        }
    }};
}

const VEH: u32 = 0x0300_0000;

/// A car: agent, record, entry (`transIdx` `ti`) in a vector at `vec`
/// (entry = vec + 20·slot), leg 0x42.
fn car(m: &FakeMem, agent: u32, rec: u32, entry: u32, ti: u32) {
    m.wr(entry + f::TI, ti);
    m.wr(agent + f::LEG, 0x42);
    m.f(agent + f::ACCEL, A);
    m.f(agent + f::DECEL, D);
    m.f(agent + f::INV_D, 1.0 / D);
    m.f(agent + f::LEN, L);
    m.f(agent + f::LINE, f32::MAX);
    m.f(agent + f::WDIST, f32::MAX);
    m.f(agent + f::WSPEED, f32::MAX);
    m.f(agent + f::STUCK, 5.0);
    m.f(rec + f::REC_VMAX, VMAX);
    m.f(rec + f::REC_TRIP, 1.5);
    m.wr(agent + f::LEADER, u32::MAX);
}

fn veh(m: &FakeMem) {
    m.f(VEH + f::VEH_H, H);
    m.f(VEH + f::VEH_G, G);
}

/// The diagnostic rule `noline`: a line-bound car is left to the game, a
/// leader-bound car is helped as before; `all` does not contain it.
#[test]
fn noline_leaves_a_line_bound_car_to_the_game() {
    assert_eq!(
        parse_rules("gen,path,flags,other,noline"),
        Ok(RULE_GEN | RULE_PATH | RULE_FLAGS | RULE_OTHER | RULE_NOLINE)
    );
    assert_eq!(parse_rules("noline"), Ok(RULE_NOLINE));
    assert_eq!(parse_rules("all"), Ok(RULES_ALL));
    assert_eq!(RULES_ALL & RULE_NOLINE, 0);
    assert_eq!(
        format!(
            "{}",
            RuleList(RULE_GEN | RULE_PATH | RULE_FLAGS | RULE_NOLINE)
        ),
        "gen+path+flags+noline"
    );
    let x = micro!();
    let m = FakeMem::default();
    veh(&m);
    let (a, rec, e) = (0x0100_0000u32, 0x0200_0000u32, 0x0400_0014u32);
    car(&m, a, rec, e, 7);
    // Bits 0 and 4: bound to its stop line, moving.
    m.wr(a + f::FLAGS, 0x11);
    m.f(a + f::V, 300.0);
    m.f(a + f::GAP, 30.0);
    x.arm(&MicroConfig {
        mode: MicroMode::On,
        target: 1.0 / 90.0,
        rules: RULES_DEFAULT | RULE_NOLINE,
        ..MicroConfig::OFF
    });
    assert_eq!(
        x.state.rules.load(Ordering::Relaxed),
        RULES_DEFAULT | RULE_NOLINE
    );
    let ran = core::cell::Cell::new(0);
    let orig = || ran.set(ran.get() + 1);
    assert!(!x.r1(&m, &orig, VEH, a, rec, e), "left to the game");
    assert_eq!(x.cells.get(C_LINE_SKIP), 1);
    assert_eq!(x.cells.get(C_SEL + Bind::Line as usize), 0);
    assert_eq!(m.get_f(a + f::V), 300.0, "nothing written");
    // Without the rule the same car is helped.
    x.arm(&MicroConfig {
        mode: MicroMode::On,
        target: 1.0 / 90.0,
        ..MicroConfig::OFF
    });
    assert!(x.r1(&m, &orig, VEH, a, rec, e));
    assert_eq!(x.cells.get(C_LINE_SKIP), 0);
    assert_eq!(x.cells.get(C_SEL + Bind::Line as usize), 1);
}

#[test]
fn r1_on_writes_the_handoff_and_r2_the_final_speed() {
    let x = micro!();
    let m = FakeMem::default();
    veh(&m);
    let (a, rec, e) = (0x0100_0000u32, 0x0200_0000u32, 0x0400_0014u32);
    car(&m, a, rec, e, 7);
    m.wr(a + f::FLAGS, 0x11);
    m.f(a + f::V, 300.0);
    m.f(a + f::GAP, 30.0);
    x.arm(&MicroConfig {
        mode: MicroMode::On,
        target: 1.0 / 90.0,
        horizon: false,
        start: StartMode::Off,
        ..MicroConfig::OFF
    });
    let ran = core::cell::Cell::new(0);
    let orig = || ran.set(ran.get() + 1);
    assert!(x.r1(&m, &orig, VEH, a, rec, e));
    assert_eq!(ran.get(), 0, "on: the original does not run");
    let i = Micro::inputs(&m, VEH, a, rec, Bind::Line, 6);
    let _ = i;
    let mut want_i = inputs(300.0, Bind::Line, 30.0, 6);
    want_i.stuck = 5.0;
    let o = run(&want_i);
    let h = handoff(H, &o);
    assert_eq!(m.get_f(a + f::V), h.v_move, "v_move at R1");
    assert_eq!(m.get_f(rec + f::REC_TRIP), 1.5 + H, "trip clock");
    assert_eq!(x.final_for(a), Some(o.v.to_bits()));
    assert_eq!(x.cells.get(C_SEL + Bind::Line as usize), 1);
    assert_eq!(x.cells.get(C_KIND + Kind::Moving as usize), 1);
    // R2 for another agent: nothing; for ours: v̄ recorded, v_final written.
    x.r2(&m, a + 0x1000);
    assert_eq!(m.get_f(a + f::V), h.v_move);
    x.r2(&m, a);
    assert_eq!(m.get_f(a + f::V), o.v);
    assert_eq!(x.cells.get(C_R2_SEEN), 1);
    assert_eq!(x.cells.get(C_R2_WRITTEN), 1);
    assert_eq!(
        x.track.rows[7][T_VBAR].load(Ordering::Relaxed),
        h.v_move.to_bits()
    );
    // R2 again (a second call in the same body): nothing more.
    x.r2(&m, a);
    assert_eq!(x.cells.get(C_R2_SEEN), 1);
    assert_eq!(x.final_for(a), None);
    // A car that is not selected: the original runs (false), its row is
    // recorded and R2 takes its v̄.
    m.wr(a + f::FLAGS, 0);
    m.f(a + f::V, 250.0);
    assert!(!x.r1(&m, &orig, VEH, a, rec, e));
    x.r2(&m, a);
    assert_eq!(
        x.track.rows[7][T_VBAR].load(Ordering::Relaxed),
        250.0f32.to_bits()
    );
    // Released inside the step: bit 0 cleared.
    m.wr(a + f::FLAGS, 0x5);
    m.f(a + f::V, 300.0);
    m.f(a + f::GAP, 200.0);
    assert!(x.r1(&m, &orig, VEH, a, rec, e));
    // §36.45 B.3: the last small step found no leader (the free branch):
    // bits 0 and 2 cleared, +0x1c0 = -1, +0x174 kept.
    assert_eq!(m.rd(a + f::FLAGS), 0, "bits 0 and 2 cleared");
    assert_eq!(m.rd(a + f::LEADER), u32::MAX);
    assert_eq!(m.get_f(a + f::GAP), 200.0);
    assert_eq!(x.cells.get(C_KIND + Kind::Released as usize), 1);
    assert_eq!(x.cells.get(C_FLAGS), 1);
    // Without the rule: bit 0 only (today's hand-off).
    x.state
        .rules
        .store(RULES_ALL & !RULE_FLAGS, Ordering::Relaxed);
    m.wr(a + f::FLAGS, 0x5);
    assert!(x.r1(&m, &orig, VEH, a, rec, e));
    assert_eq!(m.rd(a + f::FLAGS), 0x4, "bit 0 cleared");
    x.state.rules.store(RULES_ALL, Ordering::Relaxed);
    // Off: nothing.
    x.disarm();
    m.wr(a + f::FLAGS, 0x11);
    assert!(!x.r1(&m, &orig, VEH, a, rec, e));
    assert_eq!(x.cells.get(C_SEEN), 4, "three cars and the rule-off repeat");
}

#[test]
fn r1_count_runs_the_original_and_compares() {
    let x = micro!();
    let m = FakeMem::default();
    veh(&m);
    let (a, rec, e) = (0x0100_0000u32, 0x0200_0000u32, 0x0400_0014u32);
    car(&m, a, rec, e, 9);
    m.wr(a + f::FLAGS, 0x11);
    m.f(a + f::V, 300.0);
    m.f(a + f::GAP, 30.0);
    x.arm(&MicroConfig {
        mode: MicroMode::Count,
        target: COUNT_STEP,
        horizon: false,
        start: StartMode::Off,
        ..MicroConfig::OFF
    });
    // The fake original: the coarse brake 300 -> 200 (Q9 case b).
    let orig = || {
        m.f(a + f::V, 200.0);
        m.f(rec + f::REC_TRIP, 1.5 + H);
    };
    assert!(x.r1(&m, &orig, VEH, a, rec, e));
    assert_eq!(m.get_f(a + f::V), 200.0, "the game's result kept");
    assert_eq!(x.final_for(a), None, "count never writes at R2");
    assert_eq!(x.cells.get(C_DIFF_N), 1);
    let o = run(&inputs(300.0, Bind::Line, 30.0, 6));
    let dv = o.v - 200.0;
    assert_eq!(x.cells.get(C_DV_POS), scaled(dv, 100.0), "{dv}");
    assert_eq!(x.cells.get(C_DV_BIN + bin_of(dv, &DV_EDGES)), 1);
    let ds = o.s - H * 200.0;
    assert_eq!(
        x.cells.get(if ds > 0.0 { C_DS_POS } else { C_DS_NEG }),
        scaled(ds, 1000.0)
    );
    // The hold is kept for the next step only while the trip clock is
    // the one we saw after the step.
    m.wr(a + f::FLAGS, 0x5);
    m.f(a + f::GAP, 29.0);
    assert!(x.r1(
        &m,
        &|| m.f(rec + f::REC_TRIP, 1.5 + 2.0 * H),
        VEH,
        a,
        rec,
        e
    ));
    assert_eq!(x.cells.get(C_HOLD_FRESH), 1);
    m.f(rec + f::REC_TRIP, 9.0);
    assert!(x.r1(&m, &|| {}, VEH, a, rec, e));
    assert_eq!(x.cells.get(C_HOLD_NONE), 2, "first and the reset clock");
}

#[test]
fn leader_motion_from_the_same_pass() {
    let x = micro!();
    let m = FakeMem::default();
    veh(&m);
    x.arm(&MicroConfig {
        mode: MicroMode::On,
        target: 1.0 / 90.0,
        horizon: false,
        start: StartMode::Off,
        ..MicroConfig::OFF
    });
    let vec = 0x0400_0000u32;
    let (la, lrec, le) = (0x0100_0000u32, 0x0200_0000u32, vec);
    let (fa, frec, fe) = (0x0110_0000u32, 0x0210_0000u32, vec + 20);
    car(&m, la, lrec, le, 3);
    car(&m, fa, frec, fe, 4);
    // The leader: free at 300 (not selected), stepped through R2.
    m.wr(la + f::FLAGS, 0);
    m.f(la + f::V, 300.0);
    assert!(!x.r1(&m, &|| {}, VEH, la, lrec, le));
    x.r2(&m, la);
    // The follower: leader-bound at 29 m behind transIdx 3.
    m.wr(fa + f::FLAGS, 0x5);
    m.f(fa + f::V, 300.0);
    m.f(fa + f::GAP, 29.0);
    m.wr(fa + f::LEADER, 3);
    assert_eq!(x.leader_vbar(&m, fa, fe), (300.0, LeadWhy::Known));
    assert!(x.r1(&m, &|| {}, VEH, fa, frec, fe));
    assert_eq!(x.cells.get(C_LEAD_KNOWN), 1);
    // (§36.45 B.3 may have left +0x1c0 = -1 after a free last small step.)
    m.wr(fa + f::LEADER, 3);
    // The leader in another vector / leg, behind, not stepped, none.
    m.wr(fa + f::LEG, 0x44);
    assert_eq!(x.leader_vbar(&m, fa, fe).1, LeadWhy::NotAhead);
    m.wr(fa + f::LEG, 0x42);
    assert_eq!(x.leader_vbar(&m, fa, le).1, LeadWhy::NotAhead, "not ahead");
    assert_eq!(x.leader_vbar(&m, fa, fe + 2).1, LeadWhy::NotAhead, "grid");
    assert_eq!(
        x.leader_vbar(&m, fa, vec + 20 * (MAX_AHEAD + 1)).1,
        LeadWhy::NotAhead,
        "too far"
    );
    x.track.rows[3][T_VBAR].store(VBAR_NONE, Ordering::Relaxed);
    assert_eq!(x.leader_vbar(&m, fa, fe).1, LeadWhy::NotStepped);
    // A leader in a lane change at its R1 (bits 12 / 13): its R2 speed is
    // not its travel (gate 929db5e C1); the follower takes it as a wall,
    // counted under its own reason.
    for lc in [0x1000u32, 0x2000, 0x3000] {
        m.wr(la + f::FLAGS, lc);
        assert!(!x.r1(&m, &|| {}, VEH, la, lrec, le));
        x.r2(&m, la);
        assert_eq!(
            x.leader_vbar(&m, fa, fe),
            (0.0, LeadWhy::LaneChange),
            "{lc:#x}"
        );
        let before = x.cells.get(C_LEAD_LANE);
        m.wr(fa + f::FLAGS, 0x5);
        m.f(fa + f::V, 300.0);
        m.f(fa + f::GAP, 29.0);
        // A new trip clock: no hold carried from the last iteration.
        m.f(frec + f::REC_TRIP, 100.0 + lc as f32);
        assert!(x.r1(&m, &|| {}, VEH, fa, frec, fe));
        assert_eq!(x.cells.get(C_LEAD_LANE), before + 1);
        // The follower ran against the wall: the same result as vbar 0.
        let want = handoff(H, &run(&inputs(300.0, Bind::Leader, 29.0, 6)));
        assert_eq!(m.get_f(fa + f::V), want.v_move, "{lc:#x}");
    }
    // The lane change over: known again.
    m.wr(la + f::FLAGS, 0);
    assert!(!x.r1(&m, &|| {}, VEH, la, lrec, le));
    x.r2(&m, la);
    assert_eq!(x.leader_vbar(&m, fa, fe).1, LeadWhy::Known);
    m.wr(fa + f::LEADER, u32::MAX);
    assert_eq!(x.leader_vbar(&m, fa, fe).1, LeadWhy::None);
    m.wr(fa + f::LEADER, MAX_IDX);
    assert_eq!(x.leader_vbar(&m, fa, fe).1, LeadWhy::None);
    // A bad entry: the car is left to the game, counted.
    m.wr(fa + f::FLAGS, 0x5);
    m.f(fa + f::V, 300.0);
    assert!(!x.r1(&m, &|| {}, VEH, fa, frec, 0x10));
    assert_eq!(x.cells.get(C_BAD), 1);
    m.wr(0x0500_0000 + f::TI, MAX_IDX);
    assert!(!x.r1(&m, &|| {}, VEH, fa, frec, 0x0500_0000));
    assert_eq!(x.cells.get(C_BAD), 2);
}

/// Gate 929db5e C1: a car in a lane change (bits 12 / 13) would have its
/// move `S` shortened by the lane step `0x71ef60` after the hand-off; the
/// spec does not show that hand-off right, so the car is not selected: the
/// original runs (on and count), nothing of the helper is written, and it
/// is counted.
#[test]
fn a_lane_changing_car_is_left_to_the_game() {
    let x = micro!();
    let m = FakeMem::default();
    veh(&m);
    let (a, rec, e) = (0x0100_0000u32, 0x0200_0000u32, 0x0400_0014u32);
    car(&m, a, rec, e, 11);
    for mode in [MicroMode::On, MicroMode::Count] {
        x.arm(&MicroConfig {
            mode,
            target: 1.0 / 90.0,
            horizon: false,
            start: StartMode::Off,
            ..MicroConfig::OFF
        });
        for (bind_flags, gap) in [(0x5u32, 29.0f32), (0x11, 30.0), (0x1, 0.0)] {
            for lc in [0x1000u32, 0x2000] {
                m.wr(a + f::FLAGS, bind_flags | lc);
                m.f(a + f::V, 300.0);
                m.f(a + f::GAP, gap);
                m.f(rec + f::REC_TRIP, 1.5);
                let before = x.cells.get(C_LANE_SKIP);
                assert!(
                    !x.r1(&m, &|| panic!("the stub runs the original"), VEH, a, rec, e),
                    "{mode:?} {bind_flags:#x} {lc:#x}"
                );
                assert_eq!(x.cells.get(C_LANE_SKIP), before + 1);
                assert_eq!(m.get_f(a + f::V), 300.0, "v untouched");
                assert_eq!(m.rd(a + f::FLAGS), bind_flags | lc, "flags untouched");
                assert_eq!(m.get_f(rec + f::REC_TRIP), 1.5, "trip untouched");
                assert_eq!(x.final_for(a), None, "nothing for R2");
                // Its row is marked for its followers.
                assert_eq!(
                    lane_lc(x.track.rows[11][T_LANE].load(Ordering::Relaxed)),
                    lc
                );
            }
        }
        for b in 0..BINDS {
            assert_eq!(x.cells.get(C_SEL + b), 0, "never selected");
        }
        assert_eq!(x.cells.get(C_DIFF_N), 0);
    }
}

#[test]
fn horizon_option_body() {
    let x = micro!();
    let m = FakeMem::default();
    veh(&m);
    let (a, rec, e) = (0x0100_0000u32, 0x0200_0000u32, 0x0400_0014u32);
    car(&m, a, rec, e, 2);
    m.f(a + f::V, 300.0);
    let coarse = horizon(&inputs(300.0, Bind::Block, 0.0, 6), 300.0, H);
    m.f(a + f::H, coarse);
    let env_h = envelope(&inputs(300.0, Bind::Block, 0.0, 6));
    for (mode, written) in [(MicroMode::Count, false), (MicroMode::On, true)] {
        x.arm(&MicroConfig {
            mode,
            target: 1.0 / 90.0,
            horizon: true,
            start: StartMode::Off,
            ..MicroConfig::OFF
        });
        m.f(a + f::H, coarse - 30.0);
        x.horizon_after(&m, VEH, a, rec);
        assert_eq!(x.cells.get(C_HZ_EVAL), 1);
        let want = if written { env_h } else { coarse - 30.0 };
        assert_eq!(m.get_f(a + f::H), want, "{mode:?}");
        assert_eq!(x.cells.get(C_HZ_WRITTEN), u32::from(written));
    }
    // A standing car: no envelope.
    m.f(a + f::V, 0.0);
    x.horizon_after(&m, VEH, a, rec);
    assert_eq!(x.cells.get(C_HZ_EVAL), 1);
    x.horizon_after(&m, VEH, 0x10, rec);
    assert_eq!(x.cells.get(C_HZ_NO_AGENT), 1);
}

#[test]
fn lines_stay_under_the_limit() {
    use core::fmt::Write as _;
    let s = MicroSnapshot::all(u64::MAX);
    for body in [
        format!("{}", MainLine(&s)),
        format!("{}", DiffLine(&s)),
        format!("{}", HorizonLine(&s)),
    ] {
        let line = format!("micro_step hour (game min 1000000 -> 1000060): {body}");
        assert!(line.len() < 1900, "{} bytes: {line}", line.len());
    }
    let z = MicroSnapshot::default();
    let mut out = String::new();
    write!(out, "{}", MainLine(&z)).unwrap();
    assert!(out.contains("mean k n/a"));
    let mut out = String::new();
    write!(out, "{}", DiffLine(&z)).unwrap();
    assert!(out.starts_with("helper - game, 0 cars: final speed mean n/a m/dt"));
    let cfg = MicroConfig {
        mode: MicroMode::On,
        target: 0.0111,
        horizon: true,
        start: StartMode::Off,
        ..MicroConfig::OFF
    };
    let l = format!("{}", InstallLine(&cfg));
    assert!(l.starts_with("on (small step 0.0111 dt), envelope horizon at 0x735ecc, rules gen+path+flags (the helper's result goes to the game)"));
    assert!(l.len() < 1900);
    // Bins.
    assert_eq!(bin_of(-60.0, &DV_EDGES), 0);
    assert_eq!(bin_of(0.0, &DV_EDGES), 3);
    assert_eq!(bin_of(50.0, &DV_EDGES), 6);
    assert_eq!(scaled(-1.234, 100.0), 123);
    assert_eq!(scaled(f32::NAN, 100.0), 0);
    assert_eq!(scaled(1e30, 100.0), i32::MAX as u32);
}

#[test]
fn fold_and_delta() {
    let x = micro!();
    x.cells.bump(C_SEEN);
    x.cells.add(C_PIECES, 6);
    x.fold();
    let s = x.stats.snapshot();
    assert_eq!((s.get(C_SEEN), s.get(C_PIECES), s.frames), (1, 6, 1));
    assert_eq!(x.cells.get(C_SEEN), 0);
    let d = s.delta(&MicroSnapshot::default());
    assert_eq!(d, s);
}

// ---------------------------------------------------------------------------
// SPEC_MICRO_START: the standing start inside one car step.
//
// An independent model of the fine step for a queue (the stock game at h',
// written from SPEC_MICRO_START §1 and PSEUDO_CAR_STEP: per small step A
// for every car on the positions committed at the end of the previous
// small step, then C, then the commit), single precision. The head has no
// leader (free). The tie rule of SPEC_MICRO_START §1.2 (a standing car's
// tie counts as found) is applied here as in the helper, as the spec's own
// model shares one A routine for both.

#[derive(Clone)]
struct Q {
    x: Vec<f32>,
    v: Vec<f32>,
    a: Vec<f32>,
    bit0: Vec<bool>,
    bit2: Vec<bool>,
    g174: Vec<f32>,
    stuck: Vec<f32>,
    stood: Vec<f32>,
}

impl Q {
    /// `n` cars standing at `g0` behind each other (car 0 at 0), the
    /// followers bound (bits 0 and 2, `+0x174 = g0`), the head free.
    fn standing(g0: &[f32], a: &[f32]) -> Self {
        let n = a.len();
        let mut x = vec![0.0f32; n];
        for i in 1..n {
            x[i] = x[i - 1] - ((L + G) + g0[i]);
        }
        let mut q = Q {
            x,
            v: vec![0.0; n],
            a: a.to_vec(),
            bit0: vec![true; n],
            bit2: vec![true; n],
            g174: g0.to_vec(),
            stuck: vec![5.0; n],
            stood: vec![0.0; n],
        };
        q.bit0[0] = false;
        q.bit2[0] = false;
        q
    }

    fn gap(&self, i: usize) -> f32 {
        ((self.x[i - 1] - self.x[i]) - G) - L
    }

    /// One small step of `hp` for every car; returns which cars started
    /// (`v` 0 -> > 0) in it.
    fn piece(&mut self, hp: f32) -> Vec<bool> {
        let n = self.x.len();
        let dh = D * hp;
        let mut ds = vec![0.0f32; n];
        let mut started = vec![false; n];
        for i in 0..n {
            let v = self.v[i];
            let mut t = self.a[i] * hp + v;
            if t > VMAX {
                t = VMAX;
            }
            let hz = ((((1.0 / D) * v) * v) * 0.5 + hp * t) + G + L;
            // A: the leader search with the bit-2 hold.
            let found = if i == 0 {
                None
            } else {
                let g = self.gap(i);
                let r0 = (self.g174[i] + G) + L;
                let reach = if self.bit2[i] && r0 > hz { r0 } else { hz };
                let strict = (g + G) + L < reach;
                let tie = v == 0.0 && self.bit2[i] && g <= self.g174[i];
                (strict || tie).then_some(g)
            };
            let (mut tgt, mut b);
            match found {
                Some(g) => {
                    self.bit0[i] = true;
                    self.bit2[i] = true;
                    self.g174[i] = g;
                    tgt = 0.0f32;
                    let r = if v == 0.0 {
                        0.0
                    } else if !(g > 0.0) {
                        D
                    } else if g > hz {
                        self.bit0[i] = false;
                        tgt = VMAX;
                        D
                    } else {
                        (v * v) / (g * 2.0)
                    };
                    let r = if r > D * 1.1 { D * 1.1 } else { r };
                    let bb = r * hp;
                    b = if bb > v { v } else { bb };
                    if tgt == VMAX {
                        b = dh;
                    }
                }
                None => {
                    self.bit0[i] = false;
                    self.bit2[i] = false;
                    tgt = VMAX;
                    b = dh;
                }
            }
            if b > dh {
                b = dh;
            }
            let mut nv = v;
            if nv > tgt {
                let w = nv - b;
                nv = if tgt > w { tgt } else { w };
            } else if tgt > nv {
                let w = self.a[i] * hp + nv;
                nv = if w > tgt { tgt } else { w };
            }
            if !(nv > 0.0) {
                self.stuck[i] -= hp;
                self.stood[i] += hp;
            } else {
                self.stuck[i] = 5.0;
                self.stood[i] = 0.0;
            }
            if self.bit0[i] && nv <= 0.5 {
                nv = 0.0;
            }
            started[i] = v == 0.0 && nv > 0.0;
            self.v[i] = nv;
            ds[i] = hp * nv;
        }
        for i in 0..n {
            self.x[i] += ds[i];
        }
        started
    }

    /// One coarse step of `k` small steps; returns each car's first start
    /// piece (1-based, 0 = none) and its travel per small step.
    fn step(&mut self, k: u32) -> (Vec<u32>, Vec<[f32; MAX_K as usize]>) {
        let n = self.x.len();
        let hp = H / k as f32;
        let x0 = self.x.clone();
        let mut first = vec![0u32; n];
        let mut tr = vec![[0.0f32; MAX_K as usize]; n];
        for j in 0..k {
            let st = self.piece(hp);
            for i in 0..n {
                if st[i] && first[i] == 0 {
                    first[i] = j + 1;
                }
                tr[i][j as usize] = self.x[i] - x0[i];
            }
        }
        (first, tr)
    }
}

/// The leader path of a follower from its leader's per-small-step travel.
fn path_of(tr: &[f32; MAX_K as usize]) -> [f32; MAX_K as usize] {
    let mut p = [0.0f32; MAX_K as usize];
    p[1..].copy_from_slice(&tr[..MAX_K as usize - 1]);
    p
}

/// The helper for one standing follower `i` of `q` (bound, `v == 0`)
/// behind a leader with the per-small-step travel `lead`.
fn start_one(q: &Q, i: usize, lead: &[f32; MAX_K as usize], hold: Option<f32>, k: u32) -> Outcome {
    let mut inp = inputs(q.v[i], Bind::Leader, q.gap(i), k);
    inp.accel = q.a[i];
    inp.use_path = true;
    inp.path = path_of(lead);
    inp.hold = hold.or(Some(q.gap(i)));
    inp.stuck = q.stuck[i];
    inp.stood = q.stood[i];
    run(&inp)
}

/// The free run of a car from `v` (the head; its travel per small step).
fn free_run(v: f32, a: f32, k: u32) -> [f32; MAX_K as usize] {
    let mut inp = inputs(v, Bind::Leader, 1.0e9, k);
    inp.accel = a;
    inp.use_path = true;
    run(&inp).trace
}

/// SPEC_MICRO_START §3.3, g0 = 0.05 and 0.01, the head free from piece 1,
/// equal accel: the fine model reproduces the spec's table.
#[test]
fn the_fine_queue_model_reproduces_the_spec() {
    let a = [A; 5];
    let mut q = Q::standing(&[0.05; 5], &a);
    let x0 = q.x.clone();
    let (first, _) = q.step(6);
    let tr: Vec<f32> = (0..5).map(|i| q.x[i] - x0[i]).collect();
    let want_tr = [2.5926f32, 1.2639, 0.7160, 0.4280, 0.3704];
    let want_v = [66.67f32, 37.92, 21.11, 5.19, 22.22];
    for i in 0..5 {
        assert!(
            (tr[i] - want_tr[i]).abs() < 6e-4,
            "car {i} travel {}",
            tr[i]
        );
        assert!((q.v[i] - want_v[i]).abs() < 6e-3, "car {i} v {}", q.v[i]);
    }
    assert_eq!(&first[1..], &[2, 3, 4, 5]);
    let want_g = [1.379f32, 0.598, 0.338, 0.108];
    for i in 1..5 {
        assert!(
            (q.gap(i) - want_g[i - 1]).abs() < 1e-3,
            "g {i} {}",
            q.gap(i)
        );
    }
    let mut q = Q::standing(&[0.01; 5], &a);
    let x0 = q.x.clone();
    let _ = q.step(6);
    let want_tr = [2.5926f32, 1.2394, 0.6439, 0.2469, 0.1235];
    let want_v = [66.67f32, 41.77, 26.73, 11.11, 0.0];
    for i in 0..5 {
        assert!((q.x[i] - x0[i] - want_tr[i]).abs() < 6e-4, "0.01 car {i}");
        assert!(
            (q.v[i] - want_v[i]).abs() < 6e-3,
            "0.01 car {i} v {}",
            q.v[i]
        );
    }
    // Car 4 starts at piece 5, stands again at piece 6 (spec §1.4).
    assert!(q.bit0[4] && q.bit2[4]);
    assert!((q.stuck[4] - 4.9889).abs() < 1e-4 && (q.stood[4] - 0.0111).abs() < 1e-4);
}

// A queue of standing cars on the fake memory: car i = agent, record,
// entry (one vector, entry = vec + 20 i), transIdx 20 + i, leg 0x42, lane
// 1, standing with +0x174 = g0, +0x1c0 = the car ahead.
const QA: u32 = 0x0100_0000;
const QR: u32 = 0x0200_0000;
const QE: u32 = 0x0400_0000;

fn qcar(m: &FakeMem, i: u32, g0: f32) -> (u32, u32, u32) {
    let (a, rec, e) = (QA + 0x1000 * i, QR + 0x100 * i, QE + 20 * i);
    car(m, a, rec, e, 20 + i);
    m.wr(a + f::LANES, 1 << 16);
    m.f(a + f::V, 0.0);
    if i == 0 {
        m.wr(a + f::FLAGS, 0);
    } else {
        m.wr(a + f::FLAGS, 0x5);
        m.f(a + f::GAP, g0);
        m.wr(a + f::LEADER, 20 + i - 1);
    }
    (a, rec, e)
}

fn start_cfg(mode: MicroMode, start: StartMode) -> MicroConfig {
    MicroConfig {
        mode,
        target: 1.0 / 90.0,
        horizon: false,
        start,
        ..MicroConfig::OFF
    }
}

/// The worked queue through the real R1 / R2 bodies: returns each car's
/// travel (h·v_move, the game's ds) and final speed. `fine_head`: the
/// head's row holds the fine free run (spec (b)); else the head is the
/// game's coarse step (`v' = a·h`, spec (b′)).
fn worked_queue(x: &Micro<'_>, m: &FakeMem, g0: f32, fine_head: bool) -> Vec<(f32, f32)> {
    x.arm(&start_cfg(MicroMode::On, StartMode::On));
    x.state.stamp.store(7, Ordering::Relaxed);
    let mut out = Vec::new();
    for i in 0..5u32 {
        let (a, rec, e) = qcar(m, i, g0);
        let done = x.r1(m, &|| panic!("the stub runs the original"), VEH, a, rec, e);
        if i == 0 {
            assert!(!done, "the head is left to the game");
            // The game's coarse step of the free head.
            m.f(a + f::V, A * H);
            if fine_head {
                x.write_path(20, 6, &free_run(0.0, A, 6), false, None);
            }
        } else {
            assert!(done, "car {i} started");
        }
        let travel = H * m.get_f(a + f::V);
        x.r2(m, a);
        if i == 0 && fine_head {
            // The fine head's own step speed (its row as a helped car's).
            let s = free_run(0.0, A, 6)[5];
            x.track.rows[20][T_VBAR].store((s / H).to_bits(), Ordering::Relaxed);
            out.push((s, m.get_f(a + f::V)));
            continue;
        }
        out.push((travel, m.get_f(a + f::V)));
    }
    out
}

/// SPEC_MICRO_START §3.3 / §1.4: the five-car queue at g0 = 0.05 through
/// the bodies: (b) with the fine head equals fine, every field; (b′) with
/// the coarse head (the build: the head is not helped) gives the spec's
/// (b′) row; the coarse game's (c) row is the head alone.
#[test]
fn worked_five_car_queue() {
    let x = micro!();
    let m = FakeMem::default();
    veh(&m);
    // (b): identical to fine.
    let b = worked_queue(&x, &m, 0.05, true);
    let want_tr = [2.5926f32, 1.2639, 0.7160, 0.4280, 0.3704];
    let want_v = [66.67f32, 37.92, 21.11, 5.19, 22.22];
    for i in 0..5 {
        assert!(
            (b[i].0 - want_tr[i]).abs() < 6e-4,
            "(b) car {i} travel {}",
            b[i].0
        );
        assert!(
            (b[i].1 - want_v[i]).abs() < 6e-3,
            "(b) car {i} v {}",
            b[i].1
        );
    }
    // §1.4: the fields fine leaves (car 1..4).
    let fld = |i: u32, o: u32| m.rd(QA + 0x1000 * i + o);
    let fl = |i: u32, o: u32| m.get_f(QA + 0x1000 * i + o);
    let want = [
        // bit 0, bit 2, +0x174, +0x1c0
        (false, false, 0.4204f32, u32::MAX),
        (false, false, 0.2244, u32::MAX),
        (true, true, 0.1611, 22),
        (false, false, 0.0500, u32::MAX),
    ];
    for (n, w) in want.iter().enumerate() {
        let i = n as u32 + 1;
        let flags = fld(i, f::FLAGS);
        assert_eq!(flags & 1 != 0, w.0, "car {i} bit 0");
        assert_eq!(flags & 4 != 0, w.1, "car {i} bit 2");
        assert_eq!(flags & 0x10, 0, "car {i} bit 4");
        assert!(
            (fl(i, f::GAP) - w.2).abs() < 1e-3,
            "car {i} +0x174 {}",
            fl(i, f::GAP)
        );
        assert_eq!(fld(i, f::LEADER), w.3, "car {i} +0x1c0");
        assert_eq!(
            (fl(i, f::STUCK), fl(i, f::STOOD)),
            (5.0, 0.0),
            "car {i} timers"
        );
        assert!(fl(i, f::V) != 0.0, "car {i} moves");
        assert_eq!(
            m.get_f(QR + 0x100 * i + f::REC_TRIP),
            1.5 + H,
            "car {i} trip"
        );
    }
    assert_eq!(x.cells.get(C_ST_SEEN), 4);
    for (j, n) in [(2usize, 1u32), (3, 1), (4, 1), (5, 1)] {
        assert_eq!(x.cells.get(C_ST_PIECE + j - 1), n, "started at piece {j}");
    }
    assert_eq!(x.cells.get(C_ST_CHAIN), 3, "cars 2..4 behind a started car");
    // (b′): the head coarse (S·m/k).
    let bp = worked_queue(&x, &m, 0.05, false);
    let want_tr = [4.4444f32, 1.8519, 0.8426, 0.4814, 0.3704];
    let want_v = [66.67f32, 55.56, 26.81, 10.00, 22.22];
    for i in 0..5 {
        assert!(
            (bp[i].0 - want_tr[i]).abs() < 6e-4,
            "(b') car {i} travel {}",
            bp[i].0
        );
        assert!(
            (bp[i].1 - want_v[i]).abs() < 6e-3,
            "(b') car {i} v {}",
            bp[i].1
        );
    }
    // g0 = 0.01 with the fine head: car 4 starts and stands again.
    let b1 = worked_queue(&x, &m, 0.01, true);
    let want_tr = [2.5926f32, 1.2394, 0.6439, 0.2469, 0.1235];
    let want_v = [66.67f32, 41.77, 26.73, 11.11, 0.0];
    for i in 0..5 {
        assert!(
            (b1[i].0 - want_tr[i]).abs() < 6e-4,
            "0.01 car {i} travel {}",
            b1[i].0
        );
        assert!(
            (b1[i].1 - want_v[i]).abs() < 6e-3,
            "0.01 car {i} v {}",
            b1[i].1
        );
    }
    assert_eq!(fld(4, f::FLAGS) & 5, 5, "car 4 bound again");
    assert!((fl(4, f::GAP) - 0.01).abs() < 1e-4);
    assert_eq!(fld(4, f::LEADER), 23);
    assert!((fl(4, f::STUCK) - 4.9889).abs() < 1e-4 && (fl(4, f::STOOD) - 0.0111).abs() < 1e-4);
}

/// A small xorshift for the random queues.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 40) as f32 / (1u64 << 24) as f32
    }
}

/// SPEC_MICRO_START §3.2 / §5.1: 400 random queues of 6 (g0 ~ U[0,
/// a·h'²), a ~ U(950, 1050)), the head free with its fine record: after
/// the start step the helper equals the fine model (positions and speeds
/// within 5e-4 m / 1e-3 m/dt, start pieces equal), with no overlap.
#[test]
fn random_queues_start_step_equals_fine() {
    let mut r = Rng(0x9E37_79B9_7F4A_7C15);
    let k = 6u32;
    let hp = H / k as f32;
    let (mut max_dx, mut max_dv, mut min_g, mut started) = (0.0f32, 0.0f32, f32::MAX, 0u32);
    for _ in 0..400 {
        let a: Vec<f32> = (0..6).map(|_| 950.0 + 100.0 * r.next()).collect();
        let g0: Vec<f32> = (0..6).map(|i| a[i] * hp * hp * r.next()).collect();
        let q0 = Q::standing(&g0, &a);
        let mut fine = q0.clone();
        let (first, _) = fine.step(k);
        let mut lead = free_run(0.0, a[0], k);
        let mut xs = vec![q0.x[0] + lead[k as usize - 1]];
        for i in 1..6 {
            let o = start_one(&q0, i, &lead, None, k);
            assert_eq!(o.first_move, first[i], "start piece of car {i}");
            started += u32::from(o.first_move != 0);
            let x = q0.x[i] + o.s;
            max_dx = max_dx.max((x - fine.x[i]).abs());
            max_dv = max_dv.max((o.v - fine.v[i]).abs());
            min_g = min_g.min(((xs[i - 1] - x) - G) - L);
            xs.push(x);
            lead = o.trace;
        }
    }
    eprintln!(
        "random queues: max |x - x_fine| {max_dx:.6} m, max |v - v_fine| {max_dv:.6}, min end g {min_g:.4} m, started {started}"
    );
    assert!(max_dx < 5e-4 && max_dv < 1e-3, "{max_dx} {max_dv}");
    assert!(min_g >= 0.0, "overlap {min_g}");
    assert!(
        started > 1500,
        "most followers start in the step ({started})"
    );
}

/// SPEC_MICRO_START §5.3 (part B of the brief): over 8 coarse steps, every
/// car stepped by the helper (the free-car extension of the model, the
/// array record), the first small step's hold taken three ways. The
/// build's rule (the saved hold of the previous step's last small step,
/// `Micro::saved_hold`) equals the fine model (0.000 m); A's fresh
/// `+0x174` (the strict test a rounding tie, resolved as found in the
/// spec's f32 model, emulated here by a hold 1 mm above A's gap) drifts by
/// metres; no hold at all drifts by decimetres.
#[test]
fn the_first_small_step_hold_is_the_saved_one() {
    #[derive(Clone, Copy, PartialEq, Debug)]
    enum Hold {
        Fresh,
        NoneAtAll,
        Saved,
    }
    let k = 6u32;
    let hp = H / k as f32;
    let mut worst = [(0.0f32, 0.0f32); 3];
    for (vi, var) in [Hold::Fresh, Hold::NoneAtAll, Hold::Saved]
        .into_iter()
        .enumerate()
    {
        let mut r = Rng(0x2545_F491_4F6C_DD1D);
        for _ in 0..400 {
            let a: Vec<f32> = (0..6).map(|_| 950.0 + 100.0 * r.next()).collect();
            let g0: Vec<f32> = (0..6).map(|i| a[i] * hp * hp * r.next()).collect();
            let mut fine = Q::standing(&g0, &a);
            let mut q = fine.clone();
            let mut saved: Vec<Option<f32>> = g0.iter().map(|g| Some(*g)).collect();
            saved[0] = None;
            for _ in 0..8 {
                let _ = fine.step(k);
                let start = q.clone();
                let mut lead = [0.0f32; MAX_K as usize];
                for i in 0..6 {
                    let mut inp = inputs(start.v[i], Bind::Leader, 1.0e9, k);
                    inp.accel = a[i];
                    inp.use_path = true;
                    inp.stuck = start.stuck[i];
                    inp.stood = start.stood[i];
                    if i > 0 {
                        let g = start.gap(i);
                        inp.gap = g;
                        inp.path = path_of(&lead);
                        let v = start.v[i];
                        let hc = horizon(&inp, v, H);
                        let a_finds = (g + G) + L < hc;
                        inp.hold = if v == 0.0 {
                            Some(saved[i].unwrap_or(g))
                        } else {
                            match var {
                                Hold::Saved => saved[i],
                                Hold::NoneAtAll => None,
                                Hold::Fresh => a_finds.then_some(g + 1.0e-3),
                            }
                        };
                    }
                    let o = run(&inp);
                    q.x[i] = start.x[i] + o.s;
                    q.v[i] = o.v;
                    q.stuck[i] = o.stuck;
                    q.stood[i] = o.stood;
                    saved[i] = o.hold;
                    lead = o.trace;
                }
                for i in 0..6 {
                    let w = &mut worst[vi];
                    w.0 = w.0.max((q.x[i] - fine.x[i]).abs());
                    if i > 0 {
                        w.1 = w.1.min(q.gap(i) - fine.gap(i));
                    }
                }
            }
        }
    }
    eprintln!(
        "8 steps, 400 queues: max |x - x_fine| / min g - g_fine: fresh {:.3} / {:.3}, none {:.3} / {:.3}, saved {:.6} / {:.6}",
        worst[0].0, worst[0].1, worst[1].0, worst[1].1, worst[2].0, worst[2].1
    );
    assert!(
        worst[2].0 < 5e-4 && worst[2].1 > -5e-4,
        "saved {:?}",
        worst[2]
    );
    assert!(worst[0].0 > 0.5, "the fresh +0x174 drifts {:?}", worst[0]);
    assert!(
        worst[1].0 > worst[2].0 + 0.01,
        "no hold drifts {:?}",
        worst[1]
    );
}

/// A leader (car 0, moving coarse at 66.67) and a standing follower (car 1)
/// at g0 = 0.05 in generation 7; returns the follower's agent, record and
/// entry.
fn pair(x: &Micro<'_>, m: &FakeMem, start: StartMode) -> (u32, u32, u32) {
    let mode = if start == StartMode::On {
        MicroMode::On
    } else {
        MicroMode::Count
    };
    x.arm(&start_cfg(mode, start));
    x.state.stamp.store(7, Ordering::Relaxed);
    let (a0, r0, e0) = qcar(m, 0, 0.0);
    m.f(a0 + f::V, 30.0);
    assert!(!x.r1(m, &|| {}, VEH, a0, r0, e0));
    m.f(a0 + f::V, A * H);
    x.r2(m, a0);
    qcar(m, 1, 0.05)
}

/// Gate e0b0df6 C1: the lane is the BYTE `+0x1d2`. The target lane `+0x1d3`
/// (the next byte of the word at `+0x1d0`) must not make a leader in the
/// same lane a foreign row; another lane byte still does.
#[test]
fn the_target_lane_byte_does_not_make_the_leader_foreign() {
    let x = micro!();
    let m = FakeMem::default();
    veh(&m);
    let cell = C_ST_WHY + StartWhy::Foreign as usize;
    let (a, rec, e) = pair(&x, &m, StartMode::On);
    m.wr(a + f::LANES, (1 << 16) | (3 << 24));
    let foreign = x.cells.get(cell);
    let _ = x.r1(&m, &|| {}, VEH, a, rec, e);
    assert_eq!(x.cells.get(cell), foreign, "same lane, another target lane");
    let (a, rec, e) = pair(&x, &m, StartMode::On);
    m.wr(a + f::LANES, (2 << 16) | (3 << 24));
    let _ = x.r1(&m, &|| {}, VEH, a, rec, e);
    assert_eq!(x.cells.get(cell), foreign + 1, "another lane");
}

/// SPEC_MICRO_START §5.2: every case in which a standing follower is not
/// started, each counted under its own reason; the car is left to the game
/// (R1 returns false, nothing written).
#[test]
fn a_standing_car_is_not_started_when() {
    let x = micro!();
    let m = FakeMem::default();
    veh(&m);
    let snap = |m: &FakeMem, a: u32| {
        [f::V, f::FLAGS, f::GAP, f::LEADER, f::STUCK, f::STOOD].map(|o| m.rd(a + o))
    };
    let not_started = |x: &Micro<'_>, m: &FakeMem, (a, rec, e): (u32, u32, u32), cell: usize| {
        let before = snap(m, a);
        let n = x.cells.get(cell);
        assert!(!x.r1(m, &|| panic!("the stub runs it"), VEH, a, rec, e));
        assert_eq!(x.cells.get(cell), n + 1, "cell {cell}");
        assert_eq!(snap(m, a), before, "nothing written");
        assert_eq!(x.final_for(a), None);
        assert_eq!(m.get_f(rec + f::REC_TRIP), 1.5);
    };
    // The exclusions (one bit of each group, and +0x188 set).
    for (bit, grp) in [
        (1u32, 0usize),
        (4, 1),
        (5, 2),
        (8, 2),
        (9, 3),
        (10, 4),
        (17, 4),
        (22, 4),
        (18, 5),
        (20, 5),
        (12, 6),
        (13, 6),
    ] {
        let c = pair(&x, &m, StartMode::On);
        m.wr(c.0 + f::FLAGS, 0x5 | 1 << bit);
        not_started(&x, &m, c, C_ST_EXCL + grp);
    }
    assert_eq!(f::START_MASK, 0x005E_07F2);
    let c = pair(&x, &m, StartMode::On);
    m.f(c.0 + f::LINE, 40.0);
    not_started(&x, &m, c, C_ST_EXCL + 1);
    // +0x180 <= h.
    let c = pair(&x, &m, StartMode::On);
    m.f(c.0 + f::STUCK, H);
    not_started(&x, &m, c, C_ST_WHY + StartWhy::Stuck as usize);
    // k = 1.
    let c = pair(&x, &m, StartMode::On);
    x.state.target.store(0.1f32.to_bits(), Ordering::Relaxed);
    not_started(&x, &m, c, C_ST_WHY + StartWhy::K1 as usize);
    // A bad entry.
    let c = pair(&x, &m, StartMode::On);
    not_started(&x, &m, (c.0, c.1, 0x10), C_ST_WHY + StartWhy::Bad as usize);
    // No leader.
    let c = pair(&x, &m, StartMode::On);
    m.wr(c.0 + f::LEADER, u32::MAX);
    not_started(&x, &m, c, C_ST_WHY + StartWhy::NoLeader as usize);
    // The row missing (never written: a cleared table).
    let c = pair(&x, &m, StartMode::On);
    m.wr(c.0 + f::LEADER, 40);
    not_started(&x, &m, c, C_ST_WHY + StartWhy::Missing as usize);
    // Stale: written in another sub-step.
    let c = pair(&x, &m, StartMode::On);
    x.state.stamp.store(8, Ordering::Relaxed);
    not_started(&x, &m, c, C_ST_WHY + StartWhy::Stale as usize);
    // The leader's R2 did not run.
    let c = pair(&x, &m, StartMode::On);
    x.track.rows[20][T_VBAR].store(VBAR_NONE, Ordering::Relaxed);
    not_started(&x, &m, c, C_ST_WHY + StartWhy::NotStepped as usize);
    // Foreign: another leg, another lane, another k.
    let c = pair(&x, &m, StartMode::On);
    m.wr(c.0 + f::LEG, 0x44);
    not_started(&x, &m, c, C_ST_WHY + StartWhy::Foreign as usize);
    let c = pair(&x, &m, StartMode::On);
    m.wr(c.0 + f::LANES, 2 << 16);
    not_started(&x, &m, c, C_ST_WHY + StartWhy::Foreign as usize);
    let c = pair(&x, &m, StartMode::On);
    x.write_path(20, 7, &[0.1; MAX_K as usize], false, None);
    not_started(&x, &m, c, C_ST_WHY + StartWhy::Foreign as usize);
    // The leader in a lane change (the row's mark, gate 929db5e C1).
    for lc in [0x1000u32, 0x2000] {
        x.arm(&start_cfg(MicroMode::On, StartMode::On));
        x.state.stamp.store(7, Ordering::Relaxed);
        let (a0, r0, e0) = qcar(&m, 0, 0.0);
        m.wr(a0 + f::FLAGS, lc);
        assert!(!x.r1(&m, &|| {}, VEH, a0, r0, e0));
        m.f(a0 + f::V, A * H);
        x.r2(&m, a0);
        let c = qcar(&m, 1, 0.05);
        not_started(&x, &m, c, C_ST_WHY + StartWhy::LeaderLane as usize);
    }
    // The leader did not move.
    x.arm(&start_cfg(MicroMode::On, StartMode::On));
    x.state.stamp.store(7, Ordering::Relaxed);
    let (a0, r0, e0) = qcar(&m, 0, 0.0);
    assert!(!x.r1(&m, &|| {}, VEH, a0, r0, e0));
    m.f(a0 + f::V, 0.0);
    x.r2(&m, a0);
    let c = qcar(&m, 1, 0.05);
    not_started(&x, &m, c, C_ST_WHY + StartWhy::NoMove as usize);
    // The leader moved too little (fine keeps the car too): a leader
    // record of 0.01 m by the last small step.
    let c = pair(&x, &m, StartMode::On);
    let mut tiny = [0.0f32; MAX_K as usize];
    tiny[4] = 0.01;
    x.write_path(20, 6, &tiny, false, None);
    not_started(&x, &m, c, C_ST_WHY + StartWhy::Little as usize);
    // A tie: a coarse-formed gap (1 m >= a·h'^2) behind a leader that
    // moves only in the last small step: held by g <= g_hold to the end.
    let c = pair(&x, &m, StartMode::On);
    m.f(c.0 + f::GAP, 1.0);
    let mut late = [0.0f32; MAX_K as usize];
    late[5] = 0.12;
    x.write_path(20, 6, &late, false, None);
    not_started(&x, &m, c, C_ST_WHY + StartWhy::Tie as usize);
    // The same gap behind a leader that moved at piece 2: released at
    // piece 3 (one piece after its first motion), not by creeping.
    let c = pair(&x, &m, StartMode::On);
    m.f(c.0 + f::GAP, 1.0);
    let mut early = [0.0f32; MAX_K as usize];
    for (j, t) in early.iter_mut().enumerate().skip(1) {
        *t = 0.1 * j as f32;
    }
    x.write_path(20, 6, &early, false, None);
    let n = x.cells.get(C_ST_PIECE + 2);
    assert!(x.r1(&m, &|| {}, VEH, c.0, c.1, c.2));
    assert_eq!(x.cells.get(C_ST_PIECE + 2), n + 1, "started at piece 3");
    // Not a standing follower (v > 0, or bit 2 / bit 0 clear): not seen.
    let c = pair(&x, &m, StartMode::On);
    let seen = x.cells.get(C_ST_SEEN);
    m.wr(c.0 + f::FLAGS, 0x1);
    assert!(!x.r1(&m, &|| {}, VEH, c.0, c.1, c.2));
    m.wr(c.0 + f::FLAGS, 0x4);
    assert!(!x.r1(&m, &|| {}, VEH, c.0, c.1, c.2));
    assert_eq!(x.cells.get(C_ST_SEEN), seen);
    // Start off: a standing follower is left to the game, not counted.
    x.arm(&start_cfg(MicroMode::On, StartMode::Off));
    let c = qcar(&m, 1, 0.05);
    assert!(!x.r1(&m, &|| {}, VEH, c.0, c.1, c.2));
    assert_eq!(x.cells.get(C_ST_SEEN), 0);
}

/// `count` computes and counts and changes nothing: the original runs (R1
/// false), the agent and record are untouched, R2 writes nothing; the
/// counted record goes into the car's own row so the car behind is counted
/// in the same step (the chain), with the game's v' = 0 as its speed.
#[test]
fn count_changes_nothing() {
    let x = micro!();
    let m = FakeMem::default();
    veh(&m);
    for micro in [MicroMode::Count, MicroMode::On] {
        x.arm(&start_cfg(micro, StartMode::Count));
        x.state.stamp.store(7, Ordering::Relaxed);
        let mut cars = Vec::new();
        for i in 0..5u32 {
            let c = qcar(&m, i, 0.05);
            let before: Vec<u32> = (0..0x80).map(|w| m.rd(c.0 + 4 * w)).collect();
            assert!(!x.r1(&m, &|| {}, VEH, c.0, c.1, c.2), "car {i}");
            let after: Vec<u32> = (0..0x80).map(|w| m.rd(c.0 + 4 * w)).collect();
            assert_eq!(before, after, "car {i}: agent untouched");
            assert_eq!(m.get_f(c.1 + f::REC_TRIP), 1.5);
            assert_eq!(x.final_for(c.0), None);
            if i == 0 {
                m.f(c.0 + f::V, A * H);
            }
            x.r2(&m, c.0);
            assert_eq!(x.cells.get(C_R2_WRITTEN), 0);
            cars.push(c);
        }
        for (j, n) in [(2usize, 1u32), (3, 1), (4, 1), (5, 1)] {
            assert_eq!(x.cells.get(C_ST_PIECE + j - 1), n, "{micro:?} piece {j}");
        }
        assert_eq!(x.cells.get(C_ST_CHAIN), 3);
        let n = 4u64;
        let t = x.cells.get(C_ST_TRAVEL);
        // (b′) travel of cars 1..4: 1.8519 + 0.8426 + 0.4814 + 0.3704 m.
        assert!((f64::from(t) / 1000.0 - 3.546).abs() < 0.005, "{t}");
        let bins: u32 = (0..ST_BINS).map(|b| x.cells.get(C_ST_TRAVEL_BIN + b)).sum();
        assert_eq!(u64::from(bins), n);
    }
}

/// §36.45 / §36.46: the rule mask setting (`SC13_MICRO_RULES`): unset is
/// `gen,path,flags`; `all` is every rule that is not retired; `lower` and
/// `line` are refused with their reasons; the line always shows the mask.
/// The diagnostic switch `SC13_MICRO_TWO_RATE_DIAG`: the micro step with a
/// two-rate class list in the old form, and nothing else of two-rate.
#[test]
fn two_rate_diag_accepts_only_an_old_form_class_list() {
    use crate::two_rate::{CLASS_FLOW, CLASS_QUEUE, CLASS_STILL, MODE_NONE, MODE_SKIP, PARTS_FORM};
    let base = crate::car_step::CarStepConfig::default();
    let with = |two_rate: u32| crate::car_step::CarStepConfig { two_rate, ..base };
    let p = |cs: &crate::car_step::CarStepConfig, pairs: &[(&str, &str)]| {
        MicroConfig::from_env(env(pairs), false, cs, false)
    };
    let on = [(MICRO_STEP_ENV, "0.0125")];
    let diag = [(MICRO_STEP_ENV, "0.0125"), (MICRO_TWO_RATE_DIAG_ENV, "1")];
    // Refused without the switch, and with it set to 0, verbatim as before.
    for pairs in [
        &on[..],
        &[(MICRO_STEP_ENV, "0.0125"), (MICRO_TWO_RATE_DIAG_ENV, "0")][..],
    ] {
        let e = p(&with(CLASS_STILL), pairs).unwrap_err();
        assert_eq!(e.problem, MicroEnvProblem::TwoRate);
        assert_eq!(
            e.to_string(),
            "SC13_MICRO_STEP=\"0.0125\": not valid with SC13_CAR_STEP_TWO_RATE (two-rate stepping swaps h around the integrator and owns the horizon call 0x735ecc)"
        );
    }
    // Accepted with the switch: every class list in the old form.
    for classes in [
        CLASS_STILL,
        CLASS_STILL | CLASS_QUEUE,
        CLASS_FLOW,
        CLASS_STILL | CLASS_QUEUE | CLASS_FLOW,
    ] {
        let c = p(&with(classes), &diag).unwrap();
        assert_eq!(c.mode, MicroMode::On, "{classes}");
    }
    // Still refused with the switch: the skip rule, `none`, the parts form
    // (they redirect other sites, the pre-pass call 0x7360b7 among them).
    for mode in [
        MODE_SKIP,
        MODE_NONE | PARTS_FORM,
        CLASS_STILL | PARTS_FORM,
        CLASS_STILL | crate::two_rate::COARSE_BOXES | PARTS_FORM,
    ] {
        let e = p(&with(mode), &diag).unwrap_err();
        assert_eq!(e.problem, MicroEnvProblem::TwoRate, "{mode}");
    }
    // The helper's horizon option owns 0x735ecc, as two-rate does.
    let e = p(
        &with(CLASS_STILL),
        &[
            (MICRO_STEP_ENV, "0.0125"),
            (MICRO_TWO_RATE_DIAG_ENV, "1"),
            (MICRO_STEP_HORIZON_ENV, "1"),
        ],
    )
    .unwrap_err();
    assert_eq!(e.problem, MicroEnvProblem::TwoRate);
    // A bad value of the switch.
    let e = p(
        &with(CLASS_STILL),
        &[(MICRO_STEP_ENV, "0.0125"), (MICRO_TWO_RATE_DIAG_ENV, "yes")],
    )
    .unwrap_err();
    assert_eq!(
        e.to_string(),
        "SC13_MICRO_TWO_RATE_DIAG=\"yes\": expected 0 or 1"
    );
    // Without two-rate the switch changes nothing.
    let c = p(&base, &diag).unwrap();
    assert_eq!(c.mode, MicroMode::On);
}

#[test]
fn rules_parse_arm_and_rejections() {
    let cs = crate::car_step::CarStepConfig::default();
    let p = |pairs: &[(&str, &str)]| MicroConfig::from_env(env(pairs), false, &cs, false);
    assert_eq!(MicroConfig::default(), MicroConfig::OFF);
    assert_eq!(MicroConfig::OFF.rules, RULES_DEFAULT);
    assert_eq!(RULES_DEFAULT, RULE_GEN | RULE_PATH | RULE_FLAGS);
    assert_eq!(
        RULES_ALL,
        RULE_GEN
            | RULE_PATH
            | RULE_OTHER
            | RULE_FLAGS
            | RULE_PREDICT
            | RULE_LANE
            | RULE_LANELEAD
            | RULE_STARTPRED
    );
    assert_eq!(RULE_PREDICT, 1 << 6, "after flags");
    // §36.49: the new bits follow noline; the count-only ones are not in
    // `all`, and none of them is in the default.
    assert_eq!(
        (
            RULE_LANE,
            RULE_LANELEAD,
            RULE_STARTPRED,
            RULE_WHY,
            RULE_FREE,
            RULE_FREECOUNT
        ),
        (1 << 8, 1 << 9, 1 << 10, 1 << 11, 1 << 12, 1 << 13)
    );
    assert_eq!(
        RULES_ALL & (RULE_WHY | RULE_FREECOUNT | RULE_NOLINE | RULE_FREE),
        0
    );
    assert_eq!(RULES_DEFAULT & RULES_49, 0);
    // Unset: the default, shown.
    let c = p(&[(MICRO_STEP_ENV, "0.0125")]).unwrap();
    assert_eq!(c.rules, RULES_DEFAULT);
    assert_eq!(
        format!("{c}"),
        "on (small step 0.0125 dt), rules gen+path+flags"
    );
    for (v, want, shown) in [
        (
            "all",
            RULES_ALL,
            "gen+path+other+flags+predict+lane+lanelead+startpredict",
        ),
        (
            " ALL ",
            RULES_ALL,
            "gen+path+other+flags+predict+lane+lanelead+startpredict",
        ),
        ("none", 0, "none"),
        ("gen", RULE_GEN, "gen"),
        ("gen,path,flags", RULES_DEFAULT, "gen+path+flags"),
        (
            "flags, Gen ,OTHER",
            RULE_GEN | RULE_OTHER | RULE_FLAGS,
            "gen+other+flags",
        ),
        (
            "gen,other,predict",
            RULE_GEN | RULE_OTHER | RULE_PREDICT,
            "gen+other+predict",
        ),
        (
            "gen,path,other,flags,predict",
            RULES_ALL & !RULES_49,
            "gen+path+other+flags+predict",
        ),
        // §36.49.
        (
            "gen,path,flags,other,lane,lanelead",
            RULE_GEN | RULE_PATH | RULE_FLAGS | RULE_OTHER | RULE_LANE | RULE_LANELEAD,
            "gen+path+other+flags+lane+lanelead",
        ),
        (
            "gen,startpredict,why",
            RULE_GEN | RULE_STARTPRED | RULE_WHY,
            "gen+startpredict+why",
        ),
        ("freecount", RULE_FREECOUNT, "freecount"),
    ] {
        let c = p(&[(MICRO_STEP_ENV, "0.0125"), (MICRO_RULES_ENV, v)]).unwrap();
        assert_eq!(c.rules, want, "{v}");
        assert_eq!(
            format!("{c}"),
            format!("on (small step 0.0125 dt), rules {shown}"),
            "{v}"
        );
    }
    // The count mode takes it too, and shows it.
    let c = p(&[(MICRO_STEP_ENV, "count"), (MICRO_RULES_ENV, "none")]).unwrap();
    assert_eq!((c.mode, c.rules), (MicroMode::Count, 0));
    assert_eq!(format!("{c}"), "count (small step 1/90 dt), rules none");
    for bad in ["", "1", "63", "gen;path", "gen,,path", "walls", "all,gen"] {
        let e = p(&[(MICRO_STEP_ENV, "0.0125"), (MICRO_RULES_ENV, bad)]).unwrap_err();
        assert_eq!(
            e.to_string(),
            format!(
                "SC13_MICRO_RULES={bad:?}: expected all, none or a comma list of gen, path, other, flags, predict, lane, lanelead, startpredict, redline, unblock, rollhold (diagnostic: noline, why, freecount)"
            )
        );
    }
    // The retired names, verbatim.
    for bad in ["lower", "gen,LOWER", "gen,path,other,lower,flags"] {
        let e = p(&[(MICRO_STEP_ENV, "0.0125"), (MICRO_RULES_ENV, bad)]).unwrap_err();
        assert_eq!(e.problem, MicroEnvProblem::RulesRetiredLower, "{bad}");
        assert_eq!(
            e.to_string(),
            format!(
                "SC13_MICRO_RULES={bad:?}: lower is retired (it failed the image check of 2877e6a: a leader that starts a lane change in this sub-step can travel less than the bound; replaced by predict)"
            )
        );
    }
    for bad in ["free", "gen,path,flags,FREE"] {
        let e = p(&[(MICRO_STEP_ENV, "0.0125"), (MICRO_RULES_ENV, bad)]).unwrap_err();
        assert_eq!(e.problem, MicroEnvProblem::RulesRetiredFree, "{bad}");
        assert_eq!(
            e.to_string(),
            format!(
                "SC13_MICRO_RULES={bad:?}: free is refused (36.49: exact for the free car itself, but a follower left to the coarse step then closes on it by the Euler gain; the host model's smallest bumper gap fell to -1.31 m and headways under 30 s by 7 to 11 points; use freecount to count)"
            )
        );
    }
    for bad in ["line", "gen, line"] {
        let e = p(&[(MICRO_STEP_ENV, "0.0125"), (MICRO_RULES_ENV, bad)]).unwrap_err();
        assert_eq!(e.problem, MicroEnvProblem::RulesRetiredLine, "{bad}");
        assert_eq!(
            e.to_string(),
            format!(
                "SC13_MICRO_RULES={bad:?}: line is retired (it frees cars that have not crossed: a link car can have a line distance below 0 before it crosses, Q17)"
            )
        );
    }
    let e = p(&[(MICRO_RULES_ENV, "none")]).unwrap_err();
    assert_eq!(
        e.to_string(),
        "SC13_MICRO_RULES=\"none\": only with SC13_MICRO_STEP (count or a small step)"
    );
    for bad in [
        "path",
        "other,flags",
        "predict",
        "lane",
        "lanelead",
        "startpredict",
        "why",
        "freecount,lane",
    ] {
        let e = p(&[(MICRO_STEP_ENV, "0.0125"), (MICRO_RULES_ENV, bad)]).unwrap_err();
        assert_eq!(e.problem, MicroEnvProblem::RulesNeedGen, "{bad}");
        assert_eq!(
            e.to_string(),
            format!(
                "SC13_MICRO_RULES={bad:?}: path, other, predict, lane, lanelead, startpredict and why need gen (they act only on rows dated by the sub-step serial)"
            )
        );
    }
    for bad in ["gen,predict", "gen,path,flags,predict"] {
        let e = p(&[(MICRO_STEP_ENV, "0.0125"), (MICRO_RULES_ENV, bad)]).unwrap_err();
        assert_eq!(e.problem, MicroEnvProblem::RulesPredictNeedsOther, "{bad}");
        assert_eq!(
            e.to_string(),
            format!(
                "SC13_MICRO_RULES={bad:?}: predict needs other (the leaders it predicts are box cars and cars stepped later in the pass, in other vectors)"
            )
        );
    }
    // The arm stores the mask; a later arm without the setting restores
    // the default.
    let x = micro!();
    x.arm(&MicroConfig {
        mode: MicroMode::On,
        target: 0.0125,
        rules: RULE_GEN | RULE_FLAGS,
        ..MicroConfig::OFF
    });
    assert_eq!(x.state.rules.load(Ordering::Relaxed), RULE_GEN | RULE_FLAGS);
    x.arm(&MicroConfig {
        mode: MicroMode::On,
        target: 0.0125,
        ..MicroConfig::OFF
    });
    assert_eq!(x.state.rules.load(Ordering::Relaxed), RULES_DEFAULT);
    // The install line names the mask in force.
    let line = InstallLine(&MicroConfig {
        mode: MicroMode::On,
        target: 0.0125,
        rules: RULES_ALL,
        ..MicroConfig::OFF
    })
    .to_string();
    assert!(
        line.starts_with("on (small step 0.0125 dt), rules gen+path+other+flags+predict+lane+lanelead+startpredict ("),
        "{line}"
    );
}

#[test]
fn start_parse_and_rejections() {
    let cs = crate::car_step::CarStepConfig::default();
    let p = |pairs: &[(&str, &str)]| MicroConfig::from_env(env(pairs), false, &cs, false);
    let c = p(&[(MICRO_STEP_ENV, "0.0111")]).unwrap();
    assert_eq!(c.start, StartMode::Off);
    for (v, want) in [
        ("off", StartMode::Off),
        ("OFF", StartMode::Off),
        ("count", StartMode::Count),
        (" 1 ", StartMode::On),
    ] {
        let c = p(&[(MICRO_STEP_ENV, "0.0111"), (MICRO_START_ENV, v)]).unwrap();
        assert_eq!(c.start, want, "{v}");
    }
    let c = p(&[(MICRO_STEP_ENV, "count"), (MICRO_START_ENV, "count")]).unwrap();
    assert_eq!((c.mode, c.start), (MicroMode::Count, StartMode::Count));
    assert!(!c.changes_game(), "count with count stays pure vanilla");
    assert_eq!(
        format!("{c}"),
        "count (small step 1/90 dt), standing start count, rules gen+path+flags"
    );
    let c = p(&[(MICRO_STEP_ENV, "0.0111"), (MICRO_START_ENV, "1")]).unwrap();
    assert_eq!(
        format!("{c}"),
        "on (small step 0.0111 dt), standing start on, rules gen+path+flags"
    );
    // Off without the micro step is fine.
    assert_eq!(p(&[(MICRO_START_ENV, "off")]).unwrap(), MicroConfig::OFF);
    for bad in ["2", "yes", "", "on"] {
        let e = p(&[(MICRO_STEP_ENV, "0.0111"), (MICRO_START_ENV, bad)]).unwrap_err();
        assert_eq!(
            e.to_string(),
            format!("SC13_MICRO_START={bad:?}: expected off, count or 1")
        );
    }
    let e = p(&[(MICRO_START_ENV, "count")]).unwrap_err();
    assert_eq!(
        e.to_string(),
        "SC13_MICRO_START=\"count\": only with SC13_MICRO_STEP (count or a small step)"
    );
    let e = p(&[(MICRO_STEP_ENV, "off"), (MICRO_START_ENV, "1")]).unwrap_err();
    assert_eq!(e.problem, MicroEnvProblem::StartAlone);
    let e = p(&[(MICRO_STEP_ENV, "count"), (MICRO_START_ENV, "1")]).unwrap_err();
    assert_eq!(
        e.to_string(),
        "SC13_MICRO_START=\"1\": 1 needs SC13_MICRO_STEP at a small step (with SC13_MICRO_STEP=count use SC13_MICRO_START=count)"
    );
    let pt = crate::car_step::CarStepConfig {
        part_time: true,
        ..cs
    };
    let e = MicroConfig::from_env(
        env(&[(MICRO_STEP_ENV, "0.0111"), (MICRO_START_ENV, "count")]),
        false,
        &pt,
        false,
    )
    .unwrap_err();
    // §36.45: the micro step itself now needs the serial: its refusal
    // comes first (the start's own is kept for the record).
    assert_eq!(
        e.to_string(),
        "SC13_MICRO_STEP=\"0.0111\": not valid with SC13_CAR_STEP_PART_TIME (the leader rows count only when written in this car sub-step; the sub-step serial is kept at the pre-pass call #6 0x7360b7, where the part timers put their own stub)"
    );
    for v in ["count", "0.0111"] {
        let e = MicroConfig::from_env(env(&[(MICRO_STEP_ENV, v)]), false, &pt, false).unwrap_err();
        assert_eq!(e.problem, MicroEnvProblem::PartTime, "{v}");
    }
    assert_eq!(
        MicroEnvError {
            value: "count".into(),
            problem: MicroEnvProblem::StartPartTime
        }
        .to_string(),
        "SC13_MICRO_START=\"count\": not valid with SC13_CAR_STEP_PART_TIME (the standing start needs the sub-step serial at the pre-pass call #6 0x7360b7, where the part timers put their own stub)"
    );
    // The micro step's own refusals come first.
    let e = MicroConfig::from_env(
        env(&[(MICRO_STEP_ENV, "0.0111"), (MICRO_START_ENV, "1")]),
        true,
        &cs,
        false,
    )
    .unwrap_err();
    assert_eq!(e.problem, MicroEnvProblem::Credit);
}

#[test]
fn start_lines_stay_under_the_limit() {
    let s = MicroSnapshot::all(u64::MAX);
    let line = format!(
        "micro_step start hour (game min 1000000 -> 1000060): {}",
        StartLine(&s)
    );
    assert!(line.len() < 1900, "{} bytes: {line}", line.len());
    let z = MicroSnapshot::default();
    let l = format!("{}", StartLine(&z));
    assert!(
        l.starts_with("standing followers 0; not started: lot (bit 1) 0,"),
        "{l}"
    );
    assert!(l.contains("; started 0 (behind a started car 0) by small step [1 0 2 0"));
    assert!(l.contains("travel in the start step mean n/a m [<0.1 0"));
    for (st, what) in [
        (StartMode::On, "a started car's hand-off goes to the game"),
        (StartMode::Count, "count only: computed and counted"),
    ] {
        let cfg = MicroConfig {
            mode: MicroMode::On,
            target: 0.0111,
            horizon: true,
            start: st,
            ..MicroConfig::OFF
        };
        let l = format!("{}", InstallLine(&cfg));
        assert!(l.contains(what), "{l}");
        assert!(l.contains("flags & 0x005e07f2 == 0"));
        assert!(l.len() < 1900, "{} bytes", l.len());
    }
    let cfg = MicroConfig {
        mode: MicroMode::On,
        target: 0.0111,
        horizon: false,
        start: StartMode::Off,
        ..MicroConfig::OFF
    };
    assert!(!format!("{}", InstallLine(&cfg)).contains("standing start"));
}

/// A helped moving car writes its own travel record when the start is
/// requested (its followers use it), not otherwise, and not when the game
/// snaps.
#[test]
fn a_helped_car_writes_its_record() {
    let x = micro!();
    let m = FakeMem::default();
    veh(&m);
    let (a, rec, e) = (0x0100_0000u32, 0x0200_0000u32, 0x0400_0014u32);
    car(&m, a, rec, e, 5);
    // §36.45 B.1: every helped car records its small steps in `on`; with
    // the rule off, only with the standing start.
    for (start, rules, written) in [
        (StartMode::Off, RULES_ALL & !RULE_PATH, false),
        (StartMode::Off, RULES_ALL, true),
        (StartMode::On, RULES_ALL & !RULE_PATH, true),
    ] {
        x.arm(&start_cfg(MicroMode::On, start));
        x.state.rules.store(rules, Ordering::Relaxed);
        m.wr(a + f::FLAGS, 0x11);
        m.f(a + f::V, 300.0);
        m.f(a + f::GAP, 30.0);
        assert!(x.r1(&m, &|| {}, VEH, a, rec, e));
        let lw = x.track.rows[5][T_LANE].load(Ordering::Relaxed);
        assert_eq!((lw >> LANE_K_SHIFT) & 0xFF != 0, written, "{start:?}");
        if written {
            let o = run(&inputs(300.0, Bind::Line, 30.0, 6));
            for j in 0..5 {
                assert_eq!(
                    x.track.rows[5][T_PATH + j].load(Ordering::Relaxed),
                    o.trace[j].to_bits()
                );
            }
            assert_eq!(lw & LANE_STARTED, 0);
        }
    }
    // The game snaps (v_move <= 0.5): no record.
    m.wr(a + f::FLAGS, 0x1);
    m.f(a + f::V, 15.0);
    m.f(a + f::GAP, 0.0);
    assert!(x.r1(&m, &|| {}, VEH, a, rec, e));
    assert_eq!(x.cells.get(C_KIND + Kind::GameSnaps as usize), 1);
    let lw = x.track.rows[5][T_LANE].load(Ordering::Relaxed);
    assert_eq!((lw >> LANE_K_SHIFT) & 0xFF, 0);
}

/// §36.45: the helper marks the car it ran for (category, leader reason)
/// for the crossing counter of the same per-car body and its row for the
/// leader-gap probe; the next R1 clears the per-car mark, a car that is
/// not helped has no row mark.
#[test]
fn the_helped_marks() {
    let x = micro!();
    let m = FakeMem::default();
    veh(&m);
    let vec = 0x0400_0000u32;
    let (la, lrec, le) = (0x0100_0000u32, 0x0200_0000u32, vec);
    let (fa, frec, fe) = (0x0110_0000u32, 0x0210_0000u32, vec + 20);
    car(&m, la, lrec, le, 3);
    car(&m, fa, frec, fe, 4);
    for mode in [MicroMode::On, MicroMode::Count] {
        x.arm(&MicroConfig {
            mode,
            target: 1.0 / 90.0,
            horizon: false,
            start: StartMode::Off,
            ..MicroConfig::OFF
        });
        m.wr(la + f::FLAGS, 0);
        m.f(la + f::V, 300.0);
        assert!(!x.r1(&m, &|| {}, VEH, la, lrec, le));
        assert_eq!(x.help_of(la), (0, None), "{mode:?}: the free leader");
        assert!(!x.helped_at(3));
        x.r2(&m, la);
        m.wr(fa + f::FLAGS, 0x5);
        m.f(fa + f::V, 300.0);
        m.f(fa + f::GAP, 29.0);
        m.wr(fa + f::LEADER, 3);
        assert!(x.r1(&m, &|| {}, VEH, fa, frec, fe));
        let mut want = inputs(300.0, Bind::Leader, 29.0, 6);
        want.vbar_l = 300.0;
        let kind = handoff(H, &run(&want)).kind;
        assert_eq!(
            x.help_of(fa),
            (1 + kind as usize, Some(LeadWhy::Known as usize)),
            "{mode:?}"
        );
        assert_eq!(x.help_of(la), (0, None), "another agent");
        assert!(x.helped_at(4), "{mode:?}: the row mark");
        // A line-bound car has no leader reason.
        m.wr(fa + f::FLAGS, 0x11);
        m.f(fa + f::GAP, 30.0);
        assert!(x.r1(&m, &|| {}, VEH, fa, frec, fe));
        assert_eq!(x.help_of(fa).1, None);
        assert_ne!(x.help_of(fa).0, 0);
        // The next R1 of a car that is not helped clears both.
        m.wr(fa + f::FLAGS, 0);
        assert!(!x.r1(&m, &|| {}, VEH, fa, frec, fe));
        assert_eq!(x.help_of(fa), (0, None));
        assert!(!x.helped_at(4));
        assert!(!x.helped_at(MAX_IDX), "the spare row is never helped");
    }
    // A started standing car (on) is "started", its leader known.
    let m = FakeMem::default();
    veh(&m);
    x.arm(&start_cfg(MicroMode::On, StartMode::On));
    x.state.stamp.store(7, Ordering::Relaxed);
    let (a0, r0, e0) = qcar(&m, 0, 0.05);
    assert!(!x.r1(&m, &|| {}, VEH, a0, r0, e0));
    m.f(a0 + f::V, A * H);
    x.r2(&m, a0);
    let (a1, r1, e1) = qcar(&m, 1, 0.05);
    assert!(x.r1(&m, &|| {}, VEH, a1, r1, e1));
    assert_eq!(x.help_of(a1), (CAT_STARTED, Some(LeadWhy::Known as usize)));
    assert!(x.helped_at(21));
    // Disarm clears the per-car mark.
    x.disarm();
    assert_eq!(x.help_of(a1), (0, None));
}

/// §36.45 B.1 (leader motion): the leader's row counts only when written
/// in this sub-step (its record or `j·h'·v̄`); a row from the previous
/// sub-step (§36.46: the retired `lower` gave a bound there) and older
/// rows, lane changes and missing leaders are walls; a leader in another
/// vector counts with its row of this sub-step. Each rule off restores
/// today's answer.
#[test]
fn leader_motion_rules() {
    // Every rule but §36.46's predict (a wall stays a wall here).
    const PRE: u32 = RULES_ALL & !RULE_PREDICT;
    let x = micro!();
    let m = FakeMem::default();
    veh(&m);
    x.arm(&MicroConfig {
        mode: MicroMode::On,
        target: 1.0 / 90.0,
        horizon: false,
        start: StartMode::Off,
        ..MicroConfig::OFF
    });
    let vec = 0x0400_0000u32;
    let (la, lrec, le) = (0x0100_0000u32, 0x0200_0000u32, vec);
    let (fa, frec, fe) = (0x0110_0000u32, 0x0210_0000u32, vec + 20);
    car(&m, la, lrec, le, 3);
    car(&m, fa, frec, fe, 4);
    m.wr(fa + f::LEADER, 3);
    let hp = H / 6.0;
    let lin = |v: f32| -> [f32; MAX_K as usize] {
        let mut p = [0.0f32; MAX_K as usize];
        for (j, d) in p.iter_mut().enumerate().take(6).skip(1) {
            *d = (j as f32 * hp) * v;
        }
        p
    };
    // A free leader at 300 (not helped) stepped in generation 5.
    x.state.stamp.store(5, Ordering::Relaxed);
    m.wr(la + f::FLAGS, 0);
    m.f(la + f::V, 300.0);
    assert!(!x.r1(&m, &|| {}, VEH, la, lrec, le));
    x.r2(&m, la);
    assert_eq!(
        x.leader_motion(&m, VEH, fa, fe, 5, 6, H),
        (lin(300.0), LeadWhy::Known, false)
    );
    // Not stepped yet in generation 6: a wall (not stepped).
    let zero = [0.0f32; MAX_K as usize];
    assert_eq!(
        x.leader_motion(&m, VEH, fa, fe, 6, 6, H),
        (zero, LeadWhy::NotStepped, false)
    );
    // Older: a wall.
    assert_eq!(
        x.leader_motion(&m, VEH, fa, fe, 7, 6, H),
        (zero, LeadWhy::Stale, false)
    );
    // Without the generation: today's rule (v̄ of any earlier R2).
    x.state.rules.store(0, Ordering::Relaxed);
    assert_eq!(
        x.leader_motion(&m, VEH, fa, fe, 7, 6, H),
        (lin(300.0), LeadWhy::Known, false)
    );
    x.state.rules.store(PRE, Ordering::Relaxed);
    // A leader in another vector (the next link: another leg, a higher
    // entry): with its row of this sub-step known; without RULE_OTHER a
    // wall, as today.
    let oe = 0x0500_0000u32;
    m.wr(la + f::LEG, 0x44);
    x.state.stamp.store(12, Ordering::Relaxed);
    m.f(la + f::V, 300.0);
    m.wr(oe + f::TI, 3);
    assert!(!x.r1(&m, &|| {}, VEH, la, lrec, oe));
    x.r2(&m, la);
    assert_eq!(
        x.leader_motion(&m, VEH, fa, fe, 12, 6, H),
        (lin(300.0), LeadWhy::Known, false)
    );
    x.state.rules.store(PRE & !RULE_OTHER, Ordering::Relaxed);
    assert_eq!(
        x.leader_motion(&m, VEH, fa, fe, 12, 6, H).1,
        LeadWhy::NotAhead
    );
    x.state.rules.store(PRE, Ordering::Relaxed);
    m.wr(la + f::LEG, 0x42);
    // A helped leader (line-bound at 300, 30 m) records its small steps:
    // the follower reads the record.
    x.state.stamp.store(13, Ordering::Relaxed);
    m.wr(la + f::FLAGS, 0x11);
    m.f(la + f::V, 300.0);
    m.f(la + f::GAP, 30.0);
    m.f(lrec + f::REC_TRIP, 50.0);
    assert!(x.r1(&m, &|| {}, VEH, la, lrec, le));
    x.r2(&m, la);
    let o = run(&inputs(300.0, Bind::Line, 30.0, 6));
    let (p, why, rec) = x.leader_motion(&m, VEH, fa, fe, 13, 6, H);
    assert_eq!((why, rec), (LeadWhy::Known, true));
    assert_eq!(&p[1..6], &o.trace[..5]);
    // In the next sub-step, before its R1: a wall (predict off).
    assert_eq!(
        x.leader_motion(&m, VEH, fa, fe, 14, 6, H),
        (zero, LeadWhy::NotStepped, false)
    );
    // Without RULE_PATH: v̄ = S/h.
    x.state.rules.store(PRE & !RULE_PATH, Ordering::Relaxed);
    assert!(!x.leader_motion(&m, VEH, fa, fe, 13, 6, H).2);
    x.state.rules.store(PRE, Ordering::Relaxed);
    // A leader in a lane change and no leader: walls.
    m.wr(la + f::FLAGS, 0x1000);
    x.state.stamp.store(15, Ordering::Relaxed);
    assert!(!x.r1(&m, &|| {}, VEH, la, lrec, le));
    x.r2(&m, la);
    assert_eq!(
        x.leader_motion(&m, VEH, fa, fe, 15, 6, H).1,
        LeadWhy::LaneChange
    );
    m.wr(fa + f::LEADER, u32::MAX);
    assert_eq!(x.leader_motion(&m, VEH, fa, fe, 15, 6, H).1, LeadWhy::None);
    // The R1 of a follower counts its reason.
    m.wr(fa + f::LEADER, 3);
    m.wr(la + f::FLAGS, 0);
    assert!(!x.r1(&m, &|| {}, VEH, la, lrec, le));
    x.r2(&m, la);
    x.state.stamp.store(16, Ordering::Relaxed);
    m.wr(fa + f::FLAGS, 0x5);
    m.f(fa + f::V, 300.0);
    m.f(fa + f::GAP, 29.0);
    assert!(x.r1(&m, &|| {}, VEH, fa, frec, fe));
    assert_eq!(x.cells.get(C_LEAD_NOT_STEPPED), 1);
}

/// §36.46 A: with `predict`, a leader with no row of this sub-step (none,
/// or the previous sub-step's) is predicted from its agent through the
/// find; a row of this sub-step keeps today's rule (known, or not stepped:
/// a wall); a refused prediction is a wall; R1 counts the kind, the travel
/// and the wall reasons; without the rule, today's walls.
#[test]
fn predict_rule_wiring() {
    use super::predict::{Kind as PK, Wall, p as pp, spread};
    let x = micro!();
    let m = FakeMem::default();
    veh(&m);
    x.arm(&MicroConfig {
        mode: MicroMode::On,
        target: 1.0 / 90.0,
        rules: RULES_ALL,
        ..MicroConfig::OFF
    });
    let (la, lrec, le) = (0x0100_0004u32, 0x0200_0000u32, 0x0400_0000u32);
    let (fa, frec, fe) = (0x0110_0000u32, 0x0210_0000u32, 0x0400_0014u32);
    car(&m, la, lrec, le, 3);
    car(&m, fa, frec, fe, 4);
    m.wr(fa + f::LEADER, 3);
    // The agent map: 8 buckets, the leader's node (key 3) at la - 4.
    let buckets = 0x0500_0000u32;
    m.wr(VEH + 0x1d4, buckets);
    m.wr(VEH + 0x1d8, 8);
    m.wr(buckets + 32, u32::MAX);
    m.wr(buckets + 12, la - 4);
    m.wr(la - 4, 3);
    // A free leader at 300 that A left accelerating to 605.
    m.wr(la + f::FLAGS, 0);
    m.f(la + f::V, 300.0);
    m.f(la + pp::TGT, VMAX);
    m.f(la + pp::BRAKE, D * H);
    m.wr(la + pp::NEXT_LEG, 0x44);
    let s = H * (A * H + 300.0);
    // No row at all: predicted (a coarse link mover).
    let y = x.motion(&m, VEH, fa, fe, 5, 6, H);
    assert_eq!(y.why, LeadWhy::PredLink);
    assert_eq!(y.path, spread(s, 6));
    assert!(matches!(y.pred, Some(Ok(p)) if p.kind == PK::Link));
    // Its R1 and R2 in sub-step 5: known in 5, predicted in 6.
    x.state.stamp.store(5, Ordering::Relaxed);
    assert!(!x.r1(&m, &|| {}, VEH, la, lrec, le));
    x.r2(&m, la);
    let y = x.motion(&m, VEH, fa, fe, 5, 6, H);
    assert_eq!((y.why, y.pred), (LeadWhy::Known, None));
    assert_eq!(x.motion(&m, VEH, fa, fe, 6, 6, H).why, LeadWhy::PredLink);
    // Its R1 in 7 without R2 (its C already ran): a wall.
    x.state.stamp.store(7, Ordering::Relaxed);
    assert!(!x.r1(&m, &|| {}, VEH, la, lrec, le));
    let y = x.motion(&m, VEH, fa, fe, 7, 6, H);
    assert_eq!((y.why, y.pred), (LeadWhy::NotStepped, None));
    x.r2(&m, la);
    // A box leader (bit 10) on the follower's curve.
    m.wr(la + f::FLAGS, 1 << 10);
    for i in 0..10u32 {
        m.f(la + pp::CURVE + 4 * i, 2.0 * (i + 1) as f32);
        m.f(fa + pp::CURVE + 4 * i, 2.0 * (i + 1) as f32);
    }
    m.f(la + pp::PARAM, 0.0);
    let y = x.motion(&m, VEH, fa, fe, 8, 6, H);
    assert_eq!(y.why, LeadWhy::PredBox);
    // Refused (bit 22): a wall with its reason.
    m.wr(la + f::FLAGS, 1 << 22);
    let y = x.motion(&m, VEH, fa, fe, 8, 6, H);
    assert_eq!((y.why, y.pred), (LeadWhy::PredWall, Some(Err(Wall::Lot))));
    assert_eq!(y.path, [0.0; MAX_K as usize]);
    // No leader (-1): no prediction.
    m.wr(fa + f::LEADER, u32::MAX);
    assert_eq!(x.motion(&m, VEH, fa, fe, 8, 6, H).why, LeadWhy::None);
    m.wr(fa + f::LEADER, 3);
    // Without the rule: today's walls.
    x.state.rules.store(RULES_DEFAULT, Ordering::Relaxed);
    let y = x.motion(&m, VEH, fa, fe, 8, 6, H);
    assert_eq!((y.why, y.pred), (LeadWhy::NotStepped, None));
    x.state.rules.store(RULES_ALL, Ordering::Relaxed);
    // R1 of the follower counts the prediction: a free leader again.
    m.wr(la + f::FLAGS, 0);
    m.wr(fa + f::FLAGS, 0x5);
    m.f(fa + f::V, 300.0);
    m.f(fa + f::GAP, 20.0);
    let _ = x.cells.take();
    x.state.stamp.store(9, Ordering::Relaxed);
    assert!(x.r1(&m, &|| {}, VEH, fa, frec, fe));
    let c = x.cells.take();
    assert_eq!(c[C_PR_KIND], 1);
    assert_eq!(c[C_PR_TRAVEL], scaled(s, 1000.0));
    assert_eq!(x.help_of(fa).1, Some(LeadWhy::PredLink as usize));
    assert_eq!(
        LEAD_NAMES[LeadWhy::PredLink as usize],
        "predicted: coarse link mover"
    );
    // ... and a refused one (A writes +0x1c0 again: the hand-off freed
    // the follower, the leader out of reach).
    m.wr(la + f::FLAGS, 1 << 12);
    m.wr(fa + f::FLAGS, 0x5);
    m.wr(fa + f::LEADER, 3);
    m.f(fa + f::V, 300.0);
    x.state.stamp.store(10, Ordering::Relaxed);
    assert!(x.r1(&m, &|| {}, VEH, fa, frec, fe));
    assert_eq!(x.cells.get(C_PR_WALL + Wall::Lane as usize), 1);
    assert_eq!(x.cells.get(C_PR_KIND), 0);
    assert_eq!(x.help_of(fa).1, Some(LeadWhy::PredWall as usize));
    // The line (this last car only).
    x.fold();
    let line = PredictLine(&x.stats.snapshot()).to_string();
    assert!(
        line.starts_with("leaders predicted 0: coarse link mover 0, box mover 0, bound (helped later) 0; mean predicted travel n/a m;"),
        "{line}"
    );
    assert!(line.contains(", lane change 12/13 1,"), "{line}");
    let big = PredictLine(&MicroSnapshot::all(u64::MAX)).to_string();
    assert!(big.len() < 1900, "{} bytes", big.len());
    let main = MainLine(&MicroSnapshot::all(u64::MAX)).to_string();
    assert!(main.len() < 1900, "{} bytes", main.len());
}

/// §36.45: the leader out of reach on a later small step ends the binding
/// inside the step, counted (§36.46: the own line passed went with the
/// retired `line`).
#[test]
fn the_leader_out_of_reach_ends_inside_the_step() {
    let mut i = inputs(300.0, Bind::Leader, 30.0, 6);
    i.vbar_l = 605.0;
    let o = run(&i);
    assert_eq!(o.ended & 1, 1);
    assert_eq!(o.last_win, WIN_NONE);
    // A line-bound car that passes its line keeps its binding (no rule).
    let held = run(&inputs(450.0, Bind::Line, 8.0, 6));
    assert_eq!(held.ended, 0);
}

/// §36.45 B.3: the hold state handed back for a leader-bound car.
#[test]
fn the_hold_state_handed_back() {
    let mut o = Outcome {
        last_win: WIN_LEADER,
        g174_last: 12.5,
        bound: true,
        ..Outcome::default()
    };
    assert_eq!(handoff_hold(0x5, &o), Some((0x5, 12.5, false)));
    // Released by g > H: bit 0 already cleared, bit 2 kept.
    o.bound = false;
    assert_eq!(handoff_hold(0x4, &o), Some((0x4, 12.5, false)));
    // The free branch: bit 2 cleared, +0x1c0 = -1, +0x174 kept.
    o.last_win = WIN_NONE;
    assert_eq!(handoff_hold(0x4, &o), Some((0x0, 12.5, true)));
    // Never with bit 0 still set (the hand-off kind decides it), never
    // when the line won the last small step (bits 0 / 4 stay A's).
    assert_eq!(handoff_hold(0x5, &o), None);
    o.last_win = WIN_LINE;
    assert_eq!(handoff_hold(0x4, &o), None);
}

/// §36.45 A: the model experiment (lane, signal, box, exit link).
mod arrive;
mod hist;
mod model;
mod redline;
mod rollhold;
mod rules49;
mod unblock;

/// §36.59: R1 with the class time's sink ([`Micro::r1_acc`]) is R1
/// without it ([`Micro::r1_at`]): the same writes to the game, the same
/// rows, holds and cells, the same calls of the original, car by car over
/// three sub-steps of eight cars of every kind the helper meets (helped,
/// a wall leader, a standing follower, no binding, a lane change, free,
/// an excluded bit, a standing line car), with the helper's rules and the
/// standing start, the history off and on.
#[test]
fn r1_with_the_class_time_sink_is_bit_identical() {
    #[allow(clippy::type_complexity)]
    let cars: [(u32, f32, f32, i32); 8] = [
        (0x11, 300.0, 30.0, -1),
        (0x5, 200.0, 20.0, -1),
        (0x5, 0.0, 10.0, 2),
        (0x1, 100.0, 5.0, -1),
        (0x3011, 100.0, 40.0, -1),
        (0x0, 300.0, 0.0, -1),
        (0x31, 100.0, 30.0, -1),
        (0x11, 0.0, 0.4, -1),
    ];
    let at = |i: u32| {
        (
            0x0100_0000 + 0x1000 * i,
            0x0200_0000 + 0x100 * i,
            0x0400_0000 + 20 * i,
            i + 1,
        )
    };
    let world = || {
        let m = FakeMem::default();
        veh(&m);
        for (i, (fl, v, gap, lead)) in (0u32..).zip(cars) {
            let (a, rec, e, ti) = at(i);
            car(&m, a, rec, e, ti);
            m.wr(a + f::FLAGS, fl);
            m.f(a + f::V, v);
            m.f(a + f::GAP, gap);
            m.wr(a + f::LANES, 1 << 16);
            if lead >= 0 {
                m.wr(a + f::LEADER, at(lead as u32).3);
            }
        }
        m
    };
    for history in [false, true] {
        let (x, y) = (micro!(), micro!());
        let cfg = MicroConfig {
            mode: MicroMode::On,
            target: 1.0 / 90.0,
            start: StartMode::On,
            rules: parse_rules(crate::step_fix::LEVEL_RULES).unwrap(),
            history,
            ..MicroConfig::OFF
        };
        x.arm(&cfg);
        y.arm(&cfg);
        let (mx, my) = (world(), world());
        let (nx, ny) = (core::cell::Cell::new(0), core::cell::Cell::new(0));
        let ox = || nx.set(nx.get() + 1);
        let oy = || ny.set(ny.get() + 1);
        let mut seen = [false; crate::class_time::HELPS];
        for stamp in 1..=3u32 {
            for i in 0..cars.len() as u32 {
                let (a, rec, e, _) = at(i);
                let dx = x.r1_at(&mx, &ox, VEH, a, rec, e, stamp);
                let mut acc = history::Acc::default();
                let dy = y.r1_acc(&my, &oy, VEH, a, rec, e, stamp, &mut acc);
                let what = format!("history {history}, sub-step {stamp}, car {i}");
                assert_eq!(dx, dy, "{what}: done");
                seen[crate::class_time::help_of(dy, &acc)] = true;
                // The class time's own call of the original for a car R1
                // hands back is outside R1 (both run it the same way).
                if !dx {
                    ox();
                    oy();
                }
                x.r2(&mx, a);
                y.r2(&my, a);
                assert_eq!(*mx.0.borrow(), *my.0.borrow(), "{what}: game memory");
                assert_eq!(nx.get(), ny.get(), "{what}: original calls");
                let w = |s: &MicroState| {
                    [
                        s.last_agent.load(Ordering::Relaxed),
                        s.last_ti.load(Ordering::Relaxed),
                        s.slot_write.load(Ordering::Relaxed),
                        s.slot_vfinal.load(Ordering::Relaxed),
                        s.helped_agent.load(Ordering::Relaxed),
                        s.helped_cat.load(Ordering::Relaxed),
                        s.helped_lead.load(Ordering::Relaxed),
                        s.hist_agent.load(Ordering::Relaxed),
                        s.hist_ti.load(Ordering::Relaxed),
                    ]
                };
                assert_eq!(w(x.state), w(y.state), "{what}: state words");
                for t in 0..=cars.len() {
                    let row = |tr: &Track| tr.rows[t].each_ref().map(|v| v.load(Ordering::Relaxed));
                    assert_eq!(row(x.track), row(y.track), "{what}: track row {t}");
                    let hold = |h: &Holds| h.rows[t].each_ref().map(|v| v.load(Ordering::Relaxed));
                    assert_eq!(hold(x.holds), hold(y.holds), "{what}: hold row {t}");
                    let hr = |h: &history::History| {
                        h.rows[t].each_ref().map(|v| v.load(Ordering::Relaxed))
                    };
                    assert_eq!(hr(x.hist), hr(y.hist), "{what}: history row {t}");
                }
                let cells = |c: &MicroCells| c.cells.each_ref().map(|v| v.load(Ordering::Relaxed));
                assert_eq!(cells(x.cells), cells(y.cells), "{what}: cells");
            }
        }
        assert!(x.cells.get(C_SEEN) == 24 && nx.get() > 0);
        {
            use crate::class_time as ct;
            for o in [
                ct::H_HELPED,
                ct::H_FREE,
                ct::H_NO_BIND,
                ct::H_EXCL_BIT,
                ct::H_OWN_LANE,
                ct::H_ST_NOT_FOLLOWER,
                ct::H_ST_LEADER_ROW,
            ] {
                assert!(seen[o], "outcome {} seen", ct::HELP_NAMES[o]);
            }
        }
        assert!(
            (0..super::KINDS).any(|k| x.cells.get(C_KIND + k) != 0),
            "some car was helped"
        );
    }
}
