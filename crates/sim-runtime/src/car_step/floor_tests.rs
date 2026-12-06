//! §36.38 closed-loop tests of the floor frame rate: every frame goes
//! through the real planning ([`CarStep::plan_budgeted`]), counters and
//! estimators ([`CarStep::record_budget_frame_floor`], [`read_entry`] on a
//! model clock), with six frame models:
//!
//! 1. CPU-bound, fast: `period = W + k·c`, `W + k_min·c < T*`;
//! 2. CPU-bound, slow: `W + k_min·c > T*` (compared with the regular step);
//! 3. the mod's frame cap `T_cap >= 1 / floor` with idle time (the cap's
//!    wait is visible and spins: busy for the CPU estimate);
//! 4. a hidden limiter (vsync at `T* `, idle, not a cap wait);
//! 5. hidden idle time that is not usable (a wait `B` that does not shrink);
//! 6. a load ramp (`c` grows fourfold over 600 frames) in models 1 and 3.
//!
//! `cargo test -p sim-runtime floor_closed_loop -- --nocapture` prints the
//! tables of §36.38.

#![allow(clippy::needless_range_loop)]

use super::*;
use crate::car_budget::{FLOOR_TOL, FloorClock, G_ONE, read_entry, target_period_q};
use crate::memory::SparseMemory;
use crate::profiles::{CarStepLayout, ResolvedCarStep};

const CAR: u32 = 0x54AB_DF8C;
const VT: u32 = 0x00D2_6B84;
const THIS: u32 = 0x2000_0000;
const COST: u32 = 0x0072_10B0;
const MS: u64 = 1_000_000;

fn resolved() -> ResolvedCarStep {
    let l = CarStepLayout::EA_10_3_6_0;
    ResolvedCarStep {
        layout: l,
        slot_addr: l.slot_va,
        original: l.car_step_va,
        vehicle_vtable: VT,
        handler_offset: 0x30,
        car_handler: CAR,
    }
}

fn world() -> SparseMemory {
    let mut m = SparseMemory::new();
    m.map_zeroed(THIS, 0x400);
    m.poke(THIS, VT);
    m.poke(THIS + 0x30, CAR);
    m.map_zeroed(VT, 0x100);
    m.poke(VT + 0xFC, COST);
    m
}

/// One frame model (all times in ns).
#[derive(Clone, Copy, Debug)]
struct Model {
    /// Game speed: `dt = speed · previous period` (s).
    speed: f64,
    /// Work of the frame outside the car sub-steps (main thread, busy).
    w: u64,
    /// Wall time of one car sub-step at the start.
    c: u64,
    /// Model 6: `c` at the end of the ramp (`== c`: no ramp).
    c_end: u64,
    /// Model 6: the ramp's frames `[from, to)`.
    ramp: (usize, usize),
    /// The max step.
    h: f32,
    /// The floor (frames per second).
    floor: u32,
    /// A share bound too.
    share: Option<f32>,
    /// The mod's frame cap period (`0`: none). Its wait spins (busy).
    cap: u64,
    /// A hidden limiter (vsync) period (`0`: none). Its wait is idle.
    vsync: u64,
    /// A hidden idle wait that does not shrink when the car step grows.
    b: u64,
    /// The frame from which `b` applies.
    b_from: usize,
    /// The CPU estimate is available (invariant TSC, reads succeed).
    cpu: bool,
    /// The regular step (`SC13_CAR_STEP_SPLIT=1`): every frame the original.
    regular: bool,
}

impl Model {
    const fn new(speed: f64, w: u64, c: u64, h: f32, floor: u32) -> Self {
        Self {
            speed,
            w,
            c,
            c_end: c,
            ramp: (0, 0),
            h,
            floor,
            share: None,
            cap: 0,
            vsync: 0,
            b: 0,
            b_from: 0,
            cpu: true,
            regular: false,
        }
    }

    fn c_at(&self, i: usize) -> u64 {
        let (a, b) = self.ramp;
        if b <= a || i < a {
            return self.c;
        }
        if i >= b {
            return self.c_end;
        }
        let f = (i - a) as f64 / (b - a) as f64;
        (self.c as f64 + f * (self.c_end as f64 - self.c as f64)) as u64
    }

    /// `T*` in ns (`max(1 / floor, cap)`).
    fn t_star(&self) -> f64 {
        (1e9 / f64::from(self.floor)).max(self.cap as f64)
    }
}

/// The model clock: wall ns, and the main thread's busy ns as its cycle
/// count with the TSC at 1 tick per ns.
struct ModelClock {
    t: u64,
    busy: u64,
}

impl FloorClock for ModelClock {
    fn now_ns(&mut self) -> u64 {
        self.t
    }
    fn cycles(&mut self) -> Option<(u64, u64)> {
        Some((self.busy, self.t))
    }
}

#[derive(Default)]
struct Run {
    k: Vec<u32>,
    k_min: Vec<u32>,
    want: Vec<u32>,
    period: Vec<u64>,
    warm: Vec<bool>,
    g: Vec<u32>,
    c: Vec<u64>,
}

impl Run {
    fn mean_k(&self, from: usize) -> f64 {
        let n = self.k.len() - from;
        self.k[from..].iter().map(|&k| f64::from(k)).sum::<f64>() / n as f64
    }
    fn mean_want(&self, from: usize) -> f64 {
        let n = self.want.len() - from;
        self.want[from..].iter().map(|&k| f64::from(k)).sum::<f64>() / n as f64
    }
    fn mean_period(&self, from: usize) -> f64 {
        let n = self.period.len() - from;
        self.period[from..].iter().sum::<u64>() as f64 / n as f64
    }
    fn at_min(&self, from: usize) -> f64 {
        let n = self.k.len() - from;
        (from..self.k.len())
            .filter(|&i| self.k[i] == self.k_min[i])
            .count() as f64
            / n as f64
    }
}

fn run(m: &Model, frames: usize) -> Run {
    let mem = world();
    let cs = CarStep::new();
    if m.regular {
        cs.bind(&resolved(), CarStepMode::Split(1));
    } else {
        cs.bind(&resolved(), CarStepMode::MaxStep(m.h));
        cs.budget.bind(m.share);
        cs.budget
            .bind_floor(Some(m.floor), u32::try_from(m.cap).unwrap(), m.cpu);
    }
    cs.arm();
    let mut clk = ModelClock {
        t: 1_000_000_000,
        busy: 0,
    };
    let mut r = Run::default();
    let mut prev = (m.w + m.c).max(m.cap).max(m.vsync);
    let mut cap_wait_prev = 0u32;
    for i in 0..frames {
        let c = m.c_at(i);
        let dt = (m.speed * prev as f64 / 1e9) as f32;
        let entry = read_entry(&mut clk, cs.budget.cpu_wanted());
        let warm = cs.budget.floor_estimates().warm();
        let bp = cs.plan_budgeted(&mem, THIS, dt, false);
        let k = match bp.plan.kind {
            PlanKind::Split { pieces, .. } => pieces.k,
            PlanKind::Pass(_) => engine_steps(dt),
        };
        let car = u64::from(k) * c;
        let times = match bp.plan.kind {
            PlanKind::Split { .. } => CallTimes {
                substep_ns: car,
                ..CallTimes::default()
            },
            PlanKind::Pass(_) => CallTimes {
                whole_ns: car,
                ..CallTimes::default()
            },
        };
        cs.stats.record(&bp.plan, dt, times);
        cs.record_budget_frame_floor(&bp, dt, entry, times, cap_wait_prev);
        let work = m.w + car;
        let b = if i >= m.b_from { m.b } else { 0 };
        let raw = work + b;
        let capped = raw.max(m.cap);
        let cap_wait = capped - raw;
        let period = capped.max(m.vsync);
        clk.busy += work + cap_wait;
        clk.t += period;
        cap_wait_prev = u32::try_from(cap_wait).unwrap();
        prev = period;
        r.k.push(k);
        r.k_min.push(engine_steps(dt).max(1));
        r.want.push(bp.want);
        r.period.push(period);
        r.warm.push(warm);
        r.g.push(cs.budget.floor_estimates().g());
        r.c.push(c);
    }
    r
}

/// Common to every model: `k_min <= k <= k_want`, and the engine minimum
/// before the floor estimators are warm.
fn check_bounds(m: &Model, r: &Run) {
    for i in 0..r.k.len() {
        assert!(r.k[i] >= r.k_min[i], "{m:?} frame {i}");
        if r.want[i] > 0 {
            assert!(r.k[i] <= r.want[i].max(r.k_min[i]), "{m:?} frame {i}");
        }
        if !m.regular && !r.warm[i] {
            assert_eq!(r.k[i], r.k_min[i], "{m:?} frame {i}: warm-up");
        }
    }
}

const FRAMES: usize = 1_500;
const SETTLE: usize = 300;

fn row(name: &str, m: &Model, r: &Run, from: usize) {
    println!(
        "{name} | {} {:.2} {:.3} {} {} {:.2} {:.2} | {:.2} {:.2} {:.2} {:.3} {:.3} {:.2}",
        m.speed,
        m.w as f64 / 1e6,
        r.c[r.c.len() - 1] as f64 / 1e6,
        m.h,
        m.floor,
        m.cap as f64 / 1e6,
        m.b as f64 / 1e6,
        r.mean_want(from),
        r.mean_k(from),
        r.k_min[r.k_min.len() - 1],
        r.mean_period(from) / 1e6,
        f64::from(r.g[r.g.len() - 1]) / f64::from(G_ONE),
        r.at_min(from) * 100.0,
    );
}

fn header() {
    println!("model | speed W_ms c_ms h floor cap_ms B_ms | k_want k k_min frame_ms g at_k_min_%");
}

/// Model 1: CPU-bound and fast. After settling `k_min <= k <= k_want` and
/// the period is at most `T* · (1 + TOL)` plus one sub-step; extra steps
/// run where there is room for two.
#[test]
fn floor_closed_loop_cpu_bound_fast() {
    header();
    let mut n = 0;
    for &speed in &[1.0, 2.0, 4.0] {
        for &w in &[2 * MS, 5 * MS, 8 * MS, 12 * MS] {
            for &c in &[MS / 20, MS / 4, MS, 7 * MS / 4] {
                for &h in &[0.0083f32, 0.0111] {
                    for &floor in &[30u32, 60, 120] {
                        for cpu in [true, false] {
                            let mut m = Model::new(speed, w, c, h, floor);
                            m.cpu = cpu;
                            let mut reg = m;
                            reg.regular = true;
                            let rr = run(&reg, FRAMES);
                            let s = rr.mean_period(FRAMES - 100);
                            let ts = m.t_star();
                            if s >= ts {
                                continue;
                            }
                            let r = run(&m, FRAMES);
                            check_bounds(&m, &r);
                            for i in SETTLE..FRAMES {
                                let p = r.period[i] as f64;
                                assert!(
                                    p <= ts * (1.0 + FLOOR_TOL) + c as f64,
                                    "{m:?} frame {i}: {p} > {ts}"
                                );
                            }
                            if 0.85 * (ts - s) >= 2.0 * c as f64 {
                                assert!(
                                    r.mean_k(SETTLE) > f64::from(r.k_min[FRAMES - 1]) + 0.5
                                        || r.mean_want(SETTLE)
                                            <= f64::from(r.k_min[FRAMES - 1]) + 0.5,
                                    "{m:?}: no extra step with room"
                                );
                            }
                            if cpu && w == 5 * MS && (c == MS / 4 || c == MS) && h == 0.0083 {
                                row("1", &m, &r, FRAMES - 200);
                            }
                            n += 1;
                        }
                    }
                }
            }
        }
    }
    assert!(n > 150, "{n} runs");
}

/// Model 2: CPU-bound and slow. Every frame runs `k_min` (warm-up
/// included), and the period sequence is the regular step's, frame by
/// frame.
#[test]
fn floor_closed_loop_cpu_bound_slow_is_the_regular_game() {
    header();
    let mut n = 0;
    for &speed in &[1.0, 2.0, 4.0] {
        for &w in &[8 * MS, 12 * MS, 16 * MS, 25 * MS, 33 * MS] {
            for &c in &[MS, 7 * MS / 4, 4 * MS, 10 * MS] {
                for &h in &[0.0083f32, 0.0111] {
                    for &floor in &[60u32, 120] {
                        for cpu in [true, false] {
                            for share in [None, Some(0.5f32)] {
                                let mut m = Model::new(speed, w, c, h, floor);
                                m.cpu = cpu;
                                m.share = share;
                                let mut reg = m;
                                reg.regular = true;
                                let rr = run(&reg, FRAMES);
                                if rr.period[2..].iter().any(|&p| p as f64 <= m.t_star()) {
                                    continue;
                                }
                                let r = run(&m, FRAMES);
                                check_bounds(&m, &r);
                                assert_eq!(r.k, r.k_min, "{m:?}");
                                assert_eq!(r.period, rr.period, "{m:?}");
                                if cpu
                                    && share.is_none()
                                    && h == 0.0083
                                    && floor == 60
                                    && speed == 2.0
                                    && w == 16 * MS
                                {
                                    row("2", &m, &r, FRAMES - 200);
                                }
                                n += 1;
                            }
                        }
                    }
                }
            }
        }
    }
    assert!(n > 150, "{n} runs");
}

/// Model 3: the mod's frame cap (`T_cap >= 1 / floor`), its wait visible
/// and busy. After settling the period never exceeds `T_cap · (1 + TOL)`
/// on a frame with extra steps; where the regular step holds the cap the
/// budget holds it on every settled frame; where it cannot, the budget
/// runs `k_min` on every frame.
#[test]
fn floor_closed_loop_with_the_frame_cap() {
    header();
    let mut n = 0;
    for &cap_fps in &[60u64, 30] {
        let cap = 1_000_000_000 / cap_fps;
        for &speed in &[1.0, 2.0, 4.0] {
            for &w in &[2 * MS, 5 * MS, 8 * MS, 14 * MS, 25 * MS, 40 * MS] {
                for &c in &[MS / 4, MS, 7 * MS / 4, 4 * MS] {
                    for &h in &[0.0083f32, 0.0111] {
                        for cpu in [false, true] {
                            let mut m = Model::new(speed, w, c, h, 60);
                            m.cap = cap;
                            m.cpu = cpu;
                            let mut reg = m;
                            reg.regular = true;
                            let rr = run(&reg, FRAMES);
                            let r = run(&m, FRAMES);
                            check_bounds(&m, &r);
                            let tc = cap as f64 * (1.0 + FLOOR_TOL);
                            let holds = rr.period[SETTLE..].iter().all(|&p| p == cap);
                            let never = rr.period[SETTLE..].iter().all(|&p| p > cap);
                            for i in SETTLE..FRAMES {
                                let p = r.period[i] as f64;
                                if r.k[i] > r.k_min[i] {
                                    assert!(p <= tc, "{m:?} frame {i}: {p}");
                                }
                                if holds {
                                    assert!(p <= tc, "{m:?} frame {i}: {p} (regular holds)");
                                }
                            }
                            if never {
                                assert_eq!(r.k, r.k_min, "{m:?}: regular cannot hold the cap");
                            }
                            if cpu
                                && h == 0.0083
                                && speed == 2.0
                                && (w == 5 * MS || w == 14 * MS)
                                && c <= MS
                            {
                                row("3", &m, &r, FRAMES - 200);
                            }
                            n += 1;
                        }
                    }
                }
            }
        }
    }
    assert!(n > 500, "{n} runs");
}

/// Model 4: a hidden limiter (vsync at `T*`, idle, not a cap wait). With
/// the CPU estimate extra steps run and the period stays `T_v`; without
/// it every frame runs `k_min` (the safe side).
#[test]
fn floor_closed_loop_hidden_limiter() {
    header();
    let mut n = 0;
    for &speed in &[1.0, 2.0, 4.0] {
        for &w in &[2 * MS, 5 * MS, 8 * MS, 12 * MS] {
            for &c in &[MS / 4, MS, 7 * MS / 4] {
                for &h in &[0.0083f32, 0.0111] {
                    for cpu in [true, false] {
                        let mut m = Model::new(speed, w, c, h, 60);
                        m.vsync = 1_000_000_000 / 60;
                        m.cpu = cpu;
                        let mut reg = m;
                        reg.regular = true;
                        let rr = run(&reg, FRAMES);
                        let tv = m.vsync;
                        if rr.period[SETTLE..].iter().any(|&p| p != tv) {
                            continue;
                        }
                        let s = (w + u64::from(rr.k_min[FRAMES - 1]) * c) as f64;
                        let r = run(&m, FRAMES);
                        check_bounds(&m, &r);
                        if cpu {
                            for i in SETTLE..FRAMES {
                                assert_eq!(r.period[i], tv, "{m:?} frame {i}");
                            }
                            if 0.85 * (tv as f64 - s) >= 2.0 * c as f64
                                && r.mean_want(SETTLE) > f64::from(r.k_min[FRAMES - 1]) + 1.0
                            {
                                assert!(
                                    r.mean_k(SETTLE) > f64::from(r.k_min[FRAMES - 1]) + 0.5,
                                    "{m:?}: no extra step under vsync"
                                );
                            }
                        } else {
                            assert_eq!(r.k, r.k_min, "{m:?}: without the CPU estimate");
                            assert_eq!(r.period, rr.period, "{m:?}");
                        }
                        if speed == 2.0 && h == 0.0083 && w == 5 * MS && c <= MS {
                            row(if cpu { "4 cpu" } else { "4 wall" }, &m, &r, FRAMES - 200);
                        }
                        n += 1;
                    }
                }
            }
        }
    }
    assert!(n > 80, "{n} runs");
}

/// Model 5: hidden idle time that is not usable (a wait `B` from frame
/// 400 that does not shrink when the car step grows; the CPU estimate sees
/// it as idle). `g` falls; after settling the mean period is within `TOL`
/// of `max(T*, W + B + k_min·c)` and `k = k_min` on at least 95 % of the
/// frames.
#[test]
fn floor_closed_loop_hidden_idle_not_usable() {
    header();
    let b_from = 400;
    let frames = 2_000;
    let settle = b_from + SETTLE;
    let mut n = 0;
    for &speed in &[1.0, 2.0] {
        for &w in &[4 * MS, 8 * MS] {
            for &c in &[MS / 4, MS] {
                for &ratio in &[1.05f64, 1.2, 1.5, 2.0] {
                    let mut m = Model::new(speed, w, c, 0.0111, 60);
                    let ts = m.t_star();
                    // `W + B + k_min · c = ratio · T*` (k_min is 1 here).
                    m.b = (ratio * ts) as u64 - w - c;
                    m.b_from = b_from;
                    let r = run(&m, frames);
                    check_bounds(&m, &r);
                    assert!(r.k_min[frames - 1] == 1, "{m:?}");
                    let s = (w + m.b + c) as f64;
                    let target = ts.max(s);
                    let mean = r.mean_period(settle);
                    assert!(
                        (mean - target).abs() <= FLOOR_TOL * target,
                        "{m:?}: mean {mean} vs {target}"
                    );
                    assert!(r.at_min(settle) >= 0.95, "{m:?}: {}", r.at_min(settle));
                    // Extra steps ran before B, and g fell after it.
                    assert!(r.mean_k(b_from - 100) > 0.0);
                    let g_min = *r.g[b_from..].iter().min().unwrap();
                    assert!(g_min < G_ONE, "{m:?}: g never fell");
                    if speed == 2.0 && c == MS {
                        row("5", &m, &r, frames - 200);
                    }
                    n += 1;
                }
            }
        }
    }
    assert_eq!(n, 32);
}

/// Model 5 at `W + B + k_min·c` at or just below `T*` (printed only; see
/// §36.38 "What is not covered").
#[test]
fn floor_closed_loop_hidden_idle_at_the_floor_is_printed() {
    header();
    for &ratio in &[0.9f64, 0.97, 1.0, 1.02] {
        for &c in &[MS / 4, MS] {
            let mut m = Model::new(2.0, 8 * MS, c, 0.0111, 60);
            let ts = m.t_star();
            m.b = (ratio * ts) as u64 - m.w - c;
            m.b_from = 400;
            let r = run(&m, 2_000);
            check_bounds(&m, &r);
            row(&format!("5 at {ratio}"), &m, &r, 1_000);
            let worst = r.period[1_000..].iter().max().copied().unwrap_or(0);
            println!(
                "   worst frame {:.3} ms, T* {:.3} ms",
                worst as f64 / 1e6,
                ts / 1e6
            );
        }
    }
}

/// Model 6: `c` grows fourfold over 600 frames, in models 1 and 3. No frame
/// is longer than `T* · (1 + TOL)` plus two sub-steps, and `k` falls
/// monotonically within one step of jitter. Only grid points where the
/// floor binds when the ramp starts (`k < k_want`): elsewhere the frame is
/// shorter than `T*`, `k = k_want`, and `k_want` itself grows with the
/// longer frame (the max step's own loop, §36.14).
#[test]
fn floor_closed_loop_load_ramp() {
    header();
    let (a, b) = (400usize, 1_000usize);
    let mut n = 0;
    let mut shown = [false; 2];
    for cap in [0u64, 1_000_000_000 / 30] {
        for &speed in &[2.0, 4.0] {
            for &w in &[2 * MS, 5 * MS, 8 * MS, 10 * MS] {
                for &c in &[MS / 4, MS / 2, MS, 2 * MS] {
                    for (floor, cpu) in [(60, true), (60, false), (90, true), (120, true)] {
                        let mut m = Model::new(speed, w, c, 0.0083, floor);
                        m.cap = cap;
                        m.cpu = cpu;
                        m.c_end = 4 * c;
                        m.ramp = (a, b);
                        let ts = m.t_star();
                        // The engine minimum must still fit at the end.
                        let mut reg = m;
                        reg.regular = true;
                        let rr = run(&reg, FRAMES);
                        if rr.period[FRAMES - 1] as f64 > ts {
                            continue;
                        }
                        let r = run(&m, FRAMES);
                        check_bounds(&m, &r);
                        if r.k[a - 1] >= r.want[a - 1] {
                            continue;
                        }
                        for i in SETTLE..FRAMES {
                            let p = r.period[i] as f64;
                            assert!(
                                p <= ts * (1.0 + FLOOR_TOL) + 2.0 * r.c[i] as f64,
                                "{m:?} frame {i}: {p}"
                            );
                        }
                        let mut lo = u32::MAX;
                        for i in a..FRAMES {
                            assert!(
                                r.k[i] <= lo.saturating_add(1),
                                "{m:?} frame {i}: k {} after {lo}",
                                r.k[i]
                            );
                            lo = lo.min(r.k[i]);
                        }
                        let j = usize::from(cap != 0);
                        if cpu && !shown[j] && c >= MS / 2 {
                            shown[j] = true;
                            row(
                                if cap == 0 { "6 (1)" } else { "6 (3)" },
                                &m,
                                &r,
                                FRAMES - 200,
                            );
                        }
                        n += 1;
                    }
                }
            }
        }
    }
    assert!(n >= 30, "{n} runs");
}

/// Both bounds: with a share and a floor bound, every settled frame keeps
/// the share (when extra steps ran) and the floor.
#[test]
fn floor_closed_loop_with_a_share_too() {
    for &(w, c, s) in &[
        (5 * MS, MS / 4, 0.1f32),
        (5 * MS, MS, 0.3),
        (2 * MS, MS / 2, 0.9),
    ] {
        let mut m = Model::new(2.0, w, c, 0.0083, 60);
        m.share = Some(s);
        let r = run(&m, FRAMES);
        check_bounds(&m, &r);
        let ts = m.t_star();
        for i in SETTLE..FRAMES {
            let p = r.period[i] as f64;
            assert!(p <= ts * (1.0 + FLOOR_TOL) + c as f64, "{m:?} {i}");
            if r.k[i] > r.k_min[i] {
                let car = f64::from(r.k[i]) * c as f64;
                assert!(
                    car / p <= f64::from(s) + c as f64 / p + 1e-9,
                    "{m:?} {i}: share {}",
                    car / p
                );
            }
        }
    }
    // The pure rule takes the smaller count.
    assert_eq!(
        target_period_q(60, 0),
        crate::car_budget::q_floor(16_666_666)
    );
}
