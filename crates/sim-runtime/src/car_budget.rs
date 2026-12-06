//! Time budget for the car step split (§36.14): `SC13_CAR_STEP_SHARE`.
//!
//! **Why.** [`crate::car_step::CarStepMode::MaxStep`] runs `k = ceil(dt / h)`
//! sub-steps per cartraffic frame. Each extra sub-step costs wall time, a
//! longer frame gives a larger `dt`, and a larger `dt` asks for more
//! sub-steps: at the 2× morning peak (§36.13) holding `h = 0.0166` took
//! 4.3 sub-steps per frame, 46 % of the main thread, and dropped the frame
//! rate from 106 to 63. On a slower CPU the loop runs away. The budget
//! keeps the car step's share of the frame at most `s` and degrades towards
//! one step per frame (the unmodded game) when the CPU cannot afford `h`.
//!
//! **Rule** ([`budget_pieces`], per cartraffic frame):
//!
//! ```text
//! k_budget = floor( s · base / ((1 − s) · c) )
//! k        = max(k_min, min(k_want, max(1, k_budget)))
//! ```
//!
//! `k_want` is the plain `MaxStep(h)` count (with `k_min = ceil(dt / 0.1)`
//! and `MAX_PIECES`), `c` the smoothed wall time of one sub-step, `base`
//! the smoothed wall time of a frame outside the sub-steps. Then
//! `k · c ≤ s / (1 − s) · base`, so a frame `base + k · c` is at most
//! `base / (1 − s)` long, and the sub-steps take at most the share `s` of
//! it; the only exception is the engine minimum (`k = k_min`, at least one
//! step), which the unmodded game pays too. When the budget brings `k`
//! down to `k_min`, the frame passes through to the original
//! (`PassReason::Budget`): exactly the unmodded frame.
//!
//! **Estimators** ([`CarBudget::observe`], main thread, after each
//! cartraffic slot-37 call): the period is the wall time between
//! consecutive cartraffic slot-37 entries; `c` is the sub-step time ÷ `k`
//! on a split frame and the whole slot-37 time ÷ engine steps on a
//! pass-through frame (slot 63 included: slightly high, the safe side);
//! `base` is the period minus the previous frame's sub-step (or whole
//! slot-37) time, so slot 63 and everything outside slot 37 count as base.
//! Both are kept in 1/16 µs units in [`AtomicU32`]s with an asymmetric
//! integer EMA that leans to the safe side: `c` rises by 1/16 and falls by
//! 1/32 of the gap, `base` rises by 1/32 and falls by 1/16. Samples are
//! dropped for a period above [`MAX_PERIOD_NS`] (hitch, load, focus loss);
//! a frame that is paused (`dt ≤ 0`), not finite, fails a check, a gate or
//! a plan breaks the period chain; the kill switch and a disarmed hook
//! reset everything, so a re-arm starts from a cold, conservative state.
//!
//! **Warm-up.** Until both estimators hold [`WARM_SAMPLES`] samples a frame
//! runs at most [`WARM_PIECES`] pieces (never below `k_min`).
//!
//! **Floor frame rate** (§36.38, `SC13_CAR_STEP_FLOOR_FPS`, and the
//! `SC13_STEP_FIX=budget` level): extra sub-steps run only while the frame
//! fits in the target period `T* = max(1 / floor, T_cap)` ([`floor_pieces`],
//! [`plan_pieces`]):
//!
//! ```text
//! k_fit = 0                                   if P > T* · (1 + TOL)
//!       = floor( MARGIN · g · (T* − W_min) / c )   otherwise (0 when T* <= W_min)
//! k     = max(k_min, min(k_want, k_share, k_min + k_fit))
//! ```
//!
//! `W_min` is the smoothed work time of a frame that runs only the engine
//! minimum, estimated from the wall clock (the period less the mod's own
//! frame-cap wait and the previous frame's extra sub-steps) and, on Windows
//! with an invariant TSC, from the main thread's CPU time
//! (`QueryThreadCycleTime` against `rdtsc`); each is an upper bound and the
//! smaller one is used. `P` is the smoothed frame period, `g` a trust
//! factor that falls when extra steps pushed the period above the floor.
//! Until `c`, `W_min` and `P` are warm a frame runs the engine minimum.
//!
//! Plain atomics with `Relaxed` (one writer, the main thread), no locks,
//! no allocation; never panics.

use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

use crate::car_step::{
    CallTimes, CarStepPlan, CarStepSnapshot, PassReason, PlanKind, engine_steps,
};

/// Smallest `SC13_CAR_STEP_SHARE`.
pub const MIN_SHARE: f32 = 0.05;
/// Largest `SC13_CAR_STEP_SHARE`.
pub const MAX_SHARE: f32 = 0.90;
/// Samples each estimator needs before the budget rule is used.
pub const WARM_SAMPLES: u32 = 32;
/// Most pieces per frame during warm-up.
pub const WARM_PIECES: u32 = 2;
/// A frame period above this (a hitch, a load, focus loss) is not a sample.
pub const MAX_PERIOD_NS: u64 = 250_000_000;
/// Estimator units per microsecond (values are in 1/16 µs).
pub const Q_PER_US: u32 = 16;
/// EMA step 1/16 of the gap (towards the safe side).
pub const FAST_SHIFT: u32 = 4;
/// EMA step 1/32 of the gap (away from the safe side).
pub const SLOW_SHIFT: u32 = 5;
/// Longest time the unit conversion accepts (keeps every value in `u32`).
const MAX_NS: u64 = 4_000_000_000;
/// `last_entry` value meaning "no previous frame in the chain".
const NONE: u64 = u64::MAX;

/// `true` for a share the budget accepts (finite, `[MIN_SHARE, MAX_SHARE]`).
#[must_use]
pub fn share_valid(s: f32) -> bool {
    s.is_finite() && (MIN_SHARE..=MAX_SHARE).contains(&s)
}

/// Nanoseconds to 1/16 µs, rounded down (for `base`: the safe side).
#[must_use]
pub fn q_floor(ns: u64) -> u32 {
    // `MAX_NS · 2 / 125` fits in `u32`.
    u32::try_from(ns.min(MAX_NS) * 2 / 125).unwrap_or(u32::MAX)
}

/// Nanoseconds to 1/16 µs, rounded up (for `c`: the safe side).
#[must_use]
pub fn q_ceil(ns: u64) -> u32 {
    u32::try_from((ns.min(MAX_NS) * 2).div_ceil(125)).unwrap_or(u32::MAX)
}

/// 1/16 µs to milliseconds (logs).
#[must_use]
pub fn q_ms(q: u32) -> f64 {
    f64::from(q) / f64::from(Q_PER_US) / 1000.0
}

/// The number of pieces for one frame under a time budget. Pure.
///
/// * `k_want`: the plain `MaxStep(h)` count; `k_min`: the engine minimum
///   `ceil(dt / 0.1)` (both at least 1);
/// * `c_q`: smoothed wall time of one sub-step, `base_q`: smoothed wall
///   time of a frame outside the sub-steps (both in 1/16 µs);
/// * `share`: the target share `s`; `warm`: the estimators are warm.
///
/// Returns `max(k_min, min(k_want, max(1, floor(s · base / ((1 − s) · c)))))`.
/// An invalid share or a zero estimate gives `k_min` (the unmodded
/// count); before warm-up at most [`WARM_PIECES`] (never below `k_min`).
/// Never above `k_want` (or `k_min` if larger), never below `k_min`.
///
/// Never inlined: the hook, the host tests and `tests/no_alloc.rs` run the
/// same machine code.
#[inline(never)]
#[must_use]
pub fn budget_pieces(
    k_want: u32,
    k_min: u32,
    c_q: u32,
    base_q: u32,
    share: f32,
    warm: bool,
) -> u32 {
    let k_min = k_min.max(1);
    let k_want = k_want.max(k_min);
    if !share_valid(share) {
        return k_min;
    }
    if !warm {
        return k_want.min(WARM_PIECES).max(k_min);
    }
    if c_q == 0 || base_q == 0 {
        return k_min;
    }
    let s = f64::from(share);
    let kb = s * f64::from(base_q) / ((1.0 - s) * f64::from(c_q));
    if !kb.is_finite() {
        return k_min;
    }
    let kb = if kb >= f64::from(k_want) {
        k_want
    } else {
        // `0 <= kb < k_want`: the saturating cast is exact after `floor`.
        kb.floor() as u32
    };
    kb.max(1).min(k_want).max(k_min)
}

/// Smallest `SC13_CAR_STEP_FLOOR_FPS` (§36.38).
pub const MIN_FLOOR_FPS: u32 = 10;
/// Largest `SC13_CAR_STEP_FLOOR_FPS` (§36.38).
pub const MAX_FLOOR_FPS: u32 = 240;
/// PROVISIONAL (§36.38): the share of the idle time below `T*` that extra
/// sub-steps may use.
pub const FLOOR_MARGIN: f64 = 0.85;
/// PROVISIONAL (§36.38): a smoothed period above `T* · (1 + FLOOR_TOL)` is
/// "under the floor" (no extra step, and the trust factor may fall).
pub const FLOOR_TOL: f64 = 0.03;
/// [`FLOOR_TOL`] in thousandths: the comparison is integer-only, because the
/// observer runs after the call, outside the stub's FP-environment guard.
pub const FLOOR_TOL_PER_MILLE: u64 = 30;
/// The trust factor `g = 1` in fixed point (`g` is kept as the loss
/// `G_ONE − g`, so a cold state is all zeros).
pub const G_ONE: u32 = 1 << 16;
/// `g` falls by `g / 2^G_FALL_SHIFT` (1/8 of itself).
pub const G_FALL_SHIFT: u32 = 3;
/// `g` rises by `(1 − g) / 2^G_RISE_SHIFT` (1/64 of the gap to 1).
pub const G_RISE_SHIFT: u32 = 6;
/// A thread-cycle delta above this multiple of the TSC delta is not sane
/// (the CPU estimate is then absent for the frame).
pub const CPU_SANE_RATIO: u64 = 2;

/// `true` for a floor the budget accepts (`MIN_FLOOR_FPS..=MAX_FLOOR_FPS`).
#[must_use]
pub const fn floor_valid(fps: u32) -> bool {
    fps >= MIN_FLOOR_FPS && fps <= MAX_FLOOR_FPS
}

/// The target period `T* = max(1 / floor, T_cap)` in 1/16 µs, rounded
/// down (the safe side); `0` for an invalid floor (no floor bound).
/// `cap_ns` is the period of the mod's frame cap (`0` without one).
#[must_use]
pub fn target_period_q(floor_fps: u32, cap_ns: u32) -> u32 {
    if !floor_valid(floor_fps) {
        return 0;
    }
    q_floor(1_000_000_000 / u64::from(floor_fps)).max(q_floor(u64::from(cap_ns)))
}

/// `true` when the smoothed period `p_q` is above `T* · (1 + FLOOR_TOL)`:
/// the game is under the floor. Integer-only.
#[must_use]
pub const fn over_floor(p_q: u32, t_star_q: u32) -> bool {
    (p_q as u64) * 1_000 > (t_star_q as u64) * (1_000 + FLOOR_TOL_PER_MILLE)
}

/// The floor rule's count for one frame ([`floor_pieces`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FloorPieces {
    /// `k_min + k_fit`, at most `k_want`, at least `k_min`.
    pub k: u32,
    /// `k_fit = 0` because the smoothed period is above the floor.
    pub under: bool,
}

/// The number of pieces the floor allows for one frame. Pure (§36.38).
///
/// * `k_want`, `k_min`: as in [`budget_pieces`] (both at least 1);
/// * `c_q`: smoothed wall time of one sub-step; `w_q`: smoothed work time
///   `W_min` of a frame at the engine minimum; `p_q`: smoothed frame
///   period; `t_star_q`: the target period `T*` (all in 1/16 µs);
/// * `g`: the trust factor in `[0, G_ONE]`; `warm`: the estimators are warm.
///
/// Returns `k_min + min(k_want − k_min, k_fit)` with
/// `k_fit = floor(FLOOR_MARGIN · g · (T* − W_min) / c)`; `k_fit = 0` when
/// `P > T* · (1 + FLOOR_TOL)` (`under`), when `T* <= W_min`, before
/// warm-up, and for a zero estimate or a zero `T*`.
///
/// Never inlined: the hook, the host tests and `tests/no_alloc.rs` run the
/// same machine code.
#[inline(never)]
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn floor_pieces(
    k_want: u32,
    k_min: u32,
    c_q: u32,
    w_q: u32,
    p_q: u32,
    t_star_q: u32,
    g: u32,
    warm: bool,
) -> FloorPieces {
    let k_min = k_min.max(1);
    let k_want = k_want.max(k_min);
    let none = FloorPieces {
        k: k_min,
        under: false,
    };
    if !warm || t_star_q == 0 || c_q == 0 || w_q == 0 || p_q == 0 {
        return none;
    }
    if over_floor(p_q, t_star_q) {
        return FloorPieces {
            k: k_min,
            under: true,
        };
    }
    if t_star_q <= w_q {
        return none;
    }
    let gf = f64::from(g.min(G_ONE)) / f64::from(G_ONE);
    let kf = FLOOR_MARGIN * gf * f64::from(t_star_q - w_q) / f64::from(c_q);
    if !kf.is_finite() || kf < 1.0 {
        return none;
    }
    let span = k_want - k_min;
    let fit = if kf >= f64::from(span) {
        span
    } else {
        // `1 <= kf < span`: the saturating cast is exact after `floor`.
        kf.floor() as u32
    };
    FloorPieces {
        k: k_min + fit,
        under: false,
    }
}

/// The count of one frame under the share and / or the floor
/// ([`plan_pieces`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PieceRule {
    /// Pieces to run (`k_min ..= k_want`).
    pub k: u32,
    /// The floor rule set `k` below `k_want` (and not above the share's
    /// count); warm-up under a floor counts too.
    pub floor_limited: bool,
    /// The floor rule gave `k_fit = 0` because the game was under the floor.
    pub under: bool,
}

/// The count of one frame of the max step with a share (`share`, the
/// §36.14 rule) and / or a floor (`t_star_q != 0`, §36.38):
/// `k = max(k_min, min(k_want, k_share, k_min + k_fit))`. Without a floor
/// exactly [`budget_pieces`] (or `k_want` without a share either). With a
/// floor, a frame before warm-up (of `c`, `W_min`, `P`, and of `base` when
/// a share is bound too) runs `k_min`: no extra step runs before `W_min`
/// and `P` are known. Pure; never inlined.
#[inline(never)]
#[must_use]
pub fn plan_pieces(
    k_want: u32,
    k_min: u32,
    b: &BudgetEstimates,
    f: &FloorEstimates,
    share: Option<f32>,
    t_star_q: u32,
) -> PieceRule {
    let k_min = k_min.max(1);
    let k_want = k_want.max(k_min);
    if t_star_q == 0 {
        let k = share.map_or(k_want, |s| {
            budget_pieces(k_want, k_min, b.c_q, b.base_q, s, b.warm())
        });
        return PieceRule {
            k,
            floor_limited: false,
            under: false,
        };
    }
    let warm = f.warm() && (share.is_none() || b.warm());
    let k_share = match share {
        Some(s) if warm => budget_pieces(k_want, k_min, b.c_q, b.base_q, s, true),
        _ => k_want,
    };
    let fp = floor_pieces(k_want, k_min, f.c_q, f.w_q, f.p_q, t_star_q, f.g(), warm);
    let k = fp.k.min(k_share).max(k_min);
    PieceRule {
        k,
        floor_limited: fp.k < k_want && fp.k <= k_share,
        under: fp.under,
    }
}

/// A slot-37 entry: the monotonic ns and, when the CPU estimate is wanted
/// and available, `(main-thread cycles, TSC)` read at the same entry.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Entry {
    /// Monotonic nanoseconds.
    pub ns: u64,
    /// `(QueryThreadCycleTime of the main thread, rdtsc)`.
    pub cycles: Option<(u64, u64)>,
}

impl Entry {
    /// An entry with the clock only.
    #[must_use]
    pub const fn at(ns: u64) -> Self {
        Self { ns, cycles: None }
    }
}

/// The clock and the cycle counter of the slot-37 entry (live:
/// [`LiveFloorClock`]; the host tests drive a model).
pub trait FloorClock {
    /// Monotonic nanoseconds.
    fn now_ns(&mut self) -> u64;
    /// `(cycles of the current thread, TSC)`, or `None` if a read failed.
    fn cycles(&mut self) -> Option<(u64, u64)>;
}

/// Reads one entry: the clock, and the cycle counters only when `cpu`
/// (a floor is bound and the TSC is invariant). Never inlined.
#[inline(never)]
pub fn read_entry(clock: &mut impl FloorClock, cpu: bool) -> Entry {
    let cycles = if cpu { clock.cycles() } else { None };
    Entry {
        ns: clock.now_ns(),
        cycles,
    }
}

/// The live clock: [`crate::frame_cap::StdPaceClock`] (`Instant`,
/// `QueryPerformanceCounter`) and, on Windows i686 only,
/// `QueryThreadCycleTime(GetCurrentThread())` with `rdtsc`.
#[derive(Clone, Copy, Debug, Default)]
pub struct LiveFloorClock;

impl FloorClock for LiveFloorClock {
    fn now_ns(&mut self) -> u64 {
        crate::frame_cap::PaceClock::now_ns(&mut crate::frame_cap::StdPaceClock)
    }

    fn cycles(&mut self) -> Option<(u64, u64)> {
        live_cycles()
    }
}

#[cfg(all(windows, target_arch = "x86"))]
fn live_cycles() -> Option<(u64, u64)> {
    use windows_sys::Win32::System::Threading::GetCurrentThread;
    use windows_sys::Win32::System::WindowsProgramming::QueryThreadCycleTime;
    let mut c = 0u64;
    // SAFETY: the pseudo-handle of the current thread and a valid out
    // pointer to a local.
    let ok = unsafe { QueryThreadCycleTime(GetCurrentThread(), &raw mut c) };
    if ok == 0 {
        return None;
    }
    // SAFETY: `rdtsc` has no preconditions on i686.
    #[allow(unused_unsafe)]
    let tsc = unsafe { core::arch::x86::_rdtsc() };
    Some((c, tsc))
}

#[cfg(not(all(windows, target_arch = "x86")))]
const fn live_cycles() -> Option<(u64, u64)> {
    None
}

/// CPUID leaf `0x8000_0007` EDX bit 8: the TSC is invariant (constant rate
/// in every P-, C- and T-state). Checked once at install, never in a hook.
/// `false` off Windows i686.
#[must_use]
pub fn invariant_tsc() -> bool {
    #[cfg(all(windows, target_arch = "x86"))]
    {
        use core::arch::x86::__cpuid;
        // SAFETY: CPUID exists on every CPU that runs the game (i686).
        #[allow(unused_unsafe)]
        let max = unsafe { __cpuid(0x8000_0000) }.eax;
        if max < 0x8000_0007 {
            return false;
        }
        // SAFETY: as above; the leaf is supported (checked).
        #[allow(unused_unsafe)]
        let edx = unsafe { __cpuid(0x8000_0007) }.edx;
        edx & (1 << 8) != 0
    }
    #[cfg(not(all(windows, target_arch = "x86")))]
    {
        false
    }
}

/// §36.38: the floor fields of the `car_step` hour, kill switch and drain
/// lines (appended after the §36.14 share fields when a share is bound).
#[derive(Clone, Copy, Debug)]
pub struct FloorSuffix<'a> {
    /// The counters (hour deltas or whole-run values).
    pub snap: &'a CarStepSnapshot,
    /// The floor.
    pub floor_fps: u32,
    /// `T*`, 1/16 µs.
    pub t_star_q: u32,
    /// The current estimates.
    pub est: FloorEstimates,
    /// The share's fields (budget pass-throughs, `k` means) are already in
    /// the line.
    pub with_share: bool,
}

impl core::fmt::Display for FloorSuffix<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let c = self.snap;
        let e = &self.est;
        let pct = |a: u64, n: u64| {
            if n == 0 {
                0.0
            } else {
                a as f64 * 100.0 / n as f64
            }
        };
        write!(
            f,
            "; budget floor {} fps (T* {:.3} ms): floor-limited {} of {} frames ({:.1}%), under the floor {}",
            self.floor_fps,
            q_ms(self.t_star_q),
            c.floor_limited,
            c.budget_frames,
            pct(c.floor_limited, c.budget_frames),
            c.floor_under
        )?;
        if !self.with_share {
            write!(
                f,
                ", budget pass-throughs {}, k want mean {:.2}, k run mean {:.2}",
                c.pass
                    .get(PassReason::Budget as usize)
                    .copied()
                    .unwrap_or(0),
                c.want_mean(),
                c.run_mean()
            )?;
        }
        write!(
            f,
            "; floor estimates: W_min {:.3} ms, P {:.3} ms, c {:.3} ms, g {:.3} (samples W {} / P {}, warm {}); W_min from CPU {:.1}% of {} samples, CPU failures {}",
            q_ms(e.w_q),
            q_ms(e.p_q),
            q_ms(e.c_q),
            e.g_f64(),
            e.w_n,
            e.p_n,
            e.warm(),
            pct(c.floor_w_cpu, c.floor_w),
            c.floor_w,
            c.floor_cpu_fail
        )
    }
}

/// §36.38: the install line of the floor (at admit, after the `car_step:`
/// line).
#[derive(Clone, Copy, Debug)]
pub struct FloorInstallLine {
    /// The floor.
    pub floor_fps: u32,
    /// The mod's frame-cap period (ns; `0`: no cap).
    pub cap_ns: u32,
    /// `T*`, 1/16 µs.
    pub t_star_q: u32,
    /// The CPU estimate is used (invariant TSC).
    pub cpu: bool,
    /// The share, when bound too.
    pub share: Option<f32>,
}

impl core::fmt::Display for FloorInstallLine {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let yes = |b: bool| if b { "yes" } else { "no" };
        write!(
            f,
            "car_step floor: {} fps; T* = max(1 / floor, frame cap period) = {:.3} ms (frame cap ",
            self.floor_fps,
            q_ms(self.t_star_q)
        )?;
        if self.cap_ns == 0 {
            f.write_str("off")?;
        } else {
            write!(f, "{:.3} ms", self.cap_ns as f64 / 1e6)?;
        }
        write!(
            f,
            "); k = max(k_min, min(k_want, k_share, k_min + k_fit)), k_fit = floor({FLOOR_MARGIN} x g x (T* - W_min) / c), 0 while P > T* x (1 + {FLOOR_TOL}) or T* <= W_min; margin {FLOOR_MARGIN} and tolerance {FLOOR_TOL} provisional; "
        )?;
        match self.share {
            Some(s) => write!(f, "share {s} applies too; ")?,
            None => f.write_str("no share; ")?,
        }
        write!(
            f,
            "W_min = smoothed work of a frame at the engine minimum (up 1/16, down 1/32), the smaller of: wall (period - frame cap wait - extra sub-steps) yes, CPU (QueryThreadCycleTime / rdtsc; invariant TSC {}) {}; P = smoothed period (1/16); trust g falls 1/8 after an extra-step frame above the floor, rises 1/64 of the gap at or under it; warm-up = the engine minimum until {} samples of c, W_min and P; the engine minimum = original slot 37",
            yes(self.cpu),
            yes(self.cpu),
            WARM_SAMPLES
        )
    }
}

/// One EMA step: the first sample is taken as is; then the estimate moves
/// by `1 / 2^up` of the gap towards a larger sample and `1 / 2^down` of
/// the gap towards a smaller one (rounded to nearest, at least 1 unit, never
/// past the sample, so a constant sample is reached exactly). `up` and
/// `down` are clamped to `1..=31`.
#[must_use]
pub fn ema(old: u32, sample: u32, n: u32, up: u32, down: u32) -> u32 {
    if n == 0 {
        return sample;
    }
    let step = |d: u32, shift: u32| {
        let shift = shift.clamp(1, 31);
        (d.saturating_add(1 << (shift - 1)) >> shift).clamp(1, d)
    };
    match sample.cmp(&old) {
        core::cmp::Ordering::Equal => old,
        core::cmp::Ordering::Greater => old + step(sample - old, up),
        core::cmp::Ordering::Less => old - step(old - sample, down),
    }
}

/// Current estimator state ([`CarBudget::estimates`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BudgetEstimates {
    /// Smoothed wall time of one sub-step, 1/16 µs.
    pub c_q: u32,
    /// Smoothed wall time of a frame outside the sub-steps, 1/16 µs.
    pub base_q: u32,
    /// `c` samples since the last reset (saturating).
    pub c_n: u32,
    /// `base` samples since the last reset (saturating).
    pub base_n: u32,
}

impl BudgetEstimates {
    /// `true` once both estimators hold [`WARM_SAMPLES`] samples.
    #[must_use]
    pub const fn warm(&self) -> bool {
        self.c_n >= WARM_SAMPLES && self.base_n >= WARM_SAMPLES
    }

    /// `c` in milliseconds.
    #[must_use]
    pub fn c_ms(&self) -> f64 {
        q_ms(self.c_q)
    }

    /// `base` in milliseconds.
    #[must_use]
    pub fn base_ms(&self) -> f64 {
        q_ms(self.base_q)
    }
}

/// Current floor estimator state ([`CarBudget::floor_estimates`], §36.38).
/// All zeros is the cold state (`g = 1`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FloorEstimates {
    /// Smoothed wall time of one sub-step, 1/16 µs (the §36.14 `c`).
    pub c_q: u32,
    /// Smoothed work time `W_min` of a frame at the engine minimum, 1/16 µs.
    pub w_q: u32,
    /// Smoothed frame period `P`, 1/16 µs.
    pub p_q: u32,
    /// The trust factor's loss `G_ONE − g` (`0`: full trust).
    pub g_loss: u32,
    /// `c` samples since the last reset (saturating).
    pub c_n: u32,
    /// `W_min` samples since the last reset (saturating).
    pub w_n: u32,
    /// `P` samples since the last reset (saturating).
    pub p_n: u32,
}

impl FloorEstimates {
    /// `true` once `c`, `W_min` and `P` hold [`WARM_SAMPLES`] samples.
    #[must_use]
    pub const fn warm(&self) -> bool {
        self.c_n >= WARM_SAMPLES && self.w_n >= WARM_SAMPLES && self.p_n >= WARM_SAMPLES
    }

    /// The trust factor `g` in `[0, G_ONE]`.
    #[must_use]
    pub const fn g(&self) -> u32 {
        G_ONE.saturating_sub(self.g_loss)
    }

    /// `g` as a number in `[0, 1]`.
    #[must_use]
    pub fn g_f64(&self) -> f64 {
        f64::from(self.g()) / f64::from(G_ONE)
    }
}

/// What one observed frame gave the floor estimators
/// ([`CarBudget::observe_floor`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FloorObs {
    /// A `W_min` sample was taken.
    pub w: bool,
    /// That sample came from the CPU estimate (smaller than the wall one,
    /// or the only one).
    pub cpu: bool,
    /// The CPU estimate was wanted (invariant TSC) and could have been
    /// taken, but a read failed or a delta was not sane: absent for the
    /// frame.
    pub cpu_fail: bool,
}

/// The share and the estimators of the time budget (atomics only).
#[derive(Debug)]
pub struct CarBudget {
    share_bits: AtomicU32,
    c_q: AtomicU32,
    base_q: AtomicU32,
    c_n: AtomicU32,
    base_n: AtomicU32,
    /// Monotonic ns of the previous cartraffic slot-37 entry in the chain
    /// (load / store only: no 64-bit atomic arithmetic).
    last_entry: AtomicU64,
    /// Sub-step (or whole slot-37) ns of that frame.
    last_car_ns: AtomicU32,
    /// §36.38: the floor in frames per second (`0`: no floor).
    floor_fps: AtomicU32,
    /// §36.38: the mod's frame-cap period bound with the floor (ns, `0`).
    cap_ns: AtomicU32,
    /// §36.38: the target period `T*` (1/16 µs; `0`: no floor).
    t_star_q: AtomicU32,
    /// §36.38: the CPU estimate is wanted (invariant TSC at bind time).
    cpu_ok: AtomicBool,
    /// §36.38: `W_min`, `P`, the trust loss and their sample counts.
    w_q: AtomicU32,
    p_q: AtomicU32,
    g_loss: AtomicU32,
    w_n: AtomicU32,
    p_n: AtomicU32,
    /// §36.38: extra sub-steps of the chained frame (`k − k_min`) and their
    /// measured wall ns.
    last_extra_k: AtomicU32,
    last_extra_ns: AtomicU32,
    /// §36.38: `(thread cycles, TSC)` at the chained frame's entry
    /// (`last_tsc == NONE`: none). Load / store only.
    last_thread: AtomicU64,
    last_tsc: AtomicU64,
}

impl Default for CarBudget {
    fn default() -> Self {
        Self::new()
    }
}

impl CarBudget {
    /// No share (off), cold estimators.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            share_bits: AtomicU32::new(0),
            c_q: AtomicU32::new(0),
            base_q: AtomicU32::new(0),
            c_n: AtomicU32::new(0),
            base_n: AtomicU32::new(0),
            last_entry: AtomicU64::new(NONE),
            last_car_ns: AtomicU32::new(0),
            floor_fps: AtomicU32::new(0),
            cap_ns: AtomicU32::new(0),
            t_star_q: AtomicU32::new(0),
            cpu_ok: AtomicBool::new(false),
            w_q: AtomicU32::new(0),
            p_q: AtomicU32::new(0),
            g_loss: AtomicU32::new(0),
            w_n: AtomicU32::new(0),
            p_n: AtomicU32::new(0),
            last_extra_k: AtomicU32::new(0),
            last_extra_ns: AtomicU32::new(0),
            last_thread: AtomicU64::new(0),
            last_tsc: AtomicU64::new(NONE),
        }
    }

    /// Binds the share (`None` or an invalid value: off) and resets the
    /// estimators.
    pub fn bind(&self, share: Option<f32>) {
        let bits = share.filter(|s| share_valid(*s)).map_or(0, f32::to_bits);
        self.reset();
        self.share_bits.store(bits, Ordering::Relaxed);
    }

    /// The bound share, if any (one atomic load).
    #[must_use]
    pub fn share(&self) -> Option<f32> {
        match self.share_bits.load(Ordering::Relaxed) {
            0 => None,
            b => Some(f32::from_bits(b)).filter(|s| share_valid(*s)),
        }
    }

    /// §36.38: binds the floor (`None` or an invalid value: off) with the
    /// period of the mod's frame cap (`cap_ns`, `0` without one) and whether
    /// the CPU estimate may be used (`cpu`: the TSC is invariant), and
    /// resets the estimators. `T* = max(1 / floor, cap)`.
    pub fn bind_floor(&self, floor_fps: Option<u32>, cap_ns: u32, cpu: bool) {
        let fps = floor_fps.filter(|f| floor_valid(*f)).unwrap_or(0);
        self.reset();
        self.cap_ns
            .store(if fps == 0 { 0 } else { cap_ns }, Ordering::Relaxed);
        self.cpu_ok.store(fps != 0 && cpu, Ordering::Relaxed);
        self.floor_fps.store(fps, Ordering::Relaxed);
        self.t_star_q
            .store(target_period_q(fps, cap_ns), Ordering::Relaxed);
    }

    /// §36.38: the bound floor, if any.
    #[must_use]
    pub fn floor_fps(&self) -> Option<u32> {
        match self.floor_fps.load(Ordering::Relaxed) {
            0 => None,
            f => Some(f),
        }
    }

    /// §36.38: the frame-cap period bound with the floor (ns; `0` none).
    #[must_use]
    pub fn cap_ns(&self) -> u32 {
        self.cap_ns.load(Ordering::Relaxed)
    }

    /// §36.38: the target period `T*` in 1/16 µs (`0`: no floor; one
    /// atomic load).
    #[must_use]
    pub fn target_q(&self) -> u32 {
        self.t_star_q.load(Ordering::Relaxed)
    }

    /// §36.38: the stub reads the thread cycles at entry (a floor is bound
    /// and the TSC is invariant).
    #[must_use]
    pub fn cpu_wanted(&self) -> bool {
        self.cpu_ok.load(Ordering::Relaxed)
    }

    /// A share or a floor is bound: the stub reads the clock at entry and
    /// feeds the estimators.
    #[must_use]
    pub fn bound(&self) -> bool {
        self.share_bits.load(Ordering::Relaxed) != 0 || self.target_q() != 0
    }

    /// Cold estimators: the next frames run the warm-up rule (§36.38: the
    /// floor estimators too, `g = 1`).
    pub fn reset(&self) {
        for a in [
            &self.c_q,
            &self.base_q,
            &self.c_n,
            &self.base_n,
            &self.last_car_ns,
            &self.w_q,
            &self.p_q,
            &self.g_loss,
            &self.w_n,
            &self.p_n,
            &self.last_extra_k,
            &self.last_extra_ns,
        ] {
            a.store(0, Ordering::Relaxed);
        }
        self.last_entry.store(NONE, Ordering::Relaxed);
        self.last_thread.store(0, Ordering::Relaxed);
        self.last_tsc.store(NONE, Ordering::Relaxed);
    }

    /// Breaks the period chain: the next frame gives no `base` sample (and
    /// no `W_min`, `P` or CPU sample).
    fn unlink(&self) {
        self.last_entry.store(NONE, Ordering::Relaxed);
        self.last_tsc.store(NONE, Ordering::Relaxed);
    }

    /// §36.38: current floor estimates (each read independently).
    #[must_use]
    pub fn floor_estimates(&self) -> FloorEstimates {
        let l = |a: &AtomicU32| a.load(Ordering::Relaxed);
        FloorEstimates {
            c_q: l(&self.c_q),
            w_q: l(&self.w_q),
            p_q: l(&self.p_q),
            g_loss: l(&self.g_loss),
            c_n: l(&self.c_n),
            w_n: l(&self.w_n),
            p_n: l(&self.p_n),
        }
    }

    /// Current estimates (each read independently).
    #[must_use]
    pub fn estimates(&self) -> BudgetEstimates {
        let l = |a: &AtomicU32| a.load(Ordering::Relaxed);
        BudgetEstimates {
            c_q: l(&self.c_q),
            base_q: l(&self.base_q),
            c_n: l(&self.c_n),
            base_n: l(&self.base_n),
        }
    }

    /// Feeds one slot-37 call: its plan, `dt`, the monotonic ns at the
    /// stub's entry and the wall times of its parts. Main thread only.
    /// Never reads game memory. [`Self::observe_floor`] without the cycle
    /// counters and without a frame-cap wait.
    #[inline(never)]
    pub fn observe(&self, plan: &CarStepPlan, dt: f32, entry_ns: u64, t: CallTimes) {
        let _ = self.observe_floor(plan, dt, Entry::at(entry_ns), t, 0);
    }

    /// Feeds one slot-37 call: its plan, `dt`, the stub's [`Entry`], the
    /// wall times of its parts and (§36.38) the wait the mod's frame cap
    /// made in the previous cartraffic frame (`cap_wait_ns`, inside the
    /// period that ends at this entry). Main thread only. Never reads game
    /// memory.
    ///
    /// * another instance: ignored (a gate bypass or planning panic, whose
    ///   instance is unknown, breaks the chain);
    /// * kill switch tripped or disarmed: [`Self::reset`];
    /// * a failed check, a non-finite or non-positive `dt` (pause), a piece
    ///   outside the engine's range: the chain breaks, no sample;
    /// * a split, a one-piece, a budget or an alt-off (§36.27) pass-through:
    ///   a `c` sample, and a `base` sample when the previous frame is in the
    ///   chain and the period is at most [`MAX_PERIOD_NS`].
    /// * §36.38, only with a floor bound, on the same frames as `base`: a
    ///   `P` sample (the period), a `W_min` sample ([`Self::floor_sample`])
    ///   and the trust factor update.
    ///
    /// Without a floor exactly the §36.14 estimators. Never inlined; no
    /// 64-bit atomic arithmetic.
    #[inline(never)]
    pub fn observe_floor(
        &self,
        plan: &CarStepPlan,
        dt: f32,
        entry: Entry,
        t: CallTimes,
        cap_wait_ns: u32,
    ) -> FloorObs {
        let entry_ns = entry.ns;
        if !plan.car {
            if matches!(
                plan.kind,
                PlanKind::Pass(PassReason::Gate | PassReason::Panic)
            ) {
                self.unlink();
            }
            return FloorObs::default();
        }
        let (k, car_ns) = match plan.kind {
            PlanKind::Pass(PassReason::Tripped | PassReason::Disarmed) => {
                self.reset();
                return FloorObs::default();
            }
            // §36.27: an OFF block runs the engine's own steps, like a
            // one-piece frame.
            PlanKind::Pass(PassReason::OnePiece | PassReason::Budget | PassReason::AltOff) => {
                (engine_steps(dt), t.whole_ns)
            }
            PlanKind::Split { pieces, .. } => (pieces.k, t.substep_ns),
            PlanKind::Pass(_) => {
                self.unlink();
                return FloorObs::default();
            }
        };
        if k == 0 || !dt.is_finite() || dt <= 0.0 || car_ns == 0 || car_ns > MAX_PERIOD_NS {
            self.unlink();
            return FloorObs::default();
        }
        let c_s = q_ceil(car_ns.div_ceil(u64::from(k)));
        let n = self.c_n.load(Ordering::Relaxed);
        let c = ema(
            self.c_q.load(Ordering::Relaxed),
            c_s,
            n,
            FAST_SHIFT,
            SLOW_SHIFT,
        );
        self.c_q.store(c, Ordering::Relaxed);
        self.c_n.store(n.saturating_add(1), Ordering::Relaxed);
        let t_star = self.target_q();
        let mut obs = FloorObs::default();
        let last = self.last_entry.load(Ordering::Relaxed);
        if last != NONE && entry_ns >= last {
            let period = entry_ns - last;
            let prev_car = u64::from(self.last_car_ns.load(Ordering::Relaxed));
            if period <= MAX_PERIOD_NS && period > prev_car {
                let b_s = q_floor(period - prev_car);
                if b_s > 0 {
                    let n = self.base_n.load(Ordering::Relaxed);
                    let b = ema(
                        self.base_q.load(Ordering::Relaxed),
                        b_s,
                        n,
                        SLOW_SHIFT,
                        FAST_SHIFT,
                    );
                    self.base_q.store(b, Ordering::Relaxed);
                    self.base_n.store(n.saturating_add(1), Ordering::Relaxed);
                }
            }
            if t_star != 0 && period > 0 && period <= MAX_PERIOD_NS {
                obs = self.floor_sample(period, entry.cycles, cap_wait_ns, t_star);
            }
        }
        self.last_entry
            .store(entry_ns.min(NONE - 1), Ordering::Relaxed);
        // `car_ns <= MAX_PERIOD_NS` fits in `u32`.
        self.last_car_ns
            .store(u32::try_from(car_ns).unwrap_or(u32::MAX), Ordering::Relaxed);
        if t_star != 0 {
            // §36.38: this frame's sub-steps beyond the engine minimum, for
            // the next frame's `W_min` sample.
            let k_min = engine_steps(dt).max(1);
            let (xk, xns) = match plan.kind {
                PlanKind::Split { pieces, .. } if pieces.k > k_min => {
                    let xk = pieces.k - k_min;
                    (xk, car_ns * u64::from(xk) / u64::from(pieces.k))
                }
                _ => (0, 0),
            };
            self.last_extra_k.store(xk, Ordering::Relaxed);
            self.last_extra_ns
                .store(u32::try_from(xns).unwrap_or(u32::MAX), Ordering::Relaxed);
            match entry.cycles {
                Some((th, tsc)) if self.cpu_wanted() => {
                    self.last_thread.store(th, Ordering::Relaxed);
                    self.last_tsc.store(tsc.min(NONE - 1), Ordering::Relaxed);
                }
                _ => self.last_tsc.store(NONE, Ordering::Relaxed),
            }
        }
        obs
    }

    /// §36.38: one `P` and `W_min` sample from the period that ends at this
    /// entry (the previous frame's), then the trust factor. Both `W_min`
    /// estimates are upper bounds; the smaller one is the sample:
    ///
    /// * wall: `period − cap_wait − extra`, where `extra` is the previous
    ///   frame's sub-step time beyond its engine minimum (a foreign wait
    ///   such as vsync counts as work);
    /// * CPU (only when wanted): `busy · period − extra`, `busy` = Δ thread
    ///   cycles ÷ Δ TSC between the two entries, clamped to `[0, 1]` (the
    ///   mod's own spin wait counts as work). Absent, and counted as a
    ///   failure, when this entry has no cycles, a delta is not positive,
    ///   the thread delta is above [`CPU_SANE_RATIO`] × the TSC delta, or
    ///   the result is not positive. Absent without a failure when the
    ///   previous entry has none (chain start).
    ///
    /// `W_min` rises by 1/16 and falls by 1/32 of the gap, `P` moves by
    /// 1/16 both ways. Then, with the new `P`: above `T* · (1 + TOL)` after
    /// a frame that ran extra sub-steps, `g` falls by 1/8 of itself; at or
    /// below it `g` rises by 1/64 of the gap to 1 (rounded up).
    fn floor_sample(
        &self,
        period: u64,
        cycles: Option<(u64, u64)>,
        cap_wait_ns: u32,
        t_star: u32,
    ) -> FloorObs {
        let mut obs = FloorObs::default();
        let extra = u64::from(self.last_extra_ns.load(Ordering::Relaxed));
        let w_wall = period
            .checked_sub(u64::from(cap_wait_ns).saturating_add(extra))
            .filter(|w| *w > 0);
        let w_cpu = if self.cpu_wanted() {
            let last_tsc = self.last_tsc.load(Ordering::Relaxed);
            if last_tsc == NONE {
                None
            } else {
                let last_th = self.last_thread.load(Ordering::Relaxed);
                // Integer-only: `busy · period = period · min(Δth, Δtsc) /
                // Δtsc` (the product of a period of at most 250 ms and a
                // cycle delta fits in `u64` up to tens of GHz; otherwise
                // the estimate is absent).
                let w = cycles.and_then(|(th, tsc)| {
                    let d_th = th.checked_sub(last_th).filter(|d| *d > 0)?;
                    let d_tsc = tsc.checked_sub(last_tsc).filter(|d| *d > 0)?;
                    if d_th > d_tsc.saturating_mul(CPU_SANE_RATIO) {
                        return None;
                    }
                    let busy_ns = period.checked_mul(d_th.min(d_tsc))? / d_tsc;
                    busy_ns.checked_sub(extra).filter(|w| *w > 0)
                });
                obs.cpu_fail = w.is_none();
                w
            }
        } else {
            None
        };
        let sample = match (w_wall, w_cpu) {
            (Some(a), Some(b)) if b < a => {
                obs.cpu = true;
                Some(b)
            }
            (Some(a), _) => Some(a),
            (None, Some(b)) => {
                obs.cpu = true;
                Some(b)
            }
            (None, None) => None,
        };
        if let Some(w) = sample {
            let n = self.w_n.load(Ordering::Relaxed);
            let v = ema(
                self.w_q.load(Ordering::Relaxed),
                q_ceil(w),
                n,
                FAST_SHIFT,
                SLOW_SHIFT,
            );
            self.w_q.store(v, Ordering::Relaxed);
            self.w_n.store(n.saturating_add(1), Ordering::Relaxed);
            obs.w = true;
        }
        let n = self.p_n.load(Ordering::Relaxed);
        let p = ema(
            self.p_q.load(Ordering::Relaxed),
            q_ceil(period),
            n,
            FAST_SHIFT,
            FAST_SHIFT,
        );
        self.p_q.store(p, Ordering::Relaxed);
        self.p_n.store(n.saturating_add(1), Ordering::Relaxed);
        let loss = self.g_loss.load(Ordering::Relaxed).min(G_ONE);
        let g = G_ONE - loss;
        let loss = if over_floor(p, t_star) {
            if self.last_extra_k.load(Ordering::Relaxed) > 0 && g > 0 {
                loss + (g >> G_FALL_SHIFT).max(1)
            } else {
                loss
            }
        } else {
            loss - loss.div_ceil(1 << G_RISE_SHIFT)
        };
        self.g_loss.store(loss.min(G_ONE), Ordering::Relaxed);
        obs
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::car_step::Pieces;

    const US: u32 = Q_PER_US;

    #[test]
    fn units_round_to_the_safe_side() {
        assert_eq!(q_floor(1_000), 16);
        assert_eq!(q_ceil(1_000), 16);
        assert_eq!(q_floor(1_062), 16);
        assert_eq!(q_ceil(1_001), 17);
        assert_eq!(q_ceil(1), 1);
        assert_eq!(q_floor(u64::MAX), q_floor(MAX_NS));
        assert!(q_floor(MAX_NS) < u32::MAX / 2);
        assert!((q_ms(16_000) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn ema_takes_the_first_sample_and_leans_one_way() {
        assert_eq!(ema(0, 500, 0, 4, 5), 500);
        // Up by 1/16, down by 1/32 of the gap.
        assert_eq!(ema(1_000, 2_600, 1, 4, 5), 1_100);
        assert_eq!(ema(2_000, 400, 1, 4, 5), 1_950);
        // Converges onto a constant sample and stays there.
        let mut e = 10_000;
        for n in 1..2_000 {
            e = ema(e, 3_000, n, 4, 5);
        }
        assert_eq!(e, 3_000);
        let mut e = 10;
        for n in 1..2_000 {
            e = ema(e, 3_000, n, 5, 4);
        }
        assert_eq!(e, 3_000);
        // Never overshoots, never wraps.
        assert_eq!(ema(5, 4, 1, 4, 1), 4);
        assert_eq!(ema(u32::MAX - 1, u32::MAX, 1, 4, 4), u32::MAX);
    }

    #[test]
    fn budget_never_exceeds_the_cap_nor_drops_below_the_engine_minimum() {
        let shares = [MIN_SHARE, 0.1, 0.3, 0.5, 0.75, MAX_SHARE];
        let qs = [1u32, 7, 16, 160, 1_600, 28_000, 160_000, 4_000_000];
        for k_want in 1..=32u32 {
            for k_min in 1..=k_want {
                for &s in &shares {
                    for &c in &qs {
                        for &b in &qs {
                            for warm in [false, true] {
                                let k = budget_pieces(k_want, k_min, c, b, s, warm);
                                assert!(k <= k_want, "{k_want} {k_min} {c} {b} {s}");
                                assert!(k >= k_min, "{k_want} {k_min} {c} {b} {s}");
                                if !warm {
                                    assert!(k <= WARM_PIECES.max(k_min));
                                }
                                if warm && k > k_min {
                                    // The bound: k · c <= s / (1 − s) · base.
                                    let lhs = f64::from(k) * f64::from(c);
                                    let rhs = f64::from(s) / (1.0 - f64::from(s)) * f64::from(b);
                                    assert!(lhs <= rhs * (1.0 + 1e-9), "{k} {c} {b} {s}");
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn budget_is_one_when_the_car_step_alone_exceeds_the_share() {
        // s = 0.3: r = 3 / 7. One sub-step of 2 ms against 4 ms of base is
        // 33 % of the frame: over the share.
        assert_eq!(budget_pieces(4, 1, 2_000 * US, 4_000 * US, 0.3, true), 1);
        // Same at the smallest share with a cheap step.
        assert_eq!(
            budget_pieces(8, 1, 100 * US, 1_000 * US, MIN_SHARE, true),
            1
        );
        // The engine minimum still wins.
        assert_eq!(budget_pieces(8, 3, 2_000 * US, 4_000 * US, 0.3, true), 3);
        // Exactly at the bound: 0.5 · 6 / (0.5 · 2) = 3.
        assert_eq!(budget_pieces(8, 1, 2_000 * US, 6_000 * US, 0.5, true), 3);
        // Cheap steps: the cap decides.
        assert_eq!(budget_pieces(5, 1, 10 * US, 8_000 * US, 0.3, true), 5);
    }

    #[test]
    fn budget_is_monotone_in_base_and_in_c() {
        for &s in &[MIN_SHARE, 0.2, 0.5, MAX_SHARE] {
            for k_min in [1u32, 2] {
                let mut prev = 0;
                for b in (1..4_000u32).map(|i| i * 50) {
                    let k = budget_pieces(32, k_min, 1_000, b, s, true);
                    assert!(k >= prev, "base {b}: {k} < {prev}");
                    prev = k;
                }
                let mut prev = u32::MAX;
                for c in (1..4_000u32).map(|i| i * 10) {
                    let k = budget_pieces(32, k_min, c, 100_000, s, true);
                    assert!(k <= prev, "c {c}: {k} > {prev}");
                    prev = k;
                }
                // Monotone in the share too.
                let mut prev = 0;
                for i in 0..=85 {
                    let s = MIN_SHARE + i as f32 * 0.01;
                    let k = budget_pieces(32, k_min, 1_000, 20_000, s.min(MAX_SHARE), true);
                    assert!(k >= prev);
                    prev = k;
                }
            }
        }
    }

    #[test]
    fn garbage_gives_the_conservative_answer_and_the_share_is_bounded() {
        for bad in [0.0, 0.049, 0.91, 1.0, -0.3, f32::NAN, f32::INFINITY] {
            assert_eq!(budget_pieces(8, 1, 100, 100_000, bad, true), 1, "{bad}");
            assert_eq!(budget_pieces(8, 2, 100, 100_000, bad, false), 2, "{bad}");
            assert!(!share_valid(bad));
        }
        assert!(share_valid(MIN_SHARE) && share_valid(MAX_SHARE));
        // Zero estimates.
        assert_eq!(budget_pieces(8, 1, 0, 100_000, 0.5, true), 1);
        assert_eq!(budget_pieces(8, 1, 100, 0, 0.5, true), 1);
        assert_eq!(budget_pieces(8, 2, 0, 0, 0.5, true), 2);
        // Warm-up: at most WARM_PIECES whatever the estimates.
        assert_eq!(budget_pieces(8, 1, 1, 4_000_000, 0.9, false), WARM_PIECES);
        assert_eq!(budget_pieces(1, 1, 1, 4_000_000, 0.9, false), 1);
        assert_eq!(budget_pieces(8, 4, 1, 1, 0.9, false), 4);
        // Huge base, tiny c: capped by k_want.
        assert_eq!(budget_pieces(32, 1, 1, u32::MAX, MAX_SHARE, true), 32);
        // k_want below k_min is lifted to it.
        assert_eq!(budget_pieces(0, 0, 0, 0, 0.0, true), 1);
    }

    fn split(k: u32) -> CarStepPlan {
        CarStepPlan {
            car: true,
            kind: PlanKind::Split {
                pieces: Pieces {
                    k,
                    step: 0.005,
                    last: 0.005,
                },
                cost_fn: 1,
                extra: 0,
            },
        }
    }

    fn t_sub(ns: u64) -> CallTimes {
        CallTimes {
            substep_ns: ns,
            cost_ns: 300_000,
            ..CallTimes::default()
        }
    }

    #[test]
    fn observe_measures_c_and_base_and_drops_what_is_not_representative() {
        const MS: u64 = 1_000_000;
        let b = CarBudget::new();
        assert_eq!(b.share(), None);
        b.bind(Some(0.3));
        assert_eq!(b.share(), Some(0.3));
        let mut t = 1_000 * MS;
        // Frames of 10 ms with 2 sub-steps of 1 ms each: base = 8 ms.
        for _ in 0..40 {
            b.observe(&split(2), 0.02, t, t_sub(2 * MS));
            t += 10 * MS;
        }
        let e = b.estimates();
        assert_eq!((e.c_n, e.base_n), (40, 39));
        assert!(e.warm());
        assert_eq!(e.c_q, 1_000 * US);
        assert_eq!(e.base_q, 8_000 * US);
        assert!((e.c_ms() - 1.0).abs() < 1e-12 && (e.base_ms() - 8.0).abs() < 1e-12);
        // A hitch: no base sample, the chain continues from it.
        t += 400 * MS;
        b.observe(&split(2), 0.02, t, t_sub(2 * MS));
        assert_eq!(b.estimates().base_n, 39);
        t += 10 * MS;
        b.observe(&split(2), 0.02, t, t_sub(2 * MS));
        assert_eq!(b.estimates().base_n, 40);
        // A pause frame breaks the chain: neither it nor the next frame
        // gives a base sample.
        t += 10 * MS;
        let pause = CarStepPlan::pass(true, PassReason::NonPositive);
        b.observe(&pause, 0.0, t, CallTimes::default());
        t += 500 * MS;
        b.observe(&split(2), 0.02, t, t_sub(2 * MS));
        assert_eq!(b.estimates().base_n, 40);
        assert_eq!(
            b.estimates().base_q,
            8_000 * US,
            "the long gap is not a sample"
        );
        // Another instance: ignored, the chain holds.
        t += 3 * MS;
        b.observe(
            &CarStepPlan::pass(false, PassReason::NotCar),
            0.02,
            t,
            CallTimes::default(),
        );
        t += 7 * MS;
        b.observe(&split(2), 0.02, t, t_sub(2 * MS));
        assert_eq!(b.estimates().base_n, 41);
        // A one-piece pass-through: whole slot 37 / engine steps.
        t += 10 * MS;
        let one = CarStepPlan::pass(true, PassReason::OnePiece);
        b.observe(
            &one,
            0.25,
            t,
            CallTimes {
                whole_ns: 3 * MS,
                ..CallTimes::default()
            },
        );
        assert_eq!(b.estimates().c_n, 45);
        assert_eq!(b.estimates().c_q, 1_000 * US, "3 ms over 3 engine steps");
        // A clock that ran backwards: no sample, no panic.
        b.observe(&split(2), 0.02, t - 5 * MS, t_sub(2 * MS));
        // A gate bypass breaks the chain.
        b.observe(
            &CarStepPlan::pass(false, PassReason::Gate),
            0.02,
            t,
            CallTimes::default(),
        );
        let n = b.estimates().base_n;
        t += 10 * MS;
        b.observe(&split(2), 0.02, t, t_sub(2 * MS));
        assert_eq!(b.estimates().base_n, n);
        // Kill switch / disarmed: cold again.
        for r in [PassReason::Tripped, PassReason::Disarmed] {
            b.observe(&CarStepPlan::pass(true, r), 0.02, t, CallTimes::default());
            assert_eq!(b.estimates(), BudgetEstimates::default());
            t += 10 * MS;
            b.observe(&split(2), 0.02, t, t_sub(2 * MS));
            assert!(!b.estimates().warm());
        }
        // A zero or absurd car time gives no sample.
        let before = b.estimates();
        b.observe(&split(2), 0.02, t + MS, t_sub(0));
        b.observe(&split(2), 0.02, t + 2 * MS, t_sub(300 * MS));
        assert_eq!(b.estimates(), before);
        // Unbind.
        b.bind(None);
        assert_eq!(b.share(), None);
        b.bind(Some(f32::NAN));
        assert_eq!(b.share(), None);
        b.bind(Some(0.95));
        assert_eq!(b.share(), None);
    }

    // ---- §36.38 floor ----

    const MS_Q: u32 = 1_000 * US;

    #[test]
    fn floor_target_period_and_validity() {
        assert!(!floor_valid(9) && floor_valid(10) && floor_valid(240) && !floor_valid(241));
        assert!(!floor_valid(0) && !floor_valid(u32::MAX));
        // 1 / 60 s = 16,666,666 ns, rounded down to the unit.
        assert_eq!(target_period_q(60, 0), q_floor(16_666_666));
        assert_eq!(target_period_q(60, 0), 266_666);
        // The frame cap's period when longer.
        assert_eq!(target_period_q(60, 33_333_333), q_floor(33_333_333));
        assert_eq!(target_period_q(30, 16_666_666), q_floor(33_333_333));
        assert_eq!(target_period_q(240, 0), q_floor(4_166_666));
        // An invalid floor: no floor (0), whatever the cap.
        for bad in [0, 9, 241, 1_000] {
            assert_eq!(target_period_q(bad, 16_666_666), 0, "{bad}");
        }
        // The tolerance (integer, the same value).
        assert!((FLOOR_TOL * 1_000.0 - FLOOR_TOL_PER_MILLE as f64).abs() < 1e-9);
        let t = 100_000;
        assert!(!over_floor(103_000, t) && over_floor(103_001, t));
        assert!(!over_floor(0, t) && !over_floor(t, t));
    }

    #[test]
    fn floor_pieces_each_clause() {
        let t = 16_000 * US; // T* 16 ms
        let g = G_ONE;
        // Room 16 - 6 = 10 ms, c 1 ms: k_fit = floor(0.85 · 10) = 8.
        assert_eq!(
            floor_pieces(32, 1, MS_Q, 6 * MS_Q, 16 * MS_Q, t, g, true),
            FloorPieces { k: 9, under: false }
        );
        // Capped by k_want.
        assert_eq!(
            floor_pieces(5, 1, MS_Q, 6 * MS_Q, 16 * MS_Q, t, g, true).k,
            5
        );
        // The engine minimum is the base: k_min + k_fit.
        assert_eq!(
            floor_pieces(32, 3, MS_Q, 6 * MS_Q, 16 * MS_Q, t, g, true).k,
            11
        );
        // The trust factor scales k_fit: g = 1/2 -> floor(4.25) = 4.
        assert_eq!(
            floor_pieces(32, 1, MS_Q, 6 * MS_Q, 16 * MS_Q, t, g / 2, true).k,
            5
        );
        // g = 0: no extra step.
        assert_eq!(
            floor_pieces(32, 1, MS_Q, 6 * MS_Q, 16 * MS_Q, t, 0, true).k,
            1
        );
        // g above 1 is clamped.
        assert_eq!(
            floor_pieces(32, 1, MS_Q, 6 * MS_Q, 16 * MS_Q, t, u32::MAX, true).k,
            9
        );
        // P above T* (1 + TOL): under the floor, no extra step.
        let p_hi = 16_481 * US; // 16 · 1.03 = 16.48 ms
        assert_eq!(
            floor_pieces(32, 1, MS_Q, 6 * MS_Q, p_hi, t, g, true),
            FloorPieces { k: 1, under: true }
        );
        assert_eq!(
            floor_pieces(32, 2, MS_Q, 6 * MS_Q, p_hi, t, g, true),
            FloorPieces { k: 2, under: true }
        );
        // P exactly at the tolerance: not under.
        assert!(!floor_pieces(32, 1, MS_Q, 6 * MS_Q, 16_480 * US, t, g, true).under);
        // T* <= W_min: no extra step (not "under").
        for w in [16 * MS_Q, 20 * MS_Q] {
            assert_eq!(
                floor_pieces(32, 1, MS_Q, w, 16 * MS_Q, t, g, true),
                FloorPieces { k: 1, under: false }
            );
        }
        // Less than one sub-step of room after the margin: no extra step.
        assert_eq!(
            floor_pieces(32, 1, MS_Q, 15 * MS_Q, 16 * MS_Q, t, g, true).k,
            1
        );
        // Not warm, zero estimates, no T*: the engine minimum.
        assert_eq!(
            floor_pieces(32, 2, MS_Q, 6 * MS_Q, 16 * MS_Q, t, g, false).k,
            2
        );
        for (c, w, p, ts) in [
            (0, 6 * MS_Q, 16 * MS_Q, t),
            (MS_Q, 0, 16 * MS_Q, t),
            (MS_Q, 6 * MS_Q, 0, t),
            (MS_Q, 6 * MS_Q, 16 * MS_Q, 0),
        ] {
            assert_eq!(
                floor_pieces(32, 1, c, w, p, ts, g, true).k,
                1,
                "{c} {w} {p} {ts}"
            );
        }
        // k_want below k_min is lifted; zero counts are one.
        assert_eq!(
            floor_pieces(0, 0, MS_Q, 6 * MS_Q, 16 * MS_Q, t, g, true).k,
            1
        );
        assert_eq!(
            floor_pieces(2, 4, MS_Q, 6 * MS_Q, 16 * MS_Q, t, g, true).k,
            4
        );
        // Huge room, tiny c: k_want.
        assert_eq!(floor_pieces(32, 1, 1, 1, 1, u32::MAX, g, true).k, 32);
    }

    #[test]
    fn floor_pieces_stays_in_range_and_fits_the_target() {
        let qs = [1u32, 16, 1_600, 16_000, 80_000, 266_666, 600_000, 4_000_000];
        for k_want in [1u32, 2, 5, 9, 32] {
            for k_min in 1..=k_want.min(3) {
                for &c in &qs {
                    for &w in &qs {
                        for &t in &[0u32, 133_333, 266_666, 533_333] {
                            for g in [0, G_ONE / 3, G_ONE] {
                                let p = t; // at the target
                                let f = floor_pieces(k_want, k_min, c, w, p, t, g, true);
                                assert!(
                                    f.k >= k_min && f.k <= k_want,
                                    "{k_want} {k_min} {c} {w} {t}"
                                );
                                if f.k > k_min {
                                    // W_min + (k - k_min) · c <= MARGIN · T* + (1 - MARGIN) · W_min < T*.
                                    let frame =
                                        f64::from(w) + f64::from(f.k - k_min) * f64::from(c);
                                    assert!(frame <= f64::from(t) * (1.0 + 1e-9), "{frame} > {t}");
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    fn warm_estimates(
        c: u32,
        base: u32,
        w: u32,
        p: u32,
        g_loss: u32,
    ) -> (BudgetEstimates, FloorEstimates) {
        (
            BudgetEstimates {
                c_q: c,
                base_q: base,
                c_n: WARM_SAMPLES,
                base_n: WARM_SAMPLES,
            },
            FloorEstimates {
                c_q: c,
                w_q: w,
                p_q: p,
                g_loss,
                c_n: WARM_SAMPLES,
                w_n: WARM_SAMPLES,
                p_n: WARM_SAMPLES,
            },
        )
    }

    #[test]
    fn plan_pieces_combines_the_share_and_the_floor() {
        let t = 16_000 * US;
        let (b, f) = warm_estimates(MS_Q, 8 * MS_Q, 6 * MS_Q, 16 * MS_Q, 0);
        // No floor: exactly the share rule (or k_want).
        for share in [None, Some(0.1f32), Some(0.3), Some(0.9)] {
            let r = plan_pieces(20, 1, &b, &f, share, 0);
            let want = share.map_or(20, |s| budget_pieces(20, 1, b.c_q, b.base_q, s, true));
            assert_eq!(
                r,
                PieceRule {
                    k: want,
                    floor_limited: false,
                    under: false
                }
            );
        }
        // Floor alone: k_min + 8.
        assert_eq!(
            plan_pieces(20, 1, &b, &f, None, t),
            PieceRule {
                k: 9,
                floor_limited: true,
                under: false
            }
        );
        // Both: the smaller count. Share 0.3: floor(0.3 · 8 / 0.7) = 3.
        assert_eq!(
            plan_pieces(20, 1, &b, &f, Some(0.3), t),
            PieceRule {
                k: 3,
                floor_limited: false,
                under: false
            }
        );
        // Share 0.9 allows 72: the floor limits.
        assert_eq!(plan_pieces(20, 1, &b, &f, Some(0.9), t).k, 9);
        assert!(plan_pieces(20, 1, &b, &f, Some(0.9), t).floor_limited);
        // Floor not limiting (k_want small).
        assert_eq!(
            plan_pieces(4, 1, &b, &f, None, t),
            PieceRule {
                k: 4,
                floor_limited: false,
                under: false
            }
        );
        // Under the floor.
        let (b2, f2) = warm_estimates(MS_Q, 8 * MS_Q, 6 * MS_Q, 17 * MS_Q, 0);
        assert_eq!(
            plan_pieces(20, 2, &b2, &f2, None, t),
            PieceRule {
                k: 2,
                floor_limited: true,
                under: true
            }
        );
        // Warm-up with a floor: the engine minimum, not the two warm-up
        // pieces of the share rule; with a share also until base is warm.
        let mut fc = f;
        fc.w_n = WARM_SAMPLES - 1;
        assert_eq!(plan_pieces(20, 1, &b, &fc, Some(0.9), t).k, 1);
        assert_eq!(plan_pieces(20, 3, &b, &fc, None, t).k, 3);
        let mut bc = b;
        bc.base_n = 0;
        assert_eq!(plan_pieces(20, 1, &bc, &f, Some(0.9), t).k, 1);
        assert_eq!(
            plan_pieces(20, 1, &bc, &f, None, t).k,
            9,
            "base is the share's"
        );
        // An invalid share with a floor: the share rule gives k_min.
        assert_eq!(plan_pieces(20, 1, &b, &f, Some(0.95), t).k, 1);
        // Zero estimates: k_min.
        let z = FloorEstimates {
            c_n: WARM_SAMPLES,
            w_n: WARM_SAMPLES,
            p_n: WARM_SAMPLES,
            ..FloorEstimates::default()
        };
        assert_eq!(plan_pieces(20, 2, &b, &z, None, t).k, 2);
        // g_loss: g = 1/2 -> 1 + floor(4.25).
        let (b3, f3) = warm_estimates(MS_Q, 8 * MS_Q, 6 * MS_Q, 16 * MS_Q, G_ONE / 2);
        assert_eq!(plan_pieces(20, 1, &b3, &f3, None, t).k, 5);
        assert!((f3.g_f64() - 0.5).abs() < 1e-12);
    }

    #[derive(Default)]
    struct Clk {
        t: u64,
        th: u64,
        fail: bool,
    }

    impl FloorClock for Clk {
        fn now_ns(&mut self) -> u64 {
            self.t
        }
        fn cycles(&mut self) -> Option<(u64, u64)> {
            (!self.fail).then_some((self.th, self.t))
        }
    }

    #[test]
    fn read_entry_reads_the_cycles_only_when_wanted() {
        let mut c = Clk {
            t: 5,
            th: 3,
            fail: false,
        };
        assert_eq!(read_entry(&mut c, false), Entry::at(5));
        assert_eq!(
            read_entry(&mut c, true),
            Entry {
                ns: 5,
                cycles: Some((3, 5))
            }
        );
        c.fail = true;
        assert_eq!(read_entry(&mut c, true), Entry::at(5));
        // Off Windows i686 the live clock has no cycles and no invariant TSC.
        #[cfg(not(all(windows, target_arch = "x86")))]
        {
            assert_eq!(LiveFloorClock.cycles(), None);
            assert!(!invariant_tsc());
        }
        let a = LiveFloorClock.now_ns();
        assert!(LiveFloorClock.now_ns() >= a);
    }

    /// One frame of `period_ns` with `k` pieces (`k_min = 1` at dt 0.02)
    /// of `c_ns`, observed at its END (the next entry): returns the obs of
    /// the next entry.
    #[allow(clippy::too_many_arguments)]
    fn floor_frames(
        b: &CarBudget,
        clk: &mut Clk,
        frames: u32,
        k: u32,
        c_ns: u64,
        period_ns: u64,
        busy_ns: u64,
        cap_wait: u32,
    ) -> FloorObs {
        let mut last = FloorObs::default();
        for _ in 0..frames {
            let e = read_entry(clk, b.cpu_wanted());
            last = b.observe_floor(&split(k), 0.02, e, t_sub(u64::from(k) * c_ns), cap_wait);
            clk.t += period_ns;
            clk.th += busy_ns;
        }
        last
    }

    #[test]
    fn observe_floor_wall_estimate_subtracts_the_cap_wait_and_the_extra_steps() {
        const MS: u64 = 1_000_000;
        let b = CarBudget::new();
        b.bind_floor(Some(60), 33_333_333, false);
        assert_eq!(b.floor_fps(), Some(60));
        assert_eq!(b.cap_ns(), 33_333_333);
        assert_eq!(b.target_q(), q_floor(33_333_333));
        assert!(b.bound() && !b.cpu_wanted() && b.share().is_none());
        let mut clk = Clk {
            t: 1_000 * MS,
            ..Clk::default()
        };
        // 33 ms frames with 3 pieces of 1 ms (k_min 1: 2 extra = 2 ms) and a
        // cap wait of 20 ms: W = 33 - 20 - 2 = 11 ms.
        let o = floor_frames(&b, &mut clk, 40, 3, MS, 33 * MS, 33 * MS, 20_000_000);
        assert_eq!(
            o,
            FloorObs {
                w: true,
                cpu: false,
                cpu_fail: false
            }
        );
        let e = b.floor_estimates();
        assert_eq!((e.w_n, e.p_n, e.c_n), (39, 39, 40));
        assert!(e.warm());
        assert_eq!(e.w_q, q_ceil(11 * MS));
        assert_eq!(e.p_q, q_ceil(33 * MS));
        assert_eq!(e.c_q, q_ceil(MS));
        assert_eq!(e.g(), G_ONE, "at the target: full trust");
        // A cap wait longer than the period: no W sample, P still taken.
        let o = floor_frames(&b, &mut clk, 1, 3, MS, 33 * MS, 33 * MS, 40_000_000);
        assert!(!o.w);
        assert_eq!(b.floor_estimates().p_n, 40);
        // Kill switch: cold, g back to 1, the floor stays bound.
        b.observe_floor(
            &CarStepPlan::pass(true, PassReason::Tripped),
            0.02,
            Entry::at(clk.t),
            CallTimes::default(),
            0,
        );
        assert_eq!(b.floor_estimates(), FloorEstimates::default());
        assert_eq!(b.floor_fps(), Some(60));
        // Unbind.
        b.bind_floor(None, 16_000_000, true);
        assert_eq!(
            (b.floor_fps(), b.target_q(), b.cap_ns(), b.cpu_wanted()),
            (None, 0, 0, false)
        );
        assert!(!b.bound());
        b.bind_floor(Some(5), 0, true);
        assert_eq!(b.floor_fps(), None, "invalid floor: off");
        // Without a floor nothing floor-specific is measured.
        let b2 = CarBudget::new();
        b2.bind(Some(0.3));
        let o = floor_frames(&b2, &mut clk, 40, 3, MS, 10 * MS, 10 * MS, 0);
        assert_eq!(o, FloorObs::default());
        let e = b2.floor_estimates();
        assert_eq!((e.w_n, e.p_n, e.g_loss), (0, 0, 0));
    }

    #[test]
    fn observe_floor_cpu_estimate_takes_the_smaller_and_fails_closed() {
        const MS: u64 = 1_000_000;
        let b = CarBudget::new();
        b.bind_floor(Some(60), 0, true);
        assert!(b.cpu_wanted());
        let mut clk = Clk {
            t: 1_000 * MS,
            th: 7,
            fail: false,
        };
        // A hidden vsync: 16 ms frames, 6 ms busy, 2 pieces of 1 ms (one
        // extra). Wall: 16 - 1 = 15 ms. CPU: 6 - 1 = 5 ms: the CPU one.
        let o = floor_frames(&b, &mut clk, 40, 2, MS, 16 * MS, 6 * MS, 0);
        assert_eq!(
            o,
            FloorObs {
                w: true,
                cpu: true,
                cpu_fail: false
            }
        );
        assert_eq!(b.floor_estimates().w_q, q_ceil(5 * MS));
        // The first frame of a chain has no CPU sample and is no failure.
        let b2 = CarBudget::new();
        b2.bind_floor(Some(60), 0, true);
        let o = floor_frames(&b2, &mut clk, 2, 2, MS, 16 * MS, 6 * MS, 0);
        assert_eq!(
            o,
            FloorObs {
                w: true,
                cpu: true,
                cpu_fail: false
            }
        );
        // A failed read at this entry: absent, counted, the wall one used.
        clk.fail = true;
        let o = floor_frames(&b, &mut clk, 1, 2, MS, 16 * MS, 6 * MS, 0);
        assert_eq!(
            o,
            FloorObs {
                w: true,
                cpu: false,
                cpu_fail: true
            }
        );
        // The next entry has no previous cycles: absent, not a failure.
        clk.fail = false;
        let o = floor_frames(&b, &mut clk, 1, 2, MS, 16 * MS, 6 * MS, 0);
        assert_eq!(
            o,
            FloorObs {
                w: true,
                cpu: false,
                cpu_fail: false
            }
        );
        let o = floor_frames(&b, &mut clk, 1, 2, MS, 16 * MS, 6 * MS, 0);
        assert!(o.cpu);
        // No thread progress (Δ = 0): a failure.
        let o = floor_frames(&b, &mut clk, 1, 2, MS, 16 * MS, 0, 0);
        assert!(o.cpu);
        let o = floor_frames(&b, &mut clk, 1, 2, MS, 16 * MS, 6 * MS, 0);
        assert_eq!(
            o,
            FloorObs {
                w: true,
                cpu: false,
                cpu_fail: true
            }
        );
        // Thread cycles above 2 x the TSC: not sane.
        let o = floor_frames(&b, &mut clk, 1, 2, MS, 16 * MS, 40 * MS, 0);
        assert!(o.cpu);
        let o = floor_frames(&b, &mut clk, 1, 2, MS, 16 * MS, 6 * MS, 0);
        assert_eq!(
            o,
            FloorObs {
                w: true,
                cpu: false,
                cpu_fail: true
            }
        );
        // busy clamped to 1: CPU = period - extra = wall: the wall one.
        let o = floor_frames(&b, &mut clk, 1, 2, MS, 16 * MS, 20 * MS, 0);
        assert!(o.cpu);
        let o = floor_frames(&b, &mut clk, 1, 2, MS, 16 * MS, 6 * MS, 0);
        assert_eq!(
            o,
            FloorObs {
                w: true,
                cpu: false,
                cpu_fail: false
            }
        );
        // The CPU one alone when the wall one is not positive (the cap
        // wait covers the period).
        let _ = floor_frames(&b, &mut clk, 1, 2, MS, 16 * MS, 6 * MS, 0);
        let o = floor_frames(&b, &mut clk, 1, 2, MS, 16 * MS, 6 * MS, 16_000_000);
        assert_eq!(
            o,
            FloorObs {
                w: true,
                cpu: true,
                cpu_fail: false
            }
        );
        // A pause breaks the chain: no sample at the next entry.
        b.observe_floor(
            &CarStepPlan::pass(true, PassReason::NonPositive),
            0.0,
            Entry::at(clk.t),
            CallTimes::default(),
            0,
        );
        clk.t += 500 * MS;
        let before = b.floor_estimates();
        let o = floor_frames(&b, &mut clk, 1, 2, MS, 16 * MS, 6 * MS, 0);
        assert_eq!(o, FloorObs::default());
        assert_eq!(
            (b.floor_estimates().w_n, b.floor_estimates().p_n),
            (before.w_n, before.p_n)
        );
        // A hitch above 250 ms: no sample, the chain continues.
        let o = floor_frames(&b, &mut clk, 1, 2, MS, 300 * MS, 6 * MS, 0);
        assert!(o.w);
        let n = b.floor_estimates().p_n;
        let o = floor_frames(&b, &mut clk, 1, 2, MS, 16 * MS, 6 * MS, 0);
        assert_eq!(o, FloorObs::default());
        assert_eq!(b.floor_estimates().p_n, n);
        let o = floor_frames(&b, &mut clk, 1, 2, MS, 16 * MS, 6 * MS, 0);
        assert!(o.w && o.cpu);
    }

    #[test]
    fn observe_floor_trust_falls_above_the_floor_after_extra_steps_and_rises_below() {
        const MS: u64 = 1_000_000;
        let b = CarBudget::new();
        b.bind_floor(Some(60), 0, false);
        let mut clk = Clk {
            t: 1_000 * MS,
            ..Clk::default()
        };
        // 20 ms frames (above 16.67 · 1.03) with extra steps: g falls by 1/8
        // of itself per frame once P is above.
        let _ = floor_frames(&b, &mut clk, 3, 3, MS, 20 * MS, 20 * MS, 0);
        let g0 = b.floor_estimates().g();
        assert!(g0 < G_ONE);
        let _ = floor_frames(&b, &mut clk, 1, 3, MS, 20 * MS, 20 * MS, 0);
        let g1 = b.floor_estimates().g();
        assert_eq!(g1, g0 - (g0 >> G_FALL_SHIFT));
        // Above the floor without extra steps: unchanged.
        let _ = floor_frames(&b, &mut clk, 1, 1, MS, 20 * MS, 20 * MS, 0);
        let _ = floor_frames(&b, &mut clk, 1, 1, MS, 20 * MS, 20 * MS, 0);
        assert_eq!(
            b.floor_estimates().g(),
            g1 - (g1 >> G_FALL_SHIFT),
            "one more fall for the 3-piece frame only"
        );
        let g2 = b.floor_estimates().g();
        let _ = floor_frames(&b, &mut clk, 1, 1, MS, 20 * MS, 20 * MS, 0);
        assert_eq!(b.floor_estimates().g(), g2);
        // Many frames above with extra steps: g reaches 0.
        let _ = floor_frames(&b, &mut clk, 200, 3, MS, 20 * MS, 20 * MS, 0);
        assert_eq!(b.floor_estimates().g(), 0);
        // At or below the floor: g rises by 1/64 of the gap, back to 1.
        let _ = floor_frames(&b, &mut clk, 200, 1, MS, 10 * MS, 10 * MS, 0);
        let e = b.floor_estimates();
        assert!(!over_floor(e.p_q, b.target_q()));
        let gap = G_ONE - e.g();
        let _ = floor_frames(&b, &mut clk, 1, 1, MS, 10 * MS, 10 * MS, 0);
        assert_eq!(G_ONE - b.floor_estimates().g(), gap - gap.div_ceil(64));
        let _ = floor_frames(&b, &mut clk, 2_000, 1, MS, 10 * MS, 10 * MS, 0);
        assert_eq!(b.floor_estimates().g(), G_ONE);
    }

    #[test]
    fn floor_lines_name_everything_and_stay_short() {
        let mut snap = CarStepSnapshot {
            budget_frames: 400,
            floor_limited: 100,
            floor_under: 7,
            floor_w: 380,
            floor_w_cpu: 95,
            floor_cpu_fail: 3,
            budget_want: 2_000,
            budget_run: 800,
            ..CarStepSnapshot::default()
        };
        snap.pass[PassReason::Budget as usize] = 60;
        let est = FloorEstimates {
            c_q: 16_000,
            w_q: 96_000,
            p_q: 266_666,
            g_loss: G_ONE / 4,
            c_n: 50,
            w_n: 49,
            p_n: 49,
        };
        let line = FloorSuffix {
            snap: &snap,
            floor_fps: 60,
            t_star_q: 266_666,
            est,
            with_share: false,
        }
        .to_string();
        assert_eq!(
            line,
            "; budget floor 60 fps (T* 16.667 ms): floor-limited 100 of 400 frames (25.0%), under the floor 7, budget pass-throughs 60, k want mean 5.00, k run mean 2.00; floor estimates: W_min 6.000 ms, P 16.667 ms, c 1.000 ms, g 0.750 (samples W 49 / P 49, warm true); W_min from CPU 25.0% of 380 samples, CPU failures 3"
        );
        let with_share = FloorSuffix {
            snap: &snap,
            floor_fps: 60,
            t_star_q: 266_666,
            est,
            with_share: true,
        }
        .to_string();
        assert!(!with_share.contains("pass-throughs") && with_share.contains("under the floor 7;"));
        // Every counter and estimate at its maximum.
        let mut max = CarStepSnapshot {
            budget_frames: u64::MAX,
            floor_limited: u64::MAX,
            floor_under: u64::MAX,
            floor_w: u64::MAX,
            floor_w_cpu: u64::MAX,
            floor_cpu_fail: u64::MAX,
            budget_want: u64::MAX,
            budget_run: u64::MAX,
            ..CarStepSnapshot::default()
        };
        max.pass = [u64::MAX; crate::car_step::PASS_REASONS];
        let e = FloorEstimates {
            c_q: u32::MAX,
            w_q: u32::MAX,
            p_q: u32::MAX,
            g_loss: 0,
            c_n: u32::MAX,
            w_n: u32::MAX,
            p_n: u32::MAX,
        };
        let long = FloorSuffix {
            snap: &max,
            floor_fps: MAX_FLOOR_FPS,
            t_star_q: u32::MAX,
            est: e,
            with_share: false,
        }
        .to_string();
        // The `car_step hour` line with the share fields is about 1,000
        // bytes; the floor fields stay well inside the 2,048-byte line.
        assert!(long.len() < 700, "{} bytes: {long}", long.len());
        // The install line.
        let l = FloorInstallLine {
            floor_fps: 60,
            cap_ns: 0,
            t_star_q: target_period_q(60, 0),
            cpu: true,
            share: None,
        }
        .to_string();
        assert!(l.starts_with("car_step floor: 60 fps; T* = max(1 / floor, frame cap period) = 16.667 ms (frame cap off); "), "{l}");
        for part in [
            "k_fit = floor(0.85 x g x (T* - W_min) / c)",
            "(1 + 0.03)",
            "provisional",
            "no share",
            "invariant TSC yes) yes",
            "32 samples",
        ] {
            assert!(l.contains(part), "{part}: {l}");
        }
        let l = FloorInstallLine {
            floor_fps: 60,
            cap_ns: 33_333_333,
            t_star_q: target_period_q(60, 33_333_333),
            cpu: false,
            share: Some(0.3),
        }
        .to_string();
        assert!(
            l.contains("= 33.333 ms (frame cap 33.333 ms)")
                && l.contains("share 0.3 applies too")
                && l.contains("invariant TSC no) no"),
            "{l}"
        );
        assert!(l.len() < 1_000, "{}", l.len());
    }

    #[test]
    fn estimates_lean_to_the_safe_side_under_noise() {
        const MS: u64 = 1_000_000;
        let b = CarBudget::new();
        b.bind(Some(0.5));
        let mut t = 0u64;
        let mut x = 0x1234_5678u32;
        let mut noise = || {
            // xorshift32: deterministic jitter in [-1, 1).
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            f64::from(x) / f64::from(u32::MAX) * 2.0 - 1.0
        };
        for _ in 0..5_000 {
            let car = (1.0 + 0.3 * noise()) * 2.0 * MS as f64;
            let base = (1.0 + 0.3 * noise()) * 8.0 * MS as f64;
            b.observe(&split(2), 0.02, t, t_sub(car as u64));
            t += (car + base) as u64;
        }
        let e = b.estimates();
        // Means: c 1 ms, base 8 ms. The estimates sit on the safe side.
        assert!(e.c_ms() > 1.0 && e.c_ms() < 1.3, "{}", e.c_ms());
        assert!(e.base_ms() < 8.0 && e.base_ms() > 6.5, "{}", e.base_ms());
    }
}
