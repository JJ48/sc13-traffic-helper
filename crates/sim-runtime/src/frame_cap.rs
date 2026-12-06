//! Frame-rate cap for the cartraffic vehicle update (§36.12).
//!
//! **Why.** §36.9 to §36.11 showed that traffic depends on how much game
//! time one frame covers: the car physics takes one step per frame, and
//! uncapped the game runs about 120 frames per second at both Llama and
//! Cheetah. Capping the frame rate is the clean confirmation (Llama at 60
//! frames per second has Cheetah's game time per frame). The game's own
//! `OptionFramerateCap` is ignored, so the cap lives in our vehicle
//! `DtUpdate` hook.
//!
//! **What.** With [`FRAME_CAP_FPS_ENV`] `= n` (`10..=120`), at the end of
//! the hook and only for the cartraffic instance, the main thread waits
//! until at least `1 / n` seconds have passed since the end of the
//! previous cartraffic frame's wait. It writes nothing into the game: it
//! is a pacing tool only. The game then measures a longer real frame and
//! passes a larger `dt` on the next frame by itself.
//!
//! **No wait** on the first frame after arming, when the kill switch is
//! tripped, when disarmed (quiesce, drain), for any other vehicle instance
//! or an unreadable handler, and when the clock looks wrong (it went
//! backwards, or the deadline is more than [`RESYNC_NS`] in the past after
//! a pause or a hitch): the pacer then resynchronises instead of catching
//! up. One wait is never longer than [`MAX_WAIT_NS`].
//!
//! **Wait.** Sleep 1 ms at a time while more than [`SLEEP_MARGIN_NS`]
//! (or the observed sleep length plus 1 ms, whichever is larger) remain,
//! then spin on the monotonic clock to the deadline. The observed sleep
//! length keeps a coarse system timer (15.6 ms) from overshooting the
//! deadline: with such a timer the wait only spins.
//!
//! The decision ([`pace`]) is a pure function; the clock is a trait
//! ([`PaceClock`]) so the host tests, `tests/no_alloc.rs` and the x86
//! round-trip test run the same code as the hook. Atomics only, no
//! allocation, never panics.

use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

use crate::car_step::add64;

/// Environment variable: cap the cartraffic frame rate at `n` frames per
/// second (integer `10..=120`; unset = off).
pub const FRAME_CAP_FPS_ENV: &str = "SC13_FRAME_CAP_FPS";
/// Smallest [`FRAME_CAP_FPS_ENV`] value.
pub const MIN_FPS: u32 = 10;
/// Largest [`FRAME_CAP_FPS_ENV`] value.
pub const MAX_FPS: u32 = 120;
/// Longest single wait, whatever the arithmetic says.
pub const MAX_WAIT_NS: u64 = 200_000_000;
/// A deadline further in the past than this resynchronises (no catch-up).
pub const RESYNC_NS: u64 = 1_000_000_000;
/// Sleep only while more than this remains (then spin).
pub const SLEEP_MARGIN_NS: u64 = 2_000_000;
/// One sleep request.
pub const SLEEP_STEP_NS: u64 = 1_000_000;
/// Ceiling of the observed sleep length.
const SLEEP_EST_MAX_NS: u64 = 50_000_000;
/// `last_end` value meaning "no previous frame".
const NONE: u64 = u64::MAX;

/// Frame cap settings (`fps == None`: off; the hook behaves exactly as
/// without this module).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FrameCapConfig {
    /// Target frames per second (`MIN_FPS..=MAX_FPS`).
    pub fps: Option<u32>,
}

/// An invalid [`FRAME_CAP_FPS_ENV`] (the raw value).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FrameCapEnvError(pub String);

impl core::fmt::Display for FrameCapEnvError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "{FRAME_CAP_FPS_ENV}={:?}: expected an integer in [{MIN_FPS}, {MAX_FPS}]",
            self.0
        )
    }
}

impl FrameCapConfig {
    /// `true` if the cap is wanted.
    #[must_use]
    pub fn requested(&self) -> bool {
        self.fps.is_some()
    }

    /// Reads [`FRAME_CAP_FPS_ENV`] (`get` = variable lookup).
    ///
    /// # Errors
    /// A value that is not an integer in `[MIN_FPS, MAX_FPS]`.
    pub fn from_env(get: impl Fn(&str) -> Option<String>) -> Result<Self, FrameCapEnvError> {
        let Some(v) = get(FRAME_CAP_FPS_ENV) else {
            return Ok(Self::default());
        };
        let fps = v
            .trim()
            .parse::<u32>()
            .ok()
            .filter(|n| (MIN_FPS..=MAX_FPS).contains(n))
            .ok_or(FrameCapEnvError(v))?;
        Ok(Self { fps: Some(fps) })
    }

    /// The target frame period in nanoseconds (`0` when off).
    #[must_use]
    pub fn period_ns(&self) -> u32 {
        self.fps.map_or(0, period_ns)
    }
}

/// `1 / fps` in nanoseconds (`0` for `fps == 0`).
#[must_use]
pub const fn period_ns(fps: u32) -> u32 {
    match 1_000_000_000u32.checked_div(fps) {
        Some(p) => p,
        None => 0,
    }
}

/// What the pacer does with one cartraffic frame ([`pace`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pace {
    /// No previous frame (first frame after arming): no wait.
    First,
    /// The period has already passed: no wait.
    OnTime,
    /// Wait `ns` (at most [`MAX_WAIT_NS`]).
    Wait {
        /// Nanoseconds to wait.
        ns: u64,
    },
    /// The clock looks wrong (backwards, or the deadline is more than
    /// [`RESYNC_NS`] in the past): no wait, restart from now.
    Resync,
}

/// The pacing decision: given `now`, the end of the previous cartraffic
/// frame's wait (`None`: no previous frame) and the target period (all in
/// nanoseconds on one monotonic clock), how long to wait. Pure.
///
/// Never inlined: the hook, the host tests and the x86 round-trip test run
/// the same machine code.
#[inline(never)]
#[must_use]
pub fn pace(now: u64, last_end: Option<u64>, period: u64) -> Pace {
    let Some(last) = last_end else {
        return Pace::First;
    };
    if now < last {
        return Pace::Resync;
    }
    let deadline = last.saturating_add(period);
    if now >= deadline {
        if now - deadline > RESYNC_NS {
            return Pace::Resync;
        }
        return Pace::OnTime;
    }
    Pace::Wait {
        ns: (deadline - now).min(MAX_WAIT_NS),
    }
}

/// The clock of the pacer (live: [`StdPaceClock`]).
pub trait PaceClock {
    /// Monotonic nanoseconds.
    fn now_ns(&mut self) -> u64;
    /// Sleeps about [`SLEEP_STEP_NS`].
    fn sleep_step(&mut self);
}

/// The live clock: [`std::time::Instant`] (`QueryPerformanceCounter` on
/// Windows) from a process-wide origin, and [`std::thread::sleep`].
#[derive(Clone, Copy, Debug, Default)]
pub struct StdPaceClock;

fn origin() -> std::time::Instant {
    static ORIGIN: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    *ORIGIN.get_or_init(std::time::Instant::now)
}

impl PaceClock for StdPaceClock {
    fn now_ns(&mut self) -> u64 {
        let d = std::time::Instant::now().saturating_duration_since(origin());
        u64::try_from(d.as_nanos()).unwrap_or(u64::MAX - 1)
    }

    fn sleep_step(&mut self) {
        std::thread::sleep(std::time::Duration::from_nanos(SLEEP_STEP_NS));
    }
}

/// Waits until `deadline` on `clock`: sleeps while more than
/// `max(SLEEP_MARGIN_NS, sleep_est + 1 ms)` remain, then spins. Returns the
/// updated sleep estimate (the observed length of one sleep, moving towards
/// recent values). Stops at once if the clock runs backwards.
#[inline(never)]
pub fn wait_until(clock: &mut impl PaceClock, deadline: u64, sleep_est: u64) -> u64 {
    let mut est = sleep_est.min(SLEEP_EST_MAX_NS);
    let mut prev = clock.now_ns();
    while prev < deadline {
        let remaining = deadline - prev;
        if remaining > SLEEP_MARGIN_NS.max(est + SLEEP_STEP_NS) {
            clock.sleep_step();
            let now = clock.now_ns();
            if now < prev {
                break;
            }
            let took = (now - prev).min(SLEEP_EST_MAX_NS);
            est = if took >= est {
                took
            } else {
                est - (est - took) / 8
            };
            prev = now;
        } else {
            core::hint::spin_loop();
            let now = clock.now_ns();
            if now < prev {
                break;
            }
            prev = now;
        }
    }
    est
}

/// What one hook call did ([`FrameCap::on_frame`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CapOutcome {
    /// Not armed, kill switch tripped, or not configured: no wait.
    Skipped,
    /// Another vehicle instance, or the handler could not be read.
    NotCar,
    /// A cartraffic frame and what the pacer decided; `wait_ns` is the
    /// time actually waited, `interval_ns` the time since the previous
    /// frame's end (`0` for [`Pace::First`] / [`Pace::Resync`]).
    Car {
        /// The decision.
        pace: Pace,
        /// Nanoseconds waited.
        wait_ns: u64,
        /// Frame period achieved (end to end), when measured.
        interval_ns: u64,
    },
}

impl CapOutcome {
    /// Nanoseconds waited (`0` without a wait).
    #[must_use]
    pub const fn wait_ns(&self) -> u64 {
        match self {
            Self::Car { wait_ns, .. } => *wait_ns,
            _ => 0,
        }
    }
}

/// Lock-free frame cap counters (atomics only).
#[derive(Debug)]
pub struct FrameCapStats {
    capped: AtomicU64,
    no_wait: AtomicU64,
    first: AtomicU64,
    resyncs: AtomicU64,
    skipped: AtomicU64,
    other_calls: AtomicU64,
    wait_ns: AtomicU64,
    intervals: AtomicU64,
    interval_ns: AtomicU64,
}

/// Plain copy of [`FrameCapStats`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FrameCapSnapshot {
    /// Cartraffic frames that waited.
    pub capped: u64,
    /// Cartraffic frames that needed no wait (the period had passed).
    pub no_wait: u64,
    /// First frames after arming (no wait).
    pub first: u64,
    /// Resynchronisations (clock backwards or deadline > 1 s late).
    pub resyncs: u64,
    /// Cartraffic-or-unknown calls skipped (disarmed, tripped).
    pub skipped: u64,
    /// Calls of other vehicle instances or with an unreadable handler.
    pub other_calls: u64,
    /// Total wait, nanoseconds.
    pub wait_ns: u64,
    /// Measured end-to-end frame intervals.
    pub intervals: u64,
    /// Sum of those intervals, nanoseconds.
    pub interval_ns: u64,
}

impl FrameCapSnapshot {
    /// Total wait in microseconds.
    #[must_use]
    pub const fn wait_us(&self) -> u64 {
        self.wait_ns / 1_000
    }

    /// Mean achieved frame period in milliseconds (`0` without intervals).
    #[must_use]
    pub fn mean_period_ms(&self) -> f64 {
        if self.intervals == 0 {
            0.0
        } else {
            self.interval_ns as f64 / 1e6 / self.intervals as f64
        }
    }

    /// Mean wait per capped frame in milliseconds.
    #[must_use]
    pub fn mean_wait_ms(&self) -> f64 {
        if self.capped == 0 {
            0.0
        } else {
            self.wait_ns as f64 / 1e6 / self.capped as f64
        }
    }
}

impl Default for FrameCapStats {
    fn default() -> Self {
        Self::new()
    }
}

impl FrameCapStats {
    /// Zeroed counters.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            capped: AtomicU64::new(0),
            no_wait: AtomicU64::new(0),
            first: AtomicU64::new(0),
            resyncs: AtomicU64::new(0),
            skipped: AtomicU64::new(0),
            other_calls: AtomicU64::new(0),
            wait_ns: AtomicU64::new(0),
            intervals: AtomicU64::new(0),
            interval_ns: AtomicU64::new(0),
        }
    }

    /// Records one hook call. Never inlined, and every 64-bit add goes
    /// through [`add64`] (see [`crate::car_step::CarStepStats::record`]).
    #[inline(never)]
    pub fn record(&self, out: &CapOutcome) {
        match *out {
            CapOutcome::Skipped => add64(&self.skipped, 1),
            CapOutcome::NotCar => add64(&self.other_calls, 1),
            CapOutcome::Car {
                pace,
                wait_ns,
                interval_ns,
            } => {
                match pace {
                    Pace::First => add64(&self.first, 1),
                    Pace::Resync => add64(&self.resyncs, 1),
                    Pace::OnTime => add64(&self.no_wait, 1),
                    Pace::Wait { .. } => add64(&self.capped, 1),
                }
                add64(&self.wait_ns, wait_ns);
                if matches!(pace, Pace::OnTime | Pace::Wait { .. }) {
                    add64(&self.intervals, 1);
                    add64(&self.interval_ns, interval_ns);
                }
            }
        }
    }

    /// Current values (each read independently).
    #[must_use]
    pub fn snapshot(&self) -> FrameCapSnapshot {
        let l = |c: &AtomicU64| c.load(Ordering::Relaxed);
        FrameCapSnapshot {
            capped: l(&self.capped),
            no_wait: l(&self.no_wait),
            first: l(&self.first),
            resyncs: l(&self.resyncs),
            skipped: l(&self.skipped),
            other_calls: l(&self.other_calls),
            wait_ns: l(&self.wait_ns),
            intervals: l(&self.intervals),
            interval_ns: l(&self.interval_ns),
        }
    }

    /// Zeroes every counter.
    pub fn reset(&self) {
        for c in [
            &self.capped,
            &self.no_wait,
            &self.first,
            &self.resyncs,
            &self.skipped,
            &self.other_calls,
            &self.wait_ns,
            &self.intervals,
            &self.interval_ns,
        ] {
            c.store(0, Ordering::Relaxed);
        }
    }
}

/// Arm state, period, cartraffic handler, pacing state and counters.
#[derive(Debug)]
pub struct FrameCap {
    period_ns: AtomicU32,
    armed: AtomicBool,
    car_handler: AtomicU32,
    last_end: AtomicU64,
    sleep_est_ns: AtomicU64,
    /// §36.38: the wait of the last cartraffic frame (ns, saturated; `0`
    /// without a wait). Load / store only.
    last_wait_ns: AtomicU32,
    /// Counters.
    pub stats: FrameCapStats,
}

impl Default for FrameCap {
    fn default() -> Self {
        Self::new()
    }
}

impl FrameCap {
    /// Unbound (`period 0`), disarmed.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            period_ns: AtomicU32::new(0),
            armed: AtomicBool::new(false),
            car_handler: AtomicU32::new(0),
            last_end: AtomicU64::new(NONE),
            sleep_est_ns: AtomicU64::new(0),
            last_wait_ns: AtomicU32::new(0),
            stats: FrameCapStats::new(),
        }
    }

    /// Binds the cartraffic handler ID and the target (does not arm).
    pub fn bind(&self, car_handler: u32, fps: u32) {
        self.car_handler.store(car_handler, Ordering::Relaxed);
        self.last_end.store(NONE, Ordering::Relaxed);
        self.period_ns.store(period_ns(fps), Ordering::Release);
    }

    /// Target period in nanoseconds; `0` = not configured (the hook's one
    /// atomic load: the plain path).
    #[must_use]
    pub fn period_ns(&self) -> u32 {
        self.period_ns.load(Ordering::Acquire)
    }

    /// Target frames per second (`0` when not configured).
    #[must_use]
    pub fn fps(&self) -> u32 {
        1_000_000_000u32.checked_div(self.period_ns()).unwrap_or(0)
    }

    /// Forgets the period (drain): the hook is back to the plain path.
    pub fn unbind(&self) {
        self.disarm();
        self.period_ns.store(0, Ordering::Release);
    }

    /// §36.38: the wait the last cartraffic frame made (ns; `0` without a
    /// wait, when skipped, disarmed or unbound). The car-step floor reads it
    /// at the next slot-37 call: the wait lies inside the period between
    /// two slot-37 entries. One atomic load.
    #[must_use]
    pub fn last_wait_ns(&self) -> u32 {
        self.last_wait_ns.load(Ordering::Relaxed)
    }

    /// Arms the cap; the next cartraffic frame does not wait.
    pub fn arm(&self) {
        self.last_wait_ns.store(0, Ordering::Relaxed);
        self.last_end.store(NONE, Ordering::Relaxed);
        self.armed.store(true, Ordering::Release);
    }

    /// Disarms: no call waits from now on.
    pub fn disarm(&self) {
        self.armed.store(false, Ordering::Release);
        self.last_end.store(NONE, Ordering::Relaxed);
        self.last_wait_ns.store(0, Ordering::Relaxed);
    }

    /// `true` while armed.
    #[must_use]
    pub fn is_armed(&self) -> bool {
        self.armed.load(Ordering::Acquire)
    }

    /// Current sleep estimate (nanoseconds).
    #[must_use]
    pub fn sleep_est_ns(&self) -> u64 {
        self.sleep_est_ns.load(Ordering::Relaxed)
    }

    /// Paces one hook call of the instance with handler ID `handler` (`0`
    /// = unreadable) and records it. Waits only for the cartraffic
    /// instance while armed and not `tripped`. Main thread only. Never
    /// inlined (one copy per clock type, the one the tests run).
    #[inline(never)]
    pub fn on_frame(&self, handler: u32, tripped: bool, clock: &mut impl PaceClock) -> CapOutcome {
        let out = self.decide_and_wait(handler, tripped, clock);
        self.stats.record(&out);
        out
    }

    fn decide_and_wait(
        &self,
        handler: u32,
        tripped: bool,
        clock: &mut impl PaceClock,
    ) -> CapOutcome {
        let period = self.period_ns();
        if period == 0 || !self.is_armed() || tripped {
            // A later re-arm (or an untripped manual switch) starts fresh.
            self.last_end.store(NONE, Ordering::Relaxed);
            self.last_wait_ns.store(0, Ordering::Relaxed);
            return CapOutcome::Skipped;
        }
        let car = self.car_handler.load(Ordering::Relaxed);
        if handler == 0 || handler != car {
            return CapOutcome::NotCar;
        }
        let now = clock.now_ns();
        let last = match self.last_end.load(Ordering::Relaxed) {
            NONE => None,
            l => Some(l),
        };
        let p = pace(now, last, u64::from(period));
        let (end, wait_ns) = match p {
            Pace::First | Pace::Resync | Pace::OnTime => (now, 0),
            Pace::Wait { ns } => {
                let est = wait_until(clock, now.saturating_add(ns), self.sleep_est_ns());
                self.sleep_est_ns.store(est, Ordering::Relaxed);
                let end = clock.now_ns().max(now);
                (end, end - now)
            }
        };
        self.last_end.store(end.min(NONE - 1), Ordering::Relaxed);
        self.last_wait_ns.store(
            u32::try_from(wait_ns).unwrap_or(u32::MAX),
            Ordering::Relaxed,
        );
        let interval_ns = match (p, last) {
            (Pace::OnTime | Pace::Wait { .. }, Some(l)) => end.saturating_sub(l),
            _ => 0,
        };
        CapOutcome::Car {
            pace: p,
            wait_ns,
            interval_ns,
        }
    }
}

/// The live frame cap of the runtime (vehicle `DtUpdate` hook).
pub static FRAME_CAP: FrameCap = FrameCap::new();

#[cfg(test)]
mod tests {
    use super::*;

    const CAR: u32 = 0x54AB_DF8C;
    const MS: u64 = 1_000_000;

    /// A fake clock: each `now_ns` advances by `tick`, each sleep by
    /// `sleep` (a coarse timer when large).
    struct Fake {
        t: u64,
        tick: u64,
        sleep: u64,
        sleeps: u32,
        reads: u32,
    }

    impl Fake {
        fn new(t: u64, tick: u64, sleep: u64) -> Self {
            Self {
                t,
                tick,
                sleep,
                sleeps: 0,
                reads: 0,
            }
        }
    }

    impl PaceClock for Fake {
        fn now_ns(&mut self) -> u64 {
            self.t += self.tick;
            self.reads += 1;
            self.t
        }
        fn sleep_step(&mut self) {
            self.t += self.sleep;
            self.sleeps += 1;
        }
    }

    fn cfg(v: Option<&str>) -> Result<FrameCapConfig, FrameCapEnvError> {
        FrameCapConfig::from_env(|k| {
            assert_eq!(k, FRAME_CAP_FPS_ENV);
            v.map(str::to_string)
        })
    }

    #[test]
    fn env_parses_the_range_and_rejects_the_rest() {
        assert_eq!(cfg(None).unwrap(), FrameCapConfig { fps: None });
        assert!(!cfg(None).unwrap().requested());
        assert_eq!(cfg(None).unwrap().period_ns(), 0);
        assert_eq!(cfg(Some("10")).unwrap().fps, Some(10));
        assert_eq!(cfg(Some(" 60 ")).unwrap().fps, Some(60));
        assert_eq!(cfg(Some("120")).unwrap().fps, Some(120));
        assert_eq!(cfg(Some("60")).unwrap().period_ns(), 16_666_666);
        assert_eq!(cfg(Some("100")).unwrap().period_ns(), 10_000_000);
        for bad in ["9", "121", "0", "60.0", "-60", "", "x", "1e2"] {
            let e = cfg(Some(bad)).unwrap_err();
            assert_eq!(e, FrameCapEnvError(bad.to_string()));
            assert!(e.to_string().contains(FRAME_CAP_FPS_ENV), "{e}");
        }
        assert_eq!(period_ns(0), 0);
    }

    #[test]
    fn pace_covers_first_on_time_wait_resync_and_the_bound() {
        let p = 16 * MS;
        assert_eq!(pace(5, None, p), Pace::First);
        // Clock backwards.
        assert_eq!(pace(99, Some(100), p), Pace::Resync);
        // Exactly at / past the deadline.
        assert_eq!(pace(100 + p, Some(100), p), Pace::OnTime);
        assert_eq!(pace(100 + p + 500 * MS, Some(100), p), Pace::OnTime);
        assert_eq!(pace(100 + p + 1_000 * MS, Some(100), p), Pace::OnTime);
        // More than a second late: resync, no catch-up.
        assert_eq!(pace(100 + p + 1_000 * MS + 1, Some(100), p), Pace::Resync);
        // Inside the period.
        assert_eq!(pace(100, Some(100), p), Pace::Wait { ns: p });
        assert_eq!(pace(100 + 6 * MS, Some(100), p), Pace::Wait { ns: 10 * MS });
        assert_eq!(pace(100 + p - 1, Some(100), p), Pace::Wait { ns: 1 });
        // The 200 ms bound, whatever the period.
        assert_eq!(pace(0, Some(0), 5_000 * MS), Pace::Wait { ns: MAX_WAIT_NS });
        assert_eq!(pace(0, Some(0), u64::MAX), Pace::Wait { ns: MAX_WAIT_NS });
        // No overflow near the top of the clock: below it the wait is exact,
        // at it the deadline saturates and nothing waits.
        assert_eq!(
            pace(u64::MAX - p, Some(u64::MAX - p - 1), p),
            Pace::Wait { ns: p - 1 }
        );
        assert_eq!(pace(u64::MAX, Some(u64::MAX - 1), p), Pace::OnTime);
        // Zero period never waits.
        assert_eq!(pace(100, Some(100), 0), Pace::OnTime);
    }

    #[test]
    fn wait_sleeps_then_spins_to_the_deadline() {
        // Fine timer: sleeps until ~2 ms remain, then spins.
        let mut c = Fake::new(0, 10_000, MS);
        let est = wait_until(&mut c, 10 * MS, 0);
        assert!(c.t >= 10 * MS && c.t < 10 * MS + 20_000, "{}", c.t);
        assert!(c.sleeps >= 6 && c.sleeps <= 8, "{}", c.sleeps);
        assert!((MS..MS + 20_000).contains(&est), "{est}");
        // Coarse 15.6 ms timer, once learned: never sleeps past a 10 ms
        // deadline, spins instead.
        let mut c = Fake::new(0, 10_000, 15_600_000);
        let est = wait_until(&mut c, 10 * MS, 15_600_000);
        assert_eq!(c.sleeps, 0);
        assert!(c.t >= 10 * MS && c.t < 10 * MS + 20_000);
        assert!(est >= 15_000_000);
        // Unlearned coarse timer: one overshooting sleep, then learned.
        let mut c = Fake::new(0, 10_000, 15_600_000);
        let est = wait_until(&mut c, 10 * MS, 0);
        assert_eq!(c.sleeps, 1);
        assert!(est >= 15_000_000);
        // Already past: no sleep, no spin beyond one read.
        let mut c = Fake::new(20 * MS, 10_000, MS);
        let _ = wait_until(&mut c, 10 * MS, 0);
        assert_eq!((c.sleeps, c.reads), (0, 1));
    }

    #[test]
    fn wait_stops_on_a_backwards_clock() {
        struct Back(u64);
        impl PaceClock for Back {
            fn now_ns(&mut self) -> u64 {
                self.0 = self.0.saturating_sub(1);
                self.0
            }
            fn sleep_step(&mut self) {}
        }
        let mut c = Back(100);
        let _ = wait_until(&mut c, 10 * MS, 0);
        assert_eq!(c.0, 98);
    }

    #[test]
    fn on_frame_waits_for_cartraffic_only_and_follows_arm_and_kill() {
        let fc = FrameCap::new();
        let mut c = Fake::new(1_000 * MS, 1_000, MS);
        // Unbound: skipped.
        assert_eq!(fc.on_frame(CAR, false, &mut c), CapOutcome::Skipped);
        fc.bind(CAR, 100);
        assert_eq!(fc.fps(), 100);
        // Bound, disarmed.
        assert_eq!(fc.on_frame(CAR, false, &mut c), CapOutcome::Skipped);
        fc.arm();
        // First frame after arming: no wait.
        let o = fc.on_frame(CAR, false, &mut c);
        assert!(matches!(
            o,
            CapOutcome::Car {
                pace: Pace::First,
                wait_ns: 0,
                ..
            }
        ));
        // Other instances and unreadable handlers never wait.
        assert_eq!(fc.on_frame(0xCAD3_7BD0, false, &mut c), CapOutcome::NotCar);
        assert_eq!(fc.on_frame(0, false, &mut c), CapOutcome::NotCar);
        // 3 ms of engine work, then the next frame waits ~7 ms.
        c.t += 3 * MS;
        let t0 = c.t;
        let o = fc.on_frame(CAR, false, &mut c);
        let CapOutcome::Car {
            pace: Pace::Wait { ns },
            wait_ns,
            interval_ns,
        } = o
        else {
            panic!("{o:?}");
        };
        assert!(ns > 6 * MS && ns < 7 * MS, "{ns}");
        assert!(wait_ns >= ns && wait_ns < ns + 50_000, "{wait_ns}");
        assert!((10 * MS..10 * MS + 50_000).contains(&interval_ns));
        assert!(c.t - t0 >= ns);
        // §36.38: the last wait is readable until the next cartraffic
        // frame; another instance does not change it.
        assert_eq!(u64::from(fc.last_wait_ns()), wait_ns);
        assert_eq!(fc.on_frame(0xCAD3_7BD0, false, &mut c), CapOutcome::NotCar);
        assert_eq!(u64::from(fc.last_wait_ns()), wait_ns);
        // A slow frame: no wait.
        c.t += 15 * MS;
        let o = fc.on_frame(CAR, false, &mut c);
        assert_eq!(fc.last_wait_ns(), 0);
        assert!(matches!(
            o,
            CapOutcome::Car {
                pace: Pace::OnTime,
                wait_ns: 0,
                ..
            }
        ));
        // A pause of 5 s: resync, no catch-up.
        c.t += 5_000 * MS;
        let o = fc.on_frame(CAR, false, &mut c);
        assert!(matches!(
            o,
            CapOutcome::Car {
                pace: Pace::Resync,
                wait_ns: 0,
                ..
            }
        ));
        // Kill switch: no wait, and the frame after it does not wait either.
        assert_eq!(fc.on_frame(CAR, true, &mut c), CapOutcome::Skipped);
        let o = fc.on_frame(CAR, false, &mut c);
        assert!(matches!(
            o,
            CapOutcome::Car {
                pace: Pace::First,
                ..
            }
        ));
        // Disarm (quiesce / drain): no last wait either.
        fc.disarm();
        assert_eq!(fc.last_wait_ns(), 0);
        assert_eq!(fc.on_frame(CAR, false, &mut c), CapOutcome::Skipped);
        fc.arm();
        let o = fc.on_frame(CAR, false, &mut c);
        assert!(matches!(
            o,
            CapOutcome::Car {
                pace: Pace::First,
                ..
            }
        ));
        let s = fc.stats.snapshot();
        assert_eq!(
            (
                s.capped,
                s.no_wait,
                s.first,
                s.resyncs,
                s.skipped,
                s.other_calls
            ),
            (1, 1, 3, 1, 4, 3)
        );
        assert_eq!(s.intervals, 2);
        assert!(
            s.wait_us() >= 6_000 && s.wait_us() < 7_100,
            "{}",
            s.wait_us()
        );
        assert!(s.mean_period_ms() > 10.0);
        assert!(s.mean_wait_ms() > 6.0);
        fc.unbind();
        assert_eq!((fc.period_ns(), fc.fps(), fc.is_armed()), (0, 0, false));
        assert_eq!(fc.on_frame(CAR, false, &mut c), CapOutcome::Skipped);
        fc.stats.reset();
        assert_eq!(fc.stats.snapshot(), FrameCapSnapshot::default());
        assert_eq!(FrameCapSnapshot::default().mean_period_ms(), 0.0);
        assert_eq!(FrameCapSnapshot::default().mean_wait_ms(), 0.0);
    }

    #[test]
    fn steady_frames_settle_on_the_target_period() {
        let fc = FrameCap::new();
        fc.bind(CAR, 60);
        fc.arm();
        let mut c = Fake::new(0, 5_000, MS);
        for _ in 0..600 {
            // 4 ms of engine work per frame (an uncapped ~250 fps).
            c.t += 4 * MS;
            let _ = fc.on_frame(CAR, false, &mut c);
        }
        let s = fc.stats.snapshot();
        assert_eq!((s.capped, s.first), (599, 1));
        let period = s.mean_period_ms();
        assert!((16.666..16.72).contains(&period), "{period}");
        // ~12.7 ms of the 16.7 ms period is the cap wait.
        assert!(
            (s.mean_wait_ms() - 12.67).abs() < 0.1,
            "{}",
            s.mean_wait_ms()
        );
    }

    #[test]
    fn the_real_clock_waits_at_least_the_periods() {
        let fc = FrameCap::new();
        fc.bind(CAR, 100);
        fc.arm();
        let mut c = StdPaceClock;
        let t0 = std::time::Instant::now();
        for _ in 0..6 {
            let _ = fc.on_frame(CAR, false, &mut c);
        }
        let el = t0.elapsed();
        let s = fc.stats.snapshot();
        assert_eq!(s.first, 1);
        assert_eq!(s.capped + s.no_wait, 5);
        assert!(el >= std::time::Duration::from_millis(50), "{el:?}");
        // Generous: a loaded CI host may oversleep.
        assert!(el < std::time::Duration::from_millis(500), "{el:?}");
    }
}
