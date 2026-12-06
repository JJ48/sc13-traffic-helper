//! §36.34 An emulated slow CPU for the car step (`SC13_CAR_STEP_PAD=<m>`).
//!
//! **Why.** `SC13_CAR_STEP_MAX` and the time budget `SC13_CAR_STEP_SHARE`
//! must be tested where the car step is the bottleneck (a large city or a
//! slow CPU). The test machine is too fast for the test city: the budget
//! never binds.
//!
//! **Rule.** After every car call of the cartraffic instance, the slot-37
//! stub busy-waits until `m` times the measured duration of that call has
//! passed since the call started:
//! - each car sub-step it runs (each piece of a split or max-step plan, a
//!   §36.33 two-rate piece as a whole: the call of `0x736080`);
//! - each pass-through call of the original slot 37 (the whole call: the
//!   engine's own sub-steps and slot 63 inside it);
//! - the slot-63 call of a split frame (so that the whole slot 37 is `m`
//!   times slower in every arm, the pass-through arm included).
//!
//! The wait spins on the clock the stub already times with
//! (`std::time::Instant`, `QueryPerformanceCounter` on Windows): no sleep,
//! no yield, no lock, no allocation. The padded duration is what the stub
//! records, so the timing lines, the §36.14 budget estimators (the sub-step
//! cost `c` and the frame period) and the frame all see a car step that is
//! `m` times slower. The §36.32 part timers read `rdtsc` around the call
//! before the wait: they do not include the pad.
//!
//! **Guards.** A measured duration of `0` or above [`MAX_MEASURED_NS`] is
//! not padded (counted). The kill switch, a disarm or a quiesce: not padded
//! (pass-through), checked before every call.
//!
//! Everything here is portable and allocation-free; the live calls are in
//! `runtime::x86::LiveCarStepCalls`.

use core::sync::atomic::{AtomicPtr, AtomicU32, AtomicU64, Ordering};

use crate::car_step::{CarStepPlan, add64};

/// Environment variable: an integer `m` in `[1, 64]` (`1` = off). Needs a
/// car step mode; not valid with `SC13_CAR_STEP_EXTRA`.
pub const CAR_STEP_PAD_ENV: &str = "SC13_CAR_STEP_PAD";
/// The largest factor.
pub const MAX_PAD: u32 = 64;
/// A measured duration above this (ns) is not padded (a hitch, a load).
pub const MAX_MEASURED_NS: u64 = 250_000_000;

/// Why a call was not padded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Guard {
    /// The measured duration is 0.
    Zero,
    /// The measured duration is above [`MAX_MEASURED_NS`].
    Long,
}

/// The time (ns since the call's start) to wait until for a call that took
/// `measured` ns with factor `m` (`m >= 2`): `m · measured`.
///
/// # Errors
/// [`Guard::Zero`] for `0`, [`Guard::Long`] above [`MAX_MEASURED_NS`].
pub const fn target_ns(m: u32, measured: u64) -> Result<u64, Guard> {
    if measured == 0 {
        return Err(Guard::Zero);
    }
    if measured > MAX_MEASURED_NS {
        return Err(Guard::Long);
    }
    // At most 64 · 250 ms: no overflow.
    Ok(measured * m as u64)
}

/// Spins until `elapsed()` (ns since the call's start) reaches `target`;
/// returns the last reading (at least `last`, the reading that measured
/// the call). Stops at once if the clock runs backwards.
#[inline]
pub fn spin_until(target: u64, mut last: u64, mut elapsed: impl FnMut() -> u64) -> u64 {
    while last < target {
        let e = elapsed();
        if e < last {
            break;
        }
        last = e;
        core::hint::spin_loop();
    }
    last
}

/// The kind of a padded call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PadKind {
    /// A car sub-step the stub runs (a piece).
    Piece,
    /// A pass-through call of the original slot 37.
    Pass,
    /// The slot-63 call of a split frame.
    Cost,
}

/// The pad of one slot-37 call (plain locals of the stub; folded once).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PadFrame {
    /// The factor for this call (`0` = no pad).
    pub m: u32,
    /// A cartraffic call with the pad active.
    pub frame: bool,
    /// A cartraffic call with the pad configured that passed through for
    /// the kill switch, a disarm, a failed check, a bypassed gate or a
    /// planning panic: not padded.
    pub dead_frame: bool,
    /// Padded sub-steps the stub ran.
    pub pieces: u32,
    /// Padded pass-through calls.
    pub passes: u32,
    /// Padded slot-63 calls.
    pub costs: u32,
    /// Calls not padded: measured 0.
    pub zero: u32,
    /// Calls not padded: measured above [`MAX_MEASURED_NS`].
    pub long: u32,
    /// Calls not padded: a disarm or the kill switch during the call.
    pub dead_calls: u32,
    /// The measured durations of the padded calls (ns).
    pub measured_ns: u64,
    /// Their durations with the pad (ns).
    pub padded_ns: u64,
}

impl PadFrame {
    /// No pad.
    pub const OFF: Self = Self {
        m: 0,
        frame: false,
        dead_frame: false,
        pieces: 0,
        passes: 0,
        costs: 0,
        zero: 0,
        long: 0,
        dead_calls: 0,
        measured_ns: 0,
        padded_ns: 0,
    };

    /// The pad of a slot-37 call with `plan` and the bound factor `m`
    /// (`< 2` = off): the cartraffic plans the §36.32 buckets count (not a
    /// pass-through for the kill switch, a disarm, a failed check, a
    /// bypassed gate or a planning panic; those are dead frames).
    #[must_use]
    pub const fn of(m: u32, plan: &CarStepPlan) -> Self {
        if m < 2 || !plan.car {
            return Self::OFF;
        }
        if crate::substep_probe::counts(plan) {
            Self {
                m,
                frame: true,
                ..Self::OFF
            }
        } else {
            Self {
                dead_frame: true,
                ..Self::OFF
            }
        }
    }

    /// After a call of `kind` that took `measured` ns: spins until `m ·
    /// measured` ns have passed since its start (`elapsed` = ns since the
    /// start), counts, and returns the duration the stub records (the
    /// padded one, or `measured` when not padded). `live`: the hook is
    /// armed and the kill switch clear.
    #[inline]
    pub fn after(
        &mut self,
        kind: PadKind,
        measured: u64,
        live: bool,
        elapsed: impl FnMut() -> u64,
    ) -> u64 {
        if self.m == 0 {
            return measured;
        }
        if !live {
            self.dead_calls = self.dead_calls.saturating_add(1);
            return measured;
        }
        let target = match target_ns(self.m, measured) {
            Ok(t) => t,
            Err(Guard::Zero) => {
                self.zero = self.zero.saturating_add(1);
                return measured;
            }
            Err(Guard::Long) => {
                self.long = self.long.saturating_add(1);
                return measured;
            }
        };
        let total = spin_until(target, measured, elapsed);
        let n = match kind {
            PadKind::Piece => &mut self.pieces,
            PadKind::Pass => &mut self.passes,
            PadKind::Cost => &mut self.costs,
        };
        *n = n.saturating_add(1);
        self.measured_ns = self.measured_ns.saturating_add(measured);
        self.padded_ns = self.padded_ns.saturating_add(total);
        total
    }
}

// ---------------------------------------------------------------------------
// Totals and lines.

/// 64-bit totals.
#[derive(Debug)]
pub struct PadStats {
    frames: AtomicU64,
    dead_frames: AtomicU64,
    pieces: AtomicU64,
    passes: AtomicU64,
    costs: AtomicU64,
    zero: AtomicU64,
    long: AtomicU64,
    dead_calls: AtomicU64,
    measured_ns: AtomicU64,
    padded_ns: AtomicU64,
}

impl Default for PadStats {
    fn default() -> Self {
        Self::new()
    }
}

/// A copy of [`PadStats`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PadSnapshot {
    /// Cartraffic calls with the pad active.
    pub frames: u64,
    /// Cartraffic calls not padded (kill switch, disarm, failed check,
    /// gate, panic).
    pub dead_frames: u64,
    /// Padded sub-steps.
    pub pieces: u64,
    /// Padded pass-through calls.
    pub passes: u64,
    /// Padded slot-63 calls.
    pub costs: u64,
    /// Not padded: measured 0.
    pub zero: u64,
    /// Not padded: measured above 250 ms.
    pub long: u64,
    /// Not padded: a disarm or the kill switch during the frame.
    pub dead_calls: u64,
    /// Measured ns of the padded calls.
    pub measured_ns: u64,
    /// Their padded ns.
    pub padded_ns: u64,
}

impl PadSnapshot {
    /// `self - base` (saturating).
    #[must_use]
    pub fn since(&self, b: &Self) -> Self {
        Self {
            frames: self.frames.saturating_sub(b.frames),
            dead_frames: self.dead_frames.saturating_sub(b.dead_frames),
            pieces: self.pieces.saturating_sub(b.pieces),
            passes: self.passes.saturating_sub(b.passes),
            costs: self.costs.saturating_sub(b.costs),
            zero: self.zero.saturating_sub(b.zero),
            long: self.long.saturating_sub(b.long),
            dead_calls: self.dead_calls.saturating_sub(b.dead_calls),
            measured_ns: self.measured_ns.saturating_sub(b.measured_ns),
            padded_ns: self.padded_ns.saturating_sub(b.padded_ns),
        }
    }
}

impl PadStats {
    /// Zeroed.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            frames: AtomicU64::new(0),
            dead_frames: AtomicU64::new(0),
            pieces: AtomicU64::new(0),
            passes: AtomicU64::new(0),
            costs: AtomicU64::new(0),
            zero: AtomicU64::new(0),
            long: AtomicU64::new(0),
            dead_calls: AtomicU64::new(0),
            measured_ns: AtomicU64::new(0),
            padded_ns: AtomicU64::new(0),
        }
    }

    /// Folds one slot-37 call. Never inlined; every 64-bit add goes through
    /// [`add64`]; zero values add nothing.
    #[inline(never)]
    pub fn record_frame(&self, p: &PadFrame) {
        for (c, v) in [
            (&self.frames, u64::from(p.frame)),
            (&self.dead_frames, u64::from(p.dead_frame)),
            (&self.pieces, u64::from(p.pieces)),
            (&self.passes, u64::from(p.passes)),
            (&self.costs, u64::from(p.costs)),
            (&self.zero, u64::from(p.zero)),
            (&self.long, u64::from(p.long)),
            (&self.dead_calls, u64::from(p.dead_calls)),
            (&self.measured_ns, p.measured_ns),
            (&self.padded_ns, p.padded_ns),
        ] {
            if v != 0 {
                add64(c, v);
            }
        }
    }

    /// The totals.
    #[must_use]
    pub fn snapshot(&self) -> PadSnapshot {
        let l = |c: &AtomicU64| c.load(Ordering::Relaxed);
        PadSnapshot {
            frames: l(&self.frames),
            dead_frames: l(&self.dead_frames),
            pieces: l(&self.pieces),
            passes: l(&self.passes),
            costs: l(&self.costs),
            zero: l(&self.zero),
            long: l(&self.long),
            dead_calls: l(&self.dead_calls),
            measured_ns: l(&self.measured_ns),
            padded_ns: l(&self.padded_ns),
        }
    }

    /// Zeroes everything.
    pub fn reset(&self) {
        for c in [
            &self.frames,
            &self.dead_frames,
            &self.pieces,
            &self.passes,
            &self.costs,
            &self.zero,
            &self.long,
            &self.dead_calls,
            &self.measured_ns,
            &self.padded_ns,
        ] {
            c.store(0, Ordering::Relaxed);
        }
    }
}

/// Milliseconds of `ns` with three decimals.
struct Ms(u64);

impl core::fmt::Display for Ms {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{:.3} ms", self.0 as f64 / 1e6)
    }
}

/// The body of the `car_step pad` lines (factor `.1`).
pub struct PadLine<'a>(pub &'a PadSnapshot, pub u32);

impl core::fmt::Display for PadLine<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let s = self.0;
        write!(
            f,
            "factor {}; frames {} (not padded: kill switch / disarm / failed check frames {}); padded: sub-steps {}, pass-throughs {}, slot 63 {}; measured {}, padded to {} (waited {}, ",
            self.1,
            s.frames,
            s.dead_frames,
            s.pieces,
            s.passes,
            s.costs,
            Ms(s.measured_ns),
            Ms(s.padded_ns),
            Ms(s.padded_ns.saturating_sub(s.measured_ns)),
        )?;
        if s.measured_ns == 0 {
            f.write_str("x n/a)")?;
        } else {
            write!(f, "x {:.3})", s.padded_ns as f64 / s.measured_ns as f64)?;
        }
        write!(
            f,
            "; not padded: measured 0 {}, above 250 ms {}, after a disarm or the kill switch {}",
            s.zero, s.long, s.dead_calls
        )
    }
}

/// The install line (factor `.0`).
pub struct InstallLine(pub u32);

impl core::fmt::Display for InstallLine {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "car_step pad: factor {m} (an emulated CPU {m} times slower at the car step); after every car call of the cartraffic instance (each sub-step of a split or max-step plan, a two-rate piece as a whole, the whole original of a pass-through with slot 63 inside it, and the slot-63 call of a split frame) the slot-37 stub spins on the clock it times with (std Instant = QueryPerformanceCounter) until {m} x the call's measured duration has passed since its start; no sleep, no yield, no lock, no allocation; the timing lines, the budget estimators (sub-step cost c, frame period) and the frame see the padded time; the part timers (rdtsc, SC13_CAR_STEP_PART_TIME) and the census do not; not padded: a measured 0 or above {} ms (counted), the kill switch, a disarm or a quiesce (pass-through); not emulated: the rest of the frame, the memory effects of a large city, more cars; NOT pure vanilla: the frame is longer and the engine takes a larger dt",
            MAX_MEASURED_NS / 1_000_000,
            m = self.0
        )
    }
}

// ---------------------------------------------------------------------------
// Live state.

/// The bound factor (`0` = off).
pub static FACTOR: AtomicU32 = AtomicU32::new(0);
/// The live totals.
pub static STATS: PadStats = PadStats::new();

/// A cell that is never tripped (the default target of [`KILL_CELL`]).
static NEVER_TRIPPED: AtomicU32 = AtomicU32::new(0);
/// The kill switch's reason word, as the stub reads it before each call.
static KILL_CELL: AtomicPtr<AtomicU32> =
    AtomicPtr::new(&NEVER_TRIPPED as *const AtomicU32 as *mut AtomicU32);

/// Binds the kill switch's reason word.
pub fn bind_kill(cell: &'static AtomicU32) {
    KILL_CELL.store(core::ptr::from_ref(cell).cast_mut(), Ordering::Release);
}

/// `true` if the bound kill switch is tripped.
#[must_use]
pub fn kill_tripped() -> bool {
    let p = KILL_CELL.load(Ordering::Acquire);
    // SAFETY: always a pointer to a `'static` cell.
    unsafe { &*p }.load(Ordering::Acquire) != 0
}

/// `true` if a call may be padded now: the car step hook is armed and the
/// kill switch clear (a quiesce disarms the hook).
#[must_use]
pub fn live_ok() -> bool {
    crate::car_step::CAR_STEP.is_armed() && !kill_tripped()
}

/// The bound factor (one atomic load; `0` = off).
#[must_use]
pub fn factor() -> u32 {
    FACTOR.load(Ordering::Acquire)
}

/// Binds factor `m` (`< 2` = off) and clears the totals.
pub fn bind(m: u32) {
    STATS.reset();
    FACTOR.store(if m >= 2 { m.min(MAX_PAD) } else { 0 }, Ordering::Release);
}

/// Drain: off (the totals stay for the drain line).
pub fn unbind() {
    FACTOR.store(0, Ordering::Release);
}

#[cfg(test)]
mod tests;
