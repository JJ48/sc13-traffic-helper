//! §36.27 alternating blocks: switch the session's change ON and OFF in
//! short blocks of game time inside one run, and measure each phase on its
//! own.
//!
//! **Why.** Two runs from the same save differ by about ±2.5 % in traffic
//! speed, and the effects under test are about 3 %. Adjacent blocks of one
//! run see the same city, the same hour and the same demand. Unlike the
//! §36.25 car groups, a block switches the change for every car and for the
//! whole frame (a second car sub-step, for example).
//!
//! **Settings.** [`ALT_BLOCK_MIN_ENV`] `= n`, an integer in `5..=120` (game
//! minutes; unset = off, nothing changes); [`ALT_PHASE_ENV`] `= 0 | 1`
//! (default `1`; rejected without [`ALT_BLOCK_MIN_ENV`]).
//!
//! **Phase rule** ([`is_on`]): `on = ((m / n) & 1) == phase`, `m` = the
//! absolute game minute (`sim + 0x17a0`, the counter of the hourly lines).
//!
//! **Phase state** ([`AltState`], static [`ALT`]). The slot-8 hook
//! evaluates the phase ONCE per cartraffic frame, before the cartraffic
//! original, through the reader of the hourly window
//! ([`crate::car_step::GameClock::read_frame`]); an unreadable minute makes
//! the frame OFF and is counted (`unreadable`). Every hook body of that
//! frame then reads the one word [`AltState::is_off`] (a plain load). In
//! an OFF block the slot-37 stub runs the plain pass-through (reason
//! `alt_off`) where it would split, and every horizon reader keeps the
//! game's horizon (skip `alt off`, decided first). An ON block is exactly
//! today's behaviour. Without the setting [`AltState::is_off`] is always
//! `false`.
//!
//! Counters (64-bit, every add through [`crate::car_step::add64`]): frames
//! per phase, phase switches, unreadable frames, and from the slot-37 stub
//! the wall time and the sub-steps of the cartraffic car step per phase.
//!
//! Everything except [`live`] is portable and allocation-free.

use core::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use crate::car_step::{CallTimes, CarStepPlan, GameClock, PlanKind, add64, engine_steps};

/// Environment variable: block length in game minutes (`5..=120`).
pub const ALT_BLOCK_MIN_ENV: &str = "SC13_ALT_BLOCK_MIN";
/// Environment variable: which block parity is ON (`0` or `1`, default
/// `1`); only with [`ALT_BLOCK_MIN_ENV`].
pub const ALT_PHASE_ENV: &str = "SC13_ALT_PHASE";
/// Shortest block.
pub const MIN_BLOCK: u32 = 5;
/// Longest block.
pub const MAX_BLOCK: u32 = 120;
/// The default [`ALT_PHASE_ENV`].
pub const DEFAULT_PHASE: u32 = 1;

/// The §36.27 settings (`block == None`: off).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AltConfig {
    /// [`ALT_BLOCK_MIN_ENV`].
    pub block: Option<u32>,
    /// [`ALT_PHASE_ENV`] (`0` / `1`).
    pub phase: u32,
}

impl Default for AltConfig {
    fn default() -> Self {
        Self::OFF
    }
}

/// Why an alternation value is invalid.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AltEnvProblem {
    /// Not a value in the variable's range.
    Value,
    /// [`ALT_PHASE_ENV`] without [`ALT_BLOCK_MIN_ENV`].
    PhaseWithoutBlock,
}

/// An invalid alternation value.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AltEnvError {
    /// Variable name.
    pub var: &'static str,
    /// Raw value.
    pub value: String,
    /// What is wrong with it.
    pub problem: AltEnvProblem,
}

impl core::fmt::Display for AltEnvError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let (var, value) = (self.var, &self.value);
        match self.problem {
            AltEnvProblem::PhaseWithoutBlock => write!(
                f,
                "{var}={value:?}: a phase needs {ALT_BLOCK_MIN_ENV}, which is not set"
            ),
            AltEnvProblem::Value if var == ALT_PHASE_ENV => {
                write!(f, "{var}={value:?}: expected 0 or 1")
            }
            AltEnvProblem::Value => write!(
                f,
                "{var}={value:?}: expected an integer in [{MIN_BLOCK}, {MAX_BLOCK}] (game minutes)"
            ),
        }
    }
}

impl AltConfig {
    /// Off.
    pub const OFF: Self = Self {
        block: None,
        phase: DEFAULT_PHASE,
    };

    /// `true` with [`ALT_BLOCK_MIN_ENV`].
    #[must_use]
    pub fn requested(&self) -> bool {
        self.block.is_some()
    }

    /// Reads [`ALT_BLOCK_MIN_ENV`] and [`ALT_PHASE_ENV`]. Valid on any
    /// preset, with every other setting.
    ///
    /// # Errors
    /// A block outside `5..=120` or not an integer, a phase other than `0`
    /// / `1`, or a phase without a block.
    pub fn from_env(get: impl Fn(&str) -> Option<String>) -> Result<Self, AltEnvError> {
        let block = match get(ALT_BLOCK_MIN_ENV) {
            None => None,
            Some(v) => Some(
                v.trim()
                    .parse::<u32>()
                    .ok()
                    .filter(|n| (MIN_BLOCK..=MAX_BLOCK).contains(n))
                    .ok_or(AltEnvError {
                        var: ALT_BLOCK_MIN_ENV,
                        value: v,
                        problem: AltEnvProblem::Value,
                    })?,
            ),
        };
        let phase = match get(ALT_PHASE_ENV) {
            None => DEFAULT_PHASE,
            Some(v) => {
                let p = match v.trim() {
                    "0" => 0,
                    "1" => 1,
                    _ => {
                        return Err(AltEnvError {
                            var: ALT_PHASE_ENV,
                            value: v,
                            problem: AltEnvProblem::Value,
                        });
                    }
                };
                if block.is_none() {
                    return Err(AltEnvError {
                        var: ALT_PHASE_ENV,
                        value: v,
                        problem: AltEnvProblem::PhaseWithoutBlock,
                    });
                }
                p
            }
        };
        Ok(Self { block, phase })
    }
}

/// `block N min, phase P` (`off` without a block).
impl core::fmt::Display for AltConfig {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self.block {
            None => f.write_str("off"),
            Some(n) => write!(
                f,
                "block {n} game min, phase {} (on = ((m / {n}) & 1) == {})",
                self.phase, self.phase
            ),
        }
    }
}

/// The phase rule: `true` (ON) when `((minute / block) & 1) == phase`.
/// `block == 0` (no alternation) is always ON. Total for every `minute`
/// (no division by zero, no overflow).
#[inline]
#[must_use]
pub const fn is_on(minute: u32, block: u32, phase: u32) -> bool {
    if block == 0 {
        return true;
    }
    (minute / block) & 1 == phase & 1
}

/// What the slot-8 hook read for one frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClockRead {
    /// Another vehicle instance (drone, boat): no phase is evaluated.
    NotCar,
    /// The cartraffic instance (or its handler word unreadable), the game
    /// minute not readable: the frame is OFF, counted.
    Unreadable,
    /// The cartraffic instance at this game minute.
    Minute(u32),
}

/// No phase evaluated yet.
const LAST_NONE: u32 = 2;
/// Index of the OFF slot of the per-phase arrays.
pub const OFF: usize = 0;
/// Index of the ON slot.
pub const ON: usize = 1;

/// The live phase state and its counters (plain statics; main thread for
/// the writes of the slot-8 hook and the slot-37 stub).
#[derive(Debug)]
pub struct AltState {
    block: AtomicU32,
    phase: AtomicU32,
    /// `1` while the current cartraffic frame is OFF (the one word the
    /// hook bodies read); `0` without alternation.
    off: AtomicU32,
    last: AtomicU32,
    clock: [AtomicU32; 6],
    frames: [AtomicU64; 2],
    switches: AtomicU64,
    unreadable: AtomicU64,
    step_ns: [AtomicU64; 2],
    substeps: [AtomicU64; 2],
}

impl Default for AltState {
    fn default() -> Self {
        Self::new()
    }
}

/// A copy of the counters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AltSnapshot {
    /// Cartraffic frames per phase (`[OFF, ON]`; an unreadable frame is
    /// OFF).
    pub frames: [u64; 2],
    /// Phase switches (a frame whose phase differs from the previous
    /// cartraffic frame's).
    pub switches: u64,
    /// Frames whose game minute was unreadable (OFF).
    pub unreadable: u64,
    /// Wall ns of the cartraffic slot-37 calls per phase.
    pub step_ns: [u64; 2],
    /// Car sub-steps per phase (the counting of the `car_step` lines:
    /// `k` + extra per split frame, the engine's `ceil(dt / 0.1)` per
    /// pass-through).
    pub substeps: [u64; 2],
}

impl AltSnapshot {
    /// `self - base` (saturating).
    #[must_use]
    pub fn since(&self, base: &Self) -> Self {
        let d2 = |a: [u64; 2], b: [u64; 2]| [a[0].saturating_sub(b[0]), a[1].saturating_sub(b[1])];
        Self {
            frames: d2(self.frames, base.frames),
            switches: self.switches.saturating_sub(base.switches),
            unreadable: self.unreadable.saturating_sub(base.unreadable),
            step_ns: d2(self.step_ns, base.step_ns),
            substeps: d2(self.substeps, base.substeps),
        }
    }
}

impl AltState {
    /// Off.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            block: AtomicU32::new(0),
            phase: AtomicU32::new(DEFAULT_PHASE),
            off: AtomicU32::new(0),
            last: AtomicU32::new(LAST_NONE),
            clock: [const { AtomicU32::new(0) }; 6],
            frames: [const { AtomicU64::new(0) }; 2],
            switches: AtomicU64::new(0),
            unreadable: AtomicU64::new(0),
            step_ns: [const { AtomicU64::new(0) }; 2],
            substeps: [const { AtomicU64::new(0) }; 2],
        }
    }

    /// Binds the rule and the clock, zeroes the counters (install / tests).
    /// The phase word stays ON until the first evaluated frame.
    pub fn bind(&self, block: u32, phase: u32, clock: &GameClock) {
        self.block.store(0, Ordering::Release);
        self.reset();
        for (c, v) in self.clock.iter().zip([
            clock.vehicle_vtable,
            clock.handler_offset,
            clock.car_handler,
            clock.vehicle_sim_offset,
            clock.sim_vtable,
            clock.minutes_offset,
        ]) {
            c.store(v, Ordering::Relaxed);
        }
        self.phase.store(phase & 1, Ordering::Relaxed);
        self.block.store(block, Ordering::Release);
    }

    /// Off again (drain / tests): every frame ON, nothing evaluated.
    pub fn unbind(&self) {
        self.block.store(0, Ordering::Release);
        self.off.store(0, Ordering::Release);
        self.last.store(LAST_NONE, Ordering::Relaxed);
    }

    /// `true` while bound (one load).
    #[inline]
    #[must_use]
    pub fn configured(&self) -> bool {
        self.block.load(Ordering::Relaxed) != 0
    }

    /// `(block, phase)`, block `0` = off.
    #[must_use]
    pub fn rule(&self) -> (u32, u32) {
        (
            self.block.load(Ordering::Relaxed),
            self.phase.load(Ordering::Relaxed),
        )
    }

    /// `true` while the current cartraffic frame is OFF (a plain load;
    /// always `false` without alternation).
    #[inline(always)]
    #[must_use]
    pub fn is_off(&self) -> bool {
        self.off.load(Ordering::Relaxed) != 0
    }

    /// The bound clock.
    #[must_use]
    pub fn clock(&self) -> GameClock {
        let c = |i: usize| self.clock[i].load(Ordering::Relaxed);
        GameClock {
            vehicle_vtable: c(0),
            handler_offset: c(1),
            car_handler: c(2),
            vehicle_sim_offset: c(3),
            sim_vtable: c(4),
            minutes_offset: c(5),
        }
    }

    /// The slot-8 hook, before the cartraffic original: sets the phase of
    /// this frame from `read` and counts it. Nothing without alternation
    /// or for another vehicle instance. Never inlined; every 64-bit add
    /// through [`add64`].
    #[inline(never)]
    pub fn begin_frame(&self, read: ClockRead) {
        let block = self.block.load(Ordering::Relaxed);
        if block == 0 {
            return;
        }
        let on = match read {
            ClockRead::NotCar => return,
            ClockRead::Unreadable => {
                add64(&self.unreadable, 1);
                false
            }
            ClockRead::Minute(m) => is_on(m, block, self.phase.load(Ordering::Relaxed)),
        };
        let p = u32::from(on);
        self.off.store(p ^ 1, Ordering::Relaxed);
        add64(&self.frames[usize::from(on)], 1);
        let last = self.last.swap(p, Ordering::Relaxed);
        if last != LAST_NONE && last != p {
            add64(&self.switches, 1);
        }
    }

    /// The slot-37 stub, after a cartraffic call planned in phase `off`:
    /// its wall time and sub-steps. Never inlined; every 64-bit add
    /// through [`add64`].
    #[inline(never)]
    pub fn record_step(&self, off: bool, plan: &CarStepPlan, dt: f32, t: CallTimes) {
        if !plan.car {
            return;
        }
        let i = usize::from(!off);
        let ns = t
            .whole_ns
            .saturating_add(t.cost_ns)
            .saturating_add(t.substep_ns)
            .saturating_add(t.extra_ns);
        let n = match plan.kind {
            PlanKind::Split { pieces, extra, .. } => pieces.k.saturating_add(extra),
            PlanKind::Pass(_) => engine_steps(dt),
        };
        add64(&self.step_ns[i], ns);
        add64(&self.substeps[i], u64::from(n));
    }

    /// The counters.
    #[must_use]
    pub fn snapshot(&self) -> AltSnapshot {
        let l = |c: &AtomicU64| c.load(Ordering::Relaxed);
        let l2 = |c: &[AtomicU64; 2]| [l(&c[0]), l(&c[1])];
        AltSnapshot {
            frames: l2(&self.frames),
            switches: l(&self.switches),
            unreadable: l(&self.unreadable),
            step_ns: l2(&self.step_ns),
            substeps: l2(&self.substeps),
        }
    }

    /// Zeroes the counters and forgets the last phase (the phase word is
    /// ON).
    pub fn reset(&self) {
        for c in self
            .frames
            .iter()
            .chain(&self.step_ns)
            .chain(&self.substeps)
            .chain([&self.switches, &self.unreadable])
        {
            c.store(0, Ordering::Relaxed);
        }
        self.off.store(0, Ordering::Relaxed);
        self.last.store(LAST_NONE, Ordering::Relaxed);
    }
}

/// The live state.
pub static ALT: AltState = AltState::new();

/// The byte offset of the phase word in [`AltState`] (the word
/// [`AltState::is_off`] reads; the §36.28 `h` swap stubs read it by
/// address).
pub const OFF_WORD: usize = core::mem::offset_of!(AltState, off);

/// The body of the `car_step alt` lines:
/// `block N min phase P; on: frames=… step_us=… substeps=… ; off: frames=…
/// step_us=… substeps=… ; switches=… unreadable=…`.
pub struct AltLine<'a> {
    /// Block length (game minutes).
    pub block: u32,
    /// The ON parity.
    pub phase: u32,
    /// The counters (whole run or delta).
    pub s: &'a AltSnapshot,
}

impl core::fmt::Display for AltLine<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let s = self.s;
        write!(
            f,
            "block {} min phase {}; on: frames={} step_us={} substeps={} ; off: frames={} step_us={} substeps={} ; switches={} unreadable={}",
            self.block,
            self.phase,
            s.frames[ON],
            s.step_ns[ON] / 1000,
            s.substeps[ON],
            s.frames[OFF],
            s.step_ns[OFF] / 1000,
            s.substeps[OFF],
            s.switches,
            s.unreadable,
        )
    }
}

/// The live part (x86 Windows).
#[cfg(all(target_os = "windows", target_arch = "x86"))]
pub mod live {
    use super::ALT;

    /// The slot-8 hook, first thing for every vehicle frame: evaluates
    /// the phase of a cartraffic frame through the per-tick fail-closed
    /// reader (one atomic load without alternation).
    pub fn frame_begin(this: u32) {
        if !ALT.configured() {
            return;
        }
        let clock = ALT.clock();
        let r = crate::memory::live::with_tick_memory(|m| clock.read_frame(m, this));
        ALT.begin_frame(r);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::car_step::{CarStepPlan, PassReason, Pieces};
    use std::collections::HashMap;

    fn env(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<String> {
        let m: HashMap<String, String> = pairs
            .iter()
            .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
            .collect();
        move |k| m.get(k).cloned()
    }

    #[test]
    fn phase_rule_edges_both_phases_and_block_sizes() {
        // n = 30, phase 1: [0, 30) off, [30, 60) on, [60, 90) off.
        for (m, on1) in [
            (0, false),
            (29, false),
            (30, true),
            (59, true),
            (60, false),
            (89, false),
            (90, true),
        ] {
            assert_eq!(is_on(m, 30, 1), on1, "m {m} phase 1");
            assert_eq!(is_on(m, 30, 0), !on1, "m {m} phase 0");
        }
        // n = 5: every 5 minutes.
        for m in 0..40u32 {
            assert_eq!(is_on(m, 5, 0), (m / 5) % 2 == 0, "n 5 m {m}");
            assert_eq!(is_on(m, 5, 1), (m / 5) % 2 == 1, "n 5 m {m}");
        }
        // n = 120: two-hour blocks; the edges.
        assert!(!is_on(119, 120, 1) && is_on(120, 120, 1) && is_on(239, 120, 1));
        assert!(!is_on(240, 120, 1));
        // The two phases are complementary everywhere.
        for n in [5, 7, 13, 30, 60, 120] {
            for m in (0..100_000u32).step_by(37) {
                assert_ne!(is_on(m, n, 0), is_on(m, n, 1), "n {n} m {m}");
            }
        }
        // Block 0 (no alternation) is always ON; a phase above 1 is its
        // low bit.
        assert!(is_on(12_345, 0, 0) && is_on(12_345, 0, 1));
        assert_eq!(is_on(30, 30, 3), is_on(30, 30, 1));
    }

    #[test]
    fn phase_rule_over_a_day_boundary_and_the_counter_end() {
        // The minute is absolute (07:00 of day 20 = 28,800 + 420): the
        // rule does not restart at midnight. n = 30 divides 1440, so the
        // blocks line up with the day; n = 7 does not, and a block runs
        // over midnight unchanged.
        let day = 1440u32;
        for d in [0u32, 1, 19, 20, 365] {
            let mid = d * day;
            assert!(!is_on(mid, 30, 1) && is_on(mid + 30, 30, 1), "day {d}");
            if mid > 0 {
                assert!(is_on(mid - 1, 30, 1), "23:59 of the day before");
            }
        }
        // 1439 / 7 = 205 (odd), 1440 / 7 = 205: the same block on both
        // sides of midnight.
        assert_eq!(1439 / 7, 205);
        assert_eq!(1440 / 7, 205);
        assert_eq!(is_on(1439, 7, 1), is_on(1440, 7, 1));
        assert!(is_on(1440, 7, 1));
        // The u32 end: total, no panic.
        for n in [5, 120] {
            let _ = is_on(u32::MAX, n, 0);
            let _ = is_on(u32::MAX - 1, n, 1);
        }
        assert_eq!(is_on(u32::MAX, 5, 1), (u32::MAX / 5) & 1 == 1);
    }

    #[test]
    fn settings_range_bad_values_phase_without_block_defaults() {
        let c = AltConfig::from_env(env(&[])).unwrap();
        assert_eq!(c, AltConfig::OFF);
        assert!(!c.requested());
        assert_eq!(c.phase, 1);
        assert_eq!(c.to_string(), "off");
        for (v, n) in [("5", 5), ("120", 120), (" 30 ", 30), ("60", 60)] {
            let c = AltConfig::from_env(env(&[(ALT_BLOCK_MIN_ENV, v)])).unwrap();
            assert_eq!(c.block, Some(n));
            assert_eq!(c.phase, 1, "default phase");
        }
        let c =
            AltConfig::from_env(env(&[(ALT_BLOCK_MIN_ENV, "30"), (ALT_PHASE_ENV, "0")])).unwrap();
        assert_eq!((c.block, c.phase), (Some(30), 0));
        assert_eq!(
            c.to_string(),
            "block 30 game min, phase 0 (on = ((m / 30) & 1) == 0)"
        );
        let c =
            AltConfig::from_env(env(&[(ALT_BLOCK_MIN_ENV, "30"), (ALT_PHASE_ENV, " 1")])).unwrap();
        assert_eq!(c.phase, 1);
        for v in ["4", "121", "0", "-5", "30.0", "", "x", "1e2"] {
            let e = AltConfig::from_env(env(&[(ALT_BLOCK_MIN_ENV, v)])).unwrap_err();
            assert_eq!(
                (e.var, e.problem),
                (ALT_BLOCK_MIN_ENV, AltEnvProblem::Value)
            );
            assert!(e.to_string().contains("[5, 120]"), "{e}");
        }
        for v in ["2", "-1", "on", "", "01x"] {
            let e = AltConfig::from_env(env(&[(ALT_BLOCK_MIN_ENV, "30"), (ALT_PHASE_ENV, v)]))
                .unwrap_err();
            assert_eq!((e.var, e.problem), (ALT_PHASE_ENV, AltEnvProblem::Value));
            assert!(e.to_string().contains("0 or 1"), "{e}");
        }
        for v in ["0", "1"] {
            let e = AltConfig::from_env(env(&[(ALT_PHASE_ENV, v)])).unwrap_err();
            assert_eq!(e.problem, AltEnvProblem::PhaseWithoutBlock);
            assert!(e.to_string().contains(ALT_BLOCK_MIN_ENV), "{e}");
        }
        // A bad block is reported before the phase.
        let e = AltConfig::from_env(env(&[(ALT_BLOCK_MIN_ENV, "3"), (ALT_PHASE_ENV, "7")]))
            .unwrap_err();
        assert_eq!(e.var, ALT_BLOCK_MIN_ENV);
    }

    const CLOCK: GameClock = GameClock {
        vehicle_vtable: 0xd26b84,
        handler_offset: 0x30,
        car_handler: 0x54AB_DF8C,
        vehicle_sim_offset: 0x44,
        sim_vtable: 0xd00000,
        minutes_offset: 0x17a0,
    };

    #[test]
    fn frames_switches_unreadable_and_the_phase_word() {
        let a = AltState::new();
        // Unbound: nothing, always ON.
        a.begin_frame(ClockRead::Minute(30));
        a.begin_frame(ClockRead::Unreadable);
        assert!(!a.is_off() && !a.configured());
        assert_eq!(a.snapshot(), AltSnapshot::default());
        a.bind(30, 1, &CLOCK);
        assert_eq!(a.clock(), CLOCK);
        assert_eq!(a.rule(), (30, 1));
        assert!(!a.is_off(), "ON until the first frame");
        // 0..30 off, 30..60 on.
        a.begin_frame(ClockRead::Minute(10));
        assert!(a.is_off());
        a.begin_frame(ClockRead::NotCar);
        assert!(a.is_off(), "a drone frame changes nothing");
        a.begin_frame(ClockRead::Minute(29));
        a.begin_frame(ClockRead::Minute(30));
        assert!(!a.is_off());
        a.begin_frame(ClockRead::Minute(31));
        a.begin_frame(ClockRead::Unreadable);
        assert!(a.is_off(), "unreadable = OFF");
        a.begin_frame(ClockRead::Minute(32));
        let s = a.snapshot();
        // Frames: off 10, 29, unreadable = 3; on 30, 31, 32 = 3. Switches:
        // 29 -> 30, 31 -> unreadable, unreadable -> 32 = 3.
        assert_eq!(s.frames, [3, 3]);
        assert_eq!((s.switches, s.unreadable), (3, 1));
        // since.
        let base = s;
        a.begin_frame(ClockRead::Minute(60));
        let d = a.snapshot().since(&base);
        assert_eq!(d.frames, [1, 0]);
        assert_eq!(d.switches, 1);
        // unbind: ON, nothing evaluated.
        a.unbind();
        assert!(!a.is_off() && !a.configured());
        a.begin_frame(ClockRead::Minute(10));
        assert!(!a.is_off());
        // bind again: zeroed.
        a.bind(5, 0, &CLOCK);
        assert_eq!(a.snapshot(), AltSnapshot::default());
        a.begin_frame(ClockRead::Minute(0));
        assert!(!a.is_off(), "phase 0: [0, 5) on");
        a.begin_frame(ClockRead::Minute(5));
        assert!(a.is_off());
        assert_eq!(a.snapshot().switches, 1);
    }

    #[test]
    fn step_records_by_phase_and_the_line() {
        let a = AltState::new();
        a.bind(30, 1, &CLOCK);
        let t = CallTimes {
            whole_ns: 1_000,
            cost_ns: 2_000,
            substep_ns: 30_000,
            extra_ns: 4_000,
        };
        let split = CarStepPlan {
            car: true,
            kind: PlanKind::Split {
                pieces: Pieces {
                    k: 2,
                    step: 0.0115,
                    last: 0.0115,
                },
                cost_fn: 1,
                extra: 3,
            },
        };
        a.record_step(false, &split, 0.023, t);
        // A pass-through: the engine's ceil(0.23 / 0.1) = 3 sub-steps.
        let pass = CarStepPlan::pass(true, PassReason::AltOff);
        a.record_step(
            true,
            &pass,
            0.23,
            CallTimes {
                whole_ns: 2_500_999,
                ..CallTimes::default()
            },
        );
        // Another instance: nothing.
        a.record_step(true, &CarStepPlan::pass(false, PassReason::NotCar), 0.02, t);
        let s = a.snapshot();
        assert_eq!(s.step_ns, [2_500_999, 37_000]);
        assert_eq!(s.substeps, [3, 5]);
        a.begin_frame(ClockRead::Minute(40));
        a.begin_frame(ClockRead::Minute(70));
        a.begin_frame(ClockRead::Unreadable);
        let s = a.snapshot();
        assert_eq!(
            AltLine {
                block: 30,
                phase: 1,
                s: &s
            }
            .to_string(),
            "block 30 min phase 1; on: frames=1 step_us=37 substeps=5 ; off: frames=2 step_us=2500 substeps=3 ; switches=1 unreadable=1"
        );
        let big = AltSnapshot {
            frames: [u64::MAX; 2],
            switches: u64::MAX,
            unreadable: u64::MAX,
            step_ns: [u64::MAX; 2],
            substeps: [u64::MAX; 2],
        };
        let line = AltLine {
            block: 120,
            phase: 1,
            s: &big,
        }
        .to_string();
        assert!(line.len() < 400, "{}", line.len());
        a.reset();
        assert_eq!(a.snapshot(), AltSnapshot::default());
        assert!(!a.is_off());
    }
}
