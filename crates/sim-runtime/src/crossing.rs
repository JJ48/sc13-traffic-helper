//! §36.23 crossing counter (`SC13_CROSSING_COUNT=1`): how often a car
//! passes its stop parameter while it is bound to a stop line or in stop
//! mode, and with how much speed (the runs of a must-stop line that the
//! bench cannot see).
//!
//! **Site.** `0x73478f` = `call 0x71f7f0` in the integrator's
//! normal-advance path: `__thiscall(veh; int link, int dir, float pos, int
//! lane)`, `ret 0x10`, result in `al` (non-zero = the car's new position is
//! past the stop parameter) [V]. At this one call `esi` = the car's agent
//! `A` and `edi` = veh [V: the instruction before the argument pushes is
//! `movsx eax, byte ptr [esi+0x1d2]`]. The agent is not an argument, so the
//! stub reads `esi` as it finds it at entry, and the body uses it only if
//! it is a plausible pointer and `[esi+0x1d2]` equals the `lane` argument's
//! low byte (otherwise "doubt").
//!
//! **Stub.** A real call to the original (four arguments re-pushed, `ecx`
//! as on entry); `al` / `eax` and everything else come back exactly as
//! returned. Only when active (state, kill switch, cartraffic, main thread)
//! does a small Rust body count. It calls the original and only counts, so
//! it keeps a session pure vanilla (the §36.17 cull-counter rule).
//!
//! **Headway** (§36.34, [`headway`], `SC13_CROSSING_HEADWAY=1`): the
//! install then takes a second stub with the same instructions that calls
//! another body ([`live`]); that body counts exactly as the counter's and
//! then records the crossing's game time per `(link, dir, lane)`. Without
//! the setting the stub and the body are the ones above.
//!
//! Everything here except [`live`] is portable and allocation-free.

use core::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use crate::car_step::add64;
use crate::fast_step::FastIdent;

/// Environment variable: `1` installs the counter (`0` = off).
pub const CROSSING_COUNT_ENV: &str = "SC13_CROSSING_COUNT";

/// The facts of `0x71f7f0` and its call site [V].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CrossingFacts {
    /// Stack arguments (`link, dir, pos, lane`), `ret 0x10`.
    pub args: usize,
    /// Index of `lane`.
    pub arg_lane: usize,
    /// Agent `+0x1d2`: lane (signed byte), read at the call site into the
    /// `lane` argument.
    pub agent_lane: u32,
    /// Agent `+0x40`: flags.
    pub flags: u32,
    /// Agent `+0x15c`: speed.
    pub speed: u32,
    /// Flag bit 4: bound to a stop line.
    pub bound: u32,
    /// Flag bit 0: stop mode.
    pub stop_mode: u32,
    /// A crossing with `v` above this is a run (units per dt).
    pub run_speed: f32,
    /// A run with `v` above this is a fast run. `v = [A+0x15c]` is in
    /// metres per time unit, one unit = 2 game minutes, so normal car speeds
    /// are about 300 to 900 (the live run maxima were 558 to 661 per hour)
    /// and [`Self::run_speed`] = 0.5 counts nearly every stop-mode crossing
    /// as a run; 100 (about 3 km/h) separates real runs from crawls.
    pub fast_run_speed: f32,
}

/// The facts of 10.3.6.0.
pub const FACTS: CrossingFacts = CrossingFacts {
    args: 4,
    arg_lane: 3,
    agent_lane: 0x1d2,
    flags: 0x40,
    speed: 0x15c,
    bound: 0x10,
    stop_mode: 0x1,
    run_speed: 0.5,
    fast_run_speed: FAST_RUN_SPEED,
};

/// See [`CrossingFacts::fast_run_speed`].
pub const FAST_RUN_SPEED: f32 = 100.0;

/// Stack arguments of `0x71f7f0`.
pub const ARGS: usize = FACTS.args;
const _: () = assert!(FACTS.arg_lane < ARGS);

/// Pointers below this (or at / above [`MAX_PTR`]) are never dereferenced.
pub const MIN_PTR: u32 = 0x1_0000;
/// See [`MIN_PTR`].
pub const MAX_PTR: u32 = 0xFFFF_0000;

/// The session setting.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CrossingConfig {
    /// `SC13_CROSSING_COUNT=1`.
    pub requested: bool,
    /// §36.34 `SC13_CROSSING_HEADWAY=1` ([`headway::CROSSING_HEADWAY_ENV`]):
    /// only with [`Self::requested`] and the slot-37 car step hook.
    pub headway: bool,
}

/// What is wrong with a crossing setting.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CrossingEnvProblem {
    /// Not `0` or `1`.
    #[default]
    Value,
    /// §36.34: the headway without [`CROSSING_COUNT_ENV`]`=1`.
    HeadwayWithoutCount,
    /// §36.34: the headway without the slot-37 car step hook (its clock).
    HeadwayWithoutHook,
}

/// An invalid crossing setting.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CrossingEnvError {
    /// Variable name.
    pub var: &'static str,
    /// Raw value.
    pub value: String,
    /// What is wrong with it.
    pub problem: CrossingEnvProblem,
}

impl core::fmt::Display for CrossingEnvError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let (var, value) = (self.var, &self.value);
        match self.problem {
            CrossingEnvProblem::Value => write!(f, "{var}={value:?}: expected 0 or 1"),
            CrossingEnvProblem::HeadwayWithoutCount => write!(
                f,
                "{var}={value:?}: the headway needs the crossing counter; set {CROSSING_COUNT_ENV}=1"
            ),
            CrossingEnvProblem::HeadwayWithoutHook => write!(
                f,
                "{var}={value:?}: the headway needs the slot-37 car step hook for its game clock; set {}=1 (timing only) or {}",
                crate::car_step::CAR_STEP_SPLIT_ENV,
                crate::car_step::CAR_STEP_MAX_ENV
            ),
        }
    }
}

impl CrossingConfig {
    /// Reads [`CROSSING_COUNT_ENV`] and [`headway::CROSSING_HEADWAY_ENV`]
    /// (`hook`: the session installs the slot-37 car step hook). The
    /// counter is valid on any preset, alone and with every other setting;
    /// the headway only with the counter and the hook.
    ///
    /// # Errors
    /// A value other than `0` or `1`; the headway without the counter or
    /// without the hook.
    pub fn from_env(
        get: impl Fn(&str) -> Option<String>,
        hook: bool,
    ) -> Result<Self, CrossingEnvError> {
        let toggle = |var: &'static str| match get(var) {
            None => Ok(None),
            Some(v) => match v.trim() {
                "1" => Ok(Some((true, v))),
                "0" => Ok(Some((false, v))),
                _ => Err(CrossingEnvError {
                    var,
                    value: v,
                    problem: CrossingEnvProblem::Value,
                }),
            },
        };
        let requested = toggle(CROSSING_COUNT_ENV)?.is_some_and(|(on, _)| on);
        let headway = match toggle(headway::CROSSING_HEADWAY_ENV)? {
            Some((true, value)) => {
                let err = |problem| CrossingEnvError {
                    var: headway::CROSSING_HEADWAY_ENV,
                    value: value.clone(),
                    problem,
                };
                if !requested {
                    return Err(err(CrossingEnvProblem::HeadwayWithoutCount));
                }
                if !hook {
                    return Err(err(CrossingEnvProblem::HeadwayWithoutHook));
                }
                true
            }
            _ => false,
        };
        Ok(Self { requested, headway })
    }
}

/// What one call with an active stub was.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Outcome {
    /// `al == 0`.
    pub zero: bool,
    /// Non-zero, but `esi` is not the car's agent (or unreadable).
    pub doubt: bool,
    /// Non-zero with the agent verified.
    pub crossing: bool,
    /// Flag bit 4.
    pub bound: bool,
    /// Flag bit 0.
    pub stop_mode: bool,
    /// `(bound or stop mode) and v > 0.5`.
    pub run: bool,
    /// A run with `v > 100` ([`FAST_RUN_SPEED`]).
    pub fast_run: bool,
    /// The car's speed.
    pub v: f32,
    /// §36.45: the binding class of the crossing ([`class_of`]).
    pub class: u8,
    /// §36.45: the micro step's category of this car in this step
    /// ([`crate::micro_step::HELP_CAT_NAMES`]; 0 = not helped).
    pub help: u8,
    /// §36.45: for a helped leader-bound car, 1 + the leader's motion
    /// reason ([`crate::micro_step::LEAD_NAMES`]); 0 = none.
    pub lead: u8,
}

/// §36.45: binding classes of a crossing, by the flags at the crossing.
pub const CLASSES: usize = 4;
/// §36.45: class names.
pub const CLASS_NAMES: [&str; CLASSES] = [
    "stop line (bit 4)",
    "leader (bit 0 + bit 2, no bit 4)",
    "bit 0 only (block gap or no kind)",
    "free (no bit 0, no bit 4)",
];

/// §36.45: the class of flags `fl`: bit 4; bit 0 with bit 2; bit 0
/// alone; neither bit 0 nor bit 4.
#[must_use]
pub const fn class_of(fl: u32) -> usize {
    if fl & 0x10 != 0 {
        0
    } else if fl & 1 != 0 && fl & 4 != 0 {
        1
    } else if fl & 1 != 0 {
        2
    } else {
        3
    }
}

/// §36.45: the micro step's categories (not helped, the six hand-off
/// kinds, started).
pub const CATS: usize = crate::micro_step::HELP_CATS;
/// §36.45: the leader-motion reasons of a helped leader-bound car.
pub const LEADS: usize = crate::micro_step::LEADS;
/// §36.45 [`CrossingCells::ext`]: crossings by class.
pub const E_CL_X: usize = 0;
/// Runs by class.
pub const E_CL_RUN: usize = E_CL_X + CLASSES;
/// Fast runs by class.
pub const E_CL_FAST: usize = E_CL_RUN + CLASSES;
/// Sum of `v` by class (0.1 m/dt units; finite `v >= 0` only).
pub const E_CL_V: usize = E_CL_FAST + CLASSES;
/// Crossings by micro category.
pub const E_HK_X: usize = E_CL_V + CLASSES;
/// Runs by micro category.
pub const E_HK_RUN: usize = E_HK_X + CATS;
/// Fast runs by micro category.
pub const E_HK_FAST: usize = E_HK_RUN + CATS;
/// Crossings by micro category and class (`cat · CLASSES + class`).
pub const E_HKCL_X: usize = E_HK_FAST + CATS;
/// Fast runs by micro category and class.
pub const E_HKCL_FAST: usize = E_HKCL_X + CATS * CLASSES;
/// Crossings of helped leader-bound cars by leader reason.
pub const E_LD_X: usize = E_HKCL_FAST + CATS * CLASSES;
/// Runs by leader reason.
pub const E_LD_RUN: usize = E_LD_X + LEADS;
/// Fast runs by leader reason.
pub const E_LD_FAST: usize = E_LD_RUN + LEADS;
/// Number of extension cells.
pub const EXT: usize = E_LD_FAST + LEADS;

/// Classifies one call. `checked` = the agent word reader (`None` =
/// unreadable: doubt). The live body reads raw after the pointer check:
/// [V, §36.23 "Crossing site"] the instruction before the argument pushes
/// at this one site is `movsx eax, byte ptr [esi+0x1d2]`, so the game has
/// just dereferenced `esi` as the agent; the lane-byte guard still makes
/// a foreign `esi` a doubt.
#[must_use]
pub fn classify(
    checked: &impl Fn(u32) -> Option<u32>,
    agent: u32,
    args: &[u32; ARGS],
    result: u32,
) -> Outcome {
    let f = FACTS;
    if result & 0xff == 0 {
        return Outcome {
            zero: true,
            ..Outcome::default()
        };
    }
    let doubt = Outcome {
        doubt: true,
        ..Outcome::default()
    };
    if !((MIN_PTR..MAX_PTR).contains(&agent) && agent.is_multiple_of(4)) {
        return doubt;
    }
    let lane_word = checked(agent.wrapping_add(f.agent_lane & !3));
    let lane = lane_word.map(|w| (w >> (8 * (f.agent_lane & 3))) & 0xff);
    let want = args.get(f.arg_lane).copied().unwrap_or(0) & 0xff;
    if lane != Some(want) {
        return doubt;
    }
    let (Some(flags), Some(v)) = (
        checked(agent.wrapping_add(f.flags)),
        checked(agent.wrapping_add(f.speed)).map(f32::from_bits),
    ) else {
        return doubt;
    };
    let bound = flags & f.bound != 0;
    let stop_mode = flags & f.stop_mode != 0;
    let run = (bound || stop_mode) && v.is_finite() && v > f.run_speed;
    let (help, lead) = crate::micro_step::help_of(agent);
    Outcome {
        crossing: true,
        bound,
        stop_mode,
        run,
        fast_run: run && v > f.fast_run_speed,
        v,
        class: class_of(flags) as u8,
        help: help as u8,
        lead: lead.map_or(0, |l| l as u8 + 1),
        ..Outcome::default()
    }
}

/// Counter cells. The first five are incremented by the stub itself.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum CrossingCell {
    /// Active calls (stub).
    Calls = 0,
    /// The original changed the x87 depth: not counted further (stub).
    X87,
    /// Pass-throughs: inactive (stub, `lock inc`).
    Inactive,
    /// Pass-throughs: `ecx` is not the cartraffic object (stub, `lock`).
    OtherThis,
    /// Pass-throughs: not the main thread (stub, `lock`).
    Thread,
    /// Calls with a zero result.
    Zero,
    /// Non-zero results with `esi` not verified as the car's agent.
    Doubt,
    /// Crossings (non-zero, agent verified).
    Crossings,
    /// Of them: bound to a stop line (bit 4).
    Bound,
    /// Of them: in stop mode (bit 0).
    StopMode,
    /// Of them: runs (bit 4 or bit 0, and `v > 0.5`).
    Runs,
    /// Runs with `v > 100` ([`FAST_RUN_SPEED`]).
    FastRuns,
    /// The largest `v` among runs (`f32` bits of a positive value; 0 =
    /// none).
    MaxRunV,
}

/// Number of [`CrossingCell`]s.
pub const CELLS: usize = CrossingCell::MaxRunV as usize + 1;
/// Plain counters.
pub const COUNTS: usize = CrossingCell::MaxRunV as usize;

#[inline]
fn bump(c: &AtomicU32) {
    c.store(c.load(Ordering::Relaxed).wrapping_add(1), Ordering::Relaxed);
}

/// The counter cells (one static instance; the stub addresses its first
/// cells by offset).
#[repr(C)]
#[derive(Debug)]
pub struct CrossingCells {
    /// [`CrossingCell`] values.
    pub cells: [AtomicU32; CELLS],
    /// §36.45: the class and micro-step cells (`E_*`).
    pub ext: [AtomicU32; EXT],
}

impl Default for CrossingCells {
    fn default() -> Self {
        Self::new()
    }
}

impl CrossingCells {
    /// Zeroed.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            cells: [const { AtomicU32::new(0) }; CELLS],
            ext: [const { AtomicU32::new(0) }; EXT],
        }
    }

    /// §36.45: one extension cell's value.
    #[must_use]
    pub fn get_ext(&self, i: usize) -> u32 {
        self.ext.get(i).map_or(0, |c| c.load(Ordering::Relaxed))
    }

    fn add_ext(&self, i: usize, v: u32) {
        if let Some(c) = self.ext.get(i) {
            c.store(c.load(Ordering::Relaxed).wrapping_add(v), Ordering::Relaxed);
        }
    }

    fn cell(&self, c: CrossingCell) -> &AtomicU32 {
        &self.cells[c as usize]
    }

    /// One cell's value.
    #[must_use]
    pub fn get(&self, c: CrossingCell) -> u32 {
        self.cell(c).load(Ordering::Relaxed)
    }

    /// Takes (reads and resets) every cell.
    #[must_use]
    pub fn take(&self) -> [u32; CELLS] {
        let mut out = [0u32; CELLS];
        for (d, c) in out.iter_mut().zip(&self.cells) {
            *d = c.swap(0, Ordering::AcqRel);
        }
        out
    }

    /// Resets every cell.
    pub fn reset(&self) {
        let _ = self.take();
        for c in &self.ext {
            c.store(0, Ordering::Relaxed);
        }
    }
}

/// Counts one call (main thread).
pub fn record(cells: &CrossingCells, o: &Outcome) {
    use CrossingCell as C;
    for (on, c) in [
        (o.zero, C::Zero),
        (o.doubt, C::Doubt),
        (o.crossing, C::Crossings),
        (o.bound, C::Bound),
        (o.stop_mode, C::StopMode),
        (o.run, C::Runs),
        (o.fast_run, C::FastRuns),
    ] {
        if on {
            bump(cells.cell(c));
        }
    }
    if o.crossing {
        // §36.45: by class, by the micro step's category and by the
        // leader reason of a helped leader-bound car.
        let cl = usize::from(o.class).min(CLASSES - 1);
        let hk = usize::from(o.help).min(CATS - 1);
        cells.add_ext(E_CL_X + cl, 1);
        cells.add_ext(E_HK_X + hk, 1);
        cells.add_ext(E_HKCL_X + hk * CLASSES + cl, 1);
        if o.v.is_finite() && o.v >= 0.0 {
            cells.add_ext(E_CL_V + cl, crate::micro_step::scaled(o.v, 10.0));
        }
        if o.run {
            cells.add_ext(E_CL_RUN + cl, 1);
            cells.add_ext(E_HK_RUN + hk, 1);
        }
        if o.fast_run {
            cells.add_ext(E_CL_FAST + cl, 1);
            cells.add_ext(E_HK_FAST + hk, 1);
            cells.add_ext(E_HKCL_FAST + hk * CLASSES + cl, 1);
        }
        if o.lead != 0 {
            let l = usize::from(o.lead - 1).min(LEADS - 1);
            cells.add_ext(E_LD_X + l, 1);
            if o.run {
                cells.add_ext(E_LD_RUN + l, 1);
            }
            if o.fast_run {
                cells.add_ext(E_LD_FAST + l, 1);
            }
        }
    }
    if o.run {
        let b = o.v.to_bits();
        let m = cells.cell(C::MaxRunV);
        if b > m.load(Ordering::Relaxed) {
            m.store(b, Ordering::Relaxed);
        }
    }
}

/// §36.28: the counters kept per phase of the §36.27 alternation, in
/// [`CrossingSnapshot::phase`] order.
pub const PHASE_CELLS: [CrossingCell; 3] = [
    CrossingCell::Crossings,
    CrossingCell::Runs,
    CrossingCell::FastRuns,
];

/// A copy of the totals.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CrossingSnapshot {
    /// Plain counters.
    pub counts: [u64; COUNTS],
    /// §36.45: the extension cells (`E_*`).
    pub ext: [u64; EXT],
    /// The largest run speed (`f32` bits; 0 = none).
    pub max_bits: u32,
    /// Cartraffic frames folded.
    pub frames: u64,
    /// §36.28: [`PHASE_CELLS`] per phase (`[OFF, ON]`, the
    /// `crate::alt_block` slots); 0 without alternation.
    pub phase: [[u64; 3]; 2],
}

impl Default for CrossingSnapshot {
    fn default() -> Self {
        Self {
            counts: [0; COUNTS],
            ext: [0; EXT],
            max_bits: 0,
            frames: 0,
            phase: [[0; 3]; 2],
        }
    }
}

impl CrossingSnapshot {
    /// §36.45: one extension cell.
    #[must_use]
    pub fn e(&self, i: usize) -> u64 {
        self.ext.get(i).copied().unwrap_or(0)
    }

    /// One counter.
    #[must_use]
    pub fn n(&self, c: CrossingCell) -> u64 {
        self.counts.get(c as usize).copied().unwrap_or(0)
    }

    /// `self - base` (saturating); the maximum is `self`'s.
    #[must_use]
    pub fn delta(&self, base: &Self) -> Self {
        let mut d = *self;
        for (x, b) in d.counts.iter_mut().zip(base.counts) {
            *x = x.saturating_sub(b);
        }
        for (x, b) in d.ext.iter_mut().zip(base.ext) {
            *x = x.saturating_sub(b);
        }
        d.frames = d.frames.saturating_sub(base.frames);
        for (x, b) in d
            .phase
            .iter_mut()
            .flatten()
            .zip(base.phase.iter().flatten())
        {
            *x = x.saturating_sub(*b);
        }
        d
    }
}

/// 64-bit totals, the run's largest run speed and the current hour's.
#[derive(Debug)]
pub struct CrossingStats {
    counts: [AtomicU64; COUNTS],
    ext: [AtomicU64; EXT],
    frames: AtomicU64,
    max_run: AtomicU32,
    max_hour: AtomicU32,
    phase: [[AtomicU64; 3]; 2],
}

impl Default for CrossingStats {
    fn default() -> Self {
        Self::new()
    }
}

impl CrossingStats {
    /// Zeroed.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            counts: [const { AtomicU64::new(0) }; COUNTS],
            ext: [const { AtomicU64::new(0) }; EXT],
            frames: AtomicU64::new(0),
            max_run: AtomicU32::new(0),
            max_hour: AtomicU32::new(0),
            phase: [const { [const { AtomicU64::new(0) }; 3] }; 2],
        }
    }

    /// §36.28: folds one frame's [`PHASE_CELLS`] into the totals of its
    /// phase (`off` = an OFF block). Never inlined; [`add64`] only.
    #[inline(never)]
    pub fn fold_phase(&self, off: bool, c: &[u32; CELLS]) {
        let p = &self.phase[usize::from(!off)];
        for (d, k) in p.iter().zip(PHASE_CELLS) {
            let v = c.get(k as usize).copied().unwrap_or(0);
            if v != 0 {
                add64(d, u64::from(v));
            }
        }
    }

    /// Folds one frame's cells. Never inlined; every 64-bit add goes
    /// through [`add64`].
    #[inline(never)]
    pub fn fold(&self, c: &[u32; CELLS]) {
        add64(&self.frames, 1);
        for (d, v) in self.counts.iter().zip(c) {
            if *v != 0 {
                add64(d, u64::from(*v));
            }
        }
        let m = c.get(CrossingCell::MaxRunV as usize).copied().unwrap_or(0);
        if m != 0 {
            for x in [&self.max_run, &self.max_hour] {
                if m > x.load(Ordering::Relaxed) {
                    x.store(m, Ordering::Relaxed);
                }
            }
        }
    }

    /// §36.45: takes the frame's extension cells into the totals. Never
    /// inlined; [`add64`] only.
    #[inline(never)]
    pub fn fold_ext(&self, c: &CrossingCells) {
        for (d, x) in self.ext.iter().zip(&c.ext) {
            let v = x.swap(0, Ordering::AcqRel);
            if v != 0 {
                add64(d, u64::from(v));
            }
        }
    }

    /// The totals and the run's maximum.
    #[must_use]
    pub fn snapshot(&self) -> CrossingSnapshot {
        let mut s = CrossingSnapshot::default();
        for (d, v) in s.counts.iter_mut().zip(&self.counts) {
            *d = v.load(Ordering::Relaxed);
        }
        for (d, v) in s.ext.iter_mut().zip(&self.ext) {
            *d = v.load(Ordering::Relaxed);
        }
        s.frames = self.frames.load(Ordering::Relaxed);
        s.max_bits = self.max_run.load(Ordering::Relaxed);
        for (d, v) in s
            .phase
            .iter_mut()
            .flatten()
            .zip(self.phase.iter().flatten())
        {
            *d = v.load(Ordering::Relaxed);
        }
        s
    }

    /// The current hour's maximum; starts a new hour.
    #[must_use]
    pub fn take_hour_max(&self) -> u32 {
        self.max_hour.swap(0, Ordering::AcqRel)
    }

    /// Zeroes everything.
    pub fn reset(&self) {
        for v in self
            .counts
            .iter()
            .chain(&self.ext)
            .chain([&self.frames])
            .chain(self.phase.iter().flatten())
        {
            v.store(0, Ordering::Relaxed);
        }
        self.max_run.store(0, Ordering::Relaxed);
        self.max_hour.store(0, Ordering::Relaxed);
    }
}

/// The stub's switch.
#[repr(C)]
#[derive(Debug, Default)]
pub struct CrossingState {
    /// `1` while inside the cartraffic `DtUpdate` with the kill switch
    /// clear (the stub's first test).
    pub active: AtomicU32,
    /// `1` while armed.
    pub armed: AtomicU32,
}

impl CrossingState {
    /// Disarmed.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            active: AtomicU32::new(0),
            armed: AtomicU32::new(0),
        }
    }

    /// `true` while armed.
    #[must_use]
    pub fn armed(&self) -> bool {
        self.armed.load(Ordering::Acquire) != 0
    }
}

/// The frame scope, portable.
pub struct CrossingScope<'a> {
    /// Switch.
    pub state: &'a CrossingState,
    /// Cartraffic identity (its own instance).
    pub ident: &'a FastIdent,
    /// Cells.
    pub cells: &'a CrossingCells,
    /// Totals.
    pub stats: &'a CrossingStats,
}

impl CrossingScope<'_> {
    /// Clears the cells and the totals, and arms.
    pub fn arm(&self) {
        self.state.active.store(0, Ordering::Release);
        self.cells.reset();
        self.stats.reset();
        self.state.armed.store(1, Ordering::Release);
    }

    /// Every call passes through from now on.
    pub fn disarm(&self) {
        self.state.armed.store(0, Ordering::Release);
        self.state.active.store(0, Ordering::Release);
    }

    /// Before the cartraffic original (see `horizon::HorizonScope::begin`).
    pub fn begin(&self, this: u32, tid: u32, tripped: bool) -> bool {
        if !self.state.armed() || !self.ident.is_car_frame(this, tid) {
            return false;
        }
        if !tripped {
            self.state.active.store(1, Ordering::Release);
        }
        true
    }

    /// After the original: inactive, cells folded once per frame.
    pub fn end(&self, began: bool) {
        self.end_phase(began, None);
    }

    /// [`Self::end`]; §36.28 with the §36.27 alternation (`phase` =
    /// `Some(off)`, the frame's phase) also into the totals of the phase.
    pub fn end_phase(&self, began: bool, phase: Option<bool>) {
        self.state.active.store(0, Ordering::Release);
        if began {
            let c = self.cells.take();
            self.stats.fold(&c);
            self.stats.fold_ext(self.cells);
            if let Some(off) = phase {
                self.stats.fold_phase(off, &c);
            }
        }
    }

    /// After the post-tick handler read: records the cartraffic identity.
    pub fn observe(&self, this: u32, handler: u32, tid: u32) {
        if self.state.armed() {
            let _ = self.ident.observe(this, handler, tid);
        }
    }
}

/// The live switch.
pub static STATE: CrossingState = CrossingState::new();
/// The live cells.
pub static CELLS_LIVE: CrossingCells = CrossingCells::new();
/// The live cartraffic identity.
pub static IDENT: FastIdent = FastIdent::new();
/// The live totals.
pub static STATS: CrossingStats = CrossingStats::new();
/// `1` once installed this session; cleared at drain.
pub static INSTALLED: AtomicU32 = AtomicU32::new(0);

/// The live frame scope.
#[must_use]
pub fn scope() -> CrossingScope<'static> {
    CrossingScope {
        state: &STATE,
        ident: &IDENT,
        cells: &CELLS_LIVE,
        stats: &STATS,
    }
}

/// The `crossing (...)` line body.
pub struct CrossingReport<'a>(pub &'a CrossingSnapshot);

impl core::fmt::Display for CrossingReport<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        use CrossingCell as C;
        let s = self.0;
        let n = |c| s.n(c);
        write!(
            f,
            "{} cartraffic frames; calls {} (result 0: {}); crossings {}: bound to a stop line {}, in stop mode {}, runs {} (max v {}), fast runs (v > 100) {}; doubt {}; x87 depth changed {}; pass-throughs inactive/other this/thread {}/{}/{}",
            s.frames,
            n(C::Calls),
            n(C::Zero),
            n(C::Crossings),
            n(C::Bound),
            n(C::StopMode),
            n(C::Runs),
            MaxV(s.max_bits),
            n(C::FastRuns),
            n(C::Doubt),
            n(C::X87),
            n(C::Inactive),
            n(C::OtherThis),
            n(C::Thread),
        )
    }
}

fn mean_v(sum: u64, n: u64) -> MeanV {
    MeanV(if n == 0 {
        None
    } else {
        Some(sum as f64 / n as f64 / 10.0)
    })
}

/// A mean speed for the log (`n/a` without crossings).
struct MeanV(Option<f64>);

impl core::fmt::Display for MeanV {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self.0 {
            None => f.write_str("n/a"),
            Some(v) => write!(f, "{v:.1}"),
        }
    }
}

/// §36.45: the `crossing classes (...)` line body: crossings, runs, fast
/// runs and the mean speed by the binding bits at the crossing
/// ([`class_of`]).
pub struct ClassReport<'a>(pub &'a CrossingSnapshot);

impl core::fmt::Display for ClassReport<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let s = self.0;
        f.write_str(
            "crossings / runs / fast runs (v > 100) / mean v (m/dt) by the flags at the crossing:",
        )?;
        for (i, name) in CLASS_NAMES.iter().enumerate() {
            write!(
                f,
                "{} {name} {} / {} / {} / {}",
                if i == 0 { "" } else { ";" },
                s.e(E_CL_X + i),
                s.e(E_CL_RUN + i),
                s.e(E_CL_FAST + i),
                mean_v(s.e(E_CL_V + i), s.e(E_CL_X + i))
            )?;
        }
        Ok(())
    }
}

/// §36.45: the `crossing micro (...)` line body: crossings, runs and fast
/// runs by the micro step's category of the car in this step (count:
/// what the helper would have done), and of helped leader-bound cars by
/// the leader's motion (known or a wall, and why).
pub struct MicroReport<'a>(pub &'a CrossingSnapshot);

impl core::fmt::Display for MicroReport<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let s = self.0;
        f.write_str("crossings / runs / fast runs by the micro step's category in this step:")?;
        for (i, name) in crate::micro_step::HELP_CAT_NAMES.iter().enumerate() {
            write!(
                f,
                "{} {name} {} / {} / {}",
                if i == 0 { "" } else { "," },
                s.e(E_HK_X + i),
                s.e(E_HK_RUN + i),
                s.e(E_HK_FAST + i)
            )?;
        }
        f.write_str("; helped leader-bound cars by the leader's motion:")?;
        for (i, name) in crate::micro_step::LEAD_NAMES.iter().enumerate() {
            write!(
                f,
                "{} {name} {} / {} / {}",
                if i == 0 { "" } else { "," },
                s.e(E_LD_X + i),
                s.e(E_LD_RUN + i),
                s.e(E_LD_FAST + i)
            )?;
        }
        Ok(())
    }
}

/// §36.45: the `crossing micro classes (...)` line body: crossings and
/// fast runs by the micro step's category and the binding class
/// (`[bit 4, bit 0 + 2, bit 0 only, free]`).
pub struct MicroClassReport<'a>(pub &'a CrossingSnapshot);

impl core::fmt::Display for MicroClassReport<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let s = self.0;
        f.write_str(
            "crossings [bit 4, bit 0 + 2, bit 0 only, free] / fast runs [the same] by category:",
        )?;
        for (i, name) in crate::micro_step::HELP_CAT_NAMES.iter().enumerate() {
            let c = |base: usize, k: usize| s.e(base + i * CLASSES + k);
            write!(
                f,
                "{} {name} [{} {} {} {}] / [{} {} {}]",
                if i == 0 { "" } else { ";" },
                c(E_HKCL_X, 0),
                c(E_HKCL_X, 1),
                c(E_HKCL_X, 2),
                c(E_HKCL_X, 3),
                c(E_HKCL_FAST, 0),
                c(E_HKCL_FAST, 1),
                c(E_HKCL_FAST, 2),
            )?;
        }
        Ok(())
    }
}

/// §36.28: the per-phase suffix of the crossing lines with the §36.27
/// alternation (`on` = configured; empty otherwise): `; on: crossings N
/// runs N fast runs N ; off: crossings N runs N fast runs N`.
pub struct CrossingAlt<'a> {
    /// Alternation configured.
    pub on: bool,
    /// The counters.
    pub s: &'a CrossingSnapshot,
}

impl core::fmt::Display for CrossingAlt<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        if !self.on {
            return Ok(());
        }
        let [off, on] = self.s.phase;
        write!(
            f,
            "; on: crossings {} runs {} fast runs {} ; off: crossings {} runs {} fast runs {}",
            on[0], on[1], on[2], off[0], off[1], off[2]
        )
    }
}

/// The largest run speed for the log (`none` when 0).
pub struct MaxV(pub u32);

impl core::fmt::Display for MaxV {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        if self.0 == 0 {
            f.write_str("none")
        } else {
            write!(f, "{:.3}", f32::from_bits(self.0))
        }
    }
}

/// §36.34: the crossing headway (portable; the live body is in [`live`]).
pub mod headway;

/// The live stub, its body and the frame-scope calls (x86 Windows only).
#[cfg(all(target_os = "windows", target_arch = "x86"))]
pub mod live;

#[cfg(test)]
mod tests;
