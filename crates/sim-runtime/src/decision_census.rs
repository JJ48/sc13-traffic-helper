//! §36.58 decision census (`SC13_DECISION_CENSUS=1`): for each kind of
//! per-car decision of the car step, how often the answer at a later piece
//! of a frame differs from the car's first answer in that frame, in which
//! direction, at which piece, and how much game time the frame had left.
//! Count only: every original runs with its own arguments and its result
//! is returned untouched (the §36.17 cull-counter rule, as
//! `SC13_DELAY_COUNT=1`).
//!
//! **Where it runs.** No patch site of its own. The bodies run inside
//! stubs that already exist and are verified:
//!
//! - the §36.41 delay count's generic stubs (`delay_count::live::post`):
//!   the walk's exitClear `0x730051`, C's tests `0x733f0a`, `0x733f1d`,
//!   `0x733f9b`, `0x73401b`, `0x73411b`, `0x7343dd`, `0x733cf5`, and the
//!   event sites (`0x733f53`, `0x734362`, the six box entries, the two box
//!   exits);
//! - the delay count's speed-update stub `0x733ada` (`move_body` and
//!   `lean_body`): the car's states, the snap, the first move, the wait
//!   bits gained;
//! - the §36.37 head release's stop query `0x730176` and turn / merge test
//!   `0x7301ae` (a call into [`live`] after the original, behind one test
//!   of [`CensusState::on`]).
//!
//! So the census needs `SC13_DELAY_COUNT=1` and `SC13_HEAD_RELEASE=count`
//! (refused otherwise); both print the same lines with it as without it.
//!
//! **Part 0, the frame and the piece** ([`FrameClock`]): the slot-37 car
//! step driver publishes a frame serial (one per cartraffic call of the
//! slot, never 0), the 1-based piece `j`, the piece count `k` and the game
//! time left in the frame at the start of the piece (headway clock quanta,
//! 2^-24 `dt`). A pass-through frame is one piece.
//!
//! **Storage.** Statics only: one record of [`REC_WORDS`] words per
//! `transIdx` (16,384, as the delay count) with the agent for identity,
//! reset lazily by frame serial, and a list of the records touched in the
//! frame (finalized at the frame's end).
//!
//! **The freeze** (§36.58.11, `SC13_DECISION_FREEZE=release|walk|all`, a
//! diagnostic that CHANGES the game; needs the census): at pieces `j >= 2`
//! of a frame and only in the hold direction, pass C's release tests
//! (`0x733f1d`, `0x733f9b`, `0x73411b`, `0x733cf5`) answer hold, and a walk
//! hold of piece 1 answers hold again for the same car, test and leg. The
//! original always runs first; its answer is what the census counts; the
//! forced answer is what the stub returns (to the delay count's and the head
//! release's own code too).
//!
//! Everything here except [`live`] is portable and allocation-free.

use core::sync::atomic::{AtomicU16, AtomicU32, AtomicU64, Ordering};

use crate::car_step::add64;
use crate::delay_count::{self as dc, Regs, Site};

/// Environment variable: `1` installs the census (`0` or unset = off).
pub const DECISION_CENSUS_ENV: &str = "SC13_DECISION_CENSUS";
/// Environment variable: the freeze (§36.58.11), a comma list of
/// `release`, `walk`, `all` (unset = off). Needs the census. A diagnostic
/// that CHANGES the game.
pub const DECISION_FREEZE_ENV: &str = "SC13_DECISION_FREEZE";

/// Freeze bit: pass C's release tests answer hold at every piece after the
/// first (`0x733f1d`, `0x733f9b`, `0x73411b`, `0x733cf5`).
pub const FREEZE_RELEASE: u32 = 1;
/// Freeze bit: a walk hold of piece 1 stands for the frame (`0x730051`,
/// `0x730176`, `0x7301ae`, same car and leg).
pub const FREEZE_WALK: u32 = 2;
/// Both.
pub const FREEZE_ALL: u32 = FREEZE_RELEASE | FREEZE_WALK;

/// The freeze mask's name (lines).
#[must_use]
pub const fn freeze_name(mask: u32) -> &'static str {
    match mask & FREEZE_ALL {
        0 => "off",
        FREEZE_RELEASE => "release",
        FREEZE_WALK => "walk",
        _ => "release,walk",
    }
}

/// Parses a freeze list (`None`: empty, an empty item or an unknown name).
#[must_use]
pub fn parse_freeze(v: &str) -> Option<u32> {
    let mut m = 0;
    for item in v.split(',') {
        let t = item.trim();
        m |= if t.eq_ignore_ascii_case("release") {
            FREEZE_RELEASE
        } else if t.eq_ignore_ascii_case("walk") {
            FREEZE_WALK
        } else if t.eq_ignore_ascii_case("all") {
            FREEZE_ALL
        } else {
            return None;
        };
    }
    Some(m)
}

// ---------------------------------------------------------------------------
// The setting.

/// The session setting.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CensusConfig {
    /// `SC13_DECISION_CENSUS=1`.
    pub requested: bool,
    /// [`DECISION_FREEZE_ENV`]: the freeze mask (`0` = off).
    pub freeze: u32,
}

/// What is wrong with [`DECISION_CENSUS_ENV`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CensusEnvProblem {
    /// Not `0` or `1`.
    #[default]
    Value,
    /// With the §36.42 micro step (or `SC13_STEP_FIX=helper`).
    Micro,
    /// With §36.33 two-rate stepping.
    TwoRate,
    /// With §36.16 extra sub-steps.
    Extra,
    /// With the §36.32 part timers.
    PartTime,
    /// With the §36.40 sleep.
    Sleep,
    /// With the §36.43 late admission.
    Late,
    /// Without `SC13_DELAY_COUNT=1`.
    NoDelay,
    /// Without `SC13_HEAD_RELEASE=count`.
    NoHead,
    /// [`DECISION_FREEZE_ENV`]: not a list of `release`, `walk`, `all`.
    FreezeValue,
    /// [`DECISION_FREEZE_ENV`] without the census.
    FreezeNoCensus,
}

/// An invalid [`DECISION_CENSUS_ENV`] value or combination.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CensusEnvError {
    /// The raw value.
    pub value: String,
    /// What is wrong.
    pub problem: CensusEnvProblem,
}

impl core::fmt::Display for CensusEnvError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let (var, v) = (DECISION_CENSUS_ENV, &self.value);
        let fvar = DECISION_FREEZE_ENV;
        match self.problem {
            CensusEnvProblem::FreezeValue => write!(
                f,
                "{fvar}={v:?}: expected a comma list of release, walk or all"
            ),
            CensusEnvProblem::FreezeNoCensus => write!(
                f,
                "{fvar}={v:?}: needs {var}=1 (the freeze acts in the census's bodies)"
            ),
            CensusEnvProblem::Value => write!(f, "{var}={v:?}: expected 0 or 1"),
            CensusEnvProblem::Micro => write!(
                f,
                "{var}={v:?}: not valid with {} (or SC13_STEP_FIX=helper): the micro step owns the callee of the speed update 0x733ada and the stop query 0x730176 in other modes",
                crate::micro_step::MICRO_STEP_ENV
            ),
            CensusEnvProblem::TwoRate => write!(
                f,
                "{var}={v:?}: not valid with {}: two-rate stepping skips the walk and the integrator of some cars on some pieces",
                crate::two_rate::CAR_STEP_TWO_RATE_ENV
            ),
            CensusEnvProblem::Extra => write!(
                f,
                "{var}={v:?}: not valid with {}: an extra piece runs the walk and the integrator without being a piece of the frame",
                crate::car_step::CAR_STEP_EXTRA_ENV
            ),
            CensusEnvProblem::PartTime => write!(
                f,
                "{var}={v:?}: not valid with {}: the part timers own the pre-pass call #6 0x7360b7",
                crate::substep_probe::CAR_STEP_PART_TIME_ENV
            ),
            CensusEnvProblem::Sleep => write!(
                f,
                "{var}={v:?}: not valid with {}: a sleeping car skips the walk and the integrator on some pieces",
                crate::car_sleep::CAR_STEP_SLEEP_ENV
            ),
            CensusEnvProblem::Late => write!(
                f,
                "{var}={v:?}: not valid with {}: it shares the exitClear stubs in another mode",
                crate::late_admission::LATE_ADMISSION_ENV
            ),
            CensusEnvProblem::NoDelay => write!(
                f,
                "{var}={v:?}: needs {}=1: the census runs inside the delay count's stubs and reads its release records",
                dc::DELAY_COUNT_ENV
            ),
            CensusEnvProblem::NoHead => write!(
                f,
                "{var}={v:?}: needs {}=count: the walk's stop query 0x730176 and gate 0x7301ae are the head release's stubs, and count keeps them vanilla",
                crate::head_release::HEAD_RELEASE_ENV
            ),
        }
    }
}

/// The other settings the census checks (parsed before it).
#[derive(Clone, Copy, Debug, Default)]
pub struct CensusWith {
    /// The §36.42 micro step is requested.
    pub micro: bool,
    /// The §36.41 delay count is requested.
    pub delay: bool,
    /// The §36.37 head-release mode.
    pub head: crate::head_release::HeadMode,
    /// The §36.43 late admission is requested.
    pub late: bool,
}

impl CensusConfig {
    /// Off.
    pub const OFF: Self = Self {
        requested: false,
        freeze: 0,
    };

    /// `true` with the freeze (it changes the game); the census alone
    /// counts only.
    #[must_use]
    pub const fn changes_game(&self) -> bool {
        self.freeze != 0
    }

    /// Reads [`DECISION_CENSUS_ENV`]. Valid on any preset, with the regular
    /// step, `SC13_CAR_STEP_SPLIT`, `SC13_CAR_STEP_MAX` (and its share and
    /// floor), `SC13_STEP_FIX` levels without the micro step, the crossing
    /// counter and headway, the frame cap and every count-only setting.
    ///
    /// # Errors
    /// A value other than `0` / `1`; `1` with the micro step, two-rate
    /// stepping, extra sub-steps, the part timers, the sleep or the late
    /// admission; `1` without `SC13_DELAY_COUNT=1` or
    /// `SC13_HEAD_RELEASE=count`; [`DECISION_FREEZE_ENV`] not a list of
    /// `release`, `walk`, `all`, or set without the census.
    pub fn from_env(
        get: impl Fn(&str) -> Option<String>,
        car_step: &crate::car_step::CarStepConfig,
        with: &CensusWith,
    ) -> Result<Self, CensusEnvError> {
        let mut c = Self::census_from_env(&get, car_step, with)?;
        if let Some(v) = get(DECISION_FREEZE_ENV) {
            let err = |problem| CensusEnvError {
                value: v.clone(),
                problem,
            };
            let m = parse_freeze(&v).ok_or_else(|| err(CensusEnvProblem::FreezeValue))?;
            if !c.requested {
                return Err(err(CensusEnvProblem::FreezeNoCensus));
            }
            c.freeze = m;
        }
        Ok(c)
    }

    fn census_from_env(
        get: &impl Fn(&str) -> Option<String>,
        car_step: &crate::car_step::CarStepConfig,
        with: &CensusWith,
    ) -> Result<Self, CensusEnvError> {
        let Some(v) = get(DECISION_CENSUS_ENV) else {
            return Ok(Self::OFF);
        };
        let err = |problem| CensusEnvError {
            value: v.clone(),
            problem,
        };
        match v.trim() {
            "0" => Ok(Self::OFF),
            "1" => {
                let problem = if with.micro {
                    Some(CensusEnvProblem::Micro)
                } else if car_step.two_rate != 0 {
                    Some(CensusEnvProblem::TwoRate)
                } else if car_step.extra.is_some() {
                    Some(CensusEnvProblem::Extra)
                } else if car_step.part_time {
                    Some(CensusEnvProblem::PartTime)
                } else if car_step.sleep != 0 {
                    Some(CensusEnvProblem::Sleep)
                } else if with.late {
                    Some(CensusEnvProblem::Late)
                } else if !with.delay {
                    Some(CensusEnvProblem::NoDelay)
                } else if with.head != crate::head_release::HeadMode::Count {
                    Some(CensusEnvProblem::NoHead)
                } else {
                    None
                };
                match problem {
                    Some(p) => Err(err(p)),
                    None => Ok(Self {
                        requested: true,
                        freeze: 0,
                    }),
                }
            }
            _ => Err(err(CensusEnvProblem::Value)),
        }
    }
}

impl core::fmt::Display for CensusConfig {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match (self.requested, self.freeze) {
            (false, _) => f.write_str("off"),
            (true, 0) => f.write_str("on (count only)"),
            (true, m) => write!(
                f,
                "on, freeze {} (a diagnostic: CHANGES the game)",
                freeze_name(m)
            ),
        }
    }
}

// ---------------------------------------------------------------------------
// Kinds.

/// Kind: the walk's exitClear `0x730051`, hold `al == 0`.
pub const K_WALK_EXIT: usize = 0;
/// Kind: the walk's stop query `0x730176` (light, pedestrian hold,
/// yield), hold `al != 0`.
pub const K_WALK_STOP: usize = 1;
/// Kind: the walk's turn / merge gate `0x7301ae`, hold `al != 0`.
pub const K_WALK_GATE: usize = 2;
/// Kind: C all-way exitClear `0x733f0a`, hold `al == 0`.
pub const K_ALLWAY_EXIT: usize = 3;
/// Kind: C all-way order `0x733f1d`, hold `al == 0`.
pub const K_ALLWAY_ORDER: usize = 4;
/// Kind: C two-way exitClear `0x733f9b`, hold `al == 0`.
pub const K_STOP_EXIT: usize = 5;
/// Kind: C two-way upstream search `0x73401b`, hold `eax != -1`.
pub const K_STOP_UPSTREAM: usize = 6;
/// Kind: C yield `0x73411b`, hold `al != 0`.
pub const K_YIELD: usize = 7;
/// Kind: C green `0x7343dd`, hold `al != 0`.
pub const K_GREEN: usize = 8;
/// Kind: C merge `0x733cf5`, hold `al != 0`.
pub const K_MERGE: usize = 9;
/// Number of test kinds (the states follow).
pub const TESTS: usize = 10;
/// State: line bound (`+0x188` below `FLT_MAX`), hold = yes.
pub const S_LINE: usize = 10;
/// State: stop mode (bit 0), hold = set.
pub const S_STOP: usize = 11;
/// State: leader bound (bit 2), hold = set.
pub const S_LEADER: usize = 12;
/// State: line bound by A (bit 4), hold = set.
pub const S_LINE_A: usize = 13;
/// State: reservation (any of bits 18 to 20), hold = set.
pub const S_RES: usize = 14;
/// State: wait bit 5 (all-way); 6, 7, 8 follow. Hold = set.
pub const S_WAIT5: usize = 15;
/// State: released and not yet across (bit 9), hold = CLEAR.
pub const S_REL9: usize = 19;
/// State: hold (bit 1), hold = set.
pub const S_HOLD1: usize = 20;
/// State: in a box (bit 10), hold = CLEAR.
pub const S_BOX10: usize = 21;
/// State: an all-way car with a leader (bit 5 and `+0x1c0 != -1`), hold =
/// yes.
pub const S_ALLWAY_LEADER: usize = 22;
/// Number of kinds (tests and states).
pub const KINDS: usize = 23;

/// Kind names (lines).
pub const KIND_NAMES: [&str; KINDS] = [
    "walk.exit",
    "walk.stop",
    "walk.gate",
    "c.allway.exit",
    "c.allway.order",
    "c.stop.exit",
    "c.stop.upstream",
    "c.yield",
    "c.green",
    "c.merge",
    "s.line",
    "s.stop",
    "s.leader",
    "s.line4",
    "s.res",
    "s.wait5",
    "s.wait6",
    "s.wait7",
    "s.wait8",
    "s.rel9",
    "s.hold1",
    "s.box10",
    "s.allway_leader",
];

/// Where each kind is read and what "hold" means (lines).
pub const KIND_WHERE: [&str; KINDS] = [
    "0x730051, hold al == 0",
    "0x730176, hold al != 0",
    "0x7301ae, hold al != 0",
    "0x733f0a, hold al == 0",
    "0x733f1d, hold al == 0",
    "0x733f9b, hold al == 0",
    "0x73401b, hold eax != -1",
    "0x73411b, hold al != 0",
    "0x7343dd, hold al != 0",
    "0x733cf5, hold al != 0",
    "0x733ada +0x188 < FLT_MAX, hold = yes",
    "0x733ada bit 0, hold = set",
    "0x733ada bit 2, hold = set",
    "0x733ada bit 4, hold = set",
    "0x733ada bits 18-20, hold = any set",
    "0x733ada bit 5, hold = set",
    "0x733ada bit 6, hold = set",
    "0x733ada bit 7, hold = set",
    "0x733ada bit 8, hold = set",
    "0x733ada bit 9, hold = clear",
    "0x733ada bit 1, hold = set",
    "0x733ada bit 10, hold = clear",
    "0x733ada bit 5 and +0x1c0 != -1, hold = yes",
];

/// The walk kinds in walk order (`wk` 0, 1, 2).
pub const WALK_KINDS: [usize; 3] = [K_WALK_EXIT, K_WALK_STOP, K_WALK_GATE];

/// `true` if `eax` is the hold answer of test kind `kind`.
#[must_use]
pub const fn is_hold(kind: usize, eax: u32) -> bool {
    match kind {
        K_WALK_EXIT | K_ALLWAY_EXIT | K_ALLWAY_ORDER | K_STOP_EXIT => eax & 0xff == 0,
        K_STOP_UPSTREAM => eax != u32::MAX,
        _ => eax & 0xff != 0,
    }
}

/// The hold answer of test kind `kind` built from `eax` (only `al`
/// changes: `al = 0` for the exitClear and all-way kinds, `al = 1` for the
/// others; never asked for `c.stop.upstream`, which is not frozen).
#[must_use]
pub const fn hold_value(kind: usize, eax: u32) -> u32 {
    match kind {
        K_WALK_EXIT | K_ALLWAY_EXIT | K_ALLWAY_ORDER | K_STOP_EXIT => eax & !0xff,
        K_STOP_UPSTREAM => {
            if eax == u32::MAX {
                0
            } else {
                eax
            }
        }
        _ => (eax & !0xff) | 1,
    }
}

/// Freeze kind: all-way order `0x733f1d` (`al = 0`).
pub const FZ_ALLWAY: usize = 0;
/// Freeze kind: two-way exitClear `0x733f9b` (`al = 0`).
pub const FZ_STOP: usize = 1;
/// Freeze kind: yield `0x73411b` (`al = 1`).
pub const FZ_YIELD: usize = 2;
/// Freeze kind: merge `0x733cf5` (`al = 1`).
pub const FZ_MERGE: usize = 3;
/// Freeze kinds: the walk's exitClear, stop query, gate.
pub const FZ_WALK_EXIT: usize = 4;
/// Number of freeze kinds.
pub const FZ_KINDS: usize = 7;
/// Their names (lines).
pub const FZ_NAMES: [&str; FZ_KINDS] = [
    "c.allway.order 0x733f1d al=0",
    "c.stop.exit 0x733f9b al=0",
    "c.yield 0x73411b al=1",
    "c.merge 0x733cf5 al=1",
    "walk.exit 0x730051 al=0",
    "walk.stop 0x730176 al=1",
    "walk.gate 0x7301ae al=1",
];

/// The test kind of a delay-count site whose answer the census counts.
#[must_use]
pub const fn site_kind(site: Site) -> Option<usize> {
    match site {
        Site::ExitPre => Some(K_WALK_EXIT),
        Site::ExitAllway => Some(K_ALLWAY_EXIT),
        Site::Allway => Some(K_ALLWAY_ORDER),
        Site::ExitStop => Some(K_STOP_EXIT),
        Site::StopEmpty => Some(K_STOP_UPSTREAM),
        Site::Yield => Some(K_YIELD),
        Site::Green => Some(K_GREEN),
        Site::Merge => Some(K_MERGE),
        _ => None,
    }
}

/// Agent fields the states read at `0x733ada` (as the delay count's).
pub mod field {
    /// Flags.
    pub const FLAGS: u32 = 0x40;
    /// Speed `v` (`f32`).
    pub const SPEED: u32 = 0x15c;
    /// The walk's line distance `lineD` (`f32`, `FLT_MAX` = no line).
    pub const LINE: u32 = 0x188;
    /// The slot leader's `transIdx` (`-1` = none).
    pub const LEADER: u32 = 0x1c0;
}

/// The states of a car's flags, `lineD` and leader index: bit `i` = state
/// kind `S_LINE + i` answers hold.
#[must_use]
pub fn state_holds(flags: u32, line_bits: u32, leader: u32) -> u32 {
    let bit = |b: u32| flags & (1 << b) != 0;
    let line = f32::from_bits(line_bits) < f32::MAX;
    let holds = [
        line,
        bit(0),
        bit(2),
        bit(4),
        flags & (7 << 18) != 0,
        bit(5),
        bit(6),
        bit(7),
        bit(8),
        !bit(9),
        bit(1),
        !bit(10),
        bit(5) && leader != u32::MAX,
    ];
    holds
        .iter()
        .enumerate()
        .fold(0, |m, (i, h)| m | (u32::from(*h) << i))
}

// ---------------------------------------------------------------------------
// Bins.

/// Piece bins `1, 2, 3, 4, 5, 6, 7+`.
pub const BINS: usize = 7;
/// Their names.
pub const BIN_NAMES: [&str; BINS] = ["1", "2", "3", "4", "5", "6", "7+"];

/// The bin of piece `j` (`0` goes to the first).
#[must_use]
pub const fn bin(j: u32) -> usize {
    if j <= 1 {
        0
    } else if j >= 7 {
        6
    } else {
        (j - 1) as usize
    }
}

/// Stage-count bins `1, 2, 3, 4, 5+`.
pub const STAGE_BINS: usize = 5;
/// Their names.
pub const STAGE_NAMES: [&str; STAGE_BINS] = ["1", "2", "3", "4", "5+"];

/// The stage bin of `n >= 1` events.
#[must_use]
pub const fn stage_bin(n: u32) -> usize {
    if n <= 1 {
        0
    } else if n >= 5 {
        4
    } else {
        (n - 1) as usize
    }
}

// ---------------------------------------------------------------------------
// Events.

/// Event row: the snap (bit 0 and `v' <= 0.5` after the update, from `v >
/// 0`).
pub const EV_SNAP: usize = 0;
/// Event rows: a wait bit gained, bits 5, 6, 7, 8.
pub const EV_WAIT: usize = 1;
/// Event row: the first move after a stand (`[A+0x184] > 0` before,
/// moved after the snap).
pub const EV_FIRST_MOVE: usize = 5;
/// Event row: the zero-time exit `0x732394`.
pub const EV_ZERO_EXIT: usize = 6;
/// Event row: the C' box exit `0x734979`.
pub const EV_BOX_EXIT: usize = 7;
/// Event rows: a release by the delay count's kind ([`dc::KINDS`]).
pub const EV_REL: usize = 8;
/// Event rows: the path of a release ([`dc::PATHS`]; an attribute of the
/// release, not a stage of its own).
pub const EV_PATH: usize = EV_REL + dc::KINDS;
/// Event rows: a box entry by site ([`dc::ENTRY_SITES`]).
pub const EV_ENTRY: usize = EV_PATH + dc::PATHS;
/// Number of event rows.
pub const EV_ROWS: usize = EV_ENTRY + dc::ENTRY_SITES;

/// Event row names.
pub const EV_NAMES: [&str; EV_ROWS] = [
    "snap",
    "wait 5 gained",
    "wait 6 gained",
    "wait 7 gained",
    "wait 8 gained",
    "first move",
    "zero-time exit 0x732394",
    "box exit 0x734979",
    "green",
    "yield",
    "allway",
    "stop2 no-opp",
    "stop2 empty",
    "rtor",
    "merge",
    "unknown",
    "bit 9",
    "box",
    "free",
    "entry 0x72ade8",
    "entry 0x733f87",
    "entry 0x734396",
    "entry 0x7346c0",
    "entry 0x734769",
    "entry 0x734826",
];

/// Stage group: a wait bit gained.
pub const G_WAIT: usize = 0;
/// Stage group: a release.
pub const G_REL: usize = 1;
/// Stage group: the first move after a stand.
pub const G_MOVE: usize = 2;
/// Stage group: a box entry.
pub const G_ENTRY: usize = 3;
/// Stage group: a box exit (C' or zero-time).
pub const G_EXIT: usize = 4;
/// Number of stage groups.
pub const GROUPS: usize = 5;

/// The pairs of 1d: (earlier group, later group).
pub const PAIRS: [(usize, usize); 4] = [
    (G_WAIT, G_REL),
    (G_REL, G_MOVE),
    (G_REL, G_ENTRY),
    (G_ENTRY, G_EXIT),
];
/// Their names.
pub const PAIR_NAMES: [&str; 4] = [
    "wait gained then release",
    "release then first move",
    "release then box entry",
    "box entry then box exit",
];

/// The stage group of an event row (`None`: the snap and the path rows).
#[must_use]
pub const fn group_of(row: usize) -> Option<usize> {
    if row >= EV_WAIT && row < EV_WAIT + 4 {
        Some(G_WAIT)
    } else if row == EV_FIRST_MOVE {
        Some(G_MOVE)
    } else if row == EV_ZERO_EXIT || row == EV_BOX_EXIT {
        Some(G_EXIT)
    } else if row >= EV_REL && row < EV_PATH {
        Some(G_REL)
    } else if row >= EV_ENTRY && row < EV_ROWS {
        Some(G_ENTRY)
    } else {
        None
    }
}

// ---------------------------------------------------------------------------
// Cells.

/// Cells per kind: first go by piece, first hold by piece, hold → go flips
/// by piece, go → hold flips by piece, then the two time sums (stamps).
pub const KIND_CELLS: usize = 4 * BINS + 2;
/// Offset in a kind: first answer go.
pub const KC_FIRST_GO: usize = 0;
/// Offset in a kind: first answer hold.
pub const KC_FIRST_HOLD: usize = BINS;
/// Offset in a kind: hold → go flips.
pub const KC_HG: usize = 2 * BINS;
/// Offset in a kind: go → hold flips.
pub const KC_GH: usize = 3 * BINS;
/// Offset in a kind: the game time left at the start of the pieces of the
/// hold → go flips (stamps, 2^-16 `dt`).
pub const KC_HG_T: usize = 4 * BINS;
/// Offset in a kind: the same for go → hold.
pub const KC_GH_T: usize = 4 * BINS + 1;
/// The kinds' cells.
pub const C_KIND: usize = 0;
/// Events by piece ([`EV_ROWS`] × [`BINS`]).
pub const C_EV: usize = C_KIND + KINDS * KIND_CELLS;
/// Stage events per car-frame ([`STAGE_BINS`]).
pub const C_STAGE: usize = C_EV + EV_ROWS * BINS;
/// Car-frames with both members of each pair in order ([`PAIRS`]).
pub const C_PAIR: usize = C_STAGE + STAGE_BINS;
/// Frames by piece count `k` ([`BINS`]).
pub const C_FRAMES_K: usize = C_PAIR + PAIRS.len();
/// Pieces seen.
pub const C_PIECES: usize = C_FRAMES_K + BINS;
/// Car-frames (records finalized).
pub const C_CAR_FRAMES: usize = C_PIECES + 1;
/// Wait bits gained across a frame end (in the events, not in 1d).
pub const C_XGAIN: usize = C_CAR_FRAMES + 1;
/// A body ran outside a census piece.
pub const C_NO_PIECE: usize = C_XGAIN + 1;
/// An implausible agent or entry pointer.
pub const C_BAD_PTR: usize = C_NO_PIECE + 1;
/// A record taken over by another agent.
pub const C_IDENTITY: usize = C_BAD_PTR + 1;
/// `transIdx` at or above [`MAX_IDX`].
pub const C_INDEX_OVER: usize = C_IDENTITY + 1;
/// A stop query `0x730176` without the walk's exitClear call of the same
/// car and leg before it in the piece (not counted).
pub const C_WALK_CURSOR: usize = C_INDEX_OVER + 1;
/// A second walk of a car in one piece (after a hold).
pub const C_WALK_AGAIN: usize = C_WALK_CURSOR + 1;
/// A pending walk of another frame dropped (expected 0).
pub const C_WALK_LOST: usize = C_WALK_AGAIN + 1;
/// The touched list was full (that record is finalized at its next touch).
pub const C_TOUCHED_FULL: usize = C_WALK_LOST + 1;
/// §36.58.11: forced answers by freeze kind and piece, then of them the
/// ones whose original was go (the withheld releases): [`FZ_KINDS`] × 2 ×
/// [`BINS`].
pub const C_FZ: usize = C_TOUCHED_FULL + 1;
/// Number of cells.
pub const CELLS: usize = C_FZ + FZ_KINDS * 2 * BINS;

/// The first cell of freeze kind `fz`: forced (`withheld == false`) or
/// withheld.
#[must_use]
pub const fn fzc(fz: usize, withheld: bool) -> usize {
    C_FZ + fz * 2 * BINS + if withheld { BINS } else { 0 }
}

/// The cell of kind `kind`, offset `off`.
#[must_use]
pub const fn kc(kind: usize, off: usize) -> usize {
    C_KIND + kind * KIND_CELLS + off
}

/// The cell of event row `row`, bin `b`.
#[must_use]
pub const fn ev(row: usize, b: usize) -> usize {
    C_EV + row * BINS + b
}

/// The per-frame cells (plain words, main thread).
#[derive(Debug)]
pub struct CensusCells {
    /// The values.
    pub cells: [AtomicU32; CELLS],
}

impl Default for CensusCells {
    fn default() -> Self {
        Self::new()
    }
}

impl CensusCells {
    /// Zeroed.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            cells: [const { AtomicU32::new(0) }; CELLS],
        }
    }

    /// Adds `v` (saturating).
    pub fn add(&self, i: usize, v: u32) {
        if let Some(c) = self.cells.get(i) {
            c.store(
                c.load(Ordering::Relaxed).saturating_add(v),
                Ordering::Relaxed,
            );
        }
    }

    /// Adds 1.
    pub fn bump(&self, i: usize) {
        self.add(i, 1);
    }

    /// One cell.
    #[must_use]
    pub fn get(&self, i: usize) -> u32 {
        self.cells.get(i).map_or(0, |c| c.load(Ordering::Relaxed))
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
    }
}

/// A copy of the totals.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CensusSnapshot {
    /// The cells, summed.
    pub cells: [u64; CELLS],
    /// Cartraffic frames folded.
    pub frames: u64,
}

impl Default for CensusSnapshot {
    fn default() -> Self {
        Self {
            cells: [0; CELLS],
            frames: 0,
        }
    }
}

impl CensusSnapshot {
    /// One cell.
    #[must_use]
    pub fn get(&self, i: usize) -> u64 {
        self.cells.get(i).copied().unwrap_or(0)
    }

    /// `self - base` (saturating).
    #[must_use]
    pub fn delta(&self, base: &Self) -> Self {
        let mut d = *self;
        for (x, b) in d.cells.iter_mut().zip(base.cells) {
            *x = x.saturating_sub(b);
        }
        d.frames = d.frames.saturating_sub(base.frames);
        d
    }

    /// Every cell at `v` (line-length tests).
    #[must_use]
    pub fn all(v: u64) -> Self {
        Self {
            cells: [v; CELLS],
            frames: v,
        }
    }
}

/// 64-bit totals.
#[derive(Debug)]
pub struct CensusStats {
    cells: [AtomicU64; CELLS],
    frames: AtomicU64,
}

impl Default for CensusStats {
    fn default() -> Self {
        Self::new()
    }
}

impl CensusStats {
    /// Zeroed.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            cells: [const { AtomicU64::new(0) }; CELLS],
            frames: AtomicU64::new(0),
        }
    }

    /// Folds one frame's cells (zero cells add nothing).
    #[inline(never)]
    pub fn fold(&self, c: &[u32; CELLS]) {
        add64(&self.frames, 1);
        for (d, v) in self.cells.iter().zip(c) {
            if *v != 0 {
                add64(d, u64::from(*v));
            }
        }
    }

    /// The totals.
    #[must_use]
    pub fn snapshot(&self) -> CensusSnapshot {
        let mut s = CensusSnapshot::default();
        for (d, v) in s.cells.iter_mut().zip(&self.cells) {
            *d = v.load(Ordering::Relaxed);
        }
        s.frames = self.frames.load(Ordering::Relaxed);
        s
    }

    /// Zeroes everything.
    pub fn reset(&self) {
        for v in self.cells.iter().chain([&self.frames]) {
            v.store(0, Ordering::Relaxed);
        }
    }
}

// ---------------------------------------------------------------------------
// Part 0: the frame and the piece.

/// The frame clock the slot-37 driver publishes (plain words, main
/// thread).
#[derive(Debug, Default)]
pub struct FrameClock {
    /// The frame serial (never 0 once a frame began).
    pub frame: AtomicU32,
    /// `1` while a cartraffic slot-37 frame is open.
    pub car: AtomicU32,
    /// The 1-based piece of the frame (`0` = none begun).
    pub j: AtomicU32,
    /// The piece count `k` of the frame.
    pub k: AtomicU32,
    /// The game time left in the frame at the start of piece `j` (quanta,
    /// 2^-24 `dt`).
    pub left_q: AtomicU32,
    /// The game time left after the start of piece `j` (quanta).
    pub rest_q: AtomicU32,
}

impl FrameClock {
    /// No frame.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            frame: AtomicU32::new(0),
            car: AtomicU32::new(0),
            j: AtomicU32::new(0),
            k: AtomicU32::new(0),
            left_q: AtomicU32::new(0),
            rest_q: AtomicU32::new(0),
        }
    }

    /// Back to no frame (the serial is kept, so it never repeats).
    pub fn close(&self) {
        self.car.store(0, Ordering::Relaxed);
        self.j.store(0, Ordering::Relaxed);
    }

    /// The current piece (`None` outside a cartraffic piece).
    #[must_use]
    pub fn piece(&self) -> Option<Piece> {
        let j = self.j.load(Ordering::Relaxed);
        if self.car.load(Ordering::Relaxed) == 0 || j == 0 {
            return None;
        }
        Some(Piece {
            frame: self.frame.load(Ordering::Relaxed),
            j,
            left: self.left_q.load(Ordering::Relaxed) >> 8,
        })
    }
}

/// One piece as the bodies see it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Piece {
    /// The frame serial.
    pub frame: u32,
    /// The 1-based piece.
    pub j: u32,
    /// The game time left at its start, in stamps (2^-16 `dt`).
    pub left: u32,
}

/// The quanta of a step of `h` (`0` for an invalid step).
#[must_use]
pub fn quanta(h: f32) -> u32 {
    crate::crossing::headway::quanta(h).unwrap_or(0)
}

/// The piece count and the total quanta of a slot-37 plan of `dt`: one
/// piece of `dt` for a pass-through, `k` pieces for a split.
#[must_use]
pub fn plan_pieces(plan: &crate::car_step::CarStepPlan, dt: f32) -> (u32, u32) {
    use crate::car_step::PlanKind;
    match plan.kind {
        PlanKind::Pass(_) => (1, quanta(dt)),
        PlanKind::Split { pieces, .. } => {
            let k = pieces.k.max(1);
            let total = quanta(pieces.step)
                .saturating_mul(k - 1)
                .saturating_add(quanta(pieces.last));
            (k, total)
        }
    }
}

// ---------------------------------------------------------------------------
// The per-car records.

/// Records (`transIdx` below this; as the delay count).
pub const MAX_IDX: u32 = dc::MAX_IDX;

/// Words per record.
pub const REC_WORDS: usize = 32;
/// The agent (`0` = empty).
pub const R_AGENT: usize = 0;
/// The frame serial of the per-frame words (`0` = none).
pub const R_FRAME: usize = 1;
/// The frame serial the per-frame words were finalized for.
pub const R_DONE: usize = 2;
/// The kind bytes ([`KINDS`] bytes in 6 words): bits 0-1 the first answer
/// (`0` none, `1` go, `2` hold), bit 2 flipped.
pub const R_KIND: usize = 3;
/// The pending walk: bits 0-7 its piece (`0` = none), bits 8-10 the walk
/// kinds asked, bits 12-13 the held kind (`wk + 1`; `0` = no hold).
pub const R_WALK: usize = 9;
/// The pending walk's frame.
pub const R_WALK_FRAME: usize = 10;
/// The pending walk's time left at the start of its piece (stamps).
pub const R_WALK_LEFT: usize = 11;
/// §36.58.11: the frame of the car's piece-1 walk hold.
pub const R_FZ_FRAME: usize = 12;
/// Its walk kind (`wk + 1`).
pub const R_FZ_KIND: usize = 13;
/// Its leg identity, first word.
pub const R_FZ_A: usize = 14;
/// Its leg identity, second word.
pub const R_FZ_B: usize = 15;
/// The flags at the car's last visit of `0x733ada`.
pub const R_PREV_FLAGS: usize = 16;
/// The piece of that visit (`0` = none).
pub const R_PREV_J: usize = 17;
/// Its frame.
pub const R_PREV_FRAME: usize = 18;
/// Its event clock.
pub const R_PREV_CLOCK: usize = 19;
/// Stage events this frame.
pub const R_EVENTS: usize = 20;
/// Stage groups seen this frame (bit = group).
pub const R_GROUPS: usize = 21;
/// The event clock of each group's first event this frame.
pub const R_GFIRST: usize = 22;
/// The event clock of each group's last event this frame.
pub const R_GLAST: usize = R_GFIRST + GROUPS;
const _: () = assert!(R_GLAST + GROUPS == REC_WORDS);
const _: () = assert!(R_KIND + KINDS.div_ceil(4) == R_WALK);

/// One record (plain words, main thread).
#[derive(Debug)]
pub struct Rec {
    w: [AtomicU32; REC_WORDS],
}

impl Rec {
    /// Empty.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            w: [const { AtomicU32::new(0) }; REC_WORDS],
        }
    }

    /// One word.
    #[must_use]
    pub fn get(&self, i: usize) -> u32 {
        self.w.get(i).map_or(0, |w| w.load(Ordering::Relaxed))
    }

    /// Sets one word.
    pub fn set(&self, i: usize, v: u32) {
        if let Some(w) = self.w.get(i) {
            w.store(v, Ordering::Relaxed);
        }
    }

    fn clear_range(&self, from: usize, to: usize) {
        for w in self.w.iter().take(to).skip(from) {
            w.store(0, Ordering::Relaxed);
        }
    }

    /// The kind byte of `kind`.
    #[must_use]
    pub fn kind(&self, kind: usize) -> u32 {
        (self.get(R_KIND + kind / 4) >> (8 * (kind % 4))) & 0xff
    }

    fn set_kind(&self, kind: usize, v: u32) {
        let (i, s) = (R_KIND + kind / 4, 8 * (kind % 4));
        self.set(i, (self.get(i) & !(0xff << s)) | ((v & 0xff) << s));
    }
}

impl Default for Rec {
    fn default() -> Self {
        Self::new()
    }
}

/// The per-car table (2 MiB in `.bss`).
#[derive(Debug)]
pub struct Recs {
    recs: [Rec; MAX_IDX as usize],
}

impl Recs {
    /// Every record empty.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            recs: [const { Rec::new() }; MAX_IDX as usize],
        }
    }

    /// Empties every record.
    pub fn clear(&self) {
        for r in &self.recs {
            if r.get(R_AGENT) != 0 {
                r.clear_range(0, REC_WORDS);
            }
        }
    }

    /// Record `ti`.
    #[must_use]
    pub fn rec(&self, ti: u32) -> Option<&Rec> {
        self.recs.get(ti as usize)
    }
}

impl Default for Recs {
    fn default() -> Self {
        Self::new()
    }
}

/// The records touched in the current frame (finalized at its end).
#[derive(Debug)]
pub struct Touched {
    n: AtomicU32,
    ti: [AtomicU16; MAX_IDX as usize],
}

impl Touched {
    /// Empty.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            n: AtomicU32::new(0),
            ti: [const { AtomicU16::new(0) }; MAX_IDX as usize],
        }
    }

    /// Appends `ti` (`false` when full).
    pub fn push(&self, ti: u32) -> bool {
        let n = self.n.load(Ordering::Relaxed) as usize;
        let Some(slot) = self.ti.get(n) else {
            return false;
        };
        slot.store(ti as u16, Ordering::Relaxed);
        self.n.store(n as u32 + 1, Ordering::Relaxed);
        true
    }

    /// Entries.
    #[must_use]
    pub fn len(&self) -> usize {
        (self.n.load(Ordering::Relaxed) as usize).min(self.ti.len())
    }

    /// `true` when empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Entry `i`.
    #[must_use]
    pub fn at(&self, i: usize) -> u32 {
        self.ti
            .get(i)
            .map_or(0, |t| u32::from(t.load(Ordering::Relaxed)))
    }

    /// Empties the list.
    pub fn clear(&self) {
        self.n.store(0, Ordering::Relaxed);
    }
}

impl Default for Touched {
    fn default() -> Self {
        Self::new()
    }
}

/// The walk's last exitClear call `0x730051` (the stop query `0x730176`
/// that follows it at the same leg has no entry argument).
#[derive(Debug, Default)]
pub struct Cursor {
    /// The agent (`0` = none).
    pub agent: AtomicU32,
    /// Its `transIdx`.
    pub ti: AtomicU32,
    /// The leg's link (exitClear's third argument; the stop query's
    /// second).
    pub link: AtomicU32,
    /// The frame.
    pub frame: AtomicU32,
    /// The piece.
    pub j: AtomicU32,
}

impl Cursor {
    /// None.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            agent: AtomicU32::new(0),
            ti: AtomicU32::new(0),
            link: AtomicU32::new(0),
            frame: AtomicU32::new(0),
            j: AtomicU32::new(0),
        }
    }

    /// Forgets it.
    pub fn clear(&self) {
        self.agent.store(0, Ordering::Relaxed);
    }
}

/// The switch (the head-release stubs read [`Self::on`] by symbol).
#[repr(C)]
#[derive(Debug, Default)]
pub struct CensusState {
    /// `1` while armed.
    pub on: AtomicU32,
    /// §36.58.11 the freeze mask (`0` = off).
    pub freeze: AtomicU32,
}

impl CensusState {
    /// Off.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            on: AtomicU32::new(0),
            freeze: AtomicU32::new(0),
        }
    }

    /// `true` while armed.
    #[must_use]
    pub fn on(&self) -> bool {
        self.on.load(Ordering::Acquire) != 0
    }

    /// The freeze mask.
    #[must_use]
    pub fn freeze(&self) -> u32 {
        self.freeze.load(Ordering::Relaxed)
    }
}

/// `a` is before `b` (event clocks, wrapping).
#[must_use]
pub const fn before(a: u32, b: u32) -> bool {
    (a.wrapping_sub(b) as i32) < 0
}

// ---------------------------------------------------------------------------
// The census.

/// The whole state, portable (the live one is [`live_state`]).
pub struct Census<'a> {
    /// Switch.
    pub state: &'a CensusState,
    /// The frame clock.
    pub fc: &'a FrameClock,
    /// The per-car table.
    pub recs: &'a Recs,
    /// The records touched in the frame.
    pub touched: &'a Touched,
    /// The walk's last exitClear call.
    pub cursor: &'a Cursor,
    /// The event clock (order of the events in the frame; never 0).
    pub clock: &'a AtomicU32,
    /// Cells.
    pub cells: &'a CensusCells,
    /// Totals.
    pub stats: &'a CensusStats,
}

impl Census<'_> {
    /// Clears everything and arms (count only).
    pub fn arm(&self) {
        self.arm_with(0);
    }

    /// Clears everything and arms with the freeze mask `freeze`.
    pub fn arm_with(&self, freeze: u32) {
        self.state.on.store(0, Ordering::Release);
        self.clear_run();
        self.cells.reset();
        self.stats.reset();
        self.state
            .freeze
            .store(freeze & FREEZE_ALL, Ordering::Relaxed);
        self.state.on.store(1, Ordering::Release);
    }

    fn clear_run(&self) {
        self.recs.clear();
        self.touched.clear();
        self.cursor.clear();
        self.fc.close();
        self.clock.store(0, Ordering::Relaxed);
    }

    /// Every body passes through from now on (any thread).
    pub fn disarm(&self) {
        self.state.on.store(0, Ordering::Release);
    }

    /// Disarms and clears the table and the cells (the totals stay for the
    /// drain line).
    pub fn unbind(&self) {
        self.disarm();
        self.clear_run();
        self.cells.reset();
    }

    /// `true` while armed.
    #[must_use]
    pub fn on(&self) -> bool {
        self.state.on()
    }

    // -- Part 0 -----------------------------------------------------------

    /// The slot-37 driver, before the plan runs: a new frame of `k` pieces
    /// and `total_q` quanta for the cartraffic instance (`car`), else no
    /// census frame. The previous frame's records are finalized first.
    pub fn frame_begin(&self, car: bool, k: u32, total_q: u32) {
        self.finalize_touched();
        self.cursor.clear();
        if !car {
            self.fc.close();
            return;
        }
        let f = self.fc.frame.load(Ordering::Relaxed).wrapping_add(1).max(1);
        self.fc.frame.store(f, Ordering::Relaxed);
        self.fc.j.store(0, Ordering::Relaxed);
        self.fc.k.store(k, Ordering::Relaxed);
        self.fc.rest_q.store(total_q, Ordering::Relaxed);
        self.fc.left_q.store(total_q, Ordering::Relaxed);
        self.fc.car.store(1, Ordering::Relaxed);
        self.cells.bump(C_FRAMES_K + bin(k));
    }

    /// The slot-37 driver, before each piece of `h_q` quanta.
    pub fn piece_begin(&self, h_q: u32) {
        if self.fc.car.load(Ordering::Relaxed) == 0 {
            return;
        }
        let j = self.fc.j.load(Ordering::Relaxed).saturating_add(1);
        let rest = self.fc.rest_q.load(Ordering::Relaxed);
        self.fc.j.store(j, Ordering::Relaxed);
        self.fc.left_q.store(rest, Ordering::Relaxed);
        self.fc
            .rest_q
            .store(rest.saturating_sub(h_q), Ordering::Relaxed);
        self.cursor.clear();
        self.cells.bump(C_PIECES);
    }

    /// The end of the cartraffic `DtUpdate`: the frame's records finalized,
    /// the cells folded, no piece open.
    pub fn frame_end(&self) {
        self.finalize_touched();
        self.fc.close();
        self.cursor.clear();
        let c = self.cells.take();
        self.stats.fold(&c);
    }

    fn finalize_touched(&self) {
        for i in 0..self.touched.len() {
            if let Some(r) = self.recs.rec(self.touched.at(i)) {
                self.finalize(r);
            }
        }
        self.touched.clear();
    }

    // -- records ----------------------------------------------------------

    fn tick(&self) -> u32 {
        let v = self.clock.load(Ordering::Relaxed).wrapping_add(1).max(1);
        self.clock.store(v, Ordering::Relaxed);
        v
    }

    /// The piece now (`None`: counted, outside a census piece).
    fn piece(&self) -> Option<Piece> {
        let p = self.fc.piece();
        if p.is_none() {
            self.cells.bump(C_NO_PIECE);
        }
        p
    }

    /// The record of `ti` for `agent` in piece `p`: taken over when it held
    /// another agent; its per-frame words finalized and reset when they
    /// are of another frame.
    pub fn rec_ti(&self, ti: u32, agent: u32, p: Piece) -> Option<&Rec> {
        if !dc::plausible(agent) {
            self.cells.bump(C_BAD_PTR);
            return None;
        }
        let Some(r) = self.recs.rec(ti) else {
            self.cells.bump(C_INDEX_OVER);
            return None;
        };
        let a = r.get(R_AGENT);
        if a != agent {
            if a != 0 {
                self.cells.bump(C_IDENTITY);
                self.finalize(r);
            }
            r.clear_range(0, REC_WORDS);
            r.set(R_AGENT, agent);
        }
        if r.get(R_FRAME) != p.frame {
            self.finalize(r);
            r.clear_range(R_KIND, R_WALK_LEFT + 1);
            r.clear_range(R_EVENTS, REC_WORDS);
            r.set(R_FRAME, p.frame);
            if !self.touched.push(ti) {
                self.cells.bump(C_TOUCHED_FULL);
            }
        }
        Some(r)
    }

    /// The record of the car of `entry` (its `transIdx` through `rd`).
    fn rec_entry(
        &self,
        rd: &impl Fn(u32) -> u32,
        entry: u32,
        agent: u32,
        p: Piece,
    ) -> Option<(&Rec, u32)> {
        if !dc::plausible(entry) || !dc::plausible(agent) {
            self.cells.bump(C_BAD_PTR);
            return None;
        }
        let ti = rd(entry.wrapping_add(dc::FACTS.trans_idx));
        self.rec_ti(ti, agent, p).map(|r| (r, ti))
    }

    /// The per-frame words of `r` counted once: the pending walk applied,
    /// the stage events and the pairs.
    fn finalize(&self, r: &Rec) {
        let f = r.get(R_FRAME);
        if f == 0 || r.get(R_DONE) == f {
            return;
        }
        self.apply_walk(r);
        r.set(R_DONE, f);
        self.cells.bump(C_CAR_FRAMES);
        let n = r.get(R_EVENTS);
        if n > 0 {
            self.cells.bump(C_STAGE + stage_bin(n));
        }
        let g = r.get(R_GROUPS);
        for (i, (x, y)) in PAIRS.iter().enumerate() {
            if g & (1 << x) != 0
                && g & (1 << y) != 0
                && before(r.get(R_GFIRST + x), r.get(R_GLAST + y))
            {
                self.cells.bump(C_PAIR + i);
            }
        }
    }

    /// One answer of kind `kind` for the record's car at piece `p`.
    fn answer(&self, r: &Rec, kind: usize, hold: bool, p: Piece) {
        let b = r.kind(kind);
        let first = b & 3;
        if first == 0 {
            r.set_kind(kind, if hold { 2 } else { 1 });
            let off = if hold { KC_FIRST_HOLD } else { KC_FIRST_GO };
            self.cells.bump(kc(kind, off) + bin(p.j));
        } else if b & 4 == 0 && (first == 2) != hold {
            r.set_kind(kind, b | 4);
            let (off, t) = if first == 2 {
                (KC_HG, KC_HG_T)
            } else {
                (KC_GH, KC_GH_T)
            };
            self.cells.bump(kc(kind, off) + bin(p.j));
            self.cells.add(kc(kind, t), p.left);
        }
    }

    // -- 1a: tests ----------------------------------------------------------

    /// A C test (`kind` of [`site_kind`], not a walk kind) of the car of
    /// `entry` / `agent`, answered `eax`.
    pub fn test(&self, rd: &impl Fn(u32) -> u32, kind: usize, entry: u32, agent: u32, eax: u32) {
        let Some(p) = self.piece() else { return };
        let Some((r, _)) = self.rec_entry(rd, entry, agent, p) else {
            return;
        };
        self.answer(r, kind, is_hold(kind, eax), p);
    }

    /// The pending walk of `r`, applied to its kinds at the walk's piece.
    fn apply_walk(&self, r: &Rec) {
        let w = r.get(R_WALK);
        let j = w & 0xff;
        if j == 0 {
            return;
        }
        r.set(R_WALK, 0);
        if r.get(R_WALK_FRAME) != r.get(R_FRAME) {
            self.cells.bump(C_WALK_LOST);
            return;
        }
        let p = Piece {
            frame: r.get(R_WALK_FRAME),
            j,
            left: r.get(R_WALK_LEFT),
        };
        let held = (w >> 12) & 3;
        for (wk, kind) in WALK_KINDS.iter().enumerate() {
            if w & (1 << (8 + wk)) != 0 {
                self.answer(r, *kind, held == wk as u32 + 1, p);
            }
        }
    }

    /// One walk test (`wk` 0 exit, 1 stop, 2 gate) of the record's car at
    /// piece `p`, `hold` the original's answer. The walk of a piece is one
    /// walk: a test at another piece (or after a hold in the same piece)
    /// starts the next one, after the pending one is applied.
    fn walk_test(&self, r: &Rec, wk: usize, hold: bool, p: Piece) {
        let w = r.get(R_WALK);
        let pj = w & 0xff;
        let jj = p.j.min(255);
        let same = pj != 0 && pj == jj && r.get(R_WALK_FRAME) == p.frame;
        let mut w = if same && (w >> 12) & 3 == 0 {
            w
        } else {
            if same {
                self.cells.bump(C_WALK_AGAIN);
            }
            self.apply_walk(r);
            r.set(R_WALK_FRAME, p.frame);
            r.set(R_WALK_LEFT, p.left);
            jj
        };
        w |= 1 << (8 + wk);
        if hold {
            w |= (wk as u32 + 1) << 12;
        }
        r.set(R_WALK, w);
    }

    /// The walk's exitClear `0x730051` (`e, A, link, dir`), answered `eax`;
    /// sets the cursor for the stop query of the same leg. Returns the
    /// `eax` the stub returns: the original's, or with the walk freeze a
    /// forced hold.
    pub fn walk_exit(&self, rd: &impl Fn(u32) -> u32, args: &[u32; 8], eax: u32) -> u32 {
        self.cursor.clear();
        let Some(p) = self.piece() else { return eax };
        let Some((r, ti)) = self.rec_entry(rd, args[0], args[1], p) else {
            return eax;
        };
        self.walk_test(r, 0, is_hold(K_WALK_EXIT, eax), p);
        let c = self.cursor;
        c.ti.store(ti, Ordering::Relaxed);
        c.link.store(args[2], Ordering::Relaxed);
        c.frame.store(p.frame, Ordering::Relaxed);
        c.j.store(p.j, Ordering::Relaxed);
        c.agent.store(args[1], Ordering::Relaxed);
        self.walk_freeze(r, 0, (args[2], args[3]), eax, p)
    }

    /// The walk's stop query `0x730176` (`nd, link`; agent `ebp`), answered
    /// `eax`: the car and the leg of the walk's exitClear call before it.
    /// Returns the `eax` the stub returns (as [`Self::walk_exit`]).
    pub fn walk_stop(&self, agent: u32, nd: u32, link: u32, eax: u32) -> u32 {
        let Some(p) = self.piece() else { return eax };
        let c = self.cursor;
        if agent == 0
            || c.agent.load(Ordering::Relaxed) != agent
            || c.link.load(Ordering::Relaxed) != link
            || c.frame.load(Ordering::Relaxed) != p.frame
            || c.j.load(Ordering::Relaxed) != p.j
        {
            self.cells.bump(C_WALK_CURSOR);
            return eax;
        }
        let Some(r) = self.rec_ti(c.ti.load(Ordering::Relaxed), agent, p) else {
            return eax;
        };
        self.walk_test(r, 1, is_hold(K_WALK_STOP, eax), p);
        self.walk_freeze(r, 1, (nd, link), eax, p)
    }

    /// The walk's gate `0x7301ae` (`e, A, link, dir, k`), answered `eax`.
    /// Returns the `eax` the stub returns (as [`Self::walk_exit`]).
    pub fn walk_gate(
        &self,
        rd: &impl Fn(u32) -> u32,
        e: u32,
        agent: u32,
        leg: (u32, u32),
        eax: u32,
    ) -> u32 {
        let Some(p) = self.piece() else { return eax };
        let Some((r, _)) = self.rec_entry(rd, e, agent, p) else {
            return eax;
        };
        self.walk_test(r, 2, is_hold(K_WALK_GATE, eax), p);
        self.walk_freeze(r, 2, leg, eax, p)
    }

    /// §36.58.11 `walk`: at piece 1 a hold of walk kind `wk` at leg `leg`
    /// is recorded; at a later piece of the same frame the same test of the
    /// same car at the same leg answers hold. Never at piece 1, never in the
    /// go direction (a forced answer is the hold whatever the original
    /// said). The identity: `(link, dir)` (arguments 3, 4) at `0x730051` and
    /// `0x7301ae`; `(nd, link)` (arguments 1, 2) at `0x730176`.
    fn walk_freeze(&self, r: &Rec, wk: usize, leg: (u32, u32), eax: u32, p: Piece) -> u32 {
        let kind = WALK_KINDS[wk.min(2)];
        let hold = is_hold(kind, eax);
        if p.j <= 1 {
            if hold {
                r.set(R_FZ_FRAME, p.frame);
                r.set(R_FZ_KIND, wk as u32 + 1);
                r.set(R_FZ_A, leg.0);
                r.set(R_FZ_B, leg.1);
            }
            return eax;
        }
        if self.state.freeze() & FREEZE_WALK == 0
            || r.get(R_FZ_FRAME) != p.frame
            || r.get(R_FZ_KIND) != wk as u32 + 1
            || (r.get(R_FZ_A), r.get(R_FZ_B)) != leg
        {
            return eax;
        }
        self.forced(FZ_WALK_EXIT + wk.min(2), hold, p);
        hold_value(kind, eax)
    }

    /// Counts a forced answer of freeze kind `fz` at piece `p` (`hold`: the
    /// original's answer was already the hold).
    fn forced(&self, fz: usize, hold: bool, p: Piece) {
        self.cells.bump(fzc(fz, false) + bin(p.j));
        if !hold {
            self.cells.bump(fzc(fz, true) + bin(p.j));
        }
    }

    /// §36.58.11 `release`: pass C's release test of freeze kind `fz` (test
    /// kind `kind`) answers hold at every piece after the first. The
    /// original ran; its answer is counted by the census before this.
    fn release_freeze(&self, fz: usize, kind: usize, eax: u32) -> u32 {
        if self.state.freeze() & FREEZE_RELEASE == 0 {
            return eax;
        }
        let Some(p) = self.fc.piece() else {
            return eax;
        };
        if p.j <= 1 {
            return eax;
        }
        self.forced(fz, is_hold(kind, eax), p);
        hold_value(kind, eax)
    }

    /// A delay-count generic stub's post, before the delay count's own post
    /// body: the census of its test (if the site is one). Returns the
    /// `eax` the stub returns and the delay count's post body sees: the
    /// original's, or with the freeze a forced hold (`0x730051`,
    /// `0x733f1d`, `0x733f9b`, `0x73411b`, `0x733cf5` only).
    pub fn on_delay_post(&self, rd: &impl Fn(u32) -> u32, site: Site, r: &Regs) -> u32 {
        match site {
            Site::ExitPre => self.walk_exit(rd, &r.args, r.eax),
            Site::ExitAllway | Site::Allway | Site::ExitStop | Site::Merge => {
                let Some(k) = site_kind(site) else {
                    return r.eax;
                };
                self.test(rd, k, r.args[0], r.args[1], r.eax);
                match site {
                    Site::Allway => self.release_freeze(FZ_ALLWAY, k, r.eax),
                    Site::ExitStop => self.release_freeze(FZ_STOP, k, r.eax),
                    Site::Merge => self.release_freeze(FZ_MERGE, k, r.eax),
                    _ => r.eax,
                }
            }
            Site::StopEmpty | Site::Yield | Site::Green => {
                let Some(k) = site_kind(site) else {
                    return r.eax;
                };
                self.test(rd, k, r.ebx, r.esi, r.eax);
                if site == Site::Yield {
                    self.release_freeze(FZ_YIELD, k, r.eax)
                } else {
                    r.eax
                }
            }
            _ => r.eax,
        }
    }

    // -- 1b, 1c: states and events ------------------------------------------

    fn stage(&self, r: &Rec, g: usize, clock: u32) {
        r.set(R_EVENTS, r.get(R_EVENTS).saturating_add(1));
        let gs = r.get(R_GROUPS);
        if gs & (1 << g) == 0 {
            r.set(R_GROUPS, gs | (1 << g));
            r.set(R_GFIRST + g, clock);
        }
        r.set(R_GLAST + g, clock);
    }

    /// An event of row `row` for the record's car at piece `p`.
    fn event(&self, r: &Rec, row: usize, p: Piece, clock: u32) {
        self.cells.bump(ev(row, bin(p.j)));
        match group_of(row) {
            Some(g) => self.stage(r, g, clock),
            None if row == EV_SNAP => r.set(R_EVENTS, r.get(R_EVENTS).saturating_add(1)),
            None => {}
        }
    }

    /// The speed update `0x733ada` of the car `agent` with record `ti`, after
    /// the original: `t_bits` / `v0_bits` = `[A+0x184]` / `[A+0x15c]`
    /// before the call. One read of the states per car per piece.
    pub fn on_move(
        &self,
        rd: &impl Fn(u32) -> u32,
        agent: u32,
        ti: u32,
        t_bits: u32,
        v0_bits: u32,
    ) {
        let Some(p) = self.piece() else { return };
        let Some(r) = self.rec_ti(ti, agent, p) else {
            return;
        };
        let flags = rd(agent.wrapping_add(field::FLAGS));
        let v1 = rd(agent.wrapping_add(field::SPEED));
        let line = rd(agent.wrapping_add(field::LINE));
        let leader = rd(agent.wrapping_add(field::LEADER));
        let holds = state_holds(flags, line, leader);
        for i in 0..KINDS - TESTS {
            self.answer(r, S_LINE + i, holds & (1 << i) != 0, p);
        }
        let c = self.tick();
        if flags & dc::FACTS.bit_stop != 0
            && v1 & 0x7FFF_FFFF <= dc::FACTS.snap_bits
            && dc::positive(v0_bits)
        {
            self.event(r, EV_SNAP, p, c);
        }
        if dc::moved(flags, v1) && dc::positive(t_bits) {
            self.event(r, EV_FIRST_MOVE, p, c);
        }
        let pj = r.get(R_PREV_J);
        if pj != 0 {
            let gained = flags & !r.get(R_PREV_FLAGS) & 0x1e0;
            let same = r.get(R_PREV_FRAME) == p.frame;
            for b in 0..4 {
                if gained & (0x20 << b) != 0 {
                    self.cells.bump(ev(EV_WAIT + b, bin(pj)));
                    if same {
                        self.stage(r, G_WAIT, r.get(R_PREV_CLOCK));
                    } else {
                        self.cells.bump(C_XGAIN);
                    }
                }
            }
        }
        r.set(R_PREV_FLAGS, flags);
        r.set(R_PREV_J, p.j.clamp(1, 255));
        r.set(R_PREV_FRAME, p.frame);
        r.set(R_PREV_CLOCK, c);
    }

    /// [`Self::on_move`] with the entry instead of the record index.
    pub fn on_move_entry(
        &self,
        rd: &impl Fn(u32) -> u32,
        agent: u32,
        entry: u32,
        t_bits: u32,
        v0_bits: u32,
    ) {
        if !dc::plausible(entry) || !dc::plausible(agent) {
            if self.fc.piece().is_some() {
                self.cells.bump(C_BAD_PTR);
            }
            return;
        }
        let ti = rd(entry.wrapping_add(dc::FACTS.trans_idx));
        self.on_move(rd, agent, ti, t_bits, v0_bits);
    }

    /// A release the delay count recorded (`kind` and `path` words) for the
    /// car of `entry` / `agent`.
    pub fn release(
        &self,
        rd: &impl Fn(u32) -> u32,
        entry: u32,
        agent: u32,
        kind: usize,
        path: usize,
    ) {
        let Some(p) = self.piece() else { return };
        let Some((r, _)) = self.rec_entry(rd, entry, agent, p) else {
            return;
        };
        let c = self.tick();
        self.event(r, EV_REL + kind.min(dc::KINDS - 1), p, c);
        self.cells
            .bump(ev(EV_PATH + path.min(dc::PATHS - 1), bin(p.j)));
    }

    /// A box entry the delay count counted at entry site `k`.
    pub fn box_entry(&self, rd: &impl Fn(u32) -> u32, entry: u32, agent: u32, k: usize) {
        let Some(p) = self.piece() else { return };
        let Some((r, _)) = self.rec_entry(rd, entry, agent, p) else {
            return;
        };
        let c = self.tick();
        self.event(r, EV_ENTRY + k.min(dc::ENTRY_SITES - 1), p, c);
    }

    /// A box exit: the zero-time exit `0x732394` (`zero`) or the C' exit
    /// `0x734979`, after the original.
    pub fn box_exit(&self, rd: &impl Fn(u32) -> u32, entry: u32, agent: u32, zero: bool) {
        let Some(p) = self.piece() else { return };
        let Some((r, _)) = self.rec_entry(rd, entry, agent, p) else {
            return;
        };
        let c = self.tick();
        self.event(r, if zero { EV_ZERO_EXIT } else { EV_BOX_EXIT }, p, c);
    }
}

// ---------------------------------------------------------------------------
// The live statics.

/// The live switch.
pub static STATE: CensusState = CensusState::new();
/// The live frame clock.
pub static FC: FrameClock = FrameClock::new();
/// The live per-car table.
pub static RECS: Recs = Recs::new();
/// The live touched list.
pub static TOUCHED: Touched = Touched::new();
/// The live walk cursor.
pub static CURSOR: Cursor = Cursor::new();
/// The live event clock.
pub static CLOCK: AtomicU32 = AtomicU32::new(0);
/// The live cells.
pub static CELLS_LIVE: CensusCells = CensusCells::new();
/// The live totals.
pub static STATS: CensusStats = CensusStats::new();
/// `1` once installed this session; cleared at drain.
pub static INSTALLED: AtomicU32 = AtomicU32::new(0);

/// The live state.
#[must_use]
pub fn live_state() -> Census<'static> {
    Census {
        state: &STATE,
        fc: &FC,
        recs: &RECS,
        touched: &TOUCHED,
        cursor: &CURSOR,
        clock: &CLOCK,
        cells: &CELLS_LIVE,
        stats: &STATS,
    }
}

/// `true` once installed.
#[must_use]
pub fn installed() -> bool {
    INSTALLED.load(Ordering::Acquire) != 0
}

/// `true` while armed (one atomic load).
#[must_use]
pub fn frame_on() -> bool {
    STATE.on()
}

/// Part 0, the slot-37 driver before the plan runs (one atomic load when
/// off): a census frame for the cartraffic instance (`car`).
pub fn live_frame_begin(car: bool, plan: &crate::car_step::CarStepPlan, dt: f32) {
    if !STATE.on() {
        return;
    }
    let (k, total) = plan_pieces(plan, dt);
    live_state().frame_begin(car, k, total);
}

/// Part 0, the slot-37 driver before each piece of `h` (one atomic load
/// when off; nothing outside a cartraffic frame).
pub fn live_piece_begin(h: f32) {
    if STATE.on() {
        live_state().piece_begin(quanta(h));
    }
}

/// The end of the cartraffic `DtUpdate` (one atomic load when off).
pub fn live_frame_end() {
    if STATE.on() {
        live_state().frame_end();
    }
}

/// Every body passes through from now on.
pub fn disarm() {
    STATE.on.store(0, Ordering::Release);
}

// ---------------------------------------------------------------------------
// Lines (each under 1,900 bytes).

fn bins(
    f: &mut core::fmt::Formatter<'_>,
    s: &CensusSnapshot,
    at: usize,
    n: usize,
) -> core::fmt::Result {
    f.write_str("[")?;
    for i in 0..n {
        let sep = if i == 0 { "" } else { " " };
        write!(f, "{sep}{}", s.get(at + i))?;
    }
    f.write_str("]")
}

fn bin_names(f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
    f.write_str("by piece [")?;
    for (i, n) in BIN_NAMES.iter().enumerate() {
        let sep = if i == 0 { "" } else { " " };
        write!(f, "{sep}{n}")?;
    }
    f.write_str("]")
}

/// The body of the `decision census` lines: frames, pieces, stages, pairs
/// and checks.
pub struct MainLine<'a>(pub &'a CensusSnapshot);

impl core::fmt::Display for MainLine<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let s = self.0;
        let g = |i| s.get(i);
        write!(
            f,
            "frames {}; frames by pieces k [1 2 3 4 5 6 7+] ",
            s.frames
        )?;
        bins(f, s, C_FRAMES_K, BINS)?;
        write!(
            f,
            "; pieces {}; car-frames {}; stage events per car-frame [1 2 3 4 5+] ",
            g(C_PIECES),
            g(C_CAR_FRAMES)
        )?;
        bins(f, s, C_STAGE, STAGE_BINS)?;
        f.write_str("; car-frames with")?;
        for (i, n) in PAIR_NAMES.iter().enumerate() {
            let sep = if i == 0 { "" } else { "," };
            write!(f, "{sep} {n} {}", g(C_PAIR + i))?;
        }
        write!(
            f,
            "; wait bits gained across a frame end {}; checks: no piece {}, bad ptr {}, identity {}, index over {}, walk cursor {}, walk again {}, walk lost {}, touched full {}",
            g(C_XGAIN),
            g(C_NO_PIECE),
            g(C_BAD_PTR),
            g(C_IDENTITY),
            g(C_INDEX_OVER),
            g(C_WALK_CURSOR),
            g(C_WALK_AGAIN),
            g(C_WALK_LOST),
            g(C_TOUCHED_FULL),
        )
    }
}

/// The body of one `decision census <kind>` line.
pub struct KindLine<'a>(pub &'a CensusSnapshot, pub usize);

impl core::fmt::Display for KindLine<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let (s, k) = (self.0, self.1.min(KINDS - 1));
        write!(f, "{} ({}): ", KIND_NAMES[k], KIND_WHERE[k])?;
        bin_names(f)?;
        f.write_str("; first go ")?;
        bins(f, s, kc(k, KC_FIRST_GO), BINS)?;
        f.write_str(", first hold ")?;
        bins(f, s, kc(k, KC_FIRST_HOLD), BINS)?;
        f.write_str("; hold->go ")?;
        bins(f, s, kc(k, KC_HG), BINS)?;
        write!(f, " game s left {}", dc::SecS(s.get(kc(k, KC_HG_T))))?;
        f.write_str("; go->hold ")?;
        bins(f, s, kc(k, KC_GH), BINS)?;
        write!(f, " game s left {}", dc::SecS(s.get(kc(k, KC_GH_T))))
    }
}

/// The event lines: `0` the stages (snap, wait bits, first move, exits),
/// `1` the releases by kind, `2` the paths and the box entries.
pub const EVENT_LINES: [(&str, core::ops::Range<usize>); 3] = [
    (" events", EV_SNAP..EV_REL),
    (" events release", EV_REL..EV_PATH),
    (" events path entry", EV_PATH..EV_ROWS),
];

/// The body of one `decision census events ...` line (rows `rows`).
pub struct EventLine<'a>(pub &'a CensusSnapshot, pub core::ops::Range<usize>);

impl core::fmt::Display for EventLine<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let s = self.0;
        bin_names(f)?;
        for row in self.1.clone().filter(|r| *r < EV_ROWS) {
            write!(f, "; {} ", EV_NAMES[row])?;
            bins(f, s, ev(row, 0), BINS)?;
        }
        Ok(())
    }
}

/// The body of the `decision freeze release` (`walk == false`: the four
/// release tests of pass C) or `decision freeze walk` line (the walk's
/// three tests): forced answers by piece and, of them, the withheld ones
/// (the original said go).
pub struct FreezeLine<'a>(pub &'a CensusSnapshot, pub bool, pub u32);

impl core::fmt::Display for FreezeLine<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let s = self.0;
        write!(f, "freeze {}; ", freeze_name(self.2))?;
        bin_names(f)?;
        let kinds = if self.1 {
            FZ_WALK_EXIT..FZ_KINDS
        } else {
            0..FZ_WALK_EXIT
        };
        for k in kinds {
            write!(f, "; {} forced ", FZ_NAMES[k])?;
            bins(f, s, fzc(k, false), BINS)?;
            f.write_str(" withheld ")?;
            bins(f, s, fzc(k, true), BINS)?;
        }
        Ok(())
    }
}

/// The install line.
pub struct InstallLine;

impl core::fmt::Display for InstallLine {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(
            "count only, no site of its own: inside the delay count's stubs (0x730051, 0x733f0a, 0x733f1d, 0x733f9b, 0x73401b, 0x73411b, 0x7343dd, 0x733cf5; events at 0x733f53, 0x734362, 0x733cf5, the six box entries, 0x732394, 0x734979; states at 0x733ada) and the head release's (0x730176, 0x7301ae); every original runs and its result is returned untouched; the frame and its pieces from the slot-37 driver; per-car records by transIdx (16,384, 32 words), reset by frame serial, finalized at the frame's end",
        )
    }
}

/// The freeze's install line (`mask` != 0).
pub struct FreezeInstallLine(pub u32);

impl core::fmt::Display for FreezeInstallLine {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "{} (a diagnostic: CHANGES the game); only at pieces j >= 2 of a frame and only in the hold direction, the original always runs first",
            freeze_name(self.0)
        )?;
        if self.0 & FREEZE_RELEASE != 0 {
            f.write_str("; release: 0x733f1d al = 0 (all-way HOLD, no re-stamp), 0x733f9b al = 0 (two-way HOLD), 0x73411b al = 1 (yield hold), 0x733cf5 al = 1 (bit 8 kept); 0x7343dd and right turn on red left to the game")?;
        }
        if self.0 & FREEZE_WALK != 0 {
            f.write_str("; walk: a hold of 0x730051 / 0x730176 / 0x7301ae at piece 1 answers hold again for the same car, test and leg ((link, dir) of 0x730051 / 0x7301ae, (nd, link) of 0x730176) at later pieces of the frame")?;
        }
        Ok(())
    }
}

/// The live bodies the head-release stubs call (x86 Windows only).
#[cfg(all(target_os = "windows", target_arch = "x86"))]
pub mod live;

#[cfg(test)]
mod tests;
