//! §36.42 small steps for one car inside one car step
//! (`SC13_MICRO_STEP=off|count|<small step>`, `SC13_MICRO_STEP_HORIZON`).
//!
//! **Spec.** `docs/re/SPEC_MICRO_STEP.md` (image only, 2026-12-03), with
//! `PSEUDO_CAR_STEP.md` §1–§2 and `Q9_MOVING_CAR_STEP.md`. For ONE car
//! that is braking or following (stop mode, bound by its lane leader, its
//! stop line or a block gap), the helper works out `k` small steps of the
//! car's own longitudinal equations inside the game's one car step and
//! hands the game the result:
//!
//! - **R1**, the speed update `0x733ada` (`call 0x71db30`, owned by the
//!   §36.41 delay instrument's stub; this module publishes its callee with
//!   `delay_count::live::set_move_callee`): for a selected car the small
//!   steps run instead of `0x71db30` and leave the move speed `v_move =
//!   S / h` in `[A+0x15c]` (so the game's `ds = h·v_move` is the helper's
//!   travel `S` within 1 ulp), the trip clock `rec+0x58 += h`, the stuck
//!   and stood timers of the small steps, and bit 0 cleared when the car
//!   was released inside the step. Every other car gets the original.
//! - **R2**, the first call of the move `0x73452c` (`call 0x6c6810`): the
//!   true final speed `v_final` is written over `v_move` (after `ds` was
//!   taken, before the crossing and the box entry). R2 also records every
//!   moving car's step speed `v̄ = [A+0x15c]` for the followers behind it:
//!   the move speed, which is `ds / h` except for a car in a lane change
//!   (bits 12 / 13: the lane step `0x71ef60` may shorten `ds` at
//!   `0x71f0ba`, gate 929db5e C1). Such a car's row is marked at R1, its
//!   followers treat it as a wall, and the car itself is not selected.
//! - optional **R3** (`SC13_MICRO_STEP_HORIZON=1`), the horizon writer
//!   call `0x735ecc`: the envelope horizon of the free run over the small
//!   steps (SPEC_MICRO_STEP §3).
//!
//! - optional **standing start** (`SC13_MICRO_START=count|1`, §36.44,
//!   `docs/re/SPEC_MICRO_START.md`): a car standing in a queue (`v == 0`,
//!   bits 0 and 2) whose leader moves off inside this car step is started
//!   in the small step in which the fine step would start it. The
//!   follower reads its leader's travel at the end of each small step
//!   (`s_L(1..k-1)`) from the leader's row (keyed by `transIdx`, from this
//!   sub-step: the generation is the delay instrument's sub-step serial
//!   at `0x7360b7`, installed with it); a started car writes its own row,
//!   so the car behind can start in the same step. `count` computes and
//!   counts and changes nothing.
//!
//! `count` installs the same redirects, computes the helper's result for
//! every selected car, runs the original and keeps its result: the session
//! stays pure vanilla. The counts give the size of the change before it is
//! switched on.
//!
//! **Arithmetic.** Single-precision SSE in the game's operation order (no
//! x87): [`run`] is the pure function shared by the stub body, the host
//! tests and `tests/no_alloc.rs`.
//!
//! Everything here except [`live`] is portable and allocation-free.

use core::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use crate::car_step::add64;

/// Environment variable: `off` (or unset), `count`, or the target small
/// step in `(0, 0.1]` (`dt` units; `k = ceil(h / value)`, at most
/// [`MAX_K`]).
pub const MICRO_STEP_ENV: &str = "SC13_MICRO_STEP";
/// Environment variable: `1` adds the envelope horizon at `0x735ecc`
/// (`0` or unset: off). Only with [`MICRO_STEP_ENV`] `count` or on.
pub const MICRO_STEP_HORIZON_ENV: &str = "SC13_MICRO_STEP_HORIZON";

/// Environment variable: `off` (or unset), `count` or `1`: the standing
/// start inside one car step (SPEC_MICRO_START). Needs [`MICRO_STEP_ENV`]
/// (`count` with `count` or on; `1` only with a small step).
pub const MICRO_START_ENV: &str = "SC13_MICRO_START";

/// Environment variable (§36.45 / §36.46): which rules are on: `all`
/// (every rule that is not retired), `none` (the helper of runs M / MS), or
/// a comma list of `gen`, `path`, `other`, `flags`, `predict`; unset:
/// [`RULES_DEFAULT`] (`gen,path,flags`, the set of run MSF). Only with
/// [`MICRO_STEP_ENV`]; `path`, `other` and `predict` need `gen`, `predict`
/// needs `other`. `lower` and `line` are retired names (refused). §36.52:
/// `redline` (not in `all`) is refused with `noline`. §36.56: `unblock`
/// (not in `all`) goes with any other rule. §36.57: `rollhold` (not in
/// `all`) is refused with `noline`. §36.60: `arrive` (not in `all`) goes
/// with any other rule.
pub const MICRO_RULES_ENV: &str = "SC13_MICRO_RULES";

/// Environment variable (diagnostic only, 2026-12-03): `1` lets the micro
/// step run together with a two-rate CLASS LIST in the old form
/// (`SC13_CAR_STEP_TWO_RATE=still`, `still,queue`, ... without
/// `SC13_CAR_STEP_TWO_RATE_PARTS`), which is otherwise refused. The
/// directions in the list take the game's own fine steps (the helper sees
/// `k = 1` there and leaves them alone); the other directions take ONE
/// coarse step per frame with `[veh+0x29c]` = the frame's `dt`, where the
/// helper works as in a one-step run. The old form does not redirect the
/// pre-pass call `0x7360b7`, so the helper keeps its serial stub. A
/// bisection instrument (which class of directions still needs the fine
/// step with the helper on), never a fix: it costs uniform extra steps.
pub const MICRO_TWO_RATE_DIAG_ENV: &str = "SC13_MICRO_TWO_RATE_DIAG";

/// Most small steps per car step.
pub const MAX_K: u32 = 12;
/// The small step of `count` (the specs' fine step, `1/90` dt).
pub const COUNT_STEP: f32 = 1.0 / 90.0;
/// Records of the per-car tables (`transIdx` below this).
pub const MAX_IDX: u32 = crate::horizon::MAX_IDX;
/// The follower's leader must lie at most this many entries ahead in the
/// same vector.
pub const MAX_AHEAD: u32 = 4096;
/// `v̄` not known (a NaN).
pub const VBAR_NONE: u32 = 0xFFFF_FFFF;

// ---------------------------------------------------------------------------
// Facts (SPEC_MICRO_STEP §1, PSEUDO_CAR_STEP; [V] read in the image).

/// Agent, record, entry and `veh` offsets the helper reads [V].
pub mod f {
    /// Agent `+0x40`: flags.
    pub const FLAGS: u32 = 0x40;
    /// Agent `+0x15c`: speed `v`.
    pub const V: u32 = 0x15c;
    /// Agent `+0x164`: horizon `H`.
    pub const H: u32 = 0x164;
    /// Agent `+0x16c`: length `L`.
    pub const LEN: u32 = 0x16c;
    /// Agent `+0x174`: the gap of the binding A chose.
    pub const GAP: u32 = 0x174;
    /// Agent `+0x1a0`: the reservation gap `resGap` (A9: `0x727e50` /
    /// `0x724390` through `0x7250f0`; A copies it to `+0x174` when the
    /// reservation wins, `0x7359b3`).
    pub const RES: u32 = 0x1a0;
    /// Agent `+0x180`: stuck timer.
    pub const STUCK: u32 = 0x180;
    /// Agent `+0x184`: time stood.
    pub const STOOD: u32 = 0x184;
    /// Agent `+0x188`: distance to the blocked stop line (FLT_MAX: none).
    pub const LINE: u32 = 0x188;
    /// Agent `+0x18c` / `+0x190`: the walk's turn-speed point.
    pub const WDIST: u32 = 0x18c;
    /// See [`WDIST`].
    pub const WSPEED: u32 = 0x190;
    /// Agent `+0x34` / `+0x38` / `+0x3c`: accel, decel, `1/decel` [I].
    pub const ACCEL: u32 = 0x34;
    /// See [`ACCEL`].
    pub const DECEL: u32 = 0x38;
    /// See [`ACCEL`].
    pub const INV_D: u32 = 0x3c;
    /// Agent `+0x1c0`: the slot leader's `transIdx` (`-1`: none).
    pub const LEADER: u32 = 0x1c0;
    /// Agent `+0x9c`: current leg `link*2 | dir` (`i16`).
    pub const LEG: u32 = 0x9c;
    /// Record `+0x54`: vmax / road target.
    pub const REC_VMAX: u32 = 0x54;
    /// Record `+0x58`: trip clock.
    pub const REC_TRIP: u32 = 0x58;
    /// Entry `+0x10`: `transIdx`.
    pub const TI: u32 = 0x10;
    /// `veh+0x29c`: `h`.
    pub const VEH_H: u32 = 0x29c;
    /// `veh+0x2a4`: the gap constant `G`.
    pub const VEH_G: u32 = 0x2a4;
    /// The selection mask: bits 1, 5–8, 10, 17–20, 22 (SPEC_MICRO_STEP §5).
    pub const SEL_MASK: u32 = 0x005E_05E2;
    /// Bit 0: stop mode.
    pub const BIT_STOP: u32 = 1;
    /// Bit 1: hold (the timers' exception in `0x71db30`).
    pub const BIT_HOLD: u32 = 2;
    /// Bit 2: leader binding.
    pub const BIT_LEADER: u32 = 4;
    /// Bit 4: stop-line binding.
    pub const BIT_LINE: u32 = 16;
    /// Bit 18: the arrival stop (A17 `0x73594d` / `0x735991`: the
    /// reservation won and the stop's waypoint asks the car to stop and
    /// wait; RESSTOP `0x733db4` hands it over after the snap).
    pub const BIT_ARRIVE: u32 = 1 << 18;
    /// Agent `+0x1d0`: the lane word; its byte 2 is `+0x1d2`, the lane of
    /// the slot the leader search uses (SPEC_MICRO_START §1.1), and its
    /// byte 3 is `+0x1d3`, the target lane (not compared; gate e0b0df6 C1).
    pub const LANES: u32 = 0x1d0;
    /// The standing start's exclusion mask (SPEC_MICRO_START §1.1): bits 1,
    /// 4, 5–10, 17–20, 22.
    pub const START_MASK: u32 = 0x005E_07F2;
    /// Agent `+0x198` (Q18 §1): the arc travelled on the lane-change curve
    /// (`Σ h·v'`, reset to 0 when a change starts).
    pub const LC_S0: u32 = 0x198;
    /// Agent `+0x10c..+0x130` (Q18 §1): the curve's 10 cumulative chord
    /// lengths at `t = 0.1 .. 1` (`0x6c68e0`).
    pub const LC_TAB: u32 = 0x10c;
    /// Agent `+0xdc..+0xe8` (Q18 §1): the curve's Bézier x control points
    /// `(0, 0.2·Lc, 0.6·Lc, Lc)`.
    pub const LC_X: u32 = 0xdc;
    /// Bits 12 / 13: a lane change in progress. The lane step `0x71ef60`
    /// (`0x733d48`) gets `&ds` and may rewrite it at `0x71f0ba` (gate
    /// 929db5e C1): such a car is not selected, and its row tells its
    /// followers to take it as a wall.
    pub const LANE_CHANGE: u32 = 0x3000;
}

// ---------------------------------------------------------------------------
// The setting.

/// What the setting asks for.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MicroMode {
    /// Nothing installed.
    #[default]
    Off,
    /// Computed and counted; the original runs and its result is kept.
    Count,
    /// The helper's result goes to the game.
    On,
}

/// What [`MICRO_START_ENV`] asks for.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum StartMode {
    /// Standing cars are left to the game.
    #[default]
    Off,
    /// Which standing cars would start, and in which small step, is
    /// computed and counted; nothing of it goes to the game.
    Count,
    /// A standing follower whose leader moves off inside the step starts
    /// in the small step in which the fine step would start it.
    On,
}

impl StartMode {
    /// The state word ([`START_OFF`] / [`START_COUNT`] / [`START_ON`]).
    #[must_use]
    pub const fn word(self) -> u32 {
        match self {
            Self::Off => START_OFF,
            Self::Count => START_COUNT,
            Self::On => START_ON,
        }
    }
}

/// The session setting.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MicroConfig {
    /// The mode.
    pub mode: MicroMode,
    /// The target small step (`dt` units; [`COUNT_STEP`] in `count`).
    pub target: f32,
    /// `SC13_MICRO_STEP_HORIZON=1`.
    pub horizon: bool,
    /// [`MICRO_START_ENV`].
    pub start: StartMode,
    /// [`MICRO_RULES_ENV`]: the §36.45 / §36.46 rule bits
    /// ([`RULES_DEFAULT`] unless set).
    pub rules: u32,
    /// §36.50 [`history::MICRO_HISTORY_ENV`] = `1` (set by
    /// [`history::from_env`], not by [`Self::from_env`]).
    pub history: bool,
}

impl Default for MicroConfig {
    fn default() -> Self {
        Self::OFF
    }
}

/// What is wrong with the micro-step settings.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MicroEnvProblem {
    /// Not `off`, `count` or a number in `(0, 0.1]`.
    #[default]
    Value,
    /// With the leader credit at a strength above 0.
    Credit,
    /// With the §36.40 sleep.
    Sleep,
    /// With any two-rate mode.
    TwoRate,
    /// [`MICRO_STEP_HORIZON_ENV`] not `0` / `1`.
    HorizonValue,
    /// [`MICRO_STEP_HORIZON_ENV`] = `1` without the micro step.
    HorizonAlone,
    /// [`MICRO_STEP_HORIZON_ENV`] = `1` with the §36.23 horizon settings.
    HorizonWithHorizon,
    /// [`MICRO_START_ENV`] not `off` / `count` / `1`.
    StartValue,
    /// [`MICRO_START_ENV`] without the micro step.
    StartAlone,
    /// [`MICRO_START_ENV`] = `1` with the micro step in `count`.
    StartOnCount,
    /// [`MICRO_START_ENV`] with `SC13_CAR_STEP_PART_TIME` (both need the
    /// pre-pass call #6 `0x7360b7`, where the sub-step serial is kept).
    StartPartTime,
    /// §36.45: the micro step with `SC13_CAR_STEP_PART_TIME` (its leader
    /// rows' generation is the sub-step serial at `0x7360b7`).
    PartTime,
    /// [`MICRO_TWO_RATE_DIAG_ENV`] not `0` or `1`.
    DiagValue,
    /// [`MICRO_RULES_ENV`] not `all`, `none` or a comma list of rule
    /// names.
    RulesValue,
    /// [`MICRO_RULES_ENV`] without the micro step.
    RulesAlone,
    /// [`MICRO_RULES_ENV`] with `path`, `other`, `predict`, `lane`,
    /// `lanelead`, `startpredict` or `why` but without `gen` (they act only
    /// on dated rows).
    RulesNeedGen,
    /// §36.46: [`MICRO_RULES_ENV`] with `predict` but without `other` (the
    /// leaders it predicts are in another vector or stepped later).
    RulesPredictNeedsOther,
    /// §36.46: the retired rule `lower` (it failed the image check).
    RulesRetiredLower,
    /// §36.46: the retired rule `line` (it frees cars that have not
    /// crossed).
    RulesRetiredLine,
    /// §36.49: the rule `free` is refused live (the host model's pair
    /// check failed).
    RulesRetiredFree,
    /// §36.50 [`history::MICRO_HISTORY_ENV`] not `0` or `1`.
    HistoryValue,
    /// §36.50: the history without the micro step at a small step.
    HistoryNeedsOn,
    /// §36.50: the history without `SC13_CROSSING_COUNT=1` and
    /// `SC13_CROSSING_HEADWAY=1`.
    HistoryNeedsHeadway,
    /// §36.52: [`MICRO_RULES_ENV`] with both `redline` and `noline`.
    RulesRedlineNoline,
    /// §36.54: [`MICRO_RULES_ENV`] with the diagnostic `boxstep` but
    /// without `predict` (it changes only a predicted box leader's path).
    RulesBoxstepNeedsPredict,
    /// §36.55: [`MICRO_RULES_ENV`] with `boxexact` but without `predict`.
    RulesBoxexactNeedsPredict,
    /// §36.57: [`MICRO_RULES_ENV`] with both `rollhold` and `noline`.
    RulesRollholdNoline,
}

/// An invalid micro-step value or combination.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MicroEnvError {
    /// The raw value of the variable at fault.
    pub value: String,
    /// What is wrong.
    pub problem: MicroEnvProblem,
}

impl core::fmt::Display for MicroEnvError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let (var, hz, v) = (MICRO_STEP_ENV, MICRO_STEP_HORIZON_ENV, &self.value);
        match self.problem {
            MicroEnvProblem::Value => {
                write!(
                    f,
                    "{var}={v:?}: expected off, count or a small step in (0, 0.1]"
                )
            }
            MicroEnvProblem::Credit => write!(
                f,
                "{var}={v:?}: not valid with {} at a strength above 0 (the credit moves a helped follower's leader wall to the leader's end-of-step position; SPEC_MICRO_STEP 4)",
                crate::leader_credit::LEADER_CREDIT_ENV
            ),
            MicroEnvProblem::Sleep => write!(
                f,
                "{var}={v:?}: not valid with {} (both change which cars the speed update 0x733ada sees; the sleep also owns the horizon call 0x735ecc)",
                crate::car_sleep::CAR_STEP_SLEEP_ENV
            ),
            MicroEnvProblem::TwoRate => write!(
                f,
                "{var}={v:?}: not valid with {} (two-rate stepping swaps h around the integrator and owns the horizon call 0x735ecc)",
                crate::two_rate::CAR_STEP_TWO_RATE_ENV
            ),
            MicroEnvProblem::DiagValue => {
                write!(f, "{MICRO_TWO_RATE_DIAG_ENV}={v:?}: expected 0 or 1")
            }
            MicroEnvProblem::HorizonValue => write!(f, "{hz}={v:?}: expected 0 or 1"),
            MicroEnvProblem::HorizonAlone => {
                write!(f, "{hz}={v:?}: only with {var} (count or a small step)")
            }
            MicroEnvProblem::HorizonWithHorizon => write!(
                f,
                "{hz}={v:?}: not valid with the horizon settings (SC13_HORIZON_FACTOR, SC13_HORIZON_STEP and the group sampler redirect the pre-pass call 0x735ecc)"
            ),
            MicroEnvProblem::StartValue => {
                write!(f, "{MICRO_START_ENV}={v:?}: expected off, count or 1")
            }
            MicroEnvProblem::StartAlone => write!(
                f,
                "{MICRO_START_ENV}={v:?}: only with {var} (count or a small step)"
            ),
            MicroEnvProblem::StartOnCount => write!(
                f,
                "{MICRO_START_ENV}={v:?}: 1 needs {var} at a small step (with {var}=count use {MICRO_START_ENV}=count)"
            ),
            MicroEnvProblem::PartTime => write!(
                f,
                "{var}={v:?}: not valid with {} (the leader rows count only when written in this car sub-step; the sub-step serial is kept at the pre-pass call #6 0x7360b7, where the part timers put their own stub)",
                crate::substep_probe::CAR_STEP_PART_TIME_ENV
            ),
            MicroEnvProblem::StartPartTime => write!(
                f,
                "{MICRO_START_ENV}={v:?}: not valid with {} (the standing start needs the sub-step serial at the pre-pass call #6 0x7360b7, where the part timers put their own stub)",
                crate::substep_probe::CAR_STEP_PART_TIME_ENV
            ),
            MicroEnvProblem::RulesValue => write!(
                f,
                "{MICRO_RULES_ENV}={v:?}: expected all, none or a comma list of gen, path, other, flags, predict, lane, lanelead, startpredict, redline, unblock, rollhold (diagnostic: noline, why, freecount)"
            ),
            MicroEnvProblem::RulesBoxexactNeedsPredict => write!(
                f,
                "{MICRO_RULES_ENV}={v:?}: boxexact needs predict (it changes only how a predicted junction-box leader's travel is taken)"
            ),
            MicroEnvProblem::RulesBoxstepNeedsPredict => write!(
                f,
                "{MICRO_RULES_ENV}={v:?}: boxstep needs predict (it changes only the path of a predicted junction-box leader)"
            ),
            MicroEnvProblem::RulesRollholdNoline => write!(
                f,
                "{MICRO_RULES_ENV}={v:?}: rollhold and noline together are refused (noline leaves every line-bound car to the game; rollhold changes how the helper brakes them)"
            ),
            MicroEnvProblem::RulesRedlineNoline => write!(
                f,
                "{MICRO_RULES_ENV}={v:?}: redline and noline together are refused (noline leaves every line-bound car to the game; redline helps the ones the stop query 0x730176 found at a red light)"
            ),
            MicroEnvProblem::RulesAlone => write!(
                f,
                "{MICRO_RULES_ENV}={v:?}: only with {var} (count or a small step)"
            ),
            MicroEnvProblem::RulesNeedGen => write!(
                f,
                "{MICRO_RULES_ENV}={v:?}: path, other, predict, lane, lanelead, startpredict and why need gen (they act only on rows dated by the sub-step serial)"
            ),
            MicroEnvProblem::RulesPredictNeedsOther => write!(
                f,
                "{MICRO_RULES_ENV}={v:?}: predict needs other (the leaders it predicts are box cars and cars stepped later in the pass, in other vectors)"
            ),
            MicroEnvProblem::RulesRetiredLower => write!(
                f,
                "{MICRO_RULES_ENV}={v:?}: lower is retired (it failed the image check of 2877e6a: a leader that starts a lane change in this sub-step can travel less than the bound; replaced by predict)"
            ),
            MicroEnvProblem::RulesRetiredLine => write!(
                f,
                "{MICRO_RULES_ENV}={v:?}: line is retired (it frees cars that have not crossed: a link car can have a line distance below 0 before it crosses, Q17)"
            ),
            MicroEnvProblem::HistoryValue => {
                write!(f, "{}={v:?}: expected 0 or 1", history::MICRO_HISTORY_ENV)
            }
            MicroEnvProblem::HistoryNeedsOn => write!(
                f,
                "{}={v:?}: only with {var} at a small step (the history records what the helper did with each car; off and count are refused)",
                history::MICRO_HISTORY_ENV
            ),
            MicroEnvProblem::HistoryNeedsHeadway => write!(
                f,
                "{}={v:?}: needs {}=1 and {}=1 (the history is read at the crossing, by the headway's class on the frame clock)",
                history::MICRO_HISTORY_ENV,
                crate::crossing::CROSSING_COUNT_ENV,
                crate::crossing::headway::CROSSING_HEADWAY_ENV
            ),
            MicroEnvProblem::RulesRetiredFree => write!(
                f,
                "{MICRO_RULES_ENV}={v:?}: free is refused (36.49: exact for the free car itself, but a follower left to the coarse step then closes on it by the Euler gain; the host model's smallest bumper gap fell to -1.31 m and headways under 30 s by 7 to 11 points; use freecount to count)"
            ),
        }
    }
}

/// The rule names of [`MICRO_RULES_ENV`] with their bits, in bit order.
pub const RULE_NAMES: [(&str, u32); 17] = [
    ("gen", RULE_GEN),
    ("path", RULE_PATH),
    ("other", RULE_OTHER),
    ("flags", RULE_FLAGS),
    ("predict", RULE_PREDICT),
    ("noline", RULE_NOLINE),
    ("lane", RULE_LANE),
    ("lanelead", RULE_LANELEAD),
    ("startpredict", RULE_STARTPRED),
    ("why", RULE_WHY),
    ("freecount", RULE_FREECOUNT),
    ("redline", RULE_REDLINE),
    ("unblock", RULE_UNBLOCK),
    ("boxstep", RULE_BOXSTEP),
    ("boxexact", RULE_BOXEXACT),
    ("rollhold", RULE_ROLLHOLD),
    ("arrive", RULE_ARRIVE),
];

/// §36.46: the retired rule names and the refusal each gets.
pub const RETIRED_RULES: [(&str, MicroEnvProblem); 3] = [
    ("lower", MicroEnvProblem::RulesRetiredLower),
    ("line", MicroEnvProblem::RulesRetiredLine),
    ("free", MicroEnvProblem::RulesRetiredFree),
];

/// The rule mask of a [`MICRO_RULES_ENV`] value: `all`, `none`, or a comma
/// list of [`RULE_NAMES`].
///
/// # Errors
/// [`MicroEnvProblem::RulesValue`], or the refusal of a retired name
/// ([`RETIRED_RULES`]; the first one in the list wins).
pub fn parse_rules(v: &str) -> Result<u32, MicroEnvProblem> {
    let v = v.trim();
    if v.eq_ignore_ascii_case("all") {
        return Ok(RULES_ALL);
    }
    if v.eq_ignore_ascii_case("none") {
        return Ok(0);
    }
    let mut mask = 0u32;
    for part in v.split(',') {
        let part = part.trim();
        if let Some((_, p)) = RETIRED_RULES
            .iter()
            .find(|(n, _)| part.eq_ignore_ascii_case(n))
        {
            return Err(*p);
        }
        let (_, bit) = RULE_NAMES
            .iter()
            .find(|(n, _)| part.eq_ignore_ascii_case(n))
            .ok_or(MicroEnvProblem::RulesValue)?;
        mask |= bit;
    }
    Ok(mask)
}

/// The rules of a mask for the log: `none` or the names joined by `+`
/// (every rule in force, so the line always shows the mask).
pub struct RuleList(pub u32);

impl core::fmt::Display for RuleList {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let m = self.0 & RULES_KNOWN;
        if m == 0 {
            return f.write_str("none");
        }
        let mut first = true;
        for (name, bit) in RULE_NAMES {
            if m & bit != 0 {
                if !first {
                    f.write_str("+")?;
                }
                f.write_str(name)?;
                first = false;
            }
        }
        Ok(())
    }
}

impl MicroConfig {
    /// Off.
    pub const OFF: Self = Self {
        mode: MicroMode::Off,
        target: 0.0,
        horizon: false,
        start: StartMode::Off,
        rules: RULES_DEFAULT,
        history: false,
    };

    /// `true` unless off.
    #[must_use]
    pub const fn requested(&self) -> bool {
        !matches!(self.mode, MicroMode::Off)
    }

    /// `true` when the helper's result (or the envelope horizon) goes to
    /// the game.
    #[must_use]
    pub const fn changes_game(&self) -> bool {
        matches!(self.mode, MicroMode::On)
    }

    /// Reads [`MICRO_STEP_ENV`], [`MICRO_STEP_HORIZON_ENV`] and
    /// [`MICRO_START_ENV`] (`credit`:
    /// the leader credit's strength is above 0; `car_step`: the parsed car
    /// step settings; `horizon`: a §36.23 horizon setting is requested).
    ///
    /// # Errors
    /// A bad value; on with the credit, the sleep or two-rate stepping; the
    /// horizon option alone or with the horizon settings; a bad start
    /// value, the start without the micro step, `1` with the micro step in
    /// `count`, the start with the part timers.
    pub fn from_env(
        get: impl Fn(&str) -> Option<String>,
        credit: bool,
        car_step: &crate::car_step::CarStepConfig,
        horizon: bool,
    ) -> Result<Self, MicroEnvError> {
        let hz = get(MICRO_STEP_HORIZON_ENV);
        let hz_on = match hz.as_deref().map(str::trim) {
            None | Some("0") => false,
            Some("1") => true,
            Some(_) => {
                return Err(MicroEnvError {
                    value: hz.unwrap_or_default(),
                    problem: MicroEnvProblem::HorizonValue,
                });
            }
        };
        let raw = get(MICRO_STEP_ENV);
        let err = |problem| MicroEnvError {
            value: raw.clone().unwrap_or_default(),
            problem,
        };
        let mut cfg = match raw.as_deref().map(str::trim) {
            None => Self::OFF,
            Some(s) if s.eq_ignore_ascii_case("off") => Self::OFF,
            Some(s) if s.eq_ignore_ascii_case("count") => Self {
                mode: MicroMode::Count,
                target: COUNT_STEP,
                ..Self::OFF
            },
            Some(s) => match s.parse::<f32>() {
                Ok(t) if t.is_finite() && t > 0.0 && t <= 0.1 => Self {
                    mode: MicroMode::On,
                    target: t,
                    ..Self::OFF
                },
                _ => return Err(err(MicroEnvProblem::Value)),
            },
        };
        if cfg.requested() {
            if credit {
                return Err(err(MicroEnvProblem::Credit));
            }
            if car_step.sleep != 0 {
                return Err(err(MicroEnvProblem::Sleep));
            }
            if car_step.two_rate != 0 {
                // Diagnostic: a class list in the old form (the class bits
                // only: no skip rule, no `none`, no parts form, no
                // pre-pass-by-class bits) may run with the micro step.
                let dg = get(MICRO_TWO_RATE_DIAG_ENV);
                let diag = match dg.as_deref().map(str::trim) {
                    None | Some("0") => false,
                    Some("1") => true,
                    Some(_) => {
                        return Err(MicroEnvError {
                            value: dg.unwrap_or_default(),
                            problem: MicroEnvProblem::DiagValue,
                        });
                    }
                };
                let old_form_classes = car_step.two_rate & !crate::two_rate::CLASSES_ALL == 0;
                if !(diag && old_form_classes) || hz_on {
                    return Err(err(MicroEnvProblem::TwoRate));
                }
            }
            if car_step.part_time {
                return Err(err(MicroEnvProblem::PartTime));
            }
        }
        if hz_on {
            let herr = |problem| MicroEnvError {
                value: hz.clone().unwrap_or_default(),
                problem,
            };
            if !cfg.requested() {
                return Err(herr(MicroEnvProblem::HorizonAlone));
            }
            if horizon {
                return Err(herr(MicroEnvProblem::HorizonWithHorizon));
            }
            cfg.horizon = true;
        }
        let st = get(MICRO_START_ENV);
        let serr = |problem| MicroEnvError {
            value: st.clone().unwrap_or_default(),
            problem,
        };
        let start = match st.as_deref().map(str::trim) {
            None => StartMode::Off,
            Some(x) if x.eq_ignore_ascii_case("off") => StartMode::Off,
            Some(x) if x.eq_ignore_ascii_case("count") => StartMode::Count,
            Some("1") => StartMode::On,
            Some(_) => return Err(serr(MicroEnvProblem::StartValue)),
        };
        if start != StartMode::Off {
            if !cfg.requested() {
                return Err(serr(MicroEnvProblem::StartAlone));
            }
            if start == StartMode::On && cfg.mode != MicroMode::On {
                return Err(serr(MicroEnvProblem::StartOnCount));
            }
            if car_step.part_time {
                return Err(serr(MicroEnvProblem::StartPartTime));
            }
            cfg.start = start;
        }
        // §36.45 / §36.46: the rule mask ([`RULES_DEFAULT`] unless set).
        let ru = get(MICRO_RULES_ENV);
        if let Some(v) = ru.as_deref() {
            let rerr = |problem| MicroEnvError {
                value: v.to_owned(),
                problem,
            };
            let mask = parse_rules(v).map_err(rerr)?;
            if !cfg.requested() {
                return Err(rerr(MicroEnvProblem::RulesAlone));
            }
            if mask & RULES_NEED_GEN != 0 && mask & RULE_GEN == 0 {
                return Err(rerr(MicroEnvProblem::RulesNeedGen));
            }
            if mask & RULE_PREDICT != 0 && mask & RULE_OTHER == 0 {
                return Err(rerr(MicroEnvProblem::RulesPredictNeedsOther));
            }
            if mask & RULE_REDLINE != 0 && mask & RULE_NOLINE != 0 {
                return Err(rerr(MicroEnvProblem::RulesRedlineNoline));
            }
            if mask & RULE_ROLLHOLD != 0 && mask & RULE_NOLINE != 0 {
                return Err(rerr(MicroEnvProblem::RulesRollholdNoline));
            }
            if mask & RULE_BOXSTEP != 0 && mask & RULE_PREDICT == 0 {
                return Err(rerr(MicroEnvProblem::RulesBoxstepNeedsPredict));
            }
            if mask & RULE_BOXEXACT != 0 && mask & RULE_PREDICT == 0 {
                return Err(rerr(MicroEnvProblem::RulesBoxexactNeedsPredict));
            }
            cfg.rules = mask;
        }
        Ok(cfg)
    }
}

impl core::fmt::Display for MicroConfig {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self.mode {
            MicroMode::Off => f.write_str("off")?,
            MicroMode::Count => f.write_str("count (small step 1/90 dt)")?,
            MicroMode::On => write!(f, "on (small step {} dt)", self.target)?,
        }
        if self.horizon {
            f.write_str(", envelope horizon at 0x735ecc")?;
        }
        match self.start {
            StartMode::Off => {}
            StartMode::Count => f.write_str(", standing start count")?,
            StartMode::On => f.write_str(", standing start on")?,
        }
        if self.requested() {
            write!(f, ", rules {}", RuleList(self.rules))?;
        }
        if self.history {
            f.write_str(", history")?;
        }
        Ok(())
    }
}

/// `k = ceil(h / t)` in `1..=MAX_K` (`1` for a bad `h` or `t`), without
/// the C runtime's `ceil` (x87 on i686): an `f64 -> i32` truncation plus
/// one when the quotient is above it. A quotient within `1e-6` above an
/// integer counts as that integer (`h = 1/15`, `t = 1/90` gives 6).
#[must_use]
#[allow(clippy::neg_cmp_op_on_partial_ord)] // NaN fails every test, as intended
pub fn k_for(h: f32, t: f32) -> u32 {
    if !(h > 0.0) || !(t > 0.0) || !h.is_finite() {
        return 1;
    }
    let q = f64::from(h) / f64::from(t) - 1e-6;
    if !(q < f64::from(MAX_K)) {
        return MAX_K;
    }
    if !(q > 1.0) {
        return 1;
    }
    let i = q as i32;
    let k = i + i32::from(f64::from(i) < q);
    k.clamp(1, MAX_K as i32) as u32
}

// ---------------------------------------------------------------------------
// The selection (SPEC_MICRO_STEP §5).

/// The binding a helped car keeps for the step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Bind {
    /// Bit 2: the lane leader.
    Leader = 0,
    /// Bit 4: the stop line.
    Line = 1,
    /// Bits 2 and 4 clear, `+0x174 == 0`: the block gap.
    Block = 2,
    /// §36.60 [`RULE_ARRIVE`]: bit 18 (the arrival stop), the distance to
    /// the stop `+0x174` (= `+0x1a0`, the reservation gap). Not one of the
    /// [`BINDS`] of the main line: it has its own cells ([`C_AR_SEEN`]).
    Arrive = 3,
}

/// Bindings of the main line's selection cells ([`C_SEL`]; the arrival
/// stop of §36.60 is counted apart).
pub const BINDS: usize = 3;
/// Binding names.
pub const BIND_NAMES: [&str; BINDS] = ["leader", "stop line", "block gap"];

/// What the selection test says.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Select {
    /// Not braking or following (or an excluded flag bit).
    No,
    /// Stop mode, moving, no excluded bit, but none of the three bindings.
    NoBinding,
    /// Would be selected, but bit 12 or 13 (a lane change) is set: left to
    /// the game (the lane step may shorten the move, gate 929db5e C1).
    LaneChange,
    /// Helped with this binding.
    Bind(Bind),
}

/// The selection test on the bits of the flags, `v` and `+0x174`: `v > 0`
/// (finite or not), bit 0, no bit of [`f::SEL_MASK`]; bits 12 / 13 →
/// [`Select::LaneChange`] (left to the game); bit 2 → leader, bit 4 → stop
/// line, else `+0x174 == ±0` → block gap.
#[must_use]
pub const fn select(flags: u32, v_bits: u32, gap_bits: u32) -> Select {
    if !crate::delay_count::positive(v_bits) || flags & f::BIT_STOP == 0 || flags & f::SEL_MASK != 0
    {
        return Select::No;
    }
    if flags & f::LANE_CHANGE != 0 {
        return Select::LaneChange;
    }
    if flags & f::BIT_LEADER != 0 {
        Select::Bind(Bind::Leader)
    } else if flags & f::BIT_LINE != 0 {
        Select::Bind(Bind::Line)
    } else if gap_bits & 0x7FFF_FFFF == 0 {
        Select::Bind(Bind::Block)
    } else {
        Select::NoBinding
    }
}

// ---------------------------------------------------------------------------
// The small steps (SPEC_MICRO_STEP §1.2).

/// Everything one helped car's small steps read (all `f32` in the game's
/// units: m, m/dt, dt).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Inputs {
    /// `v` at the start of the step (`+0x15c`).
    pub v: f32,
    /// Flags (`+0x40`; bit 1 is the timers' exception).
    pub flags: u32,
    /// `+0x174`: the gap of A's binding (leader `g0`, stop line `d0`, 0;
    /// §36.60: the distance to the arrival stop).
    pub gap: f32,
    /// `+0x188`: the blocked line of this step's walk (`FLT_MAX`: none).
    pub line: f32,
    /// Accel `+0x34`.
    pub accel: f32,
    /// Decel `+0x38`.
    pub decel: f32,
    /// `+0x3c` (`1/decel` [I]).
    pub inv_d: f32,
    /// Length `+0x16c`.
    pub len: f32,
    /// `G` (`[veh+0x2a4]`).
    pub g: f32,
    /// vmax (`rec+0x54`).
    pub vmax: f32,
    /// The game's step `h` (`[veh+0x29c]`).
    pub h: f32,
    /// The walk's turn-speed point: distance `+0x18c`, speed `+0x190`.
    pub wdist: f32,
    /// See [`Self::wdist`].
    pub wspeed: f32,
    /// Stuck timer `+0x180`.
    pub stuck: f32,
    /// Stood `+0x184`.
    pub stood: f32,
    /// The binding A chose.
    pub bind: Bind,
    /// Small steps.
    pub k: u32,
    /// The leader's step speed `v̄_L` (0 = the leader as a wall); not used
    /// with [`Self::use_path`].
    pub vbar_l: f32,
    /// The bit-2 hold carried into the first small step: `Some(g)` = bit 2
    /// with `+0x174 = g` as the last small step of the car's previous
    /// (helped) step left it (its reach is `(g + G) + L`); `None`: no hold.
    /// Never A's fresh `+0x174` of this step (SPEC_MICRO_START §5.3).
    pub hold: Option<f32>,
    /// SPEC_MICRO_START §3.1: the leader's cumulative travel at the end of
    /// each small step of this step, `s_L(j)` at index `j` (`s_L(0) = 0`;
    /// indices `0..k`, the last one never read). Used with
    /// [`Self::use_path`].
    pub path: [f32; MAX_K as usize],
    /// The leader's position comes from [`Self::path`] (the standing start)
    /// instead of `j·h'·v̄_L`; the car then also keeps stepping after a stop
    /// behind its leader (SPEC_MICRO_START §1.3).
    pub use_path: bool,
    /// The envelope horizon is on: a stop line is first tested for "seen"
    /// on each small step (`d + L <= H_j - G`).
    pub envelope: bool,
    /// §36.49 [`RULE_LANE`]: the car is in its own lane change; its link
    /// position after the arc `s` of this step is [`Own::upper`] in every
    /// gap test (leader, line, zone point).
    pub own: Option<Own>,
    /// §36.49 [`RULE_FREE`]: no candidate on any small step (a car that
    /// provably stays free in the fine step).
    pub free: bool,
    /// §36.56 [`RULE_UNBLOCK`]: for a line-bound car, the line dropped
    /// from a small step on and B\* followed instead.
    pub release: Option<Release>,
    /// §36.57 [`RULE_ROLLHOLD`]: in a small step whose winner is the stop
    /// line in stop mode, the speed of [`rollhold::choose`] (at most the
    /// speed the small step gives without the line) instead of the line's
    /// brake.
    pub roll: bool,
    /// §36.57: the step after a rolled one with the line blocked again:
    /// in those small steps the brake of [`rollhold::stop_brake`] (the
    /// exact stop at the line inside the step).
    pub roll_stop: bool,
    /// §36.57: with [`Self::roll`], the travel of the same small steps with
    /// the line not blocked (the free or leader-bound run from the same
    /// state) at the end of each small step: a rolled small step never
    /// ends beyond it.
    pub roll_cap: [f32; MAX_K as usize],
}

/// §36.56: the release of a line-bound car behind B\* ([`Inputs::release`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Release {
    /// The first small step (0-based) without the line (at least 1: the
    /// fine step's walk sees B\*'s flip only on the next small step).
    pub from: u32,
    /// B\*'s rear as a leader gap at the start of the step (`+0x174`'s
    /// meaning: the bumper gap less `G`).
    pub gap0: f32,
    /// B\*'s travel after `j` small steps (`path[0] = 0`; zeros: a wall at
    /// its start).
    pub path: [f32; MAX_K as usize],
    /// No leader after the release (the guard's free run).
    pub free: bool,
}

/// §36.49 (Q18 §1): the lane-change curve of a car, as the lane step
/// `0x71ef60` uses it: the arc so far `+0x198`, the chord table `+0x10c`
/// and the Bézier x control points `+0xdc`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Chord {
    /// `+0x198`.
    pub s0: f32,
    /// `+0x10c..+0x130`: cumulative chord lengths at `t = 0.1 .. 1`.
    pub tab: [f32; 10],
    /// `+0xdc..+0xe8`.
    pub x: [f32; 4],
}

/// The tolerance (m) added to (or taken from) a chord travel for the
/// arithmetic the lane step does in an order not read in the image.
pub const CHORD_TOL: f32 = 1e-3;

impl Chord {
    /// Reads the curve of `agent` and checks it (fail closed): `+0x198`
    /// finite in `[0, tab[9]]`; the table finite, strictly increasing from
    /// above 0, its last entry at most 1,000 m and at least the curve's x
    /// extent; the x control points `(0, 0.2·Lc, 0.6·Lc, Lc)` within
    /// `1e-3` (Q18 §1, `0x71f860`) with `Lc` in `(0, 1000]`.
    #[must_use]
    #[allow(clippy::neg_cmp_op_on_partial_ord)] // NaN fails every test
    pub fn read(m: &impl Mem, agent: u32) -> Option<Self> {
        let rf = |o: u32| f32::from_bits(m.rd(agent.wrapping_add(o)));
        let c = Self {
            s0: rf(f::LC_S0),
            tab: core::array::from_fn(|i| rf(f::LC_TAB + 4 * i as u32)),
            x: core::array::from_fn(|i| rf(f::LC_X + 4 * i as u32)),
        };
        c.valid().then_some(c)
    }

    /// The checks of [`Self::read`].
    #[must_use]
    #[allow(clippy::neg_cmp_op_on_partial_ord)] // NaN fails every test
    pub fn valid(&self) -> bool {
        let mut lo = 0.0f32;
        for &t in &self.tab {
            if !(t.is_finite() && t > lo) {
                return false;
            }
            lo = t;
        }
        let [x0, x1, x2, x3] = self.x;
        let near = |a: f32, b: f32| (a - b).abs() <= 1e-3 * (1.0 + b.abs());
        x3.is_finite()
            && x3 > 0.0
            && x3 <= 1000.0
            && near(x0, 0.0)
            && near(x1, 0.2 * x3)
            && near(x2, 0.6 * x3)
            && self.tab[9] <= 1000.0
            && self.tab[9] >= x3 - x0 - CHORD_TOL
            && self.s0 >= 0.0
            && self.s0 <= self.tab[9]
    }

    /// `0x6c5060`'s parameter of the arc `a` (`a <= tab[9]`): linear in `a`
    /// within each table segment (Q18 §1 [V]; the operation order [I]).
    #[must_use]
    pub fn t_of(&self, a: f32) -> f32 {
        let mut lo = 0.0f32;
        for (i, &hi) in self.tab.iter().enumerate() {
            if a <= hi {
                let u = if hi > lo { (a - lo) / (hi - lo) } else { 1.0 };
                return 0.1 * (i as f32 + u.clamp(0.0, 1.0));
            }
            lo = hi;
        }
        1.0
    }

    /// The Bézier x at `t` (`0x6243d0`).
    #[must_use]
    pub fn x_of(&self, t: f32) -> f32 {
        let u = 1.0 - t;
        let [x0, x1, x2, x3] = self.x;
        u * u * u * x0 + 3.0 * u * u * t * x1 + 3.0 * u * t * t * x2 + t * t * t * x3
    }

    /// The lane step's move for an arc `s` of this step if the step does
    /// not finish the change (`s0 + s <= tab[9]`): `x(t(s0 + s)) −
    /// x(t(s0))`; past the end, the chord to the end plus the rest of the
    /// arc.
    #[must_use]
    pub fn chord(&self, s: f32) -> f32 {
        let a = self.s0 + s;
        let end = self.tab[9];
        let x0 = self.x_of(self.t_of(self.s0));
        if a <= end {
            self.x_of(self.t_of(a)) - x0
        } else {
            (self.x_of(1.0) - x0) + (a - end)
        }
    }
}

/// §36.49: a car in its own lane change for the small steps.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Own {
    /// Its curve.
    pub c: Chord,
    /// The step may finish the change (`+0x198` plus the most the car can
    /// travel in the step, `h·max(v, min(v + a·h, vmax))`, beyond
    /// `tab[9]`): the game then moves the whole arc `S` (Q18 §1,
    /// `rem > 0`), not the chord. The `max` with `v` covers a car above
    /// its top speed, which `0x71db30` only brakes (`v' <= v`).
    pub may_finish: bool,
}

impl Own {
    /// The car's curve for a step of `h` from speed `v` (a NaN may
    /// finish: refused).
    #[must_use]
    #[allow(clippy::neg_cmp_op_on_partial_ord)] // NaN: may finish
    pub fn new(c: Chord, v: f32, accel: f32, vmax: f32, h: f32) -> Self {
        let mut top = accel * h + v;
        if top > vmax {
            top = vmax;
        }
        // A car above its top speed keeps at most `v` (gate of 1888278).
        if v > top {
            top = v;
        }
        Self {
            c,
            may_finish: !(c.s0 + h * top + CHORD_TOL <= c.tab[9]),
        }
    }

    /// An upper bound of the car's link position after the arc `s` (the
    /// gap tests): the chord, or the larger of chord and arc when the step
    /// may finish the change, plus [`CHORD_TOL`].
    #[must_use]
    pub fn upper(&self, s: f32) -> f32 {
        let ch = self.c.chord(s);
        let p = if self.may_finish && s > ch { s } else { ch };
        p + CHORD_TOL
    }

    /// A lower bound of the same (the record for the car behind), at or
    /// above 0.
    #[must_use]
    pub fn lower(&self, s: f32) -> f32 {
        let ch = self.c.chord(s);
        let p = if self.may_finish && s < ch { s } else { ch };
        let q = p - CHORD_TOL;
        if q > 0.0 { q } else { 0.0 }
    }
}

/// Where the helper stopped the car.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stop {
    /// The small step (1-based) of the snap.
    pub piece: u32,
    /// The binding of that step.
    pub bind: Bind,
    /// Its gap at the start of that step.
    pub gap: f32,
}

/// The result of the small steps.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Outcome {
    /// Travel `S`.
    pub s: f32,
    /// Final speed.
    pub v: f32,
    /// Timers after the step.
    pub stuck: f32,
    /// See [`Self::stuck`].
    pub stood: f32,
    /// Stop mode (bit 0) after the last small step.
    pub bound: bool,
    /// A small step ran free (released or not bound).
    pub any_free: bool,
    /// The snap, if any.
    pub stop: Option<Stop>,
    /// The bit-2 hold the last small step leaves (`Some(+0x174)` when the
    /// leader won it), for the next step's first small step.
    pub hold: Option<f32>,
    /// Small steps run (up to and including the snap).
    pub pieces: u32,
    /// Own cumulative travel at the end of each small step (`trace[j]` =
    /// `s(j + 1)`; after a snap that ends the loop, the travel stays).
    pub trace: [f32; MAX_K as usize],
    /// The small step (1-based) in which a car that stood at its start
    /// first moved (`0`: none).
    pub first_move: u32,
    /// The last small step held a standing car only by the tie rule
    /// (`g <= g_hold`, SPEC_MICRO_START §1.2), not by the horizon.
    pub tie: bool,
    /// `+0x174` after the last small step: the gap of the last small step
    /// the leader won (a free small step does not write it; start: A's).
    pub gap174: f32,
    /// §36.45: the winner of the last small step ([`WIN_NONE`], ...).
    pub last_win: u8,
    /// §36.45: `+0x174` as the last small step's A leaves it: the gap of
    /// the last winner, leader or line (a free small step keeps it).
    pub g174_last: f32,
    /// §36.45: the binding ended inside the step ([`END_NAMES`] bits:
    /// 1 = the leader out of reach on a later small step).
    pub ended: u8,
    /// §36.52: the stop line won at least one small step (the counts of
    /// [`RULE_REDLINE`] for a leader-bound car with a line in view).
    pub line_won: bool,
    /// §36.56: B\* (the leader of a release) won at least one small step.
    pub rel_won: bool,
    /// §36.57: the stop line won at least one small step in stop mode
    /// (`d <= v`).
    pub line_stop: bool,
    /// §36.57: small steps that took [`rollhold::choose`].
    pub rolled: u32,
    /// §36.60: small steps of an arrival-stop car whose travel was held at
    /// the stop (the law alone would have passed it).
    pub held: u32,
}

/// §36.45 [`Outcome::last_win`]: no candidate (the free branch clears bits
/// 0, 2 and 4).
pub const WIN_NONE: u8 = 0;
/// The leader (bits 0 and 2).
pub const WIN_LEADER: u8 = 1;
/// The stop line (bit 4; bit 0 iff `d <= v`).
pub const WIN_LINE: u8 = 2;
/// The block gap (bit 0).
pub const WIN_BLOCK: u8 = 3;
/// §36.60: the arrival stop (bits 0 and 18).
pub const WIN_ARRIVE: u8 = 4;

/// The strict minimum of up to three candidate gaps (`None`: no winner,
/// as A: a tie goes nowhere).
fn strict_min(c: [Option<(Bind, f32)>; 3]) -> Option<(Bind, f32)> {
    let mut best: Option<(Bind, f32)> = None;
    let mut tie = false;
    for (b, g) in c.into_iter().flatten() {
        match best {
            None => best = Some((b, g)),
            Some((_, bg)) => {
                if g < bg {
                    best = Some((b, g));
                    tie = false;
                } else if g == bg {
                    tie = true;
                }
            }
        }
    }
    if tie { None } else { best }
}

/// The horizon of one small step `hp` at speed `v`
/// (`0x72e311..0x72e36b` with `h'`): `((I·v)·v)·0.5 + h'·min(a·h' + v,
/// vmax) + G + L`.
#[must_use]
pub fn horizon(i: &Inputs, v: f32, hp: f32) -> f32 {
    let mut t = i.accel * hp + v;
    if t > i.vmax {
        t = i.vmax;
    }
    ((((i.inv_d * v) * v) * 0.5) + hp * t) + i.g + i.len
}

/// The brake block `0x735ab6..0x735cd1` and the speed rule `0x71db30`
/// with `h'` for one small step from `v` (`hz` its horizon, `ps` the car's
/// own position, `stop` / `gap` the winner's): the new speed and `stop`
/// after the block (a gap beyond `hz` releases).
#[inline]
#[allow(clippy::neg_cmp_op_on_partial_ord)] // the game's comiss / jbe: NaN takes the `not` side
fn law(i: &Inputs, v: f32, hp: f32, hz: f32, ps: f32, stop: bool, gap: f32) -> (f32, bool) {
    let dh = i.decel * hp;
    let mut v = v;
    let mut stop = stop;
    let mut tgt;
    let mut b;
    if stop {
        tgt = 0.0f32;
        let r0 = if v == 0.0 {
            0.0
        } else if !(gap > 0.0) {
            i.decel
        } else if gap > hz {
            stop = false;
            tgt = i.vmax;
            i.decel
        } else {
            (v * v) / (gap * 2.0)
        };
        let cap = i.decel * 1.1;
        let r = if r0 > cap { cap } else { r0 };
        let bb = r * hp;
        b = if bb > v { v } else { bb };
    } else {
        tgt = i.vmax;
        b = dh;
    }
    let zd = i.wdist - ps;
    if tgt > i.wspeed && !stop && zd > 0.0 {
        b = ((i.wspeed * i.wspeed - v * v).abs() * hp) / (zd * 2.0);
    }
    if tgt > i.wspeed {
        tgt = i.wspeed;
    }
    if tgt > i.vmax {
        tgt = i.vmax;
    }
    if b > dh {
        b = dh;
    }
    // 0x71db30 with h'.
    if v > tgt {
        let w = v - b;
        v = if tgt > w { tgt } else { w };
    } else if tgt > v {
        let w = i.accel * hp + v;
        v = if w > tgt { tgt } else { w };
    }
    (v, stop)
}

/// The `k` small steps of SPEC_MICRO_STEP §1.2 for one car, single
/// precision in the game's operation order. Pure.
#[must_use]
#[allow(clippy::neg_cmp_op_on_partial_ord)] // the game's comiss / jbe: NaN takes the `not` side
pub fn run(i: &Inputs) -> Outcome {
    let k = i.k.clamp(1, MAX_K);
    let hp = i.h / k as f32;
    let mut v = i.v;
    let mut s = 0.0f32;
    let (mut stuck, mut stood) = (i.stuck, i.stood);
    let mut hold = i.hold;
    let mut seen = !i.envelope;
    let mut o = Outcome {
        bound: true,
        gap174: i.gap,
        g174_last: i.gap,
        ..Outcome::default()
    };
    let timers_ok = i.flags & f::BIT_HOLD == 0;
    // §36.49: the car's own link position after the arc `s` (the lane
    // step's chord for a car in its own lane change).
    let pos = |s: f32| i.own.map_or(s, |o| o.upper(s));
    let mut j = 0u32;
    while j < k {
        let hz = horizon(i, v, hp);
        let v_in = v;
        let ps = pos(s);
        // The candidates of this small step.
        let mut tie = false;
        // §36.56: the release of a line-bound car from its small step on.
        let rel = i
            .release
            .filter(|r| i.bind == Bind::Line && !i.free && j >= r.from);
        let lead = if let Some(r) = rel {
            // B* as the leader along the car's path (no hold: A has not
            // bound it to B*).
            let g = (r.gap0 + r.path.get(j as usize).copied().unwrap_or(0.0)) - ps;
            (!r.free && (g + i.g) + i.len < hz).then_some((Bind::Leader, g))
        } else if i.bind == Bind::Leader && !i.free {
            let lt = if i.use_path {
                i.path.get(j as usize).copied().unwrap_or(0.0)
            } else {
                (j as f32 * hp) * i.vbar_l
            };
            let g = (i.gap + lt) - ps;
            let reach = match hold {
                Some(hg) => {
                    let r0 = (hg + i.g) + i.len;
                    if r0 > hz { r0 } else { hz }
                }
                None => hz,
            };
            let strict = (g + i.g) + i.len < reach;
            // SPEC_MICRO_START §1.2: a standing car's tie counts as found
            // (it stays while g <= the gap it last stood at).
            tie = !strict && v == 0.0 && hold.is_some_and(|hg| g <= hg);
            if !(strict || tie) && j > 0 {
                o.ended |= 1;
            }
            (strict || tie).then_some((Bind::Leader, g))
        } else {
            None
        };
        let d0 = match i.bind {
            _ if i.free || rel.is_some() => None,
            Bind::Line => Some(i.gap),
            Bind::Leader if i.line < f32::MAX => Some(i.line),
            _ => None,
        };
        let line = d0.and_then(|d0| {
            let d = d0 - ps;
            if !seen {
                seen = d + i.len <= hz - i.g;
            }
            (seen && v != 0.0).then_some((Bind::Line, d))
        });
        let block = match i.bind {
            _ if i.free => None,
            Bind::Block => Some((Bind::Block, 0.0f32)),
            // §36.60: the stop at its distance from where A measured it
            // (the fine step's A measures it again at every small step).
            Bind::Arrive => Some((Bind::Arrive, i.gap - ps)),
            _ => None,
        };
        let bind = strict_min([lead, line, block]);
        let (mut stop, gap) = match bind {
            Some((Bind::Line, d)) => (d <= v, d),
            Some((_, g)) => (true, g),
            None => (false, 0.0),
        };
        // §36.56: B* of a release is not the car's slot leader: no hold.
        let hold_next = match bind {
            Some((Bind::Leader, g)) if rel.is_none() => Some(g),
            _ => None,
        };
        if let Some(g) = hold_next {
            o.gap174 = g;
        }
        o.line_won |= matches!(bind, Some((Bind::Line, _)));
        o.rel_won |= rel.is_some() && matches!(bind, Some((Bind::Leader, _)));
        o.last_win = match bind {
            None => WIN_NONE,
            Some((Bind::Leader, _)) => WIN_LEADER,
            Some((Bind::Line, _)) => WIN_LINE,
            Some((Bind::Block, _)) => WIN_BLOCK,
            Some((Bind::Arrive, _)) => WIN_ARRIVE,
        };
        if let Some((_, g)) = bind {
            o.g174_last = g;
        }
        let line_stop = stop && matches!(bind, Some((Bind::Line, _)));
        o.line_stop |= line_stop;
        if i.roll && line_stop {
            // §36.57 `rollhold`: the speed that keeps the end of the frame
            // stoppable, at most what this small step gives without the
            // line (a leader or a zone that brakes harder still brakes).
            let ur = rollhold::choose(i, v, gap, hp, k - j);
            let (su, gu) = match strict_min([lead, None, block]) {
                Some((_, g)) => (true, g),
                None => (false, 0.0),
            };
            let (vu, _) = law(i, v, hp, hz, ps, su, gu);
            let mut u = if vu < ur { vu } else { ur };
            // Never ahead of the run with the line not blocked.
            let cap = (i.roll_cap.get(j as usize).copied().unwrap_or(f32::MAX) - s) / hp;
            if cap < u {
                u = if cap > 0.0 { cap } else { 0.0 };
            }
            v = u;
            o.rolled += 1;
        } else if i.roll_stop && line_stop {
            // §36.57: the exact stop of the step after a rolled one.
            let b = rollhold::stop_brake(i, v, gap, hp, k - j);
            let w = v - b;
            let us = if w > 0.0 { w } else { 0.0 };
            let (su, gu) = match strict_min([lead, None, block]) {
                Some((_, g)) => (true, g),
                None => (false, 0.0),
            };
            let (vu, _) = law(i, v, hp, hz, ps, su, gu);
            v = if vu < us { vu } else { us };
        } else {
            (v, stop) = law(i, v, hp, hz, ps, stop, gap);
        }
        if !(v > 0.0) && timers_ok {
            stuck -= hp;
            stood += hp;
        } else {
            stuck = 5.0;
            stood = 0.0;
        }
        o.pieces += 1;
        o.bound = stop;
        o.any_free |= !stop;
        o.tie = tie && bind.is_some_and(|(b, _)| b == Bind::Leader);
        if v_in == 0.0 && v > 0.0 && o.first_move == 0 {
            o.first_move = j + 1;
        }
        hold = hold_next;
        // The snap 0x733adf..0x733b09.
        if stop && v <= 0.5 {
            v = 0.0;
            o.stop = Some(Stop {
                piece: j + 1,
                bind: bind.map_or(i.bind, |(b, _)| b),
                gap,
            });
            if !i.use_path {
                for t in &mut o.trace[j as usize..k as usize] {
                    *t = s;
                }
                for _ in j + 1..k {
                    if timers_ok {
                        stuck -= hp;
                        stood += hp;
                    }
                }
                break;
            }
        } else if v > 0.0 {
            // Behind a leader the car may start again (SPEC_MICRO_START
            // §1.3): only the last stop counts.
            o.stop = None;
        }
        let mut ds = hp * v;
        if i.bind == Bind::Arrive && !i.free {
            // §36.60: never past the stop (the law can pass it only when
            // the cap D·h' binds; the fine step then passes it too).
            let room = i.gap - s;
            if ds > room {
                ds = if room > 0.0 { room } else { 0.0 };
                o.held += 1;
            }
        }
        s += ds;
        if let Some(t) = o.trace.get_mut(j as usize) {
            *t = s;
        }
        j += 1;
    }
    o.s = s;
    o.v = v;
    o.stuck = stuck;
    o.stood = stood;
    o.hold = hold;
    o
}

/// The envelope horizon of SPEC_MICRO_STEP §3: `max_{j<k}(s_j + H(v_j,
/// h'))` along the free run from `v` (`v_j = min(v + j·a·h', vmax)`
/// stepped as `0x71db30`).
#[must_use]
pub fn envelope(i: &Inputs) -> f32 {
    let k = i.k.clamp(1, MAX_K);
    let hp = i.h / k as f32;
    let (mut v, mut s, mut best) = (i.v, 0.0f32, 0.0f32);
    for _ in 0..k {
        let hz = s + horizon(i, v, hp);
        if hz > best {
            best = hz;
        }
        if i.vmax > v {
            let w = i.accel * hp + v;
            v = if w > i.vmax { i.vmax } else { w };
        }
        s += hp * v;
    }
    best
}

// ---------------------------------------------------------------------------
// The hand-off (SPEC_MICRO_STEP §2.3).

/// How the result goes to the game.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Kind {
    /// Still bound and moving at the end: exact.
    Moving = 0,
    /// Released inside the step (bit 0 cleared): exact.
    Released = 1,
    /// Stopped at its line with `d < 0.5`: `v_final = 0.5`, the wait bit
    /// one coarse step late.
    DeferredWait = 2,
    /// Stopped behind a leader or a block gap: `v_final = 0`.
    Stopped = 3,
    /// `v_move <= 0.5` with bit 0: the game snaps (the slot is dropped;
    /// loses at most `h/2` m of travel).
    GameSnaps = 4,
    /// Stopped at its line with `d >= 0.5`: `v_final = max(0.5, d)`.
    StuckLine = 5,
}

/// Hand-off kinds.
pub const KINDS: usize = 6;
/// Kind names.
pub const KIND_NAMES: [&str; KINDS] = [
    "moving",
    "released",
    "deferred wait bit",
    "stopped (leader / block)",
    "game snaps",
    "stuck stop line",
];

/// What R1 and R2 write.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Handoff {
    /// The kind.
    pub kind: Kind,
    /// `[A+0x15c]` at R1: `fl(S / h)`.
    pub v_move: f32,
    /// `[A+0x15c]` at R2 (`None`: R2 writes nothing).
    pub v_final: Option<f32>,
    /// Clear bit 0 at R1.
    pub clear_bit0: bool,
    /// `+0x180` / `+0x184` at R1.
    pub stuck: f32,
    /// See [`Self::stuck`].
    pub stood: f32,
}

/// The hand-off of `o` for a step of `h`.
#[must_use]
pub fn handoff(h: f32, o: &Outcome) -> Handoff {
    let v_move = o.s / h;
    let mut x = Handoff {
        kind: Kind::Moving,
        v_move,
        v_final: Some(o.v),
        clear_bit0: false,
        stuck: o.stuck,
        stood: o.stood,
    };
    if let Some(st) = o.stop {
        match st.bind {
            Bind::Line if st.gap < 0.5 => {
                x.kind = Kind::DeferredWait;
                x.v_final = Some(0.5);
                (x.stuck, x.stood) = (5.0, 0.0);
            }
            Bind::Line => {
                x.kind = Kind::StuckLine;
                x.v_final = Some(if st.gap > 0.5 { st.gap } else { 0.5 });
                (x.stuck, x.stood) = (5.0, 0.0);
            }
            // §36.60: at rest at its arrival stop: `[A+0x15c] = 0` with bit
            // 0, so the game's own snap `0x733ae3` runs in this car step and
            // C goes on into RESSTOP `0x733daf` (bit 4 clear): the hand-over
            // `0x722130` is the game's. The travel of the small steps before
            // the rest is not moved (the snap comes before `ds = h·v`).
            Bind::Arrive => {
                x.kind = Kind::GameSnaps;
                x.v_move = 0.0;
                x.v_final = None;
            }
            _ => {
                x.kind = Kind::Stopped;
                x.v_final = Some(0.0);
            }
        }
    } else if !o.bound {
        x.kind = Kind::Released;
        x.clear_bit0 = true;
    }
    if !x.clear_bit0 && v_move <= 0.5 {
        x.kind = Kind::GameSnaps;
        x.v_final = None;
    }
    x
}

/// §36.45 B.3: the hold state of a leader-bound helped car after its last
/// small step, from the flags `fl` the hand-off kind leaves: the leader
/// won it → bit 2 kept, `+0x174` = its gap; no candidate (the free branch
/// `0x735a68`) → bit 2 cleared (bit 0 is then clear already), `+0x174`
/// kept, `+0x1c0 = -1` (the third value); the line won it → `None` (that
/// would change bits 0 and 4: left as A wrote them).
#[must_use]
pub fn handoff_hold(fl: u32, o: &Outcome) -> Option<(u32, f32, bool)> {
    match o.last_win {
        WIN_LEADER => Some((fl | f::BIT_LEADER, o.g174_last, false)),
        WIN_NONE if fl & f::BIT_STOP == 0 => Some((fl & !f::BIT_LEADER, o.g174_last, true)),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Cells.

/// Cars at `0x733ada` (callee calls in count or on).
pub const C_SEEN: usize = 0;
/// Selected cars: an entry that is not a plausible pointer or a
/// `transIdx` beyond the table (the car is left to the game).
pub const C_BAD: usize = 1;
/// Selected, by binding ([`BINDS`]).
pub const C_SEL: usize = 2;
/// Selected with `k <= 1` (left to the game).
pub const C_K1: usize = C_SEL + BINDS;
/// Stop mode and moving but no binding kind.
pub const C_NO_BIND: usize = C_K1 + 1;
/// Leader binding: the leader's step speed known.
pub const C_LEAD_KNOWN: usize = C_NO_BIND + 1;
/// Leader binding, wall fallback: no leader (`-1` or beyond the table).
pub const C_LEAD_NONE: usize = C_LEAD_KNOWN + 1;
/// Wall fallback: the leader is not ahead in this pass (another vector,
/// another link, behind, or not visited yet).
pub const C_LEAD_NOT_AHEAD: usize = C_LEAD_NONE + 1;
/// Wall fallback: the leader was visited but did not reach `0x73452c`.
pub const C_LEAD_NOT_STEPPED: usize = C_LEAD_NOT_AHEAD + 1;
/// Wall fallback: the leader is in a lane change (bits 12 / 13 at its R1:
/// its move speed is not its travel, gate 929db5e C1).
pub const C_LEAD_LANE: usize = C_LEAD_NOT_STEPPED + 1;
/// Would be selected but in a lane change (bits 12 / 13): left to the game.
pub const C_LANE_SKIP: usize = C_LEAD_LANE + 1;
/// The previous step was helped (the hold of its last small step).
pub const C_HOLD_FRESH: usize = C_LANE_SKIP + 1;
/// No hold from a previous helped step.
pub const C_HOLD_NONE: usize = C_HOLD_FRESH + 1;
/// Hand-off kinds ([`KINDS`]).
pub const C_KIND: usize = C_HOLD_NONE + 1;
/// Small steps run (sum).
pub const C_PIECES: usize = C_KIND + KINDS;
/// Helped cars that ran at least one free small step.
pub const C_ANY_FREE: usize = C_PIECES + 1;
/// R2: calls matched to their car's R1 (`v̄` recorded).
pub const C_R2_SEEN: usize = C_ANY_FREE + 1;
/// R2: final speeds written (on).
pub const C_R2_WRITTEN: usize = C_R2_SEEN + 1;
/// Count: cars compared with the game.
pub const C_DIFF_N: usize = C_R2_WRITTEN + 1;
/// Count: sum of positive final-speed differences (0.01 m/dt).
pub const C_DV_POS: usize = C_DIFF_N + 1;
/// Count: sum of negative final-speed differences (0.01 m/dt).
pub const C_DV_NEG: usize = C_DV_POS + 1;
/// Final-speed difference bins ([`DV_BINS`]).
pub const C_DV_BIN: usize = C_DV_NEG + 1;
/// Final-speed difference bins.
pub const DV_BINS: usize = 7;
/// Bin edges (m/dt).
pub const DV_EDGES: [f32; DV_BINS - 1] = [-50.0, -10.0, -1.0, 1.0, 10.0, 50.0];
/// Bin names.
pub const DV_NAMES: [&str; DV_BINS] = [
    "<-50", "-50..-10", "-10..-1", "-1..1", "1..10", "10..50", ">=50",
];
/// Count: sum of positive travel differences (0.001 m).
pub const C_DS_POS: usize = C_DV_BIN + DV_BINS;
/// Count: sum of negative travel differences (0.001 m).
pub const C_DS_NEG: usize = C_DS_POS + 1;
/// Travel difference bins ([`DS_BINS`]).
pub const C_DS_BIN: usize = C_DS_NEG + 1;
/// Travel difference bins.
pub const DS_BINS: usize = 7;
/// Bin edges (m).
pub const DS_EDGES: [f32; DS_BINS - 1] = [-5.0, -1.0, -0.1, 0.1, 1.0, 5.0];
/// Bin names.
pub const DS_NAMES: [&str; DS_BINS] = [
    "<-5",
    "-5..-1",
    "-1..-0.1",
    "-0.1..0.1",
    "0.1..1",
    "1..5",
    ">=5",
];
/// Horizon option: calls of `0x735ecc`.
pub const C_HZ_CALLS: usize = C_DS_BIN + DS_BINS;
/// Horizon option: envelopes computed for a moving car (`k >= 2`).
pub const C_HZ_EVAL: usize = C_HZ_CALLS + 1;
/// Horizon option: envelopes written (on, above the game's).
pub const C_HZ_WRITTEN: usize = C_HZ_EVAL + 1;
/// Horizon option: sum of the raise over the game's `H` (0.01 m).
pub const C_HZ_RAISE: usize = C_HZ_WRITTEN + 1;
/// Horizon option: raise bins ([`HZ_BINS`]).
pub const C_HZ_BIN: usize = C_HZ_RAISE + 1;
/// Raise bins.
pub const HZ_BINS: usize = 5;
/// Raise bin edges (m).
pub const HZ_EDGES: [f32; HZ_BINS - 1] = [0.0, 5.0, 15.0, 30.0];
/// Raise bin names.
pub const HZ_NAMES: [&str; HZ_BINS] = ["0", "0..5", "5..15", "15..30", ">=30"];
/// Horizon option: the agent was not found (no envelope).
pub const C_HZ_NO_AGENT: usize = C_HZ_BIN + HZ_BINS;
/// Standing start: standing followers seen (`v == 0`, bits 0 and 2).
pub const C_ST_SEEN: usize = C_HZ_NO_AGENT + 1;
/// Standing start: not started, by exclusion ([`START_EXCL`]).
pub const C_ST_EXCL: usize = C_ST_SEEN + 1;
/// Standing-start exclusions (SPEC_MICRO_START §5.2, plus the car's own
/// lane change).
pub const START_EXCL: usize = 7;
/// Exclusion names.
pub const START_EXCL_NAMES: [&str; START_EXCL] = [
    "lot (bit 1)",
    "stop line (bit 4, or +0x188 set)",
    "wait bits 5-8",
    "released head (bit 9)",
    "other paths (bits 10/17/22)",
    "reservation (bits 18-20)",
    "own lane change (bits 12/13)",
];
/// Standing start: not started, by reason after the exclusions
/// ([`START_WHY`]).
pub const C_ST_WHY: usize = C_ST_EXCL + START_EXCL;
/// Reasons a standing follower that passed the exclusions is not started.
pub const START_WHY: usize = 13;
/// Reason names ([`StartWhy`] order).
pub const START_WHY_NAMES: [&str; START_WHY] = [
    "stuck timer <= h",
    "k = 1",
    "bad entry",
    "no leader",
    "row missing",
    "row stale",
    "leader not stepped",
    "foreign row (leg / lane / k)",
    "leader in a lane change",
    "leader did not move",
    "tie",
    "leader moved too little",
    "game would snap",
];
/// Standing start: started, by the small step `j` of the start
/// ([`MAX_K`] cells, `j = 1..=MAX_K`).
pub const C_ST_PIECE: usize = C_ST_WHY + START_WHY;
/// Standing start: started behind a leader that was itself started in
/// this step (the chain).
pub const C_ST_CHAIN: usize = C_ST_PIECE + MAX_K as usize;
/// Standing start: travel in the start step, summed (0.001 m).
pub const C_ST_TRAVEL: usize = C_ST_CHAIN + 1;
/// Standing start: travel bins ([`ST_BINS`]).
pub const C_ST_TRAVEL_BIN: usize = C_ST_TRAVEL + 1;
/// Start-step travel bins.
pub const ST_BINS: usize = 6;
/// Bin edges (m).
pub const ST_EDGES: [f32; ST_BINS - 1] = [0.1, 0.25, 0.5, 1.0, 2.0];
/// Bin names.
pub const ST_NAMES: [&str; ST_BINS] = ["<0.1", "0.1..0.25", "0.25..0.5", "0.5..1", "1..2", ">=2"];
/// §36.45: helped leader-bound cars whose leader's row was older than the
/// previous sub-step (a wall; [`RULE_GEN`]).
pub const C_LEAD_STALE: usize = C_ST_TRAVEL_BIN + ST_BINS;
/// §36.45: helped leader-bound cars that used the leader's per-small-step
/// record ([`RULE_PATH`]).
pub const C_LEAD_PATH: usize = C_LEAD_STALE + 1;
/// §36.45: the binding ended inside the step, by reason ([`END_NAMES`]).
pub const C_END: usize = C_LEAD_PATH + 1;
/// §36.45: reasons (§36.46: "own line passed" went with the retired
/// `line`).
pub const ENDS: usize = 1;
/// §36.45: reason names.
pub const END_NAMES: [&str; ENDS] = ["leader out of reach"];
/// §36.45: hand-offs that wrote the last small step's bits 0 / 2 / 4 and
/// `+0x174` ([`RULE_FLAGS`]).
pub const C_FLAGS: usize = C_END + ENDS;
/// §36.46 [`RULE_PREDICT`]: helped leader-bound cars whose leader was
/// predicted, by kind (a coarse link mover, a box mover, the bound of a
/// leader the helper will help; [`PRED_NAMES`]).
pub const C_PR_KIND: usize = C_FLAGS + 1;
/// §36.46: kinds of a prediction.
pub const PREDS: usize = 3;
/// §36.46: kind names.
pub const PRED_NAMES: [&str; PREDS] = ["coarse link mover", "box mover", "bound (helped later)"];
/// §36.46: predictions refused (a wall), by reason ([`predict::WALL_NAMES`]).
pub const C_PR_WALL: usize = C_PR_KIND + PREDS;
/// §36.46: the predicted travel of the whole step, summed (0.001 m).
pub const C_PR_TRAVEL: usize = C_PR_WALL + predict::WALLS;
/// §36.46: box leaders that reach the end of their curve inside the step
/// (the travel clamped there).
pub const C_PR_HANDOVER: usize = C_PR_TRAVEL + 1;
/// Diagnostic [`RULE_NOLINE`]: line-bound cars left to the game.
pub const C_LINE_SKIP: usize = C_PR_HANDOVER + 1;
/// §36.49 [`RULE_LANE`]: moving cars in their own lane change helped.
pub const C_LN_OWN: usize = C_LINE_SKIP + 1;
/// §36.49: standing followers in their own lane change examined (not
/// refused by it).
pub const C_LN_OWN_START: usize = C_LN_OWN + 1;
/// §36.49: own lane change refused: it began in this sub-step (the car's
/// row of the previous sub-step has no lane-change bits).
pub const C_LN_NEW: usize = C_LN_OWN_START + 1;
/// §36.49: own lane change refused: the curve fields failed their checks.
pub const C_LN_BAD: usize = C_LN_NEW + 1;
/// §36.49 [`RULE_LANELEAD`]: moving followers that took a changing
/// leader's frame `ds`.
pub const C_LN_LEAD: usize = C_LN_BAD + 1;
/// §36.49: standing followers that took a changing leader's frame `ds`.
pub const C_LN_LEAD_START: usize = C_LN_LEAD + 1;
/// §36.49: of those, in the leader's source lane (`+0x1d0`).
pub const C_LN_SRC: usize = C_LN_LEAD_START + 1;
/// §36.49: a changing leader's frame `ds` missing or implausible (a wall).
pub const C_LN_DS_BAD: usize = C_LN_SRC + 1;
/// §36.49 [`RULE_STARTPRED`]: standing followers whose leader was
/// predicted, by kind ([`PRED_NAMES`]).
pub const C_SP_KIND: usize = C_LN_DS_BAD + 1;
/// §36.49: the prediction refused (a wall).
pub const C_SP_WALL: usize = C_SP_KIND + PREDS;
/// §36.49 [`RULE_WHY`]: refused standing followers that would have
/// started, by refusal ([`WHY_NAMES`]).
pub const C_WHY: usize = C_SP_WALL + 1;
/// §36.49: refusals [`RULE_WHY`] reruns.
pub const WHYS: usize = 4;
/// §36.49: their names.
pub const WHY_NAMES: [&str; WHYS] = [
    "own lane change",
    "leader in a lane change",
    "foreign row",
    "row stale / missing (predicted)",
];
/// §36.49: of the refused, the small steps were run (the leader's motion
/// known), by refusal ([`WHY_NAMES`]).
pub const C_WHY_RUN: usize = C_WHY + WHYS;
/// §36.49: `leader not stepped` with a waiting leader (bits 5–7: it does
/// not move in this sub-step).
pub const C_WHY_NS_WAIT: usize = C_WHY_RUN + WHYS;
/// §36.49: `leader not stepped`, any other leader (a box path, the snap
/// with the wait bit, a lot or curve path).
pub const C_WHY_NS_OTHER: usize = C_WHY_NS_WAIT + 1;
/// §36.49 [`RULE_FREE`] / [`RULE_FREECOUNT`]: free cars whose envelope is
/// at or below `+0x164` (the free small steps are the fine step's).
pub const C_FR_FREE: usize = C_WHY_NS_OTHER + 1;
/// §36.49: free cars whose envelope is above `+0x164` (the fine step may
/// bind them inside the step; left to the game).
pub const C_FR_MAYBIND: usize = C_FR_FREE + 1;
/// §36.49: free cars refused: A's target / brake not the free branch's
/// from the fields the small steps use, a line set, `k = 1` or a bad
/// entry.
pub const C_FR_REFUSED: usize = C_FR_MAYBIND + 1;
/// §36.49: free hand-offs written ([`RULE_FREE`], on).
pub const C_FR_WRITTEN: usize = C_FR_REFUSED + 1;
/// §36.49: provably free: free small steps − game, travel (0.001 m),
/// positive / negative sums; speed (0.01 m/dt) likewise.
pub const C_FR_DS_POS: usize = C_FR_WRITTEN + 1;
/// See [`C_FR_DS_POS`].
pub const C_FR_DS_NEG: usize = C_FR_DS_POS + 1;
/// See [`C_FR_DS_POS`].
pub const C_FR_DV_POS: usize = C_FR_DS_NEG + 1;
/// See [`C_FR_DS_POS`].
pub const C_FR_DV_NEG: usize = C_FR_DV_POS + 1;
/// §36.49: may bind: the same four sums.
pub const C_FR_MB_DS_POS: usize = C_FR_DV_NEG + 1;
/// See [`C_FR_MB_DS_POS`].
pub const C_FR_MB_DS_NEG: usize = C_FR_MB_DS_POS + 1;
/// See [`C_FR_MB_DS_POS`].
pub const C_FR_MB_DV_POS: usize = C_FR_MB_DS_NEG + 1;
/// See [`C_FR_MB_DS_POS`].
pub const C_FR_MB_DV_NEG: usize = C_FR_MB_DV_POS + 1;
/// §36.49: own lane change refused: the step may finish the change (the
/// game then moves the whole arc, which can be ahead of the fine step's
/// chord; Q18 §1, `rem > 0`).
pub const C_LN_FINISH: usize = C_FR_MB_DV_NEG + 1;
/// §36.52 [`RULE_REDLINE`]: stop answers of the walk's stop query
/// `0x730176` at leg 0, marked "red in this sub-step" (the site-1 stub's
/// body, [`redline::on_stop`]).
pub const C_RL_MARKED: usize = C_LN_FINISH + 1;
/// §36.52: stop answers at leg 0 whose mark could not be stored (the
/// agent's set of [`redline::RedMarks`] full of marks of this sub-step, or
/// an implausible agent).
pub const C_RL_FULL: usize = C_RL_MARKED + 1;
/// §36.52: stop answers at another leg (not marked).
pub const C_RL_OTHER_LEG: usize = C_RL_FULL + 1;
/// §36.52: line-bound cars at R1 marked red in this sub-step: helped.
pub const C_RL_HELPED: usize = C_RL_OTHER_LEG + 1;
/// §36.52: line-bound cars at R1 not marked red: left to the game, with
/// no mark at all.
pub const C_RL_LEFT: usize = C_RL_HELPED + 1;
/// §36.52: ... left to the game, with a mark of an older sub-step (red
/// last time, not now).
pub const C_RL_LEFT_OLD: usize = C_RL_LEFT + 1;
/// §36.52: helped leader-bound cars with a blocked line in view
/// (`Inputs::line < FLT_MAX`), marked red in this sub-step.
pub const C_RL_LEAD_RED: usize = C_RL_LEFT_OLD + 1;
/// §36.52: ... not marked red.
pub const C_RL_LEAD_NOT: usize = C_RL_LEAD_RED + 1;
/// §36.52: of [`C_RL_LEAD_RED`], the line won at least one small step.
pub const C_RL_LEAD_WIN_RED: usize = C_RL_LEAD_NOT + 1;
/// §36.52: of [`C_RL_LEAD_NOT`], the line won at least one small step.
pub const C_RL_LEAD_WIN_NOT: usize = C_RL_LEAD_WIN_RED + 1;
/// §36.56: the walk counters of [`unblock::Walk`] ([`unblock::WALK_CELLS`]
/// cells from here, [`unblock::W_CALLS`] order).
pub const C_UB_W: usize = C_RL_LEAD_WIN_NOT + 1;
/// §36.56: line-bound cars at R1 with a B\* record of this sub-step.
pub const C_UB_REC: usize = C_UB_W + unblock::WALK_CELLS;
/// §36.56: line-bound cars at R1 without one.
pub const C_UB_NOREC: usize = C_UB_REC + 1;
/// §36.56: B\* flips in this step, by kind ([`unblock::FLIP_NAMES`]).
pub const C_UB_FLIP: usize = C_UB_NOREC + 1;
/// §36.56: B\* does not flip in this step, by reason
/// ([`unblock::NOFLIP_NAMES`]).
pub const C_UB_NOFLIP: usize = C_UB_FLIP + unblock::FLIPS;
/// §36.56: the release small step (1-based) `2 ..= MAX_K` (cell `n - 2`).
pub const C_UB_AT: usize = C_UB_NOFLIP + unblock::NOFLIPS;
/// §36.56: the flip in the last small step: the release would be beyond
/// the step (nothing changes).
pub const C_UB_BEYOND: usize = C_UB_AT + MAX_K as usize - 1;
/// §36.56: refused by a guard, by guard ([`unblock::GUARD_NAMES`]).
pub const C_UB_GUARD: usize = C_UB_BEYOND + 1;
/// §36.56: releases (written in `on`, computed in `count`).
pub const C_UB_RELEASED: usize = C_UB_GUARD + unblock::GUARDS;
/// §36.56: of them, B\* won a small step (the car followed it).
pub const C_UB_FOLLOW: usize = C_UB_RELEASED + 1;
/// §36.56: of them, B\*'s travel was not known (a wall at its start).
pub const C_UB_BWALL: usize = C_UB_FOLLOW + 1;
/// §36.57 [`RULE_ROLLHOLD`]: helped car-steps with a stop line (bound to
/// it, or leader-bound with a blocked line in view) examined.
pub const C_RH_SEEN: usize = C_UB_BWALL + 1;
/// §36.57: rolled (the rule's outcome went to the hand-off).
pub const C_RH_ROLLED: usize = C_RH_SEEN + 1;
/// §36.57: the rolled cars' end speeds, summed (0.01 m/dt).
pub const C_RH_VSUM: usize = C_RH_ROLLED + 1;
/// §36.57: the rolled cars' distances left to the line, summed (0.001 m).
pub const C_RH_DSUM: usize = C_RH_VSUM + 1;
/// §36.57: not rolled, by reason ([`rollhold::WHY_NAMES`]).
pub const C_RH_NOT: usize = C_RH_DSUM + 1;
/// §36.57: rolled cars whose next step finds the line blocked again (bit
/// 4, or `+0x188` set by the walk).
pub const C_RH_AGAIN: usize = C_RH_NOT + rollhold::WHYS;
/// §36.57: ... finds it not blocked (the block gone).
pub const C_RH_GONE: usize = C_RH_AGAIN + 1;
/// §36.60 [`RULE_ARRIVE`]: arrival-stop car steps seen at R1 (`v > 0`,
/// bits 0 and 18).
pub const C_AR_SEEN: usize = C_RH_GONE + 1;
/// §36.60: of them, helped (`on`: the hand-off written; `count`:
/// computed).
pub const C_AR_HELPED: usize = C_AR_SEEN + 1;
/// §36.60: not helped, by reason ([`arrive::WHY_NAMES`]).
pub const C_AR_NOT: usize = C_AR_HELPED + 1;
/// §36.60: helped, by how the step ended ([`arrive::END_NAMES`]).
pub const C_AR_END: usize = C_AR_NOT + arrive::WHYS;
/// §36.60: the small step (1-based) of the rest, summed over the helped
/// steps that ended at rest.
pub const C_AR_REST_PIECE: usize = C_AR_END + arrive::ENDS;
/// §36.60: the distance left to the stop at the hand-off (`+0x174 − S`
/// of the small steps), summed (0.001 m).
pub const C_AR_DSUM: usize = C_AR_REST_PIECE + 1;
/// §36.60: the travel of the small steps before the rest, which the
/// game's snap does not move, summed (0.001 m).
pub const C_AR_DROP: usize = C_AR_DSUM + 1;
/// §36.60: small steps whose travel was held at the stop.
pub const C_AR_HELD: usize = C_AR_DROP + 1;
/// Cells.
pub const CELLS: usize = C_AR_HELD + 1;

/// Why a standing follower that passed the exclusions is not started
/// (cell `C_ST_WHY + why`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum StartWhy {
    /// `+0x180 <= h`: fine would reroute on a standing small step.
    Stuck = 0,
    /// `k <= 1`.
    K1,
    /// The entry is not a plausible pointer or its `transIdx` is beyond
    /// the table.
    Bad,
    /// `+0x1c0` is `-1` or beyond the table.
    NoLeader,
    /// The leader's row was never written.
    Missing,
    /// The leader's row is not from this sub-step (its generation).
    Stale,
    /// The leader's row is from this sub-step but its R2 did not run.
    NotStepped,
    /// Another leg, another lane (`+0x1d2`) or another `k`.
    Foreign,
    /// The leader was in a lane change at its R1 (bits 12 / 13).
    LeaderLane,
    /// The leader's travel in this step is 0.
    NoMove,
    /// Held to the end only by the tie rule.
    Tie,
    /// The leader moved, but not far enough to release the car (fine
    /// keeps it too).
    Little,
    /// The hand-off would leave `v_move <= 0.5` with bit 0 (never for a
    /// real start; defensive).
    Snap,
}

/// The exclusion group of a standing follower's flags (`None`: none), in
/// [`START_EXCL_NAMES`] order.
#[must_use]
pub const fn start_exclusion(flags: u32) -> Option<usize> {
    let groups: [u32; START_EXCL] = [
        1 << 1,
        1 << 4,
        0xF << 5,
        1 << 9,
        (1 << 10) | (1 << 17) | (1 << 22),
        0x7 << 18,
        f::LANE_CHANGE,
    ];
    let mut i = 0;
    while i < START_EXCL {
        if flags & groups[i] != 0 {
            return Some(i);
        }
        i += 1;
    }
    None
}

/// The bin of `x` over ascending `edges` (`x < edges[0]` → 0).
#[must_use]
pub fn bin_of(x: f32, edges: &[f32]) -> usize {
    edges.iter().take_while(|e| x >= **e).count()
}

/// `|x| · scale` as a saturating `u32` (SSE truncation; NaN → 0).
#[must_use]
#[allow(clippy::neg_cmp_op_on_partial_ord)] // NaN -> 0
pub fn scaled(x: f32, scale: f32) -> u32 {
    let y = x.abs() * scale;
    if !(y >= 1.0) {
        0
    } else if y >= 2_147_483_647.0 {
        i32::MAX as u32
    } else {
        y as i32 as u32
    }
}

/// Per-frame cells.
#[derive(Debug)]
pub struct MicroCells {
    /// The values.
    pub cells: [AtomicU32; CELLS],
}

impl Default for MicroCells {
    fn default() -> Self {
        Self::new()
    }
}

impl MicroCells {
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

    /// Reads and resets every cell.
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
pub struct MicroSnapshot {
    /// The cells, summed.
    pub cells: [u64; CELLS],
    /// Frames folded.
    pub frames: u64,
}

impl Default for MicroSnapshot {
    fn default() -> Self {
        Self {
            cells: [0; CELLS],
            frames: 0,
        }
    }
}

impl MicroSnapshot {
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
pub struct MicroStats {
    cells: [AtomicU64; CELLS],
    frames: AtomicU64,
}

impl Default for MicroStats {
    fn default() -> Self {
        Self::new()
    }
}

impl MicroStats {
    /// Zeroed.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            cells: [const { AtomicU64::new(0) }; CELLS],
            frames: AtomicU64::new(0),
        }
    }

    /// Folds one frame's cells.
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
    pub fn snapshot(&self) -> MicroSnapshot {
        let mut s = MicroSnapshot::default();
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
// The live state.

/// Mode words of [`MicroState::mode`].
pub const MODE_OFF: u32 = 0;
/// See [`MODE_OFF`].
pub const MODE_COUNT: u32 = 1;
/// See [`MODE_OFF`].
pub const MODE_ON: u32 = 2;

/// The words the stubs read (`repr(C)`: the naked stubs use the offsets).
#[repr(C)]
#[derive(Debug, Default)]
pub struct MicroState {
    /// [`MODE_OFF`] / [`MODE_COUNT`] / [`MODE_ON`].
    pub mode: AtomicU32,
    /// The target small step (`f32` bits).
    pub target: AtomicU32,
    /// `1`: the envelope horizon at `0x735ecc`.
    pub horizon: AtomicU32,
    /// The agent of the last R1 call (`0` = none / consumed by R2).
    pub last_agent: AtomicU32,
    /// Its row in [`Track`] ([`MAX_IDX`] = the spare row).
    pub last_ti: AtomicU32,
    /// `1`: R2 writes [`Self::slot_vfinal`] for `last_agent`.
    pub slot_write: AtomicU32,
    /// `v_final` bits.
    pub slot_vfinal: AtomicU32,
    /// [`START_OFF`] / [`START_COUNT`] / [`START_ON`].
    pub start: AtomicU32,
    /// The generation the host tests use (the live body passes the
    /// sub-step serial of `0x7360b7`, `delay_count::CLOCK`).
    pub stamp: AtomicU32,
    /// §36.45: the agent of the last R1 call when the helper ran for it
    /// (`on`: its hand-off went to the game; `count`: what it would have
    /// done), else 0; read by the crossing counter of the same per-car
    /// body ("helped in this step").
    pub helped_agent: AtomicU32,
    /// §36.45: its category ([`HELP_CAT_NAMES`], 1..).
    pub helped_cat: AtomicU32,
    /// §36.45: 1 + its leader reason ([`LEAD_NAMES`]) when leader-bound,
    /// else 0.
    pub helped_lead: AtomicU32,
    /// §36.45: the rule bits ([`MicroConfig::rules`] at every arm:
    /// [`RULES_DEFAULT`] unless [`MICRO_RULES_ENV`] says otherwise).
    pub rules: AtomicU32,
    /// §36.50: `1` when [`MicroConfig::history`] (published at every arm,
    /// kept by the disarm for the lines).
    pub history: AtomicU32,
    /// §36.50: the agent of the last R1 the history recorded (0: none),
    /// for the crossing of the same per-car body.
    pub hist_agent: AtomicU32,
    /// §36.50: its row.
    pub hist_ti: AtomicU32,
}

/// Start words of [`MicroState::start`].
pub const START_OFF: u32 = 0;
/// See [`START_OFF`].
pub const START_COUNT: u32 = 1;
/// See [`START_OFF`].
pub const START_ON: u32 = 2;

impl MicroState {
    /// Off.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            mode: AtomicU32::new(0),
            target: AtomicU32::new(0),
            horizon: AtomicU32::new(0),
            last_agent: AtomicU32::new(0),
            last_ti: AtomicU32::new(MAX_IDX),
            slot_write: AtomicU32::new(0),
            slot_vfinal: AtomicU32::new(0),
            start: AtomicU32::new(0),
            stamp: AtomicU32::new(0),
            helped_agent: AtomicU32::new(0),
            helped_cat: AtomicU32::new(0),
            helped_lead: AtomicU32::new(0),
            rules: AtomicU32::new(RULES_DEFAULT),
            history: AtomicU32::new(0),
            hist_agent: AtomicU32::new(0),
            hist_ti: AtomicU32::new(MAX_IDX),
        }
    }
}

/// Words per [`Track`] row (a power of two: R2 indexes rows with a
/// shift).
pub const TRACK_WORDS: usize = 32;
/// `log2(TRACK_WORDS · 4)`: the row shift of the R2 stub.
pub const TRACK_SHIFT: u32 = (TRACK_WORDS * 4).trailing_zeros();
const _: () = assert!(TRACK_WORDS.is_power_of_two());
/// [`Track`] row word: the entry at the car's last R1.
pub const T_ENTRY: usize = 0;
/// [`Track`] row word: the car's leg at its last R1 (`i16`, as `u32`).
pub const T_LEG: usize = 1;
/// [`Track`] row word: the car's step speed `v̄` at its last R2
/// ([`VBAR_NONE`] until then).
pub const T_VBAR: usize = 2;
/// [`Track`] row word: the generation (the sub-step serial) of the car's
/// last R1 (`0`: never written).
pub const T_GEN: usize = 3;
/// [`Track`] row word: the lane byte `+0x1d2` (bits 0–15, at most 0xFF), the `k` of the
/// travel record (bits 16–23; `0`: no record, the leader's travel is
/// `S·m/k` from its `v̄`), the lane-change bits 12 / 13 at its R1 (bits
/// 24–25; not 0: its followers take it as a wall, gate 929db5e C1) and
/// "started in this step" (bit 26).
pub const T_LANE: usize = 4;
/// [`Track`] row words: the car's own cumulative travel at the end of its
/// small steps `1..k` (SPEC_MICRO_START §3.1, `s(1..k-1)`, at most
/// `MAX_K - 1` words).
pub const T_PATH: usize = 5;
const _: () = assert!(T_PATH + MAX_K as usize - 1 <= TRACK_WORDS);
// §36.46: words 16..32 are free (the retired `lower` kept the final speed
// and the decel there); the row stays 32 words, so R2's shift is still 7.
/// [`T_LANE`]: the `k` field.
pub const LANE_K_SHIFT: u32 = 16;
/// [`T_LANE`]: the lane-change field (`flags >> 12 << 24`).
pub const LANE_LC_SHIFT: u32 = 24;
/// [`T_LANE`]: the car was started in this step.
pub const LANE_STARTED: u32 = 1 << 26;
/// [`T_LANE`] (§36.45): the helper ran for the car at its last speed
/// update (a helped moving car or a started standing car; `on`: its
/// hand-off went to the game, `count`: computed only). Read by the
/// leader-gap probe at the next car-following pass.
pub const LANE_HELPED: u32 = 1 << 27;
/// [`T_LANE`] (§36.49 [`RULE_LANE`]): the travel record is the lane
/// step's chord (a lower bound of the car's link position), not its arc.
pub const LANE_CHORD: u32 = 1 << 28;
/// [`T_LANE`] (§36.49): the source-lane byte `+0x1d0` at R1, bits 8–15
/// (Q18 §2c: a changing car is also in the slot of that lane until 60 %
/// across).
pub const LANE_SRC_SHIFT: u32 = 8;
/// [`Track`] row word (§36.49 [`RULE_LANELEAD`]): the move `ds` of the
/// car's last R2, read from pass C's frame slot `[esp+0x28]` (Q18 §1: the
/// lane step has rewritten it by then; [`VBAR_NONE`] until R2).
pub const T_DS: usize = 16;
const _: () = assert!(T_DS >= T_PATH + MAX_K as usize - 1 && T_DS < TRACK_WORDS);
/// [`Track`] row word (§36.57 [`RULE_ROLLHOLD`]): the agent whose last
/// helped step was rolled (`0`: none); read and cleared at its next R1.
pub const T_ROLL: usize = 17;
const _: () = assert!(T_ROLL > T_DS && T_ROLL < TRACK_WORDS);

/// §36.45: the micro step's categories of a car at the crossing counter:
/// not helped, the six hand-off kinds ([`KIND_NAMES`] order, `1 + kind`),
/// a started standing car.
pub const HELP_CATS: usize = 2 + KINDS;
/// §36.45: category names.
pub const HELP_CAT_NAMES: [&str; HELP_CATS] = [
    "not helped",
    "moving",
    "released",
    "deferred wait bit",
    "stopped (leader / block)",
    "game snaps",
    "stuck stop line",
    "started",
];
/// §36.45: the category of a started standing car.
pub const CAT_STARTED: usize = HELP_CATS - 1;
/// §36.45: the leader-motion reasons of a helped leader-bound car
/// ([`LeadWhy`] order; §36.46 appends the predictions at the end, so the
/// crossing counter's cells of the older reasons keep their place).
pub const LEADS: usize = 11;
/// §36.45: reason names.
pub const LEAD_NAMES: [&str; LEADS] = [
    "known",
    "wall: no leader",
    "wall: not ahead in this pass",
    "wall: not stepped",
    "wall: leader in a lane change",
    "lower bound (retired)",
    "wall: stale row",
    "predicted: coarse link mover",
    "predicted: box mover",
    "predicted: bound (helped later)",
    "wall: prediction refused",
];

/// §36.45 rule bits of [`MicroState::rules`] ([`RULES_DEFAULT`] in a
/// session unless [`MICRO_RULES_ENV`] says otherwise; the model experiment
/// turns them on one by one). Leader rows count only when written in this
/// sub-step (the generation = the sub-step serial).
pub const RULE_GEN: u32 = 1;
/// §36.45 B.1: every helped car records its travel at each small step; a
/// moving follower uses its leader's record (else `j·h'·v̄`).
pub const RULE_PATH: u32 = 1 << 1;
// Bit 2 was `lower` and bit 4 `line` (§36.45; retired in §36.46: `lower`
// failed the image check, `line` frees cars that have not crossed). Their
// names are refused at parse time ([`RETIRED_RULES`]) and their code is
// gone; the bits stay unused.
/// §36.45: a leader in another vector (the next link) is used when its row
/// is from this sub-step; without it, a wall (`not ahead in this pass`).
pub const RULE_OTHER: u32 = 1 << 3;
/// §36.45 B.3: for a car A bound to its leader, the hand-off leaves bit 2,
/// `+0x174` and `+0x1c0` as the last small step's A would (the next car
/// following's bit-2 hold reads them). Bits 0 and 4 stay as A and the
/// hand-off kinds leave them: they label the crossing and feed the next
/// walk's line reach, and the fine step's label is the one of the small
/// step in which the car crosses, which the helper does not know.
pub const RULE_FLAGS: u32 = 1 << 5;
/// §36.46 (SPEC_LEADER_PREDICT): a leader whose motion of this sub-step is
/// not known yet (no row of this sub-step with an R2 speed: a box car, or
/// a car stepped later in the pass) is predicted from its own agent fields
/// at the follower's R1 instead of being a wall. Needs [`RULE_GEN`] and
/// [`RULE_OTHER`].
pub const RULE_PREDICT: u32 = 1 << 6;
/// Diagnostic (2026-12-03, late): a car that car-following bound to its
/// STOP LINE (bit 4) is not helped; it takes the game's own coarse step,
/// as in the regular game. Reason to test it: the helper brakes a
/// line-bound car in small steps against a blocked state that the walk
/// reports only once per car step, so it can bring the car to a standstill
/// at a line whose block the fine step would have seen go away (in MSD
/// 15,076 line streaks ended with the block gone while the car moved,
/// against 27,024 regular and 27,224 fine), and a standstill at a line
/// costs the wait-bit cycle. Not part of `all`.
pub const RULE_NOLINE: u32 = 1 << 7;
/// §36.49 (Q18): a car in its own lane change (bits 12 / 13) is helped
/// (and a standing one started) when the change began before this
/// sub-step (its row of the previous sub-step has the bits) and its curve
/// fields pass their checks; its own position in the gap tests is the
/// lane step's chord of its travel (`+0x198`, the table `+0x10c`, the
/// curve `+0xdc`; the arc itself when the step may finish the change), and
/// its record for the car behind is the chord too. Needs [`RULE_GEN`].
pub const RULE_LANE: u32 = 1 << 8;
/// §36.49 (Q18 §4c): a leader in a lane change whose row is of this
/// sub-step gives its real travel, the frame `ds` R2 reads at `0x73452c`
/// (after the lane step rewrote it), instead of a wall; the standing start
/// also accepts a follower in the leader's source lane (`+0x1d0`). Needs
/// [`RULE_GEN`].
pub const RULE_LANELEAD: u32 = 1 << 9;
/// §36.49: a standing follower whose leader has no row of this sub-step
/// (stepped later in the pass, or a box car) is started on the leader's
/// prediction ([`predict::predict`], the walls of SPEC_LEADER_PREDICT)
/// instead of being refused (`row stale` / `row missing`). Needs
/// [`RULE_GEN`]; acts only with the standing start.
pub const RULE_STARTPRED: u32 = 1 << 10;
/// §36.49, count only (diagnostic): for a standing follower refused by
/// its own lane change, its leader's lane change, `leader not stepped`,
/// `foreign row` or `row stale`, how many would really have started (the
/// small steps run on what is known of the leader), and a `not stepped`
/// leader split into waiting (bits 5–7: it does not move) and other.
/// Needs [`RULE_GEN`]. Not part of `all`.
pub const RULE_WHY: u32 = 1 << 11;
/// §36.49: a car free at the start of the step (`v > 0`, bits 0, 2, 4
/// clear, no line, no lane change, A's target and brake as the free branch
/// writes them) whose envelope of the free run is at or below the horizon
/// A used (`+0x164`) takes the free small steps: no small step of the fine
/// step can find a leader or a line for it, so they are the fine step's
/// result for that car (the Euler gain of the coarse step removed).
/// **Refused live** (no name; the host model sets the bit): a follower
/// left to the coarse step keeps the Euler gain and closes on the slower
/// leader, below the fine step's gap (model: smallest bumper gap −1.31 m,
/// headways under 30 s −7 to −11 points). Not part of `all`.
pub const RULE_FREE: u32 = 1 << 12;
/// §36.49, count only (diagnostic): [`RULE_FREE`]'s counts without its
/// hand-off (how many free cars, how many with the envelope above
/// `+0x164`, where the fine step may bind them, and the free small steps'
/// travel and speed against the game's). Not part of `all`.
pub const RULE_FREECOUNT: u32 = 1 << 13;
/// §36.52: a car bound to its STOP LINE (bit 4) is helped only when the
/// pre-pass walk's stop query `0x730176` answered "stop" for it at leg 0
/// in this sub-step (a red light: [`redline::RedMarks`], written by the
/// site-1 stub of `head_release`); any other line-bound car (the block is
/// exitClear's or the turn / merge test's, or the mark is missing) takes
/// the game's coarse step, as with [`RULE_NOLINE`]. Refused with
/// [`RULE_NOLINE`]. Not part of `all` until it is scored.
pub const RULE_REDLINE: u32 = 1 << 14;
/// §36.56: a car bound to its STOP LINE whose exitClear at the pre-pass
/// walk was refused for room behind a stopped car B\* of the exit lane
/// ([`unblock::Walk`], recorded during the real walk) is released inside
/// the step when B\* stops being "stopped" in it: the line is dropped
/// from the small step after B\* flips, and the car follows B\*. Tested
/// before [`RULE_NOLINE`] / [`RULE_REDLINE`]; goes with either. Not part
/// of `all` until it is scored.
pub const RULE_UNBLOCK: u32 = 1 << 15;
/// The rules that act only on dated rows.
pub const RULES_NEED_GEN: u32 =
    RULE_PATH | RULE_OTHER | RULE_PREDICT | RULE_LANE | RULE_LANELEAD | RULE_STARTPRED | RULE_WHY;
/// Every rule that is not retired or diagnostic (`all`).
pub const RULES_ALL: u32 = RULE_GEN
    | RULE_PATH
    | RULE_OTHER
    | RULE_FLAGS
    | RULE_PREDICT
    | RULE_LANE
    | RULE_LANELEAD
    | RULE_STARTPRED;
/// §36.54, diagnostic (not in [`RULES_ALL`]; needs [`RULE_PREDICT`]): a
/// predicted junction-box leader's whole predicted step counts from the
/// follower's second small step on, instead of spread over the step. That
/// is what a link car on fine steps sees of a box car left on the coarse
/// step (run FXB: the box car takes its whole step on the first piece).
/// It is ahead of the fine step inside the frame and equal to the
/// prediction at its end.
pub const RULE_BOXSTEP: u32 = 1 << 20;
/// §36.55 (not in [`RULES_ALL`] until it is scored; needs
/// [`RULE_PREDICT`]): a predicted junction-box leader's travel on the
/// follower's axis by the exact table mapping, [`predict::BOX_SHARE`] of
/// its own travel when the follower's table cannot be used (instead of a
/// wall), and followed past the end of its curve onto the exit leg
/// (instead of cut there).
pub const RULE_BOXEXACT: u32 = 1 << 21;
/// §36.57 (not in [`RULES_ALL`] until it is scored; refused with
/// [`RULE_NOLINE`]): a helped car whose stop line wins a small step in
/// stop mode does not come to rest inside the frame: in those small steps
/// it keeps as much speed as it can while it ends the frame at a point
/// and speed from which it can still stop at the line in the next frame
/// ([`rollhold`]); the hand-off is "moving". With [`RULE_REDLINE`], a car
/// marked red in this sub-step keeps the exact stop and the others take
/// this rule (instead of the game's coarse step); a car released by
/// [`RULE_UNBLOCK`] keeps the release.
pub const RULE_ROLLHOLD: u32 = 1 << 22;
/// §36.60 (not in [`RULES_ALL`] until it is scored): a moving car in stop
/// mode bound to its ARRIVAL STOP (bit 18; bits 19 and 20, the curb and
/// lot arrivals, stay excluded) is helped too: its small steps take the
/// game's stop-mode law toward the stop at `+0x174` (checked equal to the
/// reservation gap `+0x1a0`), never past it; brought to rest, it is handed
/// to the game's own snap in this car step, so C goes on into RESSTOP and
/// the game does its own hand-over ([`arrive`]).
pub const RULE_ARRIVE: u32 = 1 << 23;
/// Every bit a mask may carry ([`RULES_ALL`] and the diagnostic rules).
pub const RULES_KNOWN: u32 = RULES_ALL
    | RULE_NOLINE
    | RULE_WHY
    | RULE_FREECOUNT
    | RULE_FREE
    | RULE_REDLINE
    | RULE_UNBLOCK
    | RULE_BOXSTEP
    | RULE_BOXEXACT
    | RULE_ROLLHOLD
    | RULE_ARRIVE;
/// §36.49: the rules that have their own line (`micro_step rules`).
pub const RULES_49: u32 =
    RULE_LANE | RULE_LANELEAD | RULE_STARTPRED | RULE_WHY | RULE_FREE | RULE_FREECOUNT;
/// §36.46: the mask when [`MICRO_RULES_ENV`] is unset: `gen,path,flags`
/// (the set that ran live in MSF).
pub const RULES_DEFAULT: u32 = RULE_GEN | RULE_PATH | RULE_FLAGS;

/// The lane-change bits of a [`T_LANE`] word (`flags & 0x3000`).
#[must_use]
pub const fn lane_lc(w: u32) -> u32 {
    ((w >> LANE_LC_SHIFT) & 3) << 12
}

/// Per-car rows by `transIdx` (one spare row at [`MAX_IDX`]): what a
/// follower needs from its leader.
#[repr(C)]
#[derive(Debug)]
pub struct Track {
    /// The rows.
    pub rows: [[AtomicU32; TRACK_WORDS]; MAX_IDX as usize + 1],
}

impl Default for Track {
    fn default() -> Self {
        Self::new()
    }
}

impl Track {
    /// Empty.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            rows: [const { [const { AtomicU32::new(0) }; TRACK_WORDS] }; MAX_IDX as usize + 1],
        }
    }

    /// Clears every row.
    pub fn clear(&self) {
        for r in &self.rows {
            for w in r {
                w.store(0, Ordering::Relaxed);
            }
        }
    }
}

/// [`Holds`] row word: the agent.
pub const H_AGENT: usize = 0;
/// [`Holds`] row word: `+0x174` of the last small step (with [`H_BIT2`]).
pub const H_HOLD: usize = 1;
/// [`Holds`] row word: the trip clock after the helped step.
pub const H_TRIP: usize = 2;
/// [`Holds`] row word: bit 2 after the last small step (`1`: the leader
/// won it; the hold is [`H_HOLD`]).
pub const H_BIT2: usize = 3;

/// Per-car hold of the last helped step, by `transIdx`.
#[derive(Debug)]
pub struct Holds {
    /// The rows.
    pub rows: [[AtomicU32; 4]; MAX_IDX as usize],
}

impl Default for Holds {
    fn default() -> Self {
        Self::new()
    }
}

impl Holds {
    /// Empty.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            rows: [const { [const { AtomicU32::new(0) }; 4] }; MAX_IDX as usize],
        }
    }

    /// Clears every row.
    pub fn clear(&self) {
        for r in &self.rows {
            for w in r {
                w.store(0, Ordering::Relaxed);
            }
        }
    }
}

/// Memory the bodies read and write (raw in the live bodies; a fake in the
/// tests).
pub trait Mem {
    /// One word.
    fn rd(&self, a: u32) -> u32;
    /// Writes one word.
    fn wr(&self, a: u32, v: u32);
}

/// Why a leader's step speed is not known ([`LEAD_NAMES`] order).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum LeadWhy {
    /// Known.
    Known,
    /// No leader index (or beyond the table).
    None,
    /// Not ahead of the follower in this pass of the same vector.
    NotAhead,
    /// Visited but not stepped through `0x73452c`.
    NotStepped,
    /// In a lane change at its R1 (bits 12 / 13): `[A+0x15c]` at R2 is not
    /// its travel (gate 929db5e C1).
    LaneChange,
    /// §36.45 `lower` (retired in §36.46, never given): its place in
    /// [`LEAD_NAMES`] is kept so the crossing counter's cells keep theirs.
    Retired,
    /// §36.45: its row is older than the previous sub-step (a wall).
    Stale,
    /// §36.46 [`RULE_PREDICT`]: predicted as a coarse link mover.
    PredLink,
    /// §36.46: predicted as a box mover (its travel on the follower's
    /// axis).
    PredBox,
    /// §36.46: a leader the helper will help: the bound.
    PredBound,
    /// §36.46: no row of this sub-step and the prediction refused (a wall;
    /// the reason is counted in [`C_PR_WALL`]).
    PredWall,
}

/// The `micro_step` line's cell of a leader reason (`None`: none).
#[must_use]
pub const fn lead_cell(why: LeadWhy) -> Option<usize> {
    match why {
        LeadWhy::Known => Some(C_LEAD_KNOWN),
        LeadWhy::None => Some(C_LEAD_NONE),
        LeadWhy::NotAhead => Some(C_LEAD_NOT_AHEAD),
        LeadWhy::NotStepped => Some(C_LEAD_NOT_STEPPED),
        LeadWhy::LaneChange => Some(C_LEAD_LANE),
        LeadWhy::Retired => None,
        LeadWhy::Stale => Some(C_LEAD_STALE),
        // §36.46: counted by kind and reason in the predict cells.
        LeadWhy::PredLink | LeadWhy::PredBox | LeadWhy::PredBound | LeadWhy::PredWall => None,
    }
}

/// §36.46: the leader's motion for a helped follower ([`Micro::motion`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Motion {
    /// The leader's travel after `j` small steps (`path[0] = 0`).
    pub path: [f32; MAX_K as usize],
    /// Why.
    pub why: LeadWhy,
    /// The leader's own small-step record was used.
    pub rec: bool,
    /// [`RULE_PREDICT`]: what the prediction gave, when it was tried.
    pub pred: Option<Result<predict::Prediction, predict::Wall>>,
    /// §36.50: a changing leader's frame `ds` ([`RULE_LANELEAD`]) gave the
    /// motion.
    pub lanelead: bool,
}

/// A saved hold (SPEC_MICRO_START §5.3): `Some(bit 2 ? Some(+0x174) :
/// None)` when the car's previous step was helped, else `None`.
pub type Saved = Option<Option<f32>>;

/// The whole state (the live one is [`live_state`]).
pub struct Micro<'a> {
    /// The words the stubs read.
    pub state: &'a MicroState,
    /// Per-car leader rows.
    pub track: &'a Track,
    /// Per-car holds.
    pub holds: &'a Holds,
    /// Cells.
    pub cells: &'a MicroCells,
    /// Totals.
    pub stats: &'a MicroStats,
    /// §36.50: the history rows, cells and totals.
    pub hist: &'a history::History,
    /// §36.52: the red marks of the walk's stop query ([`RULE_REDLINE`]).
    pub red: &'a redline::RedMarks,
    /// §36.56: the walk's B\* records ([`RULE_UNBLOCK`]).
    pub ub: &'a unblock::Walk,
}

impl Micro<'_> {
    /// Clears everything and sets the mode of `cfg`.
    pub fn arm(&self, cfg: &MicroConfig) {
        self.disarm();
        self.track.clear();
        self.holds.clear();
        self.cells.reset();
        self.stats.reset();
        self.hist.clear();
        self.red.clear();
        self.ub.arm(cfg.rules & RULE_UNBLOCK != 0);
        self.state
            .history
            .store(u32::from(cfg.history), Ordering::Relaxed);
        self.state
            .target
            .store(cfg.target.to_bits(), Ordering::Relaxed);
        self.state
            .horizon
            .store(u32::from(cfg.horizon), Ordering::Relaxed);
        self.state.start.store(cfg.start.word(), Ordering::Relaxed);
        self.state
            .rules
            .store(cfg.rules & RULES_KNOWN, Ordering::Relaxed);
        let m = match cfg.mode {
            MicroMode::Off => MODE_OFF,
            MicroMode::Count => MODE_COUNT,
            MicroMode::On => MODE_ON,
        };
        self.state.mode.store(m, Ordering::Release);
    }

    /// Every stub passes through from now on.
    pub fn disarm(&self) {
        self.state.mode.store(MODE_OFF, Ordering::Release);
        self.state.slot_write.store(0, Ordering::Relaxed);
        self.state.last_agent.store(0, Ordering::Relaxed);
        self.state.helped_agent.store(0, Ordering::Relaxed);
        self.state.hist_agent.store(0, Ordering::Relaxed);
        self.ub.disarm();
    }

    /// After a frame: the cells folded (§36.50: and the history's, when
    /// on).
    pub fn fold(&self) {
        // §36.56: the walk's counters join the frame's cells.
        for (i, v) in self.ub.take().into_iter().enumerate() {
            if v != 0 {
                self.cells.add(C_UB_W + i, v);
            }
        }
        let c = self.cells.take();
        self.stats.fold(&c);
        if self.state.history.load(Ordering::Relaxed) != 0 {
            self.hist.fold();
        }
    }

    /// `v_final` that R2 will write for `agent` (the delay instrument's
    /// view of a helped car's real result), if any.
    #[must_use]
    pub fn final_for(&self, agent: u32) -> Option<u32> {
        let s = self.state;
        (agent != 0
            && s.slot_write.load(Ordering::Relaxed) != 0
            && s.last_agent.load(Ordering::Relaxed) == agent)
            .then(|| s.slot_vfinal.load(Ordering::Relaxed))
    }

    /// Records the car of this R1 call: its row (entry, leg, `v̄` and `ds`
    /// unknown, the generation `stamp`, its lane and source lane, its
    /// lane-change bits, no travel record) and the "last car" R2 matches.
    /// Returns its `transIdx` (`None`: a bad entry or beyond the table)
    /// and whether its row of the previous sub-step (`stamp − 1`) had the
    /// lane-change bits (§36.49: the change began before this sub-step).
    fn record(
        &self,
        m: &impl Mem,
        agent: u32,
        entry: u32,
        flags: u32,
        stamp: u32,
    ) -> (Option<u32>, bool) {
        let s = self.state;
        s.slot_write.store(0, Ordering::Relaxed);
        s.last_agent.store(agent, Ordering::Relaxed);
        s.last_ti.store(MAX_IDX, Ordering::Relaxed);
        s.helped_agent.store(0, Ordering::Relaxed);
        s.helped_lead.store(0, Ordering::Relaxed);
        if !crate::delay_count::plausible(entry) {
            return (None, false);
        }
        let ti = m.rd(entry.wrapping_add(f::TI));
        let Some(row) = self.track.rows.get(ti as usize).filter(|_| ti < MAX_IDX) else {
            return (None, false);
        };
        let prev_lc = row[T_ENTRY].load(Ordering::Relaxed) != 0
            && row[T_GEN].load(Ordering::Relaxed) == stamp.wrapping_sub(1)
            && lane_lc(row[T_LANE].load(Ordering::Relaxed)) != 0;
        row[T_ENTRY].store(entry, Ordering::Relaxed);
        row[T_LEG].store(leg_of(m, agent), Ordering::Relaxed);
        row[T_VBAR].store(VBAR_NONE, Ordering::Relaxed);
        row[T_DS].store(VBAR_NONE, Ordering::Relaxed);
        row[T_GEN].store(stamp, Ordering::Relaxed);
        row[T_LANE].store(
            lane_of(m, agent)
                | src_lane_of(m, agent) << LANE_SRC_SHIFT
                | ((flags & f::LANE_CHANGE) >> 12) << LANE_LC_SHIFT,
            Ordering::Relaxed,
        );
        s.last_ti.store(ti, Ordering::Relaxed);
        (Some(ti), prev_lc)
    }

    /// §36.45: the helper ran for the car of row `ti` (category `cat`,
    /// leader reason `lead`): its row says "helped" (for the leader-gap
    /// probe) and the crossing counter of this per-car body sees `agent`.
    fn mark_helped(&self, ti: u32, agent: u32, cat: usize, lead: Option<LeadWhy>) {
        if let Some(row) = self.track.rows.get(ti as usize) {
            let w = &row[T_LANE];
            w.store(w.load(Ordering::Relaxed) | LANE_HELPED, Ordering::Relaxed);
        }
        let s = self.state;
        s.helped_cat.store(cat as u32, Ordering::Relaxed);
        s.helped_lead
            .store(lead.map_or(0, |l| l as u32 + 1), Ordering::Relaxed);
        s.helped_agent.store(agent, Ordering::Relaxed);
    }

    /// §36.45: the category of the car of this per-car body (`agent`, the
    /// crossing counter's `esi`) in this step (0: not helped) and its
    /// leader reason ([`LEAD_NAMES`] index) when helped and leader-bound.
    #[must_use]
    pub fn help_of(&self, agent: u32) -> (usize, Option<usize>) {
        let s = self.state;
        if agent == 0 || s.helped_agent.load(Ordering::Relaxed) != agent {
            return (0, None);
        }
        let cat = (s.helped_cat.load(Ordering::Relaxed) as usize).min(HELP_CATS - 1);
        let l = s.helped_lead.load(Ordering::Relaxed) as usize;
        (cat, (l != 0).then(|| (l - 1).min(LEADS - 1)))
    }

    /// §36.45: the car of `transIdx` `ti` was helped in its last speed
    /// update ([`LANE_HELPED`]).
    #[must_use]
    pub fn helped_at(&self, ti: u32) -> bool {
        self.track
            .rows
            .get(ti as usize)
            .filter(|_| ti < MAX_IDX)
            .is_some_and(|r| r[T_LANE].load(Ordering::Relaxed) & LANE_HELPED != 0)
    }

    /// The leader's step speed for the follower `agent` at `entry`
    /// (SPEC_MICRO_STEP §4): known only when the leader's row was written
    /// earlier in this pass of the same vector (same leg, a lower entry
    /// address on the 20-byte grid, at most [`MAX_AHEAD`] entries ahead),
    /// the leader was not in a lane change at its R1 (bits 12 / 13: R2's
    /// `[A+0x15c]` is then not its travel, gate 929db5e C1), and its R2 ran.
    pub fn leader_vbar(&self, m: &impl Mem, agent: u32, entry: u32) -> (f32, LeadWhy) {
        let l = m.rd(agent.wrapping_add(f::LEADER));
        let Some(row) = self.track.rows.get(l as usize).filter(|_| l < MAX_IDX) else {
            return (0.0, LeadWhy::None);
        };
        let le = row[T_ENTRY].load(Ordering::Relaxed);
        let d = entry.wrapping_sub(le);
        if le == 0
            || le >= entry
            || row[T_LEG].load(Ordering::Relaxed) != leg_of(m, agent)
            || !d.is_multiple_of(20)
            || d / 20 > MAX_AHEAD
        {
            return (0.0, LeadWhy::NotAhead);
        }
        if lane_lc(row[T_LANE].load(Ordering::Relaxed)) != 0 {
            return (0.0, LeadWhy::LaneChange);
        }
        let vb = row[T_VBAR].load(Ordering::Relaxed);
        if vb == VBAR_NONE {
            return (0.0, LeadWhy::NotStepped);
        }
        let v = f32::from_bits(vb);
        if v.is_finite() && v >= 0.0 {
            (v, LeadWhy::Known)
        } else {
            (0.0, LeadWhy::NotStepped)
        }
    }

    /// §36.45: the leader's travel at the end of each small step of this
    /// step for the moving follower `agent` at `entry` in the sub-step of
    /// generation `stamp` (`path[j]` = after `j` small steps of `h / k`), why,
    /// and whether it is the leader's own record. With [`RULE_GEN`] a row
    /// counts only when written in this sub-step (its R1 ran; its R2 too:
    /// else `not stepped`): the leader's record ([`RULE_PATH`], same `k`)
    /// or `j·h'·v̄`; a row from the previous sub-step (the leader not
    /// stepped yet in this pass) is a wall (`not stepped`), an older row
    /// too (`stale`). A leader in another vector counts only with
    /// [`RULE_OTHER`]. Without [`RULE_GEN`]: [`Self::leader_vbar`] (today's
    /// rule).
    #[allow(clippy::too_many_arguments)]
    pub fn leader_motion(
        &self,
        m: &impl Mem,
        veh: u32,
        agent: u32,
        entry: u32,
        stamp: u32,
        k: u32,
        h: f32,
    ) -> ([f32; MAX_K as usize], LeadWhy, bool) {
        let x = self.motion(m, veh, agent, entry, stamp, k, h);
        (x.path, x.why, x.rec)
    }

    /// [`Self::leader_motion`] with the prediction's detail. §36.46: with
    /// [`RULE_PREDICT`], a leader with no row of this sub-step (a row of an
    /// earlier sub-step, or none: a box car, a car stepped later in the
    /// pass) is predicted from its agent ([`predict::predict`]) instead of
    /// being a wall; a row of this sub-step without an R2 speed stays a
    /// wall (its C already ran: its fields are no longer A's).
    #[allow(clippy::too_many_arguments)]
    pub fn motion(
        &self,
        m: &impl Mem,
        veh: u32,
        agent: u32,
        entry: u32,
        stamp: u32,
        k: u32,
        h: f32,
    ) -> Motion {
        let rules = self.state.rules.load(Ordering::Relaxed);
        let k = k.clamp(1, MAX_K);
        let hp = h / k as f32;
        let zero = [0.0f32; MAX_K as usize];
        let lin = |v: f32| {
            let mut p = zero;
            for (j, d) in p.iter_mut().enumerate().take(k as usize).skip(1) {
                *d = (j as f32 * hp) * v;
            }
            p
        };
        let done = |path, why, rec| Motion {
            path,
            why,
            rec,
            pred: None,
            lanelead: false,
        };
        if rules & RULE_GEN == 0 {
            let (v, why) = self.leader_vbar(m, agent, entry);
            return done(lin(v), why, false);
        }
        let l = m.rd(agent.wrapping_add(f::LEADER));
        let row = self.track.rows.get(l as usize).filter(|_| l < MAX_IDX);
        let this_step = row.is_some_and(|r| {
            r[T_ENTRY].load(Ordering::Relaxed) != 0 && r[T_GEN].load(Ordering::Relaxed) == stamp
        });
        if rules & RULE_PREDICT != 0 && (l as i32) >= 0 && !this_step {
            let rd = |a: u32| m.rd(a);
            let pr = predict::predict_with(
                &rd,
                veh,
                agent,
                l,
                h,
                k,
                rules & RULE_BOXEXACT != 0,
                rules & RULE_ARRIVE != 0,
            );
            return match pr {
                Ok(x) => Motion {
                    // §36.54 `boxstep`: a box leader's whole predicted step
                    // from the second small step on.
                    path: if rules & RULE_BOXSTEP != 0 && matches!(x.kind, predict::Kind::Box) {
                        predict::early(x.travel, k)
                    } else {
                        x.path
                    },
                    why: match x.kind {
                        predict::Kind::Link => LeadWhy::PredLink,
                        predict::Kind::Box => LeadWhy::PredBox,
                        predict::Kind::Bound => LeadWhy::PredBound,
                    },
                    rec: false,
                    pred: Some(pr),
                    lanelead: false,
                },
                Err(_) => Motion {
                    path: zero,
                    why: LeadWhy::PredWall,
                    rec: false,
                    pred: Some(pr),
                    lanelead: false,
                },
            };
        }
        let Some(row) = row else {
            return done(zero, LeadWhy::None, false);
        };
        let le = row[T_ENTRY].load(Ordering::Relaxed);
        let d = entry.wrapping_sub(le);
        let same = le != 0
            && le < entry
            && row[T_LEG].load(Ordering::Relaxed) == leg_of(m, agent)
            && d.is_multiple_of(20)
            && d / 20 <= MAX_AHEAD;
        if le == 0 || !(same || rules & RULE_OTHER != 0) {
            return done(zero, LeadWhy::NotAhead, false);
        }
        let lw = row[T_LANE].load(Ordering::Relaxed);
        let rg = row[T_GEN].load(Ordering::Relaxed);
        let vb = row[T_VBAR].load(Ordering::Relaxed);
        let vbar = f32::from_bits(vb);
        let known = vb != VBAR_NONE && vbar.is_finite() && vbar >= 0.0;
        if lane_lc(lw) != 0 {
            // §36.49 `lanelead`: the frame `ds` of a leader stepped in this
            // sub-step is its real travel (Q18 §4c).
            if rules & RULE_LANELEAD == 0 || rg != stamp || !known {
                return done(zero, LeadWhy::LaneChange, false);
            }
            let Some(ds) = frame_ds(row, h, vbar) else {
                self.cells.bump(C_LN_DS_BAD);
                return done(zero, LeadWhy::LaneChange, false);
            };
            self.cells.bump(C_LN_LEAD);
            let via = |path, rec| Motion {
                lanelead: true,
                ..done(path, LeadWhy::Known, rec)
            };
            let karr = (lw >> LANE_K_SHIFT) & 0xFF;
            if rules & RULE_PATH != 0 && karr == k && lw & LANE_CHORD != 0 {
                let mut p = zero;
                for (dst, w) in p[1..k as usize].iter_mut().zip(&row[T_PATH..]) {
                    let x = f32::from_bits(w.load(Ordering::Relaxed));
                    *dst = if x < ds { x } else { ds };
                }
                if p.iter().all(|x| x.is_finite() && *x >= 0.0) {
                    return via(p, true);
                }
                return done(zero, LeadWhy::LaneChange, false);
            }
            return via(predict::spread(ds, k), false);
        }
        if rg == stamp {
            if !known {
                return done(zero, LeadWhy::NotStepped, false);
            }
            let karr = (lw >> LANE_K_SHIFT) & 0xFF;
            if rules & RULE_PATH != 0 && karr == k {
                let mut p = zero;
                for (dst, w) in p[1..k as usize].iter_mut().zip(&row[T_PATH..]) {
                    *dst = f32::from_bits(w.load(Ordering::Relaxed));
                }
                if p.iter().all(|x| x.is_finite() && *x >= 0.0) {
                    return done(p, LeadWhy::Known, true);
                }
                return done(zero, LeadWhy::NotStepped, false);
            }
            return done(lin(vbar), LeadWhy::Known, false);
        }
        if rg == stamp.wrapping_sub(1) {
            return done(zero, LeadWhy::NotStepped, false);
        }
        done(zero, LeadWhy::Stale, false)
    }

    /// The saved hold of `agent` (`transIdx` `ti`, SPEC_MICRO_START §5.3):
    /// bit 2 and `+0x174` as the last small step of its previous step left
    /// them, if that step was helped (the trip clock is the value we
    /// left); otherwise `None`. A's fresh `+0x174` of this step is never
    /// used as the first small step's hold.
    #[must_use]
    pub fn saved_hold(&self, m: &impl Mem, agent: u32, ti: u32, rec: u32) -> Saved {
        let row = self.holds.rows.get(ti as usize)?;
        (row[H_AGENT].load(Ordering::Relaxed) == agent
            && row[H_TRIP].load(Ordering::Relaxed) == m.rd(rec.wrapping_add(f::REC_TRIP)))
        .then(|| {
            (row[H_BIT2].load(Ordering::Relaxed) != 0)
                .then(|| f32::from_bits(row[H_HOLD].load(Ordering::Relaxed)))
        })
    }

    /// The first small step's hold of a moving helped car: the saved one
    /// (counted fresh) or none.
    fn hold_for(
        &self,
        m: &impl Mem,
        agent: u32,
        ti: u32,
        rec: u32,
        sk: &mut impl Sink,
    ) -> Option<f32> {
        if let Some(h) = self.saved_hold(m, agent, ti, rec) {
            self.cells.bump(C_HOLD_FRESH);
            h
        } else {
            self.cells.bump(C_HOLD_NONE);
            sk.note(history::HN_HOLD_NONE);
            None
        }
    }

    fn store_hold(&self, ti: u32, agent: u32, hold: Option<f32>, trip: u32) {
        if let Some(row) = self.holds.rows.get(ti as usize) {
            row[H_AGENT].store(agent, Ordering::Relaxed);
            row[H_HOLD].store(hold.unwrap_or(0.0).to_bits(), Ordering::Relaxed);
            row[H_BIT2].store(u32::from(hold.is_some()), Ordering::Relaxed);
            row[H_TRIP].store(trip, Ordering::Relaxed);
        }
    }

    /// Writes the travel record `s(1..k-1)` of the car of row `ti` (its own
    /// small steps; SPEC_MICRO_START §3.1) and marks it `started` if so.
    /// §36.49: a car in its own lane change ([`RULE_LANE`]) records the
    /// lower bound of its link position ([`Own::lower`]) and marks the row
    /// [`LANE_CHORD`].
    fn write_path(
        &self,
        ti: u32,
        k: u32,
        trace: &[f32; MAX_K as usize],
        started: bool,
        own: Option<Own>,
    ) {
        let Some(row) = self.track.rows.get(ti as usize) else {
            return;
        };
        let k = k.clamp(1, MAX_K);
        for (w, t) in row[T_PATH..].iter().zip(&trace[..k as usize - 1]) {
            let x = own.map_or(*t, |o| o.lower(*t));
            w.store(x.to_bits(), Ordering::Relaxed);
        }
        let lw = row[T_LANE].load(Ordering::Relaxed)
            & !(0xFF << LANE_K_SHIFT | LANE_STARTED | LANE_CHORD);
        let st = if started { LANE_STARTED } else { 0 };
        let ch = if own.is_some() { LANE_CHORD } else { 0 };
        row[T_LANE].store(lw | k << LANE_K_SHIFT | st | ch, Ordering::Relaxed);
    }

    /// The leader's travel record for the standing follower `agent`
    /// (SPEC_MICRO_START §1.1, §3.1, §5.2): `s_L(0..k)` (index `k-1` is
    /// the last one the follower reads) and whether the leader was itself
    /// started in this step. The leader's row must be from this generation
    /// `stamp` (its R1 ran in this sub-step, so before the follower's), its
    /// R2 must have run, the leg and lane must be the follower's, the
    /// leader must not be in a lane change, and it must have moved. A
    /// leader with a record of its own small steps gives them; any other
    /// (a coarse mover) gives `S·m/k` with `S = h·v̄`.
    pub fn leader_path(
        &self,
        m: &impl Mem,
        agent: u32,
        stamp: u32,
        k: u32,
        h: f32,
    ) -> Result<([f32; MAX_K as usize], bool), StartWhy> {
        let l = m.rd(agent.wrapping_add(f::LEADER));
        let row = self
            .track
            .rows
            .get(l as usize)
            .filter(|_| l < MAX_IDX)
            .ok_or(StartWhy::NoLeader)?;
        let rg = row[T_GEN].load(Ordering::Relaxed);
        if rg == 0 || row[T_ENTRY].load(Ordering::Relaxed) == 0 {
            return Err(StartWhy::Missing);
        }
        if rg != stamp {
            return Err(StartWhy::Stale);
        }
        let lw = row[T_LANE].load(Ordering::Relaxed);
        let lc = lane_lc(lw) != 0;
        let lanelead = self.state.rules.load(Ordering::Relaxed) & RULE_LANELEAD != 0;
        if lc && !lanelead {
            return Err(StartWhy::LeaderLane);
        }
        let vb = row[T_VBAR].load(Ordering::Relaxed);
        let vbar = f32::from_bits(vb);
        if vb == VBAR_NONE || !(vbar.is_finite() && vbar >= 0.0) {
            return Err(StartWhy::NotStepped);
        }
        // §36.49 `lanelead`: a changing leader's real travel (the frame
        // `ds`, Q18 §4c), and the follower may be in its source lane.
        let ds = if lc {
            let Some(d) = frame_ds(row, h, vbar) else {
                self.cells.bump(C_LN_DS_BAD);
                return Err(StartWhy::LeaderLane);
            };
            Some(d)
        } else {
            None
        };
        let karr = (lw >> LANE_K_SHIFT) & 0xFF;
        let fl = lane_of(m, agent);
        let src = lc && (lw >> LANE_SRC_SHIFT) & 0xFF == fl;
        if row[T_LEG].load(Ordering::Relaxed) != leg_of(m, agent)
            || (lw & 0xFF != fl && !src)
            || (karr != 0 && karr != k)
        {
            return Err(StartWhy::Foreign);
        }
        let k = k.clamp(1, MAX_K) as usize;
        let mut p = [0.0f32; MAX_K as usize];
        if let Some(ds) = ds {
            if karr != 0 && lw & LANE_CHORD != 0 {
                for (d, w) in p[1..k].iter_mut().zip(&row[T_PATH..]) {
                    let x = f32::from_bits(w.load(Ordering::Relaxed));
                    *d = if x < ds { x } else { ds };
                }
            } else {
                p = predict::spread(ds, k as u32);
            }
            if !(ds > 0.0 || p[k - 1] > 0.0) {
                return Err(StartWhy::NoMove);
            }
            self.cells.bump(C_LN_LEAD_START);
            if lw & 0xFF != fl {
                self.cells.bump(C_LN_SRC);
            }
            return Ok((p, lw & LANE_STARTED != 0));
        }
        if karr != 0 {
            for (d, w) in p[1..k].iter_mut().zip(&row[T_PATH..]) {
                *d = f32::from_bits(w.load(Ordering::Relaxed));
            }
        } else {
            let big_s = h * vbar;
            for (j, d) in p.iter_mut().enumerate().take(k).skip(1) {
                *d = (big_s * j as f32) / k as f32;
            }
        }
        if !(vbar > 0.0 || p[k - 1] > 0.0) {
            return Err(StartWhy::NoMove);
        }
        Ok((p, lw & LANE_STARTED != 0))
    }

    /// §36.50: the leader row of `agent` has the lane-change bits (a
    /// standing start through [`RULE_LANELEAD`]).
    fn leader_changing(&self, m: &impl Mem, agent: u32) -> bool {
        let l = m.rd(agent.wrapping_add(f::LEADER));
        self.track
            .rows
            .get(l as usize)
            .filter(|_| l < MAX_IDX)
            .is_some_and(|r| lane_lc(r[T_LANE].load(Ordering::Relaxed)) != 0)
    }

    /// §36.49 [`RULE_WHY`]: the leader's travel per small step as far as
    /// its row of this sub-step tells it, without the lane, leg and
    /// lane-change tests (the frame `ds` when plausible, else `h·v̄`).
    fn relaxed_path(
        &self,
        m: &impl Mem,
        agent: u32,
        stamp: u32,
        k: u32,
        h: f32,
    ) -> Option<[f32; MAX_K as usize]> {
        let l = m.rd(agent.wrapping_add(f::LEADER));
        let row = self.track.rows.get(l as usize).filter(|_| l < MAX_IDX)?;
        if row[T_GEN].load(Ordering::Relaxed) != stamp || row[T_ENTRY].load(Ordering::Relaxed) == 0
        {
            return None;
        }
        let vbar = f32::from_bits(row[T_VBAR].load(Ordering::Relaxed));
        if row[T_VBAR].load(Ordering::Relaxed) == VBAR_NONE || !(vbar.is_finite() && vbar >= 0.0) {
            return None;
        }
        let s = frame_ds(row, h, vbar).unwrap_or(h * vbar);
        Some(predict::spread(s, k))
    }

    /// §36.49: the curve of a car in its own lane change for this step, if
    /// [`RULE_LANE`] may take it: the change began before this sub-step
    /// (`prev_lc` and `+0x198 > 0`: a change that starts in this sub-step's
    /// A leaves `+0x174` / `+0x1c0` as the source-lane leader's, Q18 §2a,
    /// §4a, and resets `+0x198`), the
    /// curve fields pass [`Chord::read`]'s checks, and the step cannot
    /// finish the change (the finishing step moves the whole arc `S`,
    /// ahead of the fine step's chord by up to the change's deficit).
    fn own_lane(&self, m: &impl Mem, veh: u32, agent: u32, rec: u32, prev_lc: bool) -> Option<Own> {
        if !prev_lc {
            self.cells.bump(C_LN_NEW);
            return None;
        }
        let Some(c) = Chord::read(m, agent) else {
            self.cells.bump(C_LN_BAD);
            return None;
        };
        // A change that finished in the previous C and a new one that
        // started in this sub-step also pass `prev_lc`; the new curve's
        // `+0x198` is 0 (`0x71f8d9`). A change still at its start (the car
        // has not moved since) is refused with it: conservative.
        if c.s0 <= 0.0 {
            // (`Chord::read` checked it finite and at or above 0.)
            self.cells.bump(C_LN_NEW);
            return None;
        }
        let rf = |a: u32| f32::from_bits(m.rd(a));
        let o = Own::new(
            c,
            rf(agent.wrapping_add(f::V)),
            rf(agent.wrapping_add(f::ACCEL)),
            rf(rec.wrapping_add(f::REC_VMAX)),
            rf(veh.wrapping_add(f::VEH_H)),
        );
        if o.may_finish {
            self.cells.bump(C_LN_FINISH);
            return None;
        }
        Some(o)
    }

    /// Reads one helped car's inputs.
    #[must_use]
    pub fn inputs(m: &impl Mem, veh: u32, agent: u32, rec: u32, bind: Bind, k: u32) -> Inputs {
        let a = |o: u32| f32::from_bits(m.rd(agent.wrapping_add(o)));
        Inputs {
            v: a(f::V),
            flags: m.rd(agent.wrapping_add(f::FLAGS)),
            gap: a(f::GAP),
            line: a(f::LINE),
            accel: a(f::ACCEL),
            decel: a(f::DECEL),
            inv_d: a(f::INV_D),
            len: a(f::LEN),
            g: f32::from_bits(m.rd(veh.wrapping_add(f::VEH_G))),
            vmax: f32::from_bits(m.rd(rec.wrapping_add(f::REC_VMAX))),
            h: f32::from_bits(m.rd(veh.wrapping_add(f::VEH_H))),
            wdist: a(f::WDIST),
            wspeed: a(f::WSPEED),
            stuck: a(f::STUCK),
            stood: a(f::STOOD),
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

    /// The R1 body (`0x733ada`, in place of `0x71db30(A, rec)`; `veh` =
    /// `ecx`, `entry` = `ebx` of pass C). `orig` runs the original speed
    /// update for this car. Returns `true` when the call is done (the
    /// helper's result written, or in `count` the original run here);
    /// `false`: the caller runs the original. The generation is
    /// [`MicroState::stamp`] (the host tests); the live body calls
    /// [`Self::r1_at`] with the sub-step serial.
    pub fn r1(
        &self,
        m: &impl Mem,
        orig: &impl Fn(),
        veh: u32,
        agent: u32,
        rec: u32,
        entry: u32,
    ) -> bool {
        let stamp = self.state.stamp.load(Ordering::Relaxed);
        self.r1_at(m, orig, veh, agent, rec, entry, stamp)
    }

    /// [`Self::r1`] in the sub-step of generation `stamp` (never 0).
    /// §36.50: with the history on, the body records its decision for the
    /// car ([`history::Acc`]) and [`Self::hist_step`] ORs it into the
    /// car's word; without it the body runs with the empty sink `()`, whose
    /// calls compile away (the added work is the one load and test of
    /// [`MicroState::history`]).
    #[allow(clippy::too_many_arguments)]
    pub fn r1_at(
        &self,
        m: &impl Mem,
        orig: &impl Fn(),
        veh: u32,
        agent: u32,
        rec: u32,
        entry: u32,
        stamp: u32,
    ) -> bool {
        let mode = self.state.mode.load(Ordering::Acquire);
        if mode == MODE_OFF {
            return false;
        }
        if self.state.history.load(Ordering::Relaxed) != 0 {
            let v_bits = m.rd(agent.wrapping_add(f::V));
            let flags = m.rd(agent.wrapping_add(f::FLAGS));
            let mut acc = history::Acc::default();
            let done = self.r1_core(m, orig, veh, agent, rec, entry, stamp, mode, &mut acc);
            self.hist_step(agent, v_bits, flags, &acc);
            return done;
        }
        self.r1_core(m, orig, veh, agent, rec, entry, stamp, mode, &mut ())
    }

    /// §36.59: [`Self::r1_at`] with the decision recorded in `acc` (the
    /// history's sink, which only records: §36.50), for the class-time
    /// count, which reads the helper's outcome and its reason from it.
    /// The same reads, writes and cells as [`Self::r1_at`]; with the
    /// history on, `acc` also goes into the car's word, as there.
    #[allow(clippy::too_many_arguments)]
    pub fn r1_acc(
        &self,
        m: &impl Mem,
        orig: &impl Fn(),
        veh: u32,
        agent: u32,
        rec: u32,
        entry: u32,
        stamp: u32,
        acc: &mut history::Acc,
    ) -> bool {
        let mode = self.state.mode.load(Ordering::Acquire);
        if mode == MODE_OFF {
            return false;
        }
        if self.state.history.load(Ordering::Relaxed) != 0 {
            let v_bits = m.rd(agent.wrapping_add(f::V));
            let flags = m.rd(agent.wrapping_add(f::FLAGS));
            let done = self.r1_core(m, orig, veh, agent, rec, entry, stamp, mode, acc);
            self.hist_step(agent, v_bits, flags, acc);
            return done;
        }
        self.r1_core(m, orig, veh, agent, rec, entry, stamp, mode, acc)
    }

    /// The body of [`Self::r1_at`]; `sk` receives the decision (§36.50).
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn r1_core<S: Sink>(
        &self,
        m: &impl Mem,
        orig: &impl Fn(),
        veh: u32,
        agent: u32,
        rec: u32,
        entry: u32,
        stamp: u32,
        mode: u32,
        sk: &mut S,
    ) -> bool {
        let c = self.cells;
        c.bump(C_SEEN);
        let flags = m.rd(agent.wrapping_add(f::FLAGS));
        let (ti, prev_lc) = self.record(m, agent, entry, flags, stamp);
        let v_bits = m.rd(agent.wrapping_add(f::V));
        let rules = self.state.rules.load(Ordering::Relaxed);
        // §36.57: rolled in its last step, and its line blocked again.
        let roll_again = rules & RULE_ROLLHOLD != 0 && self.roll_next(m, agent, ti, flags);
        if v_bits & 0x7FFF_FFFF == 0 && flags & (f::BIT_STOP | f::BIT_LEADER) == 5 {
            let start = self.state.start.load(Ordering::Relaxed);
            if start != START_OFF {
                return self.standing(m, veh, agent, rec, ti, flags, stamp, start, prev_lc, sk);
            }
            sk.reason(history::HN_R_START_OFF);
            return false;
        }
        let gap_bits = m.rd(agent.wrapping_add(f::GAP));
        let mut own = None;
        // §36.60 `arrive`: a moving stop-mode car bound to its arrival stop
        // (bit 18, which `select()` leaves to the game) is helped when it
        // passes the rule's own tests; any other goes on as without it.
        let arr = rules & RULE_ARRIVE != 0
            && arrive::arrival(flags, v_bits)
            && self.arrive_select(m, agent, flags, gap_bits);
        let bind = if arr {
            Bind::Arrive
        } else {
            match select(flags, v_bits, gap_bits) {
                Select::No => {
                    let done = rules & (RULE_FREE | RULE_FREECOUNT) != 0
                        && self.free_car(m, veh, agent, rec, ti, flags, v_bits, mode, rules);
                    if S::ON {
                        Self::hist_no(m, veh, agent, flags, v_bits, done, sk);
                    }
                    return done;
                }
                Select::NoBinding => {
                    c.bump(C_NO_BIND);
                    sk.bit(history::HB_NOBIND);
                    return false;
                }
                Select::LaneChange => {
                    // §36.49 `lane`: a change that began before this sub-step,
                    // with its chord as the car's own position.
                    let b = match select(flags & !f::LANE_CHANGE, v_bits, gap_bits) {
                        Select::Bind(b) if rules & RULE_LANE != 0 => b,
                        _ => {
                            c.bump(C_LANE_SKIP);
                            sk.bit(history::HB_OWN_LANE);
                            return false;
                        }
                    };
                    let Some(o) = self.own_lane(m, veh, agent, rec, prev_lc) else {
                        c.bump(C_LANE_SKIP);
                        sk.bit(history::HB_OWN_LANE);
                        return false;
                    };
                    own = Some(o);
                    b
                }
                Select::Bind(b) => b,
            }
        };
        // §36.56 `unblock`, before `noline` / `redline`: one probe of the
        // walk's records; a car whose B* flips in this step is helped with
        // the release, any other goes on as without the rule.
        let release = if bind == Bind::Line && rules & RULE_UNBLOCK != 0 {
            self.unblock_r1(m, veh, agent, rec, ti, stamp, mode, rules, own)
        } else {
            None
        };
        if release.is_some() {
            sk.note(history::HN_UNBLOCK);
        } else if bind == Bind::Line && rules & (RULE_NOLINE | RULE_REDLINE) != 0 {
            if rules & RULE_NOLINE != 0 {
                // Diagnostic: a line-bound car takes the game's coarse step.
                c.bump(C_LINE_SKIP);
                sk.bit(history::HB_EXCL);
                sk.note(history::HN_EX_NOLINE);
                return false;
            }
            // §36.52 `redline`: helped only at a red light of this
            // sub-step; any other block is left to the game's coarse step
            // (§36.57: with `rollhold`, helped with that rule instead).
            match self.red.red(agent, stamp) {
                redline::Red::Now => c.bump(C_RL_HELPED),
                _ if rules & RULE_ROLLHOLD != 0 => {}
                r => {
                    c.bump(if r == redline::Red::Older {
                        C_RL_LEFT_OLD
                    } else {
                        C_RL_LEFT
                    });
                    sk.bit(history::HB_EXCL);
                    sk.note(history::HN_EX_REDLINE);
                    return false;
                }
            }
        }
        let Some(ti) = ti else {
            c.bump(if arr {
                C_AR_NOT + arrive::Why::Bad as usize
            } else {
                C_BAD
            });
            return false;
        };
        if !arr {
            c.bump(C_SEL + bind as usize);
        }
        let h = f32::from_bits(m.rd(veh.wrapping_add(f::VEH_H)));
        let k = k_for(h, f32::from_bits(self.state.target.load(Ordering::Relaxed)));
        if k <= 1 {
            c.bump(if arr {
                C_AR_NOT + arrive::Why::K1 as usize
            } else {
                C_K1
            });
            sk.bit(history::HB_EXCL);
            sk.note(history::HN_EX_K1);
            return false;
        }
        if own.is_some() {
            c.bump(C_LN_OWN);
            sk.bit(history::HB_RULE_LANE);
        }
        let mut i = Self::inputs(m, veh, agent, rec, bind, k);
        i.envelope = self.state.horizon.load(Ordering::Relaxed) != 0;
        i.own = own;
        i.release = release;
        let mut lead = None;
        if bind == Bind::Leader {
            let mut lanelead = false;
            let why = if rules & RULE_GEN != 0 {
                // §36.45: the leader's motion of this pass (record, v̄,
                // lower bound or a wall).
                let x = self.motion(m, veh, agent, entry, stamp, k, h);
                if x.rec {
                    c.bump(C_LEAD_PATH);
                }
                match x.pred {
                    Some(Ok(p)) => {
                        c.bump(C_PR_KIND + p.kind as usize);
                        c.add(C_PR_TRAVEL, scaled(p.travel, 1000.0));
                        sk.note(history::HN_PRED_LINK << p.kind as u32);
                        if p.handover {
                            c.bump(C_PR_HANDOVER);
                            sk.note(history::HN_PRED_CLAMP);
                        }
                    }
                    Some(Err(w)) => c.bump(C_PR_WALL + w as usize),
                    None => {}
                }
                i.path = x.path;
                i.use_path = true;
                lanelead = x.lanelead;
                x.why
            } else {
                let (vb, why) = self.leader_vbar(m, agent, entry);
                i.vbar_l = vb;
                why
            };
            lead = Some(why);
            if let Some(cell) = lead_cell(why) {
                c.bump(cell);
            }
            sk.bit(history::lead_bit(why, lanelead));
            if i.line < f32::MAX && !i.envelope {
                sk.note(history::HN_LEAD_LINE);
            }
        } else {
            sk.bit(history::bind_bit(bind));
            if arr {
                sk.note(history::HN_ARRIVE);
            }
        }
        i.hold = self.hold_for(m, agent, ti, rec, sk);
        let mut o = run(&i);
        // §36.57 `rollhold`: a car with a stop line (its own binding, or a
        // blocked line in view of a leader-bound car).
        let rolled = rules & RULE_ROLLHOLD != 0
            && rollhold::line_d0(&i).is_some()
            && self.roll(
                &i,
                &mut o,
                release.is_some(),
                roll_again,
                rules,
                agent,
                stamp,
            );
        if rolled {
            sk.note(history::HN_ROLLHOLD);
        }
        if rules & RULE_REDLINE != 0 && bind == Bind::Leader && i.line < f32::MAX {
            // §36.52: a leader-bound helped car with a blocked line in view
            // (unchanged): did the line win a small step, red or not.
            let red = self.red.red(agent, stamp) == redline::Red::Now;
            c.bump(if red { C_RL_LEAD_RED } else { C_RL_LEAD_NOT });
            if o.line_won {
                c.bump(if red {
                    C_RL_LEAD_WIN_RED
                } else {
                    C_RL_LEAD_WIN_NOT
                });
            }
        }
        let x = if arr {
            arrive::handoff(h, &o)
        } else {
            handoff(h, &o)
        };
        c.bump(C_KIND + x.kind as usize);
        sk.bit(history::kind_bit(x.kind));
        if arr {
            self.arrive_count(&i, &o, &x);
        }
        if rolled && mode == MODE_ON {
            self.roll_mark(ti, agent);
        }
        if release.is_some() {
            c.bump(C_UB_RELEASED);
            if o.rel_won {
                c.bump(C_UB_FOLLOW);
            }
            if mode == MODE_ON {
                self.ub.released(agent, stamp);
            }
        }
        c.add(C_PIECES, o.pieces);
        if o.any_free {
            c.bump(C_ANY_FREE);
        }
        if o.ended & 1 != 0 {
            c.bump(C_END);
        }
        let trip = rec.wrapping_add(f::REC_TRIP);
        let record = self.state.start.load(Ordering::Relaxed) != START_OFF
            || (rules & RULE_PATH != 0 && mode == MODE_ON);
        if record && x.kind != Kind::GameSnaps {
            self.write_path(ti, k, &o.trace, false, own);
        }
        if mode == MODE_COUNT {
            orig();
            let fl = m.rd(agent.wrapping_add(f::FLAGS));
            let vg = f32::from_bits(crate::delay_count::snapped(
                fl,
                m.rd(agent.wrapping_add(f::V)),
            ));
            let (vh, sh) = if x.kind == Kind::GameSnaps {
                (0.0, 0.0)
            } else {
                (o.v, o.s)
            };
            self.diff(vh - vg, sh - h * vg);
            self.store_hold(ti, agent, o.hold, m.rd(trip));
            self.mark_helped(ti, agent, 1 + x.kind as usize, lead);
            return true;
        }
        let t1 = f32::from_bits(m.rd(trip)) + h;
        m.wr(trip, t1.to_bits());
        m.wr(agent.wrapping_add(f::STUCK), x.stuck.to_bits());
        m.wr(agent.wrapping_add(f::STOOD), x.stood.to_bits());
        let fl = if x.clear_bit0 {
            flags & !f::BIT_STOP
        } else {
            flags
        };
        if rules & RULE_FLAGS != 0
            && bind == Bind::Leader
            && matches!(x.kind, Kind::Moving | Kind::Released | Kind::Stopped)
        {
            // §36.45 B.3: the hold state the last small step leaves (the
            // deferred wait bit, the game's snap and the stuck line keep
            // A's, which their hand-off relies on).
            if let Some((fl2, gap, free)) = handoff_hold(fl, &o) {
                m.wr(agent.wrapping_add(f::FLAGS), fl2);
                m.wr(agent.wrapping_add(f::GAP), gap.to_bits());
                if free {
                    m.wr(agent.wrapping_add(f::LEADER), u32::MAX);
                }
                c.bump(C_FLAGS);
            } else if fl != flags {
                m.wr(agent.wrapping_add(f::FLAGS), fl);
            }
        } else if fl != flags {
            m.wr(agent.wrapping_add(f::FLAGS), fl);
        }
        m.wr(agent.wrapping_add(f::V), x.v_move.to_bits());
        if let Some(vf) = x.v_final {
            self.state
                .slot_vfinal
                .store(vf.to_bits(), Ordering::Relaxed);
            self.state.slot_write.store(1, Ordering::Release);
        }
        self.store_hold(ti, agent, o.hold, t1.to_bits());
        self.mark_helped(ti, agent, 1 + x.kind as usize, lead);
        true
    }

    /// §36.57: the rule `rollhold` for a helped car with a stop line whose
    /// small steps gave `o`: counted; `o` replaced by the rolled outcome
    /// and `true` when the rule applies.
    #[allow(clippy::too_many_arguments)]
    fn roll(
        &self,
        i: &Inputs,
        o: &mut Outcome,
        released: bool,
        again: bool,
        rules: u32,
        agent: u32,
        stamp: u32,
    ) -> bool {
        let c = self.cells;
        c.bump(C_RH_SEEN);
        let why = if released {
            Err(rollhold::Why::Released)
        } else if again {
            *o = rollhold::exact_stop(i, o);
            Err(rollhold::Why::Again)
        } else if rules & RULE_REDLINE != 0 && self.red.red(agent, stamp) == redline::Red::Now {
            Err(rollhold::Why::Red)
        } else {
            rollhold::apply(i, o)
        };
        match why {
            Ok(r) => {
                *o = r;
                c.bump(C_RH_ROLLED);
                c.add(C_RH_VSUM, scaled(r.v, 100.0));
                c.add(C_RH_DSUM, scaled(rollhold::d_end(i, &r), 1000.0));
                true
            }
            Err(w) => {
                c.bump(C_RH_NOT + w as usize);
                false
            }
        }
    }

    /// §36.57: the car of row `ti` was rolled in this step (its next R1
    /// counts whether the line is blocked again).
    fn roll_mark(&self, ti: u32, agent: u32) {
        if let Some(row) = self.track.rows.get(ti as usize) {
            row[T_ROLL].store(agent, Ordering::Relaxed);
        }
    }

    /// §36.57: at the R1 after a rolled step: the line blocked again (bit
    /// 4, or `+0x188` set by this sub-step's walk) or the block gone; the
    /// mark cleared (also when another agent holds the row now). `true`:
    /// blocked again (the car is not rolled twice in a row).
    fn roll_next(&self, m: &impl Mem, agent: u32, ti: Option<u32>, flags: u32) -> bool {
        let Some(row) = ti.and_then(|t| self.track.rows.get(t as usize)) else {
            return false;
        };
        let w = row[T_ROLL].load(Ordering::Relaxed);
        if w == 0 {
            return false;
        }
        row[T_ROLL].store(0, Ordering::Relaxed);
        if w != agent {
            return false;
        }
        let line = f32::from_bits(m.rd(agent.wrapping_add(f::LINE)));
        let again = flags & f::BIT_LINE != 0 || line < f32::MAX;
        self.cells.bump(if again { C_RH_AGAIN } else { C_RH_GONE });
        again
    }

    /// §36.56: the rule `unblock` for a line-bound car at R1: the record's
    /// probe, the plan and its counts. `Some`: release it.
    #[allow(clippy::too_many_arguments)]
    fn unblock_r1(
        &self,
        m: &impl Mem,
        veh: u32,
        agent: u32,
        rec: u32,
        ti: Option<u32>,
        stamp: u32,
        mode: u32,
        rules: u32,
        own: Option<Own>,
    ) -> Option<Release> {
        let c = self.cells;
        let Some(r) = self.ub.find(agent, stamp) else {
            c.bump(C_UB_NOREC);
            return None;
        };
        c.bump(C_UB_REC);
        let h = f32::from_bits(m.rd(veh.wrapping_add(f::VEH_H)));
        let k = k_for(h, f32::from_bits(self.state.target.load(Ordering::Relaxed)));
        if ti.is_none() || k <= 1 {
            c.bump(C_UB_GUARD + unblock::Guard::NoRow as usize);
            return None;
        }
        let mut i = Self::inputs(m, veh, agent, rec, Bind::Line, k);
        i.envelope = self.state.horizon.load(Ordering::Relaxed) != 0;
        i.own = own;
        match self.unblock_plan(m, veh, &r, stamp, &i, mode, rules) {
            unblock::Plan::Release(rel, kind) => {
                c.bump(C_UB_FLIP + kind as usize);
                c.bump(C_UB_AT + (rel.from + 1).saturating_sub(2) as usize);
                if rel.path.iter().all(|x| *x == 0.0) {
                    c.bump(C_UB_BWALL);
                }
                Some(rel)
            }
            unblock::Plan::NoFlip(n) => {
                c.bump(C_UB_NOFLIP + n as usize);
                None
            }
            unblock::Plan::Beyond(kind) => {
                c.bump(C_UB_FLIP + kind as usize);
                c.bump(C_UB_BEYOND);
                None
            }
            unblock::Plan::Guard(g) => {
                c.bump(C_UB_GUARD + g as usize);
                None
            }
        }
    }

    /// The standing follower of R1 (`v == ±0`, bits 0 and 2; the start
    /// mode not off; SPEC_MICRO_START §1–§2, §5.2). Returns `true` when the
    /// car was started and the hand-off written (`on`); `false`: the game
    /// runs the original (not started, or `count`). §36.49: its own lane
    /// change with [`RULE_LANE`], a leader with no row of this sub-step
    /// with [`RULE_STARTPRED`], the recount of [`RULE_WHY`].
    #[allow(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        clippy::neg_cmp_op_on_partial_ord
    )] // NaN: not started
    fn standing<S: Sink>(
        &self,
        m: &impl Mem,
        veh: u32,
        agent: u32,
        rec: u32,
        ti: Option<u32>,
        flags: u32,
        stamp: u32,
        start: u32,
        prev_lc: bool,
        sk: &mut S,
    ) -> bool {
        let c = self.cells;
        c.bump(C_ST_SEEN);
        let rules = self.state.rules.load(Ordering::Relaxed);
        // Not started: the cell, and the reason for the history (§36.50).
        let why = |w: StartWhy, sk: &mut S| {
            c.bump(C_ST_WHY + w as usize);
            sk.reason(history::reason_of(w));
            false
        };
        let h = f32::from_bits(m.rd(veh.wrapping_add(f::VEH_H)));
        let k = k_for(h, f32::from_bits(self.state.target.load(Ordering::Relaxed)));
        // The small steps from rest on a leader's travel (and the car's own
        // curve): `Some(outcome)` when it would start.
        let try_start = |path: [f32; MAX_K as usize], own: Option<Own>, ti: u32| {
            let mut i = Self::inputs(m, veh, agent, rec, Bind::Leader, k);
            i.use_path = true;
            i.path = path;
            i.own = own;
            // The gap it last stood at: the saved hold, else A's g0 (§1.2).
            i.hold = Some(match self.saved_hold(m, agent, ti, rec) {
                Some(Some(g)) => g,
                _ => i.gap,
            });
            run(&i)
        };
        let line = f32::from_bits(m.rd(agent.wrapping_add(f::LINE)));
        let ex = start_exclusion(flags).or_else(|| (line < f32::MAX).then_some(1));
        // §36.49: the own lane change is the last group; only it.
        let lane_only = ex == Some(START_EXCL - 1);
        if let Some(e) = ex
            && !(lane_only && rules & RULE_LANE != 0)
        {
            c.bump(C_ST_EXCL + e);
            if lane_only
                && rules & RULE_WHY != 0
                && k > 1
                && let Some(ti) = ti
                && let Ok((p, _)) = self.leader_path(m, agent, stamp, k, h)
            {
                c.bump(C_WHY_RUN);
                if try_start(p, None, ti).first_move != 0 {
                    c.bump(C_WHY);
                }
            }
            sk.reason(if lane_only {
                history::HN_R_OWN_LANE
            } else {
                history::HN_R_OTHER
            });
            return false;
        }
        let stuck = f32::from_bits(m.rd(agent.wrapping_add(f::STUCK)));
        if !(stuck > h) {
            return why(StartWhy::Stuck, sk);
        }
        if k <= 1 {
            return why(StartWhy::K1, sk);
        }
        let Some(ti) = ti else {
            return why(StartWhy::Bad, sk);
        };
        let own = if lane_only {
            let Some(o) = self.own_lane(m, veh, agent, rec, prev_lc) else {
                c.bump(C_ST_EXCL + START_EXCL - 1);
                sk.reason(history::HN_R_OWN_LANE);
                return false;
            };
            c.bump(C_LN_OWN_START);
            Some(o)
        } else {
            None
        };
        let (path, chain, predicted) = match self.leader_path(m, agent, stamp, k, h) {
            Ok((p, ch)) => (p, ch, false),
            Err(w) => {
                let l = m.rd(agent.wrapping_add(f::LEADER));
                let stale = matches!(w, StartWhy::Stale | StartWhy::Missing) && (l as i32) >= 0;
                // §36.49 `startpredict`: a leader not stepped yet in this
                // pass (or a box car) is predicted from its agent.
                let pred = (stale && rules & (RULE_STARTPRED | RULE_WHY) != 0).then(|| {
                    let rd = |a: u32| m.rd(a);
                    predict::predict_with(
                        &rd,
                        veh,
                        agent,
                        l,
                        h,
                        k,
                        rules & RULE_BOXEXACT != 0,
                        rules & RULE_ARRIVE != 0,
                    )
                });
                let mut taken = None;
                match pred {
                    Some(Ok(pr)) if rules & RULE_STARTPRED != 0 => {
                        c.bump(C_SP_KIND + pr.kind as usize);
                        if pr.travel > 0.0 {
                            taken = Some(pr.path);
                        }
                    }
                    Some(Err(_)) if rules & RULE_STARTPRED != 0 => c.bump(C_SP_WALL),
                    _ => {}
                }
                match taken {
                    Some(p) => (p, false, true),
                    None => {
                        if rules & RULE_WHY != 0 {
                            self.why_count(
                                m, veh, agent, ti, stamp, k, h, w, pred, own, &try_start,
                            );
                        }
                        // `startpredict` predicted a leader that does not
                        // move: "leader did not move"; otherwise the old
                        // cell (`why` alone changes no cell's meaning).
                        let no_move =
                            stale && rules & RULE_STARTPRED != 0 && pred.is_some_and(|x| x.is_ok());
                        return why(if no_move { StartWhy::NoMove } else { w }, sk);
                    }
                }
            }
        };
        let o = try_start(path, own, ti);
        if o.first_move == 0 {
            return why(
                if o.tie {
                    StartWhy::Tie
                } else {
                    StartWhy::Little
                },
                sk,
            );
        }
        let x = handoff(h, &o);
        if x.kind == Kind::GameSnaps {
            return why(StartWhy::Snap, sk);
        }
        c.bump(C_ST_PIECE + (o.first_move.min(MAX_K) - 1) as usize);
        if chain {
            c.bump(C_ST_CHAIN);
        }
        c.add(C_ST_TRAVEL, scaled(o.s, 1000.0));
        c.bump(C_ST_TRAVEL_BIN + bin_of(o.s, &ST_EDGES));
        self.write_path(ti, k, &o.trace, true, own);
        self.mark_helped(ti, agent, CAT_STARTED, Some(LeadWhy::Known));
        if start != START_ON || self.state.mode.load(Ordering::Relaxed) != MODE_ON {
            // Count: the game keeps the car standing (v' = 0): that is its
            // step speed for the car behind, which reads the counted record.
            if let Some(row) = self.track.rows.get(ti as usize) {
                row[T_VBAR].store(0, Ordering::Relaxed);
            }
            sk.reason(history::HN_R_START_OFF);
            return false;
        }
        // §36.50: started; through which rule, if any.
        sk.started();
        sk.bit(history::HB_START);
        if own.is_some() {
            sk.bit(history::HB_RULE_LANE);
        }
        if predicted {
            sk.bit(history::HB_RULE_STARTPRED);
        } else if S::ON && self.leader_changing(m, agent) {
            sk.bit(history::HB_RULE_LANELEAD);
        }
        // The hand-off (SPEC_MICRO_START §2): the last small step's state.
        let trip = rec.wrapping_add(f::REC_TRIP);
        let t1 = f32::from_bits(m.rd(trip)) + h;
        m.wr(trip, t1.to_bits());
        m.wr(agent.wrapping_add(f::STUCK), x.stuck.to_bits());
        m.wr(agent.wrapping_add(f::STOOD), x.stood.to_bits());
        let fl = (flags & !(f::BIT_STOP | f::BIT_LEADER))
            | if o.bound { f::BIT_STOP } else { 0 }
            | if o.hold.is_some() { f::BIT_LEADER } else { 0 };
        m.wr(agent.wrapping_add(f::FLAGS), fl);
        m.wr(agent.wrapping_add(f::GAP), o.gap174.to_bits());
        if o.hold.is_none() {
            // A free last small step: the free branch leaves `+0x1c0 = -1`.
            m.wr(agent.wrapping_add(f::LEADER), u32::MAX);
        }
        m.wr(agent.wrapping_add(f::V), x.v_move.to_bits());
        if let Some(vf) = x.v_final {
            self.state
                .slot_vfinal
                .store(vf.to_bits(), Ordering::Relaxed);
            self.state.slot_write.store(1, Ordering::Release);
        }
        self.store_hold(ti, agent, o.hold, t1.to_bits());
        true
    }

    /// §36.49 [`RULE_WHY`] (count only): for a standing follower refused
    /// by `w`, whether it would really have started on what is known of
    /// its leader, and for `leader not stepped` whether that leader waits
    /// at its line (bits 5–7: it does not move in this sub-step).
    #[allow(clippy::too_many_arguments)]
    fn why_count(
        &self,
        m: &impl Mem,
        veh: u32,
        agent: u32,
        ti: u32,
        stamp: u32,
        k: u32,
        h: f32,
        w: StartWhy,
        pred: Option<Result<predict::Prediction, predict::Wall>>,
        own: Option<Own>,
        try_start: &impl Fn([f32; MAX_K as usize], Option<Own>, u32) -> Outcome,
    ) {
        let c = self.cells;
        let idx = match w {
            StartWhy::LeaderLane => 1,
            StartWhy::Foreign => 2,
            StartWhy::Stale | StartWhy::Missing => 3,
            StartWhy::NotStepped => {
                let l = m.rd(agent.wrapping_add(f::LEADER));
                let rd = |a: u32| m.rd(a);
                let waiting = crate::lookahead::find_agent(&rd, veh, l)
                    .ok()
                    .filter(|la| crate::delay_count::plausible(*la))
                    .is_some_and(|la| m.rd(la.wrapping_add(f::FLAGS)) & (7 << 5) != 0);
                c.bump(if waiting {
                    C_WHY_NS_WAIT
                } else {
                    C_WHY_NS_OTHER
                });
                return;
            }
            _ => return,
        };
        let path = if idx == 3 {
            pred.and_then(Result::ok).map(|p| p.path)
        } else {
            self.relaxed_path(m, agent, stamp, k, h)
        };
        if let Some(p) = path {
            c.bump(C_WHY_RUN + idx);
            if try_start(p, own, ti).first_move != 0 {
                c.bump(C_WHY + idx);
            }
        }
    }

    /// §36.49 [`RULE_FREE`] / [`RULE_FREECOUNT`]: a car free at the start
    /// of the step. Taken when `v > 0`, bits 0 / 2 / 4, the mask and the
    /// lane-change bits clear, `+0x188` = `FLT_MAX`, A's target and brake
    /// are the free branch's from the fields the small steps read (else
    /// refused: they would not be the fine step's), and the envelope of
    /// the free run is at or below `+0x164`. Counts both sets (envelope at
    /// or below / above `+0x164`) and their travel and speed against the
    /// game's; with [`RULE_FREE`] in `on` the free small steps go to the
    /// game as a released car's hand-off. `true`: the hand-off is written.
    #[allow(clippy::too_many_arguments, clippy::neg_cmp_op_on_partial_ord)] // NaN: not taken
    fn free_car(
        &self,
        m: &impl Mem,
        veh: u32,
        agent: u32,
        rec: u32,
        ti: Option<u32>,
        flags: u32,
        v_bits: u32,
        mode: u32,
        rules: u32,
    ) -> bool {
        let c = self.cells;
        let v = f32::from_bits(v_bits);
        if !(crate::delay_count::positive(v_bits) && v.is_finite())
            || flags & (f::BIT_STOP | f::BIT_LEADER | f::BIT_LINE | f::SEL_MASK | f::LANE_CHANGE)
                != 0
        {
            return false;
        }
        let refuse = || {
            c.bump(C_FR_REFUSED);
            false
        };
        let h = f32::from_bits(m.rd(veh.wrapping_add(f::VEH_H)));
        let k = k_for(h, f32::from_bits(self.state.target.load(Ordering::Relaxed)));
        let Some(ti) = ti.filter(|_| k > 1) else {
            return refuse();
        };
        if m.rd(agent.wrapping_add(f::LINE)) != f32::MAX.to_bits() {
            return refuse();
        }
        let mut i = Self::inputs(m, veh, agent, rec, Bind::Block, k);
        i.free = true;
        let rf = |o: u32| f32::from_bits(m.rd(agent.wrapping_add(o)));
        let (tgt_a, b_a) = (rf(predict::p::TGT), rf(predict::p::BRAKE));
        let (tgt_e, b_e) = free_target(&i, v, h);
        if !(near(tgt_a, tgt_e) && near(b_a, b_e)) {
            return refuse();
        }
        let env = envelope(&i);
        let hz = rf(f::H);
        let o = run(&i);
        let v1 = predict::speed_update(v, tgt_a, b_a, i.accel, h);
        let (ds, dv) = (o.s - h * v1, o.v - v1);
        let add = |pos: usize, x: f32, scale: f32| {
            c.add(if x > 0.0 { pos } else { pos + 1 }, scaled(x, scale));
        };
        if !(env <= hz) {
            c.bump(C_FR_MAYBIND);
            add(C_FR_MB_DS_POS, ds, 1000.0);
            add(C_FR_MB_DV_POS, dv, 100.0);
            return false;
        }
        c.bump(C_FR_FREE);
        add(C_FR_DS_POS, ds, 1000.0);
        add(C_FR_DV_POS, dv, 100.0);
        if rules & RULE_FREE == 0 || mode != MODE_ON {
            return false;
        }
        // The hand-off of a released car (bit 0 is already clear).
        let x = handoff(h, &o);
        let trip = rec.wrapping_add(f::REC_TRIP);
        let t1 = f32::from_bits(m.rd(trip)) + h;
        m.wr(trip, t1.to_bits());
        m.wr(agent.wrapping_add(f::STUCK), x.stuck.to_bits());
        m.wr(agent.wrapping_add(f::STOOD), x.stood.to_bits());
        m.wr(agent.wrapping_add(f::V), x.v_move.to_bits());
        if let Some(vf) = x.v_final {
            self.state
                .slot_vfinal
                .store(vf.to_bits(), Ordering::Relaxed);
            self.state.slot_write.store(1, Ordering::Release);
        }
        self.write_path(ti, k, &o.trace, false, None);
        self.store_hold(ti, agent, None, t1.to_bits());
        self.mark_helped(ti, agent, 1 + Kind::Released as usize, None);
        c.bump(C_FR_WRITTEN);
        true
    }

    /// Count: one difference helper − game (final speed `dv`, travel `ds`).
    fn diff(&self, dv: f32, ds: f32) {
        let c = self.cells;
        c.bump(C_DIFF_N);
        c.add(
            if dv > 0.0 { C_DV_POS } else { C_DV_NEG },
            scaled(dv, 100.0),
        );
        c.bump(C_DV_BIN + bin_of(dv, &DV_EDGES));
        c.add(
            if ds > 0.0 { C_DS_POS } else { C_DS_NEG },
            scaled(ds, 1000.0),
        );
        c.bump(C_DS_BIN + bin_of(ds, &DS_EDGES));
    }

    /// The R2 body (`0x73452c`, before the original; `esi` = the agent of
    /// this per-car body), the portable mirror of the naked stub: for the
    /// car of the last R1 call, its `v̄ = [A+0x15c]` (the move speed: `ds /
    /// h` unless the car is in a lane change, whose row R1 marked) goes
    /// into its row, and in `on` the slot's `v_final` is written.
    pub fn r2(&self, m: &impl Mem, esi: u32) {
        self.r2_ds(m, esi, VBAR_NONE);
    }

    /// [`Self::r2`] with the frame's `ds` (§36.49: pass C's `[esp+0x28]`,
    /// the stub's `[esp+0x38]` on entry; after the lane step), recorded in
    /// the row's [`T_DS`] for every matched car.
    pub fn r2_ds(&self, m: &impl Mem, esi: u32, ds_bits: u32) {
        let s = self.state;
        if s.mode.load(Ordering::Acquire) == MODE_OFF
            || esi == 0
            || s.last_agent.load(Ordering::Relaxed) != esi
        {
            return;
        }
        s.last_agent.store(0, Ordering::Relaxed);
        let ti = s.last_ti.load(Ordering::Relaxed);
        if let Some(row) = self.track.rows.get(ti as usize) {
            row[T_VBAR].store(m.rd(esi.wrapping_add(f::V)), Ordering::Relaxed);
            row[T_DS].store(ds_bits, Ordering::Relaxed);
        }
        self.cells.bump(C_R2_SEEN);
        if s.slot_write.swap(0, Ordering::AcqRel) != 0 {
            m.wr(
                esi.wrapping_add(f::V),
                s.slot_vfinal.load(Ordering::Relaxed),
            );
            self.cells.bump(C_R2_WRITTEN);
        }
    }

    /// The horizon option's body (after the horizon writer `0x72e2c0`
    /// wrote `[A+0x164]` for `agent`): the envelope of a moving car;
    /// written in `on` when above the game's `H`.
    pub fn horizon_after(&self, m: &impl Mem, veh: u32, agent: u32, rec: u32) {
        let mode = self.state.mode.load(Ordering::Acquire);
        if mode == MODE_OFF {
            return;
        }
        let c = self.cells;
        c.bump(C_HZ_CALLS);
        if !crate::delay_count::plausible(agent) || !crate::delay_count::plausible(rec) {
            c.bump(C_HZ_NO_AGENT);
            return;
        }
        if !crate::delay_count::positive(m.rd(agent.wrapping_add(f::V))) {
            return;
        }
        let h = f32::from_bits(m.rd(veh.wrapping_add(f::VEH_H)));
        let k = k_for(h, f32::from_bits(self.state.target.load(Ordering::Relaxed)));
        if k <= 1 {
            return;
        }
        let i = Self::inputs(m, veh, agent, rec, Bind::Block, k);
        let env = envelope(&i);
        let hg = f32::from_bits(m.rd(agent.wrapping_add(f::H)));
        c.bump(C_HZ_EVAL);
        let raise = env - hg;
        let r = if raise > 0.0 { raise } else { 0.0 };
        c.add(C_HZ_RAISE, scaled(r, 100.0));
        c.bump(C_HZ_BIN + if r > 0.0 { bin_of(r, &HZ_EDGES) } else { 0 });
        if mode == MODE_ON && raise > 0.0 {
            m.wr(agent.wrapping_add(f::H), env.to_bits());
            c.bump(C_HZ_WRITTEN);
        }
    }
}

/// §36.49: the frame `ds` of a row whose R2 ran ([`T_DS`]), if plausible
/// for its move speed `vbar` and the step `h` (Q18 §1d: never backward,
/// at most 1.085 × `h·v'` in one step): finite, at or above 0, at most
/// `1.09·h·v̄ + CHORD_TOL`.
#[allow(clippy::neg_cmp_op_on_partial_ord)] // NaN: None
fn frame_ds(row: &[AtomicU32; TRACK_WORDS], h: f32, vbar: f32) -> Option<f32> {
    let b = row[T_DS].load(Ordering::Relaxed);
    let d = f32::from_bits(b);
    (b != VBAR_NONE && d.is_finite() && d >= 0.0 && d <= 1.09 * h * vbar + CHORD_TOL).then_some(d)
}

/// §36.49: the target and brake A's free branch leaves for a car at `v`
/// (SPEC_MICRO_START §1.3, rows 3–5, with the game's `h`), from the fields
/// the small steps use: vmax, the walk's turn-speed point, the decel cap.
#[must_use]
pub fn free_target(i: &Inputs, v: f32, h: f32) -> (f32, f32) {
    let dh = i.decel * h;
    let mut tgt = i.vmax;
    let mut b = dh;
    if tgt > i.wspeed && i.wdist > 0.0 {
        b = ((i.wspeed * i.wspeed - v * v).abs() * h) / (i.wdist * 2.0);
    }
    if tgt > i.wspeed {
        tgt = i.wspeed;
    }
    if tgt > i.vmax {
        tgt = i.vmax;
    }
    if b > dh {
        b = dh;
    }
    (tgt, b)
}

/// `a` and `b` equal within `1e-5` relative (an operation order not read
/// in the image).
fn near(a: f32, b: f32) -> bool {
    a == b || (a - b).abs() <= 1e-5 * a.abs().max(b.abs()).max(1.0)
}

/// The agent's lane: the BYTE `+0x1d2` (bits 16–23 of the word at
/// `+0x1d0`). Car-following reads it as a byte (`0x735400`) and indexes
/// its four lane slots with it; the next byte, `+0x1d3`, is the car's
/// TARGET lane (set from the route by `0x7227d0` and the lane pass), which
/// must not take part in "same lane as the leader" (gate e0b0df6 C1).
fn lane_of(m: &impl Mem, agent: u32) -> u32 {
    (m.rd(agent.wrapping_add(f::LANES)) >> 16) & 0xFF
}

/// §36.49: the agent's source lane, the BYTE `+0x1d0` (Q18 §2c: equal to
/// `+0x1d2` except during a lane change, until 60 % across).
fn src_lane_of(m: &impl Mem, agent: u32) -> u32 {
    m.rd(agent.wrapping_add(f::LANES)) & 0xFF
}

/// The agent's leg word (`i16` at `+0x9c`, sign-extended).
fn leg_of(m: &impl Mem, agent: u32) -> u32 {
    m.rd(agent.wrapping_add(f::LEG)) as u16 as i16 as i32 as u32
}

// ---------------------------------------------------------------------------
// The live statics.

/// The live words.
pub static STATE: MicroState = MicroState::new();
/// The live leader rows.
pub static TRACK: Track = Track::new();
/// The live holds.
pub static HOLDS: Holds = Holds::new();
/// §36.50: the live history (rows, cells, totals).
pub static HISTORY: history::History = history::History::new();
/// §36.52: the live red marks (written by `head_release`'s site-1 stub).
pub static RED: redline::RedMarks = redline::RedMarks::new();
/// §36.56: the live walk records (written by the `0x730051` stub's bodies
/// and the arc stub).
pub static UB: unblock::Walk = unblock::Walk::new();
/// The live cells.
pub static CELLS_LIVE: MicroCells = MicroCells::new();
/// The live totals.
pub static STATS: MicroStats = MicroStats::new();
/// `1` once installed (R1 published and R2 patched).
pub static INSTALLED: AtomicU32 = AtomicU32::new(0);

/// §36.45: the live [`Micro::helped_at`] (the leader-gap probe; `false`
/// without the micro step: the rows stay 0).
#[must_use]
pub fn helped_last(ti: u32) -> bool {
    live_state().helped_at(ti)
}

/// §36.45: the live [`Micro::help_of`] (the crossing counter).
#[must_use]
pub fn help_of(agent: u32) -> (usize, Option<usize>) {
    live_state().help_of(agent)
}
/// `1` once the horizon option's site is patched.
pub static HZ_INSTALLED: AtomicU32 = AtomicU32::new(0);

/// The live state.
#[must_use]
pub fn live_state() -> Micro<'static> {
    Micro {
        state: &STATE,
        track: &TRACK,
        holds: &HOLDS,
        cells: &CELLS_LIVE,
        stats: &STATS,
        hist: &HISTORY,
        red: &RED,
        ub: &UB,
    }
}

/// §36.50: the history is recording (installed, armed with
/// [`MicroConfig::history`]).
#[must_use]
pub fn history_on() -> bool {
    INSTALLED.load(Ordering::Relaxed) != 0 && STATE.history.load(Ordering::Relaxed) != 0
}

/// §36.50: the live [`Micro::hist_crossing`] (the headway body).
pub fn history_crossing(agent: u32, flags: u32, fw: Option<crate::crossing::headway::Follow>) {
    live_state().hist_crossing(agent, flags, fw, &|prev, now| {
        crate::delay_count::live_state().stood_since(agent, prev, now)
    });
}

/// `true` once installed.
#[must_use]
pub fn installed() -> bool {
    INSTALLED.load(Ordering::Acquire) != 0
}

/// The live `v_final` R2 will write for `agent`, if any (for the delay
/// instrument's records).
#[must_use]
pub fn live_final(agent: u32) -> Option<u32> {
    if INSTALLED.load(Ordering::Relaxed) == 0 {
        return None;
    }
    live_state().final_for(agent)
}

// ---------------------------------------------------------------------------
// Lines.

/// A signed mean `(pos - neg) / scale / n` (`n/a` when `n == 0`).
struct Mean(u64, u64, u64, f64);

impl core::fmt::Display for Mean {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        if self.2 == 0 {
            return f.write_str("n/a");
        }
        let d = (self.0 as f64 - self.1 as f64) / self.3 / self.2 as f64;
        write!(f, "{d:+.3}")
    }
}

/// The body of the `micro_step` lines (`hour (...)`, `(drain)`, `(kill
/// switch)`).
pub struct MainLine<'a>(pub &'a MicroSnapshot);

impl core::fmt::Display for MainLine<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let s = self.0;
        let g = |i| s.get(i);
        let sel = (0..BINDS)
            .map(|b| g(C_SEL + b))
            .fold(0u64, u64::saturating_add);
        write!(
            f,
            "frames {}; cars at 0x733ada {}, selected {sel} (leader {}, stop line {}, block gap {}), k = 1 left to the game {}, stop mode without a binding kind {}, in a lane change left to the game {}, bad entry {}; leader step speed: known {}, wall: no leader {}, not ahead in this pass {}, not stepped {}, leader in a lane change {}; hold from a helped step {}, none {}; hand-off:",
            s.frames,
            g(C_SEEN),
            g(C_SEL),
            g(C_SEL + 1),
            g(C_SEL + 2),
            g(C_K1),
            g(C_NO_BIND),
            g(C_LANE_SKIP),
            g(C_BAD),
            g(C_LEAD_KNOWN),
            g(C_LEAD_NONE),
            g(C_LEAD_NOT_AHEAD),
            g(C_LEAD_NOT_STEPPED),
            g(C_LEAD_LANE),
            g(C_HOLD_FRESH),
            g(C_HOLD_NONE),
        )?;
        for (k, n) in KIND_NAMES.iter().enumerate() {
            let sep = if k == 0 { " " } else { ", " };
            write!(f, "{sep}{n} {}", g(C_KIND + k))?;
        }
        let helped = (0..KINDS)
            .map(|k| g(C_KIND + k))
            .fold(0u64, u64::saturating_add);
        write!(f, "; small steps {} (mean k ", g(C_PIECES))?;
        if helped == 0 {
            f.write_str("n/a")?;
        } else {
            write!(f, "{:.2}", g(C_PIECES) as f64 / helped as f64)?;
        }
        write!(
            f,
            "), with a free small step {}; final speed at 0x73452c: matched {}, written {}",
            g(C_ANY_FREE),
            g(C_R2_SEEN),
            g(C_R2_WRITTEN),
        )?;
        // §36.45: the leader's motion of this pass, the bindings that end
        // inside the step and the hold state handed back.
        write!(
            f,
            "; leader motion: own record {}, stale row {}; binding ended inside the step: {} {}; hold state of the last small step written {}; line-bound left to the game (noline) {}",
            g(C_LEAD_PATH),
            g(C_LEAD_STALE),
            END_NAMES[0],
            g(C_END),
            g(C_FLAGS),
            g(C_LINE_SKIP),
        )
    }
}

/// The body of the `micro_step diff` lines (count mode).
pub struct DiffLine<'a>(pub &'a MicroSnapshot);

impl core::fmt::Display for DiffLine<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let s = self.0;
        let g = |i| s.get(i);
        let n = g(C_DIFF_N);
        write!(
            f,
            "helper - game, {n} cars: final speed mean {} m/dt [",
            Mean(g(C_DV_POS), g(C_DV_NEG), n, 100.0)
        )?;
        for (i, name) in DV_NAMES.iter().enumerate() {
            let sep = if i == 0 { "" } else { " " };
            write!(f, "{sep}{name} {}", g(C_DV_BIN + i))?;
        }
        write!(
            f,
            "]; travel mean {} m [",
            Mean(g(C_DS_POS), g(C_DS_NEG), n, 1000.0)
        )?;
        for (i, name) in DS_NAMES.iter().enumerate() {
            let sep = if i == 0 { "" } else { " " };
            write!(f, "{sep}{name} {}", g(C_DS_BIN + i))?;
        }
        f.write_str("]")
    }
}

/// The body of the `micro_step horizon` lines.
pub struct HorizonLine<'a>(pub &'a MicroSnapshot);

impl core::fmt::Display for HorizonLine<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let s = self.0;
        let g = |i| s.get(i);
        let n = g(C_HZ_EVAL);
        write!(
            f,
            "calls of 0x735ecc {}, envelopes of moving cars {}, written {}, agent not found {}; raise over the game's H mean {} m [",
            g(C_HZ_CALLS),
            n,
            g(C_HZ_WRITTEN),
            g(C_HZ_NO_AGENT),
            Mean(g(C_HZ_RAISE), 0, n, 100.0),
        )?;
        for (i, name) in HZ_NAMES.iter().enumerate() {
            let sep = if i == 0 { "" } else { " " };
            write!(f, "{sep}{name} {}", g(C_HZ_BIN + i))?;
        }
        f.write_str("]")
    }
}

/// The body of the `micro_step start` lines (the standing start).
pub struct StartLine<'a>(pub &'a MicroSnapshot);

impl core::fmt::Display for StartLine<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let s = self.0;
        let g = |i| s.get(i);
        write!(f, "standing followers {}; not started:", g(C_ST_SEEN))?;
        for (i, n) in START_EXCL_NAMES.iter().enumerate() {
            let sep = if i == 0 { " " } else { ", " };
            write!(f, "{sep}{n} {}", g(C_ST_EXCL + i))?;
        }
        for (i, n) in START_WHY_NAMES.iter().enumerate() {
            write!(f, ", {n} {}", g(C_ST_WHY + i))?;
        }
        let n = (0..MAX_K as usize)
            .map(|j| g(C_ST_PIECE + j))
            .fold(0u64, u64::saturating_add);
        write!(
            f,
            "; started {n} (behind a started car {}) by small step [",
            g(C_ST_CHAIN)
        )?;
        for j in 0..MAX_K as usize {
            let sep = if j == 0 { "" } else { " " };
            write!(f, "{sep}{} {}", j + 1, g(C_ST_PIECE + j))?;
        }
        write!(
            f,
            "]; travel in the start step mean {} m [",
            Mean(g(C_ST_TRAVEL), 0, n, 1000.0)
        )?;
        for (i, name) in ST_NAMES.iter().enumerate() {
            let sep = if i == 0 { "" } else { " " };
            write!(f, "{sep}{name} {}", g(C_ST_TRAVEL_BIN + i))?;
        }
        f.write_str("]")
    }
}

/// §36.46: the body of the `micro_step predict` lines ([`RULE_PREDICT`]).
pub struct PredictLine<'a>(pub &'a MicroSnapshot);

impl core::fmt::Display for PredictLine<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let s = self.0;
        let g = |i| s.get(i);
        let n = (0..PREDS)
            .map(|k| g(C_PR_KIND + k))
            .fold(0u64, u64::saturating_add);
        write!(f, "leaders predicted {n}:")?;
        for (k, name) in PRED_NAMES.iter().enumerate() {
            let sep = if k == 0 { " " } else { ", " };
            write!(f, "{sep}{name} {}", g(C_PR_KIND + k))?;
        }
        write!(
            f,
            "; mean predicted travel {} m; box leader at its curve end inside the step (clamped) {}; walls:",
            Mean(g(C_PR_TRAVEL), 0, n, 1000.0),
            g(C_PR_HANDOVER)
        )?;
        for (k, name) in predict::WALL_NAMES.iter().enumerate() {
            let sep = if k == 0 { " " } else { ", " };
            write!(f, "{sep}{name} {}", g(C_PR_WALL + k))?;
        }
        Ok(())
    }
}

/// §36.49: the body of the `micro_step rules` lines (the rules `lane`,
/// `lanelead`, `startpredict`, `why`, `free`, `freecount`).
pub struct RulesLine<'a>(pub &'a MicroSnapshot);

impl core::fmt::Display for RulesLine<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let s = self.0;
        let g = |i| s.get(i);
        write!(
            f,
            "own lane change: helped {}, standing examined {}, refused: began in this sub-step {}, curve fields {}, may finish in the step {}; leader in a lane change from its frame ds: moving {}, standing {} (in its source lane {}), ds missing or implausible {}; standing start on a predicted leader:",
            g(C_LN_OWN),
            g(C_LN_OWN_START),
            g(C_LN_NEW),
            g(C_LN_BAD),
            g(C_LN_FINISH),
            g(C_LN_LEAD),
            g(C_LN_LEAD_START),
            g(C_LN_SRC),
            g(C_LN_DS_BAD),
        )?;
        for (k, name) in PRED_NAMES.iter().enumerate() {
            let sep = if k == 0 { " " } else { ", " };
            write!(f, "{sep}{name} {}", g(C_SP_KIND + k))?;
        }
        write!(f, ", walls {}; why (would start / run):", g(C_SP_WALL))?;
        for (k, name) in WHY_NAMES.iter().enumerate() {
            let sep = if k == 0 { " " } else { ", " };
            write!(f, "{sep}{name} {} / {}", g(C_WHY + k), g(C_WHY_RUN + k))?;
        }
        let nf = g(C_FR_FREE);
        let nb = g(C_FR_MAYBIND);
        write!(
            f,
            ", leader not stepped: waiting {}, other {}; free cars: envelope <= H {nf} (free steps - game: travel {} m, speed {} m/dt), envelope > H (fine may bind) {nb} (travel {} m, speed {} m/dt), refused {}, written {}",
            g(C_WHY_NS_WAIT),
            g(C_WHY_NS_OTHER),
            Mean(g(C_FR_DS_POS), g(C_FR_DS_NEG), nf, 1000.0),
            Mean(g(C_FR_DV_POS), g(C_FR_DV_NEG), nf, 100.0),
            Mean(g(C_FR_MB_DS_POS), g(C_FR_MB_DS_NEG), nb, 1000.0),
            Mean(g(C_FR_MB_DV_POS), g(C_FR_MB_DV_NEG), nb, 100.0),
            g(C_FR_REFUSED),
            g(C_FR_WRITTEN),
        )
    }
}

/// The install line (no allocation).
pub struct InstallLine<'a>(pub &'a MicroConfig);

impl core::fmt::Display for InstallLine<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let c = self.0;
        let what = if c.changes_game() {
            "the helper's result goes to the game"
        } else {
            "count only: the original runs and its result is kept; pure vanilla"
        };
        write!(
            f,
            "{c} ({what}); selection at 0x733ada: v > 0, bit 0, flags & {:#010x} == 0, flags & {:#06x} (lane change) left to the game, bit 2 leader / bit 4 stop line / +0x174 == 0 block gap; k = ceil(h / step) <= {MAX_K}, k = 1 left to the game; R1 0x733ada (through the delay instrument's stub): k small steps (SPEC_MICRO_STEP 1.2, SSE single precision), +0x15c = S/h, rec+0x58 += h, timers, bit 0 cleared on a release; R2 0x73452c: +0x15c = v_final, every moving car's v = [A+0x15c] for its followers; rules (36.45 / 36.46, those in force named above): gen = a leader row counts only from this car sub-step (serial 0x7360b7); path = its small-step record; other = any vector; flags = a leader-bound car's bit 2 / +0x174 / +0x1c0 as its last small step left them; predict = a leader with no such row predicted from its agent (SPEC_LEADER_PREDICT), else a wall; 36.49: lane, lanelead (R2 reads [esp+0x38]), startpredict, why, freecount; 36.52: redline = a line-bound car is helped only when the walk's stop query 0x730176 answered stop for it at leg 0 in this sub-step, else left to the game",
            f::SEL_MASK,
            f::LANE_CHANGE
        )?;
        if c.start != StartMode::Off {
            let what = if c.start == StartMode::On {
                "a started car's hand-off goes to the game"
            } else {
                "count only: computed and counted, the standing car is left to the game"
            };
            write!(
                f,
                "; standing start (SPEC_MICRO_START, {what}): v == 0, bits 0 and 2, flags & {:#010x} == 0 and not {:#06x}, +0x188 == FLT_MAX, +0x180 > h; the leader's row (+0x1c0) from this sub-step (the serial of 0x7360b7), stepped through 0x73452c, same leg and lane (+0x1d2), not in a lane change, moved; its travel per small step s_L(1..k-1) (a helped or started leader's own, else S*m/k); the tie counts as found (g <= the gap it last stood at: the saved hold, else +0x174); a started car writes v_move, the last small step's bits 0 / 2, +0x174, +0x1c0 (-1 when free), timers, rec+0x58 += h, and its own row for the car behind",
                f::START_MASK,
                f::LANE_CHANGE
            )?;
        }
        if c.requested() && c.rules & RULE_ARRIVE != 0 {
            write!(
                f,
                "; 36.60 arrive: also v > 0, bits 0 and 18, flags & {:#010x} == 0, not bits 2 / 4 / 12 / 13, +0x174 == +0x1a0 (finite, >= 0): the stop-mode law toward the stop per small step (released beyond the small step's horizon), never past it; at rest: +0x15c = 0, the game's snap 0x733ae3 and its RESSTOP hand-over 0x722130 in this car step; moving: the usual hand-off (held at the stop and moving: bit 0 cleared for the step)",
                arrive::MASK
            )?;
        }
        Ok(())
    }
}

/// The live stubs (x86 Windows only).
#[cfg(all(target_os = "windows", target_arch = "x86"))]
pub mod live;

pub mod predict;

pub mod history;
use history::Sink;

/// §36.60 rule `arrive`.
pub mod arrive;
pub mod redline;
/// §36.57 rule `rollhold`.
pub mod rollhold;
/// §36.56: rule `unblock`.
pub mod unblock;

#[cfg(test)]
mod tests;
