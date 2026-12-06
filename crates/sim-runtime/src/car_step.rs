//! Car step split (§36.10): smaller car physics steps for the cartraffic
//! instance, for the Llama vs Cheetah traffic experiment of §36.9.
//!
//! **Retail.** `cTransportVehicle::DtUpdate` (`0x83e5a0`) calls vtable slot
//! 37 (`0x7368e0`, `void __thiscall(this, f32 dt)`, `ret 4`) once per
//! frame with the frame's `dt`. Slot 37 calls slot 63 (the congestion-cost
//! writer, `[[this] + 0xFC]`) once, then runs the sub-step `0x736080` with
//! `h = min(remaining, 0.1)` until `dt` is used up (`h` is stored at
//! `this + 0x29c` before each sub-step and copied to `this + 0x2a0` after
//! it). While `dt < 0.1` one frame is exactly one car step, so the step at
//! Cheetah is twice the step at Llama.
//!
//! **Split.** With the split active, the slot-37 replacement does what
//! `0x7368e0` does with `k` smaller pieces: one slot-63 call through the
//! object's own vtable, then for each piece `h`: `[this + 0x29c] = h`, call
//! `0x736080`, `[this + 0x2a0] = [this + 0x29c]`. The pieces are `k - 1`
//! times `dt / k` and a last piece of the remainder, all in
//! `(1.52588e-5, 0.1]`; `k = max(k_configured, ceil(dt / 0.1))`, at most
//! [`MAX_PIECES`].
//!
//! **Pass-through.** Every other case calls the original `0x7368e0` once
//! with the bit-exact `dt` and touches nothing of the object: another
//! vehicle instance, `SC13_CAR_STEP_SPLIT=1` (timing only), a single piece,
//! `dt` not finite or `<= 0`, a piece outside the engine's range, the kill
//! switch, a disarmed feature, a failed check, a bypassed gate or a panic.
//!
//! **Time budget** (§36.14, [`CAR_STEP_SHARE_ENV`], only with
//! [`CAR_STEP_MAX_ENV`]): `k` is lowered so that the sub-steps take at most
//! the share `s` of the frame ([`crate::car_budget`]). A frame the budget
//! brings down to the engine minimum passes through
//! ([`PassReason::Budget`]). Without the variable every plan is exactly the
//! one above.
//!
//! **Floor frame rate** (§36.38, [`CAR_STEP_FLOOR_FPS_ENV`], only with
//! [`CAR_STEP_MAX_ENV`], alone or with the share): extra sub-steps run only
//! while the frame fits in `T* = max(1 / floor, T_cap)`
//! ([`crate::car_budget::plan_pieces`]). Without the variable every plan is
//! exactly the one above.
//!
//! **Extra sub-steps** (§36.16, [`CAR_STEP_EXTRA_ENV`] `= n`, alone or with
//! [`CAR_STEP_SPLIT_ENV`] `= k`): after slot 63 and `k` physics pieces of
//! `(dt - n · EXTRA_STEP) / k` (the last one takes the remainder), `n` more
//! sub-steps of the fixed tiny step [`EXTRA_STEP`]. The per-call services
//! inside `0x736080` run `n` more times while the cars barely move. A frame
//! with `dt > 0.1` ([`PassReason::ExtraLarge`]) or
//! `dt < 16 · n · EXTRA_STEP` ([`PassReason::ExtraSmall`]) passes through.
//! Without the variable every plan is exactly the one above.
//!
//! **Extra-piece skips and the cull counter** (§36.17,
//! [`CAR_STEP_EXTRA_SKIP_ENV`] with [`CAR_STEP_EXTRA_ENV`];
//! [`CAR_STEP_CULL_COUNT_ENV`] with any mode): see [`crate::substep_skip`].
//! The plans do not change; the slot-37 stub sets the skip bits around the
//! extra pieces and folds the stub cells into [`CarStepStats`] once per
//! frame ([`CarStepStats::record_cells`]).
//!
//! **Sub-step instruments** (§36.32, count / time only, with a mode):
//! [`crate::substep_probe::CAR_STEP_FROZEN_COUNT_ENV`] (the frozen-car
//! census at the two integrator sites) and
//! [`crate::substep_probe::CAR_STEP_PART_TIME_ENV`] (the time of each
//! redirectable call of the sub-step). See [`crate::substep_probe`].
//!
//! **Two-rate stepping** (§36.33, [`crate::two_rate::CAR_STEP_TWO_RATE_ENV`],
//! with a split plan): link directions in which nothing moved skip the
//! later pieces of a frame. See [`crate::two_rate`].
//!
//! Everything here is portable and allocation-free; the x86 stub in
//! `runtime` only supplies the game calls ([`CarStepCalls`]) and the
//! timings.

use core::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering};

use crate::alt_block::ClockRead;
use crate::car_budget::{CarBudget, Entry, floor_valid, plan_pieces, share_valid};
use crate::frame_profile::{DT_BINS, VehicleProfileSnapshot, dt_bin};
use crate::memory::{EngineMemory, EngineMemoryExt};
use crate::profiles::ResolvedCarStep;
use crate::substep_probe::{CAR_STEP_FROZEN_COUNT_ENV, CAR_STEP_PART_TIME_ENV};
use crate::substep_skip::{
    CAR_STEP_CULL_COUNT_ENV, CAR_STEP_EXTRA_SKIP_ENV, CULL_CELLS_N, Cells, GROUPS, GroupList,
    GroupListError, parse_groups,
};
use crate::vehicle_split::UpdateCalls;

/// Environment variable: split every cartraffic frame into `k` car steps
/// (integer `1..=8`; `1` installs the hook and only times the step).
pub const CAR_STEP_SPLIT_ENV: &str = "SC13_CAR_STEP_SPLIT";
/// Environment variable: largest car step in `dt` units (`(0, 0.1]`);
/// `k = ceil(dt / h)`. Wins over [`CAR_STEP_SPLIT_ENV`].
pub const CAR_STEP_MAX_ENV: &str = "SC13_CAR_STEP_MAX";
/// Environment variable (§36.14): time budget for [`CAR_STEP_MAX_ENV`], the
/// largest share of the frame the car sub-steps may take (`[0.05, 0.90]`).
/// Only with [`CAR_STEP_MAX_ENV`] and without [`CAR_STEP_SPLIT_ENV`].
pub const CAR_STEP_SHARE_ENV: &str = "SC13_CAR_STEP_SHARE";
/// Environment variable (§36.38): floor frame rate for [`CAR_STEP_MAX_ENV`]
/// (integer `10..=240`): extra sub-steps run only while the frame fits in
/// `max(1 / floor, the frame cap period)`. Only with [`CAR_STEP_MAX_ENV`]
/// and without [`CAR_STEP_SPLIT_ENV`]; alone or with [`CAR_STEP_SHARE_ENV`].
pub const CAR_STEP_FLOOR_FPS_ENV: &str = "SC13_CAR_STEP_FLOOR_FPS";
/// The engine's sub-step ceiling (`[0xd851a8] = 0.1f`, §27.4 `[V]`).
pub const ENGINE_MAX_STEP: f32 = 0.1;
/// The engine's sub-step floor (`[0xd26ab4] = 2^-16 = 1.52588e-5`,
/// §27.4 `[V]`): a remainder at or below it is not stepped.
pub const ENGINE_MIN_STEP: f32 = 1.525_878_9e-5;
/// Largest [`CAR_STEP_SPLIT_ENV`] value.
pub const MAX_SPLIT: u32 = 8;
/// Environment variable (§36.16): after the frame's physics pieces, run
/// `n` more car sub-steps of [`EXTRA_STEP`] (integer `1..=7`). Alone (one
/// physics piece) or with [`CAR_STEP_SPLIT_ENV`] (`k` physics pieces);
/// never with [`CAR_STEP_MAX_ENV`], [`CAR_STEP_SHARE_ENV`] or the vehicle
/// update split.
pub const CAR_STEP_EXTRA_ENV: &str = "SC13_CAR_STEP_EXTRA";
/// Largest [`CAR_STEP_EXTRA_ENV`] value.
pub const MAX_EXTRA: u32 = 7;
/// The fixed step of one extra sub-step (§36.16): `2^-13` dt units, 8 times
/// the engine floor [`ENGINE_MIN_STEP`] (`1.220703125e-4`). Exact in
/// `f32` and `f64`.
pub const EXTRA_STEP: f32 = 1.0 / 8192.0;
/// A frame shorter than `EXTRA_FRAME_FACTOR · n · EXTRA_STEP` passes
/// through (§36.16): the extra pieces would be more than `1/16` of it.
pub const EXTRA_FRAME_FACTOR: f64 = 16.0;
/// Most pieces one frame is ever split into. A frame that would need more
/// (`dt > 3.2`) passes through: the engine then runs its own 0.1 pieces.
pub const MAX_PIECES: u32 = 32;

/// How the car step is split.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CarStepMode {
    /// [`CAR_STEP_SPLIT_ENV`]: `k` pieces per frame (`1` = timing only).
    Split(u32),
    /// [`CAR_STEP_MAX_ENV`]: pieces of at most `h` (`k = ceil(dt / h)`).
    MaxStep(f32),
}

impl CarStepMode {
    /// `true` if this mode can ever split a frame.
    #[must_use]
    pub fn splits(&self) -> bool {
        !matches!(self, Self::Split(1))
    }
}

impl core::fmt::Display for CarStepMode {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Split(1) => f.write_str("split 1 (timing only)"),
            Self::Split(k) => write!(f, "split {k}"),
            Self::MaxStep(h) => write!(f, "max {h}"),
        }
    }
}

/// Car step settings (`mode == None`: the hook is not installed).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CarStepConfig {
    /// The requested mode.
    pub mode: Option<CarStepMode>,
    /// §36.14 time budget share ([`CAR_STEP_SHARE_ENV`]; only with
    /// [`CarStepMode::MaxStep`]).
    pub share: Option<f32>,
    /// §36.38 floor frame rate ([`CAR_STEP_FLOOR_FPS_ENV`], `10..=240`; only
    /// with [`CarStepMode::MaxStep`]).
    pub floor_fps: Option<u32>,
    /// §36.16 extra sub-steps per frame ([`CAR_STEP_EXTRA_ENV`], `1..=7`;
    /// only with [`CarStepMode::Split`]: `Split(1)` when the variable is
    /// set alone).
    pub extra: Option<u32>,
    /// §36.17 skip groups on extra pieces ([`CAR_STEP_EXTRA_SKIP_ENV`], a
    /// [`crate::substep_skip::SkipGroup`] mask; `0` = none; only with
    /// [`Self::extra`]).
    pub skip: u32,
    /// §36.17 gridlock-cull counter ([`CAR_STEP_CULL_COUNT_ENV`]; only with
    /// a mode).
    pub cull_count: bool,
    /// §36.32 frozen-car census ([`CAR_STEP_FROZEN_COUNT_ENV`]; only with a
    /// mode, never with [`Self::extra`]).
    pub frozen_count: bool,
    /// §36.32 time per part of the sub-step ([`CAR_STEP_PART_TIME_ENV`];
    /// only with a mode, never with [`Self::extra`]).
    pub part_time: bool,
    /// §36.33 two-rate stepping ([`crate::two_rate::CAR_STEP_TWO_RATE_ENV`]):
    /// `0` = off, [`crate::two_rate::MODE_SKIP`] = the skip rule, or a
    /// mask of the classes at the fine step ([`crate::two_rate::CLASS_STILL`],
    /// `CLASS_FLOW`, `CLASS_QUEUE`). Only with [`CAR_STEP_MAX_ENV`] or a
    /// split of 2 or more, never with [`Self::extra`] or
    /// [`Self::part_time`].
    pub two_rate: u32,
    /// §36.34 emulated slow CPU ([`crate::car_pad::CAR_STEP_PAD_ENV`]): the
    /// factor `m` in `2..=64` (`0` = off; the value `1` is off too). Only
    /// with a mode, never with [`Self::extra`].
    pub pad: u32,
    /// §36.35 the walk of the census and of two-rate stepping
    /// ([`crate::substep_probe::CAR_STEP_WALK_ENV`]): `false` = `fast` (the
    /// default: the per-frame container window and raw reads), `true` =
    /// `checked` (every read through the fail-closed reader). Set only
    /// with [`Self::frozen_count`] or [`Self::two_rate`].
    pub walk_checked: bool,
    /// §36.39 the flow threshold of two-rate classes
    /// ([`crate::two_rate::CAR_STEP_TWO_RATE_FLOW_MIN_ENV`]) in 1/10,000:
    /// `0` = unset (today's rule), else `500..=10_000`. Only with a class
    /// list (or `none`).
    pub two_rate_flow_min: u32,
    /// §36.40 standing cars sleep on the extra car steps
    /// ([`crate::car_sleep::CAR_STEP_SLEEP_ENV`]): `0` = off, else the mode
    /// word ([`crate::car_sleep::SLEEP_VERIFY`], or `SLEEP_C` with
    /// `SLEEP_A` and `SLEEP_PRE`). Only with [`CAR_STEP_MAX_ENV`], never
    /// with [`Self::two_rate`], [`Self::part_time`] or
    /// [`Self::frozen_count`].
    pub sleep: u32,
}

/// Why a car step environment value is invalid.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CarStepEnvProblem {
    /// Not a value in the variable's range.
    #[default]
    Value,
    /// [`CAR_STEP_SHARE_ENV`] without [`CAR_STEP_MAX_ENV`].
    ShareWithoutMax,
    /// [`CAR_STEP_SHARE_ENV`] together with [`CAR_STEP_SPLIT_ENV`].
    ShareWithSplit,
    /// §36.38: [`CAR_STEP_FLOOR_FPS_ENV`] without [`CAR_STEP_MAX_ENV`].
    FloorWithoutMax,
    /// §36.38: [`CAR_STEP_FLOOR_FPS_ENV`] together with [`CAR_STEP_SPLIT_ENV`].
    FloorWithSplit,
    /// [`CAR_STEP_EXTRA_ENV`] together with [`CAR_STEP_MAX_ENV`].
    ExtraWithMax,
    /// [`CAR_STEP_EXTRA_ENV`] together with [`CAR_STEP_SHARE_ENV`].
    ExtraWithShare,
    /// [`CAR_STEP_EXTRA_SKIP_ENV`] without [`CAR_STEP_EXTRA_ENV`].
    SkipWithoutExtra,
    /// [`CAR_STEP_EXTRA_SKIP_ENV`]: an empty list or item.
    SkipEmpty,
    /// [`CAR_STEP_EXTRA_SKIP_ENV`]: a name that is not a group.
    SkipUnknown,
    /// [`CAR_STEP_CULL_COUNT_ENV`]`=1` without a car step mode (the counter
    /// needs the slot-37 hook).
    CullCountWithoutHook,
    /// §36.32: an instrument (`=1`) without a car step mode (it needs the
    /// slot-37 hook to know the sub-step of the frame).
    ProbeWithoutHook,
    /// §36.32: an instrument (`=1`) with [`CAR_STEP_EXTRA_ENV`] (extra
    /// pieces are another experiment, and their skip stubs use the same
    /// sites).
    ProbeWithExtra,
    /// §36.33: two-rate stepping without a split plan (no mode, or
    /// `SC13_CAR_STEP_SPLIT=1`).
    TwoRateWithoutSplit,
    /// §36.33: two-rate stepping with [`CAR_STEP_EXTRA_ENV`].
    TwoRateWithExtra,
    /// §36.33: two-rate stepping with [`CAR_STEP_PART_TIME_ENV`] (both need
    /// their own stubs at #7 and #12).
    TwoRateWithPartTime,
    /// §36.34: the pad without a car step mode (it pads the slot-37 calls).
    PadWithoutHook,
    /// §36.34: the pad with [`CAR_STEP_EXTRA_ENV`].
    PadWithExtra,
    /// §36.35: the walk setting without the census or two-rate stepping.
    WalkWithoutInstrument,
    /// §36.36: [`crate::two_rate::CAR_STEP_TWO_RATE_PARTS_ENV`] without a
    /// class list (or `none`) in [`crate::two_rate::CAR_STEP_TWO_RATE_ENV`].
    PartsWithoutClasses,
    /// §36.39: [`crate::two_rate::CAR_STEP_TWO_RATE_PREPASS_ENV`] or
    /// [`crate::two_rate::CAR_STEP_TWO_RATE_FLOW_MIN_ENV`] without a class
    /// list (or `none`).
    NeedsClasses,
    /// §36.39: [`crate::two_rate::CAR_STEP_TWO_RATE_PREPASS_ENV`] `walk`
    /// with [`crate::two_rate::CAR_STEP_TWO_RATE_PARTS_ENV`] values that
    /// put the pre-pass on the coarse step.
    PrepassWithCoarsePrepass,
    /// §36.40: [`crate::car_sleep::CAR_STEP_SLEEP_ENV`] without
    /// [`CAR_STEP_MAX_ENV`].
    SleepWithoutMax,
    /// §36.40: the sleep with another owner of its sites (two-rate, the part
    /// timers, the census): the name of the other setting.
    SleepWith(&'static str),
}

/// An invalid car step environment value.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CarStepEnvError {
    /// Variable name.
    pub var: &'static str,
    /// Raw value.
    pub value: String,
    /// What is wrong with it.
    pub problem: CarStepEnvProblem,
}

impl core::fmt::Display for CarStepEnvError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let (var, value) = (self.var, &self.value);
        match self.problem {
            CarStepEnvProblem::ShareWithoutMax => write!(
                f,
                "{var}={value:?}: a time budget needs {CAR_STEP_MAX_ENV}, which is not set"
            ),
            CarStepEnvProblem::ShareWithSplit => write!(
                f,
                "{var}={value:?}: not valid with {CAR_STEP_SPLIT_ENV}; a time budget needs {CAR_STEP_MAX_ENV} alone"
            ),
            CarStepEnvProblem::FloorWithoutMax => write!(
                f,
                "{var}={value:?}: a floor needs {CAR_STEP_MAX_ENV}, which is not set"
            ),
            CarStepEnvProblem::FloorWithSplit => write!(
                f,
                "{var}={value:?}: not valid with {CAR_STEP_SPLIT_ENV}; a floor needs {CAR_STEP_MAX_ENV} alone"
            ),
            CarStepEnvProblem::ExtraWithMax => write!(
                f,
                "{var}={value:?}: not valid with {CAR_STEP_MAX_ENV}; extra sub-steps go with {CAR_STEP_SPLIT_ENV} or alone"
            ),
            CarStepEnvProblem::ExtraWithShare => write!(
                f,
                "{var}={value:?}: not valid with {CAR_STEP_SHARE_ENV}; extra sub-steps go with {CAR_STEP_SPLIT_ENV} or alone"
            ),
            CarStepEnvProblem::SkipWithoutExtra => write!(
                f,
                "{var}={value:?}: skips apply to extra sub-steps only; {CAR_STEP_EXTRA_ENV} is not set"
            ),
            CarStepEnvProblem::SkipEmpty => write!(
                f,
                "{var}={value:?}: empty group list or item; expected a comma-separated list of {}, or physics",
                GroupList(crate::substep_skip::ALL_GROUPS)
            ),
            CarStepEnvProblem::SkipUnknown => write!(
                f,
                "{var}={value:?}: unknown group; expected a comma-separated list of {}, or physics",
                GroupList(crate::substep_skip::ALL_GROUPS)
            ),
            CarStepEnvProblem::CullCountWithoutHook => write!(
                f,
                "{var}={value:?}: the cull counter needs the car step hook ({CAR_STEP_SPLIT_ENV}, {CAR_STEP_MAX_ENV} or {CAR_STEP_EXTRA_ENV})"
            ),
            CarStepEnvProblem::ProbeWithoutHook => write!(
                f,
                "{var}={value:?}: the sub-step instruments need the car step hook ({CAR_STEP_SPLIT_ENV} or {CAR_STEP_MAX_ENV})"
            ),
            CarStepEnvProblem::ProbeWithExtra => write!(
                f,
                "{var}={value:?}: not valid with {CAR_STEP_EXTRA_ENV}; the sub-step instruments go with {CAR_STEP_SPLIT_ENV} or {CAR_STEP_MAX_ENV} only"
            ),
            CarStepEnvProblem::TwoRateWithoutSplit => write!(
                f,
                "{var}={value:?}: two-rate stepping needs a split plan ({CAR_STEP_MAX_ENV}, or {CAR_STEP_SPLIT_ENV} of 2 or more)"
            ),
            CarStepEnvProblem::TwoRateWithExtra => write!(
                f,
                "{var}={value:?}: not valid with {CAR_STEP_EXTRA_ENV}; two-rate stepping needs {CAR_STEP_MAX_ENV}, or {CAR_STEP_SPLIT_ENV} of 2 or more"
            ),
            CarStepEnvProblem::TwoRateWithPartTime => write!(
                f,
                "{var}={value:?}: not valid with {CAR_STEP_PART_TIME_ENV} (both put their own stubs at #7 and #12)"
            ),
            CarStepEnvProblem::PadWithoutHook => write!(
                f,
                "{var}={value:?}: the pad needs the car step hook ({CAR_STEP_SPLIT_ENV} or {CAR_STEP_MAX_ENV}; {CAR_STEP_SPLIT_ENV}=1 for the regular run)"
            ),
            CarStepEnvProblem::PadWithExtra => write!(
                f,
                "{var}={value:?}: not valid with {CAR_STEP_EXTRA_ENV}; the pad goes with {CAR_STEP_SPLIT_ENV} or {CAR_STEP_MAX_ENV}"
            ),
            CarStepEnvProblem::WalkWithoutInstrument => write!(
                f,
                "{var}={value:?}: the walk setting needs the census or two-rate stepping ({CAR_STEP_FROZEN_COUNT_ENV}=1 or {})",
                crate::two_rate::CAR_STEP_TWO_RATE_ENV
            ),
            CarStepEnvProblem::PartsWithoutClasses => write!(
                f,
                "{var}={value:?}: the parts setting needs a class list in {} (queue, flow, still, or none)",
                crate::two_rate::CAR_STEP_TWO_RATE_ENV
            ),
            CarStepEnvProblem::NeedsClasses => write!(
                f,
                "{var}={value:?}: {} needs a class list in {} (queue, flow, still, or none)",
                if var == crate::two_rate::CAR_STEP_TWO_RATE_PREPASS_ENV {
                    "the pre-pass setting"
                } else {
                    "the flow share"
                },
                crate::two_rate::CAR_STEP_TWO_RATE_ENV
            ),
            CarStepEnvProblem::PrepassWithCoarsePrepass => write!(
                f,
                "{var}={value:?}: not valid with {} without prepass (the pre-pass work of coarse cars is already once per frame there)",
                crate::two_rate::CAR_STEP_TWO_RATE_PARTS_ENV
            ),
            CarStepEnvProblem::SleepWithoutMax => write!(
                f,
                "{var}={value:?}: the sleep needs {CAR_STEP_MAX_ENV} (a fixed fine car step)"
            ),
            CarStepEnvProblem::SleepWith(other) => write!(
                f,
                "{var}={value:?}: not valid with {other} (both put their own stubs at the integrator #12{})",
                if other == crate::two_rate::CAR_STEP_TWO_RATE_ENV {
                    ", car-following and the pre-pass"
                } else {
                    ""
                }
            ),
            CarStepEnvProblem::Value => {
                let want = if var == CAR_STEP_SPLIT_ENV {
                    "an integer in [1, 8]"
                } else if var == CAR_STEP_EXTRA_ENV {
                    "an integer in [1, 7]"
                } else if var == CAR_STEP_SHARE_ENV {
                    "a number in [0.05, 0.9]"
                } else if var == CAR_STEP_FLOOR_FPS_ENV {
                    "an integer in [10, 240]"
                } else if var == crate::car_pad::CAR_STEP_PAD_ENV {
                    "an integer in [1, 64] (1 = off)"
                } else if var == crate::two_rate::CAR_STEP_TWO_RATE_ENV {
                    "0, 1 (= skip), none, or a comma-separated list of queue, flow, still"
                } else if var == crate::two_rate::CAR_STEP_TWO_RATE_PARTS_ENV {
                    "none, or a comma-separated list of boxes, prepass, lots"
                } else if var == crate::two_rate::CAR_STEP_TWO_RATE_PREPASS_ENV {
                    "all, walk, or walk,lanes"
                } else if var == crate::two_rate::CAR_STEP_TWO_RATE_FLOW_MIN_ENV {
                    "a share in [0.05, 1.0] with at most 4 decimals"
                } else if var == crate::substep_probe::CAR_STEP_WALK_ENV {
                    "fast or checked"
                } else if var == crate::car_sleep::CAR_STEP_SLEEP_ENV {
                    "off, verify, c, c,a, or c,a,prepass"
                } else if var == CAR_STEP_CULL_COUNT_ENV
                    || var == CAR_STEP_FROZEN_COUNT_ENV
                    || var == CAR_STEP_PART_TIME_ENV
                {
                    "1 or 0"
                } else {
                    "a number in (0, 0.1]"
                };
                write!(f, "{var}={value:?}: expected {want}")
            }
        }
    }
}

impl CarStepConfig {
    /// `true` if the hook is wanted.
    #[must_use]
    pub fn requested(&self) -> bool {
        self.mode.is_some()
    }

    /// `true` if the hook may change a frame (not timing only). Extra
    /// sub-steps (§36.16) change every frame they run on, even with one
    /// physics piece.
    #[must_use]
    pub fn splits(&self) -> bool {
        self.mode
            .is_some_and(|m| m.splits() || self.extra.is_some())
    }

    /// Reads [`CAR_STEP_SPLIT_ENV`], [`CAR_STEP_MAX_ENV`],
    /// [`CAR_STEP_SHARE_ENV`] and [`CAR_STEP_EXTRA_ENV`] (`get` = variable
    /// lookup). All are validated when set; the max wins over the split.
    /// The share is valid only with the max and without the split. Extra
    /// sub-steps are valid alone (mode `Split(1)`: one physics piece) or
    /// with the split, never with the max or the share. §36.17 skip groups
    /// ([`CAR_STEP_EXTRA_SKIP_ENV`]) are valid only with extra sub-steps;
    /// the cull counter ([`CAR_STEP_CULL_COUNT_ENV`] `= 1`) with any mode.
    /// §36.32: the frozen-car census ([`CAR_STEP_FROZEN_COUNT_ENV`] `= 1`)
    /// and the part timing ([`CAR_STEP_PART_TIME_ENV`] `= 1`) need
    /// [`CAR_STEP_SPLIT_ENV`] or [`CAR_STEP_MAX_ENV`] and are not valid with
    /// extra sub-steps.
    ///
    /// # Errors
    /// The first invalid variable, a share without the max or with the
    /// split, extra sub-steps with the max or the share, skips without
    /// extra sub-steps or with an empty or unknown group, the cull counter
    /// without a mode, or a §36.32 instrument without a mode or with extra
    /// sub-steps.
    pub fn from_env(get: impl Fn(&str) -> Option<String>) -> Result<Self, CarStepEnvError> {
        let split = match get(CAR_STEP_SPLIT_ENV) {
            None => None,
            Some(v) => Some(
                v.trim()
                    .parse::<u32>()
                    .ok()
                    .filter(|k| (1..=MAX_SPLIT).contains(k))
                    .ok_or(CarStepEnvError {
                        var: CAR_STEP_SPLIT_ENV,
                        value: v,
                        problem: CarStepEnvProblem::Value,
                    })?,
            ),
        };
        let max = match get(CAR_STEP_MAX_ENV) {
            None => None,
            Some(v) => Some(
                v.trim()
                    .parse::<f32>()
                    .ok()
                    .filter(|h| h.is_finite() && *h > 0.0 && *h <= ENGINE_MAX_STEP)
                    .ok_or(CarStepEnvError {
                        var: CAR_STEP_MAX_ENV,
                        value: v,
                        problem: CarStepEnvProblem::Value,
                    })?,
            ),
        };
        let extra = match get(CAR_STEP_EXTRA_ENV) {
            None => None,
            Some(v) => {
                let err = |problem| CarStepEnvError {
                    var: CAR_STEP_EXTRA_ENV,
                    value: v.clone(),
                    problem,
                };
                let n = v
                    .trim()
                    .parse::<u32>()
                    .ok()
                    .filter(|n| (1..=MAX_EXTRA).contains(n))
                    .ok_or_else(|| err(CarStepEnvProblem::Value))?;
                if max.is_some() {
                    return Err(err(CarStepEnvProblem::ExtraWithMax));
                }
                if get(CAR_STEP_SHARE_ENV).is_some() {
                    return Err(err(CarStepEnvProblem::ExtraWithShare));
                }
                Some(n)
            }
        };
        let share = match get(CAR_STEP_SHARE_ENV) {
            None => None,
            Some(v) => {
                let err = |problem| CarStepEnvError {
                    var: CAR_STEP_SHARE_ENV,
                    value: v.clone(),
                    problem,
                };
                let s = v
                    .trim()
                    .parse::<f32>()
                    .ok()
                    .filter(|s| share_valid(*s))
                    .ok_or_else(|| err(CarStepEnvProblem::Value))?;
                if split.is_some() {
                    return Err(err(CarStepEnvProblem::ShareWithSplit));
                }
                if max.is_none() {
                    return Err(err(CarStepEnvProblem::ShareWithoutMax));
                }
                Some(s)
            }
        };
        // §36.38: the same rules as the share.
        let floor_fps = match get(CAR_STEP_FLOOR_FPS_ENV) {
            None => None,
            Some(v) => {
                let err = |problem| CarStepEnvError {
                    var: CAR_STEP_FLOOR_FPS_ENV,
                    value: v.clone(),
                    problem,
                };
                let n = v
                    .trim()
                    .parse::<u32>()
                    .ok()
                    .filter(|n| floor_valid(*n))
                    .ok_or_else(|| err(CarStepEnvProblem::Value))?;
                if split.is_some() {
                    return Err(err(CarStepEnvProblem::FloorWithSplit));
                }
                if max.is_none() {
                    return Err(err(CarStepEnvProblem::FloorWithoutMax));
                }
                Some(n)
            }
        };
        let skip = match get(CAR_STEP_EXTRA_SKIP_ENV) {
            None => 0,
            Some(v) => {
                let err = |problem| CarStepEnvError {
                    var: CAR_STEP_EXTRA_SKIP_ENV,
                    value: v.clone(),
                    problem,
                };
                let mask = parse_groups(&v).map_err(|e| {
                    err(match e {
                        GroupListError::Empty => CarStepEnvProblem::SkipEmpty,
                        GroupListError::Unknown => CarStepEnvProblem::SkipUnknown,
                    })
                })?;
                if extra.is_none() {
                    return Err(err(CarStepEnvProblem::SkipWithoutExtra));
                }
                mask
            }
        };
        let cull_count = match get(CAR_STEP_CULL_COUNT_ENV) {
            None => None,
            Some(v) => match v.trim() {
                "1" => Some((true, v)),
                "0" => Some((false, v)),
                _ => {
                    return Err(CarStepEnvError {
                        var: CAR_STEP_CULL_COUNT_ENV,
                        value: v,
                        problem: CarStepEnvProblem::Value,
                    });
                }
            },
        };
        let mode = match (max, split) {
            (Some(h), _) => Some(CarStepMode::MaxStep(h)),
            (None, Some(k)) => Some(CarStepMode::Split(k)),
            // §36.16: extra sub-steps alone = one physics piece.
            (None, None) if extra.is_some() => Some(CarStepMode::Split(1)),
            (None, None) => None,
        };
        let cull_count = match cull_count {
            Some((true, v)) if mode.is_none() => {
                return Err(CarStepEnvError {
                    var: CAR_STEP_CULL_COUNT_ENV,
                    value: v,
                    problem: CarStepEnvProblem::CullCountWithoutHook,
                });
            }
            Some((on, _)) => on,
            None => false,
        };
        let frozen_count = probe_toggle(&get, CAR_STEP_FROZEN_COUNT_ENV, mode, extra)?;
        let part_time = probe_toggle(&get, CAR_STEP_PART_TIME_ENV, mode, extra)?;
        let (two_rate, two_rate_flow_min) = two_rate_toggle(&get, mode, extra, part_time)?;
        let pad = pad_factor(&get, mode, extra)?;
        let walk_checked = walk_setting(&get, frozen_count || two_rate != 0)?;
        let sleep = sleep_setting(&get, max.is_some(), two_rate, part_time, frozen_count)?;
        Ok(Self {
            mode,
            share,
            floor_fps,
            extra,
            skip,
            cull_count,
            frozen_count,
            part_time,
            two_rate,
            pad,
            walk_checked,
            two_rate_flow_min,
            sleep,
        })
    }

    /// §36.34: `true` if the slot-37 calls are padded (factor 2 or more).
    #[must_use]
    pub const fn padded(&self) -> bool {
        self.pad >= 2
    }
}

/// §36.40: [`crate::car_sleep::CAR_STEP_SLEEP_ENV`] (unset or `off` = 0):
/// the value is checked first; any other value needs [`CAR_STEP_MAX_ENV`]
/// (`max`) and is refused with two-rate stepping, the part timers and the
/// census (they own #12).
fn sleep_setting(
    get: &impl Fn(&str) -> Option<String>,
    max: bool,
    two_rate: u32,
    part_time: bool,
    frozen_count: bool,
) -> Result<u32, CarStepEnvError> {
    let var = crate::car_sleep::CAR_STEP_SLEEP_ENV;
    let Some(v) = get(var) else {
        return Ok(0);
    };
    let err = |problem| CarStepEnvError {
        var,
        value: v.clone(),
        problem,
    };
    let m = crate::car_sleep::parse_mode(&v).ok_or_else(|| err(CarStepEnvProblem::Value))?;
    if m == 0 {
        return Ok(0);
    }
    if !max {
        return Err(err(CarStepEnvProblem::SleepWithoutMax));
    }
    if two_rate != 0 {
        return Err(err(CarStepEnvProblem::SleepWith(
            crate::two_rate::CAR_STEP_TWO_RATE_ENV,
        )));
    }
    if part_time {
        return Err(err(CarStepEnvProblem::SleepWith(CAR_STEP_PART_TIME_ENV)));
    }
    if frozen_count {
        return Err(err(CarStepEnvProblem::SleepWith(CAR_STEP_FROZEN_COUNT_ENV)));
    }
    Ok(m)
}

/// §36.34: [`crate::car_pad::CAR_STEP_PAD_ENV`] (trimmed; unset = off): an
/// integer `m` in `[1, 64]`; `1` is off and needs nothing. `2..=64` needs
/// a car step mode and no extra sub-steps.
fn pad_factor(
    get: &impl Fn(&str) -> Option<String>,
    mode: Option<CarStepMode>,
    extra: Option<u32>,
) -> Result<u32, CarStepEnvError> {
    let var = crate::car_pad::CAR_STEP_PAD_ENV;
    let Some(v) = get(var) else {
        return Ok(0);
    };
    let err = |problem| CarStepEnvError {
        var,
        value: v.clone(),
        problem,
    };
    let m = v
        .trim()
        .parse::<u32>()
        .ok()
        .filter(|m| (1..=crate::car_pad::MAX_PAD).contains(m))
        .ok_or_else(|| err(CarStepEnvProblem::Value))?;
    if m == 1 {
        return Ok(0);
    }
    if extra.is_some() {
        return Err(err(CarStepEnvProblem::PadWithExtra));
    }
    if mode.is_none() {
        return Err(err(CarStepEnvProblem::PadWithoutHook));
    }
    Ok(m)
}

/// §36.35: [`crate::substep_probe::CAR_STEP_WALK_ENV`] (trimmed, ASCII
/// case-insensitive; unset = `fast`): `fast` or `checked` (`true`). Any
/// value needs the census or two-rate stepping (`instrument`).
fn walk_setting(
    get: &impl Fn(&str) -> Option<String>,
    instrument: bool,
) -> Result<bool, CarStepEnvError> {
    let var = crate::substep_probe::CAR_STEP_WALK_ENV;
    let Some(v) = get(var) else {
        return Ok(false);
    };
    let err = |problem| CarStepEnvError {
        var,
        value: v.clone(),
        problem,
    };
    let t = v.trim();
    let checked = if t.eq_ignore_ascii_case("fast") {
        false
    } else if t.eq_ignore_ascii_case("checked") {
        true
    } else {
        return Err(err(CarStepEnvProblem::Value));
    };
    if !instrument {
        return Err(err(CarStepEnvProblem::WalkWithoutInstrument));
    }
    Ok(checked)
}

/// §36.32: an instrument toggle (`1` / `0`, trimmed; unset = off). `1`
/// needs a car step mode and no extra sub-steps.
fn probe_toggle(
    get: &impl Fn(&str) -> Option<String>,
    var: &'static str,
    mode: Option<CarStepMode>,
    extra: Option<u32>,
) -> Result<bool, CarStepEnvError> {
    let Some(v) = get(var) else {
        return Ok(false);
    };
    let err = |problem| CarStepEnvError {
        var,
        value: v.clone(),
        problem,
    };
    match v.trim() {
        "0" => Ok(false),
        "1" if extra.is_some() => Err(err(CarStepEnvProblem::ProbeWithExtra)),
        "1" if mode.is_none() => Err(err(CarStepEnvProblem::ProbeWithoutHook)),
        "1" => Ok(true),
        _ => Err(err(CarStepEnvProblem::Value)),
    }
}

/// §36.33: [`crate::two_rate::CAR_STEP_TWO_RATE_ENV`] (trimmed; unset =
/// off): `0`, `1` / `skip` (the skip rule), or a comma list of the classes
/// at the fine step (`queue`, `flow`, `still`; ASCII case-insensitive), or
/// (§36.36) `none`. Anything but `0` needs a split plan (the max, or a
/// split of 2 or more) and neither extra sub-steps nor the part timing.
///
/// §36.36: [`crate::two_rate::CAR_STEP_TWO_RATE_PARTS_ENV`] (the parts at
/// the fine step) is valid only with a class list or `none`; when it is
/// set the mode gains [`crate::two_rate::PARTS_FORM`] and the
/// [`crate::two_rate::COARSE_PARTS`] bits of the parts it does not list.
/// Unset with a class list: the mode is exactly the §36.33.7 mask (the old
/// form). Its value is checked first, then that it has a class list.
fn two_rate_toggle(
    get: &impl Fn(&str) -> Option<String>,
    mode: Option<CarStepMode>,
    extra: Option<u32>,
    part_time: bool,
) -> Result<(u32, u32), CarStepEnvError> {
    let var = crate::two_rate::CAR_STEP_TWO_RATE_ENV;
    let Some(v) = get(var) else {
        // §36.36: the parts setting alone is refused; §36.39 the pre-pass
        // setting and the flow share too.
        two_rate_parts(get, 0)?;
        two_rate_prepass(get, 0)?;
        two_rate_flow_min(get, 0)?;
        return Ok((0, 0));
    };
    let err = |problem| CarStepEnvError {
        var,
        value: v.clone(),
        problem,
    };
    let m = crate::two_rate::parse_mode(&v).ok_or_else(|| err(CarStepEnvProblem::Value))?;
    let parts = two_rate_parts(get, m)?;
    let prepass = two_rate_prepass(get, m | parts)?;
    let flow_min = two_rate_flow_min(get, m)?;
    if m == 0 {
        return Ok((0, 0));
    }
    if extra.is_some() {
        return Err(err(CarStepEnvProblem::TwoRateWithExtra));
    }
    if !mode.is_some_and(|m| m.splits()) {
        return Err(err(CarStepEnvProblem::TwoRateWithoutSplit));
    }
    if part_time {
        return Err(err(CarStepEnvProblem::TwoRateWithPartTime));
    }
    Ok((m | parts | prepass, flow_min))
}

/// §36.39: [`crate::two_rate::CAR_STEP_TWO_RATE_PREPASS_ENV`] for the
/// parsed two-rate mode `m` (with its part bits): `0` when unset or
/// `all`, else the pre-pass mode bits. The value is checked first; any
/// value needs a class mode; `walk` is refused with the pre-pass on the
/// coarse step ([`crate::two_rate::COARSE_PREPASS`]).
fn two_rate_prepass(get: &impl Fn(&str) -> Option<String>, m: u32) -> Result<u32, CarStepEnvError> {
    let var = crate::two_rate::CAR_STEP_TWO_RATE_PREPASS_ENV;
    let Some(v) = get(var) else {
        return Ok(0);
    };
    let err = |problem| CarStepEnvError {
        var,
        value: v.clone(),
        problem,
    };
    let bits = crate::two_rate::parse_prepass(&v).ok_or_else(|| err(CarStepEnvProblem::Value))?;
    if !crate::two_rate::is_classes(m) {
        return Err(err(CarStepEnvProblem::NeedsClasses));
    }
    if bits != 0 && m & crate::two_rate::COARSE_PREPASS != 0 {
        return Err(err(CarStepEnvProblem::PrepassWithCoarsePrepass));
    }
    Ok(bits)
}

/// §36.39: [`crate::two_rate::CAR_STEP_TWO_RATE_FLOW_MIN_ENV`] for the
/// parsed two-rate mode `m`: `0` when unset, else the threshold in
/// 1/10,000 ([`crate::two_rate::parse_flow_min`]). The value is checked
/// first; it needs a class mode.
fn two_rate_flow_min(
    get: &impl Fn(&str) -> Option<String>,
    m: u32,
) -> Result<u32, CarStepEnvError> {
    let var = crate::two_rate::CAR_STEP_TWO_RATE_FLOW_MIN_ENV;
    let Some(v) = get(var) else {
        return Ok(0);
    };
    let err = |problem| CarStepEnvError {
        var,
        value: v.clone(),
        problem,
    };
    let bp = crate::two_rate::parse_flow_min(&v).ok_or_else(|| err(CarStepEnvProblem::Value))?;
    if !crate::two_rate::is_classes(m) {
        return Err(err(CarStepEnvProblem::NeedsClasses));
    }
    Ok(bp)
}

/// §36.36: [`crate::two_rate::CAR_STEP_TWO_RATE_PARTS_ENV`] for the parsed
/// two-rate mode `m`: `0` when unset; otherwise its value
/// ([`crate::two_rate::parse_parts`]) as [`crate::two_rate::PARTS_FORM`]
/// plus the coarse part bits, valid only when `m` is a class mode.
fn two_rate_parts(get: &impl Fn(&str) -> Option<String>, m: u32) -> Result<u32, CarStepEnvError> {
    let var = crate::two_rate::CAR_STEP_TWO_RATE_PARTS_ENV;
    let Some(v) = get(var) else {
        return Ok(0);
    };
    let err = |problem| CarStepEnvError {
        var,
        value: v.clone(),
        problem,
    };
    let coarse = crate::two_rate::parse_parts(&v).ok_or_else(|| err(CarStepEnvProblem::Value))?;
    if !crate::two_rate::is_classes(m) {
        return Err(err(CarStepEnvProblem::PartsWithoutClasses));
    }
    Ok(crate::two_rate::PARTS_FORM | coarse)
}

/// The mode, and the §36.16 extra sub-steps and §36.17 skips / cull counter
/// when set (`off` without a mode). Without them this is exactly the mode's
/// own text.
impl core::fmt::Display for CarStepConfig {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match (self.mode, self.extra) {
            (None, _) => return f.write_str("off"),
            (Some(CarStepMode::Split(k)), Some(n)) => {
                write!(f, "split {k} + extra {n} x {EXTRA_STEP}")?;
            }
            (Some(m), _) => write!(f, "{m}")?,
        }
        // §36.17, only when set (the text above is unchanged otherwise).
        if self.skip != 0 {
            write!(f, " (extra pieces skip {})", GroupList(self.skip))?;
        }
        if self.cull_count {
            f.write_str(" + cull count")?;
        }
        // §36.32, only when set.
        if self.frozen_count {
            f.write_str(" + frozen count")?;
        }
        if self.part_time {
            f.write_str(" + part time")?;
        }
        if self.two_rate != 0 {
            write!(
                f,
                " + two-rate {}",
                crate::two_rate::ModeName(self.two_rate)
            )?;
            // §36.36, only in the new form.
            if self.two_rate & crate::two_rate::PARTS_FORM != 0 {
                write!(
                    f,
                    " (parts fine {})",
                    crate::two_rate::PartsName(self.two_rate)
                )?;
            }
            // §36.39, only when set.
            if self.two_rate & crate::two_rate::PREPASS_WALK != 0 {
                write!(
                    f,
                    " (pre-pass {})",
                    crate::two_rate::PrepassName(self.two_rate)
                )?;
            }
            if self.two_rate_flow_min != 0 {
                write!(
                    f,
                    " (flow min {})",
                    crate::two_rate::FlowMin(self.two_rate_flow_min)
                )?;
            }
        }
        // §36.40, only when set.
        if self.sleep != 0 {
            write!(f, " + sleep {}", crate::car_sleep::ModeName(self.sleep))?;
        }
        // §36.34, only when set.
        if self.padded() {
            write!(f, " + pad {}", self.pad)?;
        }
        Ok(())
    }
}

/// Why a call passed through to the original once.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum PassReason {
    /// Another vehicle instance (drone, boat): never touched.
    NotCar = 0,
    /// `SC13_CAR_STEP_SPLIT=1`: timing only.
    Timing = 1,
    /// One piece covers the frame (`k == 1`).
    OnePiece = 2,
    /// `dt` is NaN or infinite.
    NonFinite = 3,
    /// `dt <= 0`.
    NonPositive = 4,
    /// A piece would be at or below the engine floor.
    BelowFloor = 5,
    /// More than [`MAX_PIECES`] pieces needed, or a piece above `0.1`.
    TooLarge = 6,
    /// The kill switch is tripped.
    Tripped = 7,
    /// The feature is disarmed (quiesce, drain, no mode).
    Disarmed = 8,
    /// A check on `this` failed (unreadable, foreign vtable, no slot 63).
    CheckFailed = 9,
    /// The gate skipped planning (poisoned).
    Gate = 10,
    /// Planning panicked.
    Panic = 11,
    /// §36.14: the time budget brought `k` down to the engine minimum
    /// (the cap asked for more): the unmodded frame.
    Budget = 12,
    /// §36.16: the frame is too short for a clean extra sub-step test
    /// (`dt < 16 · n · EXTRA_STEP`, or a physics piece at or below the
    /// engine floor).
    ExtraSmall = 13,
    /// §36.16: `dt > 0.1`, where the engine runs its own pieces; extra
    /// sub-steps are not combined with them.
    ExtraLarge = 14,
    /// §36.27: an OFF block of the alternation; the frame would have been
    /// split (any mode, the budget or extra sub-steps) and runs the plain
    /// original instead.
    AltOff = 15,
}

/// Number of [`PassReason`]s.
pub const PASS_REASONS: usize = 16;

impl PassReason {
    /// All reasons, by index.
    pub const ALL: [Self; PASS_REASONS] = [
        Self::NotCar,
        Self::Timing,
        Self::OnePiece,
        Self::NonFinite,
        Self::NonPositive,
        Self::BelowFloor,
        Self::TooLarge,
        Self::Tripped,
        Self::Disarmed,
        Self::CheckFailed,
        Self::Gate,
        Self::Panic,
        Self::Budget,
        Self::ExtraSmall,
        Self::ExtraLarge,
        Self::AltOff,
    ];

    /// Short log name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::NotCar => "not_car",
            Self::Timing => "timing",
            Self::OnePiece => "one_piece",
            Self::NonFinite => "non_finite",
            Self::NonPositive => "non_positive",
            Self::BelowFloor => "below_floor",
            Self::TooLarge => "too_large",
            Self::Tripped => "tripped",
            Self::Disarmed => "disarmed",
            Self::CheckFailed => "check_failed",
            Self::Gate => "gate",
            Self::Panic => "panic",
            Self::Budget => "budget",
            Self::ExtraSmall => "extra_small",
            Self::ExtraLarge => "extra_large",
            Self::AltOff => "alt_off",
        }
    }
}

/// The pieces of one split frame: `k - 1` of `step`, then `last`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pieces {
    /// Number of pieces (`2..=MAX_PIECES`; `1..=MAX_SPLIT` for the physics
    /// pieces of a §36.16 extra sub-step frame).
    pub k: u32,
    /// Size of the first `k - 1` pieces (`dt / k`).
    pub step: f32,
    /// Size of the last piece (`dt - (k - 1) · step`).
    pub last: f32,
}

/// Engine sub-steps of an unsplit frame of `dt` (`ceil(dt / 0.1)`, at least
/// 1; `0` for a `dt` the engine does not step). An estimate: a tiny final
/// remainder is not stepped by the engine.
///
/// §36.28: the same value as `ceil(dt / 0.1)` in `f64` with the saturating
/// `as u32` (kept as the test reference `engine_steps_ref`) for every
/// input, without the C runtime's `ceil` (x87 on i686): the quotient's
/// integer part by an `f64 -> i32` truncation (SSE2 `cvttsd2si`), plus one
/// when the quotient is above it.
#[must_use]
pub fn engine_steps(dt: f32) -> u32 {
    if !dt.is_finite() || dt <= 0.0 {
        return 0;
    }
    ceil_u32(f64::from(dt) / f64::from(ENGINE_MAX_STEP)).max(1)
}

/// `(floor(q), floor(q) as f64)` for `0 <= q < 2^32`, by `f64 -> i32`
/// truncations only (SSE2 `cvttsd2si` / `cvtsi2sd`; no libm call, no
/// x87). Above `2^31`, `2^31` is taken off first (exact: both are in
/// `[2^31, 2^32)`, so the difference is on q's own grid) so the
/// truncation always fits an `i32`.
#[inline]
fn floor_u32(q: f64) -> (u32, f64) {
    /// `2^31`.
    const HALF: f64 = 2_147_483_648.0;
    let (base, base_f, r) = if q >= HALF {
        (1u32 << 31, HALF, q - HALF)
    } else {
        (0, 0.0, q)
    };
    // `0 <= r < 2^31`: the truncation is `floor(r)`, exact in `f64`.
    let t = r as i32;
    (base + t.cast_unsigned(), base_f + f64::from(t))
}

/// `ceil(q) as u32` for a finite `q > 0` (saturating at `u32::MAX`), by
/// [`floor_u32`] and one compare.
#[inline]
fn ceil_u32(q: f64) -> u32 {
    if q >= f64::from(u32::MAX) {
        // ceil(q) >= u32::MAX: the saturating cast's value.
        return u32::MAX;
    }
    // `q < 2^32 - 1`, so `floor(q) <= 2^32 - 2` and the `+ 1` fits.
    let (t, t_f) = floor_u32(q);
    t + u32::from(t_f < q)
}

/// `x as u64` (Rust's saturating cast: NaN and below 1 give 0, `2^64` and
/// above `u64::MAX`) without the x87 `fistp` the i686 cast compiles to:
/// the high and low 32-bit halves by [`floor_u32`] (§36.28, the
/// `step_micro` total of [`CarStepStats::record`]).
#[inline]
#[must_use]
pub fn trunc_u64(x: f64) -> u64 {
    /// `2^32`.
    const TWO32: f64 = 4_294_967_296.0;
    /// `2^64`.
    const TWO64: f64 = 18_446_744_073_709_551_616.0;
    if x.is_nan() || x < 1.0 {
        return 0;
    }
    if x >= TWO64 {
        return u64::MAX;
    }
    // `1 <= x < 2^64`: `x / 2^32` is exact (a power of two) and below
    // `2^32`; `x - hi * 2^32` is exact and in `[0, 2^32)`.
    let (hi, hi_f) = floor_u32(x / TWO32);
    let (lo, _) = floor_u32(x - hi_f * TWO32);
    (u64::from(hi) << 32) | u64::from(lo)
}

/// The pre-§36.28 [`engine_steps`] (the libm `ceil`): the reference of the
/// equality test.
#[cfg(test)]
fn engine_steps_ref(dt: f32) -> u32 {
    if !dt.is_finite() || dt <= 0.0 {
        return 0;
    }
    ((f64::from(dt) / f64::from(ENGINE_MAX_STEP)).ceil() as u32).max(1)
}

/// The split of one frame of `dt` under `mode`, or why it passes through.
/// Pure, portable, allocation-free.
///
/// # Errors
/// The [`PassReason`] when the frame must run the original once.
pub fn split_pieces(dt: f32, mode: CarStepMode) -> Result<Pieces, PassReason> {
    let (k, _) = piece_counts(dt, mode)?;
    pieces_of(dt, k)
}

/// The piece count `mode` asks for and the engine minimum `ceil(dt / 0.1)`
/// (`(k_want, k_min)`, `k_want >= k_min >= 1`), or why the frame passes
/// through. The first half of [`split_pieces`].
///
/// # Errors
/// [`PassReason::NonFinite`], [`PassReason::NonPositive`],
/// [`PassReason::TooLarge`] (more than [`MAX_PIECES`] engine pieces),
/// [`PassReason::Timing`], or [`PassReason::CheckFailed`] for a bad `h`.
pub fn piece_counts(dt: f32, mode: CarStepMode) -> Result<(u32, u32), PassReason> {
    if !dt.is_finite() {
        return Err(PassReason::NonFinite);
    }
    if dt <= 0.0 {
        return Err(PassReason::NonPositive);
    }
    let dt64 = f64::from(dt);
    let k_min = (dt64 / f64::from(ENGINE_MAX_STEP)).ceil();
    if k_min > f64::from(MAX_PIECES) {
        return Err(PassReason::TooLarge);
    }
    // `k_min` is in `[1, MAX_PIECES]`.
    let k_min = (k_min as u32).max(1);
    let k_cfg = match mode {
        CarStepMode::Split(n) if n <= 1 => return Err(PassReason::Timing),
        CarStepMode::Split(n) => n.min(MAX_PIECES),
        CarStepMode::MaxStep(h) if h.is_finite() && h > 0.0 => {
            let k = (dt64 / f64::from(h)).ceil();
            if k >= f64::from(MAX_PIECES) {
                MAX_PIECES
            } else {
                (k as u32).max(1)
            }
        }
        CarStepMode::MaxStep(_) => return Err(PassReason::CheckFailed),
    };
    Ok((k_cfg.max(k_min), k_min))
}

/// `k` pieces of a valid `dt` (the second half of [`split_pieces`]).
fn pieces_of(dt: f32, k: u32) -> Result<Pieces, PassReason> {
    let mut k = k;
    if k <= 1 {
        return Err(PassReason::OnePiece);
    }
    let dt64 = f64::from(dt);
    let piece = |k: u32| (dt64 / f64::from(k)) as f32;
    let mut step = piece(k);
    // Rounding guard: no piece above the engine's own ceiling.
    while step > ENGINE_MAX_STEP && k < MAX_PIECES {
        k += 1;
        step = piece(k);
    }
    let last = (dt64 - f64::from(step) * f64::from(k - 1)) as f32;
    if step > ENGINE_MAX_STEP || last > ENGINE_MAX_STEP || !last.is_finite() {
        return Err(PassReason::TooLarge);
    }
    if step <= ENGINE_MIN_STEP || last <= ENGINE_MIN_STEP {
        return Err(PassReason::BelowFloor);
    }
    Ok(Pieces { k, step, last })
}

/// The physics pieces of one §36.16 extra sub-step frame: `k` pieces of
/// `(dt - n · EXTRA_STEP) / k`, the last one taking the remainder, so that
/// the physics pieces plus `n` pieces of [`EXTRA_STEP`] add back to `dt`
/// (the remainder is computed in `f64` and rounded once, as in
/// [`split_pieces`]). `k = 1` is one physics piece. Pure, portable,
/// allocation-free.
///
/// # Errors
/// [`PassReason::NonFinite`], [`PassReason::NonPositive`],
/// [`PassReason::ExtraLarge`] (`dt > 0.1`: the engine minimum applies),
/// [`PassReason::ExtraSmall`] (`dt < 16 · n · EXTRA_STEP`, or a physics
/// piece at or below the engine floor), or [`PassReason::CheckFailed`] for
/// `k` or `n` out of range.
pub fn extra_pieces(dt: f32, k: u32, n: u32) -> Result<Pieces, PassReason> {
    if !dt.is_finite() {
        return Err(PassReason::NonFinite);
    }
    if dt <= 0.0 {
        return Err(PassReason::NonPositive);
    }
    if !(1..=MAX_SPLIT).contains(&k) || !(1..=MAX_EXTRA).contains(&n) {
        return Err(PassReason::CheckFailed);
    }
    if dt > ENGINE_MAX_STEP {
        return Err(PassReason::ExtraLarge);
    }
    let dt64 = f64::from(dt);
    let tail = f64::from(n) * f64::from(EXTRA_STEP);
    if dt64 < EXTRA_FRAME_FACTOR * tail {
        return Err(PassReason::ExtraSmall);
    }
    let physics = dt64 - tail;
    let step = (physics / f64::from(k)) as f32;
    let last = (physics - f64::from(step) * f64::from(k - 1)) as f32;
    if step > ENGINE_MAX_STEP || last > ENGINE_MAX_STEP || !last.is_finite() {
        return Err(PassReason::ExtraLarge);
    }
    if step <= ENGINE_MIN_STEP || last <= ENGINE_MIN_STEP {
        return Err(PassReason::ExtraSmall);
    }
    Ok(Pieces { k, step, last })
}

/// What the slot-37 replacement does with one call.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PlanKind {
    /// The original once, bit-exact `dt`.
    Pass(PassReason),
    /// Slot 63 once through `cost_fn`, then the pieces, then `extra`
    /// sub-steps of [`EXTRA_STEP`].
    Split {
        /// The (physics) pieces.
        pieces: Pieces,
        /// `[[this] + 0xFC]`: the object's own slot-63 function.
        cost_fn: u32,
        /// §36.16 extra sub-steps after the pieces (`0` without
        /// [`CAR_STEP_EXTRA_ENV`]).
        extra: u32,
    },
}

/// One planned call.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CarStepPlan {
    /// `true` if `this` is the cartraffic instance (timed and counted).
    pub car: bool,
    /// The action.
    pub kind: PlanKind,
}

impl CarStepPlan {
    /// A pass-through.
    #[must_use]
    pub const fn pass(car: bool, reason: PassReason) -> Self {
        Self {
            car,
            kind: PlanKind::Pass(reason),
        }
    }

    /// Runs the plan: the original once, or slot 63 once, the pieces and
    /// the §36.16 extra sub-steps (if any).
    ///
    /// Never inlined: the slot-37 stub and the x86 round-trip test then
    /// execute the same machine code for a given [`CarStepCalls`] type.
    #[inline(never)]
    pub fn run(&self, dt: f32, calls: &mut impl CarStepCalls) {
        match self.kind {
            PlanKind::Pass(_) => calls.original(dt),
            PlanKind::Split {
                pieces,
                cost_fn,
                extra,
            } => {
                calls.cost(cost_fn);
                for _ in 1..pieces.k {
                    calls.substep(pieces.step);
                }
                calls.substep(pieces.last);
                for _ in 0..extra {
                    calls.extra_substep(EXTRA_STEP);
                }
            }
        }
    }
}

/// The game calls of one slot-37 call (live: `runtime::x86`).
pub trait CarStepCalls {
    /// The original `0x7368e0(this, dt)`.
    fn original(&mut self, dt: f32);
    /// The object's slot-63 function `cost_fn(this)`.
    fn cost(&mut self, cost_fn: u32);
    /// One sub-step: `[this + 0x29c] = h`, `0x736080(this)`,
    /// `[this + 0x2a0] = [this + 0x29c]`.
    fn substep(&mut self, h: f32);
    /// One §36.16 extra sub-step: the same game calls as
    /// [`Self::substep`], timed apart (the default does exactly
    /// [`Self::substep`]).
    fn extra_substep(&mut self, h: f32) {
        self.substep(h);
    }
}

/// Wall time of one slot-37 call, by part.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CallTimes {
    /// The original (pass-through).
    pub whole_ns: u64,
    /// Slot 63 (split).
    pub cost_ns: u64,
    /// All physics sub-steps (split).
    pub substep_ns: u64,
    /// §36.16 extra sub-steps (split; `0` without them).
    pub extra_ns: u64,
}

/// Lock-free car step counters (atomics only; the hot path records here).
#[derive(Debug)]
pub struct CarStepStats {
    car_calls: AtomicU64,
    other_calls: AtomicU64,
    split_frames: AtomicU64,
    substeps: AtomicU64,
    pass: [AtomicU64; PASS_REASONS],
    panics: AtomicU64,
    whole_ns: AtomicU64,
    cost_ns: AtomicU64,
    substep_ns: AtomicU64,
    pass_frames: AtomicU64,
    step_micro: AtomicU64,
    step_bins: [AtomicU64; DT_BINS],
    max_k: AtomicU32,
    budget_frames: AtomicU64,
    budget_limited: AtomicU64,
    budget_want: AtomicU64,
    budget_run: AtomicU64,
    floor_limited: AtomicU64,
    floor_under: AtomicU64,
    floor_w: AtomicU64,
    floor_w_cpu: AtomicU64,
    floor_cpu_fail: AtomicU64,
    extra_frames: AtomicU64,
    extra_substeps: AtomicU64,
    extra_physics: AtomicU64,
    extra_ns: AtomicU64,
    skips: [AtomicU64; GROUPS],
    cull: [AtomicU64; CULL_KINDS * CULL_CELLS_N],
    cull_skipped: AtomicU64,
}

/// §36.17: cull counter piece kinds (`0` physics pieces and pass-through
/// frames, `1` extra pieces).
pub const CULL_KINDS: usize = 2;

/// §36.17: one piece kind's gridlock-cull counts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CullCounts {
    /// Calls of `0x89daa0` (#19).
    pub calls: u64,
    /// Of those, calls that delivered at least one car.
    pub delivering: u64,
    /// Cars delivered (sum of `eax`).
    pub cars: u64,
    /// Calls whose `eax` was implausible (not added to `cars`).
    pub odd: u64,
}

impl Default for CarStepStats {
    fn default() -> Self {
        Self::new()
    }
}

/// Plain copy of [`CarStepStats`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CarStepSnapshot {
    /// Calls of the cartraffic instance (= its frames).
    pub car_calls: u64,
    /// Calls of other instances (passed through, not timed).
    pub other_calls: u64,
    /// Cartraffic frames run split.
    pub split_frames: u64,
    /// Car sub-steps: `k` per split frame, the engine's own
    /// [`engine_steps`] estimate per pass-through frame.
    pub substeps: u64,
    /// Pass-throughs by [`PassReason`] index (all instances).
    pub pass: [u64; PASS_REASONS],
    /// Planning panics.
    pub panics: u64,
    /// Wall ns of the original slot 37 in cartraffic pass-through frames.
    pub whole_ns: u64,
    /// Wall ns of slot 63 in split frames.
    pub cost_ns: u64,
    /// Wall ns of the sub-steps in split frames.
    pub substep_ns: u64,
    /// Cartraffic pass-through frames that were timed.
    pub pass_frames: u64,
    /// Sum over cartraffic frames of the effective step (`dt / sub-steps`),
    /// in millionths.
    pub step_micro: u64,
    /// Histogram of the effective step (`frame_profile::DT_BIN_EDGES`).
    pub step_bins: [u64; DT_BINS],
    /// Largest `k` run.
    pub max_k: u32,
    /// §36.14: cartraffic frames planned under the time budget (`0`
    /// without [`CAR_STEP_SHARE_ENV`]).
    pub budget_frames: u64,
    /// Of those, frames the budget ran with fewer pieces than the cap
    /// asked for (including [`PassReason::Budget`]).
    pub budget_limited: u64,
    /// Sum of the pieces the cap asked for (`k_want`).
    pub budget_want: u64,
    /// Sum of the pieces run (`k`; engine steps for a pass-through).
    pub budget_run: u64,
    /// §36.38: budgeted frames the floor rule limited (`0` without
    /// [`CAR_STEP_FLOOR_FPS_ENV`]).
    pub floor_limited: u64,
    /// §36.38: budgeted frames with `k_fit = 0` because the game was under
    /// the floor.
    pub floor_under: u64,
    /// §36.38: `W_min` samples.
    pub floor_w: u64,
    /// §36.38: of those, samples from the CPU estimate.
    pub floor_w_cpu: u64,
    /// §36.38: frames whose CPU estimate failed (absent for the frame).
    pub floor_cpu_fail: u64,
    /// §36.16: cartraffic frames run with extra sub-steps (`0` without
    /// [`CAR_STEP_EXTRA_ENV`]).
    pub extra_frames: u64,
    /// §36.16: extra sub-steps run (not in [`Self::substeps`]).
    pub extra_substeps: u64,
    /// §36.16: physics sub-steps of those frames (in [`Self::substeps`]).
    pub extra_physics: u64,
    /// §36.16: wall ns of the extra sub-steps (not in
    /// [`Self::substep_ns`]).
    pub extra_ns: u64,
    /// §36.17: calls skipped on extra pieces, per
    /// [`crate::substep_skip::SkipGroup`] index.
    pub skips: [u64; GROUPS],
    /// §36.17: cull counter cells, `kind * 4 + cell` (kinds: physics,
    /// extra; cells: calls, delivering calls, cars, odd); see
    /// [`Self::cull_counts`].
    pub cull: [u64; CULL_KINDS * CULL_CELLS_N],
    /// §36.35.8: cull calls skipped by two-rate stepping (counted only with
    /// the cull counter).
    pub cull_skipped: u64,
}

impl CarStepSnapshot {
    /// Counters accumulated since `base` (saturating; `max_k` is the
    /// whole-run value).
    #[must_use]
    pub fn since(&self, base: &Self) -> Self {
        let mut pass = [0u64; PASS_REASONS];
        for ((d, a), b) in pass.iter_mut().zip(&self.pass).zip(&base.pass) {
            *d = a.saturating_sub(*b);
        }
        let mut step_bins = [0u64; DT_BINS];
        for ((d, a), b) in step_bins
            .iter_mut()
            .zip(&self.step_bins)
            .zip(&base.step_bins)
        {
            *d = a.saturating_sub(*b);
        }
        let mut skips = [0u64; GROUPS];
        for ((d, a), b) in skips.iter_mut().zip(&self.skips).zip(&base.skips) {
            *d = a.saturating_sub(*b);
        }
        let mut cull = [0u64; CULL_KINDS * CULL_CELLS_N];
        for ((d, a), b) in cull.iter_mut().zip(&self.cull).zip(&base.cull) {
            *d = a.saturating_sub(*b);
        }
        Self {
            car_calls: self.car_calls.saturating_sub(base.car_calls),
            other_calls: self.other_calls.saturating_sub(base.other_calls),
            split_frames: self.split_frames.saturating_sub(base.split_frames),
            substeps: self.substeps.saturating_sub(base.substeps),
            pass,
            panics: self.panics.saturating_sub(base.panics),
            whole_ns: self.whole_ns.saturating_sub(base.whole_ns),
            cost_ns: self.cost_ns.saturating_sub(base.cost_ns),
            substep_ns: self.substep_ns.saturating_sub(base.substep_ns),
            pass_frames: self.pass_frames.saturating_sub(base.pass_frames),
            step_micro: self.step_micro.saturating_sub(base.step_micro),
            step_bins,
            max_k: self.max_k,
            budget_frames: self.budget_frames.saturating_sub(base.budget_frames),
            budget_limited: self.budget_limited.saturating_sub(base.budget_limited),
            budget_want: self.budget_want.saturating_sub(base.budget_want),
            budget_run: self.budget_run.saturating_sub(base.budget_run),
            floor_limited: self.floor_limited.saturating_sub(base.floor_limited),
            floor_under: self.floor_under.saturating_sub(base.floor_under),
            floor_w: self.floor_w.saturating_sub(base.floor_w),
            floor_w_cpu: self.floor_w_cpu.saturating_sub(base.floor_w_cpu),
            floor_cpu_fail: self.floor_cpu_fail.saturating_sub(base.floor_cpu_fail),
            extra_frames: self.extra_frames.saturating_sub(base.extra_frames),
            extra_substeps: self.extra_substeps.saturating_sub(base.extra_substeps),
            extra_physics: self.extra_physics.saturating_sub(base.extra_physics),
            extra_ns: self.extra_ns.saturating_sub(base.extra_ns),
            skips,
            cull,
            cull_skipped: self.cull_skipped.saturating_sub(base.cull_skipped),
        }
    }

    /// §36.17: the cull counts of piece kind `kind` (`0` physics pieces
    /// and pass-through frames, `1` extra pieces; zeros for another kind).
    #[must_use]
    pub fn cull_counts(&self, kind: usize) -> CullCounts {
        let c = |i: usize| {
            self.cull
                .get(kind * CULL_CELLS_N + i)
                .copied()
                .filter(|_| kind < CULL_KINDS)
                .unwrap_or(0)
        };
        CullCounts {
            calls: c(0),
            delivering: c(1),
            cars: c(2),
            odd: c(3),
        }
    }

    /// All pass-throughs.
    #[must_use]
    pub fn pass_total(&self) -> u64 {
        self.pass.iter().sum()
    }

    /// Wall ns of the car step: the sub-steps (physics and §36.16 extra)
    /// plus slot 63 of split frames and the whole original of pass-through
    /// frames.
    #[must_use]
    pub fn car_ns(&self) -> u64 {
        self.whole_ns
            .saturating_add(self.cost_ns)
            .saturating_add(self.substep_ns)
            .saturating_add(self.extra_ns)
    }

    /// §36.16: extra sub-steps per cartraffic frame.
    #[must_use]
    pub fn extra_per_frame(&self) -> f64 {
        ratio(self.extra_substeps as f64, self.car_calls)
    }

    /// §36.16: wall µs of one extra sub-step (the fixed per-call cost of
    /// `0x736080`: the cars barely move).
    #[must_use]
    pub fn extra_us_per_call(&self) -> f64 {
        ratio(self.extra_ns as f64 / 1e3, self.extra_substeps)
    }

    /// §36.16: wall µs of one physics sub-step in split frames. Exact when
    /// every split frame ran extra sub-steps (the setting is on for the
    /// whole session).
    #[must_use]
    pub fn physics_us_per_call(&self) -> f64 {
        ratio(self.substep_ns as f64 / 1e3, self.extra_physics)
    }

    /// Mean effective car step per cartraffic frame.
    #[must_use]
    pub fn step_mean(&self) -> f64 {
        ratio(self.step_micro as f64 / 1e6, self.car_calls)
    }

    /// Mean car sub-steps per cartraffic frame.
    #[must_use]
    pub fn substeps_per_frame(&self) -> f64 {
        ratio(self.substeps as f64, self.car_calls)
    }

    /// §36.14: mean pieces the cap asked for per budgeted frame.
    #[must_use]
    pub fn want_mean(&self) -> f64 {
        ratio(self.budget_want as f64, self.budget_frames)
    }

    /// §36.14: mean pieces run per budgeted frame.
    #[must_use]
    pub fn run_mean(&self) -> f64 {
        ratio(self.budget_run as f64, self.budget_frames)
    }

    /// §36.14: budget-limited frames as a percentage of budgeted frames.
    #[must_use]
    pub fn limited_pct(&self) -> f64 {
        ratio(self.budget_limited as f64 * 100.0, self.budget_frames)
    }
}

fn ratio(x: f64, n: u64) -> f64 {
    if n == 0 { 0.0 } else { x / n as f64 }
}

/// `c += v` (relaxed). The one place a 64-bit atomic add is compiled for
/// the car step and frame counters: on i686 it is a `lock cmpxchg8b` loop,
/// and keeping a single out-of-line copy keeps that loop away from the
/// optimiser's block merging (see [`CarStepStats::record`]).
#[inline(never)]
pub fn add64(c: &AtomicU64, v: u64) {
    c.fetch_add(v, Ordering::Relaxed);
}

impl CarStepStats {
    /// Zeroed counters.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            car_calls: AtomicU64::new(0),
            other_calls: AtomicU64::new(0),
            split_frames: AtomicU64::new(0),
            substeps: AtomicU64::new(0),
            pass: [const { AtomicU64::new(0) }; PASS_REASONS],
            panics: AtomicU64::new(0),
            whole_ns: AtomicU64::new(0),
            cost_ns: AtomicU64::new(0),
            substep_ns: AtomicU64::new(0),
            pass_frames: AtomicU64::new(0),
            step_micro: AtomicU64::new(0),
            step_bins: [const { AtomicU64::new(0) }; DT_BINS],
            max_k: AtomicU32::new(0),
            budget_frames: AtomicU64::new(0),
            budget_limited: AtomicU64::new(0),
            budget_want: AtomicU64::new(0),
            budget_run: AtomicU64::new(0),
            floor_limited: AtomicU64::new(0),
            floor_under: AtomicU64::new(0),
            floor_w: AtomicU64::new(0),
            floor_w_cpu: AtomicU64::new(0),
            floor_cpu_fail: AtomicU64::new(0),
            extra_frames: AtomicU64::new(0),
            extra_substeps: AtomicU64::new(0),
            extra_physics: AtomicU64::new(0),
            extra_ns: AtomicU64::new(0),
            skips: [const { AtomicU64::new(0) }; GROUPS],
            cull: [const { AtomicU64::new(0) }; CULL_KINDS * CULL_CELLS_N],
            cull_skipped: AtomicU64::new(0),
        }
    }

    /// Records one call of `dt` run as `plan`, with its wall times. Never
    /// panics, never allocates.
    ///
    /// Never inlined, and every 64-bit add goes through [`add64`]. The
    /// i686 gate found the copy inlined into the slot-37 stub (rustc
    /// 1.100.1, release) loading the expected value of `pass[r]` and then
    /// running its `lock cmpxchg8b` on `step_bins[r]`: the pass counters
    /// stayed 0 and the histogram took their counts. Two similar indexed
    /// 64-bit atomic adds in one function are what that build got wrong, so
    /// this function keeps exactly one copy of itself and no inline
    /// `cmpxchg8b` loop at all.
    #[inline(never)]
    pub fn record(&self, plan: &CarStepPlan, dt: f32, t: CallTimes) {
        let add = add64;
        if let PlanKind::Pass(r) = plan.kind
            && let Some(c) = self.pass.get(r as usize)
        {
            add(c, 1);
        }
        if !plan.car {
            add(&self.other_calls, 1);
            return;
        }
        add(&self.car_calls, 1);
        let (n, step) = match plan.kind {
            PlanKind::Split { pieces, extra, .. } => {
                add(&self.split_frames, 1);
                add(&self.cost_ns, t.cost_ns);
                add(&self.substep_ns, t.substep_ns);
                self.max_k.fetch_max(pieces.k, Ordering::Relaxed);
                if extra > 0 {
                    self.record_extra(pieces.k, extra, t.extra_ns);
                }
                (pieces.k, pieces.step)
            }
            PlanKind::Pass(_) => {
                add(&self.pass_frames, 1);
                add(&self.whole_ns, t.whole_ns);
                let n = engine_steps(dt);
                (n, if n == 0 { 0.0 } else { dt / n as f32 })
            }
        };
        add(&self.substeps, u64::from(n));
        if n > 0 && step.is_finite() && step > 0.0 {
            // `step` is finite and positive; §36.28: the saturating cast
            // without x87 (`trunc_u64`).
            add(&self.step_micro, trunc_u64(f64::from(step) * 1e6));
            if let Some(b) = self.step_bins.get(dt_bin(step)) {
                add(b, 1);
            }
        }
    }

    /// §36.16: records the extra sub-steps of one split frame (`k` physics
    /// pieces, `extra` extra sub-steps, their wall ns). Never inlined;
    /// every 64-bit add goes through [`add64`] (see [`Self::record`]).
    #[inline(never)]
    pub fn record_extra(&self, k: u32, extra: u32, ns: u64) {
        add64(&self.extra_frames, 1);
        add64(&self.extra_substeps, u64::from(extra));
        add64(&self.extra_physics, u64::from(k));
        add64(&self.extra_ns, ns);
    }

    /// §36.17: folds one frame's stub cells (skipped calls per group, cull
    /// counts per piece kind) into the 64-bit counters. Never inlined;
    /// every 64-bit add goes through [`add64`] (see [`Self::record`]), and
    /// zero cells add nothing.
    #[inline(never)]
    pub fn record_cells(&self, c: &Cells) {
        for (d, v) in self.skips.iter().zip(c.skip) {
            if v != 0 {
                add64(d, u64::from(v));
            }
        }
        for (d, v) in self.cull.iter().zip(c.cull.iter().flatten()) {
            if *v != 0 {
                add64(d, u64::from(*v));
            }
        }
        if c.cull_skipped != 0 {
            add64(&self.cull_skipped, u64::from(c.cull_skipped));
        }
    }

    /// Records a caught planning panic.
    pub fn record_panic(&self) {
        add64(&self.panics, 1);
    }

    /// §36.14: records one budgeted cartraffic frame (`want` pieces asked
    /// for, `run` run, `limited` if the budget lowered the count). Never
    /// inlined; every 64-bit add goes through [`add64`] (see
    /// [`Self::record`]).
    #[inline(never)]
    pub fn record_budget(&self, want: u32, run: u32, limited: bool) {
        add64(&self.budget_frames, 1);
        add64(&self.budget_want, u64::from(want));
        add64(&self.budget_run, u64::from(run));
        if limited {
            add64(&self.budget_limited, 1);
        }
    }

    /// §36.38: records one cartraffic frame under a floor: the plan's
    /// floor flags ([`BudgetedPlan::floor`]) and what the estimators took.
    /// Never inlined; every 64-bit add goes through [`add64`] (see
    /// [`Self::record`]).
    #[inline(never)]
    pub fn record_floor(&self, flags: u8, obs: crate::car_budget::FloorObs) {
        if flags & FLOOR_LIMITED != 0 {
            add64(&self.floor_limited, 1);
        }
        if flags & FLOOR_UNDER != 0 {
            add64(&self.floor_under, 1);
        }
        if obs.w {
            add64(&self.floor_w, 1);
        }
        if obs.cpu {
            add64(&self.floor_w_cpu, 1);
        }
        if obs.cpu_fail {
            add64(&self.floor_cpu_fail, 1);
        }
    }

    /// Current values (each read independently).
    #[must_use]
    pub fn snapshot(&self) -> CarStepSnapshot {
        let l = |c: &AtomicU64| c.load(Ordering::Relaxed);
        let mut pass = [0u64; PASS_REASONS];
        for (d, c) in pass.iter_mut().zip(&self.pass) {
            *d = l(c);
        }
        let mut step_bins = [0u64; DT_BINS];
        for (d, c) in step_bins.iter_mut().zip(&self.step_bins) {
            *d = l(c);
        }
        let mut skips = [0u64; GROUPS];
        for (d, c) in skips.iter_mut().zip(&self.skips) {
            *d = l(c);
        }
        let mut cull = [0u64; CULL_KINDS * CULL_CELLS_N];
        for (d, c) in cull.iter_mut().zip(&self.cull) {
            *d = l(c);
        }
        CarStepSnapshot {
            car_calls: l(&self.car_calls),
            other_calls: l(&self.other_calls),
            split_frames: l(&self.split_frames),
            substeps: l(&self.substeps),
            pass,
            panics: l(&self.panics),
            whole_ns: l(&self.whole_ns),
            cost_ns: l(&self.cost_ns),
            substep_ns: l(&self.substep_ns),
            pass_frames: l(&self.pass_frames),
            step_micro: l(&self.step_micro),
            step_bins,
            max_k: self.max_k.load(Ordering::Relaxed),
            budget_frames: l(&self.budget_frames),
            budget_limited: l(&self.budget_limited),
            budget_want: l(&self.budget_want),
            budget_run: l(&self.budget_run),
            floor_limited: l(&self.floor_limited),
            floor_under: l(&self.floor_under),
            floor_w: l(&self.floor_w),
            floor_w_cpu: l(&self.floor_w_cpu),
            floor_cpu_fail: l(&self.floor_cpu_fail),
            extra_frames: l(&self.extra_frames),
            extra_substeps: l(&self.extra_substeps),
            extra_physics: l(&self.extra_physics),
            extra_ns: l(&self.extra_ns),
            skips,
            cull,
            cull_skipped: l(&self.cull_skipped),
        }
    }

    /// Zeroes every counter.
    pub fn reset(&self) {
        for c in [
            &self.car_calls,
            &self.other_calls,
            &self.split_frames,
            &self.substeps,
            &self.panics,
            &self.whole_ns,
            &self.cost_ns,
            &self.substep_ns,
            &self.pass_frames,
            &self.step_micro,
            &self.budget_frames,
            &self.budget_limited,
            &self.budget_want,
            &self.budget_run,
            &self.floor_limited,
            &self.floor_under,
            &self.floor_w,
            &self.floor_w_cpu,
            &self.floor_cpu_fail,
            &self.extra_frames,
            &self.extra_substeps,
            &self.extra_physics,
            &self.extra_ns,
            &self.cull_skipped,
        ] {
            c.store(0, Ordering::Relaxed);
        }
        for c in self
            .pass
            .iter()
            .chain(&self.step_bins)
            .chain(&self.skips)
            .chain(&self.cull)
        {
            c.store(0, Ordering::Relaxed);
        }
        self.max_k.store(0, Ordering::Relaxed);
    }
}

const MODE_NONE: u8 = 0;
const MODE_SPLIT: u8 = 1;
const MODE_MAX: u8 = 2;

/// Arm state, mode, verified layout and counters of the slot-37 stub.
#[derive(Debug)]
pub struct CarStep {
    armed: AtomicBool,
    mode_kind: AtomicU8,
    mode_bits: AtomicU32,
    vehicle_vtable: AtomicU32,
    handler_offset: AtomicU32,
    car_handler: AtomicU32,
    cost_slot_offset: AtomicU32,
    substep_va: AtomicU32,
    h_offset: AtomicU32,
    last_h_offset: AtomicU32,
    extra: AtomicU32,
    /// Counters.
    pub stats: CarStepStats,
    /// §36.14 time budget (share and estimators; off unless bound).
    pub budget: CarBudget,
}

impl Default for CarStep {
    fn default() -> Self {
        Self::new()
    }
}

impl CarStep {
    /// Disarmed, unbound, no mode.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            armed: AtomicBool::new(false),
            mode_kind: AtomicU8::new(MODE_NONE),
            mode_bits: AtomicU32::new(0),
            vehicle_vtable: AtomicU32::new(0),
            handler_offset: AtomicU32::new(0),
            car_handler: AtomicU32::new(0),
            cost_slot_offset: AtomicU32::new(0),
            substep_va: AtomicU32::new(0),
            h_offset: AtomicU32::new(0),
            last_h_offset: AtomicU32::new(0),
            extra: AtomicU32::new(0),
            stats: CarStepStats::new(),
            budget: CarBudget::new(),
        }
    }

    /// Binds the verified target and the mode (before the slot is patched;
    /// does not arm). Clears the §36.16 extra sub-steps
    /// ([`Self::bind_extra`] sets them).
    pub fn bind(&self, r: &ResolvedCarStep, mode: CarStepMode) {
        self.extra.store(0, Ordering::Relaxed);
        self.vehicle_vtable
            .store(r.vehicle_vtable, Ordering::Relaxed);
        self.handler_offset
            .store(r.handler_offset, Ordering::Relaxed);
        self.car_handler.store(r.car_handler, Ordering::Relaxed);
        self.cost_slot_offset
            .store(r.layout.cost_slot_offset, Ordering::Relaxed);
        self.substep_va
            .store(r.layout.substep_va, Ordering::Relaxed);
        self.h_offset.store(r.layout.h_offset, Ordering::Relaxed);
        self.last_h_offset
            .store(r.layout.last_h_offset, Ordering::Relaxed);
        let (kind, bits) = match mode {
            CarStepMode::Split(k) => (MODE_SPLIT, k),
            CarStepMode::MaxStep(h) => (MODE_MAX, h.to_bits()),
        };
        self.mode_bits.store(bits, Ordering::Relaxed);
        self.mode_kind.store(kind, Ordering::Release);
    }

    /// The bound mode.
    #[must_use]
    pub fn mode(&self) -> Option<CarStepMode> {
        let bits = self.mode_bits.load(Ordering::Relaxed);
        match self.mode_kind.load(Ordering::Acquire) {
            MODE_SPLIT => Some(CarStepMode::Split(bits)),
            MODE_MAX => Some(CarStepMode::MaxStep(f32::from_bits(bits))),
            _ => None,
        }
    }

    /// §36.16: binds `n` extra sub-steps per frame (`0` = off; call after
    /// [`Self::bind`] and before [`Self::arm`]). Only a
    /// [`CarStepMode::Split`] mode runs them; with another mode, or `n`
    /// above [`MAX_EXTRA`], every car frame passes through
    /// ([`PassReason::CheckFailed`]).
    pub fn bind_extra(&self, n: u32) {
        self.extra.store(n, Ordering::Release);
    }

    /// §36.16: the bound extra sub-steps per frame (`0` = off).
    #[must_use]
    pub fn extra(&self) -> u32 {
        self.extra.load(Ordering::Acquire)
    }

    /// The bound sub-step target: `(sub-step VA, h offset, last h offset)`.
    #[must_use]
    pub fn substep_target(&self) -> (u32, u32, u32) {
        (
            self.substep_va.load(Ordering::Relaxed),
            self.h_offset.load(Ordering::Relaxed),
            self.last_h_offset.load(Ordering::Relaxed),
        )
    }

    /// Arms the split. The §36.14 estimators start cold.
    pub fn arm(&self) {
        self.budget.reset();
        self.armed.store(true, Ordering::Release);
    }

    /// Disarms: every call passes through.
    pub fn disarm(&self) {
        self.armed.store(false, Ordering::Release);
    }

    /// `true` while armed.
    #[must_use]
    pub fn is_armed(&self) -> bool {
        self.armed.load(Ordering::Acquire)
    }

    /// Plans one slot-37 call of `this` with `dt`. Reads `this` (vtable,
    /// handler ID, slot 63) through `mem`; never writes. Never inlined (one
    /// copy per memory type, the one the tests run).
    #[inline(never)]
    pub fn plan(&self, mem: &impl EngineMemory, this: u32, dt: f32, tripped: bool) -> CarStepPlan {
        self.plan_budgeted(mem, this, dt, tripped).plan
    }

    /// [`Self::plan`] with the §36.14 time budget's `k_want`. Without a
    /// bound share (or with a split mode) the plan is exactly the plain
    /// one and `want == 0`. With a share and [`CarStepMode::MaxStep`],
    /// `k = budget_pieces(k_want, k_min, c, base, s, warm)` from the
    /// current estimates; a `k` the budget brought down to `k_min` passes
    /// through ([`PassReason::Budget`]). With §36.16 extra sub-steps bound
    /// (only with [`CarStepMode::Split`], never with a share) the physics
    /// pieces come from [`extra_pieces`] and `want == 0`. Reads `this`
    /// through `mem` only. Never inlined.
    #[inline(never)]
    pub fn plan_budgeted(
        &self,
        mem: &impl EngineMemory,
        this: u32,
        dt: f32,
        tripped: bool,
    ) -> BudgetedPlan {
        let plain = |plan| BudgetedPlan {
            plan,
            want: 0,
            floor: 0,
        };
        let vt = self.vehicle_vtable.load(Ordering::Relaxed);
        if this == 0 || vt == 0 {
            return plain(CarStepPlan::pass(false, PassReason::CheckFailed));
        }
        let handler = this.wrapping_add(self.handler_offset.load(Ordering::Relaxed));
        match mem.read_pod::<u32>(handler) {
            Some(h) if h == self.car_handler.load(Ordering::Relaxed) => {}
            Some(_) => return plain(CarStepPlan::pass(false, PassReason::NotCar)),
            None => return plain(CarStepPlan::pass(false, PassReason::CheckFailed)),
        }
        if mem.read_pod::<u32>(this) != Some(vt) {
            return plain(CarStepPlan::pass(true, PassReason::CheckFailed));
        }
        if tripped {
            return plain(CarStepPlan::pass(true, PassReason::Tripped));
        }
        let Some(mode) = self.mode().filter(|_| self.is_armed()) else {
            return plain(CarStepPlan::pass(true, PassReason::Disarmed));
        };
        let extra = self.extra();
        if extra > 0 {
            let CarStepMode::Split(k) = mode else {
                return plain(CarStepPlan::pass(true, PassReason::CheckFailed));
            };
            return plain(match extra_pieces(dt, k, extra) {
                Ok(pieces) => self.split_plan(mem, vt, pieces, extra),
                Err(r) => CarStepPlan::pass(true, r),
            });
        }
        let (k_want, k_min) = match piece_counts(dt, mode) {
            Ok(c) => c,
            Err(r) => return plain(CarStepPlan::pass(true, r)),
        };
        let (share, t_star) = match mode {
            CarStepMode::MaxStep(_) => (self.budget.share(), self.budget.target_q()),
            CarStepMode::Split(_) => (None, 0),
        };
        let (k, want, floor) = match (share, t_star) {
            (None, 0) => (k_want, 0, 0),
            _ => {
                // §36.14 / §36.38: without a floor exactly the share rule.
                let r = plan_pieces(
                    k_want,
                    k_min,
                    &self.budget.estimates(),
                    &self.budget.floor_estimates(),
                    share,
                    t_star,
                );
                let flags =
                    u8::from(r.floor_limited) * FLOOR_LIMITED + u8::from(r.under) * FLOOR_UNDER;
                (r.k, k_want, flags)
            }
        };
        let done = |plan| BudgetedPlan { plan, want, floor };
        if k < k_want && k <= k_min {
            // The engine minimum is all the budget allows: the original
            // runs exactly that many engine steps, bit-exact.
            return done(CarStepPlan::pass(true, PassReason::Budget));
        }
        let pieces = match pieces_of(dt, k) {
            Ok(p) => p,
            Err(r) => return done(CarStepPlan::pass(true, r)),
        };
        done(self.split_plan(mem, vt, pieces, 0))
    }

    /// The split plan of a cartraffic `this` with vtable `vt` (checked by
    /// the caller): the bound sub-step target and the object's slot 63
    /// (read through `mem`), or [`PassReason::CheckFailed`]. Never inlined.
    #[inline(never)]
    fn split_plan(
        &self,
        mem: &impl EngineMemory,
        vt: u32,
        pieces: Pieces,
        extra: u32,
    ) -> CarStepPlan {
        let (sub, h, last) = self.substep_target();
        if sub == 0 || h == 0 || last == 0 {
            return CarStepPlan::pass(true, PassReason::CheckFailed);
        }
        let slot = vt.wrapping_add(self.cost_slot_offset.load(Ordering::Relaxed));
        match mem.read_pod::<u32>(slot) {
            Some(cost_fn) if cost_fn != 0 => CarStepPlan {
                car: true,
                kind: PlanKind::Split {
                    pieces,
                    cost_fn,
                    extra,
                },
            },
            _ => CarStepPlan::pass(true, PassReason::CheckFailed),
        }
    }

    /// §36.27: [`Self::plan_budgeted`], then [`alt_override`] for the
    /// phase `off` of this frame (the one word the slot-37 stub read). In
    /// an ON block (and without alternation) exactly the plan of
    /// [`Self::plan_budgeted`]. Never inlined.
    #[inline(never)]
    pub fn plan_alt(
        &self,
        mem: &impl EngineMemory,
        this: u32,
        dt: f32,
        tripped: bool,
        off: bool,
    ) -> BudgetedPlan {
        alt_override(self.plan_budgeted(mem, this, dt, tripped), off)
    }

    /// §36.14, after the call: counts a budgeted frame and feeds the
    /// estimators ([`CarBudget::observe`]) with the stub's entry time and
    /// the call's wall times. Reads no game memory. Never inlined.
    /// [`Self::record_budget_frame_floor`] without cycle counters and
    /// without a frame-cap wait.
    #[inline(never)]
    pub fn record_budget_frame(&self, bp: &BudgetedPlan, dt: f32, entry_ns: u64, t: CallTimes) {
        self.record_budget_frame_floor(bp, dt, Entry::at(entry_ns), t, 0);
    }

    /// §36.14 / §36.38, after the call: counts a budgeted frame, feeds the
    /// estimators ([`CarBudget::observe_floor`]) with the stub's [`Entry`],
    /// the call's wall times and the previous cartraffic frame's frame-cap
    /// wait, and (with a floor bound) counts the floor flags and samples.
    /// Reads no game memory. Never inlined.
    #[inline(never)]
    pub fn record_budget_frame_floor(
        &self,
        bp: &BudgetedPlan,
        dt: f32,
        entry: Entry,
        t: CallTimes,
        cap_wait_ns: u32,
    ) {
        if bp.want > 0 && bp.plan.car {
            let (run, limited) = match bp.plan.kind {
                PlanKind::Split { pieces, .. } => (pieces.k, pieces.k < bp.want),
                PlanKind::Pass(r) => (engine_steps(dt), r == PassReason::Budget),
            };
            self.stats.record_budget(bp.want, run, limited);
        }
        let obs = self
            .budget
            .observe_floor(&bp.plan, dt, entry, t, cap_wait_ns);
        if bp.plan.car && self.budget.target_q() != 0 {
            self.stats.record_floor(bp.floor, obs);
        }
    }
}

/// §36.27: in an OFF block (`off`), a cartraffic plan that would split
/// (any mode, the time budget, §36.16 extra sub-steps) becomes the plain
/// pass-through: the original once with the game's `dt`, counted as
/// [`PassReason::AltOff`], outside the time budget (`want == 0`). Every
/// pass-through keeps its own reason. In an ON block `bp` unchanged.
#[must_use]
pub const fn alt_override(bp: BudgetedPlan, off: bool) -> BudgetedPlan {
    match bp.plan.kind {
        PlanKind::Split { .. } if off && bp.plan.car => {
            BudgetedPlan::pass(true, PassReason::AltOff)
        }
        _ => bp,
    }
}

/// [`BudgetedPlan::floor`]: the floor rule limited the frame (§36.38).
pub const FLOOR_LIMITED: u8 = 1;
/// [`BudgetedPlan::floor`]: `k_fit = 0` because the game was under the
/// floor (§36.38).
pub const FLOOR_UNDER: u8 = 2;

/// A plan and the piece count the cap asked for (§36.14).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BudgetedPlan {
    /// The plan to run.
    pub plan: CarStepPlan,
    /// `k_want` when the time budget planned this frame, else `0`.
    pub want: u32,
    /// §36.38: [`FLOOR_LIMITED`] and [`FLOOR_UNDER`] bits (`0` without a
    /// floor).
    pub floor: u8,
}

impl BudgetedPlan {
    /// A pass-through outside the budget.
    #[must_use]
    pub const fn pass(car: bool, reason: PassReason) -> Self {
        Self {
            plan: CarStepPlan::pass(car, reason),
            want: 0,
            floor: 0,
        }
    }
}

/// The live car step state of the runtime (slot-37 stub, main tick).
pub static CAR_STEP: CarStep = CarStep::new();

/// Reads the simulator's game-minute counter behind a car vehicle
/// (`[veh + 0x44]` = `cAgentSimulator*`, vtable checked, `sim + 0x17a0`;
/// §36.6 `[V]`). Read-only.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GameClock {
    /// `cTransportVehicle` vtable.
    pub vehicle_vtable: u32,
    /// `veh + this`: handler ID.
    pub handler_offset: u32,
    /// cartraffic handler ID.
    pub car_handler: u32,
    /// `veh + this`: `cAgentSimulator*`.
    pub vehicle_sim_offset: u32,
    /// `cAgentSimulator` vtable.
    pub sim_vtable: u32,
    /// `sim + this`: `u32` game minutes.
    pub minutes_offset: u32,
}

impl GameClock {
    /// The clock of `profile` (`None` without the OD layout that pins the
    /// minute counter).
    #[must_use]
    pub fn from_profile(profile: &crate::profiles::BuildProfile) -> Option<Self> {
        let od = profile.od_persist?;
        let class = profile.classes.first()?;
        Some(Self {
            vehicle_vtable: class.vtable,
            handler_offset: profile.transport.handler_id,
            car_handler: profile.car_handler_id,
            vehicle_sim_offset: profile.bus.vehicle_sim_offset,
            sim_vtable: profile.bus.sim_vtable,
            minutes_offset: od.sim_game_minutes_offset,
        })
    }

    /// The game minute behind `veh`, `None` for another vehicle instance or
    /// unreadable memory.
    pub fn read(&self, mem: &(impl EngineMemory + ?Sized), veh: u32) -> Option<u32> {
        if veh == 0 || mem.read_pod::<u32>(veh)? != self.vehicle_vtable {
            return None;
        }
        if mem.read_pod::<u32>(veh.wrapping_add(self.handler_offset))? != self.car_handler {
            return None;
        }
        let sim = mem.read_pod::<u32>(veh.wrapping_add(self.vehicle_sim_offset))?;
        if sim == 0 || mem.read_pod::<u32>(sim)? != self.sim_vtable {
            return None;
        }
        mem.read_pod::<u32>(sim.wrapping_add(self.minutes_offset))
    }

    /// §36.27: one frame of the slot-8 hook. The handler word of another
    /// vehicle instance gives [`ClockRead::NotCar`]; for the cartraffic
    /// instance (or an unreadable handler word) the minute of
    /// [`Self::read`], or [`ClockRead::Unreadable`].
    pub fn read_frame(&self, mem: &(impl EngineMemory + ?Sized), veh: u32) -> ClockRead {
        match mem.read_pod::<u32>(veh.wrapping_add(self.handler_offset)) {
            Some(h) if h != self.car_handler => ClockRead::NotCar,
            _ => match self.read(mem, veh) {
                Some(m) => ClockRead::Minute(m),
                None => ClockRead::Unreadable,
            },
        }
    }
}

/// Frame profile counters of the cartraffic instance at a window edge.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct FrameBase {
    this: u32,
    calls: u64,
    engine_ns: u64,
    post_ns: u64,
    wait_ns: u64,
    dt_micro: u64,
}

impl FrameBase {
    fn of(p: Option<&VehicleProfileSnapshot>) -> Self {
        p.map_or_else(Self::default, |p| Self {
            this: p.this,
            calls: p.calls,
            engine_ns: p.engine_ns,
            post_ns: p.post_ns,
            wait_ns: p.wait_ns,
            dt_micro: p.dt_micro,
        })
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct WindowBase {
    minute: u32,
    now_ms: u64,
    frame: FrameBase,
    car: CarStepSnapshot,
    vehicle: UpdateCalls,
}

/// One game hour of cartraffic (see [`HourlyWindow`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HourReport {
    /// Game minute at the start of the window.
    pub from_minute: u32,
    /// Game minute that closed it.
    pub to_minute: u32,
    /// Wall milliseconds of the window.
    pub wall_ms: u64,
    /// Vehicle `DtUpdate` calls of the cartraffic instance.
    pub frames: u64,
    /// Sum of their `dt`, in millionths.
    pub dt_micro: u64,
    /// Largest frame `dt` in the window.
    pub dt_max: f32,
    /// Wall ns inside the engine's whole `DtUpdate`.
    pub engine_ns: u64,
    /// Wall ns in our post-tick work.
    pub post_ns: u64,
    /// Wall ns in the §36.12 frame cap wait (`0` without a cap).
    pub wait_ns: u64,
    /// Car step counters of the window.
    pub car: CarStepSnapshot,
    /// §36.11 vehicle update split: cartraffic frames and original
    /// `DtUpdate` calls of the window (both 0 with the split off).
    pub vehicle: UpdateCalls,
}

impl HourReport {
    /// Original vehicle `DtUpdate` calls per cartraffic frame (`1` with
    /// the §36.11 split off).
    #[must_use]
    pub fn vehicle_calls_per_frame(&self) -> f64 {
        self.vehicle.per_frame()
    }

    /// Slot-37 car step calls per cartraffic frame (frame-profile frames;
    /// `0` without a frame profile).
    #[must_use]
    pub fn car_calls_per_frame(&self) -> f64 {
        ratio(self.car.car_calls as f64, self.frames)
    }

    /// Frames per wall second.
    #[must_use]
    pub fn frames_per_s(&self) -> f64 {
        if self.wall_ms == 0 {
            0.0
        } else {
            self.frames as f64 * 1000.0 / self.wall_ms as f64
        }
    }

    /// Mean frame `dt`.
    #[must_use]
    pub fn dt_mean(&self) -> f64 {
        ratio(self.dt_micro as f64 / 1e6, self.frames)
    }

    /// `ns` as milliseconds per cartraffic frame (frame-profile frames, or
    /// car step calls without a frame profile).
    #[must_use]
    pub fn ms_per_frame(&self, ns: u64) -> f64 {
        let n = if self.frames > 0 {
            self.frames
        } else {
            self.car.car_calls
        };
        ratio(ns as f64 / 1e6, n)
    }

    /// `ns` as a percentage of the window's wall time.
    #[must_use]
    pub fn share_pct(&self, ns: u64) -> f64 {
        if self.wall_ms == 0 {
            0.0
        } else {
            ns as f64 / 1e4 / self.wall_ms as f64
        }
    }
}

/// Snapshot-and-delta per game hour: [`Self::observe`] is called on the
/// main tick with the current game minute and whole-run counters, and
/// returns one [`HourReport`] when the game hour changes. Plain data, no
/// allocation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HourlyWindow {
    base: Option<WindowBase>,
}

impl HourlyWindow {
    /// No window yet.
    #[must_use]
    pub const fn new() -> Self {
        Self { base: None }
    }

    /// `true` if an observation at `minute` would open or close a window
    /// (a cheap pre-check before taking snapshots).
    #[must_use]
    pub fn is_due(&self, minute: u32) -> bool {
        self.base
            .is_none_or(|b| minute / 60 != b.minute / 60 || minute < b.minute)
    }

    /// Feeds one observation. `frame` is the cartraffic frame profile (if
    /// any), `car` the car step counters, `vehicle` the §36.11 vehicle
    /// update split counters, and `take_dt_max` returns and
    /// clears the largest frame `dt` since the last call (called once at
    /// every window edge). A first observation, a clock that went backwards
    /// (a new city) or a new cartraffic instance starts a new window
    /// without a report.
    pub fn observe(
        &mut self,
        minute: u32,
        now_ms: u64,
        frame: Option<&VehicleProfileSnapshot>,
        car: &CarStepSnapshot,
        vehicle: UpdateCalls,
        take_dt_max: impl FnOnce() -> f32,
    ) -> Option<HourReport> {
        let fb = FrameBase::of(frame);
        let next = WindowBase {
            minute,
            now_ms,
            frame: fb,
            car: *car,
            vehicle,
        };
        let Some(base) = self.base else {
            self.base = Some(next);
            let _ = take_dt_max();
            return None;
        };
        if minute / 60 == base.minute / 60 && minute >= base.minute {
            return None;
        }
        self.base = Some(next);
        let dt_max = take_dt_max();
        if minute < base.minute || fb.this != base.frame.this {
            return None;
        }
        Some(HourReport {
            from_minute: base.minute,
            to_minute: minute,
            wall_ms: now_ms.saturating_sub(base.now_ms),
            frames: fb.calls.saturating_sub(base.frame.calls),
            dt_micro: fb.dt_micro.saturating_sub(base.frame.dt_micro),
            dt_max,
            engine_ns: fb.engine_ns.saturating_sub(base.frame.engine_ns),
            post_ns: fb.post_ns.saturating_sub(base.frame.post_ns),
            wait_ns: fb.wait_ns.saturating_sub(base.frame.wait_ns),
            car: car.since(&base.car),
            vehicle: vehicle.since(&base.vehicle),
        })
    }
}

#[cfg(test)]
mod floor_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::SparseMemory;
    use crate::profiles::{CarStepLayout, EA_APP_10_3_6_0, ResolvedCarStep};

    const CAR: u32 = 0x54AB_DF8C;
    const VT: u32 = 0x00D2_6B84;
    const THIS: u32 = 0x2000_0000;
    const COST: u32 = 0x0072_10B0;

    fn sum(p: &Pieces) -> f64 {
        f64::from(p.step) * f64::from(p.k - 1) + f64::from(p.last)
    }

    fn cfg(pairs: &[(&str, &str)]) -> Result<CarStepConfig, CarStepEnvError> {
        CarStepConfig::from_env(|k| {
            pairs
                .iter()
                .find(|(n, _)| *n == k)
                .map(|(_, v)| (*v).to_string())
        })
    }

    #[test]
    fn env_parses_validates_and_the_max_wins() {
        assert_eq!(cfg(&[]).unwrap().mode, None);
        assert!(!cfg(&[]).unwrap().requested());
        let c = cfg(&[(CAR_STEP_SPLIT_ENV, "1")]).unwrap();
        assert_eq!(c.mode, Some(CarStepMode::Split(1)));
        assert!(c.requested() && !c.splits());
        assert!(cfg(&[(CAR_STEP_SPLIT_ENV, " 2 ")]).unwrap().splits());
        assert_eq!(
            cfg(&[(CAR_STEP_SPLIT_ENV, "8")]).unwrap().mode,
            Some(CarStepMode::Split(8))
        );
        let c = cfg(&[(CAR_STEP_SPLIT_ENV, "2"), (CAR_STEP_MAX_ENV, "0.01")]).unwrap();
        assert_eq!(c.mode, Some(CarStepMode::MaxStep(0.01)));
        assert!(c.splits());
        assert!(cfg(&[(CAR_STEP_MAX_ENV, "0.1")]).is_ok());
        for (var, bad) in [
            (CAR_STEP_SPLIT_ENV, "0"),
            (CAR_STEP_SPLIT_ENV, "9"),
            (CAR_STEP_SPLIT_ENV, "2.0"),
            (CAR_STEP_SPLIT_ENV, "x"),
            (CAR_STEP_MAX_ENV, "0"),
            (CAR_STEP_MAX_ENV, "-0.01"),
            (CAR_STEP_MAX_ENV, "0.11"),
            (CAR_STEP_MAX_ENV, "NaN"),
            (CAR_STEP_MAX_ENV, "inf"),
        ] {
            let e = cfg(&[(var, bad)]).unwrap_err();
            assert_eq!((e.var, e.value.as_str()), (var, bad));
            assert!(e.to_string().contains(var));
        }
        // An invalid split is an error even when the max is valid.
        assert!(cfg(&[(CAR_STEP_SPLIT_ENV, "12"), (CAR_STEP_MAX_ENV, "0.05")]).is_err());
    }

    #[test]
    fn pass_through_cases() {
        let s2 = CarStepMode::Split(2);
        assert_eq!(split_pieces(f32::NAN, s2), Err(PassReason::NonFinite));
        assert_eq!(split_pieces(f32::INFINITY, s2), Err(PassReason::NonFinite));
        assert_eq!(split_pieces(0.0, s2), Err(PassReason::NonPositive));
        assert_eq!(split_pieces(-0.0, s2), Err(PassReason::NonPositive));
        assert_eq!(split_pieces(-0.02, s2), Err(PassReason::NonPositive));
        assert_eq!(
            split_pieces(0.023, CarStepMode::Split(1)),
            Err(PassReason::Timing)
        );
        // Timing only even when dt > 0.1: the engine slices it itself.
        assert_eq!(
            split_pieces(0.5, CarStepMode::Split(1)),
            Err(PassReason::Timing)
        );
        // One piece covers the frame.
        assert_eq!(
            split_pieces(0.02, CarStepMode::MaxStep(0.05)),
            Err(PassReason::OnePiece)
        );
        assert_eq!(
            split_pieces(0.1, CarStepMode::MaxStep(0.1)),
            Err(PassReason::OnePiece)
        );
        // Pieces at or below the floor.
        assert_eq!(split_pieces(2.0e-5, s2), Err(PassReason::BelowFloor));
        assert_eq!(
            split_pieces(ENGINE_MIN_STEP * 2.0, s2),
            Err(PassReason::BelowFloor),
            "dt / 2 == floor is not stepped by the engine either"
        );
        assert!(split_pieces(ENGINE_MIN_STEP * 2.5, s2).is_ok());
        // More than MAX_PIECES 0.1 pieces.
        assert_eq!(split_pieces(3.3, s2), Err(PassReason::TooLarge));
        assert_eq!(split_pieces(f32::MAX, s2), Err(PassReason::TooLarge));
        assert!(split_pieces(3.2, s2).is_ok());
        assert_eq!(
            split_pieces(0.02, CarStepMode::MaxStep(f32::NAN)),
            Err(PassReason::CheckFailed)
        );
    }

    #[test]
    fn pieces_add_back_to_dt_and_never_exceed_the_engine_ceiling() {
        let modes = [
            CarStepMode::Split(2),
            CarStepMode::Split(3),
            CarStepMode::Split(8),
            CarStepMode::MaxStep(0.1),
            CarStepMode::MaxStep(0.0125),
            CarStepMode::MaxStep(0.001),
            CarStepMode::MaxStep(1.0e-4),
        ];
        let mut dt = 3.0e-5f32;
        while dt <= 3.2 {
            for m in modes {
                let Ok(p) = split_pieces(dt, m) else {
                    continue;
                };
                assert!((2..=MAX_PIECES).contains(&p.k), "{dt} {m:?} {p:?}");
                assert!(p.step <= ENGINE_MAX_STEP && p.last <= ENGINE_MAX_STEP);
                assert!(p.step > ENGINE_MIN_STEP && p.last > ENGINE_MIN_STEP);
                assert!(
                    (sum(&p) - f64::from(dt)).abs() <= f64::from(dt) * 1e-6,
                    "{dt} {m:?} {p:?}"
                );
                // Never fewer pieces than the engine's own.
                assert!(p.k >= engine_steps(dt), "{dt} {m:?} {p:?}");
            }
            dt *= 1.07;
        }
    }

    #[test]
    fn split_and_max_counts_and_the_clamp() {
        // Cheetah frame at ~86 fps.
        let p = split_pieces(0.023, CarStepMode::Split(2)).unwrap();
        assert_eq!(p.k, 2);
        assert!((p.step - 0.0115).abs() < 1e-7 && (p.last - 0.0115).abs() < 1e-7);
        // The configured count is raised to the engine's: 0.25 needs 3.
        assert_eq!(split_pieces(0.25, CarStepMode::Split(2)).unwrap().k, 3);
        assert_eq!(split_pieces(0.25, CarStepMode::Split(8)).unwrap().k, 8);
        // Max step: ceil(dt / h).
        let p = split_pieces(0.023, CarStepMode::MaxStep(0.0115)).unwrap();
        assert_eq!(p.k, 2);
        assert_eq!(
            split_pieces(0.023, CarStepMode::MaxStep(0.01)).unwrap().k,
            3
        );
        // Clamped to MAX_PIECES, never below ceil(dt / 0.1).
        assert_eq!(
            split_pieces(0.5, CarStepMode::MaxStep(1.0e-4)).unwrap().k,
            MAX_PIECES
        );
        let p = split_pieces(3.15, CarStepMode::Split(2)).unwrap();
        assert_eq!(p.k, 32);
        assert!(p.step <= ENGINE_MAX_STEP);
        // Exactly 0.2 (f32 rounding above 2 · 0.1f) still gives 2 legal pieces.
        let p = split_pieces(0.2, CarStepMode::Split(2)).unwrap();
        assert_eq!(p.k, 2);
        assert!(p.step <= ENGINE_MAX_STEP && p.last <= ENGINE_MAX_STEP);
        assert_eq!(engine_steps(0.023), 1);
        assert_eq!(engine_steps(0.1), 1);
        assert_eq!(engine_steps(0.25), 3);
        assert_eq!(engine_steps(0.0), 0);
        assert_eq!(engine_steps(f32::NAN), 0);
        assert_eq!(CarStepMode::Split(1).to_string(), "split 1 (timing only)");
        assert_eq!(CarStepMode::Split(2).to_string(), "split 2");
        assert_eq!(CarStepMode::MaxStep(0.01).to_string(), "max 0.01");
    }

    /// §36.28: the x87-free [`engine_steps`] returns the libm `ceil`
    /// version's value for every input: the edges, bit-adjacent floats
    /// around every multiple of the step up to 200,000 · 0.1 and around the
    /// `i32` / `u32` limits of the quotient, and a stride over every `f32`
    /// bit pattern (more than 4 million values in all).
    #[test]
    fn engine_steps_matches_the_ceil_reference_everywhere() {
        let mut n = 0u64;
        let mut check = |dt: f32| {
            assert_eq!(
                engine_steps(dt),
                engine_steps_ref(dt),
                "dt = {dt:e} ({:#010x})",
                dt.to_bits()
            );
            n += 1;
        };
        let around = |x: f32, w: u32, check: &mut dyn FnMut(f32)| {
            let b = x.to_bits();
            for d in 0..=w {
                check(f32::from_bits(b.wrapping_add(d)));
                check(f32::from_bits(b.wrapping_sub(d)));
            }
        };
        for dt in [
            0.0,
            -0.0,
            -1.0,
            -f32::MIN_POSITIVE,
            f32::MIN_POSITIVE,
            f32::from_bits(1),
            f32::EPSILON,
            0.1,
            0.2,
            0.3,
            1.0,
            f32::NAN,
            -f32::NAN,
            f32::from_bits(0x7fc0_0001),
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::MAX,
            f32::MIN,
            1.0e9,
            1.0e30,
        ] {
            check(dt);
        }
        // Every multiple of the step, both ways of rounding it to `f32`,
        // three ulps each side.
        for k in 0..=200_000u32 {
            around((f64::from(k) * 0.1) as f32, 3, &mut check);
            around(k as f32 * ENGINE_MAX_STEP, 3, &mut check);
        }
        // The quotient near 2^31 - 1, 2^31, 2^32 - 1 and 2^32 (dt = q · 0.1).
        for q in [
            2_147_483_647.0f64,
            2_147_483_648.0,
            4_294_967_295.0,
            4_294_967_296.0,
        ] {
            around((q * f64::from(ENGINE_MAX_STEP)) as f32, 64, &mut check);
        }
        // A stride over every bit pattern (both signs, NaNs, infinities).
        let mut b = 0u32;
        loop {
            check(f32::from_bits(b));
            match b.checked_add(997) {
                Some(x) => b = x,
                None => break,
            }
        }
        assert!(n > 4_000_000, "{n} values");
    }

    /// §36.28: [`trunc_u64`] is Rust's saturating `as u64` for every input:
    /// the edges, bit-adjacent values around every power of two up to
    /// `2^65` (and the integers near `2^32`, `2^53`, `2^63`, `2^64`), the
    /// `step_micro` products of a stride of `f32` steps, and a stride over
    /// the `f64` bit patterns.
    #[test]
    fn trunc_u64_matches_the_saturating_cast_everywhere() {
        let mut n = 0u64;
        let mut check = |x: f64| {
            assert_eq!(trunc_u64(x), x as u64, "x = {x:e} ({:#018x})", x.to_bits());
            n += 1;
        };
        for x in [
            0.0,
            -0.0,
            -1.0,
            0.5,
            0.999_999_999,
            1.0,
            1.5,
            f64::NAN,
            -f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::MAX,
            f64::MIN,
            f64::MIN_POSITIVE,
            f64::EPSILON,
        ] {
            check(x);
        }
        for e in 0..=65i32 {
            let p = 2f64.powi(e);
            for d in 0..=40u64 {
                check(f64::from_bits(p.to_bits() + d));
                check(f64::from_bits(p.to_bits() - d));
            }
            for k in [-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0] {
                check(p + k);
            }
        }
        let mut b = 0u32;
        loop {
            let step = f32::from_bits(b);
            check(f64::from(step) * 1e6);
            match b.checked_add(4_093) {
                Some(x) => b = x,
                None => break,
            }
        }
        let mut b = 0u64;
        loop {
            check(f64::from_bits(b));
            match b.checked_add(0x0000_1000_0000_0007) {
                Some(x) => b = x,
                None => break,
            }
        }
        assert!(n > 1_000_000, "{n} values");
    }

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

    fn world(handler: u32) -> SparseMemory {
        let mut m = SparseMemory::new();
        m.map_zeroed(THIS, 0x400);
        m.poke(THIS, VT);
        m.poke(THIS + 0x30, handler);
        m.map_zeroed(VT, 0x100);
        m.poke(VT + 0xFC, COST);
        m
    }

    #[derive(Default)]
    struct Rec {
        log: Vec<(char, f32)>,
    }

    impl CarStepCalls for Rec {
        fn original(&mut self, dt: f32) {
            self.log.push(('o', dt));
        }
        fn cost(&mut self, f: u32) {
            assert_eq!(f, COST);
            self.log.push(('c', 0.0));
        }
        fn substep(&mut self, h: f32) {
            self.log.push(('s', h));
        }
        fn extra_substep(&mut self, h: f32) {
            self.log.push(('x', h));
        }
    }

    #[test]
    fn plan_filters_cartraffic_and_follows_the_kill_switch_and_arm() {
        let cs = CarStep::new();
        let m = world(CAR);
        // Unbound: fail closed.
        assert_eq!(
            cs.plan(&m, THIS, 0.023, false),
            CarStepPlan::pass(false, PassReason::CheckFailed)
        );
        cs.bind(&resolved(), CarStepMode::Split(2));
        assert_eq!(cs.mode(), Some(CarStepMode::Split(2)));
        assert_eq!(
            cs.plan(&m, THIS, 0.023, false),
            CarStepPlan::pass(true, PassReason::Disarmed)
        );
        cs.arm();
        let p = cs.plan(&m, THIS, 0.023, false);
        assert!(p.car);
        assert!(matches!(
            p.kind,
            PlanKind::Split {
                pieces: Pieces { k: 2, .. },
                cost_fn: COST,
                extra: 0
            }
        ));
        assert_eq!(
            cs.plan(&m, THIS, 0.023, true),
            CarStepPlan::pass(true, PassReason::Tripped)
        );
        assert_eq!(
            cs.plan(&m, THIS, f32::NAN, false),
            CarStepPlan::pass(true, PassReason::NonFinite)
        );
        // Drone / boat: never touched, whatever the state.
        let drone = world(0xCAD3_7BD0);
        assert_eq!(
            cs.plan(&drone, THIS, 0.023, false),
            CarStepPlan::pass(false, PassReason::NotCar)
        );
        // Foreign vtable / unreadable / no slot 63 / null.
        let mut m2 = world(CAR);
        m2.poke(THIS, 0x1234_0000u32);
        assert_eq!(
            cs.plan(&m2, THIS, 0.023, false),
            CarStepPlan::pass(true, PassReason::CheckFailed)
        );
        assert_eq!(
            cs.plan(&SparseMemory::new(), THIS, 0.023, false),
            CarStepPlan::pass(false, PassReason::CheckFailed)
        );
        let mut m3 = world(CAR);
        m3.poke(VT + 0xFC, 0u32);
        assert_eq!(
            cs.plan(&m3, THIS, 0.023, false),
            CarStepPlan::pass(true, PassReason::CheckFailed)
        );
        assert_eq!(
            cs.plan(&m, 0, 0.023, false),
            CarStepPlan::pass(false, PassReason::CheckFailed)
        );
        cs.disarm();
        assert!(!cs.is_armed());
        assert_eq!(
            cs.plan(&m, THIS, 0.023, false),
            CarStepPlan::pass(true, PassReason::Disarmed)
        );
        // Timing only.
        cs.bind(&resolved(), CarStepMode::Split(1));
        cs.arm();
        assert_eq!(
            cs.plan(&m, THIS, 0.023, false),
            CarStepPlan::pass(true, PassReason::Timing)
        );
        cs.bind(&resolved(), CarStepMode::MaxStep(0.01));
        assert_eq!(cs.mode(), Some(CarStepMode::MaxStep(0.01)));
    }

    #[test]
    fn run_calls_the_original_once_or_slot63_once_then_the_pieces() {
        let mut r = Rec::default();
        CarStepPlan::pass(true, PassReason::Timing).run(0.023, &mut r);
        assert_eq!(r.log, vec![('o', 0.023)]);
        let pieces = split_pieces(0.25, CarStepMode::Split(2)).unwrap();
        let mut r = Rec::default();
        CarStepPlan {
            car: true,
            kind: PlanKind::Split {
                pieces,
                cost_fn: COST,
                extra: 0,
            },
        }
        .run(0.25, &mut r);
        assert_eq!(r.log.len(), 4);
        assert_eq!(r.log[0].0, 'c', "slot 63 once, first");
        assert!(r.log[1..].iter().all(|(c, _)| *c == 's'));
        assert_eq!(r.log[3].1, pieces.last);
        let total: f64 = r.log[1..].iter().map(|(_, h)| f64::from(*h)).sum();
        assert!((total - 0.25).abs() < 1e-7);
    }

    #[test]
    fn stats_count_reasons_times_and_the_effective_step() {
        let s = CarStepStats::new();
        let pieces = split_pieces(0.023, CarStepMode::Split(2)).unwrap();
        let split = CarStepPlan {
            car: true,
            kind: PlanKind::Split {
                pieces,
                cost_fn: COST,
                extra: 0,
            },
        };
        for _ in 0..10 {
            s.record(
                &split,
                0.023,
                CallTimes {
                    whole_ns: 0,
                    cost_ns: 100,
                    substep_ns: 900,
                    extra_ns: 0,
                },
            );
        }
        s.record(
            &CarStepPlan::pass(true, PassReason::NonPositive),
            0.0,
            CallTimes {
                whole_ns: 50,
                ..CallTimes::default()
            },
        );
        s.record(
            &CarStepPlan::pass(true, PassReason::Timing),
            0.25,
            CallTimes {
                whole_ns: 3000,
                ..CallTimes::default()
            },
        );
        s.record(
            &CarStepPlan::pass(false, PassReason::NotCar),
            0.023,
            CallTimes::default(),
        );
        s.record_panic();
        let x = s.snapshot();
        assert_eq!((x.car_calls, x.other_calls, x.split_frames), (12, 1, 10));
        assert_eq!(
            x.substeps,
            10 * 2 + 3,
            "k per split frame, engine est. else"
        );
        assert_eq!(x.pass[PassReason::NotCar as usize], 1);
        assert_eq!(x.pass[PassReason::NonPositive as usize], 1);
        assert_eq!(x.pass[PassReason::Timing as usize], 1);
        assert_eq!(x.pass_total(), 3);
        assert_eq!((x.cost_ns, x.substep_ns, x.whole_ns), (1000, 9000, 3050));
        assert_eq!(x.car_ns(), 13_050);
        assert_eq!((x.pass_frames, x.max_k, x.panics), (2, 2, 1));
        // Effective steps: 10 × 0.0115 and 0.25 / 3.
        let want = (10.0 * 0.0115 + 0.25 / 3.0) / 12.0;
        assert!((x.step_mean() - want).abs() < 1e-5, "{}", x.step_mean());
        assert_eq!(x.step_bins[0], 10);
        assert_eq!(x.step_bins[3], 1);
        assert!((x.substeps_per_frame() - 23.0 / 12.0).abs() < 1e-12);
        let half = x.since(&CarStepSnapshot {
            car_calls: 2,
            split_frames: 2,
            ..CarStepSnapshot::default()
        });
        assert_eq!((half.car_calls, half.split_frames), (10, 8));
        assert_eq!(x.since(&x).pass_total(), 0);
        s.reset();
        assert_eq!(s.snapshot(), CarStepSnapshot::default());
        assert_eq!(PassReason::ALL.len(), PASS_REASONS);
        for (i, r) in PassReason::ALL.iter().enumerate() {
            assert_eq!(*r as usize, i, "{}", r.name());
        }
    }

    #[test]
    fn game_clock_reads_the_minute_behind_cartraffic_only() {
        let clock = GameClock::from_profile(&EA_APP_10_3_6_0).unwrap();
        assert_eq!(clock.minutes_offset, 0x17a0);
        assert_eq!(clock.vehicle_vtable, VT);
        const SIM: u32 = 0x3000_0000;
        let mut m = world(CAR);
        m.poke(THIS + clock.vehicle_sim_offset, SIM);
        m.map_zeroed(SIM, 0x2000);
        m.poke(SIM, clock.sim_vtable);
        m.poke(SIM + 0x17a0, 61u32);
        assert_eq!(clock.read(&m, THIS), Some(61));
        assert_eq!(clock.read(&m, 0), None);
        m.poke(SIM, 0x1111_0000u32);
        assert_eq!(clock.read(&m, THIS), None, "foreign simulator");
        let mut d = world(0xCAD3_7BD0);
        d.poke(THIS + clock.vehicle_sim_offset, SIM);
        assert_eq!(clock.read(&d, THIS), None, "drone");
    }

    fn frame(this: u32, calls: u64) -> VehicleProfileSnapshot {
        VehicleProfileSnapshot {
            this,
            handler: CAR,
            calls,
            engine_ns: calls * 4_000_000,
            post_ns: calls * 500_000,
            wait_ns: calls * 2_000_000,
            dt_micro: calls * 23_000,
            ..VehicleProfileSnapshot::default()
        }
    }

    #[test]
    fn hourly_window_reports_one_delta_per_game_hour() {
        let mut w = HourlyWindow::new();
        assert!(w.is_due(0));
        let takes = core::cell::Cell::new(0u32);
        let take = |v: f32| {
            let t = &takes;
            move || {
                t.set(t.get() + 1);
                v
            }
        };
        let car = |n: u64| CarStepSnapshot {
            car_calls: n,
            split_frames: n,
            substeps: 2 * n,
            substep_ns: n * 1_000_000,
            cost_ns: n * 100_000,
            ..CarStepSnapshot::default()
        };
        // First sight (01:10): base only.
        assert_eq!(
            w.observe(
                70,
                1_000,
                Some(&frame(THIS, 100)),
                &car(100),
                UpdateCalls::default(),
                take(0.0)
            ),
            None
        );
        assert!(!w.is_due(119) && w.is_due(120) && w.is_due(69));
        // Same hour: nothing (and the dt max is not taken).
        assert_eq!(
            w.observe(
                119,
                20_000,
                Some(&frame(THIS, 2000)),
                &car(2000),
                UpdateCalls::default(),
                take(9.0)
            ),
            None
        );
        // 02:00: one report over the window 01:10 -> 02:00.
        let r = w
            .observe(
                120,
                31_000,
                Some(&frame(THIS, 2_680)),
                &car(2_680),
                UpdateCalls::default(),
                take(0.05),
            )
            .unwrap();
        assert_eq!((r.from_minute, r.to_minute, r.wall_ms), (70, 120, 30_000));
        assert_eq!(r.frames, 2_580);
        assert!((r.frames_per_s() - 86.0).abs() < 1e-9);
        assert!((r.dt_mean() - 0.023).abs() < 1e-9);
        assert_eq!(r.dt_max, 0.05);
        assert!((r.ms_per_frame(r.engine_ns) - 4.0).abs() < 1e-9);
        assert!((r.share_pct(r.engine_ns) - 2_580.0 * 4.0 / 30_000.0 * 100.0).abs() < 1e-9);
        // §36.12: the cap wait is its own bucket, not engine or post-tick.
        assert_eq!(r.wait_ns, 2_580 * 2_000_000);
        assert_eq!(r.post_ns, 2_580 * 500_000);
        assert!((r.ms_per_frame(r.wait_ns) - 2.0).abs() < 1e-9);
        assert_eq!(r.car.car_calls, 2_580);
        assert!((r.ms_per_frame(r.car.car_ns()) - 1.1).abs() < 1e-9);
        assert!((r.car.substeps_per_frame() - 2.0).abs() < 1e-12);
        // A jump over several hours still gives one report.
        let r = w
            .observe(
                300,
                91_000,
                Some(&frame(THIS, 7_840)),
                &car(7_840),
                UpdateCalls::default(),
                take(0.1),
            )
            .unwrap();
        assert_eq!((r.from_minute, r.frames), (120, 5_160));
        // Clock backwards (new city): rebase, no report.
        assert_eq!(
            w.observe(
                10,
                92_000,
                Some(&frame(THIS, 7_900)),
                &car(7_900),
                UpdateCalls::default(),
                take(0.0)
            ),
            None
        );
        // New cartraffic instance: rebase, no report.
        assert_eq!(
            w.observe(
                60,
                93_000,
                Some(&frame(THIS + 0x1000, 5)),
                &car(8_000),
                UpdateCalls::default(),
                take(0.0)
            ),
            None
        );
        let r = w
            .observe(
                120,
                123_000,
                Some(&frame(THIS + 0x1000, 2_585)),
                &car(10_580),
                UpdateCalls::default(),
                take(0.0),
            )
            .unwrap();
        assert_eq!((r.frames, r.car.car_calls), (2_580, 2_580));
        // No frame profile yet: counters still flow.
        let mut w = HourlyWindow::new();
        assert_eq!(
            w.observe(0, 0, None, &car(0), UpdateCalls::default(), || 0.0),
            None
        );
        let r = w
            .observe(60, 1_000, None, &car(10), UpdateCalls::default(), || 0.0)
            .unwrap();
        assert_eq!((r.frames, r.car.car_calls), (0, 10));
        assert_eq!(r.dt_mean(), 0.0);
        assert!(
            (r.ms_per_frame(10_000_000) - 1.0).abs() < 1e-12,
            "per car call"
        );
        let z = HourReport { wall_ms: 0, ..r };
        assert_eq!((z.frames_per_s(), z.share_pct(5)), (0.0, 0.0));
        assert_eq!(takes.get(), 6, "dt max taken at every window edge only");
    }

    #[test]
    fn hourly_window_reports_vehicle_update_calls_per_frame() {
        let mut w = HourlyWindow::new();
        let car = |n: u64| CarStepSnapshot {
            car_calls: n,
            pass_frames: n,
            ..CarStepSnapshot::default()
        };
        let v = |frames: u64, calls: u64| UpdateCalls { frames, calls };
        assert_eq!(
            w.observe(0, 0, Some(&frame(THIS, 10)), &car(20), v(10, 20), || 0.0),
            None
        );
        let r = w
            .observe(
                60,
                1_000,
                Some(&frame(THIS, 110)),
                &car(220),
                v(110, 220),
                || 0.0,
            )
            .unwrap();
        assert_eq!(r.vehicle, v(100, 200));
        assert!((r.vehicle_calls_per_frame() - 2.0).abs() < 1e-12);
        assert!(
            (r.car_calls_per_frame() - 2.0).abs() < 1e-12,
            "slot 37 sees every original call"
        );
        // Split off: no counts, one call per frame.
        let r = w
            .observe(
                120,
                2_000,
                Some(&frame(THIS, 210)),
                &car(320),
                v(110, 220),
                || 0.0,
            )
            .unwrap();
        assert_eq!(r.vehicle, UpdateCalls::default());
        assert_eq!(r.vehicle_calls_per_frame(), 1.0);
        assert!((r.car_calls_per_frame() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn env_share_only_with_the_max_and_never_with_the_split() {
        use crate::car_budget::{MAX_SHARE, MIN_SHARE};
        let c = cfg(&[(CAR_STEP_MAX_ENV, "0.0166")]).unwrap();
        assert_eq!(c.share, None, "absent: no budget");
        let c = cfg(&[(CAR_STEP_MAX_ENV, "0.0166"), (CAR_STEP_SHARE_ENV, " 0.3 ")]).unwrap();
        assert_eq!(c.mode, Some(CarStepMode::MaxStep(0.0166)));
        assert_eq!(c.share, Some(0.3));
        assert!(c.requested() && c.splits());
        assert_eq!(
            cfg(&[(CAR_STEP_MAX_ENV, "0.01"), (CAR_STEP_SHARE_ENV, "0.05")])
                .unwrap()
                .share,
            Some(MIN_SHARE)
        );
        assert_eq!(
            cfg(&[(CAR_STEP_MAX_ENV, "0.01"), (CAR_STEP_SHARE_ENV, "0.9")])
                .unwrap()
                .share,
            Some(MAX_SHARE)
        );
        for bad in ["0.04", "0.91", "1", "0", "-0.3", "NaN", "inf", "x", ""] {
            let e = cfg(&[(CAR_STEP_MAX_ENV, "0.01"), (CAR_STEP_SHARE_ENV, bad)]).unwrap_err();
            assert_eq!(
                (e.var, e.value.as_str(), e.problem),
                (CAR_STEP_SHARE_ENV, bad, CarStepEnvProblem::Value)
            );
            assert!(e.to_string().contains("[0.05, 0.9]"), "{e}");
        }
        let e = cfg(&[(CAR_STEP_SHARE_ENV, "0.3")]).unwrap_err();
        assert_eq!(e.problem, CarStepEnvProblem::ShareWithoutMax);
        assert!(e.to_string().contains(CAR_STEP_MAX_ENV), "{e}");
        for pairs in [
            &[(CAR_STEP_SPLIT_ENV, "2"), (CAR_STEP_SHARE_ENV, "0.3")][..],
            &[
                (CAR_STEP_SPLIT_ENV, "2"),
                (CAR_STEP_MAX_ENV, "0.01"),
                (CAR_STEP_SHARE_ENV, "0.3"),
            ][..],
            &[(CAR_STEP_SPLIT_ENV, "1"), (CAR_STEP_SHARE_ENV, "0.3")][..],
        ] {
            let e = cfg(pairs).unwrap_err();
            assert_eq!(e.problem, CarStepEnvProblem::ShareWithSplit, "{pairs:?}");
            assert!(e.to_string().contains(CAR_STEP_SPLIT_ENV), "{e}");
        }
    }

    /// Without a share every plan is the plain one, whatever the
    /// estimators hold; with a share but a split mode too.
    #[test]
    fn plans_without_a_share_are_unchanged() {
        let m = world(CAR);
        for mode in [
            CarStepMode::Split(2),
            CarStepMode::Split(1),
            CarStepMode::MaxStep(0.0083),
            CarStepMode::MaxStep(0.0166),
        ] {
            for bind_share in [false, true] {
                let cs = CarStep::new();
                cs.bind(&resolved(), mode);
                cs.arm();
                if bind_share && matches!(mode, CarStepMode::Split(_)) {
                    cs.budget.bind(Some(0.05));
                } else if bind_share {
                    continue;
                }
                let mut dt = 1.0e-5f32;
                while dt < 4.0 {
                    let bp = cs.plan_budgeted(&m, THIS, dt, false);
                    assert_eq!(bp.want, 0);
                    let want = match split_pieces(dt, mode) {
                        Ok(pieces) => PlanKind::Split {
                            pieces,
                            cost_fn: COST,
                            extra: 0,
                        },
                        Err(r) => PlanKind::Pass(r),
                    };
                    assert_eq!(bp.plan.kind, want, "{mode:?} {dt}");
                    assert_eq!(cs.plan(&m, THIS, dt, false), bp.plan);
                    dt *= 1.05;
                }
            }
        }
    }

    #[test]
    fn budgeted_plan_warms_up_limits_and_passes_through_on_budget() {
        let m = world(CAR);
        let cs = CarStep::new();
        cs.bind(&resolved(), CarStepMode::MaxStep(0.005));
        cs.budget.bind(Some(0.3));
        cs.arm();
        // Cold: at most two pieces; k_want is still reported.
        let bp = cs.plan_budgeted(&m, THIS, 0.023, false);
        assert_eq!(bp.want, 5);
        assert!(matches!(
            bp.plan.kind,
            PlanKind::Split {
                pieces: Pieces { k: 2, .. },
                ..
            }
        ));
        // One piece asked for: a plain one-piece pass, counted.
        let bp = cs.plan_budgeted(&m, THIS, 0.004, false);
        assert_eq!(
            (bp.want, bp.plan.kind),
            (1, PlanKind::Pass(PassReason::OnePiece))
        );
        // Warm it up: 10 ms frames, 2 sub-steps of 1 ms (base 8 ms).
        let feed = |t: u64, k: u32, c: u64| {
            let bp = BudgetedPlan {
                plan: CarStepPlan {
                    car: true,
                    kind: PlanKind::Split {
                        pieces: Pieces {
                            k,
                            step: 0.005,
                            last: 0.005,
                        },
                        cost_fn: COST,
                        extra: 0,
                    },
                },
                want: k,
                floor: 0,
            };
            cs.record_budget_frame(
                &bp,
                0.01,
                t,
                CallTimes {
                    substep_ns: u64::from(k) * c,
                    ..CallTimes::default()
                },
            );
        };
        for i in 0..40u64 {
            feed(i * 10_000_000, 2, 1_000_000);
        }
        assert!(cs.budget.estimates().warm());
        // s = 0.3, base 8 ms, c 1 ms: floor(0.3 · 8 / 0.7) = 3 pieces.
        let bp = cs.plan_budgeted(&m, THIS, 0.023, false);
        assert_eq!(bp.want, 5);
        assert!(matches!(
            bp.plan.kind,
            PlanKind::Split {
                pieces: Pieces { k: 3, .. },
                ..
            }
        ));
        // Expensive sub-steps: the budget allows one, the frame is the
        // original, bit-exact.
        let cs2 = CarStep::new();
        cs2.bind(&resolved(), CarStepMode::MaxStep(0.005));
        cs2.budget.bind(Some(0.1));
        cs2.arm();
        for i in 0..40u64 {
            let bp = BudgetedPlan {
                plan: CarStepPlan::pass(true, PassReason::Budget),
                want: 5,
                floor: 0,
            };
            cs2.record_budget_frame(
                &bp,
                0.02,
                i * 10_000_000,
                CallTimes {
                    whole_ns: 4_000_000,
                    ..CallTimes::default()
                },
            );
        }
        let bp = cs2.plan_budgeted(&m, THIS, 0.023, false);
        assert_eq!(
            (bp.want, bp.plan.kind),
            (5, PlanKind::Pass(PassReason::Budget))
        );
        // A hitch frame (dt 0.25: engine minimum 3): the budget leaves the
        // engine minimum, so the original runs its own 3 steps.
        let bp = cs2.plan_budgeted(&m, THIS, 0.25, false);
        assert_eq!(
            (bp.want, bp.plan.kind),
            (32, PlanKind::Pass(PassReason::Budget))
        );
        let x = cs2.stats.snapshot();
        assert_eq!((x.budget_frames, x.budget_limited), (40, 40));
        assert_eq!((x.budget_want, x.budget_run), (200, 40));
        assert!((x.want_mean() - 5.0).abs() < 1e-12 && (x.run_mean() - 1.0).abs() < 1e-12);
        assert!((x.limited_pct() - 100.0).abs() < 1e-12);
        // Kill switch and disarm: pass through, and the estimators go cold.
        let bp = cs.plan_budgeted(&m, THIS, 0.023, true);
        assert_eq!(bp.plan, CarStepPlan::pass(true, PassReason::Tripped));
        cs.record_budget_frame(&bp, 0.023, 1, CallTimes::default());
        assert!(!cs.budget.estimates().warm());
        for i in 0..40u64 {
            feed(i * 10_000_000, 2, 1_000_000);
        }
        cs.disarm();
        let bp = cs.plan_budgeted(&m, THIS, 0.023, false);
        assert_eq!(bp.plan, CarStepPlan::pass(true, PassReason::Disarmed));
        cs.record_budget_frame(&bp, 0.023, 1, CallTimes::default());
        assert_eq!(
            cs.budget.estimates(),
            crate::car_budget::BudgetEstimates::default()
        );
        // Re-arming starts cold too (at most two pieces).
        for i in 0..40u64 {
            feed(i * 10_000_000, 2, 1_000_000);
        }
        cs.arm();
        let bp = cs.plan_budgeted(&m, THIS, 0.023, false);
        assert!(matches!(
            bp.plan.kind,
            PlanKind::Split {
                pieces: Pieces { k: 2, .. },
                ..
            }
        ));
        assert_eq!(PassReason::Budget.name(), "budget");
    }

    /// One closed-loop run of the frame model: `period = base + k · c`
    /// (or the frame cap's period if longer), `dt = speed · period` of the
    /// previous frame, through the real plan, counters and estimators.
    struct LoopRun {
        /// `k` run per frame.
        k: Vec<u32>,
        /// Engine minimum per frame.
        k_min: Vec<u32>,
        /// `k_want` per frame.
        want: Vec<u32>,
        /// Frame period, ns.
        period: Vec<u64>,
        /// Estimators warm when the frame was planned.
        warm: Vec<bool>,
    }

    fn closed_loop(
        speed: f64,
        base_ns: u64,
        c_ns: u64,
        h: f32,
        share: f32,
        cap_ns: u64,
        frames: usize,
    ) -> LoopRun {
        let m = world(CAR);
        let cs = CarStep::new();
        cs.bind(&resolved(), CarStepMode::MaxStep(h));
        cs.budget.bind(Some(share));
        cs.arm();
        let mut r = LoopRun {
            k: Vec::new(),
            k_min: Vec::new(),
            want: Vec::new(),
            period: Vec::new(),
            warm: Vec::new(),
        };
        let mut t = 1_000_000_000u64;
        let mut prev = base_ns.max(cap_ns);
        for _ in 0..frames {
            let dt = (speed * prev as f64 / 1e9) as f32;
            let warm = cs.budget.estimates().warm();
            let bp = cs.plan_budgeted(&m, THIS, dt, false);
            let k = match bp.plan.kind {
                PlanKind::Split { pieces, .. } => pieces.k,
                PlanKind::Pass(_) => engine_steps(dt),
            };
            let car = u64::from(k) * c_ns;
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
            cs.record_budget_frame(&bp, dt, t, times);
            let period = (base_ns + car).max(cap_ns);
            r.k.push(k);
            r.k_min.push(engine_steps(dt));
            r.want.push(bp.want);
            r.period.push(period);
            r.warm.push(warm);
            t += period;
            prev = period;
        }
        r
    }

    /// The feedback loop of §36.14 (more sub-steps → longer frame → larger
    /// `dt` → more sub-steps) over a grid of CPUs, speeds, caps and shares,
    /// including the regime `speed · c >= h` where the plain cap runs away.
    #[test]
    fn closed_loop_settles_within_the_share_and_the_frame_bound() {
        const MS: u64 = 1_000_000;
        let frames = 1_500;
        let tail = 200;
        let mut rows = Vec::new();
        for &speed in &[1.0f64, 2.0, 4.0] {
            for &h in &[0.0083f32, 0.0166] {
                for &base in &[2 * MS, 5 * MS, 8 * MS, 16 * MS, 33 * MS] {
                    for &c in &[MS / 20, MS / 4, MS, 7 * MS / 4, 4 * MS, 10 * MS] {
                        for &s in &[0.1f32, 0.3, 0.5, 0.9] {
                            let r = closed_loop(speed, base, c, h, s, 0, frames);
                            let sf = f64::from(s);
                            let bound = base as f64 / (1.0 - sf);
                            for i in 0..frames {
                                let p = r.period[i] as f64;
                                assert!(r.k[i] >= r.k_min[i]);
                                if r.want[i] > 0 {
                                    assert!(r.k[i] <= r.want[i].max(r.k_min[i]));
                                }
                                if !r.warm[i] {
                                    assert!(r.k[i] <= WARM_PIECES_TEST.max(r.k_min[i]));
                                    continue;
                                }
                                // The frame bound, plus one step of
                                // granularity (the engine minimum).
                                assert!(
                                    p <= bound + (r.k_min[i] * c as u32) as f64 + 1.0,
                                    "speed {speed} h {h} base {base} c {c} s {s}: frame {i} {p} > {bound}"
                                );
                                // The share holds whenever the budget, not
                                // the engine minimum, set k.
                                if r.k[i] > r.k_min[i] {
                                    let car = f64::from(r.k[i]) * c as f64;
                                    assert!(car / p <= sf + 1e-9, "share {}", car / p);
                                }
                            }
                            let ks = &r.k[frames - tail..];
                            let (lo, hi) = (*ks.iter().min().unwrap(), *ks.iter().max().unwrap());
                            assert!(
                                hi - lo <= 1,
                                "speed {speed} h {h} base {base} c {c} s {s}: k {lo}..{hi}"
                            );
                            let n = tail as f64;
                            let k_mean = ks.iter().map(|&k| f64::from(k)).sum::<f64>() / n;
                            let p_mean = r.period[frames - tail..].iter().sum::<u64>() as f64 / n;
                            let w_mean = r.want[frames - tail..]
                                .iter()
                                .map(|&k| f64::from(k))
                                .sum::<f64>()
                                / n;
                            rows.push((
                                speed,
                                base,
                                c,
                                h,
                                s,
                                w_mean,
                                k_mean,
                                p_mean,
                                k_mean * c as f64 / p_mean,
                            ));
                        }
                    }
                }
            }
        }
        // `cargo test -- --nocapture` prints the table (§36.14).
        println!("speed base_ms c_ms h share | k_want k frame_ms car_share");
        for (speed, base, c, h, s, w, k, p, sh) in rows {
            println!(
                "{speed} {:.2} {:.3} {h} {s} | {w:.2} {k:.2} {:.3} {:.3}",
                base as f64 / 1e6,
                c as f64 / 1e6,
                p / 1e6,
                sh
            );
        }
    }

    const WARM_PIECES_TEST: u32 = crate::car_budget::WARM_PIECES;

    /// With the §36.12 frame cap the wait counts as frame time outside the
    /// car step, so `base` shrinks as `k` grows (`base = max(W, T − k·c)`).
    /// Every frame stays within `max(T, W / (1 − s))` plus one sub-step;
    /// the share holds once settled. Right after warm-up the first budget
    /// can use part of the wait beyond the share (the warm-up frames ran
    /// two pieces, so they saw a longer wait), which only fills idle time:
    /// the frame stays at the cap.
    #[test]
    fn closed_loop_with_the_frame_cap() {
        const MS: u64 = 1_000_000;
        let frames = 2_000;
        for &(cap, base, c, s) in &[
            (16_666_667u64, 5 * MS, MS, 0.3f32),
            (16_666_667, 5 * MS, MS / 4, 0.5),
            (16_666_667, 12 * MS, 2 * MS, 0.9),
            (33_333_333, 8 * MS, 7 * MS / 4, 0.3),
        ] {
            let r = closed_loop(2.0, base, c, 0.0083, s, cap, frames);
            let sf = f64::from(s);
            for i in 0..frames {
                if !r.warm[i] {
                    continue;
                }
                let p = r.period[i] as f64;
                let bound = (base as f64 / (1.0 - sf)).max(cap as f64);
                assert!(
                    p <= bound + c as f64 + 1.0,
                    "{cap} {base} {c} {s}: {p} > {bound}"
                );
                if i >= frames - 300 && r.k[i] > r.k_min[i] {
                    let car = f64::from(r.k[i]) * c as f64;
                    // Granularity: one sub-step on top of the share.
                    assert!(car / p <= sf + c as f64 / p + 1e-9, "{}", car / p);
                }
            }
            let ks = &r.k[frames - 300..];
            let (lo, hi) = (*ks.iter().min().unwrap(), *ks.iter().max().unwrap());
            assert!(hi - lo <= 1, "{cap} {base} {c} {s}: k {lo}..{hi}");
            println!(
                "cap {:.2} ms base {:.2} c {:.3} s {s}: k {lo}..{hi}, frame {:.3} ms",
                cap as f64 / 1e6,
                base as f64 / 1e6,
                c as f64 / 1e6,
                r.period[frames - 1] as f64 / 1e6
            );
        }
    }

    /// §36.38: the floor parses like the share: an integer in `[10, 240]`,
    /// only with the max and never with the split; with the share too.
    #[test]
    fn env_floor_only_with_the_max_and_never_with_the_split() {
        let c = cfg(&[(CAR_STEP_MAX_ENV, "0.0111")]).unwrap();
        assert_eq!(c.floor_fps, None, "absent: no floor");
        let c = cfg(&[
            (CAR_STEP_MAX_ENV, "0.0111"),
            (CAR_STEP_FLOOR_FPS_ENV, " 60 "),
        ])
        .unwrap();
        assert_eq!(
            (c.mode, c.floor_fps, c.share),
            (Some(CarStepMode::MaxStep(0.0111)), Some(60), None)
        );
        for ok in [10u32, 30, 144, 240] {
            let v = ok.to_string();
            let c = cfg(&[(CAR_STEP_MAX_ENV, "0.01"), (CAR_STEP_FLOOR_FPS_ENV, &v)]).unwrap();
            assert_eq!(c.floor_fps, Some(ok));
        }
        let c = cfg(&[
            (CAR_STEP_MAX_ENV, "0.01"),
            (CAR_STEP_SHARE_ENV, "0.3"),
            (CAR_STEP_FLOOR_FPS_ENV, "60"),
        ])
        .unwrap();
        assert_eq!((c.share, c.floor_fps), (Some(0.3), Some(60)));
        // The settings text is the mode's own (the floor is in its lines).
        assert_eq!(c.to_string(), CarStepMode::MaxStep(0.01).to_string());
        for bad in ["9", "241", "0", "60.0", "-60", "", "x", "1e2", "sixty"] {
            let e = cfg(&[(CAR_STEP_MAX_ENV, "0.01"), (CAR_STEP_FLOOR_FPS_ENV, bad)]).unwrap_err();
            assert_eq!(
                (e.var, e.value.as_str(), e.problem),
                (CAR_STEP_FLOOR_FPS_ENV, bad, CarStepEnvProblem::Value)
            );
            assert_eq!(
                e.to_string(),
                format!("SC13_CAR_STEP_FLOOR_FPS={bad:?}: expected an integer in [10, 240]")
            );
        }
        let e = cfg(&[(CAR_STEP_FLOOR_FPS_ENV, "60")]).unwrap_err();
        assert_eq!(e.problem, CarStepEnvProblem::FloorWithoutMax);
        assert_eq!(
            e.to_string(),
            "SC13_CAR_STEP_FLOOR_FPS=\"60\": a floor needs SC13_CAR_STEP_MAX, which is not set"
        );
        for pairs in [
            &[(CAR_STEP_SPLIT_ENV, "2"), (CAR_STEP_FLOOR_FPS_ENV, "60")][..],
            &[
                (CAR_STEP_SPLIT_ENV, "1"),
                (CAR_STEP_MAX_ENV, "0.01"),
                (CAR_STEP_FLOOR_FPS_ENV, "60"),
            ][..],
        ] {
            let e = cfg(pairs).unwrap_err();
            assert_eq!(e.problem, CarStepEnvProblem::FloorWithSplit, "{pairs:?}");
            assert_eq!(
                e.to_string(),
                "SC13_CAR_STEP_FLOOR_FPS=\"60\": not valid with SC13_CAR_STEP_SPLIT; a floor needs SC13_CAR_STEP_MAX alone"
            );
        }
        // Extra sub-steps without the max: the floor is the error.
        let e = cfg(&[(CAR_STEP_EXTRA_ENV, "2"), (CAR_STEP_FLOOR_FPS_ENV, "60")]).unwrap_err();
        assert_eq!(e.problem, CarStepEnvProblem::FloorWithoutMax);
        // With the pad (the emulated slow CPU).
        let c = cfg(&[
            (CAR_STEP_MAX_ENV, "0.0111"),
            (CAR_STEP_FLOOR_FPS_ENV, "60"),
            (crate::car_pad::CAR_STEP_PAD_ENV, "4"),
        ])
        .unwrap();
        assert_eq!((c.floor_fps, c.pad), (Some(60), 4));
    }

    /// §36.38: with a floor bound the warm-up runs the engine minimum (a
    /// budget pass-through when more was asked for), the warm plan follows
    /// [`crate::car_budget::plan_pieces`], the flags and counters are
    /// recorded, and the kill switch or a disarm makes the estimators cold.
    #[test]
    fn budgeted_plan_with_a_floor() {
        use crate::car_budget::{Entry, FloorEstimates, G_ONE};
        let m = world(CAR);
        let cs = CarStep::new();
        cs.bind(&resolved(), CarStepMode::MaxStep(0.005));
        cs.budget.bind_floor(Some(60), 0, false);
        cs.arm();
        // Cold: the engine minimum, a budget pass-through, floor-limited.
        let bp = cs.plan_budgeted(&m, THIS, 0.023, false);
        assert_eq!(
            (bp.want, bp.plan.kind, bp.floor),
            (5, PlanKind::Pass(PassReason::Budget), FLOOR_LIMITED)
        );
        // One piece asked for: the plain one-piece pass, not limited.
        let bp = cs.plan_budgeted(&m, THIS, 0.004, false);
        assert_eq!(
            (bp.want, bp.plan.kind, bp.floor),
            (1, PlanKind::Pass(PassReason::OnePiece), 0)
        );
        // Warm it up: 10 ms frames at the engine minimum (one step of 1 ms):
        // W_min 10 ms, P 10 ms, c 1 ms. T* 16.667 ms: k_fit =
        // floor(0.85 · 6.667) = 5.
        let mut t = 1_000_000_000u64;
        for _ in 0..40 {
            let bp = cs.plan_budgeted(&m, THIS, 0.004, false);
            assert_eq!(bp.plan.kind, PlanKind::Pass(PassReason::OnePiece));
            cs.record_budget_frame_floor(
                &bp,
                0.004,
                Entry::at(t),
                CallTimes {
                    whole_ns: 1_000_000,
                    ..CallTimes::default()
                },
                0,
            );
            t += 10_000_000;
        }
        let e = cs.budget.floor_estimates();
        assert!(e.warm());
        assert_eq!(e.g(), G_ONE);
        // dt 0.049 at h 0.005: k_want 10, k = 1 + 5.
        let bp = cs.plan_budgeted(&m, THIS, 0.049, false);
        assert_eq!((bp.want, bp.floor), (10, FLOOR_LIMITED));
        assert!(matches!(
            bp.plan.kind,
            PlanKind::Split {
                pieces: Pieces { k: 6, .. },
                ..
            }
        ));
        // k_want within the room: the plain plan, not limited.
        let bp = cs.plan_budgeted(&m, THIS, 0.023, false);
        assert_eq!((bp.want, bp.floor), (5, 0));
        assert!(matches!(
            bp.plan.kind,
            PlanKind::Split {
                pieces: Pieces { k: 5, .. },
                ..
            }
        ));
        // Long frames: under the floor, the original.
        for _ in 0..40 {
            let bp = cs.plan_budgeted(&m, THIS, 0.004, false);
            cs.record_budget_frame_floor(
                &bp,
                0.004,
                Entry::at(t),
                CallTimes {
                    whole_ns: 1_000_000,
                    ..CallTimes::default()
                },
                0,
            );
            t += 30_000_000;
        }
        let bp = cs.plan_budgeted(&m, THIS, 0.049, false);
        assert_eq!(
            (bp.want, bp.plan.kind, bp.floor),
            (
                10,
                PlanKind::Pass(PassReason::Budget),
                FLOOR_LIMITED | FLOOR_UNDER
            )
        );
        cs.stats.reset();
        cs.record_budget_frame_floor(
            &bp,
            0.049,
            Entry::at(t),
            CallTimes {
                whole_ns: 1_000_000,
                ..CallTimes::default()
            },
            0,
        );
        let x = cs.stats.snapshot();
        assert_eq!(
            (
                x.budget_frames,
                x.budget_limited,
                x.floor_limited,
                x.floor_under,
                x.floor_w,
                x.floor_w_cpu,
                x.floor_cpu_fail
            ),
            (1, 1, 1, 1, 1, 0, 0)
        );
        // A share-only CarStep never counts floor fields.
        let cs2 = CarStep::new();
        cs2.bind(&resolved(), CarStepMode::MaxStep(0.005));
        cs2.budget.bind(Some(0.3));
        cs2.arm();
        let bp = cs2.plan_budgeted(&m, THIS, 0.023, false);
        assert_eq!(bp.floor, 0);
        cs2.record_budget_frame_floor(
            &bp,
            0.023,
            Entry::at(1),
            CallTimes {
                substep_ns: 1_000,
                ..CallTimes::default()
            },
            0,
        );
        let x = cs2.stats.snapshot();
        assert_eq!((x.floor_limited, x.floor_under, x.floor_w), (0, 0, 0));
        // Kill switch and disarm: pass through, cold estimators.
        let bp = cs.plan_budgeted(&m, THIS, 0.049, true);
        assert_eq!(bp.plan, CarStepPlan::pass(true, PassReason::Tripped));
        assert_eq!(bp.floor, 0);
        cs.record_budget_frame_floor(&bp, 0.049, Entry::at(t), CallTimes::default(), 0);
        assert_eq!(cs.budget.floor_estimates(), FloorEstimates::default());
        cs.disarm();
        let bp = cs.plan_budgeted(&m, THIS, 0.049, false);
        assert_eq!(bp.plan, CarStepPlan::pass(true, PassReason::Disarmed));
        // A split mode never uses the floor.
        let cs3 = CarStep::new();
        cs3.bind(&resolved(), CarStepMode::Split(3));
        cs3.budget.bind_floor(Some(60), 0, false);
        cs3.arm();
        let bp = cs3.plan_budgeted(&m, THIS, 0.023, false);
        assert_eq!((bp.want, bp.floor), (0, 0));
        assert!(matches!(
            bp.plan.kind,
            PlanKind::Split {
                pieces: Pieces { k: 3, .. },
                ..
            }
        ));
    }

    #[test]
    fn floor_counters_add_up_and_reset() {
        use crate::car_budget::FloorObs;
        let s = CarStepStats::new();
        s.record_floor(
            FLOOR_LIMITED,
            FloorObs {
                w: true,
                cpu: true,
                cpu_fail: false,
            },
        );
        s.record_floor(
            FLOOR_LIMITED | FLOOR_UNDER,
            FloorObs {
                w: true,
                cpu: false,
                cpu_fail: true,
            },
        );
        s.record_floor(0, FloorObs::default());
        let x = s.snapshot();
        assert_eq!(
            (
                x.floor_limited,
                x.floor_under,
                x.floor_w,
                x.floor_w_cpu,
                x.floor_cpu_fail
            ),
            (2, 1, 2, 1, 1)
        );
        let d = x.since(&CarStepSnapshot {
            floor_limited: 1,
            floor_w: 2,
            ..CarStepSnapshot::default()
        });
        assert_eq!(
            (d.floor_limited, d.floor_under, d.floor_w, d.floor_w_cpu),
            (1, 1, 0, 1)
        );
        s.reset();
        assert_eq!(s.snapshot(), CarStepSnapshot::default());
    }

    #[test]
    fn budget_counters_add_up_and_reset() {
        let s = CarStepStats::new();
        s.record_budget(5, 3, true);
        s.record_budget(2, 2, false);
        let x = s.snapshot();
        assert_eq!(
            (
                x.budget_frames,
                x.budget_limited,
                x.budget_want,
                x.budget_run
            ),
            (2, 1, 7, 5)
        );
        assert!((x.limited_pct() - 50.0).abs() < 1e-12);
        let d = x.since(&CarStepSnapshot {
            budget_frames: 1,
            budget_want: 5,
            ..CarStepSnapshot::default()
        });
        assert_eq!((d.budget_frames, d.budget_want, d.budget_run), (1, 2, 5));
        s.reset();
        assert_eq!(s.snapshot(), CarStepSnapshot::default());
        assert_eq!(CarStepSnapshot::default().want_mean(), 0.0);
    }

    #[test]
    fn env_extra_alone_or_with_the_split_never_with_the_max_or_the_share() {
        let c = cfg(&[(CAR_STEP_EXTRA_ENV, "3")]).unwrap();
        assert_eq!(
            (c.mode, c.share, c.extra),
            (Some(CarStepMode::Split(1)), None, Some(3))
        );
        assert!(c.requested() && c.splits(), "extra changes frames");
        assert_eq!(c.to_string(), "split 1 + extra 3 x 0.00012207031");
        let c = cfg(&[(CAR_STEP_EXTRA_ENV, " 7 "), (CAR_STEP_SPLIT_ENV, "2")]).unwrap();
        assert_eq!((c.mode, c.extra), (Some(CarStepMode::Split(2)), Some(7)));
        let c = cfg(&[(CAR_STEP_EXTRA_ENV, "1"), (CAR_STEP_SPLIT_ENV, "1")]).unwrap();
        assert_eq!((c.mode, c.extra), (Some(CarStepMode::Split(1)), Some(1)));
        assert!(c.splits(), "split 1 + extra is not timing only");
        // Without the variable: no extra, and the text is the mode's own.
        let c = cfg(&[(CAR_STEP_SPLIT_ENV, "1")]).unwrap();
        assert_eq!(c.extra, None);
        assert_eq!(c.to_string(), "split 1 (timing only)");
        assert_eq!(cfg(&[]).unwrap().to_string(), "off");
        let c = cfg(&[(CAR_STEP_MAX_ENV, "0.01"), (CAR_STEP_SHARE_ENV, "0.3")]).unwrap();
        assert_eq!((c.extra, c.to_string().as_str()), (None, "max 0.01"));
        for bad in ["0", "8", "2.0", "x", "", "-1"] {
            let e = cfg(&[(CAR_STEP_EXTRA_ENV, bad)]).unwrap_err();
            assert_eq!(
                (e.var, e.value.as_str(), e.problem),
                (CAR_STEP_EXTRA_ENV, bad, CarStepEnvProblem::Value)
            );
            assert!(e.to_string().contains("[1, 7]"), "{e}");
        }
        let e = cfg(&[(CAR_STEP_EXTRA_ENV, "2"), (CAR_STEP_MAX_ENV, "0.01")]).unwrap_err();
        assert_eq!(e.problem, CarStepEnvProblem::ExtraWithMax);
        assert!(e.to_string().contains(CAR_STEP_MAX_ENV), "{e}");
        let e = cfg(&[
            (CAR_STEP_EXTRA_ENV, "2"),
            (CAR_STEP_MAX_ENV, "0.01"),
            (CAR_STEP_SHARE_ENV, "0.3"),
        ])
        .unwrap_err();
        assert_eq!(e.problem, CarStepEnvProblem::ExtraWithMax);
        let e = cfg(&[(CAR_STEP_EXTRA_ENV, "2"), (CAR_STEP_SHARE_ENV, "0.3")]).unwrap_err();
        assert_eq!(
            (e.var, e.problem),
            (CAR_STEP_EXTRA_ENV, CarStepEnvProblem::ExtraWithShare)
        );
        assert!(e.to_string().contains(CAR_STEP_SHARE_ENV), "{e}");
        // An invalid split is still an error with extra sub-steps.
        assert_eq!(
            cfg(&[(CAR_STEP_EXTRA_ENV, "2"), (CAR_STEP_SPLIT_ENV, "9")])
                .unwrap_err()
                .var,
            CAR_STEP_SPLIT_ENV
        );
    }

    /// §36.17: skips only with extra sub-steps; empty and unknown lists
    /// rejected; the cull counter with any mode, never without one; the
    /// text and the plain modes are unchanged when neither is set.
    #[test]
    fn env_skip_only_with_extra_and_cull_count_with_any_mode() {
        use crate::substep_skip::{PHYSICS_GROUPS, SkipGroup};
        let x = CAR_STEP_EXTRA_ENV;
        let k = CAR_STEP_EXTRA_SKIP_ENV;
        let cc = CAR_STEP_CULL_COUNT_ENV;
        let c = cfg(&[(x, "1"), (k, "physics")]).unwrap();
        assert_eq!(
            (c.extra, c.skip, c.cull_count),
            (Some(1), PHYSICS_GROUPS, false)
        );
        assert_eq!(
            c.to_string(),
            "split 1 + extra 1 x 0.00012207031 (extra pieces skip sort,prepass,follow,lotfollow,integrate,lotmove)"
        );
        let c = cfg(&[(x, "2"), (CAR_STEP_SPLIT_ENV, "2"), (k, "cull, spawn")]).unwrap();
        assert_eq!(c.skip, SkipGroup::Cull.bit() | SkipGroup::Spawn.bit());
        assert!(c.splits());
        for (pairs, problem) in [
            (vec![(k, "cull")], CarStepEnvProblem::SkipWithoutExtra),
            (
                vec![(CAR_STEP_SPLIT_ENV, "2"), (k, "cull")],
                CarStepEnvProblem::SkipWithoutExtra,
            ),
            (vec![(x, "1"), (k, "")], CarStepEnvProblem::SkipEmpty),
            (vec![(x, "1"), (k, "cull,")], CarStepEnvProblem::SkipEmpty),
            (vec![(x, "1"), (k, "cache")], CarStepEnvProblem::SkipUnknown),
            (
                vec![(x, "1"), (k, "follow;cull")],
                CarStepEnvProblem::SkipUnknown,
            ),
            (vec![(cc, "1")], CarStepEnvProblem::CullCountWithoutHook),
            (vec![(cc, "yes")], CarStepEnvProblem::Value),
            (
                vec![(CAR_STEP_SPLIT_ENV, "1"), (cc, "2")],
                CarStepEnvProblem::Value,
            ),
        ] {
            let e = cfg(&pairs).unwrap_err();
            assert_eq!(e.problem, problem, "{pairs:?}");
            assert!(!e.to_string().is_empty());
        }
        let e = cfg(&[(x, "1"), (k, "cache")]).unwrap_err();
        assert!(e.to_string().contains("compact,sort,prepass"), "{e}");
        assert!(
            cfg(&[(cc, "1")])
                .unwrap_err()
                .to_string()
                .contains(CAR_STEP_SPLIT_ENV)
        );
        // The cull counter with every mode that installs slot 37.
        for pairs in [
            vec![(CAR_STEP_SPLIT_ENV, "1"), (cc, "1")],
            vec![(CAR_STEP_SPLIT_ENV, "3"), (cc, " 1 ")],
            vec![(CAR_STEP_MAX_ENV, "0.01"), (cc, "1")],
            vec![
                (CAR_STEP_MAX_ENV, "0.01"),
                (CAR_STEP_SHARE_ENV, "0.3"),
                (cc, "1"),
            ],
            vec![(x, "2"), (cc, "1")],
        ] {
            let c = cfg(&pairs).unwrap();
            assert!(c.cull_count && c.requested(), "{pairs:?}");
            assert!(c.to_string().ends_with(" + cull count"));
        }
        let c = cfg(&[(CAR_STEP_SPLIT_ENV, "1"), (cc, "1")]).unwrap();
        assert!(!c.splits(), "the counter alone is timing only");
        assert_eq!(c.to_string(), "split 1 (timing only) + cull count");
        // `0` = off, also without a mode.
        assert_eq!(cfg(&[(cc, "0")]).unwrap(), CarStepConfig::default());
        let c = cfg(&[(x, "1"), (cc, "0")]).unwrap();
        assert!(!c.cull_count);
        assert_eq!(c.to_string(), "split 1 + extra 1 x 0.00012207031");
    }

    fn extra_sum(p: &Pieces, n: u32) -> f64 {
        sum(p) + f64::from(n) * f64::from(EXTRA_STEP)
    }

    #[test]
    fn extra_pieces_examples_and_pass_through_cases() {
        assert_eq!(f64::from(EXTRA_STEP), 2f64.powi(-13));
        assert_eq!(EXTRA_STEP, 8.0 * ENGINE_MIN_STEP);
        // Example frames (§36.16 table; `--nocapture` prints them).
        println!("dt k n | physics pieces | extra | sum - dt");
        for (dt, k, n) in [
            (0.023f32, 1u32, 1u32),
            (0.023, 1, 3),
            (0.023, 2, 1),
            (0.0115, 1, 1),
            (0.0166, 2, 7),
            (0.1, 1, 7),
            (0.1, 8, 7),
            (0.25, 1, 1),
            (0.0019, 1, 1),
            (0.00195, 1, 1),
            (0.0136, 1, 7),
            (0.0137, 1, 7),
            (0.0083, 8, 1),
        ] {
            match extra_pieces(dt, k, n) {
                Ok(p) => println!(
                    "{dt} {k} {n} | {} x {} + {} | {n} x {EXTRA_STEP} | {:e}",
                    p.k - 1,
                    p.step,
                    p.last,
                    extra_sum(&p, n) - f64::from(dt)
                ),
                Err(r) => println!("{dt} {k} {n} | pass {}", r.name()),
            }
        }
        // One physics piece: dt - n · 2^-13.
        let p = extra_pieces(0.023, 1, 1).unwrap();
        assert_eq!(p.k, 1);
        assert_eq!(p.last, (f64::from(0.023f32) - f64::from(EXTRA_STEP)) as f32);
        let p = extra_pieces(0.023, 2, 3).unwrap();
        assert_eq!(p.k, 2);
        assert!((f64::from(p.step) - (0.023 - 3.0 * 1.220_703_125e-4) / 2.0).abs() < 1e-8);
        // The engine minimum applies: the engine runs its own pieces.
        assert_eq!(extra_pieces(0.1, 8, 7).map(|p| p.k), Ok(8));
        assert_eq!(extra_pieces(0.100_001, 1, 1), Err(PassReason::ExtraLarge));
        assert_eq!(extra_pieces(0.25, 2, 1), Err(PassReason::ExtraLarge));
        assert_eq!(extra_pieces(5.0, 2, 1), Err(PassReason::ExtraLarge));
        // Too short: the tiny pieces would be more than 1/16 of the frame.
        let edge = (16.0 * f64::from(EXTRA_STEP)) as f32;
        assert!(extra_pieces(edge, 1, 1).is_ok());
        assert_eq!(
            extra_pieces(edge.next_down(), 1, 1),
            Err(PassReason::ExtraSmall)
        );
        // 16 · 7 · 2^-13 = 0.013671875.
        assert_eq!(extra_pieces(0.0136, 1, 7), Err(PassReason::ExtraSmall));
        assert!(extra_pieces(0.0137, 1, 7).is_ok());
        assert_eq!(extra_pieces(1.0e-6, 8, 1), Err(PassReason::ExtraSmall));
        // Not finite / not positive / out of range: fail closed.
        assert_eq!(extra_pieces(f32::NAN, 1, 1), Err(PassReason::NonFinite));
        assert_eq!(
            extra_pieces(f32::INFINITY, 1, 1),
            Err(PassReason::NonFinite)
        );
        assert_eq!(extra_pieces(0.0, 1, 1), Err(PassReason::NonPositive));
        assert_eq!(extra_pieces(-0.02, 1, 1), Err(PassReason::NonPositive));
        for (k, n) in [(0, 1), (9, 1), (1, 0), (1, 8), (2, u32::MAX)] {
            assert_eq!(
                extra_pieces(0.023, k, n),
                Err(PassReason::CheckFailed),
                "{k} {n}"
            );
        }
        assert_eq!(PassReason::ExtraSmall.name(), "extra_small");
        assert_eq!(PassReason::ExtraLarge.name(), "extra_large");
    }

    #[test]
    fn extra_pieces_add_back_to_dt_and_stay_in_the_engine_range() {
        let mut dt = 1.0e-4f32;
        let mut ok = 0u32;
        while dt <= 0.2 {
            for k in 1..=MAX_SPLIT {
                for n in 1..=MAX_EXTRA {
                    let Ok(p) = extra_pieces(dt, k, n) else {
                        let r = extra_pieces(dt, k, n).unwrap_err();
                        let tail = f64::from(n) * f64::from(EXTRA_STEP);
                        if dt > ENGINE_MAX_STEP {
                            assert_eq!(r, PassReason::ExtraLarge);
                        } else {
                            assert_eq!(r, PassReason::ExtraSmall, "{dt} {k} {n}");
                            assert!(f64::from(dt) < 16.0 * tail, "{dt} {k} {n}");
                        }
                        continue;
                    };
                    ok += 1;
                    assert_eq!(p.k, k);
                    assert!(p.step <= ENGINE_MAX_STEP && p.last <= ENGINE_MAX_STEP);
                    assert!(p.step > ENGINE_MIN_STEP && p.last > ENGINE_MIN_STEP);
                    // As exact as the plain split's remainder: one f32
                    // rounding of the last piece.
                    let err = (extra_sum(&p, n) - f64::from(dt)).abs();
                    assert!(err <= f64::from(dt) * 1e-7, "{dt} {k} {n} {p:?} {err}");
                    assert!(
                        f64::from(n) * f64::from(EXTRA_STEP) <= f64::from(dt) / 16.0,
                        "{dt} {n}"
                    );
                }
            }
            dt *= 1.03;
        }
        assert!(ok > 1_000, "{ok}");
    }

    #[test]
    fn plan_with_extra_follows_the_split_the_kill_switch_and_the_checks() {
        let m = world(CAR);
        let cs = CarStep::new();
        cs.bind(&resolved(), CarStepMode::Split(2));
        cs.bind_extra(3);
        assert_eq!(cs.extra(), 3);
        assert_eq!(
            cs.plan(&m, THIS, 0.023, false),
            CarStepPlan::pass(true, PassReason::Disarmed)
        );
        cs.arm();
        let pieces = extra_pieces(0.023, 2, 3).unwrap();
        let want = CarStepPlan {
            car: true,
            kind: PlanKind::Split {
                pieces,
                cost_fn: COST,
                extra: 3,
            },
        };
        assert_eq!(cs.plan(&m, THIS, 0.023, false), want);
        assert_eq!(
            cs.plan_budgeted(&m, THIS, 0.023, false),
            BudgetedPlan {
                plan: want,
                want: 0,
                floor: 0,
            }
        );
        for (dt, r) in [
            (0.25, PassReason::ExtraLarge),
            (0.001, PassReason::ExtraSmall),
            (0.0, PassReason::NonPositive),
            (f32::NAN, PassReason::NonFinite),
        ] {
            assert_eq!(
                cs.plan(&m, THIS, dt, false),
                CarStepPlan::pass(true, r),
                "{dt}"
            );
        }
        assert_eq!(
            cs.plan(&m, THIS, 0.023, true),
            CarStepPlan::pass(true, PassReason::Tripped)
        );
        assert_eq!(
            cs.plan(&world(0xCAD3_7BD0), THIS, 0.023, false),
            CarStepPlan::pass(false, PassReason::NotCar)
        );
        assert_eq!(
            cs.plan(&SparseMemory::new(), 0x1234_5678, 0.023, false),
            CarStepPlan::pass(false, PassReason::CheckFailed)
        );
        let mut m3 = world(CAR);
        m3.poke(VT + 0xFC, 0u32);
        assert_eq!(
            cs.plan(&m3, THIS, 0.023, false),
            CarStepPlan::pass(true, PassReason::CheckFailed)
        );
        // Split 1 + extra: one physics piece through the split path.
        cs.bind(&resolved(), CarStepMode::Split(1));
        assert_eq!(cs.extra(), 0, "bind clears the extra sub-steps");
        assert_eq!(
            cs.plan(&m, THIS, 0.023, false),
            CarStepPlan::pass(true, PassReason::Timing)
        );
        cs.bind_extra(1);
        let p = cs.plan(&m, THIS, 0.023, false);
        assert!(matches!(
            p.kind,
            PlanKind::Split {
                pieces: Pieces { k: 1, .. },
                extra: 1,
                ..
            }
        ));
        // Extra with a max mode or out of range: fail closed.
        cs.bind(&resolved(), CarStepMode::MaxStep(0.01));
        cs.bind_extra(2);
        assert_eq!(
            cs.plan(&m, THIS, 0.023, false),
            CarStepPlan::pass(true, PassReason::CheckFailed)
        );
        cs.bind(&resolved(), CarStepMode::Split(2));
        cs.bind_extra(MAX_EXTRA + 1);
        assert_eq!(
            cs.plan(&m, THIS, 0.023, false),
            CarStepPlan::pass(true, PassReason::CheckFailed)
        );
        cs.disarm();
        assert_eq!(
            cs.plan(&m, THIS, 0.023, false),
            CarStepPlan::pass(true, PassReason::Disarmed)
        );
    }

    #[test]
    fn run_with_extra_is_slot63_the_physics_pieces_then_the_tiny_steps() {
        let pieces = extra_pieces(0.023, 2, 3).unwrap();
        let mut r = Rec::default();
        CarStepPlan {
            car: true,
            kind: PlanKind::Split {
                pieces,
                cost_fn: COST,
                extra: 3,
            },
        }
        .run(0.023, &mut r);
        assert_eq!(
            r.log,
            vec![
                ('c', 0.0),
                ('s', pieces.step),
                ('s', pieces.last),
                ('x', EXTRA_STEP),
                ('x', EXTRA_STEP),
                ('x', EXTRA_STEP),
            ]
        );
        let total: f64 = r.log[1..].iter().map(|(_, h)| f64::from(*h)).sum();
        assert!((total - f64::from(0.023f32)).abs() < 1e-9);
    }

    #[test]
    fn stats_count_extra_sub_steps_apart_from_the_physics() {
        let s = CarStepStats::new();
        let pieces = extra_pieces(0.023, 2, 3).unwrap();
        let plan = CarStepPlan {
            car: true,
            kind: PlanKind::Split {
                pieces,
                cost_fn: COST,
                extra: 3,
            },
        };
        for _ in 0..10 {
            s.record(
                &plan,
                0.023,
                CallTimes {
                    whole_ns: 0,
                    cost_ns: 100,
                    substep_ns: 2_000,
                    extra_ns: 600,
                },
            );
        }
        s.record(
            &CarStepPlan::pass(true, PassReason::ExtraLarge),
            0.25,
            CallTimes {
                whole_ns: 3_000,
                ..CallTimes::default()
            },
        );
        let x = s.snapshot();
        assert_eq!((x.car_calls, x.split_frames, x.max_k), (11, 10, 2));
        assert_eq!(x.substeps, 10 * 2 + 3, "physics only");
        assert_eq!(
            (
                x.extra_frames,
                x.extra_substeps,
                x.extra_physics,
                x.extra_ns
            ),
            (10, 30, 20, 6_000)
        );
        assert_eq!(
            (x.substep_ns, x.cost_ns, x.whole_ns),
            (20_000, 1_000, 3_000)
        );
        assert_eq!(x.car_ns(), 30_000);
        assert_eq!(x.pass[PassReason::ExtraLarge as usize], 1);
        // The effective step is the physics step.
        let want = (10.0 * f64::from(pieces.step) + 0.25 / 3.0) / 11.0;
        assert!((x.step_mean() - want).abs() < 1e-5, "{}", x.step_mean());
        assert!((x.extra_per_frame() - 30.0 / 11.0).abs() < 1e-12);
        assert!((x.extra_us_per_call() - 0.2).abs() < 1e-12);
        assert!((x.physics_us_per_call() - 1.0).abs() < 1e-12);
        let d = x.since(&CarStepSnapshot {
            extra_frames: 4,
            extra_substeps: 12,
            extra_physics: 8,
            extra_ns: 2_400,
            ..CarStepSnapshot::default()
        });
        assert_eq!(
            (
                d.extra_frames,
                d.extra_substeps,
                d.extra_physics,
                d.extra_ns
            ),
            (6, 18, 12, 3_600)
        );
        s.reset();
        assert_eq!(s.snapshot(), CarStepSnapshot::default());
        assert_eq!(CarStepSnapshot::default().extra_us_per_call(), 0.0);
    }

    /// §36.27: every mode in an OFF block: what would split becomes the
    /// plain pass-through `alt_off` (one original call with the game's
    /// `dt`); every pass-through keeps its reason; an ON block is exactly
    /// the plan without alternation.
    #[test]
    fn alt_off_blocks_pass_through_and_on_blocks_are_todays_plan() {
        let m = world(CAR);
        let drone = world(0xCAD3_7BD0);
        let check = |cs: &CarStep, what: &str, dts: &[f32]| {
            for &dt in dts {
                for (mem, this) in [(&m, THIS), (&drone, THIS), (&m, 0)] {
                    for tripped in [false, true] {
                        let today = cs.plan_budgeted(mem, this, dt, tripped);
                        let on = cs.plan_alt(mem, this, dt, tripped, false);
                        assert_eq!(on, today, "{what} dt {dt}: ON = today");
                        let off = cs.plan_alt(mem, this, dt, tripped, true);
                        match today.plan.kind {
                            PlanKind::Split { .. } => {
                                assert!(today.plan.car);
                                assert_eq!(
                                    off,
                                    BudgetedPlan::pass(true, PassReason::AltOff),
                                    "{what} dt {dt}"
                                );
                                // The plain original once with the game's dt.
                                let mut r = Rec::default();
                                off.plan.run(dt, &mut r);
                                assert_eq!(r.log, vec![('o', dt)], "{what} dt {dt}");
                            }
                            PlanKind::Pass(_) => {
                                assert_eq!(off, today, "{what} dt {dt}: a pass keeps its reason");
                            }
                        }
                    }
                }
            }
        };
        let dts = [0.004f32, 0.0083, 0.023, 0.05, 0.1, 0.23, 3.3, 0.0, f32::NAN];
        let cs = CarStep::new();
        // Split 2.
        cs.bind(&resolved(), CarStepMode::Split(2));
        cs.arm();
        assert!(matches!(
            cs.plan_alt(&m, THIS, 0.023, false, false).plan.kind,
            PlanKind::Split { .. }
        ));
        assert_eq!(
            cs.plan_alt(&m, THIS, 0.023, false, true),
            BudgetedPlan::pass(true, PassReason::AltOff)
        );
        check(&cs, "split 2", &dts);
        // Max step.
        cs.bind(&resolved(), CarStepMode::MaxStep(0.0083));
        cs.arm();
        check(&cs, "max 0.0083", &dts);
        // The time budget (cold: at most two pieces; want reported ON, 0 OFF).
        cs.bind(&resolved(), CarStepMode::MaxStep(0.005));
        cs.budget.bind(Some(0.3));
        cs.arm();
        let on = cs.plan_alt(&m, THIS, 0.023, false, false);
        assert_eq!(on.want, 5);
        assert_eq!(
            cs.plan_alt(&m, THIS, 0.023, false, true),
            BudgetedPlan::pass(true, PassReason::AltOff),
            "OFF: outside the budget (want 0)"
        );
        check(&cs, "max + budget", &dts);
        cs.budget.bind(None);
        // Extra sub-steps, alone and with the split.
        for k in [1, 2] {
            cs.bind(&resolved(), CarStepMode::Split(k));
            cs.bind_extra(3);
            cs.arm();
            assert!(matches!(
                cs.plan_alt(&m, THIS, 0.023, false, false).plan.kind,
                PlanKind::Split { extra: 3, .. }
            ));
            check(&cs, "extra", &dts);
        }
        // Timing only never splits: OFF changes nothing.
        cs.bind(&resolved(), CarStepMode::Split(1));
        cs.arm();
        assert_eq!(
            cs.plan_alt(&m, THIS, 0.023, false, true).plan,
            CarStepPlan::pass(true, PassReason::Timing)
        );
        check(&cs, "timing", &dts);
        // Disarmed.
        cs.bind(&resolved(), CarStepMode::Split(2));
        cs.disarm();
        check(&cs, "disarmed", &dts);
        // The pure override.
        let split = BudgetedPlan {
            plan: CarStepPlan {
                car: true,
                kind: PlanKind::Split {
                    pieces: Pieces {
                        k: 2,
                        step: 0.01,
                        last: 0.01,
                    },
                    cost_fn: COST,
                    extra: 0,
                },
            },
            want: 4,
            floor: 0,
        };
        assert_eq!(alt_override(split, false), split);
        assert_eq!(
            alt_override(split, true),
            BudgetedPlan::pass(true, PassReason::AltOff)
        );
        let foreign = BudgetedPlan {
            plan: CarStepPlan {
                car: false,
                ..split.plan
            },
            want: 0,
            floor: 0,
        };
        assert_eq!(
            alt_override(foreign, true),
            foreign,
            "never another instance"
        );
        assert_eq!(PassReason::AltOff.name(), "alt_off");
        assert_eq!(PassReason::AltOff as usize, PASS_REASONS - 1);
        // Counted under its own reason, as a pass-through frame.
        let st = CarStepStats::new();
        st.record(
            &CarStepPlan::pass(true, PassReason::AltOff),
            0.023,
            CallTimes {
                whole_ns: 7,
                ..CallTimes::default()
            },
        );
        let x = st.snapshot();
        assert_eq!(x.pass[PassReason::AltOff as usize], 1);
        assert_eq!(
            (x.pass_total(), x.pass_frames, x.whole_ns, x.substeps),
            (1, 1, 7, 1)
        );
    }

    /// §36.27: the frame read of the slot-8 hook.
    #[test]
    fn game_clock_frame_read_tells_a_drone_from_an_unreadable_minute() {
        use crate::alt_block::ClockRead;
        let clock = GameClock::from_profile(&EA_APP_10_3_6_0).unwrap();
        const SIM: u32 = 0x3000_0000;
        let mut m = world(CAR);
        m.poke(THIS + clock.vehicle_sim_offset, SIM);
        m.map_zeroed(SIM, 0x2000);
        m.poke(SIM, clock.sim_vtable);
        m.poke(SIM + 0x17a0, 28_800u32);
        assert_eq!(clock.read_frame(&m, THIS), ClockRead::Minute(28_800));
        let d = world(0xCAD3_7BD0);
        assert_eq!(clock.read_frame(&d, THIS), ClockRead::NotCar);
        assert_eq!(
            clock.read_frame(&world(CAR), THIS),
            ClockRead::Unreadable,
            "no simulator"
        );
        assert_eq!(
            clock.read_frame(&SparseMemory::new(), THIS),
            ClockRead::Unreadable
        );
        m.poke(SIM, 0x1111_0000u32);
        assert_eq!(
            clock.read_frame(&m, THIS),
            ClockRead::Unreadable,
            "foreign simulator"
        );
    }

    /// §36.27: an OFF frame feeds the budget estimators like a one-piece
    /// frame (the engine's own steps), and is not a budgeted frame.
    #[test]
    fn alt_off_frames_feed_the_budget_estimators_like_one_piece_frames() {
        let m = world(CAR);
        let a = CarStep::new();
        let b = CarStep::new();
        for cs in [&a, &b] {
            cs.bind(&resolved(), CarStepMode::MaxStep(0.005));
            cs.budget.bind(Some(0.3));
            cs.arm();
        }
        for i in 0..20u64 {
            let t = CallTimes {
                whole_ns: 1_000_000,
                ..CallTimes::default()
            };
            a.record_budget_frame(
                &BudgetedPlan::pass(true, PassReason::AltOff),
                0.004,
                i * 10_000_000,
                t,
            );
            b.record_budget_frame(
                &BudgetedPlan::pass(true, PassReason::OnePiece),
                0.004,
                i * 10_000_000,
                t,
            );
        }
        assert_eq!(a.budget.estimates(), b.budget.estimates());
        assert!(a.budget.estimates().c_n > 0);
        assert_eq!(a.stats.snapshot().budget_frames, 0);
        let off = a.plan_alt(&m, THIS, 0.023, false, true);
        assert_eq!(off.want, 0);
    }
}
