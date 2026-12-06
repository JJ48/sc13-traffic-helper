//! Main-thread engine session (portable; the Win32 hook only forwards here).
//!
//! One [`EngineSession`] lives behind the runtime's engine lock. The vehicle
//! `DtUpdate` hook calls [`EngineSession::on_tick`] (armed) or
//! [`EngineSession::on_tripped`] (kill switch set) once per engine tick,
//! **after** the original function returned, on the main simulation thread.
//!
//! Why after: vanilla rewrites `+0x84/+0x94` inside `DtUpdate` (vtable slot
//! 37, the per-vehicle step), and ~67% of the car LPA\* `UpdateVertex` reads
//! happen inside the *next* `DtUpdate` before that step (live probe,
//! `tools/windows-phase0/probe_extra_cost_phases.py`). Writing right after
//! `DtUpdate` therefore covers the between-tick reads and the next tick's
//! pre-step reads; vanilla's own rewrite is undone again one tick later.
//!
//! Three `SC::cTransportVehicle` instances share the hooked vtable
//! (cartraffic, drone, boat; same road graph). Only the instance whose
//! handler ID (`+0x30`) is the profile's car handler is processed; the
//! others return [`TickOutcome::NotCars`] before any state changes.
//!
//! Per car tick:
//!
//! 1. accumulate `dt`; every `update_interval_s` run a full pricing pass:
//!    read + validate the view, detect a city change (other `this` or graph
//!    pointer → reset mirror and writer), sync the mirror (no-op on an
//!    unchanged fingerprint), read loads, EMA + BPR, write;
//! 2. on every other tick re-validate the view and re-apply the cached
//!    targets where vanilla changed them (no pricing, allocation-free).
//!
//! Any read/validation error writes nothing; `max_consecutive_faults` errors
//! in a row are reported as [`TickOutcome::Fault`] so the runtime trips the
//! kill switch (`Fault`, re-armable).
//!
//! **Slot-63 mode (v4.1, opt-in, Phase 1 §24.1).** When the runtime verified
//! and installed the `cTransportVehicle` slot-63 hook (vanilla penalty writer
//! `0x7210B0`) and `bpr.stamp_changed` is set, it calls
//! [`EngineSession::set_penalty_hook`]. Pricing passes then only price, the
//! between-pass re-apply is skipped, and [`EngineSession::on_penalty_writer`]
//! (called right after the original slot 63, inside slot 37, before the
//! vehicle sub-steps) writes the targets and the notify `changed` stamps.
//!
//! **v4.2a (Stage 1, §27–§28).** [`SessionConfig::v4_2a`] turns BPR pricing
//! **off** (`enable_bpr = false`: vanilla's own slot-63 `2×/6×/16×`
//! penalties stay untouched — the §27 sweep showed that beats floored BPR),
//! keeps [`SignalConfig::v4_1`], and enables the link-entry hysteresis hook
//! ([`HystConfig::v4_2a`], installed by the runtime, see
//! [`crate::hyst_replan`]). Without BPR a car tick only syncs the mirror,
//! reads the link loads and drives the signal controller: it never touches
//! `+0x84/+0x94`, and the runtime never installs slot 63.
//!
//! **v4.2b (§27.3 / §28.5 / §30).** [`SessionConfig::v4_2b`] = BPR off,
//! v4.1 signals, [`HystConfig::v4_2b`] (link-entry `H_i ~ U[100, 300]` plus
//! the §30 stop-line timer nudge, see [`crate::stopline_nudge`]) and
//! [`LaneOptConfig::v4_2b`] (35 m lane-change veto + cached room-based entry
//! lane, installed by the runtime, see [`crate::lane_opt`]). Each `lane_opt`
//! part can be toggled on any preset with `SC13_LANE_VETO_35M` /
//! `SC13_LANE_OPT`, and the nudge on any hysteresis preset with
//! `SC13_STOPLINE_NUDGE`.
//!
//! **Stop-line nudge.** It needs engine calls (pool getter, candidate
//! lister), so it runs only through [`EngineSession::on_tick_with`] with an
//! engine and only after the runtime handed over a verified target
//! ([`EngineSession::set_stopline_target`]). It runs on the pricing cadence
//! right after a successful pass (cartraffic only, never while the kill
//! switch is tripped) and never faults the session: its errors are counted.

use crate::bpr_writer::{BprConfig, BprWriter, RestoreReport, TickReport, WriterError};
use crate::hyst_replan::{HystConfig, HystEngine, HystTarget, NoPinnedSteer, PinnedSteer};
use crate::lane_opt::LaneOptConfig;
use crate::memory::{EngineMemory, EngineMemoryExt};
use crate::mirror::{
    GraphSnapshot, Limits, LinkLoads, MirrorConfig, MirrorError, NotifyView, RoadMirror,
    SyncReport, TransportView, read_graph, read_link_loads,
};
use crate::od_persist::OdMode;
use crate::profiles::{BuildProfile, PenaltyWriterLayout};
use crate::signals::{
    AdaptiveSignalController, SignalConfig, SignalRestoreReport, SignalTickReport,
};
use crate::speed_mod::{SPEED_MULT_ENV, SpeedModConfig};
use crate::stopline_nudge::{StopLineNudger, StopLinePassReport, StopLineStatsSnapshot};

/// Session tunables.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SessionConfig {
    /// Writer settings.
    pub bpr: BprConfig,
    /// Adaptive traffic-signal settings.
    pub signals: SignalConfig,
    /// Mirror settings.
    pub mirror: MirrorConfig,
    /// Read bounds.
    pub limits: Limits,
    /// Consecutive failing ticks before asking for a kill-switch trip.
    pub max_consecutive_faults: u32,
    /// Also read every vehicle entry for "mean speeds" (diagnostic; off by
    /// default because counts alone drive the BPR curve).
    ///
    /// **WARNING (Phase 1 §25):** the averaged `+0x08` word of the `+0x110`
    /// link-vector entries is the *lateral lane coordinate*
    /// (`0.5 / 1.5 / 2.5`), not a speed; real speed is `cVehicleAgent +
    /// 0x15c` (via `cartraffic + 0x1d0`). Leave this off.
    pub read_speeds: bool,
    /// Write BPR congestion penalties into `+0x84/+0x94` (v4 / v4.1). `false`
    /// (v4.2a) leaves vanilla's penalties completely untouched and never asks
    /// for the slot-63 hook.
    pub enable_bpr: bool,
    /// v4.2a link-entry hysteresis (installed by the runtime; off by default).
    pub hyst: HystConfig,
    /// v4.2b `lane_opt` (installed by the runtime; off by default).
    pub lane_opt: LaneOptConfig,
    /// Ultra-Cheetah (installed by the runtime; `1.0` = off by default).
    pub speed_mod: SpeedModConfig,
    /// Phase 3a live bus de-clumping (`0x733df0` call-site hook; opt-in via
    /// [`BUS_DECLUMP_ENV`], `false` by default so existing presets stay
    /// unchanged).
    pub bus_declump: bool,
    /// Phase 3c live persistent OD binding ("merry-go-round" fix, §29.3):
    /// the four `SelectKey` / `ReserveStops` call-site hooks. Opt-in via
    /// [`OD_PERSIST_ENV`], `false` by default so existing presets stay
    /// unchanged.
    pub od_persist: bool,
    /// Phase 3c matching mode ([`OD_MODE_ENV`]; Vanilla+ by default).
    pub od_mode: OdMode,
    /// Phase 3c shadow mode ([`OD_SHADOW_ENV`], `false` by default): build
    /// the live roster and pin trips for telemetry only; no `ScanStop`
    /// filtering and no `PickNext` steering are installed.
    pub od_shadow: bool,
    /// Phase 3c commuter `PickNext` steering ([`OD_STEER_ENV`], `true` by
    /// default): `false` keeps `SelectKey` pinning + `ScanStop` filtering
    /// only (ablation).
    pub od_steer: bool,
    /// Phase 3c per-origin detour cap ratio ([`OD_DETOUR_RATIO_ENV`],
    /// default [`crate::od_persist::DEFAULT_MAX_DETOUR_RATIO`]).
    pub od_detour_ratio: f32,
    /// §36.10 car step split ([`crate::car_step::CAR_STEP_SPLIT_ENV`] /
    /// [`crate::car_step::CAR_STEP_MAX_ENV`]; off by default, on any
    /// preset), with the §36.14 time budget
    /// ([`crate::car_step::CAR_STEP_SHARE_ENV`]), the §36.16 extra
    /// sub-steps ([`crate::car_step::CAR_STEP_EXTRA_ENV`]) and the §36.17
    /// skips and cull counter, and the §36.38 floor
    /// ([`crate::car_step::CAR_STEP_FLOOR_FPS_ENV`]). The max and the floor
    /// can also come from the §36.31 level
    /// ([`crate::step_fix::STEP_FIX_ENV`] `budget` / `fixed`).
    pub car_step: crate::car_step::CarStepConfig,
    /// §36.11 vehicle update split
    /// ([`crate::vehicle_split::VEHICLE_UPDATE_SPLIT_ENV`]; off by default,
    /// on any preset, never with a car step split).
    pub vehicle_split: crate::vehicle_split::VehicleSplitConfig,
    /// §36.12 cartraffic frame-rate cap
    /// ([`crate::frame_cap::FRAME_CAP_FPS_ENV`]; off by default, on any
    /// preset). Pacing only: writes nothing into the engine, so it leaves
    /// [`Self::is_pure_vanilla`] unchanged.
    pub frame_cap: crate::frame_cap::FrameCapConfig,
    /// §36.19 exact memos inside the car sub-step
    /// ([`crate::fast_step::FAST_AGENT_LOOKUP_ENV`],
    /// [`crate::fast_step::FAST_CURVE_TABLE_ENV`]; off by default, on any
    /// preset, independent of every other setting). `verify` leaves
    /// [`Self::is_pure_vanilla`] unchanged; `on` does not.
    pub fast: crate::fast_step::FastStepConfig,
    /// §36.21 leader credit ([`crate::leader_credit::LEADER_CREDIT_ENV`]
    /// and its mode / value / guard variables; off by default, on any
    /// preset, independent of every other setting). `probe` leaves
    /// [`Self::is_pure_vanilla`] unchanged; a strength above 0 does not.
    /// The strength can also come from the §36.31 level
    /// ([`crate::step_fix::STEP_FIX_ENV`] other than `off`).
    pub leader: crate::leader_credit::LeaderCreditConfig,
    /// §36.23 horizon readers ([`crate::horizon::HORIZON_FACTOR_ENV`] or
    /// [`crate::horizon::HORIZON_STEP_ENV`], with the readers, stop-line
    /// floor and speed variables, and the §36.25 in-run experiment
    /// [`crate::horizon::HORIZON_GROUPS_ENV`] (each reader only for its
    /// group's cars) and [`crate::horizon::GROUP_SPEED_ENV`] (the per-group
    /// speed sampler), both `0` / `1`, default off, valid only with a
    /// reference step, and the §36.26 swap stub set
    /// [`crate::horizon::HORIZON_STUB_ENV`] (`lean` default, `full`); off
    /// by default, on any preset, independent of every other setting).
    /// Requested, it makes [`Self::is_pure_vanilla`] false.
    pub horizon: crate::horizon::HorizonConfig,
    /// §36.23 crossing counter ([`crate::crossing::CROSSING_COUNT_ENV`]; off
    /// by default, on any preset, alone or with any other setting). It only
    /// counts: [`Self::is_pure_vanilla`] is unchanged. §36.34: with
    /// [`crate::crossing::headway::CROSSING_HEADWAY_ENV`] also the
    /// discharge headway per `(link, dir, lane)` (only with the counter and
    /// the slot-37 car step hook; count / time only, vanilla unchanged).
    pub crossing: crate::crossing::CrossingConfig,
    /// §36.37 head-car release in the pre-pass
    /// ([`crate::head_release::HEAD_RELEASE_ENV`]; off by default, on any
    /// preset, independent of every other setting). `count` leaves
    /// [`Self::is_pure_vanilla`] unchanged (the originals run, their
    /// results are returned, nothing is written); `signal`, `merge` and
    /// `1` do not.
    pub head_release: crate::head_release::HeadReleaseConfig,
    /// §36.41 delay count ([`crate::delay_count::DELAY_COUNT_ENV`]; off by
    /// default, on any preset). Count only: every original runs and its
    /// result is returned untouched, so [`Self::is_pure_vanilla`] is
    /// unchanged. Refused with the settings that own the pre-pass call #6
    /// `0x7360b7` (extra sub-steps, the part timers, two-rate parts).
    pub delay: crate::delay_count::DelayConfig,
    /// §36.42 small steps for one car ([`crate::micro_step::MICRO_STEP_ENV`],
    /// [`crate::micro_step::MICRO_STEP_HORIZON_ENV`]; off by default, on any
    /// preset). `count` keeps [`Self::is_pure_vanilla`] (the original runs
    /// and its result is kept); a small step does not. Refused with the
    /// leader credit above 0, the sleep and two-rate stepping; the horizon
    /// option also with the §36.23 horizon settings. The small step, the
    /// standing start and the rules can also come from the §36.53 level
    /// ([`crate::step_fix::STEP_FIX_ENV`] `helper`).
    pub micro: crate::micro_step::MicroConfig,
    /// §36.43 late admission of a box occupant
    /// ([`crate::late_admission::LATE_ADMISSION_ENV`]; off by default, on
    /// any preset, with every other setting). `count` keeps
    /// [`Self::is_pure_vanilla`]; `box` does not.
    pub late: crate::late_admission::LateConfig,
    /// §36.58 decision census ([`crate::decision_census::DECISION_CENSUS_ENV`];
    /// off by default, on any preset). Count only: [`Self::is_pure_vanilla`]
    /// is unchanged. Needs [`Self::delay`] and [`Self::head_release`] in
    /// `count` (it runs inside their stubs); refused with the micro step,
    /// two-rate stepping, extra sub-steps, the part timers, the sleep and
    /// the late admission.
    pub census: crate::decision_census::CensusConfig,
    /// §36.59 class time ([`crate::class_time::CLASS_TIME_ENV`],
    /// [`crate::class_time::CLASS_TIME_LINKS_ENV`]; off by default, on any
    /// preset). Count only: [`Self::is_pure_vanilla`] is unchanged. Valid
    /// on the regular step, with the max step and with the micro step;
    /// refused with extra sub-steps, the part timers and two-rate parts
    /// (they own the pre-pass call #6 `0x7360b7`).
    pub class_time: crate::class_time::ClassConfig,
    /// §36.46 C look-ahead probe ([`crate::lookahead::LOOKAHEAD_PROBE_ENV`];
    /// off by default, on any preset, alone or with any other setting). It
    /// only counts: [`Self::is_pure_vanilla`] is unchanged.
    pub lookahead: crate::lookahead::LookaheadConfig,
    /// §36.27 alternating blocks ([`crate::alt_block::ALT_BLOCK_MIN_ENV`],
    /// [`crate::alt_block::ALT_PHASE_ENV`]; off by default, on any preset,
    /// with every other setting). It only switches this session's changes
    /// off in the OFF blocks: [`Self::is_pure_vanilla`] is unchanged.
    pub alt: crate::alt_block::AltConfig,
}

impl Default for SessionConfig {
    fn default() -> Self {
        Self {
            bpr: BprConfig::default(),
            signals: SignalConfig::default(),
            mirror: MirrorConfig::default(),
            limits: Limits::default(),
            max_consecutive_faults: 3,
            read_speeds: false,
            enable_bpr: true,
            hyst: HystConfig::default(),
            lane_opt: LaneOptConfig::default(),
            speed_mod: SpeedModConfig::default(),
            bus_declump: false,
            od_persist: false,
            od_mode: OdMode::VanillaPlus,
            od_shadow: false,
            od_steer: true,
            od_detour_ratio: crate::od_persist::DEFAULT_MAX_DETOUR_RATIO,
            car_step: crate::car_step::CarStepConfig {
                mode: None,
                share: None,
                extra: None,
                skip: 0,
                cull_count: false,
                ..crate::car_step::CarStepConfig::default()
            },
            vehicle_split: crate::vehicle_split::VehicleSplitConfig { k: None },
            frame_cap: crate::frame_cap::FrameCapConfig { fps: None },
            fast: crate::fast_step::FastStepConfig {
                agent: crate::fast_step::FastMode::Off,
                curve: crate::fast_step::FastMode::Off,
                curve_index: crate::fast_step::CurveIndex::ContentBig,
            },
            leader: crate::leader_credit::LeaderCreditConfig::OFF,
            horizon: crate::horizon::HorizonConfig::OFF,
            crossing: crate::crossing::CrossingConfig {
                requested: false,
                headway: false,
            },
            head_release: crate::head_release::HeadReleaseConfig::OFF,
            delay: crate::delay_count::DelayConfig::OFF,
            micro: crate::micro_step::MicroConfig::OFF,
            late: crate::late_admission::LateConfig::OFF,
            census: crate::decision_census::CensusConfig::OFF,
            class_time: crate::class_time::ClassConfig::OFF,
            lookahead: crate::lookahead::LookaheadConfig::OFF,
            alt: crate::alt_block::AltConfig::OFF,
        }
    }
}

impl SessionConfig {
    /// Stage 1 / v4.2a: no BPR (vanilla slot 63 untouched), v4.1 signals,
    /// link-entry hysteresis `H = 500 m`.
    #[must_use]
    pub fn v4_2a() -> Self {
        Self {
            enable_bpr: false,
            signals: SignalConfig::v4_1(),
            hyst: HystConfig::v4_2a(),
            ..Self::default()
        }
    }

    /// v4.2b: no BPR, v4.1 signals, link-entry `H_i ~ U[100, 300]` plus
    /// the §30 stop-line timer nudge ([`HystConfig::v4_2b`]), and both
    /// `lane_opt` parts.
    #[must_use]
    pub fn v4_2b() -> Self {
        Self {
            hyst: HystConfig::v4_2b(),
            lane_opt: LaneOptConfig::v4_2b(),
            ..Self::v4_2a()
        }
    }

    /// Pure vanilla traffic: no BPR (vanilla slot 63 untouched), signals
    /// off (vanilla timings), no hysteresis, no stop-line nudge, no
    /// `lane_opt`. The session only mirrors the road graph; with
    /// `SC13_SPEED_MULT` it runs vanilla A days at 2×–4× Cheetah.
    #[must_use]
    pub fn vanilla() -> Self {
        Self {
            enable_bpr: false,
            signals: SignalConfig {
                enabled: false,
                ..SignalConfig::default()
            },
            hyst: HystConfig::default(),
            lane_opt: LaneOptConfig::default(),
            ..Self::default()
        }
    }

    /// `true` if the session writes nothing into the engine (vanilla). A
    /// timing-only car step hook (`SC13_CAR_STEP_SPLIT=1`) keeps it vanilla,
    /// and so does the §36.17 cull counter (`SC13_CAR_STEP_CULL_COUNT=1`: it
    /// calls the original and only counts); a split, extra sub-steps
    /// (`SC13_CAR_STEP_EXTRA`) or any extra-piece skip
    /// (`SC13_CAR_STEP_EXTRA_SKIP`) do not. The §36.19 memos in `verify`
    /// keep it vanilla by the same rule as the cull counter (the original
    /// runs and its result is returned; ours is only compared); a memo in
    /// `on` does not (the game gets the memo's answer on a hit). The §36.21
    /// leader credit in `probe` keeps it vanilla by the same rule (the
    /// original runs and its result is returned untouched); a strength
    /// above 0 does not. The §36.23 horizon readers never do (they change
    /// horizons, even with `h_r = h` by this rule); the §36.23 crossing
    /// counter keeps it vanilla (it calls the original and only counts), and
    /// so does its §36.34 headway, and so does the §36.41 delay count (every
    /// original runs, its result is returned). The §36.37 head release in `count` keeps
    /// it vanilla by the same rule; `signal`, `merge` and `1` do not (they
    /// write the agent's flags word). The §36.34 pad (`SC13_CAR_STEP_PAD` of
    /// 2 or more) does not: it makes every frame longer, so the engine takes
    /// a larger `dt`. The §36.31 `SC13_STEP_FIX` level is not a field: it is resolved into
    /// the leader credit and car step settings, and this follows from them
    /// (`credit`, `budget` and `fixed` are never vanilla; the one exception
    /// is `credit` with an explicit `SC13_LEADER_CREDIT=probe`, which is the
    /// probe session).
    #[must_use]
    pub fn is_pure_vanilla(&self) -> bool {
        !self.fast.answers_from_memo()
            && !self.leader.changes_game()
            && !self.horizon.changes_game()
            && !self.head_release.changes_game()
            && !self.micro.changes_game()
            && !self.late.changes_game()
            && !self.census.changes_game()
            && !self.car_step.splits()
            && self.car_step.skip == 0
            && self.car_step.two_rate == 0
            && self.car_step.sleep & crate::car_sleep::SLEEP_SKIPS == 0
            && !self.car_step.padded()
            && !self.vehicle_split.requested()
            && !self.enable_bpr
            && !self.signals.enabled
            && !self.hyst.enabled
            && !self.lane_opt.any()
            && !self.bus_declump
            && !self.od_persist
    }
}

/// Environment variable selecting the preset (`v4` default, `v4_2a`,
/// `v4_2b`, `vanilla`).
pub const PRESET_ENV: &str = "SC13_SIM_RUNTIME_PRESET";
/// Optional `H_i` lower bound override in metres (hysteresis presets only).
pub const HYST_MIN_ENV: &str = "SC13_HYST_MIN_M";
/// Optional `H_i` upper bound override in metres (hysteresis presets only).
pub const HYST_MAX_ENV: &str = "SC13_HYST_MAX_M";
/// `1` / `0`: force the §30 stop-line timer nudge on / off (hysteresis
/// presets only).
pub const STOPLINE_NUDGE_ENV: &str = "SC13_STOPLINE_NUDGE";
/// `1` / `0`: force `lane_opt` part A (35 m lane-change veto) on / off.
pub const LANE_VETO_ENV: &str = "SC13_LANE_VETO_35M";
/// `1` / `0`: force `lane_opt` part B (cached room-based entry lane) on / off.
pub const LANE_OPT_ENV: &str = "SC13_LANE_OPT";
/// Optional entry-lane gain threshold in metres (part B only).
pub const LANE_MIN_GAIN_ENV: &str = "SC13_LANE_MIN_GAIN_M";
/// `1` / `0`: opt in to Phase 3a live bus de-clumping (`0x733df0` call-site
/// hook; `0` / off by default on every preset).
pub const BUS_DECLUMP_ENV: &str = "SC13_BUS_DECLUMP";
/// `1` / `0`: opt in to Phase 3c live persistent OD binding (four
/// `SelectKey` / `ReserveStops` call-site hooks; off by default on every
/// preset).
pub const OD_PERSIST_ENV: &str = "SC13_OD_PERSIST";
/// `vanilla_plus` (default) / `full_overhaul`: Phase 3c matching mode
/// (requires [`OD_PERSIST_ENV`] = `1`).
pub const OD_MODE_ENV: &str = "SC13_OD_MODE";
/// `1` = Phase 3c shadow mode (roster + pins + detour telemetry, no
/// filtering / steering; requires [`OD_PERSIST_ENV`] = `1`).
pub const OD_SHADOW_ENV: &str = "SC13_OD_SHADOW";
/// `1` (default with [`OD_PERSIST_ENV`] = `1`) / `0`: Phase 3c commuter
/// `PickNext` steering; `0` keeps `SelectKey` + `ScanStop` only (ablation;
/// `0` requires [`OD_PERSIST_ENV`] = `1`).
pub const OD_STEER_ENV: &str = "SC13_OD_STEER";
/// Phase 3c per-origin detour cap ratio in `[1, 10]` (requires
/// [`OD_PERSIST_ENV`] = `1`).
pub const OD_DETOUR_RATIO_ENV: &str = "SC13_OD_DETOUR_RATIO";

/// Named runtime presets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Preset {
    /// v4: BPR + v4 signals ([`SessionConfig::default`]).
    V4,
    /// v4.2a / Stage 1 ([`SessionConfig::v4_2a`]).
    V4_2a,
    /// v4.2b preview ([`SessionConfig::v4_2b`]).
    V4_2b,
    /// Pure vanilla traffic and signals ([`SessionConfig::vanilla`]); for
    /// A days, usually with [`SPEED_MULT_ENV`].
    Vanilla,
}

impl Preset {
    /// Parses `v4` / `default` / `v4_2a` / `v4.2a` / `stage1` / `v4_2b` /
    /// `v4.2b` / `vanilla`
    /// (ASCII case-insensitive, surrounding whitespace ignored).
    #[must_use]
    pub fn parse(s: &str) -> Option<Self> {
        let s = s.trim();
        let is = |n: &str| s.eq_ignore_ascii_case(n);
        if is("v4") || is("default") {
            Some(Self::V4)
        } else if is("v4_2a") || is("v4.2a") || is("stage1") {
            Some(Self::V4_2a)
        } else if is("v4_2b") || is("v4.2b") {
            Some(Self::V4_2b)
        } else if is("vanilla") {
            Some(Self::Vanilla)
        } else {
            None
        }
    }

    /// Canonical name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::V4 => "v4",
            Self::V4_2a => "v4_2a",
            Self::V4_2b => "v4_2b",
            Self::Vanilla => "vanilla",
        }
    }

    /// The preset's configuration.
    #[must_use]
    pub fn config(self) -> SessionConfig {
        match self {
            Self::V4 => SessionConfig::default(),
            Self::V4_2a => SessionConfig::v4_2a(),
            Self::V4_2b => SessionConfig::v4_2b(),
            Self::Vanilla => SessionConfig::vanilla(),
        }
    }
}

/// Invalid runtime environment (the runtime then stays vanilla: an A/B run
/// must never silently fall back to another preset).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EnvConfigError {
    /// Unknown [`PRESET_ENV`] value.
    UnknownPreset(String),
    /// A metre override is not a finite, non-negative number.
    BadNumber {
        /// Variable name.
        var: &'static str,
        /// Raw value.
        value: String,
    },
    /// `max < min` after the overrides.
    BadRange,
    /// `H_i` overrides on a preset without hysteresis.
    HystOverrideWithoutHyst,
    /// A `lane_opt` toggle is not `0` or `1`.
    BadToggle {
        /// Variable name.
        var: &'static str,
        /// Raw value.
        value: String,
    },
    /// [`LANE_MIN_GAIN_ENV`] without the entry-lane part.
    LaneGainWithoutEntryLane,
    /// [`STOPLINE_NUDGE_ENV`] = `1` on a preset without hysteresis.
    StoplineNudgeWithoutHyst,
    /// [`SPEED_MULT_ENV`] is not a finite number in `[1.0, 4.0]`.
    BadSpeedMult(String),
    /// Unknown [`OD_MODE_ENV`] value.
    BadOdMode(String),
    /// [`OD_MODE_ENV`] set without [`OD_PERSIST_ENV`] = `1`.
    OdModeWithoutOdPersist,
    /// [`OD_SHADOW_ENV`] / [`OD_DETOUR_RATIO_ENV`] set without
    /// [`OD_PERSIST_ENV`] = `1`.
    OdOptionWithoutOdPersist(&'static str),
    /// [`OD_DETOUR_RATIO_ENV`] is not a finite number in `[1, 10]`.
    BadOdDetourRatio(String),
    /// An invalid §36.10 car step variable.
    BadCarStep(crate::car_step::CarStepEnvError),
    /// An invalid §36.11 vehicle update split, or one combined with a car
    /// step split.
    BadVehicleSplit(crate::vehicle_split::VehicleSplitEnvError),
    /// An invalid §36.12 frame cap.
    BadFrameCap(crate::frame_cap::FrameCapEnvError),
    /// An invalid §36.19 memo setting.
    BadFastStep(crate::fast_step::FastEnvError),
    /// An invalid §36.21 leader credit setting.
    BadLeaderCredit(crate::leader_credit::LeaderEnvError),
    /// An invalid §36.23 horizon setting.
    BadHorizon(crate::horizon::HorizonEnvError),
    /// An invalid §36.23 crossing counter setting.
    BadCrossing(crate::crossing::CrossingEnvError),
    /// An invalid §36.37 head-release setting.
    BadHeadRelease(crate::head_release::HeadEnvError),
    /// An invalid §36.41 delay-count setting.
    BadDelay(crate::delay_count::DelayEnvError),
    /// An invalid §36.42 micro-step setting.
    BadMicro(crate::micro_step::MicroEnvError),
    /// An invalid §36.43 late-admission setting.
    BadLate(crate::late_admission::LateEnvError),
    /// An invalid §36.58 decision-census setting.
    BadCensus(crate::decision_census::CensusEnvError),
    /// An invalid §36.59 class-time setting.
    BadClassTime(crate::class_time::ClassEnvError),
    /// An invalid §36.46 C look-ahead probe setting.
    BadLookahead(crate::lookahead::LookaheadEnvError),
    /// An invalid §36.27 alternation setting.
    BadAlt(crate::alt_block::AltEnvError),
    /// An invalid §36.31 [`crate::step_fix::STEP_FIX_ENV`] level.
    BadStepFix(crate::step_fix::StepFixEnvError),
    /// §36.33: two-rate classes with a §36.23 horizon reference step (both
    /// redirect the pre-pass links call `0x735ecc`). The raw value.
    TwoRateWithHorizon(String),
    /// §36.40: the sleep with a setting it does not support: the raw value
    /// of [`crate::car_sleep::CAR_STEP_SLEEP_ENV`] and the other setting.
    SleepWith {
        /// The raw sleep value.
        value: String,
        /// The other setting (`credit`, `head`, `horizon`).
        other: SleepOther,
    },
    /// A setting rejected by the existing rules after the §36.31 level was
    /// resolved, where the failing parser read a value the level set (the
    /// message names [`crate::step_fix::STEP_FIX_ENV`] as its source).
    FromStepFix {
        /// The switch.
        fix: crate::step_fix::StepFix,
        /// The level's settings the failing parser reads.
        parts: &'static [crate::step_fix::Part],
        /// The error as the existing rule reports it.
        inner: Box<EnvConfigError>,
    },
}

/// §36.40: the setting the sleep is refused with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SleepOther {
    /// [`crate::leader_credit::LEADER_CREDIT_ENV`] above 0.
    Credit,
    /// [`crate::head_release::HEAD_RELEASE_ENV`] in a writing mode (its
    /// name).
    Head(&'static str),
    /// A §36.23 horizon setting.
    Horizon,
}

impl core::fmt::Display for EnvConfigError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::UnknownPreset(v) => write!(f, "{PRESET_ENV}={v:?}: unknown preset"),
            Self::BadNumber { var, value } => write!(f, "{var}={value:?}: not a metre value"),
            Self::BadRange => write!(f, "{HYST_MAX_ENV} < {HYST_MIN_ENV}"),
            Self::HystOverrideWithoutHyst => write!(
                f,
                "{HYST_MIN_ENV}/{HYST_MAX_ENV} set but the preset has no hysteresis"
            ),
            Self::BadToggle { var, value } => write!(f, "{var}={value:?}: expected 0 or 1"),
            Self::LaneGainWithoutEntryLane => write!(
                f,
                "{LANE_MIN_GAIN_ENV} set but the entry-lane part is off ({LANE_OPT_ENV})"
            ),
            Self::StoplineNudgeWithoutHyst => {
                write!(f, "{STOPLINE_NUDGE_ENV}=1 but the preset has no hysteresis")
            }
            Self::BadSpeedMult(v) => {
                write!(f, "{SPEED_MULT_ENV}={v:?}: expected a number in [1, 4]")
            }
            Self::BadOdMode(v) => write!(
                f,
                "{OD_MODE_ENV}={v:?}: expected vanilla_plus or full_overhaul"
            ),
            Self::OdModeWithoutOdPersist => {
                write!(f, "{OD_MODE_ENV} set but {OD_PERSIST_ENV} is not 1")
            }
            Self::OdOptionWithoutOdPersist(var) => {
                write!(f, "{var} set but {OD_PERSIST_ENV} is not 1")
            }
            Self::BadOdDetourRatio(v) => write!(
                f,
                "{OD_DETOUR_RATIO_ENV}={v:?}: expected a number in [1, 10]"
            ),
            Self::BadFastStep(e) => write!(f, "{e}"),
            Self::BadLeaderCredit(e) => write!(f, "{e}"),
            Self::BadHorizon(e) => write!(f, "{e}"),
            Self::BadCrossing(e) => write!(f, "{e}"),
            Self::BadHeadRelease(e) => write!(f, "{e}"),
            Self::BadDelay(e) => write!(f, "{e}"),
            Self::BadMicro(e) => write!(f, "{e}"),
            Self::BadLate(e) => write!(f, "{e}"),
            Self::BadCensus(e) => write!(f, "{e}"),
            Self::BadClassTime(e) => write!(f, "{e}"),
            Self::BadLookahead(e) => write!(f, "{e}"),
            Self::BadAlt(e) => write!(f, "{e}"),
            Self::BadCarStep(e) => write!(f, "{e}"),
            Self::BadVehicleSplit(e) => write!(f, "{e}"),
            Self::BadFrameCap(e) => write!(f, "{e}"),
            Self::BadStepFix(e) => write!(f, "{e}"),
            Self::TwoRateWithHorizon(v) => write!(
                f,
                "{}={v:?}: two-rate classes are not valid with a horizon reference step (SC13_HORIZON_FACTOR or SC13_HORIZON_STEP); both redirect the pre-pass call 0x735ecc",
                crate::two_rate::CAR_STEP_TWO_RATE_ENV
            ),
            Self::SleepWith { value, other } => {
                let var = crate::car_sleep::CAR_STEP_SLEEP_ENV;
                match other {
                    SleepOther::Credit => write!(
                        f,
                        "{var}={value:?}: not valid with {} above 0 (the credited leader position would have to join the slot compare W2; SPEC_SKIP 6)",
                        crate::leader_credit::LEADER_CREDIT_ENV
                    ),
                    SleepOther::Head(m) => write!(
                        f,
                        "{var}={value:?}: not valid with {}={m} (it writes the agent's flags from the pre-pass stop-line walk; count is accepted)",
                        crate::head_release::HEAD_RELEASE_ENV
                    ),
                    SleepOther::Horizon => write!(
                        f,
                        "{var}={value:?}: not valid with the horizon settings (SC13_HORIZON_FACTOR, SC13_HORIZON_STEP and the group sampler redirect the pre-pass calls 0x735ecc / 0x73602b and car-following's 0x735be5)"
                    ),
                }
            }
            Self::FromStepFix { fix, parts, inner } => write!(
                f,
                "{inner} ({} set by {}={})",
                fix.level_vars(parts),
                crate::step_fix::STEP_FIX_ENV,
                fix.level.name()
            ),
        }
    }
}

/// Builds the session configuration from the environment (`get` = variable
/// lookup, so this is testable):
///
/// * [`PRESET_ENV`] unset → [`Preset::V4`];
/// * [`HYST_MIN_ENV`] only → constant `H = min` (e.g. `C250`);
/// * [`HYST_MAX_ENV`] only → `[preset min, max]`;
/// * both → uniform per-agent `H_i ∈ [min, max]` (e.g. `U[200, 600]`);
/// * [`LANE_VETO_ENV`] / [`LANE_OPT_ENV`] = `1` / `0` force a `lane_opt`
///   part on / off on any preset; [`LANE_MIN_GAIN_ENV`] sets the entry-lane
///   gain threshold;
/// * [`STOPLINE_NUDGE_ENV`] = `1` / `0` forces the §30 stop-line nudge on /
///   off on a hysteresis preset (e.g. `v4_2a` + `1` + `SC13_HYST_MIN_M=250`
///   = link-entry + stop-line `C250` without `lane_opt`);
/// * [`SPEED_MULT_ENV`] = Ultra-Cheetah multiplier in `[1.0, 4.0]` on any
///   preset (default `1.0` = off);
/// * [`OD_PERSIST_ENV`] = `1` opts in to Phase 3c OD persistence on any
///   preset; [`OD_MODE_ENV`] picks its matching mode, [`OD_SHADOW_ENV`] =
///   `1` runs it in shadow mode (telemetry only) and
///   [`OD_DETOUR_RATIO_ENV`] sets the per-origin detour cap ratio;
/// * [`crate::car_step::CAR_STEP_SPLIT_ENV`] / [`crate::car_step::CAR_STEP_MAX_ENV`]
///   request the §36.10 car step hook on any preset (the max wins);
/// * [`crate::car_step::CAR_STEP_SHARE_ENV`] = `0.05..=0.9` puts the max
///   under a time budget (§36.14); rejected without
///   [`crate::car_step::CAR_STEP_MAX_ENV`] or with
///   [`crate::car_step::CAR_STEP_SPLIT_ENV`]; allowed with the frame cap;
/// * [`crate::car_step::CAR_STEP_FLOOR_FPS_ENV`] = `10..=240` keeps a floor
///   frame rate for the max (§36.38), alone or with the share; the same
///   rejections as the share; allowed with the frame cap;
/// * [`crate::car_step::CAR_STEP_EXTRA_ENV`] = `1..=7` adds that many tiny
///   car sub-steps after the frame's physics pieces (§36.16), alone or with
///   [`crate::car_step::CAR_STEP_SPLIT_ENV`]; rejected with
///   [`crate::car_step::CAR_STEP_MAX_ENV`], with
///   [`crate::car_step::CAR_STEP_SHARE_ENV`] and with the vehicle update
///   split; allowed with the frame cap;
/// * [`crate::substep_skip::CAR_STEP_EXTRA_SKIP_ENV`] = a comma-separated
///   group list (`compact`, `sort`, `prepass`, `follow`, `lotfollow`,
///   `integrate`, `lotmove`, `cull`, `spawn`, or `physics`) skips those
///   calls inside the sub-step on the §36.16 extra pieces only (§36.17);
///   rejected without [`crate::car_step::CAR_STEP_EXTRA_ENV`], empty or
///   with an unknown name;
/// * [`crate::substep_skip::CAR_STEP_CULL_COUNT_ENV`] = `1` counts the
///   gridlock-cull calls on every sub-step (§36.17); rejected without a car
///   step mode;
/// * [`crate::vehicle_split::VEHICLE_UPDATE_SPLIT_ENV`] = `2..=4` runs the
///   cartraffic `DtUpdate` that many times per frame (§36.11), on any
///   preset; rejected with a car step split of 2 or more, with
///   [`crate::car_step::CAR_STEP_MAX_ENV`] or with
///   [`crate::car_step::CAR_STEP_EXTRA_ENV`];
/// * [`crate::frame_cap::FRAME_CAP_FPS_ENV`] = `10..=120` caps the
///   cartraffic frame rate (§36.12) on any preset, with any of the above;
/// * [`crate::fast_step::FAST_AGENT_LOOKUP_ENV`] /
///   [`crate::fast_step::FAST_CURVE_TABLE_ENV`] = `verify` or `on` (`off`
///   = unset) install the §36.19 memos, each on its own, on any preset,
///   with any of the above; [`crate::fast_step::FAST_CURVE_INDEX_ENV`] =
///   `dest` (default) or `content` picks the curve memo's set index
///   (§36.22) and is rejected without the curve memo;
/// * [`crate::leader_credit::LEADER_CREDIT_ENV`] = a strength in `(0, 1]`
///   or `probe` installs the §36.21 leader credit on any preset, with any
///   of the above; [`crate::leader_credit::LEADER_CREDIT_MODE_ENV`]
///   (`next` / `current` / `floor`), [`crate::leader_credit::LEADER_CREDIT_VALUE_ENV`]
///   (`0` / `1`), [`crate::leader_credit::LEADER_CREDIT_GUARD_ENV`] (a
///   mask of bits 0..11) and [`crate::leader_credit::LEADER_CREDIT_VERIFY_ENV`]
///   (`1`, §36.30 count-only verify mode) are rejected without it;
///   [`crate::leader_credit::LEADER_CREDIT_ALT_ENV`] (`0` / `1`, §36.30:
///   the credit alternated by the blocks or not) also needs a strength
///   above 0 and [`crate::alt_block::ALT_BLOCK_MIN_ENV`];
/// * [`crate::horizon::HORIZON_FACTOR_ENV`] = a factor in `(0, 1]` or
///   [`crate::horizon::HORIZON_STEP_ENV`] = a step in `[1e-4, 0.1]`
///   (exactly one) installs the §36.23 horizon readers on any preset, with
///   any of the above; [`crate::horizon::HORIZON_READERS_ENV`],
///   [`crate::horizon::HORIZON_STOPLINE_MIN_ENV`],
///   [`crate::horizon::HORIZON_MIN_V_ENV`], the §36.25 group variables and
///   the §36.26 swap stub set [`crate::horizon::HORIZON_STUB_ENV`]
///   (`lean` / `full`) are rejected without one;
/// * [`crate::crossing::CROSSING_COUNT_ENV`] = `1` installs the §36.23
///   crossing counter on any preset, alone or with any of the above;
///   [`crate::crossing::headway::CROSSING_HEADWAY_ENV`] = `1` adds the
///   §36.34 headway and is rejected without the counter or without a car
///   step mode (the slot-37 hook keeps its game clock);
/// * [`crate::lookahead::LOOKAHEAD_PROBE_ENV`] = `1` installs the §36.46 C
///   look-ahead probe at `0x735547` on any preset, alone or with any of
///   the above (count only);
/// * [`crate::head_release::HEAD_RELEASE_ENV`] = `off` / `count` /
///   `signal` / `merge` / `1` (§36.37) installs the head-car release in the
///   pre-pass on any preset, alone or with any of the above (`count`: no
///   write);
/// * [`crate::alt_block::ALT_BLOCK_MIN_ENV`] = `5..=120` game minutes
///   switches the session's changes off in every other block of game time
///   (§36.27), on any preset, with any of the above (alone: an A/A check);
///   [`crate::alt_block::ALT_PHASE_ENV`] = `0` / `1` (default `1`) picks
///   the ON parity and is rejected without it;
/// * [`crate::step_fix::STEP_FIX_ENV`] = `off` / `credit` / `budget` /
///   `fixed` / `helper` (§36.31, §36.53) stands for values of
///   [`crate::leader_credit::LEADER_CREDIT_ENV`],
///   [`crate::car_step::CAR_STEP_MAX_ENV`] and (§36.38, `budget`)
///   [`crate::car_step::CAR_STEP_FLOOR_FPS_ENV`], or (`helper`) of
///   [`crate::micro_step::MICRO_STEP_ENV`],
///   [`crate::micro_step::MICRO_START_ENV`] and
///   [`crate::micro_step::MICRO_RULES_ENV`]; it is resolved first, a
///   variable that is set explicitly wins over the level, and every rule
///   above then applies to the resolved settings
///   ([`session_config_and_step_fix_from_env`]).
///
/// # Errors
/// [`EnvConfigError`] on any invalid or contradictory value.
pub fn session_config_from_env(
    get: impl Fn(&str) -> Option<String>,
) -> Result<(Preset, SessionConfig), EnvConfigError> {
    session_config_and_step_fix_from_env(get).map(|(p, c, _)| (p, c))
}

/// [`session_config_from_env`], and the §36.31 switch for its line.
///
/// The level of [`crate::step_fix::STEP_FIX_ENV`] is read first. Then the
/// settings are read through an overlay on `get`: a variable the level
/// covers and the environment does not set reads as the level's value
/// ([`crate::step_fix::StepFix::level_value`]). So the session is exactly
/// the session of the individual variables, and an explicit variable wins
/// for its one value. An error of the car step, vehicle split, leader
/// credit or micro step rules, when that parser read a value the level set,
/// is wrapped in
/// [`EnvConfigError::FromStepFix`]. With the level unset or `off` nothing
/// is overlaid or wrapped: the result is as before, bit for bit.
///
/// # Errors
/// [`EnvConfigError`] on any invalid or contradictory value.
pub fn session_config_and_step_fix_from_env(
    get: impl Fn(&str) -> Option<String>,
) -> Result<(Preset, SessionConfig, crate::step_fix::StepFix), EnvConfigError> {
    let fix = crate::step_fix::StepFix::from_env(&get).map_err(EnvConfigError::BadStepFix)?;
    let (preset, cfg) = config_from_env(|k: &str| get(k).or_else(|| fix.level_value(k)), fix)?;
    Ok((preset, cfg, fix))
}

/// Wraps `e` in [`EnvConfigError::FromStepFix`] if the level set one of
/// `parts` (the settings the failing parser reads).
fn via_step_fix(
    fix: crate::step_fix::StepFix,
    parts: &'static [crate::step_fix::Part],
    e: EnvConfigError,
) -> EnvConfigError {
    if parts.iter().any(|p| fix.from_level(*p)) {
        EnvConfigError::FromStepFix {
            fix,
            parts,
            inner: Box::new(e),
        }
    } else {
        e
    }
}

/// The body of [`session_config_from_env`] on the resolved environment.
fn config_from_env(
    get: impl Fn(&str) -> Option<String>,
    fix: crate::step_fix::StepFix,
) -> Result<(Preset, SessionConfig), EnvConfigError> {
    use crate::step_fix::Part;
    let preset = match get(PRESET_ENV) {
        None => Preset::V4,
        Some(v) => Preset::parse(&v).ok_or(EnvConfigError::UnknownPreset(v))?,
    };
    let mut cfg = preset.config();
    if let Some(v) = get(SPEED_MULT_ENV) {
        cfg.speed_mod = SpeedModConfig::parse(&v).ok_or(EnvConfigError::BadSpeedMult(v))?;
    }
    let metres = |var: &'static str| -> Result<Option<f32>, EnvConfigError> {
        let Some(v) = get(var) else { return Ok(None) };
        match v.trim().parse::<f32>() {
            Ok(m) if m.is_finite() && m >= 0.0 => Ok(Some(m)),
            _ => Err(EnvConfigError::BadNumber { var, value: v }),
        }
    };
    let toggle = |var: &'static str| -> Result<Option<bool>, EnvConfigError> {
        let Some(v) = get(var) else { return Ok(None) };
        match v.trim() {
            "1" => Ok(Some(true)),
            "0" => Ok(Some(false)),
            _ => Err(EnvConfigError::BadToggle { var, value: v }),
        }
    };
    cfg.car_step = crate::car_step::CarStepConfig::from_env(&get).map_err(|e| {
        via_step_fix(
            fix,
            &[Part::Max, Part::Share, Part::Floor],
            EnvConfigError::BadCarStep(e),
        )
    })?;
    cfg.vehicle_split = crate::vehicle_split::VehicleSplitConfig::from_env(&get, &cfg.car_step)
        .map_err(|e| via_step_fix(fix, &[Part::Max], EnvConfigError::BadVehicleSplit(e)))?;
    cfg.frame_cap =
        crate::frame_cap::FrameCapConfig::from_env(&get).map_err(EnvConfigError::BadFrameCap)?;
    cfg.fast =
        crate::fast_step::FastStepConfig::from_env(&get).map_err(EnvConfigError::BadFastStep)?;
    cfg.leader = crate::leader_credit::LeaderCreditConfig::from_env(&get)
        .map_err(|e| via_step_fix(fix, &[Part::Credit], EnvConfigError::BadLeaderCredit(e)))?;
    cfg.horizon =
        crate::horizon::HorizonConfig::from_env(&get).map_err(EnvConfigError::BadHorizon)?;
    if crate::two_rate::is_classes(cfg.car_step.two_rate) && cfg.horizon.requested {
        return Err(EnvConfigError::TwoRateWithHorizon(
            get(crate::two_rate::CAR_STEP_TWO_RATE_ENV).unwrap_or_default(),
        ));
    }
    cfg.crossing = crate::crossing::CrossingConfig::from_env(&get, cfg.car_step.requested())
        .map_err(EnvConfigError::BadCrossing)?;
    cfg.head_release = crate::head_release::HeadReleaseConfig::from_env(&get)
        .map_err(EnvConfigError::BadHeadRelease)?;
    cfg.delay = crate::delay_count::DelayConfig::from_env(&get, &cfg.car_step)
        .map_err(EnvConfigError::BadDelay)?;
    cfg.micro = crate::micro_step::MicroConfig::from_env(
        &get,
        cfg.leader.changes_game(),
        &cfg.car_step,
        cfg.horizon.requested,
    )
    .map_err(|e| {
        // The credit refusal also reads the credit's strength (a level
        // `credit`, `budget` or `fixed` sets it); every refusal reads the
        // micro-step variables (the level `helper` sets them, §36.53).
        let credit = e.problem == crate::micro_step::MicroEnvProblem::Credit;
        let err = EnvConfigError::BadMicro(e);
        if credit {
            via_step_fix(
                fix,
                &[
                    Part::Credit,
                    Part::Micro,
                    Part::MicroStart,
                    Part::MicroRules,
                ],
                err,
            )
        } else {
            via_step_fix(fix, &Part::MICRO, err)
        }
    })?;
    // §36.50: the history needs the micro step on and the crossing
    // headway.
    cfg.micro.history =
        crate::micro_step::history::from_env(&get, &cfg.micro, cfg.crossing.headway)
            .map_err(EnvConfigError::BadMicro)?;
    cfg.late =
        crate::late_admission::LateConfig::from_env(&get).map_err(EnvConfigError::BadLate)?;
    cfg.lookahead =
        crate::lookahead::LookaheadConfig::from_env(&get).map_err(EnvConfigError::BadLookahead)?;
    cfg.census = crate::decision_census::CensusConfig::from_env(
        &get,
        &cfg.car_step,
        &crate::decision_census::CensusWith {
            micro: cfg.micro.requested(),
            delay: cfg.delay.requested,
            head: cfg.head_release.mode,
            late: cfg.late.requested(),
        },
    )
    .map_err(EnvConfigError::BadCensus)?;
    cfg.class_time = crate::class_time::ClassConfig::from_env(&get, &cfg.car_step)
        .map_err(EnvConfigError::BadClassTime)?;
    if cfg.car_step.sleep != 0 {
        // §36.40: the settings the sleep does not support.
        let value = get(crate::car_sleep::CAR_STEP_SLEEP_ENV).unwrap_or_default();
        if cfg.leader.changes_game() {
            return Err(via_step_fix(
                fix,
                &[Part::Credit],
                EnvConfigError::SleepWith {
                    value,
                    other: SleepOther::Credit,
                },
            ));
        }
        if cfg.head_release.changes_game() {
            return Err(EnvConfigError::SleepWith {
                value,
                other: SleepOther::Head(cfg.head_release.mode.name()),
            });
        }
        if cfg.horizon.requested {
            return Err(EnvConfigError::SleepWith {
                value,
                other: SleepOther::Horizon,
            });
        }
    }
    cfg.alt = crate::alt_block::AltConfig::from_env(&get).map_err(EnvConfigError::BadAlt)?;
    if let Some(on) = toggle(LANE_VETO_ENV)? {
        cfg.lane_opt.enable_veto_35m = on;
    }
    if let Some(on) = toggle(LANE_OPT_ENV)? {
        cfg.lane_opt.enable_entry_lane = on;
    }
    if let Some(g) = metres(LANE_MIN_GAIN_ENV)? {
        if !cfg.lane_opt.enable_entry_lane {
            return Err(EnvConfigError::LaneGainWithoutEntryLane);
        }
        cfg.lane_opt.min_room_gain_m = g;
    }
    if let Some(on) = toggle(STOPLINE_NUDGE_ENV)? {
        if on && !cfg.hyst.enabled {
            return Err(EnvConfigError::StoplineNudgeWithoutHyst);
        }
        cfg.hyst.enable_stopline_nudge = on;
    }
    if let Some(on) = toggle(BUS_DECLUMP_ENV)? {
        cfg.bus_declump = on;
    }
    if let Some(on) = toggle(OD_PERSIST_ENV)? {
        cfg.od_persist = on;
    }
    if let Some(v) = get(OD_MODE_ENV) {
        let mode = OdMode::parse(&v).ok_or(EnvConfigError::BadOdMode(v))?;
        if !cfg.od_persist {
            return Err(EnvConfigError::OdModeWithoutOdPersist);
        }
        cfg.od_mode = mode;
    }
    if let Some(on) = toggle(OD_SHADOW_ENV)? {
        if on && !cfg.od_persist {
            return Err(EnvConfigError::OdOptionWithoutOdPersist(OD_SHADOW_ENV));
        }
        cfg.od_shadow = on;
    }
    if let Some(on) = toggle(OD_STEER_ENV)? {
        if !on && !cfg.od_persist {
            return Err(EnvConfigError::OdOptionWithoutOdPersist(OD_STEER_ENV));
        }
        cfg.od_steer = on;
    }
    if let Some(v) = get(OD_DETOUR_RATIO_ENV) {
        let r = v
            .trim()
            .parse::<f32>()
            .ok()
            .filter(|r| r.is_finite() && (1.0..=10.0).contains(r))
            .ok_or_else(|| EnvConfigError::BadOdDetourRatio(v.clone()))?;
        if !cfg.od_persist {
            return Err(EnvConfigError::OdOptionWithoutOdPersist(
                OD_DETOUR_RATIO_ENV,
            ));
        }
        cfg.od_detour_ratio = r;
    }
    let (min, max) = (metres(HYST_MIN_ENV)?, metres(HYST_MAX_ENV)?);
    if min.is_none() && max.is_none() {
        return Ok((preset, cfg));
    }
    if !cfg.hyst.enabled {
        return Err(EnvConfigError::HystOverrideWithoutHyst);
    }
    let lo = min.unwrap_or(cfg.hyst.min_hyst_m);
    let hi = max.or(min).unwrap_or(cfg.hyst.max_hyst_m);
    cfg.hyst = cfg
        .hyst
        .with_range(lo, hi)
        .ok_or(EnvConfigError::BadRange)?;
    Ok((preset, cfg))
}

/// Session-level error.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SessionError {
    /// Engine read / layout validation failed.
    Mirror(MirrorError),
    /// The writer refused.
    Writer(WriterError),
}

impl From<MirrorError> for SessionError {
    fn from(e: MirrorError) -> Self {
        Self::Mirror(e)
    }
}

impl From<WriterError> for SessionError {
    fn from(e: WriterError) -> Self {
        Self::Writer(e)
    }
}

/// What one tick did.
#[derive(Clone, Debug, PartialEq)]
pub enum TickOutcome {
    /// Not the cartraffic instance (drone / boat transport): untouched.
    NotCars,
    /// No targets yet (before the first pricing pass): nothing written.
    Waiting,
    /// Between pricing passes: cached targets re-applied.
    Reapplied(TickReport),
    /// Wrote penalties.
    Wrote {
        /// Mirror sync result.
        sync: SyncReport,
        /// Writer result.
        report: TickReport,
        /// A new city was detected this tick.
        new_city: bool,
    },
    /// This tick failed; nothing was written.
    Skipped(SessionError),
    /// Too many consecutive failures: trip the kill switch.
    Fault(SessionError),
}

/// What one slot-63 hook call ([`EngineSession::on_penalty_writer`]) did.
#[derive(Clone, Debug, PartialEq)]
pub enum PenaltyHookOutcome {
    /// Slot-63 mode is off (no verified hook, or `bpr.stamp_changed` unset).
    Inactive,
    /// Not the cartraffic instance (drone / boat share slot 63): untouched.
    NotCars,
    /// No targets for this exact object / graph / link count yet.
    Waiting,
    /// Targets written after the original, with notify stamps.
    Wrote(TickReport),
    /// This call failed; nothing was written.
    Skipped(SessionError),
    /// Too many consecutive failures: trip the kill switch.
    Fault(SessionError),
}

/// What one tripped-mode tick did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrippedOutcome {
    /// Not the cartraffic instance: nothing done, epoch not consumed.
    NotCars,
    /// The restore for this epoch already ran (or nothing to restore).
    Done,
    /// Restored our penalties now.
    Restored(RestoreReport),
}

/// Diagnostic counters.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SessionStats {
    /// Pricing passes that wrote.
    pub ticks: u64,
    /// Re-apply passes.
    pub reapplied: u64,
    /// Entries written by re-apply passes.
    pub reapply_writes: u64,
    /// Entries vanilla changed after our write (all passes).
    pub foreign: u64,
    /// Hook calls for other `cTransportVehicle` instances (drone, boat).
    pub other_instances: u64,
    /// Failed ticks.
    pub errors: u64,
    /// City loads seen.
    pub cities: u32,
    /// Topology syncs that changed the mirror.
    pub topology_syncs: u32,
    /// Last writer report.
    pub last: TickReport,
    /// Last restore report.
    pub last_restore: RestoreReport,
    /// Cumulative adaptive-signal `green` writes.
    pub signal_green_writes: u64,
    /// Cumulative adaptive-signal empty-green gap-outs.
    pub signal_gap_outs: u64,
    /// Cumulative spillback (Max-Pressure) throttles.
    pub signal_spillback_throttles: u64,
    /// Cumulative green-wave timed-green nudges.
    pub signal_green_wave_nudges: u64,
    /// Cumulative signal-controller read/validation failures (non-fatal to BPR).
    pub signal_errors: u64,
    /// Last adaptive-signal pass report.
    pub last_signal: SignalTickReport,
    /// Last signal restore report.
    pub last_signal_restore: SignalRestoreReport,
    /// Slot-63 hook calls that wrote (cartraffic only).
    pub penalty_hook_writes: u64,
    /// Cumulative notify `changed` stamps set by the slot-63 path.
    pub notify_stamps: u64,
    /// Last §30 stop-line nudge pass (cumulative counters:
    /// [`EngineSession::stopline_stats`]).
    pub last_stopline: StopLinePassReport,
}

/// Main-thread state for one runtime.
#[derive(Debug)]
pub struct EngineSession {
    cfg: SessionConfig,
    profile: &'static BuildProfile,
    vtable: u32,
    mirror: RoadMirror,
    writer: BprWriter,
    signals: AdaptiveSignalController,
    snap: GraphSnapshot,
    loads: LinkLoads,
    city: Option<(u32, u32)>,
    last_view: Option<TransportView>,
    accum_s: f32,
    faults: u32,
    restored_epoch: Option<u64>,
    stats: SessionStats,
    /// Verified + installed slot-63 layout (slot-63 mode when `Some` and
    /// `bpr.stamp_changed`).
    penalty_hook: Option<PenaltyWriterLayout>,
    /// §30 stop-line nudge state (cooldown table pre-allocated here).
    nudger: StopLineNudger,
    /// Verified nudge target (set by the runtime; `None` = no nudge).
    stopline_target: Option<HystTarget>,
}

impl EngineSession {
    /// New session for a verified profile (`vtable` = verified
    /// `cTransportVehicle` vtable).
    #[must_use]
    pub fn new(cfg: SessionConfig, profile: &'static BuildProfile, vtable: u32) -> Self {
        Self {
            cfg,
            profile,
            vtable,
            mirror: RoadMirror::new(cfg.mirror, 1),
            writer: BprWriter::new(cfg.bpr),
            signals: AdaptiveSignalController::new(cfg.signals, profile.signals),
            snap: GraphSnapshot::default(),
            loads: LinkLoads::default(),
            city: None,
            last_view: None,
            accum_s: 0.0,
            faults: 0,
            restored_epoch: None,
            stats: SessionStats::default(),
            penalty_hook: None,
            nudger: StopLineNudger::new(),
            stopline_target: None,
        }
    }

    /// Called by the runtime once the §30 stuck block and the hysteresis
    /// target verified (`None` disarms). The nudge runs only if the config
    /// also enables it.
    pub fn set_stopline_target(&mut self, target: Option<HystTarget>) {
        self.stopline_target = target;
    }

    /// `true` if the stop-line nudge pass will run (config on + target).
    #[must_use]
    pub fn stopline_armed(&self) -> bool {
        self.wants_stopline_nudge() && self.stopline_target.is_some()
    }

    /// `true` if the config asks for the stop-line nudge.
    #[must_use]
    pub fn wants_stopline_nudge(&self) -> bool {
        self.cfg.hyst.enabled && self.cfg.hyst.enable_stopline_nudge
    }

    /// Cumulative stop-line nudge counters.
    #[must_use]
    pub fn stopline_stats(&self) -> StopLineStatsSnapshot {
        self.nudger.stats.snapshot()
    }

    /// Configuration.
    #[must_use]
    pub fn config(&self) -> &SessionConfig {
        &self.cfg
    }

    /// Called by the runtime after it verified and installed (or removed)
    /// the slot-63 hook. `None` returns to the v4 post-`DtUpdate` writer.
    pub fn set_penalty_hook(&mut self, layout: Option<PenaltyWriterLayout>) {
        self.penalty_hook = layout;
        // Price (and write) again on the next car tick either way.
        self.accum_s = self.cfg.bpr.update_interval_s;
    }

    /// `true` while the slot-63 path owns the writes.
    #[must_use]
    pub fn penalty_hook_active(&self) -> bool {
        self.cfg.enable_bpr && self.penalty_hook.is_some() && self.cfg.bpr.stamp_changed
    }

    /// `true` if the runtime should try to install the slot-63 hook (BPR on
    /// and `bpr.stamp_changed`).
    #[must_use]
    pub fn wants_penalty_hook(&self) -> bool {
        self.cfg.enable_bpr && self.cfg.bpr.stamp_changed
    }

    /// Counters.
    #[must_use]
    pub fn stats(&self) -> SessionStats {
        self.stats
    }

    /// The transport view validated by the last pricing pass (extra-cost
    /// vectors for the Phase 3c live-cost feed).
    #[must_use]
    pub fn last_view(&self) -> Option<TransportView> {
        self.last_view
    }

    /// The mirrored road network.
    #[must_use]
    pub fn mirror(&self) -> &RoadMirror {
        &self.mirror
    }

    /// The writer.
    #[must_use]
    pub fn writer(&self) -> &BprWriter {
        &self.writer
    }

    /// Handler ID of the transport at `this`, if readable.
    fn handler_of(&self, mem: &impl EngineMemory, this: u32) -> Option<u32> {
        mem.read_pod::<u32>(this.wrapping_add(self.profile.transport.handler_id))
    }

    /// Armed tick, called after the original `DtUpdate` (see module docs).
    /// Without an engine: the stop-line nudge never runs.
    pub fn on_tick(&mut self, mem: &mut impl EngineMemory, this: u32, dt: f32) -> TickOutcome {
        self.on_tick_with(mem, this, dt, None)
    }

    /// [`Self::on_tick`] with game-function access for the §30 stop-line
    /// nudge (`eng`: pool getter + candidate lister; `FullReplan` is never
    /// called). The nudge runs right after a successful pricing pass when
    /// armed ([`Self::stopline_armed`]).
    pub fn on_tick_with(
        &mut self,
        mem: &mut impl EngineMemory,
        this: u32,
        dt: f32,
        eng: Option<&mut dyn HystEngine>,
    ) -> TickOutcome {
        self.on_tick_with_steer(mem, this, dt, eng, &mut NoPinnedSteer)
    }

    /// [`Self::on_tick_with`] with a Phase 3c [`PinnedSteer`]: the stop-line
    /// nudge judges pinned trips on their live target field.
    pub fn on_tick_with_steer(
        &mut self,
        mem: &mut impl EngineMemory,
        this: u32,
        dt: f32,
        eng: Option<&mut dyn HystEngine>,
        steer: &mut dyn PinnedSteer,
    ) -> TickOutcome {
        // Only the cartraffic transport; drone / boat share the vtable.
        match self.handler_of(mem, this) {
            Some(h) if h == self.profile.car_handler_id => {}
            Some(_) => {
                self.stats.other_instances += 1;
                return TickOutcome::NotCars;
            }
            None => return self.fail(MirrorError::Unreadable(this).into()),
        }
        // Re-armed after a trip: start from a clean history.
        if self.restored_epoch.take().is_some() {
            self.writer.reset();
            self.signals.reset();
            self.nudger.reset();
            self.accum_s = 0.0;
        }
        if dt.is_finite() && dt > 0.0 {
            self.accum_s += dt;
            self.signals.advance_clock(dt);
            self.nudger.advance_clock(dt);
        }
        if self.accum_s >= self.cfg.bpr.update_interval_s {
            if self.cfg.bpr.update_interval_s > 0.0 {
                self.accum_s %= self.cfg.bpr.update_interval_s;
            } else {
                self.accum_s = 0.0;
            }
            return match self.run(mem, this) {
                Ok((sync, report, new_city)) => {
                    self.faults = 0;
                    self.stats.ticks += 1;
                    self.stats.foreign += u64::from(report.foreign);
                    self.stats.last = report;
                    if let Some(eng) = eng {
                        self.stopline_pass(mem, this, eng, steer);
                    }
                    TickOutcome::Wrote {
                        sync,
                        report,
                        new_city,
                    }
                }
                Err(e) => self.fail(e),
            };
        }
        match self.reapply(mem, this) {
            Ok(Some(report)) => {
                self.faults = 0;
                self.stats.reapplied += 1;
                self.stats.reapply_writes += u64::from(report.written);
                self.stats.foreign += u64::from(report.foreign);
                TickOutcome::Reapplied(report)
            }
            Ok(None) => TickOutcome::Waiting,
            Err(e) => self.fail(e),
        }
    }

    /// One §30 stop-line nudge pass over the view just validated by
    /// [`Self::run`] (no-op unless armed). Never faults the session.
    fn stopline_pass(
        &mut self,
        mem: &mut impl EngineMemory,
        this: u32,
        eng: &mut dyn HystEngine,
        steer: &mut dyn PinnedSteer,
    ) {
        if !self.wants_stopline_nudge() {
            return;
        }
        let (Some(t), Some(view)) = (self.stopline_target, self.last_view) else {
            return;
        };
        if view.addr != this {
            return;
        }
        self.stats.last_stopline = self.nudger.pass_with(
            &self.cfg.hyst,
            &t,
            mem,
            eng,
            this,
            view.loads,
            &self.snap.lengths,
            steer,
        );
    }

    fn fail(&mut self, e: SessionError) -> TickOutcome {
        self.faults += 1;
        self.stats.errors += 1;
        if self.faults >= self.cfg.max_consecutive_faults {
            self.faults = 0;
            TickOutcome::Fault(e)
        } else {
            TickOutcome::Skipped(e)
        }
    }

    /// Re-validates the view and re-writes the cached targets. `Ok(None)`
    /// when there is nothing to apply yet (no successful pricing pass for
    /// this exact object / graph / link count).
    fn reapply(
        &mut self,
        mem: &mut impl EngineMemory,
        this: u32,
    ) -> Result<Option<TickReport>, SessionError> {
        if !self.cfg.enable_bpr || self.penalty_hook_active() {
            // No BPR (v4.2a): nothing to re-assert. Slot-63 mode: the hook
            // writes right after vanilla, every engine tick.
            return Ok(None);
        }
        let Some(last) = self.last_view else {
            return Ok(None);
        };
        if self.stats.ticks == 0 || !self.mirror.is_synced() {
            return Ok(None);
        }
        let p = self.profile;
        let view = TransportView::read(mem, &p.transport, this, self.vtable, &self.cfg.limits)?;
        if view.addr != last.addr
            || view.graph != last.graph
            || view.link_count != self.mirror.link_count()
        {
            // City or topology moved under us: price again on the next tick.
            self.accum_s = self.cfg.bpr.update_interval_s;
            return Ok(None);
        }
        self.last_view = Some(view);
        Ok(Some(self.writer.apply(&view, mem)?))
    }

    fn run(
        &mut self,
        mem: &mut impl EngineMemory,
        this: u32,
    ) -> Result<(SyncReport, TickReport, bool), SessionError> {
        let p = self.profile;
        let limits = self.cfg.limits;
        let view = TransportView::read(mem, &p.transport, this, self.vtable, &limits)?;
        let city = (view.addr, view.graph);
        let new_city = self.city != Some(city);
        if new_city {
            if self.city.is_some() {
                self.mirror.reset_city();
            }
            self.writer.reset();
            self.signals.reset();
            self.nudger.reset();
            self.city = Some(city);
            self.stats.cities += 1;
        }
        self.last_view = Some(view);
        read_graph(
            mem,
            &p.graph,
            view.graph,
            view.link_count,
            &limits,
            &mut self.snap,
        )?;
        let sync = self.mirror.sync(&self.snap)?;
        if !sync.unchanged {
            self.stats.topology_syncs += 1;
        }
        read_link_loads(mem, &view, &limits, self.cfg.read_speeds, &mut self.loads)?;
        let report = if !self.cfg.enable_bpr {
            // v4.2a: vanilla penalties untouched (no pricing, no writes).
            TickReport::default()
        } else if self.penalty_hook_active() {
            self.writer.price_only(&self.mirror, &self.loads, &view)?
        } else {
            self.writer.tick(&self.mirror, &self.loads, &view, mem)?
        };
        if view.geom != 0 {
            match self.signals.tick_with_bridges(
                mem,
                view.geom,
                Some(&self.snap),
                self.mirror.bridges(),
                &self.loads,
            ) {
                Ok(sr) => {
                    self.stats.signal_green_writes += u64::from(sr.green_writes);
                    self.stats.signal_gap_outs += u64::from(sr.gap_outs);
                    self.stats.signal_spillback_throttles += u64::from(sr.spillback_throttles);
                    self.stats.signal_green_wave_nudges += u64::from(sr.green_wave_nudges);
                    self.stats.last_signal = sr;
                }
                Err(_) => {
                    self.stats.signal_errors += 1;
                }
            }
        }
        Ok((sync, report, new_city))
    }

    /// Slot-63 hook body (armed), called right after the original
    /// `0x7210B0` (`void __thiscall(this)`, §25) returned for `this`:
    /// re-validates the transport and its notify records, snapshots the
    /// cursor `this + 0x130` the original just bumped, then writes the cached
    /// targets of owned links and marks materially changed records with
    /// `stamp = cursor` / `changed = 1` ([`BprWriter::apply_with_notify`]). Drone / boat
    /// instances (same vtable, filtered by `+0x30`) are left alone.
    /// Allocation-free once warm.
    pub fn on_penalty_writer(
        &mut self,
        mem: &mut impl EngineMemory,
        this: u32,
    ) -> PenaltyHookOutcome {
        let Some(layout) = self.penalty_hook.filter(|_| self.penalty_hook_active()) else {
            return PenaltyHookOutcome::Inactive;
        };
        match self.handler_of(mem, this) {
            Some(h) if h == self.profile.car_handler_id => {}
            Some(_) => return PenaltyHookOutcome::NotCars,
            None => return self.fail_hook(MirrorError::Unreadable(this).into()),
        }
        // Re-armed after a trip: `on_tick` resets the history first.
        if self.restored_epoch.is_some() {
            return PenaltyHookOutcome::Waiting;
        }
        let Some(last) = self.last_view else {
            return PenaltyHookOutcome::Waiting;
        };
        if self.stats.ticks == 0 || !self.mirror.is_synced() {
            return PenaltyHookOutcome::Waiting;
        }
        match self.penalty_write(mem, this, &layout, last) {
            Ok(Some(r)) => {
                self.faults = 0;
                self.stats.penalty_hook_writes += 1;
                self.stats.notify_stamps += u64::from(r.stamped);
                self.stats.foreign += u64::from(r.foreign);
                PenaltyHookOutcome::Wrote(r)
            }
            Ok(None) => PenaltyHookOutcome::Waiting,
            Err(e) => self.fail_hook(e),
        }
    }

    fn penalty_write(
        &mut self,
        mem: &mut impl EngineMemory,
        this: u32,
        layout: &PenaltyWriterLayout,
        last: TransportView,
    ) -> Result<Option<TickReport>, SessionError> {
        let p = self.profile;
        let view = TransportView::read(mem, &p.transport, this, self.vtable, &self.cfg.limits)?;
        if view.addr != last.addr
            || view.graph != last.graph
            || view.link_count != self.mirror.link_count()
        {
            self.accum_s = self.cfg.bpr.update_interval_s;
            return Ok(None);
        }
        let notify = NotifyView::read(mem, layout, this, view.link_count)?;
        Ok(Some(self.writer.apply_with_notify(&view, &notify, mem)?))
    }

    fn fail_hook(&mut self, e: SessionError) -> PenaltyHookOutcome {
        match self.fail(e) {
            TickOutcome::Fault(e) => PenaltyHookOutcome::Fault(e),
            TickOutcome::Skipped(e) => PenaltyHookOutcome::Skipped(e),
            _ => PenaltyHookOutcome::Waiting,
        }
    }

    /// Tripped tick: once per kill-switch `epoch`, on the cartraffic
    /// instance only, zero the penalties we wrote (only where vanilla has not
    /// overwritten them) and restore any modified signal `green` durations.
    pub fn on_tripped(
        &mut self,
        mem: &mut impl EngineMemory,
        this: u32,
        epoch: u64,
    ) -> TrippedOutcome {
        if self.handler_of(mem, this) != Some(self.profile.car_handler_id) {
            return TrippedOutcome::NotCars;
        }
        if self.restored_epoch == Some(epoch) {
            return TrippedOutcome::Done;
        }
        self.restored_epoch = Some(epoch);
        // Re-validate the object before writing: the city may have changed.
        let p = self.profile;
        let Ok(view) = TransportView::read(mem, &p.transport, this, self.vtable, &self.cfg.limits)
        else {
            return TrippedOutcome::Done;
        };
        if self
            .last_view
            .is_some_and(|v| v.addr != view.addr || v.graph != view.graph)
        {
            return TrippedOutcome::Done;
        }
        // Without BPR nothing of ours is in `+0x84/+0x94`: touch nothing.
        let r = if self.cfg.enable_bpr {
            self.writer.restore_vanilla(&view, mem)
        } else {
            RestoreReport::default()
        };
        self.stats.last_restore = r;
        if view.geom != 0 {
            self.stats.last_signal_restore = self.signals.restore_vanilla(mem, view.geom);
        }
        TrippedOutcome::Restored(r)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mirror::EngineVec;
    use crate::profiles::EA_APP_10_3_6_0;
    use crate::testkit::FakeCity;

    fn session(city: &FakeCity) -> EngineSession {
        EngineSession::new(
            SessionConfig {
                bpr: BprConfig {
                    ema_alpha: 1.0,
                    update_interval_s: 0.5,
                    ..BprConfig::default()
                },
                ..SessionConfig::default()
            },
            &EA_APP_10_3_6_0,
            city.vtable,
        )
    }

    #[test]
    fn throttles_on_sim_time_and_pauses() {
        let mut city = FakeCity::grid(3, 3, 300.0);
        let mut s = session(&city);
        let t = city.transport;
        assert_eq!(s.on_tick(&mut city.mem, t, 0.0), TickOutcome::Waiting);
        assert_eq!(s.on_tick(&mut city.mem, t, f32::NAN), TickOutcome::Waiting);
        assert_eq!(s.on_tick(&mut city.mem, t, 0.2), TickOutcome::Waiting);
        assert_eq!(s.on_tick(&mut city.mem, t, 0.2), TickOutcome::Waiting);
        assert!(matches!(
            s.on_tick(&mut city.mem, t, 0.2),
            TickOutcome::Wrote { new_city: true, .. }
        ));
        assert!(matches!(
            s.on_tick(&mut city.mem, t, 0.6),
            TickOutcome::Wrote {
                new_city: false,
                sync: SyncReport {
                    unchanged: true,
                    ..
                },
                ..
            }
        ));
    }

    #[test]
    fn end_to_end_write_kill_restore_rearm() {
        let mut city = FakeCity::grid(4, 4, 300.0);
        city.set_count(6, 1, 30);
        let mut s = session(&city);
        let t = city.transport;
        let TickOutcome::Wrote { report, .. } = s.on_tick(&mut city.mem, t, 1.0) else {
            panic!("expected a write");
        };
        assert_eq!(report.written, 1);
        let p = city.extra(1, 6);
        assert!(p > 0.0);

        // Kill switch epoch 1: a drone tick must not consume the restore.
        let drone = city.add_transport(crate::testkit::DRONE);
        assert_eq!(
            s.on_tripped(&mut city.mem, drone, 1),
            TrippedOutcome::NotCars
        );
        let TrippedOutcome::Restored(r) = s.on_tripped(&mut city.mem, t, 1) else {
            panic!("expected a restore");
        };
        assert_eq!(r.zeroed, 1);
        assert_eq!(city.extra(1, 6), 0.0);
        assert_eq!(
            s.on_tripped(&mut city.mem, t, 1),
            TrippedOutcome::Done,
            "once per epoch"
        );

        // Re-armed: history reset, writes resume.
        let TickOutcome::Wrote { report, .. } = s.on_tick(&mut city.mem, t, 1.0) else {
            panic!("expected a write");
        };
        assert_eq!(report.written, 1);
        assert_eq!(city.extra(1, 6), p);
    }

    #[test]
    fn layout_drift_faults_after_three_ticks_without_writing() {
        let mut city = FakeCity::grid(3, 3, 300.0);
        city.set_count(0, 0, 30);
        let mut s = session(&city);
        let t = city.transport;
        // Corrupt the vtable word: wrong object.
        city.mem.poke(t, 0x1234_5678u32);
        assert!(matches!(
            s.on_tick(&mut city.mem, t, 1.0),
            TickOutcome::Skipped(SessionError::Mirror(MirrorError::WrongVtable { .. }))
        ));
        assert!(matches!(
            s.on_tick(&mut city.mem, t, 1.0),
            TickOutcome::Skipped(_)
        ));
        assert!(matches!(
            s.on_tick(&mut city.mem, t, 1.0),
            TickOutcome::Fault(_)
        ));
        assert_eq!(city.extra(0, 0), 0.0, "nothing written while invalid");
    }

    #[test]
    fn city_change_resets_mirror() {
        let mut a = FakeCity::grid(3, 3, 300.0);
        let mut s = session(&a);
        let t = a.transport;
        assert!(matches!(
            s.on_tick(&mut a.mem, t, 1.0),
            TickOutcome::Wrote { .. }
        ));
        let gen0 = s.mirror().city_gen();
        // Same addresses, but pretend a new graph object was allocated.
        a.mem.map_zeroed(0x2200_0000, 0x200);
        let g = a.graph;
        let mut hdr = [0u8; 0x100];
        assert!(crate::memory::EngineMemory::read_bytes(&a.mem, g, &mut hdr));
        a.mem.poke_slice(0x2200_0000, &hdr);
        a.mem
            .poke(t + EA_APP_10_3_6_0.transport.graph_ptr, 0x2200_0000u32);
        assert!(matches!(
            s.on_tick(&mut a.mem, t, 1.0),
            TickOutcome::Wrote { new_city: true, .. }
        ));
        assert_eq!(s.mirror().city_gen(), gen0 + 1);
        assert_eq!(s.stats().cities, 2);
    }

    /// Phase 1 §14: cartraffic, drone and boat are three `cTransportVehicle`
    /// instances on one vtable and one graph; each calls `DtUpdate` every
    /// frame. Only cartraffic may advance the clock or touch the city state.
    #[test]
    fn three_vehicle_instances_accumulate_dt_exactly_once() {
        use crate::testkit::{BOAT, DRONE};
        let mut city = FakeCity::grid(4, 4, 300.0);
        city.set_count(5, 0, 30);
        let drone = city.add_transport(DRONE);
        let boat = city.add_transport(BOAT);
        let car = city.transport;
        let mut s = session(&city);
        let mut wrote = 0;
        let frames = 23u32;
        for frame in 1..=frames {
            // Engine order varies; put the car in the middle.
            for this in [drone, car, boat] {
                let out = s.on_tick(&mut city.mem, this, 0.2);
                if this == car {
                    match out {
                        TickOutcome::Wrote { new_city, .. } => {
                            assert_eq!(new_city, frame == 3, "only the first pass is a new city");
                            wrote += 1;
                        }
                        TickOutcome::Waiting => assert!(frame < 3),
                        TickOutcome::Reapplied(_) => assert!(frame > 3),
                        other => panic!("frame {frame}: {other:?}"),
                    }
                } else {
                    assert_eq!(out, TickOutcome::NotCars);
                }
            }
        }
        // 23 frames * 0.2 s = 4.6 s at 0.5 s interval without remainder loss -> 9 passes.
        assert_eq!(wrote, 9);
        let st = s.stats();
        assert_eq!(st.ticks, 9);
        assert_eq!(st.cities, 1, "no fake city resets");
        assert_eq!(st.other_instances, u64::from(2 * frames));
        assert!(city.extra(0, 5) > 0.0);
        for other in [drone, boat] {
            assert_eq!(city.extra_of(other, 0, 5), 0.0, "never written");
        }
    }

    /// Vanilla rewrites the vectors inside every `DtUpdate`; between pricing
    /// passes the session re-asserts the cached targets.
    #[test]
    fn reapply_undoes_vanilla_rewrites_between_passes() {
        let mut city = FakeCity::grid(4, 4, 300.0);
        city.set_count(5, 0, 30);
        let t = city.transport;
        let mut s = session(&city);
        assert!(matches!(
            s.on_tick(&mut city.mem, t, 1.0),
            TickOutcome::Wrote { .. }
        ));
        let p = city.extra(0, 5);
        assert!(p > 0.0);
        // Vanilla's slot-37 step: cliff on our link, a penalty on an empty one.
        city.set_extra(0, 5, 756.0);
        city.set_extra(1, 9, 126.0);
        let TickOutcome::Reapplied(r) = s.on_tick(&mut city.mem, t, 0.05) else {
            panic!("expected a re-apply");
        };
        assert_eq!((r.written, r.foreign), (2, 1));
        assert_eq!(city.extra(0, 5), p);
        assert_eq!(city.extra(1, 9), 0.0);
        // Unchanged since: nothing to do.
        let TickOutcome::Reapplied(r) = s.on_tick(&mut city.mem, t, 0.05) else {
            panic!("expected a re-apply");
        };
        assert_eq!((r.written, r.foreign), (0, 0));
        // Paused game (dt = 0) still re-asserts, never prices.
        city.set_extra(0, 5, 0.0);
        let TickOutcome::Reapplied(r) = s.on_tick(&mut city.mem, t, 0.0) else {
            panic!("expected a re-apply");
        };
        assert_eq!(r.written, 1);
        assert_eq!(s.stats().ticks, 1);
    }

    #[test]
    fn presets_and_defaults_are_unchanged() {
        let d = SessionConfig::default();
        assert!(d.enable_bpr);
        assert!(!d.hyst.enabled);
        assert_eq!(d.signals, SignalConfig::default());
        let s = SessionConfig::v4_2a();
        assert!(!s.enable_bpr);
        assert_eq!(s.signals, SignalConfig::v4_1());
        assert_eq!(s.hyst, HystConfig::v4_2a());
        assert_eq!(s.bpr, BprConfig::default());
        assert!(!s.bpr.stamp_changed, "never asks for slot 63");
        assert_eq!(
            SessionConfig {
                enable_bpr: true,
                signals: SignalConfig::default(),
                hyst: HystConfig::default(),
                ..s
            },
            d
        );
        assert_eq!(d.lane_opt, LaneOptConfig::default());
        assert!(
            !d.lane_opt.any() && !s.lane_opt.any(),
            "v4 / v4.2a: no lane_opt"
        );
        assert!(
            !d.hyst.enable_stopline_nudge && !s.hyst.enable_stopline_nudge,
            "v4 / v4.2a: no stop-line nudge"
        );
        let b = SessionConfig::v4_2b();
        assert_eq!(b.lane_opt, LaneOptConfig::v4_2b());
        assert_eq!(b.hyst, HystConfig::v4_2b());
        assert!(b.hyst.enabled && b.hyst.enable_stopline_nudge && b.hyst.is_valid());
        assert_eq!((b.hyst.min_hyst_m, b.hyst.max_hyst_m), (100.0, 300.0));
        assert_eq!(
            (b.hyst.stopline_cooldown_units, b.hyst.stopline_pos_margin_m),
            (2.0, 30.0)
        );
        assert_eq!(
            SessionConfig {
                lane_opt: LaneOptConfig::default(),
                hyst: HystConfig::v4_2a(),
                ..b
            },
            s,
            "v4.2b = v4.2a + U[100, 300] + stop-line nudge + lane_opt"
        );
        assert!(!b.enable_bpr && b.signals == SignalConfig::v4_1());
        let sess = EngineSession::new(
            SessionConfig {
                bpr: BprConfig::v4_1(),
                ..SessionConfig::v4_2a()
            },
            &EA_APP_10_3_6_0,
            0,
        );
        assert!(
            !sess.wants_penalty_hook(),
            "BPR off overrides stamp_changed"
        );
    }

    #[test]
    fn env_presets_and_overrides() {
        fn env<'a>(pairs: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<String> + 'a {
            move |k| {
                pairs
                    .iter()
                    .find(|(n, _)| *n == k)
                    .map(|(_, v)| (*v).to_owned())
            }
        }
        let (p, c) = session_config_from_env(env(&[])).unwrap();
        assert_eq!((p, c), (Preset::V4, SessionConfig::default()));
        let (p, c) = session_config_from_env(env(&[(PRESET_ENV, " V4_2A ")])).unwrap();
        assert_eq!((p, c), (Preset::V4_2a, SessionConfig::v4_2a()));
        assert_eq!(p.name(), "v4_2a");
        assert_eq!(Preset::parse("stage1"), Some(Preset::V4_2a));
        assert_eq!(Preset::parse("v4.2a"), Some(Preset::V4_2a));
        assert_eq!(Preset::parse("default"), Some(Preset::V4));
        // C250.
        let (_, c) =
            session_config_from_env(env(&[(PRESET_ENV, "v4_2a"), (HYST_MIN_ENV, "250")])).unwrap();
        assert_eq!((c.hyst.min_hyst_m, c.hyst.max_hyst_m), (250.0, 250.0));
        // U[200, 600].
        let (_, c) = session_config_from_env(env(&[
            (PRESET_ENV, "v4_2a"),
            (HYST_MIN_ENV, "200"),
            (HYST_MAX_ENV, "600.0"),
        ]))
        .unwrap();
        assert_eq!((c.hyst.min_hyst_m, c.hyst.max_hyst_m), (200.0, 600.0));
        assert!(c.hyst.enabled && !c.enable_bpr);
        // Max only: [500, 800].
        let (_, c) =
            session_config_from_env(env(&[(PRESET_ENV, "v4_2a"), (HYST_MAX_ENV, "800")])).unwrap();
        assert_eq!((c.hyst.min_hyst_m, c.hyst.max_hyst_m), (500.0, 800.0));
        // Errors fail closed.
        assert_eq!(
            session_config_from_env(env(&[(PRESET_ENV, "v5")])),
            Err(EnvConfigError::UnknownPreset("v5".into()))
        );
        assert_eq!(
            session_config_from_env(env(&[(PRESET_ENV, "v4_2a"), (HYST_MIN_ENV, "-3")])),
            Err(EnvConfigError::BadNumber {
                var: HYST_MIN_ENV,
                value: "-3".into()
            })
        );
        assert!(matches!(
            session_config_from_env(env(&[(PRESET_ENV, "v4_2a"), (HYST_MAX_ENV, "inf")])),
            Err(EnvConfigError::BadNumber { .. })
        ));
        assert_eq!(
            session_config_from_env(env(&[(PRESET_ENV, "v4_2a"), (HYST_MAX_ENV, "100")])),
            Err(EnvConfigError::BadRange)
        );
        assert_eq!(
            session_config_from_env(env(&[(HYST_MIN_ENV, "250")])),
            Err(EnvConfigError::HystOverrideWithoutHyst)
        );
        assert!(!EnvConfigError::BadRange.to_string().is_empty());
    }

    #[test]
    fn env_lane_opt_toggles() {
        fn env<'a>(pairs: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<String> + 'a {
            move |k| {
                pairs
                    .iter()
                    .find(|(n, _)| *n == k)
                    .map(|(_, v)| (*v).to_owned())
            }
        }
        let (p, c) = session_config_from_env(env(&[(PRESET_ENV, "v4.2b")])).unwrap();
        assert_eq!((p, c), (Preset::V4_2b, SessionConfig::v4_2b()));
        assert_eq!(p.name(), "v4_2b");
        // Toggles on any preset.
        let (_, c) =
            session_config_from_env(env(&[(PRESET_ENV, "v4_2a"), (LANE_VETO_ENV, "1")])).unwrap();
        assert!(c.lane_opt.enable_veto_35m && !c.lane_opt.enable_entry_lane);
        assert_eq!(c.hyst, HystConfig::v4_2a());
        let (_, c) =
            session_config_from_env(env(&[(LANE_OPT_ENV, " 1 "), (LANE_MIN_GAIN_ENV, "12.5")]))
                .unwrap();
        assert!(c.lane_opt.enable_entry_lane && !c.lane_opt.enable_veto_35m);
        assert_eq!(c.lane_opt.min_room_gain_m, 12.5);
        assert!(c.enable_bpr, "v4 preset otherwise unchanged");
        // `0` switches a preset's part off.
        let (_, c) =
            session_config_from_env(env(&[(PRESET_ENV, "v4_2b"), (LANE_VETO_ENV, "0")])).unwrap();
        assert!(!c.lane_opt.enable_veto_35m && c.lane_opt.enable_entry_lane);
        // Errors fail closed.
        assert_eq!(
            session_config_from_env(env(&[(LANE_OPT_ENV, "yes")])),
            Err(EnvConfigError::BadToggle {
                var: LANE_OPT_ENV,
                value: "yes".into()
            })
        );
        assert_eq!(
            session_config_from_env(env(&[(LANE_MIN_GAIN_ENV, "5")])),
            Err(EnvConfigError::LaneGainWithoutEntryLane)
        );
        assert!(matches!(
            session_config_from_env(env(&[(LANE_OPT_ENV, "1"), (LANE_MIN_GAIN_ENV, "-1")])),
            Err(EnvConfigError::BadNumber { .. })
        ));
        assert!(
            !EnvConfigError::LaneGainWithoutEntryLane
                .to_string()
                .is_empty()
        );
    }

    #[test]
    fn env_stopline_nudge_toggle() {
        fn env<'a>(pairs: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<String> + 'a {
            move |k| {
                pairs
                    .iter()
                    .find(|(n, _)| *n == k)
                    .map(|(_, v)| (*v).to_owned())
            }
        }
        // v4.2b: nudge on, U[100, 300]; flat C250 via SC13_HYST_MIN_M.
        let (p, c) = session_config_from_env(env(&[(PRESET_ENV, "v4_2b")])).unwrap();
        assert_eq!(p, Preset::V4_2b);
        assert!(c.hyst.enable_stopline_nudge);
        let (_, c) =
            session_config_from_env(env(&[(PRESET_ENV, "v4_2b"), (HYST_MIN_ENV, "250")])).unwrap();
        assert_eq!((c.hyst.min_hyst_m, c.hyst.max_hyst_m), (250.0, 250.0));
        assert!(
            c.hyst.enable_stopline_nudge,
            "range override keeps the nudge"
        );
        // v4.2a + link-entry + stop-line C250, no lane_opt.
        let (p, c) = session_config_from_env(env(&[
            (PRESET_ENV, "v4_2a"),
            (STOPLINE_NUDGE_ENV, "1"),
            (HYST_MIN_ENV, "250"),
        ]))
        .unwrap();
        assert_eq!(p, Preset::V4_2a);
        assert!(c.hyst.enabled && c.hyst.enable_stopline_nudge);
        assert_eq!((c.hyst.min_hyst_m, c.hyst.max_hyst_m), (250.0, 250.0));
        assert!(!c.lane_opt.any() && !c.enable_bpr);
        // `0` switches v4.2b's nudge off (link-entry stays on).
        let (_, c) =
            session_config_from_env(env(&[(PRESET_ENV, "v4.2b"), (STOPLINE_NUDGE_ENV, " 0 ")]))
                .unwrap();
        assert!(c.hyst.enabled && !c.hyst.enable_stopline_nudge);
        assert_eq!(
            c,
            SessionConfig {
                hyst: HystConfig {
                    enable_stopline_nudge: false,
                    ..HystConfig::v4_2b()
                },
                ..SessionConfig::v4_2b()
            }
        );
        // `0` on a preset without hysteresis is a harmless no-op; `1` fails.
        let (_, c) = session_config_from_env(env(&[(STOPLINE_NUDGE_ENV, "0")])).unwrap();
        assert_eq!(c, SessionConfig::default());
        assert_eq!(
            session_config_from_env(env(&[(STOPLINE_NUDGE_ENV, "1")])),
            Err(EnvConfigError::StoplineNudgeWithoutHyst)
        );
        assert_eq!(
            session_config_from_env(env(&[(PRESET_ENV, "v4_2b"), (STOPLINE_NUDGE_ENV, "on")])),
            Err(EnvConfigError::BadToggle {
                var: STOPLINE_NUDGE_ENV,
                value: "on".into()
            })
        );
        assert!(
            EnvConfigError::StoplineNudgeWithoutHyst
                .to_string()
                .contains(STOPLINE_NUDGE_ENV)
        );
    }

    /// §30 nudge through the session: runs only on a pricing pass, only with
    /// an engine, a target and the config on; never when not cartraffic.
    #[test]
    fn stopline_nudge_runs_on_pricing_passes_when_armed() {
        use crate::testkit::stopline::{FakePoolEngine, StopWorld, VEH, target};
        let cfg = SessionConfig {
            hyst: HystConfig {
                min_hyst_m: 250.0,
                max_hyst_m: 250.0,
                ..HystConfig::v4_2b()
            },
            ..SessionConfig::v4_2b()
        };
        let mut w = StopWorld::new();
        let vt = w.city.vtable;
        let mut e = FakePoolEngine::new();
        let mut s = EngineSession::new(cfg, &EA_APP_10_3_6_0, vt);
        assert!(s.wants_stopline_nudge() && !s.stopline_armed());
        // No target yet: the pass is skipped even with an engine.
        assert!(matches!(
            s.on_tick_with(w.mem(), VEH, 1.0, Some(&mut e)),
            TickOutcome::Wrote { .. }
        ));
        assert_eq!((w.timer(0), e.queries), (2.5, 0));
        s.set_stopline_target(Some(target()));
        assert!(s.stopline_armed());
        // Armed but no engine (plain on_tick): skipped.
        assert!(matches!(
            s.on_tick(w.mem(), VEH, 1.0),
            TickOutcome::Wrote { .. }
        ));
        assert_eq!(w.timer(0), 2.5);
        // Between pricing passes: nothing.
        assert!(matches!(
            s.on_tick_with(w.mem(), VEH, 0.1, Some(&mut e)),
            TickOutcome::Waiting
        ));
        assert_eq!(w.timer(0), 2.5);
        // Pricing pass with an engine: the leader is nudged.
        assert!(matches!(
            s.on_tick_with(w.mem(), VEH, 0.5, Some(&mut e)),
            TickOutcome::Wrote { .. }
        ));
        assert_eq!(w.timer(0), 0.0);
        assert_eq!(s.stats().last_stopline.nudges, 1);
        let st = s.stopline_stats();
        assert_eq!((st.passes, st.nudges, st.scans), (1, 1, 2));
        // Cooldown (2 units) holds over the next pass, then expires.
        w.city
            .mem
            .poke(crate::testkit::stopline::agent_addr(0) + 0x180, 4.5f32);
        s.on_tick_with(w.mem(), VEH, 0.5, Some(&mut e));
        assert_eq!(s.stats().last_stopline.cooldown_skips, 1);
        assert_eq!(w.timer(0), 4.5);
        for _ in 0..3 {
            s.on_tick_with(w.mem(), VEH, 0.5, Some(&mut e));
        }
        assert_eq!(w.timer(0), 0.0, "re-nudged after the cooldown");
        // A drone instance never runs the pass.
        let drone = w.city.add_transport(crate::testkit::DRONE);
        assert!(matches!(
            s.on_tick_with(w.mem(), drone, 5.0, Some(&mut e)),
            TickOutcome::NotCars
        ));
        // Config off (v4.2a): target and engine are ignored.
        let mut w = StopWorld::new();
        let mut s = EngineSession::new(SessionConfig::v4_2a(), &EA_APP_10_3_6_0, vt);
        s.set_stopline_target(Some(target()));
        assert!(!s.stopline_armed());
        s.on_tick_with(w.mem(), VEH, 1.0, Some(&mut e));
        assert_eq!(w.timer(0), 2.5);
        assert_eq!(s.stopline_stats().passes, 0);
    }

    /// v4.2a: mirror + loads + v4.1 signals only; `+0x84/+0x94` are never
    /// written (not by pricing, re-apply, the slot-63 body or the kill-switch
    /// restore), whatever vanilla puts there.
    #[test]
    fn v4_2a_never_touches_extra_costs_but_drives_v4_1_signals() {
        let mut city = FakeCity::grid(6, 6, 250.0);
        assert!(city.attach_interior_signals() > 0);
        city.attach_notify_records();
        let t = city.transport;
        let n = city.link_count();
        // Vanilla slot-63 values (2×/6×/16× bands) and heavy loads.
        for l in 0..n {
            city.set_extra(0, l, [0.0, 126.0, 378.0, 1008.0][(l % 4) as usize]);
            city.set_extra(1, l, [1008.0, 0.0, 126.0, 378.0][(l % 4) as usize]);
            city.set_count(l, (l % 2) as usize, (l % 30) as usize);
        }
        let snapshot = |c: &FakeCity| -> Vec<(f32, f32)> {
            (0..n).map(|l| (c.extra(0, l), c.extra(1, l))).collect()
        };
        let before = snapshot(&city);
        let mut s = EngineSession::new(
            SessionConfig {
                bpr: BprConfig {
                    ema_alpha: 1.0,
                    update_interval_s: 0.5,
                    ..BprConfig::default()
                },
                ..SessionConfig::v4_2a()
            },
            &EA_APP_10_3_6_0,
            city.vtable,
        );
        assert!(!s.wants_penalty_hook());
        let mut wrote = 0;
        for step in 0..40u32 {
            city.set_count(step % n, (step % 2) as usize, 25);
            match s.on_tick(&mut city.mem, t, if step % 3 == 0 { 1.0 } else { 0.1 }) {
                TickOutcome::Wrote { report, .. } => {
                    assert_eq!(report, TickReport::default(), "no pricing / writes");
                    wrote += 1;
                }
                TickOutcome::Waiting => {}
                other => panic!("step {step}: {other:?}"),
            }
        }
        assert!(wrote > 5);
        let st = s.stats();
        assert!(st.last_signal.signalised > 0, "signals driven");
        assert!(st.signal_green_writes > 0, "v4.1 controller wrote greens");
        assert_eq!((st.reapplied, st.reapply_writes, st.foreign), (0, 0, 0));
        assert_eq!(s.writer().ticks(), 0, "BPR writer never ran");
        // Even with a (wrongly) installed slot-63 layout the body is inert.
        s.set_penalty_hook(EA_APP_10_3_6_0.penalty_writer);
        assert!(!s.penalty_hook_active());
        assert_eq!(
            s.on_penalty_writer(&mut city.mem, t),
            PenaltyHookOutcome::Inactive
        );
        // Kill switch: signals restored, extra costs untouched.
        let TrippedOutcome::Restored(r) = s.on_tripped(&mut city.mem, t, 1) else {
            panic!("expected a restore pass");
        };
        assert_eq!(r, RestoreReport::default());
        assert!(s.stats().last_signal_restore.restored > 0);
        assert_eq!(snapshot(&city), before, "+0x84/+0x94 byte-identical");
        for l in 0..n {
            assert_eq!(city.notify_changed(0, l), 0);
            assert_eq!(city.notify_changed(1, l), 0);
        }
    }

    #[test]
    fn slot63_mode_prices_on_dt_update_and_writes_with_stamps_in_the_hook() {
        let mut city = FakeCity::grid(4, 4, 300.0);
        city.attach_notify_records();
        city.set_count(5, 0, 30);
        let drone = city.add_transport(crate::testkit::DRONE);
        let t = city.transport;
        let mut s = EngineSession::new(
            SessionConfig {
                bpr: BprConfig {
                    ema_alpha: 1.0,
                    ..BprConfig::v4_1()
                },
                ..SessionConfig::default()
            },
            &EA_APP_10_3_6_0,
            city.vtable,
        );
        // Not installed: the hook body is inert, v4 path writes.
        assert_eq!(
            s.on_penalty_writer(&mut city.mem, t),
            PenaltyHookOutcome::Inactive
        );
        let pw = EA_APP_10_3_6_0.penalty_writer;
        s.set_penalty_hook(pw);
        assert!(s.penalty_hook_active());
        assert_eq!(
            s.on_penalty_writer(&mut city.mem, t),
            PenaltyHookOutcome::Waiting
        );

        // Pricing pass: price only, nothing written yet.
        let TickOutcome::Wrote { report, .. } = s.on_tick(&mut city.mem, t, 1.0) else {
            panic!("expected a pricing pass");
        };
        assert_eq!((report.written, report.nonzero), (0, 1));
        assert_eq!(city.extra(0, 5), 0.0);
        // Between passes there is no post-DtUpdate re-apply.
        assert_eq!(s.on_tick(&mut city.mem, t, 0.05), TickOutcome::Waiting);

        // Engine tick: vanilla's original wrote its value and bumped the
        // cursor, then our hook.
        city.set_extra(0, 5, 600.0);
        city.set_notify_cursor(41);
        assert_eq!(
            s.on_penalty_writer(&mut city.mem, drone),
            PenaltyHookOutcome::NotCars
        );
        let PenaltyHookOutcome::Wrote(r) = s.on_penalty_writer(&mut city.mem, t) else {
            panic!("expected a hook write");
        };
        assert_eq!((r.written, r.stamped), (1, 1));
        let p = city.extra(0, 5);
        assert!(p > 0.0 && p != 600.0);
        assert_eq!(city.notify_changed(0, 5), 1);
        assert_eq!(city.notify_stamp(0, 5), 41, "stamp = cursor at +0x04");
        assert_eq!(city.notify_stamp(1, 5), 0, "other direction untouched");
        assert_eq!(city.extra_of(drone, 0, 5), 0.0, "drone never written");

        // Next engine tick: vanilla rewrites + clears stamps; ours is back
        // without a new stamp (LPA* already knows it).
        city.clear_notify_changed();
        city.set_extra(0, 5, 600.0);
        city.set_notify_cursor(42);
        let PenaltyHookOutcome::Wrote(r) = s.on_penalty_writer(&mut city.mem, t) else {
            panic!("expected a hook write");
        };
        assert_eq!((r.written, r.stamped), (1, 0));
        assert_eq!(city.extra(0, 5), p);
        assert_eq!(city.notify_stamp(0, 5), 41, "no re-stamp without a change");
        let st = s.stats();
        assert_eq!((st.penalty_hook_writes, st.notify_stamps), (2, 1));

        // Missing notify records fail (and eventually fault) without writing.
        city.mem.poke(t + 0x188, EngineVec::default());
        city.set_extra(0, 5, 600.0);
        assert!(matches!(
            s.on_penalty_writer(&mut city.mem, t),
            PenaltyHookOutcome::Skipped(_)
        ));
        assert_eq!(city.extra(0, 5), 600.0);

        // Hook removed: back to the v4 writer.
        s.set_penalty_hook(None);
        assert!(matches!(
            s.on_tick(&mut city.mem, t, 0.0),
            TickOutcome::Wrote { .. }
        ));
        assert_eq!(city.extra(0, 5), p);
    }

    #[test]
    fn env_car_step_on_the_vanilla_preset() {
        use crate::car_step::{CAR_STEP_MAX_ENV, CAR_STEP_SPLIT_ENV, CarStepMode};
        let env = |pairs: &[(&str, &str)]| {
            let pairs: Vec<(String, String)> = pairs
                .iter()
                .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
                .collect();
            session_config_from_env(move |k| {
                pairs.iter().find(|(n, _)| n == k).map(|(_, v)| v.clone())
            })
        };
        let (_, c) = env(&[(PRESET_ENV, "vanilla")]).unwrap();
        assert_eq!(c.car_step.mode, None);
        assert!(c.is_pure_vanilla());
        // Profile only: hook for timing, still pure vanilla.
        let (_, c) = env(&[(PRESET_ENV, "vanilla"), (CAR_STEP_SPLIT_ENV, "1")]).unwrap();
        assert_eq!(c.car_step.mode, Some(CarStepMode::Split(1)));
        assert!(c.is_pure_vanilla() && !c.speed_mod.enabled());
        assert!(!c.enable_bpr && !c.signals.enabled && !c.hyst.enabled);
        // Car step only: nothing else changes.
        let (_, c) = env(&[(PRESET_ENV, "vanilla"), (CAR_STEP_SPLIT_ENV, "2")]).unwrap();
        assert_eq!(c.car_step.mode, Some(CarStepMode::Split(2)));
        assert!(!c.is_pure_vanilla());
        let rest = SessionConfig {
            car_step: crate::car_step::CarStepConfig::default(),
            ..c
        };
        assert_eq!(rest, SessionConfig::vanilla());
        let (_, c) = env(&[(CAR_STEP_SPLIT_ENV, "3"), (CAR_STEP_MAX_ENV, "0.0115")]).unwrap();
        assert_eq!(c.car_step.mode, Some(CarStepMode::MaxStep(0.0115)));
        for bad in [
            &[(CAR_STEP_SPLIT_ENV, "0")][..],
            &[(CAR_STEP_MAX_ENV, "0.2")][..],
        ] {
            let e = env(bad).unwrap_err();
            assert!(matches!(e, EnvConfigError::BadCarStep(_)), "{e}");
        }
    }

    #[test]
    fn env_car_step_share_with_the_max_only_and_with_the_frame_cap() {
        use crate::car_step::{
            CAR_STEP_MAX_ENV as M, CAR_STEP_SHARE_ENV as S, CAR_STEP_SPLIT_ENV, CarStepMode,
        };
        use crate::frame_cap::FRAME_CAP_FPS_ENV as F;
        use crate::vehicle_split::VEHICLE_UPDATE_SPLIT_ENV as V;
        let env = |pairs: &[(&str, &str)]| {
            let pairs: Vec<(String, String)> = pairs
                .iter()
                .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
                .collect();
            session_config_from_env(move |k| {
                pairs.iter().find(|(n, _)| n == k).map(|(_, v)| v.clone())
            })
        };
        // Absent: exactly as before.
        let (_, c) = env(&[(PRESET_ENV, "vanilla"), (M, "0.0166")]).unwrap();
        assert_eq!(c.car_step.share, None);
        // The test arm: vanilla, max 0.0166, share 0.3; nothing else changes.
        let (_, c) = env(&[(PRESET_ENV, "vanilla"), (M, "0.0166"), (S, "0.3")]).unwrap();
        assert_eq!(c.car_step.mode, Some(CarStepMode::MaxStep(0.0166)));
        assert_eq!(c.car_step.share, Some(0.3));
        assert!(!c.is_pure_vanilla());
        let rest = SessionConfig {
            car_step: crate::car_step::CarStepConfig::default(),
            ..c
        };
        assert_eq!(rest, SessionConfig::vanilla(), "nothing else changes");
        // With the frame cap (its wait counts as frame time outside the car
        // step) and on any preset.
        let (_, c) = env(&[(M, "0.0083"), (S, "0.5"), (F, "60")]).unwrap();
        assert_eq!((c.car_step.share, c.frame_cap.fps), (Some(0.5), Some(60)));
        for bad in [
            &[(S, "0.3")][..],
            &[(PRESET_ENV, "vanilla"), (S, "0.3"), (F, "60")][..],
            &[(CAR_STEP_SPLIT_ENV, "2"), (S, "0.3")][..],
            &[(CAR_STEP_SPLIT_ENV, "2"), (M, "0.01"), (S, "0.3")][..],
            &[(M, "0.01"), (S, "0.95")][..],
            &[(M, "0.01"), (S, "0.01")][..],
            &[(M, "0.01"), (S, "NaN")][..],
            &[(M, "0.01"), (S, "inf")][..],
            &[(M, "0.01"), (S, "x")][..],
        ] {
            let e = env(bad).unwrap_err();
            assert!(matches!(e, EnvConfigError::BadCarStep(_)), "{e}");
            assert!(e.to_string().contains(S), "{e}");
        }
        // The vehicle update split is still refused with the max.
        let e = env(&[(V, "2"), (M, "0.01"), (S, "0.3")]).unwrap_err();
        assert!(matches!(e, EnvConfigError::BadVehicleSplit(_)), "{e}");
    }

    #[test]
    fn env_vehicle_split_on_the_vanilla_preset_and_one_experiment_at_a_time() {
        use crate::car_step::{CAR_STEP_MAX_ENV, CAR_STEP_SPLIT_ENV, CarStepMode};
        use crate::vehicle_split::{VEHICLE_UPDATE_SPLIT_ENV as V, VehicleSplitConfig};
        let env = |pairs: &[(&str, &str)]| {
            let pairs: Vec<(String, String)> = pairs
                .iter()
                .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
                .collect();
            session_config_from_env(move |k| {
                pairs.iter().find(|(n, _)| n == k).map(|(_, v)| v.clone())
            })
        };
        let (_, c) = env(&[(PRESET_ENV, "vanilla")]).unwrap();
        assert_eq!(c.vehicle_split.k, None);
        // `1` is off: still pure vanilla.
        let (_, c) = env(&[(PRESET_ENV, "vanilla"), (V, "1")]).unwrap();
        assert_eq!(c.vehicle_split.k, None);
        assert!(c.is_pure_vanilla());
        // The test arm: vanilla, split 2, car step timing only.
        let (_, c) = env(&[(PRESET_ENV, "vanilla"), (V, "2"), (CAR_STEP_SPLIT_ENV, "1")]).unwrap();
        assert_eq!(c.vehicle_split.k, Some(2));
        assert_eq!(c.car_step.mode, Some(CarStepMode::Split(1)));
        assert!(!c.is_pure_vanilla());
        let rest = SessionConfig {
            car_step: crate::car_step::CarStepConfig::default(),
            vehicle_split: VehicleSplitConfig::default(),
            ..c
        };
        assert_eq!(rest, SessionConfig::vanilla(), "nothing else changes");
        for bad in [
            &[(V, "5")][..],
            &[(V, "2"), (CAR_STEP_SPLIT_ENV, "2")][..],
            &[(V, "4"), (CAR_STEP_MAX_ENV, "0.05")][..],
            &[(PRESET_ENV, "vanilla"), (V, "3"), (CAR_STEP_SPLIT_ENV, "8")][..],
        ] {
            let e = env(bad).unwrap_err();
            assert!(matches!(e, EnvConfigError::BadVehicleSplit(_)), "{e}");
            assert!(e.to_string().contains(V), "{e}");
        }
    }

    /// §36.17: skips go through the same validation (an error keeps the
    /// session vanilla), a session with a skip is not pure vanilla, and
    /// the cull counter alone on the timing-only hook still is.
    #[test]
    fn env_car_step_skip_and_cull_count() {
        use crate::car_step::{CAR_STEP_EXTRA_ENV as X, CAR_STEP_SPLIT_ENV, CarStepEnvProblem};
        use crate::substep_skip::{CAR_STEP_CULL_COUNT_ENV as C, CAR_STEP_EXTRA_SKIP_ENV as K};
        let env = |pairs: &[(&str, &str)]| {
            let pairs: Vec<(String, String)> = pairs
                .iter()
                .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
                .collect();
            session_config_from_env(move |k| {
                pairs.iter().find(|(n, _)| n == k).map(|(_, v)| v.clone())
            })
        };
        let (_, c) = env(&[(PRESET_ENV, "vanilla"), (X, "1"), (K, "cull")]).unwrap();
        assert_eq!(c.car_step.skip, crate::substep_skip::SkipGroup::Cull.bit());
        assert!(!c.is_pure_vanilla());
        for bad in [
            vec![(PRESET_ENV, "vanilla"), (K, "cull")],
            vec![(PRESET_ENV, "vanilla"), (X, "1"), (K, "")],
            vec![(PRESET_ENV, "vanilla"), (X, "1"), (K, "cache")],
            vec![(PRESET_ENV, "vanilla"), (C, "1")],
        ] {
            assert!(
                matches!(env(&bad), Err(EnvConfigError::BadCarStep(_))),
                "{bad:?}"
            );
        }
        assert!(matches!(
            env(&[(K, "cull")]),
            Err(EnvConfigError::BadCarStep(e)) if e.problem == CarStepEnvProblem::SkipWithoutExtra
        ));
        let (_, c) = env(&[(PRESET_ENV, "vanilla"), (CAR_STEP_SPLIT_ENV, "1"), (C, "1")]).unwrap();
        assert!(c.car_step.cull_count);
        assert!(c.is_pure_vanilla(), "the counter only counts");
    }

    /// §36.32: the frozen-car census: count only (a vanilla session with
    /// the timing-only hook and the census stays pure vanilla), with the
    /// max, the split, the cull counter, the leader-credit probe and the
    /// step-fix levels; rejected without a mode, with extra sub-steps and
    /// for a value other than 0 / 1 (verbatim messages).
    #[test]
    fn env_car_step_frozen_count() {
        use crate::car_step::{
            CAR_STEP_EXTRA_ENV as X, CAR_STEP_MAX_ENV as M, CAR_STEP_SPLIT_ENV as SP,
        };
        use crate::substep_probe::CAR_STEP_FROZEN_COUNT_ENV as Z;
        use crate::substep_skip::CAR_STEP_CULL_COUNT_ENV as C;
        let env = |pairs: &[(&str, &str)]| {
            let pairs: Vec<(String, String)> = pairs
                .iter()
                .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
                .collect();
            session_config_from_env(move |k| {
                pairs.iter().find(|(n, _)| n == k).map(|(_, v)| v.clone())
            })
        };
        // Unset and `0`: exactly the session without the variable.
        for z in [None, Some("0"), Some(" 0 ")] {
            let mut p = vec![(PRESET_ENV, "vanilla"), (SP, "1")];
            if let Some(z) = z {
                p.push((Z, z));
            }
            let (_, c) = env(&p).unwrap();
            let (_, d) = env(&[(PRESET_ENV, "vanilla"), (SP, "1")]).unwrap();
            assert_eq!(c, d, "{z:?}");
            assert!(!c.car_step.frozen_count);
        }
        let (_, c) = env(&[(PRESET_ENV, "vanilla"), (SP, "1"), (Z, "1")]).unwrap();
        assert!(c.car_step.frozen_count);
        assert!(c.is_pure_vanilla(), "the census only counts");
        assert_eq!(
            c.car_step.to_string(),
            "split 1 (timing only) + frozen count"
        );
        for ok in [
            vec![(M, "0.0111"), (Z, "1")],
            vec![(SP, "4"), (Z, "1"), (C, "1")],
            vec![(M, "0.0125"), (Z, "1"), (C, "1")],
            vec![
                (SP, "1"),
                (Z, "1"),
                (crate::leader_credit::LEADER_CREDIT_ENV, "probe"),
            ],
            vec![(crate::step_fix::STEP_FIX_ENV, "fixed"), (Z, "1")],
            vec![(crate::step_fix::STEP_FIX_ENV, "budget"), (Z, " 1 ")],
        ] {
            let (_, c) = env(&ok).unwrap_or_else(|e| panic!("{ok:?}: {e}"));
            assert!(c.car_step.frozen_count, "{ok:?}");
        }
        let (_, c) = env(&[
            (PRESET_ENV, "vanilla"),
            (SP, "1"),
            (Z, "1"),
            (crate::leader_credit::LEADER_CREDIT_ENV, "probe"),
        ])
        .unwrap();
        assert!(c.is_pure_vanilla(), "probe + census");
        for (bad, msg) in [
            (
                vec![(Z, "1")],
                "SC13_CAR_STEP_FROZEN_COUNT=\"1\": the sub-step instruments need the car step hook (SC13_CAR_STEP_SPLIT or SC13_CAR_STEP_MAX)",
            ),
            (
                vec![(X, "1"), (Z, "1")],
                "SC13_CAR_STEP_FROZEN_COUNT=\"1\": not valid with SC13_CAR_STEP_EXTRA; the sub-step instruments go with SC13_CAR_STEP_SPLIT or SC13_CAR_STEP_MAX only",
            ),
            (
                vec![(SP, "2"), (X, "2"), (Z, "1")],
                "SC13_CAR_STEP_FROZEN_COUNT=\"1\": not valid with SC13_CAR_STEP_EXTRA; the sub-step instruments go with SC13_CAR_STEP_SPLIT or SC13_CAR_STEP_MAX only",
            ),
            (
                vec![(SP, "1"), (Z, "2")],
                "SC13_CAR_STEP_FROZEN_COUNT=\"2\": expected 1 or 0",
            ),
            (
                vec![(SP, "1"), (Z, "on")],
                "SC13_CAR_STEP_FROZEN_COUNT=\"on\": expected 1 or 0",
            ),
            (
                vec![(SP, "1"), (Z, "")],
                "SC13_CAR_STEP_FROZEN_COUNT=\"\": expected 1 or 0",
            ),
        ] {
            match env(&bad) {
                Err(EnvConfigError::BadCarStep(e)) => assert_eq!(e.to_string(), msg, "{bad:?}"),
                other => panic!("{bad:?}: {other:?}"),
            }
        }
    }

    /// §36.35: the walk setting: `fast` by default and when set, `checked`
    /// on request (ASCII case-insensitive, trimmed); only with the census
    /// or two-rate stepping; neither the config text nor pure vanilla
    /// changes.
    #[test]
    fn env_car_step_walk() {
        use crate::car_step::{CAR_STEP_MAX_ENV as M, CAR_STEP_SPLIT_ENV as SP};
        use crate::substep_probe::{
            CAR_STEP_FROZEN_COUNT_ENV as Z, CAR_STEP_PART_TIME_ENV as P, CAR_STEP_WALK_ENV as W,
        };
        use crate::two_rate::CAR_STEP_TWO_RATE_ENV as R;
        let env = |pairs: &[(&str, &str)]| {
            let pairs: Vec<(String, String)> = pairs
                .iter()
                .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
                .collect();
            session_config_from_env(move |k| {
                pairs.iter().find(|(n, _)| n == k).map(|(_, v)| v.clone())
            })
        };
        assert_eq!(W, "SC13_CAR_STEP_WALK");
        // Default: fast; `fast` is exactly the default.
        let (_, d) = env(&[(PRESET_ENV, "vanilla"), (SP, "1"), (Z, "1")]).unwrap();
        assert!(!d.car_step.walk_checked);
        for v in ["fast", " FAST ", "Fast"] {
            let (_, c) = env(&[(PRESET_ENV, "vanilla"), (SP, "1"), (Z, "1"), (W, v)]).unwrap();
            assert_eq!(c, d, "{v:?}");
        }
        // Checked: with the census, with two-rate (both rules), with both.
        for ok in [
            vec![(PRESET_ENV, "vanilla"), (SP, "1"), (Z, "1"), (W, "checked")],
            vec![(M, "0.0111"), (R, "1"), (W, " Checked ")],
            vec![(M, "0.0111"), (R, "queue"), (W, "CHECKED")],
            vec![(M, "0.0111"), (Z, "1"), (R, "1"), (W, "checked")],
        ] {
            let (_, c) = env(&ok).unwrap_or_else(|e| panic!("{ok:?}: {e}"));
            assert!(c.car_step.walk_checked, "{ok:?}");
        }
        let (_, c) = env(&[(PRESET_ENV, "vanilla"), (SP, "1"), (Z, "1"), (W, "checked")]).unwrap();
        assert!(c.is_pure_vanilla(), "the census still only counts");
        assert_eq!(
            c.car_step.to_string(),
            "split 1 (timing only) + frozen count",
            "the config text is unchanged"
        );
        let need = "the walk setting needs the census or two-rate stepping (SC13_CAR_STEP_FROZEN_COUNT=1 or SC13_CAR_STEP_TWO_RATE)";
        for (bad, msg) in [
            (
                vec![(W, "fast")],
                format!("SC13_CAR_STEP_WALK=\"fast\": {need}"),
            ),
            (
                vec![(SP, "1"), (W, "checked")],
                format!("SC13_CAR_STEP_WALK=\"checked\": {need}"),
            ),
            (
                vec![(SP, "1"), (Z, "0"), (P, "1"), (W, "fast")],
                format!("SC13_CAR_STEP_WALK=\"fast\": {need}"),
            ),
            (
                vec![(M, "0.0111"), (R, "0"), (W, "checked")],
                format!("SC13_CAR_STEP_WALK=\"checked\": {need}"),
            ),
            (
                vec![(SP, "1"), (Z, "1"), (W, "raw")],
                "SC13_CAR_STEP_WALK=\"raw\": expected fast or checked".to_string(),
            ),
            (
                vec![(SP, "1"), (Z, "1"), (W, "")],
                "SC13_CAR_STEP_WALK=\"\": expected fast or checked".to_string(),
            ),
            (
                vec![(SP, "1"), (Z, "1"), (W, "1")],
                "SC13_CAR_STEP_WALK=\"1\": expected fast or checked".to_string(),
            ),
            (
                vec![(W, "slow")],
                "SC13_CAR_STEP_WALK=\"slow\": expected fast or checked".to_string(),
            ),
        ] {
            match env(&bad) {
                Err(EnvConfigError::BadCarStep(e)) => assert_eq!(e.to_string(), msg, "{bad:?}"),
                other => panic!("{bad:?}: {other:?}"),
            }
        }
    }

    /// §36.32: the part timing: time only (pure vanilla stays), with the
    /// census and the cull counter; the same rejections as the census.
    #[test]
    fn env_car_step_part_time() {
        use crate::car_step::{
            CAR_STEP_EXTRA_ENV as X, CAR_STEP_MAX_ENV as M, CAR_STEP_SPLIT_ENV as SP,
        };
        use crate::substep_probe::{CAR_STEP_FROZEN_COUNT_ENV as Z, CAR_STEP_PART_TIME_ENV as P};
        use crate::substep_skip::CAR_STEP_CULL_COUNT_ENV as C;
        let env = |pairs: &[(&str, &str)]| {
            let pairs: Vec<(String, String)> = pairs
                .iter()
                .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
                .collect();
            session_config_from_env(move |k| {
                pairs.iter().find(|(n, _)| n == k).map(|(_, v)| v.clone())
            })
        };
        let (_, off) = env(&[(PRESET_ENV, "vanilla"), (SP, "1")]).unwrap();
        let (_, zero) = env(&[(PRESET_ENV, "vanilla"), (SP, "1"), (P, "0")]).unwrap();
        assert_eq!(off, zero);
        let (_, c) = env(&[(PRESET_ENV, "vanilla"), (SP, "1"), (P, "1")]).unwrap();
        assert!(c.car_step.part_time && !c.car_step.frozen_count);
        assert!(c.is_pure_vanilla(), "the timing only times");
        let (_, c) = env(&[(M, "0.0111"), (P, "1"), (Z, "1"), (C, "1")]).unwrap();
        assert!(c.car_step.part_time && c.car_step.frozen_count && c.car_step.cull_count);
        assert_eq!(
            c.car_step.to_string(),
            "max 0.0111 + cull count + frozen count + part time"
        );
        for (bad, msg) in [
            (
                vec![(P, "1")],
                "SC13_CAR_STEP_PART_TIME=\"1\": the sub-step instruments need the car step hook (SC13_CAR_STEP_SPLIT or SC13_CAR_STEP_MAX)",
            ),
            (
                vec![(X, "3"), (P, "1")],
                "SC13_CAR_STEP_PART_TIME=\"1\": not valid with SC13_CAR_STEP_EXTRA; the sub-step instruments go with SC13_CAR_STEP_SPLIT or SC13_CAR_STEP_MAX only",
            ),
            (
                vec![(SP, "2"), (P, "yes")],
                "SC13_CAR_STEP_PART_TIME=\"yes\": expected 1 or 0",
            ),
        ] {
            match env(&bad) {
                Err(EnvConfigError::BadCarStep(e)) => assert_eq!(e.to_string(), msg, "{bad:?}"),
                other => panic!("{bad:?}: {other:?}"),
            }
        }
    }

    /// §36.33: two-rate stepping: with a split plan only, never pure
    /// vanilla, with the share, the cull counter, the census, the leader
    /// credit, the crossing counter, the frame cap and the step-fix levels;
    /// rejected alone, with split 1, with extra sub-steps and with the part
    /// timing (verbatim messages).
    #[test]
    fn env_car_step_two_rate() {
        use crate::car_step::{
            CAR_STEP_EXTRA_ENV as X, CAR_STEP_MAX_ENV as M, CAR_STEP_SHARE_ENV as S,
            CAR_STEP_SPLIT_ENV as SP,
        };
        use crate::substep_probe::{CAR_STEP_FROZEN_COUNT_ENV as Z, CAR_STEP_PART_TIME_ENV as P};
        use crate::substep_skip::CAR_STEP_CULL_COUNT_ENV as C;
        use crate::two_rate::CAR_STEP_TWO_RATE_ENV as R;
        let env = |pairs: &[(&str, &str)]| {
            let pairs: Vec<(String, String)> = pairs
                .iter()
                .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
                .collect();
            session_config_from_env(move |k| {
                pairs.iter().find(|(n, _)| n == k).map(|(_, v)| v.clone())
            })
        };
        let (_, a) = env(&[(PRESET_ENV, "vanilla"), (M, "0.0111")]).unwrap();
        let (_, b) = env(&[(PRESET_ENV, "vanilla"), (M, "0.0111"), (R, "0")]).unwrap();
        assert_eq!(a, b, "0 = unset");
        let (_, c) = env(&[(PRESET_ENV, "vanilla"), (M, "0.0111"), (R, "1")]).unwrap();
        assert_eq!(c.car_step.two_rate, crate::two_rate::MODE_SKIP);
        assert!(!c.is_pure_vanilla());
        assert_eq!(c.car_step.to_string(), "max 0.0111 + two-rate skip");
        for ok in [
            vec![(SP, "2"), (R, "1")],
            vec![(SP, "8"), (R, " 1 ")],
            vec![(M, "0.0111"), (S, "0.25"), (R, "1")],
            vec![(M, "0.0111"), (C, "1"), (Z, "1"), (R, "1")],
            vec![
                (M, "0.0111"),
                (R, "1"),
                (crate::leader_credit::LEADER_CREDIT_ENV, "probe"),
            ],
            vec![
                (M, "0.0111"),
                (R, "1"),
                (crate::leader_credit::LEADER_CREDIT_ENV, "1"),
            ],
            vec![
                (M, "0.0111"),
                (R, "1"),
                (crate::crossing::CROSSING_COUNT_ENV, "1"),
            ],
            vec![
                (M, "0.0111"),
                (R, "1"),
                (crate::frame_cap::FRAME_CAP_FPS_ENV, "30"),
            ],
            vec![(crate::step_fix::STEP_FIX_ENV, "fixed"), (R, "1")],
            vec![(crate::step_fix::STEP_FIX_ENV, "budget"), (R, "1")],
        ] {
            let (_, c) = env(&ok).unwrap_or_else(|e| panic!("{ok:?}: {e}"));
            assert_eq!(c.car_step.two_rate, crate::two_rate::MODE_SKIP, "{ok:?}");
            assert!(!c.is_pure_vanilla(), "{ok:?}");
        }
        for (bad, msg) in [
            (
                vec![(R, "1")],
                "SC13_CAR_STEP_TWO_RATE=\"1\": two-rate stepping needs a split plan (SC13_CAR_STEP_MAX, or SC13_CAR_STEP_SPLIT of 2 or more)",
            ),
            (
                vec![(SP, "1"), (R, "1")],
                "SC13_CAR_STEP_TWO_RATE=\"1\": two-rate stepping needs a split plan (SC13_CAR_STEP_MAX, or SC13_CAR_STEP_SPLIT of 2 or more)",
            ),
            (
                vec![(X, "1"), (R, "1")],
                "SC13_CAR_STEP_TWO_RATE=\"1\": not valid with SC13_CAR_STEP_EXTRA; two-rate stepping needs SC13_CAR_STEP_MAX, or SC13_CAR_STEP_SPLIT of 2 or more",
            ),
            (
                vec![(SP, "3"), (X, "2"), (R, "1")],
                "SC13_CAR_STEP_TWO_RATE=\"1\": not valid with SC13_CAR_STEP_EXTRA; two-rate stepping needs SC13_CAR_STEP_MAX, or SC13_CAR_STEP_SPLIT of 2 or more",
            ),
            (
                vec![(M, "0.0111"), (P, "1"), (R, "1")],
                "SC13_CAR_STEP_TWO_RATE=\"1\": not valid with SC13_CAR_STEP_PART_TIME (both put their own stubs at #7 and #12)",
            ),
            (
                vec![(M, "0.0111"), (R, "2")],
                "SC13_CAR_STEP_TWO_RATE=\"2\": expected 0, 1 (= skip), none, or a comma-separated list of queue, flow, still",
            ),
            (
                vec![(M, "0.0111"), (R, "on")],
                "SC13_CAR_STEP_TWO_RATE=\"on\": expected 0, 1 (= skip), none, or a comma-separated list of queue, flow, still",
            ),
        ] {
            match env(&bad) {
                Err(EnvConfigError::BadCarStep(e)) => assert_eq!(e.to_string(), msg, "{bad:?}"),
                other => panic!("{bad:?}: {other:?}"),
            }
        }
    }

    /// §36.33.7: the class lists of two-rate stepping: the same rules as
    /// the skip rule, and not with a horizon reference step (verbatim).
    #[test]
    fn env_car_step_two_rate_classes() {
        use crate::car_step::{CAR_STEP_MAX_ENV as M, CAR_STEP_SPLIT_ENV as SP};
        use crate::horizon::HORIZON_FACTOR_ENV as HF;
        use crate::two_rate::{
            CAR_STEP_TWO_RATE_ENV as R, CLASS_FLOW, CLASS_QUEUE, CLASS_STILL, MODE_SKIP,
        };
        let env = |pairs: &[(&str, &str)]| {
            let pairs: Vec<(String, String)> = pairs
                .iter()
                .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
                .collect();
            session_config_from_env(move |k| {
                pairs.iter().find(|(n, _)| n == k).map(|(_, v)| v.clone())
            })
        };
        for (v, want, text) in [
            ("queue", CLASS_QUEUE, "max 0.0111 + two-rate fine queue"),
            ("flow", CLASS_FLOW, "max 0.0111 + two-rate fine flow"),
            (
                "queue,flow",
                CLASS_QUEUE | CLASS_FLOW,
                "max 0.0111 + two-rate fine queue,flow",
            ),
            (
                " Still , QUEUE ",
                CLASS_STILL | CLASS_QUEUE,
                "max 0.0111 + two-rate fine queue,still",
            ),
            ("skip", MODE_SKIP, "max 0.0111 + two-rate skip"),
        ] {
            let (_, c) = env(&[(M, "0.0111"), (R, v)]).unwrap_or_else(|e| panic!("{v}: {e}"));
            assert_eq!(c.car_step.two_rate, want, "{v}");
            assert_eq!(c.car_step.to_string(), text);
            assert!(!c.is_pure_vanilla());
        }
        let (_, c) = env(&[(SP, "3"), (R, "queue")]).unwrap();
        assert_eq!(c.car_step.two_rate, CLASS_QUEUE);
        // The skip rule may go with a horizon reference step.
        let (_, c) = env(&[(M, "0.0111"), (R, "1"), (HF, "0.5")]).unwrap();
        assert_eq!(c.car_step.two_rate, MODE_SKIP);
        for (bad, msg) in [
            (
                vec![(R, "queue")],
                "SC13_CAR_STEP_TWO_RATE=\"queue\": two-rate stepping needs a split plan (SC13_CAR_STEP_MAX, or SC13_CAR_STEP_SPLIT of 2 or more)",
            ),
            (
                vec![(M, "0.0111"), (R, "queue,jam")],
                "SC13_CAR_STEP_TWO_RATE=\"queue,jam\": expected 0, 1 (= skip), none, or a comma-separated list of queue, flow, still",
            ),
            (
                vec![(M, "0.0111"), (R, "skip,queue")],
                "SC13_CAR_STEP_TWO_RATE=\"skip,queue\": expected 0, 1 (= skip), none, or a comma-separated list of queue, flow, still",
            ),
            (
                vec![(M, "0.0111"), (R, "queue,")],
                "SC13_CAR_STEP_TWO_RATE=\"queue,\": expected 0, 1 (= skip), none, or a comma-separated list of queue, flow, still",
            ),
            (
                vec![(M, "0.0111"), (R, "queue"), (HF, "0.5")],
                "SC13_CAR_STEP_TWO_RATE=\"queue\": two-rate classes are not valid with a horizon reference step (SC13_HORIZON_FACTOR or SC13_HORIZON_STEP); both redirect the pre-pass call 0x735ecc",
            ),
        ] {
            match env(&bad) {
                Err(e) => assert_eq!(e.to_string(), msg, "{bad:?}"),
                Ok(c) => panic!("{bad:?}: accepted {c:?}"),
            }
        }
    }

    /// §36.36: `none` and the parts setting: the defaults (unset = the old
    /// form, exactly the §36.33.7 mask), each token, the config text and
    /// every rejection (verbatim).
    #[test]
    fn env_car_step_two_rate_parts() {
        use crate::car_step::{CAR_STEP_MAX_ENV as M, CAR_STEP_SPLIT_ENV as SP};
        use crate::horizon::HORIZON_FACTOR_ENV as HF;
        use crate::two_rate::{
            CAR_STEP_TWO_RATE_ENV as R, CAR_STEP_TWO_RATE_PARTS_ENV as P, CLASS_FLOW, CLASS_QUEUE,
            CLASS_STILL, COARSE_BOXES, COARSE_LOTS, COARSE_PARTS, COARSE_PREPASS, MODE_NONE,
            PARTS_FORM,
        };
        assert_eq!(P, "SC13_CAR_STEP_TWO_RATE_PARTS");
        let env = |pairs: &[(&str, &str)]| {
            let pairs: Vec<(String, String)> = pairs
                .iter()
                .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
                .collect();
            session_config_from_env(move |k| {
                pairs.iter().find(|(n, _)| n == k).map(|(_, v)| v.clone())
            })
        };
        let q = CLASS_QUEUE;
        for (r, parts, want, text) in [
            // The old form: the mode word and the text of §36.33.7.
            ("queue", None, q, "max 0.0111 + two-rate fine queue"),
            (
                "queue,flow,still",
                None,
                q | CLASS_FLOW | CLASS_STILL,
                "max 0.0111 + two-rate fine queue,flow,still",
            ),
            // `none` alone: every link direction coarse, every part fine.
            (
                "none",
                None,
                MODE_NONE | PARTS_FORM,
                "max 0.0111 + two-rate fine none (parts fine boxes,prepass,lots)",
            ),
            (
                " NONE ",
                None,
                MODE_NONE | PARTS_FORM,
                "max 0.0111 + two-rate fine none (parts fine boxes,prepass,lots)",
            ),
            (
                "none",
                Some(""),
                MODE_NONE | PARTS_FORM | COARSE_PARTS,
                "max 0.0111 + two-rate fine none (parts fine none)",
            ),
            (
                "none",
                Some(" none "),
                MODE_NONE | PARTS_FORM | COARSE_PARTS,
                "max 0.0111 + two-rate fine none (parts fine none)",
            ),
            (
                "none",
                Some("boxes"),
                MODE_NONE | PARTS_FORM | COARSE_PREPASS | COARSE_LOTS,
                "max 0.0111 + two-rate fine none (parts fine boxes)",
            ),
            (
                "queue",
                Some(""),
                q | PARTS_FORM | COARSE_PARTS,
                "max 0.0111 + two-rate fine queue (parts fine none)",
            ),
            (
                "queue",
                Some("boxes"),
                q | PARTS_FORM | COARSE_PREPASS | COARSE_LOTS,
                "max 0.0111 + two-rate fine queue (parts fine boxes)",
            ),
            (
                "queue",
                Some("prepass"),
                q | PARTS_FORM | COARSE_BOXES | COARSE_LOTS,
                "max 0.0111 + two-rate fine queue (parts fine prepass)",
            ),
            (
                "queue,flow",
                Some(" Lots , BOXES "),
                q | CLASS_FLOW | PARTS_FORM | COARSE_PREPASS,
                "max 0.0111 + two-rate fine queue,flow (parts fine boxes,lots)",
            ),
            (
                "queue",
                Some("boxes,prepass,lots"),
                q | PARTS_FORM,
                "max 0.0111 + two-rate fine queue (parts fine boxes,prepass,lots)",
            ),
            (
                "queue",
                Some("lots,lots"),
                q | PARTS_FORM | COARSE_BOXES | COARSE_PREPASS,
                "max 0.0111 + two-rate fine queue (parts fine lots)",
            ),
        ] {
            let mut pairs = vec![(M, "0.0111"), (R, r)];
            if let Some(v) = parts {
                pairs.push((P, v));
            }
            let (_, c) = env(&pairs).unwrap_or_else(|e| panic!("{r} {parts:?}: {e}"));
            assert_eq!(c.car_step.two_rate, want, "{r} {parts:?}");
            assert_eq!(c.car_step.to_string(), text);
            assert!(!c.is_pure_vanilla());
        }
        let (_, c) = env(&[(SP, "3"), (R, "none"), (P, "lots")]).unwrap();
        assert_eq!(
            c.car_step.two_rate,
            MODE_NONE | PARTS_FORM | COARSE_BOXES | COARSE_PREPASS
        );
        let needs = "the parts setting needs a class list in SC13_CAR_STEP_TWO_RATE (queue, flow, still, or none)";
        let bad_parts = "expected none, or a comma-separated list of boxes, prepass, lots";
        let bad_mode =
            "expected 0, 1 (= skip), none, or a comma-separated list of queue, flow, still";
        for (bad, msg) in [
            (
                vec![(M, "0.0111"), (P, "boxes")],
                format!("SC13_CAR_STEP_TWO_RATE_PARTS=\"boxes\": {needs}"),
            ),
            (
                vec![(M, "0.0111"), (P, "")],
                format!("SC13_CAR_STEP_TWO_RATE_PARTS=\"\": {needs}"),
            ),
            (
                vec![(M, "0.0111"), (R, "1"), (P, "boxes")],
                format!("SC13_CAR_STEP_TWO_RATE_PARTS=\"boxes\": {needs}"),
            ),
            (
                vec![(M, "0.0111"), (R, "skip"), (P, "none")],
                format!("SC13_CAR_STEP_TWO_RATE_PARTS=\"none\": {needs}"),
            ),
            (
                vec![(M, "0.0111"), (R, "0"), (P, "boxes")],
                format!("SC13_CAR_STEP_TWO_RATE_PARTS=\"boxes\": {needs}"),
            ),
            // The value is checked first.
            (
                vec![(M, "0.0111"), (P, "jam")],
                format!("SC13_CAR_STEP_TWO_RATE_PARTS=\"jam\": {bad_parts}"),
            ),
            (
                vec![(M, "0.0111"), (R, "queue"), (P, "boxes,")],
                format!("SC13_CAR_STEP_TWO_RATE_PARTS=\"boxes,\": {bad_parts}"),
            ),
            (
                vec![(M, "0.0111"), (R, "queue"), (P, "boxes,,lots")],
                format!("SC13_CAR_STEP_TWO_RATE_PARTS=\"boxes,,lots\": {bad_parts}"),
            ),
            (
                vec![(M, "0.0111"), (R, "queue"), (P, "none,boxes")],
                format!("SC13_CAR_STEP_TWO_RATE_PARTS=\"none,boxes\": {bad_parts}"),
            ),
            (
                vec![(M, "0.0111"), (R, "queue"), (P, "queue")],
                format!("SC13_CAR_STEP_TWO_RATE_PARTS=\"queue\": {bad_parts}"),
            ),
            // `none` with a class, and the parts tokens in the class list.
            (
                vec![(M, "0.0111"), (R, "none,queue")],
                format!("SC13_CAR_STEP_TWO_RATE=\"none,queue\": {bad_mode}"),
            ),
            (
                vec![(M, "0.0111"), (R, "queue,boxes")],
                format!("SC13_CAR_STEP_TWO_RATE=\"queue,boxes\": {bad_mode}"),
            ),
            (
                vec![(M, "0.0111"), (R, "none,")],
                format!("SC13_CAR_STEP_TWO_RATE=\"none,\": {bad_mode}"),
            ),
            // The rules of the class lists hold for `none`.
            (
                vec![(R, "none"), (P, "")],
                "SC13_CAR_STEP_TWO_RATE=\"none\": two-rate stepping needs a split plan (SC13_CAR_STEP_MAX, or SC13_CAR_STEP_SPLIT of 2 or more)".to_string(),
            ),
            (
                vec![(M, "0.0111"), (R, "none"), (HF, "0.5")],
                "SC13_CAR_STEP_TWO_RATE=\"none\": two-rate classes are not valid with a horizon reference step (SC13_HORIZON_FACTOR or SC13_HORIZON_STEP); both redirect the pre-pass call 0x735ecc".to_string(),
            ),
        ] {
            match env(&bad) {
                Err(e) => assert_eq!(e.to_string(), msg, "{bad:?}"),
                Ok(c) => panic!("{bad:?}: accepted {c:?}"),
            }
        }
    }

    /// §36.39: the pre-pass setting and the flow share: the defaults
    /// (unset = today's mode word, bit for bit), each value, the config
    /// text and every rejection (verbatim).
    #[test]
    fn env_car_step_sleep() {
        use crate::car_sleep::{
            CAR_STEP_SLEEP_ENV as S, SLEEP_A, SLEEP_C, SLEEP_PRE, SLEEP_VERIFY,
        };
        use crate::car_step::{
            CAR_STEP_FLOOR_FPS_ENV as FL, CAR_STEP_MAX_ENV as M, CAR_STEP_SHARE_ENV as SH,
            CAR_STEP_SPLIT_ENV as SP,
        };
        use crate::head_release::HEAD_RELEASE_ENV as HR;
        use crate::horizon::HORIZON_FACTOR_ENV as HF;
        use crate::leader_credit::LEADER_CREDIT_ENV as LC;
        use crate::step_fix::STEP_FIX_ENV as FIX;
        use crate::substep_probe::{CAR_STEP_FROZEN_COUNT_ENV as FZ, CAR_STEP_PART_TIME_ENV as PT};
        use crate::two_rate::CAR_STEP_TWO_RATE_ENV as R;
        assert_eq!(S, "SC13_CAR_STEP_SLEEP");
        let env = |pairs: &[(&str, &str)]| {
            let pairs: Vec<(String, String)> = pairs
                .iter()
                .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
                .collect();
            session_config_from_env(move |k| {
                pairs.iter().find(|(n, _)| n == k).map(|(_, v)| v.clone())
            })
        };
        // Unset and `off`: nothing, the text unchanged.
        for pairs in [vec![(M, "0.0111")], vec![(M, "0.0111"), (S, " Off ")]] {
            let (_, c) = env(&pairs).unwrap();
            assert_eq!(c.car_step.sleep, 0);
            assert_eq!(c.car_step.to_string(), "max 0.0111");
        }
        // `off` needs nothing.
        let (_, c) = env(&[(S, "off")]).unwrap();
        assert_eq!(c.car_step.sleep, 0);
        assert_eq!(c, env(&[]).unwrap().1);
        for (v, want, name) in [
            ("verify", SLEEP_VERIFY, "verify"),
            ("c", SLEEP_C, "c"),
            (" C , A ", SLEEP_C | SLEEP_A, "c,a"),
            ("c,a,prepass", SLEEP_C | SLEEP_A | SLEEP_PRE, "c,a,prepass"),
        ] {
            if want & !crate::car_sleep::STAGES != 0 {
                // A later stage: refused as a value.
                assert!(env(&[(M, "0.0111"), (S, v)]).is_err());
                continue;
            }
            let (_, c) = env(&[(M, "0.0111"), (S, v)]).unwrap();
            assert_eq!(c.car_step.sleep, want, "{v}");
            assert_eq!(c.car_step.to_string(), format!("max 0.0111 + sleep {name}"));
            assert!(!c.is_pure_vanilla());
            // With the budget (share, floor), the step fix levels, the
            // probe / count modes and the memos.
            for extra in [
                vec![(SH, "0.3")],
                vec![(FL, "60")],
                vec![(LC, "probe")],
                vec![(HR, "count")],
                vec![(crate::crossing::CROSSING_COUNT_ENV, "1")],
                vec![(crate::fast_step::FAST_AGENT_LOOKUP_ENV, "on")],
                vec![(crate::substep_skip::CAR_STEP_CULL_COUNT_ENV, "1")],
                vec![(crate::car_pad::CAR_STEP_PAD_ENV, "2")],
            ] {
                let mut p = vec![(M, "0.0111"), (S, v)];
                p.extend(extra.iter().copied());
                let (_, c) = env(&p).unwrap_or_else(|e| panic!("{v} {extra:?}: {e}"));
                assert_eq!(c.car_step.sleep, want);
            }
            // The step-fix levels turn the credit on: accepted with an
            // explicit probe credit, refused otherwise (below).
            for fix in ["fixed", "budget"] {
                let (_, c) = env(&[(FIX, fix), (LC, "probe"), (S, v)])
                    .unwrap_or_else(|e| panic!("{fix}: {e}"));
                assert_eq!(c.car_step.sleep, want);
                let e = env(&[(FIX, fix), (S, v)]).expect_err(fix).to_string();
                assert!(
                    e.ends_with(&format!(
                        "(SC13_LEADER_CREDIT=1 set by SC13_STEP_FIX={fix})"
                    )),
                    "{e}"
                );
            }
        }
        // Rejections, verbatim.
        for (pairs, msg) in [
            (
                vec![(M, "0.0111"), (S, "c,x")],
                "SC13_CAR_STEP_SLEEP=\"c,x\": expected off, verify, c, c,a, or c,a,prepass",
            ),
            (
                vec![(M, "0.0111"), (S, "a")],
                "SC13_CAR_STEP_SLEEP=\"a\": expected off, verify, c, c,a, or c,a,prepass",
            ),
            (
                vec![(S, "x")],
                "SC13_CAR_STEP_SLEEP=\"x\": expected off, verify, c, c,a, or c,a,prepass",
            ),
            (
                vec![(S, "c")],
                "SC13_CAR_STEP_SLEEP=\"c\": the sleep needs SC13_CAR_STEP_MAX (a fixed fine car step)",
            ),
            (
                vec![(SP, "4"), (S, "verify")],
                "SC13_CAR_STEP_SLEEP=\"verify\": the sleep needs SC13_CAR_STEP_MAX (a fixed fine car step)",
            ),
            (
                vec![(M, "0.0111"), (R, "1"), (S, "c")],
                "SC13_CAR_STEP_SLEEP=\"c\": not valid with SC13_CAR_STEP_TWO_RATE (both put their own stubs at the integrator #12, car-following and the pre-pass)",
            ),
            (
                vec![(M, "0.0111"), (R, "queue"), (S, "verify")],
                "SC13_CAR_STEP_SLEEP=\"verify\": not valid with SC13_CAR_STEP_TWO_RATE (both put their own stubs at the integrator #12, car-following and the pre-pass)",
            ),
            (
                vec![(M, "0.0111"), (PT, "1"), (S, "c,a")],
                "SC13_CAR_STEP_SLEEP=\"c,a\": not valid with SC13_CAR_STEP_PART_TIME (both put their own stubs at the integrator #12)",
            ),
            (
                vec![(M, "0.0111"), (FZ, "1"), (S, "c")],
                "SC13_CAR_STEP_SLEEP=\"c\": not valid with SC13_CAR_STEP_FROZEN_COUNT (both put their own stubs at the integrator #12)",
            ),
            (
                vec![(M, "0.0111"), (LC, "0.5"), (S, "c")],
                "SC13_CAR_STEP_SLEEP=\"c\": not valid with SC13_LEADER_CREDIT above 0 (the credited leader position would have to join the slot compare W2; SPEC_SKIP 6)",
            ),
            (
                vec![(FIX, "credit"), (M, "0.0111"), (S, "verify")],
                "SC13_CAR_STEP_SLEEP=\"verify\": not valid with SC13_LEADER_CREDIT above 0 (the credited leader position would have to join the slot compare W2; SPEC_SKIP 6) (SC13_LEADER_CREDIT=1 set by SC13_STEP_FIX=credit)",
            ),
            (
                vec![(M, "0.0111"), (HR, "signal"), (S, "c")],
                "SC13_CAR_STEP_SLEEP=\"c\": not valid with SC13_HEAD_RELEASE=signal (it writes the agent's flags from the pre-pass stop-line walk; count is accepted)",
            ),
            (
                vec![(M, "0.0111"), (HR, "1"), (S, "c")],
                "SC13_CAR_STEP_SLEEP=\"c\": not valid with SC13_HEAD_RELEASE=signal+merge (it writes the agent's flags from the pre-pass stop-line walk; count is accepted)",
            ),
            (
                vec![(M, "0.0111"), (HF, "0.5"), (S, "c,a,prepass")],
                "SC13_CAR_STEP_SLEEP=\"c,a,prepass\": not valid with the horizon settings (SC13_HORIZON_FACTOR, SC13_HORIZON_STEP and the group sampler redirect the pre-pass calls 0x735ecc / 0x73602b and car-following's 0x735be5)",
            ),
        ] {
            let v = pairs.iter().find(|(k, _)| *k == S).map_or("", |(_, v)| *v);
            if crate::car_sleep::parse_mode(v).is_none() && !msg.contains(": expected off,") {
                // A later stage: refused as a value first.
                continue;
            }
            let e = env(&pairs).expect_err(msg);
            assert_eq!(e.to_string(), msg);
        }
    }

    #[test]
    fn env_car_step_two_rate_prepass_and_flow_min() {
        use crate::car_step::{CAR_STEP_MAX_ENV as M, CAR_STEP_SPLIT_ENV as SP};
        use crate::horizon::HORIZON_FACTOR_ENV as HF;
        use crate::two_rate::{
            CAR_STEP_TWO_RATE_ENV as R, CAR_STEP_TWO_RATE_FLOW_MIN_ENV as F,
            CAR_STEP_TWO_RATE_PARTS_ENV as P, CAR_STEP_TWO_RATE_PREPASS_ENV as PP, CLASS_FLOW,
            CLASS_QUEUE, COARSE_BOXES, COARSE_LOTS, MODE_NONE, PARTS_FORM, PREPASS_LANES,
            PREPASS_WALK,
        };
        assert_eq!(PP, "SC13_CAR_STEP_TWO_RATE_PREPASS");
        assert_eq!(F, "SC13_CAR_STEP_TWO_RATE_FLOW_MIN");
        let env = |pairs: &[(&str, &str)]| {
            let pairs: Vec<(String, String)> = pairs
                .iter()
                .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
                .collect();
            session_config_from_env(move |k| {
                pairs.iter().find(|(n, _)| n == k).map(|(_, v)| v.clone())
            })
        };
        let q = CLASS_QUEUE;
        // Unset: exactly the earlier mode word, threshold 0, text.
        let (_, c) = env(&[(M, "0.0111"), (R, "queue")]).unwrap();
        assert_eq!((c.car_step.two_rate, c.car_step.two_rate_flow_min), (q, 0));
        assert_eq!(c.car_step.to_string(), "max 0.0111 + two-rate fine queue");
        for (pairs, want, flow, text) in [
            (
                vec![(R, "queue"), (PP, "all")],
                q,
                0,
                "max 0.0111 + two-rate fine queue",
            ),
            (
                vec![(R, "queue"), (PP, " Walk ")],
                q | PREPASS_WALK,
                0,
                "max 0.0111 + two-rate fine queue (pre-pass walk)",
            ),
            (
                vec![(R, "flow"), (PP, "walk, lanes")],
                CLASS_FLOW | PREPASS_WALK | PREPASS_LANES,
                0,
                "max 0.0111 + two-rate fine flow (pre-pass walk,lanes)",
            ),
            (
                vec![(R, "queue"), (PP, "LANES,walk,walk")],
                q | PREPASS_WALK | PREPASS_LANES,
                0,
                "max 0.0111 + two-rate fine queue (pre-pass walk,lanes)",
            ),
            (
                vec![(R, "none"), (PP, "walk")],
                MODE_NONE | PARTS_FORM | PREPASS_WALK,
                0,
                "max 0.0111 + two-rate fine none (parts fine boxes,prepass,lots) (pre-pass walk)",
            ),
            // The parts with the pre-pass fine.
            (
                vec![(R, "queue"), (P, "prepass"), (PP, "walk,lanes")],
                q | PARTS_FORM | COARSE_BOXES | COARSE_LOTS | PREPASS_WALK | PREPASS_LANES,
                0,
                "max 0.0111 + two-rate fine queue (parts fine prepass) (pre-pass walk,lanes)",
            ),
            // `all` with the pre-pass coarse is the default: accepted.
            (
                vec![(R, "queue"), (P, "boxes"), (PP, "all")],
                q | PARTS_FORM | crate::two_rate::COARSE_PREPASS | COARSE_LOTS,
                0,
                "max 0.0111 + two-rate fine queue (parts fine boxes)",
            ),
            (
                vec![(R, "flow"), (F, "0.5")],
                CLASS_FLOW,
                5_000,
                "max 0.0111 + two-rate fine flow (flow min 0.5000)",
            ),
            (
                vec![(R, "flow"), (F, " .05 ")],
                CLASS_FLOW,
                500,
                "max 0.0111 + two-rate fine flow (flow min 0.0500)",
            ),
            (
                vec![(R, "queue,flow"), (F, "1"), (PP, "walk")],
                q | CLASS_FLOW | PREPASS_WALK,
                10_000,
                "max 0.0111 + two-rate fine queue,flow (pre-pass walk) (flow min 1.0000)",
            ),
            (
                vec![(R, "flow"), (F, "0.3333")],
                CLASS_FLOW,
                3_333,
                "max 0.0111 + two-rate fine flow (flow min 0.3333)",
            ),
        ] {
            let mut all = vec![(M, "0.0111")];
            all.extend(pairs.iter().copied());
            let (_, c) = env(&all).unwrap_or_else(|e| panic!("{pairs:?}: {e}"));
            assert_eq!(c.car_step.two_rate, want, "{pairs:?}");
            assert_eq!(c.car_step.two_rate_flow_min, flow, "{pairs:?}");
            assert_eq!(c.car_step.to_string(), text);
            assert!(!c.is_pure_vanilla());
        }
        let (_, c) = env(&[(SP, "3"), (R, "still"), (PP, "walk")]).unwrap();
        assert_eq!(
            c.car_step.two_rate,
            crate::two_rate::CLASS_STILL | PREPASS_WALK
        );
        let needs_pp = "the pre-pass setting needs a class list in SC13_CAR_STEP_TWO_RATE (queue, flow, still, or none)";
        let needs_f = "the flow share needs a class list in SC13_CAR_STEP_TWO_RATE (queue, flow, still, or none)";
        let bad_pp = "expected all, walk, or walk,lanes";
        let bad_f = "expected a share in [0.05, 1.0] with at most 4 decimals";
        let coarse = "not valid with SC13_CAR_STEP_TWO_RATE_PARTS without prepass (the pre-pass work of coarse cars is already once per frame there)";
        for (bad, msg) in [
            (
                vec![(M, "0.0111"), (PP, "walk")],
                format!("SC13_CAR_STEP_TWO_RATE_PREPASS=\"walk\": {needs_pp}"),
            ),
            (
                vec![(M, "0.0111"), (PP, "all")],
                format!("SC13_CAR_STEP_TWO_RATE_PREPASS=\"all\": {needs_pp}"),
            ),
            (
                vec![(M, "0.0111"), (R, "1"), (PP, "walk")],
                format!("SC13_CAR_STEP_TWO_RATE_PREPASS=\"walk\": {needs_pp}"),
            ),
            (
                vec![(M, "0.0111"), (R, "0"), (PP, "walk,lanes")],
                format!("SC13_CAR_STEP_TWO_RATE_PREPASS=\"walk,lanes\": {needs_pp}"),
            ),
            (
                vec![(M, "0.0111"), (F, "0.5")],
                format!("SC13_CAR_STEP_TWO_RATE_FLOW_MIN=\"0.5\": {needs_f}"),
            ),
            (
                vec![(M, "0.0111"), (R, "skip"), (F, "0.5")],
                format!("SC13_CAR_STEP_TWO_RATE_FLOW_MIN=\"0.5\": {needs_f}"),
            ),
            // The value is checked first.
            (
                vec![(M, "0.0111"), (PP, "lanes")],
                format!("SC13_CAR_STEP_TWO_RATE_PREPASS=\"lanes\": {bad_pp}"),
            ),
            (
                vec![(M, "0.0111"), (R, "queue"), (PP, "class")],
                format!("SC13_CAR_STEP_TWO_RATE_PREPASS=\"class\": {bad_pp}"),
            ),
            (
                vec![(M, "0.0111"), (R, "queue"), (PP, "walk,")],
                format!("SC13_CAR_STEP_TWO_RATE_PREPASS=\"walk,\": {bad_pp}"),
            ),
            (
                vec![(M, "0.0111"), (R, "queue"), (PP, "all,walk")],
                format!("SC13_CAR_STEP_TWO_RATE_PREPASS=\"all,walk\": {bad_pp}"),
            ),
            (
                vec![(M, "0.0111"), (R, "queue"), (PP, "")],
                format!("SC13_CAR_STEP_TWO_RATE_PREPASS=\"\": {bad_pp}"),
            ),
            (
                vec![(M, "0.0111"), (F, "2")],
                format!("SC13_CAR_STEP_TWO_RATE_FLOW_MIN=\"2\": {bad_f}"),
            ),
            (
                vec![(M, "0.0111"), (R, "flow"), (F, "0.04")],
                format!("SC13_CAR_STEP_TWO_RATE_FLOW_MIN=\"0.04\": {bad_f}"),
            ),
            (
                vec![(M, "0.0111"), (R, "flow"), (F, "1.0001")],
                format!("SC13_CAR_STEP_TWO_RATE_FLOW_MIN=\"1.0001\": {bad_f}"),
            ),
            (
                vec![(M, "0.0111"), (R, "flow"), (F, "0.12345")],
                format!("SC13_CAR_STEP_TWO_RATE_FLOW_MIN=\"0.12345\": {bad_f}"),
            ),
            (
                vec![(M, "0.0111"), (R, "flow"), (F, "-0.5")],
                format!("SC13_CAR_STEP_TWO_RATE_FLOW_MIN=\"-0.5\": {bad_f}"),
            ),
            (
                vec![(M, "0.0111"), (R, "flow"), (F, "5e-1")],
                format!("SC13_CAR_STEP_TWO_RATE_FLOW_MIN=\"5e-1\": {bad_f}"),
            ),
            (
                vec![(M, "0.0111"), (R, "flow"), (F, ".")],
                format!("SC13_CAR_STEP_TWO_RATE_FLOW_MIN=\".\": {bad_f}"),
            ),
            (
                vec![(M, "0.0111"), (R, "flow"), (F, "NaN")],
                format!("SC13_CAR_STEP_TWO_RATE_FLOW_MIN=\"NaN\": {bad_f}"),
            ),
            // The pre-pass on the coarse step already: `walk` refused.
            (
                vec![(M, "0.0111"), (R, "queue"), (P, "boxes"), (PP, "walk")],
                format!("SC13_CAR_STEP_TWO_RATE_PREPASS=\"walk\": {coarse}"),
            ),
            (
                vec![(M, "0.0111"), (R, "none"), (P, "none"), (PP, "walk,lanes")],
                format!("SC13_CAR_STEP_TWO_RATE_PREPASS=\"walk,lanes\": {coarse}"),
            ),
            // The rules of the class lists still hold: the walk site's
            // only other owner (the horizon `stopline` reader) needs a
            // reference step, which classes refuse.
            (
                vec![(M, "0.0111"), (R, "queue"), (PP, "walk"), (HF, "0.5")],
                "SC13_CAR_STEP_TWO_RATE=\"queue\": two-rate classes are not valid with a horizon reference step (SC13_HORIZON_FACTOR or SC13_HORIZON_STEP); both redirect the pre-pass call 0x735ecc".to_string(),
            ),
            (
                vec![(R, "queue"), (PP, "walk")],
                "SC13_CAR_STEP_TWO_RATE=\"queue\": two-rate stepping needs a split plan (SC13_CAR_STEP_MAX, or SC13_CAR_STEP_SPLIT of 2 or more)".to_string(),
            ),
        ] {
            match env(&bad) {
                Err(e) => assert_eq!(e.to_string(), msg, "{bad:?}"),
                Ok(c) => panic!("{bad:?}: accepted {c:?}"),
            }
        }
    }

    /// §36.19: the memo settings on any preset, independent of every
    /// other setting; `verify` keeps a vanilla session pure, `on` does not;
    /// any other value rejects the whole environment.
    #[test]
    fn env_fast_step_memos() {
        use crate::car_step::CAR_STEP_MAX_ENV;
        use crate::fast_step::{FAST_AGENT_LOOKUP_ENV as A, FAST_CURVE_TABLE_ENV as C, FastMode};
        let env = |pairs: &[(&str, &str)]| {
            let pairs: Vec<(String, String)> = pairs
                .iter()
                .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
                .collect();
            session_config_from_env(move |k| {
                pairs.iter().find(|(n, _)| n == k).map(|(_, v)| v.clone())
            })
        };
        let (_, c) = env(&[(PRESET_ENV, "vanilla")]).unwrap();
        assert!(!c.fast.requested() && c.is_pure_vanilla());
        let (_, c) = env(&[(PRESET_ENV, "vanilla"), (A, "verify"), (C, "verify")]).unwrap();
        assert_eq!(
            (c.fast.agent, c.fast.curve),
            (FastMode::Verify, FastMode::Verify)
        );
        assert!(c.is_pure_vanilla(), "verify returns the original's result");
        let (_, c) = env(&[(PRESET_ENV, "vanilla"), (A, "on")]).unwrap();
        assert!(!c.is_pure_vanilla(), "on answers from the memo");
        let (_, c) = env(&[(PRESET_ENV, "vanilla"), (C, "off")]).unwrap();
        assert!(!c.fast.requested() && c.is_pure_vanilla());
        let (_, c) = env(&[(A, "on"), (C, "verify"), (CAR_STEP_MAX_ENV, "0.0166")]).unwrap();
        assert_eq!(
            (c.fast.agent, c.fast.curve),
            (FastMode::On, FastMode::Verify)
        );
        assert!(c.car_step.requested(), "independent of the car step");
        for bad in [(A, "1"), (C, "yes"), (A, ""), (C, "verify,on")] {
            let e = env(&[(PRESET_ENV, "vanilla"), bad]).unwrap_err();
            assert!(matches!(e, EnvConfigError::BadFastStep(_)), "{bad:?}");
            assert!(e.to_string().contains("expected verify or on"));
        }
        // §36.22: the curve index, only with the curve memo.
        use crate::fast_step::{CurveIndex, FAST_CURVE_INDEX_ENV as I};
        let (_, c) = env(&[(PRESET_ENV, "vanilla"), (C, "verify")]).unwrap();
        assert_eq!(c.fast.curve_index, CurveIndex::ContentBig, "§36.24 default");
        let (_, c) = env(&[(PRESET_ENV, "vanilla"), (C, "verify"), (I, "dest")]).unwrap();
        assert_eq!(c.fast.curve_index, CurveIndex::Dest);
        let (_, c) = env(&[(PRESET_ENV, "vanilla"), (C, "verify"), (I, "content")]).unwrap();
        assert_eq!(c.fast.curve_index, CurveIndex::Content);
        assert!(c.is_pure_vanilla(), "the index does not change verify");
        for bad in [
            vec![(I, "dest")],
            vec![(A, "on"), (I, "content")],
            vec![(C, "on"), (I, "x")],
        ] {
            let e = env(&bad).unwrap_err();
            assert!(matches!(e, EnvConfigError::BadFastStep(_)), "{bad:?}");
            assert!(e.to_string().starts_with("SC13_FAST_CURVE_INDEX="), "{e}");
        }
    }

    #[test]
    fn env_leader_credit_probe_is_vanilla_and_a_strength_is_not() {
        use crate::leader_credit::{
            CreditMode, GUARD_DEFAULT, LEADER_CREDIT_ENV as L, LEADER_CREDIT_GUARD_ENV as G,
            LEADER_CREDIT_MODE_ENV as M, LEADER_CREDIT_VALUE_ENV as V,
        };
        let env = |pairs: &[(&str, &str)]| {
            let pairs: Vec<(String, String)> = pairs
                .iter()
                .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
                .collect();
            session_config_from_env(move |k| {
                pairs.iter().find(|(n, _)| n == k).map(|(_, v)| v.clone())
            })
        };
        let (_, c) = env(&[(PRESET_ENV, "vanilla")]).unwrap();
        assert!(!c.leader.requested && c.is_pure_vanilla());
        let (_, c) = env(&[(PRESET_ENV, "vanilla"), (L, "probe")]).unwrap();
        assert!(
            c.leader.requested && c.is_pure_vanilla(),
            "probe only counts"
        );
        assert_eq!(
            (c.leader.c, c.leader.mode, c.leader.value, c.leader.guard),
            (0.0, CreditMode::Next, true, GUARD_DEFAULT)
        );
        let (_, c) = env(&[
            (PRESET_ENV, "vanilla"),
            (L, "0.5"),
            (M, "floor"),
            (V, "0"),
            (G, "0x1f"),
        ])
        .unwrap();
        assert!(!c.is_pure_vanilla(), "a strength changes the game");
        assert_eq!(
            (c.leader.c, c.leader.mode, c.leader.value, c.leader.guard),
            (0.5, CreditMode::Floor, false, 0x1f)
        );
        let (_, c) = env(&[(L, "1"), (crate::car_step::CAR_STEP_SPLIT_ENV, "2")]).unwrap();
        assert!(c.leader.requested && c.car_step.requested(), "independent");
        for bad in [
            &[(L, "0")][..],
            &[(L, "2")],
            &[(L, "probe"), (M, "x")],
            &[(M, "next")],
            &[(G, "1")],
            &[(V, "1")],
        ] {
            let mut v = vec![(PRESET_ENV, "vanilla")];
            v.extend_from_slice(bad);
            let e = env(&v).unwrap_err();
            assert!(matches!(e, EnvConfigError::BadLeaderCredit(_)), "{bad:?}");
            assert!(e.to_string().contains("SC13_LEADER_CREDIT"), "{e}");
        }
        // §36.30: the verify mode counts only (probe stays vanilla); the
        // credit's alternation needs a strength and SC13_ALT_BLOCK_MIN.
        use crate::alt_block::ALT_BLOCK_MIN_ENV as B;
        use crate::leader_credit::{LEADER_CREDIT_ALT_ENV as A, LEADER_CREDIT_VERIFY_ENV as Y};
        let (_, c) = env(&[(PRESET_ENV, "vanilla"), (L, "probe"), (Y, "1")]).unwrap();
        assert!(c.leader.verify && c.is_pure_vanilla(), "verify only counts");
        let (_, c) = env(&[(L, "1"), (B, "30"), (A, "0")]).unwrap();
        assert!(!c.leader.alt && c.alt.requested());
        for bad in [
            &[(Y, "1")][..],
            &[(L, "1"), (Y, "0")],
            &[(L, "1"), (A, "0")],
            &[(L, "probe"), (B, "30"), (A, "0")],
            &[(L, "1"), (B, "30"), (A, "x")],
        ] {
            let e = env(bad).unwrap_err();
            assert!(matches!(e, EnvConfigError::BadLeaderCredit(_)), "{bad:?}");
        }
    }

    #[test]
    fn env_alt_block_on_any_preset_with_every_setting() {
        use crate::alt_block::{ALT_BLOCK_MIN_ENV as B, ALT_PHASE_ENV as P, AltConfig};
        let env = |pairs: &[(&str, &str)]| {
            let pairs: Vec<(String, String)> = pairs
                .iter()
                .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
                .collect();
            session_config_from_env(move |k| {
                pairs.iter().find(|(n, _)| n == k).map(|(_, v)| v.clone())
            })
        };
        let (_, c) = env(&[(PRESET_ENV, "vanilla")]).unwrap();
        assert_eq!(c.alt, AltConfig::OFF);
        assert_eq!(SessionConfig::default().alt, AltConfig::OFF);
        // Alone (an A/A check): the session stays vanilla.
        let (_, c) = env(&[(PRESET_ENV, "vanilla"), (B, "30")]).unwrap();
        assert_eq!((c.alt.block, c.alt.phase), (Some(30), 1));
        assert!(c.is_pure_vanilla());
        // With a car step split, the horizon, the leader credit, on v4.
        let (_, c) = env(&[
            (B, "5"),
            (P, "0"),
            ("SC13_CAR_STEP_SPLIT", "2"),
            ("SC13_HORIZON_FACTOR", "0.5"),
            ("SC13_LEADER_CREDIT", "1"),
            ("SC13_GROUP_SPEED", "1"),
        ])
        .unwrap();
        assert_eq!((c.alt.block, c.alt.phase), (Some(5), 0));
        assert!(c.car_step.splits() && c.horizon.requested && c.leader.requested);
        for bad in [
            &[(B, "4")][..],
            &[(B, "121")],
            &[(B, "x")],
            &[(B, "30"), (P, "2")],
            &[(P, "1")],
        ] {
            let e = env(bad).unwrap_err();
            assert!(matches!(e, EnvConfigError::BadAlt(_)), "{e}");
        }
    }

    /// §36.34: the pad: `1` and unset are the session without it; 2..=64
    /// with any car step mode and the listed settings, never pure vanilla
    /// (alone with the timing-only split either); rejected without a mode,
    /// with extra sub-steps and for other values (verbatim messages).
    #[test]
    fn env_car_step_pad() {
        use crate::car_pad::CAR_STEP_PAD_ENV as D;
        use crate::car_step::{
            CAR_STEP_EXTRA_ENV as X, CAR_STEP_MAX_ENV as M, CAR_STEP_SHARE_ENV as S,
            CAR_STEP_SPLIT_ENV as SP,
        };
        let env = |pairs: &[(&str, &str)]| {
            let pairs: Vec<(String, String)> = pairs
                .iter()
                .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
                .collect();
            session_config_from_env(move |k| {
                pairs.iter().find(|(n, _)| n == k).map(|(_, v)| v.clone())
            })
        };
        let (_, base) = env(&[(PRESET_ENV, "vanilla"), (SP, "1")]).unwrap();
        assert!(base.is_pure_vanilla() && !base.car_step.padded());
        for d in ["1", " 1 "] {
            let (_, c) = env(&[(PRESET_ENV, "vanilla"), (SP, "1"), (D, d)]).unwrap();
            assert_eq!(c, base, "{d:?} = off");
        }
        // `1` needs nothing.
        let (_, c) = env(&[(PRESET_ENV, "vanilla"), (D, "1")]).unwrap();
        assert!(!c.car_step.requested() && c.is_pure_vanilla());
        let (_, c) = env(&[(PRESET_ENV, "vanilla"), (SP, "1"), (D, "3")]).unwrap();
        assert_eq!(c.car_step.pad, 3);
        assert!(!c.is_pure_vanilla(), "the frame is longer");
        assert_eq!(c.car_step.to_string(), "split 1 (timing only) + pad 3");
        for ok in [
            vec![(M, "0.0125"), (D, "2")],
            vec![(M, "0.0125"), (S, "0.25"), (D, "64")],
            vec![(SP, "4"), (D, "8")],
            vec![
                (M, "0.0125"),
                (crate::two_rate::CAR_STEP_TWO_RATE_ENV, "queue"),
                (D, "3"),
            ],
            vec![
                (SP, "1"),
                (crate::substep_probe::CAR_STEP_PART_TIME_ENV, "1"),
                (crate::substep_probe::CAR_STEP_FROZEN_COUNT_ENV, "1"),
                (crate::substep_skip::CAR_STEP_CULL_COUNT_ENV, "1"),
                (crate::frame_cap::FRAME_CAP_FPS_ENV, "30"),
                (crate::crossing::CROSSING_COUNT_ENV, "1"),
                (crate::crossing::headway::CROSSING_HEADWAY_ENV, "1"),
                (crate::leader_credit::LEADER_CREDIT_ENV, "1"),
                (D, "4"),
            ],
            vec![(crate::step_fix::STEP_FIX_ENV, "fixed"), (D, "3")],
            vec![(crate::step_fix::STEP_FIX_ENV, "budget"), (D, " 3 ")],
        ] {
            let (_, c) = env(&ok).unwrap_or_else(|e| panic!("{ok:?}: {e}"));
            assert!(c.car_step.padded() && !c.is_pure_vanilla(), "{ok:?}");
        }
        for (bad, msg) in [
            (
                vec![(D, "3")],
                "SC13_CAR_STEP_PAD=\"3\": the pad needs the car step hook (SC13_CAR_STEP_SPLIT or SC13_CAR_STEP_MAX; SC13_CAR_STEP_SPLIT=1 for the regular run)",
            ),
            (
                vec![(X, "2"), (D, "3")],
                "SC13_CAR_STEP_PAD=\"3\": not valid with SC13_CAR_STEP_EXTRA; the pad goes with SC13_CAR_STEP_SPLIT or SC13_CAR_STEP_MAX",
            ),
            (
                vec![(SP, "1"), (D, "0")],
                "SC13_CAR_STEP_PAD=\"0\": expected an integer in [1, 64] (1 = off)",
            ),
            (
                vec![(SP, "1"), (D, "65")],
                "SC13_CAR_STEP_PAD=\"65\": expected an integer in [1, 64] (1 = off)",
            ),
            (
                vec![(SP, "1"), (D, "2.5")],
                "SC13_CAR_STEP_PAD=\"2.5\": expected an integer in [1, 64] (1 = off)",
            ),
            (
                vec![(SP, "1"), (D, "")],
                "SC13_CAR_STEP_PAD=\"\": expected an integer in [1, 64] (1 = off)",
            ),
        ] {
            match env(&bad) {
                Err(EnvConfigError::BadCarStep(e)) => assert_eq!(e.to_string(), msg, "{bad:?}"),
                other => panic!("{bad:?}: {other:?}"),
            }
        }
    }

    /// §36.34: the crossing headway: off by default (unset and `0` are
    /// the session without it), valid with the counter and any car step
    /// mode, pure vanilla kept; rejected without the counter, without a
    /// car step mode and for other values (verbatim messages).
    #[test]
    fn env_crossing_headway() {
        use crate::car_step::{
            CAR_STEP_EXTRA_ENV as X, CAR_STEP_MAX_ENV as M, CAR_STEP_SHARE_ENV as S,
            CAR_STEP_SPLIT_ENV as SP,
        };
        use crate::crossing::CROSSING_COUNT_ENV as C;
        use crate::crossing::headway::CROSSING_HEADWAY_ENV as H;
        let env = |pairs: &[(&str, &str)]| {
            let pairs: Vec<(String, String)> = pairs
                .iter()
                .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
                .collect();
            session_config_from_env(move |k| {
                pairs.iter().find(|(n, _)| n == k).map(|(_, v)| v.clone())
            })
        };
        let (_, base) = env(&[(PRESET_ENV, "vanilla"), (C, "1"), (SP, "1")]).unwrap();
        assert!(base.crossing.requested && !base.crossing.headway);
        for h in ["0", " 0 "] {
            let (_, c) = env(&[(PRESET_ENV, "vanilla"), (C, "1"), (SP, "1"), (H, h)]).unwrap();
            assert_eq!(c, base, "{h:?} = unset");
        }
        // `0` needs nothing.
        let (_, c) = env(&[(PRESET_ENV, "vanilla"), (H, "0")]).unwrap();
        assert!(!c.crossing.requested && !c.crossing.headway);
        let (_, c) = env(&[(PRESET_ENV, "vanilla"), (C, "1"), (SP, "1"), (H, "1")]).unwrap();
        assert!(c.crossing.headway);
        assert!(c.is_pure_vanilla(), "the headway only counts");
        for ok in [
            vec![(C, "1"), (M, "0.0125"), (H, " 1 ")],
            vec![(C, "1"), (M, "0.0125"), (S, "0.25"), (H, "1")],
            vec![(C, "1"), (SP, "4"), (H, "1")],
            vec![(C, "1"), (X, "2"), (H, "1")],
            vec![
                (C, "1"),
                (M, "0.0125"),
                (crate::two_rate::CAR_STEP_TWO_RATE_ENV, "queue"),
                (H, "1"),
            ],
            vec![
                (C, "1"),
                (SP, "1"),
                (crate::substep_probe::CAR_STEP_PART_TIME_ENV, "1"),
                (crate::substep_probe::CAR_STEP_FROZEN_COUNT_ENV, "1"),
                (crate::frame_cap::FRAME_CAP_FPS_ENV, "30"),
                (crate::leader_credit::LEADER_CREDIT_ENV, "probe"),
                (H, "1"),
            ],
            vec![(C, "1"), (crate::step_fix::STEP_FIX_ENV, "fixed"), (H, "1")],
            vec![
                (C, "1"),
                (crate::step_fix::STEP_FIX_ENV, "budget"),
                (H, "1"),
            ],
        ] {
            let (_, c) = env(&ok).unwrap_or_else(|e| panic!("{ok:?}: {e}"));
            assert!(c.crossing.requested && c.crossing.headway, "{ok:?}");
        }
        for (bad, msg) in [
            (
                vec![(H, "1"), (SP, "1")],
                "SC13_CROSSING_HEADWAY=\"1\": the headway needs the crossing counter; set SC13_CROSSING_COUNT=1",
            ),
            (
                vec![(C, "0"), (M, "0.0125"), (H, "1")],
                "SC13_CROSSING_HEADWAY=\"1\": the headway needs the crossing counter; set SC13_CROSSING_COUNT=1",
            ),
            (
                vec![(C, "1"), (H, "1")],
                "SC13_CROSSING_HEADWAY=\"1\": the headway needs the slot-37 car step hook for its game clock; set SC13_CAR_STEP_SPLIT=1 (timing only) or SC13_CAR_STEP_MAX",
            ),
            (
                vec![(C, "1"), (SP, "1"), (H, "2")],
                "SC13_CROSSING_HEADWAY=\"2\": expected 0 or 1",
            ),
            (
                vec![(C, "1"), (SP, "1"), (H, "on")],
                "SC13_CROSSING_HEADWAY=\"on\": expected 0 or 1",
            ),
            (
                vec![(C, "yes"), (SP, "1"), (H, "1")],
                "SC13_CROSSING_COUNT=\"yes\": expected 0 or 1",
            ),
        ] {
            match env(&bad) {
                Err(EnvConfigError::BadCrossing(e)) => assert_eq!(e.to_string(), msg, "{bad:?}"),
                other => panic!("{bad:?}: {other:?}"),
            }
        }
    }

    /// §36.58: the decision census is off by default; with the delay count
    /// and the head release in `count` it is valid on the regular step,
    /// with the max step, the crossing counter and headway and the frame
    /// cap, and keeps the session vanilla; the refusals are verbatim.
    #[test]
    fn env_decision_census() {
        use crate::decision_census::DECISION_CENSUS_ENV as DC;
        let env = |pairs: &[(&str, &str)]| {
            let pairs: Vec<(String, String)> = pairs
                .iter()
                .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
                .collect();
            session_config_from_env(move |k| {
                pairs.iter().find(|(n, _)| n == k).map(|(_, v)| v.clone())
            })
        };
        let d = (crate::delay_count::DELAY_COUNT_ENV, "1");
        let h = (crate::head_release::HEAD_RELEASE_ENV, "count");
        let (_, c) = env(&[(PRESET_ENV, "vanilla")]).unwrap();
        assert!(!c.census.requested);
        let (_, c) = env(&[(PRESET_ENV, "vanilla"), (DC, "1"), d, h]).unwrap();
        assert!(c.census.requested && c.is_pure_vanilla(), "count only");
        // §36.58.11: the freeze changes the game.
        use crate::decision_census::DECISION_FREEZE_ENV as FZ;
        let (_, c) = env(&[(PRESET_ENV, "vanilla"), (DC, "1"), d, h, (FZ, "all")]).unwrap();
        assert_eq!(c.census.freeze, crate::decision_census::FREEZE_ALL);
        assert!(!c.is_pure_vanilla(), "the freeze is not vanilla");
        match env(&[(PRESET_ENV, "vanilla"), d, h, (FZ, "walk")]) {
            Err(EnvConfigError::BadCensus(e)) => assert_eq!(
                e.to_string(),
                "SC13_DECISION_FREEZE=\"walk\": needs SC13_DECISION_CENSUS=1 (the freeze acts in the census's bodies)"
            ),
            other => panic!("{other:?}"),
        }
        for extra in [
            &[(crate::car_step::CAR_STEP_SPLIT_ENV, "1")][..],
            &[
                (crate::car_step::CAR_STEP_MAX_ENV, "0.0125"),
                (crate::crossing::CROSSING_COUNT_ENV, "1"),
                (crate::crossing::headway::CROSSING_HEADWAY_ENV, "1"),
                (crate::frame_cap::FRAME_CAP_FPS_ENV, "30"),
            ],
        ] {
            let mut pairs = vec![(PRESET_ENV, "vanilla"), (DC, "1"), d, h];
            pairs.extend_from_slice(extra);
            let (_, c) = env(&pairs).unwrap();
            // The max step splits (not vanilla); the census changes nothing.
            assert!(c.census.requested && !c.census.changes_game(), "{extra:?}");
        }
        for (pairs, want) in [
            (
                vec![(DC, "2"), d, h],
                "SC13_DECISION_CENSUS=\"2\": expected 0 or 1",
            ),
            (
                vec![(DC, "1"), h],
                "SC13_DECISION_CENSUS=\"1\": needs SC13_DELAY_COUNT=1: the census runs inside the delay count's stubs and reads its release records",
            ),
            (
                vec![(DC, "1"), d],
                "SC13_DECISION_CENSUS=\"1\": needs SC13_HEAD_RELEASE=count: the walk's stop query 0x730176 and gate 0x7301ae are the head release's stubs, and count keeps them vanilla",
            ),
            (
                vec![
                    (DC, "1"),
                    d,
                    (crate::head_release::HEAD_RELEASE_ENV, "signal"),
                ],
                "SC13_DECISION_CENSUS=\"1\": needs SC13_HEAD_RELEASE=count: the walk's stop query 0x730176 and gate 0x7301ae are the head release's stubs, and count keeps them vanilla",
            ),
            (
                vec![
                    (DC, "1"),
                    d,
                    h,
                    (crate::late_admission::LATE_ADMISSION_ENV, "count"),
                ],
                "SC13_DECISION_CENSUS=\"1\": not valid with SC13_LATE_ADMISSION: it shares the exitClear stubs in another mode",
            ),
            (
                vec![
                    (DC, "1"),
                    d,
                    h,
                    (crate::car_step::CAR_STEP_MAX_ENV, "0.0111"),
                    (crate::two_rate::CAR_STEP_TWO_RATE_ENV, "queue"),
                ],
                "SC13_DECISION_CENSUS=\"1\": not valid with SC13_CAR_STEP_TWO_RATE: two-rate stepping skips the walk and the integrator of some cars on some pieces",
            ),
            (
                vec![
                    (DC, "1"),
                    d,
                    h,
                    (crate::car_step::CAR_STEP_MAX_ENV, "0.0111"),
                    (crate::car_sleep::CAR_STEP_SLEEP_ENV, "c,a,prepass"),
                ],
                "SC13_DECISION_CENSUS=\"1\": not valid with SC13_CAR_STEP_SLEEP: a sleeping car skips the walk and the integrator on some pieces",
            ),
        ] {
            match env(&pairs) {
                Err(EnvConfigError::BadCensus(e)) => assert_eq!(e.to_string(), want, "{pairs:?}"),
                other => panic!("{pairs:?}: {other:?}"),
            }
        }
    }

    /// §36.59: the class time is off by default; valid (count only) on the
    /// regular step, with the max step, with `SC13_STEP_FIX=helper`, with
    /// the delay count and the census, the look-ahead probe and the leader
    /// credit probe (Part 2); the focus set parses; the owners of #6 and
    /// a bad value or list are refused, verbatim.
    #[test]
    fn env_class_time() {
        use crate::class_time::{CLASS_TIME_ENV as CT, CLASS_TIME_LINKS_ENV as CL};
        let env = |pairs: &[(&str, &str)]| {
            let pairs: Vec<(String, String)> = pairs
                .iter()
                .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
                .collect();
            session_config_from_env(move |k| {
                pairs.iter().find(|(n, _)| n == k).map(|(_, v)| v.clone())
            })
        };
        let focus = (CL, "17:1,18:1,19:1,20:1,37:0,38:0");
        let part2 = [
            (crate::lookahead::LOOKAHEAD_PROBE_ENV, "1"),
            (crate::leader_credit::LEADER_CREDIT_ENV, "probe"),
        ];
        let (_, c) = env(&[(PRESET_ENV, "vanilla")]).unwrap();
        assert!(!c.class_time.requested);
        // The three runs.
        let mut regular = vec![(PRESET_ENV, "vanilla"), (CT, "1"), focus];
        regular.extend_from_slice(&part2);
        let (_, c) = env(&regular).unwrap();
        assert!(c.class_time.requested && c.is_pure_vanilla(), "count only");
        assert_eq!(c.class_time.n_focus, 6);
        assert!(c.lookahead.requested && !c.leader.changes_game());
        let mut fine = regular.clone();
        fine.push((crate::car_step::CAR_STEP_MAX_ENV, "0.0125"));
        let (_, c) = env(&fine).unwrap();
        assert!(c.class_time.requested && c.car_step.splits());
        let mut helper = regular.clone();
        helper.push((crate::step_fix::STEP_FIX_ENV, "helper"));
        let (_, c) = env(&helper).unwrap();
        assert!(c.class_time.requested && c.micro.requested());
        // With the delay count and the census (they share the stub).
        let (_, c) = env(&[
            (PRESET_ENV, "vanilla"),
            (CT, "1"),
            (crate::delay_count::DELAY_COUNT_ENV, "1"),
            (crate::decision_census::DECISION_CENSUS_ENV, "1"),
            (crate::head_release::HEAD_RELEASE_ENV, "count"),
            (crate::car_step::CAR_STEP_MAX_ENV, "0.0125"),
        ])
        .unwrap();
        assert!(c.class_time.requested && c.census.requested && c.delay.requested);
        // With the micro step in count and the history.
        let (_, c) = env(&[
            (PRESET_ENV, "vanilla"),
            (CT, "1"),
            (crate::micro_step::MICRO_STEP_ENV, "count"),
        ])
        .unwrap();
        assert!(c.class_time.requested && c.is_pure_vanilla());
        for (pairs, want) in [
            (
                vec![(CT, "yes")],
                "SC13_CLASS_TIME=\"yes\": expected 0 or 1",
            ),
            (
                vec![focus],
                "SC13_CLASS_TIME_LINKS=\"17:1,18:1,19:1,20:1,37:0,38:0\": needs SC13_CLASS_TIME=1 (the focus set splits its cells)",
            ),
            (
                vec![(CT, "1"), (CL, "17:1 18:1")],
                "SC13_CLASS_TIME_LINKS=\"17:1 18:1\": expected 1 to 16 link:dir pairs separated by commas (link 0 to 16383, dir 0 or 1)",
            ),
            (
                vec![(CT, "1"), (crate::car_step::CAR_STEP_EXTRA_ENV, "2")],
                "SC13_CLASS_TIME=\"1\": not valid with SC13_CAR_STEP_EXTRA (an extra piece runs the pre-pass call #6 0x7360b7, where the sub-step serial is kept, without moving a car)",
            ),
            (
                vec![
                    (CT, "1"),
                    (crate::car_step::CAR_STEP_SPLIT_ENV, "1"),
                    (crate::substep_probe::CAR_STEP_PART_TIME_ENV, "1"),
                ],
                "SC13_CLASS_TIME=\"1\": not valid with SC13_CAR_STEP_PART_TIME (both put their own stub at the pre-pass call #6 0x7360b7, where the count keeps the sub-step serial)",
            ),
            (
                vec![
                    (CT, "1"),
                    (crate::car_step::CAR_STEP_MAX_ENV, "0.0111"),
                    (crate::two_rate::CAR_STEP_TWO_RATE_ENV, "none"),
                ],
                "SC13_CLASS_TIME=\"1\": not valid with SC13_CAR_STEP_TWO_RATE in the parts form (both put their own stub at the pre-pass call #6 0x7360b7, where the count keeps the sub-step serial)",
            ),
        ] {
            let mut all = vec![(PRESET_ENV, "vanilla")];
            all.extend_from_slice(&pairs);
            match env(&all) {
                Err(e @ EnvConfigError::BadClassTime(_)) => {
                    assert_eq!(e.to_string(), want, "{pairs:?}");
                }
                other => panic!("{pairs:?}: {other:?}"),
            }
        }
    }

    /// §36.37: the head release is off by default, valid on any preset
    /// and with every other setting; `count` keeps the session vanilla,
    /// the releasing modes do not; an invalid value is rejected.
    #[test]
    fn env_delay_count() {
        use crate::delay_count::DELAY_COUNT_ENV as D;
        let env = |pairs: &[(&str, &str)]| {
            let pairs: Vec<(String, String)> = pairs
                .iter()
                .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
                .collect();
            session_config_from_env(move |k| {
                pairs.iter().find(|(n, _)| n == k).map(|(_, v)| v.clone())
            })
        };
        let (_, c) = env(&[(PRESET_ENV, "vanilla")]).unwrap();
        assert!(!c.delay.requested && c.is_pure_vanilla());
        let (_, c) = env(&[(PRESET_ENV, "vanilla"), (D, "0")]).unwrap();
        assert!(!c.delay.requested && c.is_pure_vanilla());
        let (_, c) = env(&[(PRESET_ENV, "vanilla"), (D, "1")]).unwrap();
        assert!(c.delay.requested && c.is_pure_vanilla(), "count only");
        // The regular step (split 1), the max step, the leader credit, the
        // crossing headway, the head release, the sleep and two-rate
        // classes.
        let (_, c) = env(&[
            (PRESET_ENV, "vanilla"),
            (D, "1"),
            (crate::car_step::CAR_STEP_SPLIT_ENV, "1"),
            (crate::crossing::CROSSING_COUNT_ENV, "1"),
            (crate::crossing::headway::CROSSING_HEADWAY_ENV, "1"),
            (crate::leader_credit::LEADER_CREDIT_ENV, "probe"),
            (crate::head_release::HEAD_RELEASE_ENV, "count"),
        ])
        .unwrap();
        assert!(c.delay.requested && c.crossing.headway && c.is_pure_vanilla());
        for extra in [
            &[(crate::car_step::CAR_STEP_MAX_ENV, "0.0111")][..],
            &[
                (crate::car_step::CAR_STEP_MAX_ENV, "0.0111"),
                (crate::car_sleep::CAR_STEP_SLEEP_ENV, "c,a,prepass"),
            ],
            &[
                (crate::car_step::CAR_STEP_MAX_ENV, "0.0111"),
                (crate::two_rate::CAR_STEP_TWO_RATE_ENV, "queue"),
            ],
            &[(crate::step_fix::STEP_FIX_ENV, "budget")],
        ] {
            let mut pairs = vec![(D, "1")];
            pairs.extend_from_slice(extra);
            let (_, c) = env(&pairs).unwrap();
            assert!(c.delay.requested, "{extra:?}");
        }
        // The owners of #6 and the extra pieces are refused, verbatim.
        for (pairs, want) in [
            (
                &[(crate::car_step::CAR_STEP_EXTRA_ENV, "2")][..],
                "SC13_DELAY_COUNT=\"1\": not valid with SC13_CAR_STEP_EXTRA (an extra piece runs the pre-pass call #6 0x7360b7, where the sub-step serial is kept, without moving a car)",
            ),
            (
                &[
                    (crate::car_step::CAR_STEP_SPLIT_ENV, "1"),
                    (crate::substep_probe::CAR_STEP_PART_TIME_ENV, "1"),
                ],
                "SC13_DELAY_COUNT=\"1\": not valid with SC13_CAR_STEP_PART_TIME (both put their own stub at the pre-pass call #6 0x7360b7)",
            ),
            (
                &[
                    (crate::car_step::CAR_STEP_MAX_ENV, "0.0111"),
                    (crate::two_rate::CAR_STEP_TWO_RATE_ENV, "none"),
                ],
                "SC13_DELAY_COUNT=\"1\": not valid with SC13_CAR_STEP_TWO_RATE in the parts form (both put their own stub at the pre-pass call #6 0x7360b7)",
            ),
        ] {
            let mut all = vec![(D, "1")];
            all.extend_from_slice(pairs);
            match env(&all) {
                Err(e @ EnvConfigError::BadDelay(_)) => assert_eq!(e.to_string(), want),
                other => panic!("{pairs:?}: {other:?}"),
            }
        }
        for bad in ["2", "on", ""] {
            match env(&[(D, bad)]) {
                Err(e @ EnvConfigError::BadDelay(_)) => assert_eq!(
                    e.to_string(),
                    format!("SC13_DELAY_COUNT={bad:?}: expected 0 or 1")
                ),
                other => panic!("{bad:?}: {other:?}"),
            }
        }
    }

    /// §36.42: the micro step is off by default; `count` keeps the session
    /// vanilla, a small step does not; allowed with the max step, the head
    /// release, the crossing headway, the delay count and the frame cap;
    /// refused (verbatim) with the leader credit above 0 (also through
    /// `SC13_STEP_FIX`), the sleep and two-rate stepping; the horizon
    /// option also with the horizon settings.
    /// §36.46 C: the look-ahead probe alone, with the micro step in every
    /// mode, the crossing counter and headway, and the leader-credit probe;
    /// count only; a bad value is refused verbatim.
    #[test]
    fn env_lookahead_probe() {
        use crate::lookahead::LOOKAHEAD_PROBE_ENV as L;
        let env = |pairs: &[(&str, &str)]| {
            let pairs: Vec<(String, String)> = pairs
                .iter()
                .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
                .collect();
            session_config_from_env(move |k| {
                pairs.iter().find(|(n, _)| n == k).map(|(_, v)| v.clone())
            })
        };
        let (_, c) = env(&[(PRESET_ENV, "vanilla")]).unwrap();
        assert!(!c.lookahead.requested);
        let (_, c) = env(&[(PRESET_ENV, "vanilla"), (L, "1")]).unwrap();
        assert!(c.lookahead.requested && c.is_pure_vanilla(), "count only");
        let (_, c) = env(&[(PRESET_ENV, "vanilla"), (L, "0")]).unwrap();
        assert!(!c.lookahead.requested);
        for micro in ["count", "0.0125"] {
            let (_, c) = env(&[
                (PRESET_ENV, "vanilla"),
                (L, "1"),
                (crate::micro_step::MICRO_STEP_ENV, micro),
                (crate::car_step::CAR_STEP_MAX_ENV, "0.0125"),
                (crate::crossing::CROSSING_COUNT_ENV, "1"),
                (crate::crossing::headway::CROSSING_HEADWAY_ENV, "1"),
                (crate::leader_credit::LEADER_CREDIT_ENV, "probe"),
            ])
            .unwrap();
            assert!(c.lookahead.requested && c.micro.requested() && c.crossing.headway);
        }
        let e = env(&[(PRESET_ENV, "vanilla"), (L, "on")]).unwrap_err();
        assert_eq!(
            e.to_string(),
            "SC13_LOOKAHEAD_PROBE=\"on\": expected 0 or 1"
        );
    }

    #[test]
    fn env_micro_step() {
        use crate::micro_step::{MICRO_STEP_ENV as M, MICRO_STEP_HORIZON_ENV as MH, MicroMode};
        let env = |pairs: &[(&str, &str)]| {
            let pairs: Vec<(String, String)> = pairs
                .iter()
                .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
                .collect();
            session_config_from_env(move |k| {
                pairs.iter().find(|(n, _)| n == k).map(|(_, v)| v.clone())
            })
        };
        let (_, c) = env(&[(PRESET_ENV, "vanilla")]).unwrap();
        assert!(!c.micro.requested() && c.is_pure_vanilla());
        let (_, c) = env(&[(PRESET_ENV, "vanilla"), (M, "count")]).unwrap();
        assert_eq!(c.micro.mode, MicroMode::Count);
        assert!(c.is_pure_vanilla(), "count only");
        let (_, c) = env(&[(PRESET_ENV, "vanilla"), (M, "0.0111"), (MH, "1")]).unwrap();
        assert_eq!(c.micro.mode, MicroMode::On);
        assert!(c.micro.horizon && !c.is_pure_vanilla());
        // §36.44 the standing start.
        use crate::micro_step::{MICRO_START_ENV as MS, StartMode};
        let (_, c) = env(&[(PRESET_ENV, "vanilla"), (M, "count"), (MS, "count")]).unwrap();
        assert_eq!(c.micro.start, StartMode::Count);
        assert!(c.is_pure_vanilla(), "count with count");
        let (_, c) = env(&[(PRESET_ENV, "vanilla"), (M, "0.0111"), (MS, "1")]).unwrap();
        assert_eq!(c.micro.start, StartMode::On);
        assert!(!c.is_pure_vanilla());
        let e = env(&[(PRESET_ENV, "vanilla"), (MS, "1")]).unwrap_err();
        assert!(
            e.to_string().contains(
                "SC13_MICRO_START=\"1\": only with SC13_MICRO_STEP (count or a small step)"
            ),
            "{e}"
        );
        let (_, c) = env(&[
            (PRESET_ENV, "vanilla"),
            (M, "0.0111"),
            (crate::car_step::CAR_STEP_MAX_ENV, "0.0111"),
            (crate::head_release::HEAD_RELEASE_ENV, "1"),
            (crate::crossing::CROSSING_COUNT_ENV, "1"),
            (crate::crossing::headway::CROSSING_HEADWAY_ENV, "1"),
            (crate::delay_count::DELAY_COUNT_ENV, "1"),
            (crate::leader_credit::LEADER_CREDIT_ENV, "probe"),
            (crate::frame_cap::FRAME_CAP_FPS_ENV, "30"),
        ])
        .unwrap();
        assert!(c.micro.changes_game() && c.delay.requested && c.crossing.headway);
        for (pairs, want) in [
            (
                &[(crate::leader_credit::LEADER_CREDIT_ENV, "1")][..],
                "SC13_MICRO_STEP=\"0.0111\": not valid with SC13_LEADER_CREDIT at a strength above 0 (the credit moves a helped follower's leader wall to the leader's end-of-step position; SPEC_MICRO_STEP 4)",
            ),
            (
                &[
                    (crate::car_step::CAR_STEP_MAX_ENV, "0.0111"),
                    (crate::car_sleep::CAR_STEP_SLEEP_ENV, "c"),
                ],
                "SC13_MICRO_STEP=\"0.0111\": not valid with SC13_CAR_STEP_SLEEP (both change which cars the speed update 0x733ada sees; the sleep also owns the horizon call 0x735ecc)",
            ),
            (
                &[
                    (crate::car_step::CAR_STEP_MAX_ENV, "0.0111"),
                    (crate::two_rate::CAR_STEP_TWO_RATE_ENV, "queue"),
                ],
                "SC13_MICRO_STEP=\"0.0111\": not valid with SC13_CAR_STEP_TWO_RATE (two-rate stepping swaps h around the integrator and owns the horizon call 0x735ecc)",
            ),
        ] {
            let mut all = vec![(M, "0.0111")];
            all.extend_from_slice(pairs);
            match env(&all) {
                Err(e @ EnvConfigError::BadMicro(_)) => assert_eq!(e.to_string(), want),
                other => panic!("{pairs:?}: {other:?}"),
            }
        }
        // The diagnostic switch: a whole session with the micro step, the
        // standing start and a two-rate class list in the old form parses.
        let (_, c) = env(&[
            (M, "0.0125"),
            (crate::micro_step::MICRO_START_ENV, "1"),
            (crate::micro_step::MICRO_TWO_RATE_DIAG_ENV, "1"),
            (crate::car_step::CAR_STEP_MAX_ENV, "0.0125"),
            (crate::two_rate::CAR_STEP_TWO_RATE_ENV, "still"),
        ])
        .expect("the diagnostic combination");
        assert_eq!(c.micro.mode, MicroMode::On);
        assert_eq!(c.car_step.two_rate, crate::two_rate::CLASS_STILL);
        // The credit set by the step-fix level: named as its source.
        match env(&[(M, "count"), (crate::step_fix::STEP_FIX_ENV, "credit")]) {
            Err(EnvConfigError::FromStepFix { inner, .. }) => {
                assert!(matches!(*inner, EnvConfigError::BadMicro(_)));
            }
            other => panic!("{other:?}"),
        }
        match env(&[
            (M, "count"),
            (MH, "1"),
            (crate::horizon::HORIZON_FACTOR_ENV, "0.5"),
        ]) {
            Err(e @ EnvConfigError::BadMicro(_)) => assert_eq!(
                e.to_string(),
                "SC13_MICRO_STEP_HORIZON=\"1\": not valid with the horizon settings (SC13_HORIZON_FACTOR, SC13_HORIZON_STEP and the group sampler redirect the pre-pass call 0x735ecc)"
            ),
            other => panic!("{other:?}"),
        }
        for bad in ["on", "0.5", "1"] {
            match env(&[(M, bad)]) {
                Err(e @ EnvConfigError::BadMicro(_)) => assert_eq!(
                    e.to_string(),
                    format!(
                        "SC13_MICRO_STEP={bad:?}: expected off, count or a small step in (0, 0.1]"
                    )
                ),
                other => panic!("{bad:?}: {other:?}"),
            }
        }
    }

    /// §36.43: the late admission is off by default, valid with every
    /// other setting; `count` keeps the session vanilla, `box` does not.
    #[test]
    fn env_late_admission() {
        use crate::late_admission::{LATE_ADMISSION_ENV as LA, LateMode};
        let env = |pairs: &[(&str, &str)]| {
            let pairs: Vec<(String, String)> = pairs
                .iter()
                .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
                .collect();
            session_config_from_env(move |k| {
                pairs.iter().find(|(n, _)| n == k).map(|(_, v)| v.clone())
            })
        };
        let (_, c) = env(&[(PRESET_ENV, "vanilla")]).unwrap();
        assert!(!c.late.requested() && c.is_pure_vanilla());
        let (_, c) = env(&[(PRESET_ENV, "vanilla"), (LA, "count")]).unwrap();
        assert!(c.late.mode == LateMode::Count && c.is_pure_vanilla());
        let (_, c) = env(&[
            (PRESET_ENV, "vanilla"),
            (LA, "box"),
            (crate::delay_count::DELAY_COUNT_ENV, "1"),
            (crate::micro_step::MICRO_STEP_ENV, "count"),
            (crate::head_release::HEAD_RELEASE_ENV, "1"),
            (crate::car_step::CAR_STEP_MAX_ENV, "0.0111"),
        ])
        .unwrap();
        assert!(c.late.mode == LateMode::Box && !c.is_pure_vanilla());
        match env(&[(LA, "exit")]) {
            Err(e @ EnvConfigError::BadLate(_)) => assert_eq!(
                e.to_string(),
                "SC13_LATE_ADMISSION=\"exit\": expected off, count or box"
            ),
            other => panic!("{other:?}"),
        }
    }

    /// §36.50: `SC13_MICRO_HISTORY=1` only with the micro step at a small
    /// step and the crossing headway.
    #[test]
    fn env_micro_history() {
        use crate::micro_step::history::MICRO_HISTORY_ENV as MH;
        let env = |pairs: &[(&str, &str)]| {
            let pairs: Vec<(String, String)> = pairs
                .iter()
                .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
                .collect();
            session_config_from_env(move |k| {
                pairs.iter().find(|(n, _)| n == k).map(|(_, v)| v.clone())
            })
        };
        let base = [
            (PRESET_ENV, "vanilla"),
            (crate::micro_step::MICRO_STEP_ENV, "0.0111"),
            (crate::car_step::CAR_STEP_MAX_ENV, "0.0111"),
            (crate::crossing::CROSSING_COUNT_ENV, "1"),
            (crate::crossing::headway::CROSSING_HEADWAY_ENV, "1"),
        ];
        let with = |extra: &[(&'static str, &'static str)]| {
            let mut v = base.to_vec();
            v.extend_from_slice(extra);
            env(&v)
        };
        let (_, c) = with(&[]).unwrap();
        assert!(!c.micro.history);
        let (_, c) = with(&[(MH, "0")]).unwrap();
        assert!(!c.micro.history);
        let (_, c) = with(&[(MH, "1")]).unwrap();
        assert!(c.micro.history && c.micro.changes_game());
        assert!(c.micro.to_string().ends_with(", history"), "{}", c.micro);
        let refused = |pairs: &[(&str, &str)], want: &str| match env(pairs) {
            Err(e @ EnvConfigError::BadMicro(_)) => assert_eq!(e.to_string(), want),
            other => panic!("{other:?}"),
        };
        refused(
            &[(PRESET_ENV, "vanilla"), (MH, "yes")],
            "SC13_MICRO_HISTORY=\"yes\": expected 0 or 1",
        );
        refused(
            &[(PRESET_ENV, "vanilla"), (MH, "1")],
            "SC13_MICRO_HISTORY=\"1\": only with SC13_MICRO_STEP at a small step (the history records what the helper did with each car; off and count are refused)",
        );
        refused(
            &[
                (PRESET_ENV, "vanilla"),
                (crate::micro_step::MICRO_STEP_ENV, "count"),
                (crate::crossing::CROSSING_COUNT_ENV, "1"),
                (crate::crossing::headway::CROSSING_HEADWAY_ENV, "1"),
                (crate::car_step::CAR_STEP_MAX_ENV, "0.0111"),
                (MH, "1"),
            ],
            "SC13_MICRO_HISTORY=\"1\": only with SC13_MICRO_STEP at a small step (the history records what the helper did with each car; off and count are refused)",
        );
        refused(
            &[
                (PRESET_ENV, "vanilla"),
                (crate::micro_step::MICRO_STEP_ENV, "0.0111"),
                (crate::car_step::CAR_STEP_MAX_ENV, "0.0111"),
                (crate::crossing::CROSSING_COUNT_ENV, "1"),
                (MH, "1"),
            ],
            "SC13_MICRO_HISTORY=\"1\": needs SC13_CROSSING_COUNT=1 and SC13_CROSSING_HEADWAY=1 (the history is read at the crossing, by the headway's class on the frame clock)",
        );
    }

    #[test]
    fn env_head_release() {
        use crate::head_release::{HEAD_RELEASE_ENV as H, HeadMode};
        let env = |pairs: &[(&str, &str)]| {
            let pairs: Vec<(String, String)> = pairs
                .iter()
                .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
                .collect();
            session_config_from_env(move |k| {
                pairs.iter().find(|(n, _)| n == k).map(|(_, v)| v.clone())
            })
        };
        let (_, c) = env(&[(PRESET_ENV, "vanilla")]).unwrap();
        assert!(!c.head_release.requested() && c.is_pure_vanilla());
        let (_, c) = env(&[(PRESET_ENV, "vanilla"), (H, "off")]).unwrap();
        assert!(!c.head_release.requested() && c.is_pure_vanilla());
        let (_, c) = env(&[(PRESET_ENV, "vanilla"), (H, "count")]).unwrap();
        assert_eq!(c.head_release.mode, HeadMode::Count);
        assert!(c.head_release.requested() && c.is_pure_vanilla());
        for (v, m) in [
            ("signal", HeadMode::Signal),
            ("merge", HeadMode::Merge),
            ("1", HeadMode::Both),
            ("on", HeadMode::Both),
        ] {
            let (_, c) = env(&[(PRESET_ENV, "vanilla"), (H, v)]).unwrap();
            assert_eq!(c.head_release.mode, m, "{v}");
            assert!(!c.is_pure_vanilla(), "{v}");
        }
        // Any preset, with the car step, two-rate, the leader credit and
        // the crossing counter.
        let (_, c) = env(&[
            (H, "1"),
            (crate::car_step::CAR_STEP_MAX_ENV, "0.0125"),
            (crate::leader_credit::LEADER_CREDIT_ENV, "1"),
            (crate::leader_credit::LEADER_CREDIT_GUARD_ENV, "0x877"),
            (crate::crossing::CROSSING_COUNT_ENV, "1"),
        ])
        .unwrap();
        assert_eq!(c.head_release.mode, HeadMode::Both);
        assert!(c.car_step.requested() && c.leader.requested && c.crossing.requested);
        let (_, c) = env(&[
            (H, "count"),
            (crate::car_step::CAR_STEP_MAX_ENV, "0.0125"),
            (crate::two_rate::CAR_STEP_TWO_RATE_ENV, "queue"),
        ])
        .unwrap();
        assert_eq!(c.head_release.mode, HeadMode::Count);
        for bad in ["2", "yes", ""] {
            match env(&[(H, bad)]) {
                Err(EnvConfigError::BadHeadRelease(e)) => assert_eq!(
                    e.to_string(),
                    format!("SC13_HEAD_RELEASE={bad:?}: expected off, count, signal, merge or 1")
                ),
                other => panic!("{bad:?}: {other:?}"),
            }
        }
    }

    #[test]
    fn env_horizon_is_never_vanilla_and_combines_with_every_mode() {
        use crate::crossing::CROSSING_COUNT_ENV as X;
        use crate::horizon::{
            HORIZON_FACTOR_ENV as F, HORIZON_MIN_V_ENV as V, HORIZON_READERS_ENV as R,
            HORIZON_STEP_ENV as S, HORIZON_STOPLINE_MIN_ENV as M, HORIZON_STUB_ENV as K,
            READERS_DEFAULT, RefStep, StubSet,
        };
        let env = |pairs: &[(&str, &str)]| {
            let pairs: Vec<(String, String)> = pairs
                .iter()
                .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
                .collect();
            session_config_from_env(move |k| {
                pairs.iter().find(|(n, _)| n == k).map(|(_, v)| v.clone())
            })
        };
        let (_, c) = env(&[(PRESET_ENV, "vanilla")]).unwrap();
        assert!(!c.horizon.requested && !c.crossing.requested && c.is_pure_vanilla());
        let (_, c) = env(&[(PRESET_ENV, "vanilla"), (F, "1")]).unwrap();
        assert!(c.horizon.requested && !c.is_pure_vanilla());
        assert_eq!(c.horizon.rule, RefStep::Factor(1.0));
        assert_eq!(c.horizon.readers, READERS_DEFAULT);
        assert_eq!((c.horizon.stop_min, c.horizon.min_v), (0.5, 0.0));
        assert_eq!(c.horizon.stub, StubSet::Lean, "§36.26: lean by default");
        let (_, c) = env(&[(PRESET_ENV, "vanilla"), (F, "1"), (K, "full")]).unwrap();
        assert_eq!(c.horizon.stub, StubSet::Full);
        // §36.28: verify with `all`; never vanilla, even with factor 1.
        let (_, c) = env(&[(PRESET_ENV, "vanilla"), (F, "1"), (R, "all"), (K, "verify")]).unwrap();
        assert_eq!(c.horizon.stub, StubSet::Verify);
        assert!(!c.is_pure_vanilla());
        // The crossing counter alone keeps the session vanilla.
        let (_, c) = env(&[(PRESET_ENV, "vanilla"), (X, "1")]).unwrap();
        assert!(c.crossing.requested && c.is_pure_vanilla());
        // With a car step mode, the leader-credit probe and the counter.
        let (_, c) = env(&[
            (S, "0.02"),
            (R, "curve, stopline,stopline_box"),
            (M, "0.75"),
            (V, "10"),
            (X, "1"),
            (crate::car_step::CAR_STEP_SPLIT_ENV, "2"),
            (crate::leader_credit::LEADER_CREDIT_ENV, "probe"),
        ])
        .unwrap();
        assert!(c.horizon.requested && c.car_step.requested() && c.leader.requested);
        assert!(c.crossing.requested);
        assert_eq!(c.horizon.rule, RefStep::Step(0.02));
        assert_eq!(c.horizon.readers, 0b1110);
        assert_eq!((c.horizon.stop_min, c.horizon.min_v), (0.75, 10.0));
        let (_, c) = env(&[
            (F, "0.5"),
            (R, "all"),
            (crate::car_step::CAR_STEP_SPLIT_ENV, "1"),
        ])
        .unwrap();
        assert_eq!(c.horizon.readers, 1);
        for bad in [
            &[(F, "1.5")][..],
            &[(F, "0")],
            &[(S, "0.2")],
            &[(S, "0.00001")],
            &[(F, "0.5"), (S, "0.02")],
            &[(R, "curve")],
            &[(V, "5")],
            &[(M, "0.5")],
            &[(F, "0.5"), (R, "all,curve")],
            &[(F, "0.5"), (R, "curve,,stopline")],
            &[(F, "0.5"), (R, "lanes")],
            &[(F, "0.5"), (R, "curve"), (M, "0.5")],
            &[(F, "0.5"), (M, "1.5")],
            &[(F, "0.5"), (V, "-1")],
            &[(K, "lean")],
            &[(F, "0.5"), (K, "fast")],
            &[(F, "0.5"), (K, "verify")],
            &[(F, "0.5"), (R, "all"), (V, "5")],
            &[(F, "0.5"), (R, "all"), (V, "5"), (K, "verify")],
        ] {
            let mut v = vec![(PRESET_ENV, "vanilla")];
            v.extend_from_slice(bad);
            let e = env(&v).unwrap_err();
            assert!(matches!(e, EnvConfigError::BadHorizon(_)), "{bad:?}");
            assert!(e.to_string().contains("SC13_HORIZON_"), "{e}");
        }
        let e = env(&[(X, "yes")]).unwrap_err();
        assert!(matches!(e, EnvConfigError::BadCrossing(_)));
        assert!(e.to_string().contains("SC13_CROSSING_COUNT"));
    }

    #[test]
    fn env_car_step_extra_alone_or_with_the_split_only() {
        use crate::car_step::{
            CAR_STEP_EXTRA_ENV as X, CAR_STEP_MAX_ENV, CAR_STEP_SHARE_ENV, CAR_STEP_SPLIT_ENV,
            CarStepMode,
        };
        use crate::frame_cap::FRAME_CAP_FPS_ENV as F;
        use crate::vehicle_split::VEHICLE_UPDATE_SPLIT_ENV as V;
        let env = |pairs: &[(&str, &str)]| {
            let pairs: Vec<(String, String)> = pairs
                .iter()
                .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
                .collect();
            session_config_from_env(move |k| {
                pairs.iter().find(|(n, _)| n == k).map(|(_, v)| v.clone())
            })
        };
        let (_, c) = env(&[(PRESET_ENV, "vanilla")]).unwrap();
        assert_eq!(c.car_step.extra, None);
        // Alone: one physics piece; not vanilla any more.
        let (_, c) = env(&[(PRESET_ENV, "vanilla"), (X, "2")]).unwrap();
        assert_eq!(
            (c.car_step.mode, c.car_step.extra),
            (Some(CarStepMode::Split(1)), Some(2))
        );
        assert!(!c.is_pure_vanilla());
        let rest = SessionConfig {
            car_step: crate::car_step::CarStepConfig::default(),
            ..c
        };
        assert_eq!(rest, SessionConfig::vanilla(), "nothing else changes");
        // With the split, and with the frame cap.
        let (_, c) = env(&[(X, "1"), (CAR_STEP_SPLIT_ENV, "2"), (F, "60")]).unwrap();
        assert_eq!(
            (c.car_step.mode, c.car_step.extra, c.frame_cap.fps),
            (Some(CarStepMode::Split(2)), Some(1), Some(60))
        );
        for bad in [
            &[(X, "0")][..],
            &[(X, "8")][..],
            &[(X, "1.5")][..],
            &[(X, "2"), (CAR_STEP_MAX_ENV, "0.01")][..],
            &[(X, "2"), (CAR_STEP_SHARE_ENV, "0.3")][..],
            &[
                (X, "2"),
                (CAR_STEP_MAX_ENV, "0.01"),
                (CAR_STEP_SHARE_ENV, "0.3"),
            ][..],
        ] {
            let e = env(bad).unwrap_err();
            assert!(matches!(e, EnvConfigError::BadCarStep(_)), "{bad:?}: {e}");
            assert!(e.to_string().contains(X), "{e}");
        }
        for bad in [
            &[(X, "2"), (V, "2")][..],
            &[(X, "2"), (CAR_STEP_SPLIT_ENV, "1"), (V, "3")][..],
        ] {
            let e = env(bad).unwrap_err();
            assert!(matches!(e, EnvConfigError::BadVehicleSplit(_)), "{e}");
            assert!(e.to_string().contains("extra 2"), "{e}");
        }
    }

    #[test]
    fn env_frame_cap_on_the_vanilla_preset_with_every_other_experiment() {
        use crate::car_step::{CAR_STEP_MAX_ENV, CAR_STEP_SPLIT_ENV, CarStepMode};
        use crate::frame_cap::{FRAME_CAP_FPS_ENV as F, FrameCapConfig};
        use crate::vehicle_split::VEHICLE_UPDATE_SPLIT_ENV as V;
        let env = |pairs: &[(&str, &str)]| {
            let pairs: Vec<(String, String)> = pairs
                .iter()
                .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
                .collect();
            session_config_from_env(move |k| {
                pairs.iter().find(|(n, _)| n == k).map(|(_, v)| v.clone())
            })
        };
        let (_, c) = env(&[(PRESET_ENV, "vanilla")]).unwrap();
        assert_eq!(c.frame_cap.fps, None);
        // The test arm: vanilla, cap 60, car step timing only.
        let (_, c) = env(&[
            (PRESET_ENV, "vanilla"),
            (F, "60"),
            (CAR_STEP_SPLIT_ENV, "1"),
        ])
        .unwrap();
        assert_eq!(c.frame_cap.fps, Some(60));
        assert_eq!(c.car_step.mode, Some(CarStepMode::Split(1)));
        assert!(c.is_pure_vanilla(), "pacing writes nothing into the engine");
        let rest = SessionConfig {
            car_step: crate::car_step::CarStepConfig::default(),
            frame_cap: FrameCapConfig::default(),
            ..c
        };
        assert_eq!(rest, SessionConfig::vanilla(), "nothing else changes");
        // With every other experiment.
        for pairs in [
            &[(F, "60"), (CAR_STEP_SPLIT_ENV, "2")][..],
            &[(F, "60"), (CAR_STEP_MAX_ENV, "0.0115")][..],
            &[(F, "60"), (V, "2"), (CAR_STEP_SPLIT_ENV, "1")][..],
            &[(F, "120"), (SPEED_MULT_ENV, "2")][..],
        ] {
            let (_, c) = env(pairs).unwrap();
            assert!(c.frame_cap.requested(), "{pairs:?}");
        }
        for bad in ["9", "121", "60.5", "x"] {
            let e = env(&[(PRESET_ENV, "vanilla"), (F, bad)]).unwrap_err();
            assert!(matches!(e, EnvConfigError::BadFrameCap(_)), "{e}");
            assert!(e.to_string().contains(F), "{e}");
        }
    }

    #[test]
    fn env_vanilla_preset_and_speed_mult() {
        use crate::speed_mod::SpeedModConfig;
        fn env<'a>(pairs: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<String> + 'a {
            move |k| {
                pairs
                    .iter()
                    .find(|(n, _)| *n == k)
                    .map(|(_, v)| (*v).to_owned())
            }
        }
        let v = SessionConfig::vanilla();
        assert!(!v.enable_bpr && !v.signals.enabled && !v.hyst.enabled);
        assert!(!v.hyst.enable_stopline_nudge && !v.lane_opt.any());
        assert!(v.is_pure_vanilla());
        assert!(!SessionConfig::default().is_pure_vanilla());
        assert!(!SessionConfig::v4_2a().is_pure_vanilla());
        assert!(!SessionConfig::v4_2b().is_pure_vanilla());
        assert_eq!(v.speed_mod, SpeedModConfig::default());
        assert!(
            !EngineSession::new(v, &EA_APP_10_3_6_0, 0).wants_penalty_hook(),
            "vanilla never asks for slot 63"
        );
        let (p, c) = session_config_from_env(env(&[(PRESET_ENV, " Vanilla ")])).unwrap();
        assert_eq!((p, c), (Preset::Vanilla, SessionConfig::vanilla()));
        assert_eq!(p.name(), "vanilla");
        assert_eq!(Preset::parse(p.name()), Some(p));
        // The ABBA A day: vanilla at 4x Cheetah.
        let (p, c) =
            session_config_from_env(env(&[(PRESET_ENV, "vanilla"), (SPEED_MULT_ENV, "4")]))
                .unwrap();
        assert_eq!(p, Preset::Vanilla);
        assert!(c.is_pure_vanilla() && c.speed_mod.enabled());
        assert_eq!(c.speed_mod.cheetah_speed(), 8.0);
        assert_eq!(
            SessionConfig {
                speed_mod: SpeedModConfig::default(),
                ..c
            },
            SessionConfig::vanilla()
        );
        // Any preset; unset / 1 = off.
        for preset in ["v4", "v4_2a", "v4_2b"] {
            let (p, c) =
                session_config_from_env(env(&[(PRESET_ENV, preset), (SPEED_MULT_ENV, " 2.5 ")]))
                    .unwrap();
            assert_eq!(c.speed_mod.mult, 2.5, "{preset}");
            assert_eq!(
                SessionConfig {
                    speed_mod: SpeedModConfig::default(),
                    ..c
                },
                p.config()
            );
        }
        let (_, c) = session_config_from_env(env(&[(SPEED_MULT_ENV, "1")])).unwrap();
        assert!(!c.speed_mod.enabled());
        let (_, c) = session_config_from_env(env(&[])).unwrap();
        assert!(!c.speed_mod.enabled());
        // Out of range / NaN / junk: INVALID (the runtime stays vanilla).
        for bad in ["0.5", "4.5", "NaN", "inf", "-1", "fast", ""] {
            assert_eq!(
                session_config_from_env(env(&[(PRESET_ENV, "vanilla"), (SPEED_MULT_ENV, bad)])),
                Err(EnvConfigError::BadSpeedMult(bad.into())),
                "{bad:?}"
            );
        }
        assert!(
            !EnvConfigError::BadSpeedMult("9".into())
                .to_string()
                .is_empty()
        );
        // Vanilla has no hysteresis: H overrides and the nudge are refused.
        assert_eq!(
            session_config_from_env(env(&[(PRESET_ENV, "vanilla"), (HYST_MIN_ENV, "250")])),
            Err(EnvConfigError::HystOverrideWithoutHyst)
        );
        assert_eq!(
            session_config_from_env(env(&[(PRESET_ENV, "vanilla"), (STOPLINE_NUDGE_ENV, "1")])),
            Err(EnvConfigError::StoplineNudgeWithoutHyst)
        );
    }

    #[test]
    fn env_bus_declump_is_opt_in_and_strictly_parsed() {
        fn env<'a>(pairs: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<String> + 'a {
            move |k| {
                pairs
                    .iter()
                    .find(|(n, _)| *n == k)
                    .map(|(_, v)| (*v).to_owned())
            }
        }
        // Off by default on every preset.
        for preset in ["v4", "v4_2a", "v4_2b", "vanilla"] {
            let (_, c) = session_config_from_env(env(&[(PRESET_ENV, preset)])).unwrap();
            assert!(!c.bus_declump, "{preset} must default bus_declump off");
        }
        // Opt-in via SC13_BUS_DECLUMP=1 on any preset.
        for preset in ["v4", "v4_2a", "v4_2b", "vanilla"] {
            let (p, c) =
                session_config_from_env(env(&[(PRESET_ENV, preset), (BUS_DECLUMP_ENV, " 1 ")]))
                    .unwrap();
            assert!(c.bus_declump, "{preset}");
            assert!(!c.is_pure_vanilla(), "{preset} with bus_declump");
            assert_eq!(
                SessionConfig {
                    bus_declump: false,
                    ..c
                },
                p.config()
            );
        }
        let (_, c) =
            session_config_from_env(env(&[(PRESET_ENV, "v4_2b"), (BUS_DECLUMP_ENV, "0")])).unwrap();
        assert!(!c.bus_declump);
        for bad in ["true", "yes", "2", ""] {
            assert_eq!(
                session_config_from_env(env(&[(BUS_DECLUMP_ENV, bad)])),
                Err(EnvConfigError::BadToggle {
                    var: BUS_DECLUMP_ENV,
                    value: bad.into(),
                })
            );
        }
    }

    #[test]
    fn env_od_persist_is_opt_in_and_strictly_parsed() {
        fn env<'a>(pairs: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<String> + 'a {
            move |k| {
                pairs
                    .iter()
                    .find(|(n, _)| *n == k)
                    .map(|(_, v)| (*v).to_owned())
            }
        }
        // Off by default; every preset is unchanged.
        for preset in ["v4", "v4_2a", "v4_2b", "vanilla"] {
            let (p, c) = session_config_from_env(env(&[(PRESET_ENV, preset)])).unwrap();
            assert!(!c.od_persist, "{preset} must default od_persist off");
            assert_eq!(c.od_mode, OdMode::VanillaPlus);
            assert_eq!(c, p.config());
        }
        assert!(SessionConfig::vanilla().is_pure_vanilla());
        // Opt-in via SC13_OD_PERSIST=1 on any preset, Vanilla+ by default.
        for preset in ["v4", "v4_2a", "v4_2b", "vanilla"] {
            let (p, c) =
                session_config_from_env(env(&[(PRESET_ENV, preset), (OD_PERSIST_ENV, " 1 ")]))
                    .unwrap();
            assert!(c.od_persist, "{preset}");
            assert_eq!(c.od_mode, OdMode::VanillaPlus);
            assert!(!c.is_pure_vanilla(), "{preset} with od_persist");
            assert_eq!(
                SessionConfig {
                    od_persist: false,
                    ..c
                },
                p.config()
            );
        }
        for (v, mode) in [
            ("vanilla_plus", OdMode::VanillaPlus),
            ("Vanilla+", OdMode::VanillaPlus),
            (" full_overhaul ", OdMode::FullOverhaul),
            ("FULL_OVERHAUL", OdMode::FullOverhaul),
        ] {
            let (_, c) = session_config_from_env(env(&[
                (PRESET_ENV, "v4_2a"),
                (OD_PERSIST_ENV, "1"),
                (OD_MODE_ENV, v),
            ]))
            .unwrap();
            assert!(c.od_persist);
            assert_eq!(c.od_mode, mode, "{v}");
        }
        let (_, c) = session_config_from_env(env(&[(OD_PERSIST_ENV, "0")])).unwrap();
        assert!(!c.od_persist);
        assert_eq!(
            session_config_from_env(env(&[(OD_MODE_ENV, "full_overhaul")])),
            Err(EnvConfigError::OdModeWithoutOdPersist)
        );
        assert_eq!(
            session_config_from_env(env(&[(OD_PERSIST_ENV, "1"), (OD_MODE_ENV, "full")])),
            Err(EnvConfigError::BadOdMode("full".into()))
        );
        // Shadow mode + detour ratio: opt-in, need SC13_OD_PERSIST=1.
        let (_, c) =
            session_config_from_env(env(&[(OD_PERSIST_ENV, "1"), (OD_SHADOW_ENV, "1")])).unwrap();
        assert!(c.od_persist && c.od_shadow);
        assert_eq!(
            c.od_detour_ratio,
            crate::od_persist::DEFAULT_MAX_DETOUR_RATIO
        );
        let (_, c) = session_config_from_env(env(&[])).unwrap();
        assert!(!c.od_shadow, "shadow off by default");
        assert_eq!(
            session_config_from_env(env(&[(OD_SHADOW_ENV, "1")])),
            Err(EnvConfigError::OdOptionWithoutOdPersist(OD_SHADOW_ENV))
        );
        let (_, c) = session_config_from_env(env(&[
            (OD_PERSIST_ENV, "1"),
            (OD_DETOUR_RATIO_ENV, " 1.2 "),
        ]))
        .unwrap();
        assert_eq!(c.od_detour_ratio, 1.2);
        for bad in ["0.9", "11", "nan", "x", "inf"] {
            assert_eq!(
                session_config_from_env(env(&[(OD_PERSIST_ENV, "1"), (OD_DETOUR_RATIO_ENV, bad)])),
                Err(EnvConfigError::BadOdDetourRatio(bad.into())),
                "{bad}"
            );
        }
        assert_eq!(
            session_config_from_env(env(&[(OD_DETOUR_RATIO_ENV, "1.5")])),
            Err(EnvConfigError::OdOptionWithoutOdPersist(
                OD_DETOUR_RATIO_ENV
            ))
        );
        for bad in ["true", "yes", "2", ""] {
            assert_eq!(
                session_config_from_env(env(&[(OD_PERSIST_ENV, bad)])),
                Err(EnvConfigError::BadToggle {
                    var: OD_PERSIST_ENV,
                    value: bad.into(),
                })
            );
        }
    }

    #[test]
    fn od_steer_env_is_strict_and_defaults_on() {
        fn env<'a>(pairs: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<String> + 'a {
            move |k| {
                pairs
                    .iter()
                    .find(|(n, _)| *n == k)
                    .map(|(_, v)| (*v).to_owned())
            }
        }
        let (_, c) = session_config_from_env(env(&[(OD_PERSIST_ENV, "1")])).unwrap();
        assert!(c.od_steer, "PickNext steering on by default");
        let (_, c) = session_config_from_env(env(&[])).unwrap();
        assert!(c.od_steer);
        let (_, c) =
            session_config_from_env(env(&[(OD_PERSIST_ENV, "1"), (OD_STEER_ENV, " 0 ")])).unwrap();
        assert!(c.od_persist && !c.od_steer);
        let (_, c) =
            session_config_from_env(env(&[(OD_PERSIST_ENV, "1"), (OD_STEER_ENV, "1")])).unwrap();
        assert!(c.od_steer);
        assert_eq!(
            session_config_from_env(env(&[(OD_STEER_ENV, "0")])),
            Err(EnvConfigError::OdOptionWithoutOdPersist(OD_STEER_ENV))
        );
        for bad in ["true", "off", "2", ""] {
            assert_eq!(
                session_config_from_env(env(&[(OD_PERSIST_ENV, "1"), (OD_STEER_ENV, bad)])),
                Err(EnvConfigError::BadToggle {
                    var: OD_STEER_ENV,
                    value: bad.into(),
                })
            );
        }
    }

    /// §36.31: `env` with the switch (owned pairs, any number).
    fn step_fix_env(
        pairs: &[(&str, &str)],
    ) -> Result<(Preset, SessionConfig, crate::step_fix::StepFix), EnvConfigError> {
        let pairs: Vec<(String, String)> = pairs
            .iter()
            .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
            .collect();
        session_config_and_step_fix_from_env(move |k| {
            pairs.iter().find(|(n, _)| n == k).map(|(_, v)| v.clone())
        })
    }

    /// §36.31: each level gives exactly the session of the individual
    /// variables, on every preset and with other settings the resolved
    /// settings allow; `off` and unset give the session without the switch.
    #[test]
    fn env_step_fix_levels_are_the_individual_variables() {
        use crate::car_step::{CAR_STEP_FLOOR_FPS_ENV as FL, CAR_STEP_MAX_ENV as M};
        use crate::leader_credit::LEADER_CREDIT_ENV as L;
        use crate::micro_step::{
            MICRO_RULES_ENV as MR, MICRO_START_ENV as MS, MICRO_STEP_ENV as MI,
        };
        use crate::step_fix::{STEP_FIX_ENV as F, StepFix, StepFixLevel};
        let individual: [(&str, Vec<(&str, &str)>); 5] = [
            ("off", vec![]),
            ("credit", vec![(L, "1")]),
            ("budget", vec![(L, "1"), (M, "0.0111"), (FL, "30")]),
            ("fixed", vec![(L, "1"), (M, "0.0111")]),
            (
                "helper",
                vec![
                    (MI, "0.0125"),
                    (MS, "1"),
                    (
                        MR,
                        "gen,path,other,flags,predict,lane,lanelead,startpredict,boxexact,arrive",
                    ),
                ],
            ),
        ];
        // Other settings the resolved settings allow, with every level.
        let others: [Vec<(&str, &str)>; 9] = [
            vec![],
            vec![(crate::frame_cap::FRAME_CAP_FPS_ENV, "30")],
            vec![(SPEED_MULT_ENV, "4")],
            vec![(crate::leader_credit::LEADER_CREDIT_VERIFY_ENV, "1")],
            vec![(crate::leader_credit::LEADER_CREDIT_MODE_ENV, "floor")],
            vec![
                (crate::alt_block::ALT_BLOCK_MIN_ENV, "30"),
                (crate::leader_credit::LEADER_CREDIT_ALT_ENV, "0"),
            ],
            vec![(crate::horizon::HORIZON_FACTOR_ENV, "0.5")],
            vec![(crate::crossing::CROSSING_COUNT_ENV, "1")],
            vec![(crate::fast_step::FAST_CURVE_TABLE_ENV, "on")],
        ];
        let mut compared = 0;
        for preset in [
            None,
            Some("v4"),
            Some("v4_2a"),
            Some("v4_2b"),
            Some("vanilla"),
        ] {
            for other in &others {
                for (level, vars) in &individual {
                    let mut with_level: Vec<(&str, &str)> = other.clone();
                    let mut with_vars: Vec<(&str, &str)> = other.clone();
                    if let Some(p) = preset {
                        with_level.push((PRESET_ENV, p));
                        with_vars.push((PRESET_ENV, p));
                    }
                    with_level.push((F, level));
                    with_vars.extend(vars.iter().copied());
                    let a = step_fix_env(&with_level);
                    let b = step_fix_env(&with_vars);
                    let label = format!("{preset:?} {other:?} {level}");
                    match (a, b) {
                        (Ok((pa, ca, fa)), Ok((pb, cb, fb))) => {
                            assert_eq!((pa, ca), (pb, cb), "{label}");
                            assert_eq!(fb.level, StepFixLevel::Off, "{label}");
                            assert_eq!(fb.line(&cb), None, "{label}");
                            assert_eq!(fa.level, StepFixLevel::parse(level).unwrap());
                            assert_eq!(ca.is_pure_vanilla(), cb.is_pure_vanilla(), "{label}");
                            if *level != "off" {
                                assert!(!ca.is_pure_vanilla(), "{label}");
                            }
                            if *level == "helper" {
                                // §36.53: the micro step, no credit, no
                                // car step of the level.
                                assert!(ca.micro.changes_game(), "{label}");
                                assert!(!ca.leader.requested, "{label}");
                                assert_eq!(ca.car_step.mode, cb.car_step.mode);
                                assert_eq!(ca.car_step.floor_fps, None, "{label}");
                            } else if *level != "off" {
                                assert!(ca.leader.changes_game(), "{label}");
                                assert!(!ca.micro.requested(), "{label}");
                            }
                            // The same as the old entry point, too.
                            let old = session_config_from_env(|k| {
                                with_level
                                    .iter()
                                    .find(|(n, _)| *n == k)
                                    .map(|(_, v)| (*v).to_owned())
                            })
                            .unwrap();
                            assert_eq!(old, (pa, ca), "{label}");
                            compared += 1;
                        }
                        // The leader rows need a credit: both sides
                        // reject `off` and `helper` (no credit) with the
                        // same error, not wrapped (the level set nothing
                        // the leader parser read).
                        (Err(ea), Err(eb)) => {
                            assert!(*level == "off" || *level == "helper", "{label}: {ea}");
                            assert_eq!(ea, eb, "{label}");
                        }
                        (a, b) => panic!("{label}: {a:?} vs {b:?}"),
                    }
                }
            }
        }
        // 5 presets x 9 rows x 5 levels, less `off` and `helper` on the
        // three leader rows (verify, mode, alt: valid only with a credit).
        assert_eq!(compared, 5 * 9 * 5 - 5 * 3 * 2);
        // The values, once by name.
        let (_, c, _) = step_fix_env(&[(PRESET_ENV, "vanilla"), (F, "budget")]).unwrap();
        assert_eq!(
            c.car_step.mode,
            Some(crate::car_step::CarStepMode::MaxStep(0.0111))
        );
        // §36.38: the floor, no share.
        assert_eq!(c.car_step.share, None);
        assert_eq!(c.car_step.floor_fps, Some(30));
        assert!(c.leader.requested && c.leader.c == 1.0);
        assert_eq!(c.leader, {
            let mut l = crate::leader_credit::LeaderCreditConfig::OFF;
            l.requested = true;
            l.c = 1.0;
            l
        });
        // `off` and unset: the session without the switch, on a vanilla
        // preset still pure vanilla.
        let (_, c, f) = step_fix_env(&[(PRESET_ENV, "vanilla"), (F, " OFF ")]).unwrap();
        assert_eq!(c, SessionConfig::vanilla());
        assert!(c.is_pure_vanilla());
        assert_eq!(f.line(&c), None);
        let (_, c, f) = step_fix_env(&[(PRESET_ENV, "vanilla")]).unwrap();
        assert_eq!((c, f), (SessionConfig::vanilla(), StepFix::OFF));
        assert_eq!(f.line(&c), None);
        // Case and whitespace.
        let (_, a, _) = step_fix_env(&[(F, "  Budget\t")]).unwrap();
        let (_, b, _) = step_fix_env(&[(F, "budget")]).unwrap();
        assert_eq!(a, b);
    }

    /// §36.31: an explicitly set variable wins over the level for its one
    /// value; the session is then the session of the variables as set.
    #[test]
    fn env_step_fix_explicit_variables_win() {
        use crate::car_step::{
            CAR_STEP_FLOOR_FPS_ENV as FL, CAR_STEP_MAX_ENV as M, CAR_STEP_SHARE_ENV as S,
            CAR_STEP_SPLIT_ENV, CarStepMode,
        };
        use crate::leader_credit::LEADER_CREDIT_ENV as L;
        use crate::step_fix::{Part, STEP_FIX_ENV as F};
        use crate::substep_skip::CAR_STEP_CULL_COUNT_ENV;
        let same = |with_level: &[(&str, &str)], vars: &[(&str, &str)]| {
            let (pa, ca, fa) = step_fix_env(with_level).unwrap();
            let (pb, cb, _) = step_fix_env(vars).unwrap();
            assert_eq!((pa, ca), (pb, cb), "{with_level:?}");
            (ca, fa)
        };
        // budget + SC13_CAR_STEP_SHARE=0.4: the share 0.4 and the floor 30
        // both apply (§36.38).
        let (c, f) = same(
            &[(F, "budget"), (S, "0.4")],
            &[(L, "1"), (M, "0.0111"), (S, "0.4"), (FL, "30")],
        );
        assert_eq!(c.car_step.share, Some(0.4));
        assert_eq!(c.car_step.floor_fps, Some(30));
        assert!(
            f.is_explicit(Part::Share) && f.from_level(Part::Max) && f.from_level(Part::Credit)
        );
        assert!(f.from_level(Part::Floor));
        // budget + SC13_CAR_STEP_FLOOR_FPS=30: the floor is 30.
        let (c, f) = same(
            &[(F, "budget"), (FL, " 30 ")],
            &[(L, "1"), (M, "0.0111"), (FL, "30")],
        );
        assert_eq!(c.car_step.floor_fps, Some(30));
        assert!(f.is_explicit(Part::Floor) && !f.from_level(Part::Floor));
        // fixed + SC13_CAR_STEP_FLOOR_FPS=90: a floor without the level's.
        let (c, _) = same(
            &[(F, "fixed"), (FL, "90")],
            &[(L, "1"), (M, "0.0111"), (FL, "90")],
        );
        assert_eq!(c.car_step.floor_fps, Some(90));
        // budget + SC13_LEADER_CREDIT=probe: the credit is the probe.
        let (c, _) = same(
            &[(F, "budget"), (L, "probe")],
            &[(L, "probe"), (M, "0.0111"), (FL, "30")],
        );
        assert!(c.leader.requested && c.leader.c == 0.0 && !c.leader.changes_game());
        assert!(!c.is_pure_vanilla(), "the max still splits");
        // budget + SC13_CAR_STEP_MAX=0.02: the max is 0.02.
        let (c, _) = same(
            &[(F, "budget"), (M, "0.02")],
            &[(L, "1"), (M, "0.02"), (FL, "30")],
        );
        assert_eq!(c.car_step.mode, Some(CarStepMode::MaxStep(0.02)));
        // fixed + SC13_LEADER_CREDIT=0.5, credit + SC13_CAR_STEP_MAX,
        // fixed + an explicit share (= a budget at that share).
        same(&[(F, "fixed"), (L, "0.5")], &[(L, "0.5"), (M, "0.0111")]);
        same(&[(F, "credit"), (M, "0.02")], &[(L, "1"), (M, "0.02")]);
        same(
            &[(F, "fixed"), (S, "0.4")],
            &[(L, "1"), (M, "0.0111"), (S, "0.4")],
        );
        // All four explicit: the level adds nothing.
        same(
            &[
                (F, "budget"),
                (L, "0.5"),
                (M, "0.05"),
                (S, "0.5"),
                (FL, "45"),
            ],
            &[(L, "0.5"), (M, "0.05"), (S, "0.5"), (FL, "45")],
        );
        // credit + probe on the vanilla preset: the probe session, which is
        // pure vanilla (the one level combination that is).
        let (c, _) = same(
            &[(PRESET_ENV, "vanilla"), (F, "credit"), (L, "probe")],
            &[(PRESET_ENV, "vanilla"), (L, "probe")],
        );
        assert!(c.is_pure_vanilla());
        // Settings outside the three that the resolved settings allow.
        // fixed + SC13_CAR_STEP_SPLIT=2: the max wins over the split, as
        // with the variables.
        let (c, _) = same(
            &[(F, "fixed"), (CAR_STEP_SPLIT_ENV, "2")],
            &[(L, "1"), (M, "0.0111"), (CAR_STEP_SPLIT_ENV, "2")],
        );
        assert_eq!(c.car_step.mode, Some(CarStepMode::MaxStep(0.0111)));
        same(
            &[(F, "credit"), (CAR_STEP_SPLIT_ENV, "1")],
            &[(L, "1"), (CAR_STEP_SPLIT_ENV, "1")],
        );
        same(
            &[(F, "budget"), (CAR_STEP_CULL_COUNT_ENV, "1")],
            &[
                (L, "1"),
                (M, "0.0111"),
                (FL, "30"),
                (CAR_STEP_CULL_COUNT_ENV, "1"),
            ],
        );
    }

    /// §36.53: `helper` gives exactly the session of the three micro-step
    /// variables typed out, which is not pure vanilla; an explicit
    /// micro-step variable wins for its one value.
    #[test]
    fn env_step_fix_helper() {
        use crate::micro_step::{
            MICRO_RULES_ENV as MR, MICRO_START_ENV as MS, MICRO_STEP_ENV as MI, MicroMode,
            StartMode,
        };
        use crate::step_fix::{LEVEL_RULES, Part, STEP_FIX_ENV as F, StepFixLevel};
        let same = |with_level: &[(&str, &str)], vars: &[(&str, &str)]| {
            let (pa, ca, fa) = step_fix_env(with_level).unwrap();
            let (pb, cb, fb) = step_fix_env(vars).unwrap();
            assert_eq!((pa, ca), (pb, cb), "{with_level:?}");
            assert_eq!(fa.level, StepFixLevel::Helper);
            assert_eq!(fb.level, StepFixLevel::Off);
            (ca, fa)
        };
        let typed = [
            (MI, "0.0125"),
            (MS, "1"),
            (
                MR,
                "gen,path,other,flags,predict,lane,lanelead,startpredict,boxexact,arrive",
            ),
        ];
        let (c, f) = same(&[(PRESET_ENV, "vanilla"), (F, "helper")], &{
            let mut v = vec![(PRESET_ENV, "vanilla")];
            v.extend(typed);
            v
        });
        assert!(!c.is_pure_vanilla());
        assert_ne!(c, SessionConfig::vanilla());
        assert_eq!(c.micro.mode, MicroMode::On);
        assert_eq!(c.micro.target.to_bits(), 0.0125f32.to_bits());
        assert_eq!(c.micro.start, StartMode::On);
        assert_eq!(
            Ok(c.micro.rules),
            crate::micro_step::parse_rules(LEVEL_RULES)
        );
        assert!(!c.micro.horizon && !c.micro.history);
        // Nothing else of the level: no credit, no car step, no floor.
        assert_eq!(c.leader, crate::leader_credit::LeaderCreditConfig::OFF);
        assert_eq!(c.car_step, SessionConfig::vanilla().car_step);
        assert!(Part::MICRO.iter().all(|p| f.from_level(*p)));
        // On the default preset too.
        same(&[(F, "Helper")], &typed);
        // An explicit rule list wins.
        let (c, f) = same(
            &[(F, "helper"), (MR, "gen,path,flags")],
            &[(MI, "0.0125"), (MS, "1"), (MR, "gen,path,flags")],
        );
        assert_eq!(c.micro.rules, crate::micro_step::RULES_DEFAULT);
        assert!(f.is_explicit(Part::MicroRules) && !f.from_level(Part::MicroRules));
        // An explicit small step, an explicit start.
        same(
            &[(F, "helper"), (MI, "0.0111")],
            &[(MI, "0.0111"), (MS, "1"), (MR, LEVEL_RULES)],
        );
        let (c, _) = same(
            &[(F, "helper"), (MS, "off")],
            &[(MI, "0.0125"), (MR, LEVEL_RULES)],
        );
        assert_eq!(c.micro.start, StartMode::Off);
        // count with a counted start: pure vanilla again (count only).
        let (c, _) = same(
            &[
                (PRESET_ENV, "vanilla"),
                (F, "helper"),
                (MI, "count"),
                (MS, "count"),
            ],
            &[
                (PRESET_ENV, "vanilla"),
                (MI, "count"),
                (MS, "count"),
                (MR, LEVEL_RULES),
            ],
        );
        assert!(c.is_pure_vanilla());
        // With the probe (not a strength above 0), an explicit car step
        // (the crossing headway needs its hook), the crossing headway and
        // the history.
        let (c, _) = same(
            &[
                (F, "helper"),
                (crate::car_step::CAR_STEP_MAX_ENV, "0.0125"),
                (crate::leader_credit::LEADER_CREDIT_ENV, "probe"),
                (crate::crossing::CROSSING_COUNT_ENV, "1"),
                (crate::crossing::headway::CROSSING_HEADWAY_ENV, "1"),
                (crate::micro_step::history::MICRO_HISTORY_ENV, "1"),
            ],
            &[
                (MI, "0.0125"),
                (MS, "1"),
                (MR, LEVEL_RULES),
                (crate::car_step::CAR_STEP_MAX_ENV, "0.0125"),
                (crate::leader_credit::LEADER_CREDIT_ENV, "probe"),
                (crate::crossing::CROSSING_COUNT_ENV, "1"),
                (crate::crossing::headway::CROSSING_HEADWAY_ENV, "1"),
                (crate::micro_step::history::MICRO_HISTORY_ENV, "1"),
            ],
        );
        assert!(c.micro.history && c.crossing.headway && !c.leader.changes_game());
    }

    /// §36.53: the combinations with `helper` that the micro step rejects,
    /// verbatim. Each is rejected exactly as the three variables typed out
    /// are (the inner error is the same), and the message names
    /// `SC13_STEP_FIX` and the micro-step variables the level set. Rules
    /// that read none of them are not wrapped; the other levels' micro-step
    /// refusals are as before.
    #[test]
    fn env_step_fix_helper_rejected_combinations() {
        use crate::car_step::CAR_STEP_MAX_ENV as M;
        use crate::leader_credit::LEADER_CREDIT_ENV as L;
        use crate::micro_step::{
            MICRO_RULES_ENV as MR, MICRO_START_ENV as MS, MICRO_STEP_ENV as MI,
        };
        use crate::step_fix::{LEVEL_RULES, STEP_FIX_ENV as F};
        type Pairs<'a> = Vec<(&'a str, &'a str)>;
        // (the settings besides the level, the message with the level)
        let cases: [(Pairs, &str); 10] = [
            (
                vec![(L, "1")],
                "SC13_MICRO_STEP=\"0.0125\": not valid with SC13_LEADER_CREDIT at a strength above 0 (the credit moves a helped follower's leader wall to the leader's end-of-step position; SPEC_MICRO_STEP 4) (SC13_MICRO_STEP=0.0125, SC13_MICRO_START=1, SC13_MICRO_RULES=gen,path,other,flags,predict,lane,lanelead,startpredict,boxexact,arrive set by SC13_STEP_FIX=helper)",
            ),
            (
                vec![(L, "0.5")],
                "SC13_MICRO_STEP=\"0.0125\": not valid with SC13_LEADER_CREDIT at a strength above 0 (the credit moves a helped follower's leader wall to the leader's end-of-step position; SPEC_MICRO_STEP 4) (SC13_MICRO_STEP=0.0125, SC13_MICRO_START=1, SC13_MICRO_RULES=gen,path,other,flags,predict,lane,lanelead,startpredict,boxexact,arrive set by SC13_STEP_FIX=helper)",
            ),
            (
                vec![
                    (M, "0.0125"),
                    (crate::two_rate::CAR_STEP_TWO_RATE_ENV, "queue"),
                ],
                "SC13_MICRO_STEP=\"0.0125\": not valid with SC13_CAR_STEP_TWO_RATE (two-rate stepping swaps h around the integrator and owns the horizon call 0x735ecc) (SC13_MICRO_STEP=0.0125, SC13_MICRO_START=1, SC13_MICRO_RULES=gen,path,other,flags,predict,lane,lanelead,startpredict,boxexact,arrive set by SC13_STEP_FIX=helper)",
            ),
            (
                vec![(M, "0.0125"), (crate::car_sleep::CAR_STEP_SLEEP_ENV, "c")],
                "SC13_MICRO_STEP=\"0.0125\": not valid with SC13_CAR_STEP_SLEEP (both change which cars the speed update 0x733ada sees; the sleep also owns the horizon call 0x735ecc) (SC13_MICRO_STEP=0.0125, SC13_MICRO_START=1, SC13_MICRO_RULES=gen,path,other,flags,predict,lane,lanelead,startpredict,boxexact,arrive set by SC13_STEP_FIX=helper)",
            ),
            (
                vec![
                    (M, "0.0125"),
                    (crate::substep_probe::CAR_STEP_PART_TIME_ENV, "1"),
                ],
                "SC13_MICRO_STEP=\"0.0125\": not valid with SC13_CAR_STEP_PART_TIME (the leader rows count only when written in this car sub-step; the sub-step serial is kept at the pre-pass call #6 0x7360b7, where the part timers put their own stub) (SC13_MICRO_STEP=0.0125, SC13_MICRO_START=1, SC13_MICRO_RULES=gen,path,other,flags,predict,lane,lanelead,startpredict,boxexact,arrive set by SC13_STEP_FIX=helper)",
            ),
            (
                vec![(MI, "off")],
                "SC13_MICRO_START=\"1\": only with SC13_MICRO_STEP (count or a small step) (SC13_MICRO_START=1, SC13_MICRO_RULES=gen,path,other,flags,predict,lane,lanelead,startpredict,boxexact,arrive set by SC13_STEP_FIX=helper)",
            ),
            (
                vec![(MI, "count")],
                "SC13_MICRO_START=\"1\": 1 needs SC13_MICRO_STEP at a small step (with SC13_MICRO_STEP=count use SC13_MICRO_START=count) (SC13_MICRO_START=1, SC13_MICRO_RULES=gen,path,other,flags,predict,lane,lanelead,startpredict,boxexact,arrive set by SC13_STEP_FIX=helper)",
            ),
            (
                vec![(MR, "gen,lower")],
                "SC13_MICRO_RULES=\"gen,lower\": lower is retired (it failed the image check of 2877e6a: a leader that starts a lane change in this sub-step can travel less than the bound; replaced by predict) (SC13_MICRO_STEP=0.0125, SC13_MICRO_START=1 set by SC13_STEP_FIX=helper)",
            ),
            (
                vec![(MR, "gen,noline,redline")],
                "SC13_MICRO_RULES=\"gen,noline,redline\": redline and noline together are refused (noline leaves every line-bound car to the game; redline helps the ones the stop query 0x730176 found at a red light) (SC13_MICRO_STEP=0.0125, SC13_MICRO_START=1 set by SC13_STEP_FIX=helper)",
            ),
            (
                vec![(MR, "path")],
                "SC13_MICRO_RULES=\"path\": path, other, predict, lane, lanelead, startpredict and why need gen (they act only on rows dated by the sub-step serial) (SC13_MICRO_STEP=0.0125, SC13_MICRO_START=1 set by SC13_STEP_FIX=helper)",
            ),
        ];
        // The three variables typed out, with `x` overriding.
        let typed = |x: &Pairs<'static>| -> Pairs<'static> {
            let mut b: Pairs = vec![(MI, "0.0125"), (MS, "1"), (MR, LEVEL_RULES)];
            for (k, v) in x {
                match b.iter_mut().find(|(n, _)| n == k) {
                    Some(e) => e.1 = v,
                    None => b.push((k, v)),
                }
            }
            b
        };
        for (x, msg) in &cases {
            let mut with_level = vec![(F, "helper")];
            with_level.extend(x.iter().copied());
            let a = step_fix_env(&with_level).unwrap_err();
            let b = step_fix_env(&typed(x)).unwrap_err();
            assert_eq!(a.to_string(), *msg, "{with_level:?}");
            match &a {
                EnvConfigError::FromStepFix { inner, .. } => assert_eq!(**inner, b),
                other => panic!("not wrapped: {other:?}"),
            }
            assert!(matches!(b, EnvConfigError::BadMicro(_)), "{b:?}");
            assert!(msg.starts_with(&b.to_string()), "{b}");
        }
        // Rules that read no value of the level are not wrapped.
        for (pairs, msg) in [
            (
                vec![
                    (F, "helper"),
                    (crate::micro_step::history::MICRO_HISTORY_ENV, "1"),
                ],
                "SC13_MICRO_HISTORY=\"1\": needs SC13_CROSSING_COUNT=1 and SC13_CROSSING_HEADWAY=1 (the history is read at the crossing, by the headway's class on the frame clock)",
            ),
            (
                vec![
                    (F, "helper"),
                    (crate::substep_probe::CAR_STEP_PART_TIME_ENV, "1"),
                ],
                "SC13_CAR_STEP_PART_TIME=\"1\": the sub-step instruments need the car step hook (SC13_CAR_STEP_SPLIT or SC13_CAR_STEP_MAX)",
            ),
            (
                vec![(F, "helper"), (MI, "0.0125"), (MS, "1"), (MR, "gen,lower")],
                "SC13_MICRO_RULES=\"gen,lower\": lower is retired (it failed the image check of 2877e6a: a leader that starts a lane change in this sub-step can travel less than the bound; replaced by predict)",
            ),
            // A micro step the user sets with another level: as before.
            (
                vec![(F, "credit"), (L, "probe"), (MI, "0.2")],
                "SC13_MICRO_STEP=\"0.2\": expected off, count or a small step in (0, 0.1]",
            ),
        ] {
            let e = step_fix_env(&pairs).unwrap_err();
            assert!(!matches!(e, EnvConfigError::FromStepFix { .. }), "{e}");
            assert_eq!(e.to_string(), msg);
        }
        // The credit of the other levels with an explicit micro step: the
        // message names the credit only, as before.
        for level in ["credit", "budget", "fixed"] {
            let e = step_fix_env(&[(F, level), (MI, "0.0125")]).unwrap_err();
            assert_eq!(
                e.to_string(),
                format!(
                    "SC13_MICRO_STEP=\"0.0125\": not valid with SC13_LEADER_CREDIT at a strength above 0 (the credit moves a helped follower's leader wall to the leader's end-of-step position; SPEC_MICRO_STEP 4) (SC13_LEADER_CREDIT=1 set by SC13_STEP_FIX={level})"
                )
            );
        }
    }

    /// §36.31: the combinations the existing rules reject. Each is
    /// rejected exactly as the individual variables are (the inner error is
    /// the same), and the message names `SC13_STEP_FIX` as the source of
    /// the values the level set.
    #[test]
    fn env_step_fix_rejected_combinations() {
        use crate::car_step::{
            CAR_STEP_EXTRA_ENV as X, CAR_STEP_FLOOR_FPS_ENV as FL, CAR_STEP_MAX_ENV as M,
            CAR_STEP_SHARE_ENV as S, CAR_STEP_SPLIT_ENV as SP,
        };
        use crate::leader_credit::{LEADER_CREDIT_ALT_ENV as LA, LEADER_CREDIT_ENV as L};
        use crate::step_fix::STEP_FIX_ENV as F;
        use crate::vehicle_split::VEHICLE_UPDATE_SPLIT_ENV as V;
        // (with the level, the same with the individual variables, the
        // message with the level)
        type Pairs<'a> = Vec<(&'a str, &'a str)>;
        let cases: [(Pairs, Pairs, &str); 11] = [
            (
                vec![(F, "budget"), (SP, "2")],
                vec![(L, "1"), (M, "0.0111"), (FL, "30"), (SP, "2")],
                "SC13_CAR_STEP_FLOOR_FPS=\"30\": not valid with SC13_CAR_STEP_SPLIT; a floor needs SC13_CAR_STEP_MAX alone (SC13_CAR_STEP_MAX=0.0111, SC13_CAR_STEP_FLOOR_FPS=30 set by SC13_STEP_FIX=budget)",
            ),
            (
                vec![(F, "budget"), (SP, "1")],
                vec![(L, "1"), (M, "0.0111"), (FL, "30"), (SP, "1")],
                "SC13_CAR_STEP_FLOOR_FPS=\"30\": not valid with SC13_CAR_STEP_SPLIT; a floor needs SC13_CAR_STEP_MAX alone (SC13_CAR_STEP_MAX=0.0111, SC13_CAR_STEP_FLOOR_FPS=30 set by SC13_STEP_FIX=budget)",
            ),
            (
                vec![(F, "budget"), (X, "2")],
                vec![(L, "1"), (M, "0.0111"), (FL, "30"), (X, "2")],
                "SC13_CAR_STEP_EXTRA=\"2\": not valid with SC13_CAR_STEP_MAX; extra sub-steps go with SC13_CAR_STEP_SPLIT or alone (SC13_CAR_STEP_MAX=0.0111, SC13_CAR_STEP_FLOOR_FPS=30 set by SC13_STEP_FIX=budget)",
            ),
            (
                vec![(F, "fixed"), (X, "1")],
                vec![(L, "1"), (M, "0.0111"), (X, "1")],
                "SC13_CAR_STEP_EXTRA=\"1\": not valid with SC13_CAR_STEP_MAX; extra sub-steps go with SC13_CAR_STEP_SPLIT or alone (SC13_CAR_STEP_MAX=0.0111 set by SC13_STEP_FIX=fixed)",
            ),
            (
                vec![(F, "budget"), (V, "2")],
                vec![(L, "1"), (M, "0.0111"), (FL, "30"), (V, "2")],
                "SC13_VEHICLE_UPDATE_SPLIT=2 with car step max 0.0111: one experiment at a time (allowed with SC13_CAR_STEP_SPLIT=1 only) (SC13_CAR_STEP_MAX=0.0111 set by SC13_STEP_FIX=budget)",
            ),
            (
                vec![(F, "fixed"), (V, "3")],
                vec![(L, "1"), (M, "0.0111"), (V, "3")],
                "SC13_VEHICLE_UPDATE_SPLIT=3 with car step max 0.0111: one experiment at a time (allowed with SC13_CAR_STEP_SPLIT=1 only) (SC13_CAR_STEP_MAX=0.0111 set by SC13_STEP_FIX=fixed)",
            ),
            (
                vec![(F, "budget"), (S, "0.95")],
                vec![(L, "1"), (M, "0.0111"), (S, "0.95"), (FL, "30")],
                "SC13_CAR_STEP_SHARE=\"0.95\": expected a number in [0.05, 0.9] (SC13_CAR_STEP_MAX=0.0111, SC13_CAR_STEP_FLOOR_FPS=30 set by SC13_STEP_FIX=budget)",
            ),
            (
                vec![(F, "budget"), (M, "0.2")],
                vec![(L, "1"), (M, "0.2"), (FL, "30")],
                "SC13_CAR_STEP_MAX=\"0.2\": expected a number in (0, 0.1] (SC13_CAR_STEP_FLOOR_FPS=30 set by SC13_STEP_FIX=budget)",
            ),
            (
                vec![(F, "budget"), (FL, "300")],
                vec![(L, "1"), (M, "0.0111"), (FL, "300")],
                "SC13_CAR_STEP_FLOOR_FPS=\"300\": expected an integer in [10, 240] (SC13_CAR_STEP_MAX=0.0111 set by SC13_STEP_FIX=budget)",
            ),
            (
                vec![(F, "credit"), (LA, "0")],
                vec![(L, "1"), (LA, "0")],
                "SC13_LEADER_CREDIT_ALT=\"0\": valid only with SC13_ALT_BLOCK_MIN (SC13_LEADER_CREDIT=1 set by SC13_STEP_FIX=credit)",
            ),
            (
                vec![
                    (F, "fixed"),
                    (L, "probe"),
                    (crate::alt_block::ALT_BLOCK_MIN_ENV, "30"),
                    (LA, "0"),
                ],
                vec![
                    (L, "probe"),
                    (M, "0.0111"),
                    (crate::alt_block::ALT_BLOCK_MIN_ENV, "30"),
                    (LA, "0"),
                ],
                "SC13_LEADER_CREDIT_ALT=\"0\": valid only with SC13_LEADER_CREDIT at a strength above 0 (probe is never alternated)",
            ),
        ];
        for (with_level, vars, msg) in &cases {
            let a = step_fix_env(with_level).unwrap_err();
            let b = step_fix_env(vars).unwrap_err();
            assert_eq!(a.to_string(), *msg, "{with_level:?}");
            match &a {
                EnvConfigError::FromStepFix { inner, .. } => assert_eq!(**inner, b),
                _ => assert_eq!(a, b, "not wrapped: the level set nothing this rule read"),
            }
            assert!(
                b.to_string() == *msg || msg.starts_with(&b.to_string()),
                "{b}"
            );
        }
        // Rules on the user's own variables are not wrapped.
        for (pairs, msg) in [
            (
                vec![(F, "credit"), (S, "0.3")],
                "SC13_CAR_STEP_SHARE=\"0.3\": a time budget needs SC13_CAR_STEP_MAX, which is not set",
            ),
            (
                vec![(F, "budget"), (L, "2")],
                "SC13_LEADER_CREDIT=\"2\": expected a strength in (0, 1] or probe",
            ),
            (
                vec![(F, "credit"), (FL, "30")],
                "SC13_CAR_STEP_FLOOR_FPS=\"30\": a floor needs SC13_CAR_STEP_MAX, which is not set",
            ),
        ] {
            let e = step_fix_env(&pairs).unwrap_err();
            assert!(!matches!(e, EnvConfigError::FromStepFix { .. }), "{e}");
            assert_eq!(e.to_string(), msg);
        }
        // A bad level rejects the whole environment.
        for bad in ["on", "", "2", "budget fixed", "max"] {
            let e = step_fix_env(&[(PRESET_ENV, "vanilla"), (F, bad)]).unwrap_err();
            assert!(matches!(e, EnvConfigError::BadStepFix(_)), "{bad:?}");
            assert_eq!(
                e.to_string(),
                format!("SC13_STEP_FIX={bad:?}: expected off, credit, budget, fixed or helper")
            );
            assert!(session_config_from_env(|k| { (k == F).then(|| bad.to_owned()) }).is_err());
        }
    }
}
