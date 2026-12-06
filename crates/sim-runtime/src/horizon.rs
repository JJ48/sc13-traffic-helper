//! §36.23 horizon: the braking reach with the travel term of a reference
//! step (`SC13_HORIZON_FACTOR` / `SC13_HORIZON_STEP`, `SC13_HORIZON_READERS`),
//! and the §36.25 in-run experiment (`SC13_HORIZON_GROUPS`,
//! `SC13_GROUP_SPEED`).
//!
//! **Background.** In the pre-pass `0x735d90` of every car sub-step the
//! game writes each car's horizon once (`0x72e2c0`, store at `0x72e36b`),
//! in this exact single-precision order [V]:
//!
//! ```text
//! step = h * min(accel*h + v, vmax)          ; the left value when <= vmax or unordered
//! H    = ((((invDecel * v) * v) * 0.5) + step) + G + L      → [A+0x164]
//! ```
//!
//! `[A+0x164]` is then the reach of the car's own look-aheads (the curve /
//! zone-speed look-ahead `0x71f530`, the stop-line walk `0x72fbc0`), of the
//! following tests, and of other cars' merge and conflict tests. The step
//! term is one step of the car's own travel, so a bigger step makes every
//! free-flowing car brake earlier.
//!
//! **What this module does.** `H'` is the full recompute of `H` in the
//! game's order with a reference step `h_r` in place of `h`, written only
//! after an exact self-test: the same recompute with the real `h` must be
//! BIT-EQUAL to the stored `[A+0x164]`. With `h_r = h` the result is the
//! game's own value, so `SC13_HORIZON_FACTOR=1` is a live self-test.
//!
//! - Reader `all` (stage 1, a diagnostic): after `0x72e2c0` returns at the
//!   pre-pass calls `0x735e29` / `0x735ecc`, `H'` replaces `H` for every
//!   reader of the sub-step.
//! - Readers `curve` / `stopline` (the candidate fix): the horizon is
//!   swapped to `H'` around ONE reader's call and restored after it, so
//!   other cars' tests and the following tests keep the game's value.
//!   `curve` = `0x735be5` → `0x71f530`; `stopline` = `0x73602b` (links) →
//!   `0x72fbc0` and, only on request, `stopline_box` = `0x735f61` (boxes;
//!   the box-queue conflict test `0x72bc40` inside the walk can read a box
//!   car's own swapped value). The stop-line reference step has a floor
//!   `max(h_r, m·h)` (below half a step a car can overrun its stop point).
//!
//! **§36.25 in-run experiment.** `SC13_HORIZON_GROUPS=1` applies each
//! reader only to the cars of its group (`g = transIdx & 7`: `curve` and
//! `all` bit 0, `stopline` and `stopline_box` bit 1, bit 2 a replicate);
//! the other cars keep their horizon ([`Skip::Group`], decided before the
//! find). `SC13_GROUP_SPEED=1` samples every car at the links site
//! `0x735ecc` (speed, speed over `vmax`, flag classes) into per-group cells
//! ([`GroupCells`]); without `all` that site is installed alone and never
//! writes the horizon.
//!
//! **§36.26 lean swap stubs.** `SC13_HORIZON_STUB=lean` (default) installs
//! the swap readers with stubs that keep only `ebx` / `esi` / `edi` / `ebp`
//! and the stack (the register-liveness facts of [`LIVENESS`]) and one
//! specialised Rust body per reader ([`lean`]: the same decisions as
//! [`evaluate_gated`], bit for bit); `full` installs the §36.23 stubs.
//!
//! **§36.28 `all` by swapping `h`.** With `lean` (default) or `verify`,
//! reader `all` swaps the vehicle's step `[veh+0x29c]` to the reference
//! step around the game's own horizon writer `0x72e2c0` (boxes and links
//! sites; the links site keeps the stage-1 body when the sampler is on),
//! so the game itself stores `H(h_r)`: no find, no trip record, no
//! arithmetic of ours per car ([`swap`]). `full` keeps the stage-1 body.
//!
//! Everything here except [`live`] is portable and allocation-free.

use core::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use crate::car_step::add64;
use crate::fast_step::FastIdent;

/// Environment variable: the reference-step factor `f` in `(0, 1]`
/// (`h_r = f·h`).
pub const HORIZON_FACTOR_ENV: &str = "SC13_HORIZON_FACTOR";
/// Environment variable: the absolute reference step `s` in `[1e-4, 0.1]`
/// (`h_r = min(h, s)`). Exactly one of this and [`HORIZON_FACTOR_ENV`].
pub const HORIZON_STEP_ENV: &str = "SC13_HORIZON_STEP";
/// Environment variable: comma list of `all`, `curve`, `stopline`,
/// `stopline_box` (`all` alone; default `curve,stopline`). Only with a
/// reference step.
pub const HORIZON_READERS_ENV: &str = "SC13_HORIZON_READERS";
/// Environment variable: the stop-line floor `m` in `[0, 1]` (default
/// 0.5): `h_r_stop = max(h_r, m·h)`. Only with a stop-line reader.
pub const HORIZON_STOPLINE_MIN_ENV: &str = "SC13_HORIZON_STOPLINE_MIN";
/// Environment variable: cars slower than this (units per dt, default 0)
/// keep their horizon. Only with a reference step.
pub const HORIZON_MIN_V_ENV: &str = "SC13_HORIZON_MIN_V";
/// Environment variable (§36.25): `1` applies each reader only to the cars
/// of its group ([`Reader::applies_to`]); `0` (default) to every car. Only
/// with a reference step.
pub const HORIZON_GROUPS_ENV: &str = "SC13_HORIZON_GROUPS";
/// Environment variable (§36.25): `1` samples every car at the links site
/// `0x735ecc` into the per-group speed cells; `0` (default) off. Only with
/// a reference step; does not need [`HORIZON_GROUPS_ENV`].
pub const GROUP_SPEED_ENV: &str = "SC13_GROUP_SPEED";
/// Environment variable (§36.26, §36.28): the stub set: `lean` (default:
/// the lean swap stubs of `curve`, `stopline` and `stopline_box`, and the
/// `h` swap stubs of `all`), `full` (the §36.23 swap stubs and the stage-1
/// Rust body of `all`, the reference and fallback) or `verify` (only with
/// `all`: the `h` swap stubs plus a bit-exact check of every stored
/// horizon). Only with a reference step.
pub const HORIZON_STUB_ENV: &str = "SC13_HORIZON_STUB";

// ---------------------------------------------------------------------------
// Facts about the game's code. ONE place. [V] = read in the image
// (listings of 2026-12-03 from the Windows machine); [U] = unverified.

/// One redirected callee: its stack frame as the stub needs it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CallFacts {
    /// Stack arguments; the callee pops `4·args` on every return path.
    pub args: usize,
    /// Index of the car's 20-byte vector entry (0 = `[esp+4]` at entry).
    pub arg_entry: usize,
    /// Index of the agent `A`, when it is an argument.
    pub arg_agent: Option<usize>,
}

/// `0x72e2c0` `__thiscall(veh; Entry* e, int idx, int dir)`, single `ret
/// 0xc` on both return paths; no result (`eax` garbage, x87 stack empty,
/// no caller reads `eax`); `ebx/ebp/esi/edi` restored [V].
pub const HORIZON_FN: CallFacts = CallFacts {
    args: 3,
    arg_entry: 0,
    arg_agent: None,
};
/// `0x71f530` `__thiscall(veh; Entry*, Agent* A, float* outDist, float*
/// outSpeed)`, `ret 0x10`; returns through its two out-pointers, nothing on
/// the x87 stack; reads `[A+0x164]` once at its entry (`0x71f55c`), none of
/// its callees reads it [V].
pub const CURVE_FN: CallFacts = CallFacts {
    args: 4,
    arg_entry: 0,
    arg_agent: Some(1),
};
/// `0x72fbc0` `__thiscall(veh; Entry*, int idx, int dir)`, `ret 0xc`, no
/// result; finds the agent itself from `[entry+0x10]` (the callers skip
/// `transIdx == -1`, so `0x7232d0` finds the same node); reads `[A+0x164]`
/// once (`0x72fc32`), only when flag bit 4 of `[A+0x40]` is clear, before
/// every output; cannot remove, re-dispatch or free its car (closure of
/// 102 functions), so the restore is always allowed; nothing on the x87
/// stack [V].
pub const STOPLINE_FN: CallFacts = CallFacts {
    args: 3,
    arg_entry: 0,
    arg_agent: None,
};

/// Field offsets and constants the bodies use.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HorizonFacts {
    /// Entry `+0x10`: `transIdx`; `0x72e2c0` writes `-1` there before it
    /// drops a car (not in the map; broken path), on both ways [V].
    pub entry_idx: u32,
    /// `veh + 0x1d0`: the agent map (§36.19) [V].
    pub veh_map: u32,
    /// Map `+4`: bucket array (`count + 1` dwords, the last the sentinel) [V].
    pub map_buckets: u32,
    /// Map `+8`: bucket count (≥ 1) [V].
    pub map_count: u32,
    /// Node `+0`: key [V].
    pub node_key: u32,
    /// Node `+4`: the agent [V].
    pub node_agent: u32,
    /// `veh + 0xc`: object holding the trip records [V].
    pub veh_trips: u32,
    /// `[veh + 0xc] + 0x14`: the trip record array [V].
    pub trips_base: u32,
    /// Bytes per trip record `rec92` [V].
    pub rec_stride: u32,
    /// `rec92 + 0x54`: `vmax` [V].
    pub rec_vmax: u32,
    /// `veh + 0x29c`: the sub-step `h` [V].
    pub veh_h: u32,
    /// `veh + 0x2a4`: the standstill gap `G` [V].
    pub veh_g: u32,
    /// Agent `+0x34`: acceleration [V].
    pub accel: u32,
    /// Agent `+0x3c`: `1 / decel` [V].
    pub inv_decel: u32,
    /// Agent `+0x40`: flags [V].
    pub flags: u32,
    /// Agent `+0x15c`: speed [V].
    pub speed: u32,
    /// Agent `+0x164`: the horizon `H`, written once per sub-step by
    /// `0x72e2c0` and by nothing else until the next one [V].
    pub horizon: u32,
    /// Agent `+0x16c`: own length `L` [V].
    pub length: u32,
    /// Flag bit 4: `0x72fbc0` does not read the horizon [V].
    pub stopline_skip: u32,
}

/// Agent `+0x160`: believed to be the commanded (target) speed. [U]: its
/// meaning is NOT verified; only the §36.25 `below` diagnostic reads it.
pub const SAMPLE_TARGET: u32 = 0x160;

/// The facts of 10.3.6.0.
pub const FACTS: HorizonFacts = HorizonFacts {
    entry_idx: 0x10,
    veh_map: 0x1d0,
    map_buckets: 4,
    map_count: 8,
    node_key: 0,
    node_agent: 4,
    veh_trips: 0xc,
    trips_base: 0x14,
    rec_stride: 0x5c,
    rec_vmax: 0x54,
    veh_h: 0x29c,
    veh_g: 0x2a4,
    accel: 0x34,
    inv_decel: 0x3c,
    flags: 0x40,
    speed: 0x15c,
    horizon: 0x164,
    length: 0x16c,
    stopline_skip: 0x10,
};

/// What is still not verified (printed in the install line; empty since
/// the listings of 2026-12-03).
pub const UNVERIFIED: [&str; 0] = [];

/// §36.26 register liveness at the three swap sites [V] (2026-12-03, a
/// liveness pass over the game image on the Windows machine: backward
/// dataflow over each function's control-flow graph, calls through
/// recursive callee summaries, indirect calls by the ABI). The lean stubs
/// rely on these and on nothing else.
pub const LIVENESS: [&str; 5] = [
    "0x71f530 (ret 0x10) and 0x72fbc0 (ret 0xc) read none of eax, edx, EFLAGS, xmm0..7 before writing them, on any path, callees included; their only register inputs are ecx and the callee-saved ebx/esi/edi/ebp (only pushed)",
    "after the calls return, at 0x735bea (caller 0x735300), 0x735f66 and 0x736030 (caller 0x735d90), the caller reads none of eax, ecx, edx, EFLAGS, xmm0..7 before writing them, on every path to its own ret; only ebx/esi/edi/ebp are live",
    "so a stub at these sites keeps only ebx, esi, edi, ebp and the stack, and gives the callee ecx and its stack arguments; the x87 stack is empty at a call by the ABI and the Rust bodies use no x87 instruction (release listing)",
    "at 0x73602b / 0x735f61 the caller does not hold the agent or the node; the agent first exists inside 0x72fbc0, so the stop-line body still needs the find",
    "one car sub-step per frame at dt <= 0.1 (slot 37 loops h = min(dt, 0.1)); each of the three sites runs at most once per car per sub-step",
];

/// Stack arguments of `0x72e2c0`.
pub const ARGS: usize = HORIZON_FN.args;
const _: () = assert!(HORIZON_FN.arg_entry < HORIZON_FN.args);
const _: () = assert!(STOPLINE_FN.arg_entry < STOPLINE_FN.args);
const _: () = assert!(CURVE_FN.arg_entry < CURVE_FN.args);
/// The largest argument count of a redirected callee.
pub const MAX_ARGS: usize = 4;
const _: () = assert!(ARGS <= MAX_ARGS && CURVE_FN.args <= MAX_ARGS);
const _: () = assert!(STOPLINE_FN.args <= MAX_ARGS);

/// The smallest absolute reference step.
pub const MIN_STEP: f32 = 1.0e-4;
/// A step above this is not a car sub-step (the engine caps `h` at 0.1).
pub const MAX_H: f32 = 0.1;
/// Any field beyond this magnitude is treated as corrupt.
pub const MAX_FIELD: f32 = 1.0e6;
/// Pointers below this (or at / above [`MAX_PTR`]) are never dereferenced.
pub const MIN_PTR: u32 = 0x1_0000;
/// See [`MIN_PTR`].
pub const MAX_PTR: u32 = 0xFFFF_0000;
/// `transIdx` range `0..MAX_IDX`.
pub const MAX_IDX: u32 = 16_384;
/// A bucket count above this is not the agent map.
pub const MAX_BUCKETS: u32 = 1 << 24;

/// The readers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Reader {
    /// Stage 1: `H'` for every reader, after `0x72e2c0`.
    All = 0,
    /// Swap around the curve / zone-speed look-ahead `0x71f530`.
    Curve = 1,
    /// Swap around the stop-line walk `0x72fbc0`, link site `0x73602b`.
    Stopline = 2,
    /// The same at the box site `0x735f61` (off by default).
    StoplineBox = 3,
}

impl Reader {
    /// All readers, in install order.
    pub const ALL: [Self; 4] = [Self::All, Self::Curve, Self::Stopline, Self::StoplineBox];

    /// The bit in a reader mask.
    #[must_use]
    pub const fn bit(self) -> u32 {
        1 << self as u32
    }

    /// The name in the environment and the log.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::All => "all",
            Self::Curve => "curve",
            Self::Stopline => "stopline",
            Self::StoplineBox => "stopline_box",
        }
    }

    /// `true` for the two stop-line readers.
    #[must_use]
    pub const fn is_stopline(self) -> bool {
        matches!(self, Self::Stopline | Self::StoplineBox)
    }

    /// The callee's frame.
    #[must_use]
    pub const fn call(self) -> CallFacts {
        match self {
            Self::All => HORIZON_FN,
            Self::Curve => CURVE_FN,
            Self::Stopline | Self::StoplineBox => STOPLINE_FN,
        }
    }

    /// The bit of the car's group (`transIdx & 7`) that selects this
    /// reader's cars with `SC13_HORIZON_GROUPS=1` (§36.25): `all` and
    /// `curve` bit 0, the stop-line readers bit 1. Bit 2 never changes the
    /// treatment (a replicate).
    #[must_use]
    pub const fn group_bit(self) -> u32 {
        match self {
            Self::All | Self::Curve => 1,
            Self::Stopline | Self::StoplineBox => 2,
        }
    }

    /// `true` if the reader applies to the car `idx` with groups on.
    #[must_use]
    pub const fn applies_to(self, idx: u32) -> bool {
        idx & self.group_bit() != 0
    }

    /// Labels of the per-site call counters.
    #[must_use]
    pub const fn site_names(self) -> &'static [&'static str] {
        match self {
            Self::All => &["boxes", "links"],
            Self::Curve => &["0x735be5"],
            Self::Stopline => &["0x73602b"],
            Self::StoplineBox => &["0x735f61"],
        }
    }
}

/// Mask of every reader.
pub const READERS_ALL_MASK: u32 = 0b1111;
/// Mask of the two stop-line readers.
pub const READERS_STOPLINE_MASK: u32 = (1 << 2) | (1 << 3);
/// Default readers with a reference step.
pub const READERS_DEFAULT: u32 = Reader::Curve.bit() | Reader::Stopline.bit();

// ---------------------------------------------------------------------------
// Settings.

/// The reference step rule.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RefStep {
    /// `h_r = f·h`, `f` in `(0, 1]`.
    Factor(f32),
    /// `h_r = min(h, s)`, `s` in `[1e-4, 0.1]`.
    Step(f32),
}

impl RefStep {
    /// `h_r` for the sub-step `h` (single precision).
    #[must_use]
    pub fn h_ref(self, h: f32) -> f32 {
        match self {
            Self::Factor(f) => f * h,
            Self::Step(s) => {
                if s < h {
                    s
                } else {
                    h
                }
            }
        }
    }

    const fn word(self) -> (u32, u32) {
        match self {
            Self::Factor(f) => (0, f.to_bits()),
            Self::Step(s) => (1, s.to_bits()),
        }
    }

    const fn from_word(kind: u32, bits: u32) -> Self {
        if kind == 1 {
            Self::Step(f32::from_bits(bits))
        } else {
            Self::Factor(f32::from_bits(bits))
        }
    }
}

impl core::fmt::Display for RefStep {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Factor(x) => write!(f, "factor {x} (h_r = f*h)"),
            Self::Step(x) => write!(f, "step {x} (h_r = min(h, s))"),
        }
    }
}

/// §36.26: which swap stubs the readers `curve`, `stopline` and
/// `stopline_box` get (stage 1 `all` always has its own stubs).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum StubSet {
    /// The lean stubs: no flag, `eax` / `edx` / `xmm` or x87 work, one
    /// Rust body before the call, the restore in three instructions after
    /// it ([`LIVENESS`]).
    #[default]
    Lean,
    /// The §36.23 stubs (the reference and fallback): every register and
    /// the flags kept, x87 checks, the stop-line tripwire; `all` with the
    /// stage-1 Rust body.
    Full,
    /// §36.28, only with `all`: the `h` swap stubs plus a bit-exact check
    /// of the stored horizon after every swapped call (one verify run).
    Verify,
}

impl StubSet {
    /// The name in the environment and the log.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Lean => "lean",
            Self::Full => "full",
            Self::Verify => "verify",
        }
    }
}

/// Parses a stub set: `lean`, `full` or `verify` (ASCII case-insensitive,
/// trimmed).
#[must_use]
pub fn parse_stub(v: &str) -> Option<StubSet> {
    let v = v.trim();
    [StubSet::Lean, StubSet::Full, StubSet::Verify]
        .into_iter()
        .find(|s| v.eq_ignore_ascii_case(s.name()))
}

/// The session's horizon settings.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HorizonConfig {
    /// A reference step was given.
    pub requested: bool,
    /// The reference step rule.
    pub rule: RefStep,
    /// [`Reader`] mask.
    pub readers: u32,
    /// The stop-line floor `m`.
    pub stop_min: f32,
    /// [`HORIZON_MIN_V_ENV`].
    pub min_v: f32,
    /// [`HORIZON_GROUPS_ENV`]: each reader only for its group's cars.
    pub groups: bool,
    /// [`GROUP_SPEED_ENV`]: the per-group speed sampler.
    pub group_speed: bool,
    /// [`HORIZON_STUB_ENV`]: the swap stub set (§36.26).
    pub stub: StubSet,
}

impl Default for HorizonConfig {
    fn default() -> Self {
        Self::OFF
    }
}

/// An invalid horizon setting.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HorizonEnvError {
    /// Variable name.
    pub var: &'static str,
    /// Raw value.
    pub value: String,
    /// What was expected.
    pub why: &'static str,
}

impl core::fmt::Display for HorizonEnvError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{}={:?}: {}", self.var, self.value, self.why)
    }
}

/// Parses a factor: a finite float in `(0, 1]`.
#[must_use]
pub fn parse_factor(v: &str) -> Option<f32> {
    let f = v.trim().parse::<f32>().ok()?;
    (f.is_finite() && f > 0.0 && f <= 1.0).then_some(f)
}

/// Parses an absolute step: a finite float in `[1e-4, 0.1]`.
#[must_use]
pub fn parse_step(v: &str) -> Option<f32> {
    let s = v.trim().parse::<f32>().ok()?;
    (s.is_finite() && (MIN_STEP..=MAX_H).contains(&s)).then_some(s)
}

/// Parses the stop-line floor: a finite float in `[0, 1]`.
#[must_use]
pub fn parse_stop_min(v: &str) -> Option<f32> {
    let m = v.trim().parse::<f32>().ok()?;
    (m.is_finite() && (0.0..=1.0).contains(&m)).then_some(m)
}

/// Parses a speed threshold: a finite float in `[0, 1e6]`.
#[must_use]
pub fn parse_min_v(v: &str) -> Option<f32> {
    let x = v.trim().parse::<f32>().ok()?;
    (x.is_finite() && (0.0..=MAX_FIELD).contains(&x)).then_some(x)
}

/// Parses a switch: exactly `0` or `1` (trimmed).
#[must_use]
pub fn parse_switch(v: &str) -> Option<bool> {
    match v.trim() {
        "0" => Some(false),
        "1" => Some(true),
        _ => None,
    }
}

/// Parses a reader list: names of [`Reader`] (ASCII case-insensitive,
/// trimmed), comma-separated, no empty item; `all` only alone.
#[must_use]
pub fn parse_readers(v: &str) -> Option<u32> {
    let mut m = 0u32;
    for item in v.split(',') {
        let item = item.trim();
        let r = Reader::ALL
            .into_iter()
            .find(|r| item.eq_ignore_ascii_case(r.name()))?;
        m |= r.bit();
    }
    (m != 0 && (m & Reader::All.bit() == 0 || m == Reader::All.bit())).then_some(m)
}

/// A reader mask for the log (`curve,stopline`).
pub struct ReaderList(pub u32);

impl core::fmt::Display for ReaderList {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let mut first = true;
        for r in Reader::ALL {
            if self.0 & r.bit() != 0 {
                if !first {
                    f.write_str(",")?;
                }
                f.write_str(r.name())?;
                first = false;
            }
        }
        if first {
            f.write_str("none")?;
        }
        Ok(())
    }
}

impl HorizonConfig {
    /// Not requested.
    pub const OFF: Self = Self {
        requested: false,
        rule: RefStep::Factor(1.0),
        readers: 0,
        stop_min: 0.5,
        min_v: 0.0,
        groups: false,
        group_speed: false,
        stub: StubSet::Lean,
    };

    /// Reads the variables (`get` = variable lookup). Valid on any preset,
    /// with any car step mode and with every other setting.
    ///
    /// # Errors
    /// The first invalid value; both reference steps; a reader, floor,
    /// speed, groups, sampler or stub variable without a reference step; a
    /// floor without the `stopline` reader; a groups or sampler value other
    /// than `0` / `1`; a stub set other than `lean` / `full` / `verify`;
    /// `verify` without the reader `all` alone; a speed threshold above 0
    /// with `all` and the `h` swap stubs (`lean` / `verify`: the swap
    /// cannot see the car's speed).
    pub fn from_env(get: impl Fn(&str) -> Option<String>) -> Result<Self, HorizonEnvError> {
        let err = |var, value: String, why| HorizonEnvError { var, value, why };
        let rule = match (get(HORIZON_FACTOR_ENV), get(HORIZON_STEP_ENV)) {
            (None, None) => {
                for var in [
                    HORIZON_READERS_ENV,
                    HORIZON_STOPLINE_MIN_ENV,
                    HORIZON_MIN_V_ENV,
                    HORIZON_GROUPS_ENV,
                    GROUP_SPEED_ENV,
                    HORIZON_STUB_ENV,
                ] {
                    if let Some(v) = get(var) {
                        return Err(err(
                            var,
                            v,
                            "valid only with SC13_HORIZON_FACTOR or SC13_HORIZON_STEP",
                        ));
                    }
                }
                return Ok(Self::OFF);
            }
            (Some(_), Some(v)) => {
                return Err(err(
                    HORIZON_STEP_ENV,
                    v,
                    "give exactly one of SC13_HORIZON_FACTOR and SC13_HORIZON_STEP",
                ));
            }
            (Some(v), None) => RefStep::Factor(parse_factor(&v).ok_or_else(|| {
                err(HORIZON_FACTOR_ENV, v.clone(), "expected a factor in (0, 1]")
            })?),
            (None, Some(v)) => RefStep::Step(parse_step(&v).ok_or_else(|| {
                err(
                    HORIZON_STEP_ENV,
                    v.clone(),
                    "expected a step in [0.0001, 0.1]",
                )
            })?),
        };
        let readers = match get(HORIZON_READERS_ENV) {
            None => READERS_DEFAULT,
            Some(v) => parse_readers(&v).ok_or_else(|| {
                err(
                    HORIZON_READERS_ENV,
                    v.clone(),
                    "expected all, or a comma list of curve, stopline and stopline_box",
                )
            })?,
        };
        let stop_min = match get(HORIZON_STOPLINE_MIN_ENV) {
            None => 0.5,
            Some(v) if readers & READERS_STOPLINE_MASK == 0 => {
                return Err(err(
                    HORIZON_STOPLINE_MIN_ENV,
                    v,
                    "valid only with the stopline or stopline_box reader",
                ));
            }
            Some(v) => parse_stop_min(&v).ok_or_else(|| {
                err(
                    HORIZON_STOPLINE_MIN_ENV,
                    v.clone(),
                    "expected a fraction of h in [0, 1]",
                )
            })?,
        };
        let min_v = match get(HORIZON_MIN_V_ENV) {
            None => 0.0,
            Some(v) => parse_min_v(&v).ok_or_else(|| {
                err(
                    HORIZON_MIN_V_ENV,
                    v.clone(),
                    "expected a speed in [0, 1e6] (units per dt)",
                )
            })?,
        };
        let switch = |var: &'static str| match get(var) {
            None => Ok(false),
            Some(v) => parse_switch(&v).ok_or_else(|| err(var, v.clone(), "expected 0 or 1")),
        };
        let groups = switch(HORIZON_GROUPS_ENV)?;
        let group_speed = switch(GROUP_SPEED_ENV)?;
        let stub = match get(HORIZON_STUB_ENV) {
            None => StubSet::Lean,
            Some(v) => {
                let s = parse_stub(&v).ok_or_else(|| {
                    err(HORIZON_STUB_ENV, v.clone(), "expected lean, full or verify")
                })?;
                if s == StubSet::Verify && readers != Reader::All.bit() {
                    return Err(err(
                        HORIZON_STUB_ENV,
                        v,
                        "verify is only for the reader all (SC13_HORIZON_READERS=all)",
                    ));
                }
                s
            }
        };
        if readers == Reader::All.bit() && stub != StubSet::Full && min_v > 0.0 {
            return Err(err(
                HORIZON_MIN_V_ENV,
                get(HORIZON_MIN_V_ENV).unwrap_or_default(),
                "the h swap stub of all (SC13_HORIZON_STUB=lean or verify) cannot apply a speed threshold; use 0 or SC13_HORIZON_STUB=full",
            ));
        }
        Ok(Self {
            requested: true,
            rule,
            readers,
            stop_min,
            min_v,
            groups,
            group_speed,
            stub,
        })
    }

    /// `true` if requested: the game sees other horizons (never pure
    /// vanilla, even with `h_r = h`).
    #[must_use]
    pub const fn changes_game(&self) -> bool {
        self.requested
    }

    /// The settings the bodies use.
    #[must_use]
    pub const fn settings(&self) -> Settings {
        Settings {
            rule: self.rule,
            stop_min: self.stop_min,
            min_v: self.min_v,
        }
    }
}

impl core::fmt::Display for HorizonConfig {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        if !self.requested {
            return f.write_str("off");
        }
        write!(
            f,
            "readers {}; {}; swap stubs {}",
            ReaderList(self.readers),
            self.settings(),
            self.stub.name()
        )?;
        if self.groups {
            f.write_str("; groups on (")?;
            f.write_str(GROUP_RULE)?;
            f.write_str(")")?;
        }
        if self.group_speed {
            f.write_str("; group speed sampler on (links site 0x735ecc)")?;
        }
        Ok(())
    }
}

/// The group rule, for the log (§36.25).
pub const GROUP_RULE: &str =
    "g = transIdx & 7; curve: bit 0; stopline: bit 1; all: bit 0; bit 2 = replicate";

/// What the bodies need of the configuration.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    /// The reference step rule.
    pub rule: RefStep,
    /// The stop-line floor `m`.
    pub stop_min: f32,
    /// Cars with `v < min_v` keep their horizon.
    pub min_v: f32,
}

impl Settings {
    /// The reference step of `reader` for the sub-step `h`.
    #[must_use]
    pub fn h_for(&self, reader: Reader, h: f32) -> f32 {
        let r = self.rule.h_ref(h);
        if reader.is_stopline() {
            let floor = self.stop_min * h;
            if r > floor { r } else { floor }
        } else {
            r
        }
    }
}

impl core::fmt::Display for Settings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "{}, stop-line floor {}*h (h_r_stop = max(h_r, m*h)), min v {}",
            self.rule, self.stop_min, self.min_v
        )
    }
}

// ---------------------------------------------------------------------------
// The pure part.

/// The car as a body sees it.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Inputs {
    /// `veh + 0x29c`.
    pub h: f32,
    /// `[A+0x164]` as stored.
    pub horizon: f32,
    /// `[A+0x15c]`.
    pub v: f32,
    /// `[A+0x34]`.
    pub accel: f32,
    /// `rec92 + 0x54`.
    pub vmax: f32,
    /// `[A+0x3c]` (`1 / decel`).
    pub inv_decel: f32,
    /// `veh + 0x2a4`.
    pub g: f32,
    /// `[A+0x16c]`.
    pub length: f32,
}

/// The step term `step = hh * min(accel*hh + v, vmax)` in the game's order:
/// the left value is kept when it is `<= vmax` or unordered (`comiss` /
/// `jbe`).
#[must_use]
pub fn step_term(hh: f32, v: f32, accel: f32, vmax: f32) -> f32 {
    let s = accel * hh + v;
    hh * if s > vmax { vmax } else { s }
}

/// The game's horizon of `x` with the step `hh`, in the game's exact
/// single-precision order [V]:
/// `((((invDecel * v) * v) * 0.5) + step) + G + L`.
#[must_use]
pub fn game_horizon(x: &Inputs, hh: f32) -> f32 {
    ((((x.inv_decel * x.v) * x.v) * 0.5) + step_term(hh, x.v, x.accel, x.vmax)) + x.g + x.length
}

/// Why a horizon was kept as the game wrote it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Skip {
    /// The entry or agent pointer is not plausible (ABI doubt).
    Abi = 0,
    /// `transIdx < 0`: the car was removed (or not found by the game).
    Removed,
    /// `transIdx >= 16,384`.
    BadIndex,
    /// The find did not find the car (or the map words, the node or its
    /// key are not plausible).
    NotFound,
    /// The trip record words are not readable or not plausible.
    TripUnreadable,
    /// Flag bit 4: `0x72fbc0` does not read the horizon (stopline only).
    Bit4,
    /// An input guard failed.
    Guard,
    /// The recompute with the real `h` is not bit-equal to the stored `H`.
    Formula,
    /// `v < min_v`.
    Slow,
    /// §36.25, groups on: the car is not in this reader's group (decided
    /// right after the index checks, before the find).
    Group,
    /// §36.27: an OFF block of the alternation (decided first, before the
    /// index, the gate and the find).
    AltOff,
}

/// `H'` for the reference step `h_r`: `Ok((H', H − H'))`, or why the
/// horizon is kept. The self-test (the recompute with the real `h`
/// bit-equal to the stored `H`) runs before the speed threshold, so the
/// mismatch counter covers every car.
///
/// # Errors
/// [`Skip::Guard`], [`Skip::Formula`] or [`Skip::Slow`].
pub fn rewrite(x: &Inputs, h_r: f32, min_v: f32) -> Result<(f32, f32), Skip> {
    let fields = [
        x.h,
        x.horizon,
        x.v,
        x.accel,
        x.vmax,
        x.inv_decel,
        x.g,
        x.length,
    ];
    if fields.iter().any(|v| !v.is_finite() || v.abs() > MAX_FIELD)
        || !(x.h > 0.0 && x.h <= MAX_H)
        || x.v < 0.0
        || x.vmax <= 0.0
        || !(h_r.is_finite() && h_r > 0.0 && h_r <= x.h)
    {
        return Err(Skip::Guard);
    }
    if game_horizon(x, x.h).to_bits() != x.horizon.to_bits() {
        return Err(Skip::Formula);
    }
    if x.v < min_v {
        return Err(Skip::Slow);
    }
    let step = step_term(x.h, x.v, x.accel, x.vmax);
    let step_r = step_term(h_r, x.v, x.accel, x.vmax);
    let new = game_horizon(x, h_r);
    if !(new.is_finite() && step_r >= 0.0 && step_r <= step && new <= x.horizon) {
        return Err(Skip::Guard);
    }
    Ok((new, x.horizon - new))
}

/// The outcome of one call.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Decision {
    /// Why the horizon is kept (`None` = write [`Self::new_bits`]).
    pub skip: Option<Skip>,
    /// `&[A+0x164]` (0 unless written).
    pub target: u32,
    /// `H'` bits.
    pub new_bits: u32,
    /// The stored `H` bits (restored after a swap).
    pub old_bits: u32,
    /// The found node (0 when the agent was an argument).
    pub node: u32,
    /// `transIdx`.
    pub idx: u32,
    /// `H − H'`.
    pub reduction: f32,
}

impl Decision {
    fn skip(why: Skip) -> Self {
        Self {
            skip: Some(why),
            ..Self::default()
        }
    }
}

/// `true` for a pointer a body may dereference.
#[must_use]
pub fn ptr_ok(p: u32) -> bool {
    (MIN_PTR..MAX_PTR).contains(&p) && p.is_multiple_of(4)
}

/// Where the agent comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AgentFrom {
    /// The game's find `0x7232d0` on `veh + 0x1d0` with `[entry+0x10]`.
    Find,
    /// The callee's argument (`0x71f530`'s `A`).
    Arg(u32),
}

/// The entry's `transIdx`: `0 <= idx < 16,384`, or why not.
fn entry_index(read: &impl Fn(u32) -> u32, entry: u32) -> Result<u32, Skip> {
    if !ptr_ok(entry) {
        return Err(Skip::Abi);
    }
    let idx = read(entry.wrapping_add(FACTS.entry_idx));
    if i32::from_ne_bytes(idx.to_ne_bytes()) < 0 {
        return Err(Skip::Removed);
    }
    if idx >= MAX_IDX {
        return Err(Skip::BadIndex);
    }
    Ok(idx)
}

/// The agent of the car `idx`: `(agent, node)` (node 0 for an argument).
/// Every read is raw: the find reads the same map words and bucket array
/// (`count + 1` slots, the last the sentinel [V]) in this very call.
/// §36.42: the agent of `transIdx` `idx` through the game's agent-map find
/// (`find(map, idx)`, the verified `0x7232d0`), with the same checks as
/// the readers (map words, the sentinel, the node's key). `None`: not
/// found.
pub fn find_agent(
    read: &impl Fn(u32) -> u32,
    find: &impl Fn(u32, u32) -> [u32; 2],
    veh: u32,
    idx: u32,
) -> Option<u32> {
    agent_of(read, find, veh, idx, AgentFrom::Find)
        .ok()
        .map(|(a, _)| a)
}

fn agent_of(
    read: &impl Fn(u32) -> u32,
    find: &impl Fn(u32, u32) -> [u32; 2],
    veh: u32,
    idx: u32,
    agent: AgentFrom,
) -> Result<(u32, u32), Skip> {
    let f = FACTS;
    match agent {
        AgentFrom::Arg(a) => {
            if !ptr_ok(a) {
                return Err(Skip::Abi);
            }
            Ok((a, 0))
        }
        AgentFrom::Find => {
            // The find: only on map words it can use (a zero count divides
            // by 0).
            let map = veh.wrapping_add(f.veh_map);
            let words = || {
                (
                    read(map.wrapping_add(f.map_buckets)),
                    read(map.wrapping_add(f.map_count)),
                )
            };
            let (buckets, count) = words();
            if !ptr_ok(buckets) || count == 0 || count > MAX_BUCKETS {
                return Err(Skip::NotFound);
            }
            let [node, _bucket] = find(map, idx);
            // Found ⇔ node != buckets[count] (the sentinel) [V].
            let (buckets, count) = words();
            let sentinel = count
                .checked_mul(4)
                .and_then(|o| buckets.checked_add(o))
                .filter(|a| ptr_ok(*a))
                .map(read);
            let Some(sentinel) = sentinel else {
                return Err(Skip::NotFound);
            };
            if node == sentinel || !ptr_ok(node) || read(node.wrapping_add(f.node_key)) != idx {
                return Err(Skip::NotFound);
            }
            Ok((node.wrapping_add(f.node_agent), node))
        }
    }
}

/// `vmax` bits of the car `idx`: `rec92 = [[veh + 0xc] + 0x14] +
/// transIdx·0x5c`, all through the fail-closed reader `checked`. The live
/// bodies use [`TripWindow::vmax`] instead (no `VirtualQuery` per car);
/// this is the reference the window is tested against and the trip reader
/// of [`evaluate`].
#[must_use]
pub fn trip_vmax(checked: &impl Fn(u32) -> Option<u32>, veh: u32, idx: u32) -> Option<u32> {
    let f = FACTS;
    checked(veh.wrapping_add(f.veh_trips))
        .filter(|p| ptr_ok(*p))
        .and_then(|p| checked(p.wrapping_add(f.trips_base)))
        .filter(|b| ptr_ok(*b))
        .and_then(|b| b.checked_add(idx * f.rec_stride))
        .and_then(|r| r.checked_add(f.rec_vmax))
        .filter(|a| ptr_ok(*a))
        .and_then(checked)
}

/// The located car with its `vmax` bits: the inputs, the rewrite.
#[allow(clippy::too_many_arguments)]
fn decide_with(
    read: &impl Fn(u32) -> u32,
    veh: u32,
    idx: u32,
    agent: u32,
    node: u32,
    vmax: u32,
    reader: Reader,
    s: &Settings,
) -> Decision {
    let f = FACTS;
    let fl = |a: u32| f32::from_bits(read(a));
    let x = Inputs {
        h: fl(veh.wrapping_add(f.veh_h)),
        horizon: fl(agent.wrapping_add(f.horizon)),
        v: fl(agent.wrapping_add(f.speed)),
        accel: fl(agent.wrapping_add(f.accel)),
        vmax: f32::from_bits(vmax),
        inv_decel: fl(agent.wrapping_add(f.inv_decel)),
        g: fl(veh.wrapping_add(f.veh_g)),
        length: fl(agent.wrapping_add(f.length)),
    };
    let h_r = s.h_for(reader, x.h);
    match rewrite(&x, h_r, s.min_v) {
        Err(why) => Decision::skip(why),
        Ok((new, red)) => Decision {
            skip: None,
            target: agent.wrapping_add(f.horizon),
            new_bits: new.to_bits(),
            old_bits: x.horizon.to_bits(),
            node,
            idx,
            reduction: red,
        },
    }
}

/// Evaluates one call for `reader` with groups off (every car), the trip
/// record read through the fail-closed reader `checked` ([`trip_vmax`]).
/// See [`evaluate_gated`].
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn evaluate(
    read: &impl Fn(u32) -> u32,
    checked: &impl Fn(u32) -> Option<u32>,
    find: &impl Fn(u32, u32) -> [u32; 2],
    veh: u32,
    entry: u32,
    agent: AgentFrom,
    reader: Reader,
    s: &Settings,
) -> Decision {
    let trip = |v: u32, i: u32| trip_vmax(checked, v, i);
    evaluate_gated(read, &trip, find, veh, entry, agent, reader, s, false)
}

/// Evaluates one call for `reader`. `read` = a raw read of a field the
/// game is using in this call (the entry, the map words and the bucket
/// array, the node, the agent, the vehicle's step fields); `trip(veh,
/// idx)` = the car's `vmax` bits or `None` (live: [`TripWindow::vmax`]);
/// `find(map, key)` = the game's find returning `{node, &bucket}`;
/// `groups` = §36.25 `SC13_HORIZON_GROUPS` (a car the reader does not
/// apply to is [`Skip::Group`], decided before the find). Never writes:
/// the stub's body writes [`Decision::new_bits`] to [`Decision::target`]
/// when [`Decision::skip`] is `None`.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn evaluate_gated(
    read: &impl Fn(u32) -> u32,
    trip: &impl Fn(u32, u32) -> Option<u32>,
    find: &impl Fn(u32, u32) -> [u32; 2],
    veh: u32,
    entry: u32,
    agent: AgentFrom,
    reader: Reader,
    s: &Settings,
    groups: bool,
) -> Decision {
    let idx = match entry_index(read, entry) {
        Ok(i) => i,
        Err(why) => return Decision::skip(why),
    };
    if groups && !reader.applies_to(idx) {
        return Decision::skip(Skip::Group);
    }
    let (agent, node) = match agent_of(read, find, veh, idx, agent) {
        Ok(x) => x,
        Err(why) => return Decision::skip(why),
    };
    if reader.is_stopline() && read(agent.wrapping_add(FACTS.flags)) & FACTS.stopline_skip != 0 {
        return Decision::skip(Skip::Bit4);
    }
    let Some(vmax) = trip(veh, idx) else {
        return Decision::skip(Skip::TripUnreadable);
    };
    decide_with(read, veh, idx, agent, node, vmax, reader, s)
}

/// §36.27: [`evaluate_gated`] in a block: in an OFF block (`off`) the car
/// keeps its horizon ([`Skip::AltOff`]), decided before anything is read;
/// in an ON block exactly [`evaluate_gated`].
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn evaluate_block(
    off: bool,
    read: &impl Fn(u32) -> u32,
    trip: &impl Fn(u32, u32) -> Option<u32>,
    find: &impl Fn(u32, u32) -> [u32; 2],
    veh: u32,
    entry: u32,
    agent: AgentFrom,
    reader: Reader,
    s: &Settings,
    groups: bool,
) -> Decision {
    if off {
        return Decision::skip(Skip::AltOff);
    }
    evaluate_gated(read, trip, find, veh, entry, agent, reader, s, groups)
}

/// What the links site `0x735ecc` does (§36.25), set once at install.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Mode {
    /// `SC13_HORIZON_GROUPS=1`: each reader only for its group's cars.
    pub groups: bool,
    /// The group speed sampler is installed (links site).
    pub sample: bool,
    /// The links site never writes the horizon (`all` not installed: the
    /// site is there for the sampler only).
    pub links_sample_only: bool,
}

/// The outcome of one links-site call.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LinksOutcome {
    /// The `all` decision (`None` = sample-only: never write, never count
    /// in the reader's cells).
    pub decision: Option<Decision>,
    /// The sample.
    pub sample: Sample,
}

/// The stage-1 links site `0x735ecc` (after `0x72e2c0`): ONE locate
/// (entry → index → find → agent) shared by the sample and the `all`
/// decision. The sample reads the values as the game left them. Without
/// the sampler it is [`evaluate_gated`] for [`Reader::All`] (same skips,
/// same order; a gated-out car costs no find); with the sampler the find
/// runs for every car. Never writes.
#[must_use]
pub fn evaluate_links(
    read: &impl Fn(u32) -> u32,
    trip: &impl Fn(u32, u32) -> Option<u32>,
    find: &impl Fn(u32, u32) -> [u32; 2],
    veh: u32,
    entry: u32,
    s: &Settings,
    m: Mode,
) -> LinksOutcome {
    let rewrite = !m.links_sample_only;
    let mut out = LinksOutcome {
        decision: None,
        sample: if m.sample {
            Sample::Invalid
        } else {
            Sample::Off
        },
    };
    if !rewrite && !m.sample {
        return out;
    }
    let idx = match entry_index(read, entry) {
        Ok(i) => i,
        Err(why) => {
            if rewrite {
                out.decision = Some(Decision::skip(why));
            }
            return out;
        }
    };
    let gated = m.groups && !Reader::All.applies_to(idx);
    if rewrite && gated {
        out.decision = Some(Decision::skip(Skip::Group));
    }
    let decide = rewrite && !gated;
    if !decide && !m.sample {
        return out;
    }
    let (agent, node) = match agent_of(read, find, veh, idx, AgentFrom::Find) {
        Ok(x) => x,
        Err(why) => {
            if decide {
                out.decision = Some(Decision::skip(why));
            }
            return out;
        }
    };
    let vmax = trip(veh, idx);
    if m.sample {
        out.sample = match vmax {
            None => Sample::Invalid,
            Some(vm) => {
                let f = FACTS;
                classify_sample(
                    idx,
                    f32::from_bits(read(agent.wrapping_add(f.speed))),
                    f32::from_bits(vm),
                    read(agent.wrapping_add(f.flags)),
                    f32::from_bits(read(agent.wrapping_add(SAMPLE_TARGET))),
                )
            }
        };
    }
    if decide {
        out.decision = Some(match vmax {
            None => Decision::skip(Skip::TripUnreadable),
            Some(vm) => decide_with(read, veh, idx, agent, node, vm, Reader::All, s),
        });
    }
    out
}

/// §36.27: [`evaluate_links`] in a block. In an OFF block (`off`) the `all`
/// decision is [`Skip::AltOff`] (when `all` rewrites at this site) and the
/// §36.25 sample is still taken, exactly as a sample-only site takes it
/// (without the sampler nothing is read); in an ON block exactly
/// [`evaluate_links`].
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn evaluate_links_block(
    off: bool,
    read: &impl Fn(u32) -> u32,
    trip: &impl Fn(u32, u32) -> Option<u32>,
    find: &impl Fn(u32, u32) -> [u32; 2],
    veh: u32,
    entry: u32,
    s: &Settings,
    m: Mode,
) -> LinksOutcome {
    if !off {
        return evaluate_links(read, trip, find, veh, entry, s, m);
    }
    let sample_only = Mode {
        links_sample_only: true,
        ..m
    };
    let mut out = evaluate_links(read, trip, find, veh, entry, s, sample_only);
    if !m.links_sample_only {
        out.decision = Some(Decision::skip(Skip::AltOff));
    }
    out
}

/// After a stop-line swap: the "still there" tripwire. The entry still
/// holds the same `transIdx` and the node still has it as its key (`read`
/// returns `None` for an unreadable word; the live body reads both raw:
/// the entry is the caller's live argument and the restore writes the
/// node's agent anyway). `0x72fbc0` cannot remove its car [V], so the
/// restore is always done; a `false` here is only counted.
#[must_use]
pub fn still_there(checked: &impl Fn(u32) -> Option<u32>, entry: u32, node: u32, idx: u32) -> bool {
    checked(entry.wrapping_add(FACTS.entry_idx)) == Some(idx)
        && checked(node.wrapping_add(FACTS.node_key)) == Some(idx)
}

// ---------------------------------------------------------------------------
// Cells and the 64-bit totals (one set per reader).

/// Counter cells. The first six are incremented by the stubs themselves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum HorizonCell {
    /// Active calls at the reader's first site (stub).
    Calls0 = 0,
    /// Active calls at its second site (stub).
    Calls1,
    /// The original changed the x87 depth (stub).
    X87,
    /// Pass-throughs: inactive (outside the cartraffic frame, disarmed,
    /// kill switch) (stub, `lock inc`).
    Inactive,
    /// Pass-throughs: `ecx` is not the cartraffic object (stub, `lock`).
    OtherThis,
    /// Pass-throughs: not the main thread (stub, `lock`).
    Thread,
    /// Kept: [`Skip::Abi`].
    Abi,
    /// Kept: [`Skip::Removed`].
    Removed,
    /// Kept: [`Skip::BadIndex`].
    BadIndex,
    /// Kept: [`Skip::NotFound`].
    NotFound,
    /// Kept: [`Skip::TripUnreadable`].
    TripUnreadable,
    /// Kept: [`Skip::Bit4`].
    Bit4,
    /// Kept: [`Skip::Guard`].
    Guard,
    /// Kept: [`Skip::Formula`].
    Formula,
    /// Kept: [`Skip::Slow`].
    Slow,
    /// Horizons rewritten (`all`) or swapped (readers).
    Rewritten,
    /// Stop-line swaps whose "still there" check failed after the call
    /// (a tripwire: the restore is done anyway; should never fire).
    Tripwire,
    /// Kept: [`Skip::Group`] (§36.25: not in this reader's group).
    Group,
    /// Refreshes of the trip-record window ([`TripWindow`]) made by this
    /// reader's bodies (about one per cartraffic frame in all readers
    /// together).
    Refresh,
    /// Kept: [`Skip::AltOff`] (§36.27: an OFF block).
    AltOff,
    /// Sum of `H − H'` in mm, low word.
    ReducedMmLo,
    /// High word.
    ReducedMmHi,
    /// Largest single `H − H'` (`f32` bits of a non-negative value, so the
    /// integer order is the float order; 0 = none).
    MaxReduction,
}

/// Number of [`HorizonCell`]s.
pub const CELLS: usize = HorizonCell::MaxReduction as usize + 1;
/// Plain counters: the cells before the sum.
pub const COUNTS: usize = HorizonCell::ReducedMmLo as usize;
const _: () = assert!(CELLS == COUNTS + 3);
const _: () = assert!(HorizonCell::Calls1 as usize == HorizonCell::Calls0 as usize + 1);
// The stubs address the first six cells by offset.
const _: () = assert!(
    HorizonCell::Calls0 as usize == 0
        && HorizonCell::X87 as usize == 2
        && HorizonCell::Inactive as usize == 3
        && HorizonCell::OtherThis as usize == 4
        && HorizonCell::Thread as usize == 5
);
const _: () = assert!(HorizonCell::AltOff as usize + 1 == COUNTS);

/// The cell counting a skip reason.
#[must_use]
pub const fn skip_cell(s: Skip) -> HorizonCell {
    match s {
        Skip::Abi => HorizonCell::Abi,
        Skip::Removed => HorizonCell::Removed,
        Skip::BadIndex => HorizonCell::BadIndex,
        Skip::NotFound => HorizonCell::NotFound,
        Skip::TripUnreadable => HorizonCell::TripUnreadable,
        Skip::Bit4 => HorizonCell::Bit4,
        Skip::Guard => HorizonCell::Guard,
        Skip::Formula => HorizonCell::Formula,
        Skip::Slow => HorizonCell::Slow,
        Skip::Group => HorizonCell::Group,
        Skip::AltOff => HorizonCell::AltOff,
    }
}

/// Millimetres of a non-negative distance (saturating).
#[must_use]
pub fn to_mm(x: f32) -> u32 {
    if x > 0.0 {
        // Saturating float-to-int conversion; no panic.
        (x * 1000.0 + 0.5) as u32
    } else {
        0
    }
}

/// Main thread only: a plain read-modify-write, like the stub's `inc`.
#[inline]
fn bump(c: &AtomicU32) {
    c.store(c.load(Ordering::Relaxed).wrapping_add(1), Ordering::Relaxed);
}

/// The counter cells of one reader (static instances; the stubs address
/// their first cells by offset).
#[repr(C)]
#[derive(Debug)]
pub struct HorizonCells {
    /// [`HorizonCell`] values.
    pub cells: [AtomicU32; CELLS],
}

impl Default for HorizonCells {
    fn default() -> Self {
        Self::new()
    }
}

impl HorizonCells {
    /// Zeroed.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            cells: [const { AtomicU32::new(0) }; CELLS],
        }
    }

    fn cell(&self, c: HorizonCell) -> &AtomicU32 {
        // `c as usize < CELLS` by construction.
        &self.cells[c as usize]
    }

    /// Increments one cell (main thread).
    pub fn bump(&self, c: HorizonCell) {
        bump(self.cell(c));
    }

    /// One cell's value.
    #[must_use]
    pub fn get(&self, c: HorizonCell) -> u32 {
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
    }
}

/// Counts one evaluated call (main thread).
pub fn record(cells: &HorizonCells, d: &Decision) {
    if let Some(s) = d.skip {
        cells.bump(skip_cell(s));
        return;
    }
    record_rewritten(cells, d.reduction);
}

/// Counts one rewrite or swap of `H − H' = reduction`: `Rewritten`, the
/// sum in mm (with the carry) and the maximum (main thread). The tail of
/// [`record`]; the lean bodies (§36.26) call it directly.
#[inline(always)]
pub fn record_rewritten(cells: &HorizonCells, reduction: f32) {
    use HorizonCell as C;
    cells.bump(C::Rewritten);
    let mm = to_mm(reduction);
    let lo = cells.cell(C::ReducedMmLo);
    let n = lo.load(Ordering::Relaxed).wrapping_add(mm);
    lo.store(n, Ordering::Relaxed);
    if n < mm {
        cells.bump(C::ReducedMmHi);
    }
    let r = if reduction > 0.0 {
        reduction.to_bits()
    } else {
        0
    };
    let m = cells.cell(C::MaxReduction);
    if r > m.load(Ordering::Relaxed) {
        m.store(r, Ordering::Relaxed);
    }
}

/// A copy of the totals of one reader.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HorizonSnapshot {
    /// Plain counters ([`HorizonCell`] `0..COUNTS`).
    pub counts: [u64; COUNTS],
    /// Sum of `H − H'`, mm.
    pub reduced_mm: u64,
    /// Largest single `H − H'` (`f32` bits; 0 = none).
    pub max_bits: u32,
    /// Cartraffic frames folded.
    pub frames: u64,
}

impl HorizonSnapshot {
    /// One counter.
    #[must_use]
    pub fn n(&self, c: HorizonCell) -> u64 {
        self.counts.get(c as usize).copied().unwrap_or(0)
    }

    /// `self - base` for the counters and the sum (saturating); the maximum
    /// is `self`'s (the hourly line passes the hour's own).
    #[must_use]
    pub fn delta(&self, base: &Self) -> Self {
        let mut d = *self;
        for (x, b) in d.counts.iter_mut().zip(base.counts) {
            *x = x.saturating_sub(b);
        }
        d.reduced_mm = d.reduced_mm.saturating_sub(base.reduced_mm);
        d.frames = d.frames.saturating_sub(base.frames);
        d
    }
}

/// 64-bit totals of one reader, the run's largest reduction and the
/// current hour's.
#[derive(Debug)]
pub struct HorizonStats {
    counts: [AtomicU64; COUNTS],
    reduced_mm: AtomicU64,
    frames: AtomicU64,
    max_run: AtomicU32,
    max_hour: AtomicU32,
}

impl Default for HorizonStats {
    fn default() -> Self {
        Self::new()
    }
}

impl HorizonStats {
    /// Zeroed.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            counts: [const { AtomicU64::new(0) }; COUNTS],
            reduced_mm: AtomicU64::new(0),
            frames: AtomicU64::new(0),
            max_run: AtomicU32::new(0),
            max_hour: AtomicU32::new(0),
        }
    }

    /// Folds one frame's cells. Never inlined; every 64-bit add goes
    /// through [`add64`] (§36.10: no inlined function with two or more
    /// 64-bit atomic adds); zero cells add nothing.
    #[inline(never)]
    pub fn fold(&self, c: &[u32; CELLS]) {
        add64(&self.frames, 1);
        for (d, v) in self.counts.iter().zip(c) {
            if *v != 0 {
                add64(d, u64::from(*v));
            }
        }
        let lo = c
            .get(HorizonCell::ReducedMmLo as usize)
            .copied()
            .unwrap_or(0);
        let hi = c
            .get(HorizonCell::ReducedMmHi as usize)
            .copied()
            .unwrap_or(0);
        let mm = (u64::from(hi) << 32) | u64::from(lo);
        if mm != 0 {
            add64(&self.reduced_mm, mm);
        }
        let m = c
            .get(HorizonCell::MaxReduction as usize)
            .copied()
            .unwrap_or(0);
        if m != 0 {
            for x in [&self.max_run, &self.max_hour] {
                if m > x.load(Ordering::Relaxed) {
                    x.store(m, Ordering::Relaxed);
                }
            }
        }
    }

    /// The totals and the run's maximum.
    #[must_use]
    pub fn snapshot(&self) -> HorizonSnapshot {
        let mut s = HorizonSnapshot::default();
        for (d, v) in s.counts.iter_mut().zip(&self.counts) {
            *d = v.load(Ordering::Relaxed);
        }
        s.reduced_mm = self.reduced_mm.load(Ordering::Relaxed);
        s.frames = self.frames.load(Ordering::Relaxed);
        s.max_bits = self.max_run.load(Ordering::Relaxed);
        s
    }

    /// The current hour's maximum; starts a new hour.
    #[must_use]
    pub fn take_hour_max(&self) -> u32 {
        self.max_hour.swap(0, Ordering::AcqRel)
    }

    /// Zeroes everything.
    pub fn reset(&self) {
        for v in self.counts.iter().chain([&self.reduced_mm, &self.frames]) {
            v.store(0, Ordering::Relaxed);
        }
        self.max_run.store(0, Ordering::Relaxed);
        self.max_hour.store(0, Ordering::Relaxed);
    }
}

// ---------------------------------------------------------------------------
// §36.25 the trip-record window: `vmax` without a `VirtualQuery` per car.

/// The window's state word.
const WIN_EMPTY: u32 = 0;
/// Validated: `[veh+0xc] == owner`, `[owner+0x14] == base`, `limit` bytes
/// readable from `base`.
const WIN_OK: u32 = 1;
/// The last refresh failed for this `veh` / owner word: every car of this
/// owner is [`Skip::TripUnreadable`] until the next frame or a new owner
/// word (no refresh per car).
const WIN_FAILED: u32 = 2;

/// The bytes a window may cover: every record of `transIdx < 16,384`.
pub const WINDOW_CAP: u32 = MAX_IDX * FACTS.rec_stride;
const _: () = assert!((MAX_IDX - 1) * FACTS.rec_stride + FACTS.rec_vmax + 4 <= WINDOW_CAP);

/// The validated window over the trip record array (main thread only).
/// [`Self::refresh`] (the slow path) validates `owner = [veh+0xc]` and
/// `base = [owner+0x14]` through the fail-closed reader and measures the
/// readable bytes from `base` (capped at [`WINDOW_CAP`]); the hot path
/// ([`Self::vmax`]) then needs raw reads only: `[veh+0xc]` (`veh` is the
/// callee's `this`, which the game dereferences in this call), `[owner +
/// 0x14]` (owner validated by the refresh and still the vehicle's) and the
/// record word inside the validated bytes. The window is invalidated at
/// each cartraffic frame begin, so it is validated at least once per
/// engine tick, as the tick cache is.
#[derive(Debug, Default)]
pub struct TripWindow {
    state: AtomicU32,
    veh: AtomicU32,
    owner: AtomicU32,
    base: AtomicU32,
    limit: AtomicU32,
    /// §36.26: the largest `idx` whose `vmax` word lies inside `limit`
    /// (`(limit − 0x58) / 0x5c`; set with `WIN_OK`), for [`Self::vmax_lean`].
    max_idx: AtomicU32,
}

/// One look into the window.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Look {
    /// The record word.
    Hit(u32),
    /// Kept: outside the validated bytes, or the refresh failed for this
    /// owner word (no refresh).
    Miss,
    /// Empty, another `veh`, another owner or base word: refresh.
    Stale,
}

impl TripWindow {
    /// Empty.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            state: AtomicU32::new(WIN_EMPTY),
            veh: AtomicU32::new(0),
            owner: AtomicU32::new(0),
            base: AtomicU32::new(0),
            limit: AtomicU32::new(0),
            max_idx: AtomicU32::new(0),
        }
    }

    /// Empty (each cartraffic frame begin, install, drain).
    pub fn invalidate(&self) {
        self.state.store(WIN_EMPTY, Ordering::Relaxed);
        self.limit.store(0, Ordering::Relaxed);
    }

    /// `(state, base, limit)` for the tests and the log.
    #[must_use]
    pub fn peek(&self) -> (u32, u32, u32) {
        (
            self.state.load(Ordering::Relaxed),
            self.base.load(Ordering::Relaxed),
            self.limit.load(Ordering::Relaxed),
        )
    }

    #[inline(always)]
    fn look(&self, read: &impl Fn(u32) -> u32, veh: u32, idx: u32) -> Look {
        let f = FACTS;
        let st = self.state.load(Ordering::Relaxed);
        if st == WIN_EMPTY || veh != self.veh.load(Ordering::Relaxed) {
            return Look::Stale;
        }
        let owner = read(veh.wrapping_add(f.veh_trips));
        if owner != self.owner.load(Ordering::Relaxed) {
            return Look::Stale;
        }
        if st != WIN_OK {
            return Look::Miss;
        }
        let base = self.base.load(Ordering::Relaxed);
        if read(owner.wrapping_add(f.trips_base)) != base {
            return Look::Stale;
        }
        let end = idx
            .checked_mul(f.rec_stride)
            .and_then(|o| o.checked_add(f.rec_vmax + 4));
        match end {
            Some(e) if e <= self.limit.load(Ordering::Relaxed) => {
                Look::Hit(read(base.wrapping_add(e - 4)))
            }
            _ => Look::Miss,
        }
    }

    /// The slow path: validates the window for `veh` (`checked` = the
    /// fail-closed reader, `readable(addr, cap)` = the readable bytes from
    /// `addr`, capped). Returns `true` if the window is usable.
    pub fn refresh(
        &self,
        read: &impl Fn(u32) -> u32,
        checked: &impl Fn(u32) -> Option<u32>,
        readable: &impl Fn(u32, u32) -> u32,
        veh: u32,
    ) -> bool {
        let f = FACTS;
        let word = read(veh.wrapping_add(f.veh_trips));
        let got = checked(veh.wrapping_add(f.veh_trips))
            .filter(|o| *o == word && ptr_ok(*o))
            .and_then(|o| checked(o.wrapping_add(f.trips_base)))
            .filter(|b| ptr_ok(*b))
            .map(|b| (b, readable(b, WINDOW_CAP).min(WINDOW_CAP)))
            .filter(|(_, l)| *l >= f.rec_vmax + 4);
        self.veh.store(veh, Ordering::Relaxed);
        self.owner.store(word, Ordering::Relaxed);
        let (base, limit, st) = match got {
            Some((b, l)) => (b, l, WIN_OK),
            None => (0, 0, WIN_FAILED),
        };
        self.base.store(base, Ordering::Relaxed);
        self.limit.store(limit, Ordering::Relaxed);
        // `idx·0x5c + 0x58 <= limit ⇔ idx <= (limit − 0x58) / 0x5c` (limit
        // >= 0x58 when the window holds).
        self.max_idx.store(
            limit.saturating_sub(f.rec_vmax + 4) / f.rec_stride,
            Ordering::Relaxed,
        );
        self.state.store(st, Ordering::Relaxed);
        st == WIN_OK
    }

    /// `vmax` bits of the car `idx` (`0 <= idx < 16,384`): raw reads when
    /// the window holds; else one refresh (`refreshed` is called) and one
    /// more look; `None` = [`Skip::TripUnreadable`].
    pub fn vmax(
        &self,
        read: &impl Fn(u32) -> u32,
        checked: &impl Fn(u32) -> Option<u32>,
        readable: &impl Fn(u32, u32) -> u32,
        veh: u32,
        idx: u32,
        refreshed: &impl Fn(),
    ) -> Option<u32> {
        match self.look(read, veh, idx) {
            Look::Hit(v) => return Some(v),
            Look::Miss => return None,
            Look::Stale => {}
        }
        refreshed();
        let _ = self.refresh(read, checked, readable, veh);
        match self.look(read, veh, idx) {
            Look::Hit(v) => Some(v),
            Look::Miss | Look::Stale => None,
        }
    }

    /// §36.26: [`Self::vmax`] with the hit path inlined into the lean
    /// bodies: when the window holds for `veh` and the owner and base words
    /// are unchanged, the record word (or `None` outside the validated
    /// bytes) with four compares; anything else is [`Self::vmax`] itself,
    /// out of line. The same result and the same `refreshed` calls for
    /// every `idx < 16,384` (tested against [`Self::vmax`]).
    #[inline(always)]
    pub fn vmax_lean(
        &self,
        read: &impl Fn(u32) -> u32,
        checked: &impl Fn(u32) -> Option<u32>,
        readable: &impl Fn(u32, u32) -> u32,
        veh: u32,
        idx: u32,
        refreshed: &impl Fn(),
    ) -> Option<u32> {
        let f = FACTS;
        if self.state.load(Ordering::Relaxed) == WIN_OK && veh == self.veh.load(Ordering::Relaxed) {
            let owner = read(veh.wrapping_add(f.veh_trips));
            let base = self.base.load(Ordering::Relaxed);
            if owner == self.owner.load(Ordering::Relaxed)
                && read(owner.wrapping_add(f.trips_base)) == base
            {
                // As `look`: `Hit` inside the validated bytes, else `Miss`.
                return if idx <= self.max_idx.load(Ordering::Relaxed) {
                    Some(read(
                        base.wrapping_add(idx.wrapping_mul(f.rec_stride))
                            .wrapping_add(f.rec_vmax),
                    ))
                } else {
                    None
                };
            }
        }
        self.vmax_slow(read, checked, readable, veh, idx, refreshed)
    }

    /// [`Self::vmax`], out of line (the refresh path of [`Self::vmax_lean`]).
    #[cold]
    #[inline(never)]
    fn vmax_slow(
        &self,
        read: &impl Fn(u32) -> u32,
        checked: &impl Fn(u32) -> Option<u32>,
        readable: &impl Fn(u32, u32) -> u32,
        veh: u32,
        idx: u32,
        refreshed: &impl Fn(),
    ) -> Option<u32> {
        self.vmax(read, checked, readable, veh, idx, refreshed)
    }
}

// ---------------------------------------------------------------------------
// §36.25 the group speed sampler (pure part, cells, totals, lines).

/// Number of car groups (`transIdx & 7`).
pub const GROUPS: usize = 8;
/// The group of a car: `transIdx & GROUP_MASK`.
pub const GROUP_MASK: u32 = 7;
const _: () = assert!(GROUPS == GROUP_MASK as usize + 1);

// Flag bits of `[A+0x40]` [V] (§36.21 table "Flags `[+0x40]`", used in
// §36.23): bit 0 stop mode, bit 2 leader binding, bit 4 stop-line binding,
// bits 5 to 8 wait states.
/// Bit 0: stop mode.
pub const FLAG_STOP: u32 = 0x1;
/// Bit 2: bound to a leader.
pub const FLAG_LEAD: u32 = 0x4;
/// Bit 4: bound to a stop line.
pub const FLAG_LINE: u32 = 0x10;
/// Bits 5 to 8: the wait states.
pub const FLAG_WAIT: u32 = 0x1E0;
/// A sample is "free" when none of these is set.
pub const FLAG_NOT_FREE: u32 = FLAG_STOP | FLAG_LEAD | FLAG_LINE | FLAG_WAIT;
const _: () = assert!(FLAG_NOT_FREE == 0x1F5);
/// `below`: a free sample with `target < BELOW_FRACTION · vmax` (the
/// meaning of `[A+0x160]` is not verified; a diagnostic only).
pub const BELOW_FRACTION: f32 = 0.98;
/// `q16` caps `v / vmax` at this.
pub const Q_CAP: f32 = 4.0;
/// `q16` scale (`1.0` = 65,536).
pub const Q_ONE: f32 = 65_536.0;

/// One valid sample.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GroupSample {
    /// `transIdx & 7`.
    pub group: usize,
    /// `to_mm(v)`.
    pub v_mm: u32,
    /// [`q16`]`(v, vmax)`.
    pub q16: u32,
    /// `[A+0x40]`.
    pub flags: u32,
    /// Free and `target < 0.98 · vmax` (target finite).
    pub below: bool,
}

/// The sample of one links-site call.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Sample {
    /// The sampler is off.
    #[default]
    Off,
    /// No sample: the car was not located, `vmax` not readable, or `v` /
    /// `vmax` not plausible.
    Invalid,
    /// A sample.
    Valid(GroupSample),
}

/// `round(min(v / vmax, 4) · 65536)` (round half up, saturating); `v >= 0`,
/// `vmax > 0`, both finite (a huge ratio is capped).
#[must_use]
pub fn q16(v: f32, vmax: f32) -> u32 {
    let r = v / vmax;
    let r = if r < Q_CAP { r } else { Q_CAP };
    if r > 0.0 {
        // Saturating float-to-int conversion; no panic.
        (r * Q_ONE + 0.5) as u32
    } else {
        0
    }
}

/// `true` if `flags` has none of stop mode, leader binding, stop-line
/// binding, wait.
#[must_use]
pub const fn is_free(flags: u32) -> bool {
    flags & FLAG_NOT_FREE == 0
}

/// Classifies one located car: valid when `v` and `vmax` are finite, `v >=
/// 0` and `vmax > 0`.
#[must_use]
pub fn classify_sample(idx: u32, v: f32, vmax: f32, flags: u32, target: f32) -> Sample {
    if !(v.is_finite() && vmax.is_finite() && v >= 0.0 && vmax > 0.0) {
        return Sample::Invalid;
    }
    Sample::Valid(GroupSample {
        group: (idx & GROUP_MASK) as usize,
        v_mm: to_mm(v),
        q16: q16(v, vmax),
        flags,
        below: is_free(flags) && target.is_finite() && target < BELOW_FRACTION * vmax,
    })
}

/// The per-group cells (plain `u32`; the sums are low / high word pairs).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum GroupCell {
    /// Samples.
    N = 0,
    /// Sum of `to_mm(v)`, low word.
    VMmLo,
    /// High word.
    VMmHi,
    /// Sum of `q16`, low word.
    QLo,
    /// High word.
    QHi,
    /// Free samples.
    Free,
    /// Sum of `q16` over the free samples, low word.
    QFreeLo,
    /// High word.
    QFreeHi,
    /// Stop mode (bit 0).
    Stop,
    /// Leader binding (bit 2).
    Lead,
    /// Stop-line binding (bit 4).
    Line,
    /// Wait states (bits 5 to 8).
    Wait,
    /// Free and `target < 0.98 · vmax` (diagnostic).
    Below,
}

/// Cells per group.
pub const GROUP_CELLS: usize = GroupCell::Below as usize + 1;

/// The totals per group (`u64`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum GroupTotal {
    /// Samples.
    N = 0,
    /// Sum of `to_mm(v)`.
    VMm,
    /// Sum of `q16`.
    Q,
    /// Free samples.
    Free,
    /// Sum of `q16` over the free samples.
    QFree,
    /// Stop mode.
    Stop,
    /// Leader binding.
    Lead,
    /// Stop-line binding.
    Line,
    /// Wait states.
    Wait,
    /// Free and below `0.98 · vmax` (target).
    Below,
}

/// Totals per group.
pub const GROUP_TOTALS: usize = GroupTotal::Below as usize + 1;

/// One frame's cells (the take of [`GroupCells`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GroupFrame {
    /// Per group, [`GroupCell`] values.
    pub cells: [[u32; GROUP_CELLS]; GROUPS],
    /// Invalid samples.
    pub invalid: u32,
}

/// A frame's totals of one group: the counters, the sums as `hi:lo`.
#[must_use]
pub fn group_totals(c: &[u32; GROUP_CELLS]) -> [u64; GROUP_TOTALS] {
    use GroupCell as C;
    let w = |x: C| u64::from(c[x as usize]);
    let pair = |lo: C, hi: C| (w(hi) << 32) | w(lo);
    [
        w(C::N),
        pair(C::VMmLo, C::VMmHi),
        pair(C::QLo, C::QHi),
        w(C::Free),
        pair(C::QFreeLo, C::QFreeHi),
        w(C::Stop),
        w(C::Lead),
        w(C::Line),
        w(C::Wait),
        w(C::Below),
    ]
}

/// The live per-group cells (main thread; folded once per cartraffic
/// frame).
#[repr(C)]
#[derive(Debug)]
pub struct GroupCells {
    /// Per group, [`GroupCell`] values.
    pub cells: [[AtomicU32; GROUP_CELLS]; GROUPS],
    /// Invalid samples (not per group).
    pub invalid: AtomicU32,
}

impl Default for GroupCells {
    fn default() -> Self {
        Self::new()
    }
}

/// `lo += x` with the carry into `hi` (main thread).
#[inline]
fn add_carry(lo: &AtomicU32, hi: &AtomicU32, x: u32) {
    let n = lo.load(Ordering::Relaxed).wrapping_add(x);
    lo.store(n, Ordering::Relaxed);
    if n < x {
        bump(hi);
    }
}

impl GroupCells {
    /// Zeroed.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            cells: [const { [const { AtomicU32::new(0) }; GROUP_CELLS] }; GROUPS],
            invalid: AtomicU32::new(0),
        }
    }

    /// One cell's value.
    #[must_use]
    pub fn get(&self, g: usize, c: GroupCell) -> u32 {
        self.cells[g & GROUP_MASK as usize][c as usize].load(Ordering::Relaxed)
    }

    /// Counts one sample (main thread; no-op for [`Sample::Off`]).
    pub fn record(&self, s: &Sample) {
        use GroupCell as C;
        let x = match s {
            Sample::Off => return,
            Sample::Invalid => {
                bump(&self.invalid);
                return;
            }
            Sample::Valid(x) => x,
        };
        let c = &self.cells[x.group & GROUP_MASK as usize];
        let at = |k: C| &c[k as usize];
        bump(at(C::N));
        add_carry(at(C::VMmLo), at(C::VMmHi), x.v_mm);
        add_carry(at(C::QLo), at(C::QHi), x.q16);
        if is_free(x.flags) {
            bump(at(C::Free));
            add_carry(at(C::QFreeLo), at(C::QFreeHi), x.q16);
            if x.below {
                bump(at(C::Below));
            }
        }
        for (bit, k) in [
            (FLAG_STOP, C::Stop),
            (FLAG_LEAD, C::Lead),
            (FLAG_LINE, C::Line),
            (FLAG_WAIT, C::Wait),
        ] {
            if x.flags & bit != 0 {
                bump(at(k));
            }
        }
    }

    /// Takes (reads and resets) every cell.
    #[must_use]
    pub fn take(&self) -> GroupFrame {
        let mut out = GroupFrame {
            cells: [[0; GROUP_CELLS]; GROUPS],
            invalid: self.invalid.swap(0, Ordering::AcqRel),
        };
        for (d, g) in out.cells.iter_mut().zip(&self.cells) {
            for (x, c) in d.iter_mut().zip(g) {
                *x = c.swap(0, Ordering::AcqRel);
            }
        }
        out
    }

    /// Resets every cell.
    pub fn reset(&self) {
        let _ = self.take();
    }
}

/// A copy of the group totals.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GroupSnapshot {
    /// Per group, [`GroupTotal`] values.
    pub g: [[u64; GROUP_TOTALS]; GROUPS],
    /// Invalid samples.
    pub invalid: u64,
    /// Cartraffic frames folded.
    pub frames: u64,
    /// Stage-1 links-site calls (filled from the `all` cells by the
    /// caller; 0 otherwise).
    pub links_calls: u64,
    /// x87 depth changes at the stage-1 sites (likewise).
    pub x87: u64,
    /// Trip-window refreshes at the stage-1 sites (likewise).
    pub refreshes: u64,
}

impl GroupSnapshot {
    /// One total.
    #[must_use]
    pub fn n(&self, g: usize, t: GroupTotal) -> u64 {
        self.g
            .get(g)
            .and_then(|x| x.get(t as usize))
            .copied()
            .unwrap_or(0)
    }

    /// §36.27: `self + o` (saturating), the two phases together.
    #[must_use]
    pub fn plus(&self, o: &Self) -> Self {
        let mut d = *self;
        for (x, b) in d.g.iter_mut().zip(&o.g) {
            for (y, c) in x.iter_mut().zip(b) {
                *y = y.saturating_add(*c);
            }
        }
        d.invalid = d.invalid.saturating_add(o.invalid);
        d.frames = d.frames.saturating_add(o.frames);
        d.links_calls = d.links_calls.saturating_add(o.links_calls);
        d.x87 = d.x87.saturating_add(o.x87);
        d.refreshes = d.refreshes.saturating_add(o.refreshes);
        d
    }

    /// `self - base` (saturating).
    #[must_use]
    pub fn delta(&self, base: &Self) -> Self {
        let mut d = *self;
        for (x, b) in d.g.iter_mut().zip(&base.g) {
            for (y, c) in x.iter_mut().zip(b) {
                *y = y.saturating_sub(*c);
            }
        }
        d.invalid = d.invalid.saturating_sub(base.invalid);
        d.frames = d.frames.saturating_sub(base.frames);
        d.links_calls = d.links_calls.saturating_sub(base.links_calls);
        d.x87 = d.x87.saturating_sub(base.x87);
        d.refreshes = d.refreshes.saturating_sub(base.refreshes);
        d
    }
}

/// The 64-bit group totals.
#[derive(Debug)]
pub struct GroupStats {
    g: [[AtomicU64; GROUP_TOTALS]; GROUPS],
    invalid: AtomicU64,
    frames: AtomicU64,
}

impl Default for GroupStats {
    fn default() -> Self {
        Self::new()
    }
}

impl GroupStats {
    /// Zeroed.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            g: [const { [const { AtomicU64::new(0) }; GROUP_TOTALS] }; GROUPS],
            invalid: AtomicU64::new(0),
            frames: AtomicU64::new(0),
        }
    }

    /// Folds one frame's cells. Never inlined; every 64-bit add goes
    /// through [`add64`]; zero cells add nothing.
    #[inline(never)]
    pub fn fold(&self, f: &GroupFrame) {
        add64(&self.frames, 1);
        if f.invalid != 0 {
            add64(&self.invalid, u64::from(f.invalid));
        }
        for (t, c) in self.g.iter().zip(&f.cells) {
            for (d, v) in t.iter().zip(group_totals(c)) {
                if v != 0 {
                    add64(d, v);
                }
            }
        }
    }

    /// The totals (`links_calls`, `x87`, `refreshes` 0).
    #[must_use]
    pub fn snapshot(&self) -> GroupSnapshot {
        let mut s = GroupSnapshot::default();
        for (d, v) in s.g.iter_mut().zip(&self.g) {
            for (x, y) in d.iter_mut().zip(v) {
                *x = y.load(Ordering::Relaxed);
            }
        }
        s.invalid = self.invalid.load(Ordering::Relaxed);
        s.frames = self.frames.load(Ordering::Relaxed);
        s
    }

    /// Zeroes everything.
    pub fn reset(&self) {
        for v in self.g.iter().flatten().chain([&self.invalid, &self.frames]) {
            v.store(0, Ordering::Relaxed);
        }
    }
}

/// The `g=…` line body of one group (raw integer totals).
pub struct GroupLine<'a> {
    /// The group.
    pub g: usize,
    /// The totals (whole run or delta).
    pub s: &'a GroupSnapshot,
}

impl core::fmt::Display for GroupLine<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        use GroupTotal as T;
        let n = |t| self.s.n(self.g, t);
        write!(
            f,
            "g={} n={} v_mm={} q={} n_free={} q_free={} stop={} lead={} line={} wait={} below={}",
            self.g,
            n(T::N),
            n(T::VMm),
            n(T::Q),
            n(T::Free),
            n(T::QFree),
            n(T::Stop),
            n(T::Lead),
            n(T::Line),
            n(T::Wait),
            n(T::Below),
        )
    }
}

/// §36.27: the `g=… b=on|off …` line body of one group in one phase (the
/// [`GroupLine`] fields after `b=`).
pub struct GroupLineAlt<'a> {
    /// The group.
    pub g: usize,
    /// The phase (`true` = ON).
    pub on: bool,
    /// The totals of that phase (whole run or delta).
    pub s: &'a GroupSnapshot,
}

impl core::fmt::Display for GroupLineAlt<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        use GroupTotal as T;
        let n = |t| self.s.n(self.g, t);
        write!(
            f,
            "g={} b={} n={} v_mm={} q={} n_free={} q_free={} stop={} lead={} line={} wait={} below={}",
            self.g,
            if self.on { "on" } else { "off" },
            n(T::N),
            n(T::VMm),
            n(T::Q),
            n(T::Free),
            n(T::QFree),
            n(T::Stop),
            n(T::Lead),
            n(T::Line),
            n(T::Wait),
            n(T::Below),
        )
    }
}

/// §36.27: the summary line body with alternation: [`GroupSummary`] of both
/// phases together, then ` alt_on_frames=… alt_off_frames=…` (the frames
/// folded in each phase).
pub struct GroupSummaryAlt<'a> {
    /// ON totals (whole run or delta).
    pub on: &'a GroupSnapshot,
    /// OFF totals.
    pub off: &'a GroupSnapshot,
    /// The installed mode.
    pub mode: Mode,
}

impl core::fmt::Display for GroupSummaryAlt<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let both = self.on.plus(self.off);
        write!(
            f,
            "{} alt_on_frames={} alt_off_frames={}",
            GroupSummary {
                s: &both,
                mode: self.mode
            },
            self.on.frames,
            self.off.frames
        )
    }
}

/// The summary line body of the sampler.
pub struct GroupSummary<'a> {
    /// The totals (whole run or delta).
    pub s: &'a GroupSnapshot,
    /// The installed mode.
    pub mode: Mode,
}

impl core::fmt::Display for GroupSummary<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "frames={} invalid={} links_calls={} x87={} refreshes={} gate={} sampler={}",
            self.s.frames,
            self.s.invalid,
            self.s.links_calls,
            self.s.x87,
            self.s.refreshes,
            if self.mode.groups { "on" } else { "off" },
            if self.mode.links_sample_only {
                "sample-only"
            } else {
                "with-all"
            },
        )
    }
}

// ---------------------------------------------------------------------------
// The live state and the frame scope.

/// The stubs' switch and the settings the bodies read.
#[repr(C)]
#[derive(Debug)]
pub struct HorizonState {
    /// `1` while inside the cartraffic `DtUpdate` with the kill switch
    /// clear (the stubs' first test); `0` otherwise.
    pub active: AtomicU32,
    /// `1` while armed (installed and not disarmed).
    pub armed: AtomicU32,
    /// [`RefStep`] kind (0 factor, 1 step).
    pub rule_kind: AtomicU32,
    /// Its value bits.
    pub rule_bits: AtomicU32,
    /// Stop-line floor bits.
    pub stop_min_bits: AtomicU32,
    /// Speed threshold bits.
    pub min_v_bits: AtomicU32,
    /// §36.25 [`Mode::groups`] (`0` / `1`).
    pub groups: AtomicU32,
    /// §36.25 [`Mode::sample`] (`0` / `1`).
    pub sample: AtomicU32,
    /// §36.25 [`Mode::links_sample_only`] (`0` / `1`).
    pub links_sample_only: AtomicU32,
    /// §36.28: the `h` bits the cached reference step is for
    /// ([`swap::H_NONE`] = none; the `h` swap stubs compare `[veh+0x29c]`
    /// with this word). Main thread.
    pub h_seen: AtomicU32,
    /// §36.28: the reference step bits for [`Self::h_seen`] (`h` itself
    /// when a guard failed; [`swap::H_NONE`] with it).
    pub h_ref: AtomicU32,
}

impl Default for HorizonState {
    fn default() -> Self {
        Self::new()
    }
}

impl HorizonState {
    /// Disarmed.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            active: AtomicU32::new(0),
            armed: AtomicU32::new(0),
            rule_kind: AtomicU32::new(0),
            rule_bits: AtomicU32::new(0),
            stop_min_bits: AtomicU32::new(0),
            min_v_bits: AtomicU32::new(0),
            groups: AtomicU32::new(0),
            sample: AtomicU32::new(0),
            links_sample_only: AtomicU32::new(0),
            h_seen: AtomicU32::new(swap::H_NONE),
            h_ref: AtomicU32::new(swap::H_NONE),
        }
    }

    /// The §36.25 mode now (all off = the behaviour without groups and
    /// sampler).
    #[must_use]
    pub fn mode(&self) -> Mode {
        Mode {
            groups: self.groups.load(Ordering::Relaxed) != 0,
            sample: self.sample.load(Ordering::Relaxed) != 0,
            links_sample_only: self.links_sample_only.load(Ordering::Relaxed) != 0,
        }
    }

    /// Sets the §36.25 mode (install / tests; before [`HorizonScope::arm`]).
    pub fn set_mode(&self, m: Mode) {
        self.groups.store(u32::from(m.groups), Ordering::Relaxed);
        self.sample.store(u32::from(m.sample), Ordering::Relaxed);
        self.links_sample_only
            .store(u32::from(m.links_sample_only), Ordering::Relaxed);
    }

    /// Stores the settings (the words [`Self::settings`] reads; [`HorizonScope::arm`]
    /// and the tests).
    pub fn set_settings(&self, s: &Settings) {
        let (kind, bits) = s.rule.word();
        self.rule_kind.store(kind, Ordering::Relaxed);
        self.rule_bits.store(bits, Ordering::Relaxed);
        self.stop_min_bits
            .store(s.stop_min.to_bits(), Ordering::Relaxed);
        self.min_v_bits.store(s.min_v.to_bits(), Ordering::Relaxed);
    }

    /// The settings now.
    #[must_use]
    pub fn settings(&self) -> Settings {
        Settings {
            rule: RefStep::from_word(
                self.rule_kind.load(Ordering::Relaxed),
                self.rule_bits.load(Ordering::Relaxed),
            ),
            stop_min: f32::from_bits(self.stop_min_bits.load(Ordering::Relaxed)),
            min_v: f32::from_bits(self.min_v_bits.load(Ordering::Relaxed)),
        }
    }

    /// `true` while armed.
    #[must_use]
    pub fn armed(&self) -> bool {
        self.armed.load(Ordering::Acquire) != 0
    }

    /// §36.28: forgets the cached reference step (arm, disarm, drain and
    /// every cartraffic frame begin): both words [`swap::H_NONE`], so the
    /// next swap runs the slow path at least once, and an `h` with the
    /// [`swap::H_NONE`] pattern (a NaN) would get its own bits back.
    ///
    /// `h_seen` is stored first, `h_ref` second (release): the stub reads
    /// `h_ref` first and compares `h_seen` second, so even when another
    /// thread (drain, a caught panic) invalidates during a swap, a stub
    /// that finds its `h` in `h_seen` holds the step filled for that `h`,
    /// never the empty pattern.
    pub fn invalidate_ref(&self) {
        self.h_seen.store(swap::H_NONE, Ordering::Relaxed);
        self.h_ref.store(swap::H_NONE, Ordering::Release);
    }

    /// §36.28: the cached reference step for the `h` bits `h`, as the swap
    /// stub finds it (`h_ref` read first, then the compare with `h_seen`;
    /// `None` = the stub takes the slow path).
    #[must_use]
    pub fn ref_cached(&self, h: u32) -> Option<u32> {
        let r = self.h_ref.load(Ordering::Acquire);
        (self.h_seen.load(Ordering::Relaxed) == h).then_some(r)
    }

    /// §36.28: the slow path of the `h` swap stubs: computes the
    /// reference step for the `h` bits `h` ([`swap::h_ref_bits`] with the
    /// live settings), counts the call ([`swap::SwapCell::Slow`]) and a
    /// guard failure ([`swap::SwapCell::Kept`]: the reference step is `h`
    /// itself, so the car keeps the game's horizon), stores the pair and
    /// returns the reference step.
    pub fn ref_fill(&self, h: u32, cells: &swap::SwapCells) -> u32 {
        cells.bump(swap::SwapCell::Slow);
        let r = match swap::h_ref_bits(&self.settings(), h) {
            Some(r) => r,
            None => {
                cells.bump(swap::SwapCell::Kept);
                h
            }
        };
        self.h_ref.store(r, Ordering::Relaxed);
        self.h_seen.store(h, Ordering::Release);
        r
    }
}

/// The frame scope, portable (the live slot-8 hook calls it with the
/// statics, the TEB thread id and the kill switch).
pub struct HorizonScope<'a> {
    /// Switch and settings.
    pub state: &'a HorizonState,
    /// Cartraffic identity (its own instance).
    pub ident: &'a FastIdent,
    /// Cells, per [`Reader`].
    pub cells: [&'a HorizonCells; 4],
    /// Totals, per [`Reader`].
    pub stats: [&'a HorizonStats; 4],
}

impl HorizonScope<'_> {
    /// Sets the settings, clears the cells and the totals, and arms (admit
    /// / tests only).
    pub fn arm(&self, s: &Settings) {
        self.state.active.store(0, Ordering::Release);
        self.state.armed.store(0, Ordering::Release);
        self.state.set_settings(s);
        self.state.invalidate_ref();
        for c in self.cells {
            c.reset();
        }
        for s in self.stats {
            s.reset();
        }
        self.state.armed.store(1, Ordering::Release);
    }

    /// Every call passes through from now on (any thread).
    pub fn disarm(&self) {
        self.state.armed.store(0, Ordering::Release);
        self.state.active.store(0, Ordering::Release);
        self.state.invalidate_ref();
    }

    /// Before the cartraffic `DtUpdate` original: active when armed, `this`
    /// is the recorded cartraffic object on the main thread and the kill
    /// switch is clear. Returns `true` for a cartraffic frame (whatever the
    /// kill switch); then [`Self::end`] must follow. §36.28: a cartraffic
    /// frame forgets the cached reference step.
    pub fn begin(&self, this: u32, tid: u32, tripped: bool) -> bool {
        if !self.state.armed() || !self.ident.is_car_frame(this, tid) {
            return false;
        }
        self.state.invalidate_ref();
        if !tripped {
            self.state.active.store(1, Ordering::Release);
        }
        true
    }

    /// After the original: inactive, every reader's cells folded once per
    /// frame.
    pub fn end(&self, began: bool) {
        self.state.active.store(0, Ordering::Release);
        if began {
            for (c, s) in self.cells.iter().zip(self.stats) {
                let v = c.take();
                s.fold(&v);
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

/// The live switch and settings.
pub static STATE: HorizonState = HorizonState::new();
/// The live cells of `all`.
pub static CELLS_LIVE: HorizonCells = HorizonCells::new();
/// The live cells of `curve`.
pub static CELLS_CURVE: HorizonCells = HorizonCells::new();
/// The live cells of `stopline`.
pub static CELLS_STOP: HorizonCells = HorizonCells::new();
/// The live cells of `stopline_box`.
pub static CELLS_STOP_BOX: HorizonCells = HorizonCells::new();
/// The live cartraffic identity.
pub static IDENT: FastIdent = FastIdent::new();
/// The live totals of `all`.
pub static STATS: HorizonStats = HorizonStats::new();
/// The live totals of `curve`.
pub static STATS_CURVE: HorizonStats = HorizonStats::new();
/// The live totals of `stopline`.
pub static STATS_STOP: HorizonStats = HorizonStats::new();
/// The live totals of `stopline_box`.
pub static STATS_STOP_BOX: HorizonStats = HorizonStats::new();
/// The installed readers this session ([`Reader`] mask, for the log
/// lines); cleared at drain.
pub static INSTALLED: AtomicU32 = AtomicU32::new(0);
/// §36.25: the live per-group cells.
pub static GROUP_CELLS_LIVE: GroupCells = GroupCells::new();
/// §36.25: the live per-group totals (§36.27: of the ON blocks, and of
/// every frame without alternation).
pub static GROUP_STATS: GroupStats = GroupStats::new();
/// §36.27: the live per-group totals of the OFF blocks (0 without
/// alternation).
pub static GROUP_STATS_OFF: GroupStats = GroupStats::new();

/// §36.27: the totals a frame of phase `off` folds into.
#[must_use]
pub fn group_stats(off: bool) -> &'static GroupStats {
    if off { &GROUP_STATS_OFF } else { &GROUP_STATS }
}
/// §36.25: `1` while the sampler is installed this session (for the log
/// lines); cleared at drain.
pub static SAMPLER: AtomicU32 = AtomicU32::new(0);
/// §36.25: the live trip-record window (every horizon body).
pub static TRIP_WINDOW: TripWindow = TripWindow::new();

/// The live cells of `r`.
#[must_use]
pub fn cells(r: Reader) -> &'static HorizonCells {
    match r {
        Reader::All => &CELLS_LIVE,
        Reader::Curve => &CELLS_CURVE,
        Reader::Stopline => &CELLS_STOP,
        Reader::StoplineBox => &CELLS_STOP_BOX,
    }
}

/// The live totals of `r`.
#[must_use]
pub fn stats(r: Reader) -> &'static HorizonStats {
    match r {
        Reader::All => &STATS,
        Reader::Curve => &STATS_CURVE,
        Reader::Stopline => &STATS_STOP,
        Reader::StoplineBox => &STATS_STOP_BOX,
    }
}

/// The live frame scope.
#[must_use]
pub fn scope() -> HorizonScope<'static> {
    HorizonScope {
        state: &STATE,
        ident: &IDENT,
        cells: Reader::ALL.map(cells),
        stats: Reader::ALL.map(stats),
    }
}

// ---------------------------------------------------------------------------
// Log line (well under 1,200 bytes).

/// A reduction in metres for the log (`none` when 0).
pub struct Metres(pub u32);

impl core::fmt::Display for Metres {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        if self.0 == 0 {
            f.write_str("none")
        } else {
            write!(f, "{:.4} m", f32::from_bits(self.0))
        }
    }
}

/// The `horizon [reader] (...)` line body.
pub struct HorizonReport<'a> {
    /// Which reader.
    pub reader: Reader,
    /// Counters (whole run or delta, with the matching maximum).
    pub s: &'a HorizonSnapshot,
    /// The installed settings.
    pub cfg: Settings,
}

impl core::fmt::Display for HorizonReport<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        use HorizonCell as C;
        let s = self.s;
        let n = |c| s.n(c);
        let rew = n(C::Rewritten);
        let mean = if rew == 0 {
            0.0
        } else {
            s.reduced_mm as f64 / rew as f64 / 1000.0
        };
        write!(f, "{}; {} cartraffic frames; calls", self.cfg, s.frames)?;
        for (i, name) in self.reader.site_names().iter().enumerate() {
            let c = if i == 0 { C::Calls0 } else { C::Calls1 };
            write!(f, " {name} {}", n(c))?;
        }
        write!(
            f,
            "; pass-throughs inactive/other this/thread {}/{}/{}; x87 depth changed {}; kept: entry {}, removed {}, index {}, not found {}, trip record {}, bit 4 {}, guard {}, formula mismatch {}, below min v {}, not in group {}; {} {} (mean reduction {:.4} m, max {}); still-there tripwire {}; trip window refreshes {}",
            n(C::Inactive),
            n(C::OtherThis),
            n(C::Thread),
            n(C::X87),
            n(C::Abi),
            n(C::Removed),
            n(C::BadIndex),
            n(C::NotFound),
            n(C::TripUnreadable),
            n(C::Bit4),
            n(C::Guard),
            n(C::Formula),
            n(C::Slow),
            n(C::Group),
            if self.reader == Reader::All {
                "rewritten"
            } else {
                "swapped"
            },
            rew,
            mean,
            Metres(s.max_bits),
            n(C::Tripwire),
            n(C::Refresh),
        )
    }
}

/// §36.27: the `; alt off N` suffix of a reader line (empty unless `on`,
/// so the line is unchanged without alternation).
pub struct AltKept<'a> {
    /// Alternation configured.
    pub on: bool,
    /// The reader's counters.
    pub s: &'a HorizonSnapshot,
}

impl core::fmt::Display for AltKept<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        if self.on {
            write!(f, "; alt off {}", self.s.n(HorizonCell::AltOff))?;
        }
        Ok(())
    }
}

/// §36.26: the lean swap bodies' decisions (portable).
pub mod lean;

/// §36.27: the sampler's per-link table (portable).
pub mod links;

/// §36.28: reader `all` by swapping `h` around `0x72e2c0` (portable part).
pub mod swap;

/// The live stubs, their bodies and the frame-scope calls (x86 Windows
/// only).
#[cfg(all(target_os = "windows", target_arch = "x86"))]
pub mod live;

#[cfg(test)]
mod tests;
