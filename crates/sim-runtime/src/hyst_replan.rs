//! v4.2a link-entry hysteresis (`H_i`) on the committed next hop (§28.4).
//!
//! Vanilla car routing is a rolling 12-hop greedy buffer (`agent + 0x9c`,
//! Phase 1 §25.3): on link entry `ShiftRefill` (`0x7295e0`) shifts it by one
//! and refills only the empty tail, so `path[1]` (the next junction's exit)
//! was chosen about 11 hops earlier and is never re-evaluated. The sandbox
//! sweep (`04fc216`, §27) showed that re-checking it once per link entry —
//! and switching only when the clean best successor beats it by more than a
//! per-agent hysteresis `H_i` — is the Stage 1 win (58/60 runs).
//!
//! **Hook** (§28.4): the two `E8 rel32` call sites `0x72e670` (in
//! `EnterLink`) and `0x72ae32` (in `AdvanceAlongPath`, overshoot landing
//! link) are redirected to [`live::shift_refill_stub`], an
//! `extern "thiscall"` function with `ShiftRefill`'s exact ABI. The stub
//! **always** calls vanilla `ShiftRefill` first, then runs
//! [`after_shift_refill`] behind the panic barrier. Kill switch or disabled
//! = vanilla only (bypass, never unhook).
//!
//! **Decision** ([`evaluate_shift_refill`], every §28.4 gate, in order):
//!
//! 1. `veh+0x30 == cartraffic` (drone / boat share the code) and
//!    `[veh]` is the verified `cTransportVehicle` vtable;
//! 2. `agent+0x40 & (0x800 | 0x20000 | 0x400000 | 0x100000) == 0`
//!    (pull-in / `TruncRefill`, pull-out, lot drive, within 10 m of the stop);
//! 3. `path[0] == link*2|dir` (otherwise `ShiftRefill` already fell back to
//!    `FullReplan`);
//! 4. `committed = (i16) path[1] >= 0` and `path[1].ctrl ∉ {8, 9}`
//!    (destination);
//! 5. waypoint-queue head key (`[agent+0xcc] + 4`) `!= committed`;
//! 6. `pool = veh->vt[0xf4](rec+0x30, 1)` must be a `cVehiclePathPool`;
//!    `n = pool->vt[0x1c](link, dir, keys[4], costs[4])` (no RNG) needs
//!    `n >= 2`; `best = argmin g(k)` over finite candidates that do not stay
//!    on `link` (no U-turn: the replan runs with `allowU = 0`);
//!    switch iff `g(committed) - g(best) > H_i`.
//!
//! **Cost semantics.** `PickNext` (`0x89c110`) costs every candidate as its
//! LPA\* `g` only (Phase 1 §25.3: `+0xcc/+0xdc` slot `+8`, no turn penalty).
//! Both `g(committed)` and `g(best)` are therefore read from the same pool
//! slot vectors (`g(k) = [[pool + 0xcc + (k&1)*16] + (k>>1)*16 + 8]`). The
//! `costs[4]` array filled by `0x89eed0` is **not** used: its contents are
//! not verified, and `committed` need not be among the returned candidates.
//! `g` includes this successor's length and both ends' extra costs, so the
//! difference is "metres-equivalent of remaining route", the unit of `H_i`.
//! A committed hop that is unreachable (`g = +inf`) always switches; a
//! committed U-turn onto `link` is treated as `+inf` (the sandbox model).
//!
//! **Switch** = engine-normal recompute (§28.3): `FullReplan(veh; agent, rec,
//! req, link, dir, 0)`; if it found no next hop and
//! [`HystConfig::allow_uturn_fallback`], `FullReplan(…, 1)` (exactly what
//! vanilla does at `0x72e663`). Our "best" only decides **whether** to
//! replan; the engine's own `PickNext` decides **what**.
//!
//! Everything on the hot path is allocation-free and lock-free: the
//! configuration is a set of atomics plus a write-once target, statistics are
//! `AtomicU64` counters ([`HystStats`]).

use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::OnceLock;

use crate::memory::{EngineMemory, EngineMemoryExt};
use crate::profiles::HystLayout;

/// Link-entry hysteresis settings.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HystConfig {
    /// Master switch (off by default: v4 / v4.1 are unchanged).
    pub enabled: bool,
    /// Lower bound of the per-agent threshold `H_i` (metres of `g`).
    pub min_hyst_m: f32,
    /// Upper bound of `H_i`; `<= min_hyst_m` means a constant `H = min`.
    pub max_hyst_m: f32,
    /// After a switch replan with `allowU = 0` that found no next hop,
    /// replan once more with `allowU = 1` (vanilla's own `0x72e663` call).
    pub allow_uturn_fallback: bool,
    /// v4.2b §30 stop-line timer nudge ([`crate::stopline_nudge`]): zero
    /// the stuck timer of a stopped lane leader whose committed next hop is
    /// worse than the clean best by more than `H_i`, so vanilla's own stuck
    /// block re-plans it on the next substep. Off by default (v4.2a is
    /// unchanged); requires [`Self::enabled`].
    pub enable_stopline_nudge: bool,
    /// Minimum time between two nudges of the same agent, in dt units
    /// (1 unit = 2 game minutes, §27.4).
    pub stopline_cooldown_units: f32,
    /// A lane leader without a stop-line flag is "at the line" only within
    /// this many metres of the head end of its link.
    pub stopline_pos_margin_m: f32,
}

/// Default stop-line nudge cooldown: 2 dt units = 4 game minutes.
pub const DEFAULT_STOPLINE_COOLDOWN_UNITS: f32 = 2.0;
/// Default "near the stop line" margin (metres from the link's head end).
pub const DEFAULT_STOPLINE_POS_MARGIN_M: f32 = 30.0;

impl Default for HystConfig {
    fn default() -> Self {
        // Off; the tunables are v4.2a's so enabling alone gives Stage 1.
        Self {
            enabled: false,
            min_hyst_m: 500.0,
            max_hyst_m: 500.0,
            allow_uturn_fallback: true,
            enable_stopline_nudge: false,
            stopline_cooldown_units: DEFAULT_STOPLINE_COOLDOWN_UNITS,
            stopline_pos_margin_m: DEFAULT_STOPLINE_POS_MARGIN_M,
        }
    }
}

impl HystConfig {
    /// Stage 1 / v4.2a: constant `H = 500 m` (`E_C500`), U-turn fallback on.
    #[must_use]
    pub const fn v4_2a() -> Self {
        Self {
            enabled: true,
            min_hyst_m: 500.0,
            max_hyst_m: 500.0,
            allow_uturn_fallback: true,
            enable_stopline_nudge: false,
            stopline_cooldown_units: DEFAULT_STOPLINE_COOLDOWN_UNITS,
            stopline_pos_margin_m: DEFAULT_STOPLINE_POS_MARGIN_M,
        }
    }

    /// v4.2b: link-entry `H_i ~ U[100, 300]` plus the §30 stop-line timer
    /// nudge with the same per-agent `H_i` (§27 sweep: 60/60 wins). A flat
    /// `C250` is `SC13_HYST_MIN_M=250`.
    #[must_use]
    pub const fn v4_2b() -> Self {
        Self {
            enabled: true,
            min_hyst_m: 100.0,
            max_hyst_m: 300.0,
            allow_uturn_fallback: true,
            enable_stopline_nudge: true,
            stopline_cooldown_units: DEFAULT_STOPLINE_COOLDOWN_UNITS,
            stopline_pos_margin_m: DEFAULT_STOPLINE_POS_MARGIN_M,
        }
    }

    /// `true` if both bounds and the stop-line tunables are finite and
    /// non-negative.
    #[must_use]
    pub fn is_valid(&self) -> bool {
        self.min_hyst_m.is_finite()
            && self.max_hyst_m.is_finite()
            && self.min_hyst_m >= 0.0
            && self.max_hyst_m >= 0.0
            && self.stopline_cooldown_units.is_finite()
            && self.stopline_cooldown_units >= 0.0
            && self.stopline_pos_margin_m.is_finite()
            && self.stopline_pos_margin_m >= 0.0
    }

    /// Same settings with the range `[min, max]` (`None` if invalid or
    /// `max < min`).
    #[must_use]
    pub fn with_range(self, min_hyst_m: f32, max_hyst_m: f32) -> Option<Self> {
        let c = Self {
            min_hyst_m,
            max_hyst_m,
            ..self
        };
        (c.is_valid() && max_hyst_m >= min_hyst_m).then_some(c)
    }
}

/// Deterministic per-agent threshold `H_i` in `[min_hyst_m, max_hyst_m]`.
///
/// Constant when `max_hyst_m <= min_hyst_m`; otherwise a splitmix64
/// finaliser over `(trans_idx, pool_key, agent_addr)` mapped uniformly (24
/// bits) into the range. Stable for one trip, no RNG state, no allocation.
#[must_use]
pub fn threshold_for(cfg: &HystConfig, trans_idx: u32, pool_key: u32, agent_addr: u32) -> f32 {
    // Not `Greater` also catches NaN bounds.
    if cfg.max_hyst_m.partial_cmp(&cfg.min_hyst_m) != Some(core::cmp::Ordering::Greater) {
        return cfg.min_hyst_m;
    }
    let mut x = (u64::from(agent_addr) << 32) ^ (u64::from(pool_key) << 16) ^ u64::from(trans_idx);
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    // 24 bits: exactly representable in f32, `u` in [0, 1).
    let u = (x >> 40) as f32 / (1u32 << 24) as f32;
    let h = cfg.min_hyst_m + (cfg.max_hyst_m - cfg.min_hyst_m) * u;
    h.clamp(cfg.min_hyst_m, cfg.max_hyst_m)
}

/// Arguments of one `ShiftRefill(veh; agent*, req*, link, dir)` call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShiftRefillCall {
    /// `ecx`: the `cTransportVehicle`.
    pub veh: u32,
    /// `cVehicleAgent*`.
    pub agent: u32,
    /// 20-byte link entry `{t, pos, lat, lat2, i32 transIdx}`.
    pub req: u32,
    /// The link just entered.
    pub link: u32,
    /// Its direction (0 / 1).
    pub dir: u32,
}

impl ShiftRefillCall {
    /// Half-edge key `link*2|dir` (`None` if it does not fit the `i16` path
    /// entries or `dir > 1`).
    #[must_use]
    pub fn key(&self) -> Option<i32> {
        if self.dir > 1 || self.link > 0x3fff {
            return None;
        }
        i32::try_from((self.link << 1) | self.dir).ok()
    }
}

/// Engine functions the decision may call (live: `__thiscall` into the
/// game; tests: a fake).
pub trait HystEngine {
    /// `veh->vt[0xf4](pool_key, 1)` (`0x733760`): the agent's
    /// `cVehiclePathPool`, or 0.
    fn get_pool(&mut self, veh: u32, pool_key: u32) -> u32;
    /// `pool->vt[0x1c](link, dir, keys, costs)` (`0x89eed0`): candidate count.
    fn candidates(
        &mut self,
        pool: u32,
        link: u32,
        dir: u32,
        keys: &mut [i32; 4],
        costs: &mut [f32; 4],
    ) -> u32;
    /// `FullReplan(veh; agent, rec, req, link, dir, allow_u)` (`0x7294b0`).
    fn full_replan(&mut self, call: &ShiftRefillCall, rec: u32, allow_u: bool);
}

/// Why the re-check was skipped (a §28.4 gate held).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GateSkip {
    /// Gate 1: drone / boat transport.
    NotCars,
    /// Gate 2: pull-in / pull-out / lot drive / near-stop flag.
    AgentFlags,
    /// `dir > 1` or the link does not fit an `i16` key.
    BadArgs,
    /// Gate 3: `ShiftRefill` fell back to `FullReplan` (`path[0] != key`).
    ShiftFellBack,
    /// Gate 4: no committed next hop (`path[1] < 0`).
    NoCommittedHop,
    /// Gate 4: the next hop is the destination (`ctrl` 8 / 9).
    Destination,
    /// Gate 5: the waypoint queue head is the committed hop.
    AboutToArrive,
    /// Gate 6: no pool for the agent's destination key.
    NoPool,
    /// Gate 6: fewer than two candidates (nothing to choose).
    FewCandidates,
    /// Gate 6: no finite non-U-turn candidate.
    NoAlternative,
    /// Gate 6: `g(committed)` is NaN.
    CommittedUnpriced,
    /// Phase 3c (§29.3(b) / §34.4): the trip is pinned to a persistent
    /// destination but its live target field is unusable right now
    /// ([`PinnedCosts::PinnedNoField`]); hysteresis yields so a pool-`g`
    /// replan never pulls the car off its pinned route.
    OdPinned,
}

pub use crate::od_persist::PinnedCosts;

/// Phase 3c (§29.3(b) / §34.4) hook point: vanilla pool `g` leads to the
/// *nearest* sink, so a trip pinned to a persistent destination is
/// evaluated on its live **target field** instead (v4.2b `H_i` kept:
/// switch only when the committed hop is worse than the target-field best
/// by more than `H_i`; the switch's `FullReplan` is steered by the §34.4
/// `PickNext` substitution). Consulted by [`evaluate_shift_refill_with`]
/// and the §30 stop-line nudge once the pool's candidates are listed.
pub trait PinnedSteer {
    /// Fills `costs[i]` with the target-field cost of `keys[i]` (`i < n`)
    /// from `current_link_end` and returns the committed hop's cost
    /// ([`PinnedCosts::Steered`]) when `trans_idx`'s trip is pinned and
    /// steering is active; [`PinnedCosts::NotPinned`] = normal v4.2
    /// decision on pool `g`; [`PinnedCosts::PinnedNoField`] = skip.
    #[allow(clippy::too_many_arguments)]
    fn pinned_costs(
        &mut self,
        veh: u32,
        trans_idx: u32,
        current_link_end: i32,
        keys: &[i32; 4],
        n: u32,
        committed: i32,
        costs: &mut [f32; 4],
    ) -> PinnedCosts;
}

/// No OD persistence: every trip takes the normal v4.2 path.
#[derive(Clone, Copy, Debug, Default)]
pub struct NoPinnedSteer;

impl PinnedSteer for NoPinnedSteer {
    fn pinned_costs(
        &mut self,
        _veh: u32,
        _trans_idx: u32,
        _cur: i32,
        _keys: &[i32; 4],
        _n: u32,
        _committed: i32,
        _costs: &mut [f32; 4],
    ) -> PinnedCosts {
        PinnedCosts::NotPinned
    }
}

/// `argmin costs[i]` over the first `n` candidates that do not stay on
/// `link` (no U-turn) with a finite cost.
pub(crate) fn best_of_costs(
    keys: &[i32; 4],
    costs: &[f32; 4],
    n: u32,
    link: i32,
) -> Option<(i32, f32)> {
    let mut best: Option<(i32, f32)> = None;
    for (&k, &c) in keys.iter().zip(costs.iter()).take(n as usize) {
        if k < 0 || k >> 1 == link || !c.is_finite() {
            continue;
        }
        if best.is_none_or(|(_, bc)| c < bc) {
            best = Some((k, c));
        }
    }
    best
}

/// Who asks [`route_costs`]: the moving link-entry check or the stop-line
/// deadlock breaker (a stopped lane leader).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RouteCaller {
    /// v4.2b link-entry hysteresis (moving car):
    /// [`PinnedCosts::PinnedNoField`] yields ([`GateSkip::OdPinned`]).
    LinkEntry,
    /// §30 stop-line nudge (stopped car): [`PinnedCosts::PinnedNoField`]
    /// (e.g. a pinned car already on its target link) is judged on pool `g`
    /// like an unpinned one, so the deadlock breaker is never suppressed.
    StopLine,
}

/// The route decision shared by the link-entry check and the stop-line
/// nudge: `Ok((best, g_best, g_committed))` on pool `g` or, for a pinned
/// trip, on its target field; `Err(skip)` when a gate holds.
#[allow(clippy::too_many_arguments)]
pub(crate) fn route_costs<M: EngineMemory + ?Sized, S: PinnedSteer + ?Sized>(
    mem: &M,
    l: &HystLayout,
    steer: &mut S,
    caller: RouteCaller,
    veh: u32,
    trans_idx: u32,
    key: i32,
    pool: u32,
    keys: &[i32; 4],
    n: u32,
    committed: i32,
) -> Result<Result<(i32, f32, f32), GateSkip>, HystError> {
    let link = key >> 1;
    let mut costs = [f32::INFINITY; 4];
    match steer.pinned_costs(veh, trans_idx, key, keys, n, committed, &mut costs) {
        PinnedCosts::NotPinned => {}
        // Stopped at the line: never suppress the deadlock breaker.
        PinnedCosts::PinnedNoField if caller == RouteCaller::StopLine => {}
        PinnedCosts::PinnedNoField => return Ok(Err(GateSkip::OdPinned)),
        PinnedCosts::Steered { committed: c } => {
            let Some((best, g_best)) = best_of_costs(keys, &costs, n, link) else {
                return Ok(Err(GateSkip::NoAlternative));
            };
            let c = if committed >> 1 == link {
                f32::INFINITY
            } else {
                c
            };
            return Ok(Ok((best, g_best, c)));
        }
    }
    let Some((best, g_best)) = clean_best(mem, l, pool, keys, n, link)? else {
        return Ok(Err(GateSkip::NoAlternative));
    };
    if best == committed {
        return Ok(Ok((best, g_best, g_best)));
    }
    let g_committed = committed_g(mem, l, pool, committed, link)?;
    Ok(Ok((best, g_best, g_committed)))
}

/// Engine data that failed validation (nothing was changed).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HystError {
    /// Memory at this address could not be read.
    Unreadable(u32),
    /// `[veh]` is not the verified `cTransportVehicle` vtable.
    ForeignVehicle(u32),
    /// `transIdx` outside the `rec92` vector.
    BadRecord(u32),
    /// The pool's vtable word is not `cVehiclePathPool`'s.
    ForeignPool(u32),
    /// `0x89eed0` reported more than 4 candidates.
    BadCandidateCount(u32),
    /// A key outside its pool slot vector.
    BadSlot(i32),
}

/// What one `ShiftRefill` hook call decided.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum HystDecision {
    /// Kill switch tripped or the feature is off: vanilla only.
    Bypassed,
    /// A gate held: vanilla only.
    Skipped(GateSkip),
    /// Re-checked and kept the committed hop.
    Kept {
        /// Committed key (`path[1]`).
        committed: i32,
        /// Clean best candidate.
        best: i32,
        /// `g(committed) - g(best)`.
        delta_m: f32,
        /// `H_i`.
        threshold_m: f32,
    },
    /// `g(committed) - g(best) > H_i`: re-planned.
    Switched {
        /// Old committed key.
        from: i32,
        /// Clean best candidate that triggered the switch.
        best: i32,
        /// `g(committed) - g(best)` (may be `+inf`).
        delta_m: f32,
        /// `H_i`.
        threshold_m: f32,
        /// `path[1]` after the replan(s).
        new_next: i32,
        /// The `allowU = 1` fallback replan ran.
        uturn_fallback: bool,
    },
    /// Engine data failed validation: vanilla only.
    Error(HystError),
}

/// Lock-free hot-path counters.
#[derive(Debug, Default)]
pub struct HystStats {
    calls: AtomicU64,
    bypassed: AtomicU64,
    gated_skip: AtomicU64,
    kept: AtomicU64,
    switched: AtomicU64,
    uturn_fallbacks: AtomicU64,
    errors: AtomicU64,
}

/// Plain copy of [`HystStats`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HystStatsSnapshot {
    /// Hook calls (every decision).
    pub calls: u64,
    /// Kill switch / disabled.
    pub bypassed: u64,
    /// A §28.4 gate held.
    pub gated_skip: u64,
    /// Re-checked, committed hop kept.
    pub kept: u64,
    /// Re-planned.
    pub switched: u64,
    /// Switches that needed the `allowU = 1` fallback.
    pub uturn_fallbacks: u64,
    /// Validation failures.
    pub errors: u64,
}

impl HystStats {
    /// Zeroed counters.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            calls: AtomicU64::new(0),
            bypassed: AtomicU64::new(0),
            gated_skip: AtomicU64::new(0),
            kept: AtomicU64::new(0),
            switched: AtomicU64::new(0),
            uturn_fallbacks: AtomicU64::new(0),
            errors: AtomicU64::new(0),
        }
    }

    /// Counts one decision.
    pub fn record(&self, d: &HystDecision) {
        let bump = |c: &AtomicU64| {
            c.fetch_add(1, Ordering::Relaxed);
        };
        bump(&self.calls);
        match d {
            HystDecision::Bypassed => bump(&self.bypassed),
            HystDecision::Skipped(_) => bump(&self.gated_skip),
            HystDecision::Kept { .. } => bump(&self.kept),
            HystDecision::Switched { uturn_fallback, .. } => {
                bump(&self.switched);
                if *uturn_fallback {
                    bump(&self.uturn_fallbacks);
                }
            }
            HystDecision::Error(_) => bump(&self.errors),
        }
    }

    /// Current values (each counter read independently).
    #[must_use]
    pub fn snapshot(&self) -> HystStatsSnapshot {
        let l = |c: &AtomicU64| c.load(Ordering::Relaxed);
        HystStatsSnapshot {
            calls: l(&self.calls),
            bypassed: l(&self.bypassed),
            gated_skip: l(&self.gated_skip),
            kept: l(&self.kept),
            switched: l(&self.switched),
            uturn_fallbacks: l(&self.uturn_fallbacks),
            errors: l(&self.errors),
        }
    }
}

/// `Sc13HystStatus` output, version 1 (`#[repr(C, packed(4))]`, 88 bytes):
/// the v4.2a hook's settings and counters for `ab_day_bench.py`. Separate
/// from `RuntimeStatusV1` so that 108-byte layout never changes.
#[repr(C, packed(4))]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct HystStatusV1 {
    /// `size_of::<HystStatusV1>()`.
    pub size: u32,
    /// 1.
    pub version: u32,
    /// 1 while the decision is armed.
    pub enabled: u32,
    /// Patched `E8` call sites (0..=2).
    pub installed_sites: u32,
    /// `H_i` lower bound (m).
    pub min_hyst_m: f32,
    /// `H_i` upper bound (m).
    pub max_hyst_m: f32,
    /// 1 if the `allowU = 1` fallback replan is on.
    pub allow_uturn_fallback: u32,
    /// Panics caught in the hook body.
    pub panics: u32,
    /// [`HystStatsSnapshot::calls`].
    pub calls: u64,
    /// [`HystStatsSnapshot::bypassed`].
    pub bypassed: u64,
    /// [`HystStatsSnapshot::gated_skip`].
    pub gated_skip: u64,
    /// [`HystStatsSnapshot::kept`].
    pub kept: u64,
    /// [`HystStatsSnapshot::switched`].
    pub switched: u64,
    /// [`HystStatsSnapshot::uturn_fallbacks`].
    pub uturn_fallbacks: u64,
    /// [`HystStatsSnapshot::errors`].
    pub errors: u64,
}

const _: () = assert!(core::mem::size_of::<HystStatusV1>() == 88);

impl HystStatusV1 {
    /// Snapshot of `shared`.
    #[must_use]
    pub fn capture(shared: &HystShared, installed_sites: u32, panics: u32) -> Self {
        let c = shared.config();
        let s = shared.stats.snapshot();
        Self {
            size: core::mem::size_of::<Self>() as u32,
            version: 1,
            enabled: u32::from(c.enabled),
            installed_sites,
            min_hyst_m: c.min_hyst_m,
            max_hyst_m: c.max_hyst_m,
            allow_uturn_fallback: u32::from(c.allow_uturn_fallback),
            panics,
            calls: s.calls,
            bypassed: s.bypassed,
            gated_skip: s.gated_skip,
            kept: s.kept,
            switched: s.switched,
            uturn_fallbacks: s.uturn_fallbacks,
            errors: s.errors,
        }
    }
}

/// Verified, write-once hook target data.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HystTarget {
    /// Offsets and VAs.
    pub layout: HystLayout,
    /// Cartraffic handler ID (`0x54ABDF8C`).
    pub car_handler: u32,
    /// Verified `cTransportVehicle` vtable.
    pub vehicle_vtable: u32,
}

/// Process-wide hot-path state shared by the call-site stubs: settings as
/// atomics, a write-once target, and the counters. `const`-constructible.
#[derive(Debug)]
pub struct HystShared {
    enabled: AtomicBool,
    allow_uturn_fallback: AtomicBool,
    min_bits: AtomicU32,
    max_bits: AtomicU32,
    stopline_nudge: AtomicBool,
    stopline_cooldown_bits: AtomicU32,
    stopline_margin_bits: AtomicU32,
    target: OnceLock<HystTarget>,
    /// Counters.
    pub stats: HystStats,
}

impl Default for HystShared {
    fn default() -> Self {
        Self::new()
    }
}

impl HystShared {
    /// Disabled, no target.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            enabled: AtomicBool::new(false),
            allow_uturn_fallback: AtomicBool::new(true),
            min_bits: AtomicU32::new(0),
            max_bits: AtomicU32::new(0),
            stopline_nudge: AtomicBool::new(false),
            stopline_cooldown_bits: AtomicU32::new(0),
            stopline_margin_bits: AtomicU32::new(0),
            target: OnceLock::new(),
            stats: HystStats::new(),
        }
    }

    /// Publishes the target (first call wins; one game build per process) and
    /// the tunables. Does **not** enable: call [`Self::set_enabled`] after the
    /// call sites are patched. `false` if a different target was already set.
    pub fn configure(&self, target: HystTarget, cfg: &HystConfig) -> bool {
        self.min_bits
            .store(cfg.min_hyst_m.to_bits(), Ordering::Release);
        self.max_bits
            .store(cfg.max_hyst_m.to_bits(), Ordering::Release);
        self.allow_uturn_fallback
            .store(cfg.allow_uturn_fallback, Ordering::Release);
        self.stopline_nudge
            .store(cfg.enable_stopline_nudge, Ordering::Release);
        self.stopline_cooldown_bits
            .store(cfg.stopline_cooldown_units.to_bits(), Ordering::Release);
        self.stopline_margin_bits
            .store(cfg.stopline_pos_margin_m.to_bits(), Ordering::Release);
        *self.target.get_or_init(|| target) == target
    }

    /// Arms / disarms the decision (the stubs always run vanilla first).
    pub fn set_enabled(&self, on: bool) {
        self.enabled
            .store(on && self.target.get().is_some(), Ordering::Release);
    }

    /// `true` while armed.
    #[must_use]
    pub fn is_enabled(&self) -> bool {
        self.enabled.load(Ordering::Acquire)
    }

    /// Current tunables.
    #[must_use]
    pub fn config(&self) -> HystConfig {
        HystConfig {
            enabled: self.is_enabled(),
            min_hyst_m: f32::from_bits(self.min_bits.load(Ordering::Acquire)),
            max_hyst_m: f32::from_bits(self.max_bits.load(Ordering::Acquire)),
            allow_uturn_fallback: self.allow_uturn_fallback.load(Ordering::Acquire),
            enable_stopline_nudge: self.stopline_nudge.load(Ordering::Acquire),
            stopline_cooldown_units: f32::from_bits(
                self.stopline_cooldown_bits.load(Ordering::Acquire),
            ),
            stopline_pos_margin_m: f32::from_bits(
                self.stopline_margin_bits.load(Ordering::Acquire),
            ),
        }
    }

    /// The verified target, once configured.
    #[must_use]
    pub fn target(&self) -> Option<&HystTarget> {
        self.target.get()
    }
}

/// Hook body after vanilla `ShiftRefill` returned: bypass when `tripped` or
/// disarmed, else [`evaluate_shift_refill`]; every decision is counted.
pub fn after_shift_refill<M: EngineMemory + ?Sized, E: HystEngine>(
    shared: &HystShared,
    tripped: bool,
    mem: &M,
    eng: &mut E,
    call: &ShiftRefillCall,
) -> HystDecision {
    after_shift_refill_with(shared, tripped, mem, eng, call, &mut NoPinnedSteer)
}

/// [`after_shift_refill`] with a Phase 3c [`PinnedSteer`] hook point.
pub fn after_shift_refill_with<M: EngineMemory + ?Sized, E: HystEngine, S: PinnedSteer>(
    shared: &HystShared,
    tripped: bool,
    mem: &M,
    eng: &mut E,
    call: &ShiftRefillCall,
    steer: &mut S,
) -> HystDecision {
    let cfg = shared.config();
    let d = match shared.target() {
        Some(t) if !tripped && cfg.enabled => {
            evaluate_shift_refill_with(&cfg, t, mem, eng, call, steer)
        }
        _ => HystDecision::Bypassed,
    };
    shared.stats.record(&d);
    d
}

pub(crate) fn rd_u32<M: EngineMemory + ?Sized>(mem: &M, addr: u32) -> Result<u32, HystError> {
    mem.read_pod::<u32>(addr).ok_or(HystError::Unreadable(addr))
}

pub(crate) fn rd_i16<M: EngineMemory + ?Sized>(mem: &M, addr: u32) -> Result<i32, HystError> {
    mem.read_pod::<u16>(addr)
        .map(|v| i32::from(v as i16))
        .ok_or(HystError::Unreadable(addr))
}

/// LPA\* `g` of half-edge `key` in `pool` (bounds-checked against the slot
/// vector).
pub(crate) fn g_of<M: EngineMemory + ?Sized>(
    mem: &M,
    l: &HystLayout,
    pool: u32,
    key: i32,
) -> Result<f32, HystError> {
    let k = u32::try_from(key).map_err(|_| HystError::BadSlot(key))?;
    let vec = pool.wrapping_add(l.pool_g_slots[(k & 1) as usize]);
    let begin = rd_u32(mem, vec)?;
    let end = rd_u32(mem, vec.wrapping_add(4))?;
    let at = (k >> 1)
        .checked_mul(l.pool_g_stride)
        .and_then(|o| begin.checked_add(o))
        .ok_or(HystError::BadSlot(key))?;
    match at.checked_add(l.pool_g_stride) {
        Some(e) if e <= end && begin <= end => {}
        _ => return Err(HystError::BadSlot(key)),
    }
    let a = at.wrapping_add(l.pool_g_value_offset);
    mem.read_pod::<f32>(a).ok_or(HystError::Unreadable(a))
}

/// §28.4 gates 4–5 on `agent`: `Ok(Ok(committed))` for a committed
/// (`path[1] >= 0`), non-destination (`ctrl ∉ {8, 9}`) next hop that is not
/// the waypoint-queue head; `Ok(Err(skip))` when a gate holds.
pub(crate) fn committed_hop<M: EngineMemory + ?Sized>(
    mem: &M,
    l: &HystLayout,
    agent: u32,
) -> Result<Result<i32, GateSkip>, HystError> {
    let p1 = agent.wrapping_add(l.path_entry(1));
    let committed = rd_i16(mem, p1)?;
    if committed < 0 {
        return Ok(Err(GateSkip::NoCommittedHop));
    }
    let ctrl_at = p1.wrapping_add(l.agent_path_ctrl_offset);
    let ctrl = mem
        .read_pod::<u8>(ctrl_at)
        .ok_or(HystError::Unreadable(ctrl_at))?;
    if l.destination_ctrls.contains(&ctrl) {
        return Ok(Err(GateSkip::Destination));
    }
    let q = agent.wrapping_add(l.agent_waypoint_queue_offset);
    let (q_begin, q_end) = (rd_u32(mem, q)?, rd_u32(mem, q.wrapping_add(4))?);
    if q_begin != q_end {
        let head = rd_u32(mem, q_begin.wrapping_add(l.waypoint_item_key_offset))?;
        if head as i32 == committed {
            return Ok(Err(GateSkip::AboutToArrive));
        }
    }
    Ok(Ok(committed))
}

/// `rec = [[veh+0xc]+0x14] + transIdx*0x5c`, bounds-checked against the
/// `rec92` vector.
pub(crate) fn rec92_of<M: EngineMemory + ?Sized>(
    mem: &M,
    l: &HystLayout,
    veh: u32,
    trans_idx: u32,
) -> Result<u32, HystError> {
    let owner = rd_u32(mem, veh.wrapping_add(l.rec92_owner_offset))?;
    let vec = owner.wrapping_add(l.rec92_vec_offset);
    let (r_begin, r_end) = (rd_u32(mem, vec)?, rd_u32(mem, vec.wrapping_add(4))?);
    trans_idx
        .checked_mul(l.rec92_stride)
        .and_then(|o| r_begin.checked_add(o))
        .filter(|r| r.checked_add(l.rec92_stride).is_some_and(|e| e <= r_end))
        .ok_or(HystError::BadRecord(trans_idx))
}

/// LPA\* `g` at or above this is SimCity's "unreachable" sentinel
/// (`FLT_MAX` = `3.4e38` is stored as infinity, and `f32::MAX.is_finite()`
/// is `true` in Rust): such a candidate never wins.
pub const G_UNREACHABLE: f32 = 1e30;

/// `true` for a usable LPA\* `g`: finite and below [`G_UNREACHABLE`].
#[inline]
#[must_use]
pub fn g_usable(g: f32) -> bool {
    g.is_finite() && g < G_UNREACHABLE
}

/// Clean best of the first `n` candidate `keys`: `argmin g` over usable
/// ([`g_usable`]: finite, below the `FLT_MAX` sentinel) candidates that do
/// not stay on `link` (no U-turn; the replan runs with `allowU = 0`).
pub(crate) fn clean_best<M: EngineMemory + ?Sized>(
    mem: &M,
    l: &HystLayout,
    pool: u32,
    keys: &[i32; 4],
    n: u32,
    link: i32,
) -> Result<Option<(i32, f32)>, HystError> {
    let mut best: Option<(i32, f32)> = None;
    for &k in keys.iter().take(n as usize) {
        if k < 0 || k >> 1 == link {
            continue;
        }
        let g = g_of(mem, l, pool, k)?;
        if g_usable(g) && best.is_none_or(|(_, bg)| g < bg) {
            best = Some((k, g));
        }
    }
    Ok(best)
}

/// `g(committed)`; a committed U-turn back onto `link` or an unreachable
/// `g` (`+inf` or the `FLT_MAX` sentinel, `>= `[`G_UNREACHABLE`]) counts as
/// `+inf`. A NaN stays NaN (unpriced: the caller skips).
pub(crate) fn committed_g<M: EngineMemory + ?Sized>(
    mem: &M,
    l: &HystLayout,
    pool: u32,
    committed: i32,
    link: i32,
) -> Result<f32, HystError> {
    if committed >> 1 == link {
        return Ok(f32::INFINITY);
    }
    let g = g_of(mem, l, pool, committed)?;
    Ok(if g >= G_UNREACHABLE { f32::INFINITY } else { g })
}

/// The §28.4 gate and decision, run right **after** vanilla `ShiftRefill`.
/// Reads engine memory, may query the pool and, only on a switch, calls
/// `FullReplan` through `eng`. Never writes memory itself.
pub fn evaluate_shift_refill<M: EngineMemory + ?Sized, E: HystEngine>(
    cfg: &HystConfig,
    target: &HystTarget,
    mem: &M,
    eng: &mut E,
    call: &ShiftRefillCall,
) -> HystDecision {
    evaluate_shift_refill_with(cfg, target, mem, eng, call, &mut NoPinnedSteer)
}

/// [`evaluate_shift_refill`] with a Phase 3c [`PinnedSteer`] hook point:
/// a pinned trip with a known per-target route skips the hysteresis replan
/// on its live target field ([`PinnedSteer`], v4.2b `H_i` kept); every
/// other trip is decided exactly as before.
pub fn evaluate_shift_refill_with<M: EngineMemory + ?Sized, E: HystEngine, S: PinnedSteer>(
    cfg: &HystConfig,
    target: &HystTarget,
    mem: &M,
    eng: &mut E,
    call: &ShiftRefillCall,
    steer: &mut S,
) -> HystDecision {
    match evaluate(cfg, target, mem, eng, call, steer) {
        Ok(d) => d,
        Err(e) => HystDecision::Error(e),
    }
}

fn evaluate<M: EngineMemory + ?Sized, E: HystEngine, S: PinnedSteer>(
    cfg: &HystConfig,
    t: &HystTarget,
    mem: &M,
    eng: &mut E,
    c: &ShiftRefillCall,
    steer: &mut S,
) -> Result<HystDecision, HystError> {
    use HystDecision::Skipped;
    let l = &t.layout;
    // Gate 1: cartraffic only.
    if rd_u32(mem, c.veh.wrapping_add(l.vehicle_handler_offset))? != t.car_handler {
        return Ok(Skipped(GateSkip::NotCars));
    }
    let vt = rd_u32(mem, c.veh)?;
    if vt != t.vehicle_vtable {
        return Err(HystError::ForeignVehicle(vt));
    }
    // Gate 2: agent state flags.
    if rd_u32(mem, c.agent.wrapping_add(l.agent_flags_offset))? & l.agent_flags_skip_mask != 0 {
        return Ok(Skipped(GateSkip::AgentFlags));
    }
    // Gate 3: the shift kept the buffer (path[0] is the entered link).
    let Some(key) = c.key() else {
        return Ok(Skipped(GateSkip::BadArgs));
    };
    if rd_i16(mem, c.agent.wrapping_add(l.path_entry(0)))? != key {
        return Ok(Skipped(GateSkip::ShiftFellBack));
    }
    // Gates 4–5: a committed, non-destination next hop that is not the
    // waypoint-queue head.
    let committed = match committed_hop(mem, l, c.agent)? {
        Ok(k) => k,
        Err(skip) => return Ok(Skipped(skip)),
    };
    let p1 = c.agent.wrapping_add(l.path_entry(1));
    let trans_idx = rd_u32(mem, c.req.wrapping_add(l.req_trans_idx_offset))?;
    let rec = rec92_of(mem, l, c.veh, trans_idx)?;
    let pool_key = rd_u32(mem, rec.wrapping_add(l.rec92_pool_key_offset))?;
    // Gate 6: candidates from the agent's pool.
    let pool = eng.get_pool(c.veh, pool_key);
    if pool == 0 {
        return Ok(Skipped(GateSkip::NoPool));
    }
    let pvt = rd_u32(mem, pool)?;
    if pvt != l.pool_vtable {
        return Err(HystError::ForeignPool(pvt));
    }
    let mut keys = [-1i32; 4];
    let mut costs = [f32::INFINITY; 4];
    let n = eng.candidates(pool, c.link, c.dir, &mut keys, &mut costs);
    if n > 4 {
        return Err(HystError::BadCandidateCount(n));
    }
    if n < 2 {
        return Ok(Skipped(GateSkip::FewCandidates));
    }
    // Phase 3c: a pinned trip is judged on its live target field (§34.4),
    // everyone else on pool `g`.
    let (best, g_best, g_committed) = match route_costs(
        mem,
        l,
        steer,
        RouteCaller::LinkEntry,
        c.veh,
        trans_idx,
        key,
        pool,
        &keys,
        n,
        committed,
    )? {
        Ok(x) => x,
        Err(skip) => return Ok(Skipped(skip)),
    };
    let threshold_m = threshold_for(cfg, trans_idx, pool_key, c.agent);
    if best == committed {
        return Ok(HystDecision::Kept {
            committed,
            best,
            delta_m: 0.0,
            threshold_m,
        });
    }
    if g_committed.is_nan() {
        return Ok(Skipped(GateSkip::CommittedUnpriced));
    }
    let delta_m = g_committed - g_best;
    if delta_m.partial_cmp(&threshold_m) != Some(core::cmp::Ordering::Greater) {
        return Ok(HystDecision::Kept {
            committed,
            best,
            delta_m,
            threshold_m,
        });
    }
    // Switch: engine-normal recompute; `PickNext` makes the actual choice.
    eng.full_replan(c, rec, false);
    let mut new_next = rd_i16(mem, p1).unwrap_or(-1);
    let mut uturn_fallback = false;
    if new_next < 0 && cfg.allow_uturn_fallback {
        eng.full_replan(c, rec, true);
        uturn_fallback = true;
        new_next = rd_i16(mem, p1).unwrap_or(-1);
    }
    Ok(HystDecision::Switched {
        from: committed,
        best,
        delta_m,
        threshold_m,
        new_next,
        uturn_fallback,
    })
}

/// Live `__thiscall` glue (32-bit Windows only).
#[cfg(all(target_os = "windows", target_arch = "x86"))]
pub mod live {
    use core::ffi::c_void;

    use super::{HystEngine, HystShared, HystTarget, ShiftRefillCall, after_shift_refill_with};
    use crate::hooks::{FpEnvGuard, HookGate, HookId, read_fp_env, write_fp_env};
    use crate::memory::live::with_tick_memory;
    use crate::runtime::{KILL, REGISTRY};

    /// Process-wide hysteresis state used by [`shift_refill_stub`].
    pub static HYST: HystShared = HystShared::new();
    /// Separate gate: `Sc13RuntimeStatus.hook_calls` keeps counting only
    /// vehicle hooks, and drain waits on both.
    pub static HYST_GATE: HookGate = HookGate::new();

    /// `ShiftRefill` (`0x7295e0`): `__thiscall(veh; agent*, req*, link,
    /// dir)`, `ret 0x10` (§28.1 `[V]`). The `u32` return passes through
    /// whatever `eax` the original left (harmless if it is `void`).
    pub type ShiftRefillFn = unsafe extern "thiscall" fn(
        veh: *mut c_void,
        agent: u32,
        req: u32,
        link: u32,
        dir: u32,
    ) -> u32;

    /// Replacement target of both §28.4 `E8` call sites. Same ABI as
    /// `ShiftRefill`: vanilla first (always, even if the gate is poisoned),
    /// then the decision behind the panic barrier and the FP guard.
    ///
    /// # Safety
    /// Only called by the game through a patched call site, with
    /// `ShiftRefill`'s arguments.
    pub unsafe extern "thiscall" fn shift_refill_stub(
        veh: *mut c_void,
        agent: u32,
        req: u32,
        link: u32,
        dir: u32,
    ) -> u32 {
        let orig = REGISTRY
            .original(HookId::ShiftRefillEnterLink)
            .or_else(|| REGISTRY.original(HookId::ShiftRefillOvershoot))
            .or_else(|| HYST.target().map(|t| t.layout.shift_refill_va));
        let ret = match orig {
            // SAFETY: the profile-verified original (`ShiftRefill`, exactly
            // this ABI); it stays valid for the process lifetime.
            Some(f) => unsafe {
                let f = core::mem::transmute::<usize, ShiftRefillFn>(f as usize);
                f(veh, agent, req, link, dir)
            },
            None => 0,
        };
        // v4.2b: the agent just entered its next link; its frozen entry
        // lane (if any) is spent. Lock-free, cannot panic.
        crate::lane_opt::live::LANE.on_link_entry(agent);
        HYST_GATE.dispatch(&KILL, |tripped| {
            if tripped || !HYST.is_enabled() {
                HYST.stats.record(&super::HystDecision::Bypassed);
                return;
            }
            let Some(target) = HYST.target() else {
                return;
            };
            let game_fp = read_fp_env();
            let _fp = FpEnvGuard::enter();
            let mut eng = LiveEngine { target, game_fp };
            let call = ShiftRefillCall {
                veh: veh as usize as u32,
                agent,
                req,
                link,
                dir,
            };
            with_tick_memory(|mem| {
                // Phase 3c steering hook point (vanilla when OD is off / unpinned).
                let mut steer = crate::od_persist::OdSteer {
                    shared: &crate::od_persist::live::OD_RUNTIME,
                    mem,
                    tripped,
                };
                after_shift_refill_with(&HYST, tripped, mem, &mut eng, &call, &mut steer);
            });
        });
        ret
    }

    /// Calls `f` with `ecx = this` and `args` pushed right to left, and
    /// restores `esp` from a callee-saved register afterwards, so the stack
    /// stays balanced whatever `ret N` the callee uses. Returns `eax`.
    ///
    /// # Safety
    /// `f` must be a game function that is safe to call with these arguments.
    pub(crate) unsafe fn call_thiscall(f: u32, this: u32, args: &[u32]) -> u32 {
        let ret: u32;
        // SAFETY: caller contract. `edi` (callee-saved in the game's MSVC ABI)
        // holds the entry `esp`; `edx`/`ebx` walk the argument slice, which
        // lives in our frame above every push.
        unsafe {
            core::arch::asm!(
                "mov edi, esp",
                "2:",
                "test ebx, ebx",
                "jz 3f",
                "dec ebx",
                "push dword ptr [edx + ebx*4]",
                "jmp 2b",
                "3:",
                "call eax",
                "mov esp, edi",
                inout("eax") f => ret,
                inout("ecx") this => _,
                inout("edx") args.as_ptr() => _,
                inout("ebx") args.len() => _,
                out("edi") _,
                clobber_abi("C"),
            );
        }
        ret
    }

    /// Game calls under the game's own FP environment (also used by the
    /// §30 stop-line nudge pass, which never calls `full_replan`).
    pub struct LiveEngine<'a> {
        target: &'a HystTarget,
        game_fp: (u32, u16),
    }

    impl<'a> LiveEngine<'a> {
        /// Engine calls for `target`, run under the game's FP environment
        /// `game_fp` (captured **before** our `FpEnvGuard` was entered).
        #[must_use]
        pub fn new(target: &'a HystTarget, game_fp: (u32, u16)) -> Self {
            Self { target, game_fp }
        }
    }

    impl LiveEngine<'_> {
        fn call(&self, f: u32, this: u32, args: &[u32]) -> u32 {
            write_fp_env(self.game_fp.0, self.game_fp.1);
            // SAFETY: `f` is one of the profile-verified functions
            // (`0x733760`, `0x89eed0`, `0x7294b0`) with its verified argument
            // list; `this` passed the vtable checks of the decision core.
            let r = unsafe { call_thiscall(f, this, args) };
            write_fp_env(FpEnvGuard::DEFAULT_MXCSR, FpEnvGuard::DEFAULT_FPUCW);
            r
        }
    }

    impl HystEngine for LiveEngine<'_> {
        fn get_pool(&mut self, veh: u32, pool_key: u32) -> u32 {
            self.call(self.target.layout.get_pool_va, veh, &[pool_key, 1])
        }

        fn candidates(
            &mut self,
            pool: u32,
            link: u32,
            dir: u32,
            keys: &mut [i32; 4],
            costs: &mut [f32; 4],
        ) -> u32 {
            let k = keys.as_mut_ptr() as usize as u32;
            let c = costs.as_mut_ptr() as usize as u32;
            self.call(
                self.target.layout.pool_candidates_va,
                pool,
                &[link, dir, k, c],
            )
        }

        fn full_replan(&mut self, call: &ShiftRefillCall, rec: u32, allow_u: bool) {
            self.call(
                self.target.layout.full_replan_va,
                call.veh,
                &[
                    call.agent,
                    rec,
                    call.req,
                    call.link,
                    call.dir,
                    u32::from(allow_u),
                ],
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testkit::hyst::{
        AGENT, DIR, FakeHystEngine, HystWorld, LINK, N_LINKS, POOL, QUEUE, REQ, VEH, call, key,
        target,
    };

    fn cfg() -> HystConfig {
        HystConfig::v4_2a()
    }

    fn run(w: &HystWorld, e: &mut FakeHystEngine<'_>, cfg: &HystConfig) -> HystDecision {
        evaluate_shift_refill(cfg, &target(), w, e, &call())
    }

    #[test]
    fn presets() {
        let d = HystConfig::default();
        assert!(!d.enabled);
        let v = HystConfig::v4_2a();
        assert!(v.enabled && v.allow_uturn_fallback);
        assert_eq!((v.min_hyst_m, v.max_hyst_m), (500.0, 500.0));
        assert!(v.is_valid());
        assert_eq!(
            v.with_range(200.0, 600.0)
                .map(|c| (c.min_hyst_m, c.max_hyst_m)),
            Some((200.0, 600.0))
        );
        assert_eq!(v.with_range(600.0, 200.0), None);
        assert_eq!(v.with_range(f32::NAN, 1.0), None);
        assert_eq!(v.with_range(-1.0, 1.0), None);
        assert_eq!(v.with_range(250.0, f32::INFINITY), None);
    }

    #[test]
    fn flat_threshold_is_constant() {
        let c = cfg();
        for a in 0..200u32 {
            assert_eq!(threshold_for(&c, a, a * 7, 0x1000 + a * 0x4d0), 500.0);
        }
        // max < min: constant min.
        let c = HystConfig {
            min_hyst_m: 250.0,
            max_hyst_m: 100.0,
            ..cfg()
        };
        assert_eq!(threshold_for(&c, 1, 2, 3), 250.0);
    }

    #[test]
    fn spread_threshold_is_deterministic_and_covers_range() {
        let c = cfg().with_range(200.0, 600.0).unwrap();
        let (mut lo, mut hi, mut sum) = (f32::MAX, f32::MIN, 0.0f64);
        let n = 4000u32;
        for i in 0..n {
            let agent = 0x2000_0000 + i * 0x1d8;
            let h = threshold_for(&c, i % 97, 1150, agent);
            assert_eq!(h, threshold_for(&c, i % 97, 1150, agent), "deterministic");
            assert!((200.0..=600.0).contains(&h));
            lo = lo.min(h);
            hi = hi.max(h);
            sum += f64::from(h);
        }
        assert!(lo < 220.0 && hi > 580.0, "{lo} {hi}");
        let mean = sum / f64::from(n);
        assert!((mean - 400.0).abs() < 15.0, "{mean}");
        assert_ne!(
            threshold_for(&c, 1, 1150, 0x2000_0000),
            threshold_for(&c, 1, 1150, 0x2000_01d8),
            "different agents differ"
        );
    }

    #[test]
    fn switches_when_best_beats_committed_by_more_than_h() {
        let w = HystWorld::new();
        let mut e = FakeHystEngine::new(&w);
        // g(committed) 1000, g(best) 400: delta 600 > 500.
        assert_eq!(
            run(&w, &mut e, &cfg()),
            HystDecision::Switched {
                from: key(20, 0),
                best: key(30, 1),
                delta_m: 600.0,
                threshold_m: 500.0,
                new_next: key(30, 1),
                uturn_fallback: false,
            }
        );
        assert_eq!(e.replans, [1, 0], "one allowU = 0 replan");
        assert_eq!(w.path(1), key(30, 1));
    }

    /// Phase 3c hook point: a pinned trip is decided on its target field
    /// (v4.2b `H_i` kept), an unusable field skips, and `NotPinned` keeps
    /// the v4.2 decision bit-for-bit.
    #[test]
    fn pinned_steer_uses_target_field_with_hysteresis() {
        /// `costs` per candidate key, committed cost, or a fixed answer.
        struct Fixed {
            mode: u8,
            committed: f32,
            per_key: Vec<(i32, f32)>,
            calls: Vec<(u32, u32, i32, i32)>,
        }
        impl PinnedSteer for Fixed {
            fn pinned_costs(
                &mut self,
                veh: u32,
                trans_idx: u32,
                cur: i32,
                keys: &[i32; 4],
                n: u32,
                committed: i32,
                costs: &mut [f32; 4],
            ) -> PinnedCosts {
                self.calls.push((veh, trans_idx, cur, committed));
                match self.mode {
                    0 => PinnedCosts::NotPinned,
                    1 => PinnedCosts::PinnedNoField,
                    _ => {
                        for (i, c) in costs.iter_mut().enumerate() {
                            *c = if (i as u32) < n {
                                self.per_key
                                    .iter()
                                    .find(|(k, _)| *k == keys[i])
                                    .map_or(f32::INFINITY, |x| x.1)
                            } else {
                                f32::INFINITY
                            };
                        }
                        PinnedCosts::Steered {
                            committed: self.committed,
                        }
                    }
                }
            }
        }
        let w = HystWorld::new();
        let mut e = FakeHystEngine::new(&w);
        // Unusable field: skip (no pool-g replan for a pinned trip).
        let mut nofield = Fixed {
            mode: 1,
            committed: 0.0,
            per_key: Vec::new(),
            calls: Vec::new(),
        };
        assert_eq!(
            evaluate_shift_refill_with(&cfg(), &target(), &w, &mut e, &call(), &mut nofield),
            HystDecision::Skipped(GateSkip::OdPinned)
        );
        assert_eq!(
            nofield.calls,
            vec![(VEH, crate::testkit::hyst::TRANS, key(LINK, DIR), key(20, 0))],
            "queried with the entered half-edge, req's transIdx and path[1]"
        );
        assert_eq!(e.replans, [0, 0]);
        // Pinned, committed (20,0) is the target-field best: kept even
        // though pool g would switch (pool g says 30,1 is 600 m better).
        let mut on_field = Fixed {
            mode: 2,
            committed: 100.0,
            per_key: vec![(key(20, 0), 100.0), (key(30, 1), 900.0)],
            calls: Vec::new(),
        };
        let d = evaluate_shift_refill_with(&cfg(), &target(), &w, &mut e, &call(), &mut on_field);
        assert!(
            matches!(d, HystDecision::Kept { best, .. } if best == key(20, 0)),
            "{d:?}"
        );
        assert_eq!(e.replans, [0, 0]);
        // Pinned, committed worse than target best by <= H: kept (H_i).
        let mut within = Fixed {
            mode: 2,
            committed: 900.0,
            per_key: vec![(key(20, 0), 900.0), (key(30, 1), 450.0)],
            calls: Vec::new(),
        };
        let d = evaluate_shift_refill_with(&cfg(), &target(), &w, &mut e, &call(), &mut within);
        assert!(
            matches!(d, HystDecision::Kept { delta_m, .. } if delta_m == 450.0),
            "{d:?}"
        );
        // Pinned, committed worse by > H: engine-normal switch.
        let mut worse = Fixed {
            mode: 2,
            committed: 2000.0,
            per_key: vec![(key(20, 0), 2000.0), (key(30, 1), 450.0)],
            calls: Vec::new(),
        };
        let d = evaluate_shift_refill_with(&cfg(), &target(), &w, &mut e, &call(), &mut worse);
        assert!(
            matches!(d, HystDecision::Switched { delta_m, .. } if delta_m == 1550.0),
            "{d:?}"
        );
        assert_eq!(e.replans, [1, 0]);
        // Unpinned: exactly the v4.2 switch on pool g.
        w.set_path(1, key(20, 0), 3);
        let mut e = FakeHystEngine::new(&w);
        let mut none = Fixed {
            mode: 0,
            committed: 0.0,
            per_key: Vec::new(),
            calls: Vec::new(),
        };
        let d = evaluate_shift_refill_with(&cfg(), &target(), &w, &mut e, &call(), &mut none);
        assert!(matches!(d, HystDecision::Switched { .. }), "{d:?}");
        assert_eq!(none.calls.len(), 1);
        // A gate that holds earlier never consults OD.
        let shared = HystShared::new();
        assert!(shared.configure(target(), &cfg()));
        shared.set_enabled(true);
        let mut never = Fixed {
            mode: 1,
            committed: 0.0,
            per_key: Vec::new(),
            calls: Vec::new(),
        };
        assert_eq!(
            after_shift_refill_with(&shared, true, &w, &mut e, &call(), &mut never),
            HystDecision::Bypassed
        );
        assert!(never.calls.is_empty());
        w.set_path(1, key(20, 0), 3);
        assert_eq!(
            after_shift_refill_with(&shared, false, &w, &mut e, &call(), &mut never),
            HystDecision::Skipped(GateSkip::OdPinned)
        );
        assert_eq!(shared.stats.snapshot().gated_skip, 1);
    }

    #[test]
    fn keeps_within_hysteresis_and_when_committed_is_best() {
        let w = HystWorld::new();
        let mut e = FakeHystEngine::new(&w);
        w.set_g(key(30, 1), 500.0); // delta exactly 500: not > H
        assert!(matches!(
            run(&w, &mut e, &cfg()),
            HystDecision::Kept { delta_m, .. } if delta_m == 500.0
        ));
        // A spread threshold above the delta also keeps.
        w.set_g(key(30, 1), 400.0);
        let wide = cfg().with_range(700.0, 900.0).unwrap();
        assert!(matches!(
            run(&w, &mut e, &wide),
            HystDecision::Kept { threshold_m, .. } if (700.0..=900.0).contains(&threshold_m)
        ));
        w.set_g(key(30, 1), 1200.0);
        assert_eq!(
            run(&w, &mut e, &cfg()),
            HystDecision::Kept {
                committed: key(20, 0),
                best: key(20, 0),
                delta_m: 0.0,
                threshold_m: 500.0
            }
        );
        assert_eq!(e.replans, [0, 0]);
        assert_eq!(w.path(1), key(20, 0), "untouched");
    }

    #[test]
    fn uturn_candidate_is_never_best_and_unreachable_committed_switches() {
        let w = HystWorld::new();
        let mut e = FakeHystEngine::new(&w);
        // The U-turn back onto link 10 has the lowest g but is excluded.
        w.set_g(key(LINK, 0), -5000.0);
        w.set_g(key(30, 1), 900.0);
        assert!(matches!(
            run(&w, &mut e, &cfg()),
            HystDecision::Kept { best, .. } if best == key(30, 1)
        ));
        // Committed hop unreachable (+inf): switch.
        w.set_g(key(20, 0), f32::INFINITY);
        assert!(matches!(
            run(&w, &mut e, &cfg()),
            HystDecision::Switched { delta_m, .. } if delta_m == f32::INFINITY
        ));
        // Committed U-turn onto the entered link: treated as +inf.
        let w = HystWorld::new();
        let mut e = FakeHystEngine::new(&w);
        w.set_path(1, key(LINK, 0), 3);
        assert!(matches!(
            run(&w, &mut e, &cfg()),
            HystDecision::Switched { from, best, .. }
                if from == key(LINK, 0) && best == key(30, 1)
        ));
    }

    /// P0-4: SimCity stores "unreachable" as `FLT_MAX` (`3.4e38`), which is
    /// finite in Rust: it must never be the clean best, and a committed hop
    /// at `FLT_MAX` counts as `+inf`.
    #[test]
    fn flt_max_g_is_never_best_and_counts_as_unreachable() {
        assert!(f32::MAX.is_finite() && !g_usable(f32::MAX) && !g_usable(1e30));
        assert!(g_usable(0.0) && g_usable(9.9e29) && !g_usable(f32::NAN));
        let w = HystWorld::new();
        let l = target().layout;
        let keys = [key(20, 0), key(30, 1), -1, -1];
        // The only other candidate at FLT_MAX: the committed (20,0) wins.
        w.set_g(key(30, 1), f32::MAX);
        let m = w.mem.borrow();
        assert_eq!(
            clean_best(&*m, &l, POOL, &keys, 2, LINK as i32),
            Ok(Some((key(20, 0), 1000.0)))
        );
        drop(m);
        // Both at FLT_MAX: no alternative at all.
        w.set_g(key(20, 0), f32::MAX);
        let m = w.mem.borrow();
        assert_eq!(clean_best(&*m, &l, POOL, &keys, 2, LINK as i32), Ok(None));
        assert_eq!(
            committed_g(&*m, &l, POOL, key(20, 0), LINK as i32),
            Ok(f32::INFINITY)
        );
        drop(m);
        // A committed hop at FLT_MAX vs a reachable best: switch (+inf).
        w.set_g(key(30, 1), 400.0);
        let mut e = FakeHystEngine::new(&w);
        assert!(matches!(
            run(&w, &mut e, &cfg()),
            HystDecision::Switched { delta_m, best, .. }
                if delta_m == f32::INFINITY && best == key(30, 1)
        ));
    }

    #[test]
    fn uturn_fallback_replans_with_allow_u_only_when_enabled() {
        let w = HystWorld::new();
        let mut e = FakeHystEngine::new(&w);
        e.replan_to = [-1, key(LINK, 0)];
        assert!(matches!(
            run(&w, &mut e, &cfg()),
            HystDecision::Switched { uturn_fallback: true, new_next, .. } if new_next == key(LINK, 0)
        ));
        assert_eq!(e.replans, [1, 1]);

        let w = HystWorld::new();
        let mut e = FakeHystEngine::new(&w);
        e.replan_to = [-1, key(LINK, 0)];
        let no_u = HystConfig {
            allow_uturn_fallback: false,
            ..cfg()
        };
        assert!(matches!(
            run(&w, &mut e, &no_u),
            HystDecision::Switched {
                uturn_fallback: false,
                new_next: -1,
                ..
            }
        ));
        assert_eq!(e.replans, [1, 0]);
    }

    #[test]
    fn every_gate_skips_without_replanning() {
        type Setup = fn(&HystWorld, &mut FakeHystEngine<'_>);
        let cases: [(&str, Setup, GateSkip); 12] = [
            (
                "drone",
                |w, _| w.poke(VEH + 0x30, 0xCAD3_7BD0u32),
                GateSkip::NotCars,
            ),
            (
                "pull-in 0x800",
                |w, _| w.poke(AGENT + 0x40, 0x800u32),
                GateSkip::AgentFlags,
            ),
            (
                "pull-out 0x20000",
                |w, _| w.poke(AGENT + 0x40, 0x2_0001u32),
                GateSkip::AgentFlags,
            ),
            (
                "lot drive 0x400000",
                |w, _| w.poke(AGENT + 0x40, 0x40_0000u32),
                GateSkip::AgentFlags,
            ),
            (
                "within 10 m 0x100000",
                |w, _| w.poke(AGENT + 0x40, 0x10_0000u32),
                GateSkip::AgentFlags,
            ),
            (
                "shift fell back",
                |w, _| w.set_path(0, key(LINK, 0), 3),
                GateSkip::ShiftFellBack,
            ),
            (
                "no committed hop",
                |w, _| w.set_path(1, -1, 3),
                GateSkip::NoCommittedHop,
            ),
            (
                "destination ctrl 8",
                |w, _| w.set_path(1, key(20, 0), 8),
                GateSkip::Destination,
            ),
            (
                "destination ctrl 9",
                |w, _| w.set_path(1, key(20, 0), 9),
                GateSkip::Destination,
            ),
            (
                "about to arrive",
                |w, _| w.poke(QUEUE + 4, key(20, 0) as u32),
                GateSkip::AboutToArrive,
            ),
            ("no pool", |_, e| e.pool = 0, GateSkip::NoPool),
            ("single candidate", |_, e| e.n = 1, GateSkip::FewCandidates),
        ];
        for (name, setup, want) in cases {
            let w = HystWorld::new();
            let committed = w.path(1);
            let mut e = FakeHystEngine::new(&w);
            setup(&w, &mut e);
            assert_eq!(
                run(&w, &mut e, &cfg()),
                HystDecision::Skipped(want),
                "{name}"
            );
            assert_eq!(e.replans, [0, 0], "{name}");
            if want != GateSkip::NoCommittedHop {
                assert_eq!(w.path(1), committed, "{name}");
            }
            // Gates 1–5 never query the pool.
            if !matches!(want, GateSkip::NoPool | GateSkip::FewCandidates) {
                assert_eq!(e.pool_queries.get(), 0, "{name}");
            }
        }
        // Unrelated flag bits (in box 0x400, line 0x200, one-way bit) do not gate.
        let w = HystWorld::new();
        let mut e = FakeHystEngine::new(&w);
        w.poke(AGENT + 0x40, 0x200u32 | 0x400 | 0x0800_0000);
        assert!(matches!(
            run(&w, &mut e, &cfg()),
            HystDecision::Switched { .. }
        ));
        // Empty waypoint queue (overshoot path) is allowed.
        let w = HystWorld::new();
        let mut e = FakeHystEngine::new(&w);
        w.poke(AGENT + 0xd0, QUEUE);
        assert!(matches!(
            run(&w, &mut e, &cfg()),
            HystDecision::Switched { .. }
        ));
        // Only U-turn / non-finite alternatives.
        let w = HystWorld::new();
        let mut e = FakeHystEngine::new(&w);
        w.set_g(key(20, 0), f32::NAN);
        w.set_g(key(30, 1), f32::INFINITY);
        assert_eq!(
            run(&w, &mut e, &cfg()),
            HystDecision::Skipped(GateSkip::NoAlternative)
        );
        // NaN committed with a finite alternative.
        let w = HystWorld::new();
        let mut e = FakeHystEngine::new(&w);
        e.keys = [key(30, 1), key(40, 0), -1, -1];
        e.n = 2;
        w.set_g(key(40, 0), 800.0);
        w.set_g(key(20, 0), f32::NAN);
        assert_eq!(
            run(&w, &mut e, &cfg()),
            HystDecision::Skipped(GateSkip::CommittedUnpriced)
        );
        // Bad args: dir 2.
        let w = HystWorld::new();
        let mut e = FakeHystEngine::new(&w);
        let c = ShiftRefillCall { dir: 2, ..call() };
        assert_eq!(
            evaluate_shift_refill(&cfg(), &target(), &w, &mut e, &c),
            HystDecision::Skipped(GateSkip::BadArgs)
        );
        assert_eq!((c.link, DIR), (LINK, 1));
    }

    #[test]
    fn malformed_engine_data_fails_closed() {
        type Setup = fn(&HystWorld, &mut FakeHystEngine<'_>);
        let cases: [(&str, Setup, HystError); 6] = [
            (
                "vehicle vtable",
                |w, _| w.poke(VEH, 0x1234u32),
                HystError::ForeignVehicle(0x1234),
            ),
            (
                "transIdx past rec92 end",
                |w, _| w.poke(REQ + 0x10, 8u32),
                HystError::BadRecord(8),
            ),
            (
                "foreign pool",
                |w, _| w.poke(POOL, 0x00d2_6b84u32),
                HystError::ForeignPool(0x00d2_6b84),
            ),
            (
                "candidate count",
                |_, e| e.n = 5,
                HystError::BadCandidateCount(5),
            ),
            (
                "candidate past slot vector",
                |_, e| e.keys[1] = key(N_LINKS, 1),
                HystError::BadSlot(key(N_LINKS, 1)),
            ),
            (
                "unreadable queue",
                |w, _| w.poke(AGENT + 0xcc, 0x0bad_0000u32),
                HystError::Unreadable(0x0bad_0004),
            ),
        ];
        for (name, setup, want) in cases {
            let w = HystWorld::new();
            let mut e = FakeHystEngine::new(&w);
            setup(&w, &mut e);
            assert_eq!(run(&w, &mut e, &cfg()), HystDecision::Error(want), "{name}");
            assert_eq!(e.replans, [0, 0], "{name}");
            assert_eq!(w.path(1), key(20, 0), "{name}");
        }
    }

    #[test]
    fn kill_switch_and_disable_bypass_with_counters() {
        let shared = HystShared::new();
        let w = HystWorld::new();
        let mut e = FakeHystEngine::new(&w);
        let c = call();
        // Not configured: bypass.
        assert_eq!(
            after_shift_refill(&shared, false, &w, &mut e, &c),
            HystDecision::Bypassed
        );
        shared.set_enabled(true);
        assert!(!shared.is_enabled(), "cannot arm without a target");
        assert!(shared.configure(target(), &cfg()));
        // Configured but not armed: bypass.
        assert_eq!(
            after_shift_refill(&shared, false, &w, &mut e, &c),
            HystDecision::Bypassed
        );
        shared.set_enabled(true);
        assert!(shared.is_enabled());
        assert_eq!(shared.config(), cfg());
        // Kill switch tripped: bypass, no engine call at all.
        assert_eq!(
            after_shift_refill(&shared, true, &w, &mut e, &c),
            HystDecision::Bypassed
        );
        assert_eq!(e.pool_queries.get(), 0);
        assert_eq!(w.path(1), key(20, 0));
        // Armed and not tripped: decides.
        assert!(matches!(
            after_shift_refill(&shared, false, &w, &mut e, &c),
            HystDecision::Switched { .. }
        ));
        assert_eq!(e.replans, [1, 0]);
        assert_eq!(
            shared.stats.snapshot(),
            HystStatsSnapshot {
                calls: 4,
                bypassed: 3,
                switched: 1,
                ..HystStatsSnapshot::default()
            }
        );
        // Re-configuring tunables is allowed; a different target is refused.
        let spread = cfg().with_range(200.0, 600.0).unwrap();
        assert!(shared.configure(target(), &spread));
        assert_eq!(shared.config(), spread);
        let other = HystTarget {
            car_handler: 1,
            ..target()
        };
        assert!(!shared.configure(other, &cfg()));
        assert_eq!(shared.target(), Some(&target()));
        shared.set_enabled(false);
        assert!(!shared.is_enabled());
    }

    #[test]
    fn status_v1_layout_and_capture() {
        assert_eq!(core::mem::offset_of!(HystStatusV1, calls), 32);
        assert_eq!(core::mem::offset_of!(HystStatusV1, errors), 80);
        let shared = HystShared::new();
        assert!(shared.configure(target(), &cfg().with_range(200.0, 600.0).unwrap()));
        shared.set_enabled(true);
        shared.stats.record(&HystDecision::Kept {
            committed: 1,
            best: 1,
            delta_m: 0.0,
            threshold_m: 1.0,
        });
        let st = HystStatusV1::capture(&shared, 2, 0);
        assert_eq!(({ st.size }, { st.version }, { st.enabled }), (88, 1, 1));
        assert_eq!(
            ({ st.installed_sites }, { st.allow_uturn_fallback }),
            (2, 1)
        );
        assert_eq!(({ st.min_hyst_m }, { st.max_hyst_m }), (200.0, 600.0));
        assert_eq!(({ st.calls }, { st.kept }, { st.switched }), (1, 1, 0));
    }

    #[test]
    fn stats_count_every_kind() {
        let s = HystStats::new();
        for d in [
            HystDecision::Bypassed,
            HystDecision::Skipped(GateSkip::NoPool),
            HystDecision::Kept {
                committed: 1,
                best: 1,
                delta_m: 0.0,
                threshold_m: 1.0,
            },
            HystDecision::Switched {
                from: 1,
                best: 2,
                delta_m: 9.0,
                threshold_m: 1.0,
                new_next: -1,
                uturn_fallback: true,
            },
            HystDecision::Error(HystError::BadSlot(1)),
        ] {
            s.record(&d);
        }
        assert_eq!(
            s.snapshot(),
            HystStatsSnapshot {
                calls: 5,
                bypassed: 1,
                gated_skip: 1,
                kept: 1,
                switched: 1,
                uturn_fallbacks: 1,
                errors: 1,
            }
        );
    }

    #[test]
    fn counters_are_thread_safe() {
        let shared = std::sync::Arc::new(HystShared::new());
        let hs: Vec<_> = (0..4)
            .map(|_| {
                let s = shared.clone();
                std::thread::spawn(move || {
                    for _ in 0..1000 {
                        s.stats.record(&HystDecision::Skipped(GateSkip::NotCars));
                    }
                })
            })
            .collect();
        for h in hs {
            h.join().unwrap();
        }
        let s = shared.stats.snapshot();
        assert_eq!((s.calls, s.gated_skip), (4000, 4000));
    }
}
