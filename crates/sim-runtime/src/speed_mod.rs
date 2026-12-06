//! Ultra-Cheetah: `SC13_SPEED_MULT` = 1×–4× the retail Cheetah speed
//! (2.0 → up to 8.0), on any preset (with [`crate::session::Preset::Vanilla`]
//! it gives pure-vanilla A days at 2×–4× for ABBA benchmarks).
//!
//! **Mechanism.** Two instructions load the shared read-only `.rdata` `2.0f`
//! at `0xCF850C` (818 xrefs, so it is **never written**):
//!
//! * `0x41b4c9` `movss xmm0, [0xCF850C]`: the per-frame sim-speed clamp
//!   (`comiss` against `App + 0x184`);
//! * `0x76d697` `movss xmm1, [0xCF850C]`: the Cheetah button's speed.
//!
//! Their absolute operands (`0x41b4cd`, `0x76d69b`) are redirected to
//! [`SPEED_CAP_F32`], a DLL-owned `f32` cell (the module is pinned before any
//! hook, so the cell outlives every reader). The cell holds `2.0` until the
//! runtime arms it with `2.0 · mult`, and is reset to `2.0` **first** on a
//! kill-switch trip, `SdQuiesce` and `SdDrain`, so the retail clamp is back
//! at once, before any unhooking. `0x41b4cd` straddles two 8-byte blocks and
//! is patched with [`crate::hooks::swap_abs_operand`]'s guarded protocol.
//!
//! **Live speed.** Clicking Cheetah after arming applies `2.0 · mult` through
//! the redirected button operand. If the game is already in Cheetah when the
//! mod arms, [`sync_live_cheetah_speed`] writes the boosted speed into the
//! `App` singleton (`[0xE4FF44] + 0x184`), only when the `App` vtable
//! matches, the game is unpaused (`+0x180 == 0`) and the current speed is
//! retail Cheetah (Turtle 0.25 / Llama 1.0 are never touched). Disarming
//! writes `2.0` back over any boosted speed.
//!
//! **Adaptive pipe stepping (§36.6 (B″), zero-starvation 4×).** Lifting
//! the clamp alone hands one `k`× larger `dt` to every component once per
//! frame: GlassBox ticks scale, but `cTransportPipe::DtUpdate`'s round-robin
//! field refresh (one pool per list per call, pop budget `100`) does not,
//! so the utility network gets `1/k` of its retail route refreshes per game
//! minute. The first fix (calling the whole `DtUpdate` `k` times) also
//! repeated the O(all pools) `0x760ab0` dispatch `k`× and collapsed to
//! 3.5 FPS. Live RE of `0x7620a0` / `0x760bac..0x760c22` split it in two:
//!
//! * **phase refills**: `acc[+0x114] += dt; phase = int(acc) & 3`; a
//!   source refills at most once per call on a phase crossing while drain
//!   scales with `dt`, so one call is exact for `dt < 1`; only
//!   `dt >= 0.95` is split, into `ceil(dt / 0.95)` (max 8) calls;
//! * **route refresh**: the O(1) round-robin block (`0x7620ab..0x76217f`)
//!   is replayed `k - phase_steps` more times by
//!   [`pipe_round_robin_refresh`] (vtables and network version checked,
//!   fail closed), so route fields keep their retail cadence with **zero**
//!   extra `0x760ab0` passes.
//!
//! With the mod armed, `cTransportPipe` vtable `0xD27324` slot 8
//! (`0xD27344`, `0x7620a0`, `ret 4`) is replaced by a stub that reads the
//! live sim speed (`[0xE4FF44] + 0x184`, `App` vtable checked, unpaused),
//! takes `k = `[`pipe_substep_count`] and runs [`adaptive_pipe_plan`].
//! Turtle / Llama / retail Cheetah, a paused game, an unreadable or foreign
//! `App`, a trip and any panic are always the single vanilla call.
//! [`SPEED_SUBSTEP`] disarms with the cell (kill switch, quiesce, drain).
//!
//! Everything here is allocation-free.

use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

use crate::memory::{EngineMemory, EngineMemoryExt};
use crate::profiles::SpeedModLayout;

/// Environment variable: Cheetah multiplier in `[1.0, 4.0]` (default `1.0`
/// = off).
pub const SPEED_MULT_ENV: &str = "SC13_SPEED_MULT";
/// Retail Cheetah speed (and the retail clamp).
pub const RETAIL_CHEETAH: f32 = 2.0;
/// Smallest multiplier (off).
pub const MIN_MULT: f32 = 1.0;
/// Largest multiplier (8.0 sim speed).
pub const MAX_MULT: f32 = 4.0;
/// Half-width of the "already in retail Cheetah" window (`[1.99, 2.01]`).
pub const CHEETAH_EPS: f32 = 0.01;

/// Ultra-Cheetah settings.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpeedModConfig {
    /// Cheetah multiplier, `[1.0, 4.0]`.
    pub mult: f32,
}

impl Default for SpeedModConfig {
    fn default() -> Self {
        Self { mult: MIN_MULT }
    }
}

impl SpeedModConfig {
    /// `Some` if `mult` is finite and in `[1.0, 4.0]`.
    #[must_use]
    pub fn new(mult: f32) -> Option<Self> {
        (mult.is_finite() && (MIN_MULT..=MAX_MULT).contains(&mult)).then_some(Self { mult })
    }

    /// Parses an [`SPEED_MULT_ENV`] value (surrounding whitespace ignored).
    #[must_use]
    pub fn parse(s: &str) -> Option<Self> {
        s.trim().parse::<f32>().ok().and_then(Self::new)
    }

    /// `true` if the mod changes anything (`mult > 1.0`).
    #[must_use]
    pub fn enabled(&self) -> bool {
        self.mult > MIN_MULT
    }

    /// Boosted Cheetah speed / clamp (`2.0 · mult`).
    #[must_use]
    pub fn cheetah_speed(&self) -> f32 {
        RETAIL_CHEETAH * self.mult
    }
}

/// A 4-byte aligned `f32` cell the game reads through a redirected
/// `movss [abs32]` operand.
#[derive(Debug)]
#[repr(transparent)]
pub struct SpeedCap(AtomicU32);

impl Default for SpeedCap {
    fn default() -> Self {
        Self::new()
    }
}

impl SpeedCap {
    /// A cell holding the retail `2.0`.
    #[must_use]
    pub const fn new() -> Self {
        Self(AtomicU32::new(0x4000_0000))
    }

    /// Current value.
    #[must_use]
    pub fn get(&self) -> f32 {
        f32::from_bits(self.0.load(Ordering::Acquire))
    }

    /// Arms the boosted clamp (`2.0 · mult`).
    pub fn arm(&self, cfg: &SpeedModConfig) {
        self.0
            .store(cfg.cheetah_speed().to_bits(), Ordering::Release);
    }

    /// Restores the retail `2.0` (kill switch, quiesce, drain).
    pub fn reset(&self) {
        self.0.store(RETAIL_CHEETAH.to_bits(), Ordering::Release);
    }

    /// Address of the cell as the 32-bit game sees it (meaningful on
    /// `i686` only; the operands are never patched elsewhere).
    #[must_use]
    pub fn va(&self) -> u32 {
        core::ptr::from_ref(&self.0) as usize as u32
    }
}

const _: () = assert!(core::mem::size_of::<SpeedCap>() == 4);
const _: () = assert!(core::mem::align_of::<SpeedCap>() == 4);

/// The DLL-owned cell both redirected operands point at.
pub static SPEED_CAP_F32: SpeedCap = SpeedCap::new();

/// Live speeds up to `2.0 + this` (Turtle `0.25`, Llama `1.0`, retail
/// Cheetah `2.0`) never sub-step.
pub const SUBSTEP_RETAIL_SLACK: f32 = 0.05;
/// Tolerance on `live_speed / 2.0` before rounding up, so `f32` noise
/// (e.g. `6.0000005 / 2`) never adds a needless extra sub-step.
pub const SUBSTEP_ROUND_EPS: f32 = 1e-3;

/// Sub-steps for one `cTransportPipe::DtUpdate(dt)` call: `1` unless the
/// mod is `armed`, `dt` is finite and positive and the live `App + 0x184`
/// speed is finite and above retail Cheetah (`> 2.05`); then
/// `ceil(live_speed / 2.0)` clamped to `[1, ceil(max_mult)]` (and never
/// above [`MAX_MULT`]): Turtle / Llama / Cheetah → 1, `4.0` → 2, `6.0` →
/// 3, `8.0` → 4. Pure, portable.
#[must_use]
pub fn pipe_substep_count(dt: f32, live_speed: f32, armed: bool, max_mult: f32) -> u32 {
    if !armed
        || !dt.is_finite()
        || dt <= 0.0
        || !live_speed.is_finite()
        || live_speed <= RETAIL_CHEETAH + SUBSTEP_RETAIL_SLACK
    {
        return 1;
    }
    let cap = if max_mult.is_finite() {
        max_mult.ceil().clamp(1.0, MAX_MULT)
    } else {
        1.0
    };
    ((live_speed / RETAIL_CHEETAH - SUBSTEP_ROUND_EPS).ceil()).clamp(1.0, cap) as u32
}

/// `dt` at or above which one `cTransportPipe::DtUpdate` call could lose an
/// integer phase crossing (`acc[+0x114] += dt; phase = int(acc) & 3`): the
/// per-source refill in `0x760ab0` fires at most once per call, so a call
/// with `dt >= 1.0` can skip a crossing. Below this one call is exact.
pub const PHASE_SPLIT_DT: f32 = 0.95;
/// Most phase steps one call is ever split into (`dt` up to `7.6` exact).
pub const MAX_PHASE_STEPS: u32 = 8;

/// How one boosted pipe `DtUpdate` call is run (§36.6 adaptive Super
/// Cheetah): `phase_steps` calls of the original with `step_dt` each (the
/// fewest that keep every refill phase crossing), then `extra_rr` cheap
/// round-robin route refreshes ([`pipe_round_robin_refresh`]) so the
/// utility route fields keep their retail refreshes per game minute with
/// **no** extra O(all pools) `0x760ab0` passes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PipeStepPlan {
    /// Calls of the original (`>= 1`).
    pub phase_steps: u32,
    /// `dt` of every call (`dt / phase_steps`; the call's value, bit-exact,
    /// when `phase_steps == 1`).
    pub step_dt: f32,
    /// Extra round-robin refreshes after the original calls.
    pub extra_rr: u32,
}

impl PipeStepPlan {
    /// The vanilla single call.
    #[must_use]
    pub const fn single(dt: f32) -> Self {
        Self {
            phase_steps: 1,
            step_dt: dt,
            extra_rr: 0,
        }
    }

    /// Calls `f(step_dt)` `phase_steps` times.
    pub fn run(&self, mut f: impl FnMut(f32)) {
        for _ in 0..self.phase_steps.max(1) {
            f(self.step_dt);
        }
    }
}

/// The adaptive plan for one pipe call of `dt` at `target_mult` (the
/// retail-Cheetah multiple of the live speed, [`pipe_substep_count`]):
///
/// * `target_mult <= 1`, `dt` non-finite or `<= 0`: [`PipeStepPlan::single`];
/// * else `phase_steps = 1` below [`PHASE_SPLIT_DT`], `ceil(dt / 0.95)`
///   otherwise, clamped to `[1, MAX_PHASE_STEPS]`; `step_dt = dt /
///   phase_steps` (bit-exact `dt` for one step); `extra_rr = target_mult -
///   phase_steps` (saturating).
///
/// Pure, portable, allocation-free.
#[must_use]
pub fn adaptive_pipe_plan(dt: f32, target_mult: u32) -> PipeStepPlan {
    if target_mult <= 1 || !dt.is_finite() || dt <= 0.0 {
        return PipeStepPlan::single(dt);
    }
    let phase_steps = if dt < PHASE_SPLIT_DT {
        1
    } else {
        // `dt` is finite and positive: the `as` saturates harmlessly.
        (dt / PHASE_SPLIT_DT).ceil() as u32
    }
    .clamp(1, MAX_PHASE_STEPS);
    let step_dt = if phase_steps == 1 {
        dt
    } else {
        dt / phase_steps as f32
    };
    PipeStepPlan {
        phase_steps,
        step_dt,
        extra_rr: target_mult.saturating_sub(phase_steps),
    }
}

/// `__thiscall` game calls the round-robin replay makes (live: the game's
/// FP environment around each call; tests: a recorder).
pub trait PipeRrCalls {
    /// Calls `f` with `ecx = this` and `args`; returns `eax`.
    fn call(&mut self, f: u32, this: u32, args: &[u32]) -> u32;
}

/// What one [`pipe_round_robin_refresh`] did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RrOutcome {
    /// Ran (each list refreshed one pool unless it was empty).
    Refreshed {
        /// Deque A (`cPool`) refreshed one pool.
        a: bool,
        /// Deque B (`cDirectionPool`) refreshed one pool.
        b: bool,
    },
    /// `pipe + 0x50` is null: nothing to refresh (vanilla skips too).
    NoNetwork,
    /// `[pipe + 0x120] != [net + 0x12c]`: the network changed under the
    /// pipe; only the original `DtUpdate` may resync it.
    VersionMismatch,
    /// An identity / read check failed: nothing written, no game call made
    /// for that list (fail closed; the caller stops its extra refreshes).
    Rejected(&'static str),
}

/// One cheap round-robin refresh of `pipe`'s two pool lists, replaying
/// `cTransportPipe::DtUpdate`'s `0x7620ab..0x76217f` block: for each
/// non-empty list (`[pipe+head] != [pipe+tail]`) the cursor advances
/// (`idx = cursor + 1`, wrapping to `0` at `size()`), the pool is fetched
/// through `operator[]`, its vtable and its `+0x160` route vtable are
/// checked **before** any write or refresh call, then the cursor is stored,
/// `refresh(pipe, pool)` and `route vt[2](100)` run.
///
/// Guards (exact): `this` vtable, network non-null and network version
/// current. Zero-alloc.
pub fn pipe_round_robin_refresh(
    mem: &mut impl EngineMemory,
    calls: &mut impl PipeRrCalls,
    l: &crate::profiles::PipeRrLayout,
    pipe: u32,
) -> RrOutcome {
    if pipe == 0 || mem.read_pod::<u32>(pipe) != Some(l.pipe_vtable) {
        return RrOutcome::Rejected("pipe vtable");
    }
    let Some(net) = mem.read_pod::<u32>(pipe.wrapping_add(l.net_offset)) else {
        return RrOutcome::Rejected("pipe network");
    };
    if net == 0 {
        return RrOutcome::NoNetwork;
    }
    let pipe_ver = mem.read_pod::<u32>(pipe.wrapping_add(l.pipe_version_offset));
    let net_ver = mem.read_pod::<u32>(net.wrapping_add(l.net_version_offset));
    match (pipe_ver, net_ver) {
        (Some(p), Some(n)) if p == n => {}
        (Some(_), Some(_)) => return RrOutcome::VersionMismatch,
        _ => return RrOutcome::Rejected("network version"),
    }
    let mut done = [false; 2];
    for (i, list) in [&l.a, &l.b].into_iter().enumerate() {
        match refresh_list(mem, calls, l, pipe, list) {
            Ok(d) => done[i] = d,
            Err(why) => return RrOutcome::Rejected(why),
        }
    }
    RrOutcome::Refreshed {
        a: done[0],
        b: done[1],
    }
}

/// One list of [`pipe_round_robin_refresh`]: `Ok(false)` if empty.
fn refresh_list(
    mem: &mut impl EngineMemory,
    calls: &mut impl PipeRrCalls,
    l: &crate::profiles::PipeRrLayout,
    pipe: u32,
    list: &crate::profiles::PipeRrList,
) -> Result<bool, &'static str> {
    let field = |off: u32| mem.read_pod::<u32>(pipe.wrapping_add(off));
    let (Some(head), Some(tail), Some(cursor)) = (
        field(list.head_offset),
        field(list.tail_offset),
        field(list.cursor_offset),
    ) else {
        return Err("pipe list header");
    };
    if head == tail {
        return Ok(false);
    }
    let deque = pipe.wrapping_add(list.deque_offset);
    let size = calls.call(list.size_va, deque, &[]);
    if size == 0 {
        // Non-empty by the header yet `size() == 0`: inconsistent, skip.
        return Err("pipe deque size");
    }
    let mut idx = cursor.wrapping_add(1);
    if idx >= size {
        idx = 0;
    }
    let pool = calls.call(list.at_va, deque, &[idx]);
    if pool == 0 || mem.read_pod::<u32>(pool) != Some(list.pool_vtable) {
        return Err("pipe pool vtable");
    }
    let route = pool.wrapping_add(l.route_offset);
    if mem.read_pod::<u32>(route) != Some(list.route_vtable) {
        return Err("pipe route vtable");
    }
    if !mem.write_pod::<u32>(pipe.wrapping_add(list.cursor_offset), idx) {
        return Err("pipe cursor write");
    }
    calls.call(l.refresh_va, pipe, &[pool]);
    calls.call(list.route_compute_va, route, &[l.route_budget]);
    Ok(true)
}

/// Lock-free sub-stepping counters (logged on kill switch / drain).
#[derive(Debug, Default)]
pub struct SpeedSubstepStats {
    calls: AtomicU64,
    substeps: AtomicU64,
    boosted_calls: AtomicU64,
    no_speed: AtomicU64,
    panics: AtomicU64,
    phase_splits: AtomicU64,
    extra_rr_runs: AtomicU64,
    rr_skipped: AtomicU64,
    rr_rejected: AtomicU64,
    max_dt_milli: AtomicU32,
}

/// Plain copy of [`SpeedSubstepStats`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SpeedSubstepSnapshot {
    /// `cTransportPipe::DtUpdate` calls seen by the stub while armed.
    pub calls: u64,
    /// Calls of the original (`Σ phase_steps`).
    pub substeps: u64,
    /// Calls above retail Cheetah (`target_mult > 1`).
    pub boosted_calls: u64,
    /// Armed calls whose live speed was unreadable (no / foreign `App`,
    /// paused): run once.
    pub no_speed: u64,
    /// Panics caught while planning / refreshing (the call then ran once,
    /// vanilla).
    pub panics: u64,
    /// Calls split into `phase_steps > 1` (`dt >= 0.95`).
    pub phase_splits: u64,
    /// Extra round-robin refreshes that ran.
    pub extra_rr_runs: u64,
    /// Extra refreshes skipped (no network / network version changed).
    pub rr_skipped: u64,
    /// Extra refreshes rejected by an identity check (fail closed).
    pub rr_rejected: u64,
    /// Largest armed `dt`, in milli-sim-seconds.
    pub max_dt_milli: u32,
}

impl SpeedSubstepStats {
    /// Zeroed counters.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            calls: AtomicU64::new(0),
            substeps: AtomicU64::new(0),
            boosted_calls: AtomicU64::new(0),
            no_speed: AtomicU64::new(0),
            panics: AtomicU64::new(0),
            phase_splits: AtomicU64::new(0),
            extra_rr_runs: AtomicU64::new(0),
            rr_skipped: AtomicU64::new(0),
            rr_rejected: AtomicU64::new(0),
            max_dt_milli: AtomicU32::new(0),
        }
    }

    /// Records one armed call planned as `plan` at `target_mult` with
    /// `dt`.
    pub fn record(&self, plan: &PipeStepPlan, target_mult: u32, dt: f32) {
        self.calls.fetch_add(1, Ordering::Relaxed);
        self.substeps
            .fetch_add(u64::from(plan.phase_steps.max(1)), Ordering::Relaxed);
        if target_mult > 1 {
            self.boosted_calls.fetch_add(1, Ordering::Relaxed);
        }
        if plan.phase_steps > 1 {
            self.phase_splits.fetch_add(1, Ordering::Relaxed);
        }
        if dt.is_finite() && dt > 0.0 {
            // Saturating `as`: absurd `dt` pins at `u32::MAX`.
            self.max_dt_milli
                .fetch_max((dt * 1000.0) as u32, Ordering::Relaxed);
        }
    }

    /// Records one extra round-robin refresh outcome.
    pub fn record_rr(&self, out: &RrOutcome) {
        let c = match out {
            RrOutcome::Refreshed { .. } => &self.extra_rr_runs,
            RrOutcome::NoNetwork | RrOutcome::VersionMismatch => &self.rr_skipped,
            RrOutcome::Rejected(_) => &self.rr_rejected,
        };
        c.fetch_add(1, Ordering::Relaxed);
    }

    /// Records an armed call without a readable live speed.
    pub fn record_no_speed(&self) {
        self.no_speed.fetch_add(1, Ordering::Relaxed);
    }

    /// Records a caught planning panic.
    pub fn record_panic(&self) {
        self.panics.fetch_add(1, Ordering::Relaxed);
    }

    /// Current values (each read independently).
    #[must_use]
    pub fn snapshot(&self) -> SpeedSubstepSnapshot {
        let l = |c: &AtomicU64| c.load(Ordering::Relaxed);
        SpeedSubstepSnapshot {
            calls: l(&self.calls),
            substeps: l(&self.substeps),
            boosted_calls: l(&self.boosted_calls),
            no_speed: l(&self.no_speed),
            panics: l(&self.panics),
            phase_splits: l(&self.phase_splits),
            extra_rr_runs: l(&self.extra_rr_runs),
            rr_skipped: l(&self.rr_skipped),
            rr_rejected: l(&self.rr_rejected),
            max_dt_milli: self.max_dt_milli.load(Ordering::Relaxed),
        }
    }

    /// Zeroes every counter.
    pub fn reset(&self) {
        for c in [
            &self.calls,
            &self.substeps,
            &self.boosted_calls,
            &self.no_speed,
            &self.panics,
            &self.phase_splits,
            &self.extra_rr_runs,
            &self.rr_skipped,
            &self.rr_rejected,
        ] {
            c.store(0, Ordering::Relaxed);
        }
        self.max_dt_milli.store(0, Ordering::Relaxed);
    }
}

/// Arm state, `App` speed fields and counters of the
/// `cTransportPipe::DtUpdate` sub-step stub.
#[derive(Debug, Default)]
pub struct SpeedSubstep {
    armed: AtomicBool,
    /// `f32` bits of the configured multiplier (sub-step cap).
    mult_bits: AtomicU32,
    /// `App*` singleton VA (`0` = unbound: never sub-steps).
    app_singleton_va: AtomicU32,
    /// Expected `App` vtable.
    app_vtable: AtomicU32,
    /// `App + this`: `u32` pause counter.
    app_pause_offset: AtomicU32,
    /// `App + this`: `f32` live sim speed.
    app_speed_offset: AtomicU32,
    /// Verified round-robin replay layout (unset: no extra refreshes).
    rr_layout: std::sync::OnceLock<crate::profiles::PipeRrLayout>,
    /// Counters.
    pub stats: SpeedSubstepStats,
}

impl SpeedSubstep {
    /// Disarmed, unbound, `1×`.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            armed: AtomicBool::new(false),
            mult_bits: AtomicU32::new(0x3f80_0000),
            app_singleton_va: AtomicU32::new(0),
            app_vtable: AtomicU32::new(0),
            app_pause_offset: AtomicU32::new(0),
            app_speed_offset: AtomicU32::new(0),
            rr_layout: std::sync::OnceLock::new(),
            stats: SpeedSubstepStats::new(),
        }
    }

    /// Binds the verified `App` speed fields the stub reads (call before
    /// [`Self::arm`]).
    pub fn bind_app(&self, layout: &SpeedModLayout) {
        self.app_vtable.store(layout.app_vtable, Ordering::Relaxed);
        self.app_pause_offset
            .store(layout.app_pause_offset, Ordering::Relaxed);
        self.app_speed_offset
            .store(layout.app_speed_offset, Ordering::Relaxed);
        self.app_singleton_va
            .store(layout.app_singleton_va, Ordering::Release);
        // First binding wins (one verified profile per process).
        let _ = self.rr_layout.set(layout.pipe_rr);
    }

    /// The bound round-robin replay layout (`None` before [`Self::bind_app`]).
    #[must_use]
    pub fn rr_layout(&self) -> Option<&crate::profiles::PipeRrLayout> {
        self.rr_layout.get()
    }

    /// Arms sub-stepping for `cfg` (call with the cell armed).
    pub fn arm(&self, cfg: &SpeedModConfig) {
        self.mult_bits.store(cfg.mult.to_bits(), Ordering::Release);
        self.armed.store(cfg.enabled(), Ordering::Release);
    }

    /// Disarms (kill switch, quiesce, drain): every call is one call.
    pub fn disarm(&self) {
        self.armed.store(false, Ordering::Release);
    }

    /// `true` while armed.
    #[must_use]
    pub fn is_armed(&self) -> bool {
        self.armed.load(Ordering::Acquire)
    }

    /// Configured multiplier.
    #[must_use]
    pub fn mult(&self) -> f32 {
        f32::from_bits(self.mult_bits.load(Ordering::Acquire))
    }

    /// The live `App + 0x184` speed, only when the bound singleton is
    /// non-null, its vtable matches and the game is unpaused (`None`
    /// otherwise: fail open to one call). Zero-alloc.
    pub fn live_speed(&self, mem: &impl EngineMemory) -> Option<f32> {
        let singleton = self.app_singleton_va.load(Ordering::Acquire);
        if singleton == 0 {
            return None;
        }
        let app = mem.read_pod::<u32>(singleton).filter(|a| *a != 0)?;
        if mem.read_pod::<u32>(app) != Some(self.app_vtable.load(Ordering::Relaxed)) {
            return None;
        }
        let paused =
            mem.read_pod::<u32>(app.wrapping_add(self.app_pause_offset.load(Ordering::Relaxed)))?;
        if paused != 0 {
            return None;
        }
        mem.read_pod::<f32>(app.wrapping_add(self.app_speed_offset.load(Ordering::Relaxed)))
    }

    /// The call's adaptive plan ([`adaptive_pipe_plan`] at the live
    /// speed's [`pipe_substep_count`]; `tripped` forces the single vanilla
    /// call; the live speed is read only while armed) and its counters.
    /// Disarmed / tripped calls are pure retail pass-through and never
    /// counted. Zero-alloc.
    pub fn plan(&self, mem: &impl EngineMemory, dt: f32, tripped: bool) -> PipeStepPlan {
        if !self.is_armed() || tripped {
            return PipeStepPlan::single(dt);
        }
        let target = match self.live_speed(mem) {
            Some(speed) => pipe_substep_count(dt, speed, true, self.mult()),
            None => {
                self.stats.record_no_speed();
                1
            }
        };
        let p = adaptive_pipe_plan(dt, target);
        self.stats.record(&p, target, dt);
        p
    }

    /// Runs up to `extra_rr` round-robin refreshes of `pipe` (stops at the
    /// first skip or rejection: the network is gone / changed or an
    /// identity check failed, so later ones would fail the same way) and
    /// counts each outcome. Returns the refreshes that ran. Zero-alloc.
    pub fn run_extra_rr(
        &self,
        mem: &mut impl EngineMemory,
        calls: &mut impl PipeRrCalls,
        pipe: u32,
        extra_rr: u32,
    ) -> u32 {
        let Some(l) = self.rr_layout() else {
            return 0;
        };
        let mut ran = 0;
        for _ in 0..extra_rr {
            let out = pipe_round_robin_refresh(mem, calls, l, pipe);
            self.stats.record_rr(&out);
            if !matches!(out, RrOutcome::Refreshed { .. }) {
                break;
            }
            ran += 1;
        }
        ran
    }
}

/// The process-wide sub-step state the live stub reads.
pub static SPEED_SUBSTEP: SpeedSubstep = SpeedSubstep::new();

/// What [`sync_live_cheetah_speed`] did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LiveSpeedOutcome {
    /// `[App singleton]` is null / unreadable (menu, loading): nothing done.
    NoApp,
    /// `App` vtable mismatch: nothing done (clicking Cheetah still applies).
    NotApp,
    /// Armed, but the game is paused: nothing done.
    Paused,
    /// Armed, but not in retail Cheetah (Turtle / Llama / other): nothing
    /// done.
    NotCheetah,
    /// Armed: retail Cheetah boosted to the target.
    Boosted,
    /// Disarmed: a boosted speed was put back to `2.0`.
    Restored,
    /// Already at the wanted speed.
    Unchanged,
    /// The speed write failed.
    WriteFailed,
}

/// Brings the live `App` sim speed in line with the mod state.
///
/// * `armed` (`target_speed = 2.0 · mult`): if the `App` is valid, unpaused
///   and in retail Cheetah (`[1.99, 2.01]`), writes `target_speed`;
/// * disarmed: if the `App` is valid and its speed is above `2.01`, writes
///   `2.0` (pause state irrelevant).
///
/// Soft identity check: a null singleton or a foreign vtable does nothing.
pub fn sync_live_cheetah_speed(
    mem: &mut impl EngineMemory,
    layout: &SpeedModLayout,
    target_speed: f32,
    armed: bool,
) -> LiveSpeedOutcome {
    let app = match mem.read_pod::<u32>(layout.app_singleton_va) {
        Some(a) if a != 0 => a,
        _ => return LiveSpeedOutcome::NoApp,
    };
    if mem.read_pod::<u32>(app) != Some(layout.app_vtable) {
        return LiveSpeedOutcome::NotApp;
    }
    let speed_va = app.wrapping_add(layout.app_speed_offset);
    let Some(cur) = mem.read_pod::<f32>(speed_va) else {
        return LiveSpeedOutcome::NoApp;
    };
    let upper = RETAIL_CHEETAH + CHEETAH_EPS;
    let (value, done) = if armed {
        let Some(paused) = mem.read_pod::<u32>(app.wrapping_add(layout.app_pause_offset)) else {
            return LiveSpeedOutcome::NoApp;
        };
        if paused != 0 {
            return LiveSpeedOutcome::Paused;
        }
        if (cur - target_speed).abs() <= CHEETAH_EPS {
            return LiveSpeedOutcome::Unchanged;
        }
        if !(RETAIL_CHEETAH - CHEETAH_EPS..=upper).contains(&cur) {
            return LiveSpeedOutcome::NotCheetah;
        }
        (target_speed, LiveSpeedOutcome::Boosted)
    } else if cur > upper {
        (RETAIL_CHEETAH, LiveSpeedOutcome::Restored)
    } else {
        return LiveSpeedOutcome::Unchanged;
    };
    if mem.write_pod::<f32>(speed_va, value) {
        done
    } else {
        LiveSpeedOutcome::WriteFailed
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hooks::{HookId, HookRegistry, read_abs_operand};
    use crate::memory::SparseMemory;
    use crate::profiles::{EA_APP_10_3_6_0, synthetic};

    const L: SpeedModLayout = SpeedModLayout::EA_10_3_6_0;
    const APP: u32 = 0x2000_0000;

    fn world(vtable: u32, paused: u32, speed: f32) -> SparseMemory {
        let mut m = SparseMemory::new();
        m.map(L.app_singleton_va, APP.to_le_bytes().to_vec());
        m.map_zeroed(APP, 0x200);
        m.poke(APP, vtable);
        m.poke(APP + 0x180, paused);
        m.poke(APP + 0x184, speed);
        m
    }

    fn speed(m: &SparseMemory) -> f32 {
        m.read_pod::<f32>(APP + 0x184).unwrap()
    }

    #[test]
    fn config_parses_and_validates() {
        assert_eq!(SpeedModConfig::default().mult, 1.0);
        assert!(!SpeedModConfig::default().enabled());
        for (s, m) in [("1", 1.0), (" 2 ", 2.0), ("4.0", 4.0), ("2.5", 2.5)] {
            assert_eq!(
                SpeedModConfig::parse(s),
                Some(SpeedModConfig { mult: m }),
                "{s}"
            );
        }
        for s in ["0.5", "4.01", "NaN", "inf", "-2", "", "x", "8"] {
            assert_eq!(SpeedModConfig::parse(s), None, "{s}");
        }
        let c = SpeedModConfig::new(4.0).unwrap();
        assert!(c.enabled());
        assert_eq!(c.cheetah_speed(), 8.0);
        assert_eq!(SpeedModConfig::new(2.0).unwrap().cheetah_speed(), 4.0);
    }

    /// §36.6 (B′): retail speeds never split; boosted Cheetah splits each
    /// pipe call into `k = live / 2.0` steps; bad input is one call.
    #[test]
    fn pipe_substep_count_covers_every_speed() {
        for dt in [0.004f32, 1.0 / 60.0 * 8.0, 0.128, 0.36, 1.0] {
            let at =
                |speed: f32, armed: bool, mult: f32| pipe_substep_count(dt, speed, armed, mult);
            // Turtle, Llama, retail Cheetah (and its noise window).
            for speed in [0.0, 0.25, 1.0, 2.0, 2.01, 2.05] {
                assert_eq!(at(speed, true, 4.0), 1, "speed {speed} dt {dt}");
            }
            // Super Cheetah: 2x / 2.5x / 3x / 4x.
            assert_eq!(at(4.0, true, 4.0), 2, "2x dt {dt}");
            assert_eq!(at(5.0, true, 4.0), 3, "2.5x dt {dt}");
            assert_eq!(at(6.0, true, 4.0), 3, "3x dt {dt}");
            assert_eq!(at(8.0, true, 4.0), 4, "4x dt {dt}");
            // Capped by the configured multiplier (and MAX_MULT).
            assert_eq!(at(8.0, true, 2.0), 2, "cap 2 dt {dt}");
            assert_eq!(at(8.0, true, 1.0), 1, "cap 1 dt {dt}");
            assert_eq!(at(16.0, true, 4.0), 4, "never above MAX_MULT");
            assert_eq!(at(16.0, true, 9.0), 4, "never above MAX_MULT");
            assert_eq!(at(8.0, true, f32::NAN), 1, "NaN cap");
            assert_eq!(at(8.0, true, f32::INFINITY), 1, "inf cap");
            // Disarmed: always one call.
            for speed in [0.25, 2.0, 4.0, 8.0] {
                assert_eq!(at(speed, false, 4.0), 1, "disarmed {speed}");
            }
            // Bad live speed: one call.
            for speed in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -8.0] {
                assert_eq!(at(speed, true, 4.0), 1, "speed {speed}");
            }
        }
        // f32 noise in the speed never adds a step.
        for (speed, k) in [(6.000_001f32, 3), (4.000_001, 2), (8.000_002, 4)] {
            assert_eq!(pipe_substep_count(0.1, speed, true, 4.0), k, "{speed}");
        }
        // Paused (dt 0) / NaN / inf / negative dt: one call.
        for dt in [
            0.0,
            -0.0,
            -0.064,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ] {
            assert_eq!(pipe_substep_count(dt, 8.0, true, 4.0), 1, "{dt}");
        }
    }

    /// §36.6 (B″): one call below `dt 0.95` (every phase crossing kept),
    /// `ceil(dt / 0.95)` (max 8) above it; the rest of `k` is cheap
    /// round-robin refreshes; retail / bad input is the vanilla call.
    #[test]
    fn adaptive_pipe_plan_covers_every_dt_and_multiple() {
        let plan = |dt: f32, k: u32| {
            let p = adaptive_pipe_plan(dt, k);
            (p.phase_steps, p.extra_rr)
        };
        // Retail (k <= 1): vanilla, bit-exact, whatever the dt.
        for dt in [0.004f32, 0.5, 0.95, 2.0, 50.0] {
            for k in [0, 1] {
                let p = adaptive_pipe_plan(dt, k);
                assert_eq!(p, PipeStepPlan::single(dt), "dt {dt} k {k}");
                assert_eq!(p.step_dt.to_bits(), dt.to_bits());
            }
        }
        // Bad dt: vanilla even when boosted.
        for dt in [
            0.0f32,
            -0.0,
            -0.1,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ] {
            let p = adaptive_pipe_plan(dt, 4);
            assert_eq!((p.phase_steps, p.extra_rr), (1, 0), "{dt}");
            assert_eq!(p.step_dt.to_bits(), dt.to_bits(), "{dt}");
        }
        // Fast frames (dt < 0.95): ONE call, bit-exact dt, k - 1 refreshes.
        for dt in [0.004f32, 0.064, 0.128, 0.5, 0.949] {
            for (k, rr) in [(2, 1), (3, 2), (4, 3)] {
                let p = adaptive_pipe_plan(dt, k);
                assert_eq!((p.phase_steps, p.extra_rr), (1, rr), "dt {dt} k {k}");
                assert_eq!(p.step_dt.to_bits(), dt.to_bits(), "dt {dt} k {k}");
            }
        }
        // Slow frames: split just enough to keep every crossing.
        assert_eq!(plan(0.95, 4), (1, 3), "ceil(0.95 / 0.95) = 1");
        assert_eq!(plan(1.0, 4), (2, 2));
        assert_eq!(plan(1.9, 4), (2, 2));
        assert_eq!(plan(1.91, 4), (3, 1));
        assert_eq!(plan(2.85, 4), (3, 1));
        assert_eq!(plan(3.0, 4), (4, 0));
        assert_eq!(plan(3.8, 4), (4, 0));
        assert_eq!(plan(3.81, 4), (5, 0), "phase steps may exceed k");
        assert_eq!(plan(7.6, 4), (8, 0));
        assert_eq!(plan(100.0, 4), (8, 0), "clamped to MAX_PHASE_STEPS");
        assert_eq!(plan(f32::MAX, 4), (8, 0));
        assert_eq!(plan(2.0, 2), (3, 0), "extra_rr saturates");
        for (dt, k) in [(1.0f32, 4u32), (2.0, 4), (5.0, 3), (100.0, 4)] {
            let p = adaptive_pipe_plan(dt, k);
            assert!(p.step_dt < PHASE_SPLIT_DT || p.phase_steps == MAX_PHASE_STEPS);
            let mut sum = 0.0f32;
            let mut n = 0;
            p.run(|d| {
                sum += d;
                n += 1;
            });
            assert_eq!(n, p.phase_steps);
            assert!((sum - dt).abs() <= dt * 1e-6, "dt {dt}: {sum}");
        }
    }

    /// The stub's plan reads `App + 0x184` itself (vtable, pause and
    /// binding checked) and fails open to one call.
    #[test]
    fn speed_substep_reads_the_live_speed_and_fails_open() {
        let s = SpeedSubstep::new();
        let mut m = world(L.app_vtable, 0, 8.0);
        let cfg = SpeedModConfig::new(4.0).unwrap();
        let single = |p: PipeStepPlan| (p.phase_steps, p.extra_rr) == (1, 0);
        assert!(!s.is_armed());
        assert!(single(s.plan(&m, 0.128, false)), "disarmed");
        s.arm(&cfg);
        assert!(s.is_armed());
        assert_eq!(s.mult(), 4.0);
        assert_eq!(s.live_speed(&m), None, "unbound");
        assert!(s.rr_layout().is_none(), "unbound");
        assert!(single(s.plan(&m, 0.128, false)), "unbound: one call");
        s.bind_app(&L);
        assert_eq!(s.rr_layout(), Some(&L.pipe_rr));
        assert_eq!(s.live_speed(&m), Some(8.0));
        let p = s.plan(&m, 0.128, false);
        assert_eq!(
            p,
            PipeStepPlan {
                phase_steps: 1,
                step_dt: 0.128,
                extra_rr: 3
            },
            "4x fast frame: one call + 3 refreshes"
        );
        assert!(single(s.plan(&m, 0.128, true)), "tripped");
        assert!(single(s.plan(&m, 0.0, false)), "dt 0");
        m.poke(APP + 0x184, 4.0f32);
        let p = s.plan(&m, 0.064, false);
        assert_eq!((p.phase_steps, p.extra_rr), (1, 1), "2x");
        for (speed, name) in [(2.0f32, "retail Cheetah"), (1.0, "Llama"), (0.25, "Turtle")] {
            m.poke(APP + 0x184, speed);
            assert!(single(s.plan(&m, 0.032, false)), "{name}");
        }
        m.poke(APP + 0x184, 8.0f32);
        let p = s.plan(&m, 2.0, false);
        assert_eq!((p.phase_steps, p.extra_rr), (3, 1), "4x slow frame");
        m.poke(APP + 0x180, 1u32);
        assert!(single(s.plan(&m, 0.128, false)), "paused");
        m.poke(APP + 0x180, 0u32);
        m.poke(APP, 0x00cf_9734u32);
        assert!(single(s.plan(&m, 0.128, false)), "foreign App");
        assert!(
            single(s.plan(&SparseMemory::new(), 0.128, false)),
            "unreadable"
        );
        m.poke(APP, L.app_vtable);
        s.disarm();
        assert!(single(s.plan(&m, 9.0, false)), "disarmed again");
        // `1x` config never arms.
        s.arm(&SpeedModConfig::default());
        assert!(!s.is_armed());
        assert_eq!(
            s.stats.snapshot(),
            SpeedSubstepSnapshot {
                // Disarmed (x2) and tripped calls are not counted.
                calls: 11,
                substeps: 10 + 3,
                boosted_calls: 3,
                no_speed: 4,
                panics: 0,
                phase_splits: 1,
                extra_rr_runs: 0,
                rr_skipped: 0,
                rr_rejected: 0,
                max_dt_milli: 2000,
            }
        );
        s.stats.record_panic();
        assert_eq!(s.stats.snapshot().panics, 1);
        s.stats.reset();
        assert_eq!(s.stats.snapshot(), SpeedSubstepSnapshot::default());
        assert!(!SPEED_SUBSTEP.is_armed(), "global starts disarmed");
    }

    const RR: crate::profiles::PipeRrLayout = crate::profiles::PipeRrLayout::EA_10_3_6_0;
    const PIPE: u32 = 0x3000_0000;
    const NET: u32 = 0x3100_0000;
    const POOLS_A: u32 = 0x3200_0000;
    const POOLS_B: u32 = 0x3300_0000;

    /// A pipe with 3 `cPool`s (cursor 2: next wraps to 0) and 4
    /// `cDirectionPool`s (cursor 1: next is 2), network version 7.
    fn rr_world() -> SparseMemory {
        let mut m = SparseMemory::new();
        m.map_zeroed(PIPE, 0x200);
        m.poke(PIPE, RR.pipe_vtable);
        m.poke(PIPE + 0x50, NET);
        m.poke(PIPE + 0x120, 7u32);
        m.map_zeroed(NET, 0x200);
        m.poke(NET + 0x12c, 7u32);
        m.poke(PIPE + 0x6c, 0x10u32);
        m.poke(PIPE + 0x7c, 0x20u32);
        m.poke(PIPE + 0x90, 2u32);
        m.poke(PIPE + 0x9c, 0x10u32);
        m.poke(PIPE + 0xac, 0x30u32);
        m.poke(PIPE + 0xc0, 1u32);
        for (base, n, list) in [(POOLS_A, 3, RR.a), (POOLS_B, 4, RR.b)] {
            for i in 0..n {
                let p = base + i * 0x1000;
                m.map_zeroed(p, 0x200);
                m.poke(p, list.pool_vtable);
                m.poke(p + 0x160, list.route_vtable);
            }
        }
        m
    }

    /// Emulates the deques (`size` 3 / 4, `operator[]` → pool `idx`) and
    /// logs every game call.
    #[derive(Default)]
    struct FakeCalls {
        log: Vec<(u32, u32, Vec<u32>)>,
    }

    impl PipeRrCalls for FakeCalls {
        fn call(&mut self, f: u32, this: u32, args: &[u32]) -> u32 {
            self.log.push((f, this, args.to_vec()));
            match f {
                f if f == RR.a.size_va => 3,
                f if f == RR.b.size_va => 4,
                f if f == RR.a.at_va => POOLS_A + args[0] * 0x1000,
                f if f == RR.b.at_va => POOLS_B + args[0] * 0x1000,
                _ => 0,
            }
        }
    }

    /// The replay advances both cursors (wrapping at `size()`), then calls
    /// `refresh(pipe, pool)` and `route vt[2](100)` per list, in vanilla
    /// order.
    #[test]
    fn round_robin_refresh_replays_both_lists_in_vanilla_order() {
        let mut m = rr_world();
        let mut c = FakeCalls::default();
        let out = pipe_round_robin_refresh(&mut m, &mut c, &RR, PIPE);
        assert_eq!(out, RrOutcome::Refreshed { a: true, b: true });
        assert_eq!(m.read_pod::<u32>(PIPE + 0x90), Some(0), "A wraps 3 -> 0");
        assert_eq!(m.read_pod::<u32>(PIPE + 0xc0), Some(2), "B 1 -> 2");
        let pa = POOLS_A;
        let pb = POOLS_B + 2 * 0x1000;
        assert_eq!(
            c.log,
            vec![
                (0x0075_9e10, PIPE + 0x64, vec![]),
                (0x0075_9e60, PIPE + 0x64, vec![0]),
                (0x0075_9db0, PIPE, vec![pa]),
                (0x00c2_c370, pa + 0x160, vec![100]),
                (0x0075_9eb0, PIPE + 0x94, vec![]),
                (0x0075_9f00, PIPE + 0x94, vec![2]),
                (0x0075_9db0, PIPE, vec![pb]),
                (0x0089_f480, pb + 0x160, vec![100]),
            ]
        );
        // Next run: A 0 -> 1, B 2 -> 3.
        pipe_round_robin_refresh(&mut m, &mut c, &RR, PIPE);
        assert_eq!(m.read_pod::<u32>(PIPE + 0x90), Some(1));
        assert_eq!(m.read_pod::<u32>(PIPE + 0xc0), Some(3));
        // An empty list (head == tail) is skipped without any call.
        let mut m = rr_world();
        m.poke(PIPE + 0x7c, 0x10u32);
        let mut c = FakeCalls::default();
        let out = pipe_round_robin_refresh(&mut m, &mut c, &RR, PIPE);
        assert_eq!(out, RrOutcome::Refreshed { a: false, b: true });
        assert_eq!(m.read_pod::<u32>(PIPE + 0x90), Some(2), "A untouched");
        assert_eq!(c.log.len(), 4);
        assert!(c.log.iter().all(|(f, ..)| *f != RR.a.size_va));
    }

    /// No network / network version changed: skipped, no call, no write.
    #[test]
    fn round_robin_refresh_skips_without_a_current_network() {
        let mut m = rr_world();
        m.poke(PIPE + 0x50, 0u32);
        let mut c = FakeCalls::default();
        assert_eq!(
            pipe_round_robin_refresh(&mut m, &mut c, &RR, PIPE),
            RrOutcome::NoNetwork
        );
        let mut m = rr_world();
        m.poke(NET + 0x12c, 8u32);
        assert_eq!(
            pipe_round_robin_refresh(&mut m, &mut c, &RR, PIPE),
            RrOutcome::VersionMismatch
        );
        assert!(c.log.is_empty());
        assert_eq!(m.read_pod::<u32>(PIPE + 0x90), Some(2));
        assert_eq!(m.read_pod::<u32>(PIPE + 0xc0), Some(1));
        // Unreadable network: rejected.
        let mut m = rr_world();
        m.poke(PIPE + 0x50, 0x0bad_0000u32);
        assert_eq!(
            pipe_round_robin_refresh(&mut m, &mut c, &RR, PIPE),
            RrOutcome::Rejected("network version")
        );
        assert!(c.log.is_empty());
    }

    /// Any identity mismatch fails closed: no cursor write, no refresh /
    /// route call (only the read-only `size` / `operator[]` before it).
    #[test]
    fn round_robin_refresh_fails_closed_on_vtable_mismatch() {
        type Poke = fn(&mut SparseMemory);
        let cases: [(&str, Poke, &str, usize); 5] = [
            (
                "foreign pipe",
                |m| m.poke(PIPE, 0x00d2_7328u32),
                "pipe vtable",
                0,
            ),
            (
                "cPool vtable",
                |m| m.poke(POOLS_A, 0x00d2_72ecu32),
                "pipe pool vtable",
                2,
            ),
            (
                "cPool route vtable",
                |m| m.poke(POOLS_A + 0x160, 0x00d2_6b3cu32),
                "pipe route vtable",
                2,
            ),
            (
                "cDirectionPool vtable",
                |m| m.poke(POOLS_B + 0x2000, 0x00d2_72c0u32),
                "pipe pool vtable",
                6,
            ),
            (
                "cVehiclePathPool route vtable",
                |m| m.poke(POOLS_B + 0x2160, 0x00d2_5044u32),
                "pipe route vtable",
                6,
            ),
        ];
        for (name, poke, why, n_calls) in cases {
            let mut m = rr_world();
            poke(&mut m);
            let mut c = FakeCalls::default();
            assert_eq!(
                pipe_round_robin_refresh(&mut m, &mut c, &RR, PIPE),
                RrOutcome::Rejected(why),
                "{name}"
            );
            assert_eq!(c.log.len(), n_calls, "{name}: {:?}", c.log);
            // Only a B rejection follows A's full refresh (one refresh call).
            let refreshes = c.log.iter().filter(|(f, ..)| *f == RR.refresh_va).count();
            assert_eq!(refreshes, usize::from(n_calls == 6), "{name}");
            let cursor_b = m.read_pod::<u32>(PIPE + 0xc0);
            assert_eq!(cursor_b, Some(1), "{name}: B cursor untouched");
            if n_calls < 6 {
                assert_eq!(m.read_pod::<u32>(PIPE + 0x90), Some(2), "{name}");
            }
        }
        // A pool lookup returning null, or size() 0 on a non-empty header.
        struct Null;
        impl PipeRrCalls for Null {
            fn call(&mut self, f: u32, _: u32, _: &[u32]) -> u32 {
                u32::from(f == RR.a.size_va) * 3
            }
        }
        let mut m = rr_world();
        assert_eq!(
            pipe_round_robin_refresh(&mut m, &mut Null, &RR, PIPE),
            RrOutcome::Rejected("pipe pool vtable")
        );
        struct Empty;
        impl PipeRrCalls for Empty {
            fn call(&mut self, _: u32, _: u32, _: &[u32]) -> u32 {
                0
            }
        }
        assert_eq!(
            pipe_round_robin_refresh(&mut m, &mut Empty, &RR, PIPE),
            RrOutcome::Rejected("pipe deque size")
        );
        assert_eq!(m.read_pod::<u32>(PIPE + 0x90), Some(2));
        // Read-only pipe: the cursor write fails before any refresh call.
        let mut ro = SparseMemory::new();
        let mut bytes = vec![0u8; 0x200];
        let src = rr_world();
        assert!(src.read_bytes(PIPE, &mut bytes));
        ro.map_readonly(PIPE, bytes);
        let mut net = vec![0u8; 0x200];
        assert!(src.read_bytes(NET, &mut net));
        ro.map(NET, net);
        for (base, n) in [(POOLS_A, 3u32), (POOLS_B, 4)] {
            for i in 0..n {
                let mut b = vec![0u8; 0x200];
                assert!(src.read_bytes(base + i * 0x1000, &mut b));
                ro.map(base + i * 0x1000, b);
            }
        }
        let mut c = FakeCalls::default();
        assert_eq!(
            pipe_round_robin_refresh(&mut ro, &mut c, &RR, PIPE),
            RrOutcome::Rejected("pipe cursor write")
        );
        assert!(c.log.iter().all(|(f, ..)| *f != RR.refresh_va));
    }

    /// `run_extra_rr` runs up to `extra_rr` refreshes, stops at the first
    /// skip / rejection and counts every outcome.
    #[test]
    fn run_extra_rr_counts_and_stops_at_the_first_failure() {
        let s = SpeedSubstep::new();
        let mut m = rr_world();
        let mut c = FakeCalls::default();
        assert_eq!(s.run_extra_rr(&mut m, &mut c, PIPE, 3), 0, "unbound");
        assert!(c.log.is_empty());
        s.bind_app(&L);
        assert_eq!(s.run_extra_rr(&mut m, &mut c, PIPE, 3), 3);
        assert_eq!(c.log.len(), 3 * 8);
        // A cursor: 2 -> 0 -> 1 -> 2; B: 1 -> 2 -> 3 -> 0.
        assert_eq!(m.read_pod::<u32>(PIPE + 0x90), Some(2));
        assert_eq!(m.read_pod::<u32>(PIPE + 0xc0), Some(0));
        assert_eq!(s.run_extra_rr(&mut m, &mut c, PIPE, 0), 0);
        m.poke(NET + 0x12c, 9u32);
        assert_eq!(s.run_extra_rr(&mut m, &mut c, PIPE, 3), 0);
        m.poke(NET + 0x12c, 7u32);
        m.poke(POOLS_A, 0u32);
        // A's next pool (idx 0) is foreign: rejected at once.
        assert_eq!(s.run_extra_rr(&mut m, &mut c, PIPE, 3), 0);
        let st = s.stats.snapshot();
        assert_eq!((st.extra_rr_runs, st.rr_skipped, st.rr_rejected), (3, 1, 1));
    }

    #[test]
    fn cap_cell_arms_and_resets() {
        let cap = SpeedCap::new();
        assert_eq!(cap.get(), 2.0);
        cap.arm(&SpeedModConfig::new(4.0).unwrap());
        assert_eq!(cap.get(), 8.0);
        cap.reset();
        assert_eq!(cap.get(), 2.0);
        assert!(cap.va().is_multiple_of(4));
        assert_eq!(SPEED_CAP_F32.get(), 2.0, "global starts retail");
    }

    #[test]
    fn live_speed_boosts_only_unpaused_retail_cheetah() {
        let mut m = world(L.app_vtable, 0, 2.0);
        assert_eq!(
            sync_live_cheetah_speed(&mut m, &L, 8.0, true),
            LiveSpeedOutcome::Boosted
        );
        assert_eq!(speed(&m), 8.0);
        assert_eq!(
            sync_live_cheetah_speed(&mut m, &L, 8.0, true),
            LiveSpeedOutcome::Unchanged
        );
        // Within the [1.99, 2.01] window.
        let mut m = world(L.app_vtable, 0, 2.009);
        assert_eq!(
            sync_live_cheetah_speed(&mut m, &L, 4.0, true),
            LiveSpeedOutcome::Boosted
        );
        assert_eq!(speed(&m), 4.0);
        // Paused, Turtle, Llama: untouched.
        for (paused, s, want) in [
            (1, 2.0, LiveSpeedOutcome::Paused),
            (3, 2.0, LiveSpeedOutcome::Paused),
            (0, 0.25, LiveSpeedOutcome::NotCheetah),
            (0, 1.0, LiveSpeedOutcome::NotCheetah),
            (0, 1.98, LiveSpeedOutcome::NotCheetah),
        ] {
            let mut m = world(L.app_vtable, paused, s);
            assert_eq!(sync_live_cheetah_speed(&mut m, &L, 8.0, true), want);
            assert_eq!(speed(&m), s, "{want:?}");
        }
        // Soft identity: wrong vtable / null singleton.
        let mut m = world(0x00cf_9734, 0, 2.0);
        assert_eq!(
            sync_live_cheetah_speed(&mut m, &L, 8.0, true),
            LiveSpeedOutcome::NotApp
        );
        assert_eq!(speed(&m), 2.0);
        let mut m = world(L.app_vtable, 0, 2.0);
        m.poke(L.app_singleton_va, 0u32);
        assert_eq!(
            sync_live_cheetah_speed(&mut m, &L, 8.0, true),
            LiveSpeedOutcome::NoApp
        );
        assert_eq!(
            sync_live_cheetah_speed(&mut SparseMemory::new(), &L, 8.0, true),
            LiveSpeedOutcome::NoApp
        );
        // Read-only App: write failure reported.
        let mut m = SparseMemory::new();
        m.map(L.app_singleton_va, APP.to_le_bytes().to_vec());
        let mut obj = vec![0u8; 0x200];
        obj[..4].copy_from_slice(&L.app_vtable.to_le_bytes());
        obj[0x184..0x188].copy_from_slice(&2.0f32.to_le_bytes());
        m.map_readonly(APP, obj);
        assert_eq!(
            sync_live_cheetah_speed(&mut m, &L, 8.0, true),
            LiveSpeedOutcome::WriteFailed
        );
    }

    #[test]
    fn disarm_restores_retail_cheetah_even_when_paused() {
        for paused in [0, 1] {
            let mut m = world(L.app_vtable, paused, 8.0);
            assert_eq!(
                sync_live_cheetah_speed(&mut m, &L, 8.0, false),
                LiveSpeedOutcome::Restored
            );
            assert_eq!(speed(&m), 2.0);
            assert_eq!(
                sync_live_cheetah_speed(&mut m, &L, 8.0, false),
                LiveSpeedOutcome::Unchanged
            );
        }
        for s in [0.25, 1.0, 2.0, 2.01] {
            let mut m = world(L.app_vtable, 0, s);
            assert_eq!(
                sync_live_cheetah_speed(&mut m, &L, 8.0, false),
                LiveSpeedOutcome::Unchanged
            );
            assert_eq!(speed(&m), s);
        }
        let mut m = world(0, 0, 8.0);
        assert_eq!(
            sync_live_cheetah_speed(&mut m, &L, 8.0, false),
            LiveSpeedOutcome::NotApp
        );
        assert_eq!(speed(&m), 8.0, "foreign object never written");
    }

    /// Full offline cycle on the synthetic image: both operands → the cell,
    /// arm, live boost, kill-switch style reset (cell first), restore.
    #[test]
    fn operand_redirect_arm_trip_and_restore_cycle() {
        let mut m = synthetic::image_for(&EA_APP_10_3_6_0);
        synthetic::map_speed_mod(&mut m, &EA_APP_10_3_6_0);
        let l = crate::profiles::resolve_speed_mod(&EA_APP_10_3_6_0, &m).unwrap();
        m.map(l.app_singleton_va, APP.to_le_bytes().to_vec());
        m.map_zeroed(APP, 0x200);
        m.poke(APP, l.app_vtable);
        m.poke(APP + 0x184, 2.0f32);

        let cap = SpeedCap::new();
        const CELL: u32 = 0x1003_0040; // stand-in for `cap.va()` on i686
        let reg = HookRegistry::new();
        let cfg = SpeedModConfig::new(4.0).unwrap();
        for (id, insn, prefix) in [
            (
                HookId::SpeedClampOperand,
                l.clamp_insn_va,
                [0xf3, 0x0f, 0x10, 0x05],
            ),
            (
                HookId::SpeedCheetahOperand,
                l.cheetah_insn_va,
                [0xf3, 0x0f, 0x10, 0x0d],
            ),
        ] {
            reg.install_abs_operand(&mut m, id, insn, &prefix, l.two_f32_va, CELL)
                .unwrap();
            assert_eq!(read_abs_operand(&m, insn), Some(CELL));
        }
        cap.arm(&cfg);
        assert_eq!(cap.get(), 8.0);
        assert_eq!(
            sync_live_cheetah_speed(&mut m, &l, cap.get(), true),
            LiveSpeedOutcome::Boosted
        );
        assert_eq!(speed(&m), 8.0);
        // Trip: the cell goes back first, then the live speed.
        cap.reset();
        assert_eq!(cap.get(), 2.0);
        assert_eq!(
            sync_live_cheetah_speed(&mut m, &l, cfg.cheetah_speed(), false),
            LiveSpeedOutcome::Restored
        );
        assert_eq!(speed(&m), 2.0);
        // Drain: exact retail bytes back.
        let r = reg.uninstall_all(&mut m);
        assert_eq!((r.restored, r.abandoned), (2, 0));
        assert_eq!(
            crate::profiles::resolve_speed_mod(&EA_APP_10_3_6_0, &m),
            Ok(l)
        );
        assert_eq!(
            m.read_pod::<f32>(l.two_f32_va),
            Some(2.0),
            ".rdata untouched"
        );
    }
}
