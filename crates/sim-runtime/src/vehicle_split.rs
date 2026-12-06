//! Vehicle update split (§36.11): the whole cartraffic `DtUpdate` run `k`
//! times per frame with `dt / k`, for the Llama vs Cheetah bracket test.
//!
//! **Why.** §36.10 split only the car sub-step and recovered about half of
//! the Llama vs Cheetah difference. This mode repeats everything the
//! vehicle update does once per call (the pending-spawn drain, the
//! road-pool route service `0x83b630`, slot 63 and the car sub-steps in
//! slot 37, slot 39), which is what the engine itself does at `k` times
//! the frame rate. If that matches Llama, the rest of the difference is
//! inside the vehicle update but outside the car sub-step; if it only
//! matches the car step split, it is outside the vehicle update.
//!
//! **Where.** On the existing vehicle `DtUpdate` hook
//! (`HookId::VehicleDtUpdate`, vtable slot 8 `0xd26ba4` -> `0x83e5a0`,
//! `void __thiscall(this, f32 dt)`). No new hook and no new anchors.
//!
//! **Split.** For the cartraffic instance only (handler ID at
//! `this + 0x30` and the `cTransportVehicle` vtable at `[this]`, both read
//! through the fail-closed reader), the hook calls the original `k` times:
//! `k - 1` pieces of `dt / k` and a last piece of the remainder, so the
//! pieces add back to `dt`. Our post-tick work still runs once per frame,
//! after the last call.
//!
//! **Pass-through.** Every other case calls the original once with the
//! bit-exact `dt`: another vehicle instance, `dt` not finite or `<= 0`, a
//! piece at or below the engine floor `2^-16`, the kill switch, a disarmed
//! feature, a failed read, a bypassed gate or a planning panic.
//!
//! Everything here is portable and allocation-free; the x86 hook in
//! `runtime` only supplies the game call ([`VehicleUpdateCalls`]).

use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

use crate::car_step::{CarStepConfig, ENGINE_MIN_STEP, Pieces, add64};
use crate::memory::{EngineMemory, EngineMemoryExt};

/// Environment variable: run the cartraffic `DtUpdate` `k` times per frame
/// (integer `1..=4`; `1` or unset = off).
pub const VEHICLE_UPDATE_SPLIT_ENV: &str = "SC13_VEHICLE_UPDATE_SPLIT";
/// Largest [`VEHICLE_UPDATE_SPLIT_ENV`] value.
pub const MAX_VEHICLE_SPLIT: u32 = 4;

/// Vehicle update split settings (`k == None`: off, the hook behaves
/// exactly as without this module).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VehicleSplitConfig {
    /// Calls per cartraffic frame (`2..=MAX_VEHICLE_SPLIT`).
    pub k: Option<u32>,
}

/// An invalid or contradictory [`VEHICLE_UPDATE_SPLIT_ENV`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VehicleSplitEnvError {
    /// Not an integer in `[1, 4]`.
    Bad(String),
    /// Set together with a car step split of 2 or more, with
    /// `SC13_CAR_STEP_MAX` or with `SC13_CAR_STEP_EXTRA`: one experiment at
    /// a time.
    WithCarStepSplit {
        /// The vehicle update split.
        k: u32,
        /// The car step settings, as logged.
        car_step: String,
    },
}

impl core::fmt::Display for VehicleSplitEnvError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Bad(v) => write!(
                f,
                "{VEHICLE_UPDATE_SPLIT_ENV}={v:?}: expected an integer in [1, {MAX_VEHICLE_SPLIT}]"
            ),
            Self::WithCarStepSplit { k, car_step } => write!(
                f,
                "{VEHICLE_UPDATE_SPLIT_ENV}={k} with car step {car_step}: one experiment at a time (allowed with {}=1 only)",
                crate::car_step::CAR_STEP_SPLIT_ENV
            ),
        }
    }
}

impl VehicleSplitConfig {
    /// `true` if the split is wanted.
    #[must_use]
    pub fn requested(&self) -> bool {
        self.k.is_some()
    }

    /// Reads [`VEHICLE_UPDATE_SPLIT_ENV`] (`get` = variable lookup) and
    /// checks it against the already parsed car step settings.
    ///
    /// # Errors
    /// A value outside `[1, 4]`, or a split with a car step that splits.
    pub fn from_env(
        get: impl Fn(&str) -> Option<String>,
        car_step: &CarStepConfig,
    ) -> Result<Self, VehicleSplitEnvError> {
        let Some(v) = get(VEHICLE_UPDATE_SPLIT_ENV) else {
            return Ok(Self::default());
        };
        let k = v
            .trim()
            .parse::<u32>()
            .ok()
            .filter(|k| (1..=MAX_VEHICLE_SPLIT).contains(k))
            .ok_or(VehicleSplitEnvError::Bad(v))?;
        if k == 1 {
            return Ok(Self::default());
        }
        if car_step.splits() {
            return Err(VehicleSplitEnvError::WithCarStepSplit {
                k,
                car_step: car_step.to_string(),
            });
        }
        Ok(Self { k: Some(k) })
    }
}

/// Why a call ran the original once.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum SplitPass {
    /// Another vehicle instance (drone, boat): never touched.
    NotCar = 0,
    /// `dt` is NaN or infinite.
    NonFinite = 1,
    /// `dt <= 0`.
    NonPositive = 2,
    /// A piece would be at or below the engine floor `2^-16`.
    BelowFloor = 3,
    /// The kill switch is tripped.
    Tripped = 4,
    /// The feature is disarmed (quiesce, drain, unbound, no `k`).
    Disarmed = 5,
    /// A read of `this` failed or its vtable is foreign.
    CheckFailed = 6,
    /// The gate skipped planning (poisoned).
    Gate = 7,
    /// Planning panicked.
    Panic = 8,
}

/// Number of [`SplitPass`] reasons.
pub const SPLIT_PASS_REASONS: usize = 9;

impl SplitPass {
    /// All reasons, by index.
    pub const ALL: [Self; SPLIT_PASS_REASONS] = [
        Self::NotCar,
        Self::NonFinite,
        Self::NonPositive,
        Self::BelowFloor,
        Self::Tripped,
        Self::Disarmed,
        Self::CheckFailed,
        Self::Gate,
        Self::Panic,
    ];

    /// Short log name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::NotCar => "not_car",
            Self::NonFinite => "non_finite",
            Self::NonPositive => "non_positive",
            Self::BelowFloor => "below_floor",
            Self::Tripped => "tripped",
            Self::Disarmed => "disarmed",
            Self::CheckFailed => "check_failed",
            Self::Gate => "gate",
            Self::Panic => "panic",
        }
    }
}

/// The `k` pieces of one frame of `dt`: `k - 1` of `dt / k`, then the
/// remainder. Pure, portable, allocation-free.
///
/// # Errors
/// The [`SplitPass`] when the frame must run the original once.
pub fn update_pieces(dt: f32, k: u32) -> Result<Pieces, SplitPass> {
    if !dt.is_finite() {
        return Err(SplitPass::NonFinite);
    }
    if dt <= 0.0 {
        return Err(SplitPass::NonPositive);
    }
    if !(2..=MAX_VEHICLE_SPLIT).contains(&k) {
        return Err(SplitPass::Disarmed);
    }
    let dt64 = f64::from(dt);
    let step = (dt64 / f64::from(k)) as f32;
    let last = (dt64 - f64::from(step) * f64::from(k - 1)) as f32;
    if !step.is_finite() || !last.is_finite() {
        return Err(SplitPass::NonFinite);
    }
    if step <= ENGINE_MIN_STEP || last <= ENGINE_MIN_STEP {
        return Err(SplitPass::BelowFloor);
    }
    Ok(Pieces { k, step, last })
}

/// What the vehicle `DtUpdate` hook does with one call.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SplitKind {
    /// The original once, bit-exact `dt`.
    Pass(SplitPass),
    /// The original `k` times with the pieces.
    Split(Pieces),
}

/// One planned `DtUpdate` call.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VehicleSplitPlan {
    /// `true` if `this` is the cartraffic instance (counted as a frame).
    pub car: bool,
    /// The action.
    pub kind: SplitKind,
}

impl VehicleSplitPlan {
    /// A pass-through.
    #[must_use]
    pub const fn pass(car: bool, reason: SplitPass) -> Self {
        Self {
            car,
            kind: SplitKind::Pass(reason),
        }
    }

    /// Original `DtUpdate` calls this plan makes.
    #[must_use]
    pub const fn calls(&self) -> u32 {
        match self.kind {
            SplitKind::Pass(_) => 1,
            SplitKind::Split(p) => p.k,
        }
    }

    /// Runs the plan: the original once with `dt`, or `k` times with the
    /// pieces (`k - 1` of `step`, then `last`).
    ///
    /// Never inlined: the vehicle `DtUpdate` hook and the x86 round-trip
    /// test then execute the same machine code for a given
    /// [`VehicleUpdateCalls`] type.
    #[inline(never)]
    pub fn run(&self, dt: f32, calls: &mut impl VehicleUpdateCalls) {
        match self.kind {
            SplitKind::Pass(_) => calls.update(dt),
            SplitKind::Split(p) => {
                for _ in 1..p.k {
                    calls.update(p.step);
                }
                calls.update(p.last);
            }
        }
    }
}

/// The game call of the vehicle `DtUpdate` hook (live: `runtime::x86`).
pub trait VehicleUpdateCalls {
    /// The original `0x83e5a0(this, dt)`.
    fn update(&mut self, dt: f32);
}

/// Lock-free vehicle split counters (atomics only).
#[derive(Debug)]
pub struct VehicleSplitStats {
    car_frames: AtomicU64,
    other_calls: AtomicU64,
    split_frames: AtomicU64,
    car_updates: AtomicU64,
    pass: [AtomicU64; SPLIT_PASS_REASONS],
    panics: AtomicU64,
    max_k: AtomicU32,
}

impl Default for VehicleSplitStats {
    fn default() -> Self {
        Self::new()
    }
}

/// Plain copy of [`VehicleSplitStats`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VehicleSplitSnapshot {
    /// Hook calls of the cartraffic instance (= its frames).
    pub car_frames: u64,
    /// Hook calls of other instances (passed through).
    pub other_calls: u64,
    /// Cartraffic frames run split.
    pub split_frames: u64,
    /// Original `DtUpdate` calls made for cartraffic (`k` per split frame,
    /// 1 per pass-through frame).
    pub car_updates: u64,
    /// Pass-throughs by [`SplitPass`] index (all instances).
    pub pass: [u64; SPLIT_PASS_REASONS],
    /// Planning panics.
    pub panics: u64,
    /// Largest `k` run.
    pub max_k: u32,
}

impl VehicleSplitSnapshot {
    /// All pass-throughs.
    #[must_use]
    pub fn pass_total(&self) -> u64 {
        self.pass.iter().sum()
    }

    /// The frame / call counters for the hourly window.
    #[must_use]
    pub const fn update_calls(&self) -> UpdateCalls {
        UpdateCalls {
            frames: self.car_frames,
            calls: self.car_updates,
        }
    }
}

/// Cartraffic frames and original `DtUpdate` calls (whole-run counters,
/// or a window's delta).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UpdateCalls {
    /// Cartraffic frames counted by the split.
    pub frames: u64,
    /// Original `DtUpdate` calls made for them.
    pub calls: u64,
}

impl UpdateCalls {
    /// Delta since `base` (saturating).
    #[must_use]
    pub const fn since(&self, base: &Self) -> Self {
        Self {
            frames: self.frames.saturating_sub(base.frames),
            calls: self.calls.saturating_sub(base.calls),
        }
    }

    /// Original calls per frame; `1` when no frame was counted (the split
    /// is off, so every frame is one call).
    #[must_use]
    pub fn per_frame(&self) -> f64 {
        if self.frames == 0 {
            1.0
        } else {
            self.calls as f64 / self.frames as f64
        }
    }
}

impl VehicleSplitStats {
    /// Zeroed counters.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            car_frames: AtomicU64::new(0),
            other_calls: AtomicU64::new(0),
            split_frames: AtomicU64::new(0),
            car_updates: AtomicU64::new(0),
            pass: [const { AtomicU64::new(0) }; SPLIT_PASS_REASONS],
            panics: AtomicU64::new(0),
            max_k: AtomicU32::new(0),
        }
    }

    /// Records one hook call run as `plan`. Never panics, never allocates.
    ///
    /// Never inlined, and every 64-bit add goes through [`add64`]: see
    /// [`crate::car_step::CarStepStats::record`] for the i686 code
    /// generation problem this avoids.
    #[inline(never)]
    pub fn record(&self, plan: &VehicleSplitPlan) {
        let add = add64;
        if let SplitKind::Pass(r) = plan.kind
            && let Some(c) = self.pass.get(r as usize)
        {
            add(c, 1);
        }
        if !plan.car {
            add(&self.other_calls, 1);
            return;
        }
        add(&self.car_frames, 1);
        if let SplitKind::Split(p) = plan.kind {
            add(&self.split_frames, 1);
            self.max_k.fetch_max(p.k, Ordering::Relaxed);
        }
        add(&self.car_updates, u64::from(plan.calls()));
    }

    /// Records a caught planning panic.
    pub fn record_panic(&self) {
        add64(&self.panics, 1);
    }

    /// Current values (each read independently).
    #[must_use]
    pub fn snapshot(&self) -> VehicleSplitSnapshot {
        let l = |c: &AtomicU64| c.load(Ordering::Relaxed);
        let mut pass = [0u64; SPLIT_PASS_REASONS];
        for (d, c) in pass.iter_mut().zip(&self.pass) {
            *d = l(c);
        }
        VehicleSplitSnapshot {
            car_frames: l(&self.car_frames),
            other_calls: l(&self.other_calls),
            split_frames: l(&self.split_frames),
            car_updates: l(&self.car_updates),
            pass,
            panics: l(&self.panics),
            max_k: self.max_k.load(Ordering::Relaxed),
        }
    }

    /// Zeroes every counter.
    pub fn reset(&self) {
        for c in [
            &self.car_frames,
            &self.other_calls,
            &self.split_frames,
            &self.car_updates,
            &self.panics,
        ] {
            c.store(0, Ordering::Relaxed);
        }
        for c in &self.pass {
            c.store(0, Ordering::Relaxed);
        }
        self.max_k.store(0, Ordering::Relaxed);
    }
}

/// Arm state, `k`, the cartraffic identity and the counters of the split.
#[derive(Debug)]
pub struct VehicleSplit {
    armed: AtomicBool,
    k: AtomicU32,
    vehicle_vtable: AtomicU32,
    handler_offset: AtomicU32,
    car_handler: AtomicU32,
    /// Counters.
    pub stats: VehicleSplitStats,
}

impl Default for VehicleSplit {
    fn default() -> Self {
        Self::new()
    }
}

impl VehicleSplit {
    /// Disarmed, unbound, `k = 0`.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            armed: AtomicBool::new(false),
            k: AtomicU32::new(0),
            vehicle_vtable: AtomicU32::new(0),
            handler_offset: AtomicU32::new(0),
            car_handler: AtomicU32::new(0),
            stats: VehicleSplitStats::new(),
        }
    }

    /// Binds the verified cartraffic identity and `k` (does not arm).
    pub fn bind(&self, vehicle_vtable: u32, handler_offset: u32, car_handler: u32, k: u32) {
        self.vehicle_vtable.store(vehicle_vtable, Ordering::Relaxed);
        self.handler_offset.store(handler_offset, Ordering::Relaxed);
        self.car_handler.store(car_handler, Ordering::Relaxed);
        self.k.store(k, Ordering::Release);
    }

    /// The bound `k` (`0` = never configured: the hook takes the plain path
    /// and plans nothing).
    #[must_use]
    pub fn k(&self) -> u32 {
        self.k.load(Ordering::Acquire)
    }

    /// `true` once a `k` was bound: the hook plans every call (and passes
    /// through while disarmed).
    #[must_use]
    pub fn configured(&self) -> bool {
        self.k() != 0
    }

    /// Forgets `k` and the identity (drain): the hook is back to the plain
    /// path.
    pub fn unbind(&self) {
        self.disarm();
        self.k.store(0, Ordering::Release);
        self.vehicle_vtable.store(0, Ordering::Relaxed);
    }

    /// Arms the split.
    pub fn arm(&self) {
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

    /// Plans one `DtUpdate` call of `this` with `dt`. Reads `this` (handler
    /// ID, vtable) only through `mem`; never writes. Never inlined (one
    /// copy per memory type, the one the tests run).
    #[inline(never)]
    pub fn plan(
        &self,
        mem: &impl EngineMemory,
        this: u32,
        dt: f32,
        tripped: bool,
    ) -> VehicleSplitPlan {
        let vt = self.vehicle_vtable.load(Ordering::Relaxed);
        if this == 0 || vt == 0 {
            return VehicleSplitPlan::pass(false, SplitPass::CheckFailed);
        }
        let handler = this.wrapping_add(self.handler_offset.load(Ordering::Relaxed));
        match mem.read_pod::<u32>(handler) {
            Some(h) if h == self.car_handler.load(Ordering::Relaxed) => {}
            Some(_) => return VehicleSplitPlan::pass(false, SplitPass::NotCar),
            None => return VehicleSplitPlan::pass(false, SplitPass::CheckFailed),
        }
        if mem.read_pod::<u32>(this) != Some(vt) {
            return VehicleSplitPlan::pass(true, SplitPass::CheckFailed);
        }
        if tripped {
            return VehicleSplitPlan::pass(true, SplitPass::Tripped);
        }
        let k = self.k();
        if !self.is_armed() || k < 2 {
            return VehicleSplitPlan::pass(true, SplitPass::Disarmed);
        }
        match update_pieces(dt, k) {
            Ok(p) => VehicleSplitPlan {
                car: true,
                kind: SplitKind::Split(p),
            },
            Err(r) => VehicleSplitPlan::pass(true, r),
        }
    }
}

/// The live vehicle split state of the runtime (vehicle `DtUpdate` hook).
pub static VEHICLE_SPLIT: VehicleSplit = VehicleSplit::new();

#[cfg(test)]
mod tests {
    use super::*;
    use crate::car_step::{CAR_STEP_MAX_ENV, CAR_STEP_SPLIT_ENV, CarStepMode};
    use crate::memory::SparseMemory;

    const CAR: u32 = 0x54AB_DF8C;
    const VT: u32 = 0x00D2_6B84;
    const THIS: u32 = 0x2000_0000;

    fn get<'a>(pairs: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<String> + 'a {
        move |k| {
            pairs
                .iter()
                .find(|(n, _)| *n == k)
                .map(|(_, v)| (*v).to_string())
        }
    }

    fn cfg(
        pairs: &[(&str, &str)],
        car: Option<CarStepMode>,
    ) -> Result<VehicleSplitConfig, VehicleSplitEnvError> {
        VehicleSplitConfig::from_env(
            get(pairs),
            &CarStepConfig {
                mode: car,
                share: None,
                extra: None,
                skip: 0,
                cull_count: false,
                ..crate::car_step::CarStepConfig::default()
            },
        )
    }

    #[test]
    fn env_parses_one_is_off_and_rejects_a_second_experiment() {
        assert_eq!(cfg(&[], None).unwrap().k, None);
        assert!(!cfg(&[], None).unwrap().requested());
        let v = VEHICLE_UPDATE_SPLIT_ENV;
        assert_eq!(cfg(&[(v, "1")], None).unwrap().k, None, "1 = off");
        assert_eq!(cfg(&[(v, " 2 ")], None).unwrap().k, Some(2));
        assert_eq!(cfg(&[(v, "4")], None).unwrap().k, Some(4));
        for bad in ["0", "5", "2.0", "x", "", "-1"] {
            let e = cfg(&[(v, bad)], None).unwrap_err();
            assert_eq!(e, VehicleSplitEnvError::Bad(bad.to_string()));
            assert!(e.to_string().contains(v));
        }
        // Timing-only car step hook: allowed.
        let c = cfg(&[(v, "2")], Some(CarStepMode::Split(1))).unwrap();
        assert_eq!(c.k, Some(2));
        // A car step split or max: one experiment at a time.
        for m in [
            CarStepMode::Split(2),
            CarStepMode::Split(8),
            CarStepMode::MaxStep(0.01),
        ] {
            let e = cfg(&[(v, "2")], Some(m)).unwrap_err();
            assert!(
                matches!(e, VehicleSplitEnvError::WithCarStepSplit { k: 2, .. }),
                "{e}"
            );
            let s = e.to_string();
            assert!(s.contains(v) && s.contains("one experiment"), "{s}");
            // `1` stays off whatever the car step does.
            assert_eq!(cfg(&[(v, "1")], Some(m)).unwrap().k, None);
        }
        // Through the car step parser as SdPrepare reads it.
        let pairs = [(v, "3"), (CAR_STEP_MAX_ENV, "0.05")];
        let car = CarStepConfig::from_env(get(&pairs)).unwrap();
        assert!(VehicleSplitConfig::from_env(get(&pairs), &car).is_err());
        let pairs = [(v, "3"), (CAR_STEP_SPLIT_ENV, "1")];
        let car = CarStepConfig::from_env(get(&pairs)).unwrap();
        assert_eq!(
            VehicleSplitConfig::from_env(get(&pairs), &car).unwrap().k,
            Some(3)
        );
        // §36.16 extra sub-steps change frames even with one physics piece.
        for pairs in [
            &[(v, "2"), (crate::car_step::CAR_STEP_EXTRA_ENV, "1")][..],
            &[
                (v, "2"),
                (CAR_STEP_SPLIT_ENV, "1"),
                (crate::car_step::CAR_STEP_EXTRA_ENV, "3"),
            ][..],
        ] {
            let car = CarStepConfig::from_env(get(pairs)).unwrap();
            let e = VehicleSplitConfig::from_env(get(pairs), &car).unwrap_err();
            assert!(e.to_string().contains("+ extra"), "{e}");
        }
    }

    #[test]
    fn pieces_pass_through_cases() {
        assert_eq!(update_pieces(f32::NAN, 2), Err(SplitPass::NonFinite));
        assert_eq!(update_pieces(f32::INFINITY, 2), Err(SplitPass::NonFinite));
        assert_eq!(
            update_pieces(f32::NEG_INFINITY, 2),
            Err(SplitPass::NonFinite)
        );
        assert_eq!(update_pieces(0.0, 2), Err(SplitPass::NonPositive));
        assert_eq!(update_pieces(-0.0, 2), Err(SplitPass::NonPositive));
        assert_eq!(update_pieces(-0.02, 2), Err(SplitPass::NonPositive));
        // At or below the floor.
        assert_eq!(
            update_pieces(ENGINE_MIN_STEP * 2.0, 2),
            Err(SplitPass::BelowFloor)
        );
        assert_eq!(
            update_pieces(ENGINE_MIN_STEP * 3.9, 4),
            Err(SplitPass::BelowFloor)
        );
        assert!(update_pieces(ENGINE_MIN_STEP * 2.5, 2).is_ok());
        // k outside 2..=4 is never split.
        assert_eq!(update_pieces(0.023, 1), Err(SplitPass::Disarmed));
        assert_eq!(update_pieces(0.023, 0), Err(SplitPass::Disarmed));
        assert_eq!(update_pieces(0.023, 5), Err(SplitPass::Disarmed));
        // Large frames are split too: the engine slices each piece itself.
        assert_eq!(update_pieces(3.0, 2).unwrap().k, 2);
        assert_eq!(update_pieces(f32::MAX, 2).unwrap().k, 2);
    }

    #[test]
    fn pieces_add_back_to_dt_with_a_remainder_last() {
        let p = update_pieces(0.023, 2).unwrap();
        assert_eq!((p.k, p.step, p.last), (2, 0.0115, 0.0115));
        let p = update_pieces(0.1, 3).unwrap();
        assert_eq!(p.k, 3);
        assert_eq!(p.step, (0.1f64 as f32 as f64 / 3.0) as f32);
        assert_eq!(
            p.last,
            (f64::from(0.1f32) - 2.0 * f64::from(p.step)) as f32,
            "last = dt - (k - 1) * step"
        );
        let mut dt = 4.0e-5f32;
        while dt <= 10.0 {
            for k in 2..=MAX_VEHICLE_SPLIT {
                let Ok(p) = update_pieces(dt, k) else {
                    continue;
                };
                assert_eq!(p.k, k);
                assert!(p.step > ENGINE_MIN_STEP && p.last > ENGINE_MIN_STEP);
                let sum = f64::from(p.step) * f64::from(k - 1) + f64::from(p.last);
                assert!(
                    (sum - f64::from(dt)).abs() <= f64::from(dt) * 1e-6,
                    "{dt} {k} {p:?}"
                );
                // The f32 sum the engine's game clock would see.
                let mut s = 0.0f32;
                for _ in 1..k {
                    s += p.step;
                }
                s += p.last;
                assert!((s - dt).abs() <= dt * 1e-6, "{dt} {k} {s}");
            }
            dt *= 1.09;
        }
    }

    fn world(handler: u32) -> SparseMemory {
        let mut m = SparseMemory::new();
        m.map_zeroed(THIS, 0x100);
        m.poke(THIS, VT);
        m.poke(THIS + 0x30, handler);
        m
    }

    #[derive(Default)]
    struct Rec {
        log: Vec<f32>,
    }

    impl VehicleUpdateCalls for Rec {
        fn update(&mut self, dt: f32) {
            self.log.push(dt);
        }
    }

    #[test]
    fn plan_filters_cartraffic_and_follows_the_kill_switch_and_arm() {
        let vs = VehicleSplit::new();
        let m = world(CAR);
        assert!(!vs.configured());
        // Unbound: fail closed.
        assert_eq!(
            vs.plan(&m, THIS, 0.023, false),
            VehicleSplitPlan::pass(false, SplitPass::CheckFailed)
        );
        vs.bind(VT, 0x30, CAR, 2);
        assert!(vs.configured() && vs.k() == 2);
        assert_eq!(
            vs.plan(&m, THIS, 0.023, false),
            VehicleSplitPlan::pass(true, SplitPass::Disarmed)
        );
        vs.arm();
        let p = vs.plan(&m, THIS, 0.023, false);
        assert!(p.car);
        assert!(matches!(p.kind, SplitKind::Split(Pieces { k: 2, .. })));
        assert_eq!(p.calls(), 2);
        assert_eq!(
            vs.plan(&m, THIS, 0.023, true),
            VehicleSplitPlan::pass(true, SplitPass::Tripped)
        );
        assert_eq!(
            vs.plan(&m, THIS, f32::NAN, false),
            VehicleSplitPlan::pass(true, SplitPass::NonFinite)
        );
        assert_eq!(
            vs.plan(&m, THIS, 0.0, false),
            VehicleSplitPlan::pass(true, SplitPass::NonPositive)
        );
        assert_eq!(
            vs.plan(&m, THIS, 2.0e-5, false),
            VehicleSplitPlan::pass(true, SplitPass::BelowFloor)
        );
        // Drone / boat: never touched, whatever the state.
        assert_eq!(
            vs.plan(&world(0xCAD3_7BD0), THIS, 0.023, false),
            VehicleSplitPlan::pass(false, SplitPass::NotCar)
        );
        assert_eq!(
            vs.plan(&world(0x6AFE_622F), THIS, 0.023, true),
            VehicleSplitPlan::pass(false, SplitPass::NotCar)
        );
        // Foreign vtable / unreadable (the Windows test's fake `this`) / null.
        let mut m2 = world(CAR);
        m2.poke(THIS, 0x1234_0000u32);
        assert_eq!(
            vs.plan(&m2, THIS, 0.023, false),
            VehicleSplitPlan::pass(true, SplitPass::CheckFailed)
        );
        assert_eq!(
            vs.plan(&SparseMemory::new(), 0x1234_5678, 0.023, false),
            VehicleSplitPlan::pass(false, SplitPass::CheckFailed)
        );
        assert_eq!(
            vs.plan(&m, 0, 0.023, false),
            VehicleSplitPlan::pass(false, SplitPass::CheckFailed)
        );
        vs.disarm();
        assert!(!vs.is_armed());
        assert_eq!(
            vs.plan(&m, THIS, 0.023, false),
            VehicleSplitPlan::pass(true, SplitPass::Disarmed)
        );
        vs.arm();
        vs.unbind();
        assert!(!vs.configured() && !vs.is_armed());
        assert_eq!(
            vs.plan(&m, THIS, 0.023, false),
            VehicleSplitPlan::pass(false, SplitPass::CheckFailed)
        );
    }

    #[test]
    fn run_calls_the_original_once_or_k_times_with_the_pieces() {
        let mut r = Rec::default();
        VehicleSplitPlan::pass(true, SplitPass::Tripped).run(0.023, &mut r);
        assert_eq!(r.log, vec![0.023]);
        for k in 2..=MAX_VEHICLE_SPLIT {
            let p = update_pieces(0.031, k).unwrap();
            let mut r = Rec::default();
            VehicleSplitPlan {
                car: true,
                kind: SplitKind::Split(p),
            }
            .run(0.031, &mut r);
            assert_eq!(r.log.len(), k as usize);
            assert!(r.log[..k as usize - 1].iter().all(|h| *h == p.step));
            assert_eq!(r.log[k as usize - 1], p.last);
            let total: f64 = r.log.iter().map(|h| f64::from(*h)).sum();
            assert!((total - f64::from(0.031f32)).abs() < 1e-8);
        }
    }

    #[test]
    fn stats_count_frames_calls_and_reasons() {
        let s = VehicleSplitStats::new();
        let split = VehicleSplitPlan {
            car: true,
            kind: SplitKind::Split(update_pieces(0.023, 3).unwrap()),
        };
        for _ in 0..10 {
            s.record(&split);
        }
        s.record(&VehicleSplitPlan::pass(true, SplitPass::NonPositive));
        s.record(&VehicleSplitPlan::pass(true, SplitPass::Tripped));
        s.record(&VehicleSplitPlan::pass(false, SplitPass::NotCar));
        s.record_panic();
        let x = s.snapshot();
        assert_eq!((x.car_frames, x.other_calls, x.split_frames), (12, 1, 10));
        assert_eq!(x.car_updates, 10 * 3 + 2);
        assert_eq!(x.pass[SplitPass::NotCar as usize], 1);
        assert_eq!(x.pass[SplitPass::NonPositive as usize], 1);
        assert_eq!(x.pass[SplitPass::Tripped as usize], 1);
        assert_eq!((x.pass_total(), x.panics, x.max_k), (3, 1, 3));
        let u = x.update_calls();
        assert!((u.per_frame() - 32.0 / 12.0).abs() < 1e-12);
        let d = u.since(&UpdateCalls {
            frames: 2,
            calls: 2,
        });
        assert_eq!((d.frames, d.calls), (10, 30));
        assert_eq!(UpdateCalls::default().per_frame(), 1.0, "off: one call");
        s.reset();
        assert_eq!(s.snapshot(), VehicleSplitSnapshot::default());
        assert_eq!(SplitPass::ALL.len(), SPLIT_PASS_REASONS);
        for (i, r) in SplitPass::ALL.iter().enumerate() {
            assert_eq!(*r as usize, i, "{}", r.name());
        }
    }
}
