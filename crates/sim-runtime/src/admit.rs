//! Two-phase `SdAdmit` (P0-1): every requested optional target is resolved
//! against the **pristine** image before the first hook is installed, then
//! each installer consumes its pre-resolved target.
//!
//! Resolving late was a real bug: `install_hyst_hooks` patches the two
//! `ShiftRefill` `E8` call sites (`0x72e670` / `0x72ae32`), and a later
//! `resolve_od_steering` that re-verified those bytes failed, silently
//! degrading Phase 3c to shadow mode in the `v4.2b + 3a + 3c` stack.
//! [`crate::profiles::resolve_od_steering`] now only checks the hysteresis
//! *layout* ([`crate::profiles::resolve_hyst_layout`]), and this module makes
//! the order irrelevant anyway.
//!
//! Everything here is portable (generic over [`SlotPatcher`] and
//! [`crate::memory::EngineMemory`]) so the exact admit sequence is unit
//! tested on a synthetic image with a local [`HookRegistry`].

use core::fmt;

use crate::bus_dispatch::BusLayout;
use crate::hooks::{HookError, HookId, HookRegistry, SlotPatcher};
use crate::hyst_replan::HystTarget;
use crate::memory::EngineMemory;
use crate::od_persist::{OdLiveTarget, OdPersistConfig, OdShared};
use crate::profiles::{
    self, BuildProfile, HystLayout, ResolveError, ResolvedBusDispatch, ResolvedCarStep,
    ResolvedFastAgent, ResolvedFastCurve, ResolvedHyst, ResolvedLaneOpt, ResolvedOdPersist,
    ResolvedOdSteering, ResolvedPenaltyWriter, ResolvedSubstepSites, SpeedModLayout,
};

/// The two v4.2a `ShiftRefill` call-site hook ids, in install order.
pub const HYST_HOOKS: [HookId; 2] = [HookId::ShiftRefillEnterLink, HookId::ShiftRefillOvershoot];
/// The two Phase 3c `SelectKey` call-site hook ids (pins; installed in
/// both shadow and active mode).
pub const OD_SELECT_HOOKS: [HookId; 2] = [HookId::OdSelectKey0, HookId::OdSelectKey1];
/// The four §34.4 `FillSlot -> PickNext` steering hook ids.
pub const OD_PICK_HOOKS: [HookId; 4] = [
    HookId::OdFillSlotPickNext0,
    HookId::OdFillSlotPickNext1,
    HookId::OdFillSlotPickNext2,
    HookId::OdFillSlotPickNext3,
];
/// The four `ScanStop` filter hook ids (never without [`OD_PICK_HOOKS`]).
pub const OD_SCAN_HOOKS: [HookId; 4] = [
    HookId::OdScanStop0,
    HookId::OdScanStop1,
    HookId::OdScanStop2,
    HookId::OdScanStop3,
];

/// The three Super Cheetah hook ids, in install order: the two `2.0f`
/// operands (frame clamp, Cheetah button), then the
/// `cTransportPipe::DtUpdate` sub-step slot (§36.6 (B′)).
pub const SPEED_HOOKS: [HookId; 3] = [
    HookId::SpeedClampOperand,
    HookId::SpeedCheetahOperand,
    HookId::PipeDtUpdateSubstep,
];

/// Why the Super Cheetah patches were not installed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpeedInstallError {
    /// The hook that failed.
    pub id: HookId,
    /// The registry error.
    pub error: HookError,
    /// Hooks of the group that were rolled back.
    pub rolled_back: u32,
}

/// Installs the Super Cheetah group all-or-nothing on a pre-resolved
/// `layout`: both `movss [0xCF850C]` operands redirected to `cell` (the
/// DLL-owned `f32`), then the `cTransportPipe` vtable slot `0xD27344`
/// swapped from `cTransportPipe::DtUpdate` (`0x7620a0`) to `substep_stub`. On a failure
/// the already patched hooks are rolled back, newest first (nothing the
/// game can see changes: the cell still holds the retail `2.0`).
///
/// # Errors
/// The failing hook, its registry error and the rollback count.
pub fn install_speed_mod_sites(
    reg: &HookRegistry,
    p: &mut impl SlotPatcher,
    layout: &SpeedModLayout,
    cell: u32,
    substep_stub: u32,
) -> Result<(), SpeedInstallError> {
    let mut done = 0usize;
    let mut failure = None;
    for id in SPEED_HOOKS {
        let r = match id {
            HookId::SpeedClampOperand => reg.install_abs_operand(
                p,
                id,
                layout.clamp_insn_va,
                &profiles::SPEED_CLAMP_PREFIX,
                layout.two_f32_va,
                cell,
            ),
            HookId::SpeedCheetahOperand => reg.install_abs_operand(
                p,
                id,
                layout.cheetah_insn_va,
                &profiles::SPEED_CHEETAH_PREFIX,
                layout.two_f32_va,
                cell,
            ),
            _ => reg.install(
                p,
                id,
                layout.pipe_dt_update_vtable_slot,
                layout.pipe_dt_update_va,
                substep_stub,
            ),
        };
        match r {
            Ok(()) => done += 1,
            Err(e) => {
                failure = Some((id, e));
                break;
            }
        }
    }
    let Some((id, error)) = failure else {
        return Ok(());
    };
    let mut rolled_back = 0u32;
    for id in SPEED_HOOKS.iter().take(done).rev() {
        rolled_back += u32::from(reg.uninstall_last(p, *id) == Some(true));
    }
    Err(SpeedInstallError {
        id,
        error,
        rolled_back,
    })
}

/// The optional features a session asked for.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AdmitRequest {
    /// v4.1 slot-63 penalty writer (`SC13_SIM_RUNTIME_SLOT63=1`).
    pub penalty: bool,
    /// v4.2a link-entry hysteresis.
    pub hyst: bool,
    /// v4.2b §30 stop-line nudge.
    pub stopline: bool,
    /// v4.2b lane optimisation.
    pub lane_opt: bool,
    /// Ultra-Cheetah.
    pub speed_mod: bool,
    /// Phase 3a bus de-clumping (`SC13_BUS_DECLUMP=1`).
    pub bus_declump: bool,
    /// Phase 3c OD persistence (`SC13_OD_PERSIST=1`).
    pub od_persist: bool,
    /// Phase 3c shadow mode (`SC13_OD_SHADOW=1`).
    pub od_shadow: bool,
    /// §36.10 car step hook (`SC13_CAR_STEP_SPLIT` / `SC13_CAR_STEP_MAX`).
    pub car_step: bool,
    /// §36.17 sub-step call sites: the skip groups, plus `cull` for the cull
    /// counter (a [`crate::substep_skip::SkipGroup`] mask; `0` = none).
    /// Resolved only with [`Self::car_step`].
    pub car_step_sites: u32,
    /// §36.19 agent lookup memo (`SC13_FAST_AGENT_LOOKUP`).
    pub fast_agent: bool,
    /// §36.19 curve table memo (`SC13_FAST_CURVE_TABLE`).
    pub fast_curve: bool,
    /// §36.21 leader credit (`SC13_LEADER_CREDIT`).
    pub leader_credit: bool,
    /// §36.23 horizon readers (`SC13_HORIZON_FACTOR` / `_STEP`).
    pub horizon: bool,
    /// §36.23 crossing counter (`SC13_CROSSING_COUNT`).
    pub crossing: bool,
    /// §36.37 head release (`SC13_HEAD_RELEASE`).
    pub head_release: bool,
    /// The §36.41 delay-count sites: the delay count (`SC13_DELAY_COUNT`),
    /// or a feature that shares some of them (§36.42 micro step `0x733ada`,
    /// §36.43 late admission at the exitClear sites).
    pub delay_count: bool,
    /// §36.42 micro step (`SC13_MICRO_STEP`): its own R2 site.
    pub micro_step: bool,
    /// §36.42 the micro step's horizon option (R3 and the find).
    pub micro_step_horizon: bool,
    /// §36.56 the micro step's rule `unblock` (the three arc calls of
    /// exitClear's stopped branch).
    pub micro_step_unblock: bool,
    /// §36.46 C look-ahead probe (`SC13_LOOKAHEAD_PROBE`).
    pub lookahead: bool,
}

impl AdmitRequest {
    /// `true` if the shared `SelectKey` / `ScanStop` / `PickNext` OD targets
    /// are needed (commuter OD and/or bus de-clumping).
    #[must_use]
    pub const fn od_sites_wanted(&self) -> bool {
        self.od_persist || self.bus_declump
    }

    /// `true` if the four `PickNext` + four `ScanStop` hooks are wanted
    /// (active commuter OD and/or bus de-clumping, which ignores the
    /// commuter shadow flag).
    #[must_use]
    pub const fn od_hooks_wanted(&self) -> bool {
        (self.od_persist && !self.od_shadow) || self.bus_declump
    }
}

/// `None` = not requested; `Some(Err)` = requested but not verified.
pub type Target<T> = Option<Result<T, ResolveError>>;

/// Every optional target of one admit, resolved against the pristine image.
#[derive(Clone, Copy, Debug)]
pub struct AdmitTargets {
    /// Slot-63 penalty writer.
    pub penalty: Target<ResolvedPenaltyWriter>,
    /// v4.2a hysteresis (both `ShiftRefill` call sites byte-exact).
    pub hyst: Target<ResolvedHyst>,
    /// v4.2b §30 stuck block.
    pub stopline: Target<HystLayout>,
    /// v4.2b lane optimisation.
    pub lane_opt: Target<ResolvedLaneOpt>,
    /// Ultra-Cheetah.
    pub speed_mod: Target<SpeedModLayout>,
    /// Phase 3a `0x733df0` call site.
    pub bus_dispatch: Target<ResolvedBusDispatch>,
    /// Phase 3c `SelectKey` / `ScanStop` sites (also needed by bus-only).
    pub od_persist: Target<ResolvedOdPersist>,
    /// §34.4 `PickNext` steering sites.
    pub od_steering: Target<ResolvedOdSteering>,
    /// §36.10 car step slot 37.
    pub car_step: Target<ResolvedCarStep>,
    /// §36.17 sub-step call sites of the requested groups.
    pub car_step_sites: Target<ResolvedSubstepSites>,
    /// §36.19 agent lookup memo entries.
    pub fast_agent: Target<ResolvedFastAgent>,
    /// §36.19 curve table entry.
    pub fast_curve: Target<ResolvedFastCurve>,
    /// §36.21 leader-gap call site.
    pub leader_credit: Target<profiles::ResolvedLeaderCredit>,
    /// §36.23 horizon call sites.
    pub horizon: Target<profiles::ResolvedHorizon>,
    /// §36.23 crossing call site.
    pub crossing: Target<profiles::ResolvedCrossing>,
    /// §36.37 head-release call sites.
    pub head_release: Target<profiles::ResolvedHeadRelease>,
    /// §36.41 delay-count call sites.
    pub delay_count: Target<profiles::ResolvedDelay>,
    /// §36.42 micro-step R2 site.
    pub micro_step: Target<profiles::ResolvedMicro>,
    /// §36.46 C look-ahead call site.
    pub lookahead: Target<profiles::ResolvedLookahead>,
}

/// Phase 1 of `SdAdmit`: resolves every target `req` asks for against
/// `mem` **before** anything is patched. Read-only.
pub fn resolve_targets(
    profile: &BuildProfile,
    mem: &impl EngineMemory,
    req: &AdmitRequest,
) -> AdmitTargets {
    AdmitTargets {
        penalty: req
            .penalty
            .then(|| profiles::resolve_penalty_writer(profile, mem)),
        hyst: req.hyst.then(|| profiles::resolve_hyst(profile, mem)),
        stopline: req
            .stopline
            .then(|| profiles::resolve_stopline(profile, mem)),
        lane_opt: req
            .lane_opt
            .then(|| profiles::resolve_lane_opt(profile, mem)),
        speed_mod: req
            .speed_mod
            .then(|| profiles::resolve_speed_mod(profile, mem)),
        bus_dispatch: req
            .bus_declump
            .then(|| profiles::resolve_bus_dispatch(profile, mem)),
        od_persist: req
            .od_sites_wanted()
            .then(|| profiles::resolve_od_persist(profile, mem)),
        od_steering: req
            .od_hooks_wanted()
            .then(|| profiles::resolve_od_steering(profile, mem)),
        car_step: req
            .car_step
            .then(|| profiles::resolve_car_step(profile, mem)),
        car_step_sites: (req.car_step && req.car_step_sites != 0)
            .then(|| profiles::resolve_car_step_sites(profile, mem, req.car_step_sites)),
        fast_agent: req
            .fast_agent
            .then(|| profiles::resolve_fast_agent(profile, mem)),
        fast_curve: req
            .fast_curve
            .then(|| profiles::resolve_fast_curve(profile, mem)),
        leader_credit: req
            .leader_credit
            .then(|| profiles::resolve_leader_credit(profile, mem)),
        horizon: req.horizon.then(|| profiles::resolve_horizon(profile, mem)),
        crossing: req
            .crossing
            .then(|| profiles::resolve_crossing(profile, mem)),
        head_release: req
            .head_release
            .then(|| profiles::resolve_head_release(profile, mem)),
        delay_count: req
            .delay_count
            .then(|| profiles::resolve_delay_count(profile, mem)),
        micro_step: req.micro_step.then(|| {
            profiles::resolve_micro_step_with(
                profile,
                mem,
                req.micro_step_horizon,
                req.micro_step_unblock,
            )
        }),
        lookahead: req
            .lookahead
            .then(|| profiles::resolve_lookahead(profile, mem)),
    }
}

/// One §36.19 entry detour: `E9 rel32` at `entry_va` to `stub`, the first
/// `stolen` of the 8 `expected` bytes relocated into `trampoline`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DetourPatch {
    /// The registry id.
    pub id: HookId,
    /// Entry VA (8-aligned).
    pub entry_va: u32,
    /// The 8 bytes there now (restored on uninstall).
    pub expected: [u8; 8],
    /// Bytes relocated (`5..=8`).
    pub stolen: usize,
    /// The trampoline (already written).
    pub trampoline: u32,
    /// The front end.
    pub stub: u32,
}

/// Installs `patches` in order, all-or-nothing: on a failure the already
/// installed detours are rolled back, newest first, each to its exact 8
/// original bytes.
///
/// # Errors
/// The failing entry, its registry error and the rollback count.
pub fn install_detour_group(
    reg: &HookRegistry,
    p: &mut impl SlotPatcher,
    patches: &[DetourPatch],
) -> Result<(), GroupError> {
    let mut done = 0usize;
    let mut failure = None;
    for x in patches {
        match reg.install_jmp_detour_len(
            p,
            x.id,
            x.entry_va,
            x.expected,
            x.stolen,
            x.trampoline,
            x.stub,
        ) {
            Ok(()) => done += 1,
            Err(e) => {
                failure = Some((x.entry_va, e));
                break;
            }
        }
    }
    let Some((site, e)) = failure else {
        return Ok(());
    };
    let mut rolled_back = 0u32;
    for x in patches.iter().take(done).rev() {
        rolled_back += u32::from(reg.uninstall_last(p, x.id) == Some(true));
    }
    Err(GroupError {
        site,
        error: Some(e),
        rolled_back,
    })
}

/// Swaps `cTransportVehicle` vtable slot 37 (`0xD26C18`) from the verified
/// car step `0x7368e0` to `stub` (one CAS, single owner). Nothing else is
/// patched, so a failure leaves nothing behind.
///
/// # Errors
/// The registry error.
pub fn install_car_step(
    reg: &HookRegistry,
    p: &mut impl SlotPatcher,
    r: &ResolvedCarStep,
    stub: u32,
) -> Result<(), HookError> {
    reg.install(p, HookId::VehicleCarStep, r.slot_addr, r.original, stub)
}

/// §36.21: redirects the verified leader-gap call (`0x73557a`, `E8 rel32`
/// to `0x71f170`) to `stub` (one 8-byte CAS: the displacement fits one
/// aligned block). Nothing else is patched, so a failure leaves nothing
/// behind.
///
/// # Errors
/// The registry error (a foreign or unexpected displacement fails closed).
pub fn install_leader_credit(
    reg: &HookRegistry,
    p: &mut impl SlotPatcher,
    r: &profiles::ResolvedLeaderCredit,
    stub: u32,
) -> Result<(), HookError> {
    reg.install_call_site(p, HookId::LeaderGap, r.site.site_va, r.site.callee_va, stub)
}

/// The outcome of one §36.23 horizon reader's install.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReaderInstall {
    /// Not in the requested readers: nothing patched.
    NotRequested,
    /// Its sites or its callee's bytes did not verify: nothing patched.
    Unverified(profiles::ResolveError),
    /// A site failed to install; the reader's other sites were rolled
    /// back.
    Failed(GroupError),
    /// Every site of the reader is redirected.
    Installed,
}

/// The registry ids of each horizon reader's sites, in
/// `profiles::HorizonReaderSites::site_vas` order (index = `horizon::Reader
/// as usize`).
pub const HORIZON_IDS: [&[HookId]; 4] = [
    &[HookId::HorizonBoxes, HookId::HorizonLinks],
    &[HookId::HorizonCurve],
    &[HookId::HorizonStopLinks],
    &[HookId::HorizonStopBoxes],
];

/// The stub index (into the 5 stubs: stage 1 boxes, links, curve,
/// stopline, stopline_box) of each reader's sites.
pub const HORIZON_STUBS: [&[usize]; 4] = [&[0, 1], &[2], &[3], &[4]];

/// §36.23: installs the requested horizon readers (`readers` = a
/// `horizon::Reader` mask), each all-or-nothing on its own: a reader that
/// did not verify or whose site fails installs none of its sites, and the
/// other readers still install. `stubs` = stage 1 boxes, links, curve,
/// stopline, stopline_box.
pub fn install_horizon(
    reg: &HookRegistry,
    p: &mut impl SlotPatcher,
    r: &profiles::ResolvedHorizon,
    readers: u32,
    stubs: [u32; 5],
) -> [ReaderInstall; 4] {
    let mut out = [ReaderInstall::NotRequested; 4];
    for (i, o) in out.iter_mut().enumerate() {
        if readers & (1 << i) == 0 {
            continue;
        }
        if let Err(e) = r.readers[i] {
            *o = ReaderInstall::Unverified(e);
            continue;
        }
        let sites = r.sites.readers[i];
        let patches: Vec<SitePatch> = sites
            .site_vas
            .iter()
            .zip(HORIZON_IDS[i])
            .zip(HORIZON_STUBS[i])
            .map(|((&site, &id), &k)| SitePatch {
                id,
                site,
                original: sites.callee_va,
                stub: stubs[k],
            })
            .collect();
        *o = match install_site_patches(reg, p, &patches) {
            Ok(()) => ReaderInstall::Installed,
            Err(e) => ReaderInstall::Failed(e),
        };
    }
    out
}

/// The outcome of the §36.25 group speed sampler's install.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SamplerInstall {
    /// `all` is installed: its links site `0x735ecc` samples, then
    /// rewrites; nothing more patched.
    WithAll,
    /// `all` was requested but did not install: its links site is refused,
    /// so the sampler is too; nothing patched.
    AllRefused,
    /// The links site alone, sample-only (`HookId::HorizonLinks`, the
    /// links stage-1 stub; the boxes site stays vanilla).
    SampleOnly,
    /// `all`'s sites or its callee's bytes did not verify: nothing patched.
    Unverified(profiles::ResolveError),
    /// The links site failed to install: nothing patched.
    Failed(GroupError),
}

/// §36.25: installs the group speed sampler after [`install_horizon`]
/// (`requested` / `installed` = its reader masks). With `all` installed
/// the sampler rides on it; with `all` requested and not installed it is
/// refused; otherwise only the links site of `all` is redirected (the
/// same verification as `all`: both stage-1 sites' `E8` bytes and
/// `0x72e2c0`'s first bytes), to the links stub (`stubs[1]`), which then
/// never writes the horizon.
pub fn install_group_sampler(
    reg: &HookRegistry,
    p: &mut impl SlotPatcher,
    r: &profiles::ResolvedHorizon,
    requested: u32,
    installed: u32,
    stubs: [u32; 5],
) -> SamplerInstall {
    const ALL: usize = 0;
    if installed & (1 << ALL) != 0 {
        return SamplerInstall::WithAll;
    }
    if requested & (1 << ALL) != 0 {
        return SamplerInstall::AllRefused;
    }
    if let Err(e) = r.readers[ALL] {
        return SamplerInstall::Unverified(e);
    }
    let sites = r.sites.readers[ALL];
    let patches: Vec<SitePatch> = sites
        .site_vas
        .iter()
        .zip(HORIZON_IDS[ALL])
        .zip(HORIZON_STUBS[ALL])
        .filter(|((_, id), _)| **id == HookId::HorizonLinks)
        .map(|((&site, &id), &k)| SitePatch {
            id,
            site,
            original: sites.callee_va,
            stub: stubs[k],
        })
        .collect();
    if patches.len() != 1 {
        return SamplerInstall::Unverified(profiles::ResolveError::NoHookTarget);
    }
    match install_site_patches(reg, p, &patches) {
        Ok(()) => SamplerInstall::SampleOnly,
        Err(e) => SamplerInstall::Failed(e),
    }
}

/// §36.23: redirects the verified crossing call (`0x73478f`, `E8 rel32` to
/// `0x71f7f0`, one 8-byte CAS) to `stub`.
///
/// # Errors
/// The registry error (a foreign or unexpected displacement fails closed).
pub fn install_crossing(
    reg: &HookRegistry,
    p: &mut impl SlotPatcher,
    r: &profiles::ResolvedCrossing,
    stub: u32,
) -> Result<(), HookError> {
    reg.install_call_site(
        p,
        HookId::CrossingCount,
        r.site.site_va,
        r.site.callee_va,
        stub,
    )
}

/// §36.46 C: redirects the verified look-ahead call (`0x735547`, `E8
/// rel32` to `0x730fb0`, one 8-byte CAS) to `stub`.
///
/// # Errors
/// The registry error (a foreign or unexpected displacement fails closed).
pub fn install_lookahead(
    reg: &HookRegistry,
    p: &mut impl SlotPatcher,
    r: &profiles::ResolvedLookahead,
    stub: u32,
) -> Result<(), HookError> {
    reg.install_call_site(p, r.site.id, r.site.site_va, r.site.callee_va, stub)
}

/// §36.37: the head-release redirects in install order (stop query,
/// control type, turn test), each to its stub (`stubs` in the same order).
#[must_use]
pub fn head_release_patches(r: &profiles::ResolvedHeadRelease, stubs: [u32; 3]) -> [SitePatch; 3] {
    let ids = [
        HookId::HeadReleaseStop,
        HookId::HeadReleaseCtype,
        HookId::HeadReleaseTurn,
    ];
    let s = r.sites.all();
    core::array::from_fn(|i| SitePatch {
        id: ids[i],
        site: s[i].site_va,
        original: s[i].callee_va,
        stub: stubs[i],
    })
}

/// §36.37: redirects the three verified stop-line walk calls (`0x730176`
/// → `0x6c74a0`, `0x73018b` → `0x6c72e0`, `0x7301ae` → `0x72f9c0`) to
/// `stubs`, all-or-nothing: on a failure the sites already patched are
/// rolled back, newest first (the guarded `jmp $` protocol for the two
/// straddling displacements).
///
/// # Errors
/// The failing site, its registry error and the rollback count (a foreign
/// or unexpected displacement fails closed).
pub fn install_head_release(
    reg: &HookRegistry,
    p: &mut impl SlotPatcher,
    r: &profiles::ResolvedHeadRelease,
    stubs: [u32; 3],
) -> Result<(), GroupError> {
    install_site_patches(reg, p, &head_release_patches(r, stubs))
}

/// §36.52: the stop-query redirect alone (`0x730176` → `0x6c74a0`, to
/// `stubs[0]`), for the micro step's rule `redline` without
/// `SC13_HEAD_RELEASE` (the stub's watch mode: `0x73018b` / `0x7301ae`
/// stay the original calls). `r` is the same verified resolution (all
/// three sites verified: a walk that does not match fails closed).
///
/// # Errors
/// As [`install_head_release`].
pub fn install_head_release_watch(
    reg: &HookRegistry,
    p: &mut impl SlotPatcher,
    r: &profiles::ResolvedHeadRelease,
    stubs: [u32; 3],
) -> Result<(), GroupError> {
    install_site_patches(reg, p, &head_release_patches(r, stubs)[..1])
}

/// §36.41: the delay-count redirects in table order, each to its stub
/// (`stubs` in `crate::delay_count::Site` order).
#[must_use]
pub fn delay_count_patches(
    r: &profiles::ResolvedDelay,
    stubs: &[u32; crate::delay_count::SITES],
) -> [SitePatch; crate::delay_count::SITES] {
    core::array::from_fn(|i| {
        let x = r.sites.get(i).copied().unwrap_or(profiles::DELAY_SITES[i]);
        SitePatch {
            id: x.id,
            site: x.site_va,
            original: x.callee_va,
            stub: stubs[i],
        }
    })
}

/// §36.41: redirects the verified delay-count calls of `mask` (bit = the
/// `crate::delay_count::Site` word; `MASK_ALL` for the delay count, a
/// subset for a feature that shares the sites) to their stubs,
/// all-or-nothing: on a failure the sites already patched are rolled back,
/// newest first.
///
/// # Errors
/// The failing site, its registry error and the rollback count (a foreign
/// or unexpected displacement fails closed; the pre-pass call #6 already
/// owned by the car-step site table fails as `AlreadyOwned`).
pub fn install_delay_count(
    reg: &HookRegistry,
    p: &mut impl SlotPatcher,
    r: &profiles::ResolvedDelay,
    stubs: &[u32; crate::delay_count::SITES],
    mask: u32,
) -> Result<(), GroupError> {
    let all = delay_count_patches(r, stubs);
    let mut sel = [all[0]; crate::delay_count::SITES];
    let mut n = 0usize;
    for (i, x) in all.iter().enumerate() {
        if mask & (1 << i) != 0 {
            sel[n] = *x;
            n += 1;
        }
    }
    install_site_patches(reg, p, &sel[..n])
}

/// §36.42: redirects the micro step's verified R2 call(s) to `stubs`
/// (table order), all-or-nothing; §36.56: then the three arc calls of
/// `unblock` (`r.arcs`, empty without the rule) to the one `arc_stub`.
///
/// # Errors
/// As [`install_delay_count`].
pub fn install_micro_step(
    reg: &HookRegistry,
    p: &mut impl SlotPatcher,
    r: &profiles::ResolvedMicro,
    stubs: &[u32],
    arc_stub: u32,
) -> Result<(), GroupError> {
    let mut sel = [SitePatch {
        id: HookId::MicroFinal,
        site: 0,
        original: 0,
        stub: 0,
    }; profiles::MICRO_SITES.len() + profiles::UNBLOCK_SITES.len()];
    // R2, then R3 with the horizon option, then the arc calls.
    let mut n = 0usize;
    let all = r
        .sites
        .iter()
        .zip(stubs.iter().copied())
        .chain(r.arcs.iter().map(|x| (x, arc_stub)));
    for (d, (x, stub)) in sel.iter_mut().zip(all) {
        *d = SitePatch {
            id: x.id,
            site: x.site_va,
            original: x.callee_va,
            stub,
        };
        n += 1;
    }
    install_site_patches(reg, p, &sel[..n])
}

/// One `E8 rel32` redirect of a call-site group whose sites may call
/// different originals and go to different stubs (§36.17).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SitePatch {
    /// The registry id.
    pub id: HookId,
    /// VA of the `E8`.
    pub site: u32,
    /// The verified original callee.
    pub original: u32,
    /// The stub.
    pub stub: u32,
}

/// Installs `patches` in order, all-or-nothing: on a failure the already
/// patched ones are rolled back, newest first, through the registry's own
/// restore (the guarded `jmp $` protocol for a straddling displacement).
///
/// # Errors
/// The failing site, its registry error and the rollback count.
pub fn install_site_patches(
    reg: &HookRegistry,
    p: &mut impl SlotPatcher,
    patches: &[SitePatch],
) -> Result<(), GroupError> {
    let mut done = 0usize;
    let mut failure = None;
    for x in patches {
        match reg.install_call_site(p, x.id, x.site, x.original, x.stub) {
            Ok(()) => done += 1,
            Err(e) => {
                failure = Some((x.site, e));
                break;
            }
        }
    }
    let Some((site, e)) = failure else {
        return Ok(());
    };
    let mut rolled_back = 0u32;
    for x in patches.iter().take(done).rev() {
        rolled_back += u32::from(reg.uninstall_last(p, x.id) == Some(true));
    }
    Err(GroupError {
        site,
        error: Some(e),
        rolled_back,
    })
}

/// Why an all-or-nothing call-site group was not installed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GroupError {
    /// The call site that failed (`0` for an id / site count mismatch).
    pub site: u32,
    /// The registry error (`None` for an id / site count mismatch).
    pub error: Option<HookError>,
    /// Hooks of the group that were rolled back.
    pub rolled_back: u32,
}

/// Installs `ids` at `sites` (`E8 rel32` from `original` to `stub`),
/// all-or-nothing: on a failure the already patched ids are rolled back,
/// newest first.
///
/// # Errors
/// The failing site and registry error.
pub fn install_call_group(
    reg: &HookRegistry,
    p: &mut impl SlotPatcher,
    ids: &[HookId],
    sites: &[u32],
    original: u32,
    stub: u32,
) -> Result<(), GroupError> {
    if ids.len() != sites.len() {
        return Err(GroupError {
            site: 0,
            error: None,
            rolled_back: 0,
        });
    }
    let mut done = 0usize;
    let mut failure = None;
    for (&id, &site) in ids.iter().zip(sites) {
        match reg.install_call_site(p, id, site, original, stub) {
            Ok(()) => done += 1,
            Err(e) => {
                failure = Some((site, e));
                break;
            }
        }
    }
    let Some((site, e)) = failure else {
        return Ok(());
    };
    let mut rolled_back = 0u32;
    for id in ids.iter().take(done).rev() {
        rolled_back += u32::from(reg.uninstall_last(p, *id) == Some(true));
    }
    Err(GroupError {
        site,
        error: Some(e),
        rolled_back,
    })
}

/// Replacement addresses of the OD call-site stubs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OdStubs {
    /// `SelectKey` stub.
    pub select_key: u32,
    /// `ScanStop` stub.
    pub scan_stop: u32,
    /// `PickNext` stub.
    pub pick_next: u32,
}

/// What [`install_od_sites`] ended up with.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OdInstallReport {
    /// `SelectKey` sites patched (0 or 2).
    pub select_sites: u32,
    /// `PickNext` + `ScanStop` sites patched (0 or 8).
    pub hook_sites: u32,
    /// The `PickNext` + `ScanStop` hooks are live.
    pub hooks_live: bool,
    /// Commuter OD armed in active (filtering + steering) mode.
    pub active: bool,
    /// Commuter OD requested active but degraded to shadow.
    pub degraded_to_shadow: bool,
    /// Commuter OD armed (shadow or active).
    pub od_enabled: bool,
    /// City-bus de-clumping armed on the shared hooks.
    pub bus_armed: bool,
}

impl OdInstallReport {
    /// Patched OD sites (`SelectKey` + `PickNext` + `ScanStop`, 0..=10).
    #[must_use]
    pub const fn sites(&self) -> u32 {
        self.select_sites + self.hook_sites
    }
}

/// Everything [`install_od_sites`] needs besides the registry and patcher.
#[derive(Clone, Copy, Debug)]
pub struct OdInstallPlan<'a> {
    /// The request (commuter OD / shadow / bus).
    pub req: &'a AdmitRequest,
    /// Pre-resolved `SelectKey` / `ScanStop` target.
    pub od: &'a ResolvedOdPersist,
    /// Pre-resolved `PickNext` target (`None` if not wanted).
    pub steering: Option<&'a Result<ResolvedOdSteering, ResolveError>>,
    /// The live OD target to publish.
    pub target: OdLiveTarget,
    /// Controller configuration (`shadow` from the request).
    pub cfg: OdPersistConfig,
    /// The verified bus layout (city-bus de-clumping).
    pub bus_layout: BusLayout,
    /// Stub addresses.
    pub stubs: OdStubs,
}

/// Phase 2 of the shared Phase 3c / Phase 3a install (`SelectKey` pins,
/// then the four `PickNext` hooks, then — only with all four live — the
/// four `ScanStop` filters), exactly as `SdAdmit` runs it. A commuter
/// failure degrades to shadow mode; bus de-clumping arms only with live
/// hooks. Every step is logged through `log`.
pub fn install_od_sites(
    reg: &HookRegistry,
    p: &mut impl SlotPatcher,
    shared: &OdShared,
    plan: &OdInstallPlan<'_>,
    log: &mut dyn FnMut(fmt::Arguments<'_>),
) -> OdInstallReport {
    let mut rep = OdInstallReport::default();
    let req = plan.req;
    let (od, bus) = (req.od_persist, req.bus_declump);
    if !od && !bus {
        return rep;
    }
    if plan.od.vehicle_vtable != plan.target.vehicle_vtable
        || !shared.configure(plan.target, plan.cfg)
    {
        log(format_args!(
            "od_persist target mismatch; trips and bus stops stay vanilla"
        ));
        return rep;
    }
    let r = plan.od;
    // 1. SelectKey pins (commuters only; shadow and active).
    if od {
        if let Err(e) = install_call_group(
            reg,
            p,
            &OD_SELECT_HOOKS,
            &r.select_key_call_sites,
            r.layout.select_key_va,
            plan.stubs.select_key,
        ) {
            log(format_args!(
                "od_persist SelectKey call site {:#x} install failed ({:?}), {} rolled back",
                e.site, e.error, e.rolled_back
            ));
            shared.clear_state();
            log(format_args!(
                "od_persist not installed; trips and bus stops stay vanilla"
            ));
            return rep;
        }
        rep.select_sites = OD_SELECT_HOOKS.len() as u32;
    }
    // 2. PickNext, then (only with all four live) ScanStop.
    if req.od_hooks_wanted() {
        match plan.steering {
            Some(Ok(st)) => {
                let ht = HystTarget {
                    layout: st.hyst,
                    car_handler: plan.target.car_handler,
                    vehicle_vtable: plan.target.vehicle_vtable,
                };
                if !shared.set_steering(ht, false) {
                    log(format_args!("od_persist steering target mismatch"));
                } else {
                    match install_call_group(
                        reg,
                        p,
                        &OD_PICK_HOOKS,
                        &st.call_sites,
                        st.pick_next_va,
                        plan.stubs.pick_next,
                    ) {
                        Err(e) => log(format_args!(
                            "od_persist PickNext call site {:#x} install failed ({:?}), {} rolled back",
                            e.site, e.error, e.rolled_back
                        )),
                        Ok(()) => match install_call_group(
                            reg,
                            p,
                            &OD_SCAN_HOOKS,
                            &r.scan_stop_call_sites,
                            r.layout.scan_stop_va,
                            plan.stubs.scan_stop,
                        ) {
                            Ok(()) => {
                                rep.hooks_live = shared.set_steering(ht, true);
                                rep.hook_sites = (OD_PICK_HOOKS.len() + OD_SCAN_HOOKS.len()) as u32;
                            }
                            Err(e) => {
                                log(format_args!(
                                    "od_persist ScanStop call site {:#x} install failed ({:?}), {} rolled back",
                                    e.site, e.error, e.rolled_back
                                ));
                                for id in OD_PICK_HOOKS.iter().rev() {
                                    let ok = reg.uninstall_last(p, *id);
                                    log(format_args!("od_persist rollback {}: {ok:?}", id.name()));
                                }
                            }
                        },
                    }
                }
            }
            Some(Err(e)) => log(format_args!(
                "od_persist PickNext steering not verified ({e})"
            )),
            None => log(format_args!("od_persist PickNext steering not resolved")),
        }
    }
    rep.active = od && !req.od_shadow && rep.hooks_live;
    if od && !req.od_shadow && !rep.active {
        shared.set_shadow(true);
        rep.degraded_to_shadow = true;
        log(format_args!(
            "od_persist steering/filter unavailable: degraded to SHADOW mode (telemetry only)"
        ));
    }
    if bus {
        if rep.hooks_live && shared.arm_bus(plan.bus_layout, true) {
            rep.bus_armed = true;
            log(format_args!(
                "bus_declump ScanStop -> {:#x} + PickNext -> {:#x}: city-bus (bust1/bust2) clump redirect ARMED (vanilla until the bus entries resolve)",
                plan.stubs.scan_stop, plan.stubs.pick_next
            ));
        } else {
            log(format_args!(
                "bus_declump ScanStop/PickNext unavailable; only the 0x733df0 hook runs"
            ));
        }
    }
    if !od {
        if !rep.hooks_live {
            // Bus-only and nothing installed: free the pre-allocated state.
            shared.clear_state();
        }
        return rep;
    }
    shared.set_enabled(true);
    rep.od_enabled = shared.is_enabled();
    rep
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::SparseMemory;
    use crate::od_persist::{OdMode, OdTransChain};
    use crate::profiles::{EA_APP_10_3_6_0, synthetic};

    const SK_STUB: u32 = 0x1000_1000;
    const SS_STUB: u32 = 0x1000_2000;
    const PN_STUB: u32 = 0x1000_3000;
    const HYST_STUB: u32 = 0x1000_4000;
    const BUS_STUB: u32 = 0x1000_5000;
    const SUBSTEP_STUB: u32 = 0x1000_6000;
    /// Stand-in for `SPEED_CAP_F32.va()` on i686.
    const SPEED_CELL: u32 = 0x1003_0040;

    /// Every patchable call site of the admit sequence (16 aligned bytes
    /// around each, so straddling sites are fully covered).
    fn patch_windows() -> Vec<u32> {
        let p = &EA_APP_10_3_6_0;
        let h = p.hyst.unwrap();
        let l = p.od_persist.unwrap();
        let mut v = vec![
            h.call_site_enter_link,
            h.call_site_overshoot,
            p.bus.bus_stop_callsite_va,
        ];
        v.extend(l.select_key_call_sites);
        v.extend(l.scan_stop_call_sites);
        v.extend(l.fill_slot_pick_next_sites);
        v
    }

    fn snapshot(m: &SparseMemory) -> Vec<[u8; 24]> {
        patch_windows()
            .into_iter()
            .map(|site| {
                let mut b = [0u8; 24];
                assert!(m.read_bytes((site & !7) - 8, &mut b), "{site:#x}");
                b
            })
            .collect()
    }

    fn od_target() -> OdLiveTarget {
        OdLiveTarget {
            layout: EA_APP_10_3_6_0.od_persist.unwrap(),
            car_handler: EA_APP_10_3_6_0.car_handler_id,
            vehicle_vtable: EA_APP_10_3_6_0.classes[0].vtable,
            chain: OdTransChain::from_bus(&EA_APP_10_3_6_0.bus),
        }
    }

    /// The exact Super Cheetah bytes: both `movss` instructions and the
    /// `cTransportPipe::DtUpdate` vtable slot.
    fn speed_snapshot(m: &SparseMemory) -> ([u8; 8], [u8; 8], u32) {
        let l = EA_APP_10_3_6_0.speed_mod.unwrap();
        let mut clamp = [0u8; 8];
        let mut cheetah = [0u8; 8];
        assert!(m.read_bytes(l.clamp_insn_va, &mut clamp));
        assert!(m.read_bytes(l.cheetah_insn_va, &mut cheetah));
        let slot = crate::memory::EngineMemoryExt::read_pod::<u32>(m, l.pipe_dt_update_vtable_slot)
            .expect("slot mapped");
        (clamp, cheetah, slot)
    }

    #[derive(Debug, PartialEq, Eq)]
    struct Admitted {
        hyst: u32,
        speed: u32,
        bus: u32,
        od: OdInstallReport,
    }

    /// The exact `SdAdmit` sequence: resolve everything on the pristine
    /// image, then hysteresis, the bus call site, and the OD sites.
    fn admit(
        reg: &HookRegistry,
        m: &mut SparseMemory,
        shared: &OdShared,
        req: &AdmitRequest,
    ) -> Admitted {
        let p = &EA_APP_10_3_6_0;
        let t = resolve_targets(p, &*m, req);
        let mut hyst = 0;
        if let Some(r) = t.hyst {
            let r = r.expect("hyst verifies on the pristine image");
            install_call_group(reg, m, &HYST_HOOKS, &r.call_sites, r.original, HYST_STUB)
                .expect("hyst sites");
            hyst = 2;
        }
        if let Some(s) = t.stopline {
            s.expect("stop-line verifies");
        }
        let mut speed = 0;
        if let Some(l) = t.speed_mod {
            let l = l.expect("speed_mod verifies on the pristine image");
            install_speed_mod_sites(reg, m, &l, SPEED_CELL, SUBSTEP_STUB).expect("speed_mod sites");
            speed = SPEED_HOOKS.len() as u32;
        }
        let mut bus = 0;
        if let Some(r) = t.bus_dispatch {
            let r = r.expect("bus verifies");
            reg.install_call_site(
                m,
                HookId::BusStopDispatch,
                r.call_site,
                r.original,
                BUS_STUB,
            )
            .expect("bus site");
            bus = 1;
        }
        let mut od = OdInstallReport::default();
        if let Some(r) = t.od_persist {
            let r = r.expect("od verifies");
            let plan = OdInstallPlan {
                req,
                od: &r,
                steering: t.od_steering.as_ref(),
                target: od_target(),
                cfg: OdPersistConfig {
                    mode: OdMode::VanillaPlus,
                    shadow: req.od_shadow,
                    max_transactions: 64,
                    max_units: 64,
                    max_assignments: 64,
                    route_cache_slots: 4,
                    max_graph_edges: 64,
                    ..OdPersistConfig::default()
                },
                bus_layout: p.bus,
                stubs: OdStubs {
                    select_key: SK_STUB,
                    scan_stop: SS_STUB,
                    pick_next: PN_STUB,
                },
            };
            let mut lines = Vec::new();
            od = install_od_sites(reg, m, shared, &plan, &mut |a| lines.push(a.to_string()));
            assert!(
                !lines
                    .iter()
                    .any(|l| l.contains("failed") || l.contains("not verified")),
                "{lines:?}"
            );
        }
        Admitted {
            hyst,
            speed,
            bus,
            od,
        }
    }

    /// P0-1: the four live stacks admit completely in the real order (v4.2a
    /// hooks first), and drain restores every byte.
    #[test]
    fn admit_order_installs_every_stack_and_uninstall_restores_every_byte() {
        let stacks = [
            (
                "v4.2b + 3a + 3c active",
                AdmitRequest {
                    hyst: true,
                    stopline: true,
                    bus_declump: true,
                    od_persist: true,
                    ..AdmitRequest::default()
                },
                13,
            ),
            (
                "v4.2b + 3a + 3c shadow",
                AdmitRequest {
                    hyst: true,
                    stopline: true,
                    bus_declump: true,
                    od_persist: true,
                    od_shadow: true,
                    ..AdmitRequest::default()
                },
                13,
            ),
            (
                "3c shadow",
                AdmitRequest {
                    od_persist: true,
                    od_shadow: true,
                    ..AdmitRequest::default()
                },
                2,
            ),
            (
                "3a standalone",
                AdmitRequest {
                    bus_declump: true,
                    ..AdmitRequest::default()
                },
                9,
            ),
            (
                "Super Cheetah",
                AdmitRequest {
                    speed_mod: true,
                    ..AdmitRequest::default()
                },
                3,
            ),
            (
                "v4.2b + 3a + 3c active + Super Cheetah",
                AdmitRequest {
                    hyst: true,
                    stopline: true,
                    speed_mod: true,
                    bus_declump: true,
                    od_persist: true,
                    ..AdmitRequest::default()
                },
                16,
            ),
        ];
        for (name, req, total) in stacks {
            let mut m = synthetic::admit_image(&EA_APP_10_3_6_0);
            let pristine = snapshot(&m);
            let speed_pristine = speed_snapshot(&m);
            let l = EA_APP_10_3_6_0.speed_mod.unwrap();
            assert_eq!(
                speed_pristine.2, l.pipe_dt_update_va,
                "0xd27344 -> 0x7620a0"
            );
            let reg = HookRegistry::new();
            let shared = OdShared::new();
            for round in 0..2 {
                let a = admit(&reg, &mut m, &shared, &req);
                assert_eq!(reg.installed_count(), total, "{name} round {round}: {a:?}");
                assert_eq!(
                    a.hyst + a.speed + a.bus + a.od.sites(),
                    total as u32,
                    "{name}"
                );
                if req.speed_mod {
                    let (clamp, cheetah, slot) = speed_snapshot(&m);
                    assert_eq!(slot, SUBSTEP_STUB, "{name}: 0xd27344 -> stub");
                    assert_eq!(
                        reg.original(HookId::PipeDtUpdateSubstep),
                        Some(l.pipe_dt_update_va)
                    );
                    assert_eq!(clamp[4..8], SPEED_CELL.to_le_bytes(), "{name}: clamp");
                    assert_eq!(cheetah[4..8], SPEED_CELL.to_le_bytes(), "{name}");
                    assert!(SPEED_HOOKS.iter().all(|id| reg.is_installed(*id)));
                    // Patched image no longer resolves (no double install).
                    assert!(profiles::resolve_speed_mod(&EA_APP_10_3_6_0, &m).is_err());
                } else {
                    assert_eq!(speed_snapshot(&m), speed_pristine, "{name}: untouched");
                }
                match name {
                    "v4.2b + 3a + 3c active" => {
                        assert_eq!((a.hyst, a.bus, a.od.sites()), (2, 1, 10), "{name}");
                        assert!(a.od.active && a.od.hooks_live && a.od.bus_armed);
                        assert!(!a.od.degraded_to_shadow, "{name}: never degraded");
                        assert!(shared.steering_active() && shared.bus_active());
                        assert!(shared.is_enabled() && !shared.is_shadow());
                    }
                    "v4.2b + 3a + 3c shadow" => {
                        assert_eq!((a.hyst, a.bus, a.od.sites()), (2, 1, 10), "{name}");
                        assert!(a.od.hooks_live && a.od.bus_armed && !a.od.active);
                        assert!(shared.is_shadow() && shared.bus_active());
                        assert!(!shared.steering_active(), "{name}: commuter shadow");
                    }
                    "3c shadow" => {
                        assert_eq!(a.od.sites(), 2, "{name}");
                        assert!(shared.is_shadow() && !shared.bus_active());
                        assert!(shared.is_enabled());
                    }
                    "3a standalone" => {
                        assert_eq!((a.bus, a.od.sites()), (1, 8), "{name}");
                        assert!(shared.bus_active() && !shared.is_enabled());
                    }
                    "Super Cheetah" => {
                        assert_eq!((a.speed, a.od.sites()), (3, 0), "{name}");
                        assert!(!shared.is_enabled() && !shared.bus_active());
                    }
                    _ => {
                        assert_eq!(
                            (a.hyst, a.speed, a.bus, a.od.sites()),
                            (2, 3, 1, 10),
                            "{name}"
                        );
                        assert!(a.od.active && a.od.hooks_live && a.od.bus_armed);
                    }
                }
                let s = shared.status(a.od.sites(), 0).unwrap();
                assert_eq!({ s.installed_sites }, a.od.sites());
                // Something really is patched.
                assert!(
                    snapshot(&m) != pristine || speed_snapshot(&m) != speed_pristine,
                    "{name}"
                );
                // Drain: every byte back, nothing abandoned.
                shared.clear_state();
                let r = reg.uninstall_all(&mut m);
                assert_eq!(
                    (r.restored, r.abandoned),
                    (total as u32, 0),
                    "{name} round {round}"
                );
                assert_eq!(reg.installed_count(), 0);
                assert_eq!(snapshot(&m), pristine, "{name}: verbatim restore");
                assert_eq!(
                    speed_snapshot(&m),
                    speed_pristine,
                    "{name}: 0xd27344 / operands restored"
                );
                // Re-admit (round 1) resolves on the restored image.
                if req.speed_mod {
                    assert_eq!(
                        profiles::resolve_speed_mod(&EA_APP_10_3_6_0, &m),
                        Ok(l),
                        "{name}"
                    );
                }
            }
        }
    }

    /// Resolving late (the old order) would have failed on the patched
    /// `ShiftRefill` sites; the layout-only steering resolver does not.
    #[test]
    fn steering_still_resolves_after_the_hysteresis_sites_are_patched() {
        let p = &EA_APP_10_3_6_0;
        let mut m = synthetic::admit_image(p);
        let reg = HookRegistry::new();
        let r = profiles::resolve_hyst(p, &m).unwrap();
        install_call_group(
            &reg,
            &mut m,
            &HYST_HOOKS,
            &r.call_sites,
            r.original,
            HYST_STUB,
        )
        .unwrap();
        assert!(matches!(
            profiles::resolve_hyst(p, &m),
            Err(ResolveError::Signature(_))
        ));
        let st = profiles::resolve_od_steering(p, &m).expect("layout-only");
        assert_eq!(st.hyst, p.hyst.unwrap());
        assert_eq!(
            profiles::resolve_hyst_layout(p, &m).map(|l| l.layout),
            Ok(p.hyst.unwrap())
        );
        assert_eq!(reg.uninstall_all(&mut m).restored, 2);
    }

    const CAR_STEP_STUB: u32 = 0x1000_7000;

    /// §36.17: the sub-step sites are resolved only with the car step and a
    /// non-empty mask; all fourteen install after slot 37 (four of them
    /// straddling, through the guarded protocol), each to its own stub,
    /// and drain restores every byte. A foreign displacement found at
    /// install time (after resolve) rolls the group back and leaves slot 37.
    #[test]
    fn car_step_sites_install_all_or_nothing_and_restore_every_byte() {
        use crate::substep_skip::{ALL_GROUPS, PHYSICS_GROUPS};
        let p = &EA_APP_10_3_6_0;
        let l = profiles::CarStepLayout::EA_10_3_6_0;
        let mut m = synthetic::admit_image(p);
        let req = AdmitRequest {
            car_step: true,
            car_step_sites: ALL_GROUPS,
            ..AdmitRequest::default()
        };
        let none = resolve_targets(
            p,
            &m,
            &AdmitRequest {
                car_step_sites: ALL_GROUPS,
                ..AdmitRequest::default()
            },
        );
        assert!(none.car_step_sites.is_none(), "never without the car step");
        let t = resolve_targets(
            p,
            &m,
            &AdmitRequest {
                car_step: true,
                ..AdmitRequest::default()
            },
        );
        assert!(t.car_step_sites.is_none(), "never with an empty mask");
        let t = resolve_targets(p, &m, &req);
        let sites = t.car_step_sites.unwrap().expect("pristine");
        let cs = t.car_step.unwrap().expect("pristine");
        let snap = |m: &SparseMemory| {
            let mut b = vec![0u8; 0x900];
            assert!(m.read_bytes(0x0073_6000, &mut b));
            b
        };
        let before = snap(&m);
        let patches: Vec<SitePatch> = sites
            .rows()
            .map(|(i, r)| SitePatch {
                id: r.id,
                site: r.site_va,
                original: r.callee_va,
                stub: 0x1000_8000 + 0x10 * i as u32,
            })
            .collect();
        assert_eq!(patches.len(), 14);
        let reg = HookRegistry::new();
        install_car_step(&reg, &mut m, &cs, CAR_STEP_STUB).unwrap();
        install_site_patches(&reg, &mut m, &patches).unwrap();
        assert_eq!(reg.installed_count(), 15);
        for x in &patches {
            let mut b = [0u8; 5];
            assert!(m.read_bytes(x.site, &mut b));
            assert_eq!(b[0], 0xE8);
            assert_eq!(
                u32::from_le_bytes([b[1], b[2], b[3], b[4]]),
                profiles::call_rel32(x.site, x.stub),
                "{:#x}",
                x.site
            );
            assert_eq!(reg.original(x.id), Some(x.original));
        }
        // Resolving again sees our displacements: refused.
        assert!(profiles::resolve_car_step_sites(p, &m, ALL_GROUPS).is_err());
        let u = reg.uninstall_all(&mut m);
        assert_eq!((u.restored, u.abandoned), (15, 0));
        assert_eq!(snap(&m), before, "byte-exact restore");
        assert!(profiles::resolve_car_step_sites(p, &m, ALL_GROUPS).is_ok());

        // Another tool takes #13 (straddling) after resolve: the physics
        // group rolls back newest first; slot 37 stays ours.
        let reg = HookRegistry::new();
        install_car_step(&reg, &mut m, &cs, CAR_STEP_STUB).unwrap();
        let s13 = l.substep_sites.iter().find(|r| r.num == 13).unwrap();
        assert!(!crate::hooks::rel32_fits_atomic_block(s13.site_va + 1));
        m.poke(s13.site_va + 1, 0x0bad_0bad_u32);
        let phys: Vec<SitePatch> = patches
            .iter()
            .copied()
            .filter(|x| {
                l.substep_sites
                    .iter()
                    .any(|r| r.site_va == x.site && PHYSICS_GROUPS & r.group.bit() != 0)
            })
            .collect();
        let e = install_site_patches(&reg, &mut m, &phys).unwrap_err();
        assert_eq!(e.site, s13.site_va);
        assert!(matches!(e.error, Some(HookError::ForeignPatch { .. })));
        assert_eq!(
            e.rolled_back, 7,
            "#4, #5, #6, #7, #8, #11, #12 came before #13"
        );
        assert_eq!(reg.installed_count(), 1);
        assert!(reg.is_installed(HookId::VehicleCarStep));
        let u = reg.uninstall_all(&mut m);
        assert_eq!((u.restored, u.abandoned), (1, 0));
        m.poke(
            s13.site_va + 1,
            profiles::call_rel32(s13.site_va, s13.callee_va),
        );
        assert_eq!(snap(&m), before);
    }

    /// §36.36: the two-rate site set of the new form with every part
    /// coarse: the rows #6, #7, #8, #11, #12, #13, #14, #15, #19, the
    /// pre-pass links call `0x735ecc` and the pre-pass boxes call
    /// `0x735e29` (in the runtime's order) install as one group beside slot
    /// 37 and uninstall restores every byte; a foreign displacement at
    /// `0x735e29` found at install time rolls back the 10 before it.
    #[test]
    fn two_rate_part_sites_install_all_or_nothing_and_restore_every_byte() {
        use crate::substep_skip::SkipGroup as G;
        let p = &EA_APP_10_3_6_0;
        let mut m = synthetic::admit_image(p);
        let groups = G::Follow.bit()
            | G::Integrate.bit()
            | G::Cull.bit()
            | G::Prepass.bit()
            | G::LotFollow.bit()
            | G::LotMove.bit()
            | profiles::PREPASS_LINKS_BIT
            | profiles::PREPASS_BOXES_BIT;
        let req = AdmitRequest {
            car_step: true,
            car_step_sites: groups,
            ..AdmitRequest::default()
        };
        let t = resolve_targets(p, &m, &req);
        let sites = t.car_step_sites.unwrap().expect("pristine");
        let cs = t.car_step.unwrap().expect("pristine");
        assert_eq!(sites.groups, groups);
        let snap = |m: &SparseMemory| {
            let mut b = vec![0u8; 0x1900];
            assert!(m.read_bytes(0x0073_5000, &mut b));
            b
        };
        let before = snap(&m);
        let mut patches: Vec<SitePatch> = sites
            .rows()
            .map(|(i, r)| SitePatch {
                id: r.id,
                site: r.site_va,
                original: r.callee_va,
                stub: 0x1000_8000 + 0x10 * i as u32,
            })
            .collect();
        let nums: Vec<u8> = sites.rows().map(|(_, r)| r.num).collect();
        assert_eq!(nums, [6, 7, 8, 11, 12, 13, 14, 15, 19]);
        let (ls, lc) = sites.prepass_links;
        let (bs, bc) = sites.prepass_boxes;
        assert_eq!(
            (ls, lc, bs, bc),
            (0x0073_5ECC, 0x0072_E2C0, 0x0073_5E29, 0x0072_E2C0)
        );
        patches.push(SitePatch {
            id: HookId::HorizonLinks,
            site: ls,
            original: lc,
            stub: 0x1000_9000,
        });
        patches.push(SitePatch {
            id: HookId::HorizonBoxes,
            site: bs,
            original: bc,
            stub: 0x1000_9010,
        });
        let reg = HookRegistry::new();
        install_car_step(&reg, &mut m, &cs, CAR_STEP_STUB).unwrap();
        install_site_patches(&reg, &mut m, &patches).unwrap();
        assert_eq!(reg.installed_count(), 12);
        for x in &patches {
            let mut b = [0u8; 5];
            assert!(m.read_bytes(x.site, &mut b));
            assert_eq!(b[0], 0xE8);
            assert_eq!(
                u32::from_le_bytes([b[1], b[2], b[3], b[4]]),
                profiles::call_rel32(x.site, x.stub),
                "{:#x}",
                x.site
            );
            assert_eq!(reg.original(x.id), Some(x.original));
        }
        assert!(profiles::resolve_car_step_sites(p, &m, groups).is_err());
        let u = reg.uninstall_all(&mut m);
        assert_eq!((u.restored, u.abandoned), (12, 0));
        assert_eq!(snap(&m), before, "byte-exact restore");
        assert!(profiles::resolve_car_step_sites(p, &m, groups).is_ok());

        // Another tool takes 0x735e29 after resolve: the 10 sites before
        // it roll back, newest first; slot 37 stays ours.
        let reg = HookRegistry::new();
        install_car_step(&reg, &mut m, &cs, CAR_STEP_STUB).unwrap();
        m.poke(bs + 1, 0x0bad_0bad_u32);
        let e = install_site_patches(&reg, &mut m, &patches).unwrap_err();
        assert_eq!(e.site, bs);
        assert!(matches!(e.error, Some(HookError::ForeignPatch { .. })));
        assert_eq!(e.rolled_back, 10);
        assert_eq!(reg.installed_count(), 1);
        let u = reg.uninstall_all(&mut m);
        assert_eq!((u.restored, u.abandoned), (1, 0));
        m.poke(bs + 1, profiles::call_rel32(bs, bc));
        assert_eq!(snap(&m), before);
    }

    /// §36.39: the two-rate site set of a class list with the pre-pass by
    /// class (`walk,lanes`): the rows #7, #8, #12, #13, #19, the pre-pass
    /// links call `0x735ecc`, the stop-line walk call `0x73602b` and the
    /// lane-pass call `0x73604c` (straddling) install as one group beside
    /// slot 37 and uninstall restores every byte; a foreign displacement
    /// at `0x73604c` found at install time rolls back the 7 before it.
    #[test]
    fn two_rate_prepass_sites_install_all_or_nothing_and_restore_every_byte() {
        use crate::substep_skip::SkipGroup as G;
        let p = &EA_APP_10_3_6_0;
        let mut m = synthetic::admit_image(p);
        let groups = G::Follow.bit()
            | G::Integrate.bit()
            | G::Cull.bit()
            | profiles::PREPASS_LINKS_BIT
            | profiles::PREPASS_WALK_BIT
            | profiles::PREPASS_LANES_BIT;
        let req = AdmitRequest {
            car_step: true,
            car_step_sites: groups,
            ..AdmitRequest::default()
        };
        let t = resolve_targets(p, &m, &req);
        let sites = t.car_step_sites.unwrap().expect("pristine");
        let cs = t.car_step.unwrap().expect("pristine");
        assert_eq!(sites.groups, groups);
        let snap = |m: &SparseMemory| {
            let mut b = vec![0u8; 0x1900];
            assert!(m.read_bytes(0x0073_5000, &mut b));
            b
        };
        let before = snap(&m);
        let mut patches: Vec<SitePatch> = sites
            .rows()
            .map(|(i, r)| SitePatch {
                id: r.id,
                site: r.site_va,
                original: r.callee_va,
                stub: 0x1000_8000 + 0x10 * i as u32,
            })
            .collect();
        let nums: Vec<u8> = sites.rows().map(|(_, r)| r.num).collect();
        assert_eq!(nums, [7, 8, 12, 13, 19]);
        let (ls, lc) = sites.prepass_links;
        let (ws, wc) = sites.prepass_walk;
        let (ns, nc) = sites.prepass_lanes;
        assert_eq!(
            (ls, lc, ws, wc, ns, nc),
            (
                0x0073_5ECC,
                0x0072_E2C0,
                0x0073_602B,
                0x0072_FBC0,
                0x0073_604C,
                0x0073_4B80
            )
        );
        for (id, site, original, stub) in [
            (HookId::HorizonLinks, ls, lc, 0x1000_9000),
            (HookId::HorizonStopLinks, ws, wc, 0x1000_9010),
            (HookId::TwoRateLanePass, ns, nc, 0x1000_9020),
        ] {
            patches.push(SitePatch {
                id,
                site,
                original,
                stub,
            });
        }
        let reg = HookRegistry::new();
        install_car_step(&reg, &mut m, &cs, CAR_STEP_STUB).unwrap();
        install_site_patches(&reg, &mut m, &patches).unwrap();
        assert_eq!(reg.installed_count(), 9);
        for x in &patches {
            let mut b = [0u8; 5];
            assert!(m.read_bytes(x.site, &mut b));
            assert_eq!(b[0], 0xE8);
            assert_eq!(
                u32::from_le_bytes([b[1], b[2], b[3], b[4]]),
                profiles::call_rel32(x.site, x.stub),
                "{:#x}",
                x.site
            );
            assert_eq!(reg.original(x.id), Some(x.original));
        }
        // A second resolve sees our patches: fail closed.
        assert!(profiles::resolve_car_step_sites(p, &m, groups).is_err());
        let u = reg.uninstall_all(&mut m);
        assert_eq!((u.restored, u.abandoned), (9, 0));
        assert_eq!(snap(&m), before, "byte-exact restore");
        assert!(profiles::resolve_car_step_sites(p, &m, groups).is_ok());

        // Another tool takes 0x73604c after resolve: the 7 sites before it
        // roll back, newest first; slot 37 stays ours.
        let reg = HookRegistry::new();
        install_car_step(&reg, &mut m, &cs, CAR_STEP_STUB).unwrap();
        m.poke(ns + 1, 0x0bad_0bad_u32);
        let e = install_site_patches(&reg, &mut m, &patches).unwrap_err();
        assert_eq!(e.site, ns);
        assert!(matches!(e.error, Some(HookError::ForeignPatch { .. })));
        assert_eq!(e.rolled_back, 7);
        assert_eq!(reg.installed_count(), 1);
        let u = reg.uninstall_all(&mut m);
        assert_eq!((u.restored, u.abandoned), (1, 0));
        m.poke(ns + 1, profiles::call_rel32(ns, nc));
        assert_eq!(snap(&m), before);
    }

    /// §36.21: the leader-gap site is resolved only when asked, installs
    /// as one `E8` redirect beside the car step and the sub-step sites,
    /// is refused on a second install and after a foreign patch, and
    /// uninstall restores every byte.
    #[test]
    fn leader_credit_site_installs_and_restores_every_byte() {
        let p = &EA_APP_10_3_6_0;
        let mut m = synthetic::admit_image(p);
        let none = resolve_targets(p, &m, &AdmitRequest::default());
        assert!(none.leader_credit.is_none(), "not requested");
        let req = AdmitRequest {
            car_step: true,
            car_step_sites: crate::substep_skip::ALL_GROUPS,
            leader_credit: true,
            ..AdmitRequest::default()
        };
        let t = resolve_targets(p, &m, &req);
        let lc = t.leader_credit.unwrap().expect("pristine");
        let cs = t.car_step.unwrap().expect("pristine");
        let sites = t.car_step_sites.unwrap().expect("pristine");
        let snap = |m: &SparseMemory| {
            let mut b = vec![0u8; 0x1900];
            assert!(m.read_bytes(0x0073_5000, &mut b));
            let mut c = vec![0u8; 16];
            assert!(m.read_bytes(0x0071_f170, &mut c[..7]));
            (b, c)
        };
        let before = snap(&m);
        let reg = HookRegistry::new();
        const STUB: u32 = 0x1000_9000;
        install_car_step(&reg, &mut m, &cs, CAR_STEP_STUB).unwrap();
        let patches: Vec<SitePatch> = sites
            .rows()
            .map(|(i, r)| SitePatch {
                id: r.id,
                site: r.site_va,
                original: r.callee_va,
                stub: 0x1000_8000 + 0x10 * i as u32,
            })
            .collect();
        install_site_patches(&reg, &mut m, &patches).unwrap();
        install_leader_credit(&reg, &mut m, &lc, STUB).unwrap();
        assert_eq!(reg.installed_count(), 16);
        let mut b = [0u8; 5];
        assert!(m.read_bytes(0x0073_557a, &mut b));
        assert_eq!(b[0], 0xE8);
        assert_eq!(
            u32::from_le_bytes([b[1], b[2], b[3], b[4]]),
            profiles::call_rel32(0x0073_557a, STUB)
        );
        assert_eq!(reg.original(HookId::LeaderGap), Some(0x0071_f170));
        assert!(profiles::resolve_leader_credit(p, &m).is_err(), "ours now");
        assert_eq!(
            install_leader_credit(&reg, &mut m, &lc, STUB),
            Err(HookError::AlreadyOwned(HookId::LeaderGap))
        );
        let u = reg.uninstall_all(&mut m);
        assert_eq!((u.restored, u.abandoned), (16, 0));
        assert_eq!(snap(&m), before, "byte-exact restore");
        assert!(profiles::resolve_leader_credit(p, &m).is_ok());
        // Another tool patched the call after resolve: refused, untouched.
        m.poke(0x0073_557b, 0x0bad_0bad_u32);
        let reg = HookRegistry::new();
        assert!(matches!(
            install_leader_credit(&reg, &mut m, &lc, STUB),
            Err(HookError::ForeignPatch { .. })
        ));
        assert_eq!(reg.installed_count(), 0);
        let mut b = [0u8; 4];
        assert!(m.read_bytes(0x0073_557b, &mut b));
        assert_eq!(u32::from_le_bytes(b), 0x0bad_0bad);
    }

    /// §36.41: the delay-count sites are resolved only when asked, install
    /// all-or-nothing beside slot 37, the sub-step sites without #6, the
    /// leader gap, the crossing call and the head release; #6 owned by the
    /// car-step table fails closed on the first site; a foreign patch on the
    /// last site rolls the others back; restore is byte-exact.
    #[test]
    fn delay_count_sites_install_all_or_nothing_and_restore_every_byte() {
        use crate::delay_count::SITES;
        let p = &EA_APP_10_3_6_0;
        let mut m = synthetic::admit_image(p);
        let none = resolve_targets(p, &m, &AdmitRequest::default());
        assert!(none.delay_count.is_none(), "not requested");
        let no_pre =
            crate::substep_skip::ALL_GROUPS & !crate::substep_skip::SkipGroup::Prepass.bit();
        let req = AdmitRequest {
            car_step: true,
            car_step_sites: crate::substep_skip::ALL_GROUPS,
            leader_credit: true,
            crossing: true,
            head_release: true,
            delay_count: true,
            ..AdmitRequest::default()
        };
        let t = resolve_targets(p, &m, &req);
        let dc = t.delay_count.unwrap().expect("pristine");
        assert_eq!(dc.sites, &profiles::DELAY_SITES[..]);
        let cs = t.car_step.unwrap().expect("pristine");
        let sites = t.car_step_sites.unwrap().expect("pristine");
        let snap = |m: &SparseMemory| {
            let mut out = Vec::new();
            for x in &profiles::DELAY_SITES {
                let mut b = [0u8; 5];
                assert!(m.read_bytes(x.site_va, &mut b), "{}", x.what);
                out.extend_from_slice(&b);
            }
            out
        };
        let before = snap(&m);
        let stubs: [u32; SITES] = core::array::from_fn(|i| 0x1000_d000 + 0x40 * i as u32);
        // #6 owned by the car-step table: the first site fails, nothing
        // of ours stays.
        let reg = HookRegistry::new();
        install_car_step(&reg, &mut m, &cs, CAR_STEP_STUB).unwrap();
        let rows = |mask: u32| -> Vec<SitePatch> {
            sites
                .rows()
                .filter(|(_, r)| r.group.bit() & mask != 0)
                .map(|(i, r)| SitePatch {
                    id: r.id,
                    site: r.site_va,
                    original: r.callee_va,
                    stub: 0x1000_8000 + 0x10 * i as u32,
                })
                .collect()
        };
        install_site_patches(&reg, &mut m, &rows(crate::substep_skip::ALL_GROUPS)).unwrap();
        let n0 = reg.installed_count();
        let e = install_delay_count(&reg, &mut m, &dc, &stubs, crate::delay_count::MASK_ALL)
            .unwrap_err();
        assert_eq!(e.site, 0x0073_60b7);
        assert_eq!(e.rolled_back, 0);
        assert!(matches!(
            e.error,
            Some(HookError::AlreadyOwned(HookId::SubstepPrepass))
        ));
        assert_eq!(reg.installed_count(), n0);
        let u = reg.uninstall_all(&mut m);
        assert_eq!(u.abandoned, 0);
        // Without #6 in the car-step table: every site installs.
        let reg = HookRegistry::new();
        install_car_step(&reg, &mut m, &cs, CAR_STEP_STUB).unwrap();
        install_site_patches(&reg, &mut m, &rows(no_pre)).unwrap();
        install_leader_credit(
            &reg,
            &mut m,
            &t.leader_credit.unwrap().unwrap(),
            0x1000_9000,
        )
        .unwrap();
        install_crossing(&reg, &mut m, &t.crossing.unwrap().unwrap(), 0x1000_b000).unwrap();
        install_head_release(
            &reg,
            &mut m,
            &t.head_release.unwrap().unwrap(),
            [0x1000_c000, 0x1000_c100, 0x1000_c200],
        )
        .unwrap();
        let n1 = reg.installed_count();
        install_delay_count(&reg, &mut m, &dc, &stubs, crate::delay_count::MASK_ALL).unwrap();
        assert_eq!(reg.installed_count(), n1 + SITES);
        for (x, stub) in profiles::DELAY_SITES.iter().zip(stubs) {
            let mut b = [0u8; 5];
            assert!(m.read_bytes(x.site_va, &mut b));
            assert_eq!(b[0], 0xE8);
            assert_eq!(
                u32::from_le_bytes([b[1], b[2], b[3], b[4]]),
                profiles::call_rel32(x.site_va, stub),
                "{}",
                x.what
            );
            assert_eq!(reg.original(x.id), Some(x.callee_va), "{}", x.what);
        }
        assert!(profiles::resolve_delay_count(p, &m).is_err(), "ours now");
        let u = reg.uninstall_all(&mut m);
        assert_eq!((u.restored, u.abandoned), (n1 as u32 + SITES as u32, 0));
        assert_eq!(snap(&m), before, "byte-exact restore");
        assert!(profiles::resolve_delay_count(p, &m).is_ok());
        // Another tool patched the last site after resolve: the others are
        // rolled back, the foreign bytes stay.
        let last = profiles::DELAY_SITES[SITES - 1];
        m.poke(last.site_va + 1, 0x0bad_0bad_u32);
        let reg = HookRegistry::new();
        let e = install_delay_count(&reg, &mut m, &dc, &stubs, crate::delay_count::MASK_ALL)
            .unwrap_err();
        assert_eq!((e.site, e.rolled_back), (last.site_va, SITES as u32 - 1));
        assert!(matches!(e.error, Some(HookError::ForeignPatch { .. })));
        assert_eq!(reg.installed_count(), 0);
        m.poke(
            last.site_va + 1,
            profiles::call_rel32(last.site_va, last.callee_va),
        );
        assert_eq!(snap(&m), before, "the rollback restored every byte");
    }

    /// §36.42: with only the micro step the delay table installs just
    /// `0x733ada` (beside the car-step table's #6, which the full table
    /// refuses), the micro step its R2 `0x73452c`; both restore byte-exact.
    /// §36.43: the late-admission mask installs the exitClear group.
    #[test]
    fn delay_sites_install_by_mask_and_micro_step_r2() {
        use crate::delay_count::{MASK_LATE, MASK_MICRO, SITES, Site};
        let p = &EA_APP_10_3_6_0;
        let mut m = synthetic::admit_image(p);
        let none = resolve_targets(p, &m, &AdmitRequest::default());
        assert!(none.micro_step.is_none(), "not requested");
        let req = AdmitRequest {
            car_step: true,
            car_step_sites: crate::substep_skip::ALL_GROUPS,
            delay_count: true,
            micro_step: true,
            ..AdmitRequest::default()
        };
        let t = resolve_targets(p, &m, &req);
        let dc = t.delay_count.unwrap().expect("pristine");
        let mr = t.micro_step.unwrap().expect("pristine");
        assert_eq!(mr.sites, &profiles::MICRO_SITES[..1]);
        let cs = t.car_step.unwrap().expect("pristine");
        let sites = t.car_step_sites.unwrap().expect("pristine");
        let snap = |m: &SparseMemory| {
            let mut out = Vec::new();
            for x in profiles::DELAY_SITES.iter().chain(&profiles::MICRO_SITES) {
                let mut b = [0u8; 5];
                assert!(m.read_bytes(x.site_va, &mut b), "{}", x.what);
                out.extend_from_slice(&b);
            }
            out
        };
        let before = snap(&m);
        let stubs: [u32; SITES] = core::array::from_fn(|i| 0x1000_d000 + 0x40 * i as u32);
        let reg = HookRegistry::new();
        install_car_step(&reg, &mut m, &cs, CAR_STEP_STUB).unwrap();
        let rows: Vec<SitePatch> = sites
            .rows()
            .map(|(i, r)| SitePatch {
                id: r.id,
                site: r.site_va,
                original: r.callee_va,
                stub: 0x1000_8000 + 0x10 * i as u32,
            })
            .collect();
        install_site_patches(&reg, &mut m, &rows).unwrap();
        let n0 = reg.installed_count();
        install_delay_count(&reg, &mut m, &dc, &stubs, MASK_MICRO).unwrap();
        assert_eq!(reg.installed_count(), n0 + 1, "0x733ada alone");
        let mv = profiles::DELAY_SITES[Site::Move as usize];
        assert_eq!(reg.original(mv.id), Some(mv.callee_va));
        assert_eq!(reg.original(HookId::DelayExitLane), None);
        install_micro_step(&reg, &mut m, &mr, &[0x1000_f000], 0).unwrap();
        assert_eq!(reg.installed_count(), n0 + 2);
        let r2 = profiles::MICRO_SITES[0];
        let mut b = [0u8; 5];
        assert!(m.read_bytes(r2.site_va, &mut b));
        assert_eq!(
            u32::from_le_bytes([b[1], b[2], b[3], b[4]]),
            profiles::call_rel32(r2.site_va, 0x1000_f000)
        );
        assert!(
            profiles::resolve_micro_step(p, &m, false).is_err(),
            "ours now"
        );
        // A second install of R2 is refused.
        assert!(install_micro_step(&reg, &mut m, &mr, &[0x1000_f000], 0).is_err());
        let u = reg.uninstall_all(&mut m);
        assert_eq!(u.abandoned, 0);
        assert_eq!(snap(&m), before, "byte-exact restore");
        // The late-admission group: the four exitClear calls, the box loop
        // and the merge call; with the micro step too.
        let reg = HookRegistry::new();
        install_delay_count(&reg, &mut m, &dc, &stubs, MASK_LATE | MASK_MICRO).unwrap();
        assert_eq!(reg.installed_count(), 7);
        for s in [
            Site::Merge,
            Site::Move,
            Site::ExitPre,
            Site::ExitTurn,
            Site::ExitAllway,
            Site::ExitStop,
            Site::ExitLane,
        ] {
            let x = profiles::DELAY_SITES[s as usize];
            assert_eq!(reg.original(x.id), Some(x.callee_va), "{}", x.what);
        }
        let _ = reg.uninstall_all(&mut m);
        assert_eq!(snap(&m), before);
        // The horizon option: R2 and R3 (`0x735ecc`), both restored.
        let req = AdmitRequest {
            micro_step_horizon: true,
            ..req
        };
        let mh = resolve_targets(p, &m, &req)
            .micro_step
            .unwrap()
            .expect("pristine");
        assert_eq!((mh.sites.len(), mh.find_va), (2, 0x0072_32D0));
        let reg = HookRegistry::new();
        install_micro_step(&reg, &mut m, &mh, &[0x1000_f000, 0x1000_f100], 0).unwrap();
        assert_eq!(reg.installed_count(), 2);
        assert_eq!(reg.original(HookId::MicroHorizon), Some(0x0072_E2C0));
        let _ = reg.uninstall_all(&mut m);
        assert_eq!(snap(&m), before);
        // §36.56 `unblock`: R2 and the three arc calls to the one arc stub,
        // with the walk's exitClear call 0x730051 of the delay table (the
        // stub the delay count and the late admission share); all restored
        // byte for byte; a second install is refused; a foreign
        // displacement at the last arc site rolls the others back.
        let req = AdmitRequest {
            micro_step_unblock: true,
            ..req
        };
        let mu = resolve_targets(p, &m, &req)
            .micro_step
            .unwrap()
            .expect("pristine");
        assert_eq!(mu.arcs, &profiles::UNBLOCK_SITES[..]);
        let arcs = |m: &SparseMemory| {
            let mut out = Vec::new();
            for x in &profiles::UNBLOCK_SITES {
                let mut b = [0u8; 5];
                assert!(m.read_bytes(x.site_va, &mut b));
                out.extend_from_slice(&b);
            }
            out
        };
        let arcs0 = arcs(&m);
        let reg = HookRegistry::new();
        install_delay_count(
            &reg,
            &mut m,
            &dc,
            &stubs,
            MASK_MICRO | (1 << Site::ExitPre as u32),
        )
        .unwrap();
        install_micro_step(&reg, &mut m, &mu, &[0x1000_f000, 0x1000_f100], 0x1000_f200).unwrap();
        assert_eq!(reg.installed_count(), 2 + 2 + profiles::UNBLOCK_SITES.len());
        for x in &profiles::UNBLOCK_SITES {
            assert_eq!(reg.original(x.id), Some(0x006C_6810), "{}", x.what);
            let mut b = [0u8; 5];
            assert!(m.read_bytes(x.site_va, &mut b));
            assert_eq!(
                u32::from_le_bytes([b[1], b[2], b[3], b[4]]),
                profiles::call_rel32(x.site_va, 0x1000_f200)
            );
        }
        assert_eq!(reg.original(HookId::DelayExitPre), Some(0x0072_BD10));
        assert!(install_micro_step(&reg, &mut m, &mu, &[0x1000_f000], 0x1000_f200).is_err());
        let _ = reg.uninstall_all(&mut m);
        assert_eq!((snap(&m), arcs(&m)), (before.clone(), arcs0.clone()));
        let last = profiles::UNBLOCK_SITES[2].site_va;
        let mut m2 = m.clone();
        m2.poke(last + 1, 0x1234_5678u32);
        let reg = HookRegistry::new();
        let e = install_micro_step(&reg, &mut m2, &mu, &[0x1000_f000, 0x1000_f100], 0x1000_f200)
            .unwrap_err();
        assert_eq!((e.site, e.rolled_back), (last, 4));
        assert_eq!(reg.installed_count(), 0);
        assert_eq!(snap(&m2), before);
    }

    /// §36.37: the three head-release sites are resolved only when asked,
    /// install all-or-nothing beside slot 37, the 14 sub-step sites, the
    /// leader-gap call, the horizon stop-line readers (which redirect the
    /// call OF the walk, not inside it) and the crossing call; a second
    /// install is refused; uninstall restores every byte; a foreign
    /// displacement at the last (straddling) site rolls back the two before
    /// it and leaves the foreign bytes alone.
    /// §36.46 C: the look-ahead probe installs alone at `0x735547`, beside
    /// the leader credit's `0x73557a` and the micro step's sites, and
    /// restores byte-exact; a second install is refused.
    #[test]
    fn lookahead_probe_installs_beside_the_leader_credit() {
        let p = &EA_APP_10_3_6_0;
        let mut m = synthetic::admit_image(p);
        assert!(
            resolve_targets(p, &m, &AdmitRequest::default())
                .lookahead
                .is_none()
        );
        let req = AdmitRequest {
            lookahead: true,
            leader_credit: true,
            delay_count: true,
            micro_step: true,
            ..AdmitRequest::default()
        };
        let t = resolve_targets(p, &m, &req);
        let la = t.lookahead.unwrap().expect("pristine");
        let lc = t.leader_credit.unwrap().expect("pristine");
        let mr = t.micro_step.unwrap().expect("pristine");
        let site = profiles::LOOKAHEAD_SITE;
        let snap = |m: &SparseMemory| {
            let mut out = Vec::new();
            for va in [site.site_va, 0x0073_557a, profiles::MICRO_SITES[0].site_va] {
                let mut b = [0u8; 5];
                assert!(m.read_bytes(va, &mut b));
                out.extend_from_slice(&b);
            }
            out
        };
        let before = snap(&m);
        let reg = HookRegistry::new();
        install_leader_credit(&reg, &mut m, &lc, 0x1000_c000).unwrap();
        install_micro_step(&reg, &mut m, &mr, &[0x1000_f000], 0).unwrap();
        install_lookahead(&reg, &mut m, &la, 0x1000_e000).unwrap();
        assert_eq!(reg.installed_count(), 3);
        assert_eq!(reg.original(HookId::LookaheadProbe), Some(0x0073_0fb0));
        let mut b = [0u8; 5];
        assert!(m.read_bytes(site.site_va, &mut b));
        assert_eq!(
            u32::from_le_bytes([b[1], b[2], b[3], b[4]]),
            profiles::call_rel32(site.site_va, 0x1000_e000)
        );
        assert!(profiles::resolve_lookahead(p, &m).is_err(), "ours now");
        assert!(install_lookahead(&reg, &mut m, &la, 0x1000_e000).is_err());
        let u = reg.uninstall_all(&mut m);
        assert_eq!(u.abandoned, 0);
        assert_eq!(snap(&m), before, "byte-exact restore");
        // Alone.
        let reg = HookRegistry::new();
        install_lookahead(&reg, &mut m, &la, 0x1000_e000).unwrap();
        assert_eq!(reg.installed_count(), 1);
        let _ = reg.uninstall_all(&mut m);
        assert_eq!(snap(&m), before);
    }

    #[test]
    fn head_release_sites_install_all_or_nothing_and_restore_every_byte() {
        let p = &EA_APP_10_3_6_0;
        let mut m = synthetic::admit_image(p);
        let none = resolve_targets(p, &m, &AdmitRequest::default());
        assert!(none.head_release.is_none(), "not requested");
        let req = AdmitRequest {
            car_step: true,
            car_step_sites: crate::substep_skip::ALL_GROUPS,
            leader_credit: true,
            horizon: true,
            crossing: true,
            head_release: true,
            ..AdmitRequest::default()
        };
        let t = resolve_targets(p, &m, &req);
        let hr = t.head_release.unwrap().expect("pristine");
        let hz = t.horizon.unwrap().expect("pristine");
        let cr = t.crossing.unwrap().expect("pristine");
        let lc = t.leader_credit.unwrap().expect("pristine");
        let cs = t.car_step.unwrap().expect("pristine");
        let sites = t.car_step_sites.unwrap().expect("pristine");
        let snap = |m: &SparseMemory| {
            let mut b = vec![0u8; 0x2100];
            assert!(m.read_bytes(0x0073_0000, &mut b[..0x300]));
            assert!(m.read_bytes(0x0073_4000, &mut b[0x300..]));
            b
        };
        let before = snap(&m);
        let reg = HookRegistry::new();
        install_car_step(&reg, &mut m, &cs, CAR_STEP_STUB).unwrap();
        let patches: Vec<SitePatch> = sites
            .rows()
            .map(|(i, r)| SitePatch {
                id: r.id,
                site: r.site_va,
                original: r.callee_va,
                stub: 0x1000_8000 + 0x10 * i as u32,
            })
            .collect();
        install_site_patches(&reg, &mut m, &patches).unwrap();
        install_leader_credit(&reg, &mut m, &lc, 0x1000_9000).unwrap();
        let got = install_horizon(
            &reg,
            &mut m,
            &hz,
            0b1100,
            [
                0x1000_a000,
                0x1000_a100,
                0x1000_a200,
                0x1000_a300,
                0x1000_a400,
            ],
        );
        assert_eq!(got[2], ReaderInstall::Installed);
        assert_eq!(got[3], ReaderInstall::Installed);
        install_crossing(&reg, &mut m, &cr, 0x1000_b000).unwrap();
        let n0 = reg.installed_count();
        assert_eq!(n0, 16 + 2 + 1);
        const STUBS: [u32; 3] = [0x1000_c000, 0x1000_c100, 0x1000_c200];
        install_head_release(&reg, &mut m, &hr, STUBS).unwrap();
        assert_eq!(reg.installed_count(), n0 + 3);
        for ((site, callee, id), stub) in [
            (0x0073_0176u32, 0x006c_74a0u32, HookId::HeadReleaseStop),
            (0x0073_018b, 0x006c_72e0, HookId::HeadReleaseCtype),
            (0x0073_01ae, 0x0072_f9c0, HookId::HeadReleaseTurn),
        ]
        .into_iter()
        .zip(STUBS)
        {
            let mut b = [0u8; 5];
            assert!(m.read_bytes(site, &mut b));
            assert_eq!(b[0], 0xE8);
            assert_eq!(
                u32::from_le_bytes([b[1], b[2], b[3], b[4]]),
                profiles::call_rel32(site, stub),
                "{site:#x}"
            );
            assert_eq!(reg.original(id), Some(callee));
        }
        assert!(profiles::resolve_head_release(p, &m).is_err(), "ours now");
        assert!(matches!(
            install_head_release(&reg, &mut m, &hr, STUBS),
            Err(GroupError {
                site: 0x0073_0176,
                error: Some(HookError::AlreadyOwned(HookId::HeadReleaseStop)),
                rolled_back: 0
            })
        ));
        let u = reg.uninstall_all(&mut m);
        assert_eq!((u.restored, u.abandoned), (n0 as u32 + 3, 0));
        assert_eq!(snap(&m), before, "byte-exact restore");
        assert!(profiles::resolve_head_release(p, &m).is_ok());
        // Another tool patched the last site after resolve: the first two
        // are rolled back, the foreign bytes stay.
        m.poke(0x0073_01af, 0x0bad_0bad_u32);
        let reg = HookRegistry::new();
        let e = install_head_release(&reg, &mut m, &hr, STUBS).unwrap_err();
        assert_eq!((e.site, e.rolled_back), (0x0073_01ae, 2));
        assert!(matches!(e.error, Some(HookError::ForeignPatch { .. })));
        assert_eq!(reg.installed_count(), 0);
        let mut b = [0u8; 4];
        assert!(m.read_bytes(0x0073_01af, &mut b));
        assert_eq!(u32::from_le_bytes(b), 0x0bad_0bad);
        m.poke(0x0073_01af, profiles::call_rel32(0x0073_01ae, 0x0072_f9c0));
        assert_eq!(snap(&m), before, "the rollback restored every byte");
    }

    /// §36.52: the watch mode of `redline` patches the stop query
    /// `0x730176` alone; `0x73018b` / `0x7301ae` keep their bytes; the
    /// restore is byte-exact; a foreign patch at the site fails closed.
    #[test]
    fn head_release_watch_installs_the_stop_query_alone() {
        let p = &EA_APP_10_3_6_0;
        let mut m = synthetic::admit_image(p);
        let req = AdmitRequest {
            head_release: true,
            ..AdmitRequest::default()
        };
        let hr = resolve_targets(p, &m, &req)
            .head_release
            .unwrap()
            .expect("pristine");
        let snap = |m: &SparseMemory| {
            let mut b = vec![0u8; 0x300];
            assert!(m.read_bytes(0x0073_0000, &mut b));
            b
        };
        let before = snap(&m);
        let reg = HookRegistry::new();
        const STUBS: [u32; 3] = [0x1000_c000, 0x1000_c100, 0x1000_c200];
        install_head_release_watch(&reg, &mut m, &hr, STUBS).unwrap();
        assert_eq!(reg.installed_count(), 1);
        let mut b = [0u8; 5];
        assert!(m.read_bytes(0x0073_0176, &mut b));
        assert_eq!(
            u32::from_le_bytes([b[1], b[2], b[3], b[4]]),
            profiles::call_rel32(0x0073_0176, STUBS[0])
        );
        assert_eq!(reg.original(HookId::HeadReleaseStop), Some(0x006c_74a0));
        for (site, callee) in [(0x0073_018bu32, 0x006c_72e0u32), (0x0073_01ae, 0x0072_f9c0)] {
            assert!(m.read_bytes(site, &mut b));
            assert_eq!(
                (b[0], u32::from_le_bytes([b[1], b[2], b[3], b[4]])),
                (0xE8, profiles::call_rel32(site, callee)),
                "{site:#x} untouched"
            );
        }
        let u = reg.uninstall_all(&mut m);
        assert_eq!((u.restored, u.abandoned), (1, 0));
        assert_eq!(snap(&m), before, "byte-exact restore");
        m.poke(0x0073_0177, 0x0bad_0bad_u32);
        let reg = HookRegistry::new();
        let e = install_head_release_watch(&reg, &mut m, &hr, STUBS).unwrap_err();
        assert_eq!((e.site, e.rolled_back), (0x0073_0176, 0));
        assert_eq!(reg.installed_count(), 0);
    }

    /// §36.23: the horizon readers and the crossing site are resolved only
    /// when asked; the requested readers install each all-or-nothing beside
    /// slot 37, the 14 sub-step sites and the leader-gap call; uninstall
    /// restores every byte; a reader whose site fails rolls back only its
    /// own sites, and an unverified reader patches nothing while the others
    /// install.
    #[test]
    fn horizon_readers_install_per_reader_and_restore_every_byte() {
        let p = &EA_APP_10_3_6_0;
        let mut m = synthetic::admit_image(p);
        let none = resolve_targets(p, &m, &AdmitRequest::default());
        assert!(
            none.horizon.is_none() && none.crossing.is_none(),
            "not requested"
        );
        let req = AdmitRequest {
            car_step: true,
            car_step_sites: crate::substep_skip::ALL_GROUPS,
            leader_credit: true,
            horizon: true,
            crossing: true,
            ..AdmitRequest::default()
        };
        let t = resolve_targets(p, &m, &req);
        let hz = t.horizon.unwrap().expect("pristine");
        let cr = t.crossing.unwrap().expect("pristine");
        let lc = t.leader_credit.unwrap().expect("pristine");
        let cs = t.car_step.unwrap().expect("pristine");
        let sites = t.car_step_sites.unwrap().expect("pristine");
        let snap = |m: &SparseMemory| {
            let mut b = vec![0u8; 0x2100];
            assert!(m.read_bytes(0x0073_4000, &mut b));
            b
        };
        let before = snap(&m);
        let reg = HookRegistry::new();
        const STUBS: [u32; 5] = [
            0x1000_a000,
            0x1000_a100,
            0x1000_a200,
            0x1000_a300,
            0x1000_a400,
        ];
        install_car_step(&reg, &mut m, &cs, CAR_STEP_STUB).unwrap();
        let patches: Vec<SitePatch> = sites
            .rows()
            .map(|(i, r)| SitePatch {
                id: r.id,
                site: r.site_va,
                original: r.callee_va,
                stub: 0x1000_8000 + 0x10 * i as u32,
            })
            .collect();
        install_site_patches(&reg, &mut m, &patches).unwrap();
        install_leader_credit(&reg, &mut m, &lc, 0x1000_9000).unwrap();
        // Readers curve, stopline and stopline_box (all is exclusive).
        let got = install_horizon(&reg, &mut m, &hz, 0b1110, STUBS);
        assert_eq!(
            got,
            [
                ReaderInstall::NotRequested,
                ReaderInstall::Installed,
                ReaderInstall::Installed,
                ReaderInstall::Installed
            ]
        );
        install_crossing(&reg, &mut m, &cr, 0x1000_b000).unwrap();
        assert_eq!(reg.installed_count(), 16 + 3 + 1);
        for (site, stub) in [
            (0x0073_5be5u32, STUBS[2]),
            (0x0073_602b, STUBS[3]),
            (0x0073_5f61, STUBS[4]),
            (0x0073_478f, 0x1000_b000),
        ] {
            let mut b = [0u8; 5];
            assert!(m.read_bytes(site, &mut b));
            assert_eq!(b[0], 0xE8);
            assert_eq!(
                u32::from_le_bytes([b[1], b[2], b[3], b[4]]),
                profiles::call_rel32(site, stub),
                "{site:#x}"
            );
        }
        assert_eq!(reg.original(HookId::HorizonCurve), Some(0x0071_f530));
        assert_eq!(reg.original(HookId::HorizonStopLinks), Some(0x0072_fbc0));
        assert_eq!(reg.original(HookId::HorizonStopBoxes), Some(0x0072_fbc0));
        assert_eq!(reg.original(HookId::CrossingCount), Some(0x0071_f7f0));
        assert!(!reg.is_installed(HookId::HorizonBoxes));
        let u = reg.uninstall_all(&mut m);
        assert_eq!((u.restored, u.abandoned), (20, 0));
        assert_eq!(snap(&m), before, "byte-exact restore");
        // Stage 1 alone, on the restored image.
        let reg = HookRegistry::new();
        let got = install_horizon(&reg, &mut m, &hz, 0b0001, STUBS);
        assert_eq!(got[0], ReaderInstall::Installed);
        assert_eq!(reg.installed_count(), 2);
        assert_eq!(reg.uninstall_all(&mut m).restored, 2);
        assert_eq!(snap(&m), before);
        // A foreign patch of the straddling links site of `all` rolls back
        // its boxes site.
        m.poke(0x0073_5ecd, 0x0bad_0bad_u32);
        let reg = HookRegistry::new();
        let got = install_horizon(&reg, &mut m, &hz, 0b0001, STUBS);
        let ReaderInstall::Failed(e) = got[0] else {
            panic!("{got:?}");
        };
        assert_eq!((e.site, e.rolled_back), (0x0073_5ecc, 1));
        assert!(matches!(e.error, Some(HookError::ForeignPatch { .. })));
        assert_eq!(reg.installed_count(), 0);
        m.poke_slice(0x0073_5ecd, &before[0x1ecd..0x1ed1]);
        assert_eq!(snap(&m), before);
        // A foreign patch of the stopline site: that reader fails, curve
        // and stopline_box install.
        m.poke(0x0073_602c, 0x0bad_0bad_u32);
        let reg = HookRegistry::new();
        let got = install_horizon(&reg, &mut m, &hz, 0b1110, STUBS);
        assert_eq!(got[1], ReaderInstall::Installed);
        assert!(matches!(got[2], ReaderInstall::Failed(_)));
        assert_eq!(got[3], ReaderInstall::Installed);
        assert_eq!(reg.installed_count(), 2);
        assert_eq!(reg.uninstall_all(&mut m).restored, 2);
        m.poke_slice(0x0073_602c, &before[0x202c..0x2030]);
        // An unverified reader: nothing of it patched, the others install.
        let mut bad = hz;
        bad.readers[1] = Err(profiles::ResolveError::Incomplete(
            profiles::HORIZON_PROLOGUE_UNVERIFIED,
        ));
        let reg = HookRegistry::new();
        let got = install_horizon(&reg, &mut m, &bad, 0b0110, STUBS);
        assert!(matches!(got[1], ReaderInstall::Unverified(_)));
        assert_eq!(got[2], ReaderInstall::Installed);
        assert_eq!(reg.installed_count(), 1);
        assert_eq!(reg.uninstall_all(&mut m).restored, 1);
        assert_eq!(snap(&m), before);
    }

    /// §36.25: the group speed sampler rides on `all`, or redirects only
    /// `all`'s links site `0x735ecc` (sample-only) with the same
    /// verification; every combination restores byte-exact. The table of
    /// horizon + crossing hooks (crossing counter on) per reader set, with
    /// and without the sampler; then the refusals: `all` requested and
    /// failed, `all` unverified, a foreign patch on the links site (the
    /// other readers still install).
    #[test]
    fn group_sampler_rides_on_all_or_installs_the_links_site_alone() {
        let p = &EA_APP_10_3_6_0;
        let mut m = synthetic::admit_image(p);
        let req = AdmitRequest {
            horizon: true,
            crossing: true,
            ..AdmitRequest::default()
        };
        let t = resolve_targets(p, &m, &req);
        let hz = t.horizon.unwrap().expect("pristine");
        let cr = t.crossing.unwrap().expect("pristine");
        let snap = |m: &SparseMemory| {
            let mut b = vec![0u8; 0x2100];
            assert!(m.read_bytes(0x0073_4000, &mut b));
            b
        };
        let before = snap(&m);
        const STUBS: [u32; 5] = [
            0x1000_a000,
            0x1000_a100,
            0x1000_a200,
            0x1000_a300,
            0x1000_a400,
        ];
        let mask = |got: &[ReaderInstall; 4]| {
            (0..4).fold(0u32, |m, i| {
                m | (u32::from(got[i] == ReaderInstall::Installed) << i)
            })
        };
        // (readers, sampler, its outcome, horizon + crossing hooks).
        for (readers, sample, want, hooks) in [
            (0b0010u32, false, None, 2u32),
            (0b0010, true, Some(SamplerInstall::SampleOnly), 3),
            (0b0100, false, None, 2),
            (0b0100, true, Some(SamplerInstall::SampleOnly), 3),
            (0b0110, false, None, 3),
            (0b0110, true, Some(SamplerInstall::SampleOnly), 4),
            (0b0001, false, None, 3),
            (0b0001, true, Some(SamplerInstall::WithAll), 3),
        ] {
            let reg = HookRegistry::new();
            let got = install_horizon(&reg, &mut m, &hz, readers, STUBS);
            assert_eq!(mask(&got), readers, "{readers:#b}");
            if sample {
                let s = install_group_sampler(&reg, &mut m, &hz, readers, mask(&got), STUBS);
                assert_eq!(Some(s), want, "{readers:#b}");
            }
            install_crossing(&reg, &mut m, &cr, 0x1000_b000).unwrap();
            assert_eq!(reg.installed_count() as u32, hooks, "{readers:#b} {sample}");
            let links = sample || readers & 1 != 0;
            assert_eq!(reg.is_installed(HookId::HorizonLinks), links);
            assert_eq!(reg.is_installed(HookId::HorizonBoxes), readers & 1 != 0);
            if links {
                let mut b = [0u8; 5];
                assert!(m.read_bytes(0x0073_5ecc, &mut b));
                assert_eq!(b[0], 0xE8);
                assert_eq!(
                    u32::from_le_bytes([b[1], b[2], b[3], b[4]]),
                    profiles::call_rel32(0x0073_5ecc, STUBS[1]),
                    "links site -> the links stub"
                );
                assert_eq!(reg.original(HookId::HorizonLinks), Some(0x0072_e2c0));
            }
            let u = reg.uninstall_all(&mut m);
            assert_eq!(
                (u.restored, u.abandoned),
                (hooks, 0),
                "{readers:#b} {sample}"
            );
            assert_eq!(snap(&m), before, "byte-exact restore");
        }
        // `all` requested, its links site foreign-patched: `all` fails and
        // the sampler is refused with it; nothing patched.
        m.poke(0x0073_5ecd, 0x0bad_0bad_u32);
        let reg = HookRegistry::new();
        let got = install_horizon(&reg, &mut m, &hz, 0b0001, STUBS);
        assert!(matches!(got[0], ReaderInstall::Failed(_)));
        assert_eq!(
            install_group_sampler(&reg, &mut m, &hz, 0b0001, mask(&got), STUBS),
            SamplerInstall::AllRefused
        );
        assert_eq!(reg.installed_count(), 0);
        // The same foreign patch with `curve`: the sampler fails alone,
        // curve installs.
        let got = install_horizon(&reg, &mut m, &hz, 0b0010, STUBS);
        let s = install_group_sampler(&reg, &mut m, &hz, 0b0010, mask(&got), STUBS);
        let SamplerInstall::Failed(e) = s else {
            panic!("{s:?}");
        };
        assert_eq!((e.site, e.rolled_back), (0x0073_5ecc, 0));
        assert!(matches!(e.error, Some(HookError::ForeignPatch { .. })));
        assert_eq!(reg.installed_count(), 1);
        assert!(reg.is_installed(HookId::HorizonCurve));
        assert_eq!(reg.uninstall_all(&mut m).restored, 1);
        m.poke_slice(0x0073_5ecd, &before[0x1ecd..0x1ed1]);
        assert_eq!(snap(&m), before);
        // `all` unverified: the sampler patches nothing, curve installs.
        let mut bad = hz;
        bad.readers[0] = Err(profiles::ResolveError::Incomplete(
            profiles::HORIZON_PROLOGUE_UNVERIFIED,
        ));
        let reg = HookRegistry::new();
        let got = install_horizon(&reg, &mut m, &bad, 0b0010, STUBS);
        assert!(matches!(
            install_group_sampler(&reg, &mut m, &bad, 0b0010, mask(&got), STUBS),
            SamplerInstall::Unverified(_)
        ));
        assert_eq!(reg.installed_count(), 1);
        assert_eq!(reg.uninstall_all(&mut m).restored, 1);
        assert_eq!(snap(&m), before);
    }

    /// §36.19: the memo entries are resolved only when asked; the agent
    /// memo's four detours install all-or-nothing (erase and clear first,
    /// with 7 relocated bytes and byte +7 unchanged), next to the curve
    /// detour; uninstall restores every byte. A foreign patch found at
    /// install time rolls the group back and leaves the image exact.
    #[test]
    fn fast_step_detours_install_all_or_nothing_and_restore_every_byte() {
        use crate::hooks::{TRAMPOLINE_LEN, trampoline_bytes_len};
        let p = &EA_APP_10_3_6_0;
        let mut m = synthetic::admit_image(p);
        let none = resolve_targets(p, &m, &AdmitRequest::default());
        assert!(none.fast_agent.is_none() && none.fast_curve.is_none());
        let t = resolve_targets(
            p,
            &m,
            &AdmitRequest {
                fast_curve: true,
                ..AdmitRequest::default()
            },
        );
        assert!(t.fast_agent.is_none());
        let curve = t.fast_curve.unwrap().expect("pristine");
        let t = resolve_targets(
            p,
            &m,
            &AdmitRequest {
                fast_agent: true,
                ..AdmitRequest::default()
            },
        );
        let agent = t.fast_agent.unwrap().expect("pristine");
        const TRAMPS: u32 = 0x3000_0000;
        m.map(TRAMPS, vec![0xcc; 0x100]);
        let ids = [
            HookId::FastAgentErase,
            HookId::FastAgentClear,
            HookId::FastAgentFind,
            HookId::FastAgentIndex,
        ];
        let mut patches = Vec::new();
        for (i, ((e, orig), id)) in agent.entries().into_iter().zip(ids).enumerate() {
            let tramp = TRAMPS + 16 * i as u32;
            let len = usize::from(e.stolen);
            let tb = trampoline_bytes_len(tramp, e.va, orig, len).unwrap();
            assert!(m.write_bytes(tramp, &tb[..TRAMPOLINE_LEN]));
            patches.push(DetourPatch {
                id,
                entry_va: e.va,
                expected: orig,
                stolen: len,
                trampoline: tramp,
                stub: 0x1000_9000 + 0x40 * i as u32,
            });
        }
        let snap = |m: &SparseMemory| {
            patches
                .iter()
                .map(|x| {
                    let mut b = [0u8; 16];
                    assert!(m.read_bytes(x.entry_va, &mut b[..8]));
                    b
                })
                .collect::<Vec<_>>()
        };
        let before = snap(&m);
        let reg = HookRegistry::new();
        install_detour_group(&reg, &mut m, &patches).unwrap();
        let cp = DetourPatch {
            id: HookId::FastCurveTable,
            entry_va: curve.layout.curve.va,
            expected: curve.original,
            stolen: 8,
            trampoline: TRAMPS + 0x80,
            stub: 0x1000_a000,
        };
        install_detour_group(&reg, &mut m, &[cp]).unwrap();
        assert_eq!(reg.installed_count(), 5);
        let mut b = [0u8; 8];
        assert!(m.read_bytes(0x0072_6460, &mut b));
        assert_eq!(
            (b[0], b[5], b[6], b[7]),
            (0xE9, 0x90, 0x90, 0x8B),
            "erase +7 kept"
        );
        assert!(m.read_bytes(0x0072_5950, &mut b));
        assert_eq!((b[0], b[7]), (0xE9, 0x76), "clear jbe kept");
        assert!(m.read_bytes(0x0072_32D0, &mut b));
        assert_eq!((b[0], b[5], b[6], b[7]), (0xE9, 0x90, 0x90, 0x90));
        assert_eq!(reg.original(HookId::FastAgentFind), Some(TRAMPS + 32));
        // Resolving again sees our bytes: refused.
        assert!(profiles::resolve_fast_agent(p, &m).is_err());
        assert!(profiles::resolve_fast_curve(p, &m).is_err());
        let u = reg.uninstall_all(&mut m);
        assert_eq!((u.restored, u.abandoned), (5, 0));
        assert_eq!(snap(&m), before, "byte-exact");
        assert!(profiles::resolve_fast_agent(p, &m).is_ok());
        assert!(profiles::resolve_fast_curve(p, &m).is_ok());

        // Another tool takes the find entry after resolve: erase and clear
        // roll back, nothing stays patched.
        m.poke(0x0072_32D0, 0xCCu8);
        let reg = HookRegistry::new();
        let e = install_detour_group(&reg, &mut m, &patches).unwrap_err();
        assert_eq!(e.site, 0x0072_32D0);
        assert!(matches!(e.error, Some(HookError::CodeMismatch { .. })));
        assert_eq!(e.rolled_back, 2);
        assert_eq!(reg.installed_count(), 0);
        m.poke(0x0072_32D0, 0x8Bu8);
        assert_eq!(snap(&m), before);
    }

    /// The car step target is resolved only when requested, and a
    /// mismatch in the sub-step's leading bytes fails it closed without
    /// touching the other targets.
    #[test]
    fn car_step_request_resolves_only_when_asked_and_fails_closed_on_a_mismatch() {
        let p = &EA_APP_10_3_6_0;
        let mut m = synthetic::admit_image(p);
        let req = AdmitRequest {
            speed_mod: true,
            car_step: true,
            ..AdmitRequest::default()
        };
        let t = resolve_targets(p, &m, &req);
        assert!(matches!(t.car_step, Some(Ok(_))), "{:?}", t.car_step);
        assert!(matches!(t.speed_mod, Some(Ok(_))));
        let t = resolve_targets(p, &m, &AdmitRequest::default());
        assert!(t.car_step.is_none());
        // One wrong byte at the sub-step entry: refused, the rest intact.
        m.poke(profiles::CAR_SUBSTEP_VA, 0x90u8);
        let t = resolve_targets(p, &m, &req);
        assert!(matches!(t.car_step, Some(Err(_))), "{:?}", t.car_step);
        assert!(matches!(t.speed_mod, Some(Ok(_))));
    }

    /// With the sub-step bytes captured, slot 37 is one CAS: installed,
    /// re-resolve refused, restored byte-exact, also beside Super Cheetah;
    /// a foreign slot value is refused with nothing written.
    #[test]
    fn car_step_slot_installs_and_restores_exactly() {
        let p = &EA_APP_10_3_6_0;
        let l = profiles::CarStepLayout {
            substep_prologue: "55 8B EC 83 E4 F8",
            ..profiles::CarStepLayout::EA_10_3_6_0
        };
        let mut m = synthetic::admit_image(p);
        m.poke(l.substep_va, [0x55u8, 0x8B, 0xEC, 0x83, 0xE4, 0xF8]);
        let slot = |m: &SparseMemory| {
            crate::memory::EngineMemoryExt::read_pod::<u32>(m, l.slot_va).unwrap()
        };
        let r = profiles::resolve_car_step_layout(p, &l, &m).expect("pristine");
        let speed = profiles::resolve_speed_mod(p, &m).expect("pristine");
        let reg = HookRegistry::new();
        install_speed_mod_sites(&reg, &mut m, &speed, SPEED_CELL, SUBSTEP_STUB).unwrap();
        install_car_step(&reg, &mut m, &r, CAR_STEP_STUB).unwrap();
        assert_eq!(slot(&m), CAR_STEP_STUB);
        assert_eq!(reg.original(HookId::VehicleCarStep), Some(0x0073_68e0));
        assert_eq!(reg.installed_count(), 4);
        assert!(profiles::resolve_car_step_layout(p, &l, &m).is_err());
        assert_eq!(
            install_car_step(&reg, &mut m, &r, CAR_STEP_STUB),
            Err(HookError::AlreadyOwned(HookId::VehicleCarStep))
        );
        let u = reg.uninstall_all(&mut m);
        assert_eq!((u.restored, u.abandoned), (4, 0));
        assert_eq!(slot(&m), 0x0073_68e0);
        assert!(profiles::resolve_car_step_layout(p, &l, &m).is_ok());
        // Another tool took the slot after resolve: refused, untouched.
        m.poke(l.slot_va, 0x2000_0000u32);
        let reg = HookRegistry::new();
        assert!(install_car_step(&reg, &mut m, &r, CAR_STEP_STUB).is_err());
        assert_eq!(slot(&m), 0x2000_0000);
        assert!(!reg.is_installed(HookId::VehicleCarStep));
    }

    /// A foreign patch on `0xd27344` (verified pristine at resolve time,
    /// taken by another tool before our swap) rolls both operands back.
    #[test]
    fn speed_mod_group_rolls_back_when_the_pipe_dt_update_slot_is_taken() {
        let p = &EA_APP_10_3_6_0;
        let mut m = synthetic::admit_image(p);
        let l = profiles::resolve_speed_mod(p, &m).expect("pristine");
        let before = speed_snapshot(&m);
        m.poke(l.pipe_dt_update_vtable_slot, 0x2000_0000u32);
        let reg = HookRegistry::new();
        let e = install_speed_mod_sites(&reg, &mut m, &l, SPEED_CELL, SUBSTEP_STUB).unwrap_err();
        assert_eq!((e.id, e.rolled_back), (HookId::PipeDtUpdateSubstep, 2));
        assert!(matches!(e.error, HookError::ForeignPatch { .. }), "{e:?}");
        assert_eq!(reg.installed_count(), 0);
        let after = speed_snapshot(&m);
        assert_eq!(
            (after.0, after.1),
            (before.0, before.1),
            "operands restored"
        );
        assert_eq!(after.2, 0x2000_0000, "foreign slot value left alone");
        // A foreign clamp operand: nothing patched at all.
        let mut m = synthetic::admit_image(p);
        m.poke(l.clamp_insn_va + 4, 0x1234_5678u32);
        let e = install_speed_mod_sites(&reg, &mut m, &l, SPEED_CELL, SUBSTEP_STUB).unwrap_err();
        assert_eq!((e.id, e.rolled_back), (HookId::SpeedClampOperand, 0));
        assert_eq!(reg.installed_count(), 0);
        assert_eq!(speed_snapshot(&m).2, l.pipe_dt_update_va);
    }

    #[test]
    fn a_failing_group_rolls_back_and_a_count_mismatch_is_rejected() {
        let p = &EA_APP_10_3_6_0;
        let mut m = synthetic::admit_image(p);
        let pristine = snapshot(&m);
        let reg = HookRegistry::new();
        let l = p.od_persist.unwrap();
        // Third ScanStop site foreign-patched: the first two roll back.
        let bad = l.scan_stop_call_sites[2];
        m.poke(bad, 0xe9u8);
        let e = install_call_group(
            &reg,
            &mut m,
            &OD_SCAN_HOOKS,
            &l.scan_stop_call_sites,
            l.scan_stop_va,
            SS_STUB,
        )
        .unwrap_err();
        assert_eq!((e.site, e.rolled_back), (bad, 2));
        assert_eq!(reg.installed_count(), 0);
        m.poke(bad, 0xe8u8);
        assert_eq!(snapshot(&m), pristine);
        assert_eq!(
            install_call_group(&reg, &mut m, &OD_SCAN_HOOKS, &[1, 2], 3, 4),
            Err(GroupError {
                site: 0,
                error: None,
                rolled_back: 0
            })
        );
    }
}
