//! Single-owner hook registry, panic barrier and FP-environment guard.
//!
//! **Hook mechanism (Milestone 2a): vtable-slot patching only.** Every hook
//! target in 2a is a *virtual* `__thiscall` method, so the engine calls it
//! through its vtable with the standard MSVC `__thiscall` convention (`this`
//! in `ecx`, callee pops the stack args) even under LTCG. Replacing one
//! aligned 4-byte vtable entry:
//!
//! * needs no instruction relocation or trampoline memory (nothing to free
//!   mid-flight: the Phase 1 `0xc0000409` class of crash cannot happen),
//! * is a single atomic store, and
//! * keeps the ABI checked by `rustc` (`extern "thiscall"` replacement with
//!   the exact signature pinned by the profile's `ret 4` anchor).
//!
//! Inline detours for non-virtual targets (`0x89f020`, `0xc2c980`, …) are
//! deliberately out of scope for 2a.
//!
//! **v4.2a: `E8 rel32` call-site redirects** ([`HookRegistry::install_call_site`]).
//! A direct `call rel32` to a non-virtual function is redirected by swapping
//! its 4-byte displacement (`call_va + 1`, usually unaligned) from
//! `original - (call_va + 5)` to `replacement - (call_va + 5)`. Like a vtable
//! slot this needs no trampoline and no relocation, the original function is
//! never modified (other callers and in-flight calls are untouched), and a
//! thread that already decoded the old displacement simply calls the original.
//! The opcode byte must be `0xE8` and the displacement must be the exact
//! expected one, otherwise the install fails closed.
//!
//! **v4.2b: code patches** (`lane_opt`, §27.3 / §28.5).
//!
//! * [`HookRegistry::install_code_operand`]: an aligned 4-byte instruction
//!   **operand** (`movss xmm0, [abs32]` at `0x731e78`, operand `0x731e7c`).
//!   The instruction prefix and the exact original operand are verified, the
//!   operand is swapped with one atomic `u32` CAS (no torn instruction is ever
//!   visible) and the instruction cache is flushed. It can be toggled back and
//!   forth while owned ([`HookRegistry::toggle_operand`], kill switch).
//! * [`HookRegistry::install_jmp_detour`]: a 5-byte `E9 rel32` detour padded
//!   with `90 90 90` over the first **8** position-independent bytes of a
//!   function whose entry is 8-byte aligned, written with one atomic 8-byte
//!   CAS (`cmpxchg8b`). The caller supplies a trampoline (the 8 stolen bytes +
//!   `E9 rel32` back to `entry + 8`, see [`trampoline_bytes`]) that is never
//!   freed; uninstall CAS-restores the exact 8 original bytes.
//!
//! Rules enforced here:
//!
//! 1. **Single owner:** one [`HookId`] per target, and no two ids may own the
//!    same slot address or original function.
//! 2. **Ordered install / reverse-order uninstall.**
//! 3. **Compare-and-swap patching:** a slot is patched only if it still holds
//!    the profile's original function (another tool's patch → fail closed),
//!    and restored only if it still holds our replacement (otherwise it is
//!    *abandoned*: our thunk stays valid because the module is pinned).
//! 4. **The original pointer is never cleared**, so a thread that loaded our
//!    thunk just before uninstall still finds a valid original.
//! 5. **Kill switch = bypass flag** ([`HookGate::dispatch`]), never unhook.
//! 6. **Panic barrier:** every callback runs under `catch_unwind`; a panic
//!    trips the switch (sticky) and the hook passes through to vanilla.

use core::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Mutex, PoisonError};

use crate::killswitch::{KillSwitch, TripReason};
use crate::memory::{EngineMemory, EngineMemoryExt};

/// Every hook the runtime may own.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum HookId {
    /// `SC::cTransportVehicle` vtable slot 8 (`DtUpdate`, `0x83e5a0`).
    VehicleDtUpdate = 0,
    /// `SC::cTransportVehicle` vtable slot 63 (vanilla congestion-penalty
    /// writer `0x7210B0`, Phase 1 §24.1). Optional, opt-in.
    VehiclePenaltyWriter = 1,
    /// v4.2a: `call ShiftRefill` (`0x7295e0`) at `0x72e670` in `EnterLink`
    /// (§28.4). Optional, opt-in.
    ShiftRefillEnterLink = 2,
    /// v4.2a: `call ShiftRefill` at `0x72ae32` in `AdvanceAlongPath`
    /// (overshoot landing link, §28.4). Optional, opt-in.
    ShiftRefillOvershoot = 3,
    /// v4.2b `lane_opt` part A: the `movss xmm0, [0xD22DD0]` operand at
    /// `0x731e7c` (lane-change rear-follower search range 200 m → 35 m,
    /// §27.3). Optional, opt-in.
    LaneChangeVeto = 4,
    /// v4.2b `lane_opt` part B: 8-byte `E9 rel32 90 90 90` detour at the
    /// entry-lane function `0x720a60` (§28.5). Optional, opt-in.
    EntryLaneOpt = 5,
    /// Ultra-Cheetah: the `movss xmm0, [0xCF850C]` operand at `0x41b4cd`
    /// (per-frame sim-speed clamp, `2.0f`). The operand straddles an 8-byte
    /// block, so it is patched with [`swap_abs_operand`]'s guarded protocol.
    /// Optional, opt-in (`SC13_SPEED_MULT`).
    SpeedClampOperand = 6,
    /// Ultra-Cheetah: the `movss xmm1, [0xCF850C]` operand at `0x76d69b`
    /// (Cheetah button speed, `2.0f`). Optional, opt-in.
    SpeedCheetahOperand = 7,
    /// Phase 3a bus de-clumping: `call DispatchToWaypoint` (`0x722130`) at
    /// `0x733df0` (bus at stop → next stop, §14 / §29.2). Optional, opt-in
    /// (`SC13_BUS_DECLUMP=1`).
    BusStopDispatch = 8,
    /// Phase 3c OD persistence: `call SelectKey` (`0x83c570`) at `0x72a5d8`
    /// (car spawn slot 59, §29.3). Displacement `0x72a5d9` fits one 8-byte
    /// block. Optional, opt-in (`SC13_OD_PERSIST=1`).
    OdSelectKey0 = 9,
    /// Phase 3c: `call SelectKey` at `0x72a645`. Displacement `0x72a646`
    /// **straddles** `0x72a648`: patched with the guarded `jmp $` protocol
    /// ([`swap_code_operand`]). Optional, opt-in.
    OdSelectKey1 = 10,
    /// Phase 3c (§33.1): `call ScanStop` (`0x724b30`) at `0x726dc8` inside
    /// `ReserveStops`. Displacement `0x726dc9` fits one 8-byte block.
    /// Optional, opt-in.
    OdScanStop0 = 11,
    /// Phase 3c: `call ScanStop` at `0x726e58` (displacement `0x726e59` fits).
    OdScanStop1 = 12,
    /// Phase 3c: `call ScanStop` at `0x726ede`. Displacement `0x726edf`
    /// (offset 7) **straddles** `0x726ee0` (guarded `jmp $` protocol).
    OdScanStop2 = 13,
    /// Phase 3c: `call ScanStop` at `0x726f7e`. Displacement `0x726f7f`
    /// (offset 7) **straddles** `0x726f80` (guarded `jmp $` protocol).
    OdScanStop3 = 14,
    /// Phase 3c §34.4 steering: `call PickNext` (`0x89c110`) at `0x728aef`
    /// inside `FillSlot` (displacement `0x728af0` fits one block). Opt-in,
    /// never installed in shadow mode, and `ScanStop` filtering is never
    /// installed without all four.
    OdFillSlotPickNext0 = 15,
    /// §34.4: `call PickNext` at `0x728b3b` (displacement `0x728b3c` fits).
    OdFillSlotPickNext1 = 16,
    /// §34.4: `call PickNext` at `0x728ca1` (displacement `0x728ca2` fits).
    OdFillSlotPickNext2 = 17,
    /// §34.4: `call PickNext` at `0x728cec`. Displacement `0x728ced`
    /// **straddles** `0x728cf0` (guarded `jmp $` protocol).
    OdFillSlotPickNext3 = 18,
    /// Super Cheetah pipe sub-stepping (§36.6 (B′)): `cTransportPipe`
    /// vtable `0xD27324` slot 8 (`0xD27344`) holding
    /// `cTransportPipe::DtUpdate(f32 dt)` (`0x7620a0`, `ret 4`). The
    /// replacement runs `speed_mod::adaptive_pipe_plan` (§36.6 (B″)): the
    /// original once per frame (split only when `dt >= 0.95`) plus
    /// `k - steps` cheap round-robin route refreshes, so the utility
    /// network gets its retail field refreshes per game minute. Optional, opt-in
    /// (`SC13_SPEED_MULT > 1`).
    PipeDtUpdateSubstep = 19,
    /// §36.10 car step split: `cTransportVehicle` vtable `0xD26B84` slot
    /// 37 (`0xD26C18`) holding the per-frame car step `0x7368e0`
    /// (`void __thiscall(this, f32 dt)`, `ret 4`). The replacement either
    /// calls the original once (pass-through) or, for the cartraffic
    /// instance only, does what it does with `k` smaller pieces
    /// ([`crate::car_step`]). Optional, opt-in (`SC13_CAR_STEP_SPLIT` /
    /// `SC13_CAR_STEP_MAX`).
    VehicleCarStep = 20,
    /// §36.17 `SC13_CAR_STEP_EXTRA_SKIP` call site in the car sub-step
    /// `0x736080`: #1 `0x73608f` → `0x71e920` (link / box compaction), no stack arguments. Optional, opt-in.
    SubstepCompactLinks = 21,
    /// §36.17 `SC13_CAR_STEP_EXTRA_SKIP` call site in the car sub-step
    /// `0x736080`: #2 `0x736096` → `0x7235a0` (lot compaction), no stack arguments; the displacement **straddles** an 8-byte block (guarded `jmp $` protocol). Optional, opt-in.
    SubstepCompactLots = 22,
    /// §36.17 `SC13_CAR_STEP_EXTRA_SKIP` call site in the car sub-step
    /// `0x736080`: #4 `0x7360a9` → `0x726a10` (box sort), no stack arguments. Optional, opt-in.
    SubstepSortBoxes = 23,
    /// §36.17 `SC13_CAR_STEP_EXTRA_SKIP` call site in the car sub-step
    /// `0x736080`: #5 `0x7360b0` → `0x726a90` (lot sort), no stack arguments. Optional, opt-in.
    SubstepSortLots = 24,
    /// §36.17 `SC13_CAR_STEP_EXTRA_SKIP` call site in the car sub-step
    /// `0x736080`: #6 `0x7360b7` → `0x735d90` (pre-pass), no stack arguments. Optional, opt-in.
    SubstepPrepass = 25,
    /// §36.17 `SC13_CAR_STEP_EXTRA_SKIP` call site in the car sub-step
    /// `0x736080`: #7 `0x736135` → `0x735300` (car-following per link direction), `ret 0x10`; **straddles**. Optional, opt-in.
    SubstepFollowLinks = 26,
    /// §36.17 `SC13_CAR_STEP_EXTRA_SKIP` call site in the car sub-step
    /// `0x736080`: #8 `0x7361c8` → `0x735300` (car-following per box direction), `ret 0x10`. Optional, opt-in.
    SubstepFollowBoxes = 27,
    /// §36.17 `SC13_CAR_STEP_EXTRA_SKIP` call site in the car sub-step
    /// `0x736080`: #11 `0x7362c9` → `0x72f5f0` (lot-path following), `ret 0x14`. Optional, opt-in.
    SubstepLotFollow = 28,
    /// §36.17 `SC13_CAR_STEP_EXTRA_SKIP` call site in the car sub-step
    /// `0x736080`: #12 `0x736381` → `0x7339e0` (integrator per link direction), `ret 0x10`. Optional, opt-in.
    SubstepIntegrateLinks = 29,
    /// §36.17 `SC13_CAR_STEP_EXTRA_SKIP` call site in the car sub-step
    /// `0x736080`: #13 `0x736406` → `0x7339e0` (integrator per box direction), `ret 0x10`; **straddles**. Optional, opt-in.
    SubstepIntegrateBoxes = 30,
    /// §36.17 `SC13_CAR_STEP_EXTRA_SKIP` call site in the car sub-step
    /// `0x736080`: #14 `0x7364df` → `0x72d3d0` (lot drive), `ret 8`. Optional, opt-in.
    SubstepLotDrive = 31,
    /// §36.17 `SC13_CAR_STEP_EXTRA_SKIP` call site in the car sub-step
    /// `0x736080`: #15 `0x7364f7` → `0x72e970` (lot departure), `ret 8`. Optional, opt-in.
    SubstepLotDepart = 32,
    /// §36.17 `SC13_CAR_STEP_EXTRA_SKIP` call site in the car sub-step
    /// `0x736080`: #19 `0x736698` → `0x89daa0` (gridlock cull), `ret 8`; also the §36.17 cull counter. Optional, opt-in.
    SubstepCull = 33,
    /// §36.17 `SC13_CAR_STEP_EXTRA_SKIP` call site in the car sub-step
    /// `0x736080`: #23 `0x736875` → `0x730810` (spawn service), `ret 4`; **straddles**. Optional, opt-in.
    SubstepSpawn = 34,
    /// §36.19 agent lookup memo (`SC13_FAST_AGENT_LOOKUP`): 8-byte `E9`
    /// detour at the agent-map find `0x7232d0` (`__thiscall(map; iter*
    /// out, const u32* key)`, `ret 8`). Optional, opt-in.
    FastAgentFind = 35,
    /// §36.19: 8-byte `E9` detour at the agent-map `operator[]`
    /// `0x728e30` (`__thiscall(map; const u32* key)`, `ret 4`, returns
    /// `node + 4`). Installed with [`Self::FastAgentFind`].
    FastAgentIndex = 36,
    /// §36.19: invalidation detour at the agent-map erase `0x726460`
    /// (7 bytes relocated, byte +7 kept). Installed with
    /// [`Self::FastAgentFind`].
    FastAgentErase = 37,
    /// §36.19: invalidation detour at `DoFreeNodes` `0x725950` (the clear;
    /// 7 bytes relocated, byte +7 kept). Installed with
    /// [`Self::FastAgentFind`].
    FastAgentClear = 38,
    /// §36.19 curve table memo (`SC13_FAST_CURVE_TABLE`): 8-byte `E9`
    /// detour at `0x6c68e0` (`(f32* bez, f32* outTbl)`, `ret 8`).
    /// Optional, opt-in.
    FastCurveTable = 39,
    /// §36.21 leader credit (`SC13_LEADER_CREDIT`): `call 0x71f170` at
    /// `0x73557a` in car-following `0x735300` (the same-lane slot leader;
    /// `__thiscall`, 8 stack arguments, `ret 0x20`, result in `st0`). The
    /// displacement `0x73557b` fits one 8-byte block. Optional, opt-in.
    LeaderGap = 40,
    /// §36.23 horizon diagnostic (`SC13_HORIZON_FACTOR`): `call 0x72e2c0`
    /// at `0x735e29` in the pre-pass `0x735d90` (cars in boxes). Installed
    /// all-or-nothing with [`Self::HorizonLinks`] (reader `all`). Optional,
    /// opt-in.
    HorizonBoxes = 41,
    /// §36.23: `call 0x72e2c0` at `0x735ecc` in the pre-pass (cars on
    /// links; the displacement `0x735ecd` straddles an 8-byte block).
    /// Installed with [`Self::HorizonBoxes`], or alone (sample-only) for
    /// the §36.25 group speed sampler (`SC13_GROUP_SPEED`) when `all` is
    /// not a reader.
    HorizonLinks = 42,
    /// §36.23 reader `curve`: `call 0x71f530` at `0x735be5` in
    /// car-following (the displacement straddles `0x735be8`).
    HorizonCurve = 43,
    /// §36.23 reader `stopline_box`: `call 0x72fbc0` at `0x735f61` (boxes).
    HorizonStopBoxes = 44,
    /// §36.23 reader `stopline`: `call 0x72fbc0` at `0x73602b` (links).
    HorizonStopLinks = 45,
    /// §36.23 crossing counter (`SC13_CROSSING_COUNT`): `call 0x71f7f0` at
    /// `0x73478f` in the integrator.
    CrossingCount = 46,
    /// §36.37 head release (`SC13_HEAD_RELEASE`): `call 0x6c74a0` (stop
    /// query) at `0x730176` in the stop-line walk `0x72fbc0` (the
    /// displacement straddles `0x730178`). Installed all-or-nothing with
    /// [`Self::HeadReleaseCtype`] and [`Self::HeadReleaseTurn`].
    HeadReleaseStop = 47,
    /// §36.37: `call 0x6c72e0` (control type) at `0x73018b`.
    HeadReleaseCtype = 48,
    /// §36.37: `call 0x72f9c0` (turn / merge test) at `0x7301ae` (the
    /// displacement straddles `0x7301b0`).
    HeadReleaseTurn = 49,
    /// §36.39 two-rate pre-pass by class (`SC13_CAR_STEP_TWO_RATE_PREPASS=
    /// walk,lanes`): `call 0x734b80` (lane pass) at `0x73604c` in the
    /// pre-pass (the displacement straddles `0x736050`).
    TwoRateLanePass = 50,
    /// §36.40 sleep (`SC13_CAR_STEP_SLEEP`), H4: `call 0x728e30` (agent
    /// lookup) at `0x7353f6` in car-following `0x735300` (the
    /// displacement straddles `0x7353f8`).
    SleepFollowLookup = 51,
    /// §36.40 H3: `call 0x728e30` at `0x734c4a` in the lane pass
    /// `0x734b80`.
    SleepLaneLookup = 52,
    /// §36.40 H1b: `call 0x72b690` (intents) at `0x735ed6` in the pre-pass
    /// (the displacement straddles `0x735ed8`).
    SleepIntents = 53,
    /// §36.41 delay count (`SC13_DELAY_COUNT`): `call 0x6c74a0` (green test) at
    /// `0x7343dd` in pass C. Installed all-or-nothing with the other
    /// `Delay*` ids and [`Self::SubstepPrepass`] (the sub-step serial).
    DelayGreen = 54,
    /// §36.41: `call 0x6c74a0` (yield test) at `0x73411b` in pass C.
    DelayYield = 55,
    /// §36.41: `call 0x72c3a0` (all-way decision) at `0x733f1d`.
    DelayAllway = 56,
    /// §36.41: `call 0x6c7030` (opposing approach) at `0x733fb8`.
    DelayStopNoOpp = 57,
    /// §36.41: `call 0x72e6d0` (upstream search) at `0x73401b`.
    DelayStopEmpty = 58,
    /// §36.41: `call 0x71f7f0` (crossing test of a release, `edx` live) at
    /// `0x733f53`.
    DelayCross = 59,
    /// §36.41: `call 0x71f7f0` (right turn on red, `edx` live) at `0x734362`.
    DelayRtor = 60,
    /// §36.41: `call 0x72f9c0` (merge release test) at `0x733cf5`.
    DelayMerge = 61,
    /// §36.41: `call 0x71db30` (speed update) at `0x733ada`.
    DelayMove = 62,
    /// §36.41 item 3: `call 0x72bd10` (exitClear) at `0x730051` in the pre-pass walk.
    DelayExitPre = 63,
    /// §36.41: `call 0x72bd10` at `0x72f9e1` in the turn / merge test `0x72f9c0`.
    DelayExitTurn = 64,
    /// §36.41: `call 0x72bd10` at `0x733f0a` (C, all-way branch).
    DelayExitAllway = 65,
    /// §36.41: `call 0x72bd10` at `0x733f9b` (C, two-way stop branch).
    DelayExitStop = 66,
    /// §36.41: `call 0x720a60` (a box car's lane) at `0x72bf2f` in exitClear's box loop.
    DelayExitLane = 67,
    /// §36.41 item 4: `call 0x731ec0` (box entry) at `0x72ade8`.
    DelayEnter0 = 68,
    /// §36.41 item 4: `call 0x731ec0` (box entry) at `0x733f87`.
    DelayEnter1 = 69,
    /// §36.41 item 4: `call 0x731ec0` (box entry) at `0x734396`.
    DelayEnter2 = 70,
    /// §36.41 item 4: `call 0x731ec0` (box entry) at `0x7346c0`.
    DelayEnter3 = 71,
    /// §36.41 item 4: `call 0x731ec0` (box entry) at `0x734769`.
    DelayEnter4 = 72,
    /// §36.41 item 4: `call 0x731ec0` (box entry) at `0x734826`.
    DelayEnter5 = 73,
    /// §36.41: `call 0x72e4e0` (box exit) at `0x732394`: the zero-time exit inside `0x731ec0`.
    DelayBoxZero = 74,
    /// §36.41: `call 0x72e4e0` (box exit) at `0x734979`: the C' exit.
    DelayBoxExit = 75,
    /// §36.42 micro step (`SC13_MICRO_STEP`): `call 0x6c6810` at `0x73452c`,
    /// the first call of the link move (R2: the final speed).
    MicroFinal = 76,
    /// §36.42 micro step horizon option (`SC13_MICRO_STEP_HORIZON`): `call
    /// 0x72e2c0` at `0x735ecc` (the pre-pass horizon writer, links).
    MicroHorizon = 77,
    /// §36.46 C look-ahead probe (`SC13_LOOKAHEAD_PROBE`): `call 0x730fb0`
    /// at `0x735547` (car-following's look-ahead, count only).
    LookaheadProbe = 78,
    /// §36.56 micro step rule `unblock`: `call 0x6c6810` at `0x72c205`
    /// (exitClear's arc of a stopped B\*, the dir 0 path).
    UnblockArc0 = 79,
    /// §36.56: the same at `0x72c259` (the dir 1 path).
    UnblockArc1 = 80,
    /// §36.56: the same at `0x72c28b` (the link-length path).
    UnblockArc2 = 81,
}

/// How a hook is patched.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HookKind {
    /// Aligned 4-byte code-pointer slot (vtable entry).
    VtableSlot,
    /// `E8 rel32` direct call: the 4-byte displacement at `call_va + 1`
    /// (one 8-byte CAS when it fits a naturally aligned block, otherwise the
    /// guarded `jmp $` protocol of [`swap_code_operand`]).
    CallRel32,
    /// Aligned 4-byte instruction operand (absolute address).
    CodeOperand32,
    /// 8-byte aligned function entry replaced by `E9 rel32 90 90 90`.
    JmpDetour8,
    /// `movss xmm, [abs32]` (8 bytes): the 4-byte absolute operand at
    /// `insn + 4`, any alignment, patched by [`swap_abs_operand`]. The
    /// registry owns the whole 8-byte instruction (`slot_addr` = `insn`).
    MovssAbs32,
}

impl HookId {
    /// Number of hook ids.
    pub const COUNT: usize = 82;
    /// All ids in install order.
    pub const ALL: [Self; Self::COUNT] = [
        Self::VehicleDtUpdate,
        Self::VehiclePenaltyWriter,
        Self::ShiftRefillEnterLink,
        Self::ShiftRefillOvershoot,
        Self::LaneChangeVeto,
        Self::EntryLaneOpt,
        Self::SpeedClampOperand,
        Self::SpeedCheetahOperand,
        Self::BusStopDispatch,
        Self::OdSelectKey0,
        Self::OdSelectKey1,
        Self::OdScanStop0,
        Self::OdScanStop1,
        Self::OdScanStop2,
        Self::OdScanStop3,
        Self::OdFillSlotPickNext0,
        Self::OdFillSlotPickNext1,
        Self::OdFillSlotPickNext2,
        Self::OdFillSlotPickNext3,
        Self::PipeDtUpdateSubstep,
        Self::VehicleCarStep,
        Self::SubstepCompactLinks,
        Self::SubstepCompactLots,
        Self::SubstepSortBoxes,
        Self::SubstepSortLots,
        Self::SubstepPrepass,
        Self::SubstepFollowLinks,
        Self::SubstepFollowBoxes,
        Self::SubstepLotFollow,
        Self::SubstepIntegrateLinks,
        Self::SubstepIntegrateBoxes,
        Self::SubstepLotDrive,
        Self::SubstepLotDepart,
        Self::SubstepCull,
        Self::SubstepSpawn,
        Self::FastAgentFind,
        Self::FastAgentIndex,
        Self::FastAgentErase,
        Self::FastAgentClear,
        Self::FastCurveTable,
        Self::LeaderGap,
        Self::HorizonBoxes,
        Self::HorizonLinks,
        Self::HorizonCurve,
        Self::HorizonStopBoxes,
        Self::HorizonStopLinks,
        Self::CrossingCount,
        Self::HeadReleaseStop,
        Self::HeadReleaseCtype,
        Self::HeadReleaseTurn,
        Self::TwoRateLanePass,
        Self::SleepFollowLookup,
        Self::SleepLaneLookup,
        Self::SleepIntents,
        Self::DelayGreen,
        Self::DelayYield,
        Self::DelayAllway,
        Self::DelayStopNoOpp,
        Self::DelayStopEmpty,
        Self::DelayCross,
        Self::DelayRtor,
        Self::DelayMerge,
        Self::DelayMove,
        Self::DelayExitPre,
        Self::DelayExitTurn,
        Self::DelayExitAllway,
        Self::DelayExitStop,
        Self::DelayExitLane,
        Self::DelayEnter0,
        Self::DelayEnter1,
        Self::DelayEnter2,
        Self::DelayEnter3,
        Self::DelayEnter4,
        Self::DelayEnter5,
        Self::DelayBoxZero,
        Self::DelayBoxExit,
        Self::MicroFinal,
        Self::MicroHorizon,
        Self::LookaheadProbe,
        Self::UnblockArc0,
        Self::UnblockArc1,
        Self::UnblockArc2,
    ];

    /// Diagnostic name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::VehicleDtUpdate => "cTransportVehicle::DtUpdate (vtable slot)",
            Self::VehiclePenaltyWriter => "cTransportVehicle penalty writer (vtable slot 63)",
            Self::ShiftRefillEnterLink => "EnterLink call ShiftRefill (E8 @0x72e670)",
            Self::ShiftRefillOvershoot => "AdvanceAlongPath call ShiftRefill (E8 @0x72ae32)",
            Self::LaneChangeVeto => "lane-change follower range operand (@0x731e7c)",
            Self::EntryLaneOpt => "entry-lane function detour (E9 @0x720a60)",
            Self::SpeedClampOperand => "sim-speed clamp operand (@0x41b4cd)",
            Self::SpeedCheetahOperand => "Cheetah speed operand (@0x76d69b)",
            Self::BusStopDispatch => "bus-stop call DispatchToWaypoint (E8 @0x733df0)",
            Self::OdSelectKey0 => "car-spawn call SelectKey (E8 @0x72a5d8)",
            Self::OdSelectKey1 => "car-spawn call SelectKey (E8 @0x72a645, straddling)",
            Self::OdScanStop0 => "ReserveStops call ScanStop (E8 @0x726dc8)",
            Self::OdScanStop1 => "ReserveStops call ScanStop (E8 @0x726e58)",
            Self::OdScanStop2 => "ReserveStops call ScanStop (E8 @0x726ede, straddling)",
            Self::OdScanStop3 => "ReserveStops call ScanStop (E8 @0x726f7e, straddling)",
            Self::OdFillSlotPickNext0 => "FillSlot call PickNext (E8 @0x728aef)",
            Self::OdFillSlotPickNext1 => "FillSlot call PickNext (E8 @0x728b3b)",
            Self::OdFillSlotPickNext2 => "FillSlot call PickNext (E8 @0x728ca1)",
            Self::OdFillSlotPickNext3 => "FillSlot call PickNext (E8 @0x728cec, straddling)",
            Self::PipeDtUpdateSubstep => {
                "cTransportPipe::DtUpdate sub-step (vtable slot @0xd27344)"
            }
            Self::VehicleCarStep => "cTransportVehicle car step (vtable slot 37 @0xd26c18)",
            Self::SubstepCompactLinks => "car sub-step #1 call (E8 @0x73608f)",
            Self::SubstepCompactLots => "car sub-step #2 call (E8 @0x736096)",
            Self::SubstepSortBoxes => "car sub-step #4 call (E8 @0x7360a9)",
            Self::SubstepSortLots => "car sub-step #5 call (E8 @0x7360b0)",
            Self::SubstepPrepass => "car sub-step #6 call (E8 @0x7360b7)",
            Self::SubstepFollowLinks => "car sub-step #7 call (E8 @0x736135)",
            Self::SubstepFollowBoxes => "car sub-step #8 call (E8 @0x7361c8)",
            Self::SubstepLotFollow => "car sub-step #11 call (E8 @0x7362c9)",
            Self::SubstepIntegrateLinks => "car sub-step #12 call (E8 @0x736381)",
            Self::SubstepIntegrateBoxes => "car sub-step #13 call (E8 @0x736406)",
            Self::SubstepLotDrive => "car sub-step #14 call (E8 @0x7364df)",
            Self::SubstepLotDepart => "car sub-step #15 call (E8 @0x7364f7)",
            Self::SubstepCull => "car sub-step #19 call (E8 @0x736698)",
            Self::SubstepSpawn => "car sub-step #23 call (E8 @0x736875)",
            Self::FastAgentFind => "agent-map find detour (E9 @0x7232d0)",
            Self::FastAgentIndex => "agent-map operator[] detour (E9 @0x728e30)",
            Self::FastAgentErase => "agent-map erase detour (E9 @0x726460, 7 bytes)",
            Self::FastAgentClear => "agent-map DoFreeNodes detour (E9 @0x725950, 7 bytes)",
            Self::FastCurveTable => "curve table detour (E9 @0x6c68e0)",
            Self::LeaderGap => "car-following call leader gap (E8 @0x73557a)",
            Self::HorizonBoxes => "pre-pass call horizon, boxes (E8 @0x735e29)",
            Self::HorizonLinks => "pre-pass call horizon, links (E8 @0x735ecc, straddling)",
            Self::HorizonCurve => "car-following call curve look-ahead (E8 @0x735be5, straddling)",
            Self::HorizonStopBoxes => "pre-pass call stop-line walk, boxes (E8 @0x735f61)",
            Self::HorizonStopLinks => "pre-pass call stop-line walk, links (E8 @0x73602b)",
            Self::CrossingCount => "integrator call stop-parameter test (E8 @0x73478f)",
            Self::HeadReleaseStop => "stop-line walk call stop query (E8 @0x730176, straddling)",
            Self::HeadReleaseCtype => "stop-line walk call control type (E8 @0x73018b)",
            Self::HeadReleaseTurn => {
                "stop-line walk call turn / merge test (E8 @0x7301ae, straddling)"
            }
            Self::TwoRateLanePass => "pre-pass call lane pass, links (E8 @0x73604c, straddling)",
            Self::SleepFollowLookup => "car-following call agent lookup (E8 @0x7353f6, straddling)",
            Self::SleepLaneLookup => "lane pass call agent lookup (E8 @0x734c4a)",
            Self::SleepIntents => "pre-pass call intents, links (E8 @0x735ed6, straddling)",
            Self::DelayGreen => "integrator call green test (E8 @0x7343dd)",
            Self::DelayYield => "integrator call yield test (E8 @0x73411b)",
            Self::DelayAllway => "integrator call all-way decision (E8 @0x733f1d)",
            Self::DelayStopNoOpp => "integrator call opposing approach (E8 @0x733fb8)",
            Self::DelayStopEmpty => "integrator call upstream search (E8 @0x73401b)",
            Self::DelayCross => "integrator call release crossing test (E8 @0x733f53)",
            Self::DelayRtor => "integrator call right-on-red crossing test (E8 @0x734362)",
            Self::DelayMerge => "integrator call merge test (E8 @0x733cf5)",
            Self::DelayMove => "integrator call speed update (E8 @0x733ada)",
            Self::DelayExitPre => "pre-pass walk call exitClear (E8 @0x730051)",
            Self::DelayExitTurn => "turn test call exitClear (E8 @0x72f9e1)",
            Self::DelayExitAllway => "integrator call exitClear, all-way (E8 @0x733f0a)",
            Self::DelayExitStop => "integrator call exitClear, two-way stop (E8 @0x733f9b)",
            Self::DelayExitLane => "exitClear box loop call lane (E8 @0x72bf2f)",
            Self::DelayEnter0 => "box entry call (E8 @0x72ade8)",
            Self::DelayEnter1 => "box entry call (E8 @0x733f87)",
            Self::DelayEnter2 => "box entry call (E8 @0x734396)",
            Self::DelayEnter3 => "box entry call (E8 @0x7346c0)",
            Self::DelayEnter4 => "box entry call (E8 @0x734769)",
            Self::DelayEnter5 => "box entry call (E8 @0x734826)",
            Self::DelayBoxZero => "box entry call zero-time exit (E8 @0x732394)",
            Self::DelayBoxExit => "integrator call box exit (E8 @0x734979)",
            Self::MicroFinal => "integrator call link move arc (E8 @0x73452c)",
            Self::MicroHorizon => "pre-pass call horizon, links, envelope (E8 @0x735ecc)",
            Self::LookaheadProbe => "car-following call look-ahead (E8 @0x735547)",
            Self::UnblockArc0 => "exitClear call stopped B* arc, dir 0 (E8 @0x72c205)",
            Self::UnblockArc1 => "exitClear call stopped B* arc, dir 1 (E8 @0x72c259)",
            Self::UnblockArc2 => "exitClear call stopped B* arc, link length (E8 @0x72c28b)",
        }
    }

    /// Patch mechanism of this id.
    #[must_use]
    pub const fn kind(self) -> HookKind {
        match self {
            Self::VehicleDtUpdate
            | Self::VehiclePenaltyWriter
            | Self::PipeDtUpdateSubstep
            | Self::VehicleCarStep => HookKind::VtableSlot,
            Self::ShiftRefillEnterLink
            | Self::ShiftRefillOvershoot
            | Self::BusStopDispatch
            | Self::OdSelectKey0
            | Self::OdSelectKey1
            | Self::OdScanStop0
            | Self::OdScanStop1
            | Self::OdScanStop2
            | Self::OdScanStop3
            | Self::OdFillSlotPickNext0
            | Self::OdFillSlotPickNext1
            | Self::OdFillSlotPickNext2
            | Self::OdFillSlotPickNext3
            | Self::SubstepCompactLinks
            | Self::SubstepCompactLots
            | Self::SubstepSortBoxes
            | Self::SubstepSortLots
            | Self::SubstepPrepass
            | Self::SubstepFollowLinks
            | Self::SubstepFollowBoxes
            | Self::SubstepLotFollow
            | Self::SubstepIntegrateLinks
            | Self::SubstepIntegrateBoxes
            | Self::SubstepLotDrive
            | Self::SubstepLotDepart
            | Self::SubstepCull
            | Self::SubstepSpawn
            | Self::LeaderGap
            | Self::HorizonBoxes
            | Self::HorizonLinks
            | Self::HorizonCurve
            | Self::HorizonStopBoxes
            | Self::HorizonStopLinks
            | Self::CrossingCount
            | Self::HeadReleaseStop
            | Self::HeadReleaseCtype
            | Self::HeadReleaseTurn
            | Self::TwoRateLanePass
            | Self::SleepFollowLookup
            | Self::SleepLaneLookup
            | Self::SleepIntents
            | Self::DelayGreen
            | Self::DelayYield
            | Self::DelayAllway
            | Self::DelayStopNoOpp
            | Self::DelayStopEmpty
            | Self::DelayCross
            | Self::DelayRtor
            | Self::DelayMerge
            | Self::DelayMove
            | Self::DelayExitPre
            | Self::DelayExitTurn
            | Self::DelayExitAllway
            | Self::DelayExitStop
            | Self::DelayExitLane
            | Self::DelayEnter0
            | Self::DelayEnter1
            | Self::DelayEnter2
            | Self::DelayEnter3
            | Self::DelayEnter4
            | Self::DelayEnter5
            | Self::DelayBoxZero
            | Self::DelayBoxExit
            | Self::MicroFinal
            | Self::MicroHorizon
            | Self::LookaheadProbe
            | Self::UnblockArc0
            | Self::UnblockArc1
            | Self::UnblockArc2 => HookKind::CallRel32,
            Self::LaneChangeVeto => HookKind::CodeOperand32,
            Self::EntryLaneOpt
            | Self::FastAgentFind
            | Self::FastAgentIndex
            | Self::FastAgentErase
            | Self::FastAgentClear
            | Self::FastCurveTable => HookKind::JmpDetour8,
            Self::SpeedClampOperand | Self::SpeedCheetahOperand => HookKind::MovssAbs32,
        }
    }

    /// Bytes owned at the patch address (slot / operand: 4; call: opcode +
    /// rel32 = 5; detour / `movss` instruction: 8).
    const fn span(self) -> u32 {
        match self.kind() {
            HookKind::VtableSlot | HookKind::CodeOperand32 => 4,
            HookKind::CallRel32 => 5,
            HookKind::JmpDetour8 | HookKind::MovssAbs32 => 8,
        }
    }

    const fn index(self) -> usize {
        self as usize
    }

    const fn from_index(i: u8) -> Option<Self> {
        match i {
            0 => Some(Self::VehicleDtUpdate),
            1 => Some(Self::VehiclePenaltyWriter),
            2 => Some(Self::ShiftRefillEnterLink),
            3 => Some(Self::ShiftRefillOvershoot),
            4 => Some(Self::LaneChangeVeto),
            5 => Some(Self::EntryLaneOpt),
            6 => Some(Self::SpeedClampOperand),
            7 => Some(Self::SpeedCheetahOperand),
            8 => Some(Self::BusStopDispatch),
            9 => Some(Self::OdSelectKey0),
            10 => Some(Self::OdSelectKey1),
            11 => Some(Self::OdScanStop0),
            12 => Some(Self::OdScanStop1),
            13 => Some(Self::OdScanStop2),
            14 => Some(Self::OdScanStop3),
            15 => Some(Self::OdFillSlotPickNext0),
            16 => Some(Self::OdFillSlotPickNext1),
            17 => Some(Self::OdFillSlotPickNext2),
            18 => Some(Self::OdFillSlotPickNext3),
            19 => Some(Self::PipeDtUpdateSubstep),
            20 => Some(Self::VehicleCarStep),
            21 => Some(Self::SubstepCompactLinks),
            22 => Some(Self::SubstepCompactLots),
            23 => Some(Self::SubstepSortBoxes),
            24 => Some(Self::SubstepSortLots),
            25 => Some(Self::SubstepPrepass),
            26 => Some(Self::SubstepFollowLinks),
            27 => Some(Self::SubstepFollowBoxes),
            28 => Some(Self::SubstepLotFollow),
            29 => Some(Self::SubstepIntegrateLinks),
            30 => Some(Self::SubstepIntegrateBoxes),
            31 => Some(Self::SubstepLotDrive),
            32 => Some(Self::SubstepLotDepart),
            33 => Some(Self::SubstepCull),
            34 => Some(Self::SubstepSpawn),
            35 => Some(Self::FastAgentFind),
            36 => Some(Self::FastAgentIndex),
            37 => Some(Self::FastAgentErase),
            38 => Some(Self::FastAgentClear),
            39 => Some(Self::FastCurveTable),
            40 => Some(Self::LeaderGap),
            41 => Some(Self::HorizonBoxes),
            42 => Some(Self::HorizonLinks),
            43 => Some(Self::HorizonCurve),
            44 => Some(Self::HorizonStopBoxes),
            45 => Some(Self::HorizonStopLinks),
            46 => Some(Self::CrossingCount),
            47 => Some(Self::HeadReleaseStop),
            48 => Some(Self::HeadReleaseCtype),
            49 => Some(Self::HeadReleaseTurn),
            50 => Some(Self::TwoRateLanePass),
            51 => Some(Self::SleepFollowLookup),
            52 => Some(Self::SleepLaneLookup),
            53 => Some(Self::SleepIntents),
            54 => Some(Self::DelayGreen),
            55 => Some(Self::DelayYield),
            56 => Some(Self::DelayAllway),
            57 => Some(Self::DelayStopNoOpp),
            58 => Some(Self::DelayStopEmpty),
            59 => Some(Self::DelayCross),
            60 => Some(Self::DelayRtor),
            61 => Some(Self::DelayMerge),
            62 => Some(Self::DelayMove),
            63 => Some(Self::DelayExitPre),
            64 => Some(Self::DelayExitTurn),
            65 => Some(Self::DelayExitAllway),
            66 => Some(Self::DelayExitStop),
            67 => Some(Self::DelayExitLane),
            68 => Some(Self::DelayEnter0),
            69 => Some(Self::DelayEnter1),
            70 => Some(Self::DelayEnter2),
            71 => Some(Self::DelayEnter3),
            72 => Some(Self::DelayEnter4),
            73 => Some(Self::DelayEnter5),
            74 => Some(Self::DelayBoxZero),
            75 => Some(Self::DelayBoxExit),
            76 => Some(Self::MicroFinal),
            77 => Some(Self::MicroHorizon),
            78 => Some(Self::LookaheadProbe),
            79 => Some(Self::UnblockArc0),
            80 => Some(Self::UnblockArc1),
            81 => Some(Self::UnblockArc2),
            _ => None,
        }
    }
}

/// Patches pointer-sized (4-byte) code-pointer slots and `E8` displacements.
pub trait SlotPatcher {
    /// Reads the slot.
    fn read_slot(&self, addr: u32) -> Option<u32>;

    /// Writes `new` if the slot holds `expected`. Returns the value found on
    /// mismatch (`Err(found)`), or `Err(0)` if the slot is unusable.
    ///
    /// # Errors
    /// The found value, as above.
    fn swap_slot(&mut self, addr: u32, expected: u32, new: u32) -> Result<(), u32>;

    /// Reads one code byte (the `E8` opcode check).
    fn read_code_u8(&self, addr: u32) -> Option<u8>;

    /// Reads an unaligned little-endian `u32` from code (an `E8` displacement).
    fn read_rel32(&self, addr: u32) -> Option<u32>;

    /// Writes the unaligned 4-byte displacement at `addr` to `new` if it
    /// holds `expected`, as **one** atomic store (no torn instruction is ever
    /// visible), then flushes the instruction cache. `Err(found)` on
    /// mismatch, `Err(0)` if the bytes are unusable.
    ///
    /// # Errors
    /// The found value, as above.
    fn swap_rel32(&mut self, addr: u32, expected: u32, new: u32) -> Result<(), u32>;

    /// Reads the naturally aligned 8 code bytes at `addr` as one
    /// little-endian `u64` (`None` if unaligned or unreadable).
    fn read_code_u64(&self, addr: u32) -> Option<u64>;

    /// Writes the aligned 4-byte code word at `addr` to `new` if it holds
    /// `expected` (one atomic store), then flushes the instruction cache.
    /// `Err(found)` on mismatch, `Err(0)` if unaligned or unusable.
    ///
    /// # Errors
    /// The found value, as above.
    fn swap_code_u32(&mut self, addr: u32, expected: u32, new: u32) -> Result<(), u32>;

    /// Writes the aligned 8 code bytes at `addr` to `new` if they hold
    /// `expected` (one atomic 8-byte CAS), then flushes the instruction
    /// cache. `Err(found)` on mismatch, `Err(0)` if unaligned or unusable.
    ///
    /// # Errors
    /// The found value, as above.
    fn swap_code_u64(&mut self, addr: u32, expected: u64, new: u64) -> Result<(), u64>;

    /// Makes every code write so far visible to every core running this
    /// process **and** serialises their instruction streams (live:
    /// `FlushProcessWriteBuffers`, an IPI to each such core). Offline memory
    /// has a single observer: no-op.
    fn serialize_cores(&mut self) {}

    /// Keeps the naturally aligned 8-byte code block at `addr` writable
    /// until [`Self::release_code_writable`] (live: one `VirtualProtect`
    /// up front instead of one per CAS, so a multi-step guarded patch never
    /// fails half-way on a protection change). `false` if it could not be
    /// made writable (nothing changed). Offline memory: always `true`.
    fn hold_code_writable(&mut self, _addr: u32) -> bool {
        true
    }

    /// Restores the protection of every block held by
    /// [`Self::hold_code_writable`] (reverse order) and flushes the
    /// instruction cache for them. Offline memory: no-op.
    fn release_code_writable(&mut self) {}
}

/// Attempts [`release_guard`] makes before giving up (each re-reads the
/// block and CASes the original instruction start back; a mismatch other
/// than the guard ends it early).
pub const GUARD_RELEASE_SPINS: u32 = 1024;

/// `jmp rel32` (`E9`) displacement at `from_va` that jumps to `target`.
#[must_use]
pub const fn jmp_rel32(from_va: u32, target: u32) -> u32 {
    target.wrapping_sub(from_va.wrapping_add(5))
}

/// The 8 bytes a [`HookKind::JmpDetour8`] writes at `at`: `E9 rel32` to
/// `to`, padded with three `nop`s so no partial instruction remains.
#[must_use]
pub const fn detour_patch_bytes(at: u32, to: u32) -> [u8; 8] {
    let r = jmp_rel32(at, to).to_le_bytes();
    [0xE9, r[0], r[1], r[2], r[3], 0x90, 0x90, 0x90]
}

/// The 8 bytes a [`HookKind::JmpDetour8`] writes at `at` when only the
/// first `len` original bytes (`5..=8`) are relocated (§36.19): `E9 rel32`
/// to `to`, `nop`s up to `len`, then the ORIGINAL bytes `expected[len..8]`
/// unchanged. The write is still one aligned 8-byte CAS, but the
/// instruction that starts at `entry + len` stays intact (the erase and
/// clear entries `0x726460` / `0x725950` have an instruction boundary at
/// +7, and at `0x725950` byte +7 is the `jbe` the relocated `cmp` feeds).
/// `len = 8` is [`detour_patch_bytes`]. `None` for `len` outside `5..=8`.
#[must_use]
pub const fn detour_patch_bytes_len(
    at: u32,
    to: u32,
    expected: [u8; 8],
    len: usize,
) -> Option<[u8; 8]> {
    if len < 5 || len > 8 {
        return None;
    }
    let r = jmp_rel32(at, to).to_le_bytes();
    let mut b = [0xE9, r[0], r[1], r[2], r[3], 0x90, 0x90, 0x90];
    let mut i = len;
    while i < 8 {
        b[i] = expected[i];
        i += 1;
    }
    Some(b)
}

/// Length of a [`trampoline_bytes`] trampoline.
pub const TRAMPOLINE_LEN: usize = 13;

/// Trampoline placed at `tramp_va` for a detour of `entry_va`: the 8
/// relocated (position-independent) original bytes, then `E9 rel32` back to
/// `entry_va + 8`. Calling `tramp_va` behaves exactly like the original.
#[must_use]
pub const fn trampoline_bytes(
    tramp_va: u32,
    entry_va: u32,
    stolen: [u8; 8],
) -> [u8; TRAMPOLINE_LEN] {
    let r = jmp_rel32(tramp_va.wrapping_add(8), entry_va.wrapping_add(8)).to_le_bytes();
    [
        stolen[0], stolen[1], stolen[2], stolen[3], stolen[4], stolen[5], stolen[6], stolen[7],
        0xE9, r[0], r[1], r[2], r[3],
    ]
}

/// A trampoline for a detour that relocates only the first `len` (`5..=8`)
/// bytes of `stolen` (§36.19): those bytes, then `E9 rel32` back to
/// `entry_va + len`, then `int3` padding to [`TRAMPOLINE_LEN`]. A plain
/// `jmp` leaves EFLAGS as the relocated bytes set them (the `cmp` / `jbe`
/// pair of `0x725950`). `len = 8` is [`trampoline_bytes`]. `None` for
/// `len` outside `5..=8`.
#[must_use]
pub const fn trampoline_bytes_len(
    tramp_va: u32,
    entry_va: u32,
    stolen: [u8; 8],
    len: usize,
) -> Option<[u8; TRAMPOLINE_LEN]> {
    if len < 5 || len > 8 {
        return None;
    }
    let r = jmp_rel32(
        tramp_va.wrapping_add(len as u32),
        entry_va.wrapping_add(len as u32),
    )
    .to_le_bytes();
    let mut b = [0xCC; TRAMPOLINE_LEN];
    let mut i = 0;
    while i < len {
        b[i] = stolen[i];
        i += 1;
    }
    b[len] = 0xE9;
    b[len + 1] = r[0];
    b[len + 2] = r[1];
    b[len + 3] = r[2];
    b[len + 4] = r[3];
    Some(b)
}

/// `true` if the 4 bytes at `addr` lie inside one naturally aligned 8-byte
/// block, so a single 8-byte atomic store (`cmpxchg8b`) can replace them.
/// Both §28.4 sites qualify (`0x72e671`: offset 1, `0x72ae33`: offset 3);
/// three of the six Phase 3c sites do not (`0x72a646`: offset 6;
/// `0x726edf`, `0x726f7f`: offset 7) and go through [`swap_code_operand`]'s
/// guarded protocol instead.
#[must_use]
pub const fn rel32_fits_atomic_block(addr: u32) -> bool {
    addr & 7 <= 4
}

/// Length of a `movss xmm, [abs32]` (`F3 0F 10 /r` + `disp32`).
pub const MOVSS_ABS32_LEN: u32 = 8;
/// Offset of its absolute operand.
pub const MOVSS_ABS32_OPERAND: u32 = 4;
/// `jmp $` (`EB FE`): the spin guard [`swap_abs_operand`] parks the first
/// two instruction bytes on while it rewrites a straddling operand.
pub const JMP_SELF: [u8; 2] = [0xEB, 0xFE];

/// Reads the 4-byte absolute operand of the `movss xmm, [abs32]` at
/// `insn_va` through the naturally aligned 8-byte code block(s) holding it
/// (no unaligned access, works when it straddles two blocks).
pub fn read_abs_operand(patcher: &(impl SlotPatcher + ?Sized), insn_va: u32) -> Option<u32> {
    read_code_operand(patcher, insn_va, MOVSS_ABS32_OPERAND)
}

/// Reads the 4-byte operand at `insn_va + operand_offset` (e.g. an `E8`
/// displacement: `operand_offset = 1`) through the naturally aligned 8-byte
/// code block(s) holding it (works when it straddles two blocks).
pub fn read_code_operand(
    patcher: &(impl SlotPatcher + ?Sized),
    insn_va: u32,
    operand_offset: u32,
) -> Option<u32> {
    let op = insn_va.checked_add(operand_offset)?;
    let a = op & !7;
    let off = (op - a) as usize;
    let wa = patcher.read_code_u64(a)?.to_le_bytes();
    let mut v = [0u8; 4];
    for (i, b) in v.iter_mut().enumerate() {
        let k = off + i;
        *b = if k < 8 {
            *wa.get(k)?
        } else {
            *patcher
                .read_code_u64(a.checked_add(8)?)?
                .to_le_bytes()
                .get(k - 8)?
        };
    }
    Some(u32::from_le_bytes(v))
}

/// Replaces the absolute operand of the `movss xmm, [abs32]` at `insn_va`
/// (`expected` → `new`) without ever exposing a torn instruction, using
/// only naturally aligned 8-byte CASes (`cmpxchg8b`):
///
/// * operand inside one aligned 8-byte block (e.g. `0x76d69b`, offset 3):
///   one CAS of that block;
/// * operand straddling two blocks `A | B` (e.g. `0x41b4cd`, offset 5:
///   3 bytes in `A = 0x41b4c8`, 1 byte in `B = 0x41b4d0`): the instruction
///   start (`insn_va = operand − 4`) is always in `A`, so
///   1. CAS `A`: first two instruction bytes → `EB FE` (`jmp $`), serialise
///      all cores (a thread reaching the instruction now spins; one that
///      had already decoded it finished it at the serialising interrupt);
///   2. CAS `B`: the operand's tail bytes → new, serialise;
///   3. CAS `A`: restore the two instruction bytes **and** write the
///      operand's head bytes in the same atomic step, serialise. Spinning
///      threads fall through into the complete new instruction.
///
///   This is the user-mode form of the kernel's `text_poke_bp` protocol
///   (`jmp $` instead of `int3`, `FlushProcessWriteBuffers` as the sync).
///   Every step is a CAS against the exact bytes we verified or wrote, a
///   failed step 2 undoes step 1, and the guard is never left in place.
///
/// `Err(found)` (the operand found) on mismatch, `Err(0)` if unreadable /
/// unwritable; nothing is changed on error.
///
/// # Errors
/// As above.
pub fn swap_abs_operand(
    patcher: &mut (impl SlotPatcher + ?Sized),
    insn_va: u32,
    expected: u32,
    new: u32,
) -> Result<(), u32> {
    swap_code_operand(patcher, insn_va, MOVSS_ABS32_OPERAND, expected, new)
}

/// [`swap_abs_operand`]'s protocol for any instruction whose 4-byte operand
/// sits at `insn_va + operand_offset` (`1..=4`): `movss xmm, [abs32]`
/// (offset 4) or an `E8 rel32` call (offset 1, the displacement).
///
/// * in-block operand: one aligned 8-byte CAS;
/// * straddling operand: the instruction start (`operand - operand_offset`)
///   is always in block `A` (offset `off - operand_offset`, at most 6, so
///   the two guard bytes fit `A`); `A`'s first two instruction bytes are
///   parked on `EB FE`, the tail goes into `B`, then `A` gets the head
///   bytes and its original instruction start back in one CAS. For a call
///   (`off` 5..=7) the guard covers `E8` plus the first displacement byte;
///   step 3 rewrites both. `0x72a645` (`off` 6): guard at `A + 5`, head
///   `A[6..8]`, tail `B[0..2]`; `0x726ede` / `0x726f7e` (`off` 7): guard at
///   `A + 6`, head `A[7]`, tail `B[0..3]`.
///
/// `Err(found)` on mismatch, `Err(0)` if unreadable / unwritable or the
/// geometry is unsupported; nothing is changed on error.
///
/// # Errors
/// As above.
pub fn swap_code_operand(
    patcher: &mut (impl SlotPatcher + ?Sized),
    insn_va: u32,
    operand_offset: u32,
    expected: u32,
    new: u32,
) -> Result<(), u32> {
    if !(1..=4).contains(&operand_offset) {
        return Err(0);
    }
    let op = insn_va.checked_add(operand_offset).ok_or(0u32)?;
    let a = op & !7;
    let off = (op - a) as usize;
    let nb = new.to_le_bytes();
    if off <= 4 {
        // One block: a single CAS (retried if a neighbouring byte moved).
        for _ in 0..8 {
            let w = patcher.read_code_u64(a).ok_or(0u32)?;
            let mut b = w.to_le_bytes();
            let cur = b.get_mut(off..off + 4).ok_or(0u32)?;
            let found = u32::from_le_bytes([cur[0], cur[1], cur[2], cur[3]]);
            if found != expected {
                return Err(found);
            }
            cur.copy_from_slice(&nb);
            if patcher.swap_code_u64(a, w, u64::from_le_bytes(b)).is_ok() {
                patcher.serialize_cores();
                return Ok(());
            }
        }
        return Err(0);
    }
    // Straddling: `head` operand bytes at A[off..8], `tail` at B[0..tail].
    let b_va = a.checked_add(8).ok_or(0u32)?;
    let head = 8 - off;
    let tail = 4 - head;
    // Instruction start inside A, and both guard bytes inside A.
    let ins = off.checked_sub(operand_offset as usize).ok_or(0u32)?;
    if ins + JMP_SELF.len() > 8 {
        return Err(0);
    }
    let wa = patcher.read_code_u64(a).ok_or(0u32)?;
    let wb = patcher.read_code_u64(b_va).ok_or(0u32)?;
    let (ba, bb) = (wa.to_le_bytes(), wb.to_le_bytes());
    let operand_of = |xa: [u8; 8], xb: [u8; 8]| {
        let mut v = [0u8; 4];
        v[..head].copy_from_slice(&xa[off..]);
        v[head..].copy_from_slice(&xb[..tail]);
        u32::from_le_bytes(v)
    };
    let found = operand_of(ba, bb);
    if found != expected {
        return Err(found);
    }
    // Both blocks stay writable across all three steps (live: one
    // `VirtualProtect` each, restored once at the end), so no step can fail
    // on a protection change while the guard is parked.
    if !patcher.hold_code_writable(a) || !patcher.hold_code_writable(b_va) {
        patcher.release_code_writable();
        return Err(0);
    }
    let r = straddle_steps(
        patcher,
        a,
        b_va,
        ins,
        off,
        head,
        tail,
        (wa, wb),
        nb,
        &operand_of,
    );
    patcher.release_code_writable();
    r
}

/// Steps 1–3 of [`swap_code_operand`]'s straddling protocol (blocks `a` /
/// `b_va` already held writable). The guard is never left in place.
#[allow(clippy::too_many_arguments)]
fn straddle_steps(
    patcher: &mut (impl SlotPatcher + ?Sized),
    a: u32,
    b_va: u32,
    ins: usize,
    off: usize,
    head: usize,
    tail: usize,
    (wa, wb): (u64, u64),
    nb: [u8; 4],
    operand_of: &dyn Fn([u8; 8], [u8; 8]) -> u32,
) -> Result<(), u32> {
    let (ba, bb) = (wa.to_le_bytes(), wb.to_le_bytes());
    let orig = [ba[ins], ba[ins + 1]];
    // 1. Park the instruction on `jmp $`.
    let mut ga = ba;
    ga[ins..ins + 2].copy_from_slice(&JMP_SELF);
    let ga = u64::from_le_bytes(ga);
    if let Err(now) = patcher.swap_code_u64(a, wa, ga) {
        return Err(if now == 0 {
            0
        } else {
            operand_of(now.to_le_bytes(), bb)
        });
    }
    patcher.serialize_cores();
    // 2. Tail bytes (only reachable by a thread that passed the guard,
    //    and none can).
    let mut nbb = bb;
    nbb[..tail].copy_from_slice(&nb[head..]);
    if let Err(now) = patcher.swap_code_u64(b_va, wb, u64::from_le_bytes(nbb)) {
        let mut undone = patcher.swap_code_u64(a, ga, wa).is_ok();
        if !undone {
            // Transient miss: never leave `EB FE` stranded.
            undone = release_guard(patcher, a, ins, orig);
        }
        patcher.serialize_cores();
        return Err(if now == 0 || !undone {
            0
        } else {
            operand_of(ba, now.to_le_bytes())
        });
    }
    patcher.serialize_cores();
    // 3. Head bytes + original instruction start, in one step.
    let mut na = ba;
    na[off..].copy_from_slice(&nb[..head]);
    if patcher
        .swap_code_u64(a, ga, u64::from_le_bytes(na))
        .is_err()
    {
        // Someone rewrote block A under our guard (never cooperative).
        // Undo the tail and make sure the guard is gone, never leave a
        // thread spinning.
        let _ = patcher.swap_code_u64(b_va, u64::from_le_bytes(nbb), wb);
        release_guard(patcher, a, ins, orig);
        patcher.serialize_cores();
        return Err(0);
    }
    patcher.serialize_cores();
    Ok(())
}

/// Swaps the `E8 rel32` displacement of the call at `call_va` from
/// `expected` to `new` without ever exposing a torn instruction: one atomic
/// [`SlotPatcher::swap_rel32`] when `call_va + 1` fits one naturally aligned
/// 8-byte block ([`rel32_fits_atomic_block`]), otherwise
/// [`swap_code_operand`]`(call_va, 1, ..)` (guarded `jmp $` protocol, two
/// aligned 8-byte CASes plus the release, each followed by
/// [`SlotPatcher::serialize_cores`]).
///
/// # Errors
/// `Err(found)` on mismatch, `Err(0)` if unusable; nothing changed on error.
pub fn swap_call_rel32(
    patcher: &mut (impl SlotPatcher + ?Sized),
    call_va: u32,
    expected: u32,
    new: u32,
) -> Result<(), u32> {
    let disp = call_va.checked_add(1).ok_or(0u32)?;
    if rel32_fits_atomic_block(disp) {
        patcher.swap_rel32(disp, expected, new)
    } else {
        swap_code_operand(patcher, call_va, 1, expected, new)
    }
}

/// Puts `orig` back over a `jmp $` guard at `a + ins` while keeping the
/// rest of block `a` as found, retrying a transient CAS / read miss in a
/// bounded spin ([`GUARD_RELEASE_SPINS`]). `true` once no guard is left at
/// `a + ins` (released now, or already gone).
fn release_guard(
    patcher: &mut (impl SlotPatcher + ?Sized),
    a: u32,
    ins: usize,
    orig: [u8; 2],
) -> bool {
    for _ in 0..GUARD_RELEASE_SPINS {
        let Some(w) = patcher.read_code_u64(a) else {
            core::hint::spin_loop();
            continue;
        };
        let mut b = w.to_le_bytes();
        if b.get(ins..ins + 2) != Some(&JMP_SELF[..]) {
            return true;
        }
        b[ins..ins + 2].copy_from_slice(&orig);
        if patcher.swap_code_u64(a, w, u64::from_le_bytes(b)).is_ok() {
            return true;
        }
        core::hint::spin_loop();
    }
    false
}

/// Any [`EngineMemory`] can patch slots (tests, offline images).
impl<M: EngineMemory> SlotPatcher for M {
    fn read_slot(&self, addr: u32) -> Option<u32> {
        self.read_pod::<u32>(addr)
    }

    fn read_code_u8(&self, addr: u32) -> Option<u8> {
        self.read_pod::<u8>(addr)
    }

    fn read_rel32(&self, addr: u32) -> Option<u32> {
        // Byte-wise (no alignment requirement).
        self.read_pod::<[u8; 4]>(addr).map(u32::from_le_bytes)
    }

    fn swap_rel32(&mut self, addr: u32, expected: u32, new: u32) -> Result<(), u32> {
        if !rel32_fits_atomic_block(addr) {
            return Err(0);
        }
        match self.read_rel32(addr) {
            Some(v) if v == expected => {
                if self.write_pod(addr, new.to_le_bytes()) {
                    Ok(())
                } else {
                    Err(0)
                }
            }
            Some(v) => Err(v),
            None => Err(0),
        }
    }

    fn swap_slot(&mut self, addr: u32, expected: u32, new: u32) -> Result<(), u32> {
        if !addr.is_multiple_of(4) {
            return Err(0);
        }
        match self.read_pod::<u32>(addr) {
            Some(v) if v == expected => {
                if self.write_pod(addr, new) {
                    Ok(())
                } else {
                    Err(0)
                }
            }
            Some(v) => Err(v),
            None => Err(0),
        }
    }

    fn read_code_u64(&self, addr: u32) -> Option<u64> {
        if !addr.is_multiple_of(8) {
            return None;
        }
        self.read_pod::<[u8; 8]>(addr).map(u64::from_le_bytes)
    }

    fn swap_code_u32(&mut self, addr: u32, expected: u32, new: u32) -> Result<(), u32> {
        // Same aligned CAS as a slot (offline memory has no I-cache).
        self.swap_slot(addr, expected, new)
    }

    fn swap_code_u64(&mut self, addr: u32, expected: u64, new: u64) -> Result<(), u64> {
        match self.read_code_u64(addr) {
            Some(v) if v == expected => {
                if self.write_pod(addr, new.to_le_bytes()) {
                    Ok(())
                } else {
                    Err(0)
                }
            }
            Some(v) => Err(v),
            None => Err(0),
        }
    }
}

/// Why an install failed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HookError {
    /// This id is already installed.
    AlreadyOwned(HookId),
    /// Another id owns the same slot or original function.
    TargetOwned {
        /// Id being installed.
        id: HookId,
        /// Current owner.
        owner: HookId,
    },
    /// The slot does not hold the expected original (foreign patch).
    ForeignPatch {
        /// Id being installed.
        id: HookId,
        /// Value found in the slot.
        found: u32,
    },
    /// Invalid arguments (zero address/function, unaligned slot, wrong
    /// [`HookKind`] for the id, displacement not atomically patchable).
    Invalid(HookId),
    /// The call site's opcode byte is not `0xE8` (`found`, or `None` if
    /// unreadable).
    NotACall {
        /// Id being installed.
        id: HookId,
        /// Byte found at the call site.
        found: Option<u8>,
    },
    /// Code bytes around a code patch differ from the profile (instruction
    /// prefix of an operand patch, or the 8 bytes under a detour).
    CodeMismatch {
        /// Id being installed.
        id: HookId,
        /// First mismatching (or unreadable) VA.
        at: u32,
    },
    /// The id is not installed (or not a [`HookKind::CodeOperand32`]).
    NotInstalled(HookId),
}

const UNINSTALLED: u8 = 0;
const INSTALLED: u8 = 1;
const ABANDONED: u8 = 2;

#[derive(Debug)]
struct HookEntry {
    state: AtomicU8,
    slot_addr: AtomicU32,
    original: AtomicU32,
    replacement: AtomicU32,
    /// [`HookKind::JmpDetour8`]: the 8 original bytes (little-endian).
    saved: AtomicU64,
    /// [`HookKind::JmpDetour8`]: the 8 bytes written (little-endian), the
    /// value uninstall CASes back from.
    patch: AtomicU64,
}

impl HookEntry {
    const fn new() -> Self {
        Self {
            state: AtomicU8::new(UNINSTALLED),
            slot_addr: AtomicU32::new(0),
            original: AtomicU32::new(0),
            replacement: AtomicU32::new(0),
            saved: AtomicU64::new(0),
            patch: AtomicU64::new(0),
        }
    }
}

/// Outcome of [`HookRegistry::uninstall_all`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UninstallReport {
    /// Slots restored to the original.
    pub restored: u32,
    /// Slots left patched because another tool chained on top of us.
    pub abandoned: u32,
}

/// Lock-free-to-read, `const`-constructible hook registry.
#[derive(Debug)]
pub struct HookRegistry {
    entries: [HookEntry; HookId::COUNT],
    order: [AtomicU8; HookId::COUNT],
    installed: AtomicUsize,
    control: Mutex<()>,
}

impl Default for HookRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl HookRegistry {
    /// Empty registry.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            entries: [const { HookEntry::new() }; HookId::COUNT],
            order: [const { AtomicU8::new(u8::MAX) }; HookId::COUNT],
            installed: AtomicUsize::new(0),
            control: Mutex::new(()),
        }
    }

    fn entry(&self, id: HookId) -> &HookEntry {
        // HookId::index() < COUNT by construction.
        &self.entries[id.index()]
    }

    /// Original function behind `id` (stays valid after uninstall).
    #[inline]
    #[must_use]
    pub fn original(&self, id: HookId) -> Option<u32> {
        match self.entry(id).original.load(Ordering::Acquire) {
            0 => None,
            f => Some(f),
        }
    }

    /// `true` while `id` is patched in.
    #[must_use]
    pub fn is_installed(&self, id: HookId) -> bool {
        self.entry(id).state.load(Ordering::Acquire) == INSTALLED
    }

    /// Number of installed hooks.
    #[must_use]
    pub fn installed_count(&self) -> usize {
        self.installed.load(Ordering::Acquire)
    }

    /// Installs `id` by swapping `slot_addr` from `original` to
    /// `replacement`. Hooks are recorded in install order.
    ///
    /// # Errors
    /// See [`HookError`]. Nothing is patched on error.
    pub fn install(
        &self,
        patcher: &mut impl SlotPatcher,
        id: HookId,
        slot_addr: u32,
        original: u32,
        replacement: u32,
    ) -> Result<(), HookError> {
        let _g = self.control.lock().unwrap_or_else(PoisonError::into_inner);
        if id.kind() != HookKind::VtableSlot
            || slot_addr == 0
            || !slot_addr.is_multiple_of(4)
            || original == 0
            || replacement == 0
        {
            return Err(HookError::Invalid(id));
        }
        self.check_free(id, slot_addr, original)?;
        let e = self.publish(id, slot_addr, original, replacement);
        if let Err(found) = patcher.swap_slot(slot_addr, original, replacement) {
            return Err(HookError::ForeignPatch { id, found });
        }
        self.commit(id, e);
        Ok(())
    }

    /// Installs `id` by redirecting the `E8 rel32` direct call at `call_va`
    /// from `original` to `replacement` (both absolute function VAs): checks
    /// `[call_va] == 0xE8` and that the displacement is exactly
    /// `original - (call_va + 5)`, then swaps it atomically (one 8-byte CAS
    /// if it fits a naturally aligned block, otherwise the guarded `jmp $`
    /// protocol of [`swap_code_operand`], see [`swap_call_rel32`]). Recorded
    /// in install order like a slot hook; [`Self::original`] returns
    /// `original`.
    ///
    /// # Errors
    /// [`HookError::Invalid`] (wrong kind, zero VA), [`HookError::AlreadyOwned`],
    /// [`HookError::TargetOwned`] (overlapping bytes),
    /// [`HookError::NotACall`] or [`HookError::ForeignPatch`] (found
    /// displacement). Nothing is patched on error.
    pub fn install_call_site(
        &self,
        patcher: &mut impl SlotPatcher,
        id: HookId,
        call_va: u32,
        original: u32,
        replacement: u32,
    ) -> Result<(), HookError> {
        let _g = self.control.lock().unwrap_or_else(PoisonError::into_inner);
        if id.kind() != HookKind::CallRel32
            || call_va == 0
            || call_va > u32::MAX - 5
            || original == 0
            || replacement == 0
        {
            return Err(HookError::Invalid(id));
        }
        self.check_free(id, call_va, original)?;
        match patcher.read_code_u8(call_va) {
            Some(0xE8) => {}
            found => return Err(HookError::NotACall { id, found }),
        }
        let expected = crate::profiles::call_rel32(call_va, original);
        let ours = crate::profiles::call_rel32(call_va, replacement);
        let e = self.publish(id, call_va, original, replacement);
        if let Err(found) = swap_call_rel32(patcher, call_va, expected, ours) {
            return Err(HookError::ForeignPatch { id, found });
        }
        self.commit(id, e);
        Ok(())
    }

    /// Installs `id` by swapping the aligned 4-byte instruction operand at
    /// `operand_va` from `original` to `replacement`, after checking that the
    /// bytes right before it are exactly `prefix` (the opcode / ModRM of the
    /// instruction that owns the operand). [`Self::original`] returns the
    /// original operand. Toggle with [`Self::toggle_operand`].
    ///
    /// # Errors
    /// [`HookError::Invalid`] (wrong kind, zero / unaligned / equal values),
    /// [`HookError::AlreadyOwned`], [`HookError::TargetOwned`],
    /// [`HookError::CodeMismatch`] (prefix) or [`HookError::ForeignPatch`]
    /// (operand). Nothing is patched on error.
    pub fn install_code_operand(
        &self,
        patcher: &mut impl SlotPatcher,
        id: HookId,
        operand_va: u32,
        prefix: &[u8],
        original: u32,
        replacement: u32,
    ) -> Result<(), HookError> {
        let _g = self.control.lock().unwrap_or_else(PoisonError::into_inner);
        let plen = u32::try_from(prefix.len()).unwrap_or(u32::MAX);
        if id.kind() != HookKind::CodeOperand32
            || operand_va == 0
            || !operand_va.is_multiple_of(4)
            || operand_va < plen
            || original == replacement
        {
            return Err(HookError::Invalid(id));
        }
        self.check_free(id, operand_va, original)?;
        let start = operand_va - plen;
        for (i, want) in (0u32..).zip(prefix) {
            let at = start + i;
            if patcher.read_code_u8(at) != Some(*want) {
                return Err(HookError::CodeMismatch { id, at });
            }
        }
        let e = self.publish(id, operand_va, original, replacement);
        if let Err(found) = patcher.swap_code_u32(operand_va, original, replacement) {
            return Err(HookError::ForeignPatch { id, found });
        }
        self.commit(id, e);
        Ok(())
    }

    /// Switches an installed [`HookKind::CodeOperand32`] between our value
    /// (`patched`) and the original (kill switch bypass), keeping ownership.
    /// Idempotent.
    ///
    /// # Errors
    /// [`HookError::NotInstalled`], or [`HookError::ForeignPatch`] if the
    /// operand holds neither value (left untouched).
    pub fn toggle_operand(
        &self,
        patcher: &mut impl SlotPatcher,
        id: HookId,
        patched: bool,
    ) -> Result<(), HookError> {
        let _g = self.control.lock().unwrap_or_else(PoisonError::into_inner);
        let e = self.entry(id);
        if id.kind() != HookKind::CodeOperand32 || e.state.load(Ordering::Acquire) != INSTALLED {
            return Err(HookError::NotInstalled(id));
        }
        let addr = e.slot_addr.load(Ordering::Acquire);
        let ours = e.replacement.load(Ordering::Acquire);
        let orig = e.original.load(Ordering::Acquire);
        let (from, to) = if patched { (orig, ours) } else { (ours, orig) };
        match patcher.swap_code_u32(addr, from, to) {
            Ok(()) => Ok(()),
            Err(found) if found == to => Ok(()),
            Err(found) => Err(HookError::ForeignPatch { id, found }),
        }
    }

    /// Installs `id` ([`HookKind::MovssAbs32`]) by swapping the absolute
    /// operand of the `movss xmm, [abs32]` at `insn_va` (whose first 4
    /// bytes must be exactly `prefix`) from `original` to `replacement`
    /// with [`swap_abs_operand`] (safe even when the operand straddles an
    /// 8-byte block). [`Self::original`] returns `original`; uninstall
    /// swaps it back the same way.
    ///
    /// # Errors
    /// [`HookError::Invalid`] (wrong kind, zero VA / values, equal values),
    /// [`HookError::AlreadyOwned`], [`HookError::TargetOwned`],
    /// [`HookError::CodeMismatch`] (prefix) or [`HookError::ForeignPatch`]
    /// (operand; `found = 0` if the code was unwritable). Nothing is
    /// patched on error.
    pub fn install_abs_operand(
        &self,
        patcher: &mut impl SlotPatcher,
        id: HookId,
        insn_va: u32,
        prefix: &[u8; 4],
        original: u32,
        replacement: u32,
    ) -> Result<(), HookError> {
        let _g = self.control.lock().unwrap_or_else(PoisonError::into_inner);
        if id.kind() != HookKind::MovssAbs32
            || insn_va == 0
            || insn_va.checked_add(MOVSS_ABS32_LEN).is_none()
            || original == 0
            || replacement == 0
            || original == replacement
        {
            return Err(HookError::Invalid(id));
        }
        self.check_free(id, insn_va, original)?;
        for (at, want) in (insn_va..).zip(prefix) {
            if patcher.read_code_u8(at) != Some(*want) {
                return Err(HookError::CodeMismatch { id, at });
            }
        }
        let e = self.publish(id, insn_va, original, replacement);
        if let Err(found) = swap_abs_operand(patcher, insn_va, original, replacement) {
            return Err(HookError::ForeignPatch { id, found });
        }
        self.commit(id, e);
        Ok(())
    }

    /// Installs `id` as an `E9 rel32 90 90 90` detour over the 8 bytes at the
    /// 8-byte aligned `entry_va` (which must hold exactly `expected`) to
    /// `replacement`. `trampoline` must already hold
    /// [`trampoline_bytes`]`(trampoline, entry_va, expected)` and stay mapped
    /// for the process lifetime; [`Self::original`] returns it.
    ///
    /// # Errors
    /// [`HookError::Invalid`] (wrong kind, zero VA, `entry_va` not 8-aligned),
    /// [`HookError::AlreadyOwned`], [`HookError::TargetOwned`] or
    /// [`HookError::CodeMismatch`]. Nothing is patched on error.
    pub fn install_jmp_detour(
        &self,
        patcher: &mut impl SlotPatcher,
        id: HookId,
        entry_va: u32,
        expected: [u8; 8],
        trampoline: u32,
        replacement: u32,
    ) -> Result<(), HookError> {
        self.install_jmp_detour_len(patcher, id, entry_va, expected, 8, trampoline, replacement)
    }

    /// [`Self::install_jmp_detour`] relocating only the first `len`
    /// (`5..=8`) bytes (§36.19): writes [`detour_patch_bytes_len`] (one
    /// 8-byte CAS whose bytes `len..8` equal the original), so the
    /// instruction at `entry_va + len` stays intact. `trampoline` must
    /// already hold [`trampoline_bytes_len`]`(trampoline, entry_va,
    /// expected, len)`. Uninstall CASes the exact 8 original bytes back.
    ///
    /// # Errors
    /// As [`Self::install_jmp_detour`]; [`HookError::Invalid`] also for
    /// `len` outside `5..=8`.
    #[allow(clippy::too_many_arguments)]
    pub fn install_jmp_detour_len(
        &self,
        patcher: &mut impl SlotPatcher,
        id: HookId,
        entry_va: u32,
        expected: [u8; 8],
        len: usize,
        trampoline: u32,
        replacement: u32,
    ) -> Result<(), HookError> {
        let _g = self.control.lock().unwrap_or_else(PoisonError::into_inner);
        let Some(patch) = detour_patch_bytes_len(entry_va, replacement, expected, len) else {
            return Err(HookError::Invalid(id));
        };
        if id.kind() != HookKind::JmpDetour8
            || entry_va == 0
            || !entry_va.is_multiple_of(8)
            || trampoline == 0
            || replacement == 0
        {
            return Err(HookError::Invalid(id));
        }
        self.check_free(id, entry_va, trampoline)?;
        let old = u64::from_le_bytes(expected);
        if patcher.read_code_u64(entry_va) != Some(old) {
            return Err(HookError::CodeMismatch { id, at: entry_va });
        }
        let new = u64::from_le_bytes(patch);
        let e = self.publish(id, entry_va, trampoline, replacement);
        e.saved.store(old, Ordering::Release);
        e.patch.store(new, Ordering::Release);
        if patcher.swap_code_u64(entry_va, old, new).is_err() {
            return Err(HookError::CodeMismatch { id, at: entry_va });
        }
        self.commit(id, e);
        Ok(())
    }

    /// Single-owner checks: `id` free, and no other live hook overlaps
    /// `[addr, addr + span)` or (slot hooks) shares `original`.
    fn check_free(&self, id: HookId, addr: u32, original: u32) -> Result<(), HookError> {
        let e = self.entry(id);
        if e.state.load(Ordering::Acquire) != UNINSTALLED {
            return Err(HookError::AlreadyOwned(id));
        }
        let lo = u64::from(addr);
        let hi = lo + u64::from(id.span());
        for other in HookId::ALL {
            if other == id {
                continue;
            }
            let o = self.entry(other);
            if o.state.load(Ordering::Acquire) == UNINSTALLED {
                continue;
            }
            let olo = u64::from(o.slot_addr.load(Ordering::Acquire));
            let ohi = olo + u64::from(other.span());
            let overlap = lo < ohi && olo < hi;
            // Two vtable slots holding the same function would be one target
            // patched twice; call sites legitimately share their callee.
            let same_fn = id.kind() == HookKind::VtableSlot
                && other.kind() == HookKind::VtableSlot
                && o.original.load(Ordering::Acquire) == original;
            if overlap || same_fn {
                return Err(HookError::TargetOwned { id, owner: other });
            }
        }
        Ok(())
    }

    /// Publishes the original before the patch goes live (rule 4).
    fn publish(&self, id: HookId, addr: u32, original: u32, replacement: u32) -> &HookEntry {
        let e = self.entry(id);
        e.slot_addr.store(addr, Ordering::Release);
        e.replacement.store(replacement, Ordering::Release);
        e.original.store(original, Ordering::Release);
        e
    }

    fn commit(&self, id: HookId, e: &HookEntry) {
        e.state.store(INSTALLED, Ordering::Release);
        let n = self.installed.load(Ordering::Acquire);
        if let Some(o) = self.order.get(n) {
            o.store(id as u8, Ordering::Release);
        }
        self.installed.store(n + 1, Ordering::Release);
    }

    /// Restores one entry (CAS back to the original); `true` if restored,
    /// `false` if abandoned (someone chained on top of us).
    fn restore(patcher: &mut impl SlotPatcher, id: HookId, e: &HookEntry) -> bool {
        let addr = e.slot_addr.load(Ordering::Acquire);
        let ours = e.replacement.load(Ordering::Acquire);
        let orig = e.original.load(Ordering::Acquire);
        let ok = match id.kind() {
            HookKind::VtableSlot => patcher.swap_slot(addr, ours, orig).is_ok(),
            HookKind::CallRel32 => swap_call_rel32(
                patcher,
                addr,
                crate::profiles::call_rel32(addr, ours),
                crate::profiles::call_rel32(addr, orig),
            )
            .is_ok(),
            // Already back on the original (kill-switch toggle) = restored.
            HookKind::CodeOperand32 => match patcher.swap_code_u32(addr, ours, orig) {
                Ok(()) => true,
                Err(found) => found == orig,
            },
            HookKind::JmpDetour8 => {
                let written = match e.patch.load(Ordering::Acquire) {
                    0 => u64::from_le_bytes(detour_patch_bytes(addr, ours)),
                    p => p,
                };
                patcher
                    .swap_code_u64(addr, written, e.saved.load(Ordering::Acquire))
                    .is_ok()
            }
            HookKind::MovssAbs32 => match swap_abs_operand(patcher, addr, ours, orig) {
                Ok(()) => true,
                Err(found) => found == orig,
            },
        };
        e.state
            .store(if ok { UNINSTALLED } else { ABANDONED }, Ordering::Release);
        // `original` is intentionally kept (rule 4).
        ok
    }

    /// Uninstalls `id` only if it is the most recently installed hook (keeps
    /// the reverse-order discipline; used to roll back a partially installed
    /// group). `None` if `id` is not on top.
    pub fn uninstall_last(&self, patcher: &mut impl SlotPatcher, id: HookId) -> Option<bool> {
        let _g = self.control.lock().unwrap_or_else(PoisonError::into_inner);
        let n = self.installed.load(Ordering::Acquire);
        let top = n.checked_sub(1)?;
        let slot = self.order.get(top)?;
        if HookId::from_index(slot.load(Ordering::Acquire)) != Some(id) {
            return None;
        }
        slot.store(u8::MAX, Ordering::Release);
        self.installed.store(top, Ordering::Release);
        Some(Self::restore(patcher, id, self.entry(id)))
    }

    /// Uninstalls every hook in reverse install order.
    pub fn uninstall_all(&self, patcher: &mut impl SlotPatcher) -> UninstallReport {
        let _g = self.control.lock().unwrap_or_else(PoisonError::into_inner);
        let mut report = UninstallReport::default();
        let n = self.installed.load(Ordering::Acquire);
        for i in (0..n).rev() {
            let Some(id) = self
                .order
                .get(i)
                .and_then(|o| HookId::from_index(o.swap(u8::MAX, Ordering::AcqRel)))
            else {
                continue;
            };
            if Self::restore(patcher, id, self.entry(id)) {
                report.restored += 1;
            } else {
                report.abandoned += 1;
            }
        }
        self.installed.store(0, Ordering::Release);
        report
    }
}

/// What [`HookGate::dispatch`] did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    /// The callback ran with the switch armed.
    Ran,
    /// The callback ran in "tripped" mode (one-shot restore work).
    RanTripped,
    /// The callback was skipped (poisoned after a panic while tripped).
    Bypassed,
    /// The callback panicked; the switch is now tripped.
    Panicked,
}

/// Per-runtime hook entry gate: in-flight accounting + panic barrier.
#[derive(Debug, Default)]
pub struct HookGate {
    in_flight: AtomicU32,
    poisoned: AtomicBool,
    panics: AtomicU32,
    calls: AtomicU64,
}

struct InFlight<'a>(&'a AtomicU32);

impl Drop for InFlight<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

impl HookGate {
    /// Fresh gate.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            in_flight: AtomicU32::new(0),
            poisoned: AtomicBool::new(false),
            panics: AtomicU32::new(0),
            calls: AtomicU64::new(0),
        }
    }

    /// Hook bodies currently executing (drain waits for 0).
    #[must_use]
    pub fn in_flight(&self) -> u32 {
        self.in_flight.load(Ordering::Acquire)
    }

    /// Panics caught so far.
    #[must_use]
    pub fn panics(&self) -> u32 {
        self.panics.load(Ordering::Relaxed)
    }

    /// Hook entries so far.
    #[must_use]
    pub fn calls(&self) -> u64 {
        self.calls.load(Ordering::Relaxed)
    }

    /// `true` once a callback panicked while already tripped: the gate then
    /// skips callbacks entirely.
    #[must_use]
    pub fn is_poisoned(&self) -> bool {
        self.poisoned.load(Ordering::Acquire)
    }

    /// Runs `f(tripped)` behind the panic barrier. The caller always calls
    /// the original function afterwards, whatever the outcome.
    ///
    /// `tripped == true` means the kill switch is set: `f` must not do normal
    /// work, only a cheap one-shot vanilla restore (or nothing).
    pub fn dispatch(&self, kill: &KillSwitch, f: impl FnOnce(bool)) -> Outcome {
        self.in_flight.fetch_add(1, Ordering::AcqRel);
        let _g = InFlight(&self.in_flight);
        self.calls.fetch_add(1, Ordering::Relaxed);
        if self.poisoned.load(Ordering::Acquire) {
            return Outcome::Bypassed;
        }
        let tripped = kill.is_tripped();
        match catch_unwind(AssertUnwindSafe(|| f(tripped))) {
            Ok(()) if tripped => Outcome::RanTripped,
            Ok(()) => Outcome::Ran,
            Err(_) => {
                self.panics.fetch_add(1, Ordering::Relaxed);
                kill.trip(TripReason::Panic);
                if tripped {
                    self.poisoned.store(true, Ordering::Release);
                }
                Outcome::Panicked
            }
        }
    }
}

/// Saves MXCSR and the x87 control word, loads the defaults (`0x1F80`,
/// `0x027F`) for Rust code, and restores the game's values on drop.
///
/// D3D9 and MSVC game code may run with non-default rounding / precision /
/// flush-to-zero; Rust math must neither see nor leak those changes.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[derive(Debug)]
pub struct FpEnvGuard {
    mxcsr: u32,
    fpucw: u16,
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
impl FpEnvGuard {
    /// Default MXCSR (all exceptions masked, round-to-nearest, no FTZ/DAZ).
    pub const DEFAULT_MXCSR: u32 = 0x1f80;
    /// Default x87 control word (all exceptions masked, 53-bit, nearest).
    pub const DEFAULT_FPUCW: u16 = 0x027f;

    /// Saves the current environment and loads the defaults.
    #[must_use]
    pub fn enter() -> Self {
        let (mxcsr, fpucw) = read_fp_env();
        write_fp_env(Self::DEFAULT_MXCSR, Self::DEFAULT_FPUCW);
        Self { mxcsr, fpucw }
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
impl Drop for FpEnvGuard {
    fn drop(&mut self) {
        write_fp_env(self.mxcsr, self.fpucw);
    }
}

/// Reads `(MXCSR, x87 control word)`.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[must_use]
pub fn read_fp_env() -> (u32, u16) {
    let mut mxcsr = 0u32;
    let mut fpucw = 0u16;
    // SAFETY: stmxcsr/fnstcw only store 4/2 bytes into the given locals.
    unsafe {
        core::arch::asm!(
            "stmxcsr [{m}]",
            "fnstcw [{c}]",
            m = in(reg) &raw mut mxcsr,
            c = in(reg) &raw mut fpucw,
            options(nostack, preserves_flags),
        );
    }
    (mxcsr, fpucw)
}

/// Loads `(MXCSR, x87 control word)`.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub fn write_fp_env(mxcsr: u32, fpucw: u16) {
    // SAFETY: ldmxcsr/fldcw only read the given locals. Reserved MXCSR bits
    // are never set by callers (values come from stmxcsr or the defaults).
    unsafe {
        core::arch::asm!(
            "ldmxcsr [{m}]",
            "fldcw [{c}]",
            m = in(reg) &raw const mxcsr,
            c = in(reg) &raw const fpucw,
            options(nostack, preserves_flags, readonly),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::{EngineMemory, SparseMemory};

    const SLOT: u32 = 0x00d2_6ba4;
    const ORIG: u32 = 0x0083_e5a0;
    const OURS: u32 = 0x1000_1000;

    fn mem() -> SparseMemory {
        let mut m = SparseMemory::new();
        m.map_zeroed(SLOT - 0x20, 0x40);
        m.poke(SLOT, ORIG);
        m
    }

    #[test]
    fn install_and_uninstall_round_trip() {
        let mut m = mem();
        let reg = HookRegistry::new();
        assert_eq!(reg.original(HookId::VehicleDtUpdate), None);
        reg.install(&mut m, HookId::VehicleDtUpdate, SLOT, ORIG, OURS)
            .unwrap();
        assert!(reg.is_installed(HookId::VehicleDtUpdate));
        assert_eq!(m.read_slot(SLOT), Some(OURS));
        assert_eq!(reg.original(HookId::VehicleDtUpdate), Some(ORIG));
        assert_eq!(
            reg.install(&mut m, HookId::VehicleDtUpdate, SLOT, ORIG, OURS),
            Err(HookError::AlreadyOwned(HookId::VehicleDtUpdate))
        );
        let r = reg.uninstall_all(&mut m);
        assert_eq!(
            r,
            UninstallReport {
                restored: 1,
                abandoned: 0
            }
        );
        assert_eq!(m.read_slot(SLOT), Some(ORIG));
        assert!(!reg.is_installed(HookId::VehicleDtUpdate));
        assert_eq!(
            reg.original(HookId::VehicleDtUpdate),
            Some(ORIG),
            "original pointer stays valid for late callers"
        );
        // Re-install after a clean uninstall is allowed.
        reg.install(&mut m, HookId::VehicleDtUpdate, SLOT, ORIG, OURS)
            .unwrap();
        assert_eq!(reg.installed_count(), 1);
    }

    #[test]
    fn foreign_patch_fails_closed() {
        let mut m = mem();
        m.poke(SLOT, 0x2222_2222u32);
        let reg = HookRegistry::new();
        assert_eq!(
            reg.install(&mut m, HookId::VehicleDtUpdate, SLOT, ORIG, OURS),
            Err(HookError::ForeignPatch {
                id: HookId::VehicleDtUpdate,
                found: 0x2222_2222
            })
        );
        assert_eq!(m.read_slot(SLOT), Some(0x2222_2222), "untouched");
        assert!(!reg.is_installed(HookId::VehicleDtUpdate));
        assert_eq!(
            reg.install(&mut m, HookId::VehicleDtUpdate, SLOT + 1, ORIG, OURS),
            Err(HookError::Invalid(HookId::VehicleDtUpdate))
        );
    }

    #[test]
    fn chained_patch_is_abandoned_not_clobbered() {
        let mut m = mem();
        let reg = HookRegistry::new();
        reg.install(&mut m, HookId::VehicleDtUpdate, SLOT, ORIG, OURS)
            .unwrap();
        // Another tool hooks on top of us after we installed.
        m.poke(SLOT, 0x3333_3333u32);
        let r = reg.uninstall_all(&mut m);
        assert_eq!(r.abandoned, 1);
        assert_eq!(m.read_slot(SLOT), Some(0x3333_3333));
        assert_eq!(
            reg.install(&mut m, HookId::VehicleDtUpdate, SLOT, ORIG, OURS),
            Err(HookError::AlreadyOwned(HookId::VehicleDtUpdate)),
            "abandoned hooks are never re-owned"
        );
    }

    const ENTER: u32 = 0x0072_e670;
    const OVER: u32 = 0x0072_ae32;
    const SHIFT: u32 = 0x0072_95e0;
    const STUB: u32 = 0x1000_2000;

    /// The two §28.4 call sites with their exact retail bytes.
    fn code() -> SparseMemory {
        let mut m = SparseMemory::new();
        m.map(
            ENTER - 3,
            vec![0x90, 0x90, 0x90, 0xe8, 0x6b, 0xaf, 0xff, 0xff, 0x90],
        );
        m.map(
            OVER - 2,
            vec![0x90, 0x90, 0xe8, 0xa9, 0xe7, 0xff, 0xff, 0x90],
        );
        m
    }

    fn bytes(m: &SparseMemory, va: u32) -> [u8; 5] {
        let mut b = [0u8; 5];
        assert!(m.read_bytes(va, &mut b));
        b
    }

    #[test]
    fn call_site_patch_round_trips_with_exact_bytes() {
        use crate::profiles::call_rel32;
        let mut m = code();
        let reg = HookRegistry::new();
        reg.install_call_site(&mut m, HookId::ShiftRefillEnterLink, ENTER, SHIFT, STUB)
            .unwrap();
        reg.install_call_site(&mut m, HookId::ShiftRefillOvershoot, OVER, SHIFT, STUB)
            .unwrap();
        assert_eq!(reg.installed_count(), 2);
        for va in [ENTER, OVER] {
            let b = bytes(&m, va);
            assert_eq!(b[0], 0xe8, "opcode untouched");
            let rel = u32::from_le_bytes([b[1], b[2], b[3], b[4]]);
            assert_eq!(rel, call_rel32(va, STUB));
            assert_eq!(va.wrapping_add(5).wrapping_add(rel), STUB, "call → stub");
        }
        // Neighbouring bytes untouched.
        assert_eq!(m.read_pod::<u8>(ENTER - 1), Some(0x90));
        assert_eq!(m.read_pod::<u8>(ENTER + 5), Some(0x90));
        assert_eq!(reg.original(HookId::ShiftRefillEnterLink), Some(SHIFT));
        assert_eq!(reg.original(HookId::ShiftRefillOvershoot), Some(SHIFT));

        let r = reg.uninstall_all(&mut m);
        assert_eq!((r.restored, r.abandoned), (2, 0));
        assert_eq!(bytes(&m, ENTER), [0xe8, 0x6b, 0xaf, 0xff, 0xff]);
        assert_eq!(bytes(&m, OVER), [0xe8, 0xa9, 0xe7, 0xff, 0xff]);
        assert_eq!(
            reg.original(HookId::ShiftRefillEnterLink),
            Some(SHIFT),
            "original stays valid for in-flight callers"
        );
        // Re-install after a clean restore.
        reg.install_call_site(&mut m, HookId::ShiftRefillEnterLink, ENTER, SHIFT, STUB)
            .unwrap();
    }

    #[test]
    fn call_site_mismatch_fails_closed() {
        let reg = HookRegistry::new();
        // Not a call (someone put a `jmp rel32` there).
        let mut m = code();
        m.poke(ENTER, 0xe9u8);
        assert_eq!(
            reg.install_call_site(&mut m, HookId::ShiftRefillEnterLink, ENTER, SHIFT, STUB),
            Err(HookError::NotACall {
                id: HookId::ShiftRefillEnterLink,
                found: Some(0xe9)
            })
        );
        assert_eq!(
            bytes(&m, ENTER),
            [0xe9, 0x6b, 0xaf, 0xff, 0xff],
            "untouched"
        );
        // A call, but to somewhere else (foreign redirect).
        let mut m = code();
        m.poke(OVER + 1, 0x0102_0304u32);
        assert_eq!(
            reg.install_call_site(&mut m, HookId::ShiftRefillOvershoot, OVER, SHIFT, STUB),
            Err(HookError::ForeignPatch {
                id: HookId::ShiftRefillOvershoot,
                found: 0x0102_0304
            })
        );
        assert_eq!(m.read_rel32(OVER + 1), Some(0x0102_0304));
        assert!(!reg.is_installed(HookId::ShiftRefillOvershoot));
        // Unmapped.
        let mut empty = SparseMemory::new();
        assert_eq!(
            reg.install_call_site(&mut empty, HookId::ShiftRefillOvershoot, OVER, SHIFT, STUB),
            Err(HookError::NotACall {
                id: HookId::ShiftRefillOvershoot,
                found: None
            })
        );
        // Wrong kind either way; a straddling displacement is no longer
        // refused up front (guarded protocol), but still needs an `E8`.
        let mut m = code();
        assert_eq!(
            reg.install(&mut m, HookId::ShiftRefillEnterLink, 0x1000, SHIFT, STUB),
            Err(HookError::Invalid(HookId::ShiftRefillEnterLink))
        );
        assert_eq!(
            reg.install_call_site(&mut m, HookId::VehicleDtUpdate, ENTER, SHIFT, STUB),
            Err(HookError::Invalid(HookId::VehicleDtUpdate))
        );
        assert!(rel32_fits_atomic_block(ENTER + 1) && rel32_fits_atomic_block(OVER + 1));
        assert!(!rel32_fits_atomic_block(0x0072_e675));
        assert_eq!(
            reg.install_call_site(
                &mut m,
                HookId::ShiftRefillEnterLink,
                0x0072_e674,
                SHIFT,
                STUB
            ),
            Err(HookError::NotACall {
                id: HookId::ShiftRefillEnterLink,
                found: Some(0xff)
            })
        );
        assert_eq!(reg.installed_count(), 0);
    }

    #[test]
    fn call_site_chained_patch_is_abandoned_and_overlaps_are_refused() {
        let mut m = code();
        let reg = HookRegistry::new();
        reg.install_call_site(&mut m, HookId::ShiftRefillEnterLink, ENTER, SHIFT, STUB)
            .unwrap();
        // The other id cannot claim overlapping bytes.
        assert_eq!(
            reg.install_call_site(&mut m, HookId::ShiftRefillOvershoot, ENTER, SHIFT, STUB),
            Err(HookError::TargetOwned {
                id: HookId::ShiftRefillOvershoot,
                owner: HookId::ShiftRefillEnterLink
            })
        );
        // Another tool re-targets the call after us: never clobbered.
        m.poke(ENTER + 1, 0x7777_7777u32);
        let r = reg.uninstall_all(&mut m);
        assert_eq!((r.restored, r.abandoned), (0, 1));
        assert_eq!(m.read_rel32(ENTER + 1), Some(0x7777_7777));
        assert_eq!(
            reg.install_call_site(&mut m, HookId::ShiftRefillEnterLink, ENTER, SHIFT, STUB),
            Err(HookError::AlreadyOwned(HookId::ShiftRefillEnterLink))
        );
    }

    #[test]
    fn mixed_hooks_uninstall_in_reverse_and_roll_back_last() {
        let mut m = mem();
        m.map(
            ENTER - 3,
            vec![0x90, 0x90, 0x90, 0xe8, 0x6b, 0xaf, 0xff, 0xff, 0x90],
        );
        m.map(
            OVER - 2,
            vec![0x90, 0x90, 0xe8, 0xa9, 0xe7, 0xff, 0xff, 0x90],
        );
        let reg = HookRegistry::new();
        reg.install(&mut m, HookId::VehicleDtUpdate, SLOT, ORIG, OURS)
            .unwrap();
        reg.install_call_site(&mut m, HookId::ShiftRefillEnterLink, ENTER, SHIFT, STUB)
            .unwrap();
        // Not on top: refused.
        assert_eq!(reg.uninstall_last(&mut m, HookId::VehicleDtUpdate), None);
        reg.install_call_site(&mut m, HookId::ShiftRefillOvershoot, OVER, SHIFT, STUB)
            .unwrap();
        // Roll back the top one (partial group install).
        assert_eq!(
            reg.uninstall_last(&mut m, HookId::ShiftRefillOvershoot),
            Some(true)
        );
        assert_eq!(bytes(&m, OVER), [0xe8, 0xa9, 0xe7, 0xff, 0xff]);
        assert_eq!(reg.installed_count(), 2);
        let r = reg.uninstall_all(&mut m);
        assert_eq!((r.restored, r.abandoned), (2, 0));
        assert_eq!(bytes(&m, ENTER), [0xe8, 0x6b, 0xaf, 0xff, 0xff]);
        assert_eq!(m.read_slot(SLOT), Some(ORIG));
    }

    const VETO_INSN: u32 = 0x0073_1e78;
    const VETO_OPERAND: u32 = 0x0073_1e7c;
    const RANGE_200: u32 = 0x00d2_2dd0;
    const RANGE_35: u32 = 0x00d2_13c8;
    const MOVSS_PREFIX: [u8; 4] = [0xf3, 0x0f, 0x10, 0x05];

    /// `movss xmm0, [0xD22DD0]` at `0x731e78` (§27.3 retail bytes).
    fn veto_code() -> SparseMemory {
        let mut m = SparseMemory::new();
        m.map(
            VETO_INSN - 8,
            vec![
                0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, // pad
                0xf3, 0x0f, 0x10, 0x05, 0xd0, 0x2d, 0xd2, 0x00, // movss
                0x8d, 0x54, 0x24, 0x2c, // lea edx, [esp+0x2c]
            ],
        );
        m
    }

    #[test]
    fn code_operand_cas_patch_toggle_and_restore() {
        let mut m = veto_code();
        let reg = HookRegistry::new();
        let id = HookId::LaneChangeVeto;
        reg.install_code_operand(&mut m, id, VETO_OPERAND, &MOVSS_PREFIX, RANGE_200, RANGE_35)
            .unwrap();
        assert!(reg.is_installed(id));
        assert_eq!(m.read_slot(VETO_OPERAND), Some(RANGE_35));
        let mut insn = [0u8; 12];
        assert!(m.read_bytes(VETO_INSN, &mut insn));
        assert_eq!(
            insn,
            [
                0xf3, 0x0f, 0x10, 0x05, 0xc8, 0x13, 0xd2, 0x00, 0x8d, 0x54, 0x24, 0x2c
            ],
            "only the operand changes"
        );
        assert_eq!(reg.original(id), Some(RANGE_200));
        // Kill-switch toggle keeps ownership, both directions idempotent.
        reg.toggle_operand(&mut m, id, false).unwrap();
        assert_eq!(m.read_slot(VETO_OPERAND), Some(RANGE_200));
        reg.toggle_operand(&mut m, id, false).unwrap();
        reg.toggle_operand(&mut m, id, true).unwrap();
        assert_eq!(m.read_slot(VETO_OPERAND), Some(RANGE_35));
        assert!(reg.is_installed(id));
        // Toggled off, then uninstalled: counts as restored.
        reg.toggle_operand(&mut m, id, false).unwrap();
        let r = reg.uninstall_all(&mut m);
        assert_eq!((r.restored, r.abandoned), (1, 0));
        assert_eq!(m.read_slot(VETO_OPERAND), Some(RANGE_200));
        assert_eq!(
            reg.toggle_operand(&mut m, id, true),
            Err(HookError::NotInstalled(id))
        );
        // Re-install, uninstall while patched: exact original back.
        reg.install_code_operand(&mut m, id, VETO_OPERAND, &MOVSS_PREFIX, RANGE_200, RANGE_35)
            .unwrap();
        let r = reg.uninstall_all(&mut m);
        assert_eq!((r.restored, r.abandoned), (1, 0));
        let mut insn2 = [0u8; 8];
        assert!(m.read_bytes(VETO_INSN, &mut insn2));
        assert_eq!(insn2, [0xf3, 0x0f, 0x10, 0x05, 0xd0, 0x2d, 0xd2, 0x00]);
    }

    #[test]
    fn code_operand_mismatch_fails_closed() {
        let reg = HookRegistry::new();
        let id = HookId::LaneChangeVeto;
        // Different instruction (movsd prefix f2).
        let mut m = veto_code();
        m.poke(VETO_INSN, 0xf2u8);
        assert_eq!(
            reg.install_code_operand(&mut m, id, VETO_OPERAND, &MOVSS_PREFIX, RANGE_200, RANGE_35),
            Err(HookError::CodeMismatch { id, at: VETO_INSN })
        );
        assert_eq!(m.read_slot(VETO_OPERAND), Some(RANGE_200), "untouched");
        // Foreign operand.
        let mut m = veto_code();
        m.poke(VETO_OPERAND, 0x0123_4567u32);
        assert_eq!(
            reg.install_code_operand(&mut m, id, VETO_OPERAND, &MOVSS_PREFIX, RANGE_200, RANGE_35),
            Err(HookError::ForeignPatch {
                id,
                found: 0x0123_4567
            })
        );
        assert!(!reg.is_installed(id));
        // Unaligned operand, wrong kind, no-op patch.
        let mut m = veto_code();
        for (va, kind_id, a, b) in [
            (VETO_OPERAND + 1, id, RANGE_200, RANGE_35),
            (VETO_OPERAND, HookId::EntryLaneOpt, RANGE_200, RANGE_35),
            (VETO_OPERAND, id, RANGE_200, RANGE_200),
        ] {
            assert_eq!(
                reg.install_code_operand(&mut m, kind_id, va, &MOVSS_PREFIX, a, b),
                Err(HookError::Invalid(kind_id))
            );
        }
        // Chained foreign patch after us: abandoned, never clobbered.
        reg.install_code_operand(&mut m, id, VETO_OPERAND, &MOVSS_PREFIX, RANGE_200, RANGE_35)
            .unwrap();
        m.poke(VETO_OPERAND, 0x00d0_0000u32);
        assert_eq!(
            reg.toggle_operand(&mut m, id, false),
            Err(HookError::ForeignPatch {
                id,
                found: 0x00d0_0000
            })
        );
        let r = reg.uninstall_all(&mut m);
        assert_eq!((r.restored, r.abandoned), (0, 1));
        assert_eq!(m.read_slot(VETO_OPERAND), Some(0x00d0_0000));
    }

    // -- Ultra-Cheetah `movss [abs32]` operands (straddling and in-block).

    const CLAMP_INSN: u32 = 0x0041_b4c9;
    const CHEETAH_INSN: u32 = 0x0076_d697;
    const TWO: u32 = 0x00cf_850c;
    const CELL: u32 = 0x1003_0040;
    const CLAMP: [u8; 19] = [
        0xf3, 0x0f, 0x10, 0x05, 0x0c, 0x85, 0xcf, 0x00, 0xf3, 0x0f, 0x10, 0x8e, 0x84, 0x01, 0x00,
        0x00, 0x0f, 0x2f, 0xc8,
    ];
    const CHEETAH: [u8; 8] = [0xf3, 0x0f, 0x10, 0x0d, 0x0c, 0x85, 0xcf, 0x00];

    fn speed_code() -> SparseMemory {
        let mut m = SparseMemory::new();
        let mut clamp = vec![0xccu8; 0x20];
        clamp[1..20].copy_from_slice(&CLAMP);
        m.map(0x0041_b4c8, clamp);
        let mut ch = vec![0xccu8; 0x18];
        ch[7..15].copy_from_slice(&CHEETAH);
        m.map(0x0076_d690, ch);
        m
    }

    /// Records every code state a concurrent decoder could observe: a
    /// snapshot of the instruction after each aligned 8-byte CAS.
    struct Recorder<'a> {
        m: &'a mut SparseMemory,
        insn: u32,
        seen: Vec<[u8; 8]>,
        serializations: u32,
        fail_cas_at: Option<usize>,
        cas: usize,
        /// A second CAS index that fails (transient miss).
        fail_cas_also: Option<usize>,
        /// Blocks held writable / release calls / refuse every hold.
        holds: Vec<u32>,
        releases: u32,
        refuse_hold: bool,
    }

    impl Recorder<'_> {
        fn snap(&mut self) {
            let mut b = [0u8; 8];
            assert!(self.m.read_bytes(self.insn, &mut b));
            self.seen.push(b);
        }
    }

    impl SlotPatcher for Recorder<'_> {
        fn read_slot(&self, addr: u32) -> Option<u32> {
            self.m.read_slot(addr)
        }
        fn swap_slot(&mut self, addr: u32, expected: u32, new: u32) -> Result<(), u32> {
            self.m.swap_slot(addr, expected, new)
        }
        fn read_code_u8(&self, addr: u32) -> Option<u8> {
            self.m.read_code_u8(addr)
        }
        fn read_rel32(&self, addr: u32) -> Option<u32> {
            self.m.read_rel32(addr)
        }
        fn swap_rel32(&mut self, addr: u32, expected: u32, new: u32) -> Result<(), u32> {
            self.m.swap_rel32(addr, expected, new)
        }
        fn read_code_u64(&self, addr: u32) -> Option<u64> {
            self.m.read_code_u64(addr)
        }
        fn swap_code_u32(&mut self, addr: u32, expected: u32, new: u32) -> Result<(), u32> {
            self.m.swap_code_u32(addr, expected, new)
        }
        fn swap_code_u64(&mut self, addr: u32, expected: u64, new: u64) -> Result<(), u64> {
            assert!(addr.is_multiple_of(8), "only aligned 8-byte CASes");
            let n = self.cas;
            self.cas += 1;
            if self.fail_cas_at == Some(n) || self.fail_cas_also == Some(n) {
                // A foreign writer got there first.
                return Err(expected ^ 0xff00_0000_0000_0000);
            }
            let r = self.m.swap_code_u64(addr, expected, new);
            self.snap();
            r
        }
        fn serialize_cores(&mut self) {
            self.serializations += 1;
        }
        fn hold_code_writable(&mut self, addr: u32) -> bool {
            assert!(addr.is_multiple_of(8));
            if self.refuse_hold {
                return false;
            }
            self.holds.push(addr);
            true
        }
        fn release_code_writable(&mut self) {
            self.releases += 1;
        }
    }

    fn movss(prefix: [u8; 4], operand: u32) -> [u8; 8] {
        let o = operand.to_le_bytes();
        [
            prefix[0], prefix[1], prefix[2], prefix[3], o[0], o[1], o[2], o[3],
        ]
    }

    #[test]
    fn straddling_operand_uses_jmp_self_guard_and_restores_exactly() {
        assert_eq!(CLAMP_INSN + 4, 0x0041_b4cd);
        assert!(
            !rel32_fits_atomic_block(CLAMP_INSN + 4),
            "straddles 0x41b4d0"
        );
        let mut m = speed_code();
        let p05 = [0xf3, 0x0f, 0x10, 0x05];
        let old = movss(p05, TWO);
        let new = movss(p05, CELL);
        assert_eq!(read_abs_operand(&m, CLAMP_INSN), Some(TWO));
        let mut r = Recorder {
            m: &mut m,
            insn: CLAMP_INSN,
            seen: Vec::new(),
            serializations: 0,
            fail_cas_at: None,
            cas: 0,
            fail_cas_also: None,
            holds: Vec::new(),
            releases: 0,
            refuse_hold: false,
        };
        swap_abs_operand(&mut r, CLAMP_INSN, TWO, CELL).unwrap();
        assert_eq!(r.cas, 3, "guard, tail, head + release");
        assert_eq!(r.serializations, 3);
        // Every observable state: guarded (`jmp $`) or the complete new insn.
        let [g1, g2, done] = [r.seen[0], r.seen[1], r.seen[2]];
        assert_eq!(&g1[..2], &JMP_SELF);
        assert_eq!(&g1[2..], &old[2..], "guard only");
        assert_eq!(&g2[..2], &JMP_SELF);
        assert_eq!(g2[7], new[7], "tail written under the guard");
        assert_eq!(done, new);
        for s in &r.seen {
            assert!(s[..2] == JMP_SELF || *s == new, "torn state {s:02x?}");
        }
        assert_eq!(read_abs_operand(&m, CLAMP_INSN), Some(CELL));
        let mut all = [0u8; 19];
        assert!(m.read_bytes(CLAMP_INSN, &mut all));
        assert_eq!(&all[8..], &CLAMP[8..], "next instructions untouched");
        assert_eq!(m.read_code_u8(CLAMP_INSN - 1), Some(0xcc));
        // Mismatch: nothing written.
        assert_eq!(swap_abs_operand(&mut m, CLAMP_INSN, TWO, CELL), Err(CELL));
        // Back, through the same guarded protocol.
        swap_abs_operand(&mut m, CLAMP_INSN, CELL, TWO).unwrap();
        assert!(m.read_bytes(CLAMP_INSN, &mut all));
        assert_eq!(all, CLAMP);
    }

    #[test]
    fn straddling_operand_failures_never_leave_the_guard() {
        for fail_at in 0..3 {
            let mut m = speed_code();
            let mut r = Recorder {
                m: &mut m,
                insn: CLAMP_INSN,
                seen: Vec::new(),
                serializations: 0,
                fail_cas_at: Some(fail_at),
                cas: 0,
                fail_cas_also: None,
                holds: Vec::new(),
                releases: 0,
                refuse_hold: false,
            };
            assert!(swap_abs_operand(&mut r, CLAMP_INSN, TWO, CELL).is_err());
            let mut all = [0u8; 19];
            assert!(m.read_bytes(CLAMP_INSN, &mut all));
            assert_eq!(all, CLAMP, "step {fail_at}: exact original bytes");
        }
    }

    /// P1-8: a transient miss while undoing step 1 (tail CAS failed, then
    /// the first restore CAS of block A failed too) is retried until the
    /// `EB FE` guard is gone; both blocks are held writable across all
    /// steps and released once; a refused hold changes nothing.
    #[test]
    fn straddling_guard_release_retries_and_blocks_stay_writable() {
        let mut m = speed_code();
        let mut r = Recorder {
            m: &mut m,
            insn: CLAMP_INSN,
            seen: Vec::new(),
            serializations: 0,
            fail_cas_at: Some(1),
            cas: 0,
            fail_cas_also: Some(2),
            holds: Vec::new(),
            releases: 0,
            refuse_hold: false,
        };
        assert!(swap_abs_operand(&mut r, CLAMP_INSN, TWO, CELL).is_err());
        assert!(
            r.cas >= 4,
            "guard, tail (fails), undo (fails), retried release"
        );
        assert_eq!(r.holds, vec![0x0041_b4c8, 0x0041_b4d0]);
        assert_eq!(r.releases, 1, "protection restored once, at the end");
        let mut all = [0u8; 19];
        assert!(m.read_bytes(CLAMP_INSN, &mut all));
        assert_eq!(all, CLAMP, "guard released, exact original bytes");
        // Success path: both blocks held, released once.
        let mut r = Recorder {
            m: &mut m,
            insn: CLAMP_INSN,
            seen: Vec::new(),
            serializations: 0,
            fail_cas_at: None,
            cas: 0,
            fail_cas_also: None,
            holds: Vec::new(),
            releases: 0,
            refuse_hold: false,
        };
        swap_abs_operand(&mut r, CLAMP_INSN, TWO, CELL).unwrap();
        assert_eq!((r.holds.len(), r.releases, r.cas), (2, 1, 3));
        swap_abs_operand(&mut m, CLAMP_INSN, CELL, TWO).unwrap();
        // `VirtualProtect` refused: nothing written at all.
        let mut r = Recorder {
            m: &mut m,
            insn: CLAMP_INSN,
            seen: Vec::new(),
            serializations: 0,
            fail_cas_at: None,
            cas: 0,
            fail_cas_also: None,
            holds: Vec::new(),
            releases: 0,
            refuse_hold: true,
        };
        assert_eq!(swap_abs_operand(&mut r, CLAMP_INSN, TWO, CELL), Err(0));
        assert_eq!((r.cas, r.releases), (0, 1));
        assert!(m.read_bytes(CLAMP_INSN, &mut all));
        assert_eq!(all, CLAMP);
    }

    #[test]
    fn in_block_operand_is_one_cas() {
        assert_eq!(CHEETAH_INSN + 4, 0x0076_d69b);
        assert!(rel32_fits_atomic_block(CHEETAH_INSN + 4));
        let mut m = speed_code();
        let p0d = [0xf3, 0x0f, 0x10, 0x0d];
        let mut r = Recorder {
            m: &mut m,
            insn: CHEETAH_INSN,
            seen: Vec::new(),
            serializations: 0,
            fail_cas_at: None,
            cas: 0,
            fail_cas_also: None,
            holds: Vec::new(),
            releases: 0,
            refuse_hold: false,
        };
        swap_abs_operand(&mut r, CHEETAH_INSN, TWO, CELL).unwrap();
        assert_eq!(r.cas, 1);
        assert_eq!(r.seen, vec![movss(p0d, CELL)]);
        assert_eq!(read_abs_operand(&m, CHEETAH_INSN), Some(CELL));
        assert_eq!(
            swap_abs_operand(&mut m, CHEETAH_INSN, 1, 2),
            Err(CELL),
            "mismatch"
        );
        swap_abs_operand(&mut m, CHEETAH_INSN, CELL, TWO).unwrap();
        let mut b = [0u8; 8];
        assert!(m.read_bytes(CHEETAH_INSN, &mut b));
        assert_eq!(b, CHEETAH);
        assert_eq!(m.read_code_u8(CHEETAH_INSN + 8), Some(0xcc));
    }

    #[test]
    fn abs_operand_hooks_install_restore_and_fail_closed() {
        let reg = HookRegistry::new();
        let mut m = speed_code();
        let clamp = HookId::SpeedClampOperand;
        let cheetah = HookId::SpeedCheetahOperand;
        let p05 = [0xf3, 0x0f, 0x10, 0x05];
        let p0d = [0xf3, 0x0f, 0x10, 0x0d];
        // Wrong prefix (xmm0 vs xmm1) fails closed.
        assert_eq!(
            reg.install_abs_operand(&mut m, cheetah, CHEETAH_INSN, &p05, TWO, CELL),
            Err(HookError::CodeMismatch {
                id: cheetah,
                at: CHEETAH_INSN + 3
            })
        );
        for (id, va, a, b) in [
            (HookId::LaneChangeVeto, CLAMP_INSN, TWO, CELL),
            (clamp, 0, TWO, CELL),
            (clamp, CLAMP_INSN, TWO, TWO),
            (clamp, CLAMP_INSN, TWO, 0),
        ] {
            assert_eq!(
                reg.install_abs_operand(&mut m, id, va, &p05, a, b),
                Err(HookError::Invalid(id))
            );
        }
        reg.install_abs_operand(&mut m, clamp, CLAMP_INSN, &p05, TWO, CELL)
            .unwrap();
        reg.install_abs_operand(&mut m, cheetah, CHEETAH_INSN, &p0d, TWO, CELL)
            .unwrap();
        assert_eq!(reg.original(clamp), Some(TWO));
        assert_eq!(
            reg.install_abs_operand(&mut m, clamp, CLAMP_INSN, &p05, TWO, CELL),
            Err(HookError::AlreadyOwned(clamp))
        );
        assert_eq!(read_abs_operand(&m, CLAMP_INSN), Some(CELL));
        assert_eq!(read_abs_operand(&m, CHEETAH_INSN), Some(CELL));
        let r = reg.uninstall_all(&mut m);
        assert_eq!((r.restored, r.abandoned), (2, 0));
        let mut all = [0u8; 19];
        assert!(m.read_bytes(CLAMP_INSN, &mut all));
        assert_eq!(all, CLAMP);
        let mut b = [0u8; 8];
        assert!(m.read_bytes(CHEETAH_INSN, &mut b));
        assert_eq!(b, CHEETAH);
        // Foreign operand: refused; chained foreign patch: abandoned.
        let mut m2 = speed_code();
        m2.poke(CHEETAH_INSN + 4, 0x0123_4567u32);
        assert_eq!(
            reg.install_abs_operand(&mut m2, cheetah, CHEETAH_INSN, &p0d, TWO, CELL),
            Err(HookError::ForeignPatch {
                id: cheetah,
                found: 0x0123_4567
            })
        );
        reg.install_abs_operand(&mut m, cheetah, CHEETAH_INSN, &p0d, TWO, CELL)
            .unwrap();
        m.poke(CHEETAH_INSN + 4, 0x0bad_0bad_u32);
        let r = reg.uninstall_all(&mut m);
        assert_eq!((r.restored, r.abandoned), (0, 1));
        assert_eq!(read_abs_operand(&m, CHEETAH_INSN), Some(0x0bad_0bad));
    }

    // -- Phase 3c (§29.3 / §33.1) OD persistence call sites: three of the
    //    six `E8` displacements straddle an 8-byte block.

    const SELECT_KEY: u32 = 0x0083_c570;
    const SCAN_STOP: u32 = 0x0072_4b30;
    const OD_STUB_A: u32 = 0x1000_5000;
    const OD_STUB_B: u32 = 0x1000_6000;
    const OD_SITES: [(HookId, u32, u32); 6] = [
        (HookId::OdSelectKey0, 0x0072_a5d8, SELECT_KEY),
        (HookId::OdSelectKey1, 0x0072_a645, SELECT_KEY),
        (HookId::OdScanStop0, 0x0072_6dc8, SCAN_STOP),
        (HookId::OdScanStop1, 0x0072_6e58, SCAN_STOP),
        (HookId::OdScanStop2, 0x0072_6ede, SCAN_STOP),
        (HookId::OdScanStop3, 0x0072_6f7e, SCAN_STOP),
    ];
    /// Slot 59 (`SelectKey` sites) and `ReserveStops` (`ScanStop` sites).
    const OD_RANGES: [(u32, usize); 2] = [(0x0072_a5c0, 0xa0), (0x0072_6dc0, 0x1d0)];

    /// Both code ranges, `int3` filler around the six exact retail
    /// `E8 rel32` calls.
    fn od_code() -> SparseMemory {
        use crate::profiles::call_rel32;
        let mut m = SparseMemory::new();
        let mut bufs = OD_RANGES.map(|(_, len)| vec![0xccu8; len]);
        for (_, site, target) in OD_SITES {
            let r = usize::from(site < OD_RANGES[0].0);
            let o = (site - OD_RANGES[r].0) as usize;
            bufs[r][o] = 0xe8;
            bufs[r][o + 1..o + 5].copy_from_slice(&call_rel32(site, target).to_le_bytes());
        }
        for ((base, _), buf) in OD_RANGES.into_iter().zip(bufs) {
            m.map(base, buf);
        }
        m
    }

    fn od_snapshot(m: &SparseMemory) -> Vec<Vec<u8>> {
        OD_RANGES
            .iter()
            .map(|&(base, len)| {
                let mut b = vec![0u8; len];
                assert!(m.read_bytes(base, &mut b));
                b
            })
            .collect()
    }

    fn call_target(m: &SparseMemory, site: u32) -> u32 {
        let b = bytes(m, site);
        assert_eq!(b[0], 0xe8, "opcode at {site:#x}");
        let rel = u32::from_le_bytes([b[1], b[2], b[3], b[4]]);
        site.wrapping_add(5).wrapping_add(rel)
    }

    #[test]
    fn od_call_site_geometry_matches_section_29_3() {
        // 0x72a5d9 & 7 = 1, 0x726dc9 & 7 = 1, 0x726e59 & 7 = 1: one block.
        assert!(rel32_fits_atomic_block(0x0072_a5d9));
        assert!(rel32_fits_atomic_block(0x0072_6dc9));
        assert!(rel32_fits_atomic_block(0x0072_6e59));
        // 0x72a646 & 7 = 6 (straddles 0x72a648); 0x726edf & 7 = 7 and
        // 0x726f7f & 7 = 7 (straddle 0x726ee0 / 0x726f80).
        assert!(!rel32_fits_atomic_block(0x0072_a646));
        assert!(!rel32_fits_atomic_block(0x0072_6edf));
        assert!(!rel32_fits_atomic_block(0x0072_6f7f));
        // The slot-88 ReserveStops probe sites are verified, never patched.
        assert!(rel32_fits_atomic_block(0x0072_79f4));
        assert!(!rel32_fits_atomic_block(0x0072_7a16));
        let m = od_code();
        for (_, site, target) in OD_SITES {
            assert_eq!(call_target(&m, site), target);
            assert_eq!(
                read_code_operand(&m, site, 1),
                Some(crate::profiles::call_rel32(site, target))
            );
        }
    }

    #[test]
    fn straddling_call_site_uses_jmp_self_guard_and_restores_exactly() {
        use crate::profiles::call_rel32;
        for (_, site, target) in OD_SITES
            .into_iter()
            .filter(|s| !rel32_fits_atomic_block(s.1 + 1))
        {
            let mut m = od_code();
            let original = od_snapshot(&m);
            let mut old = [0u8; 8];
            assert!(m.read_bytes(site, &mut old));
            let (from, to) = (call_rel32(site, target), call_rel32(site, OD_STUB_A));
            let mut r = Recorder {
                m: &mut m,
                insn: site,
                seen: Vec::new(),
                serializations: 0,
                fail_cas_at: None,
                cas: 0,
                fail_cas_also: None,
                holds: Vec::new(),
                releases: 0,
                refuse_hold: false,
            };
            swap_call_rel32(&mut r, site, from, to).unwrap();
            assert_eq!(r.cas, 3, "{site:#x}: guard, tail, head + release");
            assert_eq!(r.serializations, 3);
            let mut new = old;
            new[1..5].copy_from_slice(&to.to_le_bytes());
            let [g1, g2, done] = [r.seen[0], r.seen[1], r.seen[2]];
            // Step 1: only the instruction start is parked on `jmp $`.
            assert_eq!(&g1[..2], &JMP_SELF);
            assert_eq!(&g1[2..], &old[2..], "guard only");
            // Step 2: tail bytes (in the next block) written under the guard.
            let off = ((site + 1) & 7) as usize;
            let head = 8 - off;
            assert_eq!(&g2[..2], &JMP_SELF);
            assert_eq!(&g2[1 + head..5], &new[1 + head..5]);
            assert_eq!(&g2[5..], &old[5..]);
            assert_eq!(done, new);
            for s in &r.seen {
                assert!(s[..2] == JMP_SELF || *s == new, "torn state {s:02x?}");
            }
            assert_eq!(call_target(&m, site), OD_STUB_A);
            // Mismatch: nothing written.
            assert_eq!(swap_call_rel32(&mut m, site, from, to), Err(to));
            // Back through the same guarded protocol: byte-exact.
            swap_call_rel32(&mut m, site, to, from).unwrap();
            assert_eq!(od_snapshot(&m), original, "{site:#x}");
        }
    }

    #[test]
    fn straddling_call_site_failures_never_leave_the_guard() {
        use crate::profiles::call_rel32;
        for (_, site, target) in OD_SITES
            .into_iter()
            .filter(|s| !rel32_fits_atomic_block(s.1 + 1))
        {
            for fail_at in 0..3 {
                let mut m = od_code();
                let original = od_snapshot(&m);
                let mut r = Recorder {
                    m: &mut m,
                    insn: site,
                    seen: Vec::new(),
                    serializations: 0,
                    fail_cas_at: Some(fail_at),
                    cas: 0,
                    fail_cas_also: None,
                    holds: Vec::new(),
                    releases: 0,
                    refuse_hold: false,
                };
                assert!(
                    swap_call_rel32(
                        &mut r,
                        site,
                        call_rel32(site, target),
                        call_rel32(site, OD_STUB_A)
                    )
                    .is_err()
                );
                assert_eq!(
                    od_snapshot(&m),
                    original,
                    "{site:#x} step {fail_at}: exact original bytes"
                );
            }
        }
    }

    #[test]
    fn in_block_call_site_is_one_rel32_swap() {
        use crate::profiles::call_rel32;
        for (_, site, target) in OD_SITES
            .into_iter()
            .filter(|s| rel32_fits_atomic_block(s.1 + 1))
        {
            let mut m = od_code();
            let original = od_snapshot(&m);
            let mut r = Recorder {
                m: &mut m,
                insn: site,
                seen: Vec::new(),
                serializations: 0,
                fail_cas_at: None,
                cas: 0,
                fail_cas_also: None,
                holds: Vec::new(),
                releases: 0,
                refuse_hold: false,
            };
            swap_call_rel32(
                &mut r,
                site,
                call_rel32(site, target),
                call_rel32(site, OD_STUB_B),
            )
            .unwrap();
            assert_eq!(r.cas, 0, "{site:#x}: rel32 path, no guard");
            assert_eq!(r.serializations, 0);
            assert_eq!(call_target(&m, site), OD_STUB_B);
            swap_call_rel32(
                &mut m,
                site,
                call_rel32(site, OD_STUB_B),
                call_rel32(site, target),
            )
            .unwrap();
            assert_eq!(od_snapshot(&m), original);
        }
    }

    #[test]
    fn od_call_sites_install_roll_back_and_restore_byte_exact() {
        let mut m = od_code();
        let original = od_snapshot(&m);
        let reg = HookRegistry::new();
        for (id, site, target) in OD_SITES {
            let stub = if target == SELECT_KEY {
                OD_STUB_A
            } else {
                OD_STUB_B
            };
            assert_eq!(id.kind(), HookKind::CallRel32);
            reg.install_call_site(&mut m, id, site, target, stub)
                .unwrap();
            assert!(reg.is_installed(id));
            assert_eq!(reg.original(id), Some(target));
            assert_eq!(call_target(&m, site), stub);
        }
        assert_eq!(reg.installed_count(), 6);
        // A neighbour's bytes are never claimed twice.
        assert_eq!(
            reg.install_call_site(&mut m, HookId::BusStopDispatch, 0x0072_a646, 1, 2),
            Err(HookError::TargetOwned {
                id: HookId::BusStopDispatch,
                owner: HookId::OdSelectKey1
            })
        );
        // All-or-nothing rollback, newest first (what `SdAdmit` does on a
        // partial failure): the straddling sites go back guarded.
        for (id, ..) in OD_SITES.iter().rev().take(3) {
            assert_eq!(reg.uninstall_last(&mut m, *id), Some(true));
        }
        assert_eq!(reg.installed_count(), 3);
        let r = reg.uninstall_all(&mut m);
        assert_eq!((r.restored, r.abandoned), (3, 0));
        assert_eq!(od_snapshot(&m), original, "byte-exact restore");
    }

    /// §34.4: the four `FillSlot -> PickNext` sites (`0x728cec`'s
    /// displacement straddles `0x728cf0`) install, retarget and roll back
    /// byte-exactly, newest first.
    #[test]
    fn od_pick_next_steering_sites_install_and_roll_back_byte_exact() {
        use crate::profiles::call_rel32;
        const PICK_NEXT: u32 = 0x0089_c110;
        const BASE: u32 = 0x0072_8ae0;
        const SITES: [(HookId, u32); 4] = [
            (HookId::OdFillSlotPickNext0, 0x0072_8aef),
            (HookId::OdFillSlotPickNext1, 0x0072_8b3b),
            (HookId::OdFillSlotPickNext2, 0x0072_8ca1),
            (HookId::OdFillSlotPickNext3, 0x0072_8cec),
        ];
        let mut buf = vec![0xccu8; 0x220];
        for (_, site) in SITES {
            let o = (site - BASE) as usize;
            buf[o] = 0xe8;
            buf[o + 1..o + 5].copy_from_slice(&call_rel32(site, PICK_NEXT).to_le_bytes());
        }
        let mut m = SparseMemory::new();
        m.map(BASE, buf.clone());
        assert_eq!((0x0072_8cec + 1) / 8, 0x0072_8ced / 8);
        assert_ne!(0x0072_8ced / 8, (0x0072_8ced + 3) / 8, "site 3 straddles");
        let reg = HookRegistry::new();
        for (id, site) in SITES {
            assert_eq!(id.kind(), HookKind::CallRel32);
            reg.install_call_site(&mut m, id, site, PICK_NEXT, OD_STUB_A)
                .unwrap();
            assert_eq!(reg.original(id), Some(PICK_NEXT));
            assert_eq!(call_target(&m, site), OD_STUB_A);
        }
        assert_eq!(reg.installed_count(), 4);
        // A wrong original is refused (fail closed, nothing written).
        let reg2 = HookRegistry::new();
        let mut m2 = SparseMemory::new();
        m2.map(BASE, buf.clone());
        assert!(
            reg2.install_call_site(
                &mut m2,
                HookId::OdFillSlotPickNext3,
                0x0072_8cec,
                0x1234_5678,
                OD_STUB_A
            )
            .is_err()
        );
        assert_eq!(call_target(&m2, 0x0072_8cec), PICK_NEXT);
        for (id, _) in SITES.iter().rev() {
            assert_eq!(reg.uninstall_last(&mut m, *id), Some(true));
        }
        let mut back = vec![0u8; buf.len()];
        assert!(m.read_bytes(BASE, &mut back));
        assert_eq!(back, buf, "byte-exact restore");
        assert_eq!(HookId::from_index(18), Some(HookId::OdFillSlotPickNext3));
        assert_eq!(HookId::from_index(19), Some(HookId::PipeDtUpdateSubstep));
        assert_eq!(HookId::from_index(20), Some(HookId::VehicleCarStep));
        assert_eq!(HookId::from_index(21), Some(HookId::SubstepCompactLinks));
        assert_eq!(HookId::from_index(34), Some(HookId::SubstepSpawn));
        assert_eq!(HookId::from_index(35), Some(HookId::FastAgentFind));
        assert_eq!(HookId::from_index(39), Some(HookId::FastCurveTable));
        assert_eq!(HookId::from_index(40), Some(HookId::LeaderGap));
        assert_eq!(HookId::from_index(41), Some(HookId::HorizonBoxes));
        assert_eq!(HookId::from_index(42), Some(HookId::HorizonLinks));
        assert_eq!(HookId::from_index(43), Some(HookId::HorizonCurve));
        assert_eq!(HookId::from_index(46), Some(HookId::CrossingCount));
        assert_eq!(HookId::from_index(47), Some(HookId::HeadReleaseStop));
        assert_eq!(HookId::from_index(49), Some(HookId::HeadReleaseTurn));
        assert_eq!(HookId::from_index(50), Some(HookId::TwoRateLanePass));
        assert_eq!(HookId::from_index(51), Some(HookId::SleepFollowLookup));
        assert_eq!(HookId::from_index(52), Some(HookId::SleepLaneLookup));
        assert_eq!(HookId::from_index(53), Some(HookId::SleepIntents));
        assert_eq!(HookId::from_index(54), Some(HookId::DelayGreen));
        assert_eq!(HookId::from_index(62), Some(HookId::DelayMove));
        assert_eq!(HookId::from_index(67), Some(HookId::DelayExitLane));
        assert_eq!(HookId::from_index(75), Some(HookId::DelayBoxExit));
        assert_eq!(HookId::from_index(76), Some(HookId::MicroFinal));
        assert_eq!(HookId::from_index(77), Some(HookId::MicroHorizon));
        assert_eq!(HookId::from_index(78), Some(HookId::LookaheadProbe));
        assert_eq!(HookId::from_index(79), Some(HookId::UnblockArc0));
        assert_eq!(HookId::from_index(80), Some(HookId::UnblockArc1));
        assert_eq!(HookId::from_index(81), Some(HookId::UnblockArc2));
        assert_eq!(HookId::from_index(82), None);
        assert_eq!(HookId::LeaderGap.kind(), HookKind::CallRel32);
        assert_eq!(HookId::LeaderGap.span(), 5);
        for id in [
            HookId::HorizonBoxes,
            HookId::HorizonLinks,
            HookId::HorizonCurve,
            HookId::HorizonStopBoxes,
            HookId::HorizonStopLinks,
            HookId::CrossingCount,
            HookId::HeadReleaseStop,
            HookId::HeadReleaseCtype,
            HookId::HeadReleaseTurn,
            HookId::TwoRateLanePass,
            HookId::SleepFollowLookup,
            HookId::SleepLaneLookup,
            HookId::SleepIntents,
            HookId::DelayGreen,
            HookId::DelayYield,
            HookId::DelayAllway,
            HookId::DelayStopNoOpp,
            HookId::DelayStopEmpty,
            HookId::DelayCross,
            HookId::DelayRtor,
            HookId::DelayMerge,
            HookId::DelayMove,
            HookId::DelayExitPre,
            HookId::DelayExitTurn,
            HookId::DelayExitAllway,
            HookId::DelayExitStop,
            HookId::DelayExitLane,
            HookId::DelayEnter0,
            HookId::DelayEnter1,
            HookId::DelayEnter2,
            HookId::DelayEnter3,
            HookId::DelayEnter4,
            HookId::DelayEnter5,
            HookId::DelayBoxZero,
            HookId::DelayBoxExit,
            HookId::LookaheadProbe,
            HookId::UnblockArc0,
            HookId::UnblockArc1,
            HookId::UnblockArc2,
        ] {
            assert_eq!(id.kind(), HookKind::CallRel32);
            assert_eq!(id.span(), 5);
        }
        for id in [
            HookId::FastAgentFind,
            HookId::FastAgentIndex,
            HookId::FastAgentErase,
            HookId::FastAgentClear,
            HookId::FastCurveTable,
        ] {
            assert_eq!(id.kind(), HookKind::JmpDetour8);
            assert_eq!(id.span(), 8);
        }
        assert_eq!(HookId::ALL.len(), HookId::COUNT);
        for (i, id) in HookId::ALL.iter().enumerate() {
            assert_eq!(HookId::from_index(i as u8), Some(*id));
        }
        assert_eq!(HookId::PipeDtUpdateSubstep.kind(), HookKind::VtableSlot);
        assert_eq!(HookId::VehicleCarStep.kind(), HookKind::VtableSlot);
        assert_eq!(HookId::VehicleCarStep.span(), 4);
    }

    #[test]
    fn od_straddling_call_site_foreign_patches_fail_closed() {
        use crate::profiles::call_rel32;
        let (id, site, target) = OD_SITES[1];
        // Foreign displacement before us: refused, nothing written.
        let mut m = od_code();
        let foreign = call_rel32(site, 0x1234_0000);
        assert!(m.write_bytes(site + 1, &foreign.to_le_bytes()));
        let before = od_snapshot(&m);
        let reg = HookRegistry::new();
        assert_eq!(
            reg.install_call_site(&mut m, id, site, target, OD_STUB_A),
            Err(HookError::ForeignPatch { id, found: foreign })
        );
        assert_eq!(od_snapshot(&m), before);
        assert!(!reg.is_installed(id));
        // Another tool chains on top of us: abandoned, its bytes kept.
        let mut m = od_code();
        let reg = HookRegistry::new();
        reg.install_call_site(&mut m, id, site, target, OD_STUB_A)
            .unwrap();
        assert!(m.write_bytes(site + 1, &foreign.to_le_bytes()));
        let r = reg.uninstall_all(&mut m);
        assert_eq!((r.restored, r.abandoned), (0, 1));
        assert_eq!(call_target(&m, site), 0x1234_0000);
        // Not an `E8`: refused.
        let mut m = od_code();
        assert!(m.write_bytes(site, &[0xe9]));
        let reg = HookRegistry::new();
        assert_eq!(
            reg.install_call_site(&mut m, id, site, target, OD_STUB_A),
            Err(HookError::NotACall {
                id,
                found: Some(0xe9)
            })
        );
    }

    const LANE_FN: u32 = 0x0072_0a60;
    const LANE_STOLEN: [u8; 8] = [0x53, 0x55, 0x56, 0x57, 0x8b, 0x7c, 0x24, 0x14];
    const TRAMP: u32 = 0x2000_0000;
    const LANE_STUB: u32 = 0x1000_3000;

    /// `0x720a60` prologue (§27.3: 24 verified bytes).
    fn lane_code() -> SparseMemory {
        let mut m = SparseMemory::new();
        m.map(
            LANE_FN,
            vec![
                0x53, 0x55, 0x56, 0x57, 0x8b, 0x7c, 0x24, 0x14, 0x0f, 0xbe, 0x87, 0xd2, 0x01, 0x00,
                0x00, 0x89, 0x44, 0x24, 0x14, 0x8b, 0x44, 0x24, 0x1c, 0x8d,
            ],
        );
        m.map_zeroed(TRAMP, 16);
        m
    }

    #[test]
    fn trampoline_and_detour_bytes_are_exact() {
        let t = trampoline_bytes(TRAMP, LANE_FN, LANE_STOLEN);
        assert_eq!(t[..8], LANE_STOLEN);
        assert_eq!(t[8], 0xe9);
        let rel = u32::from_le_bytes([t[9], t[10], t[11], t[12]]);
        assert_eq!(
            (TRAMP + 8 + 5).wrapping_add(rel),
            LANE_FN + 8,
            "trampoline jumps back to 0x720a68"
        );
        let d = detour_patch_bytes(LANE_FN, LANE_STUB);
        assert_eq!((d[0], d[5], d[6], d[7]), (0xe9, 0x90, 0x90, 0x90));
        let rel = u32::from_le_bytes([d[1], d[2], d[3], d[4]]);
        assert_eq!((LANE_FN + 5).wrapping_add(rel), LANE_STUB);
        // A stub below the function (negative displacement).
        let d = detour_patch_bytes(LANE_FN, 0x0040_1000);
        let rel = u32::from_le_bytes([d[1], d[2], d[3], d[4]]);
        assert_eq!((LANE_FN + 5).wrapping_add(rel), 0x0040_1000);
    }

    #[test]
    fn jmp_detour_install_and_exact_restore() {
        let mut m = lane_code();
        assert!(m.write_bytes(TRAMP, &trampoline_bytes(TRAMP, LANE_FN, LANE_STOLEN)));
        let reg = HookRegistry::new();
        let id = HookId::EntryLaneOpt;
        reg.install_jmp_detour(&mut m, id, LANE_FN, LANE_STOLEN, TRAMP, LANE_STUB)
            .unwrap();
        assert!(reg.is_installed(id));
        assert_eq!(reg.original(id), Some(TRAMP), "original = trampoline");
        let mut b = [0u8; 10];
        assert!(m.read_bytes(LANE_FN, &mut b));
        assert_eq!(b[..8], detour_patch_bytes(LANE_FN, LANE_STUB));
        assert_eq!(b[8..], [0x0f, 0xbe], "byte 8 onwards untouched");
        // Overlap with another owner is refused.
        assert_eq!(
            reg.install_code_operand(&mut m, HookId::LaneChangeVeto, LANE_FN + 4, &[], 1, 2),
            Err(HookError::TargetOwned {
                id: HookId::LaneChangeVeto,
                owner: id
            })
        );
        let r = reg.uninstall_all(&mut m);
        assert_eq!((r.restored, r.abandoned), (1, 0));
        assert!(m.read_bytes(LANE_FN, &mut b));
        assert_eq!(
            b,
            [0x53, 0x55, 0x56, 0x57, 0x8b, 0x7c, 0x24, 0x14, 0x0f, 0xbe]
        );
        assert_eq!(reg.original(id), Some(TRAMP), "trampoline stays valid");
        // Mixed with the operand patch: reverse-order uninstall.
        let mut m2 = veto_code();
        reg.install_code_operand(
            &mut m2,
            HookId::LaneChangeVeto,
            VETO_OPERAND,
            &MOVSS_PREFIX,
            RANGE_200,
            RANGE_35,
        )
        .unwrap();
        assert_eq!(reg.installed_count(), 1);
    }

    #[test]
    fn jmp_detour_mismatch_fails_closed_and_chain_is_abandoned() {
        let reg = HookRegistry::new();
        let id = HookId::EntryLaneOpt;
        // Someone already detoured the function.
        let mut m = lane_code();
        m.poke(LANE_FN, 0xe9u8);
        assert_eq!(
            reg.install_jmp_detour(&mut m, id, LANE_FN, LANE_STOLEN, TRAMP, LANE_STUB),
            Err(HookError::CodeMismatch { id, at: LANE_FN })
        );
        assert_eq!(m.read_pod::<u8>(LANE_FN), Some(0xe9), "untouched");
        // Not 8-aligned / no trampoline / wrong kind.
        let mut m = lane_code();
        for (va, tramp, kid) in [
            (LANE_FN + 4, TRAMP, id),
            (LANE_FN, 0, id),
            (LANE_FN, TRAMP, HookId::LaneChangeVeto),
        ] {
            assert_eq!(
                reg.install_jmp_detour(&mut m, kid, va, LANE_STOLEN, tramp, LANE_STUB),
                Err(HookError::Invalid(kid))
            );
        }
        // Unmapped.
        let mut empty = SparseMemory::new();
        assert_eq!(
            reg.install_jmp_detour(&mut empty, id, LANE_FN, LANE_STOLEN, TRAMP, LANE_STUB),
            Err(HookError::CodeMismatch { id, at: LANE_FN })
        );
        // Another tool re-detours on top of us: abandoned, never clobbered.
        reg.install_jmp_detour(&mut m, id, LANE_FN, LANE_STOLEN, TRAMP, LANE_STUB)
            .unwrap();
        let foreign = detour_patch_bytes(LANE_FN, 0x3000_0000);
        assert!(m.write_bytes(LANE_FN, &foreign));
        let r = reg.uninstall_all(&mut m);
        assert_eq!((r.restored, r.abandoned), (0, 1));
        let mut b = [0u8; 8];
        assert!(m.read_bytes(LANE_FN, &mut b));
        assert_eq!(b, foreign);
        assert_eq!(
            reg.install_jmp_detour(&mut m, id, LANE_FN, LANE_STOLEN, TRAMP, LANE_STUB),
            Err(HookError::AlreadyOwned(id))
        );
    }

    #[test]
    fn gate_bypasses_and_catches_panics() {
        let kill = KillSwitch::new();
        let gate = HookGate::new();
        let mut ran = 0;
        assert_eq!(
            gate.dispatch(&kill, |t| {
                assert!(!t);
                ran += 1;
            }),
            Outcome::Ran
        );
        assert_eq!(
            gate.dispatch(&kill, |_| panic!("callback bug")),
            Outcome::Panicked
        );
        assert_eq!(kill.reason(), Some(TripReason::Panic));
        assert_eq!(gate.in_flight(), 0, "in-flight released on unwind");
        assert_eq!(gate.dispatch(&kill, |t| assert!(t)), Outcome::RanTripped);
        // A panic in tripped (restore) mode poisons the gate for good.
        assert_eq!(
            gate.dispatch(&kill, |_| panic!("restore bug")),
            Outcome::Panicked
        );
        assert!(gate.is_poisoned());
        assert_eq!(gate.dispatch(&kill, |_| ran += 100), Outcome::Bypassed);
        assert_eq!(ran, 1);
        assert_eq!(gate.panics(), 2);
        assert_eq!(gate.calls(), 5);
    }

    #[test]
    fn gate_counts_in_flight_during_callback() {
        let kill = KillSwitch::new();
        let gate = HookGate::new();
        gate.dispatch(&kill, |_| assert_eq!(gate.in_flight(), 1));
        assert_eq!(gate.in_flight(), 0);
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[test]
    fn fp_env_guard_isolates_and_restores() {
        let (m0, c0) = read_fp_env();
        // Game-like environment: round toward zero + FTZ, 24-bit x87.
        let game_m = (m0 & !0x6000) | 0x6000 | 0x8000;
        let game_c = c0 & !0x0300; // 24-bit precision control
        write_fp_env(game_m, game_c);
        {
            let _g = FpEnvGuard::enter();
            assert_eq!(
                read_fp_env(),
                (FpEnvGuard::DEFAULT_MXCSR, FpEnvGuard::DEFAULT_FPUCW)
            );
        }
        assert_eq!(read_fp_env(), (game_m, game_c));
        write_fp_env(m0, c0);
    }
}
