//! Windows in-process glue: Simoder exports, the vehicle tick hook, live
//! vtable patching, module pinning, hotkey and log file.
//!
//! Nothing here runs in `DllMain`: the crate defines no `DllMain`, so the
//! CRT default entry point runs and no Rust code (allocation, locks, thread
//! joins, std teardown) executes under the loader lock. All setup happens in
//! `SdPrepare` / `SdAdmit`, all teardown in `SdDrain`; `SdQuiesce` only flips
//! atomics.
//!
//! Unload safety: before the first hook is installed the module pins itself
//! (`GET_MODULE_HANDLE_EX_FLAG_PIN`), so our hook code stays mapped for the
//! life of the process. A thread that loaded the patched vtable entry just
//! before `SdDrain` restored it still runs valid code, sees the kill switch
//! and calls the original. Combined with the bypass-only kill switch this
//! rules out the Phase 1 freed-trampoline crash.
//!
//! Optional v4.1 slot-63 hook (Phase 1 §24.1): with
//! `SC13_SIM_RUNTIME_SLOT63=1` in the environment, `SdAdmit` also tries to
//! replace `cTransportVehicle` vtable slot 63 (vanilla penalty writer
//! `0x7210B0`) by a wrapper that calls the original and then writes our
//! targets with notify `changed` stamps. It is a second CAS vtable-slot
//! patch (no inline code patch) and fails closed: unless
//! `profiles::resolve_penalty_writer` verifies the slot, its value, the
//! original's prologue bytes and the hook ABI (§25: `void __thiscall(this)`,
//! plain `ret`), the runtime keeps the v4 post-`DtUpdate` writer.
//!
//! **Presets** (read once in `SdPrepare`, from the game process environment;
//! a bench injecting through Frida sets them with `SetEnvironmentVariableW`
//! before loading the DLL): `SC13_SIM_RUNTIME_PRESET` = `v4` (default) or
//! `v4_2a`, with optional `SC13_HYST_MIN_M` / `SC13_HYST_MAX_M` overrides
//! (`session::session_config_from_env`). Any invalid value keeps the game
//! vanilla (`SdPrepare` returns `INVALID`).
//!
//! **v4.2a link-entry hysteresis** (§28.4): `SdAdmit` verifies
//! `profiles::resolve_hyst` (prologues, both `E8` call sites byte-exact, pool
//! getter / candidate lister vtable slots) and redirects the two
//! `call ShiftRefill` sites `0x72e670` / `0x72ae32` to
//! `hyst_replan::live::shift_refill_stub` (CAS on the 4-byte displacement,
//! all-or-nothing). Failure is non-fatal: BPR off + v4.1 signals still run.
//! `SdDrain` restores both displacements in reverse order; statistics are
//! logged at kill-switch restore and drain and exported by `Sc13HystStatus`.
//!
//! **v4.2b `lane_opt`** (§27.3 / §28.5, opt-in: `v4_2b` preset or
//! `SC13_LANE_VETO_35M=1` / `SC13_LANE_OPT=1`): `SdAdmit` verifies
//! `profiles::resolve_lane_opt` separately from every other anchor (a
//! mismatch only disables `lane_opt`). Part A CASes the aligned operand at
//! `0x731e7c` from `0xD22DD0` (200.0f) to `0xD213C8` (35.0f) and the main
//! tick toggles it back while the kill switch is tripped. Part B allocates
//! one never-freed RWX trampoline (8 relocated bytes + `E9` to `0x720a68`)
//! and CASes `E9 rel32 90 90 90` over `0x720a60` (`cmpxchg8b`); the detour
//! bypasses instantly on the kill switch. `SdDrain` restores the exact
//! bytes; counters are logged at kill-switch restore and drain and exported
//! by `Sc13LaneOptStatus`.
//!
//! **v4.2b stop-line timer nudge** (§30, opt-in: `v4_2b` preset or
//! `SC13_STOPLINE_NUDGE=1` on a hysteresis preset): no code patch. After the
//! hysteresis target is configured, `SdAdmit` verifies the integrator's
//! stuck block (`profiles::resolve_stopline`: `E8 → FullReplan` at
//! `0x733ad1`, `comiss [esi+0x180]; jb → 0x733ad6` near `0x733a65`; a
//! mismatch only disables the nudge) and hands the target to the session.
//! The post-`DtUpdate` tick then passes a `hyst_replan::live::LiveEngine`
//! (run under the game's FP environment captured before our guard) to
//! `EngineSession::on_tick_with`, which zeroes `agent + 0x180` of qualifying
//! stopped lane leaders on the pricing cadence. Nothing is restored on kill
//! switch or drain (vanilla re-arms the timer itself); counters are logged
//! at kill-switch restore and drain and exported by `Sc13StopLineStatus`.
//!
//! **Ultra-Cheetah** (`SC13_SPEED_MULT` in `[1, 4]`, any preset; with
//! `SC13_SIM_RUNTIME_PRESET=vanilla` it gives pure-vanilla A days at 2×–4×):
//! after the module pin, `SdAdmit` verifies `profiles::resolve_speed_mod`
//! (a mismatch only disables it) and redirects the `2.0f` operands of the
//! frame clamp (`0x41b4cd`, straddling `0x41b4d0`: guarded `jmp $` protocol
//! with `FlushProcessWriteBuffers`) and the Cheetah button (`0x76d69b`, one
//! `cmpxchg8b`) to the DLL-owned `speed_mod::SPEED_CAP_F32` cell, arms it to
//! `2.0 · mult` and boosts the live `App + 0x184` speed if already in
//! Cheetah. The cell drops back to `2.0` at once on `SdQuiesce` / a caught
//! panic and on the next main tick for any other trip (with the live speed
//! clamped back to `2.0`); `SdDrain` resets the cell and the live speed
//! before restoring both operands to `0xCF850C`. Not installed in
//! `SdPrepare`: that export never patches code (and the module is pinned
//! only in `SdAdmit`, so game code never points into an unpinned DLL).
//!
//! **Pipe sub-stepping** (§36.6 (B′)): together with the two operands
//! (all-or-nothing, `admit::install_speed_mod_sites`), the `cTransportPipe`
//! vtable slot `0xD27344` (`DtUpdate(dt)`, `0x7620a0`, `ret 4`) is
//! CAS-swapped to `x86::pipe_dt_update_substep_stub`, which reads the live
//! `App + 0x184` speed (singleton, vtable and pause checked; fail open),
//! takes `k = speed_mod::pipe_substep_count(..)` and runs
//! `speed_mod::adaptive_pipe_plan(dt, k)`: the original once per frame
//! (split into `ceil(dt / 0.95)` only when `dt >= 0.95`, so no refill phase
//! crossing is lost) plus `k - phase_steps` cheap O(1) round-robin route
//! refreshes (`speed_mod::pipe_round_robin_refresh`, vtables and network
//! version checked), so the utility network keeps its retail route
//! refreshes per game minute without repeating the O(all pools) `0x760ab0`
//! pass (calling all of `DtUpdate` `k` times fell to 3.5 FPS live).
//! The plan runs behind `PIPE_SUBSTEP_GATE` (panic barrier → one vanilla
//! call); `speed_mod::SPEED_SUBSTEP` disarms with the cell on every trip,
//! and `SdDrain` waits for the gate before restoring the slot to `0x7620a0`
//! (the pinned module keeps a call that is still looping valid).
//!
//! **Car step split** (§36.10, opt-in: `SC13_CAR_STEP_SPLIT` /
//! `SC13_CAR_STEP_MAX`, any preset including `vanilla`): `SdAdmit` verifies
//! `profiles::resolve_car_step` (slot 37 `0xD26C18` holds `0x7368e0`, its
//! prologue, the slot-63 call, the 0.1 / `2^-16` constants, the sub-step
//! call and the sub-step `0x736080` prologue; a mismatch only disables the
//! car step) and CAS-swaps slot 37 to `x86::car_step_stub`. The stub plans
//! behind `CAR_STEP_GATE` (panic barrier); outside it, under the game's
//! FP environment, it either calls the original once (every pass-through,
//! every non-cartraffic instance) or does what `0x7368e0` does with `k`
//! pieces (slot 63 once, then `h` / `0x736080` / last `h` per piece).
//! Timing per part goes to `car_step::CAR_STEP.stats`; once per game hour
//! the main tick logs a `car_step hour` line from snapshot deltas of those
//! counters and the frame profile. The kill switch makes every call a
//! pass-through; quiesce / drain disarm it, and `SdDrain` waits for the gate
//! before restoring the slot to `0x7368e0`.
//!
//! **Car step time budget** (§36.14, opt-in: `SC13_CAR_STEP_SHARE=s` with
//! `SC13_CAR_STEP_MAX` only): no new hook. With a share bound, the stub reads
//! the monotonic clock at entry (never `this`), plans `k` with
//! `car_budget::budget_pieces` from the smoothed sub-step cost and frame
//! base, and after the call feeds `car_budget::CarBudget::observe` (atomics
//! only, main thread). Unset, the stub pays one atomic load more.
//!
//! **Car step floor frame rate** (§36.38, opt-in: `SC13_CAR_STEP_FLOOR_FPS=n`
//! with `SC13_CAR_STEP_MAX`, alone or with the share; `SC13_STEP_FIX=budget`
//! sets 30): no new hook. With a floor bound, the stub also reads the main
//! thread's cycle time and the TSC at entry (only with an invariant TSC,
//! checked once at install), plans `k` with `car_budget::plan_pieces`, and
//! after the call passes the frame cap's last wait
//! (`frame_cap::FrameCap::last_wait_ns`) to the estimators.
//!
//! **Car step extra sub-steps** (§36.16, opt-in: `SC13_CAR_STEP_EXTRA=n`
//! alone or with `SC13_CAR_STEP_SPLIT`): no new hook and no new game call.
//! `SdAdmit` binds `n` next to the split mode; the plan (behind the same
//! gate, same reads of `this`) then gives slot 63 once, the physics pieces
//! and `n` more sub-steps of `car_step::EXTRA_STEP`, each through the same
//! `h` / `0x736080` / last `h` sequence; the extra sub-steps are timed and
//! counted apart. Unset, the stub pays one atomic load more in the plan.
//!
//! **Extra-piece skips and the cull counter** (§36.17, opt-in:
//! `SC13_CAR_STEP_EXTRA_SKIP=<groups>` with `SC13_CAR_STEP_EXTRA`;
//! `SC13_CAR_STEP_CULL_COUNT=1` with any car step mode): after slot 37,
//! `SdAdmit` redirects the verified `E8` call sites of the requested groups
//! inside `0x736080` (`profiles::CAR_SUBSTEP_SITES`, resolved on the
//! pristine image) to the naked stubs of `substep_skip::live`,
//! all-or-nothing (a failure rolls the sites back and leaves the extra
//! sub-steps running without skips). The slot-37 stub clears
//! `substep_skip::SKIP_ACTIVE` at every entry, sets the requested group
//! bits immediately before each extra piece and clears them immediately
//! after it (with the `+0x2a0` copy), and saves / restores `this + 0x2bc`
//! around a piece that skips `spawn`. After the frame it takes the stub
//! cells and folds them into `CAR_STEP.stats` (cartraffic frames only).
//! `SdDrain` restores the sites (reverse order, before slot 37).
//!
//! **Sub-step instruments and two-rate stepping** (§36.32 / §36.33, opt-in:
//! `SC13_CAR_STEP_FROZEN_COUNT=1`, `SC13_CAR_STEP_PART_TIME=1`,
//! `SC13_CAR_STEP_TWO_RATE=1`): the same machinery redirects the rows they
//! own (the census at #12 / #13, a timed stub at every row, the two-rate
//! stubs at #7 / #12) after slot 37, all-or-nothing. The slot-37 stub
//! writes the bucket of each sub-step (`substep_probe::BUCKET`), times
//! `0x736080` with `rdtsc` for the part timing, starts each two-rate piece
//! (`two_rate::PIECE`, after checking the arm and the kill switch) and
//! folds the cells once per frame. Unset, it pays two atomic loads and a
//! few untaken branches per frame and per piece.
//!
//! **Exact memos** (§36.19, opt-in: `SC13_FAST_AGENT_LOOKUP=verify|on`,
//! `SC13_FAST_CURVE_TABLE=verify|on` with `SC13_FAST_CURVE_INDEX=dest|content`
//! (§36.22, default `dest`), any preset, independent of each
//! other and of every car step mode): `SdAdmit` verifies
//! `profiles::resolve_fast_agent` / `resolve_fast_curve` (exact entry
//! bytes; a mismatch disables only that memo), writes one trampoline per
//! entry into the never-freed trampoline page and installs 8-byte `E9`
//! entry detours to the naked front ends of `fast_step::live`: the agent
//! memo's erase `0x726460` and clear `0x725950` (7 bytes relocated, byte
//! +7 kept) before its find `0x7232d0` and `operator[]` `0x728e30`,
//! all-or-nothing; the curve memo's `0x6c68e0` on its own. The vehicle
//! `DtUpdate` hook activates both memos only around the cartraffic
//! original (main thread, kill switch clear) and folds their cells after
//! it; the slot-37 stub (when installed) samples the game's FP
//! environment once per cartraffic frame. Quiesce / a caught panic disarm
//! them at once; `SdDrain` logs and restores the five entries byte-exact.
//!
//! **Leader credit** (§36.21, opt-in: `SC13_LEADER_CREDIT=<c>|probe`, any
//! preset, independent of every other setting): `SdAdmit` verifies
//! `profiles::resolve_leader_credit` (the `E8` at `0x73557a` to `0x71f170`,
//! the callee's first 7 bytes, `FLT_MAX` at `0xd26ab0`; a mismatch disables
//! only this) and redirects that one call to `leader_credit::live`'s naked
//! stub. The stub always calls the original; only inside the cartraffic
//! `DtUpdate` (main thread, kill switch clear, `ecx` = cartraffic) does it
//! hand a finite gap to the Rust decision, which may add the credit to
//! `st0` or convert the result to "no leader". Quiesce / a caught panic
//! disarm it at once; `SdDrain` logs and restores the call byte-exact.
//!
//! **Car-step fix switch** (§36.31, opt-in:
//! `SC13_STEP_FIX=credit|budget|fixed|helper`, any preset): settings only,
//! no hook of its own. The level is resolved into `SC13_LEADER_CREDIT`,
//! `SC13_CAR_STEP_MAX` and `SC13_CAR_STEP_FLOOR_FPS` (§36.38), or
//! (`helper`, §36.53) into `SC13_MICRO_STEP`, `SC13_MICRO_START` and
//! `SC13_MICRO_RULES`, before the settings are read (an explicit variable
//! wins), so the hooks are installed exactly as for those variables. One
//! `step fix:` line at prepare, at install and at drain.
//!
//! **Horizon readers** (§36.23, opt-in: `SC13_HORIZON_FACTOR=<f>` or
//! `SC13_HORIZON_STEP=<s>`, with `SC13_HORIZON_READERS`; any preset,
//! independent of every other setting; never pure vanilla): `SdAdmit`
//! verifies `profiles::resolve_horizon` (the find `0x7232d0`'s 96 bytes;
//! per reader its `E8` sites and its callee's first 16 bytes) and redirects
//! each requested reader's calls to `horizon::live`'s naked stubs, each
//! reader all-or-nothing on its own: `all` (stage 1: `0x735e29`, `0x735ecc`
//! → `0x72e2c0`, `H'` written after the call), `curve` (`0x735be5` →
//! `0x71f530`), `stopline` (`0x73602b` → `0x72fbc0`) and `stopline_box`
//! (`0x735f61`, only on request), which swap `[A+0x164]` to `H'` around the
//! call and restore it. Each stub always calls the original; only inside
//! the cartraffic `DtUpdate` (main thread, kill switch clear, `ecx` =
//! cartraffic) does it act, and only after the exact self-test (the game's
//! formula with the real `h` bit-equal to the stored `H`). Quiesce / a
//! caught panic disarm it at once; `SdDrain` logs and restores every site
//! byte-exact. §36.25: `SC13_HORIZON_GROUPS=1` applies each reader only to
//! the cars of its group (`transIdx & 7`); `SC13_GROUP_SPEED=1` samples
//! every car at the links site `0x735ecc` into per-group speed cells (that
//! site alone, sample-only, when `all` is not a reader).
//!
//! **Crossing counter** (§36.23, opt-in: `SC13_CROSSING_COUNT=1`, any
//! preset, alone or with anything; keeps a session pure vanilla): one `E8`
//! redirect at `0x73478f` (`call 0x71f7f0`); the stub calls the original
//! and, active, counts its non-zero results by the car's flags (`esi` =
//! the agent at that site, verified per call against the `lane` argument).
//!
//! **Alternating blocks** (§36.27, opt-in: `SC13_ALT_BLOCK_MIN=5..120`,
//! `SC13_ALT_PHASE=0|1`, any preset, with anything): no patch of its own.
//! `SdAdmit` binds the rule and the game clock to `alt_block::ALT` after
//! every other hook and logs what alternates. The vehicle `DtUpdate` hook
//! reads the game minute once per cartraffic frame before the original
//! and sets the phase word; in an OFF block the slot-37 stub runs the
//! plain original where it would split (`alt_off`), the horizon bodies
//! keep the game's horizon and the leader credit (`c > 0`) returns the
//! original's gap. Unset, every path is the one above.
//!
//! **Vehicle update split** (§36.11, opt-in: `SC13_VEHICLE_UPDATE_SPLIT=2..4`,
//! any preset, never with a car step split): no patch of its own. After the
//! vehicle `DtUpdate` hook is installed, `SdAdmit` binds the cartraffic
//! identity and `k` to `vehicle_split::VEHICLE_SPLIT` and arms it. The hook
//! then plans each call behind `VEHICLE_SPLIT_GATE` (fail-closed reads of
//! `this`) and, under the game's FP environment, calls the original once
//! with the bit-exact `dt` or `k` times with `dt / k` pieces; the post-tick
//! work runs once after the last call. Unset, the hook takes the plain path.
//! Kill switch / quiesce / drain give one call per frame; `SdDrain` waits
//! for the gate and unbinds.
//!
//! **Frame cap** (§36.12, opt-in: `SC13_FRAME_CAP_FPS=10..120`, any preset,
//! with any other experiment): no patch of its own. `SdAdmit` binds the
//! cartraffic handler ID and the period to `frame_cap::FRAME_CAP` and arms
//! it. At the end of the vehicle `DtUpdate` hook, outside every gate, the
//! cartraffic instance waits (sleep, then spin) until `1 / n` s have passed
//! since the end of its previous wait. Unset, the hook pays one atomic load.
//! Kill switch / quiesce / drain stop every wait; `SdDrain` logs and unbinds.

//! **Phase 3a live bus de-clumping** (§14 / §29.2, opt-in via
//! `SC13_BUS_DECLUMP=1`): `SdAdmit` soft-verifies
//! `profiles::resolve_bus_dispatch` (`0x733df0` `E8 rel32` -> `0x722130`
//! `DispatchToWaypoint` + `test al, al`, and `0x722130` prologue; a mismatch
//! disables only bus de-clumping), pre-allocates `BusDispatchController`
//! (load-aware) and installs one 8-byte atomic CAS `CallRel32` patch at
//! `0x733df0` (`HookId::BusStopDispatch`). Non-bus cartraffic passes straight
//! through untouched; buses promote the best unreserved/non-recent stop into
//! `agent+0xcc[0]` in-place (zero steady-state allocation) and forward to
//! vanilla `DispatchToWaypoint`, returning its `al` result verbatim. Kill
//! switch / `SdQuiesce` bypass immediately; `SdDrain` waits for `BUS_GATE`,
//! disarms, restores `0x733df0` to its exact original bytes (`0` abandoned),
//! and logs stats exported by `Sc13BusStatus`.
//!
//! The §36.4 live probe showed bus queues never exceed one stop, so the
//! real de-clump runs on the four `ScanStop` + four `FillSlot -> PickNext`
//! sites shared with Phase 3c (installed once when either feature asks,
//! also standalone with `SC13_OD_PERSIST=0`, and independent of
//! `SC13_OD_SHADOW`): a city bus (`bust1` / `bust2`, indices resolved per
//! city) meeting a stop another bus already reserved is pinned to an idle
//! stop of the same pool and steered there on the live route field
//! (`od_persist::BusDeclumpState`); its outcomes feed the same
//! `Sc13BusStatus` counters (`promoted` = clumps redirected).

//! **Phase 3c live persistent OD binding** (§29.3 "merry-go-round" fix,
//! opt-in via `SC13_OD_PERSIST=1`, mode `SC13_OD_MODE=vanilla_plus |
//! full_overhaul`): `SdAdmit` soft-verifies `profiles::resolve_od_persist`
//! (`SelectKey 0x83c570` + `ReserveStops 0x726cc0` prologues, the two
//! `SelectKey` car-spawn sites, the two slot-88 probe sites and the four
//! `ScanStop 0x724b30` sites inside `ReserveStops`; a mismatch disables only
//! OD persistence), pre-allocates the `OdPersistController` and installs six
//! call-site patches all-or-nothing: `SelectKey` at `0x72a5d8` / `0x72a645`
//! and `ScanStop` at `0x726dc8` / `0x726e58` / `0x726ede` / `0x726f7e`
//! (§33.1: the slot-88 `ReserveStops` sites only probe with `reserve = 0`,
//! so they are not patched). Three displacements (`0x72a646`, `0x726edf`,
//! `0x726f7f`) straddle an 8-byte block and use the guarded `jmp $` protocol
//! with `FlushProcessWriteBuffers`; any partial failure rolls back the
//! patched sites newest first. `SelectKey` always forwards to vanilla
//! (`al` verbatim); `ScanStop` returns `al = 0` only for a pinned trip's
//! non-target waypoint, so native occupancy, release and the `agent+0xcc`
//! push stay untouched. Pinned trips steer through the hysteresis
//! `ShiftRefill` stub's `PinnedSteer` hook point (no extra `ShiftRefill`
//! patch). Worker cargo IDs (`simworkerw1..3`) are resolved per city on the
//! main tick. Until the building roster is populated every wrapper is a
//! pure vanilla pass-through. Kill switch / `SdQuiesce` bypass immediately;
//! `SdDrain` waits for `OD_GATE`, disarms, restores all six sites
//! byte-exact (`0` abandoned), frees the controller and logs the stats
//! exported by `Sc13OdStatus`.

// The tick path is only reachable through the x86 `__thiscall` hook; on
// x86_64 Windows it is still compiled (and linted) but never called.
#![cfg_attr(not(target_arch = "x86"), allow(dead_code))]

use core::fmt::{self, Write as _};
use core::sync::atomic::{AtomicU64, Ordering};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Mutex, PoisonError, TryLockError};

use crate::abi::{SdHandle, SdHostApi, SdResult};
use crate::admit::{self, AdmitRequest, Target};
use crate::bus_dispatch::BusStatusV1;
use crate::car_step::{CAR_STEP, CarStepSnapshot, GameClock, HourReport, HourlyWindow, PassReason};
use crate::frame_cap::FRAME_CAP;
use crate::hooks::{HookGate, HookRegistry};
use crate::hyst_replan::HystStatusV1;
use crate::killswitch::{KillSwitch, TripReason};
use crate::lane_opt::LaneOptStatusV1;
use crate::lifecycle::Lifecycle;
use crate::memory::live::InProcessMemory;
use crate::od_persist::OdStatusV1;
use crate::profiles::{self, PROFILES, ResolvedProfile};
use crate::session::{
    EngineSession, PenaltyHookOutcome, TickOutcome, TrippedOutcome,
    session_config_and_step_fix_from_env,
};
use crate::speed_mod::{SPEED_CAP_F32, SPEED_SUBSTEP, SpeedModConfig, sync_live_cheetah_speed};
use crate::stopline_nudge::StopLineStatusV1;
use crate::vehicle_split::{SplitPass, VEHICLE_SPLIT};

static LIFECYCLE: Mutex<Lifecycle> = Mutex::new(Lifecycle::new());
pub(crate) static KILL: KillSwitch = KillSwitch::new();
static GATE: HookGate = HookGate::new();
/// Panic barrier + in-flight count of the `cTransportPipe::DtUpdate`
/// sub-step plan (`SdDrain` waits on it, like [`GATE`]).
static PIPE_SUBSTEP_GATE: HookGate = HookGate::new();
/// Panic barrier + in-flight count of the §36.10 car step plan.
static CAR_STEP_GATE: HookGate = HookGate::new();
/// Panic barrier + in-flight count of the §36.11 vehicle update split plan.
/// Its own gate, not [`GATE`]: [`GATE`] counts one call per frame for the
/// status export and the hook tests, and a panic there poisons the main
/// tick; a planning panic here must only cost the split (one vanilla call),
/// and `SdDrain` waits on both.
static VEHICLE_SPLIT_GATE: HookGate = HookGate::new();
pub(crate) static REGISTRY: HookRegistry = HookRegistry::new();
static RESOLVED: Mutex<Option<ResolvedProfile>> = Mutex::new(None);
/// The session state. **Not re-entrant**: every `*_requested()` helper
/// locks it, so none of them may run while a guard is held on the same
/// thread (`main_thread_tick` holds it across the hourly lines, the
/// kill-switch lines and the tick; `penalty_writer_tick` across its tick;
/// the drain across `log_stopline_stats`). The loggers take what they need
/// from `&EngineState` or from atomics the install path publishes
/// (`runtime::tests::loggers_never_relock_engine`).
static ENGINE: Mutex<Option<EngineState>> = Mutex::new(None);
/// §36.31: the `step fix:` line of this session (`None` with
/// `SC13_STEP_FIX` unset or `off`). Set in `SdPrepare`, logged there, at
/// install (`SdAdmit`) and in the drain summary, then cleared.
static STEP_FIX_LINE: Mutex<Option<String>> = Mutex::new(None);
/// Kill-switch epoch whose vanilla restore the main thread completed.
static RESTORED_EPOCH: AtomicU64 = AtomicU64::new(0);
/// `GetTickCount64` of the last hook entry (0 = never).
static LAST_HOOK_MS: AtomicU64 = AtomicU64::new(0);
/// §36.9: per vehicle instance, the `dt` each frame covers and the cost of
/// the engine's own `DtUpdate` (recorded by the vehicle `DtUpdate` hook).
static FRAME_PROFILE: crate::frame_profile::FrameProfile =
    crate::frame_profile::FrameProfile::new();

/// Opt-in for the v4.1 slot-63 penalty-writer hook (`1` = try to install).
const SLOT63_ENV: &str = "SC13_SIM_RUNTIME_SLOT63";

/// Hotkey: Ctrl + Shift + F12 toggles a manual kill-switch trip.
const HOTKEY_VK: i32 = 0x7b; // VK_F12

struct EngineState {
    session: EngineSession,
    mem: InProcessMemory,
    hotkey_down: bool,
    logged_city: u32,
    /// Installed Ultra-Cheetah target (`None` = off / not verified).
    speed: Option<(profiles::SpeedModLayout, SpeedModConfig)>,
    /// Main ticks since the last live Cheetah re-check.
    speed_ticks: u32,
    /// §36.10 hourly car step log: the game clock and the open window
    /// (`None` unless the car step was requested).
    car_hourly: Option<(GameClock, HourlyWindow)>,
    /// §36.19: the memo totals at the last hourly line.
    fast_base: crate::fast_step::FastSnapshot,
    /// §36.21: the leader credit totals at the last hourly line.
    leader_base: crate::leader_credit::LeaderSnapshot,
    /// §36.30: the verify totals at the last hourly line.
    leader_verify_base: crate::leader_credit::verify::VerifySnapshot,
    /// §36.23: the horizon totals per reader at the last hourly line.
    horizon_base: [crate::horizon::HorizonSnapshot; 4],
    /// §36.25: the group sampler totals at the last hourly line (§36.27:
    /// of the ON blocks).
    horizon_group_base: crate::horizon::GroupSnapshot,
    /// §36.27: the group sampler totals of the OFF blocks at the last
    /// hourly line.
    horizon_group_base_off: crate::horizon::GroupSnapshot,
    /// §36.27: the alternation counters at the last hourly line.
    alt_base: crate::alt_block::AltSnapshot,
    /// §36.23: the crossing totals at the last hourly line.
    crossing_base: crate::crossing::CrossingSnapshot,
    /// §36.34: the headway totals at the last hourly line.
    headway_base: crate::crossing::headway::HeadwaySnapshot,
    /// §36.37: the head-release totals at the last hourly line.
    head_base: crate::head_release::HeadSnapshot,
    /// §36.41: the delay-count totals at the last hourly line.
    delay_base: crate::delay_count::DelaySnapshot,
    /// §36.47: the delay count's flow totals at the last hourly line.
    flow_base: crate::delay_count::flow::FlowSnapshot,
    /// §36.58: the decision-census totals at the last hourly line.
    census_base: crate::decision_census::CensusSnapshot,
    /// §36.59: the class-time totals at the last hourly line.
    class_base: crate::class_time::ClassSnapshot,
    /// §36.42: the micro-step totals at the last hourly line.
    micro_base: crate::micro_step::MicroSnapshot,
    /// §36.52: the head-release totals (the stop queries of `redline`'s
    /// line) at the last hourly micro-step line.
    red_head_base: crate::head_release::HeadSnapshot,
    /// §36.50: the micro-step history's totals at the last hourly line.
    hist_base: crate::micro_step::history::HistSnapshot,
    /// §36.43: the late-admission totals at the last hourly line.
    late_base: crate::late_admission::LateSnapshot,
    /// §36.46 C: the look-ahead probe totals at the last hourly line.
    look_base: crate::lookahead::LookSnapshot,
    /// §36.28: the `h` swap totals at the last hourly line.
    horizon_swap_base: crate::horizon::swap::SwapSnapshot,
    /// §36.32: the sub-step instrument totals at the last hourly line.
    probe_base: crate::substep_probe::ProbeSnapshot,
    /// §36.33: the two-rate totals at the last hourly line.
    two_rate_base: crate::two_rate::Snapshot,
    /// §36.40: the sleep counters at the last hourly line.
    sleep_base: crate::car_sleep::Snapshot,
    /// §36.34: the pad totals at the last hourly line.
    pad_base: crate::car_pad::PadSnapshot,
}

/// Ultra-Cheetah state: not installed / armed / reset by the kill switch.
const SPEED_NONE: u8 = 0;
const SPEED_ACTIVE: u8 = 1;
const SPEED_SUSPENDED: u8 = 2;
static SPEED_STATE: core::sync::atomic::AtomicU8 = core::sync::atomic::AtomicU8::new(SPEED_NONE);
/// While armed, re-check the live speed every this many main ticks (picks
/// up a Cheetah speed the game set without the button, e.g. on load).
const SPEED_RECHECK_TICKS: u32 = 64;

// ---------------------------------------------------------------------------
// Log file (`%TEMP%\sc13-sim-runtime.log`, one line per state change).
//
// Not OutputDebugStringA: it raises DBG_PRINTEXCEPTION_C, a first-chance
// exception that vectored handlers (Frida NativeFunction 'steal', crash
// handlers) may treat as a fault. Verified live: an ODS call inside
// SdPrepare surfaced as "system error" under the dev loader.

/// Capacity of one log line, prefix and newline included. The `car_step
/// hour` line with the §36.14 budget and §36.16 extra fields is close to
/// 1,000 bytes; at 512 it was cut and those fields were lost (seen live).
const LOG_LINE_BYTES: usize = 2048;
/// Ends the body of a line that did not fit, so a cut is visible in the log.
const LOG_CUT_MARK: &[u8] = b" [cut]";

struct StackLine {
    buf: [u8; LOG_LINE_BYTES],
    len: usize,
    cut: bool,
}

impl StackLine {
    fn new() -> Self {
        Self {
            buf: [0; LOG_LINE_BYTES],
            len: 0,
            cut: false,
        }
    }

    /// Always terminates the line with `'\n'`, even if the body was truncated
    /// (then [`LOG_CUT_MARK`] comes first).
    fn finish_newline(&mut self) {
        if self.cut {
            for &b in LOG_CUT_MARK {
                if let Some(slot) = self.buf.get_mut(self.len) {
                    *slot = b;
                    self.len += 1;
                }
            }
        }
        if let Some(slot) = self.buf.get_mut(self.len) {
            *slot = b'\n';
            self.len += 1;
        }
    }

    fn as_bytes(&self) -> &[u8] {
        self.buf.get(..self.len).unwrap_or_default()
    }
}

impl fmt::Write for StackLine {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        for &b in s.as_bytes() {
            // Reserve the cut mark, the trailing '\n' and a NUL terminator;
            // a body that does not fit is cut and marked.
            if self.len + LOG_CUT_MARK.len() + 2 >= self.buf.len() {
                self.cut = true;
                break;
            }
            if let Some(slot) = self.buf.get_mut(self.len) {
                *slot = if b == 0 { b'?' } else { b };
                self.len += 1;
            }
        }
        Ok(())
    }
}

fn log(args: fmt::Arguments<'_>) {
    use std::io::Write as _;
    let mut line = StackLine::new();
    let _ = write!(line, "{} [sc13 sim-runtime] ", now_ms());
    let _ = line.write_fmt(args);
    line.finish_newline();
    // Rare (state changes only); never fatal.
    let path = std::env::temp_dir().join("sc13-sim-runtime.log");
    if let Ok(mut f) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
    {
        let _ = f.write_all(line.as_bytes());
    }
}

macro_rules! rlog {
    ($($t:tt)*) => { log(format_args!($($t)*)) };
}

fn now_ms() -> u64 {
    // SAFETY: no preconditions.
    unsafe { windows_sys::Win32::System::SystemInformation::GetTickCount64() }
}

// ---------------------------------------------------------------------------
// Exports (Simoder Native ABI v1, `__cdecl`).

fn guarded(f: impl FnOnce() -> SdResult) -> SdResult {
    catch_unwind(AssertUnwindSafe(f)).unwrap_or_else(|_| {
        KILL.trip(TripReason::Panic);
        SPEED_CAP_F32.reset();
        SPEED_SUBSTEP.disarm();
        CAR_STEP.disarm();
        VEHICLE_SPLIT.disarm();
        crate::fast_step::scope().disarm();
        crate::leader_credit::scope().disarm();
        crate::horizon::scope().disarm();
        crate::crossing::scope().disarm();
        crate::lookahead::scope().disarm();
        crate::head_release::scope().disarm();
        crate::delay_count::live_state().disarm();
        crate::decision_census::disarm();
        crate::class_time::disarm();
        SdResult::INDETERMINATE
    })
}

/// `SdPrepare`: validate the host table, resolve the build profile against
/// live memory (fail closed) and allocate the main-thread state. Installs no
/// hook and never listens or publishes.
///
/// # Safety
/// `host` must be null or point to a readable `SdHostApi` (host contract).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn SdPrepare(host: *const SdHostApi) -> SdResult {
    guarded(|| {
        if host.is_null() {
            return SdResult::INVALID;
        }
        // SAFETY: non-null per host contract; packed struct read unaligned.
        let api = unsafe { core::ptr::read_unaligned(host) };
        if !api.header.is_exact::<SdHostApi>() {
            return SdResult::VERSION;
        }
        let owner = api.owner;
        let mut lc = LIFECYCLE.lock().unwrap_or_else(PoisonError::into_inner);
        lc.prepare(owner, prepare_work)
    })
}

fn prepare_work() -> Result<(), SdResult> {
    let mem = InProcessMemory::new();
    let resolved = match profiles::resolve_any(PROFILES, &mem) {
        Ok(r) => r,
        Err(e) => {
            rlog!("profile resolve failed, staying vanilla: {e}");
            return Err(SdResult::VERSION);
        }
    };
    match exe_path() {
        Some(path) => {
            if let Err(e) = profiles::verify_file_hash(resolved.profile, &path) {
                rlog!("{e} ({}), staying vanilla", resolved.profile.name);
                return Err(SdResult::VERSION);
            }
        }
        None => {
            rlog!("cannot locate SimCity.exe on disk, staying vanilla");
            return Err(SdResult::VERSION);
        }
    }
    rlog!(
        "profile {} verified (slot {:#x} -> {:#x})",
        resolved.profile.name,
        resolved.dt_update_slot_addr,
        resolved.dt_update_original
    );
    let (preset, mut cfg, step_fix) =
        match session_config_and_step_fix_from_env(|k| std::env::var(k).ok()) {
            Ok(c) => c,
            Err(e) => {
                rlog!("invalid runtime environment ({e}); staying vanilla");
                return Err(SdResult::INVALID);
            }
        };
    *STEP_FIX_LINE.lock().unwrap_or_else(PoisonError::into_inner) = step_fix.line(&cfg);
    *RESOLVED.lock().unwrap_or_else(PoisonError::into_inner) = Some(resolved);
    rlog!(
        "preset {} (bpr {}, hyst {} H [{}, {}] m, uturn fallback {})",
        preset.name(),
        if cfg.enable_bpr { "on" } else { "off" },
        if cfg.hyst.enabled { "on" } else { "off" },
        cfg.hyst.min_hyst_m,
        cfg.hyst.max_hyst_m,
        cfg.hyst.allow_uturn_fallback
    );
    rlog!(
        "stop-line nudge {} (cooldown {} units, margin {} m)",
        if cfg.hyst.enabled && cfg.hyst.enable_stopline_nudge {
            "requested"
        } else {
            "off"
        },
        cfg.hyst.stopline_cooldown_units,
        cfg.hyst.stopline_pos_margin_m
    );
    rlog!(
        "lane_opt: veto 35 m {}, entry lane {} (min gain {} m)",
        if cfg.lane_opt.enable_veto_35m {
            "on"
        } else {
            "off"
        },
        if cfg.lane_opt.enable_entry_lane {
            "on"
        } else {
            "off"
        },
        cfg.lane_opt.min_room_gain_m
    );
    if cfg.speed_mod.enabled() {
        rlog!(
            "speed_mod requested: {:.1}x -> {:.1}x ({:.1}x Cheetah)",
            crate::speed_mod::RETAIL_CHEETAH,
            cfg.speed_mod.cheetah_speed(),
            cfg.speed_mod.mult
        );
    } else {
        rlog!("speed_mod off (retail 2.0x Cheetah)");
    }
    rlog!(
        "bus_declump {}",
        if cfg.bus_declump { "requested" } else { "off" }
    );
    if cfg.od_persist {
        rlog!("od_persist requested ({})", cfg.od_mode.name());
    } else {
        rlog!("od_persist off");
    }
    // §36.31: only with a level (no line otherwise, so the log is unchanged).
    log_step_fix(false);
    match (cfg.car_step.mode, cfg.car_step.share) {
        // §36.38: only with a floor (the lines below are unchanged without).
        (Some(m), share) if cfg.car_step.floor_fps.is_some() => {
            let fps = cfg.car_step.floor_fps.unwrap_or(0);
            let t_star = crate::car_budget::target_period_q(fps, cfg.frame_cap.period_ns());
            let share = share.map_or_else(String::new, |s| {
                format!(
                    ", time budget share {s} (sub-steps at most {:.0}% of the frame)",
                    f64::from(s) * 100.0
                )
            });
            rlog!(
                "car_step requested: {m}{share}, floor {fps} fps (extra sub-steps only while the frame fits in T* = max(1 / floor, frame cap period) = {:.3} ms; cartraffic only)",
                crate::car_budget::q_ms(t_star)
            );
        }
        (Some(_), _) if cfg.car_step.extra.is_some() => rlog!(
            "car_step requested: {} (extra sub-steps of {} dt after the physics pieces; cartraffic only)",
            cfg.car_step,
            crate::car_step::EXTRA_STEP
        ),
        (Some(m), Some(s)) => rlog!(
            "car_step requested: {m}, time budget share {s} (sub-steps at most {:.0}% of the frame; cartraffic only)",
            f64::from(s) * 100.0
        ),
        (Some(m), None) => rlog!("car_step requested: {m} (cartraffic only)"),
        (None, _) => rlog!("car_step off"),
    }
    // §36.34: only when set (no line otherwise).
    if cfg.car_step.padded() {
        rlog!(
            "car_step pad requested: factor {} (every car call of slot 37 padded to {} x its measured duration; an emulated slow CPU; not pure vanilla)",
            cfg.car_step.pad,
            cfg.car_step.pad
        );
    }
    match cfg.vehicle_split.k {
        Some(k) => rlog!(
            "vehicle_split requested: cartraffic DtUpdate x{k} per frame with dt / {k} (car step {})",
            cfg.car_step
                .mode
                .map_or_else(|| "off".to_string(), |m| m.to_string())
        ),
        None => rlog!("vehicle_split off"),
    }
    if cfg.fast.requested() {
        rlog!(
            "fast_step requested: {} (exact memos inside the car sub-step; verify returns the original's result)",
            cfg.fast
        );
    } else {
        rlog!("fast_step off");
    }
    if cfg.leader.requested {
        rlog!(
            "leader_credit requested: {} (credit for the road the same-lane leader vacates in the sub-step, at 0x73557a; probe counts only)",
            cfg.leader
        );
    } else {
        rlog!("leader_credit off");
    }
    if cfg.horizon.requested {
        rlog!(
            "horizon requested: {} (the car's horizon [A+0x164] recomputed in the game's order with the reference step, after an exact self-test; all = after 0x72e2c0 for every reader, curve / stopline / stopline_box = swapped around that one call and restored)",
            cfg.horizon
        );
    } else {
        rlog!("horizon off");
    }
    if cfg.crossing.requested {
        rlog!(
            "crossing count requested (0x73478f -> 0x71f7f0: calls the original and counts stop-parameter crossings, bound / stop mode / runs)"
        );
        // §36.34: only when set (no line otherwise).
        if cfg.crossing.headway {
            rlog!(
                "crossing headway requested (the game time between consecutive crossings of the same (link, dir, lane), on the slot-37 car step clock; count / time only)"
            );
        }
    } else {
        rlog!("crossing count off");
    }
    // §36.37: only when set (no line otherwise, so the log is unchanged).
    if cfg.head_release.requested() {
        rlog!(
            "head_release requested: {} (0x730176 / 0x73018b / 0x7301ae in the stop-line walk: a standing head car with a green light or a clear merge gets C's release one pass earlier)",
            cfg.head_release
        );
    }
    // §36.42: only when set (no line otherwise, so the log is unchanged).
    if cfg.micro.requested() {
        rlog!(
            "micro_step requested: {} (SPEC_MICRO_STEP: k small steps of a braking or following car inside one car step; 0x733ada through the delay instrument's stub, 0x73452c)",
            cfg.micro
        );
    }
    // §36.46 C: only when set (no line otherwise, so the log is unchanged).
    if cfg.lookahead.requested {
        rlog!(
            "lookahead probe requested (0x735547 -> 0x730fb0: calls the original look-ahead of car-following and counts the leaders it finds, by gap class and depth, by follower and leader kind; count only)"
        );
    }
    // §36.43: only when set (no line otherwise, so the log is unchanged).
    if cfg.late.requested() {
        rlog!(
            "late_admission requested: {} (SPEC_LATE_ADMISSION K1: a box occupant of another approach that leaves in this sub-step; the delay instrument's exitClear stubs)",
            cfg.late.mode.name()
        );
    }
    // §36.59: only when set (no line otherwise, so the log is unchanged).
    if cfg.class_time.requested {
        rlog!(
            "class_time requested: {} (car steps, game time and distance at the speed update 0x733ada by class, motion and speed; with the micro step by the helper's outcome; forced brakes at 0x735547 / 0x73557a)",
            cfg.class_time
        );
    }
    // §36.41: only when set (no line otherwise, so the log is unchanged).
    if cfg.delay.requested {
        rlog!(
            "delay_count requested (count only: releases and the sub-steps to the first move, per-car delay records, exitClear refusals, box residence; SPEC_COUNT)"
        );
    }
    // §36.27: only when set (no line otherwise, so the log is unchanged).
    if cfg.alt.requested() {
        rlog!(
            "alt_block requested: {} (m = the game minute sim+0x17a0, read once per cartraffic frame before the original; unreadable -> off)",
            cfg.alt
        );
    }
    match cfg.frame_cap.fps {
        Some(n) => rlog!(
            "frame_cap requested: cartraffic frames at most {n}/s (period {:.3} ms; pacing only, no game write)",
            f64::from(cfg.frame_cap.period_ns()) / 1e6
        ),
        None => rlog!("frame_cap off"),
    }
    if std::env::var_os(SLOT63_ENV).is_some_and(|v| v == "1") {
        if cfg.enable_bpr {
            // Only a request: the hook is installed in `SdAdmit` iff it verifies.
            cfg.bpr.stamp_changed = true;
            rlog!("{SLOT63_ENV}=1: slot-63 penalty-writer hook requested");
        } else {
            rlog!("{SLOT63_ENV}=1 ignored: preset has BPR off (vanilla slot 63 untouched)");
        }
    }
    *ENGINE.lock().unwrap_or_else(PoisonError::into_inner) = Some(EngineState::new(
        EngineSession::new(cfg, resolved.profile, resolved.vehicle_vtable),
    ));
    Ok(())
}

impl EngineState {
    /// A fresh state for `session` (every hourly base at zero).
    fn new(session: EngineSession) -> Self {
        Self {
            session,
            mem: InProcessMemory::new(),
            hotkey_down: false,
            logged_city: 0,
            speed: None,
            speed_ticks: 0,
            car_hourly: None,
            fast_base: crate::fast_step::FastSnapshot::default(),
            leader_base: crate::leader_credit::LeaderSnapshot::default(),
            leader_verify_base: crate::leader_credit::verify::VerifySnapshot::default(),
            horizon_base: [crate::horizon::HorizonSnapshot::default(); 4],
            horizon_group_base: crate::horizon::GroupSnapshot::default(),
            horizon_group_base_off: crate::horizon::GroupSnapshot::default(),
            alt_base: crate::alt_block::AltSnapshot::default(),
            crossing_base: crate::crossing::CrossingSnapshot::default(),
            headway_base: crate::crossing::headway::HeadwaySnapshot::default(),
            head_base: crate::head_release::HeadSnapshot::default(),
            delay_base: crate::delay_count::DelaySnapshot::default(),
            flow_base: crate::delay_count::flow::FlowSnapshot::default(),
            census_base: crate::decision_census::CensusSnapshot::default(),
            class_base: crate::class_time::ClassSnapshot::default(),
            micro_base: crate::micro_step::MicroSnapshot::default(),
            red_head_base: crate::head_release::HeadSnapshot::default(),
            hist_base: crate::micro_step::history::HistSnapshot::default(),
            late_base: crate::late_admission::LateSnapshot::default(),
            look_base: crate::lookahead::LookSnapshot::default(),
            horizon_swap_base: crate::horizon::swap::SwapSnapshot::default(),
            probe_base: crate::substep_probe::ProbeSnapshot::default(),
            two_rate_base: crate::two_rate::Snapshot::default(),
            sleep_base: crate::car_sleep::Snapshot::default(),
            pad_base: crate::car_pad::PadSnapshot::default(),
        }
    }
}

fn exe_path() -> Option<std::path::PathBuf> {
    use std::os::windows::ffi::OsStringExt;
    use windows_sys::Win32::System::LibraryLoader::GetModuleFileNameW;
    let mut buf = [0u16; 1024];
    // SAFETY: null module = the process executable; buffer length passed.
    let n = unsafe { GetModuleFileNameW(core::ptr::null_mut(), buf.as_mut_ptr(), 1024) };
    let n = usize::try_from(n)
        .ok()
        .filter(|&n| n > 0 && n < buf.len())?;
    Some(std::ffi::OsString::from_wide(buf.get(..n)?).into())
}

/// `SdAdmit`: pin the module and install the hooks (ordered, single owner).
///
/// # Safety
/// Called by the Simoder host after a successful `SdPrepare`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn SdAdmit(owner: SdHandle) -> SdResult {
    guarded(|| {
        let mut lc = LIFECYCLE.lock().unwrap_or_else(PoisonError::into_inner);
        lc.admit(owner, admit_work)
    })
}

fn admit_work() -> Result<(), SdResult> {
    let resolved =
        (*RESOLVED.lock().unwrap_or_else(PoisonError::into_inner)).ok_or(SdResult::NOT_READY)?;
    if !pin_module() {
        rlog!("module pin failed; refusing to hook");
        return Err(SdResult::INDETERMINATE);
    }
    // Phase 1 (P0-1): resolve every requested optional target against the
    // pristine image before the first hook is installed, so no installer
    // ever verifies bytes an earlier one already patched (the v4.2a
    // `ShiftRefill` sites vs §34.4 steering).
    let req = admit_request();
    let targets = admit::resolve_targets(resolved.profile, &InProcessMemory::new(), &req);
    // Phase 2: install, each from its pre-resolved target.
    install_hooks(&resolved)?;
    // Opt-in, on the hook just installed: no new patch.
    install_vehicle_split(&resolved);
    // Opt-in, on the same hook: no new patch.
    install_frame_cap(&resolved);
    // Optional and non-fatal: any failure keeps the v4 post-DtUpdate writer.
    install_penalty_hook(&resolved, targets.penalty);
    // Optional and non-fatal: any failure keeps vanilla routing.
    install_hyst_hooks(&resolved, targets.hyst);
    // Optional and non-fatal (needs the hysteresis target): any failure
    // keeps vanilla's 5-unit stuck re-plan.
    install_stopline_nudge(&resolved, targets.stopline);
    // Optional and non-fatal: any failure keeps vanilla lanes.
    install_lane_opt(&resolved, targets.lane_opt);
    // Optional and non-fatal: any failure keeps the retail 2.0x Cheetah.
    install_speed_mod(&resolved, targets.speed_mod);
    // Optional and non-fatal: any failure keeps vanilla bus dispatch.
    install_bus_dispatch(&resolved, targets.bus_dispatch);
    // Optional and non-fatal: any failure keeps vanilla trip destinations.
    install_od_persist(&resolved, &req, targets.od_persist, targets.od_steering);
    // Optional and non-fatal: any failure keeps the vanilla car step.
    install_car_step(&resolved, targets.car_step, targets.car_step_sites);
    // Optional and non-fatal: any failure keeps the original functions.
    install_fast_step(&resolved, targets.fast_agent, targets.fast_curve);
    // Optional and non-fatal: any failure keeps the vanilla leader gap.
    install_leader_credit(&resolved, targets.leader_credit);
    // §36.31: the switch's line, after both of its parts.
    log_step_fix(false);
    // Optional and non-fatal: any failure keeps the vanilla horizon.
    install_horizon(&resolved, targets.horizon);
    // Optional and non-fatal: any failure keeps the vanilla call.
    install_crossing(&resolved, targets.crossing);
    // Optional and non-fatal: any failure keeps the vanilla call.
    install_lookahead(&resolved, targets.lookahead);
    // Optional and non-fatal: any failure keeps the vanilla walk.
    install_head_release(&resolved, targets.head_release);
    // Optional and non-fatal: any failure keeps the vanilla calls.
    install_delay_count(&resolved, targets.delay_count, targets.micro_step);
    // §36.58: no site of its own; armed only on the two installs above.
    install_decision_census();
    // §36.27, last: no patch of its own; it states what alternates.
    install_alt_block(&resolved);
    Ok(())
}

/// §36.31: logs the session's `step fix:` line, if any (`take` at drain:
/// cleared after).
fn log_step_fix(take: bool) {
    let mut g = STEP_FIX_LINE.lock().unwrap_or_else(PoisonError::into_inner);
    let line = if take { g.take() } else { g.clone() };
    drop(g);
    if let Some(line) = line {
        rlog!("{line}");
    }
}

/// The optional features this session asked for (phase 1 of `SdAdmit`).
fn admit_request() -> AdmitRequest {
    let od = od_requested();
    AdmitRequest {
        penalty: penalty_hook_requested(),
        hyst: hyst_requested().is_some(),
        stopline: stopline_requested(),
        lane_opt: lane_opt_requested().is_some(),
        speed_mod: speed_mod_requested().is_some(),
        bus_declump: bus_declump_requested(),
        od_persist: od.is_some(),
        od_shadow: od.is_some_and(|(_, shadow, _)| shadow),
        car_step: car_step_requested().is_some(),
        car_step_sites: car_step_sites_requested(),
        fast_agent: fast_step_requested().agent.requested(),
        fast_curve: fast_step_requested().curve.requested(),
        leader_credit: leader_credit_requested().requested,
        horizon: horizon_requested().requested,
        crossing: crossing_requested(),
        // §36.52: `redline` needs the stop-query site of the head release.
        head_release: head_release_requested().requested() || redline_requested(),
        delay_count: delay_requested()
            || micro_requested().requested()
            || late_requested().requested(),
        micro_step: micro_requested().requested(),
        micro_step_horizon: micro_requested().horizon,
        // §36.56: `unblock` needs the three arc calls of exitClear.
        micro_step_unblock: unblock_requested(),
        lookahead: lookahead_requested(),
    }
}

/// `true` if the session asked for the v4.2b §30 stop-line nudge.
fn stopline_requested() -> bool {
    ENGINE
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .as_ref()
        .is_some_and(|st| st.session.wants_stopline_nudge())
}

/// `true` if the session asked for the slot-63 path (`SLOT63_ENV`, BPR on).
fn penalty_hook_requested() -> bool {
    ENGINE
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .as_ref()
        .is_some_and(|st| st.session.wants_penalty_hook())
}

/// The session's hysteresis settings, if enabled.
fn hyst_requested() -> Option<crate::hyst_replan::HystConfig> {
    ENGINE
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .as_ref()
        .map(|st| st.session.config().hyst)
        .filter(|h| h.enabled)
}

/// Number of patched v4.2a call sites.
fn hyst_sites_installed() -> u32 {
    use crate::hooks::HookId;
    u32::from(REGISTRY.is_installed(HookId::ShiftRefillEnterLink))
        + u32::from(REGISTRY.is_installed(HookId::ShiftRefillOvershoot))
}

#[cfg(target_arch = "x86")]
fn hyst_status() -> HystStatusV1 {
    use crate::hyst_replan::live::{HYST, HYST_GATE};
    HystStatusV1::capture(&HYST, hyst_sites_installed(), HYST_GATE.panics())
}

#[cfg(not(target_arch = "x86"))]
fn hyst_status() -> HystStatusV1 {
    HystStatusV1 {
        size: core::mem::size_of::<HystStatusV1>() as u32,
        version: 1,
        installed_sites: hyst_sites_installed(),
        ..HystStatusV1::default()
    }
}

fn log_hyst_stats(when: &str) {
    let h = hyst_status();
    if h.installed_sites == 0 && h.calls == 0 {
        return;
    }
    rlog!(
        "hyst ({when}): sites {}, armed {}, calls {}, bypassed {}, gated {}, kept {}, switched {}, uturn fallbacks {}, errors {}, panics {}",
        { h.installed_sites },
        { h.enabled },
        { h.calls },
        { h.bypassed },
        { h.gated_skip },
        { h.kept },
        { h.switched },
        { h.uturn_fallbacks },
        { h.errors },
        { h.panics }
    );
}

#[cfg(target_arch = "x86")]
fn install_hyst_hooks(resolved: &ResolvedProfile, target: Target<profiles::ResolvedHyst>) {
    use crate::hyst_replan::HystTarget;
    use crate::hyst_replan::live::{HYST, ShiftRefillFn, shift_refill_stub};
    let Some(cfg) = hyst_requested() else {
        return;
    };
    let r = match target {
        Some(Ok(r)) => r,
        Some(Err(e)) => {
            rlog!("hyst hook not verified ({e}); routing stays vanilla");
            return;
        }
        None => return,
    };
    let target = HystTarget {
        layout: r.layout,
        car_handler: resolved.profile.car_handler_id,
        vehicle_vtable: resolved.vehicle_vtable,
    };
    if r.vehicle_vtable != resolved.vehicle_vtable || !HYST.configure(target, &cfg) {
        rlog!("hyst hook target mismatch; routing stays vanilla");
        return;
    }
    // Coerce to the exact fn-pointer type: `ShiftRefill`'s verified ABI.
    let stub: ShiftRefillFn = shift_refill_stub;
    let replacement = stub as *const () as usize as u32;
    let ids = admit::HYST_HOOKS;
    // All-or-nothing: a failure rolls back what was patched, newest first.
    if let Err(e) = admit::install_call_group(
        &REGISTRY,
        &mut x86::LivePatcher,
        &ids,
        &r.call_sites,
        r.original,
        replacement,
    ) {
        rlog!(
            "hyst call site {:#x} install failed ({:?}), {} rolled back; routing stays vanilla",
            e.site,
            e.error,
            e.rolled_back
        );
        return;
    }
    HYST.set_enabled(true);
    rlog!(
        "hooked {} + {} -> stub {replacement:#x} (orig {:#x}); H [{}, {}] m, uturn fallback {}",
        ids[0].name(),
        ids[1].name(),
        r.original,
        cfg.min_hyst_m,
        cfg.max_hyst_m,
        cfg.allow_uturn_fallback
    );
}

#[cfg(not(target_arch = "x86"))]
fn install_hyst_hooks(_resolved: &ResolvedProfile, _target: Target<profiles::ResolvedHyst>) {
    // The game is 32-bit; other architectures never hook.
    let _ = hyst_requested();
}

/// Verifies the §30 stuck block and arms the session's stop-line nudge.
#[cfg(target_arch = "x86")]
fn install_stopline_nudge(
    _resolved: &ResolvedProfile,
    resolved_layout: Target<profiles::HystLayout>,
) {
    use crate::hyst_replan::live::HYST;
    if !stopline_requested() {
        return;
    }
    let Some(target) = HYST.target().copied() else {
        rlog!("stop-line nudge needs the verified hysteresis target; stop lines stay vanilla");
        return;
    };
    match resolved_layout {
        Some(Ok(layout)) if layout == target.layout => {}
        Some(Ok(_)) => {
            rlog!(
                "stop-line nudge layout differs from the hysteresis target; stop lines stay vanilla"
            );
            return;
        }
        Some(Err(e)) => {
            rlog!("stop-line nudge not verified ({e}); stop lines stay vanilla");
            return;
        }
        None => return,
    }
    let mut guard = ENGINE.lock().unwrap_or_else(PoisonError::into_inner);
    let Some(st) = guard.as_mut() else {
        return;
    };
    st.session.set_stopline_target(Some(target));
    let c = st.session.config().hyst;
    rlog!(
        "stop-line timer nudge armed (stuck block {:#x}/{:#x} verified, link-entry sites {}); H [{}, {}] m, cooldown {} units, margin {} m",
        target.layout.stuck_check_window_va,
        target.layout.stuck_replan_call_va,
        hyst_sites_installed(),
        c.min_hyst_m,
        c.max_hyst_m,
        c.stopline_cooldown_units,
        c.stopline_pos_margin_m
    );
}

#[cfg(not(target_arch = "x86"))]
fn install_stopline_nudge(_resolved: &ResolvedProfile, _layout: Target<profiles::HystLayout>) {
    // The game is 32-bit; other architectures never touch agents.
}

fn stopline_status(session: &EngineSession) -> StopLineStatusV1 {
    StopLineStatusV1::capture(
        &session.config().hyst,
        session.stopline_armed(),
        &session.stopline_stats(),
    )
}

fn log_stopline_stats(session: &EngineSession, when: &str) {
    let s = stopline_status(session);
    if s.enabled == 0 && s.passes == 0 {
        return;
    }
    rlog!(
        "stop-line nudge ({when}): armed {}, passes {}, scans {}, gated {}, cooldown skips {}, kept {}, nudges {}, lookup misses {}, errors {}",
        { s.armed },
        { s.passes },
        { s.scans },
        { s.gated },
        { s.cooldown_skips },
        { s.kept },
        { s.nudges },
        { s.lookup_misses },
        { s.errors }
    );
}

/// The session's `lane_opt` settings, if any part is enabled.
fn lane_opt_requested() -> Option<crate::lane_opt::LaneOptConfig> {
    ENGINE
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .as_ref()
        .map(|st| st.session.config().lane_opt)
        .filter(crate::lane_opt::LaneOptConfig::any)
}

/// Part A state: not installed / patched / toggled back (kill switch).
const VETO_NONE: u8 = 0;
const VETO_ACTIVE: u8 = 1;
const VETO_SUSPENDED: u8 = 2;
static VETO_STATE: core::sync::atomic::AtomicU8 = core::sync::atomic::AtomicU8::new(VETO_NONE);

#[cfg(target_arch = "x86")]
fn lane_status() -> LaneOptStatusV1 {
    use crate::hooks::HookId;
    use crate::lane_opt::live::{LANE, LANE_GATE};
    LaneOptStatusV1::capture(
        &LANE,
        REGISTRY.is_installed(HookId::EntryLaneOpt),
        LANE_GATE.panics(),
    )
}

#[cfg(not(target_arch = "x86"))]
fn lane_status() -> LaneOptStatusV1 {
    LaneOptStatusV1 {
        size: core::mem::size_of::<LaneOptStatusV1>() as u32,
        version: 1,
        ..LaneOptStatusV1::default()
    }
}

fn log_lane_stats(when: &str) {
    let l = lane_status();
    if l.entry_installed == 0 && l.calls == 0 && VETO_STATE.load(Ordering::Acquire) == VETO_NONE {
        return;
    }
    rlog!(
        "lane_opt ({when}): veto patched {}, entry installed {} armed {}, calls {}, bypassed {}, passthrough {}, hits {}, misses {}, decisions {}, changed {}, evictions {}, errors {}, panics {}, cached {}",
        { l.veto_patched },
        { l.entry_installed },
        { l.entry_enabled },
        { l.calls },
        { l.bypassed },
        { l.passthrough },
        { l.cache_hits },
        { l.misses },
        { l.decisions },
        { l.changed_lane },
        { l.evictions },
        { l.errors },
        { l.panics },
        { l.cache_len }
    );
}

/// Part A follows the kill switch: the operand is toggled back to 200 m
/// while tripped and re-patched when re-armed (one CAS per transition).
#[cfg(target_arch = "x86")]
fn sync_lane_veto(tripped: bool) {
    use crate::hooks::HookId;
    let state = VETO_STATE.load(Ordering::Acquire);
    let want = !tripped;
    let (next, on) = match (state, want) {
        (VETO_ACTIVE, false) => (VETO_SUSPENDED, false),
        (VETO_SUSPENDED, true) => (VETO_ACTIVE, true),
        _ => return,
    };
    match REGISTRY.toggle_operand(&mut x86::LivePatcher, HookId::LaneChangeVeto, on) {
        Ok(()) => {
            VETO_STATE.store(next, Ordering::Release);
            crate::lane_opt::live::LANE.stats.set_veto_patched(on);
            rlog!(
                "lane veto operand {}",
                if on {
                    "re-patched (35 m)"
                } else {
                    "restored (200 m)"
                }
            );
        }
        Err(e) => {
            // Foreign patch on top of ours: never touch it again.
            VETO_STATE.store(VETO_NONE, Ordering::Release);
            rlog!("lane veto toggle failed ({e:?}); left alone");
        }
    }
}

#[cfg(not(target_arch = "x86"))]
fn sync_lane_veto(_tripped: bool) {
    let _ = (VETO_NONE, VETO_ACTIVE, VETO_SUSPENDED, &VETO_STATE);
}

#[cfg(target_arch = "x86")]
fn install_lane_opt(resolved: &ResolvedProfile, target: Target<profiles::ResolvedLaneOpt>) {
    use crate::hooks::HookId;
    use crate::lane_opt::LaneTarget;
    use crate::lane_opt::live::{LANE, entry_lane_detour};
    let Some(cfg) = lane_opt_requested() else {
        return;
    };
    let r = match target {
        Some(Ok(r)) => r,
        Some(Err(e)) => {
            rlog!("lane_opt not verified ({e}); lanes stay vanilla");
            return;
        }
        None => return,
    };
    if r.vehicle_vtable != resolved.vehicle_vtable {
        rlog!("lane_opt vehicle vtable mismatch; lanes stay vanilla");
        return;
    }
    let l = r.layout;
    let target = LaneTarget {
        layout: l,
        car_handler: resolved.profile.car_handler_id,
        vehicle_vtable: resolved.vehicle_vtable,
    };
    if !LANE.configure(target, &cfg) {
        rlog!("lane_opt target mismatch; lanes stay vanilla");
        return;
    }
    if cfg.enable_veto_35m {
        match REGISTRY.install_code_operand(
            &mut x86::LivePatcher,
            HookId::LaneChangeVeto,
            l.veto_operand_va,
            &profiles::LANE_VETO_PREFIX,
            l.veto_original_operand,
            l.veto_replacement_operand,
        ) {
            Ok(()) => {
                VETO_STATE.store(VETO_ACTIVE, Ordering::Release);
                LANE.stats.set_veto_patched(true);
                rlog!(
                    "patched {} {:#x} -> {:#x} (35.0f)",
                    HookId::LaneChangeVeto.name(),
                    l.veto_original_operand,
                    l.veto_replacement_operand
                );
            }
            Err(e) => rlog!("lane veto operand not patched ({e:?})"),
        }
    }
    if cfg.enable_entry_lane {
        let Some(tramp) = x86::trampoline_for(l.entry_lane_va, r.entry_stolen) else {
            rlog!("entry-lane trampoline allocation failed; lanes stay vanilla");
            return;
        };
        let detour = entry_lane_detour as *const () as usize as u32;
        match REGISTRY.install_jmp_detour(
            &mut x86::LivePatcher,
            HookId::EntryLaneOpt,
            l.entry_lane_va,
            r.entry_stolen,
            tramp,
            detour,
        ) {
            Ok(()) => {
                LANE.set_enabled(true);
                rlog!(
                    "hooked {} -> {detour:#x} (trampoline {tramp:#x}); min gain {} m",
                    HookId::EntryLaneOpt.name(),
                    cfg.min_room_gain_m
                );
            }
            Err(e) => rlog!("entry-lane detour not installed ({e:?}); lanes stay vanilla"),
        }
    }
}

#[cfg(not(target_arch = "x86"))]
fn install_lane_opt(_resolved: &ResolvedProfile, _target: Target<profiles::ResolvedLaneOpt>) {
    // The game is 32-bit; other architectures never hook.
    let _ = lane_opt_requested();
}

/// The session's Ultra-Cheetah settings, if enabled.
fn speed_mod_requested() -> Option<SpeedModConfig> {
    ENGINE
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .as_ref()
        .map(|st| st.session.config().speed_mod)
        .filter(SpeedModConfig::enabled)
}

#[cfg(target_arch = "x86")]
fn install_speed_mod(_resolved: &ResolvedProfile, target: Target<profiles::SpeedModLayout>) {
    let Some(cfg) = speed_mod_requested() else {
        return;
    };
    let l = match target {
        Some(Ok(l)) => l,
        Some(Err(e)) => {
            rlog!("speed_mod not verified ({e}); Cheetah stays 2.0x");
            return;
        }
        None => return,
    };
    // Patch while the cell holds the retail 2.0 and sub-stepping is off:
    // the swaps change nothing the game can see; arming is a separate
    // atomic store.
    SPEED_CAP_F32.reset();
    SPEED_SUBSTEP.disarm();
    SPEED_SUBSTEP.stats.reset();
    SPEED_SUBSTEP.bind_app(&l);
    let cell = SPEED_CAP_F32.va();
    // Coerce to the exact fn-pointer type first: the slot must hold a
    // `void __thiscall(this, f32)` (`ret 4`).
    let stub: x86::PipeDtUpdateFn = x86::pipe_dt_update_substep_stub;
    let stub = stub as *const () as usize as u32;
    if let Err(e) = admit::install_speed_mod_sites(&REGISTRY, &mut x86::LivePatcher, &l, cell, stub)
    {
        rlog!(
            "speed_mod {} install failed ({:?}), {} rolled back; Cheetah stays 2.0x",
            e.id.name(),
            e.error,
            e.rolled_back
        );
        return;
    }
    let mut guard = ENGINE.lock().unwrap_or_else(PoisonError::into_inner);
    let Some(st) = guard.as_mut() else {
        return;
    };
    st.speed = Some((l, cfg));
    let live = if KILL.is_tripped() {
        SPEED_STATE.store(SPEED_SUSPENDED, Ordering::Release);
        None
    } else {
        SPEED_CAP_F32.arm(&cfg);
        SPEED_SUBSTEP.arm(&cfg);
        SPEED_STATE.store(SPEED_ACTIVE, Ordering::Release);
        let mut live_mem = InProcessMemory::new();
        Some(sync_live_cheetah_speed(
            &mut live_mem,
            &l,
            cfg.cheetah_speed(),
            true,
        ))
    };
    rlog!(
        "speed_mod: {:.1}x -> {:.1}x ({:.1}x Cheetah); {:#x} + {:#x} -> cell {cell:#x} = {}; cTransportPipe::DtUpdate slot {:#x} -> adaptive stub {stub:#x} (k up to {}: phase steps ceil(dt / 0.95) <= 8, k - steps round-robin refreshes; armed {}); live {live:?}",
        crate::speed_mod::RETAIL_CHEETAH,
        cfg.cheetah_speed(),
        cfg.mult,
        l.clamp_insn_va + 4,
        l.cheetah_insn_va + 4,
        SPEED_CAP_F32.get(),
        l.pipe_dt_update_vtable_slot,
        cfg.mult.ceil() as u32,
        SPEED_SUBSTEP.is_armed()
    );
}

#[cfg(not(target_arch = "x86"))]
fn install_speed_mod(_resolved: &ResolvedProfile, _target: Target<profiles::SpeedModLayout>) {
    // The game is 32-bit; other architectures never hook.
    let _ = speed_mod_requested();
}

/// Ultra-Cheetah follows the kill switch (main thread): tripped → cell and
/// live speed back to 2.0; re-armed → boosted again. While armed, a retail
/// Cheetah speed is re-boosted every [`SPEED_RECHECK_TICKS`] ticks.
fn sync_speed_mod(st: &mut EngineState, tripped: bool) {
    let Some((layout, cfg)) = st.speed else {
        return;
    };
    let state = SPEED_STATE.load(Ordering::Acquire);
    let (next, armed) = match (state, !tripped) {
        (SPEED_ACTIVE, false) => (SPEED_SUSPENDED, false),
        (SPEED_SUSPENDED, true) => (SPEED_ACTIVE, true),
        (SPEED_ACTIVE, true) => {
            st.speed_ticks = st.speed_ticks.wrapping_add(1);
            if st.speed_ticks.is_multiple_of(SPEED_RECHECK_TICKS) {
                let _ = sync_live_cheetah_speed(&mut st.mem, &layout, cfg.cheetah_speed(), true);
            }
            return;
        }
        _ => return,
    };
    if armed {
        SPEED_CAP_F32.arm(&cfg);
        SPEED_SUBSTEP.arm(&cfg);
    } else {
        SPEED_CAP_F32.reset();
        SPEED_SUBSTEP.disarm();
    }
    SPEED_STATE.store(next, Ordering::Release);
    let live = sync_live_cheetah_speed(&mut st.mem, &layout, cfg.cheetah_speed(), armed);
    rlog!(
        "speed_mod {}: cell {}, live {live:?}",
        if armed {
            "re-armed"
        } else {
            "reset by kill switch"
        },
        SPEED_CAP_F32.get()
    );
}

/// Drain: cell and live speed back to retail before the operands are
/// restored (the engine lock may be busy: the cell reset alone suffices).
fn reset_speed_mod_for_drain() {
    SPEED_CAP_F32.reset();
    SPEED_SUBSTEP.disarm();
    if SPEED_STATE.swap(SPEED_NONE, Ordering::AcqRel) == SPEED_NONE {
        return;
    }
    if let Ok(mut e) = ENGINE.try_lock()
        && let Some(st) = e.as_mut()
        && let Some((layout, cfg)) = st.speed.take()
    {
        let live = sync_live_cheetah_speed(&mut st.mem, &layout, cfg.cheetah_speed(), false);
        rlog!("speed_mod (drain): cell 2.0, live {live:?}");
    }
}

/// Super Cheetah sub-stepping counters (kill switch / drain).
fn log_speed_stats(when: &str) {
    let s = SPEED_SUBSTEP.stats.snapshot();
    let installed = REGISTRY.is_installed(crate::hooks::HookId::PipeDtUpdateSubstep);
    if !installed && s.calls == 0 {
        return;
    }
    rlog!(
        "speed_mod pipe adaptive ({when}): slot {}, armed {}, pipe calls {}, DtUpdate runs {} ({:.2} per call), boosted calls {}, phase splits {}, extra rr runs {} (skipped {}, rejected {}), max dt {:.3}, no live speed {}, panics {} (gate {})",
        if installed { "hooked" } else { "vanilla" },
        SPEED_SUBSTEP.is_armed(),
        s.calls,
        s.substeps,
        if s.calls == 0 {
            0.0
        } else {
            s.substeps as f64 / s.calls as f64
        },
        s.boosted_calls,
        s.phase_splits,
        s.extra_rr_runs,
        s.rr_skipped,
        s.rr_rejected,
        f64::from(s.max_dt_milli) / 1000.0,
        s.no_speed,
        s.panics,
        PIPE_SUBSTEP_GATE.panics()
    );
}

/// The session's §36.10 car step mode, if requested.
fn car_step_requested() -> Option<crate::car_step::CarStepMode> {
    ENGINE
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .as_ref()
        .and_then(|st| st.session.config().car_step.mode)
}

/// §36.17: the session's skip groups (`0` = none) and cull counter.
fn car_step_skip_requested() -> (u32, bool) {
    ENGINE
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .as_ref()
        .map_or((0, false), |st| {
            let c = st.session.config().car_step;
            (c.skip, c.cull_count)
        })
}

/// §36.32: the calibration pair of the part timing (`rdtsc` and the
/// slot-37 stub's clock, read together; `(0, 0)` off x86).
fn probe_clock() -> (u64, u64) {
    #[cfg(target_arch = "x86")]
    {
        crate::substep_probe::live::clock_pair()
    }
    #[cfg(not(target_arch = "x86"))]
    {
        (0, 0)
    }
}

/// §36.32: the session's sub-step instruments (`substep_probe::FLAG_*`;
/// `0` = none).
fn car_step_probe_requested() -> u32 {
    ENGINE
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .as_ref()
        .map_or(0, |st| {
            use crate::substep_probe::{FLAG_FROZEN, FLAG_PART_TIME};
            let c = st.session.config().car_step;
            let mut f = 0;
            if c.frozen_count {
                f |= FLAG_FROZEN;
            }
            if c.part_time {
                f |= FLAG_PART_TIME;
            }
            f
        })
}

/// §36.35: the session's walk of the census and two-rate stepping
/// (`substep_probe::WALK_FAST` or `WALK_CHECKED`).
#[cfg(target_arch = "x86")]
fn car_step_walk_requested() -> u32 {
    ENGINE
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .as_ref()
        .map_or(crate::substep_probe::WALK_FAST, |st| {
            if st.session.config().car_step.walk_checked {
                crate::substep_probe::WALK_CHECKED
            } else {
                crate::substep_probe::WALK_FAST
            }
        })
}

/// §36.33: the session's two-rate mode (`0` = off, `two_rate::MODE_SKIP`,
/// or a class mask).
fn car_step_two_rate_requested() -> u32 {
    ENGINE
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .as_ref()
        .map_or(0, |st| st.session.config().car_step.two_rate)
}

/// §36.39: the session's two-rate flow threshold (1/10,000; `0` = unset).
fn car_step_two_rate_flow_min_requested() -> u32 {
    ENGINE
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .as_ref()
        .map_or(0, |st| st.session.config().car_step.two_rate_flow_min)
}

/// §36.17: the sub-step call-site groups to resolve (the skip groups, plus
/// `cull` for the cull counter; §36.32: plus `integrate` for the census;
/// `0` = none).
fn car_step_sites_requested() -> u32 {
    let (skip, count) = car_step_skip_requested();
    let g = sites_for(skip, count, car_step_probe_requested());
    sleep_sites(
        two_rate_sites(g, car_step_two_rate_requested()),
        car_step_sleep_requested(),
    )
}

/// §36.40: the session's sleep mode (`0` = off).
fn car_step_sleep_requested() -> u32 {
    ENGINE
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .as_ref()
        .map_or(0, |st| st.session.config().car_step.sleep)
}

/// §36.40: `g` plus the sites of sleep `mode`: #12 (integrate) and H4
/// (the agent lookup in car-following) always; with verify or `prepass`
/// also H1a (`0x735ecc`), H1b (`0x735ed6`), H2 (`0x73602b`) and H3
/// (`0x734c4a`).
fn sleep_sites(g: u32, mode: u32) -> u32 {
    use crate::substep_skip::SkipGroup;
    if mode == 0 {
        return g;
    }
    let mut g = g | SkipGroup::Integrate.bit() | profiles::SLEEP_FOLLOW_BIT;
    if crate::car_sleep::wants_prepass(mode) {
        g |= profiles::PREPASS_LINKS_BIT
            | profiles::PREPASS_WALK_BIT
            | profiles::SLEEP_LANE_BIT
            | profiles::SLEEP_INTENTS_BIT;
    }
    g
}

/// §36.33: `g` plus the groups of two-rate `mode`: #7 (follow), #12
/// (integrate), #19 (cull, §36.35.8), and for classes the pre-pass links
/// call `0x735ecc`. §36.36: in the new form also #6 (prepass), #11
/// (lotfollow), #14 / #15 (lotmove) (#8 and #13 come with follow and
/// integrate), and with the boxes coarse the pre-pass boxes call
/// `0x735e29`.
fn two_rate_sites(g: u32, mode: u32) -> u32 {
    use crate::substep_skip::SkipGroup;
    if mode == 0 {
        return g;
    }
    let g = g | SkipGroup::Follow.bit() | SkipGroup::Integrate.bit() | SkipGroup::Cull.bit();
    if !crate::two_rate::is_classes(mode) {
        return g;
    }
    let mut g = g | profiles::PREPASS_LINKS_BIT;
    if mode & crate::two_rate::PARTS_FORM != 0 {
        g |= SkipGroup::Prepass.bit() | SkipGroup::LotFollow.bit() | SkipGroup::LotMove.bit();
        if mode & crate::two_rate::COARSE_BOXES != 0 {
            g |= profiles::PREPASS_BOXES_BIT;
        }
    }
    // §36.39: the stop-line walk call, and the lane-pass call.
    if mode & crate::two_rate::PREPASS_WALK != 0 {
        g |= profiles::PREPASS_WALK_BIT;
        if mode & crate::two_rate::PREPASS_LANES != 0 {
            g |= profiles::PREPASS_LANES_BIT;
        }
    }
    g
}

/// The groups the sites of `skip`, the cull counter and the §36.32
/// instruments `probe` need.
fn sites_for(skip: u32, count: bool, probe: u32) -> u32 {
    use crate::substep_skip::SkipGroup;
    let mut g = skip;
    if count {
        g |= SkipGroup::Cull.bit();
    }
    if probe & crate::substep_probe::FLAG_FROZEN != 0 {
        g |= SkipGroup::Integrate.bit();
    }
    if probe & crate::substep_probe::FLAG_PART_TIME != 0 {
        g |= crate::substep_skip::ALL_GROUPS;
    }
    g
}

/// The session's §36.14 car step time budget share, if requested.
#[cfg(target_arch = "x86")]
fn car_step_share_requested() -> Option<f32> {
    ENGINE
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .as_ref()
        .and_then(|st| st.session.config().car_step.share)
}

/// The session's §36.38 car step floor (frames per second), if requested.
#[cfg(target_arch = "x86")]
fn car_step_floor_requested() -> Option<u32> {
    ENGINE
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .as_ref()
        .and_then(|st| st.session.config().car_step.floor_fps)
}

/// The session's §36.34 pad factor (`0` = off).
#[cfg(target_arch = "x86")]
fn car_step_pad_requested() -> u32 {
    ENGINE
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .as_ref()
        .map_or(0, |st| {
            let c = st.session.config().car_step;
            if c.padded() { c.pad } else { 0 }
        })
}

/// The session's §36.16 extra sub-steps per frame, if requested.
#[cfg(target_arch = "x86")]
fn car_step_extra_requested() -> Option<u32> {
    ENGINE
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .as_ref()
        .and_then(|st| st.session.config().car_step.extra)
}

/// Opens the hourly car step log (requested, whether or not the hook
/// verifies: the frame profile still runs).
fn open_car_step_hourly(resolved: &ResolvedProfile) -> bool {
    let clock = GameClock::from_profile(resolved.profile);
    if let Some(st) = ENGINE
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .as_mut()
    {
        st.car_hourly = clock.map(|c| (c, HourlyWindow::new()));
    }
    clock.is_some()
}

#[cfg(target_arch = "x86")]
fn install_car_step(
    resolved: &ResolvedProfile,
    target: Target<profiles::ResolvedCarStep>,
    sites: Target<profiles::ResolvedSubstepSites>,
) {
    let Some(mode) = car_step_requested() else {
        // §36.11 / §36.12 / §36.19: the hourly line also carries the
        // vehicle update split, the frame cap and the memos.
        if vehicle_split_requested().is_some()
            || frame_cap_requested().is_some()
            || fast_step_requested().requested()
            || leader_credit_requested().requested
            || horizon_requested().requested
            || crossing_requested()
            || lookahead_requested()
            || head_release_requested().requested()
            || delay_requested()
            || micro_requested().requested()
            || late_requested().requested()
            || alt_requested().requested()
        {
            let _ = open_car_step_hourly(resolved);
        }
        return;
    };
    let hourly = open_car_step_hourly(resolved);
    let r = match target {
        Some(Ok(r)) => r,
        Some(Err(e)) => {
            rlog!("car_step not verified ({e}); slot 37 stays vanilla (hourly log {hourly})");
            return;
        }
        None => return,
    };
    CAR_STEP.disarm();
    CAR_STEP.stats.reset();
    CAR_STEP.bind(&r, mode);
    // §36.14: only with the max step (the session rejects anything else).
    let share = car_step_share_requested()
        .filter(|_| matches!(mode, crate::car_step::CarStepMode::MaxStep(_)));
    CAR_STEP.budget.bind(share);
    // §36.38: only with the max step (the session rejects anything else).
    // `T*` takes the frame cap's period when the cap is armed (it is
    // installed before slot 37); the invariant-TSC check runs here, once.
    let floor = car_step_floor_requested()
        .filter(|_| matches!(mode, crate::car_step::CarStepMode::MaxStep(_)));
    let cap_ns = if FRAME_CAP.is_armed() {
        FRAME_CAP.period_ns()
    } else {
        0
    };
    let cpu = floor.is_some() && crate::car_budget::invariant_tsc();
    CAR_STEP.budget.bind_floor(floor, cap_ns, cpu);
    // §36.16: only with the split mode (the session rejects anything else).
    let extra = car_step_extra_requested()
        .filter(|_| matches!(mode, crate::car_step::CarStepMode::Split(_)))
        .unwrap_or(0);
    CAR_STEP.bind_extra(extra);
    // Coerce to the exact fn-pointer type first: the slot must hold a
    // `void __thiscall(this, f32)` (`ret 4`).
    let stub: x86::CarStepFn = x86::car_step_stub;
    let stub = stub as *const () as usize as u32;
    if let Err(e) = admit::install_car_step(&REGISTRY, &mut x86::LivePatcher, &r, stub) {
        rlog!("car_step install failed ({e:?}); slot 37 stays vanilla");
        return;
    }
    // §36.34: the pad (the parser rejects it with extra sub-steps).
    let pad = if extra > 0 {
        0
    } else {
        car_step_pad_requested()
    };
    crate::car_pad::bind_kill(KILL.reason_cell());
    crate::car_pad::bind(pad);
    CAR_STEP.arm();
    // Without extra sub-steps exactly the mode's own text.
    let desc = crate::car_step::CarStepConfig {
        mode: Some(mode),
        share: None,
        extra: (extra > 0).then_some(extra),
        skip: 0,
        cull_count: false,
        ..crate::car_step::CarStepConfig::default()
    };
    rlog!(
        "car_step: {desc}; cTransportVehicle slot 37 {:#x} ({:#x}) -> stub {stub:#x}; split = slot 63 once + k x sub-step {:#x} (k = max(cfg, ceil(dt / 0.1)) <= {}), cartraffic handler {:#x} only; armed {}; hourly log {hourly}",
        r.slot_addr,
        r.original,
        r.layout.substep_va,
        crate::car_step::MAX_PIECES,
        r.car_handler,
        CAR_STEP.is_armed()
    );
    if extra > 0 {
        rlog!(
            "car_step extra: {extra} sub-steps of {} dt after the physics pieces each frame (physics = (dt - {extra} x {}) / k, last piece takes the remainder); pass-through if dt > {} (extra_large) or dt < {} x {extra} x {} (extra_small)",
            crate::car_step::EXTRA_STEP,
            crate::car_step::EXTRA_STEP,
            crate::car_step::ENGINE_MAX_STEP,
            crate::car_step::EXTRA_FRAME_FACTOR,
            crate::car_step::EXTRA_STEP
        );
    }
    install_substep_sites(&r, sites, extra);
    if pad != 0 {
        rlog!("{}", crate::car_pad::InstallLine(pad));
    }
    if let Some(s) = CAR_STEP.budget.share() {
        rlog!(
            "car_step budget: share {s}; k = max(ceil(dt / 0.1), min(k_max, max(1, floor(s * base / ((1 - s) * c))))), frame <= base / (1 - s) = {:.2} x base; c = sub-step wall time, base = frame period - sub-steps (EMA, safe side), samples dropped above {} ms; warm-up <= {} pieces until {} samples; budget down to the engine minimum = original slot 37",
            1.0 / (1.0 - f64::from(s)),
            crate::car_budget::MAX_PERIOD_NS / 1_000_000,
            crate::car_budget::WARM_PIECES,
            crate::car_budget::WARM_SAMPLES
        );
    }
    if let Some(fps) = CAR_STEP.budget.floor_fps() {
        rlog!(
            "{}",
            crate::car_budget::FloorInstallLine {
                floor_fps: fps,
                cap_ns: CAR_STEP.budget.cap_ns(),
                t_star_q: CAR_STEP.budget.target_q(),
                cpu: CAR_STEP.budget.cpu_wanted(),
                share: CAR_STEP.budget.share(),
            }
        );
    }
}

/// §36.17: redirects the sub-step call sites of the requested skip groups
/// (only with extra sub-steps bound) and of the cull counter, after slot 37
/// is ours and armed. All-or-nothing: a site that fails to verify or
/// install rolls the others back, and the extra sub-steps run without
/// skips. Logs one line either way.
#[cfg(target_arch = "x86")]
fn install_substep_sites(
    r: &profiles::ResolvedCarStep,
    sites: Target<profiles::ResolvedSubstepSites>,
    extra: u32,
) {
    use crate::substep_skip::{CULL_SITE, GroupList, SITE_ORIG, SUBSTEP, SkipGroup, live};
    let (skip_req, count) = car_step_skip_requested();
    // Defensive: the parser rejects skips without extra sub-steps.
    let skip = if extra > 0 { skip_req } else { 0 };
    // §36.32: the parser rejects the instruments with extra sub-steps.
    let probe = if extra > 0 {
        0
    } else {
        car_step_probe_requested()
    };
    // §36.33: the parser rejects two-rate stepping with extra sub-steps.
    let tr_mode = if extra == 0 {
        car_step_two_rate_requested()
    } else {
        0
    };
    let two_rate = tr_mode != 0;
    let classes = crate::two_rate::is_classes(tr_mode);
    // §36.40: the parser accepts the sleep only with the max step (no
    // extra sub-steps) and without two-rate, the census or the timers.
    let sleep = if extra == 0 && !two_rate && probe == 0 {
        car_step_sleep_requested()
    } else {
        0
    };
    crate::car_sleep::unbind();
    crate::car_sleep::STATS.reset();
    SUBSTEP.unbind();
    crate::substep_probe::PROBE.unbind();
    crate::substep_probe::STATS.reset();
    crate::two_rate::unbind();
    crate::two_rate::STATS.reset();
    // §36.35: the walk of the census and two-rate (fast unless asked),
    // published before any of their stubs can run.
    let walk = car_step_walk_requested();
    crate::substep_probe::WALK.store(walk, Ordering::Release);
    let walk_name = crate::substep_probe::walk_name(walk);
    if skip == 0 && !count && probe == 0 && !two_rate && sleep == 0 {
        if skip_req != 0 {
            rlog!("car_step extra skip refused (no extra sub-steps bound); no call site patched");
        }
        return;
    }
    let frozen = probe & crate::substep_probe::FLAG_FROZEN != 0;
    let part_time = probe & crate::substep_probe::FLAG_PART_TIME != 0;
    let want = sleep_sites(
        two_rate_sites(sites_for(skip, count, probe), tr_mode),
        sleep,
    );
    let refuse = |why: &str| {
        if skip != 0 || count {
            rlog!(
                "car_step extra skip / cull count refused ({why}); no call site patched; extra sub-steps run without skips, no cull count"
            );
        }
        if probe != 0 {
            rlog!(
                "car_step sub-step instruments refused ({why}); no call site patched; frozen count {frozen}, part time {part_time}"
            );
        }
        if two_rate {
            rlog!(
                "car_step two-rate refused ({why}); no call site patched; every link direction steps at the fine rate"
            );
        }
        if sleep != 0 {
            rlog!(
                "car_step sleep refused ({why}); no call site patched; every car steps on every sub-step"
            );
        }
    };
    let s = match sites {
        Some(Ok(s)) => s,
        Some(Err(e)) => return refuse(&format!("not verified: {e}")),
        None => return refuse("not resolved"),
    };
    // The stubs are compiled for the EA table.
    if s.sites != &profiles::CAR_SUBSTEP_SITES[..]
        || r.layout.substep_sites != &profiles::CAR_SUBSTEP_SITES[..]
        || s.groups != want
    {
        return refuse("site table or groups differ from the compiled stubs");
    }
    let mut patches = [admit::SitePatch {
        id: crate::hooks::HookId::VehicleCarStep,
        site: 0,
        original: 0,
        stub: 0,
    }; crate::substep_skip::SITES + 9];
    let mut n = 0usize;
    let mut desc = String::new();
    let mut probe_desc = String::new();
    let mut tr_desc = String::new();
    let mut sl_desc = String::new();
    let sl_stubs = crate::car_sleep::live::stubs();
    for (i, row) in s.rows() {
        // §36.40: the sleep's #12 stub (H5; two-rate, the census and the
        // timers are refused with it).
        if sleep != 0 && row.num == 12 {
            let (Some(slot), Some(cell)) = (SITE_ORIG.get(i), patches.get_mut(n)) else {
                return refuse("row index out of range");
            };
            if row.callee_va == 0 {
                return refuse("zero callee");
            }
            slot.store(row.callee_va, Ordering::Release);
            crate::car_sleep::live::INT_ORIG.store(row.callee_va, Ordering::Release);
            *cell = admit::SitePatch {
                id: row.id,
                site: row.site_va,
                original: row.callee_va,
                stub: sl_stubs[5],
            };
            n += 1;
            sl_desc.push_str(&format!(
                " H5 #12 {:#x}->{:#x} integrator ret {:#x};",
                row.site_va, row.callee_va, row.stack_bytes
            ));
            continue;
        }
        // §36.33: the two-rate rows (#7, #12, and §36.35.8 the cull #19)
        // take the two-rate stubs (the integrator stub also does the
        // census, the cull stub the cull counter).
        let tr = if two_rate {
            crate::two_rate::live::stub_for(i, count, tr_mode)
        } else {
            None
        };
        // §36.32: the instruments' rows take their stubs (census, timed).
        let census = if tr.is_none() {
            crate::substep_probe::live::stub_for(i, probe, count)
        } else {
            None
        };
        // §36.17: the skip rows and the cull counter (exactly the rows of
        // the resolved groups when only those are requested).
        let own = skip & row.group.bit() != 0 || (i == CULL_SITE && count);
        let plain = if tr.is_none() && census.is_none() && own {
            live::stub_for(i, count)
        } else {
            None
        };
        if tr.is_none() && census.is_none() && plain.is_none() {
            if own {
                return refuse("no stub for a row");
            }
            // A row of a group resolved for another job (two-rate takes
            // #7 and #12 only; #8 and #13 stay vanilla).
            continue;
        }
        let Some(stub) = tr.or(census).or(plain) else {
            return refuse("no stub for a row");
        };
        let (Some(slot), Some(cell)) = (SITE_ORIG.get(i), patches.get_mut(n)) else {
            return refuse("row index out of range");
        };
        if row.callee_va == 0 {
            return refuse("zero callee");
        }
        // Published before the patch goes live and never cleared.
        slot.store(row.callee_va, Ordering::Release);
        if tr.is_some() && i == crate::two_rate::live::ROW_BOX_INTEGRATE {
            // §36.36: the box integrator stub calls the census stub of #13
            // when the census is installed (it counts and calls the
            // original), else the original.
            let target = if frozen {
                crate::substep_probe::live::stub_for(i, crate::substep_probe::FLAG_FROZEN, false)
                    .unwrap_or(row.callee_va)
            } else {
                row.callee_va
            };
            crate::two_rate::live::BOX_INT_TARGET.store(target, Ordering::Release);
        }
        *cell = admit::SitePatch {
            id: row.id,
            site: row.site_va,
            original: row.callee_va,
            stub,
        };
        n += 1;
        if tr.is_some() {
            tr_desc.push_str(&format!(
                " #{} {:#x}->{:#x} {} ret {:#x} two-rate{};",
                row.num,
                row.site_va,
                row.callee_va,
                row.group.name(),
                row.stack_bytes,
                if frozen && (row.num == 12 || row.num == 13) {
                    " + census"
                } else if count && i == CULL_SITE {
                    " + cull count"
                } else {
                    ""
                }
            ));
            continue;
        }
        if census.is_some() {
            let role = match (
                frozen && matches!(row.num, 12 | 13),
                i == CULL_SITE && count,
            ) {
                (true, _) => "census + timed",
                (false, true) => "timed + cull count",
                (false, false) => "timed",
            };
            probe_desc.push_str(&format!(
                " #{} {:#x}->{:#x} {} ret {:#x} {role};",
                row.num,
                row.site_va,
                row.callee_va,
                row.group.name(),
                row.stack_bytes
            ));
            continue;
        }
        let role = if i == CULL_SITE && count {
            if skip & SkipGroup::Cull.bit() != 0 {
                "count + skip"
            } else {
                "count"
            }
        } else {
            "skip"
        };
        desc.push_str(&format!(
            " #{} {:#x}->{:#x} {} ret {:#x} {role};",
            row.num,
            row.site_va,
            row.callee_va,
            row.group.name(),
            row.stack_bytes
        ));
    }
    if classes {
        // §36.33.7: the pre-pass links call of the horizon writer, verified
        // with the rows; the stubs write `[veh + 0x29c]`.
        let (site, callee) = s.prepass_links;
        if site == 0 || callee == 0 {
            return refuse("pre-pass links call 0x735ecc not verified");
        }
        if r.layout.h_offset != crate::two_rate::live::H_OFF {
            return refuse("h offset differs from the compiled stubs");
        }
        let Some(cell) = patches.get_mut(n) else {
            return refuse("too many sites");
        };
        crate::two_rate::live::PREPASS_ORIG.store(callee, Ordering::Release);
        *cell = admit::SitePatch {
            id: crate::hooks::HookId::HorizonLinks,
            site,
            original: callee,
            stub: crate::two_rate::live::prepass_links_stub_addr(tr_mode),
        };
        n += 1;
        if tr_mode & crate::two_rate::PARTS_FORM != 0
            && tr_mode & crate::two_rate::COARSE_PREPASS != 0
        {
            tr_desc.push_str(&format!(
                " pre-pass {site:#x}->{callee:#x} horizon writer ret 0xc h = dt for coarse cars on piece 1, left alone on later pieces;"
            ));
        } else {
            tr_desc.push_str(&format!(
                " pre-pass {site:#x}->{callee:#x} horizon writer ret 0xc h = dt for coarse cars;"
            ));
        }
        if tr_mode & crate::two_rate::PARTS_FORM != 0
            && tr_mode & crate::two_rate::COARSE_BOXES != 0
        {
            // §36.36: the boxes call of the same writer (same callee).
            let (bsite, bcallee) = s.prepass_boxes;
            if bsite == 0 || bcallee != callee {
                return refuse("pre-pass boxes call 0x735e29 not verified");
            }
            let Some(cell) = patches.get_mut(n) else {
                return refuse("too many sites");
            };
            *cell = admit::SitePatch {
                id: crate::hooks::HookId::HorizonBoxes,
                site: bsite,
                original: bcallee,
                stub: crate::two_rate::live::box_writer_stub_addr(),
            };
            n += 1;
            tr_desc.push_str(&format!(
                " pre-pass boxes {bsite:#x}->{bcallee:#x} horizon writer ret 0xc h = dt for box cars{};",
                if tr_mode & crate::two_rate::COARSE_PREPASS != 0 {
                    " on piece 1, left alone on later pieces"
                } else {
                    ""
                }
            ));
        }
        if tr_mode & crate::two_rate::PREPASS_WALK != 0 {
            // §36.39: the stop-line walk call 0x73602b (the `stopline`
            // reader's id: free, the horizon readers are rejected with
            // classes).
            let (wsite, wcallee) = s.prepass_walk;
            if wsite == 0 || wcallee == 0 {
                return refuse("pre-pass walk call 0x73602b not verified");
            }
            let Some(cell) = patches.get_mut(n) else {
                return refuse("too many sites");
            };
            crate::two_rate::live::WALK_ORIG.store(wcallee, Ordering::Release);
            *cell = admit::SitePatch {
                id: crate::hooks::HookId::HorizonStopLinks,
                site: wsite,
                original: wcallee,
                stub: crate::two_rate::live::walk_stub_addr(),
            };
            n += 1;
            tr_desc.push_str(&format!(
                " pre-pass walk {wsite:#x}->{wcallee:#x} stop-line walk ret 0xc skipped on pieces 2..k for cars standing in coarse dirs;"
            ));
            if tr_mode & crate::two_rate::PREPASS_LANES != 0 {
                let (lsite, lcallee) = s.prepass_lanes;
                if lsite == 0 || lcallee == 0 {
                    return refuse("pre-pass lane-pass call 0x73604c not verified");
                }
                let Some(cell) = patches.get_mut(n) else {
                    return refuse("too many sites");
                };
                crate::two_rate::live::LANE_ORIG.store(lcallee, Ordering::Release);
                *cell = admit::SitePatch {
                    id: crate::hooks::HookId::TwoRateLanePass,
                    site: lsite,
                    original: lcallee,
                    stub: crate::two_rate::live::lane_stub_addr(),
                };
                n += 1;
                tr_desc.push_str(&format!(
                    " pre-pass lanes {lsite:#x}->{lcallee:#x} lane pass ret 0x10 skipped on pieces 2..k for coarse dirs;"
                ));
            }
        }
    }
    if sleep != 0 {
        // §36.40: H4, and with verify or `prepass` H1a, H1b, H2, H3.
        let x = r.layout.sleep;
        let (fsite, fcallee) = s.sleep_follow;
        if fsite == 0 || fcallee == 0 {
            return refuse("car-following call 0x7353f6 not verified");
        }
        if r.layout.h_offset != crate::car_sleep::V_H {
            return refuse("h offset differs from the compiled stubs");
        }
        if x.follow_resume == 0 || x.signal_fn == 0 || x.reserve_fn == 0 {
            return refuse("no resume or replay address");
        }
        use crate::car_sleep::live as sl;
        sl::LOOKUP_ORIG.store(fcallee, Ordering::Release);
        sl::FOLLOW_RESUME.store(x.follow_resume, Ordering::Release);
        sl::LANE_RESUME.store(x.lane_resume, Ordering::Release);
        sl::SIGNAL_FN.store(x.signal_fn, Ordering::Release);
        sl::RESERVE_FN.store(x.reserve_fn, Ordering::Release);
        let mut list = vec![(
            crate::hooks::HookId::SleepFollowLookup,
            (fsite, fcallee),
            sl_stubs[0],
            "H4 car-following lookup",
            4u32,
        )];
        if crate::car_sleep::wants_prepass(sleep) {
            let (lsite, lcallee) = s.sleep_lane;
            if lsite == 0 || lcallee != fcallee || x.lane_resume == 0 {
                return refuse("lane pass call 0x734c4a not verified");
            }
            for (pair, what) in [
                (s.prepass_links, "pre-pass links call 0x735ecc not verified"),
                (
                    s.sleep_intents,
                    "pre-pass intents call 0x735ed6 not verified",
                ),
                (s.prepass_walk, "pre-pass walk call 0x73602b not verified"),
            ] {
                if pair.0 == 0 || pair.1 == 0 {
                    return refuse(what);
                }
            }
            sl::HORIZON_ORIG.store(s.prepass_links.1, Ordering::Release);
            sl::INTENTS_ORIG.store(s.sleep_intents.1, Ordering::Release);
            sl::WALK_ORIG.store(s.prepass_walk.1, Ordering::Release);
            list.extend([
                (
                    crate::hooks::HookId::HorizonLinks,
                    s.prepass_links,
                    sl_stubs[2],
                    "H1a horizon writer",
                    0xc,
                ),
                (
                    crate::hooks::HookId::SleepIntents,
                    s.sleep_intents,
                    sl_stubs[3],
                    "H1b intents",
                    0xc,
                ),
                (
                    crate::hooks::HookId::HorizonStopLinks,
                    s.prepass_walk,
                    sl_stubs[4],
                    "H2 stop-line walk",
                    0xc,
                ),
                (
                    crate::hooks::HookId::SleepLaneLookup,
                    (lsite, lcallee),
                    sl_stubs[1],
                    "H3 lane-pass lookup",
                    4,
                ),
            ]);
        }
        for (id, (site, callee), stub, what, pop) in list {
            let Some(cell) = patches.get_mut(n) else {
                return refuse("too many sites");
            };
            *cell = admit::SitePatch {
                id,
                site,
                original: callee,
                stub,
            };
            n += 1;
            sl_desc.push_str(&format!(" {what} {site:#x}->{callee:#x} ret {pop:#x};"));
        }
        sl_desc.push_str(&format!(
            " resume H4 {:#x}, H3 {:#x}; replays {:#x} (signal demand), {:#x} (reservation test)",
            x.follow_resume, x.lane_resume, x.signal_fn, x.reserve_fn
        ));
    }
    if let Err(e) = admit::install_site_patches(
        &REGISTRY,
        &mut x86::LivePatcher,
        patches.get(..n).unwrap_or(&[]),
    ) {
        return refuse(&format!(
            "install failed at {:#x}: {:?}; rolled back {}",
            e.site, e.error, e.rolled_back
        ));
    }
    SUBSTEP.bind(skip, count, r.layout.spawn_wait_offset);
    if sleep != 0 {
        // §36.40: published after every site is in place (the stubs pass
        // through until then).
        crate::car_sleep::bind(sleep);
        rlog!(
            "car_step sleep: {}",
            crate::car_sleep::InstallLine(sleep, &sl_desc)
        );
    }
    if probe != 0 {
        for t in &crate::substep_probe::STILL {
            t.reset();
        }
        let (t, ns) = probe_clock();
        crate::substep_probe::STATS.calibrate(t, ns);
        crate::substep_probe::PROBE.bind(probe);
        rlog!(
            "car_step sub-step instruments: frozen count {frozen}, part time {part_time} (count / time only; the game is unchanged); {n} sites:{probe_desc}"
        );
    }
    if frozen {
        rlog!(
            "car_step frozen count: census after the real call at the integrator sites (count only; the game is unchanged); vector check: arg 4 == [this+{:#x}] + link x {:#x} + {:#x} + dir x {:#x} (boxes [this+{:#x}] + box x {:#x} + dir x {:#x}), else refused shape; entries of {} bytes, live = transIdx != -1, moved = +4 != +0 bitwise; buckets first / later / unknown from the slot-37 stub; still-twice table {} links per kind; {walk_name}",
            crate::substep_probe::LINKS.array_off,
            crate::substep_probe::LINKS.stride,
            crate::substep_probe::LINKS.vec_off,
            crate::substep_probe::DIR_STRIDE,
            crate::substep_probe::BOXES.array_off,
            crate::substep_probe::BOXES.stride,
            crate::substep_probe::DIR_STRIDE,
            crate::substep_probe::ENTRY_BYTES,
            crate::substep_probe::TABLE_LINKS,
        );
    }
    if part_time {
        let (t, ns) = crate::substep_probe::STATS.calibration();
        rlog!(
            "car_step part time: every row timed with rdtsc around the real call (16 + n instructions per call, 2 of them rdtsc; the 32-bit difference added to two 32-bit words with carry per site and bucket); the whole sub-step 0x736080 timed per bucket in the slot-37 stub (the whole original on a pass-through frame, slot 63 included); buckets first / later / unknown; ticks to us by rdtsc / QPC pairs at arm (tsc {t}, {ns} ns) and at each line"
        );
    }
    // §36.39: the flow threshold, set before the table is bound.
    let flow_min = if classes {
        car_step_two_rate_flow_min_requested()
    } else {
        0
    };
    crate::two_rate::TABLE.set_flow_min(flow_min);
    if classes && tr_mode & crate::two_rate::PARTS_FORM != 0 {
        // §36.36: the new form.
        crate::two_rate::bind(tr_mode);
        rlog!(
            "{}",
            crate::two_rate::ClassInstall {
                mode: tr_mode,
                sites: &tr_desc,
                walk: walk_name,
            }
        );
    } else if classes {
        crate::two_rate::bind(tr_mode);
        rlog!(
            "car_step two-rate classes: {}; link directions only (boxes, the rest of the pre-pass, lots, pose / commit and spawn run on every piece; the cull of a link direction runs on piece 1 and on the later pieces where its car-following and integrator run at the fine step); per frame of k >= 2 pieces with dt <= 0.1, each link direction gets a class from the previous frame's integrator walks: still = no live entry moved, flow = every live entry moved in every processed piece, queue = anything else (no record, refused walk, link beyond the table: queue); the listed classes run on every piece with the piece's step; the others run car-following and the integrator once, on piece 1, with [veh + 0x29c] = dt (swapped around the call, the piece's h put back after it), and return at once on pieces 2..k (ret 0x10, eax kept); the pre-pass horizon writer runs with h = dt for their cars on every piece; frames with dt > 0.1, one piece, pass-through, kill switch, disarm: every direction at the fine step, table reset; table {} links; CHANGES the game;{tr_desc} {walk_name}",
            crate::two_rate::ModeName(tr_mode),
            crate::two_rate::TABLE_LINKS
        );
    } else if two_rate {
        crate::two_rate::bind(tr_mode);
        rlog!(
            "car_step two-rate: link directions only (boxes, pre-pass, lots, pose / commit and spawn run on every piece; the cull of a link direction runs on piece 1 and on the later pieces where its car-following and integrator run); every direction runs on piece 1 of a frame of k >= 2 pieces; on piece j >= 2 a direction runs if an entry moved in piece j - 1 (+4 != +0 or +0xc != +8 after its integrator call), its vector changed since its car-following call of piece j - 1 (begin, end or live count), a read was refused or it has no record of piece j - 1; otherwise its car-following and integrator calls of that piece return at once (ret 0x10, eax kept); one-piece, pass-through, kill switch, disarm: nothing skipped, table reset; table {} links; CHANGES the game;{tr_desc} {walk_name}",
            crate::two_rate::TABLE_LINKS
        );
    }
    if classes && (tr_mode & crate::two_rate::PREPASS_WALK != 0 || flow_min != 0) {
        // §36.39.
        rlog!(
            "{}",
            crate::two_rate::PrepassInstall(tr_mode, flow_min, &tr_desc)
        );
    }
    if skip == 0 && !count {
        return;
    }
    rlog!(
        "car_step extra skip: groups {} on extra pieces only (clear on physics pieces and pass-through frames; skipped calls keep eax){}; cull count {}{}; {n} sites:{desc}",
        GroupList(skip),
        if skip & SkipGroup::Spawn.bit() != 0 {
            format!(
                "; spawn skipped: this + {:#x} saved before and restored after each extra piece",
                r.layout.spawn_wait_offset
            )
        } else {
            String::new()
        },
        count,
        if count {
            " (#19 counted on every sub-step: calls, calls that delivered, cars = eax)"
        } else {
            ""
        }
    );
}

#[cfg(not(target_arch = "x86"))]
fn install_car_step(
    resolved: &ResolvedProfile,
    _target: Target<profiles::ResolvedCarStep>,
    _sites: Target<profiles::ResolvedSubstepSites>,
) {
    // The game is 32-bit; other architectures never hook.
    if car_step_requested().is_some()
        || vehicle_split_requested().is_some()
        || frame_cap_requested().is_some()
        || fast_step_requested().requested()
        || leader_credit_requested().requested
        || horizon_requested().requested
        || crossing_requested()
        || lookahead_requested()
        || head_release_requested().requested()
        || delay_requested()
        || micro_requested().requested()
        || late_requested().requested()
        || alt_requested().requested()
    {
        let _ = open_car_step_hourly(resolved);
    }
}

/// The session's §36.19 memo settings.
fn fast_step_requested() -> crate::fast_step::FastStepConfig {
    ENGINE
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .as_ref()
        .map(|st| st.session.config().fast)
        .unwrap_or_default()
}

/// §36.19: installs the requested memos, each from its pre-resolved
/// target and independently of the other. The agent memo's four entry
/// detours go in all-or-nothing (erase and clear first, so nothing is
/// cached before its invalidation is live); a memo arms only after all of
/// its detours are in. Logs one line per memo either way.
#[cfg(target_arch = "x86")]
fn install_fast_step(
    resolved: &ResolvedProfile,
    agent: Target<profiles::ResolvedFastAgent>,
    curve: Target<profiles::ResolvedFastCurve>,
) {
    use crate::admit::DetourPatch;
    use crate::fast_step::{self, AGENT_KEYS, CURVE_SLOTS, FastMode, live};
    use crate::hooks::HookId;
    let cfg = fast_step_requested();
    if !cfg.requested() {
        return;
    }
    let (mxcsr, cw) = crate::hooks::read_fp_env();
    rlog!(
        "fast_step: FP environment of the installing thread: MXCSR {mxcsr:#06x} (control bits {:#06x}), x87 control word {cw:#06x}",
        mxcsr & fast_step::CURVE_FACTS.mxcsr_control_mask
    );
    live::bind_kill(KILL.reason_cell());
    fast_step::IDENT.bind(resolved.profile.car_handler_id);
    let [find_s, index_s, erase_s, clear_s, curve_s] = live::detours();
    if cfg.agent.requested() {
        let refuse = |why: &str| {
            rlog!(
                "fast_step agent lookup refused ({why}); no entry patched; 0x7232d0 / 0x728e30 stay the originals"
            );
        };
        match agent {
            None => refuse("not resolved"),
            Some(Err(e)) => refuse(&format!("not verified: {e}")),
            Some(Ok(a)) => {
                fast_step::AGENT.arm(FastMode::Off);
                let plan = [
                    (HookId::FastAgentErase, erase_s, &live::ERASE_TRAMP),
                    (HookId::FastAgentClear, clear_s, &live::CLEAR_TRAMP),
                    (HookId::FastAgentFind, find_s, &live::FIND_TRAMP),
                    (HookId::FastAgentIndex, index_s, &live::INDEX_TRAMP),
                ];
                let mut patches = [DetourPatch {
                    id: HookId::FastAgentFind,
                    entry_va: 0,
                    expected: [0; 8],
                    stolen: 8,
                    trampoline: 0,
                    stub: 0,
                }; 4];
                let mut ok = true;
                for (((e, orig), (id, stub, cell)), slot) in
                    a.entries().into_iter().zip(plan).zip(patches.iter_mut())
                {
                    let len = usize::from(e.stolen);
                    let Some(t) = x86::trampoline_for_len(e.va, orig, len) else {
                        ok = false;
                        break;
                    };
                    // Published before the detour goes live; never cleared.
                    cell.store(t, Ordering::Release);
                    *slot = DetourPatch {
                        id,
                        entry_va: e.va,
                        expected: orig,
                        stolen: len,
                        trampoline: t,
                        stub,
                    };
                }
                if !ok {
                    refuse("trampoline allocation failed");
                } else if let Err(e) =
                    admit::install_detour_group(&REGISTRY, &mut x86::LivePatcher, &patches)
                {
                    refuse(&format!(
                        "install failed at {:#x}: {:?}; rolled back {}",
                        e.site, e.error, e.rolled_back
                    ));
                } else {
                    fast_step::AGENT.arm(cfg.agent);
                    fast_step::INSTALLED[0].store(cfg.agent as u32, Ordering::Release);
                    let mut desc = String::new();
                    for x in &patches {
                        desc.push_str(&format!(
                            " {:#x} -> {:#x} (trampoline {:#x}, {} bytes relocated);",
                            x.entry_va, x.stub, x.trampoline, x.stolen
                        ));
                    }
                    rlog!(
                        "fast_step agent lookup: {}; erase, clear, find, operator[] detoured:{desc} table {AGENT_KEYS} keys x 16 bytes, valid while [map+4] / [map+8] are unchanged; active only inside the cartraffic DtUpdate, on the main thread, for ecx = cartraffic + {:#x}; hit check [node] == key; flush each frame {}",
                        cfg.agent.name(),
                        fast_step::AGENT_FACTS.map_offset,
                        fast_step::AGENT_FACTS.flush_each_frame
                    );
                }
            }
        }
    }
    if cfg.curve.requested() {
        let refuse = |why: &str| {
            rlog!("fast_step curve table refused ({why}); 0x6c68e0 stays the original");
        };
        match curve {
            None => refuse("not resolved"),
            Some(Err(e)) => refuse(&format!("not verified: {e}")),
            Some(Ok(c)) => {
                fast_step::CURVE.arm(FastMode::Off, cfg.curve_index);
                let e = c.layout.curve;
                let len = usize::from(e.stolen);
                match x86::trampoline_for_len(e.va, c.original, len) {
                    None => refuse("trampoline allocation failed"),
                    Some(t) => {
                        live::CURVE_TRAMP.store(t, Ordering::Release);
                        let p = DetourPatch {
                            id: HookId::FastCurveTable,
                            entry_va: e.va,
                            expected: c.original,
                            stolen: len,
                            trampoline: t,
                            stub: curve_s,
                        };
                        match admit::install_detour_group(&REGISTRY, &mut x86::LivePatcher, &[p]) {
                            Err(e) => refuse(&format!("install failed: {:?}", e.error)),
                            Ok(()) => {
                                fast_step::CURVE.arm(cfg.curve, cfg.curve_index);
                                fast_step::INSTALLED[1].store(cfg.curve as u32, Ordering::Release);
                                rlog!(
                                    "fast_step curve table: {}; {:#x} -> {curve_s:#x} (trampoline {t:#x}); {}, keyed by the 48 input bytes ({} entries x 96 bytes in a .bss table of {CURVE_SLOTS}), flushed when the MXCSR control bits change; active only inside the cartraffic DtUpdate, on the main thread; a hit copies 40 bytes and returns eax = entry esp - 0xc, ecx = bez ({})",
                                    cfg.curve.name(),
                                    e.va,
                                    fast_step::CurveGeometry(cfg.curve_index),
                                    {
                                        let (sets, ways) = cfg.curve_index.geometry();
                                        sets * ways
                                    },
                                    match cfg.curve {
                                        FastMode::On if cfg.curve_index.hit_path() =>
                                            "hits answered by the hand-written, call-free hit path",
                                        FastMode::On => "hits through the Rust body",
                                        _ => "verify: the original always runs",
                                    }
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

#[cfg(not(target_arch = "x86"))]
fn install_fast_step(
    _resolved: &ResolvedProfile,
    _agent: Target<profiles::ResolvedFastAgent>,
    _curve: Target<profiles::ResolvedFastCurve>,
) {
    // The game is 32-bit; other architectures never hook.
}

/// The session's §36.21 leader credit settings.
fn leader_credit_requested() -> crate::leader_credit::LeaderCreditConfig {
    ENGINE
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .as_ref()
        .map(|st| st.session.config().leader)
        .unwrap_or_default()
}

/// §36.21: redirects the verified leader-gap call `0x73557a` to the stub
/// (one `E8` CAS through the registry; the original callee is published
/// in `ORIG` before the site goes live and never cleared), then arms.
/// Logs one line either way.
#[cfg(target_arch = "x86")]
fn install_leader_credit(
    resolved: &ResolvedProfile,
    target: Target<profiles::ResolvedLeaderCredit>,
) {
    use crate::leader_credit::{self, FACTS, live};
    let cfg = leader_credit_requested();
    if !cfg.requested {
        return;
    }
    let refuse = |why: &str| {
        rlog!("leader_credit refused ({why}); 0x73557a stays the original call to 0x71f170");
    };
    match target {
        None => refuse("not resolved"),
        Some(Err(e)) => refuse(&format!("not verified: {e}")),
        Some(Ok(r)) => {
            leader_credit::scope().disarm();
            live::bind_kill(KILL.reason_cell());
            leader_credit::IDENT.bind(resolved.profile.car_handler_id);
            // Published before the site goes live; never cleared.
            live::ORIG.store(r.site.callee_va, Ordering::Release);
            // §36.30: the stub variant (verify mode, credit alternated).
            let stub = live::stub_for(cfg.verify, cfg.alt);
            match admit::install_leader_credit(&REGISTRY, &mut x86::LivePatcher, &r, stub) {
                Err(e) => refuse(&format!("install failed: {e:?}")),
                Ok(()) => {
                    leader_credit::scope().arm(&cfg.settings());
                    if cfg.verify {
                        leader_credit::verify::scope().arm();
                    }
                    leader_credit::INSTALLED.store(1, Ordering::Release);
                    rlog!(
                        "leader_credit: {}; {:#x} -> {stub:#x} (original {:#x}, {} stack bytes, result in st0, FLT_MAX {:#x} = no leader); active only inside the cartraffic DtUpdate, on the main thread, for ecx = cartraffic; g <= 0 and no-leader results untouched; not following = *pOut = -1 and FLT_MAX{}",
                        cfg,
                        r.site.site_va,
                        r.site.callee_va,
                        FACTS.stack_bytes,
                        FACTS.flt_max_bits,
                        leader_credit_alt_clause(&cfg)
                    );
                    if cfg.verify {
                        rlog!(
                            "leader_credit verify: {}",
                            leader_credit::verify::InstallRule {
                                mode: cfg.mode,
                                sequence: REGISTRY
                                    .is_installed(crate::hooks::HookId::VehicleCarStep),
                            }
                        );
                    }
                }
            }
        }
    }
}

#[cfg(not(target_arch = "x86"))]
fn install_leader_credit(
    _resolved: &ResolvedProfile,
    _target: Target<profiles::ResolvedLeaderCredit>,
) {
    // The game is 32-bit; other architectures never hook.
}

/// §36.30: the leader install line's clause on the credit's alternation
/// (empty without `SC13_ALT_BLOCK_MIN` or with `probe`, so the line is
/// unchanged then).
#[cfg(target_arch = "x86")]
fn leader_credit_alt_clause(cfg: &crate::leader_credit::LeaderCreditConfig) -> &'static str {
    if !alt_requested().requested() || cfg.c <= 0.0 {
        ""
    } else if cfg.alt {
        "; alternation: the credit is alternated (SC13_LEADER_CREDIT_ALT=1: OFF blocks take the OFF path)"
    } else {
        "; alternation: the credit is NOT alternated (SC13_LEADER_CREDIT_ALT=0: applied in both phases, the per-phase counters follow the frame's phase, alt off stays 0)"
    }
}

/// §36.21: the installed settings, if the stub is in.
fn leader_credit_installed() -> Option<crate::leader_credit::Settings> {
    (crate::leader_credit::INSTALLED.load(Ordering::Acquire) != 0)
        .then(|| crate::leader_credit::STATE.settings())
}

/// §36.21: the leader credit line over the whole run (kill switch, drain).
fn log_leader_credit_stats(when: &str) {
    use crate::leader_credit::{AltKept, GuardReport, LeaderAlt, LeaderReport, STATS};
    let Some(cfg) = leader_credit_installed() else {
        return;
    };
    let s = STATS.snapshot();
    let alt = crate::alt_block::ALT.configured();
    rlog!(
        "leader_credit ({when}): {}{}{}",
        LeaderReport { s: &s, cfg },
        AltKept { on: alt, s: &s },
        LeaderAlt { on: alt, s: &s }
    );
    rlog!(
        "leader_credit guards ({when}): {}",
        GuardReport { s: &s, cfg }
    );
    // §36.45: the gap classes by depth, and for helped followers.
    rlog!(
        "leader_credit depth ({when}): whole run; {}",
        crate::leader_credit::DepthReport(&s)
    );
    // §36.30: only with the verify mode.
    let v = &crate::leader_credit::verify::scope();
    if v.is_on() {
        rlog!(
            "leader_credit verify ({when}): {}",
            crate::leader_credit::verify::VerifyReport {
                s: &v.stats.snapshot(),
                mode: cfg.mode
            }
        );
    }
}

/// §36.21: the leader credit line of one game hour (deltas and the hour's
/// minimum gaps), after the `car_step hour` line.
fn log_leader_credit_hour(st: &mut EngineState, from: u32, to: u32) {
    use crate::leader_credit::{AltKept, GuardReport, LeaderAlt, LeaderReport, STATS};
    let Some(cfg) = leader_credit_installed() else {
        return;
    };
    let now = STATS.snapshot();
    let mut d = now.delta(&st.leader_base);
    st.leader_base = now;
    d.mins = STATS.take_hour_mins();
    d.phase_min = STATS.take_hour_phase_mins();
    let alt = crate::alt_block::ALT.configured();
    rlog!(
        "leader_credit hour (game min {from} -> {to}): {}{}{}",
        LeaderReport { s: &d, cfg },
        AltKept { on: alt, s: &d },
        LeaderAlt { on: alt, s: &d }
    );
    rlog!(
        "leader_credit guards hour (game min {from} -> {to}): {}",
        GuardReport { s: &d, cfg }
    );
    // §36.45: the gap classes by depth, and for helped followers.
    rlog!(
        "leader_credit depth hour (game min {from} -> {to}): {}",
        crate::leader_credit::DepthReport(&d)
    );
    // §36.30: only with the verify mode.
    let v = &crate::leader_credit::verify::scope();
    if v.is_on() {
        let now = v.stats.snapshot();
        let mut vd = now.delta(&st.leader_verify_base);
        st.leader_verify_base = now;
        vd.max = v.stats.take_hour_max();
        rlog!(
            "leader_credit verify hour (game min {from} -> {to}): {}",
            crate::leader_credit::verify::VerifyReport {
                s: &vd,
                mode: cfg.mode
            }
        );
    }
}

/// §36.21: forgets the identity, the totals and the installed flag (after
/// the site is restored).
fn reset_leader_credit() {
    crate::leader_credit::scope().disarm();
    crate::leader_credit::IDENT.unbind();
    crate::leader_credit::STATS.reset();
    crate::leader_credit::CELLS_LIVE.reset();
    // §36.30: the verify records, cells and totals (cleared at drain).
    crate::leader_credit::verify::scope().reset();
    crate::leader_credit::INSTALLED.store(0, Ordering::Release);
}

/// The session's §36.23 horizon settings.
fn horizon_requested() -> crate::horizon::HorizonConfig {
    ENGINE
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .as_ref()
        .map(|st| st.session.config().horizon)
        .unwrap_or_default()
}

/// §36.23: installs each requested horizon reader on its own,
/// all-or-nothing per reader (the callees and the find are published in
/// `ORIG*` / `FIND` before any site goes live and never cleared), then arms
/// if any reader is in. Logs one line per requested reader and one summary.
#[cfg(target_arch = "x86")]
fn install_horizon(resolved: &ResolvedProfile, target: Target<profiles::ResolvedHorizon>) {
    use crate::horizon::{self, Reader, ReaderList, UNVERIFIED, live};
    let cfg = horizon_requested();
    if !cfg.requested {
        return;
    }
    let r = match target {
        None => {
            rlog!("horizon refused (not resolved); every reader stays vanilla");
            return;
        }
        Some(Err(e)) => {
            rlog!("horizon refused (not verified: {e}); every reader stays vanilla");
            return;
        }
        Some(Ok(r)) => r,
    };
    horizon::scope().disarm();
    live::bind_kill(KILL.reason_cell());
    horizon::IDENT.bind(resolved.profile.car_handler_id);
    // Published before any site goes live; never cleared.
    let callee = |x: Reader| r.sites.readers[x as usize].callee_va;
    live::ORIG.store(callee(Reader::All), Ordering::Release);
    live::ORIG_CURVE.store(callee(Reader::Curve), Ordering::Release);
    live::ORIG_STOP.store(callee(Reader::Stopline), Ordering::Release);
    live::FIND.store(r.sites.find_va, Ordering::Release);
    // §36.26: the swap readers get the lean or the full stubs; §36.28:
    // `all` gets the h swap stubs (lean / verify; the links site keeps the
    // stage-1 body when the sampler is requested) or stage 1 (full); the
    // same sites and registry entries.
    let all_stubs = horizon::swap::all_stubs(cfg.stub, cfg.group_speed);
    let stubs = live::stubs_for(cfg.stub, cfg.group_speed);
    let got = admit::install_horizon(&REGISTRY, &mut x86::LivePatcher, &r, cfg.readers, stubs);
    let mut installed = 0u32;
    for x in Reader::ALL {
        let sites = r.sites.readers[x as usize];
        match got[x as usize] {
            admit::ReaderInstall::NotRequested => {}
            admit::ReaderInstall::Installed => {
                installed |= x.bit();
                if x == Reader::All {
                    rlog!(
                        "horizon reader all: {} site(s) {:x?} -> {:#x} redirected ({})",
                        sites.site_vas.len(),
                        sites.site_vas,
                        sites.callee_va,
                        horizon::swap::AllSites(all_stubs)
                    );
                } else {
                    rlog!(
                        "horizon reader {}: {} site(s) {:x?} -> {:#x} redirected ({} stub)",
                        x.name(),
                        sites.site_vas.len(),
                        sites.site_vas,
                        sites.callee_va,
                        match cfg.stub {
                            horizon::StubSet::Full => "full",
                            horizon::StubSet::Lean | horizon::StubSet::Verify => "lean",
                        }
                    );
                }
            }
            admit::ReaderInstall::Unverified(e) => rlog!(
                "horizon reader {} refused (not verified: {e}); none of its sites {:x?} patched",
                x.name(),
                sites.site_vas
            ),
            admit::ReaderInstall::Failed(e) => rlog!(
                "horizon reader {} refused (install failed at {:#x}: {:?}; rolled back {}); none of its sites patched",
                x.name(),
                e.site,
                e.error,
                e.rolled_back
            ),
        }
    }
    // §36.25: the group speed sampler, after the readers.
    let mut sampler = false;
    if cfg.group_speed {
        let s = admit::install_group_sampler(
            &REGISTRY,
            &mut x86::LivePatcher,
            &r,
            cfg.readers,
            installed,
            stubs,
        );
        match s {
            admit::SamplerInstall::WithAll => {
                sampler = true;
                rlog!(
                    "horizon group speed sampler: on at the links site 0x735ecc with all (sample first, from the values as the game left them, then the rewrite); the boxes site 0x735e29 is not sampled"
                );
            }
            admit::SamplerInstall::SampleOnly => {
                sampler = true;
                rlog!(
                    "horizon group speed sampler: on at the links site 0x735ecc alone, sample-only (-> {:#x}; the horizon is never written there; the boxes site 0x735e29 stays vanilla)",
                    r.sites.readers[Reader::All as usize].callee_va
                );
            }
            admit::SamplerInstall::AllRefused => rlog!(
                "horizon group speed sampler refused (reader all was requested and did not install; its links site is not patched)"
            ),
            admit::SamplerInstall::Unverified(e) => rlog!(
                "horizon group speed sampler refused (not verified: {e}); the links site 0x735ecc not patched; the other readers stay"
            ),
            admit::SamplerInstall::Failed(e) => rlog!(
                "horizon group speed sampler refused (install failed at {:#x}: {:?}); nothing of it patched; the other readers stay",
                e.site,
                e.error
            ),
        }
    }
    if installed == 0 && !sampler {
        rlog!(
            "horizon: no reader installed (requested {}); the game stays vanilla",
            ReaderList(cfg.readers)
        );
        return;
    }
    horizon::GROUP_CELLS_LIVE.reset();
    horizon::GROUP_STATS.reset();
    horizon::GROUP_STATS_OFF.reset();
    horizon::links::LINK_TABLE.reset();
    horizon::TRIP_WINDOW.invalidate();
    horizon::swap::CELLS_SWAP.reset();
    horizon::swap::STATS_SWAP.reset();
    horizon::swap::SITES.store(
        if installed & Reader::All.bit() != 0 {
            horizon::swap::sites_word(all_stubs)
        } else {
            0
        },
        Ordering::Release,
    );
    horizon::STATE.set_mode(horizon::Mode {
        groups: cfg.groups,
        sample: sampler,
        // The links body writes only for an installed `all`.
        links_sample_only: installed & Reader::All.bit() == 0,
    });
    horizon::scope().arm(&cfg.settings());
    horizon::INSTALLED.store(installed, Ordering::Release);
    horizon::SAMPLER.store(u32::from(sampler), Ordering::Release);
    if cfg.groups {
        rlog!(
            "horizon groups: on; {}; a reader applies to a car only if the car's group has the reader's bit (other cars keep their horizon, counted as not in group, decided before the find); the formula self-test covers only the cars a reader applies to",
            horizon::GROUP_RULE
        );
    }
    rlog!(
        "horizon: readers {} installed (requested {}; stopline = link site 0x73602b only, stopline_box = box site 0x735f61 only on request); {}; swap stubs {} ({}); H' = the game's horizon recomputed in its order with h_r (stop-line readers: max(h_r, m*h)), written only if the same recompute with h is bit-equal to the stored [A+0x164]; all = after 0x72e2c0, curve / stopline = swapped around the call and restored; active only inside the cartraffic DtUpdate, on the main thread, for ecx = cartraffic; UNVERIFIED: {}",
        ReaderList(installed),
        ReaderList(cfg.readers),
        cfg.settings(),
        cfg.stub.name(),
        match cfg.stub {
            horizon::StubSet::Lean =>
                "§36.26: keep only ebx/esi/edi/ebp and the stack, no x87 check, no still-there tripwire; the register-liveness facts of the three swap sites [V]; all = §36.28 the h swap stubs (the game stores H(h_r) itself; no self-test per car) except the links site with the sampler",
            horizon::StubSet::Full =>
                "§36.23: every register, EFLAGS and xmm0..7 kept, x87 checks, the stop-line still-there tripwire; all = the stage-1 Rust body after the call",
            horizon::StubSet::Verify =>
                "§36.28 verify: the h swap stubs of all, then a bit-exact check of every stored horizon against the recompute with the swapped step (counted per site; a mismatch changes nothing)",
        },
        if UNVERIFIED.is_empty() {
            "none".to_string()
        } else {
            UNVERIFIED.join("; ")
        }
    );
}

#[cfg(not(target_arch = "x86"))]
fn install_horizon(_resolved: &ResolvedProfile, _target: Target<profiles::ResolvedHorizon>) {
    // The game is 32-bit; other architectures never hook.
}

/// §36.23: the installed settings and readers, if any stub is in.
fn horizon_installed() -> Option<(crate::horizon::Settings, u32)> {
    let m = crate::horizon::INSTALLED.load(Ordering::Acquire);
    (m != 0).then(|| (crate::horizon::STATE.settings(), m))
}

/// The log prefix of a reader (`horizon`, `horizon curve`, …).
fn horizon_label(r: crate::horizon::Reader) -> &'static str {
    use crate::horizon::Reader;
    match r {
        Reader::All => "horizon",
        Reader::Curve => "horizon curve",
        Reader::Stopline => "horizon stopline",
        Reader::StoplineBox => "horizon stopline_box",
    }
}

/// §36.25: the group sampler's totals with the stage-1 links calls and
/// x87 changes, if the sampler is in; §36.27: `(ON, OFF)` (OFF all zero
/// without alternation; the links calls, x87 and refreshes are whole-run
/// cells and go with ON).
fn horizon_group_snapshot() -> Option<(crate::horizon::GroupSnapshot, crate::horizon::GroupSnapshot)>
{
    use crate::horizon::{GROUP_STATS, GROUP_STATS_OFF, HorizonCell, Reader, SAMPLER, stats};
    if SAMPLER.load(Ordering::Acquire) == 0 {
        return None;
    }
    let mut s = GROUP_STATS.snapshot();
    let a = stats(Reader::All).snapshot();
    s.links_calls = a.n(HorizonCell::Calls1);
    s.x87 = a.n(HorizonCell::X87);
    s.refreshes = a.n(HorizonCell::Refresh);
    Some((s, GROUP_STATS_OFF.snapshot()))
}

/// When a group line is logged.
enum GroupWhen<'a> {
    /// The hourly line.
    Hour(u32, u32),
    /// Kill switch / drain.
    Run(&'a str),
}

impl core::fmt::Display for GroupWhen<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Hour(a, b) => write!(f, "hour (game min {a} -> {b})"),
            Self::Run(w) => write!(f, "({w})"),
        }
    }
}

/// §36.25: the summary line and one line per group; §36.27 with
/// alternation: the summary of both phases with the frames of each, and
/// per group one `b=on` and one `b=off` line.
fn log_horizon_groups(
    when: &GroupWhen<'_>,
    s: &crate::horizon::GroupSnapshot,
    off: &crate::horizon::GroupSnapshot,
) {
    use crate::horizon::{GROUPS, GroupLine, GroupLineAlt, GroupSummary, GroupSummaryAlt, STATE};
    if crate::alt_block::ALT.configured() {
        rlog!(
            "horizon groups {when}: {}",
            GroupSummaryAlt {
                on: s,
                off,
                mode: STATE.mode()
            }
        );
        for g in 0..GROUPS {
            rlog!("horizon groups {when}: {}", GroupLineAlt { g, on: true, s });
            rlog!(
                "horizon groups {when}: {}",
                GroupLineAlt {
                    g,
                    on: false,
                    s: off
                }
            );
        }
        return;
    }
    rlog!(
        "horizon groups {when}: {}",
        GroupSummary {
            s,
            mode: STATE.mode()
        }
    );
    for g in 0..GROUPS {
        rlog!("horizon groups {when}: {}", GroupLine { g, s });
    }
}

/// §36.27 links: the summary line and one line per link direction with a
/// sample (kill switch, drain; never hourly). One open of the log file for
/// all of them and no allocation per line (each line is a stack buffer);
/// nothing without the sampler.
fn log_horizon_links(when: &str) {
    use std::io::Write as _;

    use crate::horizon::links::LINK_TABLE;
    if crate::horizon::SAMPLER.load(Ordering::Acquire) == 0 {
        return;
    }
    let path = std::env::temp_dir().join("sc13-sim-runtime.log");
    let Ok(mut f) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
    else {
        return;
    };
    let mut put = |body: &dyn fmt::Display| {
        let mut line = StackLine::new();
        let _ = write!(
            line,
            "{} [sc13 sim-runtime] horizon links ({when}): {body}",
            now_ms()
        );
        line.finish_newline();
        let _ = f.write_all(line.as_bytes());
    };
    put(&LINK_TABLE.summary());
    for r in LINK_TABLE.rows() {
        put(&r);
    }
}

/// §36.28: `all`'s stage-1 line is printed only when a site of `all` has
/// the stage-1 stub (full, or the links site with the sampler); the h swap
/// sites have their own `horizon swap` line.
fn horizon_stage1_line(r: crate::horizon::Reader) -> bool {
    use crate::horizon::swap::{SITE_BOXES, SITE_LINKS, SITES};
    r != crate::horizon::Reader::All
        || SITES.load(Ordering::Acquire) & (SITE_BOXES | SITE_LINKS) != SITE_BOXES | SITE_LINKS
}

/// §36.28: the `horizon swap` line (whole run), if a swap site is in.
fn log_horizon_swap_stats(when: &str, cfg: crate::horizon::Settings) {
    use crate::horizon::swap::{SITES, STATS_SWAP, SwapReport};
    let sites = SITES.load(Ordering::Acquire);
    if sites == 0 {
        return;
    }
    rlog!(
        "horizon swap ({when}): {}",
        SwapReport {
            s: &STATS_SWAP.snapshot(),
            rule: cfg.rule,
            sites
        }
    );
}

/// §36.28: the `horizon swap hour` line (deltas), if a swap site is in.
fn log_horizon_swap_hour(st: &mut EngineState, from: u32, to: u32, cfg: crate::horizon::Settings) {
    use crate::horizon::swap::{SITES, STATS_SWAP, SwapReport};
    let sites = SITES.load(Ordering::Acquire);
    if sites == 0 {
        return;
    }
    let now = STATS_SWAP.snapshot();
    let d = now.delta(&st.horizon_swap_base);
    st.horizon_swap_base = now;
    rlog!(
        "horizon swap hour (game min {from} -> {to}): {}",
        SwapReport {
            s: &d,
            rule: cfg.rule,
            sites
        }
    );
}

/// §36.23: one line per installed reader over the whole run (kill switch,
/// drain); §36.25: then the group lines; §36.28: the swap line.
fn log_horizon_stats(when: &str) {
    use crate::horizon::{AltKept, HorizonReport, Reader, stats};
    if let Some((s, off)) = horizon_group_snapshot() {
        log_horizon_groups(&GroupWhen::Run(when), &s, &off);
    }
    if let Some((cfg, m)) = horizon_installed() {
        let alt = crate::alt_block::ALT.configured();
        log_horizon_swap_stats(when, cfg);
        for r in Reader::ALL {
            if m & r.bit() != 0 && horizon_stage1_line(r) {
                let s = stats(r).snapshot();
                rlog!(
                    "{} ({when}): {}{}",
                    horizon_label(r),
                    HorizonReport {
                        reader: r,
                        s: &s,
                        cfg
                    },
                    AltKept { on: alt, s: &s }
                );
            }
        }
    }
    log_horizon_links(when);
}

/// §36.23: one line per installed reader for one game hour (deltas and the
/// hour's largest reduction), after the `car_step hour` line; §36.25: then
/// the group lines (deltas).
fn log_horizon_hour(st: &mut EngineState, from: u32, to: u32) {
    use crate::horizon::{AltKept, HorizonReport, Reader, stats};
    if let Some((now, now_off)) = horizon_group_snapshot() {
        let d = now.delta(&st.horizon_group_base);
        let d_off = now_off.delta(&st.horizon_group_base_off);
        st.horizon_group_base = now;
        st.horizon_group_base_off = now_off;
        log_horizon_groups(&GroupWhen::Hour(from, to), &d, &d_off);
    }
    let Some((cfg, m)) = horizon_installed() else {
        return;
    };
    let alt = crate::alt_block::ALT.configured();
    log_horizon_swap_hour(st, from, to, cfg);
    for r in Reader::ALL {
        if m & r.bit() == 0 {
            continue;
        }
        let now = stats(r).snapshot();
        if !horizon_stage1_line(r) {
            st.horizon_base[r as usize] = now;
            let _ = stats(r).take_hour_max();
            continue;
        }
        let mut d = now.delta(&st.horizon_base[r as usize]);
        st.horizon_base[r as usize] = now;
        d.max_bits = stats(r).take_hour_max();
        rlog!(
            "{} hour (game min {from} -> {to}): {}{}",
            horizon_label(r),
            HorizonReport {
                reader: r,
                s: &d,
                cfg
            },
            AltKept { on: alt, s: &d }
        );
    }
}

/// §36.23: forgets the identity, the totals and the installed readers
/// (after the sites are restored).
fn reset_horizon() {
    crate::horizon::scope().disarm();
    crate::horizon::IDENT.unbind();
    for r in crate::horizon::Reader::ALL {
        crate::horizon::stats(r).reset();
        crate::horizon::cells(r).reset();
    }
    crate::horizon::INSTALLED.store(0, Ordering::Release);
    crate::horizon::GROUP_STATS.reset();
    crate::horizon::GROUP_STATS_OFF.reset();
    crate::horizon::links::LINK_TABLE.reset();
    crate::horizon::GROUP_CELLS_LIVE.reset();
    crate::horizon::SAMPLER.store(0, Ordering::Release);
    crate::horizon::STATE.set_mode(crate::horizon::Mode::default());
    crate::horizon::TRIP_WINDOW.invalidate();
    crate::horizon::STATE.invalidate_ref();
    crate::horizon::swap::CELLS_SWAP.reset();
    crate::horizon::swap::STATS_SWAP.reset();
    crate::horizon::swap::SITES.store(0, Ordering::Release);
}

/// The session's §36.27 alternation settings.
fn alt_requested() -> crate::alt_block::AltConfig {
    ENGINE
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .as_ref()
        .map(|st| st.session.config().alt)
        .unwrap_or_default()
}

/// §36.27: binds the phase rule and the game clock (after every hook is
/// in: no patch of its own) and states in one line what alternates and
/// what does not.
fn install_alt_block(resolved: &ResolvedProfile) {
    use crate::alt_block::ALT;
    use crate::hooks::HookId;
    let cfg = alt_requested();
    let Some(block) = cfg.block else {
        return;
    };
    let Some(clock) = GameClock::from_profile(resolved.profile) else {
        rlog!(
            "alt_block refused (this profile has no game-minute clock); nothing alternates, every frame runs as without {}",
            crate::alt_block::ALT_BLOCK_MIN_ENV
        );
        return;
    };
    let (session_car, fast, leader, crossing, frame_cap, vsplit, horizon) = {
        let g = ENGINE.lock().unwrap_or_else(PoisonError::into_inner);
        match g.as_ref().map(|st| *st.session.config()) {
            Some(c) => (
                c.car_step,
                c.fast,
                c.leader,
                c.crossing.requested,
                c.frame_cap.fps,
                c.vehicle_split.k,
                c.horizon,
            ),
            None => return,
        }
    };
    let mut alternates: Vec<String> = Vec::new();
    let mut fixed: Vec<String> = Vec::new();
    let car_in = REGISTRY.is_installed(HookId::VehicleCarStep);
    match CAR_STEP.mode() {
        Some(m) if car_in && (m.splits() || CAR_STEP.extra() > 0) => alternates.push(format!(
            "car step ({session_car}: OFF = the plain original once with the game's dt, pass reason alt_off; the hourly window, the timing and every counter keep running)"
        )),
        Some(_) if car_in => {
            fixed.push(format!("car step hook ({session_car}: timing only, no change)"));
        }
        _ if session_car.requested() => {
            fixed.push(format!("car step ({session_car}: not installed)"));
        }
        _ => {}
    }
    let readers = crate::horizon::INSTALLED.load(Ordering::Acquire);
    if readers != 0 {
        alternates.push(format!(
            "horizon readers {} ({} stubs; OFF = every car keeps the game's horizon, counted as alt off, decided first)",
            crate::horizon::ReaderList(readers),
            horizon.stub.name()
        ));
    } else if horizon.requested {
        fixed.push("horizon readers (none installed)".to_string());
    }
    if crate::horizon::SAMPLER.load(Ordering::Acquire) != 0 {
        fixed.push(
            "the group speed sampler (runs in both phases; group totals and the per-link table kept per phase)"
                .to_string(),
        );
    }
    let on_off = |b: bool| if b { "on" } else { "off" };
    fixed.push(format!(
        "fast_step memos (exact) {}",
        on_off(fast.requested())
    ));
    if crate::leader_credit::INSTALLED.load(Ordering::Acquire) != 0
        && crate::leader_credit::STATE.settings().c > 0.0
        && !leader.alt
    {
        // §36.30: SC13_LEADER_CREDIT_ALT=0.
        fixed.push(format!(
            "leader credit ({leader}; SC13_LEADER_CREDIT_ALT=0: NOT alternated, applied in both phases; its per-phase counters follow the frame's phase, alt off stays 0)"
        ));
    } else if crate::leader_credit::INSTALLED.load(Ordering::Acquire) != 0
        && crate::leader_credit::STATE.settings().c > 0.0
    {
        alternates.push(format!(
            "leader credit ({leader}; OFF = the original's gap untouched, as probe, counted as alt off; only the gap classes and leader calls counted, nothing of the agents read, so OFF evaluated = a leader, gap > 0, valid h, without the field checks; compare rates per leader)"
        ));
    } else if leader.requested {
        fixed.push(format!("leader credit ({leader}; probe or not installed)"));
    } else {
        fixed.push("leader credit off".to_string());
    }
    fixed.push(format!("crossing counter {}", on_off(crossing)));
    if let Some(m) = crate::head_release::installed() {
        // §36.37: only when installed (the line is unchanged otherwise).
        fixed.push(format!("head release {} (in both phases)", m.name()));
    }
    if crate::lookahead::installed() {
        // §36.46 C: only when installed (the line is unchanged otherwise).
        fixed.push("lookahead probe (count only, in both phases)".to_string());
    }
    if crate::delay_count::installed() {
        // §36.41: only when installed (the line is unchanged otherwise).
        fixed.push("delay count (count only, in both phases)".to_string());
    }
    if let Some(m) = crate::late_admission::installed() {
        // §36.43: only when installed (the line is unchanged otherwise).
        fixed.push(format!("late admission {} (in both phases)", m.name()));
    }
    if crate::micro_step::installed() {
        // §36.42: only when installed (the line is unchanged otherwise).
        fixed.push(format!("micro step {} (in both phases)", micro_requested()));
    }
    fixed.push(format!("frame cap {}", on_off(frame_cap.is_some())));
    fixed.push(format!("vehicle update split {}", on_off(vsplit.is_some())));
    fixed.push("the horizon group gate, the preset's own writers, everything else".to_string());
    ALT.bind(block, cfg.phase, &clock);
    rlog!(
        "alt_block: {}; m = the game minute sim+0x17a0 (the hourly lines' game min), read once per cartraffic frame in the slot-8 hook before the original; unreadable -> off (counted); every hook body of the frame reads that one phase; alternates: {}; not alternated: {}",
        cfg,
        if alternates.is_empty() {
            "nothing (an A/A check: the phases are only labelled)".to_string()
        } else {
            alternates.join("; ")
        },
        fixed.join(", ")
    );
}

/// §36.27: the `car_step alt` line of one game hour (after the `car_step
/// hour` line).
fn log_alt_hour(st: &mut EngineState, from: u32, to: u32) {
    use crate::alt_block::{ALT, AltLine};
    if !ALT.configured() {
        return;
    }
    let now = ALT.snapshot();
    let d = now.since(&st.alt_base);
    st.alt_base = now;
    let (block, phase) = ALT.rule();
    rlog!(
        "car_step alt hour (game min {from} -> {to}): {}",
        AltLine {
            block,
            phase,
            s: &d
        }
    );
}

/// §36.27: the whole-run `car_step alt` line (kill switch, drain).
fn log_alt_stats(when: &str) {
    use crate::alt_block::{ALT, AltLine};
    if !ALT.configured() {
        return;
    }
    let (block, phase) = ALT.rule();
    rlog!(
        "car_step alt ({when}): {}",
        AltLine {
            block,
            phase,
            s: &ALT.snapshot()
        }
    );
}

/// `true` if the session asked for the §36.23 crossing counter.
fn crossing_requested() -> bool {
    ENGINE
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .as_ref()
        .is_some_and(|st| st.session.config().crossing.requested)
}

/// `true` if the session asked for the §36.34 crossing headway.
#[cfg(target_arch = "x86")]
fn crossing_headway_requested() -> bool {
    ENGINE
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .as_ref()
        .is_some_and(|st| st.session.config().crossing.headway)
}

/// §36.23: redirects the verified crossing call `0x73478f` to the stub
/// (`ORIG` published before the site goes live and never cleared), then
/// arms. Logs one line either way.
#[cfg(target_arch = "x86")]
fn install_crossing(resolved: &ResolvedProfile, target: Target<profiles::ResolvedCrossing>) {
    use crate::crossing::{self, live};
    if !crossing_requested() {
        return;
    }
    let refuse = |why: &str| {
        rlog!("crossing count refused ({why}); 0x73478f stays the original call to 0x71f7f0");
    };
    match target {
        None => refuse("not resolved"),
        Some(Err(e)) => refuse(&format!("not verified: {e}")),
        Some(Ok(r)) => {
            crossing::scope().disarm();
            live::bind_kill(KILL.reason_cell());
            crossing::IDENT.bind(resolved.profile.car_handler_id);
            live::ORIG.store(r.site.callee_va, Ordering::Release);
            // §36.34: the headway stub only with its clock (slot 37 ours).
            let headway = crossing_headway_requested();
            let clock =
                REGISTRY.is_installed(crate::hooks::HookId::VehicleCarStep) && CAR_STEP.is_armed();
            let hw = headway && clock;
            let stub = live::stub_for(hw);
            match admit::install_crossing(&REGISTRY, &mut x86::LivePatcher, &r, stub) {
                Err(e) => {
                    refuse(&format!("install failed: {e:?}"));
                    if headway {
                        rlog!("crossing headway refused (the crossing counter is not installed)");
                    }
                }
                Ok(()) => {
                    if hw {
                        crossing::headway::live().bind();
                    }
                    crossing::scope().arm();
                    crossing::INSTALLED.store(1, Ordering::Release);
                    rlog!(
                        "crossing count: {:#x} -> {stub:#x} (original {:#x}, 4 stack args, result in al); active only inside the cartraffic DtUpdate, on the main thread, for ecx = cartraffic; the agent = esi at entry, used only if [esi+0x1d2] equals the lane argument; run = (flag bit 4 or bit 0) and v > 0.5",
                        r.site.site_va,
                        r.site.callee_va
                    );
                    if hw {
                        rlog!("{}", crossing::headway::InstallLine);
                    } else if headway {
                        rlog!(
                            "crossing headway refused (the slot-37 car step hook is not installed: no game clock); the crossing counter runs without it"
                        );
                    }
                }
            }
        }
    }
}

#[cfg(not(target_arch = "x86"))]
fn install_crossing(_resolved: &ResolvedProfile, _target: Target<profiles::ResolvedCrossing>) {
    // The game is 32-bit; other architectures never hook.
}

/// `true` if the session asked for the §36.46 C look-ahead probe.
fn lookahead_requested() -> bool {
    ENGINE
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .as_ref()
        .is_some_and(|st| st.session.config().lookahead.requested)
}

/// §36.46 C: redirects the verified look-ahead call `0x735547` to the stub
/// (`ORIG` published before the site goes live and never cleared), then
/// arms. Logs one line either way.
#[cfg(target_arch = "x86")]
fn install_lookahead(resolved: &ResolvedProfile, target: Target<profiles::ResolvedLookahead>) {
    use crate::lookahead::{self as la, live};
    if !lookahead_requested() {
        return;
    }
    let refuse = |why: &str| {
        rlog!("lookahead probe refused ({why}); 0x735547 stays the original call to 0x730fb0");
    };
    match target {
        None => refuse("not resolved"),
        Some(Err(e)) => refuse(&format!("not verified: {e}")),
        Some(Ok(r)) => {
            la::scope().disarm();
            live::bind_kill(KILL.reason_cell());
            la::IDENT.bind(resolved.profile.car_handler_id);
            live::ORIG.store(r.site.callee_va, Ordering::Release);
            let stub = live::stub();
            match admit::install_lookahead(&REGISTRY, &mut x86::LivePatcher, &r, stub) {
                Err(e) => refuse(&format!("install failed: {e:?}")),
                Ok(()) => {
                    la::scope().arm();
                    la::INSTALLED.store(1, Ordering::Release);
                    rlog!(
                        "lookahead probe: {:#x} -> {stub:#x} (original {:#x}, 6 stack args, ret {:#x}, result in st0); {}",
                        r.site.site_va,
                        r.site.callee_va,
                        r.site.stack_bytes,
                        la::InstallLine
                    );
                }
            }
        }
    }
}

#[cfg(not(target_arch = "x86"))]
fn install_lookahead(_resolved: &ResolvedProfile, _target: Target<profiles::ResolvedLookahead>) {
    // The game is 32-bit; other architectures never hook.
}

/// §36.46 C: the look-ahead lines of `s` (no session lookup: reached with
/// the `ENGINE` guard held).
fn log_lookahead_lines(s: &crate::lookahead::LookSnapshot, hour: Option<(u32, u32)>, when: &str) {
    use crate::lookahead::{KIND_BOX, KIND_LINK, KindLine, MainLine};
    let lines: [(&str, &dyn fmt::Display); 3] = [
        ("", &MainLine(s)),
        (" link", &KindLine(s, KIND_LINK)),
        (" box", &KindLine(s, KIND_BOX)),
    ];
    for (name, body) in lines {
        match hour {
            Some((from, to)) => rlog!("lookahead{name} hour (game min {from} -> {to}): {body}"),
            None => rlog!("lookahead{name} ({when}): whole run; {body}"),
        }
    }
}

/// §36.46 C: the look-ahead lines over the whole run (kill switch, drain).
fn log_lookahead_stats(when: &str) {
    if !crate::lookahead::installed() {
        return;
    }
    log_lookahead_lines(&crate::lookahead::STATS.snapshot(), None, when);
}

/// §36.46 C: the look-ahead lines of one game hour.
fn log_lookahead_hour(st: &mut EngineState, from: u32, to: u32) {
    if !crate::lookahead::installed() {
        return;
    }
    let now = crate::lookahead::STATS.snapshot();
    let d = now.delta(&st.look_base);
    st.look_base = now;
    log_lookahead_lines(&d, Some((from, to)), "");
}

/// §36.46 C: forgets the identity, totals and installed flag.
fn reset_lookahead() {
    crate::lookahead::scope().disarm();
    crate::lookahead::IDENT.unbind();
    crate::lookahead::STATS.reset();
    crate::lookahead::CELLS_LIVE.reset();
    crate::lookahead::INSTALLED.store(0, Ordering::Release);
}

/// §36.23: the crossing line over the whole run (kill switch, drain);
/// §36.34: then the headway line (only while the headway is bound).
fn log_crossing_stats(when: &str) {
    use crate::crossing::{CrossingReport, INSTALLED, STATS};
    if INSTALLED.load(Ordering::Acquire) == 0 {
        return;
    }
    let s = STATS.snapshot();
    rlog!(
        "crossing ({when}): {}{}",
        CrossingReport(&s),
        crate::crossing::CrossingAlt {
            on: crate::alt_block::ALT.configured(),
            s: &s
        }
    );
    // §36.45: by the binding bits, and by the micro step's category.
    rlog!(
        "crossing classes ({when}): whole run; {}",
        crate::crossing::ClassReport(&s)
    );
    if crate::micro_step::installed() {
        rlog!(
            "crossing micro ({when}): whole run; {}",
            crate::crossing::MicroReport(&s)
        );
        rlog!(
            "crossing micro classes ({when}): whole run; {}",
            crate::crossing::MicroClassReport(&s)
        );
    }
    if crate::crossing::headway::on() {
        let h = crate::crossing::headway::STATS.snapshot();
        rlog!(
            "crossing headway ({when}): whole run; {}",
            crate::crossing::headway::HeadwayLine(&h)
        );
        // §36.41 item 5: the wide window and the stood split.
        rlog!(
            "crossing headway wide ({when}): whole run; {}",
            crate::crossing::headway::WideLine(&h)
        );
        rlog!(
            "crossing headway frame ({when}): whole run; {}",
            crate::crossing::headway::FrameLine(&h)
        );
        // §36.51: the approach's headway and the keyed ones by lane.
        rlog!(
            "crossing headway approach ({when}): whole run; {}",
            crate::crossing::headway::ApproachLine(&h)
        );
        rlog!(
            "crossing headway stood ({when}): whole run; {}",
            crate::crossing::headway::StoodLine(&h)
        );
    }
}

/// §36.23: the crossing line of one game hour.
fn log_crossing_hour(st: &mut EngineState, from: u32, to: u32) {
    use crate::crossing::{CrossingReport, INSTALLED, STATS};
    if INSTALLED.load(Ordering::Acquire) == 0 {
        return;
    }
    let now = STATS.snapshot();
    let mut d = now.delta(&st.crossing_base);
    st.crossing_base = now;
    d.max_bits = STATS.take_hour_max();
    rlog!(
        "crossing hour (game min {from} -> {to}): {}{}",
        CrossingReport(&d),
        crate::crossing::CrossingAlt {
            on: crate::alt_block::ALT.configured(),
            s: &d
        }
    );
    // §36.45: by the binding bits, and by the micro step's category.
    rlog!(
        "crossing classes hour (game min {from} -> {to}): {}",
        crate::crossing::ClassReport(&d)
    );
    if crate::micro_step::installed() {
        rlog!(
            "crossing micro hour (game min {from} -> {to}): {}",
            crate::crossing::MicroReport(&d)
        );
        rlog!(
            "crossing micro classes hour (game min {from} -> {to}): {}",
            crate::crossing::MicroClassReport(&d)
        );
    }
    // §36.34: only while the headway is bound.
    if crate::crossing::headway::on() {
        let now = crate::crossing::headway::STATS.snapshot();
        let d = now.since(&st.headway_base);
        st.headway_base = now;
        rlog!(
            "crossing headway hour (game min {from} -> {to}): {}",
            crate::crossing::headway::HeadwayLine(&d)
        );
        rlog!(
            "crossing headway wide hour (game min {from} -> {to}): {}",
            crate::crossing::headway::WideLine(&d)
        );
        rlog!(
            "crossing headway frame hour (game min {from} -> {to}): {}",
            crate::crossing::headway::FrameLine(&d)
        );
        rlog!(
            "crossing headway approach hour (game min {from} -> {to}): {}",
            crate::crossing::headway::ApproachLine(&d)
        );
        rlog!(
            "crossing headway stood hour (game min {from} -> {to}): {}",
            crate::crossing::headway::StoodLine(&d)
        );
    }
}

/// §36.23: forgets the crossing identity, totals and installed flag;
/// §36.34: unbinds the headway and clears its table, clock, cells and
/// totals.
fn reset_crossing() {
    crate::crossing::scope().disarm();
    crate::crossing::IDENT.unbind();
    crate::crossing::STATS.reset();
    crate::crossing::CELLS_LIVE.reset();
    crate::crossing::INSTALLED.store(0, Ordering::Release);
    crate::crossing::headway::live().unbind();
    crate::crossing::headway::STATS.reset();
}

/// The session's §36.37 head-release setting.
fn head_release_requested() -> crate::head_release::HeadReleaseConfig {
    ENGINE
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .as_ref()
        .map(|st| st.session.config().head_release)
        .unwrap_or_default()
}

/// §36.37: redirects the three verified stop-line walk calls to the
/// stubs, all-or-nothing (the callees published in `ORIG_*` before the
/// sites go live and never cleared), then arms. Logs one line either way.
#[cfg(target_arch = "x86")]
fn install_head_release(resolved: &ResolvedProfile, target: Target<profiles::ResolvedHeadRelease>) {
    use crate::head_release::{self, HeadMode, live};
    let cfg = head_release_requested();
    // §36.52: the micro step's `redline` shares the stop-query stub; alone
    // it installs that site in the watch mode.
    let red = redline_requested();
    if !cfg.requested() && !red {
        return;
    }
    let refuse = |why: &str| {
        if cfg.requested() {
            rlog!(
                "head_release refused ({why}); 0x730176 / 0x73018b / 0x7301ae stay the original calls to 0x6c74a0 / 0x6c72e0 / 0x72f9c0"
            );
        }
        if red {
            rlog!(
                "micro_step redline refused (the stop query site 0x730176: {why}); the micro step refuses too"
            );
        }
    };
    match target {
        None => refuse("not resolved"),
        Some(Err(e)) => refuse(&format!("not verified: {e}")),
        Some(Ok(r)) => {
            head_release::scope().disarm();
            live::bind_kill(KILL.reason_cell());
            head_release::IDENT.bind(resolved.profile.car_handler_id);
            live::ORIG_STOP.store(r.sites.stop.callee_va, Ordering::Release);
            live::ORIG_CTYPE.store(r.sites.ctype.callee_va, Ordering::Release);
            live::ORIG_TURN.store(r.sites.turn.callee_va, Ordering::Release);
            let stubs = live::stubs();
            let installed = if cfg.requested() {
                admit::install_head_release(&REGISTRY, &mut x86::LivePatcher, &r, stubs)
            } else {
                admit::install_head_release_watch(&REGISTRY, &mut x86::LivePatcher, &r, stubs)
            };
            match installed {
                Err(e) => refuse(&format!(
                    "install failed at {:#x}: {:?}, {} rolled back",
                    e.site, e.error, e.rolled_back
                )),
                Ok(()) if !cfg.requested() => {
                    head_release::STATE.red.store(1, Ordering::Release);
                    head_release::scope().arm(HeadMode::Watch);
                    crate::micro_step::redline::SITE.store(1, Ordering::Release);
                    rlog!(
                        "micro_step redline site: {:#x} -> {:#x} (stop query {:#x}, ret 8, al returned untouched; head_release watch mode: 0x73018b / 0x7301ae stay the original calls, nothing released); active only inside the cartraffic DtUpdate, on the main thread, for ecx = the cartraffic geometry [veh+0xdc]; a stop answer (al != 0) at leg 0 ([esp+0x28] - 1 == 0) marks the agent ebp with the sub-step serial of 0x7360b7; callee first bytes checked {} of 3",
                        r.sites.stop.site_va,
                        stubs[0],
                        r.sites.stop.callee_va,
                        r.prologues_checked
                    );
                }
                Ok(()) => {
                    head_release::STATE
                        .red
                        .store(u32::from(red), Ordering::Release);
                    head_release::scope().arm(cfg.mode);
                    head_release::INSTALLED.store(cfg.mode as u32, Ordering::Release);
                    if red {
                        crate::micro_step::redline::SITE.store(1, Ordering::Release);
                        rlog!(
                            "micro_step redline site: {:#x} -> {:#x}, shared with head_release {}: the same stub also marks a stop answer (al != 0) at leg 0 with the sub-step serial of 0x7360b7",
                            r.sites.stop.site_va,
                            stubs[0],
                            cfg.mode.name()
                        );
                    }
                    rlog!(
                        "head_release: {}; {:#x} -> {:#x} (stop query {:#x}, ret 8, al), {:#x} -> {:#x} (control type {:#x}, ret 8, eax), {:#x} -> {:#x} (turn / merge test {:#x}, ret 0x14, al); callee first bytes checked {} of 3 (none recorded yet); active only inside the cartraffic DtUpdate, on the main thread, for ecx = the cartraffic geometry [veh+0xdc] (stop query, control type) or the cartraffic object (turn test); a standing car (v == 0) at leg 0 without bit 9: bit 7 -> bit 9, bit 8 cleared; the only write is [A+0x40]; follow-up of each release after its piece (or at the frame end)",
                        cfg,
                        r.sites.stop.site_va,
                        stubs[0],
                        r.sites.stop.callee_va,
                        r.sites.ctype.site_va,
                        stubs[1],
                        r.sites.ctype.callee_va,
                        r.sites.turn.site_va,
                        stubs[2],
                        r.sites.turn.callee_va,
                        r.prologues_checked
                    );
                }
            }
        }
    }
}

#[cfg(not(target_arch = "x86"))]
fn install_head_release(
    _resolved: &ResolvedProfile,
    _target: Target<profiles::ResolvedHeadRelease>,
) {
    // The game is 32-bit; other architectures never hook.
}

/// §36.37: the head-release line over the whole run (kill switch, drain).
fn log_head_release_stats(when: &str) {
    use crate::head_release::{HeadReport, STATS, installed};
    let Some(mode) = installed() else {
        return;
    };
    rlog!(
        "head_release ({when}): {}",
        HeadReport {
            s: &STATS.snapshot(),
            mode
        }
    );
}

/// §36.37: the head-release line of one game hour.
fn log_head_release_hour(st: &mut EngineState, from: u32, to: u32) {
    use crate::head_release::{HeadReport, STATS, installed};
    let Some(mode) = installed() else {
        return;
    };
    let now = STATS.snapshot();
    let d = now.delta(&st.head_base);
    st.head_base = now;
    rlog!(
        "head_release hour (game min {from} -> {to}): {}",
        HeadReport { s: &d, mode }
    );
}

/// §36.37: forgets the head-release identity, record, ring, totals and
/// installed mode.
fn reset_head_release() {
    crate::head_release::scope().disarm();
    crate::head_release::STATE.red.store(0, Ordering::Release);
    crate::micro_step::redline::SITE.store(0, Ordering::Release);
    crate::head_release::IDENT.unbind();
    crate::head_release::STATS.reset();
    crate::head_release::CELLS_LIVE.reset();
    crate::head_release::INSTALLED.store(0, Ordering::Release);
}

/// §36.52: the session asked for the micro step with the rule `redline`.
/// Locks `ENGINE` (through [`micro_requested`]): the install path only.
fn redline_requested() -> bool {
    let mc = micro_requested();
    mc.requested() && mc.rules & crate::micro_step::RULE_REDLINE != 0
}

/// §36.56: the session asked for the micro step with the rule `unblock`.
/// Locks `ENGINE` (through [`micro_requested`]): the install path only.
fn unblock_requested() -> bool {
    let mc = micro_requested();
    mc.requested() && mc.rules & crate::micro_step::RULE_UNBLOCK != 0
}

/// `true` if the session asked for the §36.41 delay count.
fn delay_requested() -> bool {
    ENGINE
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .as_ref()
        .is_some_and(|st| st.session.config().delay.requested)
}

/// The session's §36.42 micro-step setting. Locks `ENGINE`: the install
/// path only, never from a logger or anything else reached with the guard
/// held.
fn micro_requested() -> crate::micro_step::MicroConfig {
    ENGINE
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .as_ref()
        .map(|st| st.session.config().micro)
        .unwrap_or_default()
}

/// §36.41: redirects the verified delay-count calls to their stubs,
/// all-or-nothing (the callees published in `ORIG` before the sites go
/// live and never cleared), then arms. With the delay count: every site
/// and the records; with only a feature that shares sites (§36.42 micro
/// step: `0x733ada`), those sites and the records off. Logs one line
/// either way; then the micro step's own install.
#[cfg(target_arch = "x86")]
fn install_delay_count(
    resolved: &ResolvedProfile,
    target: Target<profiles::ResolvedDelay>,
    micro: Target<profiles::ResolvedMicro>,
) {
    use crate::delay_count::{self as dc, live};
    let records = delay_requested();
    let mc = micro_requested();
    let la = late_requested();
    let ct = class_requested();
    let mask = if records { dc::MASK_ALL } else { 0 }
        // §36.59: the class time at the speed update, with the sub-step
        // serial for its forced-brake marks.
        | if ct.requested {
            dc::MASK_MICRO | dc::MASK_SERIAL
        } else {
            0
        }
        // §36.44 / §36.45: the micro step's leader rows count only when
        // written in this car sub-step (the generation = the sub-step
        // serial at 0x7360b7), the standing start's and the moving cars'.
        | if mc.requested() {
            dc::MASK_MICRO | dc::MASK_SERIAL
        } else {
            0
        }
        // §36.56: `unblock` opens and closes the walk's exitClear call at
        // 0x730051 (the stub the delay count and the late admission share).
        | if mc.requested() && mc.rules & crate::micro_step::RULE_UNBLOCK != 0 {
            dc::MASK_UNBLOCK
        } else {
            0
        }
        | if la.requested() { dc::MASK_LATE } else { 0 };
    if mask == 0 {
        return;
    }
    let refuse = |why: &str| {
        if records {
            rlog!("delay_count refused ({why}); every call stays the original");
        }
        if mc.requested() {
            rlog!(
                "micro_step refused (the delay instrument's site 0x733ada: {why}); every call stays the original"
            );
        }
        if la.requested() {
            rlog!(
                "late_admission refused (the delay instrument's exitClear sites: {why}); every call stays the original"
            );
        }
        if ct.requested {
            rlog!(
                "class_time refused (the delay instrument's site 0x733ada: {why}); nothing counted"
            );
        }
    };
    match target {
        None => refuse("not resolved"),
        Some(Err(e)) => refuse(&format!("not verified: {e}")),
        Some(Ok(r)) => {
            dc::live_state().disarm();
            live::bind_kill(KILL.reason_cell());
            dc::IDENT.bind(resolved.profile.car_handler_id);
            for (o, x) in live::ORIG.iter().zip(r.sites) {
                o.store(x.callee_va, Ordering::Release);
            }
            if let Some(x) = r.sites.get(dc::Site::Move as usize) {
                live::MOVE_BASE.store(x.callee_va, Ordering::Release);
            }
            let stubs = live::stubs();
            match admit::install_delay_count(&REGISTRY, &mut x86::LivePatcher, &r, &stubs, mask) {
                Err(e) => refuse(&format!(
                    "install failed at {:#x}: {:?}, {} rolled back",
                    e.site, e.error, e.rolled_back
                )),
                Ok(()) => {
                    dc::live_state().arm_with(records);
                    let mut sites = String::new();
                    let mut n = 0usize;
                    for (i, (x, st)) in r.sites.iter().zip(stubs).enumerate() {
                        if mask & (1 << i) != 0 {
                            n += 1;
                            sites.push_str(&format!(
                                " {:#x}->{st:#x} ({:#x} ret {:#x});",
                                x.site_va, x.callee_va, x.stack_bytes
                            ));
                        }
                    }
                    if records {
                        dc::INSTALLED.store(1, Ordering::Release);
                        rlog!("delay_count: {}", dc::InstallLine(0));
                        rlog!("delay_count (exitclear, box): {}", dc::InstallLine(1));
                        rlog!("delay_count (flow B, D): {}", dc::flow::FlowInstallLine(0));
                        rlog!("delay_count (flow C, A): {}", dc::flow::FlowInstallLine(1));
                        rlog!(
                            "delay_count sites ({n}, all or nothing; active only inside the cartraffic DtUpdate, on the main thread):{sites}"
                        );
                    } else {
                        rlog!(
                            "delay_count sites for a sharing feature, records off ({n}, all or nothing; active only inside the cartraffic DtUpdate, on the main thread):{sites}"
                        );
                    }
                    if la.requested() {
                        let w = la.mode.word();
                        crate::late_admission::LATE.mode.store(w, Ordering::Release);
                        crate::late_admission::INSTALLED.store(w, Ordering::Release);
                        rlog!(
                            "late_admission: {}",
                            crate::late_admission::InstallLine(la.mode)
                        );
                    }
                    if mc.requested() {
                        install_micro_step(&mc, micro);
                    }
                    if ct.requested {
                        install_class_time(&ct);
                    }
                }
            }
        }
    }
}

#[cfg(not(target_arch = "x86"))]
fn install_delay_count(
    _resolved: &ResolvedProfile,
    _target: Target<profiles::ResolvedDelay>,
    _micro: Target<profiles::ResolvedMicro>,
) {
    // The game is 32-bit; other architectures never hook.
}

/// §36.42: the micro step's R2 site, then its callee published at the
/// delay instrument's `0x733ada` (`set_move_callee`), then armed. On a
/// failure `0x733ada` stays a pure call-through of `0x71db30`.
#[cfg(target_arch = "x86")]
fn install_micro_step(
    mc: &crate::micro_step::MicroConfig,
    target: Target<profiles::ResolvedMicro>,
) {
    use crate::micro_step::{self as ms, live};
    let refuse = |why: &str| {
        rlog!("micro_step refused ({why}); every call stays the original");
    };
    let unblock = mc.rules & ms::RULE_UNBLOCK != 0;
    let r = match target {
        None => return refuse("not resolved"),
        Some(Err(e)) => {
            if unblock {
                rlog!(
                    "micro_step unblock refused (the arc calls 0x72c205 / 0x72c259 / 0x72c28b are resolved with the micro step's sites: {e}); the micro step refuses too"
                );
            }
            return refuse(&format!("not verified: {e}"));
        }
        Some(Ok(r)) => r,
    };
    if unblock && r.arcs.len() != crate::profiles::UNBLOCK_SITES.len() {
        // §36.56: fail closed: no B* records, no `unblock`.
        rlog!(
            "micro_step unblock refused (the arc calls 0x72c205 / 0x72c259 / 0x72c28b are not resolved); the micro step refuses too"
        );
        return refuse("unblock: the arc calls 0x72c205 / 0x72c259 / 0x72c28b are not resolved");
    }
    ms::live_state().disarm();
    if mc.rules & ms::RULE_REDLINE != 0 && !ms::redline::site_live() {
        // §36.52: fail closed: no red marks, no `redline`.
        return refuse("redline: the stop query site 0x730176 is not live");
    }
    let base = crate::delay_count::live::MOVE_BASE.load(Ordering::Acquire);
    if base == 0 {
        return refuse("0x71db30 not published");
    }
    live::ORIG_MOVE.store(base, Ordering::Release);
    if let Some(x) = r.sites.first() {
        live::ORIG_FINAL.store(x.callee_va, Ordering::Release);
    }
    if let Some(x) = r.sites.get(1) {
        live::ORIG_HZ.store(x.callee_va, Ordering::Release);
        live::FIND.store(r.find_va, Ordering::Release);
    }
    let stub = live::final_stub as *const () as usize as u32;
    let hz_stub = live::horizon_stub as *const () as usize as u32;
    let arc_stub = live::arc_stub as *const () as usize as u32;
    let stubs = [stub, hz_stub];
    if let Some(x) = r.arcs.first() {
        live::ORIG_ARC.store(x.callee_va, Ordering::Release);
    }
    if let Err(e) =
        admit::install_micro_step(&REGISTRY, &mut x86::LivePatcher, &r, &stubs, arc_stub)
    {
        return refuse(&format!(
            "install failed at {:#x}: {:?}, {} rolled back",
            e.site, e.error, e.rolled_back
        ));
    }
    let prev =
        crate::delay_count::live::set_move_callee(live::move_callee as *const () as usize as u32);
    ms::live_state().arm(mc);
    ms::INSTALLED.store(1, Ordering::Release);
    if r.sites.len() > 1 {
        ms::HZ_INSTALLED.store(1, Ordering::Release);
    }
    if !r.arcs.is_empty() {
        ms::unblock::SITE.store(1, Ordering::Release);
        rlog!(
            "micro_step unblock sites: 0x72c205 / 0x72c259 / 0x72c28b -> {arc_stub:#x} (one stub; {:#x} ret 0xc, st0 returned bit for bit: an 80-bit store and reload; with the walk's flag clear a tail jump, with it set the call through, then B* = ebp, A = [esp+0x64], cursor [esp+0x2c] and B*'s transIdx [cursor-4], occ [esp+0x24], room [esp+0x3c], needed [esp+0x44], arc_end [esp+0x48], B*'s +0x170, on the main thread only); 0x730051 (the delay instrument's stub, shared with the delay count and the late admission): the pre body opens the walk's call, the post body closes it before any dry call and stores a refusal (al == 0) behind a B* of this call for this requester with the sub-step serial of 0x7360b7",
            r.arcs[0].callee_va
        );
    }
    rlog!("micro_step: {}", ms::InstallLine(mc));
    if mc.history {
        rlog!("micro_step history: {}", ms::history::HistInstallLine);
    }
    rlog!(
        "micro_step sites: 0x733ada (the delay instrument's stub, callee {:#x} -> {:#x}, ecx kept by that stub); {:#x}->{stub:#x} ({:#x} ret {:#x}; every register kept, tail jump)",
        prev,
        live::move_callee as *const () as usize as u32,
        r.sites[0].site_va,
        r.sites[0].callee_va,
        r.sites[0].stack_bytes
    );
    if let Some(x) = r.sites.get(1) {
        rlog!(
            "micro_step horizon site: {:#x}->{hz_stub:#x} ({:#x} ret {:#x}; the writer runs, then the envelope max_j (s_j + H(v_j, h')) of the free run over [A+0x164] when above it; the agent by the find {:#x}; eax / ecx / edx as the writer left them)",
            x.site_va,
            x.callee_va,
            x.stack_bytes,
            r.find_va
        );
    }
}

/// The session's §36.43 late-admission setting.
fn late_requested() -> crate::late_admission::LateConfig {
    ENGINE
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .as_ref()
        .map(|st| st.session.config().late)
        .unwrap_or_default()
}

/// §36.43: the late-admission line over the whole run (kill switch,
/// drain).
fn log_late_stats(when: &str) {
    if crate::late_admission::installed().is_none() {
        return;
    }
    let s = crate::late_admission::STATS.snapshot();
    rlog!(
        "late_admission ({when}): whole run; {}",
        crate::late_admission::LateLine(&s)
    );
}

/// §36.43: the late-admission line of one game hour.
fn log_late_hour(st: &mut EngineState, from: u32, to: u32) {
    if crate::late_admission::installed().is_none() {
        return;
    }
    let now = crate::late_admission::STATS.snapshot();
    let d = now.delta(&st.late_base);
    st.late_base = now;
    rlog!(
        "late_admission hour (game min {from} -> {to}): {}",
        crate::late_admission::LateLine(&d)
    );
}

/// §36.43: off, the totals and the installed flag forgotten.
fn reset_late() {
    crate::late_admission::disarm();
    crate::late_admission::STATS.reset();
    crate::late_admission::INSTALLED.store(0, Ordering::Release);
}

/// §36.42: the micro-step lines of `s`. Reached with the `ENGINE` guard
/// held (the hourly lines, the kill switch): it must not lock `ENGINE`
/// (it once did through `micro_requested()`: the deadlock of run MC on
/// `929db5e`); the horizon option comes from the flag the install path
/// publishes.
fn log_micro_lines(
    s: &crate::micro_step::MicroSnapshot,
    hq: &crate::head_release::HeadSnapshot,
    hour: Option<(u32, u32)>,
    when: &str,
) {
    use crate::head_release::HeadCell;
    use crate::micro_step::redline::RedlineLine;
    use crate::micro_step::{
        DiffLine, HorizonLine, MainLine, PredictLine, RULE_PREDICT, RULE_REDLINE, RULES_49,
        RulesLine, START_OFF, StartLine,
    };
    let hz = crate::micro_step::HZ_INSTALLED.load(Ordering::Acquire) != 0;
    // §36.44: the start word the arm published (kept by the disarm).
    let start = crate::micro_step::STATE.start.load(Ordering::Acquire) != START_OFF;
    // §36.46: the rule word the arm published (kept by the disarm).
    let rules = crate::micro_step::STATE.rules.load(Ordering::Acquire);
    let pred = rules & RULE_PREDICT != 0;
    // §36.49: the rules with their own line.
    let r49 = rules & RULES_49 != 0;
    // §36.52: `redline`, with the stop queries of the shared site.
    let red = RedlineLine {
        s,
        q: hq.n(HeadCell::Queries),
        go: hq.n(HeadCell::Go),
    };
    // §36.56: `unblock`.
    let ub = crate::micro_step::unblock::UnblockLine(s);
    // §36.57: `rollhold`.
    let rh = crate::micro_step::rollhold::RollholdLine(s);
    // §36.60: `arrive`.
    let ar = crate::micro_step::arrive::ArriveLine(s);
    let lines: [(&str, &dyn fmt::Display, bool); 10] = [
        ("", &MainLine(s), true),
        (" diff", &DiffLine(s), true),
        (" horizon", &HorizonLine(s), hz),
        (" start", &StartLine(s), start),
        (" predict", &PredictLine(s), pred),
        (" rules", &RulesLine(s), r49),
        (" redline", &red, rules & RULE_REDLINE != 0),
        (
            " unblock",
            &ub,
            rules & crate::micro_step::RULE_UNBLOCK != 0,
        ),
        (
            " rollhold",
            &rh,
            rules & crate::micro_step::RULE_ROLLHOLD != 0,
        ),
        (" arrive", &ar, rules & crate::micro_step::RULE_ARRIVE != 0),
    ];
    for (name, body, on) in lines {
        if !on {
            continue;
        }
        match hour {
            Some((from, to)) => rlog!("micro_step{name} hour (game min {from} -> {to}): {body}"),
            None => rlog!("micro_step{name} ({when}): whole run; {body}"),
        }
    }
}

/// §36.50: the history lines of `s` (only when the arm published the
/// history; the word is kept by the disarm). Reached with the `ENGINE`
/// guard held: it must not lock `ENGINE`.
fn log_history_lines(
    s: &crate::micro_step::history::HistSnapshot,
    hour: Option<(u32, u32)>,
    when: &str,
) {
    use crate::micro_step::history::{BIT_LINES, BitsLine, HistLine, Split, SplitLine};
    if crate::micro_step::STATE.history.load(Ordering::Acquire) == 0 {
        return;
    }
    let emit = |name: &dyn fmt::Display, body: &dyn fmt::Display| match hour {
        Some((from, to)) => {
            rlog!("micro_step history{name} hour (game min {from} -> {to}): {body}");
        }
        None => rlog!("micro_step history{name} ({when}): whole run; {body}"),
    };
    emit(&"", &HistLine(s));
    emit(&" start", &SplitLine(s, Split::Start));
    emit(&" stood", &SplitLine(s, Split::Stood));
    emit(&" length", &SplitLine(s, Split::Length));
    for i in 0..BIT_LINES {
        emit(&format_args!(" bits {}", i + 1), &BitsLine(s, i));
    }
}

/// §36.42: the micro-step lines over the whole run (kill switch, drain).
fn log_micro_stats(when: &str) {
    if !crate::micro_step::installed() {
        return;
    }
    log_micro_lines(
        &crate::micro_step::STATS.snapshot(),
        &crate::head_release::STATS.snapshot(),
        None,
        when,
    );
    log_history_lines(&crate::micro_step::HISTORY.snapshot(), None, when);
}

/// §36.42: the micro-step lines of one game hour.
fn log_micro_hour(st: &mut EngineState, from: u32, to: u32) {
    if !crate::micro_step::installed() {
        return;
    }
    let now = crate::micro_step::STATS.snapshot();
    let d = now.delta(&st.micro_base);
    st.micro_base = now;
    let hn = crate::head_release::STATS.snapshot();
    let hd = hn.delta(&st.red_head_base);
    st.red_head_base = hn;
    log_micro_lines(&d, &hd, Some((from, to)), "");
    let now = crate::micro_step::HISTORY.snapshot();
    let d = now.delta(&st.hist_base);
    st.hist_base = now;
    log_history_lines(&d, Some((from, to)), "");
}

/// §36.42: disarms, gives `0x733ada` its verified callee back, forgets the
/// totals and the installed flag.
fn reset_micro() {
    crate::micro_step::live_state().disarm();
    #[cfg(target_arch = "x86")]
    if crate::micro_step::installed() {
        let base = crate::delay_count::live::MOVE_BASE.load(Ordering::Acquire);
        if base != 0 {
            let _ = crate::delay_count::live::set_move_callee(base);
        }
    }
    crate::micro_step::STATS.reset();
    crate::micro_step::HISTORY.reset_stats();
    crate::micro_step::STATE.history.store(0, Ordering::Release);
    crate::micro_step::STATE.start.store(0, Ordering::Release);
    crate::micro_step::INSTALLED.store(0, Ordering::Release);
    crate::micro_step::HZ_INSTALLED.store(0, Ordering::Release);
    crate::micro_step::unblock::SITE.store(0, Ordering::Release);
}

/// §36.41: the delay-count lines of `s`: per game hour (`hour` = the game
/// minutes) or over the whole run (`when`).
fn log_delay_lines(s: &crate::delay_count::DelaySnapshot, hour: Option<(u32, u32)>, when: &str) {
    use crate::delay_count::{
        BoxLine, C_LD, C_SL, ExitLine, KINDS, KINDS_LINE_1, LagLine, MainLine, PathLine,
        ReleaseLine, StreakLine,
    };
    let lines: [(&str, &dyn fmt::Display); 9] = [
        ("", &MainLine(s)),
        (" release", &ReleaseLine(s, 0..KINDS_LINE_1)),
        (" release more", &ReleaseLine(s, KINDS_LINE_1..KINDS)),
        (" release path", &PathLine(s)),
        (" stop-line streaks", &StreakLine(s, C_SL)),
        (" leader streaks", &StreakLine(s, C_LD)),
        (" start lag", &LagLine(s)),
        (" exitclear", &ExitLine(s)),
        (" box", &BoxLine(s)),
    ];
    for (name, body) in lines {
        match hour {
            Some((from, to)) => {
                rlog!("delay_count{name} hour (game min {from} -> {to}): {body}");
            }
            None => rlog!("delay_count{name} ({when}): whole run; {body}"),
        }
    }
}

/// §36.47: the delay count's flow lines of `s`: per game hour (`hour` =
/// the game minutes) or over the whole run (`when`).
fn log_delay_flow_lines(
    s: &crate::delay_count::flow::FlowSnapshot,
    hour: Option<(u32, u32)>,
    when: &str,
) {
    use crate::delay_count::flow::{
        DischargeLine, DischargeMoreLine, GateCrossLine, GateLine, GateSiteLine, GreenCarsLine,
        GreenLine, TGROUP_NAMES, TimeLine,
    };
    let lines: [(&str, &dyn fmt::Display); 6] = [
        (" time", &TimeLine(s)),
        (" green", &GreenLine(s)),
        (" green cars", &GreenCarsLine(s)),
        (" gate", &GateLine(s)),
        (" gate site", &GateSiteLine(s)),
        (" gate crossing", &GateCrossLine(s)),
    ];
    for (name, body) in lines {
        match hour {
            Some((from, to)) => {
                rlog!("delay_count{name} hour (game min {from} -> {to}): {body}");
            }
            None => rlog!("delay_count{name} ({when}): whole run; {body}"),
        }
    }
    for (g, name) in TGROUP_NAMES.iter().enumerate() {
        let body = DischargeLine(s, g);
        match hour {
            Some((from, to)) => {
                rlog!("delay_count discharge {name} hour (game min {from} -> {to}): {body}");
            }
            None => rlog!("delay_count discharge {name} ({when}): whole run; {body}"),
        }
    }
    let body = DischargeMoreLine(s);
    match hour {
        Some((from, to)) => {
            rlog!("delay_count discharge more hour (game min {from} -> {to}): {body}");
        }
        None => rlog!("delay_count discharge more ({when}): whole run; {body}"),
    }
}

/// §36.41: the delay-count lines over the whole run (kill switch, drain).
fn log_delay_stats(when: &str) {
    if !crate::delay_count::installed() {
        return;
    }
    log_delay_lines(&crate::delay_count::STATS.snapshot(), None, when);
    log_delay_flow_lines(&crate::delay_count::flow::FLOW.stats.snapshot(), None, when);
}

/// §36.41: the delay-count lines of one game hour.
fn log_delay_hour(st: &mut EngineState, from: u32, to: u32) {
    if !crate::delay_count::installed() {
        return;
    }
    let now = crate::delay_count::STATS.snapshot();
    let d = now.delta(&st.delay_base);
    st.delay_base = now;
    log_delay_lines(&d, Some((from, to)), "");
    let now = crate::delay_count::flow::FLOW.stats.snapshot();
    let d = now.delta(&st.flow_base);
    st.flow_base = now;
    log_delay_flow_lines(&d, Some((from, to)), "");
}

/// The session's §36.58 decision-census setting. Locks `ENGINE`: the
/// install path only.
fn census_requested() -> crate::decision_census::CensusConfig {
    ENGINE
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .as_ref()
        .map(|st| st.session.config().census)
        .unwrap_or_default()
}

/// §36.58: arms the decision census when the session asked for it and both
/// stub sets it runs in are live: the delay count with its records and the
/// head release in `count`. No patch of its own. Logs one line either way.
fn install_decision_census() {
    let cfg = census_requested();
    if !cfg.requested {
        return;
    }
    if !crate::delay_count::installed() {
        rlog!(
            "decision census refused (the delay count's stubs are not installed); nothing counted"
        );
        return;
    }
    if crate::head_release::installed() != Some(crate::head_release::HeadMode::Count) {
        rlog!(
            "decision census refused (the head release's stubs are not installed in count); nothing counted"
        );
        return;
    }
    crate::decision_census::live_state().arm_with(cfg.freeze);
    crate::decision_census::INSTALLED.store(1, Ordering::Release);
    rlog!("decision census: {}", crate::decision_census::InstallLine);
    if cfg.freeze != 0 {
        rlog!(
            "decision freeze: {}",
            crate::decision_census::FreezeInstallLine(cfg.freeze)
        );
    }
}

/// §36.58: the census lines of `s`: per game hour (`hour` = the game
/// minutes) or over the whole run (`when`).
fn log_census_lines(
    s: &crate::decision_census::CensusSnapshot,
    hour: Option<(u32, u32)>,
    when: &str,
) {
    use crate::decision_census::{
        EVENT_LINES, EventLine, FreezeLine, KINDS, KindLine, MainLine, STATE,
    };
    let line = |name: &str, body: &dyn fmt::Display| match hour {
        Some((from, to)) => {
            rlog!("decision census{name} hour (game min {from} -> {to}): {body}");
        }
        None => rlog!("decision census{name} ({when}): whole run; {body}"),
    };
    line("", &MainLine(s));
    for (name, rows) in EVENT_LINES {
        line(name, &EventLine(s, rows));
    }
    for k in 0..KINDS {
        line(" kind", &KindLine(s, k));
    }
    // §36.58.11: the freeze's lines (a plain load of the mask, no lock).
    let fz = STATE.freeze();
    if fz != 0 {
        let fline = |name: &str, body: &dyn fmt::Display| match hour {
            Some((from, to)) => {
                rlog!("decision freeze{name} hour (game min {from} -> {to}): {body}");
            }
            None => rlog!("decision freeze{name} ({when}): whole run; {body}"),
        };
        fline(" release", &FreezeLine(s, false, fz));
        fline(" walk", &FreezeLine(s, true, fz));
    }
}

/// §36.58: the census lines over the whole run (kill switch, drain).
fn log_census_stats(when: &str) {
    if !crate::decision_census::installed() {
        return;
    }
    log_census_lines(&crate::decision_census::STATS.snapshot(), None, when);
}

/// §36.58: the census lines of one game hour.
fn log_census_hour(st: &mut EngineState, from: u32, to: u32) {
    if !crate::decision_census::installed() {
        return;
    }
    let now = crate::decision_census::STATS.snapshot();
    let d = now.delta(&st.census_base);
    st.census_base = now;
    log_census_lines(&d, Some((from, to)), "");
}

/// §36.58: forgets the table, the totals and the installed flag.
fn reset_census() {
    crate::decision_census::live_state().unbind();
    crate::decision_census::STATS.reset();
    crate::decision_census::INSTALLED.store(0, Ordering::Release);
}

/// The session's §36.59 class-time setting. Locks `ENGINE`: the install
/// path only.
fn class_requested() -> crate::class_time::ClassConfig {
    ENGINE
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .as_ref()
        .map(|st| st.session.config().class_time)
        .unwrap_or_default()
}

/// §36.59: arms the class time on the delay instrument's `0x733ada`
/// (installed with `MASK_MICRO | MASK_SERIAL`): with the micro step
/// installed, inside its R1 body; without it, its own callee published
/// with `set_move_callee` (the verified `0x71db30` behind it). The forced
/// brakes only with both binding stubs installed (`0x735547` look-ahead
/// probe, `0x73557a` leader gap). No patch of its own. Logs one line.
#[cfg(target_arch = "x86")]
fn install_class_time(cfg: &crate::class_time::ClassConfig) {
    use crate::class_time::{self as ct, live};
    ct::disarm();
    let micro = crate::micro_step::installed();
    let base = crate::delay_count::live::MOVE_BASE.load(Ordering::Acquire);
    if base == 0 {
        rlog!("class_time refused (0x71db30 not published); nothing counted");
        return;
    }
    let prev = if micro {
        None
    } else {
        live::ORIG_MOVE.store(base, Ordering::Release);
        Some(crate::delay_count::live::set_move_callee(live::callee()))
    };
    let forced = crate::lookahead::installed()
        && crate::leader_credit::INSTALLED.load(Ordering::Acquire) != 0;
    ct::live_state().arm(cfg, micro, forced);
    ct::INSTALLED.store(1, Ordering::Release);
    rlog!("class_time: {}", ct::InstallLine { cfg, micro, forced });
    if let Some(p) = prev {
        rlog!(
            "class_time site: 0x733ada (the delay instrument's stub, callee {p:#x} -> {:#x}, ecx kept by that stub; the callee calls {base:#x} once per car step)",
            live::callee()
        );
    }
}

#[cfg(not(target_arch = "x86"))]
fn install_class_time(_cfg: &crate::class_time::ClassConfig) {
    // The game is 32-bit; other architectures never hook.
}

/// §36.59: the class-time lines of `s`: per game hour (`hour` = the game
/// minutes) or over the whole run (`when`). Rows without a car step are
/// left out; the helper lines only with the micro step, the forced line
/// only with both binding stubs.
fn log_class_lines(s: &crate::class_time::ClassSnapshot, hour: Option<(u32, u32)>, when: &str) {
    use crate::class_time::{ClassLine, ForcedLine, HelpLine, ROWS, STATE, TotalLine, row_used};
    let line = |name: &str, body: &dyn fmt::Display| match hour {
        Some((from, to)) => {
            rlog!("class time{name} hour (game min {from} -> {to}): {body}");
        }
        None => rlog!("class time{name} ({when}): whole run; {body}"),
    };
    line("", &TotalLine(s));
    let micro = STATE.micro.load(Ordering::Relaxed) != 0;
    for r in (0..ROWS).filter(|r| row_used(s, *r)) {
        line(" class", &ClassLine(s, r));
        if micro {
            line(" helper", &HelpLine(s, r));
        }
    }
    if STATE.forced.load(Ordering::Relaxed) != 0 || s.get(crate::class_time::C_BIND) != 0 {
        line(" forced", &ForcedLine(s));
    }
}

/// §36.59: the class-time lines over the whole run (kill switch, drain).
fn log_class_stats(when: &str) {
    if !crate::class_time::installed() {
        return;
    }
    log_class_lines(&crate::class_time::STATS.snapshot(), None, when);
}

/// §36.59: the class-time lines of one game hour.
fn log_class_hour(st: &mut EngineState, from: u32, to: u32) {
    if !crate::class_time::installed() {
        return;
    }
    let now = crate::class_time::STATS.snapshot();
    let d = now.delta(&st.class_base);
    st.class_base = now;
    log_class_lines(&d, Some((from, to)), "");
}

/// §36.59: forgets the marks, the totals and the installed flag; without
/// the micro step, the delay stub's callee goes back to `0x71db30`.
fn reset_class_time() {
    crate::class_time::live_state().unbind();
    #[cfg(target_arch = "x86")]
    if crate::class_time::installed() && !crate::micro_step::installed() {
        let base = crate::delay_count::live::MOVE_BASE.load(Ordering::Acquire);
        if base != 0 {
            let _ = crate::delay_count::live::set_move_callee(base);
        }
    }
    crate::class_time::STATS.reset();
    crate::class_time::INSTALLED.store(0, Ordering::Release);
}

/// §36.41: forgets the identity, the table, the totals and the installed
/// flag.
fn reset_delay() {
    crate::delay_count::live_state().unbind();
    crate::delay_count::IDENT.unbind();
    crate::delay_count::STATS.reset();
    crate::delay_count::flow::FLOW.stats.reset();
    crate::delay_count::INSTALLED.store(0, Ordering::Release);
}

/// §36.19: the memo lines over the whole run (kill switch, drain).
fn log_fast_step_stats(when: &str) {
    use crate::fast_step::{AgentReport, CurveReport, FP_WATCH, STATS, installed};
    let inst = installed();
    if !inst.requested() {
        return;
    }
    let s = STATS.snapshot(&FP_WATCH);
    if inst.agent.requested() {
        rlog!(
            "fast_step agent ({when}): {}",
            AgentReport {
                s: &s,
                mode: inst.agent
            }
        );
    }
    if inst.curve.requested() {
        rlog!(
            "fast_step curve ({when}): {}",
            CurveReport {
                s: &s,
                mode: inst.curve,
                index: inst.curve_index,
            }
        );
    }
    log_fast_step_fp(when);
    log_fast_step_pending();
}

/// §36.19: the FP watch over the run.
fn log_fast_step_fp(when: &str) {
    use crate::fast_step::FP_WATCH;
    let w = &FP_WATCH;
    rlog!(
        "fast_step fp ({when}): first MXCSR {:#06x} x87 control word {:#06x} ({}); cartraffic frames {}, frames with the MXCSR control bits or the control word changed {} (last MXCSR {:#06x} control word {:#06x})",
        w.first_mxcsr.load(Ordering::Relaxed),
        w.first_cw.load(Ordering::Relaxed),
        if w.site.load(Ordering::Relaxed) == crate::fast_step::FpSite::Slot37 as u32 {
            "slot-37 stub"
        } else {
            "DtUpdate hook"
        },
        w.frames.load(Ordering::Relaxed),
        w.changes.load(Ordering::Relaxed),
        w.last_mxcsr.load(Ordering::Relaxed),
        w.last_cw.load(Ordering::Relaxed)
    );
}

/// §36.19 agent mismatch records already logged.
static FAST_AGENT_LOGGED: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(0);
/// §36.19 curve mismatch records already logged.
static FAST_CURVE_LOGGED: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(0);

/// §36.19, main tick: the first cartraffic frame's FP environment (once)
/// and every mismatch record not logged yet. Two or three atomic loads
/// when there is nothing new.
fn log_fast_step_pending() {
    use crate::fast_step::{
        AGENT, AGENT_RECORDS, AgentRecordLine, CURVE, CURVE_RECORDS, CurveRecordLine, FP_WATCH,
    };
    if let Some((mxcsr, cw, site)) = FP_WATCH.take_first() {
        rlog!(
            "fast_step: first cartraffic frame FP environment ({}): MXCSR {mxcsr:#06x} (control bits {:#06x}), x87 control word {cw:#06x}",
            if site == crate::fast_step::FpSite::Slot37 {
                "slot-37 stub, main thread"
            } else {
                "DtUpdate hook, main thread"
            },
            mxcsr & crate::fast_step::CURVE_FACTS.mxcsr_control_mask
        );
    }
    let n = (AGENT.records_n.load(Ordering::Acquire) as usize).min(AGENT_RECORDS);
    let done = FAST_AGENT_LOGGED.load(Ordering::Relaxed) as usize;
    for i in done..n {
        if let Some(r) = AGENT.record_at(i) {
            rlog!(
                "fast_step agent mismatch #{}: {}",
                i + 1,
                AgentRecordLine(r)
            );
        }
    }
    FAST_AGENT_LOGGED.store(n.max(done) as u32, Ordering::Relaxed);
    let n = (CURVE.records_n.load(Ordering::Acquire) as usize).min(CURVE_RECORDS);
    let done = FAST_CURVE_LOGGED.load(Ordering::Relaxed) as usize;
    for i in done..n {
        if let Some(r) = CURVE.record_at(i) {
            rlog!(
                "fast_step curve mismatch #{}: {}",
                i + 1,
                CurveRecordLine(r)
            );
        }
    }
    FAST_CURVE_LOGGED.store(n.max(done) as u32, Ordering::Relaxed);
}

/// §36.19: the memo lines of one game hour (deltas), after the
/// `car_step hour` line.
fn log_fast_step_hour(st: &mut EngineState, from: u32, to: u32) {
    use crate::fast_step::{AgentReport, CurveReport, FP_WATCH, STATS, installed};
    let inst = installed();
    if !inst.requested() {
        return;
    }
    let now = STATS.snapshot(&FP_WATCH);
    let d = now.delta(&st.fast_base);
    st.fast_base = now;
    if inst.agent.requested() {
        rlog!(
            "fast_step agent hour (game min {from} -> {to}): {}",
            AgentReport {
                s: &d,
                mode: inst.agent
            }
        );
    }
    if inst.curve.requested() {
        rlog!(
            "fast_step curve hour (game min {from} -> {to}): {}",
            CurveReport {
                s: &d,
                mode: inst.curve,
                index: inst.curve_index,
            }
        );
    }
}

/// The session's §36.11 vehicle update split `k`, if requested.
fn vehicle_split_requested() -> Option<u32> {
    ENGINE
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .as_ref()
        .and_then(|st| st.session.config().vehicle_split.k)
}

/// §36.11: binds and arms the vehicle update split on the vehicle
/// `DtUpdate` hook `install_hooks` just installed (no patch of its own).
fn install_vehicle_split(resolved: &ResolvedProfile) {
    use crate::hooks::HookId;
    let Some(k) = vehicle_split_requested() else {
        return;
    };
    if !REGISTRY.is_installed(HookId::VehicleDtUpdate) {
        rlog!("vehicle_split: DtUpdate hook not installed; vanilla");
        return;
    }
    let p = resolved.profile;
    VEHICLE_SPLIT.disarm();
    VEHICLE_SPLIT.stats.reset();
    VEHICLE_SPLIT.bind(
        resolved.vehicle_vtable,
        p.transport.handler_id,
        p.car_handler_id,
        k,
    );
    VEHICLE_SPLIT.arm();
    rlog!(
        "vehicle_split: k {k}; cTransportVehicle DtUpdate slot {:#x} ({:#x}) called k times per frame with k - 1 x dt / k + remainder, post-tick once after the last; cartraffic handler {:#x} at +{:#x} and vtable {:#x} only; armed {}",
        resolved.dt_update_slot_addr,
        resolved.dt_update_original,
        p.car_handler_id,
        p.transport.handler_id,
        resolved.vehicle_vtable,
        VEHICLE_SPLIT.is_armed()
    );
}

/// The session's §36.12 frame cap (frames per second), if requested.
fn frame_cap_requested() -> Option<u32> {
    ENGINE
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .as_ref()
        .and_then(|st| st.session.config().frame_cap.fps)
}

/// §36.12: binds and arms the frame cap on the vehicle `DtUpdate` hook
/// `install_hooks` just installed (no patch of its own).
fn install_frame_cap(resolved: &ResolvedProfile) {
    use crate::hooks::HookId;
    let Some(fps) = frame_cap_requested() else {
        return;
    };
    if !REGISTRY.is_installed(HookId::VehicleDtUpdate) {
        rlog!("frame_cap: DtUpdate hook not installed; uncapped");
        return;
    }
    let car = resolved.profile.car_handler_id;
    FRAME_CAP.disarm();
    FRAME_CAP.stats.reset();
    FRAME_CAP.bind(car, fps);
    FRAME_CAP.arm();
    rlog!(
        "frame_cap: {fps}/s (period {:.3} ms); at the end of DtUpdate slot {:#x}, cartraffic handler {car:#x} only, outside every gate: sleep 1 ms while > 2 ms remain, then spin; one wait <= {} ms; resync when > {} ms late; armed {}",
        f64::from(FRAME_CAP.period_ns()) / 1e6,
        resolved.dt_update_slot_addr,
        crate::frame_cap::MAX_WAIT_NS / 1_000_000,
        crate::frame_cap::RESYNC_NS / 1_000_000,
        FRAME_CAP.is_armed()
    );
}

/// §36.12: whole-run frame cap counters (kill switch / drain).
fn log_frame_cap_stats(when: &str) {
    let s = FRAME_CAP.stats.snapshot();
    if FRAME_CAP.period_ns() == 0 && s == crate::frame_cap::FrameCapSnapshot::default() {
        return;
    }
    rlog!(
        "frame_cap ({when}): target {}/s ({:.3} ms), armed {}; achieved mean frame period {:.3} ms ({:.1}/s) over {} frames; capped {} (mean wait {:.3} ms), no wait {}, first {}, resyncs {}, skipped {}, other calls {}; total wait {} us; sleep estimate {:.3} ms",
        FRAME_CAP.fps(),
        f64::from(FRAME_CAP.period_ns()) / 1e6,
        FRAME_CAP.is_armed(),
        s.mean_period_ms(),
        if s.mean_period_ms() > 0.0 {
            1000.0 / s.mean_period_ms()
        } else {
            0.0
        },
        s.intervals,
        s.capped,
        s.mean_wait_ms(),
        s.no_wait,
        s.first,
        s.resyncs,
        s.skipped,
        s.other_calls,
        s.wait_us(),
        FRAME_CAP.sleep_est_ns() as f64 / 1e6
    );
}

/// §36.11: whole-run vehicle update split counters (kill switch / drain).
fn log_vehicle_split_stats(when: &str) {
    let s = VEHICLE_SPLIT.stats.snapshot();
    if !VEHICLE_SPLIT.configured() && s.car_frames == 0 && s.other_calls == 0 {
        return;
    }
    let p = |r: SplitPass| s.pass.get(r as usize).copied().unwrap_or(0);
    rlog!(
        "vehicle_split ({when}): k {}, armed {}, cartraffic frames {}, other calls {}, split frames {} (max k {}), original DtUpdate calls {} ({:.2}/frame); pass-throughs {}: tripped {} disarmed {} non_finite {} non_positive {} below_floor {} check_failed {} gate {} panic {} not_car {}; panics {} (gate {})",
        VEHICLE_SPLIT.k(),
        VEHICLE_SPLIT.is_armed(),
        s.car_frames,
        s.other_calls,
        s.split_frames,
        s.max_k,
        s.car_updates,
        s.update_calls().per_frame(),
        s.pass_total(),
        p(SplitPass::Tripped),
        p(SplitPass::Disarmed),
        p(SplitPass::NonFinite),
        p(SplitPass::NonPositive),
        p(SplitPass::BelowFloor),
        p(SplitPass::CheckFailed),
        p(SplitPass::Gate),
        p(SplitPass::Panic),
        p(SplitPass::NotCar),
        s.panics,
        VEHICLE_SPLIT_GATE.panics()
    );
}

/// §36.10: whole-run car step counters (kill switch / drain).
fn log_car_step_stats(when: &str) {
    use crate::hooks::HookId;
    let s = CAR_STEP.stats.snapshot();
    let installed = REGISTRY.is_installed(HookId::VehicleCarStep);
    if !installed && s.car_calls == 0 && s.other_calls == 0 {
        return;
    }
    let p = |r: PassReason| s.pass.get(r as usize).copied().unwrap_or(0);
    rlog!(
        "car_step ({when}): slot 37 {}, armed {}, mode {}, cartraffic calls {}, other calls {}, split frames {} (max k {}), sub-steps {} ({:.2}/frame); pass-throughs {}: timing {} one_piece {} non_finite {} non_positive {} below_floor {} too_large {} tripped {} disarmed {} check_failed {} gate {} panic {} not_car {}; panics {} (gate {}){}{}{}",
        if installed { "hooked" } else { "vanilla" },
        CAR_STEP.is_armed(),
        CAR_STEP
            .mode()
            .map_or_else(|| "none".to_string(), |m| m.to_string()),
        s.car_calls,
        s.other_calls,
        s.split_frames,
        s.max_k,
        s.substeps,
        s.substeps_per_frame(),
        s.pass_total(),
        p(PassReason::Timing),
        p(PassReason::OnePiece),
        p(PassReason::NonFinite),
        p(PassReason::NonPositive),
        p(PassReason::BelowFloor),
        p(PassReason::TooLarge),
        p(PassReason::Tripped),
        p(PassReason::Disarmed),
        p(PassReason::CheckFailed),
        p(PassReason::Gate),
        p(PassReason::Panic),
        p(PassReason::NotCar),
        s.panics,
        CAR_STEP_GATE.panics(),
        budget_suffix(&s),
        extra_suffix(&s, ratio_ms(s.extra_ns, s.split_frames)),
        alt_pass_suffix(&s)
    );
    let sub = substep_suffix(&s);
    if !sub.is_empty() {
        rlog!("car_step sites ({when}): whole run{sub}");
    }
    log_probe_stats(when);
    let per = |ns: u64, n: u64| {
        if n == 0 {
            0.0
        } else {
            ns as f64 / 1e6 / n as f64
        }
    };
    let b = s.step_bins;
    rlog!(
        "car_step timing ({when}): split frames {}: sub-steps {:.3} ms/frame + slot 63 {:.3} ms/frame; pass-through frames {}: whole slot 37 {:.3} ms/frame; effective step mean {:.4}; step bins <0.0125 {} <0.025 {} <0.05 {} <0.1 {} <0.2 {} <0.4 {} <0.8 {} >=0.8 {}",
        s.split_frames,
        per(s.substep_ns, s.split_frames),
        per(s.cost_ns, s.split_frames),
        s.pass_frames,
        per(s.whole_ns, s.pass_frames),
        s.step_mean(),
        b[0],
        b[1],
        b[2],
        b[3],
        b[4],
        b[5],
        b[6],
        b[7]
    );
}

/// `ns` as milliseconds per `n` (`0` for `n == 0`).
fn ratio_ms(ns: u64, n: u64) -> f64 {
    if n == 0 {
        0.0
    } else {
        ns as f64 / 1e6 / n as f64
    }
}

/// §36.16: the extra sub-step fields of the `car_step` lines (empty without
/// extra sub-steps bound, so those lines are unchanged). `extra_ms` is the
/// extra sub-steps' wall time per frame in the line's own unit (per split
/// frame on the drain line, per cartraffic frame on the hour line). The
/// line's sub-step count and effective step describe the physics pieces
/// only.
fn extra_suffix(c: &CarStepSnapshot, extra_ms: f64) -> String {
    let n = CAR_STEP.extra();
    if n == 0 {
        return String::new();
    }
    let p = |r: PassReason| c.pass.get(r as usize).copied().unwrap_or(0);
    format!(
        "; extra {n} x {}: frames {}, extra sub-steps {} ({:.2}/frame), extra {:.3} ms/frame, {:.2} us/extra call vs {:.2} us/physics call; pass extra_small {} extra_large {}",
        crate::car_step::EXTRA_STEP,
        c.extra_frames,
        c.extra_substeps,
        c.extra_per_frame(),
        extra_ms,
        c.extra_us_per_call(),
        c.physics_us_per_call(),
        p(PassReason::ExtraSmall),
        p(PassReason::ExtraLarge)
    )
}

/// §36.27: the `alt_off` pass-throughs of the whole-run `car_step` line
/// (empty without alternation, so the line is unchanged).
fn alt_pass_suffix(c: &CarStepSnapshot) -> String {
    if !crate::alt_block::ALT.configured() {
        return String::new();
    }
    format!(
        "; pass alt_off {}",
        c.pass
            .get(PassReason::AltOff as usize)
            .copied()
            .unwrap_or(0)
    )
}

/// §36.17: the skip and cull counter fields of the `car_step sites` lines,
/// logged after the `car_step hour` and `car_step (kill switch | drain)`
/// lines (empty, and no line, unless the sites are installed). Counts are
/// per game hour on the hour line and whole-run on the drain line.
fn substep_suffix(c: &CarStepSnapshot) -> String {
    use crate::substep_skip::{GroupList, SUBSTEP, SkipGroup};
    let skip = SUBSTEP.skip();
    let count = SUBSTEP.cull_count();
    let mut out = String::new();
    if skip != 0 {
        out.push_str(&format!("; extra skip {}: skipped calls", GroupList(skip)));
        for g in SkipGroup::ALL {
            if skip & g.bit() != 0 {
                let v = c.skips.get(g as usize).copied().unwrap_or(0);
                out.push_str(&format!(" {} {v}", g.name()));
            }
        }
    }
    if count {
        let p = c.cull_counts(0);
        let e = c.cull_counts(1);
        out.push_str(&format!(
            "; cull (#19 0x89daa0): physics calls {} delivering {} cars {}, extra calls {} delivering {} cars {}, odd results {}",
            p.calls,
            p.delivering,
            p.cars,
            e.calls,
            e.delivering,
            e.cars,
            p.odd + e.odd
        ));
        // §36.35.8: two-rate skips the cull of a direction not at the fine
        // step on later pieces; with the counter those calls are counted
        // apart (the last field of the cull part).
        if crate::two_rate::mode() != 0 {
            out.push_str(&format!(", two-rate skipped {}", c.cull_skipped));
        }
    }
    out
}

/// §36.14: the time budget fields of the `car_step` lines (empty without a
/// share, so those lines are unchanged).
fn budget_suffix(c: &CarStepSnapshot) -> String {
    let mut out = share_suffix(c);
    // §36.38: only with a floor.
    if let Some(fps) = CAR_STEP.budget.floor_fps() {
        out.push_str(
            &crate::car_budget::FloorSuffix {
                snap: c,
                floor_fps: fps,
                t_star_q: CAR_STEP.budget.target_q(),
                est: CAR_STEP.budget.floor_estimates(),
                with_share: CAR_STEP.budget.share().is_some(),
            }
            .to_string(),
        );
    }
    out
}

/// §36.14: the share fields (empty without a share).
fn share_suffix(c: &CarStepSnapshot) -> String {
    let Some(share) = CAR_STEP.budget.share() else {
        return String::new();
    };
    let e = CAR_STEP.budget.estimates();
    format!(
        "; budget share {share}: limited {} of {} frames ({:.1}%), budget pass-throughs {}, k want mean {:.2}, k run mean {:.2}; estimates: sub-step {:.3} ms, base {:.3} ms (samples {} / {}, warm {})",
        c.budget_limited,
        c.budget_frames,
        c.limited_pct(),
        c.pass
            .get(PassReason::Budget as usize)
            .copied()
            .unwrap_or(0),
        c.want_mean(),
        c.run_mean(),
        e.c_ms(),
        e.base_ms(),
        e.c_n,
        e.base_n,
        e.warm()
    )
}

/// §36.10: one line per game hour for cartraffic.
fn log_car_step_hour(r: &HourReport) {
    let c = &r.car;
    rlog!(
        "car_step hour (game min {} -> {}): {:.1} frames/s over {:.1} s; frame dt mean {:.4} max {:.3}; car step mean {:.4}, sub-steps/frame {:.2} (split {} / pass {} frames); car step {:.3} ms/frame = {:.1}% of wall (split: sub-steps {:.3} + slot 63 {:.3}; pass: whole slot 37 {:.3}); DtUpdate {:.1}% of wall; our post-tick {:.1}% of wall; cap wait {:.3} ms/frame = {:.1}% of wall; vehicle update calls/frame {:.2} (slot-37 calls/frame {:.2}){}{}",
        r.from_minute,
        r.to_minute,
        r.frames_per_s(),
        r.wall_ms as f64 / 1000.0,
        r.dt_mean(),
        r.dt_max,
        c.step_mean(),
        c.substeps_per_frame(),
        c.split_frames,
        c.pass_frames,
        r.ms_per_frame(c.car_ns()),
        r.share_pct(c.car_ns()),
        r.ms_per_frame(c.substep_ns),
        r.ms_per_frame(c.cost_ns),
        r.ms_per_frame(c.whole_ns),
        r.share_pct(r.engine_ns),
        r.share_pct(r.post_ns),
        r.ms_per_frame(r.wait_ns),
        r.share_pct(r.wait_ns),
        r.vehicle_calls_per_frame(),
        r.car_calls_per_frame(),
        budget_suffix(c),
        extra_suffix(c, r.ms_per_frame(c.extra_ns))
    );
    let sub = substep_suffix(c);
    if !sub.is_empty() {
        rlog!(
            "car_step sites hour (game min {} -> {}){sub}",
            r.from_minute,
            r.to_minute
        );
    }
}

/// §36.32: the sub-step instrument lines over one game hour, after the
/// `car_step hour` / `car_step sites hour` lines (none unless installed).
fn log_probe_hour(st: &mut EngineState, from: u32, to: u32) {
    use crate::substep_probe::{FrozenLine, PROBE, STATS};
    let pad = crate::car_pad::factor();
    if pad != 0 {
        // §36.34.
        let now = crate::car_pad::STATS.snapshot();
        let d = now.since(&st.pad_base);
        st.pad_base = now;
        rlog!(
            "car_step pad hour (game min {from} -> {to}): {}",
            crate::car_pad::PadLine(&d, pad)
        );
    }
    let tr = crate::two_rate::mode();
    if tr != 0 {
        // §36.33.
        let now = crate::two_rate::STATS.snapshot();
        let d = now.since(&st.two_rate_base);
        st.two_rate_base = now;
        if crate::two_rate::is_classes(tr) {
            rlog!(
                "car_step two-rate classes hour (game min {from} -> {to}): {}",
                crate::two_rate::ClassLine(&d, tr)
            );
            let flow = crate::two_rate::TABLE.flow_min();
            if tr & crate::two_rate::PREPASS_WALK != 0 || flow != 0 {
                // §36.39.
                rlog!(
                    "car_step two-rate pre-pass hour (game min {from} -> {to}): {}",
                    crate::two_rate::PrepassLine(&d, tr, flow)
                );
            }
        } else {
            rlog!(
                "car_step two-rate hour (game min {from} -> {to}): {}",
                crate::two_rate::Line(&d)
            );
        }
    }
    let sl = crate::car_sleep::mode();
    if sl != 0 {
        // §36.40.
        let now = crate::car_sleep::STATS.snapshot();
        let d = now.since(&st.sleep_base);
        st.sleep_base = now;
        log_sleep(&format!("hour (game min {from} -> {to}):"), &d, sl);
    }
    let flags = PROBE.flags();
    if flags == 0 {
        return;
    }
    let now = STATS.snapshot();
    let d = now.since(&st.probe_base);
    st.probe_base = now;
    if PROBE.frozen() {
        rlog!(
            "car_step frozen hour (game min {from} -> {to}): {}",
            FrozenLine(&d)
        );
    }
    if PROBE.part_time() {
        log_parts(&format!("hour (game min {from} -> {to})"), &d);
    }
}

/// §36.32: the two part-time lines of `s` (`when` = `hour (game min A ->
/// B)`, `kill switch` or `drain`).
fn log_parts(when: &str, s: &crate::substep_probe::ProbeSnapshot) {
    use crate::substep_probe::{Calibration, GroupsLine, PartsLine, STATS};
    let c = Calibration {
        arm: STATS.calibration(),
        now: probe_clock(),
    };
    rlog!("car_step parts ({when}): {}", PartsLine(s, c));
    rlog!("car_step parts groups ({when}): {}", GroupsLine(s, c));
}

/// §36.40: the sleep lines of `d` (`head` = `hour (game min A -> B):` or
/// `(kill switch): whole run;` / `(drain): whole run;`): the main line, the
/// pre-pass line (verify and `prepass`), the verify line (verify).
fn log_sleep(head: &str, d: &crate::car_sleep::Snapshot, mode: u32) {
    rlog!("car_step sleep {head} {}", crate::car_sleep::Line(d, mode));
    if crate::car_sleep::wants_prepass(mode) {
        rlog!(
            "car_step sleep pre-pass {head} {}",
            crate::car_sleep::PrepassLine(d, mode)
        );
    }
    if mode & crate::car_sleep::SLEEP_VERIFY != 0 {
        rlog!(
            "car_step sleep verify {head} {}",
            crate::car_sleep::VerifyLine(d)
        );
    }
}

/// §36.32: the sub-step instrument lines over the whole run (kill switch,
/// drain; none unless installed).
fn log_probe_stats(when: &str) {
    let sl = crate::car_sleep::mode();
    if sl != 0 {
        // §36.40.
        log_sleep(
            &format!("({when}): whole run;"),
            &crate::car_sleep::STATS.snapshot(),
            sl,
        );
    }
    use crate::substep_probe::{FrozenLine, PROBE, STATS};
    let pad = crate::car_pad::factor();
    if pad != 0 {
        // §36.34.
        rlog!(
            "car_step pad ({when}): whole run; {}",
            crate::car_pad::PadLine(&crate::car_pad::STATS.snapshot(), pad)
        );
    }
    let tr = crate::two_rate::mode();
    if tr != 0 {
        // §36.33.
        let s = crate::two_rate::STATS.snapshot();
        if crate::two_rate::is_classes(tr) {
            rlog!(
                "car_step two-rate classes ({when}): whole run; {}",
                crate::two_rate::ClassLine(&s, tr)
            );
            let flow = crate::two_rate::TABLE.flow_min();
            if tr & crate::two_rate::PREPASS_WALK != 0 || flow != 0 {
                // §36.39.
                rlog!(
                    "car_step two-rate pre-pass ({when}): whole run; {}",
                    crate::two_rate::PrepassLine(&s, tr, flow)
                );
            }
        } else {
            rlog!(
                "car_step two-rate ({when}): whole run; {}",
                crate::two_rate::Line(&s)
            );
        }
    }
    if PROBE.flags() == 0 {
        return;
    }
    let s = STATS.snapshot();
    if PROBE.frozen() {
        rlog!("car_step frozen ({when}): whole run; {}", FrozenLine(&s));
    }
    if PROBE.part_time() {
        log_parts(&format!("{when}: whole run"), &s);
    }
}

/// §36.10: closes the hourly window when the game hour changed (main tick,
/// cartraffic only; snapshots are taken only then).
fn car_step_hourly(st: &mut EngineState, this: u32) {
    let Some((clock, win)) = st.car_hourly.as_mut() else {
        return;
    };
    let Some(minute) = clock.read(&st.mem, this) else {
        return;
    };
    if !win.is_due(minute) {
        return;
    }
    let frame = FRAME_PROFILE.snapshot_handler(clock.car_handler);
    let car = CAR_STEP.stats.snapshot();
    let report = win.observe(
        minute,
        now_ms(),
        frame.as_ref().map(|(_, p)| p),
        &car,
        VEHICLE_SPLIT.stats.snapshot().update_calls(),
        || frame.map_or(0.0, |(i, _)| FRAME_PROFILE.take_window_dt_max(i)),
    );
    if let Some(r) = report {
        log_car_step_hour(&r);
        log_feature_hours(st, r.from_minute, r.to_minute);
    }
}

/// The per-feature lines of one game hour. Called with the `ENGINE` guard
/// held (`main_thread_tick` → `car_step_hourly`): nothing reached from here
/// may lock `ENGINE` again (the mutex is not re-entrant; the micro-step
/// line did, and the game's main thread hung at the first hourly line of
/// run MC on `929db5e`). What a line needs from the session comes from
/// `st` or from an atomic the install path published.
fn log_feature_hours(st: &mut EngineState, from: u32, to: u32) {
    log_probe_hour(st, from, to);
    log_alt_hour(st, from, to);
    log_fast_step_hour(st, from, to);
    log_leader_credit_hour(st, from, to);
    log_horizon_hour(st, from, to);
    log_crossing_hour(st, from, to);
    log_lookahead_hour(st, from, to);
    log_head_release_hour(st, from, to);
    log_delay_hour(st, from, to);
    log_census_hour(st, from, to);
    log_class_hour(st, from, to);
    log_micro_hour(st, from, to);
    log_late_hour(st, from, to);
}

/// `true` if the session asked for Phase 3a bus de-clumping (`SC13_BUS_DECLUMP=1`).
fn bus_declump_requested() -> bool {
    ENGINE
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .as_ref()
        .is_some_and(|st| st.session.config().bus_declump)
}

#[cfg(target_arch = "x86")]
fn bus_status() -> BusStatusV1 {
    use crate::bus_dispatch::live::{BUS, BUS_GATE};
    use crate::hooks::HookId;
    BusStatusV1::capture(
        &BUS,
        u32::from(REGISTRY.is_installed(HookId::BusStopDispatch)),
        BUS_GATE.panics(),
    )
}

#[cfg(not(target_arch = "x86"))]
fn bus_status() -> BusStatusV1 {
    use crate::hooks::HookId;
    BusStatusV1 {
        size: core::mem::size_of::<BusStatusV1>() as u32,
        version: 1,
        sites_patched: u32::from(REGISTRY.is_installed(HookId::BusStopDispatch)),
        ..BusStatusV1::default()
    }
}

/// §36.9: one line per vehicle instance seen by the `DtUpdate` hook: frame
/// rate, the `dt` distribution (the car step while `dt < 0.1`), and the
/// engine's own `DtUpdate` and our post-tick work as shares of wall time.
fn log_frame_profile(when: &str) {
    for i in 0..crate::frame_profile::PROFILE_SLOTS {
        let Some(p) = FRAME_PROFILE.snapshot(i) else {
            continue;
        };
        let b = p.bins;
        rlog!(
            "frame_profile ({when}): vehicle {:#x} handler {:#x}{}: {} DtUpdate calls over {:.1} s ({:.1}/s); dt mean {:.4}, max {:.3}; dt bins <0.0125 {} <0.025 {} <0.05 {} <0.1 {} <0.2 {} <0.4 {} <0.8 {} >=0.8 {}; engine DtUpdate {:.3} ms/call ({:.1}% of wall), our post-tick {:.3} ms/call ({:.1}% of wall), cap wait {:.3} ms/call ({:.1}% of wall)",
            p.this,
            p.handler,
            if p.handler == 0x54AB_DF8C {
                " (cartraffic)"
            } else {
                ""
            },
            p.calls,
            p.wall_ms as f64 / 1000.0,
            p.calls_per_s(),
            p.dt_mean(),
            p.dt_max,
            b[0],
            b[1],
            b[2],
            b[3],
            b[4],
            b[5],
            b[6],
            b[7],
            p.engine_ms_per_call(),
            p.engine_share_pct(),
            p.post_ms_per_call(),
            p.post_share_pct(),
            p.wait_ms_per_call(),
            p.wait_share_pct()
        );
    }
    let dropped = FRAME_PROFILE.dropped();
    if dropped > 0 {
        rlog!("frame_profile ({when}): {dropped} calls not recorded");
    }
}

fn log_bus_stats(when: &str) {
    log_bus_declump_stats(when);
    let b = bus_status();
    if b.sites_patched == 0 && b.calls == 0 {
        return;
    }
    rlog!(
        "bus_declump ({when}): sites {}, armed {}, load_aware {}, calls {}, bus {}, promoted {}, kept {}, non_bus {}, overflow {}, gated {}, bypassed {}, errors {}, panics {}",
        b.sites_patched,
        b.enabled,
        b.load_aware,
        b.calls,
        b.bus_calls,
        b.promoted,
        b.kept,
        b.non_bus_skipped,
        b.overflow_departures,
        b.gated,
        b.bypassed,
        b.errors,
        b.panics
    );
}

/// §36.4 city-bus `ScanStop` / `PickNext` de-clump counters (log only).
#[cfg(target_arch = "x86")]
fn log_bus_declump_stats(when: &str) {
    use crate::od_persist::live::OD_RUNTIME;
    let d = OD_RUNTIME.bus_declump_stats();
    if d.scans == 0 && d.steer_overrides == 0 && d.frame_mismatch == 0 && d.errors == 0 {
        return;
    }
    rlog!(
        "bus_declump scan ({when}): armed {}, scans {}, kept {}, clumps redirected {}, pinned rejects {}, target accepts {}, idle accepts {}, no alternative {}, budget drops {}, target drops {}, queued clears {}, steer override {} kept {} unreachable {}, stuck re-plans left to vanilla {} (pins dropped {}), frame mismatch {}, errors {}",
        u32::from(OD_RUNTIME.bus_active()),
        d.scans,
        d.kept,
        d.clumps,
        d.pinned_rejects,
        d.target_accepts,
        d.idle_accepts,
        d.no_alternative,
        d.budget_drops,
        d.target_drops,
        d.queued_clears,
        d.steer_overrides,
        d.steer_kept,
        d.steer_unreachable,
        d.stuck_skips,
        d.stuck_drops,
        d.frame_mismatch,
        d.errors
    );
}

#[cfg(not(target_arch = "x86"))]
fn log_bus_declump_stats(_when: &str) {}

#[cfg(target_arch = "x86")]
fn install_bus_dispatch(resolved: &ResolvedProfile, target: Target<profiles::ResolvedBusDispatch>) {
    use crate::bus_dispatch::live::{BUS, DispatchToWaypointFn, dispatch_to_waypoint_stub};
    use crate::bus_dispatch::{BusDispatchConfig, BusTarget};
    use crate::hooks::HookId;
    if !bus_declump_requested() {
        return;
    }
    let r = match target {
        Some(Ok(r)) => r,
        Some(Err(e)) => {
            rlog!("bus_declump not verified ({e}); buses stay vanilla");
            return;
        }
        None => return,
    };
    let target = BusTarget {
        layout: r.layout,
        car_handler: resolved.profile.car_handler_id,
        vehicle_vtable: resolved.vehicle_vtable,
    };
    let cfg = BusDispatchConfig::load_aware();
    if r.vehicle_vtable != resolved.vehicle_vtable || !BUS.configure(target, cfg) {
        rlog!("bus_declump target mismatch; buses stay vanilla");
        return;
    }
    // Coerce to the exact fn-pointer type: `DispatchToWaypoint`'s verified ABI.
    let stub: DispatchToWaypointFn = dispatch_to_waypoint_stub;
    let replacement = stub as *const () as usize as u32;
    match REGISTRY.install_call_site(
        &mut x86::LivePatcher,
        HookId::BusStopDispatch,
        r.call_site,
        r.original,
        replacement,
    ) {
        Ok(()) => {
            BUS.set_enabled(true);
            rlog!(
                "hooked {} -> stub {replacement:#x} (orig {:#x}); load_aware {}",
                HookId::BusStopDispatch.name(),
                r.original,
                cfg.load_aware
            );
        }
        Err(e) => {
            BUS.clear_state();
            rlog!(
                "bus_declump call site {:#x} install failed ({e:?}); buses stay vanilla",
                r.call_site
            );
        }
    }
}

#[cfg(not(target_arch = "x86"))]
fn install_bus_dispatch(
    _resolved: &ResolvedProfile,
    _target: Target<profiles::ResolvedBusDispatch>,
) {
    // The game is 32-bit; other architectures never hook.
    let _ = bus_declump_requested();
}

/// The session's Phase 3c settings if OD persistence was requested
/// (`SC13_OD_PERSIST=1`): `(mode, shadow, detour ratio)`.
fn od_requested() -> Option<(crate::od_persist::OdMode, bool, f32)> {
    ENGINE
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .as_ref()
        .filter(|st| st.session.config().od_persist)
        .map(|st| {
            let c = st.session.config();
            (c.od_mode, c.od_shadow, c.od_detour_ratio)
        })
}

/// The session's `SC13_OD_STEER` setting (commuter `PickNext` steering;
/// `true` unless OD persistence was requested with `SC13_OD_STEER=0`).
fn od_steer_requested() -> bool {
    ENGINE
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .as_ref()
        .is_none_or(|st| st.session.config().od_steer)
}

use crate::admit::{OD_PICK_HOOKS, OD_SCAN_HOOKS, OD_SELECT_HOOKS};

/// Number of patched Phase 3c call sites (0..=10).
fn od_sites_installed() -> u32 {
    OD_SELECT_HOOKS
        .iter()
        .chain(OD_PICK_HOOKS.iter())
        .chain(OD_SCAN_HOOKS.iter())
        .map(|id| u32::from(REGISTRY.is_installed(*id)))
        .sum()
}

/// `None` while the controller lock is busy.
#[cfg(target_arch = "x86")]
fn od_status() -> Option<OdStatusV1> {
    use crate::od_persist::live::{OD_GATE, OD_RUNTIME};
    OD_RUNTIME.status(od_sites_installed(), OD_GATE.panics())
}

#[cfg(not(target_arch = "x86"))]
fn od_status() -> Option<OdStatusV1> {
    Some(OdStatusV1 {
        size: core::mem::size_of::<OdStatusV1>() as u32,
        version: 2,
        installed_sites: od_sites_installed(),
        ..OdStatusV1::default()
    })
}

/// P0-3 `SelectKey` exit partition (log only; `Sc13OdStatus` v2 unchanged).
#[cfg(target_arch = "x86")]
fn log_od_select_diag(when: &str) {
    use crate::od_persist::live::OD_RUNTIME;
    let d = OD_RUNTIME.select_diag();
    if d.sk_calls == 0 && d.pinned_uturn_kept == 0 && d.probe_skips == 0 {
        return;
    }
    let u = OD_RUNTIME.unclassified_diag();
    rlog!(
        "od_persist select_key ({when}): calls {} = disarmed {} + busy {} + no_roster {} + not_car_or_guard {} + non_commuter {} + unclassified {} (wp+worker {}, wp+carw partial markers {}, wp+carw both markers {}, other {}) + no_target_group {} + unbound {} + errors {} + decided {}; unknown-role keys {}, pinned uturn kept {}, rec92 swaps {} (failed {}), swapped back {} (mismatch {}), failed-spawn cancels {}; ScanStop reserve=0 probes passed through {}",
        d.sk_calls,
        d.bypass_disarmed,
        d.bypass_busy,
        d.bypass_no_roster,
        d.bypass_not_car_or_guard,
        d.bypass_non_commuter,
        d.bypass_unclassified,
        u.wp_with_worker,
        u.wp_car_partial_markers,
        u.wp_car_both_markers,
        u.other,
        d.bypass_no_target_group,
        d.bypass_unbound,
        d.errors,
        d.decided,
        d.unknown_role_keys,
        d.pinned_uturn_kept,
        d.swap_writes,
        d.swap_write_failures,
        d.swap_backs,
        d.swap_back_mismatch,
        d.spawn_cancels,
        d.probe_skips
    );
}

#[cfg(not(target_arch = "x86"))]
fn log_od_select_diag(_when: &str) {}

/// Log-only commuter pin-lifetime counters (not part of `Sc13OdStatus`).
#[cfg(target_arch = "x86")]
fn log_od_pin_lifetime(when: &str) {
    use crate::od_persist::live::OD_RUNTIME;
    let s = OD_RUNTIME.stats_snapshot();
    if s.retarget_drops + s.sweep_clears + s.stuck_skips + s.steer_busy == 0 {
        return;
    }
    rlog!(
        "od_persist pins ({when}): retarget drops {}, swept {}, stuck re-plans left to vanilla {} (pins dropped {}), steer busy (failed open to pool g) {}; active pins {}, bus slots {}",
        s.retarget_drops,
        s.sweep_clears,
        s.stuck_skips,
        s.stuck_drops,
        s.steer_busy,
        OD_RUNTIME.active_od_pins(),
        OD_RUNTIME.active_bus_slots()
    );
}

#[cfg(not(target_arch = "x86"))]
fn log_od_pin_lifetime(_when: &str) {}

fn log_od_stats(when: &str) {
    log_od_select_diag(when);
    log_od_pin_lifetime(when);
    let Some(o) = od_status() else {
        rlog!("od_persist ({when}): controller busy");
        return;
    };
    if o.installed_sites == 0 && o.spawns_seen == 0 && o.panics == 0 {
        return;
    }
    rlog!(
        "od_persist ({when}): sites {}, armed {}, shadow {}, steering {}, mode {}, roster res {} jobs {} out {} ret {} wps {} builds {}, pins {}, spawns {}, outbound {}, return {}, reserve matched {}, filtered {}, steer {}, pick override {} kept {}, full fallbacks {}, pool mismatch {}, unreachable {}, frame mismatch {}, reject drops {}, stale/unmapped {}, oob {}, errors {}, panics {}; shadow pinned {} detour {} m / {} pool-mismatch {} full {}",
        { o.installed_sites },
        { o.enabled },
        { o.shadow },
        { o.steering_sites },
        { o.mode },
        { o.roster_residences },
        { o.roster_workplaces },
        { o.roster_outbound },
        { o.roster_return },
        { o.roster_wp_mapped },
        { o.roster_builds },
        { o.active_pins },
        { o.spawns_seen },
        { o.outbound_pinned },
        { o.return_home_pinned },
        { o.reserve_matched },
        { o.reserve_filtered },
        { o.steer_hits },
        { o.pick_overrides },
        { o.pick_kept },
        { o.full_target_fallbacks },
        { o.pool_mismatch },
        { o.pin_unreachable },
        { o.frame_mismatch },
        { o.reject_budget_drops },
        { o.stale_or_unmapped },
        { o.oob_trans_idx },
        { o.errors },
        { o.panics },
        { o.shadow_pinned },
        { o.shadow_detour_sum_m },
        { o.shadow_detour_count },
        { o.shadow_pool_mismatch },
        { o.shadow_full_target }
    );
}

#[cfg(target_arch = "x86")]
fn install_od_persist(
    resolved: &ResolvedProfile,
    req: &AdmitRequest,
    od_target: Target<profiles::ResolvedOdPersist>,
    steering: Target<profiles::ResolvedOdSteering>,
) {
    use crate::od_persist::live::{
        OD_RUNTIME, SelectKeyFn, pick_next_site_stub, scan_stop_site_stub, select_key_stub,
    };
    use crate::od_persist::{OdLiveTarget, OdMode, OdPersistConfig, OdTransChain};
    // Phase 3c commuter OD persistence and the §36.4 Phase 3a city-bus
    // de-clump share the four ScanStop + four PickNext sites (installed
    // once, whichever feature asked first).
    if !req.od_sites_wanted() {
        return;
    }
    let (mode, ratio) = od_requested().map_or(
        (
            OdMode::default(),
            crate::od_persist::DEFAULT_MAX_DETOUR_RATIO,
        ),
        |(m, _, r)| (m, r),
    );
    let r = match od_target {
        Some(Ok(r)) => r,
        Some(Err(e)) => {
            if req.od_persist {
                rlog!("od_persist not verified ({e}); trips stay vanilla");
            }
            if req.bus_declump {
                rlog!("bus_declump ScanStop/PickNext not verified ({e}); bus stops stay vanilla");
            }
            return;
        }
        None => return,
    };
    // Coerce to the exact fn-pointer types: the verified ABIs.
    let sk: SelectKeyFn = select_key_stub;
    let stubs = admit::OdStubs {
        select_key: sk as *const () as usize as u32,
        // Naked `__thiscall` / `ret 0x24` wrapper (reads `reserve` at the
        // entry `esp + 0x74`, §36.5 [R1]).
        scan_stop: scan_stop_site_stub as *const () as usize as u32,
        pick_next: pick_next_site_stub as *const () as usize as u32,
    };
    let plan = admit::OdInstallPlan {
        req,
        od: &r,
        steering: steering.as_ref(),
        target: OdLiveTarget {
            layout: r.layout,
            car_handler: resolved.profile.car_handler_id,
            vehicle_vtable: resolved.vehicle_vtable,
            chain: OdTransChain::from_bus(&resolved.profile.bus),
        },
        // Pre-allocates every hot-path table (pins, roster, route cache) once.
        cfg: OdPersistConfig {
            mode,
            shadow: req.od_shadow,
            max_detour_ratio: ratio,
            ..OdPersistConfig::default()
        },
        bus_layout: resolved.profile.bus,
        stubs,
    };
    let rep = admit::install_od_sites(
        &REGISTRY,
        &mut x86::LivePatcher,
        &OD_RUNTIME,
        &plan,
        &mut |a| log(a),
    );
    if !req.od_persist || !rep.od_enabled {
        return;
    }
    let pick_steer = od_steer_requested();
    OD_RUNTIME.set_pick_steer(pick_steer);
    if !pick_steer {
        rlog!(
            "od_persist: SC13_OD_STEER=0: commuter PickNext steering OFF (SelectKey pins + ScanStop filter only; ablation)"
        );
    }
    rlog!(
        "hooked {} od_persist sites (SelectKey -> {:#x}{}); mode {}; {} (vanilla until the live roster is built); detour cap x{ratio:.2} / +{} m",
        od_sites_installed(),
        stubs.select_key,
        if rep.hooks_live {
            format!(
                ", PickNext -> {:#x}, ScanStop -> {:#x}",
                stubs.pick_next, stubs.scan_stop
            )
        } else {
            String::new()
        },
        mode.name(),
        if rep.active {
            "ACTIVE: PickNext steering + ScanStop filter"
        } else {
            "SHADOW: pins + detour telemetry only"
        },
        crate::od_persist::DEFAULT_MAX_DETOUR_EXTRA_M
    );
}

#[cfg(not(target_arch = "x86"))]
fn install_od_persist(
    _resolved: &ResolvedProfile,
    _req: &AdmitRequest,
    _od: Target<profiles::ResolvedOdPersist>,
    _steering: Target<profiles::ResolvedOdSteering>,
) {
    // The game is 32-bit; other architectures never hook.
}

/// Main-thread OD upkeep (`this` = the cartraffic vehicle): session mirror
/// (new city / topology), the city's resource IDs, the live-cost feed on
/// pricing passes, and the §34 roster build / rebuild (cold path).
#[cfg(target_arch = "x86")]
fn sync_od_mirror(st: &EngineState, this: u32, priced: bool) {
    use crate::od_persist::live::OD_RUNTIME;
    let commuter = OD_RUNTIME.is_enabled();
    let bus = OD_RUNTIME.bus_active();
    if !(commuter || bus) || !st.session.mirror().is_synced() {
        return;
    }
    let _ = OD_RUNTIME.sync_with_mirror(st.session.mirror());
    // Finished / recycled / re-targeted trips release their pins (and
    // bus slots), so the lock-free fast paths come back once they end.
    let _ = OD_RUNTIME.sweep_pins(&st.mem, this);
    if bus && let Some(e) = OD_RUNTIME.refresh_bus_entries(&st.mem, this) {
        rlog!(
            "bus_declump: city-bus TransportEntry bust1 = {}, bust2 = {}",
            e[0] as i32,
            e[1] as i32
        );
    }
    if priced
        && let Some(v) = st.session.last_view()
        && v.addr == this
    {
        let _ = OD_RUNTIME.update_live_costs(&st.mem, v.extra, v.link_count);
    }
    if !commuter {
        return;
    }
    if let Some(m) = OD_RUNTIME.refresh_cargo_map(&st.mem, this) {
        rlog!(
            "od_persist: cargo simworkerw1..3 = {:?}, carw1..3 = {:?}, return markers = {:?}",
            m.outbound_workers,
            m.car_tiers,
            m.return_markers
        );
    }
    match OD_RUNTIME.maintain_roster(&st.mem, this) {
        Some(Ok(r)) => rlog!(
            "od_persist roster ({} at game minute {}, built in {} us): {} residences, {} workplaces, {} car waypoints mapped, {} outbound + {} return bindings, {} workers matched, {} unmatched (detour cap); pools job {} res {} mixed {} other {} empty {}; groups out {:?} ret {:?} (+{} seeded, {} dropped); roles_stale hits {} (stale rebuilds {})",
            r.trigger.name(),
            r.game_minute.map_or(-1, i64::from),
            r.build_micros,
            r.residences,
            r.workplaces,
            r.wp_mapped,
            r.outbound,
            r.returns,
            r.matched_workers,
            r.unmatched_workers,
            r.pool_roles.job_only,
            r.pool_roles.res_only,
            r.pool_roles.mixed,
            r.pool_roles.other,
            r.pool_roles.empty,
            r.groups_out,
            r.groups_ret,
            r.groups_seeded,
            r.groups_dropped,
            r.roles_stale_hits,
            r.roles_stale_rebuilds
        ),
        Some(Err(e)) => {
            rlog!("od_persist roster build failed ({e:?}); retrying, trips stay vanilla")
        }
        None => {}
    }
    // P0-3: the first SK_TRACE_LEN commuter SelectKey events per roster
    // build (decided / no_target_group / unbound only).
    OD_RUNTIME.drain_sk_trace(|t| {
        rlog!(
            "od_persist select_key: idx={} src={} cargo={:#04x} cands={:?} roles={:?} exit={} decision={:?} target_wp={} detour_m={} roles_stale={}",
            t.trans_idx,
            t.src as i32,
            t.cargo_flags,
            t.cands(),
            t.roles(),
            t.exit.name(),
            t.decision,
            t.target_wp().map_or(-1, |w| w as i64),
            if t.detour_m == u32::MAX {
                -1
            } else {
                i64::from(t.detour_m)
            },
            t.roles_stale
        );
    });
    // The first RET_TRACE_LEN return-trip candidates per roster build
    // (return marker or workplace origin, any exit incl. unclassified).
    OD_RUNTIME.drain_ret_trace(|t| {
        rlog!(
            "od_persist ret_select_key: idx={} src={} cargo={:#04x} cands={:?} roles={:?} exit={} decision={:?} target_wp={} detour_m={} roles_stale={}",
            t.trans_idx,
            t.src as i32,
            t.cargo_flags,
            t.cands(),
            t.roles(),
            t.exit.name(),
            t.decision,
            t.target_wp().map_or(-1, |w| w as i64),
            if t.detour_m == u32::MAX {
                -1
            } else {
                i64::from(t.detour_m)
            },
            t.roles_stale
        );
    });
    // §36.4: the first few pool mismatches per roster build (bounded).
    OD_RUNTIME.drain_pool_mismatch_diags(|d| {
        rlog!(
            "od_persist pool_mismatch: dir={} w={} src={} cands={:?} bind_pools={:?}",
            match d.direction {
                crate::od_persist::TripDirection::Outbound => "out",
                crate::od_persist::TripDirection::ReturnHome => "ret",
            },
            d.wealth.index() + 1,
            d.source_unit,
            d.cands(),
            d.bind_pools()
        );
    });
}

#[cfg(not(target_arch = "x86"))]
fn sync_od_mirror(_st: &EngineState, _this: u32, _priced: bool) {}

#[cfg(target_arch = "x86")]
fn install_penalty_hook(
    _resolved: &ResolvedProfile,
    target: Target<profiles::ResolvedPenaltyWriter>,
) {
    use crate::hooks::HookId;
    if !penalty_hook_requested() {
        return;
    }
    let pw = match target {
        Some(Ok(pw)) => pw,
        Some(Err(e)) => {
            rlog!("slot-63 hook not verified ({e}); keeping post-DtUpdate writer");
            return;
        }
        None => return,
    };
    // Coerce to the exact fn-pointer type matching the verified `ret N`.
    let replacement = match pw.stack_arg_bytes {
        0 => {
            let hook: x86::PenaltyWriterFn0 = x86::penalty_writer_hook0;
            hook as *const () as usize as u32
        }
        4 => {
            let hook: x86::PenaltyWriterFn4 = x86::penalty_writer_hook4;
            hook as *const () as usize as u32
        }
        n => {
            rlog!("slot-63 hook ABI ret {n} unsupported; keeping post-DtUpdate writer");
            return;
        }
    };
    match REGISTRY.install(
        &mut x86::LivePatcher,
        HookId::VehiclePenaltyWriter,
        pw.slot_addr,
        pw.original,
        replacement,
    ) {
        Ok(()) => {
            if let Some(st) = ENGINE
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .as_mut()
            {
                st.session.set_penalty_hook(Some(pw.layout));
            }
            rlog!(
                "hooked {} at {:#x} (orig {:#x}, ret {})",
                HookId::VehiclePenaltyWriter.name(),
                pw.slot_addr,
                pw.original,
                pw.stack_arg_bytes
            );
        }
        Err(e) => {
            rlog!("slot-63 hook install failed ({e:?}); keeping post-DtUpdate writer");
        }
    }
}

#[cfg(not(target_arch = "x86"))]
fn install_penalty_hook(
    _resolved: &ResolvedProfile,
    _target: Target<profiles::ResolvedPenaltyWriter>,
) {
    // The game is 32-bit; other architectures never hook.
    let _ = penalty_hook_requested();
}

#[cfg(target_arch = "x86")]
fn install_hooks(resolved: &ResolvedProfile) -> Result<(), SdResult> {
    use crate::hooks::HookId;
    // Coerce to the exact fn-pointer type first: the vtable slot must hold a
    // `void __thiscall(this, f32)` with the original's signature.
    let hook: x86::DtUpdateFn = x86::vehicle_dt_update_hook;
    let replacement = hook as *const () as usize as u32;
    let mut patcher = x86::LivePatcher;
    match REGISTRY.install(
        &mut patcher,
        HookId::VehicleDtUpdate,
        resolved.dt_update_slot_addr,
        resolved.dt_update_original,
        replacement,
    ) {
        Ok(()) => {
            rlog!(
                "hooked {} at {:#x}",
                HookId::VehicleDtUpdate.name(),
                resolved.dt_update_slot_addr
            );
            Ok(())
        }
        Err(e) => {
            rlog!("hook install failed ({e:?}); staying vanilla");
            Err(SdResult::CONFLICT)
        }
    }
}

#[cfg(not(target_arch = "x86"))]
fn install_hooks(_resolved: &ResolvedProfile) -> Result<(), SdResult> {
    // The game is 32-bit; other architectures never hook.
    Err(SdResult::DENIED)
}

fn pin_module() -> bool {
    use windows_sys::Win32::System::LibraryLoader::{
        GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_PIN, GetModuleHandleExW,
    };
    let mut module = core::ptr::null_mut();
    let anchor: *const KillSwitch = &raw const KILL;
    // SAFETY: FROM_ADDRESS interprets the name as an address inside this
    // module; `module` is a valid out pointer.
    unsafe {
        GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_PIN,
            anchor.cast(),
            &mut module,
        ) != 0
    }
}

/// `SdQuiesce`: trip the kill switch (sticky `Shutdown`) and stop new work.
/// Idempotent and non-blocking.
///
/// # Safety
/// Host contract.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn SdQuiesce(owner: SdHandle) -> SdResult {
    guarded(|| match LIFECYCLE.try_lock() {
        Ok(mut lc) => lc.quiesce(owner, signal_shutdown),
        Err(TryLockError::Poisoned(p)) => p.into_inner().quiesce(owner, signal_shutdown),
        Err(TryLockError::WouldBlock) => {
            // Another export holds the lifecycle lock (e.g. prepare hashing
            // the exe). Never block: stop work now, let the host retry.
            signal_shutdown();
            SdResult::BUSY
        }
    })
}

/// Non-blocking shutdown signal: atomics only.
pub fn signal_shutdown() {
    KILL.trip(TripReason::Shutdown);
    // Retail 2.0 clamp and single-call frames at once (atomic stores; the
    // main tick restores the live speed).
    SPEED_CAP_F32.reset();
    SPEED_SUBSTEP.disarm();
    // Every slot-37 call passes through from now on.
    CAR_STEP.disarm();
    // Every vehicle `DtUpdate` is one bit-exact call from now on.
    VEHICLE_SPLIT.disarm();
    // No frame waits from now on.
    FRAME_CAP.disarm();
    // §36.19: every memo front end passes through from now on.
    crate::fast_step::scope().disarm();
    // §36.21: the leader-gap stub returns the original's result from now on.
    crate::leader_credit::scope().disarm();
    // §36.23: the horizon stubs keep the game's horizon from now on.
    crate::horizon::scope().disarm();
    crate::crossing::scope().disarm();
    crate::lookahead::scope().disarm();
    // §36.37: the walk stubs pass through from now on.
    crate::head_release::scope().disarm();
    // §36.41: the delay-count stubs pass through from now on.
    crate::delay_count::live_state().disarm();
    // §36.58: the census bodies pass through from now on.
    crate::decision_census::disarm();
    // §36.59: the class-time bodies count nothing from now on.
    crate::class_time::disarm();
    // §36.42: the micro step's callee and R2 pass through from now on.
    crate::micro_step::live_state().disarm();
    // §36.43: the box loop answers as the game from now on.
    crate::late_admission::disarm();
}

/// `SdDrain`: confirm no hook body runs, restore the vtable, free state.
/// Returns `BUSY` (module stays loaded) while work is in flight or the main
/// thread has not yet restored vanilla penalties.
///
/// # Safety
/// Host contract.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn SdDrain(owner: SdHandle) -> SdResult {
    guarded(|| {
        let mut lc = LIFECYCLE.lock().unwrap_or_else(PoisonError::into_inner);
        lc.drain(owner, drain_work)
    })
}

fn drain_work() -> Result<(), SdResult> {
    if GATE.in_flight() > 0
        || PIPE_SUBSTEP_GATE.in_flight() > 0
        || CAR_STEP_GATE.in_flight() > 0
        || VEHICLE_SPLIT_GATE.in_flight() > 0
        || hyst_in_flight() > 0
        || lane_in_flight() > 0
        || bus_in_flight() > 0
        || od_in_flight() > 0
    {
        return Err(SdResult::BUSY);
    }
    // Give the main thread one tick to zero our penalties, but only while the
    // simulation is actually ticking (paused / menu: proceed; leftovers are
    // non-negative and vanish on city reload).
    let restore_pending = RESTORED_EPOCH.load(Ordering::Acquire) != KILL.epoch();
    let last = LAST_HOOK_MS.load(Ordering::Acquire);
    if restore_pending && last != 0 && now_ms().saturating_sub(last) < 2000 {
        return Err(SdResult::BUSY);
    }
    log_hyst_stats("drain");
    log_lane_stats("drain");
    log_bus_stats("drain");
    log_od_stats("drain");
    log_speed_stats("drain");
    log_step_fix(true);
    CAR_STEP.disarm();
    log_car_step_stats("drain");
    log_alt_stats("drain");
    VEHICLE_SPLIT.disarm();
    log_vehicle_split_stats("drain");
    FRAME_CAP.disarm();
    log_frame_cap_stats("drain");
    crate::fast_step::scope().disarm();
    log_fast_step_stats("drain");
    crate::leader_credit::scope().disarm();
    log_leader_credit_stats("drain");
    crate::horizon::scope().disarm();
    log_horizon_stats("drain");
    crate::crossing::scope().disarm();
    log_crossing_stats("drain");
    crate::lookahead::scope().disarm();
    log_lookahead_stats("drain");
    crate::head_release::scope().disarm();
    log_head_release_stats("drain");
    crate::delay_count::live_state().disarm();
    log_delay_stats("drain");
    crate::decision_census::disarm();
    log_census_stats("drain");
    crate::class_time::disarm();
    log_class_stats("drain");
    crate::micro_step::live_state().disarm();
    log_micro_stats("drain");
    crate::late_admission::disarm();
    log_late_stats("drain");
    // §36.27: every frame ON from now on (after the lines that print by
    // phase).
    crate::alt_block::ALT.unbind();
    log_frame_profile("drain");
    FRAME_PROFILE.reset();
    if let Ok(e) = ENGINE.try_lock()
        && let Some(st) = e.as_ref()
    {
        log_stopline_stats(&st.session, "drain");
    }
    uninstall_hooks();
    match ENGINE.try_lock() {
        Ok(mut e) => *e = None,
        Err(TryLockError::Poisoned(p)) => *p.into_inner() = None,
        Err(TryLockError::WouldBlock) => return Err(SdResult::BUSY),
    }
    // No worker threads in Milestone 2a (the BPR writer runs on the main
    // thread); the Phase 3 solver bridge is joined here.
    rlog!(
        "drained (panics {}, kill trips {})",
        GATE.panics(),
        KILL.trips()
    );
    Ok(())
}

#[cfg(target_arch = "x86")]
fn hyst_in_flight() -> u32 {
    crate::hyst_replan::live::HYST_GATE.in_flight()
}

#[cfg(not(target_arch = "x86"))]
fn hyst_in_flight() -> u32 {
    0
}

#[cfg(target_arch = "x86")]
fn lane_in_flight() -> u32 {
    crate::lane_opt::live::LANE_GATE.in_flight()
}

#[cfg(not(target_arch = "x86"))]
fn lane_in_flight() -> u32 {
    0
}

#[cfg(target_arch = "x86")]
fn bus_in_flight() -> u32 {
    crate::bus_dispatch::live::BUS_GATE.in_flight()
}

#[cfg(not(target_arch = "x86"))]
fn bus_in_flight() -> u32 {
    0
}

#[cfg(target_arch = "x86")]
fn od_in_flight() -> u32 {
    crate::od_persist::live::OD_GATE.in_flight()
}

#[cfg(not(target_arch = "x86"))]
fn od_in_flight() -> u32 {
    0
}

#[cfg(target_arch = "x86")]
fn uninstall_hooks() {
    // Retail 2.0 Cheetah before the operands go back to `0xCF850C`.
    reset_speed_mod_for_drain();
    // Disarm first (the stubs keep calling vanilla `ShiftRefill` /
    // `DispatchToWaypoint`; the entry-lane detour keeps returning vanilla
    // through the trampoline).
    crate::hyst_replan::live::HYST.set_enabled(false);
    crate::lane_opt::live::LANE.set_enabled(false);
    crate::bus_dispatch::live::BUS.set_enabled(false);
    crate::od_persist::live::OD_RUNTIME.set_enabled(false);
    crate::od_persist::live::OD_RUNTIME.disarm_bus();
    CAR_STEP.disarm();
    crate::substep_skip::clear_active();
    VEHICLE_SPLIT.unbind();
    FRAME_CAP.unbind();
    // §36.19: the memo front ends pass through before their entries go.
    crate::fast_step::scope().disarm();
    // §36.21: the leader-gap stub returns the original's result before the
    // site goes back (restored with the rest, newest first).
    crate::leader_credit::scope().disarm();
    // §36.23: the horizon stubs keep the game's horizon before the sites go
    // back (restored with the rest, newest first).
    crate::horizon::scope().disarm();
    crate::crossing::scope().disarm();
    crate::lookahead::scope().disarm();
    // §36.37: the walk stubs pass through before the sites go back.
    crate::head_release::scope().disarm();
    // §36.41: likewise the delay-count stubs (§36.42: and the micro step).
    crate::delay_count::live_state().disarm();
    crate::decision_census::disarm();
    crate::class_time::disarm();
    crate::micro_step::live_state().disarm();
    crate::late_admission::disarm();
    let r = REGISTRY.uninstall_all(&mut x86::LivePatcher);
    reset_fast_step();
    reset_leader_credit();
    reset_horizon();
    reset_crossing();
    reset_lookahead();
    reset_head_release();
    reset_delay();
    reset_census();
    reset_class_time();
    reset_micro();
    reset_late();
    // §36.17: the sub-step sites are restored above (before slot 37).
    crate::substep_skip::SUBSTEP.unbind();
    // §36.32: the instruments' sites went back with them.
    crate::substep_probe::PROBE.unbind();
    crate::substep_probe::STATS.reset();
    // §36.33: likewise the two-rate sites.
    crate::two_rate::unbind();
    crate::two_rate::STATS.reset();
    // §36.40: and the sleep sites.
    crate::car_sleep::unbind();
    crate::car_sleep::STATS.reset();
    // §36.35: the default walk again.
    crate::substep_probe::WALK.store(crate::substep_probe::WALK_FAST, Ordering::Release);
    // §36.34: no pad from now on (slot 37 went back above).
    crate::car_pad::unbind();
    crate::car_pad::STATS.reset();
    CAR_STEP.stats.reset();
    CAR_STEP.budget.bind(None);
    CAR_STEP.budget.bind_floor(None, 0, false);
    CAR_STEP.bind_extra(0);
    VEHICLE_SPLIT.stats.reset();
    FRAME_CAP.stats.reset();
    crate::bus_dispatch::live::BUS.clear_state();
    crate::od_persist::live::OD_RUNTIME.clear_state();
    VETO_STATE.store(VETO_NONE, Ordering::Release);
    crate::lane_opt::live::LANE.stats.set_veto_patched(false);
    if r.restored + r.abandoned > 0 {
        rlog!(
            "unhooked: restored {}, abandoned {}",
            r.restored,
            r.abandoned
        );
    }
}

#[cfg(not(target_arch = "x86"))]
fn uninstall_hooks() {
    let _ = &REGISTRY;
    reset_speed_mod_for_drain();
    CAR_STEP.disarm();
    CAR_STEP.stats.reset();
    CAR_STEP.budget.bind(None);
    CAR_STEP.budget.bind_floor(None, 0, false);
    CAR_STEP.bind_extra(0);
    VEHICLE_SPLIT.unbind();
    VEHICLE_SPLIT.stats.reset();
    FRAME_CAP.unbind();
    FRAME_CAP.stats.reset();
    reset_fast_step();
    reset_leader_credit();
    reset_horizon();
    reset_crossing();
    reset_lookahead();
    reset_head_release();
    reset_delay();
    reset_census();
    reset_class_time();
    reset_micro();
    reset_late();
}

/// §36.19: forgets the identity, the totals and the installed modes
/// (after the entries are restored).
fn reset_fast_step() {
    crate::fast_step::scope().disarm();
    crate::fast_step::IDENT.unbind();
    crate::fast_step::STATS.reset();
    crate::fast_step::FP_WATCH.reset();
    for c in &crate::fast_step::INSTALLED {
        c.store(0, Ordering::Release);
    }
    FAST_AGENT_LOGGED.store(0, Ordering::Relaxed);
    FAST_CURVE_LOGGED.store(0, Ordering::Relaxed);
}

// ---------------------------------------------------------------------------
// Diagnostics export (dev loader / future Simoder-MCP). Not part of the
// Simoder ABI; read-only and non-blocking.

/// `Sc13RuntimeStatus` output, version 1 (`#[repr(C, packed(4))]`, 108 bytes).
#[repr(C, packed(4))]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RuntimeStatusV1 {
    /// `size_of::<RuntimeStatusV1>()`.
    pub size: u32,
    /// 1.
    pub version: u32,
    /// `SdLifecycleState` value (`u32::MAX` if the lifecycle lock was busy).
    pub lifecycle: u32,
    /// 0 = armed, else `TripReason` (1 manual, 2 fault, 3 panic, 4 shutdown).
    pub kill_reason: u32,
    /// Kill-switch trips.
    pub kill_trips: u32,
    /// Panics caught by the hook gate.
    pub panics: u32,
    /// Hook entries (all three vehicle transports).
    pub hook_calls: u64,
    /// Pricing passes that wrote.
    pub pricing_ticks: u64,
    /// Re-apply passes.
    pub reapplied: u64,
    /// Entries written by re-apply passes.
    pub reapply_writes: u64,
    /// Entries vanilla changed after our write.
    pub foreign: u64,
    /// Hook calls for drone / boat transports (passed through).
    pub other_instances: u64,
    /// Failed ticks.
    pub errors: u64,
    /// City loads seen.
    pub cities: u32,
    /// Mirrored engine links.
    pub links: u32,
    /// Last pricing pass: entries written.
    pub last_written: u32,
    /// Last pricing pass: link directions with a penalty.
    pub last_nonzero: u32,
    /// Last pricing pass: largest penalty (metres).
    pub last_max_penalty: f32,
    /// Last pricing pass: sum of penalties (metres).
    pub last_sum_penalty: f32,
    /// 1 if the engine lock was busy (engine fields are stale / zero).
    pub engine_busy: u32,
}

const _: () = assert!(core::mem::size_of::<RuntimeStatusV1>() == 108);

/// Fills `out` (caller-owned, `size` bytes) with a status snapshot. Never
/// blocks: busy locks are reported, not waited for.
///
/// # Safety
/// `out` must be null or point to `size` writable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn Sc13RuntimeStatus(out: *mut RuntimeStatusV1, size: u32) -> SdResult {
    guarded(|| {
        if out.is_null() {
            return SdResult::INVALID;
        }
        if (size as usize) < core::mem::size_of::<RuntimeStatusV1>() {
            return SdResult::BUFFER_SMALL;
        }
        let mut s = RuntimeStatusV1 {
            size: core::mem::size_of::<RuntimeStatusV1>() as u32,
            version: 1,
            lifecycle: LIFECYCLE
                .try_lock()
                .map_or(u32::MAX, |l| l.phase().to_sd().0),
            kill_reason: KILL.reason().map_or(0, |r| r as u32),
            kill_trips: KILL.trips(),
            panics: GATE.panics(),
            hook_calls: GATE.calls(),
            ..RuntimeStatusV1::default()
        };
        match ENGINE.try_lock() {
            Ok(e) => {
                if let Some(st) = e.as_ref() {
                    let x = st.session.stats();
                    s.pricing_ticks = x.ticks;
                    s.reapplied = x.reapplied;
                    s.reapply_writes = x.reapply_writes;
                    s.foreign = x.foreign;
                    s.other_instances = x.other_instances;
                    s.errors = x.errors;
                    s.cities = x.cities;
                    s.links = st.session.mirror().link_count();
                    s.last_written = x.last.written;
                    s.last_nonzero = x.last.nonzero;
                    s.last_max_penalty = x.last.max_penalty;
                    s.last_sum_penalty = x.last.sum_penalty;
                }
            }
            Err(_) => s.engine_busy = 1,
        }
        // SAFETY: non-null, at least size_of bytes (checked); unaligned write
        // because the caller's buffer only promises bytes.
        unsafe { core::ptr::write_unaligned(out, s) };
        SdResult::OK
    })
}

/// Fills `out` (caller-owned, `size` bytes) with the v4.2a hysteresis hook's
/// settings and counters (lock-free atomics; never blocks).
///
/// # Safety
/// `out` must be null or point to `size` writable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn Sc13HystStatus(out: *mut HystStatusV1, size: u32) -> SdResult {
    guarded(|| {
        if out.is_null() {
            return SdResult::INVALID;
        }
        if (size as usize) < core::mem::size_of::<HystStatusV1>() {
            return SdResult::BUFFER_SMALL;
        }
        let s = hyst_status();
        // SAFETY: non-null, at least size_of bytes (checked); unaligned write.
        unsafe { core::ptr::write_unaligned(out, s) };
        SdResult::OK
    })
}

/// Fills `out` (caller-owned, `size` bytes) with the v4.2b §30 stop-line
/// nudge settings and counters. Never blocks: `BUSY` while the engine lock
/// is held (retry), `NOT_READY` before `SdPrepare` / after `SdDrain`.
///
/// # Safety
/// `out` must be null or point to `size` writable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn Sc13StopLineStatus(out: *mut StopLineStatusV1, size: u32) -> SdResult {
    guarded(|| {
        if out.is_null() {
            return SdResult::INVALID;
        }
        if (size as usize) < core::mem::size_of::<StopLineStatusV1>() {
            return SdResult::BUFFER_SMALL;
        }
        let s = match ENGINE.try_lock() {
            Ok(e) => match e.as_ref() {
                Some(st) => stopline_status(&st.session),
                None => return SdResult::NOT_READY,
            },
            Err(_) => return SdResult::BUSY,
        };
        // SAFETY: non-null, at least size_of bytes (checked); unaligned write.
        unsafe { core::ptr::write_unaligned(out, s) };
        SdResult::OK
    })
}

/// Fills `out` (caller-owned, `size` bytes) with the v4.2b `lane_opt`
/// settings and counters (lock-free atomics plus one table scan; never
/// blocks).
///
/// # Safety
/// `out` must be null or point to `size` writable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn Sc13LaneOptStatus(out: *mut LaneOptStatusV1, size: u32) -> SdResult {
    guarded(|| {
        if out.is_null() {
            return SdResult::INVALID;
        }
        if (size as usize) < core::mem::size_of::<LaneOptStatusV1>() {
            return SdResult::BUFFER_SMALL;
        }
        let s = lane_status();
        // SAFETY: non-null, at least size_of bytes (checked); unaligned write.
        unsafe { core::ptr::write_unaligned(out, s) };
        SdResult::OK
    })
}

/// Fills `out` (caller-owned, `size` bytes) with the Phase 3a bus de-clumping
/// hook's settings and counters (lock-free atomics; never blocks).
///
/// # Safety
/// `out` must be null or point to `size` writable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn Sc13BusStatus(out: *mut BusStatusV1, size: u32) -> SdResult {
    guarded(|| {
        if out.is_null() {
            return SdResult::INVALID;
        }
        if (size as usize) < core::mem::size_of::<BusStatusV1>() {
            return SdResult::BUFFER_SMALL;
        }
        let s = bus_status();
        // SAFETY: non-null, at least size_of bytes (checked); unaligned write.
        unsafe { core::ptr::write_unaligned(out, s) };
        SdResult::OK
    })
}

/// Fills `out` (caller-owned, `size` bytes) with the Phase 3c OD
/// persistence counters: `Sc13OdStatus` v2 (232 bytes, `<6I11Q8I11Q`) when
/// `size >= 232`, else the v1 prefix (112 bytes, `<6I11Q`, `version = 1`).
/// Never blocks: `BUSY` while a hook holds the controller lock.
///
/// # Safety
/// `out` must be null or point to `size` writable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn Sc13OdStatus(out: *mut OdStatusV1, size: u32) -> SdResult {
    guarded(|| {
        if out.is_null() {
            return SdResult::INVALID;
        }
        let want = (size as usize).min(core::mem::size_of::<OdStatusV1>());
        if want < crate::od_persist::OD_STATUS_V1_SIZE {
            return SdResult::BUFFER_SMALL;
        }
        let Some(s) = od_status() else {
            return SdResult::BUSY;
        };
        // SAFETY: non-null and `size >= want` writable bytes (caller
        // contract); byte slice, no alignment requirement.
        let buf = unsafe { core::slice::from_raw_parts_mut(out.cast::<u8>(), want) };
        match s.write_to(buf) {
            Some(_) => SdResult::OK,
            None => SdResult::BUFFER_SMALL,
        }
    })
}

// ---------------------------------------------------------------------------
// Main-thread tick (called from the hook, inside the panic barrier).

fn main_thread_tick(this: u32, dt: f32, tripped: bool, game_fp: (u32, u16)) {
    LAST_HOOK_MS.store(now_ms(), Ordering::Release);
    sync_lane_veto(tripped || KILL.is_tripped());
    log_fast_step_pending();
    let mut guard = match ENGINE.try_lock() {
        Ok(g) => g,
        // Poisoned (a previous tick panicked) or drain in progress: vanilla.
        Err(_) => return,
    };
    let Some(st) = guard.as_mut() else {
        RESTORED_EPOCH.store(KILL.epoch(), Ordering::Release);
        return;
    };
    st.mem.begin_tick();
    poll_hotkey(st);
    sync_speed_mod(st, tripped || KILL.is_tripped());
    car_step_hourly(st, this);
    if tripped || KILL.is_tripped() {
        let epoch = KILL.epoch();
        match st.session.on_tripped(&mut st.mem, this, epoch) {
            TrippedOutcome::NotCars => {}
            TrippedOutcome::Done => RESTORED_EPOCH.store(epoch, Ordering::Release),
            TrippedOutcome::Restored(r) => {
                let x = st.session.stats();
                let sr = x.last_signal_restore;
                rlog!(
                    "kill switch ({:?}): restored {} penalties (left {}), signals restored {} (left {}, gw {}, gapouts {}, spill {}, wave {}, serr {})",
                    KILL.reason(),
                    r.zeroed,
                    r.left,
                    sr.restored,
                    sr.left,
                    x.signal_green_writes,
                    x.signal_gap_outs,
                    x.signal_spillback_throttles,
                    x.signal_green_wave_nudges,
                    x.signal_errors
                );
                RESTORED_EPOCH.store(epoch, Ordering::Release);
                log_kill_stats(st);
            }
        }
        return;
    }
    let outcome = tick_session(st, this, dt, game_fp);
    // Drone / boat `DtUpdate`s (and faults) never feed the OD upkeep: they
    // would burn the cargo / bus-entry retry budgets on a foreign vehicle.
    if !matches!(outcome, TickOutcome::NotCars | TickOutcome::Fault(_)) {
        sync_od_mirror(st, this, matches!(outcome, TickOutcome::Wrote { .. }));
    }
    match outcome {
        TickOutcome::Fault(e) => {
            KILL.trip(TripReason::Fault);
            rlog!("engine layout check failed repeatedly ({e:?}); kill switch tripped");
        }
        TickOutcome::Wrote { report, .. } => {
            let x = st.session.stats();
            let cities = x.cities;
            if cities != st.logged_city {
                st.logged_city = cities;
                rlog!(
                    "city #{cities}: {} links ({} bridges), {} priced, {} written, {} signals (gw {}, gapouts {})",
                    st.session.mirror().link_count(),
                    st.session.mirror().bridge_count(),
                    report.priced,
                    report.written,
                    x.last_signal.signalised,
                    x.last_signal.green_writes,
                    x.last_signal.gap_outs
                );
            }
        }
        TickOutcome::NotCars
        | TickOutcome::Waiting
        | TickOutcome::Reapplied(_)
        | TickOutcome::Skipped(_) => {}
    }
}

/// The whole-run lines at the kill switch. Called with the `ENGINE` guard
/// held (`main_thread_tick`): nothing reached from here may lock `ENGINE`
/// again (see [`log_feature_hours`]).
fn log_kill_stats(st: &EngineState) {
    log_hyst_stats("kill switch");
    log_lane_stats("kill switch");
    log_bus_stats("kill switch");
    log_od_stats("kill switch");
    log_speed_stats("kill switch");
    log_car_step_stats("kill switch");
    log_alt_stats("kill switch");
    log_vehicle_split_stats("kill switch");
    log_frame_cap_stats("kill switch");
    log_fast_step_stats("kill switch");
    log_leader_credit_stats("kill switch");
    log_horizon_stats("kill switch");
    log_crossing_stats("kill switch");
    log_lookahead_stats("kill switch");
    log_head_release_stats("kill switch");
    log_delay_stats("kill switch");
    log_census_stats("kill switch");
    log_class_stats("kill switch");
    log_micro_stats("kill switch");
    log_late_stats("kill switch");
    log_stopline_stats(&st.session, "kill switch");
}

/// Armed session tick; with the stop-line nudge armed, game-function access
/// runs under the game's FP environment `game_fp`.
#[cfg(target_arch = "x86")]
fn tick_session(st: &mut EngineState, this: u32, dt: f32, game_fp: (u32, u16)) -> TickOutcome {
    use crate::hyst_replan::live::{HYST, LiveEngine};
    match HYST.target() {
        Some(t) if st.session.stopline_armed() => {
            let mut eng = LiveEngine::new(t, game_fp);
            // Phase 3c: pinned trips are nudged on their target field.
            let mem = InProcessMemory::new();
            let mut steer = crate::od_persist::OdSteer {
                shared: &crate::od_persist::live::OD_RUNTIME,
                mem: &mem,
                tripped: KILL.is_tripped(),
            };
            st.session
                .on_tick_with_steer(&mut st.mem, this, dt, Some(&mut eng), &mut steer)
        }
        _ => st.session.on_tick(&mut st.mem, this, dt),
    }
}

#[cfg(not(target_arch = "x86"))]
fn tick_session(st: &mut EngineState, this: u32, dt: f32, _game_fp: (u32, u16)) -> TickOutcome {
    st.session.on_tick(&mut st.mem, this, dt)
}

/// Slot-63 hook body (called right after the original `0x7210B0`, inside
/// the panic barrier). Tripped: nothing to do, the original just wrote
/// vanilla's values and stamps.
fn penalty_writer_tick(this: u32, tripped: bool) {
    if tripped || KILL.is_tripped() {
        return;
    }
    let Ok(mut guard) = ENGINE.try_lock() else {
        // Poisoned or drain in progress: vanilla.
        return;
    };
    let Some(st) = guard.as_mut() else {
        return;
    };
    st.mem.begin_tick();
    if let PenaltyHookOutcome::Fault(e) = st.session.on_penalty_writer(&mut st.mem, this) {
        KILL.trip(TripReason::Fault);
        rlog!("slot-63 writer failed repeatedly ({e:?}); kill switch tripped");
    }
}

fn poll_hotkey(st: &mut EngineState) {
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::{GetAsyncKeyState, VK_CONTROL, VK_SHIFT};
    let down = |vk: i32| {
        // SAFETY: no preconditions.
        (unsafe { GetAsyncKeyState(vk) } as u16) & 0x8000 != 0
    };
    let pressed = down(HOTKEY_VK) && down(i32::from(VK_CONTROL)) && down(i32::from(VK_SHIFT));
    if pressed && !st.hotkey_down {
        let now_tripped = KILL.toggle_manual();
        rlog!(
            "hotkey: kill switch {}",
            if now_tripped { "TRIPPED" } else { "re-armed" }
        );
    }
    st.hotkey_down = pressed;
}

// ---------------------------------------------------------------------------
// x86-only: the `__thiscall` hook and the live vtable patcher.

#[cfg(target_arch = "x86")]
mod x86 {
    use core::ffi::c_void;
    use core::sync::atomic::{AtomicU32, Ordering};

    use core::sync::atomic::AtomicU64;

    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE, PAGE_EXECUTE_READ,
        PAGE_EXECUTE_READWRITE, PAGE_EXECUTE_WRITECOPY, PAGE_GUARD, PAGE_NOACCESS,
        PAGE_PROTECTION_FLAGS, PAGE_READWRITE, VirtualAlloc, VirtualProtect, VirtualQuery,
    };
    use windows_sys::Win32::System::Threading::{FlushProcessWriteBuffers, GetCurrentProcess};

    use super::{
        CAR_STEP_GATE, GATE, KILL, PIPE_SUBSTEP_GATE, REGISTRY, VEHICLE_SPLIT_GATE,
        main_thread_tick, penalty_writer_tick,
    };
    use crate::car_step::{BudgetedPlan, CAR_STEP, CallTimes, CarStepCalls, PassReason, PlanKind};
    use crate::frame_cap::{FRAME_CAP, StdPaceClock};
    use crate::hooks::{
        FpEnvGuard, HookId, Outcome, SlotPatcher, TRAMPOLINE_LEN, read_fp_env,
        rel32_fits_atomic_block,
    };
    use crate::memory::live::InProcessMemory;
    use crate::speed_mod::{PipeRrCalls, PipeStepPlan, SPEED_SUBSTEP};
    use crate::substep_skip::{SKIP_ACTIVE, SUBSTEP, SkipGroup};
    use crate::vehicle_split::{SplitPass, VEHICLE_SPLIT, VehicleSplitPlan, VehicleUpdateCalls};

    /// `void __thiscall cTransportVehicle::DtUpdate(float dt)`.
    pub type DtUpdateFn = unsafe extern "thiscall" fn(this: *mut c_void, dt: f32);

    /// Replacement for `cTransportVehicle` vtable slot 8
    /// (`void __thiscall DtUpdate(float dt)`, `ret 4` pinned by the profile).
    ///
    /// Always calls the original first with the untouched `this` and `dt`,
    /// then runs our post-tick work behind the panic barrier and the FP
    /// guard. Post-call because vanilla rewrites the extra-cost vectors
    /// inside `DtUpdate` (slot 37); see `session` docs.
    ///
    /// §36.11 (`SC13_VEHICLE_UPDATE_SPLIT`, only once a `k` is bound;
    /// otherwise the path is exactly the one above): the plan
    /// ([`crate::vehicle_split::VehicleSplit::plan`]: handler ID and vtable
    /// of `this` read through a fresh fail-closed [`InProcessMemory`], kill
    /// switch, arm, pieces) runs behind [`VEHICLE_SPLIT_GATE`] and
    /// [`FpEnvGuard`]; then, outside it under the game's own FP
    /// environment, [`VehicleSplitPlan::run`] calls the original once with
    /// the bit-exact `dt` or `k` times with the pieces. The frame profile
    /// still records one frame per hook call, its engine time covering
    /// every original call, and the post-tick work runs once, after the
    /// last call, with the frame's `dt`.
    ///
    /// §36.12 (`SC13_FRAME_CAP_FPS`, only once a period is bound; otherwise
    /// one atomic load): after the post-tick work, outside every gate,
    /// [`crate::frame_cap::FrameCap::on_frame`] waits for the cartraffic
    /// instance only (the handler ID read above through the fail-closed
    /// reader; `0` = unreadable, no wait) until the target period has
    /// passed since the previous cartraffic frame. The wait is recorded as
    /// its own frame profile bucket, not as engine or post-tick time.
    pub unsafe extern "thiscall" fn vehicle_dt_update_hook(this: *mut c_void, dt: f32) {
        // A new engine tick: every hook's per-thread `VirtualQuery` cache
        // is dropped before the engine reaches any hooked call site.
        crate::memory::live::begin_hook_tick();
        // §36.27: the phase of this frame, once, before anything of ours
        // runs inside it (one atomic load without alternation).
        crate::alt_block::live::frame_begin(this as usize as u32);
        // §36.19: the memos are active only around the cartraffic original.
        let fast = crate::fast_step::live::frame_begin(
            this as usize as u32,
            REGISTRY.is_installed(HookId::VehicleCarStep),
        );
        // §36.21: the leader credit, likewise (one atomic load when off).
        let leader = crate::leader_credit::live::frame_begin(this as usize as u32);
        // §36.23: the horizon stubs, likewise (one atomic load when off).
        let horizon = crate::horizon::live::frame_begin(this as usize as u32);
        let crossing = crate::crossing::live::frame_begin(this as usize as u32);
        // §36.46 C: the look-ahead probe, likewise (one atomic load when off).
        let look = crate::lookahead::live::frame_begin(this as usize as u32);
        // §36.37: the walk stubs, likewise (one atomic load when off).
        let head = crate::head_release::live::frame_begin(this as usize as u32);
        // §36.41: the delay-count stubs, likewise (one atomic load when off).
        let delay = crate::delay_count::live::frame_begin(this as usize as u32);
        let split = VEHICLE_SPLIT.configured();
        let mut plan = VehicleSplitPlan::pass(false, SplitPass::Gate);
        if split {
            let out = VEHICLE_SPLIT_GATE.dispatch(&KILL, |tripped| {
                let _fp = FpEnvGuard::enter();
                let mem = InProcessMemory::new();
                plan = VEHICLE_SPLIT.plan(&mem, this as usize as u32, dt, tripped);
            });
            if out == Outcome::Panicked {
                VEHICLE_SPLIT.stats.record_panic();
                plan = VehicleSplitPlan::pass(false, SplitPass::Panic);
            }
        }
        let t0 = std::time::Instant::now();
        if let Some(orig) = REGISTRY.original(HookId::VehicleDtUpdate) {
            if split {
                let mut calls = LiveVehicleUpdateCalls {
                    this,
                    orig,
                    calls: 0,
                };
                plan.run(dt, &mut calls);
            } else {
                // SAFETY: `orig` is the verified original slot value (a
                // function with exactly this signature, profile-checked)
                // and stays valid for the process lifetime.
                unsafe {
                    let f: DtUpdateFn = core::mem::transmute::<usize, DtUpdateFn>(orig as usize);
                    f(this, dt);
                }
            }
        }
        let t1 = std::time::Instant::now();
        crate::fast_step::live::frame_end(fast);
        crate::leader_credit::live::frame_end(leader);
        crate::horizon::live::frame_end(horizon);
        crate::crossing::live::frame_end(crossing);
        crate::lookahead::live::frame_end(look);
        crate::head_release::live::frame_end(head);
        crate::delay_count::live::frame_end(delay);
        if split {
            VEHICLE_SPLIT.stats.record(&plan);
        }
        let mut handler = 0u32;
        GATE.dispatch(&KILL, |tripped| {
            // The game's FP environment, for the stop-line nudge's engine
            // calls (they must not run under our defaults).
            let game_fp = read_fp_env();
            let _fp = FpEnvGuard::enter();
            main_thread_tick(this as usize as u32, dt, tripped, game_fp);
            // §36.9: the handler ID (`this + 0x30`, §14) that labels this
            // instance in the frame profile. Read through the fail-closed
            // reader, never as a raw pointer: a `this` that is not a
            // readable vehicle gives 0 instead of a fault.
            handler = crate::memory::live::with_tick_memory(|mem| {
                crate::memory::EngineMemoryExt::read_pod::<u32>(
                    mem,
                    (this as usize as u32).wrapping_add(0x30),
                )
            })
            .unwrap_or(0);
        });
        // §36.19: records the cartraffic object, its map and the main thread.
        crate::fast_step::live::observe(this as usize as u32, handler);
        crate::leader_credit::live::observe(this as usize as u32, handler);
        crate::horizon::live::observe(this as usize as u32, handler);
        crate::crossing::live::observe(this as usize as u32, handler);
        crate::lookahead::live::observe(this as usize as u32, handler);
        crate::head_release::live::observe(this as usize as u32, handler);
        crate::delay_count::live::observe(this as usize as u32, handler);
        // §36.9 frame profile: atomics only, outside the panic barrier.
        let t2 = std::time::Instant::now();
        let ns = |d: std::time::Duration| u64::try_from(d.as_nanos()).unwrap_or(u64::MAX);
        // §36.12 frame cap: outside every gate, so a drain never waits for
        // it; the kill switch and disarm stop it.
        let mut wait_ns = 0u64;
        if FRAME_CAP.period_ns() != 0 {
            let _ = FRAME_CAP.on_frame(handler, KILL.is_tripped(), &mut StdPaceClock);
            wait_ns = ns(std::time::Instant::now().duration_since(t2));
        }
        super::FRAME_PROFILE.record(
            this as usize as u32,
            handler,
            dt,
            ns(t1.duration_since(t0)),
            ns(t2.duration_since(t1)),
            wait_ns,
            super::now_ms(),
        );
    }

    /// The game call of [`vehicle_dt_update_hook`] (§36.11): the original
    /// `DtUpdate` with the game's `this`.
    pub(super) struct LiveVehicleUpdateCalls {
        pub(super) this: *mut c_void,
        pub(super) orig: u32,
        /// Original calls made so far in this frame.
        pub(super) calls: u32,
    }

    impl VehicleUpdateCalls for LiveVehicleUpdateCalls {
        fn update(&mut self, dt: f32) {
            // Each further call is its own engine tick for the hook caches
            // (the first one started at hook entry).
            if self.calls > 0 {
                crate::memory::live::begin_hook_tick();
            }
            self.calls = self.calls.saturating_add(1);
            // SAFETY: `orig` is the profile-verified slot-8 value
            // (`0x83e5a0`, exact `void __thiscall(this, f32)`, `ret 4`); it
            // stays valid for the process lifetime. `this` is the game's,
            // passed through untouched.
            unsafe {
                let f = core::mem::transmute::<usize, DtUpdateFn>(self.orig as usize);
                f(self.this, dt);
            }
        }
    }

    /// `void __thiscall cTransportPipe::DtUpdate(f32 dt)` (`0x7620a0`,
    /// `ret 4`, §36.6 `[V]`).
    pub type PipeDtUpdateFn = unsafe extern "thiscall" fn(this: *mut c_void, dt: f32);

    /// Replacement for `cTransportPipe` vtable `0xD27324` slot 8
    /// (`0xD27344`, `DtUpdate(dt)`, called once per frame per pipe with
    /// `dt = real · speed`), §36.6 (B″) adaptive Super Cheetah:
    ///
    /// 1. the plan ([`crate::speed_mod::SpeedSubstep::plan`]: live
    ///    `App + 0x184` speed through a fresh, allocation-free
    ///    [`InProcessMemory`], `App` vtable and pause checked,
    ///    `adaptive_pipe_plan(dt, pipe_substep_count(..))`) is computed
    ///    behind [`PIPE_SUBSTEP_GATE`] (in-flight count for `SdDrain`, panic
    ///    barrier) and [`FpEnvGuard`];
    /// 2. the original runs `phase_steps` times with `step_dt`, **outside**
    ///    the gate under the game's own FP environment (one call with the
    ///    bit-exact `dt` for every fast frame);
    /// 3. only when boosted (`extra_rr > 0`), the cheap round-robin route
    ///    refresh is replayed `extra_rr` times behind the gate again:
    ///    our checks run under [`FpEnvGuard`], every game call under the
    ///    game's FP environment captured before it ([`GameFpCalls`]); a
    ///    trip, a disarm, a panic, a skip or an identity mismatch stops it.
    ///
    /// Disarmed / tripped / retail / paused / no `App`: exactly one
    /// bit-exact vanilla call, nothing counted. The module is pinned, so a
    /// call still looping when `SdDrain` restores the slot finishes on
    /// valid code.
    pub unsafe extern "thiscall" fn pipe_dt_update_substep_stub(this: *mut c_void, dt: f32) {
        crate::memory::live::begin_hook_tick();
        let mut plan = PipeStepPlan::single(dt);
        let out = PIPE_SUBSTEP_GATE.dispatch(&KILL, |tripped| {
            let _fp = FpEnvGuard::enter();
            let mem = InProcessMemory::new();
            plan = SPEED_SUBSTEP.plan(&mem, dt, tripped);
        });
        if out == Outcome::Panicked {
            SPEED_SUBSTEP.stats.record_panic();
            plan = PipeStepPlan::single(dt);
        }
        let Some(orig) = REGISTRY.original(HookId::PipeDtUpdateSubstep) else {
            return;
        };
        // SAFETY: `orig` is the profile-verified slot value
        // (`cTransportPipe::DtUpdate`, exact `void __thiscall(this, f32)`,
        // `ret 4`); it stays valid for the process lifetime.
        let f = unsafe { core::mem::transmute::<usize, PipeDtUpdateFn>(orig as usize) };
        let mut first = true;
        plan.run(|sub_dt| {
            // Each further phase step is its own engine tick for the hook
            // caches (the first one already started above).
            if !first {
                crate::memory::live::begin_hook_tick();
            }
            first = false;
            // SAFETY: as above, with the game's own `this`.
            unsafe { f(this, sub_dt) }
        });
        if plan.extra_rr == 0 {
            return;
        }
        // The pipe just ran: drop any region cache from before it.
        crate::memory::live::begin_hook_tick();
        let out = PIPE_SUBSTEP_GATE.dispatch(&KILL, |tripped| {
            if tripped || !SPEED_SUBSTEP.is_armed() {
                return;
            }
            let game_fp = read_fp_env();
            let _fp = FpEnvGuard::enter();
            let mut calls = GameFpCalls { game_fp };
            crate::memory::live::with_tick_memory(|mem| {
                let mut mem = mem;
                SPEED_SUBSTEP.run_extra_rr(
                    &mut mem,
                    &mut calls,
                    this as usize as u32,
                    plan.extra_rr,
                );
            });
        });
        if out == Outcome::Panicked {
            SPEED_SUBSTEP.stats.record_panic();
        }
    }

    /// `void __thiscall cTransportVehicle` slot 37 car step (`0x7368e0`,
    /// `ret 4`, §36.10 `[V]`).
    pub type CarStepFn = unsafe extern "thiscall" fn(this: *mut c_void, dt: f32);
    /// `void __thiscall(this)`, no stack arguments: slot 63 (`0x7210b0`,
    /// §25 `[V]`) and the car sub-step `0x736080` (§36.10, from its caller).
    pub type CarThisFn = unsafe extern "thiscall" fn(this: *mut c_void);

    /// Replacement for `cTransportVehicle` vtable slot 37 (`0xD26C18`,
    /// §36.10):
    ///
    /// 1. the plan ([`crate::car_step::CarStep::plan`]: cartraffic handler,
    ///    vtable, arm, kill switch, split pieces) runs behind
    ///    [`CAR_STEP_GATE`] and [`FpEnvGuard`] through a fresh,
    ///    allocation-free [`InProcessMemory`]; a panic or a bypassed gate
    ///    gives a pass-through;
    /// 2. **outside** the gate, under the game's own FP environment, either
    ///    the original once with the bit-exact `dt` (every pass-through and
    ///    every other vehicle instance) or slot 63 once through the object's
    ///    vtable and then, per piece, `[this + 0x29c] = h`, `0x736080(this)`,
    ///    `[this + 0x2a0] = [this + 0x29c]`, exactly the original's loop
    ///    body, and then (§36.16, `SC13_CAR_STEP_EXTRA`) the same body for
    ///    each extra sub-step of `car_step::EXTRA_STEP`, timed apart;
    /// 3. the wall time of each part and the plan are recorded in
    ///    [`CAR_STEP`]`.stats` (atomics only).
    ///
    /// §36.14 (`SC13_CAR_STEP_SHARE`, only once a share is bound; otherwise
    /// one atomic load): the monotonic clock is read at entry (no access to
    /// `this`), the plan lowers `k` to the time budget, and after the call
    /// [`crate::car_step::CarStep::record_budget_frame`] counts the frame and
    /// feeds the estimators with the entry time and the call's wall times.
    /// §36.38 (`SC13_CAR_STEP_FLOOR_FPS`, a floor bound): the same, plus the
    /// main thread's cycle time and the TSC at entry (only with an invariant
    /// TSC) and, after the call, the frame cap's last wait
    /// ([`crate::car_step::CarStep::record_budget_frame_floor`]).
    pub unsafe extern "thiscall" fn car_step_stub(this: *mut c_void, dt: f32) {
        // §36.17: no skip bit survives into a call that did not set it.
        crate::substep_skip::clear_active();
        // §36.32: the sub-step instruments (one atomic load; `0` = none).
        let probe = crate::substep_probe::PROBE.flags();
        // §36.33: two-rate stepping (one atomic load; `0` = off).
        let tr = crate::two_rate::mode();
        // §36.40: the sleep (one atomic load; `0` = off).
        let sl = crate::car_sleep::mode();
        // §36.35: the container windows of the census and two-rate walks
        // are validated again in this frame (two stores; nothing when
        // neither is installed).
        if probe != 0 || tr != 0 {
            crate::substep_probe::live::frame_begin();
        }
        // §36.34: the crossing headway clock (one atomic load; `false` =
        // off).
        let hw = crate::crossing::headway::on();
        // §36.34: the pad factor (one atomic load; `0` = off).
        let pad = crate::car_pad::factor();
        // §36.19: the game's FP environment, before our guard changes it.
        let fp = crate::fast_step::live::bound().then(read_fp_env);
        // §36.14 / §36.38: the clock (and, with a floor and an invariant
        // TSC, the thread cycles) at entry, only with a share or a floor.
        let budget = CAR_STEP.budget.bound();
        let entry = if budget {
            crate::car_budget::read_entry(
                &mut crate::car_budget::LiveFloorClock,
                CAR_STEP.budget.cpu_wanted(),
            )
        } else {
            crate::car_budget::Entry::default()
        };
        // §36.27: this frame's phase (a plain load; `false` without
        // alternation), the same for the plan and the record.
        let off = crate::alt_block::ALT.is_off();
        let mut bp = BudgetedPlan::pass(false, PassReason::Gate);
        let out = CAR_STEP_GATE.dispatch(&KILL, |tripped| {
            let _fp = FpEnvGuard::enter();
            let mem = InProcessMemory::new();
            bp = CAR_STEP.plan_alt(&mem, this as usize as u32, dt, tripped, off);
        });
        if out == Outcome::Panicked {
            CAR_STEP.stats.record_panic();
            bp = BudgetedPlan::pass(false, PassReason::Panic);
        }
        if bp.plan.car && fp.is_some() {
            crate::fast_step::live::on_car_step(this as usize as u32, fp);
        }
        if bp.plan.car && crate::leader_credit::live::bound() {
            crate::leader_credit::live::on_car_step(this as usize as u32);
        }
        if bp.plan.car && crate::horizon::live::bound() {
            crate::horizon::live::on_car_step(this as usize as u32);
        }
        if bp.plan.car && crate::crossing::live::bound() {
            crate::crossing::live::on_car_step(this as usize as u32);
        }
        if bp.plan.car && crate::lookahead::live::bound() {
            crate::lookahead::live::on_car_step(this as usize as u32);
        }
        if bp.plan.car && crate::head_release::live::bound() {
            crate::head_release::live::on_car_step(this as usize as u32);
        }
        if bp.plan.car && crate::delay_count::live::bound() {
            crate::delay_count::live::on_car_step(this as usize as u32);
        }
        let Some(orig) = REGISTRY.original(HookId::VehicleCarStep) else {
            return;
        };
        // §36.34: the cartraffic instance, also on a pass-through whose plan
        // could not tell (a bypassed gate, a planning panic): the identity
        // the crossing counter observed.
        let hw = hw
            && (bp.plan.car
                || this as usize as u32 == crate::crossing::IDENT.car_this.load(Ordering::Acquire));
        if crate::decision_census::frame_on() {
            // §36.58 Part 0: the census frame (the cartraffic instance, also
            // on a pass-through whose plan could not tell) and its pieces.
            let car = bp.plan.car
                || this as usize as u32
                    == crate::delay_count::IDENT.car_this.load(Ordering::Acquire);
            crate::decision_census::live_frame_begin(car, &bp.plan, dt);
        }
        let (substep, h_off, last_off) = CAR_STEP.substep_target();
        // §36.17: skip bits only on a split plan with extra pieces, which
        // exists only when the plan saw the hook armed and the kill switch
        // clear.
        let sub = SUBSTEP.state();
        let skip = match bp.plan.kind {
            PlanKind::Split { extra, .. } if extra > 0 && bp.plan.car => sub.skip,
            _ => 0,
        };
        let mut calls = LiveCarStepCalls {
            this,
            orig,
            substep,
            h_off: h_off as usize,
            last_off: last_off as usize,
            t: CallTimes::default(),
            skip,
            spawn_off: sub.spawn_off as usize,
            cells: sub.on,
            cull_at_extra: None,
            probe: crate::substep_probe::ProbeFrame::new(
                if probe != 0 && crate::substep_probe::counts(&bp.plan) {
                    probe
                } else {
                    0
                },
            ),
            tr: crate::two_rate::Frame::of(tr, &bp.plan, dt),
            hw,
            pad: crate::car_pad::PadFrame::of(pad, &bp.plan),
        };
        if sl != 0 {
            // §36.40: a sleep frame (split, k >= 2, the cartraffic
            // instance) or not; the serial moves on.
            crate::car_sleep::live::frame_begin(
                this as usize as u32,
                crate::car_sleep::eligible(&bp.plan),
            );
        }
        if calls.tr.on && crate::two_rate::is_classes(tr) {
            // §36.33.7: the coarse step of this frame.
            crate::two_rate::live::set_frame_dt(dt.to_bits());
            // §36.36: the vehicle of this frame's pieces.
            crate::two_rate::live::set_frame_this(this as usize as u32);
        }
        // §36.30: the leader-credit verify sequence before a pass-through
        // original (one atomic load when the verify mode is off).
        if bp.plan.car && matches!(bp.plan.kind, PlanKind::Pass(_)) {
            crate::leader_credit::verify::on_pass(dt);
        }
        // §36.34: the headway clock before a pass-through original.
        if hw && matches!(bp.plan.kind, PlanKind::Pass(_)) {
            crate::crossing::headway::on_pass(dt);
        }
        bp.plan.run(dt, &mut calls);
        crate::substep_skip::clear_active();
        CAR_STEP.stats.record(&bp.plan, dt, calls.t);
        if bp.plan.car && crate::alt_block::ALT.configured() {
            crate::alt_block::ALT.record_step(off, &bp.plan, dt, calls.t);
        }
        if budget {
            // §36.38: the cap's wait of the previous cartraffic frame (it
            // runs after slot 37, so it is still that frame's here).
            CAR_STEP.record_budget_frame_floor(&bp, dt, entry, calls.t, FRAME_CAP.last_wait_ns());
        }
        if sub.on {
            // Once per frame; another instance's sub-steps are dropped.
            let c = crate::substep_skip::take_cells(calls.cull_at_extra);
            if bp.plan.car && !c.is_empty() {
                CAR_STEP.stats.record_cells(&c);
            }
        }
        if probe != 0 {
            // §36.32: once per frame (bucket outside, cells folded).
            crate::substep_probe::live::end_frame(bp.plan.car, &calls.probe);
        }
        if tr != 0 {
            // §36.33: once per frame (no piece open, cells folded; a
            // cartraffic frame that was not a two-rate frame resets).
            crate::two_rate::live::end_frame(bp.plan.car, &calls.tr);
        }
        if sl != 0 {
            // §36.40: once per call (no piece open, cells folded).
            crate::car_sleep::live::end_frame();
        }
        if hw {
            // §36.34: once per cartraffic call (cells folded).
            crate::crossing::headway::end_frame();
        }
        if pad != 0 {
            // §36.34: once per call (another instance adds nothing).
            crate::car_pad::STATS.record_frame(&calls.pad);
        }
    }

    /// The game calls of [`car_step_stub`], timed.
    pub(super) struct LiveCarStepCalls {
        pub(super) this: *mut c_void,
        pub(super) orig: u32,
        pub(super) substep: u32,
        pub(super) h_off: usize,
        pub(super) last_off: usize,
        pub(super) t: CallTimes,
        /// §36.17: skip group bits for the extra pieces (`0` = none).
        pub(super) skip: u32,
        /// §36.17: `this + 0x2bc` saved / restored around an extra piece
        /// that skips `spawn` (`0` = never).
        pub(super) spawn_off: usize,
        /// §36.17: sites installed: note the cull cells at the first extra
        /// piece.
        pub(super) cells: bool,
        /// §36.17: [`crate::substep_skip::peek_cull`] before the first extra
        /// piece.
        pub(super) cull_at_extra: Option<[u32; crate::substep_skip::CULL_CELLS_N]>,
        /// §36.32: the instruments of this frame (`flags == 0`: none).
        pub(super) probe: crate::substep_probe::ProbeFrame,
        /// §36.33: the two-rate pieces of this frame (`on == false`: none).
        pub(super) tr: crate::two_rate::Frame,
        /// §36.34: advance the crossing headway clock (the cartraffic
        /// instance with the headway bound).
        pub(super) hw: bool,
        /// §36.34: the pad of this call (`m == 0`: none).
        pub(super) pad: crate::car_pad::PadFrame,
    }

    /// §36.34: the pad after a call that started at `t0` and took
    /// `measured` ns: spins on the same clock until `m · measured` ns have
    /// passed, if the hook is still armed and the kill switch clear; returns
    /// the duration to record. Out of line: the callers only test `pad.m`.
    #[inline(never)]
    fn pad_after(
        pad: &mut crate::car_pad::PadFrame,
        kind: crate::car_pad::PadKind,
        t0: std::time::Instant,
        measured: u64,
    ) -> u64 {
        pad.after(kind, measured, crate::car_pad::live_ok(), || elapsed_ns(t0))
    }

    fn elapsed_ns(t0: std::time::Instant) -> u64 {
        u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX)
    }

    impl CarStepCalls for LiveCarStepCalls {
        fn original(&mut self, dt: f32) {
            // §36.58: a pass-through frame is one piece (one atomic load
            // when the census is off).
            crate::decision_census::live_piece_begin(dt);
            if self.probe.flags != 0 {
                // §36.32: the bucket of a pass-through frame.
                let b = self.probe.begin_pass(dt);
                crate::substep_probe::live::begin_substep(b, self.probe.flags);
            }
            let t0 = std::time::Instant::now();
            let tsc0 = if self.probe.timed() {
                crate::substep_probe::live::rdtsc()
            } else {
                0
            };
            // SAFETY: `orig` is the profile-verified slot-37 value
            // (`0x7368e0`, exact `void __thiscall(this, f32)`, `ret 4`); it
            // stays valid for the process lifetime. `this` is the game's.
            unsafe {
                let f = core::mem::transmute::<usize, CarStepFn>(self.orig as usize);
                f(self.this, dt);
            }
            if self.probe.timed() {
                // §36.32: the whole original of a pass-through frame.
                let t = crate::substep_probe::live::rdtsc().wrapping_sub(tsc0);
                self.probe.add_whole(t);
            }
            let mut ns = elapsed_ns(t0);
            if self.pad.m != 0 {
                // §36.34: after the part timer's reading.
                ns = pad_after(&mut self.pad, crate::car_pad::PadKind::Pass, t0, ns);
            }
            self.t.whole_ns = self.t.whole_ns.saturating_add(ns);
        }

        fn cost(&mut self, cost_fn: u32) {
            let t0 = std::time::Instant::now();
            // SAFETY: `cost_fn` is `[[this] + 0xFC]` of the verified
            // cartraffic object, the call `0x736901` makes (`this` in ecx,
            // no stack arguments, §25 / §36.10 `[V]`).
            unsafe {
                let f = core::mem::transmute::<usize, CarThisFn>(cost_fn as usize);
                f(self.this);
            }
            let mut ns = elapsed_ns(t0);
            if self.pad.m != 0 {
                // §36.34: slot 63 of a split frame.
                ns = pad_after(&mut self.pad, crate::car_pad::PadKind::Cost, t0, ns);
            }
            self.t.cost_ns = self.t.cost_ns.saturating_add(ns);
        }

        fn substep(&mut self, h: f32) {
            if self.tr.on {
                // §36.33: the next two-rate piece (a disarm or the kill
                // switch ends the skips for the rest of the frame).
                let live = CAR_STEP.is_armed() && !KILL.is_tripped();
                self.tr
                    .begin_piece(&crate::two_rate::PIECE, &crate::two_rate::TABLE, live);
            }
            if crate::car_sleep::frame_on() {
                // §36.40: the next piece of a sleep frame (a disarm or the
                // kill switch ends the sleep for the rest of the frame).
                crate::car_sleep::live::piece_begin(CAR_STEP.is_armed() && !KILL.is_tripped());
            }
            // §36.30: one known car sub-step (one atomic load when off).
            crate::leader_credit::verify::on_substep();
            if self.hw {
                // §36.34: the headway clock, before the sub-step.
                crate::crossing::headway::on_substep(h);
            }
            // §36.37: no go record survives into the piece; the follow-up
            // of its releases after its integrator (one atomic load each
            // when off).
            crate::head_release::live::piece_begin();
            // §36.58: the census piece (one atomic load when off).
            crate::decision_census::live_piece_begin(h);
            let ns = self.step(h, 0);
            crate::head_release::live::piece_end();
            self.t.substep_ns = self.t.substep_ns.saturating_add(ns);
        }

        fn extra_substep(&mut self, h: f32) {
            if self.cells && self.cull_at_extra.is_none() {
                self.cull_at_extra = Some(crate::substep_skip::peek_cull());
            }
            // §36.30: an extra piece breaks the verify sequence (one
            // atomic load when off).
            crate::leader_credit::verify::on_unknown();
            if self.hw {
                // §36.34: advanced by the piece, sequence unknown.
                crate::crossing::headway::on_extra(h);
            }
            // A quiesce from another thread disarms the hook: the next
            // extra piece runs whole.
            let skip = if CAR_STEP.is_armed() { self.skip } else { 0 };
            // §36.37: no go record survives into the piece; an extra piece
            // moves no car, so its releases are followed up after the next
            // physics piece (or at the frame end).
            crate::head_release::live::piece_begin();
            let ns = self.step(h, skip);
            self.t.extra_ns = self.t.extra_ns.saturating_add(ns);
        }
    }

    impl LiveCarStepCalls {
        /// One sub-step (physics or §36.16 extra: the same game calls);
        /// returns the wall ns of the `0x736080` call. `skip` (§36.17, extra
        /// pieces only) is set in `SKIP_ACTIVE` immediately before the call
        /// and cleared immediately after it; with `spawn` in it, `this +
        /// 0x2bc` is saved before and written back after.
        fn step(&mut self, h: f32, skip: u32) -> u64 {
            let p = self.this.cast::<u8>();
            // SAFETY: `this` is the live cartraffic `cTransportVehicle`
            // (vtable and handler checked by the plan); `+0x29c` / `+0x2a0`
            // are its `f32` step fields (§36.10 `[V]`), written by the
            // original at the same points; `substep` is the verified
            // `void __thiscall(this)` `0x736080`.
            unsafe {
                p.add(self.h_off).cast::<f32>().write_unaligned(h);
            }
            if self.probe.flags != 0 {
                // §36.32: the bucket of this piece.
                let b = self.probe.begin_piece();
                crate::substep_probe::live::begin_substep(b, self.probe.flags);
            }
            let spawn = skip & SkipGroup::Spawn.bit() != 0 && self.spawn_off != 0;
            // SAFETY: as above; `+0x2bc` is the `u32` cars-waiting counter
            // the sub-step zeroes and the spawn service adds to (§36.15.4
            // `[V]`, verified at resolve with the `spawn` group).
            let saved =
                spawn.then(|| unsafe { p.add(self.spawn_off).cast::<u32>().read_unaligned() });
            if skip != 0 {
                SKIP_ACTIVE.store(skip, Ordering::Release);
            }
            let t0 = std::time::Instant::now();
            let tsc0 = if self.probe.timed() {
                crate::substep_probe::live::rdtsc()
            } else {
                0
            };
            unsafe {
                let f = core::mem::transmute::<usize, CarThisFn>(self.substep as usize);
                f(self.this);
            }
            if self.probe.timed() {
                // §36.32: the sub-step `0x736080` alone.
                let t = crate::substep_probe::live::rdtsc().wrapping_sub(tsc0);
                self.probe.add_whole(t);
            }
            let ns = elapsed_ns(t0);
            if skip != 0 {
                crate::substep_skip::clear_active();
            }
            if let Some(v) = saved {
                // SAFETY: as above.
                unsafe { p.add(self.spawn_off).cast::<u32>().write_unaligned(v) };
            }
            // SAFETY: as above; the original copies `+0x29c` to `+0x2a0`
            // after each sub-step (`fld [esi+29c]` at `0x736955`).
            unsafe {
                let cur = p.add(self.h_off).cast::<f32>().read_unaligned();
                p.add(self.last_off).cast::<f32>().write_unaligned(cur);
            }
            if self.pad.m != 0 {
                // §36.34: the sub-step's measured `ns`, read before the
                // copy above (the part timer's reading is earlier still).
                return pad_after(&mut self.pad, crate::car_pad::PadKind::Piece, t0, ns);
            }
            ns
        }
    }

    /// Round-robin replay game calls, each under the game's FP environment
    /// (captured before our [`FpEnvGuard`]) and back to our defaults after.
    struct GameFpCalls {
        game_fp: (u32, u16),
    }

    impl PipeRrCalls for GameFpCalls {
        fn call(&mut self, f: u32, this: u32, args: &[u32]) -> u32 {
            crate::hooks::write_fp_env(self.game_fp.0, self.game_fp.1);
            // SAFETY: `f` is one of the profile-verified round-robin
            // functions (deque `size` / `operator[]`, `0x759db0`, route
            // `vt[2]`) with its verified `__thiscall` argument list; `this`
            // passed the decision core's vtable / version checks.
            let r = unsafe { crate::hyst_replan::live::call_thiscall(f, this, args) };
            crate::hooks::write_fp_env(FpEnvGuard::DEFAULT_MXCSR, FpEnvGuard::DEFAULT_FPUCW);
            r
        }
    }

    /// `void __thiscall` slot-63 penalty writer without stack arguments.
    pub type PenaltyWriterFn0 = unsafe extern "thiscall" fn(this: *mut c_void);
    /// `void __thiscall` slot-63 penalty writer with one 4-byte stack argument
    /// (passed through bit-exact as `u32`).
    pub type PenaltyWriterFn4 = unsafe extern "thiscall" fn(this: *mut c_void, arg: u32);

    /// Replacement for `cTransportVehicle` vtable slot 63 (`0x7210B0`,
    /// verified §25 `void __thiscall(cTransportVehicle* this)`, plain `ret`
    /// at `0x721457`: callee pops 0 stack bytes, so this `extern "thiscall"`
    /// fn with only `this` in `ecx` is ABI-identical). Calls the original
    /// first (vanilla prices every link, keeps its 2/6/16 penalties on
    /// bridges / unowned links, bumps the cursor `+0x130`, updates `+0x2AC`
    /// and stamps its own band crossings), then overrides owned links with
    /// our targets and `stamp = cursor` / `changed = 1` records. Drone / boat share the slot and are
    /// filtered by handler ID (`+0x30`) in the session.
    pub unsafe extern "thiscall" fn penalty_writer_hook0(this: *mut c_void) {
        if let Some(orig) = REGISTRY.original(HookId::VehiclePenaltyWriter) {
            // SAFETY: `orig` is the profile-verified original slot value,
            // installed only when its `ret 0` ABI matches this signature; it
            // stays valid for the process lifetime.
            unsafe {
                let f = core::mem::transmute::<usize, PenaltyWriterFn0>(orig as usize);
                f(this);
            }
        }
        GATE.dispatch(&KILL, |tripped| {
            let _fp = FpEnvGuard::enter();
            penalty_writer_tick(this as usize as u32, tripped);
        });
    }

    /// As [`penalty_writer_hook0`] for a verified `ret 4` original.
    pub unsafe extern "thiscall" fn penalty_writer_hook4(this: *mut c_void, arg: u32) {
        if let Some(orig) = REGISTRY.original(HookId::VehiclePenaltyWriter) {
            // SAFETY: as in `penalty_writer_hook0`, for a verified `ret 4`.
            unsafe {
                let f = core::mem::transmute::<usize, PenaltyWriterFn4>(orig as usize);
                f(this, arg);
            }
        }
        GATE.dispatch(&KILL, |tripped| {
            let _fp = FpEnvGuard::enter();
            penalty_writer_tick(this as usize as u32, tripped);
        });
    }

    /// Live vtable patcher: CAS on the aligned 4-byte slot under a temporary
    /// writable protection that keeps the page's execute bit.
    pub struct LivePatcher;

    /// 8-byte code blocks held `PAGE_EXECUTE_READWRITE` by
    /// [`SlotPatcher::hold_code_writable`] (`addr << 32 | old protection`,
    /// `0` = free): a straddling guarded patch keeps both of its blocks
    /// writable across all three CAS steps and restores the protection once
    /// at the end. Only touched under the hook registry's control lock.
    static HELD: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

    /// `true` if the 8-byte block at `a` is currently held writable.
    fn is_held(a: u32) -> bool {
        HELD.iter().any(|h| {
            let v = h.load(Ordering::Acquire);
            v != 0 && (v >> 32) as u32 == a
        })
    }

    /// `(State, Protect)` of the page holding `addr`.
    fn page_state(addr: u32) -> Option<(u32, PAGE_PROTECTION_FLAGS)> {
        // SAFETY: all-zero is a valid MEMORY_BASIC_INFORMATION.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { core::mem::zeroed() };
        // SAFETY: query only; out buffer of the exact size.
        let n = unsafe {
            VirtualQuery(
                addr as usize as *const c_void,
                &mut info,
                size_of::<MEMORY_BASIC_INFORMATION>(),
            )
        };
        (n != 0).then_some((info.State, info.Protect))
    }

    /// The naturally aligned 8-byte block holding the 4 displacement bytes at
    /// `addr`, and their bit shift inside it; `None` if not committed and
    /// readable code.
    fn rel32_block(addr: u32) -> Option<(u32, u32)> {
        if !rel32_fits_atomic_block(addr) {
            return None;
        }
        let base = addr & !7;
        // An 8-aligned block never crosses a page.
        let (state, p) = page_state(base)?;
        let readable = state == MEM_COMMIT
            && p & (PAGE_GUARD | PAGE_NOACCESS) == 0
            && p & (PAGE_EXECUTE_READ | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY) != 0;
        readable.then_some((base, (addr - base) * 8))
    }

    fn protection(addr: u32) -> Option<PAGE_PROTECTION_FLAGS> {
        // SAFETY: all-zero is a valid MEMORY_BASIC_INFORMATION.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { core::mem::zeroed() };
        // SAFETY: query only; out buffer of the exact size.
        let n = unsafe {
            VirtualQuery(
                addr as usize as *const c_void,
                &mut info,
                size_of::<MEMORY_BASIC_INFORMATION>(),
            )
        };
        (n != 0).then_some(info.Protect)
    }

    /// The aligned code block at `addr` (`align` = 4 or 8) if committed,
    /// readable and executable.
    fn code_block(addr: u32, align: u32) -> Option<u32> {
        if !addr.is_multiple_of(align) {
            return None;
        }
        let (state, p) = page_state(addr)?;
        let readable = state == MEM_COMMIT
            && p & (PAGE_GUARD | PAGE_NOACCESS) == 0
            && p & (PAGE_EXECUTE_READ | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY) != 0;
        readable.then_some(addr)
    }

    /// Runs `f` with the `len` code bytes at `addr` temporarily
    /// `PAGE_EXECUTE_READWRITE`, then restores the protection and flushes
    /// the instruction cache. `None` if `VirtualProtect` failed.
    fn with_writable_code<R>(addr: u32, len: usize, f: impl FnOnce() -> R) -> Option<R> {
        let p = addr as usize as *mut c_void;
        let mut old: PAGE_PROTECTION_FLAGS = 0;
        // SAFETY: changes protection of committed code pages (checked by
        // the caller); restored below.
        if unsafe { VirtualProtect(p, len, PAGE_EXECUTE_READWRITE, &mut old) } == 0 {
            return None;
        }
        let r = f();
        let mut ignored: PAGE_PROTECTION_FLAGS = 0;
        // SAFETY: restores the original protection.
        unsafe { VirtualProtect(p, len, old, &mut ignored) };
        // SAFETY: flushes our own process's instruction cache for the range.
        unsafe { FlushInstructionCache(GetCurrentProcess(), p, len) };
        Some(r)
    }

    /// The never-freed `PAGE_EXECUTE_READWRITE` page holding every detour
    /// trampoline (entry lane, §36.19 memos), allocated once per process.
    static TRAMP_PAGE: AtomicU32 = AtomicU32::new(0);
    /// Bytes per trampoline slot.
    const TRAMP_SLOT: u32 = 16;
    /// Trampoline slots in the page.
    const TRAMP_SLOTS: usize = 16;
    /// The entry VA owning each slot (`0` = free). Admit only (one thread,
    /// under the lifecycle lock).
    static TRAMP_OWNER: [AtomicU32; TRAMP_SLOTS] = [const { AtomicU32::new(0) }; TRAMP_SLOTS];

    /// The trampoline for `entry_va` with `stolen` bytes (all 8 relocated),
    /// allocating it on first use. `None` if allocation failed or the
    /// entry's trampoline holds different bytes.
    pub fn trampoline_for(entry_va: u32, stolen: [u8; 8]) -> Option<u32> {
        trampoline_for_len(entry_va, stolen, 8)
    }

    /// The trampoline for `entry_va` relocating the first `len` (`5..=8`)
    /// of `stolen` and jumping back to `entry_va + len`
    /// ([`crate::hooks::trampoline_bytes_len`]): the entry's existing slot
    /// if its bytes match (else `None`), or a new slot. `None` if the page
    /// cannot be allocated, `len` is out of range or every slot is taken.
    pub fn trampoline_for_len(entry_va: u32, stolen: [u8; 8], len: usize) -> Option<u32> {
        let mut page = TRAMP_PAGE.load(Ordering::Acquire);
        if page == 0 {
            // SAFETY: fresh private page; never freed (a thread may still
            // be inside a trampoline after uninstall).
            let p = unsafe {
                VirtualAlloc(
                    core::ptr::null(),
                    4096,
                    MEM_COMMIT | MEM_RESERVE,
                    PAGE_EXECUTE_READWRITE,
                )
            } as usize;
            page = u32::try_from(p).ok().filter(|p| *p != 0)?;
            TRAMP_PAGE.store(page, Ordering::Release);
        }
        for (owner, i) in TRAMP_OWNER.iter().zip(0u32..) {
            let tramp = page + TRAMP_SLOT * i;
            let want = crate::hooks::trampoline_bytes_len(tramp, entry_va, stolen, len)?;
            match owner.load(Ordering::Acquire) {
                0 => {
                    // SAFETY: inside our committed page, a free slot.
                    unsafe {
                        core::ptr::copy_nonoverlapping(
                            want.as_ptr(),
                            tramp as usize as *mut u8,
                            TRAMPOLINE_LEN,
                        );
                        FlushInstructionCache(
                            GetCurrentProcess(),
                            tramp as usize as *const c_void,
                            TRAMPOLINE_LEN,
                        );
                    }
                    owner.store(entry_va, Ordering::Release);
                    return Some(tramp);
                }
                e if e == entry_va => {
                    // SAFETY: our own committed RWX page, written above.
                    let have = unsafe {
                        core::ptr::read_volatile(tramp as usize as *const [u8; TRAMPOLINE_LEN])
                    };
                    return (have == want).then_some(tramp);
                }
                _ => {}
            }
        }
        None
    }

    impl SlotPatcher for LivePatcher {
        fn read_slot(&self, addr: u32) -> Option<u32> {
            protection(addr)?;
            if !addr.is_multiple_of(4) {
                return None;
            }
            // SAFETY: committed (queried), aligned.
            Some(unsafe { AtomicU32::from_ptr(addr as usize as *mut u32) }.load(Ordering::Acquire))
        }

        fn swap_slot(&mut self, addr: u32, expected: u32, new: u32) -> Result<(), u32> {
            if !addr.is_multiple_of(4) {
                return Err(0);
            }
            let cur = protection(addr).ok_or(0u32)?;
            let exec = cur
                & (PAGE_EXECUTE
                    | PAGE_EXECUTE_READ
                    | PAGE_EXECUTE_READWRITE
                    | PAGE_EXECUTE_WRITECOPY)
                != 0;
            let rw = if exec {
                PAGE_EXECUTE_READWRITE
            } else {
                PAGE_READWRITE
            };
            let mut old: PAGE_PROTECTION_FLAGS = 0;
            let p = addr as usize as *mut c_void;
            // SAFETY: changes protection of the committed page holding the
            // slot; restored below.
            if unsafe { VirtualProtect(p, 4, rw, &mut old) } == 0 {
                return Err(0);
            }
            // SAFETY: aligned, committed, now writable; a single atomic CAS
            // so concurrent virtual calls see either the old or new pointer.
            let r = unsafe { AtomicU32::from_ptr(addr as usize as *mut u32) }.compare_exchange(
                expected,
                new,
                Ordering::AcqRel,
                Ordering::Acquire,
            );
            let mut ignored: PAGE_PROTECTION_FLAGS = 0;
            // SAFETY: restores the original protection.
            unsafe { VirtualProtect(p, 4, old, &mut ignored) };
            r.map(|_| ())
        }

        fn read_code_u8(&self, addr: u32) -> Option<u8> {
            let (state, p) = page_state(addr)?;
            if state != MEM_COMMIT || p & (PAGE_GUARD | PAGE_NOACCESS) != 0 || p == 0 {
                return None;
            }
            // SAFETY: committed, readable byte (queried).
            Some(unsafe { core::ptr::read_volatile(addr as usize as *const u8) })
        }

        fn read_rel32(&self, addr: u32) -> Option<u32> {
            let (base, shift) = rel32_block(addr)?;
            // SAFETY: committed executable page, 8-byte aligned block (no UB
            // from the unaligned displacement: we load the aligned word).
            let word =
                unsafe { AtomicU64::from_ptr(base as usize as *mut u64) }.load(Ordering::Acquire);
            Some((word >> shift) as u32)
        }

        fn swap_rel32(&mut self, addr: u32, expected: u32, new: u32) -> Result<(), u32> {
            let (base, shift) = rel32_block(addr).ok_or(0u32)?;
            let p = base as usize as *mut c_void;
            let mut old: PAGE_PROTECTION_FLAGS = 0;
            // SAFETY: changes protection of the committed code page holding
            // the 8-byte block; restored below.
            if unsafe { VirtualProtect(p, 8, PAGE_EXECUTE_READWRITE, &mut old) } == 0 {
                return Err(0);
            }
            // SAFETY: 8-aligned (cmpxchg8b-able), committed, now writable. One
            // atomic 8-byte CAS: other threads decode either the old or the
            // new `call rel32`, never a torn one; the other 4 bytes of the
            // block are compared and written back unchanged.
            let cell = unsafe { AtomicU64::from_ptr(base as usize as *mut u64) };
            let mask = 0xffff_ffffu64 << shift;
            let mut cur = cell.load(Ordering::Acquire);
            let r = loop {
                let found = (cur >> shift) as u32;
                if found != expected {
                    break Err(found);
                }
                let next = (cur & !mask) | (u64::from(new) << shift);
                match cell.compare_exchange(cur, next, Ordering::AcqRel, Ordering::Acquire) {
                    Ok(_) => break Ok(()),
                    // A neighbouring byte changed under us: re-check.
                    Err(actual) => cur = actual,
                }
            };
            let mut ignored: PAGE_PROTECTION_FLAGS = 0;
            // SAFETY: restores the original protection.
            unsafe { VirtualProtect(p, 8, old, &mut ignored) };
            // SAFETY: flushes our own process's instruction cache for the block.
            unsafe { FlushInstructionCache(GetCurrentProcess(), p, 8) };
            r
        }

        fn read_code_u64(&self, addr: u32) -> Option<u64> {
            let a = code_block(addr, 8)?;
            // SAFETY: committed executable page, 8-aligned.
            Some(unsafe { AtomicU64::from_ptr(a as usize as *mut u64) }.load(Ordering::Acquire))
        }

        fn swap_code_u32(&mut self, addr: u32, expected: u32, new: u32) -> Result<(), u32> {
            let a = code_block(addr, 4).ok_or(0u32)?;
            with_writable_code(a, 4, || {
                // SAFETY: 4-aligned, committed, now writable: one atomic CAS,
                // so a thread decoding the instruction sees either operand.
                unsafe { AtomicU32::from_ptr(a as usize as *mut u32) }
                    .compare_exchange(expected, new, Ordering::AcqRel, Ordering::Acquire)
                    .map(|_| ())
            })
            .ok_or(0u32)?
        }

        fn swap_code_u64(&mut self, addr: u32, expected: u64, new: u64) -> Result<(), u64> {
            let a = code_block(addr, 8).ok_or(0u64)?;
            let cas = || {
                // SAFETY: 8-aligned (cmpxchg8b-able), committed, now writable:
                // the 8 bytes change in one atomic step.
                unsafe { AtomicU64::from_ptr(a as usize as *mut u64) }
                    .compare_exchange(expected, new, Ordering::AcqRel, Ordering::Acquire)
                    .map(|_| ())
            };
            if is_held(a) {
                // Already writable for the whole guarded sequence.
                let r = cas();
                // SAFETY: flushes our own process's instruction cache.
                unsafe {
                    FlushInstructionCache(GetCurrentProcess(), a as usize as *const c_void, 8)
                };
                return r;
            }
            with_writable_code(a, 8, cas).ok_or(0u64)?
        }

        fn hold_code_writable(&mut self, addr: u32) -> bool {
            let Some(a) = code_block(addr, 8) else {
                return false;
            };
            if is_held(a) {
                return true;
            }
            let Some(slot) = HELD.iter().find(|h| h.load(Ordering::Acquire) == 0) else {
                return false;
            };
            let mut old: PAGE_PROTECTION_FLAGS = 0;
            // SAFETY: changes protection of a committed code block (an
            // 8-aligned block never crosses a page); restored in
            // `release_code_writable`.
            if unsafe {
                VirtualProtect(
                    a as usize as *mut c_void,
                    8,
                    PAGE_EXECUTE_READWRITE,
                    &mut old,
                )
            } == 0
            {
                return false;
            }
            slot.store(u64::from(a) << 32 | u64::from(old), Ordering::Release);
            true
        }

        fn release_code_writable(&mut self) {
            // Reverse order: a second hold on the same page recorded the
            // first one's RWX as its "old" protection.
            for h in HELD.iter().rev() {
                let v = h.swap(0, Ordering::AcqRel);
                if v == 0 {
                    continue;
                }
                let (a, old) = ((v >> 32) as u32, v as u32);
                let p = a as usize as *mut c_void;
                let mut ignored: PAGE_PROTECTION_FLAGS = 0;
                // SAFETY: restores the protection saved by `hold_code_writable`.
                unsafe { VirtualProtect(p, 8, old, &mut ignored) };
                // SAFETY: flushes our own process's instruction cache.
                unsafe { FlushInstructionCache(GetCurrentProcess(), p, 8) };
            }
        }

        fn serialize_cores(&mut self) {
            // SAFETY: no preconditions. IPIs every core running a thread of
            // this process: their store buffers drain and the interrupt
            // serialises their instruction streams (cross-modifying code).
            unsafe { FlushProcessWriteBuffers() };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::abi::{SdHeader, SdLifecycleState};

    /// §36.39: the walk and lane-pass sites are asked for only with their
    /// mode bits (and only in a class mode); every earlier request is
    /// unchanged.
    #[test]
    fn two_rate_sites_ask_for_the_prepass_calls_only_when_set() {
        use crate::substep_skip::SkipGroup;
        use crate::two_rate::{CLASS_QUEUE, MODE_SKIP, PREPASS_LANES, PREPASS_WALK};
        let base = SkipGroup::Follow.bit() | SkipGroup::Integrate.bit() | SkipGroup::Cull.bit();
        let q = base | profiles::PREPASS_LINKS_BIT;
        assert_eq!(two_rate_sites(0, CLASS_QUEUE), q);
        assert_eq!(two_rate_sites(0, MODE_SKIP), base);
        assert_eq!(
            two_rate_sites(0, CLASS_QUEUE | PREPASS_WALK),
            q | profiles::PREPASS_WALK_BIT
        );
        assert_eq!(
            two_rate_sites(0, CLASS_QUEUE | PREPASS_WALK | PREPASS_LANES),
            q | profiles::PREPASS_WALK_BIT | profiles::PREPASS_LANES_BIT
        );
        assert_eq!(two_rate_sites(7, 0), 7);
    }

    #[test]
    fn sleep_sites_ask_for_the_prepass_calls_only_when_needed() {
        use crate::car_sleep::{SLEEP_A, SLEEP_C, SLEEP_PRE, SLEEP_VERIFY};
        use crate::substep_skip::SkipGroup;
        let base = SkipGroup::Integrate.bit() | profiles::SLEEP_FOLLOW_BIT;
        let pre = profiles::PREPASS_LINKS_BIT
            | profiles::PREPASS_WALK_BIT
            | profiles::SLEEP_LANE_BIT
            | profiles::SLEEP_INTENTS_BIT;
        assert_eq!(sleep_sites(0, 0), 0);
        assert_eq!(sleep_sites(7, 0), 7);
        assert_eq!(sleep_sites(0, SLEEP_C), base);
        assert_eq!(sleep_sites(0, SLEEP_C | SLEEP_A), base);
        assert_eq!(sleep_sites(0, SLEEP_C | SLEEP_A | SLEEP_PRE), base | pre);
        assert_eq!(sleep_sites(0, SLEEP_VERIFY), base | pre);
        assert_eq!(
            sleep_sites(SkipGroup::Cull.bit(), SLEEP_C),
            base | SkipGroup::Cull.bit()
        );
    }

    /// The hourly lines, the kill-switch lines and the drain's stats lines
    /// run the way `main_thread_tick` runs them: the `ENGINE` guard held on
    /// the calling thread, for every setting whose lines print (the
    /// installed flags set as the install path sets them). A logger that
    /// locks `ENGINE` again hangs its thread (the deadlock of run MC on
    /// `929db5e`): the worker must finish within the timeout. Runs inside
    /// the one test that owns `ENGINE`.
    fn loggers_never_relock_engine() {
        use crate::session::PRESET_ENV;
        use std::sync::mpsc;
        let sets: &[&[(&str, &str)]] = &[
            &[(crate::micro_step::MICRO_STEP_ENV, "count")],
            &[(crate::micro_step::MICRO_STEP_ENV, "0.0125")],
            &[
                (crate::micro_step::MICRO_STEP_ENV, "0.0125"),
                (crate::micro_step::MICRO_STEP_HORIZON_ENV, "1"),
            ],
            &[(crate::late_admission::LATE_ADMISSION_ENV, "count")],
            &[(crate::late_admission::LATE_ADMISSION_ENV, "box")],
            &[(crate::delay_count::DELAY_COUNT_ENV, "1")],
            &[
                (crate::delay_count::DELAY_COUNT_ENV, "1"),
                (crate::micro_step::MICRO_STEP_ENV, "count"),
                (crate::micro_step::MICRO_STEP_HORIZON_ENV, "1"),
                (crate::late_admission::LATE_ADMISSION_ENV, "count"),
            ],
            &[
                (crate::micro_step::MICRO_STEP_ENV, "count"),
                (crate::micro_step::MICRO_START_ENV, "count"),
            ],
            &[
                (crate::micro_step::MICRO_STEP_ENV, "0.0125"),
                (crate::micro_step::MICRO_START_ENV, "1"),
            ],
        ];
        for set in sets {
            let mut pairs: Vec<(String, String)> = vec![(PRESET_ENV.into(), "vanilla".into())];
            pairs.extend(
                set.iter()
                    .map(|(k, v)| ((*k).to_string(), (*v).to_string())),
            );
            let (_, cfg) = crate::session::session_config_from_env(|k| {
                pairs.iter().find(|(n, _)| n == k).map(|(_, v)| v.clone())
            })
            .unwrap_or_else(|e| panic!("{set:?}: {e:?}"));
            // The flags the install path publishes.
            let mc = cfg.micro;
            crate::micro_step::INSTALLED.store(u32::from(mc.requested()), Ordering::Release);
            crate::micro_step::HZ_INSTALLED.store(u32::from(mc.horizon), Ordering::Release);
            crate::micro_step::STATE
                .start
                .store(mc.start.word(), Ordering::Release);
            crate::delay_count::INSTALLED.store(u32::from(cfg.delay.requested), Ordering::Release);
            let lw = if cfg.late.requested() {
                cfg.late.mode.word()
            } else {
                0
            };
            crate::late_admission::INSTALLED.store(lw, Ordering::Release);
            let session = EngineSession::new(cfg, &profiles::EA_APP_10_3_6_0, 0);
            *ENGINE.lock().unwrap_or_else(PoisonError::into_inner) =
                Some(EngineState::new(session));
            let (tx, rx) = mpsc::channel();
            let worker = std::thread::spawn(move || {
                let mut g = ENGINE.lock().unwrap_or_else(PoisonError::into_inner);
                let st = g.as_mut().expect("state");
                log_feature_hours(st, 600, 660);
                log_feature_hours(st, 660, 720);
                log_kill_stats(st);
                // The drain's stats lines (the drain holds no guard, but
                // nothing may depend on that).
                log_delay_stats("drain");
                log_micro_stats("drain");
                log_late_stats("drain");
                drop(g);
                let _ = tx.send(());
            });
            assert!(
                rx.recv_timeout(std::time::Duration::from_secs(20)).is_ok(),
                "{set:?}: a logger re-locked ENGINE (the worker hangs with the guard held)"
            );
            worker.join().expect("worker");
            *ENGINE.lock().unwrap_or_else(PoisonError::into_inner) = None;
        }
        crate::micro_step::INSTALLED.store(0, Ordering::Release);
        crate::micro_step::HZ_INSTALLED.store(0, Ordering::Release);
        crate::micro_step::STATE.start.store(0, Ordering::Release);
        crate::delay_count::INSTALLED.store(0, Ordering::Release);
        crate::late_admission::INSTALLED.store(0, Ordering::Release);
    }

    /// One test owns the process-wide statics (exports + hook), so nothing
    /// races on them.
    #[test]
    fn exports_fail_closed_and_thiscall_hook_round_trips() {
        loggers_never_relock_engine();
        // -- Exports: a test binary is not SimCity.exe → prepare fails closed.
        let owner = SdHandle::new(9, 1);
        let host = SdHostApi {
            header: SdHeader::for_type::<SdHostApi>(),
            owner,
            lifecycle: core::ptr::null(),
            dispatch: core::ptr::null(),
            credentials: core::ptr::null(),
        };
        // SAFETY: null and a valid host table.
        unsafe {
            assert_eq!(SdPrepare(core::ptr::null()), SdResult::INVALID);
            let bad = SdHostApi {
                header: SdHeader {
                    size: 4,
                    version: 1,
                },
                ..host
            };
            assert_eq!(SdPrepare(&bad), SdResult::VERSION);
            assert_eq!(SdPrepare(&host), SdResult::VERSION, "unknown build");
            assert_eq!(
                LIFECYCLE.lock().unwrap().phase().to_sd(),
                SdLifecycleState::FAULTED
            );
            assert_eq!(SdAdmit(owner), SdResult::CONFLICT);
            assert_eq!(SdQuiesce(SdHandle::new(9, 2)), SdResult::DENIED);
            assert_eq!(SdQuiesce(owner), SdResult::OK);
            assert_eq!(SdDrain(owner), SdResult::OK);
            assert_eq!(SdDrain(owner), SdResult::OK);
        }
        assert!(KILL.is_tripped(), "quiesce trips the kill switch");
        assert!(ENGINE.lock().unwrap().is_none());
        let mut st = RuntimeStatusV1::default();
        // SAFETY: valid out buffer of the exact size.
        unsafe {
            assert_eq!(Sc13RuntimeStatus(&mut st, 4), SdResult::BUFFER_SMALL);
            assert_eq!(Sc13RuntimeStatus(&mut st, 108), SdResult::OK);
        }
        assert_eq!(({ st.size }, { st.version }), (108, 1));
        assert_eq!({ st.lifecycle }, SdLifecycleState::STOPPED.0);
        assert_eq!({ st.kill_reason }, TripReason::Shutdown as u32);

        let mut bus = BusStatusV1::default();
        // SAFETY: valid out buffer of the exact size.
        unsafe {
            assert_eq!(Sc13BusStatus(core::ptr::null_mut(), 96), SdResult::INVALID);
            assert_eq!(Sc13BusStatus(&mut bus, 4), SdResult::BUFFER_SMALL);
            assert_eq!(Sc13BusStatus(&mut bus, 96), SdResult::OK);
        }
        assert_eq!((bus.size, bus.version, bus.sites_patched), (96, 1, 0));

        let mut od = OdStatusV1::default();
        // SAFETY: valid out buffer of the exact size.
        unsafe {
            assert_eq!(Sc13OdStatus(core::ptr::null_mut(), 112), SdResult::INVALID);
            assert_eq!(Sc13OdStatus(&mut od, 108), SdResult::BUFFER_SMALL);
            assert_eq!(Sc13OdStatus(&mut od, 112), SdResult::OK);
        }
        assert_eq!(
            ({ od.size }, { od.version }, { od.enabled }, {
                od.installed_sites
            }),
            (112, 1, 0, 0)
        );
        // A v2-sized buffer gets the full 232-byte `<6I11Q8I11Q` struct.
        let mut od2 = OdStatusV1::default();
        // SAFETY: valid out buffer of the exact size.
        unsafe {
            assert_eq!(Sc13OdStatus(&mut od2, 232), SdResult::OK);
        }
        assert_eq!(({ od2.size }, { od2.version }, { od2.shadow }), (232, 2, 0));
        assert_eq!(od_sites_installed(), 0);

        // StackLine keeps a long line whole (the `car_step hour` line with
        // the budget and extra fields is about 1,000 bytes) and always
        // appends '\n'; a message beyond the stack buffer is cut and marked.
        let mut line = StackLine::new();
        let _ = write!(line, "{}", "x".repeat(1200));
        line.finish_newline();
        assert_eq!(line.as_bytes().len(), 1201);
        assert!(line.as_bytes().ends_with(b"x\n"));
        let mut line = StackLine::new();
        let _ = write!(line, "{}", "x".repeat(LOG_LINE_BYTES + 88));
        line.finish_newline();
        assert!(line.as_bytes().ends_with(b"x [cut]\n"));
        assert!(line.as_bytes().len() < LOG_LINE_BYTES);

        #[cfg(target_arch = "x86")]
        thiscall_round_trip();
    }

    #[cfg(target_arch = "x86")]
    fn thiscall_round_trip() {
        use core::ffi::c_void;
        use core::sync::atomic::AtomicU32;

        use crate::hooks::HookId;

        static CALLS: AtomicU32 = AtomicU32::new(0);
        static LAST_THIS: AtomicU32 = AtomicU32::new(0);
        static LAST_DT: AtomicU32 = AtomicU32::new(0);

        unsafe extern "thiscall" fn fake_original(this: *mut c_void, dt: f32) {
            CALLS.fetch_add(1, Ordering::SeqCst);
            LAST_THIS.store(this as usize as u32, Ordering::SeqCst);
            LAST_DT.store(dt.to_bits(), Ordering::SeqCst);
        }

        // A writable fake vtable (heap) with the "original" in slot 2.
        let mut vtable = vec![0u32; 8].into_boxed_slice();
        let orig: x86::DtUpdateFn = fake_original;
        let orig = orig as *const () as usize as u32;
        vtable[2] = orig;
        let slot = &raw mut vtable[2] as usize as u32;
        let hook: x86::DtUpdateFn = x86::vehicle_dt_update_hook;
        let hook = hook as *const () as usize as u32;

        let calls_before = GATE.calls();
        REGISTRY
            .install(
                &mut x86::LivePatcher,
                HookId::VehicleDtUpdate,
                slot,
                orig,
                hook,
            )
            .unwrap();
        assert_eq!(vtable[2], hook);

        let call = |this: u32, dt: f32| {
            // SAFETY: the slot holds our hook, which forwards to
            // `fake_original`; both have the DtUpdate signature.
            unsafe {
                let f = core::mem::transmute::<usize, x86::DtUpdateFn>(vtable[2] as usize);
                f(this as usize as *mut c_void, dt);
            }
        };
        // Kill switch is latched (Shutdown) from the export test: bypass path.
        call(0xFFFF_0000, 2.5);
        assert_eq!(CALLS.load(Ordering::SeqCst), 1);
        assert_eq!(LAST_THIS.load(Ordering::SeqCst), 0xFFFF_0000);
        assert_eq!(f32::from_bits(LAST_DT.load(Ordering::SeqCst)), 2.5);
        call(0x0bad_f00d, 0.125);
        assert_eq!(CALLS.load(Ordering::SeqCst), 2);
        assert_eq!(LAST_THIS.load(Ordering::SeqCst), 0x0bad_f00d);
        assert_eq!(f32::from_bits(LAST_DT.load(Ordering::SeqCst)), 0.125);
        assert_eq!(GATE.calls(), calls_before + 2);
        assert_eq!(GATE.in_flight(), 0);

        let r = REGISTRY.uninstall_all(&mut x86::LivePatcher);
        assert_eq!(r.restored, 1);
        assert_eq!(vtable[2], orig);

        vehicle_split_round_trip();
        frame_cap_round_trip();
        pipe_dt_update_substep_round_trip();
        car_step_round_trip();
        crate::substep_skip::live::tests::stub_round_trip();
        crate::substep_probe::live::tests::stub_round_trip();
        crate::two_rate::live::tests::two_rate_round_trip();
        crate::fast_step::live::tests::round_trip();
        crate::leader_credit::live::tests::round_trip();
        crate::horizon::live::tests::round_trip();
        crate::crossing::live::tests::round_trip();
        crate::lookahead::live::tests::round_trip();
        crate::head_release::live::tests::round_trip();
        crate::delay_count::live::tests::round_trip();
        crate::micro_step::live::tests::round_trip();
        crate::class_time::live::tests::round_trip();
        live_rel32_patcher_round_trip();
    }

    /// §36.11 vehicle update split on the slot-8 hook, fake vtable and
    /// object: with the split bound and armed, the kill switch latched and
    /// a fake `this` that is not readable memory, every call is one
    /// bit-exact original call (planning reads only through the
    /// fail-closed reader). Then a split plan runs through the same
    /// `LiveVehicleUpdateCalls` the hook uses, with a fake `DtUpdate`:
    /// `k` calls, the game's `this`, pieces that add back to `dt`.
    #[cfg(target_arch = "x86")]
    fn vehicle_split_round_trip() {
        use core::ffi::c_void;
        use std::sync::Mutex as StdMutex;

        use crate::hooks::HookId;
        use crate::vehicle_split::{
            SplitKind, SplitPass, VEHICLE_SPLIT, VehicleSplitPlan, update_pieces,
        };

        static ARGS: StdMutex<Vec<(u32, u32)>> = StdMutex::new(Vec::new());
        unsafe extern "thiscall" fn fake_dt_update(this: *mut c_void, dt: f32) {
            ARGS.lock()
                .unwrap()
                .push((this as usize as u32, dt.to_bits()));
        }
        let take = || core::mem::take(&mut *ARGS.lock().unwrap());

        let mut vtable = vec![0u32; 16].into_boxed_slice();
        let orig: x86::DtUpdateFn = fake_dt_update;
        let orig = orig as *const () as usize as u32;
        vtable[8] = orig;
        let vt = vtable.as_ptr() as usize as u32;
        let slot = &raw mut vtable[8] as usize as u32;
        let mut obj = vec![0u32; 0x100 / 4].into_boxed_slice();
        obj[0] = vt;
        obj[0x30 / 4] = 0x54AB_DF8C;
        let this = obj.as_mut_ptr().cast::<c_void>();
        let hook: x86::DtUpdateFn = x86::vehicle_dt_update_hook;
        let hook = hook as *const () as usize as u32;
        REGISTRY
            .install(
                &mut x86::LivePatcher,
                HookId::VehicleDtUpdate,
                slot,
                orig,
                hook,
            )
            .unwrap();
        VEHICLE_SPLIT.stats.reset();
        VEHICLE_SPLIT.bind(vt, 0x30, 0x54AB_DF8C, 2);
        VEHICLE_SPLIT.arm();
        let call = |this: *mut c_void, dt: f32| {
            // SAFETY: the slot holds our hook, which forwards to
            // `fake_dt_update`; both have the DtUpdate signature.
            unsafe {
                let f = core::mem::transmute::<usize, x86::DtUpdateFn>(vtable[8] as usize);
                f(this, dt);
            }
        };
        let split_before = VEHICLE_SPLIT_GATE.calls();
        // Kill switch latched (Shutdown): one bit-exact call.
        call(this, 0.023);
        assert_eq!(take(), vec![(this as usize as u32, 0.023f32.to_bits())]);
        // A fake `this` that is not mapped: one call, no fault.
        call(0xFFFF_0000 as *mut c_void, 0.125);
        assert_eq!(take(), vec![(0xFFFF_0000, 0.125f32.to_bits())]);
        // A drone: one call.
        obj[0x30 / 4] = 0xCAD3_7BD0;
        call(this, 0.023);
        assert_eq!(take().len(), 1);
        obj[0x30 / 4] = 0x54AB_DF8C;
        let x = VEHICLE_SPLIT.stats.snapshot();
        assert_eq!((x.car_frames, x.other_calls), (1, 2));
        assert_eq!((x.split_frames, x.car_updates), (0, 1));
        assert_eq!(x.pass[SplitPass::Tripped as usize], 1);
        assert_eq!(x.pass[SplitPass::CheckFailed as usize], 1);
        assert_eq!(x.pass[SplitPass::NotCar as usize], 1);
        assert_eq!(VEHICLE_SPLIT_GATE.calls(), split_before + 3);
        assert_eq!(VEHICLE_SPLIT_GATE.in_flight(), 0);
        // The split's live game calls: the kill switch is latched in this
        // binary, so the hook above never splits. Run split plans through
        // the same `LiveVehicleUpdateCalls` the hook uses.
        for (dt, k) in [(0.023f32, 2u32), (0.031, 3), (0.25, 4), (0.1, 3)] {
            let pieces = update_pieces(dt, k).unwrap();
            let plan = VehicleSplitPlan {
                car: true,
                kind: SplitKind::Split(pieces),
            };
            let mut calls = x86::LiveVehicleUpdateCalls {
                this,
                orig,
                calls: 0,
            };
            plan.run(dt, &mut calls);
            assert_eq!(calls.calls, k);
            let got = take();
            assert_eq!(got.len(), k as usize, "{dt} {k}");
            assert!(got.iter().all(|(t, _)| *t == this as usize as u32));
            let hs: Vec<f32> = got.iter().map(|(_, b)| f32::from_bits(*b)).collect();
            assert!(hs[..k as usize - 1].iter().all(|h| *h == pieces.step));
            assert_eq!(hs[k as usize - 1], pieces.last);
            let sum: f64 = hs.iter().map(|h| f64::from(*h)).sum();
            assert!(
                (sum - f64::from(dt)).abs() <= f64::from(dt) * 1e-6,
                "{dt} {k}"
            );
        }
        // A pass-through plan: the bit-exact `dt`, once.
        let mut calls = x86::LiveVehicleUpdateCalls {
            this,
            orig,
            calls: 0,
        };
        VehicleSplitPlan::pass(true, SplitPass::Tripped).run(0.023, &mut calls);
        assert_eq!(take(), vec![(this as usize as u32, 0.023f32.to_bits())]);
        VEHICLE_SPLIT.unbind();
        assert!(!VEHICLE_SPLIT.configured());
        // Unbound: the plain path, no planning.
        call(this, 0.05);
        assert_eq!(take(), vec![(this as usize as u32, 0.05f32.to_bits())]);
        assert_eq!(VEHICLE_SPLIT_GATE.calls(), split_before + 3);
        let u = REGISTRY.uninstall_all(&mut x86::LivePatcher);
        assert_eq!(u.restored, 1);
        assert_eq!(vtable[8], orig);
        VEHICLE_SPLIT.stats.reset();
    }

    /// §36.12 frame cap on the slot-8 hook, fake vtable and object: with the
    /// cap bound and armed and the kill switch latched, the hook (cartraffic
    /// object and the unreadable fake `this`) never waits and reads nothing
    /// raw. Then the real wait path ([`crate::frame_cap::FrameCap::on_frame`]
    /// with [`crate::frame_cap::StdPaceClock`], sleep + spin) runs on a
    /// local pacer at 100/s: the elapsed time is at least the sum of the
    /// periods and not wildly more.
    #[cfg(target_arch = "x86")]
    fn frame_cap_round_trip() {
        use core::ffi::c_void;
        use core::sync::atomic::AtomicU32;

        use crate::frame_cap::{CapOutcome, FRAME_CAP, FrameCap, Pace, StdPaceClock};
        use crate::hooks::HookId;

        static CALLS: AtomicU32 = AtomicU32::new(0);
        unsafe extern "thiscall" fn fake_dt_update(_this: *mut c_void, _dt: f32) {
            CALLS.fetch_add(1, Ordering::SeqCst);
        }
        const CAR: u32 = 0x54AB_DF8C;
        let mut vtable = vec![0u32; 16].into_boxed_slice();
        let orig: x86::DtUpdateFn = fake_dt_update;
        let orig = orig as *const () as usize as u32;
        vtable[8] = orig;
        let vt = vtable.as_ptr() as usize as u32;
        let slot = &raw mut vtable[8] as usize as u32;
        let mut obj = vec![0u32; 0x100 / 4].into_boxed_slice();
        obj[0] = vt;
        obj[0x30 / 4] = CAR;
        let this = obj.as_mut_ptr().cast::<c_void>();
        let hook: x86::DtUpdateFn = x86::vehicle_dt_update_hook;
        let hook = hook as *const () as usize as u32;
        REGISTRY
            .install(
                &mut x86::LivePatcher,
                HookId::VehicleDtUpdate,
                slot,
                orig,
                hook,
            )
            .unwrap();
        FRAME_CAP.stats.reset();
        FRAME_CAP.bind(CAR, 10);
        FRAME_CAP.arm();
        let call = |this: *mut c_void, dt: f32| {
            // SAFETY: the slot holds our hook, which forwards to
            // `fake_dt_update`; both have the DtUpdate signature.
            unsafe {
                let f = core::mem::transmute::<usize, x86::DtUpdateFn>(vtable[8] as usize);
                f(this, dt);
            }
        };
        // Kill switch latched: a 10/s cap would wait 100 ms per frame; none
        // of these calls waits.
        let t0 = std::time::Instant::now();
        for _ in 0..4 {
            call(this, 0.023);
            call(0xFFFF_0000 as *mut c_void, 0.023);
        }
        assert!(t0.elapsed() < std::time::Duration::from_millis(100));
        assert_eq!(CALLS.load(Ordering::SeqCst), 8);
        let x = FRAME_CAP.stats.snapshot();
        assert_eq!((x.capped, x.first, x.skipped, x.wait_ns), (0, 0, 8, 0));
        FRAME_CAP.unbind();
        assert_eq!(FRAME_CAP.period_ns(), 0);
        call(this, 0.023);
        assert_eq!(FRAME_CAP.stats.snapshot().skipped, 8, "unbound: plain path");
        let u = REGISTRY.uninstall_all(&mut x86::LivePatcher);
        assert_eq!(u.restored, 1);
        assert_eq!(vtable[8], orig);
        FRAME_CAP.stats.reset();

        // The real wait path, driven directly (the kill switch is latched in
        // this binary): 100/s for 6 frames = 5 periods of 10 ms.
        let fc = FrameCap::new();
        fc.bind(CAR, 100);
        fc.arm();
        let mut clock = StdPaceClock;
        let t0 = std::time::Instant::now();
        let first = fc.on_frame(CAR, false, &mut clock);
        assert!(matches!(
            first,
            CapOutcome::Car {
                pace: Pace::First,
                wait_ns: 0,
                ..
            }
        ));
        for _ in 0..5 {
            let o = fc.on_frame(CAR, false, &mut clock);
            assert!(matches!(o, CapOutcome::Car { .. }), "{o:?}");
            // Another instance never waits.
            assert_eq!(
                fc.on_frame(0xCAD3_7BD0, false, &mut clock),
                CapOutcome::NotCar
            );
        }
        let el = t0.elapsed();
        let s = fc.stats.snapshot();
        assert_eq!((s.first, s.capped + s.no_wait, s.other_calls), (1, 5, 5));
        assert!(el >= std::time::Duration::from_millis(50), "{el:?}");
        // One coarse-timer oversleep (15.6 ms) before the estimate learns
        // it, plus scheduling slack.
        assert!(el < std::time::Duration::from_millis(200), "{el:?}");
        assert!(s.mean_period_ms() >= 10.0, "{}", s.mean_period_ms());
    }

    /// §36.10 slot-37 stub on a fake vtable and object: `ret 4`
    /// `__thiscall` round trip, one bit-exact call of the original while the
    /// kill switch is latched (armed split, cartraffic handler; also with
    /// §36.16 extra sub-steps bound) and for a foreign handler; the object's
    /// step fields are never written by a pass-through.
    #[cfg(target_arch = "x86")]
    fn car_step_round_trip() {
        use core::ffi::c_void;
        use core::sync::atomic::AtomicU32;
        use std::sync::Mutex as StdMutex;

        use crate::car_step::{CarStepMode, PassReason};

        static ARGS: StdMutex<Vec<(u32, u32)>> = StdMutex::new(Vec::new());
        static SUBSTEPS: AtomicU32 = AtomicU32::new(0);

        static ORIG_SKIP: AtomicU32 = AtomicU32::new(0);
        unsafe extern "thiscall" fn fake_car_step(this: *mut c_void, dt: f32) {
            ORIG_SKIP.fetch_or(
                crate::substep_skip::SKIP_ACTIVE.load(Ordering::SeqCst),
                Ordering::SeqCst,
            );
            ARGS.lock()
                .unwrap()
                .push((this as usize as u32, dt.to_bits()));
        }
        unsafe extern "thiscall" fn fake_this_fn(_this: *mut c_void) {
            SUBSTEPS.fetch_add(1, Ordering::SeqCst);
        }

        let mut vtable = vec![0u32; 64].into_boxed_slice();
        let orig: x86::CarStepFn = fake_car_step;
        let orig = orig as *const () as usize as u32;
        let other: x86::CarThisFn = fake_this_fn;
        vtable[37] = orig;
        vtable[63] = other as *const () as usize as u32;
        let vt = vtable.as_ptr() as usize as u32;
        let slot = &raw mut vtable[37] as usize as u32;
        let mut obj = vec![0u32; 0x400 / 4].into_boxed_slice();
        obj[0] = vt;
        obj[0x30 / 4] = 0x54AB_DF8C;
        let this = obj.as_mut_ptr().cast::<c_void>();
        let l = profiles::CarStepLayout {
            substep_va: other as *const () as usize as u32,
            ..profiles::CarStepLayout::EA_10_3_6_0
        };
        let r = profiles::ResolvedCarStep {
            layout: l,
            slot_addr: slot,
            original: orig,
            vehicle_vtable: vt,
            handler_offset: 0x30,
            car_handler: 0x54AB_DF8C,
        };
        CAR_STEP.stats.reset();
        CAR_STEP.bind(&r, CarStepMode::Split(4));
        CAR_STEP.arm();
        let stub: x86::CarStepFn = x86::car_step_stub;
        let stub = stub as *const () as usize as u32;
        admit::install_car_step(&REGISTRY, &mut x86::LivePatcher, &r, stub).unwrap();
        let call = |this: *mut c_void, dt: f32| {
            // SAFETY: the slot holds our stub, which forwards to
            // `fake_car_step`; both have the slot-37 signature.
            unsafe {
                let f = core::mem::transmute::<usize, x86::CarStepFn>(vtable[37] as usize);
                f(this, dt);
            }
        };
        let take = || core::mem::take(&mut *ARGS.lock().unwrap());
        // Kill switch latched (Shutdown): one bit-exact call.
        call(this, 0.023);
        assert_eq!(take(), vec![(this as usize as u32, 0.023f32.to_bits())]);
        // A drone: one bit-exact call.
        obj[0x30 / 4] = 0xCAD3_7BD0;
        call(this, 0.023);
        assert_eq!(take().len(), 1);
        assert_eq!(SUBSTEPS.load(Ordering::SeqCst), 0);
        assert_eq!((obj[0x29c / 4], obj[0x2a0 / 4]), (0, 0), "never written");
        let x = CAR_STEP.stats.snapshot();
        assert_eq!((x.car_calls, x.other_calls), (1, 1));
        assert_eq!(x.pass[PassReason::Tripped as usize], 1);
        assert_eq!(x.pass[PassReason::NotCar as usize], 1);
        assert_eq!(CAR_STEP_GATE.in_flight(), 0);
        // The split's live game calls. The kill switch is latched in this
        // binary, so the stub above never splits: run a split plan through
        // the same `LiveCarStepCalls` the stub uses. Slot 63 once, then
        // each piece with `+0x29c` set before the sub-step and copied to
        // `+0x2a0` after it; the original is not called.
        static COSTS: AtomicU32 = AtomicU32::new(0);
        static STEPS: StdMutex<Vec<(u32, u32)>> = StdMutex::new(Vec::new());
        unsafe extern "thiscall" fn fake_cost(_this: *mut c_void) {
            COSTS.fetch_add(1, Ordering::SeqCst);
        }
        unsafe extern "thiscall" fn fake_substep(this: *mut c_void) {
            // SAFETY: `this` is the test's 0x400-byte object.
            let (h, last) = unsafe {
                let p = this.cast::<u8>();
                (
                    p.add(0x29c).cast::<u32>().read_unaligned(),
                    p.add(0x2a0).cast::<u32>().read_unaligned(),
                )
            };
            STEPS.lock().unwrap().push((h, last));
        }
        obj[0x30 / 4] = 0x54AB_DF8C;
        let cost: x86::CarThisFn = fake_cost;
        let sub: x86::CarThisFn = fake_substep;
        let (step, last) = (0.0100f32, 0.0030f32);
        let plan = crate::car_step::CarStepPlan {
            car: true,
            kind: crate::car_step::PlanKind::Split {
                pieces: crate::car_step::Pieces { k: 3, step, last },
                cost_fn: cost as *const () as usize as u32,
                extra: 0,
            },
        };
        let mut calls = x86::LiveCarStepCalls {
            this,
            orig,
            substep: sub as *const () as usize as u32,
            h_off: 0x29c,
            last_off: 0x2a0,
            t: crate::car_step::CallTimes::default(),
            skip: 0,
            spawn_off: 0,
            cells: false,
            cull_at_extra: None,
            probe: crate::substep_probe::ProbeFrame::OFF,
            tr: crate::two_rate::Frame::OFF,
            hw: false,
            pad: crate::car_pad::PadFrame::OFF,
        };
        plan.run(0.023, &mut calls);
        assert!(take().is_empty(), "a split never calls the original");
        assert_eq!(COSTS.load(Ordering::SeqCst), 1, "slot 63 once");
        assert_eq!(
            core::mem::take(&mut *STEPS.lock().unwrap()),
            vec![
                (step.to_bits(), 0),
                (step.to_bits(), step.to_bits()),
                (last.to_bits(), step.to_bits()),
            ],
            "(h, last h) seen by each sub-step"
        );
        assert_eq!(
            (obj[0x29c / 4], obj[0x2a0 / 4]),
            (last.to_bits(), last.to_bits())
        );
        assert_eq!(SUBSTEPS.load(Ordering::SeqCst), 0);
        // §36.34 pad, through the same `LiveCarStepCalls` the stub uses (the
        // kill switch of this binary is latched, so the pad reads its own
        // kill cell, bound here to a clear test cell; the hook is armed).
        // A fake sub-step spins 500 us. Walk with m = 3: each `substep`
        // measures the call (>= 500 us), then spins until 3 x that has
        // passed since the call's start; `t.substep_ns` adds the padded
        // time. Two calls: pieces 2, measured >= 1 ms, padded >= 3 x
        // measured, `t.substep_ns` == padded, wall >= padded. Then the
        // kill cell set: the third call is not padded (dead calls 1) and
        // adds only its measured time. Deltas only (fresh `PadFrame`).
        // Its `substep` calls write `+0x29c` / `+0x2a0` of the same object
        // (0.01 last); the block puts back what the split block left
        // there (`last`, `last`), which the budget block below checks it
        // never writes.
        {
            static PAD_KILL: AtomicU32 = AtomicU32::new(0);
            let steps_before = (obj[0x29c / 4], obj[0x2a0 / 4]);
            assert_eq!(steps_before, (last.to_bits(), last.to_bits()));
            unsafe extern "thiscall" fn slow_substep(_this: *mut c_void) {
                let t = std::time::Instant::now();
                while t.elapsed() < std::time::Duration::from_micros(500) {
                    core::hint::spin_loop();
                }
            }
            let slow: x86::CarThisFn = slow_substep;
            crate::car_pad::bind_kill(&PAD_KILL);
            PAD_KILL.store(0, Ordering::SeqCst);
            assert!(CAR_STEP.is_armed());
            let mut calls = x86::LiveCarStepCalls {
                this,
                orig,
                substep: slow as *const () as usize as u32,
                h_off: 0x29c,
                last_off: 0x2a0,
                t: crate::car_step::CallTimes::default(),
                skip: 0,
                spawn_off: 0,
                cells: false,
                cull_at_extra: None,
                probe: crate::substep_probe::ProbeFrame::OFF,
                tr: crate::two_rate::Frame::OFF,
                hw: false,
                pad: crate::car_pad::PadFrame::of(3, &plan),
            };
            let w0 = std::time::Instant::now();
            crate::car_step::CarStepCalls::substep(&mut calls, 0.0100);
            crate::car_step::CarStepCalls::substep(&mut calls, 0.0030);
            let wall = u64::try_from(w0.elapsed().as_nanos()).unwrap();
            let p = calls.pad;
            assert_eq!((p.pieces, p.passes, p.costs), (2, 0, 0));
            assert_eq!((p.zero, p.long, p.dead_calls), (0, 0, 0));
            assert!(p.measured_ns >= 1_000_000, "{p:?}");
            assert!(p.padded_ns >= 3 * p.measured_ns, "{p:?}");
            assert_eq!(calls.t.substep_ns, p.padded_ns, "the timing sees the pad");
            assert!(
                wall >= p.padded_ns && wall >= 3 * p.measured_ns,
                "{wall} {p:?}"
            );
            PAD_KILL.store(1, Ordering::SeqCst);
            let before = calls.t.substep_ns;
            crate::car_step::CarStepCalls::substep(&mut calls, 0.0100);
            assert_eq!(calls.pad.dead_calls, 1);
            assert_eq!(calls.pad.pieces, 2);
            let one = calls.t.substep_ns - before;
            assert!(one >= 500_000, "{one}");
            assert_eq!(
                (calls.pad.padded_ns, calls.pad.measured_ns),
                (p.padded_ns, p.measured_ns),
                "not padded"
            );
            crate::car_pad::bind_kill(KILL.reason_cell());
            assert_eq!(
                (obj[0x29c / 4], obj[0x2a0 / 4]),
                (step.to_bits(), step.to_bits()),
                "the pad block's last piece wrote 0.01"
            );
            obj[0x29c / 4] = steps_before.0;
            obj[0x2a0 / 4] = steps_before.1;
        }
        // §36.14 time budget bound: the stub reads the clock at entry and
        // feeds the estimators after the call. Kill switch latched: one
        // bit-exact call, estimators left cold.
        CAR_STEP.bind(&r, CarStepMode::MaxStep(0.0083));
        CAR_STEP.budget.bind(Some(0.3));
        CAR_STEP.arm();
        CAR_STEP.stats.reset();
        call(this, 0.023);
        assert_eq!(take(), vec![(this as usize as u32, 0.023f32.to_bits())]);
        assert_eq!(
            CAR_STEP.budget.estimates(),
            crate::car_budget::BudgetEstimates::default()
        );
        // A fake `this` no plan can read: one bit-exact call and no fault;
        // the timing code never touches `this`.
        let fake = 0xFFFF_0000usize as *mut c_void;
        call(fake, 0.023);
        assert_eq!(take(), vec![(0xFFFF_0000, 0.023f32.to_bits())]);
        let x = CAR_STEP.stats.snapshot();
        assert_eq!(x.pass[PassReason::Tripped as usize], 1);
        assert_eq!(x.pass[PassReason::CheckFailed as usize], 1);
        assert_eq!(x.budget_frames, 0);
        assert_eq!(
            (obj[0x29c / 4], obj[0x2a0 / 4]),
            (last.to_bits(), last.to_bits())
        );
        // The stub's after-call budget path on a split run through the same
        // `LiveCarStepCalls` (the kill switch keeps the stub from splitting).
        let bp = crate::car_step::BudgetedPlan {
            plan,
            want: 5,
            floor: 0,
        };
        let mut calls = x86::LiveCarStepCalls {
            this,
            orig,
            substep: sub as *const () as usize as u32,
            h_off: 0x29c,
            last_off: 0x2a0,
            t: crate::car_step::CallTimes::default(),
            skip: 0,
            spawn_off: 0,
            cells: false,
            cull_at_extra: None,
            probe: crate::substep_probe::ProbeFrame::OFF,
            tr: crate::two_rate::Frame::OFF,
            hw: false,
            pad: crate::car_pad::PadFrame::OFF,
        };
        let entry = crate::frame_cap::PaceClock::now_ns(&mut crate::frame_cap::StdPaceClock);
        bp.plan.run(0.023, &mut calls);
        CAR_STEP.record_budget_frame(&bp, 0.023, entry, calls.t);
        assert!(take().is_empty(), "a split never calls the original");
        assert_eq!(COSTS.load(Ordering::SeqCst), 2, "slot 63 once more");
        assert_eq!(core::mem::take(&mut *STEPS.lock().unwrap()).len(), 3);
        let x = CAR_STEP.stats.snapshot();
        assert_eq!(
            (
                x.budget_frames,
                x.budget_limited,
                x.budget_want,
                x.budget_run
            ),
            (1, 1, 5, 3)
        );
        let e = CAR_STEP.budget.estimates();
        assert_eq!(e.base_n, 0, "one frame: no period yet");
        assert!(e.c_n <= 1 && !e.warm());
        CAR_STEP.budget.bind(None);
        assert_eq!(CAR_STEP.budget.share(), None);
        // §36.38 floor bound (with the real invariant-TSC check, so the
        // stub also reads QueryThreadCycleTime and rdtsc at entry when the
        // CPU has one). Kill switch latched: one bit-exact call, floor
        // estimators cold; a fake `this`: one bit-exact call, no fault.
        CAR_STEP.bind(&r, CarStepMode::MaxStep(0.0083));
        let tsc = crate::car_budget::invariant_tsc();
        CAR_STEP.budget.bind_floor(Some(60), 0, tsc);
        assert_eq!(CAR_STEP.budget.cpu_wanted(), tsc);
        assert!(CAR_STEP.budget.bound());
        CAR_STEP.arm();
        CAR_STEP.stats.reset();
        call(this, 0.023);
        assert_eq!(take(), vec![(this as usize as u32, 0.023f32.to_bits())]);
        call(fake, 0.023);
        assert_eq!(take(), vec![(0xFFFF_0000, 0.023f32.to_bits())]);
        assert_eq!(
            CAR_STEP.budget.floor_estimates(),
            crate::car_budget::FloorEstimates::default()
        );
        let x = CAR_STEP.stats.snapshot();
        assert_eq!(x.pass[PassReason::Tripped as usize], 1);
        assert_eq!(x.pass[PassReason::CheckFailed as usize], 1);
        assert_eq!((x.budget_frames, x.floor_limited, x.floor_w), (0, 0, 0));
        // The live entry read: with an invariant TSC two reads give growing
        // thread cycles and TSC values.
        let a = crate::car_budget::read_entry(&mut crate::car_budget::LiveFloorClock, tsc);
        let mut spin = 0u64;
        for i in 0..200_000u64 {
            spin = core::hint::black_box(spin.wrapping_add(i));
        }
        let b = crate::car_budget::read_entry(&mut crate::car_budget::LiveFloorClock, tsc);
        assert!(b.ns >= a.ns);
        if tsc {
            let ((th0, ts0), (th1, ts1)) = (a.cycles.unwrap(), b.cycles.unwrap());
            assert!(th1 > th0 && ts1 > ts0, "{a:?} {b:?}");
            assert!(th1 - th0 <= 2 * (ts1 - ts0), "{a:?} {b:?}");
        } else {
            assert_eq!((a.cycles, b.cycles), (None, None));
        }
        CAR_STEP.budget.bind_floor(None, 0, false);
        assert!(!CAR_STEP.budget.bound());
        // §36.16 extra sub-steps bound and armed. Kill switch latched: one
        // bit-exact call; a fake `this` no plan can read: one bit-exact call
        // and no fault.
        CAR_STEP.bind(&r, CarStepMode::Split(2));
        CAR_STEP.bind_extra(3);
        CAR_STEP.arm();
        CAR_STEP.stats.reset();
        let before = (obj[0x29c / 4], obj[0x2a0 / 4]);
        call(this, 0.023);
        assert_eq!(take(), vec![(this as usize as u32, 0.023f32.to_bits())]);
        call(fake, 0.023);
        assert_eq!(take(), vec![(0xFFFF_0000, 0.023f32.to_bits())]);
        assert_eq!((obj[0x29c / 4], obj[0x2a0 / 4]), before, "never written");
        let x = CAR_STEP.stats.snapshot();
        assert_eq!(x.pass[PassReason::Tripped as usize], 1);
        assert_eq!(x.pass[PassReason::CheckFailed as usize], 1);
        assert_eq!((x.split_frames, x.extra_frames), (0, 0));
        // An extra plan through the same `LiveCarStepCalls` the stub uses:
        // slot 63 once, the two physics pieces, then three pieces of
        // `EXTRA_STEP`, each with the same `+0x29c` / `0x736080` / `+0x2a0`
        // sequence; the original is not called.
        use crate::car_step::EXTRA_STEP;
        let pieces = crate::car_step::extra_pieces(0.023, 2, 3).unwrap();
        let plan = crate::car_step::CarStepPlan {
            car: true,
            kind: crate::car_step::PlanKind::Split {
                pieces,
                cost_fn: cost as *const () as usize as u32,
                extra: 3,
            },
        };
        let mut calls = x86::LiveCarStepCalls {
            this,
            orig,
            substep: sub as *const () as usize as u32,
            h_off: 0x29c,
            last_off: 0x2a0,
            t: crate::car_step::CallTimes::default(),
            skip: 0,
            spawn_off: 0,
            cells: false,
            cull_at_extra: None,
            probe: crate::substep_probe::ProbeFrame::OFF,
            tr: crate::two_rate::Frame::OFF,
            hw: false,
            pad: crate::car_pad::PadFrame::OFF,
        };
        // The kill-switch call above was a car frame: it counted one engine
        // step. Count the extra plan on its own.
        CAR_STEP.stats.reset();
        plan.run(0.023, &mut calls);
        CAR_STEP.stats.record(&plan, 0.023, calls.t);
        assert!(take().is_empty(), "an extra plan never calls the original");
        assert_eq!(COSTS.load(Ordering::SeqCst), 3, "slot 63 once more");
        let (s, l, e) = (
            pieces.step.to_bits(),
            pieces.last.to_bits(),
            EXTRA_STEP.to_bits(),
        );
        assert_eq!(
            core::mem::take(&mut *STEPS.lock().unwrap()),
            vec![(s, before.1), (l, s), (e, l), (e, e), (e, e)],
            "(h, last h) seen by each sub-step"
        );
        assert_eq!((obj[0x29c / 4], obj[0x2a0 / 4]), (e, e));
        let h_sum = f64::from(pieces.step) + f64::from(pieces.last) + 3.0 * f64::from(EXTRA_STEP);
        assert!((h_sum - f64::from(0.023f32)).abs() < 1e-9);
        let x = CAR_STEP.stats.snapshot();
        assert_eq!(
            (x.split_frames, x.substeps, x.extra_frames, x.extra_substeps),
            (1, 2, 1, 3)
        );
        assert_eq!(x.extra_physics, 2);
        assert_eq!(x.extra_ns, calls.t.extra_ns);
        assert_eq!(x.substep_ns, calls.t.substep_ns);
        assert_eq!(SUBSTEPS.load(Ordering::SeqCst), 0);

        // §36.27: an OFF block with split 2 (extra cleared by `bind`).
        // `ALT` bound (block 30, phase 1) and fed minute 0: (0 / 30) & 1 =
        // 0 != 1 → OFF.
        {
            use crate::alt_block::{ALT, ClockRead, OFF, ON};
            use crate::car_step::{BudgetedPlan, PlanKind};
            CAR_STEP.bind(&r, CarStepMode::Split(2));
            CAR_STEP.arm();
            CAR_STEP.stats.reset();
            let clock = crate::car_step::GameClock {
                vehicle_vtable: vt,
                handler_offset: 0x30,
                car_handler: 0x54AB_DF8C,
                vehicle_sim_offset: 0x44,
                sim_vtable: 0,
                minutes_offset: 0x17a0,
            };
            ALT.bind(30, 1, &clock);
            ALT.begin_frame(ClockRead::Minute(0));
            assert!(ALT.is_off());
            let before = (obj[0x29c / 4], obj[0x2a0 / 4]);
            let costs0 = COSTS.load(Ordering::SeqCst);
            // A1. Through the stub. The kill switch is latched in this
            // binary and comes before the phase: the plan is `tripped`,
            // one bit-exact call. The stub records the car frame under
            // OFF: sub-steps = ceil(0.023 / 0.1) = 1; ON stays 0.
            call(this, 0.023);
            assert_eq!(take(), vec![(this as usize as u32, 0.023f32.to_bits())]);
            let x = CAR_STEP.stats.snapshot();
            assert_eq!(
                (
                    x.pass[PassReason::Tripped as usize],
                    x.pass[PassReason::AltOff as usize]
                ),
                (1, 0)
            );
            let a = ALT.snapshot();
            assert_eq!((a.substeps[OFF], a.substeps[ON]), (1, 0), "A1");
            assert_eq!(a.step_ns[ON], 0);
            // A2. The plan the stub makes with the kill switch clear,
            // through a fresh fail-closed reader on the fake object: ON =
            // split 2 (k 2, no extra); OFF = the plain pass-through
            // `alt_off`.
            let mem = InProcessMemory::new();
            let t = this as usize as u32;
            let on = CAR_STEP.plan_alt(&mem, t, 0.023, false, false);
            assert!(matches!(
                on.plan.kind,
                PlanKind::Split {
                    pieces: crate::car_step::Pieces { k: 2, .. },
                    extra: 0,
                    ..
                }
            ));
            let off = CAR_STEP.plan_alt(&mem, t, 0.023, false, true);
            assert_eq!(off, BudgetedPlan::pass(true, PassReason::AltOff));
            // Run through the stub's `LiveCarStepCalls`: ONE original call
            // with the full dt; no slot 63, no sub-step, the step fields
            // untouched. Counted: pass alt_off 1 (pass frames 2 with A1),
            // OFF sub-steps 1 + 1 = 2.
            let mut calls = x86::LiveCarStepCalls {
                this,
                orig,
                substep: sub as *const () as usize as u32,
                h_off: 0x29c,
                last_off: 0x2a0,
                t: crate::car_step::CallTimes::default(),
                skip: 0,
                spawn_off: 0,
                cells: false,
                cull_at_extra: None,
                probe: crate::substep_probe::ProbeFrame::OFF,
                tr: crate::two_rate::Frame::OFF,
                hw: false,
                pad: crate::car_pad::PadFrame::OFF,
            };
            off.plan.run(0.023, &mut calls);
            CAR_STEP.stats.record(&off.plan, 0.023, calls.t);
            ALT.record_step(true, &off.plan, 0.023, calls.t);
            assert_eq!(
                take(),
                vec![(t, 0.023f32.to_bits())],
                "A2: one original, full dt"
            );
            assert_eq!(COSTS.load(Ordering::SeqCst), costs0, "A2: no slot 63");
            assert!(STEPS.lock().unwrap().is_empty(), "A2: no sub-step");
            assert_eq!(
                (obj[0x29c / 4], obj[0x2a0 / 4]),
                before,
                "A2: never written"
            );
            let x = CAR_STEP.stats.snapshot();
            assert_eq!(x.pass[PassReason::AltOff as usize], 1);
            assert_eq!((x.car_calls, x.pass_frames, x.split_frames), (2, 2, 0));
            let a = ALT.snapshot();
            assert_eq!((a.substeps[OFF], a.substeps[ON]), (2, 0), "A2");
            assert_eq!(a.frames, [1, 0], "one OFF frame evaluated");
            ALT.unbind();
            ALT.reset();
            assert!(!ALT.is_off());
            // Back to the state of the next blocks.
            CAR_STEP.bind(&r, CarStepMode::Split(2));
            CAR_STEP.bind_extra(3);
            CAR_STEP.arm();
            CAR_STEP.stats.reset();
        }

        // §36.17: skips bound. A pass-through (kill switch latched) clears
        // a stale skip bit at entry: the original never sees one.
        use crate::substep_skip::{SKIP_ACTIVE, SUBSTEP, SkipGroup};
        let mask = SkipGroup::Follow.bit() | SkipGroup::Spawn.bit();
        SUBSTEP.bind(mask, true, 0x2bc);
        CAR_STEP.stats.reset();
        SKIP_ACTIVE.store(mask, Ordering::SeqCst);
        ORIG_SKIP.store(0, Ordering::SeqCst);
        call(this, 0.023);
        assert_eq!(take().len(), 1);
        assert_eq!(
            ORIG_SKIP.load(Ordering::SeqCst),
            0,
            "no bit on a pass-through"
        );
        assert_eq!(SKIP_ACTIVE.load(Ordering::SeqCst), 0);
        let x = CAR_STEP.stats.snapshot();
        assert_eq!(x.skips, [0; crate::substep_skip::GROUPS]);
        // The extra plan through `LiveCarStepCalls` with the skip bits: set
        // only around the three extra pieces (never on slot 63 or a
        // physics piece), clear after; `+0x2bc`, zeroed by the body on a
        // piece that skips the spawn service, gets its value back.
        static SEEN_SKIP: StdMutex<Vec<(u32, u32)>> = StdMutex::new(Vec::new());
        unsafe extern "thiscall" fn fake_skip_substep(this: *mut c_void) {
            let bits = SKIP_ACTIVE.load(Ordering::SeqCst);
            // SAFETY: `this` is the test's 0x400-byte object.
            let h = unsafe { this.cast::<u8>().add(0x29c).cast::<u32>().read_unaligned() };
            SEEN_SKIP.lock().unwrap().push((h, bits));
            // The body zeroes `+0x2bc` before its spawn loop; the spawn
            // service (when it runs) adds the queue lengths.
            let v = if bits & SkipGroup::Spawn.bit() == 0 {
                40
            } else {
                0
            };
            // SAFETY: as above.
            unsafe {
                this.cast::<u8>()
                    .add(0x2bc)
                    .cast::<u32>()
                    .write_unaligned(v)
            };
        }
        unsafe extern "thiscall" fn fake_skip_cost(_this: *mut c_void) {
            SEEN_SKIP
                .lock()
                .unwrap()
                .push((0, SKIP_ACTIVE.load(Ordering::SeqCst)));
        }
        let skip_sub: x86::CarThisFn = fake_skip_substep;
        let skip_cost: x86::CarThisFn = fake_skip_cost;
        let plan = crate::car_step::CarStepPlan {
            car: true,
            kind: crate::car_step::PlanKind::Split {
                pieces,
                cost_fn: skip_cost as *const () as usize as u32,
                extra: 3,
            },
        };
        let skip_calls = |skip: u32| x86::LiveCarStepCalls {
            this,
            orig,
            substep: skip_sub as *const () as usize as u32,
            h_off: 0x29c,
            last_off: 0x2a0,
            t: crate::car_step::CallTimes::default(),
            skip,
            spawn_off: 0x2bc,
            cells: true,
            cull_at_extra: None,
            probe: crate::substep_probe::ProbeFrame::OFF,
            tr: crate::two_rate::Frame::OFF,
            hw: false,
            pad: crate::car_pad::PadFrame::OFF,
        };
        obj[0x2bc / 4] = 17;
        let mut calls = skip_calls(mask);
        plan.run(0.023, &mut calls);
        assert!(take().is_empty());
        assert_eq!(
            core::mem::take(&mut *SEEN_SKIP.lock().unwrap()),
            vec![(0, 0), (s, 0), (l, 0), (e, mask), (e, mask), (e, mask)],
            "(h, skip bits) seen by slot 63 and each sub-step"
        );
        assert_eq!(
            SKIP_ACTIVE.load(Ordering::SeqCst),
            0,
            "clear after the frame"
        );
        assert_eq!(obj[0x2bc / 4], 40, "the last real spawn pass's value");
        assert_eq!((obj[0x29c / 4], obj[0x2a0 / 4]), (e, e));
        assert!(
            calls.cull_at_extra.is_some(),
            "cull cells noted at the first extra piece"
        );
        // Without `spawn` in the mask, `+0x2bc` is left as the body wrote it.
        let mut calls = skip_calls(SkipGroup::Follow.bit());
        plan.run(0.023, &mut calls);
        assert_eq!(
            core::mem::take(&mut *SEEN_SKIP.lock().unwrap())
                .iter()
                .map(|&(_, b)| b)
                .collect::<Vec<_>>(),
            vec![
                0,
                0,
                0,
                SkipGroup::Follow.bit(),
                SkipGroup::Follow.bit(),
                SkipGroup::Follow.bit()
            ]
        );
        assert_eq!(obj[0x2bc / 4], 40);
        // Disarmed while the frame runs (a quiesce from another thread):
        // the extra pieces run whole.
        CAR_STEP.disarm();
        let mut calls = skip_calls(mask);
        plan.run(0.023, &mut calls);
        assert!(
            core::mem::take(&mut *SEEN_SKIP.lock().unwrap())
                .iter()
                .all(|&(_, b)| b == 0)
        );
        assert_eq!(SKIP_ACTIVE.load(Ordering::SeqCst), 0);
        CAR_STEP.arm();
        // Folding: cells of a car frame reach the counters once.
        crate::substep_skip::SKIP_CELLS[5].store(2, Ordering::SeqCst);
        crate::substep_skip::CULL_CELLS[0].store(1, Ordering::SeqCst);
        CAR_STEP.stats.reset();
        CAR_STEP
            .stats
            .record_cells(&crate::substep_skip::take_cells(None));
        let x = CAR_STEP.stats.snapshot();
        assert_eq!(x.skips[SkipGroup::Follow as usize], 2);
        assert_eq!(x.cull_counts(0).calls, 1);
        SUBSTEP.unbind();
        CAR_STEP.stats.reset();

        CAR_STEP.bind_extra(0);
        CAR_STEP.disarm();
        let u = REGISTRY.uninstall_all(&mut x86::LivePatcher);
        assert_eq!(u.restored, 1);
        assert_eq!(vtable[37], orig);
        CAR_STEP.stats.reset();
    }

    /// `cTransportPipe::DtUpdate` sub-step stub on a fake vtable: `ret 4`
    /// `__thiscall` round trip, bit-exact single call while the kill switch
    /// is latched (even with sub-stepping armed) and when disarmed.
    #[cfg(target_arch = "x86")]
    fn pipe_dt_update_substep_round_trip() {
        use core::ffi::c_void;
        use core::sync::atomic::AtomicU32;
        use std::sync::Mutex as StdMutex;

        use crate::hooks::HookId;

        static CALLS: AtomicU32 = AtomicU32::new(0);
        static LAST_THIS: AtomicU32 = AtomicU32::new(0);
        static ARGS: StdMutex<Vec<u32>> = StdMutex::new(Vec::new());

        unsafe extern "thiscall" fn fake_pipe_dt_update(this: *mut c_void, dt: f32) {
            CALLS.fetch_add(1, Ordering::SeqCst);
            LAST_THIS.store(this as usize as u32, Ordering::SeqCst);
            ARGS.lock().unwrap().push(dt.to_bits());
        }

        let mut vtable = vec![0u32; 32].into_boxed_slice();
        let orig: x86::PipeDtUpdateFn = fake_pipe_dt_update;
        let orig = orig as *const () as usize as u32;
        vtable[8] = orig;
        let slot = &raw mut vtable[8] as usize as u32;
        let stub: x86::PipeDtUpdateFn = x86::pipe_dt_update_substep_stub;
        let stub = stub as *const () as usize as u32;
        REGISTRY
            .install(
                &mut x86::LivePatcher,
                HookId::PipeDtUpdateSubstep,
                slot,
                orig,
                stub,
            )
            .unwrap();
        let call = |dt: f32| {
            // SAFETY: the slot holds our stub, which forwards to
            // `fake_pipe_dt_update`; both have the `DtUpdate(dt)` signature.
            unsafe {
                let f = core::mem::transmute::<usize, x86::PipeDtUpdateFn>(vtable[8] as usize);
                f(0x0ddc_0ffe as *mut c_void, dt);
            }
        };
        let take = || core::mem::take(&mut *ARGS.lock().unwrap());
        // Kill switch latched (Shutdown) and disarmed: one bit-exact call.
        SPEED_SUBSTEP.arm(&SpeedModConfig::new(4.0).unwrap());
        call(0.128);
        assert_eq!(take(), vec![0.128f32.to_bits()]);
        assert_eq!(LAST_THIS.load(Ordering::SeqCst), 0x0ddc_0ffe);
        SPEED_SUBSTEP.disarm();
        call(0.128);
        assert_eq!(take().len(), 1);
        // (The sticky Shutdown trip cannot be re-armed here; the adaptive
        // plan and the round-robin replay are covered by the portable
        // `speed_mod` tests and `no_alloc`.)
        assert_eq!(PIPE_SUBSTEP_GATE.in_flight(), 0);
        assert_eq!(CALLS.load(Ordering::SeqCst), 2);
        let r = REGISTRY.uninstall_all(&mut x86::LivePatcher);
        assert_eq!(r.restored, 1);
        assert_eq!(vtable[8], orig);
    }

    /// `LivePatcher` E8 displacement CAS on a real RWX-protected buffer.
    #[cfg(target_arch = "x86")]
    fn live_rel32_patcher_round_trip() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READ, VirtualAlloc, VirtualProtect,
        };

        use crate::hooks::SlotPatcher;
        // SAFETY: fresh private page.
        let page = unsafe {
            VirtualAlloc(
                core::ptr::null(),
                4096,
                MEM_COMMIT | MEM_RESERVE,
                windows_sys::Win32::System::Memory::PAGE_READWRITE,
            )
        } as usize as u32;
        assert_ne!(page, 0);
        let call_va = page + 0x33; // displacement at +0x34 (offset 4 in its block)
        let code: [u8; 5] = [0xe8, 0x6b, 0xaf, 0xff, 0xff];
        // SAFETY: inside the fresh page.
        unsafe {
            core::ptr::copy_nonoverlapping(code.as_ptr(), call_va as usize as *mut u8, 5);
        }
        let mut old = 0;
        // SAFETY: our page.
        unsafe { VirtualProtect(page as usize as _, 4096, PAGE_EXECUTE_READ, &mut old) };
        let mut lp = x86::LivePatcher;
        assert_eq!(lp.read_code_u8(call_va), Some(0xe8));
        assert_eq!(lp.read_rel32(call_va + 1), Some(0xffff_af6b));
        assert_eq!(lp.swap_rel32(call_va + 1, 1, 2), Err(0xffff_af6b));
        lp.swap_rel32(call_va + 1, 0xffff_af6b, 0x1234_5678)
            .unwrap();
        assert_eq!(lp.read_rel32(call_va + 1), Some(0x1234_5678));
        assert_eq!(lp.read_code_u8(call_va), Some(0xe8), "opcode untouched");
        lp.swap_rel32(call_va + 1, 0x1234_5678, 0xffff_af6b)
            .unwrap();
        assert_eq!(lp.read_rel32(call_va + 1), Some(0xffff_af6b));
        // Straddling an 8-byte block: refused.
        assert_eq!(lp.swap_rel32(page + 0x35, 0, 0), Err(0));

        // v4.2b code words: 4-byte operand and 8-byte detour block.
        let op = page + 0x40;
        let blk = page + 0x48;
        let mut old = 0;
        // SAFETY: our page.
        unsafe {
            VirtualProtect(
                page as usize as _,
                4096,
                windows_sys::Win32::System::Memory::PAGE_READWRITE,
                &mut old,
            );
            core::ptr::write(op as usize as *mut u32, 0x00d2_2dd0);
            core::ptr::write(blk as usize as *mut u64, 0x1424_7c8b_5756_5553);
            VirtualProtect(page as usize as _, 4096, PAGE_EXECUTE_READ, &mut old);
        }
        assert_eq!(lp.swap_code_u32(op, 1, 2), Err(0x00d2_2dd0));
        assert_eq!(lp.swap_code_u32(op + 2, 1, 2), Err(0), "unaligned");
        lp.swap_code_u32(op, 0x00d2_2dd0, 0x00d2_13c8).unwrap();
        assert_eq!(lp.read_slot(op), Some(0x00d2_13c8));
        assert_eq!(lp.read_code_u64(blk), Some(0x1424_7c8b_5756_5553));
        assert_eq!(lp.read_code_u64(blk + 4), None, "unaligned");
        lp.swap_code_u64(blk, 0x1424_7c8b_5756_5553, 0x9090_90ff_ffff_ffe9)
            .unwrap();
        assert_eq!(lp.read_code_u64(blk), Some(0x9090_90ff_ffff_ffe9));
        assert_eq!(lp.swap_code_u64(blk, 0, 1), Err(0x9090_90ff_ffff_ffe9));
        // The trampoline is allocated once and reused for the same bytes.
        let stolen = [0x53, 0x55, 0x56, 0x57, 0x8b, 0x7c, 0x24, 0x14];
        let t = x86::trampoline_for(0x0072_0a60, stolen).unwrap();
        assert_eq!(x86::trampoline_for(0x0072_0a60, stolen), Some(t));
        assert_eq!(x86::trampoline_for(0x0072_0a60, [0; 8]), None);

        // Ultra-Cheetah: straddling (`+0x85`, crosses `+0x88`, like
        // `0x41b4cd`) and in-block (`+0xa3`, offset 3, like `0x76d69b`)
        // `movss [abs32]` operands, redirected to the real DLL cell.
        use crate::hooks::{HookId, HookRegistry, read_abs_operand};
        use crate::speed_mod::SPEED_CAP_F32;
        let clamp = page + 0x81;
        let cheetah = page + 0x9f;
        let two = page + 0xc0;
        let clamp_bytes: [u8; 19] = {
            let mut b = crate::profiles::SPEED_CLAMP_BYTES;
            b[4..8].copy_from_slice(&two.to_le_bytes());
            b
        };
        let mut cheetah_bytes = crate::profiles::SPEED_CHEETAH_BYTES;
        cheetah_bytes[4..8].copy_from_slice(&two.to_le_bytes());
        // SAFETY: our page.
        unsafe {
            VirtualProtect(
                page as usize as _,
                4096,
                windows_sys::Win32::System::Memory::PAGE_READWRITE,
                &mut old,
            );
            core::ptr::copy_nonoverlapping(clamp_bytes.as_ptr(), clamp as usize as *mut u8, 19);
            core::ptr::copy_nonoverlapping(cheetah_bytes.as_ptr(), cheetah as usize as *mut u8, 8);
            core::ptr::write(two as usize as *mut f32, 2.0);
            VirtualProtect(page as usize as _, 4096, PAGE_EXECUTE_READ, &mut old);
        }
        assert!(!crate::hooks::rel32_fits_atomic_block(clamp + 4));
        assert!(crate::hooks::rel32_fits_atomic_block(cheetah + 4));
        let cell = SPEED_CAP_F32.va();
        let reg = HookRegistry::new();
        reg.install_abs_operand(
            &mut lp,
            HookId::SpeedClampOperand,
            clamp,
            &crate::profiles::SPEED_CLAMP_PREFIX,
            two,
            cell,
        )
        .unwrap();
        reg.install_abs_operand(
            &mut lp,
            HookId::SpeedCheetahOperand,
            cheetah,
            &crate::profiles::SPEED_CHEETAH_PREFIX,
            two,
            cell,
        )
        .unwrap();
        let read = |va: u32, n: usize| -> Vec<u8> {
            // SAFETY: inside our committed page.
            unsafe { core::slice::from_raw_parts(va as usize as *const u8, n) }.to_vec()
        };
        let mut want = clamp_bytes;
        want[4..8].copy_from_slice(&cell.to_le_bytes());
        assert_eq!(
            read(clamp, 19),
            want,
            "complete new instruction, guard gone"
        );
        assert_eq!(read_abs_operand(&lp, clamp), Some(cell));
        assert_eq!(read_abs_operand(&lp, cheetah), Some(cell));
        // The redirected operand dereferences to the live cell.
        // SAFETY: `cell` is our static.
        let via = |va: u32| unsafe { core::ptr::read_volatile(va as usize as *const f32) };
        assert_eq!(via(read_abs_operand(&lp, clamp).unwrap()), 2.0);
        let r = reg.uninstall_all(&mut lp);
        assert_eq!((r.restored, r.abandoned), (2, 0));
        assert_eq!(read(clamp, 19), clamp_bytes.to_vec());
        assert_eq!(read(cheetah, 8), cheetah_bytes.to_vec());
        assert_eq!(via(two), 2.0, "original constant never written");
    }
}
