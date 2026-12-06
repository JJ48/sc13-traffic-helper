//! In-process SimCity (2013) runtime — Simoder native DLL mod (Milestone 2a).
//!
//! Built as an `i686-pc-windows-msvc` `cdylib` exporting the Simoder Native
//! ABI v1 lifecycle (`SdPrepare`, `SdAdmit`, `SdQuiesce`, `SdDrain`), and as a
//! portable `rlib` whose core logic unit-tests on any host:
//!
//! * [`abi`]: byte-exact `#[repr(C, packed(4))]` mirror of
//!   `Simoder-SDK/Native/abi_v1.h` with compile-time layout assertions.
//! * [`lifecycle`]: owner-checked Simoder lifecycle state machine.
//! * [`admit`]: two-phase `SdAdmit` (every optional target resolved on the
//!   pristine image before the first hook is installed) and the portable
//!   call-site group / OD install sequence.
//! * [`profiles`]: multi-build profile resolver. Hook targets are verified
//!   against live decrypted memory (PE identity, MSVC RTTI, vtable slots,
//!   code signatures) and the runtime fails closed to vanilla on any
//!   mismatch.
//! * [`hooks`]: single-owner vtable-slot hook registry (CAS install,
//!   reverse-order uninstall), `catch_unwind` panic barrier with in-flight
//!   accounting, and an MXCSR / x87 control-word guard.
//! * [`killswitch`]: atomic bypass kill switch (never live-unhooks).
//! * [`memory`]: 32-bit engine address-space abstraction (`u32` addresses),
//!   with a sparse test implementation and a `VirtualQuery`-checked live one.
//! * [`mirror`]: typed read-only views of the road graph, per-link live loads
//!   and car congestion vectors, synced into `traffic_solver::graph`.
//! * [`bpr_writer`]: continuous, EMA-damped BPR car congestion pricing into
//!   `SC::cTransportVehicle +0x84 / +0x94` with hysteresis and zero
//!   steady-state allocation.
//! * [`session`]: the main-thread tick that ties mirror, BPR writer, and
//!   adaptive signals together.
//! * [`signals`]: per-intersection adaptive traffic-signal controller writing
//!   into `geom = [cTransportVehicle + 0xdc]`.
//! * [`bus_dispatch`]: Phase 2b/3a bus & transit stop de-clumping bridge over
//!   `cVehicleAgent + 0xcc` waypoint queues, with the opt-in (`SC13_BUS_DECLUMP=1`)
//!   live `0x733df0` `DispatchToWaypoint` call-site hook and `Sc13BusStatus`.
//! * [`flow_writer`]: Phase 3a off-thread multithreaded Rust flow-field
//!   producer (`AsyncFlowProducer`) and main-thread `LpaSlot` write-back.
//! * [`od_persist`]: Phase 3c (§29.3) live persistent OD binding
//!   ("merry-go-round" fix): fixed-capacity home <-> workplace roster,
//!   stamped per-transaction pin table, `ReserveStops` filter, and
//!   zero-alloc per-target reverse-SPT route cache; opt-in
//!   (`SC13_OD_PERSIST=1`) live wiring on six `E8` call sites (`SelectKey`
//!   ×2, `ScanStop` ×4 inside `ReserveStops`, §33; three straddling, guarded
//!   `jmp $` patch) with the §33 `[V]` live readers (agent map, trip cargo,
//!   waypoint capacity / occupancy, content-DB cargo IDs), steering through
//!   the hysteresis `ShiftRefill` hook point, and `Sc13OdStatus`.
//! * [`hyst_replan`]: v4.2a link-entry hysteresis (`H_i`) on the committed
//!   next hop: `ShiftRefill` wrapper on the two §28.4 `E8` call sites, pure
//!   gate/decision core, lock-free counters.
//! * [`lane_opt`]: v4.2b opt-in lane optimisation: the 35 m lane-change
//!   veto operand patch (`0x731e7c`) and the cached, room-based entry lane
//!   behind an 8-byte detour of `0x720a60` (fixed lock-free table, freeze
//!   points only, zero steady-state allocation).
//! * [`stopline_nudge`]: v4.2b §30 stop-line re-evaluation without a code
//!   patch: zeroes the stuck timer (`agent + 0x180`) of stopped lane leaders
//!   whose committed hop is worse than the best by more than `H_i`, so
//!   vanilla's own stuck block (`0x733ad1`) re-plans them on the next
//!   substep (pre-allocated cooldown table, zero steady-state allocation).
//! * [`speed_mod`]: Ultra-Cheetah (`SC13_SPEED_MULT` 1×–4× Cheetah, any
//!   preset): the clamp (`0x41b4cd`, straddling, guarded `jmp $` patch) and
//!   Cheetah button (`0x76d69b`) `2.0f` operands redirected to a DLL-owned
//!   cell that drops back to `2.0` on kill switch / quiesce / drain, plus a
//!   soft-checked live `App + 0x184` boost, and the §36.6 (B″) adaptive
//!   pipe hook on `cTransportPipe::DtUpdate` (vtable slot `0xD27344`, `k =
//!   ceil(live speed / 2.0)`: the original once per frame, split only when
//!   `dt >= 0.95`, plus `k - steps` cheap round-robin route refreshes, so
//!   the utility network keeps its retail field refreshes per game minute
//!   without repeating the O(all pools) pass).
//! * [`car_step`]: §36.10 car step split on `cTransportVehicle` vtable slot
//!   37 (`SC13_CAR_STEP_SPLIT` / `SC13_CAR_STEP_MAX`, cartraffic only): slot
//!   63 once, then `k` sub-steps of `0x736080`, or the original once with
//!   the bit-exact `dt`; per-part timing and an hourly log line.
//! * [`fast_step`]: §36.19 exact memos inside the car sub-step: the
//!   agent-map lookup (`0x7232d0` / `0x728e30`, invalidated at the erase
//!   `0x726460` and the clear `0x725950`; `SC13_FAST_AGENT_LOOKUP`) and the
//!   curve table `0x6c68e0` (`SC13_FAST_CURVE_TABLE`), each `verify` or
//!   `on`, behind five 8-byte entry detours.
//! * [`leader_credit`]: §36.21 leader credit at the car-following leader
//!   gap (`SC13_LEADER_CREDIT`): one `E8` redirect at `0x73557a` (`call
//!   0x71f170` in `0x735300`); the follower gets credit for the road its
//!   leader vacates in the same sub-step, as a softer brake (`g + C`) or a
//!   conversion to "not following" (`*pOut = -1`, `FLT_MAX`).
//! * [`step_fix`]: §36.31 one switch for the car-step fix
//!   (`SC13_STEP_FIX=off|credit|budget|fixed|helper`): a level that stands
//!   for values of `SC13_LEADER_CREDIT`, `SC13_CAR_STEP_MAX` and
//!   `SC13_CAR_STEP_FLOOR_FPS` (§36.38), or (`helper`, §36.53) of
//!   `SC13_MICRO_STEP`, `SC13_MICRO_START` and `SC13_MICRO_RULES`, resolved
//!   before the settings are read (settings only: no hook of its own).
//! * [`horizon`]: §36.23 horizon readers (`SC13_HORIZON_FACTOR` /
//!   `SC13_HORIZON_STEP`, `SC13_HORIZON_READERS`): the car's horizon
//!   `[A+0x164]` recomputed in the game's order with a reference step,
//!   after an exact self-test; stage 1 `all` rewrites it after `0x72e2c0`
//!   (`0x735e29`, `0x735ecc`), the readers `curve` (`0x735be5`),
//!   `stopline` (`0x73602b`) and `stopline_box` (`0x735f61`) swap it around
//!   one call and restore it; §36.25 `SC13_HORIZON_GROUPS` (each reader
//!   only for its `transIdx & 7` group) and `SC13_GROUP_SPEED` (per-group
//!   speed samples at the links site `0x735ecc`); §36.26
//!   `SC13_HORIZON_STUB=lean|full|verify` (the swap readers' stubs: lean by
//!   default, relying on the register liveness of the three sites; full =
//!   the §36.23 stubs and the stage-1 body of `all`; §36.28: with lean,
//!   `all` swaps `[veh+0x29c]` to the reference step around `0x72e2c0` so
//!   the game stores the horizon itself, and `verify` (only with `all`)
//!   adds a bit-exact check of every stored horizon).
//! * [`alt_block`]: §36.27 alternating blocks (`SC13_ALT_BLOCK_MIN` =
//!   5..120 game minutes, `SC13_ALT_PHASE` = 0 / 1): the session's car
//!   step split, horizon readers and leader credit (`c > 0`) are switched
//!   off in every other block of game time, the phase read once per
//!   cartraffic frame from the game minute; per-phase counters, group
//!   speed totals and a per-link table.
//! * [`crossing`]: §36.23 crossing counter (`SC13_CROSSING_COUNT`): one
//!   `E8` redirect at `0x73478f` (`call 0x71f7f0`, the stop-parameter test
//!   in the integrator) that counts crossings, runs of a bound stop line
//!   and their speed; §36.34 `SC13_CROSSING_HEADWAY`: the game time between
//!   consecutive crossings of the same `(link, dir, lane)` on a clock kept
//!   by the slot-37 car step stub ([`crossing::headway`]).
//! * [`lookahead`]: §36.46 C look-ahead probe (`SC13_LOOKAHEAD_PROBE=1`,
//!   count only): one `E8` redirect at `0x735547` (`call 0x730fb0`, the
//!   look-ahead of car-following for box cars and link cars with an empty
//!   lane slot) that counts the leaders it finds by gap class and depth,
//!   by the follower's and the leader's kind (bit 10).
//! * [`head_release`]: §36.37 head-car release in the pre-pass
//!   (`SC13_HEAD_RELEASE=off|count|signal|merge|1`, spec D3): three `E8`
//!   redirects in the stop-line walk (`0x730176`, `0x73018b`, `0x7301ae`);
//!   a standing head car whose light is green (or whose merge hold is
//!   clear) gets C's release one pass earlier, so it moves in the sub-step
//!   of its green; `count` evaluates and counts without a write.
//! * [`delay_count`]: §36.41 delay count (`SC13_DELAY_COUNT=1`, count
//!   only, spec `docs/re/SPEC_COUNT.md`): `E8` redirects in pass C and the
//!   pre-pass that count what holds a car at a stop line (releases and the
//!   wait for the first move, per-car delay streaks, exitClear refusals,
//!   box residence), in car sub-steps and game seconds.
//! * [`decision_census`]: §36.58 decision census
//!   (`SC13_DECISION_CENSUS=1`, count only): for each kind of per-car
//!   decision of the car step (the walk's three tests, pass C's release
//!   tests, the car's binding states at `0x733ada`), how often the answer
//!   at a later piece of a frame differs from the car's first answer in
//!   that frame, by direction and piece, with the game time left; events
//!   and stages by piece. No site of its own: inside the delay count's and
//!   the head release's stubs.
//! * [`class_time`]: §36.59 class time (`SC13_CLASS_TIME=1`, count only):
//!   every car step's game time and distance at the speed update
//!   `0x733ada`, by the car's class (flag bits), motion and speed, with the
//!   micro step also by what the helper did; a focus set of link
//!   directions; the forced brakes (bits 15 / 16) at the binding calls
//!   `0x735547` / `0x73557a`. No site of its own: the delay instrument's
//!   speed-update stub, the look-ahead probe's and the leader-gap stub.
//! * [`substep_skip`]: §36.17 call-site skips inside the car sub-step on the
//!   §36.16 extra pieces only (`SC13_CAR_STEP_EXTRA_SKIP`), and the
//!   gridlock-cull counter (`SC13_CAR_STEP_CULL_COUNT`).
//! * [`substep_probe`]: §36.32 instruments of the car sub-step, count and
//!   time only: the frozen-car census (`SC13_CAR_STEP_FROZEN_COUNT`) and the
//!   time per redirectable call (`SC13_CAR_STEP_PART_TIME`).
//! * [`two_rate`]: §36.33 two-rate stepping by link direction
//!   (`SC13_CAR_STEP_TWO_RATE=skip|<classes>|none`, experimental, changes
//!   the game): the skip rule, or the fine step only for chosen classes of
//!   link direction and one full step per frame for the others; §36.36
//!   `SC13_CAR_STEP_TWO_RATE_PARTS=<boxes,prepass,lots|none>` puts the
//!   junction boxes, the pre-pass work of coarse cars and the lot passes on
//!   the coarse step too.
//! * [`car_sleep`]: §36.40 standing cars sleep on the extra car steps
//!   (`SC13_CAR_STEP_SLEEP=off|verify|c|c,a|c,a,prepass`, SPEC_SKIP): a
//!   standing link car whose H4 snapshot is a fixed point is left out of
//!   the integrator (a marker before #12, restored after it, the timers
//!   made up in f32), of car-following (H4 `0x7353f6`, with the replays)
//!   and of the pre-pass (H1a, H1b, H2, H3), bit for bit; `verify`
//!   predicts and counts misses without changing anything.
//! * [`car_pad`]: §36.34 an emulated slow CPU for the car step
//!   (`SC13_CAR_STEP_PAD=<m>`): the slot-37 stub spins after every car call
//!   until `m` times its measured duration has passed (not pure vanilla:
//!   the frame is longer).
//! * [`vehicle_split`]: §36.11 the whole cartraffic `DtUpdate` run `k`
//!   times per frame with `dt / k` (`SC13_VEHICLE_UPDATE_SPLIT`), on the
//!   existing vehicle `DtUpdate` hook.
//! * [`frame_profile`]: §36.9 per-instance frame rate, `dt` distribution and
//!   `DtUpdate` cost, recorded by the vehicle `DtUpdate` hook.
//! * [`uturn_writer`]: v4.1 opt-in car U-turn penalty controller over
//!   `SC::cVehiclePathPool + 0x78` (fail-closed identity checks, fixed
//!   capacity, vanilla restore).
//! * `runtime` (Windows only): exports, the `__thiscall` vtable hook, live
//!   patching, module pinning, the kill-switch hotkey, the
//!   `Sc13RuntimeStatus` diagnostics export and the `%TEMP%` log file.

// MSVC `link.exe` prints "Creating library *.dll.lib" for every cdylib;
// that is expected output, not a problem.
#![cfg_attr(target_os = "windows", allow(unknown_lints, linker_messages))]

pub mod abi;
pub mod admit;
pub mod alt_block;
pub mod bpr_writer;
pub mod bus_dispatch;
pub mod car_budget;
pub mod car_pad;
pub mod car_sleep;
pub mod car_step;
pub mod class_time;
pub mod crossing;
pub mod decision_census;
pub mod delay_count;
pub mod fast_step;
pub mod flow_writer;
pub mod frame_cap;
pub mod frame_profile;
pub mod head_release;
pub mod hooks;
pub mod horizon;
pub mod hyst_replan;
pub mod killswitch;
pub mod lane_opt;
pub mod late_admission;
pub mod leader_credit;
pub mod lifecycle;
pub mod lookahead;
pub mod memory;
pub mod micro_step;
pub mod mirror;
pub mod od_persist;
pub mod profiles;
#[cfg(windows)]
pub mod runtime;
pub mod session;
pub mod signals;
pub mod speed_mod;
pub mod step_fix;
pub mod stopline_nudge;
pub mod substep_probe;
pub mod substep_skip;
#[doc(hidden)]
pub mod testkit;
pub mod two_rate;
pub mod uturn_writer;
pub mod vehicle_split;

pub use od_persist::{
    OdMode, OdPersistConfig, OdPersistController, OdStats, OdStatsSnapshot, ReserveDecision,
    Sc13OdStatus, SpawnDecision, SteerDecision,
};
