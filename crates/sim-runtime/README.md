# sim-runtime

In-process SimCity (2013) runtime, packaged as a **Simoder native DLL mod**.
One crate, two outputs:

* `i686-pc-windows-msvc` **cdylib** `sim_runtime.dll` exporting the Simoder
  Native ABI v1 lifecycle: `SdPrepare`, `SdAdmit`, `SdQuiesce`, `SdDrain`
  (`__cdecl`, undecorated).
* portable **rlib**: everything except the Win32 glue builds and tests on
  macOS / Linux / x86_64 Windows. Engine addresses are `u32`, and engine memory
  sits behind the `EngineMemory` trait (`SparseMemory` / `testkit::FakeCity` in
  tests).

> **Status:** preview. The DLL is loaded into the game with the developer loader; the repository README says what was tested.

## Modules

| Module | What it does |
|---|---|
| `abi` | Byte-exact `#[repr(C, packed(4))]` mirror of `Simoder-SDK/Native/abi_v1.h` (upstream: "U0 candidate"). Compile-time size/offset asserts copied from the header (`SdContext == 64`, `SdState == 40`, `SdHostApi == 28` on x86, ...). `SdResult` / lifecycle values are transparent integers, so unknown host values are never UB. |
| `lifecycle` | Owner-checked `Cold → Prepared → Ready → Stopping → Stopped` (+ `Faulted`) state machine behind the exports. |
| `profiles` | Build profiles (`ea-app-10.3.6.0-cl997255`, `openscp-retail-2b0aff52`). Resolution verifies the PE identity (TimeDateStamp, SizeOfImage, ImageBase, LAA flag), MSVC RTTI (COL → type name) and vtable slots, plus code signatures with `??` wildcards, all against **live decrypted memory**, and checks the on-disk SHA-256. Any mismatch fails closed (`SD_VERSION`, game stays vanilla). The OpenSCP profile is `Incomplete` until anchors are captured on that build, so it never resolves. |
| `hooks` | Single-owner **vtable-slot** and **`E8 rel32` call-site** hook registry (call sites: opcode must be `0xE8` and the displacement must be the exact expected one; swapped with one 8-byte atomic CAS, then `FlushInstructionCache`): CAS install only if the slot still holds the verified original, reverse-order uninstall that never clobbers another tool's chained patch, original pointers never cleared. `HookGate`: in-flight counter and `catch_unwind` panic barrier (a panic trips the kill switch, then the call passes through to vanilla). `FpEnvGuard`: saves/restores MXCSR and the x87 control word around Rust code. |
| `hyst_replan` | **v4.2a / Stage 1** link-entry hysteresis `H_i`. The two `E8 rel32` sites `0x72e670` (EnterLink) and `0x72ae32` (AdvanceAlongPath) are redirected to an `extern "thiscall"` stub with `ShiftRefill`'s ABI (`0x7295e0`, `ret 0x10`). The stub always calls vanilla `ShiftRefill` first; then, unless the kill switch is set, a pure-Rust core applies every §28.4 gate and switches (`FullReplan(…, 0)`, then `(…, 1)` if no next hop) only when `g(committed) − g(best) > H_i`. Per-agent `H_i` is a splitmix hash in `[min, max]`. Lock-free `AtomicU64` counters, exported by `Sc13HystStatus` (88-byte `HystStatusV1`). Zero allocation (`tests/no_alloc.rs`). |
| `lane_opt` | **v4.2b** opt-in lane optimisation (§27.3 / §28.5), verified by `profiles::resolve_lane_opt` separately from every other anchor. Part A: aligned 4-byte operand CAS at `0x731e7c` (`movss xmm0,[0xD22DD0]` 200.0f → existing read-only 35.0f at `0xD213C8`), toggled back while the kill switch is set. Part B: 8-byte `E9 rel32 90 90 90` detour (`cmpxchg8b`) of `0x720a60` with a never-freed trampoline; a fixed 4096-slot lock-free table keyed `(agent, path[0], path[1], lane)` serves frozen lanes in O(1), decides only at freeze points (`0x733c37`/`0x7347b7`/`0x722e6f` or flag bit 8/9, never the box-car readers) by a backward room scan of the exit vector minus committed claims, and evicts at the `EnterLink` commit (`0x72e575`) and in the `ShiftRefill` wrapper. Exported by `Sc13LaneOptStatus` (112-byte `LaneOptStatusV1`). Zero allocation (`tests/no_alloc.rs`). |
| `killswitch` | Atomic **bypass** flag (never unhooks mid-flight). `Manual`/`Fault` can be re-armed; `Panic`/`Shutdown` latch. Each state change bumps an epoch, which drives a one-shot vanilla restore. |
| `memory` | `EngineMemory` trait, `Pod`, `SparseMemory` (tests), `live::InProcessMemory` (Windows: `VirtualQuery`-checked reads/writes, region cache reset every tick). |
| `mirror` | `#[repr(C)]` views of the road graph (`+0x20` nodes, `+0x7c` links 28 B, `+0x90` lengths, `+0xc0` segment flags, `+0xd0` segments 24 B), live per-link loads (`cTransportVehicle +0x110`, 56 B records, `+0x18`/`+0x28` vectors of 20 B vehicles) and the `+0x84`/`+0x94` extra-cost vectors. Validated reads; the five per-link vectors must agree on the link count. `RoadMirror` syncs into `traffic_solver::graph` (`mark_dirty` → one `EditBatch` → `clear_dirty` → `freeze_into`, external keys `(link << 1) | dir`, `update_edge` for length-only edits). |
| `bpr_writer` | Continuous BPR car congestion pricing: `CongestionEma` → `congestion_factor` → `penalty = length × (factor − 1)` metres, written into `+0x84`/`+0x94` with hysteresis. Also publishes `EdgeCosts`. Zero steady-state allocation (`tests/no_alloc.rs`). Restore on kill only zeroes entries that still hold our last write. |
| `session` | Main-thread tick, run **after** the original `DtUpdate`. Only the cartraffic instance is processed: `[this+0x30] == 0x54ABDF8C`, while drone and boat share the vtable and graph. Every 0.5 s of sim time it runs a full pass: view validation, city-change detection, mirror sync, load read, EMA + BPR, write. Every other car tick it re-asserts the cached targets over vanilla's per-tick rewrite, allocation-free. Three consecutive failures → `Fault` trip. |
| `runtime` (Windows) | Exports, the `extern "thiscall"` replacement for `cTransportVehicle` vtable slot 8 (`DtUpdate`, `0x83e5a0`, `ret 4`). It calls the original first, then our work. Also: live CAS vtable patcher, module pin, Ctrl+Shift+F12 kill-switch toggle, `%TEMP%\sc13-sim-runtime.log` (no `OutputDebugStringA`: its `DBG_PRINTEXCEPTION_C` trips vectored exception handlers), and a non-blocking `Sc13RuntimeStatus` diagnostics export (108-byte `RuntimeStatusV1`). |

## Why vtable hooks (no inline detours in 2a)

`0x83e5a0` is a *virtual* `void __thiscall DtUpdate(float dt)` (`pop esi; ret 4`
is a profile anchor), and every caller goes through the vtable (no direct
`call` in `.text`). Patching the one aligned 4-byte slot at `0xd26ba4` needs no
trampoline memory or instruction relocation, is a single atomic store, and
leaves the calling convention for `rustc` to check. The DLL pins itself
before installing, so a racing caller can never land in unmapped code. Inline
detours (non-virtual `0x89f020`, `0xc2c980`, ...) are not built.

## Build & verify (Windows)

```powershell
. .\tools\windows-phase0\msvc-env.ps1
cargo fmt --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test --workspace --all-features
Invoke-Cargo686 test --workspace --all-features
Invoke-Cargo686 build -p sim-runtime --release
dumpbin /exports target\i686-pc-windows-msvc\release\sim_runtime.dll
```

For i686 clippy, set `CARGO_ENCODED_RUSTFLAGS=$env:SC13_I686_LINK_ARGS` and run
`cargo clippy --target i686-pc-windows-msvc ... -- -D warnings`. `Invoke-Cargo686`
appends `--target` after the `--`.

Optional data-gated tests:

* `SC13_IMAGE_DUMP=<decrypted image dump>` verifies the EA profile against a real
  in-memory image (`rtti_index.py` output), including every v4.2a anchor:
  EnterLink / ShiftRefill / FullReplan prologues, both `E8` call sites byte-exact,
  and the pool getter (`+0xf4`) / candidate lister (`+0x1c`) vtable slots.
* `tools/windows-phase0/out/phase1-vehicle-cost-vs-load-riverbend.json`
  (git-ignored) enables `tests/riverbend_bpr.rs`: vanilla cliffs vs. BPR on
  real loads of the test city.

## Presets (environment of the game process)

| Variable | Values |
|---|---|
| `SC13_SIM_RUNTIME_PRESET` | `v4` (default: BPR + v4 signals) `v4_2a` (Stage 1: **BPR off**, vanilla slot-63 penalties untouched, `SignalConfig::v4_1()`, link-entry `H = 500 m`) or `v4_2b` (preview: `v4_2a` + `lane_opt`) |
| `SC13_HYST_MIN_M` | `v4_2a` and `v4_2b`. Alone: constant `H` (e.g. `250` = `C250`). |
| `SC13_HYST_MAX_M` | `v4_2a` and `v4_2b`. With `MIN`: uniform per-agent `H_i ∈ [min, max]` (e.g. `200`/`600` = `U[200, 600]`). |
| `SC13_LANE_VETO_35M` | `1` / `0`: force `lane_opt` part A (35 m lane-change veto) on / off on any preset (`v4_2b` = `v4_2a` + both parts). |
| `SC13_LANE_OPT` | `1` / `0`: force `lane_opt` part B (cached room-based entry lane) on / off. |
| `SC13_LANE_MIN_GAIN_M` | Part B only: room gain (m) a non-vanilla lane needs (default 8). |
| `SC13_SIM_RUNTIME_SLOT63` | `1` = try the v4.1 slot-63 writer (ignored when BPR is off). |

Invalid values keep the game vanilla (`SdPrepare` → `INVALID`). A bench that injects
into a running game sets them in-process with `kernel32!SetEnvironmentVariableW`
before `LoadLibraryW` + `SdPrepare` (`std::env::var` reads the live process block).

## Dev loader (no Simoder on the dev PC)

`tools/windows-phase0/dev_load_runtime.py <pid> [--seconds 60] [--prepare-only]` acts
as the Simoder host:

1. Takes the single-session probe lock and verifies the build.
2. Loads a temp copy of the DLL and calls `SdPrepare` (fails closed) and `SdAdmit`.
3. Prints `Sc13RuntimeStatus` every second.
4. On timeout or Ctrl+C, calls `SdQuiesce`, then retries `SdDrain` until it returns OK.

It uses no Frida `Interceptor` hooks, and every export is called with
`exceptions: 'propagate'`: Frida's default `'steal'` would also swallow Rust panics
before `catch_unwind` sees them. `--prepare-only` verifies the profile live without
hooking anything. The loader tails the runtime log at `%TEMP%\sc13-sim-runtime.log`. The DLL stays pinned in the game afterwards, so a second
run in the same game process needs a rebuilt DLL.

The release DLL links the CRT statically (`+crt-static`, set in
`.cargo/config.toml` and `msvc-env.ps1`). `dumpbin /dependents` lists only OS
DLLs: kernel32, user32, ntdll, bcryptprimitives, api-ms-win-core-synch.

## Live review checklist (before the first injection)

Resolved by live probes:

* Three `cTransportVehicle` instances share the vtable (cartraffic, drone, boat).
  We filter on `+0x30`.
* Vanilla rewrites `+0x84/+0x94` every tick inside `DtUpdate` (slot 37) and never
  calls a notify. The car LPA\* reads extra costs through load-driven
  `UpdateVertex` calls (~88k/s). We therefore hook post-call and re-assert every tick.
* `VCRUNTIME140.dll` dependency removed.

Still open:

1. Confirm direction mapping: `+0x84`/`+0x18` = `nodeA → nodeB` (statistically
   confirmed: penalised entries average 9.4 cars in the same direction vs.
   3.0 opposite).
2. Coverage is about 70% of reads. Vanilla's slot-37 rewrite still wins for the
   ~29% of `UpdateVertex` reads that happen inside slot 37. Options, if needed:
   suppress the slot-37 writer, or call pool slot 5 (`0x89f300`) on large jumps.
   Watch `foreign` in the status output.
3. Tune `penalty_scale` / lanes per road type: with nominal 300 m single-lane
   links, BPR peaks around 120–440 m in the test city, while vanilla cliffs reach
   756–2016.
4. `+0xa4` graph pointer: confirmed live for all three vehicle instances and the
   pedestrian one.
