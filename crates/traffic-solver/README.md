# traffic-solver

Pure-Rust solver core for the SimCity (2013) runtime.
The crate has no Windows-only and no C dependencies. It builds and tests on macOS
and Linux today, and it is written for a 32-bit `i686-pc-windows-msvc` host DLL.
MSRV: Rust 1.88 (edition 2024, let-chains).

## Modules

| Module | What it does |
|---|---|
| `graph` | Edge-based (turn-expanded) CSR road graph. `TopologyEditor` is the main-thread mirror that issues `EdgeHandle { slot, generation }` and moves `topology_rev` (process-unique) / `city_gen`. `RoadGraph` is the immutable snapshot. `DynamicState` holds the per-tick columns (`edge_load`, `signal_open`, `sink_capacity`). Turns are explicit per incoming edge: bans, merges, class masks, penalties and optional engine turn keys. A red light adds a wait. A bulldozed edge is removed. |
| `flow_field` | Multi-source reverse Dijkstra over the reverse turn CSR, one field per resource class, solved in parallel on a caller-provided small-stack pool. Output per edge: `u16` cost, `u8` next turn, optional `u16` winning sink, plus solve-time generation and next-hop slot for degraded lookups. Includes EMA congestion damping, per-edge loop-free hysteresis, cancellation and stamp/handle-validated lookups. |
| `priced_sinks` | Ascending auction over sink start costs. A two-label search gives each edge its best and second-best sink. Each oversubscribed sink raises its price by the exact margin that sheds its excess demand. Prices are owned per building, carry over between ticks, and decay when a sink is under-used. |
| `od_matcher` | Many-to-many `(Wealth, Education)` assignment. Educated houses fill `requires_educated` jobs (Nuclear, High-Tech) first. Produces per-building split lists (with plan epoch, table kind and row owners), mirrored evening lists, and Student and Freight layers. The full solve is cancellable (`solve_with_cancel`), and its spatial grid drops full destinations as it goes. `IncrementalOd` applies `OdDelta`s (demolished, upgraded, downgraded and new buildings) without a re-solve and without moving untouched commutes. `ShiftDispatcher` consumes quotas per wealth level with weighted round-robin, reroutes (capacity-capped, same wealth only) when a target is bulldozed, and `rebase`s a running shift onto an updated plan (agents already sent, dead targets and reroutes carry over; nobody is sent twice). |
| `transit` | Tier 1: `stop -> inbound vehicle` reservations and a per-vehicle recent-stop ring (no clumping, no `A <-> B` ping-pong), with generation-safe callbacks, `purge` / `despawn` and a vehicle-slot bound. Tier 2: ordered stop loops, cycle time and headway, holding control with staggered departure booking, and `walk + wait + ride + walk` vs. driving mode choice. |
| `bridge` | Wait-free triple buffer (`TripleReader<T>` is `Sync` only for `T: Sync`). `AsyncBridge` (latest wins, stamp- and health-checked zero-blocking poll, optional max age, cancellation on any stamp change, panic barrier, explicit shutdown). `LockstepBridge` (deterministic `e + K`, validated lag, no deadlock on a missing submit, optional timeout, non-blocking `submit` with backpressure). |
| `synth`, `stress` | Synthetic 2 / 4 / 6 / 8 km cities (1x1 to 4x4 vanilla 2048 m tiles: `SynthConfig::km` counts 1024 m per km, `SynthConfig::tiles` counts tiles), building-edit deltas (`SynthCity::od_delta`) and the bulldoze-storm fuzzer. |
| `snapshot` (feature) | Self-contained JSON tick snapshots (topology, dynamic columns, requests, cost model, observed decisions), exact replay and replay-agreement scoring. |

## Rules the code keeps

* Workers read only immutable snapshots. Every output carries a `GraphStamp`.
  A lookup with a stale stamp or a stale `(slot, generation)` handle returns
  `None`, and the caller falls back to vanilla.
* `topology_rev` comes from a process-wide clock, so a dropped and re-created
  editor never repeats a stamp.
* Slot generations are bumped on removal and on city reload, so a reused slot
  never validates an old handle (ABA). Turn rules, engine turn keys and
  external engine keys are bound to edge generations and dropped with the edge.
* All indices are `u32`. `usize -> u32` narrowing is checked
  (`clippy::cast_possible_truncation` is enforced on the library), and slot
  arithmetic uses `checked_add` so `u32::MAX` never wraps on `i686`.
* No `unwrap()` / `expect()` in library code. Accessors on bad slots return
  `None` or a neutral value.
* Cost arithmetic is deterministic across `i686` and `x86_64`: no `powi`, no
  `hypot`; turn geometry uses exact `f64` products, and transit stop
  distances use `sqrt` of an `f64` sum of squares.
* Steady-state solves and re-freezes (`freeze_into`) reuse their buffers (the
  benchmark measures 0 heap allocations for a sequential 8-class solve after
  warm-up).
* `Parallelism::Parallel` needs a pool from `solver_thread_pool` (256 KiB
  stacks). Without one, `solve_all` returns `SolveError::MissingThreadPool`;
  the library never falls back to rayon's global pool (2 MiB stacks).
* Keep cross-tick solver state (hysteresis fields, prices, EMA) in the worker,
  not in recycled bridge result buffers, or lockstep output depends on timing.

## Mirror contract (hook side)

1. On an engine bulldoze or road edit, call `TopologyEditor::mark_dirty()` at
   once. The stamp moves, so every stamp-checked read (`FlowField::lookup`,
   `AsyncBridge::poll`) returns `None`; `is_synced_with(&graph)` is `false`
   and `freeze` returns `GraphError::DirtyMirror` until the sync.
2. At the next engine sync point (`FUN_0083b530`), apply the edits inside one
   `EditBatch` (`editor.batch(|b| ...)`): one stamp change per batch (the
   batch has read-only getters but cannot freeze a half-done graph). Use
   `update_edge` for in-place upgrades (same endpoints: the edge keeps its
   generation, rules and congestion history), `remove_node` / `add_node` for
   intersections (ids are reused), and `bind_external` /
   `edge_for_external` to map opaque `u64` engine keys to handles.
3. Call `clear_dirty()`, freeze (`freeze_into` reuses buffers), and solve.
   While the new fields are being solved, `FlowField::lookup_degraded` serves
   edges whose local route is unchanged; edited edges fall back to vanilla.
4. Call `AsyncBridge::shutdown()` from the runtime teardown hook. Never join a
   worker from `DllMain(DLL_PROCESS_DETACH)` (loader lock); there, only
   `signal_shutdown()` is allowed.

## Incremental OD (delta-matching)

`IncrementalOd` keeps the building tables and the `OdPlan` of a city and
updates the plan when buildings change mid-shift:

```rust
let mut od = IncrementalOd::new(OdConfig::default());
od.rebuild(&residences, &workplaces, &schools, &sources, &sinks); // full solve
let old_morning = od.plan().morning.clone();

let mut delta = OdDelta::default();
delta.demolished.push(old_factory);       // removed from every table that holds it
delta.residences.push(denser_house);      // same handle, higher counts: upgrade
delta.workplaces.push(new_nuclear_plant); // unknown slot: new building
let report = od.apply_delta(&delta, &|| token.is_cancelled())?;

// Keep the running shift: agents already sent stay sent.
dispatcher.rebase(&old_morning, &od.plan().morning);
```

Rules:

1. Demolished buildings lose all their splits. The counterparts get the
   capacity back (idle workers at houses, open jobs at workplaces).
2. Same handle, only counts changed: an *upgrade* keeps every split and
   matches only the new supply or demand. A *downgrade* trims only the
   excess: farthest splits first, and at `requires_educated` workplaces the
   uneducated fallback workers first.
3. Same handle with another position, education, `requires_educated`, kind
   or good: the building is re-matched from scratch. Same slot with a new
   generation: the old building is demolished and the new one takes its row.
4. All open supply (new and upgraded houses, freed and earlier unmatched
   workers, students and freight) is matched against open capacity with the
   same passes as the full solve (educated workers fill `requires_educated`
   jobs first; uneducated fallback stays optional). The scarcer side picks,
   so a few freed jobs take their nearest idle workers.
5. Splits between buildings that the delta does not touch are never moved or
   reduced. Rows are stable: a building keeps its row (`residence_row`,
   `workplace_row`, ...) for life; vacated rows have owner
   `BuildingHandle::NONE` and are reused by later new buildings.
6. Every update gives all five tables a new epoch, and keeps evening and
   school-evening as exact mirrors. `verify()` checks the invariants
   (mirrors, owners, per-wealth capacities, goods, education rule, stats).
7. Cancellation: removals and trims always apply, and the plan is rebuilt
   with the splits matched so far (still conservation-exact).
   `has_pending_matches()` is then `true`, and `rematch` finishes the job.
   `OdMatcher::solve_with_cancel` instead leaves its output untouched.

## API changes in this revision

* `SynthConfig::km(n, seed)` is `n x 1024 m` (one vanilla tile = 2048 m), so
  2 / 4 / 6 / 8 km are 1x1 / 2x2 / 3x3 / 4x4 tiles. `SynthConfig::tiles` and
  `synth::TILE_M` are new. All city sizes grew by 2.4%.
* `OdMatcher::solve_with_cancel(..., cancel) -> Result<(), SolveError>` is
  new; `solve` is a wrapper that never cancels. The full solve returns the
  same plan as before (bit-identical on the benchmark cities).
* New: `IncrementalOd`, `OdDelta`, `DeltaReport`, `BuildingHandle::NONE`,
  `ShiftDispatcher::rebase`, `SynthCity::od_delta`.
* Out-of-range row owners are `BuildingHandle::NONE` (was the default
  handle).

## API changes in the previous revision

* `EdgeCosts::compute` and `CongestionEma::update` return
  `Result<(), SolveError>` and reject foreign `DynamicState`
  (`SolveError::StaleDynamic`).
* `RoadGraph::endpoints` / `edge_midpoint` return `Option`. `capacity()` is
  the critical (BPR) capacity (jam / 3); `jam_capacity()` is new.
* `TopologyEditor::freeze_into` takes `&mut self` (internal scratch);
  `freeze_with_scratch(&self, &mut FreezeScratch, &mut RoadGraph)` is new.
* `set_turn_rule` rejects non-adjacent edges (`GraphError::NotAdjacent`).
* `FieldRequest::default().vehicle` is `ClassMask::ALL`; an empty mask is
  `SolveError::InvalidRequest`.
* `PricedSink` has a `building` field; `PricedSinkSolver::balance` takes a
  cancel callback and requires `demand.len() == slot_count`.
* `ShiftDispatcher::dispatch(table, origin, row, wealth, is_alive)`.
* `TransitNetwork::ride_time_s` returns `Option<f32>`; `Mode::Transit.line`
  is the line id.
* `LockstepBridge::spawn` returns `Result<_, LockstepError>`.
* Snapshot format version 2 (version 1 is still read).

## Run

```sh
export PATH="$HOME/.cargo/bin:$PATH"
cargo test --workspace --all-features        # unit, integration, doc tests and snapshot replay
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo fmt --check
cargo run --release --example bench_cities
```

## Benchmark (Apple Silicon laptop, 8 threads, release)

Numbers are from one run on a development laptop that was **heavily loaded**
by other jobs during this run (load average 16–33 on 8 cores). Absolute
timings (flow fields, priced sinks, storm) are about 1.5–2.5x higher than in
the previous revision's quiet run and are not a regression: those modules did
not change. Re-run on a quiet machine before quoting absolute latencies.
The cost target (< 2 ms per field at 4 km) was met in the previous
quiet run (0.86 ms mean, 1.0 ms max); this loaded run (2.29 ms mean) cannot
confirm it. Windows desktop numbers are still to be measured.

Changes against the previous revision's numbers:

* City sizes follow vanilla tiles (2048 / 4096 / 6144 / 8192 m), so every
  row is 2.4% larger than before, and the new 6 km row is a 3x3 tile region.
* OD full solve: the spatial grid now keeps only destinations with capacity
  in its scans, cuts each ring to the Manhattan diamond of the current best,
  skips empty 4x4-cell blocks and starts the ring bound at the box distance.
  The searches stay exact: the plan is **bit-identical** to the previous
  matcher (digest of all five tables checked on all four cities). Same
  cities, old and new binaries interleaved, best of 10–30 runs:

  | City | Old full solve (ms) | New full solve (ms) | Speedup |
  |---|---:|---:|---:|
  | 2 km | 3.45 | 2.47 | 1.4x |
  | 4 km | 25.77 | 13.08 | 2.0x |
  | 6 km | 95.11 | 37.67 | 2.5x |
  | 8 km | 277.63 | 72.42 | 3.8x |

  In the previous revision's quiet run, the 8 km (8000 m) solve took
  210 ms; most of it was the fallback search scanning rings of full
  workplaces.
* New: incremental delta-matching of 50 mixed edits (4.7 ms at 8 km under
  load, 19x faster than a full re-solve). It moves no unrelated commute,
  whereas a full re-solve moves 31–48% of them.

Host: macos aarch64 | solver threads: 8 (256 KiB stacks) | profile: release

Host: macos aarch64 | solver threads: 8 (256 KiB stacks) | profile: release

### Synthetic cities

| City | Directed edges | Legal turns | Residences | Workplaces | Nuclear | High-tech | Shops | Schools | Generate (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 km | 5040 | 14104 | 1046 | 382 | 1 | 35 | 131 | 20 | 1.9 |
| 4 km | 19872 | 56400 | 4053 | 1554 | 4 | 120 | 511 | 53 | 7.6 |
| 6 km | 44496 | 126888 | 9100 | 3533 | 9 | 264 | 1185 | 134 | 30.2 |
| 8 km | 78912 | 225568 | 16196 | 6240 | 16 | 542 | 2105 | 190 | 69.1 |

### Flow fields (8 resource classes, median ms)

| City | Tick costs + EMA | Per field (mean) | Per field (max) | All classes, 1 thread | All classes, 8 threads | Speedup | Allocations / tick (steady) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2 km | 0.031 | 0.266 | 0.300 | 2.599 | 0.801 | 3.24x | 0 |
| 4 km | 0.129 | 2.292 | 3.702 | 15.083 | 3.982 | 3.79x | 0 |
| 6 km | 0.269 | 4.074 | 5.491 | 30.151 | 10.761 | 2.80x | 0 |
| 8 km | 0.484 | 9.103 | 12.656 | 88.029 | 32.876 | 2.68x | 0 |

### Priced sinks (shopping)

Cold = first call, 12 auction rounds. Warm = 5 later ticks with 3 rounds each (prices carried over).

| City | Shops | Demand / capacity | Max basin load before -> after | Overflow agents before -> after (cold) | Rounds | Cold (ms) | Warm tick (ms) | Overflow after 5 warm ticks |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 km | 131 | 0.77 | 3.36 -> 2.23 | 723 -> 128 (82% less) | 12 | 10.90 | 3.49 | 128 |
| 4 km | 511 | 0.78 | 5.43 -> 4.70 | 2902 -> 921 (68% less) | 12 | 74.53 | 19.06 | 978 |
| 6 km | 1185 | 0.74 | 6.15 -> 3.04 | 6638 -> 2191 (67% less) | 12 | 181.78 | 34.27 | 1786 |
| 8 km | 2105 | 0.74 | 6.71 -> 4.40 | 12274 -> 4303 (65% less) | 12 | 290.64 | 83.41 | 3944 |

### OD assignment (Wealth x Education)

| City | Workers | Matched | Educated jobs | Filled by educated | Splits / house | Houses with 2+ splits | Students matched | Freight matched | Solve (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 km | 13175 | 92.6% | 1041 | 100.0% | 2.48 | 87.8% | 95.0% | 48.7% | 3.25 |
| 4 km | 51191 | 92.6% | 3310 | 100.0% | 2.41 | 85.8% | 95.0% | 48.9% | 19.18 |
| 6 km | 114203 | 92.5% | 7353 | 100.0% | 2.36 | 83.2% | 95.0% | 49.1% | 54.18 |
| 8 km | 204089 | 92.3% | 14688 | 100.0% | 2.31 | 80.3% | 95.0% | 49.1% | 78.95 |

#### Incremental OD delta-matching (50 mixed edits)

Edits from `SynthCity::od_delta`: demolitions, density upgrades and downgrades, new houses, shops, factories, nuclear plants and schools. Unrelated splits connect two buildings the delta does not touch; *moved* counts those that lost quota or changed row.

| City | Edits | Demolished / built / upgraded / downgraded | Dropped / trimmed / new quota | Delta update (ms) | Full re-solve (ms) | Speedup | Unrelated splits | Moved: incremental | Moved: full re-solve |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|
| 2 km | 50 | 22 / 19 / 10 / 2 | 987 / 22 / 917 | 0.382 | 2.79 | 7x | 2367 | 0 | 1127 (47.6%) |
| 4 km | 54 | 19 / 27 / 6 / 8 | 563 / 89 / 411 | 1.739 | 20.20 | 12x | 9037 | 0 | 3458 (38.3%) |
| 6 km | 50 | 16 / 26 / 10 / 2 | 1323 / 14 / 1460 | 2.438 | 44.20 | 18x | 20090 | 0 | 6193 (30.8%) |
| 8 km | 54 | 14 / 23 / 16 / 4 | 814 / 28 / 549 | 4.690 | 88.98 | 19x | 35286 | 0 | 13211 (37.4%) |

### Solver memory

| City | Accounted solver buffers (MiB) | Incremental OD state (MiB) | Allocator peak above city data (MiB) |
|---|---:|---:|---:|
| 2 km | 3.18 | 0.61 | 5.43 |
| 4 km | 12.55 | 2.65 | 21.59 |
| 6 km | 28.16 | 5.24 | 48.42 |
| 8 km | 50.00 | 10.46 | 85.74 |

### Bulldoze-storm fuzz

| City | Ops | Removals | Builds | Slot reuses (ABA) | Turn bans | Reloads | Re-solves | Lookups | Stale rejected | Stale accepted | Old-field accepted | Dispatch to dead | Walk failures | Panics | Time (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 km | 6000 | 1970 | 1721 | 1705 | 741 | 11 | 121 | 495616 | 185968 | 0 | 0 | 0 | 0 | 0 | 1841 |
| 4 km | 4000 | 1325 | 1211 | 1196 | 451 | 12 | 81 | 331776 | 163312 | 0 | 0 | 0 | 0 | 0 | 7296 |
| 6 km | 2500 | 803 | 758 | 736 | 286 | 3 | 51 | 208896 | 25656 | 0 | 0 | 0 | 0 | 0 | 10049 |
| 8 km | 1500 | 515 | 437 | 432 | 166 | 1 | 31 | 126976 | 8616 | 0 | 0 | 0 | 0 | 0 | 12547 |

#### Storm: lazy sync, degraded reads and the tick pipeline under churn

| City | Dirty windows | Dirty reads blocked / served | Batches | In-place upgrades | Degraded served / probes | Degraded bad | Hysteresis kept | Priced runs | Async served / stale / timeouts | ABA clears refused / accepted |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 km | 226 | 678 / 0 | 226 | 226 | 139357 / 244856 | 0 | 269648 | 121 | 121 / 0 / 0 | 547 / 0 |
| 4 km | 166 | 498 / 0 | 166 | 166 | 68466 / 163768 | 0 | 662930 | 81 | 81 / 0 / 0 | 445 / 0 |
| 6 km | 87 | 261 / 0 | 87 | 87 | 84639 / 102360 | 0 | 1140874 | 51 | 51 / 0 / 0 | 62 / 0 |
| 8 km | 64 | 192 / 0 | 64 | 64 | 54976 / 61424 | 0 | 1256881 | 31 | 31 / 0 / 0 | 19 / 0 |

#### Storm: buildings, plans and reloads

| City | Workplace churn | Residence churn | Dispatches | Origin refused | Wrong origin | Wrong wealth | Re-plans | Stale plan refused / accepted | Post-reload checks | Sinks re-captured | Post-reload arrivals | Post-reload dead |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 km | 726 | 750 | 5827 | 118 | 0 | 0 | 131 | 131 / 0 | 9 | 17217 | 572 | 0 |
| 4 km | 496 | 477 | 4627 | 11 | 0 | 0 | 85 | 85 / 0 | 12 | 90259 | 768 | 0 |
| 6 km | 308 | 326 | 3119 | 8 | 0 | 0 | 50 | 50 / 0 | 3 | 51080 | 192 | 0 |
| 8 km | 203 | 177 | 1949 | 10 | 0 | 0 | 22 | 22 / 0 | 1 | 30136 | 64 | 0 |

### Service de-clumping (4 vehicles, 24 stops, 2000 steps)

| Policy | Clumped dispatches | A-B-A ping-pongs | Wasted trips | Served | Distinct stops |
|---|---:|---:|---:|---:|---:|
| Vanilla nearest demand | 4248 | 2816 | 4237 | 1431 | 24 |
| Reservations + recent-stop ring | 0 | 0 | 0 | 1469 | 24 |

### Bridge (4 km city, 8 classes per job)

| Check | Result |
|---|---|
| Lockstep e+2: two runs identical | yes (14 ticks applied) |
| Lockstep e+2 equals synchronous solve | yes |
| Async submit -> fresh result (median ms) | 6.796 |
| Async sim-thread poll (mean ns, wait-free) | 6.4 |
| Async result served after topology change | no (vanilla fallback) |
| Async jobs completed / cancelled | 20 / 0 |

Storm result: CLEAN (zero stale acceptances, zero panics)

## Known limits

* The auction does not always reach full balance in 12 rounds on large
  cities. It removes 65–82% of the overflow on the first tick, and carried-over
  prices keep lowering it on later ticks.
* `lookup_degraded` returns the solve-time cost, which may be out of date
  after an edit; only the next hop is re-validated.
* OD distances are Manhattan metres between buildings. Flow-field costs
  can be fed into the same matcher.
* Incremental updates never take a worker away from an untouched commute.
  An uneducated fallback worker in a `requires_educated` job keeps it when
  educated workers become free later, and a long series of deltas can drift
  from what a full solve would pick. A periodic `rebuild` (for example at
  city load) resets the plan.
* Freight matching is limited by sink demand in the synthetic cities (about
  50% of offered units have a consumer).
* No i686 standard library is installed on this machine, so the 32-bit build
  was not compiled here, and the 1.88 MSRV was not checked with a 1.88
  toolchain (only with the installed 1.100). The code only relies on checked
  `u32` indices and APIs stable in 1.88.
