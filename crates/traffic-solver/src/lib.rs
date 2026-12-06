//! Pure-Rust solver core for the SimCity (2013) overhaul runtime (Phase 0).
//!
//! The crate has no Windows-only dependencies and no C dependencies. It is
//! written to run inside a 32-bit (`i686-pc-windows-msvc`) host DLL:
//!
//! * All graph indices are `u32`. Every `usize -> u32` narrowing goes through a
//!   checked conversion (`clippy::cast_possible_truncation` is enforced on the
//!   library), and byte counts are computed in saturating `u64`.
//! * Solver buffers live in reusable workspaces. A steady-state tick does not
//!   allocate: vectors are cleared and refilled, never rebuilt.
//! * Workers only see immutable snapshots ([`graph::RoadGraph`],
//!   [`graph::DynamicState`], [`flow_field::EdgeCosts`]). Every output carries a
//!   [`graph::GraphStamp`] and is validated against `(slot, generation)` handles
//!   before use. A mismatch returns `None`, and the caller falls back to vanilla.
//! * Library code has no `unwrap()` / `expect()`, and cost arithmetic avoids
//!   `powi` / `hypot`, so `i686` and `x86_64` produce identical fields.
//!
//! The hook-side mirror contract (dirty flag, edit batches, external keys,
//! degraded lookups, bridge shutdown) is described in [`graph`] and
//! [`bridge`].
//!
//! Modules:
//!
//! * [`graph`]: edge-based (turn-expanded) CSR road graph, topology editor and
//!   per-tick dynamic columns.
//! * [`flow_field`]: parallel multi-source reverse Dijkstra cost-to-go fields.
//! * [`priced_sinks`]: auction-style basin balancing for dynamic sinks.
//! * [`od_matcher`]: many-to-many `(Wealth, Education)` OD assignment
//!   (cancellable full solve and incremental delta-matching with
//!   [`od_matcher::IncrementalOd`]) and the shift dispatcher.
//! * [`commute_econ`]: salary-vs-commute-cost utility and wealth-tiered
//!   mode choice (Walk, city buses, Streetcar, Subway, Rail, Ferry, Car).
//! * [`education`]: 3-tier schools, the natural education pyramid,
//!   worker-carried industrial tech level and the earned-wealth pull.
//! * [`transit`]: stop reservations, anti-ping-pong rings, fixed lines,
//!   headway control and mode choice.
//! * [`bridge`]: lock-free triple buffers and the async / lockstep coordinator
//!   (panic barrier, health-gated polls, explicit shutdown).
//! * [`synth`]: synthetic city generator (2 / 4 / 6 / 8 km = 1x1 to 4x4
//!   vanilla tiles) and building-edit deltas for tests and benchmarks.
//! * [`stress`]: bulldoze-storm fuzzing shared by tests and benchmarks.
//! * `snapshot` (feature `snapshot`): self-contained JSON tick snapshots,
//!   exact replay and replay-agreement scoring.
//! * [`vanilla`]: bit-exact models of the game's own routing decisions
//!   (`SelectTurn` with its per-pool LCG, `DirDecide`), verified at 100%
//!   against live captures in `tests/vanilla_replay.rs`.
#![warn(clippy::cast_possible_truncation)]

pub mod bridge;
pub mod commute_econ;
pub mod education;
pub mod flow_field;
pub mod graph;
pub mod od_matcher;
pub mod priced_sinks;
pub mod rng;
#[cfg(feature = "snapshot")]
pub mod snapshot;
pub mod stress;
pub mod synth;
pub mod transit;
pub mod util;
pub mod vanilla;
