//! Multithreaded off-thread Rust flow-field producer & main-thread pool
//! write-back (Phase 3a, §10 / §12).
//!
//! ## Architecture (Invariants #1, #2, #4)
//!
//! 1. **Workers never touch live engine memory:** The main simulation thread
//!    publishes immutable `RoadGraph` + `EdgeCosts` + `FieldRequest` snapshots
//!    into [`AsyncBridge`] (256 KiB worker stack). Worker threads solve
//!    reverse-Dijkstra [`FlowField`]s purely in Rust on idle CPU cores.
//! 2. **ABA & topology safety:** Every job and result carries the mirror's
//!    `GraphStamp { topology_rev, city_gen, lineage }`. Polling validates both
//!    stamp equality and max age; on any mismatch or worker panic, callers
//!    immediately fall back to vanilla without writing a byte.
//! 3. **Main-thread write-back:** Validated costs are written into
//!    `SC::cVehiclePathPool` (`+0xcc` / `+0xdc` directional 16-byte slots) or
//!    `GB::cPathRouteInfo` (`[pool + 0x10]` node 16-byte slots) as settled
//!    at-rest entries (`g == rhs`, `heap_idx == -1`), keeping vanilla's
//!    `DirDecide` (`0x89ee20`), `NextHop` (`0xc2c7a0`), `SelectTurn`
//!    (`0xc2c980`), and DataViews consistent.
//! 4. **Safe DLL unload:** [`AsyncFlowProducer::signal_shutdown`] is
//!    non-blocking (safe for `SdQuiesce`), and [`AsyncFlowProducer::shutdown`]
//!    joins the worker cleanly (called in `SdDrain`, never `DllMain`).

use core::mem::{offset_of, size_of};

use traffic_solver::bridge::{AsyncBridge, BridgeCounters, JobTicket};
use traffic_solver::flow_field::{
    EdgeCosts, FieldRequest, FieldWorkspace, FlowField, SolveConfig, solve_field,
};
use traffic_solver::graph::{GraphStamp, RoadGraph};

use crate::memory::{EngineMemory, EngineMemoryExt, Pod};
use crate::mirror::{EngineVec, GraphSnapshot, RoadMirror};

/// Default worker stack size (256 KiB — Invariant #4, 32-bit VAS hygiene).
pub const WORKER_STACK_BYTES: usize = 256 * 1024;

/// At-rest `heap_idx` written to settled LPA\* slots (§10).
pub const HEAP_IDX_IDLE: i32 = -1;

/// One 16-byte LPA\* slot in `GB::cPathRouteInfo` (`[pool + 0x10]`) and
/// `SC::cVehiclePathPool` (`+0xcc` / `+0xdc`), verified live in §10 & §12.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LpaSlot {
    /// Priority-queue key (matches `g` at rest).
    pub key: f32,
    /// Priority-queue heap index (`-1` when not queued).
    pub heap_idx: i32,
    /// Current cost-to-go (`g`, read at `+8` by `DirDecide` / `NextHop` / `SelectTurn`).
    pub g: f32,
    /// One-step lookahead cost (`rhs`; equals `g` at rest).
    pub rhs: f32,
}

impl LpaSlot {
    /// Creates an at-rest settled slot (`g == rhs == key`, `heap_idx == -1`).
    #[inline]
    #[must_use]
    pub const fn settled(cost_m: f32) -> Self {
        Self {
            key: cost_m,
            heap_idx: HEAP_IDX_IDLE,
            g: cost_m,
            rhs: cost_m,
        }
    }
}

// SAFETY: plain f32/i32 repr(C) struct without padding.
unsafe impl Pod for LpaSlot {}

const _: () = assert!(size_of::<LpaSlot>() == 16);
const _: () = assert!(offset_of!(LpaSlot, key) == 0x00);
const _: () = assert!(offset_of!(LpaSlot, heap_idx) == 0x04);
const _: () = assert!(offset_of!(LpaSlot, g) == 0x08);
const _: () = assert!(offset_of!(LpaSlot, rhs) == 0x0c);

/// Build-specific pool field offsets (Phase 1 §10 & §12).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PathPoolLayout {
    /// Shared road graph pointer (`+0x04`).
    pub graph_ptr: u32,
    /// `GB::cPathRouteInfo` per-node `LpaSlot` vector (`+0x10`).
    pub node_slots: u32,
    /// `GB::cPathRouteInfo` pending queue vector (`+0x58`).
    pub queue: u32,
    /// `SC::cVehiclePathPool` directional `LpaSlot` vectors (`+0xcc`, `+0xdc`).
    pub vehicle_dir_slots: [u32; 2],
}

impl PathPoolLayout {
    /// EA App 10.3.6.0 layout verified live in §10 & §12.
    pub const EA_10_3_6_0: Self = Self {
        graph_ptr: 0x04,
        node_slots: 0x10,
        queue: 0x58,
        vehicle_dir_slots: [0xcc, 0xdc],
    };
}

/// Errors from main-thread pool write-back (fail closed; never write partial
/// garbage into a mismatched pool).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WriteBackError {
    /// Null or misaligned pool pointer.
    BadPoolPtr(u32),
    /// Could not read engine memory.
    Unreadable(u32),
    /// Could not write engine memory.
    Unwritable(u32),
    /// Pool's graph pointer does not match the expected live graph.
    WrongGraph {
        /// Expected live road graph address.
        expected: u32,
        /// Graph address found in `[pool + 0x04]`.
        found: u32,
    },
    /// Pool slot vector header is malformed or count disagrees with the mirror.
    SlotCountMismatch {
        /// Which vector failed.
        what: &'static str,
        /// Expected count.
        expected: u32,
        /// Found count.
        found: u32,
    },
    /// Solved field's stamp does not match the live mirror.
    StaleField,
}

/// Conversion and sentinel parameters for main-thread `LpaSlot` write-back.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WriteBackParams {
    /// Metres per flow-field decisecond (`1.3889` m/ds at 50 km/h).
    pub metres_per_ds: f32,
    /// Sentinel cost written for unreachable edges/nodes (vanilla `0xda6b60`).
    pub unreachable_cost_m: f32,
}

impl Default for WriteBackParams {
    fn default() -> Self {
        Self {
            metres_per_ds: 1.3889,
            unreachable_cost_m: 1.0e9,
        }
    }
}

/// Summary of one main-thread pool write-back pass.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WriteBackReport {
    /// Settled `LpaSlot`s written to engine memory.
    pub slots_written: u32,
    /// Slots marked unreachable (`unreachable_cost_m`).
    pub unreachable: u32,
}

/// Immutable job passed from the main thread to the off-thread solver worker.
#[derive(Clone, Debug, Default)]
pub struct FlowJob {
    /// Topology snapshot (only cloned when `topology_rev` changes; recycled).
    pub graph: RoadGraph,
    /// Edge travel costs (deciseconds) matching `graph`.
    pub costs: EdgeCosts,
    /// One or more flow-field requests (e.g. worker/shopper/freight pools).
    pub requests: Vec<FieldRequest>,
    /// Solver settings.
    pub solve_cfg: SolveConfig,
}

/// Batch of solved flow fields returned by the off-thread worker.
#[derive(Clone, Debug, Default)]
pub struct FlowBatch {
    /// Solved fields corresponding 1-to-1 with `FlowJob::requests`.
    pub fields: Vec<FlowField>,
}

/// Off-thread multithreaded flow-field producer built on [`AsyncBridge`].
pub struct AsyncFlowProducer {
    bridge: AsyncBridge<FlowJob, FlowBatch>,
    /// Cached graph stamp last copied into the staged job buffer.
    staged_stamp: Option<GraphStamp>,
}

impl AsyncFlowProducer {
    /// Spawns the background flow-field worker with [`WORKER_STACK_BYTES`]
    /// (256 KiB) stack.
    ///
    /// # Errors
    /// Returns an OS error if the worker thread cannot be spawned.
    pub fn spawn() -> std::io::Result<Self> {
        let mut ws = FieldWorkspace::default();
        let mut prev_fields: Vec<FlowField> = Vec::new();
        let bridge = AsyncBridge::spawn(
            WORKER_STACK_BYTES,
            move |job: &FlowJob, cancel, out: &mut FlowBatch| {
                let n = job.requests.len();
                if out.fields.len() < n {
                    out.fields.resize_with(n, FlowField::default);
                } else {
                    out.fields.truncate(n);
                }
                if prev_fields.len() < n {
                    prev_fields.resize_with(n, FlowField::default);
                }
                let check = || cancel.is_cancelled();
                for (i, req) in job.requests.iter().enumerate() {
                    if check() {
                        return false;
                    }
                    let prev = prev_fields.get(i).filter(|f| f.is_solved());
                    if solve_field(
                        &job.graph,
                        &job.costs,
                        req,
                        &job.solve_cfg,
                        prev,
                        &mut ws,
                        &mut out.fields[i],
                        &check,
                    )
                    .is_err()
                    {
                        return false;
                    }
                }
                // Carry solved fields inside the worker closure for cross-tick
                // hysteresis (bridge docs: never keep hysteresis in the recycled
                // result slot).
                for (i, solved) in out.fields.iter().enumerate() {
                    prev_fields[i].clone_from(solved);
                }
                true
            },
        )?;
        Ok(Self {
            bridge,
            staged_stamp: None,
        })
    }

    /// Announces a topology change immediately so any in-flight solve for the
    /// old stamp cancels at its next check.
    pub fn notify_topology(&self, stamp: GraphStamp) {
        let _ = self.bridge.notify_topology(stamp);
    }

    /// Stages the latest mirror snapshot + edge costs + requests and submits
    /// an asynchronous solve job. Non-blocking.
    pub fn submit(
        &mut self,
        mirror: &RoadMirror,
        costs: &EdgeCosts,
        requests: &[FieldRequest],
        solve_cfg: SolveConfig,
        tick: u64,
    ) -> JobTicket {
        let stamp = mirror.graph().stamp();
        let job = self.bridge.stage();
        // Overwrite the back slot completely (bridge contract: recycled slots
        // hold older jobs).
        job.graph.clone_from(mirror.graph());
        job.costs.clone_from(costs);
        job.requests.clear();
        job.requests.extend_from_slice(requests);
        job.solve_cfg = solve_cfg;
        self.staged_stamp = Some(stamp);
        self.bridge.submit(stamp, tick)
    }

    /// Polls for the newest solved batch matching `live_stamp` and within
    /// `max_age` ticks. Non-blocking; returns `None` if stale or worker dead.
    pub fn poll(
        &mut self,
        live_stamp: GraphStamp,
        current_tick: u64,
        max_age: u64,
    ) -> Option<(JobTicket, &FlowBatch)> {
        self.bridge
            .poll_with_max_age(live_stamp, current_tick, max_age)
    }

    /// `true` while the worker thread is alive and has not panicked.
    #[must_use]
    pub fn is_worker_alive(&self) -> bool {
        self.bridge.is_worker_alive()
    }

    /// Worker completion / cancellation / panic counters.
    #[must_use]
    pub fn counters(&self) -> BridgeCounters {
        self.bridge.counters()
    }

    /// Non-blocking shutdown signal (safe inside `SdQuiesce` / `DllMain`).
    pub fn signal_shutdown(&self) {
        self.bridge.signal_shutdown();
    }

    /// Signals shutdown and joins the worker thread cleanly (`SdDrain`).
    pub fn shutdown(&mut self) {
        self.bridge.shutdown();
    }
}

/// Writes a solved [`FlowField`] into a `SC::cVehiclePathPool`'s two
/// directional 16-byte slot vectors (`+0xcc` dir 0, `+0xdc` dir 1) on the
/// main simulation thread.
///
/// Each slot receives [`LpaSlot::settled`] (`g == rhs`, `heap_idx == -1`),
/// converting decisecond flow-field costs to engine metres via
/// `metres_per_ds` (e.g. `1.3889` m/ds at 50 km/h).
///
/// # Errors
/// [`WriteBackError`] if the pool header, graph pointer, slot counts, or
/// field stamp do not validate (fails closed with zero writes).
pub fn write_vehicle_pool_slots(
    mem: &mut impl EngineMemory,
    layout: &PathPoolLayout,
    pool_addr: u32,
    expected_graph: u32,
    mirror: &RoadMirror,
    field: &FlowField,
    params: WriteBackParams,
) -> Result<WriteBackReport, WriteBackError> {
    validate_pool_header(mem, layout, pool_addr, expected_graph, mirror, field)?;
    let link_count = mirror.link_count();
    let mut vecs = [EngineVec::default(); 2];
    for (d, what) in [
        (0usize, "cVehiclePathPool +0xcc"),
        (1usize, "cVehiclePathPool +0xdc"),
    ] {
        let addr = pool_addr.wrapping_add(layout.vehicle_dir_slots[d]);
        let v = mem
            .read_pod::<EngineVec>(addr)
            .ok_or(WriteBackError::Unreadable(addr))?;
        let count = slot_count(v, what)?;
        if count != link_count {
            return Err(WriteBackError::SlotCountMismatch {
                what,
                expected: link_count,
                found: count,
            });
        }
        vecs[d] = v;
    }

    let graph = mirror.graph();
    let mut report = WriteBackReport::default();
    let stride = size_of::<LpaSlot>() as u32;
    for link in 0..link_count {
        for (d, vec) in vecs.iter().enumerate() {
            let cost_m = match mirror.edge(link, d).and_then(|h| field.lookup(graph, h)) {
                Some(entry) => (entry.cost_ds as f32) * params.metres_per_ds,
                None => {
                    report.unreachable += 1;
                    params.unreachable_cost_m
                }
            };
            let slot_addr = vec.first.wrapping_add(link.wrapping_mul(stride));
            if !mem.write_pod(slot_addr, LpaSlot::settled(cost_m)) {
                return Err(WriteBackError::Unwritable(slot_addr));
            }
            report.slots_written += 1;
        }
    }
    Ok(report)
}

/// Writes a solved [`FlowField`] into a `GB::cPathRouteInfo`'s per-node
/// 16-byte slot vector (`[pool + 0x10]`) on the main simulation thread.
///
/// For each graph node, computes the minimum cost-to-go across all routable
/// outgoing half-edges from that node and writes `LpaSlot::settled(cost_m)`.
///
/// # Errors
/// [`WriteBackError`] if validation fails (zero writes).
#[allow(clippy::too_many_arguments)]
pub fn write_route_info_slots(
    mem: &mut impl EngineMemory,
    layout: &PathPoolLayout,
    pool_addr: u32,
    expected_graph: u32,
    mirror: &RoadMirror,
    snap: &GraphSnapshot,
    field: &FlowField,
    params: WriteBackParams,
    scratch_node_costs: &mut Vec<f32>,
) -> Result<WriteBackReport, WriteBackError> {
    validate_pool_header(mem, layout, pool_addr, expected_graph, mirror, field)?;
    let node_count = u32::try_from(snap.nodes.len()).unwrap_or(u32::MAX);
    let vec_addr = pool_addr.wrapping_add(layout.node_slots);
    let vec = mem
        .read_pod::<EngineVec>(vec_addr)
        .ok_or(WriteBackError::Unreadable(vec_addr))?;
    let count = slot_count(vec, "cPathRouteInfo +0x10")?;
    if count != node_count {
        return Err(WriteBackError::SlotCountMismatch {
            what: "cPathRouteInfo +0x10",
            expected: node_count,
            found: count,
        });
    }

    scratch_node_costs.clear();
    scratch_node_costs.resize(snap.nodes.len(), params.unreachable_cost_m);
    let graph = mirror.graph();
    for (link_idx, l) in snap.links.iter().enumerate() {
        let link = link_idx as u32;
        // dir 0 leaves node_a; dir 1 leaves node_b.
        for (d, node_raw) in [(0usize, l.node_a), (1usize, l.node_b)] {
            let Ok(nu) = usize::try_from(node_raw) else {
                continue;
            };
            if nu >= scratch_node_costs.len() {
                continue;
            }
            if let Some(entry) = mirror.edge(link, d).and_then(|h| field.lookup(graph, h)) {
                let c = (entry.cost_ds as f32) * params.metres_per_ds;
                if c < scratch_node_costs[nu] {
                    scratch_node_costs[nu] = c;
                }
            }
        }
    }

    let mut report = WriteBackReport::default();
    let stride = size_of::<LpaSlot>() as u32;
    for (n, &cost_m) in scratch_node_costs.iter().enumerate() {
        if cost_m >= params.unreachable_cost_m {
            report.unreachable += 1;
        }
        let slot_addr = vec.first.wrapping_add((n as u32).wrapping_mul(stride));
        if !mem.write_pod(slot_addr, LpaSlot::settled(cost_m)) {
            return Err(WriteBackError::Unwritable(slot_addr));
        }
        report.slots_written += 1;
    }
    Ok(report)
}

fn validate_pool_header(
    mem: &impl EngineMemory,
    layout: &PathPoolLayout,
    pool_addr: u32,
    expected_graph: u32,
    mirror: &RoadMirror,
    field: &FlowField,
) -> Result<(), WriteBackError> {
    if pool_addr == 0 || !pool_addr.is_multiple_of(4) {
        return Err(WriteBackError::BadPoolPtr(pool_addr));
    }
    if !mirror.is_synced() || !field.is_solved() || field.stamp() != mirror.graph().stamp() {
        return Err(WriteBackError::StaleField);
    }
    let g_addr = pool_addr.wrapping_add(layout.graph_ptr);
    let found = mem
        .read_pod::<u32>(g_addr)
        .ok_or(WriteBackError::Unreadable(g_addr))?;
    if found != expected_graph {
        return Err(WriteBackError::WrongGraph {
            expected: expected_graph,
            found,
        });
    }
    Ok(())
}

fn slot_count(v: EngineVec, what: &'static str) -> Result<u32, WriteBackError> {
    let stride = size_of::<LpaSlot>() as u32;
    if v.first == 0
        || v.last < v.first
        || v.end < v.last
        || !(v.last - v.first).is_multiple_of(stride)
    {
        return Err(WriteBackError::SlotCountMismatch {
            what,
            expected: 0,
            found: u32::MAX,
        });
    }
    Ok((v.last - v.first) / stride)
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant};

    use traffic_solver::flow_field::{CostParams, Sink};
    use traffic_solver::graph::{ClassMask, DynamicState};
    use traffic_solver::vanilla::dir_decide;

    use super::*;
    use crate::mirror::{Limits, MirrorConfig, read_graph};
    use crate::profiles::EA_APP_10_3_6_0;
    use crate::testkit::FakeCity;

    #[test]
    fn async_producer_solves_off_thread_and_writes_back_vehicle_and_route_slots() {
        let mut city = FakeCity::grid(4, 4, 200.0);
        let p = &EA_APP_10_3_6_0;
        let limits = Limits::default();
        let mut snap = GraphSnapshot::default();
        read_graph(
            &city.mem,
            &p.graph,
            city.graph,
            city.link_count(),
            &limits,
            &mut snap,
        )
        .unwrap();
        let mut mirror = RoadMirror::new(MirrorConfig::default(), 1);
        mirror.sync(&snap).unwrap();

        let mut dyn_state = DynamicState::default();
        dyn_state.reset_for(mirror.graph());
        let mut costs = EdgeCosts::default();
        costs
            .compute(mirror.graph(), &dyn_state, None, &CostParams::default())
            .unwrap();

        // Sink on link 0, dir 0 (edge leading from node 0 -> node 1).
        let sink_edge = mirror.edge(0, 0).unwrap();
        let req = FieldRequest {
            class: 1,
            vehicle: ClassMask::CAR,
            sinks: vec![Sink {
                edge: sink_edge,
                start_cost_ds: 0,
                sink_id: 1,
            }],
            track_sinks: false,
        };

        let mut producer = AsyncFlowProducer::spawn().unwrap();
        assert!(producer.is_worker_alive());
        let stamp = mirror.graph().stamp();
        producer.submit(&mirror, &costs, &[req], SolveConfig::default(), 10);

        // Poll until the worker thread publishes the solved batch.
        let deadline = Instant::now() + Duration::from_secs(5);
        let batch = loop {
            if let Some((_, b)) = producer.poll(stamp, 10, 4) {
                break b.clone();
            }
            assert!(Instant::now() < deadline, "worker did not finish in time");
            std::thread::sleep(Duration::from_millis(2));
        };
        assert_eq!(batch.fields.len(), 1);
        assert!(batch.fields[0].is_solved());

        // Allocate a fake SC::cVehiclePathPool + GB::cPathRouteInfo in FakeCity memory.
        let layout = PathPoolLayout::EA_10_3_6_0;
        let pool_addr = 0x5000_0000u32;
        let n_links = mirror.link_count();
        let n_nodes = snap.nodes.len() as u32;
        let dir0_base = 0x5001_0000u32;
        let dir1_base = 0x5002_0000u32;
        let node_base = 0x5003_0000u32;
        city.mem.map_zeroed(pool_addr, 0x200);
        city.mem.map_zeroed(dir0_base, (n_links as usize) * 16);
        city.mem.map_zeroed(dir1_base, (n_links as usize) * 16);
        city.mem.map_zeroed(node_base, (n_nodes as usize) * 16);
        city.mem.poke(pool_addr + layout.graph_ptr, city.graph);
        city.mem.poke(
            pool_addr + layout.vehicle_dir_slots[0],
            EngineVec {
                first: dir0_base,
                last: dir0_base + n_links * 16,
                end: dir0_base + n_links * 16,
            },
        );
        city.mem.poke(
            pool_addr + layout.vehicle_dir_slots[1],
            EngineVec {
                first: dir1_base,
                last: dir1_base + n_links * 16,
                end: dir1_base + n_links * 16,
            },
        );
        city.mem.poke(
            pool_addr + layout.node_slots,
            EngineVec {
                first: node_base,
                last: node_base + n_nodes * 16,
                end: node_base + n_nodes * 16,
            },
        );

        let wb = WriteBackParams::default();
        let r_veh = write_vehicle_pool_slots(
            &mut city.mem,
            &layout,
            pool_addr,
            city.graph,
            &mirror,
            &batch.fields[0],
            wb,
        )
        .unwrap();
        assert_eq!(r_veh.slots_written, n_links * 2);
        assert_eq!(r_veh.unreachable, 0);

        // Link 0 dir 0 IS the sink (cost 0.0), dir 1 goes away from sink (> 0.0):
        // vanilla DirDecide must choose dir 0!
        let s0 = city.mem.read_pod::<LpaSlot>(dir0_base).unwrap();
        let s1 = city.mem.read_pod::<LpaSlot>(dir1_base).unwrap();
        assert_eq!(s0.heap_idx, HEAP_IDX_IDLE);
        assert_eq!(s0.g, s0.rhs);
        assert_eq!(s0.g, 0.0);
        assert!(s1.g > 0.0);
        assert_eq!(dir_decide(None, s0.g, s1.g), 0);

        // Node-slot write-back (`GB::cPathRouteInfo +0x10`) settles every node.
        let mut scratch = Vec::new();
        let r_node = write_route_info_slots(
            &mut city.mem,
            &layout,
            pool_addr,
            city.graph,
            &mirror,
            &snap,
            &batch.fields[0],
            wb,
            &mut scratch,
        )
        .unwrap();
        assert_eq!(r_node.slots_written, n_nodes);
        assert_eq!(r_node.unreachable, 0);
        let n0 = city.mem.read_pod::<LpaSlot>(node_base).unwrap();
        assert_eq!(n0.g, 0.0);
        assert_eq!(n0.heap_idx, HEAP_IDX_IDLE);

        // Non-blocking SdQuiesce signal + clean SdDrain join.
        producer.signal_shutdown();
        producer.shutdown();
        assert!(!producer.is_worker_alive());
    }

    #[test]
    fn write_back_rejects_wrong_graph_and_stale_topology_without_writing() {
        let mut city = FakeCity::grid(3, 3, 150.0);
        let p = &EA_APP_10_3_6_0;
        let mut snap = GraphSnapshot::default();
        read_graph(
            &city.mem,
            &p.graph,
            city.graph,
            city.link_count(),
            &Limits::default(),
            &mut snap,
        )
        .unwrap();
        let mut mirror = RoadMirror::new(MirrorConfig::default(), 1);
        mirror.sync(&snap).unwrap();

        let mut dyn_state = DynamicState::default();
        dyn_state.reset_for(mirror.graph());
        let mut costs = EdgeCosts::default();
        costs
            .compute(mirror.graph(), &dyn_state, None, &CostParams::default())
            .unwrap();
        let req = FieldRequest {
            class: 1,
            vehicle: ClassMask::CAR,
            sinks: vec![Sink {
                edge: mirror.edge(0, 0).unwrap(),
                start_cost_ds: 0,
                sink_id: 1,
            }],
            track_sinks: false,
        };
        let mut ws = FieldWorkspace::default();
        let mut field = FlowField::default();
        solve_field(
            mirror.graph(),
            &costs,
            &req,
            &SolveConfig::default(),
            None,
            &mut ws,
            &mut field,
            &|| false,
        )
        .unwrap();

        let layout = PathPoolLayout::EA_10_3_6_0;
        let pool_addr = 0x5100_0000u32;
        city.mem.map_zeroed(pool_addr, 0x200);
        city.mem.poke(pool_addr + layout.graph_ptr, 0xDEAD_BEEFu32);

        // Wrong graph pointer -> fails closed with zero writes.
        assert_eq!(
            write_vehicle_pool_slots(
                &mut city.mem,
                &layout,
                pool_addr,
                city.graph,
                &mirror,
                &field,
                WriteBackParams::default(),
            ),
            Err(WriteBackError::WrongGraph {
                expected: city.graph,
                found: 0xDEAD_BEEF,
            })
        );

        // Fix graph ptr, then advance mirror topology (simulate city reload) -> StaleField.
        city.mem.poke(pool_addr + layout.graph_ptr, city.graph);
        mirror.reset_city();
        mirror.sync(&snap).unwrap();
        assert_eq!(
            write_vehicle_pool_slots(
                &mut city.mem,
                &layout,
                pool_addr,
                city.graph,
                &mirror,
                &field,
                WriteBackParams::default(),
            ),
            Err(WriteBackError::StaleField)
        );
    }
}
