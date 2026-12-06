//! Bus and transit stop de-clumping bridge (Phase 2b, §14).
//!
//! Phase 1b (§14) mapped how SimCity (2013) dispatches buses between stops on
//! EA App 10.3.6.0:
//!
//! * `ArriveUnload` (`0x729ed0`) passes the **transaction index**, whose
//!   `+0x00` word indexes the `cEcoTransportEntry` deque (`[sim+0x10]+0x284`,
//!   `mID` at `+0x08` = FNV-1 of lower-case name: `bust2 = 0xDF88E6C3`, etc.).
//! * Buses advance stop-to-stop via `DispatchToWaypoint` (`0x722130`,
//!   `bool __thiscall(cTransportVehicle*, cVehicleAgent*, rec92*, int transIdx)`),
//!   called from `0x733df0` (bus at stop → next stop) and `0x72d808`
//!   (end of path → depot).
//! * Each `cVehicleAgent` holds its pending waypoint itinerary vector at
//!   `agent + 0xcc .. + 0xd0` of 12-byte [`WaypointQueueItem`]s
//!   `{waypoint_id, half_edge, flags}`.
//! * Vanilla never tracks stop reservations or recently served stops, so
//!   multiple buses chase the same nearest stop in conga lines and `A <-> B`
//!   ping-pong.
//!
//! [`BusDispatchController`] wraps `traffic_solver::transit::ServiceDispatcher`
//! over [`EngineMemory`]: before `DispatchToWaypoint` consumes `queue[0]`, it
//! selects the best unreserved, non-recent stop from the bus's itinerary and
//! promotes it to slot `0` (swapping in-place — zero allocation, no vector
//! resize, preserving every waypoint in the queue).
//!
//! **Load-aware mode** (Phase 3b, [`BusDispatchConfig::load_aware`]) adds two
//! engine-observable signals so an under-provisioned or overloaded fleet is
//! not pushed away from overflowing hubs:
//!
//! * **Spillover feedback** — [`BusDispatchController::on_stop_served_with_load`]
//!   is called when a bus leaves a stop (the `0x733df0` "bus at stop -> next
//!   stop" site, right before `DispatchToWaypoint`) with its load / capacity
//!   and the riders still queued. A stop left full or with riders behind is
//!   flagged *overflowing*: it skips the recent-stop ring and accepts up to
//!   `max_overflow_slots` inbound buses. A clean (drained) departure clears
//!   the flag back to one-bus exclusivity.
//! * **Fleet pressure** — an integer EWMA of the share of overflowing
//!   departures shrinks how far down vanilla's `+0xcc` priority queue a bus
//!   may be promoted, so a saturated fleet does not deadhead across the city
//!   while the top-ranked hubs overflow.

use core::mem::{offset_of, size_of};
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock, PoisonError};

pub use traffic_solver::transit::StopServiceOutcome;
use traffic_solver::transit::{
    ChooseOptions, DEFAULT_MAX_OVERFLOW_SLOTS, ServiceDispatcher, ServiceStats, StopId,
    VehicleHandle,
};

use crate::memory::{EngineMemory, EngineMemoryExt, Pod};
use crate::mirror::EngineVec;

/// Lower-case FNV-1 hash (`* 0x01000193 ^ byte`, offset `0x811c9dc5`) used by
/// GlassBox `cEcoTransportEntry::mID`.
#[must_use]
pub const fn fnv1_lower(name: &[u8]) -> u32 {
    let mut h: u32 = 0x811c_9dc5;
    let mut i = 0;
    while i < name.len() {
        let mut b = name[i];
        if b >= b'A' && b <= b'Z' {
            b += 32;
        }
        h = h.wrapping_mul(0x0100_0193) ^ (b as u32);
        i += 1;
    }
    h
}

/// Verified `cEcoTransportEntry::mID` hashes for city/school/regional buses.
pub const MID_BUS_T1: u32 = fnv1_lower(b"bust1");
/// Municipal Bus T2 (`0xDF88E6C3`, verified live in §14).
pub const MID_BUS_T2: u32 = fnv1_lower(b"bust2");
/// School Bus T1.
pub const MID_SCHOOL_BUS_T1: u32 = fnv1_lower(b"schoolbust1");
/// School Bus T2.
pub const MID_SCHOOL_BUS_T2: u32 = fnv1_lower(b"schoolbust2");
/// Regional / Coach Bus T2.
pub const MID_COACH_T2: u32 = fnv1_lower(b"coacht2");

const _: () = assert!(MID_BUS_T2 == 0xDF88_E6C3);

/// Returns `true` if `mid` is one of the managed bus `TransportEntry::mID`s.
#[must_use]
pub const fn is_bus_transport_mid(mid: u32) -> bool {
    matches!(
        mid,
        MID_BUS_T1 | MID_BUS_T2 | MID_SCHOOL_BUS_T1 | MID_SCHOOL_BUS_T2 | MID_COACH_T2
    )
}

/// Returns `true` only for the **city** bus `TransportEntry::mID`s
/// (`bust1`, `bust2`): school buses and regional coaches are excluded.
#[must_use]
pub const fn is_city_bus_mid(mid: u32) -> bool {
    matches!(mid, MID_BUS_T1 | MID_BUS_T2)
}

/// One pending stop entry inside `cVehicleAgent + 0xcc .. + 0xd0` (12 bytes, §14).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WaypointQueueItem {
    /// Engine waypoint / stop identifier.
    pub waypoint_id: u32,
    /// Link half-edge (`link * 2 | end`).
    pub half_edge: i32,
    /// Queue item flags (`1` for standard stop entries pushed by `0x818560`).
    pub flags: u32,
}

// SAFETY: plain integer repr(C) struct without padding.
unsafe impl Pod for WaypointQueueItem {}

const _: () = assert!(size_of::<WaypointQueueItem>() == 12);

/// Build-specific addresses & offsets for Phase 2b/3a bus de-clumping (§14).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BusLayout {
    /// `std::vector<WaypointQueueItem>` inside `cVehicleAgent` (`+0xcc`).
    pub agent_queue_offset: u32,
    /// `DispatchToWaypoint` direct function VA (`0x722130`).
    pub dispatch_to_waypoint_va: u32,
    /// Direct `call rel32` site for bus stop -> next stop (`0x733df0`).
    pub bus_stop_callsite_va: u32,
    /// Direct `call rel32` site for end-of-path -> depot (`0x72d808`).
    pub end_of_path_callsite_va: u32,
    /// `cTransportVehicle` vtable slot for `PickNextStop` (`32`, `0x729160`).
    pub pick_next_stop_slot: u32,
    /// `cTransportVehicle + 0x30`: handler ID (`0x54ABDF8C` cartraffic).
    pub vehicle_handler_offset: u32,
    /// `cTransportVehicle + 0x44`: `cAgentSimulator*` (pinned by `0x722130` prologue `8B 4E 44`).
    pub vehicle_sim_offset: u32,
    /// `cAgentSimulator` vtable (`0x00d2_0888`, §14).
    pub sim_vtable: u32,
    /// `[sim + 0x10]`: content definitions object (vtable `0x00d2_0ca0`, §14).
    pub sim_content_offset: u32,
    /// Content definitions vtable (`0x00d2_0ca0`, §14).
    pub content_vtable: u32,
    /// `content + 0x284`: `std::deque<cEcoTransportEntry>` begin iterator `{cur, first, last, node}`.
    pub transport_entries_begin_offset: u32,
    /// `content + 0x294`: `std::deque<cEcoTransportEntry>` end iterator `{cur, first, last, node}`.
    pub transport_entries_end_offset: u32,
    /// `cEcoTransportEntry` stride in bytes (`0xd4` = 212 B, §14).
    pub transport_entry_stride: u32,
    /// `cEcoTransportEntry` entries per EASTL deque block (`4`, §14).
    pub transport_entry_block_len: u32,
    /// `cEcoTransportEntry + 0x08`: `mID` (FNV-1 lower-case name hash).
    pub transport_entry_mid_offset: u32,
    /// `sim + 0x165c`: `std::vector<u32>` transaction generation array (bit 0 set = free slot).
    pub sim_trans_gen_vec_offset: u32,
    /// `sim + 0x166c`: base pointer of 200-byte (`0xc8`) transaction records.
    pub sim_trans_base_offset: u32,
    /// Transaction record stride in bytes (`0xc8` = 200 B, §14).
    pub trans_stride: u32,
    /// Transaction `+0x00`: `u32` `cEcoTransportEntry` index.
    pub trans_entry_idx_offset: u32,
}

impl BusLayout {
    /// EA App 10.3.6.0 layout verified in Phase 1b (§14 / §29.2).
    pub const EA_10_3_6_0: Self = Self {
        agent_queue_offset: 0xcc,
        dispatch_to_waypoint_va: 0x0072_2130,
        bus_stop_callsite_va: 0x0073_3df0,
        end_of_path_callsite_va: 0x0072_d808,
        pick_next_stop_slot: 32,
        vehicle_handler_offset: 0x30,
        vehicle_sim_offset: 0x44,
        sim_vtable: 0x00d2_0888,
        sim_content_offset: 0x10,
        content_vtable: 0x00d2_0ca0,
        transport_entries_begin_offset: 0x284,
        transport_entries_end_offset: 0x294,
        transport_entry_stride: 0xd4,
        transport_entry_block_len: 4,
        transport_entry_mid_offset: 0x08,
        sim_trans_gen_vec_offset: 0x165c,
        sim_trans_base_offset: 0x166c,
        trans_stride: 0xc8,
        trans_entry_idx_offset: 0x00,
    };
}

/// Configuration for [`BusDispatchController`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BusDispatchConfig {
    /// Master enable switch.
    pub enabled: bool,
    /// Maximum stop/waypoint table capacity for stop reservations.
    pub max_stops: u32,
    /// Maximum queue items inspected per dispatch call (bounds memory reads).
    pub max_queue_len: u32,
    /// Phase 3b load-aware dispatch (overflow slots + pressure-bounded
    /// lookahead). Without load reports it behaves exactly like the
    /// non-load-aware controller.
    pub load_aware: bool,
    /// Total concurrent inbound buses allowed at an overflowing stop.
    pub max_overflow_slots: u8,
    /// Fleet-pressure EWMA smoothing on drained departures:
    /// `alpha = 2^-pressure_shift`.
    pub pressure_shift: u8,
    /// Fleet-pressure EWMA smoothing on overflowing departures (smaller
    /// reacts faster when a peak starts): `alpha = 2^-pressure_rise_shift`.
    pub pressure_rise_shift: u8,
    /// At or below this pressure (permille of overflowing departures) the
    /// whole queue (`max_queue_len`) may be promoted from.
    pub pressure_free_permille: u16,
    /// At or above this pressure only the top `min_lookahead` queue entries
    /// may be promoted (linear in between).
    pub pressure_saturated_permille: u16,
    /// Smallest promotion window under full pressure.
    pub min_lookahead: u32,
    /// A departure at or above this load (permille of capacity) counts as
    /// "departed full" and flags the stop overflowing.
    pub full_load_permille: u16,
    /// Vehicle slots `0..prealloc_vehicles` get their dispatcher state
    /// allocated up front.
    pub prealloc_vehicles: u32,
}

impl BusDispatchConfig {
    /// Load-aware bus de-clumping configuration (default Phase 3a/3b mode).
    #[must_use]
    pub fn load_aware() -> Self {
        Self::default()
    }

    /// The Phase 3a controller (reservations + ring, unbounded lookahead,
    /// load reports ignored), kept for A/B comparison.
    #[must_use]
    pub fn non_load_aware() -> Self {
        Self {
            load_aware: false,
            ..Self::default()
        }
    }

    /// Promotion window (queue entries) at fleet pressure `permille`.
    #[must_use]
    pub fn lookahead_at(&self, permille: u32) -> u32 {
        let max = self.max_queue_len.max(1);
        if !self.load_aware {
            return max;
        }
        let min = self.min_lookahead.clamp(1, max);
        let lo = u32::from(self.pressure_free_permille);
        let hi = u32::from(self.pressure_saturated_permille).max(lo + 1);
        if permille <= lo {
            max
        } else if permille >= hi {
            min
        } else {
            max - (max - min) * (permille - lo) / (hi - lo)
        }
    }
}

impl Default for BusDispatchConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            max_stops: 16_384,
            max_queue_len: 32,
            load_aware: true,
            max_overflow_slots: DEFAULT_MAX_OVERFLOW_SLOTS,
            pressure_shift: 4,
            pressure_rise_shift: 0,
            pressure_free_permille: 100,
            pressure_saturated_permille: 350,
            min_lookahead: 2,
            full_load_permille: 600,
            prealloc_vehicles: 1024,
        }
    }
}

/// Outcome of one pre-`DispatchToWaypoint` itinerary check.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DispatchDecision {
    /// Feature disabled or queue has `< 2` entries (nothing to reorder).
    Passthrough,
    /// Queue head was already the best unreserved, non-recent stop; reserved it.
    KeptHead {
        /// Reserved waypoint/stop ID.
        stop: StopId,
    },
    /// Promoted `from_index` to slot `0` in-place to avoid clumping/ping-pong.
    Promoted {
        /// Original queue index moved to slot `0`.
        from_index: usize,
        /// Reserved waypoint/stop ID.
        stop: StopId,
    },
    /// No unreserved, non-recent stop in the queue; left vanilla order intact.
    NoAlternative,
    /// Engine memory unreadable or malformed queue vector; failed closed.
    InvalidMemory,
}

/// Main-thread bus & service de-clumping controller wrapping
/// `traffic_solver::transit::ServiceDispatcher<4>`.
#[derive(Debug)]
pub struct BusDispatchController {
    cfg: BusDispatchConfig,
    dispatcher: ServiceDispatcher<4>,
    /// Reusable scratch buffer of queue items (zero steady-state alloc).
    queue_buf: Vec<WaypointQueueItem>,
    /// Reusable scratch buffer of `(StopId, cost)` candidates.
    cand_buf: Vec<(StopId, u32)>,
    /// Cumulative promotions performed.
    pub promotions: u64,
}

impl BusDispatchController {
    /// Creates a new bus dispatch controller with pre-allocated scratch space.
    #[must_use]
    pub fn new(cfg: BusDispatchConfig) -> Self {
        let cap = cfg.max_queue_len.min(64) as usize;
        Self {
            cfg,
            dispatcher: Self::make_dispatcher(&cfg),
            queue_buf: Vec::with_capacity(cap),
            cand_buf: Vec::with_capacity(cap),
            promotions: 0,
        }
    }

    /// Resets all stop reservations and recent-stop rings (city change/re-arm).
    pub fn reset(&mut self) {
        self.dispatcher = Self::make_dispatcher(&self.cfg);
        self.promotions = 0;
    }

    fn make_dispatcher(cfg: &BusDispatchConfig) -> ServiceDispatcher<4> {
        let slots = if cfg.load_aware {
            cfg.max_overflow_slots
        } else {
            1
        };
        let mut d = ServiceDispatcher::new(cfg.max_stops)
            .with_max_overflow_slots(slots)
            .with_pressure_shifts(cfg.pressure_rise_shift, cfg.pressure_shift);
        d.reserve_vehicles(cfg.prealloc_vehicles);
        d
    }

    /// The configuration.
    #[must_use]
    pub fn config(&self) -> &BusDispatchConfig {
        &self.cfg
    }

    /// Fleet saturation (permille of recent departures that overflowed).
    #[must_use]
    pub fn fleet_pressure_permille(&self) -> u32 {
        self.dispatcher.fleet_pressure().permille()
    }

    /// Current promotion window (queue entries) given the fleet pressure.
    #[must_use]
    pub fn current_lookahead(&self) -> u32 {
        self.cfg.lookahead_at(self.fleet_pressure_permille())
    }

    /// `true` while `stop` (an engine waypoint id) is flagged overflowing.
    #[must_use]
    pub fn is_overflowing(&self, stop: StopId) -> bool {
        self.dispatcher.is_overflowing(self.normalize_stop(stop))
    }

    /// Underlying `traffic_solver` service dispatcher counters.
    #[must_use]
    pub fn stats(&self) -> ServiceStats {
        self.dispatcher.stats()
    }

    /// Current reserved target stop of `vehicle`, if any.
    #[must_use]
    pub fn target_of(&self, vehicle: VehicleHandle) -> Option<StopId> {
        self.dispatcher.target_of(vehicle)
    }

    /// Records that `vehicle` just served `stop` (releases its reservation and
    /// pushes `stop` onto its 4-stop anti-ping-pong ring).
    pub fn on_stop_served(&mut self, vehicle: VehicleHandle, stop: StopId) {
        if self.cfg.enabled {
            self.dispatcher.arrive(vehicle, self.normalize_stop(stop));
        }
    }

    /// Records that `vehicle` reached `stop` (`ArriveUnload`) and releases its
    /// inbound hold; the load report follows on departure via
    /// [`BusDispatchController::on_stop_served_with_load`]. With `load_aware`
    /// off this is [`BusDispatchController::on_stop_served`].
    pub fn on_stop_reached(&mut self, vehicle: VehicleHandle, stop: StopId) {
        if !self.cfg.enabled {
            return;
        }
        let stop = self.normalize_stop(stop);
        if self.cfg.load_aware {
            self.dispatcher.reach(vehicle, stop);
        } else {
            self.dispatcher.arrive(vehicle, stop);
        }
    }

    /// Records that `vehicle` finished serving `stop` with spillover feedback
    /// (call it as the bus leaves the stop, before `prepare_dispatch`).
    ///
    /// With `load_aware` off this is [`BusDispatchController::on_stop_served`].
    pub fn on_stop_served_with_load(
        &mut self,
        vehicle: VehicleHandle,
        stop: StopId,
        outcome: StopServiceOutcome,
    ) {
        if !self.cfg.enabled {
            return;
        }
        let stop = self.normalize_stop(stop);
        if self.cfg.load_aware {
            self.dispatcher.arrive_with_outcome(vehicle, stop, outcome);
        } else {
            self.dispatcher.arrive(vehicle, stop);
        }
    }

    /// [`BusDispatchController::on_stop_served_with_load`] from the bus's
    /// departure `load` / `capacity` and, when readable, the riders still
    /// queued at the stop.
    pub fn on_bus_departed(
        &mut self,
        vehicle: VehicleHandle,
        stop: StopId,
        load: u32,
        capacity: u32,
        riders_left: Option<u32>,
    ) {
        let outcome = StopServiceOutcome::from_departure_with_threshold(
            load,
            capacity,
            riders_left,
            u32::from(self.cfg.full_load_permille),
        );
        self.on_stop_served_with_load(vehicle, stop, outcome);
    }

    /// Releases reservations for a despawned bus/service vehicle.
    pub fn on_vehicle_despawn(&mut self, vehicle: VehicleHandle) {
        self.dispatcher.despawn(vehicle);
    }

    /// Inspects `agent`'s itinerary queue (`agent + layout.agent_queue_offset`)
    /// before `DispatchToWaypoint` pops slot `0`. If slot `0` is already
    /// reserved by another bus or was recently visited by `vehicle`, swaps the
    /// best unreserved, non-recent queue entry into slot `0` in-place.
    ///
    /// Preserves every item in the queue, performs zero vector resizing, and
    /// fails closed (leaves vanilla memory untouched) on any validation error.
    pub fn prepare_dispatch(
        &mut self,
        mem: &mut impl EngineMemory,
        layout: &BusLayout,
        agent_addr: u32,
        vehicle: VehicleHandle,
    ) -> DispatchDecision {
        if !self.cfg.enabled || agent_addr == 0 || !agent_addr.is_multiple_of(4) {
            return DispatchDecision::Passthrough;
        }
        let q_addr = agent_addr.wrapping_add(layout.agent_queue_offset);
        let Some(vec) = mem.read_pod::<EngineVec>(q_addr) else {
            return DispatchDecision::InvalidMemory;
        };
        if vec.first == 0 || vec.last < vec.first || vec.end < vec.last {
            return DispatchDecision::InvalidMemory;
        }
        let stride = size_of::<WaypointQueueItem>() as u32;
        let bytes = vec.last - vec.first;
        if !bytes.is_multiple_of(stride) {
            return DispatchDecision::InvalidMemory;
        }
        let total = bytes / stride;
        if total == 0 {
            return DispatchDecision::Passthrough;
        }
        let n = total.min(self.cfg.max_queue_len) as usize;
        self.queue_buf.resize(n, WaypointQueueItem::default());
        if !mem.read_slice(vec.first, &mut self.queue_buf) {
            return DispatchDecision::InvalidMemory;
        }

        // Map waypoint IDs into dense stop IDs within `max_stops` via modulo
        // only when needed, preferring exact IDs when in-range.
        self.cand_buf.clear();
        for (idx, item) in self.queue_buf.iter().enumerate() {
            let stop = self.normalize_stop(item.waypoint_id);
            // Preserve vanilla's preference order as base cost (idx * 10) so
            // the earliest unreserved, non-recent stop in the itinerary wins.
            self.cand_buf.push((stop, (idx as u32) * 10));
        }

        let opts = if self.cfg.load_aware {
            let permille = self.fleet_pressure_permille();
            ChooseOptions {
                lookahead: self.cfg.lookahead_at(permille) as usize,
                relax_recent_in_window: true,
                // A saturated fleet never deadheads past the window: the
                // bus keeps vanilla's head instead (NoAlternative).
                full_scan_fallback: permille < u32::from(self.cfg.pressure_saturated_permille),
            }
        } else {
            ChooseOptions::default()
        };
        let Some(chosen_stop) = self
            .dispatcher
            .choose_next_with(vehicle, &self.cand_buf, opts)
        else {
            return DispatchDecision::NoAlternative;
        };

        let Some(chosen_idx) = self
            .queue_buf
            .iter()
            .position(|it| self.normalize_stop(it.waypoint_id) == chosen_stop)
        else {
            return DispatchDecision::NoAlternative;
        };

        if chosen_idx == 0 {
            return DispatchDecision::KeptHead { stop: chosen_stop };
        }

        // Swap queue[0] and queue[chosen_idx] in-place.
        let head_item = self.queue_buf[0];
        let chosen_item = self.queue_buf[chosen_idx];
        let chosen_addr = vec.first.wrapping_add((chosen_idx as u32) * stride);
        if !mem.write_pod(vec.first, chosen_item) {
            return DispatchDecision::InvalidMemory;
        }
        if !mem.write_pod(chosen_addr, head_item) {
            // Roll back head write on partial failure.
            let _ = mem.write_pod(vec.first, head_item);
            return DispatchDecision::InvalidMemory;
        }
        self.promotions += 1;
        DispatchDecision::Promoted {
            from_index: chosen_idx,
            stop: chosen_stop,
        }
    }

    #[inline]
    fn normalize_stop(&self, waypoint_id: u32) -> StopId {
        if waypoint_id < self.cfg.max_stops {
            waypoint_id
        } else {
            waypoint_id % self.cfg.max_stops.max(1)
        }
    }
}

// ---------------------------------------------------------------------------
// Live Phase 3a hook wrapper, fixed-size bus handle table, stats & status export.

/// Arguments of one `DispatchToWaypoint(veh; agent*, rec92*, transIdx)` call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BusDispatchCall {
    /// `ecx`: `cTransportVehicle*`.
    pub veh: u32,
    /// `cVehicleAgent*`.
    pub agent: u32,
    /// `rec92*` (92-byte per-vehicle record).
    pub rec: u32,
    /// Transaction index (`int transIdx`, indexes `[sim+0x165c]` / `[sim+0x166c]`).
    pub trans_idx: i32,
}

/// Verified, write-once target for the `0x733df0` bus de-clumping call-site hook.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BusTarget {
    /// Verified build offsets & VAs.
    pub layout: BusLayout,
    /// Cartraffic handler ID (`0x54ABDF8C`; drone / boat share `cTransportVehicle`).
    pub car_handler: u32,
    /// Verified `cTransportVehicle` vtable (`0xd26b84`).
    pub vehicle_vtable: u32,
}

/// Why a `0x733df0` call was gated (left completely vanilla).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BusGateSkip {
    /// `veh+0x30 != car_handler` (drone / boat transport).
    NotCars,
    /// Negative `trans_idx`.
    NegativeTransIdx,
    /// Transaction slot generation has bit 0 set (free slot).
    InactiveSlot,
    /// Bus waypoint queue is empty or agent pointer is null/misaligned.
    EmptyQueue,
}

/// Validation or memory error on the `0x733df0` hot path (fail-closed to vanilla).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BusHookError {
    /// Memory at this address could not be read.
    Unreadable(u32),
    /// `[veh]` is not the verified `cTransportVehicle` vtable.
    ForeignVehicle(u32),
    /// `[sim]` is not the verified `cAgentSimulator` vtable.
    ForeignSim(u32),
    /// `[[sim+0x10]]` is not the verified content-defs vtable.
    ForeignContent(u32),
    /// Generation vector header or `trans_idx` bounds check failed.
    BadTransaction(u32),
    /// `cEcoTransportEntry` deque header or entry index bounds check failed.
    BadTransportEntry(u32),
    /// `cVehicleAgent + 0xcc` queue vector unreadable or malformed.
    InvalidQueue,
    /// Controller mutex busy or not initialized.
    ControllerUnavailable,
}

/// Outcome of one pre-`DispatchToWaypoint` (`0x733df0`) hook evaluation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BusHookDecision {
    /// Kill switch tripped or bus de-clumping disarmed.
    Bypassed,
    /// Gated before or after bus identification (vanilla order kept).
    Gated {
        /// Reason the call was gated.
        skip: BusGateSkip,
        /// `true` if the transaction was already identified as a managed bus.
        is_bus: bool,
    },
    /// Valid cartraffic transaction that is not a managed bus (commuter car, etc.).
    NonBus {
        /// `cEcoTransportEntry::mID`.
        mid: u32,
    },
    /// Managed bus kept `queue[0]` (already best unreserved, non-recent stop).
    BusKept {
        /// Reserved waypoint/stop ID.
        stop: StopId,
        /// Dense handle in the bus controller.
        vehicle: VehicleHandle,
    },
    /// Managed bus promoted `queue[from_index]` to slot `0` in-place.
    BusPromoted {
        /// Original queue index swapped into slot `0`.
        from_index: usize,
        /// Reserved waypoint/stop ID.
        stop: StopId,
        /// Dense handle in the bus controller.
        vehicle: VehicleHandle,
    },
    /// Managed bus had no unreserved/non-recent alternative; vanilla head kept.
    BusNoAlternative {
        /// Dense handle in the bus controller.
        vehicle: VehicleHandle,
    },
    /// Validation or memory failure; failed closed to vanilla.
    Error {
        /// Failure reason.
        error: BusHookError,
        /// `true` if the transaction was already identified as a managed bus.
        is_bus: bool,
    },
}

/// Outcome of one live-bus `ScanStop` (`0x724b30`) de-clump evaluation
/// (§36.4 Phase 3a), folded into the same [`Sc13BusStatus`] counters as
/// `0x733df0` (ABI unchanged): every outcome counts one `calls` and one
/// `bus_calls`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BusDeclumpOutcome {
    /// Vanilla `ScanStop` ran unchanged (uncontested stop, own queued stop,
    /// pinned target, no alternative, dropped pin): counts `kept`.
    Kept,
    /// Clump detected and the bus was pinned to an idle stop of the same
    /// pool (`al = 0` on the clumped stop): counts `promoted`.
    Promoted,
    /// A pinned bus skipped a non-target stop (`al = 0`).
    PinnedReject,
    /// Engine data failed validation (vanilla ran): counts `errors`.
    Error,
}

/// Lock-free hot-path counters for the `0x733df0` bus de-clumping hook.
#[derive(Debug, Default)]
pub struct BusHookStats {
    calls: AtomicU64,
    bus_calls: AtomicU64,
    promoted: AtomicU64,
    kept: AtomicU64,
    non_bus_skipped: AtomicU64,
    overflow_departures: AtomicU64,
    gated: AtomicU64,
    bypassed: AtomicU64,
    errors: AtomicU64,
}

/// Plain copy of [`BusHookStats`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BusHookStatsSnapshot {
    /// Total entries to the `0x733df0` hook plus live-bus `ScanStop`
    /// de-clump evaluations ([`BusHookStats::record_declump`]).
    pub calls: u64,
    /// Calls identified as a managed bus (`is_bus_transport_mid`).
    pub bus_calls: u64,
    /// Bus itineraries where a non-head stop was promoted into slot `0`,
    /// plus `ScanStop` clumps redirected to an idle stop of the same pool.
    pub promoted: u64,
    /// Bus itineraries where slot `0` was kept (already best or no alternative).
    pub kept: u64,
    /// Non-bus cartraffic transactions passed straight through untouched.
    pub non_bus_skipped: u64,
    /// Overflowing departures reported to the load-aware controller.
    pub overflow_departures: u64,
    /// Gated calls (non-cartraffic, negative index, inactive slot, empty queue).
    pub gated: u64,
    /// Bypassed calls (kill switch tripped or feature disarmed).
    pub bypassed: u64,
    /// Validation / memory / lock failures (failed closed).
    pub errors: u64,
}

impl BusHookStats {
    /// Zeroed counters (`const`-constructible for process-wide statics).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            calls: AtomicU64::new(0),
            bus_calls: AtomicU64::new(0),
            promoted: AtomicU64::new(0),
            kept: AtomicU64::new(0),
            non_bus_skipped: AtomicU64::new(0),
            overflow_departures: AtomicU64::new(0),
            gated: AtomicU64::new(0),
            bypassed: AtomicU64::new(0),
            errors: AtomicU64::new(0),
        }
    }

    /// Records one hook decision.
    pub fn record(&self, d: &BusHookDecision) {
        let bump = |c: &AtomicU64| {
            c.fetch_add(1, Ordering::Relaxed);
        };
        bump(&self.calls);
        match *d {
            BusHookDecision::Bypassed => bump(&self.bypassed),
            BusHookDecision::Gated { is_bus, .. } => {
                if is_bus {
                    bump(&self.bus_calls);
                }
                bump(&self.gated);
            }
            BusHookDecision::NonBus { .. } => bump(&self.non_bus_skipped),
            BusHookDecision::BusKept { .. } | BusHookDecision::BusNoAlternative { .. } => {
                bump(&self.bus_calls);
                bump(&self.kept);
            }
            BusHookDecision::BusPromoted { .. } => {
                bump(&self.bus_calls);
                bump(&self.promoted);
            }
            BusHookDecision::Error { is_bus, .. } => {
                if is_bus {
                    bump(&self.bus_calls);
                }
                bump(&self.errors);
            }
        }
    }

    /// Records one live-bus `ScanStop` de-clump evaluation (§36.4).
    pub fn record_declump(&self, o: BusDeclumpOutcome) {
        let bump = |c: &AtomicU64| {
            c.fetch_add(1, Ordering::Relaxed);
        };
        bump(&self.calls);
        bump(&self.bus_calls);
        match o {
            BusDeclumpOutcome::Kept => bump(&self.kept),
            BusDeclumpOutcome::Promoted => bump(&self.promoted),
            BusDeclumpOutcome::PinnedReject => {}
            BusDeclumpOutcome::Error => bump(&self.errors),
        }
    }

    /// Records one overflowing bus departure (Phase 3b load feedback).
    pub fn record_overflow_departure(&self) {
        self.overflow_departures.fetch_add(1, Ordering::Relaxed);
    }

    /// Current counter values (each counter read independently).
    #[must_use]
    pub fn snapshot(&self) -> BusHookStatsSnapshot {
        let l = |c: &AtomicU64| c.load(Ordering::Relaxed);
        BusHookStatsSnapshot {
            calls: l(&self.calls),
            bus_calls: l(&self.bus_calls),
            promoted: l(&self.promoted),
            kept: l(&self.kept),
            non_bus_skipped: l(&self.non_bus_skipped),
            overflow_departures: l(&self.overflow_departures),
            gated: l(&self.gated),
            bypassed: l(&self.bypassed),
            errors: l(&self.errors),
        }
    }
}

/// `Sc13BusStatus` output, version 1 (`#[repr(C)]`, 96 bytes, zero implicit
/// padding; Python `struct.Struct("<6I9Q")`): Phase 3a bus de-clumping hook
/// settings and counters.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Sc13BusStatus {
    /// `size_of::<Sc13BusStatus>()` (96).
    pub size: u32,
    /// Struct version (`1`).
    pub version: u32,
    /// `1` while the hook decision is armed.
    pub enabled: u32,
    /// Patched `E8` call sites (`0..=1`, `0x733df0`).
    pub sites_patched: u32,
    /// `1` if load-aware dispatch is configured.
    pub load_aware: u32,
    /// Panics caught in the hook body (`BUS_GATE.panics()`).
    pub panics: u32,
    /// [`BusHookStatsSnapshot::calls`].
    pub calls: u64,
    /// [`BusHookStatsSnapshot::bus_calls`].
    pub bus_calls: u64,
    /// [`BusHookStatsSnapshot::promoted`].
    pub promoted: u64,
    /// [`BusHookStatsSnapshot::kept`].
    pub kept: u64,
    /// [`BusHookStatsSnapshot::non_bus_skipped`].
    pub non_bus_skipped: u64,
    /// [`BusHookStatsSnapshot::overflow_departures`].
    pub overflow_departures: u64,
    /// [`BusHookStatsSnapshot::gated`].
    pub gated: u64,
    /// [`BusHookStatsSnapshot::bypassed`].
    pub bypassed: u64,
    /// [`BusHookStatsSnapshot::errors`].
    pub errors: u64,
}

/// Alias matching `*StatusV1` naming conventions (`HystStatusV1`, `LaneOptStatusV1`).
pub type BusStatusV1 = Sc13BusStatus;

const _: () = assert!(size_of::<Sc13BusStatus>() == 96);
const _: () = assert!(offset_of!(Sc13BusStatus, size) == 0);
const _: () = assert!(offset_of!(Sc13BusStatus, version) == 4);
const _: () = assert!(offset_of!(Sc13BusStatus, enabled) == 8);
const _: () = assert!(offset_of!(Sc13BusStatus, sites_patched) == 12);
const _: () = assert!(offset_of!(Sc13BusStatus, load_aware) == 16);
const _: () = assert!(offset_of!(Sc13BusStatus, panics) == 20);
const _: () = assert!(offset_of!(Sc13BusStatus, calls) == 24);
const _: () = assert!(offset_of!(Sc13BusStatus, bus_calls) == 32);
const _: () = assert!(offset_of!(Sc13BusStatus, promoted) == 40);
const _: () = assert!(offset_of!(Sc13BusStatus, kept) == 48);
const _: () = assert!(offset_of!(Sc13BusStatus, non_bus_skipped) == 56);
const _: () = assert!(offset_of!(Sc13BusStatus, overflow_departures) == 64);
const _: () = assert!(offset_of!(Sc13BusStatus, gated) == 72);
const _: () = assert!(offset_of!(Sc13BusStatus, bypassed) == 80);
const _: () = assert!(offset_of!(Sc13BusStatus, errors) == 88);

impl Sc13BusStatus {
    /// Lock-free snapshot of `shared`.
    #[must_use]
    pub fn capture(shared: &BusShared, sites_patched: u32, panics: u32) -> Self {
        let s = shared.stats.snapshot();
        Self {
            size: size_of::<Self>() as u32,
            version: 1,
            enabled: u32::from(shared.is_enabled()),
            sites_patched,
            load_aware: u32::from(shared.is_load_aware()),
            panics,
            calls: s.calls,
            bus_calls: s.bus_calls,
            promoted: s.promoted,
            kept: s.kept,
            non_bus_skipped: s.non_bus_skipped,
            overflow_departures: s.overflow_departures,
            gated: s.gated,
            bypassed: s.bypassed,
            errors: s.errors,
        }
    }
}

/// Fixed-size 4-way set-associative map from simulator `(trans_idx, trans_gen)`
/// to dense [`VehicleHandle`] slots `0..512`.
///
/// Global transaction indices in SimCity 2013 reach 10k–65k+ because cars,
/// pedestrians, utilities, and buses share one transaction pool. Folding live
/// buses into `0..512` keeps [`ServiceDispatcher`] strictly within its
/// pre-allocated vehicle table so the hot path never allocates.
const BUS_TABLE_BUCKETS: usize = 128;
const BUS_TABLE_WAYS: usize = 4;
const BUS_TABLE_SLOTS: u32 = (BUS_TABLE_BUCKETS * BUS_TABLE_WAYS) as u32;

#[derive(Clone, Copy, Debug)]
struct BusSlot {
    /// `u32::MAX` = empty slot.
    trans_idx: u32,
    trans_gen: u32,
    local_gen: u32,
    last_seen: u32,
}

impl Default for BusSlot {
    fn default() -> Self {
        Self {
            trans_idx: u32::MAX,
            trans_gen: 0,
            local_gen: 0,
            last_seen: 0,
        }
    }
}

#[derive(Debug)]
struct BusVehicleTable {
    slots: [BusSlot; BUS_TABLE_SLOTS as usize],
    clock: u32,
}

impl BusVehicleTable {
    fn new() -> Self {
        Self {
            slots: [BusSlot::default(); BUS_TABLE_SLOTS as usize],
            clock: 0,
        }
    }

    fn clear(&mut self) {
        self.slots.fill(BusSlot::default());
        self.clock = 0;
    }

    fn resolve_handle(&mut self, trans_idx: u32, trans_gen: u32) -> VehicleHandle {
        self.clock = self.clock.wrapping_add(1);
        let now = self.clock;
        let bucket = ((trans_idx.wrapping_mul(0x9E37_79B1)) >> 25) as usize;
        let base = bucket * BUS_TABLE_WAYS;
        let mut victim = base;
        let mut oldest_age = 0u32;
        let mut empty = None;
        for w in 0..BUS_TABLE_WAYS {
            let idx = base + w;
            let s = &mut self.slots[idx];
            if s.trans_idx == trans_idx && s.trans_gen == trans_gen {
                s.last_seen = now;
                return VehicleHandle {
                    slot: idx as u32,
                    generation: s.local_gen,
                };
            }
            if s.trans_idx == u32::MAX && empty.is_none() {
                empty = Some(idx);
            } else {
                let age = now.wrapping_sub(s.last_seen);
                if age >= oldest_age {
                    oldest_age = age;
                    victim = idx;
                }
            }
        }
        let idx = empty.unwrap_or(victim);
        let s = &mut self.slots[idx];
        s.trans_idx = trans_idx;
        s.trans_gen = trans_gen;
        s.local_gen = s.local_gen.wrapping_add(1).max(1);
        s.last_seen = now;
        VehicleHandle {
            slot: idx as u32,
            generation: s.local_gen,
        }
    }
}

#[derive(Debug)]
struct BusRuntimeState {
    ctrl: BusDispatchController,
    table: BusVehicleTable,
    last_sim: u32,
}

impl BusRuntimeState {
    fn new(mut cfg: BusDispatchConfig) -> Self {
        // Ensure ServiceDispatcher pre-allocates every possible BusVehicleTable slot.
        cfg.prealloc_vehicles = cfg.prealloc_vehicles.max(BUS_TABLE_SLOTS);
        Self {
            ctrl: BusDispatchController::new(cfg),
            table: BusVehicleTable::new(),
            last_sim: 0,
        }
    }

    fn sync_sim(&mut self, sim: u32) {
        if self.last_sim == 0 {
            self.last_sim = sim;
        } else if self.last_sim != sim {
            self.ctrl.reset();
            self.table.clear();
            self.last_sim = sim;
        }
    }
}

/// Process-wide state shared by the `0x733df0` bus de-clumping hook: atomic
/// enable/config flags, write-once verified target, pre-allocated controller,
/// and lock-free counters. `const`-constructible.
#[derive(Debug)]
pub struct BusShared {
    enabled: AtomicBool,
    load_aware: AtomicBool,
    target: OnceLock<BusTarget>,
    controller: Mutex<Option<Box<BusRuntimeState>>>,
    /// Lock-free counters.
    pub stats: BusHookStats,
}

impl Default for BusShared {
    fn default() -> Self {
        Self::new()
    }
}

impl BusShared {
    /// Disabled, no target, no controller allocated.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            enabled: AtomicBool::new(false),
            load_aware: AtomicBool::new(false),
            target: OnceLock::new(),
            controller: Mutex::new(None),
            stats: BusHookStats::new(),
        }
    }

    /// Publishes the verified target (first call wins; one game build per
    /// process) and pre-allocates the bus controller + vehicle table. Does
    /// **not** enable: call [`Self::set_enabled`] after `0x733df0` is patched.
    /// Returns `false` if a different target was already published.
    pub fn configure(&self, target: BusTarget, cfg: BusDispatchConfig) -> bool {
        if *self.target.get_or_init(|| target) != target {
            return false;
        }
        self.load_aware.store(cfg.load_aware, Ordering::Release);
        let state = Box::new(BusRuntimeState::new(cfg));
        *self
            .controller
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = Some(state);
        true
    }

    /// Arms / disarms the hook decision (vanilla `DispatchToWaypoint` always runs).
    pub fn set_enabled(&self, on: bool) {
        self.enabled
            .store(on && self.target.get().is_some(), Ordering::Release);
    }

    /// Disarms and releases the controller state (called on `SdDrain`).
    pub fn clear_state(&self) {
        self.enabled.store(false, Ordering::Release);
        *self
            .controller
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = None;
    }

    /// `true` while armed.
    #[must_use]
    pub fn is_enabled(&self) -> bool {
        self.enabled.load(Ordering::Acquire)
    }

    /// `true` if configured in load-aware mode.
    #[must_use]
    pub fn is_load_aware(&self) -> bool {
        self.load_aware.load(Ordering::Acquire)
    }

    /// The verified target, once configured.
    #[must_use]
    pub fn target(&self) -> Option<&BusTarget> {
        self.target.get()
    }
}

/// EASTL `std::deque` iterator (`{cur, first, last, node}`, 16 bytes on x86).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct EngineDequeIter {
    cur: u32,
    first: u32,
    last: u32,
    node: u32,
}

// SAFETY: plain u32 repr(C) struct without padding.
unsafe impl Pod for EngineDequeIter {}

const _: () = assert!(size_of::<EngineDequeIter>() == 16);

fn rd_u32(mem: &(impl EngineMemory + ?Sized), addr: u32) -> Result<u32, BusHookError> {
    mem.read_pod::<u32>(addr)
        .ok_or(BusHookError::Unreadable(addr))
}

/// Resolves `(trans_gen, transport_entry_mid)` for `trans_idx` via the verified
/// §14 chain `sim -> [sim+0x165c]/[sim+0x166c]` and `[sim+0x10]+0x284..+0x294`.
fn read_transaction_mid(
    mem: &(impl EngineMemory + ?Sized),
    l: &BusLayout,
    sim: u32,
    trans_idx: u32,
) -> Result<Result<(u32, u32), BusGateSkip>, BusHookError> {
    let sim_vt = rd_u32(mem, sim)?;
    if sim_vt != l.sim_vtable {
        return Err(BusHookError::ForeignSim(sim_vt));
    }
    // Bounds-check `trans_idx` against the generation vector (`sim + 0x165c`).
    let gen_vec_addr = sim.wrapping_add(l.sim_trans_gen_vec_offset);
    let gen_begin = rd_u32(mem, gen_vec_addr)?;
    let gen_end = rd_u32(mem, gen_vec_addr.wrapping_add(4))?;
    if gen_begin == 0 || gen_end < gen_begin || !(gen_end - gen_begin).is_multiple_of(4) {
        return Err(BusHookError::BadTransaction(trans_idx));
    }
    let ntrans = (gen_end - gen_begin) / 4;
    if trans_idx >= ntrans {
        return Err(BusHookError::BadTransaction(trans_idx));
    }
    let gen_addr = trans_idx
        .checked_mul(4)
        .and_then(|o| gen_begin.checked_add(o))
        .ok_or(BusHookError::BadTransaction(trans_idx))?;
    let trans_gen = rd_u32(mem, gen_addr)?;
    // Bit 0 set = free transaction slot (§14).
    if trans_gen & 1 != 0 {
        return Ok(Err(BusGateSkip::InactiveSlot));
    }

    // Read `TransportEntry` index at `[sim+0x166c] + trans_idx * 0xc8 + 0x00`.
    let trans_base = rd_u32(mem, sim.wrapping_add(l.sim_trans_base_offset))?;
    if trans_base == 0 {
        return Err(BusHookError::BadTransaction(trans_idx));
    }
    let trans_addr = trans_idx
        .checked_mul(l.trans_stride)
        .and_then(|o| trans_base.checked_add(o))
        .ok_or(BusHookError::BadTransaction(trans_idx))?;
    let entry_idx = rd_u32(mem, trans_addr.wrapping_add(l.trans_entry_idx_offset))?;

    // Resolve `entry_idx` in the EASTL `std::deque` at `[sim+0x10]+0x284..+0x294`.
    let entries = TransportEntries::open(mem, l, sim, entry_idx)?;
    let mid = entries.mid_at(mem, l, entry_idx)?;
    Ok(Ok((trans_gen, mid)))
}

/// Validated view of the `cEcoTransportEntry` deque at
/// `[sim+0x10]+0x284..+0x294` (EASTL, `0xd4`-byte entries, 4 per block).
#[derive(Clone, Copy, Debug)]
struct TransportEntries {
    node: u32,
    begin_off: u32,
    total: u32,
}

impl TransportEntries {
    /// Validates the content DB and the deque iterators; `err_idx` labels
    /// the errors.
    fn open(
        mem: &(impl EngineMemory + ?Sized),
        l: &BusLayout,
        sim: u32,
        err_idx: u32,
    ) -> Result<Self, BusHookError> {
        let content = rd_u32(mem, sim.wrapping_add(l.sim_content_offset))?;
        if content == 0 {
            return Err(BusHookError::BadTransportEntry(err_idx));
        }
        let content_vt = rd_u32(mem, content)?;
        if content_vt != l.content_vtable {
            return Err(BusHookError::ForeignContent(content_vt));
        }
        let stride = l.transport_entry_stride;
        let block_len = l.transport_entry_block_len;
        let block_bytes = stride
            .checked_mul(block_len)
            .filter(|&b| b > 0)
            .ok_or(BusHookError::BadTransportEntry(err_idx))?;
        let begin: EngineDequeIter = mem
            .read_pod(content.wrapping_add(l.transport_entries_begin_offset))
            .ok_or(BusHookError::Unreadable(
                content.wrapping_add(l.transport_entries_begin_offset),
            ))?;
        let end: EngineDequeIter = mem
            .read_pod(content.wrapping_add(l.transport_entries_end_offset))
            .ok_or(BusHookError::Unreadable(
                content.wrapping_add(l.transport_entries_end_offset),
            ))?;
        let iter_valid = |it: EngineDequeIter| -> Option<u32> {
            if it.first == 0
                || it.cur < it.first
                || it.cur > it.last
                || it.last != it.first.wrapping_add(block_bytes)
                || !(it.cur - it.first).is_multiple_of(stride)
                || it.node == 0
                || !it.node.is_multiple_of(4)
            {
                return None;
            }
            Some((it.cur - it.first) / stride)
        };
        let begin_off = iter_valid(begin).ok_or(BusHookError::BadTransportEntry(err_idx))?;
        let end_off = iter_valid(end).ok_or(BusHookError::BadTransportEntry(err_idx))?;
        if end.node < begin.node || !(end.node - begin.node).is_multiple_of(4) {
            return Err(BusHookError::BadTransportEntry(err_idx));
        }
        let node_diff = (end.node - begin.node) / 4;
        let total = node_diff
            .checked_mul(block_len)
            .and_then(|n| n.checked_add(end_off))
            .and_then(|n| n.checked_sub(begin_off))
            .ok_or(BusHookError::BadTransportEntry(err_idx))?;
        if total > 65_536 {
            return Err(BusHookError::BadTransportEntry(err_idx));
        }
        Ok(Self {
            node: begin.node,
            begin_off,
            total,
        })
    }

    /// `cEcoTransportEntry::mID` of entry `idx` (bounds-checked).
    fn mid_at(
        &self,
        mem: &(impl EngineMemory + ?Sized),
        l: &BusLayout,
        idx: u32,
    ) -> Result<u32, BusHookError> {
        if idx >= self.total {
            return Err(BusHookError::BadTransportEntry(idx));
        }
        let block_len = l.transport_entry_block_len;
        let j = self
            .begin_off
            .checked_add(idx)
            .ok_or(BusHookError::BadTransportEntry(idx))?;
        let block_ptr_addr = (j / block_len)
            .checked_mul(4)
            .and_then(|o| self.node.checked_add(o))
            .ok_or(BusHookError::BadTransportEntry(idx))?;
        let block_ptr = rd_u32(mem, block_ptr_addr)?;
        if block_ptr == 0 {
            return Err(BusHookError::BadTransportEntry(idx));
        }
        let mid_addr = (j % block_len)
            .checked_mul(l.transport_entry_stride)
            .and_then(|o| block_ptr.checked_add(o))
            .and_then(|e| e.checked_add(l.transport_entry_mid_offset))
            .ok_or(BusHookError::BadTransportEntry(idx))?;
        rd_u32(mem, mid_addr)
    }
}

/// Sentinel for a city-bus `TransportEntry` index that is not defined.
pub const BUS_ENTRY_NONE: u32 = u32::MAX;

/// Resolves the city's `TransportEntry` indices of the **city** buses
/// `[bust1, bust2]` (§36.4 `[V]`: `158` / `159` on Riverbend) by walking
/// the verified `cEcoTransportEntry` deque (`[sim+0x10]+0x284`, `mID` at
/// `+0x08`). School buses and coaches are never returned. Cold path (once
/// per city load), zero-alloc, zero hard-coded indices. A missing tier is
/// [`BUS_ENTRY_NONE`]; `None` if the deque is unreadable or neither tier
/// exists.
pub fn resolve_city_bus_entries(
    mem: &(impl EngineMemory + ?Sized),
    l: &BusLayout,
    sim: u32,
) -> Option<[u32; 2]> {
    if rd_u32(mem, sim).ok()? != l.sim_vtable {
        return None;
    }
    let entries = TransportEntries::open(mem, l, sim, 0).ok()?;
    let mut out = [BUS_ENTRY_NONE; 2];
    for idx in 0..entries.total {
        let mid = entries.mid_at(mem, l, idx).ok()?;
        let slot = match mid {
            MID_BUS_T1 => 0,
            MID_BUS_T2 => 1,
            _ => continue,
        };
        if out[slot] == BUS_ENTRY_NONE {
            out[slot] = idx;
        }
        if !out.contains(&BUS_ENTRY_NONE) {
            break;
        }
    }
    (out != [BUS_ENTRY_NONE; 2]).then_some(out)
}

/// Pre-`DispatchToWaypoint` (`0x733df0`) hook body (portable, zero-alloc on
/// steady state): validates the vehicle/simulator/transaction chain, passes
/// non-buses straight through, and for managed buses promotes the best
/// unreserved, non-recent stop into `agent+0xcc[0]` in-place.
pub fn before_dispatch_to_waypoint<M: EngineMemory>(
    shared: &BusShared,
    tripped: bool,
    mem: &mut M,
    call: &BusDispatchCall,
) -> BusHookDecision {
    let decision = match shared.target() {
        Some(target) if !tripped && shared.is_enabled() => {
            evaluate_bus_dispatch(shared, target, mem, call)
        }
        _ => BusHookDecision::Bypassed,
    };
    shared.stats.record(&decision);
    decision
}

/// Post-`DispatchToWaypoint` feedback: if vanilla `DispatchToWaypoint` returned
/// `false` (`al == 0`, destination full — engine will retry next substep),
/// release the hold acquired in [`before_dispatch_to_waypoint`] so the failed
/// redirect neither blocks other buses nor enters the recent ring on retry.
pub fn after_dispatch_to_waypoint(
    shared: &BusShared,
    decision: &BusHookDecision,
    dispatched_ok: bool,
) {
    if dispatched_ok {
        return;
    }
    let (vehicle, stop) = match *decision {
        BusHookDecision::BusKept { stop, vehicle }
        | BusHookDecision::BusPromoted { stop, vehicle, .. } => (vehicle, stop),
        _ => return,
    };
    if let Ok(mut guard) = shared.controller.try_lock()
        && let Some(state) = guard.as_mut()
    {
        state.ctrl.on_stop_reached(vehicle, stop);
    }
}

fn evaluate_bus_dispatch<M: EngineMemory>(
    shared: &BusShared,
    t: &BusTarget,
    mem: &mut M,
    c: &BusDispatchCall,
) -> BusHookDecision {
    let l = &t.layout;
    // 1. Validate `cTransportVehicle` vtable and cartraffic handler.
    let vt = match rd_u32(mem, c.veh) {
        Ok(v) => v,
        Err(error) => {
            return BusHookDecision::Error {
                error,
                is_bus: false,
            };
        }
    };
    if vt != t.vehicle_vtable {
        return BusHookDecision::Error {
            error: BusHookError::ForeignVehicle(vt),
            is_bus: false,
        };
    }
    let handler = match rd_u32(mem, c.veh.wrapping_add(l.vehicle_handler_offset)) {
        Ok(h) => h,
        Err(error) => {
            return BusHookDecision::Error {
                error,
                is_bus: false,
            };
        }
    };
    if handler != t.car_handler {
        return BusHookDecision::Gated {
            skip: BusGateSkip::NotCars,
            is_bus: false,
        };
    }
    let Ok(trans_idx) = u32::try_from(c.trans_idx) else {
        return BusHookDecision::Gated {
            skip: BusGateSkip::NegativeTransIdx,
            is_bus: false,
        };
    };
    let sim = match rd_u32(mem, c.veh.wrapping_add(l.vehicle_sim_offset)) {
        Ok(s) if s != 0 => s,
        Ok(_) => {
            return BusHookDecision::Error {
                error: BusHookError::ForeignSim(0),
                is_bus: false,
            };
        }
        Err(error) => {
            return BusHookDecision::Error {
                error,
                is_bus: false,
            };
        }
    };

    // 2. Resolve `transIdx -> cEcoTransportEntry::mID`.
    let (trans_gen, mid) = match read_transaction_mid(mem, l, sim, trans_idx) {
        Ok(Ok(pair)) => pair,
        Ok(Err(skip)) => {
            return BusHookDecision::Gated {
                skip,
                is_bus: false,
            };
        }
        Err(error) => {
            return BusHookDecision::Error {
                error,
                is_bus: false,
            };
        }
    };
    if !is_bus_transport_mid(mid) {
        return BusHookDecision::NonBus { mid };
    }

    // 3. Managed bus: lock controller (never block), mark previous stop served,
    //    and promote best unreserved/non-recent stop to `agent+0xcc[0]` in-place.
    let Ok(mut guard) = shared.controller.try_lock() else {
        return BusHookDecision::Error {
            error: BusHookError::ControllerUnavailable,
            is_bus: true,
        };
    };
    let Some(state) = guard.as_mut() else {
        return BusHookDecision::Error {
            error: BusHookError::ControllerUnavailable,
            is_bus: true,
        };
    };
    state.sync_sim(sim);
    let vehicle = state.table.resolve_handle(trans_idx, trans_gen);
    if let Some(prev_stop) = state.ctrl.target_of(vehicle) {
        state.ctrl.on_stop_served(vehicle, prev_stop);
    }
    match state.ctrl.prepare_dispatch(mem, l, c.agent, vehicle) {
        DispatchDecision::Passthrough => BusHookDecision::Gated {
            skip: BusGateSkip::EmptyQueue,
            is_bus: true,
        },
        DispatchDecision::KeptHead { stop } => BusHookDecision::BusKept { stop, vehicle },
        DispatchDecision::Promoted { from_index, stop } => BusHookDecision::BusPromoted {
            from_index,
            stop,
            vehicle,
        },
        DispatchDecision::NoAlternative => BusHookDecision::BusNoAlternative { vehicle },
        DispatchDecision::InvalidMemory => BusHookDecision::Error {
            error: BusHookError::InvalidQueue,
            is_bus: true,
        },
    }
}

/// Live `__thiscall` glue for the `0x733df0` call site (32-bit Windows only).
#[cfg(all(target_os = "windows", target_arch = "x86"))]
pub mod live {
    use core::ffi::c_void;

    use super::{
        BusDispatchCall, BusHookDecision, BusShared, after_dispatch_to_waypoint,
        before_dispatch_to_waypoint,
    };
    use crate::hooks::{FpEnvGuard, HookGate, HookId};
    use crate::memory::live::with_tick_memory;
    use crate::runtime::{KILL, REGISTRY};

    /// Process-wide bus de-clumping state used by [`dispatch_to_waypoint_stub`].
    pub static BUS: BusShared = BusShared::new();
    /// Separate hook gate: `Sc13RuntimeStatus.hook_calls` keeps counting only
    /// vehicle tick hooks, and `SdDrain` waits on all gates.
    pub static BUS_GATE: HookGate = HookGate::new();

    /// `DispatchToWaypoint` (`0x722130`, §14 / §29.2):
    /// `bool __thiscall(cTransportVehicle* this, cVehicleAgent* agent, rec92* rec, int transIdx)`,
    /// `ret 0x0c` (12 bytes of stack arguments; `bool` returned in `al`).
    pub type DispatchToWaypointFn =
        unsafe extern "thiscall" fn(veh: *mut c_void, agent: u32, rec: u32, trans_idx: i32) -> u8;

    /// Replacement target of the `0x733df0` (`bus stop -> next stop`) `E8`
    /// call site.
    ///
    /// Runs the zero-alloc de-clumping pre-hook behind [`BUS_GATE`] (panic
    /// barrier) and [`FpEnvGuard`], then **always** forwards to vanilla
    /// `DispatchToWaypoint` (`0x722130`) and returns its `al` (`u8`) result
    /// verbatim.
    ///
    /// # Safety
    /// Only called by the game through the patched `0x733df0` call site, with
    /// `DispatchToWaypoint`'s exact arguments.
    pub unsafe extern "thiscall" fn dispatch_to_waypoint_stub(
        veh: *mut c_void,
        agent: u32,
        rec: u32,
        trans_idx: i32,
    ) -> u8 {
        let mut decision = BusHookDecision::Bypassed;
        BUS_GATE.dispatch(&KILL, |tripped| {
            if tripped || !BUS.is_enabled() {
                BUS.stats.record(&BusHookDecision::Bypassed);
                return;
            }
            let _fp = FpEnvGuard::enter();
            let call = BusDispatchCall {
                veh: veh as usize as u32,
                agent,
                rec,
                trans_idx,
            };
            decision = with_tick_memory(|m| {
                let mut mem = m;
                before_dispatch_to_waypoint(&BUS, tripped, &mut mem, &call)
            });
        });
        let orig = REGISTRY
            .original(HookId::BusStopDispatch)
            .or_else(|| BUS.target().map(|t| t.layout.dispatch_to_waypoint_va));
        let ret = match orig {
            // SAFETY: profile-verified original (`DispatchToWaypoint`, exact
            // `bool __thiscall(..., ret 0x0c)` ABI); stays valid for the
            // process lifetime.
            Some(f) => unsafe {
                let f = core::mem::transmute::<usize, DispatchToWaypointFn>(f as usize);
                f(veh, agent, rec, trans_idx)
            },
            None => 0,
        };
        if ret == 0
            && matches!(
                decision,
                BusHookDecision::BusKept { .. } | BusHookDecision::BusPromoted { .. }
            )
        {
            BUS_GATE.dispatch(&KILL, |tripped| {
                if !tripped {
                    let _fp = FpEnvGuard::enter();
                    after_dispatch_to_waypoint(&BUS, &decision, false);
                }
            });
        }
        ret
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::SparseMemory;

    fn make_agent_queue(mem: &mut SparseMemory, agent: u32, items: &[WaypointQueueItem]) {
        let layout = BusLayout::EA_10_3_6_0;
        let q_base = agent + 0x400;
        let bytes = core::mem::size_of_val(items);
        mem.map_zeroed(agent, 0x200);
        mem.map_zeroed(q_base, bytes.max(16));
        mem.poke_slice(q_base, items);
        let vec = EngineVec {
            first: q_base,
            last: q_base + bytes as u32,
            end: q_base + bytes as u32,
        };
        mem.poke(agent + layout.agent_queue_offset, vec);
    }

    fn read_queue(mem: &SparseMemory, agent: u32, len: usize) -> Vec<WaypointQueueItem> {
        let mut out = vec![WaypointQueueItem::default(); len];
        assert!(mem.read_slice(agent + 0x400, &mut out));
        out
    }

    #[test]
    fn bunched_buses_split_to_distinct_stops_and_avoid_ping_pong() {
        let layout = BusLayout::EA_10_3_6_0;
        let mut ctrl = BusDispatchController::new(BusDispatchConfig::default());
        let mut mem = SparseMemory::new();

        let stops = [
            WaypointQueueItem {
                waypoint_id: 10,
                half_edge: 20,
                flags: 1,
            },
            WaypointQueueItem {
                waypoint_id: 11,
                half_edge: 22,
                flags: 1,
            },
            WaypointQueueItem {
                waypoint_id: 12,
                half_edge: 24,
                flags: 1,
            },
        ];
        make_agent_queue(&mut mem, 0x1000_0000, &stops);
        make_agent_queue(&mut mem, 0x1000_1000, &stops);

        let bus1 = VehicleHandle {
            slot: 1,
            generation: 1,
        };
        let bus2 = VehicleHandle {
            slot: 2,
            generation: 1,
        };

        // Bus 1 takes stop 10 (queue head).
        assert_eq!(
            ctrl.prepare_dispatch(&mut mem, &layout, 0x1000_0000, bus1),
            DispatchDecision::KeptHead { stop: 10 }
        );
        // Bus 2 sees stop 10 is already reserved by Bus 1 -> promotes stop 11 to slot 0!
        assert_eq!(
            ctrl.prepare_dispatch(&mut mem, &layout, 0x1000_1000, bus2),
            DispatchDecision::Promoted {
                from_index: 1,
                stop: 11,
            }
        );
        let q2 = read_queue(&mem, 0x1000_1000, 3);
        assert_eq!(q2[0].waypoint_id, 11);
        assert_eq!(q2[1].waypoint_id, 10);

        // Bus 1 arrives at stop 10 -> stop 10 enters its recent ring; next dispatch
        // skips stop 10 (recent) and stop 11 (reserved by Bus 2) -> promotes stop 12!
        ctrl.on_stop_served(bus1, 10);
        assert_eq!(
            ctrl.prepare_dispatch(&mut mem, &layout, 0x1000_0000, bus1),
            DispatchDecision::Promoted {
                from_index: 2,
                stop: 12,
            }
        );
        assert_eq!(ctrl.promotions, 2);
        assert!(is_bus_transport_mid(MID_BUS_T1));
        assert!(is_bus_transport_mid(MID_BUS_T2));
        assert!(!is_bus_transport_mid(0x1234_5678));
    }

    #[test]
    fn bus_dispatch_fails_closed_on_bad_memory_or_disabled() {
        let layout = BusLayout::EA_10_3_6_0;
        let mut mem = SparseMemory::new();
        let bus = VehicleHandle {
            slot: 7,
            generation: 1,
        };

        let mut disabled = BusDispatchController::new(BusDispatchConfig {
            enabled: false,
            ..BusDispatchConfig::default()
        });
        assert_eq!(
            disabled.prepare_dispatch(&mut mem, &layout, 0x1000_0000, bus),
            DispatchDecision::Passthrough
        );

        let mut ctrl = BusDispatchController::new(BusDispatchConfig::default());
        // Null or misaligned agent address -> passthrough.
        assert_eq!(
            ctrl.prepare_dispatch(&mut mem, &layout, 0, bus),
            DispatchDecision::Passthrough
        );
        assert_eq!(
            ctrl.prepare_dispatch(&mut mem, &layout, 0x1000_0003, bus),
            DispatchDecision::Passthrough
        );
        // Unmapped memory -> InvalidMemory.
        assert_eq!(
            ctrl.prepare_dispatch(&mut mem, &layout, 0x2000_0000, bus),
            DispatchDecision::InvalidMemory
        );
        // Read-only queue backing fails closed without partial swap.
        let stops = [
            WaypointQueueItem {
                waypoint_id: 1,
                half_edge: 2,
                flags: 1,
            },
            WaypointQueueItem {
                waypoint_id: 2,
                half_edge: 4,
                flags: 1,
            },
        ];
        // Map agent header writable, queue backing strictly read-only.
        let ro_agent = 0x1000_2000u32;
        let ro_queue = 0x1000_2400u32;
        mem.map_zeroed(ro_agent, 0x200);
        let mut ro_bytes = Vec::with_capacity(24);
        for s in &stops {
            ro_bytes.extend_from_slice(&s.waypoint_id.to_le_bytes());
            ro_bytes.extend_from_slice(&s.half_edge.to_le_bytes());
            ro_bytes.extend_from_slice(&s.flags.to_le_bytes());
        }
        mem.map_readonly(ro_queue, ro_bytes);
        mem.poke(
            ro_agent + layout.agent_queue_offset,
            EngineVec {
                first: ro_queue,
                last: ro_queue + 24,
                end: ro_queue + 24,
            },
        );
        // Reserve stop 1 with another bus so bus 7 wants to promote stop 2.
        let other = VehicleHandle {
            slot: 8,
            generation: 1,
        };
        assert_eq!(
            ctrl.prepare_dispatch(&mut mem, &layout, ro_agent, other),
            DispatchDecision::KeptHead { stop: 1 }
        );
        assert_eq!(
            ctrl.prepare_dispatch(&mut mem, &layout, ro_agent, bus),
            DispatchDecision::InvalidMemory
        );
        assert_eq!(ctrl.promotions, 0);
    }

    fn item(id: u32) -> WaypointQueueItem {
        WaypointQueueItem {
            waypoint_id: id,
            half_edge: (id * 2) as i32,
            flags: 1,
        }
    }

    /// Re-pushes `items` into an already mapped agent queue.
    fn rewrite_queue(mem: &mut SparseMemory, agent: u32, items: &[WaypointQueueItem]) {
        let q_base = agent + 0x400;
        mem.poke_slice(q_base, items);
        let bytes = core::mem::size_of_val(items) as u32;
        let vec = EngineVec {
            first: q_base,
            last: q_base + bytes,
            end: q_base + bytes,
        };
        mem.poke(agent + BusLayout::EA_10_3_6_0.agent_queue_offset, vec);
    }

    fn bus(slot: u32) -> VehicleHandle {
        VehicleHandle {
            slot,
            generation: 1,
        }
    }

    #[test]
    fn overflowing_hub_takes_a_second_bus_and_drain_restores_exclusivity() {
        let layout = BusLayout::EA_10_3_6_0;
        let mut ctrl = BusDispatchController::new(BusDispatchConfig::default());
        let mut mem = SparseMemory::new();
        let q = [item(10), item(11), item(12)];
        for a in [0x1000_0000, 0x1000_1000, 0x1000_2000] {
            make_agent_queue(&mut mem, a, &q);
        }
        // Bus 1 heads to hub 10, gets there and leaves it full with 40 riders
        // still queued: the hub overflows.
        assert_eq!(
            ctrl.prepare_dispatch(&mut mem, &layout, 0x1000_0000, bus(1)),
            DispatchDecision::KeptHead { stop: 10 }
        );
        ctrl.on_stop_reached(bus(1), 10);
        ctrl.on_bus_departed(bus(1), 10, 80, 80, Some(40));
        assert!(ctrl.is_overflowing(10));
        assert_eq!(ctrl.fleet_pressure_permille(), 1000);
        // Saturated fleet: the promotion window shrinks to `min_lookahead`.
        assert_eq!(ctrl.current_lookahead(), 2);
        // Bus 2 also takes hub 10 (overflow slot), no promotion.
        rewrite_queue(&mut mem, 0x1000_0000, &q);
        assert_eq!(
            ctrl.prepare_dispatch(&mut mem, &layout, 0x1000_1000, bus(2)),
            DispatchDecision::KeptHead { stop: 10 }
        );
        // Bus 1 is not banned from the hub it just left: it goes back too.
        assert_eq!(
            ctrl.prepare_dispatch(&mut mem, &layout, 0x1000_0000, bus(1)),
            DispatchDecision::KeptHead { stop: 10 }
        );
        assert_eq!(ctrl.stats().overflow_assigned, 1);
        // Cap = 1 + ceil(40 / 80) = 2: bus 3 is promoted to stop 11.
        assert_eq!(
            ctrl.prepare_dispatch(&mut mem, &layout, 0x1000_2000, bus(3)),
            DispatchDecision::Promoted {
                from_index: 1,
                stop: 11,
            }
        );
        // Bus 2 drains the hub: exclusivity and the ring are back.
        ctrl.on_stop_reached(bus(2), 10);
        ctrl.on_bus_departed(bus(2), 10, 30, 80, Some(0));
        assert!(!ctrl.is_overflowing(10));
        rewrite_queue(&mut mem, 0x1000_1000, &q);
        assert_eq!(
            ctrl.prepare_dispatch(&mut mem, &layout, 0x1000_1000, bus(2)),
            DispatchDecision::NoAlternative,
            "10 is exclusive again (bus 1 inbound), 11 is held by bus 3, and a \
             saturated fleet does not deadhead past the 2-entry window"
        );
        assert_eq!(read_queue(&mem, 0x1000_1000, 3), q);
    }

    #[test]
    fn saturated_fleet_does_not_deadhead_past_the_window() {
        let layout = BusLayout::EA_10_3_6_0;
        let mut ctrl = BusDispatchController::new(BusDispatchConfig::default());
        let mut mem = SparseMemory::new();
        let q: Vec<_> = (20..26).map(item).collect();
        make_agent_queue(&mut mem, 0x1000_0000, &q);
        // Saturate the fleet (overflow at an unrelated stop 99).
        ctrl.on_bus_departed(bus(9), 99, 80, 80, None);
        assert_eq!(ctrl.current_lookahead(), 2);
        // Other buses hold the top-2 stops 20 and 21 (not overflowing).
        for (slot, stop) in [(1, 20), (2, 21)] {
            let a = 0x1000_1000 * slot;
            make_agent_queue(&mut mem, a, &[item(stop)]);
            assert_eq!(
                ctrl.prepare_dispatch(&mut mem, &layout, a, bus(slot)),
                DispatchDecision::KeptHead { stop }
            );
        }
        // No far promotion: vanilla's head is left as is.
        assert_eq!(
            ctrl.prepare_dispatch(&mut mem, &layout, 0x1000_0000, bus(3)),
            DispatchDecision::NoAlternative
        );
        assert_eq!(read_queue(&mem, 0x1000_0000, 6), q);
        // The same queue under the non-load-aware config deadheads to 22.
        let mut legacy = BusDispatchController::new(BusDispatchConfig::non_load_aware());
        for (slot, stop) in [(1, 20), (2, 21)] {
            let a = 0x1000_1000 * slot;
            legacy.prepare_dispatch(&mut mem, &layout, a, bus(slot));
            assert_eq!(legacy.stats().assigned, u64::from(slot), "{stop}");
        }
        legacy.on_bus_departed(bus(9), 99, 80, 80, None);
        assert!(
            !legacy.is_overflowing(99),
            "reports ignored when not load-aware"
        );
        assert_eq!(legacy.current_lookahead(), 32);
        assert_eq!(
            legacy.prepare_dispatch(&mut mem, &layout, 0x1000_0000, bus(3)),
            DispatchDecision::Promoted {
                from_index: 2,
                stop: 22,
            }
        );
    }

    #[test]
    fn lookahead_scales_linearly_with_pressure() {
        let cfg = BusDispatchConfig::default();
        assert_eq!(cfg.lookahead_at(0), 32);
        assert_eq!(cfg.lookahead_at(100), 32);
        assert_eq!(cfg.lookahead_at(225), 17);
        assert_eq!(cfg.lookahead_at(350), 2);
        assert_eq!(cfg.lookahead_at(1000), 2);
        assert_eq!(BusDispatchConfig::non_load_aware().lookahead_at(1000), 32);
        let odd = BusDispatchConfig {
            max_queue_len: 4,
            min_lookahead: 9,
            pressure_free_permille: 500,
            pressure_saturated_permille: 100,
            ..cfg
        };
        assert_eq!(odd.lookahead_at(1000), 4, "min clamped to max");
        assert_eq!(odd.lookahead_at(0), 4);
    }

    #[test]
    fn out_of_range_waypoint_reports_use_the_same_stop_ids() {
        let layout = BusLayout::EA_10_3_6_0;
        let cfg = BusDispatchConfig {
            max_stops: 64,
            ..BusDispatchConfig::default()
        };
        let mut ctrl = BusDispatchController::new(cfg);
        let mut mem = SparseMemory::new();
        // Engine waypoint ids beyond `max_stops` are folded (130 % 64 = 2).
        make_agent_queue(&mut mem, 0x1000_0000, &[item(130), item(131)]);
        assert_eq!(
            ctrl.prepare_dispatch(&mut mem, &layout, 0x1000_0000, bus(1)),
            DispatchDecision::KeptHead { stop: 2 }
        );
        ctrl.on_stop_served(bus(1), 130);
        assert_eq!(
            ctrl.prepare_dispatch(&mut mem, &layout, 0x1000_0000, bus(1)),
            DispatchDecision::Promoted {
                from_index: 1,
                stop: 3,
            },
            "the served waypoint lands in the ring under its folded id"
        );
        ctrl.on_bus_departed(bus(2), 131, 80, 80, None);
        assert!(ctrl.is_overflowing(131) && ctrl.is_overflowing(3));
        ctrl.reset();
        assert!(!ctrl.is_overflowing(3));
        assert_eq!(ctrl.fleet_pressure_permille(), 0);
    }

    /// Synthetic simulator + transaction pool + EASTL `cEcoTransportEntry`
    /// deque world matching EA App 10.3.6.0 (§14).
    struct BusWorld {
        mem: SparseMemory,
        layout: BusLayout,
        veh: u32,
        sim: u32,
        content: u32,
        gen_base: u32,
        trans_base: u32,
        car_handler: u32,
        veh_vtable: u32,
    }

    impl BusWorld {
        fn new(n_trans: u32, entry_mids: &[u32], begin_off: u32) -> Self {
            let layout = BusLayout::EA_10_3_6_0;
            let car_handler = 0x54AB_DF8Cu32;
            let veh_vtable = 0x00d2_6b84u32;
            let veh = 0x1100_0000u32;
            let sim = 0x1200_0000u32;
            let content = 0x1300_0000u32;
            let gen_base = 0x1400_0000u32;
            let trans_base = 0x1500_0000u32;
            let deque_map = 0x1600_0000u32;
            let blocks_base = 0x1700_0000u32;

            let mut mem = SparseMemory::new();
            // cTransportVehicle
            mem.map_zeroed(veh, 0x100);
            mem.poke(veh, veh_vtable);
            mem.poke(veh + layout.vehicle_handler_offset, car_handler);
            mem.poke(veh + layout.vehicle_sim_offset, sim);

            // cAgentSimulator
            mem.map_zeroed(sim, 0x1700);
            mem.poke(sim, layout.sim_vtable);
            mem.poke(sim + layout.sim_content_offset, content);
            mem.poke(sim + layout.sim_trans_gen_vec_offset, gen_base);
            mem.poke(
                sim + layout.sim_trans_gen_vec_offset + 4,
                gen_base + n_trans * 4,
            );
            mem.poke(sim + layout.sim_trans_base_offset, trans_base);

            // Generation + transaction arrays (initialize slots as active gen = 2).
            mem.map_zeroed(gen_base, (n_trans * 4) as usize);
            mem.map_zeroed(trans_base, (n_trans * layout.trans_stride) as usize);
            for i in 0..n_trans {
                mem.poke(gen_base + i * 4, 2u32);
            }

            // Content defs + EASTL deque of cEcoTransportEntry (4 per block, 212 B each).
            let stride = layout.transport_entry_stride;
            let blen = layout.transport_entry_block_len;
            let bbytes = stride * blen;
            let total_slots = begin_off + entry_mids.len() as u32;
            let n_blocks = (total_slots / blen) + 1;
            mem.map_zeroed(deque_map, (n_blocks * 4) as usize);
            for b in 0..n_blocks {
                let blk = blocks_base + b * 0x1000;
                mem.map_zeroed(blk, bbytes as usize);
                mem.poke(deque_map + b * 4, blk);
            }
            for (ei, &mid) in entry_mids.iter().enumerate() {
                let j = begin_off + ei as u32;
                let blk = blocks_base + (j / blen) * 0x1000;
                let entry = blk + (j % blen) * stride;
                mem.poke(entry + layout.transport_entry_mid_offset, mid);
            }
            let first_blk = blocks_base;
            let end_blk_idx = total_slots / blen;
            let end_off = total_slots % blen;
            let end_blk = blocks_base + end_blk_idx * 0x1000;

            mem.map_zeroed(content, 0x300);
            mem.poke(content, layout.content_vtable);
            mem.poke(
                content + layout.transport_entries_begin_offset,
                EngineDequeIter {
                    cur: first_blk + begin_off * stride,
                    first: first_blk,
                    last: first_blk + bbytes,
                    node: deque_map,
                },
            );
            mem.poke(
                content + layout.transport_entries_end_offset,
                EngineDequeIter {
                    cur: end_blk + end_off * stride,
                    first: end_blk,
                    last: end_blk + bbytes,
                    node: deque_map + end_blk_idx * 4,
                },
            );

            Self {
                mem,
                layout,
                veh,
                sim,
                content,
                gen_base,
                trans_base,
                car_handler,
                veh_vtable,
            }
        }

        fn target(&self) -> BusTarget {
            BusTarget {
                layout: self.layout,
                car_handler: self.car_handler,
                vehicle_vtable: self.veh_vtable,
            }
        }

        fn set_trans(&mut self, idx: u32, entry_idx: u32, generation: u32) {
            self.mem.poke(self.gen_base + idx * 4, generation);
            self.mem
                .poke(self.trans_base + idx * self.layout.trans_stride, entry_idx);
        }

        fn set_agent(&mut self, agent: u32, stops: &[WaypointQueueItem]) {
            make_agent_queue(&mut self.mem, agent, stops);
        }

        fn dispatch(
            &mut self,
            shared: &BusShared,
            tripped: bool,
            agent: u32,
            trans_idx: i32,
        ) -> BusHookDecision {
            let call = BusDispatchCall {
                veh: self.veh,
                agent,
                rec: 0x1900_0000,
                trans_idx,
            };
            before_dispatch_to_waypoint(shared, tripped, &mut self.mem, &call)
        }
    }

    #[test]
    fn city_bus_entries_resolve_from_the_transport_deque_only_for_bust1_bust2() {
        use crate::testkit::od::{BUS_T1_ENTRY, BUS_T2_ENTRY, CONTENT, OdWorld, SIM};
        let l = BusLayout::EA_10_3_6_0;
        assert!(is_city_bus_mid(MID_BUS_T1) && is_city_bus_mid(MID_BUS_T2));
        for mid in [MID_SCHOOL_BUS_T1, MID_SCHOOL_BUS_T2, MID_COACH_T2, 0] {
            assert!(!is_city_bus_mid(mid), "{mid:#x}");
        }
        let mut w = OdWorld::new();
        assert_eq!(
            resolve_city_bus_entries(&w.mem, &l, SIM),
            Some([BUS_T1_ENTRY, BUS_T2_ENTRY])
        );
        // Foreign simulator / corrupt deque: nothing resolved.
        assert_eq!(resolve_city_bus_entries(&w.mem, &l, SIM + 4), None);
        w.mem
            .poke(CONTENT + l.transport_entries_begin_offset + 4, 0u32);
        assert_eq!(resolve_city_bus_entries(&w.mem, &l, SIM), None);
    }

    #[test]
    fn declump_outcomes_feed_the_unchanged_bus_status_counters() {
        let s = BusShared::new();
        for o in [
            BusDeclumpOutcome::Kept,
            BusDeclumpOutcome::Promoted,
            BusDeclumpOutcome::Promoted,
            BusDeclumpOutcome::PinnedReject,
            BusDeclumpOutcome::Error,
        ] {
            s.stats.record_declump(o);
        }
        let st = Sc13BusStatus::capture(&s, 0, 0);
        assert_eq!(
            (
                st.size,
                st.calls,
                st.bus_calls,
                st.promoted,
                st.kept,
                st.errors,
                st.gated
            ),
            (96, 5, 5, 2, 1, 1, 0)
        );
    }

    #[test]
    fn bus_status_layout_and_capture() {
        assert_eq!(size_of::<Sc13BusStatus>(), 96);
        let shared = BusShared::new();
        let st0 = Sc13BusStatus::capture(&shared, 0, 0);
        assert_eq!(
            (
                st0.size,
                st0.version,
                st0.enabled,
                st0.sites_patched,
                st0.load_aware,
                st0.panics
            ),
            (96, 1, 0, 0, 0, 0)
        );
        let w = BusWorld::new(8, &[MID_BUS_T1], 0);
        assert!(shared.configure(w.target(), BusDispatchConfig::load_aware()));
        shared.set_enabled(true);
        shared.stats.record_overflow_departure();
        let st1 = Sc13BusStatus::capture(&shared, 1, 2);
        assert_eq!(
            (
                st1.size,
                st1.version,
                st1.enabled,
                st1.sites_patched,
                st1.load_aware,
                st1.panics
            ),
            (96, 1, 1, 1, 1, 2)
        );
        assert_eq!(st1.overflow_departures, 1);
    }

    #[test]
    fn live_hook_promotes_buses_skips_non_buses_and_respects_kill_switch() {
        // Entry 0 = car, 1..5 = all 5 bus mIDs; non-zero begin_off=2 across multiple blocks.
        let car_mid = fnv1_lower(b"cart1");
        let entries = [
            car_mid,
            MID_BUS_T1,
            MID_BUS_T2,
            MID_SCHOOL_BUS_T1,
            MID_SCHOOL_BUS_T2,
            MID_COACH_T2,
        ];
        // Large transaction indices like Riverbend (12101, 12102, 12103).
        let mut w = BusWorld::new(12_200, &entries, 2);
        w.set_trans(12_101, 1, 4); // bust1
        w.set_trans(12_102, 2, 6); // bust2
        w.set_trans(12_103, 0, 8); // commuter car (non-bus)

        let q = [item(10), item(11), item(12)];
        let (ag1, ag2, ag_car) = (0x2000_0000, 0x2000_1000, 0x2000_2000);
        w.set_agent(ag1, &q);
        w.set_agent(ag2, &q);
        w.set_agent(ag_car, &q);

        let shared = BusShared::new();
        assert!(shared.configure(w.target(), BusDispatchConfig::load_aware()));
        shared.set_enabled(true);

        // 1. Bus 1 takes stop 10 (head kept).
        let d1 = w.dispatch(&shared, false, ag1, 12_101);
        assert!(matches!(d1, BusHookDecision::BusKept { stop: 10, .. }));
        after_dispatch_to_waypoint(&shared, &d1, true);

        // 2. Bus 2 sees stop 10 reserved by Bus 1 -> promotes stop 11 into slot 0!
        let d2 = w.dispatch(&shared, false, ag2, 12_102);
        assert!(matches!(
            d2,
            BusHookDecision::BusPromoted {
                from_index: 1,
                stop: 11,
                ..
            }
        ));
        after_dispatch_to_waypoint(&shared, &d2, true);
        let q2 = read_queue(&w.mem, ag2, 3);
        assert_eq!((q2[0].waypoint_id, q2[1].waypoint_id), (11, 10));

        // 3. Commuter car passes straight through untouched.
        let dc = w.dispatch(&shared, false, ag_car, 12_103);
        assert_eq!(dc, BusHookDecision::NonBus { mid: car_mid });
        assert_eq!(read_queue(&w.mem, ag_car, 3), q);

        // 4. Bus 1 arrives at stop 10 -> next dispatch marks 10 served (recent ring),
        //    skips 10 (recent) & 11 (reserved by Bus 2), promotes 12!
        let d1b = w.dispatch(&shared, false, ag1, 12_101);
        assert!(matches!(
            d1b,
            BusHookDecision::BusPromoted {
                from_index: 2,
                stop: 12,
                ..
            }
        ));
        // Suppose DispatchToWaypoint returned 0 (stop 12 full): release the reservation!
        after_dispatch_to_waypoint(&shared, &d1b, false);
        // Now Bus 2 can take stop 12 without being blocked by Bus 1's failed redirect.
        rewrite_queue(&mut w.mem, ag2, &[item(12), item(10)]);
        let d2b = w.dispatch(&shared, false, ag2, 12_102);
        assert!(matches!(d2b, BusHookDecision::BusKept { stop: 12, .. }));

        // 5. Kill switch tripped -> immediate bypass, queue untouched.
        rewrite_queue(&mut w.mem, ag1, &q);
        let db = w.dispatch(&shared, true, ag1, 12_101);
        assert_eq!(db, BusHookDecision::Bypassed);
        assert_eq!(read_queue(&w.mem, ag1, 3), q);

        let st = Sc13BusStatus::capture(&shared, 1, 0);
        assert_eq!(st.calls, 6);
        assert_eq!(st.bus_calls, 4);
        assert_eq!(st.promoted, 2);
        assert_eq!(st.kept, 2);
        assert_eq!(st.non_bus_skipped, 1);
        assert_eq!(st.bypassed, 1);
        assert_eq!(st.gated, 0);
        assert_eq!(st.errors, 0);
    }

    #[test]
    fn live_hook_fails_closed_on_bad_memory_and_gates() {
        let mut w = BusWorld::new(16, &[MID_BUS_T1], 0);
        w.set_trans(3, 0, 2); // active bus
        w.set_trans(4, 0, 3); // bit 0 set -> free slot
        w.set_trans(5, 99, 2); // out-of-bounds entry_idx

        let q = [item(10), item(11)];
        let ag = 0x2000_0000;
        w.set_agent(ag, &q);

        let shared = BusShared::new();
        assert!(shared.configure(w.target(), BusDispatchConfig::load_aware()));
        shared.set_enabled(true);

        // Negative trans_idx -> gated.
        assert_eq!(
            w.dispatch(&shared, false, ag, -1),
            BusHookDecision::Gated {
                skip: BusGateSkip::NegativeTransIdx,
                is_bus: false,
            }
        );
        // Free transaction slot (gen & 1 != 0) -> gated.
        assert_eq!(
            w.dispatch(&shared, false, ag, 4),
            BusHookDecision::Gated {
                skip: BusGateSkip::InactiveSlot,
                is_bus: false,
            }
        );
        // Out-of-bounds trans_idx -> error.
        assert_eq!(
            w.dispatch(&shared, false, ag, 99),
            BusHookDecision::Error {
                error: BusHookError::BadTransaction(99),
                is_bus: false,
            }
        );
        // Out-of-bounds TransportEntry idx -> error.
        assert_eq!(
            w.dispatch(&shared, false, ag, 5),
            BusHookDecision::Error {
                error: BusHookError::BadTransportEntry(99),
                is_bus: false,
            }
        );
        // Empty bus queue (null agent) -> gated (counted as bus_call + gated).
        assert_eq!(
            w.dispatch(&shared, false, 0, 3),
            BusHookDecision::Gated {
                skip: BusGateSkip::EmptyQueue,
                is_bus: true,
            }
        );
        // Unmapped agent memory -> InvalidQueue error (counted as bus_call + errors).
        assert_eq!(
            w.dispatch(&shared, false, 0x3000_0000, 3),
            BusHookDecision::Error {
                error: BusHookError::InvalidQueue,
                is_bus: true,
            }
        );
        // Non-cartraffic transport (drone) -> gated.
        w.mem
            .poke(w.veh + w.layout.vehicle_handler_offset, 0xCAD3_7BD0u32);
        assert_eq!(
            w.dispatch(&shared, false, ag, 3),
            BusHookDecision::Gated {
                skip: BusGateSkip::NotCars,
                is_bus: false,
            }
        );
        w.mem
            .poke(w.veh + w.layout.vehicle_handler_offset, w.car_handler);

        // Foreign vehicle / sim / content vtables -> errors.
        w.mem.poke(w.content, 0xdead_beefu32);
        assert_eq!(
            w.dispatch(&shared, false, ag, 3),
            BusHookDecision::Error {
                error: BusHookError::ForeignContent(0xdead_beef),
                is_bus: false,
            }
        );
        w.mem.poke(w.content, w.layout.content_vtable);

        w.mem.poke(w.sim, 0xbad0_0001u32);
        assert_eq!(
            w.dispatch(&shared, false, ag, 3),
            BusHookDecision::Error {
                error: BusHookError::ForeignSim(0xbad0_0001),
                is_bus: false,
            }
        );
        w.mem.poke(w.sim, w.layout.sim_vtable);

        w.mem.poke(w.veh, 0xbad0_0002u32);
        assert_eq!(
            w.dispatch(&shared, false, ag, 3),
            BusHookDecision::Error {
                error: BusHookError::ForeignVehicle(0xbad0_0002),
                is_bus: false,
            }
        );
        w.mem.poke(w.veh, w.veh_vtable);

        // clear_state disarms and drops controller cleanly.
        shared.clear_state();
        assert!(!shared.is_enabled());
        assert_eq!(w.dispatch(&shared, false, ag, 3), BusHookDecision::Bypassed);

        let st = shared.stats.snapshot();
        assert_eq!(st.calls, 11);
        assert_eq!(st.bus_calls, 2);
        assert_eq!(st.gated, 4);
        assert_eq!(st.errors, 6);
        assert_eq!(st.bypassed, 1);
    }
}
