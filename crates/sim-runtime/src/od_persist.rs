//! Phase 3c live persistent origin-destination binding (§29.3 "merry-go-round" fix).
//!
//! In vanilla SimCity (2013), car trips carry no destination building at
//! departure (`trans + 0x10 == trans + 0x08`, §29.1 / §29.3). Every shift, each
//! worker drives toward the nearest open job via the destination-class LPA\*
//! pool and claims the first waypoint with spare capacity in `ReserveStops`
//! (`0x726cc0`), then repeats the same nearest-open search on the way home —
//! the "merry-go-round" bug.
//!
//! This module pairs [`traffic_solver::od_matcher::IncrementalOd`] with
//! fixed-capacity, zero-allocation hot-path tables so every car commuter keeps
//! a persistent home <-> workplace binding across shifts without disturbing
//! vanilla's occupancy, sink-seed, or release accounting:
//!
//! * **Car paths only (§29.3):** `SelectKey` (`0x83c570`) is wrapped exclusively
//!   at its two direct car-spawn `E8` call sites (`0x72a5d8`, `0x72a645` in
//!   slot 59) and gated on `cartraffic` (`0x54ABDF8C`), so pedestrians,
//!   drones, and boats are never touched.
//! * **Two matching modes ([`OdMode`]):**
//!   * [`OdMode::VanillaPlus`] — pure distance-based persistent matching via
//!     [`IncrementalOd::rebuild`] (zero economy changes).
//!   * [`OdMode::FullOverhaul`] — economics-aware matching via
//!     [`IncrementalOd::rebuild_with_economics`] (salary vs wealth-tiered
//!     commute utility).
//! * **Three allocation-free, fail-open hook operations:**
//!   1. [`OdPersistController::on_car_spawn`] (`SelectKey` wrapper): looks up
//!      the persistent destination (morning outbound `home -> job`, or evening
//!      return `job -> home`), verifies live target spare capacity
//!      (`cap - occ > 0`) and building liveness, and stamps
//!      [`TripPinTable`]`[trans_idx]` with `created_tick` (`trans + 0xc0`).
//!      Full or bulldozed targets fail open to vanilla so no car stalls in a
//!      lot forever (§29.3 risk #1); only a bulldozed target marks the
//!      binding stale (fullness is transient). In-flight pins survive roster
//!      rebuilds; a city reload clears them.
//!   2. [`OdPersistController::on_reserve_stops`] (`ReserveStops 0x726cc0`
//!      wrapper): checks `TripPinTable[trans_idx]` and verifies the creation
//!      stamp. Unflagged or recycled-slot trips pass straight through to
//!      vanilla. Pinned trips reject any non-target link-end or waypoint
//!      (`-1.0f`) and allow native `ReserveStops` only on `target_wp`; if the
//!      target filled up before arrival, the pin is cleared and the trip fails
//!      open to vanilla. **Live filter point (§33.1):**
//!      [`OdPersistController::on_scan_stop`], the same decision behind
//!      `ScanStop` (`0x724b30`) at its four `E8` sites inside `ReserveStops`
//!      (the slot-88 `ReserveStops` callers only probe with `reserve = 0`,
//!      which the naked `live::scan_stop_site_stub` reads at the entry
//!      `esp + 0x74`, §36.5 `[R1]`, and passes through untouched):
//!      a pinned trip's non-target waypoint gets `al = 0`; native occupancy,
//!      release and the `agent+0xcc` push are untouched.
//!   3. **Engine-native steering (§34.4):** the four `E8` calls of `PickNext`
//!      (`0x89c110`) inside `FillSlot` (`0x728aef`, `0x728b3b`, `0x728ca1`,
//!      `0x728cec`) go through `live::pick_next_site_stub`: vanilla
//!      `PickNext` always runs first, then, for an agent whose trip holds an
//!      **active pin**, [`after_pick_next`] returns the legal candidate (from
//!      `PickNext`'s own list, finite engine `g`, never a U-turn) minimising
//!      the live target field of a pre-allocated LRU [`TargetRouteCache`]
//!      (512 per-target distance fields over the mirrored [`RoadGraph`],
//!      priced `base length + live slot-63 extra`, refreshed on the pricing
//!      cadence). `FillSlot` then computes ctrl / turn and reserves stops
//!      natively. v4.2b `H_i` and the §30 stop-line nudge judge pinned trips
//!      on the same field ([`OdSteer`]).
//!
//! **Invariant (§34.4):** `ScanStop` filtering is only active while the four
//! `PickNext` hooks are live ([`OdShared::steering_active`]); shadow mode
//! (`SC13_OD_SHADOW=1`) installs neither and only pins + counts detours.
//!
//! **Live roster (§34.1–§34.3):** [`build_live_roster`] classifies units by
//! their declared tier resources, maps their car waypoints to `(pool,
//! link, end)` through the pools' stop lists, and matches homes to jobs on
//! absolute per-tier capacities by real network distance under a hard
//! per-origin detour cap ([`match_roster`]); return-home trips are told
//! apart by their whole cargo (`carw{t}` + `2116` + `5516`, no
//! `simworkerw`).
//!
//! **Purpose-typed pools (§36.4):** commuters are only offered job-only
//! pools (outbound) or home-only pools (return), never the big mixed ones.
//! [`PoolTopology`] classifies every live pool from its waypoint owners and
//! learns the target-pool groups commuter trips are offered (seeded from the
//! live agent map at each build, extended on the hot path, rebuilding within
//! [`POOL_GROUP_REBUILD_TICKS`]); [`match_roster_with`] binds only inside
//! those groups, and the `SelectKey` hook picks a binding across **all** open
//! target pools of the trip. Commutes offered no target pool at all (the
//! `2677` home-to-home trips) stay vanilla, uncounted.

use core::mem::{offset_of, size_of};
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use traffic_solver::flow_field::SolveError;
use traffic_solver::graph::{ClassMask, GraphStamp, NO_SLOT, RoadGraph};
use traffic_solver::od_matcher::{
    BuildingHandle, CommuteModel, DeltaReport, EconInputs, EconMatchConfig, EconStats,
    IncrementalOd, OdConfig, OdDelta, OdPlan, Residence, Wealth, Workplace,
};

use crate::memory::{EngineMemory, EngineMemoryExt};
use crate::mirror::RoadMirror;
use crate::profiles::OdPersistLayout;

mod bus_declump;
pub use bus_declump::{
    BUS_PIN_TTL, BusDeclumpState, BusDeclumpStats, BusDeclumpStatsSnapshot, BusPin, BusPinLookup,
    MAX_BUS_ALT_CANDIDATES, MAX_BUS_PINS, MAX_BUS_POOL_ENTRIES, MAX_BUS_QUEUE,
    MAX_BUS_REJECT_LINKS, MAX_BUS_TOTAL_REJECTS,
};

/// Default capacity of [`TripPinTable`] (strictly bounds-checked; §29.3).
pub const DEFAULT_MAX_TRANSACTIONS: usize = 65_536;
/// Default capacity of the unit endpoint table (indexed by `unit_idx`).
pub const DEFAULT_MAX_UNITS: usize = 16_384;
/// Default capacity of each directional assignment table (outbound / return).
pub const DEFAULT_MAX_ASSIGNMENTS: usize = 65_536;
/// Default number of cached per-target reverse distance fields (one per
/// distinct destination half-edge; Riverbend has ~474 residences +
/// workplaces). `512 * DEFAULT_MAX_GRAPH_EDGES * 4 B` = 8 MiB, allocated once.
pub const DEFAULT_ROUTE_CACHE_SLOTS: usize = 512;
/// Default hard per-origin detour cap: a target is assigned / pinned only if
/// `d_target <= max(ratio * d_nearest, d_nearest + extra)`.
pub const DEFAULT_MAX_DETOUR_RATIO: f32 = 1.35;
/// Default additive detour allowance (metres) of the per-origin cap.
pub const DEFAULT_MAX_DETOUR_EXTRA_M: f32 = 350.0;
/// Pricing-cadence epochs a cached target field may lag the live link
/// costs before it is recomputed on its next lookup.
pub const ROUTE_REFRESH_EPOCHS: u64 = 1;
/// Default maximum mirrored road-graph edge slots supported by the route cache.
pub const DEFAULT_MAX_GRAPH_EDGES: usize = 4096;
/// Sentinel indicating an unmapped cargo resource ID in [`CargoMap`].
pub const CARGO_ID_UNSET: u16 = u16::MAX;
/// Native `ReserveStops` (`0x726cc0`) return value meaning "no stop reserved".
pub const RESERVE_STOPS_NONE: f32 = -1.0;

/// Persistent OD matching mode.
#[repr(u32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OdMode {
    /// Distance-based persistent home <-> workplace matching (zero economy changes).
    #[default]
    VanillaPlus = 0,
    /// Economics-aware matching via [`IncrementalOd::rebuild_with_economics`].
    FullOverhaul = 1,
}

impl OdMode {
    /// Parses `vanilla_plus` / `vanilla+` / `full_overhaul` (ASCII
    /// case-insensitive, surrounding whitespace ignored).
    #[must_use]
    pub fn parse(s: &str) -> Option<Self> {
        let s = s.trim();
        if s.eq_ignore_ascii_case("vanilla_plus") || s.eq_ignore_ascii_case("vanilla+") {
            Some(Self::VanillaPlus)
        } else if s.eq_ignore_ascii_case("full_overhaul") {
            Some(Self::FullOverhaul)
        } else {
            None
        }
    }

    /// Canonical name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::VanillaPlus => "vanilla_plus",
            Self::FullOverhaul => "full_overhaul",
        }
    }
}

/// Direction of a persistent commuter trip.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TripDirection {
    /// Morning commute: residence -> workplace.
    Outbound,
    /// Evening commute: workplace -> residence.
    ReturnHome,
}

/// Classified worker cargo resource.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CargoClass {
    /// Outbound or return-home leg.
    pub direction: TripDirection,
    /// Worker wealth tier (`W1`, `W2`, `W3`).
    pub wealth: Wealth,
}

/// Zero-allocation map from live GlassBox cargo resource indices (`i16`/`u16`
/// resolved from the Content DB `db->vf+0x58`) to worker `(direction, wealth)`.
///
/// Supports both distinct outbound/return resource IDs (standard SimCity 2013
/// rules where outbound carries workers and return carries wages/returning
/// workers) and shared resource IDs (when `outbound[w] == return_home[w]`,
/// direction is disambiguated by the origin building's role in the roster).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CargoMap {
    /// Outbound worker cargo resource IDs for `[W1, W2, W3]`.
    pub outbound_workers: [u16; 3],
    /// Return-home worker cargo resource IDs for `[W1, W2, W3]` (legacy
    /// single-ID classification; unset in the live §34.3 map).
    pub return_workers: [u16; 3],
    /// §34.3 `[V]`: `carw1..3` (`0x0ab4dfe1..e3`), the trip's wealth tier.
    pub car_tiers: [u16; 3],
    /// §34.3 `[V]`: return-home markers `[2116 (0x1a3c152f), 5516
    /// (0x884ba59e)]`.
    pub return_markers: [u16; 2],
}

impl Default for CargoMap {
    fn default() -> Self {
        Self {
            outbound_workers: [CARGO_ID_UNSET; 3],
            return_workers: [CARGO_ID_UNSET; 3],
            car_tiers: [CARGO_ID_UNSET; 3],
            return_markers: [CARGO_ID_UNSET; 2],
        }
    }
}

/// Summary of one trip's cargo (items with `amount > 0`), read in one pass.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TripCargo {
    /// Tier of a `simworkerw{t}` item (outbound commuter).
    pub worker_tier: Option<Wealth>,
    /// Tier of a `carw{t}` item.
    pub car_tier: Option<Wealth>,
    /// Bit 0 = marker `2116`, bit 1 = marker `5516`.
    pub markers: u8,
    /// First legacy-managed cargo ID ([`CargoMap::contains`]).
    pub legacy: Option<u16>,
}

impl CargoMap {
    /// Creates a map with explicit outbound and return worker cargo IDs.
    #[must_use]
    pub const fn new(outbound_workers: [u16; 3], return_workers: [u16; 3]) -> Self {
        Self {
            outbound_workers,
            return_workers,
            car_tiers: [CARGO_ID_UNSET; 3],
            return_markers: [CARGO_ID_UNSET; 2],
        }
    }

    /// The live §34.3 map: outbound = `simworkerw{t}`, return = `carw{t}` +
    /// both markers and **no** `simworkerw`.
    #[must_use]
    pub const fn live(simworker: [u16; 3], car_tiers: [u16; 3], return_markers: [u16; 2]) -> Self {
        Self {
            outbound_workers: simworker,
            return_workers: [CARGO_ID_UNSET; 3],
            car_tiers,
            return_markers,
        }
    }

    /// `true` once `carw1..3` and both return markers are resolved (the
    /// §34.3 whole-cargo classification is used instead of single IDs).
    #[must_use]
    pub fn return_cargo_known(&self) -> bool {
        !self.car_tiers.contains(&CARGO_ID_UNSET) && !self.return_markers.contains(&CARGO_ID_UNSET)
    }

    /// Folds one cargo item (`amount > 0`) into `acc`.
    #[inline]
    pub fn observe(&self, res: u16, acc: &mut TripCargo) {
        if res == CARGO_ID_UNSET {
            return;
        }
        if acc.worker_tier.is_none()
            && let Some(t) = self.outbound_workers.iter().position(|&x| x == res)
        {
            acc.worker_tier = Some(Wealth::ALL[t]);
        }
        if acc.car_tier.is_none()
            && let Some(t) = self.car_tiers.iter().position(|&x| x == res)
        {
            acc.car_tier = Some(Wealth::ALL[t]);
        }
        if let Some(m) = self.return_markers.iter().position(|&x| x == res) {
            acc.markers |= 1 << m;
        }
        if acc.legacy.is_none() && self.contains(res) {
            acc.legacy = Some(res);
        }
    }

    /// Classifies a whole trip (§34.3 `[V]`) on its cargo alone: with the
    /// live map, **outbound** = `simworkerw{t}` from a residence
    /// (`origin_has_outbound`), **return** = `carw{t}` + markers `2116` and
    /// `5516` and no `simworkerw` from a workplace (`origin_has_return`).
    /// `simworkerw` trips that leave workplaces are `None` here; the
    /// homebound ones among them need their pools
    /// ([`Self::classify_keyed_return`], §36.7). Shoppers / freight stay
    /// vanilla. Without the return IDs it falls back to [`Self::classify`]
    /// on the first managed item.
    #[must_use]
    pub fn classify_trip(
        &self,
        c: &TripCargo,
        origin_has_outbound: bool,
        origin_has_return: bool,
    ) -> Option<CargoClass> {
        if self.return_cargo_known() {
            if let Some(wealth) = c.worker_tier {
                return origin_has_outbound.then_some(CargoClass {
                    direction: TripDirection::Outbound,
                    wealth,
                });
            }
            if c.markers == 0b11 && origin_has_return {
                return c.car_tier.map(|wealth| CargoClass {
                    direction: TripDirection::ReturnHome,
                    wealth,
                });
            }
            return None;
        }
        c.legacy
            .and_then(|id| self.classify(id, origin_has_outbound, origin_has_return))
    }

    /// §36.7 `[V]` (Riverbend snapshot, tick 54072, 1335 trips): the live
    /// evening commute carries **no** `2116` / `5516` marker. It is
    /// `simworkerw{t}` + `carw{t}` (same tier) leaving a roster workplace,
    /// the very cargo of a job -> job trip; only the candidate pools
    /// (`rec92 + 0xc`) tell the two apart. So this class is **provisional**:
    /// the caller must confirm it with [`PoolTopology::offers_no_job_pool`]
    /// on the trip's keys (947 homebound trips, 0 false positives; the 329
    /// job-bound ones all list a job pool).
    ///
    /// `None` when [`Self::classify_trip`] decides on cargo alone (residence
    /// origin), without the live map, or for any other cargo.
    #[must_use]
    pub fn classify_keyed_return(
        &self,
        c: &TripCargo,
        origin_has_outbound: bool,
        origin_has_return: bool,
    ) -> Option<CargoClass> {
        if !self.return_cargo_known() || origin_has_outbound || !origin_has_return {
            return None;
        }
        match (c.worker_tier, c.car_tier) {
            (Some(w), Some(car)) if w == car => Some(CargoClass {
                direction: TripDirection::ReturnHome,
                wealth: w,
            }),
            _ => None,
        }
    }

    /// `true` if `cargo_id` is one of the managed worker resource IDs.
    #[must_use]
    pub fn contains(&self, cargo_id: u16) -> bool {
        cargo_id != CARGO_ID_UNSET
            && (self.outbound_workers.contains(&cargo_id)
                || self.return_workers.contains(&cargo_id))
    }

    /// Creates a map where each wealth tier shares one cargo resource ID across
    /// both legs (direction is resolved from the origin building's bindings).
    #[must_use]
    pub const fn shared(workers: [u16; 3]) -> Self {
        Self {
            outbound_workers: workers,
            return_workers: workers,
            car_tiers: [CARGO_ID_UNSET; 3],
            return_markers: [CARGO_ID_UNSET; 2],
        }
    }

    /// Classifies `cargo_id` using `origin_has_outbound` / `origin_has_return`
    /// to disambiguate shared IDs. Returns `None` for non-worker cargo (freight,
    /// shoppers, emergency, garbage, etc.) so those trips stay vanilla.
    #[inline]
    #[must_use]
    pub fn classify(
        &self,
        cargo_id: u16,
        origin_has_outbound: bool,
        origin_has_return: bool,
    ) -> Option<CargoClass> {
        if cargo_id == CARGO_ID_UNSET {
            return None;
        }
        for wealth in Wealth::ALL {
            let idx = wealth.index();
            let out_match = self.outbound_workers[idx] == cargo_id;
            let ret_match = self.return_workers[idx] == cargo_id;
            match (out_match, ret_match) {
                (true, false) => {
                    return Some(CargoClass {
                        direction: TripDirection::Outbound,
                        wealth,
                    });
                }
                (false, true) => {
                    return Some(CargoClass {
                        direction: TripDirection::ReturnHome,
                        wealth,
                    });
                }
                (true, true) => {
                    if origin_has_outbound && !origin_has_return {
                        return Some(CargoClass {
                            direction: TripDirection::Outbound,
                            wealth,
                        });
                    }
                    if origin_has_return && !origin_has_outbound {
                        return Some(CargoClass {
                            direction: TripDirection::ReturnHome,
                            wealth,
                        });
                    }
                    if origin_has_outbound {
                        return Some(CargoClass {
                            direction: TripDirection::Outbound,
                            wealth,
                        });
                    }
                    return None;
                }
                (false, false) => {}
            }
        }
        None
    }
}

/// Configuration for [`OdPersistController`].
#[derive(Clone, Copy, Debug)]
pub struct OdPersistConfig {
    /// Master switch (off by default: vanilla behaviour).
    pub enabled: bool,
    /// Persistent matching mode (`VanillaPlus` vs `FullOverhaul`).
    pub mode: OdMode,
    /// Fixed slot count of [`TripPinTable`] (indexed by `trans_idx`).
    pub max_transactions: usize,
    /// Fixed slot count of the building endpoint table (indexed by `unit_idx`).
    pub max_units: usize,
    /// Fixed capacity of each directional assignment buffer (outbound / return).
    pub max_assignments: usize,
    /// Number of cached per-target reverse shortest-path trees.
    pub route_cache_slots: usize,
    /// Maximum road-graph edge slots supported by [`TargetRouteCache`].
    pub max_graph_edges: usize,
    /// Live cargo resource ID mapping.
    pub cargo_map: CargoMap,
    /// Underlying [`traffic_solver::od_matcher::OdConfig`].
    pub matcher: OdConfig,
    /// Economics matcher configuration (used in [`OdMode::FullOverhaul`]).
    pub econ: EconMatchConfig,
    /// Shadow mode (`SC13_OD_SHADOW=1`): build the roster, pin trips and
    /// count detours / pool matches, but never filter `ScanStop` or steer
    /// `PickNext` (pure telemetry, zero behaviour change).
    pub shadow: bool,
    /// Per-origin detour cap ratio (`SC13_OD_DETOUR_RATIO`, `>= 1`).
    pub max_detour_ratio: f32,
    /// Per-origin detour cap additive allowance (metres).
    pub max_detour_extra_m: f32,
}

impl Default for OdPersistConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            mode: OdMode::VanillaPlus,
            max_transactions: DEFAULT_MAX_TRANSACTIONS,
            max_units: DEFAULT_MAX_UNITS,
            max_assignments: DEFAULT_MAX_ASSIGNMENTS,
            route_cache_slots: DEFAULT_ROUTE_CACHE_SLOTS,
            max_graph_edges: DEFAULT_MAX_GRAPH_EDGES,
            cargo_map: CargoMap::default(),
            matcher: OdConfig::default(),
            econ: EconMatchConfig::default(),
            shadow: false,
            max_detour_ratio: DEFAULT_MAX_DETOUR_RATIO,
            max_detour_extra_m: DEFAULT_MAX_DETOUR_EXTRA_M,
        }
    }
}

impl OdPersistConfig {
    /// Enabled Vanilla+ preset (pure distance-based persistent OD, zero economy changes).
    #[must_use]
    pub fn vanilla_plus(cargo_map: CargoMap) -> Self {
        Self {
            enabled: true,
            mode: OdMode::VanillaPlus,
            cargo_map,
            ..Self::default()
        }
    }

    /// Enabled Full Overhaul preset (economics-aware persistent OD).
    #[must_use]
    pub fn full_overhaul(cargo_map: CargoMap) -> Self {
        Self {
            enabled: true,
            mode: OdMode::FullOverhaul,
            cargo_map,
            ..Self::default()
        }
    }

    /// `true` if `d_target` is within the per-origin detour cap of `d_nearest`.
    #[inline]
    #[must_use]
    pub fn within_detour_cap(&self, d_target: f32, d_nearest: f32) -> bool {
        if !(d_target.is_finite() && d_nearest.is_finite()) {
            return false;
        }
        let ratio = if self.max_detour_ratio.is_finite() {
            self.max_detour_ratio.max(1.0)
        } else {
            DEFAULT_MAX_DETOUR_RATIO
        };
        let extra = if self.max_detour_extra_m.is_finite() {
            self.max_detour_extra_m.max(0.0)
        } else {
            DEFAULT_MAX_DETOUR_EXTRA_M
        };
        d_target <= (ratio * d_nearest).max(d_nearest + extra)
    }
}

// ---------------------------------------------------------------------------
// Unit endpoints & persistent building <-> building roster (AssignmentTable).

/// Engine road-network endpoint of one building (`unit_idx`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UnitEndpoint {
    /// Engine unit index (`trans + 0x08` / `trans + 0x10`, also `handle.slot`).
    pub unit_idx: u32,
    /// Stable generational handle matching `traffic_solver::od_matcher::BuildingHandle`.
    pub handle: BuildingHandle,
    /// Primary road-network waypoint ID (`wpId`) for this building.
    pub waypoint_id: u32,
    /// Road half-edge (`link * 2 | dir`) where `waypoint_id` sits.
    pub link_end: i32,
    /// `true` while the building is active (not bulldozed).
    pub alive: bool,
    /// Pool (destination-class) key of `waypoint_id` (`wp + 0`, §34.2), or
    /// [`POOL_KEY_ANY`] when unknown (no pool check).
    pub pool_key: u32,
    /// Further car waypoints of the same building in other pools (§34.2: a
    /// workplace lists commuter and shopper sinks in different pools).
    pub alt: [AltWaypoint; MAX_ALT_WAYPOINTS],
}

/// Unknown / unchecked pool key.
pub const POOL_KEY_ANY: u32 = u32::MAX;
/// Alternative car waypoints kept per building (§36: 80 % of Riverbend links
/// carry > 4 distinct pools, median 9, max 29; keeping 32 slots preserves
/// every car-pool waypoint on a workplace without truncating worker pools).
pub const MAX_ALT_WAYPOINTS: usize = 31;

/// One further `(wpId, link_end, pool_key)` of a building.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AltWaypoint {
    /// Waypoint ID (`u32::MAX` = empty).
    pub waypoint_id: u32,
    /// Its half-edge.
    pub link_end: i32,
    /// Its pool key.
    pub pool_key: u32,
}

impl AltWaypoint {
    /// Empty slot.
    pub const EMPTY: Self = Self {
        waypoint_id: u32::MAX,
        link_end: -1,
        pool_key: POOL_KEY_ANY,
    };
}

impl Default for UnitEndpoint {
    fn default() -> Self {
        Self::EMPTY
    }
}

impl UnitEndpoint {
    /// Vacant endpoint slot.
    pub const EMPTY: Self = Self {
        unit_idx: u32::MAX,
        handle: BuildingHandle::NONE,
        waypoint_id: u32::MAX,
        link_end: -1,
        alive: false,
        pool_key: POOL_KEY_ANY,
        alt: [AltWaypoint::EMPTY; MAX_ALT_WAYPOINTS],
    };

    /// Convenience constructor for a live building endpoint.
    #[must_use]
    pub const fn live(unit_idx: u32, generation: u32, waypoint_id: u32, link_end: i32) -> Self {
        Self {
            unit_idx,
            handle: BuildingHandle {
                slot: unit_idx,
                generation,
            },
            waypoint_id,
            link_end,
            alive: true,
            pool_key: POOL_KEY_ANY,
            alt: [AltWaypoint::EMPTY; MAX_ALT_WAYPOINTS],
        }
    }

    /// With the primary waypoint's pool key.
    #[must_use]
    pub const fn with_pool(mut self, pool_key: u32) -> Self {
        self.pool_key = pool_key;
        self
    }

    /// The building's waypoint in pool `pool_key` (primary first, then the
    /// alternatives); `pool_key == POOL_KEY_ANY` = the primary.
    #[must_use]
    pub fn waypoint_in_pool(&self, pool_key: u32) -> Option<(u32, i32)> {
        if pool_key == POOL_KEY_ANY || self.pool_key == POOL_KEY_ANY || self.pool_key == pool_key {
            return (self.link_end >= 0).then_some((self.waypoint_id, self.link_end));
        }
        self.alt
            .iter()
            .find(|a| a.waypoint_id != u32::MAX && a.pool_key == pool_key && a.link_end >= 0)
            .map(|a| (a.waypoint_id, a.link_end))
    }
}

/// One persistent `(source_unit -> dest_unit)` split entry in [`AssignmentTable`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PersistentBinding {
    /// Assigned destination building unit index.
    pub dest_unit: u32,
    /// Assigned destination waypoint ID (`wpId`).
    pub target_wp: u32,
    /// Assigned destination road half-edge (`link * 2 | dir`).
    pub target_link_end: i32,
    /// Workers assigned per shift on this split.
    pub quota: u32,
    /// Workers dispatched so far in the current shift cycle.
    pub dispatched: u32,
    /// Wealth tier index (`0 = W1`, `1 = W2`, `2 = W3`).
    pub wealth: u8,
    /// Marked stale when the target was observed full or bulldozed (pending re-match).
    pub stale: bool,
    /// Pool key of `target_wp` ([`POOL_KEY_ANY`] = unchecked).
    pub pool_key: u32,
    /// Network detour over the origin's nearest candidate, in metres.
    pub detour_m: u32,
}

impl Default for PersistentBinding {
    fn default() -> Self {
        Self::EMPTY
    }
}

impl PersistentBinding {
    /// Empty binding slot.
    pub const EMPTY: Self = Self {
        dest_unit: u32::MAX,
        target_wp: u32::MAX,
        target_link_end: -1,
        quota: 0,
        dispatched: 0,
        wealth: 0,
        stale: true,
        pool_key: POOL_KEY_ANY,
        detour_m: 0,
    };
}

/// Slice range inside a flat binding buffer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct UnitRange {
    start: u32,
    len: u32,
}

impl UnitRange {
    const EMPTY: Self = Self { start: 0, len: 0 };

    #[inline]
    fn as_range(self) -> core::ops::Range<usize> {
        let s = self.start as usize;
        s..s.saturating_add(self.len as usize)
    }
}

/// Fixed-capacity, zero-allocation persistent building <-> building roster.
///
/// Holds both directions materialized from an [`OdPlan`]:
/// * `outbound`: residence `source_unit` -> workplace `dest_unit` (morning).
/// * `return_home`: workplace `source_unit` -> residence `dest_unit` (evening).
///
/// Every buffer is allocated once in [`Self::new`]; hot-path lookups,
/// round-robin dispatch, dirty-unit marking, and plan materialization never
/// allocate.
#[derive(Debug)]
pub struct AssignmentTable {
    units: Box<[UnitEndpoint]>,
    outbound_ranges: Box<[UnitRange]>,
    outbound_bindings: Box<[PersistentBinding]>,
    outbound_len: usize,
    return_ranges: Box<[UnitRange]>,
    return_bindings: Box<[PersistentBinding]>,
    return_len: usize,
    dirty_units: Box<[u64]>,
    dirty_count: u32,
    plan_epoch: u64,
}

impl AssignmentTable {
    /// Pre-allocates all tables once with fixed capacities.
    #[must_use]
    pub fn new(max_units: usize, max_assignments: usize) -> Self {
        let max_units = max_units.max(1);
        let max_assignments = max_assignments.max(1);
        let dirty_words = max_units.div_ceil(64);
        Self {
            units: vec![UnitEndpoint::EMPTY; max_units].into_boxed_slice(),
            outbound_ranges: vec![UnitRange::EMPTY; max_units].into_boxed_slice(),
            outbound_bindings: vec![PersistentBinding::EMPTY; max_assignments].into_boxed_slice(),
            outbound_len: 0,
            return_ranges: vec![UnitRange::EMPTY; max_units].into_boxed_slice(),
            return_bindings: vec![PersistentBinding::EMPTY; max_assignments].into_boxed_slice(),
            return_len: 0,
            dirty_units: vec![0u64; dirty_words].into_boxed_slice(),
            dirty_count: 0,
            plan_epoch: 0,
        }
    }

    /// Maximum supported unit index + 1.
    #[must_use]
    pub fn max_units(&self) -> usize {
        self.units.len()
    }

    /// Maximum bindings per direction.
    #[must_use]
    pub fn max_assignments(&self) -> usize {
        self.outbound_bindings.len()
    }

    /// Epoch of the last [`OdPlan`] materialized into this table.
    #[must_use]
    pub fn plan_epoch(&self) -> u64 {
        self.plan_epoch
    }

    /// Number of active outbound (`home -> job`) bindings.
    #[must_use]
    pub fn outbound_len(&self) -> usize {
        self.outbound_len
    }

    /// Number of active return-home (`job -> home`) bindings.
    #[must_use]
    pub fn return_len(&self) -> usize {
        self.return_len
    }

    /// Registers or updates one building endpoint. Returns `false` if out of bounds.
    pub fn register_unit(&mut self, ep: UnitEndpoint) -> bool {
        let Some(slot) = self.units.get_mut(ep.unit_idx as usize) else {
            return false;
        };
        *slot = ep;
        true
    }

    /// Returns the endpoint of `unit_idx`, if in bounds and active.
    #[inline]
    #[must_use]
    pub fn unit(&self, unit_idx: u32) -> Option<UnitEndpoint> {
        let ep = *self.units.get(unit_idx as usize)?;
        ep.alive.then_some(ep)
    }

    /// `true` if `unit_idx` is registered and alive.
    #[inline]
    #[must_use]
    pub fn is_unit_alive(&self, unit_idx: u32) -> bool {
        self.units.get(unit_idx as usize).is_some_and(|u| u.alive)
    }

    /// Marks `unit_idx` bulldozed (dead) and flags it dirty for re-match. Zero-alloc.
    pub fn mark_unit_bulldozed(&mut self, unit_idx: u32) {
        if let Some(u) = self.units.get_mut(unit_idx as usize) {
            u.alive = false;
        }
        self.mark_dirty(unit_idx);
    }

    /// Flags `unit_idx` as needing re-match (idempotent). Zero-alloc.
    pub fn mark_dirty(&mut self, unit_idx: u32) {
        let idx = unit_idx as usize;
        if idx >= self.units.len() {
            return;
        }
        let word = idx / 64;
        let bit = 1u64 << (idx % 64);
        if let Some(w) = self.dirty_units.get_mut(word)
            && (*w & bit) == 0
        {
            *w |= bit;
            self.dirty_count = self.dirty_count.saturating_add(1);
        }
    }

    /// `true` if `unit_idx` is currently flagged dirty for re-match.
    #[must_use]
    pub fn is_dirty(&self, unit_idx: u32) -> bool {
        let idx = unit_idx as usize;
        self.dirty_units
            .get(idx / 64)
            .is_some_and(|w| (*w & (1u64 << (idx % 64))) != 0)
    }

    /// Number of units currently flagged dirty.
    #[must_use]
    pub fn dirty_count(&self) -> u32 {
        self.dirty_count
    }

    /// Clears all dirty-unit flags. Zero-alloc.
    pub fn clear_dirty(&mut self) {
        self.dirty_units.fill(0);
        self.dirty_count = 0;
    }

    /// Drains dirty unit indices into `out`, clearing each drained flag. Zero-alloc.
    pub fn take_dirty_units(&mut self, out: &mut [u32]) -> usize {
        let mut written = 0usize;
        for (wi, w) in self.dirty_units.iter_mut().enumerate() {
            while *w != 0 && written < out.len() {
                let tz = w.trailing_zeros();
                let unit_idx = (wi * 64 + tz as usize) as u32;
                *w &= !(1u64 << tz);
                self.dirty_count = self.dirty_count.saturating_sub(1);
                out[written] = unit_idx;
                written += 1;
            }
            if written >= out.len() {
                break;
            }
        }
        written
    }

    /// Resets per-shift dispatch counters across all bindings. Zero-alloc.
    pub fn begin_new_shift(&mut self) {
        for b in &mut self.outbound_bindings[..self.outbound_len] {
            b.dispatched = 0;
        }
        for b in &mut self.return_bindings[..self.return_len] {
            b.dispatched = 0;
        }
    }

    /// Clears every unit, binding, and dirty flag (city reload). Zero-alloc.
    pub fn clear_all(&mut self) {
        self.units.fill(UnitEndpoint::EMPTY);
        self.outbound_ranges.fill(UnitRange::EMPTY);
        self.outbound_len = 0;
        self.return_ranges.fill(UnitRange::EMPTY);
        self.return_len = 0;
        self.clear_dirty();
        self.plan_epoch = 0;
    }

    /// Returns the persistent outbound (`home -> job`) bindings for `source_unit`.
    #[inline]
    #[must_use]
    pub fn outbound_for(&self, source_unit: u32) -> &[PersistentBinding] {
        let Some(&r) = self.outbound_ranges.get(source_unit as usize) else {
            return &[];
        };
        self.outbound_bindings.get(r.as_range()).unwrap_or(&[])
    }

    /// Returns the persistent return-home (`job -> home`) bindings for `source_unit`.
    #[inline]
    #[must_use]
    pub fn return_for(&self, source_unit: u32) -> &[PersistentBinding] {
        let Some(&r) = self.return_ranges.get(source_unit as usize) else {
            return &[];
        };
        self.return_bindings.get(r.as_range()).unwrap_or(&[])
    }

    /// `true` if `source_unit` has at least one outbound binding.
    #[inline]
    #[must_use]
    pub fn has_outbound(&self, source_unit: u32) -> bool {
        self.outbound_ranges
            .get(source_unit as usize)
            .is_some_and(|r| r.len > 0)
    }

    /// `true` if `source_unit` has at least one return-home binding.
    #[inline]
    #[must_use]
    pub fn has_return(&self, source_unit: u32) -> bool {
        self.return_ranges
            .get(source_unit as usize)
            .is_some_and(|r| r.len > 0)
    }

    /// Materializes `plan.morning` (outbound) and `plan.evening` (return-home)
    /// into the pre-allocated flat CSR buffers. Zero-alloc.
    ///
    /// Returns `(outbound_written, return_written)`. Bindings whose origin or
    /// destination unit is not registered/alive (or whose generation differs)
    /// are skipped cleanly.
    pub fn sync_from_plan(&mut self, plan: &OdPlan) -> (usize, usize) {
        self.outbound_ranges.fill(UnitRange::EMPTY);
        self.return_ranges.fill(UnitRange::EMPTY);
        self.outbound_len = materialize_direction(
            &plan.morning,
            &self.units,
            &mut self.outbound_ranges,
            &mut self.outbound_bindings,
        );
        self.return_len = materialize_direction(
            &plan.evening,
            &self.units,
            &mut self.return_ranges,
            &mut self.return_bindings,
        );
        self.plan_epoch = plan.epoch;
        (self.outbound_len, self.return_len)
    }

    /// Loads a roster computed directly (live §34 builder, network-distance
    /// matching): registers `endpoints`, then appends `outbound` /
    /// `returns` (`(source_unit, binding)`, grouped by source unit) into
    /// the pre-allocated CSR buffers. A source appearing in two separate
    /// runs keeps only its first run. Zero-alloc. Returns the bindings
    /// written per direction.
    pub fn load_direct(
        &mut self,
        endpoints: &[UnitEndpoint],
        outbound: &[(u32, PersistentBinding)],
        returns: &[(u32, PersistentBinding)],
        epoch: u64,
    ) -> (usize, usize) {
        self.clear_all();
        for &ep in endpoints {
            self.register_unit(ep);
        }
        self.outbound_len = load_direction(
            outbound,
            &mut self.outbound_ranges,
            &mut self.outbound_bindings,
        );
        self.return_len =
            load_direction(returns, &mut self.return_ranges, &mut self.return_bindings);
        self.plan_epoch = epoch;
        (self.outbound_len, self.return_len)
    }

    /// `true` if `(source_unit, wealth, dir)` has a live (non-stale,
    /// non-zero quota) binding, whatever its pool.
    #[must_use]
    pub fn has_live_binding(&self, source_unit: u32, wealth: Wealth, dir: TripDirection) -> bool {
        let w = wealth as u8;
        let s = match dir {
            TripDirection::Outbound => self.outbound_for(source_unit),
            TripDirection::ReturnHome => self.return_for(source_unit),
        };
        s.iter().any(|b| b.wealth == w && !b.stale && b.quota > 0)
    }

    /// Returns `true` if `source_unit` has at least one live binding for
    /// `(wealth, dir)` whose destination has a waypoint in `pool`. Zero-alloc.
    #[must_use]
    pub fn has_serving_binding(
        &self,
        source_unit: u32,
        wealth: Wealth,
        dir: TripDirection,
        pool: u32,
    ) -> bool {
        let w = wealth as u8;
        let s = match dir {
            TripDirection::Outbound => self.outbound_for(source_unit),
            TripDirection::ReturnHome => self.return_for(source_unit),
        };
        s.iter().any(|b| {
            b.wealth == w
                && !b.stale
                && b.quota > 0
                && (pool == POOL_KEY_ANY
                    || b.pool_key == POOL_KEY_ANY
                    || b.pool_key == pool
                    || self
                        .units
                        .get(b.dest_unit as usize)
                        .is_some_and(|u| u.waypoint_in_pool(pool).is_some()))
        })
    }

    /// Marks any binding matching `(source_unit, dest_unit, wealth, dir)` stale
    /// and flags both units dirty for re-match. Zero-alloc.
    pub fn mark_binding_stale(
        &mut self,
        source_unit: u32,
        dest_unit: u32,
        wealth: u8,
        dir: TripDirection,
    ) {
        let (ranges, bindings) = match dir {
            TripDirection::Outbound => (&self.outbound_ranges, &mut self.outbound_bindings),
            TripDirection::ReturnHome => (&self.return_ranges, &mut self.return_bindings),
        };
        if let Some(&r) = ranges.get(source_unit as usize)
            && let Some(slice) = bindings.get_mut(r.as_range())
        {
            for b in slice {
                if b.dest_unit == dest_unit && b.wealth == wealth {
                    b.stale = true;
                }
            }
        }
        self.mark_dirty(source_unit);
        self.mark_dirty(dest_unit);
    }

    /// Distinct pool keys of `source_unit`'s live `(wealth, dir)` bindings
    /// written into `out` (diagnostics). Zero-alloc.
    pub fn live_binding_pools(
        &self,
        source_unit: u32,
        wealth: Wealth,
        dir: TripDirection,
        out: &mut [u32],
    ) -> usize {
        let w = wealth as u8;
        let s = match dir {
            TripDirection::Outbound => self.outbound_for(source_unit),
            TripDirection::ReturnHome => self.return_for(source_unit),
        };
        let mut n = 0usize;
        for b in s {
            if b.wealth != w || b.stale || b.quota == 0 || out[..n].contains(&b.pool_key) {
                continue;
            }
            let Some(slot) = out.get_mut(n) else { break };
            *slot = b.pool_key;
            n += 1;
        }
        n
    }

    /// Selects the next persistent binding for `(source_unit, wealth, dir)`
    /// served by **any** of the trip's candidate `pools` using weighted
    /// round-robin (matching [`traffic_solver::od_matcher::ShiftDispatcher`]),
    /// so every open candidate pool gets its share instead of the first one
    /// starving the rest.
    ///
    /// Returns the index into `outbound_bindings` / `return_bindings` and the
    /// serving pool: the binding's own `pool_key` when listed, else the first
    /// of `pools` its destination has a waypoint in ([`POOL_KEY_ANY`] serves
    /// everything). If all serving bindings reached their shift quota, their
    /// `dispatched` counts roll over to `0` so the next shift stays
    /// persistent without an external clock reset. Zero-alloc.
    fn pick_binding_index_in_pools(
        &mut self,
        source_unit: u32,
        wealth: Wealth,
        dir: TripDirection,
        pools: &[u32],
    ) -> Option<(usize, u32)> {
        let w = wealth as u8;
        let units = &self.units;
        // The pool through which `b` serves this trip, if any.
        let serving = move |b: &PersistentBinding| -> Option<u32> {
            if pools.contains(&b.pool_key) {
                return Some(b.pool_key);
            }
            pools.iter().copied().find(|&p| {
                p == POOL_KEY_ANY
                    || b.pool_key == POOL_KEY_ANY
                    || units
                        .get(b.dest_unit as usize)
                        .is_some_and(|u| u.waypoint_in_pool(p).is_some())
            })
        };
        let (ranges, bindings) = match dir {
            TripDirection::Outbound => (&self.outbound_ranges, &mut self.outbound_bindings),
            TripDirection::ReturnHome => (&self.return_ranges, &mut self.return_bindings),
        };
        let r = *ranges.get(source_unit as usize)?;
        let range = r.as_range();
        if range.is_empty() || range.end > bindings.len() || pools.is_empty() {
            return None;
        }
        let find_best = |bindings: &[PersistentBinding], range: core::ops::Range<usize>| {
            let mut best: Option<(usize, u32)> = None;
            for i in range {
                let b = &bindings[i];
                if b.wealth != w || b.stale || b.quota == 0 {
                    continue;
                }
                let rem = b.quota.saturating_sub(b.dispatched);
                if rem == 0 {
                    continue;
                }
                let Some(pool) = serving(b) else {
                    continue;
                };
                let better = best.is_none_or(|(bi, _)| {
                    let bb = &bindings[bi];
                    let b_rem = bb.quota.saturating_sub(bb.dispatched);
                    u64::from(rem) * u64::from(bb.quota) > u64::from(b_rem) * u64::from(b.quota)
                });
                if better {
                    best = Some((i, pool));
                }
            }
            best
        };
        if let Some(hit) = find_best(bindings, range.clone()) {
            return Some(hit);
        }
        // All serving bindings of this `(source_unit, wealth)` completed
        // their shift quota: roll over `dispatched` so the next shift keeps
        // the exact same persistent workplaces / homes.
        let mut any_live = false;
        for b in &mut bindings[range.clone()] {
            if b.wealth == w && !b.stale && b.quota > 0 && serving(b).is_some() {
                b.dispatched = 0;
                any_live = true;
            }
        }
        if !any_live {
            return None;
        }
        find_best(bindings, range)
    }

    #[inline]
    fn binding_mut(&mut self, dir: TripDirection, idx: usize) -> Option<&mut PersistentBinding> {
        match dir {
            TripDirection::Outbound => self.outbound_bindings.get_mut(idx),
            TripDirection::ReturnHome => self.return_bindings.get_mut(idx),
        }
    }
}

fn load_direction(
    items: &[(u32, PersistentBinding)],
    ranges: &mut [UnitRange],
    out: &mut [PersistentBinding],
) -> usize {
    let mut cursor = 0usize;
    let mut i = 0usize;
    while i < items.len() {
        let src = items[i].0;
        let start = cursor;
        while i < items.len() && items[i].0 == src {
            if cursor < out.len() && items[i].1.quota > 0 {
                out[cursor] = items[i].1;
                cursor += 1;
            }
            i += 1;
        }
        let count = cursor - start;
        match ranges.get_mut(src as usize) {
            Some(r) if r.len == 0 && count > 0 => {
                *r = UnitRange {
                    start: start as u32,
                    len: count as u32,
                };
            }
            // Out of range or a second run of the same source: drop it.
            _ => cursor = start,
        }
    }
    cursor
}

fn materialize_direction(
    table: &traffic_solver::od_matcher::SplitTable,
    units: &[UnitEndpoint],
    ranges: &mut [UnitRange],
    out: &mut [PersistentBinding],
) -> usize {
    let mut cursor = 0usize;
    for row in 0..table.rows() {
        let Some(origin) = table.row_owner(row) else {
            continue;
        };
        if origin == BuildingHandle::NONE {
            continue;
        }
        let src_idx = origin.slot as usize;
        let Some(src_ep) = units.get(src_idx) else {
            continue;
        };
        if !src_ep.alive || src_ep.handle != origin {
            continue;
        }
        let start = cursor;
        for split in table.splits_for(row) {
            if split.quota == 0 || cursor >= out.len() {
                continue;
            }
            let Some(dst_ep) = units.get(split.target.slot as usize) else {
                continue;
            };
            if !dst_ep.alive || dst_ep.handle != split.target || dst_ep.link_end < 0 {
                continue;
            }
            out[cursor] = PersistentBinding {
                dest_unit: dst_ep.unit_idx,
                target_wp: dst_ep.waypoint_id,
                target_link_end: dst_ep.link_end,
                quota: split.quota,
                dispatched: 0,
                wealth: split.wealth as u8,
                stale: false,
                pool_key: dst_ep.pool_key,
                detour_m: 0,
            };
            cursor += 1;
        }
        let count = cursor - start;
        if count > 0
            && let Some(r) = ranges.get_mut(src_idx)
        {
            *r = UnitRange {
                start: start as u32,
                len: count as u32,
            };
        }
    }
    cursor
}

// ---------------------------------------------------------------------------
// §36.4 purpose-typed car pools: pool roles and observed commuter groups.

/// What a car pool's waypoints belong to (§36.4 `[V]`: commuter trips are
/// only offered purpose-typed pools).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum PoolRole {
    /// No pool for this key, or not classified yet.
    #[default]
    Unknown,
    /// Only workplace waypoints (e.g. `188`, `921`): outbound commute sinks.
    JobOnly,
    /// Only residence waypoints (e.g. `433`, `591`): return-home sinks.
    ResOnly,
    /// Homes and jobs (e.g. `717`): never offered to commuters.
    Mixed,
    /// A live pool whose waypoints are neither homes nor jobs (the `1049`
    /// regional funnel's type-83 waypoints, bus stops `36` / `886`).
    Other,
    /// A live pool that listed **no** car waypoint at the roster build
    /// (e.g. job pools `198` / `921` at 05:48, before GlassBox opens the
    /// morning shift). Such a pool may be populated later: a commuter
    /// offered one with free places marks the roles stale
    /// ([`PoolTopology::mark_stale_roles`]).
    Empty,
}

impl PoolRole {
    /// Role of a live pool from its residence / workplace / total mapped
    /// waypoint counts: [`Self::Empty`] when it lists no waypoint at all,
    /// otherwise [`Self::from_counts`].
    #[must_use]
    pub const fn from_pool(res_wps: u32, job_wps: u32, mapped_wps: u32) -> Self {
        if res_wps == 0 && job_wps == 0 && mapped_wps == 0 {
            Self::Empty
        } else {
            Self::from_counts(res_wps, job_wps)
        }
    }

    /// `true` for a role the live pool may have outgrown since the roster
    /// build ([`Self::Unknown`]: no pool then; [`Self::Empty`]: no
    /// waypoint then).
    #[must_use]
    pub const fn may_be_stale(self) -> bool {
        matches!(self, Self::Unknown | Self::Empty)
    }

    /// Role of a live pool from its residence / workplace waypoint counts.
    #[must_use]
    pub const fn from_counts(res_wps: u32, job_wps: u32) -> Self {
        match (res_wps > 0, job_wps > 0) {
            (false, true) => Self::JobOnly,
            (true, false) => Self::ResOnly,
            (true, true) => Self::Mixed,
            (false, false) => Self::Other,
        }
    }

    /// The pool role a commuter trip of `dir` is headed to.
    #[must_use]
    pub const fn target_of(dir: TripDirection) -> Self {
        match dir {
            TripDirection::Outbound => Self::JobOnly,
            TripDirection::ReturnHome => Self::ResOnly,
        }
    }
}

/// Distinct target-pool groups kept per `(direction, wealth)`.
pub const MAX_POOL_GROUPS: usize = 8;
/// Target pools kept per group.
pub const MAX_GROUP_POOLS: usize = 8;
/// Debounce (main ticks, ~30 s) of the roster rebuild a newly learned pool
/// group triggers: every further new group restarts it, so a shift
/// ramp-up that reveals dozens of groups costs one rebuild, not one each.
pub const ROSTER_GROUP_REBUILD_TICKS: u32 = 300;
/// Legacy name of [`ROSTER_GROUP_REBUILD_TICKS`].
pub const POOL_GROUP_REBUILD_TICKS: u32 = ROSTER_GROUP_REBUILD_TICKS;
/// Debounce (main ticks, ~2 s) of the roster rebuild that stale pool roles
/// trigger ([`PoolTopology::mark_stale_roles`]: a shift opened since the
/// build, e.g. the 06:00 morning shift after a 05:48 build). Not restarted
/// by later marks.
pub const ROSTER_STALE_REBUILD_TICKS: u32 = 20;
/// Least main ticks between two stale-role rebuilds (~30 s). A stale
/// rebuild that promotes no previously empty pool doubles it (up to
/// [`ROSTER_STALE_MAX_INTERVAL_TICKS`]), so a pool that stays empty with
/// free places can never make the roster thrash.
pub const ROSTER_STALE_MIN_INTERVAL_TICKS: u32 = 300;
/// Cap of the stale-role rebuild back-off (main ticks, ~2 min real time;
/// well under one game hour even at Super Cheetah), so a shift that opens
/// after a few fruitless stale rebuilds still converges within the shift.
pub const ROSTER_STALE_MAX_INTERVAL_TICKS: u32 = 1200;
/// `PoolMismatch` diagnostics recorded per roster build.
pub const MAX_MISMATCH_DIAGS: usize = 8;
/// `(direction, wealth)` slots: outbound W1..W3, return W1..W3.
const N_GROUP_SLOTS: usize = 6;

/// A sorted set of target pools offered together by one commuter trip's
/// `rec92 + 0xc` (e.g. outbound `{198, 921}`, return `{433, 902}`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PoolGroup {
    keys: [u32; MAX_GROUP_POOLS],
    len: u8,
}

impl Default for PoolGroup {
    fn default() -> Self {
        Self::EMPTY
    }
}

impl PoolGroup {
    /// No pools.
    pub const EMPTY: Self = Self {
        keys: [POOL_KEY_ANY; MAX_GROUP_POOLS],
        len: 0,
    };

    /// Group of `keys` (sorted, deduplicated; keys past
    /// [`MAX_GROUP_POOLS`] are dropped).
    #[must_use]
    pub fn from_keys(keys: &[u32]) -> Self {
        let mut g = Self::EMPTY;
        for &k in keys {
            g.insert(k);
        }
        g
    }

    /// The pool keys, ascending.
    #[must_use]
    pub fn keys(&self) -> &[u32] {
        &self.keys[..usize::from(self.len)]
    }

    /// `true` if no pool is listed.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// `true` if `key` is listed.
    #[must_use]
    pub fn contains(&self, key: u32) -> bool {
        self.keys().binary_search(&key).is_ok()
    }

    /// Inserts `key` in order (present: no-op); `false` once full.
    pub fn insert(&mut self, key: u32) -> bool {
        let n = usize::from(self.len);
        match self.keys[..n].binary_search(&key) {
            Ok(_) => true,
            Err(_) if n >= MAX_GROUP_POOLS => false,
            Err(i) => {
                self.keys.copy_within(i..n, i + 1);
                self.keys[i] = key;
                self.len += 1;
                true
            }
        }
    }
}

const fn group_slot(dir: TripDirection, wealth: Wealth) -> usize {
    let base = match dir {
        TripDirection::Outbound => 0,
        TripDirection::ReturnHome => 3,
    };
    base + wealth.index()
}

/// Live pools per role.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PoolRoleCounts {
    /// [`PoolRole::JobOnly`] pools.
    pub job_only: u32,
    /// [`PoolRole::ResOnly`] pools.
    pub res_only: u32,
    /// [`PoolRole::Mixed`] pools.
    pub mixed: u32,
    /// [`PoolRole::Other`] pools.
    pub other: u32,
    /// [`PoolRole::Empty`] pools (no car waypoint at the build).
    pub empty: u32,
}

/// Pool roles of the live city plus the commuter pool groups observed so
/// far (§36.4). The role table is allocated once; classification, group
/// extraction and recording never allocate.
///
/// *Unpopulated* (no role table, or no pool listing a home or a job) means
/// the legacy behaviour: every open candidate pool is a target and the
/// matcher binds on each unit's primary waypoint.
#[derive(Debug)]
pub struct PoolTopology {
    roles: Box<[PoolRole]>,
    populated: bool,
    counts: PoolRoleCounts,
    groups: [[PoolGroup; MAX_POOL_GROUPS]; N_GROUP_SLOTS],
    group_len: [u8; N_GROUP_SLOTS],
    groups_dropped: u32,
    dirty: bool,
    /// Monotonic count of new groups that asked for a rebuild (never
    /// reset, so the rebuild debounce sees every arrival).
    learned: u32,
    /// A commuter was offered an [`PoolRole::Empty`] / unknown pool that
    /// now has free places (a shift opened since the build): the roles
    /// are outdated and the roster should be rebuilt soon.
    roles_stale: bool,
    /// Commuter calls that found such a pool since the last
    /// [`Self::set_roles`].
    stale_marks: u32,
    /// Pools the last [`Self::set_roles`] promoted from
    /// [`PoolRole::may_be_stale`] to a home / job / mixed role.
    promoted: u32,
}

impl PoolTopology {
    /// Role table for pool keys `0..max_keys` (all unknown, unpopulated).
    #[must_use]
    pub fn new(max_keys: usize) -> Self {
        Self {
            roles: vec![PoolRole::Unknown; max_keys].into_boxed_slice(),
            populated: false,
            counts: PoolRoleCounts::default(),
            groups: [[PoolGroup::EMPTY; MAX_POOL_GROUPS]; N_GROUP_SLOTS],
            group_len: [0; N_GROUP_SLOTS],
            groups_dropped: 0,
            dirty: false,
            learned: 0,
            roles_stale: false,
            stale_marks: 0,
            promoted: 0,
        }
    }

    /// No role table (legacy matching); does not allocate.
    #[must_use]
    pub fn unpopulated() -> Self {
        Self::new(0)
    }

    /// `true` once a role table with at least one home or job pool is set.
    #[must_use]
    pub fn is_populated(&self) -> bool {
        self.populated
    }

    /// Role of pool `key` ([`PoolRole::Unknown`] past the table).
    #[inline]
    #[must_use]
    pub fn role(&self, key: u32) -> PoolRole {
        self.roles
            .get(key as usize)
            .copied()
            .unwrap_or(PoolRole::Unknown)
    }

    /// Live pools per role.
    #[must_use]
    pub fn counts(&self) -> PoolRoleCounts {
        self.counts
    }

    /// `true` if at least one live pool has `role`.
    #[must_use]
    pub fn has_role(&self, role: PoolRole) -> bool {
        match role {
            PoolRole::JobOnly => self.counts.job_only > 0,
            PoolRole::ResOnly => self.counts.res_only > 0,
            PoolRole::Mixed => self.counts.mixed > 0,
            PoolRole::Other => self.counts.other > 0,
            PoolRole::Empty => self.counts.empty > 0,
            PoolRole::Unknown => false,
        }
    }

    /// Updates every role from per-key `[pool_exists, residence_wps,
    /// workplace_wps, mapped_wps]` counts (index = pool key; `mapped_wps`
    /// = every car waypoint the pool lists, whatever its owner). Clears
    /// [`Self::roles_stale`]. Returns how many pools were promoted from
    /// [`PoolRole::may_be_stale`] to a home / job / mixed role
    /// ([`Self::promoted`]). Zero-alloc.
    ///
    /// **Monotonic within a city:** a pool once known as
    /// [`PoolRole::JobOnly`] / [`PoolRole::ResOnly`] / [`PoolRole::Mixed`]
    /// keeps that role when a rebuild finds it empty or gone (its shift
    /// closed, e.g. a job pool at night), so the roster built during the
    /// opposite shift still knows it. Only [`Self::reset`] (city reload)
    /// forgets roles.
    pub fn set_roles(&mut self, per_key: &[[u32; 4]]) -> u32 {
        let mut c = PoolRoleCounts::default();
        let mut promoted = 0u32;
        for (i, slot) in self.roles.iter_mut().enumerate() {
            let old = *slot;
            let known = matches!(old, PoolRole::JobOnly | PoolRole::ResOnly | PoolRole::Mixed);
            let new = match per_key.get(i) {
                Some(&[exists, res, job, mapped]) if exists != 0 => {
                    PoolRole::from_pool(res, job, mapped)
                }
                _ => PoolRole::Unknown,
            };
            let role = if known && new.may_be_stale() {
                old
            } else {
                new
            };
            if old.may_be_stale()
                && matches!(
                    role,
                    PoolRole::JobOnly | PoolRole::ResOnly | PoolRole::Mixed
                )
            {
                promoted += 1;
            }
            *slot = role;
            match role {
                PoolRole::JobOnly => c.job_only += 1,
                PoolRole::ResOnly => c.res_only += 1,
                PoolRole::Mixed => c.mixed += 1,
                PoolRole::Empty => c.empty += 1,
                PoolRole::Other => c.other += 1,
                PoolRole::Unknown => {}
            }
        }
        self.counts = c;
        self.populated = c.job_only + c.res_only + c.mixed > 0;
        self.roles_stale = false;
        self.stale_marks = 0;
        self.promoted = promoted;
        promoted
    }

    /// Pools the last [`Self::set_roles`] promoted from empty / unknown to
    /// a home / job / mixed role (the stale-role rebuild back-off resets
    /// only when this is non-zero).
    #[must_use]
    pub fn promoted(&self) -> u32 {
        self.promoted
    }

    /// A commuter was offered a [`PoolRole::may_be_stale`] pool that now
    /// has free places (GlassBox opened a shift after the build): marks the
    /// roles stale so the roster rebuilds soon (debounced, see
    /// [`ROSTER_STALE_REBUILD_TICKS`]). Zero-alloc.
    pub fn mark_stale_roles(&mut self) {
        self.roles_stale = true;
        self.stale_marks = self.stale_marks.saturating_add(1);
    }

    /// `true` once [`Self::mark_stale_roles`] ran since the last
    /// [`Self::set_roles`].
    #[must_use]
    pub fn roles_stale(&self) -> bool {
        self.roles_stale
    }

    /// Commuter calls that marked the roles stale since the last
    /// [`Self::set_roles`].
    #[must_use]
    pub fn stale_marks(&self) -> u32 {
        self.stale_marks
    }

    /// The target pools of a `dir` commuter trip (role
    /// [`PoolRole::target_of`]) among its candidate `keys`, sorted and
    /// deduplicated. Empty when unpopulated, or when the trip is offered no
    /// target pool at all (§36.4: `2677` trips such as `[912, 304, 1049]`).
    /// Zero-alloc.
    #[must_use]
    pub fn target_group(&self, dir: TripDirection, keys: &[u32]) -> PoolGroup {
        let mut g = PoolGroup::EMPTY;
        if !self.populated {
            return g;
        }
        let want = PoolRole::target_of(dir);
        for &k in keys {
            if self.role(k) == want {
                g.insert(k);
            }
        }
        g
    }

    /// Confirms a [`CargoMap::classify_keyed_return`] trip (§36.7): `true`
    /// when the roles are populated and none of its candidate `keys` is a
    /// job pool ([`PoolRole::JobOnly`], or [`PoolRole::Mixed`] to stay on
    /// the safe side). A worker leaving a workplace that is offered a job
    /// pool is headed to another job, never home. Zero-alloc.
    #[must_use]
    pub fn offers_no_job_pool(&self, keys: &[u32]) -> bool {
        self.populated
            && !keys
                .iter()
                .any(|&k| matches!(self.role(k), PoolRole::JobOnly | PoolRole::Mixed))
    }

    /// Groups observed for `(dir, wealth)`.
    #[must_use]
    pub fn groups(&self, dir: TripDirection, wealth: Wealth) -> &[PoolGroup] {
        let s = group_slot(dir, wealth);
        &self.groups[s][..usize::from(self.group_len[s])]
    }

    /// Observed group count per wealth tier for `dir`.
    #[must_use]
    pub fn group_counts(&self, dir: TripDirection) -> [u8; 3] {
        Wealth::ALL.map(|w| self.group_len[group_slot(dir, w)])
    }

    /// Records `g` for `(dir, wealth)`: `true` (and marks the topology
    /// dirty, so the roster rebuilds) when it is new. Groups past
    /// [`MAX_POOL_GROUPS`] are counted and dropped. Zero-alloc.
    pub fn record_group(&mut self, dir: TripDirection, wealth: Wealth, g: &PoolGroup) -> bool {
        self.record_group_relevant(dir, wealth, g, true)
    }

    /// [`Self::record_group`]; a new group only marks the topology dirty
    /// (and bumps [`Self::learned`]) when `relevant` (the roster has
    /// source units of that `(dir, wealth)`), otherwise it is just
    /// remembered for the next build. Zero-alloc.
    pub fn record_group_relevant(
        &mut self,
        dir: TripDirection,
        wealth: Wealth,
        g: &PoolGroup,
        relevant: bool,
    ) -> bool {
        if g.is_empty() {
            return false;
        }
        let s = group_slot(dir, wealth);
        let n = usize::from(self.group_len[s]);
        if self.groups[s][..n].contains(g) {
            return false;
        }
        if n >= MAX_POOL_GROUPS {
            self.groups_dropped = self.groups_dropped.saturating_add(1);
            return false;
        }
        self.groups[s][n] = *g;
        self.group_len[s] += 1;
        if relevant {
            self.dirty = true;
            self.learned = self.learned.wrapping_add(1);
        }
        true
    }

    /// Monotonic count of new groups that asked for a rebuild.
    #[must_use]
    pub fn learned(&self) -> u32 {
        self.learned
    }

    /// New groups dropped because their slot was full.
    #[must_use]
    pub fn groups_dropped(&self) -> u32 {
        self.groups_dropped
    }

    /// `true` once a new group was recorded since the last roster build.
    #[must_use]
    pub fn is_dirty(&self) -> bool {
        self.dirty
    }

    /// Clears the dirty flag (roster rebuilt).
    pub fn clear_dirty(&mut self) {
        self.dirty = false;
    }

    /// Forgets every role and group (city reload). Zero-alloc.
    pub fn reset(&mut self) {
        self.roles.fill(PoolRole::Unknown);
        self.populated = false;
        self.counts = PoolRoleCounts::default();
        self.groups = [[PoolGroup::EMPTY; MAX_POOL_GROUPS]; N_GROUP_SLOTS];
        self.group_len = [0; N_GROUP_SLOTS];
        self.groups_dropped = 0;
        self.dirty = false;
        self.roles_stale = false;
        self.stale_marks = 0;
        self.promoted = 0;
    }
}

/// One bounded `PoolMismatch` diagnostic (first [`MAX_MISMATCH_DIAGS`] per
/// roster build), drained by the main thread into the runtime log.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PoolMismatchDiag {
    /// Trip direction.
    pub direction: TripDirection,
    /// Trip wealth tier.
    pub wealth: Wealth,
    /// Source unit (`trans + 0x08`).
    pub source_unit: u32,
    cands: [u32; MAX_GROUP_POOLS],
    n_cands: u8,
    bind_pools: [u32; MAX_GROUP_POOLS],
    n_bind: u8,
}

impl PoolMismatchDiag {
    const EMPTY: Self = Self {
        direction: TripDirection::Outbound,
        wealth: Wealth::W1,
        source_unit: u32::MAX,
        cands: [POOL_KEY_ANY; MAX_GROUP_POOLS],
        n_cands: 0,
        bind_pools: [POOL_KEY_ANY; MAX_GROUP_POOLS],
        n_bind: 0,
    };

    /// The trip's candidate keys (`rec92 + 0xc`, first eight, in order).
    #[must_use]
    pub fn cands(&self) -> &[u32] {
        &self.cands[..usize::from(self.n_cands)]
    }

    /// Distinct pool keys of the source's live bindings (first eight).
    #[must_use]
    pub fn bind_pools(&self) -> &[u32] {
        &self.bind_pools[..usize::from(self.n_bind)]
    }
}

// ---------------------------------------------------------------------------
// Per-transaction active trip side table (TripPinTable).

/// Active destination pin for one car transaction (`trans_idx`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TripPin {
    /// Transaction creation tick (`trans + 0xc0`) or generation stamp
    /// (`[sim + 0x165c]`) used to detect recycled transaction slots.
    pub stamp: u32,
    /// Origin building unit index (`trans + 0x08`).
    pub source_unit: u32,
    /// Pinned destination building unit index.
    pub dest_unit: u32,
    /// Pinned destination waypoint ID (`wpId`).
    pub target_wp: u32,
    /// Pinned destination road half-edge (`link * 2 | dir`).
    pub target_link_end: i32,
    /// Wealth tier index (`0 = W1`, `1 = W2`, `2 = W3`).
    pub wealth: u8,
    /// `true` for evening return-home trips (`job -> home`), `false` for outbound.
    pub is_return_trip: bool,
    /// `true` while this slot holds an active pin.
    pub active: bool,
    /// The trip's serving pool (`rec92 + 0x30` once vanilla `SelectKey`
    /// took it; [`POOL_KEY_ANY`] = unchecked, legacy roster). A trip whose
    /// live `rec92 + 0x30` no longer equals it was re-targeted by the
    /// engine (19:00 shift-close `59 -> 1049`, `DoRedirect`): the pin is
    /// dropped at its next use or sweep.
    pub pool_key: u32,
    /// Consecutive stuck re-plans (stopped, stuck timer expired) whose
    /// `PickNext` result was left to vanilla; the pin is dropped at
    /// [`MAX_PIN_STUCK_SKIPS`] (or at once past [`STUCK_DROP_ELAPSED_S`]).
    pub stuck_skips: u8,
}

/// Consecutive stuck re-plans of a pinned trip left to vanilla before the
/// pin is dropped (a jammed pinned vehicle fails open cleanly). `5`: one
/// re-plan per 5 s stuck-timer cycle, so only a multi-cycle jam drops it
/// (at `3`, ordinary 15–20 s red lights dropped 65% of outbound pins).
pub const MAX_PIN_STUCK_SKIPS: u8 = 5;

/// Minimum continuous standstill (`agent + 0x184`, sim seconds; reset to
/// `0.0` on every moving frame at `0x71dbe8`, never by a stuck re-arm) on
/// the stuck-timer re-arm (`+0x180 == 5.0`) before steering yields to
/// vanilla's stuck escape: a single 5 s stop at a short red light stays
/// steered, a `>= 10 s` standstill gets the vanilla escape.
pub const STUCK_SKIP_ELAPSED_S: f32 = 10.0;

/// Continuous standstill (`agent + 0x184`) at which a stuck re-plan also
/// drops the pin: a true multi-cycle jam rather than one normal red light
/// (or [`MAX_PIN_STUCK_SKIPS`] consecutive stuck re-plans, whichever comes
/// first).
pub const STUCK_DROP_ELAPSED_S: f32 = 25.0;

impl Default for TripPin {
    fn default() -> Self {
        Self::EMPTY
    }
}

impl TripPin {
    /// Inactive slot.
    pub const EMPTY: Self = Self {
        stamp: 0,
        source_unit: u32::MAX,
        dest_unit: u32::MAX,
        target_wp: u32::MAX,
        target_link_end: -1,
        wealth: 0,
        is_return_trip: false,
        active: false,
        pool_key: POOL_KEY_ANY,
        stuck_skips: 0,
    };

    /// Direction of this pinned trip.
    #[inline]
    #[must_use]
    pub const fn direction(self) -> TripDirection {
        if self.is_return_trip {
            TripDirection::ReturnHome
        } else {
            TripDirection::Outbound
        }
    }
}

/// Result of looking up `trans_idx` in [`TripPinTable`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PinLookup {
    /// Active pin with matching creation stamp.
    Hit(TripPin),
    /// Slot is empty / inactive.
    Empty,
    /// Slot held an active pin for an older transaction (slot was recycled).
    StaleStamp {
        /// Stamp stored in the table.
        stored: u32,
        /// Stamp of the live transaction.
        expected: u32,
    },
    /// `trans_idx` exceeds the fixed table capacity (fail open to vanilla).
    OutOfBounds,
}

/// Fixed-capacity per-transaction side table indexed by `trans_idx`.
///
/// Strictly bounds-checked (§29.3: the engine's transaction vector at
/// `sim + 0x164c` can grow dynamically) and stamped with creation tick /
/// generation to prevent stale-slot collisions when slots are recycled.
#[derive(Debug)]
pub struct TripPinTable {
    slots: Box<[TripPin]>,
    active_count: u32,
}

impl TripPinTable {
    /// Pre-allocates `capacity` inactive slots once.
    #[must_use]
    pub fn new(capacity: usize) -> Self {
        Self {
            slots: vec![TripPin::EMPTY; capacity.max(1)].into_boxed_slice(),
            active_count: 0,
        }
    }

    /// Fixed slot capacity.
    #[inline]
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.slots.len()
    }

    /// Number of currently active pins.
    #[inline]
    #[must_use]
    pub fn active_count(&self) -> u32 {
        self.active_count
    }

    /// Stores `pin` at `trans_idx`. Returns `false` if `trans_idx` is out of bounds.
    #[inline]
    pub fn set(&mut self, trans_idx: u32, mut pin: TripPin) -> bool {
        let Some(slot) = self.slots.get_mut(trans_idx as usize) else {
            return false;
        };
        let was_active = slot.active;
        pin.active = true;
        *slot = pin;
        if !was_active {
            self.active_count = self.active_count.saturating_add(1);
        }
        true
    }

    /// Looks up `trans_idx` and verifies its stamp equals `expected_stamp`.
    #[inline]
    #[must_use]
    pub fn get(&self, trans_idx: u32, expected_stamp: u32) -> PinLookup {
        let Some(&slot) = self.slots.get(trans_idx as usize) else {
            return PinLookup::OutOfBounds;
        };
        if !slot.active {
            return PinLookup::Empty;
        }
        if slot.stamp != expected_stamp {
            return PinLookup::StaleStamp {
                stored: slot.stamp,
                expected: expected_stamp,
            };
        }
        PinLookup::Hit(slot)
    }

    /// Clears `trans_idx` if active. Returns `true` if a pin was cleared.
    #[inline]
    pub fn clear(&mut self, trans_idx: u32) -> bool {
        let Some(slot) = self.slots.get_mut(trans_idx as usize) else {
            return false;
        };
        if slot.active {
            *slot = TripPin::EMPTY;
            self.active_count = self.active_count.saturating_sub(1);
            true
        } else {
            false
        }
    }

    /// Clears every slot (save/load or city reload; §29.3). Zero-alloc.
    pub fn clear_all(&mut self) {
        self.slots.fill(TripPin::EMPTY);
        self.active_count = 0;
    }

    /// Mutable active pin of `trans_idx` with stamp `stamp`.
    #[inline]
    fn hit_mut(&mut self, trans_idx: u32, stamp: u32) -> Option<&mut TripPin> {
        self.slots
            .get_mut(trans_idx as usize)
            .filter(|p| p.active && p.stamp == stamp)
    }

    /// Clears every active pin for which `keep(trans_idx, &pin)` is `false`
    /// (stops once every active pin was visited). Returns how many were
    /// cleared. Zero-alloc.
    pub fn retain(&mut self, mut keep: impl FnMut(u32, &TripPin) -> bool) -> u32 {
        let mut left = self.active_count;
        let mut cleared = 0u32;
        for (i, slot) in self.slots.iter_mut().enumerate() {
            if left == 0 {
                break;
            }
            if !slot.active {
                continue;
            }
            left -= 1;
            if !keep(i as u32, slot) {
                *slot = TripPin::EMPTY;
                cleared += 1;
            }
        }
        self.active_count = self.active_count.saturating_sub(cleared);
        cleared
    }
}

// ---------------------------------------------------------------------------
// Zero-alloc per-target reverse shortest-path tree cache (TargetRouteCache).

/// Fixed-capacity binary min-heap of `(cost_ds, edge_slot)` for zero-alloc
/// reverse Dijkstra.
#[derive(Debug)]
struct FixedMinHeap {
    buf: Box<[(u32, u32)]>,
    len: usize,
}

impl FixedMinHeap {
    fn new(capacity: usize) -> Self {
        Self {
            buf: vec![(0, 0); capacity.max(1)].into_boxed_slice(),
            len: 0,
        }
    }

    #[inline]
    fn clear(&mut self) {
        self.len = 0;
    }

    #[inline]
    fn push(&mut self, item: (u32, u32)) {
        if self.len >= self.buf.len() {
            return;
        }
        let mut i = self.len;
        self.buf[i] = item;
        self.len += 1;
        while i > 0 {
            let parent = (i - 1) / 2;
            if self.buf[i] < self.buf[parent] {
                self.buf.swap(i, parent);
                i = parent;
            } else {
                break;
            }
        }
    }

    #[inline]
    fn pop(&mut self) -> Option<(u32, u32)> {
        if self.len == 0 {
            return None;
        }
        let top = self.buf[0];
        self.len -= 1;
        if self.len > 0 {
            self.buf[0] = self.buf[self.len];
            let mut i = 0;
            loop {
                let left = 2 * i + 1;
                if left >= self.len {
                    break;
                }
                let right = left + 1;
                let smallest = if right < self.len && self.buf[right] < self.buf[left] {
                    right
                } else {
                    left
                };
                if self.buf[smallest] < self.buf[i] {
                    self.buf.swap(i, smallest);
                    i = smallest;
                } else {
                    break;
                }
            }
        }
        Some(top)
    }
}

#[derive(Debug)]
struct RouteCacheEntry {
    target_link_end: i32,
    last_used: u64,
    /// [`TargetRouteCache::cost_epoch`] the field was computed under.
    epoch: u64,
    valid: bool,
    /// Indexed by `RoadGraph` edge slot: live cost (metres-equivalent) from
    /// *entering* that slot (its own cost included) to entering
    /// `target_link_end` (`0` there), `+inf` if unreachable.
    dist: Box<[f32]>,
}

/// Result of querying [`TargetRouteCache::next_hop`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RouteLookup {
    /// Take this next half-edge (`link * 2 | dir`) toward the target.
    NextHop(i32),
    /// Already on the target half-edge (`current_link_end == target_link_end`).
    AtTarget,
    /// Target is unreachable from `current_link_end` (or graph/half-edge unmapped).
    Unreachable,
}

/// Bounded-memory, zero-allocation LRU cache of per-target reverse
/// **distance fields** over the mirrored [`RoadGraph`], priced with the live
/// link costs (`base length + live slot-63 extra`, refreshed on the pricing
/// cadence via [`Self::set_live_extra`] / [`Self::bump_cost_epoch`]).
///
/// Admissibility: only `CAR` turns, never a U-turn (both half-edges of one
/// link; vanilla prices car U-turns at `FLT_MAX`). Each field is
/// recomputed lazily when it lags the cost epoch by
/// [`ROUTE_REFRESH_EPOCHS`]. Every buffer is allocated once in
/// [`Self::new`]: hits, misses, refreshes and evictions never allocate.
#[derive(Debug)]
pub struct TargetRouteCache {
    entries: Box<[RouteCacheEntry]>,
    half_edge_to_slot: Box<[u32]>,
    slot_to_half_edge: Box<[i32]>,
    base_cost: Box<[f32]>,
    extra_cost: Box<[f32]>,
    heap: FixedMinHeap,
    graph_stamp: GraphStamp,
    clock: u64,
    cost_epoch: u64,
    cache_hits: u64,
    cache_misses: u64,
    evictions: u64,
    refreshes: u64,
}

impl TargetRouteCache {
    /// Pre-allocates `cache_slots` distance fields for up to
    /// `max_graph_edges` directed road edges.
    #[must_use]
    pub fn new(cache_slots: usize, max_graph_edges: usize) -> Self {
        let slots = cache_slots.max(1);
        let max_edges = max_graph_edges.max(1);
        let entries: Vec<RouteCacheEntry> = (0..slots)
            .map(|_| RouteCacheEntry {
                target_link_end: -1,
                last_used: 0,
                epoch: 0,
                valid: false,
                dist: vec![f32::INFINITY; max_edges].into_boxed_slice(),
            })
            .collect();
        Self {
            entries: entries.into_boxed_slice(),
            half_edge_to_slot: vec![NO_SLOT; max_edges].into_boxed_slice(),
            slot_to_half_edge: vec![-1i32; max_edges].into_boxed_slice(),
            base_cost: vec![1.0f32; max_edges].into_boxed_slice(),
            extra_cost: vec![0.0f32; max_edges].into_boxed_slice(),
            heap: FixedMinHeap::new(max_edges.saturating_mul(8)),
            graph_stamp: GraphStamp::default(),
            clock: 0,
            cost_epoch: 0,
            cache_hits: 0,
            cache_misses: 0,
            evictions: 0,
            refreshes: 0,
        }
    }

    /// Cache slot count.
    #[must_use]
    pub fn slot_count(&self) -> usize {
        self.entries.len()
    }

    /// Maximum graph edge slots supported.
    #[must_use]
    pub fn max_graph_edges(&self) -> usize {
        self.base_cost.len()
    }

    /// Cumulative route-cache hits.
    #[must_use]
    pub fn cache_hits(&self) -> u64 {
        self.cache_hits
    }

    /// Cumulative route-cache misses (reverse Dijkstra runs on a new target).
    #[must_use]
    pub fn cache_misses(&self) -> u64 {
        self.cache_misses
    }

    /// Cumulative LRU evictions.
    #[must_use]
    pub fn evictions(&self) -> u64 {
        self.evictions
    }

    /// Cumulative congestion refreshes of cached fields.
    #[must_use]
    pub fn refreshes(&self) -> u64 {
        self.refreshes
    }

    /// Current live-cost epoch.
    #[must_use]
    pub fn cost_epoch(&self) -> u64 {
        self.cost_epoch
    }

    /// Drops all cached fields (e.g. after a topology change). Zero-alloc.
    pub fn invalidate_routes(&mut self) {
        for e in &mut self.entries {
            e.valid = false;
        }
    }

    /// Sets the live extra cost (metres, slot-63 penalty) of half-edge `he`.
    /// Non-finite or negative values count as `0`. Zero-alloc.
    #[inline]
    pub fn set_live_extra(&mut self, he: i32, extra_m: f32) {
        let Ok(h) = usize::try_from(he) else { return };
        let Some(&slot) = self.half_edge_to_slot.get(h) else {
            return;
        };
        if let Some(e) = self.extra_cost.get_mut(slot as usize) {
            *e = if extra_m.is_finite() {
                extra_m.max(0.0)
            } else {
                0.0
            };
        }
    }

    /// Marks the live costs changed (pricing cadence): cached fields refresh
    /// lazily on their next lookup. Zero-alloc.
    #[inline]
    pub fn bump_cost_epoch(&mut self) {
        self.cost_epoch = self.cost_epoch.wrapping_add(1);
    }

    /// Live cost of graph slot `s` (base + extra, at least `0.1`).
    #[inline]
    #[must_use]
    pub fn cost_of(&self, s: u32) -> f32 {
        let i = s as usize;
        let c = self.base_cost.get(i).copied().unwrap_or(1.0)
            + self.extra_cost.get(i).copied().unwrap_or(0.0);
        if c.is_finite() { c.max(0.1) } else { 0.1 }
    }

    /// RoadGraph slot of half-edge `he`.
    #[inline]
    #[must_use]
    pub fn slot_of(&self, he: i32) -> Option<u32> {
        let h = usize::try_from(he).ok()?;
        let s = *self.half_edge_to_slot.get(h)?;
        (s != NO_SLOT).then_some(s)
    }

    /// Syncs the bidirectional `half_edge <-> RoadGraph slot` tables and
    /// base lengths from `mirror`. Invalidates cached fields if the
    /// topology stamp changed. Zero-alloc.
    pub fn sync_from_mirror(&mut self, mirror: &RoadMirror) {
        let stamp = mirror.graph().stamp();
        if stamp == self.graph_stamp && stamp.lineage != 0 {
            return;
        }
        self.half_edge_to_slot.fill(NO_SLOT);
        self.slot_to_half_edge.fill(-1);
        self.base_cost.fill(1.0);
        self.extra_cost.fill(0.0);
        let cap = self.base_cost.len();
        let graph = mirror.graph();
        for link in 0..mirror.link_count() {
            for dir in 0..2usize {
                let he = ((link << 1) | (dir as u32)) as usize;
                if he >= cap {
                    continue;
                }
                if let Some(eh) = mirror.edge(link, dir) {
                    let s = eh.slot as usize;
                    if s < cap {
                        self.half_edge_to_slot[he] = eh.slot;
                        self.slot_to_half_edge[s] = he as i32;
                        self.base_cost[s] = mirror
                            .length(link, dir)
                            .filter(|l| l.is_finite() && *l > 0.0)
                            .unwrap_or_else(|| graph.free_flow_ds(eh.slot) as f32);
                    }
                }
            }
        }
        self.invalidate_routes();
        self.graph_stamp = stamp;
    }

    /// Syncs an identity `half_edge == slot` mapping directly from `graph`
    /// (tests, or callers whose half-edges match `RoadGraph` slots); base
    /// cost = free-flow deciseconds. Zero-alloc.
    pub fn sync_identity(&mut self, graph: &RoadGraph) {
        let stamp = graph.stamp();
        if stamp == self.graph_stamp && stamp.lineage != 0 {
            return;
        }
        self.half_edge_to_slot.fill(NO_SLOT);
        self.slot_to_half_edge.fill(-1);
        self.base_cost.fill(1.0);
        self.extra_cost.fill(0.0);
        let n = (graph.slot_count() as usize).min(self.base_cost.len());
        for s in 0..n {
            if graph.is_alive(s as u32) {
                self.half_edge_to_slot[s] = s as u32;
                self.slot_to_half_edge[s] = s as i32;
                self.base_cost[s] = graph.free_flow_ds(s as u32).max(1) as f32;
            }
        }
        self.invalidate_routes();
        self.graph_stamp = stamp;
    }

    /// `true` if the turn `from_slot -> to_slot` exists for cars and is not
    /// a U-turn.
    fn car_turn(&self, graph: &RoadGraph, from_slot: u32, to_slot: u32) -> bool {
        let (Some(&fh), Some(&th)) = (
            self.slot_to_half_edge.get(from_slot as usize),
            self.slot_to_half_edge.get(to_slot as usize),
        ) else {
            return false;
        };
        if fh < 0 || th < 0 || fh >> 1 == th >> 1 {
            return false;
        }
        graph.turns(from_slot).any(|t| {
            graph.turn_target(t) == Some(to_slot) && graph.turn_mask(t).contains(ClassMask::CAR)
        })
    }

    /// Base (free) cost of graph slot `s`: road length only, at least `0.1`.
    #[inline]
    fn base_of(&self, s: u32) -> f32 {
        let c = self.base_cost.get(s as usize).copied().unwrap_or(1.0);
        if c.is_finite() { c.max(0.1) } else { 0.1 }
    }

    /// Reverse Dijkstra from `tgt_slot` into `out` (indexed by slot), on
    /// live costs (`live`) or base road lengths.
    fn compute_field(&mut self, graph: &RoadGraph, tgt_slot: u32, out: &mut [f32], live: bool) {
        let n_slots = (graph.slot_count() as usize)
            .min(self.base_cost.len())
            .min(out.len());
        out.fill(f32::INFINITY);
        self.heap.clear();
        let tgt_u = tgt_slot as usize;
        if tgt_u >= n_slots {
            return;
        }
        out[tgt_u] = 0.0;
        self.heap.push((0, tgt_slot));
        while let Some((bits, u)) = self.heap.pop() {
            let uu = u as usize;
            let d = f32::from_bits(bits);
            if uu >= n_slots || d > out[uu] {
                continue;
            }
            let u_he = self.slot_to_half_edge[uu];
            if u_he < 0 {
                continue;
            }
            for (pred, turn) in graph.predecessors(u) {
                let pu = pred as usize;
                if pu >= n_slots || !graph.is_alive(pred) {
                    continue;
                }
                if !graph.turn_mask(turn).contains(ClassMask::CAR) {
                    continue;
                }
                let p_he = self.slot_to_half_edge[pu];
                // Never a U-turn (both directions of one link).
                if p_he < 0 || p_he >> 1 == u_he >> 1 {
                    continue;
                }
                let nd = d + if live {
                    self.cost_of(pred)
                } else {
                    self.base_of(pred)
                };
                if nd < out[pu] {
                    out[pu] = nd;
                    // Non-negative finite f32 bit patterns order like u32.
                    self.heap.push((nd.to_bits(), pred));
                }
            }
        }
    }

    /// Computes the field toward `target_link_end` into a caller buffer
    /// (does not touch the cache): on live costs, or on base road lengths
    /// (`live = false`, the roster builder's real network distance).
    /// `false` if the target is unmapped or the graph is stale.
    pub fn field_into(
        &mut self,
        graph: &RoadGraph,
        target_link_end: i32,
        out: &mut [f32],
        live: bool,
    ) -> bool {
        if graph.stamp() != self.graph_stamp {
            return false;
        }
        let Some(tgt) = self.slot_of(target_link_end) else {
            return false;
        };
        if !graph.is_alive(tgt) {
            return false;
        }
        self.compute_field(graph, tgt, out, live);
        true
    }

    /// Index of the (fresh) cached field toward `target_link_end`, computing,
    /// refreshing or evicting as needed. Zero-alloc.
    fn ensure_field(&mut self, graph: &RoadGraph, target_link_end: i32) -> Option<usize> {
        if graph.stamp() != self.graph_stamp {
            self.invalidate_routes();
            return None;
        }
        let tgt_slot = self.slot_of(target_link_end)?;
        if !graph.is_alive(tgt_slot) {
            return None;
        }
        self.clock = self.clock.wrapping_add(1);
        let now = self.clock;
        let epoch = self.cost_epoch;
        if let Some(i) = self
            .entries
            .iter()
            .position(|e| e.valid && e.target_link_end == target_link_end)
        {
            self.entries[i].last_used = now;
            if epoch.wrapping_sub(self.entries[i].epoch) < ROUTE_REFRESH_EPOCHS.max(1) {
                self.cache_hits = self.cache_hits.saturating_add(1);
                return Some(i);
            }
            self.refreshes = self.refreshes.saturating_add(1);
            let mut dist = core::mem::take(&mut self.entries[i].dist);
            self.compute_field(graph, tgt_slot, &mut dist, true);
            let e = &mut self.entries[i];
            e.dist = dist;
            e.epoch = epoch;
            return Some(i);
        }
        self.cache_misses = self.cache_misses.saturating_add(1);
        let mut victim = 0usize;
        let mut best_lru = u64::MAX;
        for (i, e) in self.entries.iter().enumerate() {
            if !e.valid {
                victim = i;
                break;
            }
            if e.last_used < best_lru {
                best_lru = e.last_used;
                victim = i;
            }
        }
        if self.entries[victim].valid {
            self.evictions = self.evictions.saturating_add(1);
        }
        let mut dist = core::mem::take(&mut self.entries[victim].dist);
        self.compute_field(graph, tgt_slot, &mut dist, true);
        let e = &mut self.entries[victim];
        e.dist = dist;
        e.target_link_end = target_link_end;
        e.last_used = now;
        e.epoch = epoch;
        e.valid = true;
        Some(victim)
    }

    /// Live remaining cost from **entering** `from_link_end` to
    /// `target_link_end` (the cached reverse field; `+inf` when unknown or
    /// unreachable). Zero-alloc.
    pub fn field_cost(
        &mut self,
        from_link_end: i32,
        target_link_end: i32,
        graph: &RoadGraph,
    ) -> f32 {
        if from_link_end < 0 || target_link_end < 0 {
            return f32::INFINITY;
        }
        let Some(from) = self.slot_of(from_link_end) else {
            return f32::INFINITY;
        };
        match self.ensure_field(graph, target_link_end) {
            Some(i) => self.entries[i]
                .dist
                .get(from as usize)
                .copied()
                .unwrap_or(f32::INFINITY),
            None => f32::INFINITY,
        }
    }

    /// Target-field cost of taking candidate `cand_link_end` from
    /// `current_link_end` toward `target_link_end`: the live remaining cost
    /// from entering the candidate (its own length + live extra included).
    /// `+inf` for a U-turn, a non-car / missing turn, or an unreachable
    /// target. Zero-alloc.
    pub fn target_cost(
        &mut self,
        current_link_end: i32,
        cand_link_end: i32,
        target_link_end: i32,
        graph: &RoadGraph,
    ) -> f32 {
        if current_link_end < 0 || cand_link_end < 0 || target_link_end < 0 {
            return f32::INFINITY;
        }
        if cand_link_end >> 1 == current_link_end >> 1 {
            return f32::INFINITY;
        }
        let (Some(cur), Some(cand)) = (self.slot_of(current_link_end), self.slot_of(cand_link_end))
        else {
            return f32::INFINITY;
        };
        if !self.car_turn(graph, cur, cand) {
            return f32::INFINITY;
        }
        match self.ensure_field(graph, target_link_end) {
            Some(i) => self.entries[i]
                .dist
                .get(cand as usize)
                .copied()
                .unwrap_or(f32::INFINITY),
            None => f32::INFINITY,
        }
    }

    /// Looks up the next half-edge from `current_link_end` toward
    /// `target_link_end` on `graph`: the car-admissible, non-U-turn
    /// successor minimising the live target field. Zero-alloc.
    pub fn next_hop(
        &mut self,
        current_link_end: i32,
        target_link_end: i32,
        graph: &RoadGraph,
    ) -> RouteLookup {
        if current_link_end < 0 || target_link_end < 0 {
            return RouteLookup::Unreachable;
        }
        if graph.stamp() != self.graph_stamp {
            self.invalidate_routes();
            return RouteLookup::Unreachable;
        }
        if current_link_end == target_link_end {
            return RouteLookup::AtTarget;
        }
        let Some(cur) = self.slot_of(current_link_end) else {
            return RouteLookup::Unreachable;
        };
        if !graph.is_alive(cur) {
            return RouteLookup::Unreachable;
        }
        let Some(i) = self.ensure_field(graph, target_link_end) else {
            return RouteLookup::Unreachable;
        };
        let mut best: Option<(f32, i32)> = None;
        for t in graph.turns(cur) {
            let Some(succ) = graph.turn_target(t) else {
                continue;
            };
            if !graph.turn_mask(t).contains(ClassMask::CAR) || !graph.is_alive(succ) {
                continue;
            }
            let Some(&he) = self.slot_to_half_edge.get(succ as usize) else {
                continue;
            };
            if he < 0 || he >> 1 == current_link_end >> 1 {
                continue;
            }
            let d = self.entries[i]
                .dist
                .get(succ as usize)
                .copied()
                .unwrap_or(f32::INFINITY);
            if d.is_finite() && best.is_none_or(|(bd, bh)| d < bd || (d == bd && he < bh)) {
                best = Some((d, he));
            }
        }
        match best {
            Some((_, he)) => RouteLookup::NextHop(he),
            None => RouteLookup::Unreachable,
        }
    }
}

// ---------------------------------------------------------------------------
// Capacity oracle & hook request/decision types.

/// Live waypoint spare-capacity oracle (`cap - occ` from `wp + 0xc` and
/// `veh + 0x64` occupancy map).
pub trait WaypointCapacity {
    /// Returns remaining spare capacity (`cap.saturating_sub(occ)`) for
    /// `(target_wp, target_link_end)`, or `None` if unreadable / missing.
    fn spare_capacity(&mut self, target_wp: u32, target_link_end: i32) -> Option<u32>;
}

impl<F> WaypointCapacity for F
where
    F: FnMut(u32, i32) -> Option<u32>,
{
    #[inline]
    fn spare_capacity(&mut self, target_wp: u32, target_link_end: i32) -> Option<u32> {
        self(target_wp, target_link_end)
    }
}

/// Inputs to [`OdPersistController::on_car_spawn`] (`SelectKey` wrapper at
/// `0x72a5d8` / `0x72a645`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpawnRequest {
    /// Engine transaction index (index into `TripPinTable`).
    pub trans_idx: u32,
    /// Creation tick (`trans + 0xc0`) or generation stamp.
    pub created_tick: u32,
    /// Source building unit index (`trans + 0x08`).
    pub source_unit: u32,
    /// Cargo resource ID carried by the trip.
    pub cargo_id: u16,
}

/// Outcome of [`OdPersistController::on_car_spawn`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpawnDecision {
    /// Feature disabled or non-car vehicle: vanilla only.
    Bypassed,
    /// Trip pinned to its persistent outbound or return-home destination.
    Pinned(TripPin),
    /// Assigned destination is currently full (`cap - occ == 0`): failed open
    /// to vanilla for this trip only (§29.3 risk #1; fullness is transient,
    /// the binding stays live).
    FullTargetFallback {
        /// Full destination unit.
        dest_unit: u32,
        /// Full destination waypoint.
        target_wp: u32,
    },
    /// Assigned destination was bulldozed: failed open to vanilla and flagged
    /// binding stale for re-match.
    BulldozedFallback {
        /// Bulldozed destination unit.
        dest_unit: u32,
    },
    /// Unmanaged cargo ID or unit has no live persistent binding: vanilla.
    Unmapped,
    /// The unit's live bindings have no target waypoint in the trip's
    /// predicted active pool (`rec92 + 0x30`): vanilla (pinning would make
    /// the car look for a stop its pool never lists).
    PoolMismatch,
    /// `trans_idx` exceeds [`TripPinTable`] capacity: failed open to vanilla.
    OutOfBounds,
    /// Memory read or oracle failure: failed open to vanilla.
    Error,
}

/// A pin [`OdPersistController::plan_car_spawn_in_pools`] decided but has
/// not committed yet ([`OdPersistController::commit_spawn`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpawnPlan {
    /// Transaction to pin.
    pub trans_idx: u32,
    /// Binding direction.
    pub direction: TripDirection,
    /// Binding index (per-shift quota).
    pub bind_idx: usize,
    /// The pin.
    pub pin: TripPin,
    /// The binding's network detour (shadow telemetry).
    pub detour_m: u32,
}

/// Inputs to [`OdPersistController::on_reserve_stops`] (`ReserveStops 0x726cc0`
/// wrapper).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReserveStopsRequest {
    /// Engine transaction index.
    pub trans_idx: u32,
    /// Creation tick (`trans + 0xc0`) or generation stamp.
    pub created_tick: u32,
    /// Candidate road link index.
    pub link: u32,
    /// Candidate direction (`0` or `1`).
    pub dir: u32,
    /// Optional specific waypoint being tested on `(link, dir)`.
    /// When `Some(wp)`, only `wp == pin.target_wp` is allowed.
    pub candidate_wp: Option<u32>,
}

impl ReserveStopsRequest {
    /// Encodes `(link, dir)` as half-edge `link * 2 | dir`, or `None` if invalid.
    #[inline]
    #[must_use]
    pub fn link_end(&self) -> Option<i32> {
        if self.dir > 1 || self.link > 0x3fff {
            return None;
        }
        i32::try_from((self.link << 1) | self.dir).ok()
    }
}

/// Inputs to [`OdPersistController::on_scan_stop`] (`ScanStop 0x724b30`
/// wrapper at its four `E8` sites inside `ReserveStops`, §33.1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScanStopRequest {
    /// Engine transaction index of the scanning agent.
    pub trans_idx: u32,
    /// Creation tick (`trans + 0xc0`).
    pub created_tick: u32,
    /// The stop-list entry's waypoint (`entry + 4`, `i32 wpId`).
    pub candidate_wp: i32,
}

/// Outcome of [`OdPersistController::on_reserve_stops`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReserveDecision {
    /// Unflagged, stale, OOB, or disabled trip: run vanilla `0x726cc0` unchanged.
    PassThroughVanilla,
    /// Pinned trip querying a non-target link-end or non-target waypoint:
    /// hook must return [`RESERVE_STOPS_NONE`] (`-1.0f`) without calling vanilla.
    RejectOtherStop,
    /// Pinned trip reached its assigned target link-end/waypoint with spare
    /// capacity: allow native `0x726cc0` restricted to `target_wp`.
    AllowTarget {
        /// Assigned destination waypoint ID.
        target_wp: u32,
        /// Assigned destination half-edge (`link * 2 | dir`).
        target_link_end: i32,
    },
    /// Pinned target filled up or vanished before arrival: pin cleared
    /// (binding marked stale only if bulldozed), fail open to vanilla
    /// `0x726cc0`.
    TargetFullFallback,
}

impl ReserveDecision {
    /// Returns `Some(-1.0f32)` when the `ReserveStops` wrapper should short-circuit
    /// and reject this stop, or `None` when native `0x726cc0` should run.
    #[inline]
    #[must_use]
    pub const fn vanilla_return_override(self) -> Option<f32> {
        match self {
            Self::RejectOtherStop => Some(RESERVE_STOPS_NONE),
            Self::PassThroughVanilla | Self::AllowTarget { .. } | Self::TargetFullFallback => None,
        }
    }
}

/// Outcome of [`OdPersistController::next_hop_for_pinned`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SteerDecision {
    /// Feature disabled: vanilla pool routing.
    Bypassed,
    /// Unflagged, stale, or OOB trip: vanilla pool routing.
    PassThroughVanilla,
    /// Steer the pinned car into `next_link_end` (`link * 2 | dir`).
    Steer {
        /// Next road half-edge on the shortest path to `target_link_end`.
        next_link_end: i32,
        /// Assigned destination waypoint ID.
        target_wp: u32,
        /// Assigned destination half-edge.
        target_link_end: i32,
    },
    /// Car is already on its assigned destination half-edge.
    AtTarget {
        /// Assigned destination waypoint ID.
        target_wp: u32,
        /// Assigned destination half-edge.
        target_link_end: i32,
    },
    /// Target is currently unreachable on the mirrored graph: fail open to vanilla.
    Unreachable,
}

// ---------------------------------------------------------------------------
// Telemetry: atomic OdStats & #[repr(C, packed(4))] Sc13OdStatus.

/// Lock-free atomic hot-path counters for Phase 3c OD persistence.
#[derive(Debug, Default)]
pub struct OdStats {
    spawns_seen: AtomicU64,
    outbound_pinned: AtomicU64,
    return_home_pinned: AtomicU64,
    reserve_matched: AtomicU64,
    reserve_filtered: AtomicU64,
    steer_hits: AtomicU64,
    full_target_fallbacks: AtomicU64,
    stale_or_unmapped: AtomicU64,
    oob_trans_idx: AtomicU64,
    errors: AtomicU64,
    panics: AtomicU64,
    shadow_pinned: AtomicU64,
    shadow_detour_sum_m: AtomicU64,
    shadow_detour_count: AtomicU64,
    shadow_pool_mismatch: AtomicU64,
    shadow_full_target: AtomicU64,
    pool_mismatch: AtomicU64,
    pick_overrides: AtomicU64,
    pick_kept: AtomicU64,
    pin_unreachable: AtomicU64,
    frame_mismatch: AtomicU64,
    reject_budget_drops: AtomicU64,
    retarget_drops: AtomicU64,
    sweep_clears: AtomicU64,
    stuck_skips: AtomicU64,
    stuck_drops: AtomicU64,
    steer_busy: AtomicU64,
}

/// Plain snapshot copy of [`OdStats`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OdStatsSnapshot {
    /// Total car-spawn hook invocations seen while enabled.
    pub spawns_seen: u64,
    /// Outbound (`home -> job`) trips pinned.
    pub outbound_pinned: u64,
    /// Return-home (`job -> home`) trips pinned.
    pub return_home_pinned: u64,
    /// `ReserveStops` calls matched to a pinned target.
    pub reserve_matched: u64,
    /// `ReserveStops` calls rejected (`-1.0f`) because they were not the pinned target.
    pub reserve_filtered: u64,
    /// Per-target next-hop steering lookups served for pinned cars.
    pub steer_hits: u64,
    /// Fail-open fallbacks because the pinned target had `cap - occ == 0`.
    pub full_target_fallbacks: u64,
    /// Unmapped cargo/units, bulldozed bindings, or stale-stamp recycled slots.
    pub stale_or_unmapped: u64,
    /// Out-of-bounds `trans_idx` rejected safely (fail open).
    pub oob_trans_idx: u64,
    /// Memory read or capacity-oracle validation errors.
    pub errors: u64,
    /// Panics caught inside hook barriers.
    pub panics: u64,
    /// Shadow mode: trips that would have been pinned.
    pub shadow_pinned: u64,
    /// Shadow mode: sum of the pinned bindings' network detour (metres).
    pub shadow_detour_sum_m: u64,
    /// Shadow mode: pins contributing to [`Self::shadow_detour_sum_m`].
    pub shadow_detour_count: u64,
    /// Shadow mode: bindings whose target has no waypoint in the trip's
    /// predicted active pool (`rec92 + 0x30`).
    pub shadow_pool_mismatch: u64,
    /// Shadow mode: assigned targets observed full at spawn.
    pub shadow_full_target: u64,
    /// Any mode: pool mismatches (failed open).
    pub pool_mismatch: u64,
    /// `PickNext` results replaced by the target-field choice.
    pub pick_overrides: u64,
    /// `PickNext` results already on the target field (kept).
    pub pick_kept: u64,
    /// Pins dropped because the target became unreachable.
    pub pin_unreachable: u64,
    /// `FillSlot` frame cross-checks that failed (vanilla ran).
    pub frame_mismatch: u64,
    /// Pins dropped after [`MAX_PIN_REJECT_LINKS`] distinct links.
    pub reject_budget_drops: u64,
    /// Pins dropped because the engine re-targeted the trip mid-way
    /// (`rec92 + 0x30` != the pin's serving pool: 19:00 shift close
    /// `59 -> 1049`, `DoRedirect`). Log only (not in `Sc13OdStatus`).
    pub retarget_drops: u64,
    /// Pins cleared by the main-thread sweep (finished / recycled /
    /// re-targeted trips). Log only.
    pub sweep_clears: u64,
    /// `PickNext` calls of a pinned, stuck (stopped, timer expired) trip
    /// left to vanilla's stuck escape. Log only.
    pub stuck_skips: u64,
    /// Pins dropped after [`MAX_PIN_STUCK_SKIPS`] stuck re-plans or a
    /// `>= STUCK_DROP_ELAPSED_S` standstill. Log only.
    pub stuck_drops: u64,
    /// `pinned_costs` calls that found the state lock busy (failed open to
    /// v4.2b hysteresis on pool `g`). Log only.
    pub steer_busy: u64,
}

impl OdStats {
    /// Zeroed counters (`const`-constructible).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            spawns_seen: AtomicU64::new(0),
            outbound_pinned: AtomicU64::new(0),
            return_home_pinned: AtomicU64::new(0),
            reserve_matched: AtomicU64::new(0),
            reserve_filtered: AtomicU64::new(0),
            steer_hits: AtomicU64::new(0),
            full_target_fallbacks: AtomicU64::new(0),
            stale_or_unmapped: AtomicU64::new(0),
            oob_trans_idx: AtomicU64::new(0),
            errors: AtomicU64::new(0),
            panics: AtomicU64::new(0),
            shadow_pinned: AtomicU64::new(0),
            shadow_detour_sum_m: AtomicU64::new(0),
            shadow_detour_count: AtomicU64::new(0),
            shadow_pool_mismatch: AtomicU64::new(0),
            shadow_full_target: AtomicU64::new(0),
            pool_mismatch: AtomicU64::new(0),
            pick_overrides: AtomicU64::new(0),
            pick_kept: AtomicU64::new(0),
            pin_unreachable: AtomicU64::new(0),
            frame_mismatch: AtomicU64::new(0),
            reject_budget_drops: AtomicU64::new(0),
            retarget_drops: AtomicU64::new(0),
            sweep_clears: AtomicU64::new(0),
            stuck_skips: AtomicU64::new(0),
            stuck_drops: AtomicU64::new(0),
            steer_busy: AtomicU64::new(0),
        }
    }

    #[inline]
    fn bump(c: &AtomicU64) {
        c.fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    fn add(c: &AtomicU64, v: u64) {
        c.fetch_add(v, Ordering::Relaxed);
    }

    /// Zeroes every counter (a new `SdAdmit` session). Zero-alloc.
    pub fn reset(&self) {
        for c in [
            &self.spawns_seen,
            &self.outbound_pinned,
            &self.return_home_pinned,
            &self.reserve_matched,
            &self.reserve_filtered,
            &self.steer_hits,
            &self.full_target_fallbacks,
            &self.stale_or_unmapped,
            &self.oob_trans_idx,
            &self.errors,
            &self.panics,
            &self.shadow_pinned,
            &self.shadow_detour_sum_m,
            &self.shadow_detour_count,
            &self.shadow_pool_mismatch,
            &self.shadow_full_target,
            &self.pool_mismatch,
            &self.pick_overrides,
            &self.pick_kept,
            &self.pin_unreachable,
            &self.frame_mismatch,
            &self.reject_budget_drops,
            &self.retarget_drops,
            &self.sweep_clears,
            &self.stuck_skips,
            &self.stuck_drops,
            &self.steer_busy,
        ] {
            c.store(0, Ordering::Relaxed);
        }
    }

    /// Records a caught panic inside a live hook barrier.
    #[inline]
    pub fn record_panic(&self) {
        Self::bump(&self.panics);
    }

    /// Records a failed `FillSlot` frame cross-check.
    #[inline]
    pub fn record_frame_mismatch(&self) {
        Self::bump(&self.frame_mismatch);
    }

    /// Records a `pinned_costs` call that found the state lock busy.
    #[inline]
    pub fn record_steer_busy(&self) {
        Self::bump(&self.steer_busy);
    }

    /// Reads a snapshot of all counters.
    #[must_use]
    pub fn snapshot(&self) -> OdStatsSnapshot {
        let l = |c: &AtomicU64| c.load(Ordering::Relaxed);
        OdStatsSnapshot {
            spawns_seen: l(&self.spawns_seen),
            outbound_pinned: l(&self.outbound_pinned),
            return_home_pinned: l(&self.return_home_pinned),
            reserve_matched: l(&self.reserve_matched),
            reserve_filtered: l(&self.reserve_filtered),
            steer_hits: l(&self.steer_hits),
            full_target_fallbacks: l(&self.full_target_fallbacks),
            stale_or_unmapped: l(&self.stale_or_unmapped),
            oob_trans_idx: l(&self.oob_trans_idx),
            errors: l(&self.errors),
            panics: l(&self.panics),
            shadow_pinned: l(&self.shadow_pinned),
            shadow_detour_sum_m: l(&self.shadow_detour_sum_m),
            shadow_detour_count: l(&self.shadow_detour_count),
            shadow_pool_mismatch: l(&self.shadow_pool_mismatch),
            shadow_full_target: l(&self.shadow_full_target),
            pool_mismatch: l(&self.pool_mismatch),
            pick_overrides: l(&self.pick_overrides),
            pick_kept: l(&self.pick_kept),
            pin_unreachable: l(&self.pin_unreachable),
            frame_mismatch: l(&self.frame_mismatch),
            reject_budget_drops: l(&self.reject_budget_drops),
            retarget_drops: l(&self.retarget_drops),
            sweep_clears: l(&self.sweep_clears),
            stuck_skips: l(&self.stuck_skips),
            stuck_drops: l(&self.stuck_drops),
            steer_busy: l(&self.steer_busy),
        }
    }
}

/// `SelectKey` trace lines kept per roster build ([`SkTrace`]; commuter
/// events only, see [`SkExit::traced`]).
pub const SK_TRACE_LEN: usize = 16;

/// Return-trip `SelectKey` trace lines kept per roster build: calls whose
/// cargo carries a return marker (`cargo_flags & 0x0c`) or whose source is
/// a roster workplace, **whatever** their exit (unclassified included), so
/// evening return candidates are traced even after the main ring filled
/// with the 01:00–03:00 outbound wave.
pub const RET_TRACE_LEN: usize = 16;

/// [`SkTrace::cargo_flags`] bits of the two return markers (`2116`,
/// `5516`).
pub const SK_CARGO_RETURN_MARKERS: u8 = 0x0c;

/// Where one `SelectKey` pre-hook call ended ([`OdSelectDiag`] partitions
/// every call into exactly one of these).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum SkExit {
    /// Kill switch, disarmed or not configured.
    #[default]
    Disarmed,
    /// The state lock was busy.
    Busy,
    /// No roster bindings yet.
    NoRoster,
    /// Not cartraffic, redirect guard set, free slot or a non-car trip.
    NotCarOrGuard,
    /// No commuter cargo (shoppers, freight, empty).
    NonCommuter,
    /// Commuter cargo from a unit outside the roster role.
    Unclassified,
    /// Offered no purpose-typed target pool (`2677` trips).
    NoTargetGroup,
    /// Source unit has no binding of that direction.
    Unbound,
    /// Engine data failed validation before the controller ran.
    Error,
    /// Reached the controller ([`OdPersistController::plan_car_spawn_in_pools`]).
    Decided,
}

impl SkExit {
    /// Short log name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Disarmed => "disarmed",
            Self::Busy => "busy",
            Self::NoRoster => "no_roster",
            Self::NotCarOrGuard => "not_car_or_guard",
            Self::NonCommuter => "non_commuter",
            Self::Unclassified => "unclassified",
            Self::NoTargetGroup => "no_target_group",
            Self::Unbound => "unbound",
            Self::Error => "error",
            Self::Decided => "decided",
        }
    }

    /// `true` for the commuter outcomes worth a [`SkTrace`] line
    /// ([`Self::Decided`], [`Self::NoTargetGroup`], [`Self::Unbound`]).
    /// Non-commuters, guards and errors are only counted, so the bounded
    /// trace is never spent on them.
    #[must_use]
    pub const fn traced(self) -> bool {
        matches!(self, Self::Decided | Self::NoTargetGroup | Self::Unbound)
    }
}

/// Max candidate keys one [`SkTrace`] keeps.
pub const SK_TRACE_CANDS: usize = 8;

/// One bounded `SelectKey` trace line (first [`SK_TRACE_LEN`] commuter
/// calls per roster build that were decided, offered no target group or
/// unbound; [`SkExit::traced`]), drained into the runtime log.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SkTrace {
    /// Transaction index.
    pub trans_idx: u32,
    /// Source unit (`trans + 0x08`, `u32::MAX` if not read).
    pub src: u32,
    /// Cargo flags: bit 0 `simworkerw`, bit 1 `carw`, bits 2–3 the return
    /// markers, bit 4 a legacy-managed id; bits 5–6 the trip's tier
    /// (`0` = none, `1..=3` = W1..W3).
    pub cargo_flags: u8,
    cands: [u32; SK_TRACE_CANDS],
    roles: [PoolRole; SK_TRACE_CANDS],
    n_cands: u8,
    /// Where the call ended.
    pub exit: SkExit,
    /// The controller's decision (meaningful for [`SkExit::Decided`]).
    pub decision: SpawnDecision,
    /// The pinned binding's network detour (`u32::MAX` unless pinned).
    pub detour_m: u32,
    /// This call found a newly populated pool and marked the roles stale.
    pub roles_stale: bool,
}

impl SkTrace {
    /// Empty line.
    pub const EMPTY: Self = Self {
        trans_idx: u32::MAX,
        src: u32::MAX,
        cargo_flags: 0,
        cands: [POOL_KEY_ANY; SK_TRACE_CANDS],
        roles: [PoolRole::Unknown; SK_TRACE_CANDS],
        n_cands: 0,
        exit: SkExit::Disarmed,
        decision: SpawnDecision::Bypassed,
        detour_m: u32::MAX,
        roles_stale: false,
    };

    /// The trip's candidate keys (`rec92 + 0xc`, first eight).
    #[must_use]
    pub fn cands(&self) -> &[u32] {
        &self.cands[..usize::from(self.n_cands)]
    }

    /// The build-time [`PoolRole`] of each of [`Self::cands`].
    #[must_use]
    pub fn roles(&self) -> &[PoolRole] {
        &self.roles[..usize::from(self.n_cands)]
    }

    /// The pinned target waypoint, if the decision pinned the trip.
    #[must_use]
    pub fn target_wp(&self) -> Option<u32> {
        match self.decision {
            SpawnDecision::Pinned(p) => Some(p.target_wp),
            SpawnDecision::FullTargetFallback { target_wp, .. } => Some(target_wp),
            _ => None,
        }
    }

    fn set_cands(&mut self, keys: &[u32], topo: &PoolTopology) {
        let n = keys.len().min(SK_TRACE_CANDS);
        self.cands[..n].copy_from_slice(&keys[..n]);
        for (r, &k) in self.roles[..n].iter_mut().zip(&keys[..n]) {
            *r = topo.role(k);
        }
        self.n_cands = n as u8;
    }

    fn set_cargo(&mut self, c: &TripCargo) {
        let tier = c
            .worker_tier
            .or(c.car_tier)
            .map_or(0, |w| w.index() as u8 + 1);
        self.cargo_flags = u8::from(c.worker_tier.is_some())
            | (u8::from(c.car_tier.is_some()) << 1)
            | ((c.markers & 0b11) << 2)
            | (u8::from(c.legacy.is_some()) << 4)
            | (tier << 5);
    }
}

/// Lock-free breakdown of [`SkExit::Unclassified`] `SelectKey` calls (log
/// only, no ABI change): why a commuter-cargo trip was not classified.
#[derive(Debug, Default)]
pub struct UnclassifiedDiag {
    wp_with_worker: AtomicU64,
    wp_car_partial_markers: AtomicU64,
    wp_car_both_markers: AtomicU64,
    other: AtomicU64,
}

/// Plain copy of [`UnclassifiedDiag`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UnclassifiedDiagSnapshot {
    /// Workplace origin, cargo has `simworkerw`: a worker leaving a job
    /// for another job (offered a job pool), or one whose homebound trip
    /// could not be confirmed (§36.7: no pool roles, a stale role, or
    /// mismatched `simworkerw` / `carw` tiers).
    pub wp_with_worker: u64,
    /// Workplace origin, `carw` with only 0 or 1 of the two return markers.
    pub wp_car_partial_markers: u64,
    /// Workplace origin, `carw` with both markers (should never be
    /// unclassified: a classifier gap if non-zero).
    pub wp_car_both_markers: u64,
    /// Everything else (shoppers / marker trips from residences, units
    /// outside the roster).
    pub other: u64,
}

impl UnclassifiedDiagSnapshot {
    /// Sum of the four buckets (equals the unclassified exit count).
    #[must_use]
    pub const fn total(&self) -> u64 {
        self.wp_with_worker + self.wp_car_partial_markers + self.wp_car_both_markers + self.other
    }
}

impl UnclassifiedDiag {
    /// Zeroed counters (`const`-constructible).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            wp_with_worker: AtomicU64::new(0),
            wp_car_partial_markers: AtomicU64::new(0),
            wp_car_both_markers: AtomicU64::new(0),
            other: AtomicU64::new(0),
        }
    }

    /// Counts one unclassified call with `cargo` from a source that is
    /// (`wp_origin`) or is not a roster workplace. Zero-alloc.
    pub fn record(&self, cargo: &TripCargo, wp_origin: bool) {
        let c = if !wp_origin {
            &self.other
        } else if cargo.worker_tier.is_some() {
            &self.wp_with_worker
        } else if cargo.car_tier.is_some() && cargo.markers & 0b11 == 0b11 {
            &self.wp_car_both_markers
        } else if cargo.car_tier.is_some() {
            &self.wp_car_partial_markers
        } else {
            &self.other
        };
        c.fetch_add(1, Ordering::Relaxed);
    }

    /// Reads a snapshot.
    #[must_use]
    pub fn snapshot(&self) -> UnclassifiedDiagSnapshot {
        let l = |c: &AtomicU64| c.load(Ordering::Relaxed);
        UnclassifiedDiagSnapshot {
            wp_with_worker: l(&self.wp_with_worker),
            wp_car_partial_markers: l(&self.wp_car_partial_markers),
            wp_car_both_markers: l(&self.wp_car_both_markers),
            other: l(&self.other),
        }
    }

    /// Zeroes every counter.
    pub fn reset(&self) {
        for c in [
            &self.wp_with_worker,
            &self.wp_car_partial_markers,
            &self.wp_car_both_markers,
            &self.other,
        ] {
            c.store(0, Ordering::Relaxed);
        }
    }
}

/// Lock-free `SelectKey` diagnostics (P0-3, zero-alloc): [`Self::sk_calls`]
/// is bumped on **every** pre-hook call and exactly one exit counter per
/// call, so the exits partition all calls (`sk_calls == Σ exits`).
#[derive(Debug, Default)]
pub struct OdSelectDiag {
    sk_calls: AtomicU64,
    exits: [AtomicU64; 10],
    unknown_role_keys: AtomicU64,
    pinned_uturn_kept: AtomicU64,
    swap_writes: AtomicU64,
    swap_write_failures: AtomicU64,
    swap_backs: AtomicU64,
    swap_back_mismatch: AtomicU64,
    spawn_cancels: AtomicU64,
    probe_skips: AtomicU64,
    /// Why [`SkExit::Unclassified`] calls were not classified.
    pub unclassified: UnclassifiedDiag,
}

/// Plain copy of [`OdSelectDiag`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OdSelectDiagSnapshot {
    /// Every `SelectKey` pre-hook call.
    pub sk_calls: u64,
    /// [`SkExit::Disarmed`].
    pub bypass_disarmed: u64,
    /// [`SkExit::Busy`].
    pub bypass_busy: u64,
    /// [`SkExit::NoRoster`].
    pub bypass_no_roster: u64,
    /// [`SkExit::NotCarOrGuard`].
    pub bypass_not_car_or_guard: u64,
    /// [`SkExit::NonCommuter`].
    pub bypass_non_commuter: u64,
    /// [`SkExit::Unclassified`].
    pub bypass_unclassified: u64,
    /// [`SkExit::NoTargetGroup`].
    pub bypass_no_target_group: u64,
    /// [`SkExit::Unbound`].
    pub bypass_unbound: u64,
    /// [`SkExit::Error`].
    pub errors: u64,
    /// [`SkExit::Decided`] (reached the controller).
    pub decided: u64,
    /// Candidate keys of classified commutes whose pool role is unknown
    /// (keys, not calls; not part of the partition).
    pub unknown_role_keys: u64,
    /// Pinned trips whose vanilla `PickNext` hop was a (pending) U-turn and
    /// therefore kept.
    pub pinned_uturn_kept: u64,
    /// `rec92 + 0xc` promotions written.
    pub swap_writes: u64,
    /// Promotions whose write failed (pin skipped, vector preserved).
    pub swap_write_failures: u64,
    /// Promotions swapped back after vanilla `SelectKey`.
    pub swap_backs: u64,
    /// Swap-backs skipped because the vector no longer held our keys.
    pub swap_back_mismatch: u64,
    /// Pins cancelled because vanilla `SelectKey` returned `false`.
    pub spawn_cancels: u64,
    /// `ScanStop` calls of a `reserve == 0` probe (`ReserveStops` slot-88
    /// callers, §36.5 `[R1]`) passed through untouched (not part of the
    /// `SelectKey` partition).
    pub probe_skips: u64,
}

impl OdSelectDiagSnapshot {
    /// Sum of the exit counters (equals [`Self::sk_calls`]).
    #[must_use]
    pub const fn exits_total(&self) -> u64 {
        self.bypass_disarmed
            + self.bypass_busy
            + self.bypass_no_roster
            + self.bypass_not_car_or_guard
            + self.bypass_non_commuter
            + self.bypass_unclassified
            + self.bypass_no_target_group
            + self.bypass_unbound
            + self.errors
            + self.decided
    }
}

impl OdSelectDiag {
    /// Zeroed counters (`const`-constructible).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            sk_calls: AtomicU64::new(0),
            exits: [const { AtomicU64::new(0) }; 10],
            unknown_role_keys: AtomicU64::new(0),
            pinned_uturn_kept: AtomicU64::new(0),
            swap_writes: AtomicU64::new(0),
            swap_write_failures: AtomicU64::new(0),
            swap_backs: AtomicU64::new(0),
            swap_back_mismatch: AtomicU64::new(0),
            spawn_cancels: AtomicU64::new(0),
            probe_skips: AtomicU64::new(0),
            unclassified: UnclassifiedDiag::new(),
        }
    }

    #[inline]
    fn bump(c: &AtomicU64) {
        c.fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    fn exit(&self, e: SkExit) {
        Self::bump(&self.exits[e as usize]);
    }

    /// Zeroes every counter (new session). Zero-alloc.
    pub fn reset(&self) {
        for c in self.exits.iter().chain([
            &self.sk_calls,
            &self.unknown_role_keys,
            &self.pinned_uturn_kept,
            &self.swap_writes,
            &self.swap_write_failures,
            &self.swap_backs,
            &self.swap_back_mismatch,
            &self.spawn_cancels,
            &self.probe_skips,
        ]) {
            c.store(0, Ordering::Relaxed);
        }
        self.unclassified.reset();
    }

    /// Reads a snapshot of all counters.
    #[must_use]
    pub fn snapshot(&self) -> OdSelectDiagSnapshot {
        let l = |c: &AtomicU64| c.load(Ordering::Relaxed);
        let e = |x: SkExit| l(&self.exits[x as usize]);
        OdSelectDiagSnapshot {
            sk_calls: l(&self.sk_calls),
            bypass_disarmed: e(SkExit::Disarmed),
            bypass_busy: e(SkExit::Busy),
            bypass_no_roster: e(SkExit::NoRoster),
            bypass_not_car_or_guard: e(SkExit::NotCarOrGuard),
            bypass_non_commuter: e(SkExit::NonCommuter),
            bypass_unclassified: e(SkExit::Unclassified),
            bypass_no_target_group: e(SkExit::NoTargetGroup),
            bypass_unbound: e(SkExit::Unbound),
            errors: e(SkExit::Error),
            decided: e(SkExit::Decided),
            unknown_role_keys: l(&self.unknown_role_keys),
            pinned_uturn_kept: l(&self.pinned_uturn_kept),
            swap_writes: l(&self.swap_writes),
            swap_write_failures: l(&self.swap_write_failures),
            swap_backs: l(&self.swap_backs),
            swap_back_mismatch: l(&self.swap_back_mismatch),
            spawn_cancels: l(&self.spawn_cancels),
            probe_skips: l(&self.probe_skips),
        }
    }
}

/// Size of the v1 prefix of [`Sc13OdStatus`] (`<6I11Q`).
pub const OD_STATUS_V1_SIZE: usize = 112;

/// Roster gauges reported in [`Sc13OdStatus`] v2.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OdRosterGauges {
    /// Residences in the live roster.
    pub residences: u32,
    /// Workplaces in the live roster.
    pub workplaces: u32,
    /// Waypoints mapped to `(pool, link, end)` by the last build.
    pub wp_mapped: u32,
    /// Live roster builds so far.
    pub builds: u32,
}

/// `Sc13OdStatus` export struct, version 2 (`#[repr(C, packed(4))]`, 232
/// bytes, Python `struct` format `<6I11Q8I11Q`).
///
/// The first [`OD_STATUS_V1_SIZE`] (112) bytes are exactly v1 (`<6I11Q`);
/// callers passing a 112-byte buffer still get v1 (`version = 1`). Every
/// `u64` begins at an 8-byte aligned offset.
#[repr(C, packed(4))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Sc13OdStatus {
    /// Bytes written (232 for v2, 112 for a v1-sized buffer).
    pub size: u32,
    /// Struct version (2; 1 when truncated to the v1 prefix).
    pub version: u32,
    /// 1 while OD persistence is armed.
    pub enabled: u32,
    /// Active [`OdMode`] (`0` = Vanilla+, `1` = Full Overhaul).
    pub mode: u32,
    /// Number of patched hook call sites installed (`SelectKey` +
    /// `ScanStop` + `PickNext`, 0..=10).
    pub installed_sites: u32,
    /// Currently active pins in [`TripPinTable`].
    pub active_pins: u32,
    /// [`OdStatsSnapshot::spawns_seen`].
    pub spawns_seen: u64,
    /// [`OdStatsSnapshot::outbound_pinned`].
    pub outbound_pinned: u64,
    /// [`OdStatsSnapshot::return_home_pinned`].
    pub return_home_pinned: u64,
    /// [`OdStatsSnapshot::reserve_matched`].
    pub reserve_matched: u64,
    /// [`OdStatsSnapshot::reserve_filtered`].
    pub reserve_filtered: u64,
    /// [`OdStatsSnapshot::steer_hits`].
    pub steer_hits: u64,
    /// [`OdStatsSnapshot::full_target_fallbacks`].
    pub full_target_fallbacks: u64,
    /// [`OdStatsSnapshot::stale_or_unmapped`].
    pub stale_or_unmapped: u64,
    /// [`OdStatsSnapshot::oob_trans_idx`].
    pub oob_trans_idx: u64,
    /// [`OdStatsSnapshot::errors`].
    pub errors: u64,
    /// [`OdStatsSnapshot::panics`].
    pub panics: u64,
    // ---- v2 (offset 112) ----
    /// 1 in shadow mode (no filtering, no steering).
    pub shadow: u32,
    /// `FillSlot -> PickNext` steering sites installed (0 or 4).
    pub steering_sites: u32,
    /// [`OdRosterGauges::residences`].
    pub roster_residences: u32,
    /// [`OdRosterGauges::workplaces`].
    pub roster_workplaces: u32,
    /// Outbound bindings in the roster.
    pub roster_outbound: u32,
    /// Return-home bindings in the roster.
    pub roster_return: u32,
    /// [`OdRosterGauges::wp_mapped`].
    pub roster_wp_mapped: u32,
    /// [`OdRosterGauges::builds`].
    pub roster_builds: u32,
    /// [`OdStatsSnapshot::shadow_pinned`].
    pub shadow_pinned: u64,
    /// [`OdStatsSnapshot::shadow_detour_sum_m`].
    pub shadow_detour_sum_m: u64,
    /// [`OdStatsSnapshot::shadow_detour_count`].
    pub shadow_detour_count: u64,
    /// [`OdStatsSnapshot::shadow_pool_mismatch`].
    pub shadow_pool_mismatch: u64,
    /// [`OdStatsSnapshot::shadow_full_target`].
    pub shadow_full_target: u64,
    /// [`OdStatsSnapshot::pool_mismatch`].
    pub pool_mismatch: u64,
    /// [`OdStatsSnapshot::pick_overrides`].
    pub pick_overrides: u64,
    /// [`OdStatsSnapshot::pick_kept`].
    pub pick_kept: u64,
    /// [`OdStatsSnapshot::pin_unreachable`].
    pub pin_unreachable: u64,
    /// [`OdStatsSnapshot::frame_mismatch`].
    pub frame_mismatch: u64,
    /// [`OdStatsSnapshot::reject_budget_drops`].
    pub reject_budget_drops: u64,
}

/// Alias matching the `*StatusV1` naming of the other exports.
pub type OdStatusV1 = Sc13OdStatus;

const _: () = assert!(size_of::<Sc13OdStatus>() == 232);
const _: () = assert!(offset_of!(Sc13OdStatus, spawns_seen) == 24);
const _: () = assert!(offset_of!(Sc13OdStatus, panics) == 104);
const _: () = assert!(offset_of!(Sc13OdStatus, shadow) == OD_STATUS_V1_SIZE);
const _: () = assert!(offset_of!(Sc13OdStatus, shadow_pinned) == 144);
const _: () = assert!(offset_of!(Sc13OdStatus, reject_budget_drops) == 224);

impl Sc13OdStatus {
    /// Captures a status snapshot from `cfg`, `active_pins`, `installed_sites`, and `stats`.
    #[must_use]
    pub fn capture(
        cfg: &OdPersistConfig,
        installed_sites: u32,
        active_pins: u32,
        stats: &OdStats,
    ) -> Self {
        let mut s = Self::from_snapshot(&stats.snapshot());
        s.enabled = u32::from(cfg.enabled);
        s.mode = cfg.mode as u32;
        s.installed_sites = installed_sites;
        s.active_pins = active_pins;
        s.shadow = u32::from(cfg.shadow);
        s
    }

    /// v2 status carrying the counters of `s` (header fields, gauges and
    /// flags zero). Zero-alloc, lock-free.
    #[must_use]
    pub fn from_snapshot(s: &OdStatsSnapshot) -> Self {
        Self {
            size: size_of::<Self>() as u32,
            version: 2,
            enabled: 0,
            mode: 0,
            installed_sites: 0,
            active_pins: 0,
            spawns_seen: s.spawns_seen,
            outbound_pinned: s.outbound_pinned,
            return_home_pinned: s.return_home_pinned,
            reserve_matched: s.reserve_matched,
            reserve_filtered: s.reserve_filtered,
            steer_hits: s.steer_hits,
            full_target_fallbacks: s.full_target_fallbacks,
            stale_or_unmapped: s.stale_or_unmapped,
            oob_trans_idx: s.oob_trans_idx,
            errors: s.errors,
            panics: s.panics,
            shadow: 0,
            steering_sites: 0,
            roster_residences: 0,
            roster_workplaces: 0,
            roster_outbound: 0,
            roster_return: 0,
            roster_wp_mapped: 0,
            roster_builds: 0,
            shadow_pinned: s.shadow_pinned,
            shadow_detour_sum_m: s.shadow_detour_sum_m,
            shadow_detour_count: s.shadow_detour_count,
            shadow_pool_mismatch: s.shadow_pool_mismatch,
            shadow_full_target: s.shadow_full_target,
            pool_mismatch: s.pool_mismatch,
            pick_overrides: s.pick_overrides,
            pick_kept: s.pick_kept,
            pin_unreachable: s.pin_unreachable,
            frame_mismatch: s.frame_mismatch,
            reject_budget_drops: s.reject_budget_drops,
        }
    }

    /// Writes `self` into `out` (at most `out.len()` bytes; `None` if
    /// shorter than the v1 prefix). A v1-sized buffer gets `size = 112`,
    /// `version = 1`. Returns the bytes written.
    #[must_use]
    pub fn write_to(&self, out: &mut [u8]) -> Option<usize> {
        if out.len() < OD_STATUS_V1_SIZE {
            return None;
        }
        let mut v = *self;
        let full = size_of::<Self>();
        let n = out.len().min(full);
        if n < full {
            v.size = OD_STATUS_V1_SIZE as u32;
            v.version = 1;
        }
        // SAFETY: `Self` is `repr(C, packed(4))` plain old data of `full` bytes.
        let bytes = unsafe { core::slice::from_raw_parts((&raw const v).cast::<u8>(), full) };
        let n = if n < full { OD_STATUS_V1_SIZE } else { full };
        out[..n].copy_from_slice(&bytes[..n]);
        Some(n)
    }
}

// ---------------------------------------------------------------------------
// OdPersistController.

/// Stateful runtime controller for Phase 3c persistent OD binding.
///
/// Pre-allocates all hot-path tables once in [`Self::new`]:
/// * [`AssignmentTable`] (persistent home <-> workplace + return-home roster)
/// * [`TripPinTable`] (fixed-capacity stamped per-transaction pins)
/// * [`TargetRouteCache`] (LRU reverse-SPT cache over the mirrored `RoadGraph`)
///
/// Rebuilds and incremental building deltas delegate directly to
/// [`IncrementalOd`] so untouched commuters never lose their assignments.
#[derive(Debug)]
pub struct OdPersistController {
    cfg: OdPersistConfig,
    incremental: IncrementalOd,
    assignments: AssignmentTable,
    trip_pins: TripPinTable,
    route_cache: TargetRouteCache,
    gauges: OdRosterGauges,
    topology: PoolTopology,
    /// Per unit: [`UNIT_ROLE_RESIDENCE`] / [`UNIT_ROLE_WORKPLACE`] of the
    /// last live roster build (`0` = neither).
    unit_roles: Box<[u8]>,
    diags: [PoolMismatchDiag; MAX_MISMATCH_DIAGS],
    diag_pending: u8,
    diag_used: u8,
    /// Per `[residence, workplace]` role and tier: roster units with a
    /// non-zero amount (new pool groups only trigger a rebuild for a
    /// `(direction, tier)` that has source units).
    tier_units: [[u32; 3]; 2],
    traces: [SkTrace; SK_TRACE_LEN],
    trace_pending: u8,
    trace_used: u8,
    ret_traces: [SkTrace; RET_TRACE_LEN],
    ret_trace_pending: u8,
    ret_trace_used: u8,
    /// Lock-free hot-path telemetry counters (shared with
    /// [`OdShared::status`], which reads them without the state lock).
    pub stats: Arc<OdStats>,
}

/// [`OdPersistController`] unit role: roster residence.
const UNIT_ROLE_RESIDENCE: u8 = 1;
/// [`OdPersistController`] unit role: roster workplace.
const UNIT_ROLE_WORKPLACE: u8 = 2;

/// Outcome of [`OdPersistController::steer_pick`] (the §34.4 `PickNext`
/// substitution decision).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PickSteer {
    /// Disabled, shadow, unpinned, stale, OOB, or already on the target.
    NotPinned,
    /// Vanilla's choice is the target-field argmin: keep it.
    Keep,
    /// Replace vanilla's choice with this candidate key.
    Override(i32),
    /// No candidate reaches the target: pin dropped, vanilla kept.
    Unreachable,
}

/// Outcome of [`OdPersistController::pinned_costs`] (v4.2b `H_i` and the
/// stop-line nudge on a pinned trip).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PinnedCosts {
    /// Unpinned (or shadow / disabled): evaluate against vanilla pool `g`.
    NotPinned,
    /// Pinned with a valid target field: `costs[i]` hold the candidates'
    /// target-field costs; this is the committed hop's.
    Steered {
        /// Target-field cost of the committed hop (`+inf` if a U-turn or
        /// off-field).
        committed: f32,
    },
    /// Pinned but the field is unusable right now: skip (never let pool `g`
    /// pull a pinned car off its target).
    PinnedNoField,
}

impl OdPersistController {
    /// Allocates every hot-path table once using `cfg`.
    #[must_use]
    pub fn new(cfg: OdPersistConfig) -> Self {
        Self::with_stats(cfg, Arc::new(OdStats::new()))
    }

    /// [`Self::new`] counting into `stats` (shared with a lock-free status
    /// reader).
    #[must_use]
    pub fn with_stats(cfg: OdPersistConfig, stats: Arc<OdStats>) -> Self {
        Self {
            incremental: IncrementalOd::new(cfg.matcher),
            assignments: AssignmentTable::new(cfg.max_units, cfg.max_assignments),
            trip_pins: TripPinTable::new(cfg.max_transactions),
            route_cache: TargetRouteCache::new(cfg.route_cache_slots, cfg.max_graph_edges),
            gauges: OdRosterGauges::default(),
            topology: PoolTopology::new(MAX_POOL_KEYS as usize),
            unit_roles: vec![0u8; cfg.max_units.max(1)].into_boxed_slice(),
            diags: [PoolMismatchDiag::EMPTY; MAX_MISMATCH_DIAGS],
            diag_pending: 0,
            diag_used: 0,
            tier_units: [[0; 3]; 2],
            traces: [SkTrace::EMPTY; SK_TRACE_LEN],
            trace_pending: 0,
            trace_used: 0,
            ret_traces: [SkTrace::EMPTY; RET_TRACE_LEN],
            ret_trace_pending: 0,
            ret_trace_used: 0,
            stats,
            cfg,
        }
    }

    /// Pool roles and observed commuter pool groups (§36.4).
    #[inline]
    #[must_use]
    pub fn topology(&self) -> &PoolTopology {
        &self.topology
    }

    /// Mutable [`Self::topology`] (cold path: roles, seeding). Zero-alloc.
    #[inline]
    pub fn topology_mut(&mut self) -> &mut PoolTopology {
        &mut self.topology
    }

    /// Records the unit roles of a live roster build (cold path). Zero-alloc.
    pub fn set_unit_roles(&mut self, residences: &[RosterUnit], workplaces: &[RosterUnit]) {
        self.unit_roles.fill(0);
        self.tier_units = [[0; 3]; 2];
        for (col, (units, role)) in [
            (residences, UNIT_ROLE_RESIDENCE),
            (workplaces, UNIT_ROLE_WORKPLACE),
        ]
        .into_iter()
        .enumerate()
        {
            for u in units {
                if let Some(slot) = self.unit_roles.get_mut(u.unit as usize) {
                    *slot = role;
                }
                for (n, &a) in self.tier_units[col].iter_mut().zip(&u.amount) {
                    *n += u32::from(a > 0);
                }
            }
        }
    }

    /// `true` if the last live roster has source units of `(dir, wealth)`
    /// (residences for outbound, workplaces for return trips).
    #[inline]
    #[must_use]
    pub fn tier_has_sources(&self, dir: TripDirection, wealth: Wealth) -> bool {
        let col = match dir {
            TripDirection::Outbound => 0,
            TripDirection::ReturnHome => 1,
        };
        self.tier_units[col][wealth.index()] > 0
    }

    /// Records one bounded `SelectKey` trace line (first [`SK_TRACE_LEN`]
    /// per roster build; later ones are dropped). Zero-alloc.
    pub fn record_sk_trace(&mut self, t: &SkTrace) {
        if usize::from(self.trace_used) >= SK_TRACE_LEN
            || usize::from(self.trace_pending) >= SK_TRACE_LEN
        {
            return;
        }
        self.traces[usize::from(self.trace_pending)] = *t;
        self.trace_pending += 1;
        self.trace_used += 1;
    }

    /// Hands every pending `SelectKey` trace line to `f` (main thread,
    /// logging) and clears them. Returns how many were drained. Zero-alloc.
    pub fn drain_sk_trace(&mut self, mut f: impl FnMut(&SkTrace)) -> usize {
        let n = usize::from(self.trace_pending);
        for t in &self.traces[..n] {
            f(t);
        }
        self.trace_pending = 0;
        n
    }

    /// Records one bounded return-trip `SelectKey` trace line (first
    /// [`RET_TRACE_LEN`] per roster build, any exit; later ones are
    /// dropped). Zero-alloc.
    pub fn record_ret_trace(&mut self, t: &SkTrace) {
        if usize::from(self.ret_trace_used) >= RET_TRACE_LEN
            || usize::from(self.ret_trace_pending) >= RET_TRACE_LEN
        {
            return;
        }
        self.ret_traces[usize::from(self.ret_trace_pending)] = *t;
        self.ret_trace_pending += 1;
        self.ret_trace_used += 1;
    }

    /// Hands every pending return-trip trace line to `f` (main thread,
    /// logging) and clears them. Returns how many were drained. Zero-alloc.
    pub fn drain_ret_trace(&mut self, mut f: impl FnMut(&SkTrace)) -> usize {
        let n = usize::from(self.ret_trace_pending);
        for t in &self.ret_traces[..n] {
            f(t);
        }
        self.ret_trace_pending = 0;
        n
    }

    /// `true` if `unit` was a residence of the last live roster build.
    #[inline]
    #[must_use]
    pub fn is_roster_residence(&self, unit: u32) -> bool {
        self.unit_roles.get(unit as usize) == Some(&UNIT_ROLE_RESIDENCE)
    }

    /// `true` if `unit` was a workplace of the last live roster build.
    #[inline]
    #[must_use]
    pub fn is_roster_workplace(&self, unit: u32) -> bool {
        self.unit_roles.get(unit as usize) == Some(&UNIT_ROLE_WORKPLACE)
    }

    /// Records a `PoolMismatch` diagnostic (first [`MAX_MISMATCH_DIAGS`]
    /// per roster build; later ones are only counted). Zero-alloc.
    pub fn record_pool_mismatch(
        &mut self,
        direction: TripDirection,
        wealth: Wealth,
        source_unit: u32,
        cands: &[u32],
    ) {
        if usize::from(self.diag_used) >= MAX_MISMATCH_DIAGS
            || usize::from(self.diag_pending) >= MAX_MISMATCH_DIAGS
        {
            return;
        }
        let mut d = PoolMismatchDiag {
            direction,
            wealth,
            source_unit,
            ..PoolMismatchDiag::EMPTY
        };
        let n = cands.len().min(MAX_GROUP_POOLS);
        d.cands[..n].copy_from_slice(&cands[..n]);
        d.n_cands = n as u8;
        d.n_bind =
            self.assignments
                .live_binding_pools(source_unit, wealth, direction, &mut d.bind_pools)
                as u8;
        self.diags[usize::from(self.diag_pending)] = d;
        self.diag_pending += 1;
        self.diag_used += 1;
    }

    /// Hands every pending `PoolMismatch` diagnostic to `f` (main thread,
    /// logging) and clears them. Returns how many were drained. Zero-alloc.
    pub fn drain_pool_mismatch_diags(&mut self, mut f: impl FnMut(&PoolMismatchDiag)) -> usize {
        let n = usize::from(self.diag_pending);
        for d in &self.diags[..n] {
            f(d);
        }
        self.diag_pending = 0;
        n
    }

    /// Current configuration.
    #[inline]
    #[must_use]
    pub fn config(&self) -> &OdPersistConfig {
        &self.cfg
    }

    /// Enables or disables OD persistence without reallocating.
    #[inline]
    pub fn set_enabled(&mut self, enabled: bool) {
        self.cfg.enabled = enabled;
    }

    /// Switches shadow mode (telemetry only) without reallocating.
    #[inline]
    pub fn set_shadow(&mut self, shadow: bool) {
        self.cfg.shadow = shadow;
    }

    /// Mutable route cache (live-cost feed). Zero-alloc.
    #[inline]
    pub fn route_cache_mut(&mut self) -> &mut TargetRouteCache {
        &mut self.route_cache
    }

    /// Roster gauges of the last live build.
    #[inline]
    #[must_use]
    pub fn gauges(&self) -> OdRosterGauges {
        self.gauges
    }

    /// Loads a directly computed (live §34) roster. Zero-alloc.
    pub fn load_roster(
        &mut self,
        endpoints: &[UnitEndpoint],
        outbound: &[(u32, PersistentBinding)],
        returns: &[(u32, PersistentBinding)],
        gauges: OdRosterGauges,
    ) -> (usize, usize) {
        // In-flight pins survive a rebuild (their target unit / waypoint is
        // re-validated on every use); only a city reload clears them.
        self.gauges = gauges;
        self.diag_used = 0;
        self.trace_used = 0;
        self.ret_trace_used = 0;
        let epoch = self.assignments.plan_epoch().wrapping_add(1);
        self.assignments
            .load_direct(endpoints, outbound, returns, epoch)
    }

    /// Updates the live cargo resource ID mapping without reallocating.
    #[inline]
    pub fn set_cargo_map(&mut self, cargo_map: CargoMap) {
        self.cfg.cargo_map = cargo_map;
    }

    /// Read-only view of the persistent assignment roster.
    #[inline]
    #[must_use]
    pub fn assignments(&self) -> &AssignmentTable {
        &self.assignments
    }

    /// Read-only view of the active trip pin table.
    #[inline]
    #[must_use]
    pub fn trip_pins(&self) -> &TripPinTable {
        &self.trip_pins
    }

    /// Read-only view of the per-target route cache.
    #[inline]
    #[must_use]
    pub fn route_cache(&self) -> &TargetRouteCache {
        &self.route_cache
    }

    /// Read-only view of the underlying [`IncrementalOd`] solver.
    #[inline]
    #[must_use]
    pub fn incremental(&self) -> &IncrementalOd {
        &self.incremental
    }

    /// Captures an ABI-stable [`Sc13OdStatus`] snapshot. Zero-alloc.
    #[must_use]
    pub fn status(&self, installed_sites: u32) -> Sc13OdStatus {
        let mut s = Sc13OdStatus::capture(
            &self.cfg,
            installed_sites,
            self.trip_pins.active_count(),
            &self.stats,
        );
        s.roster_residences = self.gauges.residences;
        s.roster_workplaces = self.gauges.workplaces;
        s.roster_wp_mapped = self.gauges.wp_mapped;
        s.roster_builds = self.gauges.builds;
        s.roster_outbound = u32::try_from(self.assignments.outbound_len()).unwrap_or(u32::MAX);
        s.roster_return = u32::try_from(self.assignments.return_len()).unwrap_or(u32::MAX);
        s
    }

    /// Clears transient per-trip pins, dirty marks, and cached routes on city
    /// load/reload (§29.3 save/load safety). Zero-alloc.
    pub fn on_city_reload(&mut self) {
        self.trip_pins.clear_all();
        self.assignments.clear_all();
        self.topology.reset();
        self.unit_roles.fill(0);
        self.tier_units = [[0; 3]; 2];
        self.diag_pending = 0;
        self.diag_used = 0;
        self.trace_pending = 0;
        self.trace_used = 0;
        self.ret_trace_pending = 0;
        self.ret_trace_used = 0;
        self.route_cache.invalidate_routes();
        self.gauges = OdRosterGauges {
            builds: self.gauges.builds,
            ..OdRosterGauges::default()
        };
    }

    /// Clears only the per-transaction pin table. Zero-alloc.
    pub fn reset_trip_pins(&mut self) {
        self.trip_pins.clear_all();
    }

    /// Resets per-shift dispatch quotas across all persistent bindings. Zero-alloc.
    pub fn begin_new_shift(&mut self) {
        self.assignments.begin_new_shift();
    }

    /// Marks `unit_idx` bulldozed immediately (hot-path safe, zero-alloc).
    pub fn mark_unit_bulldozed(&mut self, unit_idx: u32) {
        self.assignments.mark_unit_bulldozed(unit_idx);
    }

    /// Clears the trip pin when a transaction finishes or fails. Zero-alloc.
    #[inline]
    pub fn on_trip_finished(&mut self, trans_idx: u32) {
        self.trip_pins.clear(trans_idx);
    }

    /// Syncs the route cache's half-edge table from `mirror`. Zero-alloc.
    pub fn sync_route_graph_from_mirror(&mut self, mirror: &RoadMirror) {
        self.route_cache.sync_from_mirror(mirror);
    }

    /// Syncs an identity half-edge table directly from `graph`. Zero-alloc.
    pub fn sync_route_graph_identity(&mut self, graph: &RoadGraph) {
        self.route_cache.sync_identity(graph);
    }

    /// Invalidates cached reverse-SPTs (e.g. after BPR congestion updates). Zero-alloc.
    pub fn invalidate_routes(&mut self) {
        self.route_cache.invalidate_routes();
    }

    /// Cold-path Vanilla+ rebuild (pure distance-based persistent matching via
    /// [`IncrementalOd::rebuild_with_cancel`], zero economy changes) and
    /// zero-alloc materialization into [`AssignmentTable`].
    ///
    /// # Errors
    /// Propagates [`SolveError`] if the underlying solver fails.
    pub fn rebuild_vanilla_plus(
        &mut self,
        residences: &[Residence],
        workplaces: &[Workplace],
        endpoints: &[UnitEndpoint],
    ) -> Result<(usize, usize), SolveError> {
        self.cfg.mode = OdMode::VanillaPlus;
        self.incremental
            .rebuild_with_cancel(residences, workplaces, &[], &[], &[], &|| false)?;
        self.assignments.clear_all();
        for &ep in endpoints {
            self.assignments.register_unit(ep);
        }
        Ok(self.assignments.sync_from_plan(self.incremental.plan()))
    }

    /// Cold-path Full Overhaul rebuild (economics-aware persistent matching via
    /// [`IncrementalOd::rebuild_with_economics`]) and zero-alloc materialization
    /// into [`AssignmentTable`].
    ///
    /// # Errors
    /// Propagates [`SolveError`] if the underlying solver fails.
    pub fn rebuild_full_overhaul<M: CommuteModel + ?Sized>(
        &mut self,
        residences: &[Residence],
        workplaces: &[Workplace],
        endpoints: &[UnitEndpoint],
        econ: &EconInputs<'_, M>,
    ) -> Result<EconStats, SolveError> {
        self.cfg.mode = OdMode::FullOverhaul;
        let stats = self.incremental.rebuild_with_economics(
            residences,
            workplaces,
            &[],
            &[],
            &[],
            econ,
            &|| false,
        )?;
        self.assignments.clear_all();
        for &ep in endpoints {
            self.assignments.register_unit(ep);
        }
        self.assignments.sync_from_plan(self.incremental.plan());
        Ok(stats)
    }

    /// Applies an incremental building delta (demolitions, upgrades, downgrades,
    /// newly zoned buildings) without disturbing unaffected stable commuters,
    /// then refreshes [`AssignmentTable`] and clears dirty unit flags.
    ///
    /// # Errors
    /// Propagates [`SolveError`] if the underlying delta update fails.
    pub fn apply_delta(
        &mut self,
        delta: &OdDelta,
        updated_endpoints: &[UnitEndpoint],
    ) -> Result<DeltaReport, SolveError> {
        for &dead in &delta.demolished {
            self.assignments.mark_unit_bulldozed(dead.slot);
        }
        for &ep in updated_endpoints {
            self.assignments.register_unit(ep);
        }
        let report = self.incremental.apply_delta(delta, &|| false)?;
        self.assignments.sync_from_plan(self.incremental.plan());
        self.assignments.clear_dirty();
        Ok(report)
    }

    /// Re-matches open supply/capacity after runtime full-target or bulldoze
    /// fallbacks without wiping untouched stable commuters.
    ///
    /// # Errors
    /// Propagates [`SolveError`] if the underlying rematch fails.
    pub fn rematch(&mut self) -> Result<DeltaReport, SolveError> {
        let report = self.incremental.rematch(&|| false)?;
        self.assignments.sync_from_plan(self.incremental.plan());
        self.assignments.clear_dirty();
        Ok(report)
    }

    /// Hook 1 (`SelectKey` wrapper at `0x72a5d8` / `0x72a645`): assigns a
    /// persistent destination for a spawning car trip.
    ///
    /// Zero-alloc and strictly fail-open:
    /// * Disabled -> `Bypassed`.
    /// * Out-of-bounds `trans_idx` -> `OutOfBounds` (vanilla).
    /// * Unmapped cargo or origin unit -> `Unmapped` (vanilla).
    /// * Destination bulldozed -> clears any old pin on `trans_idx`, marks
    ///   the binding stale + units dirty, fails open to vanilla.
    /// * Destination full (`cap - occ == 0`) -> clears any old pin, fails
    ///   open to vanilla for this trip only (binding stays live).
    pub fn on_car_spawn(
        &mut self,
        req: &SpawnRequest,
        cap: &mut impl WaypointCapacity,
    ) -> SpawnDecision {
        if !self.cfg.enabled {
            return SpawnDecision::Bypassed;
        }
        let has_out = self.assignments.has_outbound(req.source_unit);
        let has_ret = self.assignments.has_return(req.source_unit);
        let class = self.cfg.cargo_map.classify(req.cargo_id, has_out, has_ret);
        self.on_car_spawn_class(req, class, POOL_KEY_ANY, cap)
    }

    /// [`Self::on_car_spawn`] with an already classified trip (§34.3
    /// whole-cargo classification) and the trip's predicted active pool key
    /// (`rec92 + 0x30` after `SelectKey`; [`POOL_KEY_ANY`] = unchecked).
    /// Only a target waypoint listed by that pool is pinned; otherwise
    /// [`SpawnDecision::PoolMismatch`] (vanilla). In shadow mode the pin
    /// is recorded (telemetry) but never acted on. Zero-alloc.
    pub fn on_car_spawn_class(
        &mut self,
        req: &SpawnRequest,
        class: Option<CargoClass>,
        pool: u32,
        cap: &mut impl WaypointCapacity,
    ) -> SpawnDecision {
        self.on_car_spawn_in_pools(req, class, &[pool], cap).0
    }

    /// [`Self::on_car_spawn_class`] over **every** open candidate pool of
    /// the trip (§36.4: `rec92 + 0xc` lists several purpose-typed pools):
    /// the binding is chosen by weighted round-robin among those served by
    /// any of `pools`, and the pin targets its destination's waypoint in
    /// the serving pool. Returns the decision and the serving pool key
    /// (meaningful only for [`SpawnDecision::Pinned`] /
    /// [`SpawnDecision::FullTargetFallback`]). An empty `pools` (no open
    /// target pool) is a [`SpawnDecision::PoolMismatch`] when the source
    /// has live bindings. Zero-alloc.
    pub fn on_car_spawn_in_pools(
        &mut self,
        req: &SpawnRequest,
        class: Option<CargoClass>,
        pools: &[u32],
        cap: &mut impl WaypointCapacity,
    ) -> (SpawnDecision, u32) {
        let (dec, pool, plan) = self.plan_car_spawn_in_pools(req, class, pools, cap);
        if let Some(plan) = plan {
            self.commit_spawn(&plan);
        }
        (dec, pool)
    }

    /// [`Self::on_car_spawn_in_pools`] **without** committing a pin: a
    /// [`SpawnDecision::Pinned`] comes with the [`SpawnPlan`] that
    /// [`Self::commit_spawn`] applies (pin + per-shift quota + counters)
    /// once the caller's engine-side preparation (the `rec92 + 0xc` pool
    /// promotion) succeeded. Every other decision is final (counted,
    /// nothing to commit). A full target is a transient
    /// [`SpawnDecision::FullTargetFallback`] for this trip only (the binding
    /// stays live); only a bulldozed target marks it stale. Zero-alloc.
    pub fn plan_car_spawn_in_pools(
        &mut self,
        req: &SpawnRequest,
        class: Option<CargoClass>,
        pools: &[u32],
        cap: &mut impl WaypointCapacity,
    ) -> (SpawnDecision, u32, Option<SpawnPlan>) {
        if !self.cfg.enabled {
            return (SpawnDecision::Bypassed, POOL_KEY_ANY, None);
        }
        OdStats::bump(&self.stats.spawns_seen);

        if (req.trans_idx as usize) >= self.trip_pins.capacity() {
            OdStats::bump(&self.stats.oob_trans_idx);
            return (SpawnDecision::OutOfBounds, POOL_KEY_ANY, None);
        }

        // Never allow a recycled slot's stale pin to survive if this spawn
        // ends up failing open.
        self.trip_pins.clear(req.trans_idx);

        let Some(cargo) = class else {
            OdStats::bump(&self.stats.stale_or_unmapped);
            return (SpawnDecision::Unmapped, POOL_KEY_ANY, None);
        };
        let shadow = self.cfg.shadow;
        let mismatch = |stats: &OdStats| {
            OdStats::bump(&stats.pool_mismatch);
            if shadow {
                OdStats::bump(&stats.shadow_pool_mismatch);
            }
            (SpawnDecision::PoolMismatch, POOL_KEY_ANY, None)
        };

        let Some((bind_idx, pool)) = self.assignments.pick_binding_index_in_pools(
            req.source_unit,
            cargo.wealth,
            cargo.direction,
            pools,
        ) else {
            if !pools.contains(&POOL_KEY_ANY)
                && self
                    .assignments
                    .has_live_binding(req.source_unit, cargo.wealth, cargo.direction)
            {
                return mismatch(&self.stats);
            }
            OdStats::bump(&self.stats.stale_or_unmapped);
            return (SpawnDecision::Unmapped, POOL_KEY_ANY, None);
        };

        let Some(binding) = self
            .assignments
            .binding_mut(cargo.direction, bind_idx)
            .copied()
        else {
            OdStats::bump(&self.stats.errors);
            return (SpawnDecision::Error, POOL_KEY_ANY, None);
        };

        // Check destination building liveness (bulldoze guard).
        if !self.assignments.is_unit_alive(binding.dest_unit) {
            if let Some(b) = self.assignments.binding_mut(cargo.direction, bind_idx) {
                b.stale = true;
            }
            self.assignments.mark_dirty(req.source_unit);
            self.assignments.mark_dirty(binding.dest_unit);
            OdStats::bump(&self.stats.stale_or_unmapped);
            return (
                SpawnDecision::BulldozedFallback {
                    dest_unit: binding.dest_unit,
                },
                pool,
                None,
            );
        }
        // The destination's waypoint in the trip's active pool (§34.2: no
        // waypoint is listed by two pools).
        let target = if pool == POOL_KEY_ANY || binding.pool_key == pool {
            Some((binding.target_wp, binding.target_link_end))
        } else {
            self.assignments
                .unit(binding.dest_unit)
                .and_then(|u| u.waypoint_in_pool(pool))
        };
        let Some((target_wp, target_link_end)) = target else {
            return mismatch(&self.stats);
        };

        // §29.3 risk #1: full-target fail-open (`cap - occ > 0`). A full
        // target is transient (shift peaks): this trip only, the binding
        // stays live and nothing is marked dirty.
        match cap.spare_capacity(target_wp, target_link_end) {
            Some(spare) if spare > 0 => {
                let pin = TripPin {
                    stamp: req.created_tick,
                    source_unit: req.source_unit,
                    dest_unit: binding.dest_unit,
                    target_wp,
                    target_link_end,
                    wealth: cargo.wealth as u8,
                    is_return_trip: cargo.direction == TripDirection::ReturnHome,
                    active: true,
                    pool_key: pool,
                    stuck_skips: 0,
                };
                let plan = SpawnPlan {
                    trans_idx: req.trans_idx,
                    direction: cargo.direction,
                    bind_idx,
                    pin,
                    detour_m: binding.detour_m,
                };
                (SpawnDecision::Pinned(pin), pool, Some(plan))
            }
            Some(_) => {
                OdStats::bump(&self.stats.full_target_fallbacks);
                if shadow {
                    OdStats::bump(&self.stats.shadow_full_target);
                }
                (
                    SpawnDecision::FullTargetFallback {
                        dest_unit: binding.dest_unit,
                        target_wp,
                    },
                    pool,
                    None,
                )
            }
            None => {
                OdStats::bump(&self.stats.errors);
                (SpawnDecision::Error, pool, None)
            }
        }
    }

    /// Commits a [`SpawnPlan`] of [`Self::plan_car_spawn_in_pools`]: the
    /// binding's per-shift quota, the stamped pin and the pin counters.
    /// `false` (nothing changed) if `trans_idx` is out of bounds. Zero-alloc.
    pub fn commit_spawn(&mut self, plan: &SpawnPlan) -> bool {
        if !self.trip_pins.set(plan.trans_idx, plan.pin) {
            return false;
        }
        if let Some(b) = self.assignments.binding_mut(plan.direction, plan.bind_idx) {
            b.dispatched = b.dispatched.saturating_add(1);
        }
        if plan.pin.is_return_trip {
            OdStats::bump(&self.stats.return_home_pinned);
        } else {
            OdStats::bump(&self.stats.outbound_pinned);
        }
        if self.cfg.shadow {
            OdStats::bump(&self.stats.shadow_pinned);
            OdStats::add(&self.stats.shadow_detour_sum_m, u64::from(plan.detour_m));
            OdStats::bump(&self.stats.shadow_detour_count);
        }
        true
    }

    /// Clears `trans_idx`'s pin only if it is still the one stamped
    /// `stamp` (a failed `SelectKey`: never leak a pin). Zero-alloc.
    pub fn cancel_pin(&mut self, trans_idx: u32, stamp: u32) -> bool {
        matches!(self.trip_pins.get(trans_idx, stamp), PinLookup::Hit(_))
            && self.trip_pins.clear(trans_idx)
    }

    /// Mid-trip re-target check: `false` (and the pin is cleared, counted
    /// `retarget_drops` + `stale_or_unmapped`) when `(trans_idx,
    /// created_tick)` holds an active pin whose serving pool is not the
    /// trip's live `rec92 + 0x30` (`live_pool`). `true` otherwise (no pin,
    /// unchecked [`POOL_KEY_ANY`] pin, or a matching pool). Zero-alloc.
    pub fn check_pin_pool(&mut self, trans_idx: u32, created_tick: u32, live_pool: u32) -> bool {
        let PinLookup::Hit(pin) = self.trip_pins.get(trans_idx, created_tick) else {
            return true;
        };
        if pin.pool_key == POOL_KEY_ANY || pin.pool_key == live_pool {
            return true;
        }
        self.trip_pins.clear(trans_idx);
        OdStats::bump(&self.stats.retarget_drops);
        OdStats::bump(&self.stats.stale_or_unmapped);
        false
    }

    /// A pinned trip's `PickNext` ran during a stuck re-plan (stopped,
    /// stuck timer expired) and was left to vanilla: counted;
    /// `stuck.count` (the first call of a re-plan) adds one consecutive
    /// stuck re-plan, and the pin is dropped at [`MAX_PIN_STUCK_SKIPS`] or
    /// at once when `stuck.drop` (standstill `>= STUCK_DROP_ELAPSED_S`).
    /// `true` if dropped. Zero-alloc.
    pub fn note_stuck(&mut self, trans_idx: u32, created_tick: u32, stuck: StuckReplan) -> bool {
        OdStats::bump(&self.stats.stuck_skips);
        let Some(pin) = self.trip_pins.hit_mut(trans_idx, created_tick) else {
            return false;
        };
        if stuck.count {
            pin.stuck_skips = pin.stuck_skips.saturating_add(1);
        }
        if !stuck.drop && pin.stuck_skips < MAX_PIN_STUCK_SKIPS {
            return false;
        }
        self.trip_pins.clear(trans_idx);
        OdStats::bump(&self.stats.stuck_drops);
        OdStats::bump(&self.stats.stale_or_unmapped);
        true
    }

    /// The pinned trip is moving again: its consecutive stuck re-plan
    /// count restarts. Zero-alloc.
    pub fn note_moving(&mut self, trans_idx: u32, created_tick: u32) {
        if let Some(pin) = self.trip_pins.hit_mut(trans_idx, created_tick) {
            pin.stuck_skips = 0;
        }
    }

    /// Main-thread pin sweep: clears every active pin for which
    /// `keep(trans_idx, &pin)` is `false` (the trip finished, its slot was
    /// recycled or freed, or it was re-targeted), counted `sweep_clears`.
    /// Returns how many were cleared. Zero-alloc.
    pub fn sweep_pins(&mut self, keep: impl FnMut(u32, &TripPin) -> bool) -> u32 {
        let n = self.trip_pins.retain(keep);
        OdStats::add(&self.stats.sweep_clears, u64::from(n));
        n
    }

    /// Memory-backed wrapper for [`Self::on_car_spawn`]: validates that `veh`
    /// is `cartraffic` (`car_handler_id`), reads `source_unit` (`trans + 0x08`)
    /// and `created_tick` (`trans + 0xc0`) through [`EngineMemory`], and
    /// delegates to [`Self::on_car_spawn`]. Zero-alloc.
    #[allow(clippy::too_many_arguments)]
    pub fn on_car_spawn_from_mem<M: EngineMemory + ?Sized>(
        &mut self,
        mem: &M,
        layout: &OdPersistLayout,
        car_handler_id: u32,
        veh: u32,
        trans_idx: u32,
        trans_addr: u32,
        cargo_id: u16,
        cap: &mut impl WaypointCapacity,
    ) -> SpawnDecision {
        if !self.cfg.enabled {
            return SpawnDecision::Bypassed;
        }
        let Some(handler) = mem.read_pod::<u32>(veh.wrapping_add(layout.vehicle_handler_offset))
        else {
            OdStats::bump(&self.stats.errors);
            return SpawnDecision::Error;
        };
        if handler != car_handler_id {
            return SpawnDecision::Bypassed;
        }
        let Some(source_unit) =
            mem.read_pod::<u32>(trans_addr.wrapping_add(layout.trans_source_unit_offset))
        else {
            OdStats::bump(&self.stats.errors);
            return SpawnDecision::Error;
        };
        let Some(created_tick) =
            mem.read_pod::<u32>(trans_addr.wrapping_add(layout.trans_created_tick_offset))
        else {
            OdStats::bump(&self.stats.errors);
            return SpawnDecision::Error;
        };
        self.on_car_spawn(
            &SpawnRequest {
                trans_idx,
                created_tick,
                source_unit,
                cargo_id,
            },
            cap,
        )
    }

    /// Hook 2 (`ReserveStops 0x726cc0` wrapper): enforces the pinned target for
    /// flagged trips while passing unflagged or stale trips straight through to
    /// vanilla.
    ///
    /// Zero-alloc and fail-open: if the pinned target suddenly fills up or is
    /// bulldozed before arrival, clears the pin (a bulldozed target also
    /// flags the binding stale) and returns
    /// [`ReserveDecision::TargetFullFallback`] so vanilla accepts an
    /// alternative stop immediately.
    pub fn on_reserve_stops(
        &mut self,
        req: &ReserveStopsRequest,
        cap: &mut impl WaypointCapacity,
    ) -> ReserveDecision {
        if !self.cfg.enabled || self.cfg.shadow {
            return ReserveDecision::PassThroughVanilla;
        }

        let pin = match self.trip_pins.get(req.trans_idx, req.created_tick) {
            PinLookup::Hit(pin) => pin,
            PinLookup::Empty => return ReserveDecision::PassThroughVanilla,
            PinLookup::StaleStamp { .. } => {
                self.trip_pins.clear(req.trans_idx);
                OdStats::bump(&self.stats.stale_or_unmapped);
                return ReserveDecision::PassThroughVanilla;
            }
            PinLookup::OutOfBounds => {
                OdStats::bump(&self.stats.oob_trans_idx);
                return ReserveDecision::PassThroughVanilla;
            }
        };

        let Some(query_link_end) = req.link_end() else {
            OdStats::bump(&self.stats.errors);
            return ReserveDecision::PassThroughVanilla;
        };

        // Target liveness and live spare capacity FIRST: a full or dead
        // target clears the pin and passes straight through to vanilla.
        if let Some(d) = self.check_target(req.trans_idx, &pin, cap) {
            return d;
        }
        // Reject any link-end other than the pinned target (`-1.0f`).
        if query_link_end != pin.target_link_end {
            OdStats::bump(&self.stats.reserve_filtered);
            return ReserveDecision::RejectOtherStop;
        }
        // If a specific waypoint on the target link-end is being evaluated,
        // accept only the assigned waypoint.
        if let Some(wp) = req.candidate_wp
            && wp != pin.target_wp
        {
            OdStats::bump(&self.stats.reserve_filtered);
            return ReserveDecision::RejectOtherStop;
        }
        OdStats::bump(&self.stats.reserve_matched);
        ReserveDecision::AllowTarget {
            target_wp: pin.target_wp,
            target_link_end: pin.target_link_end,
        }
    }

    /// Liveness + live spare capacity of `pin`'s target: `None` if usable,
    /// else the pin is cleared and the fallback decision is returned
    /// (vanilla). A full target is transient (this trip only, the binding
    /// stays live); only a bulldozed one marks the binding stale.
    fn check_target(
        &mut self,
        trans_idx: u32,
        pin: &TripPin,
        cap: &mut impl WaypointCapacity,
    ) -> Option<ReserveDecision> {
        if !self.assignments.is_unit_alive(pin.dest_unit) {
            self.trip_pins.clear(trans_idx);
            self.assignments.mark_binding_stale(
                pin.source_unit,
                pin.dest_unit,
                pin.wealth,
                pin.direction(),
            );
            OdStats::bump(&self.stats.full_target_fallbacks);
            return Some(ReserveDecision::TargetFullFallback);
        }
        match cap.spare_capacity(pin.target_wp, pin.target_link_end) {
            Some(s) if s > 0 => None,
            Some(_) => {
                self.trip_pins.clear(trans_idx);
                OdStats::bump(&self.stats.full_target_fallbacks);
                Some(ReserveDecision::TargetFullFallback)
            }
            None => {
                self.trip_pins.clear(trans_idx);
                OdStats::bump(&self.stats.errors);
                Some(ReserveDecision::TargetFullFallback)
            }
        }
    }

    /// Active pin of `trans_idx` (`None` = vanilla; stale stamps are
    /// cleared and counted, OOB counted).
    fn active_pin(&mut self, trans_idx: u32, created_tick: u32) -> Option<TripPin> {
        match self.trip_pins.get(trans_idx, created_tick) {
            PinLookup::Hit(pin) => Some(pin),
            PinLookup::Empty => None,
            PinLookup::StaleStamp { .. } => {
                self.trip_pins.clear(trans_idx);
                OdStats::bump(&self.stats.stale_or_unmapped);
                None
            }
            PinLookup::OutOfBounds => {
                OdStats::bump(&self.stats.oob_trans_idx);
                None
            }
        }
    }

    /// Memory-backed wrapper for [`Self::on_reserve_stops`]: gates on
    /// `cartraffic`, reads `created_tick` (`trans + 0xc0`), and delegates to
    /// [`Self::on_reserve_stops`]. Zero-alloc.
    #[allow(clippy::too_many_arguments)]
    pub fn on_reserve_stops_from_mem<M: EngineMemory + ?Sized>(
        &mut self,
        mem: &M,
        layout: &OdPersistLayout,
        car_handler_id: u32,
        veh: u32,
        trans_idx: u32,
        trans_addr: u32,
        link: u32,
        dir: u32,
        candidate_wp: Option<u32>,
        cap: &mut impl WaypointCapacity,
    ) -> ReserveDecision {
        if !self.cfg.enabled {
            return ReserveDecision::PassThroughVanilla;
        }
        let Some(handler) = mem.read_pod::<u32>(veh.wrapping_add(layout.vehicle_handler_offset))
        else {
            OdStats::bump(&self.stats.errors);
            return ReserveDecision::PassThroughVanilla;
        };
        if handler != car_handler_id {
            return ReserveDecision::PassThroughVanilla;
        }
        let Some(created_tick) =
            mem.read_pod::<u32>(trans_addr.wrapping_add(layout.trans_created_tick_offset))
        else {
            OdStats::bump(&self.stats.errors);
            return ReserveDecision::PassThroughVanilla;
        };
        self.on_reserve_stops(
            &ReserveStopsRequest {
                trans_idx,
                created_tick,
                link,
                dir,
                candidate_wp,
            },
            cap,
        )
    }

    /// Hook 2' (`ScanStop 0x724b30` wrapper, §33.1, the live filter point):
    /// every stop entry `ReserveStops` evaluates — both the `reserve = 1`
    /// reservations of `0x727b80` and the slot-88 probes — passes through
    /// here. Pinned trips accept only `target_wp` (native `ScanStop` then
    /// checks side and `occ < cap` and `ReserveStops` reserves as usual);
    /// any other waypoint is [`ReserveDecision::RejectOtherStop`] (`al = 0`).
    /// Unflagged / stale / OOB trips pass through. If the target filled up
    /// or was bulldozed, the pin is cleared (a bulldozed binding is marked
    /// stale)
    /// ([`ReserveDecision::TargetFullFallback`], vanilla). Zero-alloc.
    pub fn on_scan_stop(
        &mut self,
        req: &ScanStopRequest,
        cap: &mut impl WaypointCapacity,
    ) -> ReserveDecision {
        if !self.cfg.enabled || self.cfg.shadow {
            return ReserveDecision::PassThroughVanilla;
        }
        let Some(pin) = self.active_pin(req.trans_idx, req.created_tick) else {
            return ReserveDecision::PassThroughVanilla;
        };
        // Target liveness and live spare capacity BEFORE rejecting anything:
        // a full / dead target drops the pin and vanilla takes this very
        // entry (never strand a car scanning for a target it cannot get).
        if let Some(d) = self.check_target(req.trans_idx, &pin, cap) {
            return d;
        }
        if u32::try_from(req.candidate_wp).ok() != Some(pin.target_wp) {
            OdStats::bump(&self.stats.reserve_filtered);
            return ReserveDecision::RejectOtherStop;
        }
        OdStats::bump(&self.stats.reserve_matched);
        ReserveDecision::AllowTarget {
            target_wp: pin.target_wp,
            target_link_end: pin.target_link_end,
        }
    }

    /// Hook 3 (steering query): the next half-edge toward the pinned trip's
    /// `target_link_end` on the live target field ([`TargetRouteCache`]).
    ///
    /// Zero-alloc on hits, misses and refreshes. Unflagged, stale, OOB or
    /// shadow trips pass through; an unreachable target **clears the pin**
    /// (fail open to vanilla).
    pub fn next_hop_for_pinned(
        &mut self,
        trans_idx: u32,
        created_tick: u32,
        current_link_end: i32,
        graph: &RoadGraph,
    ) -> SteerDecision {
        if !self.cfg.enabled {
            return SteerDecision::Bypassed;
        }
        if self.cfg.shadow {
            return SteerDecision::PassThroughVanilla;
        }
        let Some(pin) = self.active_pin(trans_idx, created_tick) else {
            return SteerDecision::PassThroughVanilla;
        };
        match self
            .route_cache
            .next_hop(current_link_end, pin.target_link_end, graph)
        {
            RouteLookup::NextHop(next_link_end) => {
                OdStats::bump(&self.stats.steer_hits);
                SteerDecision::Steer {
                    next_link_end,
                    target_wp: pin.target_wp,
                    target_link_end: pin.target_link_end,
                }
            }
            RouteLookup::AtTarget => {
                OdStats::bump(&self.stats.steer_hits);
                SteerDecision::AtTarget {
                    target_wp: pin.target_wp,
                    target_link_end: pin.target_link_end,
                }
            }
            RouteLookup::Unreachable => {
                self.drop_unreachable(trans_idx);
                SteerDecision::Unreachable
            }
        }
    }

    fn drop_unreachable(&mut self, trans_idx: u32) {
        if self.trip_pins.clear(trans_idx) {
            OdStats::bump(&self.stats.pin_unreachable);
        }
    }

    /// §34.4 `PickNext` substitution: among `PickNext`'s own legal
    /// candidates `cands` (already filtered for U-turns / engine `g`), the
    /// one minimising the live target field toward the pinned target.
    /// `vanilla` is `PickNext`'s own result. Keyed on the agent's **active
    /// pin** (not a one-call flag), so tail refills, stuck re-plans and
    /// stop-line re-plans all stay on the target field. Zero-alloc.
    pub fn steer_pick(
        &mut self,
        trans_idx: u32,
        created_tick: u32,
        current_link_end: i32,
        cands: &[i32],
        vanilla: i32,
        graph: &RoadGraph,
    ) -> PickSteer {
        if !self.cfg.enabled || self.cfg.shadow {
            return PickSteer::NotPinned;
        }
        let Some(pin) = self.active_pin(trans_idx, created_tick) else {
            return PickSteer::NotPinned;
        };
        if current_link_end == pin.target_link_end {
            return PickSteer::NotPinned;
        }
        let mut best: Option<(f32, i32)> = None;
        let mut vanilla_cost = f32::INFINITY;
        for &k in cands {
            if k < 0 {
                continue;
            }
            let c = self
                .route_cache
                .target_cost(current_link_end, k, pin.target_link_end, graph);
            if k == vanilla {
                vanilla_cost = c;
            }
            if c.is_finite()
                && best.is_none_or(|(bc, bk)| c < bc || (c == bc && k == vanilla && bk != vanilla))
            {
                best = Some((c, k));
            }
        }
        match best {
            None => {
                self.drop_unreachable(trans_idx);
                PickSteer::Unreachable
            }
            Some((c, _)) if c >= vanilla_cost => {
                OdStats::bump(&self.stats.pick_kept);
                PickSteer::Keep
            }
            Some((_, k)) => {
                OdStats::bump(&self.stats.pick_overrides);
                OdStats::bump(&self.stats.steer_hits);
                PickSteer::Override(k)
            }
        }
    }

    /// Target-field costs of `keys[..n]` from `current_link_end` for a
    /// pinned trip (v4.2b `H_i` / stop-line nudge on `target_g`); the
    /// committed hop's cost is returned. Unpinned / shadow =
    /// [`PinnedCosts::NotPinned`]; a pinned trip whose candidates are all
    /// off-field drops its pin (fail open) and is `NotPinned` too.
    #[allow(clippy::too_many_arguments)]
    pub fn pinned_costs(
        &mut self,
        trans_idx: u32,
        created_tick: u32,
        current_link_end: i32,
        keys: &[i32; 4],
        n: u32,
        committed: i32,
        costs: &mut [f32; 4],
        graph: &RoadGraph,
    ) -> PinnedCosts {
        if !self.cfg.enabled || self.cfg.shadow {
            return PinnedCosts::NotPinned;
        }
        let Some(pin) = self.active_pin(trans_idx, created_tick) else {
            return PinnedCosts::NotPinned;
        };
        if current_link_end == pin.target_link_end {
            return PinnedCosts::PinnedNoField;
        }
        let Some(committed) = field_costs(
            &mut self.route_cache,
            graph,
            current_link_end,
            keys,
            n,
            committed,
            pin.target_link_end,
            costs,
        ) else {
            self.drop_unreachable(trans_idx);
            return PinnedCosts::NotPinned;
        };
        OdStats::bump(&self.stats.steer_hits);
        PinnedCosts::Steered { committed }
    }
}

// ---------------------------------------------------------------------------
// Live runtime glue: `SelectKey` / `ScanStop` call-site wrappers and the
// `ShiftRefill` steering hook point (§29.3 (a)-(c), §33).

/// `cAgentSimulator + 0x406`: the redirect guard byte `CanRedirect`
/// (`0x5d6700`) / `DoRedirect` (`0x5df580`) honour. Byte-verified: both
/// prologues contain `80 BE 06 04 00 00 00` (`cmp byte [esi+0x406], 0`,
/// §29.1). While it is set the wrappers stay pure vanilla.
pub const SIM_REDIRECT_GUARD_OFFSET: u32 = 0x406;

/// Distinct links (`path[0]` changes) a pinned trip may pass while
/// `ScanStop` keeps rejecting non-target waypoints before its pin is
/// dropped (fail open to vanilla). Counted per link, not per entry, so a
/// dense avenue's many stop entries never exhaust it (§29.3: never stall
/// a car).
pub const MAX_PIN_REJECT_LINKS: u16 = 12;
/// Total rejected stop entries (any link) before a pin is dropped, so a
/// stationary car re-scanning the same link cannot reject forever.
pub const MAX_PIN_TOTAL_REJECTS: u16 = 48;
/// Legacy name of [`MAX_PIN_REJECT_LINKS`].
pub const MAX_PIN_REJECTS: u16 = MAX_PIN_REJECT_LINKS;

/// Longest hash-bucket chain walked (agent map, occupancy map).
const MAX_CHAIN: u32 = 64;
/// Most entries read from one trip cargo map (§36.2: ~3 % of non-commuter car
/// trips carry 68–71 entries).
const MAX_CARGO_ENTRIES: u32 = 128;
/// Most `{mID, idx}` records scanned in the content DB (6,578 on Riverbend).
const MAX_CONTENT_RESOURCES: u32 = 1 << 16;
/// Most entries read from one unit resource map (live Riverbend mega-units
/// such as types 966–969 hold 1,026 entries).
const MAX_UNIT_RESOURCES: u32 = 2048;
/// Most waypoint entries read from one unit (`unit + 0x36c`).
const MAX_UNIT_WAYPOINTS: u32 = 64;
/// Most candidate keys read from one `rec92` (`+0xc`).
const MAX_REC_KEYS: u32 = 64;
/// Largest plausible pool key (`cartraffic + 0x120` length).
const MAX_POOL_KEYS: u32 = 1 << 16;
/// Largest plausible per-pool link-record count.
const MAX_LINK_RECORDS: u32 = 1 << 16;
/// Most stop entries read from one link record.
const MAX_STOP_ENTRIES: u32 = 4096;
/// Most waypoints the live roster maps (Riverbend: 12,053 pool-listed).
const MAX_MAPPED_WAYPOINTS: usize = 1 << 18;

/// Dirty units that trigger an incremental roster rebuild.
pub const ROSTER_DIRTY_REBUILD: u32 = 16;
/// Main ticks between two roster rebuilds (dirty-triggered).
pub const ROSTER_MIN_INTERVAL_TICKS: u32 = 4096;
/// Main ticks between two attempts while the city is not ready.
pub const ROSTER_RETRY_TICKS: u32 = 256;
/// Game minutes after which a built roster is refreshed even without any
/// trigger. What a build knows (pool roles, the waypoints the pools list,
/// the observed pool groups) changes through the day as shifts open and
/// close, and every other trigger depends on that knowledge already being
/// good: a roster built right after a load can otherwise stay thin all day
/// (§36.8). Riverbend's routing graph has 429 links, so a build is cheap.
pub const ROSTER_REFRESH_GAME_MINUTES: u32 = 60;

/// Worker cargo resource names (§33.3: FNV-1 of the lower-cased name,
/// resolved per city load from the content DB).
pub const WORKER_CARGO_NAMES: [&[u8]; 3] = [b"simworkerw1", b"simworkerw2", b"simworkerw3"];
/// §34.3 `[V]`: the trip's wealth tier on every car trip (`0x0ab4dfe1..e3`).
pub const CAR_TIER_NAMES: [&[u8]; 3] = [b"carw1", b"carw2", b"carw3"];
/// §34.3 `[V]`: mIDs of the return-home markers `2116` and `5516`
/// (uncracked names).
pub const RETURN_MARKER_MIDS: [u32; 2] = [0x1a3c_152f, 0x884b_a59e];
/// §34.1 `[V]`: residence role, `.amount` = workers living here per tier.
pub const RESIDENT_WORKER_NAMES: [&[u8]; 3] = [
    b"totalresidentworkersw1",
    b"totalresidentworkersw2",
    b"totalresidentworkersw3",
];
/// §34.1 `[V]`: workplace role (with [`WORKERS_NEEDED_NAMES`]), `.amount` =
/// jobs per tier.
pub const JOBS_NAMES: [&[u8]; 3] = [b"jobsw1", b"jobsw2", b"jobsw3"];
/// §34.1 `[V]`: second workplace declaration.
pub const WORKERS_NEEDED_NAMES: [&[u8]; 3] =
    [b"workersneededw1", b"workersneededw2", b"workersneededw3"];

/// Verified (§14 / §29.1 / §33.2) `veh -> sim -> {transactions, content}`
/// chain. Every value comes from the Phase 1b bus layout
/// ([`crate::bus_dispatch::BusLayout`], live-verified) plus the
/// byte-verified [`SIM_REDIRECT_GUARD_OFFSET`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OdTransChain {
    /// `cTransportVehicle + 0x44`: `cAgentSimulator*`.
    pub vehicle_sim_offset: u32,
    /// `cAgentSimulator` vtable (`0xd20888`).
    pub sim_vtable: u32,
    /// `sim + 0x406`: redirect guard byte.
    pub sim_guard_offset: u32,
    /// `sim + 0x165c`: `std::vector<u32>` transaction generations (bit 0 = free).
    pub sim_trans_gen_vec_offset: u32,
    /// `sim + 0x166c`: base of the 200-byte (`0xc8`) transaction records
    /// (§33.2 `[V]`; *not* `sim + 0x164c`).
    pub sim_trans_base_offset: u32,
    /// Transaction record stride (`0xc8`).
    pub trans_stride: u32,
    /// `[sim + 0x10]`: content DB.
    pub sim_content_offset: u32,
    /// Content DB vtable (`0xd20ca0`).
    pub content_vtable: u32,
}

impl OdTransChain {
    /// The chain from a verified bus layout (same build profile).
    #[must_use]
    pub const fn from_bus(b: &crate::bus_dispatch::BusLayout) -> Self {
        Self {
            vehicle_sim_offset: b.vehicle_sim_offset,
            sim_vtable: b.sim_vtable,
            sim_guard_offset: SIM_REDIRECT_GUARD_OFFSET,
            sim_trans_gen_vec_offset: b.sim_trans_gen_vec_offset,
            sim_trans_base_offset: b.sim_trans_base_offset,
            trans_stride: b.trans_stride,
            sim_content_offset: b.sim_content_offset,
            content_vtable: b.content_vtable,
        }
    }
}

/// Write-once live target of the OD wrappers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OdLiveTarget {
    /// [`crate::profiles::resolve_od_persist`]-verified layout (§29.3 / §33).
    pub layout: OdPersistLayout,
    /// Cartraffic handler ID (`0x54ABDF8C`).
    pub car_handler: u32,
    /// Verified `cTransportVehicle` vtable.
    pub vehicle_vtable: u32,
    /// Verified transaction / content chain.
    pub chain: OdTransChain,
}

/// Why the live glue fell back to vanilla before reaching the controller
/// (not an error, not counted).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OdLiveSkip {
    /// Not the cartraffic instance / not a car trip.
    NotCars,
    /// `sim + 0x406` redirect guard set.
    SimGuard,
    /// Transaction slot is free (generation bit 0).
    FreeSlot,
}

/// Engine data that failed validation (counted as `errors`, vanilla runs).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OdLiveError {
    /// Memory at this address could not be read.
    Unreadable(u32),
    /// `[veh]` is not the verified `cTransportVehicle` vtable.
    ForeignVehicle(u32),
    /// `[veh + 0x44]` is null or not `cAgentSimulator`.
    ForeignSim(u32),
    /// `trans_idx` outside the generation vector.
    BadTransIdx(u32),
    /// `[agent]` is not `cVehicleAgent`, or the agent is not in `veh`'s
    /// `transIdx -> agent` map.
    BadAgent(u32),
    /// A container header (vector / hash map) is inconsistent.
    BadContainer(u32),
}

fn rd_u32<M: EngineMemory + ?Sized>(mem: &M, addr: u32) -> Result<u32, OdLiveError> {
    mem.read_pod::<u32>(addr)
        .ok_or(OdLiveError::Unreadable(addr))
}

/// Validates `veh` (vtable, cartraffic handler) and returns its simulator,
/// or a skip ([`OdLiveSkip::NotCars`] for a foreign vehicle vtable or
/// handler, [`OdLiveSkip::SimGuard`] when the redirect guard is set).
pub fn live_sim<M: EngineMemory + ?Sized>(
    mem: &M,
    t: &OdLiveTarget,
    veh: u32,
) -> Result<Result<u32, OdLiveSkip>, OdLiveError> {
    // A foreign vtable is another vehicle subclass (drones, boats, …):
    // not ours, not an error (matches `hyst_replan`).
    if rd_u32(mem, veh)? != t.vehicle_vtable {
        return Ok(Err(OdLiveSkip::NotCars));
    }
    if rd_u32(mem, veh.wrapping_add(t.layout.vehicle_handler_offset))? != t.car_handler {
        return Ok(Err(OdLiveSkip::NotCars));
    }
    let sim = rd_u32(mem, veh.wrapping_add(t.chain.vehicle_sim_offset))?;
    if sim == 0 {
        return Err(OdLiveError::ForeignSim(0));
    }
    let svt = rd_u32(mem, sim)?;
    if svt != t.chain.sim_vtable {
        return Err(OdLiveError::ForeignSim(svt));
    }
    let g = sim.wrapping_add(t.chain.sim_guard_offset);
    let guard = mem.read_pod::<u8>(g).ok_or(OdLiveError::Unreadable(g))?;
    if guard != 0 {
        return Ok(Err(OdLiveSkip::SimGuard));
    }
    Ok(Ok(sim))
}

/// `[sim + 0x166c] + trans_idx * 200`, bounds-checked against the
/// generation vector `[sim + 0x165c]` (§29.3 risk: the vector grows).
/// Skips free slots (generation bit 0).
pub fn resolve_trans_addr<M: EngineMemory + ?Sized>(
    mem: &M,
    chain: &OdTransChain,
    sim: u32,
    trans_idx: u32,
) -> Result<Result<u32, OdLiveSkip>, OdLiveError> {
    let gv = sim.wrapping_add(chain.sim_trans_gen_vec_offset);
    let (begin, end) = (rd_u32(mem, gv)?, rd_u32(mem, gv.wrapping_add(4))?);
    if begin == 0 || end < begin || !(end - begin).is_multiple_of(4) {
        return Err(OdLiveError::BadTransIdx(trans_idx));
    }
    if trans_idx >= (end - begin) / 4 {
        return Err(OdLiveError::BadTransIdx(trans_idx));
    }
    let generation = rd_u32(mem, begin.wrapping_add(trans_idx * 4))?;
    if generation & 1 != 0 {
        return Ok(Err(OdLiveSkip::FreeSlot));
    }
    let base = rd_u32(mem, sim.wrapping_add(chain.sim_trans_base_offset))?;
    trans_idx
        .checked_mul(chain.trans_stride)
        .and_then(|o| base.checked_add(o))
        .filter(|_| base != 0)
        .map(Ok)
        .ok_or(OdLiveError::BadTransIdx(trans_idx))
}

/// The first managed worker cargo resource (`amount > 0`, in `cargo_map`)
/// of the car trip at `trans_addr` (§33.2 / §33.3): `Ok(None)` for
/// shoppers, freight, empty or non-car trips (vanilla, not an error).
pub fn read_trip_worker_cargo<M: EngineMemory + ?Sized>(
    mem: &M,
    t: &OdLiveTarget,
    trans_addr: u32,
    cargo_map: &CargoMap,
) -> Result<Option<u16>, OdLiveError> {
    let l = &t.layout;
    if rd_u32(mem, trans_addr.wrapping_add(l.trans_handler_offset))? != t.car_handler {
        return Ok(None);
    }
    let map = trans_addr.wrapping_add(l.trans_cargo_map_offset);
    let (eb, ee) = (rd_u32(mem, map)?, rd_u32(mem, map.wrapping_add(4))?);
    let stride = l.resource_entry_stride;
    if ee < eb || stride == 0 || !(ee - eb).is_multiple_of(stride) {
        return Err(OdLiveError::BadContainer(map));
    }
    let n = (ee - eb) / stride;
    if n > MAX_CARGO_ENTRIES {
        // §36.2: oversized cargo maps are non-commuter trips; treat as
        // unmanaged pass-through instead of an error.
        return Ok(None);
    }
    for i in 0..n {
        let e = eb.wrapping_add(i * stride);
        let res = mem.read_pod::<u16>(e).ok_or(OdLiveError::Unreadable(e))?;
        let amt = e.wrapping_add(l.resource_entry_amount_offset);
        let amount = mem
            .read_pod::<i32>(amt)
            .ok_or(OdLiveError::Unreadable(amt))?;
        if amount > 0 && cargo_map.contains(res) {
            return Ok(Some(res));
        }
    }
    Ok(None)
}

/// One-pass §34.3 cargo summary of the car trip at `trans_addr` (items
/// with `amount > 0`): `Ok(None)` for non-car trips (vanilla).
pub fn read_trip_cargo<M: EngineMemory + ?Sized>(
    mem: &M,
    t: &OdLiveTarget,
    trans_addr: u32,
    cargo_map: &CargoMap,
) -> Result<Option<TripCargo>, OdLiveError> {
    let l = &t.layout;
    if rd_u32(mem, trans_addr.wrapping_add(l.trans_handler_offset))? != t.car_handler {
        return Ok(None);
    }
    let map = trans_addr.wrapping_add(l.trans_cargo_map_offset);
    let (eb, ee) = (rd_u32(mem, map)?, rd_u32(mem, map.wrapping_add(4))?);
    let stride = l.resource_entry_stride;
    if ee < eb || stride == 0 || !(ee - eb).is_multiple_of(stride) {
        return Err(OdLiveError::BadContainer(map));
    }
    let n = (ee - eb) / stride;
    if n > MAX_CARGO_ENTRIES {
        // §36.2: oversized cargo maps are non-commuter trips; treat as
        // unmanaged pass-through instead of an error.
        return Ok(None);
    }
    let mut acc = TripCargo::default();
    for i in 0..n {
        let e = eb.wrapping_add(i * stride);
        let res = mem.read_pod::<u16>(e).ok_or(OdLiveError::Unreadable(e))?;
        let amt = e.wrapping_add(l.resource_entry_amount_offset);
        let amount = mem
            .read_pod::<i32>(amt)
            .ok_or(OdLiveError::Unreadable(amt))?;
        if amount > 0 {
            cargo_map.observe(res, &mut acc);
        }
    }
    Ok(Some(acc))
}

/// `[[veh + 0xc] + 0x14] + transIdx * 0x5c`, bounds-checked.
pub fn rec92_addr<M: EngineMemory + ?Sized>(
    mem: &M,
    l: &OdPersistLayout,
    veh: u32,
    trans_idx: u32,
) -> Result<u32, OdLiveError> {
    let owner = rd_u32(mem, veh.wrapping_add(l.rec92_owner_offset))?;
    let vec = owner.wrapping_add(l.rec92_vec_offset);
    let (b, e) = (rd_u32(mem, vec)?, rd_u32(mem, vec.wrapping_add(4))?);
    trans_idx
        .checked_mul(l.rec92_stride)
        .and_then(|o| b.checked_add(o))
        .filter(|r| b != 0 && r.checked_add(l.rec92_stride).is_some_and(|x| x <= e))
        .ok_or(OdLiveError::BadTransIdx(trans_idx))
}

/// The `cVehiclePathPool` of `key` read from `cartraffic + 0x120` (key ->
/// pool index) and the pool deque (`+0x1f8` begin iterator), exactly like
/// `rpm_pools_census.py` (§27). Read-only (never calls `vf[0xf4]`, which
/// may create a pool). `Ok(None)` when the key has no pool.
pub fn pool_by_key<M: EngineMemory + ?Sized>(
    mem: &M,
    l: &OdPersistLayout,
    veh: u32,
    key: u32,
) -> Result<Option<u32>, OdLiveError> {
    let km = veh.wrapping_add(l.vehicle_pool_keymap_offset);
    let (b, e) = (rd_u32(mem, km)?, rd_u32(mem, km.wrapping_add(4))?);
    if b == 0 || e < b || !(e - b).is_multiple_of(4) || (e - b) / 4 > MAX_POOL_KEYS {
        return Err(OdLiveError::BadContainer(km));
    }
    if key >= (e - b) / 4 {
        return Ok(None);
    }
    let pa = b.wrapping_add(key * 4);
    let pi = mem.read_pod::<i32>(pa).ok_or(OdLiveError::Unreadable(pa))?;
    let Ok(pi) = u32::try_from(pi) else {
        return Ok(None);
    };
    let it = veh.wrapping_add(l.vehicle_pool_deque_iter_offset);
    let (cur, first, node) = (
        rd_u32(mem, it)?,
        rd_u32(mem, it.wrapping_add(4))?,
        rd_u32(mem, it.wrapping_add(12))?,
    );
    let (stride, per) = (l.pool_stride, l.pools_per_block);
    if stride == 0 || per == 0 || cur < first || !(cur - first).is_multiple_of(stride) || node == 0
    {
        return Err(OdLiveError::BadContainer(it));
    }
    let j = (cur - first) / stride + pi;
    let block = rd_u32(mem, node.wrapping_add((j / per) * 4))?;
    if block == 0 {
        return Err(OdLiveError::BadContainer(node));
    }
    let pool = block.wrapping_add((j % per) * stride);
    if rd_u32(mem, pool)? != l.pool_vtable {
        return Err(OdLiveError::BadContainer(pool));
    }
    Ok(Some(pool))
}

/// The pool key `SelectKey` (`0x83c570`, §33.2 `[V]`) is about to store in
/// `rec92 + 0x30`: the first candidate key (`rec + 0xc..+0x10`) whose pool
/// has `pool + 0x30 > 0`, else the old `rec + 0x30` (no RNG involved, so
/// the prediction is exact).
pub fn predict_pool_key<M: EngineMemory + ?Sized>(
    mem: &M,
    l: &OdPersistLayout,
    veh: u32,
    trans_idx: u32,
) -> Result<u32, OdLiveError> {
    let rec = rec92_addr(mem, l, veh, trans_idx)?;
    let kv = rec.wrapping_add(l.rec92_keys_vec_offset);
    let (b, e) = (rd_u32(mem, kv)?, rd_u32(mem, kv.wrapping_add(4))?);
    if e < b || !(e - b).is_multiple_of(4) || (e - b) / 4 > MAX_REC_KEYS {
        return Err(OdLiveError::BadContainer(kv));
    }
    for i in 0..(e - b) / 4 {
        let key = rd_u32(mem, b.wrapping_add(i * 4))?;
        if let Some(pool) = pool_by_key(mem, l, veh, key)? {
            let fa = pool.wrapping_add(l.pool_free_capacity_offset);
            let free = mem.read_pod::<i32>(fa).ok_or(OdLiveError::Unreadable(fa))?;
            if free > 0 {
                return Ok(key);
            }
        }
    }
    rd_u32(mem, rec.wrapping_add(l.rec92_pool_key_offset))
}

/// `transIdx` of `agent` through `veh`'s verified `hash_map<u32 transIdx,
/// cVehicleAgent>` (`veh + 0x1d0`; agents are stored inline at `node + 4`):
/// reads the key at `agent - 4`, then proves it by walking that key's
/// bucket chain (bounded) back to the same node.
pub fn agent_trans_idx<M: EngineMemory + ?Sized>(
    mem: &M,
    l: &OdPersistLayout,
    veh: u32,
    agent: u32,
) -> Result<u32, OdLiveError> {
    if agent < l.agent_node_value_offset || !agent.is_multiple_of(4) {
        return Err(OdLiveError::BadAgent(agent));
    }
    let avt = rd_u32(mem, agent)?;
    if avt != l.agent_vtable {
        return Err(OdLiveError::BadAgent(agent));
    }
    let node = agent - l.agent_node_value_offset;
    let key = rd_u32(mem, node)?;
    let count = rd_u32(mem, veh.wrapping_add(l.agent_map_bucket_count_offset))?;
    let buckets = rd_u32(mem, veh.wrapping_add(l.agent_map_buckets_offset))?;
    if count == 0 || buckets == 0 {
        return Err(OdLiveError::BadContainer(veh));
    }
    let mut n = rd_u32(mem, buckets.wrapping_add((key % count) * 4))?;
    for _ in 0..MAX_CHAIN {
        if n == 0 {
            break;
        }
        if n == node {
            return Ok(key);
        }
        n = rd_u32(mem, n.wrapping_add(l.agent_node_next_offset))?;
    }
    Err(OdLiveError::BadAgent(agent))
}

/// Every §33.3 / §34 resource index the live roster needs, resolved per
/// city from the content DB (zero hard-coded indices).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OdResourceIds {
    /// Trip cargo classification (`simworkerw`, `carw`, return markers).
    pub cargo: CargoMap,
    /// `totalresidentworkersw1..3` (residence role).
    pub resident_workers: [u16; 3],
    /// `jobsw1..3` (workplace role).
    pub jobs: [u16; 3],
    /// `workersneededw1..3` (workplace role).
    pub workers_needed: [u16; 3],
}

impl OdResourceIds {
    /// `true` once every unit-role resource is known (roster can build).
    #[must_use]
    pub fn roster_ready(&self) -> bool {
        [self.resident_workers, self.jobs, self.workers_needed]
            .iter()
            .all(|a| !a.contains(&CARGO_ID_UNSET))
    }
}

/// Resolves [`OdResourceIds`] by mID from the content DB's sorted `{mID,
/// idx}` vector (`[[sim + 0x10] + 0x90]`, §33.3). Cold path (once per
/// city), zero-alloc. `None` if any `simworkerw` tier is missing or the DB
/// is inconsistent; the other IDs stay [`CARGO_ID_UNSET`] when absent.
pub fn resolve_od_resources<M: EngineMemory + ?Sized>(
    mem: &M,
    t: &OdLiveTarget,
    sim: u32,
) -> Option<OdResourceIds> {
    let db = mem.read_pod::<u32>(sim.wrapping_add(t.chain.sim_content_offset))?;
    if db == 0 || mem.read_pod::<u32>(db)? != t.chain.content_vtable {
        return None;
    }
    let v = db.wrapping_add(t.layout.content_mid_vec_offset);
    let (b, e) = (
        mem.read_pod::<u32>(v)?,
        mem.read_pod::<u32>(v.wrapping_add(4))?,
    );
    if b == 0 || e < b || !(e - b).is_multiple_of(8) || (e - b) / 8 > MAX_CONTENT_RESOURCES {
        return None;
    }
    let h = |n: [&[u8]; 3]| n.map(crate::bus_dispatch::fnv1_lower);
    let groups: [[u32; 3]; 5] = [
        h(WORKER_CARGO_NAMES),
        h(CAR_TIER_NAMES),
        h(RESIDENT_WORKER_NAMES),
        h(JOBS_NAMES),
        h(WORKERS_NEEDED_NAMES),
    ];
    let mut ids = [[CARGO_ID_UNSET; 3]; 5];
    let mut markers = [CARGO_ID_UNSET; 2];
    let to_id = |idx: i32| u16::try_from(idx).ok().filter(|&x| x < 0x8000);
    for i in 0..(e - b) / 8 {
        let rec = b.wrapping_add(i * 8);
        let mid = mem.read_pod::<u32>(rec)?;
        let hit_group = groups
            .iter()
            .enumerate()
            .find_map(|(g, w)| w.iter().position(|&x| x == mid).map(|tier| (g, tier)));
        let hit_marker = RETURN_MARKER_MIDS.iter().position(|&x| x == mid);
        if hit_group.is_none() && hit_marker.is_none() {
            continue;
        }
        let idx = to_id(mem.read_pod::<i32>(rec.wrapping_add(4))?)?;
        if let Some((g, tier)) = hit_group {
            ids[g][tier] = idx;
        }
        if let Some(m) = hit_marker {
            markers[m] = idx;
        }
    }
    if ids[0].contains(&CARGO_ID_UNSET) {
        return None;
    }
    let car = if ids[1].contains(&CARGO_ID_UNSET) || markers.contains(&CARGO_ID_UNSET) {
        // Return-home classification needs all five; without them only
        // outbound commutes are pinned.
        ([CARGO_ID_UNSET; 3], [CARGO_ID_UNSET; 2])
    } else {
        (ids[1], markers)
    };
    Some(OdResourceIds {
        cargo: CargoMap::live(ids[0], car.0, car.1),
        resident_workers: ids[2],
        jobs: ids[3],
        workers_needed: ids[4],
    })
}

/// Worker cargo map only (see [`resolve_od_resources`]).
pub fn resolve_worker_cargo_map<M: EngineMemory + ?Sized>(
    mem: &M,
    t: &OdLiveTarget,
    sim: u32,
) -> Option<CargoMap> {
    resolve_od_resources(mem, t, sim).map(|r| r.cargo)
}

/// Live spare-capacity oracle (§33.1 `[V]`): `[wp + 0xc] - occ(wpId)+4`
/// with `wp = [sim + 0x2dc] + wpId * 32` and `occ` found in the
/// `veh + 0x64` occupancy hash map. A waypoint with no occupancy node is
/// one `ScanStop` would reject: `Some(0)` (full, fail open).
#[derive(Debug)]
pub struct LiveWaypointCapacity<'a, M: EngineMemory + ?Sized> {
    /// Engine memory.
    pub mem: &'a M,
    /// Verified layout.
    pub layout: &'a OdPersistLayout,
    /// The `cTransportVehicle` (owner of the occupancy map).
    pub veh: u32,
    /// Its simulator.
    pub sim: u32,
}

impl<M: EngineMemory + ?Sized> LiveWaypointCapacity<'_, M> {
    fn spare(&self, wp_id: u32) -> Result<u32, OdLiveError> {
        let l = self.layout;
        let key = i32::try_from(wp_id).map_err(|_| OdLiveError::BadContainer(wp_id))?;
        let wps = rd_u32(self.mem, self.sim.wrapping_add(l.sim_waypoints_offset))?;
        if wps == 0 {
            return Err(OdLiveError::BadContainer(self.sim));
        }
        let wp = wp_id
            .checked_mul(l.waypoint_stride)
            .and_then(|o| wps.checked_add(o))
            .ok_or(OdLiveError::BadContainer(wp_id))?;
        let ca = wp.wrapping_add(l.waypoint_capacity_offset);
        let cap = self
            .mem
            .read_pod::<i32>(ca)
            .ok_or(OdLiveError::Unreadable(ca))?;
        if cap <= 0 {
            return Ok(0);
        }
        let map = self.veh.wrapping_add(l.vehicle_occupancy_offset);
        let buckets = rd_u32(self.mem, map.wrapping_add(l.occupancy_buckets_offset))?;
        let count = rd_u32(self.mem, map.wrapping_add(l.occupancy_bucket_count_offset))?;
        if buckets == 0 || count == 0 {
            return Err(OdLiveError::BadContainer(map));
        }
        let mut n = rd_u32(self.mem, buckets.wrapping_add((wp_id % count) * 4))?;
        for _ in 0..MAX_CHAIN {
            if n == 0 {
                return Ok(0);
            }
            if rd_u32(self.mem, n.wrapping_add(l.occupancy_node_key_offset))? as i32 == key {
                let occ = rd_u32(self.mem, n.wrapping_add(l.occupancy_node_value_offset))?;
                let ra = occ.wrapping_add(l.occupancy_reserved_offset);
                let reserved = self
                    .mem
                    .read_pod::<i32>(ra)
                    .ok_or(OdLiveError::Unreadable(ra))?;
                return Ok(u32::try_from(cap.saturating_sub(reserved)).unwrap_or(0));
            }
            n = rd_u32(self.mem, n.wrapping_add(l.occupancy_node_next_offset))?;
        }
        Err(OdLiveError::BadContainer(map))
    }
}

impl<M: EngineMemory + ?Sized> WaypointCapacity for LiveWaypointCapacity<'_, M> {
    fn spare_capacity(&mut self, target_wp: u32, _target_link_end: i32) -> Option<u32> {
        self.spare(target_wp).ok()
    }
}

// ---------------------------------------------------------------------------
// §34 live roster builder (cold path, main thread).

/// One live residence / workplace of the roster builder.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RosterUnit {
    /// Unit index (`[sim + 0x554]` slot).
    pub unit: u32,
    /// Per-tier absolute capacity: workers living here (residence,
    /// `totalresidentworkersw{t}.amount`) or jobs (workplace,
    /// `jobsw{t}.amount`).
    pub amount: [u32; 3],
    /// Car waypoints `(wpId, link_end, pool_key)` of the unit (primary first).
    pub wps: [(u32, i32, u32); 1 + MAX_ALT_WAYPOINTS],
    /// Valid entries in [`Self::wps`].
    pub n_wps: u8,
}

impl RosterUnit {
    /// Primary half-edge (`-1` if none).
    #[must_use]
    pub fn link_end(&self) -> i32 {
        if self.n_wps == 0 { -1 } else { self.wps[0].1 }
    }

    fn endpoint(&self) -> UnitEndpoint {
        let (wp, le, pk) = self.wps[0];
        let mut ep = UnitEndpoint::live(self.unit, 1, wp, le).with_pool(pk);
        for (i, a) in ep.alt.iter_mut().enumerate() {
            if i + 1 < usize::from(self.n_wps) {
                let (wp, le, pk) = self.wps[i + 1];
                *a = AltWaypoint {
                    waypoint_id: wp,
                    link_end: le,
                    pool_key: pk,
                };
            }
        }
        ep
    }
}

/// `wpId -> (pool_key, link*2|end)` from the pools' stop lists.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct WpLink {
    wp: u32,
    pool_key: u32,
    link_end: i32,
}

/// Why a roster build ran (the strongest reason when several hold).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RosterTrigger {
    /// The first build of this city (or after a topology change).
    #[default]
    First,
    /// A commuter was offered a pool whose role was stale.
    StaleRoles,
    /// A new commuter pool group was learned.
    NewGroup,
    /// Enough units changed ([`ROSTER_DIRTY_REBUILD`]).
    DirtyUnits,
    /// The periodic refresh ([`ROSTER_REFRESH_GAME_MINUTES`]).
    Refresh,
}

impl RosterTrigger {
    /// Short log name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::First => "first",
            Self::StaleRoles => "stale-roles",
            Self::NewGroup => "new-group",
            Self::DirtyUnits => "dirty-units",
            Self::Refresh => "refresh",
        }
    }
}

/// What one roster build produced.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RosterReport {
    /// Residences with workers and a mapped car waypoint.
    pub residences: u32,
    /// Workplaces with jobs and a mapped car waypoint.
    pub workplaces: u32,
    /// Waypoints mapped from the pools.
    pub wp_mapped: u32,
    /// Outbound bindings loaded.
    pub outbound: u32,
    /// Return-home bindings loaded.
    pub returns: u32,
    /// Workers matched (sum of outbound quotas).
    pub matched_workers: u64,
    /// Workers left unmatched by the detour cap / capacity.
    pub unmatched_workers: u64,
    /// Live car pools per role (§36.4).
    pub pool_roles: PoolRoleCounts,
    /// Observed outbound commuter pool groups per tier (W1..W3).
    pub groups_out: [u8; 3],
    /// Observed return-home commuter pool groups per tier (W1..W3).
    pub groups_ret: [u8; 3],
    /// New groups seeded from live commuter trips by this build.
    pub groups_seeded: u32,
    /// Groups dropped so far because a `(direction, tier)` slot was full.
    pub groups_dropped: u32,
    /// Commuter calls that marked the pool roles stale before this build
    /// (`0`: not a stale-role rebuild).
    pub roles_stale_hits: u32,
    /// Stale-role rebuilds so far (this city).
    pub roles_stale_rebuilds: u32,
    /// Why this build ran.
    pub trigger: RosterTrigger,
    /// Game-minute counter (`sim + 0x17a0`) at the build (`None` if it
    /// could not be read).
    pub game_minute: Option<u32>,
    /// Wall time the build took, in microseconds (saturating).
    pub build_micros: u32,
}

/// Reusable roster-builder buffers (capacity kept across rebuilds, so a
/// steady-state rebuild of a same-sized city does not allocate).
#[derive(Debug, Default)]
pub struct RosterScratch {
    wp_links: Vec<WpLink>,
    /// Union of every `(wp, pool, link_end)` mapping seen by the builds of
    /// this city / topology (a closed shift's pool lists no waypoint, so a
    /// build during the opposite shift would otherwise lose its units).
    /// Cleared by [`Self::forget_waypoints`] (city reload, topology change).
    wp_union: Vec<WpLink>,
    recs: Vec<[u32; 5]>,
    entries: Vec<[u32; 2]>,
    res_entries: Vec<[u32; 3]>,
    unit_wps: Vec<[u32; 2]>,
    /// Residences of the last build.
    pub res: Vec<RosterUnit>,
    /// Workplaces of the last build.
    pub jobs: Vec<RosterUnit>,
    field: Vec<f32>,
    /// `d(home r -> job w)`, row-major `r * W + w`.
    pub d_rw: Vec<f32>,
    /// `d(job w -> home r)`, row-major `w * R + r`.
    pub d_wr: Vec<f32>,
    pairs: Vec<(f32, u32, u32)>,
    rem_supply: Vec<u32>,
    rem_cap: Vec<u32>,
    nearest: Vec<f32>,
    endpoints: Vec<UnitEndpoint>,
    out_b: Vec<(u32, PersistentBinding)>,
    ret_b: Vec<(u32, PersistentBinding)>,
    /// Per pool key: `[pool exists, residence wps, workplace wps, mapped
    /// wps]` (`mapped` = every waypoint the pool lists, any owner).
    pool_counts: Vec<[u32; 4]>,
    /// Per unit index: `1` residence, `2` workplace, `0` neither (pool
    /// role classification from `wp + 4`).
    unit_role: Vec<u8>,
    /// Per workplace / residence: its waypoint in the current pool group.
    job_sel: Vec<(u32, i32, u32)>,
    res_sel: Vec<(u32, i32, u32)>,
    /// Outbound `(r, w, quota)` pairs of one tier (symmetric returns).
    sym: Vec<(u32, u32, u32)>,
    /// Per residence: most workers matched in any one group.
    best: Vec<u32>,
    /// Per workplace: distance to its nearest eligible home.
    back0: Vec<f32>,
}

impl RosterScratch {
    /// Forgets the per-city waypoint union (city reload / road topology
    /// change: link ends and waypoints may have been renumbered). Keeps
    /// capacity.
    pub fn forget_waypoints(&mut self) {
        self.wp_union.clear();
    }

    /// Waypoints in the per-city union.
    #[must_use]
    pub fn known_waypoints(&self) -> usize {
        self.wp_union.len()
    }
}

/// Network-distance matcher (§34 fan-out consensus, VMT-safe) without
/// pool roles: every unit binds on its primary waypoint (see
/// [`match_roster_with`]). Cold path; reuses `scratch` buffers.
pub fn match_roster(cfg: &OdPersistConfig, scratch: &mut RosterScratch) -> RosterReport {
    match_roster_with(cfg, &PoolTopology::unpopulated(), scratch)
}

/// Which waypoint of a unit a binding targets.
#[derive(Clone, Copy, Debug)]
enum PoolSel<'a> {
    /// Legacy: the unit's primary waypoint.
    Primary,
    /// The unit's first waypoint in a pool of this role.
    Role(PoolRole),
    /// The unit's waypoint in the first pool of this observed group.
    Group(&'a PoolGroup),
}

/// No waypoint for the current [`PoolSel`].
const NO_WP: (u32, i32, u32) = (u32::MAX, -1, POOL_KEY_ANY);

fn unit_wp(u: &RosterUnit, sel: PoolSel<'_>, topo: &PoolTopology) -> (u32, i32, u32) {
    let wps = &u.wps[..usize::from(u.n_wps).min(u.wps.len())];
    let hit = match sel {
        PoolSel::Primary => wps.first().copied(),
        PoolSel::Role(role) => wps.iter().copied().find(|w| topo.role(w.2) == role),
        PoolSel::Group(g) => g
            .keys()
            .iter()
            .find_map(|&k| wps.iter().copied().find(|w| w.2 == k)),
    };
    hit.filter(|w| w.1 >= 0).unwrap_or(NO_WP)
}

/// Sorts by `(source, dest, wealth, pool)` and merges duplicates (largest
/// quota, smallest detour), so each source is one contiguous run for
/// [`AssignmentTable::load_direct`]. In place, zero-alloc.
fn dedup_bindings(v: &mut Vec<(u32, PersistentBinding)>) {
    v.sort_unstable_by_key(|b| (b.0, b.1.dest_unit, b.1.wealth, b.1.pool_key));
    v.dedup_by(|a, b| {
        let same = a.0 == b.0
            && a.1.dest_unit == b.1.dest_unit
            && a.1.wealth == b.1.wealth
            && a.1.pool_key == b.1.pool_key;
        if same {
            b.1.quota = b.1.quota.max(a.1.quota);
            b.1.detour_m = b.1.detour_m.min(a.1.detour_m);
        }
        same
    });
}

/// Network-distance matcher (§34 fan-out consensus, VMT-safe), aware of
/// the §36.4 purpose-typed pools:
///
/// * **absolute** per-tier capacities (`res.amount` workers, `jobs.amount`
///   jobs), never demand-normalised quotas;
/// * pairs ranked by real road distance `d_rw` (mirrored graph lengths);
/// * a hard **per-origin detour cap**: a residence `r` may only bind to `w`
///   if `d(r, w) <= max(ratio * d(r, nearest eligible job of that tier), d +
///   extra)`; pairs above it stay unmatched (vanilla), so VMT can never
///   blow up;
/// * greedy shortest-first fill (capacity-feasible, deterministic);
/// * **outbound**, once per observed outbound pool group `G` of the tier
///   (fresh capacities each time, since a trip is only ever offered one
///   group): only workplaces with a waypoint in `G` are eligible, and the
///   binding targets that waypoint (its exact pool). Without observed
///   groups, workplaces with a [`PoolRole::JobOnly`] waypoint; without pool
///   roles (`topo` unpopulated), every workplace on its primary waypoint;
/// * **return home**, once per observed return group `H`: first the
///   reverse `w -> r` of each outbound pair whose home has a waypoint in
///   `H` (within `w`'s detour cap, capacity-bounded), then `w`'s remaining
///   jobs to the nearest homes in `H` within the cap. Without observed
///   groups, only the symmetric reverses, on [`PoolRole::ResOnly`]
///   waypoints (or the primary one without pool roles).
///
/// Bindings are deduplicated on `(source, dest, wealth, pool)` and sorted
/// by source. Cold path; reuses `scratch` buffers.
#[allow(clippy::too_many_lines)]
pub fn match_roster_with(
    cfg: &OdPersistConfig,
    topo: &PoolTopology,
    scratch: &mut RosterScratch,
) -> RosterReport {
    let RosterScratch {
        res,
        jobs,
        d_rw,
        d_wr,
        pairs,
        rem_supply,
        rem_cap,
        nearest,
        endpoints,
        out_b,
        ret_b,
        job_sel,
        res_sel,
        sym,
        best,
        back0,
        ..
    } = scratch;
    let (nr, nw) = (res.len(), jobs.len());
    out_b.clear();
    ret_b.clear();
    endpoints.clear();
    endpoints.extend(res.iter().chain(jobs.iter()).map(RosterUnit::endpoint));
    let mut report = RosterReport {
        residences: nr as u32,
        workplaces: nw as u32,
        ..RosterReport::default()
    };
    if nr == 0 || nw == 0 || d_rw.len() < nr * nw || d_wr.len() < nr * nw {
        report.unmatched_workers = res
            .iter()
            .map(|r| r.amount.iter().map(|&a| u64::from(a)).sum::<u64>())
            .sum();
        return report;
    }
    let fallback = |role: PoolRole| {
        if topo.is_populated() && topo.has_role(role) {
            PoolSel::Role(role)
        } else {
            PoolSel::Primary
        }
    };
    let cap_m = |d: f32| d.max(0.0).min(u32::MAX as f32) as u32;
    for wealth in Wealth::ALL {
        let t = wealth.index();
        sym.clear();
        best.clear();
        best.resize(nr, 0);

        // Outbound: one greedy pass per observed pool group.
        let groups = topo.groups(TripDirection::Outbound, wealth);
        for gi in 0..groups.len().max(1) {
            let sel = groups
                .get(gi)
                .map_or(fallback(PoolRole::JobOnly), PoolSel::Group);
            job_sel.clear();
            job_sel.extend(jobs.iter().map(|j| {
                if j.amount[t] > 0 {
                    unit_wp(j, sel, topo)
                } else {
                    NO_WP
                }
            }));
            if job_sel.iter().all(|x| x.0 == u32::MAX) {
                continue;
            }
            // Nearest eligible job of this tier per residence.
            nearest.clear();
            nearest.extend((0..nr).map(|r| {
                (0..nw)
                    .filter(|&w| job_sel[w].0 != u32::MAX)
                    .map(|w| d_rw[r * nw + w])
                    .fold(f32::INFINITY, f32::min)
            }));
            pairs.clear();
            for r in 0..nr {
                if res[r].amount[t] == 0 {
                    continue;
                }
                let d0 = nearest[r];
                for w in 0..nw {
                    let d = d_rw[r * nw + w];
                    if job_sel[w].0 != u32::MAX && cfg.within_detour_cap(d, d0) {
                        pairs.push((d, r as u32, w as u32));
                    }
                }
            }
            pairs.sort_unstable_by(|a, b| {
                a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2))
            });
            rem_supply.clear();
            rem_supply.extend(res.iter().map(|u| u.amount[t]));
            rem_cap.clear();
            rem_cap.extend(jobs.iter().map(|u| u.amount[t]));
            for &(d, r, w) in pairs.iter() {
                let (ri, wi) = (r as usize, w as usize);
                let q = rem_supply[ri].min(rem_cap[wi]);
                if q == 0 {
                    continue;
                }
                rem_supply[ri] -= q;
                rem_cap[wi] -= q;
                let (jwp, jle, jpk) = job_sel[wi];
                out_b.push((
                    res[ri].unit,
                    PersistentBinding {
                        dest_unit: jobs[wi].unit,
                        target_wp: jwp,
                        target_link_end: jle,
                        quota: q,
                        dispatched: 0,
                        wealth: t as u8,
                        stale: false,
                        pool_key: jpk,
                        detour_m: cap_m(d - nearest[ri]),
                    },
                ));
                sym.push((r, w, q));
            }
            for (b, (u, rem)) in best.iter_mut().zip(res.iter().zip(rem_supply.iter())) {
                *b = (*b).max(u.amount[t] - rem);
            }
        }
        let matched: u64 = best.iter().map(|&b| u64::from(b)).sum();
        let supply: u64 = res.iter().map(|u| u64::from(u.amount[t])).sum();
        report.matched_workers += matched;
        report.unmatched_workers += supply - matched;

        // Symmetric reverses: one per (home, job) pair, largest quota.
        sym.sort_unstable();
        sym.dedup_by(|a, b| {
            let same = a.0 == b.0 && a.1 == b.1;
            if same {
                b.2 = b.2.max(a.2);
            }
            same
        });

        // Return home: one pass per observed return pool group.
        let rgroups = topo.groups(TripDirection::ReturnHome, wealth);
        for gi in 0..rgroups.len().max(1) {
            let (sel, fill) = match rgroups.get(gi) {
                Some(g) => (PoolSel::Group(g), true),
                None => (fallback(PoolRole::ResOnly), false),
            };
            res_sel.clear();
            res_sel.extend(res.iter().map(|r| {
                if r.amount[t] > 0 {
                    unit_wp(r, sel, topo)
                } else {
                    NO_WP
                }
            }));
            if res_sel.iter().all(|x| x.0 == u32::MAX) {
                continue;
            }
            // Nearest eligible home per workplace (per-origin cap).
            back0.clear();
            back0.extend((0..nw).map(|w| {
                (0..nr)
                    .filter(|&r| res_sel[r].0 != u32::MAX)
                    .map(|r| d_wr[w * nr + r])
                    .fold(f32::INFINITY, f32::min)
            }));
            rem_supply.clear();
            rem_supply.extend(res.iter().map(|u| u.amount[t]));
            rem_cap.clear();
            rem_cap.extend(jobs.iter().map(|u| u.amount[t]));
            let mut emit = |ri: usize, wi: usize, q: u32, back: f32| {
                let (hwp, hle, hpk) = res_sel[ri];
                ret_b.push((
                    jobs[wi].unit,
                    PersistentBinding {
                        dest_unit: res[ri].unit,
                        target_wp: hwp,
                        target_link_end: hle,
                        quota: q,
                        dispatched: 0,
                        wealth: t as u8,
                        stale: false,
                        pool_key: hpk,
                        detour_m: cap_m(back - back0[wi]),
                    },
                ));
            };
            for &(r, w, q) in sym.iter() {
                let (ri, wi) = (r as usize, w as usize);
                let back = d_wr[wi * nr + ri];
                if res_sel[ri].0 == u32::MAX || !cfg.within_detour_cap(back, back0[wi]) {
                    continue;
                }
                let q = if fill {
                    q.min(rem_cap[wi]).min(rem_supply[ri])
                } else {
                    q
                };
                if q == 0 {
                    continue;
                }
                if fill {
                    rem_cap[wi] -= q;
                    rem_supply[ri] -= q;
                }
                emit(ri, wi, q, back);
            }
            if !fill {
                continue;
            }
            // The workplace's remaining jobs: nearest homes in the group.
            pairs.clear();
            for w in 0..nw {
                if rem_cap[w] == 0 {
                    continue;
                }
                for r in 0..nr {
                    let d = d_wr[w * nr + r];
                    if res_sel[r].0 != u32::MAX
                        && rem_supply[r] > 0
                        && cfg.within_detour_cap(d, back0[w])
                    {
                        pairs.push((d, w as u32, r as u32));
                    }
                }
            }
            pairs.sort_unstable_by(|a, b| {
                a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2))
            });
            for &(d, w, r) in pairs.iter() {
                let (wi, ri) = (w as usize, r as usize);
                let q = rem_supply[ri].min(rem_cap[wi]);
                if q == 0 {
                    continue;
                }
                rem_supply[ri] -= q;
                rem_cap[wi] -= q;
                emit(ri, wi, q, d);
            }
        }
    }
    dedup_bindings(out_b);
    dedup_bindings(ret_b);
    report.outbound = out_b.len() as u32;
    report.returns = ret_b.len() as u32;
    report
}

/// Fills `scratch.d_rw` / `d_wr` with real network road distances (base
/// link lengths, car turns only, no U-turns: one reverse field per
/// workplace and per residence over the mirrored graph, never Manhattan
/// across a river). An unmapped endpoint stays `+inf` (never matched).
pub fn fill_roster_distances(
    cache: &mut TargetRouteCache,
    graph: &RoadGraph,
    scratch: &mut RosterScratch,
) {
    let (nr, nw) = (scratch.res.len(), scratch.jobs.len());
    let n_slots = cache.max_graph_edges();
    scratch.field.clear();
    scratch.field.resize(n_slots, f32::INFINITY);
    scratch.d_rw.clear();
    scratch.d_rw.resize(nr * nw, f32::INFINITY);
    scratch.d_wr.clear();
    scratch.d_wr.resize(nr * nw, f32::INFINITY);
    let at = |cache: &TargetRouteCache, field: &[f32], le: i32| {
        cache
            .slot_of(le)
            .and_then(|s| field.get(s as usize).copied())
            .unwrap_or(f32::INFINITY)
    };
    for w in 0..nw {
        let tgt = scratch.jobs[w].link_end();
        if !cache.field_into(graph, tgt, &mut scratch.field, false) {
            continue;
        }
        for r in 0..nr {
            let from = scratch.res[r].link_end();
            scratch.d_rw[r * nw + w] = if from == tgt {
                0.0
            } else {
                at(cache, &scratch.field, from)
            };
        }
    }
    for r in 0..nr {
        let tgt = scratch.res[r].link_end();
        if !cache.field_into(graph, tgt, &mut scratch.field, false) {
            continue;
        }
        for w in 0..nw {
            let from = scratch.jobs[w].link_end();
            scratch.d_wr[w * nr + r] = if from == tgt {
                0.0
            } else {
                at(cache, &scratch.field, from)
            };
        }
    }
}

/// Maps every waypoint listed by the car pools to `(pool_key, link*2|end)`
/// (§34.2 `[V]`): for each key of `cartraffic + 0x120` with a pool, both end
/// vectors `[pool + 0xac + end * 0x10]` of 20-byte per-link records
/// `{count, begin, end, …}` and their 8-byte `{f32 param, i32 wpId}`
/// entries. Sorted by `wpId`; a duplicate keeps its lowest `(pool, link)`
/// (§34.2: none is listed twice). Returns the mapped count.
fn map_pool_waypoints<M: EngineMemory + ?Sized>(
    mem: &M,
    l: &OdPersistLayout,
    veh: u32,
    scratch: &mut RosterScratch,
) -> Result<u32, OdLiveError> {
    scratch.wp_links.clear();
    let km = veh.wrapping_add(l.vehicle_pool_keymap_offset);
    let (b, e) = (rd_u32(mem, km)?, rd_u32(mem, km.wrapping_add(4))?);
    if b == 0 || e < b || !(e - b).is_multiple_of(4) || (e - b) / 4 > MAX_POOL_KEYS {
        return Err(OdLiveError::BadContainer(km));
    }
    scratch.pool_counts.clear();
    scratch.pool_counts.resize(((e - b) / 4) as usize, [0; 4]);
    for key in 0..(e - b) / 4 {
        let Some(pool) = pool_by_key(mem, l, veh, key)? else {
            continue;
        };
        scratch.pool_counts[key as usize][0] = 1;
        for end in 0..2u32 {
            let v = pool
                .wrapping_add(l.pool_stop_lists_offset)
                .wrapping_add(end * l.pool_stop_list_end_stride);
            let (rb, re) = (rd_u32(mem, v)?, rd_u32(mem, v.wrapping_add(4))?);
            let rs = l.stop_link_record_stride;
            if rb == 0 || re <= rb {
                continue;
            }
            if rs != 20 || !(re - rb).is_multiple_of(rs) || (re - rb) / rs > MAX_LINK_RECORDS {
                return Err(OdLiveError::BadContainer(v));
            }
            let n_links = ((re - rb) / rs) as usize;
            scratch.recs.clear();
            scratch.recs.resize(n_links, [0; 5]);
            if !mem.read_slice(rb, &mut scratch.recs) {
                return Err(OdLiveError::Unreadable(rb));
            }
            for link in 0..n_links {
                let [count, eb, ee, _, _] = scratch.recs[link];
                if count as i32 <= 0 || eb == 0 || ee <= eb {
                    continue;
                }
                let es = l.stop_entry_stride;
                if es != 8 || !(ee - eb).is_multiple_of(es) || (ee - eb) / es > MAX_STOP_ENTRIES {
                    return Err(OdLiveError::BadContainer(eb));
                }
                let n = ((ee - eb) / es) as usize;
                scratch.entries.clear();
                scratch.entries.resize(n, [0; 2]);
                if !mem.read_slice(eb, &mut scratch.entries) {
                    return Err(OdLiveError::Unreadable(eb));
                }
                let Ok(le) = i32::try_from(((link as u32) << 1) | end) else {
                    continue;
                };
                for &[_, wp] in &scratch.entries {
                    if (wp as i32) >= 0 && scratch.wp_links.len() < MAX_MAPPED_WAYPOINTS {
                        scratch.wp_links.push(WpLink {
                            wp,
                            pool_key: key,
                            link_end: le,
                        });
                    }
                }
            }
        }
    }
    scratch
        .wp_links
        .sort_unstable_by_key(|w| (w.wp, w.pool_key, w.link_end));
    scratch.wp_links.dedup_by_key(|w| w.wp);
    // Union with every mapping seen earlier this city (a closed shift's
    // pool lists nothing): live mappings win, remembered ones fill in.
    let live = scratch.wp_links.len();
    for i in 0..scratch.wp_union.len() {
        let u = scratch.wp_union[i];
        if scratch.wp_links.len() >= MAX_MAPPED_WAYPOINTS {
            break;
        }
        if scratch.wp_links[..live]
            .binary_search_by_key(&u.wp, |w| w.wp)
            .is_err()
        {
            scratch.wp_links.push(u);
        }
    }
    if scratch.wp_links.len() > live {
        scratch.wp_links.sort_unstable_by_key(|w| w.wp);
    }
    scratch.wp_union.clear();
    scratch.wp_union.extend_from_slice(&scratch.wp_links);
    // Every listed waypoint, whatever its owner: a pool with none is
    // `PoolRole::Empty` (its shift may open later), not `Other`.
    for wl in &scratch.wp_links {
        if let Some(c) = scratch.pool_counts.get_mut(wl.pool_key as usize) {
            c[3] = c[3].saturating_add(1);
        }
    }
    Ok(scratch.wp_links.len() as u32)
}

/// Reads one unit's resource map (`unit + 0x210`) into `scratch.res_entries`.
fn read_unit_resources<M: EngineMemory + ?Sized>(
    mem: &M,
    l: &OdPersistLayout,
    unit: u32,
    out: &mut Vec<[u32; 3]>,
) -> Result<(), OdLiveError> {
    out.clear();
    let map = unit.wrapping_add(l.unit_resource_map_offset);
    let (eb, ee) = (rd_u32(mem, map)?, rd_u32(mem, map.wrapping_add(4))?);
    if eb == 0 || ee <= eb {
        return Ok(());
    }
    let stride = l.resource_entry_stride;
    if stride != 12 || !(ee - eb).is_multiple_of(stride) || (ee - eb) / stride > MAX_UNIT_RESOURCES
    {
        return Err(OdLiveError::BadContainer(map));
    }
    out.resize(((ee - eb) / stride) as usize, [0; 3]);
    if mem.read_slice(eb, out) {
        Ok(())
    } else {
        Err(OdLiveError::Unreadable(eb))
    }
}

/// Classifies every active unit (§34.1 `[V]`) and resolves its car
/// waypoints through `scratch.wp_links` (§34.2), filling `scratch.res` /
/// `scratch.jobs`. Units declaring both roles, without amounts, or without
/// a mapped car waypoint are skipped (vanilla).
fn scan_live_units<M: EngineMemory + ?Sized>(
    mem: &M,
    l: &OdPersistLayout,
    sim: u32,
    ids: &OdResourceIds,
    max_units: usize,
    scratch: &mut RosterScratch,
) -> Result<(), OdLiveError> {
    scratch.res.clear();
    scratch.jobs.clear();
    let ub = rd_u32(mem, sim.wrapping_add(l.sim_units_offset))?;
    let ue = rd_u32(mem, sim.wrapping_add(l.sim_units_end_offset))?;
    let us = l.unit_stride;
    if ub == 0 || ue < ub || us == 0 || !(ue - ub).is_multiple_of(us) {
        return Err(OdLiveError::BadContainer(sim));
    }
    let n_units = ((ue - ub) / us) as usize;
    if n_units > max_units {
        return Err(OdLiveError::BadContainer(sim));
    }
    let wps_base = rd_u32(mem, sim.wrapping_add(l.sim_waypoints_offset))?;
    scratch.unit_role.clear();
    scratch.unit_role.resize(n_units, 0);
    for u in 0..n_units as u32 {
        let unit = ub.wrapping_add(u * us);
        let act = unit.wrapping_add(l.unit_active_offset);
        if mem
            .read_pod::<u8>(act)
            .ok_or(OdLiveError::Unreadable(act))?
            == 0
        {
            continue;
        }
        match read_unit_resources(mem, l, unit, &mut scratch.res_entries) {
            Ok(()) => {}
            Err(OdLiveError::BadContainer(_)) => continue, // oversized / odd unit: skip it, never kill the city roster
            Err(e) => return Err(e),
        }
        let mut resident = [None::<u32>; 3];
        let mut jobs = [None::<u32>; 3];
        let mut needed = false;
        for &[head, amount, cap] in &scratch.res_entries {
            let res = (head & 0xffff) as u16;
            let amt = u32::try_from(amount as i32).unwrap_or(0);
            let cap_u = u32::try_from(cap as i32).unwrap_or(0);
            if let Some(t) = ids.resident_workers.iter().position(|&x| x == res) {
                // §36.3: `totalresidentworkersw*` `amount` is time-of-day
                // dependent (0 while workers are away); size on `capacity`.
                resident[t] = Some(cap_u.max(amt));
            }
            if let Some(t) = ids.jobs.iter().position(|&x| x == res) {
                // Like homes: `jobsw*` `amount` drops while the shift is
                // closed (night); size on `capacity` so closed workplaces
                // stay in the roster across shift cycles. A sentinel-sized
                // capacity (the city-wide `1e8` style) is never trusted.
                let cap_jobs = if cap_u <= MAX_UNIT_JOB_CAPACITY {
                    cap_u
                } else {
                    0
                };
                jobs[t] = Some(cap_jobs.max(amt));
            }
            // `workers_needed` holds current vacancies (0/0 when fully staffed),
            // so presence of the resource ID identifies a workplace; the 4096
            // `MAX_UNIT_JOB_CAPACITY` guard alone neutralizes the 9 service/utility
            // units with sentinel `cap == 10000, amount == 0`.
            needed |= ids.workers_needed.contains(&res);
        }
        let is_res = resident.iter().any(Option::is_some);
        let is_job = jobs.iter().any(Option::is_some) && needed;
        if is_res == is_job {
            continue; // neither, or both (ambiguous): vanilla
        }
        let amount = if is_res { resident } else { jobs }.map(|a| a.unwrap_or(0));
        // §36.4 pool roles count every home / job waypoint, staffed or not.
        let role_col = if is_res { 1 } else { 2 };
        scratch.unit_role[u as usize] = role_col as u8;
        // Car waypoints of this unit (`unit + 0x36c`, 8-byte `{wpId, …}`).
        let wv = unit.wrapping_add(l.unit_waypoints_offset);
        let (wb, we) = (rd_u32(mem, wv)?, rd_u32(mem, wv.wrapping_add(4))?);
        let ws = l.unit_waypoint_entry_stride;
        let mut ru = RosterUnit {
            unit: u,
            amount,
            wps: [(u32::MAX, -1, POOL_KEY_ANY); 1 + MAX_ALT_WAYPOINTS],
            n_wps: 0,
        };
        if wb != 0 && we > wb && ws == 8 && (we - wb).is_multiple_of(ws) {
            let n = ((we - wb) / ws).min(MAX_UNIT_WAYPOINTS) as usize;
            scratch.unit_wps.clear();
            scratch.unit_wps.resize(n, [0; 2]);
            if !mem.read_slice(wb, &mut scratch.unit_wps) {
                return Err(OdLiveError::Unreadable(wb));
            }
            for &[wp, _] in &scratch.unit_wps {
                if (wp as i32) < 0 {
                    continue;
                }
                let Ok(i) = scratch.wp_links.binary_search_by_key(&wp, |w| w.wp) else {
                    continue; // ~80 % are pedestrian / lot-internal: unmapped
                };
                let wl = scratch.wp_links[i];
                // Owner cross-check (`wp + 4`) when the waypoint array is known.
                if wps_base != 0 {
                    let oa = wps_base
                        .wrapping_add(wp.wrapping_mul(l.waypoint_stride))
                        .wrapping_add(l.waypoint_unit_offset);
                    if mem.read_pod::<u32>(oa).is_some_and(|o| o != u) {
                        continue;
                    }
                }
                if wps_base == 0
                    && let Some(c) = scratch.pool_counts.get_mut(wl.pool_key as usize)
                {
                    // No waypoint array: count the unit's own (first 64)
                    // waypoints (fallback only).
                    c[role_col] = c[role_col].saturating_add(1);
                }
                if usize::from(ru.n_wps) >= ru.wps.len()
                    || ru.wps[..usize::from(ru.n_wps)]
                        .iter()
                        .any(|x| x.2 == wl.pool_key)
                {
                    continue; // full, or one waypoint per pool
                }
                ru.wps[usize::from(ru.n_wps)] = (wp, wl.link_end, wl.pool_key);
                ru.n_wps += 1;
            }
        }
        if ru.n_wps == 0 || amount.iter().all(|&a| a == 0) {
            continue;
        }
        if is_res {
            scratch.res.push(ru);
        } else {
            scratch.jobs.push(ru);
        }
    }
    if wps_base != 0 {
        classify_pool_roles(mem, l, wps_base, scratch);
    }
    Ok(())
}

/// §36.4 pool roles from **every** mapped car-pool waypoint's owner
/// (`wp + 4`), so a unit's `unit + 0x36c` list truncation
/// ([`MAX_UNIT_WAYPOINTS`]) never biases a pool's role. Unreadable owners
/// are skipped. Zero-alloc.
fn classify_pool_roles<M: EngineMemory + ?Sized>(
    mem: &M,
    l: &OdPersistLayout,
    wps_base: u32,
    scratch: &mut RosterScratch,
) {
    let RosterScratch {
        wp_links,
        pool_counts,
        unit_role,
        ..
    } = scratch;
    for wl in wp_links.iter() {
        let oa = wps_base
            .wrapping_add(wl.wp.wrapping_mul(l.waypoint_stride))
            .wrapping_add(l.waypoint_unit_offset);
        let Some(owner) = mem.read_pod::<u32>(oa) else {
            continue;
        };
        let col = usize::from(unit_role.get(owner as usize).copied().unwrap_or(0));
        if col == 0 {
            continue;
        }
        if let Some(c) = pool_counts.get_mut(wl.pool_key as usize) {
            c[col] = c[col].saturating_add(1);
        }
    }
}

/// Full live roster build (§34.1–§34.3): pool waypoint map, unit roles and
/// waypoints, live network distances, VMT-safe matching, then
/// [`OdPersistController::load_roster`]. Cold path (main thread).
///
/// # Errors
/// Any engine container that fails validation (the roster stays as it was).
#[allow(clippy::too_many_arguments)]
pub fn build_live_roster<M: EngineMemory + ?Sized>(
    mem: &M,
    t: &OdLiveTarget,
    veh: u32,
    sim: u32,
    ids: &OdResourceIds,
    ctrl: &mut OdPersistController,
    graph: &RoadGraph,
    scratch: &mut RosterScratch,
) -> Result<RosterReport, OdLiveError> {
    let l = &t.layout;
    let mapped = map_pool_waypoints(mem, l, veh, scratch)?;
    scan_live_units(mem, l, sim, ids, ctrl.assignments().max_units(), scratch)?;
    // §36.4: pool roles, unit roles, then the pool groups live commuter
    // trips are offered right now.
    ctrl.topology_mut().set_roles(&scratch.pool_counts);
    ctrl.set_unit_roles(&scratch.res, &scratch.jobs);
    let seeded = seed_observed_pool_groups(mem, t, veh, sim, ctrl);
    fill_roster_distances(ctrl.route_cache_mut(), graph, scratch);
    let cfg = *ctrl.config();
    let topo = ctrl.topology();
    let mut report = match_roster_with(&cfg, topo, scratch);
    report.wp_mapped = mapped;
    report.pool_roles = topo.counts();
    report.groups_out = topo.group_counts(TripDirection::Outbound);
    report.groups_ret = topo.group_counts(TripDirection::ReturnHome);
    report.groups_seeded = seeded;
    report.groups_dropped = topo.groups_dropped();
    let builds = ctrl.gauges().builds.saturating_add(1);
    ctrl.load_roster(
        &scratch.endpoints,
        &scratch.out_b,
        &scratch.ret_b,
        OdRosterGauges {
            residences: report.residences,
            workplaces: report.workplaces,
            wp_mapped: mapped,
            builds,
        },
    );
    ctrl.topology_mut().clear_dirty();
    Ok(report)
}

/// Largest per-unit `jobsw*` capacity trusted as a job count (bigger
/// values are sentinels: real Riverbend caps are 1..80 and amounts reach
/// ~986, while service/utility units carry `10000` / `0x7fffffff` sentinels).
pub const MAX_UNIT_JOB_CAPACITY: u32 = 4096;

/// Most agents [`seed_observed_pool_groups`] visits.
const MAX_SEED_AGENTS: u32 = 4096;
/// Largest plausible agent-map bucket count.
const MAX_AGENT_BUCKETS: u32 = 1 << 18;

/// `rec92 + 0xc` candidate keys of `trans_idx` into `out`: `(rec, vector
/// begin, count)`. Zero-alloc.
fn read_rec_keys<M: EngineMemory + ?Sized>(
    mem: &M,
    l: &OdPersistLayout,
    veh: u32,
    trans_idx: u32,
    out: &mut [u32; MAX_REC_KEYS as usize],
) -> Result<(u32, u32, usize), OdLiveError> {
    let rec = rec92_addr(mem, l, veh, trans_idx)?;
    let kv = rec.wrapping_add(l.rec92_keys_vec_offset);
    let (b, e) = (rd_u32(mem, kv)?, rd_u32(mem, kv.wrapping_add(4))?);
    if e < b || !(e - b).is_multiple_of(4) || (e - b) / 4 > MAX_REC_KEYS {
        return Err(OdLiveError::BadContainer(kv));
    }
    let n = ((e - b) / 4) as usize;
    if n > 0 && !mem.read_slice(b, &mut out[..n]) {
        return Err(OdLiveError::Unreadable(b));
    }
    Ok((rec, b, n))
}

/// `pool + 0x30` (free places) of pool `key`; `0` without a pool.
fn pool_free<M: EngineMemory + ?Sized>(
    mem: &M,
    l: &OdPersistLayout,
    veh: u32,
    key: u32,
) -> Result<i32, OdLiveError> {
    let Some(pool) = pool_by_key(mem, l, veh, key)? else {
        return Ok(0);
    };
    let fa = pool.wrapping_add(l.pool_free_capacity_offset);
    mem.read_pod::<i32>(fa).ok_or(OdLiveError::Unreadable(fa))
}

/// The simulator's game-minute counter (`sim + 0x17a0`, §36.6) behind the
/// live car vehicle `veh`; `None` for a foreign vehicle, a set redirect
/// guard or unreadable memory.
fn game_minute<M: EngineMemory + ?Sized>(mem: &M, t: &OdLiveTarget, veh: u32) -> Option<u32> {
    let Ok(Ok(sim)) = live_sim(mem, t, veh) else {
        return None;
    };
    mem.read_pod::<u32>(sim.wrapping_add(t.layout.sim_game_minutes_offset))
}

/// `true` if one of `keys` had no waypoint / no pool at the roster build
/// ([`PoolRole::may_be_stale`]) and has free places now: its role is out
/// of date (a shift opened since). Unreadable pools count as not stale.
fn stale_open_key<M: EngineMemory + ?Sized>(
    mem: &M,
    l: &OdPersistLayout,
    veh: u32,
    topo: &PoolTopology,
    keys: &[u32],
) -> bool {
    keys.iter()
        .any(|&k| topo.role(k).may_be_stale() && pool_free(mem, l, veh, k).is_ok_and(|f| f > 0))
}

/// Records the target pool group of one live car trip (`trans_idx`) if it
/// is a classified commute offered at least one target pool. `true` when
/// the group was new. Any unreadable piece skips the trip.
fn seed_one_trip<M: EngineMemory + ?Sized>(
    mem: &M,
    t: &OdLiveTarget,
    veh: u32,
    sim: u32,
    trans_idx: u32,
    ctrl: &mut OdPersistController,
) -> bool {
    let l = &t.layout;
    let Ok(Ok(trans)) = resolve_trans_addr(mem, &t.chain, sim, trans_idx) else {
        return false;
    };
    let cargo_map = ctrl.config().cargo_map;
    let Ok(Some(cargo)) = read_trip_cargo(mem, t, trans, &cargo_map) else {
        return false;
    };
    let Ok(src) = rd_u32(mem, trans.wrapping_add(l.trans_source_unit_offset)) else {
        return false;
    };
    let (res_origin, wp_origin) = (ctrl.is_roster_residence(src), ctrl.is_roster_workplace(src));
    let class = cargo_map.classify_trip(&cargo, res_origin, wp_origin);
    // §36.7: a marker-less evening commute, confirmed by its pools (the
    // roles were set just before this seeding, so none is stale).
    let keyed_ret = match class {
        None => cargo_map.classify_keyed_return(&cargo, res_origin, wp_origin),
        Some(_) => None,
    };
    let Some(class) = class.or(keyed_ret) else {
        return false;
    };
    let mut keys = [0u32; MAX_REC_KEYS as usize];
    let Ok((_, _, n)) = read_rec_keys(mem, l, veh, trans_idx, &mut keys) else {
        return false;
    };
    let topo = ctrl.topology_mut();
    if keyed_ret.is_some() && !topo.offers_no_job_pool(&keys[..n]) {
        return false;
    }
    let g = topo.target_group(class.direction, &keys[..n]);
    topo.record_group(class.direction, class.wealth, &g)
}

/// Cold-path seeding of the observed commuter pool groups (§36.4) from
/// every live car trip in `veh`'s `transIdx -> agent` map (`veh + 0x1d0`,
/// key at `node + 0`): outbound / return commutes record the target pools
/// their `rec92 + 0xc` offers. Bounded ([`MAX_AGENT_BUCKETS`] buckets,
/// [`MAX_CHAIN`] per chain, [`MAX_SEED_AGENTS`] agents); unreadable
/// entries are skipped, never fatal. Returns the new groups. Zero-alloc.
pub fn seed_observed_pool_groups<M: EngineMemory + ?Sized>(
    mem: &M,
    t: &OdLiveTarget,
    veh: u32,
    sim: u32,
    ctrl: &mut OdPersistController,
) -> u32 {
    if !ctrl.topology().is_populated() {
        return 0;
    }
    let l = &t.layout;
    let (Ok(count), Ok(buckets)) = (
        rd_u32(mem, veh.wrapping_add(l.agent_map_bucket_count_offset)),
        rd_u32(mem, veh.wrapping_add(l.agent_map_buckets_offset)),
    ) else {
        return 0;
    };
    if count == 0 || buckets == 0 || count > MAX_AGENT_BUCKETS {
        return 0;
    }
    let (mut seen, mut added) = (0u32, 0u32);
    for bi in 0..count {
        let Ok(mut node) = rd_u32(mem, buckets.wrapping_add(bi * 4)) else {
            break;
        };
        for _ in 0..MAX_CHAIN {
            if node == 0 || seen >= MAX_SEED_AGENTS {
                break;
            }
            seen += 1;
            let Ok(trans_idx) = rd_u32(mem, node) else {
                break;
            };
            added += u32::from(seed_one_trip(mem, t, veh, sim, trans_idx, ctrl));
            let Ok(next) = rd_u32(mem, node.wrapping_add(l.agent_node_next_offset)) else {
                break;
            };
            node = next;
        }
        if seen >= MAX_SEED_AGENTS {
            break;
        }
    }
    added
}

/// Per-transaction reject budget for [`MAX_PIN_REJECT_LINKS`] (stamped with
/// the pin's creation tick so a recycled slot starts over): counts the
/// distinct links (`path[0]`) the car was on while rejecting.
#[derive(Clone, Copy, Debug)]
struct RejectSlot {
    stamp: u32,
    links: u16,
    total: u16,
    last_link: i32,
}

impl Default for RejectSlot {
    fn default() -> Self {
        Self {
            stamp: 0,
            links: 0,
            total: 0,
            last_link: i32::MIN,
        }
    }
}

/// Controller + the road-graph snapshot its route cache reads, behind one
/// lock. Allocated once in [`OdShared::configure`] (`SdAdmit`).
#[derive(Debug)]
pub struct OdRuntimeState {
    /// The Phase 3c controller (roster, pins, route cache, counters).
    pub ctrl: OdPersistController,
    /// Copy of the mirrored road graph (re-copied only on topology change).
    pub graph: RoadGraph,
    /// Mirror city generation last seen (`0` = none).
    pub city_gen: u32,
    /// City generation whose worker cargo IDs are resolved (`0` = none).
    pub cargo_gen: u32,
    /// Main ticks until the next cargo-ID resolution attempt.
    pub cargo_retry: u32,
    /// Resource IDs of the current city (once resolved).
    pub ids: Option<OdResourceIds>,
    /// City generation of the last successful roster build (`0` = none).
    pub roster_gen: u32,
    /// Main ticks until the next roster attempt / rebuild check.
    pub roster_wait: u32,
    /// [`PoolTopology::learned`] last seen by the rebuild debounce.
    pub groups_seen: u32,
    /// Main ticks until a stale-role rebuild is allowed again.
    pub stale_cooldown: u32,
    /// Current least interval between stale-role rebuilds
    /// ([`ROSTER_STALE_MIN_INTERVAL_TICKS`], doubled after a rebuild that
    /// changed no pool role).
    pub stale_interval: u32,
    /// Stale-role rebuilds this city.
    pub stale_rebuilds: u32,
    /// Game minute (`sim + 0x17a0`) of the last roster build (`None`:
    /// none yet, or the counter was unreadable).
    pub last_build_minute: Option<u32>,
    /// The last build attempt failed: the periodic refresh waits out the
    /// retry interval instead of cutting it short.
    pub build_failed: bool,
    /// Main ticks until the next pin sweep ([`PIN_SWEEP_TICKS`]).
    pub sweep_wait: u32,
    /// Roster-builder buffers (cold path, capacity reused).
    pub roster: RosterScratch,
    /// Last roster report.
    pub last_roster: RosterReport,
    /// §36.4 Phase 3a city-bus de-clump pins (fixed, separate from the
    /// commuter [`TripPinTable`]).
    pub bus: BusDeclumpState,
    extra_buf: Box<[f32]>,
    rejects: Box<[RejectSlot]>,
}

impl OdRuntimeState {
    /// Starts a fresh reject budget for `trans_idx` (a new pin). Zero-alloc.
    fn reset_rejects(&mut self, trans_idx: u32) {
        if let Some(r) = self.rejects.get_mut(trans_idx as usize) {
            *r = RejectSlot::default();
        }
    }

    /// Counts one rejected stop of pinned `trans_idx` while the car is on
    /// `link_key`; `true` once more than [`MAX_PIN_REJECT_LINKS`] distinct
    /// links were passed, or more than [`MAX_PIN_TOTAL_REJECTS`] entries
    /// rejected in total, without reaching the target (caller drops the
    /// pin).
    fn reject_budget_spent(&mut self, trans_idx: u32, stamp: u32, link_key: i32) -> bool {
        let Some(r) = self.rejects.get_mut(trans_idx as usize) else {
            return true;
        };
        if r.stamp != stamp {
            *r = RejectSlot {
                stamp,
                ..RejectSlot::default()
            };
        }
        if r.last_link != link_key {
            r.last_link = link_key;
            r.links = r.links.saturating_add(1);
        }
        r.total = r.total.saturating_add(1);
        r.links > MAX_PIN_REJECT_LINKS || r.total > MAX_PIN_TOTAL_REJECTS
    }
}

/// Arguments of one `SelectKey(veh; int transIdx, bool forceCurb)` call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SelectKeyCall {
    /// `ecx`: the `cTransportVehicle`.
    pub veh: u32,
    /// Transaction index (`edi` at the call sites; an index, not a pointer).
    pub trans_idx: u32,
    /// `forceCurb` (`0` at `0x72a5d8`, `0x83cd80(transIdx)` at `0x72a645`).
    pub force_curb: u32,
}

/// Arguments of one `ScanStop(veh; agent*, entry*, lo, hi, dir, eitherSide,
/// bit3, outWp*, outParam*)` call that the filter needs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScanStopCall {
    /// `ecx`: the `cTransportVehicle`.
    pub veh: u32,
    /// `cVehicleAgent*`.
    pub agent: u32,
    /// Stop-list entry `{f32 param, i32 wpId}`.
    pub entry: u32,
    /// `ReserveStops`'s `bool reserve` (read at `[E_s + 0x74]`, §36.5
    /// `[R1]`): `false` = a slot-88 probe, passed through untouched (no
    /// commuter filtering, no city-bus diversion).
    pub reserve: bool,
}

/// One `FillSlot -> PickNext` call as seen by the call-site stub (§34.4):
/// `PickNext`'s cdecl arguments, vanilla's result, and the registers /
/// frame used to recover (and cross-check) `FillSlot`'s agent.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PickNextCall {
    /// `edi` at the call (`FillSlot` keeps `veh` there: `mov edi, ecx`).
    pub veh: u32,
    /// `esi` at the call (`FillSlot`'s agent, §27.3 `[V]` sites 0/1).
    pub esi: u32,
    /// Callee-entry `esp` (return address slot).
    pub frame: u32,
    /// `PickNext` arg 2: `pool*`.
    pub pool: u32,
    /// `PickNext` arg 3: `u8* uFlag`.
    pub u_flag: u32,
    /// `PickNext` arg 4: current link.
    pub link: u32,
    /// `PickNext` arg 5: current dir.
    pub dir: u32,
    /// Vanilla `PickNext` result (key or `-1`).
    pub vanilla: i32,
}

/// What the `PickNext` stub decided.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PickDecision {
    /// Kill switch, disarmed, shadow, or steering not installed.
    Bypassed,
    /// Not pinned / nothing to steer: vanilla.
    Vanilla,
    /// Vanilla already follows the target field.
    Kept,
    /// Returned this target-field candidate instead of vanilla's.
    Override(i32),
    /// Target unreachable: pin dropped, vanilla.
    Unreachable,
    /// The `FillSlot` frame / register cross-check failed: vanilla.
    FrameMismatch,
    /// Engine data failed validation: vanilla.
    Error,
}

impl PickDecision {
    /// The key the stub returns.
    #[must_use]
    pub const fn result(self, vanilla: i32) -> i32 {
        match self {
            Self::Override(k) => k,
            _ => vanilla,
        }
    }
}

/// Process-wide OD persistence state shared by the call-site stubs: an
/// armed flag, shadow / steering flags, the write-once targets and the
/// pre-allocated controller.
///
/// The same state also carries the §36.4 Phase 3a **city-bus de-clump**
/// (its own `bus` arm flag, independent of commuter `enabled` / `shadow`):
/// both features share the four `ScanStop` and four `PickNext` hooks, the
/// road graph and the live route cache.
#[derive(Debug)]
pub struct OdShared {
    enabled: AtomicBool,
    shadow: AtomicBool,
    /// The four `PickNext` + four `ScanStop` hooks are live.
    steering: AtomicBool,
    /// City-bus de-clumping armed (`SC13_BUS_DECLUMP=1`).
    bus: AtomicBool,
    bus_layout: OnceLock<crate::bus_dispatch::BusLayout>,
    /// City-bus de-clump counters (logging; not part of `Sc13OdStatus`).
    pub bus_stats: BusDeclumpStats,
    /// `SelectKey` exit partition / swap / cancel diagnostics (logging;
    /// not part of `Sc13OdStatus`).
    pub sk_diag: OdSelectDiag,
    target: OnceLock<OdLiveTarget>,
    steer_target: OnceLock<crate::hyst_replan::HystTarget>,
    state: Mutex<Option<Box<OdRuntimeState>>>,
    /// The controller's counters, readable without the state lock (they
    /// outlive `SdDrain`, so post-drain reads keep the session totals).
    stats: OnceLock<Arc<OdStats>>,
    /// [`OdMode`] of the configured controller.
    mode: AtomicU32,
    /// Active commuter pins (published under the state lock).
    active_od_pins: AtomicU32,
    /// Active city-bus pins (published under the state lock).
    active_bus_pins: AtomicU32,
    /// Live city-bus slots, active or exhausted (published under the state
    /// lock): `PickNext`'s O(1) lock-free early-out.
    active_bus_slots: AtomicU32,
    /// Commuter `PickNext` steering (`SC13_OD_STEER`, default on): off =
    /// `SelectKey` + `ScanStop` only (ablation), no `PickNext` override and
    /// no target-field hysteresis for commuters.
    pick_steer: AtomicBool,
    /// Roster gauges `[residences, workplaces, wp_mapped, builds,
    /// outbound, return]` of the last build.
    roster: [AtomicU32; 6],
    /// `(trans_idx + 1) << 32 | stamp` pins a failed `SelectKey` could not
    /// cancel while the state lock was busy (`0` = free).
    pending_cancel: [AtomicU64; PENDING_CANCELS],
}

/// Failed-spawn pin cancels parked while the state lock was busy.
const PENDING_CANCELS: usize = 8;

impl Default for OdShared {
    fn default() -> Self {
        Self::new()
    }
}

impl OdShared {
    /// Disarmed, no target, nothing allocated.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            enabled: AtomicBool::new(false),
            shadow: AtomicBool::new(false),
            steering: AtomicBool::new(false),
            bus: AtomicBool::new(false),
            bus_layout: OnceLock::new(),
            bus_stats: BusDeclumpStats::new(),
            sk_diag: OdSelectDiag::new(),
            target: OnceLock::new(),
            steer_target: OnceLock::new(),
            state: Mutex::new(None),
            stats: OnceLock::new(),
            mode: AtomicU32::new(0),
            active_od_pins: AtomicU32::new(0),
            active_bus_pins: AtomicU32::new(0),
            active_bus_slots: AtomicU32::new(0),
            pick_steer: AtomicBool::new(true),
            roster: [const { AtomicU32::new(0) }; 6],
            pending_cancel: [const { AtomicU64::new(0) }; PENDING_CANCELS],
        }
    }

    /// Publishes the verified target (first call wins) and pre-allocates the
    /// controller and reject table from `cfg` (forced enabled; `cfg.shadow`
    /// selects shadow mode). Does **not** arm: call [`Self::set_enabled`]
    /// once all call sites are patched. `false` if a different target was
    /// already published.
    pub fn configure(&self, target: OdLiveTarget, cfg: OdPersistConfig) -> bool {
        if *self.target.get_or_init(|| target) != target {
            return false;
        }
        let stats = Arc::clone(self.stats.get_or_init(|| Arc::new(OdStats::new())));
        stats.reset();
        self.sk_diag.reset();
        self.mode.store(cfg.mode as u32, Ordering::Release);
        for g in &self.roster {
            g.store(0, Ordering::Relaxed);
        }
        for c in &self.pending_cancel {
            c.store(0, Ordering::Relaxed);
        }
        self.active_od_pins.store(0, Ordering::Release);
        self.active_bus_pins.store(0, Ordering::Release);
        self.active_bus_slots.store(0, Ordering::Release);
        let state = Box::new(OdRuntimeState {
            ctrl: OdPersistController::with_stats(
                OdPersistConfig {
                    enabled: true,
                    ..cfg
                },
                stats,
            ),
            graph: RoadGraph::default(),
            city_gen: 0,
            cargo_gen: 0,
            cargo_retry: 0,
            ids: None,
            roster_gen: 0,
            roster_wait: 0,
            groups_seen: 0,
            stale_cooldown: 0,
            stale_interval: ROSTER_STALE_MIN_INTERVAL_TICKS,
            stale_rebuilds: 0,
            last_build_minute: None,
            build_failed: false,
            sweep_wait: 0,
            roster: RosterScratch {
                res_entries: Vec::with_capacity(MAX_UNIT_RESOURCES as usize),
                ..RosterScratch::default()
            },
            last_roster: RosterReport::default(),
            bus: BusDeclumpState::new(),
            extra_buf: vec![0.0f32; cfg.max_graph_edges.max(2)].into_boxed_slice(),
            rejects: vec![RejectSlot::default(); cfg.max_transactions.max(1)].into_boxed_slice(),
        });
        self.shadow.store(cfg.shadow, Ordering::Release);
        *self.state.lock().unwrap_or_else(PoisonError::into_inner) = Some(state);
        true
    }

    /// Publishes the lock-free gauges from `st` (caller holds the state
    /// lock): active commuter pins (O(1)) and, with `bus`, active bus pins.
    #[inline]
    fn publish_pins(&self, st: &OdRuntimeState, bus: bool) {
        self.active_od_pins
            .store(st.ctrl.trip_pins().active_count(), Ordering::Release);
        if bus {
            self.active_bus_pins
                .store(st.bus.active_count(), Ordering::Release);
            self.active_bus_slots
                .store(st.bus.slot_count(), Ordering::Release);
        }
    }

    /// Publishes the roster gauges of `st` (cold path).
    fn publish_roster(&self, st: &OdRuntimeState) {
        let g = st.ctrl.gauges();
        let a = st.ctrl.assignments();
        let to32 = |n: usize| u32::try_from(n).unwrap_or(u32::MAX);
        for (slot, v) in self.roster.iter().zip([
            g.residences,
            g.workplaces,
            g.wp_mapped,
            g.builds,
            to32(a.outbound_len()),
            to32(a.return_len()),
        ]) {
            slot.store(v, Ordering::Release);
        }
    }

    /// Active commuter pins (lock-free gauge).
    #[must_use]
    pub fn active_od_pins(&self) -> u32 {
        self.active_od_pins.load(Ordering::Acquire)
    }

    /// Active city-bus pins (lock-free gauge).
    #[must_use]
    pub fn active_bus_pins(&self) -> u32 {
        self.active_bus_pins.load(Ordering::Acquire)
    }

    /// Live city-bus slots, active or exhausted (lock-free gauge).
    #[must_use]
    pub fn active_bus_slots(&self) -> u32 {
        self.active_bus_slots.load(Ordering::Acquire)
    }

    /// Commuter counters snapshot (lock-free; includes the log-only
    /// counters that are not part of `Sc13OdStatus`).
    #[must_use]
    pub fn stats_snapshot(&self) -> OdStatsSnapshot {
        self.stats.get().map(|s| s.snapshot()).unwrap_or_default()
    }

    /// Enables / disables commuter `PickNext` steering (`SC13_OD_STEER`,
    /// default on). Off keeps `SelectKey` pinning and `ScanStop`
    /// filtering (their reject budgets keep cars from scanning forever)
    /// but never overrides `PickNext` nor judges hysteresis on the target
    /// field for commuters. City-bus de-clumping is unaffected.
    pub fn set_pick_steer(&self, on: bool) {
        self.pick_steer.store(on, Ordering::Release);
    }

    /// `true` while commuter `PickNext` steering may run
    /// ([`Self::steering_active`] and `SC13_OD_STEER` on).
    #[must_use]
    pub fn pick_steer_active(&self) -> bool {
        self.steering_active() && self.pick_steer.load(Ordering::Acquire)
    }

    /// `SelectKey` diagnostics snapshot.
    #[must_use]
    pub fn select_diag(&self) -> OdSelectDiagSnapshot {
        self.sk_diag.snapshot()
    }

    /// [`SkExit::Unclassified`] breakdown snapshot.
    #[must_use]
    pub fn unclassified_diag(&self) -> UnclassifiedDiagSnapshot {
        self.sk_diag.unclassified.snapshot()
    }

    /// Parks a failed-spawn pin cancel for the next lock holder; `false`
    /// if every slot is taken (the pin then expires on its stamp).
    fn park_cancel(&self, trans_idx: u32, stamp: u32) -> bool {
        let v = (u64::from(trans_idx) + 1) << 32 | u64::from(stamp);
        self.pending_cancel.iter().any(|c| {
            c.compare_exchange(0, v, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
        })
    }

    /// Applies parked cancels (caller holds the state lock). Zero-alloc.
    fn drain_cancels(&self, st: &mut OdRuntimeState) {
        for c in &self.pending_cancel {
            if c.load(Ordering::Relaxed) == 0 {
                continue;
            }
            let v = c.swap(0, Ordering::AcqRel);
            if v != 0 {
                let (idx, stamp) = (((v >> 32) - 1) as u32, v as u32);
                if st.ctrl.cancel_pin(idx, stamp) {
                    OdSelectDiag::bump(&self.sk_diag.spawn_cancels);
                }
            }
        }
    }

    /// Arms / disarms (the stubs always fall back to vanilla when disarmed).
    pub fn set_enabled(&self, on: bool) {
        self.enabled
            .store(on && self.target.get().is_some(), Ordering::Release);
    }

    /// `true` while armed.
    #[must_use]
    pub fn is_enabled(&self) -> bool {
        self.enabled.load(Ordering::Acquire)
    }

    /// Switches commuter shadow mode (no commuter filtering, no commuter
    /// steering; [`Self::steering_active`] is `false`). City-bus
    /// de-clumping follows its own arm flag and keeps using the hooks.
    pub fn set_shadow(&self, on: bool) {
        self.shadow.store(on, Ordering::Release);
        self.try_with_state(|st| st.ctrl.set_shadow(on));
    }

    /// `true` in shadow mode.
    #[must_use]
    pub fn is_shadow(&self) -> bool {
        self.shadow.load(Ordering::Acquire)
    }

    /// Publishes the §34.4 steering target (pool layout for `PickNext`'s
    /// candidate list) and marks the `PickNext` + `ScanStop` hooks live
    /// (commuter steering still never runs in shadow mode). `false` if a
    /// different target was already published: the request is refused and
    /// the steering flag is left exactly as it was (the published target
    /// stays authoritative, so hooks already live on it keep running).
    pub fn set_steering(&self, target: crate::hyst_replan::HystTarget, on: bool) -> bool {
        if *self.steer_target.get_or_init(|| target) != target {
            return false;
        }
        self.steering.store(on, Ordering::Release);
        true
    }

    /// Disarms steering only.
    pub fn disarm_steering(&self) {
        self.steering.store(false, Ordering::Release);
    }

    /// `true` while armed, not shadow, and the four `PickNext` hooks are
    /// live: the only state in which `ScanStop` may filter and pinned trips
    /// may be steered (§34.4 invariant).
    #[must_use]
    pub fn steering_active(&self) -> bool {
        self.is_enabled() && !self.is_shadow() && self.steering.load(Ordering::Acquire)
    }

    /// Publishes the verified bus layout (first call wins) and arms /
    /// disarms §36.4 city-bus de-clumping. It only acts while the
    /// `PickNext` + `ScanStop` hooks are live ([`Self::bus_active`]),
    /// whatever the commuter `enabled` / shadow state. `false` if a
    /// different layout was already published or no target is configured.
    pub fn arm_bus(&self, layout: crate::bus_dispatch::BusLayout, on: bool) -> bool {
        if *self.bus_layout.get_or_init(|| layout) != layout || self.target.get().is_none() {
            self.bus.store(false, Ordering::Release);
            return false;
        }
        self.bus.store(on, Ordering::Release);
        true
    }

    /// Disarms city-bus de-clumping only.
    pub fn disarm_bus(&self) {
        self.bus.store(false, Ordering::Release);
    }

    /// `true` while city-bus de-clumping is armed **and** the `PickNext` +
    /// `ScanStop` hooks are live (never `ScanStop` redirects without
    /// `PickNext` steering).
    #[must_use]
    pub fn bus_active(&self) -> bool {
        self.bus.load(Ordering::Acquire)
            && self.steering.load(Ordering::Acquire)
            && self.target.get().is_some()
            && self.bus_layout.get().is_some()
    }

    /// `true` if the `ScanStop` / `PickNext` stubs have anything to do
    /// (commuter steering or city-bus de-clumping).
    #[must_use]
    pub fn hooks_wanted(&self) -> bool {
        self.steering_active() || self.bus_active()
    }

    /// The bus layout and target if city-bus de-clumping may run.
    fn bus_armed(&self, tripped: bool) -> Option<(&OdLiveTarget, &crate::bus_dispatch::BusLayout)> {
        if tripped || !self.bus_active() {
            return None;
        }
        Some((self.target.get()?, self.bus_layout.get()?))
    }

    /// City-bus de-clump counters.
    #[must_use]
    pub fn bus_declump_stats(&self) -> BusDeclumpStatsSnapshot {
        self.bus_stats.snapshot()
    }

    /// The active city-bus pin of `trans_idx` (`None` if busy / none).
    #[must_use]
    pub fn bus_pin(&self, trans_idx: u32) -> Option<BusPin> {
        self.try_with_state(|st| st.bus.pin_of(trans_idx)).flatten()
    }

    /// Main-thread resolution of the city's `bust1` / `bust2`
    /// `TransportEntry` indices (§36.4, via the cartraffic `veh`): once per
    /// city, retried every 256 calls until found. `Some(entries)` exactly
    /// when newly resolved. Zero-alloc.
    pub fn refresh_bus_entries<M: EngineMemory + ?Sized>(
        &self,
        mem: &M,
        veh: u32,
    ) -> Option<[u32; 2]> {
        let t = self.target()?;
        let bl = self.bus_layout.get()?;
        if !self.bus.load(Ordering::Acquire) {
            return None;
        }
        self.try_with_state(|st| {
            let gen_now = st.city_gen.max(1);
            if !st.bus.resolve_due(gen_now) {
                return None;
            }
            let sim = live_sim(mem, t, veh).ok()?.ok()?;
            let e = crate::bus_dispatch::resolve_city_bus_entries(mem, bl, sim)?;
            st.bus.set_resolved(e, gen_now);
            Some(e)
        })
        .flatten()
    }

    /// The steering target, once published.
    #[must_use]
    pub fn steer_target(&self) -> Option<&crate::hyst_replan::HystTarget> {
        self.steer_target.get()
    }

    /// The verified target, once configured.
    #[must_use]
    pub fn target(&self) -> Option<&OdLiveTarget> {
        self.target.get()
    }

    /// Disarms and frees the controller (`SdDrain`). The counters and
    /// roster gauges stay readable for post-drain `Sc13OdStatus` reads
    /// (session totals, matching `Hyst` / `Lane`); the pins are gone.
    pub fn clear_state(&self) {
        self.enabled.store(false, Ordering::Release);
        self.steering.store(false, Ordering::Release);
        self.bus.store(false, Ordering::Release);
        let mut g = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(st) = g.as_deref() {
            self.publish_roster(st);
        }
        *g = None;
        self.active_od_pins.store(0, Ordering::Release);
        self.active_bus_pins.store(0, Ordering::Release);
        self.active_bus_slots.store(0, Ordering::Release);
        for c in &self.pending_cancel {
            c.store(0, Ordering::Relaxed);
        }
    }

    /// Runs `f` on the state without blocking (`None` if busy, poisoned or
    /// not configured), then republishes the lock-free gauges. Cold-path
    /// entry for roster population.
    pub fn try_with_state<R>(&self, f: impl FnOnce(&mut OdRuntimeState) -> R) -> Option<R> {
        let mut g = self.state.try_lock().ok()?;
        let st = g.as_deref_mut()?;
        self.drain_cancels(st);
        let r = f(st);
        self.publish_pins(st, true);
        self.publish_roster(st);
        Some(r)
    }

    /// Main-thread sync with the session mirror: on a new city clears pins,
    /// roster and resource IDs (§29.3 save/load); on a topology change
    /// re-copies the graph (cold path) and rebuilds the route cache's
    /// half-edge map. Zero-alloc while the topology is unchanged. `false` if
    /// busy.
    pub fn sync_with_mirror(&self, mirror: &RoadMirror) -> bool {
        if !mirror.is_synced() {
            return true;
        }
        self.try_with_state(|st| {
            let gen_now = mirror.city_gen();
            if st.city_gen != gen_now {
                st.ctrl.on_city_reload();
                st.bus.on_city_reload();
                st.city_gen = gen_now;
                st.cargo_gen = 0;
                st.cargo_retry = 0;
                st.ids = None;
                st.roster_gen = 0;
                st.roster_wait = 0;
                st.stale_cooldown = 0;
                st.stale_interval = ROSTER_STALE_MIN_INTERVAL_TICKS;
                st.stale_rebuilds = 0;
                st.last_build_minute = None;
                st.build_failed = false;
                st.roster.forget_waypoints();
            }
            if st.graph.stamp() != mirror.graph().stamp() {
                st.graph.clone_from(mirror.graph());
                st.ctrl.sync_route_graph_from_mirror(mirror);
                // New topology: distances changed, rebuild the roster
                // (link ends may have moved: forget remembered mappings).
                st.roster_gen = 0;
                st.roster.forget_waypoints();
            }
        })
        .is_some()
    }

    /// Main-thread resource-ID resolution (§33.3 / §34) for the current
    /// city (via the cartraffic `veh`). Retries every 256 calls until it
    /// succeeds; `Some(map)` exactly when newly resolved. Zero-alloc.
    pub fn refresh_cargo_map<M: EngineMemory + ?Sized>(
        &self,
        mem: &M,
        veh: u32,
    ) -> Option<CargoMap> {
        let t = self.target()?;
        self.try_with_state(|st| {
            let gen_now = st.city_gen.max(1);
            if st.cargo_gen == gen_now {
                return None;
            }
            if st.cargo_retry > 0 {
                st.cargo_retry -= 1;
                return None;
            }
            st.cargo_retry = 255;
            let sim = live_sim(mem, t, veh).ok()?.ok()?;
            let ids = resolve_od_resources(mem, t, sim)?;
            st.ctrl.set_cargo_map(ids.cargo);
            st.ids = Some(ids);
            st.cargo_gen = gen_now;
            Some(ids.cargo)
        })
        .flatten()
    }

    /// Main-thread live-cost feed (pricing cadence): reads the engine's
    /// slot-63 extra-cost vectors (`cartraffic + 0x84 / + 0x94`, f32 metres
    /// per link) into the route cache and bumps its cost epoch, so cached
    /// target fields refresh with live congestion. Zero-alloc. `false` if
    /// busy or unreadable.
    pub fn update_live_costs<M: EngineMemory + ?Sized>(
        &self,
        mem: &M,
        extra: [crate::mirror::EngineVec; 2],
        link_count: u32,
    ) -> bool {
        self.try_with_state(|st| {
            let n = (link_count as usize).min(st.extra_buf.len() / 2);
            for (dir, v) in extra.iter().enumerate() {
                let buf = &mut st.extra_buf[..n];
                if n > 0 && !mem.read_slice(v.first, buf) {
                    return false;
                }
                let cache = st.ctrl.route_cache_mut();
                for (link, &x) in buf.iter().enumerate() {
                    cache.set_live_extra(((link << 1) | dir) as i32, x);
                }
            }
            st.ctrl.route_cache_mut().bump_cost_epoch();
            true
        })
        .unwrap_or(false)
    }

    /// Main-thread roster maintenance (cold path): builds the live §34
    /// roster once the city's graph, resource IDs and units are ready, and
    /// rebuilds it when [`ROSTER_DIRTY_REBUILD`] dirty units accumulated
    /// (at most every [`ROSTER_MIN_INTERVAL_TICKS`]) or
    /// [`ROSTER_GROUP_REBUILD_TICKS`] after the **last** commute that
    /// revealed a new pool group of a `(direction, tier)` with roster units
    /// (§36.4, debounced), or [`ROSTER_STALE_REBUILD_TICKS`] after a
    /// commuter found its pool roles stale (a shift opened since the build;
    /// at most every `stale_interval`, see
    /// [`ROSTER_STALE_MIN_INTERVAL_TICKS`]), or
    /// [`ROSTER_REFRESH_GAME_MINUTES`] game minutes after the last build
    /// whatever the triggers say (§36.8). Rebuilds keep live pins.
    /// `Some(report)` when a build ran; `Err` details are swallowed
    /// (vanilla, retried later).
    pub fn maintain_roster<M: EngineMemory + ?Sized>(
        &self,
        mem: &M,
        veh: u32,
    ) -> Option<Result<RosterReport, OdLiveError>> {
        let t = self.target()?;
        self.try_with_state(|st| {
            let pools_dirty = st.ctrl.topology().is_dirty();
            let learned = st.ctrl.topology().learned();
            let roles_stale = st.ctrl.topology().roles_stale();
            let stale_hits = st.ctrl.topology().stale_marks();
            st.stale_cooldown = st.stale_cooldown.saturating_sub(1);
            if learned != st.groups_seen {
                // §36.4: a new commuter pool group (shift ramp-up): debounce,
                // every further group restarts the wait, one rebuild total.
                st.groups_seen = learned;
                st.roster_wait = ROSTER_GROUP_REBUILD_TICKS;
            }
            if roles_stale {
                // A shift opened since the build (empty pools now listing
                // waypoints): rebuild within ~2 s, never sooner than the
                // stale-rebuild interval. Later marks do not restart it.
                st.roster_wait = st
                    .roster_wait
                    .min(ROSTER_STALE_REBUILD_TICKS.max(st.stale_cooldown));
            }
            let built = st.roster_gen == st.city_gen.max(1);
            // §36.8: the periodic refresh, in game time. It cuts the idle
            // wait after a build, never the retry wait after a failure.
            let now = if built {
                game_minute(mem, t, veh)
            } else {
                None
            };
            let refresh = match (now, st.last_build_minute) {
                (Some(n), Some(b)) => n.wrapping_sub(b) >= ROSTER_REFRESH_GAME_MINUTES,
                _ => false,
            };
            if refresh && !st.build_failed {
                st.roster_wait = 0;
            }
            if st.roster_wait > 0 {
                st.roster_wait -= 1;
                return None;
            }
            let ids = st.ids.filter(OdResourceIds::roster_ready)?;
            let dirty_units = st.ctrl.assignments().dirty_count() >= ROSTER_DIRTY_REBUILD;
            let trigger = if !built {
                RosterTrigger::First
            } else if roles_stale {
                RosterTrigger::StaleRoles
            } else if pools_dirty {
                RosterTrigger::NewGroup
            } else if dirty_units {
                RosterTrigger::DirtyUnits
            } else if refresh {
                RosterTrigger::Refresh
            } else {
                return None;
            };
            if st.graph.slot_count() == 0 {
                return None;
            }
            let sim = match live_sim(mem, t, veh) {
                Ok(Ok(sim)) => sim,
                Ok(Err(_)) => return None,
                Err(e) => {
                    st.roster_wait = ROSTER_RETRY_TICKS;
                    return Some(Err(e));
                }
            };
            let OdRuntimeState {
                ctrl,
                graph,
                roster,
                ..
            } = st;
            let started = std::time::Instant::now();
            let r = build_live_roster(mem, t, veh, sim, &ids, ctrl, graph, roster);
            let r = match r {
                Ok(mut rep) => {
                    rep.trigger = trigger;
                    rep.game_minute =
                        mem.read_pod::<u32>(sim.wrapping_add(t.layout.sim_game_minutes_offset));
                    rep.build_micros =
                        u32::try_from(started.elapsed().as_micros()).unwrap_or(u32::MAX);
                    st.last_build_minute = rep.game_minute;
                    st.build_failed = false;
                    if roles_stale {
                        // Back off while stale rebuilds promote no
                        // previously empty pool (one that stays empty with
                        // free places); capped well under a game shift.
                        let changed = st.ctrl.topology().promoted() > 0;
                        st.stale_interval = if changed {
                            ROSTER_STALE_MIN_INTERVAL_TICKS
                        } else {
                            st.stale_interval
                                .saturating_mul(2)
                                .min(ROSTER_STALE_MAX_INTERVAL_TICKS)
                        };
                        st.stale_cooldown = st.stale_interval;
                        st.stale_rebuilds = st.stale_rebuilds.saturating_add(1);
                        rep.roles_stale_hits = stale_hits;
                    }
                    rep.roles_stale_rebuilds = st.stale_rebuilds;
                    st.last_roster = rep;
                    st.roster_gen = st.city_gen.max(1);
                    st.roster_wait = ROSTER_MIN_INTERVAL_TICKS;
                    // Groups seeded by this very build are consumed by it.
                    st.groups_seen = st.ctrl.topology().learned();
                    Ok(rep)
                }
                Err(e) => {
                    if roles_stale {
                        st.stale_cooldown = st.stale_interval;
                    }
                    st.build_failed = true;
                    st.roster_wait = ROSTER_RETRY_TICKS;
                    Err(e)
                }
            };
            Some(r)
        })
        .flatten()
    }

    /// Main-thread pin sweep (every [`PIN_SWEEP_TICKS`] calls, zero-alloc):
    /// clears every commuter pin whose transaction slot is free / invalid,
    /// whose creation tick (`trans + 0xc0`) no longer matches the pin's
    /// stamp, or (outside shadow mode) whose `rec92 + 0x30` left the pin's
    /// serving pool, and frees every city-bus slot whose transaction ended
    /// the same way; then republishes the lock-free gauges, so
    /// [`Self::active_od_pins`] / [`Self::active_bus_slots`] return to `0`
    /// once pinned trips finish and every lock-free fast path is restored.
    /// `Some((commuter pins cleared, bus slots freed))` when a sweep ran.
    pub fn sweep_pins<M: EngineMemory + ?Sized>(&self, mem: &M, veh: u32) -> Option<(u32, u32)> {
        let t = self.target()?;
        self.try_with_state(|st| {
            if st.sweep_wait > 0 {
                st.sweep_wait -= 1;
                return None;
            }
            st.sweep_wait = PIN_SWEEP_TICKS - 1;
            if st.ctrl.trip_pins().active_count() == 0 && st.bus.slot_count() == 0 {
                return Some((0, 0));
            }
            let sim = match live_sim(mem, t, veh) {
                Ok(Ok(sim)) => sim,
                // Redirect guard / foreign vehicle / bad sim: next time.
                _ => return None,
            };
            let check_pool = !st.ctrl.config().shadow;
            let od = st.ctrl.sweep_pins(|idx, pin| {
                let pool = (check_pool && pin.pool_key != POOL_KEY_ANY).then_some(pin.pool_key);
                trip_alive(mem, t, veh, sim, idx, pin.stamp, pool)
            });
            let bus = st
                .bus
                .retain_live(|idx, stamp| trip_alive(mem, t, veh, sim, idx, stamp, None));
            Some((od, bus))
        })
        .flatten()
    }

    /// Hands the pending `SelectKey` trace lines to `f` (main thread,
    /// logging) and clears them; `0` if busy. Zero-alloc.
    pub fn drain_sk_trace(&self, f: impl FnMut(&SkTrace)) -> usize {
        self.try_with_state(|st| st.ctrl.drain_sk_trace(f))
            .unwrap_or(0)
    }

    /// Hands the pending return-trip `SelectKey` trace lines to `f` (main
    /// thread, logging) and clears them; `0` if busy. Zero-alloc.
    pub fn drain_ret_trace(&self, f: impl FnMut(&SkTrace)) -> usize {
        self.try_with_state(|st| st.ctrl.drain_ret_trace(f))
            .unwrap_or(0)
    }

    /// Hands the pending `PoolMismatch` diagnostics to `f` (main thread,
    /// logging) and clears them; `0` if busy. Zero-alloc.
    pub fn drain_pool_mismatch_diags(&self, f: impl FnMut(&PoolMismatchDiag)) -> usize {
        self.try_with_state(|st| st.ctrl.drain_pool_mismatch_diags(f))
            .unwrap_or(0)
    }

    /// `Sc13OdStatus` snapshot, built **lock-free** from atomics (never
    /// contends with the sim thread for the state lock; always `Some`).
    /// After `SdDrain` it keeps the session totals.
    #[must_use]
    pub fn status(&self, installed_sites: u32, gate_panics: u32) -> Option<Sc13OdStatus> {
        let snap = self.stats.get().map(|s| s.snapshot()).unwrap_or_default();
        let mut s = Sc13OdStatus::from_snapshot(&snap);
        let r = |i: usize| self.roster[i].load(Ordering::Acquire);
        s.mode = self.mode.load(Ordering::Acquire);
        s.active_pins = self.active_od_pins();
        s.roster_residences = r(0);
        s.roster_workplaces = r(1);
        s.roster_wp_mapped = r(2);
        s.roster_builds = r(3);
        s.roster_outbound = r(4);
        s.roster_return = r(5);
        s.enabled = u32::from(self.is_enabled());
        s.installed_sites = installed_sites;
        s.shadow = u32::from(self.is_shadow());
        s.steering_sites = if self.steering_active() { 4 } else { 0 };
        s.panics = s.panics.saturating_add(u64::from(gate_panics));
        Some(s)
    }

    /// The armed target if the hook may run (`None` = vanilla).
    fn armed(&self, tripped: bool) -> Option<&OdLiveTarget> {
        if tripped || !self.is_enabled() {
            return None;
        }
        self.target()
    }
}

/// `true` once the roster holds at least one binding.
fn roster_populated(ctrl: &OdPersistController) -> bool {
    ctrl.assignments().outbound_len() > 0 || ctrl.assignments().return_len() > 0
}

/// `veh -> sim -> trans` for `trans_idx`: `Ok(Some((sim, trans)))`,
/// `Ok(None)` for a skip.
fn live_trip<M: EngineMemory + ?Sized>(
    mem: &M,
    t: &OdLiveTarget,
    veh: u32,
    trans_idx: u32,
) -> Result<Option<(u32, u32)>, OdLiveError> {
    let Ok(sim) = live_sim(mem, t, veh)? else {
        return Ok(None);
    };
    Ok(resolve_trans_addr(mem, &t.chain, sim, trans_idx)?
        .ok()
        .map(|a| (sim, a)))
}

/// Main ticks between two [`OdShared::sweep_pins`] passes.
pub const PIN_SWEEP_TICKS: u32 = 64;

/// The trip's live serving pool key `[rec92 + 0x30]`.
fn live_pool_key<M: EngineMemory + ?Sized>(
    mem: &M,
    l: &OdPersistLayout,
    veh: u32,
    trans_idx: u32,
) -> Result<u32, OdLiveError> {
    let rec = rec92_addr(mem, l, veh, trans_idx)?;
    rd_u32(mem, rec.wrapping_add(l.rec92_pool_key_offset))
}

/// `true` while transaction `trans_idx` is live (slot in use), still the
/// one created at `stamp` (`trans + 0xc0`) and, with `pool`, still served
/// by that pool (`rec92 + 0x30`). Unreadable data is `false` (fail open:
/// the pin is dropped, vanilla takes over).
fn trip_alive<M: EngineMemory + ?Sized>(
    mem: &M,
    t: &OdLiveTarget,
    veh: u32,
    sim: u32,
    trans_idx: u32,
    stamp: u32,
    pool: Option<u32>,
) -> bool {
    let Ok(Ok(trans)) = resolve_trans_addr(mem, &t.chain, sim, trans_idx) else {
        return false;
    };
    if rd_u32(mem, trans.wrapping_add(t.layout.trans_created_tick_offset)) != Ok(stamp) {
        return false;
    }
    pool.is_none_or(|p| live_pool_key(mem, &t.layout, veh, trans_idx) == Ok(p))
}

/// Speed (`agent + 0x15c`) at or below this is "stopped" (same bound as
/// the §30 stop-line nudge gate 1).
pub const STUCK_SPEED: f32 = 1.0;

/// How a stopped agent's `PickNext` is treated ([`agent_stuck_state`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StuckState {
    /// Moving, mid-countdown, a fresh spawn or a short (`< 10 s`) stop:
    /// steered as usual.
    None,
    /// Stuck re-plan of a medium standstill: vanilla's stuck escape picks
    /// the hop, the pin is kept.
    SkipOnly,
    /// Stuck re-plan of a true jam (standstill `>= STUCK_DROP_ELAPSED_S`):
    /// vanilla's escape, and the pin is dropped.
    DropPin,
}

/// A stuck re-plan as seen by one `PickNext` call: left to vanilla;
/// `count` (the first slot of the re-plan) adds one consecutive stuck
/// re-plan; `drop` drops the pin at once.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StuckReplan {
    /// Counts one consecutive stuck re-plan.
    pub count: bool,
    /// Drop the pin now (true jam).
    pub drop: bool,
}

impl StuckState {
    /// The re-plan for a `PickNext` of slot `idx` (`None` = steered).
    #[must_use]
    pub const fn replan(self, idx: u32) -> Option<StuckReplan> {
        match self {
            Self::None => None,
            Self::SkipOnly => Some(StuckReplan {
                count: idx == 1,
                drop: false,
            }),
            Self::DropPin => Some(StuckReplan {
                count: idx == 1,
                drop: true,
            }),
        }
    }
}

/// Classifies a pure `(speed, stuck timer +0x180, standstill +0x184)`
/// reading (`None` = unreadable):
///
/// * moving (`speed > `[`STUCK_SPEED`]) or mid-countdown (`0 < timer`,
///   not the exact `5.0` re-arm): [`StuckState::None`];
/// * re-arm (`timer == 5.0`, written by spawns **and** by the `0x733a65`
///   stuck block right before its `FullReplan`): standstill `<`
///   [`STUCK_SKIP_ELAPSED_S`] → `None` (fresh spawn `0.0`, first short stop
///   `5.0`: steered); `< `[`STUCK_DROP_ELAPSED_S`] → `SkipOnly`; else
///   `DropPin`;
/// * expired (`timer <= 0` or NaN; the §30 nudge zeroes it to trigger the
///   stuck block): `SkipOnly` below [`STUCK_DROP_ELAPSED_S`], `DropPin` at
///   or above it.
///
/// Unreadable / NaN fields fail open to `SkipOnly` (vanilla, pin kept).
#[must_use]
pub fn classify_stuck(
    speed: Option<f32>,
    timer: Option<f32>,
    elapsed: Option<f32>,
    rearm_bits: u32,
) -> StuckState {
    if speed.is_some_and(|v| v > STUCK_SPEED) {
        return StuckState::None;
    }
    let Some(timer) = timer else {
        return StuckState::SkipOnly;
    };
    let rearm = timer.to_bits() == rearm_bits;
    let expired = timer.is_nan() || timer <= 0.0;
    if !rearm && !expired {
        return StuckState::None;
    }
    let Some(elapsed) = elapsed.filter(|e| !e.is_nan()) else {
        return StuckState::SkipOnly;
    };
    if elapsed >= STUCK_DROP_ELAPSED_S {
        StuckState::DropPin
    } else if expired || elapsed >= STUCK_SKIP_ELAPSED_S {
        StuckState::SkipOnly
    } else {
        StuckState::None
    }
}

/// [`classify_stuck`] on `agent`'s live speed (`+0x15c`), stuck timer
/// (`+0x180`) and continuous standstill (`+0x184`, reset to `0.0` on every
/// moving frame at `0x71dbe8`, incremented while stopped; a stuck re-arm
/// never resets it, so it measures the whole standstill).
fn agent_stuck_state<M: EngineMemory + ?Sized>(
    mem: &M,
    h: &crate::profiles::HystLayout,
    agent: u32,
) -> StuckState {
    let timer_va = agent.wrapping_add(h.agent_stuck_timer_offset);
    classify_stuck(
        mem.read_pod::<f32>(agent.wrapping_add(h.agent_speed_offset)),
        mem.read_pod::<f32>(timer_va),
        mem.read_pod::<f32>(timer_va.wrapping_add(4)),
        h.stuck_timer_rearm_bits,
    )
}

/// An in-place `rec92 + 0xc[0] <-> [i]` swap promoting the serving pool
/// key to index `0` so vanilla `SelectKey` selects it natively (§36.1):
/// `[addr0]` held `key0`, `[addr_i]` held `key_i` (the served key).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PoolSwap {
    /// `&rec92.keys[0]`.
    pub addr0: u32,
    /// The original key at index `0`.
    pub key0: u32,
    /// `&rec92.keys[i]`.
    pub addr_i: u32,
    /// The original key at index `i` (the served pool).
    pub key_i: u32,
}

/// Legacy name: the optional promotion of one `SelectKey` call.
pub type PoolPromotion = Option<PoolSwap>;

/// What [`after_select_key`] must undo once vanilla `SelectKey` returned.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SelectKeyUndo {
    /// The `rec92 + 0xc` promotion to swap back (game memory unchanged
    /// once `SelectKey` returned).
    pub swap: Option<PoolSwap>,
    /// `(trans_idx, stamp)` of the pin this call created (cleared if
    /// vanilla `SelectKey` fails: no pin outlives a failed spawn).
    pub pin: Option<(u32, u32)>,
}

/// `SelectKey` (`0x83c570`) pre-hook body (portable, zero-alloc, fail-open,
/// read-only: no `rec92 + 0xc` promotion, see [`before_select_key_mut`]).
///
/// Vanilla (`Bypassed`, no counter) while: kill switch tripped, disarmed,
/// roster empty, state busy, not cartraffic, redirect guard set, free slot,
/// or a non-car trip. The trip's cargo is classified as a whole (§34.3:
/// outbound `simworkerw{t}` from a residence, return `carw{t}` + `2116` +
/// `5516` from a workplace); with a live (§34) roster the trip's open
/// candidate pools of the right purpose (§36.4: job pools outbound, home
/// pools on the way back) are read from `rec92 + 0xc` and the binding is
/// picked across all of them. A commute offered no such pool at all (the
/// `2677` home-to-home trips) is vanilla, uncounted. Engine data failing validation
/// counts an `errors` and returns [`SpawnDecision::Error`]. Shadow mode pins
/// too (pure telemetry). The caller **always** forwards to vanilla `SelectKey`
/// afterwards. Every call bumps [`OdSelectDiag`] (`sk_calls` + exactly one
/// exit).
pub fn before_select_key<M: EngineMemory + ?Sized>(
    shared: &OdShared,
    tripped: bool,
    mem: &M,
    call: &SelectKeyCall,
) -> SpawnDecision {
    let Some((mut g, mut plan)) = select_key_plan(shared, tripped, mem, call) else {
        return SpawnDecision::Bypassed;
    };
    let Some(st) = g.as_deref_mut() else {
        return SpawnDecision::Bypassed;
    };
    if let Some(p) = plan.commit.take()
        && st.ctrl.commit_spawn(&p)
    {
        st.reset_rejects(p.trans_idx);
    }
    shared.publish_pins(st, false);
    plan.decision
}

/// Like [`before_select_key`], and in active (non-shadow, steering-active)
/// mode also promotes the served candidate pool key to `rec92 + 0xc[0]`
/// in-place whenever it is not already at index `0` (also for a lazily
/// created pool ahead of it) so vanilla `SelectKey` selects that pool
/// natively (§36.1). The swap is written **before** the pin and the
/// per-shift quota are committed: a failed write (the first one restored if
/// the second fails) skips the pin and preserves the vector
/// ([`SpawnDecision::Error`]). Returns the [`SelectKeyUndo`] the caller
/// hands to [`after_select_key`] right after vanilla `SelectKey`.
pub fn before_select_key_mut<M: EngineMemory + ?Sized>(
    shared: &OdShared,
    tripped: bool,
    mem: &mut M,
    call: &SelectKeyCall,
) -> (SpawnDecision, SelectKeyUndo) {
    let mut undo = SelectKeyUndo::default();
    let Some((mut g, plan)) = select_key_plan(shared, tripped, &*mem, call) else {
        return (SpawnDecision::Bypassed, undo);
    };
    let Some(st) = g.as_deref_mut() else {
        return (SpawnDecision::Bypassed, undo);
    };
    let mut dec = plan.decision;
    if let Some(p) = plan.commit {
        let swap = plan.promote.filter(|_| shared.steering_active());
        // Armed once the promotion is written: any early exit, failure or
        // **panic** before it is handed to `after_select_key` swaps game
        // memory back (vanilla `SelectKey` then sees the original vector).
        let mut guard = SwapGuard {
            mem: &mut *mem,
            swap: None,
        };
        let written = match swap {
            None => true,
            Some(sw) => {
                let ok = if guard.mem.write_pod(sw.addr0, sw.key_i) {
                    if guard.mem.write_pod(sw.addr_i, sw.key0) {
                        true
                    } else {
                        // Never leave a half swap: put index 0 back.
                        let _ = guard.mem.write_pod(sw.addr0, sw.key0);
                        false
                    }
                } else {
                    false
                };
                if ok {
                    OdSelectDiag::bump(&shared.sk_diag.swap_writes);
                    guard.swap = Some(sw);
                } else {
                    OdSelectDiag::bump(&shared.sk_diag.swap_write_failures);
                }
                ok
            }
        };
        #[cfg(test)]
        tests::maybe_panic_after_swap();
        if written && st.ctrl.commit_spawn(&p) {
            st.reset_rejects(p.trans_idx);
            undo.pin = Some((p.trans_idx, p.pin.stamp));
            // Handed over: `after_select_key` swaps it back.
            undo.swap = guard.swap.take();
        } else {
            OdStats::bump(&st.ctrl.stats.errors);
            dec = SpawnDecision::Error;
        }
        drop(guard);
    }
    shared.publish_pins(st, false);
    (dec, undo)
}

/// Restores a written `rec92 + 0xc` promotion on drop unless it was handed
/// over (`swap` taken): failure paths and panics inside
/// [`before_select_key_mut`] never leave game memory swapped.
struct SwapGuard<'a, M: EngineMemory + ?Sized> {
    mem: &'a mut M,
    swap: Option<PoolSwap>,
}

impl<M: EngineMemory + ?Sized> Drop for SwapGuard<'_, M> {
    fn drop(&mut self) {
        if let Some(sw) = self.swap.take() {
            let _ = self.mem.write_pod(sw.addr0, sw.key0);
            let _ = self.mem.write_pod(sw.addr_i, sw.key_i);
        }
    }
}

/// What [`after_select_key`] did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AfterSelectKey {
    /// The promotion was swapped back.
    pub swapped_back: bool,
    /// The vector no longer held our keys: left as found.
    pub swap_mismatch: bool,
    /// The pin of a failed spawn was cancelled (or parked for cancel).
    pub pin_cancelled: bool,
}

/// `SelectKey` post-hook (portable, zero-alloc), run right after vanilla
/// `SelectKey(veh, trans_idx, force_curb)` returned `al`:
///
/// 1. swaps the `rec92 + 0xc` promotion back (only if both slots still hold
///    our keys), so game memory is unchanged once `SelectKey` returned;
/// 2. if `al & 0xff == 0` (spawn failed) and this call created a pin, clears
///    it (stamp-checked; parked for the next lock holder while the state
///    lock is busy), so a failed spawn never leaks a pin.
pub fn after_select_key<M: EngineMemory + ?Sized>(
    shared: &OdShared,
    mem: &mut M,
    undo: &SelectKeyUndo,
    al: u32,
) -> AfterSelectKey {
    let mut out = AfterSelectKey::default();
    if let Some(sw) = undo.swap {
        let ours = mem.read_pod::<u32>(sw.addr0) == Some(sw.key_i)
            && mem.read_pod::<u32>(sw.addr_i) == Some(sw.key0);
        if ours && mem.write_pod(sw.addr0, sw.key0) {
            if !mem.write_pod(sw.addr_i, sw.key_i) {
                // Keep the vector a permutation of the original.
                let _ = mem.write_pod(sw.addr0, sw.key_i);
                OdSelectDiag::bump(&shared.sk_diag.swap_back_mismatch);
                out.swap_mismatch = true;
            } else {
                OdSelectDiag::bump(&shared.sk_diag.swap_backs);
                out.swapped_back = true;
            }
        } else {
            OdSelectDiag::bump(&shared.sk_diag.swap_back_mismatch);
            out.swap_mismatch = true;
        }
    }
    if al & 0xff == 0
        && let Some((idx, stamp)) = undo.pin
    {
        out.pin_cancelled = match shared.state.try_lock() {
            Ok(mut g) => match g.as_deref_mut() {
                Some(st) => {
                    let c = st.ctrl.cancel_pin(idx, stamp);
                    if c {
                        OdSelectDiag::bump(&shared.sk_diag.spawn_cancels);
                    }
                    shared.publish_pins(st, false);
                    c
                }
                None => false,
            },
            Err(_) => shared.park_cancel(idx, stamp),
        };
    }
    out
}

/// The decided, not yet committed outcome of one `SelectKey` pre-hook call.
#[derive(Clone, Copy, Debug)]
struct SelectKeyPlan {
    decision: SpawnDecision,
    commit: Option<SpawnPlan>,
    promote: Option<PoolSwap>,
}

type StateGuard<'a> = std::sync::MutexGuard<'a, Option<Box<OdRuntimeState>>>;

/// Counts the call, takes the state lock and plans the spawn. `None`
/// (vanilla) when disarmed / busy / unconfigured; otherwise the held lock
/// and the plan (exit counted, trace recorded).
fn select_key_plan<'a, M: EngineMemory + ?Sized>(
    shared: &'a OdShared,
    tripped: bool,
    mem: &M,
    call: &SelectKeyCall,
) -> Option<(StateGuard<'a>, SelectKeyPlan)> {
    let d = &shared.sk_diag;
    OdSelectDiag::bump(&d.sk_calls);
    let Some(t) = shared.armed(tripped) else {
        d.exit(SkExit::Disarmed);
        return None;
    };
    let Ok(mut g) = shared.state.try_lock() else {
        d.exit(SkExit::Busy);
        return None;
    };
    let Some(st) = g.as_deref_mut() else {
        d.exit(SkExit::Disarmed);
        return None;
    };
    shared.drain_cancels(st);
    let mut trace = SkTrace {
        trans_idx: call.trans_idx,
        ..SkTrace::EMPTY
    };
    let mut wp_origin = false;
    let (decision, commit, promote, exit) =
        select_key_body(st, d, t, mem, call, &mut trace, &mut wp_origin);
    d.exit(exit);
    let ret_candidate = trace.cargo_flags & SK_CARGO_RETURN_MARKERS != 0 || wp_origin;
    if exit.traced() || ret_candidate {
        trace.exit = exit;
        trace.decision = decision;
        trace.detour_m = commit.map_or(u32::MAX, |p| p.detour_m);
    }
    if exit.traced() {
        st.ctrl.record_sk_trace(&trace);
    }
    if ret_candidate {
        st.ctrl.record_ret_trace(&trace);
    }
    Some((
        g,
        SelectKeyPlan {
            decision,
            commit,
            promote,
        },
    ))
}

type SkBody = (SpawnDecision, Option<SpawnPlan>, Option<PoolSwap>, SkExit);

#[allow(clippy::too_many_lines)]
fn select_key_body<M: EngineMemory + ?Sized>(
    st: &mut OdRuntimeState,
    d: &OdSelectDiag,
    t: &OdLiveTarget,
    mem: &M,
    call: &SelectKeyCall,
    trace: &mut SkTrace,
    wp_origin: &mut bool,
) -> SkBody {
    const fn exit(e: SkExit) -> SkBody {
        let dec = if matches!(e, SkExit::Error) {
            SpawnDecision::Error
        } else {
            SpawnDecision::Bypassed
        };
        (dec, None, None, e)
    }
    let ctrl = &mut st.ctrl;
    if !roster_populated(ctrl) {
        return exit(SkExit::NoRoster);
    }
    let cargo_map = ctrl.config().cargo_map;
    let found = live_trip(mem, t, call.veh, call.trans_idx).and_then(|trip| match trip {
        Some((sim, trans)) => {
            Ok(read_trip_cargo(mem, t, trans, &cargo_map)?.map(|cargo| (sim, trans, cargo)))
        }
        None => Ok(None),
    });
    let (sim, trans_addr, cargo) = match found {
        Ok(Some(x)) => x,
        Ok(None) => return exit(SkExit::NotCarOrGuard),
        Err(_) => {
            OdStats::bump(&ctrl.stats.errors);
            return exit(SkExit::Error);
        }
    };
    // A validated car trip: whatever this spawn decides, it never inherits
    // a pin of an earlier transaction that reused `(trans_idx, tick)`.
    ctrl.on_trip_finished(call.trans_idx);
    trace.set_cargo(&cargo);
    // Non-commuter cargo (shoppers, freight, empty): vanilla, uncounted.
    if cargo.worker_tier.is_none() && cargo.car_tier.is_none() && cargo.legacy.is_none() {
        return exit(SkExit::NonCommuter);
    }
    let source_unit = trans_addr.wrapping_add(t.layout.trans_source_unit_offset);
    let created = trans_addr.wrapping_add(t.layout.trans_created_tick_offset);
    let (Some(source_unit), Some(created_tick)) = (
        mem.read_pod::<u32>(source_unit),
        mem.read_pod::<u32>(created),
    ) else {
        OdStats::bump(&ctrl.stats.errors);
        return exit(SkExit::Error);
    };
    trace.src = source_unit;
    let a = ctrl.assignments();
    let (has_out, has_ret) = (a.has_outbound(source_unit), a.has_return(source_unit));
    *wp_origin = has_ret || ctrl.is_roster_workplace(source_unit);
    let res_origin = has_out || ctrl.is_roster_residence(source_unit);
    let class = cargo_map.classify_trip(&cargo, res_origin, *wp_origin);
    // §36.7: a marker-less evening commute (`simworkerw` + `carw` leaving a
    // workplace) is only provisional until its pools confirm it below.
    let keyed_ret = match class {
        None => cargo_map.classify_keyed_return(&cargo, res_origin, *wp_origin),
        Some(_) => None,
    };
    // Not a managed commute (shoppers with `carw`, units outside the
    // roster): vanilla, uncounted (only the log-only breakdown says why).
    let Some(cargo_class) = class.or(keyed_ret) else {
        d.unclassified.record(&cargo, *wp_origin);
        return exit(SkExit::Unclassified);
    };
    let (dir, wealth) = (cargo_class.direction, cargo_class.wealth);
    let bound = match dir {
        TripDirection::Outbound => has_out,
        TripDirection::ReturnHome => has_ret,
    };
    let req = SpawnRequest {
        trans_idx: call.trans_idx,
        created_tick,
        source_unit,
        cargo_id: cargo.legacy.unwrap_or(CARGO_ID_UNSET),
    };
    let mut cap = LiveWaypointCapacity {
        mem,
        layout: &t.layout,
        veh: call.veh,
        sim,
    };
    if ctrl.gauges().builds == 0 {
        // Roster loaded without the live builder: no pool knowledge, so a
        // provisional return can never be confirmed.
        if keyed_ret.is_some() {
            d.unclassified.record(&cargo, *wp_origin);
            return exit(SkExit::Unclassified);
        }
        if !bound {
            return exit(SkExit::Unbound);
        }
        let (dec, _, plan) =
            ctrl.plan_car_spawn_in_pools(&req, Some(cargo_class), &[POOL_KEY_ANY], &mut cap);
        return (dec, plan, None, SkExit::Decided);
    }
    let l = &t.layout;
    let mut key_buf = [0u32; MAX_REC_KEYS as usize];
    let Ok((rec, kb, n)) = read_rec_keys(mem, l, call.veh, call.trans_idx, &mut key_buf) else {
        OdStats::bump(&ctrl.stats.errors);
        return exit(SkExit::Error);
    };
    let keys = &key_buf[..n];
    trace.set_cands(keys, ctrl.topology());
    let populated = ctrl.topology().is_populated();
    // A pool that was empty / unknown at the roster build and has free
    // places now (a shift opened since, e.g. 05:48 -> 06:00): the roles,
    // and the groups and bindings built on them, are out of date and the
    // roster rebuilds soon. Checked for every classified commuter, bound
    // or not (§36.8): with a thin roster most sources are unbound, and
    // their trips are the ones that reveal it. The `1049` funnel is
    // `Other` (it lists type-83 waypoints), never a trigger.
    let stale = populated && stale_open_key(mem, l, call.veh, ctrl.topology(), keys);
    if stale {
        ctrl.topology_mut().mark_stale_roles();
        trace.roles_stale = true;
    }
    // A job -> job trip carries the cargo of a marker-less return (§36.7):
    // only a worker offered no job pool goes home, and a stale pool may be
    // a job pool, so it is not confirmed.
    if keyed_ret.is_some() && (stale || !ctrl.topology().offers_no_job_pool(keys)) {
        d.unclassified.record(&cargo, *wp_origin);
        return exit(SkExit::Unclassified);
    }
    if populated {
        let unknown = keys
            .iter()
            .filter(|&&k| ctrl.topology().role(k) == PoolRole::Unknown)
            .count();
        if unknown > 0 {
            d.unknown_role_keys
                .fetch_add(unknown as u64, Ordering::Relaxed);
        }
        // §36.4: the purpose-typed target pools this trip is offered.
        let group = ctrl.topology().target_group(dir, keys);
        if group.is_empty() {
            // No job (outbound) / home (return) pool at all: not a
            // job-seeking commute (`2677` trips), vanilla, uncounted.
            return exit(SkExit::NoTargetGroup);
        }
        let relevant = ctrl.tier_has_sources(dir, wealth);
        ctrl.topology_mut()
            .record_group_relevant(dir, wealth, &group, relevant);
    }
    if !bound {
        return exit(SkExit::Unbound);
    }
    // Open target pools in `rec92 + 0xc` order (vanilla takes the first
    // open key of the whole list).
    let target = PoolRole::target_of(dir);
    let mut open = [0u32; MAX_REC_KEYS as usize];
    let mut n_open = 0usize;
    for &key in keys {
        let free = match pool_free(mem, l, call.veh, key) {
            Ok(f) => f,
            Err(_) => {
                OdStats::bump(&ctrl.stats.errors);
                return exit(SkExit::Error);
            }
        };
        if free <= 0 {
            continue;
        }
        if !populated || ctrl.topology().role(key) == target {
            open[n_open] = key;
            n_open += 1;
        }
    }
    if !populated && n_open == 0 {
        // Nothing open: SelectKey keeps the old `rec + 0x30` key.
        match rd_u32(mem, rec.wrapping_add(l.rec92_pool_key_offset)) {
            Ok(k) => {
                open[0] = k;
                n_open = 1;
            }
            Err(_) => {
                OdStats::bump(&ctrl.stats.errors);
                return exit(SkExit::Error);
            }
        }
    }
    let (dec, served, plan) =
        ctrl.plan_car_spawn_in_pools(&req, Some(cargo_class), &open[..n_open], &mut cap);
    // Promote whenever the served pool is not already at index 0: vanilla
    // may lazily create (and take) a pool listed ahead of it.
    let promote = match dec {
        SpawnDecision::Pinned(_) => keys
            .iter()
            .position(|&k| k == served)
            .filter(|&i| i > 0)
            .map(|i| PoolSwap {
                addr0: kb,
                key0: keys[0],
                addr_i: kb.wrapping_add((i as u32) * 4),
                key_i: served,
            }),
        SpawnDecision::PoolMismatch => {
            ctrl.record_pool_mismatch(dir, wealth, source_unit, keys);
            None
        }
        _ => None,
    };
    (dec, plan, promote, SkExit::Decided)
}

/// `ScanStop` (`0x724b30`) pre-hook body (portable, zero-alloc,
/// fail-open). [`ReserveDecision::RejectOtherStop`] means the stub returns
/// `al = 0` **without** calling vanilla (the entry is not the pinned
/// target waypoint); every other decision runs vanilla `ScanStop`, so
/// native occupancy, release and the `agent+0xcc` push are untouched.
///
/// Never filters commuters unless [`OdShared::steering_active`] (§34.4
/// invariant: no `ScanStop` filtering without the four `PickNext` steering
/// hooks, and none in shadow mode). Target liveness / spare capacity is
/// checked before any reject; after [`MAX_PIN_REJECT_LINKS`] distinct
/// links (or [`MAX_PIN_TOTAL_REJECTS`] entries) of rejects the pin is
/// dropped (vanilla).
///
/// With [`OdShared::bus_active`], **city buses** (`bust1` / `bust2`) are
/// de-clumped first (§36.4, see [`BusDeclumpState`]); buses never reach
/// the commuter filter. Same as [`before_scan_stop_with`] without the
/// `Sc13BusStatus` counters.
pub fn before_scan_stop<M: EngineMemory + ?Sized>(
    shared: &OdShared,
    tripped: bool,
    mem: &M,
    call: &ScanStopCall,
) -> ReserveDecision {
    before_scan_stop_with(shared, None, tripped, mem, call)
}

/// [`before_scan_stop`] that also records each city-bus evaluation into
/// `bus_stats` (the `Sc13BusStatus` counters, ABI unchanged).
///
/// A `reserve == 0` probe ([`ScanStopCall::reserve`], §36.5 `[R1]`) is
/// counted in [`OdSelectDiagSnapshot::probe_skips`] and passed through at
/// once: it neither filters commuters nor diverts city buses (a probe
/// reserves nothing, so a diversion would only distort its answer).
pub fn before_scan_stop_with<M: EngineMemory + ?Sized>(
    shared: &OdShared,
    bus_stats: Option<&crate::bus_dispatch::BusHookStats>,
    tripped: bool,
    mem: &M,
    call: &ScanStopCall,
) -> ReserveDecision {
    if !call.reserve {
        OdSelectDiag::bump(&shared.sk_diag.probe_skips);
        return ReserveDecision::PassThroughVanilla;
    }
    let commuter = shared.armed(tripped).is_some() && shared.steering_active();
    let bus = shared.bus_armed(tripped);
    if !commuter && bus.is_none() {
        return ReserveDecision::PassThroughVanilla;
    }
    // Commuters only and nothing pinned (the common case): lock-free out.
    if bus.is_none() && shared.active_od_pins() == 0 {
        return ReserveDecision::PassThroughVanilla;
    }
    let Some(t) = shared.target() else {
        return ReserveDecision::PassThroughVanilla;
    };
    let Ok(mut g) = shared.state.try_lock() else {
        return ReserveDecision::PassThroughVanilla;
    };
    let Some(st) = g.as_deref_mut() else {
        return ReserveDecision::PassThroughVanilla;
    };
    if let Some((bt, bl)) = bus
        && let Some((d, outcome)) = bus_declump::scan_stop(st, &shared.bus_stats, bt, bl, mem, call)
    {
        shared.publish_pins(st, true);
        if let Some(s) = bus_stats {
            s.record_declump(outcome);
        }
        return d;
    }
    if !commuter {
        return ReserveDecision::PassThroughVanilla;
    }
    let d = commuter_scan_stop(st, t, mem, call);
    shared.publish_pins(st, false);
    d
}

/// Commuter half of [`before_scan_stop_with`] (state lock held).
fn commuter_scan_stop<M: EngineMemory + ?Sized>(
    st: &mut OdRuntimeState,
    t: &OdLiveTarget,
    mem: &M,
    call: &ScanStopCall,
) -> ReserveDecision {
    // Nothing pinned: nothing to filter (the common case).
    if st.ctrl.trip_pins().active_count() == 0 {
        return ReserveDecision::PassThroughVanilla;
    }
    let l = &t.layout;
    let found = live_sim(mem, t, call.veh).and_then(|sim| {
        let Ok(sim) = sim else { return Ok(None) };
        let trans_idx = agent_trans_idx(mem, l, call.veh, call.agent)?;
        let Ok(trans) = resolve_trans_addr(mem, &t.chain, sim, trans_idx)? else {
            return Ok(None);
        };
        let tick = rd_u32(mem, trans.wrapping_add(l.trans_created_tick_offset))?;
        let wa = call.entry.wrapping_add(l.stop_entry_wp_offset);
        let wp = mem.read_pod::<i32>(wa).ok_or(OdLiveError::Unreadable(wa))?;
        Ok(Some((sim, trans_idx, tick, wp)))
    });
    let (sim, trans_idx, tick, wp) = match found {
        Ok(Some(x)) => x,
        Ok(None) => return ReserveDecision::PassThroughVanilla,
        Err(_) => {
            OdStats::bump(&st.ctrl.stats.errors);
            return ReserveDecision::PassThroughVanilla;
        }
    };
    // Mid-trip re-target (`rec92 + 0x30` left the pin's pool): drop the
    // pin, vanilla takes this very entry. Only pinned trips pay the read.
    if matches!(st.ctrl.trip_pins().get(trans_idx, tick), PinLookup::Hit(p) if p.pool_key != POOL_KEY_ANY)
    {
        match live_pool_key(mem, l, call.veh, trans_idx) {
            Ok(pool) if !st.ctrl.check_pin_pool(trans_idx, tick, pool) => {
                return ReserveDecision::PassThroughVanilla;
            }
            Ok(_) => {}
            Err(_) => {
                OdStats::bump(&st.ctrl.stats.errors);
                return ReserveDecision::PassThroughVanilla;
            }
        }
    }
    let mut cap = LiveWaypointCapacity {
        mem,
        layout: l,
        veh: call.veh,
        sim,
    };
    let d = st.ctrl.on_scan_stop(
        &ScanStopRequest {
            trans_idx,
            created_tick: tick,
            candidate_wp: wp,
        },
        &mut cap,
    );
    if d == ReserveDecision::RejectOtherStop {
        let pa = call.agent.wrapping_add(l.agent_path_key_offset);
        let link_key = mem.read_pod::<u16>(pa).map_or(-1, |v| i32::from(v as i16));
        if st.reject_budget_spent(trans_idx, tick, link_key) {
            // Never let a pinned car scan forever: drop the pin, vanilla runs.
            st.ctrl.on_trip_finished(trans_idx);
            OdStats::bump(&st.ctrl.stats.reject_budget_drops);
            OdStats::bump(&st.ctrl.stats.stale_or_unmapped);
            return ReserveDecision::PassThroughVanilla;
        }
    }
    d
}

/// Steering query (portable): the pinned trip's next half-edge toward its
/// target on the live target field. Anything else (disarmed, shadow,
/// unpinned, stale, unreachable, busy, bad memory) is
/// [`SteerDecision::PassThroughVanilla`] / [`SteerDecision::Bypassed`] /
/// [`SteerDecision::Unreachable`].
pub fn pinned_next_hop<M: EngineMemory + ?Sized>(
    shared: &OdShared,
    tripped: bool,
    mem: &M,
    veh: u32,
    trans_idx: u32,
    current_link_end: i32,
) -> SteerDecision {
    let Some(t) = shared.armed(tripped) else {
        return SteerDecision::Bypassed;
    };
    if shared.active_od_pins() == 0 {
        return SteerDecision::PassThroughVanilla;
    }
    let Ok(mut g) = shared.state.try_lock() else {
        return SteerDecision::Bypassed;
    };
    let Some(st) = g.as_deref_mut() else {
        return SteerDecision::Bypassed;
    };
    if st.ctrl.trip_pins().active_count() == 0 {
        return SteerDecision::PassThroughVanilla;
    }
    let created_tick = match trip_tick(mem, t, veh, trans_idx) {
        Ok(Some(x)) => x,
        Ok(None) => return SteerDecision::PassThroughVanilla,
        Err(_) => {
            OdStats::bump(&st.ctrl.stats.errors);
            return SteerDecision::PassThroughVanilla;
        }
    };
    let OdRuntimeState { ctrl, graph, .. } = st;
    let d = ctrl.next_hop_for_pinned(trans_idx, created_tick, current_link_end, graph);
    shared.publish_pins(st, false);
    d
}

fn trip_tick<M: EngineMemory + ?Sized>(
    mem: &M,
    t: &OdLiveTarget,
    veh: u32,
    trans_idx: u32,
) -> Result<Option<u32>, OdLiveError> {
    match live_trip(mem, t, veh, trans_idx)? {
        Some((_, trans)) => {
            rd_u32(mem, trans.wrapping_add(t.layout.trans_created_tick_offset)).map(Some)
        }
        None => Ok(None),
    }
}

/// §34.4 engine-native steering body, run right **after** vanilla
/// `PickNext` returned at one of the four `FillSlot` call sites (vanilla
/// always runs first, so the LCG stream and `uFlag` are vanilla's).
///
/// Substitutes the result only when every check holds:
/// steering active (never shadow), vanilla found a hop (`>= 0`) without a
/// U-turn flag, the `FillSlot` frame cross-checks (`idx` in `1..=11`, frame
/// `pool` = arg `pool`, frame agent = `esi`, agent vtable + agent-map walk
/// from `veh = edi`, `req -> transIdx` match), the agent's trip holds an
/// **active pin** (so tail refills, stuck re-plans and stop-line re-plans
/// all follow the target field), and a legal candidate of `PickNext`'s own
/// list (`pool->vt[0x1c]`, usable engine `g` — finite and below the
/// `FLT_MAX` sentinel, [`crate::hyst_replan::g_usable`] — no U-turn, present
/// in the mirrored road graph) reaches the target. Returns the candidate
/// minimising the live target field; otherwise vanilla (an unreachable
/// target drops the pin). A pinned trip whose vanilla hop is a (pending)
/// U-turn is kept and counted ([`OdSelectDiagSnapshot::pinned_uturn_kept`]).
#[allow(clippy::too_many_lines)]
pub fn after_pick_next<M: EngineMemory + ?Sized, E: crate::hyst_replan::HystEngine + ?Sized>(
    shared: &OdShared,
    tripped: bool,
    mem: &M,
    eng: &mut E,
    call: &PickNextCall,
) -> PickDecision {
    let commuter = shared.armed(tripped).is_some() && shared.pick_steer_active();
    let bus = shared.bus_armed(tripped).is_some();
    if !commuter && !bus {
        return PickDecision::Bypassed;
    }
    let Some(t) = shared.target() else {
        return PickDecision::Bypassed;
    };
    let Some(ht) = shared.steer_target() else {
        return PickDecision::Bypassed;
    };
    if call.vanilla < 0 {
        return PickDecision::Vanilla;
    }
    // O(1) lock-free early-out (the common case): no commuter pin and no
    // city-bus slot anywhere. No memory read, no lock.
    if !(commuter && shared.active_od_pins() > 0) && !(bus && shared.active_bus_slots() > 0) {
        return PickDecision::Vanilla;
    }
    // §35 [I3]: when PickNext takes a U-turn it writes `*uFlag = 0` and
    // returns a key with `(key >> 1) == call.link`. Keep vanilla whenever
    // vanilla took a U-turn OR left `*uFlag != 0` (U-turn still pending, so an
    // override at site 1 cannot drop the pending bit).
    let uturn = (call.vanilla as u32 >> 1) == call.link
        || !matches!(mem.read_pod::<u8>(call.u_flag), Some(0));
    if uturn && (!commuter || shared.active_od_pins() == 0) {
        return PickDecision::Vanilla;
    }
    let Ok(mut g) = shared.state.try_lock() else {
        return if uturn {
            PickDecision::Vanilla
        } else {
            PickDecision::Bypassed
        };
    };
    let Some(st) = g.as_deref_mut() else {
        return PickDecision::Bypassed;
    };
    shared.drain_cancels(st);
    let d = pick_next_locked(shared, st, t, ht, mem, eng, call, commuter, bus, uturn);
    shared.publish_pins(st, bus);
    d
}

/// [`after_pick_next`] with the state lock held.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn pick_next_locked<M: EngineMemory + ?Sized, E: crate::hyst_replan::HystEngine + ?Sized>(
    shared: &OdShared,
    st: &mut OdRuntimeState,
    t: &OdLiveTarget,
    ht: &crate::hyst_replan::HystTarget,
    mem: &M,
    eng: &mut E,
    call: &PickNextCall,
    commuter: bool,
    bus: bool,
    uturn: bool,
) -> PickDecision {
    // Only agents holding a pin pay for the frame / candidate work.
    let bus_slots = bus && !uturn && st.bus.slot_count() > 0;
    let od_pins = commuter && st.ctrl.trip_pins().active_count() > 0;
    if !bus_slots && !od_pins {
        return PickDecision::Vanilla;
    }
    let frame_mismatch = |st: &mut OdRuntimeState| {
        if uturn {
            // Diagnostics only: never count a vanilla U-turn as a mismatch.
            return PickDecision::Vanilla;
        }
        if commuter {
            st.ctrl.stats.record_frame_mismatch();
        } else {
            shared.bus_stats.record_frame_mismatch();
        }
        PickDecision::FrameMismatch
    };
    let engine_error = |st: &mut OdRuntimeState| {
        if commuter {
            OdStats::bump(&st.ctrl.stats.errors);
        } else {
            shared.bus_stats.record_error();
        }
        PickDecision::Error
    };
    let l = &t.layout;
    let h = &ht.layout;
    let rd = |a: u32| rd_u32(mem, a);
    let frame_agent_addr = call.frame.wrapping_add(l.fill_slot_frame_agent_offset);
    let frame = (|| {
        let frame_agent = rd(frame_agent_addr)?;
        let idx = rd(call.frame.wrapping_add(l.fill_slot_frame_idx_offset))?;
        let pool = rd(call.frame.wrapping_add(l.fill_slot_frame_pool_offset))?;
        let req = rd(call.frame.wrapping_add(l.fill_slot_frame_req_offset))?;
        Ok::<_, OdLiveError>((frame_agent, idx, pool, req))
    })();
    let Ok((frame_agent, idx, frame_pool, req)) = frame else {
        return frame_mismatch(st);
    };
    // §35 [I1]/[I2]: ESI is verified `agent` at all 4 FillSlot sites; at sites
    // 1, 2 and 3 FillSlot reuses the dead `[frame+0x44]` agent slot as `uFlag`
    // (`call.u_flag == frame+0x44`), overwriting its low byte with `uFlag`.
    let agent = call.esi;
    let agent_slot_ok = if call.u_flag == frame_agent_addr {
        (frame_agent & !0xff) == (agent & !0xff)
    } else {
        frame_agent == agent
    };
    if !(1..=11).contains(&idx) || frame_pool != call.pool || !agent_slot_ok || agent == 0 {
        return frame_mismatch(st);
    }
    if call.dir > 1 || call.link > 0x3fff {
        return PickDecision::Vanilla;
    }
    let found = (|| {
        let Ok(sim) = live_sim(mem, t, call.veh)? else {
            return Ok(None);
        };
        let trans_idx = agent_trans_idx(mem, l, call.veh, agent)?;
        if req != 0 && rd(req.wrapping_add(h.req_trans_idx_offset))? != trans_idx {
            return Err(OdLiveError::BadAgent(agent));
        }
        let Ok(trans) = resolve_trans_addr(mem, &t.chain, sim, trans_idx)? else {
            return Ok(None);
        };
        let tick = rd(trans.wrapping_add(l.trans_created_tick_offset))?;
        Ok(Some((trans_idx, tick)))
    })();
    let (trans_idx, tick) = match found {
        Ok(Some(x)) => x,
        Ok(None) => return PickDecision::Vanilla,
        Err(OdLiveError::BadAgent(_)) => return frame_mismatch(st),
        Err(_) if uturn => return PickDecision::Vanilla,
        Err(_) => return engine_error(st),
    };
    if uturn {
        // P1-5 measurement: a pinned trip whose hop vanilla turned around.
        if matches!(st.ctrl.trip_pins().get(trans_idx, tick), PinLookup::Hit(_)) {
            OdSelectDiag::bump(&shared.sk_diag.pinned_uturn_kept);
        }
        return PickDecision::Vanilla;
    }
    // Stuck / stop-line re-plan of a medium or long standstill (timer
    // expired, or re-armed after `>= 10 s` stopped): never override,
    // vanilla's own escape picks the hop. The first slot of a re-plan
    // (`idx == 1`) counts one consecutive stuck re-plan of the pinned
    // trip; a `>= 25 s` standstill also drops the pin.
    let stuck = agent_stuck_state(mem, h, agent).replan(idx);
    // PickNext's own legal candidates: no U-turn, usable engine `g` (finite
    // and below the `FLT_MAX` sentinel).
    let link = call.link as i32;
    let legal = |eng: &mut E| -> Result<[i32; 4], ()> {
        match rd(call.pool) {
            Ok(vt) if vt == h.pool_vtable => {}
            _ => return Err(()),
        }
        let mut keys = [-1i32; 4];
        let mut costs = [f32::INFINITY; 4];
        let n = eng.candidates(call.pool, call.link, call.dir, &mut keys, &mut costs);
        if n > 4 {
            return Err(());
        }
        let mut legal = [-1i32; 4];
        for (slot, &k) in legal.iter_mut().zip(keys.iter().take(n as usize)) {
            if k < 0 || k >> 1 == link {
                continue;
            }
            if crate::hyst_replan::g_of(mem, h, call.pool, k)
                .is_ok_and(crate::hyst_replan::g_usable)
            {
                *slot = k;
            }
        }
        Ok(legal)
    };
    if bus_slots
        && let Some(d) = bus_declump::pick_next(
            st,
            &shared.bus_stats,
            l,
            mem,
            call,
            agent,
            trans_idx,
            tick,
            stuck,
            || legal(eng),
        )
    {
        return d;
    }
    if !od_pins {
        return PickDecision::Vanilla;
    }
    // Unpinned trips never pay for the candidate call.
    let PinLookup::Hit(pin) = st.ctrl.trip_pins().get(trans_idx, tick) else {
        return PickDecision::Vanilla;
    };
    // Mid-trip re-target (19:00 shift close `59 -> 1049`, `DoRedirect`):
    // the pin no longer describes this trip; drop it, vanilla.
    if pin.pool_key != POOL_KEY_ANY {
        match live_pool_key(mem, l, call.veh, trans_idx) {
            Ok(pool) if !st.ctrl.check_pin_pool(trans_idx, tick, pool) => {
                return PickDecision::Vanilla;
            }
            Ok(_) => {}
            Err(_) => return engine_error(st),
        }
    }
    if let Some(stuck) = stuck {
        st.ctrl.note_stuck(trans_idx, tick, stuck);
        return PickDecision::Vanilla;
    }
    st.ctrl.note_moving(trans_idx, tick);
    let Ok(mut legal) = legal(eng) else {
        return engine_error(st);
    };
    retain_mapped(st.ctrl.route_cache(), &mut legal);
    let cur = ((call.link << 1) | call.dir) as i32;
    let OdRuntimeState { ctrl, graph, .. } = st;
    match ctrl.steer_pick(trans_idx, tick, cur, &legal, call.vanilla, graph) {
        PickSteer::NotPinned => PickDecision::Vanilla,
        PickSteer::Keep => PickDecision::Kept,
        PickSteer::Override(k) => PickDecision::Override(k),
        PickSteer::Unreachable => PickDecision::Unreachable,
    }
}

/// Drops candidates whose half-edge is not in the mirrored road graph
/// (never steer onto a link the target field cannot price).
#[inline]
fn retain_mapped(route: &TargetRouteCache, legal: &mut [i32; 4]) {
    for k in legal.iter_mut() {
        if *k >= 0 && route.slot_of(*k).is_none() {
            *k = -1;
        }
    }
}

/// Target-field costs of `keys[..n]` from `cur` toward `target_le` into
/// `costs` (`+inf` off-field / past `n`); `Some(committed cost)` if any
/// candidate is reachable. Zero-alloc.
#[allow(clippy::too_many_arguments)]
fn field_costs(
    route: &mut TargetRouteCache,
    graph: &RoadGraph,
    cur: i32,
    keys: &[i32; 4],
    n: u32,
    committed: i32,
    target_le: i32,
    costs: &mut [f32; 4],
) -> Option<f32> {
    let mut any = false;
    for (i, c) in costs.iter_mut().enumerate() {
        *c = match keys.get(i) {
            Some(&k) if (i as u32) < n && k >= 0 => route.target_cost(cur, k, target_le, graph),
            _ => f32::INFINITY,
        };
        any |= c.is_finite();
    }
    any.then(|| {
        if committed >= 0 {
            route.target_cost(cur, committed, target_le, graph)
        } else {
            f32::INFINITY
        }
    })
}

/// [`crate::hyst_replan::PinnedSteer`] adapter over [`OdShared`]: v4.2b
/// `H_i` and the stop-line nudge evaluate a pinned trip — a commuter
/// (while steering is active) or a de-clumped city bus (while bus
/// de-clumping is active) — against its live target field instead of
/// vanilla pool `g`; shadow / unpinned trips keep vanilla `g`. With no pin
/// anywhere it returns without touching the state lock.
#[derive(Debug)]
pub struct OdSteer<'a, M: EngineMemory + ?Sized> {
    /// Shared OD state.
    pub shared: &'a OdShared,
    /// Engine memory.
    pub mem: &'a M,
    /// Kill switch state at hook entry.
    pub tripped: bool,
}

impl<M: EngineMemory + ?Sized> crate::hyst_replan::PinnedSteer for OdSteer<'_, M> {
    fn pinned_costs(
        &mut self,
        veh: u32,
        trans_idx: u32,
        current_link_end: i32,
        keys: &[i32; 4],
        n: u32,
        committed: i32,
        costs: &mut [f32; 4],
    ) -> PinnedCosts {
        let sh = self.shared;
        let commuter = sh.armed(self.tripped).is_some() && sh.pick_steer_active();
        let bus = sh.bus_armed(self.tripped).is_some();
        if !commuter && !bus {
            return PinnedCosts::NotPinned;
        }
        // Lock-free early-out: nothing pinned anywhere (the common case).
        let od_pins = commuter && sh.active_od_pins() > 0;
        let bus_pins = bus && sh.active_bus_pins() > 0;
        if !od_pins && !bus_pins {
            return PinnedCosts::NotPinned;
        }
        let Some(t) = sh.target() else {
            return PinnedCosts::NotPinned;
        };
        let Ok(mut g) = sh.state.try_lock() else {
            // Busy (or poisoned): fail open to v4.2b hysteresis on pool `g`
            // (never silently disable it for every car), counted.
            if let Some(stats) = sh.stats.get() {
                stats.record_steer_busy();
            }
            return PinnedCosts::NotPinned;
        };
        let Some(st) = g.as_deref_mut() else {
            return PinnedCosts::NotPinned;
        };
        let tick = match trip_tick(self.mem, t, veh, trans_idx) {
            Ok(Some(x)) => x,
            Ok(None) => return PinnedCosts::NotPinned,
            Err(_) => {
                if commuter {
                    OdStats::bump(&st.ctrl.stats.errors);
                } else {
                    sh.bus_stats.record_error();
                }
                return PinnedCosts::NotPinned;
            }
        };
        // A pinned city bus is judged on its idle stop's live field, never
        // on vanilla pool `g` (which pulls it back toward the hub).
        if bus_pins && let BusPinLookup::Active(slot, pin) = st.bus.lookup(trans_idx, tick) {
            if current_link_end == pin.target_link_end {
                return PinnedCosts::PinnedNoField;
            }
            let OdRuntimeState {
                ctrl, graph, bus, ..
            } = st;
            let r = field_costs(
                ctrl.route_cache_mut(),
                graph,
                current_link_end,
                keys,
                n,
                committed,
                pin.target_link_end,
                costs,
            );
            return match r {
                Some(c) => PinnedCosts::Steered { committed: c },
                None => {
                    bus.drop_unreachable(slot);
                    sh.bus_stats.record_steer_unreachable();
                    sh.publish_pins(st, true);
                    PinnedCosts::NotPinned
                }
            };
        }
        if !od_pins {
            return PinnedCosts::NotPinned;
        }
        // Mid-trip re-target: a pin whose pool left `rec92 + 0x30` is
        // dropped here (vanilla pool `g` judges the trip).
        if let PinLookup::Hit(pin) = st.ctrl.trip_pins().get(trans_idx, tick)
            && pin.pool_key != POOL_KEY_ANY
        {
            match live_pool_key(self.mem, &t.layout, veh, trans_idx) {
                Ok(pool) if !st.ctrl.check_pin_pool(trans_idx, tick, pool) => {
                    sh.publish_pins(st, false);
                    return PinnedCosts::NotPinned;
                }
                Ok(_) => {}
                Err(_) => {
                    OdStats::bump(&st.ctrl.stats.errors);
                    return PinnedCosts::NotPinned;
                }
            }
        }
        let OdRuntimeState { ctrl, graph, .. } = st;
        let r = ctrl.pinned_costs(
            trans_idx,
            tick,
            current_link_end,
            keys,
            n,
            committed,
            costs,
            graph,
        );
        sh.publish_pins(st, false);
        r
    }
}

/// Live `__thiscall` / `cdecl` glue (32-bit Windows only).
#[cfg(all(target_os = "windows", target_arch = "x86"))]
pub mod live {
    use core::ffi::c_void;

    use super::{
        OdShared, PickNextCall, ReserveDecision, ScanStopCall, SelectKeyCall, SelectKeyUndo,
        after_pick_next, after_select_key, before_scan_stop_with, before_select_key_mut,
    };
    use crate::hooks::{FpEnvGuard, HookGate, HookId, read_fp_env};
    use crate::memory::live::with_tick_memory;
    use crate::runtime::{KILL, REGISTRY};

    /// Process-wide OD persistence state used by the stubs.
    pub static OD_RUNTIME: OdShared = OdShared::new();
    /// Separate hook gate (panic barrier + in-flight count `SdDrain` waits on).
    pub static OD_GATE: HookGate = HookGate::new();

    /// `SelectKey + CurbSpawn` (`0x83c570`, §33.2 `[V]`):
    /// `__thiscall(veh; int transIdx, bool forceCurb)`, `ret 8`, returns `al`
    /// (declared `u32` so the whole `eax` passes through verbatim).
    pub type SelectKeyFn =
        unsafe extern "thiscall" fn(veh: *mut c_void, trans_idx: u32, force_curb: u32) -> u32;

    /// `ScanStop` (`0x724b30`, §33.1 `[V]`): `__thiscall(veh; agent*, entry*,
    /// f32 lo, f32 hi, int dir, bool eitherSide, bool bit3, int* outWp,
    /// f32* outParam)`, `ret 0x24`, returns `al`. The two `f32` and both
    /// `bool` stack slots are forwarded as raw 32-bit words (bit-exact, no
    /// x87 round trip); `eax` passes through verbatim.
    pub type ScanStopFn = unsafe extern "thiscall" fn(
        veh: *mut c_void,
        agent: u32,
        entry: u32,
        lo: u32,
        hi: u32,
        dir: u32,
        either_side: u32,
        bit3: u32,
        out_wp: u32,
        out_param: u32,
    ) -> u32;

    /// `PickNext` (`0x89c110`, §27.3 `[V]`): `cdecl (graph, pool, u8* uFlag,
    /// int link, int dir, A, int allowU, B)`, plain `ret` (caller pops 32
    /// bytes), returns the key or `-1` in `eax`. `A` / `B` are forwarded as
    /// raw words.
    pub type PickNextFn = unsafe extern "C" fn(
        graph: u32,
        pool: u32,
        u_flag: u32,
        link: u32,
        dir: u32,
        a: u32,
        allow_u: u32,
        b: u32,
    ) -> u32;

    /// Replacement target of both `SelectKey` car-spawn call sites
    /// (`0x72a5d8`, `0x72a645`):
    ///
    /// 1. the pin decision behind [`OD_GATE`] and [`FpEnvGuard`]
    ///    ([`before_select_key_mut`]: every call counted, the `rec92 + 0xc`
    ///    promotion written before the pin is committed);
    /// 2. **always** vanilla `SelectKey`, result verbatim (`false` still
    ///    aborts the trip exactly as in vanilla);
    /// 3. [`after_select_key`] (behind the gate): the promotion swapped back
    ///    (game memory unchanged once `SelectKey` returned) and, if vanilla
    ///    returned `al == 0`, the pin this call created cleared.
    ///
    /// # Safety
    /// Only called by the game through a patched call site, with
    /// `SelectKey`'s exact arguments.
    pub unsafe extern "thiscall" fn select_key_stub(
        veh: *mut c_void,
        trans_idx: u32,
        force_curb: u32,
    ) -> u32 {
        let mut undo = SelectKeyUndo::default();
        OD_GATE.dispatch(&KILL, |tripped| {
            let _fp = FpEnvGuard::enter();
            let call = SelectKeyCall {
                veh: veh as usize as u32,
                trans_idx,
                force_curb,
            };
            // Disarmed / tripped calls are counted and bypass cheaply.
            undo = with_tick_memory(|m| {
                let mut mem = m;
                before_select_key_mut(&OD_RUNTIME, tripped, &mut mem, &call).1
            });
        });
        let orig = REGISTRY
            .original(HookId::OdSelectKey0)
            .or_else(|| REGISTRY.original(HookId::OdSelectKey1))
            .or_else(|| OD_RUNTIME.target().map(|t| t.layout.select_key_va));
        let al = match orig {
            // SAFETY: profile-verified original (`SelectKey`, exact
            // `__thiscall(..), ret 8` ABI); valid for the process lifetime.
            Some(f) => unsafe {
                let f = core::mem::transmute::<usize, SelectKeyFn>(f as usize);
                f(veh, trans_idx, force_curb)
            },
            None => 0,
        };
        if undo != SelectKeyUndo::default() {
            OD_GATE.dispatch(&KILL, |_| {
                with_tick_memory(|m| {
                    let mut mem = m;
                    let _ = after_select_key(&OD_RUNTIME, &mut mem, &undo, al);
                });
            });
        }
        al
    }

    /// Replacement target of the four `ScanStop` call sites inside
    /// `ReserveStops` (`0x726dc8`, `0x726e58`, `0x726ede`, `0x726f7e`),
    /// shared by commuter filtering and §36.4 city-bus de-clumping.
    ///
    /// Entered with `ScanStop`'s exact `__thiscall` frame (`ecx` = `veh`,
    /// `[esp]` = return address, `[esp + 4 .. + 0x24]` = the nine stack
    /// arguments, callee pops them: `ret 0x24`). Passes `ecx` and the entry
    /// `esp` (`E_s`, so `ReserveStops`'s `reserve` is `[E_s + 0x74]`,
    /// §36.5 `[R1]`, independent of any compiler frame) to
    /// [`scan_stop_body`]. `eax` / `ecx` / `edx` are caller-saved and dead
    /// after every site (§36.5 `[R2]`); `ebx` / `esi` / `edi` / `ebp` are
    /// preserved by the `cdecl` body; `eax` (`al` tested by the caller) is
    /// the body's result.
    ///
    /// # Safety
    /// Never called from Rust: only its address is written into the game's
    /// code, entered with `ScanStop`'s `__thiscall` frame.
    #[unsafe(naked)]
    pub unsafe extern "C" fn scan_stop_site_stub() {
        core::arch::naked_asm!(
            "mov eax, esp", // frame: [eax] = ret, [eax + 4..] = 9 args
            "push eax",     // arg 2: frame
            "push ecx",     // arg 1: veh
            "call {body}",
            "add esp, 8",
            "ret 0x24",
            body = sym scan_stop_body,
        )
    }

    /// Body of [`scan_stop_site_stub`]. A `reserve == 0` probe passes
    /// through untouched; a pinned trip's non-target waypoint (or a city
    /// bus meeting a clumped stop) is rejected (`al = 0`) without vanilla
    /// running (out-params untouched, exactly like a native reject);
    /// everything else forwards to vanilla `ScanStop`, `eax` verbatim.
    ///
    /// # Safety
    /// Only called by [`scan_stop_site_stub`] with `frame` = the entry
    /// `esp` of a `ScanStop` call made inside `ReserveStops` (nine readable
    /// argument words above it, `ReserveStops`'s arguments at `+0x5c`).
    pub unsafe extern "C" fn scan_stop_body(veh: u32, frame: u32) -> u32 {
        let mut args = [0u32; 9];
        for (i, a) in args.iter_mut().enumerate() {
            // SAFETY: the caller's argument block (nine words above the
            // return address) on this thread's stack.
            *a = unsafe { core::ptr::read_unaligned((frame as usize + 4 + 4 * i) as *const u32) };
        }
        let mut decision = ReserveDecision::PassThroughVanilla;
        OD_GATE.dispatch(&KILL, |tripped| {
            if tripped || !OD_RUNTIME.hooks_wanted() {
                return;
            }
            let Some(t) = OD_RUNTIME.target() else {
                return;
            };
            let ra = frame.wrapping_add(t.layout.reserve_arg_offset);
            // SAFETY: `ReserveStops`'s own argument block on this thread's
            // stack (`[E_s + 0x74]` at all four patched sites, §36.5 [R1]).
            let reserve = unsafe { core::ptr::read_volatile(ra as usize as *const u8) } != 0;
            let _fp = FpEnvGuard::enter();
            let call = ScanStopCall {
                veh,
                agent: args[0],
                entry: args[1],
                reserve,
            };
            decision = with_tick_memory(|mem| {
                before_scan_stop_with(
                    &OD_RUNTIME,
                    Some(&crate::bus_dispatch::live::BUS.stats),
                    tripped,
                    mem,
                    &call,
                )
            });
        });
        if decision == ReserveDecision::RejectOtherStop {
            return 0;
        }
        let orig = REGISTRY
            .original(HookId::OdScanStop0)
            .or_else(|| REGISTRY.original(HookId::OdScanStop1))
            .or_else(|| REGISTRY.original(HookId::OdScanStop2))
            .or_else(|| REGISTRY.original(HookId::OdScanStop3))
            .or_else(|| OD_RUNTIME.target().map(|t| t.layout.scan_stop_va));
        match orig {
            // SAFETY: profile-verified original (`ScanStop`, exact
            // `__thiscall(..), ret 0x24` ABI); valid for the process lifetime.
            Some(f) => unsafe {
                let f = core::mem::transmute::<usize, ScanStopFn>(f as usize);
                f(
                    veh as usize as *mut c_void,
                    args[0],
                    args[1],
                    args[2],
                    args[3],
                    args[4],
                    args[5],
                    args[6],
                    args[7],
                    args[8],
                )
            },
            None => 0,
        }
    }

    /// Replacement target of the four `FillSlot -> PickNext` call sites
    /// (`0x728aef`, `0x728b3b`, `0x728ca1`, `0x728cec`, §34.4). Same
    /// `cdecl` contract as `PickNext` (plain `ret`, caller pops the eight
    /// arguments). Passes `esi` (`FillSlot`'s agent), `edi` (`veh`) and the
    /// entry `esp` (frame) to [`pick_next_body`]; `ebx/esi/edi/ebp` are
    /// preserved by the body (`cdecl` callee-saved), `eax` = the key.
    ///
    /// # Safety
    /// Never called from Rust: only its address is written into the game's
    /// code, entered with `PickNext`'s `cdecl` frame.
    #[unsafe(naked)]
    pub unsafe extern "C" fn pick_next_site_stub() {
        core::arch::naked_asm!(
            "mov eax, esp", // frame: [eax] = ret, [eax + 4..] = 8 args
            "push eax",
            "push edi",
            "push esi",
            "call {body}",
            "add esp, 12",
            "ret",
            body = sym pick_next_body,
        )
    }

    /// Body of [`pick_next_site_stub`]: vanilla `PickNext` first (always,
    /// identical LCG stream), then the §34.4 decision behind [`OD_GATE`]
    /// and [`FpEnvGuard`].
    ///
    /// # Safety
    /// Only called by [`pick_next_site_stub`] with `frame` = the entry `esp`
    /// of a `PickNext` call (eight readable argument words above it).
    pub unsafe extern "C" fn pick_next_body(esi: u32, edi: u32, frame: u32) -> u32 {
        let mut args = [0u32; 8];
        for (i, a) in args.iter_mut().enumerate() {
            // SAFETY: the caller's argument block (eight words above the
            // return address) on this thread's stack.
            *a = unsafe { core::ptr::read_unaligned((frame as usize + 4 + 4 * i) as *const u32) };
        }
        let orig = REGISTRY
            .original(HookId::OdFillSlotPickNext0)
            .or_else(|| REGISTRY.original(HookId::OdFillSlotPickNext1))
            .or_else(|| REGISTRY.original(HookId::OdFillSlotPickNext2))
            .or_else(|| REGISTRY.original(HookId::OdFillSlotPickNext3))
            .or_else(|| OD_RUNTIME.target().map(|t| t.layout.pick_next_va));
        let vanilla = match orig {
            // SAFETY: profile-verified original (`PickNext`, exact `cdecl`
            // eight-argument ABI); valid for the process lifetime.
            Some(f) => unsafe {
                let f = core::mem::transmute::<usize, PickNextFn>(f as usize);
                f(
                    args[0], args[1], args[2], args[3], args[4], args[5], args[6], args[7],
                )
            },
            None => return u32::MAX,
        };
        let mut out = vanilla;
        OD_GATE.dispatch(&KILL, |tripped| {
            if tripped || !OD_RUNTIME.hooks_wanted() {
                return;
            }
            let Some(ht) = OD_RUNTIME.steer_target() else {
                return;
            };
            let game_fp = read_fp_env();
            let _fp = FpEnvGuard::enter();
            let mut eng = crate::hyst_replan::live::LiveEngine::new(ht, game_fp);
            let call = PickNextCall {
                veh: edi,
                esi,
                frame,
                pool: args[1],
                u_flag: args[2],
                link: args[3],
                dir: args[4],
                vanilla: vanilla as i32,
            };
            let d =
                with_tick_memory(|mem| after_pick_next(&OD_RUNTIME, tripped, mem, &mut eng, &call));
            out = d.result(vanilla as i32) as u32;
        });
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::SparseMemory;
    use traffic_solver::graph::{EdgeHandle, EdgeSpec, TopologyEditor};
    use traffic_solver::od_matcher::{
        DistanceCommuteModel, EducationTier, WorkplaceEcon, WorkplaceKind,
    };

    std::thread_local! {
        /// Test-only fault injection: the next `before_select_key_mut` on
        /// this thread panics right after writing its promotion.
        static PANIC_AFTER_SWAP: core::cell::Cell<bool> = const { core::cell::Cell::new(false) };
    }

    /// Panics once if [`PANIC_AFTER_SWAP`] is armed on this thread.
    pub(super) fn maybe_panic_after_swap() {
        if PANIC_AFTER_SWAP.with(|p| p.replace(false)) {
            panic!("injected panic after the rec92 + 0xc promotion");
        }
    }

    const CARGO_OUT_W1: u16 = 10;
    const CARGO_OUT_W2: u16 = 11;
    const CARGO_OUT_W3: u16 = 12;
    const CARGO_RET_W1: u16 = 20;
    const CARGO_RET_W2: u16 = 21;
    const CARGO_RET_W3: u16 = 22;
    const CARGO_FREIGHT: u16 = 99;

    fn test_cargo_map() -> CargoMap {
        CargoMap::new(
            [CARGO_OUT_W1, CARGO_OUT_W2, CARGO_OUT_W3],
            [CARGO_RET_W1, CARGO_RET_W2, CARGO_RET_W3],
        )
    }

    fn small_cfg(mode: OdMode) -> OdPersistConfig {
        OdPersistConfig {
            enabled: true,
            mode,
            max_transactions: 128,
            max_units: 64,
            max_assignments: 256,
            route_cache_slots: 4,
            max_graph_edges: 64,
            cargo_map: test_cargo_map(),
            matcher: OdConfig::default(),
            econ: EconMatchConfig::default(),
            shadow: false,
            max_detour_ratio: DEFAULT_MAX_DETOUR_RATIO,
            max_detour_extra_m: DEFAULT_MAX_DETOUR_EXTRA_M,
        }
    }

    fn bh(slot: u32, generation: u32) -> BuildingHandle {
        BuildingHandle { slot, generation }
    }

    fn mk_res(slot: u32, x: i32, workers: [u32; 3], edu: EducationTier) -> Residence {
        Residence {
            id: bh(slot, 1),
            edge: EdgeHandle::INVALID,
            pos: [x, 0],
            workers,
            education: edu,
            students: 0,
        }
    }

    fn mk_wp(
        slot: u32,
        x: i32,
        jobs: [u32; 3],
        kind: WorkplaceKind,
        requires_educated: bool,
    ) -> Workplace {
        Workplace {
            id: bh(slot, 1),
            edge: EdgeHandle::INVALID,
            pos: [x, 0],
            jobs,
            kind,
            requires_educated,
        }
    }

    /// Builds a 4-node east-west corridor:
    /// `n0(0) -- n1(100) -- n2(200) -- n3(300)`
    /// with bidirectional car roads:
    /// * slot 0: n0->n1, slot 1: n1->n0
    /// * slot 2: n1->n2, slot 3: n2->n1
    /// * slot 4: n2->n3, slot 5: n3->n2
    fn corridor_graph() -> RoadGraph {
        let mut ed = TopologyEditor::new(1);
        let n0 = ed.add_node(0.0, 0.0).unwrap();
        let n1 = ed.add_node(100.0, 0.0).unwrap();
        let n2 = ed.add_node(200.0, 0.0).unwrap();
        let n3 = ed.add_node(300.0, 0.0).unwrap();
        for (a, b) in [(n0, n1), (n1, n2), (n2, n3)] {
            ed.add_edge(EdgeSpec::road(a, b, 100.0, 50)).unwrap();
            ed.add_edge(EdgeSpec::road(b, a, 100.0, 50)).unwrap();
        }
        ed.freeze().unwrap()
    }

    #[test]
    fn end_to_end_merry_go_round_fix_outbound_return_fallback_and_recycling() {
        // House A (unit 1, x=0) is educated; Job C (unit 12, x=100) is CLOSER,
        // but Job B (unit 11, x=300) is a NuclearPlant (`requires_educated = true`),
        // so persistent matching assigns House A's worker to Job B even though
        // Job C sits closer on the corridor!
        // House D (unit 2, x=200) is an unrelated house closer to Job B than House A.
        const HOUSE_A: u32 = 1;
        const HOUSE_D: u32 = 2;
        const JOB_B: u32 = 11;
        const JOB_C: u32 = 12;

        const WP_HOUSE_A: u32 = 101;
        const WP_HOUSE_D: u32 = 102;
        const WP_JOB_B: u32 = 201;
        const WP_JOB_C: u32 = 202;

        // Corridor half-edges (identity slot == half_edge):
        // House A on slot 1 (westbound back home), Job C on slot 2, Job B on slot 4, House D on slot 3.
        const HE_HOUSE_A: i32 = 1;
        const HE_HOUSE_D: i32 = 3;
        const HE_JOB_C: i32 = 2;
        const HE_JOB_B: i32 = 4;

        let graph = corridor_graph();
        let mut ctrl = OdPersistController::new(small_cfg(OdMode::VanillaPlus));
        ctrl.sync_route_graph_identity(&graph);

        let residences = [
            mk_res(HOUSE_A, 0, [4, 0, 0], EducationTier::University),
            mk_res(HOUSE_D, 200, [4, 0, 0], EducationTier::Uneducated),
        ];
        let workplaces = [
            mk_wp(JOB_B, 300, [4, 0, 0], WorkplaceKind::NuclearPlant, true),
            mk_wp(JOB_C, 100, [8, 0, 0], WorkplaceKind::Commercial, false),
        ];
        let endpoints = [
            UnitEndpoint::live(HOUSE_A, 1, WP_HOUSE_A, HE_HOUSE_A),
            UnitEndpoint::live(HOUSE_D, 1, WP_HOUSE_D, HE_HOUSE_D),
            UnitEndpoint::live(JOB_B, 1, WP_JOB_B, HE_JOB_B),
            UnitEndpoint::live(JOB_C, 1, WP_JOB_C, HE_JOB_C),
        ];
        let (out_n, ret_n) = ctrl
            .rebuild_vanilla_plus(&residences, &workplaces, &endpoints)
            .unwrap();
        assert_eq!((out_n, ret_n), (2, 2));

        // 1. Morning outbound spawn at House A -> persistently pinned to Job B (not closer Job C!).
        let job_b_spare = core::cell::Cell::new(4u32);
        let house_a_spare = core::cell::Cell::new(4u32);
        let mut cap = |wp: u32, _he: i32| match wp {
            WP_JOB_B => Some(job_b_spare.get()),
            WP_JOB_C => Some(8),
            WP_HOUSE_A => Some(house_a_spare.get()),
            WP_HOUSE_D => Some(4),
            _ => Some(0),
        };
        let d = ctrl.on_car_spawn(
            &SpawnRequest {
                trans_idx: 7,
                created_tick: 1000,
                source_unit: HOUSE_A,
                cargo_id: CARGO_OUT_W1,
            },
            &mut cap,
        );
        let SpawnDecision::Pinned(pin) = d else {
            panic!("expected morning pin to Job B, got {d:?}");
        };
        assert_eq!(pin.dest_unit, JOB_B);
        assert_eq!(pin.target_wp, WP_JOB_B);
        assert_eq!(pin.target_link_end, HE_JOB_B);
        assert!(!pin.is_return_trip);

        // 2. Steering along the corridor: from slot 0 (n0->n1) -> slot 2 (n1->n2) -> slot 4 (Job B).
        assert_eq!(
            ctrl.next_hop_for_pinned(7, 1000, 0, &graph),
            SteerDecision::Steer {
                next_link_end: 2,
                target_wp: WP_JOB_B,
                target_link_end: HE_JOB_B,
            }
        );
        assert_eq!(
            ctrl.next_hop_for_pinned(7, 1000, 2, &graph),
            SteerDecision::Steer {
                next_link_end: 4,
                target_wp: WP_JOB_B,
                target_link_end: HE_JOB_B,
            }
        );
        assert_eq!(
            ctrl.next_hop_for_pinned(7, 1000, 4, &graph),
            SteerDecision::AtTarget {
                target_wp: WP_JOB_B,
                target_link_end: HE_JOB_B,
            }
        );

        // 3. ReserveStops passes closer Job C (link=1, dir=0 -> link_end=2): REJECTED (-1.0f)!
        let rej = ctrl.on_reserve_stops(
            &ReserveStopsRequest {
                trans_idx: 7,
                created_tick: 1000,
                link: 1,
                dir: 0,
                candidate_wp: Some(WP_JOB_C),
            },
            &mut cap,
        );
        assert_eq!(rej, ReserveDecision::RejectOtherStop);
        assert_eq!(rej.vanilla_return_override(), Some(-1.0));

        // Another waypoint sharing Job B's link-end is also rejected!
        let rej_same_link = ctrl.on_reserve_stops(
            &ReserveStopsRequest {
                trans_idx: 7,
                created_tick: 1000,
                link: 2,
                dir: 0,
                candidate_wp: Some(999),
            },
            &mut cap,
        );
        assert_eq!(rej_same_link, ReserveDecision::RejectOtherStop);

        // ReserveStops at Job B (link=2, dir=0 -> link_end=4, wp=WP_JOB_B): ACCEPTED!
        let acc = ctrl.on_reserve_stops(
            &ReserveStopsRequest {
                trans_idx: 7,
                created_tick: 1000,
                link: 2,
                dir: 0,
                candidate_wp: Some(WP_JOB_B),
            },
            &mut cap,
        );
        assert_eq!(
            acc,
            ReserveDecision::AllowTarget {
                target_wp: WP_JOB_B,
                target_link_end: HE_JOB_B,
            }
        );
        assert_eq!(acc.vanilla_return_override(), None);

        // 4. Evening shift: worker leaves Job B -> pinned back to House A (NOT closer House D!).
        let d_ret = ctrl.on_car_spawn(
            &SpawnRequest {
                trans_idx: 8,
                created_tick: 2000,
                source_unit: JOB_B,
                cargo_id: CARGO_RET_W1,
            },
            &mut cap,
        );
        let SpawnDecision::Pinned(ret_pin) = d_ret else {
            panic!("expected evening return pin to House A, got {d_ret:?}");
        };
        assert_eq!(ret_pin.dest_unit, HOUSE_A);
        assert_eq!(ret_pin.target_wp, WP_HOUSE_A);
        assert_eq!(ret_pin.target_link_end, HE_HOUSE_A);
        assert!(ret_pin.is_return_trip);

        // Evening ReserveStops rejects closer House D (link=1, dir=1 -> link_end=3) and accepts House A (link=0, dir=1 -> link_end=1).
        assert_eq!(
            ctrl.on_reserve_stops(
                &ReserveStopsRequest {
                    trans_idx: 8,
                    created_tick: 2000,
                    link: 1,
                    dir: 1,
                    candidate_wp: Some(WP_HOUSE_D),
                },
                &mut cap,
            ),
            ReserveDecision::RejectOtherStop
        );
        assert_eq!(
            ctrl.on_reserve_stops(
                &ReserveStopsRequest {
                    trans_idx: 8,
                    created_tick: 2000,
                    link: 0,
                    dir: 1,
                    candidate_wp: Some(WP_HOUSE_A),
                },
                &mut cap,
            ),
            ReserveDecision::AllowTarget {
                target_wp: WP_HOUSE_A,
                target_link_end: HE_HOUSE_A,
            }
        );

        // 5. Recycled trans_idx with a NEW created_tick NEVER reads the stale pin!
        // Slot 7 is still stamped with tick 1000, but a new trip reuses slot 7 at tick 3500.
        assert_eq!(
            ctrl.on_reserve_stops(
                &ReserveStopsRequest {
                    trans_idx: 7,
                    created_tick: 3500,
                    link: 1,
                    dir: 0,
                    candidate_wp: Some(WP_JOB_C),
                },
                &mut cap,
            ),
            ReserveDecision::PassThroughVanilla
        );
        // Stale pin was cleared automatically.
        assert_eq!(ctrl.trip_pins().get(7, 1000), PinLookup::Empty);

        // 6. Full-target fail-open (§29.3 risk #1): Job B suddenly has cap - occ == 0!
        job_b_spare.set(0);
        let full = ctrl.on_car_spawn(
            &SpawnRequest {
                trans_idx: 9,
                created_tick: 4000,
                source_unit: HOUSE_A,
                cargo_id: CARGO_OUT_W1,
            },
            &mut cap,
        );
        assert_eq!(
            full,
            SpawnDecision::FullTargetFallback {
                dest_unit: JOB_B,
                target_wp: WP_JOB_B,
            }
        );
        assert_eq!(ctrl.trip_pins().get(9, 4000), PinLookup::Empty);
        // P1-6: a full target is transient (shift peak): this trip only,
        // the binding stays live and nothing is marked dirty.
        assert!(!ctrl.assignments().is_dirty(HOUSE_A));
        assert!(!ctrl.assignments().is_dirty(JOB_B));
        assert!(
            ctrl.assignments()
                .has_live_binding(HOUSE_A, Wealth::W1, TripDirection::Outbound)
        );

        // 7. Job B is bulldozed -> incremental delta re-assigns House A to Job C cleanly,
        // without disturbing House D's existing binding to Job C!
        let delta = OdDelta {
            demolished: vec![bh(JOB_B, 1)],
            ..OdDelta::default()
        };
        let rep = ctrl.apply_delta(&delta, &[]).unwrap();
        assert_eq!(rep.demolished, 1);
        assert!(!ctrl.assignments().is_unit_alive(JOB_B));
        assert_eq!(ctrl.assignments().dirty_count(), 0);

        let re_pinned = ctrl.on_car_spawn(
            &SpawnRequest {
                trans_idx: 10,
                created_tick: 5000,
                source_unit: HOUSE_A,
                cargo_id: CARGO_OUT_W1,
            },
            &mut cap,
        );
        let SpawnDecision::Pinned(new_pin) = re_pinned else {
            panic!(
                "expected House A to re-assign to Job C after Job B demolished, got {re_pinned:?}"
            );
        };
        assert_eq!(new_pin.dest_unit, JOB_C);
        assert_eq!(new_pin.target_wp, WP_JOB_C);

        // Verify telemetry counters & Sc13OdStatus layout.
        let st = ctrl.status(4);
        assert_eq!({ st.size }, 232);
        assert_eq!({ st.version }, 2);
        // v1 prefix for 112-byte callers, full v2 otherwise.
        let mut v1 = [0u8; OD_STATUS_V1_SIZE];
        assert_eq!(st.write_to(&mut v1), Some(112));
        assert_eq!(&v1[..8], &[112, 0, 0, 0, 1, 0, 0, 0]);
        assert_eq!(&v1[24..32], &4u64.to_le_bytes(), "spawns_seen @24");
        let mut v2 = [0u8; 300];
        assert_eq!(st.write_to(&mut v2), Some(232));
        assert_eq!(&v2[..8], &[232, 0, 0, 0, 2, 0, 0, 0]);
        assert_eq!(st.write_to(&mut [0u8; 108]), None);
        assert_eq!({ st.enabled }, 1);
        assert_eq!({ st.mode }, OdMode::VanillaPlus as u32);
        assert_eq!({ st.installed_sites }, 4);
        assert_eq!({ st.spawns_seen }, 4);
        assert_eq!({ st.outbound_pinned }, 2);
        assert_eq!({ st.return_home_pinned }, 1);
        assert_eq!({ st.reserve_matched }, 2);
        assert_eq!({ st.reserve_filtered }, 3);
        assert_eq!({ st.steer_hits }, 3);
        assert_eq!({ st.full_target_fallbacks }, 1);
        assert_eq!({ st.stale_or_unmapped }, 1);
        assert_eq!({ st.oob_trans_idx }, 0);
        assert_eq!({ st.errors }, 0);
        assert_eq!({ st.panics }, 0);
    }

    #[test]
    fn full_overhaul_mode_wires_economics_and_persists_higher_salary_job() {
        const HOUSE: u32 = 1;
        const NEAR_LOW_PAY: u32 = 10;
        const FAR_HIGH_PAY: u32 = 11;

        let residences = [mk_res(HOUSE, 0, [0, 8, 0], EducationTier::University)];
        let workplaces = [
            mk_wp(
                NEAR_LOW_PAY,
                500,
                [0, 8, 0],
                WorkplaceKind::Industrial,
                false,
            ),
            mk_wp(
                FAR_HIGH_PAY,
                4000,
                [0, 8, 0],
                WorkplaceKind::Industrial,
                false,
            ),
        ];
        let endpoints = [
            UnitEndpoint::live(HOUSE, 1, 100, 0),
            UnitEndpoint::live(NEAR_LOW_PAY, 1, 200, 2),
            UnitEndpoint::live(FAR_HIGH_PAY, 1, 201, 4),
        ];
        let pay = [
            WorkplaceEcon::uniform(60.0, 0.0),
            WorkplaceEcon::uniform(220.0, 0.0),
        ];
        let model = DistanceCommuteModel::default();
        let econ_cfg = EconMatchConfig::default();
        let inputs = EconInputs {
            workplace_econ: &pay,
            model: &model,
            cfg: &econ_cfg,
        };

        let mut ctrl = OdPersistController::new(small_cfg(OdMode::FullOverhaul));
        let econ_stats = ctrl
            .rebuild_full_overhaul(&residences, &workplaces, &endpoints, &inputs)
            .unwrap();
        assert_eq!(econ_stats.matched[Wealth::W2.index()], 8);
        assert_eq!({ ctrl.status(0).mode }, OdMode::FullOverhaul as u32);

        let mut cap = |_wp: u32, _he: i32| Some(10u32);
        let d = ctrl.on_car_spawn(
            &SpawnRequest {
                trans_idx: 1,
                created_tick: 100,
                source_unit: HOUSE,
                cargo_id: CARGO_OUT_W2,
            },
            &mut cap,
        );
        let SpawnDecision::Pinned(pin) = d else {
            panic!("expected FullOverhaul pin, got {d:?}");
        };
        assert_eq!(pin.dest_unit, FAR_HIGH_PAY);
        assert_eq!(pin.target_wp, 201);
    }

    #[test]
    fn target_fills_mid_trip_clears_pin_and_fails_open_at_reserve_stops() {
        let mut ctrl = OdPersistController::new(small_cfg(OdMode::VanillaPlus));
        let residences = [mk_res(1, 0, [2, 0, 0], EducationTier::Uneducated)];
        let workplaces = [mk_wp(10, 100, [2, 0, 0], WorkplaceKind::Commercial, false)];
        let endpoints = [
            UnitEndpoint::live(1, 1, 101, 0),
            UnitEndpoint::live(10, 1, 210, 4),
        ];
        ctrl.rebuild_vanilla_plus(&residences, &workplaces, &endpoints)
            .unwrap();

        let mut spare = 1u32;
        let SpawnDecision::Pinned(_) = ctrl.on_car_spawn(
            &SpawnRequest {
                trans_idx: 3,
                created_tick: 50,
                source_unit: 1,
                cargo_id: CARGO_OUT_W1,
            },
            &mut |_wp, _he| Some(spare),
        ) else {
            panic!("expected pin");
        };

        // Target fills up while the car is in transit.
        spare = 0;
        let res = ctrl.on_reserve_stops(
            &ReserveStopsRequest {
                trans_idx: 3,
                created_tick: 50,
                link: 2,
                dir: 0,
                candidate_wp: Some(210),
            },
            &mut |_wp, _he| Some(spare),
        );
        assert_eq!(res, ReserveDecision::TargetFullFallback);
        assert_eq!(res.vanilla_return_override(), None);
        assert_eq!(ctrl.trip_pins().get(3, 50), PinLookup::Empty);
        // P1-6: transiently full, not stale: no dirty mark, the next trip
        // pins the same binding again once a place frees up.
        assert!(!ctrl.assignments().is_dirty(1));
        assert!(!ctrl.assignments().is_dirty(10));
        assert_eq!(ctrl.stats.snapshot().full_target_fallbacks, 1);
        spare = 1;
        assert!(matches!(
            ctrl.on_car_spawn(
                &SpawnRequest {
                    trans_idx: 4,
                    created_tick: 60,
                    source_unit: 1,
                    cargo_id: CARGO_OUT_W1,
                },
                &mut |_wp, _he| Some(spare),
            ),
            SpawnDecision::Pinned(p) if p.dest_unit == 10
        ));
        // A bulldozed target does mark the binding stale and dirty.
        ctrl.mark_unit_bulldozed(10);
        assert_eq!(
            ctrl.on_reserve_stops(
                &ReserveStopsRequest {
                    trans_idx: 4,
                    created_tick: 60,
                    link: 2,
                    dir: 0,
                    candidate_wp: Some(210),
                },
                &mut |_wp, _he| Some(spare),
            ),
            ReserveDecision::TargetFullFallback
        );
        assert!(ctrl.assignments().is_dirty(1));
    }

    #[test]
    fn oob_trans_idx_unmapped_cargo_and_non_car_vehicle_fail_open() {
        let mut ctrl = OdPersistController::new(small_cfg(OdMode::VanillaPlus));
        let residences = [mk_res(1, 0, [2, 0, 0], EducationTier::Uneducated)];
        let workplaces = [mk_wp(10, 100, [2, 0, 0], WorkplaceKind::Commercial, false)];
        let endpoints = [
            UnitEndpoint::live(1, 1, 101, 0),
            UnitEndpoint::live(10, 1, 210, 4),
        ];
        ctrl.rebuild_vanilla_plus(&residences, &workplaces, &endpoints)
            .unwrap();

        let mut cap = |_wp: u32, _he: i32| Some(5u32);
        // OOB trans_idx (>= 128).
        assert_eq!(
            ctrl.on_car_spawn(
                &SpawnRequest {
                    trans_idx: 128,
                    created_tick: 1,
                    source_unit: 1,
                    cargo_id: CARGO_OUT_W1,
                },
                &mut cap,
            ),
            SpawnDecision::OutOfBounds
        );
        assert_eq!(
            ctrl.on_reserve_stops(
                &ReserveStopsRequest {
                    trans_idx: 999,
                    created_tick: 1,
                    link: 0,
                    dir: 0,
                    candidate_wp: None,
                },
                &mut cap,
            ),
            ReserveDecision::PassThroughVanilla
        );
        // Unmapped cargo (freight truck) passes through vanilla.
        assert_eq!(
            ctrl.on_car_spawn(
                &SpawnRequest {
                    trans_idx: 5,
                    created_tick: 1,
                    source_unit: 1,
                    cargo_id: CARGO_FREIGHT,
                },
                &mut cap,
            ),
            SpawnDecision::Unmapped
        );

        // Memory-backed check: drone handler (`0xCAD37BD0`) is bypassed, car (`0x54ABDF8C`) pins.
        const CAR_HANDLER: u32 = 0x54AB_DF8C;
        const DRONE_HANDLER: u32 = 0xCAD3_7BD0;
        const VEH: u32 = 0x1000_0000;
        const TRANS: u32 = 0x1001_0000;
        let layout = OdPersistLayout::EA_10_3_6_0;
        let mut mem = SparseMemory::new();
        mem.map_zeroed(VEH, 0x100);
        mem.map_zeroed(TRANS, 0x100);
        mem.poke(VEH + layout.vehicle_handler_offset, DRONE_HANDLER);
        mem.poke(TRANS + layout.trans_source_unit_offset, 1u32);
        mem.poke(TRANS + layout.trans_created_tick_offset, 777u32);

        assert_eq!(
            ctrl.on_car_spawn_from_mem(
                &mem,
                &layout,
                CAR_HANDLER,
                VEH,
                6,
                TRANS,
                CARGO_OUT_W1,
                &mut cap,
            ),
            SpawnDecision::Bypassed
        );

        mem.poke(VEH + layout.vehicle_handler_offset, CAR_HANDLER);
        let pinned = ctrl.on_car_spawn_from_mem(
            &mem,
            &layout,
            CAR_HANDLER,
            VEH,
            6,
            TRANS,
            CARGO_OUT_W1,
            &mut cap,
        );
        assert!(matches!(pinned, SpawnDecision::Pinned(_)));
        assert_eq!(
            ctrl.on_reserve_stops_from_mem(
                &mem,
                &layout,
                CAR_HANDLER,
                VEH,
                6,
                TRANS,
                2,
                0,
                Some(210),
                &mut cap,
            ),
            ReserveDecision::AllowTarget {
                target_wp: 210,
                target_link_end: 4,
            }
        );

        let snap = ctrl.stats.snapshot();
        assert_eq!(snap.oob_trans_idx, 2);
        assert_eq!(snap.stale_or_unmapped, 1);
        assert_eq!(snap.outbound_pinned, 1);
        assert_eq!(snap.reserve_matched, 1);
        assert_eq!(snap.errors, 0);
    }

    #[test]
    fn route_cache_evicts_lru_and_refreshes_with_live_costs() {
        // Diamond graph:
        // n0 -> n1 (slot 0, cost 10) -> n3 (slot 2, cost 10)
        // n0 -> n2 (slot 1, cost 15) -> n3 (slot 3, cost 15)
        // n3 -> n4 (slot 4, target)
        // Entry edge: n_start -> n0 (slot 5)
        let mut ed = TopologyEditor::new(1);
        let ns = ed.add_node(-100.0, 0.0).unwrap();
        let n0 = ed.add_node(0.0, 0.0).unwrap();
        let n1 = ed.add_node(100.0, 100.0).unwrap();
        let n2 = ed.add_node(100.0, -100.0).unwrap();
        let n3 = ed.add_node(200.0, 0.0).unwrap();
        let n4 = ed.add_node(300.0, 0.0).unwrap();

        let e_top1 = ed.add_edge(EdgeSpec::road(n0, n1, 100.0, 50)).unwrap(); // slot 0
        let e_bot1 = ed.add_edge(EdgeSpec::road(n0, n2, 150.0, 50)).unwrap(); // slot 1
        let e_top2 = ed.add_edge(EdgeSpec::road(n1, n3, 100.0, 50)).unwrap(); // slot 2
        let _e_bot2 = ed.add_edge(EdgeSpec::road(n2, n3, 150.0, 50)).unwrap(); // slot 3
        let e_tgt = ed.add_edge(EdgeSpec::road(n3, n4, 100.0, 50)).unwrap(); // slot 4
        let e_src = ed.add_edge(EdgeSpec::road(ns, n0, 100.0, 50)).unwrap(); // slot 5
        let graph = ed.freeze().unwrap();
        let (src, tgt) = (e_src.slot as i32, e_tgt.slot as i32);

        let mut cache = TargetRouteCache::new(2, 16);
        cache.sync_identity(&graph);

        // Free-flow: top branch (slot 0) is shorter than bottom branch (slot 1).
        assert_eq!(
            cache.next_hop(src, tgt, &graph),
            RouteLookup::NextHop(e_top1.slot as i32)
        );
        assert_eq!(cache.cache_misses(), 1);
        // Second query is a cache hit; target-field costs agree.
        assert_eq!(
            cache.next_hop(src, tgt, &graph),
            RouteLookup::NextHop(e_top1.slot as i32)
        );
        assert_eq!(cache.cache_hits(), 1);
        let top = cache.target_cost(src, e_top1.slot as i32, tgt, &graph);
        let bot = cache.target_cost(src, e_bot1.slot as i32, tgt, &graph);
        assert!(
            top.is_finite() && bot.is_finite() && top < bot,
            "{top} {bot}"
        );
        // Not a successor of `src`: off-field.
        assert!(
            cache
                .target_cost(src, e_top2.slot as i32, tgt, &graph)
                .is_infinite()
        );

        // Congest the top branch (live slot-63 extra) and bump the cost
        // epoch: the cached field refreshes lazily, no invalidation needed.
        cache.set_live_extra(e_top1.slot as i32, 5000.0);
        cache.set_live_extra(e_top2.slot as i32, 5000.0);
        assert_eq!(
            cache.next_hop(src, tgt, &graph),
            RouteLookup::NextHop(e_top1.slot as i32),
            "same epoch: cached field kept"
        );
        cache.bump_cost_epoch();
        assert_eq!(
            cache.next_hop(src, tgt, &graph),
            RouteLookup::NextHop(e_bot1.slot as i32)
        );
        assert_eq!(cache.refreshes(), 1);
        assert_eq!(cache.cost_epoch(), 1);

        // Fill both slots + force an LRU eviction.
        assert_eq!(
            cache.next_hop(src, e_top1.slot as i32, &graph),
            RouteLookup::NextHop(e_top1.slot as i32)
        );
        assert_eq!(cache.evictions(), 0);
        assert_eq!(
            cache.next_hop(src, e_bot1.slot as i32, &graph),
            RouteLookup::NextHop(e_bot1.slot as i32)
        );
        assert_eq!(cache.evictions(), 1);
        // Field into a caller buffer (roster distances): untouched cache.
        let mut field = vec![0.0f32; 16];
        assert!(cache.field_into(&graph, tgt, &mut field, true));
        assert_eq!(field[e_tgt.slot as usize], 0.0);
        assert!(field[e_src.slot as usize].is_finite());
        assert!(!cache.field_into(&graph, 99, &mut field, false), "unmapped");
        // Default sizing: 512 targets.
        assert_eq!(DEFAULT_ROUTE_CACHE_SLOTS, 512);
    }

    #[test]
    fn shared_cargo_ids_disambiguate_by_origin_role_and_roll_over_shifts() {
        let mut cfg = small_cfg(OdMode::VanillaPlus);
        cfg.cargo_map = CargoMap::shared([10, 11, 12]);
        let mut ctrl = OdPersistController::new(cfg);

        // House 1 splits 2 workers to Job 10 and 2 workers to Job 11.
        let residences = [mk_res(1, 0, [4, 0, 0], EducationTier::Uneducated)];
        let workplaces = [
            mk_wp(10, 100, [2, 0, 0], WorkplaceKind::Commercial, false),
            mk_wp(11, 120, [2, 0, 0], WorkplaceKind::Commercial, false),
        ];
        let endpoints = [
            UnitEndpoint::live(1, 1, 101, 0),
            UnitEndpoint::live(10, 1, 210, 2),
            UnitEndpoint::live(11, 1, 211, 4),
        ];
        ctrl.rebuild_vanilla_plus(&residences, &workplaces, &endpoints)
            .unwrap();

        let mut cap = |_wp: u32, _he: i32| Some(10u32);
        let mut targets = Vec::new();
        // Spawn 8 workers (2 full shifts without calling begin_new_shift):
        // weighted round-robin must interleave 10 and 11 evenly (4 each)!
        for i in 0..8u32 {
            let SpawnDecision::Pinned(p) = ctrl.on_car_spawn(
                &SpawnRequest {
                    trans_idx: i,
                    created_tick: 100 + i,
                    source_unit: 1,
                    cargo_id: 10,
                },
                &mut cap,
            ) else {
                panic!("expected outbound pin at {i}");
            };
            assert!(!p.is_return_trip);
            targets.push(p.dest_unit);
        }
        assert_eq!(targets.iter().filter(|&&t| t == 10).count(), 4);
        assert_eq!(targets.iter().filter(|&&t| t == 11).count(), 4);

        // Same cargo_id 10 spawned from Job 10 resolves to ReturnHome -> House 1!
        let SpawnDecision::Pinned(ret) = ctrl.on_car_spawn(
            &SpawnRequest {
                trans_idx: 20,
                created_tick: 500,
                source_unit: 10,
                cargo_id: 10,
            },
            &mut cap,
        ) else {
            panic!("expected return-home pin");
        };
        assert!(ret.is_return_trip);
        assert_eq!(ret.dest_unit, 1);
    }

    // -- Live glue (`SelectKey` / `ScanStop` wrappers, steering) ----------

    mod live_glue {
        use super::*;
        use crate::hyst_replan::PinnedSteer;
        use crate::testkit::od::{
            CAR_IDS, MARKER_IDS, OdWorld, SHOPPER_ID, SIM, TRANS, VEH, WORKER_IDS, target,
        };

        const HOUSE: u32 = 1;
        const JOB_NEAR: u32 = 12;
        const JOB_FAR: u32 = 11;
        const WP_HOUSE: u32 = 101;
        const WP_FAR: u32 = 201;
        const WP_NEAR: u32 = 202;
        const W1: u16 = WORKER_IDS[0];

        /// House on half-edge 1; the persistent job is the *far* one (4,
        /// educated plant), vanilla's nearest sink is the near one (2).
        fn shared() -> OdShared {
            let sh = OdShared::new();
            let cfg = OdPersistConfig {
                cargo_map: CargoMap::default(),
                ..small_cfg(OdMode::VanillaPlus)
            };
            assert!(sh.configure(target(), cfg));
            let populated = sh.try_with_state(|st| {
                st.graph = corridor_graph();
                let OdRuntimeState { ctrl, graph, .. } = st;
                ctrl.sync_route_graph_identity(graph);
                ctrl.rebuild_vanilla_plus(
                    &[mk_res(HOUSE, 0, [4, 0, 0], EducationTier::University)],
                    &[
                        mk_wp(JOB_FAR, 300, [4, 0, 0], WorkplaceKind::NuclearPlant, true),
                        mk_wp(JOB_NEAR, 100, [8, 0, 0], WorkplaceKind::Commercial, false),
                    ],
                    &[
                        UnitEndpoint::live(HOUSE, 1, WP_HOUSE, 1),
                        UnitEndpoint::live(JOB_FAR, 1, WP_FAR, 4),
                        UnitEndpoint::live(JOB_NEAR, 1, WP_NEAR, 2),
                    ],
                )
                .unwrap()
            });
            assert_eq!(populated, Some((1, 1)));
            sh.set_enabled(true);
            // Active mode: the four PickNext hooks are "installed".
            assert!(sh.set_steering(crate::testkit::hyst::target(), true));
            assert!(sh.steering_active());
            sh
        }

        fn live_map() -> CargoMap {
            CargoMap::live(WORKER_IDS, CAR_IDS, MARKER_IDS)
        }

        /// Free places everywhere, one worker trip (7) ready to spawn.
        fn world() -> OdWorld {
            let mut w = OdWorld::new();
            for wp in [WP_HOUSE, WP_FAR, WP_NEAR] {
                w.set_waypoint(wp, 8, 2);
            }
            w.add_trip(7, HOUSE, 1000, &[(SHOPPER_ID, 0), (W1, 1)]);
            w
        }

        fn armed() -> (OdShared, OdWorld) {
            let sh = shared();
            let w = world();
            let map = sh.refresh_cargo_map(&w.mem, VEH).expect("content DB");
            assert_eq!(map, live_map());
            assert_eq!(sh.refresh_cargo_map(&w.mem, VEH), None, "once per city");
            (sh, w)
        }

        const SPAWN7: SelectKeyCall = SelectKeyCall {
            veh: VEH,
            trans_idx: 7,
            force_curb: 0,
        };

        fn scan(idx: u32, wp: u32) -> ScanStopCall {
            ScanStopCall {
                veh: VEH,
                agent: OdWorld::agent(idx),
                entry: OdWorld::entry(wp),
                reserve: true,
            }
        }

        fn errors(sh: &OdShared) -> u64 {
            sh.status(6, 0).map(|s| s.errors).unwrap()
        }

        #[test]
        fn select_key_scan_stop_and_steering_round_trip() {
            let (sh, mut w) = armed();
            let m = &w.mem;
            // SelectKey: pinned to the persistent (far) job.
            let d = before_select_key(&sh, false, m, &SPAWN7);
            let SpawnDecision::Pinned(pin) = d else {
                panic!("expected a pin, got {d:?}");
            };
            assert_eq!(
                (pin.dest_unit, pin.target_wp, pin.target_link_end),
                (JOB_FAR, WP_FAR, 4)
            );
            assert_eq!(pin.stamp, 1000, "stamped with trans + 0xc0");
            // ScanStop on vanilla's nearest sink: al = 0, vanilla skipped.
            let r = before_scan_stop(&sh, false, m, &scan(7, WP_NEAR));
            assert_eq!(r, ReserveDecision::RejectOtherStop);
            // ScanStop on the pinned waypoint: native ScanStop runs.
            assert_eq!(
                before_scan_stop(&sh, false, m, &scan(7, WP_FAR)),
                ReserveDecision::AllowTarget {
                    target_wp: WP_FAR,
                    target_link_end: 4
                }
            );
            // Steering hook point: half-edge 0 -> 2 -> 4.
            assert_eq!(
                pinned_next_hop(&sh, false, m, VEH, 7, 0),
                SteerDecision::Steer {
                    next_link_end: 2,
                    target_wp: WP_FAR,
                    target_link_end: 4
                }
            );
            let steer = |m: &crate::memory::SparseMemory, idx: u32, cur: i32| match pinned_next_hop(
                &sh, false, m, VEH, idx, cur,
            ) {
                SteerDecision::Steer { next_link_end, .. } => Some(next_link_end),
                SteerDecision::AtTarget {
                    target_link_end, ..
                } => Some(target_link_end),
                _ => None,
            };
            assert_eq!(steer(m, 7, 2), Some(4));
            assert_eq!(steer(m, 7, 4), Some(4), "at target");
            // H_i / stop-line nudge hook: target-field costs for a pinned trip.
            let mut costs = [0.0f32; 4];
            let pc = OdSteer {
                shared: &sh,
                mem: m,
                tripped: false,
            }
            .pinned_costs(VEH, 7, 0, &[2, 1, -1, -1], 2, 2, &mut costs);
            let PinnedCosts::Steered { committed } = pc else {
                panic!("pinned trip must be steered, got {pc:?}");
            };
            assert!(committed.is_finite() && committed == costs[0]);
            assert!(costs[1].is_infinite(), "U-turn onto link 0 is off-field");
            // Unpinned worker trip (8): vanilla everywhere.
            w.add_trip(8, HOUSE, 1100, &[(W1, 1)]);
            let m = &w.mem;
            assert_eq!(
                before_scan_stop(&sh, false, m, &scan(8, WP_NEAR)),
                ReserveDecision::PassThroughVanilla
            );
            assert_eq!(steer(m, 8, 0), None);
            // A recycled slot (new creation tick) is never treated as pinned.
            w.add_trip(7, HOUSE, 2000, &[(W1, 1)]);
            assert_eq!(steer(&w.mem, 7, 0), None);
            let s = sh.status(6, 0).unwrap();
            assert_eq!(
                ({ s.size }, { s.version }, { s.enabled }, {
                    s.installed_sites
                }),
                (232, 2, 1, 6)
            );
            assert_eq!(({ s.shadow }, { s.steering_sites }), (0, 4));
            assert_eq!(
                (
                    { s.spawns_seen },
                    { s.outbound_pinned },
                    { s.reserve_filtered },
                    { s.reserve_matched },
                    { s.steer_hits },
                    { s.errors },
                    { s.panics }
                ),
                (1, 1, 1, 1, 4, 0, 0)
            );
            assert_eq!({ s.stale_or_unmapped }, 1, "recycled stamp");
            assert_eq!({ s.active_pins }, 0, "stale pin cleared");
            // Hook-gate panics are folded into the export.
            assert_eq!({ sh.status(6, 2).unwrap().panics }, 2);
        }

        /// §36.5 [R1]: a `reserve == 0` probe (`ReserveStops` slot-88
        /// callers) of a pinned trip's non-target stop is never filtered and
        /// never counted as a reserve decision; the same stop with
        /// `reserve == 1` is.
        #[test]
        fn reserve_zero_probe_passes_through_without_filtering() {
            let (sh, w) = armed();
            let m = &w.mem;
            assert!(matches!(
                before_select_key(&sh, false, m, &SPAWN7),
                SpawnDecision::Pinned(_)
            ));
            let probe = |wp: u32| ScanStopCall {
                reserve: false,
                ..scan(7, wp)
            };
            for wp in [WP_NEAR, WP_FAR, WP_HOUSE] {
                assert_eq!(
                    before_scan_stop(&sh, false, m, &probe(wp)),
                    ReserveDecision::PassThroughVanilla,
                    "probe of wp {wp}"
                );
            }
            // Counted even while tripped (the stub never reaches it then,
            // but the portable entry stays a pure pass-through).
            assert_eq!(
                before_scan_stop(&sh, true, m, &probe(WP_NEAR)),
                ReserveDecision::PassThroughVanilla
            );
            assert_eq!(sh.select_diag().probe_skips, 4);
            let s = sh.status(6, 0).unwrap();
            assert_eq!(
                ({ s.reserve_filtered }, { s.reserve_matched }, { s.errors }),
                (0, 0, 0),
                "probes never reach the controller"
            );
            assert_eq!({ s.active_pins }, 1, "the pin survives the probes");
            // The real reservation of the same stop is filtered.
            assert_eq!(
                before_scan_stop(&sh, false, m, &scan(7, WP_NEAR)),
                ReserveDecision::RejectOtherStop
            );
            assert_eq!({ sh.status(6, 0).unwrap().reserve_filtered }, 1);
            assert_eq!(sh.select_diag().probe_skips, 4);
            // The SelectKey partition is untouched by probes.
            let d = sh.select_diag();
            assert_eq!(d.sk_calls, d.exits_total());
            assert_eq!(d.sk_calls, 1);
        }

        #[test]
        fn wrappers_bypass_when_tripped_disarmed_unmanaged_or_roster_empty() {
            let (sh, mut w) = armed();
            let zero = |sh: &OdShared| {
                let s = sh.status(6, 0).unwrap();
                assert_eq!(
                    ({ s.spawns_seen }, { s.errors }, { s.active_pins }),
                    (0, 0, 0)
                );
            };
            // Kill switch tripped / disarmed: vanilla, nothing counted.
            assert_eq!(
                before_select_key(&sh, true, &w.mem, &SPAWN7),
                SpawnDecision::Bypassed
            );
            assert_eq!(
                pinned_next_hop(&sh, true, &w.mem, VEH, 7, 0),
                SteerDecision::Bypassed
            );
            sh.set_enabled(false);
            assert_eq!(
                before_select_key(&sh, false, &w.mem, &SPAWN7),
                SpawnDecision::Bypassed
            );
            assert_eq!(
                before_scan_stop(&sh, false, &w.mem, &scan(7, WP_NEAR)),
                ReserveDecision::PassThroughVanilla
            );
            zero(&sh);
            sh.set_enabled(true);
            // Shoppers / freight / empty cargo: vanilla, not an error.
            w.add_trip(9, HOUSE, 900, &[(SHOPPER_ID, 3), (W1, 0)]);
            let shop = SelectKeyCall {
                trans_idx: 9,
                ..SPAWN7
            };
            assert_eq!(
                before_select_key(&sh, false, &w.mem, &shop),
                SpawnDecision::Bypassed
            );
            // Not a car trip (trans + 4).
            w.mem.poke(TRANS + 9 * 0xc8 + 4, 0x1234_5678u32);
            assert_eq!(
                before_select_key(&sh, false, &w.mem, &shop),
                SpawnDecision::Bypassed
            );
            zero(&sh);
            // Cargo IDs not resolved yet (new city): unmanaged = vanilla.
            let fresh = shared();
            assert_eq!(
                before_select_key(&fresh, false, &w.mem, &SPAWN7),
                SpawnDecision::Bypassed
            );
            zero(&fresh);
            // Roster not populated yet.
            let empty = OdShared::new();
            assert!(empty.configure(target(), small_cfg(OdMode::VanillaPlus)));
            empty.set_enabled(true);
            assert_eq!(
                before_select_key(&empty, false, &w.mem, &SPAWN7),
                SpawnDecision::Bypassed
            );
            zero(&empty);
            // Not configured at all: cannot arm.
            let bare = OdShared::new();
            bare.set_enabled(true);
            assert!(!bare.is_enabled());
            assert_eq!(
                before_select_key(&bare, false, &w.mem, &SPAWN7),
                SpawnDecision::Bypassed
            );
            // Drone / boat (not cartraffic), redirect guard, free slot.
            let l = target().layout;
            let mut drone = world();
            drone
                .mem
                .poke(VEH + l.vehicle_handler_offset, 0x1111_1111u32);
            assert_eq!(
                before_select_key(&sh, false, &drone.mem, &SPAWN7),
                SpawnDecision::Bypassed
            );
            let mut guarded = world();
            guarded.mem.poke(SIM + SIM_REDIRECT_GUARD_OFFSET, 1u8);
            assert_eq!(
                before_select_key(&sh, false, &guarded.mem, &SPAWN7),
                SpawnDecision::Bypassed
            );
            let mut free = world();
            free.free_slot(7);
            assert_eq!(
                before_select_key(&sh, false, &free.mem, &SPAWN7),
                SpawnDecision::Bypassed
            );
            zero(&sh);
            // Busy controller: vanilla; the export is lock-free and still
            // answers while the sim thread holds the state.
            {
                let _held = sh.state.lock().unwrap();
                assert_eq!(
                    before_select_key(&sh, false, &w.mem, &SPAWN7),
                    SpawnDecision::Bypassed
                );
                let s = sh.status(6, 0).expect("lock-free status");
                assert_eq!(
                    ({ s.size }, { s.enabled }, { s.installed_sites }),
                    (232, 1, 6)
                );
                assert!(sh.select_diag().bypass_busy >= 1);
            }
            // Drain: disarmed, state freed, export still answers.
            sh.clear_state();
            assert!(!sh.is_enabled());
            let s = sh.status(0, 0).unwrap();
            assert_eq!(({ s.size }, { s.enabled }, { s.spawns_seen }), (232, 0, 0));
            assert!(sh.try_with_state(|_| ()).is_none());
        }

        #[test]
        fn wrappers_fail_open_on_bad_memory_and_full_targets() {
            let (sh, w) = armed();
            let l = target().layout;
            // Unmapped vehicle.
            let empty = crate::memory::SparseMemory::new();
            assert_eq!(
                before_select_key(&sh, false, &empty, &SPAWN7),
                SpawnDecision::Error
            );
            assert_eq!(errors(&sh), 1);
            // Foreign vehicle vtable: another vehicle subclass, not an
            // error (P1-7, `NotCars`); null or foreign simulator: errors.
            let mut bad = world();
            bad.mem.poke(VEH, 0xdead_beefu32);
            assert_eq!(
                before_select_key(&sh, false, &bad.mem, &SPAWN7),
                SpawnDecision::Bypassed
            );
            assert_eq!(errors(&sh), 1, "foreign vtable never counts an error");
            let mut bad = world();
            bad.mem.poke(VEH + 0x44, 0u32);
            assert_eq!(
                before_select_key(&sh, false, &bad.mem, &SPAWN7),
                SpawnDecision::Error
            );
            let mut bad = world();
            bad.mem.poke(SIM, 0x0bad_0bad_u32);
            assert_eq!(
                before_select_key(&sh, false, &bad.mem, &SPAWN7),
                SpawnDecision::Error
            );
            // Transaction index past the (growing) generation vector.
            let oob = SelectKeyCall {
                trans_idx: crate::testkit::od::N_TRANS,
                ..SPAWN7
            };
            assert_eq!(
                before_select_key(&sh, false, &w.mem, &oob),
                SpawnDecision::Error
            );
            // Corrupt cargo map header.
            let mut bad = world();
            bad.mem
                .poke(TRANS + 7 * 0xc8 + l.trans_cargo_map_offset + 4, 5u32);
            assert_eq!(
                before_select_key(&sh, false, &bad.mem, &SPAWN7),
                SpawnDecision::Error
            );
            assert_eq!(errors(&sh), 5);
            // Unreadable occupancy map: fail open (controller counts it).
            let mut bad = world();
            bad.mem.poke(
                VEH + l.vehicle_occupancy_offset + l.occupancy_buckets_offset,
                0u32,
            );
            assert_eq!(
                before_select_key(&sh, false, &bad.mem, &SPAWN7),
                SpawnDecision::Error
            );
            // Full target (reserved == cap) or no occupancy node: vanilla
            // picks a stop and the binding goes stale.
            let mut full = world();
            full.set_waypoint(WP_FAR, 8, 8);
            assert_eq!(
                before_select_key(&sh, false, &full.mem, &SPAWN7),
                SpawnDecision::FullTargetFallback {
                    dest_unit: JOB_FAR,
                    target_wp: WP_FAR
                }
            );
            let mut cap = LiveWaypointCapacity {
                mem: &w.mem,
                layout: &l,
                veh: VEH,
                sim: SIM,
            };
            assert_eq!(cap.spare_capacity(WP_FAR, 4), Some(6));
            assert_eq!(cap.spare_capacity(77, 0), Some(0), "no occupancy node");
            // Pin trip 7 again (fresh shift), then ScanStop with bad agents.
            sh.try_with_state(|st| {
                st.ctrl.begin_new_shift();
                st.ctrl.rematch().unwrap();
            })
            .unwrap();
            assert!(matches!(
                before_select_key(&sh, false, &w.mem, &SPAWN7),
                SpawnDecision::Pinned(_)
            ));
            let before = errors(&sh);
            let foreign_agent = ScanStopCall {
                agent: crate::testkit::od::AGENT_NODES + 0x7000,
                ..scan(7, WP_NEAR)
            };
            assert_eq!(
                before_scan_stop(&sh, false, &w.mem, &foreign_agent),
                ReserveDecision::PassThroughVanilla
            );
            // An agent-shaped object that is not in the map.
            let mut orphan = world();
            let a = OdWorld::agent(40);
            orphan.mem.poke(a, l.agent_vtable);
            orphan.mem.poke(a - 4, 7u32);
            let orphan_call = ScanStopCall {
                agent: a,
                ..scan(7, WP_NEAR)
            };
            assert_eq!(
                before_scan_stop(&sh, false, &orphan.mem, &orphan_call),
                ReserveDecision::PassThroughVanilla
            );
            assert_eq!(errors(&sh), before + 2);
            assert_eq!(agent_trans_idx(&w.mem, &l, VEH, OdWorld::agent(7)), Ok(7));
            // Target filled up before arrival: pin cleared, vanilla runs.
            let mut filled = world();
            filled.set_waypoint(WP_FAR, 8, 8);
            assert_eq!(
                before_scan_stop(&sh, false, &filled.mem, &scan(7, WP_FAR)),
                ReserveDecision::TargetFullFallback
            );
            assert_eq!(
                before_scan_stop(&sh, false, &w.mem, &scan(7, WP_NEAR)),
                ReserveDecision::PassThroughVanilla,
                "no pin left: never al = 0"
            );
        }

        #[test]
        fn reject_budget_counts_distinct_links_not_entries() {
            let (sh, mut w) = armed();
            assert!(matches!(
                before_select_key(&sh, false, &w.mem, &SPAWN7),
                SpawnDecision::Pinned(_)
            ));
            // A stationary car re-scanning ONE link: at most
            // MAX_PIN_TOTAL_REJECTS entries are rejected, then the pin drops.
            w.set_path0(7, 0);
            for i in 0..MAX_PIN_TOTAL_REJECTS {
                assert_eq!(
                    before_scan_stop(&sh, false, &w.mem, &scan(7, WP_NEAR)),
                    ReserveDecision::RejectOtherStop,
                    "entry {i}"
                );
            }
            assert_eq!(
                before_scan_stop(&sh, false, &w.mem, &scan(7, WP_NEAR)),
                ReserveDecision::PassThroughVanilla,
                "total reject cap"
            );
            // Re-pinned (a fresh spawn of the same trip): a fresh budget.
            assert!(matches!(
                before_select_key(&sh, false, &w.mem, &SPAWN7),
                SpawnDecision::Pinned(_)
            ));
            // Distinct links: the budget is MAX_PIN_REJECT_LINKS links.
            for link in 1..=MAX_PIN_REJECT_LINKS {
                w.set_path0(7, (link * 2) as i16);
                assert_eq!(
                    before_scan_stop(&sh, false, &w.mem, &scan(7, WP_NEAR)),
                    ReserveDecision::RejectOtherStop,
                    "link {link}"
                );
            }
            // One more link: the pin is dropped and vanilla takes over.
            w.set_path0(7, ((MAX_PIN_REJECT_LINKS + 1) * 2) as i16);
            assert_eq!(
                before_scan_stop(&sh, false, &w.mem, &scan(7, WP_NEAR)),
                ReserveDecision::PassThroughVanilla
            );
            let s = sh.status(6, 0).unwrap();
            assert_eq!(
                ({ s.active_pins }, { s.stale_or_unmapped }, {
                    s.reject_budget_drops
                }),
                (0, 2, 2)
            );
            assert_eq!(
                before_scan_stop(&sh, false, &w.mem, &scan(7, WP_FAR)),
                ReserveDecision::PassThroughVanilla
            );
        }

        #[test]
        fn full_or_dead_target_passes_through_before_any_reject() {
            let (sh, mut w) = armed();
            assert!(matches!(
                before_select_key(&sh, false, &w.mem, &SPAWN7),
                SpawnDecision::Pinned(_)
            ));
            // The target fills up while the car scans a NON-target entry:
            // the pin clears and vanilla takes this very entry (no al = 0).
            w.set_waypoint(WP_FAR, 8, 8);
            assert_eq!(
                before_scan_stop(&sh, false, &w.mem, &scan(7, WP_NEAR)),
                ReserveDecision::TargetFullFallback
            );
            assert_eq!(sh.status(6, 0).map(|s| s.active_pins), Some(0));
            // Bulldozed target: same.
            let (sh, w) = armed();
            assert!(matches!(
                before_select_key(&sh, false, &w.mem, &SPAWN7),
                SpawnDecision::Pinned(_)
            ));
            sh.try_with_state(|st| st.ctrl.mark_unit_bulldozed(JOB_FAR))
                .unwrap();
            assert_eq!(
                before_scan_stop(&sh, false, &w.mem, &scan(7, WP_NEAR)),
                ReserveDecision::TargetFullFallback
            );
        }

        #[test]
        fn scan_stop_never_filters_without_steering_or_in_shadow_mode() {
            // Pins exist, but steering hooks are not live: never al = 0.
            let (sh, w) = armed();
            assert!(matches!(
                before_select_key(&sh, false, &w.mem, &SPAWN7),
                SpawnDecision::Pinned(_)
            ));
            sh.disarm_steering();
            assert!(!sh.steering_active());
            assert_eq!(
                before_scan_stop(&sh, false, &w.mem, &scan(7, WP_NEAR)),
                ReserveDecision::PassThroughVanilla
            );
            let mut costs = [0.0f32; 4];
            assert_eq!(
                OdSteer {
                    shared: &sh,
                    mem: &w.mem,
                    tripped: false,
                }
                .pinned_costs(VEH, 7, 0, &[2, -1, -1, -1], 1, 2, &mut costs),
                PinnedCosts::NotPinned,
                "H_i / nudge keep vanilla g without steering"
            );
            // Shadow mode: pins + detour telemetry, zero behaviour change.
            let (sh, w) = armed();
            sh.set_shadow(true);
            assert!(sh.is_shadow() && !sh.steering_active());
            assert!(
                !sh.set_steering(crate::testkit::hyst::target(), true) || !sh.steering_active(),
                "steering can never arm in shadow mode"
            );
            let d = before_select_key(&sh, false, &w.mem, &SPAWN7);
            assert!(matches!(d, SpawnDecision::Pinned(_)), "{d:?}");
            assert_eq!(
                before_scan_stop(&sh, false, &w.mem, &scan(7, WP_NEAR)),
                ReserveDecision::PassThroughVanilla
            );
            assert_eq!(
                pinned_next_hop(&sh, false, &w.mem, VEH, 7, 0),
                SteerDecision::PassThroughVanilla
            );
            let s = sh.status(2, 0).unwrap();
            assert_eq!(
                (
                    { s.shadow },
                    { s.steering_sites },
                    { s.shadow_pinned },
                    { s.shadow_detour_count },
                    { s.reserve_filtered }
                ),
                (1, 0, 1, 1, 0)
            );
        }

        #[test]
        fn whole_cargo_classification_separates_return_home_from_workplace_workers() {
            let m = live_map();
            assert!(m.return_cargo_known());
            let trip = |items: &[u16]| {
                let mut c = TripCargo::default();
                for &r in items {
                    m.observe(r, &mut c);
                }
                c
            };
            let out = trip(&[CAR_IDS[0], 4364, WORKER_IDS[0]]);
            // Outbound: simworkerw from a residence.
            assert_eq!(
                m.classify_trip(&out, true, false),
                Some(CargoClass {
                    direction: TripDirection::Outbound,
                    wealth: Wealth::W1
                })
            );
            // `simworkerw1` trips that LEAVE workplaces: not decided by the
            // cargo. §36.7: provisionally homebound (the pools confirm it),
            // only from a pure workplace and with matching tiers.
            assert_eq!(m.classify_trip(&out, false, true), None);
            let home = Some(CargoClass {
                direction: TripDirection::ReturnHome,
                wealth: Wealth::W1,
            });
            assert_eq!(m.classify_keyed_return(&out, false, true), home);
            assert_eq!(m.classify_keyed_return(&out, true, false), None);
            assert_eq!(m.classify_keyed_return(&out, true, true), None);
            assert_eq!(m.classify_keyed_return(&out, false, false), None);
            let mixed_tiers = trip(&[CAR_IDS[1], WORKER_IDS[0]]);
            assert_eq!(m.classify_keyed_return(&mixed_tiers, false, true), None);
            let on_foot = trip(&[WORKER_IDS[0]]);
            assert_eq!(m.classify_keyed_return(&on_foot, false, true), None);
            // Return home: carw2 + 2116 + 5516, no simworkerw, from a workplace.
            let ret = trip(&[CAR_IDS[1], MARKER_IDS[0], 4364, MARKER_IDS[1]]);
            assert_eq!(
                m.classify_trip(&ret, false, true),
                Some(CargoClass {
                    direction: TripDirection::ReturnHome,
                    wealth: Wealth::W2
                })
            );
            assert_eq!(
                m.classify_trip(&ret, true, false),
                None,
                "not from a residence"
            );
            // One marker only, or a shopper: vanilla.
            let half = trip(&[CAR_IDS[0], MARKER_IDS[1]]);
            assert_eq!(m.classify_trip(&half, false, true), None);
            let shop = trip(&[CAR_IDS[0], 4364, SHOPPER_ID]);
            assert_eq!(m.classify_trip(&shop, true, true), None);
            // Neither is a worker: never provisionally homebound either.
            for c in [&ret, &half, &shop] {
                assert_eq!(m.classify_keyed_return(c, false, true), None);
            }
            // Without the return IDs: legacy single-ID classification.
            let legacy = CargoMap::shared(WORKER_IDS);
            assert_eq!(legacy.classify_keyed_return(&out, false, true), None);
            let mut c = TripCargo::default();
            legacy.observe(WORKER_IDS[2], &mut c);
            assert_eq!(
                legacy.classify_trip(&c, true, false).map(|x| x.wealth),
                Some(Wealth::W3)
            );
        }

        #[test]
        fn trans_chain_and_cargo_ids_match_the_verified_layouts() {
            let c = OdTransChain::from_bus(&crate::bus_dispatch::BusLayout::EA_10_3_6_0);
            assert_eq!(
                (
                    c.vehicle_sim_offset,
                    c.sim_vtable,
                    c.sim_guard_offset,
                    c.sim_trans_gen_vec_offset,
                    c.sim_trans_base_offset,
                    c.trans_stride,
                    c.sim_content_offset,
                    c.content_vtable
                ),
                (
                    0x44,
                    0x00d2_0888,
                    0x406,
                    0x165c,
                    0x166c,
                    0xc8,
                    0x10,
                    0x00d2_0ca0
                )
            );
            let w = world();
            assert_eq!(
                resolve_trans_addr(&w.mem, &c, SIM, 3),
                Ok(Ok(TRANS + 3 * 0xc8))
            );
            assert_eq!(
                resolve_trans_addr(&w.mem, &c, SIM, crate::testkit::od::N_TRANS),
                Err(OdLiveError::BadTransIdx(crate::testkit::od::N_TRANS))
            );
            let t = target();
            assert_eq!(resolve_worker_cargo_map(&w.mem, &t, SIM), Some(live_map()));
            let ids = resolve_od_resources(&w.mem, &t, SIM).unwrap();
            assert!(ids.roster_ready());
            assert_eq!(ids.resident_workers, crate::testkit::od::RESIDENT_IDS);
            assert_eq!(ids.jobs, crate::testkit::od::JOBS_IDS);
            assert_eq!(ids.workers_needed, crate::testkit::od::NEEDED_IDS);
            // §34.3 FNV-1 cracks: carw1..3 = 0x0ab4dfe1..e3.
            assert_eq!(
                CAR_TIER_NAMES.map(crate::bus_dispatch::fnv1_lower),
                [0x0ab4_dfe1, 0x0ab4_dfe2, 0x0ab4_dfe3]
            );
            let workers = CargoMap::shared(WORKER_IDS);
            assert_eq!(
                read_trip_worker_cargo(&w.mem, &t, TRANS + 7 * 0xc8, &workers),
                Ok(Some(W1))
            );
            assert!(workers.contains(W1) && !workers.contains(SHOPPER_ID));
            assert!(!CargoMap::default().contains(CARGO_ID_UNSET));
            // §33.3 names are the FNV-1 of the lower-cased string.
            assert_eq!(
                crate::bus_dispatch::fnv1_lower(b"simworkerw1"),
                crate::bus_dispatch::fnv1_lower(b"SimWorkerW1")
            );
            assert_eq!(OdMode::parse("full_overhaul"), Some(OdMode::FullOverhaul));
            assert_eq!(OdMode::parse(" vanilla_plus"), Some(OdMode::VanillaPlus));
            assert_eq!(OdMode::parse("vanilla"), None);
            assert_eq!(OdMode::FullOverhaul.name(), "full_overhaul");
        }

        #[test]
        fn mirror_sync_is_a_no_op_until_the_mirror_is_synced() {
            let sh = shared();
            let mirror = RoadMirror::new(crate::mirror::MirrorConfig::default(), 1);
            assert!(!mirror.is_synced());
            assert!(sh.sync_with_mirror(&mirror));
            let kept = sh
                .try_with_state(|st| st.ctrl.assignments().outbound_len())
                .unwrap();
            assert_eq!(kept, 1, "roster kept (no city change observed)");
        }

        /// Ring n0 -> n1 -> n2 -> n3 -> n0 (both directions, links 0..3) plus
        /// a diagonal n0 <-> n2 (link 4). Identity half-edges: link `k` =
        /// slots `2k` (forward) / `2k + 1` (reverse).
        fn ring_graph() -> RoadGraph {
            let mut ed = TopologyEditor::new(1);
            let n: Vec<_> = [(0.0, 0.0), (100.0, 0.0), (100.0, 100.0), (0.0, 100.0)]
                .iter()
                .map(|&(x, y)| ed.add_node(x, y).unwrap())
                .collect();
            for (a, b) in [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)] {
                ed.add_edge(EdgeSpec::road(n[a], n[b], 100.0, 50)).unwrap();
                ed.add_edge(EdgeSpec::road(n[b], n[a], 100.0, 50)).unwrap();
            }
            ed.freeze().unwrap()
        }

        const K_HOME: u32 = 3;
        const K_JOB: u32 = 5;
        const K_SHOP: u32 = 6;
        const NEAR: u32 = 12;
        const FAR: u32 = 11;

        /// Live §34 city on the ring: house 1 (4 W1 workers, wp 101 on he 0,
        /// home pool 3), near job 12 (2 W1 jobs, wp 202 on he 2 in the job
        /// pool 5 + shop wp 203 on he 3 in pool 6), far job 11 (8 W1 jobs,
        /// wp 201 on he 4).
        fn live_city() -> (OdShared, OdWorld) {
            use crate::testkit::od::{JOBS_IDS, NEEDED_IDS, RESIDENT_IDS};
            let sh = OdShared::new();
            assert!(sh.configure(target(), small_cfg(OdMode::VanillaPlus)));
            sh.try_with_state(|st| {
                st.graph = ring_graph();
                let OdRuntimeState { ctrl, graph, .. } = st;
                ctrl.sync_route_graph_identity(graph);
            })
            .unwrap();
            sh.set_enabled(true);
            assert!(sh.set_steering(crate::testkit::hyst::target(), true));
            let mut w = OdWorld::new();
            w.add_pool(K_HOME, 0, 10);
            w.add_pool(K_JOB, 1, 10);
            w.add_pool(K_SHOP, 2, 10);
            w.add_stop(K_HOME, 0, 0, 0, WP_HOUSE, HOUSE);
            w.add_stop(K_JOB, 1, 1, 0, WP_NEAR, NEAR);
            w.add_stop(K_JOB, 1, 2, 0, WP_FAR, FAR);
            w.add_stop(K_SHOP, 2, 1, 1, 203, NEAR);
            w.add_unit(HOUSE, &[(RESIDENT_IDS[0], 4, 4)], &[999, WP_HOUSE]);
            w.add_unit(
                NEAR,
                &[(JOBS_IDS[0], 2, 2), (NEEDED_IDS[0], 1, 100)],
                &[WP_NEAR, 203],
            );
            w.add_unit(
                FAR,
                &[(JOBS_IDS[0], 8, 8), (NEEDED_IDS[0], 3, 100)],
                &[WP_FAR],
            );
            // Both roles (ambiguous) and a declared-nothing unit: skipped.
            w.add_unit(
                5,
                &[
                    (RESIDENT_IDS[1], 2, 2),
                    (JOBS_IDS[1], 2, 2),
                    (NEEDED_IDS[1], 1, 1),
                ],
                &[WP_HOUSE],
            );
            w.add_unit(6, &[(SHOPPER_ID, 1, 1)], &[]);
            for wp in [WP_HOUSE, WP_NEAR, WP_FAR, 203] {
                w.set_waypoint(wp, 8, 1);
            }
            assert!(sh.refresh_cargo_map(&w.mem, VEH).is_some());
            (sh, w)
        }

        #[test]
        fn live_roster_builds_from_units_pools_and_network_distances() {
            let (sh, w) = live_city();
            let r = sh
                .maintain_roster(&w.mem, VEH)
                .expect("first build runs")
                .expect("builds");
            assert_eq!(
                (r.residences, r.workplaces, r.wp_mapped),
                (1, 2, 4),
                "{r:?}"
            );
            // Absolute capacities: 2 workers fill the near job, 2 go to the
            // far one (within the detour cap); both get a return binding.
            assert_eq!((r.outbound, r.returns, r.matched_workers), (2, 2, 4));
            assert_eq!(r.unmatched_workers, 0);
            assert!(
                sh.maintain_roster(&w.mem, VEH).is_none(),
                "built: waits for dirty units"
            );
            let (out, ret, ep) = sh
                .try_with_state(|st| {
                    let a = st.ctrl.assignments();
                    (
                        a.outbound_for(HOUSE).to_vec(),
                        a.return_for(NEAR).to_vec(),
                        a.unit(NEAR).unwrap(),
                    )
                })
                .unwrap();
            assert_eq!(out.len(), 2);
            let near = out.iter().find(|b| b.dest_unit == NEAR).unwrap();
            let far = out.iter().find(|b| b.dest_unit == FAR).unwrap();
            assert_eq!(
                (
                    near.target_wp,
                    near.target_link_end,
                    near.pool_key,
                    near.quota
                ),
                (WP_NEAR, 2, K_JOB, 2)
            );
            assert_eq!(
                (far.target_wp, far.target_link_end, far.quota),
                (WP_FAR, 4, 2)
            );
            assert_eq!(near.detour_m, 0);
            assert!(far.detour_m > 0, "far job is a measured detour");
            assert_eq!(ret.len(), 1);
            assert_eq!(
                (ret[0].dest_unit, ret[0].target_wp, ret[0].pool_key),
                (HOUSE, WP_HOUSE, K_HOME)
            );
            assert_eq!(ep.waypoint_in_pool(K_SHOP), Some((203, 3)));
            assert_eq!(ep.waypoint_in_pool(99), None);
            let s = sh.status(2, 0).unwrap();
            assert_eq!(
                (
                    { s.roster_residences },
                    { s.roster_workplaces },
                    { s.roster_outbound },
                    { s.roster_return },
                    { s.roster_wp_mapped },
                    { s.roster_builds }
                ),
                (1, 2, 2, 2, 4, 1)
            );
        }

        #[test]
        fn live_pins_only_targets_in_the_predicted_active_pool() {
            let (sh, mut w) = live_city();
            assert!(matches!(sh.maintain_roster(&w.mem, VEH), Some(Ok(_))));
            let l = target().layout;
            // SelectKey prediction: first candidate key whose pool has free
            // capacity (key 9 has no pool, key 6's pool is full).
            w.mem
                .poke(crate::testkit::od::OdWorld::pool_addr(2) + 0x30, 0i32);
            w.set_rec_keys(7, &[9, K_SHOP, K_JOB], 1);
            assert_eq!(predict_pool_key(&w.mem, &l, VEH, 7), Ok(K_JOB));
            w.set_rec_keys(8, &[9], 4);
            assert_eq!(predict_pool_key(&w.mem, &l, VEH, 8), Ok(4), "kept old key");
            assert_eq!(
                pool_by_key(&w.mem, &l, VEH, crate::testkit::od::N_KEYS),
                Ok(None),
                "past the key map"
            );
            // Outbound commute in the job pool: pinned to a job waypoint.
            w.add_trip(7, HOUSE, 1000, &[(CAR_IDS[0], 1), (W1, 1)]);
            let d = before_select_key(&sh, false, &w.mem, &SPAWN7);
            let SpawnDecision::Pinned(pin) = d else {
                panic!("expected pin, got {d:?}");
            };
            assert!(matches!(
                (pin.dest_unit, pin.target_wp),
                (NEAR, WP_NEAR) | (FAR, WP_FAR)
            ));
            // Same trip but offered no job pool at all (§36.4 `2677`
            // trips): not a job commute, vanilla and uncounted.
            w.add_trip(8, HOUSE, 1001, &[(CAR_IDS[0], 1), (W1, 1)]);
            let spawn8 = SelectKeyCall {
                trans_idx: 8,
                ..SPAWN7
            };
            assert_eq!(
                before_select_key(&sh, false, &w.mem, &spawn8),
                SpawnDecision::Bypassed
            );
            // Offered the job pool, but it is full: nothing to pin in any
            // open target pool (vanilla takes the home pool).
            let job_pool = crate::testkit::od::OdWorld::pool_addr(1) + 0x30;
            w.mem.poke(job_pool, 0i32);
            w.set_rec_keys(12, &[K_JOB, K_HOME], 1);
            w.add_trip(12, HOUSE, 1005, &[(CAR_IDS[0], 1), (W1, 1)]);
            let spawn12 = SelectKeyCall {
                trans_idx: 12,
                ..SPAWN7
            };
            assert_eq!(
                before_select_key(&sh, false, &w.mem, &spawn12),
                SpawnDecision::PoolMismatch
            );
            w.mem.poke(job_pool, 10i32);
            // Pool 6 (shops): only the near job has a waypoint there.
            w.mem
                .poke(crate::testkit::od::OdWorld::pool_addr(2) + 0x30, 5i32);
            w.set_rec_keys(9, &[K_SHOP], 1);
            w.add_trip(9, HOUSE, 1002, &[(CAR_IDS[0], 1), (W1, 1)]);
            let spawn9 = SelectKeyCall {
                trans_idx: 9,
                ..SPAWN7
            };
            let d = before_select_key(&sh, false, &w.mem, &spawn9);
            assert!(
                matches!(d, SpawnDecision::Pinned(p) if (p.dest_unit, p.target_wp, p.target_link_end) == (NEAR, 203, 3)),
                "{d:?}"
            );
            // Return home: carw1 + 2116 + 5516 from the near job, home pool.
            w.set_rec_keys(10, &[K_HOME], 1);
            w.add_trip(
                10,
                NEAR,
                1003,
                &[(CAR_IDS[0], 1), (MARKER_IDS[0], 1), (MARKER_IDS[1], 1)],
            );
            let spawn10 = SelectKeyCall {
                trans_idx: 10,
                ..SPAWN7
            };
            let d = before_select_key(&sh, false, &w.mem, &spawn10);
            assert!(
                matches!(d, SpawnDecision::Pinned(p) if p.is_return_trip && (p.dest_unit, p.target_wp) == (HOUSE, WP_HOUSE)),
                "{d:?}"
            );
            // §36.7: the live evening commute has no marker. A worker
            // leaving a workplace (simworkerw1 + carw1) who is offered only
            // the home pool goes home: pinned like the marker trip.
            w.set_rec_keys(11, &[K_HOME], 1);
            w.add_trip(11, NEAR, 1004, &[(CAR_IDS[0], 1), (W1, 1)]);
            let spawn11 = SelectKeyCall {
                trans_idx: 11,
                ..SPAWN7
            };
            let d = before_select_key(&sh, false, &w.mem, &spawn11);
            assert!(
                matches!(d, SpawnDecision::Pinned(p) if p.is_return_trip && (p.dest_unit, p.target_wp) == (HOUSE, WP_HOUSE)),
                "{d:?}"
            );
            // The same cargo offered a job pool is a job -> job trip: vanilla.
            w.set_rec_keys(13, &[K_JOB, K_HOME], 1);
            w.add_trip(13, NEAR, 1006, &[(CAR_IDS[0], 1), (W1, 1)]);
            let spawn13 = SelectKeyCall {
                trans_idx: 13,
                ..SPAWN7
            };
            assert_eq!(
                before_select_key(&sh, false, &w.mem, &spawn13),
                SpawnDecision::Bypassed
            );
            let s = sh.status(10, 0).unwrap();
            assert_eq!(
                (
                    { s.outbound_pinned },
                    { s.return_home_pinned },
                    { s.pool_mismatch },
                    { s.errors }
                ),
                (2, 2, 1, 0)
            );
        }

        /// A `HystEngine` that only lists fixed candidates.
        struct Cands([i32; 4], u32);
        impl crate::hyst_replan::HystEngine for Cands {
            fn get_pool(&mut self, _veh: u32, _key: u32) -> u32 {
                0
            }
            fn candidates(
                &mut self,
                _pool: u32,
                _link: u32,
                _dir: u32,
                keys: &mut [i32; 4],
                _costs: &mut [f32; 4],
            ) -> u32 {
                *keys = self.0;
                self.1
            }
            fn full_replan(
                &mut self,
                _call: &crate::hyst_replan::ShiftRefillCall,
                _rec: u32,
                _allow_u: bool,
            ) {
            }
        }

        #[test]
        fn pick_next_follows_the_target_field_only_for_pinned_agents() {
            let (sh, mut w) = live_city();
            // Hand-made roster: house 1 -> far job (he 4) only.
            sh.try_with_state(|st| {
                let b = PersistentBinding {
                    dest_unit: FAR,
                    target_wp: WP_FAR,
                    target_link_end: 4,
                    quota: 4,
                    dispatched: 0,
                    wealth: 0,
                    stale: false,
                    pool_key: POOL_KEY_ANY,
                    detour_m: 0,
                };
                st.ctrl.load_roster(
                    &[
                        UnitEndpoint::live(HOUSE, 1, WP_HOUSE, 0),
                        UnitEndpoint::live(FAR, 1, WP_FAR, 4),
                    ],
                    &[(HOUSE, b)],
                    &[],
                    OdRosterGauges::default(),
                );
            })
            .unwrap();
            w.add_trip(7, HOUSE, 1000, &[(W1, 1)]);
            assert!(matches!(
                before_select_key(&sh, false, &w.mem, &SPAWN7),
                SpawnDecision::Pinned(_)
            ));
            let pool = OdWorld::pool_addr(1);
            for he in [0, 8] {
                w.set_pool_g(1, he, 50.0);
            }
            // Car on he 6 (n3 -> n0, link 3 dir 0): candidates he 0 (via n1,
            // 2 hops to n2) and he 8 (diagonal, straight to n2).
            let (frame, u_flag) = w.pick_frame(7, 1, pool);
            let call = PickNextCall {
                veh: VEH,
                esi: OdWorld::agent(7),
                frame,
                pool,
                u_flag,
                link: 3,
                dir: 0,
                vanilla: 0,
            };
            let mut eng = Cands([0, 8, 7, -1], 3);
            assert_eq!(
                after_pick_next(&sh, false, &w.mem, &mut eng, &call),
                PickDecision::Override(8)
            );
            assert_eq!(PickDecision::Override(8).result(0), 8);
            // Vanilla already on the field: kept.
            let kept = PickNextCall { vanilla: 8, ..call };
            assert_eq!(
                after_pick_next(&sh, false, &w.mem, &mut eng, &kept),
                PickDecision::Kept
            );
            // A candidate the engine prices at +inf is never chosen.
            w.set_pool_g(1, 8, f32::INFINITY);
            assert_eq!(
                after_pick_next(&sh, false, &w.mem, &mut eng, &call),
                PickDecision::Kept
            );
            // P0-4: nor at SimCity's FLT_MAX "unreachable" sentinel (finite
            // in Rust).
            w.set_pool_g(1, 8, f32::MAX);
            assert_eq!(
                after_pick_next(&sh, false, &w.mem, &mut eng, &call),
                PickDecision::Kept
            );
            w.set_pool_g(1, 8, 50.0);
            // §35 [I1]: sites 1/2/3 reuse `[frame+0x44]` as `uFlag`, overwriting
            // its low byte with `0u8` while ESI still holds the real `agent`.
            let reused_slot = frame + target().layout.fill_slot_frame_agent_offset;
            let orig_slot_val = w.mem.read_pod::<u32>(reused_slot).unwrap();
            w.mem.poke(reused_slot, 0u8);
            let site123 = PickNextCall {
                u_flag: reused_slot,
                ..call
            };
            assert_eq!(
                after_pick_next(&sh, false, &w.mem, &mut eng, &site123),
                PickDecision::Override(8)
            );
            // Upper 24 bits mismatch still fails closed as FrameMismatch.
            let bad_hi = PickNextCall {
                esi: OdWorld::agent(7).wrapping_add(0x100),
                ..site123
            };
            assert_eq!(
                after_pick_next(&sh, false, &w.mem, &mut eng, &bad_hi),
                PickDecision::FrameMismatch
            );
            w.mem.poke(reused_slot, orig_slot_val);
            // §35 [I3]: vanilla took a U-turn (`(vanilla >> 1) == call.link`,
            // `*uFlag == 0`) → keep vanilla untouched.
            let vanilla_uturn = PickNextCall {
                vanilla: (call.link * 2 + 1) as i32,
                ..call
            };
            assert_eq!(
                after_pick_next(&sh, false, &w.mem, &mut eng, &vanilla_uturn),
                PickDecision::Vanilla
            );
            // Vanilla U-turn flag (pending), no hop, kill switch, frame mismatch.
            w.mem.poke(u_flag, 1u8);
            assert_eq!(
                after_pick_next(&sh, false, &w.mem, &mut eng, &call),
                PickDecision::Vanilla
            );
            w.mem.poke(u_flag, 0u8);
            // P1-5: both kept U-turns of the pinned trip are counted.
            assert_eq!(sh.select_diag().pinned_uturn_kept, 2);
            let none = PickNextCall {
                vanilla: -1,
                ..call
            };
            assert_eq!(
                after_pick_next(&sh, false, &w.mem, &mut eng, &none),
                PickDecision::Vanilla
            );
            assert_eq!(
                after_pick_next(&sh, true, &w.mem, &mut eng, &call),
                PickDecision::Bypassed
            );
            let bad = PickNextCall {
                esi: OdWorld::agent(8),
                ..call
            };
            assert_eq!(
                after_pick_next(&sh, false, &w.mem, &mut eng, &bad),
                PickDecision::FrameMismatch
            );
            let bad_pool = PickNextCall {
                pool: OdWorld::pool_addr(0),
                ..call
            };
            assert_eq!(
                after_pick_next(&sh, false, &w.mem, &mut eng, &bad_pool),
                PickDecision::FrameMismatch
            );
            w.mem
                .poke(frame + target().layout.fill_slot_frame_idx_offset, 12u32);
            assert_eq!(
                after_pick_next(&sh, false, &w.mem, &mut eng, &call),
                PickDecision::FrameMismatch
            );
            w.mem
                .poke(frame + target().layout.fill_slot_frame_idx_offset, 1u32);
            // `req` names another transaction: mismatch.
            w.mem.poke(crate::testkit::od::FRAME + 0x110, 9u32);
            assert_eq!(
                after_pick_next(&sh, false, &w.mem, &mut eng, &call),
                PickDecision::FrameMismatch
            );
            w.mem.poke(crate::testkit::od::FRAME + 0x110, 7u32);
            // Unpinned agent: vanilla, the candidate call is never made.
            w.add_trip(8, HOUSE, 1100, &[(W1, 1)]);
            let (frame8, _) = w.pick_frame(8, 1, pool);
            let other = PickNextCall {
                esi: OdWorld::agent(8),
                frame: frame8,
                ..call
            };
            let mut never = Cands([0, 0, 0, 0], 99);
            assert_eq!(
                after_pick_next(&sh, false, &w.mem, &mut never, &other),
                PickDecision::Vanilla
            );
            // Only U-turns / off-field candidates: pin dropped, vanilla.
            let (frame7, _) = w.pick_frame(7, 2, pool);
            let stuck = PickNextCall {
                frame: frame7,
                ..call
            };
            let mut uturn = Cands([7, -1, -1, -1], 1);
            assert_eq!(
                after_pick_next(&sh, false, &w.mem, &mut uturn, &stuck),
                PickDecision::Unreachable
            );
            assert_eq!(
                after_pick_next(&sh, false, &w.mem, &mut eng, &stuck),
                PickDecision::Vanilla,
                "pin gone"
            );
            // Shadow mode: never steers.
            sh.set_shadow(true);
            assert_eq!(
                after_pick_next(&sh, false, &w.mem, &mut eng, &call),
                PickDecision::Bypassed
            );
            let s = sh.status(10, 0).unwrap();
            assert_eq!(
                (
                    { s.pick_overrides },
                    { s.pick_kept },
                    { s.frame_mismatch },
                    { s.pin_unreachable }
                ),
                (2, 3, 5, 1)
            );
        }

        #[test]
        fn matcher_enforces_absolute_capacities_and_the_detour_cap() {
            let mk = |unit: u32, amount: [u32; 3], le: i32| {
                let mut wps = [(u32::MAX, -1, POOL_KEY_ANY); 1 + MAX_ALT_WAYPOINTS];
                wps[0] = (100 + unit, le, 1);
                RosterUnit {
                    unit,
                    amount,
                    wps,
                    n_wps: 1,
                }
            };
            // Two homes (10 W1 workers each), two jobs: near (5 W1 jobs) at
            // 1000 m and far (100 W1 jobs) at 1300 m / 2000 m.
            let mut sc = RosterScratch {
                res: vec![mk(1, [10, 0, 0], 0), mk(2, [10, 0, 0], 2)],
                jobs: vec![mk(10, [5, 0, 0], 4), mk(11, [100, 0, 0], 6)],
                d_rw: vec![1000.0, 1300.0, 1000.0, 2000.0],
                d_wr: vec![1000.0, 1000.0, 1300.0, 2000.0],
                ..RosterScratch::default()
            };
            let cfg = OdPersistConfig::default();
            assert!(cfg.within_detour_cap(1350.0, 1000.0));
            assert!(!cfg.within_detour_cap(1351.0, 1000.0));
            assert!(cfg.within_detour_cap(400.0, 100.0), "additive 350 m");
            assert!(!cfg.within_detour_cap(f32::INFINITY, 100.0));
            let r = match_roster(&cfg, &mut sc);
            // Near job: 5 jobs absolute (never inflated), taken by home 1
            // (tie broken by unit order). Home 1 overflows to the far job
            // (1300 <= 1.35 * 1000); home 2's only open option (far, 2000 m
            // vs 1000 m nearest) breaks the cap: unmatched (vanilla).
            assert_eq!(r.matched_workers, 10);
            assert_eq!(r.unmatched_workers, 10);
            let q = |src: u32, dst: u32| {
                sc.out_b
                    .iter()
                    .find(|(s, b)| *s == src && b.dest_unit == dst)
                    .map(|(_, b)| (b.quota, b.detour_m))
            };
            assert_eq!(q(1, 10), Some((5, 0)));
            assert_eq!(q(2, 10), None, "near job full");
            assert_eq!(q(1, 11), Some((5, 300)));
            assert_eq!(q(2, 11), None, "over the detour cap: vanilla");
            // Each outbound has a return (d_wr within cap).
            assert_eq!(sc.ret_b.len(), sc.out_b.len());
            // Tighter ratio via SC13_OD_DETOUR_RATIO: no far binding at all.
            let tight = OdPersistConfig {
                max_detour_ratio: 1.0,
                max_detour_extra_m: 0.0,
                ..cfg
            };
            let r = match_roster(&tight, &mut sc);
            assert_eq!((r.matched_workers, r.unmatched_workers), (5, 15));
            // No workplaces: nothing matched, all unmatched.
            sc.jobs.clear();
            let r = match_roster(&cfg, &mut sc);
            assert_eq!((r.outbound, r.unmatched_workers), (0, 20));
        }

        #[test]
        fn pool_topology_roles_groups_and_dirty_flag() {
            assert_eq!(PoolRole::from_counts(0, 3), PoolRole::JobOnly);
            assert_eq!(PoolRole::from_counts(2, 0), PoolRole::ResOnly);
            assert_eq!(PoolRole::from_counts(2, 3), PoolRole::Mixed);
            assert_eq!(PoolRole::from_counts(0, 0), PoolRole::Other);
            assert_eq!(PoolRole::from_pool(0, 0, 2), PoolRole::Other, "funnel");
            assert_eq!(PoolRole::from_pool(0, 0, 0), PoolRole::Empty, "no waypoint");
            assert_eq!(PoolRole::from_pool(0, 3, 3), PoolRole::JobOnly);
            assert!(PoolRole::Empty.may_be_stale() && PoolRole::Unknown.may_be_stale());
            assert!(!PoolRole::Other.may_be_stale() && !PoolRole::JobOnly.may_be_stale());
            let mut topo = PoolTopology::new(16);
            assert!(!topo.is_populated());
            assert!(
                topo.target_group(TripDirection::Outbound, &[1, 2])
                    .is_empty(),
                "unpopulated: no purpose filter"
            );
            // key: [exists, res wps, job wps, mapped wps]
            let mut per_key = [[0u32; 4]; 12];
            per_key[1] = [1, 0, 4, 4]; // job pool
            per_key[2] = [1, 0, 1, 1]; // job pool
            per_key[3] = [1, 5, 0, 5]; // home pool
            per_key[4] = [1, 5, 6, 11]; // mixed
            per_key[5] = [1, 0, 0, 2]; // funnel (type-83 waypoints)
            per_key[7] = [1, 0, 0, 0]; // empty (shift not open yet)
            topo.set_roles(&per_key);
            assert!(topo.is_populated());
            assert_eq!(
                topo.counts(),
                PoolRoleCounts {
                    job_only: 2,
                    res_only: 1,
                    mixed: 1,
                    other: 1,
                    empty: 1
                }
            );
            assert_eq!(
                (topo.role(5), topo.role(7)),
                (PoolRole::Other, PoolRole::Empty)
            );
            assert!(topo.has_role(PoolRole::Empty));
            // Stale roles: marked by a commuter, cleared by the next build.
            assert!(!topo.roles_stale());
            topo.mark_stale_roles();
            topo.mark_stale_roles();
            assert!(topo.roles_stale());
            assert_eq!(topo.stale_marks(), 2);
            topo.set_roles(&per_key);
            assert!(!topo.roles_stale());
            assert_eq!(topo.stale_marks(), 0);
            assert_eq!(topo.role(6), PoolRole::Unknown, "no pool");
            assert_eq!(topo.role(99), PoolRole::Unknown, "past the table");
            let out = topo.target_group(TripDirection::Outbound, &[2, 3, 1, 2, 4, 5, 6]);
            assert_eq!(out.keys(), &[1, 2], "job pools only, sorted, unique");
            let ret = topo.target_group(TripDirection::ReturnHome, &[2, 3, 5]);
            assert_eq!(ret.keys(), &[3]);
            assert!(
                topo.target_group(TripDirection::Outbound, &[3, 5, 6])
                    .is_empty(),
                "2677-style trip: no job pool offered"
            );
            // §36.7: a worker leaving a job goes home only if no job pool
            // (job-only or mixed) is among the candidates.
            assert!(topo.offers_no_job_pool(&[3, 5, 7, 6]));
            assert!(topo.offers_no_job_pool(&[]), "the caller needs a home pool");
            assert!(!topo.offers_no_job_pool(&[3, 2]), "job pool");
            assert!(!topo.offers_no_job_pool(&[4, 3]), "mixed pool");
            assert!(
                !PoolTopology::new(16).offers_no_job_pool(&[3]),
                "unpopulated: never confirmed"
            );
            // Recording: new groups mark the topology dirty, repeats do not.
            assert!(topo.record_group(TripDirection::Outbound, Wealth::W1, &out));
            assert!(topo.is_dirty());
            topo.clear_dirty();
            assert!(!topo.record_group(TripDirection::Outbound, Wealth::W1, &out));
            assert!(!topo.record_group(TripDirection::Outbound, Wealth::W1, &PoolGroup::EMPTY));
            assert!(!topo.is_dirty());
            assert_eq!(topo.groups(TripDirection::Outbound, Wealth::W1), &[out]);
            assert!(topo.groups(TripDirection::Outbound, Wealth::W2).is_empty());
            // Bounded: groups past MAX_POOL_GROUPS are dropped and counted.
            for k in 0..MAX_POOL_GROUPS as u32 + 2 {
                topo.record_group(
                    TripDirection::ReturnHome,
                    Wealth::W3,
                    &PoolGroup::from_keys(&[100 + k]),
                );
            }
            assert_eq!(
                topo.group_counts(TripDirection::ReturnHome),
                [0, 0, MAX_POOL_GROUPS as u8]
            );
            assert_eq!(topo.groups_dropped(), 2);
            // A group keeps at most MAX_GROUP_POOLS keys.
            let wide = PoolGroup::from_keys(&[9, 8, 7, 6, 5, 4, 3, 2, 1, 0]);
            assert_eq!(wide.keys(), &[2, 3, 4, 5, 6, 7, 8, 9]);
            topo.reset();
            assert!(!topo.is_populated() && !topo.is_dirty());
            assert_eq!(topo.group_counts(TripDirection::Outbound), [0, 0, 0]);
        }

        #[test]
        fn matcher_binds_only_offered_pool_groups_and_dedups() {
            use crate::testkit::od::typed::{
                J1, J1_JOB, J1_MIXED, J2, J2_JOB, J2_MIXED, J3, J3_MIXED, K_JOB_A, K_JOB_B,
                K_MIXED, K_RES_FALLBACK, K_RET_A,
            };
            const R1: u32 = 1;
            let mk = |unit: u32, amount: [u32; 3], wps: &[(u32, u32)]| {
                let mut ru = RosterUnit {
                    unit,
                    amount,
                    wps: [(u32::MAX, -1, POOL_KEY_ANY); 1 + MAX_ALT_WAYPOINTS],
                    n_wps: wps.len() as u8,
                };
                for (i, &(wp, key)) in wps.iter().enumerate() {
                    ru.wps[i] = (wp, i as i32, key);
                }
                ru
            };
            // One home (4 W1 workers); J1 (2 jobs) only in job pool 198,
            // J2 (3 jobs) only in 921, J3 (5 jobs, the nearest) only in 717.
            let mut sc = RosterScratch {
                res: vec![mk(
                    R1,
                    [4, 0, 0],
                    &[(121, K_MIXED), (101, K_RES_FALLBACK), (111, K_RET_A)],
                )],
                jobs: vec![
                    mk(J1, [2, 0, 0], &[(J1_MIXED, K_MIXED), (J1_JOB, K_JOB_A)]),
                    mk(J2, [3, 0, 0], &[(J2_MIXED, K_MIXED), (J2_JOB, K_JOB_B)]),
                    mk(J3, [5, 0, 0], &[(J3_MIXED, K_MIXED)]),
                ],
                d_rw: vec![1000.0, 1200.0, 500.0],
                d_wr: vec![1000.0, 1200.0, 500.0],
                ..RosterScratch::default()
            };
            let cfg = OdPersistConfig::default();
            // Legacy (no pool roles): the nearest job J3 on its mixed pool,
            // which commuters are never offered (§36.4).
            let r = match_roster(&cfg, &mut sc);
            assert!(r.matched_workers > 0);
            assert!(
                sc.out_b
                    .iter()
                    .any(|(_, b)| b.dest_unit == J3 && b.pool_key == K_MIXED)
            );
            let mut per_key = vec![[0u32; 4]; 1024];
            per_key[K_MIXED as usize] = [1, 1, 3, 4];
            per_key[K_JOB_A as usize] = [1, 0, 1, 1];
            per_key[K_JOB_B as usize] = [1, 0, 1, 1];
            per_key[K_RES_FALLBACK as usize] = [1, 1, 0, 1];
            per_key[K_RET_A as usize] = [1, 1, 0, 1];
            let mut topo = PoolTopology::new(1024);
            topo.set_roles(&per_key);
            // No observed group yet: any job-only waypoint.
            let r = match_roster_with(&cfg, &topo, &mut sc);
            let out = |sc: &RosterScratch| {
                let mut v: Vec<_> = sc
                    .out_b
                    .iter()
                    .map(|(s, b)| {
                        (
                            *s,
                            b.dest_unit,
                            b.target_wp,
                            b.pool_key,
                            b.quota,
                            b.detour_m,
                        )
                    })
                    .collect();
                v.sort_unstable();
                v
            };
            assert_eq!(
                out(&sc),
                vec![
                    (R1, J1, J1_JOB, K_JOB_A, 2, 0),
                    (R1, J2, J2_JOB, K_JOB_B, 2, 200)
                ]
            );
            assert_eq!((r.matched_workers, r.unmatched_workers), (4, 0));
            // Symmetric returns on the home-only fallback waypoint (591 is
            // R1's first home-only pool).
            assert!(
                sc.ret_b
                    .iter()
                    .all(|(_, b)| (b.dest_unit, b.target_wp, b.pool_key)
                        == (R1, 101, K_RES_FALLBACK))
            );
            assert_eq!(sc.ret_b.len(), 2);
            // Observed groups {198}, {921} and {198, 921}: one fresh greedy
            // pass each (per-group nearest for the detour cap), merged on
            // (source, dest, wealth, pool).
            for keys in [&[K_JOB_A][..], &[K_JOB_B], &[K_JOB_A, K_JOB_B]] {
                topo.record_group(
                    TripDirection::Outbound,
                    Wealth::W1,
                    &PoolGroup::from_keys(keys),
                );
            }
            topo.record_group(
                TripDirection::ReturnHome,
                Wealth::W1,
                &PoolGroup::from_keys(&[K_RET_A]),
            );
            let r = match_roster_with(&cfg, &topo, &mut sc);
            assert_eq!(
                out(&sc),
                vec![
                    (R1, J1, J1_JOB, K_JOB_A, 2, 0),
                    (R1, J2, J2_JOB, K_JOB_B, 3, 0)
                ],
                "largest quota, smallest detour kept"
            );
            assert_eq!(r.outbound, 2);
            assert_eq!((r.matched_workers, r.unmatched_workers), (4, 0));
            // Return group {433}: symmetric reverses first (bounded by the
            // home's 4 workers), then nothing left for J3's jobs.
            let mut ret: Vec<_> = sc
                .ret_b
                .iter()
                .map(|(s, b)| (*s, b.dest_unit, b.target_wp, b.pool_key, b.quota))
                .collect();
            ret.sort_unstable();
            assert_eq!(
                ret,
                vec![(J1, R1, 111, K_RET_A, 2), (J2, R1, 111, K_RET_A, 2)]
            );
            // Each source is one contiguous run (load_direct keeps only
            // the first run of a source).
            assert!(sc.out_b.windows(2).all(|w| w[0].0 <= w[1].0));
            assert!(sc.ret_b.windows(2).all(|w| w[0].0 <= w[1].0));
        }

        fn typed_city(shadow: bool) -> (OdShared, OdWorld) {
            use crate::testkit::od::typed;
            let sh = OdShared::new();
            let cfg = OdPersistConfig {
                shadow,
                ..small_cfg(OdMode::VanillaPlus)
            };
            assert!(sh.configure(target(), cfg));
            sh.try_with_state(|st| {
                st.graph = typed::ring_graph();
                let OdRuntimeState { ctrl, graph, .. } = st;
                ctrl.sync_route_graph_identity(graph);
            })
            .unwrap();
            sh.set_enabled(true);
            if !shadow {
                assert!(sh.set_steering(crate::testkit::hyst::target(), true));
                assert!(sh.steering_active());
            }
            let mut w = OdWorld::new();
            typed::build(&mut w);
            assert!(sh.refresh_cargo_map(&w.mem, VEH).is_some());
            (sh, w)
        }

        fn rec_keys(w: &OdWorld, idx: u32, n: u32) -> Vec<u32> {
            (0..n)
                .map(|i| {
                    w.mem
                        .read_pod::<u32>(crate::testkit::od::REC_KEYS + idx * 0x20 + i * 4)
                        .unwrap()
                })
                .collect()
        }

        const fn spawn(idx: u32) -> SelectKeyCall {
            SelectKeyCall {
                veh: VEH,
                trans_idx: idx,
                force_curb: 0,
            }
        }

        #[test]
        fn purpose_typed_pools_bind_offered_groups_bypass_2677_and_learn_returns() {
            use crate::testkit::od::typed::*;
            let (sh, mut w) = typed_city(false);
            // Live commuters at the first build: an outbound W1 trip offered
            // {198, 921} (+ home fallback + funnel) and a `2677` trip.
            w.set_rec_keys(1, &[K_JOB_A, K_JOB_B, K_RES_FALLBACK, K_FUNNEL], K_JOB_A);
            w.add_trip(1, H1, 900, &OUT_W1);
            w.set_rec_keys(2, &[K_RES_OTHER, K_EMPTY, K_FUNNEL], K_RES_OTHER);
            w.add_trip(2, H1, 901, &OUT_W1);
            let r = sh.maintain_roster(&w.mem, VEH).unwrap().unwrap();
            assert_eq!(
                r.pool_roles,
                PoolRoleCounts {
                    job_only: 2,
                    res_only: 4,
                    mixed: 1,
                    other: 1,
                    empty: 1
                },
                "{r:?}"
            );
            assert_eq!(
                (r.groups_out, r.groups_ret, r.groups_seeded),
                ([1, 0, 0], [0, 0, 0], 1)
            );
            assert_eq!((r.residences, r.workplaces), (2, 3));
            let (out, ret1, dirty) = sh
                .try_with_state(|st| {
                    let a = st.ctrl.assignments();
                    (
                        a.outbound_for(H1).to_vec(),
                        a.return_for(J1).to_vec(),
                        st.ctrl.topology().is_dirty(),
                    )
                })
                .unwrap();
            assert!(!dirty, "the build consumed the seeded group");
            // Bound in the offered job pools, never the mixed 717 nor J3.
            let mut got: Vec<_> = out
                .iter()
                .map(|b| (b.dest_unit, b.target_wp, b.pool_key, b.quota))
                .collect();
            got.sort_unstable();
            assert_eq!(
                got,
                vec![(J1, J1_JOB, K_JOB_A, 2), (J2, J2_JOB, K_JOB_B, 2)]
            );
            // No return group yet: symmetric, on H1's home-only waypoint.
            assert_eq!(
                ret1.iter()
                    .map(|b| (b.dest_unit, b.target_wp, b.pool_key))
                    .collect::<Vec<_>>(),
                vec![(H1, H1_FALLBACK, K_RES_FALLBACK)]
            );
            // `2677` trip (home pools + funnel only): vanilla, uncounted.
            assert_eq!(
                before_select_key(&sh, false, &w.mem, &spawn(2)),
                SpawnDecision::Bypassed
            );
            let s = sh.status(6, 0).unwrap();
            assert_eq!(({ s.spawns_seen }, { s.pool_mismatch }), (0, 0));
            // Outbound W1 trips offered [198, 921, 591, 1049]: weighted
            // round-robin across both job pools; 921 is promoted to
            // `rec[0]` so vanilla SelectKey takes it natively.
            let mut per_job = [0u32; 2];
            for i in 0..4u32 {
                let idx = 10 + i;
                w.set_rec_keys(idx, &[K_JOB_A, K_JOB_B, K_RES_FALLBACK, K_FUNNEL], 0);
                w.add_trip(idx, H1, 1000 + i, &OUT_W1);
                let d = before_select_key_mut(&sh, false, &mut w.mem, &spawn(idx)).0;
                let SpawnDecision::Pinned(p) = d else {
                    panic!("expected a pin, got {d:?}");
                };
                match p.dest_unit {
                    J1 => {
                        assert_eq!((p.target_wp, p.target_link_end), (J1_JOB, 2));
                        assert_eq!(
                            rec_keys(&w, idx, 4),
                            [K_JOB_A, K_JOB_B, K_RES_FALLBACK, K_FUNNEL]
                        );
                        per_job[0] += 1;
                    }
                    J2 => {
                        assert_eq!((p.target_wp, p.target_link_end), (J2_JOB, 4));
                        assert_eq!(
                            rec_keys(&w, idx, 4),
                            [K_JOB_B, K_JOB_A, K_RES_FALLBACK, K_FUNNEL],
                            "921 promoted"
                        );
                        per_job[1] += 1;
                    }
                    other => panic!("pinned to {other}"),
                }
            }
            assert_eq!(per_job, [2, 2], "both job pools served");
            // Evening: a return trip from J1 offered [433, 902, 1049], a new
            // group. The fallback binding's home has a waypoint in 433.
            w.set_rec_keys(20, &[K_RET_A, K_RET_B, K_FUNNEL], 0);
            w.add_trip(20, J1, 2000, &RET_W1);
            let d = before_select_key(&sh, false, &w.mem, &spawn(20));
            assert!(
                matches!(d, SpawnDecision::Pinned(p) if p.is_return_trip && (p.dest_unit, p.target_wp) == (H1, H1_RET)),
                "{d:?}"
            );
            assert_eq!(
                sh.try_with_state(|st| st.ctrl.topology().is_dirty()),
                Some(true),
                "pools_dirty"
            );
            // Rebuilt within POOL_GROUP_REBUILD_TICKS main ticks.
            let mut calls = 0u32;
            let r2 = loop {
                calls += 1;
                assert!(calls <= POOL_GROUP_REBUILD_TICKS + 1, "no rebuild");
                if let Some(r) = sh.maintain_roster(&w.mem, VEH) {
                    break r.unwrap();
                }
            };
            assert_eq!(calls, POOL_GROUP_REBUILD_TICKS + 1);
            assert_eq!((r2.groups_out, r2.groups_ret), ([1, 0, 0], [1, 0, 0]));
            assert_eq!(r2.groups_seeded, 0, "both groups already known");
            let (ret1, ret2, dirty) = sh
                .try_with_state(|st| {
                    let a = st.ctrl.assignments();
                    (
                        a.return_for(J1).to_vec(),
                        a.return_for(J2).to_vec(),
                        st.ctrl.topology().is_dirty(),
                    )
                })
                .unwrap();
            assert!(!dirty);
            for ret in [ret1, ret2] {
                assert_eq!(
                    ret.iter()
                        .map(|b| (b.dest_unit, b.target_wp, b.pool_key, b.quota))
                        .collect::<Vec<_>>(),
                    vec![(H1, H1_RET, K_RET_A, 2)],
                    "exact return-group pool"
                );
            }
            w.set_rec_keys(21, &[K_RET_A, K_RET_B, K_FUNNEL], 0);
            w.add_trip(21, J2, 2001, &RET_W1);
            assert!(matches!(
                before_select_key(&sh, false, &w.mem, &spawn(21)),
                SpawnDecision::Pinned(p) if p.is_return_trip && p.target_wp == H1_RET
            ));
            // Mismatch diagnostics: offered only the full job pool 921.
            let pool_b = OdWorld::pool_addr(slot(K_JOB_B)) + 0x30;
            w.mem.poke(pool_b, 0i32);
            for i in 0..10u32 {
                let idx = 30 + i;
                w.set_rec_keys(idx, &[K_JOB_B, K_RES_FALLBACK, K_FUNNEL], 0);
                w.add_trip(idx, H1, 3000 + i, &OUT_W1);
                assert_eq!(
                    before_select_key(&sh, false, &w.mem, &spawn(idx)),
                    SpawnDecision::PoolMismatch
                );
            }
            let mut diags = Vec::new();
            assert_eq!(
                sh.drain_pool_mismatch_diags(|d| diags.push(*d)),
                MAX_MISMATCH_DIAGS
            );
            let d = diags[0];
            assert_eq!(
                (d.direction, d.wealth, d.source_unit),
                (TripDirection::Outbound, Wealth::W1, H1)
            );
            assert_eq!(d.cands(), &[K_JOB_B, K_RES_FALLBACK, K_FUNNEL]);
            assert_eq!(d.bind_pools(), &[K_JOB_A, K_JOB_B]);
            assert_eq!(sh.drain_pool_mismatch_diags(|_| {}), 0, "bounded per build");
            let s = sh.status(6, 0).unwrap();
            assert_eq!(
                (
                    { s.spawns_seen },
                    { s.outbound_pinned },
                    { s.return_home_pinned },
                    { s.pool_mismatch },
                    { s.errors },
                    { s.shadow_pinned }
                ),
                (16, 4, 2, 10, 0, 0)
            );
        }

        #[test]
        fn purpose_typed_pools_in_shadow_mode_pin_without_writes() {
            use crate::testkit::od::typed::*;
            let (sh, mut w) = typed_city(true);
            w.set_rec_keys(1, &[K_JOB_A, K_JOB_B, K_RES_FALLBACK, K_FUNNEL], K_JOB_A);
            w.add_trip(1, H1, 900, &OUT_W1);
            assert!(matches!(sh.maintain_roster(&w.mem, VEH), Some(Ok(_))));
            let mut dests = Vec::new();
            for i in 0..4u32 {
                let idx = 10 + i;
                w.set_rec_keys(idx, &[K_JOB_A, K_JOB_B, K_RES_FALLBACK, K_FUNNEL], 0);
                w.add_trip(idx, H1, 1000 + i, &OUT_W1);
                let d = before_select_key_mut(&sh, false, &mut w.mem, &spawn(idx)).0;
                let SpawnDecision::Pinned(p) = d else {
                    panic!("expected a shadow pin, got {d:?}");
                };
                dests.push(p.dest_unit);
                assert_eq!(
                    rec_keys(&w, idx, 4),
                    [K_JOB_A, K_JOB_B, K_RES_FALLBACK, K_FUNNEL],
                    "shadow never writes rec92"
                );
            }
            dests.sort_unstable();
            assert_eq!(dests, [J1, J1, J2, J2]);
            let s = sh.status(6, 0).unwrap();
            assert_eq!(
                ({ s.shadow_pinned }, { s.shadow_pool_mismatch }, {
                    s.errors
                }),
                (4, 0, 0)
            );
        }

        /// A memory view whose `n`-th write (0-based) fails (`usize::MAX`:
        /// none), every later write succeeds.
        struct FailNthWrite<'a> {
            mem: &'a mut crate::memory::SparseMemory,
            fail_at: usize,
            writes: usize,
        }

        impl crate::memory::EngineMemory for FailNthWrite<'_> {
            fn read_bytes(&self, addr: u32, out: &mut [u8]) -> bool {
                self.mem.read_bytes(addr, out)
            }
            fn write_bytes(&mut self, addr: u32, data: &[u8]) -> bool {
                let n = self.writes;
                self.writes += 1;
                n != self.fail_at && self.mem.write_bytes(addr, data)
            }
        }

        /// Typed city with its first live roster built.
        fn typed_built() -> (OdShared, OdWorld) {
            use crate::testkit::od::typed::*;
            let (sh, mut w) = typed_city(false);
            w.set_rec_keys(1, &[K_JOB_A, K_JOB_B, K_RES_FALLBACK, K_FUNNEL], K_JOB_A);
            w.add_trip(1, H1, 900, &OUT_W1);
            assert!(matches!(sh.maintain_roster(&w.mem, VEH), Some(Ok(_))));
            (sh, w)
        }

        /// P0-2: the `rec92 + 0xc` promotion is written before the pin, a
        /// lazily created pool ahead of the served one still promotes it,
        /// vanilla `SelectKey` returning leaves the vector verbatim, a failed
        /// spawn never leaks a pin, and a failed write skips the pin.
        #[test]
        fn rec92_promotion_is_swapped_back_and_failed_spawns_never_leak_pins() {
            use crate::testkit::od::typed::*;
            use crate::testkit::od::{KEYMAP, REC_KEYS};
            let (sh, mut w) = typed_built();
            let keys = [K_JOB_A, K_JOB_B, K_RES_FALLBACK, K_FUNNEL];
            // Lazy pool: 198 has no pool yet (vanilla may create it), 921 is
            // the first OPEN key, so `vanilla_pool == served` — the old
            // rule never promoted it.
            w.mem.poke(KEYMAP + K_JOB_A * 4, -1i32);
            w.set_rec_keys(10, &keys, 0);
            w.add_trip(10, H1, 1000, &OUT_W1);
            let (d, undo) = before_select_key_mut(&sh, false, &mut w.mem, &spawn(10));
            assert!(
                matches!(d, SpawnDecision::Pinned(p) if (p.dest_unit, p.target_wp) == (J2, J2_JOB)),
                "{d:?}"
            );
            let kb = REC_KEYS + 10 * 0x20;
            assert_eq!(
                undo.swap,
                Some(PoolSwap {
                    addr0: kb,
                    key0: K_JOB_A,
                    addr_i: kb + 4,
                    key_i: K_JOB_B
                })
            );
            assert_eq!(undo.pin, Some((10, 1000)));
            assert_eq!(
                rec_keys(&w, 10, 4),
                [K_JOB_B, K_JOB_A, K_RES_FALLBACK, K_FUNNEL],
                "921 promoted for vanilla SelectKey"
            );
            // Vanilla SelectKey succeeded: vector back verbatim, pin kept.
            let a = after_select_key(&sh, &mut w.mem, &undo, 1);
            assert!(a.swapped_back && !a.swap_mismatch && !a.pin_cancelled);
            assert_eq!(rec_keys(&w, 10, 4), keys, "game memory unchanged");
            assert_eq!({ sh.status(6, 0).unwrap().active_pins }, 1);
            // Vanilla SelectKey failed (`al == 0`, upper bits ignored): the
            // pin of this call is cleared, the vector restored.
            w.set_rec_keys(11, &keys, 0);
            w.add_trip(11, H1, 1001, &OUT_W1);
            let (d, undo) = before_select_key_mut(&sh, false, &mut w.mem, &spawn(11));
            assert!(matches!(d, SpawnDecision::Pinned(_)));
            assert_eq!(sh.active_od_pins(), 2);
            let a = after_select_key(&sh, &mut w.mem, &undo, 0xdead_be00);
            assert!(a.swapped_back && a.pin_cancelled);
            assert_eq!(rec_keys(&w, 11, 4), keys);
            assert_eq!(sh.active_od_pins(), 1);
            assert_eq!(
                sh.try_with_state(|st| st.ctrl.trip_pins().get(11, 1001)),
                Some(PinLookup::Empty)
            );
            // Someone rewrote the vector meanwhile: never clobbered.
            w.set_rec_keys(12, &keys, 0);
            w.add_trip(12, H1, 1002, &OUT_W1);
            let (_, undo) = before_select_key_mut(&sh, false, &mut w.mem, &spawn(12));
            w.mem.poke(REC_KEYS + 12 * 0x20, 777u32);
            let a = after_select_key(&sh, &mut w.mem, &undo, 1);
            assert!(a.swap_mismatch && !a.swapped_back);
            assert_eq!(rec_keys(&w, 12, 1), [777]);
            // Write failures: the vector is preserved and no pin is made.
            for fail_at in [0usize, 1] {
                let idx = 13 + fail_at as u32;
                w.set_rec_keys(idx, &keys, 0);
                w.add_trip(idx, H1, 1100 + idx, &OUT_W1);
                let pins = sh.active_od_pins();
                let mut m = FailNthWrite {
                    mem: &mut w.mem,
                    fail_at,
                    writes: 0,
                };
                let (d, undo) = before_select_key_mut(&sh, false, &mut m, &spawn(idx));
                assert_eq!(d, SpawnDecision::Error, "write {fail_at} fails");
                assert_eq!(undo, SelectKeyUndo::default());
                assert_eq!(rec_keys(&w, idx, 4), keys, "vector preserved");
                assert_eq!(sh.active_od_pins(), pins, "pin skipped");
            }
            let dg = sh.select_diag();
            assert_eq!(
                (
                    dg.swap_writes,
                    dg.swap_write_failures,
                    dg.swap_backs,
                    dg.swap_back_mismatch,
                    dg.spawn_cancels
                ),
                (3, 2, 2, 1, 1)
            );
            assert_eq!(dg.sk_calls, dg.exits_total(), "{dg:?}");
            // Shadow mode never writes, so nothing to undo.
            sh.set_shadow(true);
            w.set_rec_keys(20, &keys, 0);
            w.add_trip(20, H1, 1200, &OUT_W1);
            let (d, undo) = before_select_key_mut(&sh, false, &mut w.mem, &spawn(20));
            assert!(matches!(d, SpawnDecision::Pinned(_)));
            assert_eq!(undo.swap, None);
            assert_eq!(rec_keys(&w, 20, 4), keys);
        }

        /// P0-3: every `before_select_key` path bumps `sk_calls` and exactly
        /// one exit counter.
        #[test]
        fn every_select_key_path_counts_one_call_and_exactly_one_exit() {
            use crate::testkit::od::typed::*;
            fn delta(a: &OdSelectDiagSnapshot, b: &OdSelectDiagSnapshot) -> Vec<&'static str> {
                let mut v = Vec::new();
                for (name, x, y) in [
                    ("disarmed", a.bypass_disarmed, b.bypass_disarmed),
                    ("busy", a.bypass_busy, b.bypass_busy),
                    ("no_roster", a.bypass_no_roster, b.bypass_no_roster),
                    (
                        "not_car",
                        a.bypass_not_car_or_guard,
                        b.bypass_not_car_or_guard,
                    ),
                    ("non_commuter", a.bypass_non_commuter, b.bypass_non_commuter),
                    ("unclassified", a.bypass_unclassified, b.bypass_unclassified),
                    (
                        "no_group",
                        a.bypass_no_target_group,
                        b.bypass_no_target_group,
                    ),
                    ("unbound", a.bypass_unbound, b.bypass_unbound),
                    ("error", a.errors, b.errors),
                    ("decided", a.decided, b.decided),
                ] {
                    for _ in x..y {
                        v.push(name);
                    }
                }
                v
            }
            let check = |sh: &OdShared, want: &str, f: &dyn Fn()| {
                let a = sh.select_diag();
                f();
                let b = sh.select_diag();
                assert_eq!(b.sk_calls, a.sk_calls + 1, "{want}");
                assert_eq!(delta(&a, &b), vec![want]);
            };
            let (sh, mut w) = typed_built();
            // Disarmed: kill switch / not armed.
            check(&sh, "disarmed", &|| {
                assert_eq!(
                    before_select_key(&sh, true, &w.mem, &spawn(1)),
                    SpawnDecision::Bypassed
                );
            });
            // Busy.
            check(&sh, "busy", &|| {
                let _g = sh.state.lock().unwrap();
                assert_eq!(
                    before_select_key(&sh, false, &w.mem, &spawn(1)),
                    SpawnDecision::Bypassed
                );
            });
            // Not a car trip / redirect guard.
            let mut guarded = w.clone();
            guarded
                .mem
                .poke(crate::testkit::od::SIM + SIM_REDIRECT_GUARD_OFFSET, 1u8);
            check(&sh, "not_car", &|| {
                let _ = before_select_key(&sh, false, &guarded.mem, &spawn(1));
            });
            // Shopper (no commuter cargo).
            w.add_trip(30, H1, 3000, &[(crate::testkit::od::SHOPPER_ID, 1)]);
            check(&sh, "non_commuter", &|| {
                let _ = before_select_key(&sh, false, &w.mem, &spawn(30));
            });
            // Outbound commute cargo from a workplace: unclassified.
            w.set_rec_keys(31, &[K_JOB_A], 0);
            w.add_trip(31, J1, 3001, &OUT_W1);
            check(&sh, "unclassified", &|| {
                let _ = before_select_key(&sh, false, &w.mem, &spawn(31));
            });
            // `2677` trip: no target pool at all.
            w.set_rec_keys(32, &[K_RES_OTHER, K_EMPTY, K_FUNNEL], 0);
            w.add_trip(32, H1, 3002, &OUT_W1);
            check(&sh, "no_group", &|| {
                let _ = before_select_key(&sh, false, &w.mem, &spawn(32));
            });
            // A roster workplace without return bindings (J3: mixed only).
            w.set_rec_keys(33, &[K_RET_A, K_RET_B, K_FUNNEL], 0);
            w.add_trip(33, J3, 3003, &RET_W1);
            check(&sh, "unbound", &|| {
                let _ = before_select_key(&sh, false, &w.mem, &spawn(33));
            });
            // Engine data failing validation.
            check(&sh, "error", &|| {
                let empty = crate::memory::SparseMemory::new();
                assert_eq!(
                    before_select_key(&sh, false, &empty, &spawn(1)),
                    SpawnDecision::Error
                );
            });
            // Reached the controller.
            w.set_rec_keys(34, &[K_JOB_A, K_JOB_B, K_RES_FALLBACK, K_FUNNEL], 0);
            w.add_trip(34, H1, 3004, &OUT_W1);
            check(&sh, "decided", &|| {
                assert!(matches!(
                    before_select_key(&sh, false, &w.mem, &spawn(34)),
                    SpawnDecision::Pinned(_)
                ));
            });
            // No roster yet.
            let empty = OdShared::new();
            assert!(empty.configure(target(), small_cfg(OdMode::VanillaPlus)));
            empty.set_enabled(true);
            check(&empty, "no_roster", &|| {
                let _ = before_select_key(&empty, false, &w.mem, &spawn(34));
            });
            let d = sh.select_diag();
            assert_eq!(d.sk_calls, d.exits_total());
            assert!(d.unknown_role_keys == 0, "typed city classifies every key");
            // The bounded trace: commuter events only (no_group, unbound,
            // decided); guards, non-commuters and errors are only counted.
            let mut lines = Vec::new();
            assert_eq!(sh.drain_sk_trace(|t| lines.push(*t)), 3);
            assert_eq!(
                lines
                    .iter()
                    .map(|t| (t.trans_idx, t.exit))
                    .collect::<Vec<_>>(),
                vec![
                    (32, SkExit::NoTargetGroup),
                    (33, SkExit::Unbound),
                    (34, SkExit::Decided)
                ]
            );
            assert_eq!(
                lines[0].roles(),
                &[PoolRole::ResOnly, PoolRole::Empty, PoolRole::Other]
            );
            assert!(!lines[0].roles_stale, "304 is empty but has no free place");
            assert_eq!((lines[0].target_wp(), lines[0].detour_m), (None, u32::MAX));
            let dec = lines.iter().find(|t| t.trans_idx == 34).unwrap();
            assert_eq!((dec.exit, dec.src), (SkExit::Decided, H1));
            assert_eq!(dec.cands(), &[K_JOB_A, K_JOB_B, K_RES_FALLBACK, K_FUNNEL]);
            assert_eq!(
                dec.roles(),
                &[
                    PoolRole::JobOnly,
                    PoolRole::JobOnly,
                    PoolRole::ResOnly,
                    PoolRole::Other
                ]
            );
            assert!(dec.target_wp().is_some() && dec.detour_m != u32::MAX);
            assert_eq!(
                dec.cargo_flags, 0b0011_0011,
                "simworker + carw + legacy-managed id, tier W1"
            );
            assert!(matches!(dec.decision, SpawnDecision::Pinned(_)));
            assert_eq!(sh.drain_sk_trace(|_| {}), 0);
            // Bounded per roster build.
            for i in 0..40u32 {
                let _ = before_select_key(&sh, false, &w.mem, &spawn(30 + i % 4));
            }
            assert_eq!(sh.drain_sk_trace(|_| {}), SK_TRACE_LEN - 3);
        }

        /// Return-trip diagnostics: every call with a return marker or a
        /// roster-workplace origin lands in the second trace ring whatever
        /// its exit (unclassified included), and each unclassified call is
        /// bucketed by why; residence shoppers stay out of the ring.
        #[test]
        fn return_trace_ring_and_unclassified_breakdown() {
            use crate::testkit::od::typed::*;
            use crate::testkit::od::{CAR_IDS, MARKER_IDS};
            let (sh, mut w) = typed_built();
            let _ = sh.drain_sk_trace(|_| {});
            let _ = sh.drain_ret_trace(|_| {});
            let one_marker = [(CAR_IDS[0], 1), (MARKER_IDS[0], 1)];
            let car_only = [(CAR_IDS[0], 1)];
            const HOME_KEYS: [u32; 3] = [K_RET_A, K_RET_B, K_FUNNEL];
            const JOB_KEYS: [u32; 3] = [K_JOB_B, K_RET_A, K_FUNNEL];
            type Trip<'a> = (u32, u32, &'a [(u16, i32)], &'a [u32]);
            let trips: [Trip; 6] = [
                (40, J1, &OUT_W1, &JOB_KEYS),      // job -> job worker
                (41, J1, &one_marker, &HOME_KEYS), // workplace + carw + 1 marker
                (42, H1, &RET_W1, &HOME_KEYS),     // both markers from a residence
                (43, H1, &car_only, &HOME_KEYS),   // residence shopper with a car
                (44, J1, &RET_W1, &HOME_KEYS),     // a marker return trip
                (45, J1, &OUT_W1, &HOME_KEYS),     // §36.7 marker-less return trip
            ];
            for (idx, src, cargo, keys) in trips {
                w.set_rec_keys(idx, keys, 0);
                w.add_trip(idx, src, 4000 + idx, cargo);
                let _ = before_select_key(&sh, false, &w.mem, &spawn(idx));
            }
            let d = sh.select_diag();
            let u = sh.unclassified_diag();
            assert_eq!(
                u,
                UnclassifiedDiagSnapshot {
                    wp_with_worker: 1,
                    wp_car_partial_markers: 1,
                    wp_car_both_markers: 0,
                    other: 2,
                }
            );
            assert_eq!(u.total(), d.bypass_unclassified);
            let mut ret = Vec::new();
            assert_eq!(sh.drain_ret_trace(|t| ret.push(*t)), 5);
            let got: Vec<_> = ret.iter().map(|t| (t.trans_idx, t.src, t.exit)).collect();
            assert_eq!(
                &got[..3],
                &[
                    (40, J1, SkExit::Unclassified),
                    (41, J1, SkExit::Unclassified),
                    (42, H1, SkExit::Unclassified),
                ]
            );
            // The job-bound worker's line keeps the pools that say why.
            assert_eq!(ret[0].cands(), &JOB_KEYS);
            assert_eq!(ret[0].roles()[0], PoolRole::JobOnly);
            for (line, idx) in got[3..].iter().zip([44, 45]) {
                assert_eq!((line.0, line.1), (idx, J1));
                assert_ne!(line.2, SkExit::Unclassified, "a classified return");
            }
            assert_eq!(got[3].2, got[4].2, "marker and marker-less agree");
            assert_eq!(ret[1].cargo_flags & SK_CARGO_RETURN_MARKERS, 0b0100);
            assert_eq!(ret[2].cargo_flags & SK_CARGO_RETURN_MARKERS, 0b1100);
            assert_eq!(ret[0].cargo_flags & SK_CARGO_RETURN_MARKERS, 0);
            // The main ring still only keeps traced commuter exits.
            let mut main = Vec::new();
            sh.drain_sk_trace(|t| main.push(t.trans_idx));
            assert!(!main.iter().any(|i| (40..=43).contains(i)), "{main:?}");
            assert_eq!(sh.drain_ret_trace(|_| {}), 0);
            // Bounded per roster build.
            for i in 0..40u32 {
                let _ = before_select_key(&sh, false, &w.mem, &spawn(40 + i % 6));
            }
            assert_eq!(sh.drain_ret_trace(|_| {}), RET_TRACE_LEN - 5);
            // Reset with the select diagnostics.
            sh.sk_diag.reset();
            assert_eq!(sh.unclassified_diag(), UnclassifiedDiagSnapshot::default());
        }

        /// §36.7: the live evening commute has no return marker. A
        /// `simworkerw` + `carw` trip leaving a roster workplace is a
        /// return home only when its candidate pools list no job pool; a
        /// stale pool or mismatched tiers keep it vanilla.
        #[test]
        fn markerless_evening_commute_is_confirmed_by_its_pools() {
            use crate::testkit::od::typed::*;
            use crate::testkit::od::{CAR_IDS, OdWorld, WORKER_IDS};
            let (sh, mut w) = typed_built();
            let exits = |sh: &OdShared| {
                let d = sh.select_diag();
                (d.bypass_unclassified, d.bypass_no_target_group, d.decided)
            };
            let mut next = 50u32;
            let mut run = |w: &mut OdWorld, cargo: &[(u16, i32)], keys: &[u32]| {
                let idx = next;
                next += 1;
                w.set_rec_keys(idx, keys, 0);
                w.add_trip(idx, J1, 5000 + idx, cargo);
                let before = exits(&sh);
                let d = before_select_key(&sh, false, &w.mem, &spawn(idx));
                let after = exits(&sh);
                (
                    d,
                    (after.0 - before.0, after.1 - before.1, after.2 - before.2),
                )
            };
            const UNCLASSIFIED: (u64, u64, u64) = (1, 0, 0);
            // Home pools only: the evening commute, pinned to H1's waypoint
            // in the offered pool.
            let (d, e) = run(&mut w, &OUT_W1, &[K_RET_A, K_RET_B, K_FUNNEL]);
            assert!(
                matches!(d, SpawnDecision::Pinned(p) if p.is_return_trip && (p.dest_unit, p.target_wp) == (H1, H1_RET)),
                "{d:?}"
            );
            assert_eq!(e, (0, 0, 1));
            // A job pool (or the mixed one) among the candidates: job -> job.
            for keys in [
                &[K_JOB_B, K_RET_A, K_FUNNEL][..],
                &[K_RET_A, K_JOB_A],
                &[K_MIXED, K_RET_A],
            ] {
                let (d, e) = run(&mut w, &OUT_W1, keys);
                assert_eq!((d, e), (SpawnDecision::Bypassed, UNCLASSIFIED), "{keys:?}");
            }
            // Homebound cargo but no home pool offered: no target group.
            let (d, e) = run(&mut w, &OUT_W1, &[K_EMPTY, K_FUNNEL]);
            assert_eq!((d, e), (SpawnDecision::Bypassed, (0, 1, 0)));
            // `simworkerw1` in a `carw2` car: not the verified cargo.
            let odd = [(CAR_IDS[1], 1), (WORKER_IDS[0], 1)];
            let (d, e) = run(&mut w, &odd, &[K_RET_A, K_RET_B, K_FUNNEL]);
            assert_eq!((d, e), (SpawnDecision::Bypassed, UNCLASSIFIED));
            let stale = |sh: &OdShared| {
                sh.try_with_state(|st| st.ctrl.topology().roles_stale())
                    .unwrap()
            };
            assert!(!stale(&sh));
            // 304 had no waypoint at the build and has free places now: it
            // may be a job pool whose shift opened. Not confirmed, and the
            // roles are marked stale for a rebuild.
            w.mem.poke(OdWorld::pool_addr(slot(K_EMPTY)) + 0x30, 5i32);
            let (d, e) = run(&mut w, &OUT_W1, &[K_EMPTY, K_RET_A]);
            assert_eq!((d, e), (SpawnDecision::Bypassed, UNCLASSIFIED));
            assert!(stale(&sh));
            let s = sh.status(6, 0).unwrap();
            assert_eq!(
                ({ s.outbound_pinned }, { s.return_home_pinned }, {
                    s.errors
                }),
                (0, 1, 0)
            );
            assert_eq!(sh.unclassified_diag().wp_with_worker, 5);
        }

        /// §36.7: a live marker-less homebound trip seeds its return pool
        /// group at the roster build; a job-bound worker with the same
        /// cargo seeds nothing.
        #[test]
        fn markerless_homebound_trip_seeds_its_return_group() {
            use crate::testkit::od::typed::*;
            let (sh, mut w) = typed_city(false);
            w.set_rec_keys(1, &[K_JOB_A, K_JOB_B, K_RES_FALLBACK, K_FUNNEL], K_JOB_A);
            w.add_trip(1, H1, 900, &OUT_W1);
            w.set_rec_keys(2, &[K_RET_A, K_RET_B, K_FUNNEL], K_RET_A);
            w.add_trip(2, J1, 901, &OUT_W1);
            w.set_rec_keys(3, &[K_JOB_B, K_RET_B, K_FUNNEL], K_JOB_B);
            w.add_trip(3, J1, 902, &OUT_W1);
            let r = sh.maintain_roster(&w.mem, VEH).unwrap().unwrap();
            assert_eq!(
                (r.groups_out, r.groups_ret, r.groups_seeded),
                ([1, 0, 0], [1, 0, 0], 2),
                "{r:?}"
            );
            let group = sh
                .try_with_state(|st| {
                    st.ctrl
                        .topology()
                        .groups(TripDirection::ReturnHome, Wealth::W1)
                        .to_vec()
                })
                .unwrap();
            assert_eq!(group, vec![PoolGroup::from_keys(&[K_RET_A, K_RET_B])]);
            // The return bindings now target that group's home waypoints.
            w.set_rec_keys(10, &[K_RET_A, K_RET_B, K_FUNNEL], 0);
            w.add_trip(10, J1, 1000, &OUT_W1);
            let d = before_select_key(&sh, false, &w.mem, &spawn(10));
            assert!(
                matches!(d, SpawnDecision::Pinned(p) if p.is_return_trip && (p.dest_unit, p.target_wp, p.pool_key) == (H1, H1_RET, K_RET_A)),
                "{d:?}"
            );
        }

        /// P1-6: in-flight pins survive a roster rebuild (only a city
        /// reload clears them); new groups debounce the rebuild and only a
        /// `(direction, tier)` with roster units asks for one.
        #[test]
        fn pins_survive_rebuilds_and_new_groups_debounce_the_rebuild() {
            use crate::testkit::od::CAR_IDS;
            use crate::testkit::od::typed::*;
            let (sh, mut w) = typed_built();
            w.set_rec_keys(10, &[K_JOB_A, K_JOB_B, K_RES_FALLBACK, K_FUNNEL], 0);
            w.add_trip(10, H1, 1000, &OUT_W1);
            assert!(matches!(
                before_select_key(&sh, false, &w.mem, &spawn(10)),
                SpawnDecision::Pinned(_)
            ));
            // Forced rebuild: the pin stays.
            sh.try_with_state(|st| {
                for u in 40..56 {
                    st.ctrl.mark_unit_bulldozed(u);
                }
                st.roster_wait = 0;
            })
            .unwrap();
            assert!(matches!(sh.maintain_roster(&w.mem, VEH), Some(Ok(_))));
            assert_eq!(sh.active_od_pins(), 1, "pin survives the rebuild");
            assert_eq!({ sh.status(6, 0).unwrap().roster_builds }, 2);
            // A return group of a tier without roster units (W2): learned,
            // but no rebuild asked.
            let ret_w2 = [(CAR_IDS[1], 1), (MARKER_IDS[0], 1), (MARKER_IDS[1], 1)];
            w.set_rec_keys(20, &[K_RET_A, K_RET_B, K_FUNNEL], 0);
            w.add_trip(20, J1, 2000, &ret_w2);
            let _ = before_select_key(&sh, false, &w.mem, &spawn(20));
            let (dirty, w2) = sh
                .try_with_state(|st| {
                    let t = st.ctrl.topology();
                    (
                        t.is_dirty(),
                        t.groups(TripDirection::ReturnHome, Wealth::W2).len(),
                    )
                })
                .unwrap();
            assert_eq!((dirty, w2), (false, 1));
            // A W1 return group (roster units): debounced rebuild; a second
            // new group restarts the wait.
            w.set_rec_keys(21, &[K_RET_A, K_RET_B, K_FUNNEL], 0);
            w.add_trip(21, J1, 2001, &RET_W1);
            let _ = before_select_key(&sh, false, &w.mem, &spawn(21));
            for _ in 0..100 {
                assert!(sh.maintain_roster(&w.mem, VEH).is_none());
            }
            w.set_rec_keys(22, &[K_RET_A, K_FUNNEL], 0);
            w.add_trip(22, J1, 2002, &RET_W1);
            let _ = before_select_key(&sh, false, &w.mem, &spawn(22));
            let mut calls = 0u32;
            loop {
                calls += 1;
                assert!(calls <= ROSTER_GROUP_REBUILD_TICKS + 1, "no rebuild");
                if let Some(r) = sh.maintain_roster(&w.mem, VEH) {
                    assert!(r.is_ok());
                    break;
                }
            }
            assert_eq!(calls, ROSTER_GROUP_REBUILD_TICKS + 1, "restarted wait");
            // The outbound pin and both W1 return pins survived it.
            assert_eq!(sh.active_od_pins(), 3);
            // City reload clears pins.
            sh.try_with_state(|st| st.ctrl.on_city_reload()).unwrap();
            assert_eq!(sh.active_od_pins(), 0);
        }

        /// Stage 1c Riverbend (05:48 -> 06:00): a roster built before the
        /// morning shift opens sees job pool `921` with no waypoint
        /// (`Empty`, not `Other`). A `2677` trip offered only home pools and
        /// the `1049` funnel (`Other`) never marks the roles stale; once
        /// GlassBox lists `921`'s workplace waypoints and it has free
        /// places, the first outbound commuter offered it (no target group
        /// yet) marks them stale, the roster rebuilds after the short
        /// debounce (live pins kept), `921` becomes `JobOnly` and the next
        /// commuter pins. Stale rebuilds are rate-limited and back off.
        #[test]
        fn morning_shift_opening_marks_roles_stale_and_rebuilds_the_roster() {
            use crate::testkit::od::typed::*;
            let (sh, mut w) = typed_city(false);
            // 05:48: J2's workplace stop in 921 is not listed yet.
            w.set_stop_count(slot(K_JOB_B), 2, 0, 0);
            let r = sh.maintain_roster(&w.mem, VEH).unwrap().unwrap();
            assert_eq!(
                r.pool_roles,
                PoolRoleCounts {
                    job_only: 1,
                    res_only: 4,
                    mixed: 1,
                    other: 1,
                    empty: 2
                },
                "{r:?}"
            );
            assert_eq!((r.roles_stale_hits, r.roles_stale_rebuilds), (0, 0));
            let roles = |sh: &OdShared| {
                sh.try_with_state(|st| {
                    let t = st.ctrl.topology();
                    (t.role(K_JOB_B), t.role(K_FUNNEL), t.roles_stale())
                })
                .unwrap()
            };
            assert_eq!(roles(&sh), (PoolRole::Empty, PoolRole::Other, false));
            // A `2677` trip [912, 1049] and one with the (full) empty 304:
            // no target group, roles NOT stale (1049 is Other, 304 has no
            // free place).
            for (idx, keys) in [
                (2u32, &[K_RES_OTHER, K_FUNNEL][..]),
                (3, &[K_RES_OTHER, K_EMPTY, K_FUNNEL][..]),
            ] {
                w.set_rec_keys(idx, keys, keys[0]);
                w.add_trip(idx, H1, 900 + idx, &OUT_W1);
                assert_eq!(
                    before_select_key(&sh, false, &w.mem, &spawn(idx)),
                    SpawnDecision::Bypassed
                );
                assert!(!roles(&sh).2, "trip {idx}");
            }
            // 06:00: the shift opens (921 lists J2's workplace waypoint and
            // has free places); a morning commuter offered [921, 591, 1049].
            w.set_stop_count(slot(K_JOB_B), 2, 0, 1);
            let before = sh.select_diag().bypass_no_target_group;
            w.set_rec_keys(10, &[K_JOB_B, K_RES_FALLBACK, K_FUNNEL], 0);
            w.add_trip(10, H1, 1000, &OUT_W1);
            assert_eq!(
                before_select_key(&sh, false, &w.mem, &spawn(10)),
                SpawnDecision::Bypassed
            );
            assert_eq!(sh.select_diag().bypass_no_target_group, before + 1);
            assert_eq!(roles(&sh), (PoolRole::Empty, PoolRole::Other, true));
            let mut lines = Vec::new();
            sh.drain_sk_trace(|t| lines.push(*t));
            let t = lines.iter().find(|t| t.trans_idx == 10).unwrap();
            assert_eq!(t.exit, SkExit::NoTargetGroup);
            assert!(t.roles_stale);
            assert_eq!(
                t.roles(),
                &[PoolRole::Empty, PoolRole::ResOnly, PoolRole::Other]
            );
            assert!(
                lines
                    .iter()
                    .filter(|t| t.trans_idx != 10)
                    .all(|t| !t.roles_stale)
            );
            // Debounced rebuild within ROSTER_STALE_REBUILD_TICKS (not the
            // 4096-tick dirty interval), keeping live pins.
            let mut calls = 0u32;
            let r2 = loop {
                calls += 1;
                assert!(calls <= ROSTER_STALE_REBUILD_TICKS + 1, "no rebuild");
                if let Some(r) = sh.maintain_roster(&w.mem, VEH) {
                    break r.unwrap();
                }
            };
            assert_eq!(calls, ROSTER_STALE_REBUILD_TICKS + 1);
            assert_eq!(r2.pool_roles.job_only, 2, "{r2:?}");
            assert_eq!(r2.pool_roles.empty, 1, "only 304 stays empty");
            assert_eq!((r2.roles_stale_hits, r2.roles_stale_rebuilds), (1, 1));
            assert_eq!(roles(&sh), (PoolRole::JobOnly, PoolRole::Other, false));
            // The next morning commuter offered [921, 591, 1049] pins.
            w.set_rec_keys(11, &[K_JOB_B, K_RES_FALLBACK, K_FUNNEL], 0);
            w.add_trip(11, H1, 1001, &OUT_W1);
            let d = before_select_key(&sh, false, &w.mem, &spawn(11));
            assert!(
                matches!(d, SpawnDecision::Pinned(p) if (p.dest_unit, p.target_wp) == (J2, J2_JOB)),
                "{d:?}"
            );
            assert_eq!(sh.active_od_pins(), 1);
            // Rate limit: a pool that stays empty while reporting free
            // places re-marks the roles, but the next stale rebuild waits
            // ROSTER_STALE_MIN_INTERVAL_TICKS; a rebuild that changes no
            // role doubles the interval.
            w.mem.poke(OdWorld::pool_addr(slot(K_EMPTY)) + 0x30, 5i32);
            let mut stale_rebuild = |idx: u32, max: u32| {
                w.set_rec_keys(idx, &[K_EMPTY, K_FUNNEL], 0);
                w.add_trip(idx, H1, 1100 + idx, &OUT_W1);
                let _ = before_select_key(&sh, false, &w.mem, &spawn(idx));
                assert!(roles(&sh).2);
                let mut calls = 0u32;
                loop {
                    calls += 1;
                    assert!(calls <= max, "no rebuild within {max}");
                    if let Some(r) = sh.maintain_roster(&w.mem, VEH) {
                        return (calls, r.unwrap());
                    }
                }
            };
            let (calls, r3) = stale_rebuild(20, ROSTER_STALE_MIN_INTERVAL_TICKS);
            assert!(
                calls >= ROSTER_STALE_MIN_INTERVAL_TICKS - ROSTER_STALE_REBUILD_TICKS - 1,
                "rate-limited: {calls}"
            );
            assert_eq!(r3.pool_roles, r2.pool_roles, "nothing changed");
            assert_eq!(r3.roles_stale_rebuilds, 2);
            let (calls, r4) = stale_rebuild(21, 2 * ROSTER_STALE_MIN_INTERVAL_TICKS);
            assert!(
                calls >= 2 * ROSTER_STALE_MIN_INTERVAL_TICKS - 1,
                "backed off: {calls}"
            );
            assert_eq!(r4.roles_stale_rebuilds, 3);
            // The pin survived every rebuild.
            assert_eq!(sh.active_od_pins(), 1);
        }

        /// §36.8: a commuter from an unbound residence that is offered a
        /// known job pool next to a pool that was empty at the build and is
        /// open now marks the roles stale. It used to leave at `Unbound`
        /// unchecked, so a thin roster never learned the pools that would
        /// have thickened it.
        #[test]
        fn unbound_commuter_offered_a_stale_pool_marks_roles_stale() {
            use crate::testkit::od::typed::*;
            let (sh, mut w) = typed_city(false);
            // 05:48: J2's workplace stop in 921 is not listed yet.
            w.set_stop_count(slot(K_JOB_B), 2, 0, 0);
            let r = sh.maintain_roster(&w.mem, VEH).unwrap().unwrap();
            assert_eq!(r.trigger, RosterTrigger::First);
            let stale = |sh: &OdShared| {
                sh.try_with_state(|st| st.ctrl.topology().roles_stale())
                    .unwrap()
            };
            assert!(!stale(&sh));
            // H2 has W2 workers and the city has no W2 job: never bound.
            // Its commuter is offered the known job pool 198 and 921.
            w.set_rec_keys(10, &[K_JOB_A, K_JOB_B, K_FUNNEL], 0);
            w.add_trip(10, H2, 1000, &OUT_W2);
            let before = sh.select_diag().bypass_unbound;
            assert_eq!(
                before_select_key(&sh, false, &w.mem, &spawn(10)),
                SpawnDecision::Bypassed
            );
            assert_eq!(sh.select_diag().bypass_unbound, before + 1);
            assert!(stale(&sh), "921 was empty at the build and is open now");
            // 06:00: the stale rebuild sees 921's workplace waypoint.
            w.set_stop_count(slot(K_JOB_B), 2, 0, 1);
            let mut calls = 0u32;
            let r2 = loop {
                calls += 1;
                assert!(calls <= ROSTER_STALE_REBUILD_TICKS + 1, "no rebuild");
                if let Some(r) = sh.maintain_roster(&w.mem, VEH) {
                    break r.unwrap();
                }
            };
            assert_eq!(
                (r2.trigger, r2.roles_stale_hits),
                (RosterTrigger::StaleRoles, 1)
            );
            assert_eq!(r2.pool_roles.job_only, r.pool_roles.job_only + 1);
            assert!(r2.outbound > r.outbound, "J2 is bound now: {r2:?}");
            assert!(!stale(&sh));
        }

        /// §36.8: a built roster is refreshed every
        /// [`ROSTER_REFRESH_GAME_MINUTES`] game minutes whatever the
        /// triggers say, cutting the idle wait after a build but never the
        /// retry wait after a failed build.
        #[test]
        fn roster_refreshes_every_game_hour_and_never_cuts_a_retry_wait() {
            use crate::testkit::od::SIM;
            let (sh, mut w) = typed_built();
            let l = target().layout;
            let clock = SIM + l.sim_game_minutes_offset;
            let first = sh.try_with_state(|st| st.last_roster).unwrap();
            assert_eq!(
                (first.trigger, first.game_minute),
                (RosterTrigger::First, Some(0))
            );
            // Nothing is dirty and less than an hour passed: no build.
            w.mem.poke(clock, ROSTER_REFRESH_GAME_MINUTES - 1);
            for _ in 0..8 {
                assert!(sh.maintain_roster(&w.mem, VEH).is_none());
            }
            // One game hour: refreshed at once (the idle wait after a build
            // is ROSTER_MIN_INTERVAL_TICKS), same roster.
            w.mem.poke(clock, ROSTER_REFRESH_GAME_MINUTES);
            let r = sh.maintain_roster(&w.mem, VEH).unwrap().unwrap();
            assert_eq!(
                (r.trigger, r.game_minute),
                (RosterTrigger::Refresh, Some(ROSTER_REFRESH_GAME_MINUTES))
            );
            assert_eq!(
                (r.outbound, r.returns, r.matched_workers),
                (first.outbound, first.returns, first.matched_workers)
            );
            for _ in 0..8 {
                assert!(sh.maintain_roster(&w.mem, VEH).is_none());
            }
            // The next refresh fails (unreadable pool key map): retried
            // after ROSTER_RETRY_TICKS, not on every tick.
            w.mem.poke(clock, 2 * ROSTER_REFRESH_GAME_MINUTES + 5);
            let km = VEH + l.vehicle_pool_keymap_offset;
            let begin = w.mem.read_pod::<u32>(km).unwrap();
            w.mem.poke(km, 0u32);
            assert!(matches!(sh.maintain_roster(&w.mem, VEH), Some(Err(_))));
            for _ in 0..ROSTER_RETRY_TICKS {
                assert!(sh.maintain_roster(&w.mem, VEH).is_none(), "retry wait");
            }
            assert!(matches!(sh.maintain_roster(&w.mem, VEH), Some(Err(_))));
            w.mem.poke(km, begin);
            let mut calls = 0u32;
            let r = loop {
                calls += 1;
                assert!(calls <= ROSTER_RETRY_TICKS + 1, "no retry");
                if let Some(r) = sh.maintain_roster(&w.mem, VEH) {
                    break r.unwrap();
                }
            };
            assert_eq!(calls, ROSTER_RETRY_TICKS + 1);
            assert_eq!(
                (r.trigger, r.game_minute),
                (
                    RosterTrigger::Refresh,
                    Some(2 * ROSTER_REFRESH_GAME_MINUTES + 5)
                )
            );
            // A reloaded city starts over.
            assert!(
                sh.try_with_state(|st| st.last_build_minute.is_some() && !st.build_failed)
                    .unwrap()
            );
        }

        /// P1-6: pool roles come from every mapped waypoint's owner
        /// (`wp + 4`), not only from a unit's own (truncated) list.
        #[test]
        fn pool_roles_count_every_mapped_waypoint_owner() {
            use crate::testkit::od::typed::*;
            let (sh, mut w) = typed_city(false);
            // A second funnel stop owned by J1 that J1's own waypoint list
            // (`unit + 0x36c`) does not carry.
            w.add_stop(K_FUNNEL, slot(K_FUNNEL), 5, 1, 302, J1);
            w.set_waypoint(302, 8, 1);
            let r = sh.maintain_roster(&w.mem, VEH).unwrap().unwrap();
            assert_eq!(
                r.pool_roles,
                PoolRoleCounts {
                    job_only: 3,
                    res_only: 4,
                    mixed: 1,
                    other: 0,
                    empty: 1
                },
                "the funnel is a job pool now: {r:?}"
            );
        }

        /// P1-7: with no pin anywhere the hysteresis / stop-line adapter
        /// never touches the state lock.
        #[test]
        fn pinned_costs_without_pins_never_takes_the_lock() {
            let (sh, w) = armed();
            assert_eq!(sh.active_od_pins(), 0);
            let _held = sh.state.lock().unwrap();
            let mut costs = [0.0f32; 4];
            assert_eq!(
                OdSteer {
                    shared: &sh,
                    mem: &w.mem,
                    tripped: false,
                }
                .pinned_costs(VEH, 7, 0, &[2, 1, -1, -1], 2, 2, &mut costs),
                PinnedCosts::NotPinned
            );
            assert_eq!(
                before_scan_stop(&sh, false, &w.mem, &scan(7, WP_NEAR)),
                ReserveDecision::PassThroughVanilla
            );
            assert_eq!(
                pinned_next_hop(&sh, false, &w.mem, VEH, 7, 0),
                SteerDecision::PassThroughVanilla
            );
        }

        // -- Stage 2 forensic fixes ----------------------------------------

        /// `[rec92 + 0x30]` of trip `idx` (what vanilla `SelectKey` took).
        fn set_rec_pool(w: &mut OdWorld, idx: u32, key: u32) {
            let l = target().layout;
            w.mem.poke(
                crate::testkit::od::RECS + idx * l.rec92_stride + l.rec92_pool_key_offset,
                key,
            );
        }

        /// Typed-city trip `idx` (created at `tick`) pinned through the live
        /// `SelectKey` wrappers; vanilla `SelectKey` "succeeded" and took the
        /// promoted serving pool (`rec92 + 0x30`).
        fn typed_pinned(sh: &OdShared, w: &mut OdWorld, idx: u32, tick: u32) -> TripPin {
            use crate::testkit::od::typed::*;
            w.set_rec_keys(idx, &[K_JOB_A, K_JOB_B, K_RES_FALLBACK, K_FUNNEL], K_JOB_A);
            w.add_trip(idx, H1, tick, &OUT_W1);
            let (d, undo) = before_select_key_mut(sh, false, &mut w.mem, &spawn(idx));
            let SpawnDecision::Pinned(pin) = d else {
                panic!("trip {idx} must be pinned, got {d:?}");
            };
            assert!(!after_select_key(sh, &mut w.mem, &undo, 1).pin_cancelled);
            assert!(
                pin.pool_key == K_JOB_A || pin.pool_key == K_JOB_B,
                "served job pool recorded on the pin: {pin:?}"
            );
            set_rec_pool(w, idx, pin.pool_key);
            pin
        }

        /// `(best, worse)` first hops from he 6 (`n3 -> n0`) toward `pin`'s
        /// job: he 0 (`n0 -> n1`) for J1 (he 2), he 8 (`n0 -> n2`) for J2
        /// (he 4).
        fn hops(pin: &TripPin) -> (i32, i32) {
            if pin.target_link_end == 2 {
                (0, 8)
            } else {
                assert_eq!(pin.target_link_end, 4);
                (8, 0)
            }
        }

        /// `FillSlot(slot) -> PickNext` of typed trip `idx` arriving on he 6
        /// with vanilla's choice `vanilla` (candidates he 0 / he 8).
        fn typed_pick(
            sh: &OdShared,
            w: &mut OdWorld,
            idx: u32,
            vanilla: i32,
            slot: u32,
        ) -> PickDecision {
            let pool = OdWorld::pool_addr(0);
            for he in [0, 8] {
                w.set_pool_g(0, he, 50.0);
            }
            let (frame, u_flag) = w.pick_frame(idx, slot, pool);
            let call = PickNextCall {
                veh: VEH,
                esi: OdWorld::agent(idx),
                frame,
                pool,
                u_flag,
                link: 3,
                dir: 0,
                vanilla,
            };
            after_pick_next(sh, false, &w.mem, &mut Cands([0, 8, 7, -1], 3), &call)
        }

        fn costs_of(sh: &OdShared, w: &OdWorld, idx: u32, committed: i32) -> PinnedCosts {
            let mut costs = [0.0f32; 4];
            OdSteer {
                shared: sh,
                mem: &w.mem,
                tripped: false,
            }
            .pinned_costs(VEH, idx, 6, &[0, 8, -1, -1], 2, committed, &mut costs)
        }

        /// Fix 1: a trip the engine re-targets mid-way (19:00 shift close
        /// `59 -> 1049`, `DoRedirect`: `rec92 + 0x30` leaves the pin's
        /// serving pool) drops its pin at the very next use in
        /// `after_pick_next`, `before_scan_stop` and `pinned_costs`.
        #[test]
        fn retargeted_trip_drops_pin() {
            use crate::testkit::od::typed::*;
            let (sh, mut w) = typed_built();
            // (a) PickNext: steered while the pool holds, vanilla after.
            let pin = typed_pinned(&sh, &mut w, 30, 3000);
            let (best, worse) = hops(&pin);
            assert_eq!(
                typed_pick(&sh, &mut w, 30, worse, 1),
                PickDecision::Override(best)
            );
            assert_eq!(sh.active_od_pins(), 1);
            set_rec_pool(&mut w, 30, K_FUNNEL);
            assert_eq!(typed_pick(&sh, &mut w, 30, worse, 1), PickDecision::Vanilla);
            assert_eq!(sh.active_od_pins(), 0, "re-targeted pin dropped");
            // (b) ScanStop: filtering while the pool holds, vanilla after.
            let pin = typed_pinned(&sh, &mut w, 31, 3100);
            let other = if pin.target_wp == J1_JOB {
                J2_JOB
            } else {
                J1_JOB
            };
            assert_eq!(
                before_scan_stop(&sh, false, &w.mem, &scan(31, other)),
                ReserveDecision::RejectOtherStop
            );
            set_rec_pool(&mut w, 31, K_FUNNEL);
            assert_eq!(
                before_scan_stop(&sh, false, &w.mem, &scan(31, other)),
                ReserveDecision::PassThroughVanilla
            );
            assert_eq!(sh.active_od_pins(), 0);
            // (c) H_i / stop-line costs: target field, then pool `g`.
            let pin = typed_pinned(&sh, &mut w, 32, 3200);
            let (_, worse) = hops(&pin);
            assert!(matches!(
                costs_of(&sh, &w, 32, worse),
                PinnedCosts::Steered { .. }
            ));
            set_rec_pool(&mut w, 32, K_MIXED);
            assert_eq!(costs_of(&sh, &w, 32, worse), PinnedCosts::NotPinned);
            assert_eq!(sh.active_od_pins(), 0);
            let s = sh.stats_snapshot();
            assert_eq!(s.retarget_drops, 3);
            assert!(s.stale_or_unmapped >= 3);
            assert_eq!(s.errors, 0);
        }

        /// A `PickNext` memory view that counts every read.
        struct CountingMem<'a> {
            inner: &'a crate::memory::SparseMemory,
            reads: core::cell::Cell<u32>,
        }
        impl EngineMemory for CountingMem<'_> {
            fn read_bytes(&self, addr: u32, out: &mut [u8]) -> bool {
                self.reads.set(self.reads.get() + 1);
                self.inner.read_bytes(addr, out)
            }
            fn write_bytes(&mut self, _addr: u32, _data: &[u8]) -> bool {
                false
            }
        }

        /// Fix 1: the main-thread sweep clears pins of finished (freed),
        /// recycled (new `trans + 0xc0`) and re-targeted trips and frees
        /// stale bus slots, so `active_od_pins` / `active_bus_slots` return
        /// to `0` and `PickNext` is lock-free and read-free again.
        #[test]
        fn main_thread_sweep_clears_finished_pins_and_restores_fast_path() {
            use crate::testkit::od::typed::*;
            let (sh, mut w) = typed_built();
            for (i, idx) in [40u32, 41, 42, 43].into_iter().enumerate() {
                typed_pinned(&sh, &mut w, idx, 4000 + i as u32);
            }
            assert_eq!(sh.active_od_pins(), 4);
            // A bus slot whose transaction never existed (stamp mismatch).
            sh.try_with_state(|st| {
                st.bus.pin(BusPin {
                    trans_idx: 44,
                    stamp: 4400,
                    target_wp: J1_JOB,
                    target_link_end: 2,
                    pool_key: K_JOB_A,
                    from_wp: J2_JOB,
                    reject_links: 0,
                    total_rejects: 0,
                    last_link: i32::MIN,
                    stuck_skips: 0,
                });
            })
            .unwrap();
            assert_eq!(sh.active_bus_slots(), 1);
            // The first call sweeps at once: every pin is live, the bus slot
            // is not.
            assert_eq!(sh.sweep_pins(&w.mem, VEH), Some((0, 1)));
            assert_eq!((sh.active_od_pins(), sh.active_bus_slots()), (4, 0));
            // 40 finished (slot freed), 41 recycled, 42 re-targeted.
            w.free_slot(40);
            w.add_trip(41, H1, 9999, &OUT_W1);
            set_rec_pool(&mut w, 42, K_FUNNEL);
            let sweep = |sh: &OdShared, w: &OdWorld| {
                for _ in 0..PIN_SWEEP_TICKS - 1 {
                    assert_eq!(sh.sweep_pins(&w.mem, VEH), None, "waits");
                }
                sh.sweep_pins(&w.mem, VEH)
            };
            assert_eq!(sweep(&sh, &w), Some((3, 0)));
            assert_eq!(sh.active_od_pins(), 1, "43 is still on its way");
            w.free_slot(43);
            assert_eq!(sweep(&sh, &w), Some((1, 0)));
            assert_eq!((sh.active_od_pins(), sh.active_bus_slots()), (0, 0));
            assert_eq!(sh.stats_snapshot().sweep_clears, 4);
            // Fast path restored: no pin, no bus slot -> PickNext returns
            // vanilla without one memory read and without the state lock
            // (held here), even on garbage frame data.
            let m = CountingMem {
                inner: &w.mem,
                reads: core::cell::Cell::new(0),
            };
            let _held = sh.state.lock().unwrap();
            let call = PickNextCall {
                veh: VEH,
                esi: 0x0bad_0000,
                frame: 0x0bad_0000,
                pool: 0x0bad_0000,
                u_flag: 0x0bad_0000,
                link: 3,
                dir: 0,
                vanilla: 0,
            };
            assert_eq!(
                after_pick_next(&sh, false, &m, &mut Cands([0, 8, 7, -1], 3), &call),
                PickDecision::Vanilla
            );
            assert_eq!(m.reads.get(), 0, "zero memory reads on the fast path");
        }

        /// Standstill thresholds on `+0x184` (continuous stopped time):
        /// fresh spawn (0 s) and a short red light (5 s) stay steered; a
        /// normal red light (15 s) gets vanilla's escape with the pin KEPT;
        /// a prolonged jam (25 s) gets vanilla's escape and the pin DROPPED.
        #[test]
        fn standstill_thresholds_steer_skip_or_drop_the_pin() {
            let (sh, mut w) = typed_built();
            let pin = typed_pinned(&sh, &mut w, 50, 5000);
            let (best, worse) = hops(&pin);
            for (elapsed, name) in [(0.0f32, "fresh spawn"), (5.0, "short red light")] {
                w.set_motion(50, 0.0, 5.0);
                w.set_stopped_elapsed(50, elapsed);
                assert_eq!(
                    typed_pick(&sh, &mut w, 50, worse, 1),
                    PickDecision::Override(best),
                    "{name}: steered"
                );
            }
            assert_eq!(sh.stats_snapshot().stuck_skips, 0);
            // Normal red light: 15 s standstill on the re-arm, and the
            // expired timer of the same standstill: vanilla, pin kept.
            w.set_motion(50, 0.0, 5.0);
            w.set_stopped_elapsed(50, 15.0);
            assert_eq!(typed_pick(&sh, &mut w, 50, worse, 1), PickDecision::Vanilla);
            w.set_motion(50, 0.0, 0.0);
            w.set_stopped_elapsed(50, 24.9);
            assert_eq!(typed_pick(&sh, &mut w, 50, worse, 1), PickDecision::Vanilla);
            assert_eq!(sh.active_od_pins(), 1, "normal red light keeps the pin");
            assert_eq!(sh.stats_snapshot().stuck_drops, 0);
            // Prolonged jam: 25 s standstill drops the pin at once, even
            // from a later slot of the re-plan.
            w.set_motion(50, 0.0, 5.0);
            w.set_stopped_elapsed(50, 25.0);
            assert_eq!(typed_pick(&sh, &mut w, 50, worse, 2), PickDecision::Vanilla);
            assert_eq!(sh.active_od_pins(), 0, "prolonged jam drops the pin");
            let s = sh.stats_snapshot();
            assert_eq!((s.stuck_skips, s.stuck_drops), (3, 1));
        }

        /// The pure standstill classifier, every branch.
        #[test]
        fn classify_stuck_covers_every_reading() {
            use StuckState::{DropPin, None as Steer, SkipOnly};
            let rearm = 5.0f32.to_bits();
            let c = |speed: f32, timer: f32, elapsed: f32| {
                classify_stuck(Some(speed), Some(timer), Some(elapsed), rearm)
            };
            assert_eq!(STUCK_SKIP_ELAPSED_S, 10.0);
            assert_eq!(STUCK_DROP_ELAPSED_S, 25.0);
            assert_eq!(MAX_PIN_STUCK_SKIPS, 5);
            // Moving: steered whatever the timer / standstill.
            for (t, e) in [(5.0, 100.0), (0.0, 100.0), (2.5, 0.0)] {
                assert_eq!(c(10.0, t, e), Steer);
            }
            // Mid-countdown: steered.
            assert_eq!(c(0.0, 2.5, 40.0), Steer);
            assert_eq!(c(0.0, 4.999, 40.0), Steer);
            // Re-arm (5.0): by standstill.
            for (e, want) in [
                (0.0, Steer),
                (5.0, Steer),
                (9.99, Steer),
                (10.0, SkipOnly),
                (15.0, SkipOnly),
                (24.99, SkipOnly),
                (25.0, DropPin),
                (60.0, DropPin),
            ] {
                assert_eq!(c(0.0, 5.0, e), want, "re-arm, standstill {e}");
                assert_eq!(c(1.0, 5.0, e), want, "speed 1.0 is stopped");
            }
            // Expired: skip below 25 s, drop at / above.
            for (t, e, want) in [
                (0.0, 0.0, SkipOnly),
                (-0.1, 5.0, SkipOnly),
                (f32::NAN, 24.9, SkipOnly),
                (0.0, 25.0, DropPin),
                (-3.0, 90.0, DropPin),
            ] {
                assert_eq!(c(0.0, t, e), want, "expired {t} {e}");
            }
            // Unreadable / NaN fail open to vanilla, pin kept.
            assert_eq!(classify_stuck(None, None, None, rearm), SkipOnly);
            assert_eq!(classify_stuck(Some(0.0), None, Some(30.0), rearm), SkipOnly);
            assert_eq!(classify_stuck(Some(0.0), Some(5.0), None, rearm), SkipOnly);
            assert_eq!(c(0.0, 5.0, f32::NAN), SkipOnly);
            assert_eq!(c(f32::NAN, 2.5, 0.0), Steer, "NaN speed mid-countdown");
            // Re-plan slots: only `idx == 1` counts.
            assert_eq!(Steer.replan(1), None);
            assert_eq!(
                SkipOnly.replan(1),
                Some(StuckReplan {
                    count: true,
                    drop: false
                })
            );
            assert_eq!(
                DropPin.replan(2),
                Some(StuckReplan {
                    count: false,
                    drop: true
                })
            );
        }

        /// Fix 2: a pinned car in a stuck / stop-line re-plan of a medium
        /// standstill is never overridden; MAX_PIN_STUCK_SKIPS (5)
        /// consecutive stuck re-plans drop the pin. A stopped car
        /// mid-countdown (red light) and a moving car are still steered.
        #[test]
        fn stuck_stopped_vehicle_replan_is_not_overridden() {
            let (sh, mut w) = typed_built();
            let pin = typed_pinned(&sh, &mut w, 50, 5000);
            let (best, worse) = hops(&pin);
            // Waiting at a red light (timer counting down): steered.
            w.set_motion(50, 0.0, 2.5);
            assert_eq!(
                typed_pick(&sh, &mut w, 50, worse, 1),
                PickDecision::Override(best)
            );
            // Fresh spawn (speed 0, timer 5.0, stopped elapsed +0x184 == 0.0):
            // must stay steered (not mistaken for a stuck re-arm).
            w.set_motion(50, 0.0, 5.0);
            w.set_stopped_elapsed(50, 0.0);
            assert_eq!(
                typed_pick(&sh, &mut w, 50, worse, 1),
                PickDecision::Override(best)
            );
            // Stuck block re-plan (timer re-armed to 5.0, +0x184 == 15.0): vanilla.
            w.set_motion(50, 0.0, 5.0);
            assert_eq!(typed_pick(&sh, &mut w, 50, worse, 1), PickDecision::Vanilla);
            // Timer expired, a later slot of the same re-plan: vanilla,
            // not counted as another re-plan.
            w.set_motion(50, 0.5, 0.0);
            assert_eq!(typed_pick(&sh, &mut w, 50, worse, 2), PickDecision::Vanilla);
            assert_eq!(sh.active_od_pins(), 1, "still pinned");
            // Moving again: the stuck count restarts, steering resumes.
            w.set_motion(50, 10.0, 5.0);
            assert_eq!(
                typed_pick(&sh, &mut w, 50, worse, 1),
                PickDecision::Override(best)
            );
            // Jammed: MAX_PIN_STUCK_SKIPS (5) consecutive stuck re-plans
            // drop it, even below the 25 s standstill drop.
            w.set_motion(50, 0.0, 5.0);
            for n in 1..=MAX_PIN_STUCK_SKIPS {
                assert_eq!(typed_pick(&sh, &mut w, 50, worse, 1), PickDecision::Vanilla);
                let want = u32::from(n < MAX_PIN_STUCK_SKIPS);
                assert_eq!(sh.active_od_pins(), want, "after {n} stuck re-plans");
            }
            assert_eq!(sh.active_od_pins(), 0, "jammed pin failed open");
            let s = sh.stats_snapshot();
            assert_eq!(
                (s.stuck_skips, s.stuck_drops),
                (2 + u64::from(MAX_PIN_STUCK_SKIPS), 1)
            );
        }

        /// Fix 2: a busy (or poisoned) OD state lock fails open to v4.2b
        /// hysteresis on pool `g` (`NotPinned`), never `PinnedNoField`
        /// (which would silently disable hysteresis for every car), and is
        /// counted.
        #[test]
        fn busy_od_lock_fails_open_to_v42b_hysteresis() {
            let (sh, w) = armed();
            assert!(matches!(
                before_select_key(&sh, false, &w.mem, &SPAWN7),
                SpawnDecision::Pinned(_)
            ));
            let mut costs = [0.0f32; 4];
            let mut steer = OdSteer {
                shared: &sh,
                mem: &w.mem,
                tripped: false,
            };
            assert!(matches!(
                steer.pinned_costs(VEH, 7, 0, &[2, 1, -1, -1], 2, 2, &mut costs),
                PinnedCosts::Steered { .. }
            ));
            {
                let _held = sh.state.lock().unwrap();
                assert_eq!(
                    steer.pinned_costs(VEH, 7, 0, &[2, 1, -1, -1], 2, 2, &mut costs),
                    PinnedCosts::NotPinned
                );
            }
            assert_eq!(sh.stats_snapshot().steer_busy, 1);
            // Poisoned (a hook panicked while holding it): same fail-open.
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _g = sh.state.lock().unwrap();
                panic!("poison the OD state lock");
            }));
            assert!(sh.state.is_poisoned());
            assert_eq!(
                steer.pinned_costs(VEH, 7, 0, &[2, 1, -1, -1], 2, 2, &mut costs),
                PinnedCosts::NotPinned
            );
            assert_eq!(sh.stats_snapshot().steer_busy, 2);
        }

        /// Fix 5: a rebuild while the job shift is closed (job pools list no
        /// waypoint, `jobsw` amount 0) keeps the job pools' roles, the
        /// workplaces (sized on capacity) and their bindings; a city reload
        /// forgets them.
        #[test]
        fn roster_preserves_roles_and_return_bindings_across_shift_close_rebuild() {
            use crate::testkit::od::typed::*;
            let (sh, mut w) = typed_built();
            let snapshot = |sh: &OdShared| {
                sh.try_with_state(|st| {
                    let a = st.ctrl.assignments();
                    let key = |b: &PersistentBinding| (b.dest_unit, b.target_wp, b.pool_key);
                    let mut out: Vec<_> = a.outbound_for(H1).iter().map(key).collect();
                    let mut ret: Vec<_> = [J1, J2]
                        .iter()
                        .flat_map(|&j| a.return_for(j).iter().map(move |b| (j, key(b))))
                        .collect();
                    out.sort_unstable();
                    ret.sort_unstable();
                    let t = st.ctrl.topology();
                    (out, ret, [t.role(K_JOB_A), t.role(K_JOB_B)])
                })
                .unwrap()
            };
            let (out0, ret0, roles0) = snapshot(&sh);
            assert_eq!(roles0, [PoolRole::JobOnly; 2]);
            assert!(
                out0.iter().any(|b| b.2 == K_JOB_A || b.2 == K_JOB_B),
                "{out0:?}"
            );
            assert!(!ret0.is_empty(), "return bindings exist");
            // 19:00: the job shift closes. The job pools list nothing,
            // nobody works there any more.
            w.set_stop_count(slot(K_JOB_A), 1, 0, 0);
            w.set_stop_count(slot(K_JOB_B), 2, 0, 0);
            use crate::testkit::od::{JOBS_IDS, NEEDED_IDS};
            let closed = [(JOBS_IDS[0], 0, 2), (NEEDED_IDS[0], 0, 100)];
            w.add_unit(J1, &closed, &[J1_MIXED, J1_JOB]);
            w.add_unit(J2, &closed, &[J2_MIXED, J2_JOB]);
            let rebuild = |sh: &OdShared, w: &OdWorld| {
                sh.try_with_state(|st| {
                    st.roster_gen = 0;
                    st.roster_wait = 0;
                })
                .unwrap();
                sh.maintain_roster(&w.mem, VEH)
                    .expect("rebuild runs")
                    .expect("builds")
            };
            let r = rebuild(&sh, &w);
            assert_eq!(r.workplaces, 3, "J1 / J2 closed but kept (capacity), J3");
            let (out1, ret1, roles1) = snapshot(&sh);
            assert_eq!(roles1, [PoolRole::JobOnly; 2], "roles never downgraded");
            assert_eq!(out1, out0, "outbound bindings unchanged");
            assert_eq!(ret1, ret0, "return bindings unchanged");
            assert_eq!(r.pool_roles.empty, 1, "only the always-empty 304");
            // City reload: roles and remembered waypoints are forgotten.
            sh.try_with_state(|st| {
                st.ctrl.on_city_reload();
                st.roster.forget_waypoints();
            })
            .unwrap();
            rebuild(&sh, &w);
            let (_, _, roles2) = snapshot(&sh);
            assert_eq!(roles2, [PoolRole::Empty; 2], "fresh city: empty pools");
        }

        /// Inkling polish: a panic inside `before_select_key_mut` right
        /// after the `rec92 + 0xc` promotion was written swaps game memory
        /// back before unwinding (vanilla `SelectKey` sees the original
        /// vector) and never leaves a pin.
        #[test]
        fn select_key_swap_guard_restores_on_panic() {
            use crate::testkit::od::KEYMAP;
            use crate::testkit::od::typed::*;
            let (sh, mut w) = typed_built();
            let keys = [K_JOB_A, K_JOB_B, K_RES_FALLBACK, K_FUNNEL];
            // 198 has no pool yet: 921 (index 1) is served and promoted.
            w.mem.poke(KEYMAP + K_JOB_A * 4, -1i32);
            w.set_rec_keys(60, &keys, 0);
            w.add_trip(60, H1, 6000, &OUT_W1);
            let pins = sh.active_od_pins();
            let writes = sh.select_diag().swap_writes;
            super::PANIC_AFTER_SWAP.with(|p| p.set(true));
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                before_select_key_mut(&sh, false, &mut w.mem, &spawn(60))
            }));
            assert!(r.is_err(), "the injected panic unwound");
            assert_eq!(sh.select_diag().swap_writes, writes + 1, "it was written");
            assert_eq!(rec_keys(&w, 60, 4), keys, "promotion swapped back");
            assert_eq!(sh.active_od_pins(), pins, "no pin");
            // The poisoned state lock keeps every later call vanilla.
            let (d, undo) = before_select_key_mut(&sh, false, &mut w.mem, &spawn(60));
            assert_eq!(
                (d, undo),
                (SpawnDecision::Bypassed, SelectKeyUndo::default())
            );
            assert_eq!(rec_keys(&w, 60, 4), keys);
        }

        /// `SC13_OD_STEER=0`: `SelectKey` pins and `ScanStop` filters, but
        /// commuter `PickNext` and target-field hysteresis stay vanilla.
        #[test]
        fn od_steer_off_keeps_select_key_and_scan_stop_only() {
            use crate::testkit::od::typed::*;
            let (sh, mut w) = typed_built();
            sh.set_pick_steer(false);
            assert!(sh.steering_active() && !sh.pick_steer_active());
            let pin = typed_pinned(&sh, &mut w, 61, 7000);
            let (_, worse) = hops(&pin);
            assert_eq!(
                typed_pick(&sh, &mut w, 61, worse, 1),
                PickDecision::Bypassed
            );
            assert_eq!(costs_of(&sh, &w, 61, worse), PinnedCosts::NotPinned);
            let other = if pin.target_wp == J1_JOB {
                J2_JOB
            } else {
                J1_JOB
            };
            assert_eq!(
                before_scan_stop(&sh, false, &w.mem, &scan(61, other)),
                ReserveDecision::RejectOtherStop
            );
            sh.set_pick_steer(true);
            let (best, worse) = hops(&pin);
            assert_eq!(
                typed_pick(&sh, &mut w, 61, worse, 1),
                PickDecision::Override(best)
            );
        }

        /// Inkling polish: a mismatched steering target is refused without
        /// disarming hooks that are already live on the published one.
        #[test]
        fn mismatched_steering_target_never_disarms_live_hooks() {
            let (sh, _w) = armed();
            assert!(sh.steering_active());
            let other = crate::hyst_replan::HystTarget {
                vehicle_vtable: 0x0bad_0000,
                ..crate::testkit::hyst::target()
            };
            assert!(!sh.set_steering(other, true));
            assert!(sh.steering_active(), "still live on the published target");
            assert!(sh.set_steering(crate::testkit::hyst::target(), false));
            assert!(!sh.steering_active());
        }
    }
}
