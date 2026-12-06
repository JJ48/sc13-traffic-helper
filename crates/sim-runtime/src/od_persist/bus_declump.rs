//! §36.4 Phase 3a live **city-bus de-clumping** on the shared `ScanStop`
//! (`0x724b30`) and `FillSlot -> PickNext` (`0x89c110`) hooks.
//!
//! The §36.4 live RPM probe (Riverbend, tick 52,744) showed why the
//! `0x733df0` itinerary promotion never fires: a bus's `agent + 0xcc`
//! queue holds `0` or `1` stops, never `>= 2`. Buses pick a stop pool via
//! `SelectKey`, then `ReserveStops` / `ScanStop` reserve **one** stop of
//! that pool, accepting it while `occ + 4 < wp + 0xc`. `occ + 4` counts the
//! riders reserved (`sum n`), not the buses, so 3–4 buses pile onto one hub
//! stop (10 of 15 queued buses on unit 342's three stops) while 17 other
//! stops of the same pools sit idle (`occ + 4 == 0`).
//!
//! This module splits such clumps with zero hard-coded indices and zero
//! steady-state allocation, failing open everywhere:
//!
//! * **Identification:** `agent -> transIdx` (agent map), `trans + 0x00` =
//!   `TransportEntry` index, matched against the city's `bust1` / `bust2`
//!   indices ([`crate::bus_dispatch::resolve_city_bus_entries`], resolved
//!   once per city on the main thread). School buses, coaches and cars are
//!   never touched.
//! * **`ScanStop`:** a city bus with an empty queue that meets a stop
//!   another bus already reserved (`occ + 4 > 0`) is pinned to an idle,
//!   open stop of the **same pool** (`occ + 4 == 0`, not another bus's pin
//!   target, reachable FROM the hub on the directed live field) and the
//!   clumped stop is skipped (`al = 0`). No such stop: vanilla for the rest
//!   of the episode (never strands a bus, never rescans the pool). A pinned
//!   bus accepts its (still idle) target or any other uncontested stop,
//!   skips contested ones for at most [`MAX_BUS_REJECT_LINKS`] distinct
//!   links / [`MAX_BUS_TOTAL_REJECTS`] stops in total, and drops the pin as
//!   soon as its target fills or gets reserved by another bus.
//! * **`PickNext`:** a pinned bus is steered on the live-cost
//!   [`TargetRouteCache`] field to its target link end (same legal-candidate
//!   filter and U-turn guard as commuter steering), so pool `g` does not
//!   U-turn it back to the hub. An unreachable target drops the pin.
//! * **Episodes:** one pin per stop-seeking episode. A dropped pin leaves
//!   the bus vanilla until it has reserved a stop (`agent + 0xcc`
//!   non-empty), which ends the episode and frees its slot.
//!
//! Bus pins live in a dedicated fixed table ([`BusDeclumpState`], 64
//! slots): they never touch the commuter [`super::TripPinTable`] or any
//! `Sc13OdStatus` counter.

use core::sync::atomic::{AtomicU64, Ordering};

use traffic_solver::graph::RoadGraph;

use super::{
    MAX_CHAIN, MAX_LINK_RECORDS, MAX_STOP_ENTRIES, OdLiveError, OdLiveTarget, OdRuntimeState,
    PickDecision, PickNextCall, ReserveDecision, ScanStopCall, TargetRouteCache, agent_trans_idx,
    live_sim, pool_by_key, rd_u32, resolve_trans_addr,
};
use crate::bus_dispatch::{BUS_ENTRY_NONE, BusDeclumpOutcome, BusLayout};
use crate::memory::{EngineMemory, EngineMemoryExt};
use crate::profiles::OdPersistLayout;

/// Bus pin slots (a city runs at most a few dozen buses; 20 on Riverbend).
pub const MAX_BUS_PINS: usize = 64;
/// Distinct links (`path[0]` changes) a pinned bus may skip contested stops
/// on before its pin is dropped (fail open to vanilla).
pub const MAX_BUS_REJECT_LINKS: u16 = 6;
/// Contested stops (any link) a pinned bus may skip in total before its pin
/// is dropped, so a stationary bus re-scanning one link never rejects
/// forever.
pub const MAX_BUS_TOTAL_REJECTS: u16 = 24;
/// Longest `agent + 0xcc` queue accepted as well-formed.
pub const MAX_BUS_QUEUE: u32 = 64;
/// Idle alternative stops ranked per clump.
pub const MAX_BUS_ALT_CANDIDATES: usize = 16;
/// Stop-list entries examined per clump (bounds the pool scan).
pub const MAX_BUS_POOL_ENTRIES: u32 = 1024;
/// Bus evaluations after which an untouched bus slot is considered dead
/// (a despawned bus never blocks a stop for long).
pub const BUS_PIN_TTL: u32 = 1 << 14;

/// `agent + 0xcc` queue item stride (`{u32 wpId, i32 linkEnd, u32 n}`).
const QUEUE_ITEM_STRIDE: u32 = 12;
/// Link records read per chunk during a pool scan.
const REC_CHUNK: usize = 32;
/// Stop entries read per chunk during a pool scan.
const ENTRY_CHUNK: usize = 32;

/// One active bus de-clump pin.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BusPin {
    /// The bus's transaction index.
    pub trans_idx: u32,
    /// `trans + 0xc0` creation tick (a recycled slot never inherits a pin).
    pub stamp: u32,
    /// Idle stop the bus is sent to.
    pub target_wp: u32,
    /// Its link end (`link * 2 | end`, from the pool's stop list).
    pub target_link_end: i32,
    /// Pool key of the clumped stop (`[wp + 0]`).
    pub pool_key: u32,
    /// The clumped stop the bus was diverted from.
    pub from_wp: u32,
    /// Distinct links with skipped contested stops.
    pub reject_links: u16,
    /// Contested stops skipped in total ([`MAX_BUS_TOTAL_REJECTS`]).
    pub total_rejects: u16,
    /// Last `path[0]` link counted.
    pub last_link: i32,
    /// Consecutive stuck re-plans left to vanilla (the pin is dropped for
    /// the episode at [`super::MAX_PIN_STUCK_SKIPS`]).
    pub stuck_skips: u8,
}

impl BusPin {
    const EMPTY: Self = Self {
        trans_idx: u32::MAX,
        stamp: 0,
        target_wp: u32::MAX,
        target_link_end: -1,
        pool_key: u32::MAX,
        from_wp: u32::MAX,
        reject_links: 0,
        total_rejects: 0,
        last_link: i32::MIN,
        stuck_skips: 0,
    };
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SlotState {
    Free,
    /// Pinned to `pin.target_wp`.
    Active,
    /// Pin dropped this episode: vanilla until the bus queues a stop.
    Exhausted,
}

#[derive(Clone, Copy, Debug)]
struct BusSlot {
    state: SlotState,
    pin: BusPin,
    last_seen: u32,
}

impl BusSlot {
    const FREE: Self = Self {
        state: SlotState::Free,
        pin: BusPin::EMPTY,
        last_seen: 0,
    };
}

/// A bus's slot state at one evaluation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BusPinLookup {
    /// No slot (or a stale / recycled one, now freed).
    None,
    /// Active pin in slot `.0`.
    Active(usize, BusPin),
    /// Pin dropped this episode (slot `.0`).
    Exhausted(usize),
}

/// Fixed-size bus de-clump state (inside [`OdRuntimeState`], zero-alloc).
#[derive(Debug)]
pub struct BusDeclumpState {
    slots: [BusSlot; MAX_BUS_PINS],
    entries: [u32; 2],
    entries_gen: u32,
    retry: u32,
    clock: u32,
}

impl Default for BusDeclumpState {
    fn default() -> Self {
        Self::new()
    }
}

impl BusDeclumpState {
    /// Empty table, city-bus entries unresolved.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            slots: [BusSlot::FREE; MAX_BUS_PINS],
            entries: [BUS_ENTRY_NONE; 2],
            entries_gen: 0,
            retry: 0,
            clock: 0,
        }
    }

    /// New city: frees every slot and forgets the `bust1` / `bust2` indices.
    pub fn on_city_reload(&mut self) {
        self.clear_pins();
        self.entries = [BUS_ENTRY_NONE; 2];
        self.entries_gen = 0;
        self.retry = 0;
    }

    /// Frees every slot.
    pub fn clear_pins(&mut self) {
        self.slots = [BusSlot::FREE; MAX_BUS_PINS];
    }

    /// The city's `[bust1, bust2]` `TransportEntry` indices
    /// ([`BUS_ENTRY_NONE`] = unresolved / undefined).
    #[must_use]
    pub const fn city_bus_entries(&self) -> [u32; 2] {
        self.entries
    }

    /// Sets the city-bus `TransportEntry` indices (normally resolved by
    /// [`super::OdShared::refresh_bus_entries`]).
    pub fn set_city_bus_entries(&mut self, entries: [u32; 2]) {
        self.entries = entries;
    }

    /// `true` when a (re)resolution of the city-bus indices for city
    /// generation `gen_now` should run now (once per city, every 256 calls
    /// until it succeeds).
    pub(super) fn resolve_due(&mut self, gen_now: u32) -> bool {
        if self.entries_gen == gen_now {
            return false;
        }
        if self.retry > 0 {
            self.retry -= 1;
            return false;
        }
        self.retry = 255;
        true
    }

    /// Stores the resolved indices of city generation `gen_now`.
    pub(super) fn set_resolved(&mut self, entries: [u32; 2], gen_now: u32) {
        self.entries = entries;
        self.entries_gen = gen_now;
    }

    /// `true` once at least one city-bus index is known.
    #[must_use]
    pub fn has_entries(&self) -> bool {
        self.entries != [BUS_ENTRY_NONE; 2]
    }

    /// `true` if `entry` is `bust1` or `bust2`.
    #[must_use]
    pub fn is_city_bus(&self, entry: u32) -> bool {
        entry != BUS_ENTRY_NONE && self.entries.contains(&entry)
    }

    fn expired(&self, s: &BusSlot) -> bool {
        self.clock.wrapping_sub(s.last_seen) > BUS_PIN_TTL
    }

    fn live(&self, s: &BusSlot) -> bool {
        s.state != SlotState::Free && !self.expired(s)
    }

    /// Live active pins.
    #[must_use]
    pub fn active_count(&self) -> u32 {
        self.slots
            .iter()
            .filter(|s| s.state == SlotState::Active && !self.expired(s))
            .count() as u32
    }

    /// Live slots (active or exhausted).
    #[must_use]
    pub fn slot_count(&self) -> u32 {
        self.slots.iter().filter(|s| self.live(s)).count() as u32
    }

    /// The active pin of `trans_idx`, if any (any stamp).
    #[must_use]
    pub fn pin_of(&self, trans_idx: u32) -> Option<BusPin> {
        self.slots
            .iter()
            .find(|s| s.state == SlotState::Active && s.pin.trans_idx == trans_idx)
            .filter(|s| !self.expired(s))
            .map(|s| s.pin)
    }

    /// `true` while `trans_idx` holds an exhausted slot.
    #[must_use]
    pub fn is_exhausted(&self, trans_idx: u32) -> bool {
        self.slots
            .iter()
            .any(|s| s.state == SlotState::Exhausted && s.pin.trans_idx == trans_idx)
    }

    fn tick(&mut self) {
        self.clock = self.clock.wrapping_add(1);
    }

    fn find(&self, trans_idx: u32) -> Option<usize> {
        self.slots
            .iter()
            .position(|s| s.state != SlotState::Free && s.pin.trans_idx == trans_idx)
    }

    /// Slot state of `(trans_idx, stamp)`; frees stale or recycled slots.
    pub fn lookup(&mut self, trans_idx: u32, stamp: u32) -> BusPinLookup {
        let Some(i) = self.find(trans_idx) else {
            return BusPinLookup::None;
        };
        if self.slots[i].pin.stamp != stamp || self.expired(&self.slots[i]) {
            self.slots[i] = BusSlot::FREE;
            return BusPinLookup::None;
        }
        self.slots[i].last_seen = self.clock;
        match self.slots[i].state {
            SlotState::Active => BusPinLookup::Active(i, self.slots[i].pin),
            SlotState::Exhausted => BusPinLookup::Exhausted(i),
            SlotState::Free => BusPinLookup::None,
        }
    }

    /// `true` if another live bus is pinned to `wp`.
    #[must_use]
    pub fn targeted_by_other(&self, wp: u32, trans_idx: u32) -> bool {
        self.slots.iter().any(|s| {
            s.state == SlotState::Active
                && s.pin.target_wp == wp
                && s.pin.trans_idx != trans_idx
                && !self.expired(s)
        })
    }

    /// Records `pin` (reusing the bus's slot, a free one, or the least
    /// recently seen). Zero-alloc.
    pub fn pin(&mut self, pin: BusPin) {
        let _ = self.pin_slot(pin);
    }

    /// [`Self::pin`], returning the slot used.
    fn pin_slot(&mut self, pin: BusPin) -> usize {
        let i = self
            .find(pin.trans_idx)
            .or_else(|| {
                self.slots
                    .iter()
                    .position(|s| s.state == SlotState::Free || self.expired(s))
            })
            .unwrap_or_else(|| {
                let now = self.clock;
                let mut victim = 0;
                let mut oldest = 0;
                for (i, s) in self.slots.iter().enumerate() {
                    let age = now.wrapping_sub(s.last_seen);
                    if age >= oldest {
                        oldest = age;
                        victim = i;
                    }
                }
                victim
            });
        self.slots[i] = BusSlot {
            state: SlotState::Active,
            pin,
            last_seen: self.clock,
        };
        i
    }

    /// Marks `(trans_idx, stamp)`'s stop-seeking episode as exhausted
    /// without a pin (a clump with no idle alternative): the rest of the
    /// episode stays vanilla and never rescans the pool. Zero-alloc.
    pub fn exhaust_episode(&mut self, trans_idx: u32, stamp: u32, from_wp: u32, pool_key: u32) {
        let i = self.pin_slot(BusPin {
            trans_idx,
            stamp,
            pool_key,
            from_wp,
            ..BusPin::EMPTY
        });
        self.exhaust(i);
    }

    /// Drops the pin of slot `i` (target unreachable). Zero-alloc.
    pub(super) fn drop_unreachable(&mut self, i: usize) {
        self.exhaust(i);
    }

    /// Drops the pin of slot `i` for the rest of the episode.
    fn exhaust(&mut self, i: usize) {
        if let Some(s) = self.slots.get_mut(i) {
            s.state = SlotState::Exhausted;
        }
    }

    /// Frees every live slot (active or exhausted) for which `keep(trans_idx,
    /// stamp)` is `false` (main-thread sweep: the bus's transaction ended or
    /// its slot was recycled). Returns how many were freed. Zero-alloc.
    pub fn retain_live(&mut self, mut keep: impl FnMut(u32, u32) -> bool) -> u32 {
        let mut freed = 0;
        for s in &mut self.slots {
            if s.state != SlotState::Free && !keep(s.pin.trans_idx, s.pin.stamp) {
                *s = BusSlot::FREE;
                freed += 1;
            }
        }
        freed
    }

    /// The active pin of slot `i` is in a stuck re-plan left to vanilla;
    /// `stuck.count` adds one consecutive stuck re-plan, and the pin is
    /// dropped for the episode at [`super::MAX_PIN_STUCK_SKIPS`] or at once
    /// when `stuck.drop` (standstill `>= STUCK_DROP_ELAPSED_S`). `true` if
    /// dropped. Zero-alloc.
    fn note_stuck(&mut self, i: usize, stuck: super::StuckReplan) -> bool {
        let Some(s) = self.slots.get_mut(i) else {
            return false;
        };
        if s.state != SlotState::Active {
            return false;
        }
        if stuck.count {
            s.pin.stuck_skips = s.pin.stuck_skips.saturating_add(1);
        }
        if !stuck.drop && s.pin.stuck_skips < super::MAX_PIN_STUCK_SKIPS {
            return false;
        }
        self.exhaust(i);
        true
    }

    /// The pinned bus in slot `i` moves again: its stuck count restarts.
    fn note_moving(&mut self, i: usize) {
        if let Some(s) = self.slots.get_mut(i) {
            s.pin.stuck_skips = 0;
        }
    }

    /// Ends `trans_idx`'s episode (frees its slot). `true` if it held one.
    pub fn release(&mut self, trans_idx: u32) -> bool {
        match self.find(trans_idx) {
            Some(i) => {
                self.slots[i] = BusSlot::FREE;
                true
            }
            None => false,
        }
    }

    /// Counts one skipped stop of the active pin in slot `i` while the bus
    /// is on `link`; `true` once more than [`MAX_BUS_REJECT_LINKS`] distinct
    /// links were passed or more than [`MAX_BUS_TOTAL_REJECTS`] stops were
    /// skipped in total.
    fn reject_budget_spent(&mut self, i: usize, link: i32) -> bool {
        let p = &mut self.slots[i].pin;
        if p.last_link != link {
            p.last_link = link;
            p.reject_links = p.reject_links.saturating_add(1);
        }
        p.total_rejects = p.total_rejects.saturating_add(1);
        p.reject_links > MAX_BUS_REJECT_LINKS || p.total_rejects > MAX_BUS_TOTAL_REJECTS
    }
}

/// Lock-free bus de-clump counters (logging only; the `Sc13BusStatus` ABI
/// counters are fed through [`crate::bus_dispatch::BusHookStats`]).
#[derive(Debug, Default)]
pub struct BusDeclumpStats {
    scans: AtomicU64,
    kept: AtomicU64,
    clumps: AtomicU64,
    pinned_rejects: AtomicU64,
    target_accepts: AtomicU64,
    idle_accepts: AtomicU64,
    no_alternative: AtomicU64,
    budget_drops: AtomicU64,
    target_drops: AtomicU64,
    queued_clears: AtomicU64,
    steer_overrides: AtomicU64,
    steer_kept: AtomicU64,
    steer_unreachable: AtomicU64,
    frame_mismatch: AtomicU64,
    errors: AtomicU64,
    stuck_skips: AtomicU64,
    stuck_drops: AtomicU64,
}

/// Plain copy of [`BusDeclumpStats`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BusDeclumpStatsSnapshot {
    /// City-bus `ScanStop` evaluations.
    pub scans: u64,
    /// Evaluations that left vanilla `ScanStop` unchanged.
    pub kept: u64,
    /// Clumps redirected to an idle stop (pins created).
    pub clumps: u64,
    /// Contested non-target stops skipped by a pinned bus.
    pub pinned_rejects: u64,
    /// Pinned buses reaching their target stop's `ScanStop`.
    pub target_accepts: u64,
    /// Pinned buses passed through to another uncontested stop.
    pub idle_accepts: u64,
    /// Clumps with no idle stop in the pool (vanilla).
    pub no_alternative: u64,
    /// Pins dropped after [`MAX_BUS_REJECT_LINKS`] links.
    pub budget_drops: u64,
    /// Pins dropped because the target filled or got reserved.
    pub target_drops: u64,
    /// Episodes ended by a queued stop (slot freed).
    pub queued_clears: u64,
    /// `PickNext` results replaced by the target-field hop.
    pub steer_overrides: u64,
    /// `PickNext` results already on the target field.
    pub steer_kept: u64,
    /// Pins dropped because the target was unreachable.
    pub steer_unreachable: u64,
    /// `FillSlot` frame cross-check failures (bus-only mode).
    pub frame_mismatch: u64,
    /// Engine data failing validation (vanilla ran).
    pub errors: u64,
    /// `PickNext` calls of a pinned bus in a stuck / stop-line re-plan left
    /// to vanilla's escape.
    pub stuck_skips: u64,
    /// Bus pins dropped after [`super::MAX_PIN_STUCK_SKIPS`] stuck re-plans
    /// or a `>= STUCK_DROP_ELAPSED_S` standstill.
    pub stuck_drops: u64,
}

impl BusDeclumpStats {
    /// Zeroed counters.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            scans: AtomicU64::new(0),
            kept: AtomicU64::new(0),
            clumps: AtomicU64::new(0),
            pinned_rejects: AtomicU64::new(0),
            target_accepts: AtomicU64::new(0),
            idle_accepts: AtomicU64::new(0),
            no_alternative: AtomicU64::new(0),
            budget_drops: AtomicU64::new(0),
            target_drops: AtomicU64::new(0),
            queued_clears: AtomicU64::new(0),
            steer_overrides: AtomicU64::new(0),
            steer_kept: AtomicU64::new(0),
            steer_unreachable: AtomicU64::new(0),
            frame_mismatch: AtomicU64::new(0),
            errors: AtomicU64::new(0),
            stuck_skips: AtomicU64::new(0),
            stuck_drops: AtomicU64::new(0),
        }
    }

    fn bump(c: &AtomicU64) {
        c.fetch_add(1, Ordering::Relaxed);
    }

    pub(super) fn record_frame_mismatch(&self) {
        Self::bump(&self.frame_mismatch);
    }

    pub(super) fn record_error(&self) {
        Self::bump(&self.errors);
    }

    pub(super) fn record_steer_unreachable(&self) {
        Self::bump(&self.steer_unreachable);
    }

    /// Current values (each read independently).
    #[must_use]
    pub fn snapshot(&self) -> BusDeclumpStatsSnapshot {
        let l = |c: &AtomicU64| c.load(Ordering::Relaxed);
        BusDeclumpStatsSnapshot {
            scans: l(&self.scans),
            kept: l(&self.kept),
            clumps: l(&self.clumps),
            pinned_rejects: l(&self.pinned_rejects),
            target_accepts: l(&self.target_accepts),
            idle_accepts: l(&self.idle_accepts),
            no_alternative: l(&self.no_alternative),
            budget_drops: l(&self.budget_drops),
            target_drops: l(&self.target_drops),
            queued_clears: l(&self.queued_clears),
            steer_overrides: l(&self.steer_overrides),
            steer_kept: l(&self.steer_kept),
            steer_unreachable: l(&self.steer_unreachable),
            frame_mismatch: l(&self.frame_mismatch),
            errors: l(&self.errors),
            stuck_skips: l(&self.stuck_skips),
            stuck_drops: l(&self.stuck_drops),
        }
    }
}

/// `(len, contains wp)` of the bus's `agent + 0xcc` stop queue.
fn read_queue<M: EngineMemory + ?Sized>(
    mem: &M,
    l: &OdPersistLayout,
    agent: u32,
    wp: Option<u32>,
) -> Result<(u32, bool), OdLiveError> {
    let q = agent.wrapping_add(l.agent_waypoint_queue_offset);
    let (b, e) = (rd_u32(mem, q)?, rd_u32(mem, q.wrapping_add(4))?);
    if e < b || !(e - b).is_multiple_of(QUEUE_ITEM_STRIDE) {
        return Err(OdLiveError::BadContainer(q));
    }
    let n = (e - b) / QUEUE_ITEM_STRIDE;
    if n > MAX_BUS_QUEUE || (n > 0 && b == 0) {
        return Err(OdLiveError::BadContainer(q));
    }
    let mut hit = false;
    if let Some(wp) = wp {
        for i in 0..n {
            if rd_u32(mem, b.wrapping_add(i * QUEUE_ITEM_STRIDE))? == wp {
                hit = true;
                break;
            }
        }
    }
    Ok((n, hit))
}

/// Waypoint capacity / occupancy view (`[sim + 0x2dc]` waypoints, `veh +
/// 0x64` occupancy map), read once per hook call.
struct OccView<'a, M: EngineMemory + ?Sized> {
    mem: &'a M,
    l: &'a OdPersistLayout,
    wps: u32,
    buckets: u32,
    count: u32,
}

impl<'a, M: EngineMemory + ?Sized> OccView<'a, M> {
    fn new(mem: &'a M, l: &'a OdPersistLayout, veh: u32, sim: u32) -> Result<Self, OdLiveError> {
        let wps = rd_u32(mem, sim.wrapping_add(l.sim_waypoints_offset))?;
        let map = veh.wrapping_add(l.vehicle_occupancy_offset);
        let buckets = rd_u32(mem, map.wrapping_add(l.occupancy_buckets_offset))?;
        let count = rd_u32(mem, map.wrapping_add(l.occupancy_bucket_count_offset))?;
        if wps == 0 || buckets == 0 || count == 0 {
            return Err(OdLiveError::BadContainer(map));
        }
        Ok(Self {
            mem,
            l,
            wps,
            buckets,
            count,
        })
    }

    fn wp_addr(&self, wp: u32) -> Result<u32, OdLiveError> {
        wp.checked_mul(self.l.waypoint_stride)
            .and_then(|o| self.wps.checked_add(o))
            .ok_or(OdLiveError::BadContainer(wp))
    }

    /// `[wp + 0]`: the waypoint's pool key.
    fn pool_key(&self, wp: u32) -> Result<u32, OdLiveError> {
        let a = self.wp_addr(wp)?;
        rd_u32(self.mem, a.wrapping_add(self.l.waypoint_pool_key_offset))
    }

    /// `(wp + 0xc capacity, occ + 4 reserved)`; `None` without an occupancy
    /// node (`ScanStop` rejects such a stop natively).
    fn get(&self, wp: u32) -> Result<Option<(i32, i32)>, OdLiveError> {
        let l = self.l;
        let key = i32::try_from(wp).map_err(|_| OdLiveError::BadContainer(wp))?;
        let ca = self.wp_addr(wp)?.wrapping_add(l.waypoint_capacity_offset);
        let cap = self
            .mem
            .read_pod::<i32>(ca)
            .ok_or(OdLiveError::Unreadable(ca))?;
        let mut n = rd_u32(self.mem, self.buckets.wrapping_add((wp % self.count) * 4))?;
        for _ in 0..MAX_CHAIN {
            if n == 0 {
                return Ok(None);
            }
            if rd_u32(self.mem, n.wrapping_add(l.occupancy_node_key_offset))? as i32 == key {
                let occ = rd_u32(self.mem, n.wrapping_add(l.occupancy_node_value_offset))?;
                let ra = occ.wrapping_add(l.occupancy_reserved_offset);
                let reserved = self
                    .mem
                    .read_pod::<i32>(ra)
                    .ok_or(OdLiveError::Unreadable(ra))?;
                return Ok(Some((cap, reserved)));
            }
            n = rd_u32(self.mem, n.wrapping_add(l.occupancy_node_next_offset))?;
        }
        Err(OdLiveError::BadContainer(self.buckets))
    }

    /// Open and reserved by nobody (`wp + 0xc > 0`, `occ + 4 == 0`).
    fn idle(&self, wp: u32) -> bool {
        matches!(self.get(wp), Ok(Some((cap, reserved))) if cap > 0 && reserved == 0)
    }
}

/// The best idle stop of pool `pool_key` for a bus diverted from `hub_wp`:
/// open, `occ + 4 == 0`, not another bus's pin target, and **reachable**
/// from the hub's link end on the live directed field
/// (`field_cost(from = hub, target = stop)` finite and below the `FLT_MAX`
/// sentinel; an unreachable stop is discarded, never a fallback). Prefers a
/// different link end than the hub, then the one nearest the hub, then
/// stop-list order. `Ok(None)` when the pool has none (or the hub's own
/// link end was not found within the scan bound). Zero-alloc (chunked
/// stack reads, bounded by [`MAX_BUS_POOL_ENTRIES`]).
#[allow(clippy::too_many_arguments)]
fn find_alternative<M: EngineMemory + ?Sized>(
    mem: &M,
    l: &OdPersistLayout,
    veh: u32,
    occ: &OccView<'_, M>,
    pins: &BusDeclumpState,
    trans_idx: u32,
    pool_key: u32,
    hub_wp: u32,
    route: &mut TargetRouteCache,
    graph: &RoadGraph,
) -> Result<Option<(u32, i32)>, OdLiveError> {
    let Some(pool) = pool_by_key(mem, l, veh, pool_key)? else {
        return Ok(None);
    };
    let mut cands = [(0u32, 0i32); MAX_BUS_ALT_CANDIDATES];
    let mut n_cands = 0usize;
    let mut hub_le = None;
    let mut examined = 0u32;
    let mut recs = [[0u32; 5]; REC_CHUNK];
    let mut ents = [[0u32; 2]; ENTRY_CHUNK];
    'ends: for end in 0..2u32 {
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
        let n_links = (re - rb) / rs;
        let mut base = 0u32;
        while base < n_links {
            let k = (n_links - base).min(REC_CHUNK as u32) as usize;
            let at = rb.wrapping_add(base * rs);
            if !mem.read_slice(at, &mut recs[..k]) {
                return Err(OdLiveError::Unreadable(at));
            }
            for (j, &[count, eb, ee, _, _]) in recs[..k].iter().enumerate() {
                if count as i32 <= 0 || eb == 0 || ee <= eb {
                    continue;
                }
                let es = l.stop_entry_stride;
                if es != 8 || !(ee - eb).is_multiple_of(es) || (ee - eb) / es > MAX_STOP_ENTRIES {
                    return Err(OdLiveError::BadContainer(eb));
                }
                let link = base + j as u32;
                let Ok(le) = i32::try_from((link << 1) | end) else {
                    continue;
                };
                let n = (ee - eb) / es;
                let mut eoff = 0u32;
                while eoff < n {
                    let m = (n - eoff).min(ENTRY_CHUNK as u32) as usize;
                    let ea = eb.wrapping_add(eoff * es);
                    if !mem.read_slice(ea, &mut ents[..m]) {
                        return Err(OdLiveError::Unreadable(ea));
                    }
                    for &[_, wp] in &ents[..m] {
                        examined += 1;
                        if examined > MAX_BUS_POOL_ENTRIES {
                            break 'ends;
                        }
                        if (wp as i32) < 0 {
                            continue;
                        }
                        if wp == hub_wp {
                            hub_le.get_or_insert(le);
                            continue;
                        }
                        if n_cands < MAX_BUS_ALT_CANDIDATES
                            && !pins.targeted_by_other(wp, trans_idx)
                            && !cands[..n_cands].iter().any(|c| c.0 == wp)
                            && occ.idle(wp)
                        {
                            cands[n_cands] = (wp, le);
                            n_cands += 1;
                        }
                    }
                    eoff += m as u32;
                }
            }
            base += k as u32;
        }
    }
    let Some(hub) = hub_le else {
        return Ok(None);
    };
    let mut best: Option<(bool, f32, u32, i32)> = None;
    for &(wp, le) in &cands[..n_cands] {
        let same = hub == le;
        // Directed: from the hub (where the bus is) to the idle stop.
        let cost = route.field_cost(hub, le, graph);
        if !crate::hyst_replan::g_usable(cost) {
            continue;
        }
        let better = match best {
            None => true,
            Some((bs, bc, _, _)) => (same, cost) < (bs, bc),
        };
        if better {
            best = Some((same, cost, wp, le));
        }
    }
    Ok(best.map(|(_, _, wp, le)| (wp, le)))
}

/// Live-bus `ScanStop` evaluation. `None` when the agent is not an
/// identified city bus (commuter filtering continues); otherwise the
/// decision and its `Sc13BusStatus` outcome.
pub(super) fn scan_stop<M: EngineMemory + ?Sized>(
    st: &mut OdRuntimeState,
    stats: &BusDeclumpStats,
    t: &OdLiveTarget,
    bl: &BusLayout,
    mem: &M,
    call: &ScanStopCall,
) -> Option<(ReserveDecision, BusDeclumpOutcome)> {
    if !st.bus.has_entries() {
        return None;
    }
    let l = &t.layout;
    let Ok(Ok(sim)) = live_sim(mem, t, call.veh) else {
        return None;
    };
    let trans_idx = agent_trans_idx(mem, l, call.veh, call.agent).ok()?;
    let Ok(Ok(trans)) = resolve_trans_addr(mem, &t.chain, sim, trans_idx) else {
        return None;
    };
    let entry = rd_u32(mem, trans.wrapping_add(bl.trans_entry_idx_offset)).ok()?;
    if !st.bus.is_city_bus(entry) {
        return None;
    }
    st.bus.tick();
    BusDeclumpStats::bump(&stats.scans);
    let r = evaluate_scan(st, stats, l, mem, call, sim, trans, trans_idx);
    Some(match r {
        Ok((d, o)) => {
            if o == BusDeclumpOutcome::Kept {
                BusDeclumpStats::bump(&stats.kept);
            }
            (d, o)
        }
        Err(_) => {
            stats.record_error();
            (
                ReserveDecision::PassThroughVanilla,
                BusDeclumpOutcome::Error,
            )
        }
    })
}

const KEPT: (ReserveDecision, BusDeclumpOutcome) =
    (ReserveDecision::PassThroughVanilla, BusDeclumpOutcome::Kept);

#[allow(clippy::too_many_arguments)]
fn evaluate_scan<M: EngineMemory + ?Sized>(
    st: &mut OdRuntimeState,
    stats: &BusDeclumpStats,
    l: &OdPersistLayout,
    mem: &M,
    call: &ScanStopCall,
    sim: u32,
    trans: u32,
    trans_idx: u32,
) -> Result<(ReserveDecision, BusDeclumpOutcome), OdLiveError> {
    let tick = rd_u32(mem, trans.wrapping_add(l.trans_created_tick_offset))?;
    let wa = call.entry.wrapping_add(l.stop_entry_wp_offset);
    let wp = mem.read_pod::<i32>(wa).ok_or(OdLiveError::Unreadable(wa))?;
    let Ok(wp) = u32::try_from(wp) else {
        return Ok(KEPT);
    };
    let (queued, _) = read_queue(mem, l, call.agent, None)?;
    if queued > 0 {
        // Already holds a stop (its own reserved stop included): the
        // stop-seeking episode is over, release it first.
        if st.bus.release(trans_idx) {
            BusDeclumpStats::bump(&stats.queued_clears);
        }
        return Ok(KEPT);
    }
    let occ = OccView::new(mem, l, call.veh, sim)?;
    let Some((cap, reserved)) = occ.get(wp)? else {
        // No occupancy node: vanilla rejects it anyway.
        return Ok(KEPT);
    };
    match st.bus.lookup(trans_idx, tick) {
        BusPinLookup::Exhausted(_) => Ok(KEPT),
        BusPinLookup::Active(slot, pin) => {
            if wp == pin.target_wp {
                if cap > 0 && reserved == 0 {
                    BusDeclumpStats::bump(&stats.target_accepts);
                } else {
                    // Filled / reserved meanwhile: drop the pin, fail open.
                    st.bus.exhaust(slot);
                    BusDeclumpStats::bump(&stats.target_drops);
                }
                return Ok(KEPT);
            }
            if !occ.idle(pin.target_wp) {
                // Target filled, got reserved or vanished: fail open.
                st.bus.exhaust(slot);
                BusDeclumpStats::bump(&stats.target_drops);
                return Ok(KEPT);
            }
            if cap > 0 && reserved == 0 && !st.bus.targeted_by_other(wp, trans_idx) {
                // Any other uncontested stop de-clumps just as well.
                BusDeclumpStats::bump(&stats.idle_accepts);
                return Ok(KEPT);
            }
            let pa = call.agent.wrapping_add(l.agent_path_key_offset);
            let link = mem.read_pod::<u16>(pa).map_or(-1, |v| i32::from(v as i16));
            if st.bus.reject_budget_spent(slot, link) {
                st.bus.exhaust(slot);
                BusDeclumpStats::bump(&stats.budget_drops);
                return Ok(KEPT);
            }
            BusDeclumpStats::bump(&stats.pinned_rejects);
            Ok((
                ReserveDecision::RejectOtherStop,
                BusDeclumpOutcome::PinnedReject,
            ))
        }
        BusPinLookup::None => {
            if reserved <= 0 {
                // Uncontested stop.
                return Ok(KEPT);
            }
            // Clump: another bus already reserved this stop.
            let pool_key = occ.pool_key(wp)?;
            let OdRuntimeState {
                ctrl, graph, bus, ..
            } = st;
            let alt = find_alternative(
                mem,
                l,
                call.veh,
                &occ,
                bus,
                trans_idx,
                pool_key,
                wp,
                ctrl.route_cache_mut(),
                graph,
            )?;
            let Some((target_wp, target_link_end)) = alt else {
                // Remember it for this episode: the next contested stop of
                // the same link never rescans the whole pool.
                bus.exhaust_episode(trans_idx, tick, wp, pool_key);
                BusDeclumpStats::bump(&stats.no_alternative);
                return Ok(KEPT);
            };
            bus.pin(BusPin {
                trans_idx,
                stamp: tick,
                target_wp,
                target_link_end,
                pool_key,
                from_wp: wp,
                reject_links: 0,
                total_rejects: 0,
                last_link: i32::MIN,
                stuck_skips: 0,
            });
            BusDeclumpStats::bump(&stats.clumps);
            Ok((
                ReserveDecision::RejectOtherStop,
                BusDeclumpOutcome::Promoted,
            ))
        }
    }
}

/// Live-bus `PickNext` steering for an agent whose `(trans_idx, tick)` was
/// already validated by the `FillSlot` frame cross-check. `None` when the
/// bus holds no slot (commuter steering continues). `legal` is
/// `PickNext`'s own legal candidate list (U-turns / non-finite `g`
/// removed); it is only computed when needed. `stuck` is `Some(_)` during
/// a stuck / stop-line re-plan of a medium or long standstill
/// ([`super::classify_stuck`]): never overridden (vanilla's escape runs);
/// `count` adds one consecutive stuck re-plan and the pin is dropped for
/// the episode at [`super::MAX_PIN_STUCK_SKIPS`], or at once on `drop`
/// (standstill `>= STUCK_DROP_ELAPSED_S`).
#[allow(clippy::too_many_arguments)]
pub(super) fn pick_next<M: EngineMemory + ?Sized>(
    st: &mut OdRuntimeState,
    stats: &BusDeclumpStats,
    l: &OdPersistLayout,
    mem: &M,
    call: &PickNextCall,
    agent: u32,
    trans_idx: u32,
    tick: u32,
    stuck: Option<super::StuckReplan>,
    legal: impl FnOnce() -> Result<[i32; 4], ()>,
) -> Option<PickDecision> {
    let slot = match st.bus.lookup(trans_idx, tick) {
        BusPinLookup::None => return None,
        BusPinLookup::Exhausted(i) => (i, None),
        BusPinLookup::Active(i, pin) => (i, Some(pin)),
    };
    st.bus.tick();
    match read_queue(mem, l, agent, None) {
        Ok((0, _)) => {}
        Ok(_) => {
            st.bus.release(trans_idx);
            BusDeclumpStats::bump(&stats.queued_clears);
            return Some(PickDecision::Vanilla);
        }
        Err(_) => {
            stats.record_error();
            return Some(PickDecision::Error);
        }
    }
    let (i, Some(pin)) = slot else {
        return Some(PickDecision::Vanilla);
    };
    if let Some(stuck) = stuck {
        BusDeclumpStats::bump(&stats.stuck_skips);
        if st.bus.note_stuck(i, stuck) {
            BusDeclumpStats::bump(&stats.stuck_drops);
        }
        return Some(PickDecision::Vanilla);
    }
    st.bus.note_moving(i);
    let cur = ((call.link << 1) | call.dir) as i32;
    if cur == pin.target_link_end {
        return Some(PickDecision::Vanilla);
    }
    let Ok(mut cands) = legal() else {
        stats.record_error();
        return Some(PickDecision::Error);
    };
    super::retain_mapped(st.ctrl.route_cache(), &mut cands);
    let OdRuntimeState {
        ctrl, graph, bus, ..
    } = st;
    let route = ctrl.route_cache_mut();
    let mut best: Option<(f32, i32)> = None;
    let mut vanilla_cost = f32::INFINITY;
    for &k in &cands {
        if k < 0 {
            continue;
        }
        let c = route.target_cost(cur, k, pin.target_link_end, graph);
        if k == call.vanilla {
            vanilla_cost = c;
        }
        if c.is_finite()
            && best.is_none_or(|(bc, bk)| {
                c < bc || (c == bc && k == call.vanilla && bk != call.vanilla)
            })
        {
            best = Some((c, k));
        }
    }
    Some(match best {
        None => {
            bus.exhaust(i);
            BusDeclumpStats::bump(&stats.steer_unreachable);
            PickDecision::Unreachable
        }
        Some((c, _)) if c >= vanilla_cost => {
            BusDeclumpStats::bump(&stats.steer_kept);
            PickDecision::Kept
        }
        Some((_, k)) => {
            BusDeclumpStats::bump(&stats.steer_overrides);
            PickDecision::Override(k)
        }
    })
}

#[cfg(test)]
mod tests {
    use super::super::{OdPersistConfig, OdRuntimeState, OdShared, before_scan_stop_with};
    use super::*;
    use crate::bus_dispatch::{BusHookStats, BusLayout, BusShared, Sc13BusStatus};
    use crate::testkit::od::typed::ring_graph;
    use crate::testkit::od::{
        BUS_T1_ENTRY, BUS_T2_ENTRY, COACH_ENTRY, OdWorld, SCHOOL_BUS_ENTRY, VEH, WORKER_IDS, target,
    };

    /// §36.4 pool `36` (Riverbend bus-stop pool holding unit 342's hub).
    const K36: u32 = 36;
    /// A second bus pool (`610`) with an idle stop: never an alternative
    /// for a pool-36 clump.
    const K610: u32 = 610;
    /// Fixture stand-in for Riverbend wp `16075` (unit 342's hub, he 8).
    const HUB: u32 = 175;
    /// Idle stop on the hub's own link end (he 8): last resort only.
    const IDLE_SAME: u32 = 176;
    /// Stand-in for Riverbend wp `30710`: idle, two links on from the hub
    /// (he 6, `hub -> he 4 -> he 6`).
    const IDLE_A: u32 = 310;
    /// The idle stop of pool 36 nearest the hub on the directed field
    /// (he 4, right after the hub's link `n0 -> n2`).
    const IDLE_B: u32 = 311;
    /// Idle stop of pool 610 (he 2).
    const OTHER_POOL: u32 = 320;
    /// Riverbend live capacity of every stop.
    const CAP: i32 = 125;

    /// Bus / other transactions (index, entry, created tick).
    const BUS1: u32 = 1;
    const BUS2: u32 = 2;
    const BUS3: u32 = 3;
    const BUS4: u32 = 4;
    const BUS5: u32 = 5;
    const CAR: u32 = 9;
    const SCHOOL: u32 = 10;
    const COACH: u32 = 11;

    fn cfg() -> OdPersistConfig {
        OdPersistConfig {
            max_transactions: 128,
            max_units: 64,
            max_assignments: 64,
            route_cache_slots: 4,
            max_graph_edges: 64,
            ..OdPersistConfig::default()
        }
    }

    /// Bus-only (`SC13_OD_PERSIST=0`) shared state: hooks live, bus armed,
    /// commuter OD disarmed.
    fn shared() -> OdShared {
        let sh = OdShared::new();
        assert!(sh.configure(target(), cfg()));
        sh.try_with_state(|st| {
            st.graph = ring_graph();
            let OdRuntimeState { ctrl, graph, .. } = st;
            ctrl.sync_route_graph_identity(graph);
        })
        .unwrap();
        assert!(!sh.bus_active(), "not armed before the hooks are live");
        assert!(sh.set_steering(crate::testkit::hyst::target(), true));
        assert!(sh.arm_bus(BusLayout::EA_10_3_6_0, true));
        assert!(sh.bus_active() && !sh.steering_active() && sh.hooks_wanted());
        sh
    }

    fn world() -> OdWorld {
        let mut w = OdWorld::new();
        w.add_pool(K36, 0, 10);
        w.add_pool(K610, 1, 10);
        // Stop-list order: the hub link (he 8) first, so a naive
        // first-found pick would take IDLE_SAME.
        w.add_stop(K36, 0, 4, 0, HUB, 342);
        w.add_stop(K36, 0, 4, 0, IDLE_SAME, 343);
        w.add_stop(K36, 0, 2, 0, IDLE_B, 344);
        w.add_stop(K36, 0, 3, 0, IDLE_A, 345);
        w.add_stop(K610, 1, 1, 0, OTHER_POOL, 346);
        for wp in [HUB, IDLE_SAME, IDLE_A, IDLE_B, OTHER_POOL] {
            w.set_waypoint(wp, CAP, 0);
        }
        for (idx, entry, tick) in [
            (BUS1, BUS_T1_ENTRY, 100),
            (BUS2, BUS_T2_ENTRY, 200),
            (BUS3, BUS_T1_ENTRY, 300),
            (BUS4, BUS_T2_ENTRY, 400),
            (BUS5, BUS_T1_ENTRY, 500),
            (SCHOOL, SCHOOL_BUS_ENTRY, 600),
            (COACH, COACH_ENTRY, 700),
        ] {
            w.add_transport_trip(idx, entry, tick);
        }
        w.add_trip(CAR, 1, 800, &[(WORKER_IDS[0], 1)]);
        w.set_queue(CAR, &[]);
        w
    }

    fn armed() -> (OdShared, OdWorld) {
        let sh = shared();
        let w = world();
        assert_eq!(
            sh.refresh_bus_entries(&w.mem, VEH),
            Some([BUS_T1_ENTRY, BUS_T2_ENTRY]),
            "bust1 / bust2 resolved from the TransportEntry deque"
        );
        assert_eq!(sh.refresh_bus_entries(&w.mem, VEH), None, "once per city");
        (sh, w)
    }

    fn scan(idx: u32, wp: u32) -> ScanStopCall {
        ScanStopCall {
            veh: VEH,
            agent: OdWorld::agent(idx),
            entry: OdWorld::entry(wp),
            reserve: true,
        }
    }

    fn run(sh: &OdShared, s: &BusHookStats, w: &OdWorld, idx: u32, wp: u32) -> ReserveDecision {
        before_scan_stop_with(sh, Some(s), false, &w.mem, &scan(idx, wp))
    }

    /// A `HystEngine` listing fixed candidates.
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

    /// `PickNext` for `idx` arriving at n0 on he 1 (`n1 -> n0`):
    /// candidates he 7 (`n0 -> n3`, vanilla) and he 8 (`n0 -> n2`).
    fn pick(sh: &OdShared, w: &mut OdWorld, idx: u32, eng: &mut Cands) -> PickDecision {
        let pool = OdWorld::pool_addr(0);
        for he in [7, 8] {
            w.set_pool_g(0, he, 50.0);
        }
        let (frame, u_flag) = w.pick_frame(idx, 1, pool);
        let call = PickNextCall {
            veh: VEH,
            esi: OdWorld::agent(idx),
            frame,
            pool,
            u_flag,
            link: 0,
            dir: 1,
            vanilla: 7,
        };
        super::super::after_pick_next(sh, false, &w.mem, eng, &call)
    }

    /// §36.5 [R1]: a city bus's `reserve == 0` probe of a clumped hub is
    /// never diverted (no pin, no bus counter, no `Sc13BusStatus` outcome);
    /// the real reservation right after it is.
    #[test]
    fn reserve_zero_probe_skips_bus_clump_diversion() {
        let (sh, mut w) = armed();
        let bus = BusShared::new();
        let s = &bus.stats;
        w.set_queue(BUS1, &[HUB]);
        w.set_waypoint(HUB, CAP, 41);
        let before = (sh.bus_declump_stats(), s.snapshot());
        for _ in 0..3 {
            let probe = ScanStopCall {
                reserve: false,
                ..scan(BUS2, HUB)
            };
            assert_eq!(
                before_scan_stop_with(&sh, Some(s), false, &w.mem, &probe),
                ReserveDecision::PassThroughVanilla
            );
        }
        assert_eq!(sh.bus_pin(BUS2), None, "a probe never pins");
        assert_eq!(sh.active_bus_pins(), 0);
        assert_eq!(
            (sh.bus_declump_stats(), s.snapshot()),
            before,
            "probes are invisible to the bus counters"
        );
        assert_eq!(sh.select_diag().probe_skips, 3);
        // The real reservation is a clump: diverted to an idle stop.
        assert_eq!(run(&sh, s, &w, BUS2, HUB), ReserveDecision::RejectOtherStop);
        assert!(sh.bus_pin(BUS2).is_some());
        assert_eq!(sh.bus_declump_stats().clumps, 1);
        // A pinned bus's probe of another contested stop: still untouched.
        let pinned_probe = ScanStopCall {
            reserve: false,
            ..scan(BUS2, HUB)
        };
        let pinned_before = sh.bus_declump_stats();
        assert_eq!(
            before_scan_stop_with(&sh, Some(s), false, &w.mem, &pinned_probe),
            ReserveDecision::PassThroughVanilla
        );
        assert_eq!(sh.bus_declump_stats(), pinned_before);
        assert_eq!(sh.select_diag().probe_skips, 4);
    }

    #[test]
    fn riverbend_unit_342_clump_is_split_across_idle_stops_of_the_same_pool() {
        let (sh, mut w) = armed();
        let bus = BusShared::new();
        let s = &bus.stats;
        // The fixture's geometry on the directed live field, FROM the hub
        // (he 8, `n0 -> n2`): IDLE_B (he 4, `n2 -> n3`) is nearer than
        // IDLE_A (he 6, `n3 -> n0`). (The reverse direction ranks them the
        // other way round: the old, reversed `field_cost` arguments.)
        sh.try_with_state(|st| {
            let OdRuntimeState { ctrl, graph, .. } = st;
            let r = ctrl.route_cache_mut();
            assert!(r.field_cost(8, 4, graph) < r.field_cost(8, 6, graph));
            assert!(r.field_cost(6, 8, graph) < r.field_cost(4, 8, graph));
        })
        .unwrap();

        // Bus #1: the hub is uncontested (occ+4 == 0): vanilla reserves it.
        assert_eq!(
            run(&sh, s, &w, BUS1, HUB),
            ReserveDecision::PassThroughVanilla
        );
        w.set_queue(BUS1, &[HUB]);
        w.set_waypoint(HUB, CAP, 41);
        // Its own queued stop: always vanilla.
        assert_eq!(
            run(&sh, s, &w, BUS1, HUB),
            ReserveDecision::PassThroughVanilla
        );

        // Non-buses on the clumped hub: untouched, not counted.
        let before = s.snapshot();
        for idx in [CAR, SCHOOL, COACH] {
            assert_eq!(
                run(&sh, s, &w, idx, HUB),
                ReserveDecision::PassThroughVanilla,
                "trip {idx}"
            );
            assert_eq!(sh.bus_pin(idx), None);
        }
        assert_eq!(
            s.snapshot(),
            before,
            "cars / school buses / coaches uncounted"
        );

        // Bus #2: occ+4 = 41 > 0 -> clump: al = 0, pinned to IDLE_B
        // (different link end, nearest FROM the hub, same pool).
        assert_eq!(run(&sh, s, &w, BUS2, HUB), ReserveDecision::RejectOtherStop);
        let p2 = sh.bus_pin(BUS2).expect("bus #2 pinned");
        assert_eq!(
            (
                p2.target_wp,
                p2.target_link_end,
                p2.pool_key,
                p2.from_wp,
                p2.stamp
            ),
            (IDLE_B, 4, K36, HUB, 200)
        );

        // Bus #3 while bus #2 still heads to IDLE_B: a third stop, never a
        // double pin.
        assert_eq!(run(&sh, s, &w, BUS3, HUB), ReserveDecision::RejectOtherStop);
        assert_eq!(
            sh.bus_pin(BUS3).map(|p| (p.target_wp, p.target_link_end)),
            Some((IDLE_A, 6))
        );
        // Bus #4: only the hub's own link end is left.
        assert_eq!(run(&sh, s, &w, BUS4, HUB), ReserveDecision::RejectOtherStop);
        assert_eq!(sh.bus_pin(BUS4).map(|p| p.target_wp), Some(IDLE_SAME));
        // Bus #5: every pool-36 stop is reserved or pinned (pool 610's idle
        // stop is not an alternative): fail open, never strand.
        assert_eq!(
            run(&sh, s, &w, BUS5, HUB),
            ReserveDecision::PassThroughVanilla
        );
        assert_eq!(sh.bus_pin(BUS5), None);

        // PickNext steers bus #2 off vanilla's hop toward IDLE_B's link.
        assert_eq!(
            pick(&sh, &mut w, BUS2, &mut Cands([7, 8, 0, -1], 3)),
            PickDecision::Override(8)
        );
        // ScanStop on its (still idle) target: vanilla reserves it.
        assert_eq!(
            run(&sh, s, &w, BUS2, IDLE_B),
            ReserveDecision::PassThroughVanilla
        );
        assert!(sh.bus_pin(BUS2).is_some(), "kept until queued");
        w.set_queue(BUS2, &[IDLE_B]);
        w.set_waypoint(IDLE_B, CAP, 13);
        // Queued: the episode ends, the slot is freed.
        assert_eq!(
            pick(&sh, &mut w, BUS2, &mut Cands([7, 8, 0, -1], 3)),
            PickDecision::Vanilla
        );
        assert_eq!(sh.bus_pin(BUS2), None);

        let d = sh.bus_declump_stats();
        assert_eq!(
            (
                d.clumps,
                d.no_alternative,
                d.target_accepts,
                d.steer_overrides,
                d.queued_clears
            ),
            (3, 1, 1, 1, 1)
        );
        let st = Sc13BusStatus::capture(&bus, 1, 0);
        // bus1 x2, bus2 x2, bus3, bus4, bus5.
        assert_eq!(
            (
                st.calls,
                st.bus_calls,
                st.promoted,
                st.kept,
                st.errors,
                st.non_bus_skipped
            ),
            (7, 7, 3, 4, 0, 0)
        );
        // Commuter OD counters never see bus pins.
        let o = sh.status(10, 0).unwrap();
        assert_eq!(
            (
                { o.active_pins },
                { o.reserve_filtered },
                { o.pick_overrides },
                { o.errors },
                { o.enabled }
            ),
            (0, 0, 0, 0, 0)
        );
    }

    #[test]
    fn pinned_bus_skips_contested_stops_accepts_idle_ones_and_drops_on_budget() {
        let (sh, mut w) = armed();
        let s = BusHookStats::new();
        w.set_waypoint(HUB, CAP, 41);
        w.set_waypoint(IDLE_SAME, CAP, 24);
        assert_eq!(
            run(&sh, &s, &w, BUS2, HUB),
            ReserveDecision::RejectOtherStop
        );
        assert_eq!(sh.bus_pin(BUS2).map(|p| p.target_wp), Some(IDLE_B));
        // Another uncontested stop on the way: accepted as well.
        assert_eq!(
            run(&sh, &s, &w, BUS2, IDLE_A),
            ReserveDecision::PassThroughVanilla
        );
        // Contested stops: skipped, counted per distinct link only.
        for link in 0..MAX_BUS_REJECT_LINKS as i16 {
            w.set_path0(BUS2, link);
            for wp in [HUB, IDLE_SAME, HUB] {
                assert_eq!(run(&sh, &s, &w, BUS2, wp), ReserveDecision::RejectOtherStop);
            }
        }
        w.set_path0(BUS2, 99);
        assert_eq!(
            run(&sh, &s, &w, BUS2, HUB),
            ReserveDecision::PassThroughVanilla
        );
        assert_eq!(sh.bus_pin(BUS2), None);
        assert!(sh.try_with_state(|st| st.bus.is_exhausted(BUS2)).unwrap());
        // Exhausted: vanilla for the rest of the episode, no re-pin.
        assert_eq!(
            run(&sh, &s, &w, BUS2, HUB),
            ReserveDecision::PassThroughVanilla
        );
        assert_eq!(sh.bus_declump_stats().budget_drops, 1);
        // Once it queued a stop, the next episode may be redirected again.
        w.set_queue(BUS2, &[HUB]);
        assert_eq!(
            run(&sh, &s, &w, BUS2, IDLE_SAME),
            ReserveDecision::PassThroughVanilla
        );
        w.set_queue(BUS2, &[]);
        assert_eq!(
            run(&sh, &s, &w, BUS2, HUB),
            ReserveDecision::RejectOtherStop
        );
        assert_eq!(sh.bus_pin(BUS2).map(|p| p.target_wp), Some(IDLE_B));
        // Target reserved by another bus meanwhile: pin dropped, vanilla.
        w.set_waypoint(IDLE_B, CAP, 5);
        assert_eq!(
            run(&sh, &s, &w, BUS2, HUB),
            ReserveDecision::PassThroughVanilla
        );
        assert_eq!(sh.bus_declump_stats().target_drops, 1);
        let snap = s.snapshot();
        assert_eq!((snap.promoted, snap.errors), (2, 0));
        // P1: a target reserved meanwhile is dropped even when the bus is
        // scanning the target itself (never a blind accept).
        w.set_waypoint(IDLE_B, CAP, 0);
        assert_eq!(
            run(&sh, &s, &w, BUS3, HUB),
            ReserveDecision::RejectOtherStop
        );
        let t3 = sh.bus_pin(BUS3).expect("bus #3 pinned").target_wp;
        w.set_waypoint(t3, CAP, 9);
        let before = sh.bus_declump_stats();
        assert_eq!(
            run(&sh, &s, &w, BUS3, t3),
            ReserveDecision::PassThroughVanilla
        );
        let after = sh.bus_declump_stats();
        assert_eq!(
            (
                after.target_accepts - before.target_accepts,
                after.target_drops - before.target_drops
            ),
            (0, 1)
        );
        assert_eq!(sh.bus_pin(BUS3), None);
    }

    /// P1: a stationary pinned bus re-scanning contested stops on ONE link
    /// drops its pin after [`MAX_BUS_TOTAL_REJECTS`] skips.
    #[test]
    fn pinned_bus_total_reject_cap_on_one_link() {
        let (sh, mut w) = armed();
        let s = BusHookStats::new();
        w.set_waypoint(HUB, CAP, 41);
        w.set_waypoint(IDLE_SAME, CAP, 24);
        assert_eq!(
            run(&sh, &s, &w, BUS2, HUB),
            ReserveDecision::RejectOtherStop
        );
        w.set_path0(BUS2, 3);
        for i in 0..MAX_BUS_TOTAL_REJECTS {
            assert_eq!(
                run(&sh, &s, &w, BUS2, IDLE_SAME),
                ReserveDecision::RejectOtherStop,
                "skip {i}"
            );
        }
        assert_eq!(
            run(&sh, &s, &w, BUS2, IDLE_SAME),
            ReserveDecision::PassThroughVanilla
        );
        assert_eq!(sh.bus_pin(BUS2), None);
        assert_eq!(sh.bus_declump_stats().budget_drops, 1);
    }

    /// P1: the clumped stop's pool has no idle stop: the episode is
    /// remembered (exhausted) and the pool is never rescanned for it.
    #[test]
    fn no_alternative_is_cached_for_the_episode() {
        let (sh, mut w) = armed();
        let s = BusHookStats::new();
        for wp in [HUB, IDLE_SAME, IDLE_A, IDLE_B] {
            w.set_waypoint(wp, CAP, 7);
        }
        assert_eq!(
            run(&sh, &s, &w, BUS2, HUB),
            ReserveDecision::PassThroughVanilla
        );
        assert!(sh.try_with_state(|st| st.bus.is_exhausted(BUS2)).unwrap());
        // An idle stop appears: still vanilla for this episode (no rescan).
        w.set_waypoint(IDLE_A, CAP, 0);
        assert_eq!(
            run(&sh, &s, &w, BUS2, IDLE_SAME),
            ReserveDecision::PassThroughVanilla
        );
        assert_eq!(sh.bus_declump_stats().no_alternative, 1);
        // Next episode (queued, then empty again): redirected.
        w.set_queue(BUS2, &[HUB]);
        let _ = run(&sh, &s, &w, BUS2, HUB);
        w.set_queue(BUS2, &[]);
        assert_eq!(
            run(&sh, &s, &w, BUS2, HUB),
            ReserveDecision::RejectOtherStop
        );
        assert_eq!(sh.bus_pin(BUS2).map(|p| p.target_wp), Some(IDLE_A));
    }

    /// P1: a directed road graph — the hub's stop pool has a stop that is
    /// reachable FROM the hub and one that only reaches the hub (but cannot
    /// be reached from it). The reachable one is chosen, the unreachable
    /// one discarded (the old reversed `field_cost(alt, hub)` ranked them
    /// the other way round).
    #[test]
    fn directed_field_discards_unreachable_stops() {
        use traffic_solver::graph::{EdgeSpec, TopologyEditor};
        // Slots (identity half-edges): 0 hub `n0 -> n1`, 2 `n1 -> n2`
        // (reachable from the hub), 4 `n3 -> n0` (reaches the hub only);
        // odd slots are disconnected one-way stubs.
        let mut ed = TopologyEditor::new(1);
        let n: Vec<_> = (0..10)
            .map(|i| ed.add_node(i as f32 * 100.0, 0.0).unwrap())
            .collect();
        for (a, b) in [(0, 1), (4, 5), (1, 2), (6, 7), (3, 0), (8, 9)] {
            ed.add_edge(EdgeSpec::road(n[a], n[b], 100.0, 50)).unwrap();
        }
        let graph = ed.freeze().unwrap();
        let sh = OdShared::new();
        assert!(sh.configure(target(), cfg()));
        sh.try_with_state(|st| {
            st.graph = graph;
            let OdRuntimeState { ctrl, graph, .. } = st;
            ctrl.sync_route_graph_identity(graph);
            let r = ctrl.route_cache_mut();
            assert!(r.field_cost(0, 2, graph).is_finite(), "hub -> reachable");
            assert!(r.field_cost(0, 4, graph).is_infinite(), "hub -/-> other");
            assert!(r.field_cost(4, 0, graph).is_finite(), "other -> hub only");
            assert!(r.field_cost(2, 0, graph).is_infinite());
        })
        .unwrap();
        assert!(sh.set_steering(crate::testkit::hyst::target(), true));
        assert!(sh.arm_bus(BusLayout::EA_10_3_6_0, true));
        const REACH: u32 = 410;
        const UNREACH: u32 = 411;
        let mut w = OdWorld::new();
        w.add_pool(K36, 0, 10);
        w.add_stop(K36, 0, 0, 0, HUB, 342);
        // Stop-list order puts the unreachable stop first.
        w.add_stop(K36, 0, 2, 0, UNREACH, 343);
        w.add_stop(K36, 0, 1, 0, REACH, 344);
        for wp in [REACH, UNREACH] {
            w.set_waypoint(wp, CAP, 0);
        }
        w.set_waypoint(HUB, CAP, 41);
        w.add_transport_trip(BUS2, BUS_T2_ENTRY, 200);
        w.add_transport_trip(BUS3, BUS_T1_ENTRY, 300);
        assert!(sh.refresh_bus_entries(&w.mem, VEH).is_some());
        let s = BusHookStats::new();
        assert_eq!(
            run(&sh, &s, &w, BUS2, HUB),
            ReserveDecision::RejectOtherStop
        );
        assert_eq!(
            sh.bus_pin(BUS2).map(|p| (p.target_wp, p.target_link_end)),
            Some((REACH, 2))
        );
        // Only the unreachable stop left idle: never a fallback target.
        assert_eq!(
            run(&sh, &s, &w, BUS3, HUB),
            ReserveDecision::PassThroughVanilla
        );
        assert_eq!(sh.bus_pin(BUS3), None);
        assert_eq!(sh.bus_declump_stats().no_alternative, 1);
    }

    #[test]
    fn unreachable_target_drops_the_pin_and_bad_memory_fails_open() {
        let (sh, mut w) = armed();
        let s = BusHookStats::new();
        w.set_waypoint(HUB, CAP, 41);
        assert_eq!(
            run(&sh, &s, &w, BUS3, HUB),
            ReserveDecision::RejectOtherStop
        );
        // No legal candidate reaches the target: drop, vanilla.
        assert_eq!(
            pick(&sh, &mut w, BUS3, &mut Cands([-1; 4], 0)),
            PickDecision::Unreachable
        );
        assert_eq!(sh.bus_pin(BUS3), None);
        assert_eq!(
            run(&sh, &s, &w, BUS3, HUB),
            ReserveDecision::PassThroughVanilla
        );
        // Malformed `agent + 0xcc` queue: error, vanilla.
        let q = OdWorld::agent(BUS4) + target().layout.agent_waypoint_queue_offset;
        w.mem.poke(q + 4, w.mem.read_pod::<u32>(q).unwrap() + 7);
        assert_eq!(
            run(&sh, &s, &w, BUS4, HUB),
            ReserveDecision::PassThroughVanilla
        );
        assert_eq!(s.snapshot().errors, 1);
        // No occupancy node on the scanned stop: vanilla rejects it anyway.
        assert_eq!(
            run(&sh, &s, &w, BUS5, 400),
            ReserveDecision::PassThroughVanilla
        );
        assert_eq!(sh.bus_pin(BUS5), None);
    }

    #[test]
    fn declump_follows_its_own_flag_in_shadow_combined_and_disarmed_modes() {
        // Combined with commuter OD in shadow mode: buses still de-clump.
        let (sh, mut w) = armed();
        sh.set_enabled(true);
        sh.set_shadow(true);
        assert!(!sh.steering_active() && sh.bus_active());
        w.set_waypoint(HUB, CAP, 41);
        let s = BusHookStats::new();
        assert_eq!(
            run(&sh, &s, &w, BUS2, HUB),
            ReserveDecision::RejectOtherStop
        );
        // Combined with active commuter OD: same.
        sh.set_shadow(false);
        assert!(sh.steering_active() && sh.bus_active());
        assert_eq!(
            run(&sh, &s, &w, BUS3, HUB),
            ReserveDecision::RejectOtherStop
        );
        // Kill switch: vanilla.
        assert_eq!(
            before_scan_stop_with(&sh, Some(&s), true, &w.mem, &scan(BUS4, HUB)),
            ReserveDecision::PassThroughVanilla
        );
        // Disarmed bus: vanilla (commuter path has no pins).
        sh.disarm_bus();
        assert!(!sh.bus_active());
        assert_eq!(
            run(&sh, &s, &w, BUS4, HUB),
            ReserveDecision::PassThroughVanilla
        );
        // Hooks not live: bus never acts.
        let (sh, w) = armed();
        sh.disarm_steering();
        assert!(!sh.bus_active() && !sh.hooks_wanted());
        assert_eq!(
            run(&sh, &s, &w, BUS4, HUB),
            ReserveDecision::PassThroughVanilla
        );
        assert_eq!(s.snapshot().promoted, 2);
        // Unresolved city-bus entries: vanilla (no bus identified).
        let sh = shared();
        let w = world();
        assert_eq!(
            run(&sh, &s, &w, BUS4, HUB),
            ReserveDecision::PassThroughVanilla
        );
        // Drain clears everything.
        sh.clear_state();
        assert!(!sh.bus_active());
    }

    #[test]
    fn pin_table_is_bounded_and_recycled_slots_never_inherit_a_pin() {
        let mut t = BusDeclumpState::new();
        let pin = |i: u32| BusPin {
            trans_idx: i,
            stamp: 7,
            target_wp: 1000 + i,
            target_link_end: 2,
            pool_key: K36,
            from_wp: HUB,
            reject_links: 0,
            total_rejects: 0,
            last_link: i32::MIN,
            stuck_skips: 0,
        };
        for i in 0..(MAX_BUS_PINS as u32 + 10) {
            t.tick();
            t.pin(pin(i));
        }
        assert_eq!(t.active_count(), MAX_BUS_PINS as u32);
        let last = MAX_BUS_PINS as u32 + 9;
        assert!(
            matches!(t.lookup(last, 7), BusPinLookup::Active(_, p) if p.target_wp == 1000 + last)
        );
        assert!(t.targeted_by_other(1000 + last, 0));
        assert!(!t.targeted_by_other(1000 + last, last));
        // Recycled transaction slot (new creation tick): freed, no pin.
        assert_eq!(t.lookup(last, 8), BusPinLookup::None);
        assert_eq!(t.pin_of(last), None);
        // Stale slots expire.
        for _ in 0..=BUS_PIN_TTL {
            t.tick();
        }
        assert_eq!(t.active_count(), 0);
        t.on_city_reload();
        assert_eq!((t.slot_count(), t.has_entries()), (0, false));
    }

    /// The car standstill thresholds apply to pinned buses: fresh spawn
    /// (0 s) and a short stop (5 s) stay steered, a normal red light
    /// (15 s) gets vanilla's escape with the pin kept, a prolonged jam
    /// (25 s) drops the pin for the episode.
    #[test]
    fn bus_standstill_thresholds_steer_skip_or_drop_the_pin() {
        let (sh, mut w) = armed();
        let s = BusHookStats::new();
        w.set_waypoint(HUB, CAP, 41);
        assert_eq!(
            run(&sh, &s, &w, BUS2, HUB),
            ReserveDecision::RejectOtherStop
        );
        let cands = || Cands([7, 8, 0, -1], 3);
        for (elapsed, name) in [(0.0f32, "fresh spawn"), (5.0, "short stop")] {
            w.set_motion(BUS2, 0.0, 5.0);
            w.set_stopped_elapsed(BUS2, elapsed);
            assert_eq!(
                pick(&sh, &mut w, BUS2, &mut cands()),
                PickDecision::Override(8),
                "{name}: steered"
            );
        }
        w.set_motion(BUS2, 0.0, 5.0);
        w.set_stopped_elapsed(BUS2, 15.0);
        assert_eq!(pick(&sh, &mut w, BUS2, &mut cands()), PickDecision::Vanilla);
        assert!(sh.bus_pin(BUS2).is_some(), "normal red light keeps the pin");
        w.set_stopped_elapsed(BUS2, 25.0);
        assert_eq!(pick(&sh, &mut w, BUS2, &mut cands()), PickDecision::Vanilla);
        assert_eq!(sh.bus_pin(BUS2), None, "prolonged jam drops the pin");
        assert!(sh.try_with_state(|st| st.bus.is_exhausted(BUS2)).unwrap());
        let d = sh.bus_declump_stats();
        assert_eq!((d.stuck_skips, d.stuck_drops), (2, 1));
    }

    /// Fix 2: a pinned city bus in a stuck / stop-line re-plan of a medium
    /// standstill is never overridden (vanilla's escape runs); five
    /// consecutive stuck re-plans drop the pin for the episode. Moving
    /// again, it is steered as usual.
    #[test]
    fn stuck_stopped_bus_replan_is_not_overridden() {
        let (sh, mut w) = armed();
        let s = BusHookStats::new();
        w.set_waypoint(HUB, CAP, 41);
        assert_eq!(
            run(&sh, &s, &w, BUS2, HUB),
            ReserveDecision::RejectOtherStop
        );
        let cands = || Cands([7, 8, 0, -1], 3);
        w.set_motion(BUS2, 0.0, 5.0);
        assert_eq!(pick(&sh, &mut w, BUS2, &mut cands()), PickDecision::Vanilla);
        assert!(
            sh.bus_pin(BUS2).is_some(),
            "one stuck re-plan keeps the pin"
        );
        w.set_motion(BUS2, 10.0, 5.0);
        assert_eq!(
            pick(&sh, &mut w, BUS2, &mut cands()),
            PickDecision::Override(8)
        );
        w.set_motion(BUS2, 0.0, 0.0);
        for _ in 0..super::super::MAX_PIN_STUCK_SKIPS {
            assert_eq!(pick(&sh, &mut w, BUS2, &mut cands()), PickDecision::Vanilla);
        }
        assert_eq!(sh.bus_pin(BUS2), None, "jammed bus pin failed open");
        assert!(sh.try_with_state(|st| st.bus.is_exhausted(BUS2)).unwrap());
        let d = sh.bus_declump_stats();
        assert_eq!(
            (d.stuck_skips, d.stuck_drops),
            (1 + u64::from(super::super::MAX_PIN_STUCK_SKIPS), 1)
        );
    }

    /// P1-7: v4.2b `H_i` and the stop-line nudge judge a pinned city bus
    /// on its idle stop's live field (bus-only mode, commuter OD disarmed),
    /// never on vanilla pool `g` pulling it back to the hub.
    #[test]
    fn pinned_bus_is_judged_on_its_target_field_by_hysteresis() {
        use super::super::{OdSteer, PinnedCosts};
        use crate::hyst_replan::PinnedSteer;
        let (sh, mut w) = armed();
        let s = BusHookStats::new();
        w.set_waypoint(HUB, CAP, 41);
        let mut costs = [0.0f32; 4];
        let keys = [7, 8, -1, -1];
        let steer = |sh: &OdShared, w: &OdWorld, tripped: bool, costs: &mut [f32; 4]| {
            OdSteer {
                shared: sh,
                mem: &w.mem,
                tripped,
            }
            .pinned_costs(VEH, BUS2, 1, &keys, 2, 7, costs)
        };
        // No bus pin anywhere: lock-free NotPinned (vanilla pool `g`).
        assert_eq!(sh.active_bus_pins(), 0);
        assert_eq!(steer(&sh, &w, false, &mut costs), PinnedCosts::NotPinned);
        assert_eq!(
            run(&sh, &s, &w, BUS2, HUB),
            ReserveDecision::RejectOtherStop
        );
        assert_eq!(sh.active_bus_pins(), 1);
        let pin = sh.bus_pin(BUS2).unwrap();
        // he 1 (n1 -> n0): he 8 (n0 -> n2) heads straight for the idle stop
        // on he 4; the committed he 7 (n0 -> n3) does not.
        let PinnedCosts::Steered { committed } = steer(&sh, &w, false, &mut costs) else {
            panic!("pinned bus must be steered");
        };
        assert_eq!(pin.target_link_end, 4);
        assert!(costs[1] < costs[0] && committed == costs[0], "{costs:?}");
        // Another (unpinned) bus and the kill switch: vanilla.
        assert_eq!(
            OdSteer {
                shared: &sh,
                mem: &w.mem,
                tripped: false,
            }
            .pinned_costs(VEH, BUS3, 1, &keys, 2, 7, &mut costs),
            PinnedCosts::NotPinned
        );
        assert_eq!(steer(&sh, &w, true, &mut costs), PinnedCosts::NotPinned);
        // On its target link end: no field (never pulled off by pool `g`).
        assert_eq!(
            OdSteer {
                shared: &sh,
                mem: &w.mem,
                tripped: false,
            }
            .pinned_costs(VEH, BUS2, 4, &keys, 2, 7, &mut costs),
            PinnedCosts::PinnedNoField
        );
    }
}
