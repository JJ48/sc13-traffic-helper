//! Fixed transit lines and stop / service de-clumping.
//!
//! **Tier 1** fixes the GlassBox behaviour where every bus or garbage truck
//! chases the same nearest demand:
//!
//! * [`StopReservations`]: a `stop_id -> inbound vehicle` table. A vehicle
//!   may target a stop only if no other vehicle is already inbound to it.
//! * [`RecentStops`]: a per-vehicle ring buffer of recently served stops.
//!   A vehicle may not go back to a stop it served recently, which removes
//!   `A <-> B` ping-pong loops.
//! * [`ServiceDispatcher`] combines both for buses, garbage and recycling.
//!
//! **Tier 2** adds ordered stop-loop lines ([`Line`]) with cycle time and
//! headway, a holding controller ([`HeadwayController`]) that keeps buses
//! apart, and a `walk + wait + ride + walk` vs. driving mode choice.

use crate::util::{HeapBytes, f32_to_i32_sat};

/// Transit stop or service street-segment identifier.
pub type StopId = u32;

/// Generational vehicle handle.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct VehicleHandle {
    /// Slot in the vehicle table.
    pub slot: u32,
    /// Slot generation.
    pub generation: u32,
}

const NO_VEHICLE: VehicleHandle = VehicleHandle {
    slot: u32::MAX,
    generation: 0,
};

/// `stop_id -> inbound_vehicle` reservation table.
#[derive(Clone, Debug, Default)]
pub struct StopReservations {
    holder: Vec<VehicleHandle>,
}

impl StopReservations {
    /// Creates a table for `stops` stops.
    #[must_use]
    pub fn new(stops: u32) -> Self {
        Self {
            holder: vec![NO_VEHICLE; stops as usize],
        }
    }

    /// Number of stops in the table.
    #[must_use]
    pub fn len(&self) -> usize {
        self.holder.len()
    }

    /// Returns `true` if the table has no stops.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.holder.is_empty()
    }

    /// Returns `true` if `stop` is inside the table.
    #[must_use]
    pub fn contains_stop(&self, stop: StopId) -> bool {
        (stop as usize) < self.holder.len()
    }

    /// Grows the table to at least `stops` stops.
    pub fn ensure(&mut self, stops: u32) {
        if self.holder.len() < stops as usize {
            self.holder.resize(stops as usize, NO_VEHICLE);
        }
    }

    /// Reserves `stop` for `vehicle`. Returns `false` if another vehicle holds
    /// it or the stop does not exist.
    pub fn try_reserve(&mut self, stop: StopId, vehicle: VehicleHandle) -> bool {
        match self.holder.get_mut(stop as usize) {
            Some(h) if *h == NO_VEHICLE || *h == vehicle => {
                *h = vehicle;
                true
            }
            _ => false,
        }
    }

    /// Releases `stop` if `vehicle` holds it.
    pub fn release(&mut self, stop: StopId, vehicle: VehicleHandle) -> bool {
        match self.holder.get_mut(stop as usize) {
            Some(h) if *h == vehicle => {
                *h = NO_VEHICLE;
                true
            }
            _ => false,
        }
    }

    /// Vehicle inbound to `stop`, if any.
    #[must_use]
    pub fn holder(&self, stop: StopId) -> Option<VehicleHandle> {
        self.holder
            .get(stop as usize)
            .copied()
            .filter(|&h| h != NO_VEHICLE)
    }

    /// Drops reservations whose vehicle is no longer alive (despawned or
    /// slot reused). Returns the number dropped.
    pub fn purge(&mut self, mut is_alive: impl FnMut(VehicleHandle) -> bool) -> u32 {
        let mut n = 0;
        for h in &mut self.holder {
            if *h != NO_VEHICLE && !is_alive(*h) {
                *h = NO_VEHICLE;
                n += 1;
            }
        }
        n
    }

    /// Heap bytes owned.
    #[must_use]
    pub fn heap_bytes(&self) -> u64 {
        self.holder.heap_bytes()
    }
}

/// Fixed-size ring buffer of recently served stops.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RecentStops<const N: usize> {
    buf: [StopId; N],
    len: u8,
    head: u8,
}

impl<const N: usize> Default for RecentStops<N> {
    fn default() -> Self {
        const { assert!(N > 0 && N < 256, "ring size must be 1..=255") };
        Self {
            buf: [StopId::MAX; N],
            len: 0,
            head: 0,
        }
    }
}

impl<const N: usize> RecentStops<N> {
    /// Records a served stop, evicting the oldest entry when full.
    pub fn push(&mut self, stop: StopId) {
        self.buf[usize::from(self.head)] = stop;
        // N < 256, checked in `default`.
        self.head = u8::try_from((usize::from(self.head) + 1) % N).unwrap_or(0);
        if usize::from(self.len) < N {
            self.len += 1;
        }
    }

    /// Returns `true` if `stop` was served recently.
    #[must_use]
    pub fn contains(&self, stop: StopId) -> bool {
        self.buf[..usize::from(self.len).min(N)].contains(&stop)
    }

    /// Returns `true` if no stop is recorded.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Forgets all entries.
    pub fn clear(&mut self) {
        self.len = 0;
        self.head = 0;
    }
}

/// Load feedback reported when a vehicle finishes serving a stop.
///
/// Engine-observable only: the vehicle's load against its capacity when it
/// leaves, and (when readable) the riders still queued at the stop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StopServiceOutcome {
    /// The vehicle left with spare room and no rider left behind.
    Drained,
    /// The vehicle left full, or riders are still waiting at the stop.
    Overflowing {
        /// Extra vehicles needed to clear the riders left behind (`>= 1`).
        extra_vehicles_needed: u8,
    },
}

impl StopServiceOutcome {
    /// Outcome of a departure with `load` riders on board out of `capacity`:
    /// overflowing if the vehicle left full or riders were left behind
    /// (`riders_left`, when readable). See
    /// [`StopServiceOutcome::from_departure_with_threshold`].
    #[must_use]
    pub fn from_departure(load: u32, capacity: u32, riders_left: Option<u32>) -> Self {
        Self::from_departure_with_threshold(load, capacity, riders_left, 1000)
    }

    /// Like [`StopServiceOutcome::from_departure`], but "full" means a load
    /// of at least `full_permille` / 1000 of `capacity`.
    ///
    /// Riders left behind ask for `ceil(left / capacity)` extra vehicles; a
    /// full departure with an empty (or unreadable) queue asks for one.
    #[must_use]
    pub fn from_departure_with_threshold(
        load: u32,
        capacity: u32,
        riders_left: Option<u32>,
        full_permille: u32,
    ) -> Self {
        let left = riders_left.unwrap_or(0);
        let full = capacity > 0
            && u64::from(load) * 1000 >= u64::from(capacity) * u64::from(full_permille.max(1));
        if left == 0 && !full {
            return Self::Drained;
        }
        let need = left.div_ceil(capacity.max(1)).clamp(1, u32::from(u8::MAX));
        Self::Overflowing {
            extra_vehicles_needed: u8::try_from(need).unwrap_or(u8::MAX),
        }
    }

    /// Returns `true` for [`StopServiceOutcome::Overflowing`].
    #[must_use]
    pub const fn is_overflowing(self) -> bool {
        matches!(self, Self::Overflowing { .. })
    }
}

/// Rolling fleet saturation: a fixed-point EWMA of the share of recent
/// departures that left a stop overflowing. Integer-only, so it is
/// deterministic and allocation-free.
///
/// The EWMA may be asymmetric: a smaller `rise_shift` reacts quickly when
/// a peak starts, a larger `fall_shift` keeps the fleet focused until the
/// peak is really over.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FleetPressure {
    /// EWMA in Q16 (`0..=65_536`).
    q16: u32,
    /// Smoothing on overflowing departures: `alpha = 2^-rise_shift`.
    rise_shift: u8,
    /// Smoothing on drained departures: `alpha = 2^-shift`.
    shift: u8,
    /// Departures recorded so far (saturating).
    samples: u32,
}

const PRESSURE_ONE_Q16: u32 = 1 << 16;

impl FleetPressure {
    /// Creates an EWMA with `alpha = 2^-shift` (`shift` clamped to `0..=15`).
    #[must_use]
    pub const fn new(shift: u8) -> Self {
        Self::asymmetric(shift, shift)
    }

    /// Creates an EWMA with `alpha = 2^-rise_shift` on overflowing and
    /// `2^-fall_shift` on drained departures (each clamped to `0..=15`).
    #[must_use]
    pub const fn asymmetric(rise_shift: u8, fall_shift: u8) -> Self {
        Self {
            q16: 0,
            rise_shift: if rise_shift > 15 { 15 } else { rise_shift },
            shift: if fall_shift > 15 { 15 } else { fall_shift },
            samples: 0,
        }
    }

    /// Records one departure.
    pub fn record(&mut self, overflowing: bool) {
        let target = if overflowing { PRESSURE_ONE_Q16 } else { 0 };
        if target >= self.q16 {
            self.q16 += (target - self.q16) >> self.rise_shift;
        } else {
            self.q16 -= (self.q16 - target) >> self.shift;
        }
        self.samples = self.samples.saturating_add(1);
    }

    /// Current saturation in permille (`0..=1000`).
    #[must_use]
    pub const fn permille(&self) -> u32 {
        (self.q16 * 1000) >> 16
    }

    /// Departures recorded so far.
    #[must_use]
    pub const fn samples(&self) -> u32 {
        self.samples
    }

    /// Forgets all history.
    pub fn reset(&mut self) {
        self.q16 = 0;
        self.samples = 0;
    }
}

/// Candidate scan options for [`ServiceDispatcher::choose_next_with`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChooseOptions {
    /// Only the first `lookahead` candidates (in the caller's priority
    /// order) are considered in the main pass.
    pub lookahead: usize,
    /// When the window has no acceptable stop, retry it ignoring the
    /// recent-stop ring (reservations still apply).
    pub relax_recent_in_window: bool,
    /// When the window (and the relaxed retry) fails, scan every candidate.
    pub full_scan_fallback: bool,
}

impl Default for ChooseOptions {
    /// Legacy behaviour: scan everything, never relax the ring.
    fn default() -> Self {
        Self {
            lookahead: usize::MAX,
            relax_recent_in_window: false,
            full_scan_fallback: true,
        }
    }
}

/// Default total concurrent inbound vehicles allowed at an overflowing stop.
///
/// The actual cap of a stop is `1 + extra_vehicles_needed` (so a full
/// departure with nobody left behind opens a second slot), bounded by this.
pub const DEFAULT_MAX_OVERFLOW_SLOTS: u8 = 3;

/// Dispatcher counters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ServiceStats {
    /// Successful target assignments.
    pub assigned: u64,
    /// Candidates skipped because another vehicle was inbound.
    pub skipped_reserved: u64,
    /// Candidates skipped because the vehicle served them recently.
    pub skipped_recent: u64,
    /// Requests with no acceptable candidate (vehicle idles or returns).
    pub idle: u64,
    /// Candidates skipped because the stop id is outside the table.
    pub skipped_invalid: u64,
    /// Calls ignored because the vehicle handle is stale (an older
    /// generation than the slot's current vehicle) or its slot is beyond
    /// the configured vehicle bound.
    pub rejected_vehicle: u64,
    /// Vehicles whose state was dropped by `purge` or `despawn`.
    pub despawned: u64,
    /// Assignments that took an extra slot at an overflowing stop.
    pub overflow_assigned: u64,
    /// Load reports that flagged a stop as overflowing.
    pub overflow_reports: u64,
    /// Load reports that cleared a stop (drained).
    pub drained_reports: u64,
    /// Assignments made only by relaxing the recent-stop ring in the window.
    pub relaxed_recent: u64,
    /// Assignments found only beyond the lookahead window.
    pub beyond_lookahead: u64,
}

/// Default upper bound of vehicle slots tracked by [`ServiceDispatcher`].
pub const DEFAULT_MAX_VEHICLES: u32 = 65_536;

/// Reservation + anti-ping-pong dispatcher for buses and service vehicles.
///
/// Vehicle state is indexed by slot, up to a configurable bound (a corrupt
/// huge slot is ignored instead of allocating gigabytes). A newer generation
/// in a slot replaces the old vehicle's state; a call with an *older*
/// generation (a late callback of a despawned vehicle) is ignored, so it can
/// never release the reservation of the vehicle that now owns the slot.
/// After [`ServiceDispatcher::despawn`] (or [`ServiceDispatcher::purge`])
/// the slot is a tombstone: calls with the despawned generation are
/// ignored too, until a strictly newer generation takes the slot.
#[derive(Clone, Debug)]
pub struct ServiceDispatcher<const N: usize> {
    reservations: StopReservations,
    recent: Vec<RecentStops<N>>,
    generation: Vec<u32>,
    /// `true` once the slot's current generation was despawned.
    despawned: Vec<bool>,
    target: Vec<StopId>,
    /// `true` if the slot's target is held through an overflow slot (not the
    /// primary [`StopReservations`] entry).
    extra_slot: Vec<bool>,
    /// Per stop: concurrent inbound vehicles allowed while it overflows
    /// (`0` = normal one-vehicle exclusivity).
    overflow_cap: Vec<u8>,
    /// Per stop: inbound vehicles holding an overflow slot.
    extra_inbound: Vec<u8>,
    max_overflow_slots: u8,
    pressure: FleetPressure,
    max_vehicles: u32,
    stats: ServiceStats,
}

impl<const N: usize> Default for ServiceDispatcher<N> {
    fn default() -> Self {
        Self {
            reservations: StopReservations::default(),
            recent: Vec::new(),
            generation: Vec::new(),
            despawned: Vec::new(),
            target: Vec::new(),
            extra_slot: Vec::new(),
            overflow_cap: Vec::new(),
            extra_inbound: Vec::new(),
            max_overflow_slots: DEFAULT_MAX_OVERFLOW_SLOTS,
            pressure: FleetPressure::new(3),
            max_vehicles: DEFAULT_MAX_VEHICLES,
            stats: ServiceStats::default(),
        }
    }
}

impl<const N: usize> ServiceDispatcher<N> {
    /// Creates a dispatcher for `stops` stops. All per-stop tables
    /// (reservations, overflow flags and slots) are allocated here.
    #[must_use]
    pub fn new(stops: u32) -> Self {
        Self {
            reservations: StopReservations::new(stops),
            overflow_cap: vec![0; stops as usize],
            extra_inbound: vec![0; stops as usize],
            ..Self::default()
        }
    }

    /// Sets the largest number of vehicle slots tracked (slots `0..max`).
    #[must_use]
    pub fn with_max_vehicles(mut self, max: u32) -> Self {
        self.max_vehicles = max;
        self
    }

    /// Sets the total concurrent inbound vehicles allowed at an overflowing
    /// stop (including the first). `0` or `1` keeps strict exclusivity.
    #[must_use]
    pub fn with_max_overflow_slots(mut self, slots: u8) -> Self {
        self.max_overflow_slots = slots;
        self
    }

    /// Sets the fleet-pressure EWMA smoothing (`alpha = 2^-shift`).
    #[must_use]
    pub fn with_pressure_shift(mut self, shift: u8) -> Self {
        self.pressure = FleetPressure::new(shift);
        self
    }

    /// Sets an asymmetric fleet-pressure EWMA (see
    /// [`FleetPressure::asymmetric`]).
    #[must_use]
    pub fn with_pressure_shifts(mut self, rise_shift: u8, fall_shift: u8) -> Self {
        self.pressure = FleetPressure::asymmetric(rise_shift, fall_shift);
        self
    }

    /// Pre-sizes the per-vehicle tables for slots `0..vehicles` (bounded by
    /// the vehicle limit) so later calls for those slots never allocate.
    pub fn reserve_vehicles(&mut self, vehicles: u32) {
        let n = vehicles.min(self.max_vehicles) as usize;
        if n > 0 {
            self.ensure_slot(n - 1);
        }
    }

    /// Releases the current target reservation of slot `i` (primary entry or
    /// overflow slot) and clears the target.
    fn release_target(&mut self, i: usize, v: VehicleHandle) {
        let target = self.target[i];
        if target == StopId::MAX {
            return;
        }
        if self.extra_slot[i] {
            if let Some(n) = self.extra_inbound.get_mut(target as usize) {
                *n = n.saturating_sub(1);
            }
            self.extra_slot[i] = false;
        } else {
            self.reservations.release(target, v);
        }
        self.target[i] = StopId::MAX;
    }

    /// Releases the state of slot `i` (reservation, ring, target).
    fn drop_state(&mut self, i: usize) {
        let Some(&generation) = self.generation.get(i) else {
            return;
        };
        let old = VehicleHandle {
            slot: u32::try_from(i).unwrap_or(u32::MAX),
            generation,
        };
        self.release_target(i, old);
        if let Some(r) = self.recent.get_mut(i) {
            r.clear();
        }
    }

    /// Grows the per-slot tables to hold slot `i`.
    fn ensure_slot(&mut self, i: usize) {
        if self.recent.len() <= i {
            self.recent.resize(i + 1, RecentStops::default());
            self.generation.resize(i + 1, 0);
            self.despawned.resize(i + 1, false);
            self.target.resize(i + 1, StopId::MAX);
            self.extra_slot.resize(i + 1, false);
        }
    }

    /// Slot index of `v`, or `None` for an out-of-bound slot, a stale
    /// (older-generation) handle or a despawned vehicle.
    fn vehicle_index(&mut self, v: VehicleHandle) -> Option<usize> {
        if v.slot >= self.max_vehicles {
            self.stats.rejected_vehicle += 1;
            return None;
        }
        let i = v.slot as usize;
        self.ensure_slot(i);
        let current = self.generation[i];
        if v.generation < current || (v.generation == current && self.despawned[i]) {
            // Late callback of an older (or despawned) vehicle: ignore it.
            self.stats.rejected_vehicle += 1;
            return None;
        }
        if v.generation > current {
            // New vehicle in a reused slot: drop the old vehicle's state.
            self.drop_state(i);
            self.generation[i] = v.generation;
            self.despawned[i] = false;
        }
        Some(i)
    }

    /// Drops the state of every tracked vehicle for which `is_alive` returns
    /// `false` (despawned, or slot reused), releasing its reservation.
    /// Returns the number of vehicles dropped.
    pub fn purge(&mut self, mut is_alive: impl FnMut(VehicleHandle) -> bool) -> u32 {
        let mut n = 0u32;
        for i in 0..self.generation.len() {
            let generation = self.generation[i];
            let tracked = self.target[i] != StopId::MAX || !self.recent[i].is_empty();
            if self.despawned[i] || (generation == 0 && !tracked) {
                continue;
            }
            let v = VehicleHandle {
                slot: u32::try_from(i).unwrap_or(u32::MAX),
                generation,
            };
            if !is_alive(v) {
                // Tombstone the generation so a late callback cannot
                // re-reserve a stop for it.
                self.despawned[i] = true;
                if tracked {
                    self.drop_state(i);
                    n += 1;
                }
            }
        }
        // Reservations held by handles the dispatcher does not track.
        self.reservations.purge(is_alive);
        self.stats.despawned += u64::from(n);
        n
    }

    /// Drops the state of the despawned vehicle `v`, releases its
    /// reservation and tombstones its generation: later calls with `v` are
    /// ignored until a newer generation takes the slot. A stale handle
    /// (older generation) and a repeated despawn are ignored.
    pub fn despawn(&mut self, v: VehicleHandle) {
        if v.slot >= self.max_vehicles {
            self.stats.rejected_vehicle += 1;
            return;
        }
        let i = v.slot as usize;
        let current = self.generation.get(i).copied().unwrap_or(0);
        if v.generation < current {
            return;
        }
        if v.generation > current || i >= self.generation.len() {
            // Despawn of a vehicle never seen here: tombstone its generation
            // so its late callbacks are ignored. Any older vehicle in the
            // slot is gone too.
            self.ensure_slot(i);
            self.drop_state(i);
            self.generation[i] = v.generation;
            self.despawned[i] = true;
            return;
        }
        if !self.despawned[i] {
            self.drop_state(i);
            self.despawned[i] = true;
            self.stats.despawned += 1;
        }
    }

    /// Current target of `v`, if `v` is the slot's current, live vehicle.
    #[must_use]
    pub fn target_of(&self, v: VehicleHandle) -> Option<StopId> {
        let i = v.slot as usize;
        if self.generation.get(i) != Some(&v.generation)
            || self.despawned.get(i).copied().unwrap_or(false)
        {
            return None;
        }
        self.target.get(i).copied().filter(|&t| t != StopId::MAX)
    }

    /// Returns `true` while `stop` is flagged as overflowing (the last
    /// vehicle left it full or with riders behind).
    #[must_use]
    pub fn is_overflowing(&self, stop: StopId) -> bool {
        self.overflow_cap.get(stop as usize).is_some_and(|&c| c > 0)
    }

    /// Vehicles currently inbound to `stop` (primary holder + overflow slots).
    #[must_use]
    pub fn inbound(&self, stop: StopId) -> u32 {
        u32::from(self.reservations.holder(stop).is_some())
            + u32::from(self.extra_inbound.get(stop as usize).copied().unwrap_or(0))
    }

    /// Rolling fleet saturation fed by [`ServiceDispatcher::arrive_with_outcome`].
    #[must_use]
    pub fn fleet_pressure(&self) -> FleetPressure {
        self.pressure
    }

    /// Concurrent inbound vehicles `stop` accepts right now: `1`, or its
    /// overflow cap while it overflows.
    fn allowed_inbound(&self, stop: StopId) -> u32 {
        u32::from(self.overflow_cap.get(stop as usize).copied().unwrap_or(0)).max(1)
    }

    /// `true` if `v` may head to `stop`: it already holds it, or fewer than
    /// [`Self::allowed_inbound`] vehicles are inbound. Counting every holder
    /// (not just the primary entry) keeps a stop that stopped overflowing
    /// exclusive while an overflow-slot holder is still on its way.
    fn has_room(&self, stop: StopId, v: VehicleHandle) -> bool {
        self.reservations.holder(stop) == Some(v) || self.inbound(stop) < self.allowed_inbound(stop)
    }

    /// Best acceptable `(cost, stop)` among `candidates`.
    fn scan(
        &mut self,
        i: usize,
        v: VehicleHandle,
        candidates: &[(StopId, u32)],
        ignore_recent: bool,
        count: bool,
    ) -> Option<(u32, StopId)> {
        let mut best: Option<(u32, StopId)> = None;
        for &(stop, cost) in candidates {
            if !self.reservations.contains_stop(stop) {
                if count {
                    self.stats.skipped_invalid += 1;
                }
                continue;
            }
            // An overflowing stop is never penalised by the ring: it still
            // has riders waiting.
            if !ignore_recent && self.recent[i].contains(stop) && !self.is_overflowing(stop) {
                if count {
                    self.stats.skipped_recent += 1;
                }
                continue;
            }
            if !self.has_room(stop, v) {
                if count {
                    self.stats.skipped_reserved += 1;
                }
                continue;
            }
            if best.is_none_or(|b| (cost, stop) < b) {
                best = Some((cost, stop));
            }
        }
        best
    }

    /// Chooses the next stop for `v` from `(stop, cost)` candidates.
    ///
    /// Releases `v`'s previous reservation, then reserves the cheapest
    /// candidate that is not reserved by another vehicle and not in `v`'s
    /// recent ring. Returns `None` when no candidate is acceptable.
    ///
    /// A stop flagged as overflowing (see
    /// [`ServiceDispatcher::arrive_with_outcome`]) is exempt from the ring
    /// and accepts up to `max_overflow_slots` inbound vehicles.
    pub fn choose_next(
        &mut self,
        v: VehicleHandle,
        candidates: &[(StopId, u32)],
    ) -> Option<StopId> {
        self.choose_next_with(v, candidates, ChooseOptions::default())
    }

    /// [`ServiceDispatcher::choose_next`] with a bounded lookahead window.
    ///
    /// Pass 1 considers `candidates[..lookahead]`; if nothing is acceptable,
    /// pass 2 (optional) retries the window ignoring the recent ring, and
    /// pass 3 (optional) scans every candidate.
    pub fn choose_next_with(
        &mut self,
        v: VehicleHandle,
        candidates: &[(StopId, u32)],
        opts: ChooseOptions,
    ) -> Option<StopId> {
        let i = self.vehicle_index(v)?;
        self.release_target(i, v);
        let window = &candidates[..opts.lookahead.min(candidates.len())];
        let mut best = self.scan(i, v, window, false, true);
        if best.is_none() && opts.relax_recent_in_window {
            best = self.scan(i, v, window, true, false);
            if best.is_some() {
                self.stats.relaxed_recent += 1;
            }
        }
        if best.is_none() && opts.full_scan_fallback && window.len() < candidates.len() {
            let rest = &candidates[window.len()..];
            best = self.scan(i, v, rest, false, true);
            if best.is_some() {
                self.stats.beyond_lookahead += 1;
            }
        }
        let Some((_, stop)) = best else {
            self.stats.idle += 1;
            return None;
        };
        if !self.reservations.try_reserve(stop, v) {
            // Primary entry held by another vehicle: take an overflow slot
            // (`has_room` already checked the cap).
            if let Some(n) = self.extra_inbound.get_mut(stop as usize) {
                *n = n.saturating_add(1);
            }
            self.extra_slot[i] = true;
            self.stats.overflow_assigned += 1;
        }
        self.target[i] = stop;
        self.stats.assigned += 1;
        Some(stop)
    }

    /// Releases `v`'s hold on `stop` after it got there. Returns `v`'s slot
    /// index, or `None` for a stale / rejected handle.
    fn release_on_arrival(&mut self, v: VehicleHandle, stop: StopId) -> Option<usize> {
        let i = self.vehicle_index(v)?;
        if self.target[i] == stop {
            self.release_target(i, v);
        } else {
            self.reservations.release(stop, v);
        }
        Some(i)
    }

    /// Records that `v` reached `stop` (`ArriveUnload`): releases its hold on
    /// the stop so another vehicle may be routed there while it dwells. The
    /// ring and overflow state wait for
    /// [`ServiceDispatcher::arrive_with_outcome`] on departure.
    pub fn reach(&mut self, v: VehicleHandle, stop: StopId) {
        let _ = self.release_on_arrival(v, stop);
    }

    /// Records that `v` served `stop`: releases it and adds it to the ring.
    ///
    /// A stale handle (older generation than the slot's vehicle) is ignored.
    pub fn arrive(&mut self, v: VehicleHandle, stop: StopId) {
        let Some(i) = self.release_on_arrival(v, stop) else {
            return;
        };
        self.recent[i].push(stop);
    }

    /// Records that `v` finished serving `stop` with load feedback.
    ///
    /// * [`StopServiceOutcome::Drained`]: clears the stop's overflow flag
    ///   (back to one-vehicle exclusivity) and adds it to `v`'s ring, as
    ///   [`ServiceDispatcher::arrive`] does.
    /// * [`StopServiceOutcome::Overflowing`]: flags the stop so it accepts
    ///   up to `min(1 + extra_vehicles_needed, max_overflow_slots)` inbound
    ///   vehicles and is exempt from every ring; `stop` is not pushed.
    ///
    /// Both feed the fleet-pressure EWMA. A stale handle is ignored.
    pub fn arrive_with_outcome(
        &mut self,
        v: VehicleHandle,
        stop: StopId,
        outcome: StopServiceOutcome,
    ) {
        let Some(i) = self.release_on_arrival(v, stop) else {
            return;
        };
        self.pressure.record(outcome.is_overflowing());
        match outcome {
            StopServiceOutcome::Drained => {
                if let Some(c) = self.overflow_cap.get_mut(stop as usize) {
                    *c = 0;
                }
                self.recent[i].push(stop);
                self.stats.drained_reports += 1;
            }
            StopServiceOutcome::Overflowing {
                extra_vehicles_needed,
            } => {
                if let Some(c) = self.overflow_cap.get_mut(stop as usize) {
                    *c = extra_vehicles_needed
                        .saturating_add(1)
                        .min(self.max_overflow_slots)
                        .max(1);
                }
                self.stats.overflow_reports += 1;
            }
        }
    }

    /// The reservation table.
    #[must_use]
    pub fn reservations(&self) -> &StopReservations {
        &self.reservations
    }

    /// Counters.
    #[must_use]
    pub fn stats(&self) -> ServiceStats {
        self.stats
    }
}

/// Outcome of [`service_street_scenario`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ServiceScenarioReport {
    /// Dispatches to a stop another vehicle was already heading to.
    pub clumps: u32,
    /// `A -> B -> A` visit patterns by one vehicle.
    pub ping_pongs: u32,
    /// Stops served while they had pending demand.
    pub served: u32,
    /// Arrivals at a stop whose demand another vehicle already took.
    pub wasted_trips: u32,
    /// Distinct stops ever visited.
    pub distinct_stops_served: u32,
}

/// Service vehicles (buses or garbage trucks) on a street of 24 stops,
/// 100 m apart. Two "hot" stops regenerate demand almost every step, the
/// others rarely. `reserve = false` is the vanilla nearest-demand policy;
/// `reserve = true` uses [`ServiceDispatcher`] (reservations + a 4-entry
/// recent-stop ring).
#[must_use]
pub fn service_street_scenario(reserve: bool, seed: u64, steps: u32) -> ServiceScenarioReport {
    use crate::rng::SplitMix64;
    const STOPS: u32 = 24;
    const VEHICLES: usize = 4;
    let vehicle = |i: usize| VehicleHandle {
        slot: u32::try_from(i).unwrap_or(0),
        generation: 1,
    };
    let mut rng = SplitMix64::new(seed);
    let mut pending = vec![false; STOPS as usize];
    let mut pos = [0i64, 600, 1200, 1800];
    let mut target: [Option<u32>; VEHICLES] = [None; VEHICLES];
    let mut eta = [0i64; VEHICLES];
    let mut history: Vec<Vec<u32>> = vec![Vec::new(); VEHICLES];
    let mut d = ServiceDispatcher::<4>::new(STOPS);
    let mut out = ServiceScenarioReport::default();
    let mut cands = Vec::new();
    for _ in 0..steps {
        for s in 0..STOPS {
            let hot = s == 10 || s == 11;
            if rng.chance(if hot { 0.9 } else { 0.03 }) {
                pending[s as usize] = true;
            }
        }
        for vi in 0..VEHICLES {
            let vh = vehicle(vi);
            if let Some(t) = target[vi] {
                eta[vi] -= 1;
                if eta[vi] > 0 {
                    continue;
                }
                pos[vi] = i64::from(t) * 100;
                if pending[t as usize] {
                    pending[t as usize] = false;
                    out.served += 1;
                } else {
                    out.wasted_trips += 1;
                }
                history[vi].push(t);
                if reserve {
                    d.arrive(vh, t);
                }
                target[vi] = None;
            }
            cands.clear();
            for s in 0..STOPS {
                if pending[s as usize] {
                    let cost = (i64::from(s) * 100 - pos[vi]).unsigned_abs();
                    cands.push((s, u32::try_from(cost).unwrap_or(u32::MAX)));
                }
            }
            let choice = if reserve {
                d.choose_next(vh, &cands)
            } else {
                cands.iter().min_by_key(|&&(s, c)| (c, s)).map(|&(s, _)| s)
            };
            if let Some(s) = choice {
                if target.contains(&Some(s)) {
                    out.clumps += 1;
                }
                target[vi] = Some(s);
                eta[vi] = ((i64::from(s) * 100 - pos[vi]).abs() / 100).max(1);
            }
        }
    }
    let mut seen = std::collections::BTreeSet::new();
    for h in &history {
        for w in h.windows(3) {
            if w[0] == w[2] && w[0] != w[1] {
                out.ping_pongs += 1;
            }
        }
        seen.extend(h.iter().copied());
    }
    out.distinct_stops_served = u32::try_from(seen.len()).unwrap_or(u32::MAX);
    out
}

/// A transit stop.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TransitStop {
    /// Position in metres.
    pub pos: [f32; 2],
}

/// An ordered stop loop served by `vehicles` vehicles.
#[derive(Clone, Debug, PartialEq)]
pub struct Line {
    /// Line id.
    pub id: u16,
    /// Stop indices in service order.
    pub stops: Vec<u32>,
    /// `true` for a loop (`A -> B -> C -> A`); `false` for a pendulum line
    /// (`A -> B -> C -> B -> A`).
    pub looped: bool,
    /// Vehicles assigned.
    pub vehicles: u16,
    /// Cruise speed in metres per second.
    pub speed_mps: f32,
    /// Dwell time per stop in seconds.
    pub dwell_s: f32,
}

/// Lines plus derived travel-time tables.
///
/// A line that names an unknown stop index is kept but marked invalid: it
/// has no travel-time table and is never offered by mode choice.
#[derive(Clone, Debug, Default)]
pub struct TransitNetwork {
    stops: Vec<TransitStop>,
    lines: Vec<Line>,
    /// Per line: cumulative time from the first stop to stop `k` (seconds).
    /// Empty for invalid lines.
    cumulative_s: Vec<Vec<f32>>,
    cycle_s: Vec<f32>,
    valid: Vec<bool>,
}

/// Parameters of the mode-choice model (generalised cost in seconds).
#[derive(Clone, Copy, Debug)]
pub struct ModeChoiceParams {
    /// Walking speed.
    pub walk_mps: f32,
    /// Longest acceptable walk to or from a stop.
    pub max_walk_m: f32,
    /// Weight of walking time.
    pub walk_weight: f32,
    /// Weight of waiting time (expected wait = headway / 2).
    pub wait_weight: f32,
    /// Weight of in-vehicle time.
    pub ride_weight: f32,
    /// Fixed parking / access penalty for driving.
    pub parking_s: f32,
}

impl Default for ModeChoiceParams {
    fn default() -> Self {
        Self {
            walk_mps: 1.4,
            max_walk_m: 600.0,
            walk_weight: 1.5,
            wait_weight: 1.5,
            ride_weight: 1.0,
            parking_s: 120.0,
        }
    }
}

/// Chosen mode of a trip.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Mode {
    /// Drive.
    Drive,
    /// Walk, ride `line` from `board` to `alight`, walk.
    Transit {
        /// Line id ([`Line::id`]).
        line: u16,
        /// Boarding stop.
        board: u32,
        /// Alighting stop.
        alight: u32,
    },
}

/// Mode choice result with both generalised costs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ModeScore {
    /// Chosen mode.
    pub mode: Mode,
    /// Generalised cost of driving, in seconds.
    pub drive_cost_s: f32,
    /// Generalised cost of the best transit option, if any.
    pub transit_cost_s: Option<f32>,
}

/// Euclidean distance. Computed as `sqrt(dx^2 + dy^2)` in `f64` (not
/// `hypot`, whose libm result can differ between targets), so `i686` and
/// `x86_64` agree bit for bit.
#[allow(clippy::cast_possible_truncation)]
fn dist(a: [f32; 2], b: [f32; 2]) -> f32 {
    let dx = f64::from(a[0]) - f64::from(b[0]);
    let dy = f64::from(a[1]) - f64::from(b[1]);
    (dx * dx + dy * dy).sqrt() as f32
}

impl TransitNetwork {
    /// Builds a network and its travel-time tables.
    #[must_use]
    pub fn new(stops: Vec<TransitStop>, lines: Vec<Line>) -> Self {
        let mut n = Self {
            stops,
            lines,
            ..Self::default()
        };
        n.rebuild();
        n
    }

    /// Recomputes cumulative times and cycle times.
    pub fn rebuild(&mut self) {
        self.cumulative_s.clear();
        self.cycle_s.clear();
        self.valid.clear();
        for line in &self.lines {
            let pos: Option<Vec<[f32; 2]>> = line
                .stops
                .iter()
                .map(|&s| self.stops.get(s as usize).map(|st| st.pos))
                .collect();
            let Some(pos) = pos else {
                self.cumulative_s.push(Vec::new());
                self.cycle_s.push(0.0);
                self.valid.push(false);
                continue;
            };
            let speed = if line.speed_mps.is_finite() {
                line.speed_mps.max(0.1)
            } else {
                0.1
            };
            let mut cum = Vec::with_capacity(pos.len());
            let mut t = 0.0;
            for (k, &p) in pos.iter().enumerate() {
                if let Some(&prev) = k.checked_sub(1).and_then(|j| pos.get(j)) {
                    t += dist(prev, p) / speed + line.dwell_s;
                }
                cum.push(t);
            }
            let last = cum.last().copied().unwrap_or(0.0);
            let cycle = match (line.looped, pos.first(), pos.last()) {
                (true, Some(&f), Some(&l)) => last + dist(l, f) / speed + line.dwell_s,
                _ => 2.0 * last,
            };
            self.cumulative_s.push(cum);
            self.cycle_s.push(cycle);
            self.valid.push(true);
        }
    }

    /// Returns `true` if every stop of `line` (slice index) exists.
    #[must_use]
    pub fn is_line_valid(&self, line: usize) -> bool {
        self.valid.get(line).copied().unwrap_or(false)
    }

    /// Lines.
    #[must_use]
    pub fn lines(&self) -> &[Line] {
        &self.lines
    }

    /// Time for one vehicle to complete the line, in seconds.
    #[must_use]
    pub fn cycle_time_s(&self, line: usize) -> f32 {
        self.cycle_s.get(line).copied().unwrap_or(0.0)
    }

    /// Scheduled headway: cycle time divided by the vehicle count.
    #[must_use]
    pub fn headway_s(&self, line: usize) -> f32 {
        let v = self.lines.get(line).map_or(1, |l| l.vehicles.max(1));
        self.cycle_time_s(line) / f32::from(v)
    }

    /// In-vehicle time from line position `from` to `to` (stop indices
    /// within the line), following the service direction. `None` for an
    /// unknown or invalid line or an out-of-range position.
    #[must_use]
    pub fn ride_time_s(&self, line: usize, from: usize, to: usize) -> Option<f32> {
        if !self.is_line_valid(line) {
            return None;
        }
        let cum = self.cumulative_s.get(line)?;
        let (cf, ct) = (*cum.get(from)?, *cum.get(to)?);
        if self.lines.get(line)?.looped {
            if to >= from {
                Some(ct - cf)
            } else {
                Some(self.cycle_s.get(line)? - cf + ct)
            }
        } else {
            Some((ct - cf).abs())
        }
    }

    /// Scores driving against every line and picks the cheaper mode.
    ///
    /// `drive_time_s` is the door-to-door driving time (for example from a
    /// flow field).
    #[must_use]
    pub fn choose_mode(
        &self,
        origin: [f32; 2],
        dest: [f32; 2],
        drive_time_s: f32,
        p: &ModeChoiceParams,
    ) -> ModeScore {
        let drive_cost_s = drive_time_s + p.parking_s;
        if !p.walk_mps.is_finite() || p.walk_mps <= 0.0 {
            return ModeScore {
                mode: Mode::Drive,
                drive_cost_s,
                transit_cost_s: None,
            };
        }
        let stop_pos = |s: u32| self.stops.get(s as usize).map(|st| st.pos);
        let mut best: Option<(f32, Mode)> = None;
        for (li, line) in self.lines.iter().enumerate() {
            if line.vehicles == 0 || line.stops.len() < 2 || !self.is_line_valid(li) {
                continue;
            }
            let wait = p.wait_weight * self.headway_s(li) * 0.5;
            for (bi, &b) in line.stops.iter().enumerate() {
                let Some(bp) = stop_pos(b) else { continue };
                let walk_in = dist(origin, bp);
                if walk_in > p.max_walk_m {
                    continue;
                }
                for (ai, &a) in line.stops.iter().enumerate() {
                    if ai == bi {
                        continue;
                    }
                    let Some(ap) = stop_pos(a) else { continue };
                    let walk_out = dist(dest, ap);
                    if walk_out > p.max_walk_m {
                        continue;
                    }
                    let Some(ride) = self.ride_time_s(li, bi, ai) else {
                        continue;
                    };
                    let cost = p.walk_weight * (walk_in + walk_out) / p.walk_mps
                        + wait
                        + p.ride_weight * ride;
                    if best.is_none_or(|(c, _)| cost < c) {
                        best = Some((
                            cost,
                            Mode::Transit {
                                line: line.id,
                                board: b,
                                alight: a,
                            },
                        ));
                    }
                }
            }
        }
        match best {
            Some((c, mode)) if c < drive_cost_s => ModeScore {
                mode,
                drive_cost_s,
                transit_cost_s: Some(c),
            },
            other => ModeScore {
                mode: Mode::Drive,
                drive_cost_s,
                transit_cost_s: other.map(|(c, _)| c),
            },
        }
    }

    /// Rough integer position helper for callers that store `i32` metres.
    #[must_use]
    pub fn stop_pos_i32(&self, stop: u32) -> Option<[i32; 2]> {
        self.stops
            .get(stop as usize)
            .map(|s| [f32_to_i32_sat(s.pos[0]), f32_to_i32_sat(s.pos[1])])
    }
}

/// Holding control at stops to keep vehicles of one line evenly spaced.
#[derive(Clone, Debug, Default)]
pub struct HeadwayController {
    target_s: f32,
    slack: f32,
    last_departure: Vec<Option<f32>>,
}

impl HeadwayController {
    /// Creates a controller for a line with `stops` stops, holding vehicles
    /// that arrive sooner than `target_s * (1 - slack)` after the previous
    /// departure.
    #[must_use]
    pub fn new(stops: usize, target_s: f32, slack: f32) -> Self {
        Self {
            target_s,
            slack: slack.clamp(0.0, 1.0),
            last_departure: vec![None; stops],
        }
    }

    /// Seconds a vehicle ready to leave stop `k` at `now_s` should wait.
    #[must_use]
    pub fn hold_time_s(&self, k: usize, now_s: f32) -> f32 {
        match self.last_departure.get(k).copied().flatten() {
            Some(t) => (self.target_s * (1.0 - self.slack) - (now_s - t)).max(0.0),
            None => 0.0,
        }
    }

    /// Records a departure from stop `k` at `t_s`.
    ///
    /// The latest booked departure wins: an actual departure earlier than a
    /// departure already reserved with
    /// [`HeadwayController::reserve_departure`] does not erase that
    /// reservation, so two vehicles are never booked for the same slot.
    pub fn record_departure(&mut self, k: usize, t_s: f32) {
        if let Some(slot) = self.last_departure.get_mut(k) {
            *slot = Some(slot.map_or(t_s, |prev| prev.max(t_s)));
        }
    }

    /// Hold time for a vehicle ready to leave stop `k` at `now_s`, and books
    /// its planned departure (`now_s + hold`) at once.
    ///
    /// Two bunched vehicles that ask in the same instant get staggered hold
    /// times: the second one is spaced behind the first one's *planned*
    /// departure, not behind the last real departure.
    pub fn reserve_departure(&mut self, k: usize, now_s: f32) -> f32 {
        let hold = self.hold_time_s(k, now_s);
        self.record_departure(k, now_s + hold);
        hold
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn v(slot: u32) -> VehicleHandle {
        VehicleHandle {
            slot,
            generation: 1,
        }
    }

    #[test]
    fn reservations_are_exclusive() {
        let mut r = StopReservations::new(4);
        assert!(r.try_reserve(2, v(0)));
        assert!(r.try_reserve(2, v(0)), "re-reserve by holder is fine");
        assert!(!r.try_reserve(2, v(1)));
        assert!(!r.release(2, v(1)));
        assert!(r.release(2, v(0)));
        assert!(r.try_reserve(2, v(1)));
        assert!(!r.try_reserve(99, v(1)), "unknown stop");
        assert_eq!(r.purge(|h| h != v(1)), 1);
        assert_eq!(r.holder(2), None);
    }

    #[test]
    fn ring_buffer_evicts_oldest() {
        let mut ring = RecentStops::<3>::default();
        for s in [1, 2, 3] {
            ring.push(s);
        }
        assert!(ring.contains(1));
        ring.push(4);
        assert!(!ring.contains(1));
        assert!(ring.contains(2) && ring.contains(3) && ring.contains(4));
    }

    #[test]
    fn reused_vehicle_slot_drops_old_reservation() {
        let mut d = ServiceDispatcher::<4>::new(4);
        assert_eq!(d.choose_next(v(0), &[(1, 10)]), Some(1));
        let reborn = VehicleHandle {
            slot: 0,
            generation: 2,
        };
        assert_eq!(d.reservations().holder(1), Some(v(0)));
        assert_eq!(
            d.choose_next(reborn, &[(1, 10)]),
            Some(1),
            "old vehicle's hold is released"
        );
        assert_eq!(d.reservations().holder(1), Some(reborn));
    }

    #[test]
    fn reservations_and_ring_remove_clumping_and_ping_pong() {
        let naive = service_street_scenario(false, 7, 400);
        let fixed = service_street_scenario(true, 7, 400);
        assert!(naive.clumps > 50, "naive dispatch clumps: {naive:?}");
        assert!(
            naive.ping_pongs > 50,
            "naive dispatch ping-pongs: {naive:?}"
        );
        assert_eq!(fixed.clumps, 0, "{fixed:?}");
        assert_eq!(fixed.ping_pongs, 0, "{fixed:?}");
        assert!(
            fixed.distinct_stops_served >= naive.distinct_stops_served,
            "{fixed:?} vs {naive:?}"
        );
        assert!(
            fixed.served * 10 >= naive.served * 8,
            "service volume kept: {fixed:?} vs {naive:?}"
        );
        assert!(
            fixed.wasted_trips < naive.wasted_trips,
            "{fixed:?} vs {naive:?}"
        );
    }

    fn square_line(looped: bool) -> TransitNetwork {
        let stops = [[0.0, 0.0], [1000.0, 0.0], [1000.0, 1000.0], [0.0, 1000.0]]
            .into_iter()
            .map(|pos| TransitStop { pos })
            .collect();
        let line = Line {
            id: 1,
            stops: vec![0, 1, 2, 3],
            looped,
            vehicles: 4,
            speed_mps: 10.0,
            dwell_s: 20.0,
        };
        TransitNetwork::new(stops, vec![line])
    }

    #[test]
    fn headway_is_cycle_over_vehicles() {
        let looped = square_line(true);
        // 4 legs of 100 s + 4 dwells of 20 s.
        assert!((looped.cycle_time_s(0) - 480.0).abs() < 1e-3);
        assert!((looped.headway_s(0) - 120.0).abs() < 1e-3);
        assert!(
            (looped.ride_time_s(0, 3, 0).unwrap() - 120.0).abs() < 1e-3,
            "wraps around the loop"
        );
        let pendulum = square_line(false);
        assert!((pendulum.cycle_time_s(0) - 720.0).abs() < 1e-3);
        assert!((pendulum.ride_time_s(0, 3, 0).unwrap() - 360.0).abs() < 1e-3);
    }

    #[test]
    fn holding_spaces_bunched_vehicles() {
        let mut h = HeadwayController::new(4, 120.0, 0.1);
        assert_eq!(h.hold_time_s(1, 50.0), 0.0);
        h.record_departure(1, 100.0);
        // A bus arriving 30 s behind its leader waits until 108 s of gap.
        assert!((h.hold_time_s(1, 130.0) - 78.0).abs() < 1e-3);
        assert_eq!(h.hold_time_s(1, 300.0), 0.0);
    }

    #[test]
    fn mode_choice_prefers_transit_only_when_it_wins() {
        let net = square_line(true);
        let p = ModeChoiceParams::default();
        // Next to stops 0 and 1; congested 15-minute drive: ride the bus.
        let jammed = net.choose_mode([50.0, 0.0], [950.0, 50.0], 900.0, &p);
        assert_eq!(
            jammed.mode,
            Mode::Transit {
                line: 1,
                board: 0,
                alight: 1
            },
            "the line id, not the slice index"
        );
        // Free-flowing 2-minute drive: drive.
        let free = net.choose_mode([50.0, 0.0], [950.0, 50.0], 120.0, &p);
        assert_eq!(free.mode, Mode::Drive);
        assert!(free.transit_cost_s.is_some());
        // Nowhere near a stop: drive, no transit option.
        let far = net.choose_mode([5000.0, 5000.0], [950.0, 50.0], 900.0, &p);
        assert_eq!(far.mode, Mode::Drive);
        assert_eq!(far.transit_cost_s, None);
        assert_eq!(net.stop_pos_i32(2), Some([1000, 1000]));
    }

    #[test]
    fn late_callback_of_old_generation_is_ignored() {
        let mut d = ServiceDispatcher::<4>::new(4);
        let old = v(0);
        let new = VehicleHandle {
            slot: 0,
            generation: 2,
        };
        assert_eq!(d.choose_next(old, &[(1, 10)]), Some(1));
        assert_eq!(d.choose_next(new, &[(2, 10)]), Some(2));
        // The old vehicle's late callbacks must not touch the new one.
        d.arrive(old, 2);
        assert_eq!(d.reservations().holder(2), Some(new), "still reserved");
        assert_eq!(d.choose_next(old, &[(3, 1)]), None);
        assert_eq!(d.reservations().holder(3), None);
        assert_eq!(d.target_of(new), Some(2));
        assert_eq!(d.target_of(old), None);
        assert!(d.stats().rejected_vehicle >= 2);
        // The old reservation on stop 1 was released when gen 2 took over.
        assert_eq!(d.reservations().holder(1), None);
    }

    #[test]
    fn purge_and_despawn_release_reservations() {
        let mut d = ServiceDispatcher::<4>::new(8);
        for i in 0..4 {
            assert_eq!(d.choose_next(v(i), &[(i, 1)]), Some(i));
        }
        assert_eq!(d.purge(|h| h.slot % 2 == 0), 2);
        assert_eq!(d.reservations().holder(1), None);
        assert_eq!(d.reservations().holder(3), None);
        assert_eq!(d.reservations().holder(0), Some(v(0)));
        d.despawn(v(0));
        assert_eq!(d.reservations().holder(0), None);
        let stale = VehicleHandle {
            slot: 2,
            generation: 0,
        };
        d.despawn(stale);
        assert_eq!(
            d.reservations().holder(2),
            Some(v(2)),
            "stale despawn ignored"
        );
        assert_eq!(d.stats().despawned, 3);
        // A reservation held by an untracked handle is purged too.
        let mut r = d.clone();
        assert!(r.reservations.try_reserve(7, v(42)));
        assert_eq!(r.purge(|h| h != v(42)), 0);
        assert_eq!(r.reservations().holder(7), None);
    }

    #[test]
    fn huge_vehicle_slot_is_rejected_without_allocating() {
        let mut d = ServiceDispatcher::<4>::new(4).with_max_vehicles(1024);
        let corrupt = VehicleHandle {
            slot: u32::MAX - 7,
            generation: 1,
        };
        assert_eq!(d.choose_next(corrupt, &[(1, 1)]), None);
        d.arrive(corrupt, 1);
        assert!(d.recent.is_empty(), "no table growth");
        assert_eq!(d.stats().rejected_vehicle, 2);
        assert_eq!(
            DEFAULT_MAX_VEHICLES,
            ServiceDispatcher::<4>::new(1).max_vehicles
        );
    }

    #[test]
    fn out_of_range_stops_are_skipped_not_idle() {
        let mut d = ServiceDispatcher::<4>::new(4);
        assert_eq!(d.choose_next(v(0), &[(99, 1), (2, 5)]), Some(2));
        assert_eq!(d.stats().skipped_invalid, 1);
        assert_eq!(d.stats().idle, 0);
    }

    #[test]
    fn bad_stop_ids_and_degenerate_lines_are_safe() {
        let stops: Vec<TransitStop> = [[0.0, 0.0], [1000.0, 0.0]]
            .into_iter()
            .map(|pos| TransitStop { pos })
            .collect();
        let line = |id: u16, stops: Vec<u32>, vehicles: u16| Line {
            id,
            stops,
            looped: true,
            vehicles,
            speed_mps: 10.0,
            dwell_s: 20.0,
        };
        let net = TransitNetwork::new(
            stops,
            vec![
                line(7, vec![0, 99], 3),
                line(8, vec![0, 1], 0),
                line(9, vec![1], 2),
                line(10, vec![0, 1], 2),
            ],
        );
        assert!(!net.is_line_valid(0));
        assert_eq!(net.ride_time_s(0, 0, 1), None);
        assert_eq!(net.ride_time_s(3, 0, 5), None);
        assert_eq!(net.ride_time_s(99, 0, 1), None);
        let p = ModeChoiceParams::default();
        let s = net.choose_mode([10.0, 0.0], [990.0, 0.0], 5000.0, &p);
        assert_eq!(
            s.mode,
            Mode::Transit {
                line: 10,
                board: 0,
                alight: 1
            },
            "only the valid line with vehicles is offered"
        );
        let still = ModeChoiceParams { walk_mps: 0.0, ..p };
        let s = net.choose_mode([10.0, 0.0], [990.0, 0.0], 5000.0, &still);
        assert_eq!(s.mode, Mode::Drive);
        assert_eq!(s.transit_cost_s, None);
    }

    #[test]
    fn bunched_buses_get_staggered_holds() {
        let mut h = HeadwayController::new(4, 120.0, 0.1);
        h.record_departure(1, 100.0);
        // Two buses ready at the same instant, 10 s after the leader left.
        let first = h.reserve_departure(1, 110.0);
        let second = h.reserve_departure(1, 110.0);
        assert!((first - 98.0).abs() < 1e-3, "{first}");
        assert!((second - (98.0 + 108.0)).abs() < 1e-3, "{second}");
        assert_eq!(h.reserve_departure(9, 0.0), 0.0, "unknown stop");
    }

    #[test]
    fn despawned_generation_is_tombstoned() {
        let mut d = ServiceDispatcher::<4>::new(8);
        assert_eq!(d.choose_next(v(0), &[(1, 1)]), Some(1));
        d.despawn(v(0));
        assert_eq!(d.reservations().holder(1), None);
        assert_eq!(d.stats().despawned, 1);
        // Late callbacks with the same generation are rejected.
        let rejected = d.stats().rejected_vehicle;
        assert_eq!(d.choose_next(v(0), &[(2, 1)]), None, "no re-reserve");
        assert_eq!(d.reservations().holder(2), None);
        d.arrive(v(0), 2);
        assert_eq!(d.target_of(v(0)), None);
        assert_eq!(d.stats().rejected_vehicle, rejected + 2);
        // A second despawn is not counted twice.
        d.despawn(v(0));
        assert_eq!(d.stats().despawned, 1);
        // A strictly newer generation revives the slot.
        let next = VehicleHandle {
            slot: 0,
            generation: 2,
        };
        assert_eq!(d.choose_next(next, &[(2, 1)]), Some(2));
        assert_eq!(d.target_of(next), Some(2));
        // Purge tombstones too.
        assert_eq!(d.choose_next(v(3), &[(5, 1)]), Some(5));
        assert_eq!(d.purge(|h| h.slot != 3), 1);
        assert_eq!(d.choose_next(v(3), &[(6, 1)]), None);
        assert_eq!(d.reservations().holder(6), None);
        assert_eq!(d.purge(|h| h.slot != 3), 0, "already purged");
        assert_eq!(d.stats().despawned, 2);
        // Despawn of a generation never seen: its late callbacks are ignored
        // and the older vehicle's reservation is released.
        assert_eq!(d.choose_next(v(4), &[(7, 1)]), Some(7));
        let unseen = VehicleHandle {
            slot: 4,
            generation: 5,
        };
        d.despawn(unseen);
        assert_eq!(d.reservations().holder(7), None);
        assert_eq!(d.choose_next(unseen, &[(7, 1)]), None);
        assert_eq!(d.choose_next(v(4), &[(7, 1)]), None, "older generation");
    }

    #[test]
    fn early_actual_departure_keeps_later_reservation() {
        let mut h = HeadwayController::new(2, 120.0, 0.1);
        h.record_departure(0, 100.0);
        // Bus A is held and books a departure at 208 s.
        let a = h.reserve_departure(0, 110.0);
        assert!((a - 98.0).abs() < 1e-3, "{a}");
        // A late report of an earlier actual departure must not erase the
        // booking, or bus B would be booked for the same slot.
        h.record_departure(0, 105.0);
        let b = h.reserve_departure(0, 110.0);
        assert!((b - (98.0 + 108.0)).abs() < 1e-3, "{b}");
        // A later actual departure moves the clock forward as before.
        h.record_departure(1, 50.0);
        h.record_departure(1, 80.0);
        assert!((h.hold_time_s(1, 80.0) - 108.0).abs() < 1e-3);
    }

    #[test]
    fn stop_distance_is_exact_without_hypot() {
        assert_eq!(dist([0.0, 0.0], [3.0, 4.0]), 5.0);
        assert_eq!(dist([1.5, -2.0], [1.5, -2.0]), 0.0);
        let far = dist([-1.0e6, 0.0], [1.0e6, 0.0]);
        assert_eq!(far, 2.0e6);
        // f64 intermediate: no overflow for huge f32 inputs.
        assert!(dist([f32::MAX, 0.0], [0.0, f32::MAX]).is_infinite());
        assert_eq!(dist([3.0e19, 0.0], [0.0, 4.0e19]), 5.0e19);
    }

    #[test]
    fn departure_outcome_from_load_and_queue() {
        use StopServiceOutcome::{Drained, Overflowing};
        assert_eq!(StopServiceOutcome::from_departure(40, 80, Some(0)), Drained);
        assert_eq!(StopServiceOutcome::from_departure(79, 80, None), Drained);
        // Left full, queue unknown or empty: one more bus.
        let one = Overflowing {
            extra_vehicles_needed: 1,
        };
        assert_eq!(StopServiceOutcome::from_departure(80, 80, None), one);
        assert_eq!(StopServiceOutcome::from_departure(80, 80, Some(0)), one);
        // Riders left behind: ceil(left / capacity) more buses.
        assert_eq!(
            StopServiceOutcome::from_departure(80, 80, Some(81)),
            Overflowing {
                extra_vehicles_needed: 2
            }
        );
        assert_eq!(StopServiceOutcome::from_departure(10, 80, Some(5)), one);
        // A lower "full" threshold.
        assert_eq!(
            StopServiceOutcome::from_departure_with_threshold(48, 80, Some(0), 600),
            one
        );
        assert_eq!(
            StopServiceOutcome::from_departure_with_threshold(47, 80, Some(0), 600),
            Drained
        );
        // Degenerate capacity never divides by zero.
        assert_eq!(
            StopServiceOutcome::from_departure(0, 0, Some(3)),
            Overflowing {
                extra_vehicles_needed: 3
            }
        );
        assert_eq!(StopServiceOutcome::from_departure(5, 0, None), Drained);
        assert!(one.is_overflowing() && !Drained.is_overflowing());
    }

    #[test]
    fn fleet_pressure_ewma_is_bounded_and_asymmetric() {
        let mut p = FleetPressure::new(3);
        assert_eq!(p.permille(), 0);
        for _ in 0..200 {
            p.record(true);
        }
        assert!(p.permille() >= 990, "{p:?}");
        for _ in 0..200 {
            p.record(false);
        }
        assert!(p.permille() <= 10, "{p:?}");
        assert_eq!(p.samples(), 400);

        // Peak detector: one overflow saturates, drained departures decay.
        let mut q = FleetPressure::asymmetric(0, 4);
        q.record(true);
        assert_eq!(q.permille(), 1000);
        q.record(false);
        assert!((930..1000).contains(&q.permille()), "{q:?}");
        q.reset();
        assert_eq!((q.permille(), q.samples()), (0, 0));
        assert_eq!(FleetPressure::new(99), FleetPressure::new(15));
    }

    #[test]
    fn overflowing_stop_accepts_extra_vehicles_and_skips_ring() {
        let mut d = ServiceDispatcher::<4>::new(8).with_max_overflow_slots(3);
        let hub = [(5, 0), (6, 10)];
        // Bus 0 serves the hub and leaves riders behind (81 waiting, cap 80).
        assert_eq!(d.choose_next(v(0), &hub), Some(5));
        d.arrive_with_outcome(
            v(0),
            5,
            StopServiceOutcome::from_departure(80, 80, Some(81)),
        );
        assert!(d.is_overflowing(5));
        assert_eq!(d.stats().overflow_reports, 1);
        // Not pushed to bus 0's ring: it may come straight back.
        assert_eq!(d.choose_next(v(0), &hub), Some(5));
        // Cap = min(1 + 2, 3): two more buses may head there too.
        assert_eq!(d.choose_next(v(1), &hub), Some(5));
        assert_eq!(d.choose_next(v(2), &hub), Some(5));
        assert_eq!(d.inbound(5), 3);
        assert_eq!(d.stats().overflow_assigned, 2);
        // A fourth bus is refused and takes the next stop.
        assert_eq!(d.choose_next(v(3), &hub), Some(6));
        // Re-targeting releases the overflow slot.
        assert_eq!(d.choose_next(v(2), &[(7, 0)]), Some(7));
        assert_eq!(d.inbound(5), 2);
        // A clean departure restores exclusivity and records the ring.
        d.arrive_with_outcome(v(1), 5, StopServiceOutcome::Drained);
        assert!(!d.is_overflowing(5));
        assert_eq!(d.inbound(5), 1, "bus 0 still holds the primary entry");
        assert_eq!(d.choose_next(v(1), &hub), None, "5 recent, 6 reserved");
        assert_eq!(d.choose_next(v(2), &hub), None, "5 reserved again");
        assert_eq!(d.stats().drained_reports, 1);
        // Despawn releases whichever kind of hold the vehicle had.
        d.despawn(v(0));
        assert_eq!(d.inbound(5), 0);
        assert_eq!(d.fleet_pressure().samples(), 2);
    }

    #[test]
    fn overflow_without_extra_slots_keeps_exclusivity() {
        let mut d = ServiceDispatcher::<4>::new(4).with_max_overflow_slots(1);
        assert_eq!(d.choose_next(v(0), &[(1, 0)]), Some(1));
        d.arrive_with_outcome(
            v(0),
            1,
            StopServiceOutcome::Overflowing {
                extra_vehicles_needed: 5,
            },
        );
        assert!(d.is_overflowing(1));
        assert_eq!(d.choose_next(v(0), &[(1, 0)]), Some(1), "no ring penalty");
        assert_eq!(d.choose_next(v(1), &[(1, 0)]), None, "still exclusive");
        // Reports for unknown stops are ignored safely.
        d.arrive_with_outcome(
            v(2),
            99,
            StopServiceOutcome::Overflowing {
                extra_vehicles_needed: 1,
            },
        );
        assert!(!d.is_overflowing(99));
        assert_eq!(d.inbound(99), 0);
    }

    #[test]
    fn bounded_lookahead_relaxes_ring_then_falls_back() {
        let cands = [(0, 0), (1, 10), (2, 20), (3, 30)];
        let window = |lookahead, relax, full| ChooseOptions {
            lookahead,
            relax_recent_in_window: relax,
            full_scan_fallback: full,
        };
        let mut d = ServiceDispatcher::<4>::new(8);
        // Bus 0 recently served 0 and 1; bus 1 holds 2.
        d.arrive(v(0), 0);
        d.arrive(v(0), 1);
        assert_eq!(d.choose_next(v(1), &[(2, 0)]), Some(2));
        // Window [0, 1]: nothing acceptable, no relax/fallback -> idle.
        let mut a = d.clone();
        assert_eq!(
            a.choose_next_with(v(0), &cands, window(2, false, false)),
            None
        );
        assert_eq!(a.stats().idle, 1);
        // Relaxing the ring inside the window takes stop 0.
        let mut b = d.clone();
        assert_eq!(
            b.choose_next_with(v(0), &cands, window(2, true, true)),
            Some(0)
        );
        assert_eq!(b.stats().relaxed_recent, 1);
        // Without relax, the fallback scans past the window (2 reserved -> 3).
        let mut c = d.clone();
        assert_eq!(
            c.choose_next_with(v(0), &cands, window(2, false, true)),
            Some(3)
        );
        assert_eq!(c.stats().beyond_lookahead, 1);
        // The default options are the legacy unbounded scan.
        assert_eq!(
            d.choose_next_with(v(0), &cands, ChooseOptions::default()),
            Some(3)
        );
        assert_eq!(d.stats().beyond_lookahead, 0);
        // lookahead = 0 with fallback is a full scan too.
        let mut e = ServiceDispatcher::<4>::new(8);
        assert_eq!(
            e.choose_next_with(v(0), &cands, window(0, false, true)),
            Some(0)
        );
    }

    #[test]
    fn reach_releases_hold_without_touching_ring() {
        let mut d = ServiceDispatcher::<4>::new(4);
        assert_eq!(d.choose_next(v(0), &[(1, 0)]), Some(1));
        d.reach(v(0), 1);
        assert_eq!(d.inbound(1), 0);
        assert_eq!(d.target_of(v(0)), None);
        // Not in the ring yet: the departure report decides.
        assert_eq!(d.choose_next(v(0), &[(1, 0)]), Some(1));
        d.reach(v(0), 1);
        d.arrive_with_outcome(v(0), 1, StopServiceOutcome::Drained);
        assert_eq!(d.choose_next(v(0), &[(1, 0)]), None, "drained -> ring");
    }

    #[test]
    fn reserve_vehicles_presizes_tables_within_bound() {
        let mut d = ServiceDispatcher::<4>::new(4).with_max_vehicles(16);
        d.reserve_vehicles(1_000);
        assert_eq!(d.recent.len(), 16);
        assert_eq!(d.extra_slot.len(), 16);
        d.reserve_vehicles(0);
        assert_eq!(d.recent.len(), 16);
    }
}
