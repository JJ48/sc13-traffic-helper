//! Per-frame timing of the vehicle `DtUpdate` hook (§36.9).
//!
//! The game calls every vehicle instance's `DtUpdate(dt)` once per frame
//! with `dt = real seconds x speed`, and the car step inside it slices
//! `dt` into sub-steps of at most `0.1` (§27.4). Below that ceiling one
//! frame is one car step, so the frame's `dt` *is* the physics step. This
//! module records, per vehicle instance:
//!
//! * the `dt` distribution (how much game time one frame covers);
//! * the calls per wall second (the frame rate the simulation sees);
//! * the wall time spent inside the engine's own `DtUpdate`, in our
//!   post-tick work and in the §36.12 frame cap wait, as shares of the wall
//!   time (three separate buckets, so the shares still add up).
//!
//! Lock-free and zero-alloc: the hook calls [`FrameProfile::record`] on
//! the game's main thread on every frame, outside the panic barrier, so
//! it only touches atomics and never panics.

use core::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use crate::car_step::add64;

/// Vehicle instances tracked (cartraffic, drone, boat, and one spare).
pub const PROFILE_SLOTS: usize = 4;

/// Upper edges of the `dt` histogram bins; the last bin is `>= 0.8`.
/// `0.1` is the car sub-step ceiling: bins above it are frames the car
/// step splits.
pub const DT_BIN_EDGES: [f32; 7] = [0.0125, 0.025, 0.05, 0.1, 0.2, 0.4, 0.8];

/// Number of `dt` histogram bins.
pub const DT_BINS: usize = DT_BIN_EDGES.len() + 1;

/// Bin of `dt` in [`DT_BIN_EDGES`].
#[must_use]
pub fn dt_bin(dt: f32) -> usize {
    DT_BIN_EDGES
        .iter()
        .position(|&edge| dt < edge)
        .unwrap_or(DT_BIN_EDGES.len())
}

#[derive(Debug)]
struct VehicleProfile {
    this: AtomicU32,
    handler: AtomicU32,
    calls: AtomicU64,
    engine_ns: AtomicU64,
    post_ns: AtomicU64,
    wait_ns: AtomicU64,
    dt_micro: AtomicU64,
    dt_max_bits: AtomicU32,
    /// Largest `dt` since the last [`FrameProfile::take_window_dt_max`].
    window_dt_max_bits: AtomicU32,
    first_ms: AtomicU64,
    last_ms: AtomicU64,
    bins: [AtomicU64; DT_BINS],
}

impl VehicleProfile {
    const fn new() -> Self {
        Self {
            this: AtomicU32::new(0),
            handler: AtomicU32::new(0),
            calls: AtomicU64::new(0),
            engine_ns: AtomicU64::new(0),
            post_ns: AtomicU64::new(0),
            wait_ns: AtomicU64::new(0),
            dt_micro: AtomicU64::new(0),
            dt_max_bits: AtomicU32::new(0),
            window_dt_max_bits: AtomicU32::new(0),
            first_ms: AtomicU64::new(0),
            last_ms: AtomicU64::new(0),
            bins: [const { AtomicU64::new(0) }; DT_BINS],
        }
    }
}

/// Plain copy of one vehicle instance's counters.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct VehicleProfileSnapshot {
    /// The vehicle instance (`this` of its `DtUpdate`).
    pub this: u32,
    /// Its handler ID (`this + 0x30`: cartraffic `0x54ABDF8C`, drone
    /// `0xCAD37BD0`, boat `0x6AFE622F`).
    pub handler: u32,
    /// `DtUpdate` calls recorded.
    pub calls: u64,
    /// Wall nanoseconds inside the engine's own `DtUpdate`.
    pub engine_ns: u64,
    /// Wall nanoseconds in our post-tick work.
    pub post_ns: u64,
    /// Wall nanoseconds in the §36.12 frame cap wait (not engine time, not
    /// post-tick time).
    pub wait_ns: u64,
    /// Sum of `dt`, in millionths of a unit.
    pub dt_micro: u64,
    /// Largest `dt` seen.
    pub dt_max: f32,
    /// Wall milliseconds between the first and the last call.
    pub wall_ms: u64,
    /// `dt` histogram ([`DT_BIN_EDGES`]).
    pub bins: [u64; DT_BINS],
}

impl VehicleProfileSnapshot {
    /// Mean `dt` per call (`0` without calls).
    #[must_use]
    pub fn dt_mean(&self) -> f64 {
        if self.calls == 0 {
            0.0
        } else {
            self.dt_micro as f64 / 1e6 / self.calls as f64
        }
    }

    /// Calls per wall second (`0` over an empty span).
    #[must_use]
    pub fn calls_per_s(&self) -> f64 {
        if self.wall_ms == 0 {
            0.0
        } else {
            // The span runs from the first call to the last: `calls - 1`
            // intervals.
            self.calls.saturating_sub(1) as f64 * 1000.0 / self.wall_ms as f64
        }
    }

    /// Mean engine `DtUpdate` milliseconds per call.
    #[must_use]
    pub fn engine_ms_per_call(&self) -> f64 {
        Self::per_call_ms(self.engine_ns, self.calls)
    }

    /// Mean post-tick milliseconds per call.
    #[must_use]
    pub fn post_ms_per_call(&self) -> f64 {
        Self::per_call_ms(self.post_ns, self.calls)
    }

    /// Mean frame cap wait milliseconds per call.
    #[must_use]
    pub fn wait_ms_per_call(&self) -> f64 {
        Self::per_call_ms(self.wait_ns, self.calls)
    }

    /// Frame cap wait as a percentage of the wall span.
    #[must_use]
    pub fn wait_share_pct(&self) -> f64 {
        Self::share_pct(self.wait_ns, self.wall_ms)
    }

    /// Engine `DtUpdate` time as a percentage of the wall span.
    #[must_use]
    pub fn engine_share_pct(&self) -> f64 {
        Self::share_pct(self.engine_ns, self.wall_ms)
    }

    /// Post-tick time as a percentage of the wall span.
    #[must_use]
    pub fn post_share_pct(&self) -> f64 {
        Self::share_pct(self.post_ns, self.wall_ms)
    }

    fn per_call_ms(ns: u64, calls: u64) -> f64 {
        if calls == 0 {
            0.0
        } else {
            ns as f64 / 1e6 / calls as f64
        }
    }

    fn share_pct(ns: u64, wall_ms: u64) -> f64 {
        if wall_ms == 0 {
            0.0
        } else {
            ns as f64 / 1e4 / wall_ms as f64
        }
    }
}

/// Lock-free per-instance frame profile (see the module docs).
#[derive(Debug)]
pub struct FrameProfile {
    slots: [VehicleProfile; PROFILE_SLOTS],
    dropped: AtomicU64,
}

impl Default for FrameProfile {
    fn default() -> Self {
        Self::new()
    }
}

impl FrameProfile {
    /// Empty profile (`const`-constructible).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            slots: [const { VehicleProfile::new() }; PROFILE_SLOTS],
            dropped: AtomicU64::new(0),
        }
    }

    /// Records one `DtUpdate(dt)` call of vehicle `this` (handler ID
    /// `handler`) that spent `engine_ns` in the engine's own update,
    /// `post_ns` in our post-tick work and `wait_ns` in the §36.12 frame
    /// cap wait, ending at wall time `now_ms`. A
    /// null `this`, a negative / non-finite `dt`, or a fifth distinct
    /// instance is only counted in [`Self::dropped`]. Never panics, never
    /// allocates.
    ///
    /// Never inlined, and every 64-bit add goes through [`add64`]: see
    /// [`crate::car_step::CarStepStats::record`] for the i686 code
    /// generation problem this avoids.
    #[inline(never)]
    #[allow(clippy::too_many_arguments)] // one flat call per frame, no struct
    pub fn record(
        &self,
        this: u32,
        handler: u32,
        dt: f32,
        engine_ns: u64,
        post_ns: u64,
        wait_ns: u64,
        now_ms: u64,
    ) {
        if this == 0 || !dt.is_finite() || dt < 0.0 {
            add64(&self.dropped, 1);
            return;
        }
        let Some(s) = self.slot(this) else {
            add64(&self.dropped, 1);
            return;
        };
        // Only the main thread records, so load-then-add cannot race.
        if s.calls.load(Ordering::Relaxed) == 0 {
            s.first_ms.store(now_ms, Ordering::Relaxed);
        }
        add64(&s.calls, 1);
        s.last_ms.store(now_ms, Ordering::Relaxed);
        s.handler.store(handler, Ordering::Relaxed);
        add64(&s.engine_ns, engine_ns);
        add64(&s.post_ns, post_ns);
        if wait_ns != 0 {
            add64(&s.wait_ns, wait_ns);
        }
        // Saturating float -> int cast; `dt` is finite and non-negative.
        add64(&s.dt_micro, (f64::from(dt) * 1e6) as u64);
        // Non-negative floats order like their bit patterns.
        s.dt_max_bits.fetch_max(dt.to_bits(), Ordering::Relaxed);
        s.window_dt_max_bits
            .fetch_max(dt.to_bits(), Ordering::Relaxed);
        if let Some(b) = s.bins.get(dt_bin(dt)) {
            add64(b, 1);
        }
    }

    /// The slot of `this`, claiming a free one on first sight.
    fn slot(&self, this: u32) -> Option<&VehicleProfile> {
        for s in &self.slots {
            let cur = s.this.load(Ordering::Relaxed);
            if cur == this {
                return Some(s);
            }
            if cur == 0 {
                match s
                    .this
                    .compare_exchange(0, this, Ordering::Relaxed, Ordering::Relaxed)
                {
                    Ok(_) => return Some(s),
                    Err(other) if other == this => return Some(s),
                    Err(_) => {}
                }
            }
        }
        None
    }

    /// Calls that were not recorded (see [`Self::record`]).
    #[must_use]
    pub fn dropped(&self) -> u64 {
        self.dropped.load(Ordering::Relaxed)
    }

    /// Snapshot of slot `i` (`None` past the table or for an unused slot).
    #[must_use]
    pub fn snapshot(&self, i: usize) -> Option<VehicleProfileSnapshot> {
        let s = self.slots.get(i)?;
        let this = s.this.load(Ordering::Relaxed);
        let calls = s.calls.load(Ordering::Relaxed);
        if this == 0 || calls == 0 {
            return None;
        }
        let mut bins = [0u64; DT_BINS];
        for (b, a) in bins.iter_mut().zip(&s.bins) {
            *b = a.load(Ordering::Relaxed);
        }
        Some(VehicleProfileSnapshot {
            this,
            handler: s.handler.load(Ordering::Relaxed),
            calls,
            engine_ns: s.engine_ns.load(Ordering::Relaxed),
            post_ns: s.post_ns.load(Ordering::Relaxed),
            wait_ns: s.wait_ns.load(Ordering::Relaxed),
            dt_micro: s.dt_micro.load(Ordering::Relaxed),
            dt_max: f32::from_bits(s.dt_max_bits.load(Ordering::Relaxed)),
            wall_ms: s
                .last_ms
                .load(Ordering::Relaxed)
                .saturating_sub(s.first_ms.load(Ordering::Relaxed)),
            bins,
        })
    }

    /// The slot index and snapshot of the instance with handler ID
    /// `handler` (the first one, if several).
    #[must_use]
    pub fn snapshot_handler(&self, handler: u32) -> Option<(usize, VehicleProfileSnapshot)> {
        (0..PROFILE_SLOTS).find_map(|i| {
            self.snapshot(i)
                .filter(|p| p.handler == handler)
                .map(|p| (i, p))
        })
    }

    /// Returns and clears the largest `dt` of slot `i` since the previous
    /// call (`0` past the table): the per-window maximum of §36.10.
    pub fn take_window_dt_max(&self, i: usize) -> f32 {
        self.slots.get(i).map_or(0.0, |s| {
            f32::from_bits(s.window_dt_max_bits.swap(0, Ordering::Relaxed))
        })
    }

    /// Clears every slot (a new city or a new run).
    pub fn reset(&self) {
        for s in &self.slots {
            s.calls.store(0, Ordering::Relaxed);
            s.engine_ns.store(0, Ordering::Relaxed);
            s.post_ns.store(0, Ordering::Relaxed);
            s.wait_ns.store(0, Ordering::Relaxed);
            s.dt_micro.store(0, Ordering::Relaxed);
            s.dt_max_bits.store(0, Ordering::Relaxed);
            s.window_dt_max_bits.store(0, Ordering::Relaxed);
            s.first_ms.store(0, Ordering::Relaxed);
            s.last_ms.store(0, Ordering::Relaxed);
            for b in &s.bins {
                b.store(0, Ordering::Relaxed);
            }
            s.handler.store(0, Ordering::Relaxed);
            s.this.store(0, Ordering::Relaxed);
        }
        self.dropped.store(0, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The cartraffic handler ID.
    const CAR: u32 = 0x54AB_DF8C;

    #[test]
    fn dt_bins_split_at_the_car_substep_ceiling() {
        assert_eq!(dt_bin(0.0), 0);
        assert_eq!(dt_bin(0.0116), 0, "Llama at ~86 fps");
        assert_eq!(dt_bin(0.023), 1, "Cheetah at ~86 fps");
        assert_eq!(dt_bin(0.047), 2, "2x");
        assert_eq!(dt_bin(0.0999), 3, "still one car sub-step");
        assert_eq!(dt_bin(0.1), 4, "the car step splits from here");
        assert_eq!(dt_bin(0.236), 5);
        assert_eq!(dt_bin(0.8), 7);
        assert_eq!(dt_bin(f32::MAX), DT_BINS - 1);
    }

    #[test]
    fn records_per_instance_rates_shares_and_the_dt_distribution() {
        let p = FrameProfile::new();
        assert_eq!(p.snapshot(0), None);
        // 101 frames of 10 ms: 4 ms in the engine, 1 ms in our tick.
        for i in 0..101u64 {
            p.record(0x1000, CAR, 0.02, 4_000_000, 1_000_000, 0, 500 + i * 10);
            p.record(0x2000, 7, 0.02, 100_000, 0, 0, 500 + i * 10);
        }
        // One long frame on the first instance.
        p.record(0x1000, CAR, 0.3, 40_000_000, 1_000_000, 0, 1_600);
        let a = p.snapshot(0).unwrap();
        assert_eq!((a.this, a.calls, a.wall_ms), (0x1000, 102, 1_100));
        assert_eq!(a.handler, CAR);
        assert_eq!(a.bins[1], 101);
        assert_eq!(a.bins[5], 1);
        assert_eq!(a.bins.iter().sum::<u64>(), a.calls);
        assert!((a.dt_max - 0.3).abs() < 1e-6);
        assert!((a.dt_mean() - (101.0 * 0.02 + 0.3) / 102.0).abs() < 1e-6);
        assert!((a.calls_per_s() - 101.0 / 1.1).abs() < 1e-9);
        assert!((a.engine_ms_per_call() - 444.0 / 102.0).abs() < 1e-9);
        assert!((a.engine_share_pct() - 444.0 / 1_100.0 * 100.0).abs() < 1e-9);
        assert!((a.post_share_pct() - 102.0 / 1_100.0 * 100.0).abs() < 1e-9);
        let b = p.snapshot(1).unwrap();
        assert_eq!(
            (b.this, b.handler, b.calls, b.wall_ms),
            (0x2000, 7, 101, 1_000)
        );
        assert!((b.calls_per_s() - 100.0).abs() < 1e-9);
        assert_eq!(p.snapshot(2), None);
        assert_eq!(p.snapshot(PROFILE_SLOTS), None);
        assert_eq!(p.dropped(), 0);
    }

    #[test]
    fn bad_input_and_extra_instances_are_dropped_not_recorded() {
        let p = FrameProfile::new();
        p.record(0, CAR, 0.02, 1, 1, 0, 1);
        p.record(0x1000, CAR, f32::NAN, 1, 1, 0, 1);
        p.record(0x1000, CAR, -0.5, 1, 1, 0, 1);
        p.record(0x1000, CAR, f32::INFINITY, 1, 1, 0, 1);
        assert_eq!((p.dropped(), p.snapshot(0)), (4, None));
        for i in 0..PROFILE_SLOTS as u32 + 2 {
            p.record(0x1000 + i, CAR, 0.02, 1, 1, 0, 1);
        }
        assert_eq!(p.dropped(), 6, "two instances past the table");
        assert!((0..PROFILE_SLOTS).all(|i| p.snapshot(i).is_some()));
        p.reset();
        assert_eq!(p.dropped(), 0);
        assert!((0..PROFILE_SLOTS).all(|i| p.snapshot(i).is_none()));
        // A reset frees the slots for new instances.
        p.record(0x9000, CAR, 0.02, 1, 1, 0, 7);
        assert_eq!(p.snapshot(0).map(|s| s.this), Some(0x9000));
    }

    #[test]
    fn handler_lookup_and_window_dt_max() {
        let p = FrameProfile::new();
        assert_eq!(p.snapshot_handler(CAR), None);
        p.record(0x2000, 7, 0.5, 1, 1, 0, 1);
        p.record(0x1000, CAR, 0.02, 1, 1, 0, 1);
        p.record(0x1000, CAR, 0.04, 1, 1, 0, 2);
        let (i, s) = p.snapshot_handler(CAR).unwrap();
        assert_eq!((i, s.this, s.calls), (1, 0x1000, 2));
        assert!((p.take_window_dt_max(i) - 0.04).abs() < 1e-7);
        assert_eq!(p.take_window_dt_max(i), 0.0, "cleared by the take");
        p.record(0x1000, CAR, 0.03, 1, 1, 0, 3);
        assert!((p.take_window_dt_max(i) - 0.03).abs() < 1e-7);
        assert!(
            (p.snapshot(i).unwrap().dt_max - 0.04).abs() < 1e-7,
            "whole run kept"
        );
        assert_eq!(p.take_window_dt_max(PROFILE_SLOTS), 0.0);
    }

    #[test]
    fn cap_wait_is_its_own_bucket_and_the_shares_add_up() {
        let p = FrameProfile::new();
        // 61 frames of 16 ms at a 60 fps cap: 3 ms engine, 1 ms ours,
        // 12 ms cap wait (the rest of the frame is outside the hook).
        for i in 0..61u64 {
            p.record(
                0x1000,
                CAR,
                0.0333,
                3_000_000,
                1_000_000,
                12_000_000,
                i * 16,
            );
        }
        let a = p.snapshot(0).unwrap();
        assert_eq!((a.calls, a.wall_ms), (61, 960));
        assert!((a.calls_per_s() - 62.5).abs() < 1e-9);
        assert!((a.engine_ms_per_call() - 3.0).abs() < 1e-9);
        assert!((a.post_ms_per_call() - 1.0).abs() < 1e-9);
        assert!((a.wait_ms_per_call() - 12.0).abs() < 1e-9);
        let total = a.engine_share_pct() + a.post_share_pct() + a.wait_share_pct();
        assert!(
            (total - 61.0 * 16.0 / 960.0 * 100.0).abs() < 1e-6,
            "{total}"
        );
        p.reset();
        p.record(0x1000, CAR, 0.02, 1, 1, 0, 1);
        assert_eq!(p.snapshot(0).unwrap().wait_ns, 0);
    }

    #[test]
    fn empty_spans_give_zero_rates() {
        let s = VehicleProfileSnapshot {
            calls: 1,
            engine_ns: 5,
            ..VehicleProfileSnapshot::default()
        };
        assert_eq!(s.calls_per_s(), 0.0);
        assert_eq!(s.engine_share_pct(), 0.0);
        let z = VehicleProfileSnapshot::default();
        assert_eq!((z.dt_mean(), z.engine_ms_per_call()), (0.0, 0.0));
    }
}
