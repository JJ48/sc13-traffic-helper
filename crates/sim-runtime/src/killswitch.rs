//! Atomic mid-session kill switch.
//!
//! The kill switch is a **bypass flag**, never an unhook: hooks stay
//! installed and every hook body checks [`KillSwitch::is_tripped`] on entry,
//! passing straight through to the original function when it is set. Live
//! trampoline unhooking mid-flight is what crashed the game in Phase 1
//! (`0xc0000409` in freed trampoline memory), so it is never done here.
//!
//! States:
//!
//! ```text
//!            trip(Manual|Fault)              rearm()
//!   Armed ─────────────────────────▶ Tripped ───────▶ Armed
//!     │                                 │
//!     │ trip(Panic|Shutdown)            │ trip(Panic|Shutdown)
//!     ▼                                 ▼
//!   Latched (sticky: rearm() refused until a new runtime instance)
//! ```
//!
//! Every transition bumps an epoch, so the main thread can run a one-shot
//! "restore vanilla" step exactly once per trip ([`KillSwitch::epoch`]).

use core::sync::atomic::{AtomicU32, AtomicU64, Ordering};

/// Why the switch tripped.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum TripReason {
    /// User hotkey / host request; can be re-armed.
    Manual = 1,
    /// Runtime validation fault (e.g. engine layout drifted); can be re-armed.
    Fault = 2,
    /// A hook callback panicked; sticky.
    Panic = 3,
    /// `SdQuiesce` / shutdown; sticky.
    Shutdown = 4,
}

impl TripReason {
    const fn from_u32(v: u32) -> Option<Self> {
        match v {
            1 => Some(Self::Manual),
            2 => Some(Self::Fault),
            3 => Some(Self::Panic),
            4 => Some(Self::Shutdown),
            _ => None,
        }
    }

    /// Sticky reasons cannot be re-armed.
    #[must_use]
    pub const fn is_sticky(self) -> bool {
        matches!(self, Self::Panic | Self::Shutdown)
    }

    const fn rank(self) -> u32 {
        if self.is_sticky() { 2 } else { 1 }
    }
}

/// Why [`KillSwitch::rearm`] refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RearmError {
    /// The switch is not tripped.
    NotTripped,
    /// The trip reason is sticky.
    Sticky(TripReason),
}

/// Lock-free kill switch (`const`-constructible for statics).
#[derive(Debug, Default)]
pub struct KillSwitch {
    /// 0 = armed, otherwise a [`TripReason`] value.
    reason: AtomicU32,
    /// Bumped on every state change.
    epoch: AtomicU64,
    /// Total trips (diagnostic).
    trips: AtomicU32,
}

impl KillSwitch {
    /// An armed switch.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            reason: AtomicU32::new(0),
            epoch: AtomicU64::new(0),
            trips: AtomicU32::new(0),
        }
    }

    /// `true` when hooks must pass straight through to vanilla. One
    /// `Acquire` load: cheap enough for every hook entry.
    #[inline]
    #[must_use]
    pub fn is_tripped(&self) -> bool {
        self.reason.load(Ordering::Acquire) != 0
    }

    /// The reason word itself (`0` = armed), for naked front ends that
    /// test the switch with one load (§36.19).
    #[must_use]
    pub const fn reason_cell(&self) -> &AtomicU32 {
        &self.reason
    }

    /// Current trip reason (`None` while armed).
    #[must_use]
    pub fn reason(&self) -> Option<TripReason> {
        TripReason::from_u32(self.reason.load(Ordering::Acquire))
    }

    /// State epoch (changes on every trip, escalation and re-arm).
    #[must_use]
    pub fn epoch(&self) -> u64 {
        self.epoch.load(Ordering::Acquire)
    }

    /// Number of trips so far.
    #[must_use]
    pub fn trips(&self) -> u32 {
        self.trips.load(Ordering::Relaxed)
    }

    /// Trips the switch. A sticky reason overrides a non-sticky one already
    /// set (escalation); otherwise the first reason wins. Returns `true` if
    /// this call changed the state. Never blocks; safe from any thread.
    pub fn trip(&self, reason: TripReason) -> bool {
        let mut cur = self.reason.load(Ordering::Acquire);
        loop {
            let escalate = match TripReason::from_u32(cur) {
                None => true,
                Some(old) => reason.rank() > old.rank(),
            };
            if !escalate {
                return false;
            }
            match self.reason.compare_exchange_weak(
                cur,
                reason as u32,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    self.trips.fetch_add(1, Ordering::Relaxed);
                    self.epoch.fetch_add(1, Ordering::AcqRel);
                    return true;
                }
                Err(now) => cur = now,
            }
        }
    }

    /// Re-arms after a non-sticky trip.
    ///
    /// # Errors
    /// [`RearmError::NotTripped`] or [`RearmError::Sticky`].
    pub fn rearm(&self) -> Result<(), RearmError> {
        let cur = self.reason.load(Ordering::Acquire);
        let Some(reason) = TripReason::from_u32(cur) else {
            return Err(RearmError::NotTripped);
        };
        if reason.is_sticky() {
            return Err(RearmError::Sticky(reason));
        }
        match self
            .reason
            .compare_exchange(cur, 0, Ordering::AcqRel, Ordering::Acquire)
        {
            Ok(_) => {
                self.epoch.fetch_add(1, Ordering::AcqRel);
                Ok(())
            }
            // Raced with an escalation to a sticky reason (or another rearm).
            Err(now) => match TripReason::from_u32(now) {
                Some(r) if r.is_sticky() => Err(RearmError::Sticky(r)),
                Some(_) => Err(RearmError::NotTripped),
                None => Err(RearmError::NotTripped),
            },
        }
    }

    /// Toggles a manual trip (hotkey): trips if armed, re-arms if manually
    /// tripped. Returns the new tripped state.
    pub fn toggle_manual(&self) -> bool {
        if self.is_tripped() {
            let _ = self.rearm();
        } else {
            self.trip(TripReason::Manual);
        }
        self.is_tripped()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn trip_and_rearm_cycle() {
        let k = KillSwitch::new();
        assert!(!k.is_tripped());
        assert_eq!(k.rearm(), Err(RearmError::NotTripped));
        let e0 = k.epoch();
        assert!(k.trip(TripReason::Manual));
        assert!(k.is_tripped());
        assert_eq!(k.reason(), Some(TripReason::Manual));
        assert!(!k.trip(TripReason::Fault), "first non-sticky reason wins");
        assert_eq!(k.reason(), Some(TripReason::Manual));
        assert!(k.epoch() > e0);
        let e1 = k.epoch();
        assert_eq!(k.rearm(), Ok(()));
        assert!(!k.is_tripped());
        assert!(k.epoch() > e1);
        assert_eq!(k.trips(), 1);
    }

    #[test]
    fn sticky_reasons_escalate_and_latch() {
        let k = KillSwitch::new();
        k.trip(TripReason::Fault);
        assert!(k.trip(TripReason::Panic), "panic escalates a fault");
        assert_eq!(k.reason(), Some(TripReason::Panic));
        assert!(!k.trip(TripReason::Shutdown), "already sticky");
        assert!(!k.trip(TripReason::Manual));
        assert_eq!(k.rearm(), Err(RearmError::Sticky(TripReason::Panic)));
        assert!(k.is_tripped());
        assert!(k.toggle_manual(), "toggle cannot clear a latched switch");
    }

    #[test]
    fn toggle_manual_flips() {
        let k = KillSwitch::new();
        assert!(k.toggle_manual());
        assert!(!k.toggle_manual());
        assert!(k.toggle_manual());
    }

    #[test]
    fn concurrent_trips_count_once_per_transition() {
        let k = Arc::new(KillSwitch::new());
        let threads: Vec<_> = (0..8)
            .map(|i| {
                let k = Arc::clone(&k);
                std::thread::spawn(move || {
                    k.trip(if i % 2 == 0 {
                        TripReason::Manual
                    } else {
                        TripReason::Shutdown
                    })
                })
            })
            .collect();
        let changed = threads
            .into_iter()
            .map(|t| t.join().unwrap())
            .filter(|&c| c)
            .count();
        assert!((1..=2).contains(&changed));
        assert_eq!(k.reason(), Some(TripReason::Shutdown));
        assert_eq!(k.trips() as usize, changed);
    }
}
