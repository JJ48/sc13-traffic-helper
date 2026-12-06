//! Simoder module lifecycle state machine (portable, no Win32).
//!
//! ```text
//!  Cold ──prepare──▶ Prepared ──admit──▶ Ready ──quiesce──▶ Stopping ──drain──▶ Stopped
//!   │                   │                  │                    │ (BUSY: stays)
//!   └─────────── any validation failure ───┴──────▶ Faulted ────┘ (quiesce/drain allowed)
//! ```
//!
//! * `prepare` runs once, never listens or publishes (Simoder contract).
//! * `admit` happens only after host trust/activation; hooks install here.
//! * `quiesce` is idempotent and **non-blocking**: it only flips atomics
//!   (kill switch + shutdown flag). Allowed from every state.
//! * `drain` confirms no callback is running; it returns `BUSY` (and keeps
//!   the module loaded) while any hook is in flight.
//!
//! Every transition checks the host-issued owner handle.

use crate::abi::{SdHandle, SdLifecycleState, SdResult};

/// Lifecycle states (map 1:1 onto [`SdLifecycleState`] for host snapshots).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    /// Loaded, nothing done.
    Cold,
    /// `SdPrepare` succeeded (profile resolved, state allocated).
    Prepared,
    /// `SdAdmit` succeeded (hooks installed and live).
    Ready,
    /// `SdQuiesce` called: hooks bypass, no new work.
    Stopping,
    /// `SdDrain` succeeded.
    Stopped,
    /// A transition failed; the runtime is inert (vanilla).
    Faulted,
}

impl Phase {
    /// Host-visible lifecycle value.
    #[must_use]
    pub const fn to_sd(self) -> SdLifecycleState {
        match self {
            Self::Cold => SdLifecycleState::COLD,
            Self::Prepared => SdLifecycleState::STARTING,
            Self::Ready => SdLifecycleState::READY,
            Self::Stopping => SdLifecycleState::STOPPING,
            Self::Stopped => SdLifecycleState::STOPPED,
            Self::Faulted => SdLifecycleState::FAULTED,
        }
    }
}

/// Owner-checked lifecycle state machine.
#[derive(Clone, Copy, Debug)]
pub struct Lifecycle {
    phase: Phase,
    owner: SdHandle,
}

impl Default for Lifecycle {
    fn default() -> Self {
        Self::new()
    }
}

impl Lifecycle {
    /// A cold module.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            phase: Phase::Cold,
            owner: SdHandle::NULL,
        }
    }

    /// Current phase.
    #[must_use]
    pub const fn phase(&self) -> Phase {
        self.phase
    }

    /// Host-issued owner (NULL before prepare).
    #[must_use]
    pub const fn owner(&self) -> SdHandle {
        self.owner
    }

    fn owned_by(&self, owner: SdHandle) -> bool {
        owner != SdHandle::NULL && owner == self.owner
    }

    /// `Cold → Prepared` once `work` succeeds; `work` failing → `Faulted`.
    pub fn prepare(
        &mut self,
        owner: SdHandle,
        work: impl FnOnce() -> Result<(), SdResult>,
    ) -> SdResult {
        if owner == SdHandle::NULL {
            return SdResult::INVALID;
        }
        match self.phase {
            Phase::Cold => {}
            Phase::Prepared | Phase::Ready if self.owner == owner => return SdResult::OK,
            _ => return SdResult::CONFLICT,
        }
        self.owner = owner;
        match work() {
            Ok(()) => {
                self.phase = Phase::Prepared;
                SdResult::OK
            }
            Err(e) => {
                self.phase = Phase::Faulted;
                e
            }
        }
    }

    /// `Prepared → Ready` once `work` (hook install) succeeds.
    pub fn admit(
        &mut self,
        owner: SdHandle,
        work: impl FnOnce() -> Result<(), SdResult>,
    ) -> SdResult {
        if !self.owned_by(owner) {
            return SdResult::DENIED;
        }
        match self.phase {
            Phase::Prepared => {}
            Phase::Ready => return SdResult::OK,
            Phase::Cold => return SdResult::NOT_READY,
            _ => return SdResult::CONFLICT,
        }
        match work() {
            Ok(()) => {
                self.phase = Phase::Ready;
                SdResult::OK
            }
            Err(e) => {
                self.phase = Phase::Faulted;
                e
            }
        }
    }

    /// Any non-terminal phase → `Stopping` (idempotent). `signal` must only
    /// flip atomics; it runs on every call that is not already stopped.
    pub fn quiesce(&mut self, owner: SdHandle, signal: impl FnOnce()) -> SdResult {
        if !self.owned_by(owner) {
            return SdResult::DENIED;
        }
        match self.phase {
            Phase::Stopped => SdResult::OK,
            Phase::Cold => SdResult::NOT_READY,
            Phase::Faulted => {
                signal();
                SdResult::OK
            }
            Phase::Prepared | Phase::Ready | Phase::Stopping => {
                signal();
                self.phase = Phase::Stopping;
                SdResult::OK
            }
        }
    }

    /// `Stopping | Faulted → Stopped` once `work` reports no callback in
    /// flight. `work` returning `BUSY` keeps the phase (host retries).
    pub fn drain(
        &mut self,
        owner: SdHandle,
        work: impl FnOnce() -> Result<(), SdResult>,
    ) -> SdResult {
        if !self.owned_by(owner) {
            return SdResult::DENIED;
        }
        match self.phase {
            Phase::Stopped => return SdResult::OK,
            Phase::Stopping | Phase::Faulted => {}
            // Drain without quiesce is a host ordering bug.
            Phase::Cold | Phase::Prepared | Phase::Ready => return SdResult::NOT_READY,
        }
        match work() {
            Ok(()) => {
                self.phase = Phase::Stopped;
                SdResult::OK
            }
            Err(e) => e,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const OWNER: SdHandle = SdHandle::new(3, 7);
    const OTHER: SdHandle = SdHandle::new(3, 8);

    #[test]
    fn happy_path() {
        let mut l = Lifecycle::new();
        assert_eq!(l.phase().to_sd(), SdLifecycleState::COLD);
        assert_eq!(l.prepare(OWNER, || Ok(())), SdResult::OK);
        assert_eq!(l.phase(), Phase::Prepared);
        assert_eq!(l.admit(OWNER, || Ok(())), SdResult::OK);
        assert_eq!(l.phase().to_sd(), SdLifecycleState::READY);
        let mut signalled = 0;
        assert_eq!(l.quiesce(OWNER, || signalled += 1), SdResult::OK);
        assert_eq!(l.quiesce(OWNER, || signalled += 1), SdResult::OK);
        assert_eq!(signalled, 2, "quiesce is idempotent and re-signals");
        assert_eq!(l.phase(), Phase::Stopping);
        assert_eq!(l.drain(OWNER, || Err(SdResult::BUSY)), SdResult::BUSY);
        assert_eq!(l.phase(), Phase::Stopping);
        assert_eq!(l.drain(OWNER, || Ok(())), SdResult::OK);
        assert_eq!(l.phase(), Phase::Stopped);
        assert_eq!(l.drain(OWNER, || panic!("not re-run")), SdResult::OK);
    }

    #[test]
    fn owner_is_enforced() {
        let mut l = Lifecycle::new();
        assert_eq!(l.prepare(SdHandle::NULL, || Ok(())), SdResult::INVALID);
        assert_eq!(l.prepare(OWNER, || Ok(())), SdResult::OK);
        assert_eq!(l.prepare(OTHER, || Ok(())), SdResult::CONFLICT);
        assert_eq!(l.admit(OTHER, || Ok(())), SdResult::DENIED);
        assert_eq!(l.quiesce(OTHER, || ()), SdResult::DENIED);
        assert_eq!(l.drain(OTHER, || Ok(())), SdResult::DENIED);
        assert_eq!(l.phase(), Phase::Prepared);
    }

    #[test]
    fn failures_fault_and_ordering_is_checked() {
        let mut l = Lifecycle::new();
        assert_eq!(l.admit(OWNER, || Ok(())), SdResult::DENIED, "no owner yet");
        assert_eq!(
            l.prepare(OWNER, || Err(SdResult::VERSION)),
            SdResult::VERSION
        );
        assert_eq!(l.phase(), Phase::Faulted);
        assert_eq!(l.admit(OWNER, || Ok(())), SdResult::CONFLICT);
        assert_eq!(l.quiesce(OWNER, || ()), SdResult::OK);
        assert_eq!(l.phase(), Phase::Faulted);
        assert_eq!(l.drain(OWNER, || Ok(())), SdResult::OK);
        assert_eq!(l.phase(), Phase::Stopped);

        let mut l = Lifecycle::new();
        l.prepare(OWNER, || Ok(()));
        assert_eq!(l.drain(OWNER, || Ok(())), SdResult::NOT_READY);
        assert_eq!(
            l.admit(OWNER, || Err(SdResult::CONFLICT)),
            SdResult::CONFLICT
        );
        assert_eq!(l.phase(), Phase::Faulted);
    }
}
