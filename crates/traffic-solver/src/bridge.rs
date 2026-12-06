//! Main-thread / worker coordination.
//!
//! This module models the runtime boundary of the DLL:
//!
//! ```text
//!  sim thread                         solver worker
//!  ----------                         -------------
//!  snapshot columns -> stage()  --->  job triple buffer  --> solve(job, cancel)
//!  submit(stamp)                                               |
//!  poll(live stamp) <---  result triple buffer  <---  publish  <+
//! ```
//!
//! * [`TripleBuffer`]: wait-free single-producer / single-consumer triple
//!   buffer. The writer never blocks the reader and the reader never blocks
//!   the writer; the reader always sees the newest complete value. Buffers
//!   are pre-allocated, so steady-state traffic does not allocate.
//! * [`AsyncBridge`]: latest-wins asynchronous mode. The sim thread never
//!   waits: [`AsyncBridge::poll`] returns the newest result *only if* its
//!   stamp equals the live stamp and the worker is alive; otherwise `None`
//!   (vanilla fallback). A topology change announced with
//!   [`AsyncBridge::notify_topology`] cancels the in-flight solve at its next
//!   cancel check. A panic in the solve function is caught: the worker stops,
//!   is reported dead, and its old results are never served again.
//! * [`LockstepBridge`]: deterministic `e + K` mode for reproducible
//!   benchmarks and replays: the result of the job submitted at tick `e` is
//!   consumed exactly at tick `e + K`, blocking if needed (or with a
//!   timeout, see [`LockstepBridge::consume_timeout`]).
//!
//! Result buffers are recycled, and which buffer a solve writes into depends
//! on timing. Keep cross-tick solver state (hysteresis fields, sink prices,
//! EMA) in the worker closure, never in the result type, or the output stops
//! being deterministic.
//!
//! # DLL unload
//!
//! Never join a worker thread from `DllMain(DLL_PROCESS_DETACH)`: Windows
//! holds the loader lock there, and a thread that is still starting or
//! exiting needs that lock, so the join deadlocks. Call
//! [`AsyncBridge::shutdown`] (and drop every [`LockstepBridge`]) from the
//! runtime's own teardown hook *before* the DLL is unloaded. Inside
//! `DllMain` itself, at most call [`AsyncBridge::signal_shutdown`], which
//! never blocks.

use std::cell::{Cell, UnsafeCell};
use std::marker::PhantomData;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, SyncSender, TrySendError, sync_channel};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use crate::graph::GraphStamp;

const INDEX_MASK: u8 = 0b011;
const FRESH: u8 = 0b100;

struct TripleShared<T> {
    slots: [UnsafeCell<T>; 3],
    /// Index of the shared middle slot, plus the `FRESH` bit when it holds a
    /// value the reader has not taken yet.
    middle: AtomicU8,
}

// SAFETY: at any time each of the three slots is owned by exactly one party:
// the writer (`back`), the reader (`front`) or the shared middle. Ownership
// moves only through an `AcqRel` swap on `middle`, which also orders the slot
// contents. A party only touches the slot it owns, so no slot is ever accessed
// from two threads at once. `T: Send` is required because values written on
// one thread are read on another. Shared `&T` access from several threads is
// gated separately on the reader (see `TripleReader`).
unsafe impl<T: Send> Sync for TripleShared<T> {}

/// Namespace for creating triple buffers.
pub struct TripleBuffer;

impl TripleBuffer {
    /// Creates a writer / reader pair. All three slots start as `make()`.
    pub fn with<T: Send>(mut make: impl FnMut() -> T) -> (TripleWriter<T>, TripleReader<T>) {
        let shared = Arc::new(TripleShared {
            slots: [
                UnsafeCell::new(make()),
                UnsafeCell::new(make()),
                UnsafeCell::new(make()),
            ],
            middle: AtomicU8::new(1),
        });
        (
            TripleWriter {
                shared: Arc::clone(&shared),
                back: 0,
            },
            TripleReader {
                shared,
                front: 2,
                _not_sync: PhantomData,
            },
        )
    }
}

/// Writing end of a triple buffer.
pub struct TripleWriter<T> {
    shared: Arc<TripleShared<T>>,
    back: u8,
}

impl<T> TripleWriter<T> {
    /// The private back buffer.
    ///
    /// It holds an *older* value (not necessarily the last one written), so
    /// writers must overwrite it fully (for example with `copy_from`).
    pub fn back_mut(&mut self) -> &mut T {
        // SAFETY: the writer exclusively owns slot `back` (see `TripleShared`),
        // and `&mut self` prevents publishing while this borrow is alive.
        unsafe { &mut *self.shared.slots[usize::from(self.back)].get() }
    }

    /// Publishes the back buffer as the newest value. Wait-free.
    pub fn publish(&mut self) {
        let prev = self.shared.middle.swap(self.back | FRESH, Ordering::AcqRel);
        self.back = prev & INDEX_MASK;
    }
}

/// Reading end of a triple buffer.
///
/// The reader is `Send` when `T: Send`, but `Sync` only when `T: Sync`:
/// [`TripleReader::front`] hands out `&T`, and sharing `&TripleReader<T>`
/// between threads would let several threads read the same `T` at once.
///
/// ```
/// use traffic_solver::bridge::TripleReader;
/// fn assert_send<T: Send>() {}
/// fn assert_sync<T: Sync>() {}
/// assert_send::<TripleReader<std::cell::Cell<u32>>>();
/// assert_sync::<TripleReader<u32>>();
/// ```
///
/// ```compile_fail
/// use traffic_solver::bridge::TripleReader;
/// fn assert_sync<T: Sync>() {}
/// assert_sync::<TripleReader<std::cell::Cell<u32>>>();
/// ```
pub struct TripleReader<T> {
    shared: Arc<TripleShared<T>>,
    front: u8,
    /// Opts out of the automatic `Sync` impl (see the manual impl below).
    _not_sync: PhantomData<Cell<()>>,
}

// SAFETY: `&TripleReader<T>` only gives out `&T` (through `front`); `update`
// needs `&mut self`. Sharing `&T` between threads is sound exactly when
// `T: Sync`, and moving the reader (and so the `T` values) needs `T: Send`.
unsafe impl<T: Send + Sync> Sync for TripleReader<T> {}

impl<T> TripleReader<T> {
    /// Takes the newest published value if there is one. Wait-free.
    /// Returns `true` if the front buffer changed.
    pub fn update(&mut self) -> bool {
        if self.shared.middle.load(Ordering::Acquire) & FRESH == 0 {
            return false;
        }
        let prev = self.shared.middle.swap(self.front, Ordering::AcqRel);
        self.front = prev & INDEX_MASK;
        true
    }

    /// The current front value.
    pub fn front(&self) -> &T {
        // SAFETY: the reader exclusively owns slot `front`, and `&self` keeps
        // `update` (which needs `&mut self`) from running during the borrow.
        unsafe { &*self.shared.slots[usize::from(self.front)].get() }
    }
}

/// Identity of a submitted job.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct JobTicket {
    /// Submission sequence number (starts at 1; 0 = never submitted).
    pub seq: u64,
    /// Sim tick of the snapshot.
    pub tick: u64,
    /// Topology stamp of the snapshot.
    pub stamp: GraphStamp,
    /// Bridge topology version at submit time (moves on every stamp change).
    pub topology_version: u64,
}

/// A value tagged with the ticket of the job it belongs to.
#[derive(Clone, Debug, Default)]
pub struct Stamped<T> {
    /// Ticket.
    pub ticket: JobTicket,
    /// Payload.
    pub value: T,
}

#[derive(Debug, Default)]
struct LiveState {
    /// Last announced stamp. Only writers take this lock; the worker reads
    /// `version` alone, so it never blocks.
    stamp: Mutex<GraphStamp>,
    /// Monotonic topology version: +1 whenever the announced stamp changes
    /// (any field, `city_gen` included). One atomic word, so a reader never
    /// sees a torn `(topology_rev, city_gen)` pair.
    version: AtomicU64,
    shutdown: AtomicBool,
    worker_alive: AtomicBool,
    completed: AtomicU64,
    cancelled: AtomicU64,
    panicked: AtomicU64,
}

impl LiveState {
    /// Announces `stamp` and returns the topology version for it.
    fn announce(&self, stamp: GraphStamp) -> u64 {
        let mut cur = self.stamp.lock().unwrap_or_else(PoisonError::into_inner);
        if *cur == stamp {
            return self.version.load(Ordering::Acquire);
        }
        *cur = stamp;
        self.version.fetch_add(1, Ordering::AcqRel).wrapping_add(1)
    }
}

/// Cancellation check handed to the worker's solve function.
#[derive(Clone, Copy, Debug)]
pub struct CancelToken<'a> {
    live: &'a LiveState,
    version: u64,
}

impl CancelToken<'_> {
    /// Returns `true` if the live topology moved past the job's snapshot or
    /// the bridge is shutting down.
    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.live.shutdown.load(Ordering::Acquire)
            || self.live.version.load(Ordering::Acquire) != self.version
    }
}

/// Bridge counters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BridgeCounters {
    /// Jobs solved and published.
    pub completed: u64,
    /// Jobs dropped because of cancellation or a failed solve.
    pub cancelled: u64,
    /// Solves that panicked (the worker stops after the first one).
    pub panicked: u64,
}

/// Marks the worker dead when its thread exits for any reason.
struct AliveGuard<'a>(&'a LiveState);

impl Drop for AliveGuard<'_> {
    fn drop(&mut self) {
        self.0.worker_alive.store(false, Ordering::Release);
    }
}

/// Latest-wins asynchronous solver bridge with zero-blocking reads.
pub struct AsyncBridge<J: Send + 'static, R: Send + 'static> {
    jobs: TripleWriter<Stamped<J>>,
    results: TripleReader<Stamped<R>>,
    live: Arc<LiveState>,
    worker: Option<JoinHandle<()>>,
    next_seq: u64,
}

impl<J: Default + Send + 'static, R: Default + Send + 'static> AsyncBridge<J, R> {
    /// Spawns the worker thread with a `stack_bytes` stack.
    ///
    /// `solve(job, cancel, out)` writes into a reused result buffer and
    /// returns `true` on success. It should poll `cancel` regularly. A panic
    /// inside `solve` is caught; the worker then stops for good.
    ///
    /// # Errors
    /// Returns the OS error if the thread cannot be spawned.
    pub fn spawn<F>(stack_bytes: usize, mut solve: F) -> std::io::Result<Self>
    where
        F: FnMut(&J, &CancelToken<'_>, &mut R) -> bool + Send + 'static,
    {
        let (jobs, mut job_rx) = TripleBuffer::with(Stamped::<J>::default);
        let (mut result_tx, results) = TripleBuffer::with(Stamped::<R>::default);
        let live = Arc::new(LiveState::default());
        live.worker_alive.store(true, Ordering::Release);
        let worker_live = Arc::clone(&live);
        let spawned = thread::Builder::new()
            .name("sc13-solver-bridge".into())
            .stack_size(stack_bytes)
            .spawn(move || {
                let live = &*worker_live;
                let _alive = AliveGuard(live);
                loop {
                    if live.shutdown.load(Ordering::Acquire) {
                        break;
                    }
                    if !job_rx.update() {
                        thread::park_timeout(Duration::from_millis(20));
                        continue;
                    }
                    let job = job_rx.front();
                    let token = CancelToken {
                        live,
                        version: job.ticket.topology_version,
                    };
                    if token.is_cancelled() {
                        live.cancelled.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                    let out = result_tx.back_mut();
                    out.ticket = job.ticket;
                    let solved = catch_unwind(AssertUnwindSafe(|| {
                        solve(&job.value, &token, &mut out.value)
                    }));
                    match solved {
                        Ok(true) if !token.is_cancelled() => {
                            result_tx.publish();
                            live.completed.fetch_add(1, Ordering::Relaxed);
                        }
                        Ok(_) => {
                            live.cancelled.fetch_add(1, Ordering::Relaxed);
                        }
                        Err(_) => {
                            // The solver state may be half-updated: stop for
                            // good and let the sim thread fall back.
                            live.panicked.fetch_add(1, Ordering::Relaxed);
                            break;
                        }
                    }
                }
            });
        let worker = match spawned {
            Ok(w) => w,
            Err(e) => {
                live.worker_alive.store(false, Ordering::Release);
                return Err(e);
            }
        };
        Ok(Self {
            jobs,
            results,
            live,
            worker: Some(worker),
            next_seq: 1,
        })
    }

    /// The job buffer to fill for the next submission. It holds an older job;
    /// overwrite it fully.
    pub fn stage(&mut self) -> &mut J {
        &mut self.jobs.back_mut().value
    }

    /// Announces the live topology. In-flight solves for other stamps cancel
    /// (any stamp change, `city_gen` alone included). Returns the topology
    /// version.
    pub fn notify_topology(&self, stamp: GraphStamp) -> u64 {
        self.live.announce(stamp)
    }

    /// Publishes the staged job for snapshot `stamp` taken at `tick`.
    pub fn submit(&mut self, stamp: GraphStamp, tick: u64) -> JobTicket {
        let topology_version = self.notify_topology(stamp);
        let ticket = JobTicket {
            seq: self.next_seq,
            tick,
            stamp,
            topology_version,
        };
        self.next_seq += 1;
        self.jobs.back_mut().ticket = ticket;
        self.jobs.publish();
        if let Some(w) = &self.worker {
            w.thread().unpark();
        }
        ticket
    }

    /// Newest result, if the worker is alive and the result's stamp equals
    /// `live`. Never blocks.
    pub fn poll(&mut self, live: GraphStamp) -> Option<(JobTicket, &R)> {
        if !self.is_worker_alive() {
            return None;
        }
        self.results.update();
        let front = self.results.front();
        (front.ticket.seq != 0 && front.ticket.stamp == live)
            .then_some((front.ticket, &front.value))
    }

    /// Like [`AsyncBridge::poll`], and also `None` when the result is older
    /// than `max_age` ticks (`current_tick - ticket.tick > max_age`).
    pub fn poll_with_max_age(
        &mut self,
        live: GraphStamp,
        current_tick: u64,
        max_age: u64,
    ) -> Option<(JobTicket, &R)> {
        self.poll(live)
            .filter(|(t, _)| current_tick.saturating_sub(t.tick) <= max_age)
    }
}

impl<J: Send + 'static, R: Send + 'static> AsyncBridge<J, R> {
    /// Returns `true` while the worker thread runs (not shut down, not
    /// panicked).
    #[must_use]
    pub fn is_worker_alive(&self) -> bool {
        self.live.worker_alive.load(Ordering::Acquire)
    }

    /// Counters.
    #[must_use]
    pub fn counters(&self) -> BridgeCounters {
        BridgeCounters {
            completed: self.live.completed.load(Ordering::Relaxed),
            cancelled: self.live.cancelled.load(Ordering::Relaxed),
            panicked: self.live.panicked.load(Ordering::Relaxed),
        }
    }

    /// Asks the worker to stop and cancels the in-flight solve. Never blocks,
    /// so it is the only bridge call allowed under the Windows loader lock.
    pub fn signal_shutdown(&self) {
        self.live.shutdown.store(true, Ordering::Release);
        if let Some(w) = &self.worker {
            w.thread().unpark();
        }
    }

    /// Stops the worker and joins it. Idempotent. Call it from the runtime's
    /// teardown, never from `DllMain` (see the module docs).
    pub fn shutdown(&mut self) {
        self.signal_shutdown();
        if let Some(w) = self.worker.take() {
            let _ = w.join();
        }
        self.live.worker_alive.store(false, Ordering::Release);
    }
}

impl<J: Send + 'static, R: Send + 'static> Drop for AsyncBridge<J, R> {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// Largest lag accepted by [`LockstepBridge::spawn`].
pub const MAX_LOCKSTEP_LAG: u64 = 64;

/// Errors from the lockstep bridge.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LockstepError {
    /// Ticks must be submitted and consumed in order.
    OutOfOrder {
        /// Tick expected.
        expected: u64,
        /// Tick given.
        got: u64,
    },
    /// The job `consume` needs was never submitted (it would block forever).
    NotSubmitted {
        /// Job tick that is missing.
        expected: u64,
    },
    /// `consume_timeout` ran out of time. The tick can be consumed again.
    Timeout,
    /// The lag is 0 or larger than [`MAX_LOCKSTEP_LAG`].
    InvalidLag {
        /// Lag given.
        k: u64,
    },
    /// The worker thread could not be spawned.
    Spawn(std::io::ErrorKind),
    /// The worker thread stopped.
    WorkerGone,
    /// `submit` ran too far ahead of `consume` (the worker is stalled or
    /// results are not consumed). The tick was not submitted: consume, then
    /// submit it again. `submit` never blocks.
    Backpressure {
        /// Jobs submitted but not consumed yet.
        in_flight: u64,
    },
}

impl std::fmt::Display for LockstepError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::OutOfOrder { expected, got } => {
                write!(
                    f,
                    "lockstep tick out of order: expected {expected}, got {got}"
                )
            }
            Self::NotSubmitted { expected } => {
                write!(f, "lockstep job {expected} was never submitted")
            }
            Self::Timeout => write!(f, "lockstep result timed out"),
            Self::InvalidLag { k } => {
                write!(f, "lockstep lag {k} is not in 1..={MAX_LOCKSTEP_LAG}")
            }
            Self::Spawn(kind) => write!(f, "lockstep worker spawn failed: {kind}"),
            Self::WorkerGone => write!(f, "lockstep worker stopped"),
            Self::Backpressure { in_flight } => {
                write!(f, "lockstep submit refused: {in_flight} jobs in flight")
            }
        }
    }
}

impl std::error::Error for LockstepError {}

/// Deterministic `e + K` lockstep bridge.
///
/// Job `e` is solved on the worker while the sim runs ticks `e + 1 ..`, and
/// its result is applied exactly at tick `e + K`. If the worker is late, the
/// sim blocks (or times out with [`LockstepBridge::consume_timeout`]), so the
/// output never depends on timing. Job and result buffers are recycled
/// through bounded channels (no allocation after warm-up).
pub struct LockstepBridge<J: Send + 'static, R: Send + 'static> {
    k: u64,
    job_tx: Option<SyncSender<(u64, J)>>,
    result_rx: Receiver<(u64, R)>,
    spare_jobs: Receiver<J>,
    spare_results: SyncSender<R>,
    worker: Option<JoinHandle<()>>,
    next_submit: u64,
    next_consume: u64,
}

impl<J: Default + Send + 'static, R: Default + Send + 'static> LockstepBridge<J, R> {
    /// Spawns the worker with lag `k` (`1..=MAX_LOCKSTEP_LAG`).
    ///
    /// # Errors
    /// [`LockstepError::InvalidLag`] for an unsupported `k`, and
    /// [`LockstepError::Spawn`] if the thread cannot be spawned.
    pub fn spawn<F>(k: u64, stack_bytes: usize, mut solve: F) -> Result<Self, LockstepError>
    where
        F: FnMut(&J, &mut R) + Send + 'static,
    {
        if k == 0 || k > MAX_LOCKSTEP_LAG {
            return Err(LockstepError::InvalidLag { k });
        }
        let depth = usize::try_from(k)
            .map_err(|_| LockstepError::InvalidLag { k })?
            .saturating_add(2);
        let (job_tx, job_rx) = sync_channel::<(u64, J)>(depth);
        let (result_tx, result_rx) = sync_channel::<(u64, R)>(depth);
        let (spare_job_tx, spare_jobs) = sync_channel::<J>(depth);
        let (spare_results, spare_result_rx) = sync_channel::<R>(depth);
        let worker = thread::Builder::new()
            .name("sc13-solver-lockstep".into())
            .stack_size(stack_bytes)
            .spawn(move || {
                while let Ok((tick, job)) = job_rx.recv() {
                    let mut out = spare_result_rx.try_recv().unwrap_or_default();
                    solve(&job, &mut out);
                    if result_tx.send((tick, out)).is_err() {
                        break;
                    }
                    let _ = spare_job_tx.try_send(job);
                }
            })
            .map_err(|e| LockstepError::Spawn(e.kind()))?;
        Ok(Self {
            k,
            job_tx: Some(job_tx),
            result_rx,
            spare_jobs,
            spare_results,
            worker: Some(worker),
            next_submit: 0,
            next_consume: 0,
        })
    }

    /// Jobs submitted whose result was not consumed yet.
    #[must_use]
    pub fn in_flight(&self) -> u64 {
        self.next_submit
            .saturating_sub(self.next_consume.saturating_sub(self.k))
    }

    /// Largest [`LockstepBridge::in_flight`] count `submit` accepts:
    /// `K + 2`, the depth of the job channel, so `submit` never blocks.
    #[must_use]
    pub fn max_in_flight(&self) -> u64 {
        self.k.saturating_add(2)
    }

    /// Submits the snapshot of `tick`, filled by `fill` into a recycled job.
    ///
    /// Never blocks: a submit that would run more than
    /// [`LockstepBridge::max_in_flight`] jobs ahead of `consume` (for example
    /// after [`LockstepBridge::consume_timeout`] gave up on a stalled worker)
    /// is refused.
    ///
    /// # Errors
    /// [`LockstepError::OutOfOrder`] unless ticks are submitted 0, 1, 2, ...;
    /// [`LockstepError::Backpressure`] if too many jobs are in flight (`fill`
    /// is not called; submit the same tick again later);
    /// [`LockstepError::WorkerGone`] if the worker stopped.
    pub fn submit(&mut self, tick: u64, fill: impl FnOnce(&mut J)) -> Result<(), LockstepError> {
        if tick != self.next_submit {
            return Err(LockstepError::OutOfOrder {
                expected: self.next_submit,
                got: tick,
            });
        }
        let in_flight = self.in_flight();
        if in_flight >= self.max_in_flight() {
            return Err(LockstepError::Backpressure { in_flight });
        }
        let tx = self.job_tx.as_ref().ok_or(LockstepError::WorkerGone)?;
        let mut job = self.spare_jobs.try_recv().unwrap_or_default();
        fill(&mut job);
        match tx.try_send((tick, job)) {
            Ok(()) => {}
            Err(TrySendError::Full(_)) => {
                return Err(LockstepError::Backpressure { in_flight });
            }
            Err(TrySendError::Disconnected(_)) => return Err(LockstepError::WorkerGone),
        }
        self.next_submit += 1;
        Ok(())
    }

    /// At tick `tick`, applies the result of job `tick - K` with `apply`.
    /// Returns `Ok(false)` during the first `K` ticks (no result yet: vanilla).
    ///
    /// # Errors
    /// [`LockstepError::OutOfOrder`] unless ticks are consumed 0, 1, 2, ...;
    /// [`LockstepError::NotSubmitted`] if job `tick - K` was never submitted
    /// (instead of blocking forever); [`LockstepError::WorkerGone`] if the
    /// worker died. After an error the same tick can be consumed again.
    pub fn consume(
        &mut self,
        tick: u64,
        apply: impl FnOnce(u64, &R),
    ) -> Result<bool, LockstepError> {
        self.consume_inner(tick, None, apply)
    }

    /// Like [`LockstepBridge::consume`], but gives up after `timeout` with
    /// [`LockstepError::Timeout`] if the worker stalls.
    ///
    /// # Errors
    /// As [`LockstepBridge::consume`], plus [`LockstepError::Timeout`].
    pub fn consume_timeout(
        &mut self,
        tick: u64,
        timeout: Duration,
        apply: impl FnOnce(u64, &R),
    ) -> Result<bool, LockstepError> {
        self.consume_inner(tick, Some(timeout), apply)
    }

    fn consume_inner(
        &mut self,
        tick: u64,
        timeout: Option<Duration>,
        apply: impl FnOnce(u64, &R),
    ) -> Result<bool, LockstepError> {
        if tick != self.next_consume {
            return Err(LockstepError::OutOfOrder {
                expected: self.next_consume,
                got: tick,
            });
        }
        if tick < self.k {
            self.next_consume += 1;
            return Ok(false);
        }
        let want = tick - self.k;
        if self.next_submit <= want {
            return Err(LockstepError::NotSubmitted { expected: want });
        }
        let (job_tick, result) = match timeout {
            None => self
                .result_rx
                .recv()
                .map_err(|_| LockstepError::WorkerGone)?,
            Some(t) => self.result_rx.recv_timeout(t).map_err(|e| match e {
                RecvTimeoutError::Timeout => LockstepError::Timeout,
                RecvTimeoutError::Disconnected => LockstepError::WorkerGone,
            })?,
        };
        if job_tick != want {
            return Err(LockstepError::OutOfOrder {
                expected: want,
                got: job_tick,
            });
        }
        self.next_consume += 1;
        apply(job_tick, &result);
        let _ = self.spare_results.try_send(result);
        Ok(true)
    }

    /// Lag `K` in ticks.
    #[must_use]
    pub fn lag(&self) -> u64 {
        self.k
    }
}

impl<J: Send + 'static, R: Send + 'static> Drop for LockstepBridge<J, R> {
    fn drop(&mut self) {
        // Closing the job channel ends the worker loop.
        self.job_tx = None;
        // Drain results so a worker blocked on a full channel can exit.
        while self.result_rx.try_recv().is_ok() {}
        if let Some(w) = self.worker.take() {
            while !w.is_finished() {
                while self.result_rx.try_recv().is_ok() {}
                thread::yield_now();
            }
            let _ = w.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn triple_buffer_latest_wins() {
        let (mut w, mut r) = TripleBuffer::with(|| 0u32);
        assert!(!r.update());
        *w.back_mut() = 1;
        w.publish();
        *w.back_mut() = 2;
        w.publish();
        assert!(r.update());
        assert_eq!(*r.front(), 2);
        assert!(!r.update());
        assert_eq!(*r.front(), 2);
    }

    #[test]
    fn triple_buffer_never_tears_under_contention() {
        let (mut w, mut r) = TripleBuffer::with(|| [0u64; 64]);
        let writer = thread::spawn(move || {
            for seq in 1..=200_000u64 {
                let buf = w.back_mut();
                for x in buf.iter_mut() {
                    *x = seq;
                }
                w.publish();
            }
        });
        let mut last = 0;
        let mut reads = 0u64;
        while !writer.is_finished() || r.update() {
            if r.update() {
                let f = r.front();
                assert!(f.iter().all(|&x| x == f[0]), "torn read");
                assert!(f[0] >= last, "values never go backwards");
                last = f[0];
                reads += 1;
            }
        }
        writer.join().unwrap();
        r.update();
        assert_eq!(r.front()[0], 200_000);
        assert!(reads > 0);
    }

    fn stamp(rev: u64) -> GraphStamp {
        GraphStamp {
            topology_rev: rev,
            city_gen: 1,
            lineage: 1,
        }
    }

    #[test]
    fn async_bridge_poll_is_stamp_checked() {
        let mut b: AsyncBridge<u64, u64> = AsyncBridge::spawn(256 * 1024, |job, _c, out| {
            *out = job * 2;
            true
        })
        .unwrap();
        assert!(b.poll(stamp(1)).is_none(), "nothing solved yet");
        *b.stage() = 21;
        let t = b.submit(stamp(1), 5);
        let start = Instant::now();
        let got = loop {
            if let Some((ticket, &v)) = b.poll(stamp(1)) {
                break (ticket, v);
            }
            assert!(
                start.elapsed() < Duration::from_secs(5),
                "worker never answered"
            );
            thread::yield_now();
        };
        assert_eq!(got, (t, 42));
        // The topology moves on: the old result must not be served.
        b.notify_topology(stamp(2));
        assert!(b.poll(stamp(2)).is_none());
        assert_eq!(b.counters().completed, 1);
    }

    #[test]
    fn async_bridge_cancels_on_topology_change() {
        let mut b: AsyncBridge<u64, u64> = AsyncBridge::spawn(256 * 1024, |job, cancel, out| {
            // A long solve that checks for cancellation.
            let start = Instant::now();
            while start.elapsed() < Duration::from_secs(5) {
                if cancel.is_cancelled() {
                    return false;
                }
                thread::sleep(Duration::from_millis(1));
            }
            *out = *job;
            true
        })
        .unwrap();
        *b.stage() = 1;
        b.submit(stamp(1), 0);
        thread::sleep(Duration::from_millis(30));
        b.notify_topology(stamp(2));
        let start = Instant::now();
        while b.counters().cancelled == 0 {
            assert!(
                start.elapsed() < Duration::from_secs(3),
                "cancel not observed"
            );
            thread::sleep(Duration::from_millis(1));
        }
        assert!(b.poll(stamp(1)).is_none());
        assert!(b.poll(stamp(2)).is_none());
    }

    fn run_lockstep(k: u64, jitter: bool) -> Vec<(u64, u64)> {
        let mut b: LockstepBridge<Vec<u64>, u64> =
            LockstepBridge::spawn(k, 256 * 1024, move |job: &Vec<u64>, out: &mut u64| {
                if jitter {
                    thread::sleep(Duration::from_micros(job[0] % 7 * 100));
                }
                *out = job
                    .iter()
                    .fold(17u64, |h, &x| h.wrapping_mul(31).wrapping_add(x));
            })
            .unwrap();
        let mut applied = Vec::new();
        for tick in 0..40u64 {
            b.consume(tick, |e, r| applied.push((e, *r))).unwrap();
            b.submit(tick, |job| {
                job.clear();
                job.extend((0..8).map(|i| tick * 8 + i));
            })
            .unwrap();
        }
        applied
    }

    #[test]
    fn lockstep_is_deterministic_and_lagged() {
        let a = run_lockstep(2, false);
        let b = run_lockstep(2, true);
        assert_eq!(a, b);
        assert_eq!(a.len(), 38);
        assert_eq!(a[0].0, 0, "tick 2 applies job 0");
        let mut bad: LockstepBridge<u8, u8> =
            LockstepBridge::spawn(1, 256 * 1024, |_, _| {}).unwrap();
        assert_eq!(
            bad.submit(3, |_| {}),
            Err(LockstepError::OutOfOrder {
                expected: 0,
                got: 3
            })
        );
        assert_eq!(bad.lag(), 1);
    }

    fn wait_until(what: &str, mut cond: impl FnMut() -> bool) {
        let start = Instant::now();
        while !cond() {
            assert!(
                start.elapsed() < Duration::from_secs(5),
                "timed out: {what}"
            );
            thread::sleep(Duration::from_millis(1));
        }
    }

    #[test]
    fn triple_reader_is_send_and_sync_only_for_sync_payloads() {
        fn assert_send<T: Send>() {}
        fn assert_sync<T: Sync>() {}
        assert_send::<TripleReader<std::cell::Cell<u32>>>();
        assert_sync::<TripleReader<u64>>();
        assert_send::<TripleWriter<std::cell::Cell<u32>>>();
        // `TripleReader<Cell<u32>>: !Sync` is checked by the compile_fail
        // doctest on `TripleReader`.
    }

    #[test]
    fn async_bridge_survives_a_panicking_solve() {
        let mut b: AsyncBridge<u64, u64> = AsyncBridge::spawn(256 * 1024, |job, _c, out| {
            assert!(*job != 13, "solver bug");
            *out = *job;
            true
        })
        .unwrap();
        assert!(b.is_worker_alive());
        *b.stage() = 1;
        b.submit(stamp(1), 0);
        wait_until("first result", || b.poll(stamp(1)).is_some());
        *b.stage() = 13;
        b.submit(stamp(1), 1);
        wait_until("panic recorded", || b.counters().panicked == 1);
        wait_until("worker marked dead", || !b.is_worker_alive());
        assert!(
            b.poll(stamp(1)).is_none(),
            "old results are not served by a dead worker"
        );
        assert_eq!(b.counters().completed, 1);
        b.shutdown();
    }

    #[test]
    fn city_gen_only_change_cancels() {
        let live = LiveState::default();
        let a = GraphStamp {
            topology_rev: 5,
            city_gen: 1,
            lineage: 1,
        };
        let v = live.announce(a);
        let token = CancelToken {
            live: &live,
            version: v,
        };
        assert!(!token.is_cancelled());
        assert_eq!(live.announce(a), v, "same stamp keeps the version");
        assert!(!token.is_cancelled());
        live.announce(GraphStamp { city_gen: 2, ..a });
        assert!(token.is_cancelled(), "city_gen alone moved");
    }

    #[test]
    fn same_stamp_resubmit_does_not_cancel_in_flight_solve() {
        let (tx, rx) = std::sync::mpsc::channel::<()>();
        let rx = std::sync::Mutex::new(rx);
        let mut b: AsyncBridge<u64, u64> = AsyncBridge::spawn(256 * 1024, move |job, c, out| {
            if *job == 1 {
                // Wait for the test to resubmit, then check we were not cancelled.
                let _ = rx.lock().unwrap().recv_timeout(Duration::from_secs(5));
            }
            *out = *job;
            !c.is_cancelled()
        })
        .unwrap();
        *b.stage() = 1;
        b.submit(stamp(1), 0);
        thread::sleep(Duration::from_millis(20));
        *b.stage() = 2;
        b.submit(stamp(1), 1);
        tx.send(()).unwrap();
        wait_until("both jobs", || b.counters().completed == 2);
        assert_eq!(b.counters().cancelled, 0);
    }

    #[test]
    fn poll_with_max_age_and_explicit_shutdown() {
        let mut b: AsyncBridge<u64, u64> = AsyncBridge::spawn(256 * 1024, |job, _c, out| {
            *out = *job;
            true
        })
        .unwrap();
        *b.stage() = 4;
        b.submit(stamp(1), 10);
        wait_until("result", || b.poll(stamp(1)).is_some());
        assert!(b.poll_with_max_age(stamp(1), 12, 2).is_some());
        assert!(b.poll_with_max_age(stamp(1), 13, 2).is_none(), "too old");
        assert!(b.poll_with_max_age(stamp(1), 5, 2).is_some(), "clock skew");
        b.signal_shutdown();
        wait_until("worker exits", || !b.is_worker_alive());
        assert!(b.poll(stamp(1)).is_none());
        b.shutdown();
        b.shutdown();
        assert!(!b.is_worker_alive());
    }

    #[test]
    fn lockstep_rejects_bad_lag() {
        let zero = LockstepBridge::<u8, u8>::spawn(0, 256 * 1024, |_, _| {});
        assert_eq!(zero.err(), Some(LockstepError::InvalidLag { k: 0 }));
        let huge = LockstepBridge::<u8, u8>::spawn(u64::MAX, 256 * 1024, |_, _| {});
        assert_eq!(huge.err(), Some(LockstepError::InvalidLag { k: u64::MAX }));
        let max = LockstepBridge::<u8, u8>::spawn(MAX_LOCKSTEP_LAG, 256 * 1024, |_, _| {});
        assert_eq!(max.map(|b| b.lag()).ok(), Some(MAX_LOCKSTEP_LAG));
    }

    #[test]
    fn lockstep_consume_without_submit_errors_instead_of_blocking() {
        let mut b: LockstepBridge<u64, u64> =
            LockstepBridge::spawn(1, 256 * 1024, |j: &u64, o: &mut u64| *o = j + 1).unwrap();
        assert_eq!(b.consume(0, |_, _| {}), Ok(false));
        // Job 0 was never submitted: tick 1 must not deadlock.
        assert_eq!(
            b.consume(1, |_, _| {}),
            Err(LockstepError::NotSubmitted { expected: 0 })
        );
        b.submit(0, |j| *j = 41).unwrap();
        let mut got = None;
        assert_eq!(b.consume(1, |e, r| got = Some((e, *r))), Ok(true));
        assert_eq!(got, Some((0, 42)));
    }

    #[test]
    fn lockstep_consume_timeout_on_stalled_worker() {
        let mut b: LockstepBridge<u64, u64> =
            LockstepBridge::spawn(1, 256 * 1024, |j: &u64, o: &mut u64| {
                thread::sleep(Duration::from_millis(200));
                *o = *j;
            })
            .unwrap();
        assert_eq!(b.consume(0, |_, _| {}), Ok(false));
        b.submit(0, |j| *j = 7).unwrap();
        assert_eq!(
            b.consume_timeout(1, Duration::from_millis(5), |_, _| {}),
            Err(LockstepError::Timeout)
        );
        let mut got = None;
        assert_eq!(
            b.consume_timeout(1, Duration::from_secs(5), |_, r| got = Some(*r)),
            Ok(true),
            "the same tick is consumed after the stall"
        );
        assert_eq!(got, Some(7));
    }

    #[test]
    fn lockstep_submit_never_blocks_on_a_stalled_worker() {
        let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
        let release_rx = std::sync::Mutex::new(release_rx);
        let mut b: LockstepBridge<u64, u64> =
            LockstepBridge::spawn(1, 256 * 1024, move |j: &u64, o: &mut u64| {
                // Stalls until the test releases it.
                let _ = release_rx
                    .lock()
                    .map(|rx| rx.recv_timeout(Duration::from_secs(30)));
                *o = *j;
            })
            .unwrap();
        assert_eq!(b.max_in_flight(), 3);
        assert_eq!(b.consume(0, |_, _| {}), Ok(false));
        b.submit(0, |j| *j = 0).unwrap();
        assert_eq!(
            b.consume_timeout(1, Duration::from_millis(5), |_, _| {}),
            Err(LockstepError::Timeout)
        );
        // The sim keeps submitting while the worker is stalled: it is
        // refused with Backpressure instead of blocking forever.
        let start = Instant::now();
        let mut tick = 1;
        let refused = loop {
            match b.submit(tick, |j| *j = tick) {
                Ok(()) => tick += 1,
                Err(e) => break e,
            }
            assert!(tick < 100, "submit must be refused");
        };
        assert!(start.elapsed() < Duration::from_secs(5), "never blocked");
        assert_eq!(refused, LockstepError::Backpressure { in_flight: 3 });
        assert_eq!(tick, 3, "K + 2 jobs in flight");
        let mut filled = false;
        assert_eq!(
            b.submit(tick, |_| filled = true),
            Err(LockstepError::Backpressure { in_flight: 3 })
        );
        assert!(!filled, "a refused job is not filled");
        // Release the worker: consuming frees room and the same tick is
        // accepted again.
        for _ in 0..8 {
            let _ = release_tx.send(());
        }
        let mut got = None;
        assert_eq!(
            b.consume_timeout(1, Duration::from_secs(5), |_, r| got = Some(*r)),
            Ok(true)
        );
        assert_eq!(got, Some(0));
        assert!(b.submit(tick, |j| *j = tick).is_ok());
    }
}
