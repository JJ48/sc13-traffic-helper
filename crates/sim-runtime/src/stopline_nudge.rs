//! v4.2b stop-line re-evaluation: the §30 "timer nudge" (no code patch).
//!
//! Vanilla already re-plans a car that is held at a stop line, but only
//! after 5 dt units (10 game minutes) stopped: the integrator's stuck block
//! (`0x733a65`) tests `agent + 0x180 <= 0`, re-arms the timer to 5.0, skips
//! cars in the junction box (`0x400`) or pulling out (`0x20000`), releases
//! queued waypoint reservations (slot 83) and calls `FullReplan(…, allowU =
//! 0)` at `0x733ad1`. It leaves the stop-line flags `0x80/0x100/0x200`, the
//! `+0x1ce` ticket, the lane bytes and the box counters alone, so the engine
//! tolerates a new `path[1]` at the line (§30.1).
//!
//! [`StopLineNudger::pass`] runs from the post-`DtUpdate` main-thread pass
//! ([`crate::session::EngineSession::on_tick_with`], cartraffic only, at the
//! pricing cadence) and only **accelerates that timer**: for a stopped lane
//! leader at or near its stop line whose committed next hop is worse than
//! the clean best by more than `H_i`, it writes `agent + 0x180 = 0.0`. On
//! the very next substep vanilla's own block does everything else, and its
//! `PickNext` (argmin `g`) picks the same best hop.
//!
//! **Per link direction** (`cartraffic + 0x110`, leaders at the front for
//! both directions, §28.5): the first [`MAX_FRONT_SCAN`] entries are
//! scanned and the first entry per lane (`floor(lat)`, at most four) is the
//! lane leader; followers are left to the link-entry check. Agents come from
//! the `cartraffic + 0x1d0` hash map ([`lookup_agent`], the same traversal
//! as `ab_day_bench.py` metrics v2). Gates, cheap first:
//!
//! 1. speed `+0x15c <= 1.0` (stopped);
//! 2. stuck timer `0 < +0x180 < 5.0` (running: the car was stopped at its
//!    last substep; `<= 0` means vanilla fires anyway);
//! 3. `+0x1d4` bit 1 clear (otherwise the timer is held);
//! 4. `+0x40 & (0x400 | 0x20000 | 0x400000 | 0x800 | 0x100000) == 0`;
//! 5. at the line: `+0x40 & 0x380 != 0`, or within
//!    [`HystConfig::stopline_pos_margin_m`] of the link's head end;
//! 6. `path[0] == link*2|dir`;
//! 7. §28.4 gates 4–5: `path[1] >= 0`, `ctrl ∉ {8, 9}`, queue head
//!    `!= path[1]`;
//! 8. per-agent cooldown ([`HystConfig::stopline_cooldown_units`]);
//! 9. `pool = veh->vt[0xf4](rec+0x30, 1)`, candidates `pool->vt[0x1c]`, and
//!    `g(path[1]) - min_{non-U-turn} g > H_i` (same [`threshold_for`]).
//!
//! **Safety.** One aligned `f32` store into agent memory on the main thread
//! between ticks; nothing to restore (vanilla re-arms the timer itself, and
//! a car that moves resets it). Kill switch tripped = the pass is skipped.
//! The cooldown table is a fixed, pre-allocated direct-mapped array: the
//! pass never allocates.

use core::sync::atomic::{AtomicU64, Ordering};

use crate::hyst_replan::{
    GateSkip, HystConfig, HystEngine, HystError, HystTarget, NoPinnedSteer, PinnedSteer,
    RouteCaller, committed_hop, rd_i16, rd_u32, rec92_of, route_costs, threshold_for,
};
use crate::memory::{EngineMemory, EngineMemoryExt};
use crate::mirror::{DirVehicleVec, EngineVec, LinkLoadRecord, VehicleOnLink};
use crate::profiles::HystLayout;

/// Cooldown table size (direct-mapped by agent address).
pub const COOLDOWN_SLOTS: usize = 2048;
/// Vehicle entries scanned from the front of a link direction.
pub const MAX_FRONT_SCAN: u32 = 8;
/// Lanes per direction (the engine clamps lanes to `0..=3`).
pub const MAX_LANES: u32 = 4;
/// "Stopped" speed bound (metres per dt unit; free flow is ~96 on streets).
pub const STOPPED_SPEED: f32 = 1.0;
/// Longest hash-map bucket chain followed.
pub const MAX_CHAIN: u32 = 64;
/// Largest plausible bucket count.
pub const MAX_BUCKETS: u32 = 1 << 20;
/// Largest plausible vehicle count per link direction.
pub const MAX_VEHICLES_PER_DIR: u32 = 4096;
/// Largest plausible link count.
pub const MAX_LINKS: u32 = 1 << 16;

/// Why a lane leader was not nudged (a gate held).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NudgeSkip {
    /// Gate 1: speed above [`STOPPED_SPEED`] (or NaN).
    Moving,
    /// Gate 2: timer not running (`<= 0`, `>= 5.0` or NaN).
    TimerIdle,
    /// Gate 3: `+0x1d4` bit 1 holds the timer.
    TimerHeld,
    /// Gate 4: in box / pull-out / lot drive / pull-in / near-stop flag.
    AgentFlags,
    /// Gate 5: no stop-line flag and not near the head end.
    NotAtLine,
    /// Gate 6: `path[0]` is not this link direction.
    NotOnLink,
    /// Gates 7 and 9: the §28.4 route gate that held.
    Route(GateSkip),
}

/// Engine data that failed validation (nothing was written).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NudgeError {
    /// A shared §28.4 read / validation failed.
    Hyst(HystError),
    /// Implausible agent-map bucket count.
    BadAgentMap(u32),
    /// A looked-up agent does not carry the `cVehicleAgent` vtable.
    ForeignAgent(u32),
    /// Malformed vehicle vector on this link.
    BadVehicleVec(u32),
    /// Malformed per-link record vector.
    BadLinkVec,
    /// The timer write failed at this address.
    WriteFailed(u32),
}

impl From<HystError> for NudgeError {
    fn from(e: HystError) -> Self {
        Self::Hyst(e)
    }
}

/// What the nudge decided for one lane leader.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum NudgeDecision {
    /// The transaction index is not in the agent map.
    NoAgent,
    /// A gate held.
    Skipped(NudgeSkip),
    /// Nudged less than the cooldown ago.
    CoolingDown,
    /// Re-checked; the committed hop is within `H_i` of the best.
    Kept {
        /// `path[1]`.
        committed: i32,
        /// Clean best candidate.
        best: i32,
        /// `g(committed) - g(best)`.
        delta_m: f32,
        /// `H_i`.
        threshold_m: f32,
    },
    /// `g(committed) - g(best) > H_i`: `agent + 0x180 = 0.0` written.
    Nudged {
        /// `path[1]`.
        committed: i32,
        /// Clean best candidate.
        best: i32,
        /// `g(committed) - g(best)` (may be `+inf`).
        delta_m: f32,
        /// `H_i`.
        threshold_m: f32,
    },
    /// Validation failed.
    Error(NudgeError),
}

/// One pass's tallies.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StopLinePassReport {
    /// Non-empty link directions scanned.
    pub link_dirs: u32,
    /// Lane leaders considered.
    pub leaders: u32,
    /// A gate held.
    pub gated: u32,
    /// Cooldown suppressed a re-check.
    pub cooldown_skips: u32,
    /// Re-checked and kept.
    pub kept: u32,
    /// Timers zeroed.
    pub nudges: u32,
    /// Transaction index not in the agent map.
    pub lookup_misses: u32,
    /// Validation failures.
    pub errors: u32,
}

impl StopLinePassReport {
    fn record(&mut self, d: &NudgeDecision) {
        self.leaders += 1;
        match d {
            NudgeDecision::NoAgent => self.lookup_misses += 1,
            NudgeDecision::Skipped(_) => self.gated += 1,
            NudgeDecision::CoolingDown => self.cooldown_skips += 1,
            NudgeDecision::Kept { .. } => self.kept += 1,
            NudgeDecision::Nudged { .. } => self.nudges += 1,
            NudgeDecision::Error(_) => self.errors += 1,
        }
    }
}

/// Lock-free cumulative counters.
#[derive(Debug, Default)]
pub struct StopLineStats {
    passes: AtomicU64,
    scans: AtomicU64,
    gated: AtomicU64,
    cooldown_skips: AtomicU64,
    kept: AtomicU64,
    nudges: AtomicU64,
    lookup_misses: AtomicU64,
    errors: AtomicU64,
}

/// Plain copy of [`StopLineStats`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StopLineStatsSnapshot {
    /// Passes run.
    pub passes: u64,
    /// Lane leaders considered (`stopline_scans`).
    pub scans: u64,
    /// A gate held.
    pub gated: u64,
    /// Cooldown suppressed a re-check.
    pub cooldown_skips: u64,
    /// Re-checked and kept.
    pub kept: u64,
    /// Timers zeroed.
    pub nudges: u64,
    /// Transaction index not in the agent map.
    pub lookup_misses: u64,
    /// Validation failures (per leader or per pass).
    pub errors: u64,
}

impl StopLineStats {
    /// Zeroed counters.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            passes: AtomicU64::new(0),
            scans: AtomicU64::new(0),
            gated: AtomicU64::new(0),
            cooldown_skips: AtomicU64::new(0),
            kept: AtomicU64::new(0),
            nudges: AtomicU64::new(0),
            lookup_misses: AtomicU64::new(0),
            errors: AtomicU64::new(0),
        }
    }

    fn add(&self, r: &StopLinePassReport) {
        let add = |c: &AtomicU64, v: u32| {
            if v != 0 {
                c.fetch_add(u64::from(v), Ordering::Relaxed);
            }
        };
        self.passes.fetch_add(1, Ordering::Relaxed);
        add(&self.scans, r.leaders);
        add(&self.gated, r.gated);
        add(&self.cooldown_skips, r.cooldown_skips);
        add(&self.kept, r.kept);
        add(&self.nudges, r.nudges);
        add(&self.lookup_misses, r.lookup_misses);
        add(&self.errors, r.errors);
    }

    /// Current values (each counter read independently).
    #[must_use]
    pub fn snapshot(&self) -> StopLineStatsSnapshot {
        let l = |c: &AtomicU64| c.load(Ordering::Relaxed);
        StopLineStatsSnapshot {
            passes: l(&self.passes),
            scans: l(&self.scans),
            gated: l(&self.gated),
            cooldown_skips: l(&self.cooldown_skips),
            kept: l(&self.kept),
            nudges: l(&self.nudges),
            lookup_misses: l(&self.lookup_misses),
            errors: l(&self.errors),
        }
    }
}

/// `Sc13StopLineStatus` output, version 1 (`#[repr(C, packed(4))]`, 96
/// bytes): the §30 nudge's settings and counters. A separate export, so
/// `RuntimeStatusV1` (108 B), `HystStatusV1` (88 B) and `LaneOptStatusV1`
/// never change.
#[repr(C, packed(4))]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct StopLineStatusV1 {
    /// `size_of::<StopLineStatusV1>()`.
    pub size: u32,
    /// 1.
    pub version: u32,
    /// 1 if the session config asks for the nudge.
    pub enabled: u32,
    /// 1 once the runtime verified the stuck block and handed the session
    /// a target (the pass actually runs).
    pub armed: u32,
    /// `H_i` lower bound (m).
    pub min_hyst_m: f32,
    /// `H_i` upper bound (m).
    pub max_hyst_m: f32,
    /// Cooldown (dt units).
    pub cooldown_units: f32,
    /// Near-the-line margin (m).
    pub pos_margin_m: f32,
    /// [`StopLineStatsSnapshot::passes`].
    pub passes: u64,
    /// [`StopLineStatsSnapshot::scans`].
    pub scans: u64,
    /// [`StopLineStatsSnapshot::gated`].
    pub gated: u64,
    /// [`StopLineStatsSnapshot::cooldown_skips`].
    pub cooldown_skips: u64,
    /// [`StopLineStatsSnapshot::kept`].
    pub kept: u64,
    /// [`StopLineStatsSnapshot::nudges`].
    pub nudges: u64,
    /// [`StopLineStatsSnapshot::lookup_misses`].
    pub lookup_misses: u64,
    /// [`StopLineStatsSnapshot::errors`].
    pub errors: u64,
}

const _: () = assert!(core::mem::size_of::<StopLineStatusV1>() == 96);

impl StopLineStatusV1 {
    /// Snapshot of a session's nudge state.
    #[must_use]
    pub fn capture(cfg: &HystConfig, armed: bool, s: &StopLineStatsSnapshot) -> Self {
        Self {
            size: core::mem::size_of::<Self>() as u32,
            version: 1,
            enabled: u32::from(cfg.enabled && cfg.enable_stopline_nudge),
            armed: u32::from(armed),
            min_hyst_m: cfg.min_hyst_m,
            max_hyst_m: cfg.max_hyst_m,
            cooldown_units: cfg.stopline_cooldown_units,
            pos_margin_m: cfg.stopline_pos_margin_m,
            passes: s.passes,
            scans: s.scans,
            gated: s.gated,
            cooldown_skips: s.cooldown_skips,
            kept: s.kept,
            nudges: s.nudges,
            lookup_misses: s.lookup_misses,
            errors: s.errors,
        }
    }
}

/// Looks up the `cVehicleAgent` of transaction `trans_idx` in the
/// `cartraffic + 0x1d0` EASTL hash map (Phase 1 §14 / §25, exactly
/// `ab_day_bench.py`'s `agentOf`): `node = buckets[key % count]` with
/// buckets `[veh + 0x1d4]` and count `[veh + 0x1d8]`; follow `node + 0x1dc`
/// until `[node] == key`; the agent is `node + 4` and must carry the
/// `cVehicleAgent` vtable. `Ok(None)` if the key is absent.
///
/// # Errors
/// [`NudgeError`] on unreadable memory, an implausible bucket count or a
/// foreign vtable.
pub fn lookup_agent<M: EngineMemory + ?Sized>(
    mem: &M,
    l: &HystLayout,
    veh: u32,
    trans_idx: u32,
) -> Result<Option<u32>, NudgeError> {
    let count = rd_u32(mem, veh.wrapping_add(l.agent_map_bucket_count_offset))?;
    if count == 0 || count >= MAX_BUCKETS {
        return Err(NudgeError::BadAgentMap(count));
    }
    let buckets = rd_u32(mem, veh.wrapping_add(l.agent_map_buckets_offset))?;
    let mut node = rd_u32(
        mem,
        buckets.wrapping_add((trans_idx % count).wrapping_mul(4)),
    )?;
    for _ in 0..MAX_CHAIN {
        if node == 0 {
            return Ok(None);
        }
        if rd_u32(mem, node)? == trans_idx {
            let agent = node.wrapping_add(l.agent_node_value_offset);
            let vt = rd_u32(mem, agent)?;
            if vt != l.agent_vtable {
                return Err(NudgeError::ForeignAgent(vt));
            }
            return Ok(Some(agent));
        }
        node = rd_u32(mem, node.wrapping_add(l.agent_node_next_offset))?;
    }
    Ok(None)
}

/// Lane index of a lateral lane coordinate (`lane + 0.5`), clamped.
fn lane_of(lat: f32) -> u32 {
    if lat.is_finite() && lat > 0.0 {
        (lat as u32).min(MAX_LANES - 1)
    } else {
        0
    }
}

#[derive(Clone, Copy, Debug)]
struct CooldownSlot {
    agent: u32,
    at: f64,
}

const EMPTY_SLOT: CooldownSlot = CooldownSlot { agent: 0, at: 0.0 };

/// The §30 nudge state: a pre-allocated cooldown table, a dt clock and the
/// counters. Lives in the main-thread session.
#[derive(Debug)]
pub struct StopLineNudger {
    slots: Box<[CooldownSlot]>,
    clock: f64,
    /// Counters.
    pub stats: StopLineStats,
}

impl Default for StopLineNudger {
    fn default() -> Self {
        Self::new()
    }
}

impl StopLineNudger {
    /// Allocates the cooldown table once ([`COOLDOWN_SLOTS`] slots).
    #[must_use]
    pub fn new() -> Self {
        Self {
            slots: vec![EMPTY_SLOT; COOLDOWN_SLOTS].into_boxed_slice(),
            clock: 0.0,
            stats: StopLineStats::new(),
        }
    }

    /// Forgets every cooldown (city change, re-arm). No allocation.
    pub fn reset(&mut self) {
        self.slots.fill(EMPTY_SLOT);
    }

    /// Advances the clock by `dt` units (ignored unless finite and > 0).
    pub fn advance_clock(&mut self, dt: f32) {
        if dt.is_finite() && dt > 0.0 {
            self.clock += f64::from(dt);
        }
    }

    /// Clock in dt units.
    #[must_use]
    pub fn clock(&self) -> f64 {
        self.clock
    }

    fn slot_of(agent: u32) -> usize {
        // Fibonacci hash of the 4-aligned address into 11 bits.
        ((agent >> 2).wrapping_mul(0x9E37_79B1) >> (32 - COOLDOWN_SLOTS.trailing_zeros())) as usize
    }

    /// `true` if `agent` was nudged less than `cooldown` units ago. A slot
    /// collision forgets the older agent (it may be re-checked early).
    #[must_use]
    pub fn cooling(&self, agent: u32, cooldown: f32) -> bool {
        self.slots
            .get(Self::slot_of(agent))
            .is_some_and(|s| s.agent == agent && self.clock - s.at < f64::from(cooldown))
    }

    fn mark(&mut self, agent: u32) {
        let at = self.clock;
        if let Some(s) = self.slots.get_mut(Self::slot_of(agent)) {
            *s = CooldownSlot { agent, at };
        }
    }

    /// Decides (and, on [`NudgeDecision::Nudged`], writes) for the vehicle
    /// `entry` found among the lane leaders of `(link, dir)` (`len_m` = the
    /// link's length, used for the near-the-line margin).
    #[allow(clippy::too_many_arguments)]
    pub fn consider<M: EngineMemory + ?Sized, E: HystEngine + ?Sized>(
        &mut self,
        cfg: &HystConfig,
        t: &HystTarget,
        mem: &mut M,
        eng: &mut E,
        veh: u32,
        link: u32,
        dir: u32,
        entry: &VehicleOnLink,
        len_m: f32,
    ) -> NudgeDecision {
        self.consider_with(
            cfg,
            t,
            mem,
            eng,
            veh,
            link,
            dir,
            entry,
            len_m,
            &mut NoPinnedSteer,
        )
    }

    /// [`Self::consider`] with a Phase 3c [`PinnedSteer`]: a pinned trip is
    /// judged on its live target field (never nudged toward vanilla pool
    /// `g`); an unusable field skips.
    #[allow(clippy::too_many_arguments)]
    pub fn consider_with<
        M: EngineMemory + ?Sized,
        E: HystEngine + ?Sized,
        S: PinnedSteer + ?Sized,
    >(
        &mut self,
        cfg: &HystConfig,
        t: &HystTarget,
        mem: &mut M,
        eng: &mut E,
        veh: u32,
        link: u32,
        dir: u32,
        entry: &VehicleOnLink,
        len_m: f32,
        steer: &mut S,
    ) -> NudgeDecision {
        match self.decide(cfg, t, mem, eng, veh, link, dir, entry, len_m, steer) {
            Ok(d) => d,
            Err(e) => NudgeDecision::Error(e),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn decide<M: EngineMemory + ?Sized, E: HystEngine + ?Sized, S: PinnedSteer + ?Sized>(
        &mut self,
        cfg: &HystConfig,
        t: &HystTarget,
        mem: &mut M,
        eng: &mut E,
        veh: u32,
        link: u32,
        dir: u32,
        entry: &VehicleOnLink,
        len_m: f32,
        steer: &mut S,
    ) -> Result<NudgeDecision, NudgeError> {
        use NudgeDecision::Skipped;
        let l = &t.layout;
        let Ok(trans_idx) = u32::try_from(entry.agent) else {
            return Ok(NudgeDecision::NoAgent);
        };
        let Some(agent) = lookup_agent(mem, l, veh, trans_idx)? else {
            return Ok(NudgeDecision::NoAgent);
        };
        let rd_f32 = |mem: &M, a: u32| mem.read_pod::<f32>(a).ok_or(HystError::Unreadable(a));
        // Gate 1: stopped (NaN fails).
        let speed = rd_f32(mem, agent.wrapping_add(l.agent_speed_offset))?;
        let stopped = speed <= STOPPED_SPEED; // NaN: false
        if !stopped {
            return Ok(Skipped(NudgeSkip::Moving));
        }
        // Gate 2: the stuck timer is running.
        let timer_at = agent.wrapping_add(l.agent_stuck_timer_offset);
        let timer = rd_f32(mem, timer_at)?;
        if !(timer > 0.0 && timer < l.stuck_timer_rearm()) {
            return Ok(Skipped(NudgeSkip::TimerIdle));
        }
        // Gate 3: not held.
        let hold_at = agent.wrapping_add(l.agent_timer_hold_offset);
        let hold = mem
            .read_pod::<u8>(hold_at)
            .ok_or(HystError::Unreadable(hold_at))?;
        if hold & l.agent_timer_hold_mask != 0 {
            return Ok(Skipped(NudgeSkip::TimerHeld));
        }
        // Gate 4: agent state flags.
        let flags = rd_u32(mem, agent.wrapping_add(l.agent_flags_offset))?;
        if flags & l.stopline_skip_mask != 0 {
            return Ok(Skipped(NudgeSkip::AgentFlags));
        }
        // Gate 5: at (flags) or near (head end within the margin) the line.
        if flags & l.stopline_line_flags == 0 {
            let pos = if entry.pos.is_finite() {
                entry.pos.clamp(0.0, 1.0)
            } else {
                0.0
            };
            // Dir 0 runs toward pos 1 (sorted descending), dir 1 toward 0.
            let head = if dir == 0 { 1.0 - pos } else { pos };
            let near =
                len_m.is_finite() && len_m > 0.0 && head * len_m <= cfg.stopline_pos_margin_m;
            if !near {
                return Ok(Skipped(NudgeSkip::NotAtLine));
            }
        }
        // Gate 6: the car is on this link direction.
        if dir > 1 || link > 0x3fff {
            return Ok(Skipped(NudgeSkip::NotOnLink));
        }
        let key = ((link << 1) | dir) as i32;
        if rd_i16(mem, agent.wrapping_add(l.path_entry(0)))? != key {
            return Ok(Skipped(NudgeSkip::NotOnLink));
        }
        // Gate 7: committed, non-destination, not the queue head.
        let committed = match committed_hop(mem, l, agent)? {
            Ok(k) => k,
            Err(skip) => return Ok(Skipped(NudgeSkip::Route(skip))),
        };
        // Gate 8: cooldown (before any engine call).
        if self.cooling(agent, cfg.stopline_cooldown_units) {
            return Ok(NudgeDecision::CoolingDown);
        }
        // Gate 9: candidates from the agent's pool, clean best vs committed.
        let rec = rec92_of(mem, l, veh, trans_idx)?;
        let pool_key = rd_u32(mem, rec.wrapping_add(l.rec92_pool_key_offset))?;
        let pool = eng.get_pool(veh, pool_key);
        if pool == 0 {
            return Ok(Skipped(NudgeSkip::Route(GateSkip::NoPool)));
        }
        let pvt = rd_u32(mem, pool)?;
        if pvt != l.pool_vtable {
            return Err(HystError::ForeignPool(pvt).into());
        }
        let mut keys = [-1i32; 4];
        let mut costs = [f32::INFINITY; 4];
        let n = eng.candidates(pool, link, dir, &mut keys, &mut costs);
        if n > 4 {
            return Err(HystError::BadCandidateCount(n).into());
        }
        if n < 2 {
            return Ok(Skipped(NudgeSkip::Route(GateSkip::FewCandidates)));
        }
        // Phase 3c: a pinned trip is judged on its live target field.
        // A pinned car already on its target link (`PinnedNoField`) is
        // judged on pool `g`: the deadlock breaker is never suppressed.
        let (best, g_best, g_committed) = match route_costs(
            &*mem,
            l,
            steer,
            RouteCaller::StopLine,
            veh,
            trans_idx,
            key,
            pool,
            &keys,
            n,
            committed,
        )? {
            Ok(x) => x,
            Err(skip) => return Ok(Skipped(NudgeSkip::Route(skip))),
        };
        let threshold_m = threshold_for(cfg, trans_idx, pool_key, agent);
        if best == committed {
            return Ok(NudgeDecision::Kept {
                committed,
                best,
                delta_m: 0.0,
                threshold_m,
            });
        }
        if g_committed.is_nan() {
            return Ok(Skipped(NudgeSkip::Route(GateSkip::CommittedUnpriced)));
        }
        let delta_m = g_committed - g_best;
        if delta_m.partial_cmp(&threshold_m) != Some(core::cmp::Ordering::Greater) {
            return Ok(NudgeDecision::Kept {
                committed,
                best,
                delta_m,
                threshold_m,
            });
        }
        // Accelerate vanilla's own stuck re-plan (next substep).
        if !mem.write_pod(timer_at, 0.0f32) {
            return Err(NudgeError::WriteFailed(timer_at));
        }
        self.mark(agent);
        Ok(NudgeDecision::Nudged {
            committed,
            best,
            delta_m,
            threshold_m,
        })
    }

    /// One pass over every link direction of the per-link record vector
    /// `loads` (`cartraffic + 0x110`, already validated by the session);
    /// `lengths[link]` = link length in metres. Allocation-free. Counts the
    /// pass into [`Self::stats`] and returns its tallies.
    #[allow(clippy::too_many_arguments)]
    pub fn pass<M: EngineMemory + ?Sized, E: HystEngine + ?Sized>(
        &mut self,
        cfg: &HystConfig,
        t: &HystTarget,
        mem: &mut M,
        eng: &mut E,
        veh: u32,
        loads: EngineVec,
        lengths: &[f32],
    ) -> StopLinePassReport {
        self.pass_with(cfg, t, mem, eng, veh, loads, lengths, &mut NoPinnedSteer)
    }

    /// [`Self::pass`] with a Phase 3c [`PinnedSteer`] (pinned trips judged
    /// on their target field, see [`Self::consider_with`]).
    #[allow(clippy::too_many_arguments)]
    pub fn pass_with<M: EngineMemory + ?Sized, E: HystEngine + ?Sized, S: PinnedSteer + ?Sized>(
        &mut self,
        cfg: &HystConfig,
        t: &HystTarget,
        mem: &mut M,
        eng: &mut E,
        veh: u32,
        loads: EngineVec,
        lengths: &[f32],
        steer: &mut S,
    ) -> StopLinePassReport {
        let mut r = StopLinePassReport::default();
        match loads.count::<LinkLoadRecord>("link loads", MAX_LINKS) {
            Ok(n) => {
                for link in 0..n {
                    let len_m = lengths.get(link as usize).copied().unwrap_or(0.0);
                    for dir in 0..2u32 {
                        if let Err(_e) = self.scan_dir(
                            cfg, t, mem, eng, veh, loads, link, dir, len_m, &mut r, steer,
                        ) {
                            r.errors += 1;
                        }
                    }
                }
            }
            Err(_) => r.errors += 1,
        }
        self.stats.add(&r);
        r
    }

    #[allow(clippy::too_many_arguments)]
    fn scan_dir<M: EngineMemory + ?Sized, E: HystEngine + ?Sized, S: PinnedSteer + ?Sized>(
        &mut self,
        cfg: &HystConfig,
        t: &HystTarget,
        mem: &mut M,
        eng: &mut E,
        veh: u32,
        loads: EngineVec,
        link: u32,
        dir: u32,
        len_m: f32,
        r: &mut StopLinePassReport,
        steer: &mut S,
    ) -> Result<(), NudgeError> {
        let rec = loads
            .first
            .wrapping_add(link.wrapping_mul(size_of::<LinkLoadRecord>() as u32));
        let at = rec
            .wrapping_add(core::mem::offset_of!(LinkLoadRecord, dirs) as u32)
            .wrapping_add(dir * size_of::<DirVehicleVec>() as u32);
        let dv = mem
            .read_pod::<DirVehicleVec>(at)
            .ok_or(HystError::Unreadable(at))?;
        let count = dv
            .vec
            .count::<VehicleOnLink>("vehicles on link", MAX_VEHICLES_PER_DIR)
            .map_err(|_| NudgeError::BadVehicleVec(link))?;
        if count == 0 {
            return Ok(());
        }
        r.link_dirs += 1;
        let all = (1u32 << MAX_LANES) - 1;
        let mut seen = 0u32;
        for i in 0..count.min(MAX_FRONT_SCAN) {
            let ea = dv
                .vec
                .first
                .wrapping_add(i * size_of::<VehicleOnLink>() as u32);
            let e = mem
                .read_pod::<VehicleOnLink>(ea)
                .ok_or(HystError::Unreadable(ea))?;
            let bit = 1u32 << lane_of(e.speed);
            if seen & bit != 0 {
                continue; // a follower in an already-led lane
            }
            seen |= bit;
            let d = self.consider_with(cfg, t, mem, eng, veh, link, dir, &e, len_m, steer);
            r.record(&d);
            if seen == all {
                break;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testkit::stopline::{
        AGENTS, FakePoolEngine, LEN, LINK, StopWorld, VEH, agent_addr, key, target,
    };

    fn cfg() -> HystConfig {
        HystConfig {
            min_hyst_m: 250.0,
            max_hyst_m: 250.0,
            ..HystConfig::v4_2b()
        }
    }

    fn consider_leader(
        n: &mut StopLineNudger,
        w: &mut StopWorld,
        e: &mut FakePoolEngine,
    ) -> NudgeDecision {
        let entry = w.entry(LINK, 0, 0);
        n.consider(&cfg(), &target(), w.mem(), e, VEH, LINK, 0, &entry, LEN)
    }

    fn pass_once(
        n: &mut StopLineNudger,
        w: &mut StopWorld,
        e: &mut FakePoolEngine,
    ) -> StopLinePassReport {
        let (loads, lengths) = (w.loads(), w.lengths());
        n.pass(&cfg(), &target(), w.mem(), e, VEH, loads, &lengths)
    }

    #[test]
    fn hash_map_lookup_follows_ab_day_bench_traversal() {
        let mut w = StopWorld::new();
        let l = target().layout;
        // Leader of (LINK, 0): trans 0; trans 0 and 64 share bucket 0 of 64.
        assert_eq!(
            lookup_agent(&w.city.mem, &l, VEH, 0),
            Ok(Some(agent_addr(0)))
        );
        let a64 = w.add_agent(64);
        assert_eq!(lookup_agent(&w.city.mem, &l, VEH, 64), Ok(Some(a64)));
        assert_eq!(
            lookup_agent(&w.city.mem, &l, VEH, 0),
            Ok(Some(agent_addr(0)))
        );
        assert_eq!(lookup_agent(&w.city.mem, &l, VEH, 128), Ok(None));
        assert_eq!(lookup_agent(&w.city.mem, &l, VEH, 9999), Ok(None));
        // Foreign vtable / bad count / unreadable bucket array fail closed.
        w.city.mem.poke(agent_addr(0), 0x00d2_6b84u32);
        assert_eq!(
            lookup_agent(&w.city.mem, &l, VEH, 0),
            Err(NudgeError::ForeignAgent(0x00d2_6b84))
        );
        w.city.mem.poke(VEH + 0x1d8, 0u32);
        assert_eq!(
            lookup_agent(&w.city.mem, &l, VEH, 0),
            Err(NudgeError::BadAgentMap(0))
        );
        w.city.mem.poke(VEH + 0x1d8, 64u32);
        w.city.mem.poke(VEH + 0x1d4, 0x0bad_0000u32);
        assert!(matches!(
            lookup_agent(&w.city.mem, &l, VEH, 0),
            Err(NudgeError::Hyst(HystError::Unreadable(_)))
        ));
        // A cyclic chain stops after MAX_CHAIN hops.
        let mut w = StopWorld::new();
        let node = agent_addr(0) - 4;
        w.city.mem.poke(node, 7u32); // key mismatch for 0
        w.city.mem.poke(node + 0x1dc, node);
        assert_eq!(lookup_agent(&w.city.mem, &l, VEH, 0), Ok(None));
    }

    #[test]
    fn nudges_when_committed_is_worse_than_best_by_more_than_h() {
        let mut w = StopWorld::new();
        let mut e = FakePoolEngine::new();
        let mut n = StopLineNudger::new();
        // g(committed 20,0) 1000, g(best 30,1) 400: delta 600 > 250.
        assert_eq!(
            consider_leader(&mut n, &mut w, &mut e),
            NudgeDecision::Nudged {
                committed: key(20, 0),
                best: key(30, 1),
                delta_m: 600.0,
                threshold_m: 250.0,
            }
        );
        assert_eq!(w.timer(0), 0.0, "agent + 0x180 = 0.0");
        assert_eq!(
            w.path(0, 1),
            key(20, 0),
            "path untouched (vanilla re-plans)"
        );
        assert_eq!(e.queries, 1);
    }

    /// Fix 2: a stopped lane leader whose trip is pinned but already on
    /// its target link (`PinnedNoField`) still gets the stop-line deadlock
    /// breaker on pool `g` (never `GateSkip::OdPinned`).
    #[test]
    fn stopped_pinned_vehicle_at_target_still_gets_stopline_nudge() {
        struct OnTargetLink(u32);
        impl PinnedSteer for OnTargetLink {
            fn pinned_costs(
                &mut self,
                _veh: u32,
                _trans_idx: u32,
                _cur: i32,
                _keys: &[i32; 4],
                _n: u32,
                _committed: i32,
                _costs: &mut [f32; 4],
            ) -> crate::hyst_replan::PinnedCosts {
                self.0 += 1;
                crate::hyst_replan::PinnedCosts::PinnedNoField
            }
        }
        let mut w = StopWorld::new();
        let mut e = FakePoolEngine::new();
        let mut n = StopLineNudger::new();
        let mut steer = OnTargetLink(0);
        let entry = w.entry(LINK, 0, 0);
        assert_eq!(
            n.consider_with(
                &cfg(),
                &target(),
                w.mem(),
                &mut e,
                VEH,
                LINK,
                0,
                &entry,
                LEN,
                &mut steer
            ),
            NudgeDecision::Nudged {
                committed: key(20, 0),
                best: key(30, 1),
                delta_m: 600.0,
                threshold_m: 250.0,
            }
        );
        assert_eq!(steer.0, 1, "the pin was consulted");
        assert_eq!(w.timer(0), 0.0, "agent + 0x180 = 0.0");
    }

    #[test]
    fn keeps_within_h_and_when_committed_is_best() {
        let mut w = StopWorld::new();
        let mut e = FakePoolEngine::new();
        let mut n = StopLineNudger::new();
        w.set_g(key(30, 1), 750.0); // delta exactly 250: not > H
        assert!(matches!(
            consider_leader(&mut n, &mut w, &mut e),
            NudgeDecision::Kept { delta_m, .. } if delta_m == 250.0
        ));
        w.set_g(key(30, 1), 1200.0);
        assert!(matches!(
            consider_leader(&mut n, &mut w, &mut e),
            NudgeDecision::Kept { best, delta_m, .. } if best == key(20, 0) && delta_m == 0.0
        ));
        // The U-turn candidate is never "best".
        w.set_g(key(LINK, 1), -9000.0);
        assert!(matches!(
            consider_leader(&mut n, &mut w, &mut e),
            NudgeDecision::Kept { .. }
        ));
        assert_eq!(w.timer(0), 2.5, "timer untouched");
    }

    #[test]
    fn every_gate_skips_without_writing() {
        type Setup = fn(&mut StopWorld, &mut FakePoolEngine);
        let a = agent_addr(0);
        let cases: [(&str, Setup, NudgeDecision); 17] = [
            (
                "moving",
                |w, _| w.city.mem.poke(agent_addr(0) + 0x15c, 1.5f32),
                NudgeDecision::Skipped(NudgeSkip::Moving),
            ),
            (
                "speed NaN",
                |w, _| w.city.mem.poke(agent_addr(0) + 0x15c, f32::NAN),
                NudgeDecision::Skipped(NudgeSkip::Moving),
            ),
            (
                "timer already zero",
                |w, _| w.city.mem.poke(agent_addr(0) + 0x180, 0.0f32),
                NudgeDecision::Skipped(NudgeSkip::TimerIdle),
            ),
            (
                "timer just re-armed (moved last substep)",
                |w, _| w.city.mem.poke(agent_addr(0) + 0x180, 5.0f32),
                NudgeDecision::Skipped(NudgeSkip::TimerIdle),
            ),
            (
                "timer held (+0x1d4 bit 1)",
                |w, _| w.city.mem.poke(agent_addr(0) + 0x1d4, 0x03u8),
                NudgeDecision::Skipped(NudgeSkip::TimerHeld),
            ),
            (
                "in box 0x400",
                |w, _| w.city.mem.poke(agent_addr(0) + 0x40, 0x480u32),
                NudgeDecision::Skipped(NudgeSkip::AgentFlags),
            ),
            (
                "pull-out 0x20000",
                |w, _| w.city.mem.poke(agent_addr(0) + 0x40, 0x2_0000u32),
                NudgeDecision::Skipped(NudgeSkip::AgentFlags),
            ),
            (
                "lot drive 0x400000",
                |w, _| w.city.mem.poke(agent_addr(0) + 0x40, 0x40_0000u32),
                NudgeDecision::Skipped(NudgeSkip::AgentFlags),
            ),
            (
                "pull-in 0x800",
                |w, _| w.city.mem.poke(agent_addr(0) + 0x40, 0x800u32),
                NudgeDecision::Skipped(NudgeSkip::AgentFlags),
            ),
            (
                "within 10 m 0x100000",
                |w, _| w.city.mem.poke(agent_addr(0) + 0x40, 0x10_0000u32),
                NudgeDecision::Skipped(NudgeSkip::AgentFlags),
            ),
            (
                "far from the line, no line flag",
                |w, _| {
                    w.city.mem.poke(agent_addr(0) + 0x40, 0u32);
                    w.set_pos(LINK, 0, 0, 0.5);
                },
                NudgeDecision::Skipped(NudgeSkip::NotAtLine),
            ),
            (
                "path[0] elsewhere",
                |w, _| w.set_path(0, 0, key(LINK, 1), 3),
                NudgeDecision::Skipped(NudgeSkip::NotOnLink),
            ),
            (
                "no committed hop",
                |w, _| w.set_path(0, 1, -1, 3),
                NudgeDecision::Skipped(NudgeSkip::Route(GateSkip::NoCommittedHop)),
            ),
            (
                "destination ctrl 8",
                |w, _| w.set_path(0, 1, key(20, 0), 8),
                NudgeDecision::Skipped(NudgeSkip::Route(GateSkip::Destination)),
            ),
            (
                "destination ctrl 9",
                |w, _| w.set_path(0, 1, key(20, 0), 9),
                NudgeDecision::Skipped(NudgeSkip::Route(GateSkip::Destination)),
            ),
            (
                "no pool",
                |_, e| e.pool = 0,
                NudgeDecision::Skipped(NudgeSkip::Route(GateSkip::NoPool)),
            ),
            (
                "single candidate",
                |_, e| e.n = 1,
                NudgeDecision::Skipped(NudgeSkip::Route(GateSkip::FewCandidates)),
            ),
        ];
        for (name, setup, want) in cases {
            let mut w = StopWorld::new();
            let mut e = FakePoolEngine::new();
            let mut n = StopLineNudger::new();
            setup(&mut w, &mut e);
            let before = w.city.mem.read_pod::<f32>(a + 0x180);
            assert_eq!(consider_leader(&mut n, &mut w, &mut e), want, "{name}");
            assert_eq!(
                w.city.mem.read_pod::<f32>(a + 0x180),
                before,
                "{name}: no write"
            );
            if !matches!(
                want,
                NudgeDecision::Skipped(NudgeSkip::Route(
                    GateSkip::NoPool | GateSkip::FewCandidates
                ))
            ) {
                assert_eq!(e.queries, 0, "{name}: no engine call");
            }
        }
        // About to arrive: the queue head is the committed hop.
        let mut w = StopWorld::new();
        let mut e = FakePoolEngine::new();
        w.set_queue_head(0, key(20, 0));
        assert_eq!(
            consider_leader(&mut StopLineNudger::new(), &mut w, &mut e),
            NudgeDecision::Skipped(NudgeSkip::Route(GateSkip::AboutToArrive))
        );
        // A stop-line flag counts as "at the line" anywhere on the link;
        // the head-end margin covers a leader without one (dir 0 → pos 1).
        let mut w = StopWorld::new();
        let mut e = FakePoolEngine::new();
        w.set_pos(LINK, 0, 0, 0.1);
        w.city.mem.poke(a + 0x40, 0x100u32);
        assert!(matches!(
            consider_leader(&mut StopLineNudger::new(), &mut w, &mut e),
            NudgeDecision::Nudged { .. }
        ));
        let mut w = StopWorld::new();
        let mut e = FakePoolEngine::new();
        w.city.mem.poke(a + 0x40, 0u32);
        w.set_pos(LINK, 0, 0, 1.0 - 25.0 / LEN);
        assert!(matches!(
            consider_leader(&mut StopLineNudger::new(), &mut w, &mut e),
            NudgeDecision::Nudged { .. }
        ));
    }

    #[test]
    fn malformed_engine_data_fails_closed() {
        let mut w = StopWorld::new();
        let mut e = FakePoolEngine::new();
        w.city.mem.poke(e.pool, 0x00d2_6b84u32);
        assert_eq!(
            consider_leader(&mut StopLineNudger::new(), &mut w, &mut e),
            NudgeDecision::Error(NudgeError::Hyst(HystError::ForeignPool(0x00d2_6b84)))
        );
        let mut w = StopWorld::new();
        let mut e = FakePoolEngine::new();
        e.n = 5;
        assert_eq!(
            consider_leader(&mut StopLineNudger::new(), &mut w, &mut e),
            NudgeDecision::Error(NudgeError::Hyst(HystError::BadCandidateCount(5)))
        );
        // Read-only timer: the write fails, reported, nothing marked.
        let mut w = StopWorld::with_readonly_leader();
        let mut e = FakePoolEngine::new();
        let mut n = StopLineNudger::new();
        assert_eq!(
            consider_leader(&mut n, &mut w, &mut e),
            NudgeDecision::Error(NudgeError::WriteFailed(agent_addr(0) + 0x180))
        );
        assert!(!n.cooling(agent_addr(0), 2.0));
        assert_eq!(w.timer(0), 2.5);
    }

    #[test]
    fn cooldown_suppresses_renudges_until_elapsed() {
        let mut w = StopWorld::new();
        let mut e = FakePoolEngine::new();
        let mut n = StopLineNudger::new();
        assert!(matches!(
            consider_leader(&mut n, &mut w, &mut e),
            NudgeDecision::Nudged { .. }
        ));
        // Vanilla re-armed and the car is still stopped (same bad hop).
        w.city.mem.poke(agent_addr(0) + 0x180, 4.0f32);
        n.advance_clock(1.5);
        assert_eq!(
            consider_leader(&mut n, &mut w, &mut e),
            NudgeDecision::CoolingDown
        );
        assert_eq!(e.queries, 1, "cooling agents never query the pool");
        assert_eq!(w.timer(0), 4.0);
        n.advance_clock(0.5);
        assert!(matches!(
            consider_leader(&mut n, &mut w, &mut e),
            NudgeDecision::Nudged { .. }
        ));
        // reset() forgets cooldowns; non-finite dt does not move the clock.
        w.city.mem.poke(agent_addr(0) + 0x180, 4.0f32);
        n.advance_clock(f32::NAN);
        n.advance_clock(-1.0);
        assert!(n.cooling(agent_addr(0), 2.0));
        n.reset();
        assert!(!n.cooling(agent_addr(0), 2.0));
        // Zero cooldown never cools.
        assert!(!n.cooling(agent_addr(0), 0.0));
    }

    #[test]
    fn pass_scans_only_lane_leaders_and_tallies() {
        let mut w = StopWorld::new();
        let mut e = FakePoolEngine::new();
        let mut n = StopLineNudger::new();
        let r = pass_once(&mut n, &mut w, &mut e);
        // (LINK, 0): leaders trans 0 (lane 0) and 1 (lane 1); trans 2 is a
        // lane-0 follower. Only trans 0 meets every gate; trans 1 moves.
        assert_eq!(
            r,
            StopLinePassReport {
                link_dirs: 1,
                leaders: 2,
                gated: 1,
                nudges: 1,
                ..StopLinePassReport::default()
            }
        );
        assert_eq!(w.timer(0), 0.0);
        assert_eq!(w.timer(2), 2.5, "followers are left alone");
        // Second pass right away: cooldown.
        w.city.mem.poke(agent_addr(0) + 0x180, 4.9f32);
        let r = pass_once(&mut n, &mut w, &mut e);
        assert_eq!((r.cooldown_skips, r.nudges), (1, 0));
        // An unknown transaction index counts as a miss.
        w.set_trans(LINK, 0, 1, 77);
        let r = pass_once(&mut n, &mut w, &mut e);
        assert_eq!(r.lookup_misses, 1);
        let s = n.stats.snapshot();
        assert_eq!(
            (
                s.passes,
                s.scans,
                s.nudges,
                s.cooldown_skips,
                s.gated,
                s.lookup_misses
            ),
            (3, 6, 1, 2, 2, 1)
        );
        // A corrupt vehicle vector is one error; the pass continues.
        w.corrupt_dir(LINK, 1);
        let r = pass_once(&mut n, &mut w, &mut e);
        assert_eq!(r.errors, 1);
        assert_eq!(r.link_dirs, 1);
        // A corrupt record vector is one error, nothing scanned.
        let bad = EngineVec {
            first: 4,
            last: 2,
            end: 8,
        };
        let lengths = w.lengths();
        let r = n.pass(&cfg(), &target(), w.mem(), &mut e, VEH, bad, &lengths);
        assert_eq!((r.errors, r.leaders), (1, 0));
        assert_eq!(AGENTS, 3);
    }

    #[test]
    fn status_v1_layout_and_capture() {
        assert_eq!(core::mem::offset_of!(StopLineStatusV1, passes), 32);
        assert_eq!(core::mem::offset_of!(StopLineStatusV1, errors), 88);
        let s = StopLineStatsSnapshot {
            passes: 3,
            nudges: 2,
            ..StopLineStatsSnapshot::default()
        };
        let st = StopLineStatusV1::capture(&HystConfig::v4_2b(), true, &s);
        assert_eq!(
            ({ st.size }, { st.version }, { st.enabled }, { st.armed }),
            (96, 1, 1, 1)
        );
        assert_eq!(({ st.min_hyst_m }, { st.max_hyst_m }), (100.0, 300.0));
        assert_eq!(({ st.cooldown_units }, { st.pos_margin_m }), (2.0, 30.0));
        assert_eq!(({ st.passes }, { st.nudges }), (3, 2));
        let off = StopLineStatusV1::capture(&HystConfig::v4_2a(), false, &s);
        assert_eq!(({ off.enabled }, { off.armed }), (0, 0));
    }

    #[test]
    fn lanes_and_slots() {
        assert_eq!(
            [lane_of(0.5), lane_of(1.5), lane_of(2.99), lane_of(7.5)],
            [0, 1, 2, 3]
        );
        assert_eq!([lane_of(-1.0), lane_of(f32::NAN)], [0, 0]);
        let mut hit = [false; COOLDOWN_SLOTS];
        for i in 0..4096u32 {
            let s = StopLineNudger::slot_of(0x2000_0000 + i * 0x1e0);
            assert!(s < COOLDOWN_SLOTS);
            hit[s] = true;
        }
        assert!(hit.iter().filter(|h| **h).count() > COOLDOWN_SLOTS * 3 / 4);
    }
}
