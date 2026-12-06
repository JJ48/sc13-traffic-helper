//! v4.2b `lane_opt` (§27.3 / §28.5): the 35 m lane-change veto and a
//! cached, room-based entry lane. Strictly opt-in: with the default
//! [`LaneOptConfig`] nothing is patched and v4 / v4.1 / v4.2a are bit-for-bit
//! unchanged.
//!
//! **Part A — veto operand** (`0x731e7c`). The lane-change veto `0x731dc0`
//! searches 200 m upstream on the target lane for a rear follower
//! (`movss xmm0, [0xD22DD0]` at `0x731e78`, copied to a stack slot that
//! `0x72e6d0` decrements). Re-pointing the aligned 4-byte operand at the
//! existing read-only `35.0f` at `0xD213C8` shortens that search to 35 m for
//! the five callers of `0x731dc0` only; `.rdata` is never written. The
//! runtime installs it with [`crate::hooks::HookRegistry::install_code_operand`]
//! and toggles it back to `0xD22DD0` while the kill switch is tripped.
//!
//! **Part B — entry lane** (`0x720a60`, `int __thiscall(veh; agent*,
//! recIdx, idx)`, `ret 0xc`). A detour ([`live::entry_lane_detour`]) always
//! runs vanilla first (through the trampoline), then:
//!
//! 1. kill switch / disarmed / `idx != 0` / bit 17 (lot pull-out) →
//!    vanilla;
//! 2. key `(agent, path[0], path[1], lane +0x1d2)` → [`LaneCache`] hit →
//!    the frozen lane, O(1), no engine scan;
//! 3. miss → vanilla, **unless** at a freeze point: return address
//!    `0x733c37` / `0x7347b7` / `0x722e6f`, or `agent + 0x40` bit 8 / 9.
//!    The box-car readers (`0x72bb14`, `0x72bf34`, `0x72c4db`,
//!    `0x72c5e5`) never decide;
//! 4. freeze point → [`decide_entry_lane`]: allowed set ([`allowed_lanes`],
//!    vanilla ±1 per turn type), room per lane ([`lane_rooms`]: one backward
//!    pass over the exit link-direction's vehicle vector, newest car first),
//!    minus cars already committed to that exit lane (live entries of this
//!    table: every box car passed the `0x722e6f` freeze at box entry), pick
//!    the roomiest lane if it beats vanilla by at least
//!    [`LaneOptConfig::min_room_gain_m`], and store it;
//! 5. the commit query from `EnterLink` (`0x72e575`) returns the frozen lane
//!    and evicts the agent (the `ShiftRefill` wrapper evicts too).
//!
//! From the first freeze until the commit every caller (curve set-up, curve
//! end, commit, other cars' readers, the car's own exitClear) sees the same
//! lane, which is the §28.5 consistency rule.
//!
//! **Arc length.** §28.5 names `0x6c6810(param, link, fromEnd)` for `s()`.
//! Its ABI is not pinned, so the room scan uses `s(p) = p · length` (graph
//! `+0x90`): exact on straight links and order-preserving on curves, and the
//! decision only compares lanes of the same link.
//!
//! Hot path: no allocation, no lock; the table is a fixed 4096-slot
//! (512 × 8-way, one cache line per bucket) array of `AtomicU64`, so the
//! process-wide instance is a `static` (zero heap). Statistics are
//! `AtomicU64` counters ([`LaneOptStats`]).

use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::OnceLock;

use crate::memory::{EngineMemory, EngineMemoryExt};
use crate::profiles::LaneOptLayout;

/// Default [`LaneOptConfig::min_room_gain_m`]: one car plus the 3 m gap.
pub const DEFAULT_MIN_ROOM_GAIN_M: f32 = 8.0;

/// `lane_opt` settings.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LaneOptConfig {
    /// Part A: patch the lane-change follower range 200 m → 35 m.
    pub enable_veto_35m: bool,
    /// Part B: cached room-based entry lane (`0x720a60` detour).
    pub enable_entry_lane: bool,
    /// A non-vanilla lane is chosen only if its room beats vanilla's by at
    /// least this many metres.
    pub min_room_gain_m: f32,
}

impl Default for LaneOptConfig {
    fn default() -> Self {
        Self {
            enable_veto_35m: false,
            enable_entry_lane: false,
            min_room_gain_m: DEFAULT_MIN_ROOM_GAIN_M,
        }
    }
}

impl LaneOptConfig {
    /// v4.2b: both parts on.
    #[must_use]
    pub const fn v4_2b() -> Self {
        Self {
            enable_veto_35m: true,
            enable_entry_lane: true,
            min_room_gain_m: DEFAULT_MIN_ROOM_GAIN_M,
        }
    }

    /// `true` if any part is enabled.
    #[must_use]
    pub const fn any(&self) -> bool {
        self.enable_veto_35m || self.enable_entry_lane
    }

    /// `true` if the gain threshold is finite and non-negative.
    #[must_use]
    pub fn is_valid(&self) -> bool {
        self.min_room_gain_m.is_finite() && self.min_room_gain_m >= 0.0
    }
}

// ---------------------------------------------------------------------------
// Cache.

/// Cache key: `(agent, path[0], path[1], current lane)`. Packs with the
/// frozen lane into one `u64` (agent `>> 2`: 30 bits, keys: 15 bits each,
/// lanes: 2 bits each), so a slot is read and written atomically.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct LaneKey {
    /// `cVehicleAgent*` (4-aligned, non-zero).
    pub agent: u32,
    /// `path[0]` key (`link*2|dir`, `0..=0x7fff`).
    pub path0: u16,
    /// `path[1]` key (the exit).
    pub path1: u16,
    /// `agent + 0x1d2` (`0..=3`).
    pub cur_lane: u8,
}

const LANE_BITS: u64 = 3;

impl LaneKey {
    /// Validated key; `None` if any field does not fit (then the call is
    /// never cached: vanilla).
    #[must_use]
    pub fn new(agent: u32, path0: i32, path1: i32, cur_lane: i32) -> Option<Self> {
        let k = |v: i32| u16::try_from(v).ok().filter(|v| *v <= 0x7fff);
        let cur = u8::try_from(cur_lane).ok().filter(|c| *c <= 3)?;
        (agent != 0 && agent.is_multiple_of(4)).then_some(())?;
        Some(Self {
            agent,
            path0: k(path0)?,
            path1: k(path1)?,
            cur_lane: cur,
        })
    }

    /// Packed key bits (frozen-lane bits zero).
    #[must_use]
    pub const fn bits(self) -> u64 {
        ((self.agent as u64 >> 2) << 34)
            | ((self.path0 as u64) << 19)
            | ((self.path1 as u64) << 4)
            | ((self.cur_lane as u64) << 2)
    }

    const fn from_bits(v: u64) -> Self {
        Self {
            agent: ((v >> 34) as u32) << 2,
            path0: ((v >> 19) & 0x7fff) as u16,
            path1: ((v >> 4) & 0x7fff) as u16,
            cur_lane: ((v >> 2) & 3) as u8,
        }
    }

    const fn agent_bits(v: u64) -> u64 {
        v >> 34
    }
}

/// Total cache slots.
pub const CACHE_SLOTS: usize = 4096;
/// Slots per bucket (one 64-byte cache line).
pub const CACHE_WAYS: usize = 8;
const BUCKETS: usize = CACHE_SLOTS / CACHE_WAYS;
const BUCKET_BITS: u32 = BUCKETS.trailing_zeros();
const _: () = assert!(BUCKETS.is_power_of_two() && BUCKET_BITS > 0);

#[derive(Debug)]
#[repr(align(64))]
struct Bucket([AtomicU64; CACHE_WAYS]);

/// What [`LaneCache::insert`] did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InsertOutcome {
    /// Took an empty slot.
    Inserted,
    /// Replaced this agent's previous entry (one live entry per agent).
    Replaced(LaneKey),
    /// The bucket was full: evicted another agent's entry.
    Evicted(LaneKey),
}

/// Fixed-size, lock-free, 8-way set-associative `(agent, path0, path1, lane)
/// → frozen lane` table. Buckets are chosen by agent only, so an agent's
/// entry is always in one cache line and [`Self::evict_agent`] is O(8). An
/// agent keeps at most one entry (its current key). Never allocates.
#[derive(Debug)]
pub struct LaneCache {
    buckets: [Bucket; BUCKETS],
}

impl Default for LaneCache {
    fn default() -> Self {
        Self::new()
    }
}

impl LaneCache {
    /// Empty table (`const`: the live instance is a `static`).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            buckets: [const { Bucket([const { AtomicU64::new(0) }; CACHE_WAYS]) }; BUCKETS],
        }
    }

    fn bucket(&self, agent: u32) -> &Bucket {
        let h = (agent >> 2).wrapping_mul(0x9E37_79B1) >> (32 - BUCKET_BITS);
        // `h < BUCKETS` by construction; `get` keeps the hot path panic-free.
        self.buckets.get(h as usize).unwrap_or(&self.buckets[0])
    }

    /// Frozen lane for `key`, if stored.
    #[inline]
    #[must_use]
    pub fn lookup(&self, key: LaneKey) -> Option<u8> {
        let want = key.bits();
        self.bucket(key.agent).0.iter().find_map(|s| {
            let v = s.load(Ordering::Acquire);
            (v != 0 && v & !LANE_BITS == want).then_some((v & LANE_BITS) as u8)
        })
    }

    /// Stores `key → lane` (`lane & 3`). Deterministic slot choice: this
    /// agent's existing slot, else the first empty one, else a victim chosen
    /// from the key bits.
    pub fn insert(&self, key: LaneKey, lane: u8) -> InsertOutcome {
        let new = key.bits() | (u64::from(lane) & LANE_BITS);
        let b = &self.bucket(key.agent).0;
        let me = LaneKey::agent_bits(new);
        for s in b {
            let v = s.load(Ordering::Acquire);
            if v != 0
                && LaneKey::agent_bits(v) == me
                && s.compare_exchange(v, new, Ordering::AcqRel, Ordering::Acquire)
                    .is_ok()
            {
                return InsertOutcome::Replaced(LaneKey::from_bits(v));
            }
        }
        for s in b {
            if s.compare_exchange(0, new, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                return InsertOutcome::Inserted;
            }
        }
        let victim = ((new >> 4).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 61) as usize;
        let slot = b.get(victim).unwrap_or(&b[0]);
        match slot.swap(new, Ordering::AcqRel) {
            0 => InsertOutcome::Inserted,
            old => InsertOutcome::Evicted(LaneKey::from_bits(old)),
        }
    }

    /// Removes every entry of `agent`; returns how many.
    pub fn evict_agent(&self, agent: u32) -> u32 {
        let me = u64::from(agent >> 2);
        let mut n = 0;
        for s in &self.bucket(agent).0 {
            let v = s.load(Ordering::Acquire);
            if v != 0
                && LaneKey::agent_bits(v) == me
                && s.compare_exchange(v, 0, Ordering::AcqRel, Ordering::Acquire)
                    .is_ok()
            {
                n += 1;
            }
        }
        n
    }

    /// Calls `f(key, lane)` for every entry whose exit is `path1` (a full
    /// scan of the 4096 slots; decision path only).
    pub fn for_each_exit(&self, path1: u16, mut f: impl FnMut(LaneKey, u8)) {
        for b in &self.buckets {
            for s in &b.0 {
                let v = s.load(Ordering::Acquire);
                if v != 0 && ((v >> 4) & 0x7fff) as u16 == path1 {
                    f(LaneKey::from_bits(v), (v & LANE_BITS) as u8);
                }
            }
        }
    }

    /// Number of stored entries (full scan; diagnostics).
    #[must_use]
    pub fn len(&self) -> usize {
        self.buckets
            .iter()
            .flat_map(|b| b.0.iter())
            .filter(|s| s.load(Ordering::Acquire) != 0)
            .count()
    }

    /// `true` if no entry is stored.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Removes everything; returns how many entries were dropped.
    pub fn clear(&self) -> u32 {
        let mut n = 0;
        for b in &self.buckets {
            for s in &b.0 {
                if s.swap(0, Ordering::AcqRel) != 0 {
                    n += 1;
                }
            }
        }
        n
    }
}

// ---------------------------------------------------------------------------
// Allowed lanes (§28.5 table).

/// Up to two candidate lanes (ascending).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AllowedLanes {
    lanes: [u8; 2],
    len: u8,
}

impl AllowedLanes {
    const fn only(v: u8) -> Self {
        Self {
            lanes: [v, v],
            len: 1,
        }
    }

    fn pair(a: Option<u8>, b: Option<u8>, n_b: u8) -> Self {
        let ok = |l: Option<u8>| l.filter(|l| *l < n_b);
        match (ok(a), ok(b)) {
            (Some(a), Some(b)) if a != b => Self {
                lanes: [a.min(b), a.max(b)],
                len: 2,
            },
            (Some(a), _) | (None, Some(a)) => Self::only(a),
            (None, None) => Self {
                lanes: [0, 0],
                len: 0,
            },
        }
    }

    /// The candidate lanes.
    #[must_use]
    pub fn as_slice(&self) -> &[u8] {
        self.lanes.get(..usize::from(self.len)).unwrap_or(&[])
    }

    /// `true` if `lane` is a candidate.
    #[must_use]
    pub fn contains(&self, lane: u8) -> bool {
        self.as_slice().contains(&lane)
    }
}

/// The §28.5 allowed set for vanilla lane `v` on the exit link (`nA` lanes
/// on the current link, `nB` on the exit), clamped to `0..nB`:
///
/// | turn type | allowed |
/// |---|---|
/// | 2 (left) | `{v, v+1}` |
/// | 3 (right) | `{v−1, v}` |
/// | 1, lane drop (`nB < nA`) | `{v}` |
/// | 1, widening (`nB > nA`, vanilla `cur+1`) | `{v−1, v}` |
/// | anything else, or bit 17 (lot pull-out) | `{v}` |
///
/// `v >= nB` (inconsistent counts) is vanilla only.
#[must_use]
pub fn allowed_lanes(turn: u8, n_a: u8, n_b: u8, vanilla: u8, lot_pullout: bool) -> AllowedLanes {
    let v = vanilla;
    if lot_pullout || v >= n_b {
        return AllowedLanes::only(v);
    }
    match turn {
        2 => AllowedLanes::pair(Some(v), v.checked_add(1), n_b),
        3 => AllowedLanes::pair(v.checked_sub(1), Some(v), n_b),
        1 if n_b > n_a => AllowedLanes::pair(v.checked_sub(1), Some(v), n_b),
        _ => AllowedLanes::only(v),
    }
}

// ---------------------------------------------------------------------------
// Errors, decisions, statistics.

/// Engine data that failed validation (the call returns vanilla).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LaneOptError {
    /// Memory at this address could not be read.
    Unreadable(u32),
    /// A `std::vector` header is malformed (name).
    BadVector(&'static str),
    /// Link index outside a per-link vector.
    BadLink(u32),
    /// Lane count outside `1..=max_lanes` (found value).
    BadLaneCount(u32),
    /// Non-finite or non-positive link length / geometry / position.
    BadGeometry(u32),
}

/// Why a call was passed through to vanilla without a lookup.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Passthrough {
    /// `idx != 0` (prediction for a later hop).
    NotIdx0,
    /// Vanilla returned a lane outside `0..max_lanes`.
    VanillaOutOfRange,
    /// Bit 17 (lot pull-out): untouched.
    LotPullOut,
    /// `path[0]` / `path[1]` / the lane do not form a cacheable key
    /// (e.g. `path[1] < 0`).
    NoKey,
    /// Drone / boat transport (decisions are for cartraffic only).
    NotCars,
}

/// What one entry-lane call returned.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LaneDecision {
    /// Kill switch tripped or disarmed: vanilla.
    Bypassed,
    /// Vanilla, see [`Passthrough`].
    Passthrough(Passthrough),
    /// Frozen lane from the table.
    Hit {
        /// The lane returned.
        lane: u8,
        /// The `EnterLink` commit query (the agent was evicted).
        committed: bool,
    },
    /// Not stored and not a freeze point: vanilla.
    Miss {
        /// The `EnterLink` commit query (the agent was evicted).
        committed: bool,
    },
    /// Freeze point: decided and stored.
    Decided {
        /// Vanilla lane.
        vanilla: u8,
        /// Stored and returned lane.
        lane: u8,
        /// `room(lane) − room(vanilla)` (0 when vanilla was kept).
        gain_m: f32,
    },
    /// Engine data failed validation: vanilla (nothing stored).
    Error(LaneOptError),
}

impl LaneDecision {
    /// The value the hook returns for a vanilla result `vanilla`.
    #[must_use]
    pub fn lane(&self, vanilla: i32) -> i32 {
        match *self {
            Self::Hit { lane, .. } | Self::Decided { lane, .. } => i32::from(lane),
            _ => vanilla,
        }
    }
}

/// Lock-free hot-path counters.
#[derive(Debug, Default)]
pub struct LaneOptStats {
    calls: AtomicU64,
    bypassed: AtomicU64,
    passthrough: AtomicU64,
    cache_hits: AtomicU64,
    misses: AtomicU64,
    decisions: AtomicU64,
    changed_lane: AtomicU64,
    evictions: AtomicU64,
    errors: AtomicU64,
    veto_patched: AtomicU64,
}

/// Plain copy of [`LaneOptStats`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LaneOptStatsSnapshot {
    /// Hook calls.
    pub calls: u64,
    /// Kill switch / disarmed.
    pub bypassed: u64,
    /// Vanilla without a lookup ([`Passthrough`]).
    pub passthrough: u64,
    /// Frozen lane served from the table.
    pub cache_hits: u64,
    /// Vanilla: not stored, not a freeze point.
    pub misses: u64,
    /// Freeze-point decisions stored.
    pub decisions: u64,
    /// Decisions that differ from vanilla.
    pub changed_lane: u64,
    /// Entries evicted (commit, link entry, bucket pressure).
    pub evictions: u64,
    /// Validation failures.
    pub errors: u64,
    /// 1 while the 35 m veto operand is patched in.
    pub veto_patched: u64,
}

impl LaneOptStats {
    /// Zeroed counters.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            calls: AtomicU64::new(0),
            bypassed: AtomicU64::new(0),
            passthrough: AtomicU64::new(0),
            cache_hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            decisions: AtomicU64::new(0),
            changed_lane: AtomicU64::new(0),
            evictions: AtomicU64::new(0),
            errors: AtomicU64::new(0),
            veto_patched: AtomicU64::new(0),
        }
    }

    /// Counts one call.
    pub fn record(&self, d: &LaneDecision) {
        let bump = |c: &AtomicU64| {
            c.fetch_add(1, Ordering::Relaxed);
        };
        bump(&self.calls);
        match d {
            LaneDecision::Bypassed => bump(&self.bypassed),
            LaneDecision::Passthrough(_) => bump(&self.passthrough),
            LaneDecision::Hit { .. } => bump(&self.cache_hits),
            LaneDecision::Miss { .. } => bump(&self.misses),
            LaneDecision::Decided { vanilla, lane, .. } => {
                bump(&self.decisions);
                if vanilla != lane {
                    bump(&self.changed_lane);
                }
            }
            LaneDecision::Error(_) => bump(&self.errors),
        }
    }

    /// Adds `n` evictions.
    pub fn add_evictions(&self, n: u32) {
        if n > 0 {
            self.evictions.fetch_add(u64::from(n), Ordering::Relaxed);
        }
    }

    /// Records whether the veto operand is currently patched.
    pub fn set_veto_patched(&self, on: bool) {
        self.veto_patched.store(u64::from(on), Ordering::Relaxed);
    }

    /// Current values (each counter read independently).
    #[must_use]
    pub fn snapshot(&self) -> LaneOptStatsSnapshot {
        let l = |c: &AtomicU64| c.load(Ordering::Relaxed);
        LaneOptStatsSnapshot {
            calls: l(&self.calls),
            bypassed: l(&self.bypassed),
            passthrough: l(&self.passthrough),
            cache_hits: l(&self.cache_hits),
            misses: l(&self.misses),
            decisions: l(&self.decisions),
            changed_lane: l(&self.changed_lane),
            evictions: l(&self.evictions),
            errors: l(&self.errors),
            veto_patched: l(&self.veto_patched),
        }
    }
}

/// `Sc13LaneOptStatus` output, version 1 (`#[repr(C, packed(4))]`, 112
/// bytes). Separate from `RuntimeStatusV1` and `HystStatusV1`, whose layouts
/// never change.
#[repr(C, packed(4))]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LaneOptStatusV1 {
    /// `size_of::<LaneOptStatusV1>()`.
    pub size: u32,
    /// 1.
    pub version: u32,
    /// 1 if part A was requested.
    pub veto_requested: u32,
    /// 1 while the veto operand is patched (0 while the kill switch is set).
    pub veto_patched: u32,
    /// 1 while the entry-lane decision is armed.
    pub entry_enabled: u32,
    /// 1 if the `0x720a60` detour is installed.
    pub entry_installed: u32,
    /// [`LaneOptConfig::min_room_gain_m`].
    pub min_room_gain_m: f32,
    /// Panics caught in the hook body.
    pub panics: u32,
    /// [`LaneOptStatsSnapshot::calls`].
    pub calls: u64,
    /// [`LaneOptStatsSnapshot::bypassed`].
    pub bypassed: u64,
    /// [`LaneOptStatsSnapshot::passthrough`].
    pub passthrough: u64,
    /// [`LaneOptStatsSnapshot::cache_hits`].
    pub cache_hits: u64,
    /// [`LaneOptStatsSnapshot::misses`].
    pub misses: u64,
    /// [`LaneOptStatsSnapshot::decisions`].
    pub decisions: u64,
    /// [`LaneOptStatsSnapshot::changed_lane`].
    pub changed_lane: u64,
    /// [`LaneOptStatsSnapshot::evictions`].
    pub evictions: u64,
    /// [`LaneOptStatsSnapshot::errors`].
    pub errors: u64,
    /// Entries in the table at capture time.
    pub cache_len: u64,
}

const _: () = assert!(core::mem::size_of::<LaneOptStatusV1>() == 112);

impl LaneOptStatusV1 {
    /// Snapshot of `shared`.
    #[must_use]
    pub fn capture(shared: &LaneShared, entry_installed: bool, panics: u32) -> Self {
        let c = shared.config();
        let s = shared.stats.snapshot();
        Self {
            size: core::mem::size_of::<Self>() as u32,
            version: 1,
            veto_requested: u32::from(c.enable_veto_35m),
            veto_patched: u32::from(s.veto_patched != 0),
            entry_enabled: u32::from(shared.is_enabled()),
            entry_installed: u32::from(entry_installed),
            min_room_gain_m: c.min_room_gain_m,
            panics,
            calls: s.calls,
            bypassed: s.bypassed,
            passthrough: s.passthrough,
            cache_hits: s.cache_hits,
            misses: s.misses,
            decisions: s.decisions,
            changed_lane: s.changed_lane,
            evictions: s.evictions,
            errors: s.errors,
            cache_len: shared.cache.len() as u64,
        }
    }
}

// ---------------------------------------------------------------------------
// Shared state.

/// Verified, write-once target data.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LaneTarget {
    /// Offsets and VAs.
    pub layout: LaneOptLayout,
    /// Cartraffic handler ID (`0x54ABDF8C`).
    pub car_handler: u32,
    /// Verified `cTransportVehicle` vtable.
    pub vehicle_vtable: u32,
}

/// Process-wide hot-path state: settings as atomics, a write-once target,
/// the table and the counters. `const`-constructible (a `static` live).
#[derive(Debug)]
pub struct LaneShared {
    entry_enabled: AtomicBool,
    veto_requested: AtomicBool,
    min_gain_bits: AtomicU32,
    target: OnceLock<LaneTarget>,
    /// Frozen-lane table.
    pub cache: LaneCache,
    /// Counters.
    pub stats: LaneOptStats,
}

impl Default for LaneShared {
    fn default() -> Self {
        Self::new()
    }
}

impl LaneShared {
    /// Disarmed, no target, empty table.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            entry_enabled: AtomicBool::new(false),
            veto_requested: AtomicBool::new(false),
            min_gain_bits: AtomicU32::new(DEFAULT_MIN_ROOM_GAIN_M.to_bits()),
            target: OnceLock::new(),
            cache: LaneCache::new(),
            stats: LaneOptStats::new(),
        }
    }

    /// Publishes the target (first call wins) and the tunables. Does **not**
    /// arm: call [`Self::set_enabled`] once the detour is installed. `false`
    /// if a different target was already set.
    pub fn configure(&self, target: LaneTarget, cfg: &LaneOptConfig) -> bool {
        self.min_gain_bits
            .store(cfg.min_room_gain_m.to_bits(), Ordering::Release);
        self.veto_requested
            .store(cfg.enable_veto_35m, Ordering::Release);
        *self.target.get_or_init(|| target) == target
    }

    /// Arms / disarms the entry-lane decision. Disarming also empties the
    /// table (re-arming starts from vanilla).
    pub fn set_enabled(&self, on: bool) {
        let on = on && self.target.get().is_some();
        if !self.entry_enabled.swap(on, Ordering::AcqRel) || on {
            return;
        }
        let n = self.cache.clear();
        self.stats.add_evictions(n);
    }

    /// `true` while armed.
    #[inline]
    #[must_use]
    pub fn is_enabled(&self) -> bool {
        self.entry_enabled.load(Ordering::Acquire)
    }

    /// Current tunables (`enable_entry_lane` = armed).
    #[must_use]
    pub fn config(&self) -> LaneOptConfig {
        LaneOptConfig {
            enable_veto_35m: self.veto_requested.load(Ordering::Acquire),
            enable_entry_lane: self.is_enabled(),
            min_room_gain_m: f32::from_bits(self.min_gain_bits.load(Ordering::Acquire)),
        }
    }

    /// The verified target, once configured.
    #[must_use]
    pub fn target(&self) -> Option<&LaneTarget> {
        self.target.get()
    }

    /// Link-entry eviction (the `ShiftRefill` wrapper): drops `agent`'s
    /// entry while armed.
    pub fn on_link_entry(&self, agent: u32) {
        if self.is_enabled() {
            self.stats.add_evictions(self.cache.evict_agent(agent));
        }
    }
}

// ---------------------------------------------------------------------------
// Decision.

/// Arguments of one `0x720a60(veh; agent, recIdx, idx)` call plus its
/// caller's return address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EntryLaneCall {
    /// `ecx`: the `cTransportVehicle`.
    pub veh: u32,
    /// `cVehicleAgent*`.
    pub agent: u32,
    /// `recIdx` (passed through).
    pub rec_idx: u32,
    /// Path index (`0` = the lane on `path[1]`).
    pub idx: i32,
    /// The caller's return address.
    pub ret_addr: u32,
}

/// A freeze-point miss that needs [`decide_entry_lane`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FreezePoint {
    /// The cache key.
    pub key: LaneKey,
    /// `path[1].turn`.
    pub turn: u8,
}

/// Result of [`lookup_entry_lane`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LanePhase {
    /// Final (already counted).
    Done(LaneDecision),
    /// Run [`decide_entry_lane`] (counts the call).
    Freeze(FreezePoint),
}

fn rd_u32<M: EngineMemory + ?Sized>(mem: &M, a: u32) -> Result<u32, LaneOptError> {
    mem.read_pod::<u32>(a).ok_or(LaneOptError::Unreadable(a))
}

fn rd_f32<M: EngineMemory + ?Sized>(mem: &M, a: u32) -> Result<f32, LaneOptError> {
    mem.read_pod::<f32>(a).ok_or(LaneOptError::Unreadable(a))
}

fn rd_i16<M: EngineMemory + ?Sized>(mem: &M, a: u32) -> Result<i32, LaneOptError> {
    mem.read_pod::<u16>(a)
        .map(|v| i32::from(v as i16))
        .ok_or(LaneOptError::Unreadable(a))
}

fn rd_u8<M: EngineMemory + ?Sized>(mem: &M, a: u32) -> Result<u8, LaneOptError> {
    mem.read_pod::<u8>(a).ok_or(LaneOptError::Unreadable(a))
}

/// `true` if a miss at this call decides: a freeze return address, or flag
/// bit 8 / 9 — but never a box-car reader.
#[must_use]
pub fn is_freeze_point(l: &LaneOptLayout, ret_addr: u32, flags: u32) -> bool {
    if l.box_reader_returns.contains(&ret_addr) || ret_addr == l.commit_return {
        return false;
    }
    l.freeze_returns.contains(&ret_addr) || flags & l.freeze_flag_mask != 0
}

/// `(key, flags)` of the agent as the hook sees it.
fn read_key<M: EngineMemory + ?Sized>(
    mem: &M,
    l: &LaneOptLayout,
    agent: u32,
) -> Result<Option<LaneKey>, LaneOptError> {
    let p0 = rd_i16(mem, agent.wrapping_add(l.path_entry(0)))?;
    let p1 = rd_i16(mem, agent.wrapping_add(l.path_entry(1)))?;
    // `movsx eax, byte [edi+0x1d2]`: a signed byte.
    let cur = i32::from(rd_u8(mem, agent.wrapping_add(l.agent_cur_lane_offset))? as i8);
    Ok(LaneKey::new(agent, p0, p1, cur))
}

/// Hot path (every call): gates, key, table lookup, commit eviction,
/// freeze gating. Reads only `agent + 0x40 ..= 0x1d2` (and `path[1].turn`
/// on a freeze miss). Counts the call unless it returns
/// [`LanePhase::Freeze`].
pub fn lookup_entry_lane<M: EngineMemory + ?Sized>(
    shared: &LaneShared,
    tripped: bool,
    mem: &M,
    call: &EntryLaneCall,
    vanilla: i32,
) -> LanePhase {
    let p = lookup(shared, tripped, mem, call, vanilla);
    if let LanePhase::Done(d) = &p {
        shared.stats.record(d);
    }
    p
}

fn lookup<M: EngineMemory + ?Sized>(
    shared: &LaneShared,
    tripped: bool,
    mem: &M,
    call: &EntryLaneCall,
    vanilla: i32,
) -> LanePhase {
    use LanePhase::Done;
    let Some(t) = shared.target() else {
        return Done(LaneDecision::Bypassed);
    };
    if tripped || !shared.is_enabled() {
        return Done(LaneDecision::Bypassed);
    }
    if call.idx != 0 {
        return Done(LaneDecision::Passthrough(Passthrough::NotIdx0));
    }
    let l = &t.layout;
    if u8::try_from(vanilla).map_or(true, |v| v >= l.max_lanes) {
        return Done(LaneDecision::Passthrough(Passthrough::VanillaOutOfRange));
    }
    let flags = match rd_u32(mem, call.agent.wrapping_add(l.agent_flags_offset)) {
        Ok(f) => f,
        Err(e) => return Done(LaneDecision::Error(e)),
    };
    if flags & l.lot_pullout_flag != 0 {
        return Done(LaneDecision::Passthrough(Passthrough::LotPullOut));
    }
    let key = match read_key(mem, l, call.agent) {
        Ok(Some(k)) => k,
        Ok(None) => return Done(LaneDecision::Passthrough(Passthrough::NoKey)),
        Err(e) => return Done(LaneDecision::Error(e)),
    };
    let committed = call.ret_addr == l.commit_return;
    let hit = shared.cache.lookup(key);
    if committed {
        shared
            .stats
            .add_evictions(shared.cache.evict_agent(call.agent));
    }
    if let Some(lane) = hit {
        return Done(LaneDecision::Hit { lane, committed });
    }
    if !is_freeze_point(l, call.ret_addr, flags) {
        return Done(LaneDecision::Miss { committed });
    }
    let at = call
        .agent
        .wrapping_add(l.path_entry(1))
        .wrapping_add(l.agent_path_turn_offset);
    match rd_u8(mem, at) {
        Ok(turn) => LanePhase::Freeze(FreezePoint { key, turn }),
        Err(e) => Done(LaneDecision::Error(e)),
    }
}

/// `{first, last}` of the `std::vector` at `at`, checked against `stride`
/// and `max` elements; returns `(first, count)`.
fn read_vec<M: EngineMemory + ?Sized>(
    mem: &M,
    at: u32,
    stride: u32,
    max: u32,
    name: &'static str,
) -> Result<(u32, u32), LaneOptError> {
    let first = rd_u32(mem, at)?;
    let last = rd_u32(mem, at.wrapping_add(4))?;
    let bytes = last
        .checked_sub(first)
        .ok_or(LaneOptError::BadVector(name))?;
    if stride == 0 || !bytes.is_multiple_of(stride) || bytes / stride > max {
        return Err(LaneOptError::BadVector(name));
    }
    Ok((first, bytes / stride))
}

/// Element `i` of a checked vector.
fn elem(first: u32, count: u32, stride: u32, i: u32) -> Result<u32, LaneOptError> {
    if i >= count {
        return Err(LaneOptError::BadLink(i));
    }
    Ok(first.wrapping_add(i * stride))
}

const MAX_LINKS: u32 = 1 << 14;

/// Lanes per direction of `link`: `[[veh + 0xa8] + rt·32 + 4]` with
/// `rt = [[veh + 0x110] + link·0x38 + 0x14]`.
pub fn lane_count<M: EngineMemory + ?Sized>(
    mem: &M,
    l: &LaneOptLayout,
    veh: u32,
    link: u32,
) -> Result<u8, LaneOptError> {
    let (first, n) = read_vec(
        mem,
        veh.wrapping_add(l.link_records_offset),
        l.link_record_stride,
        MAX_LINKS,
        "link records",
    )?;
    let rec = elem(first, n, l.link_record_stride, link)?;
    let rt = rd_u32(mem, rec.wrapping_add(l.link_record_road_type_offset))?;
    let table = rd_u32(mem, veh.wrapping_add(l.lane_table_offset))?;
    let row = rt
        .checked_mul(l.lane_table_stride)
        .and_then(|o| table.checked_add(o))
        .ok_or(LaneOptError::BadLaneCount(rt))?;
    let n_lanes = rd_u32(mem, row.wrapping_add(l.lane_table_count_offset))?;
    u8::try_from(n_lanes)
        .ok()
        .filter(|c| (1..=l.max_lanes).contains(c))
        .ok_or(LaneOptError::BadLaneCount(n_lanes))
}

/// Lanes covered by a lateral coordinate (`0.5` = lane 0): the nearest lane
/// at a centre, both neighbours in between (a car changing lanes).
fn lanes_of_lat(lat: f32, n_b: u8) -> [Option<u8>; 2] {
    let c = lat - 0.5;
    if !c.is_finite() || c < -0.5 || c > f32::from(n_b) - 0.5 {
        return [None, None];
    }
    let lane = |x: f32| {
        let x = x.clamp(0.0, f32::from(n_b.saturating_sub(1)));
        Some(x as u8)
    };
    let r = c.round();
    if (c - r).abs() <= 0.1 {
        [lane(r), None]
    } else {
        [lane(c.floor()), lane(c.floor() + 1.0)]
    }
}

/// An exit link direction and its lane count.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExitLane {
    /// Link index.
    pub link: u32,
    /// Direction (0 / 1).
    pub dir: u32,
    /// Lanes per direction (`nB`).
    pub lanes: u8,
}

/// Free room (metres) at the entry of each allowed lane of `exit`
/// (`out[lane]`; other lanes `NaN`): one backward pass over
/// the link-direction vehicle vector (newest arrival first), stopping once
/// every allowed lane has its last car:
///
/// `room(L) = |s(B[dir][L]) − s(last_L.pos)| − extent − gap`, or the lane
/// length `|s(A[dir^1][L]) − s(B[dir][L])|` if the lane is empty, with
/// `s(p) = p · length`.
pub fn lane_rooms<M: EngineMemory + ?Sized>(
    mem: &M,
    l: &LaneOptLayout,
    veh: u32,
    exit: ExitLane,
    allowed: &AllowedLanes,
    out: &mut [f32; 4],
) -> Result<(), LaneOptError> {
    *out = [f32::NAN; 4];
    let (link, dir, n_b) = (exit.link, exit.dir & 1, exit.lanes);
    // Link length.
    let graph = rd_u32(mem, veh.wrapping_add(l.graph_ptr_offset))?;
    let (lf, ln) = read_vec(
        mem,
        graph.wrapping_add(l.graph_lengths_offset),
        4,
        MAX_LINKS,
        "link lengths",
    )?;
    let len = rd_f32(mem, elem(lf, ln, 4, link)?)?;
    if !(len.is_finite() && len > 0.0) {
        return Err(LaneOptError::BadGeometry(link));
    }
    // Lane start / end parameters.
    let (gf, gn) = read_vec(
        mem,
        veh.wrapping_add(l.lane_geom_offset),
        l.lane_geom_stride,
        MAX_LINKS,
        "lane geometry",
    )?;
    let geom = elem(gf, gn, l.lane_geom_stride, link)?;
    let param = |base: u32, e: u32, lane: u8| -> Result<f32, LaneOptError> {
        let v = rd_f32(
            mem,
            geom.wrapping_add(base)
                .wrapping_add((e * 4 + u32::from(lane)) * 4),
        )?;
        if v.is_finite() {
            Ok(v)
        } else {
            Err(LaneOptError::BadGeometry(link))
        }
    };
    let mut start = [0.0f32; 4];
    for &lane in allowed.as_slice() {
        let s = param(l.lane_geom_start_offset, dir, lane)?;
        let e = param(l.lane_geom_end_offset, dir ^ 1, lane)?;
        if let (Some(o), Some(st)) = (
            out.get_mut(usize::from(lane)),
            start.get_mut(usize::from(lane)),
        ) {
            *o = (e - s).abs() * len;
            *st = s;
        }
    }
    // Backward pass over the exit link-direction's vehicles.
    let (rf, rn) = read_vec(
        mem,
        veh.wrapping_add(l.link_records_offset),
        l.link_record_stride,
        MAX_LINKS,
        "link records",
    )?;
    let rec = elem(rf, rn, l.link_record_stride, link)?;
    let dv = rec.wrapping_add(l.link_record_dir_vecs[dir as usize]);
    let (vf, vn) = read_vec(
        mem,
        dv,
        l.vehicle_entry_stride,
        l.max_vehicles_per_dir,
        "vehicles on link",
    )?;
    let mut found = 0u8;
    let want = allowed.as_slice().len() as u8;
    let gap = l.vehicle_extent_m + l.min_gap_m;
    let mut seen = [false; 4];
    for i in (0..vn).rev() {
        if found == want {
            break;
        }
        let e = vf.wrapping_add(i * l.vehicle_entry_stride);
        let pos = rd_f32(mem, e.wrapping_add(l.vehicle_entry_pos_offset))?;
        let lat = rd_f32(mem, e.wrapping_add(l.vehicle_entry_lat_offset))?;
        if !pos.is_finite() {
            return Err(LaneOptError::BadGeometry(link));
        }
        for lane in lanes_of_lat(lat, n_b).into_iter().flatten() {
            let li = usize::from(lane);
            if !allowed.contains(lane) || seen.get(li).copied().unwrap_or(true) {
                continue;
            }
            if let (Some(s), Some(o), Some(f)) = (start.get(li), out.get_mut(li), seen.get_mut(li))
            {
                *o = (s - pos).abs() * len - gap;
                *f = true;
                found += 1;
            }
        }
    }
    Ok(())
}

/// `true` if the agent of a stored entry still has exactly that key (a
/// despawned or re-planned car's stale entry is not a claim).
fn claim_is_live<M: EngineMemory + ?Sized>(mem: &M, l: &LaneOptLayout, k: LaneKey) -> bool {
    matches!(read_key(mem, l, k.agent), Ok(Some(live)) if live == k)
}

/// Freeze-point decision (§28.5): allowed set, room scan, committed claims,
/// choice, store. Counts the call.
pub fn decide_entry_lane<M: EngineMemory + ?Sized>(
    shared: &LaneShared,
    mem: &M,
    call: &EntryLaneCall,
    vanilla: i32,
    fp: &FreezePoint,
) -> LaneDecision {
    let d = match shared.target() {
        Some(t) => match decide(shared, t, mem, call, vanilla, fp) {
            Ok(d) => d,
            Err(e) => LaneDecision::Error(e),
        },
        None => LaneDecision::Bypassed,
    };
    shared.stats.record(&d);
    d
}

fn decide<M: EngineMemory + ?Sized>(
    shared: &LaneShared,
    t: &LaneTarget,
    mem: &M,
    call: &EntryLaneCall,
    vanilla: i32,
    fp: &FreezePoint,
) -> Result<LaneDecision, LaneOptError> {
    let l = &t.layout;
    let Ok(v) = u8::try_from(vanilla) else {
        return Ok(LaneDecision::Passthrough(Passthrough::VanillaOutOfRange));
    };
    if rd_u32(mem, call.veh.wrapping_add(l.vehicle_handler_offset))? != t.car_handler
        || rd_u32(mem, call.veh)? != t.vehicle_vtable
    {
        return Ok(LaneDecision::Passthrough(Passthrough::NotCars));
    }
    let key = fp.key;
    let n_a = lane_count(mem, l, call.veh, u32::from(key.path0 >> 1))?;
    let n_b = lane_count(mem, l, call.veh, u32::from(key.path1 >> 1))?;
    let allowed = allowed_lanes(fp.turn, n_a, n_b, v, false);
    let mut lane = v;
    let mut gain_m = 0.0f32;
    if allowed.as_slice().len() > 1 {
        let mut room = [f32::NAN; 4];
        let exit = ExitLane {
            link: u32::from(key.path1 >> 1),
            dir: u32::from(key.path1 & 1),
            lanes: n_b,
        };
        lane_rooms(mem, l, call.veh, exit, &allowed, &mut room)?;
        // Cars already committed to this exit lane (in the box or frozen on
        // the approach) take room too; stale entries are skipped.
        let mut claims = [0u16; 4];
        shared.cache.for_each_exit(key.path1, |k, frozen| {
            if k.agent != key.agent
                && allowed.contains(frozen)
                && claim_is_live(mem, l, k)
                && let Some(c) = claims.get_mut(usize::from(frozen))
            {
                *c = c.saturating_add(1);
            }
        });
        let per_car = l.vehicle_extent_m + l.min_gap_m;
        for (r, c) in room.iter_mut().zip(claims) {
            *r -= f32::from(c) * per_car;
        }
        let rv = room.get(usize::from(v)).copied().unwrap_or(f32::NAN);
        let mut best = (v, rv);
        for &cand in allowed.as_slice() {
            let rc = room.get(usize::from(cand)).copied().unwrap_or(f32::NAN);
            if rc.is_finite() && (!best.1.is_finite() || rc > best.1) {
                best = (cand, rc);
            }
        }
        let cfg_gain = shared.config().min_room_gain_m;
        let g = best.1 - rv;
        if best.0 != v && rv.is_finite() && g.is_finite() && g >= cfg_gain {
            lane = best.0;
            gain_m = g;
        }
    }
    let out = shared.cache.insert(key, lane);
    if matches!(out, InsertOutcome::Evicted(_)) {
        shared.stats.add_evictions(1);
    }
    Ok(LaneDecision::Decided {
        vanilla: v,
        lane,
        gain_m,
    })
}

/// Both phases (tests and offline replays): [`lookup_entry_lane`], then
/// [`decide_entry_lane`] on a freeze miss. Every call is counted once.
pub fn on_entry_lane<M: EngineMemory + ?Sized>(
    shared: &LaneShared,
    tripped: bool,
    mem: &M,
    call: &EntryLaneCall,
    vanilla: i32,
) -> LaneDecision {
    match lookup_entry_lane(shared, tripped, mem, call, vanilla) {
        LanePhase::Done(d) => d,
        LanePhase::Freeze(fp) => decide_entry_lane(shared, mem, call, vanilla, &fp),
    }
}

/// Live glue (32-bit Windows only).
#[cfg(all(target_os = "windows", target_arch = "x86"))]
pub mod live {
    use core::ffi::c_void;

    use super::{EntryLaneCall, LaneDecision, LanePhase, LaneShared, Passthrough};
    use super::{decide_entry_lane, lookup_entry_lane};
    use crate::hooks::{FpEnvGuard, HookGate, HookId};
    use crate::memory::EngineMemory;
    use crate::memory::live::with_tick_memory;
    use crate::runtime::{KILL, REGISTRY};

    /// Process-wide `lane_opt` state (32 KiB table in `.bss`, no heap).
    pub static LANE: LaneShared = LaneShared::new();
    /// Separate gate (drain waits on it too).
    pub static LANE_GATE: HookGate = HookGate::new();

    /// The entry-lane function / trampoline: `int __thiscall(veh; agent*,
    /// int recIdx, int idx)`, `ret 0xc` (§27.3 `[V]`).
    pub type EntryLaneFn =
        unsafe extern "thiscall" fn(veh: *mut c_void, agent: u32, rec_idx: u32, idx: i32) -> i32;

    /// Detour target written at `0x720a60`. Re-pushes the three stack
    /// arguments plus the caller's return address and calls
    /// [`entry_lane_body`] (`__thiscall`, `ecx` = `veh` untouched, callee
    /// pops 16), then returns with vanilla's `ret 0xc`. `eax` carries the
    /// lane; `ebx/esi/edi/ebp` are preserved by the body.
    ///
    /// Stack on entry: `[esp]` ret, `+4` agent, `+8` recIdx, `+12` idx.
    ///
    /// # Safety
    /// Never called from Rust: only its address is written into the game's
    /// code, and the game enters it with `0x720a60`'s `__thiscall` frame.
    #[unsafe(naked)]
    pub unsafe extern "C" fn entry_lane_detour() {
        core::arch::naked_asm!(
            "push dword ptr [esp]",      // ret        → arg 4
            "push dword ptr [esp + 16]", // idx        → arg 3
            "push dword ptr [esp + 16]", // recIdx     → arg 2
            "push dword ptr [esp + 16]", // agent      → arg 1
            "call {body}",
            "ret 12",
            body = sym entry_lane_body,
        )
    }

    /// Reads only inside `[agent, agent + len)`: vanilla `0x720a60` has
    /// just dereferenced this same `cVehicleAgent` (`+0x1d2`, the path
    /// entries), so these bytes are mapped. Used for the hot-path key only.
    struct AgentWindow {
        base: u32,
        len: u32,
    }

    impl EngineMemory for AgentWindow {
        fn read_bytes(&self, addr: u32, out: &mut [u8]) -> bool {
            let Some(end) = crate::memory::range_end(addr, out.len()) else {
                return false;
            };
            if self.base < 0x1_0000 || addr < self.base || end > self.base.saturating_add(self.len)
            {
                return false;
            }
            // SAFETY: inside the agent object the game just read (see type
            // docs); byte copy, no alignment requirement.
            unsafe {
                core::ptr::copy_nonoverlapping(
                    addr as usize as *const u8,
                    out.as_mut_ptr(),
                    out.len(),
                );
            }
            true
        }

        fn write_bytes(&mut self, _addr: u32, _data: &[u8]) -> bool {
            false
        }
    }

    /// Hook body: vanilla first (trampoline), then the cached decision.
    ///
    /// # Safety
    /// Only called by [`entry_lane_detour`] with `0x720a60`'s arguments.
    pub unsafe extern "thiscall" fn entry_lane_body(
        veh: *mut c_void,
        agent: u32,
        rec_idx: u32,
        idx: i32,
        ret_addr: u32,
    ) -> i32 {
        let Some(tramp) = REGISTRY.original(HookId::EntryLaneOpt) else {
            // Unreachable: the detour is only installed with a trampoline.
            return 0;
        };
        // SAFETY: the trampoline replays the 8 relocated bytes and jumps to
        // `0x720a68`: exactly vanilla, same ABI; never freed.
        let vanilla = unsafe {
            let f = core::mem::transmute::<usize, EntryLaneFn>(tramp as usize);
            f(veh, agent, rec_idx, idx)
        };
        if idx != 0 {
            LANE.stats
                .record(&LaneDecision::Passthrough(Passthrough::NotIdx0));
            return vanilla;
        }
        if !LANE.is_enabled() || KILL.is_tripped() {
            LANE.stats.record(&LaneDecision::Bypassed);
            return vanilla;
        }
        let Some(target) = LANE.target() else {
            return vanilla;
        };
        let call = EntryLaneCall {
            veh: veh as usize as u32,
            agent,
            rec_idx,
            idx,
            ret_addr,
        };
        let mut out = vanilla;
        LANE_GATE.dispatch(&KILL, |tripped| {
            let window = AgentWindow {
                base: agent,
                len: target.layout.agent_size,
            };
            match lookup_entry_lane(&LANE, tripped, &window, &call, vanilla) {
                LanePhase::Done(d) => out = d.lane(vanilla),
                LanePhase::Freeze(fp) => {
                    let _fp = FpEnvGuard::enter();
                    out = with_tick_memory(|mem| {
                        decide_entry_lane(&LANE, mem, &call, vanilla, &fp).lane(vanilla)
                    });
                }
            }
        });
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testkit::lane::{
        AGENT, EXIT, FROM, LaneWorld, OTHER, VEH, call, key, shared_armed, shared_with, target,
    };

    fn k(agent: u32, p0: i32, p1: i32, cur: i32) -> LaneKey {
        LaneKey::new(agent, p0, p1, cur).unwrap()
    }

    #[test]
    fn presets() {
        let d = LaneOptConfig::default();
        assert!(!d.enable_veto_35m && !d.enable_entry_lane && !d.any());
        let v = LaneOptConfig::v4_2b();
        assert!(v.enable_veto_35m && v.enable_entry_lane && v.any() && v.is_valid());
        assert_eq!(v.min_room_gain_m, DEFAULT_MIN_ROOM_GAIN_M);
        assert!(
            !LaneOptConfig {
                min_room_gain_m: f32::NAN,
                ..v
            }
            .is_valid()
        );
    }

    #[test]
    fn key_packing_round_trips_and_rejects_unfit_fields() {
        let key = k(0x1234_5678, 0x7fff, 0x0123, 3);
        assert_eq!(LaneKey::from_bits(key.bits() | 2), key);
        assert_eq!(key.bits() & LANE_BITS, 0);
        let hi = k(0xffff_fffc, 0, 0x7fff, 0);
        assert_eq!(LaneKey::from_bits(hi.bits()), hi);
        assert_eq!(LaneKey::new(0, 1, 2, 0), None, "null agent");
        assert_eq!(LaneKey::new(0x1002, 1, 2, 0), None, "unaligned agent");
        assert_eq!(LaneKey::new(0x1000, -1, 2, 0), None);
        assert_eq!(LaneKey::new(0x1000, 1, -1, 0), None, "no next hop");
        assert_eq!(LaneKey::new(0x1000, 1, 0x8000, 0), None);
        assert_eq!(LaneKey::new(0x1000, 1, 2, 4), None, "lane > 3");
        assert_eq!(LaneKey::new(0x1000, 1, 2, -1), None);
    }

    #[test]
    fn cache_hit_miss_evict_overwrite_are_deterministic() {
        let c = LaneCache::new();
        let a = k(0x2000_0000, 10, 21, 1);
        assert_eq!(c.lookup(a), None);
        assert_eq!(c.insert(a, 2), InsertOutcome::Inserted);
        assert_eq!(c.lookup(a), Some(2));
        // Any other key component misses.
        for other in [
            k(0x2000_0004, 10, 21, 1),
            k(0x2000_0000, 11, 21, 1),
            k(0x2000_0000, 10, 20, 1),
            k(0x2000_0000, 10, 21, 0),
        ] {
            assert_eq!(c.lookup(other), None, "{other:?}");
        }
        // One live entry per agent: a new key replaces the old one.
        let a2 = k(0x2000_0000, 21, 33, 2);
        assert_eq!(c.insert(a2, 1), InsertOutcome::Replaced(a));
        assert_eq!((c.lookup(a), c.lookup(a2)), (None, Some(1)));
        assert_eq!(c.insert(a2, 3), InsertOutcome::Replaced(a2));
        assert_eq!(c.lookup(a2), Some(3));
        assert_eq!(c.len(), 1);
        // Eviction.
        assert_eq!(c.evict_agent(0x2000_0004), 0);
        assert_eq!(c.evict_agent(0x2000_0000), 1);
        assert_eq!(c.lookup(a2), None);
        assert!(c.is_empty());

        // Bucket pressure: 9 agents in one bucket evict deterministically.
        let same_bucket: Vec<u32> = (1..200_000u32)
            .map(|i| i * 16)
            .filter(|a| core::ptr::eq(c.bucket(*a), c.bucket(16)))
            .take(CACHE_WAYS + 1)
            .collect();
        assert_eq!(same_bucket.len(), CACHE_WAYS + 1);
        let run = || {
            let c = LaneCache::new();
            let outs: Vec<_> = same_bucket
                .iter()
                .map(|a| c.insert(k(*a, 1, 2, 0), 1))
                .collect();
            let alive: Vec<_> = same_bucket
                .iter()
                .map(|a| c.lookup(k(*a, 1, 2, 0)).is_some())
                .collect();
            (outs, alive)
        };
        let (outs, alive) = run();
        assert!(
            outs[..CACHE_WAYS]
                .iter()
                .all(|o| *o == InsertOutcome::Inserted)
        );
        assert!(matches!(outs[CACHE_WAYS], InsertOutcome::Evicted(_)));
        assert_eq!(alive.iter().filter(|x| **x).count(), CACHE_WAYS);
        assert!(alive[CACHE_WAYS], "newest entry is stored");
        assert_eq!(run(), (outs, alive), "deterministic");
        assert_eq!(c.clear(), 0);
    }

    #[test]
    fn for_each_exit_lists_only_that_exit() {
        let c = LaneCache::new();
        c.insert(k(0x100, 1, 40, 0), 1);
        c.insert(k(0x200, 2, 40, 1), 2);
        c.insert(k(0x300, 3, 41, 1), 0);
        let mut seen = Vec::new();
        c.for_each_exit(40, |key, lane| seen.push((key.agent, lane)));
        seen.sort_unstable();
        assert_eq!(seen, [(0x100, 1), (0x200, 2)]);
    }

    #[test]
    fn allowed_lane_table_matches_section_28_5() {
        let a = |t, na, nb, v, lot| allowed_lanes(t, na, nb, v, lot).as_slice().to_vec();
        // Left (2): {v, v+1}, clamped.
        assert_eq!(a(2, 3, 3, 0, false), [0, 1]);
        assert_eq!(a(2, 3, 3, 1, false), [1, 2]);
        assert_eq!(a(2, 3, 3, 2, false), [2], "v+1 = nB clamped");
        // Right (3): {v-1, v}, clamped.
        assert_eq!(a(3, 2, 3, 2, false), [1, 2]);
        assert_eq!(a(3, 2, 3, 0, false), [0], "v-1 < 0 clamped");
        // Straight (1): drop → vanilla only; widen → {v-1, v}; equal → vanilla.
        assert_eq!(a(1, 3, 2, 1, false), [1]);
        assert_eq!(a(1, 2, 3, 2, false), [1, 2]);
        assert_eq!(a(1, 2, 3, 0, false), [0]);
        assert_eq!(a(1, 2, 2, 1, false), [1]);
        // Bit 17 (lot pull-out): untouched for every turn type.
        for t in 0..=4 {
            assert_eq!(a(t, 2, 3, 1, true), [1], "turn {t}");
        }
        // Unknown turn types / inconsistent counts: vanilla.
        assert_eq!(a(0, 2, 3, 1, false), [1]);
        assert_eq!(a(4, 2, 3, 1, false), [1]);
        assert_eq!(a(2, 2, 2, 3, false), [3], "v >= nB");
        // Single-lane exit.
        assert_eq!(a(2, 1, 1, 0, false), [0]);
        assert_eq!(a(3, 1, 1, 0, false), [0]);
    }

    #[test]
    fn lateral_coordinate_maps_to_lanes() {
        assert_eq!(lanes_of_lat(0.5, 3), [Some(0), None]);
        assert_eq!(lanes_of_lat(2.45, 3), [Some(2), None]);
        assert_eq!(lanes_of_lat(1.0, 3), [Some(0), Some(1)], "changing lanes");
        assert_eq!(lanes_of_lat(f32::NAN, 3), [None, None]);
        assert_eq!(lanes_of_lat(9.5, 3), [None, None]);
    }

    #[test]
    fn freeze_points_and_box_readers() {
        let l = target().layout;
        for ret in l.freeze_returns {
            assert!(is_freeze_point(&l, ret, 0), "{ret:#x}");
        }
        assert!(is_freeze_point(&l, 0x0073_129d + 5, 0x100), "bit 8");
        assert!(is_freeze_point(&l, 0x0073_129d + 5, 0x200), "bit 9");
        assert!(
            !is_freeze_point(&l, 0x0073_129d + 5, 0x400),
            "bit 10 is not"
        );
        for ret in l.box_reader_returns {
            assert!(!is_freeze_point(&l, ret, 0x300), "{ret:#x}");
        }
        assert!(!is_freeze_point(&l, l.commit_return, 0x300));
    }

    #[test]
    fn non_freeze_queries_never_populate_the_cache() {
        let w = LaneWorld::new();
        let s = shared_armed();
        // Box-car readers, look-ahead predictions, the commit: all vanilla,
        // nothing stored, whatever the room.
        w.set_vehicles(EXIT, 1, &[(0.95, 0.5)]); // lane 0 nearly full
        let l = target().layout;
        let mut rets = l.box_reader_returns.to_vec();
        rets.extend([0x0073_12a2, 0x0072_4866, l.commit_return]);
        for ret in rets {
            assert_eq!(
                on_entry_lane(&s, false, &w, &call(ret, 0), 0),
                LaneDecision::Miss {
                    committed: ret == l.commit_return
                },
                "{ret:#x}"
            );
        }
        assert!(s.cache.is_empty());
        // idx != 0 is never looked up at all.
        assert_eq!(
            on_entry_lane(&s, false, &w, &call(l.freeze_returns[0], 1), 0),
            LaneDecision::Passthrough(Passthrough::NotIdx0)
        );
        assert!(s.cache.is_empty());
        let st = s.stats.snapshot();
        assert_eq!(
            (st.calls, st.misses, st.passthrough, st.decisions),
            (8, 7, 1, 0)
        );
    }

    #[test]
    fn freeze_decides_roomiest_lane_then_serves_and_commits() {
        let w = LaneWorld::new();
        let s = shared_armed();
        let l = target().layout;
        // Exit (EXIT, dir 1): lane 0 has a car at pos 0.9 (dir 1 starts at
        // 1.0: 20 m from the entry), lane 1 is empty (200 m).
        w.set_vehicles(EXIT, 1, &[(0.2, 0.5), (0.9, 0.5)]);
        let freeze = call(l.freeze_returns[2], 0);
        let d = on_entry_lane(&s, false, &w, &freeze, 0);
        let LaneDecision::Decided {
            vanilla: 0,
            lane: 1,
            gain_m,
        } = d
        else {
            panic!("{d:?}");
        };
        // room(0) = 0.1·200 − 5 − 3 = 12, room(1) = 200.
        assert!((gain_m - 188.0).abs() < 1e-3, "{gain_m}");
        assert_eq!(d.lane(0), 1);
        // Every later query (any caller) is the same frozen lane.
        for ret in [l.freeze_returns[0], l.box_reader_returns[1], 0x0073_12a2] {
            assert_eq!(
                on_entry_lane(&s, false, &w, &call(ret, 0), 0),
                LaneDecision::Hit {
                    lane: 1,
                    committed: false
                }
            );
        }
        // Room changes after the freeze do not move it.
        w.set_vehicles(EXIT, 1, &[(0.99, 1.5)]);
        assert_eq!(on_entry_lane(&s, false, &w, &freeze, 0).lane(0), 1);
        // Commit: served, then evicted.
        assert_eq!(
            on_entry_lane(&s, false, &w, &call(l.commit_return, 0), 0),
            LaneDecision::Hit {
                lane: 1,
                committed: true
            }
        );
        assert!(s.cache.is_empty());
        let st = s.stats.snapshot();
        assert_eq!(
            (st.decisions, st.changed_lane, st.cache_hits, st.evictions),
            (1, 1, 5, 1)
        );
    }

    #[test]
    fn keeps_vanilla_below_gain_threshold_and_freezes_it() {
        let w = LaneWorld::new();
        let l = target().layout;
        let freeze = call(l.freeze_returns[0], 0);
        // lane 0: car at 0.5 → room 92; lane 1: car at 0.53 → room 86.
        let s = shared_armed();
        w.set_vehicles(EXIT, 1, &[(0.5, 0.5), (0.53, 1.5)]);
        assert_eq!(
            on_entry_lane(&s, false, &w, &freeze, 0),
            LaneDecision::Decided {
                vanilla: 0,
                lane: 0,
                gain_m: 0.0
            }
        );
        assert_eq!(s.cache.len(), 1, "vanilla is frozen too");
        // lane 1 at 0.4375 → room 104.5: gain exactly 12.5.
        w.set_vehicles(EXIT, 1, &[(0.4375, 1.5), (0.5, 0.5)]);
        let s = shared_with(12.5);
        assert_eq!(
            on_entry_lane(&s, false, &w, &freeze, 0),
            LaneDecision::Decided {
                vanilla: 0,
                lane: 1,
                gain_m: 12.5
            },
            "gain == threshold switches"
        );
        let s = shared_with(12.75);
        assert!(matches!(
            on_entry_lane(&s, false, &w, &freeze, 0),
            LaneDecision::Decided { lane: 0, .. }
        ));
    }

    #[test]
    fn backward_scan_uses_newest_car_per_lane_and_both_lanes_mid_change() {
        let w = LaneWorld::new();
        let t = target();
        let allowed = allowed_lanes(2, 2, 3, 0, false);
        let exit = |dir| ExitLane {
            link: EXIT,
            dir,
            lanes: 3,
        };
        let mut room = [0.0; 4];
        // Leader first (dir 1 ascending pos): the newest (back) car counts.
        w.set_vehicles(EXIT, 1, &[(0.1, 1.5), (0.3, 0.5), (0.6, 1.5), (0.8, 0.5)]);
        lane_rooms(&w, &t.layout, VEH, exit(1), &allowed, &mut room).unwrap();
        assert!((room[0] - (0.2 * 200.0 - 8.0)).abs() < 1e-3, "{room:?}");
        assert!((room[1] - (0.4 * 200.0 - 8.0)).abs() < 1e-3, "{room:?}");
        assert!(room[2].is_nan() && room[3].is_nan(), "not allowed");
        // A car between lanes 0 and 1 blocks both.
        w.set_vehicles(EXIT, 1, &[(0.3, 0.5), (0.9, 1.0)]);
        lane_rooms(&w, &t.layout, VEH, exit(1), &allowed, &mut room).unwrap();
        assert!((room[0] - 12.0).abs() < 1e-3 && (room[1] - 12.0).abs() < 1e-3);
        // Direction 0 (start at 0.0, descending pos).
        w.set_vehicles(EXIT, 0, &[(0.7, 1.5), (0.25, 0.5)]);
        lane_rooms(&w, &t.layout, VEH, exit(0), &allowed, &mut room).unwrap();
        assert!((room[0] - 42.0).abs() < 1e-3 && (room[1] - 132.0).abs() < 1e-3);
    }

    #[test]
    fn committed_box_cars_count_against_their_exit_lane() {
        let w = LaneWorld::new();
        let s = shared_armed();
        let l = target().layout;
        // Physically lane 1 is far roomier (empty) than lane 0 (room 52)…
        w.set_vehicles(EXIT, 1, &[(0.7, 0.5)]);
        // …but 20 cars in the box are frozen into lane 1 (live), 5 stale.
        for i in 0..25u32 {
            let a = OTHER + i * 0x200;
            s.cache.insert(k(a, key(FROM, 0), key(EXIT, 1), 1), 1);
            // The last 5 re-planned since (path[1] no longer the exit).
            let exit = if i < 20 { EXIT } else { EXIT + 1 };
            w.set_agent(a, key(FROM, 0), key(exit, 1), 2, 1, 0);
        }
        // room(1) = 200 − 20·8 = 40 < room(0) = 52: vanilla lane 0 kept.
        let d = on_entry_lane(&s, false, &w, &call(l.freeze_returns[0], 0), 0);
        assert_eq!(
            d,
            LaneDecision::Decided {
                vanilla: 0,
                lane: 0,
                gain_m: 0.0
            }
        );
        // With 15 claims room(1) = 80 ≥ 52 + 8: switches.
        let s2 = shared_armed();
        for i in 0..15u32 {
            s2.cache
                .insert(k(OTHER + i * 0x200, key(FROM, 0), key(EXIT, 1), 1), 1);
        }
        assert!(matches!(
            on_entry_lane(&s2, false, &w, &call(l.freeze_returns[0], 0), 0),
            LaneDecision::Decided { lane: 1, .. }
        ));
    }

    #[test]
    fn kill_switch_disarm_and_gates_bypass() {
        let w = LaneWorld::new();
        let l = target().layout;
        let freeze = call(l.freeze_returns[1], 0);
        // Not configured.
        let s = LaneShared::new();
        assert_eq!(
            on_entry_lane(&s, false, &w, &freeze, 0),
            LaneDecision::Bypassed
        );
        s.set_enabled(true);
        assert!(!s.is_enabled(), "cannot arm without a target");
        // Configured, armed, decided once.
        let s = shared_armed();
        w.set_vehicles(EXIT, 1, &[(0.9, 0.5)]);
        assert!(matches!(
            on_entry_lane(&s, false, &w, &freeze, 0),
            LaneDecision::Decided { lane: 1, .. }
        ));
        // Tripped: vanilla even for a stored key; nothing read.
        assert_eq!(
            on_entry_lane(&s, true, &w, &freeze, 0),
            LaneDecision::Bypassed
        );
        assert_eq!(on_entry_lane(&s, true, &w, &freeze, 0).lane(0), 0);
        // Disarm empties the table; re-arm starts from vanilla.
        s.set_enabled(false);
        assert_eq!(
            on_entry_lane(&s, false, &w, &freeze, 0),
            LaneDecision::Bypassed
        );
        assert!(s.cache.is_empty());
        s.set_enabled(true);
        assert!(matches!(
            on_entry_lane(&s, false, &w, &call(0x0073_12a2, 0), 0),
            LaneDecision::Miss { .. }
        ));
        // Lot pull-out (bit 17), no next hop, vanilla out of range, drone.
        w.set_agent(AGENT, key(FROM, 0), key(EXIT, 1), 2, 0, 0x2_0000);
        assert_eq!(
            on_entry_lane(&s, false, &w, &freeze, 0),
            LaneDecision::Passthrough(Passthrough::LotPullOut)
        );
        w.set_agent(AGENT, key(FROM, 0), -1, 2, 0, 0x200);
        assert_eq!(
            on_entry_lane(&s, false, &w, &freeze, 0),
            LaneDecision::Passthrough(Passthrough::NoKey)
        );
        w.set_agent(AGENT, key(FROM, 0), key(EXIT, 1), 2, 0, 0);
        assert_eq!(
            on_entry_lane(&s, false, &w, &freeze, 7),
            LaneDecision::Passthrough(Passthrough::VanillaOutOfRange)
        );
        w.poke(VEH + 0x30, 0xCAD3_7BD0u32);
        assert_eq!(
            on_entry_lane(&s, false, &w, &freeze, 0),
            LaneDecision::Passthrough(Passthrough::NotCars)
        );
        assert!(s.cache.is_empty(), "nothing stored for drones");
        let st = s.stats.snapshot();
        assert!(st.bypassed >= 3 && st.passthrough == 4 && st.errors == 0);
        // A different target is refused.
        let other = LaneTarget {
            car_handler: 1,
            ..target()
        };
        assert!(!s.configure(other, &LaneOptConfig::v4_2b()));
    }

    #[test]
    fn malformed_engine_data_fails_closed_without_storing() {
        type Setup = fn(&LaneWorld);
        let l = target().layout;
        let cases: [(&str, Setup, LaneOptError); 4] = [
            (
                "lane count 0",
                |w| w.set_lanes(EXIT, 0),
                LaneOptError::BadLaneCount(0),
            ),
            (
                "lane count 9",
                |w| w.set_lanes(FROM, 9),
                LaneOptError::BadLaneCount(9),
            ),
            (
                "link records truncated",
                |w| w.poke(VEH + 0x114, crate::testkit::lane::RECORDS + 0x38 * 3),
                LaneOptError::BadLink(EXIT),
            ),
            (
                "vehicle vector misaligned",
                |w| w.poke_vehicle_end(EXIT, 1, 7),
                LaneOptError::BadVector("vehicles on link"),
            ),
        ];
        for (name, setup, want) in cases {
            let w = LaneWorld::new();
            let s = shared_armed();
            setup(&w);
            assert_eq!(
                on_entry_lane(&s, false, &w, &call(l.freeze_returns[0], 0), 0),
                LaneDecision::Error(want),
                "{name}"
            );
            assert!(s.cache.is_empty(), "{name}");
            assert_eq!(s.stats.snapshot().errors, 1, "{name}");
        }
    }

    #[test]
    fn link_entry_eviction_and_status_capture() {
        let w = LaneWorld::new();
        let s = shared_armed();
        let l = target().layout;
        on_entry_lane(&s, false, &w, &call(l.freeze_returns[0], 0), 0);
        assert_eq!(s.cache.len(), 1);
        s.on_link_entry(AGENT);
        assert!(s.cache.is_empty());
        s.stats.set_veto_patched(true);
        let st = LaneOptStatusV1::capture(&s, true, 0);
        assert_eq!(({ st.size }, { st.version }), (112, 1));
        assert_eq!(
            (
                { st.veto_requested },
                { st.veto_patched },
                { st.entry_enabled },
                { st.entry_installed }
            ),
            (1, 1, 1, 1)
        );
        assert_eq!(
            ({ st.decisions }, { st.evictions }, { st.cache_len }),
            (1, 1, 0)
        );
        assert_eq!(core::mem::offset_of!(LaneOptStatusV1, calls), 32);
        assert_eq!(core::mem::offset_of!(LaneOptStatusV1, cache_len), 104);
    }

    #[test]
    fn cache_is_thread_safe() {
        let c = std::sync::Arc::new(LaneCache::new());
        let hs: Vec<_> = (0..4u32)
            .map(|t| {
                let c = c.clone();
                std::thread::spawn(move || {
                    for i in 0..500u32 {
                        let a = 0x1000_0000 + (t * 500 + i) * 0x1d8;
                        let key = LaneKey::new(a & !3, 1, 2, 0).unwrap();
                        c.insert(key, (i & 3) as u8);
                        if i % 3 == 0 {
                            c.evict_agent(a & !3);
                        }
                    }
                })
            })
            .collect();
        for h in hs {
            h.join().unwrap();
        }
        assert!(c.len() <= CACHE_SLOTS);
    }
}
