//! `NextHop` U-turn penalty controller (v4.1, §21; pedestrian pools only, §25).
//!
//! `NextHop` (`0xc2c7a0`, EA App 10.3.6.0) prices each candidate half-edge
//! around the current node as
//!
//! ```text
//! cost = g(next) [+ extra[e2][link2] * scale(+0x80)]
//!      + rng * C * jitter(+0x74)
//!      + uturn(+0x78)            if link2 == link
//! ```
//!
//! so `SC::cVehiclePathPool + 0x78` is a flat U-turn surcharge in metres.
//!
//! **Scope note (Phase 1 §25 `[V]`): `+0x78` is read by `NextHop` only, which
//! is the pedestrian next-hop pool path.** Car pathing (`0x89C110`,
//! `0x7294B0`) has zero references to `+0x78`; car U-turns are governed by
//! the junction flags instead. Enabling this controller therefore does not
//! change car U-turn behaviour in the live game, whatever the sandbox replay
//! below suggests. Do not enable it expecting fewer car U-turns.
//! Vanilla sets it to `2.0` on 289 car pools: cars U-turn whenever the far
//! side of a block is even 2 m cheaper, which shows up as constant mid-block
//! U-turns in queues. The other 187 car pools already forbid U-turns with
//! `FLT_MAX`. The sandbox replay found `60.0` m cuts Twain U-turns by about
//! 44-58 % and raises mean speed.
//!
//! Verified `SC::cVehiclePathPool` layout (EA App 10.3.6.0, §21):
//!
//! | offset  | field           | use                                         |
//! |---------|-----------------|---------------------------------------------|
//! | `+0x00` | vtable          | `.?AVcVehiclePathPool@SC@@`                 |
//! | `+0x04` | `graph_ptr`     | must equal `TransportView::graph`           |
//! | `+0x08` | `extra_ptr_0`   | must equal `cTransportVehicle + 0x84`       |
//! | `+0x0c` | `extra_ptr_1`   | must equal `cTransportVehicle + 0x94`       |
//! | `+0x74` | `jitter`        | read-only sanity check (finite, `>= 0`)     |
//! | `+0x78` | `uturn_penalty` | written here; pedestrian `NextHop` only     |
//! | `+0x80` | `scale`         | read-only sanity check (finite, `> 0`)      |
//!
//! Safety invariants:
//!
//! * **Opt-in.** [`UturnConfig::enabled`] defaults to `false` until the
//!   change is validated live.
//! * **Fail closed.** A pool is only registered when its [`PoolIdentity`]
//!   matches, `jitter` and `scale` are sane and its vanilla penalty is a
//!   finite value in `[min_vanilla_uturn_m, max_vanilla_uturn_m]`, so
//!   `FLT_MAX` (already-forbidden) pools and zero / garbage pools are never
//!   touched. Every write re-validates the identity, the sanity fields and
//!   the live penalty first, so a pool the engine freed or reused is skipped.
//! * **No steady-state allocation.** The tracked-pool table is allocated
//!   once in [`UturnWriter::new`] with `cfg.max_pools` capacity and never
//!   grows; `register_pool`, `apply` and `restore_vanilla` do not touch the
//!   heap (`tests/no_alloc.rs` asserts this).
//! * **Clean unload.** [`UturnWriter::restore_vanilla`] writes the recorded
//!   vanilla value back into every pool that is still valid.

use crate::memory::{EngineMemory, EngineMemoryExt};

/// Live values closer than this to the target are not rewritten (metres).
const WRITE_EPSILON_M: f32 = 1e-3;

/// Build-specific `SC::cVehiclePathPool` field offsets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UturnLayout {
    /// Road graph pointer (`+0x04`).
    pub graph_ptr_offset: u32,
    /// Direction-0 extra-cost vector pointer (`+0x08`, cars:
    /// `cTransportVehicle + 0x84`).
    pub extra_ptr_0_offset: u32,
    /// Direction-1 extra-cost vector pointer (`+0x0c`, cars:
    /// `cTransportVehicle + 0x94`).
    pub extra_ptr_1_offset: u32,
    /// `NextHop` random jitter weight (`+0x74`, `f32`).
    pub jitter_offset: u32,
    /// U-turn surcharge (`+0x78`, `f32`, metres).
    pub uturn_penalty_offset: u32,
    /// Extra-cost scale (`+0x80`, `f32`).
    pub scale_offset: u32,
}

impl UturnLayout {
    /// EA App 10.3.6.0 layout verified in §21.
    pub const EA_10_3_6_0: Self = Self {
        graph_ptr_offset: 0x04,
        extra_ptr_0_offset: 0x08,
        extra_ptr_1_offset: 0x0c,
        jitter_offset: 0x74,
        uturn_penalty_offset: 0x78,
        scale_offset: 0x80,
    };
}

/// Controller tunables.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UturnConfig {
    /// Master switch. `false` (default) = never write. Note: `+0x78` only
    /// affects pedestrian `NextHop` pools (§25 `[V]`); cars use junction
    /// flags, so this does not change car U-turns.
    pub enabled: bool,
    /// U-turn surcharge to write (metres). Must be finite and `>= 0`, or
    /// [`UturnWriter::apply`] writes nothing.
    pub target_uturn_m: f32,
    /// Lowest vanilla penalty accepted at registration (metres).
    pub min_vanilla_uturn_m: f32,
    /// Highest vanilla penalty accepted at registration (metres). Keeps
    /// `FLT_MAX` pools (U-turns already forbidden) out.
    pub max_vanilla_uturn_m: f32,
    /// Tracked-pool capacity, allocated once in [`UturnWriter::new`].
    pub max_pools: usize,
}

impl Default for UturnConfig {
    fn default() -> Self {
        Self {
            // Opt-in until validated live.
            enabled: false,
            // Sandbox sweet spot: Twain U-turns -44..58 %, faster traffic.
            target_uturn_m: 60.0,
            min_vanilla_uturn_m: 0.1,
            max_vanilla_uturn_m: 10.0,
            max_pools: 512,
        }
    }
}

/// The identity fields a car pool must carry (fail-closed check).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PoolIdentity {
    /// Expected `+0x04` (`TransportView::graph`).
    pub graph_ptr: u32,
    /// Expected `+0x08` (`cTransportVehicle + 0x84`).
    pub extra_ptr_0: u32,
    /// Expected `+0x0c` (`cTransportVehicle + 0x94`).
    pub extra_ptr_1: u32,
}

/// What one [`UturnWriter::apply`] or [`UturnWriter::restore_vanilla`] did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UturnReport {
    /// Pools written with the target (apply).
    pub applied: u32,
    /// Pools skipped: unreadable, identity mismatch, insane `jitter` /
    /// `scale`, or the write failed.
    pub skipped_invalid: u32,
    /// Pools skipped because the live penalty is neither ours nor a vanilla
    /// value in range (for example the engine set `FLT_MAX`).
    pub skipped_range: u32,
    /// Pools written back to their recorded vanilla value (restore).
    pub restored: u32,
    /// Pools tracked at the time of the call.
    pub tracked: u32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct TrackedPool {
    addr: u32,
    vanilla_uturn_m: f32,
    /// Last value this controller wrote to `+0x78` (if any), so live config
    /// retunes (`60.0 -> 40.0`) and subsequent restores recognize our own write.
    last_written_m: Option<f32>,
}

/// The controller (one per city; owned by the main-thread session).
#[derive(Debug)]
pub struct UturnWriter {
    cfg: UturnConfig,
    layout: UturnLayout,
    /// Fixed-capacity table (never grows past its initial capacity).
    pools: Vec<TrackedPool>,
}

impl UturnWriter {
    /// New controller. This is the only allocation: `cfg.max_pools` slots.
    #[must_use]
    pub fn new(cfg: UturnConfig, layout: UturnLayout) -> Self {
        Self {
            cfg,
            layout,
            pools: Vec::with_capacity(cfg.max_pools),
        }
    }

    /// Configuration.
    #[must_use]
    pub fn config(&self) -> &UturnConfig {
        &self.cfg
    }

    /// Replaces the configuration. The table capacity is fixed at
    /// construction: a larger `max_pools` is capped at it, a smaller one only
    /// limits new registrations.
    pub fn set_config(&mut self, cfg: UturnConfig) {
        self.cfg = cfg;
    }

    /// Layout.
    #[must_use]
    pub fn layout(&self) -> &UturnLayout {
        &self.layout
    }

    /// Pools tracked.
    #[must_use]
    pub fn tracked_count(&self) -> usize {
        self.pools.len()
    }

    /// Recorded vanilla penalty of a tracked pool.
    #[must_use]
    pub fn tracked_vanilla(&self, pool_addr: u32) -> Option<f32> {
        self.pools
            .iter()
            .find(|p| p.addr == pool_addr)
            .map(|p| p.vanilla_uturn_m)
    }

    /// Forgets all tracked pools (city change), keeping the capacity.
    pub fn reset(&mut self) {
        self.pools.clear();
    }

    fn capacity_limit(&self) -> usize {
        self.cfg.max_pools.min(self.pools.capacity())
    }

    fn field(pool_addr: u32, offset: u32) -> Option<u32> {
        pool_addr.checked_add(offset)
    }

    /// Checks identity, `jitter` and `scale`. Returns the live penalty, or
    /// `None` if the pool is unreadable or fails any check.
    fn read_validated<M: EngineMemory>(
        &self,
        mem: &M,
        pool_addr: u32,
        expected: PoolIdentity,
    ) -> Option<f32> {
        let l = &self.layout;
        let read_u32 = |off| Self::field(pool_addr, off).and_then(|a| mem.read_pod::<u32>(a));
        let read_f32 = |off| Self::field(pool_addr, off).and_then(|a| mem.read_pod::<f32>(a));
        if pool_addr == 0
            || read_u32(l.graph_ptr_offset) != Some(expected.graph_ptr)
            || read_u32(l.extra_ptr_0_offset) != Some(expected.extra_ptr_0)
            || read_u32(l.extra_ptr_1_offset) != Some(expected.extra_ptr_1)
        {
            return None;
        }
        let jitter = read_f32(l.jitter_offset)?;
        let scale = read_f32(l.scale_offset)?;
        if !(jitter.is_finite() && jitter >= 0.0 && scale.is_finite() && scale > 0.0) {
            return None;
        }
        read_f32(l.uturn_penalty_offset)
    }

    fn in_vanilla_range(&self, v: f32) -> bool {
        v.is_finite() && v >= self.cfg.min_vanilla_uturn_m && v <= self.cfg.max_vanilla_uturn_m
    }

    fn target_ok(&self) -> bool {
        self.cfg.target_uturn_m.is_finite() && self.cfg.target_uturn_m >= 0.0
    }

    /// Starts tracking the car pool at `pool_addr` and records its vanilla
    /// U-turn penalty. Returns `false` (tracking nothing) when the pool fails
    /// validation, its penalty is outside the vanilla range, or the table is
    /// full. A pool that is already tracked keeps its recorded vanilla value;
    /// the call then returns whether its identity is still valid.
    /// Allocation-free.
    pub fn register_pool<M: EngineMemory>(
        &mut self,
        mem: &M,
        pool_addr: u32,
        expected: PoolIdentity,
    ) -> bool {
        let live = self.read_validated(mem, pool_addr, expected);
        if self.pools.iter().any(|p| p.addr == pool_addr) {
            return live.is_some();
        }
        let Some(vanilla) = live else {
            return false;
        };
        if !self.in_vanilla_range(vanilla) || self.pools.len() >= self.capacity_limit() {
            return false;
        }
        self.pools.push(TrackedPool {
            addr: pool_addr,
            vanilla_uturn_m: vanilla,
            last_written_m: None,
        });
        true
    }

    /// Writes `target_uturn_m` into every tracked pool that still validates.
    /// Does nothing when disabled or when the target is not finite and
    /// `>= 0`. A pool is written only if its live penalty is a vanilla value
    /// in range or a value this controller previously wrote, and it differs
    /// from the target by more than `1e-3`. Allocation-free.
    pub fn apply<M: EngineMemory>(&mut self, mem: &mut M, expected: PoolIdentity) -> UturnReport {
        let mut r = UturnReport {
            tracked: u32::try_from(self.pools.len()).unwrap_or(u32::MAX),
            ..UturnReport::default()
        };
        if !self.cfg.enabled || !self.target_ok() {
            return r;
        }
        let target = self.cfg.target_uturn_m;
        for i in 0..self.pools.len() {
            let Some(&pool) = self.pools.get(i) else {
                break;
            };
            let Some(live) = self.read_validated(mem, pool.addr, expected) else {
                r.skipped_invalid += 1;
                continue;
            };
            let near_target = live.is_finite() && (live - target).abs() <= WRITE_EPSILON_M;
            if near_target {
                self.pools[i].last_written_m = Some(target);
                continue;
            }
            let ours = pool
                .last_written_m
                .is_some_and(|w| live.is_finite() && (live - w).abs() <= WRITE_EPSILON_M);
            if !ours && !self.in_vanilla_range(live) {
                r.skipped_range += 1;
                continue;
            }
            let ok = Self::field(pool.addr, self.layout.uturn_penalty_offset)
                .is_some_and(|a| mem.write_pod(a, target));
            if ok {
                self.pools[i].last_written_m = Some(target);
                r.applied += 1;
            } else {
                r.skipped_invalid += 1;
            }
        }
        r
    }

    /// Kill-switch / unload restore: writes the recorded vanilla penalty back
    /// into every tracked pool that still validates and whose live value is
    /// ours (last written or near the current target) or a vanilla value in
    /// range. Pools are kept tracked, so a later [`Self::apply`] can re-arm.
    /// Allocation-free.
    pub fn restore_vanilla<M: EngineMemory>(
        &mut self,
        mem: &mut M,
        expected: PoolIdentity,
    ) -> UturnReport {
        let mut r = UturnReport {
            tracked: u32::try_from(self.pools.len()).unwrap_or(u32::MAX),
            ..UturnReport::default()
        };
        let target = self.cfg.target_uturn_m;
        for i in 0..self.pools.len() {
            let Some(&pool) = self.pools.get(i) else {
                break;
            };
            let Some(live) = self.read_validated(mem, pool.addr, expected) else {
                r.skipped_invalid += 1;
                continue;
            };
            if live.to_bits() == pool.vanilla_uturn_m.to_bits() {
                self.pools[i].last_written_m = None;
                continue;
            }
            let ours = live.is_finite()
                && ((live - target).abs() <= WRITE_EPSILON_M
                    || pool
                        .last_written_m
                        .is_some_and(|w| (live - w).abs() <= WRITE_EPSILON_M));
            if !ours && !self.in_vanilla_range(live) {
                r.skipped_range += 1;
                continue;
            }
            let ok = Self::field(pool.addr, self.layout.uturn_penalty_offset)
                .is_some_and(|a| mem.write_pod(a, pool.vanilla_uturn_m));
            if ok {
                self.pools[i].last_written_m = None;
                r.restored += 1;
            } else {
                r.skipped_invalid += 1;
            }
        }
        r
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::SparseMemory;

    const GRAPH: u32 = 0x0500_0000;
    const TV: u32 = 0x0600_0000;
    const ID: PoolIdentity = PoolIdentity {
        graph_ptr: GRAPH,
        extra_ptr_0: TV + 0x84,
        extra_ptr_1: TV + 0x94,
    };
    const POOL_SIZE: usize = 0x100;
    const L: UturnLayout = UturnLayout::EA_10_3_6_0;

    fn pool_addr(i: u32) -> u32 {
        0x1000_0000 + i * 0x1000
    }

    /// Maps a car pool with `uturn` at `+0x78`.
    fn map_pool(mem: &mut SparseMemory, addr: u32, uturn: f32) {
        mem.map_zeroed(addr, POOL_SIZE);
        mem.poke(addr, 0x00d2_6b3cu32);
        mem.poke(addr + L.graph_ptr_offset, ID.graph_ptr);
        mem.poke(addr + L.extra_ptr_0_offset, ID.extra_ptr_0);
        mem.poke(addr + L.extra_ptr_1_offset, ID.extra_ptr_1);
        mem.poke(addr + L.jitter_offset, 0.25f32);
        mem.poke(addr + L.uturn_penalty_offset, uturn);
        mem.poke(addr + L.scale_offset, 1.0f32);
    }

    fn uturn(mem: &SparseMemory, addr: u32) -> f32 {
        mem.read_pod::<f32>(addr + L.uturn_penalty_offset).unwrap()
    }

    fn enabled() -> UturnConfig {
        UturnConfig {
            enabled: true,
            ..UturnConfig::default()
        }
    }

    fn writer(cfg: UturnConfig) -> UturnWriter {
        UturnWriter::new(cfg, UturnLayout::EA_10_3_6_0)
    }

    #[test]
    fn layout_matches_verified_offsets() {
        assert_eq!(L.graph_ptr_offset, 0x04);
        assert_eq!(L.extra_ptr_0_offset, 0x08);
        assert_eq!(L.extra_ptr_1_offset, 0x0c);
        assert_eq!(L.jitter_offset, 0x74);
        assert_eq!(L.uturn_penalty_offset, 0x78);
        assert_eq!(L.scale_offset, 0x80);
    }

    #[test]
    fn defaults_are_opt_in_and_guarded() {
        let c = UturnConfig::default();
        assert!(!c.enabled);
        assert_eq!(c.target_uturn_m, 60.0);
        assert_eq!(c.min_vanilla_uturn_m, 0.1);
        assert_eq!(c.max_vanilla_uturn_m, 10.0);
        assert_eq!(c.max_pools, 512);
    }

    #[test]
    fn car_pool_apply_is_idempotent_and_restores() {
        let mut mem = SparseMemory::new();
        let a = pool_addr(0);
        map_pool(&mut mem, a, 2.0);
        let mut w = writer(enabled());
        assert!(w.register_pool(&mem, a, ID));
        assert_eq!(w.tracked_count(), 1);
        assert_eq!(w.tracked_vanilla(a), Some(2.0));

        let r = w.apply(&mut mem, ID);
        assert_eq!(
            r,
            UturnReport {
                applied: 1,
                tracked: 1,
                ..UturnReport::default()
            }
        );
        assert_eq!(uturn(&mem, a), 60.0);

        // Re-apply: already at target, nothing written.
        let r = w.apply(&mut mem, ID);
        assert_eq!((r.applied, r.skipped_invalid, r.skipped_range), (0, 0, 0));
        assert_eq!(uturn(&mem, a), 60.0);

        // Re-registering a tracked pool keeps the recorded vanilla value.
        assert!(w.register_pool(&mem, a, ID));
        assert_eq!(w.tracked_count(), 1);
        assert_eq!(w.tracked_vanilla(a), Some(2.0));

        let r = w.restore_vanilla(&mut mem, ID);
        assert_eq!(
            r,
            UturnReport {
                restored: 1,
                tracked: 1,
                ..UturnReport::default()
            }
        );
        assert_eq!(uturn(&mem, a), 2.0);
        // Restore is idempotent.
        assert_eq!(w.restore_vanilla(&mut mem, ID).restored, 0);
        assert_eq!(uturn(&mem, a), 2.0);
    }

    #[test]
    fn vanilla_overwrite_back_to_range_is_reapplied() {
        let mut mem = SparseMemory::new();
        let a = pool_addr(0);
        map_pool(&mut mem, a, 2.0);
        let mut w = writer(enabled());
        assert!(w.register_pool(&mem, a, ID));
        w.apply(&mut mem, ID);
        mem.poke(a + L.uturn_penalty_offset, 2.0f32);
        assert_eq!(w.apply(&mut mem, ID).applied, 1);
        assert_eq!(uturn(&mem, a), 60.0);
    }

    #[test]
    fn out_of_range_pools_are_rejected_and_never_touched() {
        let bad = [
            f32::MAX,
            0.0,
            f32::NAN,
            -2.0,
            0.05,
            10.5,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ];
        let mut mem = SparseMemory::new();
        let mut w = writer(enabled());
        for (i, &v) in (0u32..).zip(&bad) {
            let a = pool_addr(i);
            map_pool(&mut mem, a, v);
            assert!(!w.register_pool(&mem, a, ID), "accepted {v}");
        }
        assert_eq!(w.tracked_count(), 0);
        let r = w.apply(&mut mem, ID);
        assert_eq!(r, UturnReport::default());
        w.restore_vanilla(&mut mem, ID);
        for (i, &v) in (0u32..).zip(&bad) {
            assert_eq!(uturn(&mem, pool_addr(i)).to_bits(), v.to_bits());
        }
        // Range bounds are inclusive.
        let lo = pool_addr(100);
        let hi = pool_addr(101);
        map_pool(&mut mem, lo, 0.1);
        map_pool(&mut mem, hi, 10.0);
        assert!(w.register_pool(&mem, lo, ID));
        assert!(w.register_pool(&mem, hi, ID));
    }

    #[test]
    fn insane_jitter_or_scale_is_rejected() {
        let mut mem = SparseMemory::new();
        let mut w = writer(enabled());
        let cases: [(u32, f32); 6] = [
            (L.jitter_offset, -0.5),
            (L.jitter_offset, f32::NAN),
            (L.jitter_offset, f32::INFINITY),
            (L.scale_offset, 0.0),
            (L.scale_offset, -1.0),
            (L.scale_offset, f32::NAN),
        ];
        for (i, &(off, v)) in (0u32..).zip(&cases) {
            let a = pool_addr(i);
            map_pool(&mut mem, a, 2.0);
            mem.poke(a + off, v);
            assert!(!w.register_pool(&mem, a, ID), "case {i}");
        }
        assert!(!w.register_pool(&mem, 0, ID), "null pool");
        assert!(!w.register_pool(&mem, 0x7000_0000, ID), "unmapped pool");
        // Truncated pool: `+0x80` not readable.
        mem.map_zeroed(0x7100_0000, 0x7c);
        mem.poke(0x7100_0000 + L.graph_ptr_offset, ID.graph_ptr);
        mem.poke(0x7100_0000 + L.extra_ptr_0_offset, ID.extra_ptr_0);
        mem.poke(0x7100_0000 + L.extra_ptr_1_offset, ID.extra_ptr_1);
        mem.poke(0x7100_0000 + L.uturn_penalty_offset, 2.0f32);
        assert!(!w.register_pool(&mem, 0x7100_0000, ID));
        // Pool near the top of the address space: offsets must not wrap.
        assert!(!w.register_pool(&mem, u32::MAX - 0x10, ID));
        assert_eq!(w.tracked_count(), 0);
    }

    #[test]
    fn identity_mismatch_rejected_at_registration() {
        let mut mem = SparseMemory::new();
        let mut w = writer(enabled());
        let wrong = [
            PoolIdentity {
                graph_ptr: GRAPH + 4,
                ..ID
            },
            PoolIdentity {
                extra_ptr_0: ID.extra_ptr_0 + 4,
                ..ID
            },
            PoolIdentity {
                extra_ptr_1: ID.extra_ptr_1 + 4,
                ..ID
            },
        ];
        let a = pool_addr(0);
        map_pool(&mut mem, a, 2.0);
        for id in wrong {
            assert!(!w.register_pool(&mem, a, id), "{id:?}");
        }
        assert_eq!(w.tracked_count(), 0);
        // Non-car pool (extra pointers elsewhere) with the right expected id.
        let b = pool_addr(1);
        map_pool(&mut mem, b, 2.0);
        mem.poke(b + L.extra_ptr_0_offset, 0x0900_0000u32);
        assert!(!w.register_pool(&mem, b, ID));
        assert_eq!(uturn(&mem, a), 2.0);
        assert_eq!(uturn(&mem, b), 2.0);
    }

    #[test]
    fn identity_mismatch_mid_session_is_skipped() {
        for off in [
            L.graph_ptr_offset,
            L.extra_ptr_0_offset,
            L.extra_ptr_1_offset,
        ] {
            let mut mem = SparseMemory::new();
            let a = pool_addr(0);
            let b = pool_addr(1);
            map_pool(&mut mem, a, 2.0);
            map_pool(&mut mem, b, 2.0);
            let mut w = writer(enabled());
            assert!(w.register_pool(&mem, a, ID));
            assert!(w.register_pool(&mem, b, ID));

            // Pool `a` is freed and its memory reused before the first apply.
            mem.poke(a + off, 0xdead_beefu32);
            let r = w.apply(&mut mem, ID);
            assert_eq!(
                r,
                UturnReport {
                    applied: 1,
                    skipped_invalid: 1,
                    tracked: 2,
                    ..UturnReport::default()
                }
            );
            assert_eq!(uturn(&mem, a), 2.0, "reused pool never written");
            assert_eq!(uturn(&mem, b), 60.0);

            // Pool `b` is reused after our write: restore must not touch it.
            mem.poke(b + off, 0xdead_beefu32);
            let r = w.restore_vanilla(&mut mem, ID);
            assert_eq!((r.restored, r.skipped_invalid), (0, 2));
            assert_eq!(uturn(&mem, b), 60.0);
        }
    }

    #[test]
    fn foreign_live_value_is_left_alone() {
        let mut mem = SparseMemory::new();
        let a = pool_addr(0);
        map_pool(&mut mem, a, 2.0);
        let mut w = writer(enabled());
        assert!(w.register_pool(&mem, a, ID));
        // Engine turns U-turns off for this pool.
        mem.poke(a + L.uturn_penalty_offset, f32::MAX);
        let r = w.apply(&mut mem, ID);
        assert_eq!((r.applied, r.skipped_range), (0, 1));
        assert_eq!(uturn(&mem, a), f32::MAX);
        let r = w.restore_vanilla(&mut mem, ID);
        assert_eq!((r.restored, r.skipped_range), (0, 1));
        assert_eq!(uturn(&mem, a), f32::MAX);
    }

    #[test]
    fn disabled_or_bad_target_writes_nothing() {
        let mut mem = SparseMemory::new();
        let a = pool_addr(0);
        map_pool(&mut mem, a, 2.0);
        let mut w = writer(UturnConfig::default());
        assert!(w.register_pool(&mem, a, ID));
        let r = w.apply(&mut mem, ID);
        assert_eq!(
            r,
            UturnReport {
                tracked: 1,
                ..UturnReport::default()
            }
        );
        assert_eq!(uturn(&mem, a), 2.0);
        for t in [f32::NAN, f32::INFINITY, -1.0] {
            w.set_config(UturnConfig {
                target_uturn_m: t,
                ..enabled()
            });
            assert_eq!(w.apply(&mut mem, ID).applied, 0);
            assert_eq!(uturn(&mem, a), 2.0);
        }
        w.set_config(enabled());
        assert_eq!(w.apply(&mut mem, ID).applied, 1);
        assert_eq!(w.config().target_uturn_m, 60.0);
        assert_eq!(w.layout(), &UturnLayout::EA_10_3_6_0);
    }

    #[test]
    fn read_only_pool_counts_as_invalid() {
        let mut mem = SparseMemory::new();
        let a = pool_addr(0);
        let mut bytes = vec![0u8; POOL_SIZE];
        let put = |b: &mut [u8], off: u32, v: [u8; 4]| {
            b[off as usize..off as usize + 4].copy_from_slice(&v);
        };
        put(&mut bytes, L.graph_ptr_offset, ID.graph_ptr.to_le_bytes());
        put(
            &mut bytes,
            L.extra_ptr_0_offset,
            ID.extra_ptr_0.to_le_bytes(),
        );
        put(
            &mut bytes,
            L.extra_ptr_1_offset,
            ID.extra_ptr_1.to_le_bytes(),
        );
        put(&mut bytes, L.uturn_penalty_offset, 2.0f32.to_le_bytes());
        put(&mut bytes, L.scale_offset, 1.0f32.to_le_bytes());
        mem.map_readonly(a, bytes);
        let mut w = writer(enabled());
        assert!(w.register_pool(&mem, a, ID));
        let r = w.apply(&mut mem, ID);
        assert_eq!((r.applied, r.skipped_invalid), (0, 1));
        assert_eq!(uturn(&mem, a), 2.0);
    }

    #[test]
    fn capacity_bound_is_respected_without_reallocating() {
        let cfg = UturnConfig {
            max_pools: 4,
            ..enabled()
        };
        let mut mem = SparseMemory::new();
        for i in 0..8 {
            map_pool(&mut mem, pool_addr(i), 2.0);
        }
        let mut w = writer(cfg);
        let cap = w.pools.capacity();
        let ptr = w.pools.as_ptr();
        for i in 0..4 {
            assert!(w.register_pool(&mem, pool_addr(i), ID));
        }
        // Duplicates do not grow the table, even when full.
        assert!(w.register_pool(&mem, pool_addr(0), ID));
        for i in 4..8 {
            assert!(!w.register_pool(&mem, pool_addr(i), ID), "pool {i}");
        }
        assert_eq!(w.tracked_count(), 4);
        assert_eq!(w.pools.capacity(), cap);
        assert_eq!(w.pools.as_ptr(), ptr);

        // A larger max_pools set later is capped at the fixed capacity.
        w.set_config(UturnConfig {
            max_pools: 1024,
            ..cfg
        });
        assert_eq!(w.register_pool(&mem, pool_addr(4), ID), cap > 4);
        assert_eq!(w.pools.as_ptr(), ptr);
        w.set_config(cfg);

        let r = w.apply(&mut mem, ID);
        assert_eq!((r.applied, r.tracked), (4, 4));
        for i in 4..8 {
            assert_eq!(uturn(&mem, pool_addr(i)), 2.0, "untracked pool {i}");
        }
    }

    #[test]
    fn reset_clears_pools_and_keeps_capacity() {
        let mut mem = SparseMemory::new();
        for i in 0..3 {
            map_pool(&mut mem, pool_addr(i), 2.0);
        }
        let mut w = writer(enabled());
        for i in 0..3 {
            assert!(w.register_pool(&mem, pool_addr(i), ID));
        }
        let cap = w.pools.capacity();
        assert!(cap >= 512);
        w.reset();
        assert_eq!(w.tracked_count(), 0);
        assert_eq!(w.pools.capacity(), cap);
        assert_eq!(w.apply(&mut mem, ID), UturnReport::default());
        assert_eq!(uturn(&mem, pool_addr(0)), 2.0);
        assert!(w.register_pool(&mem, pool_addr(0), ID));
        assert_eq!(w.tracked_count(), 1);
    }

    #[test]
    fn live_target_retune_and_restore_work_cleanly() {
        let mut mem = SparseMemory::new();
        let a = pool_addr(0);
        map_pool(&mut mem, a, 2.0);
        let mut w = writer(enabled());
        assert!(w.register_pool(&mem, a, ID));
        assert_eq!(w.apply(&mut mem, ID).applied, 1);
        assert_eq!(uturn(&mem, a), 60.0);

        // Retuning target mid-session must update our previously written value.
        w.set_config(UturnConfig {
            target_uturn_m: 40.0,
            ..enabled()
        });
        assert_eq!(w.apply(&mut mem, ID).applied, 1);
        assert_eq!(uturn(&mem, a), 40.0);

        // Changing target again without applying must still restore cleanly.
        w.set_config(UturnConfig {
            target_uturn_m: 90.0,
            ..enabled()
        });
        assert_eq!(w.restore_vanilla(&mut mem, ID).restored, 1);
        assert_eq!(uturn(&mem, a), 2.0);
    }
}
