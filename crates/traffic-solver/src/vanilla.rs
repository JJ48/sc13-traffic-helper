//! Bit-exact models of vanilla GlassBox routing decisions.
//!
//! These reproduce, instruction for instruction, the two per-agent routing
//! decisions in retail `SimCity.exe` EA App 10.3.6.0 (profile
//! `ea-app-10.3.6.0-cl997255`), as disassembled from live memory and verified
//! against live captures (see `tools/windows-phase0/PHASE1_FINDINGS.md`):
//!
//! * [`select_turn`]: `GB::cPathRouteInfo` binary branch choice at
//!   `0xc2c980` (`__thiscall`, `ret 0xC`, `(index, x, mask) -> 0/1`).
//! * [`dir_decide`]: `SC::cVehiclePathPool` direction choice at `0x89ee20`.
//!
//! The game computes in SSE single precision (`movss`/`mulss`/`comiss`), so
//! every step here is an `f32` operation in the same order, and every
//! comparison keeps the game's unordered (NaN) behaviour. Rust targets SSE2 on
//! both `i686-pc-windows-msvc` and `x86_64`, so results match bit for bit.
//!
//! The shadow model needs these to replay recorded vanilla decisions exactly;
//! Phase 2 tunables (`jitter_weight`, the U-turn penalty) change their inputs.

use std::cmp::Ordering;

/// Multiplier of the per-pool LCG stored at `[cPathRouteInfo + 0x68]`.
pub const RNG_MUL: u32 = 0x278D_DE6D;
/// Seed every pool's LCG starts from.
pub const RNG_SEED: u32 = 0xDEAD_BEEF;
/// `2^-31` (`0x30000000` at `0xd677ac`): scales the signed state to `[-1, 1)`.
pub const RNG_SCALE: f32 = f32::from_bits(0x3000_0000);
/// `0.1f` (`0x3dcccccd` at `0xd851a8`) added to the jitter weight to form the
/// fallback cost floor.
pub const FALLBACK_FLOOR_BIAS: f32 = f32::from_bits(0x3DCC_CCCD);

/// Per-pool linear congruential generator at `[cPathRouteInfo + 0x68]`.
///
/// Shared by [`select_turn`]'s fallback and the vehicle next-hop choice at
/// `0xc2c7a0`, so a shadow model must advance it for both.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PoolRng {
    state: u32,
}

impl Default for PoolRng {
    fn default() -> Self {
        Self::new(RNG_SEED)
    }
}

impl PoolRng {
    /// A generator at the given raw state.
    #[must_use]
    pub const fn new(state: u32) -> Self {
        Self { state }
    }

    /// The raw state (as stored in game memory).
    #[must_use]
    pub const fn state(self) -> u32 {
        self.state
    }

    /// Returns the next jitter sample in `[-1, 1)` and advances the state:
    /// `cvtsi2ss` of the signed state times `2^-31`, then `state *= RNG_MUL`.
    pub fn next_unit(&mut self) -> f32 {
        #[allow(clippy::cast_possible_wrap)]
        let signed = self.state as i32;
        #[allow(clippy::cast_precision_loss)]
        let u = signed as f32 * RNG_SCALE;
        self.state = self.state.wrapping_mul(RNG_MUL);
        u
    }
}

/// Inputs of [`select_turn`]'s fallback path (`0xc2cb11..0xc2cbfb`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TurnFallbackInputs {
    /// `(*[this+0xc])[index]`: weight of the "low" branch.
    pub w0: f32,
    /// `(*[this+0x8])[index]`: weight of the "high" branch.
    pub w1: f32,
    /// `[this+0x80]`: cost scale shared with the field propagation.
    pub cost_scale: f32,
    /// `[this+0x74]`: jitter weight (vanilla default `1.0`).
    pub jitter_weight: f32,
    /// Cost-field value of the first link end (`slot0`, float at `+8`).
    pub v0: f32,
    /// Cost-field value of the second link end (`slot1`, float at `+8`).
    pub v1: f32,
}

/// Which code path produced a [`select_turn`] decision.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TurnPath {
    /// Nearest-key lookup in the per-index table (no RNG).
    Table,
    /// Cost comparison plus RNG jitter (table empty or fully masked).
    Fallback,
}

/// `maxss`-style select used by the game (`comiss a, b; ja a; else b`): picks
/// `a` only when `a > b` is ordered-true, otherwise `b` (including NaN).
#[inline]
fn select_greater(a: f32, b: f32) -> f32 {
    if a > b { a } else { b }
}

/// Table path of `0xc2c980`: nearest key to `x`, skipping masked items.
///
/// Returns `None` when no item qualifies (the game then runs the fallback).
/// `best` starts at `f32::MAX`; an item wins only on a strict `best > d`, so
/// the first of equal distances wins. The result is `0` when the winning key
/// is greater than `x`, otherwise `1`.
#[must_use]
pub fn select_turn_table(keys: &[f32], mask: Option<&[i32]>, x: f32) -> Option<u32> {
    let mut best = f32::MAX;
    let mut choice = None;
    for (i, &key) in keys.iter().enumerate() {
        let d = (key - x).abs();
        // `comiss best, d; jbe skip`: anything but an ordered `best > d` skips,
        // including NaN (`partial_cmp` is `None`).
        if best.partial_cmp(&d) != Some(Ordering::Greater) {
            continue;
        }
        if let Some(mask) = mask {
            // `cmp [mask + i*4], 0; jle skip`; a short mask means "not allowed".
            if mask.get(i).is_none_or(|&m| m <= 0) {
                continue;
            }
        }
        best = d;
        // `comiss key, x; jbe -> 1`: unordered also yields 1.
        choice = Some(if key > x { 0 } else { 1 });
    }
    choice
}

/// Fallback path of `0xc2c980`: cost comparison with RNG jitter.
///
/// Always consumes exactly one RNG step.
pub fn select_turn_fallback(inputs: &TurnFallbackInputs, x: f32, rng: &mut PoolRng) -> u32 {
    let floor = inputs.jitter_weight + FALLBACK_FLOOR_BIAS;
    let a = select_greater(inputs.w0 * inputs.cost_scale * x, floor);
    let b = select_greater((1.0 - x) * inputs.w1 * inputs.cost_scale, floor);
    let lhs = a + inputs.v0;
    let u = rng.next_unit();
    let rhs = b + inputs.v1;
    let score = (lhs - rhs) + inputs.jitter_weight * u;
    // `comiss 0, score; jbe -> 0`: only an ordered `score < 0` returns 1.
    if 0.0 > score { 1 } else { 0 }
}

/// Full model of `GB::cPathRouteInfo` `0xc2c980` (branch choice at a split).
///
/// `entry_count` is the per-index table header (`[this+0x20] + index*20`);
/// the table path runs only when it is positive. When the fallback is needed
/// but `fallback` is `None`, returns `None` (inputs were not captured).
pub fn select_turn(
    entry_count: i32,
    keys: &[f32],
    mask: Option<&[i32]>,
    x: f32,
    fallback: Option<&TurnFallbackInputs>,
    rng: &mut PoolRng,
) -> Option<(u32, TurnPath)> {
    if entry_count > 0
        && let Some(choice) = select_turn_table(keys, mask, x)
    {
        return Some((choice, TurnPath::Table));
    }
    let inputs = fallback?;
    Some((select_turn_fallback(inputs, x, rng), TurnPath::Fallback))
}

/// Model of `SC::cVehiclePathPool` `0x89ee20` (direction choice at a node).
///
/// If the node's forced flag (`(*[this+0xec])[node*2+1]`) is set, returns the
/// pool's forced direction (`[this+0x100]`). Otherwise compares the two
/// directional cost fields (`+0xcc` / `+0xdc`, 16-byte slots, float at `+8`):
/// `0` when `f1 > f0`, `1` when `f0 > f1`, else `2` (tie or NaN).
#[must_use]
pub fn dir_decide(forced: Option<u32>, f0: f32, f1: f32) -> u32 {
    if let Some(dir) = forced {
        return dir;
    }
    if f1 > f0 {
        0
    } else if f0 > f1 {
        1
    } else {
        2
    }
}

/// Pool parameters for [`next_hop`] (`SC::cPathPool::NextHop`, `0xc2c7a0`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NextHopParams {
    /// `[this+0x74]`: jitter weight (vanilla default `1.0`).
    pub jitter_weight: f32,
    /// `[this+0x78]`: U-turn penalty added when `candidate_link == current_link`
    /// (vanilla default `2.0`).
    pub uturn_penalty: f32,
    /// `[this+0x80]`: link-weight scale (vanilla `1.0`, or `0.005` in 7 pools).
    pub cost_scale: f32,
}

impl Default for NextHopParams {
    fn default() -> Self {
        Self {
            jitter_weight: 1.0,
            uturn_penalty: 2.0,
            cost_scale: 1.0,
        }
    }
}

/// One incident half-edge candidate inspected by [`next_hop`] around the
/// departure node of `(current_link, current_dir)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NextHopCandidate {
    /// Half-edge id (`link2 * 2 | e2`).
    pub half_edge: i32,
    /// Whether `road_type` is set in the pool's 256-bit class mask (`+0x38`).
    pub in_mask: bool,
    /// `g` cost at the opposite endpoint of `half_edge` (`[slots + next*16 + 8]`).
    pub g_next: f32,
    /// Destination count at `[dest + link2*20]` (`0` = not a destination link,
    /// so link weight `w * cost_scale` is added).
    pub dest_count: u32,
    /// Directional per-link weight `(*[pool + 8 + e2*4])[link2]`.
    pub weight: f32,
}

/// Model of `SC::cPathPool::NextHop` (`0xc2c7a0`, `int __thiscall(pool, link, dir)`).
///
/// Walks the incident half-edges around `links[link*7 + (dir ^ 1)]`, skipping
/// any candidate whose `in_mask` is `false`. For each admitted candidate:
///
/// ```text
/// cost = g_next
///      + (if dest_count == 0 { weight * cost_scale } else { 0.0 })
///      + rng.next_unit() * jitter_weight
///      + (if (half_edge >> 1) == current_link { uturn_penalty } else { 0.0 })
/// ```
///
/// Returns the minimum-cost `half_edge` (`best > cost` strict ordered check,
/// matching SSE `comiss`), or `-1` when no candidate is admitted.
pub fn next_hop(
    current_link: i32,
    params: &NextHopParams,
    candidates: &[NextHopCandidate],
    rng: &mut PoolRng,
) -> i32 {
    let mut best_cost = f32::MAX;
    let mut best_he = -1i32;
    for c in candidates {
        if !c.in_mask {
            continue;
        }
        let link2 = c.half_edge >> 1;
        let mut cost = c.g_next;
        if c.dest_count == 0 {
            cost += c.weight * params.cost_scale;
        }
        cost += rng.next_unit() * params.jitter_weight;
        if link2 == current_link {
            cost += params.uturn_penalty;
        }
        if best_cost.partial_cmp(&cost) == Some(Ordering::Greater) {
            best_cost = cost;
            best_he = c.half_edge;
        }
    }
    best_he
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rng_steps_from_seed() {
        let mut rng = PoolRng::default();
        assert_eq!(rng.state(), RNG_SEED);
        let u = rng.next_unit();
        assert_eq!(rng.state(), RNG_SEED.wrapping_mul(RNG_MUL));
        // 0xDEADBEEF as i32 is negative, so the first sample is negative.
        assert!((-1.0..0.0).contains(&u));
    }

    #[test]
    fn table_picks_nearest_and_side() {
        assert_eq!(select_turn_table(&[0.2, 0.8], None, 0.75), Some(0));
        assert_eq!(select_turn_table(&[0.2, 0.8], None, 0.25), Some(1));
        // Masked nearest item falls back to the next nearest.
        assert_eq!(select_turn_table(&[0.2, 0.8], Some(&[1, 0]), 0.75), Some(1));
        assert_eq!(select_turn_table(&[0.2, 0.8], Some(&[0, 0]), 0.75), None);
        // Ties keep the first item.
        assert_eq!(select_turn_table(&[0.4, 0.6], None, 0.5), Some(1));
    }

    #[test]
    fn select_turn_uses_rng_only_on_fallback() {
        let fb = TurnFallbackInputs {
            w0: 1.0,
            w1: 1.0,
            cost_scale: 1.0,
            jitter_weight: 1.0,
            v0: 0.0,
            v1: 0.0,
        };
        let mut rng = PoolRng::default();
        let (_, path) =
            select_turn(1, &[0.5], None, 0.4, Some(&fb), &mut rng).unwrap_or((9, TurnPath::Table));
        assert_eq!(path, TurnPath::Table);
        assert_eq!(rng.state(), RNG_SEED);
        let r = select_turn(0, &[], None, 0.4, Some(&fb), &mut rng);
        assert!(matches!(r, Some((_, TurnPath::Fallback))));
        assert_ne!(rng.state(), RNG_SEED);
        assert_eq!(select_turn(0, &[], None, 0.4, None, &mut rng), None);
    }

    #[test]
    fn dir_decide_cases() {
        assert_eq!(dir_decide(Some(7), 0.0, 1.0), 7);
        assert_eq!(dir_decide(None, 1.0, 2.0), 0);
        assert_eq!(dir_decide(None, 2.0, 1.0), 1);
        assert_eq!(dir_decide(None, 1.0, 1.0), 2);
        assert_eq!(dir_decide(None, f32::NAN, 1.0), 2);
    }

    #[test]
    fn next_hop_picks_lowest_cost_and_penalises_uturn() {
        let params = NextHopParams {
            jitter_weight: 0.0,
            uturn_penalty: 50.0,
            cost_scale: 1.0,
        };
        let cands = [
            // Excluded by class mask (must not consume RNG or win even with g=0).
            NextHopCandidate {
                half_edge: 10,
                in_mask: false,
                g_next: 0.0,
                dest_count: 1,
                weight: 0.0,
            },
            // U-turn on current_link = 2: g=10 + w=5 + uturn=50 = 65.
            NextHopCandidate {
                half_edge: 4,
                in_mask: true,
                g_next: 10.0,
                dest_count: 0,
                weight: 5.0,
            },
            // Forward link 7: g=20 + w=15 = 35 -> wins.
            NextHopCandidate {
                half_edge: 15,
                in_mask: true,
                g_next: 20.0,
                dest_count: 0,
                weight: 15.0,
            },
        ];
        let mut rng = PoolRng::default();
        assert_eq!(next_hop(2, &params, &cands, &mut rng), 15);
        // Exactly two admitted candidates advanced RNG twice.
        let mut expected_rng = PoolRng::default();
        let _ = expected_rng.next_unit();
        let _ = expected_rng.next_unit();
        assert_eq!(rng.state(), expected_rng.state());

        // Destination link (dest_count > 0) omits weight * cost_scale.
        let dest_cands = [
            NextHopCandidate {
                half_edge: 6,
                in_mask: true,
                g_next: 10.0,
                dest_count: 1,
                weight: 1000.0,
            },
            NextHopCandidate {
                half_edge: 8,
                in_mask: true,
                g_next: 12.0,
                dest_count: 0,
                weight: 5.0,
            },
        ];
        assert_eq!(next_hop(99, &params, &dest_cands, &mut rng), 6);

        // No admitted candidates -> -1 without advancing RNG.
        let before = rng.state();
        assert_eq!(next_hop(99, &params, &cands[..1], &mut rng), -1);
        assert_eq!(rng.state(), before);
    }
}
