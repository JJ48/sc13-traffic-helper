//! §36.46 A: rule `predict` (SPEC_LEADER_PREDICT §2.4): the motion of a
//! leader that is not stepped yet in this pass (a junction-box car, stepped
//! in C′ #13 after every link car, or a car of a vector that comes later in
//! #12), computed at the follower's R1 from the leader's own agent fields,
//! which its car-following (A / A′) has already written.
//!
//! The recipe, in the spec's order:
//!
//! 1. the leader's agent by the pure find of the agent map `veh + 0x1d0`
//!    ([`crate::lookahead::find_agent`], never `0x728e30`); a miss, a bad
//!    pointer or a long chain is a wall;
//! 2. a wall by the leader's flags (§2.3): bits 5–7 (wait releases), 12 /
//!    13 (lane step), 17 (curve), 19 / 20 (lot entry), 22 (lot); a standing
//!    leader (`v == 0`, bits 0 and 2) is a wall too;
//! 3. a link leader the helper will itself help later (`select()` on its
//!    own fields, and a `transIdx` with a row): the bound of §4, `s_L(j) =
//!    j·h'·v0 − D·h'²·j(j+1)/2`, only when `v0 − D·h > 0.5`, else a wall.
//!    The bound is safe against the helped move only: it can be ahead of
//!    the coarse move `j·S/k` (which puts the whole step's braking on
//!    every piece), so in `count` (the game moves every car coarse) the
//!    counted predictions are those of `on`, not a claim about the game;
//! 4. any other leader moves as the game moves it: `v1 = 0x71db30(v, tgt,
//!    brake, accel, h)` ([`speed_update`], f32 in the listing's order); the
//!    snap (bit 0 and `v1 <= 0.5`) is a wall; `S = h·v1`;
//!    - a link leader: `S` if its next leg exists (`+0xa0 != -1`, §2.3
//!      #11), else a wall;
//!    - a box leader (bit 10): the travel on the FOLLOWER's axis (§3.2),
//!      the simple safe bound `S·min(1, min_i dF_i / dB_i)` over the
//!      segments of B's curve that B's own travel covers, clamped at the
//!      end of B's curve (a hand-over inside the step is not followed onto
//!      the exit link); tables that fail their checks are a wall;
//! 5. inside the step the leader's travel is `j·S'/k` after `j` small steps
//!    (one piece of lag, as the spec's model keeps it).
//!
//! Every function here is pure and allocation-free.

use super::{MAX_IDX, MAX_K, Select, f, select};

/// Agent offsets the prediction reads beyond [`f`] [V SPEC_LEADER_PREDICT
/// §2.1, §3, PSEUDO_CAR_STEP field table].
pub mod p {
    /// `+0x160`: the target speed A / A′ left.
    pub const TGT: u32 = 0x160;
    /// `+0x168`: the brake per step A / A′ left.
    pub const BRAKE: u32 = 0x168;
    /// `+0x134`: the 10-entry cumulative arc table of the car's junction
    /// curve (a box car's own; a link car's probe curve, Q15).
    pub const CURVE: u32 = 0x134;
    /// `+0x178`: the curve parameter (a box car's rear on its curve).
    pub const PARAM: u32 = 0x178;
    /// `+0xa0`: the next leg (`i16`; `-1`: the path ends at this link).
    pub const NEXT_LEG: u32 = 0xa0;
    /// Flag bit 10: in a junction box.
    pub const BIT_BOX: u32 = 1 << 10;
}

/// The leader flags that make it a wall (SPEC_LEADER_PREDICT §2.3 #3, #5,
/// #7, #8): bits 5, 6, 7, 12, 13, 17, 19, 20, 22.
pub const WALL_MASK: u32 = (7 << 5) | (3 << 12) | (1 << 17) | (1 << 19) | (1 << 20) | (1 << 22);

/// A table whose last entry is above this (m) is not a junction curve.
pub const MAX_CURVE: f32 = 1000.0;
/// The follower's probe curve must be within this factor of the leader's
/// own curve in length (the same junction movement; SPEC_LEADER_PREDICT
/// §3.2: a lateral offset changes a turn by a few per cent).
pub const CURVE_RATIO: f32 = 1.25;

/// Why the prediction is a wall (in [`WALL_NAMES`] order).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Wall {
    /// The key is not in the agent map.
    Absent = 0,
    /// The map words, a node pointer or the chain length are not usable.
    BadPtr,
    /// Bits 5–7: a wait release (no move, or a box entry with leftover 0).
    Wait,
    /// Bits 12 / 13: the lane step may shorten the move.
    Lane,
    /// Bit 17: a curve car (only `+0x178` moves).
    Curve,
    /// Bits 19 / 20: the lot entry may stop it.
    LotEntry,
    /// Bit 22: a lot car.
    Lot,
    /// `v == 0` with bits 0 and 2 (the standing start may start it).
    Standing,
    /// Bit 0 and `v1 <= 0.5`: the snap (no travel); §36.60: or an
    /// arrival-stop leader that the rule `arrive` helps (it may rest inside
    /// the step, and the game's snap then moves it by nothing).
    Snap,
    /// A link leader with no next leg (`+0xa0 == -1`).
    NoNextLeg,
    /// A box leader's curve table or parameter, or the follower's probe
    /// table, failed its checks.
    Table,
    /// A leader the helper will help with `v0 − D·h <= 0.5`.
    BoundLow,
    /// A non-finite or negative field (`v`, target, brake, accel, decel,
    /// `h`).
    Fields,
}

/// Wall reasons.
pub const WALLS: usize = 13;
/// Wall reason names.
pub const WALL_NAMES: [&str; WALLS] = [
    "find miss",
    "bad map or pointer",
    "wait bits 5-7",
    "lane change 12/13",
    "curve bit 17",
    "lot entry 19/20",
    "lot bit 22",
    "standing (v = 0, bits 0 and 2)",
    "snap (bit 0, v' <= 0.5)",
    "no next leg",
    "table not validated",
    "bound: v0 - D h <= 0.5",
    "bad fields",
];

/// How the leader is predicted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// A link car that the game moves (`0x71db30`).
    Link,
    /// A box car that the game moves; its travel on the follower's axis.
    Box,
    /// A link car the helper will itself help: the bound of §4.
    Bound,
}

/// A prediction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Prediction {
    /// The leader's travel after `j` small steps (`path[0] = 0`; indices
    /// `0..k`), on the follower's axis.
    pub path: [f32; MAX_K as usize],
    /// How.
    pub kind: Kind,
    /// The travel of the whole step (`S'`; the bound: `s_L(k)`).
    pub travel: f32,
    /// A box leader reaches the end of its curve inside the step (the
    /// travel is clamped there).
    pub handover: bool,
}

/// `0x71db30`'s speed update (SPEC_LEADER_PREDICT §2.1 [V]), single
/// precision in the listing's order: `v > tgt`: `max(tgt, v − brake)`;
/// `tgt > v`: `min(tgt, accel·h + v)` (`mulss a,h`, then `addss v`);
/// otherwise `v` (no store).
#[must_use]
pub fn speed_update(v: f32, tgt: f32, brake: f32, accel: f32, h: f32) -> f32 {
    if v > tgt {
        let w = v - brake;
        if tgt > w { tgt } else { w }
    } else if tgt > v {
        let w = accel * h + v;
        if w > tgt { tgt } else { w }
    } else {
        v
    }
}

/// `s_L(j) = j·h'·v0 − D·h'²·j(j+1)/2` at or above 0.
fn bound_at(v0: f32, decel: f32, hp: f32, j: u32) -> f32 {
    let jf = j as f32;
    let s = (jf * hp) * v0 - ((decel * hp) * hp) * (jf * (jf + 1.0) * 0.5);
    if s > 0.0 { s } else { 0.0 }
}

/// The bound of SPEC_LEADER_PREDICT §4 for a leader the helper will help:
/// `s_L(j) = j·h'·v0 − D·h'²·j(j+1)/2` after `j` small steps (every small
/// step brakes at most `D·h'`, `run`'s cap) for `j = 0..k` (the follower
/// reads `0..k-1`), and `s_L(k)`; `None` unless `v0 − D·h > 0.5` (no snap
/// and no game snap inside the step).
#[must_use]
#[allow(clippy::neg_cmp_op_on_partial_ord)] // NaN: None
pub fn bound(v0: f32, decel: f32, h: f32, k: u32) -> Option<([f32; MAX_K as usize], f32)> {
    let k = k.clamp(1, MAX_K);
    if !(v0 - decel * h > 0.5) || !v0.is_finite() || !(decel >= 0.0) || !decel.is_finite() {
        return None;
    }
    let hp = h / k as f32;
    let mut out = [0.0f32; MAX_K as usize];
    for (j, d) in (0u32..).zip(out.iter_mut()).take(k as usize).skip(1) {
        *d = bound_at(v0, decel, hp, j);
    }
    Some((out, bound_at(v0, decel, hp, k)))
}

/// `j·S'/k` after `j` small steps (`j = 0..k`; as `leader_path` spreads a
/// coarse mover's `S`).
#[must_use]
pub fn spread(s: f32, k: u32) -> [f32; MAX_K as usize] {
    let k = k.clamp(1, MAX_K);
    let mut out = [0.0f32; MAX_K as usize];
    for (j, d) in (0u32..).zip(out.iter_mut()).take(k as usize).skip(1) {
        *d = (s * j as f32) / k as f32;
    }
    out
}

/// §36.54 (`boxstep`): the whole travel `s` after every small step but the
/// first (`0, s, s, ..` for `j = 0..k`): what a link car on fine steps
/// sees of a box car that takes its whole coarse step on the first piece.
#[must_use]
pub fn early(s: f32, k: u32) -> [f32; MAX_K as usize] {
    let k = k.clamp(1, MAX_K);
    let mut out = [0.0f32; MAX_K as usize];
    for d in out.iter_mut().take(k as usize).skip(1) {
        *d = s;
    }
    out
}

/// A 10-entry cumulative arc table that passes the checks: finite, the
/// first entry `>= 0`, non-decreasing, the last in `(0, MAX_CURVE]`.
#[must_use]
pub fn table_ok(t: &[f32; 10]) -> bool {
    let mut lo = 0.0f32;
    for &x in t {
        if !x.is_finite() || x < lo {
            return false;
        }
        lo = x;
    }
    t[9] > 0.0 && t[9] <= MAX_CURVE
}

/// The travel on the follower's axis of a box leader that travels `ds` on
/// its own curve from parameter `u` (SPEC_LEADER_PREDICT §3.2, the simple
/// safe bound): its own travel clamped at the end of its curve, times
/// `min(1, min_i dF_i / dB_i)` over the segments `i` its own travel
/// touches (segments of zero length on B's table add no own travel and are
/// skipped). Returns `(travel, handover)`; `None`: a table or `u` failed
/// its checks, or the two tables differ in length by more than
/// [`CURVE_RATIO`].
#[must_use]
#[allow(clippy::neg_cmp_op_on_partial_ord)] // NaN: None
pub fn box_travel(tb: &[f32; 10], tf: &[f32; 10], u: f32, ds: f32) -> Option<(f32, bool)> {
    if !table_ok(tb) || !table_ok(tf) || !(0.0..=1.0).contains(&u) || !(ds >= 0.0) {
        return None;
    }
    if !(tf[9] <= tb[9] * CURVE_RATIO && tb[9] <= tf[9] * CURVE_RATIO) {
        return None;
    }
    let a0 = crate::delay_count::arc_at(u, &|i| tb[i]);
    let end = a0 + ds;
    let handover = end > tb[9];
    let a1 = if handover { tb[9] } else { end };
    let own = a1 - a0;
    if !(own > 0.0) {
        return Some((0.0, handover));
    }
    let mut ratio = 1.0f32;
    let mut lo = 0.0f32;
    let mut lo_f = 0.0f32;
    for i in 0..10 {
        let (hi, hi_f) = (tb[i], tf[i]);
        // Segment i covers own arcs [lo, hi]; touched if it meets [a0, a1].
        let db = hi - lo;
        if db > 0.0 && hi > a0 && lo < a1 {
            let r = (hi_f - lo_f) / db;
            if r < ratio {
                ratio = r;
            }
        }
        lo = hi;
        lo_f = hi_f;
    }
    let t = own * ratio;
    Some((if t > 0.0 { t } else { 0.0 }, handover))
}

/// §36.55 (`boxexact`): the share of a box leader's own travel that is
/// taken on the follower's axis when the follower's table cannot be used
/// (it is another junction's, or it failed its checks), and of the travel
/// past the end of the leader's curve onto the exit link. SPEC_LEADER_
/// PREDICT §3.2: on the same approach and exit leg the two curves differ
/// by the lane offsets, about 3 % on a turn [I]; "coarsest: 0.95". Q20
/// (image only, 2026-12-04): the look-ahead can return a leader one
/// approach lane over or bound for another exit lane, and on a tight turn
/// with the leader on the outside the true share is about 0.8 [I]. So
/// 0.8, and the mapped travel is kept inside `[BOX_SHARE, 1]` of the
/// leader's own travel.
pub const BOX_SHARE: f32 = 0.8;
/// §36.55: the follower's table is used for the mapping only when its
/// length is within this ratio of the leader's (Q20: the follower's
/// `+0x134` at its speed update can be a curve another routine built
/// after the probe, so a table of another length is not this junction's).
pub const CURVE_NEAR: f32 = 1.1;

/// The parameter of the arc `s` on a cumulative 10-entry table: the
/// inverse of `delay_count::arc_at` (segment `i` covers the parameters
/// `[i/10, (i+1)/10]` and the arcs `[t[i-1], t[i]]`, `t[-1] = 0`). `s`
/// at or below 0 (or NaN) gives 0; beyond the table 1.
#[must_use]
#[allow(clippy::neg_cmp_op_on_partial_ord)] // NaN: 0
pub fn param_of(s: f32, t: &[f32; 10]) -> f32 {
    if !(s > 0.0) {
        return 0.0;
    }
    let mut lo = 0.0f32;
    for (i, &hi) in t.iter().enumerate() {
        if s <= hi {
            let d = hi - lo;
            let f = if d > 0.0 { (s - lo) / d } else { 0.0 };
            return (i as f32 + f) * 0.1;
        }
        lo = hi;
    }
    1.0
}

/// §36.55 (`boxexact`): [`box_travel`] without its two losses. Returns
/// `(travel on the follower's axis, hand-over)`; `None`: the leader's own
/// table, `u` or `ds` failed its checks (a wall).
/// - Inside the leader's curve: the exact mapping of SPEC_LEADER_PREDICT
///   §3.2 when the follower's table passes its checks and its length is
///   within [`CURVE_NEAR`] of the leader's (`u' = param(arc_B(u) + own)`
///   on B's table, the travel `arc_F(u') − arc_F(u)` on F's), kept inside
///   `[BOX_SHARE, 1]` of the leader's own travel (Q20: a table of a
///   similar length need not be this junction's); otherwise
///   [`BOX_SHARE`] of the leader's own travel.
/// - Past the end of the curve (a hand-over inside the step): the
///   leftover goes on along the exit leg, [`BOX_SHARE`] of it (the exit
///   lanes' start parameters can differ, §3.2), instead of being cut.
#[must_use]
#[allow(clippy::neg_cmp_op_on_partial_ord)] // NaN: None
pub fn box_travel2(tb: &[f32; 10], tf: &[f32; 10], u: f32, ds: f32) -> Option<(f32, bool)> {
    if !table_ok(tb) || !(0.0..=1.0).contains(&u) || !(ds >= 0.0) || !ds.is_finite() {
        return None;
    }
    let a0 = crate::delay_count::arc_at(u, &|i| tb[i]);
    let end = a0 + ds;
    let handover = end > tb[9];
    let a1 = if handover { tb[9] } else { end };
    let own = a1 - a0;
    let left = if handover { end - tb[9] } else { 0.0 };
    let mut t = 0.0f32;
    if own > 0.0 {
        let same = table_ok(tf) && tf[9] <= tb[9] * CURVE_NEAR && tb[9] <= tf[9] * CURVE_NEAR;
        let floor = own * BOX_SHARE;
        t = if same {
            let u1 = if handover { 1.0 } else { param_of(a1, tb) };
            let on_f = crate::delay_count::arc_at(u1, &|i| tf[i])
                - crate::delay_count::arc_at(u, &|i| tf[i]);
            // NaN and anything below the floor: the floor; above the
            // leader's own travel: the own travel.
            if on_f > own {
                own
            } else if on_f > floor {
                on_f
            } else {
                floor
            }
        } else {
            floor
        };
    }
    if left > 0.0 {
        t += left * BOX_SHARE;
    }
    Some((if t > 0.0 && t.is_finite() { t } else { 0.0 }, handover))
}

/// The prediction of the leader `idx` of the follower `fa` (SPEC_LEADER_
/// PREDICT §2.4) for a step of `h` in `k` small steps: `rd` reads the game
/// (raw in the live body), `veh` holds the agent map.
///
/// # Errors
/// The wall and its reason.
#[allow(clippy::neg_cmp_op_on_partial_ord)] // NaN fields: a wall
pub fn predict(
    rd: &impl Fn(u32) -> u32,
    veh: u32,
    fa: u32,
    idx: u32,
    h: f32,
    k: u32,
) -> Result<Prediction, Wall> {
    predict_with(rd, veh, fa, idx, h, k, false, false)
}

/// [`predict`] with `box2`: §36.55 (`boxexact`), a box leader's travel by
/// [`box_travel2`] instead of [`box_travel`]; with `arrive` (§36.60
/// [`super::RULE_ARRIVE`]), a link leader the rule will help is a wall
/// ([`Wall::Snap`]): it may come to rest inside the step, and its hand-off
/// to the game's snap moves it by nothing.
///
/// # Errors
/// The wall and its reason.
#[allow(clippy::neg_cmp_op_on_partial_ord, clippy::too_many_arguments)] // NaN fields: a wall
pub fn predict_with(
    rd: &impl Fn(u32) -> u32,
    veh: u32,
    fa: u32,
    idx: u32,
    h: f32,
    k: u32,
    box2: bool,
    arrive: bool,
) -> Result<Prediction, Wall> {
    use crate::lookahead::{Miss, find_agent};
    let la = find_agent(rd, veh, idx).map_err(|e| match e {
        Miss::Absent => Wall::Absent,
        Miss::Map | Miss::Node | Miss::Chain => Wall::BadPtr,
    })?;
    if !crate::delay_count::plausible(la) {
        return Err(Wall::BadPtr);
    }
    let fl = rd(la.wrapping_add(f::FLAGS));
    if fl & WALL_MASK != 0 {
        return Err(match fl {
            x if x & (7 << 5) != 0 => Wall::Wait,
            x if x & (3 << 12) != 0 => Wall::Lane,
            x if x & (1 << 17) != 0 => Wall::Curve,
            x if x & (3 << 19) != 0 => Wall::LotEntry,
            _ => Wall::Lot,
        });
    }
    let rf = |o: u32| f32::from_bits(rd(la.wrapping_add(o)));
    let v_bits = rd(la.wrapping_add(f::V));
    if v_bits & 0x7FFF_FFFF == 0 && fl & (f::BIT_STOP | f::BIT_LEADER) == 5 {
        return Err(Wall::Standing);
    }
    let (v, tgt, brake, accel, decel) = (
        f32::from_bits(v_bits),
        rf(p::TGT),
        rf(p::BRAKE),
        rf(f::ACCEL),
        rf(f::DECEL),
    );
    let fields_ok = [v, tgt, brake, accel, decel, h]
        .iter()
        .all(|x| x.is_finite())
        && v >= 0.0
        && h > 0.0;
    if !fields_ok {
        return Err(Wall::Fields);
    }
    let k = k.clamp(1, MAX_K);
    let is_box = fl & p::BIT_BOX != 0;
    // §36.60: an arrival-stop leader the rule helps may rest inside the
    // step with no travel (the game's snap comes before its move).
    if arrive
        && !is_box
        && idx < MAX_IDX
        && super::arrive::arrival(fl, v_bits)
        && super::arrive::check(fl, rd(la.wrapping_add(f::GAP)), rd(la.wrapping_add(f::RES)))
            .is_ok()
    {
        return Err(Wall::Snap);
    }
    // The bound only for a leader the helper does help: a link car that
    // `select()` takes and that has a row (`transIdx < MAX_IDX`; R1 leaves
    // any other car to the game). The bound can be ahead of the coarse
    // move (`j·S/k` puts the step's braking on every piece), so a leader
    // the game moves gets its coarse move.
    if !is_box
        && idx < MAX_IDX
        && matches!(
            select(fl, v_bits, rd(la.wrapping_add(f::GAP))),
            Select::Bind(_)
        )
    {
        let (path, travel) = bound(v, decel, h, k).ok_or(Wall::BoundLow)?;
        return Ok(Prediction {
            path,
            kind: Kind::Bound,
            travel,
            handover: false,
        });
    }
    let v1 = speed_update(v, tgt, brake, accel, h);
    if fl & f::BIT_STOP != 0 && v1 <= 0.5 {
        return Err(Wall::Snap);
    }
    if !(v1 >= 0.0) || !v1.is_finite() {
        return Err(Wall::Fields);
    }
    let s = h * v1;
    if is_box {
        let tbl = |a: u32| -> [f32; 10] {
            core::array::from_fn(|i| f32::from_bits(rd(a.wrapping_add(p::CURVE + 4 * i as u32))))
        };
        let (tb, tf, u) = (tbl(la), tbl(fa), rf(p::PARAM));
        let (t, handover) = if box2 {
            box_travel2(&tb, &tf, u, s)
        } else {
            box_travel(&tb, &tf, u, s)
        }
        .ok_or(Wall::Table)?;
        return Ok(Prediction {
            path: spread(t, k),
            kind: Kind::Box,
            travel: t,
            handover,
        });
    }
    if rd(la.wrapping_add(p::NEXT_LEG)) as u16 == 0xFFFF {
        return Err(Wall::NoNextLeg);
    }
    Ok(Prediction {
        path: spread(s, k),
        kind: Kind::Link,
        travel: s,
        handover: false,
    })
}

#[cfg(test)]
mod tests;
