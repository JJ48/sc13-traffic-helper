//! §36.26 the lean swap bodies' decisions (portable, allocation-free).
//!
//! One specialised, inlined function per lean body: [`curve`] (agent from
//! the call's argument 2) and [`stopline`] (agent from the game's find; both
//! stop-line readers). Each makes exactly the decision of
//! [`super::evaluate_gated`] for its reader with the live settings and
//! group mode, in the same order of side effects (entry → index → group
//! gate → agent (find) → bit 4 → trip record → rewrite), and counts like
//! the full stub plus [`super::record`]: one `Calls0` increment and one
//! outcome increment per call, plus the reduction sum and maximum for a
//! swap. The old-against-new equivalence is tested over the grids and edge
//! cases of `horizon::tests`.
//!
//! What makes them shorter, without changing a decision bit:
//!
//! - the settings are read from [`HorizonState`] once each, where they are
//!   needed (no [`super::Settings`] / [`super::Mode`] copy, no `Reader`
//!   dispatch, no [`super::Decision`] / `Option<Skip>` round trip);
//! - the guard "finite and `|x| <= 1e6`" of a field is one integer compare
//!   on its bits ([`field_ok`]: NaN and the infinities have larger bit
//!   patterns than `1e6`), and the eight fields are checked by one
//!   branch-free OR ([`fields_ok`]; the i686 build vectorises it into two
//!   `pand` / `pcmpgtd` pairs); `h_r` finite is implied by `0 < h_r <= h`
//!   with `h` finite, and `h > 0` by `h >= h_r > 0`, so both are dropped
//!   (the result is `Guard` either way);
//! - `((invDecel*v)*v)*0.5` is computed once and used for the self-test and
//!   for `H'` (the same single-precision operations in the same order);
//! - `transIdx` is checked with one unsigned compare (`>= 16,384`); only a
//!   failing index tells `Removed` from `BadIndex`;
//! - a pointer check is one rotate and one compare ([`ptr_ok_lean`]);
//! - after the input guards `H'` is always finite and, once `step_r <=
//!   step` holds, never above `H` (see [`rewrite_lean`]), so those two
//!   checks of [`super::rewrite`] are dropped;
//! - the millimetres of a reduction take one truncation when they fit in
//!   31 bits ([`to_mm_lean`]; the saturation of [`super::to_mm`] otherwise).

use core::sync::atomic::Ordering;

use super::{
    FACTS, HorizonCell, HorizonCells, HorizonState, Inputs, MAX_BUCKETS, MAX_FIELD, MAX_H, MAX_IDX,
    MAX_PTR, MIN_PTR, Reader, step_term, to_mm,
};

/// The bits of [`MAX_FIELD`] (`1e6`).
pub const FIELD_MAX_BITS: u32 = MAX_FIELD.to_bits();
const _: () = assert!(FIELD_MAX_BITS == 0x4974_2400);
/// Everything but the sign bit.
const ABS: u32 = 0x7FFF_FFFF;

/// `x` finite and `|x| <= 1e6` (the field guard of [`super::rewrite`]) as
/// one integer compare: for a positive finite bound the order of the
/// magnitude bits is the order of the magnitudes, and NaN and the
/// infinities have larger bit patterns than any finite value.
#[inline(always)]
#[must_use]
pub fn field_ok(x: f32) -> bool {
    x.to_bits() & ABS <= FIELD_MAX_BITS
}

/// [`field_ok`] of all eight inputs, branch-free (one OR of eight
/// compares; `h` is included: its guard is implied by `h <= 0.1` and
/// `h >= h_r > 0`, so including it changes nothing).
#[inline(always)]
#[must_use]
pub fn fields_ok(x: &Inputs) -> bool {
    let b = [
        x.h.to_bits(),
        x.horizon.to_bits(),
        x.v.to_bits(),
        x.accel.to_bits(),
        x.vmax.to_bits(),
        x.inv_decel.to_bits(),
        x.g.to_bits(),
        x.length.to_bits(),
    ];
    let mut bad = 0u32;
    for v in b {
        bad |= u32::from(v & ABS > FIELD_MAX_BITS);
    }
    bad == 0
}

/// [`super::ptr_ok`] (`MIN_PTR <= p < MAX_PTR`, 4-aligned) as one rotate
/// and one compare: `MIN_PTR` is 4-aligned, so `p − MIN_PTR` has the low
/// bits of `p`; rotated right by 2 they become the top bits, which makes
/// any unaligned value at least `2^30`, above `(MAX_PTR − MIN_PTR) / 4`.
#[inline(always)]
#[must_use]
pub const fn ptr_ok_lean(p: u32) -> bool {
    p.wrapping_sub(MIN_PTR).rotate_right(2) < (MAX_PTR - MIN_PTR) / 4
}
const _: () = assert!(MIN_PTR.is_multiple_of(4) && (MAX_PTR - MIN_PTR).is_multiple_of(4));
const _: () = assert!((MAX_PTR - MIN_PTR) / 4 < 1 << 30);

/// [`super::to_mm`] of a reduction `x` that is `+0`, `−0` or positive
/// (never NaN or negative: `H' <= H`): `x·1000 + 0.5` truncated, with one
/// truncation when that is below `2^31` (`±0` gives `0.5`, so 0), the
/// saturating conversion of [`super::to_mm`] otherwise.
#[inline(always)]
#[must_use]
pub fn to_mm_lean(x: f32) -> u32 {
    let y = x * 1000.0 + 0.5;
    if y < 2_147_483_648.0 {
        // SAFETY: `0.5 <= y < 2^31` (x is ±0 or positive, never NaN), so
        // the truncation fits an `i32` and is not negative.
        unsafe { y.to_int_unchecked::<i32>() }.cast_unsigned()
    } else {
        to_mm(x)
    }
}

/// [`super::record_rewritten`] for a lean swap (`reduction` = `H − H'`:
/// `±0` or positive): `Rewritten`, the sum in mm with the carry, the
/// maximum.
#[inline(always)]
pub fn record_swap(cells: &HorizonCells, reduction: f32) {
    use HorizonCell as C;
    cells.bump(C::Rewritten);
    let mm = to_mm_lean(reduction);
    let lo = &cells.cells[C::ReducedMmLo as usize];
    let n = lo.load(Ordering::Relaxed).wrapping_add(mm);
    lo.store(n, Ordering::Relaxed);
    if n < mm {
        cells.bump(C::ReducedMmHi);
    }
    let r = if reduction > 0.0 {
        reduction.to_bits()
    } else {
        0
    };
    let m = &cells.cells[C::MaxReduction as usize];
    if r > m.load(Ordering::Relaxed) {
        m.store(r, Ordering::Relaxed);
    }
}

/// The trip-record reader of a lean body: `vmax` bits of the car `idx`, or
/// `None` ([`super::Skip::TripUnreadable`]). A trait with an
/// `#[inline(always)]` method so the live window lookup is inlined into the
/// body (a closure or fn item passed as `&impl Fn` was not).
pub trait Trip {
    /// `vmax` bits of the car `idx` of `veh`.
    fn vmax(&self, veh: u32, idx: u32) -> Option<u32>;
}

impl<F: Fn(u32, u32) -> Option<u32>> Trip for F {
    #[inline(always)]
    fn vmax(&self, veh: u32, idx: u32) -> Option<u32> {
        self(veh, idx)
    }
}

/// The result of a lean swap body: `swapped`, `target` = `&[A+0x164]`
/// (0 = not swapped), the bits written there (`new_bits`) and the game's
/// bits to restore (`old_bits`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Swap {
    /// `true` for a swap (a constant on each return path, so the caller's
    /// test folds away; `target != 0` then).
    pub swapped: bool,
    /// `&[A+0x164]`, 0 = not swapped.
    pub target: u32,
    /// `H'` bits.
    pub new_bits: u32,
    /// The stored `H` bits.
    pub old_bits: u32,
}

impl Swap {
    /// Not swapped.
    pub const NONE: Self = Self {
        swapped: false,
        target: 0,
        new_bits: 0,
        old_bits: 0,
    };
}

/// The outcome of [`rewrite_lean`]: the cell to count (`Rewritten`,
/// `Guard`, `Formula` or `Slow`), and for `Rewritten` `H'` and `H − H'`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rewrite {
    /// The outcome cell.
    pub cell: HorizonCell,
    /// `H'` (only for `Rewritten`).
    pub new: f32,
    /// `H − H'` (only for `Rewritten`).
    pub reduction: f32,
}

/// [`super::rewrite`] with the shortcuts of the module documentation: the
/// same outcome for every input (tested old against new).
///
/// The two dropped checks of the final guard: after the input guards every
/// field is finite with `|x| <= 1e6` and `0 < h_r <= h <= 0.1`, so
/// `|kin| <= 5e17`, `|step_r| <= 0.1·(1e5 + 1e6)` and `H'` is finite (far
/// below `f32::MAX`; no sum can round to infinity). Float addition rounds
/// monotonically (also with flush-to-zero), so `step_r <= step` gives
/// `((kin + step_r) + G) + L <= ((kin + step) + G) + L`, which is the
/// stored `H` (the self-test passed bit for bit): `H' <= H`.
#[inline(always)]
#[must_use]
pub fn rewrite_lean(x: &Inputs, h_r: f32, min_v: f32) -> Rewrite {
    const GUARD: Rewrite = Rewrite {
        cell: HorizonCell::Guard,
        new: 0.0,
        reduction: 0.0,
    };
    // `0 < h <= 0.1` makes `h` finite and `|h| <= 1e6`; `v`, `vmax` are
    // finite after their field guard, so `v < 0` / `vmax <= 0` are the
    // negations of `v >= 0` / `vmax > 0`; `0 < h_r <= h` with a finite `h`
    // makes `h_r` finite, and `0 < h_r <= h` gives `h > 0`.
    if !(fields_ok(x) && x.h <= MAX_H && x.v >= 0.0 && x.vmax > 0.0 && h_r > 0.0 && h_r <= x.h) {
        return GUARD;
    }
    // [`super::game_horizon`], with the kinetic part once.
    let kin = ((x.inv_decel * x.v) * x.v) * 0.5;
    let step = step_term(x.h, x.v, x.accel, x.vmax);
    if (((kin + step) + x.g) + x.length).to_bits() != x.horizon.to_bits() {
        return Rewrite {
            cell: HorizonCell::Formula,
            ..GUARD
        };
    }
    if x.v < min_v {
        return Rewrite {
            cell: HorizonCell::Slow,
            ..GUARD
        };
    }
    let step_r = step_term(h_r, x.v, x.accel, x.vmax);
    if !(step_r >= 0.0 && step_r <= step) {
        return GUARD;
    }
    let new = ((kin + step_r) + x.g) + x.length;
    Rewrite {
        cell: HorizonCell::Rewritten,
        new,
        reduction: x.horizon - new,
    }
}

/// The reference step of `curve` (and `all`) for `h`:
/// [`super::Settings::h_for`] with the live rule words (kind `1` = an
/// absolute step, anything else a factor, as [`HorizonState::settings`]).
#[inline(always)]
#[must_use]
pub fn h_curve(st: &HorizonState, h: f32) -> f32 {
    let v = f32::from_bits(st.rule_bits.load(Ordering::Relaxed));
    if st.rule_kind.load(Ordering::Relaxed) == 1 {
        if v < h { v } else { h }
    } else {
        v * h
    }
}

/// The reference step of the stop-line readers: `max(h_r, m·h)` as
/// [`super::Settings::h_for`].
#[inline(always)]
#[must_use]
pub fn h_stopline(st: &HorizonState, h: f32) -> f32 {
    let r = h_curve(st, h);
    let floor = f32::from_bits(st.stop_min_bits.load(Ordering::Relaxed)) * h;
    if r > floor { r } else { floor }
}

/// `true` with `SC13_HORIZON_GROUPS=1`.
#[inline(always)]
fn groups(st: &HorizonState) -> bool {
    st.groups.load(Ordering::Relaxed) != 0
}

/// Counts `cell` and returns "not swapped".
#[inline(always)]
fn keep(c: &HorizonCells, cell: HorizonCell) -> Swap {
    c.bump(cell);
    Swap::NONE
}

/// The entry's `transIdx` (`0 <= idx < 16,384`) or the cell of the skip,
/// already counted.
#[inline(always)]
fn index(read: &impl Fn(u32) -> u32, c: &HorizonCells, entry: u32) -> Option<u32> {
    if !ptr_ok_lean(entry) {
        c.bump(HorizonCell::Abi);
        return None;
    }
    let idx = read(entry.wrapping_add(FACTS.entry_idx));
    if idx >= MAX_IDX {
        c.bump(if idx & 0x8000_0000 != 0 {
            HorizonCell::Removed
        } else {
            HorizonCell::BadIndex
        });
        return None;
    }
    Some(idx)
}

/// The located car with its `vmax` bits: the inputs, the rewrite, the
/// counters.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn decide(
    read: &impl Fn(u32) -> u32,
    st: &HorizonState,
    c: &HorizonCells,
    veh: u32,
    agent: u32,
    vmax: u32,
    stop: bool,
) -> Swap {
    let f = FACTS;
    let fl = |a: u32| f32::from_bits(read(a));
    let x = Inputs {
        h: fl(veh.wrapping_add(f.veh_h)),
        horizon: fl(agent.wrapping_add(f.horizon)),
        v: fl(agent.wrapping_add(f.speed)),
        accel: fl(agent.wrapping_add(f.accel)),
        vmax: f32::from_bits(vmax),
        inv_decel: fl(agent.wrapping_add(f.inv_decel)),
        g: fl(veh.wrapping_add(f.veh_g)),
        length: fl(agent.wrapping_add(f.length)),
    };
    let h_r = if stop {
        h_stopline(st, x.h)
    } else {
        h_curve(st, x.h)
    };
    let min_v = f32::from_bits(st.min_v_bits.load(Ordering::Relaxed));
    let o = rewrite_lean(&x, h_r, min_v);
    match o.cell {
        HorizonCell::Rewritten => {
            record_swap(c, o.reduction);
            Swap {
                swapped: true,
                target: agent.wrapping_add(f.horizon),
                new_bits: o.new.to_bits(),
                old_bits: x.horizon.to_bits(),
            }
        }
        HorizonCell::Formula => keep(c, HorizonCell::Formula),
        HorizonCell::Slow => keep(c, HorizonCell::Slow),
        _ => keep(c, HorizonCell::Guard),
    }
}

/// §36.27: a lean body in an OFF block: `Calls0` and `AltOff` counted, the
/// horizon kept, nothing read (the live bodies decide this first, before
/// [`curve`] / [`stopline`]).
#[inline(always)]
pub fn alt_off(c: &HorizonCells) -> Swap {
    c.bump(HorizonCell::Calls0);
    keep(c, HorizonCell::AltOff)
}

/// The lean `curve` body: [`super::evaluate_gated`] for [`Reader::Curve`]
/// with the agent argument, the groups and settings of `st`, counted in
/// `c` (`Calls0` included). Never writes the horizon: the caller writes
/// [`Swap::new_bits`] to [`Swap::target`] when it is not 0.
#[inline(always)]
pub fn curve(
    read: &impl Fn(u32) -> u32,
    trip: &impl Trip,
    st: &HorizonState,
    c: &HorizonCells,
    veh: u32,
    entry: u32,
    agent: u32,
) -> Swap {
    c.bump(HorizonCell::Calls0);
    let Some(idx) = index(read, c, entry) else {
        return Swap::NONE;
    };
    if groups(st) && !Reader::Curve.applies_to(idx) {
        return keep(c, HorizonCell::Group);
    }
    if !ptr_ok_lean(agent) {
        return keep(c, HorizonCell::Abi);
    }
    let Some(vmax) = trip.vmax(veh, idx) else {
        return keep(c, HorizonCell::TripUnreadable);
    };
    decide(read, st, c, veh, agent, vmax, false)
}

/// The lean body of both stop-line readers: [`super::evaluate_gated`] for
/// [`Reader::Stopline`] / [`Reader::StoplineBox`] (the same decision; only
/// the cells differ) with the agent from `find(map, key)`, the groups and
/// settings of `st`, counted in `c` (`Calls0` included). Never writes.
#[inline(always)]
pub fn stopline(
    read: &impl Fn(u32) -> u32,
    trip: &impl Trip,
    find: &impl Fn(u32, u32) -> [u32; 2],
    st: &HorizonState,
    c: &HorizonCells,
    veh: u32,
    entry: u32,
) -> Swap {
    const _: () = assert!(Reader::Stopline.group_bit() == Reader::StoplineBox.group_bit());
    let f = FACTS;
    c.bump(HorizonCell::Calls0);
    let Some(idx) = index(read, c, entry) else {
        return Swap::NONE;
    };
    if groups(st) && !Reader::Stopline.applies_to(idx) {
        return keep(c, HorizonCell::Group);
    }
    // `super::agent_of(.., AgentFrom::Find)`, spelled out.
    let map = veh.wrapping_add(f.veh_map);
    let buckets = read(map.wrapping_add(f.map_buckets));
    let count = read(map.wrapping_add(f.map_count));
    if !ptr_ok_lean(buckets) || count == 0 || count > MAX_BUCKETS {
        return keep(c, HorizonCell::NotFound);
    }
    let [node, _bucket] = find(map, idx);
    // Read again after the find (a rehash may have moved the array).
    let buckets = read(map.wrapping_add(f.map_buckets));
    let count = read(map.wrapping_add(f.map_count));
    let sentinel = count
        .checked_mul(4)
        .and_then(|o| buckets.checked_add(o))
        .filter(|a| ptr_ok_lean(*a))
        .map(read);
    let Some(sentinel) = sentinel else {
        return keep(c, HorizonCell::NotFound);
    };
    if node == sentinel || !ptr_ok_lean(node) || read(node.wrapping_add(f.node_key)) != idx {
        return keep(c, HorizonCell::NotFound);
    }
    let agent = node.wrapping_add(f.node_agent);
    if read(agent.wrapping_add(f.flags)) & f.stopline_skip != 0 {
        return keep(c, HorizonCell::Bit4);
    }
    let Some(vmax) = trip.vmax(veh, idx) else {
        return keep(c, HorizonCell::TripUnreadable);
    };
    decide(read, st, c, veh, agent, vmax, true)
}

/// §36.27: [`curve`] in a block: in an OFF block (`off`) [`alt_off`]
/// first (nothing read, no trip window, no find); in an ON block exactly
/// [`curve`]. The live lean curve body.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub fn curve_block(
    off: bool,
    read: &impl Fn(u32) -> u32,
    trip: &impl Trip,
    st: &HorizonState,
    c: &HorizonCells,
    veh: u32,
    entry: u32,
    agent: u32,
) -> Swap {
    if off {
        return alt_off(c);
    }
    curve(read, trip, st, c, veh, entry, agent)
}

/// §36.27: [`stopline`] in a block (as [`curve_block`]). The live lean
/// stop-line bodies.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub fn stopline_block(
    off: bool,
    read: &impl Fn(u32) -> u32,
    trip: &impl Trip,
    find: &impl Fn(u32, u32) -> [u32; 2],
    st: &HorizonState,
    c: &HorizonCells,
    veh: u32,
    entry: u32,
) -> Swap {
    if off {
        return alt_off(c);
    }
    stopline(read, trip, find, st, c, veh, entry)
}
