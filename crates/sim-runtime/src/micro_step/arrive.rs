//! §36.60 rule `arrive` of `SC13_MICRO_RULES`: the helper also takes a
//! moving car that is braking in stop mode to its ARRIVAL STOP (flag bit
//! 18), which [`super::select`] leaves to the game (bits 18–20 are in
//! [`super::f::SEL_MASK`]).
//!
//! **Why.** In stop mode the brake of one step is `min(v²/(2·gap)·h, D·h,
//! v)` and the car is at rest when its speed after a step is at most 0.5;
//! near a stop that takes about nine steps whatever the step size, so on
//! the regular step (`h = 1/15` dt at 30 fps) an exit car spends about four
//! times the game time of the fine step in the class (notes §36.59,
//! `docs/validation_speed.md`).
//!
//! **Selection** ([`arrival`], [`check`]): `v > 0`, bits 0 and 18, none of
//! [`MASK`] (the selection mask without bit 18: bits 19 and 20, the curb
//! and lot arrivals, stay excluded; they do not stop), not bits 2 / 4 (A
//! clears 18 when the leader or the line wins), not bits 12 / 13 (the lane
//! step may change the move), and `+0x174 == +0x1a0` bit for bit, finite
//! and at or above 0. A writes `+0x174 = gRes` when the reservation wins
//! (`0x7359b3`) and `gRes` is the reservation gap `+0x1a0` in every branch
//! of A9 (`0x727e50` → `+0x1a0`, or `0x7250f0` → `0x724390` → `+0x1a0`
//! and then `gRes = +0x1a0`, PSEUDO_CAR_STEP §1, SPEC_SKIP §3.5), so the
//! check holds for every car A bound to its stop in this car step and
//! fails closed on anything else (a stale bit 18, a field the lane pass
//! rewrote).
//!
//! **The small steps** ([`super::run`] with [`super::Bind::Arrive`]): the
//! candidate of each small step is the stop at `+0x174 − s` (the fine
//! step's A measures it again at every small step); stop mode by A17; the
//! brake block's law with the small step's `h'`, the cap `D·h'`, and the
//! release `gap > H(h')`, which is A18 of the fine step (bit 18, `gRes >
//! H`, `v != 0` → not stop mode) and A23's release in one: a car the
//! coarse step put in stop mode (`gap <= H(h)`) but the fine step would
//! not (`gap > H(h')`) runs free in those small steps (target `vmax`, the
//! turn-speed zone) and is bound again in the first small step whose
//! horizon reaches the stop. The travel of a small step is held at the
//! stop ([`super::Outcome::held`]): never past it.
//!
//! **The hand-off.** At rest (`v' <= 0.5` in stop mode): `[A+0x15c] = 0`,
//! nothing at R2, so the game's snap `0x733ae3` runs in this car step and,
//! bit 4 clear, C goes on into RESSTOP `0x733daf`: bit 18 → the waypoint
//! record → `0x722130` hands the car over (or keeps bit 18 on a refusal).
//! The travel of the small steps before the rest is not moved (the snap
//! comes before `ds = h·v`). Still moving: the usual hand-offs (moving,
//! released), except one ([`handoff`]): a car held at the stop and still
//! moving (`v' > 0.5`, so `S/h <= 0.5` only because its travel was held)
//! would get the game's snap, a rest the fine step has not reached; its
//! bit 0 is cleared for this step instead (the "released" hand-off: no
//! snap, `ds = S`, `v_final = v'`), and the next car-following sets it
//! again (A17). The helper never removes a car and never writes bits
//! 18–20.
//!
//! Pure and allocation-free; no float is formatted outside the line.

use super::{
    Bind, C_AR_DROP, C_AR_DSUM, C_AR_END, C_AR_HELD, C_AR_HELPED, C_AR_NOT, C_AR_REST_PIECE,
    C_AR_SEEN, Handoff, Inputs, Kind, Mem, Micro, MicroSnapshot, Outcome, f, scaled,
};

/// The excluded bits of an arrival-stop car: [`f::SEL_MASK`] without bit
/// 18 (bits 1, 5–8, 10, 17, 19, 20, 22).
pub const MASK: u32 = f::SEL_MASK & !f::BIT_ARRIVE;

/// Why a moving stop-mode car with bit 18 is not helped ([`WHY_NAMES`]
/// order).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Why {
    /// A bit of [`MASK`] (hold, wait bits, box, curve, curb or lot arrival,
    /// lot).
    Excluded = 0,
    /// Bit 2 or 4 (the leader or the line bound it).
    Bound,
    /// Bits 12 / 13: a lane change.
    LaneChange,
    /// `+0x174 != +0x1a0`, or not finite, or below 0.
    Gap,
    /// `k = 1`.
    K1,
    /// The entry is not a plausible pointer or its `transIdx` is beyond the
    /// table.
    Bad,
}

/// Reasons.
pub const WHYS: usize = 6;
/// Reason names.
pub const WHY_NAMES: [&str; WHYS] = [
    "excluded bit (1, 5-8, 10, 17, 19, 20, 22)",
    "bit 2 or 4",
    "lane change (12 / 13)",
    "gap check (+0x174 != +0x1a0, not finite or below 0)",
    "k = 1",
    "bad entry",
];

/// How a helped arrival-stop step ended ([`END_NAMES`] order).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum End {
    /// At rest inside the step: handed to the game's snap.
    Rest = 0,
    /// Still bound and moving.
    Moving,
    /// Released in the last small step (bit 0 cleared).
    Released,
    /// Held at the stop and still moving: bit 0 cleared for this step.
    Held,
}

/// Ends.
pub const ENDS: usize = 4;
/// End names.
pub const END_NAMES: [&str; ENDS] = [
    "at rest inside the step (the game's snap and hand-over)",
    "still moving",
    "released in the last small step",
    "held at the stop, still moving (bit 0 cleared for the step)",
];

/// A moving car in stop mode with bit 18 (`v > 0`, finite or not).
#[must_use]
pub const fn arrival(flags: u32, v_bits: u32) -> bool {
    crate::delay_count::positive(v_bits)
        && flags & (f::BIT_STOP | f::BIT_ARRIVE) == f::BIT_STOP | f::BIT_ARRIVE
}

/// The rule's tests on an [`arrival`] car's flags, `+0x174` and `+0x1a0`
/// (bits).
///
/// # Errors
/// [`Why::Excluded`], [`Why::Bound`], [`Why::LaneChange`], [`Why::Gap`].
#[allow(clippy::neg_cmp_op_on_partial_ord)] // NaN: refused
pub fn check(flags: u32, gap_bits: u32, res_bits: u32) -> Result<(), Why> {
    if flags & MASK != 0 {
        return Err(Why::Excluded);
    }
    if flags & (f::BIT_LEADER | f::BIT_LINE) != 0 {
        return Err(Why::Bound);
    }
    if flags & f::LANE_CHANGE != 0 {
        return Err(Why::LaneChange);
    }
    let g = f32::from_bits(gap_bits);
    if gap_bits != res_bits || !(g >= 0.0) || !g.is_finite() {
        return Err(Why::Gap);
    }
    Ok(())
}

/// The hand-off of an arrival-stop car's small steps `o` for a step of
/// `h`: [`super::handoff`], except for a car not at rest whose hand-off
/// would be the game's snap (`S/h <= 0.5` with bit 0: only when its travel
/// was held at the stop while it still moves): bit 0 cleared for this step
/// and `v_final = v'`, so the game neither snaps it nor hands it over
/// before the small step in which the fine step brings it to rest.
#[must_use]
pub fn handoff(h: f32, o: &Outcome) -> Handoff {
    let mut x = super::handoff(h, o);
    if o.stop.is_none() && x.kind == Kind::GameSnaps {
        x.kind = Kind::Released;
        x.clear_bit0 = true;
        x.v_final = Some(o.v);
    }
    x
}

/// How a helped step ended.
#[must_use]
pub fn end_of(o: &Outcome, x: &Handoff) -> End {
    if o.stop.is_some_and(|s| s.bind == Bind::Arrive) {
        End::Rest
    } else if x.clear_bit0 && o.bound {
        End::Held
    } else if x.kind == Kind::Released {
        End::Released
    } else {
        End::Moving
    }
}

impl Micro<'_> {
    /// The rule's selection at R1 for an [`arrival`] car (counted).
    pub(super) fn arrive_select(
        &self,
        m: &impl Mem,
        agent: u32,
        flags: u32,
        gap_bits: u32,
    ) -> bool {
        self.cells.bump(C_AR_SEEN);
        match check(flags, gap_bits, m.rd(agent.wrapping_add(f::RES))) {
            Ok(()) => true,
            Err(w) => {
                self.cells.bump(C_AR_NOT + w as usize);
                false
            }
        }
    }

    /// The counters of one helped arrival-stop step.
    pub(super) fn arrive_count(&self, i: &Inputs, o: &Outcome, x: &Handoff) {
        let c = self.cells;
        c.bump(C_AR_HELPED);
        let end = end_of(o, x);
        c.bump(C_AR_END + end as usize);
        if end == End::Rest {
            c.add(C_AR_REST_PIECE, o.stop.map_or(0, |s| s.piece));
            c.add(C_AR_DROP, scaled(o.s, 1000.0));
        }
        let left = i.gap - o.s;
        c.add(
            C_AR_DSUM,
            scaled(if left > 0.0 { left } else { 0.0 }, 1000.0),
        );
        c.add(C_AR_HELD, o.held);
    }
}

/// The `micro_step arrive` line body (per game hour and whole run).
pub struct ArriveLine<'a>(pub &'a MicroSnapshot);

impl core::fmt::Display for ArriveLine<'_> {
    #[allow(clippy::cast_precision_loss)] // means of counters
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let g = |i: usize| self.0.get(i);
        let n = g(C_AR_HELPED);
        let rest = g(C_AR_END + End::Rest as usize);
        let per = |s: u64, scale: f64, d: u64| {
            if d == 0 {
                0.0
            } else {
                s as f64 / scale / d as f64
            }
        };
        write!(
            f,
            "arrival-stop car steps (v > 0, bits 0 and 18) {}: helped {n}:",
            g(C_AR_SEEN)
        )?;
        for (k, name) in END_NAMES.iter().enumerate() {
            let sep = if k == 0 { " " } else { ", " };
            write!(f, "{sep}{name} {}", g(C_AR_END + k))?;
        }
        write!(
            f,
            "; small step of the rest mean {:.2}; distance left to the stop at the hand-off sum {:.3} m (mean {:.3} m); travel not moved by the snap at rest sum {:.3} m; small steps held at the stop {}; not helped:",
            per(g(C_AR_REST_PIECE), 1.0, rest),
            g(C_AR_DSUM) as f64 / 1000.0,
            per(g(C_AR_DSUM), 1000.0, n),
            g(C_AR_DROP) as f64 / 1000.0,
            g(C_AR_HELD),
        )?;
        for (k, name) in WHY_NAMES.iter().enumerate() {
            let sep = if k == 0 { " " } else { ", " };
            write!(f, "{sep}{name} {}", g(C_AR_NOT + k))?;
        }
        Ok(())
    }
}
