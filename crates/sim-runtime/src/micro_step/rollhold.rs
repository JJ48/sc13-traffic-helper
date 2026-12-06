//! §36.57 rule `rollhold` of `SC13_MICRO_RULES`: a helped car bound to a
//! blocked stop line does not come to rest inside the frame. The blocked
//! line constrains only the car's state at the END of the frame: in the
//! small steps in which its line wins in stop mode (`d <= v`), the car
//! keeps as much speed as it can while it ends the frame at a point and
//! speed from which it can still stop at the line in the next frame,
//! under the helper's small steps and under the game's coarse step. The
//! hand-off is "moving" (`v_final > 0.5`: no snap, no wait bit in this
//! step, no deferred wait bit). The end must also lie within
//! [`reach`]`(v_end)`, from where the next frame can bring the car to rest
//! at the line; if the next frame's walk finds the line blocked again, the
//! helper does that ([`exact_stop`], the deferred wait bit), so a car is
//! never rolled twice in a row while its block lasts.
//!
//! **`need(v)`** (the distance the car must still have to its line at the
//! end of the frame, from the code of the brake block `0x735ab6..0x735cd1`
//! and the snap `0x733adf`): the larger of the braking distances from `v`
//! at the full rate `b = D·τ` per step, for `τ = h'` (the helper's small
//! step) and `τ = h` (the game's coarse step), plus a margin of one small
//! step of travel `h'·v` and the wait-bit distance 0.5 m. With `b = D·τ`
//! every step, `v_n = v − n·D·τ`, the step that brings `v_n <= 0.5` snaps
//! to 0 before it moves (the snap comes before `ds = τ·v`), so
//! `S(v, τ) = τ · Σ_{n=1..N} (v − n·D·τ)` with `N` the number of `n >= 1`
//! with `v − n·D·τ > 0.5`. The brake block never brakes harder than
//! `D·τ` (`b = min(r·τ, D·τ, v)`, `r <= 1.1·D` before the cap), so no law
//! of the game stops the car in less than `S(v, τ)`; and the line law
//! `r = v²/(2d)` needs `d >= v²/(2D)` to stay below the cap, which
//! `need(v) >= v²/(2D)` gives (notes §36.57: `v²/(2D) − S(v, h') <=
//! h'·(v + D·h')/2 + 0.5·h'`, less than the margin).
//!
//! Pure and allocation-free; no float is formatted outside the line.

use super::{
    C_KIND, C_RH_AGAIN, C_RH_DSUM, C_RH_GONE, C_RH_NOT, C_RH_ROLLED, C_RH_SEEN, C_RH_VSUM, Inputs,
    Kind, MicroSnapshot, Outcome, handoff, horizon, run,
};

/// The smallest end speed of a rolled car (m/dt): above the snap's 0.5
/// with room for the rounding of `v_move = S/h`.
pub const V_MIN: f32 = 1.0;
/// The wait-bit distance (`0x733b1d`, strict `< 0.5`) in the margin.
pub const WAIT_D: f32 = 0.5;
/// Bisection rounds of [`choose`] and [`stop_brake`].
pub const ROUNDS: u32 = 20;
/// Coarse steps [`coarse_safe`] simulates at most.
pub const COARSE_STEPS: u32 = 24;

/// Why a line-bound helped car was not rolled ([`WHY_NAMES`] order).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Why {
    /// The line never won a small step in stop mode (`d <= v`): nothing
    /// to change (mostly leader-bound cars with a line in view).
    NotBound = 0,
    /// Already inside `need`: even rolling at [`V_MIN`] through the whole
    /// frame ends closer than `need(V_MIN)`.
    Inside,
    /// The rolled frame does not end in a state that keeps the rule: a
    /// stop or a snap inside the frame, an end speed below [`V_MIN`], the
    /// end inside `need(v_end)`, beyond `v_end` (the next frame's A would
    /// not set bit 0) or beyond the next frame's horizon, a hand-off other
    /// than "moving", or the game's coarse step from the end runs the line
    /// ([`coarse_safe`]).
    WouldStop,
    /// The rolled frame ends beyond [`reach`]`(v_end)`: the car is not near
    /// its stop yet (the next frame could not stop it at the line), so
    /// there is nothing to change.
    Far,
    /// Today's helper ends the frame faster.
    Slower,
    /// With `redline`: marked red in this sub-step (the exact stop).
    Red,
    /// With `unblock`: released inside the step.
    Released,
    /// Rolled in its last step and its line is blocked again: the block
    /// lasted, so the helper stops it exactly at the line in this step
    /// ([`exact_stop`]; at most one rolled step in a row).
    Again,
}

/// Reasons.
pub const WHYS: usize = 8;
/// Their names.
pub const WHY_NAMES: [&str; WHYS] = [
    "line never in stop mode",
    "inside need",
    "would stop / end state fails",
    "beyond reach (not near its stop)",
    "slower than today",
    "red mark (redline)",
    "released by unblock",
    "rolled last step, block lasted (exact stop)",
];

/// The braking distance from `v` at the full rate `b = dec·tau` per step
/// with the 0.5 snap before the move (see the module doc). `f32::MAX` for
/// an input that is not finite or a rate that is not above 0 (fail
/// closed: no car is rolled on it).
#[must_use]
#[allow(clippy::neg_cmp_op_on_partial_ord)] // NaN: f32::MAX
pub fn brake_dist(v: f32, dec: f32, tau: f32) -> f32 {
    let db = dec * tau;
    if !(v.is_finite() && db.is_finite() && db > 0.0 && tau > 0.0) {
        return f32::MAX;
    }
    if !(v > WAIT_D) {
        return 0.0;
    }
    // N = #{n >= 1 : v - n·db > 0.5} = ceil(q) - 1 with q = (v - 0.5)/db.
    let q = (v - WAIT_D) / db;
    if !(q < 1.0e6) {
        return f32::MAX;
    }
    let t = q as i32;
    let n = if t as f32 == q { t - 1 } else { t };
    let n = n.max(0) as f32;
    tau * (n * v - (db * (n * (n + 1.0))) * 0.5)
}

/// `need(v)` for a step of `h` cut into small steps of `hp` (the module
/// doc).
#[must_use]
pub fn need(i: &Inputs, v: f32, hp: f32) -> f32 {
    let a = brake_dist(v, i.decel, hp);
    let b = brake_dist(v, i.decel, i.h);
    let m = if a > b { a } else { b };
    if m == f32::MAX {
        return f32::MAX;
    }
    (m + hp * v) + WAIT_D
}

/// Rolling at `u` from the line distance `d` for `n` more small steps
/// (this one included) ends at or beyond `need(u)`.
#[must_use]
fn fits(i: &Inputs, d: f32, u: f32, hp: f32, n: u32) -> bool {
    d - (hp * u) * n as f32 >= need(i, u, hp)
}

/// The speed after a small step in which the line wins in stop mode: the
/// largest `u` in `[max(v − D·h', 0), v]` with which rolling to the end of
/// the frame keeps `d_end >= need(u)` (`v` itself when it does: no brake;
/// the full brake `D·h'` when even that does not; else the least brake
/// that does, by bisection). `d`: the line distance at the start of the
/// small step, `n`: small steps left including this one.
#[must_use]
pub fn choose(i: &Inputs, v: f32, d: f32, hp: f32, n: u32) -> f32 {
    if fits(i, d, v, hp, n) {
        return v;
    }
    let lo0 = v - i.decel * hp;
    let mut lo = if lo0 > 0.0 { lo0 } else { 0.0 };
    if !fits(i, d, lo, hp, n) {
        return lo;
    }
    let mut hi = v;
    for _ in 0..ROUNDS {
        let mid = (lo + hi) * 0.5;
        if fits(i, d, mid, hp, n) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    lo
}

/// `reach(v)`: the farthest line distance from which a constant brake
/// `b` per small step within the cap (`b <= D·h'`) brings a car at `v` to
/// rest within `n` small steps no more than [`WAIT_D`] short of its line
/// (the gentlest such brake, `b = (v − 0.5)/n`, travels
/// `S = h'·Σ_{j=1..n−1} (v − j·b)` before the snap; the rest point is then
/// within the wait-bit distance when `d < S + 0.5`). `0` when even the full
/// brake does not stop the car within `n` small steps (`v − 0.5 > n·D·h'`).
#[must_use]
#[allow(clippy::neg_cmp_op_on_partial_ord)] // NaN: 0
pub fn reach(i: &Inputs, v: f32, hp: f32, n: u32) -> f32 {
    let b = (v - WAIT_D) / n.max(1) as f32;
    if !(b <= i.decel * hp) {
        return 0.0;
    }
    if !(b > 0.0) {
        return WAIT_D * 0.9;
    }
    let s = brake_dist(v, b / hp, hp);
    if s == f32::MAX {
        return 0.0;
    }
    s + WAIT_D * 0.9
}

/// The brake of one small step of the exact stop (the step after a rolled
/// one, its line still blocked): the gentlest constant brake that stops
/// the car within the `n` small steps left and does not take it past the
/// line (`S(v, b) <= d`), within the cap `D·h'`: `(v − 0.5)/n` when that
/// stays short of the line, else the least `b` that does (bisection), the
/// full brake when none does.
#[must_use]
#[allow(clippy::neg_cmp_op_on_partial_ord)] // NaN: the full brake
pub fn stop_brake(i: &Inputs, v: f32, d: f32, hp: f32, n: u32) -> f32 {
    let cap = i.decel * hp;
    let lo0 = (v - WAIT_D) / n.max(1) as f32;
    if !(lo0 < cap) {
        return cap;
    }
    let lo0 = if lo0 > 0.0 { lo0 } else { 0.0 };
    let dist = |b: f32| {
        if b > 0.0 {
            brake_dist(v, b / hp, hp)
        } else {
            f32::MAX
        }
    };
    if dist(lo0) <= d {
        return lo0;
    }
    if !(dist(cap) <= d) {
        return cap;
    }
    let (mut lo, mut hi) = (lo0, cap);
    for _ in 0..ROUNDS {
        let mid = (lo + hi) * 0.5;
        if dist(mid) <= d {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    hi
}

/// The game's coarse step from the end state `(d, v)`, simulated to rest
/// (at most [`COARSE_STEPS`] steps of `h`, with only the line ahead): the
/// pre-pass horizon and the walk's "seen" (`d + L <= H − G`, `v != 0`),
/// A's bit 0 iff `d <= v`, the brake block, `0x71db30`, the snap and the
/// move. `true` when the car comes to rest at or before the line. This is
/// the check `need(v)` alone cannot make: a coarse step can leave `v`
/// just above the snap with `d > v`, and the next one, out of stop mode,
/// accelerates the car through the line (Q9 §4).
#[must_use]
#[allow(clippy::neg_cmp_op_on_partial_ord)] // NaN: not safe
pub fn coarse_safe(i: &Inputs, d: f32, v: f32) -> bool {
    let h = i.h;
    let (mut d, mut v, mut s) = (d, v, 0.0f32);
    for _ in 0..COARSE_STEPS {
        let hz = horizon(i, v, h);
        let seen = v != 0.0 && d + i.len <= hz - i.g;
        let stop = seen && d <= v;
        let (vn, st) = super::law(i, v, h, hz, s, stop, d);
        if st && vn <= 0.5 {
            return d >= 0.0;
        }
        v = vn;
        d -= h * vn;
        s += h * vn;
        if !(d >= 0.0) {
            return false;
        }
    }
    false
}

/// The line distance a helped car's small steps start from (`+0x174` for a
/// line-bound car, `+0x188` for a leader-bound one; `None`: no line).
#[must_use]
pub fn line_d0(i: &Inputs) -> Option<f32> {
    match i.bind {
        super::Bind::Line => Some(i.gap),
        super::Bind::Leader if i.line < f32::MAX => Some(i.line),
        _ => None,
    }
}

/// The rule for one helped car whose small steps without it gave `today`:
/// `Ok` the rolled outcome (its hand-off is "moving"), `Err` why not (the
/// car then keeps `today`).
///
/// # Errors
/// [`Why::NotBound`], [`Why::Inside`], [`Why::WouldStop`], [`Why::Far`],
/// [`Why::Slower`].
#[allow(clippy::neg_cmp_op_on_partial_ord)] // NaN: refused
pub fn apply(i: &Inputs, today: &Outcome) -> Result<Outcome, Why> {
    let Some(d0) = line_d0(i).filter(|_| today.line_stop) else {
        return Err(Why::NotBound);
    };
    let k = i.k.clamp(1, super::MAX_K);
    let hp = i.h / k as f32;
    if !(d0 - (hp * V_MIN) * k as f32 >= need(i, V_MIN, hp)) {
        return Err(Why::Inside);
    }
    // The run with the line not blocked (free for a line-bound car, the
    // leader alone for a leader-bound one): the rolled travel's cap.
    let free = run(&Inputs {
        line: f32::MAX,
        free: i.bind == super::Bind::Line,
        roll: false,
        roll_stop: false,
        ..*i
    });
    let o = run(&Inputs {
        roll: true,
        roll_stop: false,
        roll_cap: free.trace,
        ..*i
    });
    let pos = i.own.map_or(o.s, |w| w.upper(o.s));
    let d = d0 - pos;
    let v = o.v;
    let ok = o.stop.is_none()
        && o.bound
        && v >= V_MIN
        && d >= need(i, v, hp)
        && d <= v
        && d + i.len <= horizon(i, v, i.h) - i.g
        && handoff(i.h, &o).kind == Kind::Moving
        && coarse_safe(i, d, v);
    if !ok {
        return Err(Why::WouldStop);
    }
    if !(d <= reach(i, v, hp, k)) {
        return Err(Why::Far);
    }
    if !(v >= today.v) {
        return Err(Why::Slower);
    }
    Ok(o)
}

/// The step after a rolled one with the line blocked again: the exact stop
/// at the line ([`stop_brake`] in the small steps the line wins in stop
/// mode); `today` itself when the line never wins in stop mode.
#[must_use]
pub fn exact_stop(i: &Inputs, today: &Outcome) -> Outcome {
    if line_d0(i).is_none() || !today.line_stop {
        return *today;
    }
    run(&Inputs {
        roll: false,
        roll_stop: true,
        ..*i
    })
}

/// The line distance at the end of a rolled frame (for the counters).
#[must_use]
pub fn d_end(i: &Inputs, o: &Outcome) -> f32 {
    let d0 = line_d0(i).unwrap_or(0.0);
    d0 - i.own.map_or(o.s, |w| w.upper(o.s))
}

/// The `micro_step rollhold` line body (per game hour and whole run).
pub struct RollholdLine<'a>(pub &'a MicroSnapshot);

impl core::fmt::Display for RollholdLine<'_> {
    #[allow(clippy::cast_precision_loss)] // means of counters
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let g = |i: usize| self.0.get(i);
        let n = g(C_RH_ROLLED);
        let mean = |s: u64, scale: f64| {
            if n == 0 {
                0.0
            } else {
                s as f64 / scale / n as f64
            }
        };
        write!(
            f,
            "line-bound helped car-steps examined {}: rolled {n} (end speed mean {:.2} m/dt, distance left to the line mean {:.3} m); not rolled:",
            g(C_RH_SEEN),
            mean(g(C_RH_VSUM), 100.0),
            mean(g(C_RH_DSUM), 1000.0),
        )?;
        for (k, name) in WHY_NAMES.iter().enumerate() {
            let sep = if k == 0 { " " } else { ", " };
            write!(f, "{sep}{name} {}", g(C_RH_NOT + k))?;
        }
        write!(
            f,
            "; rolled cars at their next step: line blocked again {}, block gone {}; stopped-at-the-line hand-offs: deferred wait bit {}, stuck stop line {}",
            g(C_RH_AGAIN),
            g(C_RH_GONE),
            g(C_KIND + Kind::DeferredWait as usize),
            g(C_KIND + Kind::StuckLine as usize),
        )
    }
}
