//! §36.21 leader credit at the car-following leader gap (`SC13_LEADER_CREDIT`).
//!
//! **Why.** In car-following (`0x735300`, pass A of the car sub-step) the
//! follower asks `0x71f170` for the gap to the car ahead in its lane, from
//! the leader's COMMITTED position, and compares it with a reach whose `h·v`
//! term is one step of its own travel. The leader is treated as a wall: it
//! does not move during the step in the follower's view. So a bigger step
//! means bigger gaps and less flow (the frame-rate dependence of §36.9).
//!
//! **Fix.** The leader of the same lane has already run pass A in this
//! sub-step (lanes are processed front to back), so its target `+0x160`,
//! brake `+0x168` and flags `+0x40` are this step's; its speed `+0x15c` is
//! last step's. Pass C will move it by exactly `ds = h·v'` with
//! `v' = (v > tgt) ? max(tgt, v − brake) : (tgt > v) ? min(tgt, v + accel·h) : v`,
//! snapped to 0 in stop mode when `v' <= 0.5`. The follower gets the credit
//! `C = c · (h · v')` for the road its leader vacates in this step:
//!
//! ```text
//! g = original(args)                                   ; 0x71f170
//! if *pOut == -1 (st0 = FLT_MAX) or g <= 0: return g   ; vanilla
//! C = credit(leader), 0 when a guard refuses
//! R = [A+0x164]; if [A+0x40] & 4: R = max(R, [A+0x174] + G + [A+0x16c])
//! if C > 0 and g + C >= R - G - [A+0x16c] and the follower may be dropped:
//!     *pOut = -1; return FLT_MAX                       ; = the callee with reach R - C
//! return g + C        (g with SC13_LEADER_CREDIT_VALUE=0)
//! ```
//!
//! **Mechanism.** One `E8 rel32` redirect at `0x73557a` (the slot-leader
//! call in `0x735300`; the other three callers of `0x71f170` and the
//! look-ahead `0x730fb0` stay vanilla) to the naked stub of [`live`]. The
//! stub calls the original for real, then (only when active, kill switch
//! clear, `ecx` the cartraffic object and the main thread) hands the gap to
//! [`evaluate`] / [`record`] through a small Rust body and applies the
//! [`Action`] on the x87 stack and through `pOut`. Every register, the
//! flags and `xmm0..7` come back as the original left them.
//!
//! Everything here except [`live`] is portable and allocation-free.

use core::sync::atomic::{AtomicU8, AtomicU32, AtomicU64, Ordering};

use crate::car_step::add64;
use crate::fast_step::FastIdent;

/// Environment variable: the credit strength `c` in `(0, 1]`, or `probe`
/// (strength 0: count only, change nothing). Unset: nothing installed.
pub const LEADER_CREDIT_ENV: &str = "SC13_LEADER_CREDIT";
/// Environment variable: `next` (default), `current` or `floor`. Only with
/// [`LEADER_CREDIT_ENV`].
pub const LEADER_CREDIT_MODE_ENV: &str = "SC13_LEADER_CREDIT_MODE";
/// Environment variable: `1` (default) returns `g + C` when the follower
/// keeps its leader; `0` returns `g` (only the "not following" conversion
/// acts). Only with [`LEADER_CREDIT_ENV`].
pub const LEADER_CREDIT_VALUE_ENV: &str = "SC13_LEADER_CREDIT_VALUE";
/// Environment variable: the guard mask ([`GUARD_DEFAULT`] by default; hex
/// with `0x` or decimal). Only with [`LEADER_CREDIT_ENV`].
pub const LEADER_CREDIT_GUARD_ENV: &str = "SC13_LEADER_CREDIT_GUARD";
/// Environment variable (§36.30): `1` = the verify mode (count only: the
/// leader's predicted move against its observed move in the next car
/// sub-step). Off by default; any other value is rejected; only with
/// [`LEADER_CREDIT_ENV`] (`probe` or a strength).
pub const LEADER_CREDIT_VERIFY_ENV: &str = "SC13_LEADER_CREDIT_VERIFY";
/// Environment variable (§36.30): `1` (default) = the credit is
/// alternated by the §36.27 blocks (OFF blocks take the §36.29 OFF path);
/// `0` = applied in both phases. Only with [`LEADER_CREDIT_ENV`] at a
/// strength above 0 and `SC13_ALT_BLOCK_MIN`.
pub const LEADER_CREDIT_ALT_ENV: &str = "SC13_LEADER_CREDIT_ALT";

// ---------------------------------------------------------------------------
// Facts about the game's code. ONE place: every value the stub and the
// decision rely on. [V] = read in the image (listings of 2026-12-03,
// Windows machine, image only, parts 1 to 4); [I] = inferred.

/// The leader-gap function `0x71f170`, its call site and the fields the
/// decision reads.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LeaderFacts {
    /// `__thiscall(veh; e, A, leader, leaderTransIdx, leaderPos, link, dir,
    /// pOut)`, single `ret 0x20` [V].
    pub stack_bytes: u32,
    /// Stack argument indices (0 = `[esp+4]` at entry) [V].
    pub arg_entry: usize,
    /// The follower agent `A` [V].
    pub arg_follower: usize,
    /// The leader agent [V].
    pub arg_leader: usize,
    /// The leader's `transIdx` [V].
    pub arg_leader_idx: usize,
    /// The leader's committed slot position (`f32`) [V].
    pub arg_leader_pos: usize,
    /// Link index [V].
    pub arg_link: usize,
    /// Direction (0 / 1) [V].
    pub arg_dir: usize,
    /// `int* pOut` = `&A + 0x1c0`; `-1` at return = no leader [V].
    pub arg_out: usize,
    /// `*pOut` when no leader was found (`-1`) [V].
    pub not_found: u32,
    /// The result when no leader was found: `fld dword [0xd26ab0]` [V].
    pub flt_max_bits: u32,
    /// `.rdata` `FLT_MAX` the original loads [V].
    pub flt_max_va: u32,
    /// Entry (20 bytes) `+0x10`: `transIdx` [V].
    pub entry_idx: u32,
    /// `veh + 0x29c`: the sub-step `h` [V].
    pub veh_h: u32,
    /// `veh + 0x2a4`: the standstill gap `G` (3.0 m) [V].
    pub veh_g: u32,
    /// `veh + 0x21c`: lane-end parameters, `0x4c` bytes per link,
    /// `f32 [(dir ^ 1)·4 + lane]` [V offset and stride, analyst's
    /// image read; no live read]. Read through the pointer at `veh +
    /// 0x21c` with the vector end at `veh + 0x220` [I], bounds-checked:
    /// on any doubt the lane-end guard refuses the credit.
    pub veh_lane_end: u32,
    /// The vector end of [`Self::veh_lane_end`] [I].
    pub veh_lane_end_end: u32,
    /// Bytes per link of the lane-end table [V].
    pub lane_end_stride: u32,
    /// Agent `+0x34`: acceleration [V].
    pub accel: u32,
    /// Agent `+0x38`: deceleration [V].
    pub decel: u32,
    /// Agent `+0x40`: flags (`u32`) [V].
    pub flags: u32,
    /// Agent `+0x15c`: speed (last sub-step's for the leader) [V].
    pub speed: u32,
    /// Agent `+0x160`: target speed (this sub-step's for the leader) [V].
    pub target: u32,
    /// Agent `+0x164`: horizon `H` [V].
    pub horizon: u32,
    /// Agent `+0x168`: brake, already `× h` [V].
    pub brake: u32,
    /// Agent `+0x16c`: own length `L` [V].
    pub length: u32,
    /// Agent `+0x174`: binding leader gap of the previous sub-step [V].
    pub prev_gap: u32,
    /// Agent `+0x188`: distance to the first point within reach where the
    /// stop-line walk decided the car must stop (or the path end);
    /// `FLT_MAX` when there is none, when the way is open, and always when
    /// `v == 0` [V].
    pub stop_line: u32,
    /// Agent `+0x1c0`: the leader slot `pOut` points to [V].
    pub leader_slot: u32,
    /// Agent `+0x1d2`: lane (signed byte) [V].
    pub lane: u32,
    /// Flag bit 0: stop mode [V].
    pub flag_stop: u32,
    /// Flag bit 2: the leader gap was binding (hysteresis of the reach) [V].
    pub flag_binding: u32,
    /// Bits 5..8: wait states (all-way, yield, signal, merge); the
    /// integrator keeps the position only for these cars, which are
    /// already stopped [V].
    pub wait_mask: u32,
    /// Bits 12, 13: lane change in progress; the integrator moves the car
    /// along the lane-change curve, slightly less than `h·v'` [V].
    pub lane_change_mask: u32,
    /// Bit 4: the stop line is binding (set only by pass A, so current
    /// for a slot leader) [V].
    pub stop_line_binding: u32,
    /// Bit 9: released [V].
    pub released: u32,
    /// Bits 19, 20: arrival [V].
    pub arrival_mask: u32,
    /// Bit 22: lot drive [V].
    pub lot_drive: u32,
    /// Bits 17 (pull-out), 18, 24 (path end / U-turn): these carry the
    /// full distance [V meanings, analyst's judgement].
    pub other_mask: u32,
    /// Bit 10: in a box; never a slot leader at this site (tripwire) [V].
    pub in_box: u32,
    /// Follower flags (bits 5..8) that withhold the "not following"
    /// conversion (first-come-first-served turn at an all-way stop) [V
    /// bits; judgement].
    pub follower_end_mask: u32,
    /// The integrator's stop-mode snap: `v' <= 0.5` → 0 (`0xd852bc`) [V].
    pub snap_speed: f32,
    /// Lane index range `0..lanes` [V: 4 lanes per direction record].
    pub lanes: u32,
}

/// The facts of 10.3.6.0.
pub const FACTS: LeaderFacts = LeaderFacts {
    stack_bytes: 0x20,
    arg_entry: 0,
    arg_follower: 1,
    arg_leader: 2,
    arg_leader_idx: 3,
    arg_leader_pos: 4,
    arg_link: 5,
    arg_dir: 6,
    arg_out: 7,
    not_found: 0xFFFF_FFFF,
    flt_max_bits: 0x7F7F_FFFF,
    flt_max_va: 0x00D2_6AB0,
    entry_idx: 0x10,
    veh_h: 0x29c,
    veh_g: 0x2a4,
    veh_lane_end: 0x21c,
    veh_lane_end_end: 0x220,
    lane_end_stride: 0x4c,
    accel: 0x34,
    decel: 0x38,
    flags: 0x40,
    speed: 0x15c,
    target: 0x160,
    horizon: 0x164,
    brake: 0x168,
    length: 0x16c,
    prev_gap: 0x174,
    stop_line: 0x188,
    leader_slot: 0x1c0,
    lane: 0x1d2,
    flag_stop: 1,
    flag_binding: 4,
    wait_mask: 0x1E0,
    lane_change_mask: 0x3000,
    stop_line_binding: 0x10,
    released: 0x200,
    arrival_mask: 0x0018_0000,
    lot_drive: 0x0040_0000,
    other_mask: 0x0106_0000,
    in_box: 0x400,
    follower_end_mask: 0x1E0,
    snap_speed: 0.5,
    lanes: 4,
};

/// Stack arguments of `0x71f170`.
pub const ARGS: usize = 8;
const _: () = assert!(FACTS.stack_bytes as usize == 4 * ARGS);
const _: () = assert!(FACTS.arg_out < ARGS && FACTS.arg_entry < ARGS);

/// A step above this is not a car sub-step (the engine caps `h` at 0.1).
pub const MAX_H: f32 = 0.1;
/// A speed above this (units per dt) is not a car.
pub const MAX_SPEED: f32 = 2000.0;
/// Any other field beyond this magnitude is treated as corrupt.
pub const MAX_FIELD: f32 = 1.0e6;
/// Pointers below this (or above [`MAX_PTR`]) are never dereferenced.
pub const MIN_PTR: u32 = 0x1_0000;
/// See [`MIN_PTR`].
pub const MAX_PTR: u32 = 0xFFFF_0000;

/// Guard bit 0 (exact set, default on): leader in a wait state (`flags &
/// 0x1E0`). Every position hold of the integrator is inside a wait block
/// and applies only to cars with `v = v' = 0`, so this mostly changes
/// nothing: it is the tripwire for "no car is held while it still has
/// speed" [V branches, I completeness].
pub const GUARD_WAIT: u32 = 1 << 0;
/// Guard bit 1 (exact set, default on): leader changing lanes (`flags &
/// 0x3000`): the one case where the integrator moves a moving car less
/// than `h·v'` (the lane-change projection) [V].
pub const GUARD_LANE_CHANGE: u32 = 1 << 1;
/// Guard bit 2 (default on): leader's stop line binding (`0x10`, set only
/// by pass A: "braking for a stop line").
pub const GUARD_STOP_LINE_BINDING: u32 = 1 << 2;
/// Guard bit 3 (default on): leader released (`0x200`).
pub const GUARD_RELEASED: u32 = 1 << 3;
/// Guard bit 4 (default on): leader arriving (bits 19, 20, `0x180000`).
pub const GUARD_ARRIVAL: u32 = 1 << 4;
/// Guard bit 5 (default on): leader in lot drive (bit 22, `0x400000`).
pub const GUARD_LOT_DRIVE: u32 = 1 << 5;
/// Guard bit 6 (default on): the leader's slot position equals the
/// lane-end parameter of the follower's lane (or the table cannot be read
/// safely).
pub const GUARD_LANE_END: u32 = 1 << 6;
/// Guard bit 7 (default OFF): leader `+0x188 != FLT_MAX` (a point where it
/// must stop lies within its reach) [V]. Advised against as a guard:
/// `FLT_MAX` for every stopped car; bit 4 is the "braking for a stop line"
/// signal.
pub const GUARD_STOP_POINT: u32 = 1 << 7;
/// Guard bit 8 (default OFF): leader in stop mode (bit 0) without its own
/// leader binding (bit 2); its `v'` from the formula is already exact.
pub const GUARD_STOP_MODE: u32 = 1 << 8;
/// Guard bit 9 (default OFF): leader bits 17, 18, 24 (`0x1060000`:
/// pull-out, bit 18, path end / U-turn); these carry the full distance.
pub const GUARD_OTHER: u32 = 1 << 9;
/// Guard bit 10 (default OFF): leader in a box (bit 10, `0x400`); never a
/// slot leader at this site, its "seen" counter is the tripwire.
pub const GUARD_IN_BOX: u32 = 1 << 10;
/// Guard bit 11 (FOLLOWER, default on): follower `flags & 0x1E0`
/// withholds the "not following" conversion; the value credit may still
/// apply.
pub const GUARD_FOLLOWER: u32 = 1 << 11;
/// Every known guard bit.
pub const GUARD_ALL: u32 = 0xFFF;
/// The default mask: the analyst's minimal set to ship (bits 0..6) and the
/// follower rule.
pub const GUARD_DEFAULT: u32 = 0x7F | GUARD_FOLLOWER;
/// The exact set: must stay on in any real run.
pub const GUARD_EXACT: u32 = GUARD_WAIT | GUARD_LANE_CHANGE;
/// The leader guards (bits 0..10) refuse the credit itself.
pub const GUARD_LEADER: u32 = 0x7FF;

// ---------------------------------------------------------------------------
// Settings.

/// Which leader speed the credit uses.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum CreditMode {
    /// `v'`, the leader's next speed exactly as pass C computes it,
    /// including the stop-mode snap.
    #[default]
    Next = 0,
    /// The leader's speed `+0x15c` without the update. DIAGNOSTIC ONLY:
    /// it credits a braking leader with travel it will not make (4 to 18
    /// times the overlaps in the sandbox, §36.20).
    Current = 1,
    /// `max(0, v − decel·h)`, 0 if `<= 0.5`: what the leader covers even
    /// braking at its limit. DIAGNOSTIC ONLY: in the sandbox (§36.20, a
    /// variant without the 0.5 snap) it still over-credited and gained
    /// least.
    Floor = 2,
}

impl CreditMode {
    /// `next`, `current` or `floor` (ASCII case-insensitive, trimmed).
    #[must_use]
    pub fn parse(v: &str) -> Option<Self> {
        let v = v.trim();
        [Self::Next, Self::Current, Self::Floor]
            .into_iter()
            .find(|m| v.eq_ignore_ascii_case(m.name()))
    }

    /// The name in the environment and in the log.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Next => "next",
            Self::Current => "current",
            Self::Floor => "floor",
        }
    }

    /// The mode of a stored word (`Next` for anything unknown).
    #[must_use]
    pub const fn from_word(v: u32) -> Self {
        match v {
            1 => Self::Current,
            2 => Self::Floor,
            _ => Self::Next,
        }
    }
}

/// The session's leader credit settings.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LeaderCreditConfig {
    /// [`LEADER_CREDIT_ENV`] set (`c` or `probe`).
    pub requested: bool,
    /// Strength `c` in `(0, 1]`; `0` = `probe`.
    pub c: f32,
    /// [`LEADER_CREDIT_MODE_ENV`].
    pub mode: CreditMode,
    /// [`LEADER_CREDIT_VALUE_ENV`] (`true` = return `g + C`).
    pub value: bool,
    /// [`LEADER_CREDIT_GUARD_ENV`].
    pub guard: u32,
    /// §36.30 [`LEADER_CREDIT_VERIFY_ENV`]: the verify mode (count only).
    pub verify: bool,
    /// §36.30 [`LEADER_CREDIT_ALT_ENV`]: `true` (default) = the credit is
    /// alternated with the §36.27 blocks; `false` = applied in both phases.
    pub alt: bool,
}

/// An invalid leader credit setting.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LeaderEnvError {
    /// Variable name.
    pub var: &'static str,
    /// Raw value (empty when the variable is valid only with another).
    pub value: String,
    /// What was expected.
    pub why: &'static str,
}

impl core::fmt::Display for LeaderEnvError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{}={:?}: {}", self.var, self.value, self.why)
    }
}

/// Parses a guard mask: `0x`-prefixed hex or decimal, at most [`GUARD_ALL`].
#[must_use]
pub fn parse_guard(v: &str) -> Option<u32> {
    let v = v.trim();
    let n = if let Some(h) = v.strip_prefix("0x").or_else(|| v.strip_prefix("0X")) {
        u32::from_str_radix(h, 16).ok()?
    } else {
        v.parse::<u32>().ok()?
    };
    (n & !GUARD_ALL == 0).then_some(n)
}

/// Parses a strength: `probe` (0) or a finite float in `(0, 1]`.
#[must_use]
pub fn parse_strength(v: &str) -> Option<f32> {
    let v = v.trim();
    if v.eq_ignore_ascii_case("probe") {
        return Some(0.0);
    }
    let c = v.parse::<f32>().ok()?;
    (c.is_finite() && c > 0.0 && c <= 1.0).then_some(c)
}

impl Default for LeaderCreditConfig {
    fn default() -> Self {
        Self::OFF
    }
}

impl LeaderCreditConfig {
    /// Not requested (the defaults a request starts from: mode `next`,
    /// value credit on, every guard on).
    pub const OFF: Self = Self {
        requested: false,
        c: 0.0,
        mode: CreditMode::Next,
        value: true,
        guard: GUARD_DEFAULT,
        verify: false,
        alt: true,
    };

    /// Reads the six variables (`get` = variable lookup). Valid on any
    /// preset and with any other setting.
    ///
    /// # Errors
    /// The first invalid value, or a mode / value / guard / verify / alt
    /// variable without [`LEADER_CREDIT_ENV`]; [`LEADER_CREDIT_ALT_ENV`]
    /// also without a strength above 0 or without `SC13_ALT_BLOCK_MIN`.
    pub fn from_env(get: impl Fn(&str) -> Option<String>) -> Result<Self, LeaderEnvError> {
        let err = |var, value: String, why| LeaderEnvError { var, value, why };
        let Some(raw) = get(LEADER_CREDIT_ENV) else {
            for var in [
                LEADER_CREDIT_MODE_ENV,
                LEADER_CREDIT_VALUE_ENV,
                LEADER_CREDIT_GUARD_ENV,
                LEADER_CREDIT_VERIFY_ENV,
                LEADER_CREDIT_ALT_ENV,
            ] {
                if let Some(v) = get(var) {
                    return Err(err(var, v, "valid only with SC13_LEADER_CREDIT"));
                }
            }
            return Ok(Self::default());
        };
        let c = parse_strength(&raw).ok_or_else(|| {
            err(
                LEADER_CREDIT_ENV,
                raw.clone(),
                "expected a strength in (0, 1] or probe",
            )
        })?;
        let mode = match get(LEADER_CREDIT_MODE_ENV) {
            None => CreditMode::Next,
            Some(v) => CreditMode::parse(&v).ok_or_else(|| {
                err(
                    LEADER_CREDIT_MODE_ENV,
                    v.clone(),
                    "expected next, current or floor",
                )
            })?,
        };
        let value = match get(LEADER_CREDIT_VALUE_ENV) {
            None => true,
            Some(v) => match v.trim() {
                "1" => true,
                "0" => false,
                _ => return Err(err(LEADER_CREDIT_VALUE_ENV, v, "expected 0 or 1")),
            },
        };
        let guard = match get(LEADER_CREDIT_GUARD_ENV) {
            None => GUARD_DEFAULT,
            Some(v) => parse_guard(&v).ok_or_else(|| {
                err(
                    LEADER_CREDIT_GUARD_ENV,
                    v.clone(),
                    "expected a mask of bits 0..11 (0x87f = default, 0xfff = all), hex with 0x or decimal",
                )
            })?,
        };
        let verify = match get(LEADER_CREDIT_VERIFY_ENV) {
            None => false,
            Some(v) => match v.trim() {
                "1" => true,
                _ => {
                    return Err(err(LEADER_CREDIT_VERIFY_ENV, v, "expected 1 (unset = off)"));
                }
            },
        };
        let alt = match get(LEADER_CREDIT_ALT_ENV) {
            None => true,
            Some(v) => {
                let on = match v.trim() {
                    "1" => true,
                    "0" => false,
                    _ => return Err(err(LEADER_CREDIT_ALT_ENV, v, "expected 0 or 1")),
                };
                if c <= 0.0 {
                    return Err(err(
                        LEADER_CREDIT_ALT_ENV,
                        v,
                        "valid only with SC13_LEADER_CREDIT at a strength above 0 (probe is never alternated)",
                    ));
                }
                if get(crate::alt_block::ALT_BLOCK_MIN_ENV).is_none() {
                    return Err(err(
                        LEADER_CREDIT_ALT_ENV,
                        v,
                        "valid only with SC13_ALT_BLOCK_MIN",
                    ));
                }
                on
            }
        };
        Ok(Self {
            requested: true,
            c,
            mode,
            value,
            guard,
            verify,
            alt,
        })
    }

    /// `true` if the game may see a changed result: a strength above 0.
    /// `probe` only calls the original and counts, like the §36.17 cull
    /// counter, so it keeps a session pure vanilla.
    #[must_use]
    pub fn changes_game(&self) -> bool {
        self.requested && self.c > 0.0
    }

    /// The settings the decision uses.
    #[must_use]
    pub const fn settings(&self) -> Settings {
        Settings {
            c: self.c,
            mode: self.mode,
            value: self.value,
            guard: self.guard,
        }
    }
}

impl core::fmt::Display for LeaderCreditConfig {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        if !self.requested {
            return f.write_str("off");
        }
        self.settings().fmt(f)?;
        // §36.30: only when set, so every line is unchanged without them.
        if !self.alt {
            f.write_str(", alternated 0")?;
        }
        if self.verify {
            f.write_str(", verify 1")?;
        }
        Ok(())
    }
}

/// What [`decide`] needs of the configuration.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    /// Strength (`0` = probe).
    pub c: f32,
    /// Leader speed used.
    pub mode: CreditMode,
    /// Return `g + C` when the follower keeps its leader.
    pub value: bool,
    /// Guard mask.
    pub guard: u32,
}

impl core::fmt::Display for Settings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        if self.c > 0.0 {
            write!(f, "c {}", self.c)?;
        } else {
            f.write_str("probe (c 0)")?;
        }
        write!(
            f,
            ", mode {}, value {}, guard {:#05x}",
            self.mode.name(),
            u8::from(self.value),
            self.guard
        )?;
        if self.c > 0.0 && self.guard & GUARD_EXACT != GUARD_EXACT {
            f.write_str(" (EXACT SET OFF: comparison run only)")?;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// The pure part.

/// `true` if every value is finite.
fn finite(v: &[f32]) -> bool {
    v.iter().all(|x| x.is_finite())
}

/// The leader's next speed exactly as pass C computes it (`0x71db30`, then
/// the integrator's stop-mode snap), in single precision and in the same
/// order. `flags` = the leader's `+0x40`.
#[must_use]
pub fn leader_next_speed(v: f32, target: f32, brake: f32, accel: f32, h: f32, flags: u32) -> f32 {
    let mut vn = if v > target {
        let a = v - brake;
        if a > target { a } else { target }
    } else if target > v {
        let a = v + accel * h;
        if a < target { a } else { target }
    } else {
        v
    };
    if flags & FACTS.flag_stop != 0 && vn <= FACTS.snap_speed {
        vn = 0.0;
    }
    vn
}

/// The speed the credit uses in `mode`, or `None` when an input is out of
/// the plausible range (non-finite, negative speed / target / brake / accel
/// / decel, a speed above [`MAX_SPEED`], `h` outside `(0, 0.1]`, or a brake
/// above `decel·h`, which no car processed by `0x735300` can have [V]).
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn credit_speed(
    v: f32,
    target: f32,
    brake: f32,
    accel: f32,
    decel: f32,
    flags: u32,
    h: f32,
    mode: CreditMode,
) -> Option<f32> {
    if !finite(&[v, target, brake, accel, decel, h])
        || !(h > 0.0 && h <= MAX_H)
        || v < 0.0
        || target < 0.0
        || brake < 0.0
        || accel < 0.0
        || decel < 0.0
        || v > MAX_SPEED
        || target > MAX_SPEED
        || accel > MAX_FIELD
        || decel > MAX_FIELD
        || brake > decel * h
    {
        return None;
    }
    let s = match mode {
        CreditMode::Next => leader_next_speed(v, target, brake, accel, h, flags),
        CreditMode::Current => v,
        CreditMode::Floor => {
            let lb = v - decel * h;
            if lb <= FACTS.snap_speed { 0.0 } else { lb }
        }
    };
    Some(if s > 0.0 { s } else { 0.0 })
}

/// The credit `c · (h · v_mode)` (metres): the distance the leader vacates
/// in this sub-step, scaled. `0` for `c <= 0` (probe), a stopped leader, or
/// any input [`credit_speed`] rejects. Never negative, never above `c · (h ·
/// max(v, target))`.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn credit(
    v: f32,
    target: f32,
    brake: f32,
    accel: f32,
    decel: f32,
    flags: u32,
    h: f32,
    c: f32,
    mode: CreditMode,
) -> f32 {
    if !(c > 0.0 && c <= 1.0) {
        return 0.0;
    }
    match credit_speed(v, target, brake, accel, decel, flags, h, mode) {
        Some(s) => {
            let x = c * (h * s);
            if x > 0.0 { x } else { 0.0 }
        }
        None => 0.0,
    }
}

/// The leader as the decision sees it.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LeaderView {
    /// `+0x15c` (last sub-step's speed).
    pub v: f32,
    /// `+0x160`.
    pub target: f32,
    /// `+0x168` (× h).
    pub brake: f32,
    /// `+0x34`.
    pub accel: f32,
    /// `+0x38`.
    pub decel: f32,
    /// `+0x40`.
    pub flags: u32,
    /// `+0x188` bits.
    pub stop_line_bits: u32,
    /// The slot position equals the lane-end parameter of the follower's
    /// lane: `Some(true)` / `Some(false)`; `None` = not readable safely.
    pub at_lane_end: Option<bool>,
}

/// The follower as the decision sees it.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FollowerView {
    /// `+0x164` horizon `H`.
    pub horizon: f32,
    /// `+0x16c` own length `L`.
    pub length: f32,
    /// `+0x174` previous binding gap.
    pub prev_gap: f32,
    /// `+0x40` flags.
    pub flags: u32,
}

/// One call as the decision sees it (after the original returned a finite
/// gap with a leader found).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CallView {
    /// The original's gap `g` (st0 rounded to `f32`).
    pub gap: f32,
    /// `veh + 0x29c`.
    pub h: f32,
    /// `veh + 0x2a4` standstill gap `G`.
    pub g_const: f32,
    /// The follower.
    pub follower: FollowerView,
    /// The leader.
    pub leader: LeaderView,
}

/// What the stub does with the original's result.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u32)]
pub enum Action {
    /// `st0` untouched.
    #[default]
    Keep = 0,
    /// `st0 += value` (the credit, `f32` bits).
    Add = 1,
    /// "Not following": `*pOut = -1`, `st0 = FLT_MAX`.
    Drop = 2,
}

/// How far the evaluation of one call got.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Eval {
    /// Not evaluated yet.
    #[default]
    None,
    /// The gap is NaN / infinite (or `FLT_MAX` reaching Rust).
    NonFinite,
    /// A pointer or the `pOut` / `transIdx` consistency check failed.
    Abi,
    /// `g <= 0`: inside the standstill gap; vanilla.
    Standstill,
    /// `h` non-finite or outside `(0, 0.1]`.
    BadH,
    /// A field is non-finite or out of range.
    BadField,
    /// The leader's brake is above `decel·h` (an assumption broken).
    BrakeAboveCap,
    /// Fully evaluated.
    Evaluated,
}

/// The outcome of one call.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Decision {
    /// What the stub does.
    pub action: Action,
    /// The credit added for [`Action::Add`].
    pub value: f32,
    /// The original's gap.
    pub gap: f32,
    /// How far the evaluation got.
    pub eval: Eval,
    /// `g < -G` (bumper overlap rather than a shortened standstill gap).
    pub below_g: bool,
    /// §36.45: the `G` of the call (`veh + 0x2a4`; 0 when not read or not
    /// finite), for the overlap depth `-G - g`.
    pub g_const: f32,
    /// The follower's `transIdx` (after-credit table index), if readable.
    pub idx: Option<u32>,
    /// `C` (0 when refused or probe).
    pub credit: f32,
    /// `C` at strength 1 with the same guards (the probe estimate).
    pub credit_full: f32,
    /// `h · v'` of the leader (mode `next`, strength 1).
    pub hv_next: f32,
    /// Leader tests (guard bits 0..10) that hold, whatever the mask.
    pub seen: u32,
    /// Those of them in the mask: they refused the credit.
    pub refused: u32,
    /// `C` was cut by the `c·h·2000` or horizon cap.
    pub clamped: bool,
    /// Converted to "not following".
    pub flip: bool,
    /// Would convert at strength 1 (same guards).
    pub flip_full: bool,
    /// The conversion held only because of the hysteresis reach.
    pub hyst_kept: bool,
    /// The follower guard withheld a conversion.
    pub follower_held: bool,
}

impl Decision {
    /// An untouched result.
    #[must_use]
    pub fn keep(gap: f32, eval: Eval) -> Self {
        Self {
            gap,
            eval,
            ..Self::default()
        }
    }

    /// The stub's return value: `eax` = value bits, `edx` = action.
    #[must_use]
    pub fn encode(&self) -> u64 {
        let bits = if self.action == Action::Add {
            self.value.to_bits()
        } else {
            0
        };
        (u64::from(self.action as u32) << 32) | u64::from(bits)
    }

    /// `true` if the game sees a changed result.
    #[must_use]
    pub fn applied(&self) -> bool {
        self.action != Action::Keep
    }
}

/// Every leader test (guard bits 0..10) that holds for `l`, whatever the
/// mask (the "seen" counters); `& guard` gives the refusals.
#[must_use]
pub fn leader_states(l: &LeaderView) -> u32 {
    let f = FACTS;
    let mut r = 0;
    for (bit, on) in [
        (GUARD_WAIT, l.flags & f.wait_mask != 0),
        (GUARD_LANE_CHANGE, l.flags & f.lane_change_mask != 0),
        (GUARD_STOP_LINE_BINDING, l.flags & f.stop_line_binding != 0),
        (GUARD_RELEASED, l.flags & f.released != 0),
        (GUARD_ARRIVAL, l.flags & f.arrival_mask != 0),
        (GUARD_LOT_DRIVE, l.flags & f.lot_drive != 0),
        (GUARD_LANE_END, l.at_lane_end != Some(false)),
        (GUARD_STOP_POINT, l.stop_line_bits != f.flt_max_bits),
        (
            GUARD_STOP_MODE,
            l.flags & f.flag_stop != 0 && l.flags & f.flag_binding == 0,
        ),
        (GUARD_OTHER, l.flags & f.other_mask != 0),
        (GUARD_IN_BOX, l.flags & f.in_box != 0),
    ] {
        if on {
            r |= bit;
        }
    }
    r
}

/// The decision for one call whose original found a leader at gap `x.gap`.
#[must_use]
pub fn decide(x: &CallView, s: &Settings) -> Decision {
    let g = x.gap;
    if !g.is_finite() || g.to_bits() == FACTS.flt_max_bits {
        return Decision::keep(g, Eval::NonFinite);
    }
    let mut d = Decision::keep(g, Eval::None);
    d.below_g = x.g_const.is_finite() && g < -x.g_const;
    if x.g_const.is_finite() {
        d.g_const = x.g_const;
    }
    if g <= 0.0 {
        d.eval = Eval::Standstill;
        return d;
    }
    if !(x.h.is_finite() && x.h > 0.0 && x.h <= MAX_H) {
        d.eval = Eval::BadH;
        return d;
    }
    let fo = &x.follower;
    let l = &x.leader;
    let fields = [
        x.g_const,
        fo.horizon,
        fo.length,
        fo.prev_gap,
        l.v,
        l.target,
        l.brake,
        l.accel,
        l.decel,
    ];
    if !finite(&fields) || fields.iter().any(|v| v.abs() > MAX_FIELD) {
        d.eval = Eval::BadField;
        return d;
    }
    if l.brake > l.decel * x.h {
        d.eval = Eval::BrakeAboveCap;
        return d;
    }
    let Some(vn) = credit_speed(
        l.v,
        l.target,
        l.brake,
        l.accel,
        l.decel,
        l.flags,
        x.h,
        CreditMode::Next,
    ) else {
        d.eval = Eval::BadField;
        return d;
    };
    d.eval = Eval::Evaluated;
    d.hv_next = x.h * vn;
    d.seen = leader_states(l);
    d.refused = d.seen & s.guard & GUARD_LEADER;
    // Caps: a speed above MAX_SPEED is not a car, and the credit never
    // exceeds the follower's own horizon.
    let cap = |c: f32, raw: f32| -> (f32, bool) {
        let mut v = raw;
        let mut clamped = false;
        let hi = c * (x.h * MAX_SPEED);
        if v > hi {
            v = hi;
            clamped = true;
        }
        let horizon = if fo.horizon > 0.0 { fo.horizon } else { 0.0 };
        if v > horizon {
            v = horizon;
            clamped = true;
        }
        (if v > 0.0 { v } else { 0.0 }, clamped)
    };
    let raw = |c: f32| {
        credit(
            l.v, l.target, l.brake, l.accel, l.decel, l.flags, x.h, c, s.mode,
        )
    };
    let (c_full, _) = if d.refused == 0 {
        cap(1.0, raw(1.0))
    } else {
        (0.0, false)
    };
    let (c, clamped) = if d.refused == 0 && s.c > 0.0 {
        cap(s.c, raw(s.c))
    } else {
        (0.0, false)
    };
    d.credit = c;
    d.credit_full = c_full;
    d.clamped = clamped;
    // The callee's own reach, hysteresis included [V].
    let f = FACTS;
    let mut reach = fo.horizon;
    if fo.flags & f.flag_binding != 0 {
        let xr = fo.prev_gap + x.g_const + fo.length;
        if xr > reach {
            reach = xr;
        }
    }
    let thr = reach - x.g_const - fo.length;
    let thr_plain = fo.horizon - x.g_const - fo.length;
    let held = s.guard & GUARD_FOLLOWER != 0 && fo.flags & f.follower_end_mask != 0;
    let drops = |cx: f32| cx > 0.0 && g + cx >= thr;
    d.flip_full = drops(c_full) && !held;
    if c > 0.0 {
        let dr = drops(c);
        d.hyst_kept = !dr && g + c >= thr_plain;
        d.follower_held = dr && held;
        if dr && !held {
            d.flip = true;
            d.action = Action::Drop;
        } else if s.value {
            d.action = Action::Add;
            d.value = c;
        }
    }
    d
}

/// The leader's slot position equals the lane-end parameter of the
/// follower's lane (`f32` bit compare). `table` / `table_end` = the vector
/// at `veh + 0x21c` / `+0x220`; `read` is a FAIL-CLOSED reader (`None` =
/// not readable): this is the only read of memory the original did not
/// just dereference. `None` on any doubt (bad range, link, dir or lane, an
/// unreadable word): the lane-end guard then refuses.
#[must_use]
pub fn at_lane_end(
    read: &impl Fn(u32) -> Option<u32>,
    table: u32,
    table_end: u32,
    link: u32,
    dir: u32,
    lane: u8,
    pos_bits: u32,
) -> Option<bool> {
    let f = FACTS;
    let lane = i8::from_ne_bytes([lane]);
    if !(MIN_PTR..MAX_PTR).contains(&table)
        || table_end < table
        || table_end > MAX_PTR
        || dir > 1
        || lane < 0
        || u32::from(lane.unsigned_abs()) >= f.lanes
        || link > 0x00FF_FFFF
    {
        return None;
    }
    let len = table_end - table;
    let rec = link.checked_mul(f.lane_end_stride)?;
    if rec.checked_add(f.lane_end_stride)? > len {
        return None;
    }
    let i = ((dir ^ 1) * f.lanes + u32::from(lane.unsigned_abs())) * 4;
    if i + 4 > f.lane_end_stride {
        return None;
    }
    Some(read(table + rec + i)? == pos_bits)
}

/// `true` for a pointer the decision may dereference.
#[must_use]
pub fn ptr_ok(p: u32) -> bool {
    (MIN_PTR..MAX_PTR).contains(&p) && p.is_multiple_of(4)
}

/// §36.29: the pointer and `pOut` / `transIdx` consistency checks of
/// [`evaluate`] (one read: `*pOut`, after the pointer checks), for the OFF
/// path: a leader was found and the arguments are what the decision
/// expects. `evaluate` keeps its own inline copy, so the ON path's code is
/// the code of §36.28 (the release listing walk of §36.29); the
/// equivalence test runs both on every ABI case.
#[must_use]
pub fn abi_ok(read: &impl Fn(u32) -> u32, args: &[u32; ARGS]) -> bool {
    let f = FACTS;
    let a = |i: usize| args.get(i).copied().unwrap_or(0);
    let (fol, lead, out) = (a(f.arg_follower), a(f.arg_leader), a(f.arg_out));
    ptr_ok(fol)
        && ptr_ok(lead)
        && fol != lead
        && out == fol.wrapping_add(f.leader_slot)
        && read(out) == a(f.arg_leader_idx)
        && a(f.arg_leader_idx) != f.not_found
}

/// Evaluates one call whose original returned `gap_bits` (not `FLT_MAX`):
/// reads only the fields of [`FACTS`] through `read` (fields of the
/// vehicle, both agents and the entry, which the original has just used),
/// and the lane-end table word through the fail-closed `table_read`;
/// checks the pointers and the `pOut` / `transIdx` consistency, then
/// [`decide`]s. `veh` is the verified cartraffic object; `args` the call's
/// eight stack arguments.
#[must_use]
pub fn evaluate(
    read: &impl Fn(u32) -> u32,
    table_read: &impl Fn(u32) -> Option<u32>,
    veh: u32,
    args: &[u32; ARGS],
    gap_bits: u32,
    s: &Settings,
) -> Decision {
    let f = FACTS;
    let gap = f32::from_bits(gap_bits);
    if !gap.is_finite() || gap_bits == f.flt_max_bits {
        return Decision::keep(gap, Eval::NonFinite);
    }
    let a = |i: usize| args.get(i).copied().unwrap_or(0);
    let (entry, fol, lead, out) = (
        a(f.arg_entry),
        a(f.arg_follower),
        a(f.arg_leader),
        a(f.arg_out),
    );
    let fr = |o: u32| f32::from_bits(read(fol.wrapping_add(o)));
    let mut idx = None;
    if ptr_ok(entry) {
        let i = read(entry.wrapping_add(f.entry_idx));
        if i < AFTER_KEYS {
            idx = Some(i);
        }
    }
    let g_const = f32::from_bits(read(veh.wrapping_add(f.veh_g)));
    let abi = ptr_ok(fol)
        && ptr_ok(lead)
        && fol != lead
        && out == fol.wrapping_add(f.leader_slot)
        && read(out) == a(f.arg_leader_idx)
        && a(f.arg_leader_idx) != f.not_found;
    if !abi {
        let mut d = Decision::keep(gap, Eval::Abi);
        d.idx = idx;
        d.below_g = g_const.is_finite() && gap < -g_const;
        if g_const.is_finite() {
            d.g_const = g_const;
        }
        return d;
    }
    let lr = |o: u32| f32::from_bits(read(lead.wrapping_add(o)));
    // The lane-end lookup only when its guard is on (it is the only read
    // outside the two agents and the vehicle's scalar fields).
    let at_end = if s.guard & GUARD_LANE_END != 0 {
        let lane = (read(fol.wrapping_add(f.lane & !3)) >> (8 * (f.lane & 3))) as u8;
        at_lane_end(
            table_read,
            read(veh.wrapping_add(f.veh_lane_end)),
            read(veh.wrapping_add(f.veh_lane_end_end)),
            a(f.arg_link),
            a(f.arg_dir),
            lane,
            a(f.arg_leader_pos),
        )
    } else {
        Some(false)
    };
    let view = CallView {
        gap,
        h: f32::from_bits(read(veh.wrapping_add(f.veh_h))),
        g_const,
        follower: FollowerView {
            horizon: fr(f.horizon),
            length: fr(f.length),
            prev_gap: fr(f.prev_gap),
            flags: read(fol.wrapping_add(f.flags)),
        },
        leader: LeaderView {
            v: lr(f.speed),
            target: lr(f.target),
            brake: lr(f.brake),
            accel: lr(f.accel),
            decel: lr(f.decel),
            flags: read(lead.wrapping_add(f.flags)),
            stop_line_bits: read(lead.wrapping_add(f.stop_line)),
            at_lane_end: at_end,
        },
    };
    let mut d = decide(&view, s);
    d.idx = idx;
    d
}

// ---------------------------------------------------------------------------
// Cells, the after-credit table and the 64-bit totals.

/// Keys of the after-credit table (follower `transIdx`).
pub const AFTER_KEYS: u32 = 16_384;

/// Counter cells. The first five are incremented by the stub itself.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum LeaderCell {
    /// Active calls (stub).
    Calls = 0,
    /// Original returned `FLT_MAX`: no leader in reach (stub).
    FltMax,
    /// Pass-throughs: inactive (outside the cartraffic frame, disarmed,
    /// kill switch) (stub, `lock inc`).
    Inactive,
    /// Pass-throughs: `ecx` is not the cartraffic object (stub).
    OtherThis,
    /// Pass-throughs: not the main thread (stub).
    Thread,
    /// The gap reaching Rust was NaN / infinite.
    NonFinite,
    /// Finite gaps (a leader found).
    Finite,
    /// Finite gaps below zero before any credit (the overlap indicator).
    Negative,
    /// Finite gaps below `-G` (bumper overlap).
    BelowMinusG,
    /// Gaps `<= 0`: vanilla, no credit.
    Standstill,
    /// Pointer or `pOut` / `transIdx` consistency failures.
    AbiMismatch,
    /// `h` refused.
    BadH,
    /// A field refused.
    BadField,
    /// Leader brake above `decel·h`.
    BrakeAboveCap,
    /// Fully evaluated calls.
    Evaluated,
    /// Credit refused by any leader guard in the mask.
    Refused,
    /// Leader test seen (any mask): wait state `0x1E0` (bit 0).
    SeenWait,
    /// Lane change `0x3000` (bit 1).
    SeenLaneChange,
    /// Stop line binding `0x10` (bit 2).
    SeenStopLineBinding,
    /// Released `0x200` (bit 3).
    SeenReleased,
    /// Arrival `0x180000` (bit 4).
    SeenArrival,
    /// Lot drive `0x400000` (bit 5).
    SeenLotDrive,
    /// At the lane end or unreadable (bit 6; only computed with its bit in
    /// the mask).
    SeenLaneEnd,
    /// `+0x188 != FLT_MAX` (bit 7).
    SeenStopPoint,
    /// Stop mode without bit 2 (bit 8).
    SeenStopMode,
    /// Bits 17, 18, 24 (bit 9).
    SeenOther,
    /// In a box, bit 10 (bit 10; the tripwire).
    SeenInBox,
    /// `C > 0`.
    Credited,
    /// `C` cut by a cap.
    Clamped,
    /// `st0 = g + C` returned.
    ValueAdds,
    /// Converted to "not following".
    Flips,
    /// Would convert at strength 1 (the probe estimate).
    FlipsFull,
    /// A conversion prevented by the hysteresis reach only.
    HystKept,
    /// A conversion withheld by the follower guard.
    FollowerHeld,
    /// Finite gaps whose previous call for the same follower was credited.
    AfterCredit,
    /// §36.27: calls reaching the body in an OFF block of the alternation
    /// (strength above 0): the original's result untouched. §36.29: the
    /// call's gap classes are counted too ([`alt_off`]).
    AltOff,
    /// §36.45: finite gaps whose follower was helped by the micro step in
    /// its last speed update ([`crate::micro_step::helped_last`]).
    HelpedLeader,
    /// §36.45: of them below zero.
    HelpedNegative,
    /// §36.45: of them below `-G`.
    HelpedBelowMinusG,
    /// §36.45: `-G <= g < 0` (inside the standstill gap) by depth `-g`
    /// ([`DEPTH_EDGES`]): `[0, 0.05)` m.
    InDepth0,
    /// `[0.05, 0.25)` m.
    InDepth1,
    /// `[0.25, 1)` m.
    InDepth2,
    /// `[1, G]` m.
    InDepth3,
    /// §36.45: `g < -G` (overlap) by the overlap `-G - g`: `[0, 0.05)` m.
    OverDepth0,
    /// `[0.05, 0.25)` m.
    OverDepth1,
    /// `[0.25, 1)` m.
    OverDepth2,
    /// `[1, 3)` m.
    OverDepth3,
    /// `>= 3` m.
    OverDepth4,
    /// §36.45: [`Self::InDepth0`] .. for a helped follower.
    HelpedInDepth0,
    /// See [`Self::HelpedInDepth0`].
    HelpedInDepth1,
    /// See [`Self::HelpedInDepth0`].
    HelpedInDepth2,
    /// See [`Self::HelpedInDepth0`].
    HelpedInDepth3,
    /// §36.45: [`Self::OverDepth0`] .. for a helped follower.
    HelpedOverDepth0,
    /// See [`Self::HelpedOverDepth0`].
    HelpedOverDepth1,
    /// See [`Self::HelpedOverDepth0`].
    HelpedOverDepth2,
    /// See [`Self::HelpedOverDepth0`].
    HelpedOverDepth3,
    /// See [`Self::HelpedOverDepth0`].
    HelpedOverDepth4,
    /// Sum of `C` in mm, low word.
    CreditMmLo,
    /// High word.
    CreditMmHi,
    /// Sum of the leader's `h·v'` in mm, low word.
    LeaderMmLo,
    /// High word.
    LeaderMmHi,
    /// Smallest finite gap (`f32` bits; [`MIN_NONE`] = none).
    MinGap,
    /// Smallest finite gap of a call whose result was changed.
    MinGapCredited,
    /// Smallest finite gap after a credited call of the same follower.
    MinGapAfter,
}

/// Number of [`LeaderCell`]s.
pub const CELLS: usize = LeaderCell::MinGapAfter as usize + 1;
/// Plain counters: the cells before the sums.
pub const COUNTS: usize = LeaderCell::CreditMmLo as usize;
/// Minimum cells.
pub const MINS: usize = 3;
/// "No value" of a minimum cell (`+inf`).
pub const MIN_NONE: u32 = 0x7F80_0000;
const _: () = assert!(CELLS == COUNTS + 4 + MINS);

/// Main thread only: a plain read-modify-write, like the stub's `inc`.
#[inline]
fn bump(c: &AtomicU32) {
    c.store(c.load(Ordering::Relaxed).wrapping_add(1), Ordering::Relaxed);
}

/// The smaller of two minimum-cell values ([`MIN_NONE`] = empty; a NaN is
/// ignored).
#[must_use]
pub fn min_bits(cur: u32, new: u32) -> u32 {
    let b = f32::from_bits(new);
    if b.is_nan() || new == MIN_NONE {
        return cur;
    }
    if cur == MIN_NONE || b < f32::from_bits(cur) {
        new
    } else {
        cur
    }
}

/// Millimetres of a non-negative distance (saturating).
#[must_use]
pub fn to_mm(x: f32) -> u32 {
    if x > 0.0 {
        // Saturating float-to-int conversion; no panic.
        (x * 1000.0 + 0.5) as u32
    } else {
        0
    }
}

/// The counter cells (one static instance; the stub addresses its first
/// cells by offset).
#[repr(C)]
#[derive(Debug)]
pub struct LeaderCells {
    /// [`LeaderCell`] values.
    pub cells: [AtomicU32; CELLS],
}

impl Default for LeaderCells {
    fn default() -> Self {
        Self::new()
    }
}

impl LeaderCells {
    /// Zeroed, minimums empty.
    #[must_use]
    pub const fn new() -> Self {
        let mut cells = [const { AtomicU32::new(0) }; CELLS];
        let mut i = COUNTS + 4;
        while i < CELLS {
            cells[i] = AtomicU32::new(MIN_NONE);
            i += 1;
        }
        Self { cells }
    }

    fn cell(&self, c: LeaderCell) -> &AtomicU32 {
        // `c as usize < CELLS` by construction.
        &self.cells[c as usize]
    }

    /// Increments one cell (main thread).
    pub fn bump(&self, c: LeaderCell) {
        bump(self.cell(c));
    }

    /// One cell's value.
    #[must_use]
    pub fn get(&self, c: LeaderCell) -> u32 {
        self.cell(c).load(Ordering::Relaxed)
    }

    fn add_wide(&self, lo: LeaderCell, hi: LeaderCell, v: u32) {
        let l = self.cell(lo);
        let n = l.load(Ordering::Relaxed).wrapping_add(v);
        l.store(n, Ordering::Relaxed);
        if n < v {
            bump(self.cell(hi));
        }
    }

    fn min(&self, c: LeaderCell, gap: f32) {
        let cell = self.cell(c);
        cell.store(
            min_bits(cell.load(Ordering::Relaxed), gap.to_bits()),
            Ordering::Relaxed,
        );
    }

    /// Takes (reads and resets) every cell.
    #[must_use]
    pub fn take(&self) -> [u32; CELLS] {
        let mut out = [0u32; CELLS];
        for (i, (d, c)) in out.iter_mut().zip(&self.cells).enumerate() {
            *d = c.swap(if i >= COUNTS + 4 { MIN_NONE } else { 0 }, Ordering::AcqRel);
        }
        out
    }

    /// Resets every cell.
    pub fn reset(&self) {
        let _ = self.take();
    }
}

/// The after-credit table: `1` if the last call for the follower (indexed
/// by its `transIdx`) changed the result. Main thread only; the stub clears
/// a follower's byte on its `FLT_MAX` path.
#[repr(C)]
#[derive(Debug)]
pub struct AfterTable {
    /// One byte per `transIdx` below [`AFTER_KEYS`].
    pub bytes: [AtomicU8; AFTER_KEYS as usize],
}

impl Default for AfterTable {
    fn default() -> Self {
        Self::new()
    }
}

impl AfterTable {
    /// All clear.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            bytes: [const { AtomicU8::new(0) }; AFTER_KEYS as usize],
        }
    }

    /// Clears every byte.
    pub fn clear(&self) {
        for b in &self.bytes {
            b.store(0, Ordering::Relaxed);
        }
    }

    /// The previous value for `idx`, and stores `now`.
    pub fn swap(&self, idx: u32, now: bool) -> bool {
        self.bytes
            .get(idx as usize)
            .is_some_and(|b| b.swap(u8::from(now), Ordering::Relaxed) != 0)
    }
}

/// Each leader guard bit, its "seen" counter and its log name, in bit
/// order.
pub const LEADER_TESTS: [(u32, LeaderCell, &str); 11] = [
    (GUARD_WAIT, LeaderCell::SeenWait, "wait"),
    (GUARD_LANE_CHANGE, LeaderCell::SeenLaneChange, "lane change"),
    (
        GUARD_STOP_LINE_BINDING,
        LeaderCell::SeenStopLineBinding,
        "stop line binding",
    ),
    (GUARD_RELEASED, LeaderCell::SeenReleased, "released"),
    (GUARD_ARRIVAL, LeaderCell::SeenArrival, "arrival"),
    (GUARD_LOT_DRIVE, LeaderCell::SeenLotDrive, "lot drive"),
    (GUARD_LANE_END, LeaderCell::SeenLaneEnd, "lane end"),
    (
        GUARD_STOP_POINT,
        LeaderCell::SeenStopPoint,
        "stop point in reach",
    ),
    (
        GUARD_STOP_MODE,
        LeaderCell::SeenStopMode,
        "stop mode w/o bit 2",
    ),
    (GUARD_OTHER, LeaderCell::SeenOther, "bits 17/18/24"),
    (GUARD_IN_BOX, LeaderCell::SeenInBox, "in box"),
];
const _: () = {
    let mut i = 0;
    while i < LEADER_TESTS.len() {
        assert!(LEADER_TESTS[i].0 == 1 << i);
        assert!(LEADER_TESTS[i].1 as usize == LeaderCell::SeenWait as usize + i);
        i += 1;
    }
    assert!(GUARD_LEADER == (1 << LEADER_TESTS.len()) - 1);
    assert!(GUARD_ALL == GUARD_LEADER | GUARD_FOLLOWER);
};

/// §36.45: the upper edges of the depth bins (m): inside the standstill
/// gap the depth is `-g`, in an overlap `-G - g`.
pub const DEPTH_EDGES: [f32; 4] = [0.05, 0.25, 1.0, 3.0];
/// Bins of the inside-gap depth (`[1, G]` is the last).
pub const IN_BINS: usize = 4;
/// Bins of the overlap depth (`>= 3` m is the last).
pub const OVER_BINS: usize = 5;
/// Bin names of the inside-gap depth.
pub const IN_NAMES: [&str; IN_BINS] = ["0..0.05", "0.05..0.25", "0.25..1", "1..G"];
/// Bin names of the overlap depth.
pub const OVER_NAMES: [&str; OVER_BINS] = ["0..0.05", "0.05..0.25", "0.25..1", "1..3", ">=3"];

/// §36.45: the depth bin of `x >= 0` (NaN: the last).
#[must_use]
pub fn depth_bin(x: f32, bins: usize) -> usize {
    let last = bins.saturating_sub(1);
    if x.is_nan() {
        return last;
    }
    let mut i = 0;
    while i < last && DEPTH_EDGES.get(i).is_some_and(|&e| x >= e) {
        i += 1;
    }
    i
}

/// §36.45: the depth and helped cells of one finite gap `gap` (`g_const`:
/// the call's `G`, 0 when unknown; `helped`: the follower was helped by
/// the micro step in its last speed update).
fn record_depth(cells: &LeaderCells, gap: f32, below_g: bool, g_const: f32, helped: bool) {
    use LeaderCell as C;
    if helped {
        cells.bump(C::HelpedLeader);
        if gap < 0.0 {
            cells.bump(C::HelpedNegative);
        }
        if below_g {
            cells.bump(C::HelpedBelowMinusG);
        }
    }
    if gap.is_nan() || gap >= 0.0 {
        return;
    }
    let (base, hbase, x, bins) = if below_g {
        (
            C::OverDepth0,
            C::HelpedOverDepth0,
            -g_const - gap,
            OVER_BINS,
        )
    } else {
        (C::InDepth0, C::HelpedInDepth0, -gap, IN_BINS)
    };
    let b = depth_bin(x, bins);
    if let Some(c) = cells.cells.get(base as usize + b) {
        bump(c);
    }
    if helped && let Some(c) = cells.cells.get(hbase as usize + b) {
        bump(c);
    }
}

/// §36.45: the follower of `idx` was helped by the micro step in its last
/// speed update (its micro-step row says so; `false` without the micro
/// step).
fn helped(idx: Option<u32>) -> bool {
    idx.is_some_and(crate::micro_step::helped_last)
}

/// §36.29: the gap cells of a call with a finite gap in an OFF block (the
/// same cells and tests as the start of [`record`]).
fn record_gap(cells: &LeaderCells, gap: f32, below_g: bool, g_const: f32, idx: Option<u32>) {
    use LeaderCell as C;
    cells.bump(C::Finite);
    if gap < 0.0 {
        cells.bump(C::Negative);
    }
    if below_g {
        cells.bump(C::BelowMinusG);
    }
    cells.min(C::MinGap, gap);
    record_depth(cells, gap, below_g, g_const, helped(idx));
}

/// Counts one evaluated call into `cells` and the after-credit table.
pub fn record(cells: &LeaderCells, after: &AfterTable, d: &Decision) {
    use LeaderCell as C;
    if d.eval == Eval::NonFinite {
        cells.bump(C::NonFinite);
        return;
    }
    cells.bump(C::Finite);
    if d.gap < 0.0 {
        cells.bump(C::Negative);
    }
    if d.below_g {
        cells.bump(C::BelowMinusG);
    }
    cells.min(C::MinGap, d.gap);
    record_depth(cells, d.gap, d.below_g, d.g_const, helped(d.idx));
    if let Some(i) = d.idx
        && after.swap(i, d.applied())
    {
        cells.bump(C::AfterCredit);
        cells.min(C::MinGapAfter, d.gap);
    }
    match d.eval {
        Eval::Standstill => cells.bump(C::Standstill),
        Eval::Abi => cells.bump(C::AbiMismatch),
        Eval::BadH => cells.bump(C::BadH),
        Eval::BadField => cells.bump(C::BadField),
        Eval::BrakeAboveCap => cells.bump(C::BrakeAboveCap),
        Eval::Evaluated => {
            cells.bump(C::Evaluated);
            cells.add_wide(C::LeaderMmLo, C::LeaderMmHi, to_mm(d.hv_next));
            if d.refused != 0 {
                cells.bump(C::Refused);
            }
            for (bit, c, _) in LEADER_TESTS {
                if d.seen & bit != 0 {
                    cells.bump(c);
                }
            }
            if d.credit > 0.0 {
                cells.bump(C::Credited);
                cells.add_wide(C::CreditMmLo, C::CreditMmHi, to_mm(d.credit));
            }
            if d.clamped {
                cells.bump(C::Clamped);
            }
            match d.action {
                Action::Add => cells.bump(C::ValueAdds),
                Action::Drop => cells.bump(C::Flips),
                Action::Keep => {}
            }
            if d.applied() {
                cells.min(C::MinGapCredited, d.gap);
            }
            if d.flip_full {
                cells.bump(C::FlipsFull);
            }
            if d.hyst_kept {
                cells.bump(C::HystKept);
            }
            if d.follower_held {
                cells.bump(C::FollowerHeld);
            }
        }
        Eval::None | Eval::NonFinite => {}
    }
}

/// §36.27: the body in an OFF block of the alternation with a strength
/// above 0: the original's result untouched (what `probe` returns, the
/// stub gets [`Decision::default`]), counted as [`LeaderCell::AltOff`].
/// The follower's after-credit byte is cleared (its last call was not
/// credited), as on the stub's `FLT_MAX` path: one raw read of the entry's
/// `transIdx`. `probe` is never alternated (the caller checks the
/// strength).
///
/// §36.29: the call's gap classes are also counted, so the safety of the
/// credit can be compared ON against OFF inside one run: `NonFinite`, or
/// `Finite` (`leader`) with `Negative`, `BelowMinusG`, `MinGap` and one
/// class cell: `AbiMismatch` (the [`abi_ok`] checks fail), `Standstill`
/// (`g <= 0`), `BadH` (`h` outside `(0, 0.1]`) or `Evaluated`. Reads: `G`
/// (`veh + 0x2a4`), `*pOut` (after the pointer checks) and, for a call
/// with a leader and `g > 0`, `h` (`veh + 0x29c`). Nothing of either
/// agent, so **`Evaluated` here means "a leader, a finite gap above 0 and
/// a valid `h`"**, without [`decide`]'s field checks: an input that
/// [`evaluate`] counts as `BadField` or `BrakeAboveCap` is `Evaluated`
/// here (the two definitions agree whenever those two cells are 0).
/// Not read or counted: the guards, the credit, the hysteresis, `h·v'`,
/// `AfterCredit`.
pub fn alt_off(
    cells: &LeaderCells,
    after: &AfterTable,
    read: &impl Fn(u32) -> u32,
    veh: u32,
    args: &[u32; ARGS],
    gap_bits: u32,
) -> Decision {
    use LeaderCell as C;
    let f = FACTS;
    cells.bump(C::AltOff);
    let entry = args.get(f.arg_entry).copied().unwrap_or(0);
    let mut idx = None;
    if ptr_ok(entry) {
        let i = read(entry.wrapping_add(f.entry_idx));
        if i < AFTER_KEYS {
            let _ = after.swap(i, false);
            idx = Some(i);
        }
    }
    let gap = f32::from_bits(gap_bits);
    if !gap.is_finite() || gap_bits == f.flt_max_bits {
        cells.bump(C::NonFinite);
        return Decision::default();
    }
    let g_const = f32::from_bits(read(veh.wrapping_add(f.veh_g)));
    let below_g = g_const.is_finite() && gap < -g_const;
    let class = if !abi_ok(read, args) {
        C::AbiMismatch
    } else if gap <= 0.0 {
        C::Standstill
    } else {
        let h = f32::from_bits(read(veh.wrapping_add(f.veh_h)));
        if h.is_finite() && h > 0.0 && h <= MAX_H {
            C::Evaluated
        } else {
            C::BadH
        }
    };
    let gc = if g_const.is_finite() { g_const } else { 0.0 };
    record_gap(cells, gap, below_g, gc, idx);
    cells.bump(class);
    Decision::default()
}

/// §36.30: `true` if a call in a frame of phase `off` takes the §36.29
/// OFF path: the frame is OFF and the credit is alternated
/// (`SC13_LEADER_CREDIT_ALT`, default `1`). With `credit_alt = false`
/// every call takes [`evaluate`] + [`record`], in both phases.
#[must_use]
pub const fn credit_off(credit_alt: bool, off: bool) -> bool {
    credit_alt && off
}

/// §36.27: the decision of one call in a block: in an OFF block (`off`)
/// with a strength above 0, [`alt_off`] (§36.29: the gap classified and
/// counted, the result untouched); otherwise [`evaluate`] and
/// [`record`] exactly as without alternation. `probe` (strength 0) is
/// never alternated.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_block(
    off: bool,
    cells: &LeaderCells,
    after: &AfterTable,
    read: &impl Fn(u32) -> u32,
    table_read: &impl Fn(u32) -> Option<u32>,
    veh: u32,
    args: &[u32; ARGS],
    gap_bits: u32,
    s: &Settings,
) -> Decision {
    if off && s.c > 0.0 {
        return alt_off(cells, after, read, veh, args, gap_bits);
    }
    let d = evaluate(read, table_read, veh, args, gap_bits, s);
    record(cells, after, &d);
    d
}

/// §36.27: the `; alt off N` suffix of the leader-credit line (empty
/// unless `on`, so the line is unchanged without alternation).
pub struct AltKept<'a> {
    /// Alternation configured.
    pub on: bool,
    /// The counters.
    pub s: &'a LeaderSnapshot,
}

impl core::fmt::Display for AltKept<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        if self.on {
            write!(f, "; alt off {}", self.s.n(LeaderCell::AltOff))?;
        }
        Ok(())
    }
}

/// §36.28: the counters kept per phase of the §36.27 alternation, in
/// [`LeaderSnapshot::phase`] order (with the minimum gap,
/// [`LeaderSnapshot::phase_min`]). §36.29 appends `Finite` (`leader N`:
/// the calls with a leader and a finite gap).
pub const PHASE_CELLS: [LeaderCell; PHASE_N] = [
    LeaderCell::Evaluated,
    LeaderCell::Negative,
    LeaderCell::BelowMinusG,
    LeaderCell::Finite,
];
/// Number of [`PHASE_CELLS`].
pub const PHASE_N: usize = 4;

/// A copy of the totals.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LeaderSnapshot {
    /// Plain counters ([`LeaderCell`] `0..COUNTS`).
    pub counts: [u64; COUNTS],
    /// Sum of credits, mm.
    pub credit_mm: u64,
    /// Sum of leader `h·v'`, mm.
    pub leader_mm: u64,
    /// Minimum gaps (`f32` bits, [`MIN_NONE`] = none): all, credited,
    /// after a credited call.
    pub mins: [u32; MINS],
    /// Cartraffic frames folded.
    pub frames: u64,
    /// §36.28: [`PHASE_CELLS`] per phase (`[OFF, ON]`, the
    /// `crate::alt_block` slots); 0 without alternation.
    pub phase: [[u64; PHASE_N]; 2],
    /// §36.28: the smallest finite gap per phase (`f32` bits,
    /// [`MIN_NONE`] = none).
    pub phase_min: [u32; 2],
}

impl Default for LeaderSnapshot {
    fn default() -> Self {
        Self {
            counts: [0; COUNTS],
            credit_mm: 0,
            leader_mm: 0,
            mins: [MIN_NONE; MINS],
            frames: 0,
            phase: [[0; PHASE_N]; 2],
            phase_min: [MIN_NONE; 2],
        }
    }
}

impl LeaderSnapshot {
    /// One counter.
    #[must_use]
    pub fn n(&self, c: LeaderCell) -> u64 {
        self.counts.get(c as usize).copied().unwrap_or(0)
    }

    /// §36.29: the evaluated calls whose leader state was read (by
    /// [`evaluate`]): every evaluated call, less those of the OFF phase
    /// when the strength `c` is above 0 (there [`alt_off`] classifies the
    /// gap but reads nothing of the agents and sums no `h·v'`). The denominator of the
    /// mean leader `h·v'` and of the guard line. Equal to the evaluated
    /// count without alternation and with `probe`.
    ///
    /// §36.30: with `SC13_LEADER_CREDIT_ALT=0` the OFF frames take the
    /// full [`evaluate`] path and `alt off` stays 0: nothing is
    /// subtracted. With the credit alternated, every OFF-phase evaluated
    /// call is an [`alt_off`] call, which also counts `alt off`, so `alt
    /// off == 0` implies an OFF evaluated count of 0 in the same window:
    /// the test on `alt off` changes no value of a run that alternates the
    /// credit.
    #[must_use]
    pub fn evaluated_full(&self, c: f32) -> u64 {
        let n = self.n(LeaderCell::Evaluated);
        if c > 0.0 && self.n(LeaderCell::AltOff) > 0 {
            n.saturating_sub(self.phase[crate::alt_block::OFF][0])
        } else {
            n
        }
    }

    /// `self - base` for the counters and sums (saturating); the minimums
    /// are `self`'s (the hourly line passes the hour's own).
    #[must_use]
    pub fn delta(&self, base: &Self) -> Self {
        let mut d = *self;
        for (x, b) in d.counts.iter_mut().zip(base.counts) {
            *x = x.saturating_sub(b);
        }
        for (x, b) in d
            .phase
            .iter_mut()
            .flatten()
            .zip(base.phase.iter().flatten())
        {
            *x = x.saturating_sub(*b);
        }
        d.credit_mm = d.credit_mm.saturating_sub(base.credit_mm);
        d.leader_mm = d.leader_mm.saturating_sub(base.leader_mm);
        d.frames = d.frames.saturating_sub(base.frames);
        d
    }
}

/// 64-bit totals, the run's minimums and the current hour's.
#[derive(Debug)]
pub struct LeaderStats {
    counts: [AtomicU64; COUNTS],
    credit_mm: AtomicU64,
    leader_mm: AtomicU64,
    frames: AtomicU64,
    min_run: [AtomicU32; MINS],
    min_hour: [AtomicU32; MINS],
    phase: [[AtomicU64; PHASE_N]; 2],
    phase_min_run: [AtomicU32; 2],
    phase_min_hour: [AtomicU32; 2],
}

impl Default for LeaderStats {
    fn default() -> Self {
        Self::new()
    }
}

impl LeaderStats {
    /// Zeroed.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            counts: [const { AtomicU64::new(0) }; COUNTS],
            credit_mm: AtomicU64::new(0),
            leader_mm: AtomicU64::new(0),
            frames: AtomicU64::new(0),
            min_run: [const { AtomicU32::new(MIN_NONE) }; MINS],
            min_hour: [const { AtomicU32::new(MIN_NONE) }; MINS],
            phase: [const { [const { AtomicU64::new(0) }; PHASE_N] }; 2],
            phase_min_run: [const { AtomicU32::new(MIN_NONE) }; 2],
            phase_min_hour: [const { AtomicU32::new(MIN_NONE) }; 2],
        }
    }

    /// §36.28: folds one frame's [`PHASE_CELLS`] and its smallest finite
    /// gap into the totals of its phase (`off` = an OFF block). Never
    /// inlined; [`add64`] only.
    #[inline(never)]
    pub fn fold_phase(&self, off: bool, c: &[u32; CELLS]) {
        let k = usize::from(!off);
        for (d, cell) in self.phase[k].iter().zip(PHASE_CELLS) {
            let v = c.get(cell as usize).copied().unwrap_or(0);
            if v != 0 {
                add64(d, u64::from(v));
            }
        }
        let m = c
            .get(LeaderCell::MinGap as usize)
            .copied()
            .unwrap_or(MIN_NONE);
        if m != MIN_NONE {
            for x in [&self.phase_min_run[k], &self.phase_min_hour[k]] {
                x.store(min_bits(x.load(Ordering::Relaxed), m), Ordering::Relaxed);
            }
        }
    }

    /// §36.28: the current hour's smallest gap per phase (`[OFF, ON]`);
    /// starts a new hour.
    #[must_use]
    pub fn take_hour_phase_mins(&self) -> [u32; 2] {
        let mut m = [MIN_NONE; 2];
        for (d, v) in m.iter_mut().zip(&self.phase_min_hour) {
            *d = v.swap(MIN_NONE, Ordering::AcqRel);
        }
        m
    }

    /// Folds one frame's cells. Never inlined; every 64-bit add goes
    /// through [`add64`] (§36.10: no inlined function with two or more
    /// 64-bit atomic adds); zero cells add nothing.
    #[inline(never)]
    pub fn fold(&self, c: &[u32; CELLS]) {
        add64(&self.frames, 1);
        for (d, v) in self.counts.iter().zip(c) {
            if *v != 0 {
                add64(d, u64::from(*v));
            }
        }
        let wide = |lo: LeaderCell| {
            let i = lo as usize;
            let l = c.get(i).copied().unwrap_or(0);
            let h = c.get(i + 1).copied().unwrap_or(0);
            (u64::from(h) << 32) | u64::from(l)
        };
        let cm = wide(LeaderCell::CreditMmLo);
        if cm != 0 {
            add64(&self.credit_mm, cm);
        }
        let lm = wide(LeaderCell::LeaderMmLo);
        if lm != 0 {
            add64(&self.leader_mm, lm);
        }
        for (k, (run, hour)) in self.min_run.iter().zip(&self.min_hour).enumerate() {
            let v = c.get(COUNTS + 4 + k).copied().unwrap_or(MIN_NONE);
            if v != MIN_NONE {
                run.store(min_bits(run.load(Ordering::Relaxed), v), Ordering::Relaxed);
                hour.store(min_bits(hour.load(Ordering::Relaxed), v), Ordering::Relaxed);
            }
        }
    }

    /// The totals and the run's minimums.
    #[must_use]
    pub fn snapshot(&self) -> LeaderSnapshot {
        let mut s = LeaderSnapshot::default();
        for (d, v) in s.counts.iter_mut().zip(&self.counts) {
            *d = v.load(Ordering::Relaxed);
        }
        s.credit_mm = self.credit_mm.load(Ordering::Relaxed);
        s.leader_mm = self.leader_mm.load(Ordering::Relaxed);
        s.frames = self.frames.load(Ordering::Relaxed);
        for (d, v) in s.mins.iter_mut().zip(&self.min_run) {
            *d = v.load(Ordering::Relaxed);
        }
        for (d, v) in s
            .phase
            .iter_mut()
            .flatten()
            .zip(self.phase.iter().flatten())
        {
            *d = v.load(Ordering::Relaxed);
        }
        for (d, v) in s.phase_min.iter_mut().zip(&self.phase_min_run) {
            *d = v.load(Ordering::Relaxed);
        }
        s
    }

    /// The current hour's minimums; starts a new hour.
    #[must_use]
    pub fn take_hour_mins(&self) -> [u32; MINS] {
        let mut m = [MIN_NONE; MINS];
        for (d, v) in m.iter_mut().zip(&self.min_hour) {
            *d = v.swap(MIN_NONE, Ordering::AcqRel);
        }
        m
    }

    /// Zeroes everything.
    pub fn reset(&self) {
        for v in self
            .counts
            .iter()
            .chain([&self.credit_mm, &self.leader_mm, &self.frames])
            .chain(self.phase.iter().flatten())
        {
            v.store(0, Ordering::Relaxed);
        }
        for v in self
            .min_run
            .iter()
            .chain(&self.min_hour)
            .chain(&self.phase_min_run)
            .chain(&self.phase_min_hour)
        {
            v.store(MIN_NONE, Ordering::Relaxed);
        }
    }
}

// ---------------------------------------------------------------------------
// The live state and the frame scope.

/// The stub's switch and the settings the body reads.
#[repr(C)]
#[derive(Debug, Default)]
pub struct LeaderState {
    /// `1` while inside the cartraffic `DtUpdate` with the kill switch
    /// clear (the stub's first test); `0` otherwise.
    pub active: AtomicU32,
    /// `1` while armed (installed and not disarmed).
    pub armed: AtomicU32,
    /// Strength bits.
    pub c_bits: AtomicU32,
    /// [`CreditMode`] word.
    pub mode: AtomicU32,
    /// Value credit on (`1`) / off.
    pub value: AtomicU32,
    /// Guard mask.
    pub guard: AtomicU32,
}

impl LeaderState {
    /// Disarmed.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            active: AtomicU32::new(0),
            armed: AtomicU32::new(0),
            c_bits: AtomicU32::new(0),
            mode: AtomicU32::new(0),
            value: AtomicU32::new(0),
            guard: AtomicU32::new(0),
        }
    }

    /// The settings now.
    #[must_use]
    pub fn settings(&self) -> Settings {
        Settings {
            c: f32::from_bits(self.c_bits.load(Ordering::Relaxed)),
            mode: CreditMode::from_word(self.mode.load(Ordering::Relaxed)),
            value: self.value.load(Ordering::Relaxed) != 0,
            guard: self.guard.load(Ordering::Relaxed),
        }
    }

    /// `true` while armed.
    #[must_use]
    pub fn armed(&self) -> bool {
        self.armed.load(Ordering::Acquire) != 0
    }
}

/// The frame scope, portable (the live slot-8 hook calls it with the
/// statics, the TEB thread id and the kill switch).
pub struct LeaderScope<'a> {
    /// Switch and settings.
    pub state: &'a LeaderState,
    /// Cartraffic identity (its own instance, independent of §36.19).
    pub ident: &'a FastIdent,
    /// Cells.
    pub cells: &'a LeaderCells,
    /// After-credit table.
    pub after: &'a AfterTable,
    /// Totals.
    pub stats: &'a LeaderStats,
}

impl LeaderScope<'_> {
    /// Sets the settings, clears the cells, the table and the totals, and
    /// arms (admit / tests only).
    pub fn arm(&self, s: &Settings) {
        self.state.active.store(0, Ordering::Release);
        self.state.armed.store(0, Ordering::Release);
        self.state.c_bits.store(s.c.to_bits(), Ordering::Relaxed);
        self.state.mode.store(s.mode as u32, Ordering::Relaxed);
        self.state
            .value
            .store(u32::from(s.value), Ordering::Relaxed);
        self.state.guard.store(s.guard, Ordering::Relaxed);
        self.cells.reset();
        self.after.clear();
        self.stats.reset();
        self.state.armed.store(1, Ordering::Release);
    }

    /// Every call passes through from now on (any thread).
    pub fn disarm(&self) {
        self.state.armed.store(0, Ordering::Release);
        self.state.active.store(0, Ordering::Release);
    }

    /// Before the cartraffic `DtUpdate` original: active when armed, `this`
    /// is the recorded cartraffic object on the main thread and the kill
    /// switch is clear. Returns `true` for a cartraffic frame (whatever the
    /// kill switch); then [`Self::end`] must follow.
    pub fn begin(&self, this: u32, tid: u32, tripped: bool) -> bool {
        if !self.state.armed() || !self.ident.is_car_frame(this, tid) {
            return false;
        }
        if !tripped {
            self.state.active.store(1, Ordering::Release);
        }
        true
    }

    /// After the original: inactive, cells folded once per frame.
    pub fn end(&self, began: bool) {
        self.end_phase(began, None);
    }

    /// [`Self::end`]; §36.28 with the §36.27 alternation (`phase` =
    /// `Some(off)`, the frame's phase) also into the totals of the phase.
    pub fn end_phase(&self, began: bool, phase: Option<bool>) {
        self.state.active.store(0, Ordering::Release);
        if began {
            let c = self.cells.take();
            self.stats.fold(&c);
            if let Some(off) = phase {
                self.stats.fold_phase(off, &c);
            }
        }
    }

    /// After the post-tick handler read: records the cartraffic identity.
    pub fn observe(&self, this: u32, handler: u32, tid: u32) {
        if self.state.armed() {
            let _ = self.ident.observe(this, handler, tid);
        }
    }
}

/// The live switch and settings.
pub static STATE: LeaderState = LeaderState::new();
/// The live cells.
pub static CELLS_LIVE: LeaderCells = LeaderCells::new();
/// The live after-credit table.
pub static AFTER: AfterTable = AfterTable::new();
/// The live cartraffic identity.
pub static IDENT: FastIdent = FastIdent::new();
/// The live totals.
pub static STATS: LeaderStats = LeaderStats::new();
/// The settings installed this session (`requested` = installed), for the
/// log lines; set after a successful install, cleared at drain.
pub static INSTALLED: AtomicU32 = AtomicU32::new(0);

/// The live frame scope.
#[must_use]
pub fn scope() -> LeaderScope<'static> {
    LeaderScope {
        state: &STATE,
        ident: &IDENT,
        cells: &CELLS_LIVE,
        after: &AFTER,
        stats: &STATS,
    }
}

// ---------------------------------------------------------------------------
// Log lines (each well under 1,200 bytes).

/// A minimum gap for the log (`none` when empty).
pub struct MinGap(pub u32);

impl core::fmt::Display for MinGap {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        if self.0 == MIN_NONE {
            f.write_str("none")
        } else {
            write!(f, "{:.3}", f32::from_bits(self.0))
        }
    }
}

fn mean_m(mm: u64, n: u64) -> f64 {
    if n == 0 {
        0.0
    } else {
        mm as f64 / n as f64 / 1000.0
    }
}

/// The `leader_credit (...)` line body.
pub struct LeaderReport<'a> {
    /// Counters (whole run or delta, with the matching minimums).
    pub s: &'a LeaderSnapshot,
    /// The installed settings.
    pub cfg: Settings,
}

impl core::fmt::Display for LeaderReport<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        use LeaderCell as C;
        let s = self.s;
        let n = |c| s.n(c);
        write!(
            f,
            "{}; {} cartraffic frames; calls {} (no leader {}, leader {}, non-finite {}); inactive/other this/thread {}/{}/{}; gaps <0 {}, <-G {}, <=0 {}; min gap {} m, credited {} m, after a credit {} m ({} calls); abi {}, bad h {}, bad field {}, brake>decel*h {}; evaluated {}, mean leader h*v' {:.4} m; refused by a guard {}; credited {} (mean {:.4} m, clamped {}); value adds {}; not following {} (c=1: {}), hysteresis kept {}, follower at link end {}",
            self.cfg,
            s.frames,
            n(C::Calls),
            n(C::FltMax),
            n(C::Finite),
            n(C::NonFinite),
            n(C::Inactive),
            n(C::OtherThis),
            n(C::Thread),
            n(C::Negative),
            n(C::BelowMinusG),
            n(C::Standstill),
            MinGap(s.mins[0]),
            MinGap(s.mins[1]),
            MinGap(s.mins[2]),
            n(C::AfterCredit),
            n(C::AbiMismatch),
            n(C::BadH),
            n(C::BadField),
            n(C::BrakeAboveCap),
            n(C::Evaluated),
            mean_m(s.leader_mm, s.evaluated_full(self.cfg.c)),
            n(C::Refused),
            n(C::Credited),
            mean_m(s.credit_mm, n(C::Credited)),
            n(C::Clamped),
            n(C::ValueAdds),
            n(C::Flips),
            n(C::FlipsFull),
            n(C::HystKept),
            n(C::FollowerHeld),
        )
    }
}

/// §36.45: the `leader_credit depth (...)` line body: the calls with a
/// leader inside the standstill gap (`-G <= g < 0`) and in an overlap
/// (`g < -G`) by depth, and the same for followers the micro step helped
/// in their last speed update.
pub struct DepthReport<'a>(pub &'a LeaderSnapshot);

impl core::fmt::Display for DepthReport<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        use LeaderCell as C;
        let s = self.0;
        let bins =
            |f: &mut core::fmt::Formatter<'_>, base: C, names: &[&str]| -> core::fmt::Result {
                let mut tot = 0u64;
                for i in 0..names.len() {
                    tot += s.counts.get(base as usize + i).copied().unwrap_or(0);
                }
                write!(f, "{tot} [")?;
                for (i, name) in names.iter().enumerate() {
                    let n = s.counts.get(base as usize + i).copied().unwrap_or(0);
                    write!(f, "{}{name} {n}", if i == 0 { "" } else { " " })?;
                }
                f.write_str("]")
            };
        write!(
            f,
            "leader {}; inside the standstill gap (-G <= g < 0) ",
            s.n(C::Finite)
        )?;
        bins(f, C::InDepth0, &IN_NAMES)?;
        f.write_str(" by depth -g (m); overlap (g < -G) ")?;
        bins(f, C::OverDepth0, &OVER_NAMES)?;
        write!(
            f,
            " by depth -G-g (m); follower helped by the micro step in its last speed update: leader {}, gaps <0 {}, <-G {}, inside ",
            s.n(C::HelpedLeader),
            s.n(C::HelpedNegative),
            s.n(C::HelpedBelowMinusG)
        )?;
        bins(f, C::HelpedInDepth0, &IN_NAMES)?;
        f.write_str(", overlap ")?;
        bins(f, C::HelpedOverDepth0, &OVER_NAMES)
    }
}

/// §36.28: the per-phase suffix of the `leader_credit` lines with the
/// §36.27 alternation (`on` = configured; empty otherwise): `; on:
/// evaluated N, gaps <0 N, <-G N, min gap X m, leader N ; off: evaluated
/// N, gaps <0 N, <-G N, min gap X m, leader N` (§36.29 appends `leader`,
/// the calls with a leader and a finite gap).
///
/// §36.29: in the `off:` part of a run with a strength above 0,
/// `evaluated` means "a leader, a finite gap above 0 and a valid `h`",
/// WITHOUT the leader and follower field checks ([`alt_off`]); it equals
/// the ON definition whenever `bad field` and `brake>decel*h` are 0.
/// Compare the phases by rates per `leader` (`gaps <0 / leader`, `<-G /
/// leader`), not per `evaluated`.
pub struct LeaderAlt<'a> {
    /// Alternation configured.
    pub on: bool,
    /// The counters (whole run, or a delta with the hour's minimums).
    pub s: &'a LeaderSnapshot,
}

impl core::fmt::Display for LeaderAlt<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        if !self.on {
            return Ok(());
        }
        let [off, on] = self.s.phase;
        let [m_off, m_on] = self.s.phase_min;
        write!(
            f,
            "; on: evaluated {}, gaps <0 {}, <-G {}, min gap {} m, leader {} ; off: evaluated {}, gaps <0 {}, <-G {}, min gap {} m, leader {}",
            on[0],
            on[1],
            on[2],
            MinGap(m_on),
            on[3],
            off[0],
            off[1],
            off[2],
            MinGap(m_off),
            off[3],
        )
    }
}

/// The `leader_credit guards (...)` line body: how often each leader test
/// held on an evaluated call (whatever the mask), which of them are in the
/// mask, and the follower rule.
pub struct GuardReport<'a> {
    /// Counters (whole run or delta).
    pub s: &'a LeaderSnapshot,
    /// The installed settings (the mask; §36.29: the strength, for the
    /// number of calls whose leader was tested).
    pub cfg: Settings,
}

impl core::fmt::Display for GuardReport<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "mask {:#05x}; leader tests seen on {} evaluated calls (* = in the mask, refuses):",
            self.cfg.guard,
            self.s.evaluated_full(self.cfg.c)
        )?;
        for (i, (bit, c, name)) in LEADER_TESTS.iter().enumerate() {
            write!(
                f,
                "{} {}{} {}",
                if i == 0 { "" } else { "," },
                name,
                if self.cfg.guard & bit != 0 { "*" } else { "" },
                self.s.n(*c)
            )?;
        }
        write!(
            f,
            "; refused {}; follower at link end{} {} (conversion withheld)",
            self.s.n(LeaderCell::Refused),
            if self.cfg.guard & GUARD_FOLLOWER != 0 {
                "*"
            } else {
                ""
            },
            self.s.n(LeaderCell::FollowerHeld)
        )
    }
}

/// §36.30: the verify mode (count only).
pub mod verify;

/// The live stub, its body and the frame-scope calls (x86 Windows only).
#[cfg(all(target_os = "windows", target_arch = "x86"))]
pub mod live;

#[cfg(test)]
mod tests;
