//! §36.59 class time (`SC13_CLASS_TIME=1`, count only): every car step's
//! game time and distance at the speed update `0x733ada`, by the car's
//! class, by its motion and by its speed, on the regular step, the fine
//! step (`SC13_CAR_STEP_MAX`) and with the micro step (`SC13_MICRO_STEP`,
//! `SC13_STEP_FIX=helper`), where it also splits the time by what the
//! helper did with the car (helped, started, or left to the game and why).
//! Count only: every original runs with its own arguments and its result
//! is returned untouched (the §36.17 cull-counter rule, as
//! `SC13_DELAY_COUNT=1`).
//!
//! **Where it runs.** No patch site of its own:
//!
//! - the speed update `0x733ada` (`0x71db30`, pass C) through the §36.41
//!   delay instrument's stub (`delay_count::live::move_stub`, installed with
//!   `MASK_MICRO | MASK_SERIAL` as the micro step does): without the micro
//!   step this module publishes its own callee
//!   ([`live::class_callee`], `set_move_callee`), which reads the car,
//!   calls the verified `0x71db30` with the game's `ecx` and arguments and
//!   reads the car again; with the micro step its R1 body
//!   (`micro_step::live`) does the same around the helper's own R1 and
//!   learns what the helper did from the history's sink
//!   ([`crate::micro_step::history::Acc`], the helper's existing reasons);
//!   the sub-step serial of `0x7360b7` (the delay instrument's serial
//!   stub) gives the generation of the forced-brake marks;
//! - Part 2, the forced brakes: the §36.46 C look-ahead probe's stub at
//!   `0x735547` (its Rust body) and the §36.21 leader-gap stub at
//!   `0x73557a` (one conditional stdcall in its asm, both result paths):
//!   exactly one of the two runs for every car that reaches car-following's
//!   binding code, with bits 15 / 16 intact (Q23 §2). Counted only when
//!   both stubs are installed (`SC13_LOOKAHEAD_PROBE=1` and a leader-credit
//!   setting, `SC13_LEADER_CREDIT=probe` for a count-only run).
//!
//! **Storage.** Statics only: per-frame `u32` cells (time and distance of
//! the main cells as two words, low and high, so no frame can overflow),
//! folded into `u64` totals at the frame's end; a focus bitmap of 32,768
//! legs; one forced-brake mark of two words per `transIdx` (16,384).
//!
//! **Arithmetic.** Integer tests on the flag and speed bits; the time is
//! `quanta(h)` (2^-24 `dt`, as the headway clock) and the distance `h·v'`
//! one SSE single multiply converted through `i32` (as
//! `delay_count::stamps_of`): no x87 instruction in the release i686
//! build (the crate's i686 target has SSE2; the bodies have no `f64` and
//! no float-to-`u64` conversion).
//!
//! Everything here except [`live`] is portable and allocation-free.

use core::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use crate::car_step::add64;
use crate::crossing::headway::{SECONDS_PER_DT, quanta};
use crate::delay_count::{MAX_IDX, plausible, snapped};

/// Environment variable: `1` installs the count (`0` or unset = off).
pub const CLASS_TIME_ENV: &str = "SC13_CLASS_TIME";
/// Environment variable: the focus set, up to [`MAX_FOCUS`] `link:dir`
/// pairs separated by commas (unset = no split). Needs [`CLASS_TIME_ENV`].
pub const CLASS_TIME_LINKS_ENV: &str = "SC13_CLASS_TIME_LINKS";
/// Most pairs in the focus set.
pub const MAX_FOCUS: usize = 16;
/// The largest link of a focus pair (a leg `link·2 | dir` is an `i16`).
pub const MAX_LINK: u32 = 16_383;
/// Legs (`link·2 | dir`, `0..=32767`).
pub const LEGS: usize = 32_768;

// ---------------------------------------------------------------------------
// Facts ([V] Q22 §0, PSEUDO_CAR_STEP, GATE_929DB5E).

/// Agent field offsets the bodies read.
pub mod f {
    /// Agent `+0x40`: flags.
    pub const FLAGS: u32 = 0x40;
    /// Agent `+0x15c`: speed `v` (`f32`, m/dt).
    pub const V: u32 = 0x15c;
    /// Agent `+0x9c`: slot 0 of the leg array, `link·2 | dir` (`i16`): the
    /// current link of a link car; in a box still the approach leg
    /// (GATE_929DB5E: no `0x7295e0` on the box path).
    pub const LEG: u32 = 0x9c;
    /// Entry `+0x10`: `transIdx`.
    pub const TI: u32 = 0x10;
    /// `veh+0x29c`: `h` of this car step (`f32`, `dt` units).
    pub const VEH_H: u32 = 0x29c;
}

/// Flag bits of the classes (Q22 §0).
pub mod b {
    /// Bit 0: stop mode.
    pub const STOP: u32 = 1;
    /// Bit 1: hold.
    pub const HOLD: u32 = 1 << 1;
    /// Bit 2: leader binding.
    pub const LEADER: u32 = 1 << 2;
    /// Bit 4: stop-line binding.
    pub const LINE: u32 = 1 << 4;
    /// Bit 5: the all-way wait.
    pub const WAIT5: u32 = 1 << 5;
    /// Bit 9: released (the bit 9 path of a release).
    pub const RELEASED: u32 = 1 << 9;
    /// Bit 10: in a junction box.
    pub const BOX: u32 = 1 << 10;
    /// Bits 12 / 13: a lane change.
    pub const LANE: u32 = 0x3000;
    /// Bit 17: on a curve (lot or box curve).
    pub const CURVE: u32 = 1 << 17;
    /// Bits 18–20: a reservation approach.
    pub const RESERVE: u32 = 0x7 << 18;
    /// Bit 22: lot-bound.
    pub const LOT: u32 = 1 << 22;
    /// Bits 15 / 16: the forced brakes (courtesy, refused mandatory change).
    pub const FORCED_SHIFT: u32 = 15;
}

// ---------------------------------------------------------------------------
// The setting.

/// The session setting.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ClassConfig {
    /// `SC13_CLASS_TIME=1`.
    pub requested: bool,
    /// The focus legs (`link·2 | dir`), the first [`Self::n_focus`] used.
    pub focus: [u16; MAX_FOCUS],
    /// Pairs in [`Self::focus`] (`0`: no split).
    pub n_focus: u8,
}

/// What is wrong with [`CLASS_TIME_ENV`] or [`CLASS_TIME_LINKS_ENV`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ClassEnvProblem {
    /// Not `0` or `1`.
    #[default]
    Value,
    /// [`CLASS_TIME_LINKS_ENV`] not a list of `link:dir` pairs.
    Links,
    /// [`CLASS_TIME_LINKS_ENV`] without the count.
    LinksAlone,
    /// With §36.16 extra sub-steps.
    Extra,
    /// With the §36.32 part timers.
    PartTime,
    /// With §36.36 two-rate parts.
    TwoRateParts,
}

/// An invalid [`CLASS_TIME_ENV`] value or combination.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClassEnvError {
    /// The raw value.
    pub value: String,
    /// What is wrong.
    pub problem: ClassEnvProblem,
}

impl core::fmt::Display for ClassEnvError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let (var, v) = (CLASS_TIME_ENV, &self.value);
        let lvar = CLASS_TIME_LINKS_ENV;
        match self.problem {
            ClassEnvProblem::Value => write!(f, "{var}={v:?}: expected 0 or 1"),
            ClassEnvProblem::Links => write!(
                f,
                "{lvar}={v:?}: expected 1 to {MAX_FOCUS} link:dir pairs separated by commas (link 0 to {MAX_LINK}, dir 0 or 1)"
            ),
            ClassEnvProblem::LinksAlone => write!(
                f,
                "{lvar}={v:?}: needs {var}=1 (the focus set splits its cells)"
            ),
            ClassEnvProblem::Extra => write!(
                f,
                "{var}={v:?}: not valid with {} (an extra piece runs the pre-pass call #6 0x7360b7, where the sub-step serial is kept, without moving a car)",
                crate::car_step::CAR_STEP_EXTRA_ENV
            ),
            ClassEnvProblem::PartTime => write!(
                f,
                "{var}={v:?}: not valid with {} (both put their own stub at the pre-pass call #6 0x7360b7, where the count keeps the sub-step serial)",
                crate::substep_probe::CAR_STEP_PART_TIME_ENV
            ),
            ClassEnvProblem::TwoRateParts => write!(
                f,
                "{var}={v:?}: not valid with {} in the parts form (both put their own stub at the pre-pass call #6 0x7360b7, where the count keeps the sub-step serial)",
                crate::two_rate::CAR_STEP_TWO_RATE_ENV
            ),
        }
    }
}

/// Parses a focus list (`None`: empty, an empty item, more than
/// [`MAX_FOCUS`] items, or an item that is not `link:dir` with `link` in
/// `0..=`[`MAX_LINK`] and `dir` `0` / `1`). A pair given twice counts once
/// in the set but twice toward the limit.
#[must_use]
pub fn parse_links(v: &str) -> Option<([u16; MAX_FOCUS], u8)> {
    let mut out = [0u16; MAX_FOCUS];
    let mut n = 0usize;
    for item in v.split(',') {
        let (l, d) = item.trim().split_once(':')?;
        let link: u32 = l.trim().parse().ok()?;
        let dir: u32 = match d.trim() {
            "0" => 0,
            "1" => 1,
            _ => return None,
        };
        if link > MAX_LINK || n == MAX_FOCUS {
            return None;
        }
        out[n] = ((link * 2) | dir) as u16;
        n += 1;
    }
    Some((out, n as u8))
}

impl ClassConfig {
    /// Off.
    pub const OFF: Self = Self {
        requested: false,
        focus: [0; MAX_FOCUS],
        n_focus: 0,
    };

    /// The focus legs.
    #[must_use]
    pub fn focus(&self) -> &[u16] {
        &self.focus[..usize::from(self.n_focus).min(MAX_FOCUS)]
    }

    /// Reads [`CLASS_TIME_ENV`] and [`CLASS_TIME_LINKS_ENV`]. Valid on any
    /// preset, with the regular step, `SC13_CAR_STEP_SPLIT`,
    /// `SC13_CAR_STEP_MAX`, the micro step in every mode
    /// (`SC13_STEP_FIX=helper`), the delay count and the decision census
    /// (they share the speed-update stub: the delay records see the
    /// callee's result as before), the look-ahead probe and the leader
    /// credit (Part 2 runs in their stubs), and every count-only setting.
    ///
    /// # Errors
    /// A value other than `0` / `1`; a malformed link list, or one without
    /// the count; `1` with `SC13_CAR_STEP_EXTRA`, `SC13_CAR_STEP_PART_TIME`
    /// or two-rate parts (they own the pre-pass call #6 `0x7360b7`, where
    /// the sub-step serial is kept).
    pub fn from_env(
        get: impl Fn(&str) -> Option<String>,
        car_step: &crate::car_step::CarStepConfig,
    ) -> Result<Self, ClassEnvError> {
        let mut c = Self::OFF;
        if let Some(v) = get(CLASS_TIME_ENV) {
            let err = |problem| ClassEnvError {
                value: v.clone(),
                problem,
            };
            match v.trim() {
                "0" => {}
                "1" => {
                    if car_step.extra.is_some() {
                        return Err(err(ClassEnvProblem::Extra));
                    }
                    if car_step.part_time {
                        return Err(err(ClassEnvProblem::PartTime));
                    }
                    if car_step.two_rate & crate::two_rate::PARTS_FORM != 0 {
                        return Err(err(ClassEnvProblem::TwoRateParts));
                    }
                    c.requested = true;
                }
                _ => return Err(err(ClassEnvProblem::Value)),
            }
        }
        if let Some(v) = get(CLASS_TIME_LINKS_ENV) {
            let err = |problem| ClassEnvError {
                value: v.clone(),
                problem,
            };
            let (legs, n) = parse_links(&v).ok_or_else(|| err(ClassEnvProblem::Links))?;
            if !c.requested {
                return Err(err(ClassEnvProblem::LinksAlone));
            }
            c.focus = legs;
            c.n_focus = n;
        }
        Ok(c)
    }
}

impl core::fmt::Display for ClassConfig {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        if !self.requested {
            return f.write_str("off");
        }
        f.write_str("on (count only)")?;
        if self.n_focus == 0 {
            return f.write_str(", no focus set");
        }
        f.write_str(", focus ")?;
        for (i, l) in self.focus().iter().enumerate() {
            let sep = if i == 0 { "" } else { "," };
            write!(f, "{sep}{}:{}", l >> 1, l & 1)?;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Classes, motions, bins.

/// The class of a car step (first match, from the flags before the speed
/// update).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Class {
    /// Bit 10.
    Box = 0,
    /// Bit 22 or 17.
    LotCurve,
    /// Bit 1.
    Hold,
    /// Bit 5.
    Wait5,
    /// Bit 6.
    Wait6,
    /// Bit 7.
    Wait7,
    /// Bit 8.
    Wait8,
    /// Bit 12 or 13.
    LaneChange,
    /// Bit 18: the reservation stop (the car must come to rest at its
    /// waypoint before the hand-over).
    ArriveStop,
    /// Bit 19 (without 18): the curb arrival.
    ArriveCurb,
    /// Bit 20 (without 18, 19): the lot arrival.
    ArriveLot,
    /// Bits 0 and 2.
    StopLeader,
    /// Bits 0 and 4.
    StopLine,
    /// Bit 0 alone (of 0, 2, 4).
    StopNeither,
    /// Bit 9, not in stop mode.
    Released,
    /// None of the above.
    Free,
}

/// Classes.
pub const CLASSES: usize = Class::Free as usize + 1;
/// Class names (lines).
pub const CLASS_NAMES: [&str; CLASSES] = [
    "box (bit 10)",
    "lot/curve (22/17)",
    "hold (1)",
    "wait 5",
    "wait 6",
    "wait 7",
    "wait 8",
    "lane change (12/13)",
    "arrival stop (18)",
    "arrival curb (19)",
    "arrival lot (20)",
    "stop+leader (0+2)",
    "stop+line (0+4)",
    "stop alone (0)",
    "released (9)",
    "free",
];

impl Class {
    /// Every class in order.
    pub const ALL: [Self; CLASSES] = [
        Self::Box,
        Self::LotCurve,
        Self::Hold,
        Self::Wait5,
        Self::Wait6,
        Self::Wait7,
        Self::Wait8,
        Self::LaneChange,
        Self::ArriveStop,
        Self::ArriveCurb,
        Self::ArriveLot,
        Self::StopLeader,
        Self::StopLine,
        Self::StopNeither,
        Self::Released,
        Self::Free,
    ];
}

/// The class of `flags` (first match, integer bit tests).
#[must_use]
pub const fn class_of(flags: u32) -> Class {
    if flags & b::BOX != 0 {
        Class::Box
    } else if flags & (b::LOT | b::CURVE) != 0 {
        Class::LotCurve
    } else if flags & b::HOLD != 0 {
        Class::Hold
    } else if flags & b::WAIT5 != 0 {
        Class::Wait5
    } else if flags & (b::WAIT5 << 1) != 0 {
        Class::Wait6
    } else if flags & (b::WAIT5 << 2) != 0 {
        Class::Wait7
    } else if flags & (b::WAIT5 << 3) != 0 {
        Class::Wait8
    } else if flags & b::LANE != 0 {
        Class::LaneChange
    } else if flags & (1 << 18) != 0 {
        Class::ArriveStop
    } else if flags & (1 << 19) != 0 {
        Class::ArriveCurb
    } else if flags & (1 << 20) != 0 {
        Class::ArriveLot
    } else if flags & b::STOP != 0 {
        if flags & b::LEADER != 0 {
            Class::StopLeader
        } else if flags & b::LINE != 0 {
            Class::StopLine
        } else {
            Class::StopNeither
        }
    } else if flags & b::RELEASED != 0 {
        Class::Released
    } else {
        Class::Free
    }
}

/// The motion of a car step, from `v` before and `v'` after the speed
/// update and the snap ("0" = below 1.0, the sampler's threshold).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Motion {
    /// Below 1.0 before and after.
    Standing = 0,
    /// Below 1.0 before, at least 1.0 after.
    Starting,
    /// At least 1.0 before and after.
    Moving,
    /// At least 1.0 before, below 1.0 after.
    Stopping,
}

/// Motions.
pub const MOTIONS: usize = 4;
/// Motion names.
pub const MOTION_NAMES: [&str; MOTIONS] = ["standing", "starting", "moving", "stopping"];

/// `1.0f32` bits.
const ONE: u32 = 0x3F80_0000;
/// `+inf` bits.
const INF: u32 = 0x7F80_0000;

/// `true` for a speed of at least 1.0 (`+inf` included; NaN and negatives
/// not): an integer test on the bits.
#[inline]
#[must_use]
pub const fn moving(v_bits: u32) -> bool {
    v_bits >= ONE && v_bits <= INF
}

/// The motion of `v` → `v'` (bits).
#[must_use]
pub const fn motion_of(v_bits: u32, v1_bits: u32) -> Motion {
    match (moving(v_bits), moving(v1_bits)) {
        (false, false) => Motion::Standing,
        (false, true) => Motion::Starting,
        (true, true) => Motion::Moving,
        (true, false) => Motion::Stopping,
    }
}

/// Speed bins of `v'` (m/dt).
pub const BINS: usize = 6;
/// Their lower edges' bits (10, 50, 100, 200, 400).
pub const BIN_EDGES: [u32; BINS - 1] = [
    0x4120_0000, // 10
    0x4248_0000, // 50
    0x42C8_0000, // 100
    0x4348_0000, // 200
    0x43C8_0000, // 400
];
/// Bin names.
pub const BIN_NAMES: [&str; BINS] = ["<10", "10-50", "50-100", "100-200", "200-400", ">=400"];

/// The bin of a speed of at least 1.0 (bits; integer compares, positive
/// floats order as their bits).
#[must_use]
pub const fn speed_bin(v1_bits: u32) -> usize {
    let mut i = 0;
    while i < BINS - 1 && v1_bits >= BIN_EDGES[i] {
        i += 1;
    }
    i
}

/// Groups: the focus set, the rest of the link cars, the box cars.
pub const GROUPS: usize = 3;
/// Group: a link car on a focus leg.
pub const G_FOCUS: usize = 0;
/// Group: any other link car (all link cars without a focus set).
pub const G_REST: usize = 1;
/// Group: a box car (`+0x9c` is its approach leg, not a link it is on).
pub const G_BOX: usize = 2;
/// Group names.
pub const GROUP_NAMES: [&str; GROUPS] = ["focus", "rest", "box (leg not a link)"];

/// Rows of the cells: (focus, rest) × the 13 link classes, then the box
/// class (only box cars have bit 10).
pub const ROWS: usize = 2 * (CLASSES - 1) + 1;
/// The row of the box cars.
pub const ROW_BOX: usize = ROWS - 1;

/// The row of a class in a group (`G_FOCUS` / `G_REST`; the box class
/// always [`ROW_BOX`]).
#[must_use]
pub const fn row_of(c: Class, g: usize) -> usize {
    if matches!(c, Class::Box) {
        ROW_BOX
    } else {
        g * (CLASSES - 1) + c as usize - 1
    }
}

/// The group and class of a row.
#[must_use]
pub const fn row_parts(r: usize) -> (usize, usize) {
    if r >= ROW_BOX {
        (G_BOX, Class::Box as usize)
    } else {
        (r / (CLASSES - 1), r % (CLASSES - 1) + 1)
    }
}

// ---------------------------------------------------------------------------
// The helper's outcome (with the micro step).

/// Helper outcomes: the helper ran the car's step, started it, or left it
/// to the game for a reason the helper's history sink names.
pub const HELPS: usize = 15;
/// Helped: selected and run (`count`: computed, the game's result kept).
pub const H_HELPED: usize = 0;
/// Started by the standing start.
pub const H_STARTED: usize = 1;
/// Left: free (not in stop mode, moving).
pub const H_FREE: usize = 2;
/// Left, standing: not a standing follower (bits 0 and 2 not both set).
pub const H_ST_NOT_FOLLOWER: usize = 3;
/// Left, standing: the standing start off or in `count`.
pub const H_ST_START_OFF: usize = 4;
/// Left, standing: held (the leader did not move far enough, the tie).
pub const H_ST_HELD: usize = 5;
/// Left, standing: the leader's row (lane change, stale, foreign).
pub const H_ST_LEADER_ROW: usize = 6;
/// Left, standing: its own lane change.
pub const H_ST_OWN_LANE: usize = 7;
/// Left, standing: another exclusion or refusal (stuck timer, `k = 1`,
/// bad entry, no leader, an excluded bit).
pub const H_ST_OTHER: usize = 8;
/// Left, moving in stop mode: an excluded bit (the selection mask).
pub const H_EXCL_BIT: usize = 9;
/// Left: stop mode without a binding kind.
pub const H_NO_BIND: usize = 10;
/// Left: its own lane change.
pub const H_OWN_LANE: usize = 11;
/// Left: `k = 1`.
pub const H_K1: usize = 12;
/// Left: the rules `noline` / `redline`.
pub const H_LINE_RULE: usize = 13;
/// Left: anything else (an odd speed, a bad entry, nothing recorded).
pub const H_OTHER: usize = 14;
/// Outcome names.
pub const HELP_NAMES: [&str; HELPS] = [
    "helped",
    "started",
    "free",
    "st: not follower",
    "st: start off",
    "st: held",
    "st: leader row",
    "st: own lane",
    "st: other",
    "excluded bit",
    "no binding",
    "own lane change",
    "k = 1",
    "noline/redline",
    "other",
];

/// The outcome of one R1 call from its result `done` and the history
/// sink `acc` it filled (the helper's own reasons; no new test).
#[must_use]
pub fn help_of(done: bool, acc: &crate::micro_step::history::Acc) -> usize {
    use crate::micro_step::history as h;
    if acc.started {
        return H_STARTED;
    }
    if done {
        return H_HELPED;
    }
    let r = acc.reason;
    if r != 0 {
        return if r & h::HN_R_NOT_FOLLOWER != 0 {
            H_ST_NOT_FOLLOWER
        } else if r & h::HN_R_START_OFF != 0 {
            H_ST_START_OFF
        } else if r & h::HN_R_HELD != 0 {
            H_ST_HELD
        } else if r & (h::HN_R_LEAD_LANE | h::HN_R_STALE | h::HN_R_FOREIGN) != 0 {
            H_ST_LEADER_ROW
        } else if r & h::HN_R_OWN_LANE != 0 {
            H_ST_OWN_LANE
        } else {
            H_ST_OTHER
        };
    }
    let (bits, notes) = (acc.bits, acc.notes);
    if bits & h::HB_NOBIND != 0 {
        H_NO_BIND
    } else if bits & h::HB_OWN_LANE != 0 {
        H_OWN_LANE
    } else if bits & h::HB_EXCL != 0 {
        if notes & h::HN_EX_K1 != 0 {
            H_K1
        } else if notes & (h::HN_EX_NOLINE | h::HN_EX_REDLINE) != 0 {
            H_LINE_RULE
        } else if notes & h::HN_EX_MASK != 0 {
            H_EXCL_BIT
        } else {
            H_OTHER
        }
    } else if bits & (h::HB_FREE | h::HB_ACCEL | h::HB_FREE_BRAKE) != 0 {
        H_FREE
    } else {
        H_OTHER
    }
}

/// Forced-brake outcomes at the speed update: the helper ran the step
/// (it dropped the brake), started the car, or the game took the step.
pub const FB_OUTS: usize = 3;
/// Forced-brake outcome names.
pub const FB_OUT_NAMES: [&str; FB_OUTS] = ["helper ran (dropped)", "started", "left to the game"];

/// The forced-brake outcome of a helper outcome (`None`: no micro step,
/// the game).
#[must_use]
pub const fn fb_out(help: Option<usize>) -> usize {
    match help {
        Some(H_HELPED) => 0,
        Some(H_STARTED) => 1,
        _ => 2,
    }
}

/// Forced-brake bit kinds: bit 15 only, bit 16 only, both.
pub const FB_KINDS: usize = 3;
/// Their names.
pub const FB_KIND_NAMES: [&str; FB_KINDS] = ["15 only", "16 only", "both"];

// ---------------------------------------------------------------------------
// Cells.

/// Words of a main cell: car steps, time (quanta) low / high, distance
/// (10 µm) low / high.
pub const M_WORDS: usize = 5;
/// Main cells: [`ROWS`] × [`MOTIONS`].
pub const C_MAIN: usize = 0;
/// Words of a histogram cell: car steps, time (stamps, 2^-16 `dt`).
pub const B_WORDS: usize = 2;
/// Speed histogram (starting and moving car steps): [`ROWS`] × [`BINS`].
pub const C_HIST: usize = C_MAIN + ROWS * MOTIONS * M_WORDS;
/// The helper split (stamps): [`ROWS`] × [`MOTIONS`] × [`HELPS`].
pub const C_HELP: usize = C_HIST + ROWS * BINS * B_WORDS;
/// Sub-steps seen (a new serial at the speed update).
pub const C_SUBSTEPS: usize = C_HELP + ROWS * MOTIONS * HELPS;
/// Their time (quanta, low / high: the `h` of the first car step).
pub const C_SUBSTEP_T: usize = C_SUBSTEPS + 1;
/// Car steps whose `h` is not a step (not finite, not positive, too big):
/// counted here only.
pub const C_BAD_H: usize = C_SUBSTEP_T + 2;
/// Speed-update calls the bodies passed through (agent implausible).
pub const C_UNREAD: usize = C_BAD_H + 1;
/// Binding calls (`0x735547` + `0x73557a`).
pub const C_BIND: usize = C_UNREAD + 1;
/// Forced brakes at the binding: [`FB_KINDS`] × (link, box) × (standing,
/// moving).
pub const C_FB: usize = C_BIND + 1;
/// Marks written (entry plausible, `transIdx` in the table).
pub const C_FB_MARKED: usize = C_FB + FB_KINDS * 4;
/// Marks consumed at the speed update of the same sub-step:
/// [`FB_KINDS`] × [`FB_OUTS`].
pub const C_FB_AT: usize = C_FB_MARKED + 1;
/// Cells.
pub const CELLS: usize = C_FB_AT + FB_KINDS * FB_OUTS;

/// The main cell of a row and motion.
#[must_use]
pub const fn main_at(r: usize, m: usize) -> usize {
    C_MAIN + (r * MOTIONS + m) * M_WORDS
}

/// The histogram cell of a row and bin.
#[must_use]
pub const fn hist_at(r: usize, bin: usize) -> usize {
    C_HIST + (r * BINS + bin) * B_WORDS
}

/// The helper cell of a row, motion and outcome.
#[must_use]
pub const fn help_at(r: usize, m: usize, x: usize) -> usize {
    C_HELP + (r * MOTIONS + m) * HELPS + x
}

/// The forced-brake cell at the binding.
#[must_use]
pub const fn fb_at(kind: usize, in_box: bool, mov: bool) -> usize {
    C_FB + kind * 4 + (in_box as usize) * 2 + mov as usize
}

/// The per-frame cells (plain words, main thread).
#[derive(Debug)]
pub struct ClassCells {
    /// The values.
    pub cells: [AtomicU32; CELLS],
}

impl Default for ClassCells {
    fn default() -> Self {
        Self::new()
    }
}

impl ClassCells {
    /// Zeroed.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            cells: [const { AtomicU32::new(0) }; CELLS],
        }
    }

    /// Adds `v` (saturating).
    pub fn add(&self, i: usize, v: u32) {
        if let Some(c) = self.cells.get(i) {
            c.store(
                c.load(Ordering::Relaxed).saturating_add(v),
                Ordering::Relaxed,
            );
        }
    }

    /// Adds 1.
    pub fn bump(&self, i: usize) {
        self.add(i, 1);
    }

    /// Adds `v` to the two-word cell at `i` (low, high; no loss).
    pub fn add_wide(&self, i: usize, v: u32) {
        if let (Some(lo), Some(hi)) = (self.cells.get(i), self.cells.get(i + 1)) {
            let (n, carry) = lo.load(Ordering::Relaxed).overflowing_add(v);
            lo.store(n, Ordering::Relaxed);
            if carry {
                hi.store(
                    hi.load(Ordering::Relaxed).wrapping_add(1),
                    Ordering::Relaxed,
                );
            }
        }
    }

    /// One cell.
    #[must_use]
    pub fn get(&self, i: usize) -> u32 {
        self.cells.get(i).map_or(0, |c| c.load(Ordering::Relaxed))
    }

    /// Takes (reads and resets) every cell.
    #[must_use]
    pub fn take(&self) -> [u32; CELLS] {
        let mut out = [0u32; CELLS];
        for (d, c) in out.iter_mut().zip(&self.cells) {
            *d = c.swap(0, Ordering::AcqRel);
        }
        out
    }

    /// Resets every cell.
    pub fn reset(&self) {
        for c in &self.cells {
            c.store(0, Ordering::Relaxed);
        }
    }
}

/// A copy of the totals.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClassSnapshot {
    /// The cells, summed (a two-word cell as the sum of its low words and
    /// the sum of its high words: see [`Self::wide`]).
    pub cells: [u64; CELLS],
    /// Cartraffic frames folded.
    pub frames: u64,
}

impl Default for ClassSnapshot {
    fn default() -> Self {
        Self {
            cells: [0; CELLS],
            frames: 0,
        }
    }
}

impl ClassSnapshot {
    /// One cell.
    #[must_use]
    pub fn get(&self, i: usize) -> u64 {
        self.cells.get(i).copied().unwrap_or(0)
    }

    /// A two-word cell (`Σ low + 2^32 · Σ high`, saturating).
    #[must_use]
    pub fn wide(&self, i: usize) -> u64 {
        self.get(i)
            .saturating_add(self.get(i + 1).saturating_mul(1 << 32))
    }

    /// `self - base` (saturating).
    #[must_use]
    pub fn delta(&self, base: &Self) -> Self {
        let mut d = *self;
        for (x, b) in d.cells.iter_mut().zip(base.cells) {
            *x = x.saturating_sub(b);
        }
        d.frames = d.frames.saturating_sub(base.frames);
        d
    }

    /// Every cell at `v` (line-length tests).
    #[must_use]
    pub fn all(v: u64) -> Self {
        Self {
            cells: [v; CELLS],
            frames: v,
        }
    }
}

/// 64-bit totals.
#[derive(Debug)]
pub struct ClassStats {
    cells: [AtomicU64; CELLS],
    frames: AtomicU64,
}

impl Default for ClassStats {
    fn default() -> Self {
        Self::new()
    }
}

impl ClassStats {
    /// Zeroed.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            cells: [const { AtomicU64::new(0) }; CELLS],
            frames: AtomicU64::new(0),
        }
    }

    /// Folds one frame's cells. Never inlined; every 64-bit add goes
    /// through [`add64`]; zero cells add nothing.
    #[inline(never)]
    pub fn fold(&self, c: &[u32; CELLS]) {
        add64(&self.frames, 1);
        for (d, v) in self.cells.iter().zip(c) {
            if *v != 0 {
                add64(d, u64::from(*v));
            }
        }
    }

    /// The totals.
    #[must_use]
    pub fn snapshot(&self) -> ClassSnapshot {
        let mut s = ClassSnapshot::default();
        for (d, v) in s.cells.iter_mut().zip(&self.cells) {
            *d = v.load(Ordering::Relaxed);
        }
        s.frames = self.frames.load(Ordering::Relaxed);
        s
    }

    /// Zeroes everything.
    pub fn reset(&self) {
        for v in self.cells.iter().chain([&self.frames]) {
            v.store(0, Ordering::Relaxed);
        }
    }
}

// ---------------------------------------------------------------------------
// The live state.

/// The bodies' switches (`repr(C)`: the leader-gap stub reads
/// [`Self::forced`] by offset).
#[repr(C)]
#[derive(Debug, Default)]
pub struct ClassState {
    /// `1` while armed (the speed-update bodies count).
    pub on: AtomicU32,
    /// `1` while the forced brakes are counted (armed with both binding
    /// stubs installed).
    pub forced: AtomicU32,
    /// `1` with the micro step (the helper split is printed).
    pub micro: AtomicU32,
    /// Focus pairs (`0`: no split).
    pub n_focus: AtomicU32,
    /// The serial of the last sub-step seen at the speed update.
    pub last_serial: AtomicU32,
}

impl ClassState {
    /// Off.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            on: AtomicU32::new(0),
            forced: AtomicU32::new(0),
            micro: AtomicU32::new(0),
            n_focus: AtomicU32::new(0),
            last_serial: AtomicU32::new(0),
        }
    }

    /// `true` while armed.
    #[must_use]
    pub fn on(&self) -> bool {
        self.on.load(Ordering::Acquire) != 0
    }

    /// `true` while the forced brakes are counted.
    #[must_use]
    pub fn forced(&self) -> bool {
        self.forced.load(Ordering::Acquire) != 0
    }
}

/// The focus set: one bit per leg (`link·2 | dir`).
#[derive(Debug)]
pub struct Focus {
    /// The bits.
    pub bits: [AtomicU32; LEGS / 32],
}

impl Default for Focus {
    fn default() -> Self {
        Self::new()
    }
}

impl Focus {
    /// Empty.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            bits: [const { AtomicU32::new(0) }; LEGS / 32],
        }
    }

    /// Empty again.
    pub fn clear(&self) {
        for w in &self.bits {
            w.store(0, Ordering::Relaxed);
        }
    }

    /// Adds a leg.
    pub fn set(&self, leg: u16) {
        let l = usize::from(leg) % LEGS;
        let w = &self.bits[l / 32];
        w.store(
            w.load(Ordering::Relaxed) | (1 << (l % 32)),
            Ordering::Relaxed,
        );
    }

    /// `true` for a leg word (`i16` in the low half) in the set; a
    /// negative leg never is.
    #[must_use]
    pub fn has(&self, leg_word: u32) -> bool {
        let l = (leg_word & 0xFFFF) as usize;
        l < LEGS
            && self
                .bits
                .get(l / 32)
                .is_some_and(|w| w.load(Ordering::Relaxed) & (1 << (l % 32)) != 0)
    }
}

/// Forced-brake marks: per `transIdx` the agent and `serial << 2 | kind`
/// (kind 1..3).
#[derive(Debug)]
pub struct Marks {
    /// Two words per `transIdx`.
    pub w: [AtomicU32; 2 * MAX_IDX as usize],
}

impl Default for Marks {
    fn default() -> Self {
        Self::new()
    }
}

impl Marks {
    /// Empty.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            w: [const { AtomicU32::new(0) }; 2 * MAX_IDX as usize],
        }
    }

    /// Empty again.
    pub fn clear(&self) {
        for w in &self.w {
            w.store(0, Ordering::Relaxed);
        }
    }
}

/// What the speed-update body read before the call.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Before {
    /// Flags `+0x40`.
    pub flags: u32,
    /// Speed `+0x15c` (bits).
    pub v: u32,
    /// The leg word `+0x9c` (`i16` in the low half).
    pub leg: u32,
    /// `h` (bits).
    pub h: u32,
    /// The car's `transIdx` ([`MAX_IDX`]: the entry was not plausible or
    /// beyond the table).
    pub ti: u32,
}

/// `h·v'` in 10 µm units (`v'` after the snap; SSE single multiply, via
/// `i32`; NaN, negatives and non-steps give 0; clamped to 2^31 − 1).
#[must_use]
pub fn dist_units(h_bits: u32, v1_bits: u32) -> u32 {
    let d = f32::from_bits(h_bits) * f32::from_bits(v1_bits) * 100_000.0;
    if d >= 2_147_483_520.0 {
        i32::MAX as u32
    } else if d > 0.0 {
        d as i32 as u32
    } else {
        0
    }
}

/// The whole state, portable (the live one is [`live_state`]).
pub struct Classes<'a> {
    /// Switches.
    pub state: &'a ClassState,
    /// The focus set.
    pub focus: &'a Focus,
    /// The forced-brake marks.
    pub marks: &'a Marks,
    /// Cells.
    pub cells: &'a ClassCells,
    /// Totals.
    pub stats: &'a ClassStats,
}

impl Classes<'_> {
    /// Clears everything and arms: the focus set of `cfg`, the helper split
    /// with `micro`, the forced brakes with `forced`.
    pub fn arm(&self, cfg: &ClassConfig, micro: bool, forced: bool) {
        self.disarm();
        self.focus.clear();
        for l in cfg.focus() {
            self.focus.set(*l);
        }
        self.marks.clear();
        self.cells.reset();
        self.stats.reset();
        let s = self.state;
        s.n_focus.store(
            u32::from(cfg.n_focus.min(MAX_FOCUS as u8)),
            Ordering::Relaxed,
        );
        s.micro.store(u32::from(micro), Ordering::Relaxed);
        s.last_serial.store(0, Ordering::Relaxed);
        s.forced.store(u32::from(forced), Ordering::Release);
        s.on.store(1, Ordering::Release);
    }

    /// Every body passes through from now on.
    pub fn disarm(&self) {
        self.state.on.store(0, Ordering::Release);
        self.state.forced.store(0, Ordering::Release);
    }

    /// Disarms and clears the marks and the cells (the totals stay for the
    /// drain line).
    pub fn unbind(&self) {
        self.disarm();
        self.marks.clear();
        self.cells.reset();
    }

    /// After a frame: the cells folded.
    pub fn fold(&self) {
        let c = self.cells.take();
        self.stats.fold(&c);
    }

    /// Before the speed update: the car's flags, speed, leg, `h` and
    /// `transIdx` (`entry` = pass C's `ebx`).
    #[must_use]
    pub fn before(&self, rd: &impl Fn(u32) -> u32, veh: u32, agent: u32, entry: u32) -> Before {
        let ti = if plausible(entry) {
            rd(entry.wrapping_add(f::TI)).min(MAX_IDX)
        } else {
            MAX_IDX
        };
        Before {
            flags: rd(agent.wrapping_add(f::FLAGS)),
            v: rd(agent.wrapping_add(f::V)),
            leg: rd(agent.wrapping_add(f::LEG)),
            h: rd(veh.wrapping_add(f::VEH_H)),
            ti,
        }
    }

    /// After the speed update (the original's, or the helper's R1): adds
    /// the car step to its cells. `serial` = the sub-step serial of
    /// `0x7360b7`; `help` = the helper's outcome with the micro step
    /// (`None` without it).
    pub fn after(
        &self,
        rd: &impl Fn(u32) -> u32,
        x: &Before,
        agent: u32,
        serial: u32,
        help: Option<usize>,
    ) {
        let c = self.cells;
        let fl1 = rd(agent.wrapping_add(f::FLAGS));
        let v1 = snapped(fl1, rd(agent.wrapping_add(f::V)));
        let Some(q) = quanta(f32::from_bits(x.h)) else {
            c.bump(C_BAD_H);
            return;
        };
        let st = q >> 8;
        if serial != self.state.last_serial.load(Ordering::Relaxed) {
            self.state.last_serial.store(serial, Ordering::Relaxed);
            c.bump(C_SUBSTEPS);
            c.add_wide(C_SUBSTEP_T, q);
        }
        let class = class_of(x.flags);
        let g = if self.focus.has(x.leg) {
            G_FOCUS
        } else {
            G_REST
        };
        let r = row_of(class, g);
        let m = motion_of(x.v, v1) as usize;
        let at = main_at(r, m);
        c.bump(at);
        c.add_wide(at + 1, q);
        c.add_wide(at + 3, dist_units(x.h, v1));
        if matches!(m, 1 | 2) {
            let hb = hist_at(r, speed_bin(v1));
            c.bump(hb);
            c.add(hb + 1, st);
        }
        if let Some(h) = help {
            c.add(help_at(r, m, h.min(HELPS - 1)), st);
        }
        if x.ti < MAX_IDX && self.state.forced() {
            self.consume(x.ti, agent, serial, help);
        }
    }

    /// A pass-through of the speed-update body (the agent implausible).
    pub fn unread(&self) {
        self.cells.bump(C_UNREAD);
    }

    /// The forced-brake mark of `ti` for `agent` in sub-step `serial`, if
    /// any: counted by its outcome and cleared.
    fn consume(&self, ti: u32, agent: u32, serial: u32, help: Option<usize>) {
        let i = 2 * ti as usize;
        let (Some(wa), Some(wg)) = (self.marks.w.get(i), self.marks.w.get(i + 1)) else {
            return;
        };
        if wa.load(Ordering::Relaxed) != agent {
            return;
        }
        let g = wg.load(Ordering::Relaxed);
        wa.store(0, Ordering::Relaxed);
        if g >> 2 != serial & 0x3FFF_FFFF {
            return;
        }
        let kind = (g & 3) as usize;
        if (1..=FB_KINDS).contains(&kind) {
            self.cells
                .bump(C_FB_AT + (kind - 1) * FB_OUTS + fb_out(help));
        }
    }

    /// Part 2, at a binding call (`0x735547` / `0x73557a`, after the
    /// original; bits 15 / 16 are not written by either callee, Q23 §2.3):
    /// `e` / `agent` = the call's first two arguments, `serial` = the
    /// sub-step serial. Counts the bits by link / box and standing /
    /// moving, and marks the car for its speed update.
    pub fn binding(&self, rd: &impl Fn(u32) -> u32, e: u32, agent: u32, serial: u32) {
        let c = self.cells;
        c.bump(C_BIND);
        if !plausible(agent) {
            return;
        }
        let fl = rd(agent.wrapping_add(f::FLAGS));
        let kind = ((fl >> b::FORCED_SHIFT) & 3) as usize;
        if kind == 0 {
            return;
        }
        let mov = moving(rd(agent.wrapping_add(f::V)));
        c.bump(fb_at(kind - 1, fl & b::BOX != 0, mov));
        if !plausible(e) {
            return;
        }
        let ti = rd(e.wrapping_add(f::TI));
        if ti >= MAX_IDX {
            return;
        }
        let i = 2 * ti as usize;
        if let (Some(wa), Some(wg)) = (self.marks.w.get(i), self.marks.w.get(i + 1)) {
            wa.store(agent, Ordering::Relaxed);
            wg.store((serial << 2) | kind as u32, Ordering::Relaxed);
            c.bump(C_FB_MARKED);
        }
    }
}

// ---------------------------------------------------------------------------
// The live statics.

/// The live switches.
pub static STATE: ClassState = ClassState::new();
/// The live focus set.
pub static FOCUS: Focus = Focus::new();
/// The live marks.
pub static MARKS: Marks = Marks::new();
/// The live cells.
pub static CELLS_LIVE: ClassCells = ClassCells::new();
/// The live totals.
pub static STATS: ClassStats = ClassStats::new();
/// `1` once installed this session; cleared at drain.
pub static INSTALLED: AtomicU32 = AtomicU32::new(0);

/// The live state.
#[must_use]
pub fn live_state() -> Classes<'static> {
    Classes {
        state: &STATE,
        focus: &FOCUS,
        marks: &MARKS,
        cells: &CELLS_LIVE,
        stats: &STATS,
    }
}

/// `true` once installed.
#[must_use]
pub fn installed() -> bool {
    INSTALLED.load(Ordering::Acquire) != 0
}

/// `true` while armed (one atomic load).
#[must_use]
pub fn on() -> bool {
    STATE.on()
}

/// `true` while the forced brakes are counted (one atomic load).
#[must_use]
pub fn forced_on() -> bool {
    STATE.forced()
}

/// The end of the cartraffic `DtUpdate` (one atomic load when off).
pub fn live_frame_end() {
    if STATE.on() {
        live_state().fold();
    }
}

/// Every body passes through from now on.
pub fn disarm() {
    live_state().disarm();
}

// ---------------------------------------------------------------------------
// Lines (each under 1,900 bytes).

/// Quanta (2^-24 `dt`) in game seconds, one decimal.
struct Secs(u64);

impl core::fmt::Display for Secs {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        // Tenths of a second, rounded, in integers (1 dt = 120 game s =
        // 2^24 quanta, `crossing::headway::CLOCK_PER_DT`).
        const PER: u128 = 1 << 24;
        let t = u128::from(self.0) * u128::from(SECONDS_PER_DT) * 10;
        let x = ((t + PER / 2) / PER) as u64;
        write!(f, "{}.{}", x / 10, x % 10)
    }
}

/// Stamps (2^-16 `dt`) in game seconds, one decimal.
struct StampSecs(u64);

impl core::fmt::Display for StampSecs {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        Secs(self.0.saturating_mul(256)).fmt(f)
    }
}

/// 10 µm units in metres, one decimal.
struct Metres(u64);

impl core::fmt::Display for Metres {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let x = self.0.saturating_add(5_000) / 10_000;
        write!(f, "{}.{}", x / 10, x % 10)
    }
}

/// The steps, time and distance of a main cell.
fn triple(f: &mut core::fmt::Formatter<'_>, s: &ClassSnapshot, at: usize) -> core::fmt::Result {
    write!(
        f,
        "{} / {} / {}",
        s.get(at),
        Secs(s.wide(at + 1)),
        Metres(s.wide(at + 3))
    )
}

/// Sums over rows and motions: (steps, quanta, units).
fn sum(
    s: &ClassSnapshot,
    rows: impl Fn(usize) -> bool,
    motions: impl Fn(usize) -> bool,
) -> [u64; 3] {
    let mut t = [0u64; 3];
    for r in (0..ROWS).filter(|r| rows(*r)) {
        for m in (0..MOTIONS).filter(|m| motions(*m)) {
            let at = main_at(r, m);
            t[0] = t[0].saturating_add(s.get(at));
            t[1] = t[1].saturating_add(s.wide(at + 1));
            t[2] = t[2].saturating_add(s.wide(at + 3));
        }
    }
    t
}

fn sum_line(f: &mut core::fmt::Formatter<'_>, t: [u64; 3]) -> core::fmt::Result {
    write!(f, "{} / {} / {}", t[0], Secs(t[1]), Metres(t[2]))
}

/// `true` when a row has any car step.
#[must_use]
pub fn row_used(s: &ClassSnapshot, r: usize) -> bool {
    (0..MOTIONS).any(|m| s.get(main_at(r, m)) != 0)
}

/// The total line: every car step, its game time and distance, the
/// sub-steps (a reader checks car steps ≈ sub-steps × mean cars, and car
/// game s = Σ over sub-steps of cars × h), by group and by motion.
pub struct TotalLine<'a>(pub &'a ClassSnapshot);

impl core::fmt::Display for TotalLine<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let s = self.0;
        let all = sum(s, |_| true, |_| true);
        let n = s.get(C_SUBSTEPS);
        write!(f, "frames {}; car steps / game s / m: all ", s.frames)?;
        sum_line(f, all)?;
        write!(
            f,
            "; sub-steps {n} (game s {}), car steps per sub-step ",
            Secs(s.wide(C_SUBSTEP_T))
        )?;
        match all[0].saturating_mul(10).checked_div(n) {
            None => f.write_str("n/a")?,
            Some(x) => write!(f, "{}.{}", x / 10, x % 10)?,
        }
        for (g, name) in GROUP_NAMES.iter().enumerate() {
            write!(f, "; {name} ")?;
            sum_line(f, sum(s, |r| row_parts(r).0 == g, |_| true))?;
        }
        for (m, name) in MOTION_NAMES.iter().enumerate() {
            write!(f, "; {name} ")?;
            sum_line(f, sum(s, |_| true, |x| x == m))?;
        }
        write!(
            f,
            "; checks: bad h {}, unread {}",
            s.get(C_BAD_H),
            s.get(C_UNREAD)
        )
    }
}

/// The name of a row (`group class`).
pub struct RowName(pub usize);

impl core::fmt::Display for RowName {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let (g, c) = row_parts(self.0);
        if g == G_BOX {
            f.write_str(GROUP_NAMES[G_BOX])
        } else {
            write!(f, "{} {}", GROUP_NAMES[g], CLASS_NAMES[c])
        }
    }
}

/// One row's line: car steps / game s / m by motion, and the speed
/// histogram of the starting and moving car steps (car steps and game s).
pub struct ClassLine<'a>(pub &'a ClassSnapshot, pub usize);

impl core::fmt::Display for ClassLine<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let (s, r) = (self.0, self.1.min(ROWS - 1));
        write!(f, "{}: car steps / game s / m:", RowName(r))?;
        for (m, name) in MOTION_NAMES.iter().enumerate() {
            let sep = if m == 0 { " " } else { ", " };
            write!(f, "{sep}{name} ")?;
            triple(f, s, main_at(r, m))?;
        }
        f.write_str(
            "; starting + moving by v' (m/dt) [<10 10-50 50-100 100-200 200-400 >=400] car steps [",
        )?;
        for bin in 0..BINS {
            let sep = if bin == 0 { "" } else { " " };
            write!(f, "{sep}{}", s.get(hist_at(r, bin)))?;
        }
        f.write_str("] game s [")?;
        for bin in 0..BINS {
            let sep = if bin == 0 { "" } else { " " };
            write!(f, "{sep}{}", StampSecs(s.get(hist_at(r, bin) + 1)))?;
        }
        f.write_str("]")
    }
}

/// One row's helper line (with the micro step): game s by the helper's
/// outcome, per motion.
pub struct HelpLine<'a>(pub &'a ClassSnapshot, pub usize);

impl core::fmt::Display for HelpLine<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let (s, r) = (self.0, self.1.min(ROWS - 1));
        write!(f, "{}: game s by outcome [", RowName(r))?;
        for (x, name) in HELP_NAMES.iter().enumerate() {
            let sep = if x == 0 { "" } else { ", " };
            write!(f, "{sep}{name}")?;
        }
        f.write_str("]")?;
        for (m, name) in MOTION_NAMES.iter().enumerate() {
            write!(f, "; {name} [")?;
            for x in 0..HELPS {
                let sep = if x == 0 { "" } else { " " };
                write!(f, "{sep}{}", StampSecs(s.get(help_at(r, m, x))))?;
            }
            f.write_str("]")?;
        }
        Ok(())
    }
}

/// The forced-brake line (Part 2).
pub struct ForcedLine<'a>(pub &'a ClassSnapshot);

impl core::fmt::Display for ForcedLine<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let s = self.0;
        write!(
            f,
            "binding calls {} (0x735547 + 0x73557a); car steps with bit [15 only, 16 only, both]:",
            s.get(C_BIND)
        )?;
        for (i, (bx, mv, name)) in [
            (false, false, "link standing"),
            (false, true, "link moving"),
            (true, false, "box standing"),
            (true, true, "box moving"),
        ]
        .into_iter()
        .enumerate()
        {
            let sep = if i == 0 { " " } else { ", " };
            write!(f, "{sep}{name} [")?;
            for k in 0..FB_KINDS {
                let sp = if k == 0 { "" } else { " " };
                write!(f, "{sp}{}", s.get(fb_at(k, bx, mv)))?;
            }
            f.write_str("]")?;
        }
        let marked = s.get(C_FB_MARKED);
        let mut at = 0u64;
        write!(
            f,
            "; marked {marked}; at the speed update of the same sub-step:"
        )?;
        for (o, name) in FB_OUT_NAMES.iter().enumerate() {
            let sep = if o == 0 { " " } else { ", " };
            write!(f, "{sep}{name} [")?;
            for k in 0..FB_KINDS {
                let v = s.get(C_FB_AT + k * FB_OUTS + o);
                at = at.saturating_add(v);
                let sp = if k == 0 { "" } else { " " };
                write!(f, "{sp}{v}")?;
            }
            f.write_str("]")?;
        }
        write!(f, "; not reached {}", marked.saturating_sub(at))
    }
}

/// The install line.
pub struct InstallLine<'a> {
    /// The setting.
    pub cfg: &'a ClassConfig,
    /// With the micro step.
    pub micro: bool,
    /// With the forced brakes.
    pub forced: bool,
}

impl core::fmt::Display for InstallLine<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{}; ", self.cfg)?;
        if self.micro {
            f.write_str("at 0x733ada inside the micro step's R1 body (the helper's outcome and reason from its history sink; a car R1 hands back runs 0x71db30 from the body, the call the callee's tail jump would make)")?;
        } else {
            f.write_str("at 0x733ada as the callee of the delay instrument's stub (set_move_callee: reads the car, calls the verified 0x71db30 with the game's ecx and arguments, reads it again)")?;
        }
        f.write_str("; sub-step serial at 0x7360b7 (the delay instrument's serial stub); class from the flags before the update (first match: box 10, lot/curve 22/17, hold 1, wait 5..8, lane change 12/13, arrival stop 18, arrival curb 19, arrival lot 20, stop+leader 0+2, stop+line 0+4, stop alone 0, released 9, free; bits 5-10 as the previous step's integrator left them), motion from v before and v' after the update and the snap (0 = below 1.0), time h = [veh+0x29c] in 2^-24 dt, distance h·v' in 10 µm; focus legs from +0x9c (box cars apart: +0x9c is their approach leg)")?;
        if self.forced {
            f.write_str("; forced brakes: bits 15 / 16 at the binding calls 0x735547 (look-ahead probe body) and 0x73557a (leader-gap stub, both result paths), a mark per transIdx carried to the speed update of the same sub-step")
        } else {
            f.write_str("; forced brakes: not counted (needs SC13_LOOKAHEAD_PROBE=1 and SC13_LEADER_CREDIT=probe: the stubs at 0x735547 and 0x73557a)")
        }
    }
}

/// The live bodies (x86 Windows only).
#[cfg(all(target_os = "windows", target_arch = "x86"))]
pub mod live;

#[cfg(test)]
mod tests;
