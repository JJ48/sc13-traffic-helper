//! §36.41 delay count (`SC13_DELAY_COUNT=1`): what holds a car at a stop
//! line, counted in car sub-steps and in game seconds. Count only: every
//! original runs with its own arguments and its result is returned
//! untouched, so the session stays pure vanilla by the §36.17 cull-counter
//! rule (as `SC13_LEADER_CREDIT=probe`).
//!
//! **Spec.** `docs/re/SPEC_COUNT.md` (image only, 2026-12-03), §0, §A and
//! §4 for this part:
//!
//! - **Sub-step serial** (§A.1): the pre-pass call #6 `0x7360b7` →
//!   `0x735d90` gets its own stub ([`Site::Serial`]); before the original
//!   it advances a serial (never 0) and a game clock by `h = [veh+0x29c]`
//!   ([`crate::crossing::headway::HeadwayClock`], 2^-24 `dt` units; the
//!   stamp is 2^-16 `dt` = 1.83 ms of game time). Every per-car record
//!   below holds the serial and the stamp, so every count is in car
//!   sub-steps and in game seconds.
//! - **Releases** (§4.1): five kind sites ([`Site::Green`],
//!   [`Site::Yield`], [`Site::Allway`], [`Site::StopNoOpp`],
//!   [`Site::StopEmpty`]) write a kind hint when their release condition
//!   holds; the shared crossing test `0x733f53` ([`Site::Cross`]) turns
//!   the hint into a release record (path bit 9 or box); right turn on red
//!   `0x734362` ([`Site::Rtor`]) and merge `0x733cf5` ([`Site::Merge`])
//!   record directly. `edx` is live across `0x733f53` and `0x734362`
//!   (§0 fact 1): every stub of this module keeps `edx`.
//! - **First move** (§4.2): the stub at `0x733ada` ([`Site::Move`],
//!   `0x71db30`, the speed update of pass C) reads `t = [A+0x184]`
//!   before the original and `v'`, the flags after it; `moved = v' > 0 &&
//!   !(bit 0 && v' <= 0.5)` (the snap the caller applies). A pending
//!   release then gives the sub-steps (and game time) from the release to
//!   the first move, and the time stood before it.
//!
//! **Storage.** Fixed statics only: one per-car table of 16,384 records
//! indexed by `transIdx` (entry `+0x10`, as `car_sleep`), each with the
//! agent pointer for identity, plus one state byte per record that lets
//! the `0x733ada` stub skip its body for a moving car with nothing open.
//!
//! Everything here except [`live`] is portable and allocation-free.

use core::sync::atomic::{AtomicU8, AtomicU32, AtomicU64, Ordering};

use crate::car_step::add64;
use crate::crossing::headway::{HeadwayClock, quanta};
use crate::fast_step::FastIdent;

/// Environment variable: `1` installs the count (`0` or unset = off).
pub const DELAY_COUNT_ENV: &str = "SC13_DELAY_COUNT";

// ---------------------------------------------------------------------------
// Facts (SPEC_COUNT §A.2, §4; [V] = read in the image, [I] = inferred).

/// Agent field offsets and flag bits the stubs and bodies read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DelayFacts {
    /// Agent `+0x40`: flags [V].
    pub flags: u32,
    /// Agent `+0x15c`: speed `v` (`f32`) [V].
    pub speed: u32,
    /// Agent `+0x184`: time stood (`f32`, `dt` units; `+= h` while `v' ==
    /// 0` and bit 1 clear, `0` on any `v' > 0`, §0 fact 4) [V].
    pub stood: u32,
    /// Agent `+0x1c0`: the slot leader's `transIdx` (`-1` = none) [V].
    pub leader: u32,
    /// Entry `+0x10`: `transIdx` [V].
    pub trans_idx: u32,
    /// `veh + 0x29c`: `h` of this sub-step [V].
    pub veh_h: u32,
    /// Flag bit 0: stop mode [V].
    pub bit_stop: u32,
    /// The snap at `0x733adf..0x733b09`: with bit 0, `v' <= 0.5` → 0 [V].
    pub snap_bits: u32,
}

/// The facts of 10.3.6.0.
pub const FACTS: DelayFacts = DelayFacts {
    flags: 0x40,
    speed: 0x15c,
    stood: 0x184,
    leader: 0x1c0,
    trans_idx: 0x10,
    veh_h: 0x29c,
    bit_stop: 1,
    snap_bits: 0x3f00_0000,
};

/// Pointers below this (or at / above [`MAX_PTR`]) are never dereferenced.
pub const MIN_PTR: u32 = 0x1_0000;
/// See [`MIN_PTR`].
pub const MAX_PTR: u32 = 0xFFFF_0000;

/// `true` for a pointer the bodies may read (plausible and aligned).
#[must_use]
pub const fn plausible(p: u32) -> bool {
    p >= MIN_PTR && p < MAX_PTR && p.is_multiple_of(4)
}

/// Records in the per-car table (`transIdx` below this; as `car_sleep`).
pub const MAX_IDX: u32 = crate::horizon::MAX_IDX;

/// A release with no first move after this many sub-steps is stale
/// (SPEC_COUNT §4.2).
pub const STALE_AFTER: u32 = 64;
/// The sweep runs every this many sub-steps (a power of two).
pub const SWEEP_EVERY: u32 = 256;

// ---------------------------------------------------------------------------
// The setting.

/// The session setting.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DelayConfig {
    /// `SC13_DELAY_COUNT=1`.
    pub requested: bool,
}

/// What is wrong with [`DELAY_COUNT_ENV`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DelayEnvProblem {
    /// Not `0` or `1`.
    #[default]
    Value,
    /// With §36.16 extra sub-steps: an extra piece runs the pre-pass #6
    /// (the serial) without moving a car.
    Extra,
    /// With the §36.32 part timers: they own #6 `0x7360b7`.
    PartTime,
    /// With §36.36 two-rate parts: they own #6 `0x7360b7`.
    TwoRateParts,
}

/// An invalid [`DELAY_COUNT_ENV`] value or combination.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DelayEnvError {
    /// The raw value.
    pub value: String,
    /// What is wrong.
    pub problem: DelayEnvProblem,
}

impl core::fmt::Display for DelayEnvError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let (var, v) = (DELAY_COUNT_ENV, &self.value);
        match self.problem {
            DelayEnvProblem::Value => write!(f, "{var}={v:?}: expected 0 or 1"),
            DelayEnvProblem::Extra => write!(
                f,
                "{var}={v:?}: not valid with {} (an extra piece runs the pre-pass call #6 0x7360b7, where the sub-step serial is kept, without moving a car)",
                crate::car_step::CAR_STEP_EXTRA_ENV
            ),
            DelayEnvProblem::PartTime => write!(
                f,
                "{var}={v:?}: not valid with {} (both put their own stub at the pre-pass call #6 0x7360b7)",
                crate::substep_probe::CAR_STEP_PART_TIME_ENV
            ),
            DelayEnvProblem::TwoRateParts => write!(
                f,
                "{var}={v:?}: not valid with {} in the parts form (both put their own stub at the pre-pass call #6 0x7360b7)",
                crate::two_rate::CAR_STEP_TWO_RATE_ENV
            ),
        }
    }
}

impl DelayConfig {
    /// Off.
    pub const OFF: Self = Self { requested: false };

    /// Reads [`DELAY_COUNT_ENV`]. Valid on any preset, with the regular
    /// step, `SC13_CAR_STEP_SPLIT`, `SC13_CAR_STEP_MAX` and every other
    /// setting except the ones that own the pre-pass call #6 `0x7360b7`
    /// (`car_step`: the parsed car step settings).
    ///
    /// # Errors
    /// A value other than `0` / `1`; `1` with `SC13_CAR_STEP_EXTRA`,
    /// `SC13_CAR_STEP_PART_TIME` or two-rate parts.
    pub fn from_env(
        get: impl Fn(&str) -> Option<String>,
        car_step: &crate::car_step::CarStepConfig,
    ) -> Result<Self, DelayEnvError> {
        let Some(v) = get(DELAY_COUNT_ENV) else {
            return Ok(Self::OFF);
        };
        let err = |problem| DelayEnvError {
            value: v.clone(),
            problem,
        };
        match v.trim() {
            "0" => Ok(Self::OFF),
            "1" => {
                if car_step.extra.is_some() {
                    return Err(err(DelayEnvProblem::Extra));
                }
                if car_step.part_time {
                    return Err(err(DelayEnvProblem::PartTime));
                }
                if car_step.two_rate & crate::two_rate::PARTS_FORM != 0 {
                    return Err(err(DelayEnvProblem::TwoRateParts));
                }
                Ok(Self { requested: true })
            }
            _ => Err(err(DelayEnvProblem::Value)),
        }
    }
}

// ---------------------------------------------------------------------------
// The sites.

/// The redirected call sites, in the order of `profiles::DELAY_SITES`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Site {
    /// `0x7360b7` → `0x735d90` (#6 pre-pass, `ret`): the sub-step serial.
    Serial = 0,
    /// `0x7343dd` → `0x6c74a0` (`ret 8`): green, `al == 0` releases.
    Green,
    /// `0x73411b` → `0x6c74a0` (`ret 8`): yield, `al == 0` releases.
    Yield,
    /// `0x733f1d` → `0x72c3a0` (`ret 0x10`): all-way, `al != 0` releases.
    Allway,
    /// `0x733fb8` → `0x6c7030` (`ret 8`): two-way stop, `eax == -1` (no
    /// opposing approach) releases.
    StopNoOpp,
    /// `0x73401b` → `0x72e6d0` (`ret 0x1c`): two-way stop, `eax == -1`
    /// (upstream empty) releases.
    StopEmpty,
    /// `0x733f53` → `0x71f7f0` (`ret 0x10`, `edx` live): the shared
    /// crossing test of the four kinds above; `al != 0` → box, else bit 9.
    Cross,
    /// `0x734362` → `0x71f7f0` (`ret 0x10`, `edx` live): right turn on
    /// red; `al == 0` → bit 9, else box.
    Rtor,
    /// `0x733cf5` → `0x72f9c0` (`ret 0x14`): merge, `al == 0` releases
    /// (bit 8 cleared, no bit 9).
    Merge,
    /// `0x733ada` → `0x71db30` (`ret 8`): the speed update of pass C.
    Move,
    /// Item 3: `0x730051` → exitClear `0x72bd10` (`ret 0x10`): the
    /// pre-pass walk.
    ExitPre,
    /// `0x72f9e1` → `0x72bd10`: inside the turn / merge test `0x72f9c0`
    /// (called from the pre-pass, A, or C's merge release `0x733cf5`).
    ExitTurn,
    /// `0x733f0a` → `0x72bd10`: C, the all-way branch.
    ExitAllway,
    /// `0x733f9b` → `0x72bd10`: C, the two-way-stop branch.
    ExitStop,
    /// `0x72bf2f` → `0x720a60` (`ret 0xc`): the box loop inside exitClear
    /// (`ebp` = box car B, `ebx` = `&e_B[+0x10]`, `edi` = our exit link).
    ExitLane,
    /// Item 4: `0x72ade8` → box entry `0x731ec0` (`ret 0x20`, `eax` live):
    /// inside EnterLink `0x72acd0` (chained box, also from a box exit).
    Enter0,
    /// `0x733f87` → `0x731ec0`: the release path, already past the line.
    Enter1,
    /// `0x734396` → `0x731ec0`: right turn on red.
    Enter2,
    /// `0x7346c0` → `0x731ec0`.
    Enter3,
    /// `0x734769` → `0x731ec0`: the moving crossing after `0x73478f`.
    Enter4,
    /// `0x734826` → `0x731ec0`.
    Enter5,
    /// `0x732394` → box exit `0x72e4e0` (`ret 0x18`, `eax` live): the
    /// zero-time exit inside `0x731ec0`.
    ZeroExit,
    /// `0x734979` → `0x72e4e0`: the normal C' exit.
    BoxExit,
}

/// Number of sites.
pub const SITES: usize = Site::BoxExit as usize + 1;
/// Install mask (bit = [`Site`] word): every site (the delay records).
pub const MASK_ALL: u32 = (1 << SITES) - 1;
/// Install mask: the speed update `0x733ada` alone (§36.42 micro step).
pub const MASK_MICRO: u32 = 1 << Site::Move as u32;
/// Install mask: the sub-step serial at the pre-pass call #6 `0x7360b7`
/// (§36.44 standing start: the generation of the leader rows).
pub const MASK_SERIAL: u32 = 1 << Site::Serial as u32;
/// Install mask: the four exitClear calls, the box loop `0x72bf2f` and the
/// merge call `0x733cf5` (its mode C for `0x72f9e1`): §36.43 late
/// admission.
pub const MASK_LATE: u32 = (1 << Site::Merge as u32)
    | (1 << Site::ExitPre as u32)
    | (1 << Site::ExitTurn as u32)
    | (1 << Site::ExitAllway as u32)
    | (1 << Site::ExitStop as u32)
    | (1 << Site::ExitLane as u32);
/// §36.56: the walk's exitClear call `0x730051` alone (the micro step's
/// rule `unblock` opens and closes the walk's call in its bodies).
pub const MASK_UNBLOCK: u32 = 1 << Site::ExitPre as u32;
/// Item 4: the box-entry sites.
pub const ENTRY_SITES: usize = 6;
/// Their names.
pub const ENTRY_NAMES: [&str; ENTRY_SITES] = [
    "0x72ade8", "0x733f87", "0x734396", "0x7346c0", "0x734769", "0x734826",
];
/// A box record older than this many sub-steps is dropped as lost (the
/// arrivals, lot exits and the gridlock cull leave without `0x72e4e0`).
pub const BOX_LOST_AFTER: u32 = 512;
/// Residence bins (sub-steps from the entry to the C' exit).
pub const RES_BINS: usize = 4;
/// Their names.
pub const RES_NAMES: [&str; RES_BINS] = ["1", "2", "3", "4+"];

impl Site {
    /// Every site in table order.
    pub const ALL: [Self; SITES] = [
        Self::Serial,
        Self::Green,
        Self::Yield,
        Self::Allway,
        Self::StopNoOpp,
        Self::StopEmpty,
        Self::Cross,
        Self::Rtor,
        Self::Merge,
        Self::Move,
        Self::ExitPre,
        Self::ExitTurn,
        Self::ExitAllway,
        Self::ExitStop,
        Self::ExitLane,
        Self::Enter0,
        Self::Enter1,
        Self::Enter2,
        Self::Enter3,
        Self::Enter4,
        Self::Enter5,
        Self::ZeroExit,
        Self::BoxExit,
    ];

    /// The site of a stub word (unknown = `None`).
    #[must_use]
    pub const fn from_word(w: u32) -> Option<Self> {
        if (w as usize) < SITES {
            Some(Self::ALL[w as usize])
        } else {
            None
        }
    }
}

// ---------------------------------------------------------------------------
// Kinds, paths, bins.

/// The kind of a release.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Kind {
    /// Signal, bit 7 (`0x7343dd`).
    Green = 0,
    /// Yield, bit 6 (`0x73411b`).
    Yield,
    /// All-way, bit 5 (`0x733f1d`).
    Allway,
    /// Two-way stop, no opposing approach (`0x733fb8`).
    StopNoOpp,
    /// Two-way stop, upstream empty (`0x73401b`).
    StopEmpty,
    /// Right turn on red (`0x734362`).
    Rtor,
    /// Merge, bit 8 (`0x733cf5`).
    Merge,
    /// The shared crossing test `0x733f53` without a matching hint.
    Unknown,
}

/// Number of kinds.
pub const KINDS: usize = Kind::Unknown as usize + 1;
/// Kind names (lines).
pub const KIND_NAMES: [&str; KINDS] = [
    "green",
    "yield",
    "allway",
    "stop2 no-opp",
    "stop2 empty",
    "rtor",
    "merge",
    "unknown",
];

impl Kind {
    /// The kind of a word (anything else = [`Self::Unknown`]).
    #[must_use]
    pub const fn from_word(w: u32) -> Self {
        match w {
            0 => Self::Green,
            1 => Self::Yield,
            2 => Self::Allway,
            3 => Self::StopNoOpp,
            4 => Self::StopEmpty,
            5 => Self::Rtor,
            6 => Self::Merge,
            _ => Self::Unknown,
        }
    }
}

/// Where a released car goes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Path {
    /// Bit 9 set (`0x734131` / `0x7343a4`): waits in place, crosses later.
    Bit9 = 0,
    /// Entered the box at once (`0x733f87` / `0x734396`).
    Box,
    /// Merge: bit 8 cleared, no bit 9; free from the next A.
    Free,
}

/// Number of paths.
pub const PATHS: usize = 3;
/// Path names.
pub const PATH_NAMES: [&str; PATHS] = ["bit 9", "box", "free"];

impl Path {
    /// The path of a word (anything above 1 = [`Self::Free`]).
    #[must_use]
    pub const fn from_word(w: u32) -> Self {
        match w {
            0 => Self::Bit9,
            1 => Self::Box,
            _ => Self::Free,
        }
    }
}

/// Bins of the sub-steps from a release to the first move.
pub const LAG_BINS: usize = 6;
/// Their names.
pub const LAG_NAMES: [&str; LAG_BINS] = ["1", "2", "3", "4", "5-8", "9+"];

/// The bin of `n` sub-steps from a release to the first move (`n >= 1`;
/// `0` cannot happen, it goes to the first bin).
#[must_use]
pub const fn lag_bin(n: u32) -> usize {
    match n {
        0 | 1 => 0,
        2 => 1,
        3 => 2,
        4 => 3,
        5..=8 => 4,
        _ => 5,
    }
}

/// `t` (`f32` `dt` units) in stamp units (2^-16 `dt`), rounded down,
/// clamped to `[0, 2^30]`; NaN and negatives give 0. SSE only.
#[must_use]
pub fn stamps_of(t: f32) -> u32 {
    let x = t * 65_536.0;
    if x >= 1_073_741_824.0 {
        1 << 30
    } else if x > 0.0 {
        x as i32 as u32
    } else {
        0
    }
}

/// `true` for an `f32` above 0 (positive, not NaN; integer test).
#[inline]
#[must_use]
pub const fn positive(bits: u32) -> bool {
    bits.wrapping_sub(1) < 0x7F80_0000
}

/// The speed after the caller's snap (`0x733adf..0x733b09`): with stop
/// mode (bit 0) a `v'` of at most 0.5 becomes 0 (bits; `v'` assumed not
/// negative, as the speed update leaves it).
#[inline]
#[must_use]
pub const fn snapped(flags: u32, v_bits: u32) -> u32 {
    if flags & FACTS.bit_stop != 0 && v_bits & 0x7FFF_FFFF <= FACTS.snap_bits {
        0
    } else {
        v_bits
    }
}

/// `moved` of SPEC_COUNT §4.2 step 4: `v' > 0` after the snap.
#[inline]
#[must_use]
pub const fn moved(flags: u32, v_bits: u32) -> bool {
    positive(snapped(flags, v_bits))
}

// ---------------------------------------------------------------------------
// The per-car table.

/// Words per record (the §36.41 words, then the §36.47 flow words).
pub const REC_WORDS: usize = flow::R_X_END;
/// Record word: the agent pointer (`0` = empty).
pub const R_AGENT: usize = 0;
/// The pending release: `1 + kind | path << 8` (`0` = none).
pub const R_REL: usize = 1;
/// Its serial.
pub const R_REL_SERIAL: usize = 2;
/// Its stamp.
pub const R_REL_T: usize = 3;
/// The serial of the body's last visit.
pub const R_SEEN: usize = 4;
/// Item 2: the open stop-line streak: its length in sub-steps (`0` =
/// none), the speed lost (`f32` bits of the sum), its game time (stamps).
pub const R_SL_LEN: usize = 5;
/// See [`R_SL_LEN`].
pub const R_SL_LOST: usize = 6;
/// See [`R_SL_LEN`].
pub const R_SL_T: usize = 7;
/// Item 2: the open leader streak, as [`R_SL_LEN`].
pub const R_LD_LEN: usize = 8;
/// See [`R_LD_LEN`].
pub const R_LD_LOST: usize = 9;
/// See [`R_LD_LEN`].
pub const R_LD_T: usize = 10;
/// Item 2: the serial of the first standing sub-step of the current stand
/// (`0` = not standing).
pub const R_STAND_SINCE: usize = 11;
/// Item 2: the leader's `transIdx + 1` from the last standing sub-step with
/// `[A+0x1c0] != -1` (`0` = none).
pub const R_LEADER: usize = 12;
/// Item 2: the serial of the last first move after a stand (`0` = none).
pub const R_FIRST_MOVE: usize = 13;
/// Its stamp.
pub const R_FIRST_MOVE_T: usize = 14;
/// Item 5: the headway sequence number of the last standing sub-step (`0`
/// = none).
pub const R_LAST_STAND_HW: usize = 15;
/// Item 4: the serial of the box entry (`0` = none).
pub const R_BOX: usize = 16;
/// Its site (`0..6`) and `1 << 8` when chained (entered inside a box
/// exit).
pub const R_BOX_VIA: usize = 17;
/// Its stamp.
pub const R_BOX_T: usize = 18;

/// State byte bit: a release is pending.
pub const OPEN_REL: u8 = 1;
/// State byte bit: a stop-line streak is open.
pub const OPEN_SL: u8 = 2;
/// State byte bit: a leader streak is open.
pub const OPEN_LD: u8 = 4;
/// State byte bit: the car stands (a stand record is open).
pub const OPEN_STAND: u8 = 8;
/// State byte bit: a box record is open.
pub const OPEN_BOX: u8 = 16;

/// Flag bit 2: leader binding [V].
pub const BIT_LEADER: u32 = 1 << 2;
/// Flag bit 4: stop-line binding [V].
pub const BIT_LINE: u32 = 1 << 4;
/// Flag bit 10: in a junction box [V].
pub const BIT_BOX: u32 = 1 << 10;

/// How a streak ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum End {
    /// The binding bit cleared while the car still moved (the block went
    /// away; the leader moved off).
    Cleared = 0,
    /// The car reached `v = 0` (after the snap).
    Standstill,
    /// The car is in a box (bit 10) at the next visit: it crossed.
    Crossed,
    /// The car vanished (the record was taken over, or not seen for
    /// [`STALE_AFTER`] sub-steps).
    Lost,
}

/// Number of [`End`]s.
pub const ENDS: usize = 4;
/// Their names (stop line; the leader line says `went free` for the first).
pub const END_NAMES: [&str; ENDS] = ["block gone", "standstill", "crossed", "lost"];
/// Streak length bins (sub-steps).
pub const LEN_BINS: usize = 4;
/// Their names.
pub const LEN_NAMES: [&str; LEN_BINS] = ["1", "2", "3", "4+"];
/// Upper edges of the speed-lost bins (m per `dt` unit; `[lo, hi)`).
pub const LOST_EDGES: [u32; 4] = [10, 50, 150, 300];
/// Number of speed-lost bins.
pub const LOST_BINS: usize = 5;
/// Their names.
pub const LOST_NAMES: [&str; LOST_BINS] = ["<10", "10-50", "50-150", "150-300", ">=300"];
/// Start-lag bins (sub-steps after the leader's first move).
pub const SLAG_BINS: usize = 5;
/// Their names.
pub const SLAG_NAMES: [&str; SLAG_BINS] = ["0", "1", "2", "3", "4+"];

/// The length bin of a streak of `n >= 1` sub-steps.
#[must_use]
pub const fn len_bin(n: u32) -> usize {
    match n {
        0 | 1 => 0,
        2 => 1,
        3 => 2,
        _ => 3,
    }
}

/// The speed-lost bin of `m` (whole m per `dt`).
#[must_use]
pub fn lost_bin(m: u32) -> usize {
    LOST_EDGES
        .iter()
        .position(|&e| m < e)
        .unwrap_or(LOST_BINS - 1)
}

/// An `f32` sum of speed (bits) in whole m per `dt`, rounded, clamped to
/// `[0, 2^30]` (NaN = 0). SSE only.
#[must_use]
pub fn whole(bits: u32) -> u32 {
    let x = f32::from_bits(bits) + 0.5;
    if x >= 1_073_741_824.0 {
        1 << 30
    } else if x >= 1.0 {
        x as i32 as u32
    } else {
        0
    }
}

/// `a` is before `b` (serials, wrapping).
#[must_use]
pub const fn before(a: u32, b: u32) -> bool {
    (a.wrapping_sub(b) as i32) < 0
}

/// One record (plain words, main thread).
#[derive(Debug)]
pub struct Rec {
    w: [AtomicU32; REC_WORDS],
}

impl Rec {
    /// Empty.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            w: [const { AtomicU32::new(0) }; REC_WORDS],
        }
    }

    /// One word.
    #[must_use]
    pub fn get(&self, i: usize) -> u32 {
        self.w.get(i).map_or(0, |w| w.load(Ordering::Relaxed))
    }

    /// Sets one word.
    pub fn set(&self, i: usize, v: u32) {
        if let Some(w) = self.w.get(i) {
            w.store(v, Ordering::Relaxed);
        }
    }

    fn clear(&self) {
        for w in &self.w {
            w.store(0, Ordering::Relaxed);
        }
    }
}

impl Default for Rec {
    fn default() -> Self {
        Self::new()
    }
}

/// The per-car table and its state bytes (1 MiB + 16 KiB in `.bss`).
#[derive(Debug)]
pub struct Recs {
    recs: [Rec; MAX_IDX as usize],
    /// One state byte per record (`0` = nothing open: the `0x733ada` stub
    /// skips the body of a moving car). The stub addresses it by `sym`.
    pub open: [AtomicU8; MAX_IDX as usize],
}

impl Recs {
    /// Every record empty.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            recs: [const { Rec::new() }; MAX_IDX as usize],
            open: [const { AtomicU8::new(0) }; MAX_IDX as usize],
        }
    }

    /// Empties every record.
    pub fn clear(&self) {
        for (r, o) in self.recs.iter().zip(&self.open) {
            if r.get(R_AGENT) != 0 || o.load(Ordering::Relaxed) != 0 {
                r.clear();
                o.store(0, Ordering::Relaxed);
            }
        }
    }

    /// Record `ti`.
    #[must_use]
    pub fn rec(&self, ti: u32) -> Option<&Rec> {
        self.recs.get(ti as usize)
    }

    /// State byte `ti`.
    #[must_use]
    pub fn open(&self, ti: u32) -> u8 {
        self.open
            .get(ti as usize)
            .map_or(0, |o| o.load(Ordering::Relaxed))
    }

    fn set_open(&self, ti: u32, v: u8) {
        if let Some(o) = self.open.get(ti as usize) {
            o.store(v, Ordering::Relaxed);
        }
    }

    /// Records in use.
    #[must_use]
    pub fn used(&self) -> usize {
        self.recs.iter().filter(|r| r.get(R_AGENT) != 0).count()
    }
}

impl Default for Recs {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------
// Cells.

/// Car sub-steps counted (the serial stub).
pub const C_SUBSTEPS: usize = 0;
/// Their game time (stamp units).
pub const C_SUBSTEP_T: usize = 1;
/// Release conditions seen at the kind sites, per kind ([`KINDS`]).
pub const C_HINT: usize = 2;
/// Releases recorded, per kind.
pub const C_REL: usize = C_HINT + KINDS;
/// Releases recorded, per path ([`PATHS`]).
pub const C_REL_PATH: usize = C_REL + KINDS;
/// First moves after a release, per kind.
pub const C_MOVED: usize = C_REL_PATH + PATHS;
/// Releases without a first move within [`STALE_AFTER`] sub-steps, per
/// kind.
pub const C_STALE: usize = C_MOVED + KINDS;
/// The game time from the release to the first move, per kind (stamps).
pub const C_WAIT_T: usize = C_STALE + KINDS;
/// The time stood before the first move (`[A+0x184]`), per kind
/// (stamps).
pub const C_STOOD_T: usize = C_WAIT_T + KINDS;
/// Sub-steps from the release to the first move, per kind
/// ([`KINDS`] × [`LAG_BINS`]).
pub const C_LAG_KIND: usize = C_STOOD_T + KINDS;
/// The same per path ([`PATHS`] × [`LAG_BINS`]).
pub const C_LAG_PATH: usize = C_LAG_KIND + KINDS * LAG_BINS;
/// First moves after a release, per path.
pub const C_MOVED_PATH: usize = C_LAG_PATH + PATHS * LAG_BINS;
/// The game time from the release to the first move, per path (stamps).
pub const C_WAIT_T_PATH: usize = C_MOVED_PATH + PATHS;
/// A release recorded while another was pending for the car (the older
/// one is dropped).
pub const C_OVERWRITE: usize = C_WAIT_T_PATH + PATHS;
/// `0x71db30` bodies run (the lean path is not counted).
pub const C_MOVE_BODY: usize = C_OVERWRITE + 1;
/// `transIdx` at or above [`MAX_IDX`] (or negative).
pub const C_INDEX_OVER: usize = C_MOVE_BODY + 1;
/// A record taken over by another agent (its open state dropped).
pub const C_IDENTITY: usize = C_INDEX_OVER + 1;
/// At `0x733ada`, `esi` is not the agent argument (counted; the argument
/// is used).
pub const C_ESI_NOT_A: usize = C_IDENTITY + 1;
/// At `0x733f1d` / `0x733cf5`, `ebx` is not the entry argument or `esi`
/// not the agent argument (a check of the register facts used at
/// `0x733ada`, `0x733f53` and `0x734362`).
pub const C_REG_NOT_ARG: usize = C_ESI_NOT_A + 1;
/// An implausible agent or entry pointer (nothing read).
pub const C_BAD_PTR: usize = C_REG_NOT_ARG + 1;
/// Pass-throughs: inactive or kill switch (stub, `lock inc`).
pub const C_INACTIVE: usize = C_BAD_PTR + 1;
/// Pass-throughs: another thread (stub, `lock inc`).
pub const C_THREAD: usize = C_INACTIVE + 1;
/// Pass-throughs: `ecx` not the cartraffic object at `0x7360b7` /
/// `0x733ada` (stub, `lock inc`).
pub const C_OTHER_THIS: usize = C_THREAD + 1;
/// Item 2: stop-line streaks (bit 4, `v > 0` at the stub's entry): per
/// [`End`], the count, then [`LEN_BINS`] lengths, [`LOST_BINS`] speed-lost
/// bins, the speed lost (whole m per `dt`) and the game time (stamps):
/// [`STREAK_CELLS`] cells per end.
pub const C_SL: usize = C_OTHER_THIS + 1;
/// Cells per end of a streak kind.
pub const STREAK_CELLS: usize = 1 + LEN_BINS + LOST_BINS + 2;
/// Item 2: leader streaks (bits 0 and 2, `v > 0`), as [`C_SL`].
pub const C_LD: usize = C_SL + ENDS * STREAK_CELLS;
/// Item 2: first moves after a stand (`[A+0x184] > 0` before the call).
pub const C_FIRST: usize = C_LD + ENDS * STREAK_CELLS;
/// Their time stood (`[A+0x184]`, stamps).
pub const C_FIRST_STOOD_T: usize = C_FIRST + 1;
/// Start lag behind the leader's first move ([`SLAG_BINS`] cells).
pub const C_SLAG: usize = C_FIRST_STOOD_T + 1;
/// Its game time (stamps), over the known lags.
pub const C_SLAG_T: usize = C_SLAG + SLAG_BINS;
/// Unknown lag: no leader index while standing (a head car).
pub const C_SLAG_NO_LEADER: usize = C_SLAG_T + 1;
/// Unknown lag: the leader's `transIdx` beyond the table.
pub const C_SLAG_BEYOND: usize = C_SLAG_NO_LEADER + 1;
/// Unknown lag: the leader made no first move since this car began to
/// stand.
pub const C_SLAG_NOT_STARTED: usize = C_SLAG_BEYOND + 1;
/// Unknown lag: the stand was not seen by the body (no stand record).
pub const C_SLAG_UNSEEN: usize = C_SLAG_NOT_STARTED + 1;
/// Item 3: exitClear per row ([`EXIT_ROWS`] × [`EC_CELLS`]): calls,
/// refused, refused by a box block, refused for room, of them with a
/// same-approach box car adding, refused only by box cars that leave in
/// this sub-step (the dry call returned clear), of them first refused by a
/// box block, by room.
pub const C_EC: usize = C_SLAG_UNSEEN + 1;
/// Cells per exitClear row.
pub const EC_CELLS: usize = 8;
/// Item 3: box cars seen by the box loop (first calls).
pub const C_EC_SEEN: usize = C_EC + EXIT_ROWS * EC_CELLS;
/// Of them on our exit lane (`0x720a60 == exit lane`).
pub const C_EC_MATCHING: usize = C_EC_SEEN + 1;
/// Dry calls (= refusals).
pub const C_EC_DRY: usize = C_EC_MATCHING + 1;
/// WILL_LEAVE evaluated in dry calls.
pub const C_EC_EVAL: usize = C_EC_DRY + 1;
/// Box cars hidden in dry calls (WILL_LEAVE true).
pub const C_EC_HIDDEN: usize = C_EC_EVAL + 1;
/// Of them on our exit lane and bound for our exit link (they mattered).
pub const C_EC_LEAVING: usize = C_EC_HIDDEN + 1;
/// The box-loop stub without an open outer call (0 expected).
pub const C_EC_OUTSIDE: usize = C_EC_LEAVING + 1;
/// An outer call while another was open (0 expected).
pub const C_EC_NESTED: usize = C_EC_OUTSIDE + 1;
/// Item 4: box entries per site ([`ENTRY_SITES`]): bit 10 set after the
/// call, or a zero-time exit inside it.
pub const C_BOX_ENTRY: usize = C_EC_NESTED + 1;
/// Zero-time exits per entry site.
pub const C_BOX_ZERO: usize = C_BOX_ENTRY + ENTRY_SITES;
/// Calls of `0x731ec0` that entered no box (the lot path).
pub const C_BOX_LOT: usize = C_BOX_ZERO + ENTRY_SITES;
/// Entries inside a box exit (chained).
pub const C_BOX_CHAINED: usize = C_BOX_LOT + 1;
/// An entry while the car's box record was still open.
pub const C_BOX_REENTRY: usize = C_BOX_CHAINED + 1;
/// C' exits (`0x734979`).
pub const C_BOX_EXITS: usize = C_BOX_REENTRY + 1;
/// Residence of the C' exits with a record, entered in C (`0..4`) and
/// chained (`4..8`): [`RES_BINS`] sub-step bins each.
pub const C_BOX_RES: usize = C_BOX_EXITS + 1;
/// Sum of their residences (sub-steps).
pub const C_BOX_RES_N: usize = C_BOX_RES + 2 * RES_BINS;
/// Sum of their residences (stamps).
pub const C_BOX_RES_T: usize = C_BOX_RES_N + 1;
/// C' exits with a record per entry site.
pub const C_BOX_EXIT_SITE: usize = C_BOX_RES_T + 1;
/// Their residence sums per entry site (sub-steps).
pub const C_BOX_RES_N_SITE: usize = C_BOX_EXIT_SITE + ENTRY_SITES;
/// C' exits without a record (entered before the arm, beyond the table,
/// another agent).
pub const C_BOX_NO_REC: usize = C_BOX_RES_N_SITE + ENTRY_SITES;
/// Box records dropped after [`BOX_LOST_AFTER`] sub-steps or taken over
/// (arrivals, lot exits, the cull).
pub const C_BOX_LOST: usize = C_BOX_NO_REC + 1;
/// Number of cells.
pub const CELLS: usize = C_BOX_LOST + 1;

/// The per-frame cells (plain words, main thread; the stubs `lock inc`
/// the pass-through cells).
#[repr(C)]
#[derive(Debug)]
pub struct DelayCells {
    /// The values.
    pub cells: [AtomicU32; CELLS],
}

impl Default for DelayCells {
    fn default() -> Self {
        Self::new()
    }
}

impl DelayCells {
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
        let _ = self.take();
    }
}

/// A copy of the totals.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DelaySnapshot {
    /// The cells, summed.
    pub cells: [u64; CELLS],
    /// Cartraffic frames folded.
    pub frames: u64,
}

impl Default for DelaySnapshot {
    fn default() -> Self {
        Self {
            cells: [0; CELLS],
            frames: 0,
        }
    }
}

impl DelaySnapshot {
    /// One cell.
    #[must_use]
    pub fn get(&self, i: usize) -> u64 {
        self.cells.get(i).copied().unwrap_or(0)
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
pub struct DelayStats {
    cells: [AtomicU64; CELLS],
    frames: AtomicU64,
}

impl Default for DelayStats {
    fn default() -> Self {
        Self::new()
    }
}

impl DelayStats {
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
    pub fn snapshot(&self) -> DelaySnapshot {
        let mut s = DelaySnapshot::default();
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

/// The stubs' switch.
#[repr(C)]
#[derive(Debug, Default)]
pub struct DelayState {
    /// `1` while inside the cartraffic `DtUpdate` with the kill switch
    /// clear (the stubs' first test).
    pub active: AtomicU32,
    /// `1` while armed.
    pub armed: AtomicU32,
    /// `1`: the delay records run (`SC13_DELAY_COUNT=1`); `0`: the sites
    /// are installed only for a feature that shares them (§36.42 micro
    /// step at `0x733ada`, §36.43 late admission at the exitClear sites):
    /// the speed-update stub returns right after its call.
    pub records: AtomicU32,
}

impl DelayState {
    /// Disarmed.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            active: AtomicU32::new(0),
            armed: AtomicU32::new(0),
            records: AtomicU32::new(1),
        }
    }

    /// `true` while the delay records run.
    #[must_use]
    pub fn records(&self) -> bool {
        self.records.load(Ordering::Relaxed) != 0
    }

    /// `true` while armed.
    #[must_use]
    pub fn armed(&self) -> bool {
        self.armed.load(Ordering::Acquire) != 0
    }
}

/// The kind hint of SPEC_COUNT §4.1: written by a kind site whose release
/// condition held, consumed by the next `0x733f53` call.
#[repr(C)]
#[derive(Debug, Default)]
pub struct Hint {
    /// The agent (`esi`, or the argument at `0x733f1d`); `0` = none.
    pub agent: AtomicU32,
    /// [`Kind`] word.
    pub kind: AtomicU32,
    /// The serial it was written in.
    pub serial: AtomicU32,
}

impl Hint {
    /// Empty.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            agent: AtomicU32::new(0),
            kind: AtomicU32::new(0),
            serial: AtomicU32::new(0),
        }
    }

    /// Forgets it.
    pub fn clear(&self) {
        self.agent.store(0, Ordering::Relaxed);
    }
}

/// The car whose speed update ran last (for the headway's stood split).
#[repr(C)]
#[derive(Debug, Default)]
pub struct Current {
    /// Its agent (`0` = none).
    pub agent: AtomicU32,
    /// Its `transIdx`.
    pub ti: AtomicU32,
}

impl Current {
    /// None.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            agent: AtomicU32::new(0),
            ti: AtomicU32::new(0),
        }
    }
}

/// The registers a generic stub saw at entry and its stack arguments
/// (the frame it hands to the bodies).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Regs {
    /// `esi`.
    pub esi: u32,
    /// `ebx`.
    pub ebx: u32,
    /// `edi`.
    pub edi: u32,
    /// `ebp`.
    pub ebp: u32,
    /// `ecx` (`this`).
    pub ecx: u32,
    /// The original's result (`eax`).
    pub eax: u32,
    /// The stack arguments (first argument first; unused ones 0).
    pub args: [u32; 8],
    /// At `0x72bf2f` only: the caller's exit lane (stub `[esp+0x38]`) and
    /// from-link (stub `[esp+0x2c]`) at the stub's entry (SPEC_COUNT §1.3).
    pub caller: [u32; 2],
}

/// The game calls a body may make besides reading memory (the live
/// implementation calls the game; a closure reader is a [`Game`] whose
/// dry exitClear answers "clear").
pub trait Game {
    /// One word of game memory (raw in the live bodies, after the pointer
    /// checks).
    fn rd(&self, a: u32) -> u32;
    /// The dry call of exitClear `0x72bd10` with `this` and the four
    /// arguments (SPEC_COUNT §1.4), made while [`ExitCall::dry`] is set;
    /// its `eax`.
    fn exit_clear(&self, this: u32, args: &[u32; 4]) -> u32 {
        let _ = (this, args);
        1
    }
}

impl<F: Fn(u32) -> u32> Game for F {
    fn rd(&self, a: u32) -> u32 {
        self(a)
    }
}

/// Item 3: WILL_LEAVE's speed mode (SPEC_COUNT §A.2.1 step 4).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Mode {
    /// Before A' wrote the box car's target and brake (pre-pass, A):
    /// `v_lo = max(0, v - decel·h)`.
    Pre = 0,
    /// In C, after A': the integrator's `v'`.
    C = 1,
}

/// Item 3: the exitClear call in progress (exitClear is not re-entered;
/// the inner `0x72bf2f` stub reads it).
#[repr(C)]
#[derive(Debug, Default)]
pub struct ExitCall {
    /// `1` while an outer stub's call (or its dry call) runs.
    pub open: AtomicU32,
    /// `1` during the dry call.
    pub dry: AtomicU32,
    /// The row ([`EXIT_ROWS`]).
    pub row: AtomicU32,
    /// [`Mode`] word.
    pub mode: AtomicU32,
    /// The box loop saw a blocking car.
    pub block: AtomicU32,
    /// The box loop saw a same-approach car that adds to `needed`.
    pub adds: AtomicU32,
    /// `1` while C's merge release call `0x733cf5` runs (`0x72f9e1` then
    /// takes mode C).
    pub in_merge: AtomicU32,
    /// Item 4: set by the zero-time exit `0x732394`, read and restored by
    /// the enclosing box-entry stub.
    pub zero: AtomicU32,
    /// Item 4: box exits in progress (an entry inside one is chained).
    pub exit_depth: AtomicU32,
    /// §36.43 `box`: the box loop hid a leaving car of another approach in
    /// this (real) call.
    pub la_hidden: AtomicU32,
}

impl ExitCall {
    /// Nothing open.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            open: AtomicU32::new(0),
            dry: AtomicU32::new(0),
            row: AtomicU32::new(0),
            mode: AtomicU32::new(0),
            block: AtomicU32::new(0),
            adds: AtomicU32::new(0),
            in_merge: AtomicU32::new(0),
            zero: AtomicU32::new(0),
            exit_depth: AtomicU32::new(0),
            la_hidden: AtomicU32::new(0),
        }
    }

    fn clear(&self) {
        for w in [
            &self.open,
            &self.dry,
            &self.block,
            &self.adds,
            &self.in_merge,
            &self.zero,
            &self.exit_depth,
            &self.la_hidden,
        ] {
            w.store(0, Ordering::Relaxed);
        }
    }
}

/// Item 3: exitClear rows: the pre-pass `0x730051`, the turn test
/// `0x72f9e1` called from the pre-pass or A, the same called from C's
/// merge release, C's all-way `0x733f0a`, C's two-way stop `0x733f9b`.
pub const EXIT_ROWS: usize = 5;
/// Row names.
pub const EXIT_ROW_NAMES: [&str; EXIT_ROWS] = [
    "pre-pass 0x730051",
    "turn test (pre-pass or A) 0x72f9e1",
    "turn test (C merge) 0x72f9e1",
    "all-way 0x733f0a",
    "two-way stop 0x733f9b",
];

/// Box entry offsets and agent fields WILL_LEAVE reads (SPEC_COUNT §A.2).
pub mod leave {
    /// Agent `+0x160`: target.
    pub const TARGET: u32 = 0x160;
    /// Agent `+0x168`: brake per step.
    pub const BRAKE: u32 = 0x168;
    /// Agent `+0x34`: accel.
    pub const ACCEL: u32 = 0x34;
    /// Agent `+0x38`: decel.
    pub const DECEL: u32 = 0x38;
    /// Agent `+0x134`: the box curve's arc table (10 `f32`).
    pub const CURVE: u32 = 0x134;
    /// Agent `+0x178`: the box curve parameter.
    pub const PARAM: u32 = 0x178;
    /// Agent `+0x9c` / `+0xa0`: current / next leg (`link*2 | dir`, `i16`).
    pub const LEG: u32 = 0x9c;
    /// See [`LEG`].
    pub const NEXT_LEG: u32 = 0xa0;
    /// Flags that keep a box car from leaving through C' (bits 19, 20, 22).
    pub const OTHER_EXIT: u32 = (1 << 19) | (1 << 20) | (1 << 22);
    /// `veh + 0xdc`: the geometry (not read: the arc formulas are
    /// re-implemented).
    pub const VEH_GEOM: u32 = 0xdc;
}

/// The arc length of `param` on a 10-entry cumulative table (`tbl(i)`,
/// `i` in `0..10`): `0x6c4f50` with `fromEnd = 0` as §36.18.2 states it,
/// in SSE single precision [formula V; rounding against the game's x87
/// at the last bit: I].
#[must_use]
pub fn arc_at(param: f32, tbl: &impl Fn(usize) -> f32) -> f32 {
    if param >= 1.0 {
        return tbl(9);
    }
    if param.is_nan() || param <= 0.0 {
        return 0.0;
    }
    let i = ((param * 10.0) as i32).clamp(0, 9) as usize;
    let f = (param - i as f32 * 0.1) * 10.0;
    let lo = if i == 0 { 0.0 } else { tbl(i - 1) };
    lo + f * (tbl(i) - lo)
}

/// WILL_LEAVE's displacement `ds` of a box car (SPEC_COUNT §A.2.1 step 4):
/// `v`, `target`, `brake`, `accel`, `decel` and `h` as `f32`, the car's
/// flags (bit 0: the snap).
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn leave_ds(
    mode: Mode,
    flags: u32,
    v: f32,
    tgt: f32,
    brake: f32,
    accel: f32,
    decel: f32,
    h: f32,
) -> f32 {
    let mut v1 = match mode {
        Mode::C => {
            if v > tgt {
                let b = v - brake;
                if tgt > b { tgt } else { b }
            } else if tgt > v {
                let a = v + accel * h;
                if a > tgt { tgt } else { a }
            } else {
                v
            }
        }
        Mode::Pre => {
            let lo = v - decel * h;
            if lo > 0.0 { lo } else { 0.0 }
        }
    };
    if flags & FACTS.bit_stop != 0 && (v1.is_nan() || v1 <= 0.5) {
        v1 = 0.0;
    }
    h * v1
}

/// The whole state, portable (the live one is [`live_state`]).
pub struct Delay<'a> {
    /// Switch.
    pub state: &'a DelayState,
    /// Cartraffic identity.
    pub ident: &'a FastIdent,
    /// Serial and game clock.
    pub clock: &'a HeadwayClock,
    /// `h` of the current sub-step in stamp units.
    pub h_stamp: &'a AtomicU32,
    /// The per-car table.
    pub recs: &'a Recs,
    /// The kind hint.
    pub hint: &'a Hint,
    /// The last car of the speed update.
    pub cur: &'a Current,
    /// Item 3: the exitClear call in progress.
    pub ec: &'a ExitCall,
    /// Cells.
    pub cells: &'a DelayCells,
    /// Totals.
    pub stats: &'a DelayStats,
    /// §36.43: the late admission's mode and cells (it shares the
    /// exitClear stubs and [`Self::will_leave`]).
    pub la: &'a crate::late_admission::Late,
    /// §36.47: the flow measurements' tables and cells.
    pub flow: &'a flow::Flow,
    /// §36.56: the micro step's `unblock` records (the `0x730051` stub's
    /// bodies open and close the walk's call for the arc stub).
    pub ub: &'a crate::micro_step::unblock::Walk,
}

/// [`ExitCall::dry`]: the delay count's dry call (every leaving box car
/// hidden, SPEC_COUNT §1.4).
pub const DRY_DELAY: u32 = 1;
/// [`ExitCall::dry`]: §36.43 `count`'s dry call (only the leaving cars of
/// other approaches on our exit lane to our exit link hidden).
pub const DRY_LATE: u32 = 2;

/// The fake lane for a hidden box car (never our exit lane).
#[must_use]
pub const fn fake_lane(exit_lane: u32) -> u32 {
    if exit_lane == (-2i32) as u32 {
        (-3i32) as u32
    } else {
        (-2i32) as u32
    }
}

impl Delay<'_> {
    /// Clears everything and arms with the records on.
    pub fn arm(&self) {
        self.arm_with(true);
    }

    /// Clears everything and arms; `records` = the delay records run (off:
    /// the sites serve only a feature that shares them).
    pub fn arm_with(&self, records: bool) {
        self.state.active.store(0, Ordering::Release);
        self.state.armed.store(0, Ordering::Release);
        self.clear_run();
        self.cells.reset();
        self.stats.reset();
        self.flow.stats.reset();
        self.state
            .records
            .store(u32::from(records), Ordering::Release);
        self.state.armed.store(1, Ordering::Release);
    }

    fn clear_run(&self) {
        self.recs.clear();
        self.clock.reset();
        self.h_stamp.store(0, Ordering::Relaxed);
        self.hint.clear();
        self.cur.agent.store(0, Ordering::Relaxed);
        self.ec.clear();
        self.flow.clear_run();
    }

    /// Every stub passes through from now on (any thread).
    pub fn disarm(&self) {
        self.state.armed.store(0, Ordering::Release);
        self.state.active.store(0, Ordering::Release);
        self.hint.clear();
    }

    /// Disarms and clears the table, the clock and the cells (the totals
    /// stay for the drain line).
    pub fn unbind(&self) {
        self.disarm();
        self.clear_run();
        self.cells.reset();
    }

    /// Before the cartraffic original: active when armed, `this` is the
    /// recorded cartraffic object on the main thread and the kill switch
    /// is clear. Returns `true` for a cartraffic frame.
    pub fn begin(&self, this: u32, tid: u32, tripped: bool) -> bool {
        if !self.state.armed() || !self.ident.is_car_frame(this, tid) {
            return false;
        }
        self.hint.clear();
        if !tripped {
            self.state.active.store(1, Ordering::Release);
        }
        true
    }

    /// After the original of a frame that began: inactive, cells folded.
    pub fn end(&self, began: bool) {
        self.state.active.store(0, Ordering::Release);
        if began {
            self.hint.clear();
            let c = self.cells.take();
            self.stats.fold(&c);
            self.flow.fold();
        }
    }

    /// After the post-tick handler read: records the cartraffic identity.
    pub fn observe(&self, this: u32, handler: u32, tid: u32) {
        if self.state.armed() {
            let _ = self.ident.observe(this, handler, tid);
        }
    }

    /// The serial now.
    #[must_use]
    pub fn now(&self) -> (u32, u32) {
        let (t, s) = self.clock.now();
        (s, t)
    }

    // -- bodies ---------------------------------------------------------

    /// The serial stub's body (`0x7360b7`, before the pre-pass): one car
    /// sub-step of `h = [veh+0x29c]` (`h_bits`); the sweep every
    /// [`SWEEP_EVERY`] sub-steps.
    pub fn substep(&self, h_bits: u32) {
        let h = f32::from_bits(h_bits);
        self.clock.substep(h);
        let st = quanta(h).map_or(0, |q| q >> 8);
        self.h_stamp.store(st, Ordering::Relaxed);
        self.cells.bump(C_SUBSTEPS);
        self.cells.add(C_SUBSTEP_T, st);
        self.hint.clear();
        let (now, _) = self.now();
        if now & (SWEEP_EVERY - 1) == 0 {
            self.sweep(now);
        }
    }

    /// Drops what is too old (releases without a first move).
    pub fn sweep(&self, now: u32) {
        for (i, o) in (0u32..).zip(&self.recs.open) {
            let b = o.load(Ordering::Relaxed);
            if b == 0 {
                continue;
            }
            let Some(r) = self.recs.rec(i) else { continue };
            let mut nb = b;
            if b & OPEN_REL != 0 && now.wrapping_sub(r.get(R_REL_SERIAL)) > STALE_AFTER {
                self.stale(r);
                nb &= !OPEN_REL;
            }
            if b & (OPEN_SL | OPEN_LD) != 0 && now.wrapping_sub(r.get(R_SEEN)) > STALE_AFTER {
                self.close(r, R_SL_LEN, C_SL, End::Lost);
                self.close(r, R_LD_LEN, C_LD, End::Lost);
                nb &= !(OPEN_SL | OPEN_LD);
            }
            if b & OPEN_STAND != 0 && now.wrapping_sub(r.get(R_SEEN)) > STALE_AFTER {
                // §36.47: a standing car gone without a take-over.
                self.flow_lost(r);
            }
            if b & OPEN_BOX != 0 && now.wrapping_sub(r.get(R_BOX)) > BOX_LOST_AFTER {
                self.cells.bump(C_BOX_LOST);
                r.set(R_BOX, 0);
                nb &= !OPEN_BOX;
            }
            if nb != b {
                o.store(nb, Ordering::Relaxed);
            }
        }
    }

    fn stale(&self, r: &Rec) {
        let rel = r.get(R_REL);
        if rel != 0 {
            let k = Kind::from_word((rel & 0xff).wrapping_sub(1)) as usize;
            self.cells.bump(C_STALE + k);
        }
        r.set(R_REL, 0);
    }

    /// The record of `transIdx` `ti` for `agent` (taken over when it held
    /// another agent; `None` beyond the table).
    pub fn rec_for(&self, ti: u32, agent: u32) -> Option<(&Rec, u32)> {
        let Some(r) = self.recs.rec(ti) else {
            self.cells.bump(C_INDEX_OVER);
            return None;
        };
        let a = r.get(R_AGENT);
        if a != agent {
            if a != 0 {
                self.cells.bump(C_IDENTITY);
                if self.recs.open(ti) & OPEN_REL != 0 {
                    self.stale(r);
                }
                self.close(r, R_SL_LEN, C_SL, End::Lost);
                self.close(r, R_LD_LEN, C_LD, End::Lost);
                if self.recs.open(ti) & OPEN_BOX != 0 {
                    self.cells.bump(C_BOX_LOST);
                }
                self.flow_taken_over(r);
            }
            r.clear();
            r.set(R_AGENT, agent);
            self.recs.set_open(ti, 0);
        }
        Some((r, ti))
    }

    /// A release site's record: the entry's `transIdx` through `rd` (raw
    /// in the live body).
    fn rec_of_entry(
        &self,
        rd: &impl Fn(u32) -> u32,
        entry: u32,
        agent: u32,
    ) -> Option<(&Rec, u32)> {
        if !plausible(entry) || !plausible(agent) {
            self.cells.bump(C_BAD_PTR);
            return None;
        }
        self.rec_for(rd(entry.wrapping_add(FACTS.trans_idx)), agent)
    }

    /// Records a release of `agent` (entry `entry`).
    pub fn release(
        &self,
        rd: &impl Fn(u32) -> u32,
        entry: u32,
        agent: u32,
        kind: Kind,
        path: Path,
    ) {
        let Some((r, ti)) = self.rec_of_entry(rd, entry, agent) else {
            return;
        };
        self.cells.bump(C_REL + kind as usize);
        self.cells.bump(C_REL_PATH + path as usize);
        if r.get(R_REL) != 0 {
            self.cells.bump(C_OVERWRITE);
        }
        let (now, t) = self.now();
        r.set(R_REL, (1 + kind as u32) | ((path as u32) << 8));
        r.set(R_REL_SERIAL, now);
        r.set(R_REL_T, t);
        self.recs.set_open(ti, self.recs.open(ti) | OPEN_REL);
        // §36.47 C: the release for the discharge timeline (never swept).
        r.set(flow::R_X_REL_T, t);
        r.set(flow::R_X_REL_K, 1 + kind as u32);
    }

    /// The pre body of a generic stub (before the original): `0` (the
    /// cookie the post body gets back).
    pub fn pre(&self, g: &impl Game, site: Site, r: &Regs) -> u32 {
        let ec = self.ec;
        match site {
            Site::Merge => ec.in_merge.swap(1, Ordering::Relaxed),
            Site::Enter0
            | Site::Enter1
            | Site::Enter2
            | Site::Enter3
            | Site::Enter4
            | Site::Enter5 => ec.zero.swap(0, Ordering::Relaxed),
            Site::ZeroExit => {
                ec.exit_depth.store(
                    ec.exit_depth.load(Ordering::Relaxed).wrapping_add(1),
                    Ordering::Relaxed,
                );
                0
            }
            Site::BoxExit => {
                if self.state.records() {
                    self.box_exit(g, r);
                }
                ec.exit_depth.store(
                    ec.exit_depth.load(Ordering::Relaxed).wrapping_add(1),
                    Ordering::Relaxed,
                );
                0
            }
            Site::ExitPre | Site::ExitTurn | Site::ExitAllway | Site::ExitStop => {
                if ec.open.load(Ordering::Relaxed) != 0 {
                    self.cells.bump(C_EC_NESTED);
                }
                let merge = ec.in_merge.load(Ordering::Relaxed) != 0;
                let (row, mode) = match site {
                    Site::ExitPre => (0, Mode::Pre),
                    Site::ExitTurn if merge => (2, Mode::C),
                    Site::ExitTurn => (1, Mode::Pre),
                    Site::ExitAllway => (3, Mode::C),
                    _ => (4, Mode::C),
                };
                ec.row.store(row, Ordering::Relaxed);
                ec.mode.store(mode as u32, Ordering::Relaxed);
                ec.block.store(0, Ordering::Relaxed);
                ec.adds.store(0, Ordering::Relaxed);
                ec.dry.store(0, Ordering::Relaxed);
                ec.la_hidden.store(0, Ordering::Relaxed);
                ec.open.store(1, Ordering::Relaxed);
                if site == Site::ExitPre {
                    // §36.56: the walk's call opens for the arc stub.
                    self.ub.walk_pre();
                }
                0
            }
            _ => 0,
        }
    }

    /// The post body of a generic stub (after the original): counts and
    /// returns the value the stub returns (always the original's).
    pub fn post(&self, g: &impl Game, site: Site, r: &Regs, cookie: u32) -> u32 {
        let rd = &|a| g.rd(a);
        let al = r.eax & 0xff;
        let hint = |kind: Kind, agent: u32| {
            self.cells.bump(C_HINT + kind as usize);
            let (now, _) = self.now();
            self.hint.kind.store(kind as u32, Ordering::Relaxed);
            self.hint.serial.store(now, Ordering::Relaxed);
            self.hint.agent.store(agent, Ordering::Relaxed);
        };
        let records = self.state.records();
        match site {
            Site::Merge => {
                self.ec.in_merge.store(cookie, Ordering::Relaxed);
                if records {
                    self.check_regs(r);
                    if al == 0 {
                        self.release(rd, r.args[0], r.args[1], Kind::Merge, Path::Free);
                    } else {
                        // §36.47 D: the gate refused at C's merge.
                        self.gate_refused(rd, r.args[0], r.args[1], flow::GS_MERGE, flow::GC_TURN);
                    }
                }
            }
            Site::ExitPre | Site::ExitTurn | Site::ExitAllway | Site::ExitStop => {
                if site == Site::ExitPre {
                    // §36.56: the walk's call closes BEFORE any dry call of
                    // the delay count or the late admission (their arc
                    // calls are not the walk's); a refusal behind a B* of
                    // this call is stored for R1.
                    self.ub.walk_post(r.args[1], r.eax, self.now().0);
                }
                self.exit_post(g, r);
            }
            Site::ExitLane => return self.lane_post(g, r),
            _ if !records => {}
            Site::Green if al == 0 => hint(Kind::Green, r.esi),
            Site::Yield if al == 0 => hint(Kind::Yield, r.esi),
            Site::Allway => {
                self.check_regs(r);
                if al != 0 {
                    hint(Kind::Allway, r.args[1]);
                }
            }
            Site::StopNoOpp if r.eax == u32::MAX => hint(Kind::StopNoOpp, r.esi),
            Site::StopEmpty if r.eax == u32::MAX => hint(Kind::StopEmpty, r.esi),
            Site::Cross => {
                let (now, _) = self.now();
                let h = &self.hint;
                let kind = if h.agent.load(Ordering::Relaxed) == r.esi
                    && r.esi != 0
                    && h.serial.load(Ordering::Relaxed) == now
                {
                    Kind::from_word(h.kind.load(Ordering::Relaxed))
                } else {
                    Kind::Unknown
                };
                h.clear();
                let path = if al != 0 { Path::Box } else { Path::Bit9 };
                self.release(rd, r.ebx, r.esi, kind, path);
                if kind == Kind::Green {
                    // §36.47 B: a green start (or a release on a running
                    // green) of the key in this call's arguments.
                    self.flow_green(rd, r.ebx, r.esi, &r.args, path);
                }
            }
            Site::Rtor => {
                let path = if al != 0 { Path::Box } else { Path::Bit9 };
                self.release(rd, r.ebx, r.esi, Kind::Rtor, path);
            }
            Site::Enter0
            | Site::Enter1
            | Site::Enter2
            | Site::Enter3
            | Site::Enter4
            | Site::Enter5 => {
                let z = self.ec.zero.swap(cookie, Ordering::Relaxed);
                self.box_entry(rd, site as usize - Site::Enter0 as usize, r, z != 0);
            }
            Site::ZeroExit => {
                self.leave_exit();
                self.ec.zero.store(1, Ordering::Relaxed);
            }
            Site::BoxExit => self.leave_exit(),
            _ => {}
        }
        r.eax
    }

    /// Item 3: an outer exitClear stub after the original: the counts of
    /// the call and, on a refusal, the dry call with the leaving box cars
    /// hidden (delay records); §36.43 the late admission's counts.
    fn exit_post(&self, g: &impl Game, r: &Regs) {
        let ec = self.ec;
        let c = self.cells;
        let row = (ec.row.load(Ordering::Relaxed) as usize).min(EXIT_ROWS - 1);
        if self.state.records() {
            let at = C_EC + row * EC_CELLS;
            c.bump(at);
            if r.eax & 0xff == 0 {
                c.bump(at + 1);
                let block = ec.block.load(Ordering::Relaxed) != 0;
                // §36.47 D: a refusal of the car (arguments e, A).
                let cause = if block { flow::GC_BLOCK } else { flow::GC_ROOM };
                self.gate_refused(&|a| g.rd(a), r.args[0], r.args[1], row as u32, cause);
                if block {
                    c.bump(at + 2);
                } else {
                    c.bump(at + 3);
                    if ec.adds.load(Ordering::Relaxed) != 0 {
                        c.bump(at + 4);
                    }
                }
                // The dry call: the same `this` and arguments, after the
                // first call returned (SPEC_COUNT §1.4).
                c.bump(C_EC_DRY);
                ec.dry.store(DRY_DELAY, Ordering::Relaxed);
                let args = [r.args[0], r.args[1], r.args[2], r.args[3]];
                let again = g.exit_clear(r.ecx, &args);
                ec.dry.store(0, Ordering::Relaxed);
                if again & 0xff != 0 {
                    c.bump(at + 5);
                    c.bump(at + if block { 6 } else { 7 });
                }
            }
        }
        if self.la.mode() != crate::late_admission::MODE_OFF {
            self.late_post(g, r, row);
        }
        ec.open.store(0, Ordering::Relaxed);
    }

    /// §36.43: the late admission's counts of one exitClear call (`row` =
    /// its caller): in `box` the admissions the box loop made; in `count`
    /// on a refusal with a box block a dry call that hides exactly the
    /// cars `box` would hide.
    fn late_post(&self, g: &impl Game, r: &Regs, row: usize) {
        use crate::late_admission::{
            C_DRY, MODE_BOX, R_ADMIT, R_BLOCK, R_CALLS, R_ONLY, R_REFUSED, R_STILL,
        };
        let (ec, la) = (self.ec, self.la);
        let refused = r.eax & 0xff == 0;
        let block = ec.block.load(Ordering::Relaxed) != 0;
        la.bump_row(row, R_CALLS);
        if la.mode() == MODE_BOX {
            let hidden = ec.la_hidden.load(Ordering::Relaxed) != 0;
            if refused || hidden {
                la.bump_row(row, R_REFUSED);
            }
            if block || hidden {
                la.bump_row(row, R_BLOCK);
            }
            if hidden {
                if refused {
                    la.bump_row(row, R_STILL);
                } else {
                    la.bump_row(row, R_ONLY);
                    la.bump_row(row, R_ADMIT);
                }
            }
            return;
        }
        if !refused {
            return;
        }
        la.bump_row(row, R_REFUSED);
        if !block {
            return;
        }
        la.bump_row(row, R_BLOCK);
        la.bump(C_DRY);
        ec.dry.store(DRY_LATE, Ordering::Relaxed);
        let args = [r.args[0], r.args[1], r.args[2], r.args[3]];
        let again = g.exit_clear(r.ecx, &args);
        ec.dry.store(0, Ordering::Relaxed);
        if again & 0xff != 0 {
            la.bump_row(row, R_ONLY);
        }
    }

    /// Item 3: the box loop's lane call `0x72bf2f` after the original:
    /// in the first call, the block / add test of SPEC_COUNT §1.3 (§36.43
    /// `box`: a leaving car of another approach on our exit lane to our
    /// exit link gets a fake lane); in the delay count's dry call, a fake
    /// lane for every box car that leaves in this sub-step; in §36.43
    /// `count`'s dry call, a fake lane for exactly the cars `box` hides.
    /// Returns the `eax` the stub returns.
    fn lane_post(&self, g: &impl Game, r: &Regs) -> u32 {
        use crate::late_admission::{C_EVAL, C_HIDDEN, C_OWN_LEAVING, MODE_BOX, MODE_OFF};
        let ec = self.ec;
        if ec.open.load(Ordering::Relaxed) == 0 {
            self.cells.bump(C_EC_OUTSIDE);
            return r.eax;
        }
        let (b, e_b, exit_link) = (r.ebp, r.ebx.wrapping_sub(0x10), r.edi);
        let [lane, from] = r.caller;
        if !plausible(b) || !plausible(e_b) {
            self.cells.bump(C_BAD_PTR);
            return r.eax;
        }
        let leg = |off: u32| (g.rd(b.wrapping_add(off)) as u16 as i16 as i32 >> 1) as u32;
        let matching = r.eax == lane;
        let to_exit = matching && leg(leave::NEXT_LEG) == exit_link;
        let mode = if ec.mode.load(Ordering::Relaxed) == Mode::C as u32 {
            Mode::C
        } else {
            Mode::Pre
        };
        let la = self.la.mode();
        match ec.dry.load(Ordering::Relaxed) {
            0 => {
                self.cells.bump(C_EC_SEEN);
                if matching {
                    self.cells.bump(C_EC_MATCHING);
                }
                if to_exit {
                    if leg(leave::LEG) != from {
                        if la == MODE_BOX {
                            self.la.bump(C_EVAL);
                            if self.will_leave(g, e_b, b, mode, r.esi) {
                                self.la.bump(C_HIDDEN);
                                ec.la_hidden.store(1, Ordering::Relaxed);
                                return fake_lane(lane);
                            }
                        }
                        ec.block.store(1, Ordering::Relaxed);
                    } else {
                        ec.adds.store(1, Ordering::Relaxed);
                        if la != MODE_OFF && self.will_leave(g, e_b, b, mode, r.esi) {
                            self.la.bump(C_OWN_LEAVING);
                        }
                    }
                }
                r.eax
            }
            DRY_LATE => {
                if to_exit && leg(leave::LEG) != from {
                    self.la.bump(C_EVAL);
                    if self.will_leave(g, e_b, b, mode, r.esi) {
                        self.la.bump(C_HIDDEN);
                        return fake_lane(lane);
                    }
                }
                r.eax
            }
            _ => {
                self.cells.bump(C_EC_EVAL);
                if !self.will_leave(g, e_b, b, mode, r.esi) {
                    return r.eax;
                }
                self.cells.bump(C_EC_HIDDEN);
                if to_exit {
                    self.cells.bump(C_EC_LEAVING);
                }
                fake_lane(lane)
            }
        }
    }

    /// WILL_LEAVE(e, B, mode) of SPEC_COUNT §A.2.1 on `veh`: the box car
    /// leaves the box in this sub-step's C'. The arc formulas of
    /// `0x6c4f50` / `0x6c5060` are re-implemented ([`arc_at`]): `s =
    /// arc(param) + ds`, leaves iff `s - tbl[9] > 0`.
    pub fn will_leave(&self, g: &impl Game, e: u32, b: u32, mode: Mode, veh: u32) -> bool {
        if !plausible(e) || !plausible(b) || !plausible(veh) {
            return false;
        }
        let rd = |a: u32| g.rd(a);
        let rf = |a: u32| f32::from_bits(rd(a));
        if (rd(e.wrapping_add(FACTS.trans_idx)) as i32) < 0 || rd(e) != rd(e.wrapping_add(4)) {
            return false;
        }
        let flags = rd(b.wrapping_add(FACTS.flags));
        if flags & BIT_BOX == 0 || flags & leave::OTHER_EXIT != 0 {
            return false;
        }
        let ds = leave_ds(
            mode,
            flags,
            rf(b.wrapping_add(FACTS.speed)),
            rf(b.wrapping_add(leave::TARGET)),
            rf(b.wrapping_add(leave::BRAKE)),
            rf(b.wrapping_add(leave::ACCEL)),
            rf(b.wrapping_add(leave::DECEL)),
            rf(veh.wrapping_add(FACTS.veh_h)),
        );
        let tbl = |i: usize| rf(b.wrapping_add(leave::CURVE + 4 * i as u32));
        let s = arc_at(rf(b.wrapping_add(leave::PARAM)), &tbl) + ds;
        s - tbl(9) > 0.0
    }

    fn leave_exit(&self) {
        let d = &self.ec.exit_depth;
        d.store(
            d.load(Ordering::Relaxed).saturating_sub(1),
            Ordering::Relaxed,
        );
    }

    /// Item 4: a box-entry stub after `0x731ec0` (entry site `k`, the
    /// arguments `(e, A, …)`; `zero` = a zero-time exit inside this call).
    fn box_entry(&self, rd: &impl Fn(u32) -> u32, k: usize, r: &Regs, zero: bool) {
        let c = self.cells;
        let (entry, agent) = (r.args[0], r.args[1]);
        if !plausible(agent) || !plausible(entry) {
            c.bump(C_BAD_PTR);
            return;
        }
        if zero {
            c.bump(C_BOX_ENTRY + k);
            c.bump(C_BOX_ZERO + k);
            if let Some(rec) = self.rec_quiet(rd, entry, agent) {
                let chained = self.ec.exit_depth.load(Ordering::Relaxed) != 0;
                self.flow_box_entry(rec, chained);
            }
            return;
        }
        if rd(agent.wrapping_add(FACTS.flags)) & BIT_BOX == 0 {
            c.bump(C_BOX_LOT);
            return;
        }
        c.bump(C_BOX_ENTRY + k);
        let chained = self.ec.exit_depth.load(Ordering::Relaxed) != 0;
        if chained {
            c.bump(C_BOX_CHAINED);
        }
        let Some((rec, ti)) = self.rec_for(rd(entry.wrapping_add(FACTS.trans_idx)), agent) else {
            return;
        };
        self.flow_box_entry(rec, chained);
        let open = self.recs.open(ti);
        if open & OPEN_BOX != 0 {
            c.bump(C_BOX_REENTRY);
        }
        let (now, t) = self.now();
        rec.set(R_BOX, now);
        rec.set(R_BOX_VIA, k as u32 | (u32::from(chained) << 8));
        rec.set(R_BOX_T, t);
        self.recs.set_open(ti, open | OPEN_BOX);
    }

    /// Item 4: the C' exit stub before `0x72e4e0` (the arguments `(e, A,
    /// …)`, `e` the box entry): the residence. Counted before the call, so
    /// a chained entry inside it (EnterLink `0x72ade8`) opens a new record.
    fn box_exit(&self, g: &impl Game, r: &Regs) {
        let c = self.cells;
        c.bump(C_BOX_EXITS);
        let (entry, agent) = (r.args[0], r.args[1]);
        if !plausible(agent) || !plausible(entry) {
            c.bump(C_BAD_PTR);
            return;
        }
        let ti = g.rd(entry.wrapping_add(FACTS.trans_idx));
        let Some(rec) = self.recs.rec(ti) else {
            c.bump(C_BOX_NO_REC);
            return;
        };
        if rec.get(R_AGENT) != agent || self.recs.open(ti) & OPEN_BOX == 0 {
            c.bump(C_BOX_NO_REC);
            return;
        }
        let (now, t) = self.now();
        let n = now.wrapping_sub(rec.get(R_BOX));
        let via = rec.get(R_BOX_VIA);
        let k = ((via & 0xff) as usize).min(ENTRY_SITES - 1);
        let chained = usize::from(via >> 8 != 0);
        c.bump(C_BOX_RES + chained * RES_BINS + (n as usize).clamp(1, RES_BINS) - 1);
        c.add(C_BOX_RES_N, n);
        c.add(C_BOX_RES_T, t.wrapping_sub(rec.get(R_BOX_T)));
        c.bump(C_BOX_EXIT_SITE + k);
        c.add(C_BOX_RES_N_SITE + k, n);
        rec.set(R_BOX, 0);
        self.recs.set_open(ti, self.recs.open(ti) & !OPEN_BOX);
    }

    /// `ebx` / `esi` against the entry / agent arguments (`0x733f1d`,
    /// `0x733cf5`).
    fn check_regs(&self, r: &Regs) {
        if r.ebx != r.args[0] || r.esi != r.args[1] {
            self.cells.bump(C_REG_NOT_ARG);
        }
    }

    /// The `0x733ada` body (after the original): `agent` = the argument,
    /// `esi`, `entry` = `ebx`; `t_bits` = `[A+0x184]` and `v0_bits` =
    /// `[A+0x15c]` before the call. Returns the new state byte. C's link,
    /// dir and `rec` unknown ([`Self::on_move_at`]).
    pub fn on_move(
        &self,
        rd: &impl Fn(u32) -> u32,
        agent: u32,
        esi: u32,
        entry: u32,
        t_bits: u32,
        v0_bits: u32,
    ) -> u8 {
        self.on_move_at(
            rd,
            agent,
            esi,
            entry,
            t_bits,
            v0_bits,
            &flow::MoveAt::UNKNOWN,
        )
    }

    /// [`Self::on_move`] with `at`: C's link and dir (from its frame) and
    /// the `rec` argument (§36.47).
    #[allow(clippy::too_many_arguments)]
    pub fn on_move_at(
        &self,
        rd: &impl Fn(u32) -> u32,
        agent: u32,
        esi: u32,
        entry: u32,
        t_bits: u32,
        v0_bits: u32,
        at: &flow::MoveAt,
    ) -> u8 {
        self.cells.bump(C_MOVE_BODY);
        if esi != agent {
            self.cells.bump(C_ESI_NOT_A);
        }
        if !plausible(entry) || !plausible(agent) {
            self.cells.bump(C_BAD_PTR);
            return 0;
        }
        let ti = rd(entry.wrapping_add(FACTS.trans_idx));
        let Some((r, ti)) = self.rec_for(ti, agent) else {
            return 0;
        };
        self.cur.ti.store(ti, Ordering::Relaxed);
        self.cur.agent.store(agent, Ordering::Relaxed);
        let flags = rd(agent.wrapping_add(FACTS.flags));
        // §36.42: a car the micro step helped leaves the move speed here;
        // its real result is the final speed R2 writes at `0x73452c`.
        let v1 = crate::micro_step::live_final(agent)
            .unwrap_or_else(|| rd(agent.wrapping_add(FACTS.speed)));
        let (now, t) = self.now();
        r.set(R_SEEN, now);
        let mut open = self.recs.open(ti);
        if moved(flags, v1) && r.get(R_REL) != 0 {
            let rel = r.get(R_REL);
            let k = Kind::from_word((rel & 0xff).wrapping_sub(1)) as usize;
            let p = Path::from_word(rel >> 8) as usize;
            let n = now.wrapping_sub(r.get(R_REL_SERIAL));
            if n > STALE_AFTER {
                self.cells.bump(C_STALE + k);
            } else {
                let b = lag_bin(n);
                let wait = t.wrapping_sub(r.get(R_REL_T));
                self.cells.bump(C_MOVED + k);
                self.cells.bump(C_MOVED_PATH + p);
                self.cells.bump(C_LAG_KIND + k * LAG_BINS + b);
                self.cells.bump(C_LAG_PATH + p * LAG_BINS + b);
                self.cells.add(C_WAIT_T + k, wait);
                self.cells.add(C_WAIT_T_PATH + p, wait);
                self.cells
                    .add(C_STOOD_T + k, stamps_of(f32::from_bits(t_bits)));
            }
            r.set(R_REL, 0);
            open &= !OPEN_REL;
        }
        // Item 2: the binding streaks of a moving car.
        let pos0 = positive(v0_bits);
        let va = snapped(flags, v1);
        let mv = positive(va);
        let in_box = flags & BIT_BOX != 0;
        let lost = f32::from_bits(v0_bits) - f32::from_bits(va);
        open &= !(OPEN_SL | OPEN_LD | OPEN_STAND);
        let sl = flags & BIT_LINE != 0 && pos0;
        if self.streak(r, R_SL_LEN, C_SL, sl, pos0, mv, in_box, lost) {
            open |= OPEN_SL;
        }
        let ld = flags & (BIT_LEADER | FACTS.bit_stop) == BIT_LEADER | FACTS.bit_stop && pos0;
        if self.streak(r, R_LD_LEN, C_LD, ld, pos0, mv, in_box, lost) {
            open |= OPEN_LD;
        }
        // Item 2: the stand, the first move after it and the start lag.
        if !mv {
            if r.get(R_STAND_SINCE) == 0 {
                r.set(R_STAND_SINCE, now);
                self.flow_stand_start(r);
            }
            let l = rd(agent.wrapping_add(FACTS.leader));
            if l != u32::MAX {
                r.set(R_LEADER, l.wrapping_add(1));
            }
            if let Some(seq) = self.hw_seq() {
                r.set(R_LAST_STAND_HW, seq);
            }
            open |= OPEN_STAND;
        } else {
            if r.get(R_STAND_SINCE) != 0 {
                // §36.47 C: the end of a stand the body saw (before the
                // start lag, which records this car's own first move).
                self.flow_first_move(r);
            }
            if positive(t_bits) {
                self.first_move(r, t_bits, now, t);
            }
            r.set(R_STAND_SINCE, 0);
            r.set(R_LEADER, 0);
        }
        self.flow_move(rd, agent, r, ti, flags, v1, mv, at);
        self.recs.set_open(ti, open);
        open
    }

    /// §36.41 item 5: whether `agent`, the car of the speed update that
    /// just ran (its crossing follows in the same C body), stood still at
    /// a car sub-step on the headway sequence in `[prev, now]` (wrapping);
    /// `None` when not armed or the car has no record here.
    #[must_use]
    pub fn stood_since(&self, agent: u32, prev: u32, now: u32) -> Option<bool> {
        if !self.state.armed() || agent == 0 || self.cur.agent.load(Ordering::Relaxed) != agent {
            return None;
        }
        let r = self.recs.rec(self.cur.ti.load(Ordering::Relaxed))?;
        if r.get(R_AGENT) != agent {
            return None;
        }
        let last = r.get(R_LAST_STAND_HW);
        Some(last != 0 && now.wrapping_sub(last) <= now.wrapping_sub(prev))
    }

    /// The headway sequence number now, while the §36.34 headway is bound
    /// (item 5's stood split; `None` otherwise).
    fn hw_seq(&self) -> Option<u32> {
        crate::crossing::headway::on().then(|| crate::crossing::headway::CLOCK.now().1)
    }

    /// One visit of a streak kind (`len_at` = its length word, `c` = its
    /// cells): `cond` = the binding bit with `v > 0` at the stub's entry.
    /// Returns `true` while the streak stays open.
    #[allow(clippy::too_many_arguments)]
    fn streak(
        &self,
        r: &Rec,
        len_at: usize,
        c: usize,
        cond: bool,
        pos0: bool,
        mv: bool,
        in_box: bool,
        lost: f32,
    ) -> bool {
        if cond {
            r.set(len_at, r.get(len_at).wrapping_add(1));
            if lost > 0.0 {
                let sum = f32::from_bits(r.get(len_at + 1)) + lost;
                r.set(len_at + 1, sum.to_bits());
            }
            let h = self.h_stamp.load(Ordering::Relaxed);
            r.set(len_at + 2, r.get(len_at + 2).wrapping_add(h));
            if !mv {
                self.close(r, len_at, c, End::Standstill);
                return false;
            }
            return true;
        }
        if r.get(len_at) != 0 {
            let end = if in_box {
                End::Crossed
            } else if pos0 {
                End::Cleared
            } else {
                End::Standstill
            };
            self.close(r, len_at, c, end);
        }
        false
    }

    /// Records and clears an open streak (nothing if none).
    fn close(&self, r: &Rec, len_at: usize, c: usize, end: End) {
        let n = r.get(len_at);
        if n == 0 {
            return;
        }
        let m = whole(r.get(len_at + 1));
        let at = c + end as usize * STREAK_CELLS;
        self.cells.bump(at);
        self.cells.bump(at + 1 + len_bin(n));
        self.cells.bump(at + 1 + LEN_BINS + lost_bin(m));
        self.cells.add(at + 1 + LEN_BINS + LOST_BINS, m);
        self.cells
            .add(at + 2 + LEN_BINS + LOST_BINS, r.get(len_at + 2));
        r.set(len_at, 0);
        r.set(len_at + 1, 0);
        r.set(len_at + 2, 0);
    }

    /// A first move after a stand: the start lag behind the leader the car
    /// stood behind.
    fn first_move(&self, r: &Rec, t_bits: u32, now: u32, t: u32) {
        let c = self.cells;
        c.bump(C_FIRST);
        c.add(C_FIRST_STOOD_T, stamps_of(f32::from_bits(t_bits)));
        let since = r.get(R_STAND_SINCE);
        let lead = r.get(R_LEADER);
        r.set(R_FIRST_MOVE, now);
        r.set(R_FIRST_MOVE_T, t);
        // §36.47 C: the start of the sub-step of this first move.
        r.set(
            flow::R_X_MOVE_T,
            t.wrapping_sub(self.h_stamp.load(Ordering::Relaxed)),
        );
        if since == 0 {
            c.bump(C_SLAG_UNSEEN);
            return;
        }
        if lead == 0 {
            c.bump(C_SLAG_NO_LEADER);
            return;
        }
        let Some(lr) = self.recs.rec(lead.wrapping_sub(1)) else {
            c.bump(C_SLAG_BEYOND);
            return;
        };
        let fm = lr.get(R_FIRST_MOVE);
        if fm == 0 || before(fm, since) {
            c.bump(C_SLAG_NOT_STARTED);
            return;
        }
        let n = now.wrapping_sub(fm);
        c.bump(C_SLAG + (n as usize).min(SLAG_BINS - 1));
        c.add(C_SLAG_T, t.wrapping_sub(lr.get(R_FIRST_MOVE_T)));
    }
}

// ---------------------------------------------------------------------------
// The live statics.

/// The live switch.
pub static STATE: DelayState = DelayState::new();
/// The live cartraffic identity.
pub static IDENT: FastIdent = FastIdent::new();
/// The live serial and game clock.
pub static CLOCK: HeadwayClock = HeadwayClock::new();
/// The live `h` stamp.
pub static H_STAMP: AtomicU32 = AtomicU32::new(0);
/// The live per-car table.
pub static RECS: Recs = Recs::new();
/// The live kind hint.
pub static HINT: Hint = Hint::new();
/// The live last car of the speed update.
pub static CUR: Current = Current::new();
/// The live exitClear call.
pub static EC: ExitCall = ExitCall::new();
/// The live cells.
pub static CELLS_LIVE: DelayCells = DelayCells::new();
/// The live totals.
pub static STATS: DelayStats = DelayStats::new();
/// `1` once installed this session; cleared at drain.
pub static INSTALLED: AtomicU32 = AtomicU32::new(0);

/// The live state.
#[must_use]
pub fn live_state() -> Delay<'static> {
    Delay {
        state: &STATE,
        ident: &IDENT,
        clock: &CLOCK,
        h_stamp: &H_STAMP,
        recs: &RECS,
        hint: &HINT,
        cur: &CUR,
        ec: &EC,
        cells: &CELLS_LIVE,
        stats: &STATS,
        la: &crate::late_admission::LATE,
        flow: &flow::FLOW,
        ub: &crate::micro_step::UB,
    }
}

/// `true` once installed.
#[must_use]
pub fn installed() -> bool {
    INSTALLED.load(Ordering::Acquire) != 0
}

// ---------------------------------------------------------------------------
// Lines.

/// A mean of `sum` stamps over `n` in game seconds (`n/a` when `n == 0`).
pub struct MeanS(pub u64, pub u64);

impl core::fmt::Display for MeanS {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        if self.1 == 0 {
            f.write_str("n/a")
        } else {
            write!(
                f,
                "{:.3} s",
                crate::crossing::headway::seconds(self.0) / self.1 as f64
            )
        }
    }
}

/// Game seconds of `sum` stamps.
pub struct SecS(pub u64);

impl core::fmt::Display for SecS {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{:.1}", crate::crossing::headway::seconds(self.0))
    }
}

/// The body of the `delay_count` lines (`hour (...)`, `(drain)`, `(kill
/// switch)`): the serial, the checks and the pass-throughs.
pub struct MainLine<'a>(pub &'a DelaySnapshot);

impl core::fmt::Display for MainLine<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let s = self.0;
        let g = |i| s.get(i);
        write!(
            f,
            "frames {}; car sub-steps {} (game s {}); releases {}, first moves {}, stale {}, overwritten {}; speed-update bodies {}; checks: index overflow {}, identity {}, esi != A {}, reg != arg {}, bad ptr {}; pass-throughs inactive/thread/other this {}/{}/{}",
            s.frames,
            g(C_SUBSTEPS),
            SecS(g(C_SUBSTEP_T)),
            (0..KINDS)
                .map(|k| g(C_REL + k))
                .fold(0u64, u64::saturating_add),
            (0..KINDS)
                .map(|k| g(C_MOVED + k))
                .fold(0u64, u64::saturating_add),
            (0..KINDS)
                .map(|k| g(C_STALE + k))
                .fold(0u64, u64::saturating_add),
            g(C_OVERWRITE),
            g(C_MOVE_BODY),
            g(C_INDEX_OVER),
            g(C_IDENTITY),
            g(C_ESI_NOT_A),
            g(C_REG_NOT_ARG),
            g(C_BAD_PTR),
            g(C_INACTIVE),
            g(C_THREAD),
            g(C_OTHER_THIS),
        )
    }
}

/// The kinds of the first `delay_count release` line (green, yield,
/// all-way, stop2 no-opp); the second (`release more`) has the rest.
pub const KINDS_LINE_1: usize = 4;

/// The body of the `delay_count release` lines: the kinds `kinds` (a
/// range of [`Kind`] words; two lines, each under the 2,048-byte limit).
pub struct ReleaseLine<'a>(pub &'a DelaySnapshot, pub core::ops::Range<usize>);

impl core::fmt::Display for ReleaseLine<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let s = self.0;
        let g = |i| s.get(i);
        f.write_str("per kind: condition seen / released / moved / stale, car sub-steps from the release to the first move [")?;
        hist_names(f)?;
        f.write_str("], mean wait (game s), mean stood before (game s)")?;
        for (k, name) in KIND_NAMES
            .iter()
            .enumerate()
            .filter(|(k, _)| self.1.contains(k))
        {
            write!(
                f,
                "; {name} {}/{}/{}/{} [",
                g(C_HINT + k),
                g(C_REL + k),
                g(C_MOVED + k),
                g(C_STALE + k)
            )?;
            hist_vals(f, s, C_LAG_KIND + k * LAG_BINS)?;
            write!(
                f,
                "] {} {}",
                MeanS(g(C_WAIT_T + k), g(C_MOVED + k)),
                MeanS(g(C_STOOD_T + k), g(C_MOVED + k))
            )?;
        }
        Ok(())
    }
}

fn hist_names(f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
    for (i, n) in LAG_NAMES.iter().enumerate() {
        let sep = if i == 0 { "" } else { " " };
        write!(f, "{sep}{n}")?;
    }
    Ok(())
}

fn hist_vals(f: &mut core::fmt::Formatter<'_>, s: &DelaySnapshot, at: usize) -> core::fmt::Result {
    for i in 0..LAG_BINS {
        let sep = if i == 0 { "" } else { " " };
        write!(f, "{sep}{}", s.get(at + i))?;
    }
    Ok(())
}

/// The body of the `delay_count release path` lines: per path.
pub struct PathLine<'a>(pub &'a DelaySnapshot);

impl core::fmt::Display for PathLine<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let s = self.0;
        let g = |i| s.get(i);
        f.write_str(
            "per path: released / moved, car sub-steps from the release to the first move [",
        )?;
        hist_names(f)?;
        f.write_str("], mean wait (game s)")?;
        for (p, name) in PATH_NAMES.iter().enumerate() {
            write!(
                f,
                "; {name} {}/{} [",
                g(C_REL_PATH + p),
                g(C_MOVED_PATH + p)
            )?;
            hist_vals(f, s, C_LAG_PATH + p * LAG_BINS)?;
            write!(f, "] {}", MeanS(g(C_WAIT_T_PATH + p), g(C_MOVED_PATH + p)))?;
        }
        Ok(())
    }
}

/// The body of the `delay_count stop-line streaks` / `leader streaks`
/// lines: one streak kind (`c` = [`C_SL`] or [`C_LD`]).
pub struct StreakLine<'a>(pub &'a DelaySnapshot, pub usize);

impl core::fmt::Display for StreakLine<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let (s, c) = (self.0, self.1);
        let leader = c == C_LD;
        let what = if leader {
            "leader binding (bits 0 and 2) with v > 0"
        } else {
            "stop-line binding (bit 4) with v > 0"
        };
        write!(f, "{what}; per end: streaks [length")?;
        for n in LEN_NAMES {
            write!(f, " {n}")?;
        }
        f.write_str("] [speed lost, m/dt")?;
        for n in LOST_NAMES {
            write!(f, " {n}")?;
        }
        f.write_str("] lost sum m/dt, mean game s")?;
        for (e, name) in END_NAMES.iter().enumerate() {
            let name = if leader && e == 0 { "went free" } else { name };
            let at = c + e * STREAK_CELLS;
            write!(f, "; {name} {} [", s.get(at))?;
            for i in 0..LEN_BINS {
                let sep = if i == 0 { "" } else { " " };
                write!(f, "{sep}{}", s.get(at + 1 + i))?;
            }
            f.write_str("] [")?;
            for i in 0..LOST_BINS {
                let sep = if i == 0 { "" } else { " " };
                write!(f, "{sep}{}", s.get(at + 1 + LEN_BINS + i))?;
            }
            write!(
                f,
                "] {} {}",
                s.get(at + 1 + LEN_BINS + LOST_BINS),
                MeanS(s.get(at + 2 + LEN_BINS + LOST_BINS), s.get(at))
            )?;
        }
        Ok(())
    }
}

/// The body of the `delay_count start lag` lines.
pub struct LagLine<'a>(pub &'a DelaySnapshot);

impl core::fmt::Display for LagLine<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let s = self.0;
        let g = |i| s.get(i);
        let known = (0..SLAG_BINS)
            .map(|i| g(C_SLAG + i))
            .fold(0u64, u64::saturating_add);
        write!(
            f,
            "first moves after a stand {} (mean stood {}); car sub-steps after the first move of the leader it stood behind:",
            g(C_FIRST),
            MeanS(g(C_FIRST_STOOD_T), g(C_FIRST))
        )?;
        for (i, n) in SLAG_NAMES.iter().enumerate() {
            let sep = if i == 0 { " " } else { ", " };
            write!(f, "{sep}{n} {}", g(C_SLAG + i))?;
        }
        write!(
            f,
            " (mean {}); unknown: no leader {}, leader beyond the table {}, leader did not start during the stand {}, stand not seen {}",
            MeanS(g(C_SLAG_T), known),
            g(C_SLAG_NO_LEADER),
            g(C_SLAG_BEYOND),
            g(C_SLAG_NOT_STARTED),
            g(C_SLAG_UNSEEN),
        )
    }
}

/// The body of the `delay_count exitclear` lines.
pub struct ExitLine<'a>(pub &'a DelaySnapshot);

impl core::fmt::Display for ExitLine<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let s = self.0;
        let g = |i| s.get(i);
        f.write_str("per call site: calls / refused [box block, room (with same-approach box adds)] / refused only by box cars leaving this sub-step [first box block, first room]")?;
        for (row, name) in EXIT_ROW_NAMES.iter().enumerate() {
            let at = C_EC + row * EC_CELLS;
            write!(
                f,
                "; {name} {}/{} [{}, {} ({})] / {} [{}, {}]",
                g(at),
                g(at + 1),
                g(at + 2),
                g(at + 3),
                g(at + 4),
                g(at + 5),
                g(at + 6),
                g(at + 7)
            )?;
        }
        write!(
            f,
            "; box loop: box cars seen {}, on our exit lane {}; dry calls {}: WILL_LEAVE evaluated {}, hidden {} (on our exit lane to our exit link {}); room shortfall: not counted (the compare 0x72c377..0x72c382 has no call site; it needs a mid-function patch); checks: box loop outside a call {}, nested {}",
            g(C_EC_SEEN),
            g(C_EC_MATCHING),
            g(C_EC_DRY),
            g(C_EC_EVAL),
            g(C_EC_HIDDEN),
            g(C_EC_LEAVING),
            g(C_EC_OUTSIDE),
            g(C_EC_NESTED),
        )
    }
}

/// The body of the `delay_count box` lines.
pub struct BoxLine<'a>(pub &'a DelaySnapshot);

impl core::fmt::Display for BoxLine<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let s = self.0;
        let g = |i| s.get(i);
        f.write_str("entries per site (of them zero-time exits) / C' exits with a record, mean residence in sub-steps:")?;
        for (k, name) in ENTRY_NAMES.iter().enumerate() {
            let sep = if k == 0 { " " } else { ", " };
            let n = g(C_BOX_EXIT_SITE + k);
            write!(
                f,
                "{sep}{name} {} ({}) / {n}, ",
                g(C_BOX_ENTRY + k),
                g(C_BOX_ZERO + k)
            )?;
            if n == 0 {
                f.write_str("n/a")?;
            } else {
                write!(f, "{:.2}", g(C_BOX_RES_N_SITE + k) as f64 / n as f64)?;
            }
        }
        write!(
            f,
            "; no box entered (lot path) {}; chained (inside a box exit) {}; re-entry without exit {}; C' exits {}: residence (sub-steps",
            g(C_BOX_LOT),
            g(C_BOX_CHAINED),
            g(C_BOX_REENTRY),
            g(C_BOX_EXITS),
        )?;
        for n in RES_NAMES {
            write!(f, " {n}")?;
        }
        f.write_str(") entered in C [")?;
        for i in 0..RES_BINS {
            let sep = if i == 0 { "" } else { " " };
            write!(f, "{sep}{}", g(C_BOX_RES + i))?;
        }
        f.write_str("], chained [")?;
        for i in 0..RES_BINS {
            let sep = if i == 0 { "" } else { " " };
            write!(f, "{sep}{}", g(C_BOX_RES + RES_BINS + i))?;
        }
        let with = (0..ENTRY_SITES)
            .map(|k| g(C_BOX_EXIT_SITE + k))
            .fold(0u64, u64::saturating_add);
        write!(
            f,
            "], sum {} sub-steps, mean {}; without a record {}; lost (no C' exit within {BOX_LOST_AFTER} sub-steps: arrivals, lot exits, the cull) {}",
            g(C_BOX_RES_N),
            MeanS(g(C_BOX_RES_T), with),
            g(C_BOX_NO_REC),
            g(C_BOX_LOST),
        )
    }
}

/// The install lines (no allocation): `.0 == 0` items 1 and 2, `1` items
/// 3 and 4.
pub struct InstallLine(pub u32);

impl core::fmt::Display for InstallLine {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        if self.0 == 0 {
            write!(
                f,
                "count only (every original runs, its result is returned untouched; pure vanilla); sub-step serial and game clock at the pre-pass call #6 0x7360b7 (h = [veh+0x29c], 1 dt = 120 game s); releases (SPEC_COUNT 4): kind hints at 0x7343dd green, 0x73411b yield (al == 0), 0x733f1d all-way (al != 0), 0x733fb8 / 0x73401b two-way stop (eax == -1), consumed at the crossing test 0x733f53 (al != 0: box, else bit 9; edx kept); 0x734362 right turn on red (edx kept), 0x733cf5 merge (al == 0, free); first move at the speed update 0x733ada (moved = v' > 0 after the 0.5 snap with bit 0), sub-steps {{1, 2, 3, 4, 5-8, 9+}} and game s from the release, [A+0x184] stood before; stale after {STALE_AFTER} sub-steps (sweep every {SWEEP_EVERY}); per-car streaks at 0x733ada while bit 4 (stop line) or bits 0+2 (leader) are set with v > 0 at entry: length {{1, 2, 3, 4+}}, speed lost v - v' summed {{<10, 10-50, 50-150, 150-300, >=300}} m/dt, ended by the bit cleared while moving, standstill, in a box at the next visit (crossed) or lost; start lag of a first move after a stand ([A+0x184] > 0) behind the first move of the leader [A+0x1c0] it last stood behind {{0, 1, 2, 3, 4+, unknown}}"
            )
        } else {
            write!(
                f,
                "exitClear 0x72bd10 at 0x730051, 0x72f9e1, 0x733f0a, 0x733f9b: calls and refusals, box block / room from the box loop 0x72bf2f, and on a refusal a dry re-call (same ecx and arguments, after the first returned) in which 0x72bf2f returns a fake lane for every box car with WILL_LEAVE (arc formulas of 0x6c4f50 / 0x6c5060 in SSE; mode PRE for 0x730051 and 0x72f9e1 outside C's merge call, C otherwise); box entries at the six 0x731ec0 calls (bit 10 after the call, or a zero-time exit 0x732394 inside it), the C' exit 0x734979, residence {{1, 2, 3, 4+}} sub-steps by entered in C / chained (inside a box exit) and per entry site, records dropped after {BOX_LOST_AFTER} sub-steps; per-car records by transIdx < {MAX_IDX} (entry = ebx at 0x733ada / 0x733f53 / 0x734362, checked against the arguments at 0x733f1d / 0x733cf5)"
            )
        }
    }
}

/// §36.47: cars per green, the gate episodes, the discharge timeline and
/// the time by state.
pub mod flow;

/// The live stubs and bodies (x86 Windows only).
#[cfg(all(target_os = "windows", target_arch = "x86"))]
pub mod live;

#[cfg(test)]
mod tests;
