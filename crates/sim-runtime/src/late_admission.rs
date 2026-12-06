//! §36.43 late admission of a junction-box occupant
//! (`SC13_LATE_ADMISSION=off|count|box`).
//!
//! **Spec.** `docs/re/SPEC_LATE_ADMISSION.md` §3 (K1, the box occupant),
//! with the correction of §3.2: in exitClear's box loop (`0x72bf2f`, the
//! lane call `0x720a60` of each box car), a box car of ANOTHER approach on
//! our exit lane and bound for our exit link refuses at once; under `box`
//! such a car that will have left the box in this sub-step
//! (`WILL_LEAVE`, SPEC_COUNT §A.2.1, mode PRE before A' and C in pass C)
//! gets a fake lane, so it does not block. A box car of OUR approach keeps
//! its real lane: it keeps adding its length to `needed`.
//!
//! The site is the §36.41 delay instrument's (`Site::ExitLane`) with its
//! four outer exitClear stubs (`0x730051`, `0x72f9e1`, `0x733f0a`,
//! `0x733f9b`), which give the caller and the mode, and the merge stub
//! `0x733cf5` (mode C for `0x72f9e1` inside C's merge call): ONE stub per
//! site, ONE predicate ([`crate::delay_count::Delay::will_leave`]). The
//! logic is in `delay_count` (`lane_post`, `exit_post`); this module holds
//! the setting, the counters and the lines.
//!
//! `count`: the test is evaluated and counted, nothing changes (on a
//! refusal with a blocker a dry re-call of exitClear hides exactly the
//! cars `box` would hide). The exit-room, intent and merge cases of the
//! spec (K2–K4) are not built.

use core::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use crate::car_step::add64;
use crate::delay_count::{EXIT_ROW_NAMES, EXIT_ROWS};

/// Environment variable: `off` (or unset), `count`, `box`.
pub const LATE_ADMISSION_ENV: &str = "SC13_LATE_ADMISSION";

/// The setting.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LateMode {
    /// Nothing installed.
    #[default]
    Off,
    /// Evaluated and counted; nothing changes.
    Count,
    /// A leaving box car of another approach does not block.
    Box,
}

impl LateMode {
    /// The setting's name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Count => "count",
            Self::Box => "box",
        }
    }

    /// The live mode word.
    #[must_use]
    pub const fn word(self) -> u32 {
        match self {
            Self::Off => MODE_OFF,
            Self::Count => MODE_COUNT,
            Self::Box => MODE_BOX,
        }
    }
}

/// The session setting.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LateConfig {
    /// The mode.
    pub mode: LateMode,
}

/// An invalid [`LATE_ADMISSION_ENV`] value.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LateEnvError {
    /// The raw value.
    pub value: String,
}

impl core::fmt::Display for LateEnvError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "{LATE_ADMISSION_ENV}={:?}: expected off, count or box",
            self.value
        )
    }
}

impl LateConfig {
    /// Off.
    pub const OFF: Self = Self {
        mode: LateMode::Off,
    };

    /// `true` unless off.
    #[must_use]
    pub const fn requested(&self) -> bool {
        !matches!(self.mode, LateMode::Off)
    }

    /// `true` for `box`.
    #[must_use]
    pub const fn changes_game(&self) -> bool {
        matches!(self.mode, LateMode::Box)
    }

    /// Reads [`LATE_ADMISSION_ENV`] (valid on any preset, with every other
    /// setting).
    ///
    /// # Errors
    /// A value other than `off`, `count`, `box`.
    pub fn from_env(get: impl Fn(&str) -> Option<String>) -> Result<Self, LateEnvError> {
        let Some(v) = get(LATE_ADMISSION_ENV) else {
            return Ok(Self::OFF);
        };
        let s = v.trim();
        let mode = if s.eq_ignore_ascii_case("off") {
            LateMode::Off
        } else if s.eq_ignore_ascii_case("count") {
            LateMode::Count
        } else if s.eq_ignore_ascii_case("box") {
            LateMode::Box
        } else {
            return Err(LateEnvError { value: v });
        };
        Ok(Self { mode })
    }
}

/// Mode word: off.
pub const MODE_OFF: u32 = 0;
/// Mode word: count.
pub const MODE_COUNT: u32 = 1;
/// Mode word: box.
pub const MODE_BOX: u32 = 2;

/// Per caller row: exitClear calls.
pub const R_CALLS: usize = 0;
/// Per caller row: refusals as vanilla would give them (real refusals,
/// plus in `box` the admissions).
pub const R_REFUSED: usize = 1;
/// Per caller row: of them with a box block (a car of another approach on
/// our exit lane to our exit link).
pub const R_BLOCK: usize = 2;
/// Per caller row: refusals caused only by leaving box cars of other
/// approaches (`count`: the dry call is clear; `box`: admitted).
pub const R_ONLY: usize = 3;
/// Per caller row: admissions granted (`box`).
pub const R_ADMIT: usize = 4;
/// Per caller row: still refused although a leaving car was hidden
/// (`box`: another blocker or the room).
pub const R_STILL: usize = 5;
/// Cells per caller row.
pub const ROW_CELLS: usize = 6;
/// Box loop: other-approach blockers whose WILL_LEAVE was evaluated.
pub const C_EVAL: usize = EXIT_ROWS * ROW_CELLS;
/// Box loop: of them leaving and hidden (`box` in the real call, `count`
/// in the dry call).
pub const C_HIDDEN: usize = C_EVAL + 1;
/// Box loop: cars of OUR approach on our exit lane to our exit link that
/// leave in this sub-step, kept (they add their length): the correction
/// of SPEC_LATE_ADMISSION §3.2.
pub const C_OWN_LEAVING: usize = C_HIDDEN + 1;
/// `count`: dry calls made.
pub const C_DRY: usize = C_OWN_LEAVING + 1;
/// Cells.
pub const CELLS: usize = C_DRY + 1;

/// Per-frame cells and the live mode.
#[derive(Debug)]
pub struct Late {
    /// [`MODE_OFF`] / [`MODE_COUNT`] / [`MODE_BOX`].
    pub mode: AtomicU32,
    /// The values.
    pub cells: [AtomicU32; CELLS],
}

impl Default for Late {
    fn default() -> Self {
        Self::new()
    }
}

impl Late {
    /// Off, zeroed.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            mode: AtomicU32::new(0),
            cells: [const { AtomicU32::new(0) }; CELLS],
        }
    }

    /// The mode word.
    #[must_use]
    pub fn mode(&self) -> u32 {
        self.mode.load(Ordering::Acquire)
    }

    /// Adds 1 (saturating).
    pub fn bump(&self, i: usize) {
        if let Some(c) = self.cells.get(i) {
            c.store(
                c.load(Ordering::Relaxed).saturating_add(1),
                Ordering::Relaxed,
            );
        }
    }

    /// Adds 1 to cell `cell` of caller row `row`.
    pub fn bump_row(&self, row: usize, cell: usize) {
        self.bump(row.min(EXIT_ROWS - 1) * ROW_CELLS + cell);
    }

    /// One cell.
    #[must_use]
    pub fn get(&self, i: usize) -> u32 {
        self.cells.get(i).map_or(0, |c| c.load(Ordering::Relaxed))
    }

    /// Reads and resets every cell.
    #[must_use]
    pub fn take(&self) -> [u32; CELLS] {
        let mut out = [0u32; CELLS];
        for (d, c) in out.iter_mut().zip(&self.cells) {
            *d = c.swap(0, Ordering::AcqRel);
        }
        out
    }
}

/// A copy of the totals.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LateSnapshot {
    /// The cells, summed.
    pub cells: [u64; CELLS],
    /// Frames folded.
    pub frames: u64,
}

impl Default for LateSnapshot {
    fn default() -> Self {
        Self {
            cells: [0; CELLS],
            frames: 0,
        }
    }
}

impl LateSnapshot {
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
pub struct LateStats {
    cells: [AtomicU64; CELLS],
    frames: AtomicU64,
}

impl Default for LateStats {
    fn default() -> Self {
        Self::new()
    }
}

impl LateStats {
    /// Zeroed.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            cells: [const { AtomicU64::new(0) }; CELLS],
            frames: AtomicU64::new(0),
        }
    }

    /// Folds one frame's cells.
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
    pub fn snapshot(&self) -> LateSnapshot {
        let mut s = LateSnapshot::default();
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

/// The live mode and cells (read by the delay instrument's bodies).
pub static LATE: Late = Late::new();
/// The live totals.
pub static STATS: LateStats = LateStats::new();
/// The installed mode word (`0`: not installed).
pub static INSTALLED: AtomicU32 = AtomicU32::new(0);

/// The installed mode, if any.
#[must_use]
pub fn installed() -> Option<LateMode> {
    match INSTALLED.load(Ordering::Acquire) {
        MODE_COUNT => Some(LateMode::Count),
        MODE_BOX => Some(LateMode::Box),
        _ => None,
    }
}

/// The box loop answers as the game from now on (any thread).
pub fn disarm() {
    LATE.mode.store(MODE_OFF, Ordering::Release);
}

/// After a frame: the live cells folded.
pub fn fold_live() {
    if INSTALLED.load(Ordering::Relaxed) != 0 {
        let c = LATE.take();
        STATS.fold(&c);
    }
}

/// The body of the `late_admission` lines.
pub struct LateLine<'a>(pub &'a LateSnapshot);

impl core::fmt::Display for LateLine<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let s = self.0;
        let g = |i| s.get(i);
        write!(
            f,
            "frames {}; per exitClear caller: calls / refused as vanilla [with a box block] / refused only by leaving box cars of other approaches / admitted (still refused with a hidden car)",
            s.frames
        )?;
        for (row, name) in EXIT_ROW_NAMES.iter().enumerate() {
            let at = row * ROW_CELLS;
            write!(
                f,
                "; {name} {}/{} [{}] / {} / {} ({})",
                g(at + R_CALLS),
                g(at + R_REFUSED),
                g(at + R_BLOCK),
                g(at + R_ONLY),
                g(at + R_ADMIT),
                g(at + R_STILL),
            )?;
        }
        write!(
            f,
            "; box loop 0x72bf2f: other-approach blockers evaluated {}, leaving and hidden {}; own-approach cars leaving, kept (they add their length) {}; dry calls {}",
            g(C_EVAL),
            g(C_HIDDEN),
            g(C_OWN_LEAVING),
            g(C_DRY),
        )
    }
}

/// The install line.
pub struct InstallLine(pub LateMode);

impl core::fmt::Display for InstallLine {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let what = match self.0 {
            LateMode::Box => {
                "a box car of another approach on our exit lane to our exit link that leaves in this sub-step gets a fake lane (it does not block)"
            }
            _ => {
                "count only: on a refusal with a box block a dry re-call hides exactly those cars; pure vanilla"
            }
        };
        write!(
            f,
            "{} ({what}); at the delay instrument's box-loop stub 0x72bf2f, inside the exitClear calls 0x730051, 0x72f9e1 (also through 0x72f9c0), 0x733f0a, 0x733f9b; WILL_LEAVE of SPEC_COUNT A.2.1 (mode PRE in the pre-pass and A, C in pass C); a box car of our own approach keeps its lane (SPEC_LATE_ADMISSION 3.2); exit room, intents and merge not built",
            self.0.name()
        )
    }
}

#[cfg(test)]
mod tests;
