//! §36.52 rule `redline` of [`super::MICRO_RULES_ENV`]: the micro step
//! helps a car bound to its stop line only when the line is a red light.
//!
//! **Why** (`docs/validation_speed.md`, GN, GM and GF). A line is blocked
//! for a car by (a) exitClear refusing (short exit room or a box car), (b)
//! the light (the stop query `0x6c74a0`), (c) for control types 4 / 5 the
//! turn / merge test `0x72f9c0`. The helper holds the block the walk left
//! at the start of the step for all its small steps and brakes the car
//! exactly for it. For (b) that is right (the controller `0x6c65b0` runs
//! once per frame, so the light does not change inside a sub-step); for
//! (a) it is wrong more often than right (half the exitClear episodes of
//! the fine step last under 5 s). So the helper keeps (b) and leaves the
//! others to the game's own coarse step, as the diagnostic `noline` does
//! for every line-bound car.
//!
//! **The mark.** The pre-pass walk `0x72fbc0` calls the stop query at
//! `0x730176` (the site `head_release` owns; agent in `ebp`, the leg
//! counter `[esp+0x28]` at the stub's entry, leg = that − 1, §36.37). When
//! it answers "stop" (`al != 0`) at leg 0, the site-1 stub's body
//! ([`on_stop`]) stores `{agent, serial}` in [`RedMarks`], the serial
//! being the sub-step serial of `0x7360b7` (the delay instrument's stub,
//! which runs before the pre-pass of the same sub-step). R1 (`0x733ada`,
//! pass C of the same sub-step) reads the mark for a line-bound car
//! ([`RedMarks::red`]): a mark of this serial = red now; a mark of an
//! older serial never counts. No game write: the stub returns the
//! original's `al` untouched.
//!
//! **The table.** Keyed by the agent pointer (the stop query's stub does
//! not have the entry or the `transIdx`): [`SETS`] sets of [`WAYS`] slots
//! `{agent, serial}` (one 32-byte line per set), the set by a Fibonacci
//! hash of the pointer. A mark takes the agent's own slot, else the first
//! slot that holds no mark of this sub-step; with every slot of the set
//! taken by this sub-step's marks of other agents the mark is not stored
//! (counted; the car is then left to the game). 128 KiB of `.bss`.
//!
//! Everything here is portable and allocation-free.

use core::sync::atomic::{AtomicU32, Ordering};

use super::{
    C_RL_FULL, C_RL_HELPED, C_RL_LEAD_NOT, C_RL_LEAD_RED, C_RL_LEAD_WIN_NOT, C_RL_LEAD_WIN_RED,
    C_RL_LEFT, C_RL_LEFT_OLD, C_RL_MARKED, C_RL_OTHER_LEG, MicroCells, MicroSnapshot,
};

/// `log2` of the number of sets.
pub const SET_BITS: u32 = 12;
/// Sets.
pub const SETS: usize = 1 << SET_BITS;
/// Slots per set.
pub const WAYS: usize = 4;
/// Slots.
pub const SLOTS: usize = SETS * WAYS;
/// Slot word: the agent (`0` = never written).
pub const S_AGENT: usize = 0;
/// Slot word: the sub-step serial of the mark (never 0 once written).
pub const S_SERIAL: usize = 1;

/// The set of an agent pointer (Fibonacci hash: agents are heap objects a
/// few hundred bytes apart, so the low bits alone would crowd the sets).
#[inline]
#[must_use]
pub const fn set_of(agent: u32) -> usize {
    (agent.wrapping_mul(0x9E37_79B1) >> (32 - SET_BITS)) as usize
}

/// What the table says about a car at R1.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Red {
    /// Marked red in this sub-step.
    Now,
    /// Its slot holds a mark of an older sub-step (red last time, not now).
    Older,
    /// No slot of its own.
    None,
}

/// One slot: [`S_AGENT`], [`S_SERIAL`].
pub type Slot = [AtomicU32; 2];

/// One set of [`WAYS`] slots, on one 32-byte line.
#[repr(C, align(32))]
#[derive(Debug)]
pub struct Set(pub [Slot; WAYS]);

/// The red marks by agent.
#[derive(Debug)]
pub struct RedMarks {
    /// The sets.
    pub sets: [Set; SETS],
}

const _: () = assert!(SLOTS == SETS * WAYS && core::mem::size_of::<RedMarks>() == SLOTS * 8);

impl Default for RedMarks {
    fn default() -> Self {
        Self::new()
    }
}

impl RedMarks {
    /// Empty.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            sets: [const { Set([const { [const { AtomicU32::new(0) }; 2] }; WAYS]) }; SETS],
        }
    }

    /// Forgets every mark.
    pub fn clear(&self) {
        for w in self.sets.iter().flat_map(|s| s.0.iter().flatten()) {
            w.store(0, Ordering::Relaxed);
        }
    }

    /// The set of `agent` (no panic path: [`set_of`] is below [`SETS`]).
    #[must_use]
    pub fn set(&self, agent: u32) -> &[Slot] {
        self.sets.get(set_of(agent)).map_or(&[], |s| &s.0[..])
    }

    /// Marks `agent` red in the sub-step `serial` (`agent`, `serial` not
    /// 0). `false`: not stored (every slot of its set holds another agent's
    /// mark of this sub-step).
    pub fn mark(&self, agent: u32, serial: u32) -> bool {
        let mut free = None;
        for s in self.set(agent) {
            let a = s[S_AGENT].load(Ordering::Relaxed);
            if a == agent {
                s[S_SERIAL].store(serial, Ordering::Relaxed);
                return true;
            }
            if free.is_none() && (a == 0 || s[S_SERIAL].load(Ordering::Relaxed) != serial) {
                free = Some(s);
            }
        }
        let Some(s) = free else {
            return false;
        };
        s[S_SERIAL].store(serial, Ordering::Relaxed);
        s[S_AGENT].store(agent, Ordering::Relaxed);
        true
    }

    /// The mark of `agent` for R1 in the sub-step `serial`.
    #[must_use]
    pub fn red(&self, agent: u32, serial: u32) -> Red {
        if agent == 0 {
            return Red::None;
        }
        for s in self.set(agent) {
            if s[S_AGENT].load(Ordering::Relaxed) == agent {
                let m = s[S_SERIAL].load(Ordering::Relaxed);
                return if m == serial { Red::Now } else { Red::Older };
            }
        }
        Red::None
    }
}

/// The site-1 stub's body for a stop answer (`al != 0`) of the stop query
/// `0x730176`: `agent` = `ebp`, `counter` = the walk's leg counter
/// `[esp+0x28]` at the stub's entry (leg = `counter − 1`), `serial` = the
/// sub-step serial. Leg 0: the mark (or "not stored"); any other leg:
/// counted, not marked. No allocation, lock, panic path or float
/// arithmetic.
pub fn on_stop(marks: &RedMarks, cells: &MicroCells, agent: u32, counter: u32, serial: u32) {
    if counter.wrapping_sub(1) != 0 {
        cells.bump(C_RL_OTHER_LEG);
        return;
    }
    let ok = crate::delay_count::plausible(agent) && serial != 0 && marks.mark(agent, serial);
    cells.bump(if ok { C_RL_MARKED } else { C_RL_FULL });
}

/// The `micro_step redline` line body: `s` the micro-step counters, `q` /
/// `go` the stop queries the site-1 stub saw and their go answers (the
/// `head_release` cells of the same stub, over the same span).
pub struct RedlineLine<'a> {
    /// The micro-step counters.
    pub s: &'a MicroSnapshot,
    /// Stop queries seen at `0x730176` (in scope).
    pub q: u64,
    /// Of them, go answers.
    pub go: u64,
}

impl core::fmt::Display for RedlineLine<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let g = |i| self.s.get(i);
        let left = g(C_RL_LEFT).saturating_add(g(C_RL_LEFT_OLD));
        write!(
            f,
            "stop queries at 0x730176 {} (stop {}); stop at leg 0: marked red {}, not stored {}; stop at another leg (not marked) {}; line-bound at 0x733ada: helped (red in this sub-step) {}, left to the game (not red) {left} (red in an older sub-step {}, no mark {}); leader-bound helped with a blocked line in view: red {} (the line won a small step {}), not red {} (the line won a small step {})",
            self.q,
            self.q.saturating_sub(self.go),
            g(C_RL_MARKED),
            g(C_RL_FULL),
            g(C_RL_OTHER_LEG),
            g(C_RL_HELPED),
            g(C_RL_LEFT_OLD),
            g(C_RL_LEFT),
            g(C_RL_LEAD_RED),
            g(C_RL_LEAD_WIN_RED),
            g(C_RL_LEAD_NOT),
            g(C_RL_LEAD_WIN_NOT),
        )
    }
}

/// `1` while the site-1 stub marks (installed through `head_release`, with
/// or without `SC13_HEAD_RELEASE`); the micro step refuses `redline`
/// without it. Cleared at drain.
pub static SITE: AtomicU32 = AtomicU32::new(0);

/// `true` while the site-1 stub marks.
#[must_use]
pub fn site_live() -> bool {
    SITE.load(Ordering::Acquire) != 0
}
