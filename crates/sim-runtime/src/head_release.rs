//! §36.37 head-car release in the pre-pass (`SC13_HEAD_RELEASE`, spec
//! "D3" of `docs/re/SPEC_DISCHARGE.md` §4).
//!
//! **Why.** A head car that waits at a signal (flag bit 7) or in a merge
//! hold (bit 8) is released by the integrator (pass C, `0x7339e0`), and it
//! does not move in the sub-step of its release: car-following (pass A)
//! ran before C with the car still waiting. That is one dead car sub-step
//! per green per approach, and it scales with the step `h`.
//!
//! **Fix.** Give the release one pass earlier, in the pre-pass stop-line
//! walk (`0x72fbc0`), when the walk has just found that the car may go:
//! the light says go (`0x6c74a0`), exitClear has passed, and for control
//! types 4 / 5 the turn / merge test `0x72f9c0` is clear. Then pass A of
//! the same sub-step computes a real target and pass C moves the car.
//! The release is exactly C's own:
//!
//! ```text
//! bit 7 (signal):  flags = (flags & ~0x80) | 0x200     ; C: 0x7343e6, 0x734131
//! bit 8 (merge):   flags &= ~0x100                     ; C: 0x733cfe (no bit 9)
//! ```
//!
//! and only for a standing car (`[A+0x15c] == 0.0`) without bit 9, at the
//! car's first junction (leg 0). Bits 5 (all-way) and 6 (yield) are never
//! touched. The only game write is the agent's flags word `[A+0x40]`.
//!
//! **Mechanism.** Three `E8 rel32` redirects in the walk ([`live`]):
//!
//! | Site | Callee | Stub |
//! |---|---|---|
//! | `0x730176` | `0x6c74a0` stop query, `ret 8`, `al == 0` = go | records `go = {agent: ebp, leg: [esp+0x28] − 1}` |
//! | `0x73018b` | `0x6c72e0` control type, `ret 8`, `eax` | ctype ∉ {4, 5}: [`Kind::Signal`] release of the recorded car |
//! | `0x7301ae` | `0x72f9c0` turn / merge test, `ret 0x14`, `al == 0` = clear | signal or merge release of `[esp+8]` |
//!
//! The record ([`GoRecord`]) lives from the `0x730176` call that writes it
//! to the `0x73018b` / `0x7301ae` call that consumes it (the three calls of
//! one walk iteration follow each other on the main thread). It is also
//! cleared at every pass-through, at each car piece, at the frame's start
//! and end, at arm and at disarm.
//!
//! **Follow-up.** Every release (and in `count` mode every "would
//! release") puts the agent into a small ring ([`ReleaseRing`]). After the
//! piece's integrator (the slot-37 piece end) or at the end of the
//! cartraffic frame, the ring is read with the fail-closed reader: the
//! released car's speed is above 0 when it moved in its release sub-step.
//!
//! Everything here except [`live`] is portable and allocation-free.

use core::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use crate::car_step::add64;
use crate::fast_step::FastIdent;

/// Environment variable: `off` (or unset; `0` is the same), `count`
/// (installed, evaluated and counted, no write), `signal` (bit 7 only),
/// `merge` (bit 8 only), `1` or `on` (both).
pub const HEAD_RELEASE_ENV: &str = "SC13_HEAD_RELEASE";

// ---------------------------------------------------------------------------
// Facts about the game's code (from SPEC_DISCHARGE.md §4 D3, image only,
// not yet checked live). [V] = read in the image; [I] = inferred.

/// The facts the stubs and the decision rely on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeadFacts {
    /// Agent `+0x40`: the flags word, the only game write [V].
    pub flags: u32,
    /// Agent `+0x15c`: speed `v` (`f32`) [V].
    pub speed: u32,
    /// Flag bit 5: all-way wait (never touched) [V].
    pub bit_allway: u32,
    /// Flag bit 6: yield wait (never touched) [V].
    pub bit_yield: u32,
    /// Flag bit 7: signal wait [V].
    pub bit_signal: u32,
    /// Flag bit 8: merge wait [V].
    pub bit_merge: u32,
    /// Flag bit 9: released (the walk skips the stop query for it,
    /// `0x73014f..0x730157`) [V].
    pub bit_released: u32,
    /// `veh + 0xdc`: the geometry object, `this` of the stop query and of
    /// the control-type function [V].
    pub veh_geom: u32,
    /// Control types that take `0x72f9c0` (`0x730190 cmp eax, 5`) [V].
    pub ctype_turn: [u32; 2],
    /// At the `0x730176` stub's entry, `[esp + 0x28]` is the walk's leg
    /// counter (the caller's `[esp + 0x1c]`); the leg index is one less
    /// [V offset from the spec; the Windows gate must confirm].
    pub stop_leg_at: u32,
    /// At the `0x7301ae` stub's entry, `[esp + 8]` is the agent argument
    /// (= `ebp`) [V].
    pub turn_agent_at: u32,
    /// At the `0x7301ae` stub's entry, `[esp + 0x14]` is the leg argument
    /// (the caller pushed `[esp+0x1c] − 1`, `0x7301a6`) [V].
    pub turn_leg_at: u32,
    /// Bytes popped by the stop query `0x6c74a0` (`ret 8`) [V].
    pub stop_pop: u32,
    /// Bytes popped by the control type `0x6c72e0` (`ret 8`) [V].
    pub ctype_pop: u32,
    /// Bytes popped by `0x72f9c0` (`ret 0x14`) [V].
    pub turn_pop: u32,
}

/// The facts of 10.3.6.0.
pub const FACTS: HeadFacts = HeadFacts {
    flags: 0x40,
    speed: 0x15c,
    bit_allway: 1 << 5,
    bit_yield: 1 << 6,
    bit_signal: 1 << 7,
    bit_merge: 1 << 8,
    bit_released: 1 << 9,
    veh_geom: 0xdc,
    ctype_turn: [4, 5],
    stop_leg_at: 0x28,
    turn_agent_at: 8,
    turn_leg_at: 0x14,
    stop_pop: 8,
    ctype_pop: 8,
    turn_pop: 0x14,
};

/// Pointers below this (or at / above [`MAX_PTR`]) are never dereferenced.
pub const MIN_PTR: u32 = 0x1_0000;
/// See [`MIN_PTR`].
pub const MAX_PTR: u32 = 0xFFFF_0000;

// ---------------------------------------------------------------------------
// The setting.

/// What `SC13_HEAD_RELEASE` asks for.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u32)]
pub enum HeadMode {
    /// Nothing installed.
    #[default]
    Off = 0,
    /// Installed and evaluated, counters run, no write (pure vanilla).
    Count = 1,
    /// Releases bit 7 only.
    Signal = 2,
    /// Releases bit 8 only.
    Merge = 3,
    /// Releases both.
    Both = 4,
    /// §36.52: only the stop-query site `0x730176` installed, for the
    /// micro step's rule `redline` without [`HEAD_RELEASE_ENV`]: the stub
    /// returns the original's `al` untouched and marks the red answers;
    /// nothing is released (never a value of the setting).
    Watch = 5,
}

impl HeadMode {
    /// The mode of a word (unknown = [`Self::Off`]).
    #[must_use]
    pub const fn from_word(w: u32) -> Self {
        match w {
            1 => Self::Count,
            2 => Self::Signal,
            3 => Self::Merge,
            4 => Self::Both,
            5 => Self::Watch,
            _ => Self::Off,
        }
    }

    /// The kinds the mode releases (or, in `count`, would release).
    #[must_use]
    pub const fn kinds(self) -> u32 {
        match self {
            Self::Off | Self::Watch => 0,
            Self::Count | Self::Both => KIND_SIGNAL | KIND_MERGE,
            Self::Signal => KIND_SIGNAL,
            Self::Merge => KIND_MERGE,
        }
    }

    /// `true` if the mode writes the flags word.
    #[must_use]
    pub const fn writes(self) -> bool {
        matches!(self, Self::Signal | Self::Merge | Self::Both)
    }

    /// The setting's name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Count => "count",
            Self::Signal => "signal",
            Self::Merge => "merge",
            Self::Both => "signal+merge",
            Self::Watch => "watch",
        }
    }

    /// Parses a value (trimmed): `off` / `0`, `count`, `signal`, `merge`,
    /// `1` / `on`.
    #[must_use]
    pub fn parse(v: &str) -> Option<Self> {
        match v.trim() {
            "off" | "0" => Some(Self::Off),
            "count" => Some(Self::Count),
            "signal" => Some(Self::Signal),
            "merge" => Some(Self::Merge),
            "1" | "on" => Some(Self::Both),
            _ => None,
        }
    }
}

/// The session setting.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HeadReleaseConfig {
    /// The mode ([`HeadMode::Off`] = nothing installed).
    pub mode: HeadMode,
}

impl HeadReleaseConfig {
    /// Off.
    pub const OFF: Self = Self {
        mode: HeadMode::Off,
    };

    /// `true` if the three redirects are wanted.
    #[must_use]
    pub const fn requested(&self) -> bool {
        !matches!(self.mode, HeadMode::Off)
    }

    /// `true` if the session writes game state through it (every mode but
    /// `off` and `count`).
    #[must_use]
    pub const fn changes_game(&self) -> bool {
        self.mode.writes()
    }

    /// Reads [`HEAD_RELEASE_ENV`]. Valid on any preset, alone and with
    /// every other setting.
    ///
    /// # Errors
    /// Any value but the ones of [`HeadMode::parse`].
    pub fn from_env(get: impl Fn(&str) -> Option<String>) -> Result<Self, HeadEnvError> {
        match get(HEAD_RELEASE_ENV) {
            None => Ok(Self::OFF),
            Some(v) => match HeadMode::parse(&v) {
                Some(mode) => Ok(Self { mode }),
                None => Err(HeadEnvError { value: v }),
            },
        }
    }
}

impl core::fmt::Display for HeadReleaseConfig {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let what = match self.mode {
            HeadMode::Off => "off",
            HeadMode::Count => "count (evaluated and counted, no write: vanilla)",
            HeadMode::Signal => "signal (bit 7 released in the pre-pass; CHANGES the game)",
            HeadMode::Merge => "merge (bit 8 released in the pre-pass; CHANGES the game)",
            HeadMode::Both => {
                "signal+merge (bits 7 and 8 released in the pre-pass; CHANGES the game)"
            }
            HeadMode::Watch => "watch (the stop query site only, for redline; nothing released)",
        };
        f.write_str(what)
    }
}

/// An invalid [`HEAD_RELEASE_ENV`] value.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HeadEnvError {
    /// The raw value.
    pub value: String,
}

impl core::fmt::Display for HeadEnvError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "{HEAD_RELEASE_ENV}={:?}: expected off, count, signal, merge or 1",
            self.value
        )
    }
}

// ---------------------------------------------------------------------------
// The decision.

/// Kind bit: the signal wait (bit 7).
pub const KIND_SIGNAL: u32 = 1;
/// Kind bit: the merge wait (bit 8).
pub const KIND_MERGE: u32 = 2;

/// The wait a release clears.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// Bit 7 cleared, bit 9 set.
    Signal,
    /// Bit 8 cleared.
    Merge,
}

/// The release site of a decision.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Path {
    /// `0x73018b`: the light said go and the control type is not 4 / 5
    /// (only [`Kind::Signal`]).
    Plain = 0,
    /// `0x7301ae`: control type 4 / 5 and `0x72f9c0` clear (signal or
    /// merge).
    Turn = 1,
}

impl Path {
    /// The path of a stub word (`0` plain, anything else turn).
    #[must_use]
    pub const fn from_word(w: u32) -> Self {
        if w == 0 { Self::Plain } else { Self::Turn }
    }

    /// The kinds the spec allows at this path.
    #[must_use]
    pub const fn kinds(self) -> u32 {
        match self {
            Self::Plain => KIND_SIGNAL,
            Self::Turn => KIND_SIGNAL | KIND_MERGE,
        }
    }
}

/// Why a car that reached the decision was not released.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Withheld {
    /// `[A+0x15c]` is not exactly 0.0.
    Moving,
    /// Bit 9 is already set.
    Released,
    /// Neither bit 7 nor bit 8.
    NoWait,
    /// The setting does not release the car's kind.
    ModeOff,
    /// The car's wait bit is not one this path releases (bit 8 alone at
    /// the plain signal path).
    NotThisPath,
}

/// What to do with the car.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    /// Leave it.
    Withhold(Withheld),
    /// Release `kind`: the new flags word; `write` is `false` in `count`
    /// mode ("would release").
    Release {
        /// The wait released.
        kind: Kind,
        /// The new flags word.
        flags: u32,
        /// Write it (`false` = count only).
        write: bool,
    },
}

/// The decision for one car.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Decision {
    /// The action.
    pub action: Action,
    /// A standing car with bit 7 or 8 and no bit 9.
    pub candidate: bool,
    /// A candidate with bit 5 or 6 as well (counted; the rule still
    /// applies as written).
    pub allway_yield: bool,
}

/// `true` for an `f32` of exactly ±0.0 (integer test: no x87 on i686).
#[inline]
#[must_use]
pub const fn is_zero_bits(v_bits: u32) -> bool {
    v_bits & 0x7FFF_FFFF == 0
}

/// `true` for an `f32` above 0 (positive, not NaN; integer test).
#[inline]
#[must_use]
pub const fn is_positive_bits(v_bits: u32) -> bool {
    v_bits != 0 && v_bits <= 0x7F80_0000
}

/// The release of `flags` for `kinds`: bit 7 first, then bit 8 (the spec's
/// order).
#[inline]
#[must_use]
pub const fn pick(flags: u32, kinds: u32) -> Option<(Kind, u32)> {
    let f = FACTS;
    if flags & f.bit_signal != 0 && kinds & KIND_SIGNAL != 0 {
        Some((Kind::Signal, (flags & !f.bit_signal) | f.bit_released))
    } else if flags & f.bit_merge != 0 && kinds & KIND_MERGE != 0 {
        Some((Kind::Merge, flags & !f.bit_merge))
    } else {
        None
    }
}

/// The D3 rule for a car whose walk said go (and clear) at leg 0: `flags`
/// = `[A+0x40]`, `v_bits` = `[A+0x15c]`, `kinds` = the path's kinds
/// ([`Path::kinds`]), `mode` = the setting. Pure, no float arithmetic.
#[inline(never)]
#[must_use]
pub fn decide(flags: u32, v_bits: u32, kinds: u32, mode: HeadMode) -> Decision {
    let f = FACTS;
    let withhold = |w, candidate| Decision {
        action: Action::Withhold(w),
        candidate,
        allway_yield: false,
    };
    if !is_zero_bits(v_bits) {
        return withhold(Withheld::Moving, false);
    }
    if flags & f.bit_released != 0 {
        return withhold(Withheld::Released, false);
    }
    if flags & (f.bit_signal | f.bit_merge) == 0 {
        return withhold(Withheld::NoWait, false);
    }
    let allway_yield = flags & (f.bit_allway | f.bit_yield) != 0;
    let action = match pick(flags, kinds & mode.kinds()) {
        Some((kind, flags)) => Action::Release {
            kind,
            flags,
            write: mode.writes(),
        },
        None if pick(flags, kinds).is_some() => Action::Withhold(Withheld::ModeOff),
        None => Action::Withhold(Withheld::NotThisPath),
    };
    Decision {
        action,
        candidate: true,
        allway_yield,
    }
}

// ---------------------------------------------------------------------------
// The record of the last "go".

/// The last go answer of the stop query (`agent == 0`: none). Written by
/// the `0x730176` stub, consumed by the `0x73018b` or `0x7301ae` stub of
/// the same walk iteration.
#[repr(C)]
#[derive(Debug, Default)]
pub struct GoRecord {
    /// The agent (`ebp` at the stop query), `0` = no record.
    pub agent: AtomicU32,
    /// The leg index (`[esp+0x28] − 1` at the stop query's stub).
    pub leg: AtomicU32,
}

impl GoRecord {
    /// Empty.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            agent: AtomicU32::new(0),
            leg: AtomicU32::new(0),
        }
    }

    /// Records a go (the stub's own stores, for the host model).
    pub fn set(&self, agent: u32, leg: u32) {
        self.leg.store(leg, Ordering::Relaxed);
        self.agent.store(agent, Ordering::Relaxed);
    }

    /// Forgets it.
    pub fn clear(&self) {
        self.agent.store(0, Ordering::Relaxed);
    }

    /// The record if it is for `agent` (`agent != 0`): its leg.
    #[must_use]
    pub fn leg_for(&self, agent: u32) -> Option<u32> {
        let a = self.agent.load(Ordering::Relaxed);
        (a != 0 && a == agent).then(|| self.leg.load(Ordering::Relaxed))
    }
}

// ---------------------------------------------------------------------------
// Counter cells.

/// Counter cells. The ones up to [`HeadCell::Thread`] are incremented by
/// the stubs themselves (plain `inc` on the main thread; the three
/// pass-through cells with `lock inc`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum HeadCell {
    /// Stop queries seen (`0x730176` in scope).
    Queries = 0,
    /// Of them: go (`al == 0`).
    Go,
    /// Of them: go at leg 0.
    GoLeg0,
    /// `0x73018b` calls in scope.
    CtypeCalls,
    /// Of them: control type 4 / 5 (the record kept for `0x7301ae`).
    Ctype45,
    /// `0x7301ae` calls in scope.
    TurnCalls,
    /// Withheld: no record, or a record of another agent.
    NoRecord,
    /// Withheld: leg not 0.
    LegNot0,
    /// Withheld: `0x72f9c0` said blocked (at leg 0, with the record).
    Blocked,
    /// Withheld: at `0x7301ae` the record's leg is not the argument's
    /// (a check of the `[esp+0x28]` offset).
    LegDisagree,
    /// At `0x7301ae`, the agent argument is not `ebp` (counted; the
    /// argument is used, as the spec says).
    AgentNotEbp,
    /// Withheld: speed not 0 (tested by the stub before the body, the same
    /// test as [`decide`]'s first).
    Moving,
    /// Pass-throughs: inactive or kill switch (stub, `lock inc`).
    Inactive,
    /// Pass-throughs: `ecx` is not the cartraffic geometry / object (stub,
    /// `lock inc`).
    OtherThis,
    /// Pass-throughs: not the main thread (stub, `lock inc`).
    Thread,
    /// Bodies run, plain path.
    EvalPlain,
    /// Bodies run, turn path.
    EvalTurn,
    /// Candidates (standing, bit 7 or 8, no bit 9), plain path.
    CandPlain,
    /// Candidates, turn path.
    CandTurn,
    /// Released (or would release) signal, plain path.
    SignalPlain,
    /// Released (or would release) signal, turn path.
    SignalTurn,
    /// Released (or would release) merge, turn path.
    MergeTurn,
    /// Withheld by [`decide`]: speed not 0 (a stub pre-filter miss; 0
    /// expected).
    BodyMoving,
    /// Withheld: bit 9 already set.
    Bit9,
    /// Withheld: no wait bit 7 / 8.
    NoWait,
    /// Withheld: the kind is not allowed by the setting.
    ModeOff,
    /// Withheld: the wait bit is not one this path releases.
    NotThisPath,
    /// Candidates with bit 5 or 6 as well.
    AllwayYield,
    /// Agent pointer implausible (body not run).
    BadPtr,
    /// Releases not followed up (ring full).
    RingFull,
    /// Follow-up: moved in the release sub-step (`v > 0`).
    Moved,
    /// Follow-up: did not move.
    NotMoved,
    /// Follow-up: unreadable.
    Unreadable,
    /// Follow-up entries checked at the frame end, not at a piece end.
    AtFrameEnd,
}

/// Number of [`HeadCell`]s.
pub const CELLS: usize = HeadCell::AtFrameEnd as usize + 1;

#[inline]
fn bump(c: &AtomicU32) {
    c.store(c.load(Ordering::Relaxed).wrapping_add(1), Ordering::Relaxed);
}

/// The counter cells (one static instance; the stubs address the first
/// cells by offset).
#[repr(C)]
#[derive(Debug)]
pub struct HeadCells {
    /// [`HeadCell`] values.
    pub cells: [AtomicU32; CELLS],
}

impl Default for HeadCells {
    fn default() -> Self {
        Self::new()
    }
}

impl HeadCells {
    /// Zeroed.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            cells: [const { AtomicU32::new(0) }; CELLS],
        }
    }

    fn cell(&self, c: HeadCell) -> &AtomicU32 {
        &self.cells[c as usize]
    }

    /// One cell's value.
    #[must_use]
    pub fn get(&self, c: HeadCell) -> u32 {
        self.cell(c).load(Ordering::Relaxed)
    }

    /// Adds 1 to a cell (main thread; the host model of the stubs' `inc`).
    pub fn bump(&self, c: HeadCell) {
        bump(self.cell(c));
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

// ---------------------------------------------------------------------------
// The follow-up ring.

/// Ring size: releases followed up per car piece (or per frame).
pub const RING: usize = 64;

/// The agents released (or would-be released) since the last check.
#[derive(Debug)]
pub struct ReleaseRing {
    n: AtomicU32,
    agents: [AtomicU32; RING],
}

impl Default for ReleaseRing {
    fn default() -> Self {
        Self::new()
    }
}

impl ReleaseRing {
    /// Empty.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            n: AtomicU32::new(0),
            agents: [const { AtomicU32::new(0) }; RING],
        }
    }

    /// Entries waiting.
    #[must_use]
    pub fn len(&self) -> usize {
        (self.n.load(Ordering::Relaxed) as usize).min(RING)
    }

    /// `true` if empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Adds `agent` (main thread); `false` when full.
    pub fn push(&self, agent: u32) -> bool {
        let n = self.n.load(Ordering::Relaxed) as usize;
        let Some(slot) = self.agents.get(n) else {
            return false;
        };
        slot.store(agent, Ordering::Relaxed);
        self.n.store((n + 1) as u32, Ordering::Release);
        true
    }

    /// Forgets every entry.
    pub fn clear(&self) {
        self.n.store(0, Ordering::Release);
    }

    /// Checks every entry with the fail-closed reader `read` (the speed
    /// word `[A+0x15c]`) and empties the ring: moved (`v > 0`), did not
    /// move, unreadable; `frame_end` = checked at the end of the frame
    /// instead of a piece end. Returns the number checked.
    pub fn check(
        &self,
        read: &impl Fn(u32) -> Option<u32>,
        cells: &HeadCells,
        frame_end: bool,
    ) -> usize {
        let n = self.len();
        for a in self.agents.iter().take(n) {
            let agent = a.load(Ordering::Relaxed);
            let c = match read(agent.wrapping_add(FACTS.speed)) {
                None => HeadCell::Unreadable,
                Some(v) if is_positive_bits(v) => HeadCell::Moved,
                Some(_) => HeadCell::NotMoved,
            };
            cells.bump(c);
            if frame_end {
                cells.bump(HeadCell::AtFrameEnd);
            }
        }
        self.clear();
        n
    }
}

// ---------------------------------------------------------------------------
// The body.

/// The stubs' body for a car that passed the stub's tests (record, leg 0,
/// clear, standing): reads `[A+0x40]` and `[A+0x15c]` through `rd`,
/// decides, counts, writes the new flags word through `wr` when the mode
/// writes, and queues the agent for the follow-up. No allocation, lock,
/// panic path or float arithmetic.
#[inline(never)]
pub fn release(
    rd: &impl Fn(u32) -> u32,
    wr: &impl Fn(u32, u32),
    agent: u32,
    path: Path,
    mode: HeadMode,
    cells: &HeadCells,
    ring: &ReleaseRing,
) -> Option<Decision> {
    use HeadCell as C;
    if !((MIN_PTR..MAX_PTR).contains(&agent) && agent.is_multiple_of(4)) {
        cells.bump(C::BadPtr);
        return None;
    }
    let flags = rd(agent.wrapping_add(FACTS.flags));
    let v = rd(agent.wrapping_add(FACTS.speed));
    let d = decide(flags, v, path.kinds(), mode);
    record(cells, path, &d);
    if let Action::Release { flags, write, .. } = d.action {
        if write {
            wr(agent.wrapping_add(FACTS.flags), flags);
        }
        if !ring.push(agent) {
            cells.bump(C::RingFull);
        }
    }
    Some(d)
}

/// Counts one decision.
pub fn record(cells: &HeadCells, path: Path, d: &Decision) {
    use HeadCell as C;
    let turn = path == Path::Turn;
    cells.bump(if turn { C::EvalTurn } else { C::EvalPlain });
    if d.candidate {
        cells.bump(if turn { C::CandTurn } else { C::CandPlain });
    }
    if d.allway_yield {
        cells.bump(C::AllwayYield);
    }
    let c = match d.action {
        Action::Release {
            kind: Kind::Signal, ..
        } => {
            if turn {
                C::SignalTurn
            } else {
                C::SignalPlain
            }
        }
        Action::Release {
            kind: Kind::Merge, ..
        } => C::MergeTurn,
        Action::Withhold(Withheld::Moving) => C::BodyMoving,
        Action::Withhold(Withheld::Released) => C::Bit9,
        Action::Withhold(Withheld::NoWait) => C::NoWait,
        Action::Withhold(Withheld::ModeOff) => C::ModeOff,
        Action::Withhold(Withheld::NotThisPath) => C::NotThisPath,
    };
    cells.bump(c);
}

// ---------------------------------------------------------------------------
// Totals.

/// A copy of the totals.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeadSnapshot {
    /// Every cell, summed.
    pub counts: [u64; CELLS],
    /// Cartraffic frames folded.
    pub frames: u64,
}

impl Default for HeadSnapshot {
    fn default() -> Self {
        Self {
            counts: [0; CELLS],
            frames: 0,
        }
    }
}

impl HeadSnapshot {
    /// One counter.
    #[must_use]
    pub fn n(&self, c: HeadCell) -> u64 {
        self.counts.get(c as usize).copied().unwrap_or(0)
    }

    /// `self - base` (saturating).
    #[must_use]
    pub fn delta(&self, base: &Self) -> Self {
        let mut d = *self;
        for (x, b) in d.counts.iter_mut().zip(base.counts) {
            *x = x.saturating_sub(b);
        }
        d.frames = d.frames.saturating_sub(base.frames);
        d
    }
}

/// 64-bit totals.
#[derive(Debug)]
pub struct HeadStats {
    counts: [AtomicU64; CELLS],
    frames: AtomicU64,
}

impl Default for HeadStats {
    fn default() -> Self {
        Self::new()
    }
}

impl HeadStats {
    /// Zeroed.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            counts: [const { AtomicU64::new(0) }; CELLS],
            frames: AtomicU64::new(0),
        }
    }

    /// Folds one frame's cells. Never inlined; every 64-bit add goes
    /// through [`add64`]; zero cells add nothing.
    #[inline(never)]
    pub fn fold(&self, c: &[u32; CELLS]) {
        add64(&self.frames, 1);
        for (d, v) in self.counts.iter().zip(c) {
            if *v != 0 {
                add64(d, u64::from(*v));
            }
        }
    }

    /// The totals.
    #[must_use]
    pub fn snapshot(&self) -> HeadSnapshot {
        let mut s = HeadSnapshot::default();
        for (d, v) in s.counts.iter_mut().zip(&self.counts) {
            *d = v.load(Ordering::Relaxed);
        }
        s.frames = self.frames.load(Ordering::Relaxed);
        s
    }

    /// Zeroes everything.
    pub fn reset(&self) {
        for v in self.counts.iter().chain([&self.frames]) {
            v.store(0, Ordering::Relaxed);
        }
    }
}

// ---------------------------------------------------------------------------
// The live state and the frame scope.

/// The stubs' switch and the setting.
#[repr(C)]
#[derive(Debug, Default)]
pub struct HeadState {
    /// `1` while inside the cartraffic `DtUpdate` with the kill switch
    /// clear (the stubs' first test).
    pub active: AtomicU32,
    /// `1` while armed.
    pub armed: AtomicU32,
    /// [`HeadMode`] word.
    pub mode: AtomicU32,
    /// `[cartraffic + 0xdc]` read at the frame's start (fail-closed; `0` =
    /// none, nothing matches): `ecx` of the stop query and the control
    /// type.
    pub geom: AtomicU32,
    /// §36.52: `1` while the stop-query stub hands its stop answers to the
    /// micro step's red marks (`redline`); set at install, cleared at drain.
    pub red: AtomicU32,
}

impl HeadState {
    /// Disarmed.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            active: AtomicU32::new(0),
            armed: AtomicU32::new(0),
            mode: AtomicU32::new(0),
            geom: AtomicU32::new(0),
            red: AtomicU32::new(0),
        }
    }

    /// `true` while armed.
    #[must_use]
    pub fn armed(&self) -> bool {
        self.armed.load(Ordering::Acquire) != 0
    }

    /// The mode now.
    #[must_use]
    pub fn mode(&self) -> HeadMode {
        HeadMode::from_word(self.mode.load(Ordering::Relaxed))
    }
}

/// The frame scope, portable (the live slot-8 hook calls it with the
/// statics, the TEB thread id and the kill switch).
pub struct HeadScope<'a> {
    /// Switch and setting.
    pub state: &'a HeadState,
    /// Cartraffic identity (its own instance).
    pub ident: &'a FastIdent,
    /// The go record.
    pub rec: &'a GoRecord,
    /// Cells.
    pub cells: &'a HeadCells,
    /// The follow-up ring.
    pub ring: &'a ReleaseRing,
    /// Totals.
    pub stats: &'a HeadStats,
}

impl HeadScope<'_> {
    /// Sets the mode, clears the record, the ring, the cells and the
    /// totals, and arms.
    pub fn arm(&self, mode: HeadMode) {
        self.state.active.store(0, Ordering::Release);
        self.state.armed.store(0, Ordering::Release);
        self.state.mode.store(mode as u32, Ordering::Relaxed);
        self.state.geom.store(0, Ordering::Relaxed);
        self.rec.clear();
        self.ring.clear();
        self.cells.reset();
        self.stats.reset();
        self.state.armed.store(1, Ordering::Release);
    }

    /// Every call passes through from now on (any thread); the record and
    /// the ring are forgotten.
    pub fn disarm(&self) {
        self.state.armed.store(0, Ordering::Release);
        self.state.active.store(0, Ordering::Release);
        self.rec.clear();
        self.ring.clear();
    }

    /// Before the cartraffic original: active when armed, `this` is the
    /// recorded cartraffic object on the main thread and the kill switch
    /// is clear; `geom` gives `[this + 0xdc]` (fail-closed read, `0` =
    /// none), called only for a cartraffic frame. Returns `true` for a
    /// cartraffic frame (whatever the kill switch); then [`Self::end`]
    /// must follow.
    pub fn begin(&self, this: u32, tid: u32, tripped: bool, geom: impl FnOnce() -> u32) -> bool {
        if !self.state.armed() || !self.ident.is_car_frame(this, tid) {
            return false;
        }
        self.rec.clear();
        self.ring.clear();
        self.state.geom.store(geom(), Ordering::Relaxed);
        if !tripped {
            self.state.active.store(1, Ordering::Release);
        }
        true
    }

    /// A car piece starts (slot-37 split plans): no record survives into
    /// it.
    pub fn piece_begin(&self) {
        self.rec.clear();
    }

    /// A car piece ended (after its integrator): the follow-up of its
    /// releases (`read` = the fail-closed reader).
    pub fn piece_end(&self, read: &impl Fn(u32) -> Option<u32>) {
        self.rec.clear();
        if !self.ring.is_empty() {
            let _ = self.ring.check(read, self.cells, false);
        }
    }

    /// After the original of a frame that began (the live hook calls it
    /// only then): inactive, no record; the follow-up of what is left in
    /// the ring (checked at the frame end), cells folded once per frame.
    pub fn end(&self, began: bool, read: &impl Fn(u32) -> Option<u32>) {
        self.state.active.store(0, Ordering::Release);
        if began {
            self.rec.clear();
            if !self.ring.is_empty() {
                let _ = self.ring.check(read, self.cells, true);
            }
            let c = self.cells.take();
            self.stats.fold(&c);
        }
    }

    /// After the post-tick handler read: records the cartraffic identity.
    pub fn observe(&self, this: u32, handler: u32, tid: u32) {
        if self.state.armed() {
            let _ = self.ident.observe(this, handler, tid);
        }
    }
}

/// The live switch.
pub static STATE: HeadState = HeadState::new();
/// The live go record.
pub static REC: GoRecord = GoRecord::new();
/// The live cells.
pub static CELLS_LIVE: HeadCells = HeadCells::new();
/// The live follow-up ring.
pub static RING_LIVE: ReleaseRing = ReleaseRing::new();
/// The live cartraffic identity.
pub static IDENT: FastIdent = FastIdent::new();
/// The live totals.
pub static STATS: HeadStats = HeadStats::new();
/// The installed mode word ([`HeadMode`]; `0` = not installed); cleared
/// at drain.
pub static INSTALLED: AtomicU32 = AtomicU32::new(0);

/// The live frame scope.
#[must_use]
pub fn scope() -> HeadScope<'static> {
    HeadScope {
        state: &STATE,
        ident: &IDENT,
        rec: &REC,
        cells: &CELLS_LIVE,
        ring: &RING_LIVE,
        stats: &STATS,
    }
}

/// The installed mode, if installed.
#[must_use]
pub fn installed() -> Option<HeadMode> {
    match HeadMode::from_word(INSTALLED.load(Ordering::Acquire)) {
        HeadMode::Off => None,
        m => Some(m),
    }
}

// ---------------------------------------------------------------------------
// Log lines (each well under 1,200 bytes).

/// The `head_release (...)` line body.
pub struct HeadReport<'a> {
    /// Counters (whole run or delta).
    pub s: &'a HeadSnapshot,
    /// The installed mode.
    pub mode: HeadMode,
}

impl core::fmt::Display for HeadReport<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        use HeadCell as C;
        let s = self.s;
        let n = |c| s.n(c);
        let rel = if self.mode.writes() {
            "released"
        } else {
            "would release"
        };
        write!(
            f,
            "mode {}; {} cartraffic frames; stop queries {}, go {} (leg 0 {}); 0x73018b calls {} (ctype 4/5 {}): candidates {}, {rel} signal {}; 0x7301ae calls {}: candidates {}, {rel} signal {} merge {}; withheld: speed>0 {} (body {}), bit 9 {}, no wait bit {}, leg>0 {}, no record {}, blocked {}, kind off {}, kind not on this path {}, leg disagree {}; with bit 5/6 {}; agent arg != ebp {}; bad ptr {}; follow-up: moved {}, did not move {}, unreadable {} (at frame end {}), ring full {}; pass-throughs inactive/other this/thread {}/{}/{}",
            self.mode.name(),
            s.frames,
            n(C::Queries),
            n(C::Go),
            n(C::GoLeg0),
            n(C::CtypeCalls),
            n(C::Ctype45),
            n(C::CandPlain),
            n(C::SignalPlain),
            n(C::TurnCalls),
            n(C::CandTurn),
            n(C::SignalTurn),
            n(C::MergeTurn),
            n(C::Moving),
            n(C::BodyMoving),
            n(C::Bit9),
            n(C::NoWait),
            n(C::LegNot0),
            n(C::NoRecord),
            n(C::Blocked),
            n(C::ModeOff),
            n(C::NotThisPath),
            n(C::LegDisagree),
            n(C::AllwayYield),
            n(C::AgentNotEbp),
            n(C::BadPtr),
            n(C::Moved),
            n(C::NotMoved),
            n(C::Unreadable),
            n(C::AtFrameEnd),
            n(C::RingFull),
            n(C::Inactive),
            n(C::OtherThis),
            n(C::Thread),
        )
    }
}

/// The live stubs, their body and the frame-scope calls (x86 Windows only).
#[cfg(all(target_os = "windows", target_arch = "x86"))]
pub mod live;

#[cfg(test)]
mod tests;
