//! §36.46 C: the look-ahead probe (`SC13_LOOKAHEAD_PROBE=1`, count only).
//!
//! **Why.** The §36.21 leader-gap probe sits on `0x73557a` (`call
//! 0x71f170`, the same-lane slot leader) only. A box car (bit 10) and a
//! link car whose lane slot is empty never reach it: car-following `A`
//! calls the look-ahead `0x730fb0` instead, at `0x735547`, and jumps past
//! `0x73557a` (Q15 §1.0 [V]). So the gaps behind a box car, and of a box
//! car behind its own leader, are invisible to the depth bins of §36.45 C.
//! The micro step's `predict` rule changes how close a follower comes to a
//! box car, so this probe makes those gaps visible.
//!
//! **Site.** `0x735547` = `call 0x730fb0` in `0x735300` (A and A′):
//! `__thiscall(veh; e, A, lane, link, dir, &A.leaderIdx)`, `ret 0x18`, the
//! gap in `st0` [V: Q15 §1.3, PSEUDO_CAR_STEP §1 line `0x735547`]. The
//! argument pushes are `0x73552f push ebx` (`&A.leaderIdx`, `ebx = esi +
//! 0x1c0` from `0x73540b`), `push edx`, `push eax`, `push ebp` (lane),
//! `push esi` (A), `push ecx` (the entry), then `ecx = edi` (veh) [V Q15].
//! The next instruction is `0x73554c jmp 0x73557f`, where `fstp [esp+0x1c]`
//! stores the gap [V]: the call is 5 bytes, `e8 64 ba ff ff`.
//!
//! **"No leader".** A writes `A.leaderIdx = -1` at `0x735411` before the
//! call [V PSEUDO §1]; the binding selection takes `FLT_MAX` as "absent"
//! (`0x7356d7..`, [V PSEUDO §1]). So a call with `st0 == FLT_MAX` found no
//! leader. That the look-ahead returns exactly `FLT_MAX` (and leaves the
//! index at `-1`) when it finds none is [I] (the leader-gap function
//! `0x71f170` does [V §36.21]); a non-finite result other than `FLT_MAX` is
//! counted apart. A found box leader's `transIdx` is stored through the
//! last argument at `0x731303` [V SPEC_LEADER_PREDICT §1.1]; whether the
//! exit-link tail branch (`0x72b890`) stores one is [I]: an index of `-1`
//! with a finite gap is counted as `leader: no index`.
//!
//! **Stub.** The original runs for real with its six arguments re-pushed
//! and `ecx` as on entry; its `st0` result is spilled (80 bits) around the
//! Rust body and reloaded, so the caller gets it bit for bit; `eax`, `ecx`,
//! `edx`, EFLAGS and `xmm0..7` come back as the original left them; `ebx`
//! / `esi` / `edi` / `ebp` are never written ([`live`]). It only counts, so
//! the session stays pure vanilla.
//!
//! **Counts** per game hour and whole run, split by the follower's kind
//! (a box car: bit 10 of `+0x40`; a link car): calls; no leader; a leader
//! found, by gap class (`g >= 0`, inside the standstill gap `-G <= g < 0`,
//! overlap `g < -G`, with the §36.45 C depth bins); the same for followers
//! the micro step helped in their last speed update; and by the kind of the
//! leader found (its bit 10, through the pure find of the agent map).
//!
//! Everything here except [`live`] is portable and allocation-free.

use core::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use crate::car_step::add64;
use crate::fast_step::FastIdent;
use crate::leader_credit::{DEPTH_EDGES, IN_BINS, IN_NAMES, OVER_BINS, OVER_NAMES, depth_bin};

/// Environment variable: `1` installs the probe (`0` or unset: off).
pub const LOOKAHEAD_PROBE_ENV: &str = "SC13_LOOKAHEAD_PROBE";

const _: () = assert!(DEPTH_EDGES.len() + 1 == OVER_BINS);

/// Facts of the site, the agent and the agent map [V unless marked].
pub mod f {
    /// Stack arguments of `0x730fb0` (`ret 0x18`).
    pub const ARGS: usize = 6;
    /// Its stack cleanup.
    pub const STACK_BYTES: u32 = 0x18;
    /// Argument 0: the follower's entry `e` (`+0x10`: `transIdx`).
    pub const ARG_ENTRY: usize = 0;
    /// Argument 1: the follower's agent `A` (`esi` at the site).
    pub const ARG_FOLLOWER: usize = 1;
    /// Argument 5: `&A.leaderIdx` (`A + 0x1c0`).
    pub const ARG_OUT: usize = 5;
    /// Agent `+0x1c0`: the leader's `transIdx`.
    pub const LEADER: u32 = 0x1c0;
    /// Agent `+0x40`: flags.
    pub const FLAGS: u32 = 0x40;
    /// Flag bit 10: in a junction box.
    pub const BIT_BOX: u32 = 1 << 10;
    /// Entry `+0x10`: `transIdx`.
    pub const ENTRY_TI: u32 = 0x10;
    /// `veh + 0x2a4`: the gap constant `G`.
    pub const VEH_G: u32 = 0x2a4;
    /// `veh + 0x1d0`: the agent map (SPEC_LEADER_PREDICT §1.2).
    pub const VEH_MAP: u32 = 0x1d0;
    /// Map `+4`: the bucket array (`count + 1` dwords, the last the
    /// sentinel `0xFFFFFFFF`).
    pub const MAP_BUCKETS: u32 = 4;
    /// Map `+8`: the bucket count.
    pub const MAP_COUNT: u32 = 8;
    /// Node `+0`: the key (`transIdx`).
    pub const NODE_KEY: u32 = 0;
    /// Node `+4`: the agent.
    pub const NODE_AGENT: u32 = 4;
    /// Node `+0x1dc`: the next node of the bucket chain (0: the end).
    pub const NODE_NEXT: u32 = 0x1dc;
    /// `FLT_MAX`: "no leader".
    pub const FLT_MAX_BITS: u32 = 0x7F7F_FFFF;
}

/// Bucket counts above this are taken as a damaged map (as the §36.23
/// readers).
pub const MAX_BUCKETS: u32 = 1 << 24;
/// The bucket chain is walked at most this far (a longer chain is a miss).
pub const CHAIN_MAX: u32 = 64;

/// Why the pure find gave no agent.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Miss {
    /// The map words are not usable (bucket pointer, a zero or huge count).
    Map,
    /// A node pointer on the chain is not plausible.
    Node,
    /// The chain is longer than [`CHAIN_MAX`].
    Chain,
    /// The key is not in the map.
    Absent,
}

/// The agent of `key` in the agent map of `veh`: the pure find `0x7232d0`
/// reproduced as a read-only walk (SPEC_LEADER_PREDICT §1.2): `node =
/// buckets[key % count]`, follow `node + 0x1dc` until `node + 0 == key`,
/// agent = `node + 4`. Every pointer is checked with
/// [`crate::delay_count::plausible`] before it is read; a zero count, a bad
/// pointer, a chain longer than [`CHAIN_MAX`] or a miss is an `Err`. Never
/// calls the game (`0x728e30` inserts on a miss).
///
/// # Errors
/// See [`Miss`].
pub fn find_agent(rd: &impl Fn(u32) -> u32, veh: u32, key: u32) -> Result<u32, Miss> {
    use crate::delay_count::plausible;
    let map = veh.wrapping_add(f::VEH_MAP);
    if !plausible(veh) {
        return Err(Miss::Map);
    }
    let buckets = rd(map.wrapping_add(f::MAP_BUCKETS));
    let count = rd(map.wrapping_add(f::MAP_COUNT));
    if !plausible(buckets) || count == 0 || count > MAX_BUCKETS {
        return Err(Miss::Map);
    }
    let slot = buckets.wrapping_add((key % count).wrapping_mul(4));
    if !plausible(slot) {
        return Err(Miss::Map);
    }
    let mut node = rd(slot);
    let mut n = 0u32;
    while node != 0 && node != u32::MAX {
        if !plausible(node) {
            return Err(Miss::Node);
        }
        if n >= CHAIN_MAX {
            return Err(Miss::Chain);
        }
        if rd(node.wrapping_add(f::NODE_KEY)) == key {
            return Ok(node.wrapping_add(f::NODE_AGENT));
        }
        node = rd(node.wrapping_add(f::NODE_NEXT));
        n += 1;
    }
    Err(Miss::Absent)
}

// ---------------------------------------------------------------------------
// The setting.

/// The session setting.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LookaheadConfig {
    /// `SC13_LOOKAHEAD_PROBE=1`.
    pub requested: bool,
}

impl LookaheadConfig {
    /// Off.
    pub const OFF: Self = Self { requested: false };

    /// Reads [`LOOKAHEAD_PROBE_ENV`]: `0` / unset off, `1` on. Valid alone
    /// and with every other setting: no other feature redirects
    /// `0x735547` (the §36.21 leader credit owns `0x73557a`, the §36.23
    /// horizon readers `0x735e29` / `0x735ecc` / `0x735be5` / `0x735f61`,
    /// the §36.40 sleep `0x7353f6`, two-rate stepping the callers of
    /// `0x735300`).
    ///
    /// # Errors
    /// A value other than `0` or `1`.
    pub fn from_env(get: impl Fn(&str) -> Option<String>) -> Result<Self, LookaheadEnvError> {
        match get(LOOKAHEAD_PROBE_ENV) {
            None => Ok(Self::OFF),
            Some(v) => match v.trim() {
                "0" => Ok(Self::OFF),
                "1" => Ok(Self { requested: true }),
                _ => Err(LookaheadEnvError { value: v }),
            },
        }
    }
}

/// An invalid [`LOOKAHEAD_PROBE_ENV`] value.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LookaheadEnvError {
    /// The raw value.
    pub value: String,
}

impl core::fmt::Display for LookaheadEnvError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{LOOKAHEAD_PROBE_ENV}={:?}: expected 0 or 1", self.value)
    }
}

// ---------------------------------------------------------------------------
// One call.

/// The kind of a follower or a leader.
pub const KINDS: usize = 2;
/// Follower kind names ([`KIND_LINK`], [`KIND_BOX`]).
pub const KIND_NAMES: [&str; KINDS] = ["link", "box"];
/// A link car (bit 10 clear).
pub const KIND_LINK: usize = 0;
/// A box car (bit 10).
pub const KIND_BOX: usize = 1;

/// The leader's kind as the probe can tell it.
pub const LEADS: usize = 4;
/// Leader kind names.
pub const LEAD_NAMES: [&str; LEADS] = [
    "a link car",
    "a box car",
    "no index (-1)",
    "not in the agent map",
];
/// A link car.
pub const LEAD_LINK: usize = 0;
/// A box car.
pub const LEAD_BOX: usize = 1;
/// `*&A.leaderIdx` is negative after the call.
pub const LEAD_NO_INDEX: usize = 2;
/// The pure find gave no agent ([`Miss`]).
pub const LEAD_NOT_FOUND: usize = 3;

/// The gap class of a found leader.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Class {
    /// `g >= 0`.
    Clear,
    /// `-G <= g < 0`, depth bin of `-g` ([`IN_BINS`]).
    Inside(usize),
    /// `g < -G`, depth bin of `-G - g` ([`OVER_BINS`]).
    Over(usize),
}

/// What one call was.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    /// The arguments are not the ones of `0x735547` (a follower pointer
    /// that is not plausible, or the last argument is not `A + 0x1c0`).
    Bad,
    /// A follower of kind `kind` with no leader (`FLT_MAX`).
    NoLeader {
        /// [`KIND_LINK`] / [`KIND_BOX`].
        kind: usize,
    },
    /// A non-finite result other than `FLT_MAX`.
    NonFinite {
        /// See [`Outcome::NoLeader::kind`].
        kind: usize,
    },
    /// A leader found.
    Found {
        /// See [`Outcome::NoLeader::kind`].
        kind: usize,
        /// The gap class.
        class: Class,
        /// The follower was helped by the micro step in its last speed
        /// update.
        helped: bool,
        /// [`LEAD_LINK`] .. [`LEAD_NOT_FOUND`].
        lead: usize,
    },
}

/// The class of a finite gap `g` with the gap constant `gc`.
#[must_use]
pub fn class_of(g: f32, gc: f32) -> Class {
    if g >= 0.0 {
        Class::Clear
    } else if g < -gc {
        Class::Over(depth_bin(-gc - g, OVER_BINS))
    } else {
        Class::Inside(depth_bin(-g, IN_BINS))
    }
}

/// Classifies one call: `rd` reads the game's memory (raw in the live
/// body), `veh` is `ecx`, `args` the six stack arguments, `gap_bits` the
/// `f32` bits of the result, `helped` the micro step's mark by the
/// follower's `transIdx`.
pub fn classify(
    rd: &impl Fn(u32) -> u32,
    veh: u32,
    args: &[u32; f::ARGS],
    gap_bits: u32,
    helped: &impl Fn(u32) -> bool,
) -> Outcome {
    use crate::delay_count::plausible;
    let a = args[f::ARG_FOLLOWER];
    if !plausible(a) || args[f::ARG_OUT] != a.wrapping_add(f::LEADER) {
        return Outcome::Bad;
    }
    let kind = if rd(a.wrapping_add(f::FLAGS)) & f::BIT_BOX != 0 {
        KIND_BOX
    } else {
        KIND_LINK
    };
    if gap_bits == f::FLT_MAX_BITS {
        return Outcome::NoLeader { kind };
    }
    let g = f32::from_bits(gap_bits);
    if !g.is_finite() {
        return Outcome::NonFinite { kind };
    }
    let gc = f32::from_bits(rd(veh.wrapping_add(f::VEH_G)));
    let gc = if gc.is_finite() && gc >= 0.0 { gc } else { 0.0 };
    let e = args[f::ARG_ENTRY];
    let helped = plausible(e) && helped(rd(e.wrapping_add(f::ENTRY_TI)));
    let idx = rd(a.wrapping_add(f::LEADER));
    let lead = if (idx as i32) < 0 {
        LEAD_NO_INDEX
    } else {
        match find_agent(rd, veh, idx) {
            Ok(l) if rd(l.wrapping_add(f::FLAGS)) & f::BIT_BOX != 0 => LEAD_BOX,
            Ok(_) => LEAD_LINK,
            Err(_) => LEAD_NOT_FOUND,
        }
    };
    Outcome::Found {
        kind,
        class: class_of(g, gc),
        helped,
        lead,
    }
}

// ---------------------------------------------------------------------------
// Cells.

/// Stub: calls with the probe active (inside the cartraffic `DtUpdate`,
/// the kill switch clear, `ecx` = cartraffic, the main thread).
pub const C_CALLS: usize = 0;
/// Stub: pass-throughs, the probe inactive (outside the frame or the kill
/// switch tripped).
pub const C_INACTIVE: usize = 1;
/// Stub: pass-throughs, `ecx` is not the cartraffic object.
pub const C_OTHER: usize = 2;
/// Stub: pass-throughs, another thread.
pub const C_THREAD: usize = 3;
/// Calls whose arguments are not those of the site ([`Outcome::Bad`]).
pub const C_BAD: usize = 4;
/// The first per-kind block.
pub const C_BLOCK: usize = 5;

/// Per-kind block: calls of this follower kind.
pub const B_CALLS: usize = 0;
/// No leader (`FLT_MAX`).
pub const B_NONE: usize = 1;
/// A non-finite result other than `FLT_MAX`.
pub const B_ODD: usize = 2;
/// A leader found (a finite gap).
pub const B_FOUND: usize = 3;
/// Of them `g >= 0`.
pub const B_CLEAR: usize = 4;
/// Inside the standstill gap, by depth ([`IN_BINS`]).
pub const B_IN: usize = 5;
/// Overlap, by depth ([`OVER_BINS`]).
pub const B_OVER: usize = B_IN + IN_BINS;
/// Helped followers: a leader found.
pub const B_H_FOUND: usize = B_OVER + OVER_BINS;
/// Helped followers: `g >= 0`.
pub const B_H_CLEAR: usize = B_H_FOUND + 1;
/// Helped followers: inside, by depth.
pub const B_H_IN: usize = B_H_CLEAR + 1;
/// Helped followers: overlap, by depth.
pub const B_H_OVER: usize = B_H_IN + IN_BINS;
/// By the leader's kind ([`LEADS`]): found, inside, overlap (three cells
/// per kind).
pub const B_LEAD: usize = B_H_OVER + OVER_BINS;
/// Cells per block.
pub const BLOCK: usize = B_LEAD + 3 * LEADS;
/// Cells.
pub const CELLS: usize = C_BLOCK + KINDS * BLOCK;

/// The cell of block field `b` for follower kind `kind`.
#[must_use]
pub const fn cell(kind: usize, b: usize) -> usize {
    C_BLOCK + kind * BLOCK + b
}

/// Per-frame cells.
#[repr(C)]
#[derive(Debug)]
pub struct LookCells {
    /// The values.
    pub cells: [AtomicU32; CELLS],
}

impl Default for LookCells {
    fn default() -> Self {
        Self::new()
    }
}

impl LookCells {
    /// Zeroed.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            cells: [const { AtomicU32::new(0) }; CELLS],
        }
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

    /// Resets every cell.
    pub fn reset(&self) {
        let _ = self.take();
    }
}

/// Counts one classified call.
pub fn record(c: &LookCells, o: &Outcome) {
    match *o {
        Outcome::Bad => c.bump(C_BAD),
        Outcome::NoLeader { kind } => {
            c.bump(cell(kind, B_CALLS));
            c.bump(cell(kind, B_NONE));
        }
        Outcome::NonFinite { kind } => {
            c.bump(cell(kind, B_CALLS));
            c.bump(cell(kind, B_ODD));
        }
        Outcome::Found {
            kind,
            class,
            helped,
            lead,
        } => {
            c.bump(cell(kind, B_CALLS));
            c.bump(cell(kind, B_FOUND));
            if helped {
                c.bump(cell(kind, B_H_FOUND));
            }
            let lead = lead.min(LEADS - 1);
            c.bump(cell(kind, B_LEAD + 3 * lead));
            match class {
                Class::Clear => {
                    c.bump(cell(kind, B_CLEAR));
                    if helped {
                        c.bump(cell(kind, B_H_CLEAR));
                    }
                }
                Class::Inside(b) => {
                    let b = b.min(IN_BINS - 1);
                    c.bump(cell(kind, B_IN + b));
                    if helped {
                        c.bump(cell(kind, B_H_IN + b));
                    }
                    c.bump(cell(kind, B_LEAD + 3 * lead + 1));
                }
                Class::Over(b) => {
                    let b = b.min(OVER_BINS - 1);
                    c.bump(cell(kind, B_OVER + b));
                    if helped {
                        c.bump(cell(kind, B_H_OVER + b));
                    }
                    c.bump(cell(kind, B_LEAD + 3 * lead + 2));
                }
            }
        }
    }
}

/// A copy of the totals.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LookSnapshot {
    /// The cells, summed.
    pub cells: [u64; CELLS],
    /// Frames folded.
    pub frames: u64,
}

impl Default for LookSnapshot {
    fn default() -> Self {
        Self {
            cells: [0; CELLS],
            frames: 0,
        }
    }
}

impl LookSnapshot {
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
pub struct LookStats {
    cells: [AtomicU64; CELLS],
    frames: AtomicU64,
}

impl Default for LookStats {
    fn default() -> Self {
        Self::new()
    }
}

impl LookStats {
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
    pub fn snapshot(&self) -> LookSnapshot {
        let mut s = LookSnapshot::default();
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
// The frame scope.

/// The stub's switch.
#[repr(C)]
#[derive(Debug, Default)]
pub struct LookState {
    /// `1` while inside the cartraffic `DtUpdate` with the kill switch
    /// clear (the stub's first test).
    pub active: AtomicU32,
    /// `1` while armed.
    pub armed: AtomicU32,
}

impl LookState {
    /// Disarmed.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            active: AtomicU32::new(0),
            armed: AtomicU32::new(0),
        }
    }

    /// `true` while armed.
    #[must_use]
    pub fn armed(&self) -> bool {
        self.armed.load(Ordering::Acquire) != 0
    }
}

/// The frame scope, portable (as `crossing::CrossingScope`).
pub struct LookScope<'a> {
    /// Switch.
    pub state: &'a LookState,
    /// Cartraffic identity (its own instance).
    pub ident: &'a FastIdent,
    /// Cells.
    pub cells: &'a LookCells,
    /// Totals.
    pub stats: &'a LookStats,
}

impl LookScope<'_> {
    /// Clears the cells and the totals, and arms.
    pub fn arm(&self) {
        self.state.active.store(0, Ordering::Release);
        self.cells.reset();
        self.stats.reset();
        self.state.armed.store(1, Ordering::Release);
    }

    /// Every call passes through from now on.
    pub fn disarm(&self) {
        self.state.armed.store(0, Ordering::Release);
        self.state.active.store(0, Ordering::Release);
    }

    /// Before the cartraffic original.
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
        self.state.active.store(0, Ordering::Release);
        if began {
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
pub static STATE: LookState = LookState::new();
/// The live cells.
pub static CELLS_LIVE: LookCells = LookCells::new();
/// The live cartraffic identity.
pub static IDENT: FastIdent = FastIdent::new();
/// The live totals.
pub static STATS: LookStats = LookStats::new();
/// `1` once installed this session; cleared at drain.
pub static INSTALLED: AtomicU32 = AtomicU32::new(0);

/// The live frame scope.
#[must_use]
pub fn scope() -> LookScope<'static> {
    LookScope {
        state: &STATE,
        ident: &IDENT,
        cells: &CELLS_LIVE,
        stats: &STATS,
    }
}

/// `true` once installed.
#[must_use]
pub fn installed() -> bool {
    INSTALLED.load(Ordering::Acquire) != 0
}

// ---------------------------------------------------------------------------
// Lines.

/// The `lookahead` line body: frames, active calls and pass-throughs.
pub struct MainLine<'a>(pub &'a LookSnapshot);

impl core::fmt::Display for MainLine<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let s = self.0;
        let g = |i| s.get(i);
        write!(
            f,
            "{} cartraffic frames; calls of 0x735547 {} (link follower {}, box follower {}, bad arguments {}); pass-throughs inactive/other this/thread {}/{}/{}",
            s.frames,
            g(C_CALLS),
            g(cell(KIND_LINK, B_CALLS)),
            g(cell(KIND_BOX, B_CALLS)),
            g(C_BAD),
            g(C_INACTIVE),
            g(C_OTHER),
            g(C_THREAD),
        )
    }
}

/// The `lookahead link` / `lookahead box` line body (the follower's kind).
pub struct KindLine<'a>(pub &'a LookSnapshot, pub usize);

impl core::fmt::Display for KindLine<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let (s, k) = (self.0, self.1.min(KINDS - 1));
        let g = |b| s.get(cell(k, b));
        let bins = |f: &mut core::fmt::Formatter<'_>, base: usize, names: &[&str]| {
            let tot = (0..names.len())
                .map(|i| g(base + i))
                .fold(0u64, u64::saturating_add);
            write!(f, "{tot} [")?;
            for (i, n) in names.iter().enumerate() {
                write!(f, "{}{n} {}", if i == 0 { "" } else { " " }, g(base + i))?;
            }
            f.write_str("]")
        };
        write!(
            f,
            "calls {}, no leader (FLT_MAX) {}, non-finite {}; leader {}: g >= 0 {}, inside the standstill gap (-G <= g < 0) ",
            g(B_CALLS),
            g(B_NONE),
            g(B_ODD),
            g(B_FOUND),
            g(B_CLEAR),
        )?;
        bins(f, B_IN, &IN_NAMES)?;
        f.write_str(" by depth -g (m), overlap (g < -G) ")?;
        bins(f, B_OVER, &OVER_NAMES)?;
        f.write_str(" by depth -G-g (m); the leader")?;
        for (i, n) in LEAD_NAMES.iter().enumerate() {
            let sep = if i == 0 { " " } else { ", " };
            write!(
                f,
                "{sep}{n} {} (inside {}, overlap {})",
                g(B_LEAD + 3 * i),
                g(B_LEAD + 3 * i + 1),
                g(B_LEAD + 3 * i + 2)
            )?;
        }
        write!(
            f,
            "; follower helped by the micro step in its last speed update: leader {}, g >= 0 {}, inside ",
            g(B_H_FOUND),
            g(B_H_CLEAR)
        )?;
        bins(f, B_H_IN, &IN_NAMES)?;
        f.write_str(", overlap ")?;
        bins(f, B_H_OVER, &OVER_NAMES)
    }
}

/// The install line.
pub struct InstallLine;

impl core::fmt::Display for InstallLine {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(
            "count only: the original look-ahead 0x730fb0 runs and its st0 result is returned bit for bit; active only inside the cartraffic DtUpdate, on the main thread, for ecx = cartraffic; the follower = argument 1 (checked: argument 6 = follower + 0x1c0), box car = bit 10; no leader = FLT_MAX; found: g >= 0 / inside the standstill gap (-G <= g < 0, depth -g) / overlap (g < -G, depth -G-g), G = [veh+0x2a4]; helped = the micro step's mark of the follower's transIdx (entry +0x10); the leader's kind = bit 10 of the agent of [follower+0x1c0] by a read-only walk of the agent map veh+0x1d0 (never 0x728e30)",
        )
    }
}

/// The live stub (x86 Windows only).
#[cfg(all(target_os = "windows", target_arch = "x86"))]
pub mod live;

#[cfg(test)]
mod tests;
