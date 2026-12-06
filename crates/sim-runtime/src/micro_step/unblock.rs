//! §36.56 rule `unblock` of [`super::MICRO_RULES_ENV`]: the stopped car
//! B\* that refused a line-bound car's exitClear at the pre-pass walk,
//! recorded during the real walk (no second exitClear, no engine call).
//!
//! **Why** (`docs/validation_speed.md`, GN, GM and GF). For a car bound to
//! its stop line the micro step holds the block the walk found at the
//! start of the frame for all small steps. Half of the fine step's
//! exitClear episodes end within 5 s; with one test per frame the
//! shortest episode is a frame. The commonest refusal is "room behind a
//! stopped car B\* of the exit lane": stock counts a car of the exit lane
//! as stopped iff `v <= 10` and bit 0; B\* is the first stopped car from
//! the back, so when B\* stops being "stopped" the room opens. This module
//! records B\* (`docs/re/Q19_BLOCKER_AT_THE_WALK.md`); the rule at R1
//! (`Micro::unblock_plan`) releases the car in the small step after B\*
//! flips.
//!
//! **The record** (Q19 §6 items 1, 2):
//! - the walk's exitClear call `0x730051` is the delay instrument's site
//!   (ONE generic stub, shared with `SC13_DELAY_COUNT` and
//!   `SC13_LATE_ADMISSION`): its pre body clears the "this call" slot
//!   ([`Call`]) and sets [`Call::in_walk`] ([`Walk::walk_pre`]); its post
//!   body, before any dry call of the delay count or the late admission,
//!   clears the flag and, if `al == 0` and the slot holds a B\* for this
//!   requester, stores the record in the table ([`Walk::walk_post`]);
//! - the three arc calls `0x72c205` / `0x72c259` / `0x72c28b` (`e8` rel32 to
//!   `0x6c6810`, the stopped branch of exitClear, exactly one per call that
//!   reaches a B\*) go to one new stub (`live::arc_stub`): with the flag
//!   clear a tail jump to `0x6c6810`; with it set the call through, then B\*
//!   = `ebp`, the requester A = `[esp+0x64]`, the cursor `[esp+0x2c]` and
//!   B\*'s `transIdx` `[cursor-4]`, occ `[esp+0x24]`, room `[esp+0x3c]`,
//!   needed `[esp+0x44]`, arc_end `[esp+0x48]`, B\*'s `+0x170` and the
//!   returned arc (`st0`, 80 bits, stored and reloaded) into [`Call`].
//!
//! A refusal is "behind B\*" iff a B\* was recorded in THIS call and `al ==
//! 0` (Q19 §3: one B\* per call, a B\* ends the call, no other refusal can
//! follow it [V]). The record is scoped to one call (cleared at each
//! entry, Q19 §3 cases 1, 2), to the walk (the flag is set only by the
//! `0x730051` stub, Q19 §3 case 2: the gate's `0x72f9e1` runs after
//! `0x730051` returned) and to one sub-step (the serial, case 4).
//!
//! **The table** (keyed by X's agent, `redline`'s shape): [`SETS`] sets
//! of [`WAYS`] slots of [`SLOT_WORDS`] words (one 64-byte line per set),
//! the set by a Fibonacci hash of the pointer. A record takes X's own
//! slot, else the first slot without a record of this sub-step; with both
//! slots taken by this sub-step's records of other cars it is not stored
//! (counted). 256 KiB of `.bss`.
//!
//! Everything here is portable and allocation-free.

use core::sync::atomic::{AtomicU32, Ordering};

/// `log2` of the number of sets.
pub const SET_BITS: u32 = 11;
/// Sets.
pub const SETS: usize = 1 << SET_BITS;
/// Slots per set.
pub const WAYS: usize = 2;
/// Words per slot.
pub const SLOT_WORDS: usize = 16;
/// Slot word: X's agent (`0` = never written).
pub const S_AGENT: usize = 0;
/// Slot word: the sub-step serial of the record (never 0 once written).
pub const S_SERIAL: usize = 1;
/// Slot word: B\*'s agent (`ebp` at the arc call).
pub const S_BSTAR: usize = 2;
/// Slot word: B\*'s `transIdx` (`[cursor-4]`, the entry's `+0x10`).
pub const S_BID: usize = 3;
/// Slot word: B\*'s entry (`cursor - 0x14`).
pub const S_BENTRY: usize = 4;
/// Slot word: the room from the exit lane's entry to B\*'s rear, the
/// smaller of the two readings of Q19 (`f32` bits, see [`room_gap`]).
pub const S_ROOM: usize = 5;
/// Slot word: occ, the moving footprints behind B\* (`f32` bits).
pub const S_OCC: usize = 6;
/// Slot word: the sub-step serial in which the rule released X behind
/// this B\* (`0`: none), for the "refused again" check.
pub const S_REL: usize = 7;
/// Slot word: U, exitClear's room word at the arc call (the exit lane's
/// usable length, summed over the lanes the scan crossed; `f32` bits).
pub const S_U: usize = 8;
/// Slot word: needed (`f32` bits).
pub const S_NEEDED: usize = 9;

/// The set of an agent pointer (Fibonacci hash).
#[inline]
#[must_use]
pub const fn set_of(agent: u32) -> usize {
    (agent.wrapping_mul(0x9E37_79B1) >> (32 - SET_BITS)) as usize
}

/// One slot.
pub type Slot = [AtomicU32; SLOT_WORDS];

/// One set of [`WAYS`] slots, a slot on one 64-byte line.
#[repr(C, align(64))]
#[derive(Debug)]
pub struct Set(pub [Slot; WAYS]);

const _: () = assert!(core::mem::size_of::<Set>() == 64 * WAYS);

/// The "this call" slot: written by the arc stub while [`Self::in_walk`]
/// is set (`repr(C)`: the naked stub uses the offsets).
#[repr(C)]
#[derive(Debug, Default)]
pub struct Call {
    /// `1` between the `0x730051` stub's pre and post bodies.
    pub in_walk: AtomicU32,
    /// Arc records written in this call (the stub increments it; `1`
    /// expected at most, Q19 §3 [V]).
    pub set: AtomicU32,
    /// The requester A (`[esp+0x64]` at the stub's entry).
    pub agent: AtomicU32,
    /// B\* (`ebp`).
    pub bstar: AtomicU32,
    /// The cursor (`[esp+0x2c]`: B\*'s entry + 0x14).
    pub cursor: AtomicU32,
    /// B\*'s `transIdx` (`[cursor-4]`).
    pub bid: AtomicU32,
    /// occ (`[esp+0x24]`, `f32`).
    pub occ: AtomicU32,
    /// room before B\* (`[esp+0x3c]`, `f32`).
    pub room: AtomicU32,
    /// needed (`[esp+0x44]`, `f32`).
    pub needed: AtomicU32,
    /// arc_end (`[esp+0x48]`, `f32`).
    pub arc_end: AtomicU32,
    /// B\*'s `+0x170` (`f32`), which exitClear reads at `0x72c2a2`.
    pub rear: AtomicU32,
    /// The arc of B\* the callee returned in `st0`, as the 80-bit value
    /// `fstp tbyte` stores (bytes 0..10; the last two bytes unused).
    pub arc: [AtomicU32; 3],
}

/// Walk counters ([`Walk::cells`], folded into the micro-step cells at
/// [`super::C_UB_W`]): walk calls seen at `0x730051`.
pub const W_CALLS: usize = 0;
/// Refused (`al == 0`).
pub const W_REFUSED: usize = 1;
/// Refused with a stopped B\* recorded in this call.
pub const W_BSTAR: usize = 2;
/// Of them, stored.
pub const W_STORED: usize = 3;
/// Of them, not stored (both slots of the set hold this sub-step's
/// records of other cars, an implausible agent or serial 0).
pub const W_FULL: usize = 4;
/// Refused with no B\* (the box block `0x72bf56` or the moving-room
/// refusal: this rule cannot act on them).
pub const W_NO_B: usize = 5;
/// Refused behind B\*, not stored: the room numbers are not usable (a NaN,
/// or the room is not below `needed`, so the record contradicts the
/// refusal).
pub const W_BAD_ROOM: usize = 6;
/// Refused behind B\*, not stored: the recorded requester is not the
/// call's A (expected 0).
pub const W_OTHER_A: usize = 7;
/// Accepted with a B\* recorded (`needed < room`).
pub const W_ACCEPT_B: usize = 8;
/// More than one arc record in one call (expected 0, Q19 §3 [V]).
pub const W_TWICE: usize = 9;
/// Validation: refused behind the SAME B\* in the sub-step after the rule
/// released the car behind it (should be near 0).
pub const W_AGAIN: usize = 10;
/// Walk cells.
pub const WALK_CELLS: usize = 11;

/// A stored record, as R1 reads it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rec {
    /// B\*'s agent.
    pub bstar: u32,
    /// B\*'s `transIdx`.
    pub bid: u32,
    /// B\*'s entry at the walk.
    pub bentry: u32,
    /// The room from the exit lane's entry to B\*'s rear ([`room_gap`]).
    pub room: f32,
    /// occ.
    pub occ: f32,
    /// U, the room word at the arc call (before B\*'s subtraction).
    pub u: f32,
    /// needed.
    pub needed: f32,
}

/// The walk-side state: the call slot, the switch, the counters, the
/// table.
#[repr(C)]
#[derive(Debug)]
pub struct Walk {
    /// The "this call" slot (the arc stub's words).
    pub call: Call,
    /// `1` while `unblock` records (armed with the rule).
    pub on: AtomicU32,
    /// The walk counters ([`WALK_CELLS`]).
    pub cells: [AtomicU32; WALK_CELLS],
    /// The table.
    pub sets: [Set; SETS],
}

impl Default for Walk {
    fn default() -> Self {
        Self::new()
    }
}

/// An `f32` word that is finite.
fn finite(w: u32) -> Option<f32> {
    let x = f32::from_bits(w);
    x.is_finite().then_some(x)
}

/// The value of an x87 80-bit extended number (`lo` = the 64-bit
/// significand with its explicit integer bit, `hi` = sign and exponent),
/// as `f64` truncated to 53 bits; `None` for an infinity, a NaN or an
/// unnormal. Pure integer arithmetic.
#[must_use]
pub fn f80_to_f64(lo: u64, hi: u16) -> Option<f64> {
    let sign = u64::from(hi >> 15) << 63;
    let exp = i32::from(hi & 0x7FFF);
    if exp == 0x7FFF {
        return None;
    }
    if exp == 0 || lo == 0 {
        // Zero or an 80-bit denormal (below 2^-16382): 0 for a distance.
        return Some(f64::from_bits(sign));
    }
    if lo >> 63 == 0 {
        return None;
    }
    let e = exp - 16383 + 1023;
    if !(1..=2046).contains(&e) {
        return None;
    }
    let frac = (lo << 1) >> 12;
    Some(f64::from_bits(sign | (e as u64) << 52 | frac))
}

/// The room from the exit lane's entry to B\*'s rear, as far as the record
/// reads it purely, and never above the real one:
///
/// - the x87 part of Q19 §3, `x = fround32((arc_end − arc) + occ)`, in
///   `f64` and rounded to `f32` (the precision-control word is not known:
///   the last bit may differ, Q19 §3 [I]);
/// - Q19's listing (§1.3, `xmm0 = [esp+0x14] − [ebp+0x170]; room′ = room
///   − xmm0`) gives `room − x + rear`, its formula (§3) `room − x − rear`.
///   The two readings differ; this takes the smaller, `room − x −
///   |rear|`, less 1 mm for the rounding (to be settled at the Windows
///   gate);
/// - `None` when a word is not finite.
#[must_use]
pub fn room_gap(room: f32, arc_end: f32, arc: f64, occ: f32, rear: f32) -> Option<f32> {
    if !(room.is_finite() && arc_end.is_finite() && arc.is_finite() && occ.is_finite())
        || !rear.is_finite()
    {
        return None;
    }
    let x = ((f64::from(arc_end) - arc) + f64::from(occ)) as f32;
    let r = (room - x) - rear.abs() - 1e-3;
    r.is_finite().then_some(r)
}

impl Walk {
    /// Empty, off.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            call: Call {
                in_walk: AtomicU32::new(0),
                set: AtomicU32::new(0),
                agent: AtomicU32::new(0),
                bstar: AtomicU32::new(0),
                cursor: AtomicU32::new(0),
                bid: AtomicU32::new(0),
                occ: AtomicU32::new(0),
                room: AtomicU32::new(0),
                needed: AtomicU32::new(0),
                arc_end: AtomicU32::new(0),
                rear: AtomicU32::new(0),
                arc: [const { AtomicU32::new(0) }; 3],
            },
            on: AtomicU32::new(0),
            cells: [const { AtomicU32::new(0) }; WALK_CELLS],
            sets: [const { Set([const { [const { AtomicU32::new(0) }; SLOT_WORDS] }; WAYS]) };
                SETS],
        }
    }

    /// Forgets every record and the call slot; `on` as given.
    pub fn arm(&self, on: bool) {
        self.on.store(0, Ordering::Release);
        self.call.in_walk.store(0, Ordering::Relaxed);
        self.call.set.store(0, Ordering::Relaxed);
        for w in self.sets.iter().flat_map(|s| s.0.iter().flatten()) {
            w.store(0, Ordering::Relaxed);
        }
        for c in &self.cells {
            c.store(0, Ordering::Relaxed);
        }
        self.on.store(u32::from(on), Ordering::Release);
    }

    /// Off: the walk stub's bodies and R1 do nothing more (the flag
    /// cleared: the arc stub is a tail jump).
    pub fn disarm(&self) {
        self.on.store(0, Ordering::Release);
        self.call.in_walk.store(0, Ordering::Relaxed);
    }

    /// `true` while recording.
    #[must_use]
    pub fn on(&self) -> bool {
        self.on.load(Ordering::Relaxed) != 0
    }

    fn bump(&self, i: usize) {
        if let Some(c) = self.cells.get(i) {
            c.store(
                c.load(Ordering::Relaxed).saturating_add(1),
                Ordering::Relaxed,
            );
        }
    }

    /// Reads and resets the walk counters.
    #[must_use]
    pub fn take(&self) -> [u32; WALK_CELLS] {
        core::array::from_fn(|i| self.cells[i].swap(0, Ordering::AcqRel))
    }

    /// The set of `agent` (no panic path: [`set_of`] is below [`SETS`]).
    #[must_use]
    pub fn set(&self, agent: u32) -> &[Slot] {
        self.sets.get(set_of(agent)).map_or(&[], |s| &s.0[..])
    }

    /// The `0x730051` stub's pre body (before exitClear): the call slot
    /// cleared and the flag set (only while on).
    pub fn walk_pre(&self) {
        if !self.on() {
            return;
        }
        self.call.set.store(0, Ordering::Relaxed);
        self.call.in_walk.store(1, Ordering::Release);
    }

    /// The `0x730051` stub's post body (after exitClear, before any dry
    /// call): the flag cleared; `a` = the call's A (argument 2), `eax` =
    /// exitClear's result, `serial` = the sub-step serial of `0x7360b7`.
    /// A refusal with a B\* of this call for this requester is stored.
    /// No allocation, lock or panic path.
    pub fn walk_post(&self, a: u32, eax: u32, serial: u32) {
        self.call.in_walk.store(0, Ordering::Release);
        if !self.on() {
            return;
        }
        self.bump(W_CALLS);
        let c = &self.call;
        let n = c.set.swap(0, Ordering::Relaxed);
        if n > 1 {
            self.bump(W_TWICE);
        }
        if eax & 0xff != 0 {
            if n != 0 {
                self.bump(W_ACCEPT_B);
            }
            return;
        }
        self.bump(W_REFUSED);
        if n == 0 {
            self.bump(W_NO_B);
            return;
        }
        self.bump(W_BSTAR);
        if c.agent.load(Ordering::Relaxed) != a {
            self.bump(W_OTHER_A);
            return;
        }
        let rd = |w: &AtomicU32| w.load(Ordering::Relaxed);
        let lo = u64::from(rd(&c.arc[0])) | u64::from(rd(&c.arc[1])) << 32;
        let hi = (rd(&c.arc[2]) & 0xFFFF) as u16;
        let room = f80_to_f64(lo, hi).and_then(|arc| {
            room_gap(
                f32::from_bits(rd(&c.room)),
                f32::from_bits(rd(&c.arc_end)),
                arc,
                f32::from_bits(rd(&c.occ)),
                f32::from_bits(rd(&c.rear)),
            )
        });
        let needed = finite(rd(&c.needed));
        let occ = finite(rd(&c.occ));
        // Refused behind B* means needed >= room' (Q19 §3); the smaller
        // reading is below the real room', so it is below needed too.
        let (Some(room), Some(needed), Some(occ)) = (room, needed, occ) else {
            self.bump(W_BAD_ROOM);
            return;
        };
        #[allow(clippy::neg_cmp_op_on_partial_ord)]
        if !(room <= needed) {
            self.bump(W_BAD_ROOM);
            return;
        }
        let cursor = rd(&c.cursor);
        let r = Rec {
            bstar: rd(&c.bstar),
            bid: rd(&c.bid),
            bentry: cursor.wrapping_sub(0x14),
            room,
            occ,
            u: f32::from_bits(rd(&c.room)),
            needed,
        };
        let ok = crate::delay_count::plausible(a)
            && crate::delay_count::plausible(r.bstar)
            && serial != 0
            && self.store(a, serial, &r);
        self.bump(if ok { W_STORED } else { W_FULL });
    }

    /// Stores the record of X = `agent` in the sub-step `serial`. `false`:
    /// not stored (both slots hold this sub-step's records of other cars).
    /// A record for a car the rule released behind the same B\* in the
    /// previous sub-step is counted ([`W_AGAIN`]).
    pub fn store(&self, agent: u32, serial: u32, r: &Rec) -> bool {
        let mut free = None;
        let mut own = None;
        for s in self.set(agent) {
            let a = s[S_AGENT].load(Ordering::Relaxed);
            if a == agent {
                own = Some(s);
                break;
            }
            if free.is_none() && (a == 0 || s[S_SERIAL].load(Ordering::Relaxed) != serial) {
                free = Some(s);
            }
        }
        if let Some(s) = own
            && s[S_REL].load(Ordering::Relaxed) == serial.wrapping_sub(1)
            && s[S_REL].load(Ordering::Relaxed) != 0
            && s[S_BSTAR].load(Ordering::Relaxed) == r.bstar
            && s[S_BID].load(Ordering::Relaxed) == r.bid
        {
            self.bump(W_AGAIN);
        }
        let Some(s) = own.or(free) else {
            return false;
        };
        s[S_AGENT].store(0, Ordering::Relaxed);
        s[S_SERIAL].store(serial, Ordering::Relaxed);
        s[S_BSTAR].store(r.bstar, Ordering::Relaxed);
        s[S_BID].store(r.bid, Ordering::Relaxed);
        s[S_BENTRY].store(r.bentry, Ordering::Relaxed);
        s[S_ROOM].store(r.room.to_bits(), Ordering::Relaxed);
        s[S_OCC].store(r.occ.to_bits(), Ordering::Relaxed);
        s[S_U].store(r.u.to_bits(), Ordering::Relaxed);
        s[S_NEEDED].store(r.needed.to_bits(), Ordering::Relaxed);
        s[S_REL].store(0, Ordering::Relaxed);
        s[S_AGENT].store(agent, Ordering::Relaxed);
        true
    }

    /// The record of `agent` of the sub-step `serial` (R1's one probe).
    #[must_use]
    pub fn find(&self, agent: u32, serial: u32) -> Option<Rec> {
        if agent == 0 || serial == 0 {
            return None;
        }
        let s = self
            .set(agent)
            .iter()
            .find(|s| s[S_AGENT].load(Ordering::Relaxed) == agent)?;
        if s[S_SERIAL].load(Ordering::Relaxed) != serial {
            return None;
        }
        let w = |i: usize| s[i].load(Ordering::Relaxed);
        Some(Rec {
            bstar: w(S_BSTAR),
            bid: w(S_BID),
            bentry: w(S_BENTRY),
            room: f32::from_bits(w(S_ROOM)),
            occ: f32::from_bits(w(S_OCC)),
            u: f32::from_bits(w(S_U)),
            needed: f32::from_bits(w(S_NEEDED)),
        })
    }

    /// The rule released `agent` behind its record in the sub-step
    /// `serial` (for the [`W_AGAIN`] check at the next walk).
    pub fn released(&self, agent: u32, serial: u32) {
        if let Some(s) = self
            .set(agent)
            .iter()
            .find(|s| s[S_AGENT].load(Ordering::Relaxed) == agent)
        {
            s[S_REL].store(serial, Ordering::Relaxed);
        }
    }
}

// ---------------------------------------------------------------------------
// The rule at R1.

/// How B\* stops being "stopped" (`v <= 10` and bit 0) in this step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Flip {
    /// Bit 0 clear at X's R1 and B\* not helped: A cleared it (C never
    /// changes bit 0, Q19 §4): free from small step 1.
    FreeA = 0,
    /// Its C ran: started by the standing start (its row).
    Started,
    /// Its C has not run: a standing follower the standing start will
    /// start on its leader's row of this sub-step.
    StartRow,
    /// The same on its leader's prediction (`startpredict`).
    StartPred,
    /// Its C ran: helped, and faster than 10 at a small step or released.
    Helped,
    /// Its C ran: the game's coarse step, `v' > 10` (the last small step).
    Coarse,
    /// Its C has not run, the game will step it: the replica of `0x71db30`
    /// and the snap give `v' > 10` (the last small step).
    Replica,
}

/// Flip kinds.
pub const FLIPS: usize = 7;
/// Their names.
pub const FLIP_NAMES: [&str; FLIPS] = [
    "free at A",
    "started (its row)",
    "start (its leader's row)",
    "start (prediction)",
    "helped (released or > 10)",
    "coarse v' > 10",
    "replica v' > 10",
];

/// Why B\* does not flip in this step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum NoFlip {
    /// Its C ran and it is still "stopped".
    StoppedRan = 0,
    /// The replica says it stays "stopped".
    StoppedReplica,
    /// A standing follower that is not started (start off or count, an
    /// exclusion, no leader motion, too little, still slow and bound).
    NotStarted,
    /// The micro step will help it later in this pass (its `v'` is the
    /// helper's, not `0x71db30`'s: not predicted).
    HelpedLater,
}

/// No-flip reasons.
pub const NOFLIPS: usize = 4;
/// Their names.
pub const NOFLIP_NAMES: [&str; NOFLIPS] = [
    "stays stopped (its C ran)",
    "stays stopped (replica)",
    "standing follower not started",
    "helped later (not predicted)",
];

/// The guards (each counted when it refuses).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Guard {
    /// B\*'s agent is not the agent map's for its `transIdx`.
    Identity = 0,
    /// B\*'s row of this sub-step is for another entry.
    RowEntry,
    /// Moving cars between X and B\* (occ > 0): the nearest leader is not
    /// B\*.
    Occ,
    /// The car could reach its line in the step (or end it unable to stop
    /// before the line at its decel): the light and the turn test are not
    /// known behind a room refusal.
    Reach,
    /// `k = 1`, or no row for the car.
    NoRow,
    /// After the flip B\* or a car ahead of it on the exit lane may be
    /// "stopped" on a later small step (it slows again, it is not stepped
    /// yet, it is bound without a record), or the chain ahead is not
    /// readable: the walk could stop at it.
    Ahead,
    /// The room after the flip is not above needed: stock counts a moving
    /// car by its footprint wherever it is, so `U − occ − Σ footprints`
    /// (B\* and every car ahead) must exceed `needed` (Q19 §6 "a flip is
    /// not admission"; the departures are not covered).
    Room,
}

/// Guards.
pub const GUARDS: usize = 7;
/// Their names.
pub const GUARD_NAMES: [&str; GUARDS] = [
    "B* not found",
    "B*'s row another entry",
    "moving cars before B*",
    "may reach its line",
    "k = 1 or no row",
    "B* or a car ahead may stop",
    "room after the flip <= needed",
];

/// Agent `+0x170`: the rear offset exitClear subtracts (Q19 §1.3).
pub const REAR: u32 = 0x170;

/// A speed above this (m/dt) is "not stopped" for the flip (stock's 10,
/// plus a margin for the travel-to-speed division: late is safe).
pub const FLIP_V: f32 = 10.01;

/// What the rule decides for a line-bound car with a record.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Plan {
    /// Released with this.
    Release(super::Release, Flip),
    /// B\* does not flip.
    NoFlip(NoFlip),
    /// B\* flips in the last small step.
    Beyond(Flip),
    /// A guard refused (after the flip).
    Guard(Guard),
}

/// Speeds of a travel record: the first small step `n` (1-based) whose
/// travel `s(n) - s(n-1)` over `hp` is above [`FLIP_V`]; `s` holds `s(1..)`
/// (`s[n-1]` = `s(n)`), `n` up to `k`.
fn first_fast(s: &[f32], k: u32, hp: f32) -> Option<u32> {
    let mut prev = 0.0f32;
    for (n, &x) in (1u32..=k).zip(s) {
        if (x - prev) / hp > FLIP_V {
            return Some(n);
        }
        prev = x;
    }
    None
}

impl super::Micro<'_> {
    /// §36.56: the rule for X (a line-bound car with the record `r` of this
    /// sub-step `stamp`; `i` its inputs, `k > 1`). Never writes.
    #[allow(clippy::too_many_arguments, clippy::neg_cmp_op_on_partial_ord)]
    pub fn unblock_plan(
        &self,
        m: &impl super::Mem,
        veh: u32,
        r: &Rec,
        stamp: u32,
        i: &super::Inputs,
        mode: u32,
        rules: u32,
    ) -> Plan {
        use super::{
            LANE_HELPED, LANE_K_SHIFT, LANE_STARTED, MAX_IDX, MAX_K, T_ENTRY, T_GEN, T_LANE,
            T_PATH, T_VBAR, VBAR_NONE, f,
        };
        let rd = |a: u32| m.rd(a);
        let k = i.k.clamp(1, MAX_K);
        let h = i.h;
        let hp = h / k as f32;
        // B*'s identity: the agent map's agent for its transIdx.
        if !crate::delay_count::plausible(r.bstar)
            || crate::lookahead::find_agent(&rd, veh, r.bid) != Ok(r.bstar)
        {
            return Plan::Guard(Guard::Identity);
        }
        if !(r.occ <= 0.0) {
            return Plan::Guard(Guard::Occ);
        }
        let b = r.bstar;
        let flags = rd(b.wrapping_add(f::FLAGS));
        let v_bits = rd(b.wrapping_add(f::V));
        let row = self
            .track
            .rows
            .get(r.bid as usize)
            .filter(|_| r.bid < MAX_IDX);
        let ran = row.filter(|w| {
            w[T_ENTRY].load(Ordering::Relaxed) != 0 && w[T_GEN].load(Ordering::Relaxed) == stamp
        });
        if let Some(w) = ran
            && w[T_ENTRY].load(Ordering::Relaxed) != r.bentry
        {
            return Plan::Guard(Guard::RowEntry);
        }
        let lw = ran.map_or(0, |w| w[T_LANE].load(Ordering::Relaxed));
        let helped = lw & LANE_HELPED != 0;
        // The travel record of a row of this sub-step with this k: s(1..k)
        // (s(k) = h·v̄ when R2 ran).
        let rec_path = ran.and_then(|w| {
            if (lw >> LANE_K_SHIFT) & 0xFF != k {
                return None;
            }
            let mut s = [0.0f32; MAX_K as usize];
            for (d, x) in s.iter_mut().zip(&w[T_PATH..]).take(k as usize - 1) {
                *d = f32::from_bits(x.load(Ordering::Relaxed));
            }
            let vb = w[T_VBAR].load(Ordering::Relaxed);
            s[k as usize - 1] = if vb == VBAR_NONE {
                s[k as usize - 2]
            } else {
                h * f32::from_bits(vb)
            };
            s.iter().all(|x| x.is_finite() && *x >= 0.0).then_some(s)
        });
        let as_path = |s: &[f32; MAX_K as usize]| {
            let mut p = [0.0f32; MAX_K as usize];
            p[1..].copy_from_slice(&s[..MAX_K as usize - 1]);
            p
        };
        let bit0 = flags & f::BIT_STOP != 0;
        let (n, kind, path) = if !bit0 && !helped {
            (1, Flip::FreeA, None)
        } else if ran.is_some() {
            if let Some(s) = rec_path {
                let kind = if lw & LANE_STARTED != 0 {
                    Flip::Started
                } else {
                    Flip::Helped
                };
                match first_fast(&s, k, hp) {
                    Some(n) => (n, kind, Some(as_path(&s))),
                    None if !bit0 => (k, kind, Some(as_path(&s))),
                    None => return Plan::NoFlip(NoFlip::StoppedRan),
                }
            } else {
                let vb = ran.map_or(VBAR_NONE, |w| w[T_VBAR].load(Ordering::Relaxed));
                let v1 = f32::from_bits(vb);
                if (vb != VBAR_NONE && v1 > FLIP_V) || !bit0 {
                    (k, Flip::Coarse, None)
                } else {
                    return Plan::NoFlip(NoFlip::StoppedRan);
                }
            }
        } else if v_bits & 0x7FFF_FFFF == 0
            && flags & (f::BIT_STOP | f::BIT_LEADER) == f::BIT_STOP | f::BIT_LEADER
        {
            match self.bstar_start(m, veh, b, r.bid, stamp, k, h, mode, rules) {
                Some((s, pred)) => {
                    let kind = if pred {
                        Flip::StartPred
                    } else {
                        Flip::StartRow
                    };
                    match first_fast(&s, k, hp) {
                        Some(n) => (n, kind, Some(as_path(&s))),
                        None => return Plan::NoFlip(NoFlip::NotStarted),
                    }
                }
                None => return Plan::NoFlip(NoFlip::NotStarted),
            }
        } else if mode == super::MODE_ON
            && matches!(
                super::select(flags, v_bits, rd(b.wrapping_add(f::GAP))),
                super::Select::Bind(_) | super::Select::LaneChange
            )
        {
            return Plan::NoFlip(NoFlip::HelpedLater);
        } else {
            // The game steps it: 0x71db30 with A's target and brake, the snap.
            use super::predict::{p, speed_update};
            let rf = |o: u32| f32::from_bits(rd(b.wrapping_add(o)));
            let v1 = speed_update(
                f32::from_bits(v_bits),
                rf(p::TGT),
                rf(p::BRAKE),
                rf(f::ACCEL),
                h,
            );
            let v1 = if v1 <= 0.5 { 0.0 } else { v1 };
            if v1 > FLIP_V {
                (k, Flip::Replica, None)
            } else {
                return Plan::NoFlip(NoFlip::StoppedReplica);
            }
        };
        // Round late: the fine step's walk sees the flip of small step n on
        // small step n + 1 (0-based index n).
        if n >= k {
            return Plan::Beyond(kind);
        }
        // B* must stay "not stopped" from its flip on: bit 0 clear (C never
        // sets it, Q19 §4; the hand-off only clears it), or its record
        // faster than 10 on every small step from n on.
        // The walk of 1-based small step j + 1 sees the end of small step j:
        // faster than 10 at the ends of small steps n .. k - 1.
        if bit0
            && !path
                .is_some_and(|p| (n..k).all(|j| (p[j as usize] - p[j as usize - 1]) / hp > FLIP_V))
        {
            return Plan::Guard(Guard::Ahead);
        }
        // The room after the flip, as stock's scan then counts it.
        if let Err(g) = self.room_after(m, veh, r, b, stamp, k, hp, n) {
            return Plan::Guard(g);
        }
        // The guard: free from the release, the car must end the step short
        // of its line by at least its braking distance at decel plus G.
        let mut fr = *i;
        fr.release = Some(super::Release {
            from: n,
            gap0: 0.0,
            path: [0.0; MAX_K as usize],
            free: true,
        });
        let o = super::run(&fr);
        let s_end = i.own.map_or(o.s, |w| w.upper(o.s));
        let d_end = i.gap - s_end;
        let stop = ((i.inv_d * o.v) * o.v) * 0.5 + i.g;
        if !(d_end >= stop) {
            return Plan::Guard(Guard::Reach);
        }
        // B* as the leader: its rear at the line plus the room behind it
        // (the box path taken as 0), as a gap (less G), never nearer than
        // the line.
        let extra = r.room - i.g;
        let gap0 = i.gap + if extra > 0.0 { extra } else { 0.0 };
        Plan::Release(
            super::Release {
                from: n,
                gap0,
                path: path.unwrap_or([0.0; MAX_K as usize]),
                free: false,
            },
            kind,
        )
    }

    /// §36.56: the room the walk finds once B\* is moving, as stock's scan
    /// counts it (SPEC_INFRAME_ADMIT §1.5 [V]): the exit lane's vector M
    /// (`[veh+0x110] + link·0x38 + 0x18 + dir·0x10`, §36.15.1 [V], from
    /// B\*'s leg `+0x9c`), read now; B\*'s entry must still be in it with its
    /// `transIdx`; no matching car behind B\* (one that arrived since the
    /// walk); every matching car ahead of B\* (`[begin, B*)`, the entries the
    /// scan visits after B\*) must be "not stopped" on every small step from
    /// `n` on (bit 0 clear, or its record of this sub-step faster than 10
    /// at the ends of small steps `n .. k-1`); then the room `U − occ −
    /// footprint(B*) − Σ footprint(ahead)` must exceed `needed`, with a
    /// footprint `L − rear + G` (`+0x16c`, `+0x170`, `[veh+0x2a4]`). A car
    /// matches when either
    /// of its lane bytes `+0x1d2` / `+0x1d0` is one of B\*'s (a superset of
    /// stock's "the exit lane": more footprints, a smaller room).
    #[allow(clippy::too_many_arguments, clippy::neg_cmp_op_on_partial_ord)]
    fn room_after(
        &self,
        m: &impl super::Mem,
        veh: u32,
        r: &Rec,
        b: u32,
        stamp: u32,
        k: u32,
        hp: f32,
        n: u32,
    ) -> Result<(), Guard> {
        use super::{LANE_K_SHIFT, MAX_IDX, T_ENTRY, T_GEN, T_LANE, T_PATH, f};
        use crate::delay_count::plausible;
        use crate::substep_probe::{DIR_STRIDE, ENTRY_BYTES, LINKS, MAX_ENTRIES};
        let rd = |a: u32| m.rd(a);
        let rf = |a: u32, o: u32| f32::from_bits(rd(a.wrapping_add(o)));
        let g = f32::from_bits(rd(veh.wrapping_add(f::VEH_G)));
        let fp = |a: u32| (rf(a, f::LEN) - rf(a, REAR)) + g;
        let lanes = |a: u32| {
            let w = rd(a.wrapping_add(f::LANES));
            ((w >> 16) & 0xFF, w & 0xFF)
        };
        let (bl0, bl1) = lanes(b);
        let matches = |a: u32| {
            let (l0, l1) = lanes(a);
            l0 == bl0 || l0 == bl1 || l1 == bl0 || l1 == bl1
        };
        // M, read now.
        let leg = rd(b.wrapping_add(f::LEG)) as u16 as i16;
        if leg < 0 {
            return Err(Guard::Ahead);
        }
        let (link, dir) = (leg as u32 >> 1, leg as u32 & 1);
        let arr = veh.wrapping_add(LINKS.array_off);
        let (b0, e0) = (rd(arr), rd(arr.wrapping_add(4)));
        if !plausible(b0) || e0 < b0 || link >= (e0 - b0) / LINKS.stride {
            return Err(Guard::Ahead);
        }
        let vec = b0 + link * LINKS.stride + LINKS.vec_off + dir * DIR_STRIDE;
        let (begin, end) = (rd(vec), rd(vec.wrapping_add(4)));
        if !plausible(begin)
            || end < begin
            || !(end - begin).is_multiple_of(ENTRY_BYTES)
            || (end - begin) / ENTRY_BYTES > MAX_ENTRIES
            || r.bentry < begin
            || r.bentry >= end
            || !(r.bentry - begin).is_multiple_of(ENTRY_BYTES)
            || rd(r.bentry.wrapping_add(f::TI)) != r.bid
        {
            return Err(Guard::Ahead);
        }
        // An entry's car if it matches B*'s lanes (`Ok(None)`: a dead entry
        // or another lane).
        let car_of = |e: u32| -> Result<Option<(u32, u32)>, Guard> {
            let ti = rd(e.wrapping_add(f::TI));
            if ti as i32 == -1 {
                return Ok(None);
            }
            let a = crate::lookahead::find_agent(&rd, veh, ti).map_err(|_| Guard::Ahead)?;
            if !plausible(a) {
                return Err(Guard::Ahead);
            }
            Ok(matches(a).then_some((a, ti)))
        };
        // Behind B*: nothing that matches (it would count, or stop the scan).
        let mut e = r.bentry + ENTRY_BYTES;
        while e < end {
            if car_of(e)?.is_some() {
                return Err(Guard::Ahead);
            }
            e += ENTRY_BYTES;
        }
        // Ahead of B*: every matching car not stopped from n on.
        let fast = |ti: u32| {
            let Some(row) = self.track.rows.get(ti as usize).filter(|_| ti < MAX_IDX) else {
                return false;
            };
            let lw = row[T_LANE].load(Ordering::Relaxed);
            if row[T_ENTRY].load(Ordering::Relaxed) == 0
                || row[T_GEN].load(Ordering::Relaxed) != stamp
                || (lw >> LANE_K_SHIFT) & 0xFF != k
            {
                return false;
            }
            let mut p = [0.0f32; super::MAX_K as usize];
            for (d, w) in p[1..k as usize].iter_mut().zip(&row[T_PATH..]) {
                *d = f32::from_bits(w.load(Ordering::Relaxed));
            }
            (n..k).all(|j| (p[j as usize] - p[j as usize - 1]) / hp > FLIP_V)
        };
        let mut sum = r.occ + fp(b);
        let mut e = begin;
        while e < r.bentry {
            if let Some((a, ti)) = car_of(e)? {
                let free = rd(a.wrapping_add(f::FLAGS)) & f::BIT_STOP == 0;
                if !free && !fast(ti) {
                    return Err(Guard::Ahead);
                }
                sum += fp(a);
            }
            e += ENTRY_BYTES;
        }
        let room = r.u - sum;
        if room > r.needed {
            Ok(())
        } else {
            Err(Guard::Room)
        }
    }

    /// §36.56: a standing follower B\* whose C has not run: would the
    /// standing start start it (start on, the micro step on), on its
    /// leader's row of this sub-step or (`startpredict`) its prediction?
    /// `Some((s(1..k), predicted))`, `None` when not.
    #[allow(clippy::too_many_arguments, clippy::neg_cmp_op_on_partial_ord)]
    fn bstar_start(
        &self,
        m: &impl super::Mem,
        veh: u32,
        b: u32,
        bid: u32,
        stamp: u32,
        k: u32,
        h: f32,
        mode: u32,
        rules: u32,
    ) -> Option<([f32; super::MAX_K as usize], bool)> {
        use super::{
            Bind, MODE_ON, RULE_STARTPRED, START_ON, StartWhy, f, handoff, predict, run,
            start_exclusion,
        };
        if mode != MODE_ON || self.state.start.load(Ordering::Relaxed) != START_ON {
            return None;
        }
        let rd = |a: u32| m.rd(a);
        let rf = |o: u32| f32::from_bits(rd(b.wrapping_add(o)));
        let flags = rd(b.wrapping_add(f::FLAGS));
        if start_exclusion(flags).is_some() || rf(f::LINE) < f32::MAX || !(rf(f::STUCK) > h) {
            return None;
        }
        // Its trip record (vmax): [[veh+0xc]+0x14] + transIdx·0x5c.
        let hf = crate::horizon::FACTS;
        let trips = rd(veh.wrapping_add(hf.veh_trips));
        if !crate::delay_count::plausible(trips) {
            return None;
        }
        let base = rd(trips.wrapping_add(hf.trips_base));
        let rec = base.wrapping_add(bid.wrapping_mul(hf.rec_stride));
        if !crate::delay_count::plausible(base) || !crate::delay_count::plausible(rec) {
            return None;
        }
        let (path, pred) = match self.leader_path(m, b, stamp, k, h) {
            Ok((p, _)) => (p, false),
            Err(w) => {
                let l = rd(b.wrapping_add(f::LEADER));
                if !(matches!(w, StartWhy::Stale | StartWhy::Missing)
                    && (l as i32) >= 0
                    && rules & RULE_STARTPRED != 0)
                {
                    return None;
                }
                match predict::predict(&rd, veh, b, l, h, k) {
                    Ok(x) if x.travel > 0.0 => (x.path, true),
                    _ => return None,
                }
            }
        };
        let mut i = Self::inputs(m, veh, b, rec, Bind::Leader, k);
        i.use_path = true;
        i.path = path;
        i.hold = Some(match self.saved_hold(m, b, bid, rec) {
            Some(Some(g)) => g,
            _ => i.gap,
        });
        let o = run(&i);
        if o.first_move == 0 || handoff(h, &o).kind == super::Kind::GameSnaps {
            return None;
        }
        Some((o.trace, pred))
    }
}

/// `1` while the arc stub is installed (the three sites patched); the
/// micro step refuses `unblock` without it. Cleared at drain.
pub static SITE: AtomicU32 = AtomicU32::new(0);

/// `true` while the arc sites are live.
#[must_use]
pub fn site_live() -> bool {
    SITE.load(Ordering::Acquire) != 0
}

/// The `micro_step unblock` line body (per game hour and whole run).
pub struct UnblockLine<'a>(pub &'a super::MicroSnapshot);

impl core::fmt::Display for UnblockLine<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        use super::{
            C_UB_AT, C_UB_BEYOND, C_UB_BWALL, C_UB_FLIP, C_UB_FOLLOW, C_UB_GUARD, C_UB_NOFLIP,
            C_UB_NOREC, C_UB_REC, C_UB_RELEASED, C_UB_W, MAX_K,
        };
        let g = |i: usize| self.0.get(i);
        let w = |i: usize| self.0.get(C_UB_W + i);
        write!(
            f,
            "walk 0x730051 calls {}: refused {} (behind a stopped B* {}: stored {}, not stored {}, room not usable {}, other A {}; no stopped B* (box block or moving room) {}), accepted behind B* {}, two B* in a call {}; 0x733ada line-bound with a record {}, without {}; B* flips:",
            w(W_CALLS),
            w(W_REFUSED),
            w(W_BSTAR),
            w(W_STORED),
            w(W_FULL),
            w(W_BAD_ROOM),
            w(W_OTHER_A),
            w(W_NO_B),
            w(W_ACCEPT_B),
            w(W_TWICE),
            g(C_UB_REC),
            g(C_UB_NOREC),
        )?;
        for (n, name) in FLIP_NAMES.iter().enumerate() {
            let sep = if n == 0 { " " } else { ", " };
            write!(f, "{sep}{name} {}", g(C_UB_FLIP + n))?;
        }
        f.write_str("; no flip:")?;
        for (n, name) in NOFLIP_NAMES.iter().enumerate() {
            let sep = if n == 0 { " " } else { ", " };
            write!(f, "{sep}{name} {}", g(C_UB_NOFLIP + n))?;
        }
        f.write_str("; release at small step 2..12 [")?;
        for n in 0..MAX_K as usize - 1 {
            let sep = if n == 0 { "" } else { " " };
            write!(f, "{sep}{}", g(C_UB_AT + n))?;
        }
        write!(f, "], beyond the step {}; guards:", g(C_UB_BEYOND))?;
        for (n, name) in GUARD_NAMES.iter().enumerate() {
            let sep = if n == 0 { " " } else { ", " };
            write!(f, "{sep}{name} {}", g(C_UB_GUARD + n))?;
        }
        write!(
            f,
            "; released {} (followed B* {}, B*'s travel unknown: a wall {}); refused again behind the same B* after a release {}",
            g(C_UB_RELEASED),
            g(C_UB_FOLLOW),
            g(C_UB_BWALL),
            w(W_AGAIN),
        )
    }
}
