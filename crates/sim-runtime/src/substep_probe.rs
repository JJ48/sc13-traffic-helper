//! §36.32 Instruments of the car sub-step `0x736080`: count and time only.
//!
//! **Frozen-car census** ([`CAR_STEP_FROZEN_COUNT_ENV`]`=1`). The two
//! integrator call sites of the sub-step, #12 `0x736381` (links) and #13
//! `0x736406` (boxes), both `0x7339e0(linkRec, link, dir, vec)`, `ret 0x10`
//! (§36.15.2), get a stub that calls the original for real and then hands
//! the call's `this` and its four stack arguments to a Rust body. The body
//! checks that `vec` is the direction vector of that link (or box) in the
//! container layout of §36.15.1, reads the vector through the fail-closed
//! reader and counts its 20-byte entries (§36.15.1): live entries
//! (`transIdx != -1`) and live entries that moved in this call (`+4 != +0`,
//! bitwise: the integrator only steps entries with `+0 == +4` and writes
//! `+4`, §36.15.3). It writes nothing to the game.
//!
//! **Buckets.** The slot-37 stub knows which sub-step of a cartraffic frame
//! is running and stores it in [`BUCKET`] before each one: the first piece
//! of a split plan, and a pass-through frame of at most one engine step,
//! are [`Bucket::First`]; the later pieces of a split plan are
//! [`Bucket::Later`]; a pass-through frame of `dt > 0.1` (the engine runs
//! its own loop, whose sub-steps the stub cannot tell apart) is
//! [`Bucket::Unknown`]. Outside a cartraffic frame the bucket is
//! [`Bucket::Outside`] and the body only counts the call.
//!
//! **Two sub-steps in a row.** Per kind (links, boxes) two bit tables of
//! [`TABLE_LINKS`] links × 2 directions: at the start of each first or
//! later sub-step the tables swap and the new one is cleared; a direction
//! with live cars and no move sets its bit. On a later sub-step a direction
//! with no move whose bit is set in the other table (the previous sub-step
//! of the same frame) counts as "still twice". Links at or above the table
//! size are counted apart ("beyond the table").
//!
//! **Part timing** ([`CAR_STEP_PART_TIME_ENV`]`=1`). Every row of
//! [`crate::profiles::CAR_SUBSTEP_SITES`] gets a timed stub: `rdtsc`, the
//! original called for real with its arguments re-pushed (`ecx` untouched,
//! the row's cleanup), `rdtsc`, and the 32-bit difference added to a
//! per-site, per-bucket cell of two 32-bit words with carry (`add` /
//! `adc 0`) plus a call count (`inc`). On #19 with the §36.17 cull counter
//! one stub does both jobs; on #12 / #13 with the census the census stub
//! is also timed. The slot-37 stub times the whole sub-step `0x736080`
//! with `rdtsc` per bucket (the whole original on a pass-through frame), so
//! a line can give "inside the sites" against "the rest of the body". The
//! cells are taken once per frame and folded through
//! [`crate::car_step::add64`] like the census cells. Ticks become µs with
//! two `rdtsc` / `QueryPerformanceCounter` pairs: one at arm, one at each
//! line ([`ticks_per_us`]).
//!
//! **Counting.** The body adds to plain `u32` cells (main thread only:
//! the sub-step runs on the main thread). The slot-37 stub takes the cells
//! once per frame ([`CensusCells::take`]) and folds them into 64-bit
//! counters ([`ProbeStats::record_frame`], one [`crate::car_step::add64`]
//! per non-zero cell, never inlined).
//!
//! Everything here except [`live`] is portable and allocation-free.

use core::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use crate::car_step::{CarStepPlan, PassReason, PlanKind, add64, engine_steps};
use crate::memory::{EngineMemory, EngineMemoryExt};

/// Environment variable (§36.32): `1` counts, at the two integrator sites,
/// the cars and link directions that did not move; `0` or unset = off.
/// Needs `SC13_CAR_STEP_SPLIT` or `SC13_CAR_STEP_MAX`; not valid with
/// `SC13_CAR_STEP_EXTRA`.
pub const CAR_STEP_FROZEN_COUNT_ENV: &str = "SC13_CAR_STEP_FROZEN_COUNT";
/// Environment variable (§36.32): `1` times every redirectable call of the
/// sub-step (the 14 rows of [`crate::profiles::CAR_SUBSTEP_SITES`]) and the
/// whole sub-step per bucket; `0` or unset = off. Needs
/// `SC13_CAR_STEP_SPLIT` or `SC13_CAR_STEP_MAX`; not valid with
/// `SC13_CAR_STEP_EXTRA`.
pub const CAR_STEP_PART_TIME_ENV: &str = "SC13_CAR_STEP_PART_TIME";

// ---------------------------------------------------------------------------
// Buckets.

/// Which sub-step of a cartraffic frame is running.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Bucket {
    /// The first piece of a split plan, or a pass-through frame of one
    /// engine step (`0 < dt <= 0.1`).
    First = 0,
    /// A later piece of the same split plan.
    Later = 1,
    /// A pass-through frame of more than one engine step (`dt > 0.1`, or a
    /// `dt` the engine does not step): the engine's own loop.
    Unknown = 2,
    /// Not inside a cartraffic sub-step the stub runs or planned (another
    /// vehicle instance, the kill switch, a disarmed hook): not counted in
    /// any bucket.
    Outside = 3,
}

/// Number of counted buckets (`First`, `Later`, `Unknown`).
pub const BUCKETS: usize = 3;

impl Bucket {
    /// The counted buckets, by index.
    pub const ALL: [Self; BUCKETS] = [Self::First, Self::Later, Self::Unknown];

    /// Log name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::First => "first",
            Self::Later => "later",
            Self::Unknown => "unknown",
            Self::Outside => "outside",
        }
    }

    /// Piece `i` (from 0) of a split plan.
    #[must_use]
    pub const fn of_piece(i: u32) -> Self {
        if i == 0 { Self::First } else { Self::Later }
    }

    /// A pass-through frame of `dt`: one engine step is the first (and
    /// only) sub-step; anything else is the engine's own loop.
    #[must_use]
    pub fn of_pass(dt: f32) -> Self {
        if engine_steps(dt) == 1 {
            Self::First
        } else {
            Self::Unknown
        }
    }

    /// The bucket a raw [`BUCKET`] value names (`None` for `Outside` or a
    /// bad value).
    #[must_use]
    pub const fn counted(v: u32) -> Option<Self> {
        match v {
            0 => Some(Self::First),
            1 => Some(Self::Later),
            2 => Some(Self::Unknown),
            _ => None,
        }
    }
}

/// The bucket of the sub-step now running (a [`Bucket`] as `u32`): set by
/// the slot-37 stub before each cartraffic sub-step, [`Bucket::Outside`]
/// otherwise (main thread only).
pub static BUCKET: AtomicU32 = AtomicU32::new(Bucket::Outside as u32);

/// Sets [`BUCKET`].
#[inline]
pub fn set_bucket(b: Bucket) {
    BUCKET.store(b as u32, Ordering::Relaxed);
}

// ---------------------------------------------------------------------------
// The census of one integrator call.

/// Where a direction's car vector lives (§36.15.1 [V]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VecLayout {
    /// `this + array_off`: the container's `{begin, end}`.
    pub array_off: u32,
    /// Record stride.
    pub stride: u32,
    /// Offset of the direction-0 vector `{begin, end}` in the record.
    pub vec_off: u32,
}

/// Distance between the direction-0 and direction-1 vectors of a record
/// (§36.15.1 [V]: links `+0x18` / `+0x28`, boxes `+0` / `+0x10`).
pub const DIR_STRIDE: u32 = 0x10;
/// Bytes of one car entry (§36.15.1 [V]).
pub const ENTRY_BYTES: u32 = 20;
/// Links: `[this+0x110]` / `[this+0x114]`, stride `0x38`, direction 0 at
/// `+0x18` (§36.15.1 [V]).
pub const LINKS: VecLayout = VecLayout {
    array_off: 0x110,
    stride: 0x38,
    vec_off: 0x18,
};
/// Boxes: `[this+0x22c]` / `[this+0x230]`, stride `0x40`, direction 0 at
/// `+0` (§36.15.1 [V]).
pub const BOXES: VecLayout = VecLayout {
    array_off: 0x22c,
    stride: 0x40,
    vec_off: 0,
};
/// A vector longer than this is refused (implausible).
pub const MAX_ENTRIES: u32 = 1 << 16;
/// Entries per fail-closed read.
const CHUNK: usize = 32;

/// Why a call's vector was not counted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refusal {
    /// The arguments or the container do not have the §36.15.1 shape:
    /// `dir > 1`, the link index not below the container's count, `vec`
    /// not the direction vector of that record, or a vector with `end <
    /// begin`, a size that is not a multiple of 20 or more than
    /// [`MAX_ENTRIES`] entries.
    Shape,
    /// A read the fail-closed reader refused.
    Read,
}

/// The counts of one vector.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VecCount {
    /// Entries with `transIdx != -1`.
    pub live: u32,
    /// Of those, entries with `+4 != +0` (bitwise).
    pub moved: u32,
    /// Of those, entries with `+4 != +0` or `+0xc != +8` (position or lane
    /// not yet committed; §36.33 uses it).
    pub changed: u32,
    /// The vector's `begin`.
    pub begin: u32,
    /// The vector's `end`.
    pub end: u32,
}

/// Counts the car vector of one integrator call `0x7339e0(_, link, dir,
/// vec)` with `this` (§36.15.1 layout `l`), after the call. Reads only;
/// every read is fail-closed (one checked read of the container's `{begin,
/// end}`, one of the vector's, and one per [`CHUNK`] entries).
///
/// # Errors
/// [`Refusal::Shape`] or [`Refusal::Read`]; nothing is counted then.
pub fn census_vector(
    mem: &(impl EngineMemory + ?Sized),
    l: &VecLayout,
    this: u32,
    link: u32,
    dir: u32,
    vec: u32,
) -> Result<VecCount, Refusal> {
    if dir > 1 {
        return Err(Refusal::Shape);
    }
    let arr = this.checked_add(l.array_off).ok_or(Refusal::Read)?;
    let mut be = [0u32; 2];
    if !mem.read_slice(arr, &mut be) {
        return Err(Refusal::Read);
    }
    let [b0, e0] = be;
    if e0 < b0 || l.stride == 0 {
        return Err(Refusal::Shape);
    }
    if link >= (e0 - b0) / l.stride {
        return Err(Refusal::Shape);
    }
    // `link < count`, so `link · stride < e0 - b0` and the sum stays below
    // `e0 + vec_off + DIR_STRIDE`; checked anyway.
    let expected = link
        .checked_mul(l.stride)
        .and_then(|o| b0.checked_add(o))
        .and_then(|a| a.checked_add(l.vec_off))
        .and_then(|a| a.checked_add(dir * DIR_STRIDE))
        .ok_or(Refusal::Shape)?;
    if vec != expected {
        return Err(Refusal::Shape);
    }
    if !mem.read_slice(vec, &mut be) {
        return Err(Refusal::Read);
    }
    let [b, e] = be;
    if e < b || (e - b) % ENTRY_BYTES != 0 {
        return Err(Refusal::Shape);
    }
    let n = (e - b) / ENTRY_BYTES;
    if n > MAX_ENTRIES {
        return Err(Refusal::Shape);
    }
    let mut c = VecCount {
        begin: b,
        end: e,
        ..VecCount::default()
    };
    let mut buf = [[0u32; 5]; CHUNK];
    let mut done = 0u32;
    while done < n {
        let take = (n - done).min(CHUNK as u32);
        let Some(chunk) = buf.get_mut(..take as usize) else {
            return Err(Refusal::Read);
        };
        // `done · 20 <= MAX_ENTRIES · 20`, no overflow.
        let at = b.checked_add(done * ENTRY_BYTES).ok_or(Refusal::Read)?;
        if !mem.read_slice(at, chunk) {
            return Err(Refusal::Read);
        }
        for x in chunk.iter() {
            // `+0x10` transIdx; `-1` marks a removed entry.
            if x[4] != u32::MAX {
                c.live += 1;
                if x[0] != x[1] {
                    c.moved += 1;
                }
                if x[0] != x[1] || x[2] != x[3] {
                    c.changed += 1;
                }
            }
        }
        done += take;
    }
    Ok(c)
}

// ---------------------------------------------------------------------------
// §36.35 The per-frame container window and the raw walk.

/// Environment variable (§36.35): how the census and two-rate stepping walk
/// a car vector: `fast` (default: the per-frame container window and raw
/// reads) or `checked` (every read through the fail-closed reader, as
/// before §36.35; for one comparison run). Valid only with
/// [`CAR_STEP_FROZEN_COUNT_ENV`]`=1` or two-rate stepping.
pub const CAR_STEP_WALK_ENV: &str = "SC13_CAR_STEP_WALK";

/// [`WALK`]: the fast walk (the default).
pub const WALK_FAST: u32 = 0;
/// [`WALK`]: every walk through the fail-closed reader.
pub const WALK_CHECKED: u32 = 1;

/// The installed walk ([`WALK_FAST`] or [`WALK_CHECKED`]; set at install,
/// back to fast at drain; main thread reads it once per walk).
pub static WALK: AtomicU32 = AtomicU32::new(WALK_FAST);

/// The walk's name for the install lines.
#[must_use]
pub const fn walk_name(walk: u32) -> &'static str {
    if walk == WALK_CHECKED {
        "walk checked"
    } else {
        "walk fast"
    }
}

/// The lowest address the fail-closed reader accepts (page 0 and the
/// 64 KiB null region are refused, [`crate::memory`]).
pub const MIN_ADDR: u32 = 0x1_0000;

/// The most records a container window accepts (`2^17`: 4 times the
/// two-rate table of 32,768 links; a city has a few thousand links, so a
/// larger count is a misread container). A larger count leaves the window
/// invalid: every walk of the frame takes the checked path, which has no
/// such limit, so no count changes.
pub const MAX_RECORDS: u32 = 1 << 17;

// The vector words of every direction lie inside its record, so a record
// inside the validated array has its `{begin, end}` inside it too.
const _: () = assert!(LINKS.vec_off + DIR_STRIDE + 8 <= LINKS.stride);
const _: () = assert!(BOXES.vec_off + DIR_STRIDE + 8 <= BOXES.stride);
// `MAX_ENTRIES · 20` fits in 32 bits (the walk's end address).
const _: () = assert!(MAX_ENTRIES as u64 * ENTRY_BYTES as u64 <= u32::MAX as u64);

/// Window state: not validated this frame.
const VW_EMPTY: u32 = 0;
/// Window state: validated for `this` and the noted container words.
const VW_OK: u32 = 1;
/// Window state: the validation failed for `this` this frame (every walk
/// of `this` takes the checked path until the next frame).
const VW_FAILED: u32 = 2;

/// A validated container: its `begin` and record count.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Win {
    /// `[this + array_off]`.
    pub base: u32,
    /// `([this + array_off + 4] − base) / stride`.
    pub count: u32,
}

/// The per-frame window over one container (links or boxes) of the
/// cartraffic object (main thread only; plain loads and stores).
///
/// [`Self::refresh`] (the slow path, about once per cartraffic frame)
/// reads `{begin, end}` at `this + array_off` through the fail-closed
/// reader and keeps them if `begin >= 64 KiB`, `end >= begin`, the size is
/// a whole number of records, the count is at most [`MAX_RECORDS`] and the
/// whole array is readable (`readable(begin, size) == size`). The hot path
/// ([`Self::get`]) then reads the two container words raw (`this` is the
/// callee's `this`, whose container the sub-step body has just looped over
/// to make this call; the refresh read them through the checked reader in
/// this frame) and compares them with the kept ones. A change refreshes
/// once; a failed refresh leaves the window failed for `this` until the
/// next frame (no refresh per call, no raw read of a `this` the checked
/// reader refused). Invalidated at each cartraffic frame begin (the slot-37
/// stub), at install and at drain.
#[derive(Debug, Default)]
pub struct VecWindow {
    state: AtomicU32,
    this: AtomicU32,
    base: AtomicU32,
    end: AtomicU32,
    count: AtomicU32,
    refreshes: AtomicU32,
}

impl VecWindow {
    /// Empty.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            state: AtomicU32::new(VW_EMPTY),
            this: AtomicU32::new(0),
            base: AtomicU32::new(0),
            end: AtomicU32::new(0),
            count: AtomicU32::new(0),
            refreshes: AtomicU32::new(0),
        }
    }

    /// Empty (each cartraffic frame begin, install, drain).
    pub fn invalidate(&self) {
        self.state.store(VW_EMPTY, Ordering::Relaxed);
    }

    /// Refreshes made since the window was created or [`Self::take_refreshes`]
    /// (tests; not in any line).
    pub fn take_refreshes(&self) -> u32 {
        self.refreshes.swap(0, Ordering::Relaxed)
    }

    /// `(state, base, count)` (tests).
    #[must_use]
    pub fn peek(&self) -> (u32, u32, u32) {
        (
            self.state.load(Ordering::Relaxed),
            self.base.load(Ordering::Relaxed),
            self.count.load(Ordering::Relaxed),
        )
    }

    /// The slow path: validates the container of layout `l` of `this`
    /// through the fail-closed reader `mem` (`readable(addr, len)` = the
    /// bytes readable from `addr`, capped at `len`). Returns the window if
    /// it holds.
    pub fn refresh(
        &self,
        mem: &(impl EngineMemory + ?Sized),
        readable: &impl Fn(u32, u32) -> u32,
        l: &VecLayout,
        this: u32,
    ) -> Option<Win> {
        self.refreshes.store(
            self.refreshes.load(Ordering::Relaxed).wrapping_add(1),
            Ordering::Relaxed,
        );
        let mut be = [0u32; 2];
        let ok = this
            .checked_add(l.array_off)
            .is_some_and(|a| mem.read_slice(a, &mut be));
        let [b, e] = be;
        let size = e.wrapping_sub(b);
        let good = ok
            && l.stride != 0
            && b >= MIN_ADDR
            && e >= b
            && size % l.stride == 0
            && size / l.stride <= MAX_RECORDS
            && (size == 0 || readable(b, size) >= size);
        self.this.store(this, Ordering::Relaxed);
        if !good {
            self.state.store(VW_FAILED, Ordering::Relaxed);
            return None;
        }
        self.base.store(b, Ordering::Relaxed);
        self.end.store(e, Ordering::Relaxed);
        self.count.store(size / l.stride, Ordering::Relaxed);
        self.state.store(VW_OK, Ordering::Relaxed);
        Some(Win {
            base: b,
            count: size / l.stride,
        })
    }

    /// The window for `this`: the hot path when it holds and the two
    /// container words (read raw) are unchanged; else [`Self::refresh`]
    /// once through `slow` (out of line), or `None` if it already failed
    /// for `this` this frame.
    ///
    /// # Safety
    /// `this` must be the callee's `this` of a sub-step call (its container
    /// words are readable: the sub-step body read them to make the call).
    #[inline(always)]
    pub unsafe fn get<R: crate::memory::RawWords + ?Sized>(
        &self,
        raw: &R,
        l: &VecLayout,
        this: u32,
        slow: impl FnOnce() -> Option<Win>,
    ) -> Option<Win> {
        let st = self.state.load(Ordering::Relaxed);
        if st != VW_EMPTY && this == self.this.load(Ordering::Relaxed) {
            if st != VW_OK {
                return None;
            }
            let a = this.wrapping_add(l.array_off);
            // SAFETY: the caller's contract (the container words of the
            // sub-step's `this`; the refresh read them checked this frame).
            let (b, e) = unsafe { (raw.word(a), raw.word(a.wrapping_add(4))) };
            if b == self.base.load(Ordering::Relaxed) && e == self.end.load(Ordering::Relaxed) {
                return Some(Win {
                    base: b,
                    count: self.count.load(Ordering::Relaxed),
                });
            }
        }
        slow()
    }
}

/// The live windows, per kind (links, boxes).
pub static WINDOWS: [VecWindow; KINDS] = [VecWindow::new(), VecWindow::new()];

/// Empties both windows (frame begin, install, drain).
pub fn invalidate_windows() {
    for w in &WINDOWS {
        w.invalidate();
    }
}

/// §36.35.8: the `(link, dir)` whose direction vector object is `vec`
/// in the container `w` of layout `l`: `vec = base + link · stride +
/// vec_off + dir · 0x10` exactly, with `link < count` and `dir <= 1`.
/// Arithmetic only (nothing is read); `None` for any other `vec`.
#[must_use]
pub fn locate(w: Win, l: &VecLayout, vec: u32) -> Option<(u32, u32)> {
    if l.stride == 0 {
        return None;
    }
    let off = vec.checked_sub(w.base)?.checked_sub(l.vec_off)?;
    let link = off / l.stride;
    if link >= w.count {
        return None;
    }
    match off % l.stride {
        0 => Some((link, 0)),
        DIR_STRIDE => Some((link, 1)),
        _ => None,
    }
}

/// What a walk must find out (§36.35: the walk stops as soon as the
/// question is answered; only [`Need::All`] gives every count).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Need {
    /// Every count (`live`, `moved`, `changed`): the census, a coarse
    /// class-mode integrator call (`left` needs `live`).
    All,
    /// `live` only (`moved` and `changed` are 0): the car-following
    /// signature of two-rate (`begin`, `end`, live count).
    Live,
    /// Only whether some live entry has `+4 != +0` or `+0xc != +8`:
    /// `changed` is 1 or 0 (the skip rule after the integrator). Stops at
    /// the first such entry.
    AnyChanged,
    /// Only whether some live entry moved and some did not: `moved` is 1 or
    /// 0, `live = moved + (1 if a live entry did not move)` (a fine
    /// class-mode integrator call). Stops when both are seen.
    MovedAndStill,
}

/// The fast walk (§36.35) of the call `(link, dir, vec)` in the validated
/// window `w` of layout `l`: the same checks in the same order as
/// [`census_vector`] (shape: `dir > 1`, `link >= count`, `vec` not the
/// direction's vector, `end < begin`, a size that is not a multiple of 20
/// or more than [`MAX_ENTRIES`] entries; read: a non-empty vector whose
/// `begin` is below 64 KiB), then the entries read raw, with only the loop
/// bound as a check.
///
/// The one result it cannot give is [`census_vector`]'s `Read` for a
/// non-empty vector in unreadable memory: it reads it. Live that cannot
/// happen: `{begin, end}` are read now from the record, so they name the
/// vector's current buffer, which the game reads in every sub-step
/// (compaction #1, the sort, the pre-pass) and in this very call.
///
/// # Safety
/// `w` must be the window validated this frame for the call's `this`
/// (its records are readable), and every `[begin, end)` of a vector of the
/// container must be readable (the game's own vectors on the main thread
/// between two game calls).
#[inline(always)]
pub unsafe fn walk_fast<R: crate::memory::RawWords + ?Sized>(
    raw: &R,
    w: Win,
    l: &VecLayout,
    link: u32,
    dir: u32,
    vec: u32,
    need: Need,
) -> Result<VecCount, Refusal> {
    if dir > 1 || link >= w.count {
        return Err(Refusal::Shape);
    }
    // `link < count` and `base + count · stride` is the validated end, so
    // nothing wraps.
    let expected = w
        .base
        .wrapping_add(link.wrapping_mul(l.stride))
        .wrapping_add(l.vec_off)
        .wrapping_add(dir * DIR_STRIDE);
    if vec != expected {
        return Err(Refusal::Shape);
    }
    // SAFETY: `vec` and `vec + 4` lie inside record `link` (asserted
    // above for both layouts), inside the validated array.
    let (b, e) = unsafe { (raw.word(vec), raw.word(vec.wrapping_add(4))) };
    if e < b {
        return Err(Refusal::Shape);
    }
    let size = e - b;
    if size % ENTRY_BYTES != 0 || size / ENTRY_BYTES > MAX_ENTRIES {
        return Err(Refusal::Shape);
    }
    let mut c = VecCount {
        begin: b,
        end: e,
        ..VecCount::default()
    };
    if size == 0 {
        return Ok(c);
    }
    if b < MIN_ADDR {
        return Err(Refusal::Read);
    }
    let n = size / ENTRY_BYTES;
    // SAFETY (each loop): `[b, e)` is a whole number of entries, the
    // caller's contract.
    match need {
        Need::All => {
            let k = unsafe { entries_all(raw, b, e) };
            c.live = n - k.dead;
            c.moved = k.moved;
            c.changed = k.moved + k.lane;
        }
        Need::Live => c.live = n - unsafe { entries_dead(raw, b, e) },
        Need::AnyChanged => c.changed = u32::from(unsafe { entries_any_changed(raw, b, e) }),
        Need::MovedAndStill => {
            let (moved, still) = unsafe { entries_moved_and_still(raw, b, e) };
            c.moved = u32::from(moved);
            c.live = c.moved + u32::from(still);
        }
    }
    Ok(c)
}

/// The rare cases of an entry walk: dead entries, live entries that
/// moved, live entries with only a lane change (`+0xc != +8`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Rare {
    /// `transIdx == -1`.
    pub dead: u32,
    /// Live, `+4 != +0`.
    pub moved: u32,
    /// Live, `+4 == +0`, `+0xc != +8`.
    pub lane: u32,
}

// The entry loops of [`walk_fast`], out of line so that each loop has the
// whole register file (inlined into a body, the i686 build spilled the
// counters on every entry). `p` steps by 20 from `b` and stops at `e`, so
// every read is inside `[b, e)`. The common entry (live, not moved, lane
// committed) touches no counter.

/// Every count, as the rare cases.
///
/// # Safety
/// `[b, e)` is readable and `e − b` a multiple of 20.
#[inline(never)]
pub unsafe fn entries_all<R: crate::memory::RawWords + ?Sized>(raw: &R, b: u32, e: u32) -> Rare {
    let mut k = Rare::default();
    let mut p = b;
    while p != e {
        // SAFETY: inside `[b, e)` (the caller's contract).
        unsafe {
            if raw.word(p + 16) == u32::MAX {
                k.dead += 1;
            } else if raw.word(p) != raw.word(p + 4) {
                k.moved += 1;
            } else if raw.word(p + 8) != raw.word(p + 12) {
                k.lane += 1;
            }
        }
        p += ENTRY_BYTES;
    }
    k
}

/// The dead entries.
///
/// # Safety
/// As [`entries_all`].
#[inline(never)]
pub unsafe fn entries_dead<R: crate::memory::RawWords + ?Sized>(raw: &R, b: u32, e: u32) -> u32 {
    let mut dead = 0u32;
    let mut p = b;
    while p != e {
        // SAFETY: inside `[b, e)`.
        dead += u32::from(unsafe { raw.word(p + 16) } == u32::MAX);
        p += ENTRY_BYTES;
    }
    dead
}

/// `true` at the first live entry with `+4 != +0` or `+0xc != +8`.
///
/// # Safety
/// As [`entries_all`].
#[inline(never)]
pub unsafe fn entries_any_changed<R: crate::memory::RawWords + ?Sized>(
    raw: &R,
    b: u32,
    e: u32,
) -> bool {
    let mut p = b;
    while p != e {
        // SAFETY: inside `[b, e)`.
        unsafe {
            if raw.word(p + 16) != u32::MAX
                && (raw.word(p) != raw.word(p + 4) || raw.word(p + 8) != raw.word(p + 12))
            {
                return true;
            }
        }
        p += ENTRY_BYTES;
    }
    false
}

/// `(some live entry moved, some live entry did not)`, stopping when both
/// are seen.
///
/// # Safety
/// As [`entries_all`].
#[inline(never)]
pub unsafe fn entries_moved_and_still<R: crate::memory::RawWords + ?Sized>(
    raw: &R,
    b: u32,
    e: u32,
) -> (bool, bool) {
    let (mut moved, mut still) = (false, false);
    let mut p = b;
    while p != e {
        // SAFETY: inside `[b, e)`.
        unsafe {
            if raw.word(p + 16) != u32::MAX {
                if raw.word(p) != raw.word(p + 4) {
                    moved = true;
                } else {
                    still = true;
                }
                if moved && still {
                    break;
                }
            }
        }
        p += ENTRY_BYTES;
    }
    (moved, still)
}

/// The dispatch of one walk (§36.35; the live body is
/// `live::walk`, which passes the live window, the raw process reader and
/// its two out-of-line slow paths). `fast` (the [`WALK`] setting is fast):
/// the window `win` (refreshed through `refresh` when stale) and
/// [`walk_fast`]; if the window is invalid, `checked()` and `true` (the
/// caller counts it). Not `fast`: `checked()` and `false`.
///
/// # Safety
/// As [`VecWindow::get`] and [`walk_fast`]: `this` is the callee's `this`
/// of a sub-step call and the container's vectors are the game's own.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn walk_in<R: crate::memory::RawWords + ?Sized>(
    win: &VecWindow,
    raw: &R,
    fast: bool,
    l: &VecLayout,
    (this, link, dir, vec): (u32, u32, u32, u32),
    need: Need,
    refresh: impl FnOnce() -> Option<Win>,
    checked: impl FnOnce() -> Result<VecCount, Refusal>,
) -> (Result<VecCount, Refusal>, bool) {
    if !fast {
        return (checked(), false);
    }
    // SAFETY: the caller's contract.
    match unsafe { win.get(raw, l, this, refresh) } {
        // SAFETY: `w` was validated this frame for `this`; the caller's
        // contract for the vectors.
        Some(w) => (unsafe { walk_fast(raw, w, l, link, dir, vec, need) }, false),
        None => (checked(), true),
    }
}

// ---------------------------------------------------------------------------
// The "still twice" tables.

/// Links per kind covered by the two-sub-step rule.
pub const TABLE_LINKS: u32 = 32_768;
const TABLE_WORDS: usize = (TABLE_LINKS as usize * 2).div_ceil(32);

/// Two bit tables (one per sub-step parity) of one kind, indexed by
/// `link · 2 + dir` (main thread only).
#[derive(Debug)]
pub struct StillTable {
    bits: [[AtomicU32; TABLE_WORDS]; 2],
    cur: AtomicU32,
}

impl Default for StillTable {
    fn default() -> Self {
        Self::new()
    }
}

impl StillTable {
    /// Both tables clear.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            bits: [const { [const { AtomicU32::new(0) }; TABLE_WORDS] }; 2],
            cur: AtomicU32::new(0),
        }
    }

    /// Start of a first or later sub-step: the other table becomes the
    /// current one and is cleared; the old current one is now "the previous
    /// sub-step".
    pub fn begin(&self) {
        let c = (self.cur.load(Ordering::Relaxed) ^ 1) & 1;
        self.cur.store(c, Ordering::Relaxed);
        if let Some(t) = self.bits.get(c as usize) {
            for w in t {
                w.store(0, Ordering::Relaxed);
            }
        }
    }

    /// Both tables cleared (install, drain).
    pub fn reset(&self) {
        for w in self.bits.iter().flatten() {
            w.store(0, Ordering::Relaxed);
        }
        self.cur.store(0, Ordering::Relaxed);
    }

    /// Marks `(link, dir)` as "no move" in the current table and returns
    /// whether it was marked in the previous one; `None` beyond the table.
    pub fn mark(&self, link: u32, dir: u32) -> Option<bool> {
        if link >= TABLE_LINKS || dir > 1 {
            return None;
        }
        let i = link * 2 + dir;
        let (w, m) = ((i / 32) as usize, 1u32 << (i % 32));
        let c = (self.cur.load(Ordering::Relaxed) & 1) as usize;
        let cur = self.bits.get(c)?.get(w)?;
        let prev = self.bits.get(c ^ 1)?.get(w)?;
        cur.store(cur.load(Ordering::Relaxed) | m, Ordering::Relaxed);
        Some(prev.load(Ordering::Relaxed) & m != 0)
    }
}

// ---------------------------------------------------------------------------
// Cells.

/// The census kinds: links (#12), boxes (#13).
pub const KINDS: usize = 2;
/// Kind names, by index.
pub const KIND_NAMES: [&str; KINDS] = ["links", "boxes"];

/// One census count per kind and bucket.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Field {
    /// Integrator calls (link directions stepped).
    Calls = 0,
    /// Calls whose vector had at least one live car.
    LiveDirs = 1,
    /// Of those, calls in which no car moved.
    StillDirs = 2,
    /// Live cars.
    Cars = 3,
    /// Live cars that did not move.
    Unmoved = 4,
    /// Live cars in calls in which no car moved.
    StillCars = 5,
    /// Later sub-steps: calls with no move in this and in the previous
    /// sub-step of the same frame.
    Still2Dirs = 6,
    /// Later sub-steps: the live cars of those calls.
    Still2Cars = 7,
    /// Later sub-steps: calls of a link at or above [`TABLE_LINKS`] (not
    /// checked for the two-sub-step rule).
    BeyondDirs = 8,
    /// Later sub-steps: the live cars of those calls that had no move.
    BeyondStillCars = 9,
    /// Calls refused for their shape ([`Refusal::Shape`]).
    RefusedShape = 10,
    /// Calls refused by the reader ([`Refusal::Read`]).
    RefusedRead = 11,
}

/// Number of [`Field`]s.
pub const FIELDS: usize = 12;
/// Census cells: `(kind · BUCKETS + bucket) · FIELDS + field`.
pub const CENSUS_N: usize = KINDS * BUCKETS * FIELDS;

const fn cell(kind: usize, b: Bucket, f: Field) -> usize {
    (kind * BUCKETS + b as usize) * FIELDS + f as usize
}

/// Per-frame census cells (main thread only: plain loads and stores).
#[derive(Debug)]
pub struct CensusCells {
    cells: [AtomicU32; CENSUS_N],
    outside: [AtomicU32; KINDS],
    checked: [AtomicU32; KINDS],
}

impl Default for CensusCells {
    fn default() -> Self {
        Self::new()
    }
}

/// One frame's census cells, taken.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CensusFrame {
    /// The cells (see [`CENSUS_N`]).
    pub cells: [u32; CENSUS_N],
    /// Calls outside a cartraffic sub-step, per kind.
    pub outside: [u32; KINDS],
    /// §36.35: census walks that took the checked path because the
    /// container window was invalid (`SC13_CAR_STEP_WALK=fast`), per kind.
    pub checked: [u32; KINDS],
}

impl Default for CensusFrame {
    fn default() -> Self {
        Self {
            cells: [0; CENSUS_N],
            outside: [0; KINDS],
            checked: [0; KINDS],
        }
    }
}

impl CensusFrame {
    /// `true` if every cell is zero.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.cells
            .iter()
            .chain(&self.outside)
            .chain(&self.checked)
            .all(|&v| v == 0)
    }

    /// One cell.
    #[must_use]
    pub fn get(&self, kind: usize, b: Bucket, f: Field) -> u32 {
        self.cells.get(cell(kind, b, f)).copied().unwrap_or(0)
    }
}

fn bump(c: Option<&AtomicU32>, v: u32) {
    if let Some(c) = c {
        c.store(c.load(Ordering::Relaxed).wrapping_add(v), Ordering::Relaxed);
    }
}

impl CensusCells {
    /// Zeroed.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            cells: [const { AtomicU32::new(0) }; CENSUS_N],
            outside: [const { AtomicU32::new(0) }; KINDS],
            checked: [const { AtomicU32::new(0) }; KINDS],
        }
    }

    fn add(&self, kind: usize, b: Bucket, f: Field, v: u32) {
        if v != 0 {
            bump(self.cells.get(cell(kind, b, f)), v);
        }
    }

    /// Counts one call outside a cartraffic sub-step.
    pub fn outside(&self, kind: usize) {
        bump(self.outside.get(kind), 1);
    }

    /// §36.35: counts one census walk that took the checked path because
    /// the container window was invalid.
    pub fn checked(&self, kind: usize) {
        bump(self.checked.get(kind), 1);
    }

    /// Records one call of `kind` in bucket `b` on `(link, dir)` with the
    /// census result `r`; the two-sub-step rule uses `table` (marked on
    /// first and later sub-steps, read on later ones).
    pub fn record(
        &self,
        table: &StillTable,
        kind: usize,
        b: Bucket,
        link: u32,
        dir: u32,
        r: Result<VecCount, Refusal>,
    ) {
        self.add(kind, b, Field::Calls, 1);
        let c = match r {
            Ok(c) => c,
            Err(Refusal::Shape) => return self.add(kind, b, Field::RefusedShape, 1),
            Err(Refusal::Read) => return self.add(kind, b, Field::RefusedRead, 1),
        };
        let moved = c.moved.min(c.live);
        let still = c.live > 0 && moved == 0;
        self.add(kind, b, Field::LiveDirs, u32::from(c.live > 0));
        self.add(kind, b, Field::StillDirs, u32::from(still));
        self.add(kind, b, Field::Cars, c.live);
        self.add(kind, b, Field::Unmoved, c.live - moved);
        if still {
            self.add(kind, b, Field::StillCars, c.live);
        }
        match b {
            Bucket::First => {
                if still {
                    let _ = table.mark(link, dir);
                }
            }
            Bucket::Later => match still.then(|| table.mark(link, dir)) {
                Some(Some(true)) => {
                    self.add(kind, b, Field::Still2Dirs, 1);
                    self.add(kind, b, Field::Still2Cars, c.live);
                }
                Some(None) => {
                    self.add(kind, b, Field::BeyondDirs, 1);
                    self.add(kind, b, Field::BeyondStillCars, c.live);
                }
                Some(Some(false)) => {}
                None => {
                    if link >= TABLE_LINKS {
                        self.add(kind, b, Field::BeyondDirs, 1);
                    }
                }
            },
            Bucket::Unknown | Bucket::Outside => {}
        }
    }

    /// Takes (reads and zeroes) every cell (main thread).
    #[must_use]
    pub fn take(&self) -> CensusFrame {
        let mut f = CensusFrame::default();
        for (d, c) in f.cells.iter_mut().zip(&self.cells) {
            *d = c.swap(0, Ordering::Relaxed);
        }
        for (d, c) in f.outside.iter_mut().zip(&self.outside) {
            *d = c.swap(0, Ordering::Relaxed);
        }
        for (d, c) in f.checked.iter_mut().zip(&self.checked) {
            *d = c.swap(0, Ordering::Relaxed);
        }
        f
    }
}

/// The live census cells.
pub static CENSUS: CensusCells = CensusCells::new();
/// The live "still twice" tables, per kind.
pub static STILL: [StillTable; KINDS] = [StillTable::new(), StillTable::new()];

// ---------------------------------------------------------------------------
// The frame of the slot-37 stub.

/// What the slot-37 stub counts in one frame (plain values, its own).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ProbeFrame {
    /// The instruments on for this frame ([`ProbeBind`] flags; `0` = none:
    /// nothing is set or counted).
    pub flags: u32,
    /// Pieces begun so far (split plans).
    pub piece: u32,
    /// The bucket of the sub-step begun last.
    pub cur: u32,
    /// Sub-steps per bucket.
    pub substeps: [u32; BUCKETS],
    /// Pass-through frames per bucket (their whole slot-37 call is timed).
    pub pass: [u32; BUCKETS],
    /// Time stamp counter ticks of the `0x736080` calls (split plans) and
    /// of the whole original (pass-through frames), per bucket.
    pub whole_ticks: [u64; BUCKETS],
}

impl ProbeFrame {
    /// No instrument: the stub does nothing more.
    pub const OFF: Self = Self::new(0);

    /// A frame with `flags`.
    #[must_use]
    pub const fn new(flags: u32) -> Self {
        Self {
            flags,
            piece: 0,
            cur: Bucket::Outside as u32,
            substeps: [0; BUCKETS],
            pass: [0; BUCKETS],
            whole_ticks: [0; BUCKETS],
        }
    }

    /// The next piece of a split plan: its bucket (one sub-step counted).
    pub fn begin_piece(&mut self) -> Bucket {
        let b = Bucket::of_piece(self.piece);
        self.piece = self.piece.saturating_add(1);
        self.cur = b as u32;
        if let Some(n) = self.substeps.get_mut(b as usize) {
            *n = n.saturating_add(1);
        }
        b
    }

    /// A pass-through frame of `dt`: its bucket (its engine steps and one
    /// pass-through frame counted).
    pub fn begin_pass(&mut self, dt: f32) -> Bucket {
        let b = Bucket::of_pass(dt);
        self.cur = b as u32;
        if let Some(n) = self.substeps.get_mut(b as usize) {
            *n = n.saturating_add(engine_steps(dt));
        }
        if let Some(n) = self.pass.get_mut(b as usize) {
            *n = n.saturating_add(1);
        }
        b
    }

    /// `true` if the part timing is on for this frame.
    #[must_use]
    pub const fn timed(&self) -> bool {
        self.flags & FLAG_PART_TIME != 0
    }

    /// Adds `ticks` (a time stamp counter difference) to the bucket of the
    /// sub-step begun last.
    pub fn add_whole(&mut self, ticks: u64) {
        if let Some(t) = self.whole_ticks.get_mut(self.cur as usize) {
            *t = t.wrapping_add(ticks);
        }
    }
}

/// Flag: the census is installed.
pub const FLAG_FROZEN: u32 = 1;
/// Flag: the part timing is installed.
pub const FLAG_PART_TIME: u32 = 2;

/// `true` if the slot-37 stub sets buckets for `plan`: a cartraffic plan
/// that is not a pass-through for the kill switch, a disarmed hook, a
/// failed check, a bypassed gate or a planning panic (those frames run
/// with the bucket [`Bucket::Outside`], as a plain pass-through).
#[must_use]
pub const fn counts(plan: &CarStepPlan) -> bool {
    plan.car
        && !matches!(
            plan.kind,
            PlanKind::Pass(
                PassReason::Tripped
                    | PassReason::Disarmed
                    | PassReason::CheckFailed
                    | PassReason::Gate
                    | PassReason::Panic
                    | PassReason::NotCar
            )
        )
}

/// The installed instruments (bound after a successful install, unbound at
/// drain).
#[derive(Debug)]
pub struct ProbeBind {
    flags: AtomicU32,
}

impl Default for ProbeBind {
    fn default() -> Self {
        Self::new()
    }
}

impl ProbeBind {
    /// Nothing bound.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            flags: AtomicU32::new(0),
        }
    }

    /// Binds the installed instruments (`FLAG_*`).
    pub fn bind(&self, flags: u32) {
        self.flags.store(flags, Ordering::Release);
    }

    /// Unbinds (drain): the bucket goes back to outside, the cells and
    /// tables are cleared.
    pub fn unbind(&self) {
        self.flags.store(0, Ordering::Release);
        invalidate_windows();
        set_bucket(Bucket::Outside);
        let _ = CENSUS.take();
        let _ = take_site_cells();
        for t in &STILL {
            t.reset();
        }
    }

    /// The installed instruments (`0` = none).
    #[must_use]
    pub fn flags(&self) -> u32 {
        self.flags.load(Ordering::Acquire)
    }

    /// `true` if the census is installed.
    #[must_use]
    pub fn frozen(&self) -> bool {
        self.flags() & FLAG_FROZEN != 0
    }

    /// `true` if the part timing is installed.
    #[must_use]
    pub fn part_time(&self) -> bool {
        self.flags() & FLAG_PART_TIME != 0
    }
}

/// The live instrument state (install, slot-37 stub, drain).
pub static PROBE: ProbeBind = ProbeBind::new();

// ---------------------------------------------------------------------------
// Site time cells (the timed stubs add to them).

/// Sites (rows of [`crate::profiles::CAR_SUBSTEP_SITES`]).
pub const SITES: usize = crate::substep_skip::SITES;
/// Cells per site: one per [`Bucket`] value, `Outside` included (dropped).
pub const SLOTS: usize = 4;
/// Site time cells: `site · SLOTS + bucket`.
pub const SITE_CELLS: usize = SITES * SLOTS;

/// Calls per site and bucket (`inc` in the timed stubs; main thread).
pub static SITE_CALLS: [AtomicU32; SITE_CELLS] = [const { AtomicU32::new(0) }; SITE_CELLS];
/// Low words of the tick sums (`add` in the timed stubs).
pub static SITE_LO: [AtomicU32; SITE_CELLS] = [const { AtomicU32::new(0) }; SITE_CELLS];
/// High words of the tick sums (`adc 0` in the timed stubs).
pub static SITE_HI: [AtomicU32; SITE_CELLS] = [const { AtomicU32::new(0) }; SITE_CELLS];

/// One frame's site time cells, taken (the `Outside` slot dropped).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SiteFrame {
    /// Calls, `site · BUCKETS + bucket`.
    pub calls: [u32; SITES * BUCKETS],
    /// Ticks, `site · BUCKETS + bucket` (the two words of the cell).
    pub ticks: [u64; SITES * BUCKETS],
}

impl Default for SiteFrame {
    fn default() -> Self {
        Self {
            calls: [0; SITES * BUCKETS],
            ticks: [0; SITES * BUCKETS],
        }
    }
}

/// Takes (reads and zeroes) every site time cell (main thread; the stubs
/// add non-atomically on the same thread).
#[must_use]
pub fn take_site_cells() -> SiteFrame {
    let mut f = SiteFrame::default();
    for site in 0..SITES {
        for slot in 0..SLOTS {
            let i = site * SLOTS + slot;
            let (Some(c), Some(lo), Some(hi)) = (SITE_CALLS.get(i), SITE_LO.get(i), SITE_HI.get(i))
            else {
                continue;
            };
            let calls = c.swap(0, Ordering::Relaxed);
            let t = u64::from(lo.swap(0, Ordering::Relaxed))
                | (u64::from(hi.swap(0, Ordering::Relaxed)) << 32);
            if slot < BUCKETS {
                let j = site * BUCKETS + slot;
                if let (Some(dc), Some(dt)) = (f.calls.get_mut(j), f.ticks.get_mut(j)) {
                    *dc = calls;
                    *dt = t;
                }
            }
        }
    }
    f
}

// ---------------------------------------------------------------------------
// 64-bit counters.

/// Lock-free whole-run counters of the instruments.
#[derive(Debug)]
pub struct ProbeStats {
    frames: AtomicU64,
    substeps: [AtomicU64; BUCKETS],
    census: [AtomicU64; CENSUS_N],
    outside: [AtomicU64; KINDS],
    checked: [AtomicU64; KINDS],
    pass: [AtomicU64; BUCKETS],
    whole_ticks: [AtomicU64; BUCKETS],
    site_calls: [AtomicU64; SITES * BUCKETS],
    site_ticks: [AtomicU64; SITES * BUCKETS],
    cal_tsc: AtomicU64,
    cal_ns: AtomicU64,
}

impl Default for ProbeStats {
    fn default() -> Self {
        Self::new()
    }
}

/// Plain copy of [`ProbeStats`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProbeSnapshot {
    /// Cartraffic frames counted.
    pub frames: u64,
    /// Sub-steps per bucket.
    pub substeps: [u64; BUCKETS],
    /// Census cells (see [`CENSUS_N`]).
    pub census: [u64; CENSUS_N],
    /// Census calls outside a cartraffic sub-step, per kind.
    pub outside: [u64; KINDS],
    /// §36.35: census walks that took the checked path because the
    /// container window was invalid, per kind.
    pub checked: [u64; KINDS],
    /// Pass-through frames per bucket.
    pub pass: [u64; BUCKETS],
    /// Ticks of the whole sub-steps per bucket (`0x736080` on split plans,
    /// the whole original on pass-through frames).
    pub whole_ticks: [u64; BUCKETS],
    /// Timed calls per site and bucket (`site · BUCKETS + bucket`).
    pub site_calls: [u64; SITES * BUCKETS],
    /// Ticks per site and bucket.
    pub site_ticks: [u64; SITES * BUCKETS],
}

impl Default for ProbeSnapshot {
    fn default() -> Self {
        Self {
            frames: 0,
            substeps: [0; BUCKETS],
            census: [0; CENSUS_N],
            outside: [0; KINDS],
            checked: [0; KINDS],
            pass: [0; BUCKETS],
            whole_ticks: [0; BUCKETS],
            site_calls: [0; SITES * BUCKETS],
            site_ticks: [0; SITES * BUCKETS],
        }
    }
}

fn sub_all<const N: usize>(a: &[u64; N], b: &[u64; N]) -> [u64; N] {
    let mut d = [0u64; N];
    for ((d, a), b) in d.iter_mut().zip(a).zip(b) {
        *d = a.saturating_sub(*b);
    }
    d
}

fn load_all<const N: usize>(c: &[AtomicU64; N]) -> [u64; N] {
    let mut d = [0u64; N];
    for (d, c) in d.iter_mut().zip(c) {
        *d = c.load(Ordering::Relaxed);
    }
    d
}

fn fold<const N: usize, T: Copy + Into<u64>>(d: &[AtomicU64; N], v: &[T; N]) {
    for (d, v) in d.iter().zip(v) {
        let v: u64 = (*v).into();
        if v != 0 {
            add64(d, v);
        }
    }
}

impl ProbeSnapshot {
    /// Counters accumulated since `base` (saturating).
    #[must_use]
    pub fn since(&self, base: &Self) -> Self {
        Self {
            frames: self.frames.saturating_sub(base.frames),
            substeps: sub_all(&self.substeps, &base.substeps),
            census: sub_all(&self.census, &base.census),
            outside: sub_all(&self.outside, &base.outside),
            checked: sub_all(&self.checked, &base.checked),
            pass: sub_all(&self.pass, &base.pass),
            whole_ticks: sub_all(&self.whole_ticks, &base.whole_ticks),
            site_calls: sub_all(&self.site_calls, &base.site_calls),
            site_ticks: sub_all(&self.site_ticks, &base.site_ticks),
        }
    }

    /// One census count.
    #[must_use]
    pub fn census(&self, kind: usize, b: Bucket, f: Field) -> u64 {
        self.census.get(cell(kind, b, f)).copied().unwrap_or(0)
    }

    /// `(calls, ticks)` of the rows of `group` in bucket `b`.
    #[must_use]
    pub fn group(&self, group: crate::substep_skip::SkipGroup, b: Bucket) -> (u64, u64) {
        let mut c = (0u64, 0u64);
        for (site, row) in crate::profiles::CAR_SUBSTEP_SITES.iter().enumerate() {
            if row.group == group {
                let j = site * BUCKETS + b as usize;
                c.0 =
                    c.0.saturating_add(self.site_calls.get(j).copied().unwrap_or(0));
                c.1 =
                    c.1.saturating_add(self.site_ticks.get(j).copied().unwrap_or(0));
            }
        }
        c
    }

    /// `(calls, ticks)` of every site in bucket `b`.
    #[must_use]
    pub fn sites(&self, b: Bucket) -> (u64, u64) {
        let mut c = (0u64, 0u64);
        for site in 0..SITES {
            let j = site * BUCKETS + b as usize;
            c.0 =
                c.0.saturating_add(self.site_calls.get(j).copied().unwrap_or(0));
            c.1 =
                c.1.saturating_add(self.site_ticks.get(j).copied().unwrap_or(0));
        }
        c
    }
}

impl ProbeStats {
    /// Zeroed.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            frames: AtomicU64::new(0),
            substeps: [const { AtomicU64::new(0) }; BUCKETS],
            census: [const { AtomicU64::new(0) }; CENSUS_N],
            outside: [const { AtomicU64::new(0) }; KINDS],
            checked: [const { AtomicU64::new(0) }; KINDS],
            pass: [const { AtomicU64::new(0) }; BUCKETS],
            whole_ticks: [const { AtomicU64::new(0) }; BUCKETS],
            site_calls: [const { AtomicU64::new(0) }; SITES * BUCKETS],
            site_ticks: [const { AtomicU64::new(0) }; SITES * BUCKETS],
            cal_tsc: AtomicU64::new(0),
            cal_ns: AtomicU64::new(0),
        }
    }

    /// Folds one cartraffic frame (`car`) of the slot-37 stub, the census
    /// cells and the site time cells it took. Never inlined; every 64-bit
    /// add goes through [`add64`] and zero cells add nothing. Census calls
    /// outside a cartraffic sub-step are folded whatever `car` is; the
    /// site cells of another instance's frame are dropped.
    #[inline(never)]
    pub fn record_frame(&self, car: bool, f: &ProbeFrame, c: &CensusFrame, s: &SiteFrame) {
        if car && f.flags != 0 {
            add64(&self.frames, 1);
            fold(&self.substeps, &f.substeps);
            fold(&self.census, &c.cells);
            fold(&self.pass, &f.pass);
            fold(&self.whole_ticks, &f.whole_ticks);
            fold(&self.site_calls, &s.calls);
            fold(&self.site_ticks, &s.ticks);
        }
        fold(&self.outside, &c.outside);
        fold(&self.checked, &c.checked);
    }

    /// Notes the calibration pair at arm: a time stamp counter value and
    /// the monotonic clock in ns, read together.
    pub fn calibrate(&self, tsc: u64, ns: u64) {
        self.cal_tsc.store(tsc, Ordering::Relaxed);
        self.cal_ns.store(ns, Ordering::Relaxed);
    }

    /// The pair noted at arm.
    #[must_use]
    pub fn calibration(&self) -> (u64, u64) {
        (
            self.cal_tsc.load(Ordering::Relaxed),
            self.cal_ns.load(Ordering::Relaxed),
        )
    }

    /// Current values (each read independently).
    #[must_use]
    pub fn snapshot(&self) -> ProbeSnapshot {
        ProbeSnapshot {
            frames: self.frames.load(Ordering::Relaxed),
            substeps: load_all(&self.substeps),
            census: load_all(&self.census),
            outside: load_all(&self.outside),
            checked: load_all(&self.checked),
            pass: load_all(&self.pass),
            whole_ticks: load_all(&self.whole_ticks),
            site_calls: load_all(&self.site_calls),
            site_ticks: load_all(&self.site_ticks),
        }
    }

    /// Zeroes every counter (and the calibration).
    pub fn reset(&self) {
        self.frames.store(0, Ordering::Relaxed);
        for c in self
            .substeps
            .iter()
            .chain(&self.census)
            .chain(&self.outside)
            .chain(&self.checked)
            .chain(&self.pass)
            .chain(&self.whole_ticks)
            .chain(&self.site_calls)
            .chain(&self.site_ticks)
        {
            c.store(0, Ordering::Relaxed);
        }
        self.calibrate(0, 0);
    }
}

/// Ticks per µs from the arm pair `(tsc0, ns0)` and a pair read now
/// (`None` if less than 1 ms passed, the counter did not advance, or the
/// rate is below 1 tick per µs).
#[must_use]
pub fn ticks_per_us(arm: (u64, u64), now: (u64, u64)) -> Option<f64> {
    let dt = now.0.checked_sub(arm.0)?;
    let dn = now.1.checked_sub(arm.1)?;
    if dn < 1_000_000 || dt == 0 {
        return None;
    }
    let r = dt as f64 * 1_000.0 / dn as f64;
    (r.is_finite() && r >= 1.0).then_some(r)
}

/// The calibration of a line: the arm pair, the pair read for the line,
/// and the rate.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Calibration {
    /// `(tsc, ns)` at arm.
    pub arm: (u64, u64),
    /// `(tsc, ns)` for this line.
    pub now: (u64, u64),
}

impl Calibration {
    /// Ticks per µs ([`ticks_per_us`]).
    #[must_use]
    pub fn rate(&self) -> Option<f64> {
        ticks_per_us(self.arm, self.now)
    }
}

/// The live counters.
pub static STATS: ProbeStats = ProbeStats::new();

// ---------------------------------------------------------------------------
// Lines.

/// The census fields of the `car_step frozen` lines (no allocation).
#[derive(Clone, Copy, Debug)]
pub struct FrozenLine<'a>(pub &'a ProbeSnapshot);

impl core::fmt::Display for FrozenLine<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let s = self.0;
        write!(
            f,
            "frames {}, sub-steps first {} later {} unknown {}",
            s.frames, s.substeps[0], s.substeps[1], s.substeps[2]
        )?;
        for (kind, name) in KIND_NAMES.iter().enumerate() {
            for b in Bucket::ALL {
                let g = |x: Field| s.census(kind, b, x);
                write!(
                    f,
                    "; {name} {}: dirs {} live {} still {} cars {} unmoved {} in still {}",
                    b.name(),
                    g(Field::Calls),
                    g(Field::LiveDirs),
                    g(Field::StillDirs),
                    g(Field::Cars),
                    g(Field::Unmoved),
                    g(Field::StillCars)
                )?;
                if b == Bucket::Later {
                    write!(
                        f,
                        ", twice dirs {} cars {}, beyond dirs {} cars {}",
                        g(Field::Still2Dirs),
                        g(Field::Still2Cars),
                        g(Field::BeyondDirs),
                        g(Field::BeyondStillCars)
                    )?;
                }
                write!(
                    f,
                    ", refused {}/{}",
                    g(Field::RefusedShape),
                    g(Field::RefusedRead)
                )?;
            }
        }
        write!(
            f,
            "; outside calls links {} boxes {}; window invalid, checked walks links {} boxes {}",
            s.outside[0], s.outside[1], s.checked[0], s.checked[1]
        )
    }
}

/// A tick count as µs at `rate` ticks per µs (`n/a` without a rate);
/// `digits` decimals.
struct Us(u64, Option<f64>, usize);

impl core::fmt::Display for Us {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self.1 {
            Some(r) if r >= 1.0 => write!(f, "{:.*}", self.2, self.0 as f64 / r),
            _ => f.write_str("n/a"),
        }
    }
}

/// The per-bucket fields of the `car_step parts` lines (no allocation):
/// the calibration, then per bucket the sub-steps, the whole sub-step
/// time, the time inside the timed sites and the rest of the body.
#[derive(Clone, Copy, Debug)]
pub struct PartsLine<'a>(pub &'a ProbeSnapshot, pub Calibration);

impl core::fmt::Display for PartsLine<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let (s, c) = (self.0, self.1);
        let r = c.rate();
        match r {
            Some(r) => write!(f, "ticks/us {r:.1}")?,
            None => f.write_str("ticks/us n/a")?,
        }
        write!(
            f,
            " (rdtsc / QPC since arm: {} ticks over {} ns)",
            c.now.0.wrapping_sub(c.arm.0),
            c.now.1.wrapping_sub(c.arm.1)
        )?;
        for b in Bucket::ALL {
            let i = b as usize;
            let (n, p, t) = (s.substeps[i], s.pass[i], s.whole_ticks[i]);
            let (calls, st) = s.sites(b);
            let rest = i128::from(t) - i128::from(st);
            let rest_us = match r {
                Some(r) => RestUs(rest, r),
                None => RestUs(0, 0.0),
            };
            write!(
                f,
                "; {}: sub-steps {n} (pass-through frames {p}), whole {t} ticks {} us, sites {st} ticks {} us in {calls} calls, rest {rest} ticks {rest_us} us",
                b.name(),
                Us(t, r, 1),
                Us(st, r, 1),
            )?;
        }
        Ok(())
    }
}

/// A signed tick count as µs (`n/a` for a rate below 1).
struct RestUs(i128, f64);

impl core::fmt::Display for RestUs {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        if self.1 >= 1.0 {
            write!(f, "{:.1}", self.0 as f64 / self.1)
        } else {
            f.write_str("n/a")
        }
    }
}

/// The per-group fields of the `car_step parts groups` lines (no
/// allocation): per group, for first, later and unknown,
/// `calls/ticks/us`.
#[derive(Clone, Copy, Debug)]
pub struct GroupsLine<'a>(pub &'a ProbeSnapshot, pub Calibration);

impl core::fmt::Display for GroupsLine<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let (s, r) = (self.0, self.1.rate());
        f.write_str("calls/ticks/us for first, later, unknown")?;
        for g in crate::substep_skip::SkipGroup::ALL {
            write!(f, "; {}", g.name())?;
            for b in Bucket::ALL {
                let (c, t) = s.group(g, b);
                write!(f, " {c}/{t}/{}", Us(t, r, 0))?;
            }
        }
        Ok(())
    }
}

/// The body budget of one log line (the runtime's buffer is 2,048 bytes
/// with its prefix, cut mark and newline; the tests keep every line of
/// this module below this).
pub const LINE_BUDGET: usize = 1_950;

// ---------------------------------------------------------------------------
// Live (x86).

/// The live census stubs and bodies (x86 only).
#[cfg(target_arch = "x86")]
pub mod live {
    use super::{
        BOXES, Bucket, CENSUS, LINKS, Need, Refusal, SITE_CALLS, SITE_HI, SITE_LO, SLOTS, STILL,
        VecCount, VecLayout, WALK, WALK_FAST, WINDOWS, Win, census_vector, walk_in,
    };
    use crate::memory::live::RawProcess;
    use crate::profiles::CAR_SUBSTEP_SITES as T;
    use crate::substep_skip::{CULL_CELLS, CULL_ODD_LIMIT, CULL_SITE, SITE_ORIG, SITES};

    /// Row of #12 (links) and #13 (boxes) in the site table.
    pub const ROW_LINKS: usize = 8;
    /// See [`ROW_LINKS`].
    pub const ROW_BOXES: usize = 9;
    const _: () = assert!(T[ROW_LINKS].num == 12 && T[ROW_BOXES].num == 13);
    const _: () = assert!(T[ROW_LINKS].stack_bytes == 16 && T[ROW_BOXES].stack_bytes == 16);
    const _: () =
        assert!(T[ROW_LINKS].callee_va == 0x0073_39E0 && T[ROW_BOXES].callee_va == 0x0073_39E0);
    const _: () = assert!(T[CULL_SITE].num == 19 && T[CULL_SITE].stack_bytes == 8);
    const _: () = assert!(SLOTS == 4 && super::SITES == SITES);

    /// Saved `eax`, `ecx`, `edx` after the call.
    const SAVED: usize = 12;
    /// `xmm0..7` around the Rust body.
    const XMM: usize = 128;

    /// The time stamp counter (`rdtsc`, not serialising).
    #[inline]
    #[must_use]
    pub fn rdtsc() -> u64 {
        // SAFETY: `rdtsc` has no preconditions (user mode, no CR4.TSD on
        // Windows).
        unsafe { core::arch::x86::_rdtsc() }
    }

    /// A calibration pair: the time stamp counter and the monotonic clock
    /// of the slot-37 stub (`QueryPerformanceCounter`, in ns), read back to
    /// back.
    #[must_use]
    pub fn clock_pair() -> (u64, u64) {
        use crate::frame_cap::PaceClock as _;
        let t = rdtsc();
        let ns = crate::frame_cap::StdPaceClock.now_ns();
        (t, ns)
    }

    /// One timed stub (row `i`, `n` stack arguments, `ret 4n`). Entered with
    /// the original callee's exact frame; the callee takes no register
    /// argument but `ecx` (§36.17 [V]), so `eax` / `edx` are free at entry.
    ///
    /// ```text
    /// rdtsc; push eax                   ; t0 (low word)
    /// push [esp+4+4n] xn                ; the arguments again
    /// call [SITE_ORIG + 4·i]            ; the original; ecx untouched; pops 4n
    /// push edx; push eax                ; what the callee left
    /// rdtsc; sub eax,[esp+8]            ; ticks of the call (32-bit difference)
    /// mov edx,[BUCKET]; and edx,3
    /// add [SITE_LO + 16i + 4·edx], eax  ; 64-bit sum in two words
    /// adc [SITE_HI + 16i + 4·edx], 0
    /// inc [SITE_CALLS + 16i + 4·edx]
    /// pop eax; pop edx; add esp,4
    /// ret 4n
    /// ```
    /// `ebx/esi/edi/ebp` are never written; `eax`, `ecx`, `edx` come back
    /// as the callee left them; EFLAGS do not (no caller reads them after a
    /// call, §36.17).
    macro_rules! timed_stub {
        ($name:ident, $i:literal) => {
            /// The timed stub of one row of
            /// [`crate::profiles::CAR_SUBSTEP_SITES`] (argument count and
            /// cleanup from the row).
            ///
            /// # Safety
            /// Never called from Rust except by the x86 tests: only its
            /// address is written into the game's code.
            #[unsafe(naked)]
            pub unsafe extern "C" fn $name() {
                core::arch::naked_asm!(
                    "rdtsc",
                    "push eax",
                    ".rept {n}",
                    "push dword ptr [esp + {top}]",
                    ".endr",
                    "call dword ptr [{orig} + {off}]",
                    "push edx",
                    "push eax",
                    "rdtsc",
                    "sub eax, dword ptr [esp + 8]",
                    "mov edx, dword ptr [{bucket}]",
                    "and edx, 3",
                    "add dword ptr [{lo} + edx*4 + {cell}], eax",
                    "adc dword ptr [{hi} + edx*4 + {cell}], 0",
                    "inc dword ptr [{calls} + edx*4 + {cell}]",
                    "pop eax",
                    "pop edx",
                    "add esp, 4",
                    "ret {pop}",
                    n = const T[$i].stack_bytes / 4,
                    top = const 4 + T[$i].stack_bytes,
                    orig = sym SITE_ORIG,
                    off = const $i * 4,
                    bucket = sym super::BUCKET,
                    lo = sym SITE_LO,
                    hi = sym SITE_HI,
                    calls = sym SITE_CALLS,
                    cell = const $i * SLOTS * 4,
                    pop = const T[$i].stack_bytes,
                )
            }
        };
    }

    timed_stub!(timed_stub_0, 0);
    timed_stub!(timed_stub_1, 1);
    timed_stub!(timed_stub_2, 2);
    timed_stub!(timed_stub_3, 3);
    timed_stub!(timed_stub_4, 4);
    timed_stub!(timed_stub_5, 5);
    timed_stub!(timed_stub_6, 6);
    timed_stub!(timed_stub_7, 7);
    timed_stub!(timed_stub_8, 8);
    timed_stub!(timed_stub_9, 9);
    timed_stub!(timed_stub_10, 10);
    timed_stub!(timed_stub_11, 11);
    timed_stub!(timed_stub_12, 12);
    timed_stub!(timed_stub_13, 13);

    /// The timed stubs, indexed like [`crate::profiles::CAR_SUBSTEP_SITES`].
    pub static TIMED_STUBS: [unsafe extern "C" fn(); SITES] = [
        timed_stub_0,
        timed_stub_1,
        timed_stub_2,
        timed_stub_3,
        timed_stub_4,
        timed_stub_5,
        timed_stub_6,
        timed_stub_7,
        timed_stub_8,
        timed_stub_9,
        timed_stub_10,
        timed_stub_11,
        timed_stub_12,
        timed_stub_13,
    ];

    /// The timed counting stub of the cull site #19 (part timing and the
    /// §36.17 cull counter together; one stub, the two jobs of
    /// [`timed_stub_12`] and `substep_skip::live::cull_count_stub`):
    ///
    /// ```text
    /// rdtsc; push eax; push [esp+12]; push [esp+12]
    /// call [SITE_ORIG + 48]             ; pops 8
    /// push edx; push eax; rdtsc; sub eax,[esp+8]
    /// mov edx,[BUCKET]; and edx,3; add/adc/inc the cells of row 12
    /// pop eax; pop edx; add esp,4
    /// inc [CULL_CELLS]                  ; calls
    /// cmp eax,0x10000; jae odd
    /// add [CULL_CELLS+8],eax; test eax,eax; jz done
    /// inc [CULL_CELLS+4]                ; delivering calls
    /// done: ret 8
    /// odd:  inc [CULL_CELLS+12]; ret 8
    /// ```
    /// There is no skip path: the instruments are not valid with extra
    /// sub-steps, so no skip bit is ever set while this stub is installed.
    ///
    /// # Safety
    /// Never called from Rust except by the x86 tests: only its address is
    /// written into the game's code.
    #[unsafe(naked)]
    pub unsafe extern "C" fn timed_cull_stub() {
        core::arch::naked_asm!(
            "rdtsc",
            "push eax",
            "push dword ptr [esp + 12]",
            "push dword ptr [esp + 12]",
            "call dword ptr [{orig} + {off}]",
            "push edx",
            "push eax",
            "rdtsc",
            "sub eax, dword ptr [esp + 8]",
            "mov edx, dword ptr [{bucket}]",
            "and edx, 3",
            "add dword ptr [{lo} + edx*4 + {cell}], eax",
            "adc dword ptr [{hi} + edx*4 + {cell}], 0",
            "inc dword ptr [{calls} + edx*4 + {cell}]",
            "pop eax",
            "pop edx",
            "add esp, 4",
            "inc dword ptr [{cull}]",
            "cmp eax, {odd}",
            "jae 4f",
            "add dword ptr [{cull} + 8], eax",
            "test eax, eax",
            "jz 5f",
            "inc dword ptr [{cull} + 4]",
            "5:",
            "ret 8",
            "4:",
            "inc dword ptr [{cull} + 12]",
            "ret 8",
            orig = sym SITE_ORIG,
            off = const CULL_SITE * 4,
            bucket = sym super::BUCKET,
            lo = sym SITE_LO,
            hi = sym SITE_HI,
            calls = sym SITE_CALLS,
            cell = const CULL_SITE * SLOTS * 4,
            cull = sym CULL_CELLS,
            odd = const CULL_ODD_LIMIT,
        )
    }

    /// One census stub (row `i`, `0x7339e0(linkRec, link, dir, vec)`, `ret
    /// 0x10`), timed like the other rows. Entered with the original
    /// callee's exact frame.
    ///
    /// ```text
    /// rdtsc; push ecx; push eax         ; [esp] = t0, [esp+4] = this
    /// push [esp+24] x4                  ; the four arguments again
    /// call [SITE_ORIG + 4·i]            ; the original, ecx untouched; pops 16
    /// push eax; push ecx; push edx      ; what the callee left
    /// rdtsc; sub eax,[esp+12]           ; ticks of the call
    /// mov edx,[BUCKET]; and edx,3; add/adc/inc the cells of row i
    /// sub esp,128; movdqu [esp..], xmm0..7
    /// lea eax,[esp+152]; push eax       ; &arguments
    /// push [esp+148]                    ; this
    /// call body                         ; stdcall(this, &args), pops 8
    /// movdqu xmm0..7,[esp..]; add esp,128
    /// pop edx; pop ecx; pop eax
    /// add esp,8                         ; t0, this
    /// ret 16
    /// ```
    /// `ebx/esi/edi/ebp` are never written; `eax`, `ecx`, `edx` and
    /// `xmm0..7` come back as the callee left them (EFLAGS do not: no
    /// caller reads them after a call, §36.17). The census runs after the
    /// second `rdtsc`, so its own time is not in the site's ticks (it is
    /// in the whole sub-step's).
    macro_rules! census_stub {
        ($(#[$m:meta])* $name:ident, $i:expr, $body:ident) => {
            $(#[$m])*
            ///
            /// # Safety
            /// Never called from Rust except by the x86 tests: only its
            /// address is written into the game's code.
            #[unsafe(naked)]
            pub unsafe extern "C" fn $name() {
                core::arch::naked_asm!(
                    "rdtsc",
                    "push ecx",
                    "push eax",
                    ".rept 4",
                    "push dword ptr [esp + 24]",
                    ".endr",
                    "call dword ptr [{orig} + {off}]",
                    "push eax",
                    "push ecx",
                    "push edx",
                    "rdtsc",
                    "sub eax, dword ptr [esp + 12]",
                    "mov edx, dword ptr [{bucket}]",
                    "and edx, 3",
                    "add dword ptr [{lo} + edx*4 + {cell}], eax",
                    "adc dword ptr [{hi} + edx*4 + {cell}], 0",
                    "inc dword ptr [{calls} + edx*4 + {cell}]",
                    "sub esp, {xmm}",
                    "movdqu xmmword ptr [esp], xmm0",
                    "movdqu xmmword ptr [esp + 16], xmm1",
                    "movdqu xmmword ptr [esp + 32], xmm2",
                    "movdqu xmmword ptr [esp + 48], xmm3",
                    "movdqu xmmword ptr [esp + 64], xmm4",
                    "movdqu xmmword ptr [esp + 80], xmm5",
                    "movdqu xmmword ptr [esp + 96], xmm6",
                    "movdqu xmmword ptr [esp + 112], xmm7",
                    "lea eax, [esp + {args}]",
                    "push eax",
                    "push dword ptr [esp + {this}]",
                    "call {body}",
                    "movdqu xmm0, xmmword ptr [esp]",
                    "movdqu xmm1, xmmword ptr [esp + 16]",
                    "movdqu xmm2, xmmword ptr [esp + 32]",
                    "movdqu xmm3, xmmword ptr [esp + 48]",
                    "movdqu xmm4, xmmword ptr [esp + 64]",
                    "movdqu xmm5, xmmword ptr [esp + 80]",
                    "movdqu xmm6, xmmword ptr [esp + 96]",
                    "movdqu xmm7, xmmword ptr [esp + 112]",
                    "add esp, {xmm}",
                    "pop edx",
                    "pop ecx",
                    "pop eax",
                    "add esp, 8",
                    "ret 16",
                    orig = sym SITE_ORIG,
                    off = const ($i) * 4,
                    bucket = sym super::BUCKET,
                    lo = sym SITE_LO,
                    hi = sym SITE_HI,
                    calls = sym SITE_CALLS,
                    cell = const ($i) * SLOTS * 4,
                    xmm = const XMM,
                    // xmm, saved, t0, this, return address.
                    args = const XMM + SAVED + 4 + 4 + 4,
                    // After `push eax`: xmm, saved, t0, then this.
                    this = const 4 + XMM + SAVED + 4,
                    body = sym $body,
                )
            }
        };
    }

    census_stub!(
        /// The census stub of #12 (`0x736381`, links).
        census_links_stub,
        ROW_LINKS,
        census_links_body
    );
    census_stub!(
        /// The census stub of #13 (`0x736406`, boxes).
        census_boxes_stub,
        ROW_BOXES,
        census_boxes_body
    );

    fn addr(f: unsafe extern "C" fn()) -> u32 {
        f as usize as u32
    }

    /// The instruments' stub for row `i` with the installed `flags` and the
    /// §36.17 cull counter `count`: the census stub on #12 / #13 with the
    /// census; with the part timing the timed stub of the row (the timed
    /// counting stub on #19 with the cull counter); `None` if the
    /// instruments do not own the row.
    #[must_use]
    pub fn stub_for(i: usize, flags: u32, count: bool) -> Option<u32> {
        if flags & super::FLAG_FROZEN != 0 {
            match i {
                ROW_LINKS => return Some(addr(census_links_stub)),
                ROW_BOXES => return Some(addr(census_boxes_stub)),
                _ => {}
            }
        }
        if flags & super::FLAG_PART_TIME == 0 {
            return None;
        }
        if i == CULL_SITE && count {
            return Some(addr(timed_cull_stub));
        }
        TIMED_STUBS.get(i).map(|f| addr(*f))
    }

    /// The call's four stack arguments `(linkRec, link, dir, vec)`.
    fn args(at: u32) -> [u32; 4] {
        let mut a = [0u32; 4];
        for (i, d) in (0u32..).zip(a.iter_mut()) {
            // SAFETY: the stub's own incoming stack arguments (four words
            // above its return address, pushed by the game for this call).
            *d = unsafe { core::ptr::read_unaligned((at + 4 * i) as usize as *const u32) };
        }
        a
    }

    /// §36.35: the walk of the car vector `vec` of `(link, dir)` in the
    /// container `kind` (layout `l`) of the sub-step's `this`, for `need`.
    /// With [`WALK`] fast: the container window (validated once per frame,
    /// [`refresh`] out of line) and [`walk_fast`]'s raw reads; if the
    /// window is invalid this frame, the checked path, and `true` is
    /// returned (the caller counts it). With [`WALK`] checked: the checked
    /// path, `false`. The checked path is [`census_vector`] through the
    /// per-tick fail-closed reader (every count, as before §36.35).
    ///
    /// Only call it from a body of a sub-step site (#7, #12, #13) with the
    /// call's `this` and its arguments, on the main thread.
    #[inline(always)]
    pub fn walk(
        kind: usize,
        l: &VecLayout,
        this: u32,
        link: u32,
        dir: u32,
        vec: u32,
        need: Need,
    ) -> (Result<VecCount, Refusal>, bool) {
        let Some(win) = WINDOWS.get(kind) else {
            return (checked(l, this, link, dir, vec), false);
        };
        let fast = WALK.load(core::sync::atomic::Ordering::Relaxed) == WALK_FAST;
        // SAFETY: `this` is the callee's `this` of a sub-step call (the
        // sub-step body read its container words to make this call). The
        // window is validated this frame for `this` before any record is
        // read raw, and every vector of the container is the game's own,
        // whose `[begin, end)` the game reads in every sub-step
        // (compaction #1, the sorts, the pre-pass) and in this call, on
        // this thread, with no game code running between that call and
        // this walk (§36.35).
        unsafe {
            walk_in(
                win,
                &RawProcess,
                fast,
                l,
                (this, link, dir, vec),
                need,
                || refresh(kind, l, this),
                || checked(l, this, link, dir, vec),
            )
        }
    }

    /// The window's slow path: one validation through the per-tick
    /// fail-closed reader (about once per cartraffic frame and kind).
    #[cold]
    #[inline(never)]
    fn refresh(kind: usize, l: &VecLayout, this: u32) -> Option<Win> {
        let w = WINDOWS.get(kind)?;
        crate::memory::live::with_tick_memory(|m| {
            w.refresh(m, &|a, n| m.readable_len(a, n), l, this)
        })
    }

    /// The checked path: [`census_vector`] through the per-tick
    /// fail-closed reader.
    #[inline(never)]
    fn checked(
        l: &VecLayout,
        this: u32,
        link: u32,
        dir: u32,
        vec: u32,
    ) -> Result<VecCount, Refusal> {
        crate::memory::live::with_tick_memory(|m| census_vector(m, l, this, link, dir, vec))
    }

    /// §36.35.8: the container `kind` of the sub-step's `this` (the cull
    /// site): with [`WALK`] fast the window (refreshed if stale), else, or
    /// if the window is invalid, `{begin, end}` through the per-tick
    /// fail-closed reader with the count of [`census_vector`] (`(end −
    /// begin) / stride`). `None` if neither can be read.
    #[must_use]
    pub fn container(kind: usize, l: &VecLayout, this: u32) -> Option<Win> {
        if WALK.load(core::sync::atomic::Ordering::Relaxed) == WALK_FAST
            && let Some(win) = WINDOWS.get(kind)
        {
            // SAFETY: `this` is the callee's `this` of a sub-step call.
            let w = unsafe { win.get(&RawProcess, l, this, || refresh(kind, l, this)) };
            if w.is_some() {
                return w;
            }
        }
        container_checked(l, this)
    }

    /// The checked container read of [`container`].
    #[inline(never)]
    fn container_checked(l: &VecLayout, this: u32) -> Option<Win> {
        let a = this.checked_add(l.array_off)?;
        let mut be = [0u32; 2];
        if !crate::memory::live::with_tick_memory(|m| {
            crate::memory::EngineMemoryExt::read_slice(m, a, &mut be)
        }) {
            return None;
        }
        let [b, e] = be;
        if e < b || l.stride == 0 {
            return None;
        }
        Some(Win {
            base: b,
            count: (e - b) / l.stride,
        })
    }

    /// Start of a slot-37 call with the census or two-rate installed (main
    /// thread): both windows are validated again before their first use.
    pub fn frame_begin() {
        super::invalidate_windows();
    }

    /// The common body: the bucket, the census (the §36.35 walk, every
    /// count), the cells.
    #[inline(always)]
    fn census_body(kind: usize, l: &VecLayout, this: u32, at: u32) {
        let Some(b) = Bucket::counted(super::BUCKET.load(core::sync::atomic::Ordering::Relaxed))
        else {
            CENSUS.outside(kind);
            return;
        };
        let a = args(at);
        let (r, fell_back) = walk(kind, l, this, a[1], a[2], a[3], Need::All);
        if fell_back {
            CENSUS.checked(kind);
        }
        if let Some(t) = STILL.get(kind) {
            CENSUS.record(t, kind, b, a[1], a[2], r);
        }
    }

    /// # Safety
    /// Only called by [`census_links_stub`] with the call's `this` and a
    /// pointer to its four stack arguments.
    unsafe extern "stdcall" fn census_links_body(this: u32, at: u32) {
        census_body(0, &LINKS, this, at);
    }

    /// # Safety
    /// As [`census_links_body`], for [`census_boxes_stub`].
    unsafe extern "stdcall" fn census_boxes_body(this: u32, at: u32) {
        census_body(1, &BOXES, this, at);
    }

    /// Start of a cartraffic sub-step in bucket `b` (slot-37 stub, main
    /// thread; `flags` = the frame's instruments): the bucket, and with the
    /// census on a first or later sub-step the table swap of both kinds.
    pub fn begin_substep(b: Bucket, flags: u32) {
        super::set_bucket(b);
        if flags & super::FLAG_FROZEN != 0 && matches!(b, Bucket::First | Bucket::Later) {
            for t in &STILL {
                t.begin();
            }
        }
    }

    /// End of a slot-37 call with the instruments installed (main
    /// thread): the bucket back to outside, the census and site cells taken
    /// and folded with the frame (`car`: the cartraffic instance).
    #[inline(never)]
    pub fn end_frame(car: bool, f: &super::ProbeFrame) {
        super::set_bucket(Bucket::Outside);
        let c = CENSUS.take();
        let s = super::take_site_cells();
        super::STATS.record_frame(car, f, &c, &s);
    }

    /// x86 stub tests, run from the sequential live test in `runtime`.
    #[cfg(test)]
    pub(crate) mod tests {
        use core::sync::atomic::{AtomicU32, Ordering};

        use super::super::{
            Bucket, CENSUS, Field, SITE_CALLS, SITE_HI, SITE_LO, SLOTS, STILL, WALK, WALK_CHECKED,
            WALK_FAST, WINDOWS, invalidate_windows, set_bucket, take_site_cells,
        };
        use super::{ROW_BOXES, ROW_LINKS, SITE_ORIG, T};
        use crate::substep_skip::{CULL_CELLS, CULL_SITE};

        /// One call through [`probe_call`]: inputs and what came back.
        #[repr(C)]
        #[derive(Clone, Copy, Debug, Default)]
        struct Probe {
            stub: u32,      // 0
            nargs: u32,     // 4
            args: [u32; 5], // 8
            ecx_in: u32,    // 28
            eax_in: u32,    // 32
            eax: u32,       // 36
            ebx: u32,       // 40
            esi: u32,       // 44
            edi: u32,       // 48
            ebp: u32,       // 52
            esp_delta: u32, // 56: esp after the call minus esp before the pushes
            ecx: u32,       // 60
            edx: u32,       // 64
        }

        const EBX: u32 = 0x0B0B_0B0B;
        const ESI: u32 = 0x0515_1515;
        const EDI: u32 = 0x0D1D_1D1D;
        const EBP: u32 = 0x0EBE_BEBE;

        static PROBE: AtomicU32 = AtomicU32::new(0);
        static SP0: AtomicU32 = AtomicU32::new(0);
        static SP1: AtomicU32 = AtomicU32::new(0);

        /// A fake call site (as in `substep_skip::live::tests`): pushes
        /// `nargs` arguments (`args[0]` nearest the return address), loads
        /// markers into `ebx/esi/edi/ebp`, `eax_in` / `ecx_in`, `call stub`,
        /// then records every register and the stack pointer change.
        #[unsafe(naked)]
        unsafe extern "C" fn probe_call(_p: *mut Probe) {
            core::arch::naked_asm!(
                "push ebp",
                "push ebx",
                "push esi",
                "push edi",
                "mov edx, dword ptr [esp + 20]",
                "mov dword ptr [{pp}], edx",
                "mov dword ptr [{sp0}], esp",
                "mov ecx, dword ptr [edx + 4]",
                "2:",
                "test ecx, ecx",
                "jz 3f",
                "push dword ptr [edx + ecx*4 + 4]",
                "dec ecx",
                "jmp 2b",
                "3:",
                "mov ebx, {ebx}",
                "mov esi, {esi}",
                "mov edi, {edi}",
                "mov ebp, {ebp}",
                "mov eax, dword ptr [edx + 32]",
                "mov ecx, dword ptr [edx + 28]",
                "call dword ptr [edx]",
                "mov dword ptr [{sp1}], esp",
                "mov esp, dword ptr [{sp0}]",
                "push eax",
                "mov eax, dword ptr [{pp}]",
                "mov dword ptr [eax + 40], ebx",
                "mov dword ptr [eax + 44], esi",
                "mov dword ptr [eax + 48], edi",
                "mov dword ptr [eax + 52], ebp",
                "mov dword ptr [eax + 60], ecx",
                "mov dword ptr [eax + 64], edx",
                "pop ecx",
                "mov dword ptr [eax + 36], ecx",
                "mov ecx, dword ptr [{sp1}]",
                "sub ecx, dword ptr [{sp0}]",
                "mov dword ptr [eax + 56], ecx",
                "pop edi",
                "pop esi",
                "pop ebx",
                "pop ebp",
                "ret",
                pp = sym PROBE,
                sp0 = sym SP0,
                sp1 = sym SP1,
                ebx = const EBX,
                esi = const ESI,
                edi = const EDI,
                ebp = const EBP,
            )
        }

        fn probe(stub: u32, this: u32, args: &[u32]) -> Probe {
            let mut p = Probe {
                stub,
                nargs: args.len() as u32,
                ecx_in: this,
                eax_in: 0x00EA_A5ED,
                ..Probe::default()
            };
            p.args[..args.len()].copy_from_slice(args);
            // SAFETY: `stub` is one of the stubs under test, with
            // `args.len()` stack arguments it pops itself.
            unsafe { probe_call(&raw mut p) };
            p
        }

        const MARKER: u32 = 0x600D_F00D;
        static CALLS: AtomicU32 = AtomicU32::new(0);
        static SEEN: [AtomicU32; 6] = [const { AtomicU32::new(0) }; 6];
        static RET: AtomicU32 = AtomicU32::new(MARKER);

        fn seen(this: u32, a: &[u32]) -> u32 {
            CALLS.fetch_add(1, Ordering::SeqCst);
            SEEN[0].store(this, Ordering::SeqCst);
            for (d, v) in SEEN[1..].iter().zip(a) {
                d.store(*v, Ordering::SeqCst);
            }
            // Burn a little time so the tick sum is clearly above 0.
            let mut x = 0u32;
            for i in 0..2_000u32 {
                x = core::hint::black_box(x.wrapping_add(i));
            }
            core::hint::black_box(x);
            RET.load(Ordering::SeqCst)
        }
        unsafe extern "thiscall" fn f0(t: u32) -> u32 {
            seen(t, &[])
        }
        unsafe extern "thiscall" fn f4(t: u32, a: u32) -> u32 {
            seen(t, &[a])
        }
        unsafe extern "thiscall" fn f8(t: u32, a: u32, b: u32) -> u32 {
            seen(t, &[a, b])
        }
        unsafe extern "thiscall" fn f16(t: u32, a: u32, b: u32, c: u32, d: u32) -> u32 {
            seen(t, &[a, b, c, d])
        }
        unsafe extern "thiscall" fn f20(t: u32, a: u32, b: u32, c: u32, d: u32, e: u32) -> u32 {
            seen(t, &[a, b, c, d, e])
        }

        fn callee(n: usize) -> u32 {
            let f = |p: *const ()| p as usize as u32;
            match n {
                0 => f(f0 as *const ()),
                1 => f(f4 as *const ()),
                2 => f(f8 as *const ()),
                4 => f(f16 as *const ()),
                _ => f(f20 as *const ()),
            }
        }

        fn ticks(row: usize, b: Bucket) -> u64 {
            let i = row * SLOTS + b as usize;
            u64::from(SITE_LO[i].load(Ordering::SeqCst))
                | (u64::from(SITE_HI[i].load(Ordering::SeqCst)) << 32)
        }

        /// A fake vehicle: links array of 4 records (stride 0x38), boxes
        /// array of 2 records (stride 0x40), and the entries.
        #[repr(C, align(16))]
        struct World {
            veh: [u32; 0x240 / 4],
            links: [u32; 4 * 0x38 / 4],
            boxes: [u32; 2 * 0x40 / 4],
            e1: [[u32; 5]; 4],
            e2: [[u32; 5]; 2],
        }

        /// The timed stubs of every cleanup shape, the timed cull stub and
        /// the census stubs.
        #[allow(clippy::too_many_lines)]
        pub(crate) fn stub_round_trip() {
            const THIS: u32 = 0x1234_5678;
            // Timed stubs: #1 (`ret`), #23 (`ret 4`), #14 (`ret 8`), #7
            // (`ret 0x10`), #11 (`ret 0x14`). The cells are reset first;
            // each call must add exactly one call and a non-zero tick sum
            // in the bucket set, and nothing in any other bucket.
            for (row, b) in [
                (0usize, Bucket::First),
                (13, Bucket::Later),
                (10, Bucket::Unknown),
                (5, Bucket::First),
                (7, Bucket::Later),
            ] {
                let n = usize::from(T[row].stack_bytes / 4);
                SITE_ORIG[row].store(callee(n), Ordering::SeqCst);
                let _ = take_site_cells();
                CALLS.store(0, Ordering::SeqCst);
                RET.store(MARKER, Ordering::SeqCst);
                set_bucket(b);
                let args = [0xA1, 0xA2, 0xA3, 0xA4, 0xA5];
                let p = probe(super::TIMED_STUBS[row] as usize as u32, THIS, &args[..n]);
                set_bucket(Bucket::Outside);
                assert_eq!(CALLS.load(Ordering::SeqCst), 1, "row {row}: original once");
                assert_eq!(SEEN[0].load(Ordering::SeqCst), THIS, "ecx");
                for (i, a) in args[..n].iter().enumerate() {
                    assert_eq!(SEEN[i + 1].load(Ordering::SeqCst), *a, "row {row} arg {i}");
                }
                assert_eq!(p.eax, MARKER, "row {row}: the callee's eax");
                assert_eq!(p.esp_delta, 0, "row {row}: ret {} balanced", 4 * n);
                assert_eq!((p.ebx, p.esi, p.edi, p.ebp), (EBX, ESI, EDI, EBP));
                let i = row * SLOTS + b as usize;
                assert_eq!(
                    SITE_CALLS[i].load(Ordering::SeqCst),
                    1,
                    "row {row}: one call"
                );
                assert!(ticks(row, b) > 0, "row {row}: ticks");
                let total: u32 = SITE_CALLS.iter().map(|c| c.load(Ordering::SeqCst)).sum();
                assert_eq!(total, 1, "row {row}: no other cell");
                // The taken frame has it in the bucket; Outside is dropped.
                let f = take_site_cells();
                assert_eq!(f.calls[row * 3 + b as usize], 1);
                assert!(f.ticks[row * 3 + b as usize] > 0);
            }
            // Outside: counted in slot 3, dropped by the take.
            SITE_ORIG[0].store(callee(0), Ordering::SeqCst);
            let _ = take_site_cells();
            set_bucket(Bucket::Outside);
            let _ = probe(super::TIMED_STUBS[0] as usize as u32, THIS, &[]);
            assert_eq!(SITE_CALLS[3].load(Ordering::SeqCst), 1);
            assert_eq!(take_site_cells(), super::super::SiteFrame::default());

            // The timed cull stub: a real call, eax back, counted like the
            // §36.17 counter, and timed. Results 3, 0, 0x20000: calls 3,
            // delivering 1, cars 3, odd 1.
            SITE_ORIG[CULL_SITE].store(callee(2), Ordering::SeqCst);
            let _ = take_site_cells();
            let _ = crate::substep_skip::take_cells(None);
            CALLS.store(0, Ordering::SeqCst);
            set_bucket(Bucket::Later);
            for ret in [3u32, 0, 0x0002_0000] {
                RET.store(ret, Ordering::SeqCst);
                let p = probe(addr(super::timed_cull_stub), THIS, &[0x7EC0, 9]);
                assert_eq!(p.eax, ret);
                assert_eq!(p.esp_delta, 0);
                assert_eq!((p.ebx, p.esi, p.edi, p.ebp), (EBX, ESI, EDI, EBP));
            }
            set_bucket(Bucket::Outside);
            assert_eq!(CALLS.load(Ordering::SeqCst), 3);
            assert_eq!(
                CULL_CELLS.each_ref().map(|c| c.load(Ordering::SeqCst)),
                [3, 1, 3, 1]
            );
            let i = CULL_SITE * SLOTS + Bucket::Later as usize;
            assert_eq!(SITE_CALLS[i].load(Ordering::SeqCst), 3);
            assert!(ticks(CULL_SITE, Bucket::Later) > 0);
            let _ = take_site_cells();
            let _ = crate::substep_skip::take_cells(None);
            RET.store(MARKER, Ordering::SeqCst);

            census_round_trip();
            for (slot, row) in SITE_ORIG.iter().zip(&T) {
                slot.store(row.callee_va, Ordering::SeqCst);
            }
        }

        fn addr(f: unsafe extern "C" fn()) -> u32 {
            f as usize as u32
        }

        /// The census stubs: the original runs once with `ecx` and the
        /// arguments, `eax` comes back, the stack is balanced and the
        /// callee-saved registers are kept; the counts follow the vectors
        /// (hand-walked below); the call is timed.
        fn census_round_trip() {
            SITE_ORIG[ROW_LINKS].store(callee(4), Ordering::SeqCst);
            SITE_ORIG[ROW_BOXES].store(callee(4), Ordering::SeqCst);
            let mut w = Box::new(World {
                veh: [0; 0x240 / 4],
                links: [0; 4 * 0x38 / 4],
                boxes: [0; 2 * 0x40 / 4],
                e1: [[0; 5]; 4],
                e2: [[0; 5]; 2],
            });
            let va = |p: *const u32| p as usize as u32;
            let links = va(w.links.as_ptr());
            let boxes = va(w.boxes.as_ptr());
            w.veh[0x110 / 4] = links;
            w.veh[0x114 / 4] = links + 4 * 0x38;
            w.veh[0x22c / 4] = boxes;
            w.veh[0x230 / 4] = boxes + 2 * 0x40;
            // Link 2, dir 1: vector at links + 2·0x38 + 0x18 + 0x10.
            let v1 = links + 2 * 0x38 + 0x28;
            let e1 = va(w.e1.as_ptr().cast());
            w.links[(2 * 0x38 + 0x28) / 4] = e1;
            w.links[(2 * 0x38 + 0x2c) / 4] = e1 + 4 * 20;
            // Three live entries (one moved: +4 != +0), one removed.
            let one = 1.0f32.to_bits();
            let two = 2.0f32.to_bits();
            w.e1 = [
                [one, one, 0, 0, 7],
                [one, two, 0, 0, 8],
                [two, two, 0, 0, 9],
                [one, two, 0, 0, u32::MAX],
            ];
            // Box 1, dir 0: vector at boxes + 0x40; two live, no move.
            let v2 = boxes + 0x40;
            let e2 = va(w.e2.as_ptr().cast());
            w.boxes[0x40 / 4] = e2;
            w.boxes[0x44 / 4] = e2 + 2 * 20;
            w.e2 = [[two, two, 0, 0, 3], [one, one, 0, 0, 4]];
            let _ = CENSUS.take();
            let _ = take_site_cells();
            for t in &STILL {
                t.reset();
            }
            CALLS.store(0, Ordering::SeqCst);
            // §36.35: the fast walk (the default), both windows empty and
            // their refresh counts zeroed.
            WALK.store(WALK_FAST, Ordering::SeqCst);
            invalidate_windows();
            for win in &WINDOWS {
                let _ = win.take_refreshes();
            }
            let this = core::ptr::from_ref(&w.veh) as usize as u32;
            let links_stub = addr(super::census_links_stub);
            let boxes_stub = addr(super::census_boxes_stub);
            // Links, first sub-step.
            set_bucket(Bucket::First);
            let p = probe(links_stub, this, &[0x11, 2, 1, v1]);
            assert_eq!(CALLS.load(Ordering::SeqCst), 1, "original ran once");
            assert_eq!(
                SEEN[..5]
                    .iter()
                    .map(|s| s.load(Ordering::SeqCst))
                    .collect::<Vec<_>>(),
                [this, 0x11, 2, 1, v1]
            );
            assert_eq!(p.eax, MARKER);
            assert_eq!(p.esp_delta, 0, "ret 16 balanced");
            assert_eq!((p.ebx, p.esi, p.edi, p.ebp), (EBX, ESI, EDI, EBP));
            // Boxes, first sub-step: no move.
            let p = probe(boxes_stub, this, &[0x22, 1, 0, v2]);
            assert_eq!(CALLS.load(Ordering::SeqCst), 2);
            assert_eq!(p.eax, MARKER);
            assert_eq!(p.esp_delta, 0);
            assert_eq!((p.ebx, p.esi, p.edi, p.ebp), (EBX, ESI, EDI, EBP));
            // A wrong vector (link 1 instead of 2): refused, not counted.
            let _ = probe(links_stub, this, &[0x11, 1, 1, v1]);
            assert_eq!(CALLS.load(Ordering::SeqCst), 3, "original still runs");
            // Outside a cartraffic sub-step: only the outside cell.
            set_bucket(Bucket::Outside);
            let _ = probe(boxes_stub, this, &[0x22, 1, 0, v2]);
            let c = CENSUS.take();
            // Links first: calls 2 (one refused), live dirs 1, still 0,
            // cars 3 (entries 0, 1, 2; entry 3 removed), unmoved 2
            // (entries 0 and 2), in still 0, refused shape 1.
            let g = |k, f| c.get(k, Bucket::First, f);
            assert_eq!(g(0, Field::Calls), 2);
            assert_eq!(g(0, Field::LiveDirs), 1);
            assert_eq!(g(0, Field::StillDirs), 0);
            assert_eq!(g(0, Field::Cars), 3);
            assert_eq!(g(0, Field::Unmoved), 2);
            assert_eq!(g(0, Field::StillCars), 0);
            assert_eq!(g(0, Field::RefusedShape), 1);
            // Boxes first: one call, live 2, no move: still dir 1, cars 2,
            // unmoved 2, in still 2.
            assert_eq!(g(1, Field::Calls), 1);
            assert_eq!(g(1, Field::StillDirs), 1);
            assert_eq!(g(1, Field::Cars), 2);
            assert_eq!(g(1, Field::Unmoved), 2);
            assert_eq!(g(1, Field::StillCars), 2);
            assert_eq!(c.outside, [0, 1]);
            // §36.35: every walk was fast: no checked walk counted; one
            // refresh per window (links at the first links call, boxes at
            // the first boxes call; the refused call and the outside call
            // made none).
            assert_eq!(c.checked, [0, 0]);
            assert_eq!(WINDOWS[0].take_refreshes(), 1);
            assert_eq!(WINDOWS[1].take_refreshes(), 1);
            // Timed: links 2 calls and boxes 1 call in first, boxes 1
            // outside (dropped).
            let s = take_site_cells();
            assert_eq!(s.calls[ROW_LINKS * 3], 2);
            assert_eq!(s.calls[ROW_BOXES * 3], 1);
            assert!(s.ticks[ROW_LINKS * 3] > 0 && s.ticks[ROW_BOXES * 3] > 0);
            // A later sub-step: the box direction is still twice.
            super::begin_substep(Bucket::Later, super::super::FLAG_FROZEN);
            let _ = probe(boxes_stub, this, &[0x22, 1, 0, v2]);
            set_bucket(Bucket::Outside);
            let c = CENSUS.take();
            assert_eq!(c.get(1, Bucket::Later, Field::Still2Dirs), 1);
            assert_eq!(c.get(1, Bucket::Later, Field::Still2Cars), 2);
            // §36.35: the boxes window still held (no refresh), fast.
            assert_eq!(c.checked, [0, 0]);
            assert_eq!(WINDOWS[1].take_refreshes(), 0);
            let _ = take_site_cells();
            for t in &STILL {
                t.reset();
            }
            invalid_window_block(&mut w, this, links_stub, boxes_stub, v1, v2);
        }

        /// §36.35: the links container is 3 records and 4 bytes (not a
        /// whole number of records), so the links window is invalid for
        /// the frame and the census of links takes the checked path; the
        /// boxes window is still good. Then the checked setting. Every
        /// count equals the fast walk's above.
        fn invalid_window_block(
            w: &mut World,
            this: u32,
            links_stub: u32,
            boxes_stub: u32,
            v1: u32,
            v2: u32,
        ) {
            let links = w.links.as_ptr() as usize as u32;
            w.veh[0x114 / 4] = links + 3 * 0x38 + 4;
            let _ = CENSUS.take();
            let _ = take_site_cells();
            for t in &STILL {
                t.reset();
            }
            WALK.store(WALK_FAST, Ordering::SeqCst);
            invalidate_windows();
            for win in &WINDOWS {
                let _ = win.take_refreshes();
            }
            set_bucket(Bucket::First);
            // Two links calls (link 2 dir 1, the vector of the first
            // block) and one boxes call (box 1 dir 0).
            let _ = probe(links_stub, this, &[0x11, 2, 1, v1]);
            let _ = probe(links_stub, this, &[0x11, 2, 1, v1]);
            let p = probe(boxes_stub, this, &[0x22, 1, 0, v2]);
            assert_eq!(p.esp_delta, 0);
            assert_eq!((p.ebx, p.esi, p.edi, p.ebp), (EBX, ESI, EDI, EBP));
            set_bucket(Bucket::Outside);
            let c = CENSUS.take();
            // Hand walk. The links refresh reads begin = links, end =
            // links + 0xac: 0xac % 0x38 = 4, so it fails (one refresh, the
            // window failed for `this` until the next frame); both links
            // calls take the checked path: `census_vector` sees count =
            // 0xac / 0x38 = 3, link 2 < 3, the vector matches, and counts
            // the four entries as in the first block (live 3, moved 1):
            // per call dirs 1, live 1, still 0, cars 3, unmoved 2. Two
            // calls: dirs 2, live 2, cars 6, unmoved 4; checked links 2.
            // The boxes window refreshes once and holds: box 1 dir 0, two
            // live, none moved: dirs 1, still 1, cars 2, unmoved 2, in
            // still 2; checked boxes 0.
            let g = |k, f| c.get(k, Bucket::First, f);
            assert_eq!(g(0, Field::Calls), 2);
            assert_eq!(g(0, Field::LiveDirs), 2);
            assert_eq!(g(0, Field::StillDirs), 0);
            assert_eq!(g(0, Field::Cars), 6);
            assert_eq!(g(0, Field::Unmoved), 4);
            assert_eq!(g(0, Field::RefusedShape), 0);
            assert_eq!(g(0, Field::RefusedRead), 0);
            assert_eq!(g(1, Field::Calls), 1);
            assert_eq!(g(1, Field::StillDirs), 1);
            assert_eq!(g(1, Field::Cars), 2);
            assert_eq!(g(1, Field::Unmoved), 2);
            assert_eq!(g(1, Field::StillCars), 2);
            assert_eq!(c.checked, [2, 0], "the fallback counted per call");
            assert_eq!(WINDOWS[0].take_refreshes(), 1, "no refresh per call");
            assert_eq!(WINDOWS[1].take_refreshes(), 1);
            // The checked setting: the same counts for one links call, no
            // window and no fallback counted.
            WALK.store(WALK_CHECKED, Ordering::SeqCst);
            invalidate_windows();
            set_bucket(Bucket::First);
            let _ = probe(links_stub, this, &[0x11, 2, 1, v1]);
            set_bucket(Bucket::Outside);
            let c = CENSUS.take();
            assert_eq!(c.get(0, Bucket::First, Field::Cars), 3);
            assert_eq!(c.get(0, Bucket::First, Field::Unmoved), 2);
            assert_eq!(c.checked, [0, 0]);
            assert_eq!(WINDOWS[0].take_refreshes(), 0);
            WALK.store(WALK_FAST, Ordering::SeqCst);
            invalidate_windows();
            w.veh[0x114 / 4] = links + 4 * 0x38;
            let _ = take_site_cells();
            for t in &STILL {
                t.reset();
            }
        }
    }
}

#[cfg(test)]
mod tests;
