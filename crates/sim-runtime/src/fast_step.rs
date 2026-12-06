//! §36.19 exact memos inside the car sub-step: the agent lookup and the
//! curve table. Each has `off` / `verify` / `on`.
//!
//! **Agent lookup** ([`FAST_AGENT_LOOKUP_ENV`]). The agent hash map at
//! `cartraffic + 0x1d0` is an EASTL `hash_map<u32 transIdx, cVehicleAgent>`.
//! Its find `0x7232d0` and its `operator[]` `0x728e30` run 8 to 15 times per
//! car per sub-step (§36.18). A node address is stable from its insert until
//! the erase `0x726460` or the clear `DoFreeNodes` `0x725950` frees it
//! (exhaustive image search, listings of 2026-12-03). [`AgentMemo`] is a
//! direct-indexed table `transIdx → {node, &bucket}` in `.bss`. An entry is
//! valid while its generation equals the table generation and the map's
//! bucket array `[map+4]` and bucket count `[map+8]` equal the saved values.
//! Four entry detours: the find and `operator[]` front ends answer from the
//! table; the erase and clear front ends invalidate and tail-jump.
//!
//! **Curve table** ([`FAST_CURVE_TABLE_ENV`]). `0x6c68e0` builds the 10
//! cumulative chord lengths of a cubic Bézier from its 48 input bytes. The
//! result is a pure function of those bytes, of the MXCSR control bits and
//! of three read-only constants. [`CurveMemo`] is a set-associative cache
//! keyed by the 48 bytes, flushed when the MXCSR control bits change. The
//! set is chosen by a hash of the 48 bytes ([`CurveIndex::ContentBig`], the
//! default, 8,192 sets × 4 ways, §36.24: a junction curve shared by many
//! cars is one entry) or, for comparison, by the `outTbl` ADDRESS
//! ([`CurveIndex::Dest`], 4,096 sets × 4 ways, §36.22) or by the §36.19
//! content hash ([`CurveIndex::Content`], 1,024 sets × 2 ways). Either way
//! a hit needs the 48 bytes to be byte-equal to the stored key. The whole
//! memo is zero-initialised (`.bss`, §36.24): no field has a non-zero
//! initial value.
//!
//! **Modes.** `verify`: the original always runs and the game always gets
//! its result; ours is compared and every mismatch is counted (the first
//! few are kept with their inputs). `on`: a valid table entry answers and
//! the original runs only on a miss.
//!
//! **Scope.** Both memos are active only inside the cartraffic `DtUpdate`
//! (the slot-8 hook sets the active word before the original and clears it
//! after), only on the main thread (TEB thread id at `fs:[0x24]`), and only
//! while the kill switch is clear (the front ends read the kill switch
//! themselves). Everything else passes straight to the original. The
//! erase and clear front ends invalidate whenever their map is the car map,
//! active or not, so the table never holds a freed node.
//!
//! **Counting.** Plain `u32` cells, incremented by the front ends (main
//! thread: plain `inc`; paths other threads can reach: `lock inc`), taken
//! and folded into 64-bit counters once per cartraffic frame by
//! [`FastStats::fold`] (`#[inline(never)]`, every add through
//! [`crate::car_step::add64`]).
//!
//! Everything here except [`live`] is portable and allocation-free.

use core::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use crate::car_step::add64;

/// Environment variable: `verify` or `on` installs the agent lookup memo
/// (`off` or unset: nothing installed).
pub const FAST_AGENT_LOOKUP_ENV: &str = "SC13_FAST_AGENT_LOOKUP";
/// Environment variable: `verify` or `on` installs the curve table memo
/// (`off` or unset: nothing installed).
pub const FAST_CURVE_TABLE_ENV: &str = "SC13_FAST_CURVE_TABLE";
/// Environment variable: `content_big` (default), `content` or `dest`, the
/// curve memo's set index (§36.22, §36.24). Valid only with
/// [`FAST_CURVE_TABLE_ENV`].
pub const FAST_CURVE_INDEX_ENV: &str = "SC13_FAST_CURVE_INDEX";

/// How the curve memo picks a set (§36.22, §36.24). The key is the 48
/// input bytes in all three. The word values are what the hit path reads
/// (`0` stays `Dest`, the zero-initialised word before any arm).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum CurveIndex {
    /// A multiplicative hash of the `outTbl` address: [`CURVE_SETS`] sets ×
    /// [`CURVE_WAYS`] ways (§36.22). The hand-written hit path serves it in
    /// `on`.
    Dest = 0,
    /// A hash of the 48 input bytes: [`CURVE_CONTENT_SETS`] sets ×
    /// [`CURVE_CONTENT_WAYS`] ways, exactly the §36.19 geometry and
    /// replacement (kept for comparison; every call goes through the Rust
    /// body).
    Content = 1,
    /// [`curve_big_hash`] of the 48 input bytes: [`CURVE_BIG_SETS`] sets ×
    /// [`CURVE_BIG_WAYS`] ways, the §36.22 per-set pointer replacement
    /// (§36.24). The hand-written hit path serves it in `on`.
    #[default]
    ContentBig = 2,
}

impl CurveIndex {
    /// `content_big`, `content` or `dest` (ASCII case-insensitive, spaces
    /// trimmed).
    #[must_use]
    pub fn parse(v: &str) -> Option<Self> {
        let v = v.trim();
        if v.eq_ignore_ascii_case("dest") {
            Some(Self::Dest)
        } else if v.eq_ignore_ascii_case("content") {
            Some(Self::Content)
        } else if v.eq_ignore_ascii_case("content_big") {
            Some(Self::ContentBig)
        } else {
            None
        }
    }

    /// The name in the environment and in the log.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Dest => "dest",
            Self::Content => "content",
            Self::ContentBig => "content_big",
        }
    }

    /// The index of a word (`Dest` for anything unknown; the hit path sends
    /// an unknown word to the Rust body).
    #[must_use]
    pub const fn from_word(v: u32) -> Self {
        match v {
            1 => Self::Content,
            2 => Self::ContentBig,
            _ => Self::Dest,
        }
    }

    /// `(sets, ways)` in use.
    #[must_use]
    pub const fn geometry(self) -> (usize, usize) {
        match self {
            Self::Dest => (CURVE_SETS, CURVE_WAYS),
            Self::Content => (CURVE_CONTENT_SETS, CURVE_CONTENT_WAYS),
            Self::ContentBig => (CURVE_BIG_SETS, CURVE_BIG_WAYS),
        }
    }

    /// `true` if the `on` hits are answered by the hand-written, call-free
    /// hit path of `live::curve_detour` (`dest`, `content_big`); `false`:
    /// through the Rust body (`content`).
    #[must_use]
    pub const fn hit_path(self) -> bool {
        !matches!(self, Self::Content)
    }
}

/// The curve memo geometry for the log: `4096 sets x 4 ways by outTbl
/// address` / `1024 sets x 2 ways by input bytes` / `8192 sets x 4 ways by
/// input bytes`.
pub struct CurveGeometry(pub CurveIndex);

impl core::fmt::Display for CurveGeometry {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let (sets, ways) = self.0.geometry();
        write!(
            f,
            "index {}: {sets} sets x {ways} ways by {}",
            self.0.name(),
            match self.0 {
                CurveIndex::Dest => "outTbl address",
                CurveIndex::Content | CurveIndex::ContentBig => "input bytes",
            }
        )
    }
}

/// A memo's mode. The value is what the front ends read in the active word.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum FastMode {
    /// Not installed.
    #[default]
    Off = 0,
    /// A table hit answers; the original runs only on a miss.
    On = 1,
    /// The original always runs and its result is returned; ours is
    /// compared and counted.
    Verify = 2,
}

impl FastMode {
    /// `verify`, `on` or `off` (ASCII case-insensitive, spaces trimmed).
    #[must_use]
    pub fn parse(v: &str) -> Option<Self> {
        let v = v.trim();
        if v.eq_ignore_ascii_case("verify") {
            Some(Self::Verify)
        } else if v.eq_ignore_ascii_case("on") {
            Some(Self::On)
        } else if v.eq_ignore_ascii_case("off") {
            Some(Self::Off)
        } else {
            None
        }
    }

    /// The name in the environment and in the log.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::On => "on",
            Self::Verify => "verify",
        }
    }

    /// `true` unless [`Self::Off`].
    #[must_use]
    pub const fn requested(self) -> bool {
        !matches!(self, Self::Off)
    }

    /// The mode of an active / armed word (`Off` for anything unknown).
    #[must_use]
    pub const fn from_word(v: u32) -> Self {
        match v {
            1 => Self::On,
            2 => Self::Verify,
            _ => Self::Off,
        }
    }
}

/// The session's memo settings.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FastStepConfig {
    /// [`FAST_AGENT_LOOKUP_ENV`].
    pub agent: FastMode,
    /// [`FAST_CURVE_TABLE_ENV`].
    pub curve: FastMode,
    /// [`FAST_CURVE_INDEX_ENV`] (only meaningful with `curve` requested).
    pub curve_index: CurveIndex,
}

/// An invalid memo setting.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FastEnvError {
    /// Variable name.
    pub var: &'static str,
    /// Raw value.
    pub value: String,
    /// What was expected.
    pub expected: &'static str,
}

/// [`FastEnvError::expected`] of a mode variable.
const EXPECT_MODE: &str = "expected verify or on (off or unset = not installed)";
/// [`FastEnvError::expected`] of a bad [`FAST_CURVE_INDEX_ENV`].
const EXPECT_INDEX: &str = "expected content_big, content or dest";
/// [`FastEnvError::expected`] of [`FAST_CURVE_INDEX_ENV`] without the memo.
const EXPECT_INDEX_ALONE: &str = "valid only with SC13_FAST_CURVE_TABLE=verify or on";

impl core::fmt::Display for FastEnvError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{}={:?}: {}", self.var, self.value, self.expected)
    }
}

impl FastStepConfig {
    /// Reads [`FAST_AGENT_LOOKUP_ENV`], [`FAST_CURVE_TABLE_ENV`] and
    /// [`FAST_CURVE_INDEX_ENV`] (`get` = variable lookup). The two memos
    /// are independent of each other and of every other setting; valid on
    /// any preset.
    ///
    /// # Errors
    /// The first mode that is not `verify`, `on` or `off`; an index that is
    /// not `content_big`, `content` or `dest`; an index without the curve
    /// memo requested.
    pub fn from_env(get: impl Fn(&str) -> Option<String>) -> Result<Self, FastEnvError> {
        let read = |var: &'static str| -> Result<FastMode, FastEnvError> {
            match get(var) {
                None => Ok(FastMode::Off),
                Some(v) => FastMode::parse(&v).ok_or(FastEnvError {
                    var,
                    value: v,
                    expected: EXPECT_MODE,
                }),
            }
        };
        let agent = read(FAST_AGENT_LOOKUP_ENV)?;
        let curve = read(FAST_CURVE_TABLE_ENV)?;
        let curve_index = match get(FAST_CURVE_INDEX_ENV) {
            None => CurveIndex::ContentBig,
            Some(v) => {
                let var = FAST_CURVE_INDEX_ENV;
                let Some(i) = CurveIndex::parse(&v) else {
                    return Err(FastEnvError {
                        var,
                        value: v,
                        expected: EXPECT_INDEX,
                    });
                };
                if !curve.requested() {
                    return Err(FastEnvError {
                        var,
                        value: v,
                        expected: EXPECT_INDEX_ALONE,
                    });
                }
                i
            }
        };
        Ok(Self {
            agent,
            curve,
            curve_index,
        })
    }

    /// `true` if either memo is requested.
    #[must_use]
    pub const fn requested(&self) -> bool {
        self.agent.requested() || self.curve.requested()
    }

    /// `true` if the game may get a memo's answer instead of the
    /// original's (either memo `on`). `verify` always returns the
    /// original's result, like the §36.17 cull counter, so it keeps a
    /// session pure vanilla; `on` does not until a verify run has shown it
    /// exact.
    #[must_use]
    pub const fn answers_from_memo(&self) -> bool {
        matches!(self.agent, FastMode::On) || matches!(self.curve, FastMode::On)
    }
}

impl core::fmt::Display for FastStepConfig {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "agent lookup {}, curve table {}",
            self.agent.name(),
            self.curve.name()
        )?;
        if self.curve.requested() {
            write!(f, " (index {})", self.curve_index.name())?;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Facts about the game's code. ONE place: every value the memos and their
// front ends rely on. [V] = read in the image (§36.18 and the listings of
// 2026-12-03, Windows machine, image only).

/// The agent hash map and its four functions (§36.19).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AgentFacts {
    /// `cTransportVehicle + 0x1d0`: the map (`ecx` of every call) [V].
    pub map_offset: u32,
    /// `[map + 4]`: bucket array, `count + 1` dwords, the last one the
    /// sentinel [V].
    pub buckets_offset: u32,
    /// `[map + 8]`: bucket count, at least 1 [V].
    pub count_offset: u32,
    /// `buckets[count]`, the node a miss returns (`0xFFFFFFFF`) [V].
    pub sentinel: u32,
    /// Node `+0`: the `u32` key [V].
    pub node_key_offset: u32,
    /// Node `+4`: the inline agent; `operator[]` returns `node + 4` [V].
    pub node_value_offset: u32,
    /// Find `0x7232d0`: `__thiscall(map; iter* out, const u32* key)`,
    /// one `ret 8`, `eax = out`, `edx = out->node`, `ecx = out->bucket`
    /// on return; no caller reads `ecx` / `edx` [V].
    pub find_stack_bytes: u32,
    /// `operator[]` `0x728e30`: `__thiscall(map; const u32* key)`, one
    /// `ret 4`, `eax = node + 4` [V].
    pub index_stack_bytes: u32,
    /// Bytes `bucket = key % count` steps by (`u32` node pointers, `div`
    /// unsigned) [V].
    pub bucket_stride: u32,
    /// Flush the whole table at every cartraffic frame. `false`: the
    /// exhaustive search found no node free outside erase and clear (the
    /// `~hashtable` path also goes through clear) [V], so entries persist.
    pub flush_each_frame: bool,
}

/// The agent map facts of 10.3.6.0.
pub const AGENT_FACTS: AgentFacts = AgentFacts {
    map_offset: 0x1d0,
    buckets_offset: 4,
    count_offset: 8,
    sentinel: 0xFFFF_FFFF,
    node_key_offset: 0,
    node_value_offset: 4,
    find_stack_bytes: 8,
    index_stack_bytes: 4,
    bucket_stride: 4,
    flush_each_frame: false,
};

impl AgentFacts {
    /// `true` if a find result `(node, bucket)` for `key` on a map with
    /// `buckets` / `count` is a found node (cacheable): not the sentinel,
    /// not null, and the bucket pointer is exactly `&buckets[key % count]`.
    /// A miss is `{buckets[count], &buckets[count]}` and fails the bucket
    /// test as well as the sentinel test.
    #[must_use]
    pub const fn is_found(
        &self,
        node: u32,
        bucket: u32,
        key: u32,
        buckets: u32,
        count: u32,
    ) -> bool {
        count != 0
            && node != self.sentinel
            && node != 0
            && bucket == buckets.wrapping_add(self.bucket_stride.wrapping_mul(key % count))
    }
}

/// The curve table function `0x6c68e0` (§36.19).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CurveFacts {
    /// Input: 12 `f32` (`x0..x3, y0..y3, z0..z3`), read only [V].
    pub in_words: usize,
    /// Output: `outTbl[0..9]`, each written once [V].
    pub out_words: usize,
    /// `(const f32* bez, f32* outTbl)`, one `ret 8`, `ecx` never read [V].
    pub stack_bytes: u32,
    /// On return `eax = entry_esp - 0xc` (a dead-frame pointer), `ecx =
    /// bez`, `edx` untouched, x87 stack balanced, `xmm0..xmm6` clobbered,
    /// `xmm7` kept [V]. A hit reproduces `eax`, `ecx`, `edx` and `xmm7`.
    pub eax_below_entry_esp: u32,
    /// MXCSR bits that change the result: all but the six sticky exception
    /// flags (bits 0..5) [V: SSE scalar maths only; the x87 control word
    /// does not matter].
    pub mxcsr_control_mask: u32,
}

/// The curve table facts of 10.3.6.0.
pub const CURVE_FACTS: CurveFacts = CurveFacts {
    in_words: CURVE_IN_WORDS,
    out_words: CURVE_OUT_WORDS,
    stack_bytes: 8,
    eax_below_entry_esp: 0xc,
    mxcsr_control_mask: 0xFFC0,
};

// ---------------------------------------------------------------------------
// Agent lookup memo.

/// Keys the agent table covers (`transIdx` seen live: 17 to 9,910 in a pool
/// of 9,925 slots). Larger keys pass through, counted.
pub const AGENT_KEYS: u32 = 16_384;

/// One table entry: 16 bytes (the front ends index it with `shl 4`).
#[repr(C, align(16))]
#[derive(Debug)]
pub struct AgentSlot {
    /// Found node.
    pub node: AtomicU32,
    /// `&buckets[key % count]`, as the original wrote it.
    pub bucket: AtomicU32,
    /// Table generation the entry belongs to (`0` = empty).
    pub epoch: AtomicU32,
    _pad: AtomicU32,
}

impl AgentSlot {
    const fn new() -> Self {
        Self {
            node: AtomicU32::new(0),
            bucket: AtomicU32::new(0),
            epoch: AtomicU32::new(0),
            _pad: AtomicU32::new(0),
        }
    }
}

const _: () = assert!(core::mem::size_of::<AgentSlot>() == 16);

/// Agent memo cells (indices into [`AgentMemo::cells`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum AgentCell {
    /// Find answered from the table (`on`) or matching (`verify`).
    FindHit = 0,
    /// Find with no valid entry.
    FindMiss,
    /// Found results stored.
    FindStored,
    /// Original returned "not found" (never cached).
    FindNotFound,
    /// `verify`: the table disagreed with the original (or `on`: a stale
    /// entry caught by the slow path).
    FindMismatch,
    /// `verify`: the original's `eax` was not `out`.
    FindEaxNotOut,
    /// Pass-through: memo inactive (outside the cartraffic frame, kill
    /// switch, disarmed, poisoned).
    FindInactive,
    /// Pass-through: `ecx` is not the car map (drone, boat, other).
    FindOtherMap,
    /// Pass-through: not the main thread.
    FindThread,
    /// Pass-through: key at or above [`AGENT_KEYS`].
    FindRange,
    /// `on`: a valid entry whose node no longer holds the key (`[node] !=
    /// key`); the original ran.
    FindInsane,
    /// `operator[]` answered from the table / matching (`verify`).
    IndexHit,
    /// `operator[]` with no valid entry (the original ran; its find fills
    /// the table).
    IndexMiss,
    /// `verify`: `node + 4` of the table differs from the original's `eax`.
    IndexMismatch,
    /// `operator[]` pass-through: inactive.
    IndexInactive,
    /// `operator[]` pass-through: other map.
    IndexOtherMap,
    /// `operator[]` pass-through: not the main thread.
    IndexThread,
    /// `operator[]` pass-through: key out of range.
    IndexRange,
    /// `operator[]`, `on`: `[node] != key`; the original ran.
    IndexInsane,
    /// Bucket array or count changed: table flushed, map words re-saved.
    BucketFlush,
    /// Erase calls (any map).
    EraseCalls,
    /// Erase calls on the car map.
    EraseCar,
    /// Erase on the car map from another thread (poison).
    EraseForeign,
    /// Clear calls (any map).
    ClearCalls,
    /// Clear calls on the car map (`ecx` or the saved bucket array).
    ClearCar,
    /// Clear on the car map from another thread (poison).
    ClearForeign,
    /// Poison cleared by a flush at the start of a cartraffic frame.
    PoisonFlush,
    /// Flush at the start of a frame ([`AgentFacts::flush_each_frame`]).
    FrameFlush,
    /// Flush because the cartraffic object or its map moved.
    IdentFlush,
}

/// Number of [`AgentCell`]s.
pub const AGENT_CELLS: usize = AgentCell::IdentFlush as usize + 1;

/// Agent mismatch records kept with their inputs.
pub const AGENT_RECORDS: usize = 4;
/// Words per agent mismatch record: front end (0 find, 1 `operator[]`),
/// map, key, table node, table bucket (`0` for `operator[]`), original
/// node (`eax - 4` for `operator[]`), original bucket.
pub const AGENT_RECORD_WORDS: usize = 7;

/// The agent memo (one static instance; the front ends address its fields
/// by offset).
#[repr(C)]
#[derive(Debug)]
pub struct AgentMemo {
    /// `transIdx → {node, &bucket, epoch}`.
    pub table: [AgentSlot; AGENT_KEYS as usize],
    /// The front ends' switch: `0` = pass through, else the
    /// [`FastMode`] value. Set at the start of a cartraffic frame, cleared
    /// at its end, by a foreign-thread erase / clear and by disarm.
    pub active: AtomicU32,
    /// Table generation (`>= 1` once armed); a flush adds 1.
    pub epoch: AtomicU32,
    /// Saved `[map + 4]`.
    pub buckets: AtomicU32,
    /// Saved `[map + 8]`.
    pub count: AtomicU32,
    /// The installed mode while armed (`0` = disarmed).
    pub armed: AtomicU32,
    /// `1` after a foreign-thread erase / clear on the car map: the next
    /// cartraffic frame flushes before it activates.
    pub poison: AtomicU32,
    /// Counter cells ([`AgentCell`]).
    pub cells: [AtomicU32; AGENT_CELLS],
    /// Mismatch records ([`AGENT_RECORD_WORDS`] each).
    pub records: [[AtomicU32; AGENT_RECORD_WORDS]; AGENT_RECORDS],
    /// Mismatches recorded so far (may exceed [`AGENT_RECORDS`]).
    pub records_n: AtomicU32,
}

/// What [`AgentMemo::before_call`] saw.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AgentBefore {
    /// The valid table entry `(node, bucket)` for the key, if any.
    pub cached: Option<(u32, u32)>,
    /// The generation read before the original ran (a store is tagged
    /// with it, so a flush during the call leaves the entry invalid).
    pub epoch: u32,
    /// The key is below [`AGENT_KEYS`].
    pub in_range: bool,
}

#[inline]
fn bump(c: &AtomicU32) {
    // Main thread only: a plain read-modify-write, like the front ends'
    // `inc`.
    c.store(c.load(Ordering::Relaxed).wrapping_add(1), Ordering::Relaxed);
}

/// Above this generation the next frame start clears the table and
/// restarts at 1 (never reached in practice; keeps generation 0 unused).
pub const GEN_WRAP: u32 = 0xF000_0000;

impl Default for AgentMemo {
    fn default() -> Self {
        Self::new()
    }
}

impl AgentMemo {
    /// Empty and disarmed (generation 0: nothing can match).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            table: [const { AgentSlot::new() }; AGENT_KEYS as usize],
            active: AtomicU32::new(0),
            epoch: AtomicU32::new(0),
            buckets: AtomicU32::new(0),
            count: AtomicU32::new(0),
            armed: AtomicU32::new(0),
            poison: AtomicU32::new(0),
            cells: [const { AtomicU32::new(0) }; AGENT_CELLS],
            records: [const { [const { AtomicU32::new(0) }; AGENT_RECORD_WORDS] }; AGENT_RECORDS],
            records_n: AtomicU32::new(0),
        }
    }

    /// Increments one cell (main thread).
    pub fn bump(&self, c: AgentCell) {
        if let Some(cell) = self.cells.get(c as usize) {
            bump(cell);
        }
    }

    /// A cell's current value.
    #[must_use]
    pub fn cell(&self, c: AgentCell) -> u32 {
        self.cells
            .get(c as usize)
            .map_or(0, |v| v.load(Ordering::Relaxed))
    }

    /// Empties the table, the saved map words, the cells and the records,
    /// and arms `mode` (`Off` disarms). Admit / tests only (not the
    /// front ends' thread).
    pub fn arm(&self, mode: FastMode) {
        self.active.store(0, Ordering::Release);
        self.armed.store(0, Ordering::Release);
        self.clear_table();
        self.epoch.store(1, Ordering::Release);
        self.buckets.store(0, Ordering::Relaxed);
        self.count.store(0, Ordering::Relaxed);
        self.poison.store(0, Ordering::Relaxed);
        let _ = self.take_cells();
        for r in &self.records {
            for w in r {
                w.store(0, Ordering::Relaxed);
            }
        }
        self.records_n.store(0, Ordering::Relaxed);
        self.armed.store(mode as u32, Ordering::Release);
    }

    /// Every front end passes through from now on (any thread).
    pub fn disarm(&self) {
        self.armed.store(0, Ordering::Release);
        self.active.store(0, Ordering::Release);
    }

    /// The armed mode.
    #[must_use]
    pub fn armed(&self) -> FastMode {
        FastMode::from_word(self.armed.load(Ordering::Acquire))
    }

    fn clear_table(&self) {
        for s in &self.table {
            s.epoch.store(0, Ordering::Relaxed);
            s.node.store(0, Ordering::Relaxed);
            s.bucket.store(0, Ordering::Relaxed);
        }
    }

    /// Invalidates every entry: generation + 1 (O(1); the erase / clear
    /// front ends do the same with `lock inc`). Near [`GEN_WRAP`] the
    /// table is cleared and the generation restarts at 1. Main thread.
    pub fn flush(&self) {
        let g = self.epoch.fetch_add(1, Ordering::AcqRel).wrapping_add(1);
        if !(1..GEN_WRAP).contains(&g) {
            self.clear_table();
            self.epoch.store(1, Ordering::Release);
        }
    }

    /// Invalidates one key's entry (the erase front end's store).
    pub fn forget(&self, key: u32) {
        if let Some(s) = self.slot(key) {
            s.epoch.store(0, Ordering::Release);
        }
    }

    fn slot(&self, key: u32) -> Option<&AgentSlot> {
        if key >= AGENT_KEYS {
            return None;
        }
        self.table.get(key as usize)
    }

    /// The valid entry for `key` on a map whose words are `buckets` /
    /// `count`: the `on` front ends' test (saved words equal, key in
    /// range, entry generation = table generation `!= 0`).
    #[must_use]
    pub fn probe(&self, key: u32, buckets: u32, count: u32) -> Option<(u32, u32)> {
        let epoch = self.epoch.load(Ordering::Acquire);
        if epoch == 0
            || buckets != self.buckets.load(Ordering::Relaxed)
            || count != self.count.load(Ordering::Relaxed)
        {
            return None;
        }
        let s = self.slot(key)?;
        (s.epoch.load(Ordering::Acquire) == epoch).then(|| {
            (
                s.node.load(Ordering::Relaxed),
                s.bucket.load(Ordering::Relaxed),
            )
        })
    }

    /// Before an original call (slow path): flushes and re-saves the map
    /// words if they changed (a rehash, or the clear's "forget"), then
    /// reads the generation and the valid entry.
    pub fn before_call(&self, key: u32, buckets: u32, count: u32) -> AgentBefore {
        if buckets != self.buckets.load(Ordering::Relaxed)
            || count != self.count.load(Ordering::Relaxed)
        {
            self.flush();
            self.buckets.store(buckets, Ordering::Relaxed);
            self.count.store(count, Ordering::Relaxed);
            self.bump(AgentCell::BucketFlush);
        }
        AgentBefore {
            cached: self.probe(key, buckets, count),
            epoch: self.epoch.load(Ordering::Acquire),
            in_range: key < AGENT_KEYS,
        }
    }

    fn store(&self, key: u32, node: u32, bucket: u32, epoch: u32) {
        if let Some(s) = self.slot(key) {
            s.epoch.store(0, Ordering::Release);
            s.node.store(node, Ordering::Relaxed);
            s.bucket.store(bucket, Ordering::Relaxed);
            // Last: a flush since `before_call` leaves the entry invalid.
            s.epoch.store(epoch, Ordering::Release);
        }
    }

    fn record(&self, words: [u32; AGENT_RECORD_WORDS]) {
        let n = self.records_n.load(Ordering::Relaxed);
        if let Some(r) = self.records.get(n as usize) {
            for (d, v) in r.iter().zip(words) {
                d.store(v, Ordering::Relaxed);
            }
        }
        self.records_n.store(n.saturating_add(1), Ordering::Release);
    }

    /// After the original find returned `(node, bucket)` (`eax_is_out`:
    /// its `eax` was `out`): counts hit / miss / mismatch, stores a found
    /// result tagged with the generation read before the call, and
    /// empties the entry on "not found". Main thread, never panics.
    #[allow(clippy::too_many_arguments)]
    pub fn after_find(
        &self,
        b: &AgentBefore,
        map: u32,
        key: u32,
        buckets: u32,
        count: u32,
        got: (u32, u32),
        eax_is_out: bool,
    ) {
        if !eax_is_out {
            self.bump(AgentCell::FindEaxNotOut);
        }
        if !b.in_range {
            self.bump(AgentCell::FindRange);
            return;
        }
        match b.cached {
            Some(c) if c == got => self.bump(AgentCell::FindHit),
            Some(c) => {
                self.bump(AgentCell::FindMismatch);
                self.record([0, map, key, c.0, c.1, got.0, got.1]);
            }
            None => self.bump(AgentCell::FindMiss),
        }
        if AGENT_FACTS.is_found(got.0, got.1, key, buckets, count) {
            if b.cached != Some(got) {
                self.store(key, got.0, got.1, b.epoch);
                self.bump(AgentCell::FindStored);
            }
        } else {
            self.forget(key);
            self.bump(AgentCell::FindNotFound);
        }
    }

    /// `verify`, after the original `operator[]` returned `eax`: compares
    /// with the entry seen before the call (the original's own find
    /// stores, so nothing is stored here).
    pub fn after_index(&self, b: &AgentBefore, map: u32, key: u32, eax: u32) {
        if !b.in_range {
            self.bump(AgentCell::IndexRange);
            return;
        }
        match b.cached {
            Some((node, _)) if node.wrapping_add(AGENT_FACTS.node_value_offset) == eax => {
                self.bump(AgentCell::IndexHit);
            }
            Some((node, _)) => {
                self.bump(AgentCell::IndexMismatch);
                self.record([
                    1,
                    map,
                    key,
                    node,
                    0,
                    eax.wrapping_sub(AGENT_FACTS.node_value_offset),
                    0,
                ]);
                self.forget(key);
            }
            None => self.bump(AgentCell::IndexMiss),
        }
    }

    /// The erase front end (main thread, car map): the key's entry goes.
    pub fn on_erase(&self, key: u32) {
        bump_cell(&self.cells, AgentCell::EraseCalls);
        bump_cell(&self.cells, AgentCell::EraseCar);
        self.forget(key);
    }

    /// The clear front end (main thread, car map): every entry goes and the
    /// saved map words are forgotten.
    pub fn on_clear(&self) {
        bump_cell(&self.cells, AgentCell::ClearCalls);
        bump_cell(&self.cells, AgentCell::ClearCar);
        self.epoch.fetch_add(1, Ordering::AcqRel);
        self.buckets.store(0, Ordering::Relaxed);
        self.count.store(0, Ordering::Relaxed);
    }

    /// An erase / clear of the car map on another thread: inactive at once
    /// and poisoned until the next cartraffic frame start flushes.
    pub fn on_foreign(&self, clear: bool) {
        self.active.store(0, Ordering::Release);
        self.epoch.fetch_add(1, Ordering::AcqRel);
        self.poison.store(1, Ordering::Release);
        let c = if clear {
            AgentCell::ClearForeign
        } else {
            AgentCell::EraseForeign
        };
        if let Some(cell) = self.cells.get(c as usize) {
            cell.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Start of a cartraffic frame (main thread): flush if poisoned or
    /// per [`AgentFacts::flush_each_frame`] (or near the generation
    /// wrap), then activate the armed mode. Returns the active mode.
    pub fn begin_frame(&self, tripped: bool) -> FastMode {
        let mode = self.armed();
        if mode == FastMode::Off {
            return mode;
        }
        if self.poison.swap(0, Ordering::AcqRel) != 0 {
            self.flush();
            self.bump(AgentCell::PoisonFlush);
        }
        if AGENT_FACTS.flush_each_frame {
            self.flush();
            self.bump(AgentCell::FrameFlush);
        } else if self.epoch.load(Ordering::Acquire) >= GEN_WRAP {
            self.flush();
        }
        if tripped {
            return FastMode::Off;
        }
        self.active.store(mode as u32, Ordering::Release);
        mode
    }

    /// End of a cartraffic frame: inactive.
    pub fn end_frame(&self) {
        self.active.store(0, Ordering::Release);
    }

    /// Takes (reads and zeroes) every cell.
    #[must_use]
    pub fn take_cells(&self) -> [u32; AGENT_CELLS] {
        let mut out = [0u32; AGENT_CELLS];
        for (d, c) in out.iter_mut().zip(&self.cells) {
            *d = c.swap(0, Ordering::AcqRel);
        }
        out
    }

    /// Mismatch record `i`, if kept.
    #[must_use]
    pub fn record_at(&self, i: usize) -> Option<[u32; AGENT_RECORD_WORDS]> {
        if i >= (self.records_n.load(Ordering::Acquire) as usize).min(AGENT_RECORDS) {
            return None;
        }
        let r = self.records.get(i)?;
        let mut out = [0u32; AGENT_RECORD_WORDS];
        for (d, s) in out.iter_mut().zip(r) {
            *d = s.load(Ordering::Relaxed);
        }
        Some(out)
    }
}

fn bump_cell<const N: usize>(cells: &[AtomicU32; N], c: AgentCell) {
    if let Some(cell) = cells.get(c as usize) {
        cell.fetch_add(1, Ordering::Relaxed);
    }
}

// ---------------------------------------------------------------------------
// Curve table memo.

/// Input words of `0x6c68e0` (48 bytes).
pub const CURVE_IN_WORDS: usize = 12;
/// Output words (40 bytes).
pub const CURVE_OUT_WORDS: usize = 10;
/// Sets of the [`CurveIndex::Dest`] geometry (§36.22). The first live
/// verify run of §36.19 (1,024 sets × 2 ways by content) evicted on every
/// miss after the first hour (46 % hits at the peak): the working set is
/// far above 2,048 entries. 4,096 × 4 × 96 bytes = 1.5 MiB of `.bss`.
pub const CURVE_SETS: usize = 4096;
/// Ways per set of the [`CurveIndex::Dest`] geometry: a car's own curve
/// (rebuilt on every restore) and the one to three junction curves its
/// look-ahead walks share one `outTbl` (`agent + 0x134`), so one set.
pub const CURVE_WAYS: usize = 4;
/// Sets of the [`CurveIndex::Content`] geometry (the §36.19 table).
pub const CURVE_CONTENT_SETS: usize = 1024;
/// Ways of the [`CurveIndex::Content`] geometry.
pub const CURVE_CONTENT_WAYS: usize = 2;
/// Sets of the [`CurveIndex::ContentBig`] geometry (§36.24): the one
/// constant that sizes it (a power of two). 8,192 × 4 × 96 bytes = 3 MiB
/// of `.bss`. The §36.19 `content` run evicted on every miss with 2,048
/// entries; the §36.22 `dest` run showed that reuse comes from many cars
/// asking for the same curve, so the content index gets 16 times the room.
pub const CURVE_BIG_SETS: usize = 8192;
/// Ways of the [`CurveIndex::ContentBig`] geometry (the hit path is
/// unrolled for 4, like `dest`).
pub const CURVE_BIG_WAYS: usize = 4;
/// Entries in the table: the largest geometry (`content_big`); `dest`
/// uses the first 16,384 and `content` the first 2,048.
pub const CURVE_SLOTS: usize = CURVE_BIG_SETS * CURVE_BIG_WAYS;
/// Replacement pointers: one per set of the largest geometry.
pub const CURVE_VICTIMS: usize = CURVE_BIG_SETS;
/// Multiplier of the destination hash (`(outTbl >> 2) * M`, top 12 bits).
pub const CURVE_DEST_MUL: u32 = 0x9E37_79B1;
/// Multiplier of [`curve_big_hash`] (odd).
pub const CURVE_HASH_MUL: u32 = 0x9E37_79B1;
/// Left rotation of [`curve_big_hash`] before each multiply.
pub const CURVE_HASH_ROT: u32 = 15;
/// Start value of [`curve_big_hash`]'s lane A (the even words).
pub const CURVE_HASH_SEED_A: u32 = 0x811C_9DC5;
/// Start value of lane B (the odd words).
pub const CURVE_HASH_SEED_B: u32 = 0x2545_F491;

const _: () = assert!(CURVE_SETS.is_power_of_two() && CURVE_WAYS.is_power_of_two());
const _: () = assert!(CURVE_BIG_SETS.is_power_of_two() && CURVE_BIG_WAYS.is_power_of_two());
const _: () = assert!(CURVE_CONTENT_SETS * CURVE_CONTENT_WAYS <= CURVE_SLOTS);
const _: () = assert!(CURVE_SETS * CURVE_WAYS <= CURVE_SLOTS);
const _: () = assert!(CURVE_CONTENT_SETS <= CURVE_VICTIMS && CURVE_SETS <= CURVE_VICTIMS);
const _: () = assert!(CURVE_BIG_WAYS <= CURVE_WAYS);
const _: () = assert!(CURVE_HASH_MUL % 2 == 1);

/// One cache entry: key, value, generation (96 bytes, 32-aligned, so the
/// key and the value start on 16-byte boundaries for the hit path's
/// aligned vector loads).
#[repr(C, align(32))]
#[derive(Debug)]
pub struct CurveSlot {
    key: [AtomicU32; CURVE_IN_WORDS],
    val: [AtomicU32; CURVE_OUT_WORDS],
    epoch: AtomicU32,
    _pad: AtomicU32,
}

const _: () = assert!(core::mem::size_of::<CurveSlot>() == 96);
const _: () = assert!(core::mem::offset_of!(CurveSlot, key) == 0);
const _: () = assert!(core::mem::offset_of!(CurveSlot, val) == 48);
const _: () = assert!(core::mem::offset_of!(CurveSlot, epoch) == 88);

impl CurveSlot {
    const fn new() -> Self {
        Self {
            key: [const { AtomicU32::new(0) }; CURVE_IN_WORDS],
            val: [const { AtomicU32::new(0) }; CURVE_OUT_WORDS],
            epoch: AtomicU32::new(0),
            _pad: AtomicU32::new(0),
        }
    }

    fn key_is(&self, k: &[u32; CURVE_IN_WORDS]) -> bool {
        self.key
            .iter()
            .zip(k)
            .all(|(a, b)| a.load(Ordering::Relaxed) == *b)
    }
}

/// Curve memo cells (indices into [`CurveMemo::cells`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum CurveCell {
    /// Answered from the cache (`on`) or matching (`verify`).
    Hit = 0,
    /// No entry for the key.
    Miss,
    /// Entries stored.
    Stored,
    /// Stores that replaced another valid key.
    Evict,
    /// `verify`: cached bytes differ from the original's.
    Mismatch,
    /// `verify`: the x87 stack top moved across the original call.
    X87Moved,
    /// `verify`: the 48 input bytes changed across the original call.
    InputChanged,
    /// Pass-through: inactive (outside the cartraffic frame, kill switch,
    /// disarmed).
    Inactive,
    /// Pass-through: not the main thread.
    Thread,
    /// Pass-through: `bez` and `outTbl` overlap, or a pointer below 64 KiB.
    Overlap,
    /// Cache flushed because the MXCSR control bits changed.
    MxcsrFlush,
    /// Of [`Self::Hit`]: found in way 0 (§36.22; the four way cells are
    /// contiguous, the hit path indexes them by the way).
    HitWay0,
    /// Found in way 1.
    HitWay1,
    /// Found in way 2.
    HitWay2,
    /// Found in way 3.
    HitWay3,
    /// Of [`Self::Hit`]: `on` hits answered by the Rust body (§36.24):
    /// every `content` hit; a `dest` / `content_big` hit the hand-written
    /// path did not take (for example the first call after an MXCSR
    /// change). `verify` matches are not counted here.
    BodyHit,
}

/// Number of [`CurveCell`]s.
pub const CURVE_CELLS: usize = CurveCell::BodyHit as usize + 1;
const _: () = assert!(CurveCell::HitWay3 as usize - CurveCell::HitWay0 as usize + 1 == CURVE_WAYS);
/// Curve mismatch records kept with their inputs.
pub const CURVE_RECORDS: usize = 3;
/// Words per curve record: 12 input, 10 cached, 10 original.
pub const CURVE_RECORD_WORDS: usize = CURVE_IN_WORDS + 2 * CURVE_OUT_WORDS;

/// A valid entry found for a key: its 40 bytes and its way.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CurveHit {
    /// The cached output words.
    pub val: [u32; CURVE_OUT_WORDS],
    /// The way it sits in (`< ways` of the geometry).
    pub way: u32,
}

/// The curve memo (one static instance).
#[repr(C)]
#[derive(Debug)]
pub struct CurveMemo {
    /// [`CURVE_SLOTS`] entries; set `s` is `slots[s * ways ..][.. ways]`.
    pub slots: [CurveSlot; CURVE_SLOTS],
    /// Way to replace next, per set: a round-robin pointer, advanced past
    /// the way written on a store and moved off a way that hits (§36.22).
    pub victim: [AtomicU32; CURVE_VICTIMS],
    /// As [`AgentMemo::active`].
    pub active: AtomicU32,
    /// Cache generation (`>= 1` once armed).
    pub epoch: AtomicU32,
    /// MXCSR control bits the entries were computed under, tagged:
    /// `(mxcsr & `[`CurveFacts::mxcsr_control_mask`]`) | `[`CURVE_CSR_TAG`]
    /// (`0` = none yet, so the memo starts zero-filled, §36.24; bit 0 is a
    /// sticky flag the mask drops, so a tagged value is never 0).
    pub mxcsr: AtomicU32,
    /// The installed mode while armed.
    pub armed: AtomicU32,
    /// The set index ([`CurveIndex`] word), fixed at [`Self::arm`].
    pub index: AtomicU32,
    /// Counter cells ([`CurveCell`]).
    pub cells: [AtomicU32; CURVE_CELLS],
    /// Mismatch records.
    pub records: [[AtomicU32; CURVE_RECORD_WORDS]; CURVE_RECORDS],
    /// Mismatches recorded so far.
    pub records_n: AtomicU32,
}

const _: () = assert!(core::mem::offset_of!(CurveMemo, slots) == 0);

/// The tag [`CurveMemo::mxcsr`] carries on recorded control bits (§36.24).
pub const CURVE_CSR_TAG: u32 = 1;
const _: () = assert!(CURVE_FACTS.mxcsr_control_mask & CURVE_CSR_TAG == 0);

/// The [`CurveIndex::ContentBig`] hash of a 48-byte key (§36.24): two
/// lanes, A over the even words and B over the odd ones, each step
/// `h = rotl(h ^ w, `[`CURVE_HASH_ROT`]`) * `[`CURVE_HASH_MUL`]; then
/// `(A ^ rotl(B, 16)) * M`. The reference for the hit path, which runs
/// the text of `curve_big_hash_asm!` (host test: that text, interpreted,
/// equals this function on a grid of inputs).
#[must_use]
pub const fn curve_big_hash(k: &[u32; CURVE_IN_WORDS]) -> u32 {
    let mut a = CURVE_HASH_SEED_A;
    let mut b = CURVE_HASH_SEED_B;
    let mut i = 0;
    while i < CURVE_IN_WORDS {
        a = (a ^ k[i])
            .rotate_left(CURVE_HASH_ROT)
            .wrapping_mul(CURVE_HASH_MUL);
        b = (b ^ k[i + 1])
            .rotate_left(CURVE_HASH_ROT)
            .wrapping_mul(CURVE_HASH_MUL);
        i += 2;
    }
    (a ^ b.rotate_left(16)).wrapping_mul(CURVE_HASH_MUL)
}

/// The [`CurveIndex::ContentBig`] set of a key: the top bits of
/// [`curve_big_hash`], one of [`CURVE_BIG_SETS`].
#[must_use]
pub const fn curve_big_set(k: &[u32; CURVE_IN_WORDS]) -> usize {
    (curve_big_hash(k) >> (32 - CURVE_BIG_SETS.trailing_zeros())) as usize
}

/// The x86 text of [`curve_big_set`] as the `content_big` hit path runs it
/// (one definition, used by `live::curve_detour` and by the tests). In:
/// `ecx = bez`. Out: `edi = set`. Uses `edi`, `esi` and the flags only;
/// reads `[ecx .. ecx + 48)` only. Operands: `h_seed_a`, `h_seed_b`,
/// `h_rot`, `h_mul` (as `i32`), `h_shift`.
#[cfg(any(test, all(target_os = "windows", target_arch = "x86")))]
macro_rules! curve_big_hash_asm {
    () => {
        concat!(
            "mov edi, {h_seed_a}\n",
            "mov esi, {h_seed_b}\n",
            "xor edi, dword ptr [ecx]\n",
            "xor esi, dword ptr [ecx + 4]\n",
            "rol edi, {h_rot}\n",
            "rol esi, {h_rot}\n",
            "imul edi, edi, {h_mul}\n",
            "imul esi, esi, {h_mul}\n",
            "xor edi, dword ptr [ecx + 8]\n",
            "xor esi, dword ptr [ecx + 12]\n",
            "rol edi, {h_rot}\n",
            "rol esi, {h_rot}\n",
            "imul edi, edi, {h_mul}\n",
            "imul esi, esi, {h_mul}\n",
            "xor edi, dword ptr [ecx + 16]\n",
            "xor esi, dword ptr [ecx + 20]\n",
            "rol edi, {h_rot}\n",
            "rol esi, {h_rot}\n",
            "imul edi, edi, {h_mul}\n",
            "imul esi, esi, {h_mul}\n",
            "xor edi, dword ptr [ecx + 24]\n",
            "xor esi, dword ptr [ecx + 28]\n",
            "rol edi, {h_rot}\n",
            "rol esi, {h_rot}\n",
            "imul edi, edi, {h_mul}\n",
            "imul esi, esi, {h_mul}\n",
            "xor edi, dword ptr [ecx + 32]\n",
            "xor esi, dword ptr [ecx + 36]\n",
            "rol edi, {h_rot}\n",
            "rol esi, {h_rot}\n",
            "imul edi, edi, {h_mul}\n",
            "imul esi, esi, {h_mul}\n",
            "xor edi, dword ptr [ecx + 40]\n",
            "xor esi, dword ptr [ecx + 44]\n",
            "rol edi, {h_rot}\n",
            "rol esi, {h_rot}\n",
            "imul edi, edi, {h_mul}\n",
            "imul esi, esi, {h_mul}\n",
            "rol esi, 16\n",
            "xor edi, esi\n",
            "imul edi, edi, {h_mul}\n",
            "shr edi, {h_shift}\n",
        )
    };
}

/// The [`CurveIndex::Content`] set of a 48-byte key (the §36.19 hash): a
/// multiply-xor over the 12 words and a final avalanche; the top bits pick
/// one of [`CURVE_CONTENT_SETS`].
#[must_use]
pub fn curve_content_set(k: &[u32; CURVE_IN_WORDS]) -> usize {
    let mut h: u32 = 0x811C_9DC5;
    for w in k {
        h = (h ^ *w).wrapping_mul(0x0100_0193);
        h ^= h >> 15;
    }
    h = h.wrapping_mul(0x9E37_79B1);
    (h >> (32 - CURVE_CONTENT_SETS.trailing_zeros())) as usize
}

/// The [`CurveIndex::Dest`] set of an `outTbl` address: `((out >> 2) *`
/// [`CURVE_DEST_MUL`]`) >> 20`, one of [`CURVE_SETS`]. The hit path in
/// `live::curve_detour` computes the same (`shr 2; imul; shr 20`).
#[must_use]
pub const fn curve_dest_set(out: u32) -> usize {
    ((out >> 2).wrapping_mul(CURVE_DEST_MUL) >> (32 - CURVE_SETS.trailing_zeros())) as usize
}

/// `true` if `[bez, bez + 48)` and `[out, out + 40)` overlap, or either
/// pointer is below 64 KiB (the original would fault: let it, not us).
#[must_use]
pub fn curve_args_unusable(bez: u32, out: u32) -> bool {
    let (b, o) = (u64::from(bez), u64::from(out));
    let bl = (CURVE_IN_WORDS * 4) as u64;
    let ol = (CURVE_OUT_WORDS * 4) as u64;
    bez < 0x1_0000 || out < 0x1_0000 || (b < o + ol && o < b + bl)
}

/// Where a key lives: the first slot of its set, the set and the ways.
#[derive(Clone, Copy)]
struct CurvePlace {
    set: usize,
    base: usize,
    ways: usize,
}

impl Default for CurveMemo {
    fn default() -> Self {
        Self::new()
    }
}

impl CurveMemo {
    /// Empty and disarmed.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            slots: [const { CurveSlot::new() }; CURVE_SLOTS],
            victim: [const { AtomicU32::new(0) }; CURVE_VICTIMS],
            active: AtomicU32::new(0),
            epoch: AtomicU32::new(0),
            mxcsr: AtomicU32::new(0),
            armed: AtomicU32::new(0),
            index: AtomicU32::new(0),
            cells: [const { AtomicU32::new(0) }; CURVE_CELLS],
            records: [const { [const { AtomicU32::new(0) }; CURVE_RECORD_WORDS] }; CURVE_RECORDS],
            records_n: AtomicU32::new(0),
        }
    }

    /// Increments one cell (main thread).
    pub fn bump(&self, c: CurveCell) {
        if let Some(cell) = self.cells.get(c as usize) {
            bump(cell);
        }
    }

    /// Counts a hit found in `way` ([`CurveCell::HitWay0`] + `way`).
    fn bump_way(&self, way: u32) {
        if let Some(cell) = self
            .cells
            .get(CurveCell::HitWay0 as usize + (way as usize).min(CURVE_WAYS - 1))
        {
            bump(cell);
        }
    }

    /// A cell's current value.
    #[must_use]
    pub fn cell(&self, c: CurveCell) -> u32 {
        self.cells
            .get(c as usize)
            .map_or(0, |v| v.load(Ordering::Relaxed))
    }

    /// The set index chosen at [`Self::arm`].
    #[must_use]
    pub fn index(&self) -> CurveIndex {
        CurveIndex::from_word(self.index.load(Ordering::Acquire))
    }

    /// Empties the cache, the replacement pointers, cells and records and
    /// arms `mode` with the set index `index` (admit / tests).
    pub fn arm(&self, mode: FastMode, index: CurveIndex) {
        self.active.store(0, Ordering::Release);
        self.armed.store(0, Ordering::Release);
        for s in &self.slots {
            s.epoch.store(0, Ordering::Relaxed);
        }
        for v in &self.victim {
            v.store(0, Ordering::Relaxed);
        }
        self.index.store(index as u32, Ordering::Release);
        self.epoch.store(1, Ordering::Release);
        self.mxcsr.store(0, Ordering::Relaxed);
        let _ = self.take_cells();
        for r in &self.records {
            for w in r {
                w.store(0, Ordering::Relaxed);
            }
        }
        self.records_n.store(0, Ordering::Relaxed);
        self.armed.store(mode as u32, Ordering::Release);
    }

    /// Every call passes through from now on (any thread).
    pub fn disarm(&self) {
        self.armed.store(0, Ordering::Release);
        self.active.store(0, Ordering::Release);
    }

    /// The armed mode.
    #[must_use]
    pub fn armed(&self) -> FastMode {
        FastMode::from_word(self.armed.load(Ordering::Acquire))
    }

    /// Start of a cartraffic frame: activate the armed mode (not when
    /// tripped). Returns the active mode.
    pub fn begin_frame(&self, tripped: bool) -> FastMode {
        let mode = self.armed();
        if mode == FastMode::Off || tripped {
            return FastMode::Off;
        }
        self.active.store(mode as u32, Ordering::Release);
        mode
    }

    /// End of a cartraffic frame.
    pub fn end_frame(&self) {
        self.active.store(0, Ordering::Release);
    }

    /// Makes the entries valid only for MXCSR control bits `csr`: a change
    /// flushes (generation + 1) and is counted. Returns `true` on a flush.
    pub fn check_mxcsr(&self, mxcsr: u32) -> bool {
        let csr = (mxcsr & CURVE_FACTS.mxcsr_control_mask) | CURVE_CSR_TAG;
        let had = self.mxcsr.load(Ordering::Relaxed);
        if had == csr {
            return false;
        }
        self.mxcsr.store(csr, Ordering::Relaxed);
        let g = self.epoch.load(Ordering::Relaxed).wrapping_add(1);
        if !(1..GEN_WRAP).contains(&g) {
            for s in &self.slots {
                s.epoch.store(0, Ordering::Relaxed);
            }
            self.epoch.store(1, Ordering::Release);
        } else {
            self.epoch.store(g, Ordering::Release);
        }
        if had != 0 {
            self.bump(CurveCell::MxcsrFlush);
        }
        true
    }

    /// The set of key `k` written to `out` under the armed index.
    fn place(&self, k: &[u32; CURVE_IN_WORDS], out: u32) -> CurvePlace {
        let index = self.index();
        let (_, ways) = index.geometry();
        let set = match index {
            CurveIndex::Dest => curve_dest_set(out),
            CurveIndex::Content => curve_content_set(k),
            CurveIndex::ContentBig => curve_big_set(k),
        };
        CurvePlace {
            set,
            base: set * ways,
            ways,
        }
    }

    /// The valid entry for `k` in `p`, without touching the replacement
    /// order.
    fn find(&self, p: CurvePlace, k: &[u32; CURVE_IN_WORDS]) -> Option<CurveHit> {
        let epoch = self.epoch.load(Ordering::Acquire);
        if epoch == 0 {
            return None;
        }
        for way in 0..p.ways {
            let s = self.slots.get(p.base + way)?;
            if s.epoch.load(Ordering::Acquire) == epoch && s.key_is(k) {
                let mut val = [0u32; CURVE_OUT_WORDS];
                for (d, x) in val.iter_mut().zip(&s.val) {
                    *d = x.load(Ordering::Relaxed);
                }
                return Some(CurveHit {
                    val,
                    way: way as u32,
                });
            }
        }
        None
    }

    /// The cached 40 bytes for `k` written to `out`, if valid, without
    /// touching the replacement order (tests, diagnostics).
    #[must_use]
    pub fn peek(&self, k: &[u32; CURVE_IN_WORDS], out: u32) -> Option<CurveHit> {
        self.find(self.place(k, out), k)
    }

    /// The cached 40 bytes for `k` written to `out`, if valid. A hit in
    /// the way the set's replacement pointer names moves the pointer to
    /// the next way (so the entry just used is never the next victim).
    #[must_use]
    pub fn lookup(&self, k: &[u32; CURVE_IN_WORDS], out: u32) -> Option<CurveHit> {
        let p = self.place(k, out);
        let hit = self.find(p, k)?;
        if let Some(v) = self.victim.get(p.set)
            && v.load(Ordering::Relaxed) == hit.way
        {
            v.store((hit.way + 1) % p.ways as u32, Ordering::Relaxed);
        }
        Some(hit)
    }

    /// Stores `k → v` for `out` (the same key's way, else the first empty
    /// way, else the replacement pointer's way; a replaced valid key is
    /// counted as an eviction). The pointer then names the next way.
    pub fn store(&self, k: &[u32; CURVE_IN_WORDS], out: u32, v: &[u32; CURVE_OUT_WORDS]) {
        let epoch = self.epoch.load(Ordering::Acquire);
        if epoch == 0 {
            return;
        }
        let p = self.place(k, out);
        let valid = |w: usize| {
            self.slots
                .get(p.base + w)
                .is_some_and(|s| s.epoch.load(Ordering::Relaxed) == epoch)
        };
        let same = (0..p.ways)
            .find(|&w| valid(w) && self.slots.get(p.base + w).is_some_and(|s| s.key_is(k)));
        let way = same
            .or_else(|| (0..p.ways).find(|&w| !valid(w)))
            .unwrap_or_else(|| {
                self.victim
                    .get(p.set)
                    .map_or(0, |v| v.load(Ordering::Relaxed) as usize % p.ways)
            });
        if same.is_none() && valid(way) {
            self.bump(CurveCell::Evict);
        }
        let Some(s) = self.slots.get(p.base + way) else {
            return;
        };
        s.epoch.store(0, Ordering::Release);
        for (d, x) in s.key.iter().zip(k) {
            d.store(*x, Ordering::Relaxed);
        }
        for (d, x) in s.val.iter().zip(v) {
            d.store(*x, Ordering::Relaxed);
        }
        s.epoch.store(epoch, Ordering::Release);
        if let Some(vv) = self.victim.get(p.set) {
            vv.store(((way + 1) % p.ways) as u32, Ordering::Relaxed);
        }
        self.bump(CurveCell::Stored);
    }

    /// Counts a hit and its way.
    fn count_hit(&self, way: u32) {
        self.bump(CurveCell::Hit);
        self.bump_way(way);
    }

    /// `on` hit answered by the Rust body: counts the hit, its way and
    /// [`CurveCell::BodyHit`].
    pub fn on_hit(&self, way: u32) {
        self.count_hit(way);
        self.bump(CurveCell::BodyHit);
    }

    /// After the original ran on `k` and wrote `got` to `out`: counts hit
    /// / miss / mismatch (with `cached`, the entry seen before the call),
    /// the `verify` checks (`x87_moved`, `input_changed`), and stores
    /// `got` unless it matched. An input that changed is never stored.
    pub fn after(
        &self,
        k: &[u32; CURVE_IN_WORDS],
        out: u32,
        cached: Option<CurveHit>,
        got: &[u32; CURVE_OUT_WORDS],
        x87_moved: bool,
        input_changed: bool,
    ) {
        if x87_moved {
            self.bump(CurveCell::X87Moved);
        }
        if input_changed {
            self.bump(CurveCell::InputChanged);
        }
        match cached {
            Some(c) if c.val == *got => {
                self.count_hit(c.way);
                return;
            }
            Some(c) => {
                self.bump(CurveCell::Mismatch);
                let n = self.records_n.load(Ordering::Relaxed);
                if let Some(r) = self.records.get(n as usize) {
                    let words = k.iter().chain(&c.val).chain(got);
                    for (d, v) in r.iter().zip(words) {
                        d.store(*v, Ordering::Relaxed);
                    }
                }
                self.records_n.store(n.saturating_add(1), Ordering::Release);
            }
            None => self.bump(CurveCell::Miss),
        }
        if !input_changed {
            self.store(k, out, got);
        }
    }

    /// Takes (reads and zeroes) every cell.
    #[must_use]
    pub fn take_cells(&self) -> [u32; CURVE_CELLS] {
        let mut out = [0u32; CURVE_CELLS];
        for (d, c) in out.iter_mut().zip(&self.cells) {
            *d = c.swap(0, Ordering::AcqRel);
        }
        out
    }

    /// Mismatch record `i`, if kept.
    #[must_use]
    pub fn record_at(&self, i: usize) -> Option<[u32; CURVE_RECORD_WORDS]> {
        if i >= (self.records_n.load(Ordering::Acquire) as usize).min(CURVE_RECORDS) {
            return None;
        }
        let r = self.records.get(i)?;
        let mut out = [0u32; CURVE_RECORD_WORDS];
        for (d, s) in out.iter_mut().zip(r) {
            *d = s.load(Ordering::Relaxed);
        }
        Some(out)
    }
}

// ---------------------------------------------------------------------------
// The cartraffic identity, the FP watch, the counters.

/// The cartraffic object, its map and the main thread, as the front ends
/// compare them.
#[repr(C)]
#[derive(Debug, Default)]
pub struct FastIdent {
    /// The cartraffic `cTransportVehicle` (`0` = not seen yet).
    pub car_this: AtomicU32,
    /// `car_this + 0x1d0` (`0` = none: no `ecx` matches).
    pub car_map: AtomicU32,
    /// TEB thread id of the thread that runs the cartraffic `DtUpdate`.
    pub main_tid: AtomicU32,
    /// Cartraffic handler ID (`0` = unbound: nothing is recorded).
    pub car_handler: AtomicU32,
    /// Cartraffic frames seen on another thread than `main_tid` (the
    /// memos stay inactive in them).
    pub tid_changes: AtomicU32,
}

/// What [`FastIdent::observe`] did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Observed {
    /// Nothing changed.
    Same,
    /// A new cartraffic object or map was recorded: flush the agent table.
    New,
    /// The recorded object is now another instance: forgotten (flush).
    Dropped,
    /// Unbound, or an unknown handler: nothing done.
    Ignored,
}

impl FastIdent {
    /// Nothing recorded.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            car_this: AtomicU32::new(0),
            car_map: AtomicU32::new(0),
            main_tid: AtomicU32::new(0),
            car_handler: AtomicU32::new(0),
            tid_changes: AtomicU32::new(0),
        }
    }

    /// Binds the cartraffic handler ID; forgets the object and thread.
    pub fn bind(&self, car_handler: u32) {
        self.car_this.store(0, Ordering::Release);
        self.car_map.store(0, Ordering::Release);
        self.main_tid.store(0, Ordering::Release);
        self.tid_changes.store(0, Ordering::Relaxed);
        self.car_handler.store(car_handler, Ordering::Release);
    }

    /// Unbinds (no `ecx` and no thread matches any more).
    pub fn unbind(&self) {
        self.car_handler.store(0, Ordering::Release);
        self.car_map.store(0, Ordering::Release);
        self.car_this.store(0, Ordering::Release);
        self.main_tid.store(0, Ordering::Release);
    }

    /// After a vehicle `DtUpdate` (`handler` read through the fail-closed
    /// reader, `0` = unknown) on thread `tid`: records the cartraffic
    /// object, its map and the main thread the first time, forgets the
    /// object when another instance shows up at its address.
    pub fn observe(&self, this: u32, handler: u32, tid: u32) -> Observed {
        let car = self.car_handler.load(Ordering::Acquire);
        if car == 0 || this == 0 || handler == 0 {
            return Observed::Ignored;
        }
        let cur = self.car_this.load(Ordering::Acquire);
        if handler != car {
            if cur == this {
                self.car_map.store(0, Ordering::Release);
                self.car_this.store(0, Ordering::Release);
                return Observed::Dropped;
            }
            return Observed::Ignored;
        }
        if self.main_tid.load(Ordering::Acquire) == 0 {
            self.main_tid.store(tid, Ordering::Release);
        }
        if cur == this {
            return Observed::Same;
        }
        self.car_map.store(0, Ordering::Release);
        self.car_this.store(this, Ordering::Release);
        self.car_map
            .store(this.wrapping_add(AGENT_FACTS.map_offset), Ordering::Release);
        Observed::New
    }

    /// `true` if `this` on thread `tid` is the recorded cartraffic object
    /// on the main thread (counts a thread mismatch).
    pub fn is_car_frame(&self, this: u32, tid: u32) -> bool {
        if this == 0 || self.car_this.load(Ordering::Acquire) != this {
            return false;
        }
        if self.main_tid.load(Ordering::Acquire) != tid {
            self.tid_changes.fetch_add(1, Ordering::Relaxed);
            return false;
        }
        true
    }
}

/// Where the FP environment was sampled.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum FpSite {
    /// Entry of the slot-37 stub (cartraffic frames).
    Slot37 = 1,
    /// Entry of the vehicle `DtUpdate` hook (cartraffic frames, when the
    /// slot-37 hook is not installed).
    DtUpdate = 2,
}

/// The game's FP environment once per cartraffic frame: the first value,
/// and how many later frames differed from it.
#[derive(Debug, Default)]
pub struct FpWatch {
    /// `0` none, `1` first value set, `2` first value logged.
    pub state: AtomicU32,
    /// [`FpSite`] of the first value.
    pub site: AtomicU32,
    /// First MXCSR (all bits).
    pub first_mxcsr: AtomicU32,
    /// First x87 control word.
    pub first_cw: AtomicU32,
    /// Frames sampled.
    pub frames: AtomicU32,
    /// Frames whose MXCSR control bits or control word differed from the
    /// first.
    pub changes: AtomicU32,
    /// Last differing MXCSR.
    pub last_mxcsr: AtomicU32,
    /// Last differing control word.
    pub last_cw: AtomicU32,
}

impl FpWatch {
    /// Nothing sampled.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            state: AtomicU32::new(0),
            site: AtomicU32::new(0),
            first_mxcsr: AtomicU32::new(0),
            first_cw: AtomicU32::new(0),
            frames: AtomicU32::new(0),
            changes: AtomicU32::new(0),
            last_mxcsr: AtomicU32::new(0),
            last_cw: AtomicU32::new(0),
        }
    }

    /// Forgets everything.
    pub fn reset(&self) {
        for c in [
            &self.state,
            &self.site,
            &self.first_mxcsr,
            &self.first_cw,
            &self.frames,
            &self.changes,
            &self.last_mxcsr,
            &self.last_cw,
        ] {
            c.store(0, Ordering::Relaxed);
        }
    }

    /// One cartraffic frame's `(mxcsr, cw)` (main thread). The sticky
    /// exception flags (MXCSR bits 0..5) are ignored.
    pub fn sample(&self, mxcsr: u32, cw: u16, site: FpSite) {
        bump(&self.frames);
        if self.state.load(Ordering::Acquire) == 0 {
            self.first_mxcsr.store(mxcsr, Ordering::Relaxed);
            self.first_cw.store(u32::from(cw), Ordering::Relaxed);
            self.site.store(site as u32, Ordering::Relaxed);
            self.state.store(1, Ordering::Release);
            return;
        }
        let m = CURVE_FACTS.mxcsr_control_mask;
        if mxcsr & m != self.first_mxcsr.load(Ordering::Relaxed) & m
            || u32::from(cw) != self.first_cw.load(Ordering::Relaxed)
        {
            bump(&self.changes);
            self.last_mxcsr.store(mxcsr, Ordering::Relaxed);
            self.last_cw.store(u32::from(cw), Ordering::Relaxed);
        }
    }

    /// The first value, once, for the log (`None` if not set or already
    /// taken).
    pub fn take_first(&self) -> Option<(u32, u16, FpSite)> {
        if self
            .state
            .compare_exchange(1, 2, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return None;
        }
        let site = if self.site.load(Ordering::Relaxed) == FpSite::Slot37 as u32 {
            FpSite::Slot37
        } else {
            FpSite::DtUpdate
        };
        Some((
            self.first_mxcsr.load(Ordering::Relaxed),
            self.first_cw.load(Ordering::Relaxed) as u16,
            site,
        ))
    }
}

/// 64-bit totals of both memos' cells.
#[derive(Debug)]
pub struct FastStats {
    agent: [AtomicU64; AGENT_CELLS],
    curve: [AtomicU64; CURVE_CELLS],
    frames: AtomicU64,
}

/// A copy of [`FastStats`] (plus the FP watch).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FastSnapshot {
    /// [`AgentCell`] totals.
    pub agent: [u64; AGENT_CELLS],
    /// [`CurveCell`] totals.
    pub curve: [u64; CURVE_CELLS],
    /// Cartraffic frames folded.
    pub frames: u64,
    /// FP watch frames.
    pub fp_frames: u64,
    /// FP watch changes.
    pub fp_changes: u64,
}

impl FastSnapshot {
    /// One agent total.
    #[must_use]
    pub fn a(&self, c: AgentCell) -> u64 {
        self.agent.get(c as usize).copied().unwrap_or(0)
    }

    /// One curve total.
    #[must_use]
    pub fn c(&self, c: CurveCell) -> u64 {
        self.curve.get(c as usize).copied().unwrap_or(0)
    }

    /// `self - base`, counter by counter (saturating).
    #[must_use]
    pub fn delta(&self, base: &Self) -> Self {
        let mut d = *self;
        for (x, b) in d.agent.iter_mut().zip(base.agent) {
            *x = x.saturating_sub(b);
        }
        for (x, b) in d.curve.iter_mut().zip(base.curve) {
            *x = x.saturating_sub(b);
        }
        d.frames = d.frames.saturating_sub(base.frames);
        d.fp_frames = d.fp_frames.saturating_sub(base.fp_frames);
        d.fp_changes = d.fp_changes.saturating_sub(base.fp_changes);
        d
    }
}

impl Default for FastStats {
    fn default() -> Self {
        Self::new()
    }
}

impl FastStats {
    /// Zeroed.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            agent: [const { AtomicU64::new(0) }; AGENT_CELLS],
            curve: [const { AtomicU64::new(0) }; CURVE_CELLS],
            frames: AtomicU64::new(0),
        }
    }

    /// Folds one frame's cells. Never inlined; every 64-bit add goes
    /// through [`add64`] (§36.10: no inlined function with two or more
    /// 64-bit atomic adds), zero cells add nothing.
    #[inline(never)]
    pub fn fold(&self, a: &[u32; AGENT_CELLS], c: &[u32; CURVE_CELLS]) {
        add64(&self.frames, 1);
        for (d, v) in self.agent.iter().zip(a) {
            if *v != 0 {
                add64(d, u64::from(*v));
            }
        }
        for (d, v) in self.curve.iter().zip(c) {
            if *v != 0 {
                add64(d, u64::from(*v));
            }
        }
    }

    /// The totals now.
    #[must_use]
    pub fn snapshot(&self, fp: &FpWatch) -> FastSnapshot {
        let mut s = FastSnapshot::default();
        for (d, v) in s.agent.iter_mut().zip(&self.agent) {
            *d = v.load(Ordering::Relaxed);
        }
        for (d, v) in s.curve.iter_mut().zip(&self.curve) {
            *d = v.load(Ordering::Relaxed);
        }
        s.frames = self.frames.load(Ordering::Relaxed);
        s.fp_frames = u64::from(fp.frames.load(Ordering::Relaxed));
        s.fp_changes = u64::from(fp.changes.load(Ordering::Relaxed));
        s
    }

    /// Zeroes everything.
    pub fn reset(&self) {
        for v in self.agent.iter().chain(&self.curve) {
            v.store(0, Ordering::Relaxed);
        }
        self.frames.store(0, Ordering::Relaxed);
    }
}

/// The live memo state (one of each; the front ends address them by
/// symbol).
pub static AGENT: AgentMemo = AgentMemo::new();
/// The live curve memo.
pub static CURVE: CurveMemo = CurveMemo::new();
/// The live cartraffic identity.
pub static IDENT: FastIdent = FastIdent::new();
/// The live FP watch.
pub static FP_WATCH: FpWatch = FpWatch::new();
/// The live 64-bit totals.
pub static STATS: FastStats = FastStats::new();

/// The frame scope of both memos, portable (the live slot-8 hook calls it
/// with the statics, the TEB thread id and the kill switch).
pub struct FrameScope<'a> {
    /// Agent memo.
    pub agent: &'a AgentMemo,
    /// Curve memo.
    pub curve: &'a CurveMemo,
    /// Identity.
    pub ident: &'a FastIdent,
    /// Totals.
    pub stats: &'a FastStats,
}

impl FrameScope<'_> {
    /// `true` if either memo is armed.
    #[must_use]
    pub fn bound(&self) -> bool {
        self.agent.armed.load(Ordering::Acquire) != 0
            || self.curve.armed.load(Ordering::Acquire) != 0
    }

    /// Before the cartraffic `DtUpdate` original runs: activates the armed
    /// memos when `this` is the recorded cartraffic object on the main
    /// thread and the kill switch is clear. Returns `true` if this is a
    /// cartraffic frame (whatever the kill switch); then
    /// [`Self::end`] must follow.
    pub fn begin(&self, this: u32, tid: u32, tripped: bool) -> bool {
        if !self.bound() || !self.ident.is_car_frame(this, tid) {
            return false;
        }
        let _ = self.agent.begin_frame(tripped);
        let _ = self.curve.begin_frame(tripped);
        true
    }

    /// After the original: inactive, cells folded.
    pub fn end(&self, began: bool) {
        self.agent.end_frame();
        self.curve.end_frame();
        if began {
            let a = self.agent.take_cells();
            let c = self.curve.take_cells();
            self.stats.fold(&a, &c);
        }
    }

    /// After the post-tick handler read: records / drops the identity and
    /// flushes the agent table when it changed.
    pub fn observe(&self, this: u32, handler: u32, tid: u32) -> Observed {
        if !self.bound() {
            return Observed::Ignored;
        }
        let o = self.ident.observe(this, handler, tid);
        if matches!(o, Observed::New | Observed::Dropped) {
            self.agent.flush();
            self.agent.bump(AgentCell::IdentFlush);
        }
        o
    }

    /// Kill switch / quiesce / drain: both memos pass through at once.
    pub fn disarm(&self) {
        self.agent.disarm();
        self.curve.disarm();
    }
}

/// The modes installed this session (`[agent, curve]`, [`FastMode`]
/// words), for the log lines; set after a successful install, cleared at
/// drain.
pub static INSTALLED: [AtomicU32; 2] = [const { AtomicU32::new(0) }; 2];

/// The installed modes (and the curve memo's armed set index).
#[must_use]
pub fn installed() -> FastStepConfig {
    let [a, c] = &INSTALLED;
    FastStepConfig {
        agent: FastMode::from_word(a.load(Ordering::Acquire)),
        curve: FastMode::from_word(c.load(Ordering::Acquire)),
        curve_index: CURVE.index(),
    }
}

/// The live frame scope.
#[must_use]
pub fn scope() -> FrameScope<'static> {
    FrameScope {
        agent: &AGENT,
        curve: &CURVE,
        ident: &IDENT,
        stats: &STATS,
    }
}

// ---------------------------------------------------------------------------
// Log lines (each well under 1,500 bytes).

fn pct(n: u64, d: u64) -> f64 {
    if d == 0 {
        0.0
    } else {
        100.0 * n as f64 / d as f64
    }
}

/// The `fast_step agent (...)` line body.
pub struct AgentReport<'a> {
    /// Counters (whole run or delta).
    pub s: &'a FastSnapshot,
    /// Installed mode.
    pub mode: FastMode,
}

impl core::fmt::Display for AgentReport<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        use AgentCell as A;
        let s = self.s;
        let a = |c| s.a(c);
        let find = a(A::FindHit).saturating_add(a(A::FindMiss));
        let index = a(A::IndexHit).saturating_add(a(A::IndexMiss));
        write!(
            f,
            "mode {}, {} cartraffic frames; find: hits {} misses {} ({:.1}% hit), stored {}, not found {}, mismatches {}, eax != out {}, insane {}; operator[]: hits {} misses {} ({:.1}% hit), mismatches {}, insane {}; pass-throughs find/operator[]: inactive {}/{} other map {}/{} thread {}/{} key range {}/{}; invalidation: erase {} (car map {}, other thread {}), clear {} (car map {}, other thread {}), bucket flushes {}, identity flushes {}, poison flushes {}, frame flushes {}",
            self.mode.name(),
            s.frames,
            a(A::FindHit),
            a(A::FindMiss),
            pct(a(A::FindHit), find),
            a(A::FindStored),
            a(A::FindNotFound),
            a(A::FindMismatch),
            a(A::FindEaxNotOut),
            a(A::FindInsane),
            a(A::IndexHit),
            a(A::IndexMiss),
            pct(a(A::IndexHit), index),
            a(A::IndexMismatch),
            a(A::IndexInsane),
            a(A::FindInactive),
            a(A::IndexInactive),
            a(A::FindOtherMap),
            a(A::IndexOtherMap),
            a(A::FindThread),
            a(A::IndexThread),
            a(A::FindRange),
            a(A::IndexRange),
            a(A::EraseCalls),
            a(A::EraseCar),
            a(A::EraseForeign),
            a(A::ClearCalls),
            a(A::ClearCar),
            a(A::ClearForeign),
            a(A::BucketFlush),
            a(A::IdentFlush),
            a(A::PoisonFlush),
            a(A::FrameFlush),
        )
    }
}

/// The `fast_step curve (...)` line body.
pub struct CurveReport<'a> {
    /// Counters.
    pub s: &'a FastSnapshot,
    /// Installed mode.
    pub mode: FastMode,
    /// Installed set index.
    pub index: CurveIndex,
}

impl core::fmt::Display for CurveReport<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        use CurveCell as C;
        let s = self.s;
        let c = |x| s.c(x);
        let n = c(C::Hit)
            .saturating_add(c(C::Miss))
            .saturating_add(c(C::Mismatch));
        write!(
            f,
            "mode {}, {}; hits {} misses {} ({:.1}% hit), stored {}, evictions {}, mismatches {}, x87 stack moved {}, input changed {}, MXCSR flushes {}; hits by way 0/1/2/3: {}/{}/{}/{}, of them through the Rust body {}; pass-throughs: inactive {} thread {} overlap {}; fp frames {} changed {}",
            self.mode.name(),
            CurveGeometry(self.index),
            c(C::Hit),
            c(C::Miss),
            pct(c(C::Hit), n),
            c(C::Stored),
            c(C::Evict),
            c(C::Mismatch),
            c(C::X87Moved),
            c(C::InputChanged),
            c(C::MxcsrFlush),
            c(C::HitWay0),
            c(C::HitWay1),
            c(C::HitWay2),
            c(C::HitWay3),
            c(C::BodyHit),
            c(C::Inactive),
            c(C::Thread),
            c(C::Overlap),
            s.fp_frames,
            s.fp_changes,
        )
    }
}

/// One agent mismatch record, for the log.
pub struct AgentRecordLine(pub [u32; AGENT_RECORD_WORDS]);

impl core::fmt::Display for AgentRecordLine {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let [kind, map, key, tn, tb, on, ob] = self.0;
        write!(
            f,
            "{} map {map:#x} key {key}: table node {tn:#x} bucket {tb:#x}, original node {on:#x} bucket {ob:#x}",
            if kind == 0 { "find" } else { "operator[]" }
        )
    }
}

/// One curve mismatch record, for the log (hex words).
pub struct CurveRecordLine(pub [u32; CURVE_RECORD_WORDS]);

impl core::fmt::Display for CurveRecordLine {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let (k, rest) = self.0.split_at(CURVE_IN_WORDS);
        let (c, o) = rest.split_at(CURVE_OUT_WORDS);
        let words = |f: &mut core::fmt::Formatter<'_>, w: &[u32]| -> core::fmt::Result {
            for (i, v) in w.iter().enumerate() {
                if i > 0 {
                    f.write_str(" ")?;
                }
                write!(f, "{v:08x}")?;
            }
            Ok(())
        };
        f.write_str("in [")?;
        words(f, k)?;
        f.write_str("] cached [")?;
        words(f, c)?;
        f.write_str("] original [")?;
        words(f, o)?;
        f.write_str("]")
    }
}

/// The live front ends (x86 Windows only).
#[cfg(all(target_os = "windows", target_arch = "x86"))]
pub mod live;

#[cfg(test)]
mod tests;
