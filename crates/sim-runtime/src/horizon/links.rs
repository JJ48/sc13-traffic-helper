//! §36.27 "links": the group speed sampler's per-link table (portable,
//! allocation-free).
//!
//! The sampler's site is the stage-1 link call `0x735ecc` →
//! `0x72e2c0(veh; Entry* e, int idx, int dir)`. Stack argument 2 is the
//! LINK index and argument 3 the direction (0 or 1) [V]: at `0x735ecc` the
//! caller pushes `push ebx; push ebp; push edi`, so argument 1 = `edi` =
//! the entry, argument 2 = `ebp` = the link index of the pre-pass link
//! loop (`0 .. count − 1`, `count = ([veh+0x114] − [veh+0x110]) / 0x38`),
//! argument 3 = `ebx` = the direction (the vector at record `+0x18` or
//! `+0x28`). The bench's link rows use the same indexing (`row = 2·link +
//! dir`).
//!
//! Every valid sample also goes into the row `[link][dir][phase]` (`phase`
//! 1 in an ON block or without alternation, 0 in an OFF block). A link at
//! or above [`LINK_CAP`] or a direction other than 0 / 1 is counted once in
//! `out_of_range` and not stored (two compares). The cells are run totals
//! written directly by the body on the main thread (plain `u32` loads and
//! stores; the sums carry by hand into their high word, as
//! `ReducedMmLo/Hi`): no per-frame fold, no 64-bit add in the body. The
//! live table is a static of zeros (`.bss`, [`LINK_TABLE_BYTES`]).

use core::sync::atomic::{AtomicU32, Ordering};

use super::{GroupSample, add_carry, bump, is_free};

/// The stack argument of `0x72e2c0` that is the link index (`ebp` at the
/// links site) [V].
pub const ARG_LINK: usize = 1;
/// The stack argument that is the direction, 0 / 1 (`ebx`) [V].
pub const ARG_DIR: usize = 2;
const _: () = assert!(ARG_LINK < super::HORIZON_FN.args && ARG_DIR < super::HORIZON_FN.args);

/// Links per direction and phase the table holds.
pub const LINK_CAP: u32 = 8192;
/// Rows of the live table: link × direction (2) × phase (2).
pub const LINK_ROWS: usize = LINK_CAP as usize * 4;

/// The cells of one `(link, dir, phase)` row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum LinkCell {
    /// Samples.
    N = 0,
    /// Sum of `to_mm(v)`, low word.
    VMmLo,
    /// High word.
    VMmHi,
    /// Sum of `q16`, low word.
    QLo,
    /// High word.
    QHi,
    /// Free samples.
    Free,
    /// Sum of `q16` over the free samples, low word.
    QFreeLo,
    /// High word.
    QFreeHi,
}

/// Cells per row.
pub const LINK_CELLS: usize = LinkCell::QFreeHi as usize + 1;

/// The totals of one row (the pairs joined).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LinkTotals {
    /// Samples.
    pub n: u64,
    /// Sum of `to_mm(v)`.
    pub v_mm: u64,
    /// Sum of `q16`.
    pub q: u64,
    /// Free samples.
    pub n_free: u64,
    /// Sum of `q16` over the free samples.
    pub q_free: u64,
}

/// One `(link, dir)` with both phases.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LinkRow {
    /// The link index (stack argument 2).
    pub link: u32,
    /// The direction (stack argument 3).
    pub dir: u32,
    /// ON blocks (every sample without alternation).
    pub on: LinkTotals,
    /// OFF blocks.
    pub off: LinkTotals,
}

/// The table: `ROWS / 4` links × 2 directions × 2 phases.
#[repr(C)]
#[derive(Debug)]
pub struct LinkTable<const ROWS: usize> {
    cells: [[AtomicU32; LINK_CELLS]; ROWS],
    out_of_range: AtomicU32,
}

/// The live table.
pub type LiveLinkTable = LinkTable<LINK_ROWS>;

/// Bytes of the live table (all of it zero-initialised `.bss`):
/// 8,192 × 2 × 2 × 8 × 4 + 4 = 1,048,580.
pub const LINK_TABLE_BYTES: usize = core::mem::size_of::<LiveLinkTable>();
const _: () = assert!(LINK_TABLE_BYTES == 1_048_580);

impl<const ROWS: usize> Default for LinkTable<ROWS> {
    fn default() -> Self {
        Self::new()
    }
}

/// `hi << 32 | lo` of two cells.
fn pair(c: &[AtomicU32; LINK_CELLS], lo: LinkCell, hi: LinkCell) -> u64 {
    (u64::from(c[hi as usize].load(Ordering::Relaxed)) << 32)
        | u64::from(c[lo as usize].load(Ordering::Relaxed))
}

impl<const ROWS: usize> LinkTable<ROWS> {
    /// Links per direction and phase (`ROWS / 4`).
    pub const CAP: u32 = (ROWS / 4) as u32;

    /// Zeroed.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            cells: [const { [const { AtomicU32::new(0) }; LINK_CELLS] }; ROWS],
            out_of_range: AtomicU32::new(0),
        }
    }

    /// The row index of `(link, dir, on)` (`link < CAP`, `dir < 2`).
    #[inline(always)]
    #[must_use]
    pub const fn index(link: u32, dir: u32, on: bool) -> usize {
        ((((link << 1) | dir) << 1) | on as u32) as usize
    }

    /// Counts one valid sample of the car on `link` / `dir` in phase `on`
    /// (main thread). Out of range: `out_of_range` only.
    #[inline(always)]
    pub fn record(&self, link: u32, dir: u32, on: bool, x: &GroupSample) {
        use LinkCell as C;
        if link >= Self::CAP || dir > 1 {
            bump(&self.out_of_range);
            return;
        }
        let Some(c) = self.cells.get(Self::index(link, dir, on)) else {
            bump(&self.out_of_range);
            return;
        };
        let at = |k: C| &c[k as usize];
        bump(at(C::N));
        add_carry(at(C::VMmLo), at(C::VMmHi), x.v_mm);
        add_carry(at(C::QLo), at(C::QHi), x.q16);
        if is_free(x.flags) {
            bump(at(C::Free));
            add_carry(at(C::QFreeLo), at(C::QFreeHi), x.q16);
        }
    }

    /// One cell (tests).
    #[must_use]
    pub fn get(&self, link: u32, dir: u32, on: bool, k: LinkCell) -> u32 {
        if link >= Self::CAP || dir > 1 {
            return 0;
        }
        self.cells
            .get(Self::index(link, dir, on))
            .map_or(0, |c| c[k as usize].load(Ordering::Relaxed))
    }

    /// The totals of one row (zeros out of range).
    #[must_use]
    pub fn totals(&self, link: u32, dir: u32, on: bool) -> LinkTotals {
        use LinkCell as C;
        if link >= Self::CAP || dir > 1 {
            return LinkTotals::default();
        }
        let Some(c) = self.cells.get(Self::index(link, dir, on)) else {
            return LinkTotals::default();
        };
        let w = |k: C| u64::from(c[k as usize].load(Ordering::Relaxed));
        LinkTotals {
            n: w(C::N),
            v_mm: pair(c, C::VMmLo, C::VMmHi),
            q: pair(c, C::QLo, C::QHi),
            n_free: w(C::Free),
            q_free: pair(c, C::QFreeLo, C::QFreeHi),
        }
    }

    /// Samples not stored (link or direction out of range).
    #[must_use]
    pub fn out_of_range(&self) -> u32 {
        self.out_of_range.load(Ordering::Relaxed)
    }

    /// Every `(link, dir)` with a sample in either phase, in index order.
    pub fn rows(&self) -> impl Iterator<Item = LinkRow> + '_ {
        (0..Self::CAP * 2).filter_map(move |ld| {
            let (link, dir) = (ld >> 1, ld & 1);
            let on = self.totals(link, dir, true);
            let off = self.totals(link, dir, false);
            (on.n != 0 || off.n != 0).then_some(LinkRow { link, dir, on, off })
        })
    }

    /// Zeroes every cell (install, drain, tests).
    pub fn reset(&self) {
        for c in self.cells.iter().flatten() {
            c.store(0, Ordering::Relaxed);
        }
        self.out_of_range.store(0, Ordering::Relaxed);
    }
}

/// The live table (§36.27; written only by the links body with the sampler
/// on).
pub static LINK_TABLE: LiveLinkTable = LinkTable::new();

/// ` n=… v_mm=… q=… n_free=… q_free=…`.
struct Totals<'a>(&'a LinkTotals);

impl core::fmt::Display for Totals<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let t = self.0;
        write!(
            f,
            "n={} v_mm={} q={} n_free={} q_free={}",
            t.n, t.v_mm, t.q, t.n_free, t.q_free
        )
    }
}

/// `l=123 d=0 on: n=… v_mm=… q=… n_free=… q_free=… ; off: n=… …`.
impl core::fmt::Display for LinkRow {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "l={} d={} on: {} ; off: {}",
            self.link,
            self.dir,
            Totals(&self.on),
            Totals(&self.off)
        )
    }
}

/// The summary line body: `rows=… out_of_range=… cap=8192`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LinkSummary {
    /// Rows printed (link directions with a sample).
    pub rows: u32,
    /// Samples not stored.
    pub out_of_range: u32,
    /// [`LINK_CAP`].
    pub cap: u32,
}

impl core::fmt::Display for LinkSummary {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "rows={} out_of_range={} cap={}",
            self.rows, self.out_of_range, self.cap
        )
    }
}

impl<const ROWS: usize> LinkTable<ROWS> {
    /// The summary (counts the rows; no allocation).
    #[must_use]
    pub fn summary(&self) -> LinkSummary {
        LinkSummary {
            rows: u32::try_from(self.rows().count()).unwrap_or(u32::MAX),
            out_of_range: self.out_of_range(),
            cap: Self::CAP,
        }
    }
}
