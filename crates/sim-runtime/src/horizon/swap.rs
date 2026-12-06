//! §36.28 reader `all` by swapping `h` around the game's own horizon
//! writer `0x72e2c0` (portable part: the reference-step rule and its
//! cache, the verify comparison, the counters, the line, the stub choice
//! per site).
//!
//! **What the stub does.** At the pre-pass sites `0x735e29` (boxes) and
//! `0x735ecc` (links) the `h` swap stub ([`super::live`]) writes the
//! reference step into `[veh+0x29c]`, calls `0x72e2c0` for real and puts
//! the game's `h` back. Inside `0x72e2c0` `h` is read exactly once
//! (`0x72e311`) and feeds only the two `h` factors of the horizon stored
//! at `0x72e36b` [V, §36.28], so the game itself stores `H(h_r)`: the same
//! bits as the stage-1 rewrite `game_horizon(inputs, h_r)`. No find, no
//! trip record, no arithmetic of ours per car.
//!
//! **The cache.** `h` is the vehicle manager's step, the same for every car
//! of a sub-step. The stub compares `[veh+0x29c]` with
//! [`super::HorizonState::h_seen`]; on a match it swaps in
//! [`super::HorizonState::h_ref`]. Otherwise one Rust call
//! ([`super::HorizonState::ref_fill`]) computes the reference step with
//! the `Settings` rule ([`h_ref_bits`]), stores the pair and the stub goes
//! on. Both words are [`H_NONE`] after arm, disarm, drain and every
//! cartraffic frame begin, so the slow path runs at least once per frame
//! and once per changed `h` (the split changes `h` between sub-steps).
//!
//! **What it cannot do.** The swapped horizon is the car's horizon for
//! every reader of the sub-step and for other cars' tests on it (like the
//! stage-1 rewrite). There is no per-car guard, self-test or speed
//! threshold (`SC13_HORIZON_MIN_V` above 0 is refused with it). The lot
//! pass (`0x72f61f` in `0x72f5f0`) is not redirected: lot cars keep the
//! game's step.

use core::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use super::{
    AgentFrom, FACTS, Inputs, MAX_H, Reader, RefStep, Settings, StubSet, agent_of, entry_index,
    game_horizon,
};
use crate::car_step::add64;

/// The "no value" pattern of [`super::HorizonState::h_seen`] and
/// [`super::HorizonState::h_ref`]: a NaN, never a valid step. An `h` with
/// exactly these bits matches the empty cache and is swapped with its own
/// bits (no change, not counted). The one exception: while another thread
/// invalidates the cache in the middle of a swap (drain, a caught panic),
/// such an `h` may get the last filled step. A step the game can use is
/// never this NaN.
pub const H_NONE: u32 = 0xFFFF_FFFF;
const _: () = assert!(f32::from_bits(H_NONE).is_nan());

/// The reference step bits of reader `all` for the `h` bits `h`: `h_r =
/// s.h_for(all, h)` when `h` is finite, `0 < h <= 0.1` and `0 < h_r <= h`
/// (so `h_r` is finite); `None` otherwise (the stub then swaps in `h`
/// itself: the game's horizon).
#[must_use]
pub fn h_ref_bits(s: &Settings, h: u32) -> Option<u32> {
    let hf = f32::from_bits(h);
    if !(hf.is_finite() && hf > 0.0 && hf <= MAX_H) {
        return None;
    }
    let r = s.h_for(Reader::All, hf);
    (r > 0.0 && r <= hf).then_some(r.to_bits())
}

// ---------------------------------------------------------------------------
// Which stub each site of `all` gets.

/// The stub of one site of `all`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AllStub {
    /// The stage-1 stub and Rust body (`body_boxes` / `body_links`).
    Stage1,
    /// The `h` swap stub.
    Swap,
    /// The `h` swap stub with the verify check after the call.
    SwapVerify,
}

impl AllStub {
    /// The name in the install line.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Stage1 => "stage-1 stub",
            Self::Swap => "h swap stub",
            Self::SwapVerify => "h swap stub with the verify check",
        }
    }

    /// `true` for the two swap stubs.
    #[must_use]
    pub const fn is_swap(self) -> bool {
        !matches!(self, Self::Stage1)
    }
}

/// The stubs of `all`'s boxes and links sites for the stub set `stub`
/// with the group speed sampler requested (`sampler`): `full` = stage 1 at
/// both; `lean` / `verify` = the swap stubs, except the links site with
/// the sampler (the sampler needs the stage-1 links body: sample, then
/// rewrite).
#[must_use]
pub const fn all_stubs(stub: StubSet, sampler: bool) -> [AllStub; 2] {
    let swap = match stub {
        StubSet::Full => return [AllStub::Stage1, AllStub::Stage1],
        StubSet::Lean => AllStub::Swap,
        StubSet::Verify => AllStub::SwapVerify,
    };
    [swap, if sampler { AllStub::Stage1 } else { swap }]
}

/// The site labels of `all`, boxes then links.
pub const SITE_NAMES: [&str; 2] = ["boxes 0x735e29", "links 0x735ecc"];

/// The per-site part of `all`'s install line: `boxes 0x735e29: h swap
/// stub; links 0x735ecc: stage-1 stub (the group speed sampler samples
/// there); …; the lot pass 0x72f61f …`.
pub struct AllSites(pub [AllStub; 2]);

/// The swap note of [`AllSites`] (when a site has a swap stub).
pub const SWAP_NOTE: &str = "§36.28: [veh+0x29c] = the reference step around the call and the game's h back after it, so 0x72e2c0 itself stores H(h_r) for every reader of the car; no per-car guard, self-test or speed threshold";
/// The lot-pass note of [`AllSites`].
pub const LOT_NOTE: &str =
    "the lot pass 0x72f61f (cars on lot paths) is not redirected and keeps the game's step";

impl core::fmt::Display for AllSites {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        for (i, (name, s)) in SITE_NAMES.iter().zip(self.0).enumerate() {
            if i > 0 {
                f.write_str("; ")?;
            }
            write!(f, "{name}: {}", s.name())?;
            if i == 1 && s == AllStub::Stage1 && self.0[0].is_swap() {
                f.write_str(" (the group speed sampler samples there)")?;
            }
        }
        if self.0.iter().any(|s| s.is_swap()) {
            write!(f, "; {SWAP_NOTE}")?;
        }
        write!(f, "; {LOT_NOTE}")
    }
}

/// [`SITES`] bit: the boxes site has a swap stub.
pub const SITE_BOXES: u32 = 1;
/// [`SITES`] bit: the links site has a swap stub.
pub const SITE_LINKS: u32 = 2;
/// [`SITES`] bit: the swap stubs are the verify ones.
pub const SITE_VERIFY: u32 = 4;

/// The [`SITES`] word for the installed stubs of `all`.
#[must_use]
pub fn sites_word(s: [AllStub; 2]) -> u32 {
    let mut w = 0;
    for (bit, x) in [SITE_BOXES, SITE_LINKS].into_iter().zip(s) {
        if x.is_swap() {
            w |= bit;
        }
        if x == AllStub::SwapVerify {
            w |= SITE_VERIFY;
        }
    }
    w
}

// ---------------------------------------------------------------------------
// The verify check.

/// The outcome of one verify check.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verify {
    /// The stored horizon is bit-equal to `game_horizon(inputs, h_ref)`.
    Ok,
    /// It is not.
    Mismatch,
    /// The car was not located (removed by the call, not in the map, the
    /// trip record unreadable): nothing compared.
    Skipped,
}

/// After a swapped call: the stage-1 locate (entry → index → the find →
/// the agent → `vmax` through `trip`) and inputs (the game's `h` back in
/// `[veh+0x29c]`), then `[A+0x164]` against `game_horizon(inputs, h_ref)`
/// BIT for bit, `h_ref` = the bits the stub swapped in. Never writes.
#[must_use]
pub fn verify_stored(
    read: &impl Fn(u32) -> u32,
    trip: &impl Fn(u32, u32) -> Option<u32>,
    find: &impl Fn(u32, u32) -> [u32; 2],
    veh: u32,
    entry: u32,
    h_ref: u32,
) -> Verify {
    let Ok(idx) = entry_index(read, entry) else {
        return Verify::Skipped;
    };
    let Ok((agent, _)) = agent_of(read, find, veh, idx, AgentFrom::Find) else {
        return Verify::Skipped;
    };
    let Some(vmax) = trip(veh, idx) else {
        return Verify::Skipped;
    };
    let f = FACTS;
    let fl = |a: u32| f32::from_bits(read(a));
    let x = Inputs {
        h: fl(veh.wrapping_add(f.veh_h)),
        horizon: fl(agent.wrapping_add(f.horizon)),
        v: fl(agent.wrapping_add(f.speed)),
        accel: fl(agent.wrapping_add(f.accel)),
        vmax: f32::from_bits(vmax),
        inv_decel: fl(agent.wrapping_add(f.inv_decel)),
        g: fl(veh.wrapping_add(f.veh_g)),
        length: fl(agent.wrapping_add(f.length)),
    };
    if game_horizon(&x, f32::from_bits(h_ref)).to_bits() == x.horizon.to_bits() {
        Verify::Ok
    } else {
        Verify::Mismatch
    }
}

// ---------------------------------------------------------------------------
// Cells, totals, line.

/// The swap stubs' counter cells. The first eight are incremented by the
/// stubs themselves (addressed by offset).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum SwapCell {
    /// Swapped calls at the boxes site (stub, the common path's one plain
    /// `inc`).
    Swap0 = 0,
    /// Swapped calls at the links site (stub).
    Swap1,
    /// Pass-throughs: inactive (outside the cartraffic frame, disarmed,
    /// kill switch) (stub, `lock inc`).
    Inactive,
    /// Pass-throughs: `ecx` is not the cartraffic object (stub, `lock`).
    OtherThis,
    /// Pass-throughs: not the main thread (stub, `lock`).
    Thread,
    /// §36.27 OFF block: the game's `h` (stub).
    AltOff,
    /// §36.25 groups on: `transIdx` bit 0 clear, the game's `h` (stub).
    Group,
    /// Groups on: `transIdx` negative (a removed car), the game's `h`
    /// (stub).
    Removed,
    /// Slow-path calls: the reference step computed for a new `h`.
    Slow,
    /// Of them: a guard failed, the reference step is `h` itself.
    Kept,
    /// Verify: bit-equal at the boxes site.
    VerifyOk0,
    /// Verify: bit-equal at the links site.
    VerifyOk1,
    /// Verify: a mismatch at the boxes site.
    VerifyBad0,
    /// Verify: a mismatch at the links site.
    VerifyBad1,
    /// Verify: not located at the boxes site.
    VerifySkip0,
    /// Verify: not located at the links site.
    VerifySkip1,
    /// Trip-window refreshes made by the verify check.
    Refresh,
}

/// Number of [`SwapCell`]s.
pub const SWAP_CELLS: usize = SwapCell::Refresh as usize + 1;
const _: () = assert!(
    SwapCell::Swap0 as usize == 0
        && SwapCell::Swap1 as usize == 1
        && SwapCell::Inactive as usize == 2
        && SwapCell::OtherThis as usize == 3
        && SwapCell::Thread as usize == 4
        && SwapCell::AltOff as usize == 5
        && SwapCell::Group as usize == 6
        && SwapCell::Removed as usize == 7
);

/// Main thread only: a plain read-modify-write, like the stub's `inc`.
#[inline]
fn bump(c: &AtomicU32) {
    c.store(c.load(Ordering::Relaxed).wrapping_add(1), Ordering::Relaxed);
}

/// The swap stubs' cells (one static instance for both sites).
#[repr(C)]
#[derive(Debug)]
pub struct SwapCells {
    /// [`SwapCell`] values.
    pub cells: [AtomicU32; SWAP_CELLS],
}

impl Default for SwapCells {
    fn default() -> Self {
        Self::new()
    }
}

impl SwapCells {
    /// Zeroed.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            cells: [const { AtomicU32::new(0) }; SWAP_CELLS],
        }
    }

    /// Increments one cell (main thread).
    pub fn bump(&self, c: SwapCell) {
        bump(&self.cells[c as usize]);
    }

    /// One cell's value.
    #[must_use]
    pub fn get(&self, c: SwapCell) -> u32 {
        self.cells[c as usize].load(Ordering::Relaxed)
    }

    /// Takes (reads and resets) every cell.
    #[must_use]
    pub fn take(&self) -> [u32; SWAP_CELLS] {
        let mut out = [0u32; SWAP_CELLS];
        for (d, c) in out.iter_mut().zip(&self.cells) {
            *d = c.swap(0, Ordering::AcqRel);
        }
        out
    }

    /// Resets every cell.
    pub fn reset(&self) {
        let _ = self.take();
    }

    /// Counts one verify check at `site` (0 boxes, 1 links).
    pub fn record_verify(&self, site: usize, v: Verify) {
        let base = match v {
            Verify::Ok => SwapCell::VerifyOk0,
            Verify::Mismatch => SwapCell::VerifyBad0,
            Verify::Skipped => SwapCell::VerifySkip0,
        } as usize;
        if let Some(c) = self.cells.get(base + (site & 1)) {
            bump(c);
        }
    }
}

/// A copy of the totals.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SwapSnapshot {
    /// [`SwapCell`] totals.
    pub counts: [u64; SWAP_CELLS],
    /// Cartraffic frames folded.
    pub frames: u64,
}

impl SwapSnapshot {
    /// One counter.
    #[must_use]
    pub fn n(&self, c: SwapCell) -> u64 {
        self.counts[c as usize]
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

/// 64-bit totals of the swap cells.
#[derive(Debug)]
pub struct SwapStats {
    counts: [AtomicU64; SWAP_CELLS],
    frames: AtomicU64,
}

impl Default for SwapStats {
    fn default() -> Self {
        Self::new()
    }
}

impl SwapStats {
    /// Zeroed.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            counts: [const { AtomicU64::new(0) }; SWAP_CELLS],
            frames: AtomicU64::new(0),
        }
    }

    /// Folds one frame's cells. Never inlined; every 64-bit add goes
    /// through [`add64`]; zero cells add nothing.
    #[inline(never)]
    pub fn fold(&self, c: &[u32; SWAP_CELLS]) {
        add64(&self.frames, 1);
        for (d, v) in self.counts.iter().zip(c) {
            if *v != 0 {
                add64(d, u64::from(*v));
            }
        }
    }

    /// The totals.
    #[must_use]
    pub fn snapshot(&self) -> SwapSnapshot {
        let mut s = SwapSnapshot::default();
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

/// The live swap cells (both sites).
pub static CELLS_SWAP: SwapCells = SwapCells::new();
/// The live swap totals.
pub static STATS_SWAP: SwapStats = SwapStats::new();
/// The installed swap sites ([`SITE_BOXES`] | [`SITE_LINKS`] |
/// [`SITE_VERIFY`]; 0 = none), for the lines; cleared at drain.
pub static SITES: AtomicU32 = AtomicU32::new(0);

/// The `horizon swap (...)` line body.
pub struct SwapReport<'a> {
    /// The counters (whole run or delta).
    pub s: &'a SwapSnapshot,
    /// The reference step rule.
    pub rule: RefStep,
    /// The [`SITES`] word.
    pub sites: u32,
}

impl core::fmt::Display for SwapReport<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        use SwapCell as C;
        let s = self.s;
        let n = |c| s.n(c);
        write!(
            f,
            "stub {}; {}; sites",
            if self.sites & SITE_VERIFY != 0 {
                "verify"
            } else {
                "lean"
            },
            self.rule
        )?;
        for (i, (bit, name)) in [SITE_BOXES, SITE_LINKS]
            .into_iter()
            .zip(SITE_NAMES)
            .enumerate()
        {
            write!(
                f,
                "{} {name} {}",
                if i == 0 { "" } else { "," },
                if self.sites & bit != 0 {
                    "swap"
                } else {
                    "stage-1"
                }
            )?;
        }
        write!(
            f,
            "; {} cartraffic frames; swapped boxes {} links {}; pass-throughs inactive/other this/thread {}/{}/{}; kept the game's h: alt off {}, not in group {}, removed {}; reference step computed {} (guard failed, h kept {}); verify boxes ok {} mismatch {} skipped {}, links ok {} mismatch {} skipped {}; trip window refreshes {}",
            s.frames,
            n(C::Swap0),
            n(C::Swap1),
            n(C::Inactive),
            n(C::OtherThis),
            n(C::Thread),
            n(C::AltOff),
            n(C::Group),
            n(C::Removed),
            n(C::Slow),
            n(C::Kept),
            n(C::VerifyOk0),
            n(C::VerifyBad0),
            n(C::VerifySkip0),
            n(C::VerifyOk1),
            n(C::VerifyBad1),
            n(C::VerifySkip1),
            n(C::Refresh),
        )
    }
}
