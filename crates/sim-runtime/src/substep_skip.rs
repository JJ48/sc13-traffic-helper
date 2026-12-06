//! Extra-piece call skips and the gridlock-cull counter inside the car
//! sub-step `0x736080` (§36.17).
//!
//! **Skips** (`SC13_CAR_STEP_EXTRA_SKIP=<groups>`, only with
//! `SC13_CAR_STEP_EXTRA`, §36.16): chosen direct calls of the sub-step body
//! are redirected (`E8 rel32`, through [`crate::hooks::HookRegistry`]) to a
//! per-site naked stub. While the group's bit in [`SKIP_ACTIVE`] is clear
//! the stub tail-jumps to the original callee (stack and every register
//! untouched). While it is set, the stub returns at once with the callee's
//! own stack cleanup (`ret N`) and the row's result rule, so the call does
//! not run. The slot-37 stub sets the bits only around the §36.16 extra
//! pieces; physics pieces and pass-through frames never see a set bit.
//!
//! **Cull counter** (`SC13_CAR_STEP_CULL_COUNT=1`, any car step mode): the
//! gridlock-cull call #19 (`0x736698` → `0x89daa0`) gets a counting stub on
//! every sub-step. It calls the original for real (two stack arguments
//! re-pushed, `ecx` untouched) and counts the call, the cars delivered
//! (`eax`) and the calls that delivered at least one car.
//!
//! **Counting.** The stubs increment plain `u32` cells with a non-atomic
//! `inc` / `add` (main thread only: the sub-step runs only on the main
//! thread). The slot-37 stub takes the cells once per frame ([`take_cells`])
//! and folds them into the 64-bit counters of
//! [`crate::car_step::CarStepStats`] through `car_step::add64`.
//!
//! The site table is [`crate::profiles::CAR_SUBSTEP_SITES`]. Everything
//! here except [`live`] is portable and allocation-free.

use core::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use crate::profiles::CAR_SUBSTEP_SITES;

/// Environment variable (§36.17): comma-separated skip groups for the
/// §36.16 extra pieces ([`SkipGroup`] names, or `physics`). Only with
/// `SC13_CAR_STEP_EXTRA`.
pub const CAR_STEP_EXTRA_SKIP_ENV: &str = "SC13_CAR_STEP_EXTRA_SKIP";
/// Environment variable (§36.17): `1` counts the gridlock-cull calls (#19)
/// on every sub-step; `0` or unset = off. With any car step mode.
pub const CAR_STEP_CULL_COUNT_ENV: &str = "SC13_CAR_STEP_CULL_COUNT";

/// A group of call sites that one name in [`CAR_STEP_EXTRA_SKIP_ENV`]
/// switches off on extra pieces.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum SkipGroup {
    /// #1, #2: compaction of the link / box and lot car vectors.
    Compact = 0,
    /// #4, #5: box and lot sorts (#3, the slot-38 link sort, is indirect
    /// and not redirected).
    Sort = 1,
    /// #6: the pre-pass `0x735d90`.
    Prepass = 2,
    /// #7, #8: car-following `0x735300` (links, boxes).
    Follow = 3,
    /// #11: lot-path following `0x72f5f0`.
    LotFollow = 4,
    /// #12, #13: the integrator `0x7339e0` (links, boxes).
    Integrate = 5,
    /// #14, #15: lot drive `0x72d3d0` and lot departure `0x72e970`.
    LotMove = 6,
    /// #19: the gridlock cull `0x89daa0`.
    Cull = 7,
    /// #23: the spawn service `0x730810` (with the `+0x2bc` save and
    /// restore).
    Spawn = 8,
}

/// Number of [`SkipGroup`]s.
pub const GROUPS: usize = 9;

/// The `physics` alias: every group that moves or steers cars.
pub const PHYSICS_GROUPS: u32 = SkipGroup::Sort.bit()
    | SkipGroup::Prepass.bit()
    | SkipGroup::Follow.bit()
    | SkipGroup::LotFollow.bit()
    | SkipGroup::Integrate.bit()
    | SkipGroup::LotMove.bit();

/// Every group bit.
pub const ALL_GROUPS: u32 = (1 << GROUPS) - 1;

impl SkipGroup {
    /// All groups, by index.
    pub const ALL: [Self; GROUPS] = [
        Self::Compact,
        Self::Sort,
        Self::Prepass,
        Self::Follow,
        Self::LotFollow,
        Self::Integrate,
        Self::LotMove,
        Self::Cull,
        Self::Spawn,
    ];

    /// The name in [`CAR_STEP_EXTRA_SKIP_ENV`] and in the log.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Compact => "compact",
            Self::Sort => "sort",
            Self::Prepass => "prepass",
            Self::Follow => "follow",
            Self::LotFollow => "lotfollow",
            Self::Integrate => "integrate",
            Self::LotMove => "lotmove",
            Self::Cull => "cull",
            Self::Spawn => "spawn",
        }
    }

    /// The group's bit in a group mask and in [`SKIP_ACTIVE`].
    #[must_use]
    pub const fn bit(self) -> u32 {
        1 << self as u32
    }
}

/// Why a [`CAR_STEP_EXTRA_SKIP_ENV`] value is invalid.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GroupListError {
    /// No group at all, or an empty item (`a,,b`).
    Empty,
    /// A name that is not a group or `physics`.
    Unknown,
}

/// Parses a comma-separated group list (ASCII case-insensitive, spaces
/// around names allowed; `physics` = [`PHYSICS_GROUPS`]) into a group mask.
///
/// # Errors
/// [`GroupListError::Empty`] for an empty list or item,
/// [`GroupListError::Unknown`] for any other name.
pub fn parse_groups(v: &str) -> Result<u32, GroupListError> {
    let mut mask = 0u32;
    for item in v.split(',') {
        let item = item.trim();
        if item.is_empty() {
            return Err(GroupListError::Empty);
        }
        if item.eq_ignore_ascii_case("physics") {
            mask |= PHYSICS_GROUPS;
            continue;
        }
        let g = SkipGroup::ALL
            .iter()
            .find(|g| item.eq_ignore_ascii_case(g.name()))
            .ok_or(GroupListError::Unknown)?;
        mask |= g.bit();
    }
    if mask == 0 {
        return Err(GroupListError::Empty);
    }
    Ok(mask)
}

/// Displays a group mask as `name,name` (`none` for an empty mask).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GroupList(pub u32);

impl core::fmt::Display for GroupList {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let mut first = true;
        for g in SkipGroup::ALL {
            if self.0 & g.bit() != 0 {
                if !first {
                    f.write_str(",")?;
                }
                f.write_str(g.name())?;
                first = false;
            }
        }
        if first {
            f.write_str("none")?;
        }
        Ok(())
    }
}

/// What a skipped call leaves in `eax`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SkipResult {
    /// Nothing: `eax` as the caller had it (the default; the body may keep
    /// a value in `eax` across a call it knows does not clobber it).
    Keep,
    /// `eax = 0`.
    EaxZero,
    /// `al = 0`, the rest of `eax` kept.
    AlZero,
}

impl SkipResult {
    /// The stub's `and eax, mask` operand (`-1` keeps `eax`).
    #[must_use]
    pub const fn eax_mask(self) -> i32 {
        match self {
            Self::Keep => -1,
            Self::EaxZero => 0,
            Self::AlZero => -256,
        }
    }

    /// Log name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Keep => "eax kept",
            Self::EaxZero => "eax = 0",
            Self::AlZero => "al = 0",
        }
    }
}

/// Number of rows in [`CAR_SUBSTEP_SITES`].
pub const SITES: usize = 14;
/// Index of the gridlock-cull row (#19) in [`CAR_SUBSTEP_SITES`].
pub const CULL_SITE: usize = 12;
/// Cull counter cells: calls, calls that delivered at least one car, cars
/// delivered, calls with an implausible result (`eax >= CULL_ODD_LIMIT`).
pub const CULL_CELLS_N: usize = 4;
/// A cull result at or above this (or "negative") is not added to the cars
/// and is counted as odd instead.
pub const CULL_ODD_LIMIT: u32 = 0x1_0000;

const _: () = assert!(CAR_SUBSTEP_SITES.len() == SITES);
const _: () = assert!(CAR_SUBSTEP_SITES[CULL_SITE].num == 19);
const _: () = assert!(matches!(
    CAR_SUBSTEP_SITES[CULL_SITE].group,
    SkipGroup::Cull
));
// The counting stub re-pushes exactly two stack arguments.
const _: () = assert!(CAR_SUBSTEP_SITES[CULL_SITE].stack_bytes == 8);

/// Group bits the stubs test: set by the slot-37 stub immediately before an
/// extra piece, cleared immediately after it (main thread only).
pub static SKIP_ACTIVE: AtomicU32 = AtomicU32::new(0);
/// The verified original callee of each site (indexed like
/// [`CAR_SUBSTEP_SITES`]); written before the site is patched and never
/// cleared, so a stub that is still running keeps a valid target.
pub static SITE_ORIG: [AtomicU32; SITES] = [const { AtomicU32::new(0) }; SITES];
/// Calls skipped, per site (non-atomic `inc` in the stubs; main thread).
pub static SKIP_CELLS: [AtomicU32; SITES] = [const { AtomicU32::new(0) }; SITES];
/// The cull counter cells ([`CULL_CELLS_N`]; non-atomic in the stub).
pub static CULL_CELLS: [AtomicU32; CULL_CELLS_N] = [const { AtomicU32::new(0) }; CULL_CELLS_N];
/// §36.35.8: cull calls that the two-rate cull stub with the counter
/// skipped (not in [`CULL_CELLS`]; non-atomic `inc` in the stub).
pub static CULL_TWO_RATE_SKIPPED: AtomicU32 = AtomicU32::new(0);

/// The installed skip groups and cull counter (bound after a successful
/// install, unbound at drain).
#[derive(Debug)]
pub struct SubstepSkip {
    skip: AtomicU32,
    count: AtomicBool,
    spawn_off: AtomicU32,
}

impl Default for SubstepSkip {
    fn default() -> Self {
        Self::new()
    }
}

/// What the slot-37 stub needs per frame.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SkipState {
    /// Skip group mask for extra pieces (`0` = none).
    pub skip: u32,
    /// `this + spawn_off`: the cars-waiting counter (`0` without `spawn`).
    pub spawn_off: u32,
    /// Any site installed: take the cells after the frame.
    pub on: bool,
}

impl SubstepSkip {
    /// Nothing bound.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            skip: AtomicU32::new(0),
            count: AtomicBool::new(false),
            spawn_off: AtomicU32::new(0),
        }
    }

    /// Binds the installed skip groups (`skip`), the cull counter and the
    /// verified `+0x2bc` offset (used only with [`SkipGroup::Spawn`]).
    pub fn bind(&self, skip: u32, count: bool, spawn_off: u32) {
        let spawn = if skip & SkipGroup::Spawn.bit() != 0 {
            spawn_off
        } else {
            0
        };
        self.spawn_off.store(spawn, Ordering::Relaxed);
        self.count.store(count, Ordering::Relaxed);
        self.skip.store(skip & ALL_GROUPS, Ordering::Release);
    }

    /// Unbinds (drain), clears [`SKIP_ACTIVE`] and every cell.
    pub fn unbind(&self) {
        self.skip.store(0, Ordering::Release);
        self.count.store(false, Ordering::Relaxed);
        self.spawn_off.store(0, Ordering::Relaxed);
        clear_active();
        let _ = take_cells(None);
    }

    /// The installed skip groups (`0` = none).
    #[must_use]
    pub fn skip(&self) -> u32 {
        self.skip.load(Ordering::Acquire)
    }

    /// `true` if the cull counter is installed.
    #[must_use]
    pub fn cull_count(&self) -> bool {
        self.count.load(Ordering::Relaxed)
    }

    /// The per-frame state of the slot-37 stub.
    #[must_use]
    pub fn state(&self) -> SkipState {
        let skip = self.skip();
        let count = self.cull_count();
        SkipState {
            skip,
            spawn_off: self.spawn_off.load(Ordering::Relaxed),
            on: skip != 0 || count,
        }
    }
}

/// The live skip state (slot-37 stub, main tick, drain).
pub static SUBSTEP: SubstepSkip = SubstepSkip::new();

/// Clears every skip bit (the stubs then call their originals).
#[inline]
pub fn clear_active() {
    SKIP_ACTIVE.store(0, Ordering::Release);
}

/// The cull cells now, without clearing them.
#[must_use]
pub fn peek_cull() -> [u32; CULL_CELLS_N] {
    let mut c = [0u32; CULL_CELLS_N];
    for (d, s) in c.iter_mut().zip(&CULL_CELLS) {
        *d = s.load(Ordering::Relaxed);
    }
    c
}

/// The stub cells of one frame, by group and piece kind.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Cells {
    /// Calls skipped, per [`SkipGroup`] index.
    pub skip: [u32; GROUPS],
    /// Cull counter cells on physics pieces and pass-through frames
    /// (`[0]`) and on extra pieces (`[1]`).
    pub cull: [[u32; CULL_CELLS_N]; 2],
    /// §36.35.8: cull calls skipped by two-rate stepping (counter on).
    pub cull_skipped: u32,
}

impl Cells {
    /// `true` if every cell is zero.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.skip.iter().all(|&v| v == 0)
            && self.cull.iter().flatten().all(|&v| v == 0)
            && self.cull_skipped == 0
    }
}

/// Takes (reads and zeroes) every cell. `at_extra` is [`peek_cull`] taken
/// right before the first extra piece of the frame (`None` if the frame ran
/// none): the cull counts up to it are physics, the rest extra. Main thread
/// only (the stubs increment the cells non-atomically).
#[must_use]
pub fn take_cells(at_extra: Option<[u32; CULL_CELLS_N]>) -> Cells {
    let mut out = Cells::default();
    for (row, cell) in CAR_SUBSTEP_SITES.iter().zip(&SKIP_CELLS) {
        let v = cell.swap(0, Ordering::Relaxed);
        if let Some(d) = out.skip.get_mut(row.group as usize) {
            *d = d.wrapping_add(v);
        }
    }
    out.cull_skipped = CULL_TWO_RATE_SKIPPED.swap(0, Ordering::Relaxed);
    let all = {
        let mut c = [0u32; CULL_CELLS_N];
        for (d, s) in c.iter_mut().zip(&CULL_CELLS) {
            *d = s.swap(0, Ordering::Relaxed);
        }
        c
    };
    match at_extra {
        None => out.cull[0] = all,
        Some(pre) => {
            for (i, (a, p)) in all.iter().zip(pre).enumerate() {
                // The cells only grow within a frame; saturate on a bug.
                out.cull[0][i] = p.min(*a);
                out.cull[1][i] = a.saturating_sub(p);
            }
        }
    }
    out
}

/// The live stubs (x86 only): one naked skip stub per row of
/// [`CAR_SUBSTEP_SITES`], and the counting stub of the cull site.
#[cfg(target_arch = "x86")]
pub mod live {
    use super::{CULL_CELLS, CULL_ODD_LIMIT, CULL_SITE, SITE_ORIG, SITES, SKIP_ACTIVE, SKIP_CELLS};
    use crate::profiles::CAR_SUBSTEP_SITES as T;

    /// A skip stub. Entered with the original callee's exact frame (`ecx` =
    /// `this`, `[esp]` = return address into `0x736080`, the stack
    /// arguments above it).
    ///
    /// - group bit clear: `jmp [SITE_ORIG + 4·idx]`, a tail jump with the
    ///   stack and every register as the caller left them (only EFLAGS
    ///   differ, which no caller reads after a call, §36.17);
    /// - group bit set: `inc [SKIP_CELLS + 4·idx]`, `and eax, keep` (`-1`
    ///   keeps `eax`), `ret pop`: the callee's own cleanup, nothing else
    ///   touched.
    macro_rules! site_stub {
        ($(#[$m:meta])* $name:ident, bit = $bit:expr, idx = $i:expr, keep = $keep:expr, pop = $pop:expr) => {
            $(#[$m])*
            ///
            /// # Safety
            /// Never called from Rust except by the x86 tests: only its
            /// address is written into the game's code.
            #[unsafe(naked)]
            pub unsafe extern "C" fn $name() {
                core::arch::naked_asm!(
                    "test dword ptr [{active}], {bit}",
                    "jnz 2f",
                    "jmp dword ptr [{orig} + {off}]",
                    "2:",
                    "inc dword ptr [{cells} + {off}]",
                    "and eax, {keep}",
                    "ret {pop}",
                    active = sym SKIP_ACTIVE,
                    orig = sym SITE_ORIG,
                    cells = sym SKIP_CELLS,
                    bit = const $bit,
                    off = const ($i) * 4,
                    keep = const $keep,
                    pop = const $pop,
                )
            }
        };
    }

    macro_rules! row_stub {
        ($name:ident, $i:literal) => {
            site_stub!(
                /// Skip stub of one row of [`crate::profiles::CAR_SUBSTEP_SITES`]
                /// (group bit, cleanup and result rule from the row).
                $name,
                bit = T[$i].group.bit(),
                idx = $i,
                keep = T[$i].result.eax_mask(),
                pop = T[$i].stack_bytes
            );
        };
    }

    row_stub!(site_stub_0, 0);
    row_stub!(site_stub_1, 1);
    row_stub!(site_stub_2, 2);
    row_stub!(site_stub_3, 3);
    row_stub!(site_stub_4, 4);
    row_stub!(site_stub_5, 5);
    row_stub!(site_stub_6, 6);
    row_stub!(site_stub_7, 7);
    row_stub!(site_stub_8, 8);
    row_stub!(site_stub_9, 9);
    row_stub!(site_stub_10, 10);
    row_stub!(site_stub_11, 11);
    row_stub!(site_stub_12, 12);
    row_stub!(site_stub_13, 13);

    /// The skip stubs, indexed like [`crate::profiles::CAR_SUBSTEP_SITES`].
    pub static SKIP_STUBS: [unsafe extern "C" fn(); SITES] = [
        site_stub_0,
        site_stub_1,
        site_stub_2,
        site_stub_3,
        site_stub_4,
        site_stub_5,
        site_stub_6,
        site_stub_7,
        site_stub_8,
        site_stub_9,
        site_stub_10,
        site_stub_11,
        site_stub_12,
        site_stub_13,
    ];

    /// The counting stub of the gridlock-cull site #19 (`0x736698` →
    /// `0x89daa0`, `__thiscall(vec, k)`, `ret 8`, `eax` = cars delivered).
    ///
    /// - `cull` bit set (extra piece with the `cull` group): the skip path
    ///   of the row, exactly as [`site_stub_12`];
    /// - otherwise a real call: the two stack arguments re-pushed, `call
    ///   [SITE_ORIG + 4·12]` with `ecx` untouched (the callee pops 8), then
    ///   `inc` calls, and either `add` cars `eax` (plus `inc` delivering
    ///   calls if `eax != 0`) or, for `eax >= CULL_ODD_LIMIT`, `inc` odd;
    ///   `ret 8`. `eax`, `ecx`, `edx` are left as the callee returned them;
    ///   `ebx/esi/edi/ebp` are never touched.
    ///
    /// # Safety
    /// Never called from Rust except by the x86 tests: only its address is
    /// written into the game's code.
    #[unsafe(naked)]
    pub unsafe extern "C" fn cull_count_stub() {
        core::arch::naked_asm!(
            "test dword ptr [{active}], {bit}",
            "jnz 3f",
            "push dword ptr [esp + 8]",
            "push dword ptr [esp + 8]",
            "call dword ptr [{orig} + {off}]",
            "inc dword ptr [{cull}]",
            "cmp eax, {odd}",
            "jae 4f",
            "add dword ptr [{cull} + 8], eax",
            "test eax, eax",
            "jz 5f",
            "inc dword ptr [{cull} + 4]",
            "5:",
            "ret {pop}",
            "4:",
            "inc dword ptr [{cull} + 12]",
            "ret {pop}",
            "3:",
            "inc dword ptr [{cells} + {off}]",
            "and eax, {keep}",
            "ret {pop}",
            active = sym SKIP_ACTIVE,
            orig = sym SITE_ORIG,
            cells = sym SKIP_CELLS,
            cull = sym CULL_CELLS,
            bit = const T[CULL_SITE].group.bit(),
            off = const CULL_SITE * 4,
            keep = const T[CULL_SITE].result.eax_mask(),
            pop = const T[CULL_SITE].stack_bytes,
            odd = const CULL_ODD_LIMIT,
        )
    }

    /// The stub for row `i`: the counting stub for the cull row when the
    /// counter is on, else the row's skip stub.
    #[must_use]
    pub fn stub_for(i: usize, cull_count: bool) -> Option<u32> {
        if i == CULL_SITE && cull_count {
            let f: unsafe extern "C" fn() = cull_count_stub;
            return Some(f as usize as u32);
        }
        SKIP_STUBS.get(i).map(|f| *f as usize as u32)
    }

    /// x86 stub tests, run from the sequential live test in `runtime`
    /// (the stub statics are process-wide).
    #[cfg(test)]
    pub(crate) mod tests {
        use core::sync::atomic::{AtomicU32, Ordering};

        use super::super::{CULL_CELLS, SKIP_CELLS, SkipGroup, take_cells};
        use super::{SITE_ORIG, SKIP_ACTIVE, T};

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

        /// A fake call site: pushes `nargs` arguments (`args[0]` last, so
        /// nearest the return address), loads marker values into
        /// `ebx/esi/edi/ebp`, `eax_in` / `ecx_in`, `call stub`, then records
        /// every register and the stack pointer change (and recovers its
        /// own stack whatever the stub did).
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

        fn probe(stub: u32, this: u32, eax_in: u32, args: &[u32]) -> Probe {
            let mut p = Probe {
                stub,
                nargs: args.len() as u32,
                ecx_in: this,
                eax_in,
                ..Probe::default()
            };
            p.args[..args.len()].copy_from_slice(args);
            // SAFETY: `stub` is one of the stubs under test (or a fake), with
            // `args.len()` stack arguments it pops itself.
            unsafe { probe_call(&mut p) };
            p
        }

        const MARKER: u32 = 0x600D_F00D;
        static CALLS: AtomicU32 = AtomicU32::new(0);
        static SEEN: [AtomicU32; 6] = [const { AtomicU32::new(0) }; 6];

        fn seen(this: u32, a: &[u32]) -> u32 {
            CALLS.fetch_add(1, Ordering::SeqCst);
            SEEN[0].store(this, Ordering::SeqCst);
            for (d, v) in SEEN[1..].iter().zip(a) {
                d.store(*v, Ordering::SeqCst);
            }
            MARKER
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

        // Test-only stubs of the other result rules (no row uses them).
        site_stub!(
            /// `eax = 0`, `ret 8`, on row 10's cells and original.
            test_stub_eax0_ret8,
            bit = SkipGroup::LotMove.bit(),
            idx = 10,
            keep = 0,
            pop = 8
        );
        site_stub!(
            /// `al = 0`, `ret 4`, on row 13's cells and original.
            test_stub_al0_ret4,
            bit = SkipGroup::Spawn.bit(),
            idx = 13,
            keep = -256,
            pop = 4
        );

        fn addr(f: unsafe extern "C" fn()) -> u32 {
            f as usize as u32
        }

        /// Clear bit: the callee once, same `this` and arguments, its `eax`
        /// back, stack balanced, callee-saved registers kept. Set bit: the
        /// callee never runs, stack balanced, registers kept, `eax` per
        /// `keep`, one skip counted on `cell`.
        fn check_shape(stub: u32, cell: usize, bit: u32, callee: u32, nargs: usize, keep: i32) {
            const THIS: u32 = 0x1234_5678;
            const EAX_IN: u32 = 0x00EA_A5ED;
            let args = [0xA1, 0xA2, 0xA3, 0xA4, 0xA5];
            let args = &args[..nargs];
            SITE_ORIG[cell].store(callee, Ordering::SeqCst);
            let _ = take_cells(None);
            CALLS.store(0, Ordering::SeqCst);
            SKIP_ACTIVE.store(0, Ordering::SeqCst);
            // Clear: a bit of another group set must not matter either.
            SKIP_ACTIVE.store(!bit & super::super::ALL_GROUPS, Ordering::SeqCst);
            let p = probe(stub, THIS, EAX_IN, args);
            assert_eq!(
                CALLS.load(Ordering::SeqCst),
                1,
                "{stub:#x}: callee ran once"
            );
            assert_eq!(SEEN[0].load(Ordering::SeqCst), THIS);
            for (i, a) in args.iter().enumerate() {
                assert_eq!(SEEN[i + 1].load(Ordering::SeqCst), *a, "arg {i}");
            }
            assert_eq!(p.eax, MARKER, "callee's eax");
            assert_eq!(p.esp_delta, 0, "callee popped its arguments");
            assert_eq!((p.ebx, p.esi, p.edi, p.ebp), (EBX, ESI, EDI, EBP));
            assert!(take_cells(None).is_empty(), "no skip counted");
            // Set: no call, balanced, eax per rule, one skip.
            SKIP_ACTIVE.store(bit, Ordering::SeqCst);
            let p = probe(stub, THIS, EAX_IN, args);
            SKIP_ACTIVE.store(0, Ordering::SeqCst);
            assert_eq!(CALLS.load(Ordering::SeqCst), 1, "{stub:#x}: callee skipped");
            assert_eq!(p.esp_delta, 0, "ret {} balanced", 4 * nargs);
            assert_eq!((p.ebx, p.esi, p.edi, p.ebp), (EBX, ESI, EDI, EBP));
            assert_eq!(p.eax, EAX_IN & keep as u32, "eax rule {keep}");
            assert_eq!(p.ecx, THIS, "ecx untouched on the skip path");
            assert_eq!(SKIP_CELLS[cell].load(Ordering::SeqCst), 1);
            let _ = take_cells(None);
        }

        static CULL_RET: AtomicU32 = AtomicU32::new(0);
        static CULL_N: AtomicU32 = AtomicU32::new(0);
        static CULL_ARGS: [AtomicU32; 3] = [const { AtomicU32::new(0) }; 3];

        /// Fake `0x89daa0`: records `ecx` and both arguments, returns
        /// `CULL_RET`, leaves markers in `ecx` / `edx`, `ret 8`.
        #[unsafe(naked)]
        unsafe extern "C" fn fake_cull() {
            core::arch::naked_asm!(
                "mov dword ptr [{a}], ecx",
                "mov eax, dword ptr [esp + 4]",
                "mov dword ptr [{a} + 4], eax",
                "mov eax, dword ptr [esp + 8]",
                "mov dword ptr [{a} + 8], eax",
                "inc dword ptr [{n}]",
                "mov eax, dword ptr [{r}]",
                "mov ecx, 0x0C1C1C1C",
                "mov edx, 0x0D2D2D2D",
                "ret 8",
                a = sym CULL_ARGS,
                n = sym CULL_N,
                r = sym CULL_RET,
            )
        }

        /// The skip stubs of every distinct shape, two test-only result
        /// rules, and the cull counting stub.
        pub(crate) fn stub_round_trip() {
            use super::super::CULL_SITE;
            let fake = |f: usize| f as u32;
            // Rows by shape: #1 (no args), #23 (`ret 4`), #14 (`ret 8`),
            // #7 (`ret 0x10`), #11 (`ret 0x14`), #19 skip stub (`ret 8`).
            let callee = |n: usize| match n {
                0 => fake(f0 as *const () as usize),
                1 => fake(f4 as *const () as usize),
                2 => fake(f8 as *const () as usize),
                4 => fake(f16 as *const () as usize),
                _ => fake(f20 as *const () as usize),
            };
            for i in [0usize, 13, 10, 5, 7, 12] {
                let row = T[i];
                let n = usize::from(row.stack_bytes / 4);
                check_shape(
                    addr(super::SKIP_STUBS[i]),
                    i,
                    row.group.bit(),
                    callee(n),
                    n,
                    row.result.eax_mask(),
                );
            }
            check_shape(
                addr(test_stub_eax0_ret8),
                10,
                SkipGroup::LotMove.bit(),
                callee(2),
                2,
                0,
            );
            check_shape(
                addr(test_stub_al0_ret4),
                13,
                SkipGroup::Spawn.bit(),
                callee(1),
                1,
                -256,
            );
            SITE_ORIG[10].store(T[10].callee_va, Ordering::SeqCst);
            SITE_ORIG[13].store(T[13].callee_va, Ordering::SeqCst);

            // The cull counting stub: a real call, `eax` back, the callee's
            // `ecx` / `edx` back, counts by result.
            SITE_ORIG[CULL_SITE].store(fake_cull as *const () as usize as u32, Ordering::SeqCst);
            let stub = addr(super::cull_count_stub);
            let _ = take_cells(None);
            SKIP_ACTIVE.store(0, Ordering::SeqCst);
            CULL_N.store(0, Ordering::SeqCst);
            for (ret, n) in [
                (3u32, 1u32),
                (0, 2),
                (5, 3),
                (0x0002_0000, 4),
                (u32::MAX, 5),
            ] {
                CULL_RET.store(ret, Ordering::SeqCst);
                // A set bit of another group must not skip the cull.
                SKIP_ACTIVE.store(SkipGroup::Spawn.bit(), Ordering::SeqCst);
                let p = probe(stub, 0x00C0_FFEE, 0x00EA_A5ED, &[0x7EC0, 9]);
                SKIP_ACTIVE.store(0, Ordering::SeqCst);
                assert_eq!(CULL_N.load(Ordering::SeqCst), n, "original called");
                assert_eq!(
                    CULL_ARGS.each_ref().map(|a| a.load(Ordering::SeqCst)),
                    [0x00C0_FFEE, 0x7EC0, 9]
                );
                assert_eq!(p.eax, ret, "eax as the callee returned it");
                assert_eq!((p.ecx, p.edx), (0x0C1C_1C1C, 0x0D2D_2D2D));
                assert_eq!(p.esp_delta, 0);
                assert_eq!((p.ebx, p.esi, p.edi, p.ebp), (EBX, ESI, EDI, EBP));
            }
            assert_eq!(
                CULL_CELLS.each_ref().map(|c| c.load(Ordering::SeqCst)),
                [5, 2, 8, 2],
                "calls, delivering, cars, odd"
            );
            // Skip path with the `cull` bit: no call, eax kept, one skip.
            SKIP_ACTIVE.store(SkipGroup::Cull.bit(), Ordering::SeqCst);
            let p = probe(stub, 0x00C0_FFEE, 0x00EA_A5ED, &[0x7EC0, 9]);
            SKIP_ACTIVE.store(0, Ordering::SeqCst);
            assert_eq!(CULL_N.load(Ordering::SeqCst), 5, "skipped");
            assert_eq!(p.eax, 0x00EA_A5ED);
            assert_eq!(p.ecx, 0x00C0_FFEE);
            assert_eq!(p.esp_delta, 0);
            assert_eq!((p.ebx, p.esi, p.edi, p.ebp), (EBX, ESI, EDI, EBP));
            assert_eq!(SKIP_CELLS[CULL_SITE].load(Ordering::SeqCst), 1);
            let c = take_cells(None);
            assert_eq!(c.skip[SkipGroup::Cull as usize], 1);
            assert_eq!(c.cull[0], [5, 2, 8, 2]);
            for (slot, row) in SITE_ORIG.iter().zip(&T) {
                slot.store(row.callee_va, Ordering::SeqCst);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::profiles::CAR_SUBSTEP_SITES;

    #[test]
    fn group_lists_parse_and_reject() {
        let b = |g: SkipGroup| g.bit();
        assert_eq!(parse_groups("cull"), Ok(b(SkipGroup::Cull)));
        assert_eq!(
            parse_groups(" Follow , integrate"),
            Ok(b(SkipGroup::Follow) | b(SkipGroup::Integrate))
        );
        assert_eq!(parse_groups("physics"), Ok(PHYSICS_GROUPS));
        assert_eq!(
            parse_groups("physics,spawn,sort"),
            Ok(PHYSICS_GROUPS | b(SkipGroup::Spawn))
        );
        assert_eq!(parse_groups(""), Err(GroupListError::Empty));
        assert_eq!(parse_groups(" , "), Err(GroupListError::Empty));
        assert_eq!(parse_groups("cull,,spawn"), Err(GroupListError::Empty));
        assert_eq!(parse_groups("cache"), Err(GroupListError::Unknown));
        assert_eq!(parse_groups("cull spawn"), Err(GroupListError::Unknown));
        let all = SkipGroup::ALL.map(|g| g.name()).join(",");
        assert_eq!(parse_groups(&all), Ok(ALL_GROUPS));
        assert_eq!(GroupList(ALL_GROUPS).to_string(), all);
        assert_eq!(GroupList(0).to_string(), "none");
        assert_eq!(
            GroupList(PHYSICS_GROUPS).to_string(),
            "sort,prepass,follow,lotfollow,integrate,lotmove"
        );
        for (i, g) in SkipGroup::ALL.iter().enumerate() {
            assert_eq!(*g as usize, i);
        }
    }

    /// Every group has at least one row, every row its own HookId, and the
    /// physics alias covers exactly the step-moving rows.
    #[test]
    fn site_table_is_consistent() {
        for g in SkipGroup::ALL {
            assert!(
                CAR_SUBSTEP_SITES.iter().any(|r| r.group == g),
                "{} has no site",
                g.name()
            );
        }
        for (i, r) in CAR_SUBSTEP_SITES.iter().enumerate() {
            assert_eq!(r.id.kind(), crate::hooks::HookKind::CallRel32);
            for s in &CAR_SUBSTEP_SITES[i + 1..] {
                assert_ne!(r.id, s.id);
                assert!(r.site_va + 5 <= s.site_va, "rows in address order");
            }
            assert!(matches!(r.stack_bytes, 0 | 4 | 8 | 0x10 | 0x14));
            assert_eq!(
                r.result,
                SkipResult::Keep,
                "§36.17: no in-scope site reads eax"
            );
            assert!((0x0073_6080..0x0073_68b8).contains(&r.site_va));
        }
    }

    #[test]
    fn cells_split_cull_counts_at_the_first_extra_piece() {
        // Portable: the stubs' cells are plain statics; this test is the
        // only one in this binary that touches them.
        let _ = take_cells(None);
        SKIP_CELLS[5].store(3, Ordering::Relaxed); // #7 follow
        SKIP_CELLS[6].store(2, Ordering::Relaxed); // #8 follow
        SKIP_CELLS[13].store(4, Ordering::Relaxed); // #23 spawn
        for (c, v) in CULL_CELLS.iter().zip([5u32, 2, 7, 0]) {
            c.store(v, Ordering::Relaxed);
        }
        let pre = peek_cull();
        for (c, v) in CULL_CELLS.iter().zip([9u32, 3, 8, 1]) {
            c.store(v, Ordering::Relaxed);
        }
        let x = take_cells(Some(pre));
        assert_eq!(x.skip[SkipGroup::Follow as usize], 5);
        assert_eq!(x.skip[SkipGroup::Spawn as usize], 4);
        assert_eq!(x.skip.iter().sum::<u32>(), 9);
        assert_eq!(x.cull, [[5, 2, 7, 0], [4, 1, 1, 1]]);
        assert!(take_cells(None).is_empty(), "taken = zeroed");
        CULL_CELLS[0].store(2, Ordering::Relaxed);
        assert_eq!(take_cells(None).cull, [[2, 0, 0, 0], [0; 4]]);
        // §36.35.8: the two-rate skipped calls, taken apart and folded.
        CULL_TWO_RATE_SKIPPED.store(6, Ordering::Relaxed);
        CULL_CELLS[0].store(1, Ordering::Relaxed);
        let x = take_cells(None);
        assert_eq!((x.cull[0][0], x.cull_skipped), (1, 6));
        assert!(!x.is_empty());
        assert!(take_cells(None).is_empty());
        let s = crate::car_step::CarStepStats::new();
        s.record_cells(&x);
        s.record_cells(&Cells {
            cull_skipped: 4,
            ..Cells::default()
        });
        let a = s.snapshot();
        assert_eq!((a.cull_counts(0).calls, a.cull_skipped), (1, 10));
        assert_eq!(a.since(&a).cull_skipped, 0);
        s.reset();
        assert_eq!(s.snapshot().cull_skipped, 0);
    }
}
