//! x86 round trip of the §36.23 horizon stubs (Windows only; run from the
//! sequential live test in `runtime`, because the statics are
//! process-wide). Every block takes the cells right before its call,
//! asserts that every other counter cell of that reader is 0, and asserts
//! the fake callee's calls as a delta.
//!
//! A naked fake call site pushes `n` arguments, loads markers into
//! `ebx/esi/edi/ebp`, `eax`, `edx` and `ecx = this`, calls the stub, and
//! records `eax`, `ecx`, `edx`, EFLAGS, `xmm0..7`, the stack pointer and
//! the x87 status word before and after. Two naked fake callees (3
//! arguments / `ret 0xc`, 4 arguments / `ret 0x10`) record `ecx`, `eax`,
//! `edx` and their arguments, read the agent's `+0x164` DURING the call,
//! optionally write a horizon (stage 1), write the entry's `transIdx` or
//! push one x87 value, and leave markers in `eax`, `ecx`, `edx`, `xmm0..7`
//! and EFLAGS. The find is the REAL `0x7232d0` code in an RWX page over
//! the fake map with the verified layout; the trip record is read through
//! the real trip window (its refresh through the real fail-closed reader
//! and `readable_len`), the tripwire raw.
//!
//! §36.25: [`reset_all`] also empties the trip window, so every block whose
//! body reaches the trip record counts exactly one `Refresh` in the cells
//! of the reader that read it (walk: entry → index → gate → agent → bit 4
//! → trip). Blocks that stop earlier (removed, not found, bit 4, group,
//! pass-throughs, x87 at stage 1) count none.
//!
//! §36.26: the `L*` blocks run the swap cases again through the LEAN stubs
//! ([`StubSet::Lean`]). They check only what the lean stubs keep
//! ([`check_lean`]: `ebx` / `esi` / `edi` / `ebp`, `esp`, the callee's
//! `ecx` and arguments, the x87 depth as the callee left it), never `eax`
//! / `edx` / EFLAGS / `xmm` after the call. The lean body counts `Calls0`
//! itself; there is no `X87` and no `Tripwire` count.

use core::sync::atomic::{AtomicU32, Ordering};

use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualFree,
};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

use super::super::{
    FACTS, GROUP_CELLS_LIVE, GROUP_STATS, GROUPS, GroupCell, HorizonCell, HorizonCells, IDENT,
    Mode, Reader, RefStep, STATE, Settings, StubSet, TRIP_WINDOW, cells, scope,
};
use super::{FIND, ORIG, ORIG_CURVE, ORIG_STOP, bind_kill, stubs};
use crate::profiles::FAST_FIND_BYTES;

const EBX: u32 = 0x0B0B_0B0B;
const ESI: u32 = 0x0515_1515;
const EDI: u32 = 0x0D1D_1D1D;
const EBP: u32 = 0x0EBE_BEBE;
/// `eax` / `edx` as the call site leaves them (the swap stubs pass them
/// to the original as on entry).
const EAX_IN: u32 = 0x1EAA_0101;
const EDX_IN: u32 = 0x1EDD_0303;
const EAX_M: u32 = 0x0EAA_0001;
const ECX_M: u32 = 0x0ECC_0002;
const EDX_M: u32 = 0x0EDD_0003;

/// Probe inputs: `[0]` stub, `[1]` `ecx`, `[2..2 + n]` the arguments.
static IN: [AtomicU32; 6] = [const { AtomicU32::new(0) }; 6];
/// The number of arguments the probe pushes.
static P_N: AtomicU32 = AtomicU32::new(0);
/// Probe outputs (u32 index): 0 eax, 1 ecx, 2 edx, 3 ebx, 4 esi, 5 edi,
/// 6 ebp, 7 eflags, 8 esp before the pushes, 9 esp after the call, 10 x87
/// status before, 11 after, 16..48 xmm0..7.
static R: [AtomicU32; 48] = [const { AtomicU32::new(0) }; 48];
static SAVE_SP: AtomicU32 = AtomicU32::new(0);
/// `1`: the probe pops one x87 value after recording.
static P_POP: AtomicU32 = AtomicU32::new(0);

/// Fake callee: `[0]` ecx, `[1]` eax, `[2]` edx at its entry, `[3..7]`
/// the arguments.
static F_SEEN: [AtomicU32; 7] = [const { AtomicU32::new(0) }; 7];
static F_N: AtomicU32 = AtomicU32::new(0);
/// `[0]` address the fake writes `[1]` to (stage 1: the horizon; 0 =
/// none), `[2]` address it writes `[3]` to (the entry's `transIdx`; 0 =
/// none), `[4]` `1` = push one x87 value, `[5]` address it reads into
/// [`F_DURING`] at its entry (the horizon; 0 = none).
static F_DO: [AtomicU32; 6] = [const { AtomicU32::new(0) }; 6];
/// What the callee saw at `[F_DO[5]]`.
static F_DURING: AtomicU32 = AtomicU32::new(0);
static F_XMM: [AtomicU32; 32] = [const { AtomicU32::new(0) }; 32];
static F_FLAGS: AtomicU32 = AtomicU32::new(0);

#[unsafe(naked)]
unsafe extern "C" fn probe_call() {
    core::arch::naked_asm!(
        "push ebp",
        "push ebx",
        "push esi",
        "push edi",
        "mov dword ptr [{sp}], esp",
        "fnstsw ax",
        "movzx eax, ax",
        "mov dword ptr [{r} + 40], eax",
        "mov dword ptr [{r} + 32], esp",
        "mov ecx, dword ptr [{n}]",
        "lea eax, [{inp} + 4*ecx + 4]",
        "test ecx, ecx",
        "jz 2f",
        "1:",
        "push dword ptr [eax]",
        "sub eax, 4",
        "dec ecx",
        "jnz 1b",
        "2:",
        "mov ebx, {ebx}",
        "mov esi, {esi}",
        "mov edi, {edi}",
        "mov ebp, {ebp}",
        "mov eax, {eax_in}",
        "mov edx, {edx_in}",
        "mov ecx, dword ptr [{inp} + 4]",
        "call dword ptr [{inp}]",
        "mov dword ptr [{r} + 36], esp",
        "pushfd",
        "pop dword ptr [{r} + 28]",
        "mov dword ptr [{r}], eax",
        "mov dword ptr [{r} + 4], ecx",
        "mov dword ptr [{r} + 8], edx",
        "mov dword ptr [{r} + 12], ebx",
        "mov dword ptr [{r} + 16], esi",
        "mov dword ptr [{r} + 20], edi",
        "mov dword ptr [{r} + 24], ebp",
        "movdqu xmmword ptr [{r} + 64], xmm0",
        "movdqu xmmword ptr [{r} + 80], xmm1",
        "movdqu xmmword ptr [{r} + 96], xmm2",
        "movdqu xmmword ptr [{r} + 112], xmm3",
        "movdqu xmmword ptr [{r} + 128], xmm4",
        "movdqu xmmword ptr [{r} + 144], xmm5",
        "movdqu xmmword ptr [{r} + 160], xmm6",
        "movdqu xmmword ptr [{r} + 176], xmm7",
        "fnstsw ax",
        "movzx eax, ax",
        "mov dword ptr [{r} + 44], eax",
        "cmp dword ptr [{pop}], 0",
        "je 3f",
        "fstp st(0)",
        "3:",
        "mov esp, dword ptr [{sp}]",
        "pop edi",
        "pop esi",
        "pop ebx",
        "pop ebp",
        "ret",
        sp = sym SAVE_SP,
        r = sym R,
        inp = sym IN,
        n = sym P_N,
        pop = sym P_POP,
        ebx = const EBX,
        esi = const ESI,
        edi = const EDI,
        ebp = const EBP,
        eax_in = const EAX_IN,
        edx_in = const EDX_IN,
    )
}

/// A fake callee with `$n` stack arguments and `ret 4·$n`.
macro_rules! fake {
    ($name:ident, $n:expr) => {
        #[unsafe(naked)]
        unsafe extern "C" fn $name() {
            core::arch::naked_asm!(
                "mov dword ptr [{seen}], ecx",
                "mov dword ptr [{seen} + 4], eax",
                "mov dword ptr [{seen} + 8], edx",
                "push esi",
                "push edi",
                "lea esi, [esp + 12]",
                "lea edi, [{seen} + 12]",
                "mov ecx, {n}",
                "rep movsd",
                "pop edi",
                "pop esi",
                "inc dword ptr [{cnt}]",
                "mov eax, dword ptr [{fdo} + 20]",
                "test eax, eax",
                "jz 1f",
                "mov eax, dword ptr [eax]",
                "mov dword ptr [{during}], eax",
                "1:",
                "mov eax, dword ptr [{fdo}]",
                "test eax, eax",
                "jz 2f",
                "mov edx, dword ptr [{fdo} + 4]",
                "mov dword ptr [eax], edx",
                "2:",
                "mov eax, dword ptr [{fdo} + 8]",
                "test eax, eax",
                "jz 3f",
                "mov edx, dword ptr [{fdo} + 12]",
                "mov dword ptr [eax], edx",
                "3:",
                "cmp dword ptr [{fdo} + 16], 0",
                "je 4f",
                "fld1",
                "4:",
                "movdqu xmm0, xmmword ptr [{xmm}]",
                "movdqu xmm1, xmmword ptr [{xmm} + 16]",
                "movdqu xmm2, xmmword ptr [{xmm} + 32]",
                "movdqu xmm3, xmmword ptr [{xmm} + 48]",
                "movdqu xmm4, xmmword ptr [{xmm} + 64]",
                "movdqu xmm5, xmmword ptr [{xmm} + 80]",
                "movdqu xmm6, xmmword ptr [{xmm} + 96]",
                "movdqu xmm7, xmmword ptr [{xmm} + 112]",
                "mov eax, {eax_m}",
                "mov ecx, {ecx_m}",
                "mov edx, {edx_m}",
                "or edx, edx",
                "stc",
                "pushfd",
                "pop dword ptr [{flags}]",
                "ret {pop}",
                seen = sym F_SEEN,
                cnt = sym F_N,
                fdo = sym F_DO,
                during = sym F_DURING,
                xmm = sym F_XMM,
                flags = sym F_FLAGS,
                n = const $n,
                pop = const 4 * $n,
                eax_m = const EAX_M,
                ecx_m = const ECX_M,
                edx_m = const EDX_M,
            )
        }
    };
}

fake!(fake3, 3);
fake!(fake4, 4);

fn r(i: usize) -> u32 {
    R[i].load(Ordering::SeqCst)
}

/// One call through `stub` with `args`.
fn call(stub: u32, this: u32, args: &[u32]) {
    IN[0].store(stub, Ordering::SeqCst);
    IN[1].store(this, Ordering::SeqCst);
    for (d, v) in IN[2..].iter().zip(args) {
        d.store(*v, Ordering::SeqCst);
    }
    P_N.store(args.len() as u32, Ordering::SeqCst);
    // SAFETY: the stub under test and the fake callee have the frame of
    // the redirected callee with `args.len()` arguments; the probe recovers
    // its own stack.
    unsafe { probe_call() };
}

/// Everything the fake left comes back; the arguments and `ecx` reached it
/// (and, for a swap stub, `eax` / `edx` as at the call); the stack is
/// balanced; the x87 depth is `x87` deeper.
fn check_regs(this: u32, args: &[u32], swap: bool, x87: u32, what: &str) {
    assert_eq!(F_SEEN[0].load(Ordering::SeqCst), this, "{what}: ecx passed");
    if swap {
        assert_eq!(
            (
                F_SEEN[1].load(Ordering::SeqCst),
                F_SEEN[2].load(Ordering::SeqCst)
            ),
            (EAX_IN, EDX_IN),
            "{what}: eax/edx passed"
        );
    }
    for (i, a) in args.iter().enumerate() {
        assert_eq!(F_SEEN[i + 3].load(Ordering::SeqCst), *a, "{what}: arg {i}");
    }
    assert_eq!(
        (r(0), r(1), r(2)),
        (EAX_M, ECX_M, EDX_M),
        "{what}: eax/ecx/edx"
    );
    assert_eq!(r(7), F_FLAGS.load(Ordering::SeqCst), "{what}: eflags");
    for (i, x) in F_XMM.iter().enumerate() {
        assert_eq!(
            r(16 + i),
            x.load(Ordering::SeqCst),
            "{what}: xmm{} dword {}",
            i / 4,
            i % 4
        );
    }
    assert_eq!(
        (r(3), r(4), r(5), r(6)),
        (EBX, ESI, EDI, EBP),
        "{what}: callee-saved"
    );
    assert_eq!(r(8), r(9), "{what}: esp balanced");
    let top = |sw: u32| (sw >> 11) & 7;
    assert_eq!(
        top(r(11)),
        top(r(10)).wrapping_sub(x87) & 7,
        "{what}: x87 depth"
    );
}

/// What a lean stub keeps (§36.26): the callee got `ecx` and the
/// arguments; `ebx` / `esi` / `edi` / `ebp` and `esp` as before the call;
/// the x87 depth is the callee's (`x87` deeper). `eax`, `ecx`, `edx`,
/// EFLAGS and `xmm0..7` are dead at the sites and not checked.
fn check_lean(this: u32, args: &[u32], x87: u32, what: &str) {
    assert_eq!(F_SEEN[0].load(Ordering::SeqCst), this, "{what}: ecx passed");
    for (i, a) in args.iter().enumerate() {
        assert_eq!(F_SEEN[i + 3].load(Ordering::SeqCst), *a, "{what}: arg {i}");
    }
    assert_eq!(
        (r(3), r(4), r(5), r(6)),
        (EBX, ESI, EDI, EBP),
        "{what}: callee-saved"
    );
    assert_eq!(r(8), r(9), "{what}: esp balanced");
    let top = |sw: u32| (sw >> 11) & 7;
    assert_eq!(
        top(r(11)),
        top(r(10)).wrapping_sub(x87) & 7,
        "{what}: x87 depth"
    );
}

fn addr<T>(b: &T) -> u32 {
    core::ptr::from_ref(b) as usize as u32
}

const COUNT: u32 = 5;
const IDX: u32 = 3;
const H: f32 = 0.05;
const V: f32 = 20.0;
const ACCEL: f32 = 2.0;
const VMAX: f32 = 30.0;
const INV_DECEL: f32 = 0.2;
const G: f32 = 3.0;
const L: f32 = 4.5;

/// The listing's order, with the step `hh`.
fn listing(hh: f32) -> f32 {
    let s = ACCEL * hh + V;
    let step = hh * if s > VMAX { VMAX } else { s };
    ((((INV_DECEL * V) * V) * 0.5) + step) + G + L
}

/// The fake game objects (boxed, so their addresses are stable).
struct World {
    veh: Box<[u32; 0xC0]>,
    entry: Box<[u32; 8]>,
    buckets: Box<[u32; COUNT as usize + 1]>,
    node: Box<[u32; 0x1E0 / 4]>,
    trips: Box<[u32; 8]>,
    recs: Box<[u32; ((IDX + 1) * 0x5c / 4) as usize]>,
    outs: Box<[u32; 2]>,
}

impl World {
    fn new() -> Self {
        let f = FACTS;
        let mut w = Self {
            veh: Box::new([0; 0xC0]),
            entry: Box::new([0; 8]),
            buckets: Box::new([0; COUNT as usize + 1]),
            node: Box::new([0; 0x1E0 / 4]),
            trips: Box::new([0; 8]),
            recs: Box::new([0; ((IDX + 1) * 0x5c / 4) as usize]),
            outs: Box::new([0; 2]),
        };
        let w4 = |o: u32| (o / 4) as usize;
        let fl = |x: f32| x.to_bits();
        let buckets = addr(&*w.buckets);
        w.veh[w4(f.veh_map + f.map_buckets)] = buckets;
        w.veh[w4(f.veh_map + f.map_count)] = COUNT;
        w.veh[w4(f.veh_map + 0xc)] = 1;
        w.veh[w4(f.veh_h)] = fl(H);
        w.veh[w4(f.veh_g)] = fl(G);
        w.veh[w4(f.veh_trips)] = addr(&*w.trips);
        w.trips[w4(f.trips_base)] = addr(&*w.recs);
        w.recs[w4(IDX * f.rec_stride + f.rec_vmax)] = fl(VMAX);
        w.buckets[COUNT as usize] = 0xFFFF_FFFF;
        w.buckets[(IDX % COUNT) as usize] = addr(&*w.node);
        w.node[w4(f.node_key)] = IDX;
        let a = |o: u32| w4(f.node_agent + o);
        w.node[a(f.speed)] = fl(V);
        w.node[a(f.accel)] = fl(ACCEL);
        w.node[a(f.inv_decel)] = fl(INV_DECEL);
        w.node[a(f.length)] = fl(L);
        w.entry[w4(f.entry_idx)] = IDX;
        w
    }

    fn veh(&self) -> u32 {
        addr(&*self.veh)
    }

    fn agent(&self) -> u32 {
        addr(&*self.node) + FACTS.node_agent
    }

    fn horizon_at(&self) -> u32 {
        self.agent() + FACTS.horizon
    }

    fn idx_at(&self) -> u32 {
        addr(&*self.entry) + FACTS.entry_idx
    }

    /// The horizon word as the fake / the stub left it (volatile: written
    /// through raw pointers).
    fn horizon(&self) -> u32 {
        // SAFETY: a word of the boxed node.
        unsafe { (self.horizon_at() as usize as *const u32).read_volatile() }
    }

    fn set_horizon(&mut self, bits: u32) {
        self.node[((FACTS.node_agent + FACTS.horizon) / 4) as usize] = bits;
    }

    fn set_flags(&mut self, f: u32) {
        self.node[((FACTS.node_agent + FACTS.flags) / 4) as usize] = f;
    }

    fn set_idx(&mut self, v: u32) {
        self.entry[(FACTS.entry_idx / 4) as usize] = v;
    }

    fn set_h(&mut self, h: f32) {
        self.veh[(FACTS.veh_h / 4) as usize] = h.to_bits();
    }

    /// `[A+0x160]` (the sampler's `below` diagnostic).
    fn set_target(&mut self, v: f32) {
        self.node[((FACTS.node_agent + super::super::SAMPLE_TARGET) / 4) as usize] = v.to_bits();
    }

    /// `0x72e2c0` / `0x72fbc0`: `(entry, idx, dir)`.
    fn args3(&self) -> [u32; 3] {
        [addr(&*self.entry), 0x0A0A_0007, 1]
    }

    /// `0x71f530`: `(entry, A, outDist, outSpeed)`.
    fn args4(&self) -> [u32; 4] {
        let o = addr(&*self.outs);
        [addr(&*self.entry), self.agent(), o, o + 4]
    }
}

static TEST_KILL: AtomicU32 = AtomicU32::new(0);

/// Every counter cell of `c` except `nonzero` is 0 (cells taken).
fn only(c: &HorizonCells, nonzero: &[(HorizonCell, u32)], what: &str) {
    let all = c.take();
    for (i, v) in all.iter().enumerate() {
        if i >= HorizonCell::ReducedMmLo as usize {
            continue;
        }
        let want = nonzero
            .iter()
            .find(|(c, _)| *c as usize == i)
            .map_or(0, |(_, n)| *n);
        assert_eq!(*v, want, "{what}: cell {i}");
    }
}

fn reset_all() {
    for r in Reader::ALL {
        cells(r).reset();
    }
    GROUP_CELLS_LIVE.reset();
    TRIP_WINDOW.invalidate();
    // §36.28: the swap blocks assert deltas from zero.
    super::super::swap::CELLS_SWAP.reset();
}

/// Every group cell except `nonzero` (`(group, cell, value)`) is 0 and
/// `invalid` is as given (cells taken).
fn only_groups(nonzero: &[(usize, GroupCell, u32)], invalid: u32, what: &str) {
    let f = GROUP_CELLS_LIVE.take();
    assert_eq!(f.invalid, invalid, "{what}: invalid");
    for (g, row) in f.cells.iter().enumerate() {
        for (i, v) in row.iter().enumerate() {
            let want = nonzero
                .iter()
                .find(|(h, c, _)| *h == g && *c as usize == i)
                .map_or(0, |(_, _, n)| *n);
            assert_eq!(*v, want, "{what}: group {g} cell {i}");
        }
    }
}

fn write_code(at: u32, b: &[u8]) {
    // SAFETY: `at..at + len` lies in the test's own RWX page.
    unsafe {
        core::ptr::copy_nonoverlapping(b.as_ptr(), at as usize as *mut u8, b.len());
        FlushInstructionCache(GetCurrentProcess(), at as usize as *const _, b.len());
    }
}

/// Clears the fake's actions; `during` = the address it reads at entry.
fn fake_do(during: u32) {
    for (i, c) in F_DO.iter().enumerate() {
        c.store(if i == 5 { during } else { 0 }, Ordering::SeqCst);
    }
    F_DURING.store(0, Ordering::SeqCst);
}

/// The whole round trip.
#[allow(clippy::too_many_lines)]
pub(crate) fn round_trip() {
    use HorizonCell as C;
    for (i, x) in F_XMM.iter().enumerate() {
        x.store(0x5B00_0000 | (i as u32 * 0x0101), Ordering::SeqCst);
    }
    // SAFETY: a fresh private RWX page for the real find.
    let page = unsafe {
        VirtualAlloc(
            core::ptr::null(),
            4096,
            MEM_COMMIT | MEM_RESERVE,
            PAGE_EXECUTE_READWRITE,
        )
    } as usize as u32;
    assert_ne!(page, 0);
    write_code(page, &FAST_FIND_BYTES);
    let mut w = World::new();
    let veh = w.veh();
    let a3 = w.args3();
    let a4 = w.args4();
    let h_at = w.horizon_at();
    let idx_at = w.idx_at();
    let [boxes, links, curve, stop, stop_box] = stubs(StubSet::Full);
    let tid = crate::fast_step::live::current_tid();
    const CAR: u32 = 0x54AB_DF8C;
    let f3 = fake3 as *const () as usize as u32;
    let f4 = fake4 as *const () as usize as u32;
    ORIG.store(f3, Ordering::SeqCst);
    ORIG_STOP.store(f3, Ordering::SeqCst);
    ORIG_CURVE.store(f4, Ordering::SeqCst);
    FIND.store(page, Ordering::SeqCst);
    bind_kill(&TEST_KILL);
    TEST_KILL.store(0, Ordering::SeqCst);
    IDENT.bind(CAR);
    let sc = scope();
    // Groups and the sampler off: today's behaviour.
    STATE.set_mode(Mode::default());
    // Factor 0.25: h_r = 0.0125; the stop-line floor 0.5·h = 0.025 wins.
    let quarter = Settings {
        rule: RefStep::Factor(0.25),
        stop_min: 0.5,
        min_v: 0.0,
    };
    let arm = |s: &Settings| {
        sc.arm(s);
        sc.observe(veh, CAR, tid);
    };
    arm(&quarter);
    let h_game = listing(H).to_bits();
    let want_r = listing(0.0125).to_bits();
    let want_stop = listing(0.025).to_bits();
    assert_eq!(0.25f32 * H, 0.0125);
    assert!(want_r != h_game && want_stop != h_game && want_r != want_stop);
    let n = || F_N.load(Ordering::SeqCst);
    let ca = cells(Reader::All);
    let cc = cells(Reader::Curve);
    let cs = cells(Reader::Stopline);
    let cb = cells(Reader::StoplineBox);

    // ---- Stage 1 (`all`): the fake writes the game's H.
    let game = |bits: u32| {
        fake_do(0);
        F_DO[0].store(h_at, Ordering::SeqCst);
        F_DO[1].store(bits, Ordering::SeqCst);
    };

    // A1. Inactive (outside the cartraffic frame): the game's horizon.
    game(h_game);
    reset_all();
    let n0 = n();
    call(boxes, veh, &a3);
    assert_eq!(n(), n0 + 1, "original called once");
    check_regs(veh, &a3, false, 0, "A1 inactive");
    assert_eq!(w.horizon(), h_game);
    only(ca, &[(C::Inactive, 1)], "A1");

    assert!(sc.begin(veh, tid, false));

    // A2. Boxes: rewritten with h_r = 0.0125 (no floor for `all`).
    game(h_game);
    reset_all();
    let n0 = n();
    call(boxes, veh, &a3);
    assert_eq!(n(), n0 + 1);
    check_regs(veh, &a3, false, 0, "A2 boxes");
    assert_eq!(w.horizon(), want_r, "A2: H' bit for bit");
    assert_eq!(
        ca.get(C::MaxReduction),
        (f32::from_bits(h_game) - f32::from_bits(want_r)).to_bits()
    );
    only(
        ca,
        &[(C::Calls0, 1), (C::Rewritten, 1), (C::Refresh, 1)],
        "A2",
    );

    // A3. Links.
    game(h_game);
    reset_all();
    let n0 = n();
    call(links, veh, &a3);
    assert_eq!(n(), n0 + 1);
    check_regs(veh, &a3, false, 0, "A3 links");
    assert_eq!(w.horizon(), want_r);
    only(
        ca,
        &[(C::Calls1, 1), (C::Rewritten, 1), (C::Refresh, 1)],
        "A3",
    );

    // A4. The original drops the car (transIdx = -1): untouched.
    game(h_game);
    F_DO[2].store(idx_at, Ordering::SeqCst);
    F_DO[3].store(u32::MAX, Ordering::SeqCst);
    reset_all();
    call(boxes, veh, &a3);
    check_regs(veh, &a3, false, 0, "A4 removed");
    assert_eq!(w.horizon(), h_game);
    only(ca, &[(C::Calls0, 1), (C::Removed, 1)], "A4");
    w.set_idx(IDX);

    // A5. H one ulp off the recompute: untouched (exact self-test).
    game(h_game + 1);
    reset_all();
    call(links, veh, &a3);
    check_regs(veh, &a3, false, 0, "A5 formula");
    assert_eq!(w.horizon(), h_game + 1);
    // The trip record is read before the self-test: one refresh.
    only(
        ca,
        &[(C::Calls1, 1), (C::Formula, 1), (C::Refresh, 1)],
        "A5",
    );

    // A6. x87 depth changed: untouched, counted, the value left.
    game(h_game);
    F_DO[4].store(1, Ordering::SeqCst);
    P_POP.store(1, Ordering::SeqCst);
    reset_all();
    call(boxes, veh, &a3);
    check_regs(veh, &a3, false, 1, "A6 x87");
    assert_eq!(w.horizon(), h_game);
    only(ca, &[(C::Calls0, 1), (C::X87, 1)], "A6");
    P_POP.store(0, Ordering::SeqCst);

    // A7. Factor 1: the rewrite is the game's own bits (live self-test).
    arm(&Settings {
        rule: RefStep::Factor(1.0),
        ..quarter
    });
    assert!(sc.begin(veh, tid, false));
    game(h_game);
    reset_all();
    call(boxes, veh, &a3);
    check_regs(veh, &a3, false, 0, "A7 factor 1");
    assert_eq!(w.horizon(), h_game, "A7: bit-identical");
    only(
        ca,
        &[(C::Calls0, 1), (C::Rewritten, 1), (C::Refresh, 1)],
        "A7",
    );
    arm(&quarter);
    assert!(sc.begin(veh, tid, false));

    // ---- Readers: the fake reads the horizon during the call and does not
    // write it; the test sets the game's H itself.
    let reader = |bits: u32, w: &mut World| {
        w.set_horizon(bits);
        fake_do(h_at);
    };

    // C1. Curve: swapped to H'(0.0125) during, restored after.
    reader(h_game, &mut w);
    reset_all();
    let n0 = n();
    call(curve, veh, &a4);
    assert_eq!(n(), n0 + 1);
    check_regs(veh, &a4, true, 0, "C1 curve");
    assert_eq!(F_DURING.load(Ordering::SeqCst), want_r, "C1: H' during");
    assert_eq!(w.horizon(), h_game, "C1: restored");
    only(
        cc,
        &[(C::Calls0, 1), (C::Rewritten, 1), (C::Refresh, 1)],
        "C1",
    );
    only(ca, &[], "C1: all untouched");

    // C2. Curve, the car removed before the call: never written.
    reader(h_game, &mut w);
    w.set_idx(u32::MAX);
    reset_all();
    call(curve, veh, &a4);
    check_regs(veh, &a4, true, 0, "C2 removed");
    assert_eq!(F_DURING.load(Ordering::SeqCst), h_game);
    assert_eq!(w.horizon(), h_game);
    only(cc, &[(C::Calls0, 1), (C::Removed, 1)], "C2");
    w.set_idx(IDX);

    // C3. Curve, H not the recompute: never written.
    reader(h_game + 1, &mut w);
    reset_all();
    call(curve, veh, &a4);
    check_regs(veh, &a4, true, 0, "C3 formula");
    assert_eq!(F_DURING.load(Ordering::SeqCst), h_game + 1);
    assert_eq!(w.horizon(), h_game + 1);
    only(
        cc,
        &[(C::Calls0, 1), (C::Formula, 1), (C::Refresh, 1)],
        "C3",
    );

    // C4. Curve, a guard (h above 0.1): never written.
    reader(h_game, &mut w);
    w.set_h(0.2);
    reset_all();
    call(curve, veh, &a4);
    check_regs(veh, &a4, true, 0, "C4 guard");
    assert_eq!(F_DURING.load(Ordering::SeqCst), h_game);
    assert_eq!(w.horizon(), h_game);
    // The trip record is read before the guards: one refresh.
    only(cc, &[(C::Calls0, 1), (C::Guard, 1), (C::Refresh, 1)], "C4");
    w.set_h(H);

    // C5. Curve, the callee changes the x87 depth after a swap: restored
    // through fnsave / frstor, the value left for the caller.
    reader(h_game, &mut w);
    F_DO[4].store(1, Ordering::SeqCst);
    P_POP.store(1, Ordering::SeqCst);
    reset_all();
    call(curve, veh, &a4);
    check_regs(veh, &a4, true, 1, "C5 x87");
    assert_eq!(F_DURING.load(Ordering::SeqCst), want_r);
    assert_eq!(w.horizon(), h_game, "C5: restored");
    only(
        cc,
        &[
            (C::Calls0, 1),
            (C::Rewritten, 1),
            (C::X87, 1),
            (C::Refresh, 1),
        ],
        "C5",
    );
    P_POP.store(0, Ordering::SeqCst);

    // S1. Stop-line links: swapped to H'(0.025) (the floor), restored.
    reader(h_game, &mut w);
    reset_all();
    let n0 = n();
    call(stop, veh, &a3);
    assert_eq!(n(), n0 + 1);
    check_regs(veh, &a3, true, 0, "S1 stopline");
    assert_eq!(F_DURING.load(Ordering::SeqCst), want_stop, "S1: H' during");
    assert_eq!(w.horizon(), h_game, "S1: restored");
    only(
        cs,
        &[(C::Calls0, 1), (C::Rewritten, 1), (C::Refresh, 1)],
        "S1",
    );

    // S2. Stop-line boxes: the same, own counters.
    reader(h_game, &mut w);
    reset_all();
    call(stop_box, veh, &a3);
    check_regs(veh, &a3, true, 0, "S2 stopline_box");
    assert_eq!(F_DURING.load(Ordering::SeqCst), want_stop);
    assert_eq!(w.horizon(), h_game);
    only(
        cb,
        &[(C::Calls0, 1), (C::Rewritten, 1), (C::Refresh, 1)],
        "S2",
    );
    only(cs, &[], "S2: stopline untouched");

    // S3. Flag bit 4: the callee does not read the horizon; no swap.
    reader(h_game, &mut w);
    w.set_flags(0x10);
    reset_all();
    call(stop, veh, &a3);
    check_regs(veh, &a3, true, 0, "S3 bit 4");
    assert_eq!(F_DURING.load(Ordering::SeqCst), h_game);
    assert_eq!(w.horizon(), h_game);
    only(cs, &[(C::Calls0, 1), (C::Bit4, 1)], "S3");
    w.set_flags(0);

    // S4. Removed before the call: never written.
    reader(h_game, &mut w);
    w.set_idx(u32::MAX);
    reset_all();
    call(stop, veh, &a3);
    check_regs(veh, &a3, true, 0, "S4 removed");
    assert_eq!(w.horizon(), h_game);
    only(cs, &[(C::Calls0, 1), (C::Removed, 1)], "S4");

    // S5. Not found (a key of the same bucket, not in the map).
    reader(h_game, &mut w);
    w.set_idx(IDX + COUNT);
    reset_all();
    call(stop, veh, &a3);
    check_regs(veh, &a3, true, 0, "S5 not found");
    assert_eq!(w.horizon(), h_game);
    only(cs, &[(C::Calls0, 1), (C::NotFound, 1)], "S5");
    w.set_idx(IDX);

    // S6. H not the recompute: never written.
    reader(h_game + 1, &mut w);
    reset_all();
    call(stop, veh, &a3);
    check_regs(veh, &a3, true, 0, "S6 formula");
    assert_eq!(w.horizon(), h_game + 1);
    only(
        cs,
        &[(C::Calls0, 1), (C::Formula, 1), (C::Refresh, 1)],
        "S6",
    );

    // S7. The callee writes -1 into the entry (impossible per the
    // listing): the tripwire counts, the horizon is restored anyway.
    reader(h_game, &mut w);
    F_DO[2].store(idx_at, Ordering::SeqCst);
    F_DO[3].store(u32::MAX, Ordering::SeqCst);
    reset_all();
    call(stop, veh, &a3);
    check_regs(veh, &a3, true, 0, "S7 tripwire");
    assert_eq!(F_DURING.load(Ordering::SeqCst), want_stop);
    assert_eq!(w.horizon(), h_game, "S7: restored anyway");
    only(
        cs,
        &[
            (C::Calls0, 1),
            (C::Rewritten, 1),
            (C::Tripwire, 1),
            (C::Refresh, 1),
        ],
        "S7",
    );
    w.set_idx(IDX);

    // S8. Kill switch, another object, another thread: no swap, the
    // original still gets eax / edx as at the call.
    reader(h_game, &mut w);
    TEST_KILL.store(3, Ordering::SeqCst);
    reset_all();
    call(stop, veh, &a3);
    check_regs(veh, &a3, true, 0, "S8 kill switch");
    assert_eq!(F_DURING.load(Ordering::SeqCst), h_game);
    only(cs, &[(C::Inactive, 1)], "S8 kill");
    TEST_KILL.store(0, Ordering::SeqCst);
    reset_all();
    call(curve, veh + 0x1000, &a4);
    check_regs(veh + 0x1000, &a4, true, 0, "S8 other this");
    assert_eq!(F_DURING.load(Ordering::SeqCst), h_game);
    only(cc, &[(C::OtherThis, 1)], "S8 other");
    IDENT.main_tid.store(tid ^ 1, Ordering::SeqCst);
    reset_all();
    call(stop_box, veh, &a3);
    check_regs(veh, &a3, true, 0, "S8 other thread");
    assert_eq!(F_DURING.load(Ordering::SeqCst), h_game);
    only(cb, &[(C::Thread, 1)], "S8 thread");
    IDENT.main_tid.store(tid, Ordering::SeqCst);
    assert_eq!(w.horizon(), h_game);

    // S9. Factor 1 through a swap: the same bits during and after.
    arm(&Settings {
        rule: RefStep::Factor(1.0),
        stop_min: 0.0,
        min_v: 0.0,
    });
    assert!(sc.begin(veh, tid, false));
    reader(h_game, &mut w);
    reset_all();
    call(stop, veh, &a3);
    check_regs(veh, &a3, true, 0, "S9 factor 1");
    assert_eq!(F_DURING.load(Ordering::SeqCst), h_game, "S9: bit-identical");
    assert_eq!(w.horizon(), h_game);
    only(
        cs,
        &[(C::Calls0, 1), (C::Rewritten, 1), (C::Refresh, 1)],
        "S9",
    );

    // ---- §36.25: the group speed sampler, the group gate, the window.
    arm(&quarter);
    assert!(sc.begin(veh, tid, false));
    let gi = (IDX & 7) as usize; // 3
    // The sample of the fake car: v = 20, vmax = 30, flags 0, target 25.
    // v_mm = to_mm(20) = 20000; q16 = round(20/30 · 65536) = 43691 (20/30
    // = 0.6666667f, · 65536 = 43690.668, + 0.5 = 43691.168 → 43691);
    // free (flags & 0x1F5 == 0); below: 25 < 0.98 · 30 = 29.4.
    w.set_target(25.0);
    let sample3 = [
        (gi, GroupCell::N, 1),
        (gi, GroupCell::VMmLo, 20_000),
        (gi, GroupCell::QLo, 43_691),
        (gi, GroupCell::Free, 1),
        (gi, GroupCell::QFreeLo, 43_691),
        (gi, GroupCell::Below, 1),
    ];

    // G1. Readers `curve` + the sampler: the links stub is sample-only.
    // Walk (body_links): index 3; groups off; rewrite off → no decision;
    // sample on → find (node), trip (window empty: 1 refresh in all's
    // cells), the sample above. all's cells: the stub's Calls1 and the
    // refresh, nothing recorded (no decision). The horizon stays as the
    // fake wrote it.
    STATE.set_mode(Mode {
        groups: false,
        sample: true,
        links_sample_only: true,
    });
    game(h_game);
    reset_all();
    let n0 = n();
    call(links, veh, &a3);
    assert_eq!(n(), n0 + 1, "G1: original called once");
    check_regs(veh, &a3, false, 0, "G1 sample-only");
    assert_eq!(w.horizon(), h_game, "G1: never written");
    only(ca, &[(C::Calls1, 1), (C::Refresh, 1)], "G1");
    only_groups(&sample3, 0, "G1");

    // G1b. The original drops the car at the sample-only links site:
    // Invalid, nothing else (no find, no trip, no refresh).
    game(h_game);
    F_DO[2].store(idx_at, Ordering::SeqCst);
    F_DO[3].store(u32::MAX, Ordering::SeqCst);
    reset_all();
    call(links, veh, &a3);
    check_regs(veh, &a3, false, 0, "G1b removed");
    assert_eq!(w.horizon(), h_game);
    only(ca, &[(C::Calls1, 1)], "G1b");
    only_groups(&[], 1, "G1b");
    w.set_idx(IDX);

    // G2. `all` + the sampler: the sample, then the rewrite, ONE locate and
    // one trip read (1 refresh). all's cells: Calls1, Rewritten, Refresh.
    STATE.set_mode(Mode {
        groups: false,
        sample: true,
        links_sample_only: false,
    });
    game(h_game);
    reset_all();
    call(links, veh, &a3);
    check_regs(veh, &a3, false, 0, "G2 links");
    assert_eq!(w.horizon(), want_r, "G2: H' after the sample");
    only(
        ca,
        &[(C::Calls1, 1), (C::Rewritten, 1), (C::Refresh, 1)],
        "G2",
    );
    only_groups(&sample3, 0, "G2");
    // G2b. The boxes body never samples (same mode): rewritten, 1
    // refresh, no group cell.
    game(h_game);
    reset_all();
    call(boxes, veh, &a3);
    check_regs(veh, &a3, false, 0, "G2b boxes");
    assert_eq!(w.horizon(), want_r);
    only(
        ca,
        &[(C::Calls0, 1), (C::Rewritten, 1), (C::Refresh, 1)],
        "G2b",
    );
    only_groups(&[], 0, "G2b: boxes never sample");

    // G3. Groups on (sampler off). idx 8 = IDX + COUNT: even, bit 1 clear,
    // so outside the curve, stop-line and all groups, and not a key of the
    // map (S5: the find gives "not found"); the gate comes first, so no
    // find, no trip, no refresh, the horizon kept.
    STATE.set_mode(Mode {
        groups: true,
        sample: false,
        links_sample_only: false,
    });
    // G3a. curve, idx 8: kept, counted Group.
    reader(h_game, &mut w);
    w.set_idx(IDX + COUNT);
    reset_all();
    call(curve, veh, &a4);
    check_regs(veh, &a4, true, 0, "G3a curve even");
    assert_eq!(F_DURING.load(Ordering::SeqCst), h_game, "G3a: not swapped");
    assert_eq!(w.horizon(), h_game);
    only(cc, &[(C::Calls0, 1), (C::Group, 1)], "G3a");
    // G3b. stopline, idx 8: Group (without the gate: not found, S5).
    reader(h_game, &mut w);
    reset_all();
    call(stop, veh, &a3);
    check_regs(veh, &a3, true, 0, "G3b stopline even");
    assert_eq!(F_DURING.load(Ordering::SeqCst), h_game);
    only(cs, &[(C::Calls0, 1), (C::Group, 1)], "G3b");
    // G3c. boxes (all), idx 8: Group, the fake's H kept.
    game(h_game);
    reset_all();
    call(boxes, veh, &a3);
    check_regs(veh, &a3, false, 0, "G3c boxes even");
    assert_eq!(w.horizon(), h_game);
    only(ca, &[(C::Calls0, 1), (C::Group, 1)], "G3c");
    w.set_idx(IDX);
    // G3d. curve, idx 3 (bit 0 set): swapped and restored, 1 refresh.
    reader(h_game, &mut w);
    reset_all();
    call(curve, veh, &a4);
    check_regs(veh, &a4, true, 0, "G3d curve odd");
    assert_eq!(F_DURING.load(Ordering::SeqCst), want_r, "G3d: H' during");
    assert_eq!(w.horizon(), h_game, "G3d: restored");
    only(
        cc,
        &[(C::Calls0, 1), (C::Rewritten, 1), (C::Refresh, 1)],
        "G3d",
    );
    // G3e. stopline, idx 3 (bit 1 set): swapped with the floor, restored.
    reader(h_game, &mut w);
    reset_all();
    call(stop, veh, &a3);
    check_regs(veh, &a3, true, 0, "G3e stopline");
    assert_eq!(F_DURING.load(Ordering::SeqCst), want_stop);
    assert_eq!(w.horizon(), h_game);
    only(
        cs,
        &[(C::Calls0, 1), (C::Rewritten, 1), (C::Refresh, 1)],
        "G3e",
    );

    // G4. The window: three links calls (all, groups and sampler off) in
    // one block. Call 1: empty → 1 refresh → hit. Call 2: the same veh,
    // owner and base words → hit, no refresh. Then the trip object points
    // at a second record array: call 3 sees another base word → 1 refresh
    // → hit in the new array. Totals: Calls1 3, Rewritten 3, Refresh 2.
    STATE.set_mode(Mode::default());
    let mut recs2 = Box::new([0u32; ((IDX + 1) * 0x5c / 4) as usize]);
    recs2[((IDX * FACTS.rec_stride + FACTS.rec_vmax) / 4) as usize] = VMAX.to_bits();
    reset_all();
    for k in 0..3 {
        if k == 2 {
            w.trips[(FACTS.trips_base / 4) as usize] = addr(&*recs2);
        }
        game(h_game);
        call(links, veh, &a3);
        check_regs(veh, &a3, false, 0, "G4 window");
        assert_eq!(w.horizon(), want_r, "G4 call {k}");
    }
    assert_eq!(TRIP_WINDOW.peek().1, addr(&*recs2), "G4: the new base");
    only(
        ca,
        &[(C::Calls1, 3), (C::Rewritten, 3), (C::Refresh, 2)],
        "G4",
    );
    w.trips[(FACTS.trips_base / 4) as usize] = addr(&*w.recs);
    drop(recs2);
    // G4b. A trip object pointer that the fail-closed reader refuses (a
    // reserved, never committed page): the refresh fails once, the car
    // keeps the game's H (trip record), and a second call makes no second
    // refresh (the same owner word). Totals: Calls1 2, TripUnreadable 2,
    // Refresh 1.
    // SAFETY: reserves one page, never committed; released below.
    let hole = unsafe {
        VirtualAlloc(
            core::ptr::null(),
            4096,
            MEM_RESERVE,
            windows_sys::Win32::System::Memory::PAGE_NOACCESS,
        )
    } as usize as u32;
    assert_ne!(hole, 0);
    // A fresh tick: no region cached from an older test can cover `hole`.
    crate::memory::live::begin_hook_tick();
    let keep = w.veh[(FACTS.veh_trips / 4) as usize];
    w.veh[(FACTS.veh_trips / 4) as usize] = hole;
    reset_all();
    for _ in 0..2 {
        game(h_game);
        call(links, veh, &a3);
        check_regs(veh, &a3, false, 0, "G4b failed refresh");
        assert_eq!(w.horizon(), h_game, "G4b: kept");
    }
    only(
        ca,
        &[(C::Calls1, 2), (C::TripUnreadable, 2), (C::Refresh, 1)],
        "G4b",
    );
    w.veh[(FACTS.veh_trips / 4) as usize] = keep;
    // SAFETY: the reservation above; nothing refers to it any more.
    unsafe { VirtualFree(hole as usize as *mut _, 0, MEM_RELEASE) };
    assert_eq!(GROUPS, 8);

    // ---- §36.26: the swap cases through the LEAN stubs. State here: armed
    // with `quarter` (h_r = 0.0125, stop-line floor 0.025), inside the
    // frame (active), groups and sampler off (G4), the kill switch clear,
    // IDENT = (veh, tid), the car idx 3 with flags 0 and h = 0.05. Every
    // block: `reset_all` (cells 0, window empty), one call, the deltas.
    // Walk of a lean call: stub checks active → kill → ecx → thread (else
    // one `lock inc` and a tail jump, no body); the body: Calls0 +1, entry
    // → idx (Removed / BadIndex) → group gate → agent (curve: argument 2;
    // stop-line: the find; NotFound) → bit 4 (stop-line) → trip window
    // (empty: Refresh +1, then the hit) → guards → formula → slow → swap
    // (Rewritten +1). No X87, no Tripwire, ever.
    let [_, _, lcurve, lstop, lstop_box] = stubs(StubSet::Lean);
    assert!(lcurve != curve && lstop != stop && lstop_box != stop_box);

    // L1. Curve: H'(0.0125) during, the game's bits after. Calls0 1,
    // Rewritten 1, Refresh 1 (the window was empty).
    reader(h_game, &mut w);
    reset_all();
    let n0 = n();
    call(lcurve, veh, &a4);
    assert_eq!(n(), n0 + 1, "L1: original called once");
    check_lean(veh, &a4, 0, "L1 lean curve");
    assert_eq!(F_DURING.load(Ordering::SeqCst), want_r, "L1: H' during");
    assert_eq!(w.horizon(), h_game, "L1: restored");
    only(
        cc,
        &[(C::Calls0, 1), (C::Rewritten, 1), (C::Refresh, 1)],
        "L1",
    );
    only(ca, &[], "L1: all untouched");

    // L2. Curve, removed (idx 0xFFFFFFFF >= 16,384, bit 31 set): Calls0 1,
    // Removed 1; stops before the window (no Refresh).
    reader(h_game, &mut w);
    w.set_idx(u32::MAX);
    reset_all();
    call(lcurve, veh, &a4);
    check_lean(veh, &a4, 0, "L2 lean removed");
    assert_eq!(F_DURING.load(Ordering::SeqCst), h_game);
    assert_eq!(w.horizon(), h_game);
    only(cc, &[(C::Calls0, 1), (C::Removed, 1)], "L2");
    w.set_idx(IDX);

    // L3. Curve, H one ulp off: the window is read before the self-test
    // (Refresh 1), then Formula 1; never written.
    reader(h_game + 1, &mut w);
    reset_all();
    call(lcurve, veh, &a4);
    check_lean(veh, &a4, 0, "L3 lean formula");
    assert_eq!(F_DURING.load(Ordering::SeqCst), h_game + 1);
    assert_eq!(w.horizon(), h_game + 1);
    only(
        cc,
        &[(C::Calls0, 1), (C::Formula, 1), (C::Refresh, 1)],
        "L3",
    );

    // L4. Curve, h = 0.2 > 0.1: Refresh 1 (window before the guards),
    // Guard 1; never written.
    reader(h_game, &mut w);
    w.set_h(0.2);
    reset_all();
    call(lcurve, veh, &a4);
    check_lean(veh, &a4, 0, "L4 lean guard");
    assert_eq!(F_DURING.load(Ordering::SeqCst), h_game);
    assert_eq!(w.horizon(), h_game);
    only(cc, &[(C::Calls0, 1), (C::Guard, 1), (C::Refresh, 1)], "L4");
    w.set_h(H);

    // L5. Curve, the callee leaves one x87 value: the lean stub runs no
    // Rust after the call (the restore is three instructions), so the swap
    // is restored and the value is the caller's (depth +1); no X87 cell:
    // Calls0 1, Rewritten 1, Refresh 1.
    reader(h_game, &mut w);
    F_DO[4].store(1, Ordering::SeqCst);
    P_POP.store(1, Ordering::SeqCst);
    reset_all();
    call(lcurve, veh, &a4);
    check_lean(veh, &a4, 1, "L5 lean x87");
    assert_eq!(F_DURING.load(Ordering::SeqCst), want_r);
    assert_eq!(w.horizon(), h_game, "L5: restored");
    only(
        cc,
        &[(C::Calls0, 1), (C::Rewritten, 1), (C::Refresh, 1)],
        "L5",
    );
    P_POP.store(0, Ordering::SeqCst);

    // L6. Stop-line links: the find (idx 3 found), flags 0, the window
    // (Refresh 1), h_r = max(0.0125, 0.5 * 0.05) = 0.025: H'(0.025)
    // during, restored. Calls0 1, Rewritten 1, Refresh 1.
    reader(h_game, &mut w);
    reset_all();
    let n0 = n();
    call(lstop, veh, &a3);
    assert_eq!(n(), n0 + 1);
    check_lean(veh, &a3, 0, "L6 lean stopline");
    assert_eq!(F_DURING.load(Ordering::SeqCst), want_stop, "L6: H' during");
    assert_eq!(w.horizon(), h_game, "L6: restored");
    only(
        cs,
        &[(C::Calls0, 1), (C::Rewritten, 1), (C::Refresh, 1)],
        "L6",
    );

    // L7. Stop-line boxes: the same in its own cells; stopline's stay 0.
    reader(h_game, &mut w);
    reset_all();
    call(lstop_box, veh, &a3);
    check_lean(veh, &a3, 0, "L7 lean stopline_box");
    assert_eq!(F_DURING.load(Ordering::SeqCst), want_stop);
    assert_eq!(w.horizon(), h_game);
    only(
        cb,
        &[(C::Calls0, 1), (C::Rewritten, 1), (C::Refresh, 1)],
        "L7",
    );
    only(cs, &[], "L7: stopline untouched");

    // L8. Flag bit 4: found, then Bit4 before the window: Calls0 1, Bit4 1.
    reader(h_game, &mut w);
    w.set_flags(0x10);
    reset_all();
    call(lstop, veh, &a3);
    check_lean(veh, &a3, 0, "L8 lean bit 4");
    assert_eq!(F_DURING.load(Ordering::SeqCst), h_game);
    assert_eq!(w.horizon(), h_game);
    only(cs, &[(C::Calls0, 1), (C::Bit4, 1)], "L8");
    w.set_flags(0);

    // L9. Stop-line, removed: Calls0 1, Removed 1 (no find, no window).
    reader(h_game, &mut w);
    w.set_idx(u32::MAX);
    reset_all();
    call(lstop, veh, &a3);
    check_lean(veh, &a3, 0, "L9 lean removed");
    assert_eq!(w.horizon(), h_game);
    only(cs, &[(C::Calls0, 1), (C::Removed, 1)], "L9");

    // L10. Stop-line, idx 8 (same bucket 8 % 5 = 3, not in the map): the
    // find returns the sentinel / a node of key 3: NotFound 1, no window.
    reader(h_game, &mut w);
    w.set_idx(IDX + COUNT);
    reset_all();
    call(lstop, veh, &a3);
    check_lean(veh, &a3, 0, "L10 lean not found");
    assert_eq!(w.horizon(), h_game);
    only(cs, &[(C::Calls0, 1), (C::NotFound, 1)], "L10");
    w.set_idx(IDX);

    // L11. Stop-line, H one ulp off: Refresh 1, Formula 1.
    reader(h_game + 1, &mut w);
    reset_all();
    call(lstop, veh, &a3);
    check_lean(veh, &a3, 0, "L11 lean formula");
    assert_eq!(w.horizon(), h_game + 1);
    only(
        cs,
        &[(C::Calls0, 1), (C::Formula, 1), (C::Refresh, 1)],
        "L11",
    );

    // L12. The callee writes -1 into the entry (impossible per the
    // listing): the lean stub has no tripwire, restores anyway: Calls0 1,
    // Rewritten 1, Refresh 1, Tripwire 0.
    reader(h_game, &mut w);
    F_DO[2].store(idx_at, Ordering::SeqCst);
    F_DO[3].store(u32::MAX, Ordering::SeqCst);
    reset_all();
    call(lstop, veh, &a3);
    check_lean(veh, &a3, 0, "L12 no tripwire");
    assert_eq!(F_DURING.load(Ordering::SeqCst), want_stop);
    assert_eq!(w.horizon(), h_game, "L12: restored anyway");
    only(
        cs,
        &[(C::Calls0, 1), (C::Rewritten, 1), (C::Refresh, 1)],
        "L12",
    );
    w.set_idx(IDX);

    // L13. Pass-throughs (a tail jump, no body, no Calls0): the kill switch
    // (Inactive 1), another `this` (OtherThis 1), another thread (Thread
    // 1). The original still runs once with ecx and the arguments.
    reader(h_game, &mut w);
    TEST_KILL.store(3, Ordering::SeqCst);
    reset_all();
    let n0 = n();
    call(lstop, veh, &a3);
    assert_eq!(n(), n0 + 1);
    check_lean(veh, &a3, 0, "L13 kill switch");
    assert_eq!(F_DURING.load(Ordering::SeqCst), h_game);
    only(cs, &[(C::Inactive, 1)], "L13 kill");
    TEST_KILL.store(0, Ordering::SeqCst);
    reset_all();
    call(lcurve, veh + 0x1000, &a4);
    check_lean(veh + 0x1000, &a4, 0, "L13 other this");
    assert_eq!(F_DURING.load(Ordering::SeqCst), h_game);
    only(cc, &[(C::OtherThis, 1)], "L13 other");
    IDENT.main_tid.store(tid ^ 1, Ordering::SeqCst);
    reset_all();
    call(lstop_box, veh, &a3);
    check_lean(veh, &a3, 0, "L13 other thread");
    assert_eq!(F_DURING.load(Ordering::SeqCst), h_game);
    only(cb, &[(C::Thread, 1)], "L13 thread");
    IDENT.main_tid.store(tid, Ordering::SeqCst);
    assert_eq!(w.horizon(), h_game);

    // L14. Factor 1, floor 0: h_r = h for both readers, so H' is the
    // game's own bits during and after. Each: Calls0 1, Rewritten 1,
    // Refresh 1 (`arm` resets the cells; `reset_all` empties the window).
    arm(&Settings {
        rule: RefStep::Factor(1.0),
        stop_min: 0.0,
        min_v: 0.0,
    });
    assert!(sc.begin(veh, tid, false));
    for (stub, args, cells, what) in [
        (lstop, &a3[..], cs, "L14 stopline"),
        (lcurve, &a4[..], cc, "L14 curve"),
    ] {
        reader(h_game, &mut w);
        reset_all();
        call(stub, veh, args);
        check_lean(veh, args, 0, what);
        assert_eq!(
            F_DURING.load(Ordering::SeqCst),
            h_game,
            "{what}: bit-identical"
        );
        assert_eq!(w.horizon(), h_game);
        only(
            cells,
            &[(C::Calls0, 1), (C::Rewritten, 1), (C::Refresh, 1)],
            what,
        );
    }
    arm(&quarter);
    assert!(sc.begin(veh, tid, false));

    // L15. Groups on. idx 8: curve (8 & 1 = 0) and stop-line (8 & 2 = 0)
    // keep the horizon: Calls0 1, Group 1, no find, no window. idx 3: both
    // apply: swapped (want_r / want_stop) and restored, Refresh 1 each.
    STATE.set_mode(Mode {
        groups: true,
        sample: false,
        links_sample_only: false,
    });
    w.set_idx(IDX + COUNT);
    for (stub, args, cells, what) in [
        (lcurve, &a4[..], cc, "L15a curve idx 8"),
        (lstop, &a3[..], cs, "L15b stopline idx 8"),
    ] {
        reader(h_game, &mut w);
        reset_all();
        call(stub, veh, args);
        check_lean(veh, args, 0, what);
        assert_eq!(
            F_DURING.load(Ordering::SeqCst),
            h_game,
            "{what}: not swapped"
        );
        assert_eq!(w.horizon(), h_game);
        only(cells, &[(C::Calls0, 1), (C::Group, 1)], what);
    }
    w.set_idx(IDX);
    for (stub, args, cells, want, what) in [
        (lcurve, &a4[..], cc, want_r, "L15c curve idx 3"),
        (lstop, &a3[..], cs, want_stop, "L15d stopline idx 3"),
    ] {
        reader(h_game, &mut w);
        reset_all();
        call(stub, veh, args);
        check_lean(veh, args, 0, what);
        assert_eq!(F_DURING.load(Ordering::SeqCst), want, "{what}: H' during");
        assert_eq!(w.horizon(), h_game, "{what}: restored");
        only(
            cells,
            &[(C::Calls0, 1), (C::Rewritten, 1), (C::Refresh, 1)],
            what,
        );
    }
    STATE.set_mode(Mode::default());

    // ---- §36.27: OFF blocks of the alternation. State: armed with
    // `quarter`, inside the frame (active), groups and sampler off, the
    // kill switch clear, IDENT = (veh, tid), idx 3, flags 0, h = 0.05.
    // `ALT` is bound (block 30, phase 1) and fed minute 0: (0 / 30) & 1 =
    // 0 != 1 → OFF. Every body decides `alt off` FIRST: no index, no gate,
    // no find, no trip window (so no Refresh), the horizon never written.
    use crate::alt_block::{ALT, ClockRead};
    use crate::horizon::links::LINK_TABLE;
    let clock = crate::car_step::GameClock {
        vehicle_vtable: 0,
        handler_offset: 0x30,
        car_handler: CAR,
        vehicle_sim_offset: 0x44,
        sim_vtable: 0,
        minutes_offset: 0x17a0,
    };
    ALT.bind(30, 1, &clock);
    ALT.begin_frame(ClockRead::Minute(0));
    assert!(ALT.is_off());

    // T1. Lean curve, OFF: the original once, the fake sees the game's
    // bits DURING the call, the game's bits after. Walk: stub active →
    // kill clear → ecx = veh → main thread → `pre_lean_curve` →
    // `curve_block(off)` → `alt_off`: Calls0 +1, AltOff +1, target 0 → no
    // restore. Cells: Calls0 1, AltOff 1, nothing else.
    reader(h_game, &mut w);
    reset_all();
    let n0 = n();
    call(lcurve, veh, &a4);
    assert_eq!(n(), n0 + 1, "T1: original called once");
    check_lean(veh, &a4, 0, "T1 lean curve OFF");
    assert_eq!(
        F_DURING.load(Ordering::SeqCst),
        h_game,
        "T1: game bits during"
    );
    assert_eq!(w.horizon(), h_game, "T1: game bits after");
    only(cc, &[(C::Calls0, 1), (C::AltOff, 1)], "T1");
    only(ca, &[], "T1: all untouched");

    // T2. Full curve stub, OFF. Walk: the stub's own `inc calls` (Calls0
    // +1), x87 unchanged, `pre_curve` → `pre` → `evaluate_block(off)` =
    // skip AltOff → no locals written (target 0) → `record`: AltOff +1;
    // the original once; no `post_curve`. Cells: Calls0 1, AltOff 1.
    reader(h_game, &mut w);
    reset_all();
    let n0 = n();
    call(curve, veh, &a4);
    assert_eq!(n(), n0 + 1, "T2: original called once");
    check_regs(veh, &a4, true, 0, "T2 full curve OFF");
    assert_eq!(
        F_DURING.load(Ordering::SeqCst),
        h_game,
        "T2: game bits during"
    );
    assert_eq!(w.horizon(), h_game);
    only(cc, &[(C::Calls0, 1), (C::AltOff, 1)], "T2");

    // T3. Lean stop-line link stub, OFF: as T1 through
    // `stopline_block(off)` (no find): Calls0 1, AltOff 1 in `stopline`'s
    // cells. T3b: the full stop-line link stub: the stub's Calls0, then
    // `pre` → AltOff; no `post_stop` (target 0), so no Tripwire.
    for (stub, lean_set, what) in [
        (lstop, true, "T3 lean stopline OFF"),
        (stop, false, "T3b full stopline OFF"),
    ] {
        reader(h_game, &mut w);
        reset_all();
        let n0 = n();
        call(stub, veh, &a3);
        assert_eq!(n(), n0 + 1, "{what}: original called once");
        if lean_set {
            check_lean(veh, &a3, 0, what);
        } else {
            check_regs(veh, &a3, true, 0, what);
        }
        assert_eq!(
            F_DURING.load(Ordering::SeqCst),
            h_game,
            "{what}: game bits during"
        );
        assert_eq!(w.horizon(), h_game);
        only(cs, &[(C::Calls0, 1), (C::AltOff, 1)], what);
    }

    // T4. Stage 1 (`all`), OFF: the boxes body keeps the horizon the fake
    // wrote. Walk: stub Calls0 +1, x87 unchanged, `body_boxes` →
    // `evaluate_block(off)` = AltOff (nothing read, no Refresh) → record.
    game(h_game);
    reset_all();
    call(boxes, veh, &a3);
    check_regs(veh, &a3, false, 0, "T4 boxes OFF");
    assert_eq!(w.horizon(), h_game, "T4: never written");
    only(ca, &[(C::Calls0, 1), (C::AltOff, 1)], "T4");

    // T5. The sampler in an OFF block, at link 123, direction 1, with
    // `all` installed at the links site (mode with all). Walk:
    // `body_links` → `evaluate_links_block(off)` → `evaluate_links` as a
    // sample-only site: index 3, find (the node), trip window (empty: 1
    // Refresh in all's cells), the sample of G1 (v 20, vmax 30, flags 0,
    // target 25: v_mm 20000, q16 43691, free, below) into group 3; then
    // the `all` decision AltOff (AltOff +1), the horizon not written. The
    // table: row (123, 1, OFF): n 1, v_mm 20000, q 43691, n_free 1,
    // q_free 43691. Then `frame_end(true)` folds the group cells into the
    // OFF totals (`GROUP_STATS_OFF`: 1 frame, g3 n 1 v_mm 20000; the ON
    // totals untouched).
    STATE.set_mode(Mode {
        groups: false,
        sample: true,
        links_sample_only: false,
    });
    w.set_target(25.0);
    let al = [a3[0], 123, 1];
    game(h_game);
    reset_all();
    LINK_TABLE.reset();
    GROUP_STATS.reset();
    crate::horizon::GROUP_STATS_OFF.reset();
    let n0 = n();
    call(links, veh, &al);
    assert_eq!(n(), n0 + 1, "T5: original called once");
    check_regs(veh, &al, false, 0, "T5 links OFF");
    assert_eq!(w.horizon(), h_game, "T5: never written");
    only(ca, &[(C::Calls1, 1), (C::Refresh, 1), (C::AltOff, 1)], "T5");
    let t = LINK_TABLE.totals(123, 1, false);
    assert_eq!(
        (t.n, t.v_mm, t.q, t.n_free, t.q_free),
        (1, 20_000, 43_691, 1, 43_691),
        "T5: row (123, 1, OFF)"
    );
    assert_eq!(LINK_TABLE.totals(123, 1, true).n, 0, "T5: ON row empty");
    assert_eq!(LINK_TABLE.out_of_range(), 0);
    super::frame_end(true);
    let g_off = crate::horizon::GROUP_STATS_OFF.snapshot();
    let g_on = GROUP_STATS.snapshot();
    assert_eq!(g_off.frames, 1, "T5: one OFF frame folded");
    assert_eq!(g_off.n(gi, crate::horizon::GroupTotal::N), 1);
    assert_eq!(g_off.n(gi, crate::horizon::GroupTotal::VMm), 20_000);
    assert_eq!(
        (g_on.frames, g_on.n(gi, crate::horizon::GroupTotal::N)),
        (0, 0)
    );
    // T5b. ON again (minute 30: (30 / 30) & 1 = 1 = phase): the same call
    // lands in row (123, 1, ON) and `all` rewrites (want_r, as G2):
    // Calls1 1, Rewritten 1, Refresh 1.
    ALT.begin_frame(ClockRead::Minute(30));
    assert!(!ALT.is_off());
    assert!(sc.begin(veh, tid, false));
    game(h_game);
    reset_all();
    call(links, veh, &al);
    check_regs(veh, &al, false, 0, "T5b links ON");
    assert_eq!(w.horizon(), want_r, "T5b: H' as today");
    only(
        ca,
        &[(C::Calls1, 1), (C::Rewritten, 1), (C::Refresh, 1)],
        "T5b",
    );
    let t = LINK_TABLE.totals(123, 1, true);
    assert_eq!(
        (t.n, t.v_mm, t.q),
        (1, 20_000, 43_691),
        "T5b: row (123, 1, ON)"
    );
    assert_eq!(LINK_TABLE.totals(123, 1, false).n, 1, "T5b: OFF row kept");
    // T5c. The fake call sites' usual link word (0x0A0A0007 >= 8,192):
    // out of range, nothing stored.
    game(h_game);
    reset_all();
    call(links, veh, &a3);
    assert_eq!(LINK_TABLE.out_of_range(), 1, "T5c");
    assert_eq!(LINK_TABLE.rows().count(), 1, "T5c: still one row (123, 1)");
    only(
        ca,
        &[(C::Calls1, 1), (C::Rewritten, 1), (C::Refresh, 1)],
        "T5c",
    );
    STATE.set_mode(Mode::default());
    ALT.unbind();
    ALT.reset();
    LINK_TABLE.reset();
    GROUP_STATS.reset();
    crate::horizon::GROUP_STATS_OFF.reset();
    GROUP_CELLS_LIVE.reset();

    // ---- §36.28: the `h` swap stubs of `all`. The fake reads `[veh+0x29c]`
    // DURING the call (`F_DURING`) and, where said, writes a horizon.
    // State: armed with `quarter` (h_r = 0.25·h = 0.0125 for h = 0.05; the
    // stop-line floor never applies to `all`), inside the frame, groups
    // and sampler off, ALT unbound, the kill switch clear, IDENT = (veh,
    // tid), idx 3, h = 0.05. Every block resets the swap cells, the reader
    // cells and the window first and asserts deltas only. Walk of a swap
    // call: active → kill → ecx → thread (else one `lock inc`, a tail
    // jump) → ALT off? (AltOff, tail jump) → groups? (Removed / Group, tail
    // jump) → `[veh+0x29c]` == `h_seen`? (else `swap_slow`: Slow +1, Kept
    // +1 on a guard failure) → swap, the original, the game's h back,
    // Swap{site} +1 → (verify stubs) the check: entry → idx → find → the
    // window (empty after `reset_all`: Refresh +1) → compare.
    use super::super::swap::{AllStub, CELLS_SWAP, H_NONE, SwapCell as W};
    use super::all_stub;
    let sw_b = all_stub(AllStub::Swap, 0);
    let sw_l = all_stub(AllStub::Swap, 1);
    let sv_b = all_stub(AllStub::SwapVerify, 0);
    let sv_l = all_stub(AllStub::SwapVerify, 1);
    assert!(sw_b != boxes && sw_l != links && sv_b != sw_b && sv_l != sw_l);
    assert_eq!(super::stubs_for(StubSet::Full, false), stubs(StubSet::Full));
    assert_eq!(
        super::stubs_for(StubSet::Lean, false)[..2],
        [sw_b, sw_l],
        "lean: the h swap stubs at both sites"
    );
    assert_eq!(
        super::stubs_for(StubSet::Lean, true)[..2],
        [sw_b, links],
        "the sampler keeps the stage-1 links stub"
    );
    assert_eq!(super::stubs_for(StubSet::Verify, false)[..2], [sv_b, sv_l]);
    let veh_h_at = veh + FACTS.veh_h;
    let h_word = || {
        // SAFETY: a word of the boxed vehicle.
        unsafe { (veh_h_at as usize as *const u32).read_volatile() }
    };
    let only_swap = |nonzero: &[(W, u32)], what: &str| {
        let got = CELLS_SWAP.take();
        for (i, v) in got.iter().enumerate() {
            let want = nonzero
                .iter()
                .find(|(c, _)| *c as usize == i)
                .map_or(0, |(_, n)| *n);
            assert_eq!(*v, want, "{what}: swap cell {i}");
        }
    };
    let hb = |x: f32| x.to_bits();
    // `swap(during)`: the fake reads h during the call and writes nothing.
    let swap_reader = || fake_do(veh_h_at);
    arm(&quarter);
    assert!(sc.begin(veh, tid, false));
    assert_eq!(STATE.ref_cached(hb(H)), None, "begin: the cache is empty");
    CELLS_SWAP.reset();

    // W1. Boxes, a new h (cache empty): Slow 1 → h_ref 0.0125; the callee
    // sees 0.0125 in [veh+0x29c] DURING the call; 0.05 is back after it.
    // Cells: Swap0 1, Slow 1. The stage-1 cells of `all` untouched; no
    // window read (no Refresh).
    swap_reader();
    reset_all();
    let n0 = n();
    call(sw_b, veh, &a3);
    assert_eq!(n(), n0 + 1, "W1: original called once");
    check_lean(veh, &a3, 0, "W1 swap boxes");
    assert_eq!(
        F_DURING.load(Ordering::SeqCst),
        hb(0.0125),
        "W1: h_r during"
    );
    assert_eq!(h_word(), hb(H), "W1: the game's h after");
    assert_eq!(
        (
            STATE.h_seen.load(Ordering::SeqCst),
            STATE.h_ref.load(Ordering::SeqCst)
        ),
        (hb(H), hb(0.0125))
    );
    only_swap(&[(W::Swap0, 1), (W::Slow, 1)], "W1");
    only(ca, &[], "W1: stage-1 cells");

    // W2. Links, the same h: the cache hits, no Rust call. Swap1 1 only.
    swap_reader();
    reset_all();
    let n0 = n();
    call(sw_l, veh, &a3);
    assert_eq!(n(), n0 + 1);
    check_lean(veh, &a3, 0, "W2 swap links");
    assert_eq!(F_DURING.load(Ordering::SeqCst), hb(0.0125));
    assert_eq!(h_word(), hb(H));
    only_swap(&[(W::Swap1, 1)], "W2");

    // W3. A changed h (the split's next sub-step, 0.025): one slow call
    // (h_r = 0.00625, exact), then a hit for the same h. Cells over the
    // two calls: Swap0 1, Swap1 1, Slow 1.
    w.set_h(0.025);
    swap_reader();
    reset_all();
    call(sw_b, veh, &a3);
    assert_eq!(F_DURING.load(Ordering::SeqCst), hb(0.00625), "W3: new h_r");
    assert_eq!(h_word(), hb(0.025));
    call(sw_l, veh, &a3);
    assert_eq!(F_DURING.load(Ordering::SeqCst), hb(0.00625));
    assert_eq!(h_word(), hb(0.025));
    check_lean(veh, &a3, 0, "W3");
    only_swap(&[(W::Swap0, 1), (W::Swap1, 1), (W::Slow, 1)], "W3");

    // W4. A guard failure (h = 0.2 > 0.1): Slow 1, Kept 1, h_ref = h, so
    // the callee sees the game's h; Swap0 1.
    w.set_h(0.2);
    swap_reader();
    reset_all();
    call(sw_b, veh, &a3);
    assert_eq!(F_DURING.load(Ordering::SeqCst), hb(0.2), "W4: h kept");
    assert_eq!(h_word(), hb(0.2));
    check_lean(veh, &a3, 0, "W4");
    only_swap(&[(W::Swap0, 1), (W::Slow, 1), (W::Kept, 1)], "W4");
    w.set_h(H);

    // W5. Pass-throughs (tail jumps, h never written, no slow call): the
    // kill switch (Inactive 1), another `this` (OtherThis 1), another
    // thread (Thread 1). The original once each, with ecx and arguments.
    swap_reader();
    STATE.invalidate_ref();
    TEST_KILL.store(3, Ordering::SeqCst);
    reset_all();
    let n0 = n();
    call(sw_b, veh, &a3);
    assert_eq!(n(), n0 + 1);
    check_lean(veh, &a3, 0, "W5 kill switch");
    assert_eq!(F_DURING.load(Ordering::SeqCst), hb(H));
    only_swap(&[(W::Inactive, 1)], "W5 kill");
    TEST_KILL.store(0, Ordering::SeqCst);
    reset_all();
    call(sw_l, veh + 0x1000, &a3);
    check_lean(veh + 0x1000, &a3, 0, "W5 other this");
    assert_eq!(F_DURING.load(Ordering::SeqCst), hb(H));
    only_swap(&[(W::OtherThis, 1)], "W5 other");
    IDENT.main_tid.store(tid ^ 1, Ordering::SeqCst);
    reset_all();
    call(sv_b, veh, &a3);
    check_lean(veh, &a3, 0, "W5 other thread");
    assert_eq!(F_DURING.load(Ordering::SeqCst), hb(H));
    only_swap(&[(W::Thread, 1)], "W5 thread");
    IDENT.main_tid.store(tid, Ordering::SeqCst);
    assert_eq!(h_word(), hb(H));
    assert_eq!(STATE.ref_cached(hb(H)), None, "no slow call on a pass");

    // W6. An OFF block (ALT bound, minute 0, phase 1): AltOff 1, a tail
    // jump before the gate and the cache; the callee sees the game's h.
    ALT.bind(30, 1, &clock);
    ALT.begin_frame(ClockRead::Minute(0));
    assert!(ALT.is_off());
    swap_reader();
    reset_all();
    let n0 = n();
    call(sw_l, veh, &a3);
    assert_eq!(n(), n0 + 1);
    check_lean(veh, &a3, 0, "W6 alt off");
    assert_eq!(F_DURING.load(Ordering::SeqCst), hb(H));
    only_swap(&[(W::AltOff, 1)], "W6");
    // ON again (minute 30): swapped; the cache was empty: Slow 1.
    ALT.begin_frame(ClockRead::Minute(30));
    assert!(!ALT.is_off());
    reset_all();
    call(sw_l, veh, &a3);
    assert_eq!(F_DURING.load(Ordering::SeqCst), hb(0.0125));
    only_swap(&[(W::Swap1, 1), (W::Slow, 1)], "W6 on");
    ALT.unbind();
    ALT.reset();

    // W7. Groups on. idx 8 (bit 0 clear): Group 1, a tail jump. idx
    // 0xFFFFFFFF (negative): Removed 1. idx 3 (bit 0 set): swapped, the
    // cache hits (W6 filled it): Swap0 1.
    STATE.set_mode(Mode {
        groups: true,
        ..Mode::default()
    });
    for (idx, cell, during, what) in [
        (IDX + COUNT, W::Group, hb(H), "W7 idx 8"),
        (u32::MAX, W::Removed, hb(H), "W7 removed"),
        (IDX, W::Swap0, hb(0.0125), "W7 idx 3"),
    ] {
        w.set_idx(idx);
        swap_reader();
        reset_all();
        let n0 = n();
        call(sw_b, veh, &a3);
        assert_eq!(n(), n0 + 1, "{what}");
        check_lean(veh, &a3, 0, what);
        assert_eq!(F_DURING.load(Ordering::SeqCst), during, "{what}");
        assert_eq!(h_word(), hb(H), "{what}");
        only_swap(&[(cell, 1)], what);
    }
    STATE.set_mode(Mode::default());
    w.set_idx(IDX);

    // W8. Factor 1: h_r = h, the same bits during and after (bit-identical
    // to the game). `arm` and `begin` empty the cache: Slow 1, Swap0 1.
    arm(&Settings {
        rule: RefStep::Factor(1.0),
        stop_min: 0.5,
        min_v: 0.0,
    });
    assert!(sc.begin(veh, tid, false));
    swap_reader();
    reset_all();
    CELLS_SWAP.reset();
    call(sw_b, veh, &a3);
    assert_eq!(F_DURING.load(Ordering::SeqCst), hb(H), "W8: h during");
    assert_eq!(h_word(), hb(H));
    only_swap(&[(W::Swap0, 1), (W::Slow, 1)], "W8");
    arm(&quarter);
    assert!(sc.begin(veh, tid, false));
    CELLS_SWAP.reset();

    // W9. Verify, boxes: the fake writes the right horizon (the listing
    // with h_r = 0.0125). Walk: Slow 1 (cache empty after `begin`), the
    // swap, Swap0 1, then the check: idx 3 → the real find → the window
    // (empty: Refresh 1) → bit-equal: VerifyOk0 1.
    fake_do(veh_h_at);
    F_DO[0].store(h_at, Ordering::SeqCst);
    F_DO[1].store(want_r, Ordering::SeqCst);
    reset_all();
    let n0 = n();
    call(sv_b, veh, &a3);
    assert_eq!(n(), n0 + 1);
    check_lean(veh, &a3, 0, "W9 verify ok");
    assert_eq!(F_DURING.load(Ordering::SeqCst), hb(0.0125));
    assert_eq!(h_word(), hb(H));
    assert_eq!(w.horizon(), want_r);
    only_swap(
        &[
            (W::Swap0, 1),
            (W::Slow, 1),
            (W::Refresh, 1),
            (W::VerifyOk0, 1),
        ],
        "W9",
    );

    // W10. Verify, links: the fake writes the game's horizon (with h, not
    // h_r): VerifyBad1 1; the cache hits (no Slow); Refresh 1 (`reset_all`
    // emptied the window). The horizon stays what the fake wrote.
    F_DO[1].store(h_game, Ordering::SeqCst);
    reset_all();
    call(sv_l, veh, &a3);
    check_lean(veh, &a3, 0, "W10 verify mismatch");
    assert_eq!(w.horizon(), h_game, "W10: a mismatch changes nothing");
    assert_eq!(h_word(), hb(H));
    only_swap(&[(W::Swap1, 1), (W::Refresh, 1), (W::VerifyBad1, 1)], "W10");

    // W11. Verify, the callee drops the car (writes -1 into the entry):
    // VerifySkip0 1, no window read.
    F_DO[1].store(want_r, Ordering::SeqCst);
    F_DO[2].store(idx_at, Ordering::SeqCst);
    F_DO[3].store(u32::MAX, Ordering::SeqCst);
    reset_all();
    call(sv_b, veh, &a3);
    check_lean(veh, &a3, 0, "W11 verify dropped");
    assert_eq!(h_word(), hb(H));
    only_swap(&[(W::Swap0, 1), (W::VerifySkip0, 1)], "W11");
    w.set_idx(IDX);
    fake_do(0);
    assert_eq!(H_NONE, 0xFFFF_FFFF);
    CELLS_SWAP.reset();
    reset_all();

    sc.end(true);
    sc.disarm();
    // D1. Disarmed: plain calls.
    reader(h_game, &mut w);
    reset_all();
    call(curve, veh, &a4);
    check_regs(veh, &a4, true, 0, "D1 disarmed");
    assert_eq!(F_DURING.load(Ordering::SeqCst), h_game);
    only(cc, &[(C::Inactive, 1)], "D1");
    // D1-lean. Disarmed (active 0): the lean stubs pass through with one
    // `lock inc` (Inactive 1) and a tail jump; the original once.
    for (stub, args, cells, what) in [
        (lcurve, &a4[..], cc, "D1 lean curve"),
        (lstop, &a3[..], cs, "D1 lean stopline"),
        (lstop_box, &a3[..], cb, "D1 lean stopline_box"),
    ] {
        reader(h_game, &mut w);
        reset_all();
        let n0 = n();
        call(stub, veh, args);
        assert_eq!(n(), n0 + 1, "{what}");
        check_lean(veh, args, 0, what);
        assert_eq!(F_DURING.load(Ordering::SeqCst), h_game);
        only(cells, &[(C::Inactive, 1)], what);
    }
    // D1-swap. Disarmed: the four h swap stubs pass through with one `lock
    // inc` (Inactive 1) and a tail jump; h never written.
    for (stub, what) in [
        (sw_b, "D1 swap boxes"),
        (sw_l, "D1 swap links"),
        (sv_b, "D1 verify boxes"),
        (sv_l, "D1 verify links"),
    ] {
        swap_reader();
        reset_all();
        let n0 = n();
        call(stub, veh, &a3);
        assert_eq!(n(), n0 + 1, "{what}");
        check_lean(veh, &a3, 0, what);
        assert_eq!(F_DURING.load(Ordering::SeqCst), hb(H), "{what}");
        only_swap(&[(W::Inactive, 1)], what);
    }
    reset_all();
    IDENT.unbind();
    for r in Reader::ALL {
        crate::horizon::stats(r).reset();
    }
    crate::horizon::swap::STATS_SWAP.reset();
    STATE.set_mode(Mode::default());
    GROUP_CELLS_LIVE.reset();
    GROUP_STATS.reset();
    TRIP_WINDOW.invalidate();
    for o in [&ORIG, &ORIG_CURVE, &ORIG_STOP, &FIND] {
        o.store(0, Ordering::SeqCst);
    }
    fake_do(0);
    drop(w);
    // SAFETY: the page allocated above; nothing runs in it any more.
    unsafe { VirtualFree(page as usize as *mut _, 0, MEM_RELEASE) };
}
