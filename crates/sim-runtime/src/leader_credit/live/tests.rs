//! x86 round trip of the §36.21 leader-credit stub (Windows only; run from
//! the sequential live test in `runtime`, because the statics are
//! process-wide). Every block resets the cells right before it asserts.
//!
//! A naked fake call site pushes the eight arguments, loads markers into
//! `ebx/esi/edi/ebp` and `ecx = this`, calls the stub, and records `eax`,
//! `ecx`, `edx`, EFLAGS, `xmm0..7`, the stack pointer, the x87 status word
//! before and after, and `st0` (as `f32` and as the full 80 bits). A naked
//! fake `0x71f170` records `ecx` and its eight arguments, writes `*pOut`,
//! loads a chosen 80-bit gap, and leaves markers in `eax`, `ecx`, `edx`,
//! `xmm0..7` and EFLAGS before `ret 0x20`.

use core::sync::atomic::{AtomicU32, Ordering};

use super::super::{
    AFTER, CELLS_LIVE, CreditMode, FACTS, GUARD_ALL, IDENT, LeaderCell, LeaderCells, Settings,
    scope,
};
use super::{ORIG, bind_kill, stub, stub_for};
use crate::leader_credit::verify::{self, ARC, Class, K};

const EBX: u32 = 0x0B0B_0B0B;
const ESI: u32 = 0x0515_1515;
const EDI: u32 = 0x0D1D_1D1D;
const EBP: u32 = 0x0EBE_BEBE;
const EAX_M: u32 = 0x0EAA_0001;
const ECX_M: u32 = 0x0ECC_0002;
const EDX_M: u32 = 0x0EDD_0003;

/// Probe inputs: `[0]` stub, `[1]` `ecx`, `[2..10]` the 8 arguments.
static IN: [AtomicU32; 10] = [const { AtomicU32::new(0) }; 10];
/// Probe outputs (u32 index): 0 eax, 1 ecx, 2 edx, 3 ebx, 4 esi, 5 edi,
/// 6 ebp, 7 eflags, 8 esp before the pushes, 9 esp after the call, 10 x87
/// status before, 11 after, 12 `st0` as f32, 13..15 `st0` as 80 bits,
/// 16..48 xmm0..7.
static R: [AtomicU32; 48] = [const { AtomicU32::new(0) }; 48];
static SAVE_SP: AtomicU32 = AtomicU32::new(0);

/// Fake callee: `[0]` ecx, `[1..9]` the arguments.
static F_SEEN: [AtomicU32; 9] = [const { AtomicU32::new(0) }; 9];
static F_N: AtomicU32 = AtomicU32::new(0);
static F_POUT: AtomicU32 = AtomicU32::new(0);
/// The 80-bit gap the fake returns (16 bytes, 10 used).
static F_ST: [AtomicU32; 4] = [const { AtomicU32::new(0) }; 4];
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
        "push dword ptr [{inp} + 36]",
        "push dword ptr [{inp} + 32]",
        "push dword ptr [{inp} + 28]",
        "push dword ptr [{inp} + 24]",
        "push dword ptr [{inp} + 20]",
        "push dword ptr [{inp} + 16]",
        "push dword ptr [{inp} + 12]",
        "push dword ptr [{inp} + 8]",
        "mov ebx, {ebx}",
        "mov esi, {esi}",
        "mov edi, {edi}",
        "mov ebp, {ebp}",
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
        "fst dword ptr [{r} + 48]",
        "fstp tbyte ptr [{r} + 52]",
        "mov esp, dword ptr [{sp}]",
        "pop edi",
        "pop esi",
        "pop ebx",
        "pop ebp",
        "ret",
        sp = sym SAVE_SP,
        r = sym R,
        inp = sym IN,
        ebx = const EBX,
        esi = const ESI,
        edi = const EDI,
        ebp = const EBP,
    )
}

/// Fake `0x71f170`: `__thiscall`, 8 stack arguments, `ret 0x20`, result
/// in `st0`; leaves markers in every scratch register and EFLAGS.
#[unsafe(naked)]
unsafe extern "C" fn fake_gap() {
    core::arch::naked_asm!(
        "mov dword ptr [{seen}], ecx",
        "mov eax, dword ptr [esp + 4]",
        "mov dword ptr [{seen} + 4], eax",
        "mov eax, dword ptr [esp + 8]",
        "mov dword ptr [{seen} + 8], eax",
        "mov eax, dword ptr [esp + 12]",
        "mov dword ptr [{seen} + 12], eax",
        "mov eax, dword ptr [esp + 16]",
        "mov dword ptr [{seen} + 16], eax",
        "mov eax, dword ptr [esp + 20]",
        "mov dword ptr [{seen} + 20], eax",
        "mov eax, dword ptr [esp + 24]",
        "mov dword ptr [{seen} + 24], eax",
        "mov eax, dword ptr [esp + 28]",
        "mov dword ptr [{seen} + 28], eax",
        "mov eax, dword ptr [esp + 32]",
        "mov dword ptr [{seen} + 32], eax",
        "inc dword ptr [{n}]",
        "mov edx, dword ptr [{pout}]",
        "mov dword ptr [eax], edx",
        "fld tbyte ptr [{st}]",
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
        "ret 0x20",
        seen = sym F_SEEN,
        n = sym F_N,
        pout = sym F_POUT,
        st = sym F_ST,
        xmm = sym F_XMM,
        flags = sym F_FLAGS,
        eax_m = const EAX_M,
        ecx_m = const ECX_M,
        edx_m = const EDX_M,
    )
}

/// `F_ST` = `x` widened to 80 bits by the FPU.
fn set_gap_f32(x: f32) {
    let v = x;
    // SAFETY: loads 4 bytes from `v` and stores 10 bytes into `F_ST`
    // (16 bytes); the x87 stack is balanced.
    unsafe {
        core::arch::asm!(
            "fld dword ptr [{v}]",
            "fstp tbyte ptr [{st}]",
            v = in(reg) &raw const v,
            st = sym F_ST,
            options(nostack),
        );
    }
}

/// `F_ST` = `pi · 10` in full 80-bit precision (not an `f32` value).
fn set_gap_pi10() {
    let ten = 10.0f32;
    // SAFETY: as `set_gap_f32`; two pushes, one `fmulp`, one pop.
    unsafe {
        core::arch::asm!(
            "fldpi",
            "fmul dword ptr [{t}]",
            "fstp tbyte ptr [{st}]",
            t = in(reg) &raw const ten,
            st = sym F_ST,
            options(nostack),
        );
    }
}

fn gap80() -> [u8; 10] {
    let w = F_ST.each_ref().map(|c| c.load(Ordering::SeqCst));
    let mut b = [0u8; 16];
    for (i, x) in w.iter().enumerate() {
        b[4 * i..4 * i + 4].copy_from_slice(&x.to_le_bytes());
    }
    b[..10].try_into().unwrap()
}

fn st0_80() -> [u8; 10] {
    let w = [13, 14, 15].map(|i| R[i].load(Ordering::SeqCst));
    let mut b = [0u8; 12];
    for (i, x) in w.iter().enumerate() {
        b[4 * i..4 * i + 4].copy_from_slice(&x.to_le_bytes());
    }
    b[..10].try_into().unwrap()
}

fn r(i: usize) -> u32 {
    R[i].load(Ordering::SeqCst)
}

/// One call through the stub; returns `st0` as `f32`.
fn call(this: u32, args: &[u32; 8]) -> f32 {
    call_via(stub(), this, args)
}

/// §36.30: one call through the stub variant at `stub_va`.
fn call_via(stub_va: u32, this: u32, args: &[u32; 8]) -> f32 {
    IN[0].store(stub_va, Ordering::SeqCst);
    IN[1].store(this, Ordering::SeqCst);
    for (d, v) in IN[2..].iter().zip(args) {
        d.store(*v, Ordering::SeqCst);
    }
    // SAFETY: the stub under test and the fake callee have the
    // `0x71f170` frame; the probe recovers its own stack.
    unsafe { probe_call() };
    f32::from_bits(r(12))
}

/// Everything the fake left comes back; the arguments and `ecx` reached
/// it; the stack is balanced; the x87 stack is one deeper.
fn check_regs(this: u32, args: &[u32; 8], what: &str) {
    assert_eq!(F_SEEN[0].load(Ordering::SeqCst), this, "{what}: ecx passed");
    for (i, a) in args.iter().enumerate() {
        assert_eq!(F_SEEN[i + 1].load(Ordering::SeqCst), *a, "{what}: arg {i}");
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
    assert_eq!(r(8), r(9), "{what}: esp balanced (ret 0x20)");
    let top = |sw: u32| (sw >> 11) & 7;
    assert_eq!(
        top(r(11)),
        top(r(10)).wrapping_sub(1) & 7,
        "{what}: x87 one deeper"
    );
}

/// The fake game objects (boxed, so their addresses are stable).
struct World {
    veh: Box<[u32; 0x100]>,
    fol: Box<[u32; 0x80]>,
    lead: Box<[u32; 0x80]>,
    entry: Box<[u32; 8]>,
    table: Box<[u32; 0x4c / 4 * 8]>,
    /// §36.30: the lane graph (`veh + 0xdc`) and its arc-length records.
    lg: Box<[u32; 0x60]>,
    arcs: Box<[u32; 0x50 / 4 * 8]>,
}

fn addr<T>(b: &T) -> u32 {
    core::ptr::from_ref(b) as usize as u32
}

impl World {
    fn new() -> Self {
        let f = FACTS;
        let mut w = Self {
            veh: Box::new([0; 0x100]),
            fol: Box::new([0; 0x80]),
            lead: Box::new([0; 0x80]),
            entry: Box::new([0; 8]),
            table: Box::new([0; 0x4c / 4 * 8]),
            lg: Box::new([0; 0x60]),
            arcs: Box::new([0; 0x50 / 4 * 8]),
        };
        let fl = |x: f32| x.to_bits();
        let t = addr(&*w.table);
        let w4 = |o: u32| (o / 4) as usize;
        w.veh[w4(f.veh_h)] = fl(0.05);
        w.veh[w4(f.veh_g)] = fl(3.0);
        w.veh[w4(f.veh_lane_end)] = t;
        w.veh[w4(f.veh_lane_end_end)] = t + 8 * f.lane_end_stride;
        w.fol[w4(f.horizon)] = fl(48.505);
        w.fol[w4(f.length)] = fl(4.5);
        w.fol[w4(f.prev_gap)] = fl(10.0);
        w.fol[w4(0x1d0)] = 1 << 16; // lane 1
        w.lead[w4(f.speed)] = fl(20.0);
        w.lead[w4(f.target)] = fl(20.0);
        w.lead[w4(f.accel)] = fl(2.0);
        w.lead[w4(f.decel)] = fl(5.0);
        w.lead[w4(f.stop_line)] = f.flt_max_bits;
        w.entry[w4(f.entry_idx)] = 77;
        // Link 4, dir 0, lane 1: the lane end at 90.0.
        w.table[w4(4 * f.lane_end_stride + 0x14)] = fl(90.0);
        // §36.30: link 4 is 100 m long and uniform (s = 100·p); 8 links.
        let (lg, arcs) = (addr(&*w.lg), addr(&*w.arcs));
        w.veh[w4(ARC.veh_graph)] = lg;
        w.lg[w4(ARC.tables)] = arcs;
        w.lg[w4(ARC.count)] = 8;
        for i in 0..10u32 {
            w.arcs[w4(4 * ARC.stride + 4 * i)] = fl(10.0 * (i + 1) as f32);
        }
        w
    }

    fn args(&self, pos: f32) -> [u32; 8] {
        let fol = addr(&*self.fol);
        [
            addr(&*self.entry),
            fol,
            addr(&*self.lead),
            321,
            pos.to_bits(),
            4,
            0,
            fol + FACTS.leader_slot,
        ]
    }

    /// §36.30: the arguments with the leader's `transIdx` `idx`.
    fn args_idx(&self, pos: f32, idx: u32) -> [u32; 8] {
        let mut a = self.args(pos);
        a[3] = idx;
        a
    }

    fn slot(&self) -> u32 {
        self.fol[(FACTS.leader_slot / 4) as usize]
    }
}

static TEST_KILL: AtomicU32 = AtomicU32::new(0);

fn settings(c: f32, value: bool) -> Settings {
    Settings {
        c,
        mode: CreditMode::Next,
        value,
        guard: GUARD_ALL,
    }
}

fn reset_cells() {
    let _ = CELLS_LIVE.take();
}

fn cell(c: LeaderCell) -> u32 {
    CELLS_LIVE.get(c)
}

/// The whole round trip.
pub(crate) fn round_trip() {
    for (i, x) in F_XMM.iter().enumerate() {
        x.store(0x5A00_0000 | (i as u32 * 0x0101), Ordering::SeqCst);
    }
    let mut w = World::new();
    let veh = addr(&*w.veh);
    let tid = crate::fast_step::live::current_tid();
    const CAR: u32 = 0x54AB_DF8C;
    ORIG.store(fake_gap as *const () as usize as u32, Ordering::SeqCst);
    bind_kill(&TEST_KILL);
    TEST_KILL.store(0, Ordering::SeqCst);
    IDENT.bind(CAR);
    let sc = scope();
    sc.arm(&settings(1.0, true));
    sc.observe(veh, CAR, tid);
    let args = w.args(50.0);
    let pout = args[7];
    let found = |g: f32| {
        F_POUT.store(321, Ordering::SeqCst);
        set_gap_f32(g);
    };

    // 1. Inactive (outside the cartraffic frame): the original's 80 bits.
    set_gap_pi10();
    F_POUT.store(321, Ordering::SeqCst);
    reset_cells();
    let n0 = F_N.load(Ordering::SeqCst);
    let _ = call(veh, &args);
    assert_eq!(F_N.load(Ordering::SeqCst), n0 + 1, "original called once");
    check_regs(veh, &args, "inactive");
    assert_eq!(st0_80(), gap80(), "inactive: st0 bit for bit");
    assert_eq!(cell(LeaderCell::Inactive), 1);
    assert_eq!(cell(LeaderCell::Calls), 0);

    // From here inside a cartraffic frame.
    assert!(sc.begin(veh, tid, false));

    // 2. No leader: FLT_MAX untouched, the after-credit byte cleared.
    F_POUT.store(FACTS.not_found, Ordering::SeqCst);
    set_gap_f32(f32::from_bits(FACTS.flt_max_bits));
    let _ = AFTER.swap(77, true);
    reset_cells();
    let g = call(veh, &args);
    check_regs(veh, &args, "no leader");
    assert_eq!(g.to_bits(), FACTS.flt_max_bits);
    assert_eq!(st0_80(), gap80());
    assert_eq!((cell(LeaderCell::Calls), cell(LeaderCell::FltMax)), (1, 1));
    assert!(!AFTER.swap(77, false), "cleared by the FLT_MAX path");

    // 3. A cruising leader, the follower keeps it: st0 = g + C exactly.
    found(20.0);
    reset_cells();
    let g = call(veh, &args);
    check_regs(veh, &args, "value credit");
    assert_eq!(g.to_bits(), (20.0f32 + 0.05 * 20.0).to_bits(), "g + C");
    assert_eq!(w.slot(), 321, "pOut untouched");
    assert_eq!(cell(LeaderCell::ValueAdds), 1);
    assert_eq!(cell(LeaderCell::Evaluated), 1);

    // 4. Within C of the reach: "not following" (pOut = -1, FLT_MAX).
    found(40.505);
    reset_cells();
    let g = call(veh, &args);
    check_regs(veh, &args, "drop");
    assert_eq!(g.to_bits(), FACTS.flt_max_bits);
    set_gap_f32(f32::from_bits(FACTS.flt_max_bits));
    assert_eq!(st0_80(), gap80(), "exactly the original's FLT_MAX");
    assert_eq!(w.slot(), FACTS.not_found);
    assert_eq!(cell(LeaderCell::Flips), 1);
    let _ = pout;

    // 5. The leader at its lane end: refused, untouched.
    found(20.0);
    let a90 = w.args(90.0);
    reset_cells();
    let g = call(veh, &a90);
    check_regs(veh, &a90, "lane end");
    assert_eq!(g, 20.0);
    assert_eq!(cell(LeaderCell::SeenLaneEnd), 1);
    assert_eq!(cell(LeaderCell::Refused), 1);

    // 6. Value credit off, a non-f32 80-bit gap: bit for bit.
    sc.arm(&settings(1.0, false));
    sc.observe(veh, CAR, tid);
    assert!(sc.begin(veh, tid, false));
    F_POUT.store(321, Ordering::SeqCst);
    set_gap_pi10();
    reset_cells();
    let _ = call(veh, &args);
    check_regs(veh, &args, "value off");
    assert_eq!(st0_80(), gap80(), "spilled and reloaded as 80 bits");
    assert_eq!(cell(LeaderCell::Evaluated), 1);

    // 7. Probe: never changes the result, counts the c = 1 estimate.
    sc.arm(&settings(0.0, true));
    sc.observe(veh, CAR, tid);
    assert!(sc.begin(veh, tid, false));
    found(40.505);
    reset_cells();
    let g = call(veh, &args);
    check_regs(veh, &args, "probe");
    assert_eq!(g, 40.505);
    assert_eq!(w.slot(), 321);
    assert_eq!(
        (cell(LeaderCell::Flips), cell(LeaderCell::FlipsFull)),
        (0, 1)
    );

    // 8. Kill switch, another object, another thread: untouched.
    sc.arm(&settings(1.0, true));
    sc.observe(veh, CAR, tid);
    assert!(sc.begin(veh, tid, false));
    found(40.505);
    TEST_KILL.store(3, Ordering::SeqCst);
    reset_cells();
    assert_eq!(call(veh, &args), 40.505);
    check_regs(veh, &args, "kill switch");
    assert_eq!(cell(LeaderCell::Inactive), 1);
    TEST_KILL.store(0, Ordering::SeqCst);
    reset_cells();
    assert_eq!(call(veh + 0x1000, &args), 40.505);
    check_regs(veh + 0x1000, &args, "other this");
    assert_eq!(cell(LeaderCell::OtherThis), 1);
    IDENT.main_tid.store(tid ^ 1, Ordering::SeqCst);
    reset_cells();
    assert_eq!(call(veh, &args), 40.505);
    check_regs(veh, &args, "other thread");
    assert_eq!(cell(LeaderCell::Thread), 1);
    IDENT.main_tid.store(tid, Ordering::SeqCst);
    assert_eq!(w.slot(), 321, "never dropped while inactive");

    // 9. ABI doubt (pOut is not &A + 0x1c0): untouched, no write.
    let mut bad = args;
    bad[7] = args[1] + 0x1c4;
    found(40.505);
    reset_cells();
    assert_eq!(call(veh, &bad), 40.505);
    check_regs(veh, &bad, "abi");
    assert_eq!(cell(LeaderCell::AbiMismatch), 1);

    // 10. §36.27, an OFF block with strength 1 (armed in 8): the gap that
    // would be dropped (40.505, block 4) comes back untouched and pOut
    // keeps 321. Walk: stub active → kill clear → ecx = veh → main thread
    // → `inc calls` (Calls 1) → st0 = 40.505 != FLT_MAX → `body` →
    // `evaluate_block(off, c 1)` → `alt_off`: AltOff +1, the entry
    // pointer is plausible, its transIdx 77 < 16,384 → the after byte of
    // 77 cleared; §36.29 (CHANGED: this block asserted "Calls 1, AltOff 1,
    // nothing else" before): the gap 40.505 is finite, G = 3.0, the
    // follower and leader pointers pass, pOut = &fol + 0x1c0, *pOut = 321
    // = the leader's transIdx → ABI ok; g > 0 → one read of h = 0.05, in
    // (0, 0.1] → Evaluated (OFF: no field check, nothing of either agent
    // read). Counted: Finite 1, Evaluated 1, MinGap 40.505 (no Negative,
    // no BelowMinusG: 40.505 >= 0). `Decision::default()` → edx:eax = 0
    // (Keep) → st0 reloaded from the 80-bit spill. Every other count 0
    // and every other minimum empty (no guard, credit or lane-end read).
    {
        use crate::alt_block::{ALT, ClockRead};
        let clock = crate::car_step::GameClock {
            vehicle_vtable: 0,
            handler_offset: 0x30,
            car_handler: CAR,
            vehicle_sim_offset: 0x44,
            sim_vtable: 0,
            minutes_offset: 0x17a0,
        };
        ALT.bind(30, 1, &clock);
        // (10 / 30) & 1 = 0 != 1: OFF.
        ALT.begin_frame(ClockRead::Minute(10));
        assert!(ALT.is_off());
        found(40.505);
        let _ = AFTER.swap(77, true);
        reset_cells();
        let n0 = F_N.load(Ordering::SeqCst);
        let g = call(veh, &args);
        assert_eq!(F_N.load(Ordering::SeqCst), n0 + 1, "OFF: original once");
        check_regs(veh, &args, "alt off");
        assert_eq!(g, 40.505, "OFF: the original's gap");
        assert_eq!(st0_80(), gap80(), "OFF: st0 bit for bit");
        assert_eq!(w.slot(), 321, "OFF: pOut untouched");
        assert!(!AFTER.swap(77, false), "OFF: after byte cleared");
        let got = CELLS_LIVE.take();
        let mut want = LeaderCells::new().take();
        want[LeaderCell::Calls as usize] = 1;
        want[LeaderCell::AltOff as usize] = 1;
        want[LeaderCell::Finite as usize] = 1;
        want[LeaderCell::Evaluated as usize] = 1;
        want[LeaderCell::MinGap as usize] = 40.505f32.to_bits();
        assert_eq!(got, want, "OFF: Calls, AltOff and the gap classes only");
        // ON again (minute 30): today's drop (block 4).
        ALT.begin_frame(ClockRead::Minute(30));
        assert!(!ALT.is_off());
        found(40.505);
        reset_cells();
        let g = call(veh, &args);
        assert_eq!(g.to_bits(), FACTS.flt_max_bits, "ON: today's drop");
        assert_eq!(w.slot(), FACTS.not_found);
        assert_eq!((cell(LeaderCell::Flips), cell(LeaderCell::AltOff)), (1, 0));

        // 11. §36.29, an OFF block (minute 70: (70 / 30) & 1 = 0 != 1),
        // strength 1: the fake finds the leader (pOut 321) at gap -4.0,
        // below -G = -3.0. Walk: the stub as in 10 (Calls +1) → st0 =
        // -4.0 != FLT_MAX → `body` → `alt_off`: AltOff +1; the after byte
        // of 77 cleared; -4.0 finite; G = 3.0 → below_g (-4 < -3); ABI ok
        // (as in 10) → g <= 0 → Standstill (h not read). Counted: Finite +1 (= `leader`), Negative +1 (-4 < 0),
        // BelowMinusG +1, Standstill +1 (the `<=0` field), MinGap -4.0;
        // not Evaluated. No credit: Credited, ValueAdds, Flips 0. Keep →
        // st0 = the fake's -4.0 bit for bit, *pOut 321. Then the frame
        // is folded as an OFF frame: the OFF phase gets evaluated +0,
        // gaps <0 +1, <-G +1, leader +1, and the hour's OFF minimum -4.0;
        // the ON phase +0.
        ALT.begin_frame(ClockRead::Minute(70));
        assert!(ALT.is_off());
        found(-4.0);
        let _ = AFTER.swap(77, true);
        // §36.45: follower 77 not helped by the micro step (a round trip
        // of the micro step may have left its row).
        crate::micro_step::TRACK.rows[77][crate::micro_step::T_LANE].store(0, Ordering::SeqCst);
        reset_cells();
        let base = crate::leader_credit::STATS.snapshot();
        let _ = crate::leader_credit::STATS.take_hour_phase_mins();
        let n0 = F_N.load(Ordering::SeqCst);
        let g = call(veh, &args);
        assert_eq!(F_N.load(Ordering::SeqCst), n0 + 1, "11: original once");
        check_regs(veh, &args, "11: alt off, overlap");
        assert_eq!(g, -4.0, "11: the original's gap");
        assert_eq!(st0_80(), gap80(), "11: st0 bit for bit");
        assert_eq!(w.slot(), 321, "11: pOut untouched");
        assert!(!AFTER.swap(77, false), "11: after byte cleared");
        let got: [u32; crate::leader_credit::CELLS] =
            core::array::from_fn(|i| CELLS_LIVE.cells[i].load(Ordering::SeqCst));
        let mut want = LeaderCells::new().take();
        for c in [
            LeaderCell::Calls,
            LeaderCell::AltOff,
            LeaderCell::Finite,
            LeaderCell::Negative,
            LeaderCell::BelowMinusG,
            LeaderCell::Standstill,
            // §36.45: the overlap -G - g = 1.0 m: the depth bin 1..3.
            LeaderCell::OverDepth3,
        ] {
            want[c as usize] = 1;
        }
        want[LeaderCell::MinGap as usize] = (-4.0f32).to_bits();
        assert_eq!(got, want, "11: the gap classes, no credit");
        sc.end_phase(true, Some(ALT.is_off()));
        let d = crate::leader_credit::STATS.snapshot().delta(&base);
        assert_eq!(
            d.phase[crate::alt_block::OFF],
            [0, 1, 1, 1],
            "11: OFF phase"
        );
        assert_eq!(d.phase[crate::alt_block::ON], [0; 4], "11: ON phase");
        assert_eq!(
            crate::leader_credit::STATS.take_hour_phase_mins(),
            [(-4.0f32).to_bits(), crate::leader_credit::MIN_NONE],
            "11: the hour's minimum, OFF only"
        );
        assert_eq!(
            (
                d.n(LeaderCell::Credited),
                d.n(LeaderCell::ValueAdds),
                d.n(LeaderCell::Flips)
            ),
            (0, 0, 0)
        );

        // 13. §36.30 SC13_LEADER_CREDIT_ALT=0: the no-alt stub in an OFF
        // block (minute 10: (10 / 30) & 1 = 0 != 1) credits as ON. Walk:
        // the stub as in 10 (Calls +1) → st0 = 20.0 != FLT_MAX → `body_noalt`
        // → `evaluate_block(false, …)` (the phase is not read) → `evaluate`:
        // the entry's transIdx 77; G 3.0; ABI ok (*pOut 321 = the leader's
        // transIdx); the lane-end word of link 4, dir 0, lane 1 is 90.0 !=
        // the position 0.5 → not at the lane end; h 0.05; the leader v 20,
        // target 20, brake 0, accel 2, decel 5 → v' 20, h·v' = 1.0; no
        // leader test holds (flags 0, +0x188 FLT_MAX) → refused 0; C =
        // 1·(0.05·20) = 1.0 (caps 100 and 48.505 not reached); reach 48.505
        // (follower flags 0), threshold 48.505 − 3 − 4.5 = 41.005; 20 + 1.0
        // < 41.005 → no conversion (flip_full false too), value 1 → Add
        // 1.0; hysteresis-kept: 21 < 41.005 → no. `record`: Finite 1,
        // MinGap 20.0, the after byte of 77 was cleared before → no
        // AfterCredit, now set; Evaluated 1, LeaderMm 1000, Credited 1,
        // CreditMm 1000, ValueAdds 1, MinGapCredited 20.0. No AltOff. The
        // stub: fld the 80-bit 20.0, fadd 1.0 → st0 21.0 exactly.
        // (Block 11 ended the frame: begin a new one first.)
        assert!(sc.begin(veh, tid, false));
        ALT.begin_frame(ClockRead::Minute(10));
        assert!(ALT.is_off());
        found(20.0);
        let _ = AFTER.swap(77, false);
        reset_cells();
        let n0 = F_N.load(Ordering::SeqCst);
        let a50 = w.args(0.5);
        let g = call_via(stub_for(false, false), veh, &a50);
        assert_eq!(F_N.load(Ordering::SeqCst), n0 + 1, "13: original once");
        check_regs(veh, &a50, "13: no-alt stub");
        assert_eq!(g.to_bits(), 21.0f32.to_bits(), "13: credited in OFF");
        assert_eq!(w.slot(), 321, "13: pOut untouched");
        let got = CELLS_LIVE.take();
        let mut want = LeaderCells::new().take();
        for c in [
            LeaderCell::Calls,
            LeaderCell::Finite,
            LeaderCell::Evaluated,
            LeaderCell::Credited,
            LeaderCell::ValueAdds,
        ] {
            want[c as usize] = 1;
        }
        want[LeaderCell::CreditMmLo as usize] = 1000;
        want[LeaderCell::LeaderMmLo as usize] = 1000;
        want[LeaderCell::MinGap as usize] = 20.0f32.to_bits();
        want[LeaderCell::MinGapCredited as usize] = 20.0f32.to_bits();
        assert_eq!(got, want, "13: the ON path in an OFF block, no AltOff");
        // The default stub in the same OFF block: today's OFF path.
        found(20.0);
        reset_cells();
        let g = call(veh, &a50);
        assert_eq!(g, 20.0, "13: alternated: untouched");
        assert_eq!(
            (cell(LeaderCell::AltOff), cell(LeaderCell::Credited)),
            (1, 0)
        );
        assert!(sc.begin(veh, tid, false));
        ALT.unbind();
        ALT.reset();
    }

    // 12. §36.30 the verify stub (credit alternated, no alternation bound:
    // ON). The leader (v 20 = target, h 0.05) predicts ds = h·v' = 1.0 m
    // each call; link 4 is 100 m, so a position step of 0.01 is 1.0 m.
    // Every call is the value credit of block 3 (st0 = 20 + 1.0 = 21.0,
    // class credited). The verify cells are reset before each pair and
    // asserted whole (counters 0..54, maxima).
    {
        let v = verify::scope();
        v.arm();
        let vs = stub_for(true, true);
        let vcell = |i: usize| verify::CELLS_V.get(i);
        let cr = Class::Credited;
        let at = |k: K| verify::at(cr, k);
        // Whole-cell check: the listed cells, every other counter 0.
        let only = |want: &[(usize, u32)], what: &str| {
            for i in 0..verify::VCOUNTS {
                let wv = want.iter().find(|(j, _)| *j == i).map_or(0, |(_, n)| *n);
                assert_eq!(vcell(i), wv, "{what}: verify cell {i}");
            }
        };
        let step = |pos: f32, idx: u32, what: &str| {
            verify::SEQ.substep(&verify::CELLS_V);
            F_POUT.store(idx, Ordering::SeqCst);
            set_gap_f32(20.0);
            let a = w.args_idx(pos, idx);
            let g = call_via(vs, veh, &a);
            check_regs(veh, &a, what);
            assert_eq!(g.to_bits(), 21.0f32.to_bits(), "{what}: g + C");
            assert_eq!(w.slot(), idx, "{what}: pOut untouched");
        };
        // 12a. The record: sub-step 1 (SUBSTEPS +1); the follower 77 has no
        // record (NO_RECORD +1, table cleared by arm); evaluated, credited
        // → stored with ds 1.0 (Records credited +1).
        let _ = verify::CELLS_V.take();
        step(0.5, 321, "12a");
        only(
            &[
                (verify::SUBSTEPS, 1),
                (verify::NO_RECORD, 1),
                (at(K::Records), 1),
            ],
            "12a",
        );
        // 12b. Sub-step 2, the leader advanced 0.5 → 0.51 = s 50 → ~51.0
        // (f32: within 1e-5 of 1.0 m): the record is from sub-step 1, the
        // same follower, leader 321 (same pointer), link 4, dir 0 →
        // |1.0 − 1.0| <= 1 mm → ok +1 (credited); a new record +1.
        let _ = verify::CELLS_V.take();
        step(0.51, 321, "12b");
        only(
            &[(verify::SUBSTEPS, 1), (at(K::Ok), 1), (at(K::Records), 1)],
            "12b",
        );
        // 12c. Sub-step 3, the leader advanced only 0.51 → 0.515 (~0.5 m):
        // short by ~0.5 m: short +1, > 0.1 m +1 (not > 1 m, not backward),
        // max short (credited) ~0.5; a new record +1.
        let _ = verify::CELLS_V.take();
        step(0.515, 321, "12c");
        only(
            &[
                (verify::SUBSTEPS, 1),
                (at(K::Short), 1),
                (at(K::ShortOver01), 1),
                (at(K::Records), 1),
            ],
            "12c",
        );
        let max = f32::from_bits(vcell(verify::MAX_SHORT));
        assert!((max - 0.5).abs() < 1e-3, "12c: max short {max}");
        // 12d. Sub-step 4, another leader transIdx (322; the fake writes
        // *pOut = 322, so the ABI check passes and the call is credited as
        // before): not comparable, other leader +1 (credited); a new
        // record +1.
        let _ = verify::CELLS_V.take();
        step(0.53, 322, "12d");
        only(
            &[
                (verify::SUBSTEPS, 1),
                (at(K::OtherLeader), 1),
                (at(K::Records), 1),
            ],
            "12d",
        );
        v.reset();
        F_POUT.store(321, Ordering::SeqCst);
    }

    // 13. §36.59 Part 2 armed, on both result paths: a follower with bit
    // 15 (standing): st0, `pOut`, the after-credit byte, the registers and
    // the leader-credit cells exactly as with the class time off; each call
    // counted once by the class time, the car (transIdx 77) marked.
    {
        use crate::class_time as ct;
        let fl = (ct::f::FLAGS / 4) as usize;
        w.fol[fl] |= 1 << 15;
        let cfg = ct::ClassConfig {
            requested: true,
            ..ct::ClassConfig::OFF
        };
        for (no_leader, what) in [(true, "13 no leader"), (false, "13 found")] {
            let mut got = Vec::new();
            for on in [false, true] {
                if on {
                    ct::live_state().arm(&cfg, false, true);
                } else {
                    ct::live_state().disarm();
                }
                if no_leader {
                    F_POUT.store(FACTS.not_found, Ordering::SeqCst);
                    set_gap_f32(f32::from_bits(FACTS.flt_max_bits));
                } else {
                    found(20.0);
                }
                let _ = AFTER.swap(77, true);
                reset_cells();
                let _ = ct::CELLS_LIVE.take();
                let _ = call(veh, &args);
                check_regs(veh, &args, what);
                got.push((st0_80(), CELLS_LIVE.take(), w.slot(), AFTER.swap(77, false)));
                let c = ct::CELLS_LIVE.take();
                let n = u32::from(on);
                assert_eq!(c[ct::C_BIND], n, "{what}: binding calls");
                assert_eq!(
                    c[ct::fb_at(0, false, false)],
                    n,
                    "{what}: 15 only, link standing"
                );
                assert_eq!(c[ct::C_FB_MARKED], n, "{what}: marked");
            }
            assert_eq!(got[0], got[1], "{what}: as with the class time off");
            if no_leader {
                assert_eq!(st0_80(), gap80(), "{what}: FLT_MAX bit for bit");
            }
        }
        ct::live_state().unbind();
        ct::STATS.reset();
        w.fol[fl] &= !(1 << 15);
    }

    sc.end(true);
    sc.disarm();
    reset_cells();
    // Inactive after disarm.
    found(40.505);
    assert_eq!(call(veh, &args), 40.505);
    assert_eq!(cell(LeaderCell::Inactive), 1);
    reset_cells();
    IDENT.unbind();
    crate::leader_credit::STATS.reset();
    ORIG.store(0, Ordering::SeqCst);
    drop(w);
}
