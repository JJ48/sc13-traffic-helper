//! x86 round trip of the §36.23 crossing stub (Windows only; run from the
//! sequential live test in `runtime`). Every block takes the cells right
//! before its call and asserts that every other counter cell is 0.
//!
//! A naked fake call site pushes the four arguments, loads markers into
//! `ebx/edi/ebp`, the fake agent into `esi` and `ecx = this`, calls the
//! stub, and records every register, EFLAGS, `xmm0..7`, the stack pointer
//! and the x87 status word. A naked fake `0x71f7f0` records `ecx`, `esi`
//! and its arguments, returns a chosen `eax` (the result in `al`), and
//! leaves markers in `ecx`, `edx`, `xmm0..7` and EFLAGS before `ret 0x10`.

use core::sync::atomic::{AtomicU32, Ordering};

use super::super::{ARGS, CELLS_LIVE, CrossingCell, IDENT, scope};
use super::{ORIG, bind_kill, stub, stub_for};

const EBX: u32 = 0x0B0B_0B0B;
const EDI: u32 = 0x0D1D_1D1D;
const EBP: u32 = 0x0EBE_BEBE;
const ECX_M: u32 = 0x0ECC_0002;
const EDX_M: u32 = 0x0EDD_0003;

/// Probe inputs: `[0]` stub, `[1]` `ecx`, `[2]` `esi`, `[3..7]` the
/// arguments.
static IN: [AtomicU32; 7] = [const { AtomicU32::new(0) }; 7];
/// Probe outputs (u32 index): 0 eax, 1 ecx, 2 edx, 3 ebx, 4 esi, 5 edi,
/// 6 ebp, 7 eflags, 8 esp before, 9 esp after, 10 x87 status before, 11
/// after, 16..48 xmm0..7.
static R: [AtomicU32; 48] = [const { AtomicU32::new(0) }; 48];
static SAVE_SP: AtomicU32 = AtomicU32::new(0);

/// Fake: `[0]` ecx, `[1]` esi, `[2..6]` the arguments.
static F_SEEN: [AtomicU32; 6] = [const { AtomicU32::new(0) }; 6];
static F_N: AtomicU32 = AtomicU32::new(0);
/// The `eax` the fake returns.
static F_RET: AtomicU32 = AtomicU32::new(0);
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
        "push dword ptr [{inp} + 24]",
        "push dword ptr [{inp} + 20]",
        "push dword ptr [{inp} + 16]",
        "push dword ptr [{inp} + 12]",
        "mov ebx, {ebx}",
        "mov esi, dword ptr [{inp} + 8]",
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
        edi = const EDI,
        ebp = const EBP,
    )
}

/// Fake `0x71f7f0`: 4 stack arguments, `ret 0x10`, result in `eax`.
#[unsafe(naked)]
unsafe extern "C" fn fake_cross() {
    core::arch::naked_asm!(
        "mov dword ptr [{seen}], ecx",
        "mov dword ptr [{seen} + 4], esi",
        "mov eax, dword ptr [esp + 4]",
        "mov dword ptr [{seen} + 8], eax",
        "mov eax, dword ptr [esp + 8]",
        "mov dword ptr [{seen} + 12], eax",
        "mov eax, dword ptr [esp + 12]",
        "mov dword ptr [{seen} + 16], eax",
        "mov eax, dword ptr [esp + 16]",
        "mov dword ptr [{seen} + 20], eax",
        "inc dword ptr [{cnt}]",
        "movdqu xmm0, xmmword ptr [{xmm}]",
        "movdqu xmm1, xmmword ptr [{xmm} + 16]",
        "movdqu xmm2, xmmword ptr [{xmm} + 32]",
        "movdqu xmm3, xmmword ptr [{xmm} + 48]",
        "movdqu xmm4, xmmword ptr [{xmm} + 64]",
        "movdqu xmm5, xmmword ptr [{xmm} + 80]",
        "movdqu xmm6, xmmword ptr [{xmm} + 96]",
        "movdqu xmm7, xmmword ptr [{xmm} + 112]",
        "mov eax, dword ptr [{ret}]",
        "mov ecx, {ecx_m}",
        "mov edx, {edx_m}",
        "or edx, edx",
        "stc",
        "pushfd",
        "pop dword ptr [{flags}]",
        "ret 0x10",
        seen = sym F_SEEN,
        cnt = sym F_N,
        xmm = sym F_XMM,
        ret = sym F_RET,
        flags = sym F_FLAGS,
        ecx_m = const ECX_M,
        edx_m = const EDX_M,
    )
}

fn r(i: usize) -> u32 {
    R[i].load(Ordering::SeqCst)
}

fn call(this: u32, esi: u32, args: &[u32; ARGS], ret: u32) {
    call_at(stub(), this, esi, args, ret);
}

/// [`call`] through the stub at `at`.
fn call_at(at: u32, this: u32, esi: u32, args: &[u32; ARGS], ret: u32) {
    IN[0].store(at, Ordering::SeqCst);
    IN[1].store(this, Ordering::SeqCst);
    IN[2].store(esi, Ordering::SeqCst);
    for (d, v) in IN[3..].iter().zip(args) {
        d.store(*v, Ordering::SeqCst);
    }
    F_RET.store(ret, Ordering::SeqCst);
    // SAFETY: the stub and the fake have `0x71f7f0`'s frame; the probe
    // recovers its own stack.
    unsafe { probe_call() };
}

fn check_regs(this: u32, esi: u32, args: &[u32; ARGS], ret: u32, what: &str) {
    assert_eq!(F_SEEN[0].load(Ordering::SeqCst), this, "{what}: ecx passed");
    assert_eq!(F_SEEN[1].load(Ordering::SeqCst), esi, "{what}: esi kept");
    for (i, a) in args.iter().enumerate() {
        assert_eq!(F_SEEN[i + 2].load(Ordering::SeqCst), *a, "{what}: arg {i}");
    }
    assert_eq!(
        (r(0), r(1), r(2)),
        (ret, ECX_M, EDX_M),
        "{what}: eax/ecx/edx"
    );
    assert_eq!(r(7), F_FLAGS.load(Ordering::SeqCst), "{what}: eflags");
    for (i, x) in F_XMM.iter().enumerate() {
        assert_eq!(r(16 + i), x.load(Ordering::SeqCst), "{what}: xmm dword {i}");
    }
    assert_eq!(
        (r(3), r(4), r(5), r(6)),
        (EBX, esi, EDI, EBP),
        "{what}: callee-saved"
    );
    assert_eq!(r(8), r(9), "{what}: esp balanced (ret 0x10)");
    assert_eq!((r(10) >> 11) & 7, (r(11) >> 11) & 7, "{what}: x87 depth");
}

/// Every counter cell except `nonzero` is 0 (cells taken).
fn only(nonzero: &[(CrossingCell, u32)], what: &str) {
    let all = CELLS_LIVE.take();
    for (i, v) in all.iter().enumerate() {
        if i == CrossingCell::MaxRunV as usize {
            continue;
        }
        let want = nonzero
            .iter()
            .find(|(c, _)| *c as usize == i)
            .map_or(0, |(_, n)| *n);
        assert_eq!(*v, want, "{what}: cell {i}");
    }
}

static TEST_KILL: AtomicU32 = AtomicU32::new(0);

/// The whole round trip.
pub(crate) fn round_trip() {
    use CrossingCell as C;
    for (i, x) in F_XMM.iter().enumerate() {
        x.store(0x5C00_0000 | (i as u32 * 0x0101), Ordering::SeqCst);
    }
    // A fake agent: lane 2 at +0x1d2, flags at +0x40, v at +0x15c.
    let mut agent = Box::new([0u32; 0x80]);
    agent[0x1d0 / 4] = 2 << 16;
    agent[0x15c / 4] = 12.5f32.to_bits();
    let a = core::ptr::from_ref(&*agent) as usize as u32;
    let veh = 0x0300_0000u32;
    let tid = crate::fast_step::live::current_tid();
    const CAR: u32 = 0x54AB_DF8C;
    ORIG.store(fake_cross as *const () as usize as u32, Ordering::SeqCst);
    bind_kill(&TEST_KILL);
    TEST_KILL.store(0, Ordering::SeqCst);
    IDENT.bind(CAR);
    let sc = scope();
    sc.arm();
    sc.observe(veh, CAR, tid);
    let args = [7u32, 1, 33.0f32.to_bits(), 2];
    let n = || F_N.load(Ordering::SeqCst);

    // X1. Inactive: the original's eax, nothing counted but the pass.
    let _ = CELLS_LIVE.take();
    let n0 = n();
    call(veh, a, &args, 0x1234_5601);
    assert_eq!(n(), n0 + 1);
    check_regs(veh, a, &args, 0x1234_5601, "X1 inactive");
    only(&[(C::Inactive, 1)], "X1");

    assert!(sc.begin(veh, tid, false));

    // X2. Result 0 (only al counts: the upper bytes are not a result).
    let _ = CELLS_LIVE.take();
    call(veh, a, &args, 0x1234_5600);
    check_regs(veh, a, &args, 0x1234_5600, "X2 zero");
    only(&[(C::Calls, 1), (C::Zero, 1)], "X2");

    // X3. A free crossing.
    let _ = CELLS_LIVE.take();
    call(veh, a, &args, 1);
    check_regs(veh, a, &args, 1, "X3 free");
    only(&[(C::Calls, 1), (C::Crossings, 1)], "X3");

    // X4. Bound to a stop line with speed 12.5: a run.
    agent[0x40 / 4] = 0x10;
    let _ = CELLS_LIVE.take();
    call(veh, a, &args, 0xff);
    check_regs(veh, a, &args, 0xff, "X4 run");
    assert_eq!(CELLS_LIVE.get(C::MaxRunV), 12.5f32.to_bits());
    only(
        &[
            (C::Calls, 1),
            (C::Crossings, 1),
            (C::Bound, 1),
            (C::Runs, 1),
        ],
        "X4",
    );

    // X4b. The same, v = 558 (a normal speed in metres per 2-minute unit):
    // a run and a fast run (v > 100). Walk: al = 0xff != 0; esi plausible;
    // lane byte 2 == args[3] & 0xff; flags 0x10 = bound; 558 > 0.5 = run;
    // 558 > 100 = fast run. Cells: the stub's calls, then crossings, bound,
    // runs, fast runs, each 1; the hour maximum 558.
    agent[0x15c / 4] = 558.0f32.to_bits();
    let _ = CELLS_LIVE.take();
    call(veh, a, &args, 0xff);
    check_regs(veh, a, &args, 0xff, "X4b fast run");
    assert_eq!(CELLS_LIVE.get(C::MaxRunV), 558.0f32.to_bits());
    only(
        &[
            (C::Calls, 1),
            (C::Crossings, 1),
            (C::Bound, 1),
            (C::Runs, 1),
            (C::FastRuns, 1),
        ],
        "X4b",
    );

    // X5. Stop mode, crawling (v = 0.5): no run.
    agent[0x40 / 4] = 0x1;
    agent[0x15c / 4] = 0.5f32.to_bits();
    let _ = CELLS_LIVE.take();
    call(veh, a, &args, 1);
    check_regs(veh, a, &args, 1, "X5 crawl");
    only(&[(C::Calls, 1), (C::Crossings, 1), (C::StopMode, 1)], "X5");

    // X6. esi is not the car (another lane, then a bad pointer): doubt.
    let mut other = args;
    other[3] = 3;
    let _ = CELLS_LIVE.take();
    call(veh, a, &other, 1);
    check_regs(veh, a, &other, 1, "X6 lane");
    only(&[(C::Calls, 1), (C::Doubt, 1)], "X6 lane");
    let _ = CELLS_LIVE.take();
    call(veh, 0x0000_0123, &args, 1);
    check_regs(veh, 0x0000_0123, &args, 1, "X6 pointer");
    only(&[(C::Calls, 1), (C::Doubt, 1)], "X6 pointer");

    // X7. Kill switch, another object, another thread.
    TEST_KILL.store(3, Ordering::SeqCst);
    let _ = CELLS_LIVE.take();
    call(veh, a, &args, 1);
    check_regs(veh, a, &args, 1, "X7 kill");
    only(&[(C::Inactive, 1)], "X7 kill");
    TEST_KILL.store(0, Ordering::SeqCst);
    let _ = CELLS_LIVE.take();
    call(veh + 0x1000, a, &args, 1);
    check_regs(veh + 0x1000, a, &args, 1, "X7 other");
    only(&[(C::OtherThis, 1)], "X7 other");
    IDENT.main_tid.store(tid ^ 1, Ordering::SeqCst);
    let _ = CELLS_LIVE.take();
    call(veh, a, &args, 1);
    check_regs(veh, a, &args, 1, "X7 thread");
    only(&[(C::Thread, 1)], "X7 thread");
    IDENT.main_tid.store(tid, Ordering::SeqCst);

    headway_block(veh, &mut agent);

    sc.end(true);
    sc.disarm();
    let _ = CELLS_LIVE.take();
    IDENT.unbind();
    crate::crossing::STATS.reset();
    ORIG.store(0, Ordering::SeqCst);
    drop(agent);
}

/// X8 (§36.34): the headway stub. Three crossings of key (link 7, dir 1,
/// lane 2) at chosen sub-step times give two headways in the expected bins
/// and sub-step classes; a crossing of key (8, 1, 2) gives none; the plain
/// stub records no headway; a car in a junction box (flag bit 10) is
/// counted apart and not keyed. The scope is begun (active) and the kill
/// switch clear. The crossing and headway cells are taken right before and
/// asserted whole (deltas only).
fn headway_block(veh: u32, agent: &mut [u32; 0x80]) {
    use crate::crossing::headway::{
        self as hw, C_BIN, C_BOX, C_CROSSINGS, C_FIRST, C_HEADWAYS, C_KNOWN, C_ORD_N30,
        C_ORD_SUM30, C_STEP, C_SUM30, CELLS, CELLS_LIVE as HW_CELLS,
    };
    use CrossingCell as C;
    // A free car (flags 0, v 12.5): ordinary crossings, no run.
    agent[0x40 / 4] = 0;
    agent[0x15c / 4] = 12.5f32.to_bits();
    let mut agent2 = Box::new([0u32; 0x80]);
    agent2[0x1d0 / 4] = 2 << 16;
    agent2[0x15c / 4] = 12.5f32.to_bits();
    let a1 = core::ptr::from_ref(&*agent) as usize as u32;
    let a2 = core::ptr::from_ref(&*agent2) as usize as u32;
    let args = [7u32, 1, 33.0f32.to_bits(), 2];
    let other = [8u32, 1, 33.0f32.to_bits(), 2];
    let at = stub_for(true);
    assert_ne!(at, stub(), "its own stub");
    hw::live().bind();
    let _ = CELLS_LIVE.take();
    let _ = HW_CELLS.take();
    // Walk (0.0125 dt = 209715 clock quanta; stamp = clock >> 8; 1 stamp =
    // 120 / 65536 game s):
    // sub-step 1: clock 209715, stamp 819, sequence 2; a1 crosses: first.
    hw::on_substep(0.0125);
    call_at(at, veh, a1, &args, 1);
    check_regs(veh, a1, &args, 1, "X8 first");
    // The frame clock (§36.34.1): the first frame ends here (the clock
    // only: `hw::end_frame` would also fold the cells this block compares
    // whole). Frame 2 starts at stamp 819.
    hw::CLOCK.end_frame();
    assert_eq!(hw::CLOCK.frame(), (819, 1));
    // sub-steps 2, 3: clock 629145, stamp 2457, sequence 4; a2 crosses:
    // d = 1638 stamps = 2.999 s (bin 2.5-3.5), 2 sub-steps, ordinary. On
    // the frame clock: 819 - 0 = 819 stamps, 1 frame.
    hw::on_substep(0.0125);
    hw::on_substep(0.0125);
    call_at(at, veh, a2, &args, 1);
    check_regs(veh, a2, &args, 1, "X8 second");
    // Frame 3 starts at stamp 2457.
    hw::CLOCK.end_frame();
    assert_eq!(hw::CLOCK.frame(), (2457, 2));
    // sub-step 4 (0.01 dt = 167772 quanta): clock 796917, stamp 3112,
    // sequence 5; a1 crosses: d = 655 stamps = 1.199 s (bin 1-1.5),
    // 1 sub-step, ordinary. On the frame clock: 2457 - 819 = 1638 stamps,
    // 1 frame.
    hw::on_substep(0.01);
    call_at(at, veh, a1, &args, 1);
    check_regs(veh, a1, &args, 1, "X8 third");
    // Key (8, 1, 2) in the same sub-step: its first crossing.
    call_at(at, veh, a2, &other, 1);
    check_regs(veh, a2, &other, 1, "X8 other key");
    // The plain stub counts the crossing but records no headway.
    call(veh, a2, &args, 1);
    check_regs(veh, a2, &args, 1, "X8 plain stub");
    // a2 in a junction box (flag bit 10) on key (7, 1, 2): counted in the
    // headway as `in a box`, not keyed (no headway against a1).
    agent2[0x40 / 4] = 0x400;
    call_at(at, veh, a2, &args, 1);
    check_regs(veh, a2, &args, 1, "X8 in a box");
    agent2[0x40 / 4] = 0;
    only(&[(C::Calls, 6), (C::Crossings, 6)], "X8 crossing cells");
    let c = HW_CELLS.take();
    let mut want = [0u32; CELLS];
    want[C_CROSSINGS] = 5;
    want[C_BOX] = 1;
    want[C_FIRST] = 2;
    want[C_HEADWAYS] = 2;
    want[C_BIN + 3] = 1;
    want[C_BIN + 1] = 1;
    want[C_SUM30] = 1638 + 655;
    want[C_STEP + 2] = 1;
    want[C_STEP + 1] = 1;
    want[C_ORD_N30] = 2;
    want[C_ORD_SUM30] = 1638 + 655;
    want[C_KNOWN] = 4;
    // §36.41 item 5: both headways are below 120 s: the wide sub-step
    // classes 2 and 1, and the stood split unknown (the delay count is not
    // armed in this block: no record of the car).
    assert!(!crate::delay_count::live::bound());
    want[hw::C_WSTEP + 2] = 1;
    want[hw::C_WSTEP + 1] = 1;
    want[hw::C_STOOD_N + 2] = 2;
    want[hw::C_STOOD_SUM + 2] = 1638 + 655;
    // The frame clock: both headways below 30 s, one frame between each,
    // ordinary; the sums are the frame-start differences.
    want[hw::C_FR_N30] = 2;
    want[hw::C_FR_SUM30] = 819 + 1638;
    want[hw::C_FR_ORD_N30] = 2;
    want[hw::C_FR_ORD_SUM30] = 819 + 1638;
    want[hw::C_FR_STEP + 1] = 2;
    // §36.51: both keyed headways are of lane 2 and below 30 s; the
    // approach (7, 1) has the same two headways (a2 after a1, a1 after
    // a2), the approach (8, 1) its first crossing only.
    want[hw::C_LANE_X + 2] = 2;
    want[hw::C_LANE_N30 + 2] = 2;
    want[hw::C_AP_HEADWAYS] = 2;
    want[hw::C_AP_N30] = 2;
    want[hw::C_AP_SUM30] = 819 + 1638;
    want[hw::C_AP_STEP + 1] = 2;
    assert_eq!(c, want, "X8 headway cells");
    hw::live().unbind();
    hw::STATS.reset();
    drop(agent2);
}
