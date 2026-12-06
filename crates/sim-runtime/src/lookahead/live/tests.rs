//! x86 round trip of the §36.46 C look-ahead stub (Windows only; run from
//! the sequential live test in `runtime`, because the statics are
//! process-wide). Every block takes the cells right before its call and
//! asserts that every other counter cell is 0.
//!
//! A naked fake call site pushes the six arguments, loads markers into
//! `ebx/esi/edi/ebp` and `ecx = this`, calls the stub, and records `eax`,
//! `ecx`, `edx`, EFLAGS, `xmm0..7`, the stack pointer, the x87 status word
//! before and after, and `st0` (as `f32` and as the full 80 bits). A naked
//! fake `0x730fb0` records `ecx` and its six arguments, writes a chosen
//! index through the last one, loads a chosen 80-bit gap, and leaves
//! markers in `eax`, `ecx`, `edx`, `xmm0..7` and EFLAGS before `ret 0x18`.

use core::sync::atomic::{AtomicU32, Ordering};

use super::super::{
    B_CALLS, B_CLEAR, B_FOUND, B_H_CLEAR, B_H_FOUND, B_IN, B_LEAD, B_NONE, B_OVER, C_BAD, C_CALLS,
    C_INACTIVE, C_OTHER, C_THREAD, CELLS_LIVE, IDENT, KIND_BOX, KIND_LINK, LEAD_BOX, LEAD_LINK,
    LEAD_NO_INDEX, cell, f, scope,
};
use super::{ORIG, bind_kill, stub};

const EBX: u32 = 0x0B0B_0B0B;
const ESI: u32 = 0x0515_1515;
const EDI: u32 = 0x0D1D_1D1D;
const EBP: u32 = 0x0EBE_BEBE;
const EAX_M: u32 = 0x0EAA_0001;
const ECX_M: u32 = 0x0ECC_0002;
const EDX_M: u32 = 0x0EDD_0003;

/// Probe inputs: `[0]` stub, `[1]` `ecx`, `[2..8]` the 6 arguments.
static IN: [AtomicU32; 8] = [const { AtomicU32::new(0) }; 8];
/// Probe outputs (u32 index): 0 eax, 1 ecx, 2 edx, 3 ebx, 4 esi, 5 edi,
/// 6 ebp, 7 eflags, 8 esp before the pushes, 9 esp after the call, 10 x87
/// status before, 11 after, 12 `st0` as f32, 13..15 `st0` as 80 bits,
/// 16..48 xmm0..7.
static R: [AtomicU32; 48] = [const { AtomicU32::new(0) }; 48];
static SAVE_SP: AtomicU32 = AtomicU32::new(0);

/// Fake callee: `[0]` ecx, `[1..7]` the arguments.
static F_SEEN: [AtomicU32; 7] = [const { AtomicU32::new(0) }; 7];
static F_N: AtomicU32 = AtomicU32::new(0);
/// The index the fake writes through its last argument.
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

/// Fake `0x730fb0`: `__thiscall`, 6 stack arguments, `ret 0x18`, result
/// in `st0`; writes `F_POUT` through the last argument; leaves markers in
/// every scratch register and EFLAGS.
#[unsafe(naked)]
unsafe extern "C" fn fake_look() {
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
        "ret 0x18",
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

/// One call through the stub.
fn call(this: u32, args: &[u32; f::ARGS]) {
    IN[0].store(stub(), Ordering::SeqCst);
    IN[1].store(this, Ordering::SeqCst);
    for (d, v) in IN[2..].iter().zip(args) {
        d.store(*v, Ordering::SeqCst);
    }
    // SAFETY: the stub and the fake callee have the `0x730fb0` frame; the
    // probe recovers its own stack.
    unsafe { probe_call() };
}

/// Everything the fake left comes back bit for bit; the arguments and
/// `ecx` reached it; the stack is balanced; the x87 stack is one deeper.
fn check(this: u32, args: &[u32; f::ARGS], what: &str) {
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
        assert_eq!(r(16 + i), x.load(Ordering::SeqCst), "{what}: xmm dword {i}");
    }
    assert_eq!(
        (r(3), r(4), r(5), r(6)),
        (EBX, ESI, EDI, EBP),
        "{what}: callee-saved"
    );
    assert_eq!(r(8), r(9), "{what}: esp balanced (ret 0x18)");
    let top = |sw: u32| (sw >> 11) & 7;
    assert_eq!(
        top(r(11)),
        top(r(10)).wrapping_sub(1) & 7,
        "{what}: one push"
    );
    assert_eq!(st0_80(), gap80(), "{what}: st0 bit for bit");
}

/// Every counter cell except `nonzero` is 0 (cells taken).
fn only(nonzero: &[(usize, u32)], what: &str) {
    let all = CELLS_LIVE.take();
    for (i, v) in all.iter().enumerate() {
        let want = nonzero.iter().find(|(c, _)| *c == i).map_or(0, |(_, n)| *n);
        assert_eq!(*v, want, "{what}: cell {i}");
    }
}

static TEST_KILL: AtomicU32 = AtomicU32::new(0);

/// The whole round trip.
pub(crate) fn round_trip() {
    for (i, x) in F_XMM.iter().enumerate() {
        x.store(0x5D00_0000 | (i as u32 * 0x0101), Ordering::SeqCst);
    }
    // §36.45: the micro step's helped mark of transIdx 77 is clear (a
    // pass-through of another round trip may have set it).
    if let Some(row) = crate::micro_step::TRACK.rows.get(77) {
        for w in row {
            w.store(0, Ordering::SeqCst);
        }
    }
    // veh with G = 3 at +0x2a4 and an agent map at +0x1d0 holding key 9
    // (a box car) and key 10 (a link car); the follower and its entry.
    let mut veh = Box::new([0u32; 0x100]);
    let mut buckets = Box::new([0u32; 5]);
    let mut node9 = Box::new([0u32; 0x80]);
    let mut node10 = Box::new([0u32; 0x80]);
    let mut follower = Box::new([0u32; 0x80]);
    let mut entry = Box::new([0u32; 5]);
    let addr = |p: &[u32]| p.as_ptr() as usize as u32;
    let v = addr(&veh[..]);
    veh[0x2a4 / 4] = 3.0f32.to_bits();
    veh[0x1d4 / 4] = addr(&buckets[..]);
    veh[0x1d8 / 4] = 4;
    buckets[4] = u32::MAX;
    node9[0] = 9;
    node9[(4 + 0x40) / 4] = 1 << 10;
    node10[0] = 10;
    buckets[1] = addr(&node9[..]); // 9 % 4
    buckets[2] = addr(&node10[..]); // 10 % 4
    entry[4] = 77;
    let a = addr(&follower[..]);
    let args = [addr(&entry[..]), a, 0, 5, 1, a + 0x1c0];
    let tid = crate::fast_step::live::current_tid();
    const CAR: u32 = 0x54AB_DF8C;
    ORIG.store(fake_look as *const () as usize as u32, Ordering::SeqCst);
    bind_kill(&TEST_KILL);
    TEST_KILL.store(0, Ordering::SeqCst);
    IDENT.bind(CAR);
    let sc = scope();
    sc.arm();
    sc.observe(v, CAR, tid);
    let n = || F_N.load(Ordering::SeqCst);
    let l = |b| cell(KIND_LINK, b);
    let bx = |b| cell(KIND_BOX, b);

    // L1. Inactive: the original's st0 and registers, only the pass.
    set_gap_f32(12.0);
    F_POUT.store(9, Ordering::SeqCst);
    let _ = CELLS_LIVE.take();
    let n0 = n();
    call(v, &args);
    assert_eq!(n(), n0 + 1);
    check(v, &args, "L1 inactive");
    only(&[(C_INACTIVE, 1)], "L1");

    assert!(sc.begin(v, tid, false));

    // L2. A link follower, no leader: FLT_MAX comes back exactly.
    set_gap_f32(f32::MAX);
    F_POUT.store(u32::MAX, Ordering::SeqCst);
    let _ = CELLS_LIVE.take();
    call(v, &args);
    check(v, &args, "L2 none");
    assert_eq!(f32::from_bits(r(12)), f32::MAX);
    only(&[(C_CALLS, 1), (l(B_CALLS), 1), (l(B_NONE), 1)], "L2");

    // L3. A link follower behind a box car (key 9) at +12 m: clear. Walk:
    // the stub's calls; args[5] = A + 0x1c0; flags 0 → link; 12 finite,
    // >= 0 → clear; entry ti 77 not helped; [A+0x1c0] = 9 (the fake wrote
    // it) → bucket 1 → node9, key 9 → agent flags bit 10 → a box leader.
    set_gap_f32(12.0);
    F_POUT.store(9, Ordering::SeqCst);
    let _ = CELLS_LIVE.take();
    call(v, &args);
    check(v, &args, "L3 clear");
    only(
        &[
            (C_CALLS, 1),
            (l(B_CALLS), 1),
            (l(B_FOUND), 1),
            (l(B_CLEAR), 1),
            (l(B_LEAD + 3 * LEAD_BOX), 1),
        ],
        "L3",
    );

    // L4. A box follower (bit 10) inside the standstill gap behind a link
    // car (key 10): g = -0.1 → -G <= g < 0, depth 0.1 → bin 0.05..0.25.
    follower[0x40 / 4] = 1 << 10;
    set_gap_f32(-0.1);
    F_POUT.store(10, Ordering::SeqCst);
    let _ = CELLS_LIVE.take();
    call(v, &args);
    check(v, &args, "L4 inside");
    only(
        &[
            (C_CALLS, 1),
            (bx(B_CALLS), 1),
            (bx(B_FOUND), 1),
            (bx(B_IN + 1), 1),
            (bx(B_LEAD + 3 * LEAD_LINK), 1),
            (bx(B_LEAD + 3 * LEAD_LINK + 1), 1),
        ],
        "L4",
    );

    // L5. The same, an 80-bit result (pi·10 is not an f32): st0 comes back
    // with all 80 bits; the body saw its f32 rounding (31.4, clear); the
    // index is -1 (no index).
    set_gap_pi10();
    F_POUT.store(u32::MAX, Ordering::SeqCst);
    let _ = CELLS_LIVE.take();
    call(v, &args);
    check(v, &args, "L5 80 bits");
    only(
        &[
            (C_CALLS, 1),
            (bx(B_CALLS), 1),
            (bx(B_FOUND), 1),
            (bx(B_CLEAR), 1),
            (bx(B_LEAD + 3 * LEAD_NO_INDEX), 1),
        ],
        "L5",
    );

    // L6. A helped link follower in an overlap: g = -4.5 < -G = -3, depth
    // 1.5 → bin 1..3; the micro step's row 77 says "helped".
    follower[0x40 / 4] = 0;
    if let Some(row) = crate::micro_step::TRACK.rows.get(77) {
        row[crate::micro_step::T_LANE].store(crate::micro_step::LANE_HELPED, Ordering::SeqCst);
    }
    set_gap_f32(-4.5);
    F_POUT.store(9, Ordering::SeqCst);
    let _ = CELLS_LIVE.take();
    call(v, &args);
    check(v, &args, "L6 overlap");
    only(
        &[
            (C_CALLS, 1),
            (l(B_CALLS), 1),
            (l(B_FOUND), 1),
            (l(B_OVER + 3), 1),
            (l(B_H_FOUND), 1),
            (l(crate::lookahead::B_H_OVER + 3), 1),
            (l(B_LEAD + 3 * LEAD_BOX), 1),
            (l(B_LEAD + 3 * LEAD_BOX + 2), 1),
        ],
        "L6",
    );
    if let Some(row) = crate::micro_step::TRACK.rows.get(77) {
        row[crate::micro_step::T_LANE].store(0, Ordering::SeqCst);
    }
    let _ = (B_H_CLEAR, B_H_FOUND);

    // L7. Not the site's arguments (the last is not A + 0x1c0): bad.
    let mut odd = args;
    odd[5] = a + 0x1c4;
    set_gap_f32(1.0);
    let _ = CELLS_LIVE.take();
    call(v, &odd);
    check(v, &odd, "L7 bad");
    only(&[(C_CALLS, 1), (C_BAD, 1)], "L7");

    // L8. Kill switch, another object, another thread.
    TEST_KILL.store(3, Ordering::SeqCst);
    let _ = CELLS_LIVE.take();
    call(v, &args);
    check(v, &args, "L8 kill");
    only(&[(C_INACTIVE, 1)], "L8 kill");
    TEST_KILL.store(0, Ordering::SeqCst);
    let _ = CELLS_LIVE.take();
    call(v + 0x1000, &args);
    check(v + 0x1000, &args, "L8 other");
    only(&[(C_OTHER, 1)], "L8 other");
    IDENT.main_tid.store(tid ^ 1, Ordering::SeqCst);
    let _ = CELLS_LIVE.take();
    call(v, &args);
    check(v, &args, "L8 thread");
    only(&[(C_THREAD, 1)], "L8 thread");
    IDENT.main_tid.store(tid, Ordering::SeqCst);

    // L9. §36.59 Part 2 armed: a link follower with bit 16 (standing):
    // the stub as in L2 (st0, the registers, the probe's cells), then the
    // class time's binding call: the bit counted, the car (transIdx 77)
    // marked.
    {
        use crate::class_time as ct;
        let cfg = ct::ClassConfig {
            requested: true,
            ..ct::ClassConfig::OFF
        };
        ct::live_state().arm(&cfg, false, true);
        follower[0x40 / 4] = 1 << 16;
        set_gap_f32(f32::MAX);
        F_POUT.store(u32::MAX, Ordering::SeqCst);
        let _ = CELLS_LIVE.take();
        let _ = ct::CELLS_LIVE.take();
        call(v, &args);
        check(v, &args, "L9 forced");
        only(&[(C_CALLS, 1), (l(B_CALLS), 1), (l(B_NONE), 1)], "L9");
        let c = ct::CELLS_LIVE.take();
        assert_eq!(c[ct::C_BIND], 1, "L9: binding calls");
        assert_eq!(
            c[ct::fb_at(1, false, false)],
            1,
            "L9: 16 only, link standing"
        );
        assert_eq!(c[ct::C_FB_MARKED], 1, "L9: marked");
        ct::live_state().unbind();
        ct::STATS.reset();
        follower[0x40 / 4] = 0;
    }

    sc.end(true);
    sc.disarm();
    IDENT.unbind();
    let _ = CELLS_LIVE.take();
    drop((veh, buckets, node9, node10, follower, entry));
}
