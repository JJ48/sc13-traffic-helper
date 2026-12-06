//! x86 round trip of the §36.59 class-time callee (Windows only; run from
//! the sequential live test in `runtime`, because the statics are
//! process-wide), through the delay instrument's stub at `0x733ada` as
//! the game reaches it.
//!
//! A naked fake call site loads `ebx` = a fake entry, `esi` = a fake
//! agent, markers into `edi` / `ebp` / `edx`, `eax` = a marker, `ecx`,
//! pushes the two arguments, calls the stub, and records `eax`, `ebx`,
//! `esi`, `edi`, `ebp`, `edx`, `ecx`, the stack pointer before the pushes
//! and after the call, and the x87 status word. The fake `0x71db30`
//! records `ecx` and its arguments and writes a chosen `v'`.

use core::sync::atomic::{AtomicU32, Ordering};

use super::super::{
    C_SUBSTEPS, CELLS, CELLS_LIVE, Class, ClassConfig, G_REST, Motion, STATE, f, live_state,
    main_at, row_of,
};
use super::{ORIG_MOVE, callee};

const EDI: u32 = 0x0D1D_1D1D;
const EBP: u32 = 0x0EBB_EBB0;
const EDX: u32 = 0x0EDD_0003;
const EAX: u32 = 0x5A5A_5A5A;

/// Probe inputs: `[0]` stub, `[1]` `ecx`, `[2]` `ebx`, `[3]` `esi`,
/// `[4..6]` the arguments.
static IN: [AtomicU32; 6] = [const { AtomicU32::new(0) }; 6];
/// Probe outputs: 0 eax, 1 ebx, 2 esi, 3 edi, 4 ebp, 5 esp before, 6 esp
/// after, 7 x87 status before, 8 after, 9 edx, 10 ecx.
static R: [AtomicU32; 11] = [const { AtomicU32::new(0) }; 11];
static SAVE_SP: AtomicU32 = AtomicU32::new(0);

/// The fake: `[0]` ecx, `[1..3]` the arguments; `F_N` calls; `F_V` the
/// `v'` it writes.
static F_SEEN: [AtomicU32; 3] = [const { AtomicU32::new(0) }; 3];
static F_N: AtomicU32 = AtomicU32::new(0);
static F_V: AtomicU32 = AtomicU32::new(0);

/// A fake agent (0x200 bytes), record, entry and `veh`.
static AGENT: [AtomicU32; 0x80] = [const { AtomicU32::new(0) }; 0x80];
static REC: [AtomicU32; 0x20] = [const { AtomicU32::new(0) }; 0x20];
static ENTRY: [AtomicU32; 8] = [const { AtomicU32::new(0) }; 8];
static VEH: [AtomicU32; 0xc0] = [const { AtomicU32::new(0) }; 0xc0];

#[unsafe(naked)]
unsafe extern "C" fn probe2() {
    core::arch::naked_asm!(
        "push ebp",
        "push ebx",
        "push esi",
        "push edi",
        "mov dword ptr [{sp}], esp",
        "fnstsw ax",
        "movzx eax, ax",
        "mov dword ptr [{r} + 28], eax",
        "mov dword ptr [{r} + 20], esp",
        "push dword ptr [{inp} + 20]",
        "push dword ptr [{inp} + 16]",
        "mov ebx, dword ptr [{inp} + 8]",
        "mov esi, dword ptr [{inp} + 12]",
        "mov edi, {edi}",
        "mov ebp, {ebp}",
        "mov edx, {edx}",
        "mov ecx, dword ptr [{inp} + 4]",
        "mov eax, {eax}",
        "call dword ptr [{inp}]",
        "mov dword ptr [{r} + 40], ecx",
        "mov dword ptr [{r} + 24], esp",
        "mov dword ptr [{r}], eax",
        "mov dword ptr [{r} + 4], ebx",
        "mov dword ptr [{r} + 8], esi",
        "mov dword ptr [{r} + 12], edi",
        "mov dword ptr [{r} + 16], ebp",
        "mov dword ptr [{r} + 36], edx",
        "fnstsw ax",
        "movzx eax, ax",
        "mov dword ptr [{r} + 32], eax",
        "mov esp, dword ptr [{sp}]",
        "pop edi",
        "pop esi",
        "pop ebx",
        "pop ebp",
        "ret",
        sp = sym SAVE_SP,
        r = sym R,
        inp = sym IN,
        edi = const EDI,
        ebp = const EBP,
        edx = const EDX,
        eax = const EAX,
    )
}

/// The fake `0x71db30(A, rec)`: records `ecx` and the arguments, writes
/// `F_V` into `[A+0x15c]`, `ret 8`; keeps `ecx` and `edx` (as the real
/// one).
#[unsafe(naked)]
unsafe extern "C" fn fake_move() {
    core::arch::naked_asm!(
        "mov dword ptr [{seen}], ecx",
        "push ecx",
        "mov eax, dword ptr [esp + 8]",
        "mov dword ptr [{seen} + 4], eax",
        "mov ecx, dword ptr [esp + 12]",
        "mov dword ptr [{seen} + 8], ecx",
        "mov ecx, dword ptr [{v}]",
        "mov dword ptr [eax + {speed}], ecx",
        "inc dword ptr [{cnt}]",
        "pop ecx",
        "mov eax, 0x0BAD0BAD",
        "ret 8",
        seen = sym F_SEEN,
        v = sym F_V,
        cnt = sym F_N,
        speed = const f::V,
    )
}

fn addr<T>(x: &T) -> u32 {
    core::ptr::from_ref(x) as usize as u32
}

fn r(i: usize) -> u32 {
    R[i].load(Ordering::SeqCst)
}

/// Calls `stub` with `ecx`, `ebx` = entry, `esi` = agent and the two
/// arguments; checks the callee-saved registers, `ecx`, the stack and the
/// x87 depth; returns how many times the fake ran.
fn call(stub: u32, ecx: u32, entry: u32, agent: u32, args: [u32; 2], what: &str) -> u32 {
    IN[0].store(stub, Ordering::SeqCst);
    IN[1].store(ecx, Ordering::SeqCst);
    IN[2].store(entry, Ordering::SeqCst);
    IN[3].store(agent, Ordering::SeqCst);
    IN[4].store(args[0], Ordering::SeqCst);
    IN[5].store(args[1], Ordering::SeqCst);
    let n0 = F_N.load(Ordering::SeqCst);
    // SAFETY: the stub and its fake have `0x71db30`'s frame; the probe
    // recovers its own stack.
    unsafe { probe2() };
    assert_eq!(
        (r(1), r(2), r(3), r(4)),
        (entry, agent, EDI, EBP),
        "{what}: callee-saved"
    );
    assert_eq!(r(10), ecx, "{what}: ecx kept");
    assert_eq!(r(5), r(6), "{what}: esp balanced");
    assert_eq!((r(7) >> 11) & 7, (r(8) >> 11) & 7, "{what}: x87 depth");
    F_N.load(Ordering::SeqCst) - n0
}

fn check_fake(ecx: u32, args: [u32; 2], what: &str) {
    assert_eq!(F_SEEN[0].load(Ordering::SeqCst), ecx, "{what}: ecx");
    assert_eq!(F_SEEN[1].load(Ordering::SeqCst), args[0], "{what}: A");
    assert_eq!(F_SEEN[2].load(Ordering::SeqCst), args[1], "{what}: rec");
}

static TEST_KILL: AtomicU32 = AtomicU32::new(0);

fn set_f(arr: &[AtomicU32], off: u32, v: f32) {
    arr[(off / 4) as usize].store(v.to_bits(), Ordering::SeqCst);
}

/// The whole round trip.
pub(crate) fn round_trip() {
    use crate::delay_count::{self as dc, Site, live as dl};
    const CAR: u32 = 0x54AB_DF8C;
    let (a, rec, e, veh) = (addr(&AGENT), addr(&REC), addr(&ENTRY), addr(&VEH));
    ENTRY[4].store(5, Ordering::SeqCst);
    set_f(&VEH, f::VEH_H, 1.0 / 15.0);
    let fm = fake_move as *const () as usize as u32;
    let car = |flags: u32, v: f32| {
        AGENT[(f::FLAGS / 4) as usize].store(flags, Ordering::SeqCst);
        set_f(&AGENT, f::V, v);
        AGENT[(f::LEG / 4) as usize].store(36, Ordering::SeqCst);
    };
    // The delay stub as `MASK_MICRO` leaves it: armed with the records off,
    // inside the cartraffic frame; the class callee behind it.
    let d = dc::live_state();
    dc::IDENT.bind(CAR);
    d.arm_with(false);
    d.observe(veh, CAR, crate::fast_step::live::current_tid());
    dc::STATE.active.store(1, Ordering::SeqCst);
    dl::bind_kill(&TEST_KILL);
    TEST_KILL.store(0, Ordering::SeqCst);
    dl::ORIG[Site::Move as usize].store(fm, Ordering::SeqCst);
    dl::MOVE_BASE.store(fm, Ordering::SeqCst);
    ORIG_MOVE.store(fm, Ordering::SeqCst);
    let prev = dl::set_move_callee(callee());
    assert_eq!(prev, fm);
    let ds = dl::stubs()[Site::Move as usize];
    let ct = live_state();
    let cfg = ClassConfig {
        requested: true,
        ..ClassConfig::OFF
    };

    // C1: armed: the original once with the game's ecx and arguments; the
    // car step in stop+leader / rest / moving; v' as the fake wrote it.
    ct.arm(&cfg, false, false);
    car(0x15, 300.0);
    F_V.store(200.0f32.to_bits(), Ordering::SeqCst);
    assert_eq!(call(ds, veh, e, a, [a, rec], "C1"), 1);
    check_fake(veh, [a, rec], "C1");
    let c = CELLS_LIVE.take();
    let at = main_at(row_of(Class::StopLeader, G_REST), Motion::Moving as usize);
    assert_eq!(c[at], 1, "C1: one moving stop+leader car step");
    assert_eq!(c[C_SUBSTEPS], 1);
    assert_eq!(
        c.iter().filter(|x| **x != 0).count(),
        7,
        "C1: steps, time, distance, the bin (steps, time), the sub-step and its time"
    );
    assert_eq!(c.len(), CELLS);

    // C2: disarmed: the original once, nothing counted.
    ct.disarm();
    assert!(!STATE.on());
    car(0x15, 300.0);
    assert_eq!(call(ds, veh, e, a, [a, rec], "C2"), 1);
    check_fake(veh, [a, rec], "C2");
    assert!(CELLS_LIVE.take().iter().all(|x| *x == 0), "C2: nothing");

    // C3: outside the frame the delay stub goes to MOVE_BASE directly.
    ct.arm(&cfg, false, false);
    dc::STATE.active.store(0, Ordering::SeqCst);
    assert_eq!(call(ds, veh, e, a, [a, rec], "C3"), 1);
    assert!(CELLS_LIVE.take().iter().all(|x| *x == 0), "C3: nothing");

    // C4: the callee alone (as the delay stub calls it): the original
    // once, the car step counted (stop alone, rest, moving).
    car(0x1, 100.0);
    F_V.store(90.0f32.to_bits(), Ordering::SeqCst);
    assert_eq!(call(callee(), veh, e, a, [a, rec], "C4"), 1);
    check_fake(veh, [a, rec], "C4");
    let at = main_at(row_of(Class::StopNeither, G_REST), Motion::Moving as usize);
    assert_eq!(CELLS_LIVE.take()[at], 1, "C4");

    ct.unbind();
    let _ = dl::set_move_callee(prev);
    dc::STATE.active.store(0, Ordering::SeqCst);
    d.unbind();
    dc::IDENT.unbind();
    dc::STATS.reset();
    super::super::STATS.reset();
}
