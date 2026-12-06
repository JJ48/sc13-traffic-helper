//! x86 round trip of the §36.42 micro-step stubs (Windows only; run from
//! the sequential live test in `runtime`, because the statics are
//! process-wide). Each block clears the cells right before its calls and
//! asserts the cells it expects after them.
//!
//! A naked fake call site loads `ebx` = a fake entry, `esi` = a fake
//! agent, markers into `edi` / `ebp` / `edx`, `eax` = a marker, `ecx`,
//! pushes the arguments, calls the stub, and records `eax`, `ebx`, `esi`,
//! `edi`, `ebp`, `edx`, `ecx`, the stack pointer before the pushes and
//! after the call, and the x87 status word. The fake callees record `ecx`,
//! `edx`, `eax` at entry and their arguments, and return a chosen `eax`.

use core::sync::atomic::{AtomicU32, Ordering};

use super::super::{
    C_KIND, C_R2_SEEN, C_R2_WRITTEN, C_SEEN, CELLS_LIVE, Kind, MicroConfig, MicroMode, STATE, T_DS,
    T_VBAR, TRACK, f, handoff, live_state, run,
};
use super::{ORIG_FINAL, ORIG_MOVE, final_stub, move_callee};

const EDI: u32 = 0x0D1D_1D1D;
const EBP: u32 = 0x0EBB_EBB0;
const EDX: u32 = 0x0EDD_0003;
const EAX: u32 = 0x5A5A_5A5A;

/// Probe inputs: `[0]` stub, `[1]` `ecx`, `[2]` `ebx`, `[3]` `esi`,
/// `[4..7]` the arguments.
static IN: [AtomicU32; 8] = [const { AtomicU32::new(0) }; 8];
/// Probe outputs: 0 eax, 1 ebx, 2 esi, 3 edi, 4 ebp, 5 esp before, 6 esp
/// after, 7 x87 status before, 8 after, 9 edx, 10 ecx.
static R: [AtomicU32; 11] = [const { AtomicU32::new(0) }; 11];
static SAVE_SP: AtomicU32 = AtomicU32::new(0);

/// Fakes: `[0]` ecx, `[1..4]` the arguments, `[4]` edx, `[5]` eax at
/// entry; `F_N` calls; `F_RET` the `eax` they return; `F_V` the `v'` the
/// fake speed update writes.
static F_SEEN: [AtomicU32; 6] = [const { AtomicU32::new(0) }; 6];
static F_N: AtomicU32 = AtomicU32::new(0);
static F_RET: AtomicU32 = AtomicU32::new(0);
static F_V: AtomicU32 = AtomicU32::new(0);

/// A fake agent (0x200 bytes), record, entry and `veh`.
static AGENT: [AtomicU32; 0x80] = [const { AtomicU32::new(0) }; 0x80];
static REC: [AtomicU32; 0x20] = [const { AtomicU32::new(0) }; 0x20];
static ENTRY: [AtomicU32; 8] = [const { AtomicU32::new(0) }; 8];
static VEH: [AtomicU32; 0xc0] = [const { AtomicU32::new(0) }; 0xc0];

macro_rules! probe {
    ($name:ident; $drop:literal $(, $off:literal)*) => {
        #[unsafe(naked)]
        unsafe extern "C" fn $name() {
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
                $(concat!("push dword ptr [{inp} + ", $off, "]"),)*
                "mov ebx, dword ptr [{inp} + 8]",
                "mov esi, dword ptr [{inp} + 12]",
                "mov edi, {edi}",
                "mov ebp, {ebp}",
                "mov edx, {edx}",
                "mov ecx, dword ptr [{inp} + 4]",
                "mov eax, {eax}",
                "call dword ptr [{inp}]",
                concat!("lea esp, [esp + ", $drop, "]"),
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
    };
    ($name:ident $(, $off:literal)*) => {
        probe!($name; 0 $(, $off)*);
    };
}

probe!(probe2, "20", "16");
probe!(probe3, "24", "20", "16");
// §36.49: R2 with pass C's frame: `IN[7]` pushed 11 times before the three
// arguments, so that the stub's `[esp+0x38]` on entry (the frame's
// `[esp+0x28]` at `0x73452c`) is `IN[7]`; the probe drops the 44 bytes
// after the call.
probe!(
    probe3ds; 44, "28", "28", "28", "28", "28", "28", "28", "28", "28", "28", "28", "24", "20",
    "16"
);

/// The fake `0x71db30(A, rec)`: writes `F_V` into `[A+0x15c]`, `ret 8`;
/// keeps `ecx` and `edx` (as the real one).
#[unsafe(naked)]
unsafe extern "C" fn fake_move() {
    core::arch::naked_asm!(
        "mov dword ptr [{seen}], ecx",
        "mov dword ptr [{seen} + 16], edx",
        "mov dword ptr [{seen} + 20], eax",
        "push ecx",
        "mov eax, dword ptr [esp + 8]",
        "mov dword ptr [{seen} + 4], eax",
        "mov ecx, dword ptr [esp + 12]",
        "mov dword ptr [{seen} + 8], ecx",
        "mov ecx, dword ptr [{v}]",
        "mov dword ptr [eax + {speed}], ecx",
        "inc dword ptr [{cnt}]",
        "mov eax, dword ptr [{ret}]",
        "pop ecx",
        "ret 8",
        seen = sym F_SEEN,
        cnt = sym F_N,
        ret = sym F_RET,
        v = sym F_V,
        speed = const f::V,
    )
}

/// The fake `0x6c6810(param, link, fromEnd)`, `ret 0xc`: records `ecx`,
/// `edx`, `eax` at entry and the arguments.
#[unsafe(naked)]
unsafe extern "C" fn fake_arc() {
    core::arch::naked_asm!(
        "mov dword ptr [{seen}], ecx",
        "mov dword ptr [{seen} + 16], edx",
        "mov dword ptr [{seen} + 20], eax",
        "mov eax, dword ptr [esp + 4]",
        "mov dword ptr [{seen} + 4], eax",
        "mov eax, dword ptr [esp + 8]",
        "mov dword ptr [{seen} + 8], eax",
        "mov eax, dword ptr [esp + 12]",
        "mov dword ptr [{seen} + 12], eax",
        "inc dword ptr [{cnt}]",
        "mov eax, dword ptr [{ret}]",
        "ret 12",
        seen = sym F_SEEN,
        cnt = sym F_N,
        ret = sym F_RET,
    )
}

/// The fake horizon writer `0x72e2c0(entry, link, dir)`, `ret 0xc`: writes
/// `F_V` into the node agent's `+0x164`, returns `F_RET` and leaves `ecx`
/// / `edx` changed (the stub must return them as it left them).
#[unsafe(naked)]
unsafe extern "C" fn fake_hz() {
    core::arch::naked_asm!(
        "mov dword ptr [{seen}], ecx",
        "mov dword ptr [{seen} + 16], edx",
        "mov dword ptr [{seen} + 20], eax",
        "mov eax, dword ptr [esp + 4]",
        "mov dword ptr [{seen} + 4], eax",
        "mov eax, dword ptr [esp + 8]",
        "mov dword ptr [{seen} + 8], eax",
        "mov eax, dword ptr [esp + 12]",
        "mov dword ptr [{seen} + 12], eax",
        "mov eax, dword ptr [{v}]",
        "mov dword ptr [{node} + 4 + {h}], eax",
        "inc dword ptr [{cnt}]",
        "mov eax, dword ptr [{ret}]",
        "mov ecx, 0x0ECC7777",
        "mov edx, 0x0EDD7777",
        "ret 12",
        seen = sym F_SEEN,
        cnt = sym F_N,
        ret = sym F_RET,
        v = sym F_V,
        node = sym NODE,
        h = const f::H,
    )
}

/// The fake agent-map find `__thiscall(map; out[2], &key)`, `ret 8`:
/// `out = {NODE, 0}`.
#[unsafe(naked)]
unsafe extern "C" fn fake_find() {
    core::arch::naked_asm!(
        "mov eax, dword ptr [esp + 4]",
        "lea ecx, [{node}]",
        "mov dword ptr [eax], ecx",
        "mov dword ptr [eax + 4], 0",
        "mov eax, 1",
        "ret 8",
        node = sym NODE,
    )
}

/// The find's node: key (`transIdx`) at `+0`, the agent at `+4`.
static NODE: [AtomicU32; 0x80] = [const { AtomicU32::new(0) }; 0x80];
/// The map's bucket array (`count + 1` words, the last the sentinel).
static BUCKETS: [AtomicU32; 2] = [const { AtomicU32::new(0) }; 2];
/// The trips object (`[veh+0xc]`, `+0x14` = the record base).
static TRIPS: [AtomicU32; 8] = [const { AtomicU32::new(0) }; 8];

fn addr<T>(x: &T) -> u32 {
    core::ptr::from_ref(x) as usize as u32
}

fn r(i: usize) -> u32 {
    R[i].load(Ordering::SeqCst)
}

/// Calls `stub` with `ecx`, `ebx` = entry, `esi` = agent and `args`;
/// checks the callee-saved registers, the stack, the x87 depth and `ecx`
/// on return; returns how many times a fake ran.
fn call(stub: u32, ecx: u32, entry: u32, agent: u32, args: &[u32], what: &str) -> u32 {
    IN[0].store(stub, Ordering::SeqCst);
    IN[1].store(ecx, Ordering::SeqCst);
    IN[2].store(entry, Ordering::SeqCst);
    IN[3].store(agent, Ordering::SeqCst);
    for (d, v) in IN[4..].iter().zip(args) {
        d.store(*v, Ordering::SeqCst);
    }
    let n0 = F_N.load(Ordering::SeqCst);
    // SAFETY: each stub and its fake have the redirected callee's frame;
    // the probe recovers its own stack.
    unsafe {
        match args.len() {
            2 => probe2(),
            3 => probe3(),
            // §36.49: three arguments and the frame's `ds` (`IN[7]`).
            4 => probe3ds(),
            n => panic!("{n} arguments"),
        }
    }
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

/// The fake's frame on a pass-through / call-through: `ecx`, `edx`, `eax`
/// as the probe set them and the arguments.
fn check_fake(ecx: u32, args: &[u32], what: &str) {
    assert_eq!(
        F_SEEN[0].load(Ordering::SeqCst),
        ecx,
        "{what}: ecx to the original"
    );
    for (i, a) in args.iter().enumerate() {
        assert_eq!(F_SEEN[1 + i].load(Ordering::SeqCst), *a, "{what}: arg {i}");
    }
}

static TEST_KILL: AtomicU32 = AtomicU32::new(0);

fn set_f(arr: &[AtomicU32], off: u32, v: f32) {
    arr[(off / 4) as usize].store(v.to_bits(), Ordering::SeqCst);
}

fn get_f(arr: &[AtomicU32], off: u32) -> f32 {
    f32::from_bits(arr[(off / 4) as usize].load(Ordering::SeqCst))
}

/// The whole round trip.
pub(crate) fn round_trip() {
    let (a, rec, e, veh) = (addr(&AGENT), addr(&REC), addr(&ENTRY), addr(&VEH));
    ENTRY[4].store(5, Ordering::SeqCst);
    set_f(&VEH, f::VEH_H, 1.0 / 15.0);
    set_f(&VEH, f::VEH_G, 3.0);
    let car = |flags: u32, v: f32, gap: f32| {
        AGENT[(f::FLAGS / 4) as usize].store(flags, Ordering::SeqCst);
        set_f(&AGENT, f::V, v);
        set_f(&AGENT, f::GAP, gap);
        set_f(&AGENT, f::ACCEL, 1000.0);
        set_f(&AGENT, f::DECEL, 1800.0);
        set_f(&AGENT, f::INV_D, 1.0 / 1800.0);
        set_f(&AGENT, f::LEN, 4.2);
        set_f(&AGENT, f::LINE, f32::MAX);
        set_f(&AGENT, f::WDIST, f32::MAX);
        set_f(&AGENT, f::WSPEED, f32::MAX);
        set_f(&AGENT, f::STUCK, 5.0);
        set_f(&AGENT, f::STOOD, 0.0);
        AGENT[(f::LEADER / 4) as usize].store(u32::MAX, Ordering::SeqCst);
        set_f(&REC, f::REC_VMAX, 605.0);
        set_f(&REC, f::REC_TRIP, 2.0);
    };
    ORIG_MOVE.store(fake_move as *const () as usize as u32, Ordering::SeqCst);
    ORIG_FINAL.store(fake_arc as *const () as usize as u32, Ordering::SeqCst);
    crate::delay_count::live::bind_kill(&TEST_KILL);
    TEST_KILL.store(0, Ordering::SeqCst);
    let m = live_state();
    let mv = move_callee as *const () as usize as u32;
    let fin = final_stub as *const () as usize as u32;
    F_RET.store(0x1357, Ordering::SeqCst);

    // M1: off: R1 tail-jumps to the original with every register, R2 too.
    m.disarm();
    CELLS_LIVE.reset();
    car(0x11, 300.0, 30.0);
    F_V.store(200.0f32.to_bits(), Ordering::SeqCst);
    assert_eq!(call(mv, veh, e, a, &[a, rec], "M1 R1 off"), 1);
    check_fake(veh, &[a, rec], "M1 R1 off");
    assert_eq!(get_f(&AGENT, f::V), 200.0);
    assert_eq!(
        call(fin, 0x0611_0000, e, a, &[0x3f00_0000, 9, 1], "M1 R2 off"),
        1
    );
    check_fake(0x0611_0000, &[0x3f00_0000, 9, 1], "M1 R2 off");
    assert_eq!(
        F_SEEN[4].load(Ordering::SeqCst),
        EDX,
        "M1: edx to the original"
    );
    assert_eq!(
        F_SEEN[5].load(Ordering::SeqCst),
        EAX,
        "M1: eax to the original"
    );
    assert_eq!(r(0), 0x1357);
    assert_eq!(
        CELLS_LIVE.take().iter().sum::<u32>(),
        0,
        "M1: nothing counted"
    );

    // M2: on, a stop-line car at 300, 30 m: R1 does the small steps (no
    // original), leaves v_move; R2 writes v_final and records v̄.
    m.arm(&MicroConfig {
        mode: MicroMode::On,
        target: 1.0 / 90.0,
        horizon: false,
        start: super::super::StartMode::Off,
        ..MicroConfig::OFF
    });
    car(0x11, 300.0, 30.0);
    let mut i = super::super::Micro::inputs(&super::Raw, veh, a, rec, super::super::Bind::Line, 6);
    i.hold = None;
    let o = run(&i);
    let x = handoff(1.0 / 15.0, &o);
    assert_eq!(call(mv, veh, e, a, &[a, rec], "M2 R1 on"), 0, "no original");
    assert_eq!(get_f(&AGENT, f::V), x.v_move);
    assert_eq!(get_f(&REC, f::REC_TRIP), 2.0 + 1.0 / 15.0);
    let c = CELLS_LIVE.take();
    assert_eq!((c[C_SEEN], c[C_KIND + Kind::Moving as usize]), (1, 1));
    // R2 for another esi: pass-through, nothing.
    assert_eq!(
        call(fin, 0x0611_0000, e, a + 4, &[1, 2, 3], "M2 R2 other"),
        1
    );
    assert_eq!(get_f(&AGENT, f::V), x.v_move);
    // R2 for the car: v_final, v̄ = v_move, then the original with eax,
    // ecx and edx as they came.
    assert_eq!(call(fin, 0x0611_0000, e, a, &[1, 2, 3], "M2 R2"), 1);
    check_fake(0x0611_0000, &[1, 2, 3], "M2 R2");
    assert_eq!(F_SEEN[4].load(Ordering::SeqCst), EDX, "M2: edx kept");
    assert_eq!(F_SEEN[5].load(Ordering::SeqCst), EAX, "M2: eax kept");
    assert_eq!(r(0), 0x1357);
    assert_eq!(get_f(&AGENT, f::V), o.v, "v_final");
    assert_eq!(
        TRACK.rows[5][T_VBAR].load(Ordering::SeqCst),
        x.v_move.to_bits()
    );
    let c = CELLS_LIVE.take();
    assert_eq!((c[C_R2_SEEN], c[C_R2_WRITTEN]), (1, 1));
    assert_eq!(STATE.last_agent.load(Ordering::SeqCst), 0, "consumed");

    // M2b (§36.49): R2 records pass C's frame `ds` (the stub's `[esp+0x38]`
    // on entry) in the row; the original still sees its three arguments
    // and eax / ecx / edx as they came.
    car(0x11, 300.0, 30.0);
    assert_eq!(call(mv, veh, e, a, &[a, rec], "M2b R1"), 0);
    assert_eq!(
        call(
            fin,
            0x0611_0000,
            e,
            a,
            &[1, 2, 3, 12.5f32.to_bits()],
            "M2b R2"
        ),
        1
    );
    check_fake(0x0611_0000, &[1, 2, 3], "M2b R2");
    assert_eq!(F_SEEN[4].load(Ordering::SeqCst), EDX, "M2b: edx kept");
    assert_eq!(F_SEEN[5].load(Ordering::SeqCst), EAX, "M2b: eax kept");
    assert_eq!(
        TRACK.rows[5][T_DS].load(Ordering::SeqCst),
        12.5f32.to_bits(),
        "M2b: the frame ds"
    );
    let _ = CELLS_LIVE.take();

    // M3: on, a free car: R1 tail-jumps to the original; R2 records v̄.
    car(0, 300.0, 0.0);
    F_V.store(366.0f32.to_bits(), Ordering::SeqCst);
    assert_eq!(call(mv, veh, e, a, &[a, rec], "M3 R1 free"), 1);
    check_fake(veh, &[a, rec], "M3 R1 free");
    assert_eq!(call(fin, 0x0611_0000, e, a, &[1, 2, 3], "M3 R2"), 1);
    assert_eq!(
        TRACK.rows[5][T_VBAR].load(Ordering::SeqCst),
        366.0f32.to_bits()
    );
    let c = CELLS_LIVE.take();
    assert_eq!((c[C_SEEN], c[C_R2_SEEN], c[C_R2_WRITTEN]), (1, 1, 0));

    // M4: the kill switch between R1 and R2: R2 passes through, keeps
    // v_move.
    car(0x11, 300.0, 30.0);
    assert_eq!(call(mv, veh, e, a, &[a, rec], "M4 R1"), 0);
    TEST_KILL.store(1, Ordering::SeqCst);
    assert_eq!(call(fin, 0x0611_0000, e, a, &[1, 2, 3], "M4 R2 killed"), 1);
    assert_eq!(F_SEEN[4].load(Ordering::SeqCst), EDX, "M4: edx kept");
    assert_eq!(F_SEEN[5].load(Ordering::SeqCst), EAX, "M4: eax kept");
    assert_eq!(get_f(&AGENT, f::V), x.v_move, "no write after the kill");
    TEST_KILL.store(0, Ordering::SeqCst);
    let _ = CELLS_LIVE.take();

    // M5: count: the original runs inside the body (once), its result is
    // kept, R2 records v̄ and writes nothing.
    m.arm(&MicroConfig {
        mode: MicroMode::Count,
        target: 1.0 / 90.0,
        horizon: false,
        start: super::super::StartMode::Off,
        ..MicroConfig::OFF
    });
    car(0x11, 300.0, 30.0);
    F_V.store(200.0f32.to_bits(), Ordering::SeqCst);
    assert_eq!(call(mv, veh, e, a, &[a, rec], "M5 R1 count"), 1);
    check_fake(veh, &[a, rec], "M5 R1 count");
    assert_eq!(get_f(&AGENT, f::V), 200.0);
    assert_eq!(call(fin, 0x0611_0000, e, a, &[1, 2, 3], "M5 R2"), 1);
    assert_eq!(get_f(&AGENT, f::V), 200.0);
    let c = CELLS_LIVE.take();
    assert_eq!(
        (c[C_R2_SEEN], c[C_R2_WRITTEN], c[super::super::C_DIFF_N]),
        (1, 0, 1)
    );

    // M6: through the delay instrument's stub (both settings together):
    // the callee published with set_move_callee, the delay records on;
    // the delay body sees v_final, `ecx` kept by the delay stub.
    {
        use crate::delay_count::{self as dc, Site, live as dl};
        const CAR: u32 = 0x54AB_DF8C;
        let d = dc::live_state();
        dc::IDENT.bind(CAR);
        d.arm();
        d.observe(veh, CAR, crate::fast_step::live::current_tid());
        dc::STATE.active.store(1, Ordering::SeqCst);
        dl::bind_kill(&TEST_KILL);
        let fm = fake_move as *const () as usize as u32;
        dl::ORIG[Site::Move as usize].store(fm, Ordering::SeqCst);
        dl::MOVE_BASE.store(fm, Ordering::SeqCst);
        let prev = dl::set_move_callee(mv);
        assert_eq!(prev, fm);
        m.arm(&MicroConfig {
            mode: MicroMode::On,
            target: 1.0 / 90.0,
            horizon: false,
            start: super::super::StartMode::Off,
            ..MicroConfig::OFF
        });
        car(0x11, 300.0, 30.0);
        let ds = dl::stubs()[Site::Move as usize];
        assert_eq!(
            call(ds, veh, e, a, &[a, rec], "M6 through the delay stub"),
            0
        );
        assert_eq!(get_f(&AGENT, f::V), x.v_move);
        let dcells = dc::CELLS_LIVE.take();
        assert_eq!(dcells[dc::C_MOVE_BODY], 1, "M6: the delay body ran");
        assert!(
            dc::RECS.open(5) & dc::OPEN_SL != 0,
            "M6: a stop-line streak opened on the helped car"
        );
        assert_eq!(call(fin, 0x0611_0000, e, a, &[1, 2, 3], "M6 R2"), 1);
        assert_eq!(get_f(&AGENT, f::V), o.v);
        // Inactive: the delay stub goes to MOVE_BASE, not to the callee.
        dc::STATE.active.store(0, Ordering::SeqCst);
        F_V.store(222.0f32.to_bits(), Ordering::SeqCst);
        assert_eq!(call(ds, veh, e, a, &[a, rec], "M6 inactive"), 1);
        assert_eq!(get_f(&AGENT, f::V), 222.0);
        let _ = dl::set_move_callee(prev);
        d.unbind();
        dc::IDENT.unbind();
        dc::STATS.reset();
    }
    // M7: the horizon option at 0x735ecc. The writer runs (with `ecx`,
    // `edx`, `eax` and the arguments as they came), then the envelope of
    // the agent found through the find goes over its `+0x164` (on); `eax`
    // / `ecx` / `edx` come back as the writer left them. Pass-throughs:
    // horizon off, the delay frame inactive, the kill switch, a dropped
    // car (`transIdx < 0`).
    {
        use crate::delay_count as dc;
        const CAR: u32 = 0x54AB_DF8C;
        let hz = super::horizon_stub as *const () as usize as u32;
        let node = addr(&NODE);
        let ag = node + 4;
        let ti = 5u32;
        NODE[0].store(ti, Ordering::SeqCst);
        let set_n =
            |off: u32, v: f32| NODE[((4 + off) / 4) as usize].store(v.to_bits(), Ordering::SeqCst);
        set_n(f::V, 300.0);
        set_n(f::ACCEL, 1000.0);
        set_n(f::INV_D, 1.0 / 1800.0);
        set_n(f::LEN, 4.2);
        // veh: the map at +0x1d0 (+4 buckets, +8 count 1), the trips.
        let hf = crate::horizon::FACTS;
        BUCKETS[1].store(0x0BAD_0000, Ordering::SeqCst);
        VEH[((hf.veh_map + hf.map_buckets) / 4) as usize].store(addr(&BUCKETS), Ordering::SeqCst);
        VEH[((hf.veh_map + hf.map_count) / 4) as usize].store(1, Ordering::SeqCst);
        VEH[(hf.veh_trips / 4) as usize].store(addr(&TRIPS), Ordering::SeqCst);
        TRIPS[(hf.trips_base / 4) as usize]
            .store(rec.wrapping_sub(ti * hf.rec_stride), Ordering::SeqCst);
        set_f(&REC, f::REC_VMAX, 605.0);
        super::ORIG_HZ.store(fake_hz as *const () as usize as u32, Ordering::SeqCst);
        super::FIND.store(fake_find as *const () as usize as u32, Ordering::SeqCst);
        dc::IDENT.bind(CAR);
        dc::live_state().arm_with(false);
        dc::live_state().observe(veh, CAR, crate::fast_step::live::current_tid());
        dc::STATE.active.store(1, Ordering::SeqCst);
        crate::delay_count::live::bind_kill(&TEST_KILL);
        m.arm(&MicroConfig {
            mode: MicroMode::On,
            target: 1.0 / 90.0,
            horizon: true,
            start: super::super::StartMode::Off,
            ..MicroConfig::OFF
        });
        let coarse = 40.0f32;
        F_V.store(coarse.to_bits(), Ordering::SeqCst);
        F_RET.store(0x2468, Ordering::SeqCst);
        let call_hz = |what: &str| -> f32 {
            IN[0].store(hz, Ordering::SeqCst);
            IN[1].store(veh, Ordering::SeqCst);
            IN[2].store(e, Ordering::SeqCst);
            IN[3].store(a, Ordering::SeqCst);
            for (d, v) in IN[4..].iter().zip([e, 9, 1]) {
                d.store(v, Ordering::SeqCst);
            }
            let n0 = F_N.load(Ordering::SeqCst);
            // SAFETY: the stub and the fake have `0x72e2c0`'s frame.
            unsafe { probe3() };
            assert_eq!(
                F_N.load(Ordering::SeqCst),
                n0 + 1,
                "{what}: the writer once"
            );
            check_fake(veh, &[e, 9, 1], what);
            assert_eq!(
                F_SEEN[4].load(Ordering::SeqCst),
                EDX,
                "{what}: edx to the writer"
            );
            assert_eq!(
                F_SEEN[5].load(Ordering::SeqCst),
                EAX,
                "{what}: eax to the writer"
            );
            assert_eq!(
                (r(0), r(10), r(9)),
                (0x2468, 0x0ECC_7777, 0x0EDD_7777),
                "{what}: eax / ecx / edx as the writer left them"
            );
            assert_eq!(
                (r(1), r(2), r(3), r(4)),
                (e, a, EDI, EBP),
                "{what}: callee-saved"
            );
            assert_eq!(r(5), r(6), "{what}: esp balanced");
            assert_eq!((r(7) >> 11) & 7, (r(8) >> 11) & 7, "{what}: x87 depth");
            f32::from_bits(NODE[((4 + f::H) / 4) as usize].load(Ordering::SeqCst))
        };
        let _ = CELLS_LIVE.take();
        let mut i =
            super::super::Micro::inputs(&super::Raw, veh, ag, rec, super::super::Bind::Block, 6);
        i.k = 6;
        let env = super::super::envelope(&i);
        assert!(env > coarse);
        assert_eq!(call_hz("M7 on"), env, "the envelope");
        let c = CELLS_LIVE.take();
        assert_eq!(
            (
                c[super::super::C_HZ_CALLS],
                c[super::super::C_HZ_EVAL],
                c[super::super::C_HZ_WRITTEN]
            ),
            (1, 1, 1)
        );
        // A dropped car: the writer's result only.
        ENTRY[4].store(u32::MAX, Ordering::SeqCst);
        assert_eq!(call_hz("M7 dropped"), coarse);
        ENTRY[4].store(ti, Ordering::SeqCst);
        // Pass-throughs (tail jumps): every register reaches the writer.
        STATE.horizon.store(0, Ordering::SeqCst);
        assert_eq!(call_hz("M7 option off"), coarse);
        STATE.horizon.store(1, Ordering::SeqCst);
        dc::STATE.active.store(0, Ordering::SeqCst);
        assert_eq!(call_hz("M7 inactive"), coarse);
        dc::STATE.active.store(1, Ordering::SeqCst);
        TEST_KILL.store(1, Ordering::SeqCst);
        assert_eq!(call_hz("M7 killed"), coarse);
        TEST_KILL.store(0, Ordering::SeqCst);
        let c = CELLS_LIVE.take();
        assert_eq!(
            c[super::super::C_HZ_CALLS],
            0,
            "dropped car and pass-throughs: no body call counted"
        );
        dc::live_state().unbind();
        dc::IDENT.unbind();
        dc::STATS.reset();
    }

    // M8: §36.44 the standing start through the stubs. The leader's row
    // (transIdx 9) as its R1 and R2 leave it in this sub-step: the same
    // leg and lane, a coarse mover at a·h (no record of its own), the
    // generation the body reads (the delay clock's serial).
    for start in [super::super::StartMode::On, super::super::StartMode::Count] {
        use super::super::{C_ST_PIECE, C_ST_SEEN, LANE_K_SHIFT, T_ENTRY, T_GEN, T_LANE, T_LEG};
        let mode = if start == super::super::StartMode::On {
            MicroMode::On
        } else {
            MicroMode::Count
        };
        m.arm(&MicroConfig {
            mode,
            target: 1.0 / 90.0,
            horizon: false,
            start,
            ..MicroConfig::OFF
        });
        car(0x5, 0.0, 0.05);
        AGENT[(f::LEADER / 4) as usize].store(9, Ordering::SeqCst);
        AGENT[(f::LANES / 4) as usize].store(1 << 16, Ordering::SeqCst);
        let serial = crate::delay_count::CLOCK.now().1;
        let row = &TRACK.rows[9];
        row[T_ENTRY].store(e - 20, Ordering::SeqCst);
        row[T_LEG].store(0, Ordering::SeqCst);
        row[T_VBAR].store((1000.0f32 / 15.0).to_bits(), Ordering::SeqCst);
        row[T_GEN].store(serial, Ordering::SeqCst);
        row[T_LANE].store(1, Ordering::SeqCst);
        // What the body computes.
        let x_ = super::super::Micro {
            state: &STATE,
            track: &TRACK,
            holds: &super::super::HOLDS,
            cells: &CELLS_LIVE,
            stats: &super::super::STATS,
            hist: &super::super::HISTORY,
            red: &super::super::RED,
            ub: &super::super::UB,
        };
        let (path, _) = x_
            .leader_path(&super::Raw, a, serial, 6, 1.0 / 15.0)
            .expect("the leader row is fresh");
        let mut i =
            super::super::Micro::inputs(&super::Raw, veh, a, rec, super::super::Bind::Leader, 6);
        i.use_path = true;
        i.path = path;
        i.hold = Some(0.05);
        let o = run(&i);
        assert_eq!(
            o.first_move, 2,
            "car 1 of the worked queue starts at piece 2"
        );
        let hx = handoff(1.0 / 15.0, &o);
        let _ = CELLS_LIVE.take();
        F_V.store(0.0f32.to_bits(), Ordering::SeqCst);
        let n = call(mv, veh, e, a, &[a, rec], "M8 R1 standing");
        let c = CELLS_LIVE.take();
        assert_eq!(
            (c[C_SEEN], c[C_ST_SEEN], c[C_ST_PIECE + 1]),
            (1, 1, 1),
            "{start:?}"
        );
        if start == super::super::StartMode::On {
            assert_eq!(n, 0, "M8 on: no original");
            assert_eq!(get_f(&AGENT, f::V), hx.v_move, "M8: v_move");
            assert!(
                (1.0f32 / 15.0 * hx.v_move - 1.8519).abs() < 6e-4,
                "(b') car 1 travel"
            );
            assert_eq!(get_f(&REC, f::REC_TRIP), 2.0 + 1.0 / 15.0);
            assert_eq!(
                AGENT[(f::FLAGS / 4) as usize].load(Ordering::SeqCst) & 5,
                0,
                "free at the end"
            );
            assert_eq!(
                AGENT[(f::LEADER / 4) as usize].load(Ordering::SeqCst),
                u32::MAX
            );
            assert_eq!(call(fin, 0x0611_0000, e, a, &[1, 2, 3], "M8 R2"), 1);
            assert_eq!(F_SEEN[4].load(Ordering::SeqCst), EDX, "M8: edx kept");
            assert_eq!(F_SEEN[5].load(Ordering::SeqCst), EAX, "M8: eax kept");
            assert_eq!(get_f(&AGENT, f::V), o.v, "M8: v_final");
            assert!((o.v - 55.56).abs() < 6e-3);
            assert_eq!(
                TRACK.rows[5][T_VBAR].load(Ordering::SeqCst),
                hx.v_move.to_bits()
            );
        } else {
            assert_eq!(n, 1, "M8 count: the original runs");
            check_fake(veh, &[a, rec], "M8 count");
            assert_eq!(get_f(&AGENT, f::V), 0.0, "the game's v'");
            assert_eq!(AGENT[(f::FLAGS / 4) as usize].load(Ordering::SeqCst), 5);
            assert_eq!(call(fin, 0x0611_0000, e, a, &[1, 2, 3], "M8 R2 count"), 1);
            assert_eq!(get_f(&AGENT, f::V), 0.0, "count: R2 writes nothing");
        }
        // Its own record for the car behind, either way.
        let lw = TRACK.rows[5][T_LANE].load(Ordering::SeqCst);
        assert_eq!((lw >> LANE_K_SHIFT) & 0xFF, 6, "{start:?}: own record");
        assert_eq!(TRACK.rows[5][T_GEN].load(Ordering::SeqCst), serial);
        let _ = CELLS_LIVE.take();
    }

    // M9 (§36.50): the history through the stubs. A helped stop-line car
    // (no original) gets the stop-line bit, a free car (the tail jump to
    // the original, every register as M3) the constant-speed bit; the
    // crossing reads the row into the cells of its class and clears it.
    {
        use super::super::HISTORY;
        use super::super::history::{
            G_ONE, HB_FREE, HB_LINE, HW_WORD, K_N, PER_CLASS, X_READ, X_STEPS,
        };
        m.arm(&MicroConfig {
            mode: MicroMode::On,
            target: 1.0 / 90.0,
            history: true,
            ..MicroConfig::OFF
        });
        car(0x11, 300.0, 30.0);
        assert_eq!(call(mv, veh, e, a, &[a, rec], "M9 R1 line"), 0);
        assert_eq!(call(fin, 0x0611_0000, e, a, &[1, 2, 3], "M9 R2"), 1);
        assert_eq!(HISTORY.rows[5][HW_WORD].load(Ordering::SeqCst), HB_LINE);
        car(0, 300.0, 0.0);
        set_f(&AGENT, super::super::predict::p::TGT, 300.0);
        set_f(&AGENT, super::super::predict::p::BRAKE, 120.0);
        F_V.store(300.0f32.to_bits(), Ordering::SeqCst);
        assert_eq!(call(mv, veh, e, a, &[a, rec], "M9 R1 free"), 1);
        check_fake(veh, &[a, rec], "M9 R1 free");
        assert_eq!(call(fin, 0x0611_0000, e, a, &[1, 2, 3], "M9 R2 free"), 1);
        assert_eq!(
            HISTORY.rows[5][HW_WORD].load(Ordering::SeqCst),
            HB_LINE | HB_FREE
        );
        assert_eq!(HISTORY.get(X_STEPS), 2);
        m.hist_crossing(
            a,
            0,
            Some(crate::crossing::headway::Follow {
                agent: a,
                d: 100,
                df: 100,
                nf: 2,
                prev_s: 1,
                now_s: 2,
            }),
            &|_, _| None,
        );
        assert_eq!(HISTORY.get(X_READ), 1);
        assert_eq!(
            HISTORY.get(PER_CLASS + K_N + G_ONE),
            1,
            "2 frames, one miss"
        );
        assert_eq!(HISTORY.rows[5][HW_WORD].load(Ordering::SeqCst), 0);
        HISTORY.clear();
        let _ = CELLS_LIVE.take();
    }

    // M10 (§36.56): the arc stub of `unblock`.
    arc_round_trip();

    m.disarm();
    let _ = CELLS_LIVE.take();
    super::super::STATS.reset();
    STATE.history.store(0, Ordering::SeqCst);
}

// ---------------------------------------------------------------------------
// §36.56: the arc stub (`0x72c205` / `0x72c259` / `0x72c28b`).

/// exitClear's frame at the arc call: 24 words copied to the probe's `esp`
/// before its three pushes, so the stub's `[esp+X]` is word `(X - 0x10) /
/// 4` (occ 5, cursor 7, room 11, needed 13, arc_end 14, A 21).
static ARC_FRAME: [AtomicU32; 24] = [const { AtomicU32::new(0) }; 24];
/// `[0]` stub, `[1]` `ecx`, `[2]` `ebp` (B*), `[3..6]` pos, link, end.
static ARC_IN: [AtomicU32; 6] = [const { AtomicU32::new(0) }; 6];
/// 1 ebx, 2 esi, 3 edi, 4 ebp, 5 esp before the pushes, 6 esp after, 7
/// x87 status before, 8 after, 9 st0 (`f32`), 10 st1 (`f32`).
static ARC_R: [AtomicU32; 11] = [const { AtomicU32::new(0) }; 11];
/// The value the probe keeps on the x87 stack under the call (st1 after).
static ARC_MARK: AtomicU32 = AtomicU32::new(0);
/// The arc the fake returns in `st0` (`f32` bits).
static ARC_V: AtomicU32 = AtomicU32::new(0);
/// B*'s agent (`+0x170` read by the stub) and the entry the cursor points
/// after (`[cursor-4]` = its `transIdx`).
static ARC_B: [AtomicU32; 0x80] = [const { AtomicU32::new(0) }; 0x80];
static ARC_E: [AtomicU32; 8] = [const { AtomicU32::new(0) }; 8];

const EBX_M: u32 = 0x0EBB_0001;
const ESI_M: u32 = 0x0E51_0002;

/// The arc call's site: the frame, a value on the x87 stack, the three
/// arguments, `ebx` / `esi` / `edi` / `ebp` markers (`ebp` = B*), `ecx` =
/// the geometry; records the registers, the stack, the x87 status word
/// and the two x87 values after the call.
#[unsafe(naked)]
unsafe extern "C" fn probe_arc() {
    core::arch::naked_asm!(
        "push ebp",
        "push ebx",
        "push esi",
        "push edi",
        "mov dword ptr [{sp}], esp",
        "fld dword ptr [{mark}]",
        "sub esp, 0x60",
        "mov edi, esp",
        "lea esi, [{frame}]",
        "mov ecx, 24",
        "cld",
        "rep movsd",
        "mov dword ptr [{r} + 20], esp",
        "fnstsw ax",
        "movzx eax, ax",
        "mov dword ptr [{r} + 28], eax",
        "push dword ptr [{inp} + 20]",
        "push dword ptr [{inp} + 16]",
        "push dword ptr [{inp} + 12]",
        "mov ebx, {ebx_m}",
        "mov esi, {esi_m}",
        "mov edi, {edi}",
        "mov ebp, dword ptr [{inp} + 8]",
        "mov ecx, dword ptr [{inp} + 4]",
        "mov eax, {eax}",
        "mov edx, {edx}",
        "call dword ptr [{inp}]",
        "mov dword ptr [{r} + 24], esp",
        "mov dword ptr [{r} + 4], ebx",
        "mov dword ptr [{r} + 8], esi",
        "mov dword ptr [{r} + 12], edi",
        "mov dword ptr [{r} + 16], ebp",
        "fnstsw ax",
        "movzx eax, ax",
        "mov dword ptr [{r} + 32], eax",
        "fstp dword ptr [{r} + 36]",
        "fstp dword ptr [{r} + 40]",
        "mov esp, dword ptr [{sp}]",
        "pop edi",
        "pop esi",
        "pop ebx",
        "pop ebp",
        "ret",
        sp = sym SAVE_SP,
        r = sym ARC_R,
        inp = sym ARC_IN,
        frame = sym ARC_FRAME,
        mark = sym ARC_MARK,
        ebx_m = const EBX_M,
        esi_m = const ESI_M,
        edi = const EDI,
        eax = const EAX,
        edx = const EDX,
    )
}

/// The fake `0x6c6810(pos, link, end)`, `ret 0xc`: records `ecx` and the
/// arguments, returns `ARC_V` in `st0`, clobbers `eax` / `ecx` / `edx`.
#[unsafe(naked)]
unsafe extern "C" fn fake_arc_st0() {
    core::arch::naked_asm!(
        "mov dword ptr [{seen}], ecx",
        "mov eax, dword ptr [esp + 4]",
        "mov dword ptr [{seen} + 4], eax",
        "mov eax, dword ptr [esp + 8]",
        "mov dword ptr [{seen} + 8], eax",
        "mov eax, dword ptr [esp + 12]",
        "mov dword ptr [{seen} + 12], eax",
        "inc dword ptr [{cnt}]",
        "fld dword ptr [{v}]",
        "mov eax, 0x0BAD0EAA",
        "mov ecx, 0x0BAD0ECC",
        "mov edx, 0x0BAD0EDD",
        "ret 12",
        seen = sym F_SEEN,
        cnt = sym F_N,
        v = sym ARC_V,
    )
}

fn ar(i: usize) -> u32 {
    ARC_R[i].load(Ordering::SeqCst)
}

/// One arc call through the stub; checks the callee-saved registers, the
/// stack, `st0` / `st1` and the x87 TOP; returns the status word after.
fn arc_call(what: &str) -> u32 {
    let n0 = F_N.load(Ordering::SeqCst);
    // SAFETY: the stub has 0x6c6810's frame here; the probe recovers its
    // own stack.
    unsafe { probe_arc() };
    assert_eq!(
        F_N.load(Ordering::SeqCst),
        n0 + 1,
        "{what}: the original once"
    );
    check_fake(
        ARC_IN[1].load(Ordering::SeqCst),
        &[
            ARC_IN[3].load(Ordering::SeqCst),
            ARC_IN[4].load(Ordering::SeqCst),
            ARC_IN[5].load(Ordering::SeqCst),
        ],
        what,
    );
    assert_eq!(
        (ar(1), ar(2), ar(3), ar(4)),
        (EBX_M, ESI_M, EDI, ARC_IN[2].load(Ordering::SeqCst)),
        "{what}: callee-saved"
    );
    assert_eq!(ar(5), ar(6), "{what}: esp back (ret 0xc)");
    assert_eq!(ar(9), ARC_V.load(Ordering::SeqCst), "{what}: st0 untouched");
    assert_eq!(
        ar(10),
        ARC_MARK.load(Ordering::SeqCst),
        "{what}: st1 untouched"
    );
    assert_eq!(
        (ar(8) >> 11) & 7,
        ((ar(7) >> 11) & 7).wrapping_sub(1) & 7,
        "{what}: x87 TOP one below (the callee's push)"
    );
    ar(8)
}

/// M10 (§36.56): the arc stub. With the walk flag clear a tail jump (the
/// slot untouched); with it set the call through and the slot written
/// (B* = ebp, A = [esp+0x64], cursor, id, occ, room, needed, arc_end,
/// +0x170 and st0 as 80 bits), st0 and the x87 stack bit for bit, the
/// status word as on the pass-through but for C1; another thread: the
/// call through, the slot untouched.
fn arc_round_trip() {
    use super::super::{UB, unblock::f80_to_f64};
    use super::{ORIG_ARC, arc_stub};
    ORIG_ARC.store(fake_arc_st0 as *const () as usize as u32, Ordering::SeqCst);
    let ident = &crate::delay_count::IDENT;
    let tid0 = ident.main_tid.load(Ordering::SeqCst);
    ident
        .main_tid
        .store(crate::fast_step::live::current_tid(), Ordering::SeqCst);
    let b = addr(&ARC_B);
    let cursor = addr(&ARC_E) + 0x14;
    ARC_E[4].store(77, Ordering::SeqCst);
    ARC_B[0x170 / 4].store(2.5f32.to_bits(), Ordering::SeqCst);
    let words: [(usize, u32); 7] = [
        (5, 0.0f32.to_bits()),
        (7, cursor),
        (11, 30.0f32.to_bits()),
        (13, 9.0f32.to_bits()),
        (14, 52.0f32.to_bits()),
        (19, 0x0073_0056),
        (21, 0x0A11_CE00),
    ];
    for (i, v) in words {
        ARC_FRAME[i].store(v, Ordering::SeqCst);
    }
    ARC_IN[0].store(arc_stub as *const () as usize as u32, Ordering::SeqCst);
    ARC_IN[1].store(0x0611_0000, Ordering::SeqCst);
    ARC_IN[2].store(b, Ordering::SeqCst);
    ARC_IN[3].store(0.375f32.to_bits(), Ordering::SeqCst);
    ARC_IN[4].store(7, Ordering::SeqCst);
    ARC_IN[5].store(1, Ordering::SeqCst);
    ARC_MARK.store(7.25f32.to_bits(), Ordering::SeqCst);
    ARC_V.store(44.75f32.to_bits(), Ordering::SeqCst);
    let c = &UB.call;

    // Flag clear: a tail jump, nothing written.
    UB.arm(true);
    c.bstar.store(0x5EED, Ordering::SeqCst);
    let sw0 = arc_call("M10 flag clear");
    assert_eq!(
        (c.set.load(Ordering::SeqCst), c.bstar.load(Ordering::SeqCst)),
        (0, 0x5EED),
        "M10: nothing written"
    );

    // Flag set: the slot.
    c.in_walk.store(1, Ordering::SeqCst);
    let sw1 = arc_call("M10 flag set");
    assert_eq!(sw1 & !0x0200, sw0 & !0x0200, "M10: status word but C1");
    let g = |w: &AtomicU32| w.load(Ordering::SeqCst);
    assert_eq!(g(&c.set), 1);
    assert_eq!(
        (g(&c.bstar), g(&c.agent), g(&c.cursor), g(&c.bid)),
        (b, 0x0A11_CE00, cursor, 77)
    );
    assert_eq!(
        (
            f32::from_bits(g(&c.occ)),
            f32::from_bits(g(&c.room)),
            f32::from_bits(g(&c.needed)),
            f32::from_bits(g(&c.arc_end)),
            f32::from_bits(g(&c.rear)),
        ),
        (0.0, 30.0, 9.0, 52.0, 2.5)
    );
    let lo = u64::from(g(&c.arc[0])) | u64::from(g(&c.arc[1])) << 32;
    let hi = (g(&c.arc[2]) & 0xFFFF) as u16;
    assert_eq!(f80_to_f64(lo, hi), Some(44.75), "M10: st0 as 80 bits");
    // The post body: refused behind B* (room 30 - (52 - 44.75) - 2.5 -
    // 0.001 = 20.249 is above needed 9: the record contradicts the
    // refusal, not stored).
    UB.walk_post(0x0A11_CE00, 0, 5);
    let w = UB.take();
    assert_eq!(
        (
            w[super::super::unblock::W_BSTAR],
            w[super::super::unblock::W_BAD_ROOM]
        ),
        (1, 1)
    );
    // Room 12: stored.
    ARC_FRAME[11].store(12.0f32.to_bits(), Ordering::SeqCst);
    UB.walk_pre();
    let _ = arc_call("M10 flag set, room 12");
    UB.walk_post(0x0A11_CE00, 0, 5);
    let r = UB.find(0x0A11_CE00, 5).expect("M10: stored");
    assert_eq!((r.bstar, r.bid, r.bentry), (b, 77, cursor - 0x14));
    let _ = UB.take();

    // Another thread: the call through, nothing written.
    ident.main_tid.store(
        crate::fast_step::live::current_tid() ^ 0x40,
        Ordering::SeqCst,
    );
    c.in_walk.store(1, Ordering::SeqCst);
    c.set.store(0, Ordering::SeqCst);
    c.bstar.store(0x5EED, Ordering::SeqCst);
    let _ = arc_call("M10 another thread");
    assert_eq!(
        (c.set.load(Ordering::SeqCst), c.bstar.load(Ordering::SeqCst)),
        (0, 0x5EED),
        "M10 another thread: nothing written"
    );
    c.in_walk.store(0, Ordering::SeqCst);
    ident.main_tid.store(tid0, Ordering::SeqCst);
    UB.arm(false);
}
