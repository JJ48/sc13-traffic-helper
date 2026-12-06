//! x86 round trip of the §36.41 delay-count stubs (Windows only; run from
//! the sequential live test in `runtime`, because the statics are
//! process-wide). Every block takes the cells right before its calls and
//! asserts the cells it expects after them (deltas only).
//!
//! A naked fake call site (`probe0` / `probe2` / `probe4` / `probe5` /
//! `probe7` for the argument counts) loads `ebx` = a fake entry, `esi` = a
//! fake agent, markers into `edi` / `ebp` / `edx`, `ecx = this`, pushes
//! the arguments, calls the stub, and records `eax`, `ebx`, `esi`, `edi`,
//! `ebp`, `edx`, the stack pointer before the pushes and after the call,
//! and the x87 status word. Naked fakes of the callees record `ecx`, `edx`
//! and their arguments, return a chosen `eax` and leave `ecx` changed;
//! like the real `0x71f7f0` they do not write `edx` (SPEC_COUNT §0 fact 1:
//! the caller keeps the flags word in `edx` across the call), so `edx`
//! after the stub must be the caller's on every path. The fake speed
//! update also writes the chosen `v'` into the agent.

use core::sync::atomic::{AtomicU32, Ordering};

use super::super::{
    C_HINT, C_INACTIVE, C_LAG_KIND, C_MOVE_BODY, C_MOVED, C_OTHER_THIS, C_REG_NOT_ARG, C_REL,
    C_REL_PATH, C_SUBSTEPS, C_THREAD, CELLS, CELLS_LIVE, CUR, FACTS, IDENT, Kind, LAG_BINS,
    OPEN_REL, Path, RECS, SITES, STATE, Site, live_state,
};
use super::{ORIG, bind_kill, stubs};

const EDI: u32 = 0x0D1D_1D1D;
const EBP: u32 = 0x0EBB_EBB0;
const EDX: u32 = 0x0EDD_0003;
const ECX_F: u32 = 0x0ECC_0F0F;

/// Probe inputs: `[0]` stub, `[1]` `ecx`, `[2]` `ebx` (entry), `[3]`
/// `esi` (agent), `[4..11]` the arguments (first argument first).
static IN: [AtomicU32; 14] = [const { AtomicU32::new(0) }; 14];
/// Probe outputs: 0 eax, 1 ebx, 2 esi, 3 edi, 4 ebp, 5 esp before, 6 esp
/// after, 7 x87 status before, 8 after, 9 edx, 10 ecx.
static R: [AtomicU32; 11] = [const { AtomicU32::new(0) }; 11];
static SAVE_SP: AtomicU32 = AtomicU32::new(0);

/// Fakes: `[0]` ecx, `[1..8]` the arguments; `F_EDX` the `edx` they got;
/// `F_N` calls; `F_RET` the `eax` they return; `F_V` the `v'` the fake
/// speed update writes.
static F_SEEN: [AtomicU32; 8] = [const { AtomicU32::new(0) }; 8];
static F_EDX: AtomicU32 = AtomicU32::new(0);
static F_N: AtomicU32 = AtomicU32::new(0);
static F_RET: AtomicU32 = AtomicU32::new(0);
static F_V: AtomicU32 = AtomicU32::new(0);
/// The fake exitClear returns `F_RET` on its first call and `F_RET2` on
/// the next (the dry call).
static F_RET2: AtomicU32 = AtomicU32::new(0);

/// A fake agent (0x200 bytes) and two fake entries.
static AGENT: [AtomicU32; 0x80] = [const { AtomicU32::new(0) }; 0x80];
static ENTRY: [AtomicU32; 8] = [const { AtomicU32::new(0) }; 8];
static ENTRY2: [AtomicU32; 8] = [const { AtomicU32::new(0) }; 8];
/// A fake `rec` (`0x71db30`'s second argument, 0x5c bytes): §36.47 A
/// reads its top speed `[rec+0x54]` on the lean path and in the body.
static REC: [AtomicU32; 0x20] = [const { AtomicU32::new(0) }; 0x20];
/// A fake box car (0x200 bytes) for the box loop.
static BOXCAR: [AtomicU32; 0x80] = [const { AtomicU32::new(0) }; 0x80];

macro_rules! probe {
    ($name:ident $(, $off:literal)*) => {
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
                "mov eax, 0x5A5A5A5A",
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
            )
        }
    };
}

// The arguments are `IN[4..]` (byte 16 on), pushed last argument first.
probe!(probe0);
probe!(probe2, "20", "16");
probe!(probe4, "28", "24", "20", "16");
probe!(probe5, "32", "28", "24", "20", "16");
probe!(probe7, "40", "36", "32", "28", "24", "20", "16");
probe!(probe6, "36", "32", "28", "24", "20", "16");
probe!(probe8, "44", "40", "36", "32", "28", "24", "20", "16");

/// The box-loop call site `0x72bf2f`: a caller frame with the exit lane at
/// `[esp+0x28]` (`IN[10]`) and the from-link at `[esp+0x1c]` (`IN[11]`),
/// `edi` = `IN[12]` (our exit link), `ebp` = `IN[13]` (the box car), `ebx`
/// = `IN[2]` (`&e_B[+0x10]`), `esi` = `IN[3]` (veh), 3 arguments.
#[unsafe(naked)]
unsafe extern "C" fn probe_lane() {
    core::arch::naked_asm!(
        "push ebp",
        "push ebx",
        "push esi",
        "push edi",
        "mov dword ptr [{sp}], esp",
        "fnstsw ax",
        "movzx eax, ax",
        "mov dword ptr [{r} + 28], eax",
        "sub esp, 0x40",
        "mov eax, dword ptr [{inp} + 40]",
        "mov dword ptr [esp + 0x28], eax",
        "mov eax, dword ptr [{inp} + 44]",
        "mov dword ptr [esp + 0x1c], eax",
        "mov dword ptr [{r} + 20], esp",
        "push dword ptr [{inp} + 24]",
        "push dword ptr [{inp} + 20]",
        "push dword ptr [{inp} + 16]",
        "mov ebx, dword ptr [{inp} + 8]",
        "mov esi, dword ptr [{inp} + 12]",
        "mov edi, dword ptr [{inp} + 48]",
        "mov ebp, dword ptr [{inp} + 52]",
        "mov edx, {edx}",
        "mov ecx, dword ptr [{inp} + 4]",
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
        edx = const EDX,
    )
}

macro_rules! fake {
    ($name:ident, $n:literal $(, $off:literal)*) => {
        /// A fake callee with `$n` stack arguments (`ret 4n`); `edx` kept.
        #[unsafe(naked)]
        unsafe extern "C" fn $name() {
            core::arch::naked_asm!(
                "mov dword ptr [{seen}], ecx",
                "mov dword ptr [{fedx}], edx",
                $(
                    concat!("mov eax, dword ptr [esp + ", $off, "]"),
                    concat!("mov dword ptr [{seen} + ", $off, "], eax"),
                )*
                "inc dword ptr [{cnt}]",
                "mov eax, dword ptr [{ret}]",
                "mov ecx, {ecx_f}",
                "ret {pop}",
                seen = sym F_SEEN,
                fedx = sym F_EDX,
                cnt = sym F_N,
                ret = sym F_RET,
                pop = const 4 * $n,
                ecx_f = const ECX_F,
            )
        }
    };
}

// Argument `i` is at `[esp + 4 + 4i]` and goes to `F_SEEN[1 + i]` (the
// same byte offset).
fake!(fake0, 0);
fake!(fake2, 2, "4", "8");
fake!(fake4, 4, "4", "8", "12", "16");
fake!(fake5, 5, "4", "8", "12", "16", "20");
fake!(fake7, 7, "4", "8", "12", "16", "20", "24", "28");
fake!(fake3, 3, "4", "8", "12");
fake!(fake6, 6, "4", "8", "12", "16", "20", "24");
// `F_SEEN` holds 8 words: the 8th argument of the box entry is not
// recorded.
fake!(fake8, 8, "4", "8", "12", "16", "20", "24", "28");

/// The fake exitClear (4 arguments, `ret 0x10`): `F_RET` on the first
/// call, then `F_RET2` (it moves `F_RET2` into `F_RET`).
#[unsafe(naked)]
unsafe extern "C" fn fake_exit() {
    core::arch::naked_asm!(
        "mov dword ptr [{seen}], ecx",
        "mov dword ptr [{fedx}], edx",
        "mov eax, dword ptr [esp + 4]",
        "mov dword ptr [{seen} + 4], eax",
        "mov eax, dword ptr [esp + 8]",
        "mov dword ptr [{seen} + 8], eax",
        "mov eax, dword ptr [esp + 12]",
        "mov dword ptr [{seen} + 12], eax",
        "mov eax, dword ptr [esp + 16]",
        "mov dword ptr [{seen} + 16], eax",
        "inc dword ptr [{cnt}]",
        "mov eax, dword ptr [{ret}]",
        "mov ecx, dword ptr [{ret2}]",
        "mov dword ptr [{ret}], ecx",
        "mov ecx, {ecx_f}",
        "ret 16",
        seen = sym F_SEEN,
        fedx = sym F_EDX,
        cnt = sym F_N,
        ret = sym F_RET,
        ret2 = sym F_RET2,
        ecx_f = const ECX_F,
    )
}

/// §36.56: what the fake exitClear with an arc record saw: the walk flag
/// `in_walk` at each of its calls (`UB_SEEN[n]`, `n` = its call count since
/// `UB_N` was cleared).
static UB_SEEN: [AtomicU32; 4] = [const { AtomicU32::new(0) }; 4];
static UB_N: AtomicU32 = AtomicU32::new(0);
/// The arc it returns (as `f32`, stored as 80 bits like the arc stub).
static UB_ARC: AtomicU32 = AtomicU32::new(0);

/// §36.56: a fake exitClear (4 arguments, `ret 0x10`; `ecx` and the
/// arguments untouched for [`fake_exit`], `edx` changed) that, while the
/// walk flag is set, writes the "this call" slot as the arc stub would after
/// its call through (`set += 1`, A = its argument 2, B* and the frame
/// words from `UB_FRAME`, the arc as 80 bits); then as [`fake_exit`].
#[unsafe(naked)]
unsafe extern "C" fn fake_exit_ub() {
    core::arch::naked_asm!(
        "mov eax, dword ptr [{ub} + {inw}]",
        "mov edx, dword ptr [{n}]",
        "and edx, 3",
        "mov dword ptr [{seen_ub} + 4*edx], eax",
        "inc dword ptr [{n}]",
        "test eax, eax",
        "jz 2f",
        "inc dword ptr [{ub} + {set}]",
        "mov eax, dword ptr [esp + 8]",
        "mov dword ptr [{ub} + {agent}], eax",
        "mov eax, dword ptr [{fr}]",
        "mov dword ptr [{ub} + {bstar}], eax",
        "mov eax, dword ptr [{fr} + 4]",
        "mov dword ptr [{ub} + {cursor}], eax",
        "mov eax, dword ptr [{fr} + 8]",
        "mov dword ptr [{ub} + {bid}], eax",
        "mov eax, dword ptr [{fr} + 12]",
        "mov dword ptr [{ub} + {occ}], eax",
        "mov eax, dword ptr [{fr} + 16]",
        "mov dword ptr [{ub} + {room}], eax",
        "mov eax, dword ptr [{fr} + 20]",
        "mov dword ptr [{ub} + {needed}], eax",
        "mov eax, dword ptr [{fr} + 24]",
        "mov dword ptr [{ub} + {arc_end}], eax",
        "mov eax, dword ptr [{fr} + 28]",
        "mov dword ptr [{ub} + {rear}], eax",
        "fld dword ptr [{arcv}]",
        "fstp tbyte ptr [{ub} + {arc}]",
        "2:",
        "jmp {exit}",
        ub = sym crate::micro_step::UB,
        n = sym UB_N,
        seen_ub = sym UB_SEEN,
        fr = sym UB_FRAME,
        arcv = sym UB_ARC,
        exit = sym fake_exit,
        inw = const UB_OFF[0],
        set = const UB_OFF[1],
        agent = const UB_OFF[2],
        bstar = const UB_OFF[3],
        cursor = const UB_OFF[4],
        bid = const UB_OFF[5],
        occ = const UB_OFF[6],
        room = const UB_OFF[7],
        needed = const UB_OFF[8],
        arc_end = const UB_OFF[9],
        rear = const UB_OFF[10],
        arc = const UB_OFF[11],
    )
}

/// §36.56: B*, cursor, id, occ, room, needed, arc_end, rear (the words
/// the fake writes into the slot).
static UB_FRAME: [AtomicU32; 8] = [const { AtomicU32::new(0) }; 8];

/// §36.56: the offsets of the "this call" slot's words in
/// `micro_step::unblock::Walk`.
const UB_OFF: [usize; 12] = {
    use crate::micro_step::unblock::{Call, Walk};
    use core::mem::offset_of;
    let c = offset_of!(Walk, call);
    [
        c + offset_of!(Call, in_walk),
        c + offset_of!(Call, set),
        c + offset_of!(Call, agent),
        c + offset_of!(Call, bstar),
        c + offset_of!(Call, cursor),
        c + offset_of!(Call, bid),
        c + offset_of!(Call, occ),
        c + offset_of!(Call, room),
        c + offset_of!(Call, needed),
        c + offset_of!(Call, arc_end),
        c + offset_of!(Call, rear),
        c + offset_of!(Call, arc),
    ]
};

/// The fake speed update `0x71db30(A, rec)`: writes `F_V` into `[A +
/// 0x15c]`, `ret 8`; like the real one it never writes `ecx` (live after
/// `0x733ada`: the gate of 6c9e5b6).
#[unsafe(naked)]
unsafe extern "C" fn fake_move() {
    core::arch::naked_asm!(
        "mov dword ptr [{seen}], ecx",
        "mov dword ptr [{fedx}], edx",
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
        fedx = sym F_EDX,
        cnt = sym F_N,
        ret = sym F_RET,
        v = sym F_V,
        speed = const FACTS.speed,
    )
}

/// A replaced callee at `0x733ada` (`set_move_callee`) that does what
/// [`fake_move`] does and then clobbers `ecx`, `edx` (and `eax`, its
/// result): the stub must still return the game's `ecx`.
#[unsafe(naked)]
unsafe extern "C" fn fake_move_clobber() {
    core::arch::naked_asm!(
        "mov dword ptr [{seen}], ecx",
        "mov dword ptr [{fedx}], edx",
        "mov eax, dword ptr [esp + 4]",
        "mov dword ptr [{seen} + 4], eax",
        "mov ecx, dword ptr [esp + 8]",
        "mov dword ptr [{seen} + 8], ecx",
        "mov ecx, dword ptr [{v}]",
        "mov dword ptr [eax + {speed}], ecx",
        "inc dword ptr [{cnt}]",
        "mov eax, dword ptr [{ret}]",
        "mov ecx, {ecx_f}",
        "mov edx, 0x0BAD0EDD",
        "ret 8",
        seen = sym F_SEEN,
        fedx = sym F_EDX,
        cnt = sym F_N,
        ret = sym F_RET,
        v = sym F_V,
        speed = const FACTS.speed,
        ecx_f = const ECX_F,
    )
}

fn addr<T>(x: &T) -> u32 {
    core::ptr::from_ref(x) as usize as u32
}

fn r(i: usize) -> u32 {
    R[i].load(Ordering::SeqCst)
}

/// Calls the stub of `site` with `ecx`, the entry / agent registers and
/// the arguments; the fake returns `ret`. Checks the frame: the fake ran
/// once with `ecx`, `edx` and the arguments, `eax` is its value, `ebx` /
/// `esi` / `edi` / `ebp` / `edx` kept, the stack balanced, the x87 depth
/// unchanged.
fn call(site: Site, ecx: u32, entry: u32, agent: u32, args: &[u32], ret: u32, what: &str) {
    call_n(site, ecx, entry, agent, args, ret, 1, what);
}

/// [`call`] with `n` original calls (a refused exitClear makes the dry
/// call too); `eax` is the first call's.
#[allow(clippy::too_many_arguments)]
fn call_n(
    site: Site,
    ecx: u32,
    entry: u32,
    agent: u32,
    args: &[u32],
    ret: u32,
    n: u32,
    what: &str,
) {
    call_w(site, ecx, entry, agent, args, ret, ret, n, what);
}

/// [`call_n`] where the stub returns `want` (§36.58.11: a forced hold).
#[allow(clippy::too_many_arguments)]
fn call_w(
    site: Site,
    ecx: u32,
    entry: u32,
    agent: u32,
    args: &[u32],
    ret: u32,
    want: u32,
    n: u32,
    what: &str,
) {
    IN[0].store(stubs()[site as usize], Ordering::SeqCst);
    IN[1].store(ecx, Ordering::SeqCst);
    IN[2].store(entry, Ordering::SeqCst);
    IN[3].store(agent, Ordering::SeqCst);
    for (d, v) in IN[4..].iter().zip(args) {
        d.store(*v, Ordering::SeqCst);
    }
    F_RET.store(ret, Ordering::SeqCst);
    F_EDX.store(0, Ordering::SeqCst);
    let n0 = F_N.load(Ordering::SeqCst);
    // SAFETY: each stub and its fake have the redirected callee's frame;
    // the probe recovers its own stack.
    unsafe {
        match args.len() {
            0 => probe0(),
            2 => probe2(),
            4 => probe4(),
            5 => probe5(),
            6 => probe6(),
            7 => probe7(),
            8 => probe8(),
            n => panic!("{n} arguments"),
        }
    }
    assert_eq!(
        F_N.load(Ordering::SeqCst),
        n0 + n,
        "{what}: original {n} times"
    );
    assert_eq!(F_SEEN[0].load(Ordering::SeqCst), ecx, "{what}: ecx passed");
    // `edx` is live across the call only at the crossing tests (0x733f53,
    // 0x734362): there the original must receive the caller's `edx`. No
    // callee reads `edx` at entry (gate 6c9e5b6, listing item 6), so the
    // other sites, and the dry re-call of exitClear, need not pass it.
    // The serial and the speed update have nothing live after them but
    // `ecx` (0x733ada) and the callee-saved registers: `eax` is written
    // before it is read on every path from 0x733adf (gate e96ef1a).
    let generic = !matches!(site, Site::Serial | Site::Move);
    if matches!(site, Site::Cross | Site::Rtor) {
        assert_eq!(F_EDX.load(Ordering::SeqCst), EDX, "{what}: edx passed");
    }
    for (i, a) in args.iter().enumerate().take(F_SEEN.len() - 1) {
        assert_eq!(F_SEEN[i + 1].load(Ordering::SeqCst), *a, "{what}: arg {i}");
    }
    if site != Site::Move {
        assert_eq!(r(0), want, "{what}: eax");
    }
    assert_eq!(
        (r(1), r(2), r(3), r(4)),
        (entry, agent, EDI, EBP),
        "{what}: callee-saved"
    );
    if generic {
        assert_eq!(r(9), EDX, "{what}: edx kept");
    }
    if site == Site::Move {
        // `ecx` is live after `0x733ada` (the gate of 6c9e5b6): the stub
        // returns the game's `ecx` on every path.
        assert_eq!(r(10), ecx, "{what}: ecx kept");
    }
    assert_eq!(r(5), r(6), "{what}: esp balanced");
    assert_eq!((r(7) >> 11) & 7, (r(8) >> 11) & 7, "{what}: x87 depth");
}

/// Every cell is `nonzero`'s value or 0 (cells taken).
fn only(nonzero: &[(usize, u32)], what: &str) {
    let all = CELLS_LIVE.take();
    assert_eq!(all.len(), CELLS);
    for (i, v) in all.iter().enumerate() {
        let want = nonzero
            .iter()
            .filter(|(c, _)| *c == i)
            .map(|(_, n)| *n)
            .sum::<u32>();
        assert_eq!(*v, want, "{what}: cell {i}");
    }
}

static TEST_KILL: AtomicU32 = AtomicU32::new(0);

/// The whole round trip.
pub(crate) fn round_trip() {
    const CAR: u32 = 0x54AB_DF8C;
    let veh = 0x0300_0000u32;
    let geom = 0x0611_0000u32;
    let (a, e, e2) = (addr(&AGENT), addr(&ENTRY), addr(&ENTRY2));
    ENTRY[4].store(21, Ordering::SeqCst);
    ENTRY2[4].store(22, Ordering::SeqCst);
    let fakes: [unsafe extern "C" fn(); SITES] = [
        fake0, fake2, fake2, fake4, fake2, fake7, fake4, fake4, fake5, fake_move, fake_exit,
        fake_exit, fake_exit, fake_exit, fake3, fake8, fake8, fake8, fake8, fake8, fake8, fake6,
        fake6,
    ];
    for (o, f) in ORIG.iter().zip(fakes) {
        o.store(f as usize as u32, Ordering::SeqCst);
    }
    super::MOVE_BASE.store(fake_move as *const () as usize as u32, Ordering::SeqCst);
    bind_kill(&TEST_KILL);
    TEST_KILL.store(0, Ordering::SeqCst);
    let d = live_state();
    IDENT.bind(CAR);
    d.arm();
    d.observe(veh, CAR, crate::fast_step::live::current_tid());
    let set = |flags: u32, v: f32, t: f32| {
        AGENT[(FACTS.flags / 4) as usize].store(flags, Ordering::SeqCst);
        AGENT[(FACTS.speed / 4) as usize].store(v.to_bits(), Ordering::SeqCst);
        AGENT[(FACTS.stood / 4) as usize].store(t.to_bits(), Ordering::SeqCst);
    };
    // `[veh + 0x29c]` is read raw by the serial body: a veh-shaped view of
    // the fake agent shifted back by 0x100, with `h` = 0.0125 there.
    let fake_veh = a.wrapping_sub(0x100);
    AGENT[((0x29c - 0x100) / 4) as usize].store(0.0125f32.to_bits(), Ordering::SeqCst);
    let speed = |v0: f32, t: f32, v1: f32, flags: u32, what: &str| {
        set(flags, v0, t);
        F_V.store(v1.to_bits(), Ordering::SeqCst);
        call(Site::Move, fake_veh, e, a, &[a, addr(&REC)], 0x1357, what);
        assert_eq!(
            AGENT[(FACTS.speed / 4) as usize].load(Ordering::SeqCst),
            v1.to_bits(),
            "{what}: v' as the original wrote it"
        );
    };

    // D1: armed outside a frame: every stub is a pass-through.
    CELLS_LIVE.reset();
    STATE.active.store(0, Ordering::SeqCst);
    for s in Site::ALL.into_iter().filter(|s| *s != Site::ExitLane) {
        let n = crate::profiles::DELAY_SITES[s as usize].stack_bytes as usize / 4;
        let args: Vec<u32> = if s == Site::Move {
            vec![a, addr(&REC)]
        } else {
            (0..n as u32).map(|i| 0x1000 + i).collect()
        };
        call(s, veh, e, a, &args, 0xC0DE_0000 + s as u32, "D1 inactive");
    }
    only(&[(C_INACTIVE, SITES as u32 - 1)], "D1");

    // D2: in a frame. The serial stub: one sub-step; another `this`: a
    // pass-through.
    STATE.active.store(1, Ordering::SeqCst);
    let (s0, _) = d.now();
    let _ = d
        .ident
        .observe(fake_veh, CAR, crate::fast_step::live::current_tid());
    call(Site::Serial, fake_veh, e, a, &[], 0x2468, "D2 serial");
    assert_eq!(d.now().0, s0.wrapping_add(1), "D2: one sub-step");
    only(&[(C_SUBSTEPS, 1), (super::super::C_SUBSTEP_T, 819)], "D2");
    call(Site::Serial, veh, e, a, &[], 0x2468, "D2 other this");
    only(&[(C_OTHER_THIS, 1)], "D2 other");

    // D3: a green release through the hint and the crossing test (`edx`
    // live), then the first move two sub-steps later.
    call(Site::Green, geom, e, a, &[7, 1], 0, "D3 green go");
    only(&[(C_HINT + Kind::Green as usize, 1)], "D3 hint");
    call(
        Site::Cross,
        fake_veh,
        e,
        a,
        &[7, 1, 0x3f80_0000, 2],
        0,
        "D3 cross",
    );
    only(
        &[
            (C_REL + Kind::Green as usize, 1),
            (C_REL_PATH + Path::Bit9 as usize, 1),
        ],
        "D3 release",
    );
    assert_eq!(RECS.open(21), OPEN_REL);
    call(Site::Serial, fake_veh, e, a, &[], 0, "D3 sub-step");
    speed(0.0, 0.2, 0.0, 0x201, "D3 standing");
    only(
        &[
            (C_SUBSTEPS, 1),
            (super::super::C_SUBSTEP_T, 819),
            (C_MOVE_BODY, 1),
        ],
        "D3 stand",
    );
    call(Site::Serial, fake_veh, e, a, &[], 0, "D3 sub-step 2");
    speed(0.0, 0.25, 11.0, 0x200, "D3 first move");
    let g = Kind::Green as usize;
    let cells = CELLS_LIVE.take();
    assert_eq!(cells[C_MOVE_BODY], 1, "D3: the body");
    assert_eq!(cells[C_MOVED + g], 1);
    assert_eq!(cells[C_LAG_KIND + g * LAG_BINS + 1], 1, "D3: 2 sub-steps");
    assert_eq!(RECS.open(21), 0);
    assert_eq!(CUR.agent.load(Ordering::SeqCst), a);
    assert_eq!(CUR.ti.load(Ordering::SeqCst), 21);

    // D4: the lean path: a moving car with nothing open runs no body (but
    // §36.47 A's lean body: one car sub-step there, at the top speed of
    // `[rec+0x54]` = 20: free, 0.5-0.9 of the top).
    use super::super::flow::{A_LEAN, A_N, AS_FREE, FLOW, REC_VMAX};
    REC[(REC_VMAX / 4) as usize].store(20.0f32.to_bits(), Ordering::SeqCst);
    let (lean0, free0) = (FLOW.cells.get(A_LEAN), FLOW.cells.get(A_N + AS_FREE + 1));
    speed(10.0, 0.0, 11.0, 0, "D4 lean");
    only(&[], "D4");
    assert_eq!(FLOW.cells.get(A_LEAN), lean0 + 1, "D4: the lean body ran");
    assert_eq!(
        FLOW.cells.get(A_N + AS_FREE + 1),
        free0 + 1,
        "D4: free, 0.55 of the top"
    );
    // Stop-line binding (bit 4) sends it to the body and opens a streak;
    // the next sub-step without the bit closes it (block gone, 1 sub-step,
    // 1.0 m/dt lost).
    speed(10.0, 0.0, 9.0, 0x10, "D4 bound");
    only(&[(C_MOVE_BODY, 1)], "D4 body");
    assert_eq!(RECS.open(21) & super::super::OPEN_SL, super::super::OPEN_SL);
    speed(9.0, 0.0, 9.5, 0, "D4 cleared");
    let at = super::super::C_SL + super::super::End::Cleared as usize * super::super::STREAK_CELLS;
    only(
        &[
            (C_MOVE_BODY, 1),
            (at, 1),
            (at + 1, 1),
            (at + 1 + super::super::LEN_BINS, 1),
            (at + 1 + super::super::LEN_BINS + super::super::LOST_BINS, 1),
            // One sub-step of h = 0.0125 (the serial of D3): 819 stamps.
            (
                at + 2 + super::super::LEN_BINS + super::super::LOST_BINS,
                819,
            ),
        ],
        "D4 streak",
    );
    assert_eq!(RECS.open(21), 0);

    // D5: right turn on red into the box, merge, all-way and the two-way
    // stop hints; the register check against the arguments.
    call(
        Site::Rtor,
        fake_veh,
        e2,
        a,
        &[9, 0, 0x3f00_0000, 1],
        1,
        "D5 rtor",
    );
    only(
        &[
            (C_REL + Kind::Rtor as usize, 1),
            (C_REL_PATH + Path::Box as usize, 1),
        ],
        "D5 rtor",
    );
    call(Site::Merge, fake_veh, e, a, &[e, a, 3, 1, 0], 0, "D5 merge");
    only(
        &[
            (C_REL + Kind::Merge as usize, 1),
            (C_REL_PATH + Path::Free as usize, 1),
        ],
        "D5 merge",
    );
    call(Site::Allway, fake_veh, e, a, &[e, a, 3, 1], 1, "D5 allway");
    only(&[(C_HINT + Kind::Allway as usize, 1)], "D5 allway");
    call(
        Site::Allway,
        fake_veh,
        e2,
        a,
        &[e, a, 3, 1],
        0,
        "D5 allway reg",
    );
    only(&[(C_REG_NOT_ARG, 1)], "D5 reg");
    call(
        Site::StopNoOpp,
        geom,
        e,
        a,
        &[4, 5],
        u32::MAX,
        "D5 stop2 no-opp",
    );
    only(&[(C_HINT + Kind::StopNoOpp as usize, 1)], "D5 no-opp");
    call(
        Site::StopEmpty,
        fake_veh,
        e,
        a,
        &[1, 2, 3, 4, 5, 6, 7],
        u32::MAX,
        "D5 stop2 empty",
    );
    only(&[(C_HINT + Kind::StopEmpty as usize, 1)], "D5 empty");
    call(Site::Yield, geom, e, a, &[7, 1], 1, "D5 yield red");
    only(&[], "D5 yield red");

    // D7: exitClear. Clear: counted, no dry call. Refused with the dry
    // call refused too: room. Refused, the dry call clear: refused only by
    // leaving box cars. The same args and `ecx` go to the dry call.
    let ec_at = |row: usize| super::super::C_EC + row * super::super::EC_CELLS;
    call(Site::ExitPre, fake_veh, e, a, &[e, a, 3, 1], 1, "D7 clear");
    only(&[(ec_at(0), 1)], "D7 clear");
    F_RET2.store(0, Ordering::SeqCst);
    call_n(
        Site::ExitAllway,
        fake_veh,
        e,
        a,
        &[e, a, 3, 1],
        0,
        2,
        "D7 refused",
    );
    assert_eq!(
        F_SEEN[0].load(Ordering::SeqCst),
        fake_veh,
        "D7: the dry call's ecx"
    );
    assert_eq!(
        F_SEEN[3].load(Ordering::SeqCst),
        3,
        "D7: the dry call's link"
    );
    only(
        &[
            (ec_at(3), 1),
            (ec_at(3) + 1, 1),
            (ec_at(3) + 3, 1),
            (super::super::C_EC_DRY, 1),
        ],
        "D7 refused",
    );
    F_RET2.store(1, Ordering::SeqCst);
    call_n(
        Site::ExitStop,
        fake_veh,
        e,
        a,
        &[e, a, 3, 1],
        0,
        2,
        "D7 only leaving",
    );
    only(
        &[
            (ec_at(4), 1),
            (ec_at(4) + 1, 1),
            (ec_at(4) + 3, 1),
            (ec_at(4) + 5, 1),
            (ec_at(4) + 7, 1),
            (super::super::C_EC_DRY, 1),
        ],
        "D7 only leaving",
    );
    // The turn test inside C's merge release takes row 2.
    super::super::EC.in_merge.store(1, Ordering::SeqCst);
    call(
        Site::ExitTurn,
        fake_veh,
        e,
        a,
        &[e, a, 3, 1],
        1,
        "D7 turn in merge",
    );
    super::super::EC.in_merge.store(0, Ordering::SeqCst);
    call(Site::ExitTurn, fake_veh, e, a, &[e, a, 3, 1], 1, "D7 turn");
    only(&[(ec_at(2), 1), (ec_at(1), 1)], "D7 turn rows");

    // D8: the box loop `0x72bf2f`. Box car B (flags bit 10) bound for our
    // exit link 7 from another approach (from-link 5, ours 4), on our exit
    // lane 2: a block. Then the same in a dry call with B leaving (v 100,
    // param 0.95 on a uniform 10 m curve, h 0.0125: s = 9.5 + 1.25 > 10):
    // a fake lane (-2). Outside an exitClear call: counted, untouched.
    let b = addr(&BOXCAR);
    let set_b = |i: u32, v: u32| BOXCAR[(i / 4) as usize].store(v, Ordering::SeqCst);
    set_b(FACTS.flags, 0x400);
    set_b(FACTS.speed, 100.0f32.to_bits());
    set_b(super::super::leave::PARAM, 0.95f32.to_bits());
    for i in 0..10u32 {
        set_b(
            super::super::leave::CURVE + 4 * i,
            (i as f32 + 1.0).to_bits(),
        );
    }
    set_b(super::super::leave::LEG, 5 << 1);
    set_b(super::super::leave::NEXT_LEG, 7 << 1);
    ENTRY2[0].store(0.5f32.to_bits(), Ordering::SeqCst);
    ENTRY2[1].store(0.5f32.to_bits(), Ordering::SeqCst);
    let lane = |ret: u32, what: &str| {
        IN[0].store(stubs()[Site::ExitLane as usize], Ordering::SeqCst);
        IN[1].store(fake_veh, Ordering::SeqCst);
        IN[2].store(e2 + 0x10, Ordering::SeqCst);
        IN[3].store(fake_veh, Ordering::SeqCst);
        for (i, v) in [b, 0x40, 0].iter().enumerate() {
            IN[4 + i].store(*v, Ordering::SeqCst);
        }
        IN[10].store(2, Ordering::SeqCst);
        IN[11].store(4, Ordering::SeqCst);
        IN[12].store(7, Ordering::SeqCst);
        IN[13].store(b, Ordering::SeqCst);
        F_RET.store(ret, Ordering::SeqCst);
        let n0 = F_N.load(Ordering::SeqCst);
        // SAFETY: the lane stub and its fake have `0x720a60`'s frame.
        unsafe { probe_lane() };
        assert_eq!(F_N.load(Ordering::SeqCst), n0 + 1, "{what}: original once");
        assert_eq!(F_SEEN[1].load(Ordering::SeqCst), b, "{what}: arg 0");
        // `edx` is not live across 0x72bf2f (only 0x733f53 / 0x734362 pass
        // it); it is still checked as kept after the stub below.
        assert_eq!(
            (r(1), r(2), r(3), r(4), r(9)),
            (e2 + 0x10, fake_veh, 7, b, EDX),
            "{what}: registers kept"
        );
        assert_eq!(r(5), r(6), "{what}: esp balanced");
        assert_eq!((r(7) >> 11) & 7, (r(8) >> 11) & 7, "{what}: x87 depth");
        r(0)
    };
    assert_eq!(lane(2, "D8 outside"), 2);
    only(&[(super::super::C_EC_OUTSIDE, 1)], "D8 outside");
    let ec = &super::super::EC;
    ec.open.store(1, Ordering::SeqCst);
    ec.block.store(0, Ordering::SeqCst);
    assert_eq!(lane(2, "D8 block"), 2);
    assert_eq!(ec.block.load(Ordering::SeqCst), 1, "D8: a blocking car");
    only(
        &[
            (super::super::C_EC_SEEN, 1),
            (super::super::C_EC_MATCHING, 1),
        ],
        "D8 block",
    );
    ec.dry.store(1, Ordering::SeqCst);
    ec.mode
        .store(super::super::Mode::Pre as u32, Ordering::SeqCst);
    assert_eq!(lane(2, "D8 dry"), (-2i32) as u32, "D8: a fake lane");
    only(
        &[
            (super::super::C_EC_EVAL, 1),
            (super::super::C_EC_HIDDEN, 1),
            (super::super::C_EC_LEAVING, 1),
        ],
        "D8 dry",
    );
    set_b(super::super::leave::PARAM, 0.5f32.to_bits());
    assert_eq!(lane(2, "D8 dry stays"), 2, "D8: s = 5 + 1.25 < 10");
    only(&[(super::super::C_EC_EVAL, 1)], "D8 stays");
    // D8b: §36.43 `box`: in the real call (not dry) the leaving car of
    // another approach gets the fake lane; a leaving car of our own
    // approach keeps its lane (it adds).
    {
        use crate::late_admission::{C_EVAL, C_HIDDEN, C_OWN_LEAVING, LATE, MODE_BOX};
        ec.dry.store(0, Ordering::SeqCst);
        ec.la_hidden.store(0, Ordering::SeqCst);
        ec.block.store(0, Ordering::SeqCst);
        ec.adds.store(0, Ordering::SeqCst);
        set_b(super::super::leave::PARAM, 0.95f32.to_bits());
        LATE.mode.store(MODE_BOX, Ordering::SeqCst);
        let _ = LATE.take();
        assert_eq!(lane(2, "D8b box"), (-2i32) as u32, "D8b: admitted");
        assert_eq!(ec.la_hidden.load(Ordering::SeqCst), 1);
        assert_eq!(ec.block.load(Ordering::SeqCst), 0, "D8b: not a block");
        only(
            &[
                (super::super::C_EC_SEEN, 1),
                (super::super::C_EC_MATCHING, 1),
            ],
            "D8b box",
        );
        let c = LATE.take();
        assert_eq!((c[C_EVAL], c[C_HIDDEN]), (1, 1));
        set_b(super::super::leave::LEG, 4 << 1);
        assert_eq!(lane(2, "D8b own approach"), 2, "D8b: kept");
        assert_eq!(ec.adds.load(Ordering::SeqCst), 1);
        assert_eq!(LATE.take()[C_OWN_LEAVING], 1);
        only(
            &[
                (super::super::C_EC_SEEN, 1),
                (super::super::C_EC_MATCHING, 1),
            ],
            "D8b own",
        );
        set_b(super::super::leave::LEG, 5 << 1);
        LATE.mode.store(0, Ordering::SeqCst);
        ec.la_hidden.store(0, Ordering::SeqCst);
        ec.adds.store(0, Ordering::SeqCst);
    }
    ec.dry.store(0, Ordering::SeqCst);
    ec.open.store(0, Ordering::SeqCst);

    // D9: a box entry at 0x734769 (bit 10 set, as the original would),
    // two sub-steps, the C' exit at 0x734979: residence 2 (entered in C).
    // The zero-time exit returns its eax untouched.
    let sv = AGENT[(FACTS.flags / 4) as usize].load(Ordering::SeqCst);
    AGENT[(FACTS.flags / 4) as usize].store(0x400, Ordering::SeqCst);
    CELLS_LIVE.reset();
    call(
        Site::Enter4,
        fake_veh,
        e,
        a,
        &[e, a, 1, 0, 0, 0, 0, 0x3f00_0000],
        0x77,
        "D9 entry",
    );
    only(&[(super::super::C_BOX_ENTRY + 4, 1)], "D9 entry");
    assert_eq!(
        RECS.open(21) & super::super::OPEN_BOX,
        super::super::OPEN_BOX
    );
    call(Site::Serial, fake_veh, e, a, &[], 0, "D9 sub-step");
    call(Site::Serial, fake_veh, e, a, &[], 0, "D9 sub-step");
    CELLS_LIVE.reset();
    call(
        Site::BoxExit,
        fake_veh,
        e,
        a,
        &[e, a, 0, 0, 0, 0x3f00_0000],
        0,
        "D9 exit",
    );
    only(
        &[
            (super::super::C_BOX_EXITS, 1),
            (super::super::C_BOX_RES + 1, 1),
            (super::super::C_BOX_RES_N, 2),
            (super::super::C_BOX_RES_T, 1638),
            (super::super::C_BOX_EXIT_SITE + 4, 1),
            (super::super::C_BOX_RES_N_SITE + 4, 2),
        ],
        "D9 exit",
    );
    call(
        Site::ZeroExit,
        fake_veh,
        e,
        a,
        &[e, a, 0, 0, 0, 0],
        0x1234,
        "D9 zero-time",
    );
    only(&[], "D9 zero-time");
    assert_eq!(super::super::EC.zero.swap(0, Ordering::SeqCst), 1);
    assert_eq!(super::super::EC.exit_depth.load(Ordering::SeqCst), 0);
    AGENT[(FACTS.flags / 4) as usize].store(sv, Ordering::SeqCst);

    // D10: a replaced callee (`set_move_callee`) that clobbers `ecx`,
    // `eax` and `edx`: the stub returns the game's `ecx` and the
    // callee-saved registers on the lean path and on the body path (both
    // checked by `call`), and the records see the callee's `v'`.
    // D10 starts from fresh records: the earlier blocks leave transIdx 21's
    // record open (at the gate of e96ef1a its first call closed D5's merge
    // release among others), and D10 checks only its own calls.
    RECS.clear();
    CELLS_LIVE.reset();
    let prev = super::set_move_callee(fake_move_clobber as *const () as usize as u32);
    speed(10.0, 0.0, 11.0, 0, "D10 lean, clobbering callee");
    only(&[], "D10 lean");
    speed(10.0, 0.0, 9.0, 0x10, "D10 body, clobbering callee");
    only(&[(C_MOVE_BODY, 1)], "D10 body");
    speed(9.0, 0.0, 9.5, 0, "D10 body, streak closed");
    let _ = CELLS_LIVE.take();
    assert_eq!(
        super::set_move_callee(prev),
        fake_move_clobber as *const () as usize as u32
    );
    assert_eq!(RECS.open(21), 0);

    // D11: the records off (the site installed only for the §36.42 micro
    // step): the callee runs, no body, `ecx` kept; a replaced callee's
    // pass-throughs (D1, D6) go to `MOVE_BASE`, never to it.
    STATE.records.store(0, Ordering::SeqCst);
    let prev = super::set_move_callee(fake_move_clobber as *const () as usize as u32);
    speed(10.0, 0.0, 9.0, 0x10, "D11 records off, bound");
    speed(0.0, 0.2, 0.0, 0x201, "D11 records off, standing");
    only(&[], "D11");
    STATE.active.store(0, Ordering::SeqCst);
    let n0 = F_N.load(Ordering::SeqCst);
    speed(10.0, 0.0, 11.0, 0, "D11 inactive: MOVE_BASE");
    assert_eq!(F_N.load(Ordering::SeqCst), n0 + 1);
    only(&[(C_INACTIVE, 1)], "D11 inactive");
    STATE.active.store(1, Ordering::SeqCst);
    let _ = super::set_move_callee(prev);
    STATE.records.store(1, Ordering::SeqCst);

    // D6: kill switch, another thread.
    TEST_KILL.store(1, Ordering::SeqCst);
    call(Site::Cross, fake_veh, e, a, &[7, 1, 0, 2], 0, "D6 kill");
    speed(10.0, 0.0, 11.0, 0x10, "D6 kill move");
    only(&[(C_INACTIVE, 2)], "D6 kill");
    TEST_KILL.store(0, Ordering::SeqCst);
    let tid = IDENT.main_tid.load(Ordering::SeqCst);
    IDENT.main_tid.store(tid ^ 0x40, Ordering::SeqCst);
    call(Site::Rtor, fake_veh, e, a, &[7, 1, 0, 2], 0, "D6 thread");
    call(Site::Serial, fake_veh, e, a, &[], 0, "D6 thread serial");
    only(&[(C_THREAD, 2)], "D6 thread");
    IDENT.main_tid.store(tid, Ordering::SeqCst);

    // D13 (§36.58.11): the freeze through the generic stub. At piece 1 every
    // answer is the game's; at piece 2 a go of 0x733f1d / 0x73411b /
    // 0x733cf5 comes back as the hold (only al), and the walk's exitClear of
    // the car held there at piece 1 at the same leg comes back refused. The
    // delay count's post body sees the forced answer: no hint, no release;
    // the forced refusal makes its dry call. The registers, edx, the stack
    // and the x87 depth as for every call.
    {
        use crate::decision_census as dcn;
        STATE.active.store(1, Ordering::SeqCst);
        let cen = dcn::live_state();
        cen.arm_with(dcn::FREEZE_ALL);
        let _ = CELLS_LIVE.take();
        cen.frame_begin(true, 2, 0x2_0000);
        cen.piece_begin(0x1_0000);
        call(
            Site::Allway,
            fake_veh,
            e,
            a,
            &[e, a, 3, 1],
            1,
            "D13 allway 1",
        );
        only(
            &[(C_HINT + Kind::Allway as usize, 1)],
            "D13 piece 1: the go",
        );
        F_RET2.store(0, Ordering::SeqCst);
        call_n(
            Site::ExitPre,
            fake_veh,
            e,
            a,
            &[e, a, 3, 1],
            0,
            2,
            "D13 walk hold 1",
        );
        let c1 = CELLS_LIVE.take();
        assert_eq!(c1[super::super::C_EC + 1], 1, "D13: the game's refusal");
        cen.piece_begin(0x1_0000);
        call_w(
            Site::Allway,
            fake_veh,
            e,
            a,
            &[e, a, 3, 1],
            0x0BAD_0001,
            0x0BAD_0000,
            1,
            "D13 allway forced",
        );
        only(&[], "D13 allway: no hint");
        call_w(
            Site::Yield,
            geom,
            e,
            a,
            &[7, 1],
            0x0000_0100,
            0x0000_0101,
            1,
            "D13 yield forced",
        );
        only(&[], "D13 yield: no hint");
        call_w(
            Site::Merge,
            fake_veh,
            e,
            a,
            &[e, a, 3, 1, 0],
            0,
            1,
            1,
            "D13 merge forced",
        );
        only(&[], "D13 merge: no release");
        F_RET2.store(0, Ordering::SeqCst);
        call_w(
            Site::ExitPre,
            fake_veh,
            e,
            a,
            &[e, a, 3, 1],
            1,
            0,
            2,
            "D13 walk exit forced",
        );
        let c2 = CELLS_LIVE.take();
        assert_eq!(c2[super::super::C_EC + 1], 1, "D13: refused as forced");
        assert_eq!(c2[super::super::C_EC_DRY], 1, "D13: the dry call");
        cen.frame_end();
        let st = dcn::STATS.snapshot();
        for fz in [
            dcn::FZ_ALLWAY,
            dcn::FZ_YIELD,
            dcn::FZ_MERGE,
            dcn::FZ_WALK_EXIT,
        ] {
            assert_eq!(st.get(dcn::fzc(fz, false) + 1), 1, "D13 forced {fz}");
            assert_eq!(st.get(dcn::fzc(fz, true) + 1), 1, "D13 withheld {fz}");
            assert_eq!(st.get(dcn::fzc(fz, false)), 0, "D13 never at piece 1");
        }
        cen.unbind();
        dcn::STATS.reset();
    }

    // D12 (§36.56 `unblock`): the walk's call `0x730051`. The fake
    // exitClear writes the slot as the arc stub would while the flag is set.
    unblock_blocks(&d, fake_veh, e, a);

    d.disarm();
    call(
        Site::Cross,
        fake_veh,
        e,
        a,
        &[7, 1, 0, 2],
        0,
        "after disarm",
    );
    only(&[(C_INACTIVE, 1)], "after disarm");
    d.unbind();
    IDENT.unbind();
    super::super::STATS.reset();
}

/// D12 (§36.56): the `0x730051` stub alone (the records off: the sites
/// serve only a sharing feature) and shared with the delay count (its dry
/// call after a refusal): the pre body sets the walk flag for the real
/// call only, the post body clears it before the dry call and stores a
/// refusal behind a B* of this call; an accept, a refusal with no B*, and
/// another call site store nothing. No game write; `eax` returned as the
/// original's.
fn unblock_blocks(d: &super::super::Delay<'_>, fake_veh: u32, e: u32, a: u32) {
    use crate::micro_step::{UB, unblock};
    let ec_at = |row: usize| super::super::C_EC + row * super::super::EC_CELLS;
    let prev = ORIG[Site::ExitPre as usize]
        .swap(fake_exit_ub as *const () as usize as u32, Ordering::SeqCst);
    let prev_turn = ORIG[Site::ExitTurn as usize]
        .swap(fake_exit_ub as *const () as usize as u32, Ordering::SeqCst);
    let bstar = addr(&BOXCAR);
    let cursor = addr(&ENTRY2) + 0x14;
    let frame = [
        bstar,
        cursor,
        31,
        0.0f32.to_bits(),
        14.0f32.to_bits(),
        9.0f32.to_bits(),
        50.0f32.to_bits(),
        2.0f32.to_bits(),
    ];
    for (w, v) in UB_FRAME.iter().zip(frame) {
        w.store(v, Ordering::SeqCst);
    }
    UB_ARC.store(45.0f32.to_bits(), Ordering::SeqCst);
    let serial = d.now().0;
    assert_ne!(serial, 0, "D12: a serial");
    let seen = |what: &str| -> [u32; 4] {
        let n = UB_N.swap(0, Ordering::SeqCst) as usize;
        let mut out = [9u32; 4];
        for (o, w) in out.iter_mut().zip(&UB_SEEN).take(n) {
            *o = w.load(Ordering::SeqCst);
        }
        assert_eq!(
            UB.call.in_walk.load(Ordering::SeqCst),
            0,
            "{what}: flag cleared"
        );
        out
    };
    let walk = || UB.take();

    // Alone (records off), unblock off: nothing.
    STATE.records.store(0, Ordering::SeqCst);
    UB.arm(false);
    let _ = UB_N.swap(0, Ordering::SeqCst);
    call(Site::ExitPre, fake_veh, e, a, &[e, a, 3, 1], 0, "D12 off");
    assert_eq!(seen("D12 off"), [0, 9, 9, 9], "D12 off: flag never set");
    assert_eq!(UB.find(a, serial), None);
    only(&[], "D12 off");

    // Alone, on: refused behind B* -> stored (room 14 - (50 - 45 + 0) - 2
    // - 0.001 <= needed 9).
    UB.arm(true);
    call(
        Site::ExitPre,
        fake_veh,
        e,
        a,
        &[e, a, 3, 1],
        0,
        "D12 alone refused",
    );
    assert_eq!(
        seen("D12 alone refused"),
        [1, 9, 9, 9],
        "D12: flag in the call"
    );
    let r = UB.find(a, serial).expect("D12: stored");
    assert_eq!((r.bstar, r.bid, r.bentry), (bstar, 31, cursor - 0x14));
    assert!((r.room - 6.999).abs() < 1e-4, "D12 room {}", r.room);
    let w = walk();
    assert_eq!(
        (
            w[unblock::W_CALLS],
            w[unblock::W_REFUSED],
            w[unblock::W_BSTAR],
            w[unblock::W_STORED]
        ),
        (1, 1, 1, 1)
    );
    only(&[], "D12 alone: no delay cell");
    // An accept behind B*: counted, not stored.
    UB.arm(true);
    call(
        Site::ExitPre,
        fake_veh,
        e,
        a,
        &[e, a, 3, 1],
        1,
        "D12 accept",
    );
    assert_eq!(seen("D12 accept"), [1, 9, 9, 9]);
    assert_eq!(UB.find(a, serial), None);
    let w = walk();
    assert_eq!((w[unblock::W_CALLS], w[unblock::W_ACCEPT_B]), (1, 1));
    // Another exitClear site (the gate's 0x72f9e1): the flag is never set.
    call(Site::ExitTurn, fake_veh, e, a, &[e, a, 3, 1], 0, "D12 gate");
    assert_eq!(seen("D12 gate"), [0, 9, 9, 9]);
    assert_eq!(UB.find(a, serial), None);
    assert_eq!(walk().iter().sum::<u32>(), 0, "D12 gate: not the walk");

    // Shared with the delay count: the dry call runs after the flag is
    // cleared; the record is the real call's.
    STATE.records.store(1, Ordering::SeqCst);
    F_RET2.store(0, Ordering::SeqCst);
    call_n(
        Site::ExitPre,
        fake_veh,
        e,
        a,
        &[e, a, 3, 1],
        0,
        2,
        "D12 shared refused",
    );
    assert_eq!(seen("D12 shared"), [1, 0, 9, 9], "D12: dry call outside");
    let r = UB.find(a, serial).expect("D12 shared: stored");
    assert_eq!(r.bstar, bstar);
    let w = walk();
    assert_eq!((w[unblock::W_STORED], w[unblock::W_TWICE]), (1, 0));
    only(
        &[
            (ec_at(0), 1),
            (ec_at(0) + 1, 1),
            (ec_at(0) + 3, 1),
            (super::super::C_EC_DRY, 1),
        ],
        "D12 shared: the delay count's cells as before",
    );

    UB.arm(false);
    ORIG[Site::ExitPre as usize].store(prev, Ordering::SeqCst);
    ORIG[Site::ExitTurn as usize].store(prev_turn, Ordering::SeqCst);
}
