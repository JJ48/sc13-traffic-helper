//! x86 round trip of the §36.37 head-release stubs (Windows only; run
//! from the sequential live test in `runtime`, because the statics are
//! process-wide). Every block takes the cells right before its calls and
//! asserts every cell after them (deltas only).
//!
//! A naked fake call site (`probe2` for the 2-argument callees, `probe5`
//! for `0x72f9c0`) reserves a caller frame whose `[esp+0x1c]` holds the
//! walk's leg counter, pushes the arguments, loads markers into
//! `ebx/esi/edi`, the walk's agent into `ebp` and `ecx = this`, calls the
//! stub, and records `eax`, `ebx`, `esi`, `edi`, `ebp`, the stack pointer
//! before the pushes and after the call, and the x87 status word. Naked
//! fakes of the three callees record `ecx`, their arguments and the leg
//! word the stop-query stub must read, return a chosen `eax`, and leave
//! markers in `ecx` / `edx` before `ret 8` / `ret 0x14`.

use core::sync::atomic::{AtomicU32, Ordering};

use super::super::{CELLS, CELLS_LIVE, HeadCell, HeadMode, IDENT, REC, RING_LIVE, STATE, scope};
use super::{ORIG_CTYPE, ORIG_STOP, ORIG_TURN, bind_kill, stubs};

const EBX: u32 = 0x0B0B_0B0B;
const ESI: u32 = 0x0515_1515;
const EDI: u32 = 0x0D1D_1D1D;
const ECX_M: u32 = 0x0ECC_0002;
const EDX_M: u32 = 0x0EDD_0003;

/// Probe inputs: `[0]` stub, `[1]` `ecx`, `[2]` `ebp`, `[3]` the leg
/// counter at the caller's `[esp+0x1c]`, `[4..9]` the arguments (first
/// argument first).
static IN: [AtomicU32; 9] = [const { AtomicU32::new(0) }; 9];
/// Probe outputs: 0 eax, 1 ebx, 2 esi, 3 edi, 4 ebp, 5 esp before, 6 esp
/// after, 7 x87 status before, 8 after.
static R: [AtomicU32; 9] = [const { AtomicU32::new(0) }; 9];
static SAVE_SP: AtomicU32 = AtomicU32::new(0);

/// Fakes: `[0]` ecx, `[1..6]` the arguments; `F_N` calls; `F_RET` the
/// `eax` they return.
static F_SEEN: [AtomicU32; 6] = [const { AtomicU32::new(0) }; 6];
static F_N: AtomicU32 = AtomicU32::new(0);
static F_RET: AtomicU32 = AtomicU32::new(0);

macro_rules! probe {
    ($name:ident, $($off:literal),+) => {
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
                // The caller's frame: [esp+0x1c] = the leg counter.
                "sub esp, 0x20",
                "mov eax, dword ptr [{inp} + 12]",
                "mov dword ptr [esp + 0x1c], eax",
                "mov dword ptr [{r} + 20], esp",
                $(concat!("push dword ptr [{inp} + ", $off, "]"),)+
                "mov ebx, {ebx}",
                "mov esi, {esi}",
                "mov edi, {edi}",
                "mov ebp, dword ptr [{inp} + 8]",
                "mov ecx, dword ptr [{inp} + 4]",
                "call dword ptr [{inp}]",
                "mov dword ptr [{r} + 24], esp",
                "mov dword ptr [{r}], eax",
                "mov dword ptr [{r} + 4], ebx",
                "mov dword ptr [{r} + 8], esi",
                "mov dword ptr [{r} + 12], edi",
                "mov dword ptr [{r} + 16], ebp",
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
                ebx = const EBX,
                esi = const ESI,
                edi = const EDI,
            )
        }
    };
}

// The arguments are `IN[4..]` (byte 16 on), pushed last argument first.
probe!(probe2, "20", "16");
probe!(probe5, "32", "28", "24", "20", "16");

macro_rules! fake {
    ($name:ident, $n:literal, $($off:literal),+) => {
        /// A fake callee with `$n` stack arguments (`ret 4n`).
        #[unsafe(naked)]
        unsafe extern "C" fn $name() {
            core::arch::naked_asm!(
                "mov dword ptr [{seen}], ecx",
                $(
                    concat!("mov eax, dword ptr [esp + ", $off, "]"),
                    concat!("mov dword ptr [{seen} + ", $off, "], eax"),
                )+
                "inc dword ptr [{cnt}]",
                "mov eax, dword ptr [{ret}]",
                "mov ecx, {ecx_m}",
                "mov edx, {edx_m}",
                "ret {pop}",
                seen = sym F_SEEN,
                cnt = sym F_N,
                ret = sym F_RET,
                pop = const 4 * $n,
                ecx_m = const ECX_M,
                edx_m = const EDX_M,
            )
        }
    };
}

// Argument `i` is at `[esp + 4 + 4i]` and goes to `F_SEEN[1 + i]` (the
// same byte offset).
fake!(fake_stop, 2, "4", "8");
fake!(fake_ctype, 2, "4", "8");
fake!(fake_turn, 5, "4", "8", "12", "16", "20");

fn r(i: usize) -> u32 {
    R[i].load(Ordering::SeqCst)
}

/// Calls stub `which` (0 stop, 1 ctype, 2 turn) with `ecx`, `ebp`, the leg
/// counter and the arguments; the fake returns `ret`. Checks the frame:
/// the fake ran once with `ecx` and the arguments, `eax` is its value,
/// `ebx/esi/edi/ebp` kept, the stack balanced, the x87 depth unchanged.
fn call(which: usize, ecx: u32, ebp: u32, leg_counter: u32, args: &[u32], ret: u32, what: &str) {
    call_expect(which, ecx, ebp, leg_counter, args, ret, ret, what);
}

/// [`call`] where the stub returns `want` (§36.58.11: a forced hold).
#[allow(clippy::too_many_arguments)]
fn call_expect(
    which: usize,
    ecx: u32,
    ebp: u32,
    leg_counter: u32,
    args: &[u32],
    ret: u32,
    want: u32,
    what: &str,
) {
    let at = stubs()[which];
    IN[0].store(at, Ordering::SeqCst);
    IN[1].store(ecx, Ordering::SeqCst);
    IN[2].store(ebp, Ordering::SeqCst);
    IN[3].store(leg_counter, Ordering::SeqCst);
    for (d, v) in IN[4..].iter().zip(args) {
        d.store(*v, Ordering::SeqCst);
    }
    F_RET.store(ret, Ordering::SeqCst);
    let n0 = F_N.load(Ordering::SeqCst);
    // SAFETY: each stub and its fake have the redirected callee's frame;
    // the probe recovers its own stack.
    unsafe {
        if args.len() == 5 {
            probe5();
        } else {
            probe2();
        }
    }
    assert_eq!(F_N.load(Ordering::SeqCst), n0 + 1, "{what}: original once");
    assert_eq!(F_SEEN[0].load(Ordering::SeqCst), ecx, "{what}: ecx passed");
    for (i, a) in args.iter().enumerate() {
        assert_eq!(F_SEEN[i + 1].load(Ordering::SeqCst), *a, "{what}: arg {i}");
    }
    assert_eq!(r(0), want, "{what}: eax");
    assert_eq!(
        (r(1), r(2), r(3), r(4)),
        (EBX, ESI, EDI, ebp),
        "{what}: callee-saved"
    );
    assert_eq!(r(5), r(6), "{what}: esp balanced");
    assert_eq!((r(7) >> 11) & 7, (r(8) >> 11) & 7, "{what}: x87 depth");
}

/// Every cell is `nonzero`'s value or 0 (cells taken).
fn only(nonzero: &[(HeadCell, u32)], what: &str) {
    let all = CELLS_LIVE.take();
    assert_eq!(all.len(), CELLS);
    for (i, v) in all.iter().enumerate() {
        let want = nonzero
            .iter()
            .find(|(c, _)| *c as usize == i)
            .map_or(0, |(_, n)| *n);
        assert_eq!(*v, want, "{what}: cell {i}");
    }
}

fn rec() -> (u32, u32) {
    (
        REC.agent.load(Ordering::SeqCst),
        REC.leg.load(Ordering::SeqCst),
    )
}

static TEST_KILL: AtomicU32 = AtomicU32::new(0);

/// The whole round trip.
pub(crate) fn round_trip() {
    use HeadCell as C;
    const CAR: u32 = 0x54AB_DF8C;
    const GEOM: u32 = 0x0611_0000;
    let veh = 0x0300_0000u32;
    let tid = crate::fast_step::live::current_tid();
    let mut agent = Box::new([0u32; 0x80]);
    let other = Box::new([0u32; 0x80]);
    let a = core::ptr::from_ref(&*agent) as usize as u32;
    let b = core::ptr::from_ref(&*other) as usize as u32;
    let stop_args = [0x0000_0123u32, 7];
    let ctype_args = [0x0000_0456u32, 7];
    let turn = |agent: u32, leg: u32| [0x0777_0000u32, agent, 7, 1, leg];
    ORIG_STOP.store(fake_stop as *const () as usize as u32, Ordering::SeqCst);
    ORIG_CTYPE.store(fake_ctype as *const () as usize as u32, Ordering::SeqCst);
    ORIG_TURN.store(fake_turn as *const () as usize as u32, Ordering::SeqCst);
    bind_kill(&TEST_KILL);
    TEST_KILL.store(0, Ordering::SeqCst);
    IDENT.bind(CAR);
    let sc = scope();
    sc.arm(HeadMode::Both);
    sc.observe(veh, CAR, tid);
    let _ = CELLS_LIVE.take();

    // H1. Armed but outside a frame: every stub a pass-through (the tail
    // jump: the fake returns straight to the probe); the record dropped.
    REC.set(a, 0);
    call(0, GEOM, a, 1, &stop_args, 0x1234_5600, "H1 stop");
    REC.set(a, 0);
    call(1, GEOM, a, 1, &ctype_args, 2, "H1 ctype");
    REC.set(a, 0);
    agent[0x40 / 4] = 0x80;
    call(2, veh, a, 1, &turn(a, 0), 0, "H1 turn");
    assert_eq!(rec().0, 0);
    assert_eq!(agent[0x40 / 4], 0x80, "H1: no write");
    only(&[(C::Inactive, 3)], "H1");

    assert!(sc.begin(veh, tid, false, || GEOM));

    // H2. The stop query: go at leg 0 (counter 1) records (a, 0); the upper
    // bytes of eax are not the answer; a stop drops it; leg 2 records 2.
    call(0, GEOM, a, 1, &stop_args, 0x1234_5600, "H2 go");
    assert_eq!(rec(), (a, 0));
    call(0, GEOM, a, 1, &stop_args, 0x0000_0001, "H2 stop");
    assert_eq!(rec().0, 0);
    call(0, GEOM, a, 3, &stop_args, 0, "H2 leg 2");
    assert_eq!(rec(), (a, 2));
    only(&[(C::Queries, 3), (C::Go, 2), (C::GoLeg0, 1)], "H2");

    // H3. A green head car, plain control type: released at 0x73018b.
    agent[0x40 / 4] = 0x80 | 0x8;
    agent[0x15c / 4] = 0;
    call(0, GEOM, a, 1, &stop_args, 0, "H3 go");
    call(1, GEOM, a, 0, &ctype_args, 2, "H3 ctype");
    assert_eq!(agent[0x40 / 4], 0x200 | 0x8, "H3: bit 7 -> bit 9");
    assert_eq!(rec().0, 0, "H3: consumed");
    assert_eq!(RING_LIVE.len(), 1);
    only(
        &[
            (C::Queries, 1),
            (C::Go, 1),
            (C::GoLeg0, 1),
            (C::CtypeCalls, 1),
            (C::EvalPlain, 1),
            (C::CandPlain, 1),
            (C::SignalPlain, 1),
        ],
        "H3",
    );

    // H4. A merge hold at control type 4: the record goes on to 0x7301ae,
    // which releases bit 8 (no bit 9); eax of each original returned.
    agent[0x40 / 4] = 0x100;
    call(0, GEOM, a, 1, &stop_args, 0, "H4 go");
    call(1, GEOM, a, 0, &ctype_args, 4, "H4 ctype 4");
    assert_eq!(rec(), (a, 0), "H4: kept");
    call(2, veh, a, 0, &turn(a, 0), 0x0BAD_0000, "H4 turn");
    assert_eq!(agent[0x40 / 4], 0, "H4: bit 8 cleared");
    assert_eq!(rec().0, 0);
    only(
        &[
            (C::Queries, 1),
            (C::Go, 1),
            (C::GoLeg0, 1),
            (C::CtypeCalls, 1),
            (C::Ctype45, 1),
            (C::TurnCalls, 1),
            (C::EvalTurn, 1),
            (C::CandTurn, 1),
            (C::MergeTurn, 1),
        ],
        "H4",
    );

    // H5. Withheld at 0x7301ae: blocked, leg argument 1, leg disagreement,
    // a moving car, a record of another agent. No write in any.
    agent[0x40 / 4] = 0x80;
    for (counter, leg_arg, ret, v, arg, cell, what) in [
        (1u32, 0u32, 1u32, 0u32, a, C::Blocked, "H5 blocked"),
        (2, 1, 0, 0, a, C::LegNot0, "H5 leg 1"),
        (2, 0, 0, 0, a, C::LegDisagree, "H5 disagree"),
        (1, 0, 0, 3.0f32.to_bits(), a, C::Moving, "H5 moving"),
        (1, 0, 0, 0, b, C::NoRecord, "H5 other agent"),
    ] {
        agent[0x15c / 4] = v;
        call(0, GEOM, a, counter, &stop_args, 0, what);
        call(1, GEOM, a, 0, &ctype_args, 5, what);
        call(2, veh, a, 0, &turn(arg, leg_arg), ret, what);
        assert_eq!(agent[0x40 / 4], 0x80, "{what}: no write");
        assert_eq!(rec().0, 0, "{what}: consumed");
        let go0 = u32::from(counter == 1);
        only(
            &[
                (C::Queries, 1),
                (C::Go, 1),
                (C::GoLeg0, go0),
                (C::CtypeCalls, 1),
                (C::Ctype45, 1),
                (C::TurnCalls, 1),
                (cell, 1),
            ],
            what,
        );
    }
    agent[0x15c / 4] = 0;

    // H6. Withheld at 0x73018b: leg 2, a moving car, ebp not the record.
    call(0, GEOM, a, 3, &stop_args, 0, "H6 leg");
    call(1, GEOM, a, 0, &ctype_args, 2, "H6 leg");
    agent[0x15c / 4] = 1;
    call(0, GEOM, a, 1, &stop_args, 0, "H6 moving");
    call(1, GEOM, a, 0, &ctype_args, 2, "H6 moving");
    agent[0x15c / 4] = 0;
    call(0, GEOM, a, 1, &stop_args, 0, "H6 other");
    call(1, GEOM, b, 0, &ctype_args, 2, "H6 other");
    assert_eq!(agent[0x40 / 4], 0x80);
    only(
        &[
            (C::Queries, 3),
            (C::Go, 3),
            (C::GoLeg0, 2),
            (C::CtypeCalls, 3),
            (C::LegNot0, 1),
            (C::Moving, 1),
            (C::NoRecord, 1),
        ],
        "H6",
    );

    // H7. The argument decides at 0x7301ae; ebp is only counted.
    call(0, GEOM, a, 1, &stop_args, 0, "H7 go");
    call(1, GEOM, a, 0, &ctype_args, 5, "H7 ctype");
    call(2, veh, b, 0, &turn(a, 0), 0, "H7 turn");
    assert_eq!(agent[0x40 / 4], 0x200);
    assert_eq!(CELLS_LIVE.get(C::AgentNotEbp), 1);
    assert_eq!(CELLS_LIVE.get(C::SignalTurn), 1);
    let _ = CELLS_LIVE.take();

    // H8. Count and the single-kind modes: the decision, no write where
    // the mode does not release.
    for (mode, flags, want) in [
        (HeadMode::Count, 0x80u32, 0x80u32),
        (HeadMode::Merge, 0x80, 0x80),
        (HeadMode::Signal, 0x80, 0x200),
        (HeadMode::Signal, 0x100, 0x100),
        (HeadMode::Merge, 0x100, 0),
        (HeadMode::Count, 0x100, 0x100),
    ] {
        STATE.mode.store(mode as u32, Ordering::SeqCst);
        agent[0x40 / 4] = flags;
        call(0, GEOM, a, 1, &stop_args, 0, "H8 go");
        call(1, GEOM, a, 0, &ctype_args, 4, "H8 ctype");
        call(2, veh, a, 0, &turn(a, 0), 0, "H8 turn");
        assert_eq!(agent[0x40 / 4], want, "{mode:?} {flags:#x}");
    }
    STATE.mode.store(HeadMode::Both as u32, Ordering::SeqCst);
    let _ = CELLS_LIVE.take();
    RING_LIVE.clear();

    // H9. Kill switch, another geometry / object, another thread: pass-
    // throughs; only another thread leaves the record alone.
    agent[0x40 / 4] = 0x80;
    TEST_KILL.store(3, Ordering::SeqCst);
    REC.set(a, 0);
    call(1, GEOM, a, 0, &ctype_args, 2, "H9 kill");
    assert_eq!(rec().0, 0);
    TEST_KILL.store(0, Ordering::SeqCst);
    REC.set(a, 0);
    call(0, GEOM + 4, a, 1, &stop_args, 0, "H9 other geom");
    assert_eq!(rec().0, 0);
    REC.set(a, 0);
    call(2, veh + 0x1000, a, 0, &turn(a, 0), 0, "H9 other this");
    assert_eq!(rec().0, 0);
    IDENT.main_tid.store(tid ^ 1, Ordering::SeqCst);
    REC.set(a, 0);
    call(1, GEOM, a, 0, &ctype_args, 2, "H9 thread");
    assert_eq!(rec(), (a, 0), "another thread never touches the record");
    IDENT.main_tid.store(tid, Ordering::SeqCst);
    assert_eq!(agent[0x40 / 4], 0x80, "H9: no write");
    only(&[(C::Inactive, 1), (C::OtherThis, 2), (C::Thread, 1)], "H9");

    // H10 (§36.52). The red marks of `redline`: with STATE.red set, a stop
    // answer at leg 0 marks ebp with the sub-step serial, `al` (and the
    // whole eax) returned untouched, every register and the stack as
    // `call` checks them; leg 2 is counted, not marked; a go answer is the
    // record as before; with STATE.red clear nothing is marked. Both in the
    // shared mode (signal+merge) and in the watch mode.
    {
        use crate::micro_step::{
            C_RL_FULL, C_RL_MARKED, C_RL_OTHER_LEG, CELLS_LIVE as MC, RED, redline::Red,
        };
        let serial = crate::delay_count::CLOCK.now().1;
        assert_ne!(serial, 0);
        let mc = |c: usize| MC.cells[c].load(Ordering::SeqCst);
        for mode in [HeadMode::Both, HeadMode::Watch] {
            STATE.mode.store(mode as u32, Ordering::SeqCst);
            RED.clear();
            let _ = MC.take();
            STATE.red.store(0, Ordering::SeqCst);
            call(0, GEOM, a, 1, &stop_args, 0x1234_5601, "H10 red off");
            assert_eq!(RED.red(a, serial), Red::None, "{mode:?}: red off");
            STATE.red.store(1, Ordering::SeqCst);
            call(0, GEOM, a, 1, &stop_args, 0x1234_5601, "H10 stop leg 0");
            assert_eq!(RED.red(a, serial), Red::Now, "{mode:?}: marked");
            assert_eq!(RED.red(a, serial.wrapping_add(1)), Red::Older);
            call(0, GEOM, b, 3, &stop_args, 0x0000_00ff, "H10 stop leg 2");
            assert_eq!(RED.red(b, serial), Red::None, "{mode:?}: leg 2");
            call(0, GEOM, b, 1, &stop_args, 0x7700_0000, "H10 go");
            assert_eq!(rec(), (b, 0), "{mode:?}: the go record as before");
            assert_eq!(RED.red(b, serial), Red::None, "{mode:?}: go");
            assert_eq!(agent[0x40 / 4], 0x80, "{mode:?}: no game write");
            assert_eq!(
                (mc(C_RL_MARKED), mc(C_RL_OTHER_LEG), mc(C_RL_FULL)),
                (1, 1, 0),
                "{mode:?}"
            );
            only(&[(C::Queries, 4), (C::Go, 1), (C::GoLeg0, 1)], "H10");
        }
        STATE.red.store(0, Ordering::SeqCst);
        STATE.mode.store(HeadMode::Both as u32, Ordering::SeqCst);
        RED.clear();
        let _ = MC.take();
    }

    // H11 (§36.58). The decision census armed: the stop query and the
    // gate call its body after the original; eax, the registers, the stack
    // and every head-release cell are as with the census off; the census
    // records the walk (exitClear go, stop go, gate hold) of a real entry.
    {
        use crate::decision_census::{self as dcn, R_WALK};
        STATE.mode.store(HeadMode::Count as u32, Ordering::SeqCst);
        let mut ent = Box::new([0u32; 8]);
        ent[0x10 / 4] = 7;
        let e = core::ptr::from_ref(&*ent) as usize as u32;
        let raw = |x: u32| -> u32 {
            // SAFETY: the test's own entry box (and nothing else is read).
            unsafe { core::ptr::read_unaligned(x as usize as *const u32) }
        };
        let cen = dcn::live_state();
        cen.arm();
        // Outside a census piece: counted, nothing else.
        call(0, GEOM, a, 1, &stop_args, 0x1234_5601, "H11 no piece");
        assert_eq!(dcn::CELLS_LIVE.get(dcn::C_NO_PIECE), 1);
        only(&[(C::Queries, 1)], "H11 no piece");
        cen.frame_begin(true, 2, 0x2_0000);
        cen.piece_begin(0x1_0000);
        let _ = cen.walk_exit(&raw, &[e, a, 7, 1, 0, 0, 0, 0], 1);
        call(0, GEOM, a, 1, &[0x123, 7], 0x1234_5600, "H11 stop go");
        call(2, veh, a, 1, &[e, a, 7, 1, 0], 0x0BAD_0001, "H11 gate hold");
        only(
            &[
                (C::Queries, 1),
                (C::Go, 1),
                (C::GoLeg0, 1),
                (C::TurnCalls, 1),
                (C::Blocked, 1),
            ],
            "H11: the head release's cells as without the census",
        );
        let w = dcn::RECS.rec(7).map_or(0, |r| r.get(R_WALK));
        assert_eq!(w, 1 | (7 << 8) | (3 << 12), "H11: the pending walk");
        assert_eq!(dcn::CELLS_LIVE.get(dcn::C_WALK_CURSOR), 0);
        cen.frame_end();
        let st = dcn::STATS.snapshot();
        assert_eq!(st.get(dcn::kc(dcn::K_WALK_GATE, dcn::KC_FIRST_HOLD)), 1);
        assert_eq!(st.get(dcn::kc(dcn::K_WALK_STOP, dcn::KC_FIRST_GO)), 1);
        cen.unbind();
        dcn::STATS.reset();
        STATE.mode.store(HeadMode::Both as u32, Ordering::SeqCst);
        drop(ent);
    }

    // H12 (§36.58.11). The walk freeze through the stubs: at piece 2 the stop
    // query of car a and the gate of car b, held by them at piece 1 at the
    // same leg, return the hold (al = 1, upper bytes kept); the head release
    // goes on with the hold (no go record, blocked).
    {
        use crate::decision_census::{self as dcn, FZ_WALK_EXIT, fzc};
        STATE.mode.store(HeadMode::Count as u32, Ordering::SeqCst);
        let mut ent = Box::new([0u32; 8]);
        let mut ent2 = Box::new([0u32; 8]);
        ent[0x10 / 4] = 7;
        ent2[0x10 / 4] = 8;
        let e = core::ptr::from_ref(&*ent) as usize as u32;
        let e2 = core::ptr::from_ref(&*ent2) as usize as u32;
        let raw = |x: u32| -> u32 {
            // SAFETY: the test's own entry boxes (and nothing else is read).
            unsafe { core::ptr::read_unaligned(x as usize as *const u32) }
        };
        let cen = dcn::live_state();
        cen.arm_with(dcn::FREEZE_WALK);
        cen.frame_begin(true, 2, 0x2_0000);
        for piece in 1..=2u32 {
            cen.piece_begin(0x1_0000);
            let _ = cen.walk_exit(&raw, &[e, a, 7, 1, 0, 0, 0, 0], 1);
            if piece == 1 {
                call(0, GEOM, a, 1, &[0x123, 7], 0x0000_7701, "H12 stop hold");
            } else {
                call_expect(
                    0,
                    GEOM,
                    a,
                    1,
                    &[0x123, 7],
                    0x0000_7700,
                    0x0000_7701,
                    "H12 stop forced",
                );
            }
            let _ = cen.walk_exit(&raw, &[e2, b, 8, 0, 0, 0, 0, 0], 1);
            call(0, GEOM, b, 1, &[0x124, 8], 0, "H12 stop go b");
            if piece == 1 {
                call(
                    2,
                    veh,
                    b,
                    1,
                    &[e2, b, 8, 0, 0],
                    0x0BAD_0001,
                    "H12 gate hold",
                );
            } else {
                call_expect(
                    2,
                    veh,
                    b,
                    1,
                    &[e2, b, 8, 0, 0],
                    0x0BAD_0000,
                    0x0BAD_0001,
                    "H12 gate forced",
                );
            }
            only(
                &[
                    (C::Queries, 2),
                    (C::Go, 1),
                    (C::GoLeg0, 1),
                    (C::TurnCalls, 1),
                    (C::Blocked, 1),
                ],
                "H12: the head release sees the hold at both pieces",
            );
        }
        cen.frame_end();
        let st = dcn::STATS.snapshot();
        for fz in [FZ_WALK_EXIT + 1, FZ_WALK_EXIT + 2] {
            assert_eq!(st.get(fzc(fz, false) + 1), 1, "H12 forced {fz}");
            assert_eq!(st.get(fzc(fz, true) + 1), 1, "H12 withheld {fz}");
        }
        cen.unbind();
        dcn::STATS.reset();
        STATE.mode.store(HeadMode::Both as u32, Ordering::SeqCst);
        drop(ent);
        drop(ent2);
    }

    sc.end(true, &|_| None);
    sc.disarm();
    assert_eq!(rec().0, 0);
    let _ = CELLS_LIVE.take();
    IDENT.unbind();
    crate::head_release::STATS.reset();
    ORIG_STOP.store(0, Ordering::SeqCst);
    ORIG_CTYPE.store(0, Ordering::SeqCst);
    ORIG_TURN.store(0, Ordering::SeqCst);
    drop(other);
    drop(agent);
}
