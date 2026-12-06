//! §36.56: host tests of the rule `unblock`: the walk's B\* record (one
//! call, one sub-step), the 80-bit arc, the room, the parse rules and the
//! line.

use super::*;
use crate::micro_step::unblock;
use crate::micro_step::unblock::{
    Rec, S_AGENT, SETS, UnblockLine, W_ACCEPT_B, W_AGAIN, W_BAD_ROOM, W_BSTAR, W_CALLS, W_FULL,
    W_NO_B, W_OTHER_A, W_REFUSED, W_STORED, W_TWICE, WALK_CELLS, WAYS, Walk, f80_to_f64, room_gap,
    set_of,
};

/// Agents of one set, `n` of them, from `start` on (4-byte aligned).
fn same_set(n: usize, start: u32) -> Vec<u32> {
    let want = set_of(start);
    (0..)
        .map(|i: u32| start + 4 * i)
        .filter(|a| set_of(*a) == want)
        .take(n)
        .collect()
}

/// What the arc stub writes after its call through, while the flag is set
/// (B* = `b`, A = `a`, cursor, id, occ, room, needed, arc_end, rear, the
/// arc as 80 bits).
#[allow(clippy::too_many_arguments)]
pub(super) fn arc_writes(w: &Walk, a: u32, b: u32, bid: u32, room: f32, needed: f32, arc: f32) {
    let c = &w.call;
    if c.in_walk.load(Ordering::Relaxed) == 0 {
        return;
    }
    c.set.fetch_add(1, Ordering::Relaxed);
    c.agent.store(a, Ordering::Relaxed);
    c.bstar.store(b, Ordering::Relaxed);
    c.cursor.store(0x0700_0014 + 20 * bid, Ordering::Relaxed);
    c.bid.store(bid, Ordering::Relaxed);
    c.occ.store(0.0f32.to_bits(), Ordering::Relaxed);
    c.room.store(room.to_bits(), Ordering::Relaxed);
    c.needed.store(needed.to_bits(), Ordering::Relaxed);
    c.arc_end.store(50.0f32.to_bits(), Ordering::Relaxed);
    c.rear.store(2.0f32.to_bits(), Ordering::Relaxed);
    let (lo, hi) = f80_of(f64::from(arc));
    c.arc[0].store(lo as u32, Ordering::Relaxed);
    c.arc[1].store((lo >> 32) as u32, Ordering::Relaxed);
    c.arc[2].store(u32::from(hi), Ordering::Relaxed);
}

/// The 80-bit form of a normal `f64` (the test's own encoder).
fn f80_of(x: f64) -> (u64, u16) {
    if x == 0.0 {
        return (0, if x.is_sign_negative() { 0x8000 } else { 0 });
    }
    let b = x.to_bits();
    let sign = ((b >> 63) as u16) << 15;
    let e = ((b >> 52) & 0x7FF) as i32 - 1023 + 16383;
    let m = (b & ((1 << 52) - 1)) << 11 | 1 << 63;
    (m, sign | e as u16)
}

/// The size, the call slot's scope (one call), the serial (one sub-step),
/// and every walk outcome: stored, accepted behind B*, refused with no B*
/// (a stale B* of an earlier call never reported), another requester, the
/// room not below `needed`, a full set, an implausible agent, two records
/// in one call, the "refused again" check.
#[test]
fn the_record_lives_one_call_and_one_sub_step() {
    static W: Walk = Walk::new();
    assert_eq!((SETS, WAYS), (2048, 2));
    assert_eq!(core::mem::size_of_val(&W.sets), 256 * 1024, ".bss");
    assert_eq!(core::mem::align_of::<Walk>(), 64, "a set on one line");
    let (a, b) = (0x0100_0000u32, 0x0300_0000u32);
    let take = || W.take();
    // Off: the flag is never set, nothing is counted.
    W.arm(false);
    W.walk_pre();
    assert_eq!(W.call.in_walk.load(Ordering::Relaxed), 0);
    arc_writes(&W, a, b, 31, 12.0, 9.0, 45.0);
    W.walk_post(a, 0, 5);
    assert_eq!(take(), [0; WALK_CELLS]);
    assert_eq!(W.find(a, 5), None);
    // On: refused behind B* -> stored for this sub-step only.
    W.arm(true);
    W.walk_pre();
    assert_eq!(W.call.in_walk.load(Ordering::Relaxed), 1);
    arc_writes(&W, a, b, 31, 12.0, 9.0, 45.0);
    W.walk_post(a, 0x1234_5600, 5);
    assert_eq!(W.call.in_walk.load(Ordering::Relaxed), 0, "closed");
    let r = W.find(a, 5).expect("stored");
    assert_eq!(
        (r.bstar, r.bid, r.bentry),
        (b, 31, 0x0700_0014 + 20 * 31 - 0x14)
    );
    // room 12 - fround32((50 - 45) + 0) - |2| - 0.001
    assert_eq!(r.room, 12.0 - 5.0 - 2.0 - 1e-3);
    assert_eq!(r.occ, 0.0);
    assert_eq!(W.find(a, 6), None, "the next sub-step");
    assert_eq!(W.find(a, 4), None);
    assert_eq!(W.find(a + 4, 5), None, "another car");
    assert_eq!(W.find(a, 0), None);
    let c = take();
    assert_eq!(
        (c[W_CALLS], c[W_REFUSED], c[W_BSTAR], c[W_STORED]),
        (1, 1, 1, 1)
    );
    // One call: an accept behind B1, then (a later leg of the same walk) a
    // refusal with no B*: the stale B1 is never reported.
    W.arm(true);
    W.walk_pre();
    arc_writes(&W, a, b, 31, 30.0, 9.0, 45.0);
    W.walk_post(a, 1, 5);
    W.walk_pre();
    W.walk_post(a, 0, 5);
    assert_eq!(W.find(a, 5), None, "Q19 §3 case 1");
    let c = take();
    assert_eq!(
        (
            c[W_CALLS],
            c[W_ACCEPT_B],
            c[W_REFUSED],
            c[W_NO_B],
            c[W_STORED]
        ),
        (2, 1, 1, 1, 0)
    );
    // A slot written outside the walk's call (another exitClear caller):
    // the flag is clear, the post of the next walk call sees nothing.
    W.call.in_walk.store(0, Ordering::Relaxed);
    arc_writes(&W, a, b, 31, 12.0, 9.0, 45.0);
    W.walk_pre();
    W.walk_post(a, 0, 5);
    assert_eq!(W.find(a, 5), None, "Q19 §3 case 2");
    // Another requester, the room above needed, two records.
    W.walk_pre();
    arc_writes(&W, a + 4, b, 31, 12.0, 9.0, 45.0);
    W.walk_post(a, 0, 5);
    W.walk_pre();
    arc_writes(&W, a, b, 31, 30.0, 9.0, 45.0);
    W.walk_post(a, 0, 5);
    W.walk_pre();
    arc_writes(&W, a, b, 31, f32::NAN, 9.0, 45.0);
    W.walk_post(a, 0, 5);
    W.walk_pre();
    arc_writes(&W, a, b, 31, 12.0, 9.0, 45.0);
    arc_writes(&W, a, b, 31, 12.0, 9.0, 45.0);
    W.walk_post(a, 0, 5);
    let c = take();
    assert_eq!(
        (c[W_OTHER_A], c[W_BAD_ROOM], c[W_TWICE], c[W_STORED]),
        (1, 2, 1, 1)
    );
    // A full set; an implausible agent.
    W.arm(true);
    let v = same_set(WAYS + 1, 0x0200_0000);
    for x in &v {
        W.walk_pre();
        arc_writes(&W, *x, b, 31, 12.0, 9.0, 45.0);
        W.walk_post(*x, 0, 9);
    }
    assert!(v[..WAYS].iter().all(|x| W.find(*x, 9).is_some()));
    assert_eq!(W.find(v[WAYS], 9), None, "full");
    W.walk_pre();
    arc_writes(&W, 0x10, b, 31, 12.0, 9.0, 45.0);
    W.walk_post(0x10, 0, 9);
    let c = take();
    assert_eq!((c[W_STORED], c[W_FULL]), (WAYS as u32, 2));
    // The next sub-step: the old records are free slots.
    W.walk_pre();
    arc_writes(&W, v[WAYS], b, 31, 12.0, 9.0, 45.0);
    W.walk_post(v[WAYS], 0, 10);
    assert!(W.find(v[WAYS], 10).is_some());
    // Refused again behind the same B* in the sub-step after a release.
    W.arm(true);
    let store = |serial: u32, bb: u32| {
        W.walk_pre();
        arc_writes(&W, a, bb, 31, 12.0, 9.0, 45.0);
        W.walk_post(a, 0, serial);
    };
    store(20, b);
    W.released(a, 20);
    store(21, b);
    assert_eq!(take()[W_AGAIN], 1);
    W.released(a, 21);
    store(22, b + 0x200);
    store(23, b);
    assert_eq!(take()[W_AGAIN], 0, "another B*, or no release");
    // The arm forgets everything.
    W.arm(true);
    assert!(
        W.sets
            .iter()
            .flat_map(|s| s.0.iter())
            .all(|s| s[S_AGENT].load(Ordering::Relaxed) == 0)
    );
    let _ = Rec {
        bstar: 0,
        bid: 0,
        bentry: 0,
        room: 0.0,
        occ: 0.0,
        u: 0.0,
        needed: 0.0,
    };
}

/// The 80-bit arc and the room from the record.
#[test]
fn the_arc_and_the_room() {
    assert_eq!(f80_to_f64(1 << 63, 0x3FFF), Some(1.0));
    assert_eq!(f80_to_f64(0xA000_0000_0000_0000, 0xC000), Some(-2.5));
    assert_eq!(f80_to_f64(0, 0), Some(0.0));
    assert_eq!(f80_to_f64(0, 0x8000).map(f64::is_sign_negative), Some(true));
    assert_eq!(f80_to_f64(1 << 63, 0x7FFF), None, "infinity");
    assert_eq!(f80_to_f64(0xC000_0000_0000_0000, 0x7FFF), None, "NaN");
    assert_eq!(f80_to_f64(1 << 62, 0x3FFF), None, "unnormal");
    assert_eq!(f80_to_f64(1 << 63, 0x3FFF + 2000), None, "beyond f64");
    for x in [44.75f64, 0.125, 1234.5678, -3.0, 1e-30] {
        let (lo, hi) = f80_of(x);
        assert_eq!(f80_to_f64(lo, hi), Some(x), "{x}");
    }
    // The smaller of Q19's two readings, less 1 mm.
    let r = room_gap(30.0, 52.0, 44.75, 1.5, 2.5).expect("finite");
    let x = (52.0f64 - 44.75 + 1.5) as f32;
    assert_eq!(r, 30.0 - x - 2.5 - 1e-3);
    assert_eq!(room_gap(30.0, 52.0, 44.75, 1.5, -2.5), Some(r), "|rear|");
    assert!(r < 30.0 - x + 2.5, "below the listing's reading");
    assert_eq!(room_gap(f32::NAN, 52.0, 44.75, 0.0, 2.5), None);
    assert_eq!(room_gap(30.0, 52.0, f64::NAN, 0.0, 2.5), None);
    assert_eq!(room_gap(30.0, 52.0, 44.75, 0.0, f32::INFINITY), None);
}

fn line_car(m: &FakeMem, a: u32, rec: u32, e: u32) {
    veh(m);
    car(m, a, rec, e, 7);
    m.wr(a + f::FLAGS, 0x11);
    m.f(a + f::V, 300.0);
    m.f(a + f::GAP, 30.0);
}

pub(super) fn arm(x: &Micro<'_>, rules: u32) {
    x.arm(&MicroConfig {
        mode: MicroMode::On,
        target: 1.0 / 90.0,
        rules,
        ..MicroConfig::OFF
    });
}

/// R1 counts the line-bound cars with and without a record of this
/// sub-step (one probe); the walk counters join the frame's cells at the
/// fold; the arm sets the walk's switch from the rule.
#[test]
fn r1_counts_records_and_the_fold_adds_the_walk() {
    let x = micro!();
    let m = FakeMem::default();
    let (a, rec, e) = (0x0100_0000u32, 0x0200_0000u32, 0x0400_0014u32);
    let orig = || {};
    arm(&x, RULES_DEFAULT);
    assert!(!x.ub.on(), "off without the rule");
    arm(&x, RULES_DEFAULT | RULE_UNBLOCK);
    assert!(x.ub.on());
    line_car(&m, a, rec, e);
    assert!(x.r1_at(&m, &orig, VEH, a, rec, e, 5));
    x.ub.walk_pre();
    arc_writes(x.ub, a, 0x0300_0000, 31, 12.0, 9.0, 45.0);
    x.ub.walk_post(a, 0, 6);
    line_car(&m, a, rec, e);
    assert!(x.r1_at(&m, &orig, VEH, a, rec, e, 6));
    assert_eq!((x.cells.get(C_UB_REC), x.cells.get(C_UB_NOREC)), (1, 1));
    x.fold();
    let s = x.stats.snapshot();
    assert_eq!(
        (
            s.get(C_UB_W + W_CALLS),
            s.get(C_UB_W + W_STORED),
            s.get(C_UB_REC)
        ),
        (1, 1, 1)
    );
    x.disarm();
    assert!(!x.ub.on());
}

/// The name, its bit, `all`, the list shown, the valid masks (alone, with
/// `redline`, with `noline`, in `count`), and the refusal without the
/// micro step.
#[test]
fn unblock_parses_alone_and_with_the_line_rules() {
    assert_eq!(RULE_UNBLOCK, 1 << 15, "after redline");
    assert_eq!(parse_rules("unblock"), Ok(RULE_UNBLOCK));
    assert_eq!(
        parse_rules("gen,path,flags,UNBLOCK"),
        Ok(RULES_DEFAULT | RULE_UNBLOCK)
    );
    assert_eq!(RULES_ALL & RULE_UNBLOCK, 0, "not in all");
    assert_eq!(RULES_DEFAULT & RULE_UNBLOCK, 0, "not in the default");
    assert_ne!(RULES_KNOWN & RULE_UNBLOCK, 0);
    assert_eq!(RULES_NEED_GEN & RULE_UNBLOCK, 0, "no gen needed");
    assert_eq!(
        format!("{}", RuleList(RULES_DEFAULT | RULE_UNBLOCK | RULE_REDLINE)),
        "gen+path+flags+redline+unblock"
    );
    let cs = crate::car_step::CarStepConfig::default();
    let p = |pairs: &[(&str, &str)]| MicroConfig::from_env(env(pairs), false, &cs, false);
    for (v, mask) in [
        ("unblock", RULE_UNBLOCK),
        ("unblock,redline", RULE_UNBLOCK | RULE_REDLINE),
        ("unblock,noline", RULE_UNBLOCK | RULE_NOLINE),
        ("gen,path,flags,unblock", RULES_DEFAULT | RULE_UNBLOCK),
    ] {
        let c = p(&[(MICRO_STEP_ENV, "0.0125"), (MICRO_RULES_ENV, v)]).unwrap();
        assert_eq!(c.rules, mask, "{v}");
    }
    let c = p(&[
        (MICRO_STEP_ENV, "0.0125"),
        (MICRO_RULES_ENV, "gen,path,flags,unblock"),
    ])
    .unwrap();
    assert_eq!(
        format!("{c}"),
        "on (small step 0.0125 dt), rules gen+path+flags+unblock"
    );
    let c = p(&[(MICRO_STEP_ENV, "count"), (MICRO_RULES_ENV, "unblock")]).unwrap();
    assert_eq!(c.rules, RULE_UNBLOCK, "count takes it too");
    let e = p(&[(MICRO_RULES_ENV, "unblock")]).unwrap_err();
    assert_eq!(e.problem, MicroEnvProblem::RulesAlone);
    assert_eq!(
        e.to_string(),
        "SC13_MICRO_RULES=\"unblock\": only with SC13_MICRO_STEP (count or a small step)"
    );
    let e = p(&[(MICRO_STEP_ENV, "0.0125"), (MICRO_RULES_ENV, "unblocked")]).unwrap_err();
    assert_eq!(
        e.to_string(),
        "SC13_MICRO_RULES=\"unblocked\": expected all, none or a comma list of gen, path, other, flags, predict, lane, lanelead, startpredict, redline, unblock, rollhold (diagnostic: noline, why, freecount)"
    );
}

/// The line verbatim with an example, and its bound.
#[test]
fn the_unblock_line() {
    let mut s = MicroSnapshot::default();
    for (i, v) in [
        (W_CALLS, 40_000u64),
        (W_REFUSED, 9_000),
        (W_BSTAR, 6_000),
        (W_STORED, 5_950),
        (W_FULL, 3),
        (W_BAD_ROOM, 47),
        (W_OTHER_A, 0),
        (W_NO_B, 3_000),
        (W_ACCEPT_B, 2_500),
        (W_TWICE, 0),
        (W_AGAIN, 12),
    ] {
        s.cells[C_UB_W + i] = v;
    }
    // with a record = flips (released + beyond) + no flip + guards.
    s.cells[C_UB_REC] = 5_553;
    s.cells[C_UB_NOREC] = 2_300;
    for (n, v) in [700u64, 900, 300, 40, 260, 120, 80].iter().enumerate() {
        s.cells[C_UB_FLIP + n] = *v;
    }
    for (n, v) in [800u64, 500, 250, 150].iter().enumerate() {
        s.cells[C_UB_NOFLIP + n] = *v;
    }
    for (n, v) in [400u64, 380, 300, 260, 210, 0, 0, 0, 0, 0, 0]
        .iter()
        .enumerate()
    {
        s.cells[C_UB_AT + n] = *v;
    }
    s.cells[C_UB_BEYOND] = 850;
    for (n, v) in [2u64, 1, 310, 640, 0, 120, 380].iter().enumerate() {
        s.cells[C_UB_GUARD + n] = *v;
    }
    s.cells[C_UB_RELEASED] = 1_550;
    s.cells[C_UB_FOLLOW] = 420;
    s.cells[C_UB_BWALL] = 730;
    assert_eq!(
        UnblockLine(&s).to_string(),
        "walk 0x730051 calls 40000: refused 9000 (behind a stopped B* 6000: stored 5950, not stored 3, room not usable 47, other A 0; no stopped B* (box block or moving room) 3000), accepted behind B* 2500, two B* in a call 0; 0x733ada line-bound with a record 5553, without 2300; B* flips: free at A 700, started (its row) 900, start (its leader's row) 300, start (prediction) 40, helped (released or > 10) 260, coarse v' > 10 120, replica v' > 10 80; no flip: stays stopped (its C ran) 800, stays stopped (replica) 500, standing follower not started 250, helped later (not predicted) 150; release at small step 2..12 [400 380 300 260 210 0 0 0 0 0 0], beyond the step 850; guards: B* not found 2, B*'s row another entry 1, moving cars before B* 310, may reach its line 640, k = 1 or no row 0, B* or a car ahead may stop 120, room after the flip <= needed 380; released 1550 (followed B* 420, B*'s travel unknown: a wall 730); refused again behind the same B* after a release 12"
    );
    let s = MicroSnapshot {
        cells: [u64::MAX; CELLS],
        ..MicroSnapshot::default()
    };
    let n = format!(
        "micro_step unblock hour (game min 4294967295 -> 4294967295): {}",
        UnblockLine(&s)
    )
    .len();
    assert!(n < 1_900, "{n}");
}

// ---------------------------------------------------------------------------
// The rule at R1 (§36.56 item 2).

const XA: u32 = 0x0100_0000;
const XREC: u32 = 0x0200_0000;
const XE: u32 = 0x0400_0014;
/// B*: its agent (a node of the agent map at `B - 4`), `transIdx`, record.
const B: u32 = 0x0110_0004;
const BID: u32 = 9;
const BREC_BASE: u32 = 0x0300_0000;
/// B*'s entry, as the walk's cursor gives it ([`arc_writes`]).
const BENTRY: u32 = 0x0700_0014 + 20 * BID - 0x14;
/// B*'s leader (a standing follower's).
const LA: u32 = 0x0120_0000;
const LTI: u32 = 11;

/// X line-bound (bits 0 and 4) at `d0` m from its line at 300 m/dt; B* a
/// car of the exit lane in the agent map with its trip record; the walk's
/// record of sub-step `stamp` (U 25, B*'s rear about 3 m past the entry,
/// needed 9, occ `occ`), and M holding B* alone.
fn scene(x: &Micro<'_>, m: &FakeMem, d0: f32, stamp: u32, occ: f32) {
    veh(m);
    car(m, XA, XREC, XE, 7);
    m.wr(XA + f::FLAGS, 0x11);
    m.f(XA + f::V, 300.0);
    m.f(XA + f::GAP, d0);
    car(m, B, BREC_BASE + BID * 0x5c, BENTRY, BID);
    super::rules49::map_one(m, BID, B);
    // The trips object: [veh+0xc] -> +0x14 = the record base.
    m.wr(VEH + 0xc, 0x0600_0000);
    m.wr(0x0600_0000 + 0x14, BREC_BASE);
    // The exit lane's vector M (B*'s leg 0x42: link 0x21, dir 0) with B*
    // alone.
    let lt = 0x0800_0000u32;
    m.wr(VEH + 0x110, lt);
    m.wr(VEH + 0x114, lt + 0x22 * 0x38);
    m.wr(lt + 0x21 * 0x38 + 0x18, BENTRY);
    m.wr(lt + 0x21 * 0x38 + 0x1c, BENTRY + 20);
    // U 25, B*'s rear 3 m past the lane's entry (room 25 - (50 - 30) - 2):
    // refused (needed 9); once B* moves, 25 - 7.2 > 9.
    x.ub.walk_pre();
    arc_writes(x.ub, XA, B, BID, 25.0, 9.0, 30.0);
    x.ub.call.occ.store(occ.to_bits(), Ordering::Relaxed);
    x.ub.walk_post(XA, 0, stamp);
}

/// B*'s state: flags, `v`, A's target and brake.
fn bstar(m: &FakeMem, flags: u32, v: f32, tgt: f32, brake: f32) {
    use super::super::predict::p;
    m.wr(B + f::FLAGS, flags);
    m.f(B + f::V, v);
    m.f(B + p::TGT, tgt);
    m.f(B + p::BRAKE, brake);
    m.f(B + f::GAP, 1.0);
}

/// B*'s row of sub-step `stamp`: entry, lane word, travel `s(1..k-1)`, `v̄`.
fn brow(x: &Micro<'_>, stamp: u32, entry: u32, lane: u32, s: &[f32], vbar: f32) {
    let r = &x.track.rows[BID as usize];
    r[T_ENTRY].store(entry, Ordering::Relaxed);
    r[T_GEN].store(stamp, Ordering::Relaxed);
    r[T_LANE].store(lane, Ordering::Relaxed);
    for (w, v) in r[T_PATH..].iter().zip(s) {
        w.store(v.to_bits(), Ordering::Relaxed);
    }
    r[T_VBAR].store(vbar.to_bits(), Ordering::Relaxed);
}

fn plan(x: &Micro<'_>, m: &FakeMem, stamp: u32) -> unblock::Plan {
    let r = x.ub.find(XA, stamp).expect("a record");
    let mut i = Micro::inputs(m, VEH, XA, XREC, Bind::Line, 6);
    i.envelope = false;
    x.unblock_plan(
        m,
        VEH,
        &r,
        stamp,
        &i,
        MODE_ON,
        x.state.rules.load(Ordering::Relaxed),
    )
}

fn arm_start(x: &Micro<'_>, rules: u32, start: StartMode) {
    x.arm(&MicroConfig {
        mode: MicroMode::On,
        target: 1.0 / 90.0,
        rules,
        start,
        ..MicroConfig::OFF
    });
}

/// Every branch of the flip, the guards, and the late rounding.
#[test]
fn the_flip_of_b_star_by_case() {
    use unblock::{Flip, Guard, NoFlip, Plan};
    let x = micro!();
    let m = FakeMem::default();
    let hp = H / 6.0;
    arm_start(&x, RULES_DEFAULT | RULE_UNBLOCK, StartMode::On);
    let released = |p: Plan| match p {
        Plan::Release(r, k) => (r, k),
        other => panic!("{other:?}"),
    };
    // Free at A (bit 0 clear, not helped): from small step 2 (index 1).
    scene(&x, &m, 120.0, 5, 0.0);
    bstar(&m, 0, 8.0, 605.0, 120.0);
    let (r, k) = released(plan(&x, &m, 5));
    assert_eq!((r.from, k), (1, Flip::FreeA));
    assert_eq!(r.path, [0.0; MAX_K as usize], "B*'s travel unknown: a wall");
    // gap0: the line plus the room 25 - (50 - 30) - 2 - 0.001 less G:
    // below 0, so the line itself.
    assert_eq!(r.gap0, 120.0);
    // Started in its own C (its row): the first small step faster than
    // 10 is the 4th (0.2 m in 1/90 dt = 18 m/dt); released from the 5th.
    scene(&x, &m, 120.0, 6, 0.0);
    bstar(&m, 0x5, 0.0, 0.0, 0.0);
    let s = [0.0, 0.0, 0.1, 0.3, 0.6];
    brow(
        &x,
        6,
        BENTRY,
        LANE_STARTED | LANE_HELPED | 6 << LANE_K_SHIFT,
        &s,
        1.2 / H,
    );
    let (r, k) = released(plan(&x, &m, 6));
    assert_eq!((r.from, k), (4, Flip::Started));
    assert_eq!(&r.path[..6], &[0.0, 0.0, 0.0, 0.1, 0.3, 0.6]);
    // Helped, slow, bit 0 cleared (released at an unknown small step): the
    // last small step, beyond the step.
    scene(&x, &m, 120.0, 7, 0.0);
    bstar(&m, 0x4, 6.0, 0.0, 0.0);
    brow(
        &x,
        7,
        BENTRY,
        LANE_HELPED | 6 << LANE_K_SHIFT,
        &[0.05, 0.1, 0.15, 0.2, 0.25],
        0.3 / H,
    );
    assert_eq!(plan(&x, &m, 7), Plan::Beyond(Flip::Helped));
    // Helped, slow and still bound: no flip.
    bstar(&m, 0x5, 6.0, 0.0, 0.0);
    assert_eq!(plan(&x, &m, 7), Plan::NoFlip(NoFlip::StoppedRan));
    // Its C ran without a record (the coarse step): v̄ > 10: last small
    // step; v̄ <= 10 with bit 0: no flip.
    scene(&x, &m, 120.0, 8, 0.0);
    bstar(&m, 0x1, 0.0, 605.0, 0.0);
    brow(&x, 8, BENTRY, 0, &[], 40.0);
    assert_eq!(plan(&x, &m, 8), Plan::Beyond(Flip::Coarse));
    brow(&x, 8, BENTRY, 0, &[], 8.0);
    assert_eq!(plan(&x, &m, 8), Plan::NoFlip(NoFlip::StoppedRan));
    // The row of this sub-step is another entry's: refused.
    brow(&x, 8, BENTRY + 20, 0, &[], 40.0);
    assert_eq!(plan(&x, &m, 8), Plan::Guard(Guard::RowEntry));
    // Not run, stepped by the game: the replica (v' = min(605, 1000 h)).
    scene(&x, &m, 120.0, 9, 0.0);
    bstar(&m, 0x1, 0.0, 605.0, 0.0);
    assert_eq!(plan(&x, &m, 9), Plan::Beyond(Flip::Replica));
    bstar(&m, 0x1, 8.0, 0.0, 60.0);
    assert_eq!(plan(&x, &m, 9), Plan::NoFlip(NoFlip::StoppedReplica));
    // Not run, a car the helper will take later (moving, bound): no flip.
    bstar(&m, 0x5, 6.0, 0.0, 0.0);
    assert_eq!(plan(&x, &m, 9), Plan::NoFlip(NoFlip::HelpedLater));
    // A standing follower not run: started on its leader's row of this
    // sub-step (the leader moves 300 m/dt).
    scene(&x, &m, 120.0, 10, 0.0);
    bstar(&m, 0x5, 0.0, 0.0, 0.0);
    car(&m, LA, 0x0230_0000, 0x0450_0000, LTI);
    m.wr(B + f::LEADER, LTI);
    let lr = &x.track.rows[LTI as usize];
    lr[T_ENTRY].store(0x0450_0000, Ordering::Relaxed);
    lr[T_GEN].store(10, Ordering::Relaxed);
    lr[T_LEG].store(0x42, Ordering::Relaxed);
    lr[T_LANE].store(0, Ordering::Relaxed);
    lr[T_VBAR].store(300.0f32.to_bits(), Ordering::Relaxed);
    let (r, k) = released(plan(&x, &m, 10));
    assert_eq!(k, Flip::StartRow);
    let first = (1..=6usize)
        .find(|&n| (r.path[n] - r.path[n - 1]) / hp > unblock::FLIP_V)
        .expect("faster than 10");
    assert_eq!(r.from as usize, first, "released the small step after");
    assert!(r.from >= 1);
    // The same with the start off: not started.
    arm_start(&x, RULES_DEFAULT | RULE_UNBLOCK, StartMode::Off);
    scene(&x, &m, 120.0, 11, 0.0);
    lr[T_GEN].store(11, Ordering::Relaxed);
    assert_eq!(plan(&x, &m, 11), Plan::NoFlip(NoFlip::NotStarted));
    // The leader not stepped yet: started on its prediction with
    // `startpredict`, else not.
    arm_start(
        &x,
        RULES_DEFAULT | RULE_UNBLOCK | RULE_STARTPRED,
        StartMode::On,
    );
    scene(&x, &m, 120.0, 12, 0.0);
    m.wr(B + f::LEADER, LTI);
    {
        use super::super::predict::p;
        let lb = |o: u32, v: f32| m.f(LA + o, v);
        m.wr(LA + f::FLAGS, 0);
        lb(f::V, 300.0);
        lb(p::TGT, 605.0);
        lb(p::BRAKE, 120.0);
        m.wr(LA + p::NEXT_LEG, 0x44);
        // Both in the map (one bucket each).
        let buckets = 0x0500_0000u32;
        m.wr(buckets + 4 * (LTI % 8), LA - 4);
        m.wr(LA - 4, LTI);
    }
    let (r, k) = released(plan(&x, &m, 12));
    assert_eq!(k, Flip::StartPred);
    assert!(r.from >= 1 && r.from < 6);
    arm_start(&x, RULES_DEFAULT | RULE_UNBLOCK, StartMode::On);
    scene(&x, &m, 120.0, 13, 0.0);
    m.wr(B + f::LEADER, LTI);
    assert_eq!(plan(&x, &m, 13), Plan::NoFlip(NoFlip::NotStarted));
    // Guards: B* not in the map; moving cars before B*; X near its line.
    scene(&x, &m, 120.0, 14, 0.0);
    bstar(&m, 0, 8.0, 605.0, 120.0);
    m.wr(B - 4, BID + 1);
    assert_eq!(plan(&x, &m, 14), Plan::Guard(Guard::Identity));
    m.wr(B - 4, BID);
    scene(&x, &m, 120.0, 15, 2.0);
    assert_eq!(plan(&x, &m, 15), Plan::Guard(Guard::Occ));
    scene(&x, &m, 40.0, 16, 0.0);
    assert_eq!(plan(&x, &m, 16), Plan::Guard(Guard::Reach));
}

/// R1: a released car is helped with the release (the hand-off of the run
/// with it), counted, its history noted, and marked for the "refused
/// again" check; without a flip it goes on to `redline` / `noline` / the
/// default; `count` computes and keeps the original; `k = 1`.
#[test]
fn r1_releases_and_otherwise_goes_on() {
    let x = micro!();
    let m = FakeMem::default();
    let orig_ran = core::cell::Cell::new(0u32);
    let orig = || orig_ran.set(orig_ran.get() + 1);
    // Released: the hand-off of the run with the release.
    arm(&x, RULES_DEFAULT | RULE_UNBLOCK | RULE_REDLINE);
    scene(&x, &m, 70.0, 5, 0.0);
    bstar(&m, 0, 8.0, 605.0, 120.0);
    let r = x.ub.find(XA, 5).unwrap();
    let i0 = Micro::inputs(&m, VEH, XA, XREC, Bind::Line, 6);
    let unblock::Plan::Release(rel, _) =
        x.unblock_plan(&m, VEH, &r, 5, &i0, MODE_ON, RULES_DEFAULT | RULE_UNBLOCK)
    else {
        panic!("released");
    };
    let mut i = i0;
    i.release = Some(rel);
    let want = handoff(H, &run(&i));
    let today = handoff(H, &run(&i0));
    assert!(x.r1_at(&m, &orig, VEH, XA, XREC, XE, 5));
    assert_eq!(m.get_f(XA + f::V), want.v_move);
    assert!(want.v_move >= today.v_move, "no harder than the line");
    assert_eq!(
        (
            x.cells.get(C_UB_REC),
            x.cells.get(C_UB_FLIP + unblock::Flip::FreeA as usize),
            x.cells.get(C_UB_AT),
            x.cells.get(C_UB_RELEASED),
            x.cells.get(C_UB_BWALL),
        ),
        (1, 1, 1, 1, 1)
    );
    assert_eq!(x.cells.get(C_RL_LEFT), 0, "not redline's");
    assert_eq!(orig_ran.get(), 0);
    // The next walk refuses it again behind the same B*: counted.
    scene(&x, &m, 70.0, 6, 0.0);
    assert_eq!(x.ub.take()[W_AGAIN], 1);
    // No flip: on to redline (not red: left to the game).
    scene(&x, &m, 70.0, 7, 0.0);
    bstar(&m, 0x1, 8.0, 0.0, 60.0);
    assert!(!x.r1_at(&m, &orig, VEH, XA, XREC, XE, 7));
    assert_eq!(x.cells.get(C_RL_LEFT), 1);
    assert_eq!(
        x.cells
            .get(C_UB_NOFLIP + unblock::NoFlip::StoppedReplica as usize),
        1
    );
    // With noline: left to the game.
    arm(&x, RULES_DEFAULT | RULE_UNBLOCK | RULE_NOLINE);
    scene(&x, &m, 70.0, 8, 0.0);
    bstar(&m, 0x1, 8.0, 0.0, 60.0);
    assert!(!x.r1_at(&m, &orig, VEH, XA, XREC, XE, 8));
    assert_eq!(x.cells.get(C_LINE_SKIP), 1);
    // And released with noline too (unblock is tested first).
    scene(&x, &m, 70.0, 9, 0.0);
    bstar(&m, 0, 8.0, 605.0, 120.0);
    assert!(x.r1_at(&m, &orig, VEH, XA, XREC, XE, 9));
    assert_eq!(x.cells.get(C_UB_RELEASED), 1);
    // Unblock alone, no flip: helped as today.
    arm(&x, RULE_UNBLOCK);
    scene(&x, &m, 70.0, 10, 0.0);
    bstar(&m, 0x1, 8.0, 0.0, 60.0);
    assert!(x.r1_at(&m, &orig, VEH, XA, XREC, XE, 10));
    assert_eq!(m.get_f(XA + f::V), today.v_move);
    // Count: computed and counted, the original runs.
    x.arm(&MicroConfig {
        mode: MicroMode::Count,
        target: 1.0 / 90.0,
        rules: RULE_UNBLOCK,
        ..MicroConfig::OFF
    });
    scene(&x, &m, 70.0, 11, 0.0);
    bstar(&m, 0, 8.0, 605.0, 120.0);
    assert!(x.r1_at(&m, &orig, VEH, XA, XREC, XE, 11));
    assert_eq!(orig_ran.get(), 1);
    assert_eq!(x.cells.get(C_UB_RELEASED), 1);
    scene(&x, &m, 70.0, 12, 0.0);
    assert_eq!(x.ub.take()[W_AGAIN], 0, "count: nothing went to the game");
    // k = 1.
    arm(&x, RULE_UNBLOCK);
    scene(&x, &m, 70.0, 13, 0.0);
    m.f(VEH + f::VEH_H, 0.005);
    assert!(!x.r1_at(&m, &orig, VEH, XA, XREC, XE, 13));
    assert_eq!(x.cells.get(C_UB_GUARD + unblock::Guard::NoRow as usize), 1);
}

/// The release in the small steps: the line until `from`, then B* as the
/// leader at `gap0 + path(j)` (no hold); `free` drops both.
#[test]
fn the_release_in_the_small_steps() {
    let m = FakeMem::default();
    veh(&m);
    car(&m, XA, XREC, XE, 7);
    m.wr(XA + f::FLAGS, 0x11);
    m.f(XA + f::V, 300.0);
    m.f(XA + f::GAP, 40.0);
    let i = Micro::inputs(&m, VEH, XA, XREC, Bind::Line, 6);
    let line = run(&i);
    let rel = |from: u32, gap0: f32, free: bool| {
        let mut j = i;
        j.release = Some(Release {
            from,
            gap0,
            path: [0.0; MAX_K as usize],
            free,
        });
        run(&j)
    };
    // From 6 (beyond): the line all the way.
    assert_eq!(rel(6, 40.0, false), line);
    // Free from 1: no candidate after the first small step.
    let fr = rel(1, 0.0, true);
    assert!(fr.s > line.s && !fr.bound);
    // B* far: free; B* near: followed (and no hold left for the next step).
    let far = rel(1, 500.0, false);
    assert_eq!(far.s, fr.s);
    let near = rel(1, 41.0, false);
    assert!(near.rel_won && near.hold.is_none());
    assert!(near.s <= fr.s);
    // The release never at small step 0 matters only through `from`.
    let r0 = rel(0, 40.0, false);
    assert!(r0.rel_won);
}

/// §36.56 item 3: over random states, the car with `unblock` is never
/// ahead of the fine step's run from the same state with the same B*
/// motion (within 1 mm): the fine step drops the line in the small step
/// after the true flip and follows B* at the true gap (line + box path +
/// room − G, box path ≥ G); the rule drops it at the same small step or
/// later, with the box path 0, the room the record reads (at most the
/// true one) and B*'s travel known or a wall.
#[test]
fn never_ahead_of_the_fine_step() {
    let mut r = Rng(0x5EED_0054);
    let m = FakeMem::default();
    veh(&m);
    car(&m, XA, XREC, XE, 7);
    m.wr(XA + f::FLAGS, 0x11);
    let mut n = 0u32;
    for _ in 0..20_000 {
        let v = 20.0 + 580.0 * r.next();
        let d0 = 2.0 + 200.0 * r.next();
        m.f(XA + f::V, v);
        m.f(XA + f::GAP, d0);
        m.f(XA + f::ACCEL, 950.0 + 100.0 * r.next());
        m.f(
            XA + f::WDIST,
            if r.next() < 0.3 {
                d0 + 30.0 * r.next()
            } else {
                f32::MAX
            },
        );
        m.f(
            XA + f::WSPEED,
            if r.next() < 0.5 {
                100.0 + 300.0 * r.next()
            } else {
                f32::MAX
            },
        );
        let k = 2 + (r.next() * 10.0) as u32;
        let i = Micro::inputs(&m, VEH, XA, XREC, Bind::Line, k.min(MAX_K));
        let k = i.k;
        let flip = 1 + ((k - 1) as f32 * r.next()) as u32;
        let room_true = 15.0 * r.next();
        let boxp = G + 20.0 * r.next();
        // B*'s true travel: standing until the flip, then accelerating.
        let hp = H / k as f32;
        let mut path = [0.0f32; MAX_K as usize];
        let mut bv = 0.0f32;
        for j in 1..MAX_K as usize {
            if j as u32 >= flip {
                bv = (bv + 1000.0 * hp * r.next() * 1.2).min(600.0);
            }
            path[j] = path[j - 1] + hp * bv;
        }
        let mut fine = i;
        fine.release = Some(Release {
            from: flip.min(k),
            gap0: d0 + boxp + room_true - G,
            path,
            free: false,
        });
        let f = run(&fine);
        let room = room_true * r.next();
        let extra = (room - G).max(0.0);
        for late in [0, 1, 2] {
            for known in [true, false] {
                let mut u = i;
                u.release = Some(Release {
                    from: (flip + late).min(k),
                    gap0: d0 + extra,
                    path: if known { path } else { [0.0; MAX_K as usize] },
                    free: false,
                });
                let o = run(&u);
                for j in 0..k as usize {
                    assert!(
                        o.trace[j] <= f.trace[j] + 1e-3,
                        "ahead at small step {j}: {} > {} (v {v}, d0 {d0}, k {k}, flip {flip}, late {late}, known {known}, room {room} / {room_true}, box {boxp})",
                        o.trace[j],
                        f.trace[j]
                    );
                }
                n += 1;
            }
        }
    }
    assert_eq!(n, 120_000);
}

/// §36.50 history: a car released by `unblock` has the stop-line bit and
/// the note `stop line: released by unblock`; without a flip, no note.
#[test]
fn the_history_notes_a_release() {
    use super::super::history::{HB_LINE, HN_UNBLOCK, HW_NOTE, HW_WORD};
    let x = micro!();
    let m = FakeMem::default();
    let orig = || {};
    x.arm(&MicroConfig {
        mode: MicroMode::On,
        target: 1.0 / 90.0,
        rules: RULES_DEFAULT | RULE_UNBLOCK,
        history: true,
        ..MicroConfig::OFF
    });
    scene(&x, &m, 70.0, 5, 0.0);
    bstar(&m, 0, 8.0, 605.0, 120.0);
    assert!(x.r1_at(&m, &orig, VEH, XA, XREC, XE, 5));
    let r = x.hist.row(7).unwrap();
    assert_ne!(r[HW_WORD] & HB_LINE, 0);
    assert_ne!(r[HW_NOTE] & HN_UNBLOCK, 0);
    x.hist.clear();
    scene(&x, &m, 70.0, 6, 0.0);
    bstar(&m, 0x1, 8.0, 0.0, 60.0);
    assert!(x.r1_at(&m, &orig, VEH, XA, XREC, XE, 6));
    let r = x.hist.row(7).unwrap();
    assert_eq!(r[HW_NOTE] & HN_UNBLOCK, 0);
}

/// The room once B* moves (SPEC_INFRAME_ADMIT §1.5: a moving car counts
/// its footprint wherever it is): U − occ − footprints of B* and every car
/// ahead in M must exceed needed; a car ahead or behind that may be (or
/// become) "stopped", B* gone from M, or B* slowing again refuse.
#[test]
fn the_room_after_the_flip() {
    use unblock::{Guard, Plan};
    let x = micro!();
    let m = FakeMem::default();
    arm_start(&x, RULES_DEFAULT | RULE_UNBLOCK, StartMode::On);
    let lt = 0x0800_0000u32;
    let mvec = lt + 0x21 * 0x38 + 0x18;
    let ca = 0x0130_0004u32;
    let cti = 13u32;
    let ahead = |m: &FakeMem, flags: u32| {
        car(m, ca, 0x0240_0000, BENTRY - 20, cti);
        m.wr(ca + f::FLAGS, flags);
        m.f(ca + f::V, 200.0);
        m.wr(0x0500_0000 + 4 * (cti % 8), ca - 4);
        m.wr(ca - 4, cti);
        m.wr(mvec, BENTRY - 20);
    };
    let is_release = |p: Plan| matches!(p, Plan::Release(..));
    // B* alone, U 25: released (the flip test's case).
    scene(&x, &m, 120.0, 5, 0.0);
    bstar(&m, 0, 8.0, 605.0, 120.0);
    assert!(is_release(plan(&x, &m, 5)));
    // U 16: 16 - 7.2 <= 9.
    x.ub.walk_pre();
    arc_writes(x.ub, XA, B, BID, 16.0, 9.0, 30.0);
    x.ub.walk_post(XA, 0, 6);
    assert_eq!(plan(&x, &m, 6), Plan::Guard(Guard::Room));
    // A free car ahead (bit 0 clear): its footprint counts: 25 - 14.4 > 9.
    scene(&x, &m, 120.0, 7, 0.0);
    bstar(&m, 0, 8.0, 605.0, 120.0);
    ahead(&m, 0);
    assert!(is_release(plan(&x, &m, 7)));
    // The same car bound (bit 0) with no record of this sub-step: it may
    // be stopped when the walk reaches it.
    ahead(&m, 0x5);
    assert_eq!(plan(&x, &m, 7), Plan::Guard(Guard::Ahead));
    // ... with a record faster than 10 on every small step: counted.
    let r = &x.track.rows[cti as usize];
    r[T_ENTRY].store(BENTRY - 20, Ordering::Relaxed);
    r[T_GEN].store(7, Ordering::Relaxed);
    r[T_LANE].store(6 << LANE_K_SHIFT, Ordering::Relaxed);
    for (j, w) in r[T_PATH..T_PATH + 5].iter().enumerate() {
        w.store((2.5 * (j + 1) as f32).to_bits(), Ordering::Relaxed);
    }
    assert!(is_release(plan(&x, &m, 7)));
    // ... slow on one small step after the release: refused.
    r[T_PATH + 3].store((2.5 * 3.0f32 + 0.05).to_bits(), Ordering::Relaxed);
    assert_eq!(plan(&x, &m, 7), Plan::Guard(Guard::Ahead));
    // Another lane: not counted, not checked.
    m.wr(ca + f::LANES, 0x0005_0505);
    m.wr(B + f::LANES, 0x0001_0101);
    assert!(is_release(plan(&x, &m, 7)));
    m.wr(ca + f::LANES, 0);
    m.wr(B + f::LANES, 0);
    // A car behind B* in M (arrived since the walk): refused.
    m.wr(mvec, BENTRY);
    m.wr(mvec + 4, BENTRY + 40);
    car(&m, ca, 0x0240_0000, BENTRY + 20, cti);
    m.wr(ca + f::FLAGS, 0);
    assert_eq!(plan(&x, &m, 7), Plan::Guard(Guard::Ahead));
    // B*'s entry not in M (the vector moved, or B* left): refused.
    m.wr(mvec, BENTRY + 20);
    assert_eq!(plan(&x, &m, 7), Plan::Guard(Guard::Ahead));
    m.wr(mvec, BENTRY);
    m.wr(mvec + 4, BENTRY + 20);
    m.wr(BENTRY + f::TI, BID + 1);
    assert_eq!(plan(&x, &m, 7), Plan::Guard(Guard::Ahead));
    m.wr(BENTRY + f::TI, BID);
    assert!(is_release(plan(&x, &m, 7)));
    // B* started in its C (its row) but slow again after its flip.
    scene(&x, &m, 120.0, 8, 0.0);
    bstar(&m, 0x5, 0.0, 0.0, 0.0);
    brow(
        &x,
        8,
        BENTRY,
        LANE_STARTED | LANE_HELPED | 6 << LANE_K_SHIFT,
        &[0.0, 0.2, 0.25, 0.5, 0.75],
        1.0 / H,
    );
    assert_eq!(plan(&x, &m, 8), Plan::Guard(Guard::Ahead));
}
