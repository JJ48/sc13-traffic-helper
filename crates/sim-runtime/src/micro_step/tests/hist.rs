//! §36.50: host tests of the history (`SC13_MICRO_HISTORY=1`).

use super::super::history::*;
use super::rules49::{curve, map_one, put_curve};
use super::*;
use crate::crossing::headway::{Follow, IN_BOX};

const LA: u32 = 0x0100_0004;
const LREC: u32 = 0x0200_0000;
const LE: u32 = 0x0400_0000;
const FA: u32 = 0x0110_0000;
const FREC: u32 = 0x0210_0000;
const FE: u32 = 0x0400_0014;
const LTI: u32 = 3;
const FTI: u32 = 4;

fn arm(x: &Micro<'_>, rules: u32, start: StartMode) {
    x.arm(&MicroConfig {
        mode: MicroMode::On,
        target: 1.0 / 90.0,
        start,
        rules,
        history: true,
        ..MicroConfig::OFF
    });
}

/// A leader (row 3) one entry ahead of a follower (row 4) in the same
/// vector, leg 0x42, lane 0; the leader free at 300 m/dt, no
/// acceleration (target 300).
fn pair(m: &FakeMem) {
    veh(m);
    car(m, LA, LREC, LE, LTI);
    car(m, FA, FREC, FE, FTI);
    m.wr(LA + f::FLAGS, 0);
    m.f(LA + f::V, 300.0);
    m.f(LA + predict::p::TGT, 300.0);
    m.f(LA + predict::p::BRAKE, D * H);
    m.wr(FA + f::LEADER, LTI);
}

/// The leader's R1 (and R2) in sub-step `stamp`.
fn lead(x: &Micro<'_>, m: &FakeMem, stamp: u32, r2: bool) {
    let _ = x.r1_at(m, &|| {}, VEH, LA, LREC, LE, stamp);
    if r2 {
        x.r2(m, LA);
    }
}

/// The follower's R1 in sub-step `stamp`.
fn follow(x: &Micro<'_>, m: &FakeMem, stamp: u32) -> bool {
    x.r1_at(m, &|| {}, VEH, FA, FREC, FE, stamp)
}

/// (word, notes, counters, pend) of row `ti`.
fn row(x: &Micro<'_>, ti: u32) -> (u32, u32, u32, u32) {
    let r = x.hist.row(ti).unwrap();
    (r[HW_WORD], r[HW_NOTE], r[HW_COUNT], r[HW_PEND])
}

/// The follower moving at 300 m/dt behind its leader (flags `fl`, gap 30,
/// no line).
fn moving(m: &FakeMem, fl: u32) {
    m.wr(FA + f::FLAGS, fl);
    m.f(FA + f::V, 300.0);
    m.f(FA + f::GAP, 30.0);
    m.f(FA + f::LINE, f32::MAX);
}

/// Every bit of a moving car is set by the case it names.
#[test]
fn moving_cases_set_their_bits() {
    let x = micro!();
    let m = FakeMem::default();
    // Known: the leader stepped (R1 and R2) before the follower. The
    // leader itself is free at a constant speed; the follower's first
    // helped step has no hold; a line set gives the note.
    arm(&x, RULES_DEFAULT, StartMode::Off);
    pair(&m);
    moving(&m, 0x5);
    m.f(FA + f::LINE, 80.0);
    lead(&x, &m, 5, true);
    assert!(follow(&x, &m, 5));
    assert_eq!(row(&x, LTI).0, HB_FREE);
    let (w, n, cnt, pend) = row(&x, FTI);
    assert_eq!(w, HB_KNOWN);
    assert_eq!(n, HN_HOLD_NONE | HN_LEAD_LINE);
    assert_eq!((cnt, pend), (1 | 1 << 16, 0));
    assert_eq!(group_of(w), G_CLEAN);
    // Wall, not stepped: the leader's R1 without R2.
    arm(&x, RULES_DEFAULT, StartMode::Off);
    pair(&m);
    moving(&m, 0x5);
    lead(&x, &m, 5, false);
    assert!(follow(&x, &m, 5));
    assert_eq!(row(&x, FTI).0, HB_WALL_STALE);
    // Wall, stale: the leader's row two sub-steps old.
    arm(&x, RULES_DEFAULT, StartMode::Off);
    pair(&m);
    moving(&m, 0x5);
    lead(&x, &m, 5, true);
    assert!(follow(&x, &m, 7));
    assert_eq!(row(&x, FTI).0, HB_WALL_STALE);
    // Wall, the leader in a lane change; with lanelead its frame ds.
    for (rules, want) in [
        (RULES_DEFAULT, HB_WALL_LANE),
        (RULES_DEFAULT | RULE_LANELEAD, HB_RULE_LANELEAD),
    ] {
        arm(&x, rules, StartMode::Off);
        pair(&m);
        moving(&m, 0x5);
        m.wr(LA + f::FLAGS, 0x2000);
        lead(&x, &m, 5, false);
        x.r2_ds(&m, LA, (0.93 * H * 300.0f32).to_bits());
        assert!(follow(&x, &m, 5));
        assert_eq!(row(&x, FTI).0, want, "rules {rules:#x}");
    }
    // Wall, no leader.
    arm(&x, RULES_DEFAULT, StartMode::Off);
    pair(&m);
    moving(&m, 0x5);
    m.wr(FA + f::LEADER, u32::MAX);
    assert!(follow(&x, &m, 5));
    assert_eq!(row(&x, FTI).0, HB_WALL_OTHER);
    // Predicted (a coarse link mover); a waiting leader: the prediction
    // refused.
    for (lfl, want, note) in [(0u32, HB_PRED, HN_PRED_LINK), (1 << 7, HB_WALL_PRED, 0)] {
        arm(
            &x,
            RULES_DEFAULT | RULE_OTHER | RULE_PREDICT,
            StartMode::Off,
        );
        pair(&m);
        moving(&m, 0x5);
        map_one(&m, LTI, LA);
        m.wr(LA + f::LANES, 1 << 16);
        m.wr(FA + f::LANES, 1 << 16);
        m.wr(LA + f::FLAGS, lfl);
        m.f(LA + f::V, 60.0);
        m.f(LA + predict::p::TGT, VMAX);
        m.wr(LA + predict::p::NEXT_LEG, 0x44);
        assert!(follow(&x, &m, 5));
        let (w, n, _, _) = row(&x, FTI);
        assert_eq!((w, n & 0xF), (want, note), "leader flags {lfl:#x}");
    }
    // Stop line; block gap; the game's snap; the deferred wait bit.
    for (fl, v, gap, line, want) in [
        (0x11u32, 250.0f32, 20.0f32, 20.0f32, HB_LINE),
        (0x1, 40.0, 0.0, f32::MAX, HB_BLOCK),
        (0x1, 0.4, 0.0, f32::MAX, HB_BLOCK | HB_SNAP),
        (0x11, 20.0, 0.3, 0.3, HB_LINE | HB_DEFER),
    ] {
        arm(&x, RULES_DEFAULT, StartMode::Off);
        pair(&m);
        m.wr(FA + f::FLAGS, fl);
        m.f(FA + f::V, v);
        m.f(FA + f::GAP, gap);
        m.f(FA + f::LINE, line);
        let bind = if fl & f::BIT_LINE != 0 {
            Bind::Line
        } else {
            Bind::Block
        };
        let o = run(&Micro::inputs(&m, VEH, FA, FREC, bind, 6));
        let kind = handoff(H, &o).kind;
        assert_eq!(kind_bit(kind), want & (HB_SNAP | HB_DEFER), "{kind:?}");
        assert!(follow(&x, &m, 5));
        assert_eq!(row(&x, FTI).0, want, "flags {fl:#x} v {v}");
    }
    // Left to the game: its own lane change, no binding kind, the mask,
    // k = 1, noline.
    let left = [
        (0x2005u32, 30.0f32, RULES_DEFAULT, HB_OWN_LANE, 0u32),
        (0x1, 5.0, RULES_DEFAULT, HB_NOBIND, 0),
        (0x1 | 1 << 10, 30.0, RULES_DEFAULT, HB_EXCL, HN_EX_MASK),
        (
            0x11,
            20.0,
            RULES_DEFAULT | RULE_NOLINE,
            HB_EXCL,
            HN_EX_NOLINE,
        ),
        // §36.52: line-bound, not marked red in this sub-step.
        (
            0x11,
            20.0,
            RULES_DEFAULT | RULE_REDLINE,
            HB_EXCL,
            HN_EX_REDLINE,
        ),
    ];
    for (fl, gap, rules, want, note) in left {
        arm(&x, rules, StartMode::Off);
        pair(&m);
        moving(&m, fl);
        m.f(FA + f::GAP, gap);
        m.f(FA + f::LINE, 20.0);
        assert!(!follow(&x, &m, 5));
        assert_eq!((row(&x, FTI).0, row(&x, FTI).1), (want, note), "{fl:#x}");
    }
    arm(&x, RULES_DEFAULT, StartMode::Off);
    pair(&m);
    moving(&m, 0x5);
    m.f(VEH + f::VEH_H, 1.0 / 90.0);
    assert!(!follow(&x, &m, 5));
    assert_eq!((row(&x, FTI).0, row(&x, FTI).1), (HB_EXCL, HN_EX_K1));
    // Free: constant, accelerating (ahead), braking; an odd speed.
    for (v, tgt, want) in [
        (300.0f32, 300.0f32, HB_FREE),
        (300.0, VMAX, HB_ACCEL),
        (300.0, 200.0, HB_FREE_BRAKE),
        (-1.0, 300.0, HB_ODD),
    ] {
        arm(&x, RULES_DEFAULT, StartMode::Off);
        pair(&m);
        m.wr(FA + f::FLAGS, 0);
        m.f(FA + f::V, v);
        m.f(FA + predict::p::TGT, tgt);
        m.f(FA + predict::p::BRAKE, 50.0);
        assert!(!follow(&x, &m, 5));
        assert_eq!(row(&x, FTI).0, want, "v {v} target {tgt}");
    }
    assert_eq!(group_of(HB_ACCEL | HB_KNOWN), G_AHEAD);
}

/// `lane`: a car in its own lane change helped (after the sub-step in
/// which the change began, left to the game).
#[test]
fn own_lane_change_rule() {
    let x = micro!();
    let m = FakeMem::default();
    veh(&m);
    arm(&x, RULES_DEFAULT | RULE_LANE, StartMode::Off);
    car(&m, FA, FREC, FE, 9);
    m.wr(FA + f::FLAGS, 0x5 | 0x2000);
    m.f(FA + f::V, 300.0);
    m.f(FA + f::GAP, 30.0);
    put_curve(&m, FA, &curve(60.0, 5.0, 5.0));
    assert!(!x.r1_at(&m, &|| {}, VEH, FA, FREC, FE, 7));
    assert_eq!(row(&x, 9).0, HB_OWN_LANE, "began in this sub-step");
    m.f(FA + f::V, 300.0);
    assert!(x.r1_at(&m, &|| {}, VEH, FA, FREC, FE, 8));
    assert_eq!(
        row(&x, 9).0,
        HB_OWN_LANE | HB_RULE_LANE | HB_WALL_OTHER,
        "helped by the rule (no leader: a wall)"
    );
}

/// The standing car: the reset at the stand, a start by the standing start
/// (exactly [`HB_START`]), through `startpredict`, and the reason of each
/// refusal kept until the game starts the car.
#[test]
fn starts_and_their_reasons() {
    let x = micro!();
    let m = FakeMem::default();
    let standing = |m: &FakeMem, fl: u32| {
        m.wr(FA + f::FLAGS, fl);
        m.f(FA + f::V, 0.0);
        m.f(FA + f::GAP, 0.05);
        m.f(FA + f::LINE, f32::MAX);
        m.f(FA + f::STUCK, 5.0);
    };
    // A start by the standing start, after a moving history: the stand
    // resets, the start sub-step leaves only the start bit.
    arm(&x, RULES_DEFAULT, StartMode::On);
    pair(&m);
    moving(&m, 0x5);
    m.wr(FA + f::LEADER, u32::MAX);
    assert!(follow(&x, &m, 4));
    assert_eq!(row(&x, FTI).0, HB_WALL_OTHER);
    standing(&m, 0x5);
    m.wr(FA + f::LEADER, LTI);
    lead(&x, &m, 5, true);
    assert!(follow(&x, &m, 5), "started");
    assert_eq!(row(&x, FTI), (HB_START, 0, 1, 0));
    // startpredict: started on a predicted leader.
    arm(&x, RULES_DEFAULT | RULE_STARTPRED, StartMode::On);
    pair(&m);
    standing(&m, 0x5);
    map_one(&m, LTI, LA);
    m.wr(LA + f::LANES, 1 << 16);
    m.wr(FA + f::LANES, 1 << 16);
    m.f(LA + f::V, 60.0);
    m.f(LA + predict::p::TGT, VMAX);
    m.wr(LA + predict::p::NEXT_LEG, 0x44);
    assert!(follow(&x, &m, 5));
    assert_eq!(row(&x, FTI).0, HB_START | HB_RULE_STARTPRED);
    // The refusals: (start mode, the case, the reason).
    type Case = fn(&FakeMem);
    let cases: [(StartMode, Case, u32); 8] = [
        (StartMode::Off, |_| {}, HN_R_START_OFF),
        (
            StartMode::On,
            |m| {
                m.f(LA + f::V, 0.0);
            },
            HN_R_HELD,
        ),
        (
            StartMode::On,
            |m| m.wr(FA + f::FLAGS, 0x11),
            HN_R_NOT_FOLLOWER,
        ),
        (
            StartMode::On,
            |m| m.wr(FA + f::FLAGS, 0x1005),
            HN_R_OWN_LANE,
        ),
        (
            StartMode::On,
            |m| m.wr(LA + f::FLAGS, 0x2000),
            HN_R_LEAD_LANE,
        ),
        (StartMode::On, |m| m.wr(LA + f::LEG, 0x43), HN_R_FOREIGN),
        (StartMode::On, |m| m.f(FA + f::STUCK, 0.0), HN_R_OTHER),
        (StartMode::Count, |_| {}, HN_R_START_OFF),
    ];
    for (start, case, reason) in cases {
        arm(&x, RULES_DEFAULT, start);
        pair(&m);
        standing(&m, 0x5);
        case(&m);
        lead(&x, &m, 5, true);
        assert!(!follow(&x, &m, 5));
        assert_eq!(row(&x, FTI), (0, 0, 1, PEND | reason), "{reason:#x}");
        // Still standing: still pending (the reason of the last standing
        // R1), counted from the last stand.
        lead(&x, &m, 6, true);
        assert!(!follow(&x, &m, 6));
        assert_eq!(row(&x, FTI).3, PEND | reason);
        // The game started it: moving at the next R1.
        moving(&m, 0x5);
        m.wr(FA + f::LEADER, u32::MAX);
        assert!(follow(&x, &m, 7));
        let (w, n, cnt, pend) = row(&x, FTI);
        assert_eq!(
            (w, n, pend),
            (HB_GAME_START | HB_WALL_OTHER, reason | HN_HOLD_NONE, 0)
        );
        assert_eq!(cnt, 2 | 1 << 16, "the standing sub-step and this one");
        assert_eq!(group_of(w), G_SEVERAL);
    }
    // Stale: the leader's row missing.
    arm(&x, RULES_DEFAULT, StartMode::On);
    pair(&m);
    standing(&m, 0x5);
    assert!(!follow(&x, &m, 5));
    assert_eq!(row(&x, FTI).3, PEND | HN_R_STALE);
    assert_eq!(reason_of(StartWhy::NotStepped), HN_R_STALE);
    assert_eq!(reason_of(StartWhy::Tie), HN_R_HELD);
}

/// The reset: a stand clears the word and the counters and keeps the cause
/// of the stand (a snap) across the standing sub-steps; a row taken over
/// starts clear; the counters saturate.
#[test]
fn the_reset() {
    let x = micro!();
    let m = FakeMem::default();
    arm(&x, RULES_DEFAULT, StartMode::Off);
    pair(&m);
    // Two helped steps and a free one.
    moving(&m, 0x5);
    m.wr(FA + f::LEADER, u32::MAX);
    assert!(follow(&x, &m, 1));
    moving(&m, 0x5);
    m.wr(FA + f::LEADER, u32::MAX);
    assert!(follow(&x, &m, 2));
    m.wr(FA + f::FLAGS, 0);
    m.f(FA + f::V, 300.0);
    m.f(FA + predict::p::TGT, VMAX);
    assert!(!follow(&x, &m, 3));
    assert_eq!(
        row(&x, FTI),
        (HB_WALL_OTHER | HB_ACCEL, HN_HOLD_NONE, 3 | 2 << 16, 0)
    );
    // The snap, then the stand: cleared, the cause noted, kept while it
    // stands; a later stand without a snap does not carry it.
    m.wr(FA + f::FLAGS, 0x1);
    m.f(FA + f::V, 0.4);
    m.f(FA + f::GAP, 0.0);
    assert!(follow(&x, &m, 4));
    assert_ne!(row(&x, FTI).0 & HB_SNAP, 0);
    m.f(FA + f::V, 0.0);
    assert!(!follow(&x, &m, 5));
    assert_eq!(
        row(&x, FTI),
        (0, HN_STOOD_SNAP, 1, PEND | HN_R_NOT_FOLLOWER)
    );
    assert!(!follow(&x, &m, 6));
    assert_eq!(row(&x, FTI).1, HN_STOOD_SNAP);
    moving(&m, 0x5);
    m.wr(FA + f::LEADER, u32::MAX);
    assert!(follow(&x, &m, 7));
    assert_eq!(row(&x, FTI).1 & HN_STOOD_SNAP, HN_STOOD_SNAP);
    m.wr(FA + f::FLAGS, 0x1);
    m.f(FA + f::V, 0.0);
    assert!(!follow(&x, &m, 8));
    assert_eq!(row(&x, FTI).1, 0, "a stand without a snap");
    // Another agent on the row: taken over, clear, counted.
    let other = 0x0120_0000u32;
    car(&m, other, FREC, FE, FTI);
    m.wr(other + f::FLAGS, 0);
    m.f(other + f::V, 300.0);
    m.f(other + predict::p::TGT, 300.0);
    assert!(!x.r1_at(&m, &|| {}, VEH, other, FREC, FE, 9));
    assert_eq!(row(&x, FTI), (HB_FREE, 0, 1, 0));
    assert_eq!(x.hist.row(FTI).unwrap()[HW_AGENT], other);
    assert_eq!(x.hist.get(X_TAKEOVER), 1);
    // Saturation.
    x.hist.rows[FTI as usize][HW_COUNT].store(u32::MAX, Ordering::Relaxed);
    assert!(!x.r1_at(&m, &|| {}, VEH, other, FREC, FE, 10));
    assert_eq!(row(&x, FTI).2, u32::MAX);
    // A bad entry: no row.
    assert!(!x.r1_at(&m, &|| {}, VEH, other, FREC, 0x10, 11));
    assert_eq!(x.hist.get(X_NOROW), 1);
    assert_eq!(x.hist.get(X_STEPS), 10);
}

/// The classes on the frame clock and the groups.
#[test]
fn classes_and_groups() {
    let want = [0, 0, 1, 2, 3, 3, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5];
    for (nf, c) in want.iter().enumerate() {
        assert_eq!(class_of(1000, nf as u32), *c, "{nf} frames");
    }
    assert_eq!(class_of(WIDE_LIMIT - 1, 2), 1);
    assert_eq!(class_of(WIDE_LIMIT, 2), CLASSES - 1);
    assert_eq!(group_of(0), G_CLEAN);
    assert_eq!(group_of(CLEAN), G_CLEAN);
    assert_eq!(group_of(HB_KNOWN | HB_ACCEL), G_AHEAD);
    assert_eq!(group_of(HB_KNOWN | HB_WALL_LANE), G_ONE);
    assert_eq!(group_of(HB_ACCEL | HB_WALL_LANE), G_ONE);
    assert_eq!(group_of(HB_WALL_STALE | HB_WALL_LANE), G_SEVERAL);
    assert_eq!(BIT_NAMES.len(), BITS);
    assert_eq!(1u32 << (BITS - 1), HB_ODD);
    assert_eq!(1u32 << (NOTES - 5), HN_EX_NOLINE);
    assert_eq!(1u32 << (NOTES - 4), HN_EX_REDLINE);
    assert_eq!(1u32 << (NOTES - 3), HN_UNBLOCK);
    assert_eq!(1u32 << (NOTES - 2), HN_ROLLHOLD);
    assert_eq!(1u32 << (NOTES - 1), HN_ARRIVE);
    assert_eq!(NOTE_PARENT[NOTES - 3], HB_LINE, "a stop-line note");
    assert_eq!(NOTE_PARENT[NOTES - 2], HB_LINE, "a stop-line note");
    assert_eq!(NOTE_PARENT[NOTES - 1], 0, "the arrival note has no parent");
    assert_eq!(NOTE_NAMES.len(), NOTES);
}

use crate::crossing::headway::WIDE_LIMIT;

/// The read at the crossing: the cells of the class and group, the start
/// and delay splits, the lengths, the bits with and alone; the row cleared;
/// a crossing in a box notes the next history; no history; a game start
/// completed at the crossing.
#[test]
fn read_at_the_crossing() {
    let x = micro!();
    let m = FakeMem::default();
    let fw = |df: u32, nf: u32| Follow {
        agent: FA,
        d: df,
        df,
        nf,
        prev_s: 3,
        now_s: 9,
    };
    let at = |c: usize, k: usize| x.hist.get(c * PER_CLASS + k);
    arm(&x, RULES_DEFAULT, StartMode::On);
    pair(&m);
    // A clean history: started, then known.
    m.wr(FA + f::FLAGS, 0x5);
    m.f(FA + f::V, 0.0);
    m.f(FA + f::GAP, 0.05);
    lead(&x, &m, 5, true);
    assert!(follow(&x, &m, 5));
    lead(&x, &m, 6, true);
    moving(&m, 0x5);
    // (The start's hand-off left `+0x1c0 = -1`; A writes it again.)
    m.wr(FA + f::LEADER, LTI);
    assert!(follow(&x, &m, 6));
    assert_eq!(row(&x, FTI).0, HB_START | HB_KNOWN);
    x.hist_crossing(FA, 0x5, Some(fw(1000, 3)), &|p, n| {
        assert_eq!((p, n), (3, 9));
        Some(false)
    });
    let c = 2;
    assert_eq!(at(c, K_N + G_CLEAN), 1);
    assert_eq!(at(c, K_START + G_CLEAN), 1);
    assert_eq!(at(c, K_KEPT + G_CLEAN), 1);
    assert_eq!(at(c, K_STOOD + G_CLEAN), 0);
    assert_eq!(at(c, K_SUB + G_CLEAN), 2);
    assert_eq!(at(c, K_BM + G_CLEAN), 1);
    for b in [0usize, 1] {
        assert_eq!((at(c, K_WITH + b), at(c, K_ONLY + b)), (1, 1));
    }
    assert_eq!(at(c, K_NWITH + 15), 0, "the start saved its hold");
    assert_eq!(row(&x, FTI), (0, 0, 0, 0), "cleared");
    assert_eq!((x.hist.get(X_READ), x.hist.get(X_NOHW)), (1, 0));
    // A crossing in a box without a headway: cleared, the next history
    // noted.
    moving(&m, 0x5);
    m.wr(FA + f::LEADER, u32::MAX);
    assert!(follow(&x, &m, 7));
    x.hist_crossing(FA, 0x5 | IN_BOX, None, &|_, _| None);
    assert_eq!((x.hist.get(X_NOHW), x.hist.get(X_BOX)), (1, 1));
    assert_eq!(row(&x, FTI), (0, HN_FROM_BOX, 0, 0));
    // Two misses and the ahead bit, stood (delay record), >= 120 s.
    m.wr(FA + f::FLAGS, 0);
    m.f(FA + f::V, 300.0);
    m.f(FA + predict::p::TGT, VMAX);
    assert!(!follow(&x, &m, 8));
    moving(&m, 0x5);
    m.wr(FA + f::LEADER, u32::MAX);
    assert!(follow(&x, &m, 9));
    moving(&m, 0x5);
    lead(&x, &m, 10, false);
    m.wr(FA + f::LEADER, LTI);
    assert!(follow(&x, &m, 10));
    assert_eq!(row(&x, FTI).0, HB_ACCEL | HB_WALL_OTHER | HB_WALL_STALE);
    x.hist_crossing(FA, 0x5, Some(fw(WIDE_LIMIT, 20)), &|_, _| Some(true));
    let c = CLASSES - 1;
    assert_eq!(at(c, K_N + G_SEVERAL), 1);
    assert_eq!(at(c, K_STOOD + G_SEVERAL), 1);
    assert_eq!(at(c, K_START + G_SEVERAL), 0);
    assert_eq!(at(c, K_SUB + G_SEVERAL), 3);
    assert_eq!(at(c, K_BM + G_SEVERAL), 2);
    for b in [3usize, 5, 7] {
        assert_eq!((at(c, K_WITH + b), at(c, K_ONLY + b)), (1, 0), "bit {b}");
    }
    assert_eq!(at(c, K_NWITH + 16), 1, "began at a box crossing");
    assert_eq!(at(c, K_NONLY + 16), 0);
    // One miss alone (a game start after a refusal, completed at the
    // crossing: the car stood at its last R1).
    m.wr(FA + f::FLAGS, 0x5);
    m.f(FA + f::V, 0.0);
    m.f(FA + f::GAP, 0.05);
    m.f(LA + f::V, 0.0);
    lead(&x, &m, 11, true);
    assert!(!follow(&x, &m, 11));
    x.hist_crossing(FA, 0x5, Some(fw(1000, 1)), &|_, _| None);
    assert_eq!(x.hist.get(X_PEND), 1);
    let c = 0;
    assert_eq!(at(c, K_N + G_ONE), 1);
    assert_eq!(at(c, K_START + G_ONE), 1);
    assert_eq!(at(c, K_SUB + G_ONE), 1);
    assert_eq!((at(c, K_WITH + 17), at(c, K_ONLY + 17)), (1, 1));
    assert_eq!((at(c, K_NWITH + 8), at(c, K_NONLY + 8)), (1, 1), "held");
    // No history: another agent at the crossing, or none since the reset.
    x.hist_crossing(LA, 0, Some(fw(1000, 2)), &|_, _| None);
    x.hist_crossing(FA, 0x5, Some(fw(1000, 2)), &|_, _| None);
    assert_eq!(at(1, K_N + G_NONE), 2);
    // Off: nothing.
    x.state.history.store(0, Ordering::Relaxed);
    x.hist_crossing(FA, 0x5, Some(fw(1000, 2)), &|_, _| None);
    assert_eq!(x.hist.get(X_READ), 5);
    // The fold.
    x.state.history.store(1, Ordering::Relaxed);
    x.fold();
    let s = x.hist.snapshot();
    assert_eq!((s.frames, s.get(X_READ), x.hist.get(X_READ)), (1, 5, 0));
    assert_eq!(s.at(1, K_N + G_NONE), 2);
}

/// The join with the headway table: the follower's headway as the frame
/// clock counts it reaches the history's class.
#[test]
fn the_headway_gives_the_class() {
    use crate::crossing::headway::{
        Headway, HeadwayCells, HeadwayClock, HeadwayStats, HeadwayTable,
    };
    static ON: AtomicU32 = AtomicU32::new(0);
    static CLOCK: HeadwayClock = HeadwayClock::new();
    static TABLE: HeadwayTable = HeadwayTable::new();
    static HC: HeadwayCells = HeadwayCells::new();
    static HS: HeadwayStats = HeadwayStats::new();
    let hw = Headway {
        on: &ON,
        clock: &CLOCK,
        table: &TABLE,
        cells: &HC,
        stats: &HS,
    };
    hw.bind();
    let x = micro!();
    let m = FakeMem::default();
    arm(&x, RULES_DEFAULT, StartMode::Off);
    pair(&m);
    let cross = |agent: u32| {
        let seen = core::cell::Cell::new(None);
        hw.record_full(7, 0, 1, agent, 0x5, false, &|_, _| None, &|y| {
            seen.set(Some(*y));
        });
        x.hist_crossing(agent, 0x5, seen.get(), &|_, _| None);
    };
    lead(&x, &m, 1, true);
    cross(LA);
    for _ in 0..4 {
        hw.substep(1.0 / 15.0);
        hw.end_frame();
    }
    moving(&m, 0x5);
    lead(&x, &m, 2, true);
    assert!(follow(&x, &m, 2));
    cross(FA);
    assert_eq!(x.hist.get(X_NOHW), 1, "the leader: first on the key");
    assert_eq!(x.hist.get(3 * PER_CLASS + K_N + G_CLEAN), 1, "4 frames");
}

/// With the history off the micro step does exactly what it does with it
/// on (count only), and no history cell moves.
#[test]
fn the_history_changes_nothing() {
    let run_all = |history: bool| {
        let x = micro!();
        let m = FakeMem::default();
        x.arm(&MicroConfig {
            mode: MicroMode::On,
            target: 1.0 / 90.0,
            start: StartMode::On,
            rules: RULES_ALL | RULE_WHY | RULE_FREECOUNT,
            history,
            ..MicroConfig::OFF
        });
        pair(&m);
        let cases: [(u32, f32, f32, f32); 6] = [
            (0x5, 300.0, 30.0, f32::MAX),
            (0x11, 250.0, 20.0, 20.0),
            (0x1, 0.4, 0.0, f32::MAX),
            (0x5, 0.0, 0.05, f32::MAX),
            (0x0, 300.0, 0.0, f32::MAX),
            (0x2005, 300.0, 30.0, f32::MAX),
        ];
        for (s, (fl, v, gap, line)) in cases.iter().enumerate() {
            let stamp = s as u32 + 1;
            m.f(LA + f::V, 300.0);
            lead(&x, &m, stamp, true);
            m.wr(FA + f::FLAGS, *fl);
            m.f(FA + f::V, *v);
            m.f(FA + f::GAP, *gap);
            m.f(FA + f::LINE, *line);
            m.wr(FA + f::LEADER, LTI);
            let _ = follow(&x, &m, stamp);
            x.r2(&m, FA);
        }
        let cells: Vec<u32> = x.cells.take().to_vec();
        let mem = m.0.borrow().clone();
        let steps = x.hist.get(X_STEPS);
        (cells, mem, steps)
    };
    let (c0, m0, s0) = run_all(false);
    let (c1, m1, s1) = run_all(true);
    assert_eq!(c0, c1, "the micro step's cells");
    assert_eq!(m0, m1, "game memory");
    assert_eq!((s0, s1), (0, 12));
}

/// The setting: values and refusals, verbatim.
#[test]
fn history_parse() {
    let on = MicroConfig {
        mode: MicroMode::On,
        target: 0.0111,
        ..MicroConfig::OFF
    };
    let count = MicroConfig {
        mode: MicroMode::Count,
        target: COUNT_STEP,
        ..MicroConfig::OFF
    };
    let p = |v: Option<&str>, mc: &MicroConfig, hw: bool| {
        let v = v.map(str::to_owned);
        from_env(
            move |k| (k == MICRO_HISTORY_ENV).then(|| v.clone()).flatten(),
            mc,
            hw,
        )
    };
    assert_eq!(p(None, &MicroConfig::OFF, false), Ok(false));
    assert_eq!(p(Some("0"), &count, false), Ok(false));
    assert_eq!(p(Some(" 1 "), &on, true), Ok(true));
    let msg = |r: Result<bool, MicroEnvError>| r.unwrap_err().to_string();
    assert_eq!(
        msg(p(Some("on"), &on, true)),
        "SC13_MICRO_HISTORY=\"on\": expected 0 or 1"
    );
    for mc in [&MicroConfig::OFF, &count] {
        assert_eq!(
            msg(p(Some("1"), mc, true)),
            "SC13_MICRO_HISTORY=\"1\": only with SC13_MICRO_STEP at a small step (the history records what the helper did with each car; off and count are refused)"
        );
    }
    assert_eq!(
        msg(p(Some("1"), &on, false)),
        "SC13_MICRO_HISTORY=\"1\": needs SC13_CROSSING_COUNT=1 and SC13_CROSSING_HEADWAY=1 (the history is read at the crossing, by the headway's class on the frame clock)"
    );
    let mut h = on;
    h.history = true;
    assert_eq!(
        h.to_string(),
        "on (small step 0.0111 dt), rules gen+path+flags, history"
    );
}

/// The lines: the table verbatim (all zero), every line under 1,900 bytes
/// with every cell at its maximum, every entry on one bits line.
#[test]
fn history_lines() {
    let z = HistSnapshot::default();
    assert_eq!(
        HistLine(&z).to_string(),
        "crossings with a headway by the follower's history since it last stood or crossed (rows), columns = frames between the two crossings on the frame clock [0-1 2 3 4-5 6-8 9+ >=120s]: no history [0 0 0 0 0 0 0]; clean [0 0 0 0 0 0 0]; ahead only [0 0 0 0 0 0 0]; one miss [0 0 0 0 0 0 0]; several [0 0 0 0 0 0 0]; frames 0, read 0, crossings without a headway 0 (in a box, all 0), game starts completed at the crossing 0, car sub-steps recorded 0, without a row 0, rows taken over 0"
    );
    assert_eq!(
        SplitLine(&z, Split::Start).to_string(),
        "columns = frames between the two crossings on the frame clock [0-1 2 3 4-5 6-8 9+ >=120s]; began with a start (start or game start): clean [0 0 0 0 0 0 0], ahead only [0 0 0 0 0 0 0], one miss [0 0 0 0 0 0 0], several [0 0 0 0 0 0 0]"
    );
    assert_eq!(
        SplitLine(&z, Split::Stood).to_string(),
        "columns = frames between the two crossings on the frame clock [0-1 2 3 4-5 6-8 9+ >=120s]; kept moving since the leader crossed (delay record): clean [0 0 0 0 0 0 0], ahead only [0 0 0 0 0 0 0], one miss [0 0 0 0 0 0 0], several [0 0 0 0 0 0 0]; stood since the leader crossed (delay record): clean [0 0 0 0 0 0 0], ahead only [0 0 0 0 0 0 0], one miss [0 0 0 0 0 0 0], several [0 0 0 0 0 0 0]"
    );
    assert_eq!(
        SplitLine(&z, Split::Length).to_string(),
        "columns = frames between the two crossings on the frame clock [0-1 2 3 4-5 6-8 9+ >=120s]; sum of car sub-steps since the reset: clean [0 0 0 0 0 0 0], ahead only [0 0 0 0 0 0 0], one miss [0 0 0 0 0 0 0], several [0 0 0 0 0 0 0]; of them bound and moving: clean [0 0 0 0 0 0 0], ahead only [0 0 0 0 0 0 0], one miss [0 0 0 0 0 0 0], several [0 0 0 0 0 0 0]"
    );
    assert_eq!(
        BitsLine(&z, 0).to_string(),
        "with / alone (a miss: the only miss; clean and ahead bits may be beside it), columns = frames between the two crossings on the frame clock [0-1 2 3 4-5 6-8 9+ >=120s]; known [0 0 0 0 0 0 0] / [0 0 0 0 0 0 0]; start [0 0 0 0 0 0 0] / [0 0 0 0 0 0 0]; free const [0 0 0 0 0 0 0] / [0 0 0 0 0 0 0]; free accel (ahead) [0 0 0 0 0 0 0] / [0 0 0 0 0 0 0]"
    );
    let big = HistSnapshot::all(u64::MAX);
    let mut lines = vec![
        HistLine(&big).to_string(),
        SplitLine(&big, Split::Start).to_string(),
        SplitLine(&big, Split::Stood).to_string(),
        SplitLine(&big, Split::Length).to_string(),
    ];
    let mut names = 0;
    for b in 0..BIT_LINES {
        let l = BitsLine(&big, b).to_string();
        names += l.matches(" / [").count();
        lines.push(l);
    }
    assert_eq!(names, ENTRIES, "every bit and note on a line");
    assert!(
        BitsLine(&big, BIT_LINES)
            .to_string()
            .ends_with("9+ >=120s]")
    );
    for l in &lines {
        // The longest prefix: "micro_step history bits 11 hour (game min
        // 4294967295 -> 4294967295): ".
        assert!(l.len() + 70 < 2048, "{} bytes: {l}", l.len());
        assert!(l.len() < 1900, "{} bytes", l.len());
    }
    assert!(HistInstallLine.to_string().len() < 1900);
    // The delta.
    let d = big.delta(&HistSnapshot::all(1));
    assert_eq!((d.get(X_READ), d.frames), (u64::MAX - 1, u64::MAX - 1));
}
