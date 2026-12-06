//! Host tests of the §36.58 census: the frame clock, the flip logic, the
//! lazy walk, the record reset and identity, the time sums, the events and
//! stages, the parse rules and the line bound.

use core::sync::atomic::AtomicU32;

use super::*;
use crate::delay_count::{FACTS, Regs, Site};

/// A heap value of all-zero bytes (the 2 MiB table is not built on the
/// test thread's stack).
fn zeroed<T>() -> Box<T> {
    // SAFETY: only used for `Recs` / `Touched`, which are arrays of
    // atomics whose all-zero bytes are their `new()` value.
    unsafe { Box::<T>::new_zeroed().assume_init() }
}

/// A census on its own statics (leaked; tests run in parallel).
fn census() -> Census<'static> {
    let c = Census {
        state: Box::leak(Box::new(CensusState::new())),
        fc: Box::leak(Box::new(FrameClock::new())),
        recs: Box::leak(zeroed::<Recs>()),
        touched: Box::leak(zeroed::<Touched>()),
        cursor: Box::leak(Box::new(Cursor::new())),
        clock: Box::leak(Box::new(AtomicU32::new(0))),
        cells: Box::leak(Box::new(CensusCells::new())),
        stats: Box::leak(Box::new(CensusStats::new())),
    };
    c.arm();
    c
}

/// 8 cars: agent `i` at `0x0100_0000 + 0x200 i`, entry at `0x0200_0000 +
/// 0x20 i` with `transIdx` `5 i + 1`; fields by a closure.
struct World {
    mem: std::cell::RefCell<std::collections::HashMap<u32, u32>>,
}

impl World {
    fn new() -> Self {
        let w = Self {
            mem: std::cell::RefCell::new(std::collections::HashMap::new()),
        };
        for i in 0..8 {
            w.set(entry(i) + FACTS.trans_idx, ti(i));
            w.set(agent(i) + field::LINE, f32::MAX.to_bits());
            w.set(agent(i) + field::LEADER, u32::MAX);
        }
        w
    }
    fn set(&self, a: u32, v: u32) {
        self.mem.borrow_mut().insert(a, v);
    }
    fn rd(&self) -> impl Fn(u32) -> u32 + '_ {
        |a| self.mem.borrow().get(&a).copied().unwrap_or(0)
    }
}

const fn agent(i: u32) -> u32 {
    0x0100_0000 + 0x200 * i
}
const fn entry(i: u32) -> u32 {
    0x0200_0000 + 0x20 * i
}
const fn ti(i: u32) -> u32 {
    5 * i + 1
}

const STEP_Q: u32 = 0x0001_0000;

/// A frame of `k` pieces of `STEP_Q` quanta each.
fn frame(c: &Census<'_>, k: u32) {
    c.frame_begin(true, k, k * STEP_Q);
}

fn cell(c: &Census<'_>, i: usize) -> u64 {
    c.stats.snapshot().get(i)
}

fn regs(eax: u32, args: &[u32]) -> Regs {
    let mut r = Regs {
        eax,
        ..Regs::default()
    };
    for (d, a) in r.args.iter_mut().zip(args) {
        *d = *a;
    }
    r
}

#[test]
fn bins_and_polarity() {
    assert_eq!(
        (0..=9).map(bin).collect::<Vec<_>>(),
        [0, 0, 1, 2, 3, 4, 5, 6, 6, 6]
    );
    assert_eq!(
        (0..=6).map(stage_bin).collect::<Vec<_>>(),
        [0, 0, 1, 2, 3, 4, 4]
    );
    // Hold polarities as built (Q22 §3 W7/W11/W12, §8 C16e/f, C17a/c,
    // C18c, C19k, C13; SPEC_COUNT §4.1).
    for k in [K_WALK_EXIT, K_ALLWAY_EXIT, K_ALLWAY_ORDER, K_STOP_EXIT] {
        assert!(is_hold(k, 0x1234_5600), "{k}: al == 0 holds");
        assert!(!is_hold(k, 1), "{k}");
    }
    for k in [K_WALK_STOP, K_WALK_GATE, K_YIELD, K_GREEN, K_MERGE] {
        assert!(is_hold(k, 0x0000_0101), "{k}: al != 0 holds");
        assert!(!is_hold(k, 0x0000_0100), "{k}: only al");
    }
    assert!(is_hold(K_STOP_UPSTREAM, 7));
    assert!(!is_hold(K_STOP_UPSTREAM, u32::MAX));
    assert_eq!(site_kind(Site::ExitPre), Some(K_WALK_EXIT));
    assert_eq!(site_kind(Site::ExitTurn), None, "0x72f9e1 is not a kind");
    assert_eq!(site_kind(Site::StopNoOpp), None, "0x733fb8 is not a kind");
    assert_eq!(KIND_NAMES.len(), KINDS);
    assert_eq!(EV_ROWS, 25);
    // States: line bound, bits, bit 9 / 10 hold when CLEAR, the all-way
    // leader.
    let h = state_holds(0, f32::MAX.to_bits(), u32::MAX);
    assert_eq!(h, (1 << (S_REL9 - S_LINE)) | (1 << (S_BOX10 - S_LINE)));
    let h = state_holds(0x20 | 0x200 | 0x400, 12.0f32.to_bits(), 3);
    assert_eq!(
        h,
        (1 << (S_LINE - S_LINE)) | (1 << (S_WAIT5 - S_LINE)) | (1 << (S_ALLWAY_LEADER - S_LINE))
    );
    assert_ne!(
        state_holds(1 << 19, 0, u32::MAX) & (1 << (S_RES - S_LINE)),
        0
    );
}

#[test]
fn frame_clock_publishes_frame_piece_and_time_left() {
    let c = census();
    assert_eq!(c.fc.piece(), None, "no frame yet");
    c.frame_begin(true, 3, 3 * STEP_Q);
    assert_eq!(c.fc.piece(), None, "no piece yet");
    c.piece_begin(STEP_Q);
    let p1 = c.fc.piece().unwrap();
    assert_eq!((p1.j, p1.left), (1, (3 * STEP_Q) >> 8));
    c.piece_begin(STEP_Q);
    c.piece_begin(STEP_Q);
    let p3 = c.fc.piece().unwrap();
    assert_eq!((p3.frame, p3.j, p3.left), (p1.frame, 3, STEP_Q >> 8));
    c.frame_end();
    assert_eq!(c.fc.piece(), None);
    // Another instance's call: no census frame, its pieces ignored.
    c.frame_begin(false, 1, STEP_Q);
    c.piece_begin(STEP_Q);
    assert_eq!(c.fc.piece(), None);
    // A pass-through frame is one piece.
    c.frame_begin(true, 1, STEP_Q);
    c.piece_begin(STEP_Q);
    let p = c.fc.piece().unwrap();
    assert_eq!((p.j, p.left), (1, STEP_Q >> 8));
    assert_ne!(p.frame, p1.frame, "a new serial");
    c.frame_end();
    let s = c.stats.snapshot();
    assert_eq!(s.get(C_FRAMES_K + 2), 1);
    assert_eq!(s.get(C_FRAMES_K), 1);
    assert_eq!(s.get(C_PIECES), 4);
    // The serial is never 0.
    c.fc.frame.store(u32::MAX, Ordering::Relaxed);
    frame(&c, 1);
    assert_eq!(c.fc.frame.load(Ordering::Relaxed), 1);
}

#[test]
fn plan_pieces_of_pass_and_split() {
    use crate::car_step::{CarStepPlan, PassReason, Pieces, PlanKind};
    let dt = 8.0 / 120.0;
    let pass = CarStepPlan::pass(true, PassReason::Gate);
    assert_eq!(plan_pieces(&pass, dt), (1, quanta(dt)));
    let split = CarStepPlan {
        car: true,
        kind: PlanKind::Split {
            pieces: Pieces {
                k: 6,
                step: dt / 6.0,
                last: dt - 5.0 * (dt / 6.0),
            },
            cost_fn: 0,
            extra: 0,
        },
    };
    let (k, q) = plan_pieces(&split, dt);
    assert_eq!(k, 6);
    assert!(q.abs_diff(quanta(dt)) <= 6, "{q} vs {}", quanta(dt));
}

#[test]
fn first_answer_then_one_flip_per_car_per_frame_per_kind() {
    let c = census();
    let w = World::new();
    let rd = w.rd();
    frame(&c, 6);
    // Car 0, green: hold at pieces 1..2, go at 3, hold at 4, go at 5.
    for (j, eax) in [(1, 1), (2, 1), (3, 0), (4, 1), (5, 0)] {
        c.piece_begin(STEP_Q);
        assert_eq!(c.fc.piece().unwrap().j, j);
        c.test(&rd, K_GREEN, entry(0), agent(0), eax);
    }
    // Car 1, yield: first asked at piece 5 (go), then hold at 6.
    c.test(&rd, K_YIELD, entry(1), agent(1), 0);
    c.piece_begin(STEP_Q);
    c.test(&rd, K_YIELD, entry(1), agent(1), 1);
    c.frame_end();
    let g = |i| cell(&c, i);
    assert_eq!(g(kc(K_GREEN, KC_FIRST_HOLD)), 1, "first hold at piece 1");
    assert_eq!(g(kc(K_GREEN, KC_HG) + 2), 1, "hold -> go at piece 3");
    assert_eq!(
        (0..BINS).map(|b| g(kc(K_GREEN, KC_HG) + b)).sum::<u64>(),
        1,
        "one flip only"
    );
    assert_eq!(
        (0..BINS).map(|b| g(kc(K_GREEN, KC_GH) + b)).sum::<u64>(),
        0,
        "the hold at piece 4 is not a second flip"
    );
    // Time left at the start of piece 3 of 6: 4 pieces.
    assert_eq!(g(kc(K_GREEN, KC_HG_T)), u64::from((4 * STEP_Q) >> 8));
    assert_eq!(g(kc(K_YIELD, KC_FIRST_GO) + 4), 1, "first at piece 5");
    assert_eq!(g(kc(K_YIELD, KC_GH) + 5), 1, "go -> hold at piece 6");
    assert_eq!(g(kc(K_YIELD, KC_GH_T)), u64::from(STEP_Q >> 8));
    assert_eq!(g(C_CAR_FRAMES), 2);
    // The next frame starts over (reset by frame serial): green go at
    // piece 1 is a first answer, not a flip.
    frame(&c, 2);
    c.piece_begin(STEP_Q);
    c.test(&rd, K_GREEN, entry(0), agent(0), 0);
    c.frame_end();
    assert_eq!(g(kc(K_GREEN, KC_FIRST_GO)), 1);
    assert_eq!(g(kc(K_GREEN, KC_GH)), 0);
}

#[test]
fn regular_step_control_has_no_flip_and_no_later_bin() {
    let c = census();
    let w = World::new();
    let rd = w.rd();
    for f in 0..20u32 {
        frame(&c, 1);
        c.piece_begin(STEP_Q);
        for i in 0..4 {
            let eax = (f + i) & 1;
            c.test(&rd, K_GREEN, entry(i), agent(i), eax);
            c.test(&rd, K_ALLWAY_ORDER, entry(i), agent(i), eax);
            c.on_move(&rd, agent(i), ti(i), 0, 0);
        }
        c.frame_end();
    }
    let s = c.stats.snapshot();
    for k in 0..KINDS {
        for b in 0..BINS {
            assert_eq!(s.get(kc(k, KC_HG) + b), 0, "{k}");
            assert_eq!(s.get(kc(k, KC_GH) + b), 0, "{k}");
            if b > 0 {
                assert_eq!(s.get(kc(k, KC_FIRST_GO) + b), 0, "{k}");
                assert_eq!(s.get(kc(k, KC_FIRST_HOLD) + b), 0, "{k}");
            }
        }
    }
    assert_eq!(s.get(C_FRAMES_K), 20);
}

#[test]
fn identity_change_on_a_reused_trans_idx() {
    let c = census();
    let w = World::new();
    let rd = w.rd();
    frame(&c, 3);
    c.piece_begin(STEP_Q);
    c.test(&rd, K_GREEN, entry(0), agent(0), 1);
    c.piece_begin(STEP_Q);
    // Another agent on the same entry (transIdx reused): its own first
    // answer, no flip against the old car.
    c.test(&rd, K_GREEN, entry(0), agent(7), 0);
    c.frame_end();
    let g = |i| cell(&c, i);
    assert_eq!(g(C_IDENTITY), 1);
    assert_eq!(g(kc(K_GREEN, KC_FIRST_HOLD)), 1);
    assert_eq!(g(kc(K_GREEN, KC_FIRST_GO) + 1), 1);
    assert_eq!(g(kc(K_GREEN, KC_HG) + 1), 0);
    assert_eq!(g(C_CAR_FRAMES), 2, "the old car's frame is counted");
    // Checks: outside a piece, a bad pointer, an index over the table.
    c.test(&rd, K_GREEN, entry(0), agent(0), 1);
    frame(&c, 1);
    c.piece_begin(STEP_Q);
    c.test(&rd, K_GREEN, 0x10, agent(0), 1);
    w.set(entry(3) + FACTS.trans_idx, MAX_IDX);
    c.test(&rd, K_GREEN, entry(3), agent(3), 1);
    c.frame_end();
    assert_eq!(g(C_NO_PIECE), 1);
    assert_eq!(g(C_BAD_PTR), 1);
    assert_eq!(g(C_INDEX_OVER), 1);
}

/// One walk of car `i` at the current piece: exitClear, then the stop
/// query, then the gate (each only while the walk has not held).
fn walk(c: &Census<'_>, rd: &impl Fn(u32) -> u32, i: u32, exit: u32, stop: u32, gate: Option<u32>) {
    let link = 40 + i;
    let _ = c.walk_exit(rd, &[entry(i), agent(i), link, 1, 0, 0, 0, 0], exit);
    if exit & 0xff == 0 {
        return;
    }
    c.walk_stop(agent(i), 0x77, link, stop);
    if stop & 0xff != 0 {
        return;
    }
    if let Some(gv) = gate {
        c.walk_gate(rd, entry(i), agent(i), (link, 1), gv);
    }
}

#[test]
fn the_walk_is_finalized_lazily_by_piece() {
    let c = census();
    let w = World::new();
    let rd = w.rd();
    frame(&c, 4);
    // Piece 1: the light holds (exit asked go, stop hold).
    c.piece_begin(STEP_Q);
    walk(&c, &rd, 0, 1, 1, None);
    // Nothing counted yet: the walk's answer is known at the next walk.
    assert_eq!(c.cells.get(kc(K_WALK_STOP, KC_FIRST_HOLD)), 0);
    // Piece 2: everything go, the gate asked too.
    c.piece_begin(STEP_Q);
    walk(&c, &rd, 0, 1, 0, Some(0));
    assert_eq!(c.cells.get(kc(K_WALK_STOP, KC_FIRST_HOLD)), 1);
    assert_eq!(c.cells.get(kc(K_WALK_EXIT, KC_FIRST_GO)), 1);
    // Piece 3: exitClear holds (the walk ends there).
    c.piece_begin(STEP_Q);
    walk(&c, &rd, 0, 0, 0, None);
    // Piece 4: not walked; the frame's end applies piece 3.
    c.piece_begin(STEP_Q);
    c.frame_end();
    let g = |i| cell(&c, i);
    assert_eq!(g(kc(K_WALK_STOP, KC_HG) + 1), 1, "stop: hold -> go at 2");
    assert_eq!(g(kc(K_WALK_GATE, KC_FIRST_GO) + 1), 1, "gate first at 2");
    assert_eq!(g(kc(K_WALK_EXIT, KC_GH) + 2), 1, "exit: go -> hold at 3");
    assert_eq!(g(kc(K_WALK_EXIT, KC_GH_T)), u64::from((2 * STEP_Q) >> 8));
    assert_eq!(g(C_WALK_CURSOR), 0);
    assert_eq!(g(C_WALK_LOST), 0);
    // The stop query needs the exitClear call of the same car and leg in
    // the piece.
    frame(&c, 1);
    c.piece_begin(STEP_Q);
    c.walk_stop(agent(1), 0x77, 41, 0);
    let _ = c.walk_exit(&rd, &[entry(1), agent(1), 41, 0, 0, 0, 0, 0], 1);
    c.walk_stop(agent(1), 0x77, 99, 0);
    c.walk_stop(agent(2), 0x77, 41, 0);
    c.frame_end();
    assert_eq!(g(C_WALK_CURSOR), 3);
    // A second walk of a car in one piece after a hold is counted.
    frame(&c, 1);
    c.piece_begin(STEP_Q);
    walk(&c, &rd, 2, 0, 0, None);
    walk(&c, &rd, 2, 1, 0, None);
    c.frame_end();
    assert_eq!(g(C_WALK_AGAIN), 1);
}

#[test]
fn states_events_and_stages() {
    let c = census();
    let w = World::new();
    let rd = w.rd();
    let a = agent(0);
    let v = |x: f32| x.to_bits();
    frame(&c, 4);
    // Piece 1: moving in stop mode, snaps to rest (v 3 -> 0.4).
    c.piece_begin(STEP_Q);
    w.set(a + field::FLAGS, 0x1 | 0x10);
    w.set(a + field::SPEED, v(0.4));
    c.on_move(&rd, a, ti(0), 0, v(3.0));
    // (C of piece 1 sets the wait bit 7 after the speed update.)
    // Piece 2: standing with bit 7; released (green, bit 9).
    c.piece_begin(STEP_Q);
    w.set(a + field::FLAGS, 0x1 | 0x80);
    w.set(a + field::SPEED, 0);
    c.on_move(&rd, a, ti(0), v(0.1), 0);
    c.release(&rd, entry(0), a, 0, 0);
    // Piece 3: the first move after the stand, then a box entry (site 5).
    c.piece_begin(STEP_Q);
    w.set(a + field::FLAGS, 0x200);
    w.set(a + field::SPEED, v(4.0));
    c.on_move(&rd, a, ti(0), v(0.2), 0);
    c.box_entry(&rd, entry(0), a, 5);
    // Piece 4: the box exit.
    c.piece_begin(STEP_Q);
    c.box_exit(&rd, entry(0), a, false);
    c.frame_end();
    let g = |i| cell(&c, i);
    assert_eq!(g(ev(EV_SNAP, 0)), 1);
    assert_eq!(
        g(ev(EV_WAIT + 2, 0)),
        1,
        "bit 7 gained, at the earlier visit"
    );
    assert_eq!(g(ev(EV_REL, 1)), 1, "green release at piece 2");
    assert_eq!(g(ev(EV_PATH, 1)), 1, "bit 9 at piece 2");
    assert_eq!(g(ev(EV_FIRST_MOVE, 2)), 1);
    assert_eq!(g(ev(EV_ENTRY + 5, 2)), 1);
    assert_eq!(g(ev(EV_BOX_EXIT, 3)), 1);
    // Stages: snap, wait, release, first move, entry, exit = 6 (path not).
    assert_eq!(g(C_STAGE + 4), 1);
    for (p, name) in PAIR_NAMES.iter().enumerate() {
        assert_eq!(g(C_PAIR + p), 1, "{name}");
    }
    assert_eq!(g(C_XGAIN), 0);
    // States: stop mode held at pieces 1-2 then went (hold -> go at 3);
    // the box: never in (hold first, no flip); bit 9: go at 3.
    assert_eq!(g(kc(S_STOP, KC_FIRST_HOLD)), 1);
    assert_eq!(g(kc(S_STOP, KC_HG) + 2), 1);
    assert_eq!(g(kc(S_REL9, KC_HG) + 2), 1);
    assert_eq!(g(kc(S_WAIT5 + 2, KC_FIRST_GO)), 1);
    assert_eq!(g(kc(S_WAIT5 + 2, KC_GH) + 1), 1);
    // A wait bit gained across a frame end: in the events, not in 1d.
    frame(&c, 1);
    c.piece_begin(STEP_Q);
    w.set(a + field::FLAGS, 0);
    c.on_move(&rd, a, ti(0), 0, 0);
    c.frame_end();
    frame(&c, 1);
    c.piece_begin(STEP_Q);
    w.set(a + field::FLAGS, 0x20);
    c.on_move(&rd, a, ti(0), 0, 0);
    c.release(&rd, entry(0), a, 2, 1);
    c.frame_end();
    assert_eq!(g(C_XGAIN), 1);
    assert_eq!(g(ev(EV_WAIT, 0)), 1);
    assert_eq!(g(C_PAIR), 1, "no new wait -> release pair");
}

#[test]
fn delay_post_maps_sites_to_kinds_and_keeps_eax() {
    let c = census();
    let w = World::new();
    let rd = w.rd();
    frame(&c, 2);
    c.piece_begin(STEP_Q);
    let (e, a) = (entry(0), agent(0));
    for (site, eax) in [
        (Site::ExitAllway, 0x0BAD_0001),
        (Site::Allway, 0x0BAD_0000),
        (Site::ExitStop, 1),
        (Site::Merge, 0),
    ] {
        let r = regs(eax, &[e, a, 7, 1, 0]);
        assert_eq!(c.on_delay_post(&rd, site, &r), eax, "{site:?}");
    }
    for (site, eax) in [
        (Site::StopEmpty, u32::MAX),
        (Site::Yield, 1),
        (Site::Green, 0),
    ] {
        let mut r = regs(eax, &[0x123, 7]);
        r.ebx = e;
        r.esi = a;
        assert_eq!(c.on_delay_post(&rd, site, &r), eax, "{site:?}");
    }
    // Sites that are not kinds: nothing.
    let r = regs(5, &[e, a]);
    assert_eq!(c.on_delay_post(&rd, Site::ExitTurn, &r), 5);
    c.frame_end();
    let g = |k, off| cell(&c, kc(k, off));
    assert_eq!(g(K_ALLWAY_EXIT, KC_FIRST_GO), 1);
    assert_eq!(g(K_ALLWAY_ORDER, KC_FIRST_HOLD), 1);
    assert_eq!(g(K_STOP_EXIT, KC_FIRST_GO), 1);
    assert_eq!(g(K_MERGE, KC_FIRST_GO), 1);
    assert_eq!(g(K_STOP_UPSTREAM, KC_FIRST_GO), 1);
    assert_eq!(g(K_YIELD, KC_FIRST_HOLD), 1);
    assert_eq!(g(K_GREEN, KC_FIRST_GO), 1);
}

#[test]
fn touched_list_finalizes_every_car_of_the_frame() {
    let c = census();
    let w = World::new();
    let rd = w.rd();
    frame(&c, 1);
    c.piece_begin(STEP_Q);
    for i in 0..8 {
        c.test(&rd, K_GREEN, entry(i), agent(i), 1);
    }
    assert_eq!(c.touched.len(), 8);
    c.frame_end();
    assert!(c.touched.is_empty());
    assert_eq!(cell(&c, C_CAR_FRAMES), 8);
    // A full list: counted, the record is finalized at its next touch.
    let t = zeroed::<Touched>();
    for i in 0..MAX_IDX {
        assert!(t.push(i));
    }
    assert!(!t.push(1));
}

#[test]
fn lines_are_under_the_bound() {
    let big = CensusSnapshot::all(u64::MAX);
    let mut lines = vec![MainLine(&big).to_string()];
    for (_, rows) in EVENT_LINES {
        lines.push(EventLine(&big, rows).to_string());
    }
    for k in 0..KINDS {
        lines.push(KindLine(&big, k).to_string());
    }
    lines.push(InstallLine.to_string());
    for l in &lines {
        let full = format!("decision census kind hour (game min 1000000 -> 1000060): {l}");
        assert!(full.len() < 1_900, "{} bytes: {full}", full.len());
    }
    // An example of each form (the notes quote these).
    let mut s = CensusSnapshot {
        frames: 3,
        ..CensusSnapshot::default()
    };
    s.cells[C_FRAMES_K + 5] = 3;
    s.cells[C_PIECES] = 18;
    s.cells[kc(K_GREEN, KC_FIRST_HOLD)] = 40;
    s.cells[kc(K_GREEN, KC_HG) + 2] = 1;
    s.cells[kc(K_GREEN, KC_HG_T)] = 2185;
    let l = KindLine(&s, K_GREEN).to_string();
    assert_eq!(
        l,
        "c.green (0x7343dd, hold al != 0): by piece [1 2 3 4 5 6 7+]; first go [0 0 0 0 0 0 0], first hold [40 0 0 0 0 0 0]; hold->go [0 0 1 0 0 0 0] game s left 4.0; go->hold [0 0 0 0 0 0 0] game s left 0.0"
    );
    let m = MainLine(&s).to_string();
    assert!(
        m.starts_with(
            "frames 3; frames by pieces k [1 2 3 4 5 6 7+] [0 0 0 0 0 3 0]; pieces 18; car-frames 0;"
        ),
        "{m}"
    );
}

// ---------------------------------------------------------------------------
// The setting.

fn with(delay: bool, head: crate::head_release::HeadMode) -> CensusWith {
    CensusWith {
        micro: false,
        delay,
        head,
        late: false,
    }
}

#[test]
fn parse_rules_and_refusals_verbatim() {
    use crate::car_step::CarStepConfig;
    use crate::head_release::HeadMode;
    let get = |v: &'static str| move |k: &str| (k == DECISION_CENSUS_ENV).then(|| v.to_string());
    let cs = CarStepConfig::default();
    let ok = with(true, HeadMode::Count);
    assert_eq!(
        CensusConfig::from_env(|_| None, &cs, &ok).unwrap(),
        CensusConfig::OFF
    );
    assert_eq!(
        CensusConfig::from_env(get("0"), &cs, &ok).unwrap(),
        CensusConfig::OFF
    );
    let on = CensusConfig::from_env(get(" 1 "), &cs, &ok).unwrap();
    assert!(on.requested && !on.changes_game());
    let msg = |g, cs: &CarStepConfig, w: &CensusWith| {
        CensusConfig::from_env(g, cs, w).unwrap_err().to_string()
    };
    assert_eq!(
        msg(get("2"), &cs, &ok),
        "SC13_DECISION_CENSUS=\"2\": expected 0 or 1"
    );
    assert_eq!(
        msg(get("on"), &cs, &ok),
        "SC13_DECISION_CENSUS=\"on\": expected 0 or 1"
    );
    let mut w = ok;
    w.micro = true;
    assert_eq!(
        msg(get("1"), &cs, &w),
        "SC13_DECISION_CENSUS=\"1\": not valid with SC13_MICRO_STEP (or SC13_STEP_FIX=helper): the micro step owns the callee of the speed update 0x733ada and the stop query 0x730176 in other modes"
    );
    let mut c2 = cs;
    c2.two_rate = crate::two_rate::MODE_SKIP;
    assert_eq!(
        msg(get("1"), &c2, &ok),
        "SC13_DECISION_CENSUS=\"1\": not valid with SC13_CAR_STEP_TWO_RATE: two-rate stepping skips the walk and the integrator of some cars on some pieces"
    );
    let mut c2 = cs;
    c2.extra = Some(1);
    assert_eq!(
        msg(get("1"), &c2, &ok),
        "SC13_DECISION_CENSUS=\"1\": not valid with SC13_CAR_STEP_EXTRA: an extra piece runs the walk and the integrator without being a piece of the frame"
    );
    let mut c2 = cs;
    c2.part_time = true;
    assert_eq!(
        msg(get("1"), &c2, &ok),
        "SC13_DECISION_CENSUS=\"1\": not valid with SC13_CAR_STEP_PART_TIME: the part timers own the pre-pass call #6 0x7360b7"
    );
    let mut c2 = cs;
    c2.sleep = crate::car_sleep::SLEEP_VERIFY;
    assert_eq!(
        msg(get("1"), &c2, &ok),
        "SC13_DECISION_CENSUS=\"1\": not valid with SC13_CAR_STEP_SLEEP: a sleeping car skips the walk and the integrator on some pieces"
    );
    let mut w = ok;
    w.late = true;
    assert_eq!(
        msg(get("1"), &cs, &w),
        "SC13_DECISION_CENSUS=\"1\": not valid with SC13_LATE_ADMISSION: it shares the exitClear stubs in another mode"
    );
    assert_eq!(
        msg(get("1"), &cs, &with(false, HeadMode::Count)),
        "SC13_DECISION_CENSUS=\"1\": needs SC13_DELAY_COUNT=1: the census runs inside the delay count's stubs and reads its release records"
    );
    for m in [
        HeadMode::Off,
        HeadMode::Signal,
        HeadMode::Merge,
        HeadMode::Both,
    ] {
        assert_eq!(
            msg(get("1"), &cs, &with(true, m)),
            "SC13_DECISION_CENSUS=\"1\": needs SC13_HEAD_RELEASE=count: the walk's stop query 0x730176 and gate 0x7301ae are the head release's stubs, and count keeps them vanilla",
            "{m:?}"
        );
    }
}

// ---------------------------------------------------------------------------
// §36.58.11 the freeze.

fn census_with(freeze: u32) -> Census<'static> {
    let c = census();
    c.arm_with(freeze);
    c
}

#[test]
fn freeze_parse_and_refusals_verbatim() {
    use crate::car_step::CarStepConfig;
    use crate::head_release::HeadMode;
    let cs = CarStepConfig::default();
    let ok = with(true, HeadMode::Count);
    let env = |census: Option<&'static str>, freeze: &'static str| {
        move |k: &str| match k {
            DECISION_CENSUS_ENV => census.map(str::to_string),
            DECISION_FREEZE_ENV => Some(freeze.to_string()),
            _ => None,
        }
    };
    for (v, m) in [
        ("release", FREEZE_RELEASE),
        ("walk", FREEZE_WALK),
        ("all", FREEZE_ALL),
        ("release, walk", FREEZE_ALL),
        ("Walk,release", FREEZE_ALL),
        ("release,release", FREEZE_RELEASE),
    ] {
        let c = CensusConfig::from_env(env(Some("1"), v), &cs, &ok).unwrap();
        assert_eq!((c.requested, c.freeze), (true, m), "{v}");
        assert!(c.changes_game(), "{v}: the freeze changes the game");
    }
    let c = CensusConfig::from_env(env(Some("1"), "all"), &cs, &ok).unwrap();
    assert_eq!(
        c.to_string(),
        "on, freeze release,walk (a diagnostic: CHANGES the game)"
    );
    for v in ["", "x", "release,,walk", "release;walk", "none"] {
        assert_eq!(
            CensusConfig::from_env(env(Some("1"), v), &cs, &ok)
                .unwrap_err()
                .to_string(),
            format!("SC13_DECISION_FREEZE={v:?}: expected a comma list of release, walk or all"),
        );
    }
    for census in [None, Some("0")] {
        assert_eq!(
            CensusConfig::from_env(env(census, "release"), &cs, &ok)
                .unwrap_err()
                .to_string(),
            "SC13_DECISION_FREEZE=\"release\": needs SC13_DECISION_CENSUS=1 (the freeze acts in the census's bodies)"
        );
    }
    // The census's own refusal comes first.
    assert_eq!(
        CensusConfig::from_env(env(Some("1"), "walk"), &cs, &with(false, HeadMode::Count))
            .unwrap_err()
            .problem,
        CensusEnvProblem::NoDelay
    );
}

#[test]
fn release_freeze_holds_after_piece_one_only_and_never_goes() {
    let c = census_with(FREEZE_RELEASE);
    let w = World::new();
    let rd = w.rd();
    let (e, a) = (entry(0), agent(0));
    let post = |site: Site, eax: u32| -> u32 {
        let mut r = regs(eax, &[e, a, 3, 1, 0]);
        r.ebx = e;
        r.esi = a;
        c.on_delay_post(&rd, site, &r)
    };
    frame(&c, 3);
    // Piece 1: every answer is the game's.
    c.piece_begin(STEP_Q);
    assert_eq!(post(Site::Allway, 0x0BAD_0001), 0x0BAD_0001);
    assert_eq!(post(Site::ExitStop, 1), 1);
    assert_eq!(post(Site::Yield, 0x0BAD_0000), 0x0BAD_0000);
    assert_eq!(post(Site::Merge, 0), 0);
    // Piece 2: the go answers become holds (only al; upper bytes kept).
    c.piece_begin(STEP_Q);
    assert_eq!(post(Site::Allway, 0x0BAD_0001), 0x0BAD_0000, "al = 0");
    assert_eq!(post(Site::ExitStop, 0x0000_0101), 0x0000_0100, "al = 0");
    assert_eq!(post(Site::Yield, 0x0BAD_0000), 0x0BAD_0001, "al = 1");
    assert_eq!(post(Site::Merge, 0), 1, "al = 1");
    // A hold stays a hold (forced, not withheld).
    assert_eq!(post(Site::Yield, 0x0000_00FF), 0x0000_0001);
    // Not frozen: the green, the upstream search, the all-way exitClear,
    // the walk (without `walk`).
    assert_eq!(post(Site::Green, 0), 0);
    assert_eq!(post(Site::StopEmpty, u32::MAX), u32::MAX);
    assert_eq!(post(Site::ExitAllway, 1), 1);
    c.frame_end();
    let g = |i| cell(&c, i);
    for fz in [FZ_ALLWAY, FZ_STOP, FZ_MERGE] {
        assert_eq!(g(fzc(fz, false)), 0, "{fz}: never at piece 1");
        assert_eq!(g(fzc(fz, false) + 1), 1, "{fz}");
        assert_eq!(g(fzc(fz, true) + 1), 1, "{fz}: a go withheld");
    }
    assert_eq!(g(fzc(FZ_YIELD, false) + 1), 2);
    assert_eq!(g(fzc(FZ_YIELD, true) + 1), 1, "the red one was a hold");
    for fz in FZ_WALK_EXIT..FZ_KINDS {
        assert_eq!(g(fzc(fz, false) + 1), 0, "{fz}");
    }
    // The census counts the originals: all-way go at 1 and 2, no flip.
    assert_eq!(g(kc(K_ALLWAY_ORDER, KC_FIRST_GO)), 1);
    assert_eq!(g(kc(K_ALLWAY_ORDER, KC_GH) + 1), 0);
    // The regular step: one piece, never forced.
    let c = census_with(FREEZE_ALL);
    for _ in 0..5 {
        frame(&c, 1);
        c.piece_begin(STEP_Q);
        let mut r = regs(1, &[e, a, 3, 1]);
        r.ebx = e;
        r.esi = a;
        assert_eq!(c.on_delay_post(&rd, Site::Allway, &r), 1);
        c.frame_end();
    }
    let s = c.stats.snapshot();
    assert_eq!((C_FZ..CELLS).map(|i| s.get(i)).sum::<u64>(), 0);
}

#[test]
fn walk_freeze_needs_the_same_car_test_and_leg() {
    let w = World::new();
    let rd = w.rd();
    let args = |i: u32, link: u32, dir: u32| [entry(i), agent(i), link, dir, 0, 0, 0, 0];
    for freeze in [0, FREEZE_WALK] {
        let c = census_with(freeze);
        frame(&c, 4);
        // Piece 1: car 0 held by the light at (nd 9, link 40); car 1 held
        // by exitClear at (link 41, dir 1); car 2 held by the gate at
        // (link 42, dir 0); car 3 all go.
        c.piece_begin(STEP_Q);
        assert_eq!(c.walk_exit(&rd, &args(0, 40, 1), 1), 1);
        assert_eq!(c.walk_stop(agent(0), 9, 40, 0x0000_0201), 0x201);
        assert_eq!(c.walk_exit(&rd, &args(1, 41, 1), 0), 0);
        assert_eq!(c.walk_exit(&rd, &args(2, 42, 0), 1), 1);
        assert_eq!(c.walk_stop(agent(2), 9, 42, 0), 0);
        assert_eq!(c.walk_gate(&rd, entry(2), agent(2), (42, 0), 1), 1);
        assert_eq!(c.walk_exit(&rd, &args(3, 43, 0), 1), 1);
        assert_eq!(c.walk_stop(agent(3), 9, 43, 0), 0);
        // Piece 2: every test says go.
        c.piece_begin(STEP_Q);
        let on = freeze != 0;
        assert_eq!(c.walk_exit(&rd, &args(0, 40, 1), 1), 1, "car 0 exit");
        let stop0 = c.walk_stop(agent(0), 9, 40, 0x0000_0200);
        assert_eq!(stop0, if on { 0x201 } else { 0x200 }, "car 0 light");
        assert_eq!(
            c.walk_exit(&rd, &args(1, 41, 1), 0x0000_0301),
            if on { 0x300 } else { 0x301 },
            "car 1 exitClear"
        );
        assert_eq!(c.walk_exit(&rd, &args(2, 42, 0), 1), 1);
        assert_eq!(c.walk_stop(agent(2), 9, 42, 0), 0, "car 2: not its test");
        assert_eq!(
            c.walk_gate(&rd, entry(2), agent(2), (42, 0), 0),
            u32::from(on),
            "car 2 gate"
        );
        // Another leg, another car: never forced.
        assert_eq!(c.walk_exit(&rd, &args(1, 41, 0), 1), 1, "car 1 other dir");
        assert_eq!(c.walk_exit(&rd, &args(3, 43, 0), 1), 1, "car 3");
        assert_eq!(c.walk_stop(agent(3), 9, 43, 0), 0, "car 3");
        c.frame_end();
        // The next frame: no piece-1 hold, nothing forced at piece 2.
        frame(&c, 2);
        c.piece_begin(STEP_Q);
        c.piece_begin(STEP_Q);
        assert_eq!(c.walk_exit(&rd, &args(1, 41, 1), 1), 1, "next frame");
        c.frame_end();
        let g = |i| cell(&c, i);
        let n = u64::from(on);
        assert_eq!(g(fzc(FZ_WALK_EXIT, false) + 1), n);
        assert_eq!(g(fzc(FZ_WALK_EXIT, true) + 1), n);
        assert_eq!(g(fzc(FZ_WALK_EXIT + 1, false) + 1), n);
        assert_eq!(g(fzc(FZ_WALK_EXIT + 2, false) + 1), n);
        assert_eq!(
            (C_FZ..CELLS).map(&g).sum::<u64>(),
            6 * n,
            "{freeze}: three forced, three withheld"
        );
        // The census counted the originals: car 0's light hold -> go at 2.
        assert_eq!(g(kc(K_WALK_STOP, KC_HG) + 1), 1, "{freeze}");
    }
}

#[test]
fn freeze_lines_are_under_the_bound() {
    let big = CensusSnapshot::all(u64::MAX);
    for walk in [false, true] {
        let l = FreezeLine(&big, walk, FREEZE_ALL).to_string();
        let full = format!("decision freeze release hour (game min 1000000 -> 1000060): {l}");
        assert!(full.len() < 1_900, "{} bytes", full.len());
    }
    let l = FreezeInstallLine(FREEZE_ALL).to_string();
    assert!(l.len() < 1_900);
    let mut s = CensusSnapshot::default();
    s.cells[fzc(FZ_ALLWAY, false) + 1] = 5;
    s.cells[fzc(FZ_ALLWAY, true) + 1] = 2;
    assert_eq!(
        FreezeLine(&s, false, FREEZE_RELEASE).to_string(),
        "freeze release; by piece [1 2 3 4 5 6 7+]; c.allway.order 0x733f1d al=0 forced [0 5 0 0 0 0 0] withheld [0 2 0 0 0 0 0]; c.stop.exit 0x733f9b al=0 forced [0 0 0 0 0 0 0] withheld [0 0 0 0 0 0 0]; c.yield 0x73411b al=1 forced [0 0 0 0 0 0 0] withheld [0 0 0 0 0 0 0]; c.merge 0x733cf5 al=1 forced [0 0 0 0 0 0 0] withheld [0 0 0 0 0 0 0]"
    );
}
