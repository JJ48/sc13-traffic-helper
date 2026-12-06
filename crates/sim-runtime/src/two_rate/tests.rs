//! Host tests of §36.33 two-rate stepping.

use super::*;
use crate::car_step::{PassReason, Pieces};

fn sig(begin: u32, end: u32, live: u32) -> Result<VecCount, Refusal> {
    Ok(VecCount {
        live,
        begin,
        end,
        ..VecCount::default()
    })
}

fn walk(changed: u32) -> Result<VecCount, Refusal> {
    Ok(VecCount {
        live: 3,
        changed,
        ..VecCount::default()
    })
}

/// One piece of one direction: the decision at #7, the skip test at #12,
/// and (processed) the walk after the integrator.
fn step(
    t: &Table,
    c: &Cells,
    st: &PieceState,
    (link, dir): (u32, u32),
    s: Result<VecCount, Refusal>,
    w: Result<VecCount, Refusal>,
) -> Decision {
    let d = decide(t, c, st.now(), link, dir, s);
    let skip = integrator_skips(t, c, st.now(), link, dir);
    assert_eq!(skip, d == Decision::Skip, "one decision per piece");
    if !skip {
        after_integrator(t, st.now(), link, dir, w);
    }
    d
}

/// A fully stopped direction is skipped on pieces 2..k and processed on
/// piece 1 of the next frame; a moving one is processed on every piece.
#[test]
fn stopped_directions_are_skipped_after_piece_one() {
    static T: Table = Table::new();
    let t = &T;
    t.clear();
    let c = Cells::new();
    let st = PieceState::new();
    let still = sig(0x100, 0x13c, 3);
    for frame in 0..3 {
        for piece in 1..=4u32 {
            st.begin(t, piece);
            let d = step(t, &c, &st, (7, 1), still, walk(0));
            let m = step(t, &c, &st, (8, 0), sig(0x200, 0x214, 1), walk(1));
            if piece == 1 {
                assert_eq!(d, Decision::Process(Why::First), "frame {frame}");
                assert_eq!(m, Decision::Process(Why::First));
            } else {
                assert_eq!(d, Decision::Skip, "frame {frame} piece {piece}");
                assert_eq!(m, Decision::Process(Why::Moved));
            }
        }
        st.end();
    }
    let x = c.take();
    // 3 frames x 3 later pieces = 9 skips of each kind; 3 cars each.
    assert_eq!(x[Cell::FollowSkip as usize], 9);
    assert_eq!(x[Cell::IntSkip as usize], 9);
    assert_eq!(x[Cell::LiveSkip as usize], 27);
    assert_eq!(x[Cell::LiveLater as usize], 9 * (3 + 1));
    assert_eq!(x[Cell::FollowFirst as usize], 6);
    assert_eq!(x[Cell::IntFirst as usize], 6);
    assert_eq!(x[Cell::FollowLater as usize], 9);
    assert_eq!(x[Cell::IntLater as usize], 9);
    assert_eq!(x[Cell::ActMoved as usize], 9);
}

/// A move in piece j - 1 activates piece j only; a hand-in (end moved), a
/// removal (live count), a reallocation (begin moved) activate the next
/// piece.
#[test]
fn moves_and_vector_changes_activate_the_next_piece() {
    static T: Table = Table::new();
    let t = &T;
    t.clear();
    let c = Cells::new();
    let st = PieceState::new();
    let k = (3, 0);
    st.begin(t, 1);
    step(t, &c, &st, k, sig(0x100, 0x13c, 3), walk(1));
    st.begin(t, 2);
    // Moved in piece 1: processed; no move now.
    assert_eq!(
        step(t, &c, &st, k, sig(0x100, 0x13c, 3), walk(0)),
        Decision::Process(Why::Moved)
    );
    st.begin(t, 3);
    assert_eq!(
        step(t, &c, &st, k, sig(0x100, 0x13c, 3), walk(0)),
        Decision::Skip
    );
    // Hand-in: end + 20.
    st.begin(t, 4);
    assert_eq!(
        step(t, &c, &st, k, sig(0x100, 0x150, 4), walk(0)),
        Decision::Process(Why::Changed)
    );
    st.begin(t, 5);
    assert_eq!(
        step(t, &c, &st, k, sig(0x100, 0x150, 4), walk(0)),
        Decision::Skip
    );
    // Removal (transIdx = -1, not yet compacted): live 4 -> 3.
    st.begin(t, 6);
    assert_eq!(
        step(t, &c, &st, k, sig(0x100, 0x150, 3), walk(0)),
        Decision::Process(Why::Changed)
    );
    // Reallocation: begin moved.
    st.begin(t, 7);
    assert_eq!(
        step(t, &c, &st, k, sig(0x900, 0x93c, 3), walk(0)),
        Decision::Process(Why::Changed)
    );
    // A lane change alone (changed, not moved) in piece 7 activates 8.
    st.begin(t, 8);
    assert_eq!(
        step(t, &c, &st, k, sig(0x900, 0x93c, 3), walk(0)),
        Decision::Skip
    );
    let x = c.take();
    assert_eq!(x[Cell::ActMoved as usize], 1);
    assert_eq!(x[Cell::ActChanged as usize], 3);
    assert_eq!(x[Cell::FollowSkip as usize], 3);
}

/// Fail open: a refused read, a refused walk, no record of the previous
/// piece and an overflow key are processed.
#[test]
fn refusals_missing_records_and_overflow_are_processed() {
    static T: Table = Table::new();
    let t = &T;
    t.clear();
    let c = Cells::new();
    let st = PieceState::new();
    let s = sig(0x100, 0x114, 1);
    // Refused read on piece 2: processed, and piece 3 has no record.
    st.begin(t, 1);
    step(t, &c, &st, (1, 0), s, walk(0));
    st.begin(t, 2);
    assert_eq!(
        step(t, &c, &st, (1, 0), Err(Refusal::Read), walk(0)),
        Decision::Process(Why::Refused)
    );
    st.begin(t, 3);
    assert_eq!(
        step(t, &c, &st, (1, 0), s, walk(0)),
        Decision::Process(Why::NoRecord)
    );
    st.begin(t, 4);
    assert_eq!(step(t, &c, &st, (1, 0), s, walk(0)), Decision::Skip);
    // A refused walk after the integrator activates the next piece.
    st.begin(t, 5);
    assert_eq!(
        step(t, &c, &st, (1, 1), s, walk(0)),
        Decision::Process(Why::NoRecord)
    );
    st.begin(t, 6);
    assert_eq!(
        step(t, &c, &st, (1, 1), s, Err(Refusal::Shape)),
        Decision::Skip
    );
    // (skipped: no walk); piece 7 still skipped; then a processed piece
    // with a refused walk.
    st.end();
    st.begin(t, 1);
    step(t, &c, &st, (2, 0), s, Err(Refusal::Read));
    st.begin(t, 2);
    assert_eq!(
        step(t, &c, &st, (2, 0), s, walk(0)),
        Decision::Process(Why::Moved)
    );
    // A direction first seen on a later piece has no record.
    assert_eq!(
        step(t, &c, &st, (9, 1), s, walk(0)),
        Decision::Process(Why::NoRecord)
    );
    // Overflow: always processed, never recorded.
    for piece in 3..6 {
        st.begin(t, piece);
        assert_eq!(
            step(t, &c, &st, (TABLE_LINKS, 0), s, walk(0)),
            Decision::Process(Why::Overflow)
        );
        assert_eq!(
            step(t, &c, &st, (5, 2), s, walk(0)),
            Decision::Process(Why::Overflow),
            "dir > 1"
        );
    }
    let x = c.take();
    assert_eq!(x[Cell::ActRefused as usize], 1);
    assert_eq!(x[Cell::ActNoRecord as usize], 3);
    // 6 car-following and 6 integrator calls beyond the table.
    assert_eq!(x[Cell::Overflow as usize], 12);
}

/// One-piece and pass-through frames skip nothing and reset the table: a
/// record of an earlier piece never matches after a reset.
#[test]
fn resets_and_inactive_pieces_skip_nothing() {
    static T: Table = Table::new();
    let t = &T;
    t.clear();
    let c = Cells::new();
    let st = PieceState::new();
    let s = sig(0x100, 0x114, 1);
    st.begin(t, 1);
    step(t, &c, &st, (4, 0), s, walk(0));
    st.begin(t, 2);
    assert_eq!(step(t, &c, &st, (4, 0), s, walk(0)), Decision::Skip);
    // A pass-through frame: piece 0, everything processed.
    st.reset(t);
    assert_eq!(st.now().0, 0);
    assert_eq!(
        step(t, &c, &st, (4, 0), s, walk(0)),
        Decision::Process(Why::Inactive)
    );
    // The next two-rate frame does not see the old records as "previous".
    st.begin(t, 2);
    assert_eq!(
        step(t, &c, &st, (4, 0), s, walk(0)),
        Decision::Process(Why::NoRecord),
        "piece 2 straight after a reset"
    );
    let x = c.take();
    assert_eq!(x[Cell::Inactive as usize], 2, "both sites counted");
    // The frame rule: eligibility.
    let split = |k, extra| CarStepPlan {
        car: true,
        kind: PlanKind::Split {
            pieces: Pieces {
                k,
                step: 0.01,
                last: 0.01,
            },
            cost_fn: 1,
            extra,
        },
    };
    assert!(eligible(&split(2, 0)));
    assert!(eligible(&split(7, 0)));
    assert!(!eligible(&split(1, 0)));
    assert!(!eligible(&split(3, 2)));
    assert!(!eligible(&CarStepPlan {
        car: false,
        ..split(3, 0)
    }));
    for r in [
        PassReason::OnePiece,
        PassReason::Tripped,
        PassReason::Disarmed,
        PassReason::Budget,
        PassReason::TooLarge,
    ] {
        assert!(!eligible(&CarStepPlan::pass(true, r)));
    }
}

/// The frame of the slot-37 stub: a disarm or the kill switch (`live =
/// false`) ends the two-rate pieces for the rest of the frame.
#[test]
fn a_disarm_mid_frame_processes_the_rest() {
    static T: Table = Table::new();
    let t = &T;
    t.clear();
    let st = PieceState::new();
    let mut f = Frame::new(true);
    f.begin_piece(&st, t, true);
    assert_eq!(st.now().0, 1);
    f.begin_piece(&st, t, true);
    assert_eq!(st.now().0, 2);
    f.begin_piece(&st, t, false);
    assert_eq!(st.now().0, 0, "dead");
    f.begin_piece(&st, t, true);
    assert_eq!(st.now().0, 0, "stays dead in this frame");
    assert!(f.dead && f.piece == 4);
    let mut off = Frame::OFF;
    off.begin_piece(&st, t, true);
    assert_eq!(off.piece, 0, "not a two-rate frame");
    // Serial wrap clears the table.
    let st = PieceState::new();
    st.serial.store(SERIAL_WRAP - 2, Ordering::Relaxed);
    let c = Cells::new();
    st.begin(t, 1);
    step(t, &c, &st, (1, 0), sig(1, 1, 0), walk(0));
    st.begin(t, 2);
    assert_eq!(st.now(), (2, 1), "wrapped to 1");
    assert_eq!(
        step(t, &c, &st, (1, 0), sig(1, 1, 0), walk(0)),
        Decision::Process(Why::NoRecord)
    );
}

#[test]
fn frames_fold_and_the_line_fits() {
    let s = Stats::new();
    let mut cells = [0u32; CELLS];
    cells[Cell::FollowSkip as usize] = 4;
    cells[Cell::LiveSkip as usize] = 12;
    cells[Cell::LiveLater as usize] = 48;
    cells[Cell::WalkChecked as usize] = 2;
    let f = Frame {
        on: true,
        piece: 6,
        ..Frame::OFF
    };
    s.record_frame(true, &f, &cells);
    s.record_frame(true, &Frame::OFF, &[0; CELLS]);
    s.record_frame(false, &Frame::OFF, &[0; CELLS]);
    let x = s.snapshot();
    assert_eq!((x.frames, x.pieces, x.dead, x.resets), (1, 6, 0, 1));
    assert_eq!(x.get(Cell::FollowSkip), 4);
    assert_eq!(x.since(&x), Snapshot::default());
    assert_eq!(
        Line(&x).to_string(),
        "frames 1 (cut short 0), pieces 6, reset frames 1; follow: first 0 later processed 0 skipped 4; \
         integrate: first 0 later processed 0 skipped 0 (no decision 0); live cars on later pieces: in skipped dirs 12 of 48 (25.0%); \
         activations: moved 0 vector changed 0 refused 0 no record 0; overflow calls 0; calls outside two-rate pieces 0; \
         window invalid, checked walks 2; cull on later pieces: run 0 skipped 0 (vec not matched 0)"
    );
    let big = Snapshot {
        frames: u64::MAX,
        pieces: u64::MAX,
        dead: u64::MAX,
        resets: u64::MAX,
        above: u64::MAX,
        cells: [u64::MAX; CELLS],
    };
    let line = format!(
        "car_step two-rate hour (game min {} -> {}): {}",
        u32::MAX,
        u32::MAX,
        Line(&big)
    );
    assert!(
        line.len() < crate::substep_probe::LINE_BUDGET,
        "{} bytes",
        line.len()
    );
    s.reset();
    assert_eq!(s.snapshot(), Snapshot::default());
}

// ---------------------------------------------------------------------------
// Classes (§36.33.7).

#[test]
fn the_mode_parser() {
    assert_eq!(parse_mode("0"), Some(0));
    assert_eq!(parse_mode(" 0 "), Some(0));
    assert_eq!(parse_mode("1"), Some(MODE_SKIP));
    assert_eq!(parse_mode("skip"), Some(MODE_SKIP));
    assert_eq!(parse_mode("SKIP"), Some(MODE_SKIP));
    assert_eq!(parse_mode("queue"), Some(CLASS_QUEUE));
    assert_eq!(parse_mode(" Flow , queue "), Some(CLASS_FLOW | CLASS_QUEUE));
    assert_eq!(parse_mode("still,flow,queue"), Some(CLASSES_ALL));
    assert_eq!(parse_mode("queue,queue"), Some(CLASS_QUEUE));
    for bad in [
        "",
        " ",
        "2",
        "on",
        "queue,",
        ",queue",
        "queue,,flow",
        "skip,queue",
        "1,queue",
        "jam",
    ] {
        assert_eq!(parse_mode(bad), None, "{bad:?}");
    }
    assert!(is_classes(CLASS_QUEUE) && is_classes(CLASSES_ALL));
    assert!(!is_classes(0) && !is_classes(MODE_SKIP));
    assert_eq!(ModeName(MODE_SKIP).to_string(), "skip");
    assert_eq!(ModeName(CLASS_QUEUE).to_string(), "fine queue");
    assert_eq!(
        ModeName(CLASS_QUEUE | CLASS_FLOW).to_string(),
        "fine queue,flow"
    );
    assert_eq!(ModeName(CLASSES_ALL).to_string(), "fine queue,flow,still");
}

#[test]
fn the_class_rule_at_its_boundaries() {
    assert_eq!(classify(0), CLASS_STILL, "nothing moved (or no live entry)");
    assert_eq!(classify(ACC_NOT_ALL), CLASS_STILL, "live cars, none moved");
    assert_eq!(classify(ACC_MOVED), CLASS_FLOW, "every live entry moved");
    assert_eq!(classify(ACC_MOVED | ACC_NOT_ALL), CLASS_QUEUE);
    assert_eq!(classify(ACC_REFUSED), CLASS_QUEUE, "fail open");
    assert_eq!(classify(ACC_REFUSED | ACC_MOVED), CLASS_QUEUE);
}

fn walked(live: u32, moved: u32) -> Result<VecCount, Refusal> {
    Ok(VecCount {
        live,
        moved,
        changed: moved,
        begin: 0x1000,
        end: 0x1000 + 20 * live,
    })
}

/// Runs one class-mode frame of `k` pieces over the directions `dirs`
/// (`(link, walk after each processed integrator call)`) with `fine`; per
/// direction, how many car-following calls ran (fine or coarse) and how
/// many of them were coarse.
fn frame(
    t: &Table,
    c: &Cells,
    st: &PieceState,
    fine: u32,
    k: u32,
    dirs: &[(u32, Result<VecCount, Refusal>)],
) -> Vec<(u32, u32)> {
    let mut out = vec![(0u32, 0u32); dirs.len()];
    let mut f = Frame {
        on: true,
        mode: fine,
        dt_bits: 0.0667f32.to_bits(),
        k,
        ..Frame::OFF
    };
    for _ in 0..k {
        f.begin_piece(st, t, true);
        let (piece, _) = st.now();
        let (frame, _, last) = st.frame();
        let now = ClassNow {
            piece,
            frame,
            last,
            fine: st.mode() & CLASSES_ALL,
        };
        for (i, (link, w)) in dirs.iter().enumerate() {
            // The pre-pass writer first (it may be the first touch).
            let pre = prepass_classes(t, c, now, *link, 0);
            let sig = follow_needs_walk(t, c, now, *link, 0).then_some(*w);
            let a = follow_classes(t, c, now, *link, 0, sig);
            let b = integrate_classes(t, c, now, *link, 0);
            assert_eq!(a, b, "one decision per piece");
            assert_eq!(
                pre == Act::Coarse,
                a != Act::Fine || (piece > 1 && b == Act::Skip)
            );
            if a != Act::Skip {
                out[i].0 += 1;
                if a == Act::Coarse {
                    out[i].1 += 1;
                }
                after_integrator_classes(t, c, now, *link, 0, a == Act::Coarse, *w);
            }
        }
    }
    st.end();
    out
}

/// With the list `queue`: the first frame has no record (every direction
/// queue, fine on every piece); from the second frame the flow and still
/// directions take one coarse call, the queue direction stays fine.
#[test]
fn each_class_gets_its_step_from_the_previous_frame() {
    static T: Table = Table::new();
    let t = &T;
    t.clear();
    let c = Cells::new();
    let st = PieceState::new();
    let dirs = [
        (1, walked(4, 2)),               // queue: some moved, some not
        (2, walked(3, 3)),               // flow: all moved
        (3, walked(5, 0)),               // still: none moved
        (TABLE_LINKS + 1, walked(2, 1)), // overflow: always queue
    ];
    let first = frame(t, &c, &st, CLASS_QUEUE, 3, &dirs);
    assert_eq!(first, [(3, 0), (3, 0), (3, 0), (3, 0)], "no record: fine");
    let x = c.take();
    assert_eq!(
        x[Cell::DirsQueue as usize],
        3,
        "three in the table, overflow not counted"
    );
    assert_eq!(x[Cell::NoRecord as usize], 3);
    let second = frame(t, &c, &st, CLASS_QUEUE, 3, &dirs);
    assert_eq!(
        second,
        [(3, 0), (1, 1), (1, 1), (3, 0)],
        "queue fine x3; flow and still one coarse call"
    );
    let x = c.take();
    assert_eq!(x[Cell::DirsQueue as usize], 1);
    assert_eq!(x[Cell::DirsFlow as usize], 1);
    assert_eq!(x[Cell::DirsStill as usize], 1);
    assert_eq!(x[Cell::QueueToFlow as usize], 1);
    assert_eq!(x[Cell::QueueToStill as usize], 1);
    assert_eq!(x[Cell::LiveFlow as usize], 3);
    assert_eq!(x[Cell::LiveStill as usize], 5);
    assert_eq!(x[Cell::LiveQueue as usize], 4 + 2);
    // Follow: queue 3 + overflow 3 fine; flow, still 1 coarse + 2 skipped.
    assert_eq!(x[Cell::FollowFine as usize], 6);
    assert_eq!(x[Cell::FollowCoarse as usize], 2);
    assert_eq!(x[Cell::FollowSkip as usize], 4);
    assert_eq!(x[Cell::IntFine as usize], 6);
    assert_eq!(x[Cell::IntCoarse as usize], 2);
    assert_eq!(x[Cell::IntSkip as usize], 4);
    // Pre-pass: flow and still swapped on all 3 pieces.
    assert_eq!(x[Cell::Swaps as usize], 6);
    // With `queue,flow` only still is coarse; with every class nothing.
    let third = frame(t, &c, &st, CLASS_QUEUE | CLASS_FLOW, 3, &dirs);
    assert_eq!(third, [(3, 0), (3, 0), (1, 1), (3, 0)]);
    let all = frame(t, &c, &st, CLASSES_ALL, 4, &dirs);
    assert_eq!(all, [(4, 0), (4, 0), (4, 0), (4, 0)]);
    // A coarse flow direction stays flow (all of its one call moved).
    let _ = c.take();
    let again = frame(t, &c, &st, CLASS_QUEUE, 3, &dirs);
    assert_eq!(again, [(3, 0), (1, 1), (1, 1), (3, 0)]);
}

/// A refused walk and a reset make the next frame queue (fine); a class
/// change counts once.
#[test]
fn refusals_and_resets_fail_open_to_the_fine_step() {
    static T: Table = Table::new();
    let t = &T;
    t.clear();
    let c = Cells::new();
    let st = PieceState::new();
    frame(t, &c, &st, CLASS_QUEUE, 2, &[(7, walked(3, 0))]);
    assert_eq!(
        frame(t, &c, &st, CLASS_QUEUE, 2, &[(7, walked(3, 0))]),
        [(1, 1)]
    );
    // The coarse call's walk is refused: next frame queue.
    frame(t, &c, &st, CLASS_QUEUE, 2, &[(7, Err(Refusal::Read))]);
    let _ = c.take();
    assert_eq!(
        frame(t, &c, &st, CLASS_QUEUE, 2, &[(7, walked(3, 0))]),
        [(2, 0)]
    );
    let x = c.take();
    assert_eq!(x[Cell::Refused as usize], 1);
    assert_eq!(x[Cell::StillToQueue as usize], 1);
    // Back to still, then a pass-through frame resets: no record.
    assert_eq!(
        frame(t, &c, &st, CLASS_QUEUE, 2, &[(7, walked(3, 0))]),
        [(1, 1)]
    );
    st.reset(t);
    let _ = c.take();
    assert_eq!(
        frame(t, &c, &st, CLASS_QUEUE, 2, &[(7, walked(3, 0))]),
        [(2, 0)]
    );
    assert_eq!(c.take()[Cell::NoRecord as usize], 1);
}

/// The hand-off counts: cars that left in the coarse step (dead entries
/// after the call) and cars gained by a coarse direction after it.
#[test]
fn hand_offs_of_coarse_directions() {
    static T: Table = Table::new();
    let t = &T;
    t.clear();
    let c = Cells::new();
    let st = PieceState::new();
    frame(t, &c, &st, CLASS_QUEUE, 3, &[(4, walked(3, 0))]);
    let _ = c.take();
    // Frame 2 (still -> coarse): the piece-1 follow walk sees 3 live; after
    // the coarse integrator 5 entries, 2 live (3 dead: left); the last
    // piece's follow walk sees 4 live: gained = 4 + 3 - 3 = 4.
    let mut f = Frame {
        on: true,
        mode: CLASS_QUEUE,
        dt_bits: 0.05f32.to_bits(),
        k: 3,
        ..Frame::OFF
    };
    let now = |st: &PieceState| {
        let (piece, _) = st.now();
        let (frame, _, last) = st.frame();
        ClassNow {
            piece,
            frame,
            last,
            fine: CLASS_QUEUE,
        }
    };
    f.begin_piece(&st, t, true);
    assert_eq!(st.frame().1, 0.05f32.to_bits(), "the frame's dt");
    let n = now(&st);
    assert_eq!(
        follow_classes(t, &c, n, 4, 0, Some(walked(3, 0))),
        Act::Coarse
    );
    assert_eq!(integrate_classes(t, &c, n, 4, 0), Act::Coarse);
    let after = Ok(VecCount {
        live: 2,
        moved: 2,
        changed: 2,
        begin: 0x1000,
        end: 0x1000 + 5 * 20,
    });
    after_integrator_classes(t, &c, n, 4, 0, true, after);
    f.begin_piece(&st, t, true);
    let n = now(&st);
    assert!(!follow_needs_walk(t, &c, n, 4, 0), "piece 2 of 3: no walk");
    assert_eq!(follow_classes(t, &c, n, 4, 0, None), Act::Skip);
    f.begin_piece(&st, t, true);
    let n = now(&st);
    assert!(follow_needs_walk(t, &c, n, 4, 0), "the last piece walks");
    assert_eq!(
        follow_classes(t, &c, n, 4, 0, Some(walked(4, 0))),
        Act::Skip
    );
    st.end();
    let x = c.take();
    // left = 5 entries - 2 live = 3; gained = 4 + 3 - 3 = 4.
    assert_eq!(x[Cell::LeftCoarse as usize], 3);
    assert_eq!(x[Cell::GainedCoarse as usize], 4);
}

/// Class mode needs `dt <= 0.1`; the frame carries `dt` and `k`.
#[test]
fn class_frames_need_one_engine_step() {
    let split = |k| CarStepPlan {
        car: true,
        kind: PlanKind::Split {
            pieces: Pieces {
                k,
                step: 0.01,
                last: 0.01,
            },
            cost_fn: 1,
            extra: 0,
        },
    };
    let f = Frame::of(CLASS_QUEUE, &split(6), 0.0667);
    assert!(f.on && !f.above);
    assert_eq!(
        (f.mode, f.k, f.dt_bits),
        (CLASS_QUEUE, 6, 0.0667f32.to_bits())
    );
    let f = Frame::of(CLASS_QUEUE, &split(12), 0.13);
    assert!(!f.on && f.above, "dt > 0.1: fine everywhere");
    let f = Frame::of(MODE_SKIP, &split(12), 0.13);
    assert!(f.on && !f.above, "the skip rule has no dt limit");
    assert_eq!(Frame::of(0, &split(6), 0.05), Frame::OFF);
    let f = Frame::of(
        CLASS_QUEUE,
        &CarStepPlan::pass(true, PassReason::OnePiece),
        0.01,
    );
    assert!(!f.on && !f.above);
}

#[test]
fn the_class_line_fits() {
    let mut s = Snapshot {
        frames: 3,
        ..Snapshot::default()
    };
    s.cells[Cell::DirsStill as usize] = 7;
    s.cells[Cell::WalkChecked as usize] = 5;
    let l = ClassLine(&s, CLASS_QUEUE).to_string();
    assert!(l.starts_with("fine queue; frames 3 (cut short 0), pieces 0, reset frames 0 (dt above 0.1: 0); dirs still 7 flow 0 queue 0"));
    // §36.35: the new counter; §36.35.8 the cull; then (§36.36) the
    // parts, appended at the end (the old form: every part fine).
    assert!(
        l.contains("; calls outside two-rate pieces 0; window invalid, checked walks 5; cull on later pieces: run 0 skipped 0 (vec not matched 0); parts fine boxes,prepass,lots; "),
        "{l}"
    );
    assert!(
        l.ends_with("; parts fine boxes,prepass,lots; boxes: follow fine 0 coarse 0 skipped 0, integrate fine 0 coarse 0 skipped 0, box cars 0 (refused 0), writer swapped 0; pre-pass later: run 0 skipped 0; writer left alone: links 0 boxes 0; lots fine 0 coarse 0 skipped 0; other this 0"),
        "{l}"
    );
    let big = Snapshot {
        frames: u64::MAX,
        pieces: u64::MAX,
        dead: u64::MAX,
        resets: u64::MAX,
        above: u64::MAX,
        cells: [u64::MAX; CELLS],
    };
    let line = format!(
        "car_step two-rate classes hour (game min {} -> {}): {}",
        u32::MAX,
        u32::MAX,
        ClassLine(&big, CLASSES_ALL)
    );
    assert!(
        line.len() < crate::substep_probe::LINE_BUDGET,
        "{} bytes",
        line.len()
    );
}

// ---------------------------------------------------------------------------
// §36.35.8 the gridlock cull on later pieces.

/// Skip rule: the cull of a direction runs on piece 1 and on every later
/// piece in which its integrator runs; it is skipped exactly when the
/// integrator is (hand walk: a still and a moving direction over two
/// frames of three pieces). Unmatched `vec`, a link beyond the table and
/// calls outside a two-rate piece run.
#[test]
fn the_cull_follows_the_integrator_in_the_skip_rule() {
    static T: Table = Table::new();
    let t = &T;
    t.clear();
    let c = Cells::new();
    let st = PieceState::new();
    // Outside a two-rate piece: run, nothing counted.
    assert!(!cull_skips(t, &c, st.now(), None, Some((7, 1))));
    let still = sig(0x100, 0x13c, 3);
    let mut runs = [0u32; 2];
    for _frame in 0..2 {
        for piece in 1..=3u32 {
            st.begin(t, piece);
            let d = step(t, &c, &st, (7, 1), still, walk(0));
            let m = step(t, &c, &st, (8, 0), sig(0x200, 0x214, 1), walk(1));
            let sd = cull_skips(t, &c, st.now(), None, Some((7, 1)));
            let sm = cull_skips(t, &c, st.now(), None, Some((8, 0)));
            assert_eq!(
                sd,
                d == Decision::Skip,
                "piece {piece}: the integrator's decision"
            );
            assert_eq!(sm, m == Decision::Skip);
            runs[0] += u32::from(!sd);
            runs[1] += u32::from(!sm);
        }
        st.end();
    }
    // The still direction: piece 1 of each frame (2 calls); the moving
    // one: every piece (6 calls).
    assert_eq!(runs, [2, 6]);
    let x = c.take();
    // Later pieces: 2 frames x 2 pieces = 4 per direction: the moving
    // direction's 4 run, the still direction's 4 skipped.
    assert_eq!(x[Cell::CullRun as usize], 4);
    assert_eq!(x[Cell::CullSkip as usize], 4);
    assert_eq!(x[Cell::CullUnmatched as usize], 0);
    // Fail open on a later piece: no match, a link beyond the table, a
    // direction with no record.
    st.begin(t, 2);
    assert!(!cull_skips(t, &c, st.now(), None, None));
    assert!(!cull_skips(t, &c, st.now(), None, Some((TABLE_LINKS, 0))));
    assert!(!cull_skips(t, &c, st.now(), None, Some((9, 0))));
    st.end();
    let x = c.take();
    assert_eq!(x[Cell::CullRun as usize], 3);
    assert_eq!(x[Cell::CullSkip as usize], 0);
    assert_eq!(x[Cell::CullUnmatched as usize], 1);
}

/// Class rule (list `queue`): a fine direction is culled on every piece, a
/// coarse one (flow, still) on piece 1 only; on later pieces the cull is
/// skipped exactly when the integrator is. A direction with no class this
/// frame runs; a link beyond the table is `queue` (fine with `queue`,
/// coarse with `flow`).
#[test]
fn the_cull_follows_the_class_step() {
    static T: Table = Table::new();
    let t = &T;
    t.clear();
    let c = Cells::new();
    let st = PieceState::new();
    st.reset(t);
    // (link, the walk after each processed integrator call).
    let dirs = [
        (1u32, walked(2, 1)), // queue
        (2, walked(2, 2)),    // flow
        (3, walked(2, 0)),    // still
    ];
    let mut runs = [[0u32; 3]; 2];
    for (fr, runs) in runs.iter_mut().enumerate() {
        let mut f = Frame {
            on: true,
            mode: CLASS_QUEUE,
            dt_bits: 0.0667f32.to_bits(),
            k: 3,
            ..Frame::OFF
        };
        for _ in 0..3 {
            f.begin_piece(&st, t, true);
            let (piece, _) = st.now();
            let (frame, _, last) = st.frame();
            let now = ClassNow {
                piece,
                frame,
                last,
                fine: st.mode() & CLASSES_ALL,
            };
            for (i, (link, w)) in dirs.iter().enumerate() {
                let sig = follow_needs_walk(t, &c, now, *link, 0).then_some(*w);
                let a = follow_classes(t, &c, now, *link, 0, sig);
                let b = integrate_classes(t, &c, now, *link, 0);
                assert_eq!(a, b);
                if b != Act::Skip {
                    after_integrator_classes(t, &c, now, *link, 0, b == Act::Coarse, *w);
                }
                let s = cull_skips(t, &c, st.now(), Some(now), Some((*link, 0)));
                assert_eq!(
                    s,
                    piece > 1 && b != Act::Fine,
                    "frame {fr} piece {piece} link {link}"
                );
                runs[i] += u32::from(!s);
            }
            if piece == 2 {
                // No class this frame (never called): run.
                assert!(!cull_skips(t, &c, st.now(), Some(now), Some((9, 0))));
                // Beyond the table: queue: fine with `queue`, coarse with
                // `flow`.
                assert!(!cull_skips(
                    t,
                    &c,
                    st.now(),
                    Some(now),
                    Some((TABLE_LINKS, 0))
                ));
                let flow = ClassNow {
                    fine: CLASS_FLOW,
                    ..now
                };
                assert!(cull_skips(
                    t,
                    &c,
                    st.now(),
                    Some(flow),
                    Some((TABLE_LINKS, 0))
                ));
            }
        }
        st.end();
    }
    // Frame 1 (no record): every direction fine, 3 culls each. Frame 2:
    // queue fine (3), flow and still coarse (piece 1 only: 1 each).
    assert_eq!(runs, [[3, 3, 3], [3, 1, 1]]);
    let x = c.take();
    // Later pieces: frame 1 3 dirs x 2 = 6 run; frame 2 queue 2 run, flow
    // and still 2 x 2 = 4 skipped; plus per frame on piece 2: no class
    // (run), beyond the table with `queue` (run) and with `flow` (skip):
    // run 6 + 2 + 2 x 2 = 12, skipped 4 + 2 = 6.
    assert_eq!(x[Cell::CullRun as usize], 12);
    assert_eq!(x[Cell::CullSkip as usize], 6);
}

// ---------------------------------------------------------------------------
// §36.36 the parts: boxes, the pre-pass and the lots.

#[test]
fn the_none_token_and_the_parts_parser() {
    for v in ["none", "NONE", " None ", "none,none"] {
        assert_eq!(parse_mode(v), Some(MODE_NONE | PARTS_FORM), "{v:?}");
    }
    for bad in [
        "none,queue",
        "queue,none",
        "none,",
        ",none",
        "none,skip",
        "boxes",
    ] {
        assert_eq!(parse_mode(bad), None, "{bad:?}");
    }
    // The old form keeps its exact mask (no new bit).
    assert_eq!(parse_mode("queue"), Some(CLASS_QUEUE));
    assert!(is_classes(MODE_NONE | PARTS_FORM));
    assert!(is_classes(MODE_NONE | PARTS_FORM | COARSE_PARTS));
    assert!(!is_classes(PARTS_FORM | COARSE_PARTS));
    assert_eq!(ModeName(MODE_NONE | PARTS_FORM).to_string(), "fine none");
    assert_eq!(
        ModeName(CLASS_QUEUE | PARTS_FORM | COARSE_PARTS).to_string(),
        "fine queue"
    );
    for (v, want) in [
        ("", COARSE_PARTS),
        ("  ", COARSE_PARTS),
        ("none", COARSE_PARTS),
        (" NONE ", COARSE_PARTS),
        ("boxes", COARSE_PREPASS | COARSE_LOTS),
        ("prepass", COARSE_BOXES | COARSE_LOTS),
        ("lots", COARSE_BOXES | COARSE_PREPASS),
        (" Lots , PREPASS ", COARSE_BOXES),
        ("boxes,prepass,lots", 0),
        ("boxes,boxes", COARSE_PREPASS | COARSE_LOTS),
    ] {
        assert_eq!(parse_parts(v), Some(want), "{v:?}");
    }
    for bad in [
        "boxes,",
        ",lots",
        "boxes,,lots",
        "none,boxes",
        "queue",
        "box",
        "jam",
    ] {
        assert_eq!(parse_parts(bad), None, "{bad:?}");
    }
    assert_eq!(PartsName(0).to_string(), "boxes,prepass,lots");
    assert_eq!(PartsName(CLASS_QUEUE).to_string(), "boxes,prepass,lots");
    assert_eq!(PartsName(COARSE_PARTS).to_string(), "none");
    assert_eq!(PartsName(COARSE_PREPASS | COARSE_LOTS).to_string(), "boxes");
    assert_eq!(PartsName(COARSE_BOXES).to_string(), "prepass,lots");
}

/// The modes of the brief's table (and the old form).
const OLD_QUEUE: u32 = CLASS_QUEUE;
const NONE_BOXES: u32 = MODE_NONE | PARTS_FORM | COARSE_PREPASS | COARSE_LOTS;
const QUEUE_ONLY: u32 = CLASS_QUEUE | PARTS_FORM | COARSE_PARTS;
const QUEUE_BOXES: u32 = CLASS_QUEUE | PARTS_FORM | COARSE_PREPASS | COARSE_LOTS;
const ALL_COARSE: u32 = MODE_NONE | PARTS_FORM | COARSE_PARTS;
const NONE_DEFAULT: u32 = MODE_NONE | PARTS_FORM;

/// The plan of every combination of the brief, piece by piece.
#[test]
fn the_part_plan_per_piece() {
    const ON: u32 = PLAN_ON;
    const L: u32 = PLAN_LATER;
    for m in [OLD_QUEUE, CLASSES_ALL, MODE_SKIP, 0] {
        for piece in 0..5 {
            assert_eq!(plan_for(m, piece), 0, "{m:#x} piece {piece}: the old form");
        }
    }
    for m in [
        NONE_BOXES,
        QUEUE_ONLY,
        QUEUE_BOXES,
        ALL_COARSE,
        NONE_DEFAULT,
    ] {
        assert_eq!(plan_for(m, 0), 0, "outside a two-rate piece");
    }
    let rows: [(u32, u32, u32); 7] = [
        // Every part fine: counted only.
        (NONE_DEFAULT, ON, ON | L),
        // `none`, PARTS=boxes: lots coarse, the pre-pass coarse (the body
        // runs: the boxes are fine; coarse cars' writer left alone).
        (
            NONE_BOXES,
            ON | PLAN_LOT_COARSE,
            ON | L | PLAN_LOT_SKIP | PLAN_WRITER_LEAVE,
        ),
        // `queue`, PARTS empty: queue links fine, so the pre-pass body
        // runs; everything else coarse.
        (
            QUEUE_ONLY,
            ON | PLAN_BOX_COARSE | PLAN_LOT_COARSE | PLAN_BOX_WRITER_SWAP,
            ON | L | PLAN_BOX_SKIP | PLAN_LOT_SKIP | PLAN_WRITER_LEAVE,
        ),
        // `queue`, PARTS=boxes.
        (
            QUEUE_BOXES,
            ON | PLAN_LOT_COARSE,
            ON | L | PLAN_LOT_SKIP | PLAN_WRITER_LEAVE,
        ),
        // `none`, PARTS empty: nothing fine, the whole pre-pass once.
        (
            ALL_COARSE,
            ON | PLAN_BOX_COARSE | PLAN_LOT_COARSE | PLAN_BOX_WRITER_SWAP,
            ON | L | PLAN_BOX_SKIP | PLAN_LOT_SKIP | PLAN_WRITER_LEAVE | PLAN_PREPASS_SKIP,
        ),
        // `none`, PARTS=prepass: the box writer swaps on every piece.
        (
            MODE_NONE | PARTS_FORM | COARSE_BOXES | COARSE_LOTS,
            ON | PLAN_BOX_COARSE | PLAN_LOT_COARSE | PLAN_BOX_WRITER_SWAP,
            ON | L | PLAN_BOX_SKIP | PLAN_LOT_SKIP | PLAN_BOX_WRITER_SWAP,
        ),
        // `none`, PARTS=lots: the lots are fine, so the body runs.
        (
            MODE_NONE | PARTS_FORM | COARSE_BOXES | COARSE_PREPASS,
            ON | PLAN_BOX_COARSE | PLAN_BOX_WRITER_SWAP,
            ON | L | PLAN_BOX_SKIP | PLAN_WRITER_LEAVE,
        ),
    ];
    for (m, first, later) in rows {
        assert_eq!(plan_for(m, 1), first, "{m:#x} piece 1");
        for piece in 2..8 {
            assert_eq!(plan_for(m, piece), later, "{m:#x} piece {piece}");
        }
    }
    // The piece state carries the plan from begin to end / reset.
    static T: Table = Table::new();
    let t = &T;
    let st = PieceState::new();
    let mut f = Frame {
        on: true,
        mode: ALL_COARSE,
        dt_bits: 0.06f32.to_bits(),
        k: 3,
        ..Frame::OFF
    };
    f.begin_piece(&st, t, true);
    assert_eq!(st.plan(), plan_for(ALL_COARSE, 1));
    f.begin_piece(&st, t, true);
    assert_eq!(st.plan(), plan_for(ALL_COARSE, 2));
    // A disarm: the rest of the frame is fine.
    f.begin_piece(&st, t, false);
    assert_eq!(st.plan(), 0);
    let mut f = Frame {
        on: true,
        mode: ALL_COARSE,
        k: 3,
        ..Frame::OFF
    };
    f.begin_piece(&st, t, true);
    assert_ne!(st.plan(), 0);
    st.end();
    assert_eq!(st.plan(), 0);
    let mut f = Frame {
        on: true,
        mode: ALL_COARSE,
        k: 3,
        ..Frame::OFF
    };
    f.begin_piece(&st, t, true);
    assert_ne!(st.plan(), 0);
    st.reset(t);
    assert_eq!(st.plan(), 0);
}

/// Calls of one site in a modelled frame: how many ran, and how many of
/// those saw `[veh + 0x29c]` = `dt` (the coarse swap) instead of `h_p`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Seen {
    runs: u32,
    dt: u32,
}

/// The sites of a modelled parts frame.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct PartsSeen {
    prepass: Seen,
    box_writer: Seen,
    link_writer: Seen,
    link_follow: Seen,
    link_integrate: Seen,
    box_follow: Seen,
    box_integrate: Seen,
    lot: Seen,
}

/// The `h` a call sees and whether it runs, for `act` (the stubs' swap
/// rule: a coarse call runs with `dt`, a fine one with the piece's `h_p`,
/// a skipped one does not run). After any call `h` is `h_p` again.
fn apply(s: &mut Seen, h: &mut f32, h_p: f32, dt: f32, act: Act) {
    match act {
        Act::Skip => {}
        Act::Fine => s.runs += 1,
        Act::Coarse => {
            let saved = *h;
            *h = dt;
            s.runs += 1;
            if *h == dt {
                s.dt += 1;
            }
            *h = saved;
        }
    }
    assert_eq!(h.to_bits(), h_p.to_bits(), "the piece's h is back");
}

/// One modelled frame of `k` pieces of `mode` over one link direction
/// (link 5, its walk after each processed integrator call `w`), one box
/// direction (2 live cars), one lot call and the pre-pass, in the body's
/// order: the pre-pass #6 (inside it the box writer, then the link
/// writer), car-following #7 and #8, the lot call, the integrators #12 and
/// #13. Each call's act is the stub's decision; the part sites exist only
/// in the new form, the box writer only with the boxes coarse.
fn parts_frame(
    t: &Table,
    c: &Cells,
    st: &PieceState,
    mode: u32,
    k: u32,
    w: Result<VecCount, Refusal>,
) -> PartsSeen {
    let (h_p, dt) = (0.02f32, 0.06f32);
    let mut out = PartsSeen::default();
    let new_form = mode & PARTS_FORM != 0;
    let mut f = Frame {
        on: true,
        mode,
        dt_bits: dt.to_bits(),
        k,
        ..Frame::OFF
    };
    for _ in 0..k {
        f.begin_piece(st, t, true);
        let mut h = h_p;
        let plan = st.plan();
        let (piece, _) = st.now();
        let (frame, _, last) = st.frame();
        let now = ClassNow {
            piece,
            frame,
            last,
            fine: st.mode() & CLASSES_ALL,
        };
        let part = |site| {
            if new_form {
                part_call(c, plan, true, site)
            } else {
                Act::Fine
            }
        };
        let pre = part(PartSite::Prepass);
        apply(&mut out.prepass, &mut h, h_p, dt, pre);
        if pre != Act::Skip {
            let bw = if new_form && mode & COARSE_BOXES != 0 {
                part_call(c, plan, true, PartSite::BoxWriter)
            } else {
                Act::Fine
            };
            apply(&mut out.box_writer, &mut h, h_p, dt, bw);
            let lw = if new_form && mode & COARSE_PREPASS != 0 {
                prepass_classes_parts(t, c, now, plan, 5, 0)
            } else {
                prepass_classes(t, c, now, 5, 0)
            };
            apply(&mut out.link_writer, &mut h, h_p, dt, lw);
        }
        let sig = follow_needs_walk(t, c, now, 5, 0).then_some(w);
        let a = follow_classes(t, c, now, 5, 0, sig);
        apply(&mut out.link_follow, &mut h, h_p, dt, a);
        if new_form && plan & PLAN_ON != 0 && plan & PLAN_LATER == 0 {
            // The box follow stub counts the box cars on piece 1.
            box_cars(c, walked(2, 0), false);
        }
        let bf = part(PartSite::BoxFollow);
        apply(&mut out.box_follow, &mut h, h_p, dt, bf);
        let lot = part(PartSite::LotDrive);
        apply(&mut out.lot, &mut h, h_p, dt, lot);
        let b = integrate_classes(t, c, now, 5, 0);
        assert_eq!(a, b);
        apply(&mut out.link_integrate, &mut h, h_p, dt, b);
        if b != Act::Skip {
            after_integrator_classes(t, c, now, 5, 0, b == Act::Coarse, w);
        }
        let bi = part(PartSite::BoxIntegrate);
        apply(&mut out.box_integrate, &mut h, h_p, dt, bi);
        assert_eq!(bf, bi, "one act per box direction and piece");
    }
    st.end();
    out
}

fn seen(runs: u32, dt: u32) -> Seen {
    Seen { runs, dt }
}

/// The per-piece plan in each combination of the brief, two frames of 3
/// pieces each over a still link direction (frame 1 has no record: the
/// link is `queue`; frame 2: `still`). Hand walk of frame 2 per mode.
#[test]
fn each_combination_steps_its_parts() {
    static T: Table = Table::new();
    let t = &T;
    let still = walked(5, 0);
    let run = |mode| {
        t.clear();
        let c = Cells::new();
        let st = PieceState::new();
        let _ = parts_frame(t, &c, &st, mode, 3, still);
        let _ = c.take();
        let s = parts_frame(t, &c, &st, mode, 3, still);
        (s, c.take())
    };
    // The old form `queue`: the still link coarse (1 call with dt); its
    // writer swapped on all 3 pieces; boxes, lots, the pre-pass and the box
    // writer fine on all 3; no part counted.
    let (s, x) = run(OLD_QUEUE);
    assert_eq!(s.link_follow, seen(1, 1));
    assert_eq!(s.link_integrate, seen(1, 1));
    assert_eq!(s.link_writer, seen(3, 3));
    assert_eq!(s.prepass, seen(3, 0));
    assert_eq!(s.box_writer, seen(3, 0));
    assert_eq!(s.box_follow, seen(3, 0));
    assert_eq!(s.box_integrate, seen(3, 0));
    assert_eq!(s.lot, seen(3, 0));
    assert!(
        x[Cell::CullUnmatched as usize + 1..]
            .iter()
            .all(|v| *v == 0)
    );
    // `none`, PARTS empty: ONE step per frame for everything: every call
    // once, with dt; the pre-pass runs on piece 1 only (2 skipped), so the
    // writers run once too.
    let (s, x) = run(ALL_COARSE);
    for (n, v) in [
        ("link follow", s.link_follow),
        ("link integrate", s.link_integrate),
        ("link writer", s.link_writer),
        ("box writer", s.box_writer),
        ("box follow", s.box_follow),
        ("box integrate", s.box_integrate),
        ("lot", s.lot),
    ] {
        assert_eq!(v, seen(1, 1), "{n}");
    }
    assert_eq!(s.prepass, seen(1, 0), "the pre-pass call itself has no h");
    let g = |cell: Cell| x[cell as usize];
    assert_eq!(
        (
            g(Cell::BoxFollowCoarse),
            g(Cell::BoxFollowSkip),
            g(Cell::BoxFollowFine)
        ),
        (1, 2, 0)
    );
    assert_eq!(
        (
            g(Cell::BoxIntCoarse),
            g(Cell::BoxIntSkip),
            g(Cell::BoxIntFine)
        ),
        (1, 2, 0)
    );
    assert_eq!(
        (g(Cell::LotCoarse), g(Cell::LotSkip), g(Cell::LotFine)),
        (1, 2, 0)
    );
    assert_eq!((g(Cell::PrepassRun), g(Cell::PrepassSkip)), (0, 2));
    assert_eq!((g(Cell::BoxSwaps), g(Cell::Swaps)), (1, 1));
    assert_eq!((g(Cell::WriterLeftLinks), g(Cell::WriterLeftBoxes)), (0, 0));
    assert_eq!(g(Cell::BoxCars), 2);
    assert_eq!(g(Cell::OtherThis), 0);
    // `queue`, PARTS empty: queue is at the fine step, so the pre-pass
    // body runs on every piece; the still link's and the box's writer
    // calls are swapped on piece 1 and left alone on pieces 2 and 3.
    let (s, x) = run(QUEUE_ONLY);
    assert_eq!(s.prepass, seen(3, 0));
    assert_eq!(s.link_writer, seen(1, 1));
    assert_eq!(s.box_writer, seen(1, 1));
    assert_eq!(s.box_follow, seen(1, 1));
    assert_eq!(s.box_integrate, seen(1, 1));
    assert_eq!(s.lot, seen(1, 1));
    assert_eq!(s.link_follow, seen(1, 1));
    let g = |cell: Cell| x[cell as usize];
    assert_eq!((g(Cell::PrepassRun), g(Cell::PrepassSkip)), (2, 0));
    assert_eq!((g(Cell::WriterLeftLinks), g(Cell::WriterLeftBoxes)), (2, 2));
    assert_eq!((g(Cell::Swaps), g(Cell::BoxSwaps)), (1, 1));
    // `queue`, PARTS=boxes: the boxes fine on all 3 pieces with h_p (no
    // box writer site); lots once with dt; the link writer once.
    let (s, x) = run(QUEUE_BOXES);
    assert_eq!(s.box_follow, seen(3, 0));
    assert_eq!(s.box_integrate, seen(3, 0));
    assert_eq!(s.box_writer, seen(3, 0));
    assert_eq!(s.lot, seen(1, 1));
    assert_eq!(s.prepass, seen(3, 0));
    assert_eq!(s.link_writer, seen(1, 1));
    let g = |cell: Cell| x[cell as usize];
    assert_eq!((g(Cell::BoxFollowFine), g(Cell::BoxIntFine)), (3, 3));
    assert_eq!((g(Cell::LotCoarse), g(Cell::LotSkip)), (1, 2));
    assert_eq!((g(Cell::WriterLeftLinks), g(Cell::BoxSwaps)), (2, 0));
    // `none`, PARTS=boxes: the same parts as `queue`, PARTS=boxes (the
    // still link is coarse in both).
    let (s2, _) = run(NONE_BOXES);
    assert_eq!(s2, s);
    // `none` alone (every part fine): parts as in the old form, counted.
    let (s, x) = run(NONE_DEFAULT);
    assert_eq!(s, run(OLD_QUEUE).0);
    let g = |cell: Cell| x[cell as usize];
    assert_eq!(
        (
            g(Cell::BoxFollowFine),
            g(Cell::BoxIntFine),
            g(Cell::LotFine)
        ),
        (3, 3, 3)
    );
    assert_eq!((g(Cell::PrepassRun), g(Cell::PrepassSkip)), (2, 0));
    // Every class and every part fine in the new form: all fine.
    let (s, _) = run(CLASSES_ALL | PARTS_FORM);
    assert_eq!(s.link_follow, seen(3, 0));
    assert_eq!(s.link_writer, seen(3, 0));
    assert_eq!(s.box_follow, seen(3, 0));
    assert_eq!(s.lot, seen(3, 0));
}

/// A part call on another object runs at the fine step and is counted;
/// outside a part piece nothing is counted.
#[test]
fn part_calls_on_another_object_or_outside_run_fine() {
    let c = Cells::new();
    for site in [
        PartSite::BoxFollow,
        PartSite::BoxIntegrate,
        PartSite::LotFollow,
        PartSite::LotDrive,
        PartSite::LotDepart,
        PartSite::Prepass,
        PartSite::BoxWriter,
    ] {
        assert_eq!(
            part_call(&c, plan_for(ALL_COARSE, 1), false, site),
            Act::Fine
        );
        assert_eq!(
            part_call(&c, plan_for(ALL_COARSE, 2), false, site),
            Act::Fine
        );
        assert_eq!(part_call(&c, 0, true, site), Act::Fine);
        assert_eq!(part_call(&c, 0, false, site), Act::Fine);
    }
    let x = c.take();
    assert_eq!(x[Cell::OtherThis as usize], 14);
    assert_eq!(x.iter().sum::<u32>(), 14);
    // A refused box walk counts apart; a checked one counts as checked.
    box_cars(&c, Err(Refusal::Read), true);
    box_cars(&c, walked(3, 0), false);
    let x = c.take();
    assert_eq!(x[Cell::BoxWalkRefused as usize], 1);
    assert_eq!(x[Cell::BoxCars as usize], 3);
    assert_eq!(x[Cell::WalkChecked as usize], 1);
}

/// The old form decides and counts exactly as before (§36.33.7): its plan
/// is 0 on every piece, and the new form with every part fine makes the
/// same link decisions and link cells on the sequence of
/// `each_class_gets_its_step_from_the_previous_frame`.
#[test]
fn the_old_form_is_unchanged() {
    static T1: Table = Table::new();
    static T2: Table = Table::new();
    T1.clear();
    T2.clear();
    let (c1, c2) = (Cells::new(), Cells::new());
    let (s1, s2) = (PieceState::new(), PieceState::new());
    let dirs = [
        (1, walked(4, 2)),
        (2, walked(3, 3)),
        (3, walked(5, 0)),
        (TABLE_LINKS + 1, walked(2, 1)),
    ];
    for (fine, k) in [
        (CLASS_QUEUE, 3),
        (CLASS_QUEUE, 3),
        (CLASS_QUEUE | CLASS_FLOW, 3),
        (CLASSES_ALL, 4),
        (CLASS_QUEUE, 3),
    ] {
        let a = frame(&T1, &c1, &s1, fine, k, &dirs);
        let b = frame(&T2, &c2, &s2, fine | PARTS_FORM, k, &dirs);
        assert_eq!(a, b, "{fine:#x}");
        let (x1, x2) = (c1.take(), c2.take());
        assert_eq!(x1, x2, "the link cells; the part cells are 0 in both");
        for piece in 0..=k {
            assert_eq!(plan_for(fine, piece), 0);
        }
    }
}

/// The new-form install line stays under the line budget with the longest
/// site list (census and cull count) in every combination.
#[test]
fn the_install_line_fits() {
    use core::fmt::Write as _;
    let mut sites = String::new();
    for r in crate::profiles::CAR_SUBSTEP_SITES
        .iter()
        .filter(|r| matches!(r.num, 6 | 7 | 8 | 11 | 12 | 13 | 14 | 15 | 19))
    {
        let _ = write!(
            sites,
            " #{} {:#x}->{:#x} {} ret {:#x} two-rate{};",
            r.num,
            r.site_va,
            r.callee_va,
            r.group.name(),
            r.stack_bytes,
            match r.num {
                12 | 13 => " + census",
                19 => " + cull count",
                _ => "",
            }
        );
    }
    sites.push_str(" pre-pass 0x735ecc->0x72e2c0 horizon writer ret 0xc h = dt for coarse cars on piece 1, left alone on later pieces;");
    sites.push_str(" pre-pass boxes 0x735e29->0x72e2c0 horizon writer ret 0xc h = dt for box cars on piece 1, left alone on later pieces;");
    let mut longest = 0;
    for classes in [MODE_NONE, CLASS_QUEUE | CLASS_FLOW | CLASS_STILL] {
        for coarse in 0..8u32 {
            let mode = classes | PARTS_FORM | (coarse << 5);
            let l = ClassInstall {
                mode,
                sites: &sites,
                walk: "walk checked",
            }
            .to_string();
            assert!(l.starts_with("car_step two-rate classes: fine "), "{l}");
            assert!(l.ends_with(" walk checked"));
            longest = longest.max(l.len());
        }
    }
    assert!(
        longest < crate::substep_probe::LINE_BUDGET,
        "{longest} bytes"
    );
    let l = ClassInstall {
        mode: ALL_COARSE,
        sites: "",
        walk: "walk fast",
    }
    .to_string();
    assert!(l.starts_with("car_step two-rate classes: fine none; parts fine none; "));
    assert!(l.contains("; boxes coarse: #8 and #13 once on piece 1 with h = dt (the box writer 0x735e29 too), return at once on pieces 2..k; pre-pass coarse: the writer of coarse cars with h = dt on piece 1; no part is fine, so #6 returns at once on pieces 2..k; lots coarse: #11, #14, #15 once on piece 1 with h = dt, return at once on pieces 2..k; "), "{l}");
    let l = ClassInstall {
        mode: QUEUE_BOXES,
        sites: "",
        walk: "walk fast",
    }
    .to_string();
    assert!(l.contains("; boxes fine on every piece (#8 and #13 counted); pre-pass coarse: the body runs on every piece (fine cars need it), the writer of coarse cars with h = dt on piece 1 and left alone on pieces 2..k; lots coarse"), "{l}");
}

// ---------------------------------------------------------------------------
// §36.39 the pre-pass by class and the flow share.

#[test]
fn the_prepass_and_flow_parsers() {
    assert_eq!(parse_prepass("all"), Some(0));
    assert_eq!(parse_prepass(" ALL "), Some(0));
    assert_eq!(parse_prepass("walk"), Some(PREPASS_WALK));
    assert_eq!(
        parse_prepass(" walk , Lanes "),
        Some(PREPASS_WALK | PREPASS_LANES)
    );
    assert_eq!(
        parse_prepass("lanes,walk,walk"),
        Some(PREPASS_WALK | PREPASS_LANES)
    );
    for bad in [
        "",
        "lanes",
        "class",
        "walk,",
        "all,walk",
        "walk,,lanes",
        "1",
        "0",
    ] {
        assert_eq!(parse_prepass(bad), None, "{bad:?}");
    }
    for (v, bp) in [
        ("0.05", 500),
        (".05", 500),
        ("0.5", 5_000),
        (" 0.5000 ", 5_000),
        ("0.3333", 3_333),
        ("1", 10_000),
        ("1.", 10_000),
        ("1.0", 10_000),
        ("01.0000", 10_000),
        ("0.0500", 500),
    ] {
        assert_eq!(parse_flow_min(v), Some(bp), "{v:?}");
    }
    for bad in [
        "", ".", "0.04", "0.0499", "1.0001", "2", "-0.5", "+0.5", "0.12345", "5e-1", "NaN", "inf",
        "0,5", "100", "0.5.0",
    ] {
        assert_eq!(parse_flow_min(bad), None, "{bad:?}");
    }
    assert_eq!(FlowMin(0).to_string(), "1.0000");
    assert_eq!(FlowMin(500).to_string(), "0.0500");
    assert_eq!(FlowMin(3_333).to_string(), "0.3333");
    assert_eq!(FlowMin(10_000).to_string(), "1.0000");
    assert_eq!(PrepassName(CLASS_QUEUE).to_string(), "all");
    assert_eq!(PrepassName(PREPASS_WALK).to_string(), "walk");
    assert_eq!(
        PrepassName(PREPASS_WALK | PREPASS_LANES).to_string(),
        "walk,lanes"
    );
    // The new bits leave every earlier reading of the mode word alone.
    let m = CLASS_QUEUE | PREPASS_WALK | PREPASS_LANES;
    assert!(is_classes(m));
    assert_eq!(ModeName(m).to_string(), "fine queue");
    assert_eq!(PartsName(m).to_string(), "boxes,prepass,lots");
    assert_eq!(
        m & (CLASS_MASK | MODE_SKIP | PARTS_FORM | COARSE_PARTS),
        CLASS_QUEUE
    );
}

/// The share rule at its edges: no mover, every mover, exactly the
/// threshold, one below; the flag rule for `0` and `1.0`; a refused walk.
#[test]
fn the_share_rule_at_its_edges() {
    let both = ACC_MOVED | ACC_NOT_ALL;
    for bp in [0, FLOW_ONE] {
        for flags in [
            0,
            ACC_MOVED,
            ACC_NOT_ALL,
            both,
            ACC_REFUSED,
            ACC_REFUSED | both,
        ] {
            for (m, l) in [(0, 0), (1, 3), (3, 3), (0, 3), (2, 4)] {
                assert_eq!(classify_share(flags, m, l, bp), classify(flags));
            }
        }
    }
    let half = 5_000;
    assert_eq!(
        classify_share(ACC_NOT_ALL, 0, 4, half),
        CLASS_STILL,
        "no mover"
    );
    assert_eq!(classify_share(0, 0, 0, half), CLASS_STILL, "no live entry");
    assert_eq!(
        classify_share(ACC_MOVED, 4, 4, half),
        CLASS_FLOW,
        "all moved"
    );
    assert_eq!(classify_share(both, 2, 4, half), CLASS_FLOW, "exactly 0.5");
    assert_eq!(classify_share(both, 3, 7, half), CLASS_QUEUE, "3/7 < 0.5");
    assert_eq!(classify_share(both, 4, 7, half), CLASS_FLOW, "4/7 > 0.5");
    assert_eq!(
        classify_share(both, 1, 3, 3_333),
        CLASS_FLOW,
        "1/3 >= 0.3333"
    );
    assert_eq!(
        classify_share(both, 1, 3, 3_334),
        CLASS_QUEUE,
        "1/3 < 0.3334"
    );
    assert_eq!(
        classify_share(both, 3, 10, 3_000),
        CLASS_FLOW,
        "exactly 0.3"
    );
    assert_eq!(classify_share(both, 299, 1_000, 3_000), CLASS_QUEUE);
    assert_eq!(classify_share(both, 1, 20, 500), CLASS_FLOW, "exactly 0.05");
    assert_eq!(classify_share(both, 1, 21, 500), CLASS_QUEUE);
    assert_eq!(classify_share(both | ACC_REFUSED, 4, 4, half), CLASS_QUEUE);
    // No overflow at the counters' ends.
    assert_eq!(classify_share(both, u32::MAX, u32::MAX, 9_999), CLASS_FLOW);
    assert_eq!(
        classify_share(both, u32::MAX / 2, u32::MAX, 5_001),
        CLASS_QUEUE
    );
}

/// The share is over the processed integrator calls of the previous frame:
/// a fine direction sums its pieces, a coarse one has its one call; the
/// flag rule is unchanged without a threshold; `FlowByShare` counts the
/// directions the share made `flow`.
#[test]
fn the_share_class_sums_the_pieces_of_the_previous_frame() {
    static T: Table = Table::new();
    let t = &T;
    for (bp, want_fine, want_coarse, by_share) in [
        // Fine direction: pieces (2 of 4), (3 of 4), (4 of 4) = 9 of 12 =
        // 0.75. Coarse direction: one call, 1 of 4 = 0.25.
        (0, CLASS_QUEUE, CLASS_QUEUE, 0),
        (FLOW_ONE, CLASS_QUEUE, CLASS_QUEUE, 0),
        (7_500, CLASS_FLOW, CLASS_QUEUE, 1),
        (7_501, CLASS_QUEUE, CLASS_QUEUE, 0),
        (2_500, CLASS_FLOW, CLASS_FLOW, 2),
    ] {
        t.clear();
        t.set_flow_min(bp);
        let c = Cells::new();
        let st = PieceState::new();
        // Frame 1 (`queue,flow` fine, no record: both queue, fine): the
        // fine pieces of link 1; link 2 also fine in frame 1.
        let mut f = Frame {
            on: true,
            mode: CLASS_QUEUE | CLASS_FLOW,
            dt_bits: 0.06f32.to_bits(),
            k: 3,
            ..Frame::OFF
        };
        let walks1 = [walked(4, 2), walked(4, 3), walked(4, 4)];
        for w in walks1 {
            f.begin_piece(&st, t, true);
            let (piece, _) = st.now();
            let (frame, _, last) = st.frame();
            let now = ClassNow {
                piece,
                frame,
                last,
                fine: st.mode() & CLASSES_ALL,
            };
            for link in [1, 2] {
                assert_eq!(integrate_classes(t, &c, now, link, 0), Act::Fine);
                // Link 2 gets 1 of 4 once (piece 1), then 0 of 0.
                let w = if link == 1 {
                    w
                } else if piece == 1 {
                    walked(4, 1)
                } else {
                    walked(0, 0)
                };
                after_integrator_classes(t, &c, now, link, 0, false, w);
            }
        }
        st.end();
        let _ = c.take();
        // Frame 2: the classes from frame 1.
        f = Frame {
            on: true,
            mode: CLASS_QUEUE,
            dt_bits: 0.06f32.to_bits(),
            k: 3,
            ..Frame::OFF
        };
        f.begin_piece(&st, t, true);
        let (frame, _, _) = st.frame();
        assert_eq!(class_of(t, &c, frame, 1, 0), want_fine, "bp {bp}");
        assert_eq!(class_of(t, &c, frame, 2, 0), want_coarse, "bp {bp}");
        assert_eq!(c.take()[Cell::FlowByShare as usize], by_share, "bp {bp}");
        st.end();
    }
    t.set_flow_min(0);
}

#[test]
fn the_prepass_plan_per_piece() {
    let w = PREPASS_WALK;
    for mode in [
        CLASS_QUEUE | w,
        MODE_NONE | PARTS_FORM | w,
        CLASS_FLOW | PARTS_FORM | COARSE_BOXES | COARSE_LOTS | w | PREPASS_LANES,
    ] {
        assert_eq!(plan_prepass(mode, 0), 0);
        assert_eq!(plan_prepass(mode, 1), PLAN_PC);
        for piece in 2..8 {
            assert_eq!(plan_prepass(mode, piece), PLAN_PC | PLAN_PC_LATER);
        }
        for piece in 0..8 {
            // The part bits are exactly those of the mode without `walk`.
            assert_eq!(
                plan_for(mode, piece) & !(PLAN_PC | PLAN_PC_LATER),
                plan_for(mode & !(w | PREPASS_LANES), piece)
            );
            assert_eq!(
                plan_for(mode, piece) & (PLAN_PC | PLAN_PC_LATER),
                plan_prepass(mode, piece)
            );
        }
    }
    // No `walk`, the skip rule, off: no pre-pass bit (every earlier plan
    // unchanged).
    for mode in [
        CLASS_QUEUE,
        MODE_SKIP,
        0,
        MODE_SKIP | w,
        MODE_NONE | PARTS_FORM,
    ] {
        for piece in 0..8 {
            assert_eq!(plan_prepass(mode, piece), 0);
        }
    }
    // Through the piece state: piece 1, later pieces, a reset, the end.
    static T: Table = Table::new();
    let st = PieceState::new();
    let mut f = Frame {
        on: true,
        mode: CLASS_QUEUE | w,
        dt_bits: 0.06f32.to_bits(),
        k: 3,
        ..Frame::OFF
    };
    f.begin_piece(&st, &T, true);
    assert_eq!(st.plan(), PLAN_PC);
    f.begin_piece(&st, &T, true);
    assert_eq!(st.plan(), PLAN_PC | PLAN_PC_LATER);
    f.begin_piece(&st, &T, false);
    assert_eq!(st.plan(), 0, "disarm: reset");
    st.end();
    assert_eq!(st.plan(), 0);
}

/// One class frame of `k` pieces over the given directions with the
/// fine mask in `mode`: the classes are taken as the stubs take them
/// (the writer first, then car-following), nothing else.
fn class_frame_begin(st: &PieceState, t: &Table, c: &Cells, mode: u32, dt: f32, k: u32) -> Frame {
    let mut f = Frame::of(
        mode,
        &CarStepPlan {
            car: true,
            kind: PlanKind::Split {
                pieces: Pieces {
                    k,
                    step: dt / k as f32,
                    last: dt / k as f32,
                },
                cost_fn: 1,
                extra: 0,
            },
        },
        dt,
    );
    f.begin_piece(st, t, true);
    let _ = c;
    f
}

/// The skip decision table of the walk and lane stubs.
#[test]
fn the_walk_and_lane_decisions() {
    static T: Table = Table::new();
    static M: Marks = Marks::new();
    let t = &T;
    t.clear();
    M.clear();
    let c = Cells::new();
    let st = PieceState::new();
    let mode = CLASS_FLOW | PREPASS_WALK | PREPASS_LANES;
    // Frame A: the classes (no record: queue = coarse with `flow` fine).
    let mut f = class_frame_begin(&st, t, &c, mode, 0.06, 3);
    let (frame, _, last) = st.frame();
    let now = ClassNow {
        piece: 1,
        frame,
        last,
        fine: CLASS_FLOW,
    };
    // Directions: 3 coarse marked, 4 coarse without marks, 6 no class.
    for link in [3, 4] {
        assert_eq!(follow_classes(t, &c, now, link, 0, None), Act::Coarse);
    }
    // Car 10 standing at +0 = 0x40, car 11 moved, car 12 out of range,
    // car 13 stamped in direction 4 (not 3).
    let r3 = t.rec(3, 0).unwrap();
    M.stamp[10].store(frame, Ordering::Relaxed);
    M.key[10].store(6 | STANDING, Ordering::Relaxed);
    M.pos[10].store(0x40, Ordering::Relaxed);
    M.stamp[11].store(frame, Ordering::Relaxed);
    M.key[11].store(6, Ordering::Relaxed);
    M.stamp[13].store(frame, Ordering::Relaxed);
    M.key[13].store(8 | STANDING, Ordering::Relaxed);
    r3.stand.store(frame, Ordering::Relaxed);
    // Piece 1: every call runs, counted first.
    assert_eq!(
        walk_call(&st, t, &M, &c, true, (3, 0), (10, 0x40)),
        PrepassAct::First
    );
    assert_eq!(lane_call(&st, t, &c, true, (3, 0)), PrepassAct::First);
    // Piece 2.
    f.begin_piece(&st, t, true);
    let w = |this_ok, at, car| walk_call(&st, t, &M, &c, this_ok, at, car);
    assert_eq!(w(true, (3, 0), (10, 0x40)), PrepassAct::Skip);
    assert_eq!(w(false, (3, 0), (10, 0x40)), PrepassAct::OtherThis);
    assert_eq!(
        w(true, (3, 0), (10, 0x44)),
        PrepassAct::NotStanding,
        "+0 changed"
    );
    assert_eq!(w(true, (3, 0), (11, 0)), PrepassAct::NotStanding, "moved");
    assert_eq!(
        w(true, (3, 0), (14, 0)),
        PrepassAct::NotStanding,
        "never stamped"
    );
    assert_eq!(
        w(true, (3, 0), (13, 0)),
        PrepassAct::NotStanding,
        "another dir"
    );
    assert_eq!(w(true, (3, 0), (MARK_IDX, 0)), PrepassAct::Index);
    assert_eq!(w(true, (3, 0), (u32::MAX, 0)), PrepassAct::Index, "-1");
    assert_eq!(w(true, (4, 0), (10, 0x40)), PrepassAct::AllMoved);
    assert_eq!(w(true, (6, 0), (10, 0x40)), PrepassAct::Fine, "no class");
    assert_eq!(w(true, (3, 2), (10, 0x40)), PrepassAct::Fine, "dir 2");
    assert_eq!(
        w(true, (TABLE_LINKS, 0), (10, 0x40)),
        PrepassAct::Fine,
        "beyond"
    );
    let l = |this_ok, at| lane_call(&st, t, &c, this_ok, at);
    assert_eq!(l(true, (3, 0)), PrepassAct::Skip);
    assert_eq!(l(true, (4, 0)), PrepassAct::Skip, "coarse without marks");
    assert_eq!(l(false, (3, 0)), PrepassAct::OtherThis);
    assert_eq!(l(true, (6, 0)), PrepassAct::Fine, "no class");
    assert_eq!(l(true, (TABLE_LINKS, 0)), PrepassAct::Fine, "beyond");
    st.end();
    let x = c.take();
    let g = |k: Cell| x[k as usize];
    assert_eq!((g(Cell::WalkFirst), g(Cell::LaneFirst)), (1, 1));
    assert_eq!(g(Cell::WalkSkip), 1);
    assert_eq!(g(Cell::WalkNotStanding), 4);
    assert_eq!(g(Cell::WalkIndex), 2);
    assert_eq!(g(Cell::WalkAllMoved), 1);
    assert_eq!(g(Cell::WalkFine), 3);
    assert_eq!((g(Cell::LaneSkip), g(Cell::LaneFine)), (2, 2));
    assert_eq!(g(Cell::PrepassOtherThis), 2);

    // Frame B: the marks of frame A do not match a later frame; a fine
    // class runs. Direction 3 was queue in A with a refused walk: give it
    // a flow walk so that it is `flow` (fine) in B.
    let mut f = class_frame_begin(&st, t, &c, mode, 0.06, 3);
    let (frame_b, _, _) = st.frame();
    assert_ne!(frame_b, frame);
    let r = t.rec(3, 0).unwrap();
    r.class_frame.store(frame_b, Ordering::Relaxed);
    r.class.store(CLASS_FLOW, Ordering::Relaxed);
    f.begin_piece(&st, t, true);
    assert_eq!(
        walk_call(&st, t, &M, &c, true, (3, 0), (10, 0x40)),
        PrepassAct::Fine
    );
    assert_eq!(lane_call(&st, t, &c, true, (3, 0)), PrepassAct::Fine);
    // Direction 4 still has no class in B: fine.
    assert_eq!(lane_call(&st, t, &c, true, (4, 0)), PrepassAct::Fine);
    st.end();
    let _ = c.take();

    // Inactive: outside a frame, a reset frame, `dt > 0.1`, mode without
    // `walk`, the skip rule: nothing decided, nothing counted.
    let inactive = |st: &PieceState| {
        assert_eq!(
            walk_call(st, t, &M, &c, true, (3, 0), (10, 0x40)),
            PrepassAct::Inactive
        );
        assert_eq!(lane_call(st, t, &c, true, (3, 0)), PrepassAct::Inactive);
    };
    inactive(&st);
    st.reset(t);
    inactive(&st);
    let above = class_frame_begin(&st, t, &c, mode, 0.2, 3);
    assert!(!above.on && above.above);
    inactive(&st);
    for m in [CLASS_FLOW, MODE_SKIP, MODE_SKIP | PREPASS_WALK] {
        let mut f = class_frame_begin(&st, t, &c, m, 0.06, 3);
        f.begin_piece(&st, t, true);
        inactive(&st);
        st.end();
    }
    // One piece (not split): not a two-rate frame.
    let one = class_frame_begin(&st, t, &c, mode, 0.06, 1);
    assert!(!one.on);
    inactive(&st);
    assert_eq!(c.take(), [0; CELLS]);
}

/// The marks over a synthetic vector: present at the piece-1
/// car-following walk, standing after the coarse integrator call; a car
/// that moved, a lane-only change, a hand-in after the car-following
/// call, a dead entry and an index out of range get no mark; a refused or
/// checked walk leaves the direction without marks.
#[test]
fn marks_follow_the_cars_of_a_coarse_direction() {
    use crate::memory::SparseMemory;
    static T: Table = Table::new();
    static M: Marks = Marks::new();
    let t = &T;
    t.clear();
    M.clear();
    let c = Cells::new();
    let base = 0x0010_0000u32;
    // Entries `{+0, +4, +8, +0xc, transIdx}`.
    let entries: [[u32; 5]; 6] = [
        [0x40, 0x40, 1, 1, 7],        // standing
        [0x50, 0x54, 1, 1, 8],        // moved
        [0x60, 0x60, 1, 2, 9],        // lane only
        [0x70, 0x70, 1, 1, u32::MAX], // dead
        [0x80, 0x80, 1, 1, MARK_IDX], // out of range
        [0x90, 0x90, 1, 1, 12],       // standing, but handed in later
    ];
    let bytes = |n: usize| -> Vec<u8> {
        entries[..n]
            .iter()
            .flat_map(|e| e.iter().flat_map(|w| w.to_le_bytes()))
            .collect()
    };
    let mut mem = SparseMemory::new();
    mem.map(base, bytes(6));
    let walk_at = |n: u32| {
        Ok(VecCount {
            live: 0,
            begin: base,
            end: base + 20 * n,
            ..VecCount::default()
        })
    };
    let frame = 41;
    // Car-following on piece 1 sees the first 5 entries.
    // SAFETY: the synthetic vector is mapped.
    unsafe { note_present(&mem, t, &M, frame, 5, 1, walk_at(5), true) };
    assert_eq!(t.rec(5, 1).unwrap().present.load(Ordering::Relaxed), frame);
    // The integrator walk sees all 6 (entry 5 handed in between).
    // SAFETY: as above.
    unsafe { note_standing(&mem, t, &M, &c, frame, 5, 1, walk_at(6), true) };
    assert_eq!(t.rec(5, 1).unwrap().stand.load(Ordering::Relaxed), frame);
    let key = 5 * 2 + 1;
    assert!(M.standing(frame, key, 7, 0x40));
    assert!(!M.standing(frame, key, 7, 0x44), "+0 must be the same");
    assert!(!M.standing(frame, key + 2, 7, 0x40), "another direction");
    assert!(!M.standing(frame + 1, key, 7, 0x40), "another frame");
    for car in [8, 9, 12] {
        assert!(!M.standing(frame, key, car, 0), "car {car}");
    }
    assert!(!M.standing(frame, key, MARK_IDX, 0x80));
    let x = c.take();
    assert_eq!(
        (
            x[Cell::StandCars as usize],
            x[Cell::StandDirs as usize],
            x[Cell::StandUnavailable as usize]
        ),
        (1, 1, 0)
    );
    // A checked walk (not fast) at car-following: no stamp, no marks.
    let frame = 42;
    // SAFETY: as above.
    unsafe {
        note_present(&mem, t, &M, frame, 5, 1, walk_at(6), false);
        note_standing(&mem, t, &M, &c, frame, 5, 1, walk_at(6), true);
    }
    assert_ne!(t.rec(5, 1).unwrap().stand.load(Ordering::Relaxed), frame);
    assert!(!M.standing(frame, key, 7, 0x40));
    // A refused integrator walk: no marks.
    let frame = 43;
    // SAFETY: as above.
    unsafe {
        note_present(&mem, t, &M, frame, 5, 1, walk_at(6), true);
        note_standing(&mem, t, &M, &c, frame, 5, 1, Err(Refusal::Read), true);
    }
    assert_ne!(t.rec(5, 1).unwrap().stand.load(Ordering::Relaxed), frame);
    // A refused car-following walk: no stamp.
    let frame = 44;
    // SAFETY: as above.
    unsafe {
        note_present(&mem, t, &M, frame, 5, 1, Err(Refusal::Shape), true);
        note_standing(&mem, t, &M, &c, frame, 5, 1, walk_at(6), true);
    }
    assert_ne!(t.rec(5, 1).unwrap().stand.load(Ordering::Relaxed), frame);
    let x = c.take();
    assert_eq!(
        (
            x[Cell::StandDirs as usize],
            x[Cell::StandUnavailable as usize]
        ),
        (0, 3)
    );
    // Beyond the table: no record, nothing marked, nothing counted.
    // SAFETY: as above.
    unsafe {
        note_present(&mem, t, &M, 45, TABLE_LINKS, 0, walk_at(6), true);
        note_standing(&mem, t, &M, &c, 45, TABLE_LINKS, 0, walk_at(6), true);
    }
    assert_eq!(c.take(), [0; CELLS]);
    // An empty vector at 0: nothing read, the direction marked.
    let empty = Ok(VecCount::default());
    // SAFETY: an empty range is read nowhere.
    unsafe {
        note_present(&mem, t, &M, 46, 2, 0, empty, true);
        note_standing(&mem, t, &M, &c, 46, 2, 0, empty, true);
    }
    assert_eq!(t.rec(2, 0).unwrap().stand.load(Ordering::Relaxed), 46);
    M.clear();
    assert!(!M.standing(41, key, 7, 0x40));
}

#[test]
fn the_prepass_lines_fit() {
    let mut s = Snapshot::default();
    s.cells[Cell::WalkFirst as usize] = 9;
    s.cells[Cell::WalkFine as usize] = 1;
    s.cells[Cell::WalkAllMoved as usize] = 2;
    s.cells[Cell::WalkNotStanding as usize] = 3;
    s.cells[Cell::WalkIndex as usize] = 4;
    s.cells[Cell::WalkSkip as usize] = 5;
    s.cells[Cell::StandCars as usize] = 6;
    s.cells[Cell::StandDirs as usize] = 7;
    s.cells[Cell::StandUnavailable as usize] = 8;
    s.cells[Cell::LaneFirst as usize] = 10;
    s.cells[Cell::LaneFine as usize] = 11;
    s.cells[Cell::LaneSkip as usize] = 12;
    s.cells[Cell::PrepassOtherThis as usize] = 13;
    s.cells[Cell::FlowByShare as usize] = 14;
    let m = CLASS_QUEUE | PREPASS_WALK | PREPASS_LANES;
    assert_eq!(
        PrepassLine(&s, m, 5_000).to_string(),
        "flow min 0.5000 (flow by share 14); pre-pass walk,lanes; walk: piece 1 9, later run 10 (fine 1, all moved 2, not standing 3, index out of range 4), skipped 5; standing marks: cars 6 in dirs 7 (unavailable 8); lane pass: piece 1 10, later run 11 (fine), skipped 12; other this 13"
    );
    assert_eq!(
        PrepassLine(&s, CLASS_QUEUE | PREPASS_WALK, 0).to_string(),
        "flow min 1.0000 (flow by share 14); pre-pass walk; walk: piece 1 9, later run 10 (fine 1, all moved 2, not standing 3, index out of range 4), skipped 5; standing marks: cars 6 in dirs 7 (unavailable 8); lane pass not redirected; other this 13"
    );
    assert_eq!(
        PrepassLine(&s, CLASS_QUEUE, 500).to_string(),
        "flow min 0.0500 (flow by share 14); pre-pass all; walk and lane pass not redirected"
    );
    let big = Snapshot {
        frames: u64::MAX,
        pieces: u64::MAX,
        dead: u64::MAX,
        resets: u64::MAX,
        above: u64::MAX,
        cells: [u64::MAX; CELLS],
    };
    let line = format!(
        "car_step two-rate pre-pass hour (game min {} -> {}): {}",
        u32::MAX,
        u32::MAX,
        PrepassLine(&big, m, 500)
    );
    assert!(
        line.len() < crate::substep_probe::LINE_BUDGET,
        "{}",
        line.len()
    );
    // The classes line is unchanged with the new mode bits.
    assert_eq!(
        ClassLine(&s, m).to_string(),
        ClassLine(&s, CLASS_QUEUE).to_string()
    );
    // The install line with the longest site list of a class mode with
    // the pre-pass by class (the new form, census, cull count, the boxes
    // writer, the walk and the lane pass).
    let mut sites = String::new();
    for r in crate::profiles::CAR_SUBSTEP_SITES
        .iter()
        .filter(|r| matches!(r.num, 6 | 7 | 8 | 11 | 12 | 13 | 14 | 15 | 19))
    {
        use core::fmt::Write as _;
        let _ = write!(
            sites,
            " #{} {:#x}->{:#x} {} ret {:#x} two-rate + census;",
            r.num,
            r.site_va,
            r.callee_va,
            r.group.name(),
            r.stack_bytes
        );
    }
    sites.push_str(" pre-pass 0x735ecc->0x72e2c0 horizon writer ret 0xc h = dt for coarse cars on piece 1, left alone on later pieces;");
    sites.push_str(" pre-pass boxes 0x735e29->0x72e2c0 horizon writer ret 0xc h = dt for box cars on piece 1, left alone on later pieces;");
    sites.push_str(" pre-pass walk 0x73602b->0x72fbc0 stop-line walk ret 0xc skipped on pieces 2..k for cars standing in coarse dirs;");
    sites.push_str(" pre-pass lanes 0x73604c->0x734b80 lane pass ret 0x10 skipped on pieces 2..k for coarse dirs;");
    let mode = MODE_NONE | PARTS_FORM | COARSE_BOXES | COARSE_LOTS | m;
    let l = ClassInstall {
        mode,
        sites: &sites,
        walk: "walk checked",
    }
    .to_string();
    assert!(l.len() < crate::substep_probe::LINE_BUDGET, "{}", l.len());
    let p = PrepassInstall(mode, 3_333, &sites).to_string();
    assert!(p.starts_with("car_step two-rate pre-pass: walk,lanes; flow min 0.3333; "));
    assert!(p.len() < crate::substep_probe::LINE_BUDGET, "{}", p.len());
    let p = PrepassInstall(CLASS_QUEUE, 5_000, "").to_string();
    assert!(p.contains("; the pre-pass runs as before;"), "{p}");
}
