use core::cell::Cell;

use super::*;
use crate::car_budget::{CarBudget, q_ceil};
use crate::car_step::{CallTimes, CarStepCalls, PassReason, Pieces, PlanKind};

/// A fake clock for [`PadFrame::after`]: each reading advances by `step`
/// ns from `start`.
fn clock(start: u64, step: u64) -> (Cell<u64>, u64) {
    (Cell::new(start), step)
}

#[test]
fn the_wait_target_and_its_guards() {
    for (m, measured, want) in [
        (2u32, 1_000u64, 2_000u64),
        (3, 1_000, 3_000),
        (8, 123_457, 987_656),
        (64, 1, 64),
        (64, MAX_MEASURED_NS, 64 * MAX_MEASURED_NS),
    ] {
        assert_eq!(target_ns(m, measured), Ok(want), "m {m} x {measured}");
    }
    assert_eq!(target_ns(3, 0), Err(Guard::Zero));
    assert_eq!(target_ns(3, MAX_MEASURED_NS + 1), Err(Guard::Long));
    assert_eq!(target_ns(64, u64::MAX), Err(Guard::Long));
}

#[test]
fn spin_until_reaches_the_target_and_stops_on_a_backward_clock() {
    let t = Cell::new(1_000u64);
    let n = Cell::new(0u32);
    let e = spin_until(3_000, 1_000, || {
        n.set(n.get() + 1);
        t.set(t.get() + 7);
        t.get()
    });
    // 1000 + 7 k >= 3000 first at k = 286: 3002.
    assert_eq!((e, n.get()), (3_002, 286));
    // Already there: no reading.
    let n = Cell::new(0u32);
    assert_eq!(
        spin_until(500, 1_000, || {
            n.set(n.get() + 1);
            0
        }),
        1_000
    );
    assert_eq!(n.get(), 0);
    // A clock that runs backwards stops the wait at the last reading.
    let r = Cell::new(0u32);
    let e = spin_until(10_000, 1_000, || {
        r.set(r.get() + 1);
        if r.get() < 3 {
            1_000 + 10 * u64::from(r.get())
        } else {
            5
        }
    });
    assert_eq!((e, r.get()), (1_020, 3));
}

fn split(k: u32) -> CarStepPlan {
    CarStepPlan {
        car: true,
        kind: PlanKind::Split {
            pieces: Pieces {
                k,
                step: 0.0125,
                last: 0.0125,
            },
            cost_fn: 0x0040_0000,
            extra: 0,
        },
    }
}

#[test]
fn which_calls_are_padded() {
    let pass = |car, r| CarStepPlan::pass(car, r);
    assert_eq!(PadFrame::of(0, &split(2)), PadFrame::OFF);
    assert_eq!(PadFrame::of(1, &split(2)), PadFrame::OFF, "1 = off");
    assert_eq!(
        PadFrame::of(3, &pass(false, PassReason::NotCar)),
        PadFrame::OFF
    );
    let on = PadFrame::of(3, &split(2));
    assert_eq!((on.m, on.frame, on.dead_frame), (3, true, false));
    for r in [
        PassReason::Timing,
        PassReason::OnePiece,
        PassReason::Budget,
        PassReason::AltOff,
        PassReason::TooLarge,
    ] {
        let p = PadFrame::of(3, &pass(true, r));
        assert_eq!((p.m, p.frame), (3, true), "{r:?}");
    }
    for r in [
        PassReason::Tripped,
        PassReason::Disarmed,
        PassReason::CheckFailed,
    ] {
        let p = PadFrame::of(3, &pass(true, r));
        assert_eq!((p.m, p.frame, p.dead_frame), (0, false, true), "{r:?}");
    }
    // A bypassed gate or a planning panic: the instance is unknown.
    for r in [PassReason::Gate, PassReason::Panic] {
        assert_eq!(PadFrame::of(3, &pass(false, r)), PadFrame::OFF, "{r:?}");
    }
}

#[test]
fn after_pads_counts_and_keeps_the_guards() {
    let mut f = PadFrame::of(3, &split(2));
    // A call of 100 us on a clock that ticks 1 us per reading from 100 us:
    // the wait ends at the first reading >= 300 us (300 us).
    let (t, step) = clock(100_000, 1_000);
    let read = || {
        t.set(t.get() + step);
        t.get()
    };
    assert_eq!(f.after(PadKind::Piece, 100_000, true, read), 300_000);
    // A pass-through of 1 ms with m = 3 on a clock that ticks 0.7 ms:
    // readings 1.7, 2.4, 3.1 ms.
    let t = Cell::new(1_000_000u64);
    let read = || {
        t.set(t.get() + 700_000);
        t.get()
    };
    assert_eq!(f.after(PadKind::Pass, 1_000_000, true, read), 3_100_000);
    let t = Cell::new(50_000u64);
    let read = || {
        t.set(t.get() + 50_000);
        t.get()
    };
    assert_eq!(f.after(PadKind::Cost, 50_000, true, read), 150_000);
    // The guards: measured 0, above 250 ms, not live. No reading of the
    // clock; the measured value comes back.
    let never = || -> u64 { panic!("no reading") };
    assert_eq!(f.after(PadKind::Piece, 0, true, never), 0);
    assert_eq!(
        f.after(PadKind::Piece, MAX_MEASURED_NS + 1, true, never),
        MAX_MEASURED_NS + 1
    );
    assert_eq!(f.after(PadKind::Piece, 5_000, false, never), 5_000);
    assert_eq!(
        (f.pieces, f.passes, f.costs, f.zero, f.long, f.dead_calls),
        (1, 1, 1, 1, 1, 1)
    );
    assert_eq!(f.measured_ns, 100_000 + 1_000_000 + 50_000);
    assert_eq!(f.padded_ns, 300_000 + 3_100_000 + 150_000);
    // m = 1 (off): nothing at all.
    let mut off = PadFrame::of(1, &split(2));
    assert_eq!(off.after(PadKind::Piece, 5_000, true, never), 5_000);
    assert_eq!(off, PadFrame::OFF);
    // Several factors on a fine clock: the result is the first reading at
    // or above m x measured.
    for m in [2u32, 3, 5, 16, 64] {
        let mut f = PadFrame::of(m, &split(2));
        let t = Cell::new(10_000u64);
        let read = || {
            t.set(t.get() + 3);
            t.get()
        };
        let got = f.after(PadKind::Piece, 10_000, true, read);
        let want = 10_000 * u64::from(m);
        assert!(got >= want && got < want + 3, "m {m}: {got}");
    }
}

/// Fake game calls that "take" fixed times on a fake clock and run the
/// pad exactly as `runtime::x86::LiveCarStepCalls` does: the call's
/// measured time, then [`PadFrame::after`] on the same clock.
struct Fake {
    now: Cell<u64>,
    sub_ns: u64,
    cost_ns: u64,
    whole_ns: u64,
    pad: PadFrame,
    t: CallTimes,
}

impl Fake {
    fn timed(&mut self, kind: PadKind, took: u64) -> u64 {
        let t0 = self.now.get();
        self.now.set(t0 + took);
        let measured = self.now.get() - t0;
        let now = &self.now;
        self.pad.after(kind, measured, true, || {
            now.set(now.get() + 1_000);
            now.get() - t0
        })
    }
}

impl CarStepCalls for Fake {
    fn original(&mut self, _dt: f32) {
        let ns = self.timed(PadKind::Pass, self.whole_ns);
        self.t.whole_ns += ns;
    }
    fn cost(&mut self, _f: u32) {
        let ns = self.timed(PadKind::Cost, self.cost_ns);
        self.t.cost_ns += ns;
    }
    fn substep(&mut self, _h: f32) {
        let ns = self.timed(PadKind::Piece, self.sub_ns);
        self.t.substep_ns += ns;
    }
}

/// The §36.14 estimators receive the padded durations: a split frame's
/// sub-step cost `c` and a pass-through frame's whole call are `m` times
/// the unpadded ones, and the frame period between two entries grows by
/// the pad.
#[test]
fn the_budget_estimators_receive_the_padded_durations() {
    for m in [1u32, 3] {
        let b = CarBudget::new();
        b.bind(Some(0.3));
        let plan = split(4);
        let mut f = Fake {
            now: Cell::new(1_000_000),
            sub_ns: 200_000,
            cost_ns: 40_000,
            whole_ns: 600_000,
            pad: PadFrame::of(m, &plan),
            t: CallTimes::default(),
        };
        let entry = f.now.get();
        plan.run(0.05, &mut f);
        let mm = u64::from(m.max(1));
        assert_eq!(f.t.substep_ns, 4 * 200_000 * mm, "m {m}");
        assert_eq!(f.t.cost_ns, 40_000 * mm, "m {m}");
        b.observe(&plan, 0.05, entry, f.t);
        // The first sample is taken as it is: c = substep_ns / k.
        assert_eq!(b.estimates().c_q, q_ceil(200_000 * mm), "m {m}");
        // A pass-through frame next: c from the whole call, and the period
        // since the first entry includes the padded split frame.
        let pass = CarStepPlan::pass(true, PassReason::OnePiece);
        f.pad = PadFrame::of(m, &pass);
        f.t = CallTimes::default();
        f.now.set(f.now.get() + 5_000_000);
        let entry2 = f.now.get();
        pass.run(0.05, &mut f);
        assert_eq!(f.t.whole_ns, 600_000 * mm, "m {m}");
        b.observe(&pass, 0.05, entry2, f.t);
        // base = period - the previous frame's sub-steps = 5 ms + slot 63.
        assert_eq!(
            b.estimates().base_q,
            crate::car_budget::q_floor(5_000_000 + 40_000 * mm),
            "m {m}"
        );
        assert_eq!(b.estimates().base_n, 1);
        if m == 3 {
            assert_eq!((f.pad.passes, f.pad.measured_ns), (1, 600_000));
        }
    }
}

#[test]
fn fold_delta_and_lines() {
    let st = PadStats::new();
    let mut f = PadFrame::of(3, &split(2));
    f.pieces = 6;
    f.costs = 1;
    f.zero = 1;
    f.measured_ns = 6_000_000;
    f.padded_ns = 18_000_400;
    st.record_frame(&f);
    st.record_frame(&PadFrame {
        dead_frame: true,
        ..PadFrame::OFF
    });
    let a = st.snapshot();
    assert_eq!(
        (a.frames, a.dead_frames, a.pieces, a.costs, a.zero),
        (1, 1, 6, 1, 1)
    );
    assert_eq!(
        PadLine(&a, 3).to_string(),
        "factor 3; frames 1 (not padded: kill switch / disarm / failed check frames 1); padded: sub-steps 6, pass-throughs 0, slot 63 1; measured 6.000 ms, padded to 18.000 ms (waited 12.000 ms, x 3.000); not padded: measured 0 1, above 250 ms 0, after a disarm or the kill switch 0"
    );
    st.record_frame(&f);
    let d = st.snapshot().since(&a);
    assert_eq!((d.frames, d.pieces, d.measured_ns), (1, 6, 6_000_000));
    assert_eq!(d.since(&st.snapshot()), PadSnapshot::default());
    let e = PadLine(&PadSnapshot::default(), 2).to_string();
    assert!(e.contains("(waited 0.000 ms, x n/a)"), "{e}");
    let big = PadSnapshot {
        frames: u64::MAX,
        dead_frames: u64::MAX,
        pieces: u64::MAX,
        passes: u64::MAX,
        costs: u64::MAX,
        zero: u64::MAX,
        long: u64::MAX,
        dead_calls: u64::MAX,
        measured_ns: u64::MAX,
        padded_ns: u64::MAX,
    };
    let line = format!(
        "car_step pad hour (game min {} -> {}): {}",
        u32::MAX,
        u32::MAX,
        PadLine(&big, MAX_PAD)
    );
    assert!(line.len() < 2048, "{}", line.len());
    let install = InstallLine(64).to_string();
    assert!(install.len() < 2048, "{}", install.len());
    assert!(
        install.starts_with(
            "car_step pad: factor 64 (an emulated CPU 64 times slower at the car step);"
        )
    );
    assert!(install.contains("not padded: a measured 0 or above 250 ms (counted)"));
    assert!(
        install.ends_with("NOT pure vanilla: the frame is longer and the engine takes a larger dt")
    );
    st.reset();
    assert_eq!(st.snapshot(), PadSnapshot::default());
}

#[test]
fn bind_clamps_and_unbind() {
    bind(1);
    assert_eq!(factor(), 0);
    bind(3);
    assert_eq!(factor(), 3);
    unbind();
    assert_eq!(factor(), 0);
    assert!(!kill_tripped());
}
