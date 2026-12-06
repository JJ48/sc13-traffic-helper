//! Host tests of the §36.23 crossing counter.

use std::collections::HashMap;

use super::*;

const A: u32 = 0x0400_0004;

fn agent(lane: u8, flags: u32, v: f32) -> HashMap<u32, u32> {
    let mut m = HashMap::new();
    // `+0x1d0`: bytes 0x1d0..0x1d3; the lane is byte 2.
    m.insert(A + 0x1d0, 0x7700_0011 | (u32::from(lane) << 16));
    m.insert(A + 0x40, flags);
    m.insert(A + 0x15c, v.to_bits());
    m
}

fn args(lane: u32) -> [u32; ARGS] {
    [12, 1, 37.5f32.to_bits(), lane]
}

#[test]
fn classify_counts_by_the_car_flags() {
    let m = agent(2, 0, 20.0);
    let rd = |a: u32| m.get(&a).copied();
    // Result 0: only the zero counter, nothing read.
    let o = classify(
        &|_| panic!("no read on a zero result"),
        A,
        &args(2),
        0x1234_5600,
    );
    assert!(o.zero && !o.crossing && !o.doubt);
    // A free crossing.
    let o = classify(&rd, A, &args(2), 1);
    assert!(o.crossing && !o.bound && !o.stop_mode && !o.run);
    assert_eq!(o.v, 20.0);
    // Bound to a stop line, with speed: a run.
    for (flags, bound, stop) in [
        (0x10u32, true, false),
        (0x1, false, true),
        (0x11, true, true),
    ] {
        let m = agent(2, flags | 0x400, 20.0);
        let o = classify(&|a| m.get(&a).copied(), A, &args(2), 0xff01);
        assert!(o.crossing && o.run, "{flags:#x}");
        assert_eq!((o.bound, o.stop_mode), (bound, stop));
    }
    // Bound but crawling: no run.
    let m = agent(2, 0x10, 0.5);
    let o = classify(&|a| m.get(&a).copied(), A, &args(2), 1);
    assert!(o.crossing && o.bound && !o.run);
    // The lane argument compares by its low byte (movsx of the byte).
    let m = agent(0xff, 0x10, 3.0);
    let o = classify(&|a| m.get(&a).copied(), A, &args(0xffff_ffff), 1);
    assert!(o.crossing && o.run);
}

#[test]
fn classify_doubts_an_esi_that_is_not_the_car() {
    let m = agent(2, 0x10, 20.0);
    let rd = |a: u32| m.get(&a).copied();
    for bad in [0u32, 0x10, A + 2, 0xFFFF_0004] {
        let o = classify(&rd, bad, &args(2), 1);
        assert!(o.doubt && !o.crossing, "{bad:#x}");
    }
    // Another lane.
    let o = classify(&rd, A, &args(3), 1);
    assert!(o.doubt && !o.crossing);
    // Unreadable words.
    for gone in [A + 0x1d0, A + 0x40, A + 0x15c] {
        let mut m = agent(2, 0x10, 20.0);
        m.remove(&gone);
        let o = classify(&|a| m.get(&a).copied(), A, &args(2), 1);
        assert!(o.doubt, "{gone:#x}");
    }
}

#[test]
fn record_fold_and_line() {
    let c = CrossingCells::new();
    let s = CrossingStats::new();
    let run = |v: f32| Outcome {
        crossing: true,
        bound: true,
        run: true,
        v,
        ..Outcome::default()
    };
    record(&c, &run(3.0));
    record(&c, &run(7.5));
    record(
        &c,
        &Outcome {
            zero: true,
            ..Outcome::default()
        },
    );
    record(
        &c,
        &Outcome {
            doubt: true,
            ..Outcome::default()
        },
    );
    record(
        &c,
        &Outcome {
            crossing: true,
            stop_mode: true,
            v: 0.2,
            ..Outcome::default()
        },
    );
    assert_eq!(c.get(CrossingCell::Crossings), 3);
    assert_eq!(c.get(CrossingCell::Runs), 2);
    assert_eq!(c.get(CrossingCell::MaxRunV), 7.5f32.to_bits());
    s.fold(&c.take());
    let a = s.snapshot();
    assert_eq!(
        (
            a.n(CrossingCell::Zero),
            a.n(CrossingCell::Doubt),
            a.n(CrossingCell::Bound),
            a.n(CrossingCell::StopMode)
        ),
        (1, 1, 2, 1)
    );
    assert_eq!(a.max_bits, 7.5f32.to_bits());
    assert_eq!(s.take_hour_max(), 7.5f32.to_bits());
    assert_eq!(s.take_hour_max(), 0);
    let line = CrossingReport(&a).to_string();
    assert!(
        line.contains("crossings 3: bound to a stop line 2, in stop mode 1, runs 2 (max v 7.500)")
    );
    let big = CrossingSnapshot {
        counts: [u64::MAX; COUNTS],
        ext: [u64::MAX; EXT],
        max_bits: f32::MAX.to_bits(),
        frames: u64::MAX,
        phase: [[u64::MAX; 3]; 2],
    };
    assert!(CrossingReport(&big).to_string().len() < 1200);
    let d = a.delta(&a);
    assert_eq!(d.n(CrossingCell::Runs), 0);
    s.reset();
    assert_eq!(s.snapshot(), CrossingSnapshot::default());
}

#[test]
fn env_and_scope() {
    let env = |v: Option<&str>| {
        let v = v.map(str::to_string);
        CrossingConfig::from_env(
            move |k| (k == CROSSING_COUNT_ENV).then(|| v.clone()).flatten(),
            false,
        )
    };
    assert!(!env(None).unwrap().requested);
    assert!(env(Some("1")).unwrap().requested);
    assert!(!env(Some(" 0 ")).unwrap().requested);
    assert!(env(Some("yes")).is_err());
    static ST: CrossingState = CrossingState::new();
    static ID: FastIdent = FastIdent::new();
    static CE: CrossingCells = CrossingCells::new();
    static SS: CrossingStats = CrossingStats::new();
    let sc = CrossingScope {
        state: &ST,
        ident: &ID,
        cells: &CE,
        stats: &SS,
    };
    ID.bind(0x54AB_DF8C);
    sc.arm();
    sc.observe(0x0300_0000, 0x54AB_DF8C, 7);
    assert!(sc.begin(0x0300_0000, 7, false));
    record(
        &CE,
        &Outcome {
            zero: true,
            ..Outcome::default()
        },
    );
    sc.end(true);
    assert_eq!(SS.snapshot().n(CrossingCell::Zero), 1);
    assert!(!sc.begin(0x0300_0000, 8, false));
    sc.disarm();
    assert!(!sc.begin(0x0300_0000, 7, false));
    ID.unbind();
}

/// The fast-run cell: `v` is in metres per 2-game-minute unit (normal car
/// speeds about 300 to 900), so a run counts as fast above 100.
#[test]
fn fast_runs_are_runs_above_100() {
    assert_eq!(FAST_RUN_SPEED, 100.0);
    assert_eq!(FACTS.fast_run_speed, FAST_RUN_SPEED);
    for (flags, v, run, fast) in [
        (0x10u32, 558.0f32, true, true),
        (0x1, 100.5, true, true),
        (0x1, 100.0, true, false),
        (0x10, 12.5, true, false),
        (0x1, 0.5, false, false),
        (0x0, 650.0, false, false),
        (0x10, f32::INFINITY, false, false),
    ] {
        let m = agent(2, flags, v);
        let o = classify(&|a| m.get(&a).copied(), A, &args(2), 1);
        assert_eq!((o.run, o.fast_run), (run, fast), "{flags:#x} {v}");
    }
    let c = CrossingCells::new();
    let s = CrossingStats::new();
    for v in [661.0f32, 12.5] {
        let m = agent(2, 0x10, v);
        record(&c, &classify(&|a| m.get(&a).copied(), A, &args(2), 1));
    }
    assert_eq!(
        (c.get(CrossingCell::Runs), c.get(CrossingCell::FastRuns)),
        (2, 1)
    );
    s.fold(&c.take());
    let line = CrossingReport(&s.snapshot()).to_string();
    assert!(
        line.contains("runs 2 (max v 661.000), fast runs (v > 100) 1; doubt 0"),
        "{line}"
    );
}

#[test]
fn per_phase_totals_and_the_alt_suffix() {
    use crate::alt_block::{OFF, ON};
    use crate::fast_step::FastIdent;
    use CrossingCell as C;
    static ST: CrossingState = CrossingState::new();
    static ID: FastIdent = FastIdent::new();
    static CE: CrossingCells = CrossingCells::new();
    static SS: CrossingStats = CrossingStats::new();
    let sc = CrossingScope {
        state: &ST,
        ident: &ID,
        cells: &CE,
        stats: &SS,
    };
    const CAR: u32 = 0x54AB_DF8C;
    ID.bind(CAR);
    sc.arm();
    sc.observe(0x0300_0000, CAR, 7);
    let frame = |crossings: u32, runs: u32, fast: u32, zero: u32, phase: Option<bool>| {
        assert!(sc.begin(0x0300_0000, 7, false));
        for (c, n) in [
            (C::Crossings, crossings),
            (C::Runs, runs),
            (C::FastRuns, fast),
            (C::Zero, zero),
        ] {
            for _ in 0..n {
                bump(&CE.cells[c as usize]);
            }
        }
        sc.end_phase(true, phase);
    };
    // Without alternation (`None`): the totals only, the phases stay 0.
    frame(4, 2, 1, 9, None);
    let s = SS.snapshot();
    assert_eq!((s.n(C::Crossings), s.phase), (4, [[0; 3]; 2]));
    // ON, OFF, ON: each frame into its phase; the totals unchanged.
    frame(3, 2, 1, 5, Some(false));
    frame(5, 1, 0, 5, Some(true));
    frame(1, 1, 1, 5, Some(false));
    let s = SS.snapshot();
    assert_eq!(s.n(C::Crossings), 13);
    assert_eq!(s.n(C::Runs), 6);
    assert_eq!(s.n(C::FastRuns), 3);
    assert_eq!(s.phase[ON], [4, 3, 2]);
    assert_eq!(s.phase[OFF], [5, 1, 0]);
    assert_eq!(s.frames, 4);
    // `end` = `end_phase(None)`; a frame that did not begin folds nothing.
    sc.end_phase(false, Some(true));
    assert_eq!(SS.snapshot(), s);
    // Delta per phase.
    frame(2, 0, 0, 0, Some(true));
    let d = SS.snapshot().delta(&s);
    assert_eq!((d.phase[OFF], d.phase[ON]), ([2, 0, 0], [0; 3]));
    // The suffix: empty without alternation; on then off.
    assert_eq!(CrossingAlt { on: false, s: &s }.to_string(), "");
    assert_eq!(
        CrossingAlt { on: true, s: &s }.to_string(),
        "; on: crossings 4 runs 3 fast runs 2 ; off: crossings 5 runs 1 fast runs 0"
    );
    let big = CrossingSnapshot {
        counts: [u64::MAX; COUNTS],
        ext: [u64::MAX; EXT],
        max_bits: f32::MAX.to_bits(),
        frames: u64::MAX,
        phase: [[u64::MAX; 3]; 2],
    };
    let line = format!(
        "{}{}",
        CrossingReport(&big),
        CrossingAlt { on: true, s: &big }
    );
    assert!(line.len() < 1200, "{} bytes", line.len());
    SS.reset();
    assert_eq!(SS.snapshot(), CrossingSnapshot::default());
    // The live fold (`fold_phase` alone) adds only its three cells.
    let mut c = [7u32; CELLS];
    c[C::Runs as usize] = 0;
    SS.fold_phase(false, &c);
    assert_eq!(SS.snapshot().phase, [[0; 3], [7, 0, 7]]);
    SS.reset();
    sc.disarm();
    ID.unbind();
}

/// §36.45: the class of a crossing by its flags, the class / category /
/// leader cells, their fold and delta, and the three lines (each under
/// 1,900 bytes with every cell at its maximum).
#[test]
fn classes_micro_categories_and_lines() {
    assert_eq!(class_of(0x10), 0);
    assert_eq!(class_of(0x15), 0, "bit 4 first");
    assert_eq!(class_of(0x5), 1);
    assert_eq!(class_of(0x1), 2);
    assert_eq!(class_of(0x4), 3, "bit 2 without bit 0 is free");
    assert_eq!(class_of(0), 3);
    // classify: the class from the flags; not helped (the live micro
    // state names no agent at this address).
    let m = agent(2, 0x5, 150.0);
    let o = classify(&|a| m.get(&a).copied(), A, &args(2), 1);
    assert_eq!((o.class, o.help, o.lead), (1, 0, 0));
    assert!(o.fast_run);
    let c = CrossingCells::new();
    let x = |class: u8, help: u8, lead: u8, v: f32, run: bool| Outcome {
        crossing: true,
        bound: class == 0,
        stop_mode: class <= 2,
        run,
        fast_run: run && v > 100.0,
        v,
        class,
        help,
        lead,
        ..Outcome::default()
    };
    record(&c, &x(0, 0, 0, 150.0, true));
    record(&c, &x(1, 1, 1, 200.0, true));
    record(&c, &x(1, 1, 3, 0.3, false));
    record(&c, &x(2, 3, 0, 50.0, true));
    record(&c, &x(3, 2, 0, 300.0, false));
    record(
        &c,
        &Outcome {
            zero: true,
            ..Outcome::default()
        },
    );
    assert_eq!(c.get_ext(E_CL_X), 1);
    assert_eq!(c.get_ext(E_CL_X + 1), 2);
    assert_eq!(c.get_ext(E_CL_RUN + 1), 1);
    assert_eq!(c.get_ext(E_CL_FAST + 1), 1);
    assert_eq!(c.get_ext(E_CL_V + 1), 2003, "200.0 + 0.3 in 0.1 m/dt");
    assert_eq!(c.get_ext(E_CL_X + 3), 1);
    assert_eq!(c.get_ext(E_CL_RUN + 3), 0);
    assert_eq!(c.get_ext(E_HK_X), 1);
    assert_eq!(c.get_ext(E_HK_X + 1), 2);
    assert_eq!(c.get_ext(E_HK_FAST + 1), 1);
    assert_eq!(c.get_ext(E_HK_RUN + 3), 1);
    assert_eq!(c.get_ext(E_HKCL_X + CLASSES + 1), 2);
    assert_eq!(c.get_ext(E_HKCL_FAST + CLASSES + 1), 1);
    assert_eq!(c.get_ext(E_HKCL_X + 2 * CLASSES + 3), 1);
    assert_eq!(c.get_ext(E_LD_X), 1);
    assert_eq!(c.get_ext(E_LD_FAST), 1);
    assert_eq!(c.get_ext(E_LD_X + 2), 1);
    assert_eq!(c.get_ext(E_LD_RUN + 2), 0);
    // Fold (the scope's end folds the extension cells too), delta, reset.
    let s = CrossingStats::new();
    s.fold(&c.take());
    s.fold_ext(&c);
    assert_eq!(c.get_ext(E_CL_X + 1), 0, "taken");
    let a = s.snapshot();
    assert_eq!(a.e(E_CL_X + 1), 2);
    assert_eq!(a.delta(&a).e(E_CL_X + 1), 0);
    let line = ClassReport(&a).to_string();
    assert!(
        line.contains("leader (bit 0 + bit 2, no bit 4) 2 / 1 / 1 / 100.2"),
        "{line}"
    );
    assert!(
        line.contains("free (no bit 0, no bit 4) 1 / 0 / 0 / 300.0"),
        "{line}"
    );
    let line = MicroReport(&a).to_string();
    assert!(
        line.contains("not helped 1 / 1 / 1, moving 2 / 1 / 1"),
        "{line}"
    );
    assert!(line.contains("known 1 / 1 / 1"), "{line}");
    let line = MicroClassReport(&a).to_string();
    assert!(line.contains("moving [0 2 0 0] / [0 1 0]"), "{line}");
    s.reset();
    assert_eq!(s.snapshot(), CrossingSnapshot::default());
    let big = CrossingSnapshot {
        counts: [u64::MAX; COUNTS],
        ext: [u64::MAX; EXT],
        max_bits: f32::MAX.to_bits(),
        frames: u64::MAX,
        phase: [[u64::MAX; 3]; 2],
    };
    for l in [
        ClassReport(&big).to_string(),
        MicroReport(&big).to_string(),
        MicroClassReport(&big).to_string(),
    ] {
        assert!(l.len() < 1900, "{} bytes: {l}", l.len());
    }
    // An empty class has no mean.
    assert!(
        ClassReport(&CrossingSnapshot::default())
            .to_string()
            .contains("0 / 0 / 0 / n/a")
    );
}
