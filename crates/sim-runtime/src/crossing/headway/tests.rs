use core::sync::atomic::AtomicU32;

use super::*;

/// One quantum of the stamp in game seconds (120 / 65536).
const STAMP_S: f64 = 120.0 / 65_536.0;

/// The stamp units of `s` game seconds, rounded down.
fn stamp(s: f64) -> u32 {
    (s / STAMP_S) as u32
}

#[test]
fn bins_split_at_every_edge() {
    assert_eq!(BIN_NAMES.len(), BINS);
    assert_eq!(BIN_EDGES_HALF_S.len(), BINS - 1);
    assert_eq!(bin(0), 0);
    assert_eq!(bin(u32::MAX), BIN_LONG);
    for (i, &e) in BIN_EDGES_HALF_S.iter().enumerate() {
        // The first stamp at or above the edge: d * 240 >= e * 65536.
        let first = u32::try_from((e * STAMP_PER_DT).div_ceil(2 * SECONDS_PER_DT)).unwrap();
        assert_eq!(bin(first), i + 1, "edge {} s: at the edge", e as f64 / 2.0);
        assert_eq!(bin(first - 1), i, "edge {} s: just below", e as f64 / 2.0);
        assert!(seconds(u64::from(first)) >= e as f64 / 2.0);
        assert!(seconds(u64::from(first - 1)) < e as f64 / 2.0);
    }
    // Named values: 1 s = 546.13 stamps, 30 s = 16384 stamps exactly.
    assert_eq!((bin(546), bin(547)), (0, 1));
    assert_eq!((bin(16_383), bin(16_384)), (8, BIN_LONG));
    assert_eq!(bin(stamp(8.0)), 6, "8 s (one car step at Cheetah, 30 fps)");
    assert_eq!(bin(stamp(3.0)), 3);
    assert_eq!(bin(stamp(1.34)), 1, "1.33 s (the target step)");
}

#[test]
fn step_classes_keys_and_quanta() {
    let want = [0, 1, 2, 3, 4, 4, 4, 5, 5];
    for (n, w) in (0u32..).zip(want) {
        assert_eq!(step_class(Some(n)), w, "{n}");
    }
    assert_eq!(step_class(Some(u32::MAX)), 5);
    assert_eq!(step_class(None), 6);
    assert_eq!(STEP_NAMES[step_class(None)], "unknown");
    assert_eq!(key(0, 0, 0), Some(0));
    assert_eq!(key(0, 0, 3), Some(3));
    assert_eq!(key(0, 1, 0), Some(4));
    assert_eq!(key(1, 0, 0), Some(8));
    assert_eq!(key(TABLE_LINKS - 1, 1, 3), Some(TABLE_KEYS - 1));
    assert_eq!(key(TABLE_LINKS, 0, 0), None, "link at the table size");
    assert_eq!(key(5, 2, 0), None, "dir 2");
    assert_eq!(key(5, 0, 4), None, "lane 4");
    assert_eq!(
        key(5, 0, (-1i32) as u32),
        None,
        "lane -1 (sign-extended byte)"
    );
    // 0.0125 dt = 209715.2 quanta, rounded to the nearest.
    assert_eq!(quanta(0.0125), Some(209_715));
    assert_eq!(quanta(0.1), Some(1_677_722));
    assert_eq!(quanta(2.0), Some(1 << 25));
    for bad in [0.0, -0.01, f32::NAN, f32::INFINITY, 256.0] {
        assert_eq!(quanta(bad), None, "{bad}");
    }
}

#[test]
fn the_clock_carries_into_the_high_word_and_marks_unknown() {
    let c = HeadwayClock::new();
    assert_eq!(c.now(), (0, 1));
    c.substep(0.0125);
    c.substep(0.0125);
    // 2 x 209715 quanta >> 8 = 1638 stamps (2.999 s).
    assert_eq!(c.now(), (1638, 3));
    // 255 x 1.0 dt then one more: past 2^32 quanta (256 dt units).
    for _ in 0..255 {
        c.substep(1.0);
    }
    c.substep(1.0);
    let (t, s) = c.now();
    assert_eq!(s, 259);
    // 256 dt units = 2^24 stamps, plus the first 2 x 0.0125.
    assert_eq!(t, (1 << 24) + 1638);
    // Unknown events: an unknown between `then` and `now`, at `then`, and
    // before `then`.
    assert!(!c.unknown_since(5, 259), "none yet");
    c.unknown(0.2);
    let (_, u) = c.now();
    assert_eq!(u, 260);
    assert!(c.unknown_since(259, 260), "between");
    assert!(c.unknown_since(260, 260), "at then");
    c.substep(0.01);
    assert!(c.unknown_since(259, 261));
    assert!(!c.unknown_since(261, 261), "before then");
    // A NaN unknown does not move the time.
    let (t0, _) = c.now();
    c.unknown(f32::NAN);
    assert_eq!(c.now(), (t0, 262));
    c.reset();
    assert_eq!(c.now(), (0, 1));
    assert!(!c.unknown_since(1, 1));
}

static T_RULE: HeadwayTable = HeadwayTable::new();

/// The per-key rule, the bins, the sub-step split, the ordinary class, the
/// same car, the table overflow and the pass-through clock.
#[test]
fn record_per_key_rule_and_substep_split() {
    static ON: AtomicU32 = AtomicU32::new(0);
    static CLOCK: HeadwayClock = HeadwayClock::new();
    static CELLS: HeadwayCells = HeadwayCells::new();
    static STATS: HeadwayStats = HeadwayStats::new();
    let hw = Headway {
        on: &ON,
        clock: &CLOCK,
        table: &T_RULE,
        cells: &CELLS,
        stats: &STATS,
    };
    hw.bind();
    assert!(hw.is_on());
    let (a1, a2, a3) = (0x0100_0000u32, 0x0100_1000u32, 0x0100_2000u32);
    // Sub-step 1 (h = 0.0125 = 1.5 s): car a1 crosses key (7, 1, 2).
    hw.substep(0.0125);
    hw.record(7, 1, 2, a1, 0, false);
    // Walk: 0.0125 dt = 209715 quanta; the stamp is the clock >> 8. After
    // sub-step 1 the clock is 209715 (stamp 819, sequence 2).
    // Sub-steps 2 and 3: car a2 crosses the same key. Clock 629145, stamp
    // 2457, sequence 4: d = 1638 stamps = 2.999 s (bin 2.5-3.5), 2
    // sub-steps.
    hw.substep(0.0125);
    hw.substep(0.0125);
    hw.record(7, 1, 2, a2, 0, false);
    // Sub-step 4 (h = 0.01 = 167772 quanta): car a3 (a run) crosses it.
    // Clock 796917, stamp 3112, sequence 5: d = 655 stamps = 1.199 s (bin
    // 1-1.5), 1 sub-step.
    hw.substep(0.01);
    hw.record(7, 1, 2, a3, 0, true);
    // Another key in the same sub-step: its first crossing, no headway.
    hw.record(8, 1, 2, a1, 0, false);
    // a3 again within 30 s on the same key (d = 820 stamps): the same car,
    // the entry kept as it was.
    hw.substep(0.0125);
    hw.record(7, 1, 2, a3, 0, false);
    // A car in a junction box (flag bit 10) on the same key: counted apart,
    // not keyed (the entry of a3 stays).
    hw.record(7, 1, 2, a2, IN_BOX | 0x10, false);
    // Beyond the table: link at the table size, dir 2, lane 4.
    hw.record(TABLE_LINKS, 0, 0, a1, 0, false);
    hw.record(3, 2, 0, a1, 0, false);
    hw.record(3, 0, 4, a1, 0, false);
    let c = CELLS.take();
    assert_eq!(c[C_CROSSINGS], 9);
    assert_eq!(c[C_FIRST], 2);
    assert_eq!(c[C_SAME], 1);
    assert_eq!(c[C_BOX], 1);
    assert_eq!(c[C_BEYOND], 3);
    assert_eq!(c[C_HEADWAYS], 2);
    let mut bins = [0u32; BINS];
    bins[3] = 1; // 2.999 s: 2.5-3.5
    bins[1] = 1; // 1.199 s: 1-1.5
    assert_eq!(&c[C_BIN..C_BIN + BINS], &bins);
    assert_eq!(c[C_SUM30], 1638 + 655);
    let mut steps = [0u32; STEP_CLASSES];
    steps[2] = 1;
    steps[1] = 1;
    assert_eq!(&c[C_STEP..C_STEP + STEP_CLASSES], &steps);
    // Only a2's crossing is ordinary (a3's is a run).
    assert_eq!((c[C_ORD_N30], c[C_ORD_SUM30]), (1, 1638));
    assert_eq!(c[C_KNOWN], 5);
}

static T_UNKNOWN: HeadwayTable = HeadwayTable::new();

#[test]
fn step_classes_zero_to_seven_and_unknown_frames() {
    static ON: AtomicU32 = AtomicU32::new(0);
    static CLOCK: HeadwayClock = HeadwayClock::new();
    static CELLS: HeadwayCells = HeadwayCells::new();
    static STATS: HeadwayStats = HeadwayStats::new();
    let hw = Headway {
        on: &ON,
        clock: &CLOCK,
        table: &T_UNKNOWN,
        cells: &CELLS,
        stats: &STATS,
    };
    hw.bind();
    let (a1, a2, a3) = (0x0100_0000u32, 0x0100_1000u32, 0x0100_2000u32);
    hw.substep(0.001);
    // Two cars in one sub-step: 0 sub-steps, 0 s.
    hw.record(9, 0, 0, a1, 0, false);
    hw.record(9, 0, 0, a2, 0, false);
    // Five sub-steps of 0.001 (0.12 s each): class 4-6, 0.6 s.
    for _ in 0..5 {
        hw.substep(0.001);
    }
    hw.record(9, 0, 0, a3, 0, false);
    // Nine more: class 7+, 1.08 s.
    for _ in 0..9 {
        hw.substep(0.001);
    }
    hw.record(9, 0, 0, a1, 0, false);
    let c = CELLS.take();
    assert_eq!(c[C_HEADWAYS], 3);
    assert_eq!((c[C_BIN], c[C_BIN + 1]), (2, 1), "0 and 0.6 s; 1.08 s");
    let mut steps = [0u32; STEP_CLASSES];
    steps[0] = 1;
    steps[4] = 1;
    steps[5] = 1;
    assert_eq!(&c[C_STEP..C_STEP + STEP_CLASSES], &steps);
    // Walk (0.001 dt = 16777 quanta): the first sub-step gives stamp 65
    // (sequence 2) for a1 and a2 (d 0, 0 sub-steps); five more give stamp
    // 393 (sequence 7) for a3 (d 328 = 0.601 s, 5 sub-steps); nine more
    // give stamp 983 (sequence 16) for a1 (d 590 = 1.080 s, 9 sub-steps).
    //
    // A pass-through of one engine step is a known sub-step; one of dt
    // 0.15 (the engine's own loop) and an extra piece are unknown and
    // advance the time; dt at the engine floor, 0 and negative do nothing;
    // NaN is unknown and does not advance.
    // pass 0.02 (335544 quanta): stamp 2293, seq 17; a2: d 1310 = 2.40 s,
    // 1 sub-step.
    hw.pass(0.02);
    hw.record(9, 0, 0, a2, 0, false);
    // pass 0.15 (2516583 quanta): stamp 12124, seq 18 = the unknown; a3:
    // d 9831 = 18.0 s (13-30), unknown (the dt 0.15 frame lies between).
    hw.pass(0.15);
    hw.record(9, 0, 0, a3, 0, false);
    // pass 0.02: stamp 13434, seq 19; a1: d 1310, unknown (the earlier
    // crossing was stamped in the unknown frame).
    hw.pass(0.02);
    hw.record(9, 0, 0, a1, 0, false);
    // pass 0.02: seq 20; a2: d 1311, known again: 1 sub-step.
    hw.pass(0.02);
    hw.record(9, 0, 0, a2, 0, false);
    // An extra piece (2048 quanta, seq 21 = the unknown), then a sub-step
    // of 0.0125 (seq 22); a3: d about 827 stamps = 1.51 s, unknown.
    hw.extra(crate::car_step::EXTRA_STEP);
    hw.substep(0.0125);
    hw.record(9, 0, 0, a3, 0, false);
    let (t, s) = CLOCK.now();
    for dt in [crate::car_step::ENGINE_MIN_STEP, 1e-6, 0.0, -0.02] {
        hw.pass(dt);
    }
    assert_eq!(CLOCK.now(), (t, s), "no sub-step: nothing");
    hw.pass(f32::NAN);
    assert_eq!(CLOCK.now(), (t, s + 1), "NaN: unknown, no time");
    let c = CELLS.take();
    assert_eq!(c[C_HEADWAYS], 5);
    let mut steps = [0u32; STEP_CLASSES];
    steps[1] = 2;
    steps[6] = 3;
    assert_eq!(&c[C_STEP..C_STEP + STEP_CLASSES], &steps);
    let mut bins = [0u32; BINS];
    bins[2] = 4;
    bins[8] = 1;
    assert_eq!(&c[C_BIN..C_BIN + BINS], &bins);
    // Known: three passes of 0.02 and the 0.0125 sub-step; unknown: dt
    // 0.15 and NaN; one extra piece.
    assert_eq!((c[C_KNOWN], c[C_UNKNOWN], c[C_EXTRA]), (4, 2, 1));
    // 30 s and more (three passes of 0.1 = 36 s; the same agent a3, but
    // after 30 s it is a headway): counted in the last bin, no sub-step
    // class, not in the sums.
    hw.pass(0.1);
    hw.pass(0.1);
    hw.pass(0.1);
    hw.record(9, 0, 0, a3, 0, false);
    let c = CELLS.take();
    assert_eq!((c[C_HEADWAYS], c[C_BIN + BIN_LONG]), (1, 1), "36 s");
    assert_eq!(c[C_SUM30] + c[C_ORD_N30] + c[C_ORD_SUM30], 0);
    assert!(c[C_STEP..C_STEP + STEP_CLASSES].iter().all(|&n| n == 0));
}

static T_FOLD: HeadwayTable = HeadwayTable::new();

#[test]
fn fold_hour_delta_bind_and_unbind() {
    static ON: AtomicU32 = AtomicU32::new(0);
    static CLOCK: HeadwayClock = HeadwayClock::new();
    static CELLS: HeadwayCells = HeadwayCells::new();
    static STATS: HeadwayStats = HeadwayStats::new();
    let hw = Headway {
        on: &ON,
        clock: &CLOCK,
        table: &T_FOLD,
        cells: &CELLS,
        stats: &STATS,
    };
    hw.bind();
    // Hour 1: 3 frames, each one sub-step of 0.0125 and one crossing of
    // key (1, 0, 0) by alternating cars: the first, then two headways of
    // 1 sub-step and 819 stamps (1.4996 s: bin 1-1.5; the stamps run 819,
    // 1638, 2457).
    for i in 0..3u32 {
        hw.substep(0.0125);
        hw.record(1, 0, 0, 0x0200_0000 + (i & 1) * 0x100, 0, false);
        hw.end_frame();
    }
    let h1 = STATS.snapshot();
    assert_eq!(h1.frames, 3);
    assert_eq!(h1.get(C_CROSSINGS), 3);
    assert_eq!((h1.get(C_FIRST), h1.get(C_HEADWAYS)), (1, 2));
    assert_eq!(h1.get(C_BIN + 1), 2);
    assert_eq!(h1.get(C_STEP + 1), 2);
    assert_eq!(h1.below30(), 2);
    assert_eq!(h1.get(C_SUM30), 2 * 819);
    // Hour 2: one more frame: the delta holds only it.
    hw.substep(0.0125);
    hw.record(1, 0, 0, 0x0200_0100, 0, false);
    hw.end_frame();
    let h2 = STATS.snapshot();
    let d = h2.since(&h1);
    assert_eq!(d.frames, 1);
    assert_eq!((d.get(C_CROSSINGS), d.get(C_HEADWAYS)), (1, 1));
    assert_eq!(d.get(C_KNOWN), 1);
    assert_eq!(d.since(&h2), HeadwaySnapshot::default(), "saturating");
    // Unbind clears the table, the clock and the cells, not the totals.
    assert_eq!(T_FOLD.used(), 1);
    hw.substep(0.0125);
    hw.unbind();
    assert!(!hw.is_on());
    assert_eq!(T_FOLD.used(), 0);
    assert_eq!(CLOCK.now(), (0, 1));
    assert_eq!(CELLS.take(), [0; super::CELLS]);
    assert_eq!(STATS.snapshot(), h2);
    // Bind clears the totals too.
    hw.bind();
    assert_eq!(STATS.snapshot(), HeadwaySnapshot::default());
}

#[test]
fn lines_verbatim_and_under_the_limit() {
    let mut s = HeadwaySnapshot {
        frames: 108_000,
        ..HeadwaySnapshot::default()
    };
    for (i, v) in [
        (C_CROSSINGS, 5000),
        (C_FIRST, 300),
        (C_SAME, 2),
        (C_BEYOND, 1),
        (C_BOX, 7),
        (C_HEADWAYS, 4697),
        (C_KNOWN, 648_000),
        (C_UNKNOWN, 3),
        (C_EXTRA, 0),
    ] {
        s.cells[i] = v;
    }
    let bins = [10u64, 200, 900, 800, 700, 600, 500, 400, 300, 287];
    for (b, v) in bins.iter().enumerate() {
        s.cells[C_BIN + b] = *v;
    }
    // 4410 headways below 30 s with a mean of 6 s: 6 / (120 / 65536) =
    // 3276.8 stamps each.
    s.cells[C_SUM30] = 4410 * 32_768 / 10;
    let steps = [5u64, 1000, 900, 800, 700, 600, 405];
    for (b, v) in steps.iter().enumerate() {
        s.cells[C_STEP + b] = *v;
    }
    s.cells[C_ORD_N30] = 4000;
    s.cells[C_ORD_SUM30] = 4000 * 2 * 32_768 / 10;
    assert_eq!(
        HeadwayLine(&s).to_string(),
        "frames 108000; clock: known sub-steps 648000, unknown frames 3, extra pieces 0; crossings 5000: in a box 7 (not keyed), beyond the table 1, first 300, same car 2, headways 4697; headway (game s) <1 10, 1-1.5 200, 1.5-2.5 900, 2.5-3.5 800, 3.5-5 700, 5-7 600, 7-9 500, 9-13 400, 13-30 300, >=30 287; below 30 s: 4410, mean 6.000 s; by car sub-steps between (below 30 s): 0 5, 1 1000, 2 900, 3 800, 4-6 700, 7+ 600, unknown 405; ordinary (not runs) below 30 s: 4000, mean 12.000 s"
    );
    let empty = HeadwaySnapshot::default();
    let e = HeadwayLine(&empty).to_string();
    assert!(e.contains("below 30 s: 0, mean n/a;"), "{e}");
    assert!(
        e.ends_with("ordinary (not runs) below 30 s: 0, mean n/a"),
        "{e}"
    );
    // Every counter at u64::MAX (the below-30 count saturates in the sum).
    let big = HeadwaySnapshot {
        cells: [u64::MAX; super::CELLS],
        frames: u64::MAX,
    };
    let line = format!(
        "crossing headway hour (game min {} -> {}): {}",
        u32::MAX,
        u32::MAX,
        HeadwayLine(&big)
    );
    assert!(line.len() < 2048, "{}", line.len());
    let line = format!(
        "crossing headway (kill switch): whole run; {}",
        HeadwayLine(&big)
    );
    assert!(line.len() < 2048, "{}", line.len());
    let install = InstallLine.to_string();
    assert!(install.len() < 2048, "{}", install.len());
    assert!(install.starts_with(
        "crossing headway: count / time only (changes nothing); key (link, dir, lane)"
    ));
    assert!(install.contains("bins (game s) <1, 1-1.5, 1.5-2.5, 2.5-3.5, 3.5-5, 5-7, 7-9, 9-13, 13-30, >=30 (>=30 is not a queue discharge)"));
    assert!(install.contains("(0, 1, 2, 3, 4-6, 7+, unknown)"));
    assert!(install.ends_with("cleared at arm and at drain"));
}

#[test]
fn wide_bins_and_classes_of_item_5() {
    assert_eq!(WIDE_NAMES.len(), WIDE_BINS);
    // 30 s = 16384 stamps; 45 s = 24576; 60 s = 32768; 90 s = 49152;
    // 120 s = 65536.
    for (d, w) in [
        (16_384u32, 0usize),
        (24_575, 0),
        (24_576, 1),
        (32_767, 1),
        (32_768, 2),
        (49_151, 2),
        (49_152, 3),
        (65_535, 3),
        (65_536, 4),
        (u32::MAX, 4),
    ] {
        assert_eq!(wide_bin(d), w, "{d}");
    }
    assert_eq!(WIDE_LIMIT, 65_536);
    for k in 0..=15u32 {
        assert_eq!(wstep_class(Some(k)), k as usize);
    }
    assert_eq!(wstep_class(Some(16)), 16);
    assert_eq!(wstep_class(Some(u32::MAX)), 16);
    assert_eq!(wstep_class(None), 17);
    assert_eq!(WSTEP_NAMES[16], "16+");
    assert_eq!(WSTEP_NAMES[17], "unknown");
}

static T_WIDE: HeadwayTable = HeadwayTable::new();

#[test]
fn wide_window_and_the_stood_split() {
    static ON: AtomicU32 = AtomicU32::new(0);
    static CLOCK: HeadwayClock = HeadwayClock::new();
    static CELLS: HeadwayCells = HeadwayCells::new();
    static STATS: HeadwayStats = HeadwayStats::new();
    let hw = Headway {
        on: &ON,
        clock: &CLOCK,
        table: &T_WIDE,
        cells: &CELLS,
        stats: &STATS,
    };
    hw.bind();
    let (a1, a2, a3, a4) = (
        0x0100_0000u32,
        0x0100_1000u32,
        0x0100_2000u32,
        0x0100_3000u32,
    );
    // Coarse steps of 0.0666 dt (8 s): the first crossing, then a second
    // after 2 steps (16 s; the follower stood), a third after 3 more (24 s;
    // kept moving), a fourth after 7 (56 s; unknown), then one after 16
    // (128 s).
    let h = 0.066_666f32;
    let stood = |v: Option<bool>| move |_p: u32, _n: u32| v;
    hw.substep(h);
    hw.record_with(3, 0, 1, a1, 0, false, &stood(None));
    for _ in 0..2 {
        hw.substep(h);
    }
    hw.record_with(3, 0, 1, a2, 0, false, &stood(Some(true)));
    for _ in 0..3 {
        hw.substep(h);
    }
    hw.record_with(3, 0, 1, a3, 0, false, &stood(Some(false)));
    for _ in 0..7 {
        hw.substep(h);
    }
    hw.record_with(3, 0, 1, a4, 0, false, &stood(None));
    for _ in 0..16 {
        hw.substep(h);
    }
    hw.record_with(3, 0, 1, a1, 0, false, &stood(Some(true)));
    let c = |i| CELLS.get(i);
    assert_eq!(c(C_HEADWAYS), 4);
    assert_eq!(c(C_WSTEP + 2), 1, "16 s, 2 sub-steps");
    assert_eq!(c(C_WSTEP + 3), 1, "24 s, 3 sub-steps");
    assert_eq!(c(C_WSTEP + 7), 1, "56 s, 7 sub-steps");
    assert_eq!(
        (0..WSTEP_CLASSES).map(|k| c(C_WSTEP + k)).sum::<u32>(),
        3,
        "128 s is outside"
    );
    assert_eq!(c(C_WIDE + 1), 1, "56 s: 45-60");
    assert_eq!(c(C_WIDE + 4), 1, "128 s: >=120");
    assert_eq!(c(C_BIN + BIN_LONG), 2);
    assert_eq!(c(C_STOOD_N), 1);
    assert_eq!(c(C_STOOD_N + 1), 1);
    assert_eq!(c(C_STOOD_N + 2), 1);
    assert_eq!(c(C_STOOD_STEP + 2), 1, "stood, 2 sub-steps");
    assert_eq!(c(C_STOOD_STEP + WSTEP_CLASSES + 3), 1, "kept moving, 3");
    assert!(
        c(C_STOOD_SUM) > 8_000 && c(C_STOOD_SUM) < 9_000,
        "about 16 s"
    );
    // The closure sees the previous crossing's sequence and now.
    let seen = core::cell::Cell::new((0u32, 0u32));
    hw.substep(h);
    hw.record_with(3, 0, 1, a2, 0, false, &|p, n| {
        seen.set((p, n));
        None
    });
    let (p, n) = seen.get();
    assert_eq!(n.wrapping_sub(p), 1);
    // The existing fields are unchanged by the new ones.
    assert_eq!(c(C_STEP + 2) + c(C_STEP + 3), 2);
    // The lines fit.
    let big = HeadwaySnapshot {
        cells: [u64::MAX; super::CELLS],
        frames: u64::MAX,
    };
    for (what, l) in [
        ("wide", format!("{}", WideLine(&big))),
        ("stood", format!("{}", StoodLine(&big))),
    ] {
        assert!(l.len() < 1_900, "{what}: {} bytes", l.len());
    }
    let z = format!("{}", WideLine(&HeadwaySnapshot::default()));
    assert!(z.starts_with("headways at or above 30 s (game s): 30-45 0, 45-60 0, 60-90 0, 90-120 0, >=120 0; below 120 s: 0, by car sub-steps between: 0 0, 1 0,"), "{z}");
    assert!(z.ends_with("15 0, 16+ 0, unknown 0"), "{z}");
    let z = format!("{}", StoodLine(&HeadwaySnapshot::default()));
    assert!(z.ends_with("; unknown 0, mean n/a"), "{z}");
    hw.unbind();
}

static T_FRAME1: HeadwayTable = HeadwayTable::new();

/// The frame clock on one car step per frame: every count and sum repeats
/// the sub-step stamp (the frames are the sub-steps).
#[test]
fn the_frame_clock_repeats_the_substep_stamp_on_one_step_per_frame() {
    static ON: AtomicU32 = AtomicU32::new(0);
    static CLOCK: HeadwayClock = HeadwayClock::new();
    static CELLS: HeadwayCells = HeadwayCells::new();
    static STATS: HeadwayStats = HeadwayStats::new();
    let hw = Headway {
        on: &ON,
        clock: &CLOCK,
        table: &T_FRAME1,
        cells: &CELLS,
        stats: &STATS,
    };
    hw.bind();
    assert_eq!(CLOCK.frame(), (0, 0));
    // One sub-step of 1/15 dt (8 s) per frame. Key (3, 0, 1) is crossed in
    // frames 1, 2, 4, 7 and 11: headways of 1, 2, 3 and 4 frames (8, 16,
    // 24 and 32 s); the third crossing is a run.
    let h = 1.0f32 / 15.0;
    let mut car = 0x0300_0000u32;
    for frame in 1..=11u32 {
        hw.substep(h);
        if [1, 2, 4, 7, 11].contains(&frame) {
            car += 0x100;
            hw.record(3, 0, 1, car, 0, frame == 4);
        }
        hw.end_frame();
        assert_eq!(CLOCK.frame(), (CLOCK.now().0, frame));
    }
    let s = STATS.snapshot();
    assert_eq!((s.get(C_FIRST), s.get(C_HEADWAYS)), (1, 4));
    assert_eq!(s.below30(), 3);
    assert_eq!(s.get(C_FR_N30), s.below30());
    assert_eq!(s.get(C_FR_SUM30), s.get(C_SUM30), "a constant step");
    assert_eq!(
        (s.get(C_FR_ORD_N30), s.get(C_FR_ORD_SUM30)),
        (s.get(C_ORD_N30), s.get(C_ORD_SUM30))
    );
    assert_eq!(s.get(C_ORD_N30), 2);
    for k in 0..WIDE_BINS {
        assert_eq!(s.get(C_FR_WIDE + k), s.get(C_WIDE + k), "wide bin {k}");
    }
    assert_eq!(s.get(C_FR_WIDE), 1, "32 s");
    for k in 0..FSTEP_CLASSES {
        let want = u64::from((1..=4).contains(&k));
        assert_eq!(s.get(C_FR_STEP + k), want, "frames between {k}");
        assert_eq!(s.get(C_WSTEP + k), want, "sub-steps between {k}");
    }
    hw.unbind();
    assert_eq!(CLOCK.frame(), (0, 0), "unbind resets the frame clock");
}

static T_FRAME6: HeadwayTable = HeadwayTable::new();

/// The frame clock on six car sub-steps per frame: each crossing takes the
/// stamp of the start of its frame, as a one-step run would stamp it.
#[test]
fn the_frame_clock_stamps_a_fine_run_as_a_one_step_run_would() {
    static ON: AtomicU32 = AtomicU32::new(0);
    static CLOCK: HeadwayClock = HeadwayClock::new();
    static CELLS: HeadwayCells = HeadwayCells::new();
    static STATS: HeadwayStats = HeadwayStats::new();
    let hw = Headway {
        on: &ON,
        clock: &CLOCK,
        table: &T_FRAME6,
        cells: &CELLS,
        stats: &STATS,
    };
    hw.bind();
    // (frame, sub-step 1..=6, key link, agent). A sub-step is 0.0125 dt
    // (1.5 s), a frame 9 s.
    let events: [(u32, u32, u32, u32); 9] = [
        // Key 1: A first; B 9 sub-steps later (13.5 s; 2 frames = 18 s);
        // C 4 sub-steps later in the same frame (6 s; 0 frames); D 13
        // sub-steps later (19.5 s; 3 frames = 27 s); E 24 sub-steps later
        // (36 s; 4 frames = 36 s).
        (1, 5, 1, 0x0400_0100),
        (3, 2, 1, 0x0400_0200),
        (3, 6, 1, 0x0400_0300),
        (6, 1, 1, 0x0400_0400),
        (10, 1, 1, 0x0400_0500),
        // Key 2: 19 sub-steps (28.5 s: below 30 s on the sub-step stamp)
        // but 4 frames (36 s on the frame clock).
        (20, 6, 2, 0x0400_0600),
        (24, 1, 2, 0x0400_0700),
        // Key 3: 23 sub-steps (34.5 s) but 3 frames (27 s).
        (30, 1, 3, 0x0400_0800),
        (33, 6, 3, 0x0400_0900),
    ];
    for frame in 1..=33u32 {
        for sub in 1..=6u32 {
            hw.substep(0.0125);
            for &(f, s, link, agent) in &events {
                if f == frame && s == sub {
                    hw.record(link, 0, 0, agent, 0, false);
                }
            }
        }
        hw.end_frame();
    }
    let s = STATS.snapshot();
    assert_eq!((s.get(C_FIRST), s.get(C_HEADWAYS)), (3, 6));
    // The sub-step stamp: B, C, D and the key-2 headway are below 30 s.
    assert_eq!(s.below30(), 4);
    assert_eq!(s.get(C_WIDE), 2, "E and the key-3 headway at 30-45 s");
    // The frame clock: B, C, D and the key-3 headway are below 30 s.
    assert_eq!(s.get(C_FR_N30), 4);
    assert_eq!(s.get(C_FR_ORD_N30), 4);
    assert_eq!(s.get(C_FR_WIDE), 2, "E and the key-2 headway at 30-45 s");
    // The stamp at the start of frame `f`: 6 sub-steps of 209715 quanta
    // per frame, >> 8.
    let fs = |f: u64| (6 * 209_715 * (f - 1)) >> 8;
    let want = (fs(3) - fs(1)) + (fs(6) - fs(3)) + (fs(33) - fs(30));
    assert_eq!(s.get(C_FR_SUM30), want, "18 s + 0 s + 27 s + 27 s");
    assert_eq!(s.get(C_FR_ORD_SUM30), want);
    let classes: [u64; 5] = [1, 0, 1, 2, 2];
    for k in 0..FSTEP_CLASSES {
        let w = classes.get(k).copied().unwrap_or(0);
        assert_eq!(s.get(C_FR_STEP + k), w, "frames between {k}");
    }
    assert_eq!(fstep_class(15), 15);
    assert_eq!(fstep_class(16), FSTEP_CLASSES - 1);
    assert_eq!(fstep_class(u32::MAX), FSTEP_CLASSES - 1);
    assert_eq!(FSTEP_NAMES[fstep_class(99)], "16+");
    // The line: verbatim at zero, and it fits with every counter at the
    // maximum.
    let z = format!("{}", FrameLine(&HeadwaySnapshot::default()));
    assert_eq!(
        z,
        "each crossing stamped with the start of its frame; headways 0; below 30 s: 0, mean n/a; ordinary (not runs) below 30 s: 0, mean n/a; at or above 30 s (game s): 30-45 0, 45-60 0, 60-90 0, 90-120 0, >=120 0; below 120 s by frames between: 0 0, 1 0, 2 0, 3 0, 4 0, 5 0, 6 0, 7 0, 8 0, 9 0, 10 0, 11 0, 12 0, 13 0, 14 0, 15 0, 16+ 0"
    );
    let l = format!("{}", FrameLine(&s));
    assert!(l.contains("headways 6; below 30 s: 4, mean 18.0"), "{l}");
    assert!(
        l.ends_with("by frames between: 0 1, 1 0, 2 1, 3 2, 4 2, 5 0, 6 0, 7 0, 8 0, 9 0, 10 0, 11 0, 12 0, 13 0, 14 0, 15 0, 16+ 0"),
        "{l}"
    );
    let big = HeadwaySnapshot {
        cells: [u64::MAX; super::CELLS],
        frames: u64::MAX,
    };
    let l = format!("{}", FrameLine(&big));
    assert!(l.len() < 1_900, "{} bytes", l.len());
    let l = format!("{}", ApproachLine(&big));
    assert!(l.len() < 1_900, "{} bytes", l.len());
    hw.unbind();
}

/// §36.51: the approach's headway joins every lane of a link direction;
/// the keyed headways are split by lane index.
#[test]
fn the_approach_joins_the_lanes_of_a_link_direction() {
    static ON: AtomicU32 = AtomicU32::new(0);
    static CLOCK: HeadwayClock = HeadwayClock::new();
    static T_APPROACH: HeadwayTable = HeadwayTable::new();
    static CELLS: HeadwayCells = HeadwayCells::new();
    static STATS: HeadwayStats = HeadwayStats::new();
    let hw = Headway {
        on: &ON,
        clock: &CLOCK,
        table: &T_APPROACH,
        cells: &CELLS,
        stats: &STATS,
    };
    hw.bind();
    // One sub-step of 0.0125 dt per frame (819 stamps = 1.5 s).
    let frame = |n: u32| {
        for _ in 0..n {
            hw.substep(0.0125);
            hw.end_frame();
        }
    };
    frame(1);
    // Link 5, direction 1: car 1 on lane 0, then car 2 on lane 1 two
    // frames later, then car 3 on lane 0 two frames after that.
    hw.record(5, 1, 0, 0x1000, 0, false);
    frame(2);
    hw.record(5, 1, 1, 0x2000, 0, false);
    frame(2);
    hw.record(5, 1, 0, 0x3000, 0, false);
    // The same car again on the other lane within 30 s: not an approach
    // headway (its lane key 1 has car 2 before it: a keyed headway).
    frame(1);
    hw.record(5, 1, 1, 0x3000, 0, false);
    // The other direction is another approach: a first crossing.
    hw.record(5, 0, 0, 0x4000, 0, false);
    hw.end_frame();
    let s = STATS.snapshot();
    // Keyed: lane 0 has one headway (car 3 after car 1, four frames), lane
    // 1 one (car 3 after car 2, three frames).
    assert_eq!(s.get(C_HEADWAYS), 2);
    assert_eq!(s.get(C_LANE_X), 1);
    assert_eq!(s.get(C_LANE_X + 1), 1);
    assert_eq!(s.get(C_LANE_N30), 1);
    assert_eq!(s.get(C_LANE_N30 + 1), 1);
    assert_eq!(s.get(C_FR_STEP + 4), 1);
    assert_eq!(s.get(C_FR_STEP + 3), 1);
    // The approach: car 2 after car 1 and car 3 after car 2, two frames
    // each; car 3 again is the same car.
    assert_eq!(s.get(C_AP_HEADWAYS), 2);
    assert_eq!(s.get(C_AP_N30), 2);
    assert_eq!(s.get(C_AP_STEP + 2), 2);
    assert_eq!(s.get(C_AP_SUM30), 4 * 819);
    assert_eq!(s.get(C_AP_SAME), 1);
    for i in 0..WIDE_BINS {
        assert_eq!(s.get(C_AP_WIDE + i), 0);
    }
    let z = format!("{}", ApproachLine(&HeadwaySnapshot::default()));
    assert_eq!(
        z,
        "every lane of a link direction together, each crossing stamped with the start of its frame; headways 0; below 30 s: 0, mean n/a; at or above 30 s (game s): 30-45 0, 45-60 0, 60-90 0, 90-120 0, >=120 0; below 120 s by frames between: 0 0, 1 0, 2 0, 3 0, 4 0, 5 0, 6 0, 7 0, 8 0, 9 0, 10 0, 11 0, 12 0, 13 0, 14 0, 15 0, 16+ 0; the same car again (not counted) 0; per lane key by lane index, headways / below 30 s: 0 0 / 0, 1 0 / 0, 2 0 / 0, 3 0 / 0"
    );
    let l = format!("{}", ApproachLine(&s));
    assert!(l.contains("headways 2; below 30 s: 2, mean 2.999 s"), "{l}");
    assert!(l.ends_with("0 1 / 1, 1 1 / 1, 2 0 / 0, 3 0 / 0"), "{l}");
    hw.unbind();
}
