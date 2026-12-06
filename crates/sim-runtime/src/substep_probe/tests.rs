//! Host tests of the §36.32 instruments.

use super::*;
use crate::memory::SparseMemory;

const VEH: u32 = 0x0100_0000;
const LINKS_AT: u32 = 0x0200_0000;
const BOXES_AT: u32 = 0x0300_0000;
const E1: u32 = 0x0400_0000;
const E2: u32 = 0x0500_0000;

fn f(x: f32) -> u32 {
    x.to_bits()
}

/// A vehicle with 4 links and 2 boxes; link 2 dir 1 has `e1`, box 1 dir 0
/// has `e2`.
fn world(e1: &[[u32; 5]], e2: &[[u32; 5]]) -> SparseMemory {
    let mut m = SparseMemory::new();
    m.map_zeroed(VEH, 0x240);
    m.poke(VEH + 0x110, LINKS_AT);
    m.poke(VEH + 0x114, LINKS_AT + 4 * 0x38);
    m.poke(VEH + 0x22c, BOXES_AT);
    m.poke(VEH + 0x230, BOXES_AT + 2 * 0x40);
    m.map_zeroed(LINKS_AT, 4 * 0x38);
    m.map_zeroed(BOXES_AT, 2 * 0x40);
    let n1 = u32::try_from(e1.len()).unwrap();
    let n2 = u32::try_from(e2.len()).unwrap();
    m.poke(LINKS_AT + 2 * 0x38 + 0x28, E1);
    m.poke(LINKS_AT + 2 * 0x38 + 0x2c, E1 + 20 * n1);
    m.poke(BOXES_AT + 0x40, E2);
    m.poke(BOXES_AT + 0x44, E2 + 20 * n2);
    m.map_zeroed(E1, 20 * e1.len().max(1));
    m.map_zeroed(E2, 20 * e2.len().max(1));
    for (i, e) in (0u32..).zip(e1) {
        m.poke_slice(E1 + 20 * i, e);
    }
    for (i, e) in (0u32..).zip(e2) {
        m.poke_slice(E2 + 20 * i, e);
    }
    m
}

const V1: u32 = LINKS_AT + 2 * 0x38 + 0x28;
const V2: u32 = BOXES_AT + 0x40;

#[test]
fn census_counts_live_moved_and_removed_entries() {
    let a = f(1.0);
    let b = f(2.0);
    // Three live (one moved), one removed (moved bits, not counted).
    let m = world(
        &[
            [a, a, 0, 0, 7],
            [a, b, 0, 0, 8],
            [b, b, 0, 0, 0],
            [a, b, 0, 0, u32::MAX],
        ],
        &[],
    );
    let c = census_vector(&m, &LINKS, VEH, 2, 1, V1).unwrap();
    assert_eq!((c.live, c.moved, c.changed), (3, 1, 1));
    assert_eq!((c.begin, c.end), (E1, E1 + 4 * 20));
    // Empty box vector: nothing live, nothing refused.
    assert_eq!(
        census_vector(&m, &BOXES, VEH, 1, 0, V2),
        Ok(VecCount {
            begin: E2,
            end: E2,
            ..VecCount::default()
        })
    );
    // `-0.0` vs `+0.0` differ bitwise: a move by the census's rule.
    let m = world(&[[f(0.0), f(-0.0), 0, 0, 1]], &[]);
    let c = census_vector(&m, &LINKS, VEH, 2, 1, V1).unwrap();
    assert_eq!((c.live, c.moved), (1, 1));
    // A lane change alone (+0xc != +8): changed, not moved.
    let m = world(&[[a, a, f(1.0), f(2.0), 1], [a, a, 0, 0, 2]], &[]);
    let c = census_vector(&m, &LINKS, VEH, 2, 1, V1).unwrap();
    assert_eq!((c.live, c.moved, c.changed), (2, 0, 1));
    // More entries than one chunk (70 = 32 + 32 + 6), every 7th moved.
    let big: Vec<[u32; 5]> = (0..70u32)
        .map(|i| [a, if i % 7 == 0 { b } else { a }, 0, 0, i])
        .collect();
    let m = world(&big, &[]);
    let c = census_vector(&m, &LINKS, VEH, 2, 1, V1).unwrap();
    assert_eq!((c.live, c.moved, c.changed), (70, 10, 10));
}

#[test]
fn census_refuses_a_foreign_shape_or_an_unreadable_vector() {
    let a = f(1.0);
    let m = world(&[[a, a, 0, 0, 1]], &[[a, a, 0, 0, 2]]);
    // The vector argument is not this link's direction vector.
    for (link, dir, vec) in [
        (1, 1, V1),            // another link
        (2, 0, V1),            // another direction
        (2, 1, V1 + 4),        // not the vector object
        (2, 2, V1 + 0x10),     // dir > 1
        (4, 1, V1 + 2 * 0x38), // link == count
        (u32::MAX, 1, V1),
    ] {
        assert_eq!(
            census_vector(&m, &LINKS, VEH, link, dir, vec),
            Err(Refusal::Shape),
            "{link} {dir} {vec:#x}"
        );
    }
    // Box layout on the link vector and vice versa.
    assert_eq!(
        census_vector(&m, &BOXES, VEH, 2, 1, V1),
        Err(Refusal::Shape)
    );
    // Unreadable vehicle, unreadable entries.
    assert_eq!(
        census_vector(&m, &LINKS, 0x0900_0000, 2, 1, V1),
        Err(Refusal::Read)
    );
    let mut m2 = world(&[[a, a, 0, 0, 1]], &[]);
    m2.poke(V1 + 4, E1 + 20 * 3); // end beyond the mapped entries
    assert_eq!(
        census_vector(&m2, &LINKS, VEH, 2, 1, V1),
        Err(Refusal::Read)
    );
    // A size that is not a multiple of 20, end < begin, too long.
    let mut m3 = world(&[[a, a, 0, 0, 1]], &[]);
    m3.poke(V1 + 4, E1 + 19);
    assert_eq!(
        census_vector(&m3, &LINKS, VEH, 2, 1, V1),
        Err(Refusal::Shape)
    );
    m3.poke(V1 + 4, E1 - 20);
    assert_eq!(
        census_vector(&m3, &LINKS, VEH, 2, 1, V1),
        Err(Refusal::Shape)
    );
    m3.poke(V1 + 4, E1 + 20 * (MAX_ENTRIES + 1));
    assert_eq!(
        census_vector(&m3, &LINKS, VEH, 2, 1, V1),
        Err(Refusal::Shape)
    );
    // A container with end < begin.
    let mut m4 = world(&[[a, a, 0, 0, 1]], &[]);
    m4.poke(VEH + 0x114, LINKS_AT - 0x38);
    assert_eq!(
        census_vector(&m4, &LINKS, VEH, 2, 1, V1),
        Err(Refusal::Shape)
    );
}

#[test]
fn buckets_follow_the_piece_and_the_pass_rules() {
    assert_eq!(Bucket::of_piece(0), Bucket::First);
    assert_eq!(Bucket::of_piece(1), Bucket::Later);
    assert_eq!(Bucket::of_piece(31), Bucket::Later);
    assert_eq!(Bucket::of_pass(0.0667), Bucket::First);
    assert_eq!(Bucket::of_pass(0.1), Bucket::First);
    assert_eq!(Bucket::of_pass(0.100_001), Bucket::Unknown);
    assert_eq!(Bucket::of_pass(0.25), Bucket::Unknown);
    assert_eq!(Bucket::of_pass(0.0), Bucket::Unknown);
    assert_eq!(Bucket::of_pass(f32::NAN), Bucket::Unknown);
    for (v, b) in [
        (0, Some(Bucket::First)),
        (1, Some(Bucket::Later)),
        (2, Some(Bucket::Unknown)),
        (3, None),
        (4, None),
        (u32::MAX, None),
    ] {
        assert_eq!(Bucket::counted(v), b);
    }
    // The frame counts: three pieces = 1 first + 2 later; a pass of 0.25
    // = 3 engine steps in unknown; a pass of 0.05 = 1 first.
    let mut p = ProbeFrame::new(FLAG_FROZEN);
    assert_eq!(p.begin_piece(), Bucket::First);
    assert_eq!(p.begin_piece(), Bucket::Later);
    assert_eq!(p.begin_piece(), Bucket::Later);
    assert_eq!(p.substeps, [1, 2, 0]);
    let mut q = ProbeFrame::new(FLAG_FROZEN);
    assert_eq!(q.begin_pass(0.25), Bucket::Unknown);
    assert_eq!(q.substeps, [0, 0, 3]);
    let mut r = ProbeFrame::new(FLAG_FROZEN);
    assert_eq!(r.begin_pass(0.05), Bucket::First);
    assert_eq!(r.substeps, [1, 0, 0]);
}

/// The two-sub-step rule: a direction still in the previous sub-step of
/// the same frame and in this one; the table swap; links beyond the table.
#[test]
fn still_twice_needs_two_sub_steps_in_a_row() {
    let cells = CensusCells::new();
    let t = StillTable::new();
    let still = Ok(VecCount {
        live: 4,
        ..VecCount::default()
    });
    let moving = Ok(VecCount {
        live: 4,
        moved: 1,
        ..VecCount::default()
    });
    let g = |c: &CensusFrame, b, x| c.get(0, b, x);
    // Sub-step 1 (first): link 5 dir 0 still, link 6 dir 1 moving.
    t.begin();
    cells.record(&t, 0, Bucket::First, 5, 0, still);
    cells.record(&t, 0, Bucket::First, 6, 1, moving);
    // Sub-step 2 (later): link 5 still again (twice), link 6 still (only
    // once), link 7 dir 1 still (not seen before).
    t.begin();
    cells.record(&t, 0, Bucket::Later, 5, 0, still);
    cells.record(&t, 0, Bucket::Later, 6, 1, still);
    cells.record(&t, 0, Bucket::Later, 7, 1, still);
    // Sub-step 3 (later): link 6 still (twice now), link 5 moving.
    t.begin();
    cells.record(&t, 0, Bucket::Later, 6, 1, still);
    cells.record(&t, 0, Bucket::Later, 5, 0, moving);
    // Beyond the table: one still, one moving.
    cells.record(&t, 0, Bucket::Later, TABLE_LINKS, 0, still);
    cells.record(&t, 0, Bucket::Later, TABLE_LINKS + 9, 1, moving);
    let c = cells.take();
    assert_eq!(g(&c, Bucket::First, Field::Calls), 2);
    assert_eq!(g(&c, Bucket::First, Field::StillDirs), 1);
    assert_eq!(g(&c, Bucket::First, Field::StillCars), 4);
    assert_eq!(g(&c, Bucket::First, Field::Unmoved), 4 + 3);
    assert_eq!(g(&c, Bucket::First, Field::Still2Dirs), 0, "first never");
    // Later: 7 calls; still dirs = 5 (5, 6, 7 / 6 / beyond 1); still
    // twice: link 5 in sub-step 2, link 6 in sub-step 3 = 2 dirs, 8 cars;
    // beyond: 2 dirs, 4 still cars.
    assert_eq!(g(&c, Bucket::Later, Field::Calls), 7);
    assert_eq!(g(&c, Bucket::Later, Field::LiveDirs), 7);
    assert_eq!(g(&c, Bucket::Later, Field::StillDirs), 5);
    assert_eq!(g(&c, Bucket::Later, Field::Cars), 28);
    assert_eq!(g(&c, Bucket::Later, Field::Unmoved), 26);
    assert_eq!(g(&c, Bucket::Later, Field::StillCars), 20);
    assert_eq!(g(&c, Bucket::Later, Field::Still2Dirs), 2);
    assert_eq!(g(&c, Bucket::Later, Field::Still2Cars), 8);
    assert_eq!(g(&c, Bucket::Later, Field::BeyondDirs), 2);
    assert_eq!(g(&c, Bucket::Later, Field::BeyondStillCars), 4);
    // A new frame: the first sub-step swaps and clears, so the previous
    // frame's marks never count.
    t.begin();
    cells.record(&t, 0, Bucket::First, 6, 1, still);
    t.begin();
    cells.record(&t, 0, Bucket::Later, 5, 0, still);
    let c = cells.take();
    assert_eq!(g(&c, Bucket::Later, Field::Still2Dirs), 0);
    // Unknown buckets neither mark nor read the table.
    t.begin();
    cells.record(&t, 0, Bucket::Unknown, 9, 0, still);
    t.begin();
    cells.record(&t, 0, Bucket::Later, 9, 0, still);
    let c = cells.take();
    assert_eq!(g(&c, Bucket::Later, Field::Still2Dirs), 0);
    assert_eq!(g(&c, Bucket::Unknown, Field::StillDirs), 1);
    // reset clears both tables.
    t.begin();
    cells.record(&t, 0, Bucket::First, 3, 0, still);
    t.reset();
    t.begin();
    cells.record(&t, 0, Bucket::Later, 3, 0, still);
    assert_eq!(cells.take().get(0, Bucket::Later, Field::Still2Dirs), 0);
}

#[test]
fn refusals_and_empty_vectors_are_counted_apart() {
    let cells = CensusCells::new();
    let t = StillTable::new();
    t.begin();
    cells.record(&t, 1, Bucket::First, 0, 0, Err(Refusal::Shape));
    cells.record(&t, 1, Bucket::First, 0, 0, Err(Refusal::Read));
    cells.record(&t, 1, Bucket::First, 0, 0, Err(Refusal::Read));
    cells.record(&t, 1, Bucket::First, 1, 0, Ok(VecCount::default()));
    // A bad `moved > live` is clamped.
    cells.record(
        &t,
        1,
        Bucket::First,
        2,
        0,
        Ok(VecCount {
            live: 1,
            moved: 5,
            ..VecCount::default()
        }),
    );
    cells.outside(1);
    cells.outside(0);
    let c = cells.take();
    let g = |x| c.get(1, Bucket::First, x);
    assert_eq!(g(Field::Calls), 5);
    assert_eq!(g(Field::RefusedShape), 1);
    assert_eq!(g(Field::RefusedRead), 2);
    assert_eq!(g(Field::LiveDirs), 1, "the empty vector is not live");
    assert_eq!(g(Field::StillDirs), 0, "an empty vector is not a still dir");
    assert_eq!(g(Field::Cars), 1);
    assert_eq!(g(Field::Unmoved), 0);
    assert_eq!(c.outside, [1, 1]);
    assert_eq!(c.get(0, Bucket::First, Field::Calls), 0, "kinds apart");
    assert!(cells.take().is_empty(), "taken = zeroed");
}

#[test]
fn frames_fold_into_the_counters_and_the_hour_delta() {
    let s = ProbeStats::new();
    let cells = CensusCells::new();
    let t = StillTable::new();
    let mut fr = ProbeFrame::new(FLAG_FROZEN);
    let b = fr.begin_piece();
    t.begin();
    cells.record(
        &t,
        0,
        b,
        1,
        0,
        Ok(VecCount {
            live: 3,
            moved: 1,
            ..VecCount::default()
        }),
    );
    cells.outside(1);
    s.record_frame(true, &fr, &cells.take(), &SiteFrame::default());
    let base = s.snapshot();
    // A non-car frame folds only the outside counts.
    cells.record(
        &t,
        0,
        Bucket::Later,
        1,
        0,
        Ok(VecCount {
            live: 3,
            moved: 1,
            ..VecCount::default()
        }),
    );
    cells.outside(1);
    s.record_frame(
        false,
        &ProbeFrame::new(FLAG_FROZEN),
        &cells.take(),
        &SiteFrame::default(),
    );
    // An off frame (flags 0) counts no frame.
    s.record_frame(
        true,
        &ProbeFrame::OFF,
        &CensusFrame::default(),
        &SiteFrame::default(),
    );
    let now = s.snapshot();
    assert_eq!(base.frames, 1);
    assert_eq!(base.substeps, [1, 0, 0]);
    assert_eq!(base.census(0, Bucket::First, Field::Cars), 3);
    assert_eq!(base.census(0, Bucket::First, Field::Unmoved), 2);
    let d = now.since(&base);
    assert_eq!(d.frames, 0);
    assert_eq!(d.outside, [0, 1]);
    assert_eq!(
        d.census(0, Bucket::Later, Field::Cars),
        0,
        "non-car dropped"
    );
    s.reset();
    assert_eq!(s.snapshot(), ProbeSnapshot::default());
}

/// The line with every count at `u64::MAX` stays under the budget.
#[test]
fn the_frozen_line_with_maximal_counts() {
    let big = ProbeSnapshot {
        frames: u64::MAX,
        substeps: [u64::MAX; BUCKETS],
        census: [u64::MAX; CENSUS_N],
        outside: [u64::MAX; KINDS],
        ..ProbeSnapshot::default()
    };
    let line = format!(
        "car_step frozen hour (game min {} -> {}): {}",
        u32::MAX,
        u32::MAX,
        FrozenLine(&big)
    );
    assert!(line.len() < LINE_BUDGET, "{} bytes: {line}", line.len());
    // The format, on small numbers.
    let mut s = ProbeSnapshot {
        frames: 2,
        substeps: [2, 10, 0],
        ..ProbeSnapshot::default()
    };
    s.census[cell(0, Bucket::Later, Field::Still2Dirs)] = 5;
    s.census[cell(1, Bucket::First, Field::RefusedRead)] = 1;
    s.outside = [0, 3];
    s.checked = [4, 0];
    assert_eq!(
        FrozenLine(&s).to_string(),
        "frames 2, sub-steps first 2 later 10 unknown 0; \
         links first: dirs 0 live 0 still 0 cars 0 unmoved 0 in still 0, refused 0/0; \
         links later: dirs 0 live 0 still 0 cars 0 unmoved 0 in still 0, twice dirs 5 cars 0, beyond dirs 0 cars 0, refused 0/0; \
         links unknown: dirs 0 live 0 still 0 cars 0 unmoved 0 in still 0, refused 0/0; \
         boxes first: dirs 0 live 0 still 0 cars 0 unmoved 0 in still 0, refused 0/1; \
         boxes later: dirs 0 live 0 still 0 cars 0 unmoved 0 in still 0, twice dirs 0 cars 0, beyond dirs 0 cars 0, refused 0/0; \
         boxes unknown: dirs 0 live 0 still 0 cars 0 unmoved 0 in still 0, refused 0/0; \
         outside calls links 0 boxes 3; window invalid, checked walks links 4 boxes 0"
    );
}

#[test]
fn bind_and_unbind() {
    let p = ProbeBind::new();
    assert_eq!(p.flags(), 0);
    assert!(!p.frozen());
    p.bind(FLAG_FROZEN);
    assert!(p.frozen());
    p.unbind();
    assert_eq!(p.flags(), 0);
    assert_eq!(BUCKET.load(Ordering::Relaxed), Bucket::Outside as u32);
}

// ---------------------------------------------------------------------------
// Part timing.

#[test]
fn ticks_per_us_needs_a_millisecond_and_a_counter_that_moved() {
    // 4.5 GHz: 4,500,000 ticks in 1 ms = 4,500 ticks/us.
    assert_eq!(
        ticks_per_us((100, 1_000), (4_500_100, 1_001_000)),
        Some(4_500.0)
    );
    assert_eq!(ticks_per_us((0, 0), (1_000, 999_999)), None, "< 1 ms");
    assert_eq!(ticks_per_us((5, 0), (5, 2_000_000)), None, "no ticks");
    assert_eq!(ticks_per_us((9, 0), (5, 2_000_000)), None, "backwards");
    assert_eq!(
        ticks_per_us((0, 9_000_000), (5, 2_000_000)),
        None,
        "clock back"
    );
    assert_eq!(
        ticks_per_us((0, 0), (1_000, 2_000_000)),
        None,
        "< 1 tick/us"
    );
    assert_eq!(ticks_per_us((0, 0), (2_000, 2_000_000)), Some(1.0));
}

/// The frame's own timing: pieces and pass-throughs add to the bucket of
/// the sub-step begun last.
#[test]
fn the_frame_times_each_sub_step_in_its_bucket() {
    let mut f = ProbeFrame::new(FLAG_PART_TIME);
    assert!(f.timed());
    assert!(!ProbeFrame::new(FLAG_FROZEN).timed());
    assert_eq!(f.begin_piece(), Bucket::First);
    f.add_whole(100);
    assert_eq!(f.begin_piece(), Bucket::Later);
    f.add_whole(30);
    assert_eq!(f.begin_piece(), Bucket::Later);
    f.add_whole(20);
    assert_eq!(f.whole_ticks, [100, 50, 0]);
    assert_eq!(f.pass, [0, 0, 0]);
    let mut g = ProbeFrame::new(FLAG_PART_TIME);
    assert_eq!(g.begin_pass(0.2), Bucket::Unknown);
    g.add_whole(7);
    assert_eq!(
        (g.whole_ticks, g.pass, g.substeps),
        ([0, 0, 7], [0, 0, 1], [0, 0, 2])
    );
    // Before any sub-step the bucket is outside: nothing is added.
    let mut h = ProbeFrame::new(FLAG_PART_TIME);
    h.add_whole(9);
    assert_eq!(h.whole_ticks, [0; BUCKETS]);
}

/// The cells the timed stubs write: two 32-bit words per sum, the
/// `Outside` slot dropped, a take zeroes them.
#[test]
fn site_cells_take_joins_the_two_words_and_drops_outside() {
    // Portable: the only test of this binary that touches the site cells.
    let _ = take_site_cells();
    let at = |site: usize, slot: usize| site * SLOTS + slot;
    SITE_CALLS[at(5, 0)].store(3, Ordering::Relaxed);
    SITE_LO[at(5, 0)].store(0xFFFF_FFF0, Ordering::Relaxed);
    SITE_HI[at(5, 0)].store(2, Ordering::Relaxed);
    SITE_CALLS[at(13, 1)].store(1, Ordering::Relaxed);
    SITE_LO[at(13, 1)].store(77, Ordering::Relaxed);
    SITE_CALLS[at(0, 3)].store(9, Ordering::Relaxed);
    SITE_LO[at(0, 3)].store(99, Ordering::Relaxed);
    let f = take_site_cells();
    assert_eq!(f.calls[5 * BUCKETS], 3);
    assert_eq!(f.ticks[5 * BUCKETS], 0x2_FFFF_FFF0);
    assert_eq!(f.calls[13 * BUCKETS + 1], 1);
    assert_eq!(f.ticks[13 * BUCKETS + 1], 77);
    assert_eq!(f.calls.iter().sum::<u32>(), 4, "outside dropped");
    assert_eq!(take_site_cells(), SiteFrame::default(), "taken = zeroed");
    assert!(SITE_CALLS.iter().all(|c| c.load(Ordering::Relaxed) == 0));
}

fn timed_snapshot() -> ProbeSnapshot {
    let s = ProbeStats::new();
    let mut fr = ProbeFrame::new(FLAG_PART_TIME);
    fr.begin_piece();
    fr.add_whole(1_000);
    fr.begin_piece();
    fr.add_whole(800);
    let mut site = SiteFrame::default();
    // #7 follow (row 5): first 2 calls 300 ticks, later 2 calls 250.
    site.calls[5 * BUCKETS] = 2;
    site.ticks[5 * BUCKETS] = 300;
    site.calls[5 * BUCKETS + 1] = 2;
    site.ticks[5 * BUCKETS + 1] = 250;
    // #8 follow (row 6): later 1 call 50.
    site.calls[6 * BUCKETS + 1] = 1;
    site.ticks[6 * BUCKETS + 1] = 50;
    // #23 spawn (row 13): first 4 calls 100.
    site.calls[13 * BUCKETS] = 4;
    site.ticks[13 * BUCKETS] = 100;
    s.record_frame(true, &fr, &CensusFrame::default(), &site);
    // Another instance's frame: dropped.
    s.record_frame(false, &fr, &CensusFrame::default(), &site);
    s.snapshot()
}

#[test]
fn site_ticks_fold_by_group_and_bucket() {
    use crate::substep_skip::SkipGroup;
    let x = timed_snapshot();
    assert_eq!(x.frames, 1);
    assert_eq!(x.whole_ticks, [1_000, 800, 0]);
    assert_eq!(x.substeps, [1, 1, 0]);
    assert_eq!(x.group(SkipGroup::Follow, Bucket::First), (2, 300));
    assert_eq!(x.group(SkipGroup::Follow, Bucket::Later), (3, 300));
    assert_eq!(x.group(SkipGroup::Spawn, Bucket::First), (4, 100));
    assert_eq!(x.group(SkipGroup::Cull, Bucket::First), (0, 0));
    assert_eq!(x.sites(Bucket::First), (6, 400));
    assert_eq!(x.sites(Bucket::Later), (3, 300));
    let d = x.since(&ProbeSnapshot::default());
    assert_eq!(d, x);
}

#[test]
fn the_parts_lines_format_and_fit() {
    let x = timed_snapshot();
    // 1 tick per ns = 1,000 ticks/us.
    let c = Calibration {
        arm: (0, 0),
        now: (2_000_000_000, 2_000_000_000),
    };
    assert_eq!(
        PartsLine(&x, c).to_string(),
        "ticks/us 1000.0 (rdtsc / QPC since arm: 2000000000 ticks over 2000000000 ns); \
         first: sub-steps 1 (pass-through frames 0), whole 1000 ticks 1.0 us, sites 400 ticks 0.4 us in 6 calls, rest 600 ticks 0.6 us; \
         later: sub-steps 1 (pass-through frames 0), whole 800 ticks 0.8 us, sites 300 ticks 0.3 us in 3 calls, rest 500 ticks 0.5 us; \
         unknown: sub-steps 0 (pass-through frames 0), whole 0 ticks 0.0 us, sites 0 ticks 0.0 us in 0 calls, rest 0 ticks 0.0 us"
    );
    assert_eq!(
        GroupsLine(&x, c).to_string(),
        "calls/ticks/us for first, later, unknown; compact 0/0/0 0/0/0 0/0/0; sort 0/0/0 0/0/0 0/0/0; \
         prepass 0/0/0 0/0/0 0/0/0; follow 2/300/0 3/300/0 0/0/0; lotfollow 0/0/0 0/0/0 0/0/0; \
         integrate 0/0/0 0/0/0 0/0/0; lotmove 0/0/0 0/0/0 0/0/0; cull 0/0/0 0/0/0 0/0/0; \
         spawn 4/100/0 0/0/0 0/0/0"
    );
    // No calibration yet: n/a.
    let none = Calibration {
        arm: (0, 0),
        now: (0, 0),
    };
    assert!(PartsLine(&x, none).to_string().starts_with("ticks/us n/a"));
    assert!(
        PartsLine(&x, none)
            .to_string()
            .contains("whole 1000 ticks n/a us")
    );
    // Sites above the whole (overhead attribution): a negative rest.
    let mut y = x;
    y.whole_ticks[0] = 100;
    assert!(
        PartsLine(&y, c)
            .to_string()
            .contains("rest -300 ticks -0.3 us")
    );
    // Maximal counts at the slowest rate printed (1 tick/us): under the
    // budget.
    let big = ProbeSnapshot {
        frames: u64::MAX,
        substeps: [u64::MAX; BUCKETS],
        census: [u64::MAX; CENSUS_N],
        outside: [u64::MAX; KINDS],
        checked: [u64::MAX; KINDS],
        pass: [u64::MAX; BUCKETS],
        whole_ticks: [u64::MAX; BUCKETS],
        site_calls: [u64::MAX; SITES * BUCKETS],
        site_ticks: [u64::MAX; SITES * BUCKETS],
    };
    let slow = Calibration {
        arm: (0, 0),
        now: (u64::MAX, u64::MAX / 1_000),
    };
    assert!(slow.rate().is_some_and(|r| r >= 1.0));
    for line in [
        format!(
            "car_step parts (hour (game min {} -> {})): {}",
            u32::MAX,
            u32::MAX,
            PartsLine(&big, slow)
        ),
        format!(
            "car_step parts groups (hour (game min {} -> {})): {}",
            u32::MAX,
            u32::MAX,
            GroupsLine(&big, slow)
        ),
    ] {
        assert!(line.len() < LINE_BUDGET, "{} bytes: {line}", line.len());
    }
}

// ---------------------------------------------------------------------------
// §36.35 the container window and the fast walk.

/// The bytes readable from `a` in `m`, capped at `n` (the host stand-in
/// for `InProcessMemory::readable_len`).
fn readable(m: &SparseMemory) -> impl Fn(u32, u32) -> u32 + '_ {
    move |a, n| {
        let mut i = 0;
        while i < n && m.read_pod::<u8>(a.wrapping_add(i)).is_some() {
            i += 1;
        }
        i
    }
}

/// One walk as the live body runs it (fast setting), over `m`.
fn fast_walk(
    m: &SparseMemory,
    w: &VecWindow,
    l: &VecLayout,
    (this, link, dir, vec): (u32, u32, u32, u32),
    need: Need,
) -> (Result<VecCount, Refusal>, bool) {
    let r = readable(m);
    // SAFETY: host memory; an unmapped raw read panics (a test failure).
    unsafe {
        walk_in(
            w,
            m,
            true,
            l,
            (this, link, dir, vec),
            need,
            || w.refresh(m, &r, l, this),
            || census_vector(m, l, this, link, dir, vec),
        )
    }
}

const ENTRIES_AT: u32 = 0x0600_0000;

/// A vehicle with `n` links and `nb` boxes; `vecs` = `(kind, index, dir,
/// entries)`, each vector in its own mapped block.
fn world2(n: u32, nb: u32, vecs: &[(usize, u32, u32, &[[u32; 5]])]) -> SparseMemory {
    let mut m = SparseMemory::new();
    m.map_zeroed(VEH, 0x240);
    m.poke(VEH + 0x110, LINKS_AT);
    m.poke(VEH + 0x114, LINKS_AT + n * 0x38);
    m.poke(VEH + 0x22c, BOXES_AT);
    m.poke(VEH + 0x230, BOXES_AT + nb * 0x40);
    m.map_zeroed(LINKS_AT, (n * 0x38) as usize);
    m.map_zeroed(BOXES_AT, (nb * 0x40) as usize);
    for (k, (kind, i, d, es)) in (0u32..).zip(vecs) {
        let at = ENTRIES_AT + k * 0x1_0000;
        let rec = vec_at(*kind, *i, *d);
        let len = u32::try_from(es.len()).unwrap();
        m.poke(rec, at);
        m.poke(rec + 4, at + 20 * len);
        m.map_zeroed(at, 20 * es.len().max(1));
        for (j, e) in (0u32..).zip(*es) {
            m.poke_slice(at + 20 * j, e);
        }
    }
    m
}

fn vec_at(kind: usize, i: u32, d: u32) -> u32 {
    let l = if kind == 0 { LINKS } else { BOXES };
    let base = if kind == 0 { LINKS_AT } else { BOXES_AT };
    base + i * l.stride + l.vec_off + d * 0x10
}

#[test]
fn the_window_validates_once_per_frame_and_refuses_bad_containers() {
    let m = world2(4, 2, &[]);
    let r = readable(&m);
    let w = VecWindow::new();
    // Good: both containers.
    assert_eq!(
        w.refresh(&m, &r, &LINKS, VEH),
        Some(Win {
            base: LINKS_AT,
            count: 4
        })
    );
    let wb = VecWindow::new();
    assert_eq!(
        wb.refresh(&m, &r, &BOXES, VEH),
        Some(Win {
            base: BOXES_AT,
            count: 2
        })
    );
    let _ = w.take_refreshes();
    // The hot path: a fresh window refreshes once, then hits with no
    // refresh while the container words stay.
    w.invalidate();
    let slow = |w: &VecWindow, m: &SparseMemory| {
        // SAFETY: host memory.
        unsafe { w.get(m, &LINKS, VEH, || w.refresh(m, &readable(m), &LINKS, VEH)) }
    };
    for _ in 0..3 {
        assert_eq!(slow(&w, &m).map(|x| x.count), Some(4));
    }
    assert_eq!(w.take_refreshes(), 1, "one refresh per frame");
    // The container's end moves (a reallocation or a new link): one
    // refresh, then hits again.
    let mut m2 = m.clone();
    m2.poke(VEH + 0x114, LINKS_AT + 3 * 0x38);
    for _ in 0..2 {
        assert_eq!(slow(&w, &m2).map(|x| x.count), Some(3));
    }
    assert_eq!(w.take_refreshes(), 1);
    // Another `this`: a refresh (it fails: nothing mapped there, and no
    // raw read of it is made: the host reader would panic).
    // SAFETY: host memory.
    let other = unsafe {
        w.get(&m, &LINKS, 0x0900_0000, || {
            w.refresh(&m, &readable(&m), &LINKS, 0x0900_0000)
        })
    };
    assert_eq!(other, None);
    // SAFETY: as above; the failed window answers without a raw read.
    let again = unsafe { w.get(&m, &LINKS, 0x0900_0000, || panic!("no second refresh")) };
    assert_eq!(again, None, "failed for the rest of the frame");
    assert_eq!(w.take_refreshes(), 1);
    // A new frame: validated again.
    w.invalidate();
    assert_eq!(slow(&w, &m).map(|x| x.base), Some(LINKS_AT));
    assert_eq!(w.take_refreshes(), 1);

    // Refusals (each a fresh window): the state is failed, `None`.
    let bad = |m: &SparseMemory, readable: &dyn Fn(u32, u32) -> u32| {
        let w = VecWindow::new();
        let r = w.refresh(m, &readable, &LINKS, VEH);
        (r, w.peek().0)
    };
    // A short array: 4 records claimed, 3 mapped.
    let mut s = SparseMemory::new();
    s.map_zeroed(VEH, 0x240);
    s.poke(VEH + 0x110, LINKS_AT);
    s.poke(VEH + 0x114, LINKS_AT + 4 * 0x38);
    s.map_zeroed(LINKS_AT, 3 * 0x38);
    assert_eq!(bad(&s, &readable(&s)), (None, 2), "short array");
    // A size that is not a whole number of records.
    let mut s = world2(4, 2, &[]);
    s.poke(VEH + 0x114, LINKS_AT + 3 * 0x38 + 4);
    assert_eq!(bad(&s, &readable(&s)), (None, 2), "wrong stride");
    // The container words unreadable.
    let mut s = SparseMemory::new();
    s.map_zeroed(VEH, 0x100);
    assert_eq!(bad(&s, &readable(&s)), (None, 2), "unreadable");
    // `begin` below 64 KiB; `end < begin`.
    let mut s = world2(4, 2, &[]);
    s.poke(VEH + 0x110, 0x8000u32);
    s.poke(VEH + 0x114, 0x8000u32 + 0x38);
    assert_eq!(bad(&s, &|_, n| n), (None, 2), "begin below 64 KiB");
    let mut s = world2(4, 2, &[]);
    s.poke(VEH + 0x114, LINKS_AT - 0x38);
    assert_eq!(bad(&s, &|_, n| n), (None, 2), "end < begin");
    // The count limit (readability faked: only the count is tested).
    let mut s = world2(4, 2, &[]);
    s.poke(VEH + 0x114, LINKS_AT + MAX_RECORDS * 0x38);
    assert_eq!(
        bad(&s, &|_, n| n).0.map(|w| w.count),
        Some(MAX_RECORDS),
        "the limit itself"
    );
    s.poke(VEH + 0x114, LINKS_AT + (MAX_RECORDS + 1) * 0x38);
    assert_eq!(bad(&s, &|_, n| n), (None, 2), "too many records");
    // An empty container is a valid window of no record.
    let mut s = world2(4, 2, &[]);
    s.poke(VEH + 0x114, LINKS_AT);
    assert_eq!(
        bad(&s, &readable(&s)).0,
        Some(Win {
            base: LINKS_AT,
            count: 0
        })
    );
}

/// One guard case: name, the vector's `{begin, end}` to write (or the
/// world's), the call's `(link, dir, vec)`, the expected outcome.
type GuardCase = (
    &'static str,
    Option<(u32, u32)>,
    (u32, u32, u32),
    Result<(), Refusal>,
);

/// The fast walk's structural guards give the checked path's refusals,
/// in the same order.
#[test]
fn the_fast_walk_guards_match_the_checked_path() {
    let a = f(1.0);
    let e: &[[u32; 5]] = &[[a, a, 0, 0, 1], [a, a, 0, 0, 2]];
    let base = world2(4, 2, &[(0, 2, 1, e)]);
    let v = vec_at(0, 2, 1);
    let rec_b = v;
    let at = ENTRIES_AT;
    let cases: [GuardCase; 11] = [
        ("good", None, (2, 1, v), Ok(())),
        ("dir 2", None, (2, 2, v + 0x10), Err(Refusal::Shape)),
        (
            "link = count",
            None,
            (4, 1, v + 2 * 0x38),
            Err(Refusal::Shape),
        ),
        ("vec off by 4", None, (2, 1, v + 4), Err(Refusal::Shape)),
        (
            "vec of the other dir",
            None,
            (2, 1, v - 0x10),
            Err(Refusal::Shape),
        ),
        (
            "end < begin",
            Some((at + 20, at)),
            (2, 1, v),
            Err(Refusal::Shape),
        ),
        (
            "not a multiple of 20",
            Some((at, at + 30)),
            (2, 1, v),
            Err(Refusal::Shape),
        ),
        (
            "more than MAX_ENTRIES",
            Some((at, at + 20 * (MAX_ENTRIES + 1))),
            (2, 1, v),
            Err(Refusal::Shape),
        ),
        (
            "begin below 64 KiB",
            Some((0x100, 0x100 + 40)),
            (2, 1, v),
            Err(Refusal::Read),
        ),
        ("empty, null", Some((0, 0)), (2, 1, v), Ok(())),
        ("empty, low", Some((0x100, 0x100)), (2, 1, v), Ok(())),
    ];
    for (name, words, (link, dir, vec), want) in cases {
        let mut m = base.clone();
        if let Some((b, e)) = words {
            m.poke(rec_b, b);
            m.poke(rec_b + 4, e);
        }
        let checked = census_vector(&m, &LINKS, VEH, link, dir, vec);
        assert_eq!(checked.map(|_| ()), want, "{name}: checked");
        for need in [Need::All, Need::Live, Need::AnyChanged, Need::MovedAndStill] {
            let w = VecWindow::new();
            let (fast, fell) = fast_walk(&m, &w, &LINKS, (VEH, link, dir, vec), need);
            assert!(!fell, "{name}: the window holds");
            assert_eq!(fast.map(|_| ()), want, "{name} {need:?}");
            if need == Need::All {
                assert_eq!(fast, checked, "{name}: every count");
            }
        }
    }
}

/// The answer of each `need` projected from a full count: what its users
/// read (§36.35: `Live` → begin, end, live; `AnyChanged` → changed > 0;
/// `MovedAndStill` → moved > 0 and moved < live).
fn projection(
    r: Result<VecCount, Refusal>,
    need: Need,
) -> Result<(u32, u32, u32, u32, u32), Refusal> {
    r.map(|c| match need {
        Need::All => (c.begin, c.end, c.live, c.moved, c.changed),
        Need::Live => (c.begin, c.end, c.live, 0, 0),
        Need::AnyChanged => (c.begin, c.end, 0, 0, u32::from(c.changed > 0)),
        Need::MovedAndStill => (
            c.begin,
            c.end,
            u32::from(c.moved < c.live),
            u32::from(c.moved > 0),
            0,
        ),
    })
}

/// The synthetic vectors of the equivalence tests.
fn cases() -> Vec<(&'static str, Vec<[u32; 5]>)> {
    let (a, b) = (f(1.0), f(2.0));
    let mut long: Vec<[u32; 5]> = (0..100).map(|i| [a, a, 0, 0, i]).collect();
    long[99] = [a, b, 0, 0, 99];
    let mut long_dead = long.clone();
    long_dead[99][4] = u32::MAX;
    vec![
        (
            "mixed",
            vec![
                [a, a, 0, 0, 7],
                [a, b, 0, 0, 8],
                [b, b, 0, 0, 0],
                [a, b, 0, 0, u32::MAX],
            ],
        ),
        ("all still", vec![[a, a, 0, 0, 1], [b, b, 0, 0, 2]]),
        ("all moved", vec![[a, b, 0, 0, 1], [b, a, 0, 0, 2]]),
        (
            "moved first",
            vec![[a, b, 0, 0, 1], [a, a, 0, 0, 2], [a, a, 0, 0, 3]],
        ),
        (
            "still first",
            vec![[a, a, 0, 0, 1], [a, a, 0, 0, 2], [a, b, 0, 0, 3]],
        ),
        (
            "lane only",
            vec![[a, a, f(1.0), f(2.0), 1], [a, a, 0, 0, 2]],
        ),
        ("signed zero", vec![[f(0.0), f(-0.0), 0, 0, 1]]),
        (
            "only removed",
            vec![[a, b, 0, 0, u32::MAX], [a, a, 0, 0, u32::MAX]],
        ),
        ("empty", vec![]),
        ("long, a move at the end", long),
        ("long, the move removed", long_dead),
    ]
}

/// Fast and checked walks give the same answer to every question, at
/// every position (a middle record, the array's first and last record of
/// both kinds), and the counter only counts a window that is invalid.
#[test]
fn fast_and_checked_walks_agree() {
    for (name, es) in cases() {
        for (kind, i, d) in [
            (0usize, 2u32, 1u32),
            (0, 0, 0),
            (0, 3, 1),
            (1, 1, 1),
            (1, 0, 0),
        ] {
            let l = if kind == 0 { LINKS } else { BOXES };
            let m = world2(4, 2, &[(kind, i, d, &es)]);
            let v = vec_at(kind, i, d);
            let checked = census_vector(&m, &l, VEH, i, d, v);
            assert!(checked.is_ok(), "{name}");
            let w = VecWindow::new();
            for need in [Need::All, Need::Live, Need::AnyChanged, Need::MovedAndStill] {
                let (fast, fell) = fast_walk(&m, &w, &l, (VEH, i, d, v), need);
                assert!(!fell);
                assert_eq!(
                    projection(fast, need),
                    projection(checked, need),
                    "{name} kind {kind} rec {i} dir {d} {need:?}"
                );
                if need == Need::All {
                    assert_eq!(fast, checked, "{name}: every count");
                }
            }
            assert_eq!(w.take_refreshes(), 1, "{name}: one refresh for four walks");
        }
    }
    // An invalid window (a container of 3.5 records): the checked path,
    // the same counts, and the fallback flag on every call (one refresh).
    let a = f(1.0);
    let mut m = world2(4, 2, &[(0, 2, 1, &[[a, a, 0, 0, 1], [a, f(2.0), 0, 0, 2]])]);
    m.poke(VEH + 0x114, LINKS_AT + 3 * 0x38 + 0x1c);
    let v = vec_at(0, 2, 1);
    let w = VecWindow::new();
    for _ in 0..3 {
        let (r, fell) = fast_walk(&m, &w, &LINKS, (VEH, 2, 1, v), Need::All);
        assert!(fell, "checked path counted");
        assert_eq!(r, census_vector(&m, &LINKS, VEH, 2, 1, v));
        assert_eq!(r.map(|c| (c.live, c.moved)), Ok((2, 1)));
    }
    assert_eq!(w.take_refreshes(), 1);
    // The checked setting: never the window, never the flag.
    let w = VecWindow::new();
    // SAFETY: host memory.
    let (r, fell) = unsafe {
        walk_in(
            &w,
            &m,
            false,
            &LINKS,
            (VEH, 2, 1, v),
            Need::AnyChanged,
            || panic!("no window with the checked setting"),
            || census_vector(&m, &LINKS, VEH, 2, 1, v),
        )
    };
    assert!(!fell);
    assert_eq!(r, census_vector(&m, &LINKS, VEH, 2, 1, v));
    assert_eq!(w.take_refreshes(), 0);
}

/// Every two-rate decision and count is the same with the fast walk
/// (`Live` at car-following, `AnyChanged` / `MovedAndStill` / `All` after
/// the integrator) as with the checked walk (every count), over the
/// synthetic vectors, a refused shape and a refused read, in the skip rule
/// and in class mode.
#[test]
fn two_rate_decisions_are_the_same_with_the_fast_walk() {
    use crate::two_rate::{
        CLASS_QUEUE, Cells, ClassNow, PieceState, Table, after_integrator,
        after_integrator_classes, class_of, decide, follow_classes, integrate_classes,
        integrator_skips,
    };
    static T: [Table; 2] = [Table::new(), Table::new()];
    let mut all = cases();
    all.push(("bad shape", vec![]));
    all.push(("bad read", vec![]));
    for (name, es) in all {
        let mut m = world2(4, 2, &[(0, 2, 1, &es)]);
        let mut vec = vec_at(0, 2, 1);
        if name == "bad shape" {
            vec += 4;
        }
        if name == "bad read" {
            // `begin` below 64 KiB: both paths refuse it as a read (the
            // fast walk by its floor, before any entry is read).
            m.poke(vec, 0x100u32);
            m.poke(vec + 4, 0x100u32 + 40);
        }
        // Skip rule: three pieces of one frame, then the class rule over
        // three frames of three pieces (list `queue`), in each table: 0
        // with the checked walks, 1 with the fast ones.
        let mut out: [Vec<String>; 2] = [Vec::new(), Vec::new()];
        for (side, t) in T.iter().enumerate() {
            t.clear();
            let c = Cells::new();
            let st = PieceState::new();
            st.reset(t);
            let w = VecWindow::new();
            let get = |need: Need| {
                if side == 0 {
                    census_vector(&m, &LINKS, VEH, 2, 1, vec)
                } else {
                    let (r, fell) = fast_walk(&m, &w, &LINKS, (VEH, 2, 1, vec), need);
                    assert!(!fell);
                    r
                }
            };
            for piece in 1..=3 {
                st.begin(t, piece);
                let d = decide(t, &c, st.now(), 2, 1, get(Need::Live));
                let s = integrator_skips(t, &c, st.now(), 2, 1);
                if !s {
                    after_integrator(t, st.now(), 2, 1, get(Need::AnyChanged));
                }
                out[side].push(format!("{d:?} {s}"));
            }
            st.end();
            for frame in 0..3u32 {
                st.begin_frame(t, CLASS_QUEUE, f(0.06), 3);
                let (fr, _, last) = st.frame();
                for piece in 1..=3 {
                    st.begin(t, piece);
                    let now = ClassNow {
                        piece,
                        frame: fr,
                        last,
                        fine: CLASS_QUEUE,
                    };
                    let need_walk = crate::two_rate::follow_needs_walk(t, &c, now, 2, 1);
                    let a = follow_classes(t, &c, now, 2, 1, need_walk.then(|| get(Need::Live)));
                    let b = integrate_classes(t, &c, now, 2, 1);
                    if b != crate::two_rate::Act::Skip {
                        let coarse = piece == 1 && now.fine & class_of(t, &c, fr, 2, 1) == 0;
                        let need = if coarse {
                            Need::All
                        } else {
                            Need::MovedAndStill
                        };
                        after_integrator_classes(t, &c, now, 2, 1, coarse, get(need));
                    }
                    out[side].push(format!("frame {frame} piece {piece}: {a:?} {b:?}"));
                }
                st.end();
            }
            out[side].push(format!("cells {:?}", c.take()));
        }
        assert_eq!(out[0], out[1], "{name}");
        // The cases reach both outcomes: a still direction is skipped on
        // pieces 2 and 3 and coarse in class mode; a moving one is not.
        if name == "all still" {
            assert_eq!(
                &out[1][..3],
                ["Process(First) false", "Skip true", "Skip true"]
            );
            assert!(
                out[1].iter().any(|l| l.contains("Coarse Coarse")),
                "{:?}",
                out[1]
            );
        }
        if name == "mixed" {
            assert!(
                out[1][..3].iter().all(|l| l.starts_with("Process")),
                "{:?}",
                out[1]
            );
        }
    }
}

/// §36.35.8: `locate` maps a direction vector object back to `(link, dir)`
/// by arithmetic, and refuses anything else.
#[test]
fn locate_finds_the_direction_of_a_vector_object() {
    let w = Win {
        base: LINKS_AT,
        count: 4,
    };
    for link in 0..4 {
        for dir in 0..2 {
            assert_eq!(
                locate(w, &LINKS, LINKS_AT + link * 0x38 + 0x18 + dir * 0x10),
                Some((link, dir))
            );
        }
    }
    for bad in [
        LINKS_AT,                   // record start
        LINKS_AT + 0x18 + 4,        // inside the vector
        LINKS_AT + 0x18 + 0x20,     // past dir 1
        LINKS_AT + 4 * 0x38 + 0x18, // link = count
        LINKS_AT - 0x20,            // below the array
        0,
        u32::MAX,
    ] {
        assert_eq!(locate(w, &LINKS, bad), None, "{bad:#x}");
    }
    // Boxes: dir 0 at +0, dir 1 at +0x10.
    let b = Win {
        base: BOXES_AT,
        count: 2,
    };
    assert_eq!(locate(b, &BOXES, BOXES_AT + 0x40 + 0x10), Some((1, 1)));
    assert_eq!(locate(b, &BOXES, BOXES_AT + 0x40 + 0x20), None);
    assert_eq!(
        locate(
            Win {
                base: LINKS_AT,
                count: 0
            },
            &LINKS,
            LINKS_AT + 0x18
        ),
        None
    );
}
