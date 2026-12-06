//! Host tests of the §36.30 verify mode and of `SC13_LEADER_CREDIT_ALT`.

use std::collections::HashMap;

use super::super::{
    AFTER_KEYS, ARGS, AfterTable, CreditMode, Decision, FACTS, GUARD_ALL, GUARD_LANE_CHANGE,
    GUARD_WAIT, GuardReport, LEADER_CREDIT_ALT_ENV, LEADER_CREDIT_ENV, LEADER_CREDIT_GUARD_ENV,
    LEADER_CREDIT_MODE_ENV, LEADER_CREDIT_VALUE_ENV, LEADER_CREDIT_VERIFY_ENV, LeaderAlt,
    LeaderCell, LeaderCells, LeaderCreditConfig, LeaderReport, LeaderScope, LeaderState,
    LeaderStats, PHASE_CELLS, Settings, credit_off, evaluate_block,
};
use super::*;
use crate::fast_step::FastIdent;

const H: f32 = 0.05;
const VEH: u32 = 0x0100_0000;
const FOL: u32 = 0x0200_0000;
const LEAD: u32 = 0x0300_0000;
const LEAD2: u32 = 0x0310_0000;
const ENTRY: u32 = 0x0400_0000;
const TABLE: u32 = 0x0500_0000;
const LG: u32 = 0x0600_0000;
const ARCS: u32 = 0x0700_0000;
/// Link 4: 100 m, uniform (`s = 100·p`); link 5: a non-uniform table.
const LINK: u32 = 4;
const LINK5_TBL: [f32; 10] = [
    5.0, 15.0, 30.0, 50.0, 75.0, 105.0, 140.0, 180.0, 225.0, 275.0,
];

struct Fake {
    mem: HashMap<u32, u32>,
}

impl Fake {
    fn new() -> Self {
        let f = FACTS;
        let mut m = HashMap::new();
        let mut put = |a: u32, v: u32| {
            m.insert(a, v);
        };
        let fl = |x: f32| x.to_bits();
        put(VEH + f.veh_h, fl(H));
        put(VEH + f.veh_g, fl(3.0));
        put(VEH + f.veh_lane_end, TABLE);
        put(VEH + f.veh_lane_end_end, TABLE + 10 * f.lane_end_stride);
        put(VEH + ARC.veh_graph, LG);
        put(LG + ARC.tables, ARCS);
        put(LG + ARC.count, 8);
        for i in 0..10u32 {
            put(ARCS + LINK * ARC.stride + 4 * i, fl(10.0 * (i + 1) as f32));
            put(ARCS + 5 * ARC.stride + 4 * i, fl(LINK5_TBL[i as usize]));
        }
        put(FOL + f.horizon, fl(48.505));
        put(FOL + f.length, fl(4.5));
        put(FOL + f.prev_gap, fl(10.0));
        put(FOL + f.flags, 0);
        put(FOL + f.leader_slot, 321);
        put(FOL + 0x1d0, 1 << 16);
        for l in [LEAD, LEAD2] {
            put(l + f.speed, fl(20.0));
            put(l + f.target, fl(20.0));
            put(l + f.brake, 0);
            put(l + f.accel, fl(2.0));
            put(l + f.decel, fl(5.0));
            put(l + f.flags, 0);
            put(l + f.stop_line, f.flt_max_bits);
        }
        put(ENTRY + f.entry_idx, 77);
        // Every lane end of links 0..9 at 90.0 (never a leader's position
        // here, so the lane-end guard holds only if a word is missing).
        for w in 0..10 * f.lane_end_stride / 4 {
            put(TABLE + 4 * w, fl(90.0));
        }
        Self { mem: m }
    }

    fn read(&self) -> impl Fn(u32) -> u32 + '_ {
        |a| self.mem.get(&a).copied().unwrap_or(0)
    }

    fn table(&self) -> impl Fn(u32) -> Option<u32> + '_ {
        |a| self.mem.get(&a).copied()
    }

    fn set(&mut self, a: u32, v: u32) {
        self.mem.insert(a, v);
    }
}

/// The call's arguments: leader `idx` at `lead`, position `pos`, `link`,
/// `dir`.
fn args_at(lead: u32, idx: u32, pos: f32, link: u32, dir: u32) -> [u32; ARGS] {
    [
        ENTRY,
        FOL,
        lead,
        idx,
        pos.to_bits(),
        link,
        dir,
        FOL + FACTS.leader_slot,
    ]
}

fn args(pos: f32) -> [u32; ARGS] {
    args_at(LEAD, 321, pos, LINK, 0)
}

fn settings(c: f32) -> Settings {
    Settings {
        c,
        mode: CreditMode::Next,
        value: true,
        guard: GUARD_ALL,
    }
}

/// A verify scope on boxed state (the table is 512 KiB).
struct V {
    on: AtomicU32,
    seq: SubstepSeq,
    cells: VerifyCells,
    table: Box<VerifyTable>,
    stats: VerifyStats,
}

impl V {
    fn new() -> Self {
        Self {
            on: AtomicU32::new(0),
            seq: SubstepSeq::new(),
            cells: VerifyCells::new(),
            table: Box::new(VerifyTable::new()),
            stats: VerifyStats::new(),
        }
    }

    fn scope(&self) -> VerifyScope<'_> {
        VerifyScope {
            on: &self.on,
            seq: &self.seq,
            cells: &self.cells,
            table: &self.table,
            stats: &self.stats,
        }
    }

    /// The cells as a snapshot of counters, then resets them.
    fn take(&self) -> ([u32; VCELLS], VerifySnapshot) {
        let c = self.cells.take();
        let mut s = VerifySnapshot::default();
        for (d, v) in s.counts.iter_mut().zip(c) {
            *d = u64::from(v);
        }
        s.max.copy_from_slice(&c[VCOUNTS..]);
        (c, s)
    }
}

/// Every counter except those listed is 0 (the sequence cells only when
/// listed).
fn only(c: &[u32; VCELLS], want: &[(usize, u32)], what: &str) {
    for (i, v) in c.iter().enumerate().take(VCOUNTS) {
        let listed = want.iter().find(|(j, _)| *j == i);
        if listed.is_none() && (i == SUBSTEPS || i == UNKNOWN) {
            continue;
        }
        let w = listed.map_or(0, |(_, n)| *n);
        assert_eq!(*v, w, "{what}: cell {i}");
    }
}

struct Run<'a> {
    fake: &'a Fake,
    v: &'a V,
    cells: LeaderCells,
    after: AfterTable,
    s: Settings,
}

impl<'a> Run<'a> {
    fn new(fake: &'a Fake, v: &'a V, s: Settings) -> Self {
        v.scope().arm();
        Self {
            fake,
            v,
            cells: LeaderCells::new(),
            after: AfterTable::new(),
            s,
        }
    }

    /// One sub-step (known), then one call with gap `g`.
    fn step(&self, a: &[u32; ARGS], g: f32) -> Decision {
        self.v.seq.substep(&self.v.cells);
        self.call(false, a, g)
    }

    fn call(&self, off: bool, a: &[u32; ARGS], g: f32) -> Decision {
        verify_block(
            &self.v.scope(),
            off,
            &self.cells,
            &self.after,
            &self.fake.read(),
            &self.fake.table(),
            VEH,
            a,
            g.to_bits(),
            &self.s,
        )
    }
}

#[test]
fn settings_parse_and_validate() {
    let env = |pairs: &[(&str, &str)]| {
        let pairs: Vec<(String, String)> = pairs
            .iter()
            .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
            .collect();
        LeaderCreditConfig::from_env(move |k| {
            pairs.iter().find(|(n, _)| n == k).map(|(_, v)| v.clone())
        })
    };
    const ALT: &str = crate::alt_block::ALT_BLOCK_MIN_ENV;
    // Off by default; the defaults print nothing new.
    let c = env(&[(LEADER_CREDIT_ENV, "1")]).unwrap();
    assert!(!c.verify && c.alt);
    assert_eq!(c.to_string(), "c 1, mode next, value 1, guard 0x87f");
    assert_eq!(c.to_string(), c.settings().to_string());
    const { assert!(!LeaderCreditConfig::OFF.verify && LeaderCreditConfig::OFF.alt) };
    // Verify: valid with probe and with a strength.
    let c = env(&[
        (LEADER_CREDIT_ENV, "probe"),
        (LEADER_CREDIT_VERIFY_ENV, "1"),
    ])
    .unwrap();
    assert!(c.verify && !c.changes_game(), "verify only counts");
    assert_eq!(
        c.to_string(),
        "probe (c 0), mode next, value 1, guard 0x87f, verify 1"
    );
    let c = env(&[
        (LEADER_CREDIT_ENV, "0.5"),
        (LEADER_CREDIT_MODE_ENV, "floor"),
        (LEADER_CREDIT_VERIFY_ENV, " 1 "),
    ])
    .unwrap();
    assert!(c.verify && c.c == 0.5 && c.mode == CreditMode::Floor);
    // ALT: default 1; 0 and 1 with a strength and the alternation.
    let c = env(&[(LEADER_CREDIT_ENV, "1"), (ALT, "30")]).unwrap();
    assert!(c.alt);
    let c = env(&[
        (LEADER_CREDIT_ENV, "1"),
        (ALT, "30"),
        (LEADER_CREDIT_ALT_ENV, "0"),
    ])
    .unwrap();
    assert!(!c.alt);
    assert_eq!(
        c.to_string(),
        "c 1, mode next, value 1, guard 0x87f, alternated 0"
    );
    let c = env(&[
        (LEADER_CREDIT_ENV, "1"),
        (ALT, "30"),
        (LEADER_CREDIT_ALT_ENV, "1"),
        (LEADER_CREDIT_VERIFY_ENV, "1"),
    ])
    .unwrap();
    assert!(c.alt && c.verify);
    assert_eq!(
        c.to_string(),
        "c 1, mode next, value 1, guard 0x87f, verify 1"
    );
    let c = env(&[
        (LEADER_CREDIT_ENV, "1"),
        (ALT, "30"),
        (LEADER_CREDIT_ALT_ENV, "0"),
        (LEADER_CREDIT_VERIFY_ENV, "1"),
    ])
    .unwrap();
    assert_eq!(
        c.to_string(),
        "c 1, mode next, value 1, guard 0x87f, alternated 0, verify 1"
    );
    // Rejected: alone, bad values, ALT without a strength, without the
    // alternation, bad ALT values.
    let bad: [(&[(&str, &str)], &str); 13] = [
        (&[(LEADER_CREDIT_VERIFY_ENV, "1")], "valid only with"),
        (&[(LEADER_CREDIT_VERIFY_ENV, "0")], "valid only with"),
        (
            &[(LEADER_CREDIT_ENV, "1"), (LEADER_CREDIT_VERIFY_ENV, "0")],
            "expected 1",
        ),
        (
            &[(LEADER_CREDIT_ENV, "1"), (LEADER_CREDIT_VERIFY_ENV, "on")],
            "expected 1",
        ),
        (
            &[(LEADER_CREDIT_ENV, "1"), (LEADER_CREDIT_VERIFY_ENV, "")],
            "expected 1",
        ),
        (
            &[
                (LEADER_CREDIT_ENV, "probe"),
                (LEADER_CREDIT_VERIFY_ENV, "2"),
            ],
            "expected 1",
        ),
        (
            &[(LEADER_CREDIT_ALT_ENV, "0"), (ALT, "30")],
            "valid only with",
        ),
        (
            &[
                (LEADER_CREDIT_ENV, "probe"),
                (LEADER_CREDIT_ALT_ENV, "0"),
                (ALT, "30"),
            ],
            "strength above 0",
        ),
        (
            &[
                (LEADER_CREDIT_ENV, "probe"),
                (LEADER_CREDIT_ALT_ENV, "1"),
                (ALT, "30"),
            ],
            "strength above 0",
        ),
        (
            &[(LEADER_CREDIT_ENV, "1"), (LEADER_CREDIT_ALT_ENV, "0")],
            "SC13_ALT_BLOCK_MIN",
        ),
        (
            &[(LEADER_CREDIT_ENV, "1"), (LEADER_CREDIT_ALT_ENV, "1")],
            "SC13_ALT_BLOCK_MIN",
        ),
        (
            &[
                (LEADER_CREDIT_ENV, "1"),
                (LEADER_CREDIT_ALT_ENV, "2"),
                (ALT, "30"),
            ],
            "expected 0 or 1",
        ),
        (
            &[
                (LEADER_CREDIT_ENV, "1"),
                (LEADER_CREDIT_ALT_ENV, "off"),
                (ALT, "30"),
            ],
            "expected 0 or 1",
        ),
    ];
    for (b, why) in bad {
        let e = env(b).unwrap_err();
        assert!(e.to_string().contains(why), "{b:?}: {e}");
    }
    // The other variables are still checked as before.
    assert!(env(&[(LEADER_CREDIT_VALUE_ENV, "1")]).is_err());
    assert!(env(&[(LEADER_CREDIT_GUARD_ENV, "0")]).is_err());
}

#[test]
fn arc_length_and_the_observed_move_follow_the_table_and_the_direction() {
    let fake = Fake::new();
    let (r, t) = (fake.read(), fake.table());
    let rec = arc_record(&r, &t, VEH, LINK).unwrap();
    assert_eq!(rec, ARCS + 4 * 0x50);
    let s = |p: f32| arc_length(&t, rec, p).unwrap();
    assert_eq!(s(0.0), 0.0);
    assert_eq!(s(-0.5), 0.0);
    assert_eq!(s(1.0), 100.0);
    assert_eq!(s(1.5), 100.0);
    assert_eq!(s(0.5), 50.0);
    assert!((s(0.05) - 5.0).abs() < 1e-5);
    assert!((s(0.999_999_9) - 100.0).abs() < 1e-3, "p·10 rounding to 10");
    // The non-uniform link: tbl[i-1] + f·(tbl[i] − tbl[i-1]).
    let rec5 = arc_record(&r, &t, VEH, 5).unwrap();
    let s5 = |p: f32| arc_length(&t, rec5, p).unwrap();
    assert!((s5(0.05) - 2.5).abs() < 1e-5);
    assert!((s5(0.35) - 40.0).abs() < 1e-4);
    assert!((s5(0.95) - 250.0).abs() < 1e-3);
    // Direction 0 toward 1, direction 1 toward 0.
    let mv = |dir: u32, a: f32, b: f32| {
        observed_move(&r, &t, VEH, LINK, dir, a.to_bits(), b.to_bits()).unwrap()
    };
    assert!((mv(0, 0.5, 0.51) - 1.0).abs() < 1e-4);
    assert!((mv(1, 0.5, 0.49) - 1.0).abs() < 1e-4);
    assert!((mv(1, 0.5, 0.51) + 1.0).abs() < 1e-4);
    // Fail-closed: dir, NaN, link out of range, no graph, an unreadable
    // or non-finite word.
    assert!(observed_move(&r, &t, VEH, LINK, 2, 0, 0).is_none());
    assert!(observed_move(&r, &t, VEH, LINK, 0, f32::NAN.to_bits(), 0).is_none());
    assert!(observed_move(&r, &t, VEH, 8, 0, 0, 0).is_none());
    assert!(arc_record(&r, &t, VEH, 0x0100_0000).is_none());
    let mut f2 = Fake::new();
    f2.set(VEH + ARC.veh_graph, 0x10);
    assert!(arc_record(&f2.read(), &f2.table(), VEH, LINK).is_none());
    let mut f3 = Fake::new();
    f3.mem.remove(&(ARCS + LINK * ARC.stride + 4 * 5));
    assert!(arc_length(&f3.table(), rec, 0.55).is_none());
    assert!(arc_length(&f3.table(), rec, 0.45).is_some(), "other words");
    f3.set(ARCS + LINK * ARC.stride + 4 * 5, f32::INFINITY.to_bits());
    assert!(arc_length(&f3.table(), rec, 0.55).is_none());
}

#[test]
fn judge_and_the_substep_rule() {
    assert_eq!(judge(1.0, 1.0), Outcome::Ok);
    assert_eq!(judge(1.0009, 1.0), Outcome::Ok);
    assert_eq!(judge(0.9991, 1.0), Outcome::Ok);
    assert!(matches!(
        judge(0.99, 1.0),
        Outcome::Short {
            backward: false,
            ..
        }
    ));
    assert!(matches!(
        judge(-0.5, 1.0),
        Outcome::Short { backward: true, .. }
    ));
    assert!(matches!(judge(1.01, 1.0), Outcome::Long { .. }));
    assert_eq!(judge(f32::NAN, 1.0), Outcome::NotComparable(K::Unreadable));
    // The original's loop: exactly one sub-step for dt in (2^-16, 0.1].
    assert!(one_substep(0.1) && one_substep(0.05) && one_substep(1.6e-5));
    for dt in [
        0.0,
        1.52e-5,
        0.100_000_01,
        0.15,
        -0.05,
        f32::NAN,
        f32::INFINITY,
    ] {
        assert!(!one_substep(dt), "{dt}");
    }
    assert_eq!(next_seq(0), 1);
    assert_eq!(next_seq(u32::MAX), 1, "0 means unknown");
    let c = VerifyCells::new();
    let q = SubstepSeq::new();
    q.substep(&c);
    assert_eq!(q.current(), 1);
    q.pass(0.05, &c);
    assert_eq!(q.current(), 2);
    q.pass(0.15, &c);
    assert_eq!(q.current(), 0, "two sub-steps: unknown");
    q.substep(&c);
    assert_eq!(q.current(), 4, "not adjacent to 2");
    q.unknown(&c);
    q.pass(0.0, &c);
    assert_eq!((q.current(), c.get(SUBSTEPS), c.get(UNKNOWN)), (0, 3, 3));
}

#[test]
fn compare_counts_every_outcome_class_and_direction() {
    let fake = Fake::new();
    let v = V::new();
    let run = Run::new(&fake, &v, settings(1.0));
    let cr = Class::Credited;
    // 1. The first call: no record; it is credited (Add 1.0) and stored.
    let d = run.step(&args(0.5), 20.0);
    assert!(d.applied());
    let (c, _) = v.take();
    only(&c, &[(NO_RECORD, 1), (at(cr, K::Records), 1)], "first");
    let rec = v.table.get(77).unwrap();
    let w = |i: usize| rec[i].load(Ordering::Relaxed);
    assert_eq!(w(W_FLAGS), PRESENT);
    assert_eq!(
        (w(W_SEQ), w(W_FOL), w(W_LIDX), w(W_LEAD)),
        (1, FOL, 321, LEAD)
    );
    assert_eq!((w(W_LINK), w(W_POS)), (LINK, 0.5f32.to_bits()));
    assert_eq!(f32::from_bits(w(W_PRED)), 1.0, "h·v' = 0.05·20");
    // 2. Advanced by exactly ds: ok.
    run.step(&args(0.51), 20.0);
    let (c, _) = v.take();
    only(&c, &[(at(cr, K::Ok), 1), (at(cr, K::Records), 1)], "ok");
    // 3. Short in each bin: 0.95 m (> 1 mm only), 0.8 m (> 0.1 m),
    //    −0.5 m (> 1 m, backward); then long 2.0 m.
    let mut pos = 0.51f32;
    for (adv, bins) in [
        (0.0095f32, [1, 0, 0, 0]),
        (0.008, [1, 1, 0, 0]),
        (-0.005, [1, 1, 1, 1]),
    ] {
        pos += adv;
        run.step(&args(pos), 20.0);
        let (c, s) = v.take();
        only(
            &c,
            &[
                (at(cr, K::Short), bins[0]),
                (at(cr, K::ShortOver01), bins[1]),
                (at(cr, K::ShortOver1), bins[2]),
                (at(cr, K::Backward), bins[3]),
                (at(cr, K::Records), 1),
            ],
            "short",
        );
        let by = f32::from_bits(s.max[0]);
        assert!((by - (1.0 - 100.0 * adv)).abs() < 2e-3, "{adv}: {by}");
    }
    pos += 0.02;
    run.step(&args(pos), 20.0);
    let (c, s) = v.take();
    only(&c, &[(at(cr, K::Long), 1), (at(cr, K::Records), 1)], "long");
    assert!((f32::from_bits(s.max[CLASSES]) - 1.0).abs() < 2e-3);
    // 4. Direction 1 (toward 0): a fresh record, then ok and short.
    run.step(&args_at(LEAD, 321, 0.5, LINK, 1), 20.0);
    let (c, _) = v.take();
    only(
        &c,
        &[(at(cr, K::OtherLink), 1), (at(cr, K::Records), 1)],
        "dir changes",
    );
    assert_eq!(rec[W_FLAGS].load(Ordering::Relaxed), PRESENT | DIR1);
    run.step(&args_at(LEAD, 321, 0.49, LINK, 1), 20.0);
    let (c, _) = v.take();
    only(
        &c,
        &[(at(cr, K::Ok), 1), (at(cr, K::Records), 1)],
        "dir 1 ok",
    );
    run.step(&args_at(LEAD, 321, 0.49, LINK, 1), 20.0);
    let (c, _) = v.take();
    only(
        &c,
        &[
            (at(cr, K::Short), 1),
            (at(cr, K::ShortOver01), 1),
            (at(cr, K::Records), 1),
        ],
        "dir 1 held",
    );
    // 5. Not comparable, one reason each (the record is credited). `fk`
    //    = a fake whose `*pOut` holds the leader index of the call.
    let mut fk322 = Fake::new();
    fk322.set(FOL + FACTS.leader_slot, 322);
    let nc = |fk: &Fake, a: &[u32; ARGS], k: K, what: &str| {
        v.seq.substep(&v.cells);
        let r = (fk.read(), fk.table());
        let (lc, af) = (LeaderCells::new(), AfterTable::new());
        let d = verify_block(
            &v.scope(),
            false,
            &lc,
            &af,
            &r.0,
            &r.1,
            VEH,
            a,
            20.0f32.to_bits(),
            &run.s,
        );
        assert!(d.applied(), "{what}: credited");
        let (c, _) = v.take();
        only(&c, &[(at(cr, k), 1), (at(cr, K::Records), 1)], what);
    };
    nc(
        &fk322,
        &args_at(LEAD2, 322, 0.5, LINK, 1),
        K::OtherLeader,
        "other leader",
    );
    nc(
        &fk322,
        &args_at(LEAD, 322, 0.5, LINK, 1),
        K::Removed,
        "leader pointer",
    );
    nc(
        &fake,
        &args_at(LEAD, 321, 0.5, 5, 1),
        K::OtherLeader,
        "idx 322 -> 321",
    );
    nc(
        &fake,
        &args_at(LEAD, 321, 0.5, LINK, 1),
        K::OtherLink,
        "link 5 -> 4",
    );
    nc(
        &fake,
        &args_at(LEAD, 321, f32::NAN, LINK, 1),
        K::Unreadable,
        "NaN position",
    );
    // (The NaN call itself is evaluated and stored with its NaN position.)
    nc(
        &fake,
        &args_at(LEAD, 321, 0.5, LINK, 1),
        K::Unreadable,
        "stored NaN",
    );
    nc(
        &fake,
        &args_at(LEAD, 321, 0.5, 7, 1),
        K::OtherLink,
        "link 7",
    );
    // Link 7 is in range (count 8) but its table is unreadable.
    nc(
        &fake,
        &args_at(LEAD, 321, 0.5, 7, 1),
        K::Unreadable,
        "no table",
    );
    // Sequence: a known record, then an unknown sub-step; then a known
    // one after an unknown one; then a gap of one sub-step.
    run.step(&args(0.5), 20.0);
    let _ = v.take();
    v.seq.unknown(&v.cells);
    run.call(false, &args(0.51), 20.0);
    let (c, _) = v.take();
    only(
        &c,
        &[
            (at(cr, K::Sequence), 1),
            (at(cr, K::Records), 1),
            (UNKNOWN, 1),
        ],
        "call unknown",
    );
    nc(&fake, &args(0.52), K::Sequence, "record unknown");
    v.seq.substep(&v.cells);
    nc(&fake, &args(0.53), K::NotPreceding, "one sub-step skipped");
    // The follower's agent changed under the same transIdx.
    let mut other_fol = args(0.54);
    other_fol[1] = FOL + 0x1000;
    other_fol[7] = other_fol[1] + FACTS.leader_slot;
    let mut f2 = Fake::new();
    f2.set(other_fol[1] + FACTS.leader_slot, 321);
    for o in [FACTS.horizon, FACTS.length, FACTS.prev_gap] {
        f2.set(other_fol[1] + o, fake.read()(FOL + o));
    }
    let run2 = Run {
        fake: &f2,
        v: &v,
        cells: LeaderCells::new(),
        after: AfterTable::new(),
        s: settings(1.0),
    };
    run2.step(&other_fol, 20.0);
    let (c, _) = v.take();
    only(
        &c,
        &[(at(cr, K::Removed), 1), (at(cr, K::Records), 1)],
        "follower pointer",
    );
    // 6. Unreadable calls: a bad entry, an ABI doubt, a direction above
    //    1 (the record is cleared by the last two).
    let mut a = args(0.5);
    a[0] = 0x10;
    run.step(&a, 20.0);
    let (c, _) = v.take();
    only(&c, &[(UNREAD_CALL, 1)], "bad entry");
    let mut a = args(0.5);
    a[7] = FOL + 0x1c4;
    run.step(&a, 20.0);
    let (c, _) = v.take();
    only(&c, &[(UNREAD_CALL, 1)], "abi");
    run.step(&args(0.5), 20.0);
    let (c, _) = v.take();
    only(
        &c,
        &[(NO_RECORD, 1), (at(cr, K::Records), 1)],
        "cleared by the abi doubt",
    );
    run.step(&args_at(LEAD, 321, 0.5, LINK, 2), 20.0);
    let (c, _) = v.take();
    only(&c, &[(UNREAD_CALL, 1)], "dir 2");
    // 7. A call that computes no prediction (g <= 0) compares, then
    //    clears its record.
    run.step(&args(0.5), 20.0);
    let _ = v.take();
    run.step(&args(0.51), -1.0);
    let (c, _) = v.take();
    only(&c, &[(at(cr, K::Ok), 1)], "standstill compares");
    run.step(&args(0.52), 20.0);
    let (c, _) = v.take();
    only(&c, &[(NO_RECORD, 1), (at(cr, K::Records), 1)], "and clears");
}

#[test]
fn the_three_classes_and_the_guard_of_a_short() {
    let mut fake = Fake::new();
    let v = V::new();
    // Refused (lane change, bit 1, in the mask): short per guard bit.
    fake.set(LEAD + FACTS.flags, 0x1000);
    {
        let run = Run::new(&fake, &v, settings(1.0));
        let d = run.step(&args(0.5), 20.0);
        assert!(!d.applied() && d.refused == GUARD_LANE_CHANGE);
        run.step(&args(0.505), 20.0);
        let (c, s) = v.take();
        let rf = Class::Refused;
        only(
            &c,
            &[
                (NO_RECORD, 1),
                (at(rf, K::Records), 2),
                (at(rf, K::Short), 1),
                (at(rf, K::ShortOver01), 1),
                (GUARD_SHORT + 1, 1),
            ],
            "refused short, guard bit 1",
        );
        assert!((f32::from_bits(s.max[1]) - 0.5).abs() < 2e-3);
        assert_eq!(
            v.table.get(77).unwrap()[W_FLAGS].load(Ordering::Relaxed),
            PRESENT | Class::Refused as u32 | (GUARD_LANE_CHANGE << REFUSED_SHIFT)
        );
        // Two refusing bits: both counted.
        fake.set(LEAD + FACTS.flags, 0x1020);
    }
    {
        let run = Run::new(&fake, &v, settings(1.0));
        run.step(&args(0.5), 20.0);
        run.step(&args(0.5), 20.0);
        let (c, _) = v.take();
        assert_eq!(c[GUARD_SHORT], 1, "wait");
        assert_eq!(c[GUARD_SHORT + 1], 1, "lane change");
        assert_eq!(c[at(Class::Refused, K::Short)], 1);
        let _ = GUARD_WAIT;
    }
    // Other: probe (strength 0) never credits.
    fake.set(LEAD + FACTS.flags, 0);
    {
        let run = Run::new(&fake, &v, settings(0.0));
        let d = run.step(&args(0.5), 20.0);
        assert!(!d.applied());
        run.step(&args(0.51), 20.0);
        let (c, _) = v.take();
        only(
            &c,
            &[
                (NO_RECORD, 1),
                (at(Class::Other, K::Records), 2),
                (at(Class::Other, K::Ok), 1),
            ],
            "probe: other",
        );
    }
    // Other: a stopped leader (C = 0): ds 0, it stays: ok.
    fake.set(LEAD + FACTS.speed, 0);
    fake.set(LEAD + FACTS.target, 0);
    {
        let run = Run::new(&fake, &v, settings(1.0));
        run.step(&args(0.5), 20.0);
        run.step(&args(0.5), 20.0);
        let (c, _) = v.take();
        only(
            &c,
            &[
                (NO_RECORD, 1),
                (at(Class::Other, K::Records), 2),
                (at(Class::Other, K::Ok), 1),
            ],
            "stopped leader",
        );
    }
    // Mode floor: ds = h·(v − decel·h) = 0.05·19.75, named in the line.
    let fake = Fake::new();
    let mut s = settings(1.0);
    s.mode = CreditMode::Floor;
    let run = Run::new(&fake, &v, s);
    run.step(&args(0.5), 20.0);
    let p = f32::from_bits(v.table.get(77).unwrap()[W_PRED].load(Ordering::Relaxed));
    assert_eq!(p, 0.05f32 * (20.0 - 5.0 * 0.05));
    run.step(&args(0.509_875), 20.0);
    let (c, s) = v.take();
    assert_eq!(c[at(Class::Credited, K::Ok)], 1);
    assert!(
        VerifyReport {
            s: &s,
            mode: CreditMode::Floor
        }
        .to_string()
        .starts_with("ds = h*v' of mode floor, tol 1 mm;")
    );
}

#[test]
fn a_split_2_frame_and_off_blocks_compare_in_both_phases() {
    let fake = Fake::new();
    let v = V::new();
    let run = Run::new(&fake, &v, settings(1.0));
    // Frame 1: a pass-through with dt 0.05 (one sub-step).
    v.seq.pass(0.05, &v.cells);
    run.call(false, &args(0.5), 20.0);
    // Frame 2: split 2 (two pieces of 0.05): two known sub-steps; the
    // follower calls in both.
    v.seq.substep(&v.cells);
    run.call(false, &args(0.51), 20.0);
    v.seq.substep(&v.cells);
    run.call(false, &args(0.52), 20.0);
    // Frame 3: split 2, the follower calls only in the second piece:
    // its record is two sub-steps old.
    v.seq.substep(&v.cells);
    v.seq.substep(&v.cells);
    run.call(false, &args(0.54), 20.0);
    // Frame 4: a pass-through with dt 0.15 (two sub-steps, unknown), then
    // frame 5 (dt 0.05): the record is unknown, then known again.
    v.seq.pass(0.15, &v.cells);
    run.call(false, &args(0.56), 20.0);
    v.seq.pass(0.05, &v.cells);
    run.call(false, &args(0.57), 20.0);
    v.seq.pass(0.05, &v.cells);
    run.call(false, &args(0.58), 20.0);
    let (c, _) = v.take();
    let cr = Class::Credited;
    only(
        &c,
        &[
            (NO_RECORD, 1),
            (at(cr, K::Records), 7),
            (at(cr, K::Ok), 3),
            (at(cr, K::NotPreceding), 1),
            (at(cr, K::Sequence), 2),
            (SUBSTEPS, 7),
            (UNKNOWN, 1),
        ],
        "split 2",
    );
    // OFF block of a credit run: the result untouched (alt_off), but the
    // probe evaluation records (class other) and compares.
    let d = {
        v.seq.substep(&v.cells);
        run.call(true, &args(0.59), 20.0)
    };
    assert_eq!(d, Decision::default(), "OFF: untouched");
    assert_eq!(run.cells.get(LeaderCell::AltOff), 1, "one OFF call");
    v.seq.substep(&v.cells);
    run.call(true, &args(0.6), 20.0);
    v.seq.substep(&v.cells);
    run.call(false, &args(0.61), 20.0);
    let (c, _) = v.take();
    only(
        &c,
        &[
            (at(cr, K::Ok), 1),
            (at(Class::Other, K::Records), 2),
            (at(Class::Other, K::Ok), 2),
            (at(cr, K::Records), 1),
            (SUBSTEPS, 3),
        ],
        "OFF and ON",
    );
}

#[test]
fn verify_changes_no_decision_and_no_leader_counter() {
    let fake = Fake::new();
    let v = V::new();
    v.scope().arm();
    let mut bad = args(0.5);
    bad[7] = FOL + 0x1c4;
    let calls: [(f32, [u32; ARGS]); 9] = [
        (20.0, args(0.5)),
        (40.505, args(0.51)),
        (5.0, args(0.5)),
        (-1.0, args(0.5)),
        (-4.0, args(0.5)),
        (0.0, args(0.5)),
        (f32::NAN, args(0.5)),
        (-7.5, bad),
        (f32::from_bits(FACTS.flt_max_bits), args(0.5)),
    ];
    for c in [1.0f32, 0.5, 0.0] {
        for mode in [CreditMode::Next, CreditMode::Current, CreditMode::Floor] {
            for off in [false, true] {
                let s = Settings {
                    mode,
                    ..settings(c)
                };
                let (ca, aa) = (LeaderCells::new(), AfterTable::new());
                let (cb, ab) = (LeaderCells::new(), AfterTable::new());
                for (g, a) in &calls {
                    v.seq.substep(&v.cells);
                    let r = (fake.read(), fake.table());
                    let x = evaluate_block(off, &ca, &aa, &r.0, &r.1, VEH, a, g.to_bits(), &s);
                    let y = verify_block(
                        &v.scope(),
                        off,
                        &cb,
                        &ab,
                        &r.0,
                        &r.1,
                        VEH,
                        a,
                        g.to_bits(),
                        &s,
                    );
                    assert_eq!(x.encode(), y.encode());
                    assert_eq!(format!("{x:?}"), format!("{y:?}"));
                }
                assert_eq!(ca.take(), cb.take(), "c {c} {mode:?} off {off}");
                assert_eq!(aa.swap(77, false), ab.swap(77, false));
            }
        }
    }
}

#[test]
fn fold_delta_lines_and_the_limit() {
    let fake = Fake::new();
    let v = V::new();
    let run = Run::new(&fake, &v, settings(1.0));
    run.step(&args(0.5), 20.0);
    run.step(&args(0.51), 20.0);
    run.step(&args(0.515), 20.0);
    v.scope().fold();
    let s0 = v.stats.snapshot();
    assert_eq!(s0.of(Class::Credited, K::Records), 3);
    assert_eq!(s0.compared(Class::Credited), 2);
    let m0 = f32::from_bits(s0.max[0]);
    assert!((m0 - 0.5).abs() < 2e-3);
    let line = VerifyReport {
        s: &s0,
        mode: CreditMode::Next,
    }
    .to_string();
    assert_eq!(
        line,
        format!(
            "ds = h*v' of mode next, tol 1 mm; sub-steps 3 (unknown 0); no record 1, unreadable call 0; credited: records 3, ok 1, short 1 (>0.1 m 1, >1 m 0, backward 0, max {m0:.3} m), long 0 (max none m), n/c: sequence 0, not preceding 0, other leader 0, other link/dir 0, removed 0, unreadable 0; refused: records 0, ok 0, short 0 (>0.1 m 0, >1 m 0, backward 0, max none m), long 0 (max none m), n/c: sequence 0, not preceding 0, other leader 0, other link/dir 0, removed 0, unreadable 0; other: records 0, ok 0, short 0 (>0.1 m 0, >1 m 0, backward 0, max none m), long 0 (max none m), n/c: sequence 0, not preceding 0, other leader 0, other link/dir 0, removed 0, unreadable 0; refused short by guard: wait 0, lane change 0, stop line binding 0, released 0, arrival 0, lot drive 0, lane end 0, stop point in reach 0, stop mode w/o bit 2 0, bits 17/18/24 0, in box 0"
        )
    );
    // The hour: a delta and the hour's own maxima.
    assert_eq!(v.stats.take_hour_max(), s0.max);
    assert_eq!(v.stats.take_hour_max(), [0; VMAX], "a new hour");
    run.step(&args(0.53), 20.0);
    v.scope().fold();
    let s1 = v.stats.snapshot();
    let mut d = s1.delta(&s0);
    d.max = v.stats.take_hour_max();
    assert_eq!(d.of(Class::Credited, K::Records), 1);
    assert_eq!(d.of(Class::Credited, K::Long), 1);
    assert_eq!(d.of(Class::Credited, K::Short), 0);
    assert_eq!(d.max[0], 0, "no short this hour");
    assert!((f32::from_bits(d.max[CLASSES]) - 0.5).abs() < 2e-3);
    assert_eq!(s1.max[0], s0.max[0], "the run keeps its maximum");
    // The limit: every counter at u64::MAX, the maxima at f32::MAX.
    let full = VerifySnapshot {
        counts: [u64::MAX; VCOUNTS],
        max: [f32::MAX.to_bits(); VMAX],
    };
    let line = format!(
        "leader_credit verify hour (game min {} -> {}): {}",
        u32::MAX,
        u32::MAX,
        VerifyReport {
            s: &full,
            mode: CreditMode::Current
        }
    );
    assert!(line.len() < 2048, "{}", line.len());
    assert!(line.contains("max 3.403e38 m"));
    let rule = InstallRule {
        mode: CreditMode::Next,
        sequence: true,
    }
    .to_string();
    assert!(rule.contains("acceptance: short among credited = 0"));
    assert!(rule.len() < 2048);
    let no_seq = InstallRule {
        mode: CreditMode::Next,
        sequence: false,
    }
    .to_string();
    assert!(no_seq.contains("NOT installed"));
    // Reset clears everything.
    v.scope().reset();
    assert!(!v.scope().is_on());
    assert_eq!(v.stats.snapshot(), VerifySnapshot::default());
    assert!(
        v.table
            .recs
            .iter()
            .all(|r| r.iter().all(|w| w.load(Ordering::Relaxed) == 0))
    );
    assert_eq!(v.seq.current(), 0);
    let _ = AFTER_KEYS;
}

#[test]
fn credit_alt_0_credits_off_blocks_and_fills_both_phases() {
    use crate::alt_block::{OFF, ON};
    use LeaderCell as C;
    assert!(credit_off(true, true));
    assert!(!credit_off(false, true));
    assert!(!credit_off(true, false) && !credit_off(false, false));
    static ST: LeaderState = LeaderState::new();
    static ID: FastIdent = FastIdent::new();
    static CE: LeaderCells = LeaderCells::new();
    static AF: AfterTable = AfterTable::new();
    static SS: LeaderStats = LeaderStats::new();
    let sc = LeaderScope {
        state: &ST,
        ident: &ID,
        cells: &CE,
        after: &AF,
        stats: &SS,
    };
    const CAR: u32 = 0x54AB_DF8C;
    ID.bind(CAR);
    let s = settings(1.0);
    let fake = Fake::new();
    let calls: [(f32, [u32; ARGS]); 3] =
        [(20.0, args(0.5)), (40.505, args(0.5)), (-4.0, args(0.5))];
    let mut snaps = Vec::new();
    for credit_alt in [false, true] {
        sc.arm(&s);
        sc.observe(0x0300_0000, CAR, 7);
        for frame in 0..8u32 {
            let off = frame % 2 == 1;
            assert!(sc.begin(0x0300_0000, 7, false));
            for (g, a) in &calls {
                let d = evaluate_block(
                    credit_off(credit_alt, off),
                    &CE,
                    &AF,
                    &fake.read(),
                    &fake.table(),
                    VEH,
                    a,
                    g.to_bits(),
                    &s,
                );
                // ALT=0: every call with g > 0 is credited, OFF included.
                assert_eq!(d.applied(), *g > 0.0 && (!credit_alt || !off));
            }
            sc.end_phase(true, Some(off));
        }
        snaps.push(SS.snapshot());
    }
    let (t0, t1) = (snaps[0], snaps[1]);
    // ALT=0: 8 frames × (an Add, a Drop, an overlap); both phases full.
    assert_eq!(t0.n(C::AltOff), 0);
    assert_eq!(t0.n(C::Credited), 16);
    assert_eq!((t0.n(C::ValueAdds), t0.n(C::Flips)), (8, 8));
    assert_eq!(t0.phase[ON], [8, 4, 4, 12]);
    assert_eq!(t0.phase[OFF], [8, 4, 4, 12]);
    assert_eq!(t0.evaluated_full(s.c), 16, "nothing subtracted");
    assert_eq!(t0.leader_mm, 16 * 1000);
    for (k, cell) in PHASE_CELLS.iter().enumerate() {
        assert_eq!(t0.n(*cell), t0.phase[ON][k] + t0.phase[OFF][k]);
    }
    let line = LeaderReport { s: &t0, cfg: s }.to_string();
    assert!(
        line.contains("evaluated 16, mean leader h*v' 1.0000 m;"),
        "{line}"
    );
    assert!(
        GuardReport { s: &t0, cfg: s }
            .to_string()
            .starts_with("mask 0xfff; leader tests seen on 16 evaluated")
    );
    assert_eq!(
        LeaderAlt { on: true, s: &t0 }.to_string(),
        "; on: evaluated 8, gaps <0 4, <-G 4, min gap -4.000 m, leader 12 ; off: evaluated 8, gaps <0 4, <-G 4, min gap -4.000 m, leader 12"
    );
    // ALT=1 (default): today's behaviour: OFF calls take alt_off.
    assert_eq!(t1.n(C::AltOff), 12);
    assert_eq!(t1.n(C::Credited), 8);
    assert_eq!(t1.phase[OFF], [8, 4, 4, 12], "the §36.29 gap classes");
    assert_eq!(t1.evaluated_full(s.c), 8, "OFF subtracted as before");
    sc.disarm();
    ID.unbind();
}
