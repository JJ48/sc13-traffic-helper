use core::cell::RefCell;
use std::collections::HashMap;

use super::*;

/// A fake memory of words (unknown addresses read 0).
#[derive(Default)]
struct Mem(RefCell<HashMap<u32, u32>>);

impl Mem {
    fn set(&self, a: u32, v: u32) {
        self.0.borrow_mut().insert(a, v);
    }
    fn get(&self, a: u32) -> u32 {
        self.0.borrow().get(&a).copied().unwrap_or(0)
    }
}

/// One test instance of the whole state (statics of the calling test).
macro_rules! delay {
    () => {{
        static STATE: DelayState = DelayState::new();
        static IDENT: FastIdent = FastIdent::new();
        static CLOCK: HeadwayClock = HeadwayClock::new();
        static H: AtomicU32 = AtomicU32::new(0);
        static RECS: Recs = Recs::new();
        static HINT: Hint = Hint::new();
        static CUR: Current = Current::new();
        static EC: ExitCall = ExitCall::new();
        static CELLS: DelayCells = DelayCells::new();
        static STATS: DelayStats = DelayStats::new();
        static LA: crate::late_admission::Late = crate::late_admission::Late::new();
        static FLOW: flow::Flow = flow::Flow::new();
        static UB: crate::micro_step::unblock::Walk = crate::micro_step::unblock::Walk::new();
        let d = Delay {
            state: &STATE,
            ident: &IDENT,
            clock: &CLOCK,
            h_stamp: &H,
            recs: &RECS,
            hint: &HINT,
            cur: &CUR,
            ec: &EC,
            cells: &CELLS,
            stats: &STATS,
            la: &LA,
            flow: &FLOW,
            ub: &UB,
        };
        d.arm();
        d
    }};
}

/// A fake car: agent `a`, entry `e` with `transIdx` `ti`.
struct Car {
    a: u32,
    e: u32,
}

impl Car {
    fn new(m: &Mem, a: u32, e: u32, ti: u32) -> Self {
        m.set(e + FACTS.trans_idx, ti);
        Self { a, e }
    }
    fn state(&self, m: &Mem, flags: u32, v: f32, t: f32) {
        m.set(self.a + FACTS.flags, flags);
        m.set(self.a + FACTS.speed, v.to_bits());
        m.set(self.a + FACTS.stood, t.to_bits());
    }
}

/// The registers of pass C for `car` (`esi` = agent, `ebx` = entry) and
/// `eax`.
fn regs_c(car: &Car, eax: u32) -> Regs {
    Regs {
        esi: car.a,
        ebx: car.e,
        eax,
        ..Regs::default()
    }
}

/// One `0x733ada` call: `v0` / `t` before, `v1` / `flags` after.
fn speed(d: &Delay<'_>, m: &Mem, car: &Car, flags: u32, v0: f32, t: f32, v1: f32) -> u8 {
    car.state(m, flags, v1, 0.0);
    d.on_move(
        &|a| m.get(a),
        car.a,
        car.a,
        car.e,
        t.to_bits(),
        v0.to_bits(),
    )
}

#[test]
fn setting_parses_and_refuses_the_owners_of_the_serial_site() {
    use crate::car_step::CarStepConfig;
    let env = |v: Option<&'static str>| {
        move |k: &str| {
            (k == DELAY_COUNT_ENV)
                .then_some(v)
                .flatten()
                .map(String::from)
        }
    };
    let plain = CarStepConfig::default();
    assert_eq!(
        DelayConfig::from_env(env(None), &plain),
        Ok(DelayConfig::OFF)
    );
    assert_eq!(
        DelayConfig::from_env(env(Some("0")), &plain),
        Ok(DelayConfig::OFF)
    );
    assert_eq!(
        DelayConfig::from_env(env(Some(" 1 ")), &plain),
        Ok(DelayConfig { requested: true })
    );
    for bad in ["2", "on", "", "yes"] {
        let e = DelayConfig::from_env(env(Some(bad)), &plain).unwrap_err();
        assert_eq!(e.problem, DelayEnvProblem::Value);
        assert_eq!(
            e.to_string(),
            format!("SC13_DELAY_COUNT={bad:?}: expected 0 or 1")
        );
    }
    let extra = CarStepConfig {
        extra: Some(2),
        ..plain
    };
    assert_eq!(
        DelayConfig::from_env(env(Some("1")), &extra)
            .unwrap_err()
            .to_string(),
        "SC13_DELAY_COUNT=\"1\": not valid with SC13_CAR_STEP_EXTRA (an extra piece runs the pre-pass call #6 0x7360b7, where the sub-step serial is kept, without moving a car)"
    );
    assert_eq!(
        DelayConfig::from_env(env(Some("0")), &extra),
        Ok(DelayConfig::OFF),
        "0 is accepted with anything"
    );
    let timers = CarStepConfig {
        part_time: true,
        ..plain
    };
    assert_eq!(
        DelayConfig::from_env(env(Some("1")), &timers)
            .unwrap_err()
            .to_string(),
        "SC13_DELAY_COUNT=\"1\": not valid with SC13_CAR_STEP_PART_TIME (both put their own stub at the pre-pass call #6 0x7360b7)"
    );
    let parts = CarStepConfig {
        two_rate: crate::two_rate::PARTS_FORM | crate::two_rate::MODE_NONE,
        ..plain
    };
    assert_eq!(
        DelayConfig::from_env(env(Some("1")), &parts)
            .unwrap_err()
            .problem,
        DelayEnvProblem::TwoRateParts
    );
    // Two-rate classes without the parts form, the census, the sleep and
    // the max step are accepted.
    let ok = CarStepConfig {
        two_rate: crate::two_rate::CLASS_FLOW,
        frozen_count: true,
        sleep: crate::car_sleep::SLEEP_VERIFY,
        ..plain
    };
    assert!(
        DelayConfig::from_env(env(Some("1")), &ok)
            .unwrap()
            .requested
    );
}

#[test]
fn bins_bits_and_stamps() {
    let want = [0, 0, 1, 2, 3, 4, 4, 4, 4, 5, 5];
    for (n, w) in (0u32..).zip(want) {
        assert_eq!(lag_bin(n), w, "{n}");
    }
    assert_eq!(lag_bin(u32::MAX), 5);
    assert_eq!(LAG_NAMES[lag_bin(8)], "5-8");
    assert_eq!(LAG_NAMES[lag_bin(9)], "9+");
    assert_eq!(stamps_of(1.0), 65_536);
    assert_eq!(stamps_of(0.0125), 819);
    assert_eq!(stamps_of(-1.0), 0);
    assert_eq!(stamps_of(f32::NAN), 0);
    assert_eq!(stamps_of(1e9), 1 << 30);
    assert!(positive(1.0f32.to_bits()) && positive(1));
    assert!(positive(f32::INFINITY.to_bits()));
    for v in [0.0f32, -0.0, -1.0, f32::NAN] {
        assert!(!positive(v.to_bits()), "{v}");
    }
    // The snap: only with bit 0, up to 0.5 inclusive.
    assert!(!moved(1, 0.5f32.to_bits()));
    assert!(moved(1, 0.500_001f32.to_bits()));
    assert!(moved(0, 0.5f32.to_bits()));
    assert!(moved(0, 0.01f32.to_bits()));
    assert!(!moved(0, 0.0f32.to_bits()));
    assert!(!moved(0x14, 0.0f32.to_bits()));
    assert_eq!(snapped(1, 0.25f32.to_bits()), 0);
    assert_eq!(snapped(0, 0.25f32.to_bits()), 0.25f32.to_bits());
    // The sites follow the profile table.
    assert_eq!(crate::profiles::DELAY_SITES.len(), SITES);
    for (i, s) in Site::ALL.iter().enumerate() {
        assert_eq!(*s as usize, i);
        assert_eq!(Site::from_word(i as u32), Some(*s));
    }
    assert_eq!(Site::from_word(SITES as u32), None);
    for k in 0..KINDS as u32 {
        assert_eq!(Kind::from_word(k) as u32, k);
    }
    assert_eq!(Kind::from_word(99), Kind::Unknown);
}

#[test]
fn releases_by_kind_and_path_and_the_first_move() {
    let d = delay!();
    let m = Mem::default();
    let rd = |a| m.get(a);
    let c1 = Car::new(&m, 0x0100_0000, 0x0200_0000, 7);
    let c2 = Car::new(&m, 0x0100_1000, 0x0200_0100, 8);
    // Sub-step 1 (h = 0.0125 dt = 1.5 game s).
    d.substep(0.0125f32.to_bits());
    assert_eq!(
        d.now().0,
        2,
        "the serial starts at 1, the first sub-step is 2"
    );
    // Car 1 stands at a green: the green test says go (al == 0), the
    // crossing test finds it not over the line (al == 0): bit 9.
    let _ = d.post(&rd, Site::Green, &regs_c(&c1, 0), 0);
    assert_eq!(d.cells.get(C_HINT + Kind::Green as usize), 1);
    let _ = d.post(&rd, Site::Cross, &regs_c(&c1, 0), 0);
    assert_eq!(d.cells.get(C_REL + Kind::Green as usize), 1);
    assert_eq!(d.cells.get(C_REL_PATH + Path::Bit9 as usize), 1);
    assert_eq!(d.recs.open(7), OPEN_REL);
    assert_eq!(d.hint.agent.load(Ordering::Relaxed), 0, "consumed");
    // Car 2: a green that stays red (al != 0) gives no hint; then the
    // crossing test without a hint: kind unknown, path box (al != 0).
    let _ = d.post(&rd, Site::Green, &regs_c(&c2, 1), 0);
    assert_eq!(d.cells.get(C_HINT + Kind::Green as usize), 1);
    let _ = d.post(&rd, Site::Cross, &regs_c(&c2, 1), 0);
    assert_eq!(d.cells.get(C_REL + Kind::Unknown as usize), 1);
    assert_eq!(d.cells.get(C_REL_PATH + Path::Box as usize), 1);
    // Sub-step 2: car 1 does not move yet (v' = 0), car 2 moves in its box.
    d.substep(0.0125f32.to_bits());
    assert_eq!(
        speed(&d, &m, &c1, 0x201, 0.0, 0.3, 0.0),
        OPEN_REL | OPEN_STAND
    );
    assert_eq!(speed(&d, &m, &c2, 0x400, 0.0, 0.25, 11.0), 0);
    assert_eq!(d.cells.get(C_MOVED + Kind::Unknown as usize), 1);
    assert_eq!(
        d.cells.get(C_LAG_KIND + Kind::Unknown as usize * LAG_BINS),
        1,
        "1 sub-step"
    );
    assert_eq!(d.cells.get(C_LAG_PATH + Path::Box as usize * LAG_BINS), 1);
    assert_eq!(
        d.cells.get(C_STOOD_T + Kind::Unknown as usize),
        16_384,
        "0.25 dt"
    );
    // Released in sub-step 1, moved in sub-step 2: 819 stamps (one h).
    assert_eq!(d.cells.get(C_WAIT_T + Kind::Unknown as usize), 819);
    // Sub-steps 3 and 4: car 1 moves in 4 (a 3-sub-step wait); with bit 0
    // and v' = 0.5 it is snapped in 3.
    d.substep(0.0125f32.to_bits());
    assert_eq!(
        speed(&d, &m, &c1, 0x201, 0.0, 0.3, 0.5),
        OPEN_REL | OPEN_STAND,
        "snapped"
    );
    d.substep(0.0125f32.to_bits());
    assert_eq!(speed(&d, &m, &c1, 0x200, 0.0, 0.35, 11.1), 0);
    let g = Kind::Green as usize;
    assert_eq!(d.cells.get(C_MOVED + g), 1);
    assert_eq!(d.cells.get(C_LAG_KIND + g * LAG_BINS + 2), 1, "3 sub-steps");
    assert_eq!(
        d.cells.get(C_LAG_PATH + Path::Bit9 as usize * LAG_BINS + 2),
        1
    );
    assert_eq!(d.cells.get(C_WAIT_T + g), 3 * 819, "stamps 3276 - 819");
    assert_eq!(d.cells.get(C_STOOD_T + g), stamps_of(0.35));
    assert_eq!(d.recs.open(7), 0);
    // The other kinds and their conditions.
    let c3 = Car::new(&m, 0x0100_2000, 0x0200_0200, 9);
    let reg_args = |car: &Car, eax: u32| Regs {
        args: [car.e, car.a, 3, 1, 0, 0, 0, 0],
        ..regs_c(car, eax)
    };
    for (site, kind, yes, no) in [
        (Site::Yield, Kind::Yield, 0, 1),
        (Site::StopNoOpp, Kind::StopNoOpp, u32::MAX, 5),
        (Site::StopEmpty, Kind::StopEmpty, u32::MAX, 0),
    ] {
        let _ = d.post(&rd, site, &regs_c(&c3, no), 0);
        assert_eq!(d.hint.agent.load(Ordering::Relaxed), 0, "{site:?}: no hint");
        let _ = d.post(&rd, site, &regs_c(&c3, yes), 0);
        assert_eq!(d.cells.get(C_HINT + kind as usize), 1, "{site:?}");
        let _ = d.post(&rd, Site::Cross, &regs_c(&c3, 0), 0);
        assert_eq!(d.cells.get(C_REL + kind as usize), 1, "{site:?}");
    }
    assert_eq!(
        d.cells.get(C_OVERWRITE),
        2,
        "two releases while one was pending"
    );
    // All-way: al != 0 releases; the agent is the argument; ebx / esi are
    // checked against the arguments.
    let _ = d.post(&rd, Site::Allway, &reg_args(&c3, 0), 0);
    assert_eq!(d.cells.get(C_HINT + Kind::Allway as usize), 0);
    let _ = d.post(&rd, Site::Allway, &reg_args(&c3, 1), 0);
    assert_eq!(d.cells.get(C_HINT + Kind::Allway as usize), 1);
    assert_eq!(d.cells.get(C_REG_NOT_ARG), 0);
    let _ = d.post(
        &rd,
        Site::Allway,
        &Regs {
            esi: 5,
            ..reg_args(&c3, 0)
        },
        0,
    );
    assert_eq!(d.cells.get(C_REG_NOT_ARG), 1);
    // A hint of another agent does not name the release.
    let _ = d.post(&rd, Site::Allway, &reg_args(&c3, 1), 0);
    let _ = d.post(&rd, Site::Cross, &regs_c(&c2, 0), 0);
    assert_eq!(d.cells.get(C_REL + Kind::Unknown as usize), 2);
    // A hint of an earlier sub-step does not either.
    let _ = d.post(&rd, Site::Allway, &reg_args(&c3, 1), 0);
    d.substep(0.0125f32.to_bits());
    let _ = d.post(&rd, Site::Cross, &regs_c(&c3, 0), 0);
    assert_eq!(d.cells.get(C_REL + Kind::Unknown as usize), 3);
    // Right turn on red: al == 0 bit 9, al != 0 box; merge: al == 0 only.
    let _ = d.post(&rd, Site::Rtor, &regs_c(&c2, 1), 0);
    assert_eq!(d.cells.get(C_REL + Kind::Rtor as usize), 1);
    let _ = d.post(&rd, Site::Merge, &reg_args(&c2, 1), 0);
    assert_eq!(d.cells.get(C_REL + Kind::Merge as usize), 0, "blocked");
    let _ = d.post(&rd, Site::Merge, &reg_args(&c2, 0), 0);
    assert_eq!(d.cells.get(C_REL + Kind::Merge as usize), 1);
    assert_eq!(d.cells.get(C_REL_PATH + Path::Free as usize), 1);
    // Every post body returns the original's eax.
    for s in Site::ALL {
        assert_eq!(d.post(&rd, s, &regs_c(&c1, 0xABCD_EF01), 0), 0xABCD_EF01);
    }
}

#[test]
fn stale_releases_identity_and_the_checks() {
    let d = delay!();
    let m = Mem::default();
    let rd = |a| m.get(a);
    let c1 = Car::new(&m, 0x0100_0000, 0x0200_0000, 3);
    d.substep(0.0125f32.to_bits());
    let _ = d.post(&rd, Site::Rtor, &regs_c(&c1, 0), 0);
    // 65 sub-steps without a move: the first move then counts as stale.
    for _ in 0..65 {
        d.substep(0.0125f32.to_bits());
    }
    let _ = speed(&d, &m, &c1, 0x200, 0.0, 1.0, 5.0);
    assert_eq!(d.cells.get(C_STALE + Kind::Rtor as usize), 1);
    assert_eq!(d.cells.get(C_MOVED + Kind::Rtor as usize), 0);
    // A release never followed by a move: the sweep at a multiple of 256.
    let _ = d.post(&rd, Site::Rtor, &regs_c(&c1, 0), 0);
    while d.now().0 % SWEEP_EVERY != 0 {
        d.substep(0.0125f32.to_bits());
    }
    assert_eq!(d.cells.get(C_STALE + Kind::Rtor as usize), 2);
    assert_eq!(d.recs.open(3), 0);
    // Another agent under the same transIdx takes the record over and
    // drops its pending release as stale.
    let _ = d.post(&rd, Site::Rtor, &regs_c(&c1, 0), 0);
    let other = Car {
        a: 0x0100_5000,
        e: c1.e,
    };
    let _ = speed(&d, &m, &other, 0, 0.0, 0.0, 0.0);
    assert_eq!(d.cells.get(C_IDENTITY), 1);
    assert_eq!(d.cells.get(C_STALE + Kind::Rtor as usize), 3);
    assert_eq!(d.recs.rec(3).unwrap().get(R_AGENT), other.a);
    // A transIdx beyond the table, a bad entry, esi != A.
    let far = Car::new(&m, 0x0100_6000, 0x0200_6000, MAX_IDX);
    let _ = speed(&d, &m, &far, 0, 1.0, 0.0, 1.0);
    let neg = Car::new(&m, 0x0100_7000, 0x0200_7000, u32::MAX);
    let _ = d.post(&rd, Site::Rtor, &regs_c(&neg, 0), 0);
    assert_eq!(d.cells.get(C_INDEX_OVER), 2);
    let _ = d.on_move(&rd, c1.a, c1.a, 0x10, 0, 0);
    let _ = d.post(
        &rd,
        Site::Rtor,
        &Regs {
            ebx: 0x0200_0002,
            ..regs_c(&c1, 0)
        },
        0,
    );
    assert_eq!(d.cells.get(C_BAD_PTR), 2);
    let _ = d.on_move(&rd, c1.a, 0x0999_0000, c1.e, 0, 0);
    assert_eq!(d.cells.get(C_ESI_NOT_A), 1);
    assert_eq!(d.cur.agent.load(Ordering::Relaxed), c1.a);
    assert_eq!(d.cur.ti.load(Ordering::Relaxed), 3);
}

#[test]
fn fold_delta_lines_and_the_scope() {
    let d = delay!();
    d.substep(0.0125f32.to_bits());
    d.substep(f32::NAN.to_bits());
    assert_eq!(d.cells.get(C_SUBSTEPS), 2);
    assert_eq!(d.cells.get(C_SUBSTEP_T), 819, "a NaN step adds no time");
    // The scope: not armed or not the cartraffic frame -> not begun.
    d.ident.bind(7);
    let _ = d.ident.observe(0x5000, 7, 11);
    assert!(!d.begin(0x6000, 11, false));
    assert!(d.begin(0x5000, 11, true), "tripped: begun, not active");
    assert_eq!(d.state.active.load(Ordering::Relaxed), 0);
    assert!(d.begin(0x5000, 11, false));
    assert_eq!(d.state.active.load(Ordering::Relaxed), 1);
    d.end(true);
    assert_eq!(d.state.active.load(Ordering::Relaxed), 0);
    let s = d.stats.snapshot();
    assert_eq!(s.frames, 1);
    assert_eq!(s.get(C_SUBSTEPS), 2);
    assert_eq!(d.cells.get(C_SUBSTEPS), 0, "taken");
    d.cells.bump(C_SUBSTEPS);
    d.end(true);
    let s2 = d.stats.snapshot();
    let dd = s2.delta(&s);
    assert_eq!((dd.frames, dd.get(C_SUBSTEPS)), (1, 1));
    assert_eq!(
        format!("{}", MainLine(&dd)),
        "frames 1; car sub-steps 1 (game s 0.0); releases 0, first moves 0, stale 0, overwritten 0; speed-update bodies 0; checks: index overflow 0, identity 0, esi != A 0, reg != arg 0, bad ptr 0; pass-throughs inactive/thread/other this 0/0/0"
    );
    d.disarm();
    assert!(!d.begin(0x5000, 11, false));
    d.unbind();
    assert_eq!(d.now().0, 1);
    assert_eq!(
        d.stats.snapshot().frames,
        2,
        "the totals stay for the drain line"
    );
    // Every line fits with every counter at u64::MAX.
    let big = DelaySnapshot::all(u64::MAX);
    for (what, line) in [
        ("main", format!("{}", MainLine(&big))),
        ("release", format!("{}", ReleaseLine(&big, 0..KINDS_LINE_1))),
        (
            "release more",
            format!("{}", ReleaseLine(&big, KINDS_LINE_1..KINDS)),
        ),
        ("path", format!("{}", PathLine(&big))),
        ("install", format!("{}", InstallLine(0))),
        ("install 2", format!("{}", InstallLine(1))),
    ] {
        // The log prefix (time, tag, the hour words) takes under 100 bytes.
        assert!(line.len() < 1_900, "{what}: {} bytes", line.len());
    }
    let zero = DelaySnapshot::default();
    let r = format!("{}", ReleaseLine(&zero, 0..KINDS_LINE_1));
    assert!(r.contains("; green 0/0/0/0 [0 0 0 0 0 0] n/a n/a;"), "{r}");
    assert!(
        r.ends_with("; stop2 no-opp 0/0/0/0 [0 0 0 0 0 0] n/a n/a"),
        "{r}"
    );
    let r2 = format!("{}", ReleaseLine(&zero, KINDS_LINE_1..KINDS));
    assert!(
        !r2.contains("green") && r2.contains("; stop2 empty 0/0/0/0"),
        "{r2}"
    );
    assert!(
        r2.ends_with("; unknown 0/0/0/0 [0 0 0 0 0 0] n/a n/a"),
        "{r2}"
    );
    let p = format!("{}", PathLine(&zero));
    assert!(p.ends_with("; free 0/0 [0 0 0 0 0 0] n/a"), "{p}");
}

/// One streak end's cells: (count, length bins, lost bins, lost sum, time).
fn end_cells(
    d: &Delay<'_>,
    c: usize,
    end: End,
) -> (u32, [u32; LEN_BINS], [u32; LOST_BINS], u32, u32) {
    let at = c + end as usize * STREAK_CELLS;
    let g = |i| d.cells.get(i);
    (
        g(at),
        core::array::from_fn(|i| g(at + 1 + i)),
        core::array::from_fn(|i| g(at + 1 + LEN_BINS + i)),
        g(at + 1 + LEN_BINS + LOST_BINS),
        g(at + 2 + LEN_BINS + LOST_BINS),
    )
}

#[test]
fn bins_of_item_2() {
    for (n, w) in [(0, 0), (1, 0), (2, 1), (3, 2), (4, 3), (99, 3)] {
        assert_eq!(len_bin(n), w, "{n}");
    }
    for (m, w) in [
        (0, 0),
        (9, 0),
        (10, 1),
        (49, 1),
        (50, 2),
        (149, 2),
        (150, 3),
        (299, 3),
        (300, 4),
    ] {
        assert_eq!(lost_bin(m), w, "{m}");
    }
    assert_eq!(whole(10.4f32.to_bits()), 10);
    assert_eq!(whole(10.5f32.to_bits()), 11);
    assert_eq!(whole(0.4f32.to_bits()), 0);
    assert_eq!(whole(f32::NAN.to_bits()), 0);
    assert_eq!(whole(1e12f32.to_bits()), 1 << 30);
    assert!(before(1, 2) && !before(2, 2) && !before(3, 2));
    assert!(before(u32::MAX, 1), "wrapping");
}

#[test]
fn streaks_end_by_cleared_standstill_crossed_and_lost() {
    let d = delay!();
    let m = Mem::default();
    let rd = |a| m.get(a);
    let h = 0.0125f32.to_bits();
    let c = Car::new(&m, 0x0100_0000, 0x0200_0000, 5);
    // Stop-line streak of 3 sub-steps that ends when the block goes away:
    // 300 -> 280 -> 250 -> 240, then bit 4 clears at 240.
    for (v0, v1) in [(300.0, 280.0), (280.0, 250.0), (250.0, 240.0)] {
        d.substep(h);
        assert_eq!(speed(&d, &m, &c, 0x11, v0, 0.0, v1) & OPEN_SL, OPEN_SL);
    }
    d.substep(h);
    assert_eq!(speed(&d, &m, &c, 0, 240.0, 0.0, 250.0), 0, "lean again");
    assert_eq!(
        end_cells(&d, C_SL, End::Cleared),
        (1, [0, 0, 1, 0], [0, 0, 1, 0, 0], 60, 3 * 819)
    );
    // A stop-line streak that ends at a standstill (the snap with bit 0):
    // 100 -> 40 -> 0.4 (snapped): 2 sub-steps, 100 lost.
    d.substep(h);
    let _ = speed(&d, &m, &c, 0x11, 100.0, 0.0, 40.0);
    d.substep(h);
    assert_eq!(speed(&d, &m, &c, 0x11, 40.0, 0.0, 0.4) & OPEN_SL, 0);
    assert_eq!(
        end_cells(&d, C_SL, End::Standstill),
        (1, [0, 1, 0, 0], [0, 0, 1, 0, 0], 100, 2 * 819)
    );
    // Leader streak (bits 0 and 2) that ends in a box: one sub-step bound,
    // then bit 10 at the next visit.
    d.substep(h);
    assert_eq!(speed(&d, &m, &c, 0x5, 50.0, 0.0, 45.0) & OPEN_LD, OPEN_LD);
    d.substep(h);
    let _ = speed(&d, &m, &c, 0x400, 45.0, 0.0, 60.0);
    assert_eq!(
        end_cells(&d, C_LD, End::Crossed),
        (1, [1, 0, 0, 0], [1, 0, 0, 0, 0], 5, 819)
    );
    // Bit 2 without stop mode is not a leader streak; bit 4 with v = 0 at
    // entry is not a stop-line streak.
    d.substep(h);
    assert_eq!(speed(&d, &m, &c, 0x4, 50.0, 0.0, 45.0) & OPEN_LD, 0);
    assert_eq!(speed(&d, &m, &c, 0x10, 0.0, 0.0, 5.0) & OPEN_SL, 0);
    // An open leader streak whose record is taken over: lost.
    d.substep(h);
    let _ = speed(&d, &m, &c, 0x5, 50.0, 0.0, 45.0);
    let other = Car {
        a: 0x0100_8000,
        e: c.e,
    };
    let _ = speed(&d, &m, &other, 0, 10.0, 0.0, 10.0);
    assert_eq!(end_cells(&d, C_LD, End::Lost).0, 1);
    // An open stop-line streak not seen for 64 sub-steps: lost at the
    // sweep.
    let _ = speed(&d, &m, &other, 0x10, 10.0, 0.0, 9.0);
    while d.now().0 % SWEEP_EVERY != 0 {
        d.substep(h);
    }
    assert_eq!(end_cells(&d, C_SL, End::Lost).0, 1);
    assert_eq!(d.recs.open(5), 0);
    // Every streak that opened ended somewhere: 5 opened, 5 closed.
    let closed: u32 = [C_SL, C_LD]
        .iter()
        .flat_map(|&k| (0..ENDS).map(move |e| k + e * STREAK_CELLS))
        .map(|i| d.cells.get(i))
        .sum();
    assert_eq!(closed, 5);
    let _ = rd;
}

#[test]
fn the_start_lag_behind_the_leader() {
    let d = delay!();
    let m = Mem::default();
    let h = 0.0125f32.to_bits();
    // A queue: head 10, follower 11 behind it, follower 12 behind 11.
    let head = Car::new(&m, 0x0100_0000, 0x0200_0000, 10);
    let f1 = Car::new(&m, 0x0100_1000, 0x0200_0100, 11);
    let f2 = Car::new(&m, 0x0100_2000, 0x0200_0200, 12);
    m.set(head.a + FACTS.leader, u32::MAX);
    m.set(f1.a + FACTS.leader, 10);
    m.set(f2.a + FACTS.leader, 11);
    // Two sub-steps standing (C runs front to back).
    for _ in 0..2 {
        d.substep(h);
        for car in [&head, &f1, &f2] {
            assert_eq!(
                speed(&d, &m, car, 0x5, 0.0, 0.1, 0.0) & OPEN_STAND,
                OPEN_STAND
            );
        }
    }
    assert_eq!(d.recs.rec(11).unwrap().get(R_LEADER), 11);
    // Sub-step 3: the head moves. Its follower loses the leader index in
    // A (-1) but keeps standing: the recorded leader stays.
    d.substep(h);
    let _ = speed(&d, &m, &head, 0x200, 0.0, 0.2, 11.0);
    m.set(f1.a + FACTS.leader, u32::MAX);
    let _ = speed(&d, &m, &f1, 0x5, 0.0, 0.2, 0.0);
    let _ = speed(&d, &m, &f2, 0x5, 0.0, 0.2, 0.0);
    assert_eq!(d.recs.rec(11).unwrap().get(R_LEADER), 11, "kept");
    assert_eq!(d.cells.get(C_SLAG_NO_LEADER), 1, "the head car");
    // Sub-step 4: f1 moves (1 sub-step after the head); sub-step 6: f2
    // moves (2 after f1).
    d.substep(h);
    let _ = speed(&d, &m, &f1, 0, 0.0, 0.3, 11.0);
    let _ = speed(&d, &m, &f2, 0x5, 0.0, 0.3, 0.0);
    d.substep(h);
    let _ = speed(&d, &m, &f2, 0x5, 0.0, 0.3, 0.0);
    d.substep(h);
    let _ = speed(&d, &m, &f2, 0, 0.0, 0.4, 11.0);
    assert_eq!(d.cells.get(C_FIRST), 3);
    assert_eq!(d.cells.get(C_SLAG + 1), 1);
    assert_eq!(d.cells.get(C_SLAG + 2), 1);
    // Stamps: head 2457 (sub-step 3), f1 3276 (4), f2 4915 (6).
    assert_eq!(d.cells.get(C_SLAG_T), 819 + 1639);
    assert_eq!(
        d.cells.get(C_FIRST_STOOD_T),
        stamps_of(0.2) + stamps_of(0.3) + stamps_of(0.4)
    );
    // A follower whose leader started before it began to stand: unknown.
    let f3 = Car::new(&m, 0x0100_3000, 0x0200_0300, 13);
    m.set(f3.a + FACTS.leader, 12);
    d.substep(h);
    let _ = speed(&d, &m, &f3, 0x5, 0.0, 0.1, 0.0);
    d.substep(h);
    let _ = speed(&d, &m, &f3, 0, 0.0, 0.1, 9.0);
    assert_eq!(d.cells.get(C_SLAG_NOT_STARTED), 1);
    // A leader beyond the table; a stand the body never saw; lag 0 (the
    // leader moved earlier in the same sub-step) and 4+.
    let f4 = Car::new(&m, 0x0100_4000, 0x0200_0400, 14);
    m.set(f4.a + FACTS.leader, MAX_IDX);
    d.substep(h);
    let _ = speed(&d, &m, &f4, 0x5, 0.0, 0.1, 0.0);
    d.substep(h);
    let _ = speed(&d, &m, &f4, 0, 0.0, 0.1, 9.0);
    assert_eq!(d.cells.get(C_SLAG_BEYOND), 1);
    let f5 = Car::new(&m, 0x0100_5000, 0x0200_0500, 15);
    let _ = speed(&d, &m, &f5, 0, 0.0, 0.5, 9.0);
    assert_eq!(d.cells.get(C_SLAG_UNSEEN), 1);
    let (l, f6) = (
        Car::new(&m, 0x0100_6000, 0x0200_0600, 16),
        Car::new(&m, 0x0100_7000, 0x0200_0700, 17),
    );
    m.set(l.a + FACTS.leader, u32::MAX);
    m.set(f6.a + FACTS.leader, 16);
    d.substep(h);
    let _ = speed(&d, &m, &l, 0x5, 0.0, 0.1, 0.0);
    let _ = speed(&d, &m, &f6, 0x5, 0.0, 0.1, 0.0);
    d.substep(h);
    let _ = speed(&d, &m, &l, 0, 0.0, 0.1, 9.0);
    let _ = speed(&d, &m, &f6, 0, 0.0, 0.1, 9.0);
    assert_eq!(d.cells.get(C_SLAG), 1, "lag 0");
    let f7 = Car::new(&m, 0x0100_8000, 0x0200_0800, 18);
    m.set(f7.a + FACTS.leader, 16);
    d.substep(h);
    let _ = speed(&d, &m, &f7, 0x5, 0.0, 0.1, 0.0);
    for _ in 0..5 {
        d.substep(h);
    }
    let _ = speed(&d, &m, &f7, 0, 0.0, 0.1, 9.0);
    assert_eq!(
        d.cells.get(C_SLAG_NOT_STARTED),
        2,
        "the leader started before f7 stood"
    );
    // The headway sequence is stored while the headway is bound (item 5):
    // not here (the live headway is unbound in host tests).
    assert_eq!(d.recs.rec(18).unwrap().get(R_LAST_STAND_HW), 0);
}

#[test]
fn item_2_lines() {
    let big = DelaySnapshot::all(u64::MAX);
    for (what, line) in [
        ("stop line", format!("{}", StreakLine(&big, C_SL))),
        ("leader", format!("{}", StreakLine(&big, C_LD))),
        ("lag", format!("{}", LagLine(&big))),
    ] {
        assert!(line.len() < 1_900, "{what}: {} bytes", line.len());
    }
    let zero = DelaySnapshot::default();
    let l = format!("{}", StreakLine(&zero, C_LD));
    assert!(l.starts_with("leader binding (bits 0 and 2) with v > 0; per end: streaks [length 1 2 3 4+] [speed lost, m/dt <10 10-50 50-150 150-300 >=300] lost sum m/dt, mean game s; went free 0 [0 0 0 0] [0 0 0 0 0] 0 n/a; standstill"), "{l}");
    let s = format!("{}", StreakLine(&zero, C_SL));
    assert!(
        s.contains("; block gone 0 [0 0 0 0] [0 0 0 0 0] 0 n/a;"),
        "{s}"
    );
    assert!(s.ends_with("; lost 0 [0 0 0 0] [0 0 0 0 0] 0 n/a"), "{s}");
    assert_eq!(
        format!("{}", LagLine(&zero)),
        "first moves after a stand 0 (mean stood n/a); car sub-steps after the first move of the leader it stood behind: 0 0, 1 0, 2 0, 3 0, 4+ 0 (mean n/a); unknown: no leader 0, leader beyond the table 0, leader did not start during the stand 0, stand not seen 0"
    );
}

/// A model of exitClear for the dry-call logic: its box loop calls the
/// `0x72bf2f` body for each box car (the "lane" is the car's lane, or the
/// fake one the body returns), blocks on the first car of another approach
/// on our exit lane bound for our exit link, and refuses for room when
/// `room_short` and a same-approach car on our lane adds.
struct ModelExit<'d, 'a> {
    d: &'d Delay<'a>,
    m: &'d Mem,
    /// Box cars: (agent, entry, lane).
    cars: Vec<(u32, u32, u32)>,
    exit_lane: u32,
    from: u32,
    exit_link: u32,
    veh: u32,
    room_short: bool,
    calls: core::cell::Cell<u32>,
}

impl Game for ModelExit<'_, '_> {
    fn rd(&self, a: u32) -> u32 {
        self.m.get(a)
    }

    fn exit_clear(&self, _this: u32, _args: &[u32; 4]) -> u32 {
        self.calls.set(self.calls.get() + 1);
        self.run()
    }
}

impl ModelExit<'_, '_> {
    /// One exitClear body: 1 = clear.
    fn run(&self) -> u32 {
        let mut adds = false;
        for &(b, e, lane) in &self.cars {
            let r = Regs {
                ebp: b,
                ebx: e + 0x10,
                edi: self.exit_link,
                esi: self.veh,
                eax: lane,
                caller: [self.exit_lane, self.from],
                ..Regs::default()
            };
            let got = self.d.post(self, Site::ExitLane, &r, 0);
            let next = (self.m.get(b + leave::NEXT_LEG) as u16 as i16 as i32 >> 1) as u32;
            let from = (self.m.get(b + leave::LEG) as u16 as i16 as i32 >> 1) as u32;
            if got == self.exit_lane && next == self.exit_link {
                if from != self.from {
                    return 0;
                }
                adds = true;
            }
        }
        u32::from(!(adds && self.room_short))
    }

    /// The outer stub: pre, the call, post (with the dry call on a
    /// refusal).
    fn outer(&self, site: Site) -> u32 {
        let r = Regs {
            ecx: self.veh,
            args: [0x0200_0000, 0x0100_0000, 3, 1, 0, 0, 0, 0],
            ..Regs::default()
        };
        let c = self.d.pre(self, site, &r);
        let eax = self.run();
        self.d.post(self, site, &Regs { eax, ..r }, c)
    }
}

/// A box car in `m`: agent `b`, entry `e`, from-link `from`, next link
/// `next`, in a box, a fresh entry; `leaves` = its curve ends within this
/// sub-step's move (param 0.95 on a uniform 10 m curve, `v` 100, `h`
/// 0.0125, decel 0, so both modes give `ds` = 1.25).
fn box_car(m: &Mem, b: u32, e: u32, from: u32, next: u32, leaves: bool) {
    m.set(b + FACTS.flags, BIT_BOX);
    m.set(b + FACTS.speed, 100.0f32.to_bits());
    m.set(b + leave::TARGET, 100.0f32.to_bits());
    m.set(
        b + leave::PARAM,
        if leaves { 0.95f32 } else { 0.5 }.to_bits(),
    );
    for i in 0..10u32 {
        m.set(b + leave::CURVE + 4 * i, (i as f32 + 1.0).to_bits());
    }
    m.set(b + leave::LEG, from << 1);
    m.set(b + leave::NEXT_LEG, next << 1 | 1);
    m.set(e, 0.25f32.to_bits());
    m.set(e + 4, 0.25f32.to_bits());
    m.set(e + FACTS.trans_idx, 40);
}

#[test]
fn will_leave_follows_the_spec_rule() {
    let tbl = |i: usize| i as f32 + 1.0;
    assert_eq!(arc_at(0.0, &tbl), 0.0);
    assert_eq!(arc_at(-1.0, &tbl), 0.0);
    assert_eq!(arc_at(f32::NAN, &tbl), 0.0);
    assert_eq!(arc_at(1.0, &tbl), 10.0);
    assert_eq!(arc_at(0.05, &tbl), 0.5);
    assert!((arc_at(0.95, &tbl) - 9.5).abs() < 1e-5);
    // ds: mode C brakes to the target, accelerates up to it, snaps at 0.5.
    let ds = |mode, flags, v, tgt, brake, accel| {
        leave_ds(mode, flags, v, tgt, brake, accel, 1800.0, 0.0125)
    };
    assert_eq!(ds(Mode::C, 0, 100.0, 50.0, 20.0, 1000.0), 0.0125 * 80.0);
    assert_eq!(ds(Mode::C, 0, 100.0, 90.0, 20.0, 1000.0), 0.0125 * 90.0);
    assert_eq!(ds(Mode::C, 0, 100.0, 200.0, 20.0, 1000.0), 0.0125 * 112.5);
    assert_eq!(ds(Mode::C, 0, 100.0, 105.0, 20.0, 1000.0), 0.0125 * 105.0);
    assert_eq!(ds(Mode::C, 0, 100.0, 100.0, 20.0, 1000.0), 0.0125 * 100.0);
    assert_eq!(ds(Mode::C, 1, 0.6, 0.0, 0.2, 1000.0), 0.0, "snapped");
    assert_eq!(ds(Mode::C, 0, 0.6, 0.0, 0.2, 1000.0), 0.0125 * 0.4);
    // Mode PRE: v - decel*h, floored at 0, never above mode C's v'.
    assert_eq!(ds(Mode::Pre, 0, 100.0, 0.0, 0.0, 0.0), 0.0125 * 77.5);
    assert_eq!(ds(Mode::Pre, 0, 10.0, 0.0, 0.0, 0.0), 0.0);
    for v in [0.0f32, 1.0, 30.0, 100.0, 500.0] {
        for tgt in [0.0f32, 50.0, 600.0] {
            for brake in [0.0f32, 5.0, 22.5] {
                assert!(
                    ds(Mode::Pre, 0, v, tgt, brake, 1000.0)
                        <= ds(Mode::C, 0, v, tgt, brake, 1000.0),
                    "PRE never claims more: {v} {tgt} {brake}"
                );
            }
        }
    }
    // will_leave: every precondition.
    let d = delay!();
    let m = Mem::default();
    let (b, e, veh) = (0x0100_0000u32, 0x0200_0000u32, 0x0300_0000u32);
    m.set(veh + FACTS.veh_h, 0.0125f32.to_bits());
    let g = |a| m.get(a);
    box_car(&m, b, e, 5, 7, true);
    assert!(d.will_leave(&g, e, b, Mode::C, veh));
    assert!(d.will_leave(&g, e, b, Mode::Pre, veh));
    m.set(e + 4, 0.3f32.to_bits());
    assert!(!d.will_leave(&g, e, b, Mode::C, veh), "stepped entry");
    m.set(e + 4, 0.25f32.to_bits());
    m.set(e + FACTS.trans_idx, u32::MAX);
    assert!(!d.will_leave(&g, e, b, Mode::C, veh), "dead entry");
    m.set(e + FACTS.trans_idx, 40);
    for bad in [0, BIT_BOX | 1 << 19, BIT_BOX | 1 << 20, BIT_BOX | 1 << 22] {
        m.set(b + FACTS.flags, bad);
        assert!(!d.will_leave(&g, e, b, Mode::C, veh), "{bad:#x}");
    }
    m.set(b + FACTS.flags, BIT_BOX);
    m.set(b + leave::PARAM, 0.875f32.to_bits());
    assert!(
        !d.will_leave(&g, e, b, Mode::C, veh),
        "s = 8.75 + 1.25 = 10: strict"
    );
    assert!(!d.will_leave(&g, 0x10, b, Mode::C, veh), "bad pointer");
}

#[test]
fn exit_clear_refusals_and_the_dry_call() {
    let d = delay!();
    let m = Mem::default();
    let veh = 0x0300_0000u32;
    m.set(veh + FACTS.veh_h, 0.0125f32.to_bits());
    // Box car 1: another approach (from 5), bound for our exit link 7, on
    // our exit lane 2: a block; it leaves this sub-step. Box car 2: our
    // approach (from 4), same lane and link: adds; it stays.
    let (b1, e1) = (0x0100_1000u32, 0x0200_1000u32);
    let (b2, e2) = (0x0100_2000u32, 0x0200_2000u32);
    box_car(&m, b1, e1, 5, 7, true);
    box_car(&m, b2, e2, 4, 7, false);
    let model = |cars: Vec<(u32, u32, u32)>, room_short| ModelExit {
        d: &d,
        m: &m,
        cars,
        exit_lane: 2,
        from: 4,
        exit_link: 7,
        veh,
        room_short,
        calls: core::cell::Cell::new(0),
    };
    let at = |row: usize| C_EC + row * EC_CELLS;
    // 1. Refused by the leaving blocker alone: only leaving (box block).
    let x = model(vec![(b1, e1, 2)], false);
    assert_eq!(x.outer(Site::ExitPre), 0);
    assert_eq!(x.calls.get(), 1, "one dry call");
    let row0: [u32; EC_CELLS] = core::array::from_fn(|i| d.cells.get(at(0) + i));
    assert_eq!(row0, [1, 1, 1, 0, 0, 1, 1, 0]);
    assert_eq!(d.cells.get(C_EC_SEEN), 1, "the first call only");
    assert_eq!(d.cells.get(C_EC_MATCHING), 1);
    assert_eq!(d.cells.get(C_EC_HIDDEN), 1);
    assert_eq!(d.cells.get(C_EC_LEAVING), 1);
    assert_eq!(d.ec.open.load(Ordering::Relaxed), 0, "closed");
    // 2. A staying blocker behind it: refused again in the dry call.
    let (b3, e3) = (0x0100_3000u32, 0x0200_3000u32);
    box_car(&m, b3, e3, 6, 7, false);
    let x = model(vec![(b1, e1, 2), (b3, e3, 2)], false);
    assert_eq!(x.outer(Site::ExitAllway), 0);
    let row3: [u32; EC_CELLS] = core::array::from_fn(|i| d.cells.get(at(3) + i));
    assert_eq!(row3, [1, 1, 1, 0, 0, 0, 0, 0]);
    // 3. Room: a same-approach car adds and room is short; it stays, so
    // the dry call is refused too. With the adding car leaving instead,
    // the dry call is clear: only leaving (room).
    let x = model(vec![(b2, e2, 2)], true);
    assert_eq!(x.outer(Site::ExitStop), 0);
    let row4: [u32; EC_CELLS] = core::array::from_fn(|i| d.cells.get(at(4) + i));
    assert_eq!(row4, [1, 1, 0, 1, 1, 0, 0, 0]);
    m.set(b2 + leave::PARAM, 0.95f32.to_bits());
    assert_eq!(x.outer(Site::ExitStop), 0);
    let row4: [u32; EC_CELLS] = core::array::from_fn(|i| d.cells.get(at(4) + i));
    assert_eq!(row4, [2, 2, 0, 2, 2, 1, 0, 1]);
    // 4. Clear: no dry call. A car on another lane does not match.
    let x = model(vec![(b3, e3, 1)], false);
    assert_eq!(x.outer(Site::ExitPre), 1);
    assert_eq!(x.calls.get(), 0);
    assert_eq!(d.cells.get(at(0)), 2);
    // 5. The turn test's row: pre-pass or A, or inside C's merge call.
    let x = model(vec![], false);
    assert_eq!(x.outer(Site::ExitTurn), 1);
    let mr = Regs::default();
    let cookie = d.pre(&|a| m.get(a), Site::Merge, &mr);
    assert_eq!(x.outer(Site::ExitTurn), 1);
    let _ = d.post(&|a| m.get(a), Site::Merge, &Regs { eax: 1, ..mr }, cookie);
    assert_eq!(d.ec.in_merge.load(Ordering::Relaxed), 0, "restored");
    assert_eq!((d.cells.get(at(1)), d.cells.get(at(2))), (1, 1));
    // 6. The box-loop body outside a call; a nested outer call.
    let lane = Regs {
        ebp: b1,
        ebx: e1 + 0x10,
        eax: 9,
        ..Regs::default()
    };
    assert_eq!(d.post(&|a| m.get(a), Site::ExitLane, &lane, 0), 9);
    assert_eq!(d.cells.get(C_EC_OUTSIDE), 1);
    let _ = d.pre(&|a| m.get(a), Site::ExitPre, &Regs::default());
    let _ = d.pre(&|a| m.get(a), Site::ExitPre, &Regs::default());
    assert_eq!(d.cells.get(C_EC_NESTED), 1);
    // The fake lane when our exit lane is -2 is -3.
    d.ec.dry.store(1, Ordering::Relaxed);
    m.set(b1 + leave::PARAM, 0.95f32.to_bits());
    let r = Regs {
        esi: veh,
        caller: [(-2i32) as u32, 4],
        edi: 7,
        ..lane
    };
    assert_eq!(d.post(&|a| m.get(a), Site::ExitLane, &r, 0), (-3i32) as u32);
    // The line.
    let big = DelaySnapshot::all(u64::MAX);
    let l = format!("{}", ExitLine(&big));
    assert!(l.len() < 1_900, "{} bytes", l.len());
    let z = format!("{}", ExitLine(&DelaySnapshot::default()));
    assert!(
        z.contains("; pre-pass 0x730051 0/0 [0, 0 (0)] / 0 [0, 0];"),
        "{z}"
    );
    assert!(z.contains("room shortfall: not counted"), "{z}");
}

#[test]
fn box_entries_zero_time_chained_and_residence() {
    let d = delay!();
    let m = Mem::default();
    let rd = |a| m.get(a);
    let h = 0.0125f32.to_bits();
    let c = Car::new(&m, 0x0100_0000, 0x0200_0000, 30);
    let args = |car: &Car| Regs {
        args: [car.e, car.a, 1, 0, 0, 0, 0, 0],
        eax: 0x55,
        ..Regs::default()
    };
    let call = |site: Site, r: &Regs, inside: &dyn Fn()| -> u32 {
        let k = d.pre(&rd, site, r);
        inside();
        d.post(&rd, site, r, k)
    };
    // An entry at 0x734769 (Enter4): bit 10 after the call.
    d.substep(h);
    m.set(c.a + FACTS.flags, BIT_BOX);
    assert_eq!(call(Site::Enter4, &args(&c), &|| ()), 0x55, "eax kept");
    assert_eq!(d.cells.get(C_BOX_ENTRY + 4), 1);
    assert_eq!(d.recs.open(30) & OPEN_BOX, OPEN_BOX);
    // Three sub-steps later the C' exit; inside it EnterLink chains the
    // car into the next box (Enter0, chained).
    for _ in 0..3 {
        d.substep(h);
    }
    let _ = call(Site::BoxExit, &args(&c), &|| {
        let _ = call(Site::Enter0, &args(&c), &|| ());
    });
    assert_eq!(d.cells.get(C_BOX_EXITS), 1);
    assert_eq!(d.cells.get(C_BOX_RES + 2), 1, "3 sub-steps, entered in C");
    assert_eq!(d.cells.get(C_BOX_RES_N), 3);
    assert_eq!(d.cells.get(C_BOX_RES_T), 3 * 819, "stamps 3276 - 819");
    assert_eq!(d.cells.get(C_BOX_EXIT_SITE + 4), 1);
    assert_eq!(d.cells.get(C_BOX_CHAINED), 1);
    assert_eq!(d.cells.get(C_BOX_ENTRY), 1);
    assert_eq!(d.recs.open(30) & OPEN_BOX, OPEN_BOX, "the chained record");
    assert_eq!(d.ec.exit_depth.load(Ordering::Relaxed), 0);
    // One sub-step later it leaves the chained box: 1 sub-step, chained.
    d.substep(h);
    let _ = call(Site::BoxExit, &args(&c), &|| ());
    assert_eq!(d.cells.get(C_BOX_RES + RES_BINS), 1);
    assert_eq!(d.cells.get(C_BOX_EXIT_SITE), 1);
    // A zero-time exit inside an entry: counted as an entry and a zero
    // time exit, no record (bit 10 already cleared by the exit).
    m.set(c.a + FACTS.flags, 0);
    let _ = call(Site::Enter1, &args(&c), &|| {
        let _ = call(Site::ZeroExit, &args(&c), &|| ());
    });
    assert_eq!(d.cells.get(C_BOX_ENTRY + 1), 1);
    assert_eq!(d.cells.get(C_BOX_ZERO + 1), 1);
    assert_eq!(d.recs.open(30) & OPEN_BOX, 0);
    assert_eq!(
        d.ec.zero.load(Ordering::Relaxed),
        0,
        "restored for the outer"
    );
    // A zero-time exit nested in an entry nested in another entry's
    // zero-time exit: each entry sees only its own.
    let _ = call(Site::Enter2, &args(&c), &|| {
        let _ = call(Site::ZeroExit, &args(&c), &|| {
            let _ = call(Site::Enter3, &args(&c), &|| ());
        });
    });
    assert_eq!(d.cells.get(C_BOX_ZERO + 2), 1);
    assert_eq!(d.cells.get(C_BOX_ZERO + 3), 0);
    assert_eq!(d.cells.get(C_BOX_LOT), 1, "Enter3: no bit 10, no zero-time");
    // Re-entry without exit, an exit without a record, a lost record.
    m.set(c.a + FACTS.flags, BIT_BOX);
    let _ = call(Site::Enter5, &args(&c), &|| ());
    let _ = call(Site::Enter5, &args(&c), &|| ());
    assert_eq!(d.cells.get(C_BOX_REENTRY), 1);
    let other = Car::new(&m, 0x0100_4000, 0x0200_4000, 31);
    let _ = call(Site::BoxExit, &args(&other), &|| ());
    assert_eq!(d.cells.get(C_BOX_NO_REC), 1);
    // The first sweep after 512 sub-steps since the entry (at 768).
    for _ in 0..(3 * SWEEP_EVERY) {
        d.substep(h);
    }
    assert_eq!(d.cells.get(C_BOX_LOST), 1);
    assert_eq!(d.recs.open(30) & OPEN_BOX, 0);
    // The line.
    let big = DelaySnapshot::all(u64::MAX);
    let l = format!("{}", BoxLine(&big));
    assert!(l.len() < 1_900, "{} bytes", l.len());
    let z = format!("{}", BoxLine(&DelaySnapshot::default()));
    assert!(z.starts_with("entries per site (of them zero-time exits) / C' exits with a record, mean residence in sub-steps: 0x72ade8 0 (0) / 0, n/a, 0x733f87"), "{z}");
    assert!(
        z.ends_with("lost (no C' exit within 512 sub-steps: arrivals, lot exits, the cull) 0"),
        "{z}"
    );
}

#[test]
fn stood_since_for_the_headway() {
    let d = delay!();
    let m = Mem::default();
    let c = Car::new(&m, 0x0100_0000, 0x0200_0000, 40);
    // Without a record of the car: unknown.
    assert_eq!(d.stood_since(c.a, 5, 9), None);
    let _ = speed(&d, &m, &c, 0, 10.0, 0.0, 11.0);
    assert_eq!(d.stood_since(c.a, 5, 9), Some(false), "never stood");
    assert_eq!(d.stood_since(0x0100_5000, 5, 9), None, "another car");
    // A standing sub-step on headway sequence 7 (written by the body only
    // while the live headway is bound; set here by hand).
    d.recs.rec(40).unwrap().set(R_LAST_STAND_HW, 7);
    assert_eq!(d.stood_since(c.a, 5, 9), Some(true));
    assert_eq!(
        d.stood_since(c.a, 7, 9),
        Some(true),
        "at the leader's crossing"
    );
    assert_eq!(d.stood_since(c.a, 8, 9), Some(false), "before it");
    // Wrapping sequences.
    d.recs.rec(40).unwrap().set(R_LAST_STAND_HW, u32::MAX);
    assert_eq!(d.stood_since(c.a, u32::MAX - 1, 3), Some(true));
    assert_eq!(d.stood_since(c.a, 1, 3), Some(false));
    d.disarm();
    assert_eq!(d.stood_since(c.a, 5, 9), None, "not armed");
}

/// §36.43: the late admission at the box loop, through the model
/// exitClear. `box`: a leaving car of another approach on our exit lane to
/// our exit link gets a fake lane in the real call (admitted), a staying
/// one still blocks, a car of OUR approach keeps its lane (it adds); in
/// `count` nothing changes and a dry call hides exactly those cars; the
/// delay records off (only the late admission installed) count nothing of
/// their own.
#[test]
fn late_admission_at_the_box_loop() {
    use crate::late_admission::{
        C_DRY, C_EVAL, C_HIDDEN, C_OWN_LEAVING, MODE_BOX, MODE_COUNT, R_ADMIT, R_BLOCK, R_CALLS,
        R_ONLY, R_REFUSED, R_STILL, ROW_CELLS,
    };
    let d = delay!();
    let m = Mem::default();
    let veh = 0x0300_0000u32;
    m.set(veh + FACTS.veh_h, 0.0125f32.to_bits());
    let (b1, e1) = (0x0100_1000u32, 0x0200_1000u32);
    let (b2, e2) = (0x0100_2000u32, 0x0200_2000u32);
    let (b3, e3) = (0x0100_3000u32, 0x0200_3000u32);
    box_car(&m, b1, e1, 5, 7, true); // another approach, leaving
    box_car(&m, b2, e2, 4, 7, true); // our approach, leaving
    box_car(&m, b3, e3, 6, 7, false); // another approach, staying
    let model = |cars: Vec<(u32, u32, u32)>, room_short| ModelExit {
        d: &d,
        m: &m,
        cars,
        exit_lane: 2,
        from: 4,
        exit_link: 7,
        veh,
        room_short,
        calls: core::cell::Cell::new(0),
    };
    let row =
        |r: usize| -> [u32; ROW_CELLS] { core::array::from_fn(|i| d.la.get(r * ROW_CELLS + i)) };
    // box, records off: the leaving blocker is hidden in the real call.
    d.state.records.store(0, Ordering::Relaxed);
    d.la.mode.store(MODE_BOX, Ordering::Relaxed);
    let x = model(vec![(b1, e1, 2)], false);
    assert_eq!(x.outer(Site::ExitPre), 1, "admitted");
    assert_eq!(x.calls.get(), 0, "no dry call");
    let mut want = [0u32; ROW_CELLS];
    want[R_CALLS] = 1;
    want[R_REFUSED] = 1;
    want[R_BLOCK] = 1;
    want[R_ONLY] = 1;
    want[R_ADMIT] = 1;
    assert_eq!(row(0), want);
    assert_eq!((d.la.get(C_EVAL), d.la.get(C_HIDDEN)), (1, 1));
    assert_eq!(d.cells.get(C_EC), 0, "the delay records are off");
    // The same through the turn test inside C's merge call: mode C, row 2.
    let mr = Regs::default();
    let cookie = d.pre(&|a| m.get(a), Site::Merge, &mr);
    assert_eq!(x.outer(Site::ExitTurn), 1);
    let _ = d.post(&|a| m.get(a), Site::Merge, &Regs { eax: 1, ..mr }, cookie);
    assert_eq!(row(2)[R_ADMIT], 1);
    // A staying blocker behind it: still refused.
    let x = model(vec![(b1, e1, 2), (b3, e3, 2)], false);
    assert_eq!(x.outer(Site::ExitAllway), 0);
    let r3 = row(3);
    assert_eq!(
        (
            r3[R_CALLS],
            r3[R_REFUSED],
            r3[R_BLOCK],
            r3[R_ADMIT],
            r3[R_STILL]
        ),
        (1, 1, 1, 0, 1)
    );
    // Our own approach's leaving car keeps its lane: it adds, and with the
    // room short the call stays refused (the correction of §3.2).
    let x = model(vec![(b2, e2, 2)], true);
    assert_eq!(x.outer(Site::ExitStop), 0);
    let r4 = row(4);
    assert_eq!((r4[R_REFUSED], r4[R_BLOCK], r4[R_ADMIT]), (1, 0, 0));
    assert_eq!(d.la.get(C_OWN_LEAVING), 1);
    // count, records on: nothing changes; the dry call hides exactly the
    // leaving blocker (and not our own car): only leaving.
    let _ = d.la.take();
    let _ = d.cells.take();
    d.state.records.store(1, Ordering::Relaxed);
    d.la.mode.store(MODE_COUNT, Ordering::Relaxed);
    let x = model(vec![(b1, e1, 2), (b2, e2, 2)], false);
    assert_eq!(x.outer(Site::ExitPre), 0, "count: the game's refusal");
    assert_eq!(x.calls.get(), 2, "the delay's dry call and ours");
    let r0 = row(0);
    assert_eq!(
        (
            r0[R_CALLS],
            r0[R_REFUSED],
            r0[R_BLOCK],
            r0[R_ONLY],
            r0[R_ADMIT]
        ),
        (1, 1, 1, 1, 0)
    );
    assert_eq!(d.la.get(C_DRY), 1);
    assert_eq!(
        d.cells.get(C_EC + 1),
        1,
        "the delay records count the refusal"
    );
    // count with room short and our own leaving car adding: hiding the
    // other approach's car does not clear it.
    let x = model(vec![(b1, e1, 2), (b2, e2, 2)], true);
    assert_eq!(x.outer(Site::ExitPre), 0);
    assert_eq!(row(0)[R_ONLY], 1, "unchanged");
    // A staying blocker: the dry call is refused too.
    let x = model(vec![(b3, e3, 2)], false);
    assert_eq!(x.outer(Site::ExitPre), 0);
    assert_eq!(row(0)[R_ONLY], 1);
    // Off: no late-admission cell moves.
    let _ = d.la.take();
    d.la.mode.store(0, Ordering::Relaxed);
    let x = model(vec![(b1, e1, 2)], false);
    assert_eq!(x.outer(Site::ExitPre), 0);
    assert!(d.la.take().iter().all(|c| *c == 0));
}

// ---------------------------------------------------------------------------
// §36.47 flow measurements.

/// One `0x733ada` call with C's `link` / `dir` known (and `rec` = 0).
#[allow(clippy::too_many_arguments)]
fn speed_at(
    d: &Delay<'_>,
    m: &Mem,
    car: &Car,
    flags: u32,
    v0: f32,
    t: f32,
    v1: f32,
    link: u32,
    dir: u32,
) -> u8 {
    car.state(m, flags, v1, 0.0);
    d.on_move_at(
        &|a| m.get(a),
        car.a,
        car.a,
        car.e,
        t.to_bits(),
        v0.to_bits(),
        &flow::MoveAt { link, dir, rec: 0 },
    )
}

/// The lane byte `[A+0x1d2]` of `car`.
fn lane(m: &Mem, car: &Car, l: u32) {
    m.set(car.a + 0x1d0, l << 16);
}

/// A green release of `car` at the crossing test (`al` = `al`) with the
/// key in the call's arguments.
fn green(d: &Delay<'_>, m: &Mem, car: &Car, key: (u32, u32, u32), al: u32) {
    let rd = |a| m.get(a);
    let _ = d.post(&rd, Site::Green, &regs_c(car, 0), 0);
    let r = Regs {
        args: [key.0, key.1, 0x3f80_0000, key.2, 0, 0, 0, 0],
        ..regs_c(car, al)
    };
    let _ = d.post(&rd, Site::Cross, &r, 0);
}

#[test]
fn cars_per_green() {
    use flow::*;
    let d = delay!();
    let m = Mem::default();
    let h = 0.0125f32.to_bits();
    let (link, dir, ln) = (5, 1, 2);
    let k = crate::crossing::headway::key(link, dir, ln).unwrap();
    let cars: Vec<Car> = (0..4)
        .map(|i| {
            Car::new(
                &m,
                0x0100_0000 + 0x1000 * i,
                0x0200_0000 + 0x100 * i,
                10 + i,
            )
        })
        .collect();
    for c in &cars {
        lane(&m, c, ln);
    }
    let [hd, f1, f2, late] = [&cars[0], &cars[1], &cars[2], &cars[3]];
    let fc = |i| d.flow.cells.get(i);
    // Sub-step 1 (serial 2): the head stands at the red with bit 7, two
    // followers behind it.
    d.substep(h);
    let _ = speed_at(&d, &m, hd, 0x81, 0.0, 0.1, 0.0, link, dir);
    let _ = speed_at(&d, &m, f1, 0x5, 0.0, 0.1, 0.0, link, dir);
    let _ = speed_at(&d, &m, f2, 0x5, 0.0, 0.1, 0.0, link, dir);
    assert_eq!(d.flow.green.standing(k), 3);
    assert_eq!((fc(G_W7), fc(G_W7_NONE)), (1, 1), "a red: no green open");
    // Sub-step 2 (serial 3, stamp 1638): the green; the head is released.
    d.substep(h);
    let _ = speed_at(&d, &m, hd, 0x81, 0.0, 0.1, 0.0, link, dir);
    green(&d, &m, hd, (link, dir, ln), 0);
    assert_eq!(fc(G_STARTS), 1);
    assert_eq!(fc(G_QUEUE + 3), 1, "three standing at the start");
    assert_eq!(d.flow.green.open_serial(k), 3);
    // Sub-step 3: the head moves; sub-step 4 (stamp 3276): it crosses, f1
    // moves; sub-step 5 (4095): f1 crosses.
    d.substep(h);
    let _ = speed_at(&d, &m, hd, 0x200, 0.0, 0.1, 11.0, link, dir);
    assert_eq!(d.flow.green.standing(k), 2);
    let into_box = |ti: u32| d.flow_box_entry(d.recs.rec(ti).unwrap(), false);
    d.substep(h);
    d.flow_crossing(link, dir, ln, 0x200);
    into_box(10);
    let _ = speed_at(&d, &m, f1, 0, 0.0, 0.1, 11.0, link, dir);
    d.substep(h);
    d.flow_crossing(link, dir, ln, 0);
    into_box(11);
    assert_eq!((fc(G_NTH), fc(G_NTH_T)), (1, 3276 - 1638));
    assert_eq!((fc(G_NTH + 1), fc(G_NTH_T + 1)), (1, 4095 - 1638));
    assert_eq!(d.flow.green.through(k), (2, 3));
    // A crossing in a box or beyond the table is not keyed.
    d.flow_crossing(link, dir, ln, 0x400);
    d.flow_crossing(40_000, dir, ln, 0);
    assert_eq!((fc(G_CROSS_BOX), fc(G_CROSS_BEYOND)), (1, 1));
    // Sub-step 6: f2 moves up; sub-step 7 (stamp 5734): the light is red
    // again and f2, in the queue since sub-step 1, stops with bit 7: not
    // cleared, 2 cars through, length 5734 - 1638.
    d.substep(h);
    let _ = speed_at(&d, &m, f2, 0x5, 0.0, 0.1, 5.0, link, dir);
    d.substep(h);
    let _ = speed_at(&d, &m, f2, 0x91, 5.0, 0.0, 0.0, link, dir);
    assert_eq!(fc(G_END + GE_NOT_CLEARED), 1);
    assert_eq!((fc(G_THRU + 2), fc(G_THRU_NC + 2)), (1, 1));
    assert_eq!((fc(G_THRU_SUM), fc(G_THRU_NC_SUM)), (2, 2));
    assert_eq!((fc(G_LEN), fc(G_LEN_SUM)), (1, 5734 - 1638));
    assert_eq!(d.flow.green.open_serial(k), 0);
    // The next green: f2 alone stands; it goes, crosses; a later car stops
    // with bit 7 at the next red: cleared, 1 car through.
    d.substep(h);
    let _ = speed_at(&d, &m, f2, 0x91, 0.0, 0.1, 0.0, link, dir);
    green(&d, &m, f2, (link, dir, ln), 0);
    assert_eq!(fc(G_QUEUE + 1), 1);
    d.substep(h);
    let _ = speed_at(&d, &m, f2, 0x200, 0.0, 0.1, 11.0, link, dir);
    d.flow_crossing(link, dir, ln, 0);
    into_box(12);
    d.substep(h);
    let _ = speed_at(&d, &m, late, 0x91, 4.0, 0.0, 0.0, link, dir);
    assert_eq!(fc(G_END + GE_CLEARED), 1);
    assert_eq!(fc(G_THRU + 1), 1);
    // A green release of a car never seen with bit 7: a running green.
    green(&d, &m, hd, (link, dir, ln), 0);
    assert_eq!(fc(G_RUNNING), 1);
    // `late` released; the green opens; a second start of the key closes
    // it as `next green`.
    d.substep(h);
    green(&d, &m, late, (link, dir, ln), 0);
    assert_eq!(fc(G_STARTS), 3);
    d.substep(h);
    let _ = speed_at(&d, &m, hd, 0x81, 0.0, 0.1, 0.0, link, dir);
    assert_eq!(fc(G_W7), 4, "the head's bit 7 again is new");
    assert_eq!(fc(G_END + GE_CLEARED), 2, "it came after the start");
    // Released already past the line: car 1 at time 0.
    d.substep(h);
    let _ = speed_at(&d, &m, hd, 0x81, 0.0, 0.1, 0.0, link, dir);
    green(&d, &m, hd, (link, dir, ln), 1);
    assert_eq!((fc(G_BOX_PATH), fc(G_NTH)), (1, 3));
    // The limit: 9 dt later the next crossing finds the green too old.
    for _ in 0..9 {
        d.substep(1.0f32.to_bits());
    }
    d.flow_crossing(link, dir, ln, 0);
    assert_eq!(fc(G_END + GE_LIMIT), 1);
    assert_eq!(fc(G_LEN + GLEN_BINS - 1), 1, "the limit is >= 720 s");
    assert_eq!(fc(G_CROSS_OUT), 1);
    // A standing car whose record is taken over leaves the count.
    d.substep(h);
    let _ = speed_at(&d, &m, f1, 0x5, 0.0, 0.1, 0.0, link, dir);
    let n = d.flow.green.standing(k);
    let other = Car {
        a: 0x0100_9000,
        e: f1.e,
    };
    lane(&m, &other, ln);
    let _ = speed_at(&d, &m, &other, 0, 5.0, 0.0, 6.0, link, dir);
    assert_eq!(d.flow.green.standing(k), n - 1);
    assert_eq!(fc(G_STAND_LOST), 1);
    // A box entry ends the per-link state.
    let r = d.recs.rec(10).unwrap();
    assert_ne!(r.get(R_X_Q), 0);
    d.flow_box_entry(r, false);
    assert_eq!(r.get(R_X_Q), 0);
    // The folded totals and the lines.
    let _ = d.begin(0, 0, false);
    d.end(true);
    let s = d.flow.stats.snapshot();
    assert_eq!(s.get(G_STARTS), 4);
    let a = format!("{}", GreenLine(&s));
    assert!(a.starts_with("per lane key (link, dir, lane): green starts 4 (releases on a running green 1, not keyed 0, already past the line 1); ends 4: wait bit, not cleared 1, wait bit, cleared 2, next green 0, limit 1; crossings (0x73478f) in a green 4, outside 1, in a box 1, beyond the table 1;"), "{a}");
    let b = format!("{}", GreenCarsLine(&s));
    assert!(b.starts_with("cars through per ended green (0..15, 16+) [1 2 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0] mean 1.00; not cleared (capacity per green) [0 0 1 0"), "{b}");
    let z = FlowSnapshot::all(u64::MAX);
    for l in [
        format!("{}", GreenLine(&z)),
        format!("{}", GreenCarsLine(&z)),
    ] {
        assert!(l.len() < 1_900, "{} bytes: {l}", l.len());
    }
}

#[test]
fn gate_episodes() {
    use flow::*;
    let d = delay!();
    let m = Mem::default();
    let rd = |a| m.get(a);
    let h = 0.0125f32.to_bits();
    let car = Car::new(&m, 0x0100_0000, 0x0200_0000, 30);
    let fc = |i| d.flow.cells.get(i);
    let exit = |site: Site, block: bool, al: u32| {
        let r = Regs {
            args: [car.e, car.a, 3, 1, 0, 0, 0, 0],
            eax: al,
            ..regs_c(&car, al)
        };
        let c = d.pre(&rd, site, &r);
        d.ec.block.store(u32::from(block), Ordering::Relaxed);
        let _ = d.post(&rd, site, &r, c);
    };
    // Sub-steps 1 and 2: the pre-pass refuses the standing car (a box
    // block, then room): one episode, first cause box block.
    car.state(&m, 0x1, 0.0, 0.0);
    d.substep(h);
    exit(Site::ExitPre, true, 0);
    d.substep(h);
    exit(Site::ExitPre, false, 0);
    // A clear call is not a refusal.
    exit(Site::ExitPre, false, 1);
    assert_eq!(fc(D_REFUSED), 2);
    let r = d.recs.rec(30).unwrap();
    assert_eq!((r.get(R_G_FIRST), r.get(R_G_LAST)), (2, 3));
    // Sub-step 3: no refusal; sub-step 4: the speed update closes it as
    // admitted: 2 sub-steps, 1638 stamps (3.0 game s).
    d.substep(h);
    d.substep(h);
    let _ = speed(&d, &m, &car, 0x1, 0.0, 0.1, 0.0);
    let at = D_CAUSE + GC_BLOCK as usize * DC_CELLS;
    assert_eq!(fc(at), 1);
    assert_eq!(fc(at + 1 + 1), 1, "2-5 s");
    assert_eq!(fc(at + 1 + ETIME_BINS + 1), 1, "2 sub-steps");
    assert_eq!(fc(at + 1 + ETIME_BINS + ESTEP_BINS), 1638);
    assert_eq!(fc(at + 2 + ETIME_BINS + ESTEP_BINS), 2);
    assert_eq!((fc(D_SITE), fc(D_SITE + 1), fc(D_SITE + 2)), (1, 1638, 1));
    assert_eq!((fc(D_START), fc(D_START + DS_CELLS)), (1, 0), "standing");
    assert_eq!(fc(D_END), 1, "admitted");
    // Sub-step 5: C's merge refuses (its exitClear did not): cause turn;
    // A's gate at the speed update of sub-step 6 extends it; the car
    // crosses in sub-step 7, right after: crossed. The crossing: 2
    // episodes on the link, 819 stamps from the last refusal.
    d.substep(h);
    let mr = Regs {
        args: [car.e, car.a, 3, 1, 0, 0, 0, 0],
        ..regs_c(&car, 1)
    };
    let c = d.pre(&rd, Site::Merge, &mr);
    let _ = d.post(&rd, Site::Merge, &mr, c);
    d.substep(h);
    let _ = speed(&d, &m, &car, 0x201, 0.0, 0.1, 0.0);
    assert_eq!(fc(D_REFUSED + GS_GATE_A as usize), 1, "A's gate seen");
    d.substep(h);
    let rr = d.recs.rec(30).unwrap();
    d.flow_box_entry(rr, false);
    let at = D_CAUSE + GC_TURN as usize * DC_CELLS;
    assert_eq!((fc(at), fc(at + 2 + ETIME_BINS + ESTEP_BINS)), (1, 2));
    assert_eq!(fc(D_END + 1), 1, "crossed");
    assert_eq!((fc(D_X), fc(D_X_REF), fc(D_X_LAST_SUM)), (1, 1, 819));
    assert_eq!(fc(D_X_EPS + 2), 1, "two episodes on the link");
    assert_eq!(fc(D_X_LAST), 1, "< 2 s");
    // A's gate needs gap 0 and nothing else bound.
    d.substep(h);
    m.set(car.a + AGENT_GAP, 1.0f32.to_bits());
    let _ = speed(&d, &m, &car, 0x201, 0.0, 0.1, 0.0);
    m.set(car.a + AGENT_GAP, 0);
    let _ = speed(&d, &m, &car, 0x205, 0.0, 0.1, 0.0);
    assert_eq!(fc(D_REFUSED + GS_GATE_A as usize), 1);
    // A moving car refused at the turn test, then its record taken over:
    // lost, moving at the start.
    car.state(&m, 0, 5.0, 0.0);
    exit(Site::ExitTurn, false, 0);
    let other = Car {
        a: 0x0100_7000,
        e: car.e,
    };
    let _ = speed(&d, &m, &other, 0, 5.0, 0.0, 6.0);
    assert_eq!(fc(D_END + 2), 1, "lost");
    assert_eq!(fc(D_START + DS_CELLS), 1, "moving at the start");
    assert_eq!(fc(D_SITE + 3), 1, "first site: the turn test");
    // The record now holds another car: a refusal of the first is not
    // recorded; an implausible agent neither.
    exit(Site::ExitStop, false, 0);
    assert_eq!(fc(D_NOREC + 1), 1);
    let bad = Regs {
        args: [car.e, 8, 3, 1, 0, 0, 0, 0],
        ..regs_c(&car, 0)
    };
    let c = d.pre(&rd, Site::ExitStop, &bad);
    let _ = d.post(&rd, Site::ExitStop, &bad, c);
    assert_eq!(fc(D_NOREC), 1);
    // An empty record is claimed by a refused car.
    let fresh = Car::new(&m, 0x0100_8000, 0x0200_0800, 31);
    let fr = Regs {
        args: [fresh.e, fresh.a, 3, 1, 0, 0, 0, 0],
        ..regs_c(&fresh, 0)
    };
    let c = d.pre(&rd, Site::ExitPre, &fr);
    let _ = d.post(&rd, Site::ExitPre, &fr, c);
    assert_eq!(d.recs.rec(31).unwrap().get(R_AGENT), fresh.a);
    assert_eq!(d.cells.get(C_IDENTITY), 1, "only the take-over above");
    // Lines.
    let _ = d.begin(0, 0, false);
    d.end(true);
    let s = d.flow.stats.snapshot();
    let l = format!("{}", GateLine(&s));
    assert!(l.starts_with("episodes (a run of car sub-steps, at most 1 apart, with a refused test) per first cause: episodes [game s <2 2-5 5-10 10-20 20-40 40-80 80-160 >=160] [sub-steps 1 2 3 4-8 9+] mean game s, mean sub-steps; box block 1 [0 1 0 0 0 0 0 0] [0 1 0 0 0] 2.999 s 2.00;"), "{l}");
    let z = FlowSnapshot::all(u64::MAX);
    for l in [
        format!("{}", GateLine(&z)),
        format!("{}", GateSiteLine(&z)),
        format!("{}", GateCrossLine(&z)),
    ] {
        assert!(l.len() < 1_900, "{} bytes: {l}", l.len());
    }
}

#[test]
fn discharge_timeline() {
    use crate::crossing::headway::{
        Follow, Headway, HeadwayCells, HeadwayClock, HeadwayStats, HeadwayTable,
    };
    use flow::*;
    let d = delay!();
    let m = Mem::default();
    let h = 0.0125f32.to_bits();
    let hd = Car::new(&m, 0x0100_0000, 0x0200_0000, 40);
    let f = Car::new(&m, 0x0100_1000, 0x0200_0100, 41);
    m.set(hd.a + FACTS.leader, u32::MAX);
    m.set(f.a + FACTS.leader, 40);
    let fc = |i| d.flow.cells.get(i);
    // Stamps after sub-step k: t1 819, t2 1638, t3 2457, t4 3276, t5 4095,
    // t6 4915. Sub-step 1: the head stands at the red.
    d.substep(h);
    let _ = speed(&d, &m, &hd, 0x81, 0.0, 0.1, 0.0);
    // Sub-step 2: the follower arrives and stands (stand start t1); the
    // head is released (green, stamp t2).
    d.substep(h);
    let _ = speed(&d, &m, &hd, 0x81, 0.0, 0.1, 0.0);
    let _ = speed(&d, &m, &f, 0x5, 0.0, 0.0, 0.0);
    green(&d, &m, &hd, (5, 1, 2), 0);
    assert_eq!(d.recs.rec(41).unwrap().get(R_X_STAND_T), 819);
    // Sub-step 3: the head's first move (start of sub-step 3 = t2).
    d.substep(h);
    let _ = speed(&d, &m, &hd, 0x200, 0.0, 0.2, 11.0);
    let _ = speed(&d, &m, &f, 0x5, 0.0, 0.1, 0.0);
    let r = d.recs.rec(40).unwrap();
    assert_eq!(
        (r.get(R_X_R_T), r.get(R_X_R_K), r.get(R_X_MOVE_T)),
        (1638, 1, 1638),
        "green, released at t2, first move at t2"
    );
    // Sub-step 4: the follower moves, one sub-step after its leader:
    // queued, its leader's first move t2, its own t3.
    d.substep(h);
    let _ = speed(&d, &m, &f, 0, 0.0, 0.2, 11.0);
    let r = d.recs.rec(41).unwrap();
    assert_eq!(
        (r.get(R_X_R_T), r.get(R_X_R_K), r.get(R_X_MOVE_T)),
        (1638, TG_QUEUED + 1, 2457)
    );
    // Sub-step 6 (t6 = 4915): the follower crosses; its leader crossed at
    // stamp 0 (d = 4915), 2 frames before on the frame clock. The speed
    // update ran last for it; it stood since the leader crossed.
    d.substep(h);
    d.substep(h);
    let _ = speed(&d, &m, &f, 0, 11.0, 0.0, 11.0);
    d.recs.rec(41).unwrap().set(R_LAST_STAND_HW, 5);
    let x = Follow {
        agent: f.a,
        d: 4915,
        df: 4915,
        nf: 2,
        prev_s: 4,
        now_s: 9,
    };
    d.flow_headway(&x);
    let at = C_TL + (2 * TGROUPS + TG_QUEUED as usize) * TL_CELLS;
    assert_eq!(
        (fc(at), fc(at + 1), fc(at + 2), fc(at + 3), fc(at + 4)),
        (1, 819, 819, 819, 4915 - 2457),
        "arrived t1, leader moved t2, moved t3, crossed t6"
    );
    // The leader's crossing after the follower's stand began: clamped.
    let x2 = Follow { d: 1639, ..x };
    d.flow_headway(&x2);
    let at = C_TL + (2 * TGROUPS + TG_QUEUED as usize) * TL_CELLS;
    assert_eq!((fc(at), fc(at + 4)), (2, 4915 - 2457 + 1639));
    assert_eq!(fc(C_BEFORE), 1);
    // Kept moving (no standing sub-step since prev_s), another car (no
    // record), at or above 120 s on the frame clock.
    let x3 = Follow { prev_s: 6, ..x };
    d.flow_headway(&x3);
    assert_eq!((fc(C_MOV + 4), fc(C_MOV + 5)), (1, 4915));
    let x4 = Follow { agent: hd.a, ..x };
    d.flow_headway(&x4);
    assert_eq!(fc(C_UNK + 2), 1);
    let x5 = Follow { df: 70_000, ..x3 };
    d.flow_headway(&x5);
    assert_eq!(fc(C_MOV + 2 * (HCLASSES - 1)), 1);
    // A gate episode on the link: the refusal column.
    d.recs.rec(41).unwrap().set(R_G_EPS, 1);
    d.recs.rec(41).unwrap().set(R_G_LAST_T, 4095);
    d.flow_headway(&x3);
    assert_eq!((fc(C_REF + 4), fc(C_REF + 5)), (1, 820));
    // Classes.
    assert_eq!(
        [0, 1, 2, 3, 4, 5, 6, 8, 9, 15, 16, 99].map(|n| hclass(0, n)),
        [0, 1, 2, 3, 4, 4, 5, 5, 6, 6, 7, 7]
    );
    assert_eq!(hclass(crate::crossing::headway::WIDE_LIMIT, 1), 8);
    // The headway calls `follow` once per headway, with its values, and
    // its cells are those of `record_with`.
    static ON: AtomicU32 = AtomicU32::new(0);
    static HC: HeadwayClock = HeadwayClock::new();
    static HT: HeadwayTable = HeadwayTable::new();
    static HCELLS: HeadwayCells = HeadwayCells::new();
    static HS: HeadwayStats = HeadwayStats::new();
    let hw = Headway {
        on: &ON,
        clock: &HC,
        table: &HT,
        cells: &HCELLS,
        stats: &HS,
    };
    hw.bind();
    let seen = core::cell::Cell::new(None);
    hw.substep(0.0125);
    hw.record_full(7, 1, 2, 1, 0, false, &|_, _| None, &|x| seen.set(Some(*x)));
    assert_eq!(seen.get(), None, "the first crossing is no headway");
    hw.substep(0.0125);
    hw.substep(0.0125);
    hw.record_full(7, 1, 2, 2, 0, false, &|_, _| None, &|x| seen.set(Some(*x)));
    let y = seen.get().unwrap();
    assert_eq!((y.agent, y.d, y.prev_s, y.now_s), (2, 1638, 2, 4));
    // Lines.
    let _ = d.begin(0, 0, false);
    d.end(true);
    let s = d.flow.stats.snapshot();
    let l = format!("{}", DischargeLine(&s, TG_QUEUED as usize));
    assert!(l.contains("; 2 2 [0.7 0.7 0.7 3.8]"), "{l}");
    let z = FlowSnapshot::all(u64::MAX);
    let mut lines: Vec<String> = (0..TGROUPS)
        .map(|g| format!("{}", DischargeLine(&z, g)))
        .collect();
    lines.push(format!("{}", DischargeMoreLine(&z)));
    let one = FlowSnapshot {
        cells: core::array::from_fn(|i| if i % 5 == 0 { 1 } else { u64::MAX }),
    };
    lines.extend((0..TGROUPS).map(|g| format!("{}", DischargeLine(&one, g))));
    lines.push(format!("{}", DischargeMoreLine(&one)));
    for l in lines {
        assert!(l.len() < 1_900, "{} bytes: {l}", l.len());
    }
}

#[test]
fn time_by_state() {
    use flow::*;
    let top = Some(20.0f32.to_bits());
    let v = |x: f32| x.to_bits();
    let st = |flags: u32, mv: bool, gap0: bool, v1: f32| state_of(flags, mv, || gap0, v(v1), top);
    // First match wins.
    assert_eq!(st(0x481, false, true, 0.0), AS_BOX);
    assert_eq!(st(0x2_0081, false, true, 0.0), AS_LOT);
    assert_eq!(st(0x40_0000, true, true, 5.0), AS_LOT);
    assert_eq!(st(0x81, false, true, 0.0), 2);
    assert_eq!(st(0x41, false, true, 0.0), 3);
    assert_eq!(st(0x21, false, true, 0.0), 4);
    assert_eq!(st(0x101, false, true, 0.0), 5);
    assert_eq!(st(0x201, false, true, 0.0), AS_GATE);
    assert_eq!(st(0x201, false, false, 0.0), 9, "gap not 0: nothing");
    assert_eq!(st(0x211, false, true, 0.0), 9, "line-bound: not the gate");
    assert_eq!(st(0x205, false, true, 0.0), 7);
    assert_eq!(st(0x8_0201, false, true, 0.0), 8);
    assert_eq!(st(0x5, false, true, 0.0), 10);
    assert_eq!(st(0x11, false, true, 0.0), 11);
    assert_eq!(st(0x1, false, true, 0.0), 12);
    assert_eq!(st(0x0, false, true, 0.0), 12);
    assert_eq!(st(0x5, true, true, 3.0), 13);
    assert_eq!(st(0x11, true, true, 3.0), 14);
    assert_eq!(st(0x1, true, true, 3.0), 15);
    assert_eq!(st(0x200, true, true, 9.9), AS_FREE);
    assert_eq!(st(0x0, true, true, 10.0), AS_FREE + 1);
    assert_eq!(st(0x0, true, true, 17.9), AS_FREE + 1);
    assert_eq!(st(0x0, true, true, 18.0), AS_FREE + 2);
    assert_eq!(state_of(0, true, || true, v(5.0), None), AS_FREE_UNKNOWN);
    assert_eq!(state_of(0, true, || true, v(5.0), Some(0)), AS_FREE_UNKNOWN);
    // The gap is read only for a standing released car.
    assert_eq!(state_of(0x11, false, || panic!("read"), v(0.0), top), 11);

    let d = delay!();
    let m = Mem::default();
    let rd = |a| m.get(a);
    let h = 0.0125f32.to_bits();
    let car = Car::new(&m, 0x0100_0000, 0x0200_0000, 50);
    let rec = 0x0300_0000u32;
    m.set(rec + REC_VMAX, 20.0f32.to_bits());
    let fc = |i| d.flow.cells.get(i);
    let at = MoveAt {
        link: 3,
        dir: 0,
        rec,
    };
    let body = |flags: u32, v0: f32, v1: f32| {
        car.state(&m, flags, v1, 0.0);
        d.on_move_at(&rd, car.a, car.a, car.e, 0, v0.to_bits(), &at)
    };
    // Sub-step 1: free at 19 (>= 0.9 of 20) on the lean path, changing
    // lanes (bit 12 newly set: a start).
    d.substep(h);
    car.state(&m, 0x1000, 19.0, 0.0);
    d.on_lean(&rd, car.a, rec, 50);
    assert_eq!((fc(A_N + AS_FREE + 2), fc(A_T + AS_FREE + 2)), (1, 819));
    assert_eq!((fc(A_LC), fc(A_LC + 1), fc(A_LC + 2)), (819, 1, 1));
    assert_eq!(fc(A_LEAN), 1);
    // Sub-step 2: still changing lanes (no new start), line-bound, moving.
    d.substep(h);
    let _ = body(0x1010, 19.0, 15.0);
    assert_eq!((fc(A_N + 14), fc(A_LC + 1), fc(A_LC + 2)), (1, 2, 1));
    // Sub-step 3: stops at the line (the snap) with bit 0 and 4.
    d.substep(h);
    let _ = body(0x11, 15.0, 0.4);
    assert_eq!(fc(A_N + 11), 1, "standing line-bound");
    // Sub-steps 4, 5: released, held by A's gate (gap 0), then moves.
    d.substep(h);
    m.set(car.a + AGENT_GAP, 0);
    let _ = body(0x201, 0.0, 0.0);
    assert_eq!(fc(A_N + AS_GATE), 1);
    d.substep(h);
    let _ = body(0x200, 0.0, 5.0);
    assert_eq!(fc(A_N + AS_FREE), 1, "5 < 0.5 of 20");
    // The sum over states is the car-time: 5 car sub-steps of 819 stamps.
    let n: u32 = (0..ASTATES).map(|k| fc(A_N + k)).sum();
    let t: u32 = (0..ASTATES).map(|k| fc(A_T + k)).sum();
    assert_eq!((n, t), (5, 5 * 819));
    // The lean body ends a gate episode of the car's record after a whole
    // sub-step without a refusal.
    d.flow.cells.reset();
    let r = d.recs.rec(50).unwrap();
    assert_ne!(r.get(R_G_FIRST), 0, "A's gate opened one in sub-step 4");
    d.substep(h);
    car.state(&m, 0, 10.0, 0.0);
    d.on_lean(&rd, car.a, rec, 50);
    assert_eq!(fc(D_END), 1);
    // The line.
    let _ = d.begin(0, 0, false);
    d.end(true);
    let s = d.flow.stats.snapshot();
    let l = format!("{}", TimeLine(&s));
    assert!(l.starts_with("car-time at 0x733ada, game car-hours and car sub-steps per state (first match; standing = v' 0 after the snap); total 0.00 h 1; in a box 0.00 h 0;"), "{l}");
    let z = FlowSnapshot::all(u64::MAX);
    let l = format!("{}", TimeLine(&z));
    assert!(l.len() < 1_900, "{} bytes: {l}", l.len());
    for w in 0..2 {
        let l = format!("{}", FlowInstallLine(w));
        assert!(l.len() < 1_900, "{} bytes: {l}", l.len());
    }
    assert!(format!("{}", FlowInstallLine(0)).contains("after 8 dt"));
}
