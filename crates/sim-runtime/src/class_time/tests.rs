use core::cell::RefCell;
use std::collections::HashMap;

use super::*;
use crate::micro_step::history::{self as hs, Acc};

macro_rules! classes {
    () => {{
        static ST: ClassState = ClassState::new();
        static FO: Focus = Focus::new();
        static MA: Marks = Marks::new();
        static CE: ClassCells = ClassCells::new();
        static SS: ClassStats = ClassStats::new();
        Classes {
            state: &ST,
            focus: &FO,
            marks: &MA,
            cells: &CE,
            stats: &SS,
        }
    }};
}

#[derive(Default)]
struct Mem(RefCell<HashMap<u32, u32>>);

impl Mem {
    fn rd(&self, a: u32) -> u32 {
        self.0.borrow().get(&a).copied().unwrap_or(0)
    }
    fn wr(&self, a: u32, v: u32) {
        self.0.borrow_mut().insert(a, v);
    }
}

const VEH: u32 = 0x0300_0000;
const A: u32 = 0x0100_0000;
const E: u32 = 0x0400_0014;

fn env(pairs: &[(&str, &str)]) -> Result<ClassConfig, ClassEnvError> {
    ClassConfig::from_env(
        |k| {
            pairs
                .iter()
                .find(|(n, _)| *n == k)
                .map(|(_, v)| (*v).to_string())
        },
        &crate::car_step::CarStepConfig::default(),
    )
}

/// Every class, and the first match where several bits are set.
#[test]
fn class_table_and_first_match_order() {
    let cases: [(u32, Class); 17] = [
        (1 << 10, Class::Box),
        (1 << 22, Class::LotCurve),
        (1 << 17, Class::LotCurve),
        (1 << 1, Class::Hold),
        (1 << 5, Class::Wait5),
        (1 << 6, Class::Wait6),
        (1 << 7, Class::Wait7),
        (1 << 8, Class::Wait8),
        (1 << 12, Class::LaneChange),
        (1 << 13, Class::LaneChange),
        (1 << 18, Class::ArriveStop),
        (1 << 19, Class::ArriveCurb),
        (1 << 20, Class::ArriveLot),
        (0x7 << 18, Class::ArriveStop),
        (0x3 << 19, Class::ArriveCurb),
        (1 << 9, Class::Released),
        (0, Class::Free),
    ];
    for (fl, c) in cases {
        assert_eq!(class_of(fl), c, "{fl:#x}");
    }
    assert_eq!(class_of(0x5), Class::StopLeader);
    assert_eq!(class_of(0x15), Class::StopLeader, "leader before line");
    assert_eq!(class_of(0x11), Class::StopLine);
    assert_eq!(class_of(0x1), Class::StopNeither);
    // Bits that name no class (3, 11, 14-16, 21, 23+) leave a car free.
    assert_eq!(
        class_of(0x8 | 0x800 | 0x1_C000 | 0x20_0000 | 0xFF80_0000),
        Class::Free
    );
    // The order: each class wins over every later one.
    let bits: [u32; CLASSES] = [
        1 << 10,
        1 << 22,
        1 << 1,
        1 << 5,
        1 << 6,
        1 << 7,
        1 << 8,
        1 << 12,
        1 << 18,
        1 << 19,
        1 << 20,
        0x5,
        0x11,
        0x1,
        1 << 9,
        0,
    ];
    for i in 0..CLASSES {
        let all_later = bits[i..].iter().fold(0, |a, b| a | b);
        assert_eq!(class_of(all_later), Class::ALL[i], "class {i}");
    }
    // Released only outside stop mode.
    assert_eq!(class_of((1 << 9) | 1), Class::StopNeither);
    assert_eq!(CLASS_NAMES.len(), CLASSES);
}

/// The motion split at 1.0 (the sampler's threshold), NaN and negatives
/// as standing.
#[test]
fn motion_split_at_one() {
    let b = f32::to_bits;
    assert!(!moving(b(0.999_999)));
    assert!(moving(b(1.0)));
    assert!(moving(b(1e30)));
    assert!(moving(b(f32::INFINITY)));
    assert!(!moving(b(f32::NAN)));
    assert!(!moving(b(-5.0)));
    assert!(!moving(b(0.0)) && !moving(b(-0.0)));
    assert_eq!(motion_of(b(0.0), b(0.5)), Motion::Standing);
    assert_eq!(motion_of(b(0.5), b(1.0)), Motion::Starting);
    assert_eq!(motion_of(b(1.0), b(300.0)), Motion::Moving);
    assert_eq!(motion_of(b(2.0), b(0.99)), Motion::Stopping);
}

/// The histogram bins of `v'` (lower edge inclusive).
#[test]
fn speed_bins() {
    let bin = |v: f32| speed_bin(v.to_bits());
    assert_eq!(bin(1.0), 0);
    assert_eq!(bin(9.999), 0);
    assert_eq!(bin(10.0), 1);
    assert_eq!(bin(49.9), 1);
    assert_eq!(bin(50.0), 2);
    assert_eq!(bin(100.0), 3);
    assert_eq!(bin(199.9), 3);
    assert_eq!(bin(200.0), 4);
    assert_eq!(bin(399.9), 4);
    assert_eq!(bin(400.0), 5);
    assert_eq!(bin(1e9), 5);
    for (e, v) in BIN_EDGES.iter().zip([10.0f32, 50.0, 100.0, 200.0, 400.0]) {
        assert_eq!(*e, v.to_bits());
    }
}

/// Rows: two groups of the 13 link classes and the box row.
#[test]
fn rows_round_trip() {
    for g in [G_FOCUS, G_REST] {
        for c in &Class::ALL[1..] {
            let r = row_of(*c, g);
            assert!(r < ROW_BOX);
            assert_eq!(row_parts(r), (g, *c as usize));
        }
    }
    assert_eq!(row_of(Class::Box, G_FOCUS), ROW_BOX);
    assert_eq!(row_of(Class::Box, G_REST), ROW_BOX);
    assert_eq!(row_parts(ROW_BOX), (G_BOX, 0));
}

/// The settings: values, the focus list, the refusals (verbatim).
#[test]
fn parse_and_refusals() {
    use super::CLASS_TIME_ENV as C;
    use super::CLASS_TIME_LINKS_ENV as L;
    assert_eq!(env(&[]).unwrap(), ClassConfig::OFF);
    assert_eq!(env(&[(C, "0")]).unwrap(), ClassConfig::OFF);
    let c = env(&[(C, " 1 ")]).unwrap();
    assert!(c.requested && c.n_focus == 0);
    assert_eq!(c.to_string(), "on (count only), no focus set");
    let c = env(&[(C, "1"), (L, "17:1,18:1,19:1,20:1,37:0,38:0")]).unwrap();
    assert_eq!(c.focus(), &[35, 37, 39, 41, 74, 76]);
    assert_eq!(
        c.to_string(),
        "on (count only), focus 17:1,18:1,19:1,20:1,37:0,38:0"
    );
    let c = env(&[(C, "1"), (L, " 0:0 , 16383:1 ")]).unwrap();
    assert_eq!(c.focus(), &[0, 32767]);
    let sixteen = (0..16)
        .map(|i| format!("{i}:0"))
        .collect::<Vec<_>>()
        .join(",");
    assert_eq!(env(&[(C, "1"), (L, &sixteen)]).unwrap().n_focus, 16);
    assert_eq!(
        env(&[(C, "on")]).unwrap_err().to_string(),
        "SC13_CLASS_TIME=\"on\": expected 0 or 1"
    );
    let bad_links =
        "expected 1 to 16 link:dir pairs separated by commas (link 0 to 16383, dir 0 or 1)";
    let seventeen = format!("{sixteen},16:1");
    for bad in [
        "",
        "17",
        "17:2",
        "17:-1",
        "-1:0",
        "16384:0",
        "17:1,",
        "17:1;18:1",
        "a:1",
        seventeen.as_str(),
    ] {
        assert_eq!(
            env(&[(C, "1"), (L, bad)]).unwrap_err().to_string(),
            format!("SC13_CLASS_TIME_LINKS={bad:?}: {bad_links}"),
            "{bad:?}"
        );
    }
    assert_eq!(
        env(&[(L, "17:1")]).unwrap_err().to_string(),
        "SC13_CLASS_TIME_LINKS=\"17:1\": needs SC13_CLASS_TIME=1 (the focus set splits its cells)"
    );
    assert_eq!(
        env(&[(C, "0"), (L, "17:1")]).unwrap_err().problem,
        ClassEnvProblem::LinksAlone
    );
    let with = |cs: crate::car_step::CarStepConfig| {
        ClassConfig::from_env(|k| (k == C).then(|| "1".to_string()), &cs)
            .unwrap_err()
            .to_string()
    };
    assert_eq!(
        with(crate::car_step::CarStepConfig {
            extra: Some(Default::default()),
            ..Default::default()
        }),
        "SC13_CLASS_TIME=\"1\": not valid with SC13_CAR_STEP_EXTRA (an extra piece runs the pre-pass call #6 0x7360b7, where the sub-step serial is kept, without moving a car)"
    );
    assert_eq!(
        with(crate::car_step::CarStepConfig {
            part_time: true,
            ..Default::default()
        }),
        "SC13_CLASS_TIME=\"1\": not valid with SC13_CAR_STEP_PART_TIME (both put their own stub at the pre-pass call #6 0x7360b7, where the count keeps the sub-step serial)"
    );
    assert_eq!(
        with(crate::car_step::CarStepConfig {
            two_rate: crate::two_rate::PARTS_FORM,
            ..Default::default()
        }),
        "SC13_CLASS_TIME=\"1\": not valid with SC13_CAR_STEP_TWO_RATE in the parts form (both put their own stub at the pre-pass call #6 0x7360b7, where the count keeps the sub-step serial)"
    );
}

/// A car at `A` (entry `E`, `transIdx` 7) with flags, speed and leg;
/// `veh` with `h`.
fn car(m: &Mem, flags: u32, v: f32, leg: u32, h: f32) {
    m.wr(A + f::FLAGS, flags);
    m.wr(A + f::V, v.to_bits());
    m.wr(A + f::LEG, leg);
    m.wr(E + f::TI, 7);
    m.wr(VEH + f::VEH_H, h.to_bits());
}

/// One car step: before, the update (`v1`, `fl1`), after.
fn step(x: &Classes<'_>, m: &Mem, serial: u32, v1: f32, fl1: u32, help: Option<usize>) {
    let rd = |a| m.rd(a);
    let b = x.before(&rd, VEH, A, E);
    m.wr(A + f::V, v1.to_bits());
    m.wr(A + f::FLAGS, fl1);
    x.after(&rd, &b, A, serial, help);
}

/// The time, the distance, the snap, the motion, the bins, the focus
/// split and the sub-steps; the fold and the wide cells.
#[test]
fn after_counts_time_distance_and_rows() {
    let x = classes!();
    let cfg = env(&[(CLASS_TIME_ENV, "1"), (CLASS_TIME_LINKS_ENV, "17:1")]).unwrap();
    x.arm(&cfg, false, false);
    let m = Mem::default();
    let h = 0.0125f32;
    let q = u64::from(quanta(h).unwrap());
    // A free car on the focus leg 35 (17:1), 300 -> 320.
    car(&m, 0, 300.0, 35, h);
    step(&x, &m, 5, 320.0, 0, None);
    // A stop+line car on leg 36 (rest), 0.4 -> 0.45 with bit 0: snapped to 0.
    car(&m, 0x11, 0.4, 36, h);
    step(&x, &m, 5, 0.45, 0x11, None);
    // A box car (leg 35 is its approach: not the focus).
    car(&m, 1 << 10, 50.0, 35, h);
    step(&x, &m, 6, 60.0, 1 << 10, None);
    // A bad h: counted apart only.
    car(&m, 0, 10.0, 35, f32::NAN);
    step(&x, &m, 6, 10.0, 0, None);
    // A negative leg (-1): the rest.
    car(&m, 0, 5.0, 0xFFFF_FFFF, h);
    step(&x, &m, 7, 0.5, 0, None);
    x.fold();
    let s = x.stats.snapshot();
    assert_eq!(s.frames, 1);
    let fr = row_of(Class::Free, G_FOCUS);
    let at = main_at(fr, Motion::Moving as usize);
    assert_eq!(s.get(at), 1);
    assert_eq!(s.wide(at + 1), q);
    assert_eq!(
        s.wide(at + 3),
        u64::from(dist_units(h.to_bits(), 320f32.to_bits()))
    );
    assert_eq!(s.wide(at + 3), 400_000, "0.0125 dt x 320 m/dt = 4 m");
    assert_eq!(s.get(hist_at(fr, 4)), 1, "320 m/dt in 200-400");
    assert_eq!(s.get(hist_at(fr, 4) + 1), q >> 8);
    let sl = row_of(Class::StopLine, G_REST);
    let at = main_at(sl, Motion::Standing as usize);
    assert_eq!((s.get(at), s.wide(at + 3)), (1, 0), "the snap: no distance");
    let at = main_at(ROW_BOX, Motion::Moving as usize);
    assert_eq!(s.get(at), 1);
    assert_eq!(s.wide(at + 3), 75_000, "0.0125 x 60 = 0.75 m");
    assert_eq!(s.get(C_BAD_H), 1);
    let at = main_at(row_of(Class::Free, G_REST), Motion::Stopping as usize);
    assert_eq!(s.get(at), 1, "leg -1 is not a focus leg; 5 -> 0.5 stopping");
    assert_eq!(s.get(C_SUBSTEPS), 3, "serials 5, 6, 7");
    assert_eq!(s.wide(C_SUBSTEP_T), 3 * q);
    // The totals.
    let t = TotalLine(&s).to_string();
    assert!(
        t.starts_with("frames 1; car steps / game s / m: all 4 / "),
        "{t}"
    );
    assert!(
        t.contains("sub-steps 3 (game s 4.5), car steps per sub-step 1.3"),
        "{t}"
    );
    assert!(t.contains("checks: bad h 1, unread 0"), "{t}");
    // Wide cells carry.
    let c = x.cells;
    c.add_wide(10, u32::MAX);
    c.add_wide(10, 2);
    assert_eq!((c.get(10), c.get(11)), (1, 1));
}

/// The helper's outcome from its sink: the helper's own reasons.
#[test]
fn helped_and_left_split() {
    let acc = |bits: u32, notes: u32, reason: u32, started: bool| Acc {
        bits,
        notes,
        reason,
        started,
    };
    assert_eq!(help_of(true, &acc(hs::HB_KNOWN, 0, 0, false)), H_HELPED);
    assert_eq!(help_of(true, &acc(hs::HB_FREE, 0, 0, false)), H_HELPED);
    assert_eq!(help_of(false, &acc(hs::HB_START, 0, 0, true)), H_STARTED);
    assert_eq!(help_of(false, &acc(hs::HB_FREE, 0, 0, false)), H_FREE);
    assert_eq!(help_of(false, &acc(hs::HB_ACCEL, 0, 0, false)), H_FREE);
    assert_eq!(help_of(false, &acc(hs::HB_FREE_BRAKE, 0, 0, false)), H_FREE);
    for (r, want) in [
        (hs::HN_R_NOT_FOLLOWER, H_ST_NOT_FOLLOWER),
        (hs::HN_R_START_OFF, H_ST_START_OFF),
        (hs::HN_R_HELD, H_ST_HELD),
        (hs::HN_R_LEAD_LANE, H_ST_LEADER_ROW),
        (hs::HN_R_STALE, H_ST_LEADER_ROW),
        (hs::HN_R_FOREIGN, H_ST_LEADER_ROW),
        (hs::HN_R_OWN_LANE, H_ST_OWN_LANE),
        (hs::HN_R_OTHER, H_ST_OTHER),
    ] {
        assert_eq!(help_of(false, &acc(0, 0, r, false)), want, "{r:#x}");
    }
    assert_eq!(help_of(false, &acc(hs::HB_NOBIND, 0, 0, false)), H_NO_BIND);
    assert_eq!(
        help_of(false, &acc(hs::HB_OWN_LANE, 0, 0, false)),
        H_OWN_LANE
    );
    assert_eq!(
        help_of(false, &acc(hs::HB_EXCL, hs::HN_EX_K1, 0, false)),
        H_K1
    );
    assert_eq!(
        help_of(false, &acc(hs::HB_EXCL, hs::HN_EX_NOLINE, 0, false)),
        H_LINE_RULE
    );
    assert_eq!(
        help_of(false, &acc(hs::HB_EXCL, hs::HN_EX_REDLINE, 0, false)),
        H_LINE_RULE
    );
    assert_eq!(
        help_of(false, &acc(hs::HB_EXCL, hs::HN_EX_MASK, 0, false)),
        H_EXCL_BIT
    );
    assert_eq!(help_of(false, &acc(hs::HB_ODD, 0, 0, false)), H_OTHER);
    assert_eq!(help_of(false, &Acc::default()), H_OTHER);
    assert_eq!(HELP_NAMES.len(), HELPS);
    assert_eq!(fb_out(Some(H_HELPED)), 0);
    assert_eq!(fb_out(Some(H_STARTED)), 1);
    assert_eq!(fb_out(Some(H_NO_BIND)), 2);
    assert_eq!(fb_out(None), 2);
}

/// The helper split in the cells: time by row, motion and outcome.
#[test]
fn helper_split_in_cells() {
    let x = classes!();
    x.arm(&env(&[(CLASS_TIME_ENV, "1")]).unwrap(), true, false);
    let m = Mem::default();
    let h = 1.0 / 30.0;
    car(&m, 0x5, 0.0, 36, h);
    step(&x, &m, 1, 40.0, 0x5, Some(H_STARTED));
    car(&m, 0x5, 0.0, 36, h);
    step(&x, &m, 1, 0.0, 0x5, Some(H_ST_HELD));
    car(&m, 0x15, 200.0, 36, h);
    step(&x, &m, 1, 150.0, 0x15, Some(H_HELPED));
    x.fold();
    let s = x.stats.snapshot();
    let r = row_of(Class::StopLeader, G_REST);
    let st = (u64::from(quanta(h).unwrap())) >> 8;
    assert_eq!(s.get(help_at(r, Motion::Starting as usize, H_STARTED)), st);
    assert_eq!(s.get(help_at(r, Motion::Standing as usize, H_ST_HELD)), st);
    assert_eq!(s.get(help_at(r, Motion::Moving as usize, H_HELPED)), st);
    let l = HelpLine(&s, r).to_string();
    assert!(
        l.starts_with("rest stop+leader (0+2): game s by outcome [helped, started, free, "),
        "{l}"
    );
    assert!(l.contains("; starting [0.0 4.0 0.0"), "{l}");
}

/// Part 2: the bits at the binding, the mark, its outcome at the speed
/// update of the same sub-step (never another sub-step or agent).
#[test]
fn forced_brake_carry() {
    let x = classes!();
    x.arm(&env(&[(CLASS_TIME_ENV, "1")]).unwrap(), true, true);
    let m = Mem::default();
    let rd = |a| m.rd(a);
    let h = 1.0 / 30.0;
    // Bit 15 on a moving link car, bound at serial 9; helped at 9.
    car(&m, 0x15 | (1 << 15), 200.0, 36, h);
    x.binding(&rd, E, A, 9);
    step(&x, &m, 9, 150.0, 0x15, Some(H_HELPED));
    // Both bits on a standing car; left to the game at 10.
    car(&m, 0x5 | (3 << 15), 0.0, 36, h);
    x.binding(&rd, E, A, 10);
    step(&x, &m, 10, 0.0, 0x5, Some(H_ST_HELD));
    // Bit 16 at 11, the speed update at 12: not consumed (another
    // sub-step); then nothing left for 12.
    car(&m, 0x5 | (2 << 15), 0.0, 36, h);
    x.binding(&rd, E, A, 11);
    step(&x, &m, 12, 0.0, 0x5, None);
    // Bit 15 on a box car, standing, consumed by another agent: no.
    car(&m, (1 << 10) | (1 << 15), 0.0, 36, h);
    x.binding(&rd, E, A, 13);
    let b = x.before(&rd, VEH, A + 0x1000, E);
    x.after(&rd, &b, A + 0x1000, 13, None);
    // No bits: only the call.
    car(&m, 0x5, 0.0, 36, h);
    x.binding(&rd, E, A, 14);
    // An implausible entry: counted, not marked.
    car(&m, 0x5 | (1 << 15), 0.0, 36, h);
    x.binding(&rd, 0x10, A, 15);
    x.fold();
    let s = x.stats.snapshot();
    assert_eq!(s.get(C_BIND), 6);
    assert_eq!(s.get(fb_at(0, false, true)), 1, "15 only, link moving");
    assert_eq!(s.get(fb_at(2, false, false)), 1, "both, link standing");
    assert_eq!(s.get(fb_at(1, false, false)), 1, "16 only, link standing");
    assert_eq!(s.get(fb_at(0, true, false)), 1, "15 only, box standing");
    assert_eq!(s.get(fb_at(0, false, false)), 1, "15 only, unmarked");
    assert_eq!(s.get(C_FB_MARKED), 4);
    assert_eq!(s.get(C_FB_AT), 1, "15 only: the helper ran (dropped)");
    assert_eq!(s.get(C_FB_AT + 2 * FB_OUTS + 2), 1, "both: left");
    let total: u64 = (0..FB_KINDS * FB_OUTS).map(|i| s.get(C_FB_AT + i)).sum();
    assert_eq!(total, 2);
    let l = ForcedLine(&s).to_string();
    assert_eq!(
        l,
        "binding calls 6 (0x735547 + 0x73557a); car steps with bit [15 only, 16 only, both]: link standing [1 1 1], link moving [1 0 0], box standing [1 0 0], box moving [0 0 0]; marked 4; at the speed update of the same sub-step: helper ran (dropped) [1 0 0], started [0 0 0], left to the game [0 0 1]; not reached 2"
    );
    // Off: nothing is consumed, nothing marked.
    x.disarm();
    assert!(!x.state.forced());
}

/// Every line stays under 1,900 bytes with every cell at its largest.
#[test]
fn lines_are_bounded() {
    for v in [0, 7, 123_456_789, u64::MAX] {
        let s = ClassSnapshot::all(v);
        let mut ls = vec![TotalLine(&s).to_string(), ForcedLine(&s).to_string()];
        for r in 0..ROWS {
            ls.push(ClassLine(&s, r).to_string());
            ls.push(HelpLine(&s, r).to_string());
        }
        for l in &ls {
            let full = format!("class time helper hour (game min 1440 -> 1500): {l}");
            assert!(full.len() < 1_900, "{} bytes: {full}", full.len());
        }
    }
    let cfg = env(&[(CLASS_TIME_ENV, "1"), (CLASS_TIME_LINKS_ENV, "17:1,18:1")]).unwrap();
    for (micro, forced) in [(false, false), (true, true)] {
        let l = InstallLine {
            cfg: &cfg,
            micro,
            forced,
        }
        .to_string();
        assert!(l.len() < 1_900, "{} bytes", l.len());
    }
}

/// The class line's form.
#[test]
fn class_line_form() {
    let x = classes!();
    x.arm(&env(&[(CLASS_TIME_ENV, "1")]).unwrap(), false, false);
    let m = Mem::default();
    car(&m, 0x15, 300.0, 36, 1.0 / 15.0);
    step(&x, &m, 1, 330.0, 0x15, None);
    x.fold();
    let s = x.stats.snapshot();
    let r = row_of(Class::StopLeader, G_REST);
    assert!(row_used(&s, r));
    assert_eq!(
        ClassLine(&s, r).to_string(),
        "rest stop+leader (0+2): car steps / game s / m: standing 0 / 0.0 / 0.0, starting 0 / 0.0 / 0.0, moving 1 / 8.0 / 22.0, stopping 0 / 0.0 / 0.0; starting + moving by v' (m/dt) [<10 10-50 50-100 100-200 200-400 >=400] car steps [0 0 0 0 1 0] game s [0.0 0.0 0.0 0.0 8.0 0.0]"
    );
    assert_eq!(RowName(ROW_BOX).to_string(), "box (leg not a link)");
}
