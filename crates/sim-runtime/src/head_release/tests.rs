//! Host tests of the §36.37 head-car release: the decision, the record
//! rules (through a Rust model of the three stubs' paths, the reference of
//! the x86 round trip), the follow-up ring, the scope, the setting and the
//! log line.

use std::cell::RefCell;
use std::collections::HashMap;

use super::*;

const A: u32 = 0x0400_0010;
const B: u32 = 0x0400_1010;
const ZERO: u32 = 0;
const NEG_ZERO: u32 = 0x8000_0000;

fn v(x: f32) -> u32 {
    x.to_bits()
}

// ---------------------------------------------------------------------------
// The decision.

#[test]
fn decide_releases_a_standing_signal_wait_as_c_does() {
    for mode in [HeadMode::Signal, HeadMode::Both] {
        let d = decide(0x80, ZERO, Path::Plain.kinds(), mode);
        assert_eq!(
            d.action,
            Action::Release {
                kind: Kind::Signal,
                flags: 0x200,
                write: true
            },
            "{mode:?}"
        );
        assert!(d.candidate && !d.allway_yield);
    }
    // Every other bit is kept; -0.0 is a standing car too.
    let f = 0x8000_1C8F;
    let d = decide(f, NEG_ZERO, Path::Turn.kinds(), HeadMode::Both);
    assert_eq!(
        d.action,
        Action::Release {
            kind: Kind::Signal,
            flags: (f & !0x80) | 0x200,
            write: true
        }
    );
}

#[test]
fn decide_releases_a_merge_wait_without_bit_9() {
    for mode in [HeadMode::Merge, HeadMode::Both] {
        let d = decide(0x100 | 0x3, ZERO, Path::Turn.kinds(), mode);
        assert_eq!(
            d.action,
            Action::Release {
                kind: Kind::Merge,
                flags: 0x3,
                write: true
            },
            "{mode:?}"
        );
    }
    // At the plain path bit 8 is not this path's.
    let d = decide(0x100, ZERO, Path::Plain.kinds(), HeadMode::Both);
    assert_eq!(d.action, Action::Withhold(Withheld::NotThisPath));
    assert!(d.candidate);
}

#[test]
fn decide_withholds_in_the_spec_order() {
    let k = Path::Turn.kinds();
    let m = HeadMode::Both;
    // Moving (any nonzero bits, NaN included), then bit 9, then no wait.
    for bits in [v(0.001), v(-0.5), v(600.0), 0x7FC0_0000, 1] {
        let d = decide(0x80, bits, k, m);
        assert_eq!(d.action, Action::Withhold(Withheld::Moving), "{bits:#x}");
        assert!(!d.candidate);
    }
    let d = decide(0x280, ZERO, k, m);
    assert_eq!(d.action, Action::Withhold(Withheld::Released));
    assert!(!d.candidate);
    let d = decide(0x60 | 0x1, ZERO, k, m);
    assert_eq!(d.action, Action::Withhold(Withheld::NoWait));
    assert!(!d.candidate && !d.allway_yield);
}

#[test]
fn decide_by_mode() {
    let k = Path::Turn.kinds();
    // Signal only: bit 8 withheld by the setting.
    let d = decide(0x100, ZERO, k, HeadMode::Signal);
    assert_eq!(d.action, Action::Withhold(Withheld::ModeOff));
    // Merge only: bit 7 withheld by the setting; at the plain path too.
    let d = decide(0x80, ZERO, k, HeadMode::Merge);
    assert_eq!(d.action, Action::Withhold(Withheld::ModeOff));
    let d = decide(0x80, ZERO, Path::Plain.kinds(), HeadMode::Merge);
    assert_eq!(d.action, Action::Withhold(Withheld::ModeOff));
    // Both bits with merge only: the spec's "else if" takes bit 8.
    let d = decide(0x180, ZERO, k, HeadMode::Merge);
    assert_eq!(
        d.action,
        Action::Release {
            kind: Kind::Merge,
            flags: 0x80,
            write: true
        }
    );
    // Both bits otherwise: bit 7 first.
    let d = decide(0x180, ZERO, k, HeadMode::Both);
    assert_eq!(
        d.action,
        Action::Release {
            kind: Kind::Signal,
            flags: 0x300,
            write: true
        }
    );
    // Count: both kinds evaluated, never written.
    for (f, kind, new) in [(0x80, Kind::Signal, 0x200), (0x100, Kind::Merge, 0)] {
        let d = decide(f, ZERO, k, HeadMode::Count);
        assert_eq!(
            d.action,
            Action::Release {
                kind,
                flags: new,
                write: false
            }
        );
    }
    // Off releases nothing.
    let d = decide(0x80, ZERO, k, HeadMode::Off);
    assert_eq!(d.action, Action::Withhold(Withheld::ModeOff));
}

#[test]
fn decide_never_touches_all_way_or_yield() {
    for extra in [0x20u32, 0x40, 0x60] {
        let d = decide(0x80 | extra, ZERO, Path::Turn.kinds(), HeadMode::Both);
        assert!(d.allway_yield && d.candidate);
        let Action::Release { flags, .. } = d.action else {
            panic!("released as written")
        };
        assert_eq!(flags & 0x60, extra, "bits 5 / 6 kept");
        // Only bits 7, 8, 9 ever change.
        assert_eq!(flags ^ (0x80 | extra), 0x280);
    }
    // Every flags word: the change is within 0x380.
    for f in (0..0x1000u32).chain([0xFFFF_FFFF, 0xFFFF_FD7F]) {
        for mode in [HeadMode::Signal, HeadMode::Merge, HeadMode::Both] {
            for p in [Path::Plain, Path::Turn] {
                if let Action::Release { flags, .. } = decide(f, ZERO, p.kinds(), mode).action {
                    assert_eq!((flags ^ f) & !0x380, 0, "{f:#x} {mode:?}");
                    assert_eq!(f & 0x200, 0, "never a car with bit 9");
                }
            }
        }
    }
}

#[test]
fn bit_tests_are_exact() {
    assert!(is_zero_bits(0) && is_zero_bits(NEG_ZERO));
    assert!(!is_zero_bits(1) && !is_zero_bits(v(1e-30)));
    assert!(is_positive_bits(v(0.001)) && is_positive_bits(v(f32::INFINITY)));
    assert!(is_positive_bits(1), "the smallest subnormal");
    assert!(!is_positive_bits(0) && !is_positive_bits(NEG_ZERO));
    assert!(!is_positive_bits(v(-1.0)) && !is_positive_bits(0x7FC0_0000));
    for x in [0.0f32, -0.0, 1e-40, 0.5, 600.0, -3.0, f32::NAN] {
        assert_eq!(is_zero_bits(x.to_bits()), x == 0.0, "{x}");
        assert_eq!(is_positive_bits(x.to_bits()), x > 0.0, "{x}");
    }
}

// ---------------------------------------------------------------------------
// A model of the three stubs (the paths of `live::*_stub`, instruction for
// instruction in effect), on a fake agent memory.

struct World {
    mem: RefCell<HashMap<u32, u32>>,
    rec: GoRecord,
    cells: HeadCells,
    ring: ReleaseRing,
    mode: HeadMode,
    writes: RefCell<u32>,
}

impl World {
    fn new(mode: HeadMode) -> Self {
        Self {
            mem: RefCell::new(HashMap::new()),
            rec: GoRecord::new(),
            cells: HeadCells::new(),
            ring: ReleaseRing::new(),
            mode,
            writes: RefCell::new(0),
        }
    }

    fn car(&self, a: u32, flags: u32, v_bits: u32) {
        let mut m = self.mem.borrow_mut();
        m.insert(a + 0x40, flags);
        m.insert(a + 0x15c, v_bits);
    }

    fn flags(&self, a: u32) -> u32 {
        self.mem.borrow().get(&(a + 0x40)).copied().unwrap_or(0)
    }

    fn body(&self, agent: u32, path: Path) {
        let rd = |a: u32| self.mem.borrow().get(&a).copied().unwrap_or(0);
        let wr = |a: u32, x: u32| {
            *self.writes.borrow_mut() += 1;
            self.mem.borrow_mut().insert(a, x);
        };
        let _ = release(&rd, &wr, agent, path, self.mode, &self.cells, &self.ring);
    }

    /// `0x730176` in scope: `go` = the original's answer, `leg_counter` =
    /// `[esp+0x28]`, `ebp` = the walk's agent.
    fn stop(&self, ebp: u32, leg_counter: u32, go: bool) {
        self.cells.bump(HeadCell::Queries);
        if !go {
            self.rec.clear();
            return;
        }
        self.cells.bump(HeadCell::Go);
        let leg = leg_counter.wrapping_sub(1);
        self.rec.set(ebp, leg);
        if leg == 0 {
            self.cells.bump(HeadCell::GoLeg0);
        }
    }

    /// `0x73018b` in scope.
    fn ctype(&self, ebp: u32, ctype: u32) {
        use HeadCell as C;
        self.cells.bump(C::CtypeCalls);
        let a = self.rec.agent.load(Ordering::Relaxed);
        if a == 0 {
            return self.cells.bump(C::NoRecord);
        }
        if ctype == 4 || ctype == 5 {
            return self.cells.bump(C::Ctype45);
        }
        self.rec.clear();
        if a != ebp {
            return self.cells.bump(C::NoRecord);
        }
        if self.rec.leg.load(Ordering::Relaxed) != 0 {
            return self.cells.bump(C::LegNot0);
        }
        let speed = self.mem.borrow().get(&(ebp + 0x15c)).copied().unwrap_or(0);
        if !is_zero_bits(speed) {
            return self.cells.bump(C::Moving);
        }
        self.body(ebp, Path::Plain);
    }

    /// `0x7301ae` in scope: `arg` = `[esp+8]`, `leg_arg` = `[esp+0x14]`,
    /// `blocked` = the original's `al != 0`.
    fn turn(&self, ebp: u32, arg: u32, leg_arg: u32, blocked: bool) {
        use HeadCell as C;
        self.cells.bump(C::TurnCalls);
        let a = self.rec.agent.load(Ordering::Relaxed);
        self.rec.clear();
        if a == 0 || a != arg {
            return self.cells.bump(C::NoRecord);
        }
        if a != ebp {
            self.cells.bump(C::AgentNotEbp);
        }
        if leg_arg != 0 {
            return self.cells.bump(C::LegNot0);
        }
        if blocked {
            return self.cells.bump(C::Blocked);
        }
        if self.rec.leg.load(Ordering::Relaxed) != 0 {
            return self.cells.bump(C::LegDisagree);
        }
        let speed = self.mem.borrow().get(&(a + 0x15c)).copied().unwrap_or(0);
        if !is_zero_bits(speed) {
            return self.cells.bump(C::Moving);
        }
        self.body(a, Path::Turn);
    }

    /// A pass-through (inactive, kill switch, other `this`): the record is
    /// dropped.
    fn pass(&self) {
        self.rec.clear();
        self.cells.bump(HeadCell::Inactive);
    }

    /// Every cell except `nonzero` is 0 (cells taken).
    fn only(&self, nonzero: &[(HeadCell, u32)], what: &str) {
        let all = self.cells.take();
        for (i, x) in all.iter().enumerate() {
            let want = nonzero
                .iter()
                .find(|(c, _)| *c as usize == i)
                .map_or(0, |(_, n)| *n);
            assert_eq!(*x, want, "{what}: cell {i}");
        }
    }
}

#[test]
fn a_green_head_car_is_released_in_the_walk() {
    use HeadCell as C;
    let w = World::new(HeadMode::Both);
    w.car(A, 0x80, ZERO);
    // Leg counter 1 = leg 0; plain control type.
    w.stop(A, 1, true);
    w.ctype(A, 2);
    assert_eq!(w.flags(A), 0x200);
    assert_eq!(*w.writes.borrow(), 1);
    assert_eq!(w.rec.agent.load(Ordering::Relaxed), 0, "consumed");
    assert_eq!(w.ring.len(), 1);
    w.only(
        &[
            (C::Queries, 1),
            (C::Go, 1),
            (C::GoLeg0, 1),
            (C::CtypeCalls, 1),
            (C::EvalPlain, 1),
            (C::CandPlain, 1),
            (C::SignalPlain, 1),
        ],
        "plain release",
    );
    // A merge hold at control type 4: the record goes to 0x7301ae.
    w.car(B, 0x100, ZERO);
    w.stop(B, 1, true);
    w.ctype(B, 4);
    assert_eq!(w.rec.agent.load(Ordering::Relaxed), B, "kept for 0x7301ae");
    w.turn(B, B, 0, false);
    assert_eq!(w.flags(B), 0);
    assert_eq!(w.ring.len(), 2);
    w.only(
        &[
            (C::Queries, 1),
            (C::Go, 1),
            (C::GoLeg0, 1),
            (C::CtypeCalls, 1),
            (C::Ctype45, 1),
            (C::TurnCalls, 1),
            (C::EvalTurn, 1),
            (C::CandTurn, 1),
            (C::MergeTurn, 1),
        ],
        "turn release",
    );
}

#[test]
fn the_record_rules() {
    use HeadCell as C;
    let w = World::new(HeadMode::Both);
    w.car(A, 0x80, ZERO);
    w.car(B, 0x80, ZERO);
    // Stop answer: no record, so a (flow-impossible) ctype call finds none.
    w.stop(A, 1, false);
    w.ctype(A, 2);
    assert_eq!(w.flags(A), 0x80);
    w.only(
        &[(C::Queries, 1), (C::CtypeCalls, 1), (C::NoRecord, 1)],
        "stop",
    );
    // Agent mismatch at 0x73018b: consumed, nothing written.
    w.stop(A, 1, true);
    w.ctype(B, 2);
    assert_eq!((w.flags(A), w.flags(B)), (0x80, 0x80));
    assert_eq!(w.rec.agent.load(Ordering::Relaxed), 0);
    w.only(
        &[
            (C::Queries, 1),
            (C::Go, 1),
            (C::GoLeg0, 1),
            (C::CtypeCalls, 1),
            (C::NoRecord, 1),
        ],
        "mismatch",
    );
    // Stale record: consumed once, a second call finds none.
    w.stop(A, 1, true);
    w.ctype(A, 2);
    w.car(A, 0x80, ZERO);
    w.ctype(A, 2);
    assert_eq!(w.flags(A), 0x80, "no second release from one record");
    let _ = w.cells.take();
    // The next query overwrites: B's go replaces A's.
    w.stop(A, 1, true);
    w.stop(B, 1, true);
    w.ctype(A, 2);
    assert_eq!(w.flags(A), 0x80);
    let _ = w.cells.take();
    // Leg > 0 at either site.
    w.stop(A, 3, true);
    w.ctype(A, 2);
    w.stop(A, 2, true);
    w.ctype(A, 5);
    w.turn(A, A, 1, false);
    assert_eq!(w.flags(A), 0x80);
    w.only(
        &[
            (C::Queries, 2),
            (C::Go, 2),
            (C::CtypeCalls, 2),
            (C::Ctype45, 1),
            (C::TurnCalls, 1),
            (C::LegNot0, 2),
        ],
        "leg",
    );
    // 0x72f9c0 blocked; leg disagreement (record leg 1, argument 0).
    w.stop(A, 1, true);
    w.ctype(A, 4);
    w.turn(A, A, 0, true);
    w.stop(A, 2, true);
    w.ctype(A, 4);
    w.turn(A, A, 0, false);
    assert_eq!(w.flags(A), 0x80);
    w.only(
        &[
            (C::Queries, 2),
            (C::Go, 2),
            (C::GoLeg0, 1),
            (C::CtypeCalls, 2),
            (C::Ctype45, 2),
            (C::TurnCalls, 2),
            (C::Blocked, 1),
            (C::LegDisagree, 1),
        ],
        "blocked / disagree",
    );
    // A pass-through between the calls drops the record.
    w.stop(A, 1, true);
    w.pass();
    w.ctype(A, 2);
    assert_eq!(w.flags(A), 0x80);
    let _ = w.cells.take();
    // The argument is used at 0x7301ae; ebp only counted.
    w.stop(A, 1, true);
    w.ctype(A, 4);
    w.turn(B, A, 0, false);
    assert_eq!(w.flags(A), 0x200);
    assert_eq!(w.cells.get(C::AgentNotEbp), 1);
    let _ = w.cells.take();
    // A moving car is withheld by the stub's own test.
    w.car(B, 0x80, v(3.0));
    w.stop(B, 1, true);
    w.ctype(B, 2);
    assert_eq!(w.flags(B), 0x80);
    assert_eq!(w.cells.get(C::Moving), 1);
}

#[test]
fn count_mode_writes_nothing_and_counts_would_release() {
    use HeadCell as C;
    let w = World::new(HeadMode::Count);
    w.car(A, 0x80, ZERO);
    w.car(B, 0x100, ZERO);
    w.stop(A, 1, true);
    w.ctype(A, 3);
    w.stop(B, 1, true);
    w.ctype(B, 4);
    w.turn(B, B, 0, false);
    assert_eq!((w.flags(A), w.flags(B)), (0x80, 0x100));
    assert_eq!(*w.writes.borrow(), 0);
    assert_eq!(w.ring.len(), 2, "followed up too (the vanilla baseline)");
    assert_eq!(w.cells.get(C::SignalPlain), 1);
    assert_eq!(w.cells.get(C::MergeTurn), 1);
}

#[test]
fn each_mode_on_one_signal_car_and_one_merge_car() {
    use HeadCell as C;
    for (mode, sig, mer) in [
        (HeadMode::Count, 0x80, 0x100),
        (HeadMode::Signal, 0x200, 0x100),
        (HeadMode::Merge, 0x80, 0),
        (HeadMode::Both, 0x200, 0),
    ] {
        let w = World::new(mode);
        w.car(A, 0x80, ZERO);
        w.car(B, 0x100, ZERO);
        w.stop(A, 1, true);
        w.ctype(A, 5);
        w.turn(A, A, 0, false);
        w.stop(B, 1, true);
        w.ctype(B, 4);
        w.turn(B, B, 0, false);
        assert_eq!((w.flags(A), w.flags(B)), (sig, mer), "{mode:?}");
        let off = w.cells.get(C::ModeOff);
        let want_off = match mode {
            HeadMode::Signal | HeadMode::Merge => 1,
            _ => 0,
        };
        assert_eq!(off, want_off, "{mode:?}");
    }
}

#[test]
fn release_refuses_an_implausible_agent() {
    let cells = HeadCells::new();
    let ring = ReleaseRing::new();
    for a in [0u32, 0x100, 0x0400_0002, 0xFFFF_0000] {
        let d = release(
            &|_| panic!("no read"),
            &|_, _| panic!("no write"),
            a,
            Path::Plain,
            HeadMode::Both,
            &cells,
            &ring,
        );
        assert!(d.is_none());
    }
    assert_eq!(cells.get(HeadCell::BadPtr), 4);
}

// ---------------------------------------------------------------------------
// The follow-up ring and the scope.

#[test]
fn the_ring_checks_and_counts_overflow() {
    use HeadCell as C;
    let cells = HeadCells::new();
    let ring = ReleaseRing::new();
    let rd = |_| Some(0x7F7F_FFFF);
    let wr = |_, _| {};
    for i in 0..(RING as u32 + 3) {
        let a = 0x0500_0000 + i * 0x200;
        let _ = release(
            &|x| if x == a + 0x40 { 0x80 } else { 0 },
            &wr,
            a,
            Path::Plain,
            HeadMode::Both,
            &cells,
            &ring,
        );
    }
    assert_eq!(ring.len(), RING);
    assert_eq!(cells.get(C::RingFull), 3);
    assert_eq!(ring.check(&rd, &cells, false), RING);
    assert!(ring.is_empty());
    assert_eq!(cells.get(C::Moved), RING as u32);
    assert_eq!(cells.get(C::AtFrameEnd), 0);
    // Moved / not / unreadable, at the frame end.
    let _ = cells.take();
    for a in [A, B, 0x0400_2010] {
        assert!(ring.push(a));
    }
    let read = |x: u32| match x {
        _ if x == A + 0x15c => Some(v(0.75)),
        _ if x == B + 0x15c => Some(NEG_ZERO),
        _ => None,
    };
    assert_eq!(ring.check(&read, &cells, true), 3);
    assert_eq!(
        (
            cells.get(C::Moved),
            cells.get(C::NotMoved),
            cells.get(C::Unreadable),
            cells.get(C::AtFrameEnd)
        ),
        (1, 1, 1, 3)
    );
}

#[test]
fn the_scope_clears_the_record_and_folds() {
    use HeadCell as C;
    static ST: HeadState = HeadState::new();
    static ID: FastIdent = FastIdent::new();
    static RC: GoRecord = GoRecord::new();
    static CL: HeadCells = HeadCells::new();
    static RG: ReleaseRing = ReleaseRing::new();
    static SS: HeadStats = HeadStats::new();
    let sc = HeadScope {
        state: &ST,
        ident: &ID,
        rec: &RC,
        cells: &CL,
        ring: &RG,
        stats: &SS,
    };
    const CAR: u32 = 0x54AB_DF8C;
    let (veh, tid) = (0x0300_0000u32, 7u32);
    ID.bind(CAR);
    // Not armed: nothing.
    assert!(!sc.begin(veh, tid, false, || panic!("not read")));
    sc.arm(HeadMode::Count);
    assert_eq!(ST.mode(), HeadMode::Count);
    sc.observe(veh, CAR, tid);
    // Another object or thread: no frame, no geometry read.
    assert!(!sc.begin(veh + 4, tid, false, || panic!("not read")));
    assert!(!sc.begin(veh, tid + 1, false, || panic!("not read")));
    // A stale record and ring entry from before the frame are dropped.
    RC.set(A, 0);
    assert!(RG.push(A));
    assert!(sc.begin(veh, tid, false, || 0x0777_0000));
    assert_eq!(ST.active.load(Ordering::Relaxed), 1);
    assert_eq!(ST.geom.load(Ordering::Relaxed), 0x0777_0000);
    assert_eq!(RC.agent.load(Ordering::Relaxed), 0);
    assert!(RG.is_empty());
    // A piece: record dropped at its start; ring checked at its end.
    RC.set(A, 0);
    sc.piece_begin();
    assert_eq!(RC.agent.load(Ordering::Relaxed), 0);
    assert!(RG.push(A));
    CL.bump(C::Queries);
    RC.set(B, 0);
    sc.piece_end(&|_| Some(v(2.0)));
    assert_eq!(RC.agent.load(Ordering::Relaxed), 0);
    assert_eq!(CL.get(C::Moved), 1);
    // Frame end: the rest of the ring at the frame end; cells folded.
    assert!(RG.push(B));
    RC.set(B, 0);
    sc.end(true, &|_| Some(ZERO));
    assert_eq!(ST.active.load(Ordering::Relaxed), 0);
    assert_eq!(RC.agent.load(Ordering::Relaxed), 0);
    let s = SS.snapshot();
    assert_eq!(s.frames, 1);
    assert_eq!(
        (
            s.n(C::Queries),
            s.n(C::Moved),
            s.n(C::NotMoved),
            s.n(C::AtFrameEnd)
        ),
        (1, 1, 1, 1)
    );
    assert_eq!(CL.take(), [0; CELLS]);
    // Kill switch tripped: a cartraffic frame, but never active.
    assert!(sc.begin(veh, tid, true, || 1));
    assert_eq!(ST.active.load(Ordering::Relaxed), 0);
    sc.end(true, &|_| None);
    // Disarm drops the record and the ring at once.
    RC.set(A, 0);
    assert!(RG.push(A));
    sc.disarm();
    assert!(!ST.armed());
    assert_eq!(RC.agent.load(Ordering::Relaxed), 0);
    assert!(RG.is_empty());
    let d = SS.snapshot().delta(&s);
    assert_eq!(d.frames, 1);
}

// ---------------------------------------------------------------------------
// The setting and the line.

#[test]
fn the_setting() {
    let env = |v: Option<&str>| {
        let v = v.map(str::to_string);
        HeadReleaseConfig::from_env(move |k| {
            assert_eq!(k, HEAD_RELEASE_ENV);
            v.clone()
        })
    };
    assert_eq!(env(None), Ok(HeadReleaseConfig::OFF));
    for (s, m) in [
        ("off", HeadMode::Off),
        ("0", HeadMode::Off),
        ("count", HeadMode::Count),
        (" signal ", HeadMode::Signal),
        ("merge", HeadMode::Merge),
        ("1", HeadMode::Both),
        ("on", HeadMode::Both),
    ] {
        let c = env(Some(s)).unwrap();
        assert_eq!(c.mode, m, "{s:?}");
        assert_eq!(c.requested(), m != HeadMode::Off);
        assert_eq!(
            c.changes_game(),
            matches!(m, HeadMode::Signal | HeadMode::Merge | HeadMode::Both)
        );
        assert_eq!(HeadMode::from_word(m as u32), m);
    }
    for bad in ["", "2", "ON", "Signal", "yes", "count,signal", "true"] {
        let e = env(Some(bad)).unwrap_err();
        assert_eq!(
            e.to_string(),
            format!("SC13_HEAD_RELEASE={bad:?}: expected off, count, signal, merge or 1")
        );
    }
    assert_eq!(
        HeadReleaseConfig {
            mode: HeadMode::Count
        }
        .to_string(),
        "count (evaluated and counted, no write: vanilla)"
    );
}

#[test]
fn the_line_fits() {
    let mut big = HeadSnapshot {
        counts: [u64::MAX; CELLS],
        frames: u64::MAX,
    };
    for mode in [
        HeadMode::Count,
        HeadMode::Signal,
        HeadMode::Merge,
        HeadMode::Both,
    ] {
        let line = HeadReport { s: &big, mode }.to_string();
        assert!(line.len() < 1200, "{} bytes", line.len());
        assert!(line.starts_with(&format!("mode {}; ", mode.name())));
        let rel = if mode.writes() {
            "released signal"
        } else {
            "would release signal"
        };
        assert!(line.contains(rel), "{line}");
    }
    big.counts = [0; CELLS];
    big.counts[HeadCell::SignalTurn as usize] = 5;
    let line = HeadReport {
        s: &big,
        mode: HeadMode::Both,
    }
    .to_string();
    assert!(
        line.contains("0x7301ae calls 0: candidates 0, released signal 5 merge 0"),
        "{line}"
    );
}

#[test]
fn facts_match_the_spec_table() {
    let f = FACTS;
    assert_eq!((f.flags, f.speed), (0x40, 0x15c));
    assert_eq!(
        (f.bit_signal, f.bit_merge, f.bit_released),
        (0x80, 0x100, 0x200)
    );
    assert_eq!((f.bit_allway, f.bit_yield), (0x20, 0x40));
    assert_eq!(
        (f.stop_leg_at, f.turn_agent_at, f.turn_leg_at),
        (0x28, 8, 0x14)
    );
    assert_eq!((f.stop_pop, f.ctype_pop, f.turn_pop), (8, 8, 0x14));
    assert_eq!(f.ctype_turn, [4, 5]);
    assert_eq!(f.veh_geom, 0xdc);
    // The caller's leg counter [esp+0x1c] seen from the stub after the
    // caller's two pushes and the call: 0x1c + 8 + 4.
    assert_eq!(f.stop_leg_at, 0x1c + 8 + 4);
}
