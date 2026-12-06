//! Host tests of the portable leader credit (§36.21).

use std::collections::HashMap;

use super::*;

const H: f32 = 0.05;

fn settings(c: f32) -> Settings {
    Settings {
        c,
        mode: CreditMode::Next,
        value: true,
        guard: GUARD_ALL,
    }
}

#[test]
fn credit_is_the_leaders_next_step_and_respects_its_bounds() {
    use CreditMode::{Current, Floor, Next};
    // A stopped leader that stays stopped: nothing, in every mode.
    for m in [Next, Current, Floor] {
        assert_eq!(credit(0.0, 0.0, 0.0, 2.0, 5.0, 0, H, 1.0, m), 0.0);
        assert_eq!(credit(0.0, 0.0, 0.0, 2.0, 5.0, 1, H, 1.0, m), 0.0);
    }
    // Cruising at its target: c·(h·v).
    for c in [1.0f32, 0.5, 0.25] {
        assert_eq!(
            credit(20.0, 20.0, 0.0, 2.0, 5.0, 0, H, c, Next),
            c * (H * 20.0)
        );
        assert_eq!(
            credit(20.0, 20.0, 0.0, 2.0, 5.0, 0, H, c, Current),
            c * (H * 20.0)
        );
    }
    // Braking: follows the brake (brake already × h, at most decel·h).
    let v1 = 20.0f32 - 0.2;
    assert_eq!(credit(20.0, 0.0, 0.2, 2.0, 5.0, 0, H, 1.0, Next), H * v1);
    // ... but not below its target.
    assert_eq!(credit(20.0, 19.9, 0.2, 2.0, 5.0, 0, H, 1.0, Next), H * 19.9);
    // Accelerating, capped at the target.
    assert_eq!(
        credit(10.0, 20.0, 0.0, 2.0, 5.0, 0, H, 1.0, Next),
        H * (10.0 + 2.0 * H)
    );
    assert_eq!(
        credit(19.95, 20.0, 0.0, 2.0, 5.0, 0, H, 1.0, Next),
        H * 20.0
    );
    // The integrator's stop-mode snap: v' <= 0.5 with bit 0 → 0.
    assert_eq!(credit(0.6, 0.0, 0.2, 2.0, 5.0, 1, H, 1.0, Next), 0.0);
    assert_eq!(credit(0.6, 0.0, 0.2, 2.0, 5.0, 0, H, 1.0, Next), H * 0.4);
    // Floor: max(0, v − decel·h), 0 at or below 0.5.
    assert_eq!(
        credit(20.0, 20.0, 0.0, 2.0, 5.0, 0, H, 1.0, Floor),
        H * (20.0 - 5.0 * H)
    );
    assert_eq!(credit(0.7, 20.0, 0.0, 2.0, 5.0, 0, H, 1.0, Floor), 0.0);
    // Probe (c = 0) and invalid strengths give nothing.
    for c in [0.0f32, -1.0, 1.5, f32::NAN] {
        assert_eq!(credit(20.0, 20.0, 0.0, 2.0, 5.0, 0, H, c, Next), 0.0);
    }
    // Rejected inputs: non-finite, negative, too fast, bad h, brake above
    // decel·h.
    let bad: [(f32, f32, f32, f32, f32, f32); 10] = [
        (f32::NAN, 20.0, 0.0, 2.0, 5.0, H),
        (20.0, f32::INFINITY, 0.0, 2.0, 5.0, H),
        (-1.0, 20.0, 0.0, 2.0, 5.0, H),
        (20.0, -1.0, 0.0, 2.0, 5.0, H),
        (20.0, 0.0, -0.1, 2.0, 5.0, H),
        (2500.0, 2500.0, 0.0, 2.0, 5.0, H),
        (20.0, 20.0, 0.0, 2.0, 5.0, 0.0),
        (20.0, 20.0, 0.0, 2.0, 5.0, 0.2),
        (20.0, 0.0, 0.3, 2.0, 5.0, H),
        (20.0, 20.0, 0.0, -2.0, 5.0, H),
    ];
    for (v, t, b, a, d, h) in bad {
        for m in [Next, Current, Floor] {
            assert_eq!(
                credit(v, t, b, a, d, 0, h, 1.0, m),
                0.0,
                "{v} {t} {b} {a} {d} {h}"
            );
        }
    }
}

#[test]
fn credit_properties_hold_on_a_grid() {
    let speeds = [0.0f32, 0.3, 0.5, 0.51, 1.0, 7.5, 13.9, 20.0, 33.3, 1999.0];
    let hs = [1.0e-4f32, 0.01, 0.0166, 0.0333, 0.05, 0.1];
    let mut n = 0u32;
    for &v in &speeds {
        for &t in &speeds {
            for &h in &hs {
                for decel in [0.5f32, 5.0, 12.0] {
                    for frac in [0.0f32, 0.3, 1.0] {
                        let brake = frac * (decel * h);
                        for flags in [0u32, 1, 5] {
                            for c in [0.0f32, 0.3, 1.0] {
                                let nx =
                                    credit(v, t, brake, 2.0, decel, flags, h, c, CreditMode::Next);
                                let cu = credit(
                                    v,
                                    t,
                                    brake,
                                    2.0,
                                    decel,
                                    flags,
                                    h,
                                    c,
                                    CreditMode::Current,
                                );
                                let fl =
                                    credit(v, t, brake, 2.0, decel, flags, h, c, CreditMode::Floor);
                                let bound = c * (h * v.max(t));
                                for x in [nx, cu, fl] {
                                    assert!(x >= 0.0 && x.is_finite());
                                    assert!(x <= bound, "{x} > {bound}: {v} {t} {h} {brake}");
                                }
                                assert!(fl <= nx, "floor {fl} > next {nx}: {v} {t} {h} {brake}");
                                if c == 0.0 {
                                    assert_eq!(nx + cu + fl, 0.0);
                                }
                                if c == 1.0 {
                                    // The credit equals the leader's own ds = h·v'.
                                    let vn = leader_next_speed(v, t, brake, 2.0, h, flags);
                                    assert_eq!(nx.to_bits(), (h * vn).to_bits());
                                }
                                n += 1;
                            }
                        }
                    }
                }
            }
        }
    }
    assert!(n > 10_000);
}

fn view(gap: f32) -> CallView {
    CallView {
        gap,
        h: H,
        g_const: 3.0,
        follower: FollowerView {
            // H = 0.5·v²/decel + h·min(v + a·h, vmax) + G + L with v = 20:
            // 40 + 1.005 + 3 + 4.5.
            horizon: 48.505,
            length: 4.5,
            prev_gap: 10.0,
            flags: 0,
        },
        leader: LeaderView {
            v: 20.0,
            target: 20.0,
            brake: 0.0,
            accel: 2.0,
            decel: 5.0,
            flags: 0,
            stop_line_bits: FACTS.flt_max_bits,
            at_lane_end: Some(false),
        },
    }
}

#[test]
fn decide_adds_converts_and_respects_every_guard() {
    let s = settings(1.0);
    let c = H * 20.0; // 1.0 m
    let thr = 48.505f32 - 3.0 - 4.5;
    // Keeps its leader: g + C.
    let d = decide(&view(20.0), &s);
    assert_eq!(d.eval, Eval::Evaluated);
    assert_eq!((d.action, d.value), (Action::Add, c));
    assert_eq!(d.encode(), (1u64 << 32) | u64::from(c.to_bits()));
    assert!(!d.flip && !d.flip_full);
    // Value credit off: g unchanged.
    let d = decide(&view(20.0), &Settings { value: false, ..s });
    assert_eq!((d.action, d.encode()), (Action::Keep, 0));
    assert_eq!(d.credit, c);
    // Within C of the threshold: "not following".
    let g = thr - 0.5;
    let d = decide(&view(g), &s);
    assert_eq!(d.action, Action::Drop);
    assert!(d.flip && d.flip_full);
    assert_eq!(d.encode(), 2u64 << 32);
    // Not within C at half strength: value only.
    let d = decide(&view(g), &settings(0.4));
    assert_eq!(d.action, Action::Add);
    assert!(!d.flip && d.flip_full);
    // Probe: nothing changes, the c = 1 estimate is still counted.
    let d = decide(&view(g), &settings(0.0));
    assert_eq!((d.action, d.credit), (Action::Keep, 0.0));
    assert!(d.flip_full && !d.flip);
    assert_eq!(d.credit_full, c);
    // Hysteresis: binding last step with a large previous gap keeps it.
    let mut v = view(g);
    v.follower.flags = FACTS.flag_binding;
    v.follower.prev_gap = 60.0;
    let d = decide(&v, &s);
    assert_eq!(d.action, Action::Add);
    assert!(d.hyst_kept && !d.flip);
    // ... and does not when the previous gap is small.
    v.follower.prev_gap = 10.0;
    assert_eq!(decide(&v, &s).action, Action::Drop);
    // Follower at a link end: no conversion, the value credit applies.
    let mut v = view(g);
    v.follower.flags = 0x40;
    let d = decide(&v, &s);
    assert_eq!(d.action, Action::Add);
    assert!(d.follower_held && !d.flip && !d.flip_full);
    let d = decide(
        &v,
        &Settings {
            guard: GUARD_LEADER,
            ..s
        },
    );
    assert_eq!(d.action, Action::Drop, "follower guard off");
    // Each leader guard refuses on its own bit, and only with its bit on.
    type Poke = fn(&mut LeaderView);
    let cases: [(u32, Poke); 18] = [
        (GUARD_WAIT, |l| l.flags = 0x20),
        (GUARD_WAIT, |l| l.flags = 0x100),
        (GUARD_LANE_CHANGE, |l| l.flags = 0x1000),
        (GUARD_LANE_CHANGE, |l| l.flags = 0x2000),
        (GUARD_STOP_LINE_BINDING, |l| l.flags = 0x10),
        (GUARD_RELEASED, |l| l.flags = 0x200),
        (GUARD_ARRIVAL, |l| l.flags = 0x0008_0000),
        (GUARD_ARRIVAL, |l| l.flags = 0x0010_0000),
        (GUARD_LOT_DRIVE, |l| l.flags = 0x0040_0000),
        (GUARD_LANE_END, |l| l.at_lane_end = Some(true)),
        (GUARD_LANE_END, |l| l.at_lane_end = None),
        (GUARD_STOP_POINT, |l| l.stop_line_bits = 25.0f32.to_bits()),
        (GUARD_STOP_POINT, |l| {
            l.stop_line_bits = f32::INFINITY.to_bits()
        }),
        (GUARD_STOP_MODE, |l| l.flags = 1),
        (GUARD_OTHER, |l| l.flags = 0x0002_0000),
        (GUARD_OTHER, |l| l.flags = 0x0004_0000),
        (GUARD_OTHER, |l| l.flags = 0x0100_0000),
        (GUARD_IN_BOX, |l| l.flags = 0x400),
    ];
    for (bit, poke) in cases {
        let mut v = view(20.0);
        poke(&mut v.leader);
        let d = decide(&v, &s);
        assert_eq!((d.seen, d.refused), (bit, bit), "{bit:#x}");
        assert_eq!(
            (d.action, d.credit, d.credit_full),
            (Action::Keep, 0.0, 0.0)
        );
        let d = decide(
            &v,
            &Settings {
                guard: !bit & GUARD_ALL,
                ..s
            },
        );
        assert_eq!((d.seen, d.refused), (bit, 0), "seen whatever the mask");
        assert_eq!(d.action, Action::Add, "{bit:#x} off");
        // The default mask: the minimal set refuses, the rest only counts.
        let d = decide(
            &v,
            &Settings {
                guard: GUARD_DEFAULT,
                ..s
            },
        );
        assert_eq!(d.refused != 0, bit & 0x7F != 0, "{bit:#x} default");
    }
    // Stop mode WITH its own leader binding (bit 2) is not refused, nor
    // are bit 3 (a stop line in reach, way open) and bit 11.
    for flags in [5u32, 4, 8, 0x800] {
        let mut v = view(20.0);
        v.leader.flags = flags;
        assert_eq!(decide(&v, &s).refused, 0, "{flags:#x}");
    }
    // Several reasons at once: every bit counted.
    let mut v = view(20.0);
    v.leader.flags = 0x1000 | 0x10 | 1;
    assert_eq!(
        decide(&v, &s).refused,
        GUARD_LANE_CHANGE | GUARD_STOP_LINE_BINDING | GUARD_STOP_MODE
    );
    assert_eq!(GUARD_EXACT, 0x3);
    assert_eq!(GUARD_ALL, 0xFFF);
    assert_eq!(GUARD_DEFAULT, 0x87F);
    assert_eq!(GUARD_DEFAULT & GUARD_EXACT, GUARD_EXACT);
    // Standstill and overlap: vanilla.
    for g in [0.0f32, -0.5, -3.5] {
        let d = decide(&view(g), &s);
        assert_eq!((d.eval, d.action), (Eval::Standstill, Action::Keep));
        assert_eq!(d.below_g, g < -3.0);
    }
    // Refused inputs.
    let mut v = view(20.0);
    v.h = 0.2;
    assert_eq!(decide(&v, &s).eval, Eval::BadH);
    let mut v = view(20.0);
    v.follower.horizon = f32::NAN;
    assert_eq!(decide(&v, &s).eval, Eval::BadField);
    let mut v = view(20.0);
    v.leader.target = 0.0;
    v.leader.brake = 0.3;
    assert_eq!(decide(&v, &s).eval, Eval::BrakeAboveCap);
    for g in [f32::NAN, f32::INFINITY, f32::from_bits(FACTS.flt_max_bits)] {
        assert_eq!(decide(&view(g), &s).eval, Eval::NonFinite);
    }
    // Caps: never above the horizon.
    let mut v = view(0.5);
    v.follower.horizon = 0.6;
    let d = decide(&v, &s);
    assert!(d.clamped && d.credit == 0.6);
}

#[test]
fn lane_end_lookup_is_bounded_and_fails_closed() {
    let mem: HashMap<u32, u32> = [
        // link 2, dir 0 → (dir ^ 1)·4 + lane 1 = 5 → +0x14.
        (0x0050_0000 + 2 * 0x4c + 0x14, 77.0f32.to_bits()),
        // link 2, dir 1, lane 0 → +0.
        (0x0050_0000 + 2 * 0x4c, 12.0f32.to_bits()),
    ]
    .into_iter()
    .collect();
    let read = |a: u32| mem.get(&a).copied();
    let t = 0x0050_0000;
    let end = t + 3 * 0x4c;
    let p = |x: f32| x.to_bits();
    assert_eq!(at_lane_end(&read, t, end, 2, 0, 1, p(77.0)), Some(true));
    assert_eq!(at_lane_end(&read, t, end, 2, 0, 1, p(76.9)), Some(false));
    assert_eq!(at_lane_end(&read, t, end, 2, 1, 0, p(12.0)), Some(true));
    assert_eq!(
        at_lane_end(&read, t, end, 3, 0, 1, p(77.0)),
        None,
        "link past the end"
    );
    assert_eq!(at_lane_end(&read, t, end, 2, 2, 1, p(77.0)), None, "dir");
    assert_eq!(at_lane_end(&read, t, end, 2, 0, 4, p(77.0)), None, "lane 4");
    assert_eq!(
        at_lane_end(&read, t, end, 2, 0, 0xFF, p(77.0)),
        None,
        "lane -1"
    );
    assert_eq!(
        at_lane_end(&read, 0x100, end, 2, 0, 1, p(77.0)),
        None,
        "table"
    );
    assert_eq!(
        at_lane_end(&read, t, t - 4, 0, 0, 1, p(77.0)),
        None,
        "end < begin"
    );
    assert_eq!(at_lane_end(&read, t, end, u32::MAX, 0, 1, p(77.0)), None);
    // An unreadable word: doubt, refused.
    assert_eq!(at_lane_end(&read, t, end, 1, 0, 1, p(77.0)), None);
}

/// A fake game: the vehicle, both agents and the entry in a map.
struct Fake {
    mem: HashMap<u32, u32>,
}

const VEH: u32 = 0x0100_0000;
const FOL: u32 = 0x0200_0000;
const LEAD: u32 = 0x0300_0000;
const ENTRY: u32 = 0x0400_0000;
const TABLE: u32 = 0x0500_0000;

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
        put(FOL + f.horizon, fl(48.505));
        put(FOL + f.length, fl(4.5));
        put(FOL + f.prev_gap, fl(10.0));
        put(FOL + f.flags, 0);
        put(FOL + f.leader_slot, 321);
        put(FOL + 0x1d0, 1 << 16); // lane 1 in the byte at +0x1d2
        put(LEAD + f.speed, fl(20.0));
        put(LEAD + f.target, fl(20.0));
        put(LEAD + f.brake, 0);
        put(LEAD + f.accel, fl(2.0));
        put(LEAD + f.decel, fl(5.0));
        put(LEAD + f.flags, 0);
        put(LEAD + f.stop_line, f.flt_max_bits);
        put(ENTRY + f.entry_idx, 77);
        // Link 4, dir 0, lane 1: lane end 90.0.
        put(TABLE + 4 * f.lane_end_stride + 0x14, fl(90.0));
        Self { mem: m }
    }

    fn read(&self) -> impl Fn(u32) -> u32 + '_ {
        |a| self.mem.get(&a).copied().unwrap_or(0)
    }

    fn table(&self) -> impl Fn(u32) -> Option<u32> + '_ {
        |a| self.mem.get(&a).copied()
    }
}

fn args(pos: f32) -> [u32; ARGS] {
    [
        ENTRY,
        FOL,
        LEAD,
        321,
        pos.to_bits(),
        4,
        0,
        FOL + FACTS.leader_slot,
    ]
}

#[test]
fn evaluate_reads_the_listed_fields_and_checks_the_abi() {
    let fake = Fake::new();
    let s = settings(1.0);
    let d = evaluate(
        &fake.read(),
        &fake.table(),
        VEH,
        &args(50.0),
        20.0f32.to_bits(),
        &s,
    );
    assert_eq!(d.eval, Eval::Evaluated);
    assert_eq!((d.action, d.value), (Action::Add, H * 20.0));
    assert_eq!(d.idx, Some(77));
    // Leader at the lane end: refused.
    let d = evaluate(
        &fake.read(),
        &fake.table(),
        VEH,
        &args(90.0),
        20.0f32.to_bits(),
        &s,
    );
    assert_eq!(d.refused, GUARD_LANE_END);
    assert_eq!(d.action, Action::Keep);
    // pOut not &A + 0x1c0, [pOut] not the leader's transIdx, the leader
    // missing, the same agent twice, a null pointer: abi mismatch, vanilla.
    let bad = [
        {
            let mut a = args(50.0);
            a[7] = FOL + 0x1c4;
            a
        },
        {
            let mut a = args(50.0);
            a[3] = 322;
            a
        },
        {
            let mut a = args(50.0);
            a[2] = FOL;
            a
        },
        {
            let mut a = args(50.0);
            a[1] = 0;
            a
        },
        {
            let mut a = args(50.0);
            a[2] = 0x10;
            a
        },
    ];
    for a in bad {
        let d = evaluate(&fake.read(), &fake.table(), VEH, &a, 20.0f32.to_bits(), &s);
        assert_eq!((d.eval, d.action), (Eval::Abi, Action::Keep), "{a:x?}");
    }
    let mut f2 = Fake::new();
    f2.mem.insert(FOL + FACTS.leader_slot, FACTS.not_found);
    let d = evaluate(
        &f2.read(),
        &f2.table(),
        VEH,
        &args(50.0),
        20.0f32.to_bits(),
        &s,
    );
    assert_eq!(d.eval, Eval::Abi, "*pOut == -1 with a finite gap");
    // A FLT_MAX reaching Rust is never touched.
    let d = evaluate(
        &fake.read(),
        &fake.table(),
        VEH,
        &args(50.0),
        FACTS.flt_max_bits,
        &s,
    );
    assert_eq!((d.eval, d.action), (Eval::NonFinite, Action::Keep));
    // Lane-end guard off: the table is not even consulted.
    let d = evaluate(
        &fake.read(),
        &|_| -> Option<u32> { panic!("table read with the guard off") },
        VEH,
        &args(90.0),
        20.0f32.to_bits(),
        &Settings {
            guard: GUARD_ALL & !GUARD_LANE_END,
            ..s
        },
    );
    assert_eq!(d.action, Action::Add);
    // Out-of-range entry index: no after-credit bookkeeping.
    let mut f3 = Fake::new();
    f3.mem.insert(ENTRY + FACTS.entry_idx, AFTER_KEYS);
    let d = evaluate(
        &f3.read(),
        &f3.table(),
        VEH,
        &args(50.0),
        20.0f32.to_bits(),
        &s,
    );
    assert_eq!(d.idx, None);
}

#[test]
fn record_fold_and_report() {
    let cells = LeaderCells::new();
    let after = AfterTable::new();
    let stats = LeaderStats::new();
    let s = settings(1.0);
    let fake = Fake::new();
    let ev = |gap: f32| {
        evaluate(
            &fake.read(),
            &fake.table(),
            VEH,
            &args(50.0),
            gap.to_bits(),
            &s,
        )
    };
    // Credited, then the same follower again (after-credit), then overlap.
    let d1 = ev(20.0);
    record(&cells, &after, &d1);
    let d2 = ev(5.0);
    record(&cells, &after, &d2);
    let d3 = ev(-4.0);
    record(&cells, &after, &d3);
    record(&cells, &after, &Decision::keep(f32::NAN, Eval::NonFinite));
    use LeaderCell as C;
    assert_eq!(cells.get(C::Finite), 3);
    assert_eq!(cells.get(C::NonFinite), 1);
    assert_eq!(cells.get(C::Negative), 1);
    assert_eq!(cells.get(C::BelowMinusG), 1);
    assert_eq!(cells.get(C::Standstill), 1);
    assert_eq!(cells.get(C::Evaluated), 2);
    assert_eq!(cells.get(C::Credited), 2);
    assert_eq!(cells.get(C::ValueAdds), 2);
    assert_eq!(
        cells.get(C::AfterCredit),
        2,
        "calls 2 and 3 follow a credit"
    );
    assert_eq!(cells.get(C::CreditMmLo), 2000);
    assert_eq!(cells.get(C::LeaderMmLo), 2000);
    assert_eq!(f32::from_bits(cells.get(C::MinGap)), -4.0);
    assert_eq!(f32::from_bits(cells.get(C::MinGapCredited)), 5.0);
    assert_eq!(f32::from_bits(cells.get(C::MinGapAfter)), -4.0);
    assert!(!after.swap(77, false), "the overlap call was not credited");
    // The wide sums carry into the high word.
    let c2 = LeaderCells::new();
    c2.cells[C::CreditMmLo as usize].store(u32::MAX - 10, Ordering::Relaxed);
    c2.add_wide(C::CreditMmLo, C::CreditMmHi, 20);
    assert_eq!((c2.get(C::CreditMmLo), c2.get(C::CreditMmHi)), (9, 1));
    let taken = c2.take();
    stats.fold(&taken);
    assert_eq!(stats.snapshot().credit_mm, (1u64 << 32) + 9);
    // Fold, snapshot, hour minimums, take resets.
    stats.reset();
    let t = cells.take();
    assert_eq!(cells.get(C::Finite), 0);
    assert_eq!(cells.get(C::MinGap), MIN_NONE);
    stats.fold(&t);
    let snap = stats.snapshot();
    assert_eq!(snap.frames, 1);
    assert_eq!(snap.n(C::Finite), 3);
    assert_eq!(snap.credit_mm, 2000);
    assert_eq!(f32::from_bits(snap.mins[0]), -4.0);
    let hour = stats.take_hour_mins();
    assert_eq!(hour, snap.mins);
    assert_eq!(stats.take_hour_mins(), [MIN_NONE; MINS]);
    assert_eq!(stats.snapshot().mins, snap.mins, "run minimums kept");
    let d = snap.delta(&LeaderSnapshot::default());
    assert_eq!(d.n(C::Finite), 3);
    // The line stays under 1,200 bytes with every counter at its maximum.
    let big = LeaderSnapshot {
        counts: [u64::MAX; COUNTS],
        credit_mm: u64::MAX,
        leader_mm: u64::MAX,
        mins: [(-123_456.79f32).to_bits(); MINS],
        frames: u64::MAX,
        phase: [[u64::MAX; PHASE_N]; 2],
        phase_min: [(-123_456.79f32).to_bits(); 2],
    };
    let line = LeaderReport {
        s: &big,
        cfg: Settings {
            c: 0.123_456_7,
            ..s
        },
    }
    .to_string();
    assert!(line.len() < 1200, "{} bytes: {line}", line.len());
    let empty = LeaderReport {
        s: &LeaderSnapshot::default(),
        cfg: settings(0.0),
    }
    .to_string();
    assert!(empty.starts_with("probe (c 0), mode next, value 1, guard 0xfff;"));
    let g = GuardReport {
        s: &big,
        cfg: Settings {
            guard: GUARD_DEFAULT,
            ..s
        },
    }
    .to_string();
    assert!(g.len() < 1200, "{} bytes: {g}", g.len());
    assert!(g.starts_with("mask 0x87f; leader tests seen on"), "{g}");
    assert!(
        g.contains(": wait* 18446744073709551615, lane change* "),
        "{g}"
    );
    assert!(
        g.contains(", stop point in reach 18446744073709551615,"),
        "{g}"
    );
    assert!(g.contains(", in box 18446744073709551615; refused "), "{g}");
    assert!(g.ends_with("follower at link end* 18446744073709551615 (conversion withheld)"));
    assert!(empty.contains("min gap none m"));
}

#[test]
fn min_bits_orders_finite_values_and_ignores_nan() {
    let b = |x: f32| x.to_bits();
    assert_eq!(min_bits(MIN_NONE, b(5.0)), b(5.0));
    assert_eq!(min_bits(b(5.0), MIN_NONE), b(5.0));
    assert_eq!(min_bits(b(5.0), b(-1.0)), b(-1.0));
    assert_eq!(min_bits(b(-1.0), b(5.0)), b(-1.0));
    assert_eq!(min_bits(b(5.0), b(f32::NAN)), b(5.0));
    assert_eq!(to_mm(1.0), 1000);
    assert_eq!(to_mm(-1.0), 0);
    assert_eq!(to_mm(f32::NAN), 0);
    assert_eq!(to_mm(1.0e30), u32::MAX);
}

#[test]
fn env_parsing_and_validation() {
    let env = |pairs: &[(&str, &str)]| {
        let pairs: Vec<(String, String)> = pairs
            .iter()
            .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
            .collect();
        LeaderCreditConfig::from_env(move |k| {
            pairs.iter().find(|(n, _)| n == k).map(|(_, v)| v.clone())
        })
    };
    let c = env(&[]).unwrap();
    assert!(!c.requested && !c.changes_game());
    assert_eq!(c.to_string(), "off");
    let c = env(&[(LEADER_CREDIT_ENV, "probe")]).unwrap();
    assert!(c.requested && !c.changes_game(), "probe only counts");
    assert_eq!(
        (c.c, c.mode, c.value, c.guard),
        (0.0, CreditMode::Next, true, GUARD_DEFAULT)
    );
    let c = env(&[
        (LEADER_CREDIT_ENV, " 0.5 "),
        (LEADER_CREDIT_MODE_ENV, "Floor"),
        (LEADER_CREDIT_VALUE_ENV, "0"),
        (LEADER_CREDIT_GUARD_ENV, "0x1f"),
    ])
    .unwrap();
    assert!(c.changes_game());
    assert_eq!(
        (c.c, c.mode, c.value, c.guard),
        (0.5, CreditMode::Floor, false, 0x1F)
    );
    assert_eq!(c.to_string(), "c 0.5, mode floor, value 0, guard 0x01f");
    let c = env(&[(LEADER_CREDIT_ENV, "1"), (LEADER_CREDIT_GUARD_ENV, "0x3fc")]).unwrap();
    assert!(
        c.to_string()
            .ends_with("guard 0x3fc (EXACT SET OFF: comparison run only)")
    );
    let c = env(&[(LEADER_CREDIT_ENV, "probe"), (LEADER_CREDIT_GUARD_ENV, "0")]).unwrap();
    assert_eq!(
        c.to_string(),
        "probe (c 0), mode next, value 1, guard 0x000"
    );
    let c = env(&[(LEADER_CREDIT_ENV, "1"), (LEADER_CREDIT_GUARD_ENV, "0")]).unwrap();
    assert_eq!((c.c, c.guard), (1.0, 0));
    assert_eq!(
        env(&[(LEADER_CREDIT_ENV, "1"), (LEADER_CREDIT_GUARD_ENV, "48")])
            .unwrap()
            .guard,
        48
    );
    let bad: [&[(&str, &str)]; 12] = [
        &[(LEADER_CREDIT_ENV, "0")],
        &[(LEADER_CREDIT_ENV, "1.01")],
        &[(LEADER_CREDIT_ENV, "-0.5")],
        &[(LEADER_CREDIT_ENV, "NaN")],
        &[(LEADER_CREDIT_ENV, "")],
        &[(LEADER_CREDIT_ENV, "on")],
        &[(LEADER_CREDIT_ENV, "1"), (LEADER_CREDIT_MODE_ENV, "last")],
        &[(LEADER_CREDIT_ENV, "1"), (LEADER_CREDIT_VALUE_ENV, "2")],
        &[
            (LEADER_CREDIT_ENV, "1"),
            (LEADER_CREDIT_GUARD_ENV, "0x1000"),
        ],
        &[(LEADER_CREDIT_ENV, "1"), (LEADER_CREDIT_GUARD_ENV, "x")],
        &[(LEADER_CREDIT_MODE_ENV, "next")],
        &[(LEADER_CREDIT_GUARD_ENV, "0")],
    ];
    for b in bad {
        assert!(env(b).is_err(), "{b:?}");
    }
    let e = env(&[(LEADER_CREDIT_VALUE_ENV, "1")]).unwrap_err();
    assert_eq!(e.var, LEADER_CREDIT_VALUE_ENV);
    assert!(e.to_string().contains("valid only with SC13_LEADER_CREDIT"));
}

#[test]
fn scope_activates_only_in_the_cartraffic_frame_and_folds_once() {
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
    // Not armed: nothing recorded, never active.
    sc.observe(0x0300_0000, CAR, 7);
    assert!(!sc.begin(0x0300_0000, 7, false));
    sc.arm(&settings(0.5));
    assert_eq!(ST.settings(), settings(0.5));
    assert!(!sc.begin(0x0300_0000, 7, false), "identity not seen yet");
    sc.observe(0x0300_0000, CAR, 7);
    assert!(sc.begin(0x0300_0000, 7, false));
    assert_eq!(ST.active.load(Ordering::Acquire), 1);
    CE.bump(LeaderCell::Calls);
    sc.end(true);
    assert_eq!(ST.active.load(Ordering::Acquire), 0);
    assert_eq!(SS.snapshot().n(LeaderCell::Calls), 1);
    // Another thread, another object, the kill switch.
    assert!(!sc.begin(0x0300_0000, 8, false));
    assert!(!sc.begin(0x0300_4000, 7, false));
    assert!(sc.begin(0x0300_0000, 7, true));
    assert_eq!(ST.active.load(Ordering::Acquire), 0, "tripped: inactive");
    sc.end(true);
    assert_eq!(SS.snapshot().frames, 2);
    sc.disarm();
    assert!(!sc.begin(0x0300_0000, 7, false));
    ID.unbind();
}

/// §36.27: in an OFF block with a strength above 0 the result is untouched
/// and only `alt off` is counted, nothing of the leader is read; in an ON
/// block (and for `probe` in any block) exactly today's decision and
/// counts.
#[test]
fn alt_off_blocks_keep_the_result_and_on_blocks_are_today() {
    use core::cell::{Cell, RefCell};
    let fake = Fake::new();
    let reads = RefCell::new(Vec::new());
    let read = |a: u32| {
        reads.borrow_mut().push(a);
        fake.read()(a)
    };
    let tables = Cell::new(0u32);
    let table = |a: u32| {
        tables.set(tables.get() + 1);
        fake.table()(a)
    };
    let gap = 20.0f32.to_bits();
    // §36.29: the reads of the OFF path for a call with a leader and
    // g > 0, in order: the entry's idx (the after byte), G, *pOut, h.
    // Nothing of either agent, no lane-end table.
    let f = FACTS;
    let off_reads = [
        ENTRY + f.entry_idx,
        VEH + f.veh_g,
        FOL + f.leader_slot,
        VEH + f.veh_h,
    ];
    for c in [1.0f32, 0.5] {
        let s = settings(c);
        // OFF: untouched (Keep, encode 0), alt off 1, the after byte of
        // the follower (transIdx 77) cleared; §36.29: the gap classified
        // as `evaluate` classifies it (leader, evaluated, min gap 20).
        let cells = LeaderCells::new();
        let after = AfterTable::new();
        let _ = after.swap(77, true);
        reads.borrow_mut().clear();
        let d = evaluate_block(
            true,
            &cells,
            &after,
            &read,
            &table,
            VEH,
            &args(50.0),
            gap,
            &s,
        );
        assert_eq!(d, Decision::default());
        assert_eq!((d.action, d.encode()), (Action::Keep, 0));
        assert!(!d.applied());
        assert_eq!(*reads.borrow(), off_reads.to_vec());
        assert_eq!(tables.get(), 0);
        assert!(!after.swap(77, false), "cleared");
        let got = cells.take();
        let mut want = LeaderCells::new().take();
        want[LeaderCell::AltOff as usize] = 1;
        want[LeaderCell::Finite as usize] = 1;
        want[LeaderCell::Evaluated as usize] = 1;
        want[LeaderCell::MinGap as usize] = 20.0f32.to_bits();
        assert_eq!(got, want, "c {c}: alt off and the gap classes");
        // ON: today's decision and counts.
        let (c1, a1) = (LeaderCells::new(), AfterTable::new());
        let on = evaluate_block(
            false,
            &c1,
            &a1,
            &fake.read(),
            &fake.table(),
            VEH,
            &args(50.0),
            gap,
            &s,
        );
        let (c2, a2) = (LeaderCells::new(), AfterTable::new());
        let today = evaluate(&fake.read(), &fake.table(), VEH, &args(50.0), gap, &s);
        record(&c2, &a2, &today);
        assert_eq!(on, today);
        assert_eq!(on.action, Action::Add);
        assert_eq!(c1.take(), c2.take());
        assert_eq!(c1.get(LeaderCell::AltOff), 0);
    }
    // Probe (c 0) is never alternated: OFF = today.
    let s = settings(0.0);
    for off in [false, true] {
        let (c1, a1) = (LeaderCells::new(), AfterTable::new());
        let d = evaluate_block(
            off,
            &c1,
            &a1,
            &fake.read(),
            &fake.table(),
            VEH,
            &args(50.0),
            gap,
            &s,
        );
        let (c2, a2) = (LeaderCells::new(), AfterTable::new());
        let today = evaluate(&fake.read(), &fake.table(), VEH, &args(50.0), gap, &s);
        record(&c2, &a2, &today);
        assert_eq!(d, today);
        assert_eq!(d.eval, Eval::Evaluated);
        assert_eq!(c1.take(), c2.take(), "probe off {off}");
    }
    // A bad entry pointer: the entry not read, the gap still classified.
    let cells = LeaderCells::new();
    let mut a = args(50.0);
    a[FACTS.arg_entry] = 3;
    reads.borrow_mut().clear();
    let d = evaluate_block(
        true,
        &cells,
        &AfterTable::new(),
        &read,
        &table,
        VEH,
        &a,
        gap,
        &settings(1.0),
    );
    assert_eq!(d.action, Action::Keep);
    assert_eq!(*reads.borrow(), off_reads[1..].to_vec());
    assert_eq!(cells.get(LeaderCell::AltOff), 1);
    assert_eq!(cells.get(LeaderCell::Evaluated), 1);
    // The stated difference: the leader's brake above decel·h (and any
    // other field check) is not run in OFF: probe counts brake>decel*h,
    // OFF counts evaluated.
    let mut fb = Fake::new();
    fb.mem.insert(LEAD + f.brake, 1.0f32.to_bits()); // > 5.0 · 0.05
    let (cp, ap) = (LeaderCells::new(), AfterTable::new());
    let pd = evaluate(
        &fb.read(),
        &fb.table(),
        VEH,
        &args(50.0),
        5.0f32.to_bits(),
        &settings(0.0),
    );
    record(&cp, &ap, &pd);
    assert_eq!(
        (
            cp.get(LeaderCell::BrakeAboveCap),
            cp.get(LeaderCell::Evaluated)
        ),
        (1, 0)
    );
    let co = LeaderCells::new();
    let _ = evaluate_block(
        true,
        &co,
        &AfterTable::new(),
        &fb.read(),
        &table,
        VEH,
        &args(50.0),
        5.0f32.to_bits(),
        &settings(1.0),
    );
    assert_eq!(
        (
            co.get(LeaderCell::BrakeAboveCap),
            co.get(LeaderCell::Evaluated)
        ),
        (0, 1)
    );
    assert_eq!(
        (co.get(LeaderCell::Finite), cp.get(LeaderCell::Finite)),
        (1, 1)
    );
    // A gap <= 0 (or an ABI doubt) stops before `h`.
    for (gap, abi, n) in [(-4.0f32, true, 3), (5.0, false, 3), (f32::NAN, true, 1)] {
        let mut a = args(50.0);
        if !abi {
            a[7] = FOL + 0x1c4;
        }
        reads.borrow_mut().clear();
        let _ = evaluate_block(
            true,
            &LeaderCells::new(),
            &AfterTable::new(),
            &read,
            &table,
            VEH,
            &a,
            gap.to_bits(),
            &settings(1.0),
        );
        let want: Vec<u32> = off_reads[..n]
            .iter()
            .copied()
            .filter(|x| abi || *x != FOL + f.leader_slot)
            .collect();
        assert_eq!(*reads.borrow(), want, "gap {gap} abi {abi}");
    }
    // The line suffix: nothing without alternation.
    let st = LeaderStats::new();
    let c = LeaderCells::new();
    c.bump(LeaderCell::AltOff);
    c.bump(LeaderCell::AltOff);
    st.fold(&c.take());
    let snap = st.snapshot();
    assert_eq!(snap.n(LeaderCell::AltOff), 2);
    assert_eq!(
        AltKept {
            on: false,
            s: &snap
        }
        .to_string(),
        ""
    );
    assert_eq!(AltKept { on: true, s: &snap }.to_string(), "; alt off 2");
}

#[test]
fn per_phase_totals_minimum_gap_and_the_alt_suffix() {
    use crate::alt_block::{OFF, ON};
    use LeaderCell as C;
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
    sc.arm(&settings(0.0));
    sc.observe(0x0300_0000, CAR, 7);
    let frame = |eval: u32, neg: u32, below: u32, min: Option<f32>, phase: Option<bool>| {
        assert!(sc.begin(0x0300_0000, 7, false));
        for (c, n) in [
            (C::Evaluated, eval),
            (C::Negative, neg),
            (C::BelowMinusG, below),
            (C::Finite, eval),
        ] {
            for _ in 0..n {
                CE.bump(c);
            }
        }
        if let Some(m) = min {
            CE.cells[C::MinGap as usize].store(m.to_bits(), core::sync::atomic::Ordering::Relaxed);
        }
        sc.end_phase(true, phase);
    };
    frame(10, 2, 1, Some(-1.5), None);
    let s = SS.snapshot();
    assert_eq!(s.n(C::Evaluated), 10);
    assert_eq!((s.phase, s.phase_min), ([[0; PHASE_N]; 2], [MIN_NONE; 2]));
    frame(6, 1, 0, Some(-0.25), Some(false));
    frame(4, 3, 2, Some(-4.0), Some(true));
    frame(5, 0, 0, Some(2.0), Some(false));
    frame(1, 0, 0, None, Some(true));
    let s = SS.snapshot();
    assert_eq!(s.n(C::Evaluated), 26);
    assert_eq!(s.phase[ON], [11, 1, 0, 11]);
    assert_eq!(s.phase[OFF], [5, 3, 2, 5]);
    assert_eq!(
        (
            f32::from_bits(s.phase_min[ON]),
            f32::from_bits(s.phase_min[OFF])
        ),
        (-0.25, -4.0)
    );
    assert_eq!(f32::from_bits(s.mins[0]), -4.0, "the run minimum");
    // The hour's per-phase minimums, then a new hour.
    let h = SS.take_hour_phase_mins();
    assert_eq!(h, s.phase_min);
    assert_eq!(SS.take_hour_phase_mins(), [MIN_NONE; 2]);
    assert_eq!(SS.snapshot().phase_min, s.phase_min, "run minimums kept");
    frame(2, 1, 1, Some(-3.0), Some(false));
    assert_eq!(
        SS.take_hour_phase_mins(),
        [MIN_NONE, (-3.0f32).to_bits()],
        "the hour: ON only"
    );
    let d = SS.snapshot().delta(&s);
    assert_eq!((d.phase[ON], d.phase[OFF]), ([2, 1, 1, 2], [0; PHASE_N]));
    // The suffix.
    assert_eq!(LeaderAlt { on: false, s: &s }.to_string(), "");
    assert_eq!(
        LeaderAlt { on: true, s: &s }.to_string(),
        "; on: evaluated 11, gaps <0 1, <-G 0, min gap -0.250 m, leader 11 ; off: evaluated 5, gaps <0 3, <-G 2, min gap -4.000 m, leader 5"
    );
    assert_eq!(
        LeaderAlt {
            on: true,
            s: &LeaderSnapshot::default()
        }
        .to_string(),
        "; on: evaluated 0, gaps <0 0, <-G 0, min gap none m, leader 0 ; off: evaluated 0, gaps <0 0, <-G 0, min gap none m, leader 0"
    );
    let big = LeaderSnapshot {
        counts: [u64::MAX; COUNTS],
        credit_mm: u64::MAX,
        leader_mm: u64::MAX,
        mins: [(-123_456.79f32).to_bits(); MINS],
        frames: u64::MAX,
        phase: [[u64::MAX; PHASE_N]; 2],
        phase_min: [(-123_456.79f32).to_bits(); 2],
    };
    let line = format!(
        "{}{}{}",
        LeaderReport {
            s: &big,
            cfg: settings(0.123_456_7)
        },
        AltKept { on: true, s: &big },
        LeaderAlt { on: true, s: &big }
    );
    assert!(line.len() < 2000, "{} bytes", line.len());
    SS.reset();
    assert_eq!(SS.snapshot(), LeaderSnapshot::default());
    assert_eq!(SS.take_hour_phase_mins(), [MIN_NONE; 2]);
    sc.disarm();
    ID.unbind();
}

/// The cells the §36.29 OFF path classifies.
const GAP_CELLS: [LeaderCell; 32] = [
    // §36.45: the depth and helped cells are gap classes too.
    LeaderCell::HelpedLeader,
    LeaderCell::HelpedNegative,
    LeaderCell::HelpedBelowMinusG,
    LeaderCell::InDepth0,
    LeaderCell::InDepth1,
    LeaderCell::InDepth2,
    LeaderCell::InDepth3,
    LeaderCell::OverDepth0,
    LeaderCell::OverDepth1,
    LeaderCell::OverDepth2,
    LeaderCell::OverDepth3,
    LeaderCell::OverDepth4,
    LeaderCell::HelpedInDepth0,
    LeaderCell::HelpedInDepth1,
    LeaderCell::HelpedInDepth2,
    LeaderCell::HelpedInDepth3,
    LeaderCell::HelpedOverDepth0,
    LeaderCell::HelpedOverDepth1,
    LeaderCell::HelpedOverDepth2,
    LeaderCell::HelpedOverDepth3,
    LeaderCell::HelpedOverDepth4,
    LeaderCell::NonFinite,
    LeaderCell::Finite,
    LeaderCell::Negative,
    LeaderCell::BelowMinusG,
    LeaderCell::Standstill,
    LeaderCell::AbiMismatch,
    LeaderCell::BadH,
    LeaderCell::BadField,
    LeaderCell::BrakeAboveCap,
    LeaderCell::Evaluated,
    LeaderCell::MinGap,
];

/// One input through both paths; returns the probe decision's class.
/// OFF = probe cell by cell for the gap cells and `leader`, except the
/// stated difference: a probe `BadField` or `BrakeAboveCap` (the field
/// checks, which OFF does not run) is an OFF `Evaluated`.
fn off_matches_probe(fake: &Fake, a: &[u32; ARGS], gap_bits: u32, what: &str) -> Eval {
    use LeaderCell as C;
    use core::cell::RefCell;
    let f = FACTS;
    // Probe: evaluate + record (a fresh after table: no after-credit).
    let (c1, a1) = (LeaderCells::new(), AfterTable::new());
    let d = evaluate(
        &fake.read(),
        &fake.table(),
        VEH,
        a,
        gap_bits,
        &settings(0.0),
    );
    record(&c1, &a1, &d);
    let probe = c1.take();
    let mut want = probe;
    let field = probe[C::BadField as usize] + probe[C::BrakeAboveCap as usize];
    want[C::BadField as usize] = 0;
    want[C::BrakeAboveCap as usize] = 0;
    want[C::Evaluated as usize] += field;
    // OFF reads only these: the entry's idx, G, *pOut, h.
    let allowed = [
        a[f.arg_entry].wrapping_add(f.entry_idx),
        VEH + f.veh_g,
        a[f.arg_out],
        VEH + f.veh_h,
    ];
    for c in [1.0f32, 0.5] {
        let reads = RefCell::new(Vec::new());
        let read = |x: u32| {
            reads.borrow_mut().push(x);
            fake.read()(x)
        };
        let (c2, a2) = (LeaderCells::new(), AfterTable::new());
        let o = evaluate_block(
            true,
            &c2,
            &a2,
            &read,
            &|_| -> Option<u32> { panic!("{what}: lane-end table read in OFF") },
            VEH,
            a,
            gap_bits,
            &settings(c),
        );
        assert_eq!(o, Decision::default(), "{what}: the result untouched");
        let got = c2.take();
        for cell in GAP_CELLS {
            assert_eq!(
                got[cell as usize], want[cell as usize],
                "{what} c {c}: {cell:?} (probe {})",
                probe[cell as usize]
            );
        }
        if field == 0 {
            assert_eq!(
                got[C::Evaluated as usize],
                probe[C::Evaluated as usize],
                "{what}: evaluated equal without bad field / brake cap"
            );
        }
        for (i, (g, w)) in got.iter().zip(&probe).enumerate() {
            if i == C::AltOff as usize {
                assert_eq!(*g, 1, "{what}: alt off");
            } else if !GAP_CELLS.iter().any(|x| *x as usize == i) {
                let empty = if i >= COUNTS + 4 { MIN_NONE } else { 0 };
                assert_eq!(*g, empty, "{what} c {c}: cell {i} (probe {w})");
            }
        }
        for x in reads.borrow().iter() {
            assert!(allowed.contains(x), "{what}: read {x:#x}");
        }
    }
    d.eval
}

/// A change of the call's arguments or memory.
type ArgsEdit = fn(&mut [u32; ARGS], &mut Fake);
/// A change of the fake game's memory.
type WorldEdit = fn(&mut Fake);

#[test]
fn alt_off_counts_the_gap_classes_as_probe_does() {
    let f = FACTS;
    let fl = |x: f32| x.to_bits();
    let mut seen: HashMap<String, u32> = HashMap::new();
    let mut n = 0u32;
    let mut note = |e: Eval| {
        *seen.entry(format!("{e:?}")).or_default() += 1;
        n += 1;
    };
    let gaps: [u32; 18] = [
        fl(f32::NAN),
        fl(f32::INFINITY),
        fl(f32::NEG_INFINITY),
        f.flt_max_bits,
        fl(-1.0e7),
        fl(-5.0),
        fl(-3.0),
        fl(-2.999),
        fl(-0.5),
        fl(-0.0),
        0,
        fl(1.0e-3),
        fl(5.0),
        fl(20.0),
        fl(40.505),
        fl(1.0e7),
        fl(-f32::MAX),
        fl(f32::MIN_POSITIVE),
    ];
    // The ABI variants of `evaluate_reads_the_listed_fields_and_checks_the_abi`.
    let abis: [(&str, ArgsEdit); 9] = [
        ("ok", |_, _| {}),
        ("lane end", |a, _| a[4] = 90.0f32.to_bits()),
        ("pOut", |a, _| a[7] = FOL + 0x1c4),
        ("idx", |a, _| a[3] = 322),
        ("same agent", |a, _| a[2] = FOL),
        ("null follower", |a, _| a[1] = 0),
        ("low leader", |a, _| a[2] = 0x10),
        ("not found", |_, m| {
            m.mem.insert(FOL + FACTS.leader_slot, FACTS.not_found);
        }),
        ("bad entry", |a, _| a[0] = 3),
    ];
    // The vehicle and follower variants.
    let worlds: [(&str, WorldEdit); 10] = [
        ("plain", |_| {}),
        ("G NaN", |m| {
            m.mem.insert(VEH + FACTS.veh_g, f32::NAN.to_bits());
        }),
        ("G 0", |m| {
            m.mem.insert(VEH + FACTS.veh_g, 0);
        }),
        ("G 2e6", |m| {
            m.mem.insert(VEH + FACTS.veh_g, 2.0e6f32.to_bits());
        }),
        ("h 0", |m| {
            m.mem.insert(VEH + FACTS.veh_h, 0);
        }),
        ("h 0.2", |m| {
            m.mem.insert(VEH + FACTS.veh_h, 0.2f32.to_bits());
        }),
        ("h 0.1", |m| {
            m.mem.insert(VEH + FACTS.veh_h, 0.1f32.to_bits());
        }),
        ("horizon NaN", |m| {
            m.mem.insert(FOL + FACTS.horizon, f32::NAN.to_bits());
        }),
        ("length 2e6", |m| {
            m.mem.insert(FOL + FACTS.length, 2.0e6f32.to_bits());
        }),
        ("follower flags", |m| {
            m.mem.insert(FOL + FACTS.flags, 0x1E4);
        }),
    ];
    for (wn, w) in worlds {
        for (an, ab) in abis {
            for &g in &gaps {
                let mut fake = Fake::new();
                let mut a = args(50.0);
                w(&mut fake);
                ab(&mut a, &mut fake);
                note(off_matches_probe(
                    &fake,
                    &a,
                    g,
                    &format!("{wn} / {an} / gap {g:#x}"),
                ));
            }
        }
    }
    // The leader grid (the credit grid's kinds of values, the rejected
    // inputs of the first test, every leader flag the guards test).
    let speeds = [0.0f32, 0.5, 20.0, 1999.0, 2500.0, -1.0, f32::NAN];
    let targets = [0.0f32, 20.0, 2500.0, -1.0];
    for &v in &speeds {
        for &t in &targets {
            for frac in [0.0f32, 1.0, 1.5, -0.1] {
                for accel in [2.0f32, -2.0, 2.0e6] {
                    for decel in [5.0f32, f32::INFINITY] {
                        for flags in [0u32, 1, 0x1E0, 0x3000, 0x10, 0x0040_0400] {
                            for g in [fl(-4.0), 0, fl(5.0), fl(40.505), fl(f32::NAN)] {
                                let mut fake = Fake::new();
                                let mut put = |o: u32, x: u32| {
                                    fake.mem.insert(LEAD + o, x);
                                };
                                put(f.speed, fl(v));
                                put(f.target, fl(t));
                                put(f.brake, fl(frac * (decel * H)));
                                put(f.accel, fl(accel));
                                put(f.decel, fl(decel));
                                put(f.flags, flags);
                                put(f.stop_line, if flags == 1 { 0 } else { f.flt_max_bits });
                                note(off_matches_probe(
                                    &fake,
                                    &args(50.0),
                                    g,
                                    &format!(
                                        "leader {v} {t} {frac} {accel} {decel} {flags:#x} gap {g:#x}"
                                    ),
                                ));
                            }
                        }
                    }
                }
            }
        }
    }
    for e in [
        Eval::NonFinite,
        Eval::Abi,
        Eval::Standstill,
        Eval::BadH,
        Eval::BadField,
        Eval::BrakeAboveCap,
        Eval::Evaluated,
    ] {
        assert!(
            seen.get(&format!("{e:?}")).copied().unwrap_or(0) > 0,
            "{e:?} never hit: {seen:?}"
        );
    }
    assert!(n > 20_000, "{n} inputs");
}

#[test]
fn a_credit_run_counts_the_same_gap_classes_in_both_phases() {
    use crate::alt_block::{OFF, ON};
    use LeaderCell as C;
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
    sc.arm(&s);
    sc.observe(0x0300_0000, CAR, 7);
    let fake = Fake::new();
    let mut bad = args(50.0);
    bad[7] = FOL + 0x1c4;
    // Per frame: a value credit (20), a drop (40.505), a small gap, a gap
    // inside G, an overlap, a standstill, a NaN, an ABI doubt (overlap).
    let calls: [(f32, [u32; ARGS]); 8] = [
        (20.0, args(50.0)),
        (40.505, args(50.0)),
        (5.0, args(50.0)),
        (-1.0, args(50.0)),
        (-4.0, args(50.0)),
        (0.0, args(50.0)),
        (f32::NAN, args(50.0)),
        (-7.5, bad),
    ];
    let mut applied = 0u32;
    for frame in 0..12u32 {
        let off = frame % 3 == 1 || frame % 4 == 3;
        assert!(sc.begin(0x0300_0000, 7, false));
        for (g, a) in &calls {
            let d = evaluate_block(
                off,
                &CE,
                &AF,
                &fake.read(),
                &fake.table(),
                VEH,
                a,
                g.to_bits(),
                &s,
            );
            // Every evaluated ON call is credited (no guard holds).
            assert_eq!(d.applied(), !off && *g > 0.0);
            applied += u32::from(d.applied());
        }
        sc.end_phase(true, Some(off));
    }
    // OFF frames: 1, 3, 4, 7, 10, 11 (6); ON: 0, 2, 5, 6, 8, 9 (6).
    let n_off = (0..12u32).filter(|f| f % 3 == 1 || f % 4 == 3).count() as u64;
    let n_on = 12 - n_off;
    assert_eq!((n_off, n_on), (6, 6));
    assert_eq!(u64::from(applied), 3 * n_on);
    let t = SS.snapshot();
    // Per frame: evaluated 3 (20, 40.505, 5), gaps <0 3 (-1, -4, -7.5),
    // <-G 2 (-4, -7.5), leader 7 (every finite gap), min gap -7.5.
    let per = |n: u64| [3 * n, 3 * n, 2 * n, 7 * n];
    assert_eq!(t.phase[ON], per(n_on), "ON");
    assert_eq!(t.phase[OFF], per(n_off), "OFF");
    assert_eq!(t.phase_min[ON], t.phase_min[OFF]);
    assert_eq!(f32::from_bits(t.phase_min[OFF]), -7.5);
    // The run's totals are the sum of the phases.
    for (k, cell) in PHASE_CELLS.iter().enumerate() {
        assert_eq!(t.n(*cell), t.phase[ON][k] + t.phase[OFF][k], "{cell:?}");
    }
    assert_eq!(t.mins[0], t.phase_min[ON]);
    assert_eq!(t.n(C::NonFinite), 12);
    assert_eq!(t.n(C::AbiMismatch), 12);
    assert_eq!(t.n(C::Standstill), 3 * 12);
    assert_eq!(t.n(C::AltOff), 8 * n_off);
    // ON only: credits, guards, h·v'.
    assert_eq!(t.n(C::Credited), 3 * n_on);
    assert_eq!(t.leader_mm, 3 * n_on * 1000);
    assert_eq!(t.evaluated_full(s.c), 3 * n_on);
    assert_eq!(t.evaluated_full(0.0), 3 * 12);
    let line = LeaderReport { s: &t, cfg: s }.to_string();
    assert!(
        line.contains(&format!("evaluated {}, mean leader h*v' 1.0000 m;", 3 * 12)),
        "{line}"
    );
    let g = GuardReport { s: &t, cfg: s }.to_string();
    assert!(
        g.starts_with(&format!(
            "mask 0xfff; leader tests seen on {} evaluated",
            3 * n_on
        )),
        "{g}"
    );
    assert_eq!(
        LeaderAlt { on: true, s: &t }.to_string(),
        format!(
            "; on: evaluated {}, gaps <0 {}, <-G {}, min gap -7.500 m, leader {} ; off: evaluated {}, gaps <0 {}, <-G {}, min gap -7.500 m, leader {}",
            3 * n_on,
            3 * n_on,
            2 * n_on,
            7 * n_on,
            3 * n_off,
            3 * n_off,
            2 * n_off,
            7 * n_off
        )
    );
    // Probe in the same frames: no OFF path, the same per-phase values.
    sc.arm(&settings(0.0));
    sc.observe(0x0300_0000, CAR, 7);
    for frame in 0..12u32 {
        let off = frame % 3 == 1 || frame % 4 == 3;
        assert!(sc.begin(0x0300_0000, 7, false));
        for (g, a) in &calls {
            let _ = evaluate_block(
                off,
                &CE,
                &AF,
                &fake.read(),
                &fake.table(),
                VEH,
                a,
                g.to_bits(),
                &settings(0.0),
            );
        }
        sc.end_phase(true, Some(off));
    }
    let p = SS.snapshot();
    assert_eq!((p.phase, p.phase_min), (t.phase, t.phase_min));
    assert_eq!(p.n(C::AltOff), 0);
    assert_eq!(p.evaluated_full(0.0), 3 * 12);
    sc.disarm();
    ID.unbind();
}

/// §36.45: the depth bins of the gap classes (inside the standstill gap by
/// `-g`, an overlap by `-G - g`) and the split for followers the micro
/// step helped in their last speed update (their micro-step row).
#[test]
fn depth_bins_and_the_helped_split() {
    use LeaderCell as C;
    assert_eq!(depth_bin(0.0, IN_BINS), 0);
    assert_eq!(depth_bin(0.049, IN_BINS), 0);
    assert_eq!(depth_bin(0.05, IN_BINS), 1);
    assert_eq!(depth_bin(0.3, IN_BINS), 2);
    assert_eq!(depth_bin(2.9, IN_BINS), 3);
    assert_eq!(depth_bin(7.0, IN_BINS), 3);
    assert_eq!(depth_bin(2.9, OVER_BINS), 3);
    assert_eq!(depth_bin(3.0, OVER_BINS), 4);
    assert_eq!(depth_bin(f32::NAN, OVER_BINS), 4);
    assert_eq!(depth_bin(1.0, 0), 0, "no panic");
    // A follower index no other test uses, marked helped in the live
    // micro-step rows.
    const TI: u32 = 16_000;
    let row = &crate::micro_step::TRACK.rows[TI as usize];
    let cells = LeaderCells::new();
    let after = AfterTable::new();
    let d = |gap: f32, idx: Option<u32>| {
        let mut d = Decision::keep(gap, Eval::Standstill);
        d.below_g = gap < -3.0;
        d.g_const = 3.0;
        d.idx = idx;
        d
    };
    row[crate::micro_step::T_LANE].store(0, Ordering::Relaxed);
    for g in [
        -0.01f32, -0.1, -0.5, -2.0, -3.0, -3.02, -3.1, -3.5, -5.0, -9.0, 1.0,
    ] {
        record(&cells, &after, &d(g, Some(TI)));
    }
    assert_eq!(cells.get(C::InDepth0), 1);
    assert_eq!(cells.get(C::InDepth1), 1);
    assert_eq!(cells.get(C::InDepth2), 1);
    assert_eq!(cells.get(C::InDepth3), 2, "2.0 and exactly G");
    assert_eq!(cells.get(C::OverDepth0), 1);
    assert_eq!(cells.get(C::OverDepth1), 1);
    assert_eq!(cells.get(C::OverDepth2), 1);
    assert_eq!(cells.get(C::OverDepth3), 1);
    assert_eq!(cells.get(C::OverDepth4), 1);
    assert_eq!(cells.get(C::HelpedLeader), 0, "not helped");
    // Helped: the same cells, and the helped ones.
    row[crate::micro_step::T_LANE].store(crate::micro_step::LANE_HELPED | 1, Ordering::Relaxed);
    for g in [-0.1f32, -4.0, 2.0] {
        record(&cells, &after, &d(g, Some(TI)));
    }
    // An OFF-block call (alt_off's path) counts the same depth cells.
    record_gap(&cells, -0.01, false, 3.0, Some(TI));
    record_gap(&cells, -0.01, false, 3.0, None);
    row[crate::micro_step::T_LANE].store(0, Ordering::Relaxed);
    assert_eq!(cells.get(C::HelpedLeader), 4);
    assert_eq!(cells.get(C::HelpedNegative), 3);
    assert_eq!(cells.get(C::HelpedBelowMinusG), 1);
    assert_eq!(cells.get(C::HelpedInDepth1), 1);
    assert_eq!(cells.get(C::HelpedInDepth0), 1);
    assert_eq!(cells.get(C::HelpedOverDepth3), 1);
    assert_eq!(cells.get(C::OverDepth3), 2);
    assert_eq!(cells.get(C::InDepth1), 2);
    assert_eq!(cells.get(C::InDepth0), 3);
    // Unknown G (0): the overlap depth is -g.
    let c2 = LeaderCells::new();
    let mut x = d(-4.0, None);
    x.g_const = 0.0;
    record(&c2, &after, &x);
    assert_eq!(c2.get(C::OverDepth4), 1);
    // The line: fold, then every cell at its maximum under 1,900 bytes.
    let stats = LeaderStats::new();
    stats.fold(&cells.take());
    let s = stats.snapshot();
    let line = DepthReport(&s).to_string();
    assert!(
        line.contains(
            "inside the standstill gap (-G <= g < 0) 8 [0..0.05 3 0.05..0.25 2 0.25..1 1 1..G 2]"
        ),
        "{line}"
    );
    assert!(
        line.contains("overlap (g < -G) 6 [0..0.05 1 0.05..0.25 1 0.25..1 1 1..3 2 >=3 1]"),
        "{line}"
    );
    assert!(line.contains("leader 4, gaps <0 3, <-G 1, inside 2 [0..0.05 1 0.05..0.25 1 0.25..1 0 1..G 0], overlap 1"), "{line}");
    let big = LeaderSnapshot {
        counts: [u64::MAX / 16; COUNTS],
        credit_mm: u64::MAX,
        leader_mm: u64::MAX,
        mins: [MIN_NONE; MINS],
        frames: u64::MAX,
        phase: [[u64::MAX; PHASE_N]; 2],
        phase_min: [MIN_NONE; 2],
    };
    let l = DepthReport(&big).to_string();
    assert!(l.len() < 1900, "{} bytes", l.len());
}
