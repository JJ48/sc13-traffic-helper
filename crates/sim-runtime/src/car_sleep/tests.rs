//! Host tests of the sleep rule (§36.40): the parser, the pure parts of the
//! rule, the timer make-up against a model of `0x71db30`, the records, the
//! hooks over a fake memory, the lines, and a model direction stepped with
//! and without sleep (identical final state).

// The model mirrors the game's `comiss` tests, NaN included.
#![allow(clippy::neg_cmp_op_on_partial_ord)]

use core::cell::RefCell;
use std::collections::BTreeMap;

use super::*;

// ---------------------------------------------------------------------------
// A fake memory (little-endian bytes; a read of an unmapped byte panics, so
// a stray read shows) and fake replays.

#[derive(Default)]
struct Fake {
    m: RefCell<BTreeMap<u32, u8>>,
}

impl Fake {
    fn put(&self, a: u32, v: u32) {
        let mut m = self.m.borrow_mut();
        for (i, b) in v.to_le_bytes().into_iter().enumerate() {
            m.insert(a + i as u32, b);
        }
    }
    fn putf(&self, a: u32, v: f32) {
        self.put(a, v.to_bits());
    }
    fn put8(&self, a: u32, v: u8) {
        self.m.borrow_mut().insert(a, v);
    }
    fn get(&self, a: u32) -> u32 {
        let m = self.m.borrow();
        let b = |i: u32| {
            *m.get(&(a + i))
                .unwrap_or_else(|| panic!("unmapped read at {:#x}", a + i))
        };
        u32::from_le_bytes([b(0), b(1), b(2), b(3)])
    }
    fn getf(&self, a: u32) -> f32 {
        f32::from_bits(self.get(a))
    }
    fn get8(&self, a: u32) -> u8 {
        *self
            .m
            .borrow()
            .get(&a)
            .unwrap_or_else(|| panic!("unmapped read at {a:#x}"))
    }
    fn zero(&self, a: u32, len: u32) {
        let mut m = self.m.borrow_mut();
        for i in 0..len {
            m.insert(a + i, 0);
        }
    }
    fn image(&self) -> BTreeMap<u32, u8> {
        self.m.borrow().clone()
    }
}

impl SleepMem for Fake {
    unsafe fn rd(&self, a: u32) -> u32 {
        self.get(a)
    }
    unsafe fn rd8(&self, a: u32) -> u8 {
        self.get8(a)
    }
    unsafe fn wr(&self, a: u32, v: u32) {
        assert!(self.m.borrow().contains_key(&a), "unmapped write at {a:#x}");
        self.put(a, v);
    }
    unsafe fn wr8(&self, a: u32, v: u8) {
        assert!(self.m.borrow().contains_key(&a), "unmapped write at {a:#x}");
        self.put8(a, v);
    }
}

// ---------------------------------------------------------------------------
// Parser, names, the pure rule.

#[test]
fn the_mode_parser_and_names() {
    for (v, m) in [
        ("off", 0),
        (" OFF ", 0),
        ("verify", SLEEP_VERIFY),
        ("Verify", SLEEP_VERIFY),
        ("c", SLEEP_C),
        ("C", SLEEP_C),
        ("c,a", SLEEP_C | SLEEP_A),
        (" c , a ", SLEEP_C | SLEEP_A),
        ("c,a,prepass", SLEEP_C | SLEEP_A | SLEEP_PRE),
        ("C,A,PrePass", SLEEP_C | SLEEP_A | SLEEP_PRE),
    ] {
        let want = (m & !STAGES == 0).then_some(m);
        assert_eq!(parse_mode(v), want, "{v:?}");
    }
    for v in [
        "",
        "a",
        "c,",
        ",c",
        "c,prepass",
        "a,c",
        "c,a,",
        "c,a,prepass,x",
        "prepass",
        "verify,c",
        "1",
        "on",
        "c;a",
    ] {
        assert_eq!(parse_mode(v), None, "{v:?}");
    }
    for (m, n) in [
        (0, "off"),
        (SLEEP_VERIFY, "verify"),
        (SLEEP_C, "c"),
        (SLEEP_C | SLEEP_A, "c,a"),
        (SLEEP_C | SLEEP_A | SLEEP_PRE, "c,a,prepass"),
    ] {
        assert_eq!(ModeName(m).to_string(), n);
        assert_eq!(parse_mode(n), (m & !STAGES == 0).then_some(m));
    }
    assert!(wants_prepass(SLEEP_VERIFY) && wants_prepass(SLEEP_C | SLEEP_A | SLEEP_PRE));
    assert!(!wants_prepass(SLEEP_C) && !wants_prepass(SLEEP_C | SLEEP_A));
}

#[test]
fn must_awake_is_the_spec_list() {
    let bits = [
        1, 3, 4, 5, 6, 7, 8, 9, 10, 12, 13, 17, 18, 19, 20, 21, 22, 24,
    ];
    assert_eq!(bits.iter().fold(0u32, |m, b| m | 1 << b), MUST_AWAKE);
    assert_eq!(MUST_AWAKE, 0x17E_37FA);
    // Q8: lot pull-in (22), pull-out (17) and lane changes (12, 13) never
    // sleep.
    for b in [12, 13, 17, 22] {
        assert!(!flags_may_sleep(MUST_SET | 1 << b));
    }
    assert!(flags_may_sleep(MUST_SET));
    assert!(flags_may_sleep(
        MUST_SET | BIT14 | BITS_15_16 | 1 << 11 | 1 << 31
    ));
    assert!(!flags_may_sleep(1) && !flags_may_sleep(4) && !flags_may_sleep(0));
    for b in bits {
        assert!(!flags_may_sleep(MUST_SET | 1 << b), "bit {b}");
    }
    // Standing is bitwise +0.0 (−0.0 wakes: safe).
    assert!(standing(0, 0, 0));
    assert!(!standing(0x8000_0000, 0, 0));
    assert!(!standing(0, 1.0f32.to_bits(), 0));
    assert!(!standing(0, 0, 1));
    // The path and the drain.
    assert!(path_may_sleep(1, 2, 0));
    assert!(path_may_sleep(1, 2, (-1.0f32).to_bits()));
    assert!(path_may_sleep(1, 2, 0x8000_0000));
    assert!(!path_may_sleep(1, 1, 0));
    assert!(!path_may_sleep(1, 2, 0.5f32.to_bits()));
    assert!(!path_may_sleep(1, 2, f32::NAN.to_bits()));
}

#[test]
fn the_lane_tries() {
    let f = |x: f32| x.to_bits();
    // No gate, equal limits: no try.
    let t = tries(0, 1, 3, false, f(10.0), f(10.0));
    assert_eq!(
        t,
        Tries {
            left: false,
            right: false
        }
    );
    // The gate: left (lane > 0, 0x40 clear) and right (lane + 1 < lanes).
    let t = tries(TRY_GATE, 1, 3, false, f(10.0), f(10.0));
    assert_eq!(
        t,
        Tries {
            left: true,
            right: true
        }
    );
    // Left already tried; lane 0 has no left; the last lane no right.
    assert!(!tries(TRY_GATE | TRY_LEFT, 1, 3, false, 0, 0).left);
    assert!(!tries(TRY_GATE, 0, 3, false, 0, 0).left);
    assert!(!tries(TRY_GATE, 2, 3, false, 0, 0).right);
    // The leader's bit 1 is a gate too.
    assert_eq!(
        tries(0, 1, 3, true, f(1.0), f(1.0)),
        Tries {
            left: true,
            right: true
        }
    );
    // Faster own limit: left; faster leader limit: right; NaN: neither.
    assert_eq!(
        tries(0, 1, 3, false, f(20.0), f(10.0)),
        Tries {
            left: true,
            right: false
        }
    );
    assert_eq!(
        tries(0, 1, 3, false, f(10.0), f(20.0)),
        Tries {
            left: false,
            right: true
        }
    );
    assert_eq!(
        tries(0, 1, 3, false, f(f32::NAN), f(20.0)),
        Tries {
            left: false,
            right: false
        }
    );
    // Bit 14 (or any refusing own flag) refuses every eligible try.
    let both = Tries {
        left: true,
        right: true,
    };
    assert!(!tries_may_sleep(both, MUST_SET));
    assert!(tries_may_sleep(both, MUST_SET | BIT14));
    assert!(tries_may_sleep(
        Tries {
            left: false,
            right: false
        },
        MUST_SET
    ));
}

#[test]
fn snapshot_differences_name_their_wake_source() {
    assert_eq!(diff_reason(N_SLOT), Cell::W2);
    assert_eq!(diff_reason(N_SLOT + 1), Cell::W2);
    assert_eq!(diff_reason(N_SLOT + 2), Cell::W2);
    assert_eq!(diff_reason(N_LEADER), Cell::W3);
    assert_eq!(diff_reason(N_FLAGS), Cell::W4);
    assert_eq!(diff_reason(N_STEP), Cell::W7);
    assert_eq!(diff_reason(N_LANES), Cell::W10);
    for i in N_LEGS..N_STEP {
        assert_eq!(diff_reason(i), Cell::W10, "{i}");
    }
    for i in [N_POS, N_TIDX, N_TRY].into_iter().chain(N_FIELDS..N_LANES) {
        assert_eq!(diff_reason(i), Cell::WChanged, "{i}");
    }
}

/// `0x71db30` for a standing car, as the image reads (§1.2): `rec+0x58 =
/// fl(rec+0x58 + h)` (`0x71db34..41`), then with `0 >= v` and bit 1
/// clear `+0x180 = fl(+0x180 − h)`, `+0x184 = fl(h + +0x184)`
/// (`0x71dbb5..dd`); C's stuck test runs before it, the trip timeout
/// after it.
fn model_71db30(h: f32, limit: f32, r58: f32, t180: f32, t184: f32) -> Option<(f32, f32, f32)> {
    let stuck = !(0.0f32 < t180);
    let mut r58 = r58;
    r58 += h;
    let a = t180 - h;
    let b = h + t184;
    let timeout = r58 > limit;
    (!stuck && !timeout).then_some((r58, a, b))
}

#[test]
fn the_timer_make_up_is_bit_exact() {
    let mut x = 0x1234_5678u32;
    let mut rnd = || {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        x
    };
    let mut n = 0;
    for _ in 0..200_000 {
        let h = f32::from_bits(0x3C00_0000 + (rnd() & 0x00FF_FFFF)); // ~[0.0078, 0.0156)
        let r58 = (rnd() % 100_000) as f32 * 0.137;
        let limit = r58 + h + ((rnd() % 64) as f32 - 32.0) * 0.001;
        let t180 = (rnd() % 1000) as f32 * 0.003 - 0.5;
        let t184 = (rnd() % 100_000) as f32 * 0.0101;
        let got = make_up(
            h.to_bits(),
            limit.to_bits(),
            r58.to_bits(),
            t180.to_bits(),
            t184.to_bits(),
        );
        let want = model_71db30(h, limit, r58, t180, t184);
        match (got, want) {
            (Ok((a, b, c)), Some((x, y, z))) => {
                assert_eq!((a, b, c), (x.to_bits(), y.to_bits(), z.to_bits()));
                n += 1;
            }
            (Err(_), None) => {}
            (g, w) => panic!("{g:?} vs {w:?}"),
        }
    }
    assert!(n > 50_000, "{n}");
    // The edges: equal to the limit is no timeout; the stuck test is
    // before the subtraction; 0 and −0 and NaN wake.
    let b = |x: f32| x.to_bits();
    let h = b(0.0111);
    let at = f32::from_bits(b(5.0)) + 0.0111f32;
    assert!(make_up(h, b(at), b(5.0), b(1.0), b(0.0)).is_ok());
    assert_eq!(
        make_up(h, b(at - 1e-6), b(5.0), b(1.0), b(0.0)),
        Err(Cell::W6)
    );
    assert_eq!(make_up(h, b(100.0), b(5.0), b(0.0), b(0.0)), Err(Cell::W5));
    assert_eq!(make_up(h, b(100.0), b(5.0), b(-0.0), b(0.0)), Err(Cell::W5));
    assert_eq!(
        make_up(h, b(100.0), b(5.0), b(f32::NAN), b(0.0)),
        Err(Cell::W5)
    );
    assert_eq!(
        make_up(h, b(f32::NAN), b(5.0), b(1.0), b(0.0)).map(|_| ()),
        Ok(())
    );
    // A tiny stuck timer still runs once: 0.005 − 0.0111 < 0 next time.
    let (_, t180, _) = make_up(h, b(100.0), b(5.0), b(0.005), b(0.0)).unwrap();
    assert!(f32::from_bits(t180) < 0.0);
    assert_eq!(make_up(h, b(100.0), b(5.0), t180, b(0.0)), Err(Cell::W5));
}

#[test]
fn records_and_the_piece_state() {
    static R: Records = Records::new();
    let r = R.get(7).unwrap();
    r.set(R_H4, 3);
    r.set(REC_WORDS, 9);
    assert_eq!((r.get(R_H4), r.get(REC_WORDS)), (3, 0));
    assert!(R.get(MAX_IDX - 1).is_some());
    assert!(R.get(MAX_IDX).is_none() && R.get(u32::MAX).is_none());
    R.clear();
    assert_eq!(R.get(7).unwrap().get(R_H4), 0);
    assert_eq!(core::mem::size_of::<Rec>(), REC_WORDS * 4);
    assert_eq!(REC_WORDS, 60);

    let p = PieceState::new();
    p.mode.store(SLEEP_C, Ordering::Relaxed);
    assert_eq!(p.now().piece, 0);
    assert!(!p.begin_piece(true), "no frame");
    p.begin_frame(0x100, true);
    assert_eq!(p.now().piece, 0, "not inside a piece yet");
    assert!(p.begin_piece(true));
    let a = p.now();
    assert_eq!((a.piece, a.serial, a.mode), (1, 3, SLEEP_C));
    assert!(p.begin_piece(true));
    assert_eq!((p.now().piece, p.now().serial), (2, 4));
    assert_eq!(p.end_frame(), 2);
    assert_eq!(p.now().piece, 0);
    // A new frame jumps the serial by 2: its piece 1 is not "the next
    // sub-step" of the last frame's last piece.
    p.begin_frame(0x100, true);
    assert!(p.begin_piece(true));
    assert_eq!(p.now().serial, 7);
    // A piece that is not live ends the sleep for the rest of the frame.
    assert!(!p.begin_piece(false));
    assert_eq!(p.now().piece, 0);
    assert!(!p.begin_piece(true));
    p.end_frame();
    // A frame that is not a sleep frame: nothing.
    p.begin_frame(0x100, false);
    assert!(!p.begin_piece(true));
    assert_eq!(p.now().piece, 0);
    // The wrap never gives 0.
    p.serial.store(u32::MAX - 8, Ordering::Relaxed);
    p.begin_frame(0x100, true);
    assert!(p.begin_piece(true));
    assert_eq!(p.now().serial, 2);
}

// ---------------------------------------------------------------------------
// The model world: one link direction, its cars, A's and the lane pass's
// frames, the agent map and the trip records in a fake memory.

const VEH: u32 = 0x0100_0000;
const RECOBJ: u32 = 0x0110_0000;
const RECS_AT: u32 = 0x0120_0000;
const BUCKETS: u32 = 0x0130_0000;
const NBUCKETS: u32 = 8;
const NODES: u32 = 0x0140_0000;
const VEC: u32 = 0x0150_0000;
const ENTRIES: u32 = 0x0160_0000;
const S_A: u32 = 0x0170_0000;
const S_LANE: u32 = 0x0171_0000;
/// Shared counters of the model: signal demand calls, reservation calls,
/// intent pushes, stuck and timeout events.
const SIGNALS: u32 = VEH + 0x500;
const RESERVES: u32 = VEH + 0x504;
const INTENTS: u32 = VEH + 0x508;
const EVENTS: u32 = VEH + 0x50c;
const LINK: u32 = 3;
const DIR: u32 = 0;
const LANES: u32 = 2;
const LANE: u32 = 1;
const L: f32 = 4.5;

fn node(t: u32) -> u32 {
    NODES + t * 0x400
}
fn agent(t: u32) -> u32 {
    node(t) + NODE_AGENT
}
fn rec(t: u32) -> u32 {
    RECS_AT + t * REC_STRIDE
}
fn entry(i: u32) -> u32 {
    ENTRIES + i * ENTRY_BYTES
}

/// A car of the model.
#[derive(Clone, Copy)]
struct Car {
    t: u32,
    pos: f32,
    v: f32,
    flags: u32,
    t180: f32,
    limit: f32,
    gate: bool,
    res: f32,
}

/// Builds the world: the cars in vector order (leader first), the map
/// (chains of two nodes per bucket for `t` and `t + 8`), the records.
fn world(cars: &[Car]) -> Fake {
    let m = Fake::default();
    m.zero(VEH, 0x600);
    m.put(VEH + V_RECOBJ, RECOBJ);
    m.zero(RECOBJ, 0x20);
    m.put(RECOBJ + RECOBJ_ARRAY, RECS_AT);
    m.put(VEH + V_BUCKETS, BUCKETS);
    m.put(VEH + V_COUNT, NBUCKETS);
    m.zero(BUCKETS, 4 * (NBUCKETS + 1));
    m.put(BUCKETS + 4 * NBUCKETS, u32::MAX);
    m.putf(VEH + V_H, 0.011);
    m.zero(S_A, 0x100);
    m.zero(S_LANE, 0x100);
    m.put(VEC, ENTRIES);
    m.put(VEC + 4, ENTRIES + ENTRY_BYTES * cars.len() as u32);
    for (i, c) in cars.iter().enumerate() {
        let e = entry(i as u32);
        m.zero(e, ENTRY_BYTES);
        m.putf(e + E_POS, c.pos);
        m.putf(e + E_NEXT, c.pos);
        m.putf(e + 8, 0.25);
        m.putf(e + 12, 0.25);
        m.put(e + E_TIDX, c.t);
        let n = node(c.t);
        m.zero(n, 0x400);
        m.put(n, c.t);
        // Chain: the bucket's head, then the nodes already there.
        let b = BUCKETS + 4 * (c.t % NBUCKETS);
        let head = m.get(b);
        m.put(n + NODE_NEXT, head);
        m.put(b, n);
        let a = agent(c.t);
        m.put(a + A_FLAGS, c.flags);
        for k in 0..LEG_WORDS {
            m.put(a + A_LEGS + 4 * k, 0x100 + k + c.t);
        }
        m.put(a + A_PATH_BEGIN, 0x0900_0000 + c.t * 0x40);
        m.put(a + A_PATH_END, 0x0900_0000 + c.t * 0x40 + 0x18);
        m.putf(a + 0x34, 2.0); // accel
        m.putf(a + 0x38, 6.0); // decel
        m.putf(a + A_V, c.v);
        m.putf(a + A_TGT, c.v);
        m.putf(a + 0x16c, L);
        m.putf(a + A_T180, c.t180);
        m.putf(a + A_T184, 0.0);
        m.putf(a + A_RES, c.res);
        m.put(a + A_LEADER, u32::MAX);
        m.put(a + A_LANES, LANE << 16 | LANE << 8 | LANE | LANE << 24);
        m.put8(a + A_TRY, if c.gate { TRY_GATE } else { 0 });
        m.put8(a + A_TRY + 1, 0);
        let r = rec(c.t);
        m.zero(r, REC_STRIDE);
        m.putf(r + REC_LIMIT, c.limit);
        m.put(r + REC_STAMP, 0x5000 + c.t);
        m.putf(r + REC_VMAX, 12.0);
    }
    m
}

/// The cars of the model: a head car waiting at a signal (bit 7) that
/// turns green at serial `GREEN`, then four followers standing bumper to
/// bumper; one with a short stuck timer (W5), one with a trip limit
/// reached in the middle (W6), one with a reservation gap that becomes
/// `FLT_MAX` (one wake), one with `transIdx` beyond the records.
fn cars() -> Vec<Car> {
    let stand = MUST_SET | BIT14;
    let c = |t, pos, flags, t180, limit, gate, res| Car {
        t,
        pos,
        v: 0.0,
        flags,
        t180,
        limit,
        gate,
        res,
    };
    vec![
        c(2, 100.0, 1 | 1 << 7, 5.0, 1e6, false, f32::MAX),
        c(10, 94.0, stand, 5.0, 1e6, true, f32::MAX),
        c(5, 88.5, stand, 0.03, 1e6, false, f32::MAX),
        c(9, 83.0, stand, 5.0, 0.3, true, 3.0),
        c(13, 77.5, stand, 5.0, 1e6, false, f32::MAX),
        c(MAX_IDX + 2, 72.0, stand, 5.0, 1e6, false, f32::MAX),
    ]
}

const GREEN: u32 = 40;

/// The sub-step `h` of piece `p` of a frame of `k` pieces (the last piece
/// takes a slightly different remainder: W7).
fn h_of(p: u32, k: u32) -> f32 {
    if p == k { 0.0112 } else { 0.011 }
}

/// The model's replays, counting in shared memory (so their number and
/// order are part of the compared state).
struct ModelReplays<'a>(&'a Fake);

impl Replays for ModelReplays<'_> {
    unsafe fn signal(&self, veh: u32, a: u32) {
        assert_eq!(veh, VEH);
        let n = self.0.get(SIGNALS);
        self.0.put(SIGNALS, n.wrapping_mul(31).wrapping_add(a));
    }
    unsafe fn reserve(&self, veh: u32, a: u32, r: u32, e: u32, link: u32, dir: u32) -> bool {
        assert_eq!((veh, link, dir), (VEH, LINK, DIR));
        assert_eq!(self.0.get(e + E_TIDX) * REC_STRIDE + RECS_AT, r);
        let n = self.0.get(RESERVES).wrapping_mul(17).wrapping_add(a) | 1;
        self.0.put(RESERVES, n);
        n.is_multiple_of(5)
    }
}

fn live_entries(m: &Fake) -> Vec<u32> {
    let (b, e) = (m.get(VEC), m.get(VEC + 4));
    (0..(e - b) / ENTRY_BYTES)
        .map(|i| b + i * ENTRY_BYTES)
        .collect()
}

/// The vanilla pre-pass of one car: the horizon writer, the intents, the
/// stop-line walk (SPEC_SKIP §3.2, §3.3).
fn v_horizon(m: &Fake, e: u32) {
    let t = m.get(e + E_TIDX);
    let a = lookup_model(m, t);
    let h = m.getf(VEH + V_H);
    let v = m.getf(a + A_V);
    let vmax = m.getf(rec(t) + REC_VMAX);
    let acc = m.getf(a + 0x34);
    m.putf(
        a + A_H,
        h * (v + acc * h).min(vmax) + 3.0 + m.getf(a + 0x16c),
    );
}
fn v_intents(m: &Fake, e: u32) {
    let a = lookup_model(m, m.get(e + E_TIDX));
    if m.getf(a + A_V) > 0.0 {
        m.put(INTENTS, m.get(INTENTS) + 1);
    }
}
fn v_walk(m: &Fake, e: u32) {
    let a = lookup_model(m, m.get(e + E_TIDX));
    m.put(a + A_FLAGS, m.get(a + A_FLAGS) & !8);
    for o in [A_STOP, 0x18c, 0x190] {
        m.put(a + o, FLT_MAX_BITS);
    }
}
/// The vanilla lane-pass part of one car (§3.4): `0x40` clear, bit 14 from
/// the leader `+0x1c0`, then the slot update (not modelled: its slots are
/// stack locals).
fn v_lane(m: &Fake, a: u32) {
    m.put8(a + A_TRY, m.get8(a + A_TRY) & !TRY_LEFT);
    let f = m.get(a + A_FLAGS);
    if f & 0x0142_37EA != 0 {
        return;
    }
    let lt = m.get(a + A_LEADER);
    let set = lt == u32::MAX || m.get(lookup_model(m, lt) + A_FLAGS) & LEADER_BITS == 0;
    m.put(a + A_FLAGS, if set { f | BIT14 } else { f & !BIT14 });
}

fn lookup_model(m: &Fake, t: u32) -> u32 {
    // SAFETY: the fake's own map.
    unsafe { lookup(m, VEH, t) }.expect("in the map")
}

/// A's frame for entry `e` (what the game's A holds at `0x7353f6`).
fn a_frame(m: &Fake, e: u32) {
    m.put(S_A + 4, e + E_TIDX);
    m.put(S_A + S_ENTRY, e);
    let t = m.get(e + E_TIDX);
    m.put(S_A + S_REC, rec(t));
    m.put(S_A + S_LINK, LINK);
    m.put(S_A + S_DIR, DIR);
    m.put(S_A + S_LANES, LANES);
}

/// The vanilla body of A for one car (from `0x7353fb` to the slot write),
/// a small deterministic model with the spec's order: signal demand, the
/// leader search, the reservation test, the lane tries, the binding, the
/// brake block (bits 15 / 16 cleared).
fn v_follow_body(m: &Fake, rp: &ModelReplays<'_>, e: u32, a: u32, serial: u32) {
    let t = m.get(e + E_TIDX);
    let lane = u32::from(m.get8(a + A_LANE));
    let sl = S_A + S_SLOT + SLOT_BYTES * lane;
    m.put(a + A_LEADER, u32::MAX);
    let tb = m.get8(a + A_TRY);
    if tb & TRY_GATE != 0 && 10.0 > m.getf(a + A_T184) {
        // SAFETY: the model.
        unsafe { rp.signal(VEH, a) };
    }
    let mut f = m.get(a + A_FLAGS);
    let lt = m.get(sl + 4);
    // SAFETY: the model.
    if unsafe { rp.reserve(VEH, a, rec(t), e, LINK, DIR) } {
        m.put(a + A_RES, FLT_MAX_BITS);
    }
    if lt == u32::MAX {
        // Head car: a signal wait until GREEN, then free road.
        if f & 1 << 7 != 0 && serial >= GREEN {
            f &= !(1 << 7);
        }
        let tgt = if f & 1 << 7 != 0 { 0.0 } else { 12.0 };
        f = if tgt > 0.0 { f & !5 } else { f | 1 };
        m.putf(a + A_TGT, tgt);
        m.putf(a + A_BRAKE, 0.0);
        m.put(a + A_FLAGS, f & !BITS_15_16);
        return;
    }
    let la = m.get(sl);
    let gap = m.getf(sl + 8) - m.getf(e + E_POS) - L;
    m.put(a + A_LEADER, lt);
    let lf = m.get(la + A_FLAGS);
    let t2 = tries(
        tb,
        lane as u8,
        LANES,
        lf & 2 != 0,
        m.get(rec(t) + REC_VMAX),
        m.get(rec(lt) + REC_VMAX),
    );
    if t2.left {
        m.put8(a + A_TRY, tb | TRY_LEFT);
    }
    if gap > 3.0 {
        f &= !5;
        m.putf(a + A_TGT, 12.0);
    } else {
        f = (f | 5) & !0x1C_0010;
        m.putf(a + A_GAP, gap);
        m.putf(a + A_TGT, 0.0);
    }
    m.putf(a + A_BRAKE, 0.0);
    m.put(a + A_FLAGS, f & !BITS_15_16);
}

/// The slot write tail (`0x735ce1..0x735d62`): `slot[lane] = {A, t, +0}`.
fn slot_write(m: &Fake, e: u32, a: u32) {
    let lane = u32::from(m.get8(a + A_LANE));
    let sl = S_A + S_SLOT + SLOT_BYTES * lane;
    m.put(sl, a);
    m.put(sl + 4, m.get(e + E_TIDX));
    m.put(sl + 8, m.get(e + E_POS));
}

/// The vanilla integrator over the vector (§1.2 for a standing car; a
/// simple move otherwise): skips `+0 != +4` and dead entries.
fn v_integrate(m: &Fake) {
    let h = m.getf(VEH + V_H);
    for e in live_entries(m) {
        let t = m.get(e + E_TIDX);
        if t == u32::MAX || m.getf(e + E_POS) != m.getf(e + E_NEXT) {
            continue;
        }
        let a = lookup_model(m, t);
        let r = rec(t);
        if !(0.0f32 < m.getf(a + A_T180)) {
            m.putf(a + A_T180, 5.0);
            m.put(EVENTS, m.get(EVENTS).wrapping_mul(7).wrapping_add(t));
        }
        let mut r58 = m.getf(r + REC_T58);
        r58 += h;
        m.putf(r + REC_T58, r58);
        let (v, tgt) = (m.getf(a + A_V), m.getf(a + A_TGT));
        let acc = m.getf(a + 0x34);
        let mut v2 = if tgt > v { (v + acc * h).min(tgt) } else { v };
        if !(v2 > 0.0) && m.get(a + A_FLAGS) & 2 == 0 {
            m.putf(a + A_T180, m.getf(a + A_T180) - h);
            m.putf(a + A_T184, h + m.getf(a + A_T184));
        } else {
            m.putf(a + A_T184, 0.0);
        }
        if m.get(a + A_FLAGS) & 1 != 0 && v2 <= 0.5 {
            v2 = 0.0;
        }
        if v2 != v {
            m.putf(a + A_V, v2);
        }
        let ds = h * v2;
        let p = m.getf(e + E_POS) + ds;
        if r58 > m.getf(r + REC_LIMIT) {
            m.putf(r + REC_T58, 0.0);
            m.put(EVENTS, m.get(EVENTS).wrapping_mul(13).wrapping_add(t));
        }
        m.putf(e + E_NEXT, p);
    }
}

/// Pose / commit (`0x72ae80`): `+0 = +4`, `+8 = +0xc` for live entries.
fn commit(m: &Fake) {
    for e in live_entries(m) {
        if m.get(e + E_TIDX) != u32::MAX {
            m.put(e + E_POS, m.get(e + E_NEXT));
            m.put(e + 8, m.get(e + 12));
        }
    }
}

fn slots_reset(m: &Fake) {
    for l in 0..SLOTS {
        let sl = S_A + S_SLOT + SLOT_BYTES * l;
        m.put(sl, 0);
        m.put(sl + 4, u32::MAX);
        m.putf(sl + 8, 0.0);
        m.putf(sl + 12, 1.0);
    }
}

type Hooks<'a> = Option<(&'a Records, &'a Cells, &'a PieceState)>;

/// One piece of the model with the sleep hooks of `mode` (`None`: the
/// vanilla game, no hook at all).
fn piece(m: &Fake, sleep: Hooks<'_>, serial_hint: u32) {
    prepass_and_follow(m, sleep, serial_hint);
    integrate_and_commit(m, sleep);
}

/// The pre-pass and car-following of one piece.
fn prepass_and_follow(m: &Fake, sleep: Hooks<'_>, serial_hint: u32) {
    let rp = ModelReplays(m);
    let now = sleep.map_or(
        Now {
            piece: 0,
            serial: 0,
            mode: 0,
        },
        |(_, _, p)| p.now(),
    );
    let serial = if sleep.is_some() {
        now.serial
    } else {
        serial_hint
    };
    let pre_hooks = if wants_prepass(now.mode) { sleep } else { None };
    let es = live_entries(m);
    // The pre-pass: writer and intents over every car, then the walks,
    // then the lane pass.
    for &e in &es {
        if m.get(e + E_TIDX) == u32::MAX {
            continue;
        }
        let skip = pre_hooks.is_some_and(|(r, c, _)| unsafe { horizon(m, r, c, now, VEH, VEH, e) });
        if !skip {
            v_horizon(m, e);
        }
        let skip = pre_hooks.is_some_and(|(r, c, _)| unsafe {
            granted(m, r, c, now, VEH, VEH, e, Cell::H1bCalls, Cell::H1bSkip)
        });
        if !skip {
            v_intents(m, e);
        }
    }
    for &e in &es {
        if m.get(e + E_TIDX) == u32::MAX {
            continue;
        }
        let skip = pre_hooks.is_some_and(|(r, c, _)| unsafe {
            granted(m, r, c, now, VEH, VEH, e, Cell::H2Calls, Cell::H2Skip)
        });
        if !skip {
            v_walk(m, e);
        }
    }
    for &e in &es {
        if m.get(e + E_TIDX) == u32::MAX {
            continue;
        }
        let a = lookup_model(m, m.get(e + E_TIDX));
        m.put(S_LANE + 4, e + E_TIDX);
        m.put(S_LANE + S3_ENTRY, e);
        let skip = pre_hooks
            .is_some_and(|(r, c, _)| unsafe { lane(m, r, c, now, VEH, VEH + V_MAP, a, S_LANE) });
        if !skip {
            v_lane(m, a);
        }
    }
    // Car-following.
    slots_reset(m);
    for &e in &es {
        if m.get(e + E_TIDX) == u32::MAX {
            continue;
        }
        let a = lookup_model(m, m.get(e + E_TIDX));
        a_frame(m, e);
        let act = sleep.map_or(H4Act::Run, |(r, c, _)| unsafe {
            follow(m, &rp, r, c, now, VEH, VEH + V_MAP, a, S_A)
        });
        if act == H4Act::Run {
            v_follow_body(m, &rp, e, a, serial);
        }
        slot_write(m, e, a);
    }
}

/// The integrator and pose / commit of one piece.
fn integrate_and_commit(m: &Fake, sleep: Hooks<'_>) {
    let now = sleep.map_or(
        Now {
            piece: 0,
            serial: 0,
            mode: 0,
        },
        |(_, _, p)| p.now(),
    );
    let pre = sleep.map_or(IntPre::default(), |(r, c, _)| unsafe {
        integrate_pre(m, r, c, now, VEH, VEH, VEC)
    });
    v_integrate(m);
    if let Some((r, c, _)) = sleep
        && pre.word() != 0
    {
        unsafe { integrate_post(m, r, c, now, VEH, VEC, pre) };
    }
    commit(m);
}

/// Runs `frames` frames of `k` pieces; with `mode != 0` through the hooks.
fn run(mode: u32, recs: &Records, frames: u32, k: u32) -> (Fake, [u64; CELLS]) {
    let m = world(&cars());
    let cells = Cells::new();
    let st = PieceState::new();
    st.mode.store(mode, Ordering::Relaxed);
    recs.clear();
    let mut tot = [0u64; CELLS];
    let mut serial = 0u32;
    for _ in 0..frames {
        if mode != 0 {
            st.begin_frame(VEH, true);
        } else {
            serial += 2;
        }
        for p in 1..=k {
            m.putf(VEH + V_H, h_of(p, k));
            if mode != 0 {
                assert!(st.begin_piece(true));
                assert_eq!(st.now().piece, p);
                piece(&m, Some((recs, &cells, &st)), 0);
            } else {
                serial += 1;
                piece(&m, None, serial);
            }
        }
        if mode != 0 {
            st.end_frame();
            for (t, c) in tot.iter_mut().zip(cells.take()) {
                *t += u64::from(c);
            }
        }
    }
    (m, tot)
}

fn cell(t: &[u64; CELLS], c: Cell) -> u64 {
    t[c as usize]
}

static RECS_C: Records = Records::new();
static RECS_CA: Records = Records::new();
static RECS_PRE: Records = Records::new();
static RECS_VERIFY: Records = Records::new();
static RECS_HOOKS: Records = Records::new();
static RECS_INT: Records = Records::new();
static RECS_PREPASS: Records = Records::new();
static RECS_MISS: Records = Records::new();

/// The model direction gives the same final state, byte for byte, with the
/// vanilla game and with every sleep stage; the stages do sleep.
#[test]
fn a_model_direction_is_bit_identical_with_and_without_sleep() {
    let (frames, k) = (12, 6);
    let (vanilla, _) = run(0, &RECS_C, frames, k);
    let img = vanilla.image();
    // The model moves: the head car leaves, the followers start in turn.
    let head = agent(2);
    assert!(vanilla.getf(head + A_V) > 0.0);
    assert!(vanilla.get(SIGNALS) != 0 && vanilla.get(RESERVES) != 0 && vanilla.get(EVENTS) != 0);
    for (mode, recs) in [
        (SLEEP_C, &RECS_C),
        (SLEEP_C | SLEEP_A, &RECS_CA),
        (SLEEP_C | SLEEP_A | SLEEP_PRE, &RECS_PRE),
        (SLEEP_VERIFY, &RECS_VERIFY),
    ] {
        let (m, t) = run(mode, recs, frames, k);
        let got = m.image();
        let diff: Vec<_> = img
            .iter()
            .filter(|(a, b)| got.get(a) != Some(b))
            .map(|(a, _)| *a)
            .take(8)
            .collect();
        assert!(
            diff.is_empty(),
            "mode {}: differs at {diff:x?}",
            ModeName(mode)
        );
        assert_eq!(got.len(), img.len());
        let asleep = cell(&t, Cell::H4Asleep);
        assert!(asleep > 50, "mode {}: asleep {asleep}", ModeName(mode));
        assert!(cell(&t, Cell::CSkip) > 30, "{}", ModeName(mode));
        assert_eq!(cell(&t, Cell::MarkerLost), 0);
        let s = Snapshot {
            frames: 0,
            pieces: 0,
            cells: t,
        };
        assert!(
            cell(&t, Cell::W5) > 0 && cell(&t, Cell::W6) > 0,
            "{}: {} / {}",
            ModeName(mode),
            Line(&s, mode),
            PrepassLine(&s, mode)
        );
        assert!(cell(&t, Cell::W7) > 0, "{}", Line(&s, mode));
        assert!(cell(&t, Cell::H4Index) > 0 && cell(&t, Cell::IntIndex) > 0);
        assert!(cell(&t, Cell::W4) > 0, "the head car waits (bit 7)");
        if mode & SLEEP_VERIFY != 0 {
            assert!(cell(&t, Cell::VChecked) > 30);
            assert!(
                cell(&t, Cell::PChecked) > 10,
                "{}",
                cell(&t, Cell::PChecked)
            );
            let s = Snapshot {
                frames: 0,
                pieces: 0,
                cells: t,
            };
            assert_eq!(s.misses(), 0, "{}", VerifyLine(&s));
            assert_eq!(cell(&t, Cell::Restored), 0);
        } else {
            assert_eq!(cell(&t, Cell::Restored), cell(&t, Cell::CSkip));
        }
        if mode & SLEEP_A != 0 {
            assert!(cell(&t, Cell::RReserve) == asleep && cell(&t, Cell::RSignal) > 0);
            assert!(cell(&t, Cell::RLeft) > 0);
        } else {
            assert_eq!(cell(&t, Cell::RReserve), 0);
        }
        if wants_prepass(mode) {
            assert!(cell(&t, Cell::H1aSkip) > 10 && cell(&t, Cell::H3Skip) > 10);
            assert_eq!(cell(&t, Cell::H1aSkip), cell(&t, Cell::H1bSkip));
            assert_eq!(cell(&t, Cell::H1aSkip), cell(&t, Cell::H2Skip));
        }
    }
}

/// Verify catches a game that does not match the prediction: an
/// integrator that bumps `+0x184` once more, or writes `+0x15c`.
#[test]
fn verify_counts_misses_per_field() {
    let m = world(&cars());
    let cells = Cells::new();
    let st = PieceState::new();
    st.mode.store(SLEEP_VERIFY, Ordering::Relaxed);
    RECS_MISS.clear();
    st.begin_frame(VEH, true);
    for p in 1..=4u32 {
        assert!(st.begin_piece(true));
        piece(&m, Some((&RECS_MISS, &cells, &st)), 0);
        let _ = p;
    }
    let c0 = cells.take();
    assert!(c0[Cell::VChecked as usize] > 0);
    // Piece 5 with a broken integrator: every would-skip car gets `+0x184`
    // advanced twice and `v` written to −0.0.
    assert!(st.begin_piece(true));
    let now = st.now();
    prepass_and_follow(&m, Some((&RECS_MISS, &cells, &st)), 0);
    let c1 = cells.take();
    let pre = unsafe { integrate_pre(&m, &RECS_MISS, &cells, now, VEH, VEH, VEC) };
    let sn = Snapshot {
        frames: 0,
        pieces: 0,
        cells: c1.map(u64::from),
    };
    assert!(
        pre.pending > 0 && pre.marked == 0,
        "{pre:?} {}",
        Line(&sn, SLEEP_VERIFY)
    );
    v_integrate(&m);
    for e in live_entries(&m) {
        let t = m.get(e + E_TIDX);
        if let Some(r) = RECS_MISS.get(t)
            && r.get(R_VCHECK) == now.serial
        {
            let a = agent(t);
            m.putf(a + A_T184, m.getf(a + A_T184) + 0.011);
            m.put(a + A_V, 0x8000_0000);
            m.put(a + A_FLAGS, m.get(a + A_FLAGS) | 1 << 11);
        }
    }
    unsafe { integrate_post(&m, &RECS_MISS, &cells, now, VEH, VEC, pre) };
    let c = cells.take();
    let n = pre.pending;
    assert_eq!(c[Cell::VChecked as usize], n);
    assert_eq!(c[Cell::MissT184 as usize], n);
    assert_eq!(c[Cell::MissV as usize], n);
    assert_eq!(c[Cell::MissFlags as usize], n);
    assert_eq!(c[Cell::FlagBit0 as usize + 11], n);
    assert_eq!(c[Cell::MissT180 as usize] + c[Cell::MissPos as usize], 0);
}

/// H4 over the fake: every wake source, the fixed point, the replays.
#[test]
fn h4_wake_sources_and_the_fixed_point() {
    let recs = &RECS_HOOKS;
    recs.clear();
    let cells = Cells::new();
    let st = PieceState::new();
    st.mode.store(SLEEP_C | SLEEP_A, Ordering::Relaxed);
    let m = world(&cars());
    let rp = ModelReplays(&m);
    // Car 13 (entry 4) behind car 9 (entry 3), standing, with the lane-try
    // gate (signal demand while `+0x184 < 10`; the left try eligible and
    // refused by bit 14).
    let (e, t) = (entry(4), 13);
    let a = agent(t);
    m.put8(a + A_TRY, TRY_GATE);
    let lead = agent(9);
    let set_slot = |pos: f32, la: u32, lt: u32| {
        let sl = S_A + S_SLOT + SLOT_BYTES * LANE;
        m.put(sl, la);
        m.put(sl + 4, lt);
        m.putf(sl + 8, pos);
    };
    m.put(a + A_LEADER, 9);
    let h4 = |piece_on: bool| -> (H4Act, [u32; CELLS]) {
        if piece_on {
            assert!(st.begin_piece(true));
        }
        set_slot(83.0, lead, 9);
        a_frame(&m, e);
        let act = unsafe { follow(&m, &rp, recs, &cells, st.now(), VEH, VEH + V_MAP, a, S_A) };
        (act, cells.take())
    };
    let one = |c: [u32; CELLS], want: Cell| {
        assert_eq!(c[want as usize], 1, "{want:?}");
    };
    st.begin_frame(VEH, true);
    let (x, c) = h4(true);
    assert_eq!(x, H4Act::Run);
    one(c, Cell::H4First);
    let (x, c) = h4(true);
    assert_eq!(x, H4Act::Skip, "piece 2, equal snapshots");
    one(c, Cell::H4Asleep);
    one(c, Cell::RReserve);
    one(c, Cell::RSignal);
    one(c, Cell::RLeft);
    assert_eq!(m.get8(a + A_TRY) & TRY_LEFT, TRY_LEFT);
    assert!(recs.get(t).unwrap().get(R_SLEPT_A) == st.now().serial);
    // The left-try mark is masked in the snapshot: still asleep.
    m.put(a + A_FLAGS, m.get(a + A_FLAGS) | 1 << 15);
    let (x, c) = h4(true);
    assert_eq!(x, H4Act::Skip, "bits 15 / 16 masked, then cleared");
    one(c, Cell::H4Asleep);
    assert_eq!(m.get(a + A_FLAGS) & BITS_15_16, 0);
    // Each wake source, then back to sleep after two equal snapshots.
    // A change wakes the car; it sleeps again at the second equal
    // snapshot: after the undo, or (a lasting change) right after it.
    let wake = |poke: &dyn Fn(), undo: Option<&dyn Fn()>, want: Cell| {
        poke();
        let (x, c) = h4(true);
        assert_eq!(x, H4Act::Run, "{want:?}");
        one(c, want);
        if let Some(undo) = undo {
            undo();
            let (x, _) = h4(true);
            assert_eq!(x, H4Act::Run, "{want:?}: the undo is a change too");
        }
        let (x, c) = h4(true);
        assert_eq!(x, H4Act::Skip, "{want:?}: asleep again");
        one(c, Cell::H4Asleep);
    };
    let flag = |b: u32| m.put(a + A_FLAGS, m.get(a + A_FLAGS) ^ b);
    let w = |o: u32, v: u32| m.put(a + o, v);
    let lane_word = m.get(a + A_LANES);
    let leg = m.get(a + A_LEGS + 8);
    let lflags = m.get(lead + A_FLAGS);
    wake(&|| w(A_V, 1), Some(&|| w(A_V, 0)), Cell::WMoving);
    wake(
        &|| w(A_TGT, 0x8000_0000),
        Some(&|| w(A_TGT, 0)),
        Cell::WMoving,
    );
    wake(&|| flag(1 << 5), Some(&|| flag(1 << 5)), Cell::W4);
    wake(&|| flag(1 << 11), None, Cell::W4);
    wake(&|| flag(4), Some(&|| flag(4)), Cell::W4);
    wake(
        &|| w(A_DRAIN, 1.0f32.to_bits()),
        Some(&|| w(A_DRAIN, 0)),
        Cell::W9,
    );
    wake(
        &|| w(A_PATH_END, m.get(a + A_PATH_BEGIN)),
        Some(&|| w(A_PATH_END, m.get(a + A_PATH_BEGIN) + 0x18)),
        Cell::W9,
    );
    wake(
        &|| w(A_LEGS + 8, leg ^ 1),
        Some(&|| w(A_LEGS + 8, leg)),
        Cell::W10,
    );
    wake(
        &|| w(A_LANES, lane_word ^ 0x0100_0000),
        Some(&|| w(A_LANES, lane_word)),
        Cell::W10,
    );
    wake(&|| w(A_GAP, 7), None, Cell::WChanged);
    wake(
        &|| m.put(lead + A_FLAGS, lflags | 1 << 18),
        Some(&|| m.put(lead + A_FLAGS, lflags)),
        Cell::W3,
    );
    // W8: bit 14 clear with a try eligible (the gate; the lane pass of
    // the piece cleared the left-try mark, which the snapshot masks).
    m.put8(a + A_TRY, TRY_GATE);
    wake(&|| flag(BIT14), Some(&|| flag(BIT14)), Cell::W8);
    // W7: h.
    wake(
        &|| m.putf(VEH + V_H, 0.0112),
        Some(&|| m.putf(VEH + V_H, 0.011)),
        Cell::W7,
    );
    // W2: the slot moved (the leader crept), empty, or not +0x1c0.
    let slot_pos = |p: f32| {
        assert!(st.begin_piece(true));
        set_slot(p, lead, 9);
        a_frame(&m, e);
        unsafe { follow(&m, &rp, recs, &cells, st.now(), VEH, VEH + V_MAP, a, S_A) }
    };
    assert_eq!(slot_pos(83.0001), H4Act::Run);
    one(cells.take(), Cell::W2);
    assert!(st.begin_piece(true));
    set_slot(83.0, 0, u32::MAX);
    a_frame(&m, e);
    assert_eq!(
        unsafe { follow(&m, &rp, recs, &cells, st.now(), VEH, VEH + V_MAP, a, S_A) },
        H4Act::Run
    );
    one(cells.take(), Cell::W2);
    m.put(a + A_LEADER, 5);
    let (x, c) = h4(true);
    assert_eq!(x, H4Act::Run);
    one(c, Cell::W2);
    m.put(a + A_LEADER, 9);
    let _ = h4(true);
    // W10 identity: another agent pointer or another trip stamp.
    let _ = h4(true);
    m.put(rec(t) + REC_STAMP, 1);
    let (x, c) = h4(true);
    assert_eq!(x, H4Act::Run);
    one(c, Cell::W10);
    // No snapshot of the previous sub-step: a new frame's piece 2 after
    // piece 1 is fine, but a skipped piece is not.
    st.end_frame();
    st.begin_frame(VEH, true);
    let (_, c) = h4(true);
    one(c, Cell::H4First);
    assert!(st.begin_piece(true));
    let (x, c) = h4(true);
    assert_eq!(x, H4Act::Run);
    one(c, Cell::WNoSnap);
    // Verify and `c` never skip, but mark the would-sleep.
    let _ = h4(true);
    for mode in [SLEEP_VERIFY, SLEEP_C] {
        st.mode.store(mode, Ordering::Relaxed);
        let (x, c) = h4(true);
        assert_eq!(x, H4Act::Run);
        one(c, Cell::H4Asleep);
        assert_eq!(c[Cell::RReserve as usize], 0);
        assert_eq!(recs.get(t).unwrap().get(R_SLEPT_A), st.now().serial);
    }
    // The frame checks: a lookup argument that is not entry + 0x10, a
    // record that is not base + t·0x5c, another vehicle, inactive.
    assert!(st.begin_piece(true));
    a_frame(&m, e);
    m.put(S_A + 4, e);
    unsafe { follow(&m, &rp, recs, &cells, st.now(), VEH, VEH + V_MAP, a, S_A) };
    one(cells.take(), Cell::H4Frame);
    a_frame(&m, e);
    m.put(S_A + S_REC, rec(t) + 4);
    unsafe { follow(&m, &rp, recs, &cells, st.now(), VEH, VEH + V_MAP, a, S_A) };
    one(cells.take(), Cell::H4Frame);
    a_frame(&m, e);
    unsafe {
        follow(
            &m,
            &rp,
            recs,
            &cells,
            st.now(),
            VEH + 4,
            VEH + V_MAP,
            a,
            S_A,
        )
    };
    one(cells.take(), Cell::H4Other);
    st.end_frame();
    let x = unsafe { follow(&m, &rp, recs, &cells, st.now(), VEH, VEH + V_MAP, a, S_A) };
    assert_eq!(x, H4Act::Run);
    assert!(
        cells.take().iter().all(|c| *c == 0),
        "inactive: not counted"
    );
}

/// H5: the make-up, the marker and its restore, the C-time checks.
#[test]
fn h5_makes_up_marks_and_restores() {
    let recs = &RECS_INT;
    let cells = Cells::new();
    let st = PieceState::new();
    st.mode.store(SLEEP_C, Ordering::Relaxed);
    recs.clear();
    let m = world(&cars());
    st.begin_frame(VEH, true);
    for _ in 0..3 {
        assert!(st.begin_piece(true));
        piece(&m, Some((recs, &cells, &st)), 0);
    }
    let _ = cells.take();
    // Piece 4 by hand: car 13 (entry 4) is asleep.
    assert!(st.begin_piece(true));
    let now = st.now();
    let (e, t) = (entry(4), 13);
    let a = agent(t);
    recs.get(t).unwrap().set(R_SLEPT_A, now.serial);
    let before = (
        m.get(rec(t) + REC_T58),
        m.get(a + A_T180),
        m.get(a + A_T184),
    );
    let pre = unsafe { integrate_pre(&m, recs, &cells, now, VEH, VEH, VEC) };
    assert!(pre.marked >= 1);
    assert_eq!(m.get(e + E_NEXT), MARKER);
    let h = m.get(VEH + V_H);
    let want = make_up(h, m.get(rec(t) + REC_LIMIT), before.0, before.1, before.2).unwrap();
    assert_eq!(
        (
            m.get(rec(t) + REC_T58),
            m.get(a + A_T180),
            m.get(a + A_T184)
        ),
        want
    );
    assert_eq!(recs.get(t).unwrap().get(R_SLEPT_C), now.serial);
    // The integrator skips the marked entry (`+0 != +4`); the restore puts
    // `+4 = +0` back; the word round-trips.
    v_integrate(&m);
    assert_eq!(IntPre::of(pre.word()), pre);
    unsafe { integrate_post(&m, recs, &cells, now, VEH, VEC, pre) };
    assert_eq!(m.get(e + E_NEXT), m.get(e + E_POS));
    let c = cells.take();
    assert_eq!(c[Cell::Restored as usize], pre.marked);
    assert_eq!(c[Cell::MarkerLost as usize], 0);
    // The C-time checks, one by one, on a fresh piece.
    let check = |poke: &dyn Fn(), undo: &dyn Fn(), want: Cell| {
        assert!(st.begin_piece(true));
        let now = st.now();
        recs.get(t).unwrap().set(R_SLEPT_A, now.serial);
        poke();
        let pre = unsafe { integrate_pre(&m, recs, &cells, now, VEH, VEH, VEC) };
        assert_ne!(m.get(e + E_NEXT), MARKER, "{want:?}");
        assert_eq!(cells.take()[want as usize], 1, "{want:?}");
        undo();
        if pre.word() != 0 {
            unsafe { integrate_post(&m, recs, &cells, now, VEH, VEC, pre) };
            let _ = cells.take();
        }
    };
    let buckets = m.get(VEH + V_COUNT);
    check(
        &|| m.put(VEH + V_COUNT, buckets + 1),
        &|| m.put(VEH + V_COUNT, buckets),
        Cell::CIdentity,
    );
    let stamp = m.get(rec(t) + REC_STAMP);
    check(
        &|| m.put(rec(t) + REC_STAMP, 7),
        &|| m.put(rec(t) + REC_STAMP, stamp),
        Cell::CIdentity,
    );
    check(&|| m.put(a + A_V, 1), &|| m.put(a + A_V, 0), Cell::CPre);
    check(
        &|| m.put(a + A_BRAKE, 1),
        &|| m.put(a + A_BRAKE, 0),
        Cell::CPre,
    );
    let f = m.get(a + A_FLAGS);
    check(
        &|| m.put(a + A_FLAGS, f | 1 << 22),
        &|| m.put(a + A_FLAGS, f),
        Cell::CPre,
    );
    check(
        &|| m.put(a + A_FLAGS, f | 1 << 17),
        &|| m.put(a + A_FLAGS, f),
        Cell::CPre,
    );
    let p0 = m.get(e + E_POS);
    check(
        &|| m.put(e + E_NEXT, p0 ^ 1),
        &|| m.put(e + E_NEXT, p0),
        Cell::CPre,
    );
    let t180 = m.get(a + A_T180);
    check(
        &|| m.put(a + A_T180, 0),
        &|| m.put(a + A_T180, t180),
        Cell::W5,
    );
    let lim = m.get(rec(t) + REC_LIMIT);
    check(
        &|| m.put(rec(t) + REC_LIMIT, 0),
        &|| m.put(rec(t) + REC_LIMIT, lim),
        Cell::W6,
    );
    // A bad vector: nothing made up.
    assert!(st.begin_piece(true));
    let now = st.now();
    recs.get(t).unwrap().set(R_SLEPT_A, now.serial);
    let end = m.get(VEC + 4);
    m.put(VEC + 4, end - 3);
    let pre = unsafe { integrate_pre(&m, recs, &cells, now, VEH, VEH, VEC) };
    assert_eq!(pre, IntPre::default());
    assert_eq!(cells.take()[Cell::IntShape as usize], 1);
    m.put(VEC + 4, end);
    // Another vehicle: nothing.
    let pre = unsafe { integrate_pre(&m, recs, &cells, now, VEH, VEH + 8, VEC) };
    assert_eq!(pre, IntPre::default());
    assert_eq!(cells.take()[Cell::IntOther as usize], 1);
    // A lost marker is counted (a vector that shrank under the call).
    let pre = unsafe { integrate_pre(&m, recs, &cells, now, VEH, VEH, VEC) };
    assert!(pre.marked >= 1);
    m.put(VEC + 4, m.get(VEC));
    unsafe { integrate_post(&m, recs, &cells, now, VEH, VEC, pre) };
    assert_eq!(cells.take()[Cell::MarkerLost as usize], pre.marked);
}

/// The pre-pass hooks: the grant at H1a, H1b / H2 after it, H3 and its
/// leader check; the identity checks.
#[test]
fn the_prepass_grant() {
    let recs = &RECS_PREPASS;
    let cells = Cells::new();
    let st = PieceState::new();
    st.mode
        .store(SLEEP_C | SLEEP_A | SLEEP_PRE, Ordering::Relaxed);
    recs.clear();
    let m = world(&cars());
    st.begin_frame(VEH, true);
    for _ in 0..4 {
        assert!(st.begin_piece(true));
        piece(&m, Some((recs, &cells, &st)), 0);
    }
    let _ = cells.take();
    let (e, t) = (entry(4), 13);
    let a = agent(t);
    assert!(st.begin_piece(true));
    let now = st.now();
    let r = recs.get(t).unwrap();
    assert_eq!(r.get(R_SLEPT_A), now.serial - 1);
    assert_eq!(r.get(R_SLEPT_C), now.serial - 1);
    let h1b = |e| unsafe {
        granted(
            &m,
            recs,
            &cells,
            now,
            VEH,
            VEH,
            e,
            Cell::H1bCalls,
            Cell::H1bSkip,
        )
    };
    let h3 = || {
        m.put(S_LANE + 4, e + E_TIDX);
        m.put(S_LANE + S3_ENTRY, e);
        unsafe { lane(&m, recs, &cells, now, VEH, VEH + V_MAP, a, S_LANE) }
    };
    // No grant yet: H1b / H2 / H3 run.
    assert!(!h1b(e));
    assert!(!h3());
    assert_eq!(cells.take()[Cell::H3Not as usize], 1);
    // The identity at H1a: a moved node, the stamp, h, the drain.
    let hd = m.get(BUCKETS + 4 * (t % NBUCKETS));
    m.put(BUCKETS + 4 * (t % NBUCKETS), 0);
    assert!(!unsafe { horizon(&m, recs, &cells, now, VEH, VEH, e) });
    assert_eq!(cells.take()[Cell::H1aIdentity as usize], 1);
    m.put(BUCKETS + 4 * (t % NBUCKETS), hd);
    m.putf(VEH + V_H, 0.5);
    assert!(!unsafe { horizon(&m, recs, &cells, now, VEH, VEH, e) });
    assert_eq!(cells.take()[Cell::H1aW7 as usize], 1);
    m.putf(VEH + V_H, 0.011);
    m.putf(a + A_DRAIN, 1.0);
    assert!(!unsafe { horizon(&m, recs, &cells, now, VEH, VEH, e) });
    assert_eq!(cells.take()[Cell::H1aW9 as usize], 1);
    m.putf(a + A_DRAIN, 0.0);
    // Granted: H1a, H1b, H2 return at once for this entry only.
    assert!(unsafe { horizon(&m, recs, &cells, now, VEH, VEH, e) });
    assert!(h1b(e));
    assert!(!h1b(entry(3)), "another entry");
    // H3: the leader's bits 1 / 18 decide.
    let lead = agent(m.get(a + A_LEADER));
    let lf = m.get(lead + A_FLAGS);
    m.put(lead + A_FLAGS, lf | 2);
    assert!(!h3());
    assert_eq!(cells.take()[Cell::H3Leader as usize], 1);
    m.put(lead + A_FLAGS, lf);
    m.put8(a + A_TRY, m.get8(a + A_TRY) | TRY_LEFT);
    assert!(h3());
    assert_eq!(
        m.get8(a + A_TRY) & TRY_LEFT,
        0,
        "the lane pass's first write"
    );
    // H3's frame check.
    m.put(S_LANE + 4, e);
    assert!(!unsafe { lane(&m, recs, &cells, now, VEH, VEH + V_MAP, a, S_LANE) });
    assert_eq!(cells.take()[Cell::H3Frame as usize], 1);
    // Piece 1 and inactive: nothing.
    st.end_frame();
    st.begin_frame(VEH, true);
    assert!(st.begin_piece(true));
    assert!(!unsafe { horizon(&m, recs, &cells, st.now(), VEH, VEH, e) });
    assert!(cells.take().iter().all(|c| *c == 0));
}

// ---------------------------------------------------------------------------
// Lines.

#[test]
fn the_lines_fit() {
    let mut s = Snapshot::default();
    for (i, c) in s.cells.iter_mut().enumerate() {
        *c = i as u64 + 1;
    }
    s.frames = 7;
    s.pieces = 42;
    let l = Line(&s, SLEEP_C | SLEEP_A).to_string();
    assert!(l.starts_with("mode c,a; frames 7 pieces 42; car-following (H4): piece 1 1, later 2, asleep 3 (150.0 % of later)"), "{l}");
    assert!(l.ends_with("markers restored 32, lost 33"), "{l}");
    let p = PrepassLine(&s, SLEEP_VERIFY).to_string();
    assert!(
        p.starts_with(
            "mode verify; granted calls run (verify); horizon writer (H1a): calls 34, granted 35"
        ),
        "{p}"
    );
    let v = VerifyLine(&s).to_string();
    assert!(v.contains("flag xor bits 0:"), "{v}");
    let z = VerifyLine(&Snapshot::default()).to_string();
    assert!(
        z.starts_with("misses 0 (must be 0)") && z.ends_with("flag xor bits none"),
        "{z}"
    );
    let big = Snapshot {
        frames: u64::MAX,
        pieces: u64::MAX,
        cells: [u64::MAX; CELLS],
    };
    for m in [SLEEP_VERIFY, SLEEP_C, SLEEP_C | SLEEP_A | SLEEP_PRE] {
        let a = format!(
            "car_step sleep hour (game min 1439 -> 1499): {}",
            Line(&big, m)
        );
        let b = format!(
            "car_step sleep pre-pass hour (game min 1439 -> 1499): {}",
            PrepassLine(&big, m)
        );
        let c = format!(
            "car_step sleep verify hour (game min 1439 -> 1499): {}",
            VerifyLine(&big)
        );
        for x in [a, b, c] {
            assert!(x.len() < 1_950, "{} bytes: {x}", x.len());
        }
    }
    let sites = " H5 #12 0x736381->0x7339e0 integrator ret 0x10; H4 car-following lookup 0x7353f6->0x728e30 ret 0x4; H1a horizon writer 0x735ecc->0x72e2c0 ret 0xc; H1b intents 0x735ed6->0x72b690 ret 0xc; H2 stop-line walk 0x73602b->0x72fbc0 ret 0xc; H3 lane-pass lookup 0x734c4a->0x728e30 ret 0x4; resume H4 0x735ce1, H3 0x734e35; replays 0x720f60 (signal demand), 0x7250f0 (reservation test)";
    for m in [
        SLEEP_VERIFY,
        SLEEP_C,
        SLEEP_C | SLEEP_A,
        SLEEP_C | SLEEP_A | SLEEP_PRE,
    ] {
        let x = format!("car_step sleep: {}", InstallLine(m, sites));
        assert!(x.len() < 1_950, "{} bytes", x.len());
        assert!(x.contains(&format!("{}", ModeName(m))));
    }
    // The totals fold and subtract.
    let st = Stats::new();
    let mut c = [0u32; CELLS];
    c[Cell::H4Asleep as usize] = 5;
    st.record_frame(6, &c);
    st.record_frame(0, &c);
    let a = st.snapshot();
    assert_eq!((a.frames, a.pieces, a.get(Cell::H4Asleep)), (1, 6, 10));
    let d = a.since(&Snapshot::default());
    assert_eq!(d, a);
    st.reset();
    assert_eq!(st.snapshot(), Snapshot::default());
}
