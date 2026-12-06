use std::collections::HashMap;

use super::*;

/// A word memory (absent words read 0).
#[derive(Default)]
struct Words(HashMap<u32, u32>);

impl Words {
    fn set(&mut self, a: u32, v: u32) {
        self.0.insert(a, v);
    }
    fn rd(&self) -> impl Fn(u32) -> u32 + '_ {
        |a| self.0.get(&a).copied().unwrap_or(0)
    }
}

const VEH: u32 = 0x0100_0000;
const BUCKETS: u32 = 0x0200_0000;
const NODES: u32 = 0x0300_0000;

/// A map of `count` buckets holding `keys` (node `i` at `NODES + 0x200·i`,
/// agent at node + 4, chained at the head of its bucket).
fn map(w: &mut Words, count: u32, keys: &[u32]) {
    w.set(VEH + f::VEH_MAP + f::MAP_BUCKETS, BUCKETS);
    w.set(VEH + f::VEH_MAP + f::MAP_COUNT, count);
    w.set(BUCKETS + 4 * count, u32::MAX);
    for (i, &k) in (0u32..).zip(keys) {
        let node = NODES + 0x200 * i;
        let slot = BUCKETS + 4 * (k % count);
        let head = w.rd()(slot);
        w.set(node + f::NODE_KEY, k);
        w.set(node + f::NODE_NEXT, head);
        w.set(slot, node);
    }
}

#[test]
fn the_pure_find_walks_the_chain_and_fails_closed() {
    let mut w = Words::default();
    map(&mut w, 4, &[1, 5, 9, 2]);
    // Bucket 1 holds 9 -> 5 -> 1 (head inserted last).
    let rd = w.rd();
    assert_eq!(find_agent(&rd, VEH, 1), Ok(NODES + 4));
    assert_eq!(find_agent(&rd, VEH, 5), Ok(NODES + 0x200 + 4));
    assert_eq!(find_agent(&rd, VEH, 9), Ok(NODES + 0x400 + 4));
    assert_eq!(find_agent(&rd, VEH, 2), Ok(NODES + 0x600 + 4));
    assert_eq!(find_agent(&rd, VEH, 13), Err(Miss::Absent));
    assert_eq!(find_agent(&rd, VEH, 3), Err(Miss::Absent), "empty bucket");
    drop(rd);
    // A zero count, a bad bucket pointer, a huge count, a bad veh.
    let mut z = Words::default();
    map(&mut z, 4, &[1]);
    z.set(VEH + f::VEH_MAP + f::MAP_COUNT, 0);
    assert_eq!(find_agent(&z.rd(), VEH, 1), Err(Miss::Map));
    z.set(VEH + f::VEH_MAP + f::MAP_COUNT, MAX_BUCKETS + 1);
    assert_eq!(find_agent(&z.rd(), VEH, 1), Err(Miss::Map));
    z.set(VEH + f::VEH_MAP + f::MAP_COUNT, 4);
    z.set(VEH + f::VEH_MAP + f::MAP_BUCKETS, 0x123);
    assert_eq!(find_agent(&z.rd(), VEH, 1), Err(Miss::Map));
    assert_eq!(find_agent(&w.rd(), 0x10, 1), Err(Miss::Map));
    // A bad node on the chain.
    let mut b = Words::default();
    map(&mut b, 4, &[1, 5]);
    b.set(NODES + 0x200 + f::NODE_NEXT, 0x0000_1003);
    assert_eq!(find_agent(&b.rd(), VEH, 1), Err(Miss::Node));
    // A cycle: the chain bound ends it.
    let mut c = Words::default();
    map(&mut c, 4, &[1, 5]);
    c.set(NODES + f::NODE_NEXT, NODES + 0x200);
    assert_eq!(find_agent(&c.rd(), VEH, 9), Err(Miss::Chain));
}

#[test]
fn classify_and_record() {
    let mut w = Words::default();
    map(&mut w, 8, &[9, 10]);
    let agent9 = NODES + 4;
    w.set(agent9 + f::FLAGS, f::BIT_BOX);
    w.set(VEH + f::VEH_G, 3.0f32.to_bits());
    let a = 0x0400_0000u32;
    let e = 0x0500_0000u32;
    w.set(e + f::ENTRY_TI, 77);
    let args = [e, a, 0, 3, 1, a + f::LEADER];
    let helped = |ti: u32| ti == 77;
    let none = |_: u32| false;
    let cls = |w: &Words, g: f32, h: &dyn Fn(u32) -> bool| {
        classify(&w.rd(), VEH, &args, g.to_bits(), &|t| h(t))
    };
    // No leader, a non-finite result.
    assert_eq!(
        classify(&w.rd(), VEH, &args, f::FLT_MAX_BITS, &none),
        Outcome::NoLeader { kind: KIND_LINK }
    );
    assert_eq!(
        cls(&w, f32::NAN, &none),
        Outcome::NonFinite { kind: KIND_LINK }
    );
    // A box leader, clear.
    w.set(a + f::LEADER, 9);
    assert_eq!(
        cls(&w, 5.0, &none),
        Outcome::Found {
            kind: KIND_LINK,
            class: Class::Clear,
            helped: false,
            lead: LEAD_BOX
        }
    );
    // A link leader; a box follower; inside at 0.3 m (bin 0.25..1).
    w.set(a + f::LEADER, 10);
    w.set(a + f::FLAGS, f::BIT_BOX);
    assert_eq!(
        cls(&w, -0.3, &helped),
        Outcome::Found {
            kind: KIND_BOX,
            class: Class::Inside(2),
            helped: true,
            lead: LEAD_LINK
        }
    );
    // Exactly -G is inside (the last bin); just below is an overlap.
    assert_eq!(class_of(-3.0, 3.0), Class::Inside(3));
    assert_eq!(class_of(-3.01, 3.0), Class::Over(0));
    assert_eq!(class_of(-7.0, 3.0), Class::Over(4));
    assert_eq!(class_of(0.0, 3.0), Class::Clear);
    // No index, a key not in the map.
    w.set(a + f::LEADER, u32::MAX);
    assert!(matches!(
        cls(&w, 1.0, &none),
        Outcome::Found {
            lead: LEAD_NO_INDEX,
            ..
        }
    ));
    w.set(a + f::LEADER, 11);
    assert!(matches!(
        cls(&w, 1.0, &none),
        Outcome::Found {
            lead: LEAD_NOT_FOUND,
            ..
        }
    ));
    // Not the site's arguments.
    let mut odd = args;
    odd[f::ARG_OUT] = a;
    assert_eq!(classify(&w.rd(), VEH, &odd, 0, &none), Outcome::Bad);
    odd = args;
    odd[f::ARG_FOLLOWER] = 0x10;
    assert_eq!(classify(&w.rd(), VEH, &odd, 0, &none), Outcome::Bad);

    // Record: every cell of one call.
    let c = LookCells::new();
    record(
        &c,
        &Outcome::Found {
            kind: KIND_BOX,
            class: Class::Over(3),
            helped: true,
            lead: LEAD_BOX,
        },
    );
    let t = c.take();
    let want = [
        cell(KIND_BOX, B_CALLS),
        cell(KIND_BOX, B_FOUND),
        cell(KIND_BOX, B_OVER + 3),
        cell(KIND_BOX, B_H_FOUND),
        cell(KIND_BOX, B_H_OVER + 3),
        cell(KIND_BOX, B_LEAD + 3 * LEAD_BOX),
        cell(KIND_BOX, B_LEAD + 3 * LEAD_BOX + 2),
    ];
    for (i, v) in t.iter().enumerate() {
        assert_eq!(*v, u32::from(want.contains(&i)), "cell {i}");
    }
    record(&c, &Outcome::Bad);
    record(&c, &Outcome::NoLeader { kind: KIND_LINK });
    let t = c.take();
    assert_eq!(t[C_BAD], 1);
    assert_eq!(t[cell(KIND_LINK, B_NONE)], 1);
    assert_eq!(t[cell(KIND_LINK, B_CALLS)], 1);
    assert_eq!(t.iter().sum::<u32>(), 3);
}

#[test]
fn parse_and_rejection() {
    let env = |v: Option<&str>| {
        let v = v.map(str::to_owned);
        LookaheadConfig::from_env(move |k| (k == LOOKAHEAD_PROBE_ENV).then(|| v.clone()).flatten())
    };
    assert_eq!(env(None), Ok(LookaheadConfig::OFF));
    assert_eq!(env(Some("0")), Ok(LookaheadConfig::OFF));
    assert_eq!(env(Some(" 1 ")), Ok(LookaheadConfig { requested: true }));
    assert_eq!(
        env(Some("yes")).unwrap_err().to_string(),
        "SC13_LOOKAHEAD_PROBE=\"yes\": expected 0 or 1"
    );
}

#[test]
fn scope_folds_and_lines_are_bounded() {
    let st = LookState::new();
    let id = FastIdent::new();
    let cl = LookCells::new();
    let ss = LookStats::new();
    let sc = LookScope {
        state: &st,
        ident: &id,
        cells: &cl,
        stats: &ss,
    };
    const CAR: u32 = 0x54AB_DF8C;
    id.bind(CAR);
    sc.arm();
    sc.observe(0x0700_0000, CAR, 5);
    assert!(sc.begin(0x0700_0000, 5, false));
    assert_eq!(st.active.load(Ordering::Relaxed), 1);
    cl.bump(C_CALLS);
    record(&cl, &Outcome::NoLeader { kind: KIND_BOX });
    sc.end(true);
    assert_eq!(st.active.load(Ordering::Relaxed), 0);
    let s = ss.snapshot();
    assert_eq!((s.frames, s.get(C_CALLS)), (1, 1));
    assert_eq!(s.get(cell(KIND_BOX, B_NONE)), 1);
    assert!(!sc.begin(0x0700_1000, 5, false), "another object");
    sc.disarm();
    assert!(!sc.begin(0x0700_0000, 5, false), "disarmed");
    let main = MainLine(&s).to_string();
    assert!(
        main.starts_with(
            "1 cartraffic frames; calls of 0x735547 1 (link follower 0, box follower 1"
        )
    );
    let k = KindLine(&s, KIND_BOX).to_string();
    assert!(k.starts_with("calls 1, no leader (FLT_MAX) 1, non-finite 0; leader 0: g >= 0 0, inside the standstill gap (-G <= g < 0) 0 [0..0.05 0"));
    // Bounded at the largest values (the live logger's line buffer).
    let big = LookSnapshot::all(u64::MAX);
    for line in [
        MainLine(&big).to_string(),
        KindLine(&big, KIND_LINK).to_string(),
        KindLine(&big, KIND_BOX).to_string(),
        InstallLine.to_string(),
    ] {
        assert!(line.len() < 1900, "{} bytes: {line}", line.len());
    }
}
