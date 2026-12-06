//! Host tests of the portable memo logic (each test owns its statics).

use super::*;

/// A fake EASTL agent map with the verified layout: a bucket array of
/// `count + 1` words at `buckets` (the last one the sentinel), chains of
/// `(key, node)`, `bucket = key % count`.
struct FakeMap {
    map: u32,
    buckets: u32,
    chains: Vec<Vec<(u32, u32)>>,
}

impl FakeMap {
    fn new(map: u32, buckets: u32, count: u32) -> Self {
        Self {
            map,
            buckets,
            chains: vec![Vec::new(); count as usize],
        }
    }

    fn count(&self) -> u32 {
        self.chains.len() as u32
    }

    fn insert(&mut self, key: u32, node: u32) {
        let n = self.count();
        self.chains[(key % n) as usize].insert(0, (key, node));
    }

    fn erase(&mut self, key: u32) {
        let n = self.count();
        self.chains[(key % n) as usize].retain(|(k, _)| *k != key);
    }

    /// The find `0x7232d0` as listed: `{node, &buckets[h]}` or
    /// `{0xFFFFFFFF, &buckets[count]}`.
    fn find(&self, key: u32) -> (u32, u32) {
        let n = self.count();
        let h = key % n;
        match self.chains[h as usize].iter().find(|(k, _)| *k == key) {
            Some((_, node)) => (*node, self.buckets + 4 * h),
            None => (AGENT_FACTS.sentinel, self.buckets + 4 * n),
        }
    }

    /// Rehash: a new bucket array and count; nodes keep their addresses.
    fn rehash(&mut self, buckets: u32, count: u32) {
        let all: Vec<(u32, u32)> = self.chains.drain(..).flatten().collect();
        self.buckets = buckets;
        self.chains = vec![Vec::new(); count as usize];
        for (k, n) in all {
            self.insert(k, n);
        }
    }
}

/// One lookup through the memo's slow-path bookkeeping (what `find_slow`
/// does around the original).
fn slow_find(m: &AgentMemo, map: &FakeMap, key: u32) -> (u32, u32) {
    let b = m.before_call(key, map.buckets, map.count());
    let got = map.find(key);
    m.after_find(&b, map.map, key, map.buckets, map.count(), got, true);
    got
}

/// What the `on` front ends answer: the probe, else the slow path.
fn on_find(m: &AgentMemo, map: &FakeMap, key: u32) -> (u32, u32) {
    match m.probe(key, map.buckets, map.count()) {
        Some(c) => {
            m.bump(AgentCell::FindHit);
            c
        }
        None => slow_find(m, map, key),
    }
}

#[test]
fn modes_parse_and_reject() {
    assert_eq!(FastMode::parse("verify"), Some(FastMode::Verify));
    assert_eq!(FastMode::parse(" ON "), Some(FastMode::On));
    assert_eq!(FastMode::parse("Off"), Some(FastMode::Off));
    for bad in ["", "1", "0", "yes", "verify,on", "o n", "onn"] {
        assert_eq!(FastMode::parse(bad), None, "{bad:?}");
    }
    let env = |pairs: &'static [(&'static str, &'static str)]| {
        move |k: &str| {
            pairs
                .iter()
                .find(|(n, _)| *n == k)
                .map(|(_, v)| (*v).to_string())
        }
    };
    let c = FastStepConfig::from_env(env(&[])).unwrap();
    assert_eq!(c, FastStepConfig::default());
    assert!(!c.requested() && !c.answers_from_memo());
    let c = FastStepConfig::from_env(env(&[(FAST_AGENT_LOOKUP_ENV, "verify")])).unwrap();
    assert_eq!((c.agent, c.curve), (FastMode::Verify, FastMode::Off));
    assert!(
        c.requested() && !c.answers_from_memo(),
        "verify keeps vanilla"
    );
    let c = FastStepConfig::from_env(env(&[(FAST_CURVE_TABLE_ENV, "on")])).unwrap();
    assert!(c.answers_from_memo());
    assert_eq!(
        c.curve_index,
        CurveIndex::ContentBig,
        "content_big by default (§36.24)"
    );
    assert_eq!(
        c.to_string(),
        "agent lookup off, curve table on (index content_big)"
    );
    let c = FastStepConfig::from_env(env(&[
        (FAST_CURVE_TABLE_ENV, "on"),
        (FAST_CURVE_INDEX_ENV, "CONTENT_BIG"),
    ]))
    .unwrap();
    assert_eq!(c.curve_index, CurveIndex::ContentBig);
    // §36.22: the curve index, only with the curve memo.
    let c = FastStepConfig::from_env(env(&[
        (FAST_CURVE_TABLE_ENV, "verify"),
        (FAST_CURVE_INDEX_ENV, " Content "),
    ]))
    .unwrap();
    assert_eq!(
        (c.curve, c.curve_index),
        (FastMode::Verify, CurveIndex::Content)
    );
    assert_eq!(
        c.to_string(),
        "agent lookup off, curve table verify (index content)"
    );
    let c = FastStepConfig::from_env(env(&[
        (FAST_CURVE_TABLE_ENV, "on"),
        (FAST_CURVE_INDEX_ENV, "dest"),
    ]))
    .unwrap();
    assert_eq!(c.curve_index, CurveIndex::Dest);
    let e = FastStepConfig::from_env(env(&[
        (FAST_CURVE_TABLE_ENV, "on"),
        (FAST_CURVE_INDEX_ENV, "address"),
    ]))
    .unwrap_err();
    assert_eq!(
        e.to_string(),
        "SC13_FAST_CURVE_INDEX=\"address\": expected content_big, content or dest"
    );
    let alone: [&[(&str, &str)]; 2] = [
        &[(FAST_CURVE_INDEX_ENV, "content")],
        &[
            (FAST_CURVE_INDEX_ENV, "content"),
            (FAST_CURVE_TABLE_ENV, "off"),
        ],
    ];
    for pairs in alone {
        let e = FastStepConfig::from_env(env(pairs)).unwrap_err();
        assert_eq!(e.var, FAST_CURVE_INDEX_ENV);
        assert_eq!(
            e.to_string(),
            "SC13_FAST_CURVE_INDEX=\"content\": valid only with SC13_FAST_CURVE_TABLE=verify or on"
        );
    }
    let e = FastStepConfig::from_env(env(&[
        (FAST_AGENT_LOOKUP_ENV, "on"),
        (FAST_CURVE_INDEX_ENV, "dest"),
    ]))
    .unwrap_err();
    assert_eq!(e.var, FAST_CURVE_INDEX_ENV, "the agent memo is not enough");
    for (w, i) in [
        (0, CurveIndex::Dest),
        (1, CurveIndex::Content),
        (2, CurveIndex::ContentBig),
    ] {
        assert_eq!(CurveIndex::from_word(w), i);
        assert_eq!(i as u32, w);
    }
    assert_eq!(CurveIndex::from_word(3), CurveIndex::Dest, "unknown");
    assert_eq!(CurveIndex::Dest.geometry(), (4096, 4));
    assert_eq!(CurveIndex::Content.geometry(), (1024, 2));
    assert_eq!(CurveIndex::ContentBig.geometry(), (8192, 4));
    assert_eq!(CurveIndex::default(), CurveIndex::ContentBig);
    assert!(CurveIndex::ContentBig.hit_path() && CurveIndex::Dest.hit_path());
    assert!(!CurveIndex::Content.hit_path());
    assert_eq!(
        CurveGeometry(CurveIndex::ContentBig).to_string(),
        "index content_big: 8192 sets x 4 ways by input bytes"
    );
    assert_eq!(
        CurveGeometry(CurveIndex::Dest).to_string(),
        "index dest: 4096 sets x 4 ways by outTbl address"
    );
    assert_eq!(
        CurveGeometry(CurveIndex::Content).to_string(),
        "index content: 1024 sets x 2 ways by input bytes"
    );
    let e = FastStepConfig::from_env(env(&[(FAST_CURVE_TABLE_ENV, "1")])).unwrap_err();
    assert_eq!(e.var, FAST_CURVE_TABLE_ENV);
    assert_eq!(
        e.to_string(),
        "SC13_FAST_CURVE_TABLE=\"1\": expected verify or on (off or unset = not installed)"
    );
    let e = FastStepConfig::from_env(env(&[
        (FAST_AGENT_LOOKUP_ENV, "fast"),
        (FAST_CURVE_TABLE_ENV, "on"),
    ]))
    .unwrap_err();
    assert_eq!(e.var, FAST_AGENT_LOOKUP_ENV);
    for (w, m) in [(0, FastMode::Off), (1, FastMode::On), (2, FastMode::Verify)] {
        assert_eq!(FastMode::from_word(w), m);
        assert_eq!(m as u32, w);
    }
    assert_eq!(FastMode::from_word(7), FastMode::Off);
}

#[test]
fn found_test_follows_the_listing() {
    let f = AGENT_FACTS;
    let (b, n) = (0x0100_0000, 409);
    assert!(f.is_found(0x0200_0000, b + 4 * (9910 % n), 9910, b, n));
    // A miss: `{buckets[count], &buckets[count]}`.
    assert!(!f.is_found(0xFFFF_FFFF, b + 4 * n, 9910, b, n));
    // The sentinel alone, or the end bucket alone, is not found either.
    assert!(!f.is_found(0xFFFF_FFFF, b + 4 * (9910 % n), 9910, b, n));
    assert!(!f.is_found(0x0200_0000, b + 4 * n, 9910, b, n));
    assert!(!f.is_found(0, b, 0, b, n));
    assert!(!f.is_found(0x0200_0000, b, 0, b, 0), "count 0");
    assert_eq!(
        (f.map_offset, f.buckets_offset, f.count_offset),
        (0x1d0, 4, 8)
    );
    assert_eq!((f.find_stack_bytes, f.index_stack_bytes), (8, 4));
    assert!(!f.flush_each_frame);
}

#[test]
fn table_hits_misses_and_never_caches_not_found() {
    static M: AgentMemo = AgentMemo::new();
    let mut map = FakeMap::new(0x0300_01d0, 0x0100_0000, 409);
    for (k, n) in [
        (17u32, 0x0200_0000u32),
        (426, 0x0200_1000),
        (9910, 0x0200_2000),
    ] {
        map.insert(k, n);
    }
    // Disarmed (generation 0): nothing matches, even a zeroed slot.
    assert_eq!(M.probe(0, map.buckets, map.count()), None);
    M.arm(FastMode::On);
    assert_eq!(M.armed(), FastMode::On);
    // First lookup: miss, stored; second: hit with the same iterator.
    let first = on_find(&M, &map, 17);
    assert_eq!(first, (0x0200_0000, map.buckets + 4 * 17));
    assert_eq!(M.probe(17, map.buckets, map.count()), Some(first));
    assert_eq!(on_find(&M, &map, 17), first);
    // 17 and 426 share bucket 17 (426 % 409): each keeps its own entry.
    let b426 = on_find(&M, &map, 426);
    assert_eq!(b426, (0x0200_1000, map.buckets + 4 * 17));
    assert_eq!(on_find(&M, &map, 426), b426);
    // Not found: the end iterator comes back, and is never cached.
    let miss = on_find(&M, &map, 500);
    assert_eq!(miss, (0xFFFF_FFFF, map.buckets + 4 * 409));
    assert_eq!(M.probe(500, map.buckets, map.count()), None);
    assert_eq!(on_find(&M, &map, 500), miss);
    // Out of range: never cached, counted.
    let mut big = FakeMap::new(map.map, map.buckets, 409);
    big.insert(20_000, 0x0200_3000);
    assert_eq!(slow_find(&M, &big, 20_000).0, 0x0200_3000);
    assert_eq!(M.probe(20_000, big.buckets, big.count()), None);
    let c = M.take_cells();
    let a = |x: AgentCell| c[x as usize];
    assert_eq!(a(AgentCell::FindHit), 2);
    assert_eq!(a(AgentCell::FindMiss), 4);
    assert_eq!(a(AgentCell::FindStored), 2);
    assert_eq!(a(AgentCell::FindNotFound), 2);
    assert_eq!(a(AgentCell::FindRange), 1);
    assert_eq!(a(AgentCell::FindMismatch), 0);
    assert_eq!(a(AgentCell::BucketFlush), 1, "first save of the map words");
    assert!(M.take_cells().iter().all(|v| *v == 0), "taken = zeroed");
}

#[test]
fn rehash_erase_and_clear_invalidate() {
    static M: AgentMemo = AgentMemo::new();
    let mut map = FakeMap::new(0x0300_01d0, 0x0100_0000, 409);
    map.insert(17, 0x0200_0000);
    map.insert(42, 0x0200_1000);
    M.arm(FastMode::On);
    let _ = on_find(&M, &map, 17);
    let _ = on_find(&M, &map, 42);
    // A rehash: new bucket array and count, same nodes. The old entries
    // fail the map-word check; the next lookup flushes and refills.
    map.rehash(0x0110_0000, 821);
    assert_eq!(M.probe(17, map.buckets, map.count()), None);
    let r = on_find(&M, &map, 17);
    assert_eq!(r, (0x0200_0000, 0x0110_0000 + 4 * 17));
    assert_eq!(on_find(&M, &map, 17), r);
    // Same words again but the flush dropped 42's old entry.
    assert_eq!(M.probe(42, map.buckets, map.count()), None);
    let _ = on_find(&M, &map, 42);
    // Erase (main thread, car map): only that key goes.
    map.erase(42);
    M.on_erase(42);
    assert_eq!(M.probe(42, map.buckets, map.count()), None);
    assert!(M.probe(17, map.buckets, map.count()).is_some());
    assert_eq!(on_find(&M, &map, 42).0, AGENT_FACTS.sentinel);
    // Clear with the bucket array kept (slot-4 reset): every entry goes and
    // the saved words are forgotten, so the next lookup re-validates.
    M.on_clear();
    assert_eq!(M.probe(17, map.buckets, map.count()), None);
    assert_eq!(M.buckets.load(Ordering::Relaxed), 0);
    let _ = on_find(&M, &map, 17);
    let c = M.take_cells();
    assert_eq!(
        c[AgentCell::BucketFlush as usize],
        3,
        "first, rehash, after clear"
    );
    assert_eq!(c[AgentCell::EraseCar as usize], 1);
    assert_eq!(c[AgentCell::ClearCar as usize], 1);
}

#[test]
fn a_flush_during_the_original_call_leaves_the_store_invalid() {
    static M: AgentMemo = AgentMemo::new();
    let mut map = FakeMap::new(0x0300_01d0, 0x0100_0000, 409);
    map.insert(5, 0x0200_0000);
    M.arm(FastMode::On);
    let b = M.before_call(5, map.buckets, map.count());
    let got = map.find(5);
    // Another thread's clear bumps the generation meanwhile.
    M.on_foreign(true);
    M.after_find(&b, map.map, 5, map.buckets, map.count(), got, true);
    assert_eq!(M.probe(5, map.buckets, map.count()), None, "born invalid");
    assert_eq!(M.active.load(Ordering::Relaxed), 0);
    assert_eq!(M.poison.load(Ordering::Relaxed), 1);
    // The next cartraffic frame flushes, clears the poison and activates.
    assert_eq!(M.begin_frame(false), FastMode::On);
    assert_eq!(M.poison.load(Ordering::Relaxed), 0);
    let c = M.take_cells();
    assert_eq!(c[AgentCell::ClearForeign as usize], 1);
    assert_eq!(c[AgentCell::PoisonFlush as usize], 1);
}

#[test]
fn verify_counts_mismatches_and_keeps_records() {
    static M: AgentMemo = AgentMemo::new();
    let mut map = FakeMap::new(0x0300_01d0, 0x0100_0000, 409);
    map.insert(7, 0x0200_0000);
    M.arm(FastMode::Verify);
    assert_eq!(slow_find(&M, &map, 7).0, 0x0200_0000);
    assert_eq!(slow_find(&M, &map, 7).0, 0x0200_0000);
    // An unhooked free: the node goes without the erase front end.
    map.erase(7);
    map.insert(7, 0x0200_5000);
    let got = slow_find(&M, &map, 7);
    assert_eq!(got.0, 0x0200_5000, "the original's result");
    assert_eq!(M.probe(7, map.buckets, map.count()).unwrap().0, 0x0200_5000);
    // `eax != out` is counted.
    let b = M.before_call(7, map.buckets, map.count());
    M.after_find(&b, map.map, 7, map.buckets, map.count(), map.find(7), false);
    // `operator[]`: node + 4 against the original's eax.
    let b = M.before_call(7, map.buckets, map.count());
    M.after_index(&b, map.map, 7, 0x0200_5004);
    let b = M.before_call(7, map.buckets, map.count());
    M.after_index(&b, map.map, 7, 0x0200_9004);
    assert_eq!(M.probe(7, map.buckets, map.count()), None, "dropped");
    let b = M.before_call(7, map.buckets, map.count());
    M.after_index(&b, map.map, 7, 0x0200_5004);
    let c = M.take_cells();
    let a = |x: AgentCell| c[x as usize];
    assert_eq!(a(AgentCell::FindHit), 2);
    assert_eq!(a(AgentCell::FindMismatch), 1);
    assert_eq!(a(AgentCell::FindEaxNotOut), 1);
    assert_eq!(
        (
            a(AgentCell::IndexHit),
            a(AgentCell::IndexMismatch),
            a(AgentCell::IndexMiss)
        ),
        (1, 1, 1)
    );
    assert_eq!(
        M.record_at(0),
        Some([
            0,
            0x0300_01d0,
            7,
            0x0200_0000,
            0x0100_0000 + 28,
            0x0200_5000,
            0x0100_0000 + 28
        ])
    );
    assert_eq!(
        M.record_at(1),
        Some([1, 0x0300_01d0, 7, 0x0200_5000, 0, 0x0200_9000, 0])
    );
    assert_eq!(M.record_at(2), None);
    let line = AgentRecordLine(M.record_at(0).unwrap()).to_string();
    assert!(line.starts_with("find map 0x30001d0 key 7: table node 0x2000000"));
}

#[test]
fn frame_scope_identity_and_kill_switch() {
    static A: AgentMemo = AgentMemo::new();
    static C: CurveMemo = CurveMemo::new();
    static I: FastIdent = FastIdent::new();
    static S: FastStats = FastStats::new();
    let s = FrameScope {
        agent: &A,
        curve: &C,
        ident: &I,
        stats: &S,
    };
    const CAR: u32 = 0x54AB_DF8C;
    const THIS: u32 = 0x0300_0000;
    // Nothing armed: nothing recorded, nothing activated.
    assert_eq!(s.observe(THIS, CAR, 11), Observed::Ignored);
    assert!(!s.begin(THIS, 11, false));
    A.arm(FastMode::On);
    C.arm(FastMode::Verify, CurveIndex::Dest);
    // Unbound handler: ignored.
    assert_eq!(s.observe(THIS, CAR, 11), Observed::Ignored);
    I.bind(CAR);
    assert!(!s.begin(THIS, 11, false), "not seen yet");
    assert_eq!(s.observe(THIS, 0, 11), Observed::Ignored, "unknown handler");
    assert_eq!(s.observe(THIS, CAR, 11), Observed::New);
    assert_eq!(I.car_map.load(Ordering::Relaxed), THIS + 0x1d0);
    assert_eq!(I.main_tid.load(Ordering::Relaxed), 11);
    assert_eq!(s.observe(THIS, CAR, 11), Observed::Same);
    // Another thread or another object: no activation.
    assert!(!s.begin(THIS, 12, false));
    assert_eq!(I.tid_changes.load(Ordering::Relaxed), 1);
    assert!(!s.begin(THIS + 8, 11, false));
    // A cartraffic frame: both active in their modes, cleared at the end.
    assert!(s.begin(THIS, 11, false));
    assert_eq!(A.active.load(Ordering::Relaxed), FastMode::On as u32);
    assert_eq!(C.active.load(Ordering::Relaxed), FastMode::Verify as u32);
    A.bump(AgentCell::FindHit);
    C.bump(CurveCell::Miss);
    s.end(true);
    assert_eq!(A.active.load(Ordering::Relaxed), 0);
    assert_eq!(C.active.load(Ordering::Relaxed), 0);
    let snap = S.snapshot(&FpWatch::new());
    assert_eq!(snap.frames, 1);
    assert_eq!(snap.a(AgentCell::FindHit), 1);
    assert_eq!(snap.c(CurveCell::Miss), 1);
    // Tripped: a cartraffic frame, but nothing active.
    assert!(s.begin(THIS, 11, true));
    assert_eq!(A.active.load(Ordering::Relaxed), 0);
    assert_eq!(C.active.load(Ordering::Relaxed), 0);
    s.end(true);
    // Entries persist across frames (flush_each_frame is false).
    let map = FakeMap::new(THIS + 0x1d0, 0x0100_0000, 409);
    let mut map = map;
    map.insert(9, 0x0200_0000);
    assert!(s.begin(THIS, 11, false));
    let _ = on_find(&A, &map, 9);
    s.end(true);
    assert!(s.begin(THIS, 11, false));
    assert!(A.probe(9, map.buckets, map.count()).is_some());
    s.end(true);
    // Another instance at the cartraffic address: dropped and flushed.
    assert_eq!(s.observe(THIS, 0x1111_1111, 11), Observed::Dropped);
    assert_eq!(I.car_map.load(Ordering::Relaxed), 0);
    assert!(A.probe(9, map.buckets, map.count()).is_none());
    assert!(!s.begin(THIS, 11, false));
    // Disarm: off at once, and no further activation.
    assert_eq!(s.observe(THIS, CAR, 11), Observed::New);
    s.disarm();
    assert!(!s.begin(THIS, 11, false));
    assert_eq!(A.active.load(Ordering::Relaxed), 0);
    assert_eq!(C.active.load(Ordering::Relaxed), 0);
    I.unbind();
    assert_eq!(I.car_map.load(Ordering::Relaxed), 0);
}

#[test]
fn generation_wrap_restarts_cleanly() {
    static M: AgentMemo = AgentMemo::new();
    let mut map = FakeMap::new(0x0300_01d0, 0x0100_0000, 409);
    map.insert(3, 0x0200_0000);
    M.arm(FastMode::On);
    let _ = on_find(&M, &map, 3);
    M.epoch.store(GEN_WRAP + 5, Ordering::Relaxed);
    assert_eq!(M.begin_frame(false), FastMode::On);
    assert_eq!(M.epoch.load(Ordering::Relaxed), 1, "cleared and restarted");
    assert_eq!(M.probe(3, map.buckets, map.count()), None);
    assert!(M.table.iter().all(|s| s.epoch.load(Ordering::Relaxed) == 0));
}

fn key(seed: u32) -> [u32; CURVE_IN_WORDS] {
    core::array::from_fn(|i| {
        seed.wrapping_mul(0x9E37_79B9)
            .wrapping_add(i as u32 * 0x0101)
    })
}

fn table(seed: u32) -> [u32; CURVE_OUT_WORDS] {
    core::array::from_fn(|i| seed ^ (0x4000_0000 + i as u32))
}

/// An `outTbl` address: `agent + 0x134` of agent `i` in a block of nodes
/// 0x1e0 bytes apart (agent = node + 4).
fn agent_tbl(i: u32) -> u32 {
    0x2000_0000 + 0x1e0 * i + 4 + 0x134
}

const T1: u32 = 0x2000_0138;

fn hit(c: &CurveMemo, k: &[u32; CURVE_IN_WORDS], out: u32) -> Option<[u32; CURVE_OUT_WORDS]> {
    c.lookup(k, out).map(|h| h.val)
}

fn way(c: &CurveMemo, k: &[u32; CURVE_IN_WORDS], out: u32) -> Option<u32> {
    c.peek(k, out).map(|h| h.way)
}

#[test]
fn curve_hash_overlap_and_byte_equal_hits() {
    // Content hash (§36.19): deterministic, in range, spread over the sets.
    let mut used = std::collections::HashSet::new();
    for s in 0..4096 {
        let set = curve_content_set(&key(s));
        assert!(set < CURVE_CONTENT_SETS);
        assert_eq!(set, curve_content_set(&key(s)));
        used.insert(set);
    }
    assert!(
        used.len() > CURVE_CONTENT_SETS * 9 / 10,
        "{} sets used",
        used.len()
    );
    // One bit flipped anywhere moves the set (almost always).
    let k = key(1);
    let moved = (0..CURVE_IN_WORDS * 32)
        .filter(|b| {
            let mut x = k;
            x[b / 32] ^= 1 << (b % 32);
            curve_content_set(&x) != curve_content_set(&k)
        })
        .count();
    assert!(moved > CURVE_IN_WORDS * 32 * 9 / 10);
    // Destination hash (§36.22): the formula the hit path computes, and
    // agents 0x1e0 bytes apart spread evenly (1,024 consecutive agents in
    // 1,024 sets; 4,096 never more than 2 to a set); an agent's two
    // tables (`+0x134`, `+0x10c`) land in different sets.
    for out in [0x0001_0000, T1, 0x7FFF_FFD8, 0xFFFF_FFFC] {
        let want = ((out >> 2).wrapping_mul(0x9E37_79B1) >> 20) as usize;
        assert_eq!(curve_dest_set(out), want);
        assert!(curve_dest_set(out) < CURVE_SETS);
    }
    let sets: std::collections::HashSet<usize> =
        (0..1024).map(|i| curve_dest_set(agent_tbl(i))).collect();
    assert_eq!(sets.len(), 1024);
    let mut load = vec![0u32; CURVE_SETS];
    for i in 0..4096 {
        load[curve_dest_set(agent_tbl(i))] += 1;
    }
    assert!(load.iter().all(|&n| n <= 2), "max {:?}", load.iter().max());
    assert!((0..4096).all(|i| {
        let agent = 0x2000_0004 + 0x1e0 * i;
        curve_dest_set(agent + 0x134) != curve_dest_set(agent + 0x10c)
    }));
    // Overlap and small pointers pass through.
    assert!(
        !curve_args_unusable(0x1000_0004, 0x1000_0134),
        "agent +4 / +0x134"
    );
    assert!(
        !curve_args_unusable(0x1000_00dc, 0x1000_010c),
        "lane change pair"
    );
    assert!(curve_args_unusable(0x1000_0000, 0x1000_002c), "inside bez");
    assert!(
        curve_args_unusable(0x1000_0030, 0x1000_0010),
        "out ends inside bez"
    );
    assert!(
        !curve_args_unusable(0x1000_0030, 0x0FFF_FFE0),
        "out ends below bez"
    );
    assert!(curve_args_unusable(0x100, 0x1000_0000));
    assert!(curve_args_unusable(0x1000_0000, 0xfff0));
    assert!(!curve_args_unusable(0x1000_0000, 0x1000_0030), "adjacent");
    assert!(
        !curve_args_unusable(0x1000_0028, 0x1000_0000),
        "adjacent below"
    );
    assert!(curve_args_unusable(0x1000_0027, 0x1000_0000));
    // The hit path's wrapping test (`bez - out < 40 || out - bez < 48`)
    // refuses every pair the Rust rule refuses (it may refuse more near
    // the top of the address space; those go to the Rust body).
    let wrap = |b: u32, o: u32| b.wrapping_sub(o) < 40 || o.wrapping_sub(b) < 48;
    for b in (0x1_0000u32..0x1_0200).step_by(4) {
        for o in (0x1_0000u32..0x1_0200).step_by(4) {
            assert_eq!(wrap(b, o), curve_args_unusable(b, o), "{b:#x} {o:#x}");
        }
    }

    static CD: CurveMemo = CurveMemo::new();
    static CC: CurveMemo = CurveMemo::new();
    static CB: CurveMemo = CurveMemo::new();
    for (c, index) in [
        (&CD, CurveIndex::Dest),
        (&CC, CurveIndex::Content),
        (&CB, CurveIndex::ContentBig),
    ] {
        assert_eq!(c.lookup(&k, T1), None, "disarmed");
        c.arm(FastMode::On, index);
        assert_eq!(c.index(), index);
        let _ = c.check_mxcsr(0x1F80);
        assert_eq!(c.lookup(&k, T1), None);
        c.after(&k, T1, None, &table(1), false, false);
        assert_eq!(hit(c, &k, T1), Some(table(1)));
        // One bit differs: not a hit.
        let mut k2 = k;
        k2[11] ^= 1;
        assert_eq!(c.lookup(&k2, T1), None);
        // Sticky exception flags do not matter; a control bit flushes.
        assert!(!c.check_mxcsr(0x1F80 | 0x3F));
        assert_eq!(hit(c, &k, T1), Some(table(1)));
        assert!(c.check_mxcsr(0x9F80), "FTZ set");
        assert_eq!(c.lookup(&k, T1), None);
        let cells = c.take_cells();
        assert_eq!(cells[CurveCell::MxcsrFlush as usize], 1);
        assert_eq!(cells[CurveCell::Miss as usize], 1);
        assert_eq!(cells[CurveCell::Stored as usize], 1);
    }
}

/// §36.19 behaviour, under `content`: two ways by input bytes, the other
/// way the victim, and the `outTbl` address plays no part.
#[test]
fn curve_content_index_reproduces_the_two_way_table() {
    static C: CurveMemo = CurveMemo::new();
    C.arm(FastMode::Verify, CurveIndex::Content);
    let _ = C.check_mxcsr(0x1F80);
    // Three keys of one set.
    let set = curve_content_set(&key(0));
    let same: Vec<u32> = (1..200_000)
        .filter(|s| curve_content_set(&key(*s)) == set)
        .take(2)
        .collect();
    let (a, b, c) = (key(0), key(same[0]), key(same[1]));
    // Each key through its own table address: content ignores it.
    let (ta, tb, tc) = (agent_tbl(1), agent_tbl(2), agent_tbl(3));
    C.after(&a, ta, None, &table(0), false, false);
    C.after(&b, tb, None, &table(1), false, false);
    assert_eq!(hit(&C, &a, ta), Some(table(0)), "both ways kept");
    assert_eq!(hit(&C, &b, tb), Some(table(1)));
    assert_eq!(hit(&C, &a, tc), Some(table(0)), "any destination");
    assert_eq!(hit(&C, &b, ta), Some(table(1)));
    // `b` was used last: `c` replaces `a`.
    C.after(&c, tc, None, &table(2), false, false);
    assert_eq!(hit(&C, &a, ta), None);
    assert_eq!(hit(&C, &b, tb), Some(table(1)));
    assert_eq!(hit(&C, &c, tc), Some(table(2)));
    // Only the first 2,048 slots are used.
    assert!(
        C.slots[CURVE_CONTENT_SETS * CURVE_CONTENT_WAYS..]
            .iter()
            .all(|s| s.epoch.load(Ordering::Relaxed) == 0)
    );
    // Verify: matching hit, then a mismatch (recorded, original stored).
    C.after(&b, tb, C.lookup(&b, tb), &table(1), false, false);
    C.after(&b, tb, C.lookup(&b, tb), &table(9), true, false);
    assert_eq!(hit(&C, &b, tb), Some(table(9)));
    // An input that changed across the call is counted and never stored.
    let d = key(77);
    C.after(&d, ta, None, &table(3), false, true);
    assert_eq!(C.lookup(&d, ta), None);
    let cells = C.take_cells();
    let x = |v: CurveCell| cells[v as usize];
    assert_eq!(x(CurveCell::Evict), 1);
    assert_eq!(x(CurveCell::Hit), 1);
    assert_eq!(x(CurveCell::Mismatch), 1);
    assert_eq!(x(CurveCell::X87Moved), 1);
    assert_eq!(x(CurveCell::InputChanged), 1);
    assert_eq!(x(CurveCell::Stored), 4);
    assert_eq!(
        x(CurveCell::HitWay0) + x(CurveCell::HitWay1),
        1,
        "the verify hit, by way"
    );
    assert_eq!(x(CurveCell::HitWay2) + x(CurveCell::HitWay3), 0);
    let r = C.record_at(0).unwrap();
    assert_eq!(r[..CURVE_IN_WORDS], b);
    assert_eq!(
        r[CURVE_IN_WORDS..CURVE_IN_WORDS + CURVE_OUT_WORDS],
        table(1)
    );
    assert_eq!(r[CURVE_IN_WORDS + CURVE_OUT_WORDS..], table(9));
    assert_eq!(C.record_at(1), None);
    let line = CurveRecordLine(r).to_string();
    assert!(line.starts_with("in ["));
    assert!(line.len() < 400, "{}", line.len());
}

/// §36.22: the same 48 bytes through two `outTbl` addresses are two
/// independent entries, both exact.
#[test]
fn curve_dest_index_keeps_one_entry_per_destination() {
    static C: CurveMemo = CurveMemo::new();
    C.arm(FastMode::On, CurveIndex::Dest);
    let _ = C.check_mxcsr(0x1F80);
    let k = key(5);
    let (t1, t2) = (agent_tbl(10), agent_tbl(11));
    assert_ne!(curve_dest_set(t1), curve_dest_set(t2));
    C.after(&k, t1, None, &table(5), false, false);
    assert_eq!(
        C.lookup(&k, t2),
        None,
        "keyed by content, placed by destination"
    );
    C.after(&k, t2, None, &table(5), false, false);
    assert_eq!(hit(&C, &k, t1), Some(table(5)));
    assert_eq!(hit(&C, &k, t2), Some(table(5)));
    // Replacing one leaves the other: four new curves through `t1`.
    for s in 100..104 {
        C.after(&key(s), t1, None, &table(s), false, false);
    }
    assert_eq!(C.lookup(&k, t1), None, "evicted at t1");
    assert_eq!(hit(&C, &k, t2), Some(table(5)), "kept at t2");
    // The same table address with an agent's other table (lane change):
    // separate sets, separate entries.
    let agent = 0x2000_0004 + 0x1e0 * 12;
    C.after(&k, agent + 0x10c, None, &table(5), false, false);
    assert_eq!(C.lookup(&k, agent + 0x134), None);
    assert_eq!(hit(&C, &k, agent + 0x10c), Some(table(5)));
    // A key equal in 47 bytes is not a hit, in any way.
    let mut k2 = k;
    k2[0] ^= 0x8000_0000;
    assert_eq!(C.lookup(&k2, t2), None);
    let cells = C.take_cells();
    let x = |v: CurveCell| cells[v as usize];
    assert_eq!(x(CurveCell::Stored), 7);
    assert_eq!(x(CurveCell::Evict), 1);
    assert_eq!(x(CurveCell::Miss), 7);
}

/// §36.22: four ways per destination; a fifth curve replaces the oldest;
/// a hit moves the replacement pointer off its way; hits by way.
#[test]
fn curve_dest_index_four_ways_replacement_and_refresh() {
    static C: CurveMemo = CurveMemo::new();
    C.arm(FastMode::On, CurveIndex::Dest);
    let _ = C.check_mxcsr(0x1F80);
    let set = curve_dest_set(T1);
    let ptr = || C.victim[set].load(Ordering::Relaxed);
    let k = |i: u32| key(1000 + i);
    // Four curves of one car fill ways 0..3, oldest first.
    for i in 0..4 {
        assert_eq!(C.lookup(&k(i), T1), None);
        C.after(&k(i), T1, None, &table(i), false, false);
        assert_eq!(ptr(), (i + 1) % 4, "the pointer passes the way written");
    }
    for i in 0..4 {
        assert_eq!(way(&C, &k(i), T1), Some(i));
        assert_eq!(C.peek(&k(i), T1).map(|h| h.val), Some(table(i)));
    }
    assert_eq!(ptr(), 0, "peek leaves the order alone");
    let cells = C.take_cells();
    assert_eq!(cells[CurveCell::Stored as usize], 4);
    assert_eq!(cells[CurveCell::Evict as usize], 0);
    // A fifth curve replaces the oldest (way 0).
    C.after(&k(4), T1, None, &table(4), false, false);
    assert_eq!(way(&C, &k(0), T1), None, "oldest replaced");
    assert_eq!(way(&C, &k(4), T1), Some(0));
    assert_eq!(
        (1..4).map(|i| way(&C, &k(i), T1)).collect::<Vec<_>>(),
        [Some(1), Some(2), Some(3)]
    );
    assert_eq!(ptr(), 1);
    assert_eq!(C.take_cells()[CurveCell::Evict as usize], 1);
    // A hit on the next victim (way 1) moves the pointer off it: the next
    // new curve replaces way 2 instead.
    assert_eq!(hit(&C, &k(1), T1), Some(table(1)));
    assert_eq!(ptr(), 2);
    C.after(&k(5), T1, None, &table(5), false, false);
    assert_eq!(way(&C, &k(1), T1), Some(1), "refreshed, kept");
    assert_eq!(way(&C, &k(2), T1), None, "replaced instead");
    assert_eq!(way(&C, &k(5), T1), Some(2));
    assert_eq!(ptr(), 3);
    // A hit elsewhere leaves the pointer.
    assert_eq!(hit(&C, &k(4), T1), Some(table(4)));
    assert_eq!(ptr(), 3);
    // An `on` hit counted by the body: total and way.
    C.on_hit(3);
    // A `verify` hit through `after` counts its way too.
    C.after(&k(5), T1, C.lookup(&k(5), T1), &table(5), false, false);
    let cells = C.take_cells();
    let x = |v: CurveCell| cells[v as usize];
    assert_eq!(x(CurveCell::Hit), 2);
    assert_eq!(
        (
            x(CurveCell::HitWay0),
            x(CurveCell::HitWay1),
            x(CurveCell::HitWay2),
            x(CurveCell::HitWay3)
        ),
        (0, 0, 1, 1)
    );
    assert_eq!((x(CurveCell::Stored), x(CurveCell::Evict)), (1, 1));
    // Storing a key already present rewrites its own way (no eviction).
    C.after(&k(3), T1, None, &table(33), false, false);
    assert_eq!(way(&C, &k(3), T1), Some(3));
    assert_eq!(hit(&C, &k(3), T1), Some(table(33)));
    let cells = C.take_cells();
    assert_eq!(cells[CurveCell::Evict as usize], 0);
    // Other sets are untouched.
    let used = (0..CURVE_SETS)
        .filter(|s| {
            C.slots[s * CURVE_WAYS..][..CURVE_WAYS]
                .iter()
                .any(|x| x.epoch.load(Ordering::Relaxed) != 0)
        })
        .count();
    assert_eq!(used, 1);
    // Re-arming empties the table and the pointers.
    C.arm(FastMode::Verify, CurveIndex::Dest);
    assert_eq!(ptr(), 0);
    assert_eq!(C.peek(&k(1), T1), None);
}

/// A Bézier input as the game passes it (`x0..x3, y0..y3, z0..z3`): a
/// curve of shape `v` from the junction at grid cell `(gx, gz)` (8 m
/// cells), optionally mirrored (`x` and `z` swapped).
fn bez_grid(gx: u32, gz: u32, v: u32, mirror: bool) -> [u32; CURVE_IN_WORDS] {
    let (x0, z0) = (gx as f32 * 8.0, gz as f32 * 8.0);
    let y = 0.5 * v as f32;
    let dx = [0.0, 2.5, 5.5, 8.0];
    let dz = [0.0, 0.0, v as f32, 8.0];
    let mut k = [0u32; CURVE_IN_WORDS];
    for i in 0..4 {
        let (x, z) = (x0 + dx[i], z0 + dz[i]);
        let (x, z) = if mirror { (z, x) } else { (x, z) };
        k[i] = x.to_bits();
        k[4 + i] = (y + 0.25 * i as f32).to_bits();
        k[8 + i] = z.to_bits();
    }
    k
}

/// Runs the text of `curve_big_hash_asm!` (the instructions the
/// `content_big` hit path executes) on a minimal interpreter, since the
/// host cannot run i686 code: `ecx` = the key, memory = its 48 bytes.
/// Returns `edi` and the instruction count. Panics on any instruction,
/// register or memory operand outside the fragment's contract (writes
/// only `edi` / `esi`, reads only `[ecx + 0 .. 44]`).
fn run_big_hash_text(k: &[u32; CURVE_IN_WORDS]) -> (u32, usize) {
    const TEXT: &str = curve_big_hash_asm!();
    let operand = |name: &str| -> u32 {
        match name {
            "{h_seed_a}" => CURVE_HASH_SEED_A,
            "{h_seed_b}" => CURVE_HASH_SEED_B,
            "{h_rot}" => CURVE_HASH_ROT,
            "{h_mul}" => CURVE_HASH_MUL as i32 as u32,
            "{h_shift}" => 32 - CURVE_BIG_SETS.trailing_zeros(),
            _ => panic!("unknown operand {name}"),
        }
    };
    let reg = |r: &str| -> usize {
        match r {
            "edi" => 0,
            "esi" => 1,
            _ => panic!("register {r} outside the hash's contract"),
        }
    };
    let mut regs = [0u32; 2];
    let val = |o: &str, regs: &[u32; 2]| -> u32 {
        if let Some(m) = o.strip_prefix("dword ptr [") {
            let m = m.strip_suffix(']').expect("memory operand");
            let off = match m.strip_prefix("ecx") {
                Some("") => 0,
                Some(rest) => rest
                    .strip_prefix(" + ")
                    .and_then(|n| n.parse::<usize>().ok())
                    .expect("ecx + n"),
                None => panic!("memory operand {o} not based on ecx"),
            };
            assert!(off % 4 == 0 && off < 48, "reads outside bez: {o}");
            k[off / 4]
        } else if o.starts_with('{') {
            operand(o)
        } else if let Ok(n) = o.parse::<u32>() {
            n
        } else {
            regs[reg(o)]
        }
    };
    let mut n = 0;
    for line in TEXT.lines().map(str::trim).filter(|l| !l.is_empty()) {
        n += 1;
        let (op, rest) = line.split_once(' ').expect("op operands");
        let ops: Vec<&str> = rest.split(", ").collect();
        let d = reg(ops[0]);
        match (op, ops.len()) {
            ("mov", 2) => regs[d] = val(ops[1], &regs),
            ("xor", 2) => regs[d] ^= val(ops[1], &regs),
            ("rol", 2) => regs[d] = regs[d].rotate_left(val(ops[1], &regs)),
            ("shr", 2) => regs[d] >>= val(ops[1], &regs),
            ("imul", 3) => regs[d] = regs[reg(ops[1])].wrapping_mul(val(ops[2], &regs)),
            _ => panic!("instruction {line:?} outside the hash's contract"),
        }
    }
    (regs[0], n)
}

/// §36.24: the hit path's hash text equals the Rust reference on a grid of
/// inputs, and the hash spreads real-looking curves over the 8,192 sets.
#[test]
fn curve_big_hash_text_matches_the_reference_and_spreads() {
    // The asm text against the Rust function.
    let mut grid: Vec<[u32; CURVE_IN_WORDS]> = Vec::new();
    for gx in 0..32 {
        for gz in 0..32 {
            for v in 0..4 {
                grid.push(bez_grid(gx, gz, v, false));
                grid.push(bez_grid(gx, gz, v, true));
            }
        }
    }
    grid.extend((0..512).map(key));
    grid.push([0; CURVE_IN_WORDS]);
    grid.push([u32::MAX; CURVE_IN_WORDS]);
    for b in 0..CURVE_IN_WORDS * 32 {
        let mut k = [0u32; CURVE_IN_WORDS];
        k[b / 32] = 1 << (b % 32);
        grid.push(k);
    }
    for k in &grid {
        let (edi, n) = run_big_hash_text(k);
        assert_eq!(edi as usize, curve_big_set(k), "{k:08x?}");
        assert!(edi < CURVE_BIG_SETS as u32);
        assert_eq!(n, 42, "instructions of the hash text");
    }
    const _: () = assert!(curve_big_set(&[0; CURVE_IN_WORDS]) < CURVE_BIG_SETS);
    // Spread: 64 x 64 junctions x 4 shapes = 16,384 curves in 8,192 sets
    // (a uniform hash fills about 86 % of the sets, at most ~9 to a set).
    let mut load = vec![0u32; CURVE_BIG_SETS];
    for gx in 0..64 {
        for gz in 0..64 {
            for v in 0..4 {
                load[curve_big_set(&bez_grid(gx, gz, v, false))] += 1;
            }
        }
    }
    let used = load.iter().filter(|&&n| n > 0).count();
    let max = *load.iter().max().unwrap();
    assert!(used > CURVE_BIG_SETS * 82 / 100, "{used} sets used");
    assert!(max <= 10, "max {max} to a set");
    // A curve and its mirror image (a grid city has both) rarely share.
    let shared = (0..64 * 64 * 4)
        .filter(|i| {
            let (gx, gz, v) = (i / 256, (i / 4) % 64, i % 4);
            curve_big_set(&bez_grid(gx, gz, v, false)) == curve_big_set(&bez_grid(gx, gz, v, true))
        })
        .count();
    assert!(shared <= 8, "{shared} mirrored pairs in one set");
    // One bit flipped anywhere moves the set (almost always).
    for s in [1, 2, 3] {
        let k = bez_grid(s, 7 * s, s, false);
        let moved = (0..CURVE_IN_WORDS * 32)
            .filter(|b| {
                let mut x = k;
                x[b / 32] ^= 1 << (b % 32);
                curve_big_set(&x) != curve_big_set(&k)
            })
            .count();
        assert!(moved >= CURVE_IN_WORDS * 32 * 98 / 100, "{moved}");
    }
}

/// §36.24 `content_big`: one entry per 48 bytes whatever the `outTbl`;
/// four ways, a fifth key replaces the oldest, a hit moves the pointer off
/// its way; hits by way; `on_hit` (the Rust body) also counts a body hit.
#[test]
fn curve_content_big_one_entry_four_ways_replacement_and_refresh() {
    static C: CurveMemo = CurveMemo::new();
    C.arm(FastMode::On, CurveIndex::ContentBig);
    assert_eq!(C.index(), CurveIndex::ContentBig);
    let _ = C.check_mxcsr(0x1F80);
    let valid = || {
        C.slots
            .iter()
            .filter(|s| s.epoch.load(Ordering::Relaxed) != 0)
            .count()
    };
    // The same input through two tables: one entry; every later call, at
    // either table, is a hit.
    let k = key(5);
    let (t1, t2) = (agent_tbl(10), agent_tbl(11));
    assert_eq!(C.lookup(&k, t1), None);
    C.after(&k, t1, None, &table(5), false, false);
    assert_eq!(hit(&C, &k, t2), Some(table(5)), "another destination");
    assert_eq!(hit(&C, &k, t1), Some(table(5)));
    assert_eq!(hit(&C, &k, 0x7FFF_0000), Some(table(5)));
    assert_eq!(valid(), 1, "one entry");
    let set = curve_big_set(&k);
    assert_eq!(
        C.slots[set * CURVE_BIG_WAYS].epoch.load(Ordering::Relaxed),
        C.epoch.load(Ordering::Relaxed),
        "in way 0 of its set"
    );
    let cells = C.take_cells();
    let x = |v: CurveCell| cells[v as usize];
    assert_eq!((x(CurveCell::Miss), x(CurveCell::Stored)), (1, 1));
    // Four more keys of the same set: ways 1..3, then the pointer (way 0).
    let same: Vec<[u32; CURVE_IN_WORDS]> = (1..1_000_000)
        .map(key)
        .filter(|x| *x != k && curve_big_set(x) == set)
        .take(5)
        .collect();
    let ptr = || C.victim[set].load(Ordering::Relaxed);
    let kk = |i: usize| if i == 0 { k } else { same[i - 1] };
    assert_eq!(ptr(), 1);
    for i in 1..4 {
        assert_eq!(C.lookup(&kk(i), t1), None);
        C.after(
            &kk(i),
            agent_tbl(20 + i as u32),
            None,
            &table(i as u32),
            false,
            false,
        );
        assert_eq!(ptr(), (i as u32 + 1) % 4);
    }
    for i in 0..4 {
        assert_eq!(way(&C, &kk(i), t2), Some(i as u32));
    }
    assert_eq!(C.take_cells()[CurveCell::Evict as usize], 0);
    // A fifth key replaces the oldest (way 0).
    C.after(&kk(4), t1, None, &table(4), false, false);
    assert_eq!(way(&C, &kk(0), t1), None, "oldest replaced");
    assert_eq!(way(&C, &kk(4), t1), Some(0));
    assert_eq!(ptr(), 1);
    assert_eq!(C.take_cells()[CurveCell::Evict as usize], 1);
    // A hit on the next victim (way 1) moves the pointer: the next new key
    // replaces way 2.
    assert_eq!(hit(&C, &kk(1), t2), Some(table(1)));
    assert_eq!(ptr(), 2);
    C.after(&kk(5), t2, None, &table(5), false, false);
    assert_eq!(way(&C, &kk(1), t1), Some(1), "refreshed, kept");
    assert_eq!(way(&C, &kk(2), t1), None, "replaced instead");
    assert_eq!(way(&C, &kk(5), t1), Some(2));
    assert_eq!(ptr(), 3);
    // A key equal in 47 bytes is not a hit.
    let mut k2 = kk(3);
    k2[11] ^= 1;
    assert_eq!(C.lookup(&k2, t1), None);
    // `verify` match through `after`: its way, no body hit. `on` hit in
    // the body: its way and a body hit.
    C.after(&kk(3), t1, C.lookup(&kk(3), t1), &table(3), false, false);
    C.on_hit(1);
    let cells = C.take_cells();
    let x = |v: CurveCell| cells[v as usize];
    assert_eq!(x(CurveCell::Hit), 2);
    assert_eq!(
        (
            x(CurveCell::HitWay0),
            x(CurveCell::HitWay1),
            x(CurveCell::HitWay2),
            x(CurveCell::HitWay3),
            x(CurveCell::BodyHit),
        ),
        (0, 1, 0, 1, 1)
    );
    assert_eq!((x(CurveCell::Stored), x(CurveCell::Evict)), (1, 1));
    // Only one set used.
    assert_eq!(valid(), 4);
    assert!(
        C.slots[set * CURVE_BIG_WAYS..][..CURVE_BIG_WAYS]
            .iter()
            .all(|s| s.epoch.load(Ordering::Relaxed) != 0)
    );
    // Re-arming empties the table and the pointers.
    C.arm(FastMode::Verify, CurveIndex::ContentBig);
    assert_eq!((ptr(), valid()), (0, 0));
}

/// §36.24: a new memo is all zeros (so the static is `.bss`, not
/// initialised data), and "no MXCSR yet" is 0, never a recorded value.
#[test]
fn curve_memo_starts_zero_filled_and_tags_the_mxcsr() {
    static Z: CurveMemo = CurveMemo::new();
    let z = |a: &AtomicU32| a.load(Ordering::Relaxed) == 0;
    assert!(
        Z.slots
            .iter()
            .all(|s| { s.key.iter().chain(&s.val).chain([&s.epoch, &s._pad]).all(z) })
    );
    assert!(Z.victim.iter().all(z));
    assert!(Z.cells.iter().all(z));
    assert!(Z.records.iter().flatten().all(z));
    assert!(
        [
            &Z.active,
            &Z.epoch,
            &Z.mxcsr,
            &Z.armed,
            &Z.index,
            &Z.records_n
        ]
        .into_iter()
        .all(z)
    );
    assert_eq!(
        core::mem::size_of::<CurveMemo>() / (1 << 20),
        3,
        "about 3 MiB"
    );
    // Control bits 0 (every exception unmasked) are still a recorded value.
    Z.arm(FastMode::On, CurveIndex::ContentBig);
    assert_eq!(Z.mxcsr.load(Ordering::Relaxed), 0, "none yet");
    assert!(Z.check_mxcsr(0x3F), "recorded");
    assert_eq!(Z.mxcsr.load(Ordering::Relaxed), CURVE_CSR_TAG);
    assert!(!Z.check_mxcsr(0));
    assert!(Z.check_mxcsr(0x1F80));
    assert_eq!(Z.mxcsr.load(Ordering::Relaxed), 0x1F80 | CURVE_CSR_TAG);
    let cells = Z.take_cells();
    assert_eq!(
        cells[CurveCell::MxcsrFlush as usize],
        1,
        "the first record is not a flush"
    );
}

#[test]
fn fp_watch_ignores_sticky_flags() {
    let w = FpWatch::new();
    assert_eq!(w.take_first(), None);
    w.sample(0x1F80, 0x027F, FpSite::Slot37);
    assert_eq!(w.take_first(), Some((0x1F80, 0x027F, FpSite::Slot37)));
    assert_eq!(w.take_first(), None, "once");
    w.sample(0x1FA0, 0x027F, FpSite::Slot37); // precision flag only
    w.sample(0x1F80, 0x007F, FpSite::Slot37); // x87 precision changed
    w.sample(0x5F80, 0x027F, FpSite::Slot37); // rounding changed
    assert_eq!(w.frames.load(Ordering::Relaxed), 4);
    assert_eq!(w.changes.load(Ordering::Relaxed), 2);
    assert_eq!(w.last_mxcsr.load(Ordering::Relaxed), 0x5F80);
    w.reset();
    assert_eq!(w.frames.load(Ordering::Relaxed), 0);
}

#[test]
fn stats_fold_delta_and_lines_stay_short() {
    let s = FastStats::new();
    let mut a = [0u32; AGENT_CELLS];
    let mut c = [0u32; CURVE_CELLS];
    a[AgentCell::FindHit as usize] = 90;
    a[AgentCell::FindMiss as usize] = 10;
    c[CurveCell::Hit as usize] = 3;
    s.fold(&a, &c);
    let base = s.snapshot(&FpWatch::new());
    s.fold(&a, &c);
    let now = s.snapshot(&FpWatch::new());
    let d = now.delta(&base);
    assert_eq!(
        (d.frames, d.a(AgentCell::FindHit), d.c(CurveCell::Hit)),
        (1, 90, 3)
    );
    let line = AgentReport {
        s: &d,
        mode: FastMode::On,
    }
    .to_string();
    assert!(
        line.contains("find: hits 90 misses 10 (90.0% hit)"),
        "{line}"
    );
    // Worst case: every counter at u64::MAX.
    let max = FastSnapshot {
        agent: [u64::MAX; AGENT_CELLS],
        curve: [u64::MAX; CURVE_CELLS],
        frames: u64::MAX,
        fp_frames: u64::MAX,
        fp_changes: u64::MAX,
    };
    let a = AgentReport {
        s: &max,
        mode: FastMode::Verify,
    }
    .to_string();
    let c = CurveReport {
        s: &max,
        mode: FastMode::Verify,
        index: CurveIndex::Content,
    }
    .to_string();
    assert!(
        c.contains("index content: 1024 sets x 2 ways by input bytes"),
        "{c}"
    );
    assert!(a.len() + 80 < 1500, "agent line {}", a.len());
    assert!(c.len() + 80 < 1500, "curve line {}", c.len());
    s.reset();
    assert_eq!(s.snapshot(&FpWatch::new()), FastSnapshot::default());
}
