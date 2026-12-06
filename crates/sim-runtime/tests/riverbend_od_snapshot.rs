//! Offline replay of a real Riverbend `SC13OD01` sparse snapshot (§36.5)
//! through the **production** Phase 3c / Phase 3a code: resource IDs,
//! city-bus entries, the road-graph mirror, the live roster build, every
//! live trip's `SelectKey` pin decision (shadow mode, read-only) and every
//! city bus's `ScanStop` de-clump decision.
//!
//! The snapshot is written by `tools/windows-phase0/capture_od_snapshot.py`
//! (`ReadProcessMemory` only, paused city) and is never committed. Point
//! `SC13_OD_SNAPSHOT` at it to run the replay; without it the replay is
//! skipped with a note (like `ea_profile_matches_real_image_dump_if_available`).
//! The always-on tests check the `SC13OD01` parser and the bisect reader,
//! including a synthetic world serialised into the same format and read
//! back by the production resolvers.
//!
//! Format (little-endian, §36.5):
//!
//! ```text
//! header  "<8sIIIIIII"  magic b"SC13OD01", sim, veh, car_handler, vehicle_vtable, sim_vtable, tick, n_blocks  (36 B)
//! block   "<II"         va, len, then len raw bytes                                                          (8 + len B)
//! ```
//!
//! Blocks are sorted by `va` and never overlap (the capture tool merges
//! overlapping and adjacent ranges).

use std::collections::BTreeMap;
use std::panic::{AssertUnwindSafe, catch_unwind};

use sim_runtime::bus_dispatch::{BUS_ENTRY_NONE, BusHookStats, resolve_city_bus_entries};
use sim_runtime::hyst_replan::HystTarget;
use sim_runtime::memory::{EngineMemory, EngineMemoryExt};
use sim_runtime::mirror::{GraphSnapshot, RoadMirror, TransportView, read_graph};
use sim_runtime::od_persist::{
    OdLiveTarget, OdMode, OdPersistConfig, OdShared, OdTransChain, PoolRole, ReserveDecision,
    ScanStopCall, SelectKeyCall, SpawnDecision, TripDirection, before_scan_stop_with,
    before_select_key, live_sim, read_trip_cargo, rec92_addr, resolve_od_resources,
    resolve_trans_addr,
};
use sim_runtime::profiles::EA_APP_10_3_6_0;
use sim_runtime::session::SessionConfig;

/// `SC13OD01` magic.
const MAGIC: &[u8; 8] = b"SC13OD01";
/// Header size (`<8sIIIIIII`).
const HEADER_LEN: usize = 36;
/// Block header size (`<II`).
const BLOCK_HEADER_LEN: usize = 8;

/// `SC13OD01` header.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct SnapshotHeader {
    /// `cAgentSimulator*` (`[veh + 0x44]`).
    sim: u32,
    /// The cartraffic `cTransportVehicle*`.
    veh: u32,
    /// `[veh + 0x30]` (`0x54ABDF8C`).
    car_handler: u32,
    /// `[veh]` (`0xd26b84`).
    vehicle_vtable: u32,
    /// `[sim]` (`0xd20888`).
    sim_vtable: u32,
    /// `[sim + 0x17a0]` at capture.
    tick: u32,
    /// Blocks in the file.
    n_blocks: u32,
}

/// A read-only `SC13OD01` snapshot: one payload buffer plus a sorted block
/// index, looked up by bisection on `va`. A read may span blocks only when
/// they are exactly adjacent (the capture tool merges those, so in practice
/// every read hits one block); any gap makes it fail like unreadable
/// memory.
#[derive(Debug, Default)]
struct SnapshotMemory {
    header: SnapshotHeader,
    /// Block start addresses (sorted, strictly increasing).
    vas: Vec<u32>,
    /// Block lengths.
    lens: Vec<u32>,
    /// Offset of each block's bytes in `data`.
    offs: Vec<usize>,
    data: Vec<u8>,
}

fn le_u32(b: &[u8], at: usize) -> Result<u32, String> {
    b.get(at..at + 4)
        .and_then(|s| <[u8; 4]>::try_from(s).ok())
        .map(u32::from_le_bytes)
        .ok_or_else(|| format!("truncated at byte {at}"))
}

impl SnapshotMemory {
    /// Parses and validates a whole `SC13OD01` file.
    fn parse(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < HEADER_LEN {
            return Err(format!("{} bytes: shorter than the header", bytes.len()));
        }
        if &bytes[..8] != MAGIC {
            return Err(format!("bad magic {:02x?}", &bytes[..8]));
        }
        let w = |i: usize| le_u32(bytes, 8 + 4 * i);
        let header = SnapshotHeader {
            sim: w(0)?,
            veh: w(1)?,
            car_handler: w(2)?,
            vehicle_vtable: w(3)?,
            sim_vtable: w(4)?,
            tick: w(5)?,
            n_blocks: w(6)?,
        };
        let n = header.n_blocks as usize;
        let mut m = Self {
            header,
            vas: Vec::with_capacity(n),
            lens: Vec::with_capacity(n),
            offs: Vec::with_capacity(n),
            data: Vec::with_capacity(
                bytes
                    .len()
                    .saturating_sub(HEADER_LEN + n * BLOCK_HEADER_LEN),
            ),
        };
        let mut at = HEADER_LEN;
        let mut prev_end: Option<u64> = None;
        for i in 0..n {
            let va = le_u32(bytes, at)?;
            let len = le_u32(bytes, at + 4)?;
            at += BLOCK_HEADER_LEN;
            let end = u64::from(va) + u64::from(len);
            if len == 0 || end > 1 << 32 {
                return Err(format!("block {i} at {va:#x}: bad length {len:#x}"));
            }
            if let Some(p) = prev_end
                && u64::from(va) < p
            {
                return Err(format!(
                    "block {i} at {va:#x} overlaps / is not sorted after end {p:#x}"
                ));
            }
            let payload = bytes
                .get(at..at + len as usize)
                .ok_or_else(|| format!("block {i} at {va:#x}: payload truncated"))?;
            m.vas.push(va);
            m.lens.push(len);
            m.offs.push(m.data.len());
            m.data.extend_from_slice(payload);
            at += len as usize;
            prev_end = Some(end);
        }
        if at != bytes.len() {
            return Err(format!("{} trailing bytes", bytes.len() - at));
        }
        Ok(m)
    }

    fn load(path: &str) -> Result<Self, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("read {path}: {e}"))?;
        Self::parse(&bytes)
    }

    fn block_count(&self) -> usize {
        self.vas.len()
    }

    fn payload_len(&self) -> usize {
        self.data.len()
    }

    /// Index of the block containing `addr`.
    fn block_of(&self, addr: u32) -> Option<usize> {
        let i = self.vas.partition_point(|&va| va <= addr).checked_sub(1)?;
        (u64::from(addr) < u64::from(self.vas[i]) + u64::from(self.lens[i])).then_some(i)
    }
}

impl EngineMemory for SnapshotMemory {
    fn read_bytes(&self, addr: u32, out: &mut [u8]) -> bool {
        let Some(mut i) = self.block_of(addr) else {
            return out.is_empty();
        };
        let mut cur = u64::from(addr);
        let mut done = 0usize;
        while done < out.len() {
            let (va, len) = (u64::from(self.vas[i]), u64::from(self.lens[i]));
            if cur < va || cur >= va + len {
                return false;
            }
            let skip = (cur - va) as usize;
            let n = (len as usize - skip).min(out.len() - done);
            let src = self.offs[i] + skip;
            out[done..done + n].copy_from_slice(&self.data[src..src + n]);
            done += n;
            cur += n as u64;
            if done < out.len() {
                // Continue only into an exactly adjacent next block.
                i += 1;
                if i >= self.vas.len() || u64::from(self.vas[i]) != cur {
                    return false;
                }
            }
        }
        true
    }

    fn write_bytes(&mut self, _addr: u32, _data: &[u8]) -> bool {
        false
    }
}

/// A tiny copy-on-write byte overlay over a read-only snapshot (writes
/// succeed anywhere; reads see them first).
struct Overlay<'a> {
    base: &'a SnapshotMemory,
    bytes: BTreeMap<u32, u8>,
}

impl<'a> Overlay<'a> {
    fn new(base: &'a SnapshotMemory) -> Self {
        Self {
            base,
            bytes: BTreeMap::new(),
        }
    }
}

impl EngineMemory for Overlay<'_> {
    fn read_bytes(&self, addr: u32, out: &mut [u8]) -> bool {
        let Some(end) = addr.checked_add(out.len() as u32) else {
            return false;
        };
        if !self.base.read_bytes(addr, out) {
            // Byte-wise: every byte from the overlay or the snapshot.
            for (i, o) in out.iter_mut().enumerate() {
                let a = addr + i as u32;
                match self.bytes.get(&a) {
                    Some(b) => *o = *b,
                    None => {
                        if !self.base.read_bytes(a, core::slice::from_mut(o)) {
                            return false;
                        }
                    }
                }
            }
            return true;
        }
        for (&a, &b) in self.bytes.range(addr..end) {
            out[(a - addr) as usize] = b;
        }
        true
    }

    fn write_bytes(&mut self, addr: u32, data: &[u8]) -> bool {
        if addr.checked_add(data.len() as u32).is_none() {
            return false;
        }
        for (i, &b) in data.iter().enumerate() {
            self.bytes.insert(addr + i as u32, b);
        }
        true
    }
}

/// Serialises `(va, bytes)` regions (any order, non-overlapping) into a
/// `SC13OD01` file, merging adjacent regions like the capture tool.
fn encode_snapshot(h: &SnapshotHeader, regions: &[(u32, &[u8])]) -> Vec<u8> {
    let mut sorted: Vec<(u32, &[u8])> = regions
        .iter()
        .copied()
        .filter(|r| !r.1.is_empty())
        .collect();
    sorted.sort_by_key(|r| r.0);
    let mut blocks: Vec<(u32, Vec<u8>)> = Vec::new();
    for (va, b) in sorted {
        match blocks.last_mut() {
            Some((pva, pb)) if u64::from(*pva) + pb.len() as u64 == u64::from(va) => {
                pb.extend_from_slice(b);
            }
            _ => blocks.push((va, b.to_vec())),
        }
    }
    let mut out = Vec::new();
    out.extend_from_slice(MAGIC);
    for v in [
        h.sim,
        h.veh,
        h.car_handler,
        h.vehicle_vtable,
        h.sim_vtable,
        h.tick,
        blocks.len() as u32,
    ] {
        out.extend_from_slice(&v.to_le_bytes());
    }
    for (va, b) in &blocks {
        out.extend_from_slice(&va.to_le_bytes());
        out.extend_from_slice(&(b.len() as u32).to_le_bytes());
        out.extend_from_slice(b);
    }
    out
}

/// The verified 10.3.6.0 OD target (exactly what `SdAdmit` publishes).
fn od_target() -> OdLiveTarget {
    let p = &EA_APP_10_3_6_0;
    OdLiveTarget {
        layout: p.od_persist.expect("10.3.6.0 OD layout"),
        car_handler: p.car_handler_id,
        vehicle_vtable: p.classes[0].vtable,
        chain: OdTransChain::from_bus(&p.bus),
    }
}

// ---------------------------------------------------------------------------
// Always-on: parser + bisect reader.

#[test]
fn sc13od01_parser_and_bisect_reader_round_trip() {
    let h = SnapshotHeader {
        sim: 0x2200_0000,
        veh: 0x2100_0000,
        car_handler: 0x54ab_df8c,
        vehicle_vtable: 0x00d2_6b84,
        sim_vtable: 0x00d2_0888,
        tick: 54_072,
        n_blocks: 0,
    };
    let a: Vec<u8> = (0..64u8).collect();
    let b: Vec<u8> = (100..132u8).collect();
    let c: Vec<u8> = (200..216u8).collect();
    // `b` is exactly adjacent to `a` (merged), `c` sits after a gap.
    let file = encode_snapshot(
        &h,
        &[(0x1000_0040, &b), (0x2000_0000, &c), (0x1000_0000, &a)],
    );
    assert_eq!(&file[..8], MAGIC);
    let m = SnapshotMemory::parse(&file).expect("valid file");
    assert_eq!(m.header, SnapshotHeader { n_blocks: 2, ..h });
    assert_eq!(m.block_count(), 2, "adjacent regions merged");
    assert_eq!(m.payload_len(), 64 + 32 + 16);
    assert_eq!(
        file.len(),
        HEADER_LEN + 2 * BLOCK_HEADER_LEN + m.payload_len()
    );

    // Exact, interior, block-edge and merged-span reads.
    assert_eq!(m.read_pod::<u32>(0x1000_0000), Some(0x0302_0100));
    assert_eq!(m.read_pod::<u8>(0x1000_003f), Some(63));
    assert_eq!(m.read_pod::<u8>(0x1000_0040), Some(100));
    let mut span = [0u8; 8];
    assert!(m.read_bytes(0x1000_003c, &mut span));
    assert_eq!(span, [60, 61, 62, 63, 100, 101, 102, 103]);
    assert_eq!(m.read_pod::<u8>(0x1000_005f), Some(131));
    assert_eq!(
        m.read_pod::<u32>(0x2000_000c),
        Some(u32::from_le_bytes([212, 213, 214, 215]))
    );
    // Gaps, partial overruns, before / after everything.
    assert_eq!(m.read_pod::<u8>(0x1000_0060), None);
    assert_eq!(m.read_pod::<u32>(0x1000_005e), None, "runs past the end");
    assert_eq!(m.read_pod::<u32>(0x0fff_fffe), None, "starts before");
    assert_eq!(m.read_pod::<u8>(0x0000_0000), None);
    assert_eq!(m.read_pod::<u8>(0xffff_ffff), None);
    assert_eq!(m.read_pod::<u32>(0x2000_000d), None);
    assert!(m.read_bytes(0x1234_5678, &mut []), "empty read");
    // Read-only.
    let mut mm = m;
    assert!(!mm.write_bytes(0x1000_0000, &[1]));

    // Two non-adjacent blocks of one byte each at the very top of memory.
    let top = encode_snapshot(&h, &[(0xffff_fffe, &[7]), (0x0000_0000, &[9])]);
    let t = SnapshotMemory::parse(&top).unwrap();
    assert_eq!(
        (t.read_pod::<u8>(0xffff_fffe), t.read_pod::<u8>(0)),
        (Some(7), Some(9))
    );
    assert_eq!(t.read_pod::<u8>(0xffff_ffff), None);

    // Malformed files are rejected.
    let bad_magic = [b"SC13OD02".as_slice(), &file[8..]].concat();
    assert!(SnapshotMemory::parse(&bad_magic).is_err());
    assert!(SnapshotMemory::parse(&file[..HEADER_LEN - 1]).is_err());
    assert!(
        SnapshotMemory::parse(&file[..file.len() - 1]).is_err(),
        "truncated"
    );
    let mut trailing = file.clone();
    trailing.push(0);
    assert!(SnapshotMemory::parse(&trailing).is_err(), "trailing bytes");
    let mut unsorted = encode_snapshot(&h, &[(0x2000_0000, &c)]);
    unsorted[32..36].copy_from_slice(&2u32.to_le_bytes());
    unsorted.extend_from_slice(&0x1000_0000u32.to_le_bytes());
    unsorted.extend_from_slice(&4u32.to_le_bytes());
    unsorted.extend_from_slice(&[1, 2, 3, 4]);
    assert!(
        SnapshotMemory::parse(&unsorted)
            .unwrap_err()
            .contains("not sorted")
    );
    let mut overlap = encode_snapshot(&h, &[(0x1000_0000, &a)]);
    overlap[32..36].copy_from_slice(&2u32.to_le_bytes());
    overlap.extend_from_slice(&0x1000_003cu32.to_le_bytes());
    overlap.extend_from_slice(&4u32.to_le_bytes());
    overlap.extend_from_slice(&[1, 2, 3, 4]);
    assert!(
        SnapshotMemory::parse(&overlap)
            .unwrap_err()
            .contains("overlaps")
    );
    let empty = encode_snapshot(&h, &[]);
    assert_eq!(SnapshotMemory::parse(&empty).unwrap().block_count(), 0);

    // Overlay: writes shadow the snapshot, also outside every block.
    let m = SnapshotMemory::parse(&file).unwrap();
    let mut o = Overlay::new(&m);
    assert!(o.write_pod(0x1000_0004, 0xdead_beefu32));
    assert_eq!(o.read_pod::<u32>(0x1000_0004), Some(0xdead_beef));
    assert_eq!(
        m.read_pod::<u32>(0x1000_0004),
        Some(0x0706_0504),
        "base untouched"
    );
    assert_eq!(o.read_pod::<u32>(0x1000_0000), Some(0x0302_0100));
    assert!(o.write_pod(0x3000_0000, 0x1122_3344u32));
    assert_eq!(o.read_pod::<u32>(0x3000_0000), Some(0x1122_3344));
    assert!(o.write_pod(0x1000_0060, 0xaau8), "just past a block");
    assert_eq!(o.read_pod::<u16>(0x1000_005f), Some(0xaa83));
    assert_eq!(o.read_pod::<u16>(0x1000_0061), None);
}

/// A synthetic city (`testkit::od::OdWorld`) serialised to `SC13OD01` reads
/// back byte-exact and through the production resolvers.
#[test]
fn synthetic_world_round_trips_through_sc13od01_and_the_production_resolvers() {
    use sim_runtime::testkit::od::{BUS_T1_ENTRY, BUS_T2_ENTRY, OdWorld, SIM, VEH};
    let w = OdWorld::new();
    let t = od_target();
    let regions: Vec<(u32, &[u8])> = w.mem.regions().collect();
    let h = SnapshotHeader {
        sim: SIM,
        veh: VEH,
        car_handler: t.car_handler,
        vehicle_vtable: t.vehicle_vtable,
        sim_vtable: t.chain.sim_vtable,
        tick: 1,
        n_blocks: 0,
    };
    let snap = SnapshotMemory::parse(&encode_snapshot(&h, &regions)).unwrap();
    assert!(snap.block_count() <= regions.len());
    let mut total = 0usize;
    for (va, bytes) in &regions {
        let mut back = vec![0u8; bytes.len()];
        assert!(snap.read_bytes(*va, &mut back), "{va:#x}");
        assert_eq!(&back, bytes, "{va:#x}");
        total += bytes.len();
    }
    assert_eq!(snap.payload_len(), total);
    // The same production readers the Riverbend replay uses.
    assert_eq!(live_sim(&snap, &t, VEH), Ok(Ok(SIM)));
    let ids = resolve_od_resources(&snap, &t, SIM).expect("content DB");
    assert!(ids.roster_ready());
    assert_eq!(ids, resolve_od_resources(&w.mem, &t, SIM).unwrap());
    assert_eq!(
        resolve_city_bus_entries(&snap, &EA_APP_10_3_6_0.bus, SIM),
        Some([BUS_T1_ENTRY, BUS_T2_ENTRY])
    );
}

/// The replay's agent-map walk, city-bus identification and queue overlay
/// on a serialised synthetic city.
#[test]
fn synthetic_agent_map_and_city_buses_replay_helpers() {
    use sim_runtime::testkit::od::{
        BUS_T1_ENTRY, BUS_T2_ENTRY, OdWorld, SCHOOL_BUS_ENTRY, SIM, VEH, WORKER_IDS,
    };
    let mut w = OdWorld::new();
    w.add_transport_trip(3, BUS_T1_ENTRY, 100);
    w.add_transport_trip(8, BUS_T2_ENTRY, 200);
    w.add_transport_trip(13, SCHOOL_BUS_ENTRY, 300);
    w.add_trip(21, 1, 400, &[(WORKER_IDS[0], 1)]);
    w.set_queue(8, &[42, 43]);
    let t = od_target();
    let regions: Vec<(u32, &[u8])> = w.mem.regions().collect();
    let h = SnapshotHeader {
        sim: SIM,
        veh: VEH,
        ..SnapshotHeader::default()
    };
    let snap = SnapshotMemory::parse(&encode_snapshot(&h, &regions)).unwrap();
    let mut agents = agent_map(&snap, VEH);
    agents.sort_by_key(|a| a.1);
    assert_eq!(
        agents.iter().map(|a| a.1).collect::<Vec<_>>(),
        vec![3, 8, 13, 21],
        "every linked trip, across bucket chains"
    );
    for &(node, idx) in &agents {
        assert_eq!(node + t.layout.agent_node_value_offset, OdWorld::agent(idx));
    }
    let entries = resolve_city_bus_entries(&snap, &EA_APP_10_3_6_0.bus, SIM).unwrap();
    let buses = city_buses(&snap, SIM, entries, &agents);
    assert_eq!(buses.len(), 2, "school bus and car excluded: {buses:?}");
    let (idx, agent, q, item) = buses[1];
    assert_eq!((idx, agent), (8, OdWorld::agent(8)));
    let item = item.expect("bus 8 holds a stop");
    // `entry = item - 4` is what the replay passes to `ScanStop`: its
    // `entry + 4` (wpId) is the item's first word.
    assert_eq!(t.layout.stop_entry_wp_offset, 4);
    assert_eq!(snap.read_pod::<i32>(item), Some(42), "wpId at the item");
    assert_eq!(buses[0].3, None, "bus 3 queue empty");
    // The overlay clears the queue without touching the snapshot.
    let mut o = Overlay::new(&snap);
    let begin = snap.read_pod::<u32>(q).unwrap();
    assert!(o.write_pod(q + 4, begin));
    assert_eq!(city_buses(&o, SIM, entries, &agents)[1].3, None);
    assert_eq!(city_buses(&snap, SIM, entries, &agents)[1].3, Some(item));
}

// ---------------------------------------------------------------------------
// `SC13_OD_SNAPSHOT`: the real Riverbend replay.

/// `(node, trans_idx)` of every node of the `veh + 0x1d0` agent map
/// (`{u32 transIdx, cVehicleAgent inline at +4, …, next at +0x1dc}`).
fn agent_map(mem: &impl EngineMemory, veh: u32) -> Vec<(u32, u32)> {
    let l = od_target().layout;
    let buckets = mem
        .read_pod::<u32>(veh + l.agent_map_buckets_offset)
        .expect("agent map buckets");
    let count = mem
        .read_pod::<u32>(veh + l.agent_map_bucket_count_offset)
        .expect("agent map bucket count");
    assert!(
        buckets != 0 && (1..1 << 22).contains(&count),
        "agent map {buckets:#x} / {count}"
    );
    let mut out = Vec::new();
    for b in 0..count {
        let mut n = mem.read_pod::<u32>(buckets + b * 4).expect("bucket");
        for _ in 0..4096 {
            if n == 0 || n == u32::MAX {
                break;
            }
            out.push((n, mem.read_pod::<u32>(n).expect("node key")));
            n = mem
                .read_pod::<u32>(n + l.agent_node_next_offset)
                .expect("node next");
        }
    }
    out
}

/// One live city bus: `(trans_idx, agent, agent + 0xcc, first queue item)`.
type CityBus = (u32, u32, u32, Option<u32>);

/// The city buses (`trans + 0x00` = a `bust1` / `bust2` `TransportEntry`
/// index) among `agents`, with their first queued stop item
/// `{wpId, linkEnd, n}` (if any).
fn city_buses(
    mem: &impl EngineMemory,
    sim: u32,
    entries: [u32; 2],
    agents: &[(u32, u32)],
) -> Vec<CityBus> {
    let t = od_target();
    let l = &t.layout;
    let mut out = Vec::new();
    for &(node, trans_idx) in agents {
        let Ok(Ok(trans)) = resolve_trans_addr(mem, &t.chain, sim, trans_idx) else {
            continue;
        };
        let Some(entry) = mem.read_pod::<u32>(trans + EA_APP_10_3_6_0.bus.trans_entry_idx_offset)
        else {
            continue;
        };
        if entry == BUS_ENTRY_NONE || !entries.contains(&entry) {
            continue;
        }
        let agent = node + l.agent_node_value_offset;
        let q = agent + l.agent_waypoint_queue_offset;
        let (b, e) = (
            mem.read_pod::<u32>(q).expect("queue begin"),
            mem.read_pod::<u32>(q + 4).expect("queue end"),
        );
        out.push((trans_idx, agent, q, (e > b && b != 0).then_some(b)));
    }
    out
}

#[test]
#[allow(clippy::too_many_lines)]
fn riverbend_od_snapshot_replay_if_available() {
    let Ok(path) = std::env::var("SC13_OD_SNAPSHOT") else {
        eprintln!("SC13_OD_SNAPSHOT not set; skipping the offline Riverbend OD snapshot replay");
        return;
    };
    let snap = SnapshotMemory::load(&path).expect("SC13_OD_SNAPSHOT must be a valid SC13OD01 file");
    let h = snap.header;
    let p = &EA_APP_10_3_6_0;
    let t = od_target();
    eprintln!(
        "snapshot {path}: tick {}, {} blocks, {} payload bytes, sim {:#x}, cartraffic {:#x}",
        h.tick,
        snap.block_count(),
        snap.payload_len(),
        h.sim,
        h.veh
    );
    assert_eq!(snap.block_count(), h.n_blocks as usize);
    assert_eq!(
        (h.car_handler, h.vehicle_vtable, h.sim_vtable),
        (t.car_handler, t.vehicle_vtable, t.chain.sim_vtable),
        "snapshot identity vs the 10.3.6.0 profile"
    );
    assert_eq!(
        live_sim(&snap, &t, h.veh),
        Ok(Ok(h.sim)),
        "veh -> sim chain"
    );

    // 1. Resource IDs (§33.3 / §34).
    let ids = resolve_od_resources(&snap, &t, h.sim).expect("resolve_od_resources");
    assert!(ids.roster_ready(), "{ids:?}");
    eprintln!("resource ids: {ids:?}");

    // 2. City-bus TransportEntry indices (§36.4: 158 / 159 on Riverbend).
    let bus = resolve_city_bus_entries(&snap, &p.bus, h.sim).expect("resolve_city_bus_entries");
    eprintln!(
        "city buses: bust1 = {}, bust2 = {}",
        bus[0] as i32, bus[1] as i32
    );
    assert_ne!(bus[0], BUS_ENTRY_NONE, "bust1 must resolve");

    // 3. Road-graph mirror (TransportView -> read_graph -> RoadMirror::sync,
    //    exactly the session's path).
    let scfg = SessionConfig::default();
    let view = TransportView::read(&snap, &p.transport, h.veh, t.vehicle_vtable, &scfg.limits)
        .expect("TransportView::read");
    let mut gs = GraphSnapshot::default();
    read_graph(
        &snap,
        &p.graph,
        view.graph,
        view.link_count,
        &scfg.limits,
        &mut gs,
    )
    .expect("read_graph");
    let mut mirror = RoadMirror::new(scfg.mirror, 1);
    let sync = mirror.sync(&gs).expect("RoadMirror::sync");
    eprintln!(
        "graph: {} nodes, {} links (mirror {}), {} bridges; sync {sync:?}",
        gs.nodes.len(),
        view.link_count,
        mirror.link_count(),
        mirror.bridge_count()
    );
    assert!(mirror.is_synced() && mirror.link_count() > 0);
    assert_eq!(mirror.link_count(), view.link_count);

    // The production OD runtime state, configured like `SdAdmit` (shadow:
    // commuter pins are telemetry only; city-bus de-clump armed on the
    // shared ScanStop / PickNext hooks).
    let shared = OdShared::new();
    assert!(shared.configure(
        t,
        OdPersistConfig {
            mode: OdMode::VanillaPlus,
            shadow: true,
            ..OdPersistConfig::default()
        }
    ));
    let ht = HystTarget {
        layout: p.hyst.expect("10.3.6.0 hysteresis layout"),
        car_handler: t.car_handler,
        vehicle_vtable: t.vehicle_vtable,
    };
    assert!(shared.set_steering(ht, true));
    assert!(shared.arm_bus(p.bus, true));
    shared.set_enabled(true);
    assert!(shared.is_enabled() && shared.is_shadow() && shared.bus_active());
    assert!(!shared.steering_active(), "shadow: no commuter filtering");
    assert!(shared.sync_with_mirror(&mirror));
    let slots = shared
        .try_with_state(|st| st.graph.slot_count())
        .expect("state");
    eprintln!("route graph: {slots} half-edge slots");
    assert!(slots > 0);
    let cargo = shared.refresh_cargo_map(&snap, h.veh).expect("cargo map");
    assert_eq!(cargo, ids.cargo);
    assert_eq!(shared.refresh_bus_entries(&snap, h.veh), Some(bus));
    assert!(shared.update_live_costs(&snap, view.extra, view.link_count));

    // 4. Live roster (`maintain_roster` -> `build_live_roster`).
    let report = shared
        .maintain_roster(&snap, h.veh)
        .expect("roster build ran")
        .expect("build_live_roster");
    eprintln!("roster: {report:#?}");
    assert!(report.residences >= 220, "residences {}", report.residences);
    assert!(report.workplaces >= 100, "workplaces {}", report.workplaces);
    assert!(report.outbound > 0 && report.returns > 0, "{report:?}");
    assert!(report.groups_seeded > 0, "{report:?}");

    // 5. Every live trip of the agent map through `before_select_key`
    //    (shadow, read-only).
    let agents = agent_map(&snap, h.veh);
    eprintln!("agent map: {} agents", agents.len());
    assert!(!agents.is_empty());
    let mut decisions: BTreeMap<&'static str, u64> = BTreeMap::new();
    let mut sk_panics = 0u64;
    let mut ret_pinned: Vec<u32> = Vec::new();
    for &(_, trans_idx) in &agents {
        let call = SelectKeyCall {
            veh: h.veh,
            trans_idx,
            force_curb: 0,
        };
        match catch_unwind(AssertUnwindSafe(|| {
            before_select_key(&shared, false, &snap, &call)
        })) {
            Ok(d) => {
                let k = match d {
                    SpawnDecision::Bypassed => "bypassed",
                    SpawnDecision::Pinned(_) => "pinned",
                    SpawnDecision::FullTargetFallback { .. } => "full_target_fallback",
                    SpawnDecision::BulldozedFallback { .. } => "bulldozed_fallback",
                    SpawnDecision::Unmapped => "unmapped",
                    SpawnDecision::PoolMismatch => "pool_mismatch",
                    SpawnDecision::OutOfBounds => "out_of_bounds",
                    SpawnDecision::Error => "error",
                };
                *decisions.entry(k).or_default() += 1;
                if matches!(d, SpawnDecision::Pinned(p) if p.is_return_trip) {
                    ret_pinned.push(trans_idx);
                }
            }
            Err(_) => sk_panics += 1,
        }
    }
    let d = shared.select_diag();
    let s = shared.status(0, 0).expect("status");
    eprintln!("SelectKey decisions: {decisions:?}");
    eprintln!(
        "SelectKey exits: calls {} = disarmed {} + busy {} + no_roster {} + not_car_or_guard {} + non_commuter {} + unclassified {} + no_target_group {} + unbound {} + errors {} + decided {}; unknown-role keys {}",
        d.sk_calls,
        d.bypass_disarmed,
        d.bypass_busy,
        d.bypass_no_roster,
        d.bypass_not_car_or_guard,
        d.bypass_non_commuter,
        d.bypass_unclassified,
        d.bypass_no_target_group,
        d.bypass_unbound,
        d.errors,
        d.decided,
        d.unknown_role_keys
    );
    let detour_mean = if s.shadow_detour_count == 0 {
        0.0
    } else {
        s.shadow_detour_sum_m as f64 / s.shadow_detour_count as f64
    };
    eprintln!(
        "od: spawns_seen {}, shadow_pinned {}, outbound {}, return {}, pool_mismatch {}, full fallbacks {}, oob {}, stale/unmapped {}, shadow_detour_mean_m {detour_mean:.1} ({} pins), errors {}, panics {sk_panics}",
        { s.spawns_seen },
        { s.shadow_pinned },
        { s.outbound_pinned },
        { s.return_home_pinned },
        { s.pool_mismatch },
        { s.full_target_fallbacks },
        { s.oob_trans_idx },
        { s.stale_or_unmapped },
        { s.shadow_detour_count },
        { s.errors }
    );
    let mut shown = 0;
    shared.drain_pool_mismatch_diags(|m| {
        if shown < 8 {
            eprintln!(
                "  pool_mismatch: dir={} w={} src={} cands={:?} bind_pools={:?}",
                match m.direction {
                    TripDirection::Outbound => "out",
                    TripDirection::ReturnHome => "ret",
                },
                m.wealth.index() + 1,
                m.source_unit,
                m.cands(),
                m.bind_pools()
            );
        }
        shown += 1;
    });
    assert_eq!(d.sk_calls, agents.len() as u64);
    assert_eq!(d.sk_calls, d.exits_total(), "exit partition");
    assert_eq!({ s.errors }, 0, "od errors");
    assert_eq!(sk_panics, 0, "od panics");
    assert!(d.sk_calls > 0);
    assert!(
        { s.shadow_pinned } > 0,
        "real Riverbend commuters must pin (shadow)"
    );

    // 5b. §36.7 audit of the marker-less evening commute. The snapshot
    //     keeps the pool vanilla `SelectKey` really served each trip
    //     (`rec92 + 0x30`), so it is the ground truth of where a worker
    //     leaving a workplace went: a home pool (homebound) or a job pool
    //     (job -> job). A return-home pin on a trip vanilla did not serve
    //     from a home pool is a false positive.
    let l = &t.layout;
    let served_role = |trans_idx: u32| -> Option<PoolRole> {
        let rec = rec92_addr(&snap, l, h.veh, trans_idx).ok()?;
        let key = snap.read_pod::<u32>(rec.wrapping_add(l.rec92_pool_key_offset))?;
        shared.try_with_state(|st| st.ctrl.topology().role(key))
    };
    // Workers in a car leaving a roster workplace: [home, job, other]-served.
    let mut wp_workers = [0u64; 3];
    let mut marker_trips = 0u64;
    for &(_, trans_idx) in &agents {
        let Ok(Ok(trans)) = resolve_trans_addr(&snap, &t.chain, h.sim, trans_idx) else {
            continue;
        };
        let Ok(Some(c)) = read_trip_cargo(&snap, &t, trans, &cargo) else {
            continue;
        };
        marker_trips += u64::from(c.markers != 0);
        let Some(src) = snap.read_pod::<u32>(trans.wrapping_add(l.trans_source_unit_offset)) else {
            continue;
        };
        let from_wp = shared
            .try_with_state(|st| st.ctrl.is_roster_workplace(src))
            .unwrap_or(false);
        if !from_wp || c.worker_tier.is_none() || c.car_tier.is_none() {
            continue;
        }
        wp_workers[match served_role(trans_idx) {
            Some(PoolRole::ResOnly) => 0,
            Some(PoolRole::JobOnly) => 1,
            _ => 2,
        }] += 1;
    }
    let false_pos: Vec<_> = ret_pinned
        .iter()
        .map(|&i| (i, served_role(i)))
        .filter(|&(_, r)| r != Some(PoolRole::ResOnly))
        .collect();
    let u = shared.unclassified_diag();
    eprintln!(
        "return home (§36.7): marker trips {marker_trips}; workplace workers in cars: {} home-served, {} job-served, {} other; return pins {} ({} false positives); unclassified {u:?}",
        wp_workers[0],
        wp_workers[1],
        wp_workers[2],
        ret_pinned.len(),
        false_pos.len()
    );
    assert_eq!(ret_pinned.len() as u64, { s.return_home_pinned });
    assert!(
        false_pos.is_empty(),
        "return-home pins on trips vanilla did not send home: {false_pos:?}"
    );
    if wp_workers[0] > 0 {
        assert!(
            !ret_pinned.is_empty(),
            "{} homebound workers and no return-home pin",
            wp_workers[0]
        );
    }

    // 6. Every city bus (`bust1` / `bust2`) through `before_scan_stop_with`
    //    on its queued stop. The queue item `{wpId, linkEnd, n}` doubles as
    //    the stop entry (`entry + 4 == item`, i.e. `wpId`).
    let buses = city_buses(&snap, h.sim, bus, &agents);
    let queued: Vec<_> = buses
        .iter()
        .filter_map(|b| b.3.map(|i| (b.0, b.1, b.2, i)))
        .collect();
    eprintln!(
        "city buses: {} live, {} with a queued stop",
        buses.len(),
        queued.len()
    );
    assert!(!queued.is_empty(), "no city bus holds a stop");
    let hook = BusHookStats::new();
    let scan = |mem: &dyn Fn(&ScanStopCall) -> ReserveDecision, agent: u32, item: u32| {
        mem(&ScanStopCall {
            veh: h.veh,
            agent,
            entry: item - l.stop_entry_wp_offset,
            reserve: true,
        })
    };
    let mut bus_panics = 0u64;
    // Raw snapshot: every bus already holds its stop -> vanilla, no pins.
    let raw_before = shared.bus_declump_stats();
    for &(idx, agent, _, item) in &queued {
        let r = catch_unwind(AssertUnwindSafe(|| {
            scan(
                &|c| before_scan_stop_with(&shared, Some(&hook), false, &snap, c),
                agent,
                item,
            )
        }));
        match r {
            Ok(d) => assert_eq!(d, ReserveDecision::PassThroughVanilla, "raw bus {idx}"),
            Err(_) => bus_panics += 1,
        }
    }
    let raw = shared.bus_declump_stats();
    eprintln!("buses (raw): {raw:?}");
    assert_eq!(raw.scans - raw_before.scans, queued.len() as u64);
    assert_eq!(
        raw.clumps, raw_before.clumps,
        "a queued bus is never diverted"
    );
    assert_eq!(raw.errors, 0, "bus errors (raw)");
    // Freshly arriving: each bus's queue cleared in an overlay, then its
    // own live stop scanned (other buses keep theirs).
    let mut diverted = 0u64;
    for &(idx, agent, q, item) in &queued {
        let mut o = Overlay::new(&snap);
        let begin = snap.read_pod::<u32>(q).unwrap();
        assert!(o.write_pod(q + 4, begin), "queue end = begin");
        let r = catch_unwind(AssertUnwindSafe(|| {
            scan(
                &|c| before_scan_stop_with(&shared, Some(&hook), false, &o, c),
                agent,
                item,
            )
        }));
        match r {
            Ok(ReserveDecision::RejectOtherStop) => {
                diverted += 1;
                if let Some(pin) = shared.bus_pin(idx) {
                    eprintln!(
                        "  bus {idx}: wp {} (pool {}) -> idle wp {} (link end {})",
                        pin.from_wp, pin.pool_key, pin.target_wp, pin.target_link_end
                    );
                }
            }
            Ok(_) => {}
            Err(_) => bus_panics += 1,
        }
    }
    let b = shared.bus_declump_stats();
    eprintln!(
        "buses (arriving): scans {}, kept {}, clumps {}, no_alternative {}, errors {}, panics {bus_panics}; active pins {}; Sc13BusStatus {:?}",
        b.scans - raw.scans,
        b.kept - raw.kept,
        b.clumps - raw.clumps,
        b.no_alternative - raw.no_alternative,
        b.errors,
        shared.active_bus_pins(),
        hook.snapshot()
    );
    assert_eq!(b.errors, 0, "bus errors");
    assert_eq!(bus_panics, 0, "bus panics");
    assert_eq!(diverted, b.clumps - raw.clumps);
    assert!(
        b.clumps > 0,
        "unit-342 style clumps must be redirected on real Riverbend memory"
    );
    assert_eq!({ shared.status(0, 0).unwrap().errors }, 0);
}
