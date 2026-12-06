//! Synthetic engine memory for tests and offline replays (portable).
//!
//! [`FakeCity`] lays out a `SC::cTransportVehicle` object, the shared road
//! graph, the per-link load records and the two extra-cost vectors in a
//! [`SparseMemory`] exactly as the EA `10.3.6.0` profile describes them, so
//! the mirror, the BPR writer and the whole main-thread session can be tested
//! without the game.

use crate::memory::{EngineMemoryExt, SparseMemory};
use crate::mirror::{
    DirVehicleVec, EngineVec, GraphLink, GraphNode, GraphSegment, LinkLoadRecord, VehicleOnLink,
};
use crate::profiles::{EA_APP_10_3_6_0, GraphLayout, TransportLayout};
use crate::signals::{CONTROL_SIGNAL_A, STATE_GREEN, STATE_RED, SignalGroup, SignalLayout};

/// A fake city in engine layout.
#[derive(Clone, Debug)]
pub struct FakeCity {
    /// The address space.
    pub mem: SparseMemory,
    /// `cTransportVehicle` object address.
    pub transport: u32,
    /// Road graph address.
    pub graph: u32,
    /// Vtable written at `transport`.
    pub vtable: u32,
    links: Vec<GraphLink>,
    next_alloc: u32,
    t: TransportLayout,
    g: GraphLayout,
}

const TRANSPORT: u32 = 0x2000_0000;
/// Handler ID of the car transport (`cartraffic`).
pub const CARTRAFFIC: u32 = 0x54AB_DF8C;
/// Handler ID of the drone transport.
pub const DRONE: u32 = 0xCAD3_7BD0;
/// Handler ID of the boat transport.
pub const BOAT: u32 = 0x6AFE_622F;
const GRAPH: u32 = 0x2100_0000;
const HEAP: u32 = 0x3000_0000;

impl FakeCity {
    /// `w × h` grid of nodes `spacing` metres apart, one two-way link per
    /// neighbour pair and one segment (road type 2) per link.
    #[must_use]
    pub fn grid(w: u32, h: u32, spacing: f32) -> Self {
        let mut nodes = Vec::new();
        for y in 0..h {
            for x in 0..w {
                nodes.push(GraphNode {
                    x: x as f32 * spacing,
                    y: 100.0,
                    z: y as f32 * spacing,
                });
            }
        }
        let mut links = Vec::new();
        let id = |x: u32, y: u32| (y * w + x) as i32;
        for y in 0..h {
            for x in 0..w {
                if x + 1 < w {
                    links.push((id(x, y), id(x + 1, y)));
                }
                if y + 1 < h {
                    links.push((id(x, y), id(x, y + 1)));
                }
            }
        }
        Self::from_parts(&nodes, &links, &vec![spacing; links.len()])
    }

    /// Builds a city from explicit nodes, `(nodeA, nodeB)` links and lengths.
    #[must_use]
    pub fn from_parts(nodes: &[GraphNode], links: &[(i32, i32)], lengths: &[f32]) -> Self {
        let mut c = Self {
            mem: SparseMemory::new(),
            transport: TRANSPORT,
            graph: GRAPH,
            vtable: EA_APP_10_3_6_0.classes[0].vtable,
            links: Vec::new(),
            next_alloc: HEAP,
            t: EA_APP_10_3_6_0.transport,
            g: EA_APP_10_3_6_0.graph,
        };
        c.mem.map_zeroed(TRANSPORT, 0x200);
        c.mem.map_zeroed(GRAPH, 0x200);
        c.mem.poke(TRANSPORT, c.vtable);
        c.mem.poke(TRANSPORT + c.t.handler_id, CARTRAFFIC);
        c.mem.poke(TRANSPORT + c.t.graph_ptr, GRAPH);
        c.mem.poke(TRANSPORT + c.t.synced_revision, 1u32);

        c.links = links
            .iter()
            .enumerate()
            .map(|(i, &(a, b))| GraphLink {
                node_a: a,
                node_b: b,
                end_a: -1,
                end_b: -1,
                conn_a: -1,
                conn_b: -1,
                segment: i as i32,
            })
            .collect();
        let segs: Vec<GraphSegment> = (0..links.len())
            .map(|i| GraphSegment {
                road_type: 2,
                first_link: i as i32,
                last_link: i as i32,
                link_count: 1,
                reserved: [-1, -1],
            })
            .collect();
        let n = links.len();
        let gl = c.g;
        let tl = c.t;
        let links_copy = c.links.clone();
        c.put_vec(GRAPH + gl.nodes, nodes);
        c.put_vec(GRAPH + gl.links, &links_copy);
        c.put_vec(GRAPH + gl.lengths, lengths);
        c.put_vec(GRAPH + gl.segment_flags, &vec![0u32; n]);
        c.put_vec(GRAPH + gl.segments, &segs);
        c.put_vec(TRANSPORT + tl.extra_cost[0], &vec![0f32; n]);
        c.put_vec(TRANSPORT + tl.extra_cost[1], &vec![0f32; n]);
        c.put_vec(
            TRANSPORT + tl.link_loads,
            &vec![LinkLoadRecord::default(); n],
        );
        c
    }

    fn alloc(&mut self, bytes: usize) -> u32 {
        let at = self.next_alloc;
        let size = (bytes as u32).max(4).next_multiple_of(0x100);
        self.mem.map_zeroed(at, size as usize);
        self.next_alloc = at + size + 0x100; // guard gap
        at
    }

    fn put_vec<T: crate::memory::Pod>(&mut self, header_at: u32, items: &[T]) {
        let bytes = size_of_val(items);
        let at = self.alloc(bytes + 16);
        self.mem.poke_slice(at, items);
        self.mem.poke(
            header_at,
            EngineVec {
                first: at,
                last: at + bytes as u32,
                end: at + bytes as u32 + 16,
            },
        );
    }

    fn vec_at(&self, header_at: u32) -> EngineVec {
        self.mem
            .read_pod::<EngineVec>(header_at)
            .unwrap_or_default()
    }

    /// Adds another `cTransportVehicle` instance (same vtable, same graph,
    /// own zeroed extra-cost and load vectors) with handler ID `handler`, as
    /// the game does for drones and boats. Returns its address.
    pub fn add_transport(&mut self, handler: u32) -> u32 {
        let at = self.alloc(0x200);
        let n = self.links.len();
        let tl = self.t;
        self.mem.poke(at, self.vtable);
        self.mem.poke(at + tl.handler_id, handler);
        self.mem.poke(at + tl.graph_ptr, self.graph);
        self.put_vec(at + tl.extra_cost[0], &vec![0f32; n]);
        self.put_vec(at + tl.extra_cost[1], &vec![0f32; n]);
        self.put_vec(at + tl.link_loads, &vec![LinkLoadRecord::default(); n]);
        at
    }

    /// Extra cost `(dir, link)` of the transport at `transport`.
    #[must_use]
    pub fn extra_of(&self, transport: u32, dir: usize, link: u32) -> f32 {
        let v = self.vec_at(transport + self.t.extra_cost[dir]);
        self.mem
            .read_pod::<f32>(v.first + 4 * link)
            .unwrap_or(f32::NAN)
    }

    /// Number of links.
    #[must_use]
    pub fn link_count(&self) -> u32 {
        self.links.len() as u32
    }

    /// Sets the static length of `link` (`graph+0x90`).
    pub fn set_length(&mut self, link: u32, len: f32) {
        let v = self.vec_at(self.graph + self.g.lengths);
        self.mem.poke(v.first + 4 * link, len);
    }

    fn set_segment_flag(&mut self, link: u32, flag: u32) {
        let seg = self.links[link as usize].segment as u32;
        let v = self.vec_at(self.graph + self.g.segment_flags);
        self.mem.poke(v.first + 4 * seg, flag);
    }

    /// Marks `link`'s segment excluded (bulldozed / unroutable).
    pub fn exclude_link(&mut self, link: u32) {
        self.set_segment_flag(link, 1);
    }

    /// Clears `link`'s exclusion.
    pub fn include_link(&mut self, link: u32) {
        self.set_segment_flag(link, 0);
    }

    /// Maps `bytes` zeroed bytes in the fake heap and returns the address.
    pub fn alloc_zeroed(&mut self, bytes: usize) -> u32 {
        self.alloc(bytes)
    }

    /// Puts vehicles with the given speeds on `(link, dir)`.
    pub fn set_vehicles(&mut self, link: u32, dir: usize, speeds: &[f32]) {
        let entries: Vec<VehicleOnLink> = speeds
            .iter()
            .enumerate()
            .map(|(i, &s)| VehicleOnLink {
                pos: i as f32 / speeds.len().max(1) as f32,
                pos_b: 0.0,
                speed: s,
                speed_b: s,
                agent: i as i32,
            })
            .collect();
        self.set_vehicle_entries(link, dir, &entries);
    }

    /// Address of the `(link, dir)` vehicle-vector header (`+0x110` record
    /// `+0x18 + 16·dir`).
    #[must_use]
    pub fn dir_vec_at(&self, link: u32, dir: usize) -> u32 {
        self.vec_at(self.transport + self.t.link_loads).first + 56 * link + 0x18 + 16 * dir as u32
    }

    /// Puts exactly `entries` (front = leader) on `(link, dir)`.
    pub fn set_vehicle_entries(&mut self, link: u32, dir: usize, entries: &[VehicleOnLink]) {
        let entries = entries.to_vec();
        let rec_vec = self.vec_at(self.transport + self.t.link_loads);
        let rec_at = rec_vec.first + 56 * link;
        let mut rec = self
            .mem
            .read_pod::<LinkLoadRecord>(rec_at)
            .unwrap_or_default();
        rec.dirs[dir] = if entries.is_empty() {
            DirVehicleVec::default()
        } else {
            let bytes = size_of_val(entries.as_slice());
            let at = self.alloc(bytes);
            self.mem.poke_slice(at, &entries);
            DirVehicleVec {
                vec: EngineVec {
                    first: at,
                    last: at + bytes as u32,
                    end: at + bytes as u32,
                },
                extra: 0,
            }
        };
        self.mem.poke(rec_at, rec);
    }

    /// Puts `count` vehicles at speed 1.0 on `(link, dir)`.
    pub fn set_count(&mut self, link: u32, dir: usize, count: usize) {
        self.set_vehicles(link, dir, &vec![1.0; count]);
    }

    /// Extra cost `(dir, link)` as the engine would read it.
    #[must_use]
    pub fn extra(&self, dir: usize, link: u32) -> f32 {
        let v = self.vec_at(self.transport + self.t.extra_cost[dir]);
        self.mem
            .read_pod::<f32>(v.first + 4 * link)
            .unwrap_or(f32::NAN)
    }

    /// Writes an extra cost as vanilla would.
    pub fn set_extra(&mut self, dir: usize, link: u32, value: f32) {
        let v = self.vec_at(self.transport + self.t.extra_cost[dir]);
        self.mem.poke(v.first + 4 * link, value);
    }

    /// Attaches zeroed slot-63 notify-record vectors (`+0x188/+0x198`,
    /// 12-byte records, §24.1) to the car transport.
    pub fn attach_notify_records(&mut self) {
        let n = self.links.len();
        let t = self.transport;
        for off in crate::profiles::EA_APP_10_3_6_0
            .penalty_writer
            .map(|p| p.notify_vecs())
            .unwrap_or_default()
        {
            self.put_vec(t + off, &vec![[0u32; 3]; n]);
        }
    }

    /// `changed` stamp byte of `(dir, link)` in the notify records.
    #[must_use]
    pub fn notify_changed(&self, dir: usize, link: u32) -> u8 {
        let Some(pw) = crate::profiles::EA_APP_10_3_6_0.penalty_writer else {
            return 0;
        };
        let v = self.vec_at(self.transport + pw.notify_vecs()[dir]);
        self.mem
            .read_pod::<u8>(v.first + pw.notify_record_stride * link + pw.notify_changed_offset)
            .unwrap_or(0)
    }

    /// `i32` `stamp` of `(dir, link)` in the notify records (`+0x04`).
    #[must_use]
    pub fn notify_stamp(&self, dir: usize, link: u32) -> i32 {
        let Some(pw) = crate::profiles::EA_APP_10_3_6_0.penalty_writer else {
            return 0;
        };
        let v = self.vec_at(self.transport + pw.notify_vecs()[dir]);
        self.mem
            .read_pod::<i32>(v.first + pw.notify_record_stride * link + pw.notify_stamp_offset)
            .unwrap_or(0)
    }

    /// Sets the cyclic stamp cursor (`[transport + 0x130]`) as vanilla's
    /// slot 46 (`0x721F40`) would.
    pub fn set_notify_cursor(&mut self, cursor: i32) {
        if let Some(pw) = crate::profiles::EA_APP_10_3_6_0.penalty_writer {
            self.mem
                .poke(self.transport + pw.notify_cursor_offset, cursor);
        }
    }

    /// Clears every `changed` stamp (what vanilla's next slot-63 pass does).
    pub fn clear_notify_changed(&mut self) {
        let Some(pw) = crate::profiles::EA_APP_10_3_6_0.penalty_writer else {
            return;
        };
        for off in pw.notify_vecs() {
            let v = self.vec_at(self.transport + off);
            for link in 0..self.links.len() as u32 {
                self.mem.poke(
                    v.first + pw.notify_record_stride * link + pw.notify_changed_offset,
                    0u8,
                );
            }
        }
    }

    /// Attaches a synthetic `geom` (`[transport + 0xdc]`) with a 4-way
    /// signalised junction record for every degree-4 node in this city.
    /// Returns the number of signalised junctions created.
    pub fn attach_interior_signals(&mut self) -> u32 {
        let sl = SignalLayout::EA_10_3_6_0;
        let max_node = self
            .links
            .iter()
            .flat_map(|l| [l.node_a, l.node_b])
            .max()
            .unwrap_or(-1);
        if max_node < 0 {
            return 0;
        }
        let mut by_node: Vec<Vec<(u32, u8)>> = vec![Vec::new(); (max_node + 1) as usize];
        for (i, l) in self.links.iter().enumerate() {
            let id = i as u32;
            by_node[l.node_a as usize].push((id, 0));
            by_node[l.node_b as usize].push((id, 1));
        }
        let deg4: Vec<Vec<(u32, u8)>> =
            by_node.into_iter().filter(|arms| arms.len() == 4).collect();
        if deg4.is_empty() {
            return 0;
        }
        let geom = self.alloc(0x100);
        let junc_bytes = deg4.len() * (sl.junction_stride as usize);
        let junc_base = self.alloc(junc_bytes);
        let jvec = EngineVec {
            first: junc_base,
            last: junc_base + junc_bytes as u32,
            end: junc_base + junc_bytes as u32,
        };
        self.mem.poke(geom + sl.junctions, jvec);

        for (idx, arms) in deg4.iter().enumerate() {
            let rec = junc_base + (idx as u32) * sl.junction_stride;
            let app_bytes = 4 * (sl.approach_stride as usize);
            let app_base = self.alloc(app_bytes);
            let avec = EngineVec {
                first: app_base,
                last: app_base + app_bytes as u32,
                end: app_base + app_bytes as u32,
            };
            self.mem.poke(rec + sl.approaches_offset, avec);
            for (a_i, &(link, end)) in arms.iter().enumerate() {
                let a_addr = app_base + (a_i as u32) * sl.approach_stride;
                let link_end = ((link << 1) | u32::from(end)) as i32;
                self.mem.poke(a_addr + sl.approach_link_end, link_end);
                self.mem
                    .poke(a_addr + sl.approach_control_type, CONTROL_SIGNAL_A);
            }
            let groups = [
                SignalGroup {
                    links: [arms[0].0 as i32, arms[2].0 as i32],
                    green: 3.75,
                    yellow: 0.25,
                    timer: 2.0,
                    state: STATE_GREEN,
                    ..SignalGroup::default()
                },
                SignalGroup {
                    links: [arms[1].0 as i32, arms[3].0 as i32],
                    green: 3.75,
                    yellow: 0.25,
                    timer: 0.0,
                    state: STATE_RED,
                    ..SignalGroup::default()
                },
            ];
            self.mem.poke_slice(rec + sl.groups_offset, &groups);
        }
        self.mem.poke(self.transport + self.t.geom_ptr, geom);
        deg4.len() as u32
    }
}

/// Synthetic `ShiftRefill` call context for the v4.2a hysteresis decision
/// (`hyst_replan`): a cartraffic `cTransportVehicle`, one agent that just
/// entered `(LINK, DIR)` with committed next hop `(20, 0)`, its `rec92`
/// record, waypoint queue and `cVehiclePathPool` with LPA\* slot vectors.
pub mod hyst {
    use core::cell::{Cell, RefCell};

    use crate::hyst_replan::{HystEngine, HystTarget, ShiftRefillCall};
    use crate::memory::{EngineMemory, EngineMemoryExt, SparseMemory};
    use crate::profiles::EA_APP_10_3_6_0;

    /// `cTransportVehicle`.
    pub const VEH: u32 = 0x1000_0000;
    /// `cVehicleAgent`.
    pub const AGENT: u32 = 0x1100_0000;
    /// 20-byte link entry.
    pub const REQ: u32 = 0x1200_0000;
    /// Owner of the `rec92` vector (`[VEH + 0xc]`).
    pub const OWNER: u32 = 0x1300_0000;
    /// `rec92` vector begin.
    pub const RECS: u32 = 0x1400_0000;
    /// `cVehiclePathPool`.
    pub const POOL: u32 = 0x1500_0000;
    /// LPA\* slots, direction bit 0.
    pub const G0: u32 = 0x1600_0000;
    /// LPA\* slots, direction bit 1.
    pub const G1: u32 = 0x1700_0000;
    /// Waypoint queue storage.
    pub const QUEUE: u32 = 0x1800_0000;
    /// Entered link.
    pub const LINK: u32 = 10;
    /// Entered direction.
    pub const DIR: u32 = 1;
    /// Transaction index in `req + 0x10`.
    pub const TRANS: u32 = 3;
    /// Pool key at `rec + 0x30`.
    pub const POOL_KEY: u32 = 1150;
    /// Links per slot vector.
    pub const N_LINKS: u32 = 64;

    /// `link*2|dir`.
    #[must_use]
    pub const fn key(link: u32, dir: u32) -> i32 {
        ((link << 1) | dir) as i32
    }

    /// The verified 10.3.6.0 target.
    #[must_use]
    pub fn target() -> HystTarget {
        HystTarget {
            layout: EA_APP_10_3_6_0
                .hyst
                .unwrap_or(crate::profiles::HystLayout::EA_10_3_6_0),
            car_handler: super::CARTRAFFIC,
            vehicle_vtable: EA_APP_10_3_6_0.classes[0].vtable,
        }
    }

    /// The call vanilla's `EnterLink` makes.
    #[must_use]
    pub const fn call() -> ShiftRefillCall {
        ShiftRefillCall {
            veh: VEH,
            agent: AGENT,
            req: REQ,
            link: LINK,
            dir: DIR,
        }
    }

    /// Engine memory after vanilla `ShiftRefill` returned. Interior
    /// mutability lets [`FakeHystEngine::full_replan`] rewrite `path[1]`
    /// while the decision holds a shared borrow.
    #[derive(Debug)]
    pub struct HystWorld {
        /// The address space.
        pub mem: RefCell<SparseMemory>,
    }

    impl Default for HystWorld {
        fn default() -> Self {
            Self::new()
        }
    }

    impl HystWorld {
        /// Candidates `(20,0)` g 1000 (committed), `(30,1)` g 400, U-turn
        /// `(10,0)` g 0; queue head `(40,0)`; flags 0.
        #[must_use]
        pub fn new() -> Self {
            let mut m = SparseMemory::new();
            m.map_zeroed(VEH, 0x200);
            m.poke(VEH, EA_APP_10_3_6_0.classes[0].vtable);
            m.poke(VEH + 0x30, super::CARTRAFFIC);
            m.poke(VEH + 0x0c, OWNER);
            m.map_zeroed(OWNER, 0x40);
            m.poke(OWNER + 0x14, RECS);
            m.poke(OWNER + 0x18, RECS + 8 * 0x5c);
            m.map_zeroed(RECS, 8 * 0x5c);
            m.poke(RECS + TRANS * 0x5c + 0x30, POOL_KEY);
            m.map_zeroed(REQ, 0x14);
            m.poke(REQ + 0x10, TRANS);
            m.map_zeroed(AGENT, 0x200);
            m.map_zeroed(QUEUE, 0x30);
            m.poke(AGENT + 0xcc, QUEUE);
            m.poke(AGENT + 0xd0, QUEUE + 12);
            m.poke(QUEUE, 77u32);
            m.poke(QUEUE + 4, key(40, 0) as u32);
            m.map_zeroed(POOL, 0x108);
            m.poke(POOL, EA_APP_10_3_6_0.classes[1].vtable);
            m.map_zeroed(G0, (N_LINKS * 16) as usize);
            m.map_zeroed(G1, (N_LINKS * 16) as usize);
            m.poke(POOL + 0xcc, G0);
            m.poke(POOL + 0xd0, G0 + N_LINKS * 16);
            m.poke(POOL + 0xdc, G1);
            m.poke(POOL + 0xe0, G1 + N_LINKS * 16);
            let w = Self {
                mem: RefCell::new(m),
            };
            w.set_path(0, key(LINK, DIR), 3);
            w.set_path(1, key(20, 0), 3);
            w.set_g(key(20, 0), 1000.0);
            w.set_g(key(30, 1), 400.0);
            w.set_g(key(LINK, 0), 0.0);
            w
        }

        /// Writes any `Pod` (test setup).
        pub fn poke<T: crate::memory::Pod>(&self, addr: u32, v: T) {
            self.mem.borrow_mut().poke(addr, v);
        }

        /// Sets `path[i] = {key, ctrl}`.
        pub fn set_path(&self, i: u32, k: i32, ctrl: u8) {
            let a = AGENT + 0x9c + 4 * i;
            self.poke(a, k as i16 as u16);
            self.poke(a + 2, ctrl);
        }

        /// `(i16) path[i].key`.
        #[must_use]
        pub fn path(&self, i: u32) -> i32 {
            self.mem
                .borrow()
                .read_pod::<u16>(AGENT + 0x9c + 4 * i)
                .map_or(i32::MIN, |v| i32::from(v as i16))
        }

        /// Sets the pool's LPA\* `g` of half-edge `k`.
        pub fn set_g(&self, k: i32, g: f32) {
            let base = if k & 1 == 0 { G0 } else { G1 };
            self.poke(base + (k as u32 >> 1) * 16 + 8, g);
        }
    }

    impl EngineMemory for HystWorld {
        fn read_bytes(&self, addr: u32, out: &mut [u8]) -> bool {
            self.mem.borrow().read_bytes(addr, out)
        }

        fn write_bytes(&mut self, addr: u32, data: &[u8]) -> bool {
            self.mem.get_mut().write_bytes(addr, data)
        }
    }

    /// Fake `0x733760` / `0x89eed0` / `0x7294b0`. `FullReplan(…, allowU)`
    /// writes `replan_to[allowU]` into `path[1]`. Allocation-free.
    #[derive(Debug)]
    pub struct FakeHystEngine<'a> {
        world: &'a HystWorld,
        /// Pool returned by the getter (0 = none).
        pub pool: u32,
        /// Candidate keys.
        pub keys: [i32; 4],
        /// Candidate count.
        pub n: u32,
        /// `path[1]` written by `FullReplan(…, 0)` / `(…, 1)`.
        pub replan_to: [i32; 2],
        /// `FullReplan` calls per `allowU`.
        pub replans: [u32; 2],
        /// Pool getter calls.
        pub pool_queries: Cell<u32>,
    }

    impl<'a> FakeHystEngine<'a> {
        /// Candidates `(20,0)`, `(30,1)`, U-turn `(10,0)`; replans pick
        /// `(30,1)` (`allowU = 0`) / the U-turn (`allowU = 1`).
        #[must_use]
        pub fn new(world: &'a HystWorld) -> Self {
            Self {
                world,
                pool: POOL,
                keys: [key(20, 0), key(30, 1), key(LINK, 0), -1],
                n: 3,
                replan_to: [key(30, 1), key(LINK, 0)],
                replans: [0; 2],
                pool_queries: Cell::new(0),
            }
        }
    }

    impl HystEngine for FakeHystEngine<'_> {
        fn get_pool(&mut self, veh: u32, pool_key: u32) -> u32 {
            assert_eq!((veh, pool_key), (VEH, POOL_KEY));
            self.pool_queries.set(self.pool_queries.get() + 1);
            self.pool
        }

        fn candidates(
            &mut self,
            pool: u32,
            link: u32,
            dir: u32,
            keys: &mut [i32; 4],
            costs: &mut [f32; 4],
        ) -> u32 {
            assert_eq!((pool, link, dir), (POOL, LINK, DIR));
            *keys = self.keys;
            // Garbage: the decision must not depend on `costs`.
            *costs = [f32::NAN; 4];
            self.n
        }

        fn full_replan(&mut self, c: &ShiftRefillCall, rec: u32, allow_u: bool) {
            assert_eq!(*c, call());
            assert_eq!(rec, RECS + TRANS * 0x5c);
            let i = usize::from(allow_u);
            if let (Some(r), Some(k)) = (self.replans.get_mut(i), self.replan_to.get(i)) {
                *r += 1;
                self.world.set_path(1, *k, 3);
            }
        }
    }
}

/// Synthetic `0x720a60` context for v4.2b `lane_opt`: a cartraffic
/// `cTransportVehicle` with per-link records (`+0x110`), a road-type lane
/// table (`+0xa8`), static lane geometry (`+0x21c`, defaults A/B = 0 at
/// end 0 and 1 at end 1), graph link lengths (200 m) and one agent on
/// `(FROM, 0)` turning left (`turn 2`) onto `(EXIT, 1)` in lane 0.
pub mod lane {
    use core::cell::RefCell;

    use crate::lane_opt::{EntryLaneCall, LaneOptConfig, LaneShared, LaneTarget};
    use crate::memory::{EngineMemory, SparseMemory};
    use crate::profiles::{EA_APP_10_3_6_0, LaneOptLayout};

    /// `cTransportVehicle`.
    pub const VEH: u32 = 0x3000_0000;
    /// The querying `cVehicleAgent`.
    pub const AGENT: u32 = 0x3100_0000;
    /// Other agents (`OTHER + i * 0x200`, 32 of them).
    pub const OTHER: u32 = 0x3110_0000;
    /// Per-link records (`0x38` each).
    pub const RECORDS: u32 = 0x3200_0000;
    /// Lane geometry (`0x4c` each).
    pub const GEOM: u32 = 0x3300_0000;
    /// Road-type lane table (32-byte rows, row = link).
    pub const LANE_TABLE: u32 = 0x3400_0000;
    /// Road graph.
    pub const GRAPH: u32 = 0x3500_0000;
    /// Graph link lengths.
    pub const LENGTHS: u32 = 0x3600_0000;
    /// Vehicle entries (`MAX_V` per link direction).
    pub const VEHICLES: u32 = 0x3700_0000;
    /// Links.
    pub const N_LINKS: u32 = 16;
    /// Vehicle capacity per link direction.
    pub const MAX_V: u32 = 16;
    /// The agent's current link (2 lanes).
    pub const FROM: u32 = 2;
    /// The exit link (3 lanes).
    pub const EXIT: u32 = 5;
    /// Link length (metres).
    pub const LINK_LEN: f32 = 200.0;

    /// `link*2|dir`.
    #[must_use]
    pub const fn key(link: u32, dir: u32) -> i32 {
        ((link << 1) | dir) as i32
    }

    /// The verified 10.3.6.0 target.
    #[must_use]
    pub fn target() -> LaneTarget {
        LaneTarget {
            layout: EA_APP_10_3_6_0
                .lane_opt
                .unwrap_or(LaneOptLayout::EA_10_3_6_0),
            car_handler: super::CARTRAFFIC,
            vehicle_vtable: EA_APP_10_3_6_0.classes[0].vtable,
        }
    }

    /// Configured with `min_room_gain_m` and armed.
    #[must_use]
    pub fn shared_with(min_room_gain_m: f32) -> LaneShared {
        let s = LaneShared::new();
        let cfg = LaneOptConfig {
            min_room_gain_m,
            ..LaneOptConfig::v4_2b()
        };
        assert!(s.configure(target(), &cfg));
        s.set_enabled(true);
        s
    }

    /// [`shared_with`] the v4.2b default gain.
    #[must_use]
    pub fn shared_armed() -> LaneShared {
        shared_with(LaneOptConfig::v4_2b().min_room_gain_m)
    }

    /// A `0x720a60(VEH; AGENT, 3, idx)` call returning to `ret`.
    #[must_use]
    pub const fn call(ret: u32, idx: i32) -> EntryLaneCall {
        EntryLaneCall {
            veh: VEH,
            agent: AGENT,
            rec_idx: 3,
            idx,
            ret_addr: ret,
        }
    }

    /// The engine memory (interior mutability for test setup between
    /// calls; reads never allocate).
    #[derive(Debug)]
    pub struct LaneWorld {
        /// The address space.
        pub mem: RefCell<SparseMemory>,
    }

    impl Default for LaneWorld {
        fn default() -> Self {
            Self::new()
        }
    }

    impl LaneWorld {
        /// Empty links, every link 3 lanes except `FROM` (2).
        #[must_use]
        pub fn new() -> Self {
            let mut m = SparseMemory::new();
            m.map_zeroed(VEH, 0x300);
            m.poke(VEH, EA_APP_10_3_6_0.classes[0].vtable);
            m.poke(VEH + 0x30, super::CARTRAFFIC);
            m.poke(VEH + 0xa4, GRAPH);
            m.poke(VEH + 0xa8, LANE_TABLE);
            m.poke(VEH + 0x110, RECORDS);
            m.poke(VEH + 0x114, RECORDS + N_LINKS * 0x38);
            m.poke(VEH + 0x118, RECORDS + N_LINKS * 0x38);
            m.poke(VEH + 0x21c, GEOM);
            m.poke(VEH + 0x220, GEOM + N_LINKS * 0x4c);
            m.poke(VEH + 0x224, GEOM + N_LINKS * 0x4c);
            m.map_zeroed(RECORDS, (N_LINKS * 0x38) as usize);
            m.map_zeroed(GEOM, (N_LINKS * 0x4c) as usize);
            m.map_zeroed(LANE_TABLE, (N_LINKS * 32) as usize);
            m.map_zeroed(GRAPH, 0x100);
            m.poke(GRAPH + 0x90, LENGTHS);
            m.poke(GRAPH + 0x94, LENGTHS + N_LINKS * 4);
            m.map_zeroed(LENGTHS, (N_LINKS * 4) as usize);
            m.map_zeroed(VEHICLES, (N_LINKS * 2 * MAX_V * 20) as usize);
            m.map_zeroed(AGENT, 0x200);
            m.map_zeroed(OTHER, 32 * 0x200);
            for link in 0..N_LINKS {
                let rec = RECORDS + link * 0x38;
                m.poke(rec + 0x14, link);
                for d in 0..2 {
                    let v = VEHICLES + (link * 2 + d) * MAX_V * 20;
                    let h = rec + 0x18 + d * 0x10;
                    m.poke(h, v);
                    m.poke(h + 4, v);
                    m.poke(h + 8, v + MAX_V * 20);
                }
                m.poke(LANE_TABLE + link * 32 + 4, 3u32);
                m.poke(LENGTHS + link * 4, LINK_LEN);
                let g = GEOM + link * 0x4c;
                for lane in 0..4 {
                    m.poke(g + (4 + lane) * 4, 1.0f32); // A[1][lane]
                    m.poke(g + 0x20 + (4 + lane) * 4, 1.0f32); // B[1][lane]
                }
            }
            m.poke(LANE_TABLE + FROM * 32 + 4, 2u32);
            let w = Self {
                mem: RefCell::new(m),
            };
            w.set_agent(AGENT, key(FROM, 0), key(EXIT, 1), 2, 0, 0);
            w
        }

        /// Writes any `Pod` (test setup).
        pub fn poke<T: crate::memory::Pod>(&self, addr: u32, v: T) {
            self.mem.borrow_mut().poke(addr, v);
        }

        /// Sets an agent's `path[0]`, `path[1]` (+ turn byte), lane and flags.
        pub fn set_agent(&self, agent: u32, path0: i32, path1: i32, turn: u8, cur: u8, flags: u32) {
            self.poke(agent + 0x40, flags);
            self.poke(agent + 0x9c, path0 as i16 as u16);
            self.poke(agent + 0xa0, path1 as i16 as u16);
            self.poke(agent + 0xa3, turn);
            self.poke(agent + 0x1d2, cur);
        }

        /// Lanes per direction of `link`.
        pub fn set_lanes(&self, link: u32, n: u32) {
            self.poke(LANE_TABLE + link * 32 + 4, n);
        }

        /// Replaces the vehicles on `(link, dir)` with `(pos, lateral)`
        /// entries, leader first (at most [`MAX_V`]).
        pub fn set_vehicles(&self, link: u32, dir: u32, cars: &[(f32, f32)]) {
            let v = VEHICLES + (link * 2 + dir) * MAX_V * 20;
            let n = cars.len().min(MAX_V as usize);
            for (i, (pos, lat)) in (0u32..).zip(cars.iter().take(n)) {
                let e = v + i * 20;
                self.poke(e, *pos);
                self.poke(e + 4, *pos);
                self.poke(e + 8, *lat);
                self.poke(e + 12, *lat);
                self.poke(e + 16, i);
            }
            self.poke(
                RECORDS + link * 0x38 + 0x18 + dir * 0x10 + 4,
                v + n as u32 * 20,
            );
        }

        /// Moves the vehicle vector end of `(link, dir)` by `extra` bytes
        /// (malformed-vector tests).
        pub fn poke_vehicle_end(&self, link: u32, dir: u32, extra: u32) {
            let v = VEHICLES + (link * 2 + dir) * MAX_V * 20;
            self.poke(RECORDS + link * 0x38 + 0x18 + dir * 0x10 + 4, v + extra);
        }
    }

    impl EngineMemory for LaneWorld {
        fn read_bytes(&self, addr: u32, out: &mut [u8]) -> bool {
            self.mem.borrow().read_bytes(addr, out)
        }

        fn write_bytes(&mut self, addr: u32, data: &[u8]) -> bool {
            self.mem.get_mut().write_bytes(addr, data)
        }
    }
}

/// Synthetic §30 stop-line world: a [`FakeCity`] grid whose cartraffic
/// transport carries the `+0x1d0` agent hash map (64 buckets), the `rec92`
/// vector, a `cVehiclePathPool` with LPA\* `g` slots, and three cars on
/// `(LINK, 0)` (leaders at the front):
///
/// | idx | trans | pos  | lane | state |
/// |-----|-------|------|------|-------|
/// | 0 | 0 | 0.99 | 0 | stopped, timer 2.5, red flag `0x80`, committed `(20,0)` |
/// | 1 | 1 | 0.98 | 1 | moving (speed 50) |
/// | 2 | 2 | 0.95 | 0 | stopped lane-0 follower (would qualify as a leader) |
///
/// Candidates of `(LINK, 0)`: `(20,0)` g 1000, `(30,1)` g 400, U-turn
/// `(LINK,1)` g 0.
pub mod stopline {
    use crate::hyst_replan::{HystEngine, HystTarget, ShiftRefillCall};
    use crate::memory::{EngineMemoryExt, SparseMemory};
    use crate::mirror::{DirVehicleVec, EngineVec, VehicleOnLink};
    use crate::profiles::EA_APP_10_3_6_0;

    use super::FakeCity;

    /// The cartraffic `cTransportVehicle` (= `FakeCity::transport`).
    pub const VEH: u32 = super::TRANSPORT;
    /// Agent-map buckets (64).
    pub const BUCKETS: u32 = 0x5000_0000;
    /// Hash-map nodes: node of transaction `t` at `NODES + t * 0x200`.
    pub const NODES: u32 = 0x5100_0000;
    /// Waypoint queues: `QUEUES + t * 0x40`.
    pub const QUEUES: u32 = 0x5200_0000;
    /// Owner of the `rec92` vector (`[VEH + 0xc]`).
    pub const OWNER: u32 = 0x5300_0000;
    /// `rec92` records (256).
    pub const RECS: u32 = 0x5400_0000;
    /// `cVehiclePathPool`.
    pub const POOL: u32 = 0x5500_0000;
    /// LPA\* slots, direction bit 0.
    pub const G0: u32 = 0x5600_0000;
    /// LPA\* slots, direction bit 1.
    pub const G1: u32 = 0x5700_0000;
    /// Bucket count.
    pub const N_BUCKETS: u32 = 64;
    /// Links per slot vector.
    pub const N_SLOTS: u32 = 64;
    /// Pool key at `rec + 0x30`.
    pub const POOL_KEY: u32 = 1150;
    /// The link the cars wait on (direction 0).
    pub const LINK: u32 = 4;
    /// Link length (grid spacing, metres).
    pub const LEN: f32 = 250.0;
    /// Cars on `(LINK, 0)`.
    pub const AGENTS: u32 = 3;

    /// `link*2|dir`.
    #[must_use]
    pub const fn key(link: u32, dir: u32) -> i32 {
        ((link << 1) | dir) as i32
    }

    /// `cVehicleAgent` of transaction `t` (`node + 4`).
    #[must_use]
    pub const fn agent_addr(t: u32) -> u32 {
        NODES + t * 0x200 + 4
    }

    /// The verified 10.3.6.0 target.
    #[must_use]
    pub fn target() -> HystTarget {
        super::hyst::target()
    }

    /// The world.
    #[derive(Clone, Debug)]
    pub struct StopWorld {
        /// City (its `mem` is the address space).
        pub city: FakeCity,
    }

    impl StopWorld {
        /// The default world (every agent writable).
        #[must_use]
        pub fn new() -> Self {
            Self::build(false)
        }

        /// As [`Self::new`], with the leader's node mapped read-only (the
        /// timer write fails).
        #[must_use]
        pub fn with_readonly_leader() -> Self {
            Self::build(true)
        }

        fn build(readonly_leader: bool) -> Self {
            let mut city = FakeCity::grid(3, 3, LEN);
            assert_eq!(city.transport, VEH);
            let m = &mut city.mem;
            m.map_zeroed(BUCKETS, (N_BUCKETS * 4) as usize);
            m.poke(VEH + 0x1d4, BUCKETS);
            m.poke(VEH + 0x1d8, N_BUCKETS);
            m.poke(VEH + 0x0c, OWNER);
            m.map_zeroed(OWNER, 0x40);
            m.poke(OWNER + 0x14, RECS);
            m.poke(OWNER + 0x18, RECS + 256 * 0x5c);
            m.map_zeroed(RECS, 256 * 0x5c);
            for t in 0..256 {
                m.poke(RECS + t * 0x5c + 0x30, POOL_KEY);
            }
            m.map_zeroed(POOL, 0x108);
            m.poke(POOL, EA_APP_10_3_6_0.classes[1].vtable);
            m.map_zeroed(G0, (N_SLOTS * 16) as usize);
            m.map_zeroed(G1, (N_SLOTS * 16) as usize);
            m.poke(POOL + 0xcc, G0);
            m.poke(POOL + 0xd0, G0 + N_SLOTS * 16);
            m.poke(POOL + 0xdc, G1);
            m.poke(POOL + 0xe0, G1 + N_SLOTS * 16);
            let mut w = Self { city };
            for t in 0..AGENTS {
                w.add_agent_with(t, readonly_leader && t == 0);
                w.set_path(t, 0, key(LINK, 0), 3);
                w.set_path(t, 1, key(20, 0), 3);
                w.set_queue_head(t, key(40, 0));
                w.city.mem.poke(agent_addr(t) + 0x180, 2.5f32);
            }
            w.city.mem.poke(agent_addr(0) + 0x40, 0x80u32);
            w.city.mem.poke(agent_addr(1) + 0x15c, 50.0f32);
            w.city.mem.poke(agent_addr(1) + 0x180, 5.0f32);
            let entry = |t: u32, pos: f32, lat: f32| VehicleOnLink {
                pos,
                pos_b: pos,
                speed: lat,
                speed_b: lat,
                agent: t as i32,
            };
            w.city.set_vehicle_entries(
                LINK,
                0,
                &[
                    entry(0, 0.99, 0.5),
                    entry(1, 0.98, 1.5),
                    entry(2, 0.95, 0.5),
                ],
            );
            w.set_g(key(20, 0), 1000.0);
            w.set_g(key(30, 1), 400.0);
            w.set_g(key(LINK, 1), 0.0);
            w
        }

        /// Inserts transaction `t` at the head of its bucket chain (fresh
        /// agent: speed 0, flags 0, empty path, timer 0). Returns the agent.
        pub fn add_agent(&mut self, t: u32) -> u32 {
            self.add_agent_with(t, false)
        }

        fn add_agent_with(&mut self, t: u32, readonly: bool) -> u32 {
            let node = agent_addr(t) - 4;
            let m = &mut self.city.mem;
            if readonly {
                m.map_readonly(node, vec![0; 0x200]);
            } else {
                m.map_zeroed(node, 0x200);
            }
            m.map_zeroed(QUEUES + t * 0x40, 0x40);
            let bucket = BUCKETS + (t % N_BUCKETS) * 4;
            let head = m.read_pod::<u32>(bucket).unwrap_or(0);
            m.poke(node, t);
            m.poke(node + 4, EA_APP_10_3_6_0.hyst.map_or(0, |h| h.agent_vtable));
            m.poke(node + 0x1dc, head);
            m.poke(bucket, node);
            let a = node + 4;
            m.poke(a + 0xcc, QUEUES + t * 0x40);
            m.poke(a + 0xd0, QUEUES + t * 0x40);
            a
        }

        /// Sets `path[i] = {key, ctrl}` of transaction `t`.
        pub fn set_path(&mut self, t: u32, i: u32, k: i32, ctrl: u8) {
            let a = agent_addr(t) + 0x9c + 4 * i;
            self.city.mem.poke(a, k as i16 as u16);
            self.city.mem.poke(a + 2, ctrl);
        }

        /// `(i16) path[i]` of transaction `t`.
        #[must_use]
        pub fn path(&self, t: u32, i: u32) -> i32 {
            self.city
                .mem
                .read_pod::<u16>(agent_addr(t) + 0x9c + 4 * i)
                .map_or(i32::MIN, |v| i32::from(v as i16))
        }

        /// One-item waypoint queue whose head key is `k`.
        pub fn set_queue_head(&mut self, t: u32, k: i32) {
            let q = QUEUES + t * 0x40;
            self.city.mem.poke(q, 77u32);
            self.city.mem.poke(q + 4, k as u32);
            self.city.mem.poke(agent_addr(t) + 0xd0, q + 12);
        }

        /// Stuck timer of transaction `t`.
        #[must_use]
        pub fn timer(&self, t: u32) -> f32 {
            self.city
                .mem
                .read_pod::<f32>(agent_addr(t) + 0x180)
                .unwrap_or(f32::NAN)
        }

        /// Sets the pool's LPA\* `g` of half-edge `k`.
        pub fn set_g(&mut self, k: i32, g: f32) {
            let base = if k & 1 == 0 { G0 } else { G1 };
            self.city.mem.poke(base + (k as u32 >> 1) * 16 + 8, g);
        }

        fn entry_at(&self, link: u32, dir: usize, i: u32) -> u32 {
            let dv = self
                .city
                .mem
                .read_pod::<DirVehicleVec>(self.city.dir_vec_at(link, dir))
                .unwrap_or_default();
            dv.vec.first + 20 * i
        }

        /// Vehicle entry `i` of `(link, dir)`.
        #[must_use]
        pub fn entry(&self, link: u32, dir: usize, i: u32) -> VehicleOnLink {
            self.city
                .mem
                .read_pod::<VehicleOnLink>(self.entry_at(link, dir, i))
                .unwrap_or_default()
        }

        /// Sets the `pos` of entry `i`.
        pub fn set_pos(&mut self, link: u32, dir: usize, i: u32, pos: f32) {
            let at = self.entry_at(link, dir, i);
            self.city.mem.poke(at, pos);
        }

        /// Sets the transaction index of entry `i`.
        pub fn set_trans(&mut self, link: u32, dir: usize, i: u32, t: i32) {
            let at = self.entry_at(link, dir, i) + 0x10;
            self.city.mem.poke(at, t);
        }

        /// Breaks the `(link, dir)` vehicle vector (`first > last`).
        pub fn corrupt_dir(&mut self, link: u32, dir: usize) {
            let at = self.city.dir_vec_at(link, dir);
            self.city.mem.poke(
                at,
                DirVehicleVec {
                    vec: EngineVec {
                        first: 0x40,
                        last: 0x20,
                        end: 0x80,
                    },
                    extra: 0,
                },
            );
        }

        /// The `+0x110` record vector.
        #[must_use]
        pub fn loads(&self) -> EngineVec {
            self.city
                .mem
                .read_pod::<EngineVec>(VEH + 0x110)
                .unwrap_or_default()
        }

        /// Link lengths (all [`LEN`]).
        #[must_use]
        pub fn lengths(&self) -> Vec<f32> {
            vec![LEN; self.city.link_count() as usize]
        }

        /// The address space.
        #[must_use]
        pub fn mem(&mut self) -> &mut SparseMemory {
            &mut self.city.mem
        }
    }

    impl Default for StopWorld {
        fn default() -> Self {
            Self::new()
        }
    }

    /// Fake `0x733760` / `0x89eed0` (the nudge never calls `FullReplan`).
    /// Allocation-free.
    #[derive(Debug)]
    pub struct FakePoolEngine {
        /// Pool returned by the getter (0 = none).
        pub pool: u32,
        /// Candidate keys.
        pub keys: [i32; 4],
        /// Candidate count.
        pub n: u32,
        /// Pool getter calls.
        pub queries: u32,
    }

    impl FakePoolEngine {
        /// Candidates `(20,0)`, `(30,1)`, U-turn `(LINK,1)`.
        #[must_use]
        pub fn new() -> Self {
            Self {
                pool: POOL,
                keys: [key(20, 0), key(30, 1), key(LINK, 1), -1],
                n: 3,
                queries: 0,
            }
        }
    }

    impl Default for FakePoolEngine {
        fn default() -> Self {
            Self::new()
        }
    }

    impl HystEngine for FakePoolEngine {
        fn get_pool(&mut self, veh: u32, pool_key: u32) -> u32 {
            assert_eq!((veh, pool_key), (VEH, POOL_KEY));
            self.queries += 1;
            self.pool
        }

        fn candidates(
            &mut self,
            pool: u32,
            link: u32,
            dir: u32,
            keys: &mut [i32; 4],
            costs: &mut [f32; 4],
        ) -> u32 {
            assert_eq!((pool, link, dir), (POOL, LINK, 0));
            *keys = self.keys;
            *costs = [f32::NAN; 4];
            self.n
        }

        fn full_replan(&mut self, _call: &ShiftRefillCall, _rec: u32, _allow_u: bool) {
            panic!("the stop-line nudge must never call FullReplan");
        }
    }
}

/// Synthetic Phase 3c (§29.3 / §33) engine state for [`crate::od_persist`]:
/// a cartraffic `cTransportVehicle` with its `veh + 0x64` occupancy map and
/// `veh + 0x1d0` `transIdx -> agent` map, the simulator with transactions
/// (`[sim + 0x166c]`, 200-byte records, cargo maps), the waypoint array
/// (`[sim + 0x2dc]`) and the content DB's `{mID, idx}` vector.
pub mod od {
    use crate::bus_dispatch::{
        BusLayout, MID_BUS_T1, MID_BUS_T2, MID_COACH_T2, MID_SCHOOL_BUS_T1, fnv1_lower,
    };
    use crate::memory::{EngineMemoryExt, SparseMemory};
    use crate::od_persist::{
        CAR_TIER_NAMES, JOBS_NAMES, OdLiveTarget, OdTransChain, RESIDENT_WORKER_NAMES,
        RETURN_MARKER_MIDS, WORKER_CARGO_NAMES, WORKERS_NEEDED_NAMES,
    };
    use crate::profiles::{EA_APP_10_3_6_0, OdPersistLayout};

    /// `cTransportVehicle`.
    pub const VEH: u32 = 0x2100_0000;
    /// `cAgentSimulator`.
    pub const SIM: u32 = 0x2200_0000;
    /// Transaction generation vector storage.
    pub const GENS: u32 = 0x2300_0000;
    /// Transaction records (`[sim + 0x166c]`).
    pub const TRANS: u32 = 0x2400_0000;
    /// Cargo entry storage (`0x40` bytes per transaction).
    pub const CARGO: u32 = 0x2500_0000;
    /// Waypoint array (`[sim + 0x2dc]`).
    pub const WPS: u32 = 0x2600_0000;
    /// Occupancy map buckets.
    pub const OCC_BUCKETS: u32 = 0x2700_0000;
    /// Occupancy map nodes (`0x20` bytes per waypoint).
    pub const OCC_NODES: u32 = 0x2710_0000;
    /// Occupancy records (8 bytes per waypoint).
    pub const OCC_RECS: u32 = 0x2720_0000;
    /// Agent map buckets.
    pub const AGENT_BUCKETS: u32 = 0x2800_0000;
    /// Agent map nodes (`0x200` bytes per transaction, agent at `+4`).
    pub const AGENT_NODES: u32 = 0x2810_0000;
    /// Content DB.
    pub const CONTENT: u32 = 0x2900_0000;
    /// Content DB `{mID, idx}` vector storage.
    pub const MIDS: u32 = 0x2910_0000;
    /// Stop-list entries `{f32 param, i32 wpId}` (8 bytes per waypoint).
    pub const ENTRIES: u32 = 0x2a00_0000;
    /// Units (`[sim + 0x554]`, `0x380` bytes each).
    pub const UNITS: u32 = 0x2b00_0000;
    /// Unit resource-map entries (`0x100` bytes per unit).
    pub const UNIT_RES: u32 = 0x2c00_0000;
    /// Unit waypoint vectors (`0x40` bytes per unit).
    pub const UNIT_WPS: u32 = 0x2c80_0000;
    /// Pool key -> index map (`cartraffic + 0x120`).
    pub const KEYMAP: u32 = 0x2d00_0000;
    /// Pool deque block-pointer array (`node`).
    pub const POOL_NODE: u32 = 0x2d10_0000;
    /// Pool deque blocks (4 pools of `0x108` each per `0x420`).
    pub const POOL_BLOCKS: u32 = 0x2d20_0000;
    /// Per-(pool, end) link-record arrays (`N_LINKS * 20` bytes each).
    pub const POOL_RECS: u32 = 0x2e00_0000;
    /// Per-(pool, end, link) stop-entry arrays (8 entries each).
    pub const POOL_ENTRIES: u32 = 0x2e80_0000;
    /// Per-(pool, end) `g` slot arrays (`N_LINKS * 16` bytes each).
    pub const POOL_G: u32 = 0x2f00_0000;
    /// `rec92` owner (`[veh + 0xc]`).
    pub const REC_OWNER: u32 = 0x3000_0000;
    /// `rec92` records (`0x5c` each).
    pub const RECS: u32 = 0x3010_0000;
    /// Per-trip candidate pool-key vectors (`0x20` bytes each).
    pub const REC_KEYS: u32 = 0x3020_0000;
    /// Scratch for a `FillSlot -> PickNext` call frame, `req` and `uFlag`.
    pub const FRAME: u32 = 0x3100_0000;
    /// Per-agent `+0xcc` stop queues (`0x100` bytes per transaction).
    pub const QUEUES: u32 = 0x3400_0000;
    /// `cEcoTransportEntry` deque block-pointer array.
    pub const TRANSPORT_NODE: u32 = 0x3500_0000;
    /// `cEcoTransportEntry` deque blocks (4 entries of `0xd4` each).
    pub const TRANSPORT_BLOCKS: u32 = 0x3510_0000;
    /// `cEcoTransportEntry` count of the fixture deque.
    pub const N_TRANSPORT: u32 = 10;
    /// `TransportEntry` index of `bust1` (Riverbend: 158).
    pub const BUS_T1_ENTRY: u32 = 3;
    /// `TransportEntry` index of `bust2` (Riverbend: 159).
    pub const BUS_T2_ENTRY: u32 = 6;
    /// `TransportEntry` index of `schoolbust1` (never de-clumped).
    pub const SCHOOL_BUS_ENTRY: u32 = 7;
    /// `TransportEntry` index of `coacht2` (never de-clumped).
    pub const COACH_ENTRY: u32 = 1;
    /// Units.
    pub const N_UNITS: u32 = 32;
    /// Pool keys in the key map (covers Riverbend-like keys such as `717`,
    /// `921`, `1049`, §36.4).
    pub const N_KEYS: u32 = 1536;
    /// Pools (4 blocks of 4).
    pub const N_POOLS: u32 = 16;
    /// Links per pool stop list.
    pub const N_LINKS: u32 = 16;
    /// Transaction slots.
    pub const N_TRANS: u32 = 64;
    /// Waypoint slots.
    pub const N_WPS: u32 = 512;
    /// Occupancy map bucket count.
    pub const OCC_COUNT: u32 = 7;
    /// Agent map bucket count.
    pub const AGENT_COUNT: u32 = 5;
    /// Resource indices the content DB maps `simworkerw1..3` to.
    pub const WORKER_IDS: [u16; 3] = [3001, 3002, 3003];
    /// A non-worker cargo (`simshopperw1`).
    pub const SHOPPER_ID: u16 = 3100;
    /// `carw1..3` (§34.3).
    pub const CAR_IDS: [u16; 3] = [3011, 3012, 3013];
    /// Return markers `2116` / `5516` (§34.3).
    pub const MARKER_IDS: [u16; 2] = [3021, 3022];
    /// `totalresidentworkersw1..3` (§34.1).
    pub const RESIDENT_IDS: [u16; 3] = [3031, 3032, 3033];
    /// `jobsw1..3` (§34.1).
    pub const JOBS_IDS: [u16; 3] = [3041, 3042, 3043];
    /// `workersneededw1..3` (§34.1).
    pub const NEEDED_IDS: [u16; 3] = [3051, 3052, 3053];

    /// The verified 10.3.6.0 target.
    #[must_use]
    pub fn target() -> OdLiveTarget {
        OdLiveTarget {
            layout: EA_APP_10_3_6_0
                .od_persist
                .unwrap_or(OdPersistLayout::EA_10_3_6_0),
            car_handler: super::CARTRAFFIC,
            vehicle_vtable: EA_APP_10_3_6_0.classes[0].vtable,
            chain: OdTransChain::from_bus(&BusLayout::EA_10_3_6_0),
        }
    }

    /// The synthetic world.
    #[derive(Clone, Debug)]
    pub struct OdWorld {
        /// The address space.
        pub mem: SparseMemory,
        occ_linked: Vec<bool>,
        agent_linked: Vec<bool>,
    }

    impl Default for OdWorld {
        fn default() -> Self {
            Self::new()
        }
    }

    impl OdWorld {
        /// Empty city: no trips, no occupancy nodes, all slots live.
        #[must_use]
        pub fn new() -> Self {
            let t = target();
            let (l, c) = (t.layout, t.chain);
            let mut m = SparseMemory::new();
            m.map_zeroed(VEH, 0x400);
            m.poke(VEH, t.vehicle_vtable);
            m.poke(VEH + l.vehicle_handler_offset, t.car_handler);
            m.poke(VEH + c.vehicle_sim_offset, SIM);
            let occ = VEH + l.vehicle_occupancy_offset;
            m.poke(occ + l.occupancy_buckets_offset, OCC_BUCKETS);
            m.poke(occ + l.occupancy_bucket_count_offset, OCC_COUNT);
            m.poke(VEH + l.agent_map_buckets_offset, AGENT_BUCKETS);
            m.poke(VEH + l.agent_map_bucket_count_offset, AGENT_COUNT);
            m.map_zeroed(SIM, 0x1800);
            m.poke(SIM, c.sim_vtable);
            m.poke(SIM + c.sim_trans_gen_vec_offset, GENS);
            m.poke(SIM + c.sim_trans_gen_vec_offset + 4, GENS + N_TRANS * 4);
            m.poke(SIM + c.sim_trans_base_offset, TRANS);
            m.poke(SIM + l.sim_waypoints_offset, WPS);
            m.poke(SIM + c.sim_content_offset, CONTENT);
            m.map_zeroed(GENS, (N_TRANS * 4) as usize);
            for i in 0..N_TRANS {
                m.poke(GENS + i * 4, 2u32);
            }
            m.map_zeroed(TRANS, (N_TRANS * c.trans_stride) as usize);
            m.map_zeroed(CARGO, (N_TRANS * 0x40) as usize);
            m.map_zeroed(WPS, (N_WPS * l.waypoint_stride) as usize);
            m.map_zeroed(OCC_BUCKETS, ((OCC_COUNT + 1) * 4) as usize);
            m.poke(OCC_BUCKETS + OCC_COUNT * 4, u32::MAX); // end sentinel
            m.map_zeroed(OCC_NODES, (N_WPS * 0x20) as usize);
            m.map_zeroed(OCC_RECS, (N_WPS * 8) as usize);
            m.map_zeroed(AGENT_BUCKETS, ((AGENT_COUNT + 1) * 4) as usize);
            m.poke(AGENT_BUCKETS + AGENT_COUNT * 4, u32::MAX);
            m.map_zeroed(AGENT_NODES, (N_TRANS * 0x200) as usize);
            m.map_zeroed(ENTRIES, (N_WPS * 8) as usize);
            for wp in 0..N_WPS {
                m.poke(ENTRIES + wp * 8, wp as f32);
                m.poke(ENTRIES + wp * 8 + l.stop_entry_wp_offset, wp);
            }
            // Content DB: filler resources around the commuter names.
            let mut recs: Vec<(u32, i32)> = (0..40u32)
                .map(|i| (0x1000_0000 + i * 0x0101_0101, 100 + i as i32))
                .collect();
            for (name, id) in WORKER_CARGO_NAMES.iter().zip(WORKER_IDS) {
                recs.push((fnv1_lower(name), i32::from(id)));
            }
            recs.push((fnv1_lower(b"simshopperw1"), i32::from(SHOPPER_ID)));
            for (names, ids) in [
                (CAR_TIER_NAMES, CAR_IDS),
                (RESIDENT_WORKER_NAMES, RESIDENT_IDS),
                (JOBS_NAMES, JOBS_IDS),
                (WORKERS_NEEDED_NAMES, NEEDED_IDS),
            ] {
                for (name, id) in names.iter().zip(ids) {
                    recs.push((fnv1_lower(name), i32::from(id)));
                }
            }
            for (mid, id) in RETURN_MARKER_MIDS.iter().zip(MARKER_IDS) {
                recs.push((*mid, i32::from(id)));
            }
            recs.sort_unstable_by_key(|r| r.0);
            m.map_zeroed(CONTENT, 0x300);
            m.poke(CONTENT, c.content_vtable);
            // `cEcoTransportEntry` deque (`content + 0x284 .. + 0x294`).
            let b = BusLayout::EA_10_3_6_0;
            let (stride, per) = (b.transport_entry_stride, b.transport_entry_block_len);
            let blocks = N_TRANSPORT.div_ceil(per);
            m.map_zeroed(TRANSPORT_NODE, ((blocks + 1) * 4) as usize);
            m.map_zeroed(TRANSPORT_BLOCKS, ((blocks + 1) * per * stride) as usize);
            for k in 0..=blocks {
                m.poke(TRANSPORT_NODE + k * 4, TRANSPORT_BLOCKS + k * per * stride);
            }
            for i in 0..N_TRANSPORT {
                let mid = match i {
                    BUS_T1_ENTRY => MID_BUS_T1,
                    BUS_T2_ENTRY => MID_BUS_T2,
                    SCHOOL_BUS_ENTRY => MID_SCHOOL_BUS_T1,
                    COACH_ENTRY => MID_COACH_T2,
                    _ => 0x0bad_0000 + i,
                };
                let e = TRANSPORT_BLOCKS + i * stride;
                m.poke(e + b.transport_entry_mid_offset, mid);
            }
            let iter = |at: u32, idx: u32, m: &mut SparseMemory| {
                let first = TRANSPORT_BLOCKS + (idx / per) * per * stride;
                m.poke(at, first + (idx % per) * stride);
                m.poke(at + 4, first);
                m.poke(at + 8, first + per * stride);
                m.poke(at + 12, TRANSPORT_NODE + (idx / per) * 4);
            };
            iter(CONTENT + b.transport_entries_begin_offset, 0, &mut m);
            iter(
                CONTENT + b.transport_entries_end_offset,
                N_TRANSPORT,
                &mut m,
            );
            m.poke(CONTENT + l.content_mid_vec_offset, MIDS);
            m.poke(
                CONTENT + l.content_mid_vec_offset + 4,
                MIDS + recs.len() as u32 * 8,
            );
            m.map_zeroed(MIDS, recs.len() * 8);
            for (i, (mid, idx)) in recs.into_iter().enumerate() {
                m.poke(MIDS + i as u32 * 8, mid);
                m.poke(MIDS + i as u32 * 8 + 4, idx);
            }
            // Units: none active yet.
            m.poke(SIM + l.sim_units_offset, UNITS);
            m.poke(
                SIM + l.sim_units_end_offset,
                UNITS + N_UNITS * l.unit_stride,
            );
            m.map_zeroed(UNITS, (N_UNITS * l.unit_stride) as usize);
            m.map_zeroed(UNIT_RES, (N_UNITS * 0x100) as usize);
            m.map_zeroed(UNIT_WPS, (N_UNITS * 0x40) as usize);
            // Pools: key map all -1, a 4-block deque starting at block 0.
            m.poke(VEH + l.vehicle_pool_keymap_offset, KEYMAP);
            m.poke(VEH + l.vehicle_pool_keymap_offset + 4, KEYMAP + N_KEYS * 4);
            m.map_zeroed(KEYMAP, (N_KEYS * 4) as usize);
            for k in 0..N_KEYS {
                m.poke(KEYMAP + k * 4, -1i32);
            }
            let it = VEH + l.vehicle_pool_deque_iter_offset;
            m.poke(it, POOL_BLOCKS);
            m.poke(it + 4, POOL_BLOCKS);
            m.poke(it + 8, POOL_BLOCKS + 4 * l.pool_stride);
            m.poke(it + 12, POOL_NODE);
            m.map_zeroed(POOL_NODE, 16);
            m.map_zeroed(POOL_BLOCKS, (N_POOLS * l.pool_stride) as usize);
            for b in 0..N_POOLS / 4 {
                m.poke(POOL_NODE + b * 4, POOL_BLOCKS + b * 4 * l.pool_stride);
            }
            m.map_zeroed(POOL_RECS, (N_POOLS * 2 * N_LINKS * 20) as usize);
            m.map_zeroed(POOL_ENTRIES, (N_POOLS * 2 * N_LINKS * 64) as usize);
            m.map_zeroed(POOL_G, (N_POOLS * 2 * N_LINKS * 16) as usize);
            // rec92 vector: one record per transaction slot.
            m.poke(VEH + l.rec92_owner_offset, REC_OWNER);
            m.map_zeroed(REC_OWNER, 0x40);
            m.poke(REC_OWNER + l.rec92_vec_offset, RECS);
            m.poke(
                REC_OWNER + l.rec92_vec_offset + 4,
                RECS + N_TRANS * l.rec92_stride,
            );
            m.map_zeroed(RECS, (N_TRANS * l.rec92_stride) as usize);
            m.map_zeroed(REC_KEYS, (N_TRANS * 0x20) as usize);
            m.map_zeroed(FRAME, 0x200);
            m.map_zeroed(QUEUES, (N_TRANS * 0x100) as usize);
            Self {
                mem: m,
                occ_linked: vec![false; N_WPS as usize],
                agent_linked: vec![false; N_TRANS as usize],
            }
        }

        /// Pool `pi` (deque slot) address.
        #[must_use]
        pub fn pool_addr(pi: u32) -> u32 {
            POOL_BLOCKS + pi * target().layout.pool_stride
        }

        /// Pool index `pi` serves `key`, with `free` citywide capacity
        /// (`pool + 0x30`). Also sets the pool's vtable and `g` vectors.
        pub fn add_pool(&mut self, key: u32, pi: u32, free: i32) {
            let l = target().layout;
            let pool = Self::pool_addr(pi);
            self.mem.poke(KEYMAP + key * 4, pi as i32);
            self.mem.poke(pool, l.pool_vtable);
            self.mem.poke(pool + l.pool_free_capacity_offset, free);
            for end in 0..2u32 {
                let v = pool + l.pool_stop_lists_offset + end * l.pool_stop_list_end_stride;
                let recs = POOL_RECS + (pi * 2 + end) * N_LINKS * 20;
                self.mem.poke(v, recs);
                self.mem.poke(v + 4, recs + N_LINKS * 20);
                // `g` slots (hyst layout `pool + 0xcc / 0xdc`, 16-byte slots).
                let g = POOL_G + (pi * 2 + end) * N_LINKS * 16;
                self.mem.poke(pool + 0xcc + end * 0x10, g);
                self.mem
                    .poke(pool + 0xcc + end * 0x10 + 4, g + N_LINKS * 16);
            }
        }

        /// Pool `pi` lists waypoint `wp` on `(link, end)`; the waypoint
        /// record gets `+0 = key`, `+4 = unit`.
        pub fn add_stop(&mut self, key: u32, pi: u32, link: u32, end: u32, wp: u32, unit: u32) {
            let l = target().layout;
            let rec = POOL_RECS + ((pi * 2 + end) * N_LINKS + link) * 20;
            let entries = POOL_ENTRIES + ((pi * 2 + end) * N_LINKS + link) * 64;
            let count = self.mem.read_pod::<i32>(rec).unwrap_or(0).max(0) as u32;
            let e = entries + count * 8;
            self.mem.poke(e, 0.5f32);
            self.mem.poke(e + 4, wp);
            self.mem.poke(rec, (count + 1) as i32);
            self.mem.poke(rec + 4, entries);
            self.mem.poke(rec + 8, e + 8);
            let w = WPS + wp * l.waypoint_stride;
            self.mem.poke(w + l.waypoint_pool_key_offset, key);
            self.mem.poke(w + l.waypoint_unit_offset, unit);
        }

        /// Sets the stop count of pool `pi`'s `(link, end)` record (`0`
        /// hides its waypoints from the roster's pool map, e.g. a shift
        /// that has not opened yet; restoring the count lists them again).
        pub fn set_stop_count(&mut self, pi: u32, link: u32, end: u32, count: i32) {
            let rec = POOL_RECS + ((pi * 2 + end) * N_LINKS + link) * 20;
            self.mem.poke(rec, count);
        }

        /// Pool `g` of half-edge `key` in pool `pi`.
        pub fn set_pool_g(&mut self, pi: u32, he: i32, g: f32) {
            let he = he as u32;
            let at = POOL_G + ((pi * 2 + (he & 1)) * N_LINKS + (he >> 1)) * 16 + 8;
            self.mem.poke(at, g);
        }

        /// Active unit `u` with resource entries `(res, amount, cap)` and
        /// waypoint ids `wps`.
        pub fn add_unit(&mut self, u: u32, res: &[(u16, i32, i32)], wps: &[u32]) {
            let l = target().layout;
            let unit = UNITS + u * l.unit_stride;
            self.mem.poke(unit + l.unit_active_offset, 1u8);
            let rb = UNIT_RES + u * 0x100;
            for (i, &(r, amount, cap)) in res.iter().enumerate() {
                let e = rb + i as u32 * 12;
                self.mem.poke(e, u32::from(r));
                self.mem.poke(e + 4, amount);
                self.mem.poke(e + 8, cap);
            }
            let map = unit + l.unit_resource_map_offset;
            self.mem.poke(map, rb);
            self.mem.poke(map + 4, rb + res.len() as u32 * 12);
            let wb = UNIT_WPS + u * 0x40;
            for (i, &wp) in wps.iter().enumerate() {
                self.mem.poke(wb + i as u32 * 8, wp);
                self.mem.poke(wb + i as u32 * 8 + 4, 0u32);
            }
            let wv = unit + l.unit_waypoints_offset;
            self.mem.poke(wv, wb);
            self.mem.poke(wv + 4, wb + wps.len() as u32 * 8);
        }

        /// `rec92` of trip `idx`: candidate keys and the current key.
        pub fn set_rec_keys(&mut self, idx: u32, keys: &[u32], current: u32) {
            let l = target().layout;
            let rec = RECS + idx * l.rec92_stride;
            let kb = REC_KEYS + idx * 0x20;
            for (i, &k) in keys.iter().enumerate() {
                self.mem.poke(kb + i as u32 * 4, k);
            }
            self.mem.poke(rec + l.rec92_keys_vec_offset, kb);
            self.mem.poke(
                rec + l.rec92_keys_vec_offset + 4,
                kb + keys.len() as u32 * 4,
            );
            self.mem.poke(rec + l.rec92_pool_key_offset, current);
        }

        /// The agent's `path[0]` key (`agent + 0x9c`).
        pub fn set_path0(&mut self, idx: u32, key: i16) {
            let l = target().layout;
            self.mem
                .poke(Self::agent(idx) + l.agent_path_key_offset, key as u16);
        }

        /// A `FillSlot -> PickNext` frame at [`FRAME`] for trip `idx`'s
        /// agent: returns `(frame, u_flag ptr)`; `req` (`FRAME + 0x100`)
        /// carries `idx` at `+0x10`.
        pub fn pick_frame(&mut self, idx: u32, slot: u32, pool: u32) -> (u32, u32) {
            let l = target().layout;
            let req = FRAME + 0x100;
            let u_flag = FRAME + 0x180;
            self.mem
                .poke(FRAME + l.fill_slot_frame_agent_offset, Self::agent(idx));
            self.mem.poke(FRAME + l.fill_slot_frame_idx_offset, slot);
            self.mem.poke(FRAME + l.fill_slot_frame_pool_offset, pool);
            self.mem.poke(FRAME + l.fill_slot_frame_req_offset, req);
            self.mem.poke(req + 0x10, idx);
            self.mem.poke(u_flag, 0u8);
            (FRAME, u_flag)
        }

        /// Waypoint `wp` with `cap` places, `reserved` of them taken (links
        /// its occupancy node on first use).
        pub fn set_waypoint(&mut self, wp: u32, cap: i32, reserved: i32) {
            let l = target().layout;
            self.mem.poke(
                WPS + wp * l.waypoint_stride + l.waypoint_capacity_offset,
                cap,
            );
            let rec = OCC_RECS + wp * 8;
            self.mem.poke(rec + l.occupancy_reserved_offset, reserved);
            if !self.occ_linked[wp as usize] {
                self.occ_linked[wp as usize] = true;
                let node = OCC_NODES + wp * 0x20;
                let bucket = OCC_BUCKETS + (wp % OCC_COUNT) * 4;
                let head = self.mem.read_pod::<u32>(bucket).unwrap_or(0);
                self.mem.poke(node + l.occupancy_node_key_offset, wp);
                self.mem.poke(node + l.occupancy_node_value_offset, rec);
                self.mem.poke(node + l.occupancy_node_next_offset, head);
                self.mem.poke(bucket, node);
            }
        }

        /// Car trip `idx` from `src_unit` created at `tick` carrying
        /// `cargo` (`(resource idx, amount)`), with its agent in the map.
        pub fn add_trip(&mut self, idx: u32, src_unit: u32, tick: u32, cargo: &[(u16, i32)]) {
            let t = target();
            let l = t.layout;
            let tr = TRANS + idx * t.chain.trans_stride;
            self.mem.poke(tr + l.trans_handler_offset, t.car_handler);
            self.mem.poke(tr + l.trans_source_unit_offset, src_unit);
            self.mem.poke(tr + l.trans_created_tick_offset, tick);
            let eb = CARGO + idx * 0x40;
            for (i, &(res, amount)) in cargo.iter().enumerate() {
                let e = eb + i as u32 * l.resource_entry_stride;
                self.mem.poke(e, res);
                self.mem.poke(e + l.resource_entry_amount_offset, amount);
            }
            self.mem.poke(tr + l.trans_cargo_map_offset, eb);
            self.mem.poke(
                tr + l.trans_cargo_map_offset + 4,
                eb + cargo.len() as u32 * l.resource_entry_stride,
            );
            if !self.agent_linked[idx as usize] {
                self.agent_linked[idx as usize] = true;
                let node = AGENT_NODES + idx * 0x200;
                let bucket = AGENT_BUCKETS + (idx % AGENT_COUNT) * 4;
                let head = self.mem.read_pod::<u32>(bucket).unwrap_or(0);
                self.mem.poke(node, idx);
                self.mem
                    .poke(node + l.agent_node_value_offset, l.agent_vtable);
                self.mem.poke(node + l.agent_node_next_offset, head);
                self.mem.poke(bucket, node);
                // A moving car (speed > 1, stuck timer counting down), so
                // `PickNext` steering is never mistaken for a stuck re-plan.
                self.set_motion(idx, 10.0, 4.0);
            }
        }

        /// Trip `idx`'s agent speed (`agent + 0x15c`) and stuck timer
        /// (`agent + 0x180`), setting the continuous standstill (`+0x184`)
        /// to `15.0` (a normal red light: vanilla escape, pin kept) when
        /// stopped at the re-arm or with the timer expired (`speed <= 1.0
        /// && (stuck_timer == 5.0 || stuck_timer <= 0.0)`) and `0.0`
        /// otherwise; override with [`Self::set_stopped_elapsed`].
        pub fn set_motion(&mut self, idx: u32, speed: f32, stuck_timer: f32) {
            let h = crate::profiles::HystLayout::EA_10_3_6_0;
            let a = Self::agent(idx);
            self.mem.poke(a + h.agent_speed_offset, speed);
            self.mem.poke(a + h.agent_stuck_timer_offset, stuck_timer);
            let elapsed = if speed <= 1.0
                && (stuck_timer.to_bits() == h.stuck_timer_rearm_bits || stuck_timer <= 0.0)
            {
                15.0f32
            } else {
                0.0f32
            };
            self.mem.poke(a + h.agent_stuck_timer_offset + 4, elapsed);
        }

        /// Sets trip `idx`'s continuous standstill (`agent + 0x184`).
        pub fn set_stopped_elapsed(&mut self, idx: u32, elapsed: f32) {
            let h = crate::profiles::HystLayout::EA_10_3_6_0;
            let a = Self::agent(idx);
            self.mem.poke(a + h.agent_stuck_timer_offset + 4, elapsed);
        }

        /// City-bus (or other transport) trip `idx` created at `tick`:
        /// `trans + 0x00 = entry`, no cargo, an empty `agent + 0xcc` queue.
        pub fn add_transport_trip(&mut self, idx: u32, entry: u32, tick: u32) {
            self.add_trip(idx, 0, tick, &[]);
            self.mem
                .poke(TRANS + idx * target().chain.trans_stride, entry);
            self.set_queue(idx, &[]);
        }

        /// Trip `idx`'s `agent + 0xcc` queue: `{wpId, linkEnd, n}` items
        /// with the given waypoint ids.
        pub fn set_queue(&mut self, idx: u32, wps: &[u32]) {
            let l = target().layout;
            let q = Self::agent(idx) + l.agent_waypoint_queue_offset;
            let b = QUEUES + idx * 0x100;
            for (i, &wp) in wps.iter().enumerate() {
                let e = b + i as u32 * 12;
                self.mem.poke(e, wp);
                self.mem.poke(e + 4, 0i32);
                self.mem.poke(e + 8, 10u32);
            }
            self.mem.poke(q, b);
            self.mem.poke(q + 4, b + wps.len() as u32 * 12);
        }

        /// The agent of trip `idx` (`node + 4`).
        #[must_use]
        pub const fn agent(idx: u32) -> u32 {
            AGENT_NODES + idx * 0x200 + 4
        }

        /// The stop-list entry for waypoint `wp`.
        #[must_use]
        pub const fn entry(wp: u32) -> u32 {
            ENTRIES + wp * 8
        }

        /// Marks transaction slot `idx` free (generation bit 0).
        pub fn free_slot(&mut self, idx: u32) {
            self.mem.poke(GENS + idx * 4, 3u32);
        }
    }

    /// §36.4 Riverbend-like purpose-typed car pools on [`typed::ring_graph`]:
    /// mixed `717`, job pools `198` / `921`, home pools `591` / `433` /
    /// `902` / `912`, the empty `304` and the regional funnel `1049`.
    pub mod typed {
        use super::{CAR_IDS, JOBS_IDS, MARKER_IDS, NEEDED_IDS, OdWorld, RESIDENT_IDS, WORKER_IDS};
        use traffic_solver::graph::{EdgeSpec, RoadGraph, TopologyEditor};

        /// Residence: 4 W1 workers (half-edge 0).
        pub const H1: u32 = 1;
        /// Residence: 2 W2 workers (half-edge 6).
        pub const H2: u32 = 2;
        /// Workplace: 2 W1 jobs, waypoints in `717` (primary) and `198`.
        pub const J1: u32 = 11;
        /// Workplace: 2 W1 jobs, waypoints in `717` (primary) and `921`.
        pub const J2: u32 = 12;
        /// Workplace: 10 W1 jobs, only in the mixed `717` (never offered).
        pub const J3: u32 = 13;
        /// Owner of the regional funnel waypoint (no roster role).
        pub const FUNNEL: u32 = 20;

        /// Mixed pool (homes and jobs).
        pub const K_MIXED: u32 = 717;
        /// Job pool A.
        pub const K_JOB_A: u32 = 198;
        /// Job pool B.
        pub const K_JOB_B: u32 = 921;
        /// Home pool offered as the outbound fallback.
        pub const K_RES_FALLBACK: u32 = 591;
        /// Return-home pool A.
        pub const K_RET_A: u32 = 433;
        /// Return-home pool B.
        pub const K_RET_B: u32 = 902;
        /// Home pool of `2677` (home-to-home) trips.
        pub const K_RES_OTHER: u32 = 912;
        /// Live pool without waypoints.
        pub const K_EMPTY: u32 = 304;
        /// Regional funnel.
        pub const K_FUNNEL: u32 = 1049;

        /// `H1` in `717`.
        pub const H1_MIXED: u32 = 121;
        /// `H1` in `591`.
        pub const H1_FALLBACK: u32 = 101;
        /// `H1` in `433`.
        pub const H1_RET: u32 = 111;
        /// `H1` in `912`.
        pub const H1_OTHER: u32 = 131;
        /// `H2` in `717`.
        pub const H2_MIXED: u32 = 122;
        /// `H2` in `591`.
        pub const H2_FALLBACK: u32 = 102;
        /// `H2` in `902`.
        pub const H2_RET: u32 = 112;
        /// `J1` in `717`.
        pub const J1_MIXED: u32 = 201;
        /// `J1` in `198`.
        pub const J1_JOB: u32 = 211;
        /// `J2` in `717`.
        pub const J2_MIXED: u32 = 202;
        /// `J2` in `921`.
        pub const J2_JOB: u32 = 212;
        /// `J3` in `717`.
        pub const J3_MIXED: u32 = 203;
        /// The funnel's waypoint in `1049`.
        pub const FUNNEL_WP: u32 = 301;

        /// Outbound W1 commute cargo (`carw1` + `simworkerw1`).
        pub const OUT_W1: [(u16, i32); 2] = [(CAR_IDS[0], 1), (WORKER_IDS[0], 1)];
        /// Outbound W2 cargo (`carw2` + `simworkerw2`).
        pub const OUT_W2: [(u16, i32); 2] = [(CAR_IDS[1], 1), (WORKER_IDS[1], 1)];
        /// Return-home W1 cargo (`carw1` + `2116` + `5516`).
        pub const RET_W1: [(u16, i32); 3] =
            [(CAR_IDS[0], 1), (MARKER_IDS[0], 1), (MARKER_IDS[1], 1)];

        /// Pool keys in deque-slot order.
        pub const POOLS: [u32; 9] = [
            K_MIXED,
            K_JOB_A,
            K_JOB_B,
            K_RES_FALLBACK,
            K_RET_A,
            K_RET_B,
            K_RES_OTHER,
            K_EMPTY,
            K_FUNNEL,
        ];

        /// Deque slot of pool `key`.
        #[must_use]
        pub fn slot(key: u32) -> u32 {
            POOLS.iter().position(|&k| k == key).expect("fixture pool") as u32
        }

        /// Ring n0 -> n1 -> n2 -> n3 -> n0 (links 0..3, both directions)
        /// plus the diagonal n0 <-> n2 (link 4); identity half-edges.
        #[must_use]
        pub fn ring_graph() -> RoadGraph {
            let mut ed = TopologyEditor::new(1);
            let n: Vec<_> = [(0.0, 0.0), (100.0, 0.0), (100.0, 100.0), (0.0, 100.0)]
                .iter()
                .map(|&(x, y)| ed.add_node(x, y).unwrap())
                .collect();
            for (a, b) in [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)] {
                ed.add_edge(EdgeSpec::road(n[a], n[b], 100.0, 50)).unwrap();
                ed.add_edge(EdgeSpec::road(n[b], n[a], 100.0, 50)).unwrap();
            }
            ed.freeze().unwrap()
        }

        /// Lays the pools, stops, units and free waypoints into `w`.
        pub fn build(w: &mut OdWorld) {
            for (pi, &key) in POOLS.iter().enumerate() {
                w.add_pool(key, pi as u32, if key == K_EMPTY { 0 } else { 10 });
            }
            // (key, link, end, wp, owner)
            let stops = [
                (K_MIXED, 0, 0, H1_MIXED, H1),
                (K_RES_FALLBACK, 0, 0, H1_FALLBACK, H1),
                (K_RET_A, 0, 0, H1_RET, H1),
                (K_RES_OTHER, 0, 0, H1_OTHER, H1),
                (K_MIXED, 3, 0, H2_MIXED, H2),
                (K_RES_FALLBACK, 3, 0, H2_FALLBACK, H2),
                (K_RET_B, 3, 0, H2_RET, H2),
                (K_MIXED, 1, 0, J1_MIXED, J1),
                (K_JOB_A, 1, 0, J1_JOB, J1),
                (K_MIXED, 2, 0, J2_MIXED, J2),
                (K_JOB_B, 2, 0, J2_JOB, J2),
                (K_MIXED, 4, 0, J3_MIXED, J3),
                (K_FUNNEL, 4, 1, FUNNEL_WP, FUNNEL),
            ];
            for (key, link, end, wp, owner) in stops {
                w.add_stop(key, slot(key), link, end, wp, owner);
                w.set_waypoint(wp, 8, 1);
            }
            w.add_unit(
                H1,
                &[(RESIDENT_IDS[0], 4, 4)],
                &[H1_MIXED, H1_FALLBACK, H1_RET, H1_OTHER],
            );
            w.add_unit(
                H2,
                &[(RESIDENT_IDS[1], 2, 2)],
                &[H2_MIXED, H2_FALLBACK, H2_RET],
            );
            // `jobsw1` capacity = the unit's job count (the roster sizes
            // workplaces on capacity, like homes).
            let job = |n: i32| [(JOBS_IDS[0], n, n), (NEEDED_IDS[0], 1, 100)];
            w.add_unit(J1, &job(2), &[J1_MIXED, J1_JOB]);
            w.add_unit(J2, &job(2), &[J2_MIXED, J2_JOB]);
            w.add_unit(J3, &job(10), &[J3_MIXED]);
        }
    }
}
