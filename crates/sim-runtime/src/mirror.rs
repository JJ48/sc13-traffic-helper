//! Typed, read-only engine mirror (Phase 1 §10 / §12 layouts).
//!
//! * `#[repr(C)]` views of the shared road graph, the per-link live load
//!   records and the MSVC `std::vector` headers, with compile-time size
//!   checks. Engine pointers are stored as `u32` (32-bit process), so the
//!   views have the same layout on every host and test anywhere.
//! * [`TransportView`] / [`read_graph`] / [`read_link_loads`]: validated reads
//!   through [`EngineMemory`]. Every vector is bounds- and alignment-checked
//!   and the per-link vectors must agree on the link count (graph links,
//!   lengths, live loads and both extra-cost vectors), which is how a layout
//!   drift is caught at runtime instead of corrupting memory.
//! * [`RoadMirror`]: keeps a `traffic_solver` [`TopologyEditor`] /
//!   [`RoadGraph`] in step with the engine graph using the mirror contract
//!   (`mark_dirty` → one [`traffic_solver::graph::EditBatch`] → `clear_dirty` → freeze), external keys
//!   `(link << 1) | dir` and in-place `update_edge` for length-only changes.
//!
//! Assumptions still to confirm live (flagged in the 2a review notes):
//! direction 0 (`+0x18` loads, `+0x84` extra cost) is `nodeA → nodeB`, node
//! `y` is height (the plan position is `(x, z)`), and the 4th word of the
//! 16-byte per-direction vehicle vector header is unused.

use core::mem::size_of;

use traffic_solver::graph::{
    ClassMask, EdgeHandle, EdgeSpec, GraphError, NodeId, RoadGraph, TopologyEditor,
};

use crate::memory::{EngineMemory, EngineMemoryExt, Pod};
use crate::profiles::{GraphLayout, PenaltyWriterLayout, TransportLayout};

/// MSVC (release) `std::vector<T>` header: `{first, last, end_of_storage}`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EngineVec {
    /// First element.
    pub first: u32,
    /// One past the last element.
    pub last: u32,
    /// One past the allocation.
    pub end: u32,
}

/// Graph node `{x, y, z}` (`graph+0x20`, 12 bytes). `y` is height.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GraphNode {
    /// World x.
    pub x: f32,
    /// World y (height).
    pub y: f32,
    /// World z.
    pub z: f32,
}

/// Graph link (`graph+0x7c`, 28 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct GraphLink {
    /// Start node index.
    pub node_a: i32,
    /// End node index.
    pub node_b: i32,
    /// Link-end table index at A.
    pub end_a: i32,
    /// Link-end table index at B.
    pub end_b: i32,
    /// Connection table index at A.
    pub conn_a: i32,
    /// Connection table index at B.
    pub conn_b: i32,
    /// Segment index (`< 0` = none; checked by `UpdateVertex`).
    pub segment: i32,
}

/// Road segment (`graph+0xd0`, 24 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct GraphSegment {
    /// Road type (`< 256`; bit index into each pool's class mask).
    pub road_type: i32,
    /// First link.
    pub first_link: i32,
    /// Last link.
    pub last_link: i32,
    /// Link count.
    pub link_count: i32,
    /// Always `-1` in captures.
    pub reserved: [i32; 2],
}

/// Per-direction vehicle vector header inside a load record (16 bytes:
/// `{first, last, end}` + one unverified word).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DirVehicleVec {
    /// Vector header.
    pub vec: EngineVec,
    /// Unverified trailing word.
    pub extra: u32,
}

/// Live per-link load record (`cTransportVehicle+0x110`, 56 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LinkLoadRecord {
    /// Unmapped header words.
    pub head: [u32; 6],
    /// Direction 0 (`+0x18`) and direction 1 (`+0x28`) vehicle vectors.
    pub dirs: [DirVehicleVec; 2],
}

/// One vehicle on a link direction (20 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct VehicleOnLink {
    /// Position along the link (0–1).
    pub pos: f32,
    /// Second position value (head/tail or previous).
    pub pos_b: f32,
    /// Third word (`+0x08`), historically read as "speed".
    ///
    /// **WARNING (Phase 1 §25):** this is the *lateral lane coordinate*
    /// (`0.5 / 1.5 / 2.5`), **not** a speed. Real vehicle speed lives at
    /// `cVehicleAgent + 0x15c` (reached through the `cartraffic + 0x1d0`
    /// agent hash map). The field name is kept for API compatibility.
    pub speed: f32,
    /// Fourth word (`+0x0c`; previous lateral lane coordinate, see `speed`).
    pub speed_b: f32,
    /// Agent index.
    pub agent: i32,
}

// SAFETY: all-integer / all-f32 #[repr(C)] structs without padding.
unsafe impl Pod for EngineVec {}
// SAFETY: as above.
unsafe impl Pod for GraphNode {}
// SAFETY: as above.
unsafe impl Pod for GraphLink {}
// SAFETY: as above.
unsafe impl Pod for GraphSegment {}
// SAFETY: as above.
unsafe impl Pod for DirVehicleVec {}
// SAFETY: as above.
unsafe impl Pod for LinkLoadRecord {}
// SAFETY: as above.
unsafe impl Pod for VehicleOnLink {}

const _: () = assert!(size_of::<EngineVec>() == 12);
const _: () = assert!(size_of::<GraphNode>() == 12);
const _: () = assert!(size_of::<GraphLink>() == 28);
const _: () = assert!(size_of::<GraphSegment>() == 24);
const _: () = assert!(size_of::<DirVehicleVec>() == 16);
const _: () = assert!(size_of::<LinkLoadRecord>() == 56);
const _: () = assert!(core::mem::offset_of!(LinkLoadRecord, dirs) == 0x18);
const _: () = assert!(size_of::<VehicleOnLink>() == 20);

/// Upper bounds that keep a corrupted header from triggering huge reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    /// Max graph nodes.
    pub max_nodes: u32,
    /// Max graph links.
    pub max_links: u32,
    /// Max segments.
    pub max_segments: u32,
    /// Max vehicles on one link direction.
    pub max_vehicles_per_dir: u32,
}

impl Default for Limits {
    fn default() -> Self {
        // 8 km maps are ~16x Riverbend's 429 links; leave generous headroom.
        Self {
            max_nodes: 1 << 18,
            max_links: 1 << 18,
            max_segments: 1 << 18,
            max_vehicles_per_dir: 4096,
        }
    }
}

/// Mirror read / sync failure.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MirrorError {
    /// Memory at this address was unreadable.
    Unreadable(u32),
    /// `this` does not carry the profile's vtable.
    WrongVtable {
        /// Expected vtable.
        expected: u32,
        /// Found value.
        found: u32,
    },
    /// A `std::vector` header is malformed.
    BadVector(&'static str),
    /// A vector exceeds [`Limits`].
    TooLarge(&'static str),
    /// Two vectors that must be parallel disagree.
    CountMismatch {
        /// Vector name.
        what: &'static str,
        /// Expected element count.
        expected: u32,
        /// Found element count.
        found: u32,
    },
    /// The solver graph rejected the mirror (should not happen).
    Graph(GraphError),
}

impl From<GraphError> for MirrorError {
    fn from(e: GraphError) -> Self {
        Self::Graph(e)
    }
}

impl EngineVec {
    /// Validated element count for element type `T`.
    ///
    /// # Errors
    /// [`MirrorError::BadVector`] (order, alignment, element size) or
    /// [`MirrorError::TooLarge`].
    pub fn count<T>(&self, what: &'static str, max: u32) -> Result<u32, MirrorError> {
        let elem = size_of::<T>() as u32;
        if self.first == 0 && self.last == 0 && self.end == 0 {
            return Ok(0);
        }
        if self.first == 0
            || self.first > self.last
            || self.last > self.end
            || !self.first.is_multiple_of(4)
            || !(self.last - self.first).is_multiple_of(elem)
        {
            return Err(MirrorError::BadVector(what));
        }
        let n = (self.last - self.first) / elem;
        if n > max {
            return Err(MirrorError::TooLarge(what));
        }
        Ok(n)
    }

    /// Reads all elements into `out` (resized; no allocation once warm).
    ///
    /// # Errors
    /// As [`EngineVec::count`], or [`MirrorError::Unreadable`].
    pub fn read_into<T: Pod + Default>(
        &self,
        mem: &impl EngineMemory,
        what: &'static str,
        max: u32,
        out: &mut Vec<T>,
    ) -> Result<u32, MirrorError> {
        let n = self.count::<T>(what, max)?;
        out.resize(n as usize, T::default());
        if !mem.read_slice(self.first, out) {
            return Err(MirrorError::Unreadable(self.first));
        }
        Ok(n)
    }
}

fn read_vec(mem: &impl EngineMemory, addr: u32) -> Result<EngineVec, MirrorError> {
    mem.read_pod::<EngineVec>(addr)
        .ok_or(MirrorError::Unreadable(addr))
}

/// Validated view of one live `SC::cTransportVehicle`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TransportView {
    /// Object address (`this`).
    pub addr: u32,
    /// Extra-cost vectors per direction (`+0x84`, `+0x94`).
    pub extra: [EngineVec; 2],
    /// Road graph address.
    pub graph: u32,
    /// Per-link load records (`+0x110`).
    pub loads: EngineVec,
    /// Last synced graph revision (`+0xd8`, diagnostic).
    pub synced_revision: u32,
    /// Road-network geometry pointer (`+0xdc`: signal records; `0` if absent).
    pub geom: u32,
    /// Link count shared by `extra[0]`, `extra[1]` and `loads`.
    pub link_count: u32,
}

impl TransportView {
    /// Reads and validates the transport object at `addr`.
    ///
    /// # Errors
    /// [`MirrorError`] on a wrong vtable, malformed vectors or a link count
    /// mismatch between the extra-cost and load vectors.
    pub fn read(
        mem: &impl EngineMemory,
        layout: &TransportLayout,
        addr: u32,
        expected_vtable: u32,
        limits: &Limits,
    ) -> Result<Self, MirrorError> {
        let vt = mem
            .read_pod::<u32>(addr)
            .ok_or(MirrorError::Unreadable(addr))?;
        if vt != expected_vtable {
            return Err(MirrorError::WrongVtable {
                expected: expected_vtable,
                found: vt,
            });
        }
        let extra = [
            read_vec(mem, addr.wrapping_add(layout.extra_cost[0]))?,
            read_vec(mem, addr.wrapping_add(layout.extra_cost[1]))?,
        ];
        let loads = read_vec(mem, addr.wrapping_add(layout.link_loads))?;
        let graph_at = addr.wrapping_add(layout.graph_ptr);
        let graph = mem
            .read_pod::<u32>(graph_at)
            .ok_or(MirrorError::Unreadable(graph_at))?;
        let rev_at = addr.wrapping_add(layout.synced_revision);
        let synced_revision = mem
            .read_pod::<u32>(rev_at)
            .ok_or(MirrorError::Unreadable(rev_at))?;
        let geom_at = addr.wrapping_add(layout.geom_ptr);
        let geom = mem
            .read_pod::<u32>(geom_at)
            .ok_or(MirrorError::Unreadable(geom_at))?;
        if geom != 0 && !geom.is_multiple_of(4) {
            return Err(MirrorError::BadVector("geom pointer"));
        }
        let n = loads.count::<LinkLoadRecord>("link loads", limits.max_links)?;
        for (d, what) in [(0, "extra cost dir 0"), (1, "extra cost dir 1")] {
            let m = extra[d].count::<f32>(what, limits.max_links)?;
            if m != n {
                return Err(MirrorError::CountMismatch {
                    what,
                    expected: n,
                    found: m,
                });
            }
        }
        if graph == 0 || !graph.is_multiple_of(4) {
            return Err(MirrorError::BadVector("graph pointer"));
        }
        Ok(Self {
            addr,
            extra,
            graph,
            loads,
            synced_revision,
            geom,
            link_count: n,
        })
    }

    /// Address of the extra cost of `(link, dir)`.
    #[must_use]
    pub fn extra_addr(&self, link: u32, dir: usize) -> Option<u32> {
        let v = self.extra.get(dir)?;
        (link < self.link_count).then(|| v.first.wrapping_add(link.wrapping_mul(4)))
    }
}

/// Validated view of the slot-63 notify records (`cTransportVehicle
/// +0x188/+0x198`, 12-byte entries `{f32 ratio @0; i32 stamp @4; u8
/// changed @8}`, Phase 1 §24.1, §25 `[V]`) plus a snapshot of the cyclic
/// stamp cursor (`+0x130`).
///
/// Read it right after the original `0x7210B0` returned: that call already
/// bumped the cursor, so `stamp = cursor` makes the next wrap of
/// `0x7210B0` clear our `changed` flag like one of its own.
///
/// Kept separate from [`TransportView`] so that struct's literal layout stays
/// unchanged for existing callers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NotifyView {
    /// Notify-record vectors per direction.
    pub vecs: [EngineVec; 2],
    /// Link count (equal to the transport's).
    pub link_count: u32,
    /// Record size in bytes.
    pub stride: u32,
    /// Offset of the `f32` ratio in a record.
    pub ratio_offset: u32,
    /// Offset of the `i32` stamp in a record.
    pub stamp_offset: u32,
    /// Offset of the `u8` `changed` flag in a record.
    pub changed_offset: u32,
    /// Cyclic stamp cursor (`[transport + 0x130]`) at read time.
    pub cursor: i32,
}

impl NotifyView {
    /// Reads and validates both notify vectors of the transport at
    /// `transport` against `link_count`, and snapshots its stamp cursor.
    ///
    /// # Errors
    /// [`MirrorError::Unreadable`] (vector headers or cursor; fail closed:
    /// no stamp is ever written without a real cursor),
    /// [`MirrorError::BadVector`] (header, record layout) or
    /// [`MirrorError::CountMismatch`].
    pub fn read(
        mem: &impl EngineMemory,
        layout: &PenaltyWriterLayout,
        transport: u32,
        link_count: u32,
    ) -> Result<Self, MirrorError> {
        let stride = layout.notify_record_stride;
        if !layout.notify_record_layout_ok() {
            return Err(MirrorError::BadVector("notify record layout"));
        }
        let mut vecs = [EngineVec::default(); 2];
        for ((v, off), what) in vecs
            .iter_mut()
            .zip(layout.notify_vecs())
            .zip(["notify dir 0", "notify dir 1"])
        {
            *v = read_vec(mem, transport.wrapping_add(off))?;
            if v.first == 0
                || v.first > v.last
                || v.last > v.end
                || !v.first.is_multiple_of(4)
                || !(v.last - v.first).is_multiple_of(stride)
            {
                return Err(MirrorError::BadVector(what));
            }
            let n = (v.last - v.first) / stride;
            if n != link_count {
                return Err(MirrorError::CountMismatch {
                    what,
                    expected: link_count,
                    found: n,
                });
            }
        }
        let cursor_at = transport.wrapping_add(layout.notify_cursor_offset);
        let cursor = mem
            .read_pod::<i32>(cursor_at)
            .ok_or(MirrorError::Unreadable(cursor_at))?;
        Ok(Self {
            vecs,
            link_count,
            stride,
            ratio_offset: layout.notify_ratio_offset,
            stamp_offset: layout.notify_stamp_offset,
            changed_offset: layout.notify_changed_offset,
            cursor,
        })
    }

    fn record(&self, link: u32, dir: usize) -> Option<u32> {
        let v = self.vecs.get(dir)?;
        (link < self.link_count).then(|| v.first.wrapping_add(link.wrapping_mul(self.stride)))
    }

    /// Address of the `u8` `changed` flag of `(link, dir)`.
    #[must_use]
    pub fn changed_addr(&self, link: u32, dir: usize) -> Option<u32> {
        self.record(link, dir)
            .map(|r| r.wrapping_add(self.changed_offset))
    }

    /// Address of the `i32` stamp of `(link, dir)`.
    #[must_use]
    pub fn stamp_addr(&self, link: u32, dir: usize) -> Option<u32> {
        self.record(link, dir)
            .map(|r| r.wrapping_add(self.stamp_offset))
    }

    /// Marks `(link, dir)` changed the way `0x7210B0` does on a band
    /// crossing: `stamp = cursor` (`+0x04`), then `changed = 1` (`+0x08`).
    /// Returns `false` (nothing or only the stamp written) on failure.
    /// Allocation-free.
    pub fn mark_changed(&self, mem: &mut impl EngineMemory, link: u32, dir: usize) -> bool {
        let (Some(stamp), Some(changed)) =
            (self.stamp_addr(link, dir), self.changed_addr(link, dir))
        else {
            return false;
        };
        mem.write_pod(stamp, self.cursor) && mem.write_pod(changed, 1u8)
    }

    /// Address of the `f32` ratio of `(link, dir)`.
    #[must_use]
    pub fn ratio_addr(&self, link: u32, dir: usize) -> Option<u32> {
        self.record(link, dir)
            .map(|r| r.wrapping_add(self.ratio_offset))
    }
}

/// Copy of the engine road graph arrays (reused buffers).
#[derive(Clone, Debug, Default)]
pub struct GraphSnapshot {
    /// Nodes.
    pub nodes: Vec<GraphNode>,
    /// Links.
    pub links: Vec<GraphLink>,
    /// Static link lengths (metres; vanilla base link cost).
    pub lengths: Vec<f32>,
    /// Segment flags (bit 0 = excluded).
    pub segment_flags: Vec<u32>,
    /// Segments.
    pub segments: Vec<GraphSegment>,
    /// FNV-1a over all arrays (change detector).
    pub fingerprint: u64,
}

impl GraphSnapshot {
    /// Number of links.
    #[must_use]
    pub fn link_count(&self) -> u32 {
        u32::try_from(self.links.len()).unwrap_or(u32::MAX)
    }

    /// Road type of `link` from its owning segment, if valid.
    #[must_use]
    pub fn road_type(&self, link: usize) -> Option<i32> {
        let l = self.links.get(link)?;
        let seg = usize::try_from(l.segment).ok()?;
        self.segments.get(seg).map(|g| g.road_type)
    }

    /// Whether `link` is routable (valid nodes and segment, segment not
    /// excluded, positive finite length) — the same checks vanilla
    /// `UpdateVertex` applies before pricing a link.
    #[must_use]
    pub fn is_routable(&self, link: usize) -> bool {
        let (Some(l), Some(&len)) = (self.links.get(link), self.lengths.get(link)) else {
            return false;
        };
        let node_ok = |n: i32| usize::try_from(n).is_ok_and(|n| n < self.nodes.len());
        let seg_ok = usize::try_from(l.segment).is_ok_and(|s| {
            s < self.segments.len()
                && self.segment_flags.get(s).is_some_and(|f| f & 1 == 0)
                && self
                    .segments
                    .get(s)
                    .is_some_and(|g| (0..256).contains(&g.road_type))
        });
        node_ok(l.node_a) && node_ok(l.node_b) && seg_ok && len.is_finite() && len > 0.0
    }
}

/// Live 256-bit `SC::cVehiclePathPool` car road-type superset mask captured on
/// retail Twain (`nexthop_twain_cars.json`, §21). Distinguishes car-admissible
/// road types from rail, ferry, pedestrian, and utility links (`rt` 5, 12, 38,
/// 54, 72, 102, 111, 138, etc.).
pub const CAR_ROAD_TYPE_MASK: [u32; 8] = [
    0xbe0f_4dd6,
    0xe795_e016,
    0xb7d5_5a7f,
    0x8811_6e06,
    0x863c_53fd,
    0x0000_000c,
    0x0000_0000,
    0x0000_0000,
];

/// Returns `true` if `road_type` is admissible for cars on retail
/// `SC::cVehiclePathPool`.
#[must_use]
pub const fn is_car_road_type(road_type: i32) -> bool {
    if road_type < 0 || road_type >= 256 {
        return false;
    }
    let rt = road_type as usize;
    ((CAR_ROAD_TYPE_MASK[rt >> 5] >> (rt & 31)) & 1) != 0
}

/// Class mask of mirrored link `link`: [`ClassMask::ALL`] unless
/// `filter_car_only` (the snapshot carries real SC13 car road types) and
/// the link's road type is not car-admissible ([`is_car_road_type`]), in
/// which case every class but [`ClassMask::CAR`].
#[must_use]
fn link_class_mask(snap: &GraphSnapshot, link: usize, filter_car_only: bool) -> ClassMask {
    if !filter_car_only || snap.road_type(link).is_some_and(is_car_road_type) {
        ClassMask::ALL
    } else {
        ClassMask::ALL.without(ClassMask::CAR)
    }
}

/// Returns `true` if `road_type` is a regional highway or highway connector
/// (`36` = regional highway main span, `2` = highway, `34`/`110` = ramps).
#[must_use]
pub const fn is_highway_road_type(road_type: i32) -> bool {
    matches!(road_type, 2 | 34 | 36 | 110)
}

/// Exact engine capacity lane units `laneInt[road_type]`, read from
/// `cTransportVehicle[+0xA8][rt * 32 + 4]` (Phase 1 §24.1, live Twain).
///
/// This is the `laneInt` in vanilla's penalty writer (`0x7210B0`,
/// `cap = laneInt * len * 0.1`):
///
/// | laneInt | road types |
/// |---|---|
/// | 3 | 2, 14, 34, 36, 47, 73, 80, 88, 110 |
/// | 2 | 1, 19, 95, 149 |
/// | 1 | every other type |
///
/// `88` (streetcar avenue) is `[V]` from the §25 static RE (not on Twain).
#[must_use]
pub const fn engine_lane_int(road_type: i32) -> u8 {
    match road_type {
        2 | 14 | 34 | 36 | 47 | 73 | 80 | 88 | 110 => 3,
        1 | 19 | 95 | 149 => 2,
        _ => 1,
    }
}

/// Road types whose `laneInt` is verified: read live in §24.1 (Twain), plus
/// `88` from the §25 static RE. Every other type falls back to the caller's
/// default in [`road_type_lanes_and_speed_kmh`].
pub const ENGINE_LANE_INT_VERIFIED: [i32; 23] = [
    2, 14, 34, 36, 47, 73, 80, 88, 110, // 3
    1, 19, 95, 149, // 2
    5, 11, 22, 38, 54, 72, 102, 108, 111, 138, // 1
];

/// Retail SimCity (2013) `(lanes_per_dir, speed_kmh)` by `road_type`.
///
/// Lanes follow the exact engine `laneInt` table ([`engine_lane_int`],
/// §24.1) for every road type read live; speeds are the measured cruise
/// speeds. Unknown or synthetic test road types (such as `0` in `FakeCity`)
/// fall back to `(default_lanes, default_speed_kmh)`.
#[must_use]
pub const fn road_type_lanes_and_speed_kmh(
    road_type: i32,
    default_lanes: u8,
    default_speed_kmh: u16,
) -> (u8, u16) {
    match road_type {
        // Regional highway span (36) and highway segments (2): laneInt 3, ~77 km/h.
        36 | 2 => (3, 77),
        // Highway ramps / connectors (34, 110): laneInt 3 (§24.1), ~74 km/h.
        34 | 110 => (3, 74),
        // High-density avenue (80): laneInt 3, ~72 km/h.
        80 => (3, 72),
        // Streetcar avenue (88): laneInt 3 [V] (§25 static RE; not on
        // Twain), ~72 km/h.
        88 => (3, 72),
        // Medium-density avenues (14, 73): laneInt 3 (§24.1), ~74 km/h.
        14 | 73 => (3, 74),
        // Medium/high-density streets (149): laneInt 2, ~52 km/h.
        149 => (2, 52),
        // Low-density streets (19): laneInt 2 (§24.1), ~51 km/h.
        19 => (2, 51),
        // Other live-verified types (speed not measured).
        47 => (3, default_speed_kmh),
        1 | 95 => (2, default_speed_kmh),
        5 | 11 | 22 | 38 | 54 | 72 | 102 | 108 | 111 | 138 => (1, default_speed_kmh),
        _ => (default_lanes, default_speed_kmh),
    }
}

fn fnv1a(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

fn pod_as_bytes<T: Pod>(items: &[T]) -> &[u8] {
    // SAFETY: Pod types are plain bytes; exact length.
    unsafe { core::slice::from_raw_parts(items.as_ptr().cast::<u8>(), size_of_val(items)) }
}

/// Reads the engine graph at `graph` into `out` and checks it against the
/// transport's link count.
///
/// # Errors
/// [`MirrorError`] on malformed vectors or a link-count mismatch.
pub fn read_graph(
    mem: &impl EngineMemory,
    layout: &GraphLayout,
    graph: u32,
    expected_links: u32,
    limits: &Limits,
    out: &mut GraphSnapshot,
) -> Result<(), MirrorError> {
    let v = |off: u32| read_vec(mem, graph.wrapping_add(off));
    v(layout.nodes)?.read_into(mem, "graph nodes", limits.max_nodes, &mut out.nodes)?;
    let links = v(layout.links)?.read_into(mem, "graph links", limits.max_links, &mut out.links)?;
    let lengths =
        v(layout.lengths)?.read_into(mem, "graph lengths", limits.max_links, &mut out.lengths)?;
    let flags = v(layout.segment_flags)?.read_into(
        mem,
        "segment flags",
        limits.max_segments,
        &mut out.segment_flags,
    )?;
    let segs =
        v(layout.segments)?.read_into(mem, "segments", limits.max_segments, &mut out.segments)?;
    for (what, found, expected) in [
        ("graph links", links, expected_links),
        ("graph lengths", lengths, expected_links),
        ("segment flags", flags, segs),
    ] {
        if found != expected {
            return Err(MirrorError::CountMismatch {
                what,
                expected,
                found,
            });
        }
    }
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    h = fnv1a(h, pod_as_bytes(&out.nodes));
    h = fnv1a(h, pod_as_bytes(&out.links));
    h = fnv1a(h, pod_as_bytes(&out.lengths));
    h = fnv1a(h, pod_as_bytes(&out.segment_flags));
    h = fnv1a(h, pod_as_bytes(&out.segments));
    out.fingerprint = h;
    Ok(())
}

/// Live per-link-direction load (reused buffers).
#[derive(Clone, Debug, Default)]
pub struct LinkLoads {
    /// Vehicles on `[link][dir]`.
    pub counts: Vec<[u16; 2]>,
    /// Mean of the `+0x08` word of the vehicles on `[link][dir]` (0 when
    /// empty or not read).
    ///
    /// **WARNING (Phase 1 §25):** the `+0x08` word of a `+0x110` link-vector
    /// entry is the vehicle's *lateral lane coordinate* (`0.5 / 1.5 / 2.5`),
    /// **not** its speed, so this is a mean lane position. Real speed is at
    /// `cVehicleAgent + 0x15c` (via the `cartraffic + 0x1d0` hash map). Do not
    /// use it as a speed signal; kept for API compatibility (`sim-sandbox`
    /// fills it with true speeds).
    pub mean_speed: Vec<[f32; 2]>,
    records: Vec<LinkLoadRecord>,
    scratch: Vec<VehicleOnLink>,
}

impl LinkLoads {
    /// Number of links.
    #[must_use]
    pub fn link_count(&self) -> u32 {
        u32::try_from(self.counts.len()).unwrap_or(u32::MAX)
    }

    /// Total vehicles on links.
    #[must_use]
    pub fn total(&self) -> u32 {
        self.counts
            .iter()
            .map(|c| u32::from(c[0]) + u32::from(c[1]))
            .sum()
    }

    /// Sets loads directly (tests / offline replays).
    pub fn set_from(&mut self, counts: &[[u16; 2]], mean_speed: &[[f32; 2]]) {
        self.counts.clear();
        self.counts.extend_from_slice(counts);
        self.mean_speed.clear();
        self.mean_speed.extend_from_slice(mean_speed);
        self.mean_speed.resize(counts.len(), [0.0; 2]);
    }
}

/// Reads the per-link load records of `view` into `out`.
///
/// `with_speeds` also reads every vehicle entry for "mean speeds"; counts
/// alone only need the record headers.
///
/// **WARNING (Phase 1 §25):** the averaged `+0x08` word is the lateral lane
/// coordinate (`0.5 / 1.5 / 2.5`), not a speed; see [`LinkLoads::mean_speed`].
///
/// # Errors
/// [`MirrorError`] on malformed vectors.
pub fn read_link_loads(
    mem: &impl EngineMemory,
    view: &TransportView,
    limits: &Limits,
    with_speeds: bool,
    out: &mut LinkLoads,
) -> Result<(), MirrorError> {
    let n = view
        .loads
        .read_into(mem, "link loads", limits.max_links, &mut out.records)?;
    out.counts.resize(n as usize, [0; 2]);
    out.mean_speed.resize(n as usize, [0.0; 2]);
    let LinkLoads {
        counts,
        mean_speed,
        records,
        scratch,
    } = out;
    for ((rec, count), speed) in records
        .iter()
        .zip(counts.iter_mut())
        .zip(mean_speed.iter_mut())
    {
        for d in 0..2 {
            let v = rec.dirs[d].vec;
            let c = v.count::<VehicleOnLink>("vehicles on link", limits.max_vehicles_per_dir)?;
            count[d] = u16::try_from(c).unwrap_or(u16::MAX);
            speed[d] = 0.0;
            if with_speeds && c > 0 {
                v.read_into(
                    mem,
                    "vehicles on link",
                    limits.max_vehicles_per_dir,
                    scratch,
                )?;
                let sum: f32 = scratch.iter().map(|e| e.speed).sum();
                speed[d] = sum / c as f32;
            }
        }
    }
    Ok(())
}

/// Mirror tunables.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MirrorConfig {
    /// Speed limit for mirrored edges (road-type speeds are not mapped yet).
    pub default_speed_kmh: u16,
    /// Lanes per direction for mirrored edges.
    pub default_lanes: u8,
}

impl Default for MirrorConfig {
    fn default() -> Self {
        Self {
            default_speed_kmh: 50,
            default_lanes: 1,
        }
    }
}

/// External key of an engine link direction.
#[must_use]
pub const fn edge_key(link: u32, dir: usize) -> u64 {
    ((link as u64) << 1) | (dir as u64 & 1)
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct MirroredEdge {
    handle: EdgeHandle,
    from: u32,
    to: u32,
    length: f32,
    lanes: u8,
    speed_kmh: u16,
    class_mask: ClassMask,
}

/// Result of one [`RoadMirror::sync`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SyncReport {
    /// Fingerprint unchanged: nothing was touched.
    pub unchanged: bool,
    /// Edges added.
    pub added: u32,
    /// Edges removed.
    pub removed: u32,
    /// Edges updated in place (length change; generation kept).
    pub updated: u32,
    /// Link directions that are not routable (not mirrored).
    pub skipped: u32,
}

/// `traffic_solver` mirror of the engine road graph.
#[derive(Debug)]
pub struct RoadMirror {
    cfg: MirrorConfig,
    city_gen: u32,
    editor: TopologyEditor,
    graph: RoadGraph,
    nodes: Vec<Option<(NodeId, GraphNode)>>,
    edges: Vec<[Option<MirroredEdge>; 2]>,
    fingerprint: u64,
    synced: bool,
    node_changed: Vec<bool>,
    /// Per-link bridge (cut-edge) flags computed by iterative Tarjan DFS on
    /// topology change (cul-de-sacs and single-entrance highways).
    bridges: Vec<bool>,
    bridge_count: u32,
}

impl RoadMirror {
    /// Empty mirror for city generation `city_gen`.
    #[must_use]
    pub fn new(cfg: MirrorConfig, city_gen: u32) -> Self {
        Self {
            cfg,
            city_gen,
            editor: TopologyEditor::new(city_gen),
            graph: RoadGraph::default(),
            nodes: Vec::new(),
            edges: Vec::new(),
            fingerprint: 0,
            synced: false,
            node_changed: Vec::new(),
            bridges: Vec::new(),
            bridge_count: 0,
        }
    }

    /// Drops everything and starts a new city generation (city load).
    pub fn reset_city(&mut self) {
        *self = Self::new(self.cfg, self.city_gen.wrapping_add(1));
    }

    /// City generation.
    #[must_use]
    pub fn city_gen(&self) -> u32 {
        self.city_gen
    }

    /// Frozen graph (valid when [`Self::is_synced`]).
    #[must_use]
    pub fn graph(&self) -> &RoadGraph {
        &self.graph
    }

    /// The editor (stamps, external keys).
    #[must_use]
    pub fn editor(&self) -> &TopologyEditor {
        &self.editor
    }

    /// `true` once the mirror matches the last engine snapshot.
    #[must_use]
    pub fn is_synced(&self) -> bool {
        self.synced && self.editor.is_synced_with(&self.graph)
    }

    /// Number of engine links mirrored (including unroutable ones).
    #[must_use]
    pub fn link_count(&self) -> u32 {
        u32::try_from(self.edges.len()).unwrap_or(u32::MAX)
    }

    /// Edge handle of `(link, dir)`, if routable.
    #[inline]
    #[must_use]
    pub fn edge(&self, link: u32, dir: usize) -> Option<EdgeHandle> {
        self.edges
            .get(link as usize)
            .and_then(|e| e.get(dir))
            .and_then(|e| e.map(|m| m.handle))
    }

    /// Engine length of `(link, dir)` as mirrored.
    #[inline]
    #[must_use]
    pub fn length(&self, link: u32, dir: usize) -> Option<f32> {
        self.edges
            .get(link as usize)
            .and_then(|e| e.get(dir))
            .and_then(|e| e.map(|m| m.length))
    }

    /// `true` if `link` is a graph bridge (cut edge): removing it disconnects
    /// the road network (cul-de-sacs, single-entrance regional highways).
    /// Pricing bridges cannot reroute traffic and only distorts destination
    /// fields.
    #[inline]
    #[must_use]
    pub fn is_bridge(&self, link: u32) -> bool {
        self.bridges.get(link as usize).copied().unwrap_or(false)
    }

    /// Per-link bridge (cut-edge) mask aligned with `0..link_count()`.
    #[must_use]
    pub fn bridges(&self) -> &[bool] {
        &self.bridges
    }

    /// Number of routable bridge (cut-edge) links in the current topology.
    #[inline]
    #[must_use]
    pub fn bridge_count(&self) -> u32 {
        self.bridge_count
    }

    fn desired(snap: &GraphSnapshot, link: usize, dir: usize) -> Option<(u32, u32, f32)> {
        if !snap.is_routable(link) {
            return None;
        }
        let l = snap.links.get(link)?;
        let len = *snap.lengths.get(link)?;
        let (a, b) = (u32::try_from(l.node_a).ok()?, u32::try_from(l.node_b).ok()?);
        Some(if dir == 0 { (a, b, len) } else { (b, a, len) })
    }

    /// Brings the mirror in step with `snap` (main thread, at the engine's
    /// lazy sync point). A fingerprint match is a no-op without allocation.
    ///
    /// # Errors
    /// [`MirrorError::Graph`] if freezing fails; the mirror is then left
    /// unsynced and every consumer falls back to vanilla.
    pub fn sync(&mut self, snap: &GraphSnapshot) -> Result<SyncReport, MirrorError> {
        if self.synced && snap.fingerprint == self.fingerprint {
            return Ok(SyncReport {
                unchanged: true,
                ..SyncReport::default()
            });
        }
        self.synced = false;
        self.editor.mark_dirty();
        let mut report = SyncReport::default();

        // Which engine nodes moved or vanished.
        self.node_changed.clear();
        self.node_changed
            .extend(
                self.nodes
                    .iter()
                    .enumerate()
                    .map(|(i, old)| match (old, snap.nodes.get(i)) {
                        (Some((_, p)), Some(q)) => {
                            p.x.to_bits() != q.x.to_bits()
                                || p.y.to_bits() != q.y.to_bits()
                                || p.z.to_bits() != q.z.to_bits()
                        }
                        (None, Some(_)) => false,
                        (_, None) => true,
                    }),
            );
        let moved = |n: u32, changed: &[bool]| changed.get(n as usize).copied().unwrap_or(false);

        let n_links = snap.links.len();
        let cfg = self.cfg;
        // Real SC13 car road types present: rail / ferry / pedestrian /
        // utility links lose the CAR class, so every car-only consumer (the
        // OD target fields, bus de-clump fields: turn masks are the
        // intersection of both edge masks) never routes cars along them.
        // Synthetic graphs (`road_type == 0` everywhere) keep `ALL`, exactly
        // like [`Self::compute_bridges`].
        let filter_car_only = snap.segments.iter().any(|g| is_car_road_type(g.road_type));
        let mut batch = self.editor.begin_batch();

        // 1. Remove edges that vanished, changed endpoints or touch a moved node.
        for (link, pair) in self.edges.iter_mut().enumerate() {
            for (dir, slot) in pair.iter_mut().enumerate() {
                let Some(cur) = *slot else { continue };
                let want = if link < n_links {
                    Self::desired(snap, link, dir)
                } else {
                    None
                };
                let keep = want.is_some_and(|(a, b, _)| {
                    a == cur.from
                        && b == cur.to
                        && !moved(a, &self.node_changed)
                        && !moved(b, &self.node_changed)
                });
                if !keep {
                    // Removing also drops its external key and bumps the
                    // slot generation (ABA-safe; EMA history resets).
                    batch.remove_edge(cur.handle)?;
                    *slot = None;
                    report.removed += 1;
                }
            }
        }
        self.edges.resize(n_links, [None, None]);

        // 2. Nodes: drop moved / vanished ones, add new ones.
        for (i, old) in self.nodes.iter_mut().enumerate() {
            if self.node_changed.get(i).copied().unwrap_or(false)
                && let Some((id, _)) = old.take()
            {
                batch.remove_node(id)?;
            }
        }
        self.nodes.resize(snap.nodes.len(), None);
        for (slot, p) in self.nodes.iter_mut().zip(&snap.nodes) {
            if slot.is_none() && p.x.is_finite() && p.z.is_finite() {
                let id = batch.add_node(p.x, p.z)?;
                *slot = Some((id, *p));
            }
        }

        // 3. Add missing edges, update lengths in place.
        for (link, pair) in self.edges.iter_mut().enumerate() {
            for (dir, slot) in pair.iter_mut().enumerate() {
                let Some((a, b, len)) = Self::desired(snap, link, dir) else {
                    report.skipped += 1;
                    continue;
                };
                let (Some(Some((na, _))), Some(Some((nb, _)))) =
                    (self.nodes.get(a as usize), self.nodes.get(b as usize))
                else {
                    report.skipped += 1;
                    continue;
                };
                let (lanes, speed_kmh) =
                    snap.road_type(link)
                        .map_or((cfg.default_lanes, cfg.default_speed_kmh), |rt| {
                            road_type_lanes_and_speed_kmh(
                                rt,
                                cfg.default_lanes,
                                cfg.default_speed_kmh,
                            )
                        });
                let class_mask = link_class_mask(snap, link, filter_car_only);
                let spec = EdgeSpec {
                    from: *na,
                    to: *nb,
                    length_m: len,
                    speed_kmh,
                    lanes,
                    class_mask,
                    signalized: false,
                    ramp: false,
                };
                match slot {
                    Some(cur)
                        if cur.length.to_bits() != len.to_bits()
                            || cur.lanes != lanes
                            || cur.speed_kmh != speed_kmh
                            || cur.class_mask != class_mask =>
                    {
                        batch.update_edge(cur.handle, spec)?;
                        cur.length = len;
                        cur.lanes = lanes;
                        cur.speed_kmh = speed_kmh;
                        cur.class_mask = class_mask;
                        report.updated += 1;
                    }
                    Some(_) => {}
                    None => match batch.add_edge(spec) {
                        Ok(handle) => {
                            let key = edge_key(u32::try_from(link).unwrap_or(u32::MAX), dir);
                            batch.bind_external(key, handle)?;
                            *slot = Some(MirroredEdge {
                                handle,
                                from: a,
                                to: b,
                                length: len,
                                lanes,
                                speed_kmh,
                                class_mask,
                            });
                            report.added += 1;
                        }
                        Err(GraphError::InvalidEdge) => report.skipped += 1,
                        Err(e) => return Err(e.into()),
                    },
                }
            }
        }
        let _ = batch.commit();

        self.editor.clear_dirty();
        self.editor.freeze_into(&mut self.graph)?;
        self.compute_bridges(snap);
        self.fingerprint = snap.fingerprint;
        self.synced = true;
        Ok(report)
    }

    /// Iterative Tarjan bridge (cut-edge) finder over the undirected routable
    /// link graph. Only runs on topology changes (never in steady state).
    /// Handles parallel edges correctly by tracking parent link index rather
    /// than parent node index.
    fn compute_bridges(&mut self, snap: &GraphSnapshot) {
        let n_nodes = snap.nodes.len();
        let n_links = snap.links.len();
        self.bridges.clear();
        self.bridges.resize(n_links, false);
        self.bridge_count = 0;
        if n_nodes == 0 || n_links == 0 {
            return;
        }

        // When real SC13 car road types are present, restrict bridge detection
        // to car-admissible links so rail/ferry/utility edges cannot falsely
        // mask car cut-edges (synthetic test graphs with `road_type == 0` keep
        // all routable links).
        let filter_car_only = snap.segments.iter().any(|g| is_car_road_type(g.road_type));
        let link_admissible = |idx: usize| -> bool {
            snap.is_routable(idx)
                && (!filter_car_only || snap.road_type(idx).is_some_and(is_car_road_type))
        };

        // Build CSR adjacency list of (neighbor_node, link_idx) for admissible links.
        let mut degree = vec![0usize; n_nodes];
        for (idx, l) in snap.links.iter().enumerate() {
            if !link_admissible(idx) {
                continue;
            }
            let (Ok(a), Ok(b)) = (usize::try_from(l.node_a), usize::try_from(l.node_b)) else {
                continue;
            };
            if a == b || a >= n_nodes || b >= n_nodes {
                continue;
            }
            degree[a] += 1;
            degree[b] += 1;
        }
        let mut offsets = vec![0usize; n_nodes + 1];
        for i in 0..n_nodes {
            offsets[i + 1] = offsets[i] + degree[i];
        }
        let total_adj = offsets[n_nodes];
        let mut adj = vec![(0usize, 0usize); total_adj];
        let mut cursor = offsets[..n_nodes].to_vec();
        for (idx, l) in snap.links.iter().enumerate() {
            if !link_admissible(idx) {
                continue;
            }
            let (Ok(a), Ok(b)) = (usize::try_from(l.node_a), usize::try_from(l.node_b)) else {
                continue;
            };
            if a == b || a >= n_nodes || b >= n_nodes {
                continue;
            }
            adj[cursor[a]] = (b, idx);
            cursor[a] += 1;
            adj[cursor[b]] = (a, idx);
            cursor[b] += 1;
        }

        let mut disc = vec![0u32; n_nodes];
        let mut low = vec![0u32; n_nodes];
        let mut timer = 0u32;
        // Iterative DFS stack: (node, parent_link_idx, next_adj_pos)
        let mut stack: Vec<(usize, usize, usize)> = Vec::new();

        for start in 0..n_nodes {
            if disc[start] != 0 || offsets[start] == offsets[start + 1] {
                continue;
            }
            timer += 1;
            disc[start] = timer;
            low[start] = timer;
            stack.push((start, usize::MAX, offsets[start]));

            while let Some((u, parent_link, pos)) = stack.last_mut() {
                let u = *u;
                let parent_link = *parent_link;
                let end = offsets[u + 1];
                if *pos < end {
                    let (v, link_idx) = adj[*pos];
                    *pos += 1;
                    if link_idx == parent_link {
                        continue;
                    }
                    if disc[v] == 0 {
                        timer += 1;
                        disc[v] = timer;
                        low[v] = timer;
                        stack.push((v, link_idx, offsets[v]));
                    } else if disc[v] < low[u] {
                        low[u] = disc[v];
                    }
                } else {
                    let finished = stack.pop().unwrap();
                    if let Some(&(p, _, _)) = stack.last() {
                        if low[finished.0] < low[p] {
                            low[p] = low[finished.0];
                        }
                        if low[finished.0] > disc[p] && !self.bridges[finished.1] {
                            self.bridges[finished.1] = true;
                            self.bridge_count += 1;
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testkit::FakeCity;

    #[test]
    fn lane_table_matches_engine_lane_int_exactly() {
        // §24.1: the three v4 disagreements are fixed.
        assert_eq!(road_type_lanes_and_speed_kmh(19, 1, 50).0, 2);
        assert_eq!(road_type_lanes_and_speed_kmh(14, 1, 50).0, 3);
        assert_eq!(road_type_lanes_and_speed_kmh(73, 1, 50).0, 3);
        assert_eq!(road_type_lanes_and_speed_kmh(34, 1, 50).0, 3);
        assert_eq!(road_type_lanes_and_speed_kmh(110, 1, 50).0, 3);
        // Every live-verified type maps to the engine value, whatever the default.
        for rt in ENGINE_LANE_INT_VERIFIED {
            for default in [1u8, 2, 9] {
                assert_eq!(
                    road_type_lanes_and_speed_kmh(rt, default, 50).0,
                    engine_lane_int(rt),
                    "road type {rt}"
                );
            }
        }
        let threes = [2, 14, 34, 36, 47, 73, 80, 88, 110];
        let twos = [1, 19, 95, 149];
        for rt in 0..256 {
            let want = if threes.contains(&rt) {
                3
            } else if twos.contains(&rt) {
                2
            } else {
                1
            };
            assert_eq!(engine_lane_int(rt), want, "road type {rt}");
        }
        // Unknown / synthetic types keep the caller default.
        assert_eq!(road_type_lanes_and_speed_kmh(0, 2, 40), (2, 40));
        assert_eq!(road_type_lanes_and_speed_kmh(-1, 1, 50), (1, 50));
        // Measured speeds are unchanged.
        assert_eq!(road_type_lanes_and_speed_kmh(36, 1, 50).1, 77);
        assert_eq!(road_type_lanes_and_speed_kmh(19, 1, 50).1, 51);
    }

    #[test]
    fn notify_view_reads_cursor_and_marks_records_at_section_25_offsets() {
        let pw = crate::profiles::EA_APP_10_3_6_0.penalty_writer.unwrap();
        let mut city = FakeCity::grid(3, 3, 200.0);
        city.attach_notify_records();
        city.set_notify_cursor(-7);
        let (t, n) = (city.transport, city.link_count());
        let nv = NotifyView::read(&city.mem, &pw, t, n).unwrap();
        assert_eq!(nv.cursor, -7, "cursor read from transport + 0x130");
        assert_eq!(nv.stride, 12);
        assert_eq!(
            (nv.ratio_offset, nv.stamp_offset, nv.changed_offset),
            (0x00, 0x04, 0x08)
        );
        for dir in 0..2 {
            let first = nv.vecs[dir].first;
            assert_eq!(nv.ratio_addr(2, dir), Some(first + 24));
            assert_eq!(nv.stamp_addr(2, dir), Some(first + 28));
            assert_eq!(nv.changed_addr(2, dir), Some(first + 32));
        }
        assert_eq!(nv.stamp_addr(n, 0), None);
        assert_eq!(nv.changed_addr(0, 2), None);

        assert!(nv.mark_changed(&mut city.mem, 2, 1));
        assert_eq!(city.notify_stamp(1, 2), -7);
        assert_eq!(city.notify_changed(1, 2), 1);
        assert_eq!((city.notify_stamp(0, 2), city.notify_changed(0, 2)), (0, 0));
        assert_eq!((city.notify_stamp(1, 1), city.notify_changed(1, 1)), (0, 0));
        // Out of range: nothing written.
        assert!(!nv.mark_changed(&mut city.mem, n, 0));
        assert!(!nv.mark_changed(&mut city.mem, 0, 2));

        // The cursor is a snapshot: re-read after the original bumps it.
        city.set_notify_cursor(3);
        let nv = NotifyView::read(&city.mem, &pw, t, n).unwrap();
        assert!(nv.mark_changed(&mut city.mem, 0, 0));
        assert_eq!(city.notify_stamp(0, 0), 3);
    }

    #[test]
    fn views_have_engine_layout() {
        assert_eq!(core::mem::offset_of!(GraphLink, segment), 24);
        assert_eq!(core::mem::offset_of!(VehicleOnLink, agent), 16);
        assert_eq!(core::mem::offset_of!(DirVehicleVec, extra), 12);
        assert_eq!(core::mem::offset_of!(LinkLoadRecord, dirs) + 16, 0x28);
    }

    #[test]
    fn vector_validation() {
        let ok = EngineVec {
            first: 0x1000,
            last: 0x1000 + 3 * 28,
            end: 0x1100,
        };
        assert_eq!(ok.count::<GraphLink>("x", 10), Ok(3));
        assert_eq!(
            ok.count::<GraphLink>("x", 2),
            Err(MirrorError::TooLarge("x"))
        );
        assert_eq!(EngineVec::default().count::<GraphLink>("x", 1), Ok(0));
        for bad in [
            EngineVec {
                first: 0x1000,
                last: 0x1001,
                end: 0x1100,
            },
            EngineVec {
                first: 0x1100,
                last: 0x1000,
                end: 0x1100,
            },
            EngineVec {
                first: 0x1000,
                last: 0x1000 + 28,
                end: 0x1010,
            },
            EngineVec {
                first: 0x1002,
                last: 0x1002 + 28,
                end: 0x1100,
            },
            EngineVec {
                first: 0,
                last: 28,
                end: 28,
            },
        ] {
            assert_eq!(
                bad.count::<GraphLink>("x", 10),
                Err(MirrorError::BadVector("x"))
            );
        }
    }

    #[test]
    fn reads_fake_city_and_mirrors_it() {
        let city = FakeCity::grid(4, 3, 200.0);
        let p = &crate::profiles::EA_APP_10_3_6_0;
        let limits = Limits::default();
        let view = TransportView::read(
            &city.mem,
            &p.transport,
            city.transport,
            city.vtable,
            &limits,
        )
        .unwrap();
        assert_eq!(view.link_count, city.link_count());
        let mut snap = GraphSnapshot::default();
        read_graph(
            &city.mem,
            &p.graph,
            view.graph,
            view.link_count,
            &limits,
            &mut snap,
        )
        .unwrap();
        assert_eq!(snap.links.len() as u32, city.link_count());

        let mut m = RoadMirror::new(MirrorConfig::default(), 1);
        let r = m.sync(&snap).unwrap();
        assert_eq!(r.added, 2 * city.link_count());
        assert!(m.is_synced());
        assert_eq!(m.graph().live_edge_count(), 2 * city.link_count());
        for link in 0..city.link_count() {
            for dir in 0..2 {
                let h = m.edge(link, dir).unwrap();
                assert!(m.graph().validate(h));
                assert_eq!(m.editor().edge_for_external(edge_key(link, dir)), Some(h));
            }
        }
        // No change → no-op, stamp kept.
        let stamp = m.graph().stamp();
        assert!(m.sync(&snap).unwrap().unchanged);
        assert_eq!(m.graph().stamp(), stamp);
    }

    #[test]
    fn sync_applies_deltas_with_generations() {
        let mut city = FakeCity::grid(3, 3, 100.0);
        let p = &crate::profiles::EA_APP_10_3_6_0;
        let limits = Limits::default();
        let mut snap = GraphSnapshot::default();
        let mut m = RoadMirror::new(MirrorConfig::default(), 1);
        let read = |city: &FakeCity, snap: &mut GraphSnapshot| {
            let view = TransportView::read(
                &city.mem,
                &p.transport,
                city.transport,
                city.vtable,
                &limits,
            )
            .unwrap();
            read_graph(
                &city.mem,
                &p.graph,
                view.graph,
                view.link_count,
                &limits,
                snap,
            )
            .unwrap();
        };
        read(&city, &mut snap);
        m.sync(&snap).unwrap();
        let h0 = m.edge(0, 0).unwrap();
        let h1 = m.edge(1, 1).unwrap();
        let h2 = m.edge(2, 0).unwrap();
        let stamp0 = m.graph().stamp();

        // Link 0 upgraded (length only) → updated in place, same handle.
        city.set_length(0, 150.0);
        // Link 1 bulldozed (segment excluded) → removed.
        city.exclude_link(1);
        read(&city, &mut snap);
        let r = m.sync(&snap).unwrap();
        assert_eq!((r.updated, r.removed, r.added), (2, 2, 0));
        assert_ne!(m.graph().stamp(), stamp0);
        assert_eq!(m.edge(0, 0), Some(h0), "in-place update keeps generation");
        assert!(m.graph().validate(h0));
        assert_eq!(m.length(0, 0), Some(150.0));
        assert_eq!(m.edge(1, 1), None);
        assert!(!m.graph().validate(h1), "bulldozed handle never validates");
        assert_eq!(m.edge(2, 0), Some(h2));

        // Rebuilt → new edge, new generation even if the slot is reused.
        city.include_link(1);
        read(&city, &mut snap);
        let r = m.sync(&snap).unwrap();
        assert_eq!(r.added, 2);
        let h1b = m.edge(1, 1).unwrap();
        assert_ne!(h1b, h1);
        assert!(m.graph().validate(h1b) && !m.graph().validate(h1));
    }

    #[test]
    fn layout_drift_is_detected() {
        let mut city = FakeCity::grid(3, 2, 100.0);
        let p = &crate::profiles::EA_APP_10_3_6_0;
        let limits = Limits::default();
        // Wrong vtable.
        assert!(matches!(
            TransportView::read(
                &city.mem,
                &p.transport,
                city.transport,
                0xdead_0000,
                &limits
            ),
            Err(MirrorError::WrongVtable { .. })
        ));
        // Extra-cost vector shorter than the load vector.
        let ex = city
            .mem
            .read_pod::<EngineVec>(city.transport + 0x94)
            .unwrap();
        city.mem.poke(
            city.transport + 0x94,
            EngineVec {
                last: ex.last - 4,
                ..ex
            },
        );
        assert!(matches!(
            TransportView::read(
                &city.mem,
                &p.transport,
                city.transport,
                city.vtable,
                &limits
            ),
            Err(MirrorError::CountMismatch {
                what: "extra cost dir 1",
                ..
            })
        ));
    }

    /// Snapshot of `A(0,0) -0- B(100,0) -1- C(200,0) -4- E(300,0)` plus the
    /// car detour `B -2- D(100,100) -3- C`; link 1 has road type `mid`,
    /// every other link `car`.
    fn rail_snapshot(car: i32, mid: i32) -> GraphSnapshot {
        let node = |x: f32, z: f32| GraphNode { x, y: 0.0, z };
        let link = |a: i32, b: i32, seg: i32| GraphLink {
            node_a: a,
            node_b: b,
            segment: seg,
            ..GraphLink::default()
        };
        let seg = |rt: i32| GraphSegment {
            road_type: rt,
            ..GraphSegment::default()
        };
        GraphSnapshot {
            nodes: vec![
                node(0.0, 0.0),
                node(100.0, 0.0),
                node(200.0, 0.0),
                node(100.0, 100.0),
                node(300.0, 0.0),
            ],
            links: vec![
                link(0, 1, 0),
                link(1, 2, 1),
                link(1, 3, 0),
                link(3, 2, 0),
                link(2, 4, 0),
            ],
            lengths: vec![100.0, 100.0, 141.0, 141.0, 100.0],
            segment_flags: vec![0, 0],
            segments: vec![seg(car), seg(mid)],
            fingerprint: u64::from(car.unsigned_abs()) << 32 | u64::from(mid.unsigned_abs()) | 1,
        }
    }

    #[test]
    fn road_mirror_excludes_non_car_road_types_from_car_class_mask() {
        use crate::od_persist::TargetRouteCache;
        let car = (1..256).find(|&rt| is_car_road_type(rt)).unwrap();
        let rail = 5;
        assert!(!is_car_road_type(rail), "rt 5 is rail");

        // Real SC13 road types: the rail link keeps every class but CAR.
        let mut m = RoadMirror::new(MirrorConfig::default(), 1);
        m.sync(&rail_snapshot(car, rail)).unwrap();
        let mask = |m: &RoadMirror, link: u32, dir: usize| {
            m.graph().class_mask(m.edge(link, dir).unwrap().slot)
        };
        for dir in 0..2 {
            assert_eq!(mask(&m, 1, dir), ClassMask::ALL.without(ClassMask::CAR));
            for link in [0, 2, 3, 4] {
                assert_eq!(mask(&m, link, dir), ClassMask::ALL, "car link {link}");
            }
        }
        // The car target field never routes through the rail link: from
        // A->B, the rail hop is unpriced and the detour via D is taken.
        let mut rc = TargetRouteCache::new(8, 64);
        rc.sync_from_mirror(&m);
        let (cur, via_rail, via_d, target) = (0, 1 << 1, 2 << 1, 4 << 1);
        assert!(
            rc.target_cost(cur, via_rail, target, m.graph())
                .is_infinite()
        );
        assert!(rc.target_cost(cur, via_d, target, m.graph()).is_finite());

        // A road-type change (rail upgraded to a car road) is an in-place
        // update that restores CAR.
        let r = m.sync(&rail_snapshot(car, car)).unwrap();
        assert_eq!(r.updated, 2);
        assert_eq!(mask(&m, 1, 0), ClassMask::ALL);

        // Synthetic graphs (`road_type == 0` everywhere) keep `ALL` on every
        // routable link, exactly like `compute_bridges`.
        let mut m = RoadMirror::new(MirrorConfig::default(), 1);
        m.sync(&rail_snapshot(0, 0)).unwrap();
        for link in 0..5 {
            assert_eq!(mask(&m, link, 0), ClassMask::ALL);
        }
        let mut rc = TargetRouteCache::new(8, 64);
        rc.sync_from_mirror(&m);
        assert!(rc.target_cost(cur, via_rail, target, m.graph()).is_finite());
    }

    #[test]
    fn link_loads_count_and_speed() {
        let mut city = FakeCity::grid(3, 2, 100.0);
        city.set_vehicles(2, 1, &[0.5, 1.5, 1.0]);
        let p = &crate::profiles::EA_APP_10_3_6_0;
        let limits = Limits::default();
        let view = TransportView::read(
            &city.mem,
            &p.transport,
            city.transport,
            city.vtable,
            &limits,
        )
        .unwrap();
        let mut loads = LinkLoads::default();
        read_link_loads(&city.mem, &view, &limits, true, &mut loads).unwrap();
        assert_eq!(loads.counts[2], [0, 3]);
        assert!((loads.mean_speed[2][1] - 1.0).abs() < 1e-6);
        assert_eq!(loads.total(), 3);
    }
}
