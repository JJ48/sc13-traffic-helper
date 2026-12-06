//! Edge-based (turn-expanded) CSR road graph.
//!
//! The graph state of a search is a *directed edge*, not an intersection.
//! Each incoming edge has an explicit list of legal outgoing turns, so turn
//! bans, ramp merges and per-class restrictions are part of the topology.
//!
//! Three layers keep the main thread and the workers apart:
//!
//! * [`TopologyEditor`]: the mutable, main-thread mirror of the engine road
//!   network. It owns the slot table and the generation counters. Every edit
//!   (or every [`EditBatch`]) moves `topology_rev` to a new process-wide
//!   unique value. A city reload bumps `city_gen`.
//! * [`RoadGraph`]: an immutable CSR snapshot frozen from the editor. Workers
//!   share it read-only (for example through `Arc`). It holds only static
//!   topology: lengths, speeds, class masks, forward turns and reverse turns.
//! * [`DynamicState`]: the per-tick volatile columns (`edge_load`,
//!   `signal_open`, `sink_capacity`). A tick copies only these columns into
//!   reused buffers.
//!
//! A red light is a *wait*, not a disconnection: a closed signal adds a wait
//! cost to the approach edge (see `flow_field::EdgeCosts`). A bulldozed edge is
//! removed from the topology and its handle stops validating.
//!
//! # Mirror contract
//!
//! The hook code keeps the editor in step with the engine road network:
//!
//! 1. When the engine bulldozes or edits a road, the hook calls
//!    [`TopologyEditor::mark_dirty`] at once. This moves the stamp, so every
//!    stamp-checked read (`FlowField::lookup`, `AsyncBridge::poll`) returns
//!    `None` until the mirror is synced again.
//! 2. At the next engine sync point the hook applies the edits inside one
//!    [`EditBatch`] (one stamp change for the whole batch), using
//!    [`TopologyEditor::update_edge`] for in-place upgrades so the edge keeps
//!    its generation, and the external key map
//!    ([`TopologyEditor::bind_external`]) to translate engine ids.
//! 3. It calls [`TopologyEditor::clear_dirty`] and freezes a new graph.
//!    [`TopologyEditor::freeze`] refuses to run while the mirror is dirty.

use std::collections::HashMap;
use std::fmt;
use std::ops::{BitAnd, BitOr, Range};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::util::{HeapBytes, f32_to_u16_sat, f32_to_u32_sat, to_u32};

/// Sentinel for "no edge slot".
pub const NO_SLOT: u32 = u32::MAX;

/// Sentinel for "no engine turn key" in [`RoadGraph::turn_engine_key`].
pub const NO_ENGINE_KEY: u32 = u32::MAX;

/// Maximum legal turns per incoming edge. Turn indices are stored as `u8`, and
/// `u8::MAX` is reserved for "no turn".
pub const MAX_TURNS_PER_EDGE: usize = 254;

/// Length of one vehicle plus its gap at standstill, in metres (jam spacing).
pub const JAM_SPACING_M: f32 = 7.5;

/// Ratio of jam density to critical density. The BPR capacity of an edge is
/// its jam capacity divided by this ratio, so a fully jammed edge has a
/// volume / capacity ratio of 3 and reaches the congestion cap.
pub const JAM_TO_CRITICAL: f32 = 3.0;

const FLAG_ALIVE: u8 = 1;
const FLAG_SIGNAL: u8 = 1 << 1;
const FLAG_RAMP: u8 = 1 << 2;

/// Process-wide clock for `topology_rev`.
///
/// Every editor draws its revisions from this clock, so two editors (for
/// example one dropped and one created again with the same `city_gen`) never
/// issue the same stamp, and outputs of an old editor never validate against
/// a new one.
static REV_CLOCK: AtomicU64 = AtomicU64::new(0);

/// Returns a process-unique revision strictly greater than `current`.
fn next_rev(current: u64) -> u64 {
    REV_CLOCK.fetch_max(current, Ordering::Relaxed);
    REV_CLOCK.fetch_add(1, Ordering::Relaxed).saturating_add(1)
}

/// Process-wide clock for [`GraphStamp::lineage`].
///
/// Every [`TopologyEditor::new`] starts a new lineage, so outputs of a
/// dropped editor are never accepted by the degraded (same-city) checks of
/// an unrelated editor that happens to share its `city_gen`.
static LINEAGE_CLOCK: AtomicU64 = AtomicU64::new(0);

/// Returns a new process-unique lineage (never 0).
fn next_lineage() -> u64 {
    LINEAGE_CLOCK
        .fetch_add(1, Ordering::Relaxed)
        .saturating_add(1)
}

/// Generational handle to a directed edge.
///
/// A handle is valid only while the slot is alive *and* the slot generation is
/// equal to `generation`. Removing an edge bumps the generation, so a handle
/// to a bulldozed edge never validates again, even after the slot is reused
/// (ABA protection).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[cfg_attr(feature = "snapshot", derive(serde::Serialize, serde::Deserialize))]
pub struct EdgeHandle {
    /// Slot index in the edge table.
    pub slot: u32,
    /// Slot generation at the time the handle was issued.
    pub generation: u32,
}

impl EdgeHandle {
    /// A handle that never validates.
    pub const INVALID: Self = Self {
        slot: NO_SLOT,
        generation: 0,
    };

    /// Creates a handle.
    #[must_use]
    pub const fn new(slot: u32, generation: u32) -> Self {
        Self { slot, generation }
    }
}

/// Identity of one topology snapshot.
///
/// `topology_rev` changes on every topology edit and is unique in the
/// process. `city_gen` changes when a city is loaded or reloaded. `lineage`
/// names the editor the stamp came from (kept across snapshot capture and
/// restore). Solver outputs are valid only for the exact stamp they were
/// computed from; degraded per-edge reuse (see
/// [`GraphStamp::same_city`]) needs the same lineage and `city_gen`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "snapshot", derive(serde::Serialize, serde::Deserialize))]
pub struct GraphStamp {
    /// Monotonic, process-unique topology revision.
    pub topology_rev: u64,
    /// City load generation.
    pub city_gen: u32,
    /// Process-unique editor lineage (0 = unknown, never matches a live
    /// editor).
    #[cfg_attr(feature = "snapshot", serde(default))]
    pub lineage: u64,
}

impl GraphStamp {
    /// `true` if both stamps come from the same editor lineage and the same
    /// city load, so per-edge `(slot, generation)` checks are meaningful
    /// across topology edits. A lineage of 0 never matches.
    #[must_use]
    pub fn same_city(&self, other: &Self) -> bool {
        self.lineage != 0 && self.lineage == other.lineage && self.city_gen == other.city_gen
    }
}

/// Vehicle class bitmask.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "snapshot", derive(serde::Serialize, serde::Deserialize))]
pub struct ClassMask(pub u8);

impl ClassMask {
    /// No class.
    pub const NONE: Self = Self(0);
    /// Private cars (commuters, shoppers, tourists).
    pub const CAR: Self = Self(1);
    /// Buses and school buses.
    pub const BUS: Self = Self(1 << 1);
    /// Freight trucks.
    pub const TRUCK: Self = Self(1 << 2);
    /// Fire, police and ambulance.
    pub const EMERGENCY: Self = Self(1 << 3);
    /// Garbage, recycling and utility service vehicles.
    pub const SERVICE: Self = Self(1 << 4);
    /// Every road class.
    pub const ALL: Self = Self(0x1F);

    /// Returns `true` when every bit of `other` is set in `self`.
    #[must_use]
    pub const fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }

    /// Returns `true` when no bit is set.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// Returns `self` without the bits of `other`.
    #[must_use]
    pub const fn without(self, other: Self) -> Self {
        Self(self.0 & !other.0)
    }
}

impl BitOr for ClassMask {
    type Output = Self;
    fn bitor(self, rhs: Self) -> Self {
        Self(self.0 | rhs.0)
    }
}

impl BitAnd for ClassMask {
    type Output = Self;
    fn bitand(self, rhs: Self) -> Self {
        Self(self.0 & rhs.0)
    }
}

/// Geometric kind of a turn.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "snapshot", derive(serde::Serialize, serde::Deserialize))]
pub enum TurnKind {
    /// Continue straight on.
    Straight = 0,
    /// Turn right (does not cross opposing traffic).
    Right = 1,
    /// Turn left (crosses opposing traffic).
    Left = 2,
    /// Reverse onto the opposite direction.
    UTurn = 3,
    /// Ramp merge or diverge (tapered, no conflict).
    Merge = 4,
}

impl TurnKind {
    /// Default turn penalty in deciseconds.
    #[must_use]
    pub const fn default_penalty_ds(self) -> u16 {
        match self {
            Self::Straight => 0,
            Self::Right => 20,
            Self::Left => 45,
            Self::UTurn => 200,
            Self::Merge => 8,
        }
    }

    const fn from_u8(value: u8) -> Self {
        match value {
            0 => Self::Straight,
            1 => Self::Right,
            2 => Self::Left,
            3 => Self::UTurn,
            _ => Self::Merge,
        }
    }
}

/// Intersection (graph node) identifier.
///
/// Node ids of removed nodes are reused (LIFO). Node ids carry no
/// generation: map engine node keys through your own table.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[cfg_attr(feature = "snapshot", derive(serde::Serialize, serde::Deserialize))]
pub struct NodeId(pub u32);

/// Static description of one directed edge.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "snapshot", derive(serde::Serialize, serde::Deserialize))]
pub struct EdgeSpec {
    /// Start intersection.
    pub from: NodeId,
    /// End intersection.
    pub to: NodeId,
    /// Length in metres. Must be finite and positive.
    pub length_m: f32,
    /// Speed limit in km/h. Must be positive.
    pub speed_kmh: u16,
    /// Number of lanes in this direction.
    pub lanes: u8,
    /// Vehicle classes allowed on this edge.
    pub class_mask: ClassMask,
    /// `true` when a traffic signal controls the end of this edge.
    pub signalized: bool,
    /// `true` for highway ramps (turns to and from ramps are merges).
    pub ramp: bool,
}

impl EdgeSpec {
    /// A one-lane road open to every class, without a signal.
    #[must_use]
    pub const fn road(from: NodeId, to: NodeId, length_m: f32, speed_kmh: u16) -> Self {
        Self {
            from,
            to,
            length_m,
            speed_kmh,
            lanes: 1,
            class_mask: ClassMask::ALL,
            signalized: false,
            ramp: false,
        }
    }

    /// Returns `true` if length and speed are usable.
    #[must_use]
    pub fn is_valid(&self) -> bool {
        self.length_m.is_finite() && self.length_m > 0.0 && self.speed_kmh > 0
    }
}

/// Explicit rule for one `(incoming edge, outgoing edge)` pair.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "snapshot", derive(serde::Serialize, serde::Deserialize))]
pub enum TurnRule {
    /// The turn is illegal for every class.
    Banned,
    /// The turn is legal for `mask` (intersected with both edge masks).
    Allowed {
        /// Classes allowed to make the turn.
        mask: ClassMask,
        /// Geometric kind of the turn.
        kind: TurnKind,
        /// Turn penalty in deciseconds.
        penalty_ds: u16,
    },
}

/// Errors from topology edits and freezes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GraphError {
    /// The handle is dead or from an older generation.
    StaleHandle(EdgeHandle),
    /// The node does not exist or was removed.
    UnknownNode(NodeId),
    /// Node coordinates are not finite.
    InvalidNode,
    /// Length or speed is not usable.
    InvalidEdge,
    /// [`TopologyEditor::update_edge`] tried to move an edge to other nodes.
    EndpointsChanged(EdgeHandle),
    /// A turn rule names two edges that do not meet at a node.
    NotAdjacent {
        /// Incoming edge.
        from: EdgeHandle,
        /// Outgoing edge.
        to: EdgeHandle,
    },
    /// A node cannot be removed while a live edge uses it.
    NodeInUse(NodeId),
    /// The mirror is dirty (an engine edit is not synced yet).
    DirtyMirror,
    /// An incoming edge has more than [`MAX_TURNS_PER_EDGE`] turns.
    TooManyTurns {
        /// Slot of the incoming edge.
        slot: u32,
        /// Number of turns found.
        count: usize,
    },
    /// A table does not fit the 32-bit index space.
    CapacityOverflow(&'static str),
    /// A snapshot is not a consistent editor state.
    InvalidSnapshot(&'static str),
}

impl fmt::Display for GraphError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::StaleHandle(h) => write!(f, "stale edge handle {h:?}"),
            Self::UnknownNode(n) => write!(f, "unknown node {n:?}"),
            Self::InvalidNode => write!(f, "node coordinates are not finite"),
            Self::InvalidEdge => write!(f, "edge length or speed is invalid"),
            Self::EndpointsChanged(h) => write!(f, "update of {h:?} changes its endpoints"),
            Self::NotAdjacent { from, to } => {
                write!(f, "edges {from:?} and {to:?} do not meet at a node")
            }
            Self::NodeInUse(n) => write!(f, "node {n:?} still has live edges"),
            Self::DirtyMirror => write!(f, "topology mirror is dirty (not synced)"),
            Self::TooManyTurns { slot, count } => {
                write!(
                    f,
                    "edge slot {slot} has {count} turns (max {MAX_TURNS_PER_EDGE})"
                )
            }
            Self::CapacityOverflow(what) => write!(f, "{what} exceed the 32-bit index space"),
            Self::InvalidSnapshot(what) => write!(f, "invalid snapshot: {what}"),
        }
    }
}

impl std::error::Error for GraphError {}

fn len_u32(len: usize, what: &'static str) -> Result<u32, GraphError> {
    to_u32(len).ok_or(GraphError::CapacityOverflow(what))
}

#[derive(Clone, Copy, Debug)]
struct SlotEntry {
    generation: u32,
    alive: bool,
    spec: EdgeSpec,
    /// External (engine) key bound to the live edge in this slot.
    ext_key: Option<u64>,
}

#[derive(Clone, Copy, Debug)]
struct StoredRule {
    from_gen: u32,
    to_gen: u32,
    rule: Option<TurnRule>,
    engine_key: Option<u32>,
}

/// Reusable scratch buffers for [`TopologyEditor::freeze_with_scratch`].
#[derive(Clone, Debug, Default)]
pub struct FreezeScratch {
    out_off: Vec<u32>,
    cursor: Vec<u32>,
    out_edges: Vec<u32>,
    rev_cursor: Vec<u32>,
}

impl FreezeScratch {
    /// Heap bytes owned.
    #[must_use]
    pub fn heap_bytes(&self) -> u64 {
        self.out_off.heap_bytes()
            + self.cursor.heap_bytes()
            + self.out_edges.heap_bytes()
            + self.rev_cursor.heap_bytes()
    }
}

/// Mutable main-thread mirror of the engine road network.
///
/// The editor issues [`EdgeHandle`]s and owns the generation counters. It is
/// never shared with workers; call [`TopologyEditor::freeze`] to produce an
/// immutable [`RoadGraph`] snapshot. See the module docs for the mirror
/// contract.
#[derive(Clone, Debug)]
pub struct TopologyEditor {
    nodes: Vec<[f32; 2]>,
    node_alive: Vec<bool>,
    node_refs: Vec<u32>,
    node_free: Vec<u32>,
    slots: Vec<SlotEntry>,
    free: Vec<u32>,
    rules: HashMap<(u32, u32), StoredRule>,
    /// Per slot: the other slots that share an explicit rule with it.
    rule_partners: Vec<Vec<u32>>,
    ext_map: HashMap<u64, EdgeHandle>,
    live: u32,
    topology_rev: u64,
    city_gen: u32,
    lineage: u64,
    dirty: bool,
    dirty_epoch: u64,
    scratch: FreezeScratch,
}

impl TopologyEditor {
    /// Creates an empty editor for city generation `city_gen`.
    ///
    /// The first `topology_rev` comes from a process-wide clock, so a new
    /// editor never repeats the stamp of an older one.
    #[must_use]
    pub fn new(city_gen: u32) -> Self {
        Self {
            nodes: Vec::new(),
            node_alive: Vec::new(),
            node_refs: Vec::new(),
            node_free: Vec::new(),
            slots: Vec::new(),
            free: Vec::new(),
            rules: HashMap::new(),
            rule_partners: Vec::new(),
            ext_map: HashMap::new(),
            live: 0,
            topology_rev: next_rev(0),
            city_gen,
            lineage: next_lineage(),
            dirty: false,
            dirty_epoch: 0,
            scratch: FreezeScratch::default(),
        }
    }

    /// Current stamp. A frozen graph carries the stamp of the editor state.
    #[must_use]
    pub fn stamp(&self) -> GraphStamp {
        GraphStamp {
            topology_rev: self.topology_rev,
            city_gen: self.city_gen,
            lineage: self.lineage,
        }
    }

    fn bump(&mut self) {
        self.topology_rev = next_rev(self.topology_rev);
    }

    /// Starts a batch of edits that moves `topology_rev` only once.
    ///
    /// The stamp moves at the first successful edit of the batch. No reader
    /// can observe the editor before the batch is dropped (it holds
    /// `&mut self`), so this is the same as one bump at commit.
    pub fn begin_batch(&mut self) -> EditBatch<'_> {
        EditBatch {
            ed: self,
            touched: false,
        }
    }

    /// Runs `f` inside one [`EditBatch`] and returns its result.
    pub fn batch<R>(&mut self, f: impl FnOnce(&mut EditBatch<'_>) -> R) -> R {
        let mut b = self.begin_batch();
        f(&mut b)
    }

    // ----------------------------------------------------------------------
    // Lazy-sync dirty epoch.

    /// Marks the mirror as out of date (an engine edit happened that is not
    /// applied yet). Moves the stamp at once, so every stamp-checked read
    /// returns `None` until the next sync. Bumps [`Self::dirty_epoch`].
    pub fn mark_dirty(&mut self) {
        self.dirty = true;
        self.dirty_epoch = self.dirty_epoch.wrapping_add(1);
        self.bump();
    }

    /// Marks the mirror as synced with the engine again.
    pub fn clear_dirty(&mut self) {
        self.dirty = false;
    }

    /// Returns `true` between [`Self::mark_dirty`] and [`Self::clear_dirty`].
    #[must_use]
    pub fn is_dirty(&self) -> bool {
        self.dirty
    }

    /// Number of [`Self::mark_dirty`] calls so far.
    #[must_use]
    pub fn dirty_epoch(&self) -> u64 {
        self.dirty_epoch
    }

    /// Returns `true` if `graph` is a frozen copy of the current, synced
    /// editor state. Outputs solved on `graph` may be used only then.
    #[must_use]
    pub fn is_synced_with(&self, graph: &RoadGraph) -> bool {
        !self.dirty && graph.stamp() == self.stamp()
    }

    // ----------------------------------------------------------------------
    // Nodes.

    fn add_node_inner(&mut self, x: f32, y: f32) -> Result<NodeId, GraphError> {
        if !x.is_finite() || !y.is_finite() {
            return Err(GraphError::InvalidNode);
        }
        if let Some(id) = self.node_free.pop() {
            let i = id as usize;
            if let (Some(p), Some(a), Some(r)) = (
                self.nodes.get_mut(i),
                self.node_alive.get_mut(i),
                self.node_refs.get_mut(i),
            ) {
                *p = [x, y];
                *a = true;
                *r = 0;
                return Ok(NodeId(id));
            }
        }
        let id = len_u32(self.nodes.len(), "nodes")?;
        self.nodes.push([x, y]);
        self.node_alive.push(true);
        self.node_refs.push(0);
        Ok(NodeId(id))
    }

    /// Adds an intersection at `(x, y)` metres. Removed node ids are reused.
    ///
    /// # Errors
    /// [`GraphError::InvalidNode`] for non-finite coordinates and
    /// [`GraphError::CapacityOverflow`] past `u32::MAX - 1` nodes.
    pub fn add_node(&mut self, x: f32, y: f32) -> Result<NodeId, GraphError> {
        let id = self.add_node_inner(x, y)?;
        self.bump();
        Ok(id)
    }

    fn remove_node_inner(&mut self, node: NodeId) -> Result<(), GraphError> {
        let i = node.0 as usize;
        if !self.node_alive.get(i).copied().unwrap_or(false) {
            return Err(GraphError::UnknownNode(node));
        }
        if self.node_refs.get(i).copied().unwrap_or(0) > 0 {
            return Err(GraphError::NodeInUse(node));
        }
        if let Some(a) = self.node_alive.get_mut(i) {
            *a = false;
        }
        self.node_free.push(node.0);
        Ok(())
    }

    /// Removes an intersection. Its id is reused by a later [`Self::add_node`].
    ///
    /// # Errors
    /// [`GraphError::UnknownNode`] if the node is not live, and
    /// [`GraphError::NodeInUse`] while a live edge starts or ends there.
    pub fn remove_node(&mut self, node: NodeId) -> Result<(), GraphError> {
        self.remove_node_inner(node)?;
        self.bump();
        Ok(())
    }

    /// Returns `true` if `node` is a live intersection.
    #[must_use]
    pub fn is_node_alive(&self, node: NodeId) -> bool {
        self.node_alive
            .get(node.0 as usize)
            .copied()
            .unwrap_or(false)
    }

    /// Number of node ids (live and removed).
    #[must_use]
    pub fn node_count(&self) -> u32 {
        to_u32(self.nodes.len()).unwrap_or(NO_SLOT)
    }

    /// Number of live nodes.
    #[must_use]
    pub fn live_node_count(&self) -> u32 {
        to_u32(self.node_alive.iter().filter(|&&a| a).count()).unwrap_or(NO_SLOT)
    }

    /// Position of a live node in metres.
    #[must_use]
    pub fn node_pos(&self, node: NodeId) -> Option<[f32; 2]> {
        if self.is_node_alive(node) {
            self.nodes.get(node.0 as usize).copied()
        } else {
            None
        }
    }

    fn node_ref(&mut self, node: NodeId, add: bool) {
        if let Some(r) = self.node_refs.get_mut(node.0 as usize) {
            *r = if add {
                r.saturating_add(1)
            } else {
                r.saturating_sub(1)
            };
        }
    }

    // ----------------------------------------------------------------------
    // Edges.

    fn add_edge_inner(&mut self, spec: EdgeSpec) -> Result<EdgeHandle, GraphError> {
        for node in [spec.from, spec.to] {
            if !self.is_node_alive(node) {
                return Err(GraphError::UnknownNode(node));
            }
        }
        if !spec.is_valid() {
            return Err(GraphError::InvalidEdge);
        }
        let reused = self
            .free
            .pop()
            .and_then(|slot| self.slots.get_mut(slot as usize).map(|e| (slot, e)));
        let handle = if let Some((slot, entry)) = reused {
            entry.alive = true;
            entry.spec = spec;
            entry.ext_key = None;
            EdgeHandle::new(slot, entry.generation)
        } else {
            let slot = len_u32(self.slots.len(), "edge slots")?;
            self.slots.push(SlotEntry {
                generation: 1,
                alive: true,
                spec,
                ext_key: None,
            });
            self.rule_partners.push(Vec::new());
            EdgeHandle::new(slot, 1)
        };
        self.node_ref(spec.from, true);
        self.node_ref(spec.to, true);
        self.live += 1;
        Ok(handle)
    }

    /// Adds a directed edge and returns its handle.
    ///
    /// Freed slots are reused LIFO. A reused slot carries the generation that
    /// was bumped when the previous edge was removed.
    ///
    /// # Errors
    /// Fails on unknown nodes, invalid length or speed, or index overflow.
    pub fn add_edge(&mut self, spec: EdgeSpec) -> Result<EdgeHandle, GraphError> {
        let h = self.add_edge_inner(spec)?;
        self.bump();
        Ok(h)
    }

    fn remove_edge_inner(&mut self, handle: EdgeHandle) -> Result<EdgeSpec, GraphError> {
        if !self.is_valid(handle) {
            return Err(GraphError::StaleHandle(handle));
        }
        let slot = handle.slot;
        let Some(entry) = self.slots.get_mut(slot as usize) else {
            return Err(GraphError::StaleHandle(handle));
        };
        entry.alive = false;
        entry.generation = next_generation(entry.generation);
        let spec = entry.spec;
        if let Some(key) = entry.ext_key.take() {
            self.ext_map.remove(&key);
        }
        self.free.push(slot);
        self.live -= 1;
        self.node_ref(spec.from, false);
        self.node_ref(spec.to, false);
        // Drop the rules of this edge through the incident index: cost is
        // proportional to the edge's own rules, not to all rules.
        if let Some(partners) = self.rule_partners.get_mut(slot as usize) {
            let partners = std::mem::take(partners);
            for &p in &partners {
                self.rules.remove(&(slot, p));
                self.rules.remove(&(p, slot));
                if p != slot
                    && let Some(list) = self.rule_partners.get_mut(p as usize)
                {
                    list.retain(|&x| x != slot);
                }
            }
            // Give the (now empty) buffer back to keep its capacity.
            if let Some(list) = self.rule_partners.get_mut(slot as usize) {
                *list = partners;
                list.clear();
            }
        }
        Ok(spec)
    }

    /// Removes (bulldozes) an edge and returns its spec.
    ///
    /// The slot generation is bumped, the edge's turn rules and its external
    /// key binding are dropped.
    ///
    /// # Errors
    /// Returns [`GraphError::StaleHandle`] if the handle is not valid.
    pub fn remove_edge(&mut self, handle: EdgeHandle) -> Result<EdgeSpec, GraphError> {
        let spec = self.remove_edge_inner(handle)?;
        self.bump();
        Ok(spec)
    }

    fn update_edge_inner(&mut self, handle: EdgeHandle, spec: EdgeSpec) -> Result<(), GraphError> {
        if !self.is_valid(handle) {
            return Err(GraphError::StaleHandle(handle));
        }
        if !spec.is_valid() {
            return Err(GraphError::InvalidEdge);
        }
        let Some(entry) = self.slots.get_mut(handle.slot as usize) else {
            return Err(GraphError::StaleHandle(handle));
        };
        if entry.spec.from != spec.from || entry.spec.to != spec.to {
            return Err(GraphError::EndpointsChanged(handle));
        }
        entry.spec = spec;
        Ok(())
    }

    /// Upgrades an edge in place (speed, lanes, length, class mask, signal,
    /// ramp flag). The endpoints must stay the same.
    ///
    /// The edge keeps its slot and generation, so its handle, its turn rules,
    /// its external key and its congestion history stay valid.
    ///
    /// # Errors
    /// [`GraphError::StaleHandle`], [`GraphError::InvalidEdge`] or
    /// [`GraphError::EndpointsChanged`].
    pub fn update_edge(&mut self, handle: EdgeHandle, spec: EdgeSpec) -> Result<(), GraphError> {
        self.update_edge_inner(handle, spec)?;
        self.bump();
        Ok(())
    }

    /// Returns `true` when the handle names a live edge of this generation.
    #[must_use]
    pub fn is_valid(&self, handle: EdgeHandle) -> bool {
        self.slots
            .get(handle.slot as usize)
            .is_some_and(|e| e.alive && e.generation == handle.generation)
    }

    /// Spec of a live edge.
    #[must_use]
    pub fn spec(&self, handle: EdgeHandle) -> Option<&EdgeSpec> {
        self.slots
            .get(handle.slot as usize)
            .filter(|e| e.alive && e.generation == handle.generation)
            .map(|e| &e.spec)
    }

    /// Handle of the live edge in `slot`, if any.
    #[must_use]
    pub fn handle_at(&self, slot: u32) -> Option<EdgeHandle> {
        self.slots
            .get(slot as usize)
            .filter(|e| e.alive)
            .map(|e| EdgeHandle::new(slot, e.generation))
    }

    /// Number of live edges.
    #[must_use]
    pub fn live_edge_count(&self) -> u32 {
        self.live
    }

    /// Number of edge slots (live and free).
    #[must_use]
    pub fn slot_count(&self) -> u32 {
        to_u32(self.slots.len()).unwrap_or(NO_SLOT)
    }

    /// Iterates over the handles of all live edges in slot order.
    pub fn live_handles(&self) -> impl Iterator<Item = EdgeHandle> + '_ {
        (0..self.slot_count()).filter_map(|slot| self.handle_at(slot))
    }

    // ----------------------------------------------------------------------
    // External (engine) keys.

    /// Binds the opaque engine key `key` to the live edge `handle`.
    ///
    /// An edge has at most one key and a key names at most one edge: older
    /// bindings of either side are replaced. The binding is dropped when the
    /// edge is removed or the city reloads, so a key never resolves to a new
    /// edge that reuses the slot (ABA).
    ///
    /// # Errors
    /// [`GraphError::StaleHandle`] if `handle` is not valid.
    pub fn bind_external(&mut self, key: u64, handle: EdgeHandle) -> Result<(), GraphError> {
        if !self.is_valid(handle) {
            return Err(GraphError::StaleHandle(handle));
        }
        if let Some(old) = self
            .slots
            .get_mut(handle.slot as usize)
            .and_then(|e| e.ext_key.take())
        {
            self.ext_map.remove(&old);
        }
        if let Some(prev) = self.ext_map.insert(key, handle)
            && prev != handle
            && let Some(e) = self.slots.get_mut(prev.slot as usize)
            && e.ext_key == Some(key)
        {
            e.ext_key = None;
        }
        if let Some(e) = self.slots.get_mut(handle.slot as usize) {
            e.ext_key = Some(key);
        }
        Ok(())
    }

    /// Removes the binding of `key`. Returns the edge it named, if live.
    pub fn unbind_external(&mut self, key: u64) -> Option<EdgeHandle> {
        let h = self.ext_map.remove(&key)?;
        let e = self.slots.get_mut(h.slot as usize)?;
        if e.ext_key == Some(key) {
            e.ext_key = None;
        }
        (e.alive && e.generation == h.generation).then_some(h)
    }

    /// Live edge bound to engine key `key`.
    #[must_use]
    pub fn edge_for_external(&self, key: u64) -> Option<EdgeHandle> {
        self.ext_map
            .get(&key)
            .copied()
            .filter(|&h| self.is_valid(h))
    }

    /// Engine key bound to the live edge `handle`.
    #[must_use]
    pub fn external_key(&self, handle: EdgeHandle) -> Option<u64> {
        self.slots
            .get(handle.slot as usize)
            .filter(|e| e.alive && e.generation == handle.generation)
            .and_then(|e| e.ext_key)
    }

    /// Number of bound engine keys.
    #[must_use]
    pub fn external_count(&self) -> usize {
        self.ext_map.len()
    }

    // ----------------------------------------------------------------------
    // Turns.

    /// Geometric kind of the turn `from -> to`, or `None` if the two edges do
    /// not meet at a node.
    #[must_use]
    pub fn turn_kind(&self, from: EdgeHandle, to: EdgeHandle) -> Option<TurnKind> {
        let a = self.spec(from)?;
        let b = self.spec(to)?;
        (a.to == b.from).then(|| classify_turn(&self.nodes, a, b))
    }

    fn check_turn_pair(&self, from: EdgeHandle, to: EdgeHandle) -> Result<(), GraphError> {
        let a = self.spec(from).ok_or(GraphError::StaleHandle(from))?;
        let b = self.spec(to).ok_or(GraphError::StaleHandle(to))?;
        if a.to != b.from {
            return Err(GraphError::NotAdjacent { from, to });
        }
        Ok(())
    }

    fn link_partners(&mut self, a: u32, b: u32) {
        for (x, y) in [(a, b), (b, a)] {
            if let Some(list) = self.rule_partners.get_mut(x as usize)
                && !list.contains(&y)
            {
                list.push(y);
            }
        }
    }

    fn unlink_partners(&mut self, a: u32, b: u32) {
        if self.rules.contains_key(&(a, b)) || self.rules.contains_key(&(b, a)) {
            return;
        }
        for (x, y) in [(a, b), (b, a)] {
            if let Some(list) = self.rule_partners.get_mut(x as usize) {
                list.retain(|&p| p != y);
            }
        }
    }

    fn entry_for(&mut self, from: EdgeHandle, to: EdgeHandle) -> &mut StoredRule {
        let e = self
            .rules
            .entry((from.slot, to.slot))
            .or_insert(StoredRule {
                from_gen: from.generation,
                to_gen: to.generation,
                rule: None,
                engine_key: None,
            });
        if e.from_gen != from.generation || e.to_gen != to.generation {
            *e = StoredRule {
                from_gen: from.generation,
                to_gen: to.generation,
                rule: None,
                engine_key: None,
            };
        }
        e
    }

    fn set_turn_rule_inner(
        &mut self,
        from: EdgeHandle,
        to: EdgeHandle,
        rule: TurnRule,
    ) -> Result<(), GraphError> {
        self.check_turn_pair(from, to)?;
        self.entry_for(from, to).rule = Some(rule);
        self.link_partners(from.slot, to.slot);
        Ok(())
    }

    /// Sets an explicit rule for the turn `from -> to`.
    ///
    /// The rule is bound to both edge generations, so it never leaks to a new
    /// edge that later reuses either slot.
    ///
    /// # Errors
    /// [`GraphError::StaleHandle`] if either handle is not valid, and
    /// [`GraphError::NotAdjacent`] if `from` does not end where `to` starts.
    pub fn set_turn_rule(
        &mut self,
        from: EdgeHandle,
        to: EdgeHandle,
        rule: TurnRule,
    ) -> Result<(), GraphError> {
        self.set_turn_rule_inner(from, to, rule)?;
        self.bump();
        Ok(())
    }

    fn set_turn_engine_key_inner(
        &mut self,
        from: EdgeHandle,
        to: EdgeHandle,
        key: Option<u32>,
    ) -> Result<(), GraphError> {
        self.check_turn_pair(from, to)?;
        if key == Some(NO_ENGINE_KEY) {
            return Err(GraphError::CapacityOverflow("engine turn keys"));
        }
        let e = self.entry_for(from, to);
        e.engine_key = key;
        if e.rule.is_none() && e.engine_key.is_none() {
            self.rules.remove(&(from.slot, to.slot));
            self.unlink_partners(from.slot, to.slot);
        } else {
            self.link_partners(from.slot, to.slot);
        }
        Ok(())
    }

    /// Stores the engine's own turn key on the turn `from -> to` (or removes
    /// it with `None`). The key is published in
    /// [`RoadGraph::turn_engine_key`] so hooks can map solver turns back to
    /// engine turn records.
    ///
    /// # Errors
    /// As [`Self::set_turn_rule`]; `Some(NO_ENGINE_KEY)` is rejected.
    pub fn set_turn_engine_key(
        &mut self,
        from: EdgeHandle,
        to: EdgeHandle,
        key: Option<u32>,
    ) -> Result<(), GraphError> {
        self.set_turn_engine_key_inner(from, to, key)?;
        self.bump();
        Ok(())
    }

    fn clear_turn_rule_inner(&mut self, from: EdgeHandle, to: EdgeHandle) -> bool {
        if !self.is_valid(from) || !self.is_valid(to) {
            return false;
        }
        let key = (from.slot, to.slot);
        let Some(e) = self.rules.get_mut(&key) else {
            return false;
        };
        if e.from_gen != from.generation || e.to_gen != to.generation || e.rule.is_none() {
            return false;
        }
        e.rule = None;
        if e.engine_key.is_none() {
            self.rules.remove(&key);
            self.unlink_partners(from.slot, to.slot);
        }
        true
    }

    /// Removes an explicit turn rule. Returns `true` if one existed.
    ///
    /// Both handles must be live and must match the generations the rule was
    /// set with. A stale handle (ABA) returns `false` and leaves the stamp
    /// unchanged.
    pub fn clear_turn_rule(&mut self, from: EdgeHandle, to: EdgeHandle) -> bool {
        let removed = self.clear_turn_rule_inner(from, to);
        if removed {
            self.bump();
        }
        removed
    }

    // ----------------------------------------------------------------------
    // City reload and freeze.

    /// Unloads the city and starts a new city generation.
    ///
    /// Slot generations are kept and bumped, so handles from the previous city
    /// never validate against the next one. External keys, rules and nodes
    /// are dropped. Buffer capacity is kept. The dirty flag is cleared.
    pub fn reload_city(&mut self) {
        self.nodes.clear();
        self.node_alive.clear();
        self.node_refs.clear();
        self.node_free.clear();
        self.free.clear();
        self.rules.clear();
        self.ext_map.clear();
        for list in &mut self.rule_partners {
            list.clear();
        }
        for (slot, entry) in self.slots.iter_mut().enumerate().rev() {
            if entry.alive {
                entry.alive = false;
                entry.generation = next_generation(entry.generation);
            }
            entry.ext_key = None;
            // `slots.len()` fits in u32 (checked on insert).
            if let Some(slot) = to_u32(slot) {
                self.free.push(slot);
            }
        }
        self.live = 0;
        self.dirty = false;
        self.city_gen = self.city_gen.wrapping_add(1);
        self.bump();
    }

    /// Freezes the current topology into a new immutable graph.
    ///
    /// # Errors
    /// See [`TopologyEditor::freeze_with_scratch`].
    pub fn freeze(&self) -> Result<RoadGraph, GraphError> {
        let mut graph = RoadGraph::default();
        let mut scratch = FreezeScratch::default();
        self.freeze_with_scratch(&mut scratch, &mut graph)?;
        Ok(graph)
    }

    /// Freezes into `out`, reusing its buffers and the editor's own scratch
    /// buffers. A steady-state re-freeze does not allocate.
    ///
    /// # Errors
    /// See [`TopologyEditor::freeze_with_scratch`].
    pub fn freeze_into(&mut self, out: &mut RoadGraph) -> Result<(), GraphError> {
        let mut scratch = std::mem::take(&mut self.scratch);
        let r = self.freeze_with_scratch(&mut scratch, out);
        self.scratch = scratch;
        r
    }

    /// Freezes into `out`, reusing `out` and `scratch`.
    ///
    /// # Errors
    /// [`GraphError::DirtyMirror`] while the mirror is dirty; fails if an
    /// edge has more than [`MAX_TURNS_PER_EDGE`] turns or a table overflows
    /// the 32-bit index space. `out` is left empty on error.
    pub fn freeze_with_scratch(
        &self,
        scratch: &mut FreezeScratch,
        out: &mut RoadGraph,
    ) -> Result<(), GraphError> {
        let result = self.freeze_inner(scratch, out);
        if result.is_err() {
            out.clear();
        }
        result
    }

    fn rule_for(&self, from: u32, from_gen: u32, to: u32, to_gen: u32) -> Option<&StoredRule> {
        self.rules
            .get(&(from, to))
            .filter(|r| r.from_gen == from_gen && r.to_gen == to_gen)
    }

    #[allow(clippy::too_many_lines)]
    fn freeze_inner(&self, sc: &mut FreezeScratch, g: &mut RoadGraph) -> Result<(), GraphError> {
        if self.dirty {
            return Err(GraphError::DirtyMirror);
        }
        let n_slots = len_u32(self.slots.len(), "edge slots")?;
        let n_nodes = len_u32(self.nodes.len(), "nodes")?;
        let nn = n_nodes as usize;
        g.clear();
        g.stamp = self.stamp();
        g.slots = n_slots;
        g.live_edges = self.live;
        g.node_pos.extend_from_slice(&self.nodes);

        // Outgoing edges per node (counting sort, slot order inside a node).
        sc.out_off.clear();
        sc.out_off.resize(nn + 1, 0);
        for e in self.slots.iter().filter(|e| e.alive) {
            if let Some(c) = sc.out_off.get_mut(e.spec.from.0 as usize + 1) {
                *c += 1;
            }
        }
        for i in 0..nn {
            sc.out_off[i + 1] += sc.out_off[i];
        }
        sc.cursor.clear();
        sc.cursor.extend_from_slice(&sc.out_off);
        sc.out_edges.clear();
        sc.out_edges.resize(sc.out_off[nn] as usize, NO_SLOT);
        for (slot, e) in (0u32..).zip(&self.slots) {
            if e.alive
                && let Some(c) = sc.cursor.get_mut(e.spec.from.0 as usize)
                && let Some(o) = sc.out_edges.get_mut(*c as usize)
            {
                *o = slot;
                *c += 1;
            }
        }

        // Static per-edge columns.
        for e in &self.slots {
            g.edge_gen.push(e.generation);
            let mut flags = 0;
            if e.alive {
                flags |= FLAG_ALIVE;
            }
            if e.spec.signalized {
                flags |= FLAG_SIGNAL;
            }
            if e.spec.ramp {
                flags |= FLAG_RAMP;
            }
            g.edge_flags.push(flags);
            g.edge_class.push(e.spec.class_mask.0);
            let speed_mps = f32::from(e.spec.speed_kmh.max(1)) / 3.6;
            g.edge_free_flow_ds
                .push(f32_to_u32_sat(e.spec.length_m / speed_mps * 10.0).max(1));
            let jam = f32::from(e.spec.lanes.max(1)) * e.spec.length_m / JAM_SPACING_M;
            g.edge_jam_capacity.push(f32_to_u16_sat(jam).max(1));
            g.edge_capacity
                .push(f32_to_u16_sat(jam / JAM_TO_CRITICAL).max(1));
            g.edge_from.push(e.spec.from.0);
            g.edge_to.push(e.spec.to.0);
        }

        // Forward turns per incoming edge.
        g.turn_off.push(0);
        for (slot, e) in (0u32..).zip(&self.slots) {
            if e.alive {
                let node = e.spec.to.0 as usize;
                let (lo, hi) = match (sc.out_off.get(node), sc.out_off.get(node + 1)) {
                    (Some(&a), Some(&b)) => (a as usize, b as usize),
                    _ => (0, 0),
                };
                let outs = sc.out_edges.get(lo..hi).unwrap_or(&[]);
                // Per-class forward availability, after explicit rules and
                // class masks. A class may make a default U-turn only when
                // it has no legal forward turn.
                let mut forward = ClassMask::NONE;
                for &f in outs {
                    let Some(fe) = self.slots.get(f as usize) else {
                        continue;
                    };
                    if fe.spec.to == e.spec.from {
                        continue;
                    }
                    let base = e.spec.class_mask & fe.spec.class_mask;
                    forward = forward
                        | match self
                            .rule_for(slot, e.generation, f, fe.generation)
                            .and_then(|r| r.rule)
                        {
                            Some(TurnRule::Banned) => ClassMask::NONE,
                            Some(TurnRule::Allowed { mask, .. }) => mask & base,
                            None => base,
                        };
                }
                let start = g.turn_to.len();
                for &f in outs {
                    let Some(fe) = self.slots.get(f as usize) else {
                        continue;
                    };
                    let geometric = classify_turn(&self.nodes, &e.spec, &fe.spec);
                    let stored = self.rule_for(slot, e.generation, f, fe.generation);
                    let engine_key = stored.and_then(|r| r.engine_key).unwrap_or(NO_ENGINE_KEY);
                    let base = e.spec.class_mask & fe.spec.class_mask;
                    let (mask, kind, penalty) = match stored.and_then(|r| r.rule) {
                        Some(TurnRule::Banned) => continue,
                        Some(TurnRule::Allowed {
                            mask,
                            kind,
                            penalty_ds,
                        }) => (mask & base, kind, penalty_ds),
                        None if geometric == TurnKind::UTurn => (
                            base.without(forward),
                            geometric,
                            geometric.default_penalty_ds(),
                        ),
                        None => (base, geometric, geometric.default_penalty_ds()),
                    };
                    if mask.is_empty() {
                        continue;
                    }
                    g.turn_to.push(f);
                    g.turn_penalty_ds.push(penalty);
                    g.turn_mask.push(mask.0);
                    g.turn_kind.push(kind as u8);
                    g.turn_engine_key.push(engine_key);
                }
                let count = g.turn_to.len() - start;
                if count > MAX_TURNS_PER_EDGE {
                    return Err(GraphError::TooManyTurns { slot, count });
                }
            }
            g.turn_off.push(len_u32(g.turn_to.len(), "turns")?);
        }

        // Reverse CSR: for each edge, the turns that enter it.
        let n_turns = g.turn_to.len();
        let ns = n_slots as usize;
        g.rev_off.resize(ns + 1, 0);
        for &t in &g.turn_to {
            if let Some(c) = g.rev_off.get_mut(t as usize + 1) {
                *c += 1;
            }
        }
        for i in 0..ns {
            g.rev_off[i + 1] += g.rev_off[i];
        }
        g.rev_from.resize(n_turns, 0);
        g.rev_turn.resize(n_turns, 0);
        sc.rev_cursor.clear();
        sc.rev_cursor.extend_from_slice(&g.rev_off[..ns]);
        for slot in 0..n_slots {
            let s = slot as usize;
            for t in g.turn_off[s]..g.turn_off[s + 1] {
                let to = g.turn_to[t as usize] as usize;
                let c = sc.rev_cursor[to] as usize;
                g.rev_from[c] = slot;
                g.rev_turn[c] = t;
                sc.rev_cursor[to] += 1;
            }
        }
        Ok(())
    }

    /// All live edges with their specs, in slot order (for snapshots).
    pub fn live_specs(&self) -> impl Iterator<Item = (EdgeHandle, &EdgeSpec)> + '_ {
        (0u32..)
            .zip(&self.slots)
            .filter(|(_, e)| e.alive)
            .map(|(slot, e)| (EdgeHandle::new(slot, e.generation), &e.spec))
    }

    /// All valid explicit turn rules (for snapshots).
    pub fn turn_rules(&self) -> impl Iterator<Item = (EdgeHandle, EdgeHandle, TurnRule)> + '_ {
        self.rules.iter().filter_map(|(&(a, b), r)| {
            let from = EdgeHandle::new(a, r.from_gen);
            let to = EdgeHandle::new(b, r.to_gen);
            let rule = r.rule?;
            (self.is_valid(from) && self.is_valid(to)).then_some((from, to, rule))
        })
    }

    /// All node positions, including removed nodes (for snapshots).
    #[must_use]
    pub fn node_positions(&self) -> &[[f32; 2]] {
        &self.nodes
    }

    /// Heap bytes owned (approximate for the hash maps).
    #[must_use]
    pub fn heap_bytes(&self) -> u64 {
        let partners: u64 = self.rule_partners.iter().map(HeapBytes::heap_bytes).sum();
        let map_entry =
            (std::mem::size_of::<(u32, u32)>() + std::mem::size_of::<StoredRule>()) as u64 + 1;
        let ext_entry = (std::mem::size_of::<u64>() + std::mem::size_of::<EdgeHandle>()) as u64 + 1;
        self.nodes.heap_bytes()
            + self.node_alive.heap_bytes()
            + self.node_refs.heap_bytes()
            + self.node_free.heap_bytes()
            + self.slots.heap_bytes()
            + self.free.heap_bytes()
            + self.rule_partners.heap_bytes()
            + partners
            + (self.rules.capacity() as u64).saturating_mul(map_entry)
            + (self.ext_map.capacity() as u64).saturating_mul(ext_entry)
            + self.scratch.heap_bytes()
    }
}

/// A batch of topology edits that moves `topology_rev` once.
///
/// Created by [`TopologyEditor::begin_batch`] or [`TopologyEditor::batch`].
/// Every edit method behaves like the editor method of the same name.
///
/// The batch offers read-only getters but never the editor itself, so an
/// intermediate topology can never be frozen (or captured) under the
/// batch's final stamp:
///
/// ```compile_fail
/// use traffic_solver::graph::TopologyEditor;
/// let mut ed = TopologyEditor::new(1);
/// ed.batch(|b| {
///     b.add_node(0.0, 0.0).unwrap();
///     let _half_done = b.freeze();
/// });
/// ```
pub struct EditBatch<'a> {
    ed: &'a mut TopologyEditor,
    touched: bool,
}

impl EditBatch<'_> {
    fn touch(&mut self) {
        if !self.touched {
            self.ed.bump();
            self.touched = true;
        }
    }

    fn done<T>(&mut self, r: Result<T, GraphError>) -> Result<T, GraphError> {
        if r.is_ok() {
            self.touch();
        }
        r
    }

    // Read-only getters. The batch deliberately does not hand out the
    // editor itself: the stamp moves at the first edit, so a graph frozen
    // (or a snapshot captured) half-way through the batch would carry the
    // batch's final stamp for an intermediate topology.

    /// Current stamp (already the final stamp once an edit succeeded).
    #[must_use]
    pub fn stamp(&self) -> GraphStamp {
        self.ed.stamp()
    }

    /// See [`TopologyEditor::is_valid`].
    #[must_use]
    pub fn is_valid(&self, handle: EdgeHandle) -> bool {
        self.ed.is_valid(handle)
    }

    /// See [`TopologyEditor::spec`].
    #[must_use]
    pub fn spec(&self, handle: EdgeHandle) -> Option<&EdgeSpec> {
        self.ed.spec(handle)
    }

    /// See [`TopologyEditor::handle_at`].
    #[must_use]
    pub fn handle_at(&self, slot: u32) -> Option<EdgeHandle> {
        self.ed.handle_at(slot)
    }

    /// See [`TopologyEditor::edge_for_external`].
    #[must_use]
    pub fn edge_for_external(&self, key: u64) -> Option<EdgeHandle> {
        self.ed.edge_for_external(key)
    }

    /// See [`TopologyEditor::is_node_alive`].
    #[must_use]
    pub fn is_node_alive(&self, node: NodeId) -> bool {
        self.ed.is_node_alive(node)
    }

    /// See [`TopologyEditor::node_pos`].
    #[must_use]
    pub fn node_pos(&self, node: NodeId) -> Option<[f32; 2]> {
        self.ed.node_pos(node)
    }

    /// See [`TopologyEditor::live_edge_count`].
    #[must_use]
    pub fn live_edge_count(&self) -> u32 {
        self.ed.live_edge_count()
    }

    /// See [`TopologyEditor::add_node`].
    ///
    /// # Errors
    /// As [`TopologyEditor::add_node`].
    pub fn add_node(&mut self, x: f32, y: f32) -> Result<NodeId, GraphError> {
        let r = self.ed.add_node_inner(x, y);
        self.done(r)
    }

    /// See [`TopologyEditor::remove_node`].
    ///
    /// # Errors
    /// As [`TopologyEditor::remove_node`].
    pub fn remove_node(&mut self, node: NodeId) -> Result<(), GraphError> {
        let r = self.ed.remove_node_inner(node);
        self.done(r)
    }

    /// See [`TopologyEditor::add_edge`].
    ///
    /// # Errors
    /// As [`TopologyEditor::add_edge`].
    pub fn add_edge(&mut self, spec: EdgeSpec) -> Result<EdgeHandle, GraphError> {
        let r = self.ed.add_edge_inner(spec);
        self.done(r)
    }

    /// See [`TopologyEditor::remove_edge`].
    ///
    /// # Errors
    /// As [`TopologyEditor::remove_edge`].
    pub fn remove_edge(&mut self, handle: EdgeHandle) -> Result<EdgeSpec, GraphError> {
        let r = self.ed.remove_edge_inner(handle);
        self.done(r)
    }

    /// See [`TopologyEditor::update_edge`].
    ///
    /// # Errors
    /// As [`TopologyEditor::update_edge`].
    pub fn update_edge(&mut self, handle: EdgeHandle, spec: EdgeSpec) -> Result<(), GraphError> {
        let r = self.ed.update_edge_inner(handle, spec);
        self.done(r)
    }

    /// See [`TopologyEditor::set_turn_rule`].
    ///
    /// # Errors
    /// As [`TopologyEditor::set_turn_rule`].
    pub fn set_turn_rule(
        &mut self,
        from: EdgeHandle,
        to: EdgeHandle,
        rule: TurnRule,
    ) -> Result<(), GraphError> {
        let r = self.ed.set_turn_rule_inner(from, to, rule);
        self.done(r)
    }

    /// See [`TopologyEditor::set_turn_engine_key`].
    ///
    /// # Errors
    /// As [`TopologyEditor::set_turn_engine_key`].
    pub fn set_turn_engine_key(
        &mut self,
        from: EdgeHandle,
        to: EdgeHandle,
        key: Option<u32>,
    ) -> Result<(), GraphError> {
        let r = self.ed.set_turn_engine_key_inner(from, to, key);
        self.done(r)
    }

    /// See [`TopologyEditor::clear_turn_rule`].
    pub fn clear_turn_rule(&mut self, from: EdgeHandle, to: EdgeHandle) -> bool {
        let removed = self.ed.clear_turn_rule_inner(from, to);
        if removed {
            self.touch();
        }
        removed
    }

    /// See [`TopologyEditor::bind_external`] (does not move the stamp).
    ///
    /// # Errors
    /// As [`TopologyEditor::bind_external`].
    pub fn bind_external(&mut self, key: u64, handle: EdgeHandle) -> Result<(), GraphError> {
        self.ed.bind_external(key, handle)
    }

    /// Ends the batch and returns the resulting stamp.
    #[must_use]
    pub fn commit(self) -> GraphStamp {
        self.ed.stamp()
    }
}

#[cfg(feature = "snapshot")]
impl TopologyEditor {
    /// Captures the full editor state, including dead slots and generations.
    pub(crate) fn capture_snapshot(&self) -> crate::snapshot::TopologySnapshot {
        use crate::snapshot::{RuleRecord, SlotRecord, TopologySnapshot};
        let mut rules: Vec<RuleRecord> = self
            .rules
            .iter()
            .filter_map(|(&(a, b), r)| {
                let from = EdgeHandle::new(a, r.from_gen);
                let to = EdgeHandle::new(b, r.to_gen);
                (self.is_valid(from) && self.is_valid(to)).then_some(RuleRecord {
                    from,
                    to,
                    rule: r.rule,
                    engine_turn_key: r.engine_key,
                })
            })
            .collect();
        rules.sort_by_key(|r| (r.from, r.to));
        TopologySnapshot {
            version: TopologySnapshot::VERSION,
            stamp: self.stamp(),
            dirty: self.dirty,
            dirty_epoch: self.dirty_epoch,
            nodes: self.nodes.clone(),
            dead_nodes: self.node_free.clone(),
            slots: self
                .slots
                .iter()
                .map(|e| SlotRecord {
                    generation: e.generation,
                    alive: e.alive,
                    spec: e.spec,
                })
                .collect(),
            rules,
            free_list: self.free.clone(),
        }
    }

    /// Rebuilds an editor with identical slots, generations and stamp.
    ///
    /// Every invariant is checked: node coordinates are finite, generations
    /// are never 0, live edges have valid specs and live end nodes, the free
    /// lists are exact permutations of the dead slots and nodes, and rules
    /// name adjacent live edges.
    pub(crate) fn restore_snapshot(
        snap: &crate::snapshot::TopologySnapshot,
    ) -> Result<Self, GraphError> {
        let bad = GraphError::InvalidSnapshot;
        if snap.stamp.topology_rev == u64::MAX {
            // The revision clock saturates there: every later edit would
            // reuse the same frozen stamp.
            return Err(bad("topology revision is exhausted"));
        }
        let mut ed = Self::new(snap.stamp.city_gen);
        let n_nodes = len_u32(snap.nodes.len(), "nodes")? as usize;
        if snap
            .nodes
            .iter()
            .any(|p| !p[0].is_finite() || !p[1].is_finite())
        {
            return Err(bad("non-finite node coordinates"));
        }
        ed.nodes.clone_from(&snap.nodes);
        ed.node_alive.resize(n_nodes, true);
        ed.node_refs.resize(n_nodes, 0);
        for &n in &snap.dead_nodes {
            match ed.node_alive.get_mut(n as usize) {
                Some(a) if *a => *a = false,
                _ => return Err(bad("dead-node list names an unknown or repeated node")),
            }
            ed.node_free.push(n);
        }
        len_u32(snap.slots.len(), "edge slots")?;
        for rec in &snap.slots {
            if rec.generation == 0 {
                return Err(bad("slot generation 0"));
            }
            if rec.alive {
                for node in [rec.spec.from, rec.spec.to] {
                    if !ed.is_node_alive(node) {
                        return Err(GraphError::UnknownNode(node));
                    }
                }
                if !rec.spec.is_valid() {
                    return Err(GraphError::InvalidEdge);
                }
                ed.live += 1;
                ed.node_ref(rec.spec.from, true);
                ed.node_ref(rec.spec.to, true);
            }
            ed.slots.push(SlotEntry {
                generation: rec.generation,
                alive: rec.alive,
                spec: rec.spec,
                ext_key: None,
            });
            ed.rule_partners.push(Vec::new());
        }
        // Keep the free-list order so future edits reuse the same slots. It
        // must be an exact permutation of the dead slots.
        let mut seen = vec![false; snap.slots.len()];
        for &slot in &snap.free_list {
            let s = slot as usize;
            match (snap.slots.get(s), seen.get_mut(s)) {
                (Some(rec), Some(seen)) if !rec.alive && !*seen => {
                    *seen = true;
                    ed.free.push(slot);
                }
                _ => return Err(bad("free list names a live, unknown or repeated slot")),
            }
        }
        if ed.free.len() + ed.live as usize != ed.slots.len() {
            return Err(bad("free list does not cover every dead slot"));
        }
        for r in &snap.rules {
            if let Some(rule) = r.rule {
                ed.set_turn_rule_inner(r.from, r.to, rule)?;
            }
            if r.engine_turn_key.is_some() {
                ed.set_turn_engine_key_inner(r.from, r.to, r.engine_turn_key)?;
            }
        }
        ed.topology_rev = snap.stamp.topology_rev;
        REV_CLOCK.fetch_max(snap.stamp.topology_rev, Ordering::Relaxed);
        // Keep the lineage of the captured editor (a snapshot of an older
        // format has none and gets the fresh one from `new`). New editors
        // never reuse a restored lineage.
        if snap.stamp.lineage != 0 {
            ed.lineage = snap.stamp.lineage;
            LINEAGE_CLOCK.fetch_max(snap.stamp.lineage, Ordering::Relaxed);
        }
        ed.dirty = snap.dirty;
        ed.dirty_epoch = snap.dirty_epoch;
        Ok(ed)
    }
}

const fn next_generation(generation: u32) -> u32 {
    // Generation 0 is never issued, so `EdgeHandle::default()` never validates.
    match generation.wrapping_add(1) {
        0 => 1,
        g => g,
    }
}

/// `cos(angle) >= 0.82` counts as straight on. Compared squared, so no
/// square root (or libm `hypot`) is needed.
const COS_STRAIGHT: f64 = 0.82;
const MIN_LEN_SQ: f64 = 1.0e-12;

/// Classifies a turn with plain `f64` arithmetic (products of `f32` inputs
/// are exact in `f64`), so `i686` and `x86_64` give identical results.
fn classify_turn(nodes: &[[f32; 2]], e: &EdgeSpec, f: &EdgeSpec) -> TurnKind {
    if f.to == e.from {
        return TurnKind::UTurn;
    }
    if e.ramp || f.ramp {
        return TurnKind::Merge;
    }
    let pos = |n: NodeId| {
        let p = nodes.get(n.0 as usize).copied().unwrap_or([0.0, 0.0]);
        [f64::from(p[0]), f64::from(p[1])]
    };
    let (a, b, c) = (pos(e.from), pos(e.to), pos(f.to));
    let (ix, iy) = (b[0] - a[0], b[1] - a[1]);
    let (ox, oy) = (c[0] - b[0], c[1] - b[1]);
    let li2 = ix * ix + iy * iy;
    let lo2 = ox * ox + oy * oy;
    if li2 <= MIN_LEN_SQ || lo2 <= MIN_LEN_SQ {
        return TurnKind::Straight;
    }
    let dot = ix * ox + iy * oy;
    if dot > 0.0 && dot * dot >= COS_STRAIGHT * COS_STRAIGHT * li2 * lo2 {
        TurnKind::Straight
    } else if ix * oy - iy * ox > 0.0 {
        // Counter-clockwise with y pointing up.
        TurnKind::Left
    } else {
        TurnKind::Right
    }
}

/// Immutable edge-based CSR road graph snapshot.
///
/// Slots are indexed by `u32`. Dead slots stay in the tables (with no turns)
/// so slot indices are stable between snapshots.
#[derive(Clone, Debug, Default)]
pub struct RoadGraph {
    stamp: GraphStamp,
    slots: u32,
    live_edges: u32,
    edge_gen: Vec<u32>,
    edge_flags: Vec<u8>,
    edge_class: Vec<u8>,
    edge_free_flow_ds: Vec<u32>,
    edge_capacity: Vec<u16>,
    edge_jam_capacity: Vec<u16>,
    edge_from: Vec<u32>,
    edge_to: Vec<u32>,
    turn_off: Vec<u32>,
    turn_to: Vec<u32>,
    turn_penalty_ds: Vec<u16>,
    turn_mask: Vec<u8>,
    turn_kind: Vec<u8>,
    turn_engine_key: Vec<u32>,
    rev_off: Vec<u32>,
    rev_from: Vec<u32>,
    rev_turn: Vec<u32>,
    node_pos: Vec<[f32; 2]>,
}

impl RoadGraph {
    fn clear(&mut self) {
        self.stamp = GraphStamp::default();
        self.slots = 0;
        self.live_edges = 0;
        self.edge_gen.clear();
        self.edge_flags.clear();
        self.edge_class.clear();
        self.edge_free_flow_ds.clear();
        self.edge_capacity.clear();
        self.edge_jam_capacity.clear();
        self.edge_from.clear();
        self.edge_to.clear();
        self.turn_off.clear();
        self.turn_to.clear();
        self.turn_penalty_ds.clear();
        self.turn_mask.clear();
        self.turn_kind.clear();
        self.turn_engine_key.clear();
        self.rev_off.clear();
        self.rev_from.clear();
        self.rev_turn.clear();
        self.node_pos.clear();
    }

    /// Stamp of the topology this graph was frozen from.
    #[must_use]
    pub fn stamp(&self) -> GraphStamp {
        self.stamp
    }

    /// Number of edge slots (live and dead).
    #[must_use]
    pub fn slot_count(&self) -> u32 {
        self.slots
    }

    /// Number of live edges.
    #[must_use]
    pub fn live_edge_count(&self) -> u32 {
        self.live_edges
    }

    /// Number of legal turns.
    #[must_use]
    pub fn turn_count(&self) -> u32 {
        self.turn_off.last().copied().unwrap_or(0)
    }

    /// Returns `true` if `handle` names a live edge of the same generation.
    #[must_use]
    pub fn validate(&self, handle: EdgeHandle) -> bool {
        let s = handle.slot as usize;
        self.edge_gen.get(s) == Some(&handle.generation)
            && self.edge_flags.get(s).is_some_and(|f| f & FLAG_ALIVE != 0)
    }

    /// Handle of the live edge in `slot`.
    #[must_use]
    pub fn handle_at(&self, slot: u32) -> Option<EdgeHandle> {
        if !self.is_alive(slot) {
            return None;
        }
        let generation = *self.edge_gen.get(slot as usize)?;
        Some(EdgeHandle::new(slot, generation))
    }

    /// Iterates over all live edge handles in slot order.
    pub fn live_handles(&self) -> impl Iterator<Item = EdgeHandle> + '_ {
        (0..self.slots).filter_map(|s| self.handle_at(s))
    }

    /// Returns `true` if `slot` holds a live edge.
    #[must_use]
    pub fn is_alive(&self, slot: u32) -> bool {
        self.edge_flags
            .get(slot as usize)
            .is_some_and(|f| f & FLAG_ALIVE != 0)
    }

    /// Generation stored for `slot` (0 if out of range).
    #[must_use]
    pub fn generation_at(&self, slot: u32) -> u32 {
        self.edge_gen.get(slot as usize).copied().unwrap_or(0)
    }

    /// Returns `true` if a signal controls the end of the edge.
    #[must_use]
    pub fn is_signalized(&self, slot: u32) -> bool {
        self.edge_flags
            .get(slot as usize)
            .is_some_and(|f| f & FLAG_SIGNAL != 0)
    }

    /// Returns `true` if the edge is a highway ramp.
    #[must_use]
    pub fn is_ramp(&self, slot: u32) -> bool {
        self.edge_flags
            .get(slot as usize)
            .is_some_and(|f| f & FLAG_RAMP != 0)
    }

    /// Classes allowed on the edge.
    #[must_use]
    pub fn class_mask(&self, slot: u32) -> ClassMask {
        ClassMask(self.edge_class.get(slot as usize).copied().unwrap_or(0))
    }

    /// Free-flow traversal time in deciseconds (at least 1).
    #[must_use]
    pub fn free_flow_ds(&self, slot: u32) -> u32 {
        self.edge_free_flow_ds
            .get(slot as usize)
            .copied()
            .unwrap_or(u32::MAX)
    }

    /// Critical (BPR) vehicle capacity of the edge: jam capacity divided by
    /// [`JAM_TO_CRITICAL`] (at least 1). A load at this value has a
    /// volume / capacity ratio of 1.
    #[must_use]
    pub fn capacity(&self, slot: u32) -> u16 {
        self.edge_capacity.get(slot as usize).copied().unwrap_or(1)
    }

    /// Vehicles that fit on the edge bumper to bumper (at least 1).
    #[must_use]
    pub fn jam_capacity(&self, slot: u32) -> u16 {
        self.edge_jam_capacity
            .get(slot as usize)
            .copied()
            .unwrap_or(1)
    }

    /// Start and end node of the edge in `slot` (`None` if out of range).
    #[must_use]
    pub fn endpoints(&self, slot: u32) -> Option<(NodeId, NodeId)> {
        let s = slot as usize;
        Some((
            NodeId(*self.edge_from.get(s)?),
            NodeId(*self.edge_to.get(s)?),
        ))
    }

    /// Position of a node in metres.
    #[must_use]
    pub fn node_pos(&self, node: NodeId) -> [f32; 2] {
        self.node_pos
            .get(node.0 as usize)
            .copied()
            .unwrap_or([0.0, 0.0])
    }

    /// Midpoint of the edge in metres (`None` if out of range).
    #[must_use]
    pub fn edge_midpoint(&self, slot: u32) -> Option<[f32; 2]> {
        let (a, b) = self.endpoints(slot)?;
        let (pa, pb) = (self.node_pos(a), self.node_pos(b));
        Some([(pa[0] + pb[0]) * 0.5, (pa[1] + pb[1]) * 0.5])
    }

    /// Global turn indices of the legal turns out of `slot`.
    #[must_use]
    pub fn turns(&self, slot: u32) -> Range<u32> {
        let s = slot as usize;
        let Some(next) = s.checked_add(1) else {
            return 0..0;
        };
        match (self.turn_off.get(s), self.turn_off.get(next)) {
            (Some(&a), Some(&b)) if a <= b => a..b,
            _ => 0..0,
        }
    }

    /// Target edge slot of turn `turn`.
    #[must_use]
    pub fn turn_target(&self, turn: u32) -> Option<u32> {
        self.turn_to.get(turn as usize).copied()
    }

    /// Geometric kind of turn `turn`.
    #[must_use]
    pub fn turn_kind(&self, turn: u32) -> TurnKind {
        TurnKind::from_u8(self.turn_kind.get(turn as usize).copied().unwrap_or(0))
    }

    /// Classes allowed to make turn `turn`.
    #[must_use]
    pub fn turn_mask(&self, turn: u32) -> ClassMask {
        ClassMask(self.turn_mask.get(turn as usize).copied().unwrap_or(0))
    }

    /// Penalty of turn `turn` in deciseconds.
    #[must_use]
    pub fn turn_penalty_ds(&self, turn: u32) -> u16 {
        self.turn_penalty_ds
            .get(turn as usize)
            .copied()
            .unwrap_or(u16::MAX)
    }

    /// Engine turn key stored with [`TopologyEditor::set_turn_engine_key`].
    #[must_use]
    pub fn turn_engine_key(&self, turn: u32) -> Option<u32> {
        self.turn_engine_key
            .get(turn as usize)
            .copied()
            .filter(|&k| k != NO_ENGINE_KEY)
    }

    /// Finds the turn `from -> to` among the legal turns.
    #[must_use]
    pub fn find_turn(&self, from: EdgeHandle, to: EdgeHandle) -> Option<u32> {
        if !self.validate(from) || !self.validate(to) {
            return None;
        }
        self.turns(from.slot)
            .find(|&t| self.turn_target(t) == Some(to.slot))
    }

    /// Finds the turn `from -> to` that `vehicle` may make.
    #[must_use]
    pub fn find_turn_for(
        &self,
        from: EdgeHandle,
        to: EdgeHandle,
        vehicle: ClassMask,
    ) -> Option<u32> {
        if !self.validate(from) || !self.validate(to) {
            return None;
        }
        self.turns(from.slot)
            .find(|&t| self.turn_target(t) == Some(to.slot) && self.turn_mask(t).contains(vehicle))
    }

    /// Reverse adjacency entries `(predecessor slot, turn)` that enter `slot`.
    pub fn predecessors(&self, slot: u32) -> impl Iterator<Item = (u32, u32)> + '_ {
        let s = slot as usize;
        let range = match s
            .checked_add(1)
            .map(|n| (self.rev_off.get(s), self.rev_off.get(n)))
        {
            Some((Some(&a), Some(&b))) if a <= b => a as usize..b as usize,
            _ => 0..0,
        };
        range.filter_map(|r| Some((*self.rev_from.get(r)?, *self.rev_turn.get(r)?)))
    }

    /// Raw columns for the reverse search: offsets, predecessor slots, turns.
    pub(crate) fn reverse_columns(&self) -> (&[u32], &[u32], &[u32]) {
        (&self.rev_off, &self.rev_from, &self.rev_turn)
    }

    /// Raw turn columns: offsets, targets, penalties, masks.
    pub(crate) fn turn_columns(&self) -> (&[u32], &[u32], &[u16], &[u8]) {
        (
            &self.turn_off,
            &self.turn_to,
            &self.turn_penalty_ds,
            &self.turn_mask,
        )
    }

    /// Heap bytes owned by the snapshot.
    #[must_use]
    pub fn heap_bytes(&self) -> u64 {
        [
            self.edge_gen.heap_bytes(),
            self.edge_flags.heap_bytes(),
            self.edge_class.heap_bytes(),
            self.edge_free_flow_ds.heap_bytes(),
            self.edge_capacity.heap_bytes(),
            self.edge_jam_capacity.heap_bytes(),
            self.edge_from.heap_bytes(),
            self.edge_to.heap_bytes(),
            self.turn_off.heap_bytes(),
            self.turn_to.heap_bytes(),
            self.turn_penalty_ds.heap_bytes(),
            self.turn_mask.heap_bytes(),
            self.turn_kind.heap_bytes(),
            self.turn_engine_key.heap_bytes(),
            self.rev_off.heap_bytes(),
            self.rev_from.heap_bytes(),
            self.rev_turn.heap_bytes(),
            self.node_pos.heap_bytes(),
        ]
        .iter()
        .fold(0u64, |a, &b| a.saturating_add(b))
    }
}

/// Per-tick volatile columns, separate from the static topology.
///
/// All vectors are indexed by edge slot (except `sink_capacity`, indexed by
/// sink id). [`DynamicState::copy_from`] reuses capacity, so a tick snapshot
/// does not allocate after warm-up.
#[derive(Clone, Debug, Default, PartialEq)]
#[cfg_attr(feature = "snapshot", derive(serde::Serialize, serde::Deserialize))]
pub struct DynamicState {
    /// Stamp of the topology these columns belong to.
    pub stamp: GraphStamp,
    /// Vehicles currently on each edge.
    pub edge_load: Vec<u16>,
    /// Bitset: bit set = the signal at the end of the edge shows green.
    signal_open: Vec<u64>,
    /// Remaining capacity of each sink (indexed by sink id).
    pub sink_capacity: Vec<u32>,
}

impl DynamicState {
    /// Creates zero-load columns (all signals green) for `graph`.
    #[must_use]
    pub fn for_graph(graph: &RoadGraph) -> Self {
        let mut s = Self::default();
        s.reset_for(graph);
        s
    }

    /// Resizes and resets the edge columns for `graph`. Keeps `sink_capacity`.
    pub fn reset_for(&mut self, graph: &RoadGraph) {
        let n = graph.slot_count() as usize;
        self.stamp = graph.stamp();
        self.edge_load.clear();
        self.edge_load.resize(n, 0);
        self.signal_open.clear();
        self.signal_open.resize(n.div_ceil(64), u64::MAX);
    }

    /// Returns `true` if the columns belong to `graph`: same stamp, one load
    /// per slot and enough signal words.
    #[must_use]
    pub fn matches_graph(&self, graph: &RoadGraph) -> bool {
        let n = graph.slot_count() as usize;
        self.stamp == graph.stamp()
            && self.edge_load.len() == n
            && self.signal_open.len() >= n.div_ceil(64)
    }

    /// Copies all columns from `src`, reusing this buffer's capacity.
    pub fn copy_from(&mut self, src: &Self) {
        self.stamp = src.stamp;
        self.edge_load.clone_from(&src.edge_load);
        self.signal_open.clone_from(&src.signal_open);
        self.sink_capacity.clone_from(&src.sink_capacity);
    }

    /// Load on the edge in `slot` (0 if out of range).
    #[must_use]
    pub fn load(&self, slot: u32) -> u16 {
        self.edge_load.get(slot as usize).copied().unwrap_or(0)
    }

    /// Sets whether the signal at the end of `slot` shows green.
    pub fn set_signal_open(&mut self, slot: u32, open: bool) {
        let (w, b) = (slot as usize / 64, slot % 64);
        if let Some(word) = self.signal_open.get_mut(w) {
            if open {
                *word |= 1 << b;
            } else {
                *word &= !(1 << b);
            }
        }
    }

    /// Returns `true` if the signal at the end of `slot` shows green (or the
    /// slot is out of range).
    #[must_use]
    pub fn is_signal_open(&self, slot: u32) -> bool {
        self.signal_open
            .get(slot as usize / 64)
            .is_none_or(|w| w & (1 << (slot % 64)) != 0)
    }

    /// Heap bytes owned by the columns.
    #[must_use]
    pub fn heap_bytes(&self) -> u64 {
        self.edge_load.heap_bytes()
            + self.signal_open.heap_bytes()
            + self.sink_capacity.heap_bytes()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A plus-shaped junction: centre node 0, arms N(1) E(2) S(3) W(4).
    fn plus() -> (TopologyEditor, Vec<EdgeHandle>, Vec<EdgeHandle>) {
        let mut ed = TopologyEditor::new(1);
        let c = ed.add_node(0.0, 0.0).unwrap();
        let arms = [[0.0, 100.0], [100.0, 0.0], [0.0, -100.0], [-100.0, 0.0]];
        let mut inbound = Vec::new();
        let mut outbound = Vec::new();
        for p in arms {
            let n = ed.add_node(p[0], p[1]).unwrap();
            inbound.push(ed.add_edge(EdgeSpec::road(n, c, 100.0, 40)).unwrap());
            outbound.push(ed.add_edge(EdgeSpec::road(c, n, 100.0, 40)).unwrap());
        }
        (ed, inbound, outbound)
    }

    #[test]
    fn plus_junction_turns_are_classified() {
        let (ed, inbound, outbound) = plus();
        let g = ed.freeze().unwrap();
        // From the south arm heading north: straight = N, right = E, left = W.
        let from_s = inbound[2];
        assert_eq!(
            g.turns(from_s.slot).len(),
            3,
            "no U-turn at a 4-way junction"
        );
        let kind_to = |o: EdgeHandle| g.turn_kind(g.find_turn(from_s, o).unwrap());
        assert_eq!(kind_to(outbound[0]), TurnKind::Straight);
        assert_eq!(kind_to(outbound[1]), TurnKind::Right);
        assert_eq!(kind_to(outbound[3]), TurnKind::Left);
        assert!(g.find_turn(from_s, outbound[2]).is_none());
    }

    #[test]
    fn reverse_csr_mirrors_forward_csr() {
        let (ed, _, _) = plus();
        let g = ed.freeze().unwrap();
        let mut forward = Vec::new();
        for s in 0..g.slot_count() {
            for t in g.turns(s) {
                forward.push((s, t, g.turn_target(t).unwrap()));
            }
        }
        let mut reverse = Vec::new();
        for s in 0..g.slot_count() {
            for (p, t) in g.predecessors(s) {
                reverse.push((p, t, s));
            }
        }
        forward.sort_unstable();
        reverse.sort_unstable();
        assert_eq!(forward, reverse);
        assert_eq!(g.turn_count() as usize, forward.len());
    }

    #[test]
    fn dead_end_allows_u_turn() {
        let mut ed = TopologyEditor::new(1);
        let a = ed.add_node(0.0, 0.0).unwrap();
        let b = ed.add_node(100.0, 0.0).unwrap();
        let ab = ed.add_edge(EdgeSpec::road(a, b, 100.0, 40)).unwrap();
        let ba = ed.add_edge(EdgeSpec::road(b, a, 100.0, 40)).unwrap();
        let g = ed.freeze().unwrap();
        let t = g.find_turn(ab, ba).unwrap();
        assert_eq!(g.turn_kind(t), TurnKind::UTurn);
    }

    #[test]
    fn turn_bans_and_class_masks() {
        let (mut ed, inbound, outbound) = plus();
        ed.set_turn_rule(inbound[2], outbound[3], TurnRule::Banned)
            .unwrap();
        ed.set_turn_rule(
            inbound[2],
            outbound[1],
            TurnRule::Allowed {
                mask: ClassMask::BUS,
                kind: TurnKind::Right,
                penalty_ds: 5,
            },
        )
        .unwrap();
        let g = ed.freeze().unwrap();
        assert!(
            g.find_turn(inbound[2], outbound[3]).is_none(),
            "left turn banned"
        );
        let t = g.find_turn(inbound[2], outbound[1]).unwrap();
        assert_eq!(g.turn_mask(t), ClassMask::BUS);
        assert_eq!(g.turn_penalty_ds(t), 5);
    }

    #[test]
    fn truck_ban_edge_removes_truck_turns() {
        let (mut ed, inbound, _) = plus();
        let c = NodeId(0);
        let n = ed.add_node(0.0, 300.0).unwrap();
        let spec = EdgeSpec {
            class_mask: ClassMask::ALL.without(ClassMask::TRUCK),
            ..EdgeSpec::road(c, n, 300.0, 30)
        };
        let no_trucks = ed.add_edge(spec).unwrap();
        let g = ed.freeze().unwrap();
        let t = g.find_turn(inbound[2], no_trucks).unwrap();
        assert!(!g.turn_mask(t).contains(ClassMask::TRUCK));
        assert!(g.turn_mask(t).contains(ClassMask::CAR));
    }

    #[test]
    fn ramp_turns_are_merges() {
        let mut ed = TopologyEditor::new(1);
        let a = ed.add_node(0.0, 0.0).unwrap();
        let b = ed.add_node(500.0, 0.0).unwrap();
        let c = ed.add_node(1000.0, 0.0).unwrap();
        let r = ed.add_node(300.0, -60.0).unwrap();
        let main1 = ed.add_edge(EdgeSpec::road(a, b, 500.0, 100)).unwrap();
        let main2 = ed.add_edge(EdgeSpec::road(b, c, 500.0, 100)).unwrap();
        let ramp = ed
            .add_edge(EdgeSpec {
                ramp: true,
                ..EdgeSpec::road(r, b, 210.0, 60)
            })
            .unwrap();
        let g = ed.freeze().unwrap();
        assert_eq!(
            g.turn_kind(g.find_turn(ramp, main2).unwrap()),
            TurnKind::Merge
        );
        assert_eq!(
            g.turn_kind(g.find_turn(main1, main2).unwrap()),
            TurnKind::Straight
        );
        assert!(g.is_ramp(ramp.slot));
    }

    #[test]
    fn removed_slot_reuse_bumps_generation() {
        let (mut ed, inbound, outbound) = plus();
        let old = inbound[0];
        ed.set_turn_rule(old, outbound[1], TurnRule::Banned)
            .unwrap();
        let rev_before = ed.stamp().topology_rev;
        ed.remove_edge(old).unwrap();
        assert!(ed.stamp().topology_rev > rev_before);
        assert!(!ed.is_valid(old));
        assert_eq!(ed.remove_edge(old), Err(GraphError::StaleHandle(old)));
        let spec = EdgeSpec::road(NodeId(1), NodeId(0), 100.0, 40);
        let new = ed.add_edge(spec).unwrap();
        assert_eq!(new.slot, old.slot, "LIFO slot reuse");
        assert_ne!(new.generation, old.generation);
        let g = ed.freeze().unwrap();
        assert!(!g.validate(old));
        assert!(g.validate(new));
        // The ban was bound to the old generation and does not leak.
        assert!(g.find_turn(new, outbound[1]).is_some());
    }

    #[test]
    fn reload_invalidates_every_old_handle() {
        let (mut ed, inbound, _) = plus();
        let stamp = ed.stamp();
        ed.reload_city();
        assert_ne!(ed.stamp().city_gen, stamp.city_gen);
        let a = ed.add_node(0.0, 0.0).unwrap();
        let b = ed.add_node(1.0, 0.0).unwrap();
        let fresh = ed.add_edge(EdgeSpec::road(a, b, 1.0, 10)).unwrap();
        for h in inbound {
            assert!(!ed.is_valid(h));
        }
        assert!(ed.is_valid(fresh));
        assert!(!ed.is_valid(EdgeHandle::default()));
    }

    #[test]
    fn invalid_inputs_are_rejected() {
        let mut ed = TopologyEditor::new(1);
        let a = ed.add_node(0.0, 0.0).unwrap();
        assert_eq!(
            ed.add_edge(EdgeSpec::road(a, NodeId(9), 1.0, 10)),
            Err(GraphError::UnknownNode(NodeId(9)))
        );
        assert_eq!(
            ed.add_edge(EdgeSpec::road(a, a, f32::NAN, 10)),
            Err(GraphError::InvalidEdge)
        );
        assert_eq!(
            ed.add_edge(EdgeSpec::road(a, a, 1.0, 0)),
            Err(GraphError::InvalidEdge)
        );
    }

    #[test]
    fn dynamic_state_copy_reuses_capacity() {
        let (ed, inbound, _) = plus();
        let g = ed.freeze().unwrap();
        let mut src = DynamicState::for_graph(&g);
        src.edge_load[inbound[0].slot as usize] = 7;
        src.set_signal_open(inbound[1].slot, false);
        let mut dst = DynamicState::for_graph(&g);
        let ptr = dst.edge_load.as_ptr();
        dst.copy_from(&src);
        assert_eq!(dst, src);
        assert_eq!(ptr, dst.edge_load.as_ptr(), "copy must not reallocate");
        assert!(!dst.is_signal_open(inbound[1].slot));
        assert!(dst.is_signal_open(inbound[0].slot));
        assert!(dst.is_signal_open(10_000), "out of range reads as green");
    }

    #[test]
    fn stamps_are_unique_across_editors() {
        let a = TopologyEditor::new(1);
        let b = TopologyEditor::new(1);
        assert_ne!(a.stamp(), b.stamp(), "same city_gen, different editors");
        let old = a.stamp();
        drop(a);
        let c = TopologyEditor::new(1);
        assert_ne!(c.stamp(), old, "a recreated editor never repeats a stamp");
        let (mut ed, _, _) = plus();
        let before = ed.stamp().topology_rev;
        ed.add_node(5.0, 5.0).unwrap();
        assert!(ed.stamp().topology_rev > before, "monotonic per editor");
    }

    #[test]
    fn clear_turn_rule_checks_generations() {
        let (mut ed, inbound, outbound) = plus();
        let a = inbound[2];
        let b = outbound[1];
        ed.set_turn_rule(a, b, TurnRule::Banned).unwrap();
        // Rebuild `a` into the same slot with a new generation.
        let spec = ed.remove_edge(a).unwrap();
        let a2 = ed.add_edge(spec).unwrap();
        assert_eq!(a2.slot, a.slot);
        ed.set_turn_rule(a2, b, TurnRule::Banned).unwrap();
        let rev = ed.stamp();
        assert!(!ed.clear_turn_rule(a, b), "stale handle must not clear");
        assert_eq!(ed.stamp(), rev, "no stamp change on a refused clear");
        assert!(ed.freeze().unwrap().find_turn(a2, b).is_none(), "ban kept");
        assert!(ed.clear_turn_rule(a2, b));
        assert!(ed.freeze().unwrap().find_turn(a2, b).is_some());
        assert!(!ed.clear_turn_rule(a2, b), "already cleared");
    }

    #[test]
    fn set_turn_rule_requires_adjacent_edges() {
        let (mut ed, inbound, _) = plus();
        // Two inbound arms never meet head to tail.
        assert_eq!(
            ed.set_turn_rule(inbound[0], inbound[1], TurnRule::Banned),
            Err(GraphError::NotAdjacent {
                from: inbound[0],
                to: inbound[1]
            })
        );
    }

    #[test]
    fn remove_edge_drops_only_its_rules() {
        let (mut ed, inbound, outbound) = plus();
        for &i in &inbound {
            for &o in &outbound {
                ed.set_turn_rule(i, o, TurnRule::Banned).unwrap();
            }
        }
        assert_eq!(ed.rules.len(), 16);
        ed.remove_edge(outbound[0]).unwrap();
        assert_eq!(ed.rules.len(), 12);
        assert!(ed.rule_partners[outbound[0].slot as usize].is_empty());
        for &i in &inbound {
            assert!(!ed.rule_partners[i.slot as usize].contains(&outbound[0].slot));
        }
        assert_eq!(ed.turn_rules().count(), 12);
    }

    #[test]
    fn edit_batch_moves_stamp_once() {
        let (mut ed, inbound, outbound) = plus();
        let before = ed.stamp();
        let after = ed.batch(|b| {
            let n = b.add_node(0.0, 500.0).unwrap();
            let first = b.stamp();
            assert_ne!(first, before);
            let e = b.add_edge(EdgeSpec::road(NodeId(1), n, 400.0, 40)).unwrap();
            b.remove_edge(inbound[3]).unwrap();
            b.set_turn_rule(inbound[0], outbound[2], TurnRule::Banned)
                .unwrap();
            let mut spec = *b.spec(e).unwrap();
            spec.speed_kmh = 80;
            b.update_edge(e, spec).unwrap();
            assert_eq!(b.stamp(), first, "one stamp per batch");
            b.stamp()
        });
        assert_eq!(ed.stamp(), after);
        let empty = ed.batch(|b| b.stamp());
        assert_eq!(empty, after, "an empty batch does not move the stamp");
        let mut guard = ed.begin_batch();
        assert!(
            guard
                .add_edge(EdgeSpec::road(NodeId(0), NodeId(9), 1.0, 1))
                .is_err()
        );
        assert_eq!(
            guard.commit(),
            after,
            "a failed edit does not move the stamp"
        );
    }

    #[test]
    fn update_edge_keeps_generation_and_rules() {
        let (mut ed, inbound, outbound) = plus();
        let h = inbound[2];
        ed.set_turn_rule(h, outbound[1], TurnRule::Banned).unwrap();
        let g0 = ed.freeze().unwrap();
        let mut spec = *ed.spec(h).unwrap();
        spec.speed_kmh = 80;
        spec.lanes = 3;
        ed.update_edge(h, spec).unwrap();
        assert!(ed.is_valid(h), "same handle after an upgrade");
        let g1 = ed.freeze().unwrap();
        assert!(g1.validate(h));
        assert!(g1.free_flow_ds(h.slot) < g0.free_flow_ds(h.slot));
        assert!(g1.capacity(h.slot) > g0.capacity(h.slot));
        assert!(g1.find_turn(h, outbound[1]).is_none(), "ban survives");
        let moved = EdgeSpec {
            to: NodeId(3),
            ..spec
        };
        assert_eq!(
            ed.update_edge(h, moved),
            Err(GraphError::EndpointsChanged(h))
        );
        let bad = EdgeSpec {
            speed_kmh: 0,
            ..spec
        };
        assert_eq!(ed.update_edge(h, bad), Err(GraphError::InvalidEdge));
    }

    #[test]
    fn remove_node_requires_no_live_edges_and_reuses_ids() {
        let mut ed = TopologyEditor::new(1);
        let a = ed.add_node(0.0, 0.0).unwrap();
        let b = ed.add_node(100.0, 0.0).unwrap();
        let ab = ed.add_edge(EdgeSpec::road(a, b, 100.0, 40)).unwrap();
        assert_eq!(ed.remove_node(b), Err(GraphError::NodeInUse(b)));
        ed.remove_edge(ab).unwrap();
        ed.remove_node(b).unwrap();
        assert!(!ed.is_node_alive(b));
        assert_eq!(ed.node_pos(b), None);
        assert_eq!(ed.remove_node(b), Err(GraphError::UnknownNode(b)));
        assert_eq!(
            ed.add_edge(EdgeSpec::road(a, b, 100.0, 40)),
            Err(GraphError::UnknownNode(b))
        );
        let c = ed.add_node(7.0, 7.0).unwrap();
        assert_eq!(c, b, "node id reused");
        assert_eq!(ed.node_pos(c), Some([7.0, 7.0]));
        assert_eq!(ed.live_node_count(), 2);
        assert_eq!(ed.add_node(f32::NAN, 0.0), Err(GraphError::InvalidNode));
    }

    #[test]
    fn dirty_mirror_blocks_freeze_and_moves_stamp() {
        let (mut ed, _, _) = plus();
        let g = ed.freeze().unwrap();
        assert!(ed.is_synced_with(&g));
        ed.mark_dirty();
        assert!(ed.is_dirty());
        assert_eq!(ed.dirty_epoch(), 1);
        assert!(!ed.is_synced_with(&g), "reads are invalid at once");
        assert_eq!(ed.freeze().unwrap_err(), GraphError::DirtyMirror);
        let mut out = g.clone();
        assert_eq!(ed.freeze_into(&mut out), Err(GraphError::DirtyMirror));
        assert_eq!(out.slot_count(), 0, "out is cleared on error");
        ed.clear_dirty();
        let g2 = ed.freeze().unwrap();
        assert!(ed.is_synced_with(&g2));
        assert_ne!(g2.stamp(), g.stamp());
    }

    #[test]
    fn external_keys_follow_edge_lifetime() {
        let (mut ed, inbound, outbound) = plus();
        ed.bind_external(1001, inbound[0]).unwrap();
        ed.bind_external(1002, outbound[0]).unwrap();
        assert_eq!(ed.edge_for_external(1001), Some(inbound[0]));
        assert_eq!(ed.external_key(outbound[0]), Some(1002));
        // Re-binding a key moves it; the old edge loses it.
        ed.bind_external(1001, inbound[1]).unwrap();
        assert_eq!(ed.external_key(inbound[0]), None);
        assert_eq!(ed.edge_for_external(1001), Some(inbound[1]));
        // Removal drops the binding; the reused slot does not inherit it.
        let spec = ed.remove_edge(outbound[0]).unwrap();
        assert_eq!(ed.edge_for_external(1002), None);
        let reborn = ed.add_edge(spec).unwrap();
        assert_eq!(reborn.slot, outbound[0].slot);
        assert_eq!(ed.external_key(reborn), None);
        assert_eq!(ed.edge_for_external(1002), None);
        assert_eq!(ed.unbind_external(1001), Some(inbound[1]));
        assert_eq!(ed.external_count(), 0);
        ed.bind_external(5, reborn).unwrap();
        ed.reload_city();
        assert_eq!(ed.edge_for_external(5), None);
        assert_eq!(ed.external_count(), 0);
        assert!(ed.bind_external(6, reborn).is_err());
    }

    #[test]
    fn engine_turn_keys_reach_the_graph() {
        let (mut ed, inbound, outbound) = plus();
        ed.set_turn_engine_key(inbound[2], outbound[0], Some(77))
            .unwrap();
        let g = ed.freeze().unwrap();
        let t = g.find_turn(inbound[2], outbound[0]).unwrap();
        assert_eq!(g.turn_engine_key(t), Some(77));
        let t2 = g.find_turn(inbound[2], outbound[1]).unwrap();
        assert_eq!(g.turn_engine_key(t2), None);
        // A key alone is not a rule: clear_turn_rule has nothing to clear.
        assert!(!ed.clear_turn_rule(inbound[2], outbound[0]));
        ed.set_turn_engine_key(inbound[2], outbound[0], None)
            .unwrap();
        assert!(ed.rules.is_empty());
    }

    #[test]
    fn default_u_turn_is_per_class() {
        // a -> b -> c, plus b -> a. b -> c bans trucks.
        let mut ed = TopologyEditor::new(1);
        let a = ed.add_node(0.0, 0.0).unwrap();
        let b = ed.add_node(100.0, 0.0).unwrap();
        let c = ed.add_node(200.0, 0.0).unwrap();
        let ab = ed.add_edge(EdgeSpec::road(a, b, 100.0, 40)).unwrap();
        let ba = ed.add_edge(EdgeSpec::road(b, a, 100.0, 40)).unwrap();
        let bc = ed
            .add_edge(EdgeSpec {
                class_mask: ClassMask::ALL.without(ClassMask::TRUCK),
                ..EdgeSpec::road(b, c, 100.0, 40)
            })
            .unwrap();
        let g = ed.freeze().unwrap();
        let u = g.find_turn(ab, ba).expect("trucks have no way forward");
        assert_eq!(g.turn_mask(u), ClassMask::TRUCK);
        assert!(g.find_turn_for(ab, ba, ClassMask::CAR).is_none());
        assert!(g.find_turn_for(ab, bc, ClassMask::CAR).is_some());
        // Banning the only forward turn opens the U-turn for every class.
        ed.set_turn_rule(ab, bc, TurnRule::Banned).unwrap();
        let g = ed.freeze().unwrap();
        let u = g.find_turn(ab, ba).unwrap();
        assert_eq!(g.turn_mask(u), ClassMask::ALL);
    }

    #[test]
    fn capacity_is_critical_not_jam() {
        let mut ed = TopologyEditor::new(1);
        let a = ed.add_node(0.0, 0.0).unwrap();
        let b = ed.add_node(150.0, 0.0).unwrap();
        let ab = ed
            .add_edge(EdgeSpec {
                lanes: 2,
                ..EdgeSpec::road(a, b, 150.0, 50)
            })
            .unwrap();
        let g = ed.freeze().unwrap();
        assert_eq!(g.jam_capacity(ab.slot), 40, "2 lanes * 150 m / 7.5 m");
        assert_eq!(g.capacity(ab.slot), 13, "jam / 3");
    }

    #[test]
    fn turn_classification_threshold_is_exact() {
        let kind = |dy: f32| {
            let mut ed = TopologyEditor::new(1);
            let a = ed.add_node(0.0, 0.0).unwrap();
            let b = ed.add_node(100.0, 0.0).unwrap();
            let c = ed.add_node(200.0, dy).unwrap();
            let ab = ed.add_edge(EdgeSpec::road(a, b, 100.0, 40)).unwrap();
            let bc = ed.add_edge(EdgeSpec::road(b, c, 100.0, 40)).unwrap();
            ed.turn_kind(ab, bc).unwrap()
        };
        // cos = 100 / sqrt(100^2 + dy^2): 0.8229 at dy = 69, 0.8192 at dy = 70.
        assert_eq!(kind(69.0), TurnKind::Straight);
        assert_eq!(kind(70.0), TurnKind::Left);
        assert_eq!(kind(-70.0), TurnKind::Right);
        assert_eq!(kind(0.0), TurnKind::Straight);
    }

    #[test]
    fn accessors_are_panic_free_on_bad_slots() {
        let (ed, _, _) = plus();
        let g = ed.freeze().unwrap();
        assert_eq!(g.endpoints(u32::MAX), None);
        assert_eq!(g.edge_midpoint(9999), None);
        assert!(g.endpoints(0).is_some());
        assert!(g.turns(u32::MAX).is_empty());
        assert_eq!(g.predecessors(u32::MAX).count(), 0);
        assert_eq!(g.handle_at(u32::MAX), None);
        assert_eq!(RoadGraph::default().turns(0), 0..0);
    }

    #[test]
    fn freeze_into_matches_freeze_and_reuses_buffers() {
        let (mut ed, _, _) = plus();
        let fresh = ed.freeze().unwrap();
        let mut g = RoadGraph::default();
        ed.freeze_into(&mut g).unwrap();
        let ptr = g.turn_to.as_ptr();
        ed.freeze_into(&mut g).unwrap();
        assert_eq!(ptr, g.turn_to.as_ptr(), "re-freeze reuses buffers");
        assert_eq!(g.stamp(), fresh.stamp());
        assert_eq!(g.turn_to, fresh.turn_to);
        assert_eq!(g.rev_from, fresh.rev_from);
    }

    #[test]
    fn dynamic_state_matches_graph() {
        let (mut ed, _, _) = plus();
        let g = ed.freeze().unwrap();
        let d = DynamicState::for_graph(&g);
        assert!(d.matches_graph(&g));
        let mut short = d.clone();
        short.edge_load.pop();
        assert!(!short.matches_graph(&g));
        ed.add_node(1.0, 1.0).unwrap();
        let g2 = ed.freeze().unwrap();
        assert!(!d.matches_graph(&g2), "stamp differs");
    }

    #[test]
    fn lineage_is_per_editor_and_survives_reload_and_batches() {
        let mut a = TopologyEditor::new(3);
        let b = TopologyEditor::new(3);
        assert_ne!(a.stamp().lineage, 0);
        assert_ne!(a.stamp().lineage, b.stamp().lineage);
        assert!(
            !a.stamp().same_city(&b.stamp()),
            "same city_gen, other editor"
        );
        let before = a.stamp();
        let n = a.add_node(0.0, 0.0).unwrap();
        assert!(a.stamp().same_city(&before), "edits keep the lineage");
        let stamp = a.batch(|batch| {
            assert!(batch.is_node_alive(n));
            assert_eq!(batch.node_pos(n), Some([0.0, 0.0]));
            let m = batch.add_node(10.0, 0.0).unwrap();
            let e = batch.add_edge(EdgeSpec::road(n, m, 10.0, 30)).unwrap();
            assert!(batch.is_valid(e));
            assert_eq!(batch.handle_at(e.slot), Some(e));
            assert_eq!(batch.live_edge_count(), 1);
            assert_eq!(batch.edge_for_external(7), None);
            batch.stamp()
        });
        assert_eq!(a.stamp(), stamp);
        assert_eq!(stamp.lineage, before.lineage);
        a.reload_city();
        assert_eq!(a.stamp().lineage, before.lineage);
        assert!(!a.stamp().same_city(&before), "reload is another city");
        assert!(!GraphStamp::default().same_city(&GraphStamp::default()));
    }
}
