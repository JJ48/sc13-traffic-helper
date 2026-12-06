//! JSON dump / replay of topology and tick snapshots (feature `snapshot`).
//!
//! Phase 1 records live road graphs, per-tick columns, the field requests and
//! the route decisions the engine actually made, and replays them offline in
//! the shadow model. A snapshot keeps slot indices, generations and the stamp
//! exactly, so recorded handles stay valid after a restore, and a
//! [`TickSnapshot`] is self-contained: [`TickSnapshot::replay`] needs nothing
//! but the decoded JSON.

use serde::{Deserialize, Serialize};

use crate::flow_field::{
    CostParams, EdgeCosts, FieldRequest, FlowField, FlowFieldSolver, Parallelism, SolveConfig,
    SolveError,
};
use crate::graph::{
    DynamicState, EdgeHandle, EdgeSpec, GraphError, GraphStamp, RoadGraph, TopologyEditor, TurnRule,
};

/// One edge slot (live or dead).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SlotRecord {
    /// Slot generation (never 0).
    pub generation: u32,
    /// `true` if the slot holds a live edge.
    pub alive: bool,
    /// Edge spec (meaningless for dead slots).
    pub spec: EdgeSpec,
}

/// One explicit turn record (rule and / or engine turn key).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct RuleRecord {
    /// Incoming edge.
    pub from: EdgeHandle,
    /// Outgoing edge.
    pub to: EdgeHandle,
    /// Rule, if any.
    #[serde(default)]
    pub rule: Option<TurnRule>,
    /// Engine turn key, if any.
    #[serde(default)]
    pub engine_turn_key: Option<u32>,
}

/// Complete topology editor state.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TopologySnapshot {
    /// Format version.
    pub version: u32,
    /// Stamp at capture time.
    pub stamp: GraphStamp,
    /// Mirror was dirty at capture time (see
    /// [`TopologyEditor::mark_dirty`]); a restored editor stays dirty.
    #[serde(default)]
    pub dirty: bool,
    /// [`TopologyEditor::dirty_epoch`] at capture time.
    #[serde(default)]
    pub dirty_epoch: u64,
    /// Node positions (removed nodes included).
    pub nodes: Vec<[f32; 2]>,
    /// Removed node ids in reuse order (last entry is reused first).
    #[serde(default)]
    pub dead_nodes: Vec<u32>,
    /// Edge slots in slot order.
    pub slots: Vec<SlotRecord>,
    /// Explicit turn rules and engine turn keys.
    pub rules: Vec<RuleRecord>,
    /// Free slots in reuse order (last entry is reused first).
    pub free_list: Vec<u32>,
}

/// A route decision the engine made, recorded for replay scoring.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ObservedDecision {
    /// Sim tick of the decision.
    pub tick: u64,
    /// Edge the agent was on.
    pub edge: EdgeHandle,
    /// Resource class of the trip (matches [`FieldRequest::class`]).
    pub class: u16,
    /// Edge the agent turned onto (`None`: it stopped at its destination).
    pub chosen_next: Option<EdgeHandle>,
}

/// Topology plus everything needed to replay one tick offline.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TickSnapshot {
    /// Sim tick.
    pub tick: u64,
    /// Topology.
    pub topology: TopologySnapshot,
    /// Loads, signals and sink capacities.
    pub dynamic: DynamicState,
    /// Field requests of the tick (one field per request).
    #[serde(default)]
    pub requests: Vec<FieldRequest>,
    /// Cost model of the tick.
    #[serde(default)]
    pub cost_params: CostParams,
    /// Solver settings of the tick.
    #[serde(default)]
    pub solve_config: SolveConfig,
    /// Route decisions observed in the engine during the tick.
    #[serde(default)]
    pub observed_decisions: Vec<ObservedDecision>,
}

/// Result of [`TickSnapshot::replay`].
#[derive(Clone, Debug)]
pub struct Replay {
    /// Restored editor (identical handles and stamp).
    pub editor: TopologyEditor,
    /// Graph frozen from `editor`.
    pub graph: RoadGraph,
    /// One field per request, in request order.
    pub fields: Vec<FlowField>,
}

/// Agreement between replayed fields and observed engine decisions.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ReplayAgreementReport {
    /// Decisions scored.
    pub total: u64,
    /// Decisions where the field chose the same next edge.
    pub matched: u64,
    /// Decisions with no field answer (stale handle, unknown class, or no
    /// route). They count as mismatches.
    pub no_prediction: u64,
    /// Decisions recorded for another tick than the snapshot's. They are
    /// not scored (not in `total`): the fields belong to this tick only.
    pub wrong_tick: u64,
    /// `matched / total` in percent (0 when there are no decisions).
    pub agreement_pct: f64,
}

/// Snapshot errors.
#[derive(Debug)]
pub enum SnapshotError {
    /// JSON encoding or decoding failed.
    Json(serde_json::Error),
    /// The snapshot is not a consistent topology.
    Graph(GraphError),
    /// Unsupported format version.
    Version(u32),
    /// The dynamic columns do not belong to the topology.
    DynamicMismatch,
    /// The replay solve failed.
    Solve(SolveError),
}

impl std::fmt::Display for SnapshotError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Json(e) => write!(f, "snapshot json: {e}"),
            Self::Graph(e) => write!(f, "snapshot graph: {e}"),
            Self::Version(v) => write!(f, "unsupported snapshot version {v}"),
            Self::DynamicMismatch => write!(f, "snapshot dynamic columns do not match"),
            Self::Solve(e) => write!(f, "snapshot replay solve: {e}"),
        }
    }
}

impl std::error::Error for SnapshotError {}

impl TopologySnapshot {
    /// Current format version. Version 1 (no node removal, no engine turn
    /// keys) is still accepted.
    pub const VERSION: u32 = 2;

    /// Captures an editor.
    #[must_use]
    pub fn capture(editor: &TopologyEditor) -> Self {
        editor.capture_snapshot()
    }

    /// Rebuilds the editor with identical handles and stamp.
    ///
    /// # Errors
    /// Fails on a version mismatch or an inconsistent topology (see
    /// `TopologyEditor` restore rules: duplicate free-list entries,
    /// generation 0, invalid live specs, non-finite nodes, ...).
    pub fn restore(&self) -> Result<TopologyEditor, SnapshotError> {
        if !(1..=Self::VERSION).contains(&self.version) {
            return Err(SnapshotError::Version(self.version));
        }
        TopologyEditor::restore_snapshot(self).map_err(SnapshotError::Graph)
    }
}

impl TickSnapshot {
    /// Encodes as JSON.
    ///
    /// # Errors
    /// Propagates `serde_json` errors.
    pub fn to_json(&self) -> Result<String, SnapshotError> {
        serde_json::to_string(self).map_err(SnapshotError::Json)
    }

    /// Decodes from JSON.
    ///
    /// # Errors
    /// Propagates `serde_json` errors.
    pub fn from_json(json: &str) -> Result<Self, SnapshotError> {
        serde_json::from_str(json).map_err(SnapshotError::Json)
    }

    /// Restores the topology and solves every request, using only the data
    /// in the snapshot (sequential, deterministic, no hysteresis history).
    ///
    /// # Errors
    /// Restore errors, [`SnapshotError::DynamicMismatch`], or solve errors.
    pub fn replay(&self) -> Result<Replay, SnapshotError> {
        let editor = self.topology.restore()?;
        let graph = editor.freeze().map_err(SnapshotError::Graph)?;
        if !self.dynamic.matches_graph(&graph) {
            return Err(SnapshotError::DynamicMismatch);
        }
        let mut costs = EdgeCosts::default();
        costs
            .compute(&graph, &self.dynamic, None, &self.cost_params)
            .map_err(SnapshotError::Solve)?;
        let mut solver = FlowFieldSolver::new(self.solve_config);
        solver
            .solve_all(
                &graph,
                &costs,
                &self.requests,
                Parallelism::Sequential,
                &|| false,
            )
            .map_err(SnapshotError::Solve)?;
        Ok(Replay {
            editor,
            graph,
            fields: solver.fields().to_vec(),
        })
    }

    /// Scores the observed decisions of this tick against `fields` solved
    /// on `graph`. Decisions of other ticks are counted in
    /// [`ReplayAgreementReport::wrong_tick`] and not scored.
    #[must_use]
    pub fn score_replay_agreement(
        &self,
        graph: &RoadGraph,
        fields: &[FlowField],
    ) -> ReplayAgreementReport {
        let mut r = ReplayAgreementReport::default();
        for d in &self.observed_decisions {
            if d.tick != self.tick {
                r.wrong_tick += 1;
                continue;
            }
            r.total += 1;
            let predicted = fields
                .iter()
                .find(|f| f.is_solved() && f.class() == d.class)
                .and_then(|f| f.lookup(graph, d.edge));
            match predicted {
                Some(e) if e.next_edge == d.chosen_next => r.matched += 1,
                Some(_) => {}
                None => r.no_prediction += 1,
            }
        }
        r.agreement_pct = if r.total == 0 {
            0.0
        } else {
            r.matched as f64 * 100.0 / r.total as f64
        };
        r
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flow_field::FollowOutcome;
    use crate::graph::NodeId;
    use crate::synth::{SynthCity, SynthConfig};

    /// Records one tick of a synthetic city as JSON, with the digests of the
    /// live fields and the number of recorded decisions (one of them wrong).
    fn record_tick() -> (String, Vec<u64>, GraphStamp, u64) {
        let city = SynthCity::generate(SynthConfig::km(1, 3)).unwrap();
        let requests = city.field_requests();
        let mut editor = city.editor.clone();
        let ed = &mut editor;
        // History: bulldoze and rebuild so generations differ, upgrade roads
        // in place, remove a node and tag a turn with an engine key.
        let victims: Vec<_> = ed.live_handles().step_by(37).take(20).collect();
        for h in victims {
            let spec = ed.remove_edge(h).unwrap();
            ed.add_edge(spec).unwrap();
        }
        let upgrade: Vec<_> = ed.live_handles().step_by(53).take(10).collect();
        for h in upgrade {
            let mut spec = *ed.spec(h).unwrap();
            spec.speed_kmh += 10;
            ed.update_edge(h, spec).unwrap();
        }
        let lonely = ed.add_node(-500.0, -500.0).unwrap();
        ed.add_node(-600.0, -600.0).unwrap();
        ed.remove_node(lonely).unwrap();
        let g0 = ed.freeze().unwrap();
        let from = g0
            .live_handles()
            .find(|h| !g0.turns(h.slot).is_empty())
            .unwrap();
        let to = g0
            .handle_at(g0.turn_target(g0.turns(from.slot).start).unwrap())
            .unwrap();
        ed.set_turn_engine_key(from, to, Some(4242)).unwrap();

        let graph = ed.freeze().unwrap();
        let mut dynamic = city.dynamic.clone();
        dynamic.reset_for(&graph);
        for (i, l) in dynamic.edge_load.iter_mut().enumerate() {
            *l = u16::try_from(i % 9).unwrap();
        }
        let mut costs = EdgeCosts::default();
        costs
            .compute(&graph, &dynamic, None, &CostParams::default())
            .unwrap();
        let mut live = FlowFieldSolver::new(SolveConfig::default());
        live.solve_all(&graph, &costs, &requests, Parallelism::Sequential, &|| {
            false
        })
        .unwrap();
        let digests: Vec<u64> = live.fields().iter().map(FlowField::digest).collect();
        // Observed decisions: what the live fields told agents to do.
        let mut observed = Vec::new();
        for (f, req) in live.fields().iter().zip(&requests) {
            for h in graph.live_handles().step_by(41) {
                if let Some(e) = f.lookup(&graph, h) {
                    observed.push(ObservedDecision {
                        tick: 42,
                        edge: h,
                        class: req.class,
                        chosen_next: e.next_edge,
                    });
                }
            }
        }
        // One agent ignored its field.
        if let Some(d) = observed.iter_mut().find(|d| d.chosen_next.is_some()) {
            d.chosen_next = Some(EdgeHandle::INVALID);
        }
        let n = u64::try_from(observed.len()).unwrap();
        let snap = TickSnapshot {
            tick: 42,
            topology: TopologySnapshot::capture(ed),
            dynamic,
            requests,
            cost_params: CostParams::default(),
            solve_config: SolveConfig::default(),
            observed_decisions: observed,
        };
        let json = snap.to_json().unwrap();
        assert_eq!(TickSnapshot::from_json(&json).unwrap(), snap);
        (json, digests, graph.stamp(), n)
    }

    #[test]
    fn replay_uses_only_the_serialized_json() {
        let (json, digests, stamp, n) = record_tick();
        // Everything below sees only the JSON string.
        let snap = TickSnapshot::from_json(&json).unwrap();
        assert_eq!(snap.requests.len(), digests.len());
        let replay = snap.replay().unwrap();
        assert_eq!(replay.graph.stamp(), stamp);
        let replayed: Vec<u64> = replay.fields.iter().map(FlowField::digest).collect();
        assert_eq!(replayed, digests, "bit-identical fields");
        let score = snap.score_replay_agreement(&replay.graph, &replay.fields);
        assert_eq!(score.total, n);
        assert_eq!(score.matched, n - 1, "{score:?}");
        assert_eq!(score.no_prediction, 0);
        assert!(score.agreement_pct > 95.0 && score.agreement_pct < 100.0);
        // The engine turn key survived the round trip.
        let g = &replay.graph;
        assert!((0..g.turn_count()).any(|t| g.turn_engine_key(t) == Some(4242)));
        // Decisions of another tick are never scored against this tick.
        let mut late = snap.clone();
        for d in late.observed_decisions.iter_mut().take(3) {
            d.tick = late.tick + 1;
        }
        let s2 = late.score_replay_agreement(&replay.graph, &replay.fields);
        assert_eq!(s2.wrong_tick, 3);
        assert_eq!(s2.total, n - 3);
        assert!(s2.matched >= score.matched - 3 && s2.matched <= score.matched);
        // Fields route on the restored graph.
        let h = g.live_handles().nth(10).unwrap();
        assert!(matches!(
            replay.fields[0].follow(g, h, g.slot_count()),
            FollowOutcome::Arrived { .. } | FollowOutcome::Unreachable
        ));
    }

    #[test]
    fn restored_editor_reuses_slots_like_the_original() {
        let mut city = SynthCity::generate(SynthConfig::km(1, 4)).unwrap();
        let victims: Vec<_> = city.editor.live_handles().step_by(31).take(10).collect();
        for h in victims {
            city.editor.remove_edge(h).unwrap();
        }
        let snap = TopologySnapshot::capture(&city.editor);
        let mut a = city.editor.clone();
        let mut b = snap.restore().unwrap();
        assert_eq!(b.stamp(), a.stamp());
        let h = a.live_handles().nth(5).unwrap();
        let spec = a.remove_edge(h).unwrap();
        b.remove_edge(h).unwrap();
        assert_eq!(a.add_edge(spec).unwrap(), b.add_edge(spec).unwrap());
        assert_eq!(a.add_edge(spec).unwrap(), b.add_edge(spec).unwrap());
    }

    fn small_snapshot() -> TopologySnapshot {
        let mut ed = TopologyEditor::new(1);
        let a = ed.add_node(0.0, 0.0).unwrap();
        let b = ed.add_node(100.0, 0.0).unwrap();
        let c = ed.add_node(200.0, 0.0).unwrap();
        let ab = ed.add_edge(EdgeSpec::road(a, b, 100.0, 40)).unwrap();
        let bc = ed.add_edge(EdgeSpec::road(b, c, 100.0, 40)).unwrap();
        let x = ed.add_edge(EdgeSpec::road(c, a, 200.0, 40)).unwrap();
        ed.add_edge(EdgeSpec::road(c, b, 100.0, 40)).unwrap();
        ed.remove_edge(x).unwrap();
        ed.set_turn_rule(ab, bc, TurnRule::Banned).unwrap();
        TopologySnapshot::capture(&ed)
    }

    #[test]
    fn restore_rejects_inconsistent_snapshots() {
        let good = small_snapshot();
        assert!(good.restore().is_ok());
        let mut v1 = good.clone();
        v1.version = 1;
        assert!(v1.restore().is_ok(), "version 1 is still readable");

        let mut bad = good.clone();
        bad.version = 99;
        assert!(matches!(bad.restore(), Err(SnapshotError::Version(99))));

        // A dead slot listed twice (and so another one missing).
        let mut dup = good.clone();
        dup.slots.push(SlotRecord {
            generation: 3,
            alive: false,
            spec: good.slots[0].spec,
        });
        let dead = dup.free_list[0];
        dup.free_list.push(dead);
        assert!(matches!(
            dup.restore(),
            Err(SnapshotError::Graph(GraphError::InvalidSnapshot(_)))
        ));

        let mut zero = good.clone();
        zero.slots[0].generation = 0;
        assert!(zero.restore().is_err(), "generation 0 is never issued");

        let mut spec = good.clone();
        spec.slots[1].spec.speed_kmh = 0;
        assert!(matches!(
            spec.restore(),
            Err(SnapshotError::Graph(GraphError::InvalidEdge))
        ));

        let mut nan = good.clone();
        nan.nodes[2] = [f32::NAN, 0.0];
        assert!(nan.restore().is_err());

        let mut dead_node = good.clone();
        dead_node.dead_nodes.push(0);
        assert!(matches!(
            dead_node.restore(),
            Err(SnapshotError::Graph(GraphError::UnknownNode(NodeId(0))))
        ));

        let mut not_adjacent = good.clone();
        let r = not_adjacent.rules[0];
        not_adjacent.rules[0].to = r.from;
        assert!(not_adjacent.restore().is_err());
    }

    #[test]
    fn restore_keeps_dirty_flag_and_lineage_and_rejects_exhausted_rev() {
        let mut ed = TopologyEditor::new(1);
        let a = ed.add_node(0.0, 0.0).unwrap();
        let b = ed.add_node(100.0, 0.0).unwrap();
        ed.add_edge(EdgeSpec::road(a, b, 100.0, 40)).unwrap();
        ed.mark_dirty();
        ed.mark_dirty();
        let snap = TopologySnapshot::capture(&ed);
        assert!(snap.dirty);
        assert_eq!(snap.dirty_epoch, 2);
        let json = serde_json::to_string(&snap).unwrap();
        let back: TopologySnapshot = serde_json::from_str(&json).unwrap();
        let restored = back.restore().unwrap();
        assert!(restored.is_dirty(), "a dirty editor stays dirty");
        assert_eq!(restored.dirty_epoch(), 2);
        assert_eq!(restored.stamp(), ed.stamp(), "lineage is kept");
        assert!(matches!(restored.freeze(), Err(GraphError::DirtyMirror)));
        // Older JSON without the new fields still loads (clean, new lineage).
        let mut v: serde_json::Value = serde_json::from_str(&json).unwrap();
        let obj = v.as_object_mut().unwrap();
        obj.remove("dirty");
        obj.remove("dirty_epoch");
        obj.get_mut("stamp")
            .unwrap()
            .as_object_mut()
            .unwrap()
            .remove("lineage");
        let old: TopologySnapshot = serde_json::from_value(v).unwrap();
        let r = old.restore().unwrap();
        assert!(!r.is_dirty());
        assert_ne!(r.stamp().lineage, 0);
        assert_ne!(r.stamp().lineage, ed.stamp().lineage);
        // A restored lineage is never handed out again by `new`.
        assert_ne!(TopologyEditor::new(1).stamp().lineage, ed.stamp().lineage);
        // An exhausted revision clock is refused.
        let mut max = small_snapshot();
        max.stamp.topology_rev = u64::MAX;
        assert!(matches!(
            max.restore(),
            Err(SnapshotError::Graph(GraphError::InvalidSnapshot(_)))
        ));
    }

    #[test]
    fn replay_rejects_foreign_dynamic_columns() {
        let snap = TickSnapshot {
            tick: 1,
            topology: small_snapshot(),
            dynamic: DynamicState::default(),
            requests: Vec::new(),
            cost_params: CostParams::default(),
            solve_config: SolveConfig::default(),
            observed_decisions: Vec::new(),
        };
        assert!(matches!(snap.replay(), Err(SnapshotError::DynamicMismatch)));
        assert_eq!(
            snap.score_replay_agreement(&RoadGraph::default(), &[]),
            ReplayAgreementReport::default()
        );
    }
}
