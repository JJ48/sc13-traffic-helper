//! Synthetic city generator for tests and benchmarks.
//!
//! A city is a square grid of two-way streets (default block 57 m) with:
//!
//! * arterials every 6th row and column (60 km/h, 2 lanes, signalised where
//!   two arterials cross, left-turn bans at every third such junction);
//! * one-way local streets every 9th row and column;
//! * truck bans on some local streets;
//! * a downtown core of shops, offices and high-tech factories, an industrial
//!   band on the east side with factories and nuclear plants, and residential
//!   blocks everywhere else, with schools, parks, hospitals and a dump.
//!
//! Sizes follow vanilla city tiles: a tile is 2048 m, so [`SynthConfig::km`]
//! counts 1024 m per "km" and 2 / 4 / 6 / 8 km are 1x1 / 2x2 / 3x3 / 4x4
//! tiles. 2 km is about 5k directed edges, 4 km about 20k, 6 km about 46k and
//! 8 km about 80k.

use crate::flow_field::{FieldRequest, NO_SINK, Sink};
use crate::graph::{
    ClassMask, DynamicState, EdgeHandle, EdgeSpec, GraphError, NodeId, RoadGraph, TopologyEditor,
    TurnKind, TurnRule,
};
use crate::od_matcher::{
    BuildingHandle, EducationTier, FreightSink, FreightSource, OdDelta, Residence, School,
    Workplace, WorkplaceKind,
};
use crate::priced_sinks::PricedSink;
use crate::rng::SplitMix64;
use crate::util::{f32_to_i32_sat, f32_to_u32_sat, u32_to_u16_sat};

/// Resource classes used by the synthetic field requests.
pub mod class {
    /// Commuters to workplaces.
    pub const COMMUTE: u16 = 0;
    /// Shoppers to shops.
    pub const SHOPPING: u16 = 1;
    /// Freight trucks to freight sinks.
    pub const FREIGHT: u16 = 2;
    /// Emergency vehicles to hospitals.
    pub const EMERGENCY: u16 = 3;
    /// Garbage trucks to the dump.
    pub const GARBAGE: u16 = 4;
    /// School buses to schools.
    pub const SCHOOL: u16 = 5;
    /// Leisure trips to parks.
    pub const LEISURE: u16 = 6;
    /// Evening return to residences.
    pub const HOME: u16 = 7;
    /// Number of classes.
    pub const COUNT: u16 = 8;
}

/// Generator settings.
#[derive(Clone, Copy, Debug)]
pub struct SynthConfig {
    /// City side length in metres.
    pub size_m: f32,
    /// Block length in metres.
    pub block_m: f32,
    /// Random seed.
    pub seed: u64,
    /// Probability that a street segment has a building.
    pub building_density: f32,
}

impl SynthConfig {
    /// A `km x km` city with 57 m blocks, in vanilla-tile kilometres
    /// ([`TILE_M`] / 2 = 1024 m each): `km(6, seed)` is 6144 m, a 3x3 tile
    /// region.
    #[must_use]
    pub fn km(km: u32, seed: u64) -> Self {
        Self {
            size_m: km as f32 * (TILE_M * 0.5),
            block_m: 57.0,
            seed,
            building_density: 0.55,
        }
    }

    /// A square region of `tiles x tiles` vanilla city tiles ([`TILE_M`]).
    #[must_use]
    pub fn tiles(tiles: u32, seed: u64) -> Self {
        Self::km(tiles.saturating_mul(2), seed)
    }
}

/// Side length of one vanilla city tile in metres.
pub const TILE_M: f32 = 2048.0;

/// A generated city.
#[derive(Clone, Debug)]
pub struct SynthCity {
    /// Settings used.
    pub config: SynthConfig,
    /// Nodes per side.
    pub grid_n: u32,
    /// Main-thread topology.
    pub editor: TopologyEditor,
    /// Frozen snapshot of `editor`.
    pub graph: RoadGraph,
    /// Loads and signals for one busy tick.
    pub dynamic: DynamicState,
    /// Residential buildings.
    pub residences: Vec<Residence>,
    /// Workplaces.
    pub workplaces: Vec<Workplace>,
    /// Schools.
    pub schools: Vec<School>,
    /// Shops as capacity-limited sinks (sink id = index).
    pub shops: Vec<PricedSink>,
    /// Freight producers.
    pub freight_sources: Vec<FreightSource>,
    /// Freight consumers.
    pub freight_sinks: Vec<FreightSink>,
    /// Hospital edges.
    pub hospitals: Vec<EdgeHandle>,
    /// Park edges.
    pub parks: Vec<EdgeHandle>,
    /// Dump edges.
    pub dumps: Vec<EdgeHandle>,
    /// Shoppers per edge slot.
    pub shopping_demand: Vec<u32>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Zone {
    Core,
    Industrial,
    Residential,
}

impl SynthCity {
    /// Generates a city.
    ///
    /// # Errors
    /// Propagates graph errors (none for sane settings).
    pub fn generate(config: SynthConfig) -> Result<Self, GraphError> {
        let mut rng = SplitMix64::new(config.seed);
        let n = f32_to_u32_sat(config.size_m / config.block_m).max(2) + 1;
        let block = config.block_m;
        let mut ed = TopologyEditor::new(1);
        for y in 0..n {
            for x in 0..n {
                ed.add_node(x as f32 * block, y as f32 * block)?;
            }
        }
        let node = |x: u32, y: u32| NodeId(y * n + x);
        let arterial = |i: u32| i.is_multiple_of(6);

        // Streets. `fronts` holds one handle per street segment for buildings.
        let mut fronts: Vec<EdgeHandle> = Vec::new();
        for y in 0..n {
            for x in 0..n {
                for horizontal in [true, false] {
                    let (nx, ny) = if horizontal { (x + 1, y) } else { (x, y + 1) };
                    if nx >= n || ny >= n {
                        continue;
                    }
                    // Row index for horizontal streets, column for vertical.
                    let line = if horizontal { y } else { x };
                    let is_art = arterial(line);
                    let one_way = !is_art && line % 9 == 4;
                    let mut mask = ClassMask::ALL;
                    if !is_art && line % 4 == 2 {
                        mask = mask.without(ClassMask::TRUCK);
                    }
                    let (speed, lanes) = if is_art { (60, 2) } else { (40, 1) };
                    let make = |a: NodeId, b: NodeId| EdgeSpec {
                        lanes,
                        class_mask: mask,
                        ..EdgeSpec::road(a, b, block, speed)
                    };
                    let (a, b) = (node(x, y), node(nx, ny));
                    let fwd = ed.add_edge(make(a, b))?;
                    if !one_way {
                        ed.add_edge(make(b, a))?;
                    }
                    fronts.push(fwd);
                }
            }
        }

        // Signals and left-turn bans at arterial x arterial junctions.
        let handles: Vec<EdgeHandle> = ed.live_handles().collect();
        let mut into_node: Vec<Vec<EdgeHandle>> = vec![Vec::new(); (n * n) as usize];
        let mut out_of_node: Vec<Vec<EdgeHandle>> = vec![Vec::new(); (n * n) as usize];
        for &h in &handles {
            let s = *ed.spec(h).ok_or(GraphError::StaleHandle(h))?;
            into_node[s.to.0 as usize].push(h);
            out_of_node[s.from.0 as usize].push(h);
        }
        let mut signal_specs = Vec::new();
        for y in (0..n).filter(|&y| arterial(y)) {
            for x in (0..n).filter(|&x| arterial(x)) {
                signal_specs.extend_from_slice(&into_node[(y * n + x) as usize]);
            }
        }
        // Signals are a spec flag: rebuild those edges in place. Removing and
        // re-adding reuses the slot with a new generation, exactly like an
        // in-game road upgrade.
        let mut renamed = std::collections::HashMap::new();
        for h in signal_specs {
            let spec = ed.remove_edge(h)?;
            let nh = ed.add_edge(EdgeSpec {
                signalized: true,
                ..spec
            })?;
            renamed.insert(h, nh);
        }
        for f in &mut fronts {
            if let Some(&nh) = renamed.get(f) {
                *f = nh;
            }
        }
        // Re-apply bans lost by the rebuild (rules are bound to generations).
        for y in (0..n).filter(|&y| arterial(y)) {
            for x in (0..n).filter(|&x| arterial(x)) {
                if (x / 6 + y / 6) % 3 != 0 {
                    continue;
                }
                let id = (y * n + x) as usize;
                let ins: Vec<_> = into_node[id]
                    .iter()
                    .map(|h| *renamed.get(h).unwrap_or(h))
                    .collect();
                let outs: Vec<_> = out_of_node[id]
                    .iter()
                    .map(|h| *renamed.get(h).unwrap_or(h))
                    .collect();
                for &i in &ins {
                    for &o in &outs {
                        if ed.turn_kind(i, o) == Some(TurnKind::Left) {
                            ed.set_turn_rule(i, o, TurnRule::Banned)?;
                        }
                    }
                }
            }
        }

        let graph = ed.freeze()?;
        let mut city = Self {
            config,
            grid_n: n,
            editor: ed,
            dynamic: DynamicState::for_graph(&graph),
            graph,
            residences: Vec::new(),
            workplaces: Vec::new(),
            schools: Vec::new(),
            shops: Vec::new(),
            freight_sources: Vec::new(),
            freight_sinks: Vec::new(),
            hospitals: Vec::new(),
            parks: Vec::new(),
            dumps: Vec::new(),
            shopping_demand: Vec::new(),
        };
        city.place_buildings(&fronts, &mut rng);
        city.fill_dynamic(&mut rng);
        Ok(city)
    }

    fn zone(&self, p: [f32; 2]) -> Zone {
        let s = self.config.size_m;
        let (u, v) = (p[0] / s, p[1] / s);
        if (u - 0.5).abs().max((v - 0.5).abs()) < 0.12 {
            Zone::Core
        } else if u > 0.86 {
            Zone::Industrial
        } else {
            Zone::Residential
        }
    }

    fn place_buildings(&mut self, fronts: &[EdgeHandle], rng: &mut SplitMix64) {
        let mut next_slot = 0u32;
        let mut new_id = || {
            next_slot += 1;
            BuildingHandle {
                slot: next_slot - 1,
                generation: 1,
            }
        };
        let s = self.config.size_m;
        // One nuclear plant per vanilla tile.
        let nuclear_count = f32_to_u32_sat((s / TILE_M) * (s / TILE_M)).max(1);
        let mut nuclear_left = nuclear_count;

        for &edge in fronts {
            if !rng.chance(self.config.building_density) {
                continue;
            }
            let Some(mid) = self.graph.edge_midpoint(edge.slot) else {
                continue;
            };
            let pos = [f32_to_i32_sat(mid[0]), f32_to_i32_sat(mid[1])];
            let id = new_id();
            match self.zone(mid) {
                Zone::Core => {
                    let roll = rng.unit();
                    if roll < 0.35 {
                        self.add_shop(id, edge, pos, rng);
                    } else if roll < 0.85 {
                        let jobs = [rng.range(0, 4), rng.range(10, 30), rng.range(8, 20)];
                        self.add_workplace(id, edge, pos, jobs, WorkplaceKind::Office, false);
                    } else {
                        let jobs = [0, rng.range(10, 25), rng.range(10, 20)];
                        self.add_workplace(id, edge, pos, jobs, WorkplaceKind::HighTech, true);
                    }
                }
                Zone::Industrial => {
                    // Nuclear plants are spread evenly along the band.
                    let band_slot = mid[1] / s * nuclear_count as f32;
                    let want_nuclear = nuclear_left > 0
                        && band_slot >= (nuclear_count - nuclear_left) as f32 + 0.5
                        && mid[0] > s * 0.93;
                    if want_nuclear {
                        nuclear_left -= 1;
                        self.add_workplace(
                            id,
                            edge,
                            pos,
                            [0, 60, 40],
                            WorkplaceKind::NuclearPlant,
                            true,
                        );
                    } else if rng.chance(0.1) {
                        let jobs = [rng.range(0, 6), rng.range(10, 25), rng.range(6, 15)];
                        self.add_workplace(id, edge, pos, jobs, WorkplaceKind::HighTech, true);
                    } else if rng.chance(0.08) && self.dumps.len() < 2 {
                        self.dumps.push(edge);
                    } else {
                        let jobs = [rng.range(15, 40), rng.range(5, 15), rng.range(0, 2)];
                        self.add_workplace(id, edge, pos, jobs, WorkplaceKind::Industrial, false);
                        let units = rng.range(10, 40);
                        let good = u8::from(rng.chance(0.5));
                        self.freight_sources.push(FreightSource {
                            id,
                            edge,
                            pos,
                            good,
                            units,
                        });
                        self.freight_sinks.push(FreightSink {
                            id,
                            edge,
                            pos,
                            good: 1 - good,
                            demand: rng.range(5, 20),
                        });
                    }
                }
                Zone::Residential => {
                    let roll = rng.unit();
                    if roll < 0.09 {
                        self.add_shop(id, edge, pos, rng);
                    } else if roll < 0.10 {
                        self.schools.push(School {
                            id,
                            edge,
                            pos,
                            seats: rng.range(200, 600),
                        });
                    } else if roll < 0.115 {
                        self.parks.push(edge);
                    } else if roll < 0.118 {
                        self.hospitals.push(edge);
                    } else {
                        self.add_residence(id, edge, pos, rng);
                    }
                }
            }
        }
        if self.dumps.is_empty()
            && let Some(f) = self.freight_sinks.first()
        {
            self.dumps.push(f.edge);
        }
        if self.hospitals.is_empty()
            && let Some(r) = self.residences.first()
        {
            self.hospitals.push(r.edge);
        }
        self.balance_jobs();
    }

    fn add_shop(
        &mut self,
        id: BuildingHandle,
        edge: EdgeHandle,
        pos: [i32; 2],
        rng: &mut SplitMix64,
    ) {
        let jobs = [rng.range(4, 10), rng.range(2, 6), rng.range(0, 2)];
        self.add_workplace(id, edge, pos, jobs, WorkplaceKind::Commercial, false);
        let sink_id =
            u32_to_u16_sat(u32::try_from(self.shops.len()).unwrap_or(u32::MAX)).min(NO_SINK - 1);
        self.shops.push(PricedSink {
            building: id,
            edge,
            capacity: rng.range(20, 60),
            sink_id,
        });
        self.freight_sinks.push(FreightSink {
            id,
            edge,
            pos,
            good: 0,
            demand: rng.range(2, 8),
        });
    }

    fn add_workplace(
        &mut self,
        id: BuildingHandle,
        edge: EdgeHandle,
        pos: [i32; 2],
        jobs: [u32; 3],
        kind: WorkplaceKind,
        requires_educated: bool,
    ) {
        self.workplaces.push(Workplace {
            id,
            edge,
            pos,
            jobs,
            kind,
            requires_educated,
        });
        if kind == WorkplaceKind::Industrial {
            // Factories also ship finished goods to shops.
            self.freight_sources.push(FreightSource {
                id,
                edge,
                pos,
                good: 0,
                units: jobs[0] / 4 + 1,
            });
        }
    }

    fn add_residence(
        &mut self,
        id: BuildingHandle,
        edge: EdgeHandle,
        pos: [i32; 2],
        rng: &mut SplitMix64,
    ) {
        let r = Self::make_residence(id, edge, pos, rng);
        self.residences.push(r);
    }

    fn make_residence(
        id: BuildingHandle,
        edge: EdgeHandle,
        pos: [i32; 2],
        rng: &mut SplitMix64,
    ) -> Residence {
        let roll = rng.unit();
        let (wi, workers) = if roll < 0.5 {
            (0, rng.range(8, 24))
        } else if roll < 0.85 {
            (1, rng.range(6, 16))
        } else {
            (2, rng.range(2, 8))
        };
        let edu_roll = rng.unit();
        let (uni, hs) = [(0.08, 0.45), (0.25, 0.70), (0.50, 0.85)][wi];
        let education = if edu_roll < uni {
            EducationTier::University
        } else if edu_roll < hs {
            EducationTier::HighSchool
        } else {
            EducationTier::Uneducated
        };
        let mut w = [0; 3];
        w[wi] = workers;
        let students = workers * 2 / 5;
        Residence {
            id,
            edge,
            pos,
            workers: w,
            education,
            students,
        }
    }

    /// A deterministic mix of `edits` building edits for incremental OD
    /// tests and benchmarks: about 30% demolitions, 30% density changes (two
    /// thirds upgrades, one third downgrades) and 40% new buildings near
    /// existing houses (residences; shops and factories, about one in six a
    /// nuclear plant; schools). New factories also ship freight. Each
    /// existing building is edited at most once.
    #[must_use]
    pub fn od_delta(&self, edits: u32, seed: u64) -> OdDelta {
        let mut rng = SplitMix64::new(seed ^ 0x0D0D_E17A);
        let mut delta = OdDelta::default();
        let mut used = std::collections::HashSet::new();
        let mut next_slot = self
            .residences
            .iter()
            .map(|r| r.id.slot)
            .chain(self.workplaces.iter().map(|w| w.id.slot))
            .chain(self.schools.iter().map(|s| s.id.slot))
            .max()
            .map_or(0, |m| m.saturating_add(1));
        let pick = |rng: &mut SplitMix64, len: usize| -> Option<usize> {
            (len > 0).then(|| rng.below(u32::try_from(len).unwrap_or(u32::MAX)) as usize)
        };
        for _ in 0..edits {
            let roll = rng.unit();
            if roll < 0.3 {
                let kind = rng.unit();
                let id = if kind < 0.5 {
                    pick(&mut rng, self.residences.len()).map(|i| self.residences[i].id)
                } else if kind < 0.9 {
                    pick(&mut rng, self.workplaces.len()).map(|i| self.workplaces[i].id)
                } else {
                    pick(&mut rng, self.schools.len()).map(|i| self.schools[i].id)
                };
                if let Some(id) = id
                    && used.insert(id.slot)
                {
                    delta.demolished.push(id);
                }
            } else if roll < 0.6 {
                let up = rng.chance(0.67);
                let scale = |v: u32| if up { v + v / 2 + 1 } else { v / 2 };
                if rng.chance(0.6) {
                    if let Some(i) = pick(&mut rng, self.residences.len())
                        && used.insert(self.residences[i].id.slot)
                    {
                        let r = self.residences[i];
                        let workers = r.workers.map(|w| if w > 0 { scale(w) } else { 0 });
                        delta.residences.push(Residence {
                            workers,
                            students: scale(r.students),
                            ..r
                        });
                    }
                } else if let Some(j) = pick(&mut rng, self.workplaces.len())
                    && used.insert(self.workplaces[j].id.slot)
                {
                    let w = self.workplaces[j];
                    delta.workplaces.push(Workplace {
                        jobs: w.jobs.map(|x| if x > 0 { scale(x) } else { 0 }),
                        ..w
                    });
                }
            } else {
                let Some(a) = pick(&mut rng, self.residences.len()).map(|i| self.residences[i])
                else {
                    continue;
                };
                let jitter =
                    |rng: &mut SplitMix64| i32::try_from(rng.range(0, 160)).unwrap_or(0) - 80;
                let pos = [a.pos[0] + jitter(&mut rng), a.pos[1] + jitter(&mut rng)];
                let id = BuildingHandle {
                    slot: next_slot,
                    generation: 1,
                };
                next_slot = next_slot.saturating_add(1);
                let kind = rng.unit();
                if kind < 0.6 {
                    delta
                        .residences
                        .push(Self::make_residence(id, a.edge, pos, &mut rng));
                } else if kind < 0.9 {
                    let (kind, jobs, educated) = if rng.chance(1.0 / 6.0) {
                        (WorkplaceKind::NuclearPlant, [0, 30, 20], true)
                    } else if rng.chance(0.5) {
                        let jobs = [rng.range(15, 40), rng.range(5, 15), rng.range(0, 2)];
                        (WorkplaceKind::Industrial, jobs, false)
                    } else {
                        let jobs = [rng.range(4, 10), rng.range(2, 6), rng.range(0, 2)];
                        (WorkplaceKind::Commercial, jobs, false)
                    };
                    delta.workplaces.push(Workplace {
                        id,
                        edge: a.edge,
                        pos,
                        jobs,
                        kind,
                        requires_educated: educated,
                    });
                    if kind == WorkplaceKind::Industrial {
                        delta.freight_sources.push(FreightSource {
                            id,
                            edge: a.edge,
                            pos,
                            good: 0,
                            units: jobs[0] / 4 + 1,
                        });
                    }
                } else {
                    delta.schools.push(School {
                        id,
                        edge: a.edge,
                        pos,
                        seats: rng.range(100, 300),
                    });
                }
            }
        }
        delta
    }

    /// Scales jobs to ~92% of workers per wealth level, and seats to ~95% of
    /// students, so the city has realistic slack.
    fn balance_jobs(&mut self) {
        for wi in 0..3 {
            let workers: u64 = self
                .residences
                .iter()
                .map(|r| u64::from(r.workers[wi]))
                .sum();
            let jobs: u64 = self.workplaces.iter().map(|w| u64::from(w.jobs[wi])).sum();
            if jobs == 0 {
                continue;
            }
            let f = workers as f32 * 0.92 / jobs as f32;
            for w in &mut self.workplaces {
                w.jobs[wi] = f32_to_u32_sat(w.jobs[wi] as f32 * f);
            }
        }
        let students: u64 = self.residences.iter().map(|r| u64::from(r.students)).sum();
        let seats: u64 = self.schools.iter().map(|s| u64::from(s.seats)).sum();
        if seats > 0 {
            let f = students as f32 * 0.95 / seats as f32;
            for s in &mut self.schools {
                s.seats = f32_to_u32_sat(s.seats as f32 * f);
            }
        }
    }

    fn fill_dynamic(&mut self, rng: &mut SplitMix64) {
        let n = self.graph.slot_count();
        let half = self.config.size_m * 0.5;
        for slot in 0..n {
            if !self.graph.is_alive(slot) {
                continue;
            }
            let Some(p) = self.graph.edge_midpoint(slot) else {
                continue;
            };
            let centrality = 1.0 - ((p[0] - half).abs().max((p[1] - half).abs()) / half).min(1.0);
            // Up to ~70% of jam density downtown (ratio ~2 against the
            // critical capacity), lightly loaded at the edge of the city.
            let jam = f32::from(self.graph.jam_capacity(slot));
            let load = jam * (0.07 + 0.6 * centrality) * rng.unit();
            self.dynamic.edge_load[slot as usize] =
                u16::try_from(f32_to_u32_sat(load)).unwrap_or(u16::MAX);
            if self.graph.is_signalized(slot) {
                self.dynamic.set_signal_open(slot, rng.chance(0.5));
            }
        }
        self.shopping_demand.clear();
        self.shopping_demand.resize(n as usize, 0);
        for r in &self.residences {
            let total: u32 = r.workers.iter().sum();
            if let Some(d) = self.shopping_demand.get_mut(r.edge.slot as usize) {
                *d += total / 3;
            }
        }
        self.dynamic.sink_capacity.clear();
        self.dynamic
            .sink_capacity
            .extend(self.shops.iter().map(|s| s.capacity));
    }

    /// One field request per resource class (see [`class`]).
    #[must_use]
    pub fn field_requests(&self) -> Vec<FieldRequest> {
        let ids = |len: usize| {
            (0..len).map(|i| u32_to_u16_sat(u32::try_from(i).unwrap_or(u32::MAX)).min(NO_SINK - 1))
        };
        let sinks = |edges: &mut dyn Iterator<Item = EdgeHandle>| -> Vec<Sink> {
            let v: Vec<EdgeHandle> = edges.collect();
            v.iter()
                .zip(ids(v.len()))
                .map(|(&edge, sink_id)| Sink {
                    edge,
                    start_cost_ds: 0,
                    sink_id,
                })
                .collect()
        };
        let req = |class: u16, vehicle: ClassMask, sinks: Vec<Sink>| FieldRequest {
            class,
            vehicle,
            sinks,
            track_sinks: true,
        };
        vec![
            req(
                class::COMMUTE,
                ClassMask::CAR,
                sinks(&mut self.workplaces.iter().map(|w| w.edge)),
            ),
            req(
                class::SHOPPING,
                ClassMask::CAR,
                sinks(&mut self.shops.iter().map(|s| s.edge)),
            ),
            req(
                class::FREIGHT,
                ClassMask::TRUCK,
                sinks(&mut self.freight_sinks.iter().map(|s| s.edge)),
            ),
            req(
                class::EMERGENCY,
                ClassMask::EMERGENCY,
                sinks(&mut self.hospitals.iter().copied()),
            ),
            req(
                class::GARBAGE,
                ClassMask::SERVICE,
                sinks(&mut self.dumps.iter().copied()),
            ),
            req(
                class::SCHOOL,
                ClassMask::BUS,
                sinks(&mut self.schools.iter().map(|s| s.edge)),
            ),
            req(
                class::LEISURE,
                ClassMask::CAR,
                sinks(&mut self.parks.iter().copied()),
            ),
            req(
                class::HOME,
                ClassMask::CAR,
                sinks(&mut self.residences.iter().map(|r| r.edge)),
            ),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_km_city_has_expected_shape() {
        let c = SynthCity::generate(SynthConfig::km(2, 1)).unwrap();
        let edges = c.graph.live_edge_count();
        assert!((4500..=5600).contains(&edges), "edges {edges}");
        assert!(c.residences.len() > 300);
        assert!(
            c.workplaces
                .iter()
                .any(|w| w.kind == WorkplaceKind::NuclearPlant)
        );
        assert!(
            c.workplaces
                .iter()
                .any(|w| w.kind == WorkplaceKind::HighTech)
        );
        assert!(!c.schools.is_empty() && !c.shops.is_empty() && !c.parks.is_empty());
        assert!(!c.dumps.is_empty() && !c.hospitals.is_empty());
        assert!((0..c.graph.slot_count()).any(|s| c.graph.is_signalized(s)));
        assert_eq!(c.field_requests().len(), usize::from(class::COUNT));
        for r in &c.residences {
            assert!(c.graph.validate(r.edge));
        }
    }

    #[test]
    fn sizes_follow_vanilla_tiles() {
        assert!((SynthConfig::km(6, 1).size_m - 6144.0).abs() < f32::EPSILON);
        assert!((SynthConfig::tiles(3, 1).size_m - 6144.0).abs() < f32::EPSILON);
        assert!((SynthConfig::km(2, 1).size_m - TILE_M).abs() < f32::EPSILON);
    }

    #[test]
    fn six_km_city_is_a_three_by_three_tile_region() {
        let c = SynthCity::generate(SynthConfig::km(6, 2026)).unwrap();
        let edges = c.graph.live_edge_count();
        assert!((42_000..=47_000).contains(&edges), "edges {edges}");
        let nuclear = c
            .workplaces
            .iter()
            .filter(|w| w.kind == WorkplaceKind::NuclearPlant)
            .count();
        assert_eq!(nuclear, 9, "one nuclear plant per tile");
        assert!(c.residences.len() > 8000 && !c.schools.is_empty());
    }

    #[test]
    fn od_delta_is_deterministic_and_mixed() {
        let c = SynthCity::generate(SynthConfig::km(2, 5)).unwrap();
        let a = c.od_delta(60, 7);
        let b = c.od_delta(60, 7);
        assert_eq!(a.demolished, b.demolished);
        assert_eq!(a.residences, b.residences);
        assert_eq!(a.workplaces, b.workplaces);
        assert!(!a.demolished.is_empty() && !a.residences.is_empty() && !a.workplaces.is_empty());
        assert!(a.len() <= 60 + a.freight_sources.len());
    }
}
