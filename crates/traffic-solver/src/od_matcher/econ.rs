//! Economics-aware worker matching (opt-in).
//!
//! [`OdMatcher::solve_with_economics`] runs exactly the passes of
//! [`OdMatcher::solve_with_cancel`]:
//!
//! 1. Pass A: educated tiers (highest first) into `requires_educated`
//!    workplaces (Nuclear Plants, Electronics factories, Specialization
//!    HQs).
//! 2. Pass B: everyone left, overqualified workers included, into ordinary
//!    `C` / `I` jobs, so surplus graduates still staff shops and factories.
//! 3. Pass C: the optional uneducated fallback into leftover
//!    `requires_educated` jobs.
//!
//! The only change: each origin ranks its candidate workplaces by
//! [`net_job_utility`] (salary minus the cheapest wealth-tiered commute from
//! [`best_commute_mode`]) instead of by distance, so a better-paid job can
//! pull a worker farther. Candidates are still the `K` nearest live
//! workplaces ([`EconMatchConfig::candidates`]), the round-robin chunks still
//! produce many-to-many splits, and the result is an ordinary [`OdPlan`]
//! that [`super::ShiftDispatcher`] and [`super::IncrementalOd`] consume
//! unchanged.

use super::{
    FreightSink, FreightSource, OdConfig, OdMatcher, OdPlan, Residence, School, Wealth, Workplace,
    manhattan,
};
use crate::commute_econ::{
    CarOption, CommuteChoice, CommuteEconConfig, CommuteMode, TransitOption, best_commute_mode,
    net_job_utility,
};
use crate::flow_field::SolveError;

/// Pay and parking of one workplace.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct WorkplaceEcon {
    /// Salary per shift for jobs of each wealth level (`W1`, `W2`, `W3`).
    pub salary: [f32; 3],
    /// Parking fee at the workplace (`0` for free suburban lots).
    pub parking_fee: f32,
}

impl WorkplaceEcon {
    /// The same salary for every wealth level.
    #[must_use]
    pub const fn uniform(salary: f32, parking_fee: f32) -> Self {
        Self {
            salary: [salary; 3],
            parking_fee,
        }
    }
}

/// Source of commute options between a residence and a workplace.
pub trait CommuteModel {
    /// Pushes the non-car options into `transit` (it arrives empty) and
    /// returns the car option (`None` = no car trip possible).
    fn options(
        &self,
        residence: &Residence,
        workplace: &Workplace,
        econ: &WorkplaceEcon,
        transit: &mut Vec<TransitOption>,
    ) -> Option<CarOption>;
}

impl<F> CommuteModel for F
where
    F: Fn(&Residence, &Workplace, &WorkplaceEcon, &mut Vec<TransitOption>) -> Option<CarOption>,
{
    fn options(
        &self,
        residence: &Residence,
        workplace: &Workplace,
        econ: &WorkplaceEcon,
        transit: &mut Vec<TransitOption>,
    ) -> Option<CarOption> {
        self(residence, workplace, econ, transit)
    }
}

/// Straight-line model: driving at `car_kmh` over the Manhattan distance
/// (plus the workplace's parking fee) and walking at `walk_kmh`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DistanceCommuteModel {
    /// Average driving speed in km/h.
    pub car_kmh: f32,
    /// Walking speed in km/h.
    pub walk_kmh: f32,
}

impl Default for DistanceCommuteModel {
    fn default() -> Self {
        Self {
            car_kmh: 40.0,
            walk_kmh: 4.8,
        }
    }
}

impl CommuteModel for DistanceCommuteModel {
    #[allow(clippy::cast_precision_loss)]
    fn options(
        &self,
        residence: &Residence,
        workplace: &Workplace,
        econ: &WorkplaceEcon,
        transit: &mut Vec<TransitOption>,
    ) -> Option<CarOption> {
        let km = manhattan(residence.pos, workplace.pos) as f32 / 1000.0;
        transit.push(TransitOption::walk(km / self.walk_kmh * 60.0));
        Some(CarOption {
            drive_min: km / self.car_kmh * 60.0,
            dist_km: km,
            parking_fee: econ.parking_fee,
        })
    }
}

/// Economics settings of the matcher.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EconMatchConfig {
    /// Mode-choice economics.
    pub commute: CommuteEconConfig,
    /// Candidate workplaces ranked per origin (replaces
    /// [`OdConfig::candidates`]; `0` keeps it).
    pub candidates: u32,
}

impl Default for EconMatchConfig {
    fn default() -> Self {
        Self {
            commute: CommuteEconConfig::default(),
            candidates: 24,
        }
    }
}

/// Inputs of an economics-aware solve.
#[derive(Clone, Copy, Debug)]
pub struct EconInputs<'a, M: ?Sized> {
    /// Pay and parking per workplace (index = workplace index; missing
    /// entries are [`WorkplaceEcon::default`]).
    pub workplace_econ: &'a [WorkplaceEcon],
    /// Commute options between buildings.
    pub model: &'a M,
    /// Settings.
    pub cfg: &'a EconMatchConfig,
}

/// Commute statistics of the morning table.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EconStats {
    /// Matched workers per `[wealth][mode]`.
    pub mode_workers: [[u64; CommuteMode::COUNT]; 3],
    /// Matched workers per wealth level with no eligible mode.
    pub no_mode_workers: [u64; 3],
    /// Matched workers per wealth level.
    pub matched: [u64; 3],
    /// Sum of net job utility per wealth level (eligible commutes only).
    pub net_utility: [f64; 3],
}

impl EconStats {
    /// Share of `wealth`'s matched workers commuting by `mode` (0 if none).
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn mode_share(&self, wealth: Wealth, mode: CommuteMode) -> f64 {
        let n = self.matched[wealth.index()];
        if n == 0 {
            return 0.0;
        }
        self.mode_workers[wealth.index()][mode.index()] as f64 / n as f64
    }
}

/// Best commute and its net utility for one `(residence, workplace)` pair.
fn job_score<M: CommuteModel + ?Sized>(
    r: &Residence,
    w: &Workplace,
    e: &WorkplaceEcon,
    wealth: Wealth,
    model: &M,
    cfg: &CommuteEconConfig,
    transit: &mut Vec<TransitOption>,
) -> Option<(CommuteChoice, f32)> {
    transit.clear();
    let car = model.options(r, w, e, transit);
    let choice = best_commute_mode(wealth, car.as_ref(), transit, cfg)?;
    let u = net_job_utility(e.salary[wealth.index()], wealth, &choice);
    u.is_finite().then_some((choice, u))
}

impl OdMatcher {
    /// [`OdMatcher::solve_with_cancel`] with candidate workplaces ranked by
    /// net job utility (see the module docs). Students and freight are
    /// solved exactly as before.
    ///
    /// Workplaces with no eligible commute rank last but can still be
    /// matched by the nearest-first fallback, like any full candidate list.
    ///
    /// # Errors
    /// [`SolveError::Cancelled`] if `cancel` returned `true`; `out` is then
    /// left exactly as it was.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_with_economics<M: CommuteModel + ?Sized, C: Fn() -> bool + ?Sized>(
        &mut self,
        residences: &[Residence],
        workplaces: &[Workplace],
        schools: &[School],
        sources: &[FreightSource],
        sinks: &[FreightSink],
        cfg: &OdConfig,
        econ: &EconInputs<'_, M>,
        out: &mut OdPlan,
        cancel: &C,
    ) -> Result<EconStats, SolveError> {
        let commute = &econ.cfg.commute;
        let pay = |j: usize| econ.workplace_econ.get(j).copied().unwrap_or_default();
        let mut transit = std::mem::take(&mut self.econ_transit);
        let mut rank = |ri: u32, wj: u32, tag: u8| -> f32 {
            let (Some(r), Some(w)) = (residences.get(ri as usize), workplaces.get(wj as usize))
            else {
                return f32::NEG_INFINITY;
            };
            let wealth = Wealth::from_index(tag);
            let e = pay(wj as usize);
            job_score(r, w, &e, wealth, econ.model, commute, &mut transit)
                .map_or(f32::NEG_INFINITY, |(_, u)| u)
        };
        let mut solve_cfg = *cfg;
        if econ.cfg.candidates > 0 {
            solve_cfg.candidates = econ.cfg.candidates;
        }
        let result = self.solve_layers(
            residences,
            workplaces,
            schools,
            sources,
            sinks,
            &solve_cfg,
            out,
            Some(&mut rank),
            cancel,
        );
        if let Err(e) = result {
            self.econ_transit = transit;
            return Err(e);
        }
        let mut stats = EconStats::default();
        for a in &self.work {
            let (Some(r), Some(w)) = (
                residences.get(a.sup as usize),
                workplaces.get(a.dem as usize),
            ) else {
                continue;
            };
            let wealth = Wealth::from_index(a.tag);
            let wi = wealth.index();
            let q = u64::from(a.qty);
            stats.matched[wi] += q;
            match job_score(
                r,
                w,
                &pay(a.dem as usize),
                wealth,
                econ.model,
                commute,
                &mut transit,
            ) {
                Some((choice, u)) => {
                    stats.mode_workers[wi][choice.mode.index()] += q;
                    stats.net_utility[wi] += f64::from(u) * f64::from(a.qty);
                }
                None => stats.no_mode_workers[wi] += q,
            }
        }
        self.econ_transit = transit;
        Ok(stats)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::EdgeHandle;
    use crate::od_matcher::{BuildingHandle, EducationTier, IncrementalOd, OdDelta, WorkplaceKind};

    fn bh(slot: u32) -> BuildingHandle {
        BuildingHandle {
            slot,
            generation: 1,
        }
    }

    fn res(slot: u32, x: i32, workers: [u32; 3], education: EducationTier) -> Residence {
        Residence {
            id: bh(slot),
            edge: EdgeHandle::INVALID,
            pos: [x, 0],
            workers,
            education,
            students: 0,
        }
    }

    fn wp(slot: u32, x: i32, jobs: [u32; 3], kind: WorkplaceKind, educated: bool) -> Workplace {
        Workplace {
            id: bh(slot),
            edge: EdgeHandle::INVALID,
            pos: [x, 0],
            jobs,
            kind,
            requires_educated: educated,
        }
    }

    fn solve_econ<M: CommuteModel + ?Sized>(
        residences: &[Residence],
        workplaces: &[Workplace],
        pay: &[WorkplaceEcon],
        model: &M,
        plan: &mut OdPlan,
    ) -> EconStats {
        let cfg = EconMatchConfig::default();
        let inputs = EconInputs {
            workplace_econ: pay,
            model,
            cfg: &cfg,
        };
        let r = OdMatcher::new().solve_with_economics(
            residences,
            workplaces,
            &[],
            &[],
            &[],
            &OdConfig::default(),
            &inputs,
            plan,
            &|| false,
        );
        r.unwrap_or_default()
    }

    fn sent(plan: &OdPlan, row: u32, target: BuildingHandle) -> u32 {
        plan.morning
            .splits_for(row)
            .iter()
            .filter(|s| s.target == target)
            .map(|s| s.quota)
            .sum()
    }

    #[test]
    fn requires_educated_jobs_keep_priority() {
        // The uneducated house sits next to the plant, and the plant pays
        // less than the nearby shop: educated workers must still staff it.
        let residences = [
            res(0, 8000, [0, 20, 0], EducationTier::Uneducated),
            res(1, 0, [0, 20, 0], EducationTier::University),
        ];
        let workplaces = [
            wp(10, 8100, [0, 15, 0], WorkplaceKind::NuclearPlant, true),
            wp(11, 200, [0, 30, 0], WorkplaceKind::Commercial, false),
        ];
        let pay = [
            WorkplaceEcon::uniform(60.0, 0.0),
            WorkplaceEcon::uniform(120.0, 0.0),
        ];
        let mut plan = OdPlan::default();
        let s = solve_econ(
            &residences,
            &workplaces,
            &pay,
            &DistanceCommuteModel::default(),
            &mut plan,
        );
        assert_eq!(plan.stats.educated_jobs_by_educated, 15);
        assert_eq!(plan.stats.educated_jobs_by_uneducated, 0);
        assert_eq!(sent(&plan, 1, bh(10)), 15);
        assert_eq!(plan.stats.workers_matched, 40);
        assert_eq!(s.matched[1], 40);
    }

    #[test]
    fn higher_salary_pulls_workers_farther() {
        let residences = [res(0, 0, [0, 20, 0], EducationTier::University)];
        let workplaces = [
            wp(10, 500, [0, 20, 0], WorkplaceKind::Industrial, false),
            wp(11, 6000, [0, 20, 0], WorkplaceKind::Industrial, false),
        ];
        // Distance-only matching takes the nearest factory.
        let mut plan = OdPlan::default();
        OdMatcher::new().solve(
            &residences,
            &workplaces,
            &[],
            &[],
            &[],
            &OdConfig::default(),
            &mut plan,
        );
        assert_eq!(sent(&plan, 0, bh(10)), 20);
        // Economics: the far factory pays enough to cover the longer drive.
        let pay = [
            WorkplaceEcon::uniform(80.0, 0.0),
            WorkplaceEcon::uniform(200.0, 0.0),
        ];
        let s = solve_econ(
            &residences,
            &workplaces,
            &pay,
            &DistanceCommuteModel::default(),
            &mut plan,
        );
        assert_eq!(sent(&plan, 0, bh(11)), 20);
        assert!(s.net_utility[1] > 0.0);
        // A small premium does not: the commute eats it.
        let pay = [
            WorkplaceEcon::uniform(80.0, 0.0),
            WorkplaceEcon::uniform(81.0, 0.0),
        ];
        solve_econ(
            &residences,
            &workplaces,
            &pay,
            &DistanceCommuteModel::default(),
            &mut plan,
        );
        assert_eq!(sent(&plan, 0, bh(10)), 20);
        // Neither does a big salary eaten by downtown parking.
        let pay = [
            WorkplaceEcon::uniform(80.0, 0.0),
            WorkplaceEcon::uniform(100.0, 30.0),
        ];
        solve_econ(
            &residences,
            &workplaces,
            &pay,
            &DistanceCommuteModel::default(),
            &mut plan,
        );
        assert_eq!(sent(&plan, 0, bh(10)), 20);
    }

    #[test]
    fn overqualified_workers_fill_ordinary_jobs() {
        // 30 graduates, 10 specialist jobs, 20 shop / factory jobs: the
        // surplus must staff the ordinary buildings instead of idling.
        let residences = [res(0, 0, [30, 0, 0], EducationTier::University)];
        let workplaces = [
            wp(10, 3000, [10, 0, 0], WorkplaceKind::HighTech, true),
            wp(11, 1000, [12, 0, 0], WorkplaceKind::Commercial, false),
            wp(12, 2000, [8, 0, 0], WorkplaceKind::Industrial, false),
        ];
        let pay = [
            WorkplaceEcon::uniform(150.0, 0.0),
            WorkplaceEcon::uniform(50.0, 0.0),
            WorkplaceEcon::uniform(55.0, 0.0),
        ];
        let mut plan = OdPlan::default();
        let s = solve_econ(
            &residences,
            &workplaces,
            &pay,
            &DistanceCommuteModel::default(),
            &mut plan,
        );
        assert_eq!(sent(&plan, 0, bh(10)), 10);
        assert_eq!(sent(&plan, 0, bh(11)), 12);
        assert_eq!(sent(&plan, 0, bh(12)), 8);
        assert_eq!(plan.stats.unmatched_by_wealth, [0, 0, 0]);
        assert_eq!(s.matched[0], 30);
    }

    /// Downtown jobs reachable by car (jammed, paid parking) or by every
    /// city bus; uptown jobs only by a quality streetcar.
    fn bus_city(
        _: &Residence,
        w: &Workplace,
        e: &WorkplaceEcon,
        transit: &mut Vec<TransitOption>,
    ) -> Option<CarOption> {
        let bus = |mode| TransitOption {
            mode,
            walk_min: 2.0,
            wait_min: 1.0,
            ride_min: 5.0,
            headway_min: 2.0,
            load_frac: 0.2,
            fare: 0.5,
            drive_access_min: 0.0,
            access_dist_km: 0.0,
        };
        transit.push(bus(CommuteMode::ShuttleBus));
        transit.push(bus(CommuteMode::MunicipalCoach));
        transit.push(TransitOption {
            drive_access_min: 3.0,
            access_dist_km: 1.0,
            ..bus(CommuteMode::ParkAndRideCoach)
        });
        if w.pos[1] > 0 {
            transit.push(TransitOption {
                mode: CommuteMode::Streetcar,
                walk_min: 4.0,
                wait_min: 2.0,
                ride_min: 20.0,
                headway_min: 5.0,
                load_frac: 0.45,
                fare: 4.0,
                drive_access_min: 0.0,
                access_dist_km: 0.0,
            });
        }
        Some(CarOption {
            drive_min: 240.0,
            dist_km: 15.0,
            parking_fee: e.parking_fee,
        })
    }

    #[test]
    fn w3_city_bus_share_is_zero_through_the_matcher() {
        let residences = [
            res(0, 0, [40, 40, 40], EducationTier::University),
            res(1, 300, [10, 10, 25], EducationTier::HighSchool),
        ];
        let mut uptown = wp(11, 900, [0, 30, 30], WorkplaceKind::Commercial, false);
        uptown.pos[1] = 500;
        let workplaces = [
            wp(10, 600, [60, 30, 30], WorkplaceKind::Commercial, false),
            uptown,
        ];
        let pay = [WorkplaceEcon::uniform(150.0, 80.0); 2];
        let mut plan = OdPlan::default();
        let s = solve_econ(&residences, &workplaces, &pay, &bus_city, &mut plan);
        assert_eq!(s.matched[2], 60);
        for m in CommuteMode::ALL.into_iter().filter(|m| m.is_city_bus()) {
            assert_eq!(s.mode_workers[2][m.index()], 0, "W3 rode {m:?}");
            assert_eq!(s.mode_share(Wealth::W3, m), 0.0);
        }
        // W3 drives downtown or rides the quality streetcar uptown...
        let w3 = s.mode_workers[2];
        assert_eq!(
            w3[CommuteMode::Car.index()] + w3[CommuteMode::Streetcar.index()],
            60
        );
        assert!(w3[CommuteMode::Streetcar.index()] > 0);
        // ...while W1 happily takes the bus.
        let w1_bus: u64 = CommuteMode::ALL
            .into_iter()
            .filter(|m| m.is_city_bus())
            .map(|m| s.mode_workers[0][m.index()])
            .sum();
        assert_eq!(w1_bus, s.matched[0]);
    }

    #[test]
    fn economics_solve_is_deterministic_and_cancellable() {
        let residences: Vec<Residence> = (0..40)
            .map(|i| {
                let edu = [
                    EducationTier::Uneducated,
                    EducationTier::HighSchool,
                    EducationTier::University,
                ][i as usize % 3];
                res(i, (i as i32) * 137 % 5000, [7, 5, 3], edu)
            })
            .collect();
        let workplaces: Vec<Workplace> = (0..12)
            .map(|j| {
                let edu = j % 4 == 0;
                wp(
                    100 + j,
                    (j as i32) * 431 % 6000,
                    [25, 18, 10],
                    WorkplaceKind::Industrial,
                    edu,
                )
            })
            .collect();
        let pay: Vec<WorkplaceEcon> = (0..12)
            .map(|j| WorkplaceEcon::uniform(40.0 + (j as f32) * 7.0, (j % 3) as f32 * 5.0))
            .collect();
        let mut a = OdPlan::default();
        let mut b = OdPlan::default();
        let sa = solve_econ(
            &residences,
            &workplaces,
            &pay,
            &DistanceCommuteModel::default(),
            &mut a,
        );
        let sb = solve_econ(
            &residences,
            &workplaces,
            &pay,
            &DistanceCommuteModel::default(),
            &mut b,
        );
        assert_eq!(a.morning.all(), b.morning.all());
        assert_eq!(a.evening.all(), b.evening.all());
        assert_eq!(sa, sb);
        assert_eq!(a.stats.workers_matched, a.morning.total_quota());
        // Cancelling leaves the previous plan untouched.
        let before = a.morning.all().to_vec();
        let epoch = a.epoch;
        let cfg = EconMatchConfig::default();
        let inputs = EconInputs {
            workplace_econ: &pay,
            model: &DistanceCommuteModel::default(),
            cfg: &cfg,
        };
        let r = OdMatcher::new().solve_with_economics(
            &residences,
            &workplaces,
            &[],
            &[],
            &[],
            &OdConfig::default(),
            &inputs,
            &mut a,
            &|| true,
        );
        assert_eq!(r, Err(SolveError::Cancelled));
        assert_eq!(a.morning.all(), &before[..]);
        assert_eq!(a.epoch, epoch);
    }

    #[test]
    fn economics_plan_persists_through_incremental_deltas() {
        let residences = [
            res(0, 0, [0, 20, 0], EducationTier::University),
            res(1, 7000, [0, 10, 0], EducationTier::Uneducated),
        ];
        let workplaces = [
            wp(10, 500, [0, 20, 0], WorkplaceKind::Industrial, false),
            wp(11, 6000, [0, 20, 0], WorkplaceKind::Industrial, false),
        ];
        let pay = [
            WorkplaceEcon::uniform(80.0, 0.0),
            WorkplaceEcon::uniform(200.0, 0.0),
        ];
        let cfg = EconMatchConfig::default();
        let inputs = EconInputs {
            workplace_econ: &pay,
            model: &DistanceCommuteModel::default(),
            cfg: &cfg,
        };
        let mut inc = IncrementalOd::new(OdConfig::default());
        let r =
            inc.rebuild_with_economics(&residences, &workplaces, &[], &[], &[], &inputs, &|| false);
        assert!(r.is_ok());
        let far = inc.plan().morning.splits_for(0).to_vec();
        assert!(far.iter().any(|s| s.target == bh(11) && s.quota > 0));
        // A new house elsewhere does not move the existing commutes.
        let delta = OdDelta {
            residences: vec![res(2, 300, [0, 5, 0], EducationTier::HighSchool)],
            ..OdDelta::default()
        };
        assert!(inc.apply_delta(&delta, &|| false).is_ok());
        assert_eq!(inc.plan().morning.splits_for(0), &far[..]);
        assert!(inc.verify().is_ok());
    }
}
