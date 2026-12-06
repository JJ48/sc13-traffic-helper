//! 3-tier education, worker-carried industrial tech and the earned-wealth
//! residential pull.
//!
//! The model follows the game's own `R` / `C` / `I` zoning: there are no
//! Office or High-Tech zones. Industrial buildings upgrade Tech 1 -> Tech 2
//! -> Tech 3 from the education of the workers who actually commute to them.
//!
//! * [`SchoolTier`]: Grade School, High School and College / University
//!   have separate seat pools and separate age bands
//!   ([`enroll_by_tier`]), so a University never takes a Grade School or
//!   High School seat (or student). Each tier has its own commute modes
//!   ([`SchoolTier::allowed_modes`]).
//! * [`project_workforce_pyramid`]: the natural education funnel (`~95%`
//!   Grade School, `~80%` of those finish High School, College by wealth
//!   `~25% / ~50% / ~80%`). Even with seats for everyone it keeps a healthy
//!   entry-level share (about 20% Basic / 45% High School / 35% College),
//!   so full school coverage never collapses the low-skill workforce.
//! * [`compute_industrial_tech_level`]: a smooth tech score and tier from
//!   the education mix of the *delivered* commuters
//!   ([`delivered_education_mix`] reads it from an [`OdPlan`]). There is no
//!   campus proximity radius anywhere in the model.
//! * [`evaluate_wealth_upgrade`]: `W2` / `W3` residential upgrades need
//!   *both* land value and positive high-paying job demand (local jobs,
//!   regional commuter openings and a small seed allowance, so `W2` / `W3`
//!   commercial never deadlocks on chicken-and-egg).
//!
//! All functions are pure and allocation-free.

use crate::commute_econ::CommuteMode;
use crate::od_matcher::{EducationTier, OdPlan, Residence, Wealth};

/// A school tier.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum SchoolTier {
    /// Grade School (primary).
    GradeSchool = 0,
    /// High School.
    HighSchool = 1,
    /// Community College or University.
    CollegeOrUniversity = 2,
}

impl SchoolTier {
    /// All tiers, lowest first.
    pub const ALL: [Self; 3] = [
        Self::GradeSchool,
        Self::HighSchool,
        Self::CollegeOrUniversity,
    ];

    /// Array index of the tier.
    #[must_use]
    pub const fn index(self) -> usize {
        self as usize
    }

    /// Modes students of this tier commute with: Walk / School Bus for Grade
    /// and High School; Walk / Streetcar / Subway / Municipal Coach / Car for
    /// College and University.
    #[must_use]
    pub const fn allowed_modes(self) -> &'static [CommuteMode] {
        match self {
            Self::GradeSchool | Self::HighSchool => &[CommuteMode::Walk, CommuteMode::SchoolBus],
            Self::CollegeOrUniversity => &[
                CommuteMode::Walk,
                CommuteMode::Streetcar,
                CommuteMode::Subway,
                CommuteMode::MunicipalCoach,
                CommuteMode::Car,
            ],
        }
    }

    /// `true` if students of this tier may use `mode`.
    #[must_use]
    pub fn allows_mode(self, mode: CommuteMode) -> bool {
        self.allowed_modes().contains(&mode)
    }

    /// Education tier of workers who finished this school (Grade School
    /// graduates are still entry-level).
    #[must_use]
    pub const fn graduate_education(self) -> EducationTier {
        match self {
            Self::GradeSchool => EducationTier::Uneducated,
            Self::HighSchool => EducationTier::HighSchool,
            Self::CollegeOrUniversity => EducationTier::University,
        }
    }
}

/// Seat capacity per school tier (separate pools).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SchoolSeats {
    /// Grade School seats.
    pub grade_school: u32,
    /// High School seats.
    pub high_school: u32,
    /// College and University seats.
    pub college: u32,
}

impl SchoolSeats {
    /// Seats of `tier`.
    #[must_use]
    pub const fn of(&self, tier: SchoolTier) -> u32 {
        match tier {
            SchoolTier::GradeSchool => self.grade_school,
            SchoolTier::HighSchool => self.high_school,
            SchoolTier::CollegeOrUniversity => self.college,
        }
    }
}

/// Enrolment per tier from applicants per tier (index = [`SchoolTier`]).
///
/// Each tier only admits its own age band into its own seats: spare
/// University seats never absorb Grade School or High School students, and
/// a full Grade School never borrows High School seats.
#[must_use]
pub fn enroll_by_tier(applicants: [u32; 3], seats: &SchoolSeats) -> [u32; 3] {
    let mut out = [0u32; 3];
    for t in SchoolTier::ALL {
        out[t.index()] = applicants[t.index()].min(seats.of(t));
    }
    out
}

/// Youths of one wealth tier reaching working age (one cohort per period).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HouseholdCohort {
    /// Wealth tier of the households.
    pub wealth: Wealth,
    /// Youths in the cohort.
    pub youths: u32,
}

/// Natural education funnel rates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EducationFunnelConfig {
    /// Share of youths that attend Grade School when seats exist.
    pub grade_school_enrollment: f64,
    /// Share of Grade School pupils that enrol in and finish High School.
    pub high_school_completion: f64,
    /// Share of High School graduates that go on to College / University,
    /// per wealth tier (selective enrolment).
    pub college_rate: [f64; 3],
}

impl Default for EducationFunnelConfig {
    fn default() -> Self {
        Self {
            grade_school_enrollment: 0.95,
            high_school_completion: 0.80,
            college_rate: [0.25, 0.50, 0.80],
        }
    }
}

/// Projected workforce by education.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct WorkforcePyramid {
    /// Workers per `[wealth][education]` (education index =
    /// [`EducationTier`] as `usize`).
    pub by_wealth: [[f64; 3]; 3],
    /// Workers per education tier (Basic, High School, College+Uni).
    pub totals: [f64; 3],
    /// Students enrolled per [`SchoolTier`].
    pub enrolled: [f64; 3],
}

impl WorkforcePyramid {
    /// All workers.
    #[must_use]
    pub fn workforce(&self) -> f64 {
        self.totals.iter().sum()
    }

    /// Share of each education tier (zeros for an empty workforce).
    #[must_use]
    pub fn shares(&self) -> [f64; 3] {
        let n = self.workforce();
        if n <= 0.0 {
            return [0.0; 3];
        }
        self.totals.map(|t| t / n)
    }
}

/// Fills `demand` proportionally into `seats` (never above demand).
fn fill(demand: &[f64; 3], seats: u32) -> [f64; 3] {
    let total: f64 = demand.iter().sum();
    let ratio = if total > 0.0 {
        (f64::from(seats) / total).min(1.0)
    } else {
        0.0
    };
    demand.map(|d| d * ratio)
}

/// Projects the steady-state workforce education mix of `households`.
///
/// Per wealth tier: Grade School pupils `= youths * grade_school_enrollment`,
/// High School graduates `= pupils * high_school_completion`, College
/// graduates `= HS graduates * college_rate[wealth]`, each capped by its own
/// tier's seats (shared proportionally across wealth tiers when short).
/// Youths without a High School diploma are Basic workers.
#[must_use]
pub fn project_workforce_pyramid(
    households: &[HouseholdCohort],
    school_seats: &SchoolSeats,
    cfg: &EducationFunnelConfig,
) -> WorkforcePyramid {
    let mut youths = [0f64; 3];
    for h in households {
        youths[h.wealth.index()] += f64::from(h.youths);
    }
    let rate = |r: f64| {
        if r.is_finite() {
            r.clamp(0.0, 1.0)
        } else {
            0.0
        }
    };
    let grade = fill(
        &youths.map(|y| y * rate(cfg.grade_school_enrollment)),
        school_seats.grade_school,
    );
    let high = fill(
        &grade.map(|g| g * rate(cfg.high_school_completion)),
        school_seats.high_school,
    );
    let mut college_demand = [0f64; 3];
    for w in Wealth::ALL {
        let wi = w.index();
        college_demand[wi] = high[wi] * rate(cfg.college_rate[wi]);
    }
    let college = fill(&college_demand, school_seats.college);
    let mut out = WorkforcePyramid::default();
    for w in Wealth::ALL {
        let wi = w.index();
        let row = [youths[wi] - high[wi], high[wi] - college[wi], college[wi]];
        out.by_wealth[wi] = row;
        for (t, v) in out.totals.iter_mut().zip(row) {
            *t += v;
        }
    }
    out.enrolled = [grade.iter().sum(), high.iter().sum(), college.iter().sum()];
    out
}

/// Industrial tech tier (Industrial zones upgrade in place).
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum TechLevel {
    /// Tech 1: dirty industry.
    #[default]
    Tech1Dirty = 0,
    /// Tech 2: manufacturing.
    Tech2Manufacturing = 1,
    /// Tech 3: high tech.
    Tech3HighTech = 2,
}

/// Tech-score settings.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TechConfig {
    /// Score contribution of a High School worker (Basic = 0).
    pub high_school_weight: f32,
    /// Score contribution of a University worker.
    pub university_weight: f32,
    /// Score at which Tech 2 is reached.
    pub tech2_threshold: f32,
    /// Score at which Tech 3 is reached.
    pub tech3_threshold: f32,
    /// Margin below a threshold before [`step_tech_level`] downgrades.
    pub hysteresis: f32,
    /// Fewer delivered workers than this keep a building at Tech 1.
    pub min_workers: u64,
}

impl Default for TechConfig {
    fn default() -> Self {
        Self {
            high_school_weight: 0.5,
            university_weight: 1.0,
            tech2_threshold: 0.35,
            tech3_threshold: 0.65,
            hysteresis: 0.05,
            min_workers: 1,
        }
    }
}

/// Smooth tech score in `0..=1` and its tier, strictly from the workers
/// that actually commute to the building.
#[must_use]
#[allow(clippy::cast_precision_loss)]
pub fn compute_industrial_tech_level(
    workers_uneducated: u64,
    workers_high_school: u64,
    workers_university: u64,
    cfg: &TechConfig,
) -> (f32, TechLevel) {
    let total = workers_uneducated
        .saturating_add(workers_high_school)
        .saturating_add(workers_university);
    if total == 0 || total < cfg.min_workers {
        return (0.0, TechLevel::Tech1Dirty);
    }
    let n = total as f32;
    let score = (cfg.high_school_weight * workers_high_school as f32
        + cfg.university_weight * workers_university as f32)
        / n;
    let score = if score.is_finite() {
        score.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let level = if score >= cfg.tech3_threshold {
        TechLevel::Tech3HighTech
    } else if score >= cfg.tech2_threshold {
        TechLevel::Tech2Manufacturing
    } else {
        TechLevel::Tech1Dirty
    };
    (score, level)
}

/// Next tier from `prev` and a new score: upgrades at the threshold,
/// downgrades only `hysteresis` below it (no flicker at the boundary).
#[must_use]
pub fn step_tech_level(prev: TechLevel, score: f32, cfg: &TechConfig) -> TechLevel {
    let up = if score >= cfg.tech3_threshold {
        TechLevel::Tech3HighTech
    } else if score >= cfg.tech2_threshold {
        TechLevel::Tech2Manufacturing
    } else {
        TechLevel::Tech1Dirty
    };
    if up >= prev {
        return up;
    }
    let h = cfg.hysteresis.max(0.0);
    let down = if score >= cfg.tech3_threshold - h {
        TechLevel::Tech3HighTech
    } else if score >= cfg.tech2_threshold - h {
        TechLevel::Tech2Manufacturing
    } else {
        TechLevel::Tech1Dirty
    };
    down.min(prev)
}

/// Workers per education tier that `plan` delivers to workplace row
/// `workplace_row` (read from the evening table, whose targets are the
/// residences the workers live in). Splits whose residence no longer
/// matches `residences` are skipped.
#[must_use]
pub fn delivered_education_mix(
    plan: &OdPlan,
    residences: &[Residence],
    workplace_row: u32,
) -> [u64; 3] {
    let mut out = [0u64; 3];
    for s in plan.evening.splits_for(workplace_row) {
        if let Some(r) = residences.get(s.target_index as usize)
            && r.id == s.target
        {
            out[r.education as usize] += u64::from(s.quota);
        }
    }
    out
}

/// Settings of the earned-wealth residential pull.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WealthUpgradeConfig {
    /// Land value (`0..=1`) needed to upgrade *into* each tier.
    pub land_value_threshold: [f32; 3],
    /// High-paying jobs assumed open per tier with no employer yet (lets
    /// the first `W2` / `W3` households and shops appear together).
    pub seed_allowance: [u32; 3],
    /// Job demand at which the pull reaches half strength.
    pub pull_softness: f32,
}

impl Default for WealthUpgradeConfig {
    fn default() -> Self {
        Self {
            land_value_threshold: [0.0, 0.45, 0.75],
            seed_allowance: [0, 40, 20],
            pull_softness: 20.0,
        }
    }
}

/// Inputs of one residential upgrade check.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WealthUpgradeInputs {
    /// Current wealth tier of the building.
    pub current: Wealth,
    /// Land value at the building (`0..=1`).
    pub land_value: f32,
    /// Workers per tier already living in the city (they hold or seek the
    /// tier's jobs).
    pub resident_workers: [u32; 3],
    /// Jobs per tier offered by local workplaces.
    pub local_jobs: [u32; 3],
    /// Jobs per tier reachable by regional commuting.
    pub regional_openings: [u32; 3],
}

/// Result of one residential upgrade check.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WealthUpgrade {
    /// Tier the building would upgrade into (`None` at `W3`).
    pub target: Option<Wealth>,
    /// Land value is high enough for `target`.
    pub land_ok: bool,
    /// Open `target`-tier jobs: local + regional + seed - resident workers.
    pub job_demand: i64,
    /// The upgrade may happen (land value *and* positive job demand).
    pub allowed: bool,
    /// Soft pull strength in `0..=1` (0 when not allowed).
    pub pull: f32,
}

/// Soft earned-wealth pull: may the building upgrade one tier, and how
/// strongly is it pulled?
///
/// High land value alone never creates `W2` / `W3` households: without
/// open jobs of the target tier (beyond the seed allowance) the upgrade is
/// refused, which stops unemployed mansion spam.
#[must_use]
#[allow(clippy::cast_precision_loss)]
pub fn evaluate_wealth_upgrade(
    inputs: &WealthUpgradeInputs,
    cfg: &WealthUpgradeConfig,
) -> WealthUpgrade {
    let target = match inputs.current {
        Wealth::W1 => Some(Wealth::W2),
        Wealth::W2 => Some(Wealth::W3),
        Wealth::W3 => None,
    };
    let Some(t) = target else {
        return WealthUpgrade {
            target: None,
            land_ok: false,
            job_demand: 0,
            allowed: false,
            pull: 0.0,
        };
    };
    let ti = t.index();
    let threshold = cfg.land_value_threshold[ti];
    let land = if inputs.land_value.is_finite() {
        inputs.land_value
    } else {
        0.0
    };
    let land_ok = land >= threshold;
    let job_demand = i64::from(inputs.local_jobs[ti])
        + i64::from(inputs.regional_openings[ti])
        + i64::from(cfg.seed_allowance[ti])
        - i64::from(inputs.resident_workers[ti]);
    let allowed = land_ok && job_demand > 0;
    let pull = if allowed {
        let d = job_demand as f32;
        let jobs = d / (d + cfg.pull_softness.max(1e-3));
        let span = (1.0 - threshold).max(1e-3);
        let land_part = 0.25 + 0.75 * ((land - threshold) / span).clamp(0.0, 1.0);
        (jobs * land_part).clamp(0.0, 1.0)
    } else {
        0.0
    };
    WealthUpgrade {
        target,
        land_ok,
        job_demand,
        allowed,
        pull,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::EdgeHandle;
    use crate::od_matcher::{
        BuildingHandle, OdConfig, OdMatcher, School, Workplace, WorkplaceKind,
    };

    fn cohorts(w1: u32, w2: u32, w3: u32) -> [HouseholdCohort; 3] {
        [
            HouseholdCohort {
                wealth: Wealth::W1,
                youths: w1,
            },
            HouseholdCohort {
                wealth: Wealth::W2,
                youths: w2,
            },
            HouseholdCohort {
                wealth: Wealth::W3,
                youths: w3,
            },
        ]
    }

    const ALL_SEATS: SchoolSeats = SchoolSeats {
        grade_school: 1_000_000,
        high_school: 1_000_000,
        college: 1_000_000,
    };

    #[test]
    fn full_coverage_keeps_a_healthy_pyramid() {
        let cfg = EducationFunnelConfig::default();
        for h in [
            cohorts(450, 350, 200),
            cohorts(1000, 1000, 1000),
            cohorts(600, 300, 100),
        ] {
            let p = project_workforce_pyramid(&h, &ALL_SEATS, &cfg);
            let [basic, hs, uni] = p.shares();
            assert!((0.15..=0.25).contains(&basic), "basic share {basic}");
            assert!((0.33..=0.52).contains(&hs), "high-school share {hs}");
            assert!((0.25..=0.42).contains(&uni), "college share {uni}");
            let youths: f64 = h.iter().map(|c| f64::from(c.youths)).sum();
            assert!(
                (p.workforce() - youths).abs() < 1e-6,
                "every youth joins the workforce"
            );
        }
        // Typical mix: about 24 / 42 / 34.
        let p = project_workforce_pyramid(&cohorts(450, 350, 200), &ALL_SEATS, &cfg);
        let s = p.shares();
        assert!(
            (s[0] - 0.24).abs() < 0.01 && (s[1] - 0.42).abs() < 0.01 && (s[2] - 0.34).abs() < 0.01
        );
        // College is selective by wealth.
        let share = |w: usize| p.by_wealth[w][2] / p.by_wealth[w].iter().sum::<f64>();
        assert!(share(0) < share(1) && share(1) < share(2));
    }

    #[test]
    fn school_tiers_never_cannibalize_each_other() {
        let cfg = EducationFunnelConfig::default();
        let h = cohorts(500, 300, 200);
        let base = SchoolSeats {
            grade_school: 800,
            high_school: 500,
            college: 100,
        };
        let p = project_workforce_pyramid(&h, &base, &cfg);
        // A huge University adds no Grade School or High School places.
        let campus = project_workforce_pyramid(
            &h,
            &SchoolSeats {
                college: 100_000,
                ..base
            },
            &cfg,
        );
        assert_eq!(campus.enrolled[0], p.enrolled[0]);
        assert_eq!(campus.enrolled[1], p.enrolled[1]);
        assert!(campus.enrolled[2] > p.enrolled[2]);
        // Closing the High Schools does not touch Grade School enrolment,
        // and University seats cannot replace a High School diploma.
        let no_hs = project_workforce_pyramid(
            &h,
            &SchoolSeats {
                high_school: 0,
                college: 100_000,
                ..base
            },
            &cfg,
        );
        assert_eq!(no_hs.enrolled[0], p.enrolled[0]);
        assert_eq!(no_hs.enrolled[1], 0.0);
        assert_eq!(no_hs.enrolled[2], 0.0);
        assert_eq!(no_hs.shares()[0], 1.0);
        // Seat pools are capped per tier.
        assert!(p.enrolled[0] <= 800.0 && p.enrolled[1] <= 500.0 && p.enrolled[2] <= 100.0 + 1e-9);
        assert_eq!(
            enroll_by_tier(
                [900, 10, 5],
                &SchoolSeats {
                    grade_school: 100,
                    high_school: 0,
                    college: 10_000,
                }
            ),
            [100, 0, 5]
        );
    }

    #[test]
    fn school_mode_rules() {
        for t in [SchoolTier::GradeSchool, SchoolTier::HighSchool] {
            assert!(t.allows_mode(CommuteMode::Walk) && t.allows_mode(CommuteMode::SchoolBus));
            assert!(!t.allows_mode(CommuteMode::Car) && !t.allows_mode(CommuteMode::Subway));
        }
        let c = SchoolTier::CollegeOrUniversity;
        for m in [
            CommuteMode::Walk,
            CommuteMode::Streetcar,
            CommuteMode::Subway,
            CommuteMode::MunicipalCoach,
            CommuteMode::Car,
        ] {
            assert!(c.allows_mode(m));
        }
        assert!(!c.allows_mode(CommuteMode::SchoolBus));
        assert_eq!(c.graduate_education(), EducationTier::University);
    }

    fn bh(slot: u32) -> BuildingHandle {
        BuildingHandle {
            slot,
            generation: 1,
        }
    }

    fn house(slot: u32, x: i32, workers: u32, education: EducationTier) -> Residence {
        Residence {
            id: bh(slot),
            edge: EdgeHandle::INVALID,
            pos: [x, 0],
            workers: [workers, 0, 0],
            education,
            students: 0,
        }
    }

    #[test]
    fn distant_industry_upgrades_from_educated_commuters_only() {
        // The factory is 9 km from every house; a University sits right next
        // to it but must not matter.
        let factory = Workplace {
            id: bh(100),
            edge: EdgeHandle::INVALID,
            pos: [9000, 0],
            jobs: [100, 0, 0],
            kind: WorkplaceKind::Industrial,
            requires_educated: false,
        };
        let campus = School {
            id: bh(200),
            edge: EdgeHandle::INVALID,
            pos: [9050, 0],
            seats: 5000,
        };
        let tech = TechConfig::default();
        let mut m = OdMatcher::new();
        let mut plan = OdPlan::default();
        let mut level_for = |houses: &[Residence]| {
            m.solve(
                houses,
                &[factory],
                &[campus],
                &[],
                &[],
                &OdConfig::default(),
                &mut plan,
            );
            let mix = delivered_education_mix(&plan, houses, 0);
            assert_eq!(mix.iter().sum::<u64>(), 100);
            compute_industrial_tech_level(mix[0], mix[1], mix[2], &tech)
        };
        let t1 = level_for(&[house(0, 0, 100, EducationTier::Uneducated)]);
        assert_eq!(t1.1, TechLevel::Tech1Dirty);
        let t2 = level_for(&[
            house(0, 0, 20, EducationTier::Uneducated),
            house(1, 100, 80, EducationTier::HighSchool),
        ]);
        assert_eq!(t2.1, TechLevel::Tech2Manufacturing);
        let t3 = level_for(&[
            house(0, 0, 30, EducationTier::HighSchool),
            house(1, 100, 70, EducationTier::University),
        ]);
        assert_eq!(t3.1, TechLevel::Tech3HighTech);
        assert!(t1.0 < t2.0 && t2.0 < t3.0);
    }

    #[test]
    fn tech_level_score_and_hysteresis() {
        let c = TechConfig::default();
        assert_eq!(
            compute_industrial_tech_level(0, 0, 0, &c),
            (0.0, TechLevel::Tech1Dirty)
        );
        assert_eq!(
            compute_industrial_tech_level(0, 10, 0, &c).1,
            TechLevel::Tech2Manufacturing
        );
        assert_eq!(
            compute_industrial_tech_level(0, 0, 10, &c),
            (1.0, TechLevel::Tech3HighTech)
        );
        // Just under the Tech 3 threshold stays Tech 3 (hysteresis)...
        assert_eq!(
            step_tech_level(TechLevel::Tech3HighTech, 0.62, &c),
            TechLevel::Tech3HighTech
        );
        // ...but a real drop downgrades, and upgrades are immediate.
        assert_eq!(
            step_tech_level(TechLevel::Tech3HighTech, 0.5, &c),
            TechLevel::Tech2Manufacturing
        );
        assert_eq!(
            step_tech_level(TechLevel::Tech1Dirty, 0.9, &c),
            TechLevel::Tech3HighTech
        );
        assert_eq!(
            step_tech_level(TechLevel::Tech2Manufacturing, 0.1, &c),
            TechLevel::Tech1Dirty
        );
    }

    #[test]
    fn w3_pull_needs_jobs_not_just_land_value() {
        let cfg = WealthUpgradeConfig::default();
        let rich_land = |resident_w3: u32, local_w3: u32| WealthUpgradeInputs {
            current: Wealth::W2,
            land_value: 0.95,
            resident_workers: [500, 300, resident_w3],
            local_jobs: [500, 300, local_w3],
            regional_openings: [0; 3],
        };
        // Mansion spam: the seed is used up and there are no W3 jobs.
        let spam = evaluate_wealth_upgrade(&rich_land(200, 0), &cfg);
        assert!(spam.land_ok);
        assert!(!spam.allowed);
        assert_eq!(spam.pull, 0.0);
        // A brand-new rich district still seeds its first W3 households.
        let seed = evaluate_wealth_upgrade(&rich_land(0, 0), &cfg);
        assert!(seed.allowed && seed.pull > 0.0);
        assert_eq!(seed.job_demand, 20);
        // Once high-paying jobs exist, growth resumes (and pulls harder).
        let jobs = evaluate_wealth_upgrade(&rich_land(200, 400), &cfg);
        assert!(jobs.allowed && jobs.pull > seed.pull);
        // Regional commuter openings count too.
        let regional = evaluate_wealth_upgrade(
            &WealthUpgradeInputs {
                regional_openings: [0, 0, 300],
                ..rich_land(200, 0)
            },
            &cfg,
        );
        assert!(regional.allowed);
        // Jobs alone are not enough either: low land value blocks it.
        let cheap = evaluate_wealth_upgrade(
            &WealthUpgradeInputs {
                land_value: 0.3,
                ..rich_land(0, 400)
            },
            &cfg,
        );
        assert!(!cheap.land_ok && !cheap.allowed);
        // W3 is the top tier.
        let top = evaluate_wealth_upgrade(
            &WealthUpgradeInputs {
                current: Wealth::W3,
                ..rich_land(0, 400)
            },
            &cfg,
        );
        assert_eq!(top.target, None);
        assert!(!top.allowed);
    }

    #[test]
    fn w2_pull_seeds_mid_commercial_without_deadlock() {
        let cfg = WealthUpgradeConfig::default();
        let first = evaluate_wealth_upgrade(
            &WealthUpgradeInputs {
                current: Wealth::W1,
                land_value: 0.5,
                resident_workers: [300, 0, 0],
                local_jobs: [300, 0, 0],
                regional_openings: [0; 3],
            },
            &cfg,
        );
        assert_eq!(first.target, Some(Wealth::W2));
        assert!(first.allowed, "the W2 seed must break the chicken-and-egg");
    }
}
