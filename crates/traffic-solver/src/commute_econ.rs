//! Salary-vs-commute-cost economics and wealth-tiered mode choice.
//!
//! Every commute is scored with one urban-economics utility:
//!
//! ```text
//! Net Utility(job, mode) = salary - money_cost(mode) - VoT(wealth) * effective_time(mode)
//! ```
//!
//! * `money_cost` is literal out-of-pocket money: `fuel_cost_per_km * km +
//!   parking_fee` for a car (dense downtown zones charge parking, suburban
//!   lots are free), or `fare` plus the fuel of a drive-access leg for
//!   transit.
//! * `VoT` (value of time) is in Simoleons per *effective* commute hour.
//!   Effective time weights walking, waiting and crowded riding more than
//!   in-vehicle time, and adds a per-mode comfort (or stigma) constant.
//!
//! Locked gameplay rules per wealth tier (see [`CommuteEconConfig::default`]):
//!
//! * `W1` (low): low `VoT`, price-sensitive, tolerates walks, waits and
//!   crowds. It leaves the car for Walk / Shuttle Bus / Municipal Coach /
//!   Subway / Rail as soon as fuel plus parking eat the paycheck.
//! * `W2` (mid): balanced `VoT`. A high stigma on the local
//!   [`CommuteMode::ShuttleBus`] makes it a last resort (driving badly jammed
//!   *and* a short shuttle wait). Municipal Coach, Park-and-Ride Coach,
//!   Streetcar, Subway, Rail and Ferry are fine. Drives to free-parking
//!   suburbs.
//! * `W3` (high): high `VoT` and steep walk / wait / crowding weights. City
//!   buses ([`CommuteMode::is_city_bus`]) are a hard `0%` block that no
//!   config can lift. The Streetcar is quality-gated (short headway, low
//!   load, short walk). Fast, uncrowded Subway, Rail and Ferry are fine,
//!   including Park-and-Ride access; otherwise `W3` drives.
//!
//! All functions are pure, allocation-free and deterministic (ties keep the
//! first option: the car, then `transit` in slice order). Non-finite inputs
//! make an option ineligible instead of poisoning a comparison.

use crate::od_matcher::Wealth;

/// A commute mode.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum CommuteMode {
    /// Walking the whole way.
    Walk = 0,
    /// Local stop-every-block city bus.
    ShuttleBus = 1,
    /// Limited-stop municipal coach (city bus).
    MunicipalCoach = 2,
    /// Coach fed by a park-and-ride lot (city bus).
    ParkAndRideCoach = 3,
    /// Light rail / streetcar.
    Streetcar = 4,
    /// Subway.
    Subway = 5,
    /// Commuter / passenger rail.
    Rail = 6,
    /// Ferry.
    Ferry = 7,
    /// Private car.
    Car = 8,
    /// Yellow school bus: students only, never offered to workers.
    SchoolBus = 9,
}

impl CommuteMode {
    /// Number of modes.
    pub const COUNT: usize = 10;

    /// All modes, in index order.
    pub const ALL: [Self; Self::COUNT] = [
        Self::Walk,
        Self::ShuttleBus,
        Self::MunicipalCoach,
        Self::ParkAndRideCoach,
        Self::Streetcar,
        Self::Subway,
        Self::Rail,
        Self::Ferry,
        Self::Car,
        Self::SchoolBus,
    ];

    /// Array index of the mode.
    #[must_use]
    pub const fn index(self) -> usize {
        self as usize
    }

    /// City buses: Shuttle Bus, Municipal Coach and Park-and-Ride Coach.
    /// `W3` never rides one.
    #[must_use]
    pub const fn is_city_bus(self) -> bool {
        matches!(
            self,
            Self::ShuttleBus | Self::MunicipalCoach | Self::ParkAndRideCoach
        )
    }

    /// Fixed-guideway rapid transit (Subway, Rail, Ferry).
    #[must_use]
    pub const fn is_rapid_transit(self) -> bool {
        matches!(self, Self::Subway | Self::Rail | Self::Ferry)
    }
}

/// One non-car way to reach a job (Walk is a [`TransitOption`] too).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TransitOption {
    /// Mode of the main leg.
    pub mode: CommuteMode,
    /// Minutes on foot (access + egress; the whole trip for Walk).
    pub walk_min: f32,
    /// Expected minutes at the stop. The model never uses less than
    /// `headway_min * headway_wait_frac` (random arrivals).
    pub wait_min: f32,
    /// Minutes in the vehicle.
    pub ride_min: f32,
    /// Scheduled (or observed) headway in minutes.
    pub headway_min: f32,
    /// Vehicle load as a fraction of capacity (`0.0..`; above `1.0` is crush).
    pub load_frac: f32,
    /// Fare in Simoleons (high-quality lines may charge `§2`/`§3` fares).
    pub fare: f32,
    /// Minutes driving to a park-and-ride lot (0 = walk access).
    pub drive_access_min: f32,
    /// Kilometres of the access leg (fuel is charged when it is driven).
    pub access_dist_km: f32,
}

impl TransitOption {
    /// Walking the whole commute in `walk_min` minutes.
    #[must_use]
    pub const fn walk(walk_min: f32) -> Self {
        Self {
            mode: CommuteMode::Walk,
            walk_min,
            wait_min: 0.0,
            ride_min: 0.0,
            headway_min: 0.0,
            load_frac: 0.0,
            fare: 0.0,
            drive_access_min: 0.0,
            access_dist_km: 0.0,
        }
    }
}

/// Driving the whole commute.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CarOption {
    /// Door-to-door driving minutes (congested).
    pub drive_min: f32,
    /// Kilometres driven.
    pub dist_km: f32,
    /// Parking fee at the destination (`0` in suburban lots).
    pub parking_fee: f32,
}

/// Comfort and value-of-time profile of one wealth tier.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WealthProfile {
    /// Value of time in Simoleons per effective commute hour.
    pub vot_per_hour: f32,
    /// Effective minutes per walking minute.
    pub walk_weight: f32,
    /// Effective minutes per waiting minute.
    pub wait_weight: f32,
    /// Effective minutes per in-vehicle transit minute (uncrowded).
    pub ride_weight: f32,
    /// Effective minutes per driving minute (main trip and P&R access).
    pub drive_weight: f32,
    /// Load above which crowding starts to hurt.
    pub crowding_threshold: f32,
    /// Extra ride-time multiplier per unit of load above the threshold.
    pub crowding_weight: f32,
    /// Longest acceptable walk in minutes (longer options are ineligible).
    pub max_walk_min: f32,
    /// Constant comfort / stigma penalty per mode, in effective minutes.
    pub mode_penalty_min: [f32; CommuteMode::COUNT],
    /// Modes this tier may use at all (`W3` city buses stay blocked even
    /// when set).
    pub mode_allowed: [bool; CommuteMode::COUNT],
}

/// Commute-economics settings.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CommuteEconConfig {
    /// Out-of-pocket fuel (plus wear) cost per car kilometre.
    pub fuel_cost_per_km: f32,
    /// Minimum expected wait as a fraction of the headway.
    pub headway_wait_frac: f32,
    /// Profiles of `W1`, `W2`, `W3`.
    pub profiles: [WealthProfile; 3],
    /// `W3` rides a Streetcar only at or below this headway (minutes).
    pub w3_max_streetcar_headway: f32,
    /// `W3` rides a Streetcar only at or below this load.
    pub w3_max_streetcar_load: f32,
    /// `W3` rides a Streetcar only at or below this walk (minutes).
    pub w3_max_walk_min: f32,
}

/// Builds a per-mode array from `(mode, value)` pairs over a default.
const fn per_mode<T: Copy>(default: T, set: &[(CommuteMode, T)]) -> [T; CommuteMode::COUNT] {
    let mut out = [default; CommuteMode::COUNT];
    let mut i = 0;
    while i < set.len() {
        out[set[i].0.index()] = set[i].1;
        i += 1;
    }
    out
}

impl Default for CommuteEconConfig {
    fn default() -> Self {
        use CommuteMode as M;
        // Workers never ride the school bus.
        let workers = per_mode(true, &[(M::SchoolBus, false)]);
        let w1 = WealthProfile {
            vot_per_hour: 6.0,
            walk_weight: 1.2,
            wait_weight: 1.3,
            ride_weight: 1.0,
            drive_weight: 1.0,
            crowding_threshold: 0.6,
            crowding_weight: 0.5,
            max_walk_min: 40.0,
            mode_penalty_min: per_mode(
                0.0,
                &[
                    (M::ShuttleBus, 2.0),
                    (M::MunicipalCoach, 2.0),
                    (M::ParkAndRideCoach, 2.0),
                ],
            ),
            mode_allowed: workers,
        };
        let w2 = WealthProfile {
            vot_per_hour: 18.0,
            walk_weight: 1.8,
            wait_weight: 2.0,
            ride_weight: 1.0,
            drive_weight: 1.0,
            crowding_threshold: 0.6,
            crowding_weight: 1.5,
            max_walk_min: 25.0,
            mode_penalty_min: per_mode(
                0.0,
                &[
                    // Stigma: the local shuttle is a last resort.
                    (M::ShuttleBus, 60.0),
                    (M::MunicipalCoach, 4.0),
                    (M::ParkAndRideCoach, 4.0),
                    (M::Streetcar, 2.0),
                    (M::Subway, 2.0),
                    (M::Rail, 2.0),
                ],
            ),
            mode_allowed: workers,
        };
        let w3 = WealthProfile {
            vot_per_hour: 60.0,
            walk_weight: 3.0,
            wait_weight: 3.0,
            ride_weight: 1.0,
            drive_weight: 1.0,
            crowding_threshold: 0.6,
            crowding_weight: 4.0,
            max_walk_min: 15.0,
            mode_penalty_min: per_mode(
                0.0,
                &[(M::Streetcar, 4.0), (M::Subway, 3.0), (M::Rail, 3.0)],
            ),
            mode_allowed: per_mode(
                true,
                &[
                    (M::SchoolBus, false),
                    (M::ShuttleBus, false),
                    (M::MunicipalCoach, false),
                    (M::ParkAndRideCoach, false),
                ],
            ),
        };
        Self {
            fuel_cost_per_km: 0.6,
            headway_wait_frac: 0.5,
            profiles: [w1, w2, w3],
            w3_max_streetcar_headway: 10.0,
            w3_max_streetcar_load: 0.70,
            w3_max_walk_min: 8.0,
        }
    }
}

impl CommuteEconConfig {
    /// Profile of `wealth`.
    #[must_use]
    pub fn profile(&self, wealth: Wealth) -> &WealthProfile {
        &self.profiles[wealth.index()]
    }
}

/// The cheapest commute of one worker to one job.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CommuteChoice {
    /// Wealth tier the choice was made for.
    pub wealth: Wealth,
    /// Chosen mode.
    pub mode: CommuteMode,
    /// `money_cost + VoT * effective_time` in Simoleons.
    pub total_cost: f32,
    /// Out-of-pocket Simoleons (fuel, parking, fare).
    pub money_cost: f32,
    /// Effective (weighted) minutes, including the mode constant.
    pub effective_time_min: f32,
}

/// Score of one option: `(total, money, effective minutes)`.
type Score = (f32, f32, f32);

fn finite_nonneg(v: f32) -> Option<f32> {
    v.is_finite().then_some(v.max(0.0))
}

fn total(p: &WealthProfile, money: f32, eff_min: f32) -> Option<Score> {
    let t = money + p.vot_per_hour * eff_min / 60.0;
    t.is_finite().then_some((t, money, eff_min))
}

/// `true` if `wealth` may use `mode` at all (locked rules plus config).
fn mode_permitted(wealth: Wealth, mode: CommuteMode, p: &WealthProfile) -> bool {
    if mode == CommuteMode::SchoolBus || (wealth == Wealth::W3 && mode.is_city_bus()) {
        return false;
    }
    p.mode_allowed[mode.index()]
}

fn score_transit(wealth: Wealth, o: &TransitOption, cfg: &CommuteEconConfig) -> Option<Score> {
    if o.mode == CommuteMode::Car {
        return None;
    }
    let p = cfg.profile(wealth);
    if !mode_permitted(wealth, o.mode, p) {
        return None;
    }
    let walk = finite_nonneg(o.walk_min)?;
    let headway = finite_nonneg(o.headway_min)?;
    let load = finite_nonneg(o.load_frac)?;
    if walk > p.max_walk_min {
        return None;
    }
    if wealth == Wealth::W3
        && o.mode == CommuteMode::Streetcar
        && (headway > cfg.w3_max_streetcar_headway
            || load > cfg.w3_max_streetcar_load
            || walk > cfg.w3_max_walk_min)
    {
        return None;
    }
    let wait = finite_nonneg(o.wait_min)?.max(headway * cfg.headway_wait_frac);
    let ride = finite_nonneg(o.ride_min)?;
    let drive = finite_nonneg(o.drive_access_min)?;
    let crowd = 1.0 + p.crowding_weight * (load - p.crowding_threshold).max(0.0);
    let eff = p.walk_weight * walk
        + p.wait_weight * wait
        + p.ride_weight * ride * crowd
        + p.drive_weight * drive
        + p.mode_penalty_min[o.mode.index()];
    let access_fuel = if drive > 0.0 {
        cfg.fuel_cost_per_km * finite_nonneg(o.access_dist_km)?
    } else {
        0.0
    };
    total(p, finite_nonneg(o.fare)? + access_fuel, eff)
}

fn score_car(wealth: Wealth, car: &CarOption, cfg: &CommuteEconConfig) -> Option<Score> {
    let p = cfg.profile(wealth);
    if !mode_permitted(wealth, CommuteMode::Car, p) {
        return None;
    }
    let money =
        cfg.fuel_cost_per_km * finite_nonneg(car.dist_km)? + finite_nonneg(car.parking_fee)?;
    let eff = p.drive_weight * finite_nonneg(car.drive_min)?
        + p.mode_penalty_min[CommuteMode::Car.index()];
    total(p, money, eff)
}

/// Generalised cost (Simoleons) of a non-car `option` for `wealth`, or
/// `None` when the option is ineligible (`W3` on any city bus, a `W3`
/// streetcar that fails the quality gate, a walk over the tier's limit, a
/// worker on a school bus, non-finite inputs).
#[must_use]
pub fn mode_disutility(
    wealth: Wealth,
    option: &TransitOption,
    cfg: &CommuteEconConfig,
) -> Option<f32> {
    score_transit(wealth, option, cfg).map(|s| s.0)
}

/// Generalised cost (Simoleons) of driving for `wealth`, or `None` for
/// non-finite inputs.
#[must_use]
pub fn car_disutility(wealth: Wealth, car: &CarOption, cfg: &CommuteEconConfig) -> Option<f32> {
    score_car(wealth, car, cfg).map(|s| s.0)
}

/// Cheapest eligible mode, or `None` if nothing is eligible (no car and no
/// usable transit). Ties keep the car, then the earliest transit option.
#[must_use]
pub fn best_commute_mode(
    wealth: Wealth,
    car: Option<&CarOption>,
    transit_options: &[TransitOption],
    cfg: &CommuteEconConfig,
) -> Option<CommuteChoice> {
    let mut best: Option<(CommuteMode, Score)> = car
        .and_then(|c| score_car(wealth, c, cfg))
        .map(|s| (CommuteMode::Car, s));
    for o in transit_options {
        if let Some(s) = score_transit(wealth, o, cfg)
            && best.is_none_or(|(_, b)| s.0 < b.0)
        {
            best = Some((o.mode, s));
        }
    }
    best.map(
        |(mode, (total_cost, money_cost, effective_time_min))| CommuteChoice {
            wealth,
            mode,
            total_cost,
            money_cost,
            effective_time_min,
        },
    )
}

/// `salary - money_cost - VoT * effective_time` of a job reached by
/// `choice` (the choice's cost already carries the tier's `VoT`).
#[must_use]
pub fn net_job_utility(salary: f32, wealth: Wealth, choice: &CommuteChoice) -> f32 {
    debug_assert_eq!(choice.wealth, wealth, "choice made for another tier");
    salary - choice.total_cost
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> CommuteEconConfig {
        CommuteEconConfig::default()
    }

    fn line(
        mode: CommuteMode,
        walk: f32,
        headway: f32,
        ride: f32,
        load: f32,
        fare: f32,
    ) -> TransitOption {
        TransitOption {
            mode,
            walk_min: walk,
            wait_min: 0.0,
            ride_min: ride,
            headway_min: headway,
            load_frac: load,
            fare,
            drive_access_min: 0.0,
            access_dist_km: 0.0,
        }
    }

    fn park_and_ride(
        mode: CommuteMode,
        drive: f32,
        km: f32,
        ride: f32,
        fare: f32,
    ) -> TransitOption {
        TransitOption {
            drive_access_min: drive,
            access_dist_km: km,
            ..line(mode, 3.0, 10.0, ride, 0.4, fare)
        }
    }

    fn car(drive_min: f32, dist_km: f32, parking_fee: f32) -> CarOption {
        CarOption {
            drive_min,
            dist_km,
            parking_fee,
        }
    }

    fn pick(w: Wealth, c: &CarOption, t: &[TransitOption]) -> CommuteMode {
        best_commute_mode(w, Some(c), t, &cfg()).map_or(CommuteMode::Walk, |c| c.mode)
    }

    #[test]
    fn w3_never_rides_a_city_bus() {
        let buses = [
            CommuteMode::ShuttleBus,
            CommuteMode::MunicipalCoach,
            CommuteMode::ParkAndRideCoach,
        ];
        let mut trials = 0;
        for drive in [5.0, 30.0, 90.0, 300.0, 10_000.0] {
            for parking in [0.0, 20.0, 100.0, 1_000.0] {
                for (i, &bus) in buses.iter().enumerate() {
                    for fare in [0.0, 1.0, 5.0] {
                        let opts = [
                            line(bus, 0.5, 2.0, 1.0, 0.0, fare),
                            park_and_ride(buses[(i + 1) % 3], 1.0, 0.5, 1.0, fare),
                        ];
                        for o in &opts {
                            assert_eq!(mode_disutility(Wealth::W3, o, &cfg()), None);
                        }
                        let m = pick(Wealth::W3, &car(drive, 15.0, parking), &opts);
                        assert_eq!(m, CommuteMode::Car, "W3 must drive rather than ride a bus");
                        trials += 1;
                    }
                }
            }
        }
        assert_eq!(trials, 5 * 4 * 3 * 3);
        // Even a config that tries to allow buses cannot lift the block.
        let mut open = cfg();
        open.profiles[2].mode_allowed = [true; CommuteMode::COUNT];
        open.profiles[2].mode_penalty_min = [0.0; CommuteMode::COUNT];
        let bus = line(CommuteMode::ShuttleBus, 0.0, 1.0, 1.0, 0.0, 0.0);
        assert_eq!(mode_disutility(Wealth::W3, &bus, &open), None);
        assert_eq!(best_commute_mode(Wealth::W3, None, &[bus], &open), None);
    }

    #[test]
    fn w3_streetcar_is_quality_gated() {
        let downtown = car(30.0, 12.0, 15.0);
        let good = line(CommuteMode::Streetcar, 4.0, 5.0, 20.0, 0.45, 4.0);
        assert_eq!(pick(Wealth::W3, &downtown, &[good]), CommuteMode::Streetcar);
        let crowded = TransitOption {
            load_frac: 0.85,
            ..good
        };
        assert_eq!(mode_disutility(Wealth::W3, &crowded, &cfg()), None);
        assert_eq!(pick(Wealth::W3, &downtown, &[crowded]), CommuteMode::Car);
        let clumped = TransitOption {
            headway_min: 25.0,
            ..good
        };
        assert_eq!(pick(Wealth::W3, &downtown, &[clumped]), CommuteMode::Car);
        let far_stop = TransitOption {
            walk_min: 12.0,
            ..good
        };
        assert_eq!(pick(Wealth::W3, &downtown, &[far_stop]), CommuteMode::Car);
        // The gate is W3-only: W2 still rides the crowded car.
        assert!(mode_disutility(Wealth::W2, &crowded, &cfg()).is_some());
    }

    #[test]
    fn w3_takes_fast_rapid_transit_and_park_and_ride_rail() {
        let downtown = car(40.0, 20.0, 20.0);
        let subway = line(CommuteMode::Subway, 4.0, 4.0, 18.0, 0.5, 5.0);
        assert_eq!(pick(Wealth::W3, &downtown, &[subway]), CommuteMode::Subway);
        let pnr_rail = park_and_ride(CommuteMode::Rail, 10.0, 6.0, 20.0, 6.0);
        assert_eq!(pick(Wealth::W3, &downtown, &[pnr_rail]), CommuteMode::Rail);
        let ferry = line(CommuteMode::Ferry, 5.0, 10.0, 25.0, 0.3, 6.0);
        assert_eq!(pick(Wealth::W3, &downtown, &[ferry]), CommuteMode::Ferry);
        // A crush-loaded subway sends W3 back to the car.
        let crush = TransitOption {
            load_frac: 1.1,
            ..subway
        };
        assert_eq!(pick(Wealth::W3, &downtown, &[crush]), CommuteMode::Car);
        // Free suburban parking and an open road: W3 drives.
        assert_eq!(
            pick(Wealth::W3, &car(15.0, 10.0, 0.0), &[subway, pnr_rail]),
            CommuteMode::Car
        );
    }

    #[test]
    fn w2_avoids_the_shuttle_and_likes_coaches_and_rail() {
        let shuttle = line(CommuteMode::ShuttleBus, 4.0, 8.0, 25.0, 0.5, 2.0);
        let coach = line(CommuteMode::MunicipalCoach, 6.0, 10.0, 25.0, 0.5, 3.0);
        let pnr = park_and_ride(CommuteMode::ParkAndRideCoach, 8.0, 4.0, 20.0, 3.0);
        let streetcar = line(CommuteMode::Streetcar, 5.0, 8.0, 22.0, 0.6, 3.0);
        let subway = line(CommuteMode::Subway, 5.0, 5.0, 15.0, 0.6, 3.5);
        // Congested downtown with paid parking: anything but the shuttle.
        let downtown = car(35.0, 12.0, 12.0);
        for set in [
            &[shuttle, coach][..],
            &[shuttle, pnr][..],
            &[shuttle, streetcar][..],
            &[shuttle, subway][..],
            &[shuttle, coach, pnr, streetcar, subway][..],
        ] {
            let m = pick(Wealth::W2, &downtown, set);
            assert_ne!(m, CommuteMode::ShuttleBus);
            assert_ne!(m, CommuteMode::Car, "W2 should leave the car downtown");
        }
        // Moderately congested: the shuttle alone does not beat the car.
        assert_eq!(
            pick(Wealth::W2, &car(25.0, 12.0, 12.0), &[shuttle]),
            CommuteMode::Car
        );
        // Last resort: driving badly jammed and a short shuttle wait.
        let jammed = car(70.0, 12.0, 12.0);
        assert_eq!(
            pick(Wealth::W2, &jammed, &[shuttle]),
            CommuteMode::ShuttleBus
        );
        let slow_shuttle = TransitOption {
            headway_min: 40.0,
            ..shuttle
        };
        assert_eq!(pick(Wealth::W2, &jammed, &[slow_shuttle]), CommuteMode::Car);
        // Free-parking suburb: W2 drives.
        let suburb = car(15.0, 8.0, 0.0);
        assert_eq!(
            pick(Wealth::W2, &suburb, &[coach, pnr, streetcar]),
            CommuteMode::Car
        );
    }

    #[test]
    fn w1_leaves_the_car_when_fuel_and_parking_bite() {
        let shuttle = line(CommuteMode::ShuttleBus, 6.0, 12.0, 16.0, 0.8, 1.5);
        let coach = line(CommuteMode::MunicipalCoach, 8.0, 12.0, 14.0, 0.8, 1.5);
        let subway = line(CommuteMode::Subway, 8.0, 6.0, 10.0, 0.9, 2.0);
        for t in [shuttle, coach, subway] {
            // Short suburban trip, free parking: the car wins.
            assert_eq!(
                pick(Wealth::W1, &car(8.0, 4.0, 0.0), &[t]),
                CommuteMode::Car
            );
            // Same trip into a paid-parking downtown: transit wins.
            assert_eq!(pick(Wealth::W1, &car(8.0, 4.0, 8.0), &[t]), t.mode);
            // A long drive costs more fuel than the fare: transit wins.
            assert_eq!(pick(Wealth::W1, &car(25.0, 20.0, 0.0), &[t]), t.mode);
        }
        // W1 walks short distances instead of paying for fuel and parking.
        assert_eq!(
            pick(
                Wealth::W1,
                &car(4.0, 2.0, 5.0),
                &[TransitOption::walk(20.0)]
            ),
            CommuteMode::Walk
        );
    }

    #[test]
    fn walk_limits_and_school_bus_and_bad_inputs() {
        let c = cfg();
        assert!(mode_disutility(Wealth::W1, &TransitOption::walk(35.0), &c).is_some());
        assert_eq!(
            mode_disutility(Wealth::W2, &TransitOption::walk(35.0), &c),
            None
        );
        let school_bus = line(CommuteMode::SchoolBus, 1.0, 5.0, 5.0, 0.1, 0.0);
        for w in Wealth::ALL {
            assert_eq!(mode_disutility(w, &school_bus, &c), None);
        }
        let nan = line(CommuteMode::Subway, f32::NAN, 5.0, 5.0, 0.1, 1.0);
        assert_eq!(mode_disutility(Wealth::W1, &nan, &c), None);
        assert_eq!(
            car_disutility(Wealth::W1, &car(f32::INFINITY, 1.0, 0.0), &c),
            None
        );
        assert_eq!(best_commute_mode(Wealth::W1, None, &[], &c), None);
    }

    #[test]
    fn money_and_time_components_are_literal() {
        let c = cfg();
        let choice = best_commute_mode(Wealth::W2, Some(&car(30.0, 10.0, 7.0)), &[], &c);
        let Some(choice) = choice else {
            panic!("car must be eligible");
        };
        assert_eq!(choice.mode, CommuteMode::Car);
        assert!((choice.money_cost - (0.6 * 10.0 + 7.0)).abs() < 1e-4);
        assert!((choice.effective_time_min - 30.0).abs() < 1e-4);
        assert!((choice.total_cost - (13.0 + 18.0 * 0.5)).abs() < 1e-4);
        assert!((net_job_utility(100.0, Wealth::W2, &choice) - (100.0 - 22.0)).abs() < 1e-4);
        // Wait never drops below half the headway.
        let sparse = line(CommuteMode::Rail, 0.0, 30.0, 0.0, 0.0, 0.0);
        let d = mode_disutility(Wealth::W1, &sparse, &c).unwrap_or(f32::NAN);
        assert!((d - 6.0 * (1.3 * 15.0) / 60.0).abs() < 1e-4);
    }

    #[test]
    fn higher_fares_still_attract_w3_to_quality_rail() {
        let downtown = car(45.0, 18.0, 25.0);
        let premium = line(CommuteMode::Rail, 5.0, 6.0, 20.0, 0.4, 12.0);
        assert_eq!(pick(Wealth::W3, &downtown, &[premium]), CommuteMode::Rail);
        // The same premium fare prices W1 onto a cheap, short car trip.
        assert_eq!(
            pick(Wealth::W1, &car(10.0, 5.0, 0.0), &[premium]),
            CommuteMode::Car
        );
    }
}
