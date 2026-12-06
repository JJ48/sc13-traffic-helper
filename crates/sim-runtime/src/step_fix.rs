//! §36.31 One switch for the car-step fix: `SC13_STEP_FIX`.
//!
//! The frame-rate dependence of the car step has these building blocks,
//! each with its own variable: the §36.21 leader credit
//! ([`LEADER_CREDIT_ENV`]), the §36.10 maximum car step
//! ([`CAR_STEP_MAX_ENV`]), the §36.14 time budget share
//! ([`CAR_STEP_SHARE_ENV`]) and the §36.38 floor frame rate
//! ([`CAR_STEP_FLOOR_FPS_ENV`]); and (§36.53) the §36.42 micro step
//! ([`MICRO_STEP_ENV`]) with the §36.44 standing start
//! ([`MICRO_START_ENV`]) and the §36.45 rule list ([`MICRO_RULES_ENV`]).
//! [`STEP_FIX_ENV`] picks a level that stands for a set of values of these
//! variables:
//!
//! | Level | Resolves to |
//! |---|---|
//! | `off` / unset | nothing |
//! | `credit` | `SC13_LEADER_CREDIT=1` |
//! | `budget` | `credit` + `SC13_CAR_STEP_MAX=0.0111` + `SC13_CAR_STEP_FLOOR_FPS=30` |
//! | `fixed` | `credit` + `SC13_CAR_STEP_MAX=0.0111` |
//! | `helper` | `SC13_MICRO_STEP=0.0125` + `SC13_MICRO_START=1` + `SC13_MICRO_RULES=`[`LEVEL_RULES`] |
//!
//! Since §36.38 no level sets the share; a share the user sets still
//! applies (with `budget` both bounds apply). `helper` sets no leader
//! credit (the micro step refuses a strength above 0), no maximum car step
//! and no floor (it adds no car step); the other levels set no micro-step
//! variable.
//!
//! **Settings only.** The level is resolved before any other setting is
//! read: [`StepFix::level_value`] supplies the level's value of a variable
//! that is not set in the environment, and the existing parsers then read
//! the resolved settings exactly as if the user had typed them. So every
//! validity rule, every derived property (`is_pure_vanilla` included) and
//! every hook follow from the resolved settings. A variable that is set
//! explicitly wins over the level for that one value. There is no new hook
//! and no change to any hook body or stub.
//!
//! Everything here runs once in `SdPrepare` (and the line at admit and
//! drain); none of it runs in a hook.

use crate::car_step::{CAR_STEP_FLOOR_FPS_ENV, CAR_STEP_MAX_ENV, CAR_STEP_SHARE_ENV, CarStepMode};
use crate::leader_credit::LEADER_CREDIT_ENV;
use crate::micro_step::{
    MICRO_RULES_ENV, MICRO_START_ENV, MICRO_STEP_ENV, MicroMode, RuleList, StartMode,
};
use crate::session::SessionConfig;

/// Environment variable: `off`, `credit`, `budget`, `fixed` or `helper`
/// (ASCII case-insensitive, trimmed; unset = `off`).
pub const STEP_FIX_ENV: &str = "SC13_STEP_FIX";

// ---------------------------------------------------------------------------
// The level values. ONE place.
//
// The maximum car step is the owner's target (2026-12-03, after series T
// round 1): no coarser than the Llama step at 90 fps. The floor is the
// owner's rule of 2026-12-03 (§36.38). Change them here only; the tests and
// the line take them from here.

/// The leader credit strength of every level other than `off`
/// ([`LEADER_CREDIT_ENV`]`=1`: full strength, with the default mode, value
/// and guard).
pub const LEVEL_CREDIT: f32 = 1.0;
/// The maximum car step of `budget` and `fixed` ([`CAR_STEP_MAX_ENV`],
/// `dt` units): `0.0111`, the Llama car step at 90 fps, the owner's target
/// ("no coarser than 0.0111"). At least 91 car steps per `dt` unit
/// (`ceil(1 / 0.0111)`); with 1 `dt` unit = 2 game minutes live, a car
/// step of at most about 1.3 game seconds. Series T round 1 (cap 30,
/// 30 game hours) measured the fixed fine step at `0.0125` (six sub-steps
/// of 0.0111 per Cheetah frame); this value is the step of that run, not
/// a coarser one.
pub const LEVEL_MAX: f32 = 0.0111;
/// The floor frame rate of `budget` ([`CAR_STEP_FLOOR_FPS_ENV`], §36.38):
/// extra car steps only while the game stays at or above 60 frames per
/// second (or the frame cap's rate, if lower).
pub const LEVEL_FLOOR: u32 = 30;
/// The small-step target of `helper` ([`MICRO_STEP_ENV`], `dt` units):
/// `0.0125`, the target of every micro-step run of 2026-12-04 (at Cheetah
/// and 30 frames per second, a car step of about `0.0667` gives
/// `k = ceil(0.0667 / 0.0125) = 6` small steps of about 0.0111).
pub const LEVEL_MICRO_STEP: f32 = 0.0125;
/// The rule list of `helper` ([`MICRO_RULES_ENV`], the text a user would
/// type): every rule of `all` and `boxexact` (§36.55), the combination of
/// the scored run BE of 2026-12-04; none of the diagnostic or retired
/// rules (`noline`, `redline`, `unblock`, `boxstep`, `why`, `freecount`).
/// A test checks that it parses with [`crate::micro_step::parse_rules`]
/// to exactly [`crate::micro_step::RULES_ALL`] with
/// [`crate::micro_step::RULE_BOXEXACT`] and (since 2026-12-05)
/// [`crate::micro_step::RULE_ARRIVE`], which the micro step's own rules
/// accept.
pub const LEVEL_RULES: &str =
    "gen,path,other,flags,predict,lane,lanelead,startpredict,boxexact,arrive";

// The maximum car step must stay a valid `SC13_CAR_STEP_MAX` value, and the
// floor a valid `SC13_CAR_STEP_FLOOR_FPS` value.
const _: () = assert!(LEVEL_MAX > 0.0 && LEVEL_MAX <= crate::car_step::ENGINE_MAX_STEP);
const _: () = assert!(crate::car_budget::floor_valid(LEVEL_FLOOR));
// The small step must stay a valid `SC13_MICRO_STEP` value: `(0, 0.1]`.
const _: () = assert!(LEVEL_MICRO_STEP > 0.0 && LEVEL_MICRO_STEP <= 0.1);

/// The level of [`STEP_FIX_ENV`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum StepFixLevel {
    /// Unset or `off`: nothing is resolved; every setting, counter and line
    /// is as without the variable.
    #[default]
    Off,
    /// The leader credit only.
    Credit,
    /// The leader credit, the maximum car step and the floor frame rate
    /// (§36.38; until §36.38 the share).
    Budget,
    /// The leader credit and the maximum car step, without a budget.
    Fixed,
    /// §36.53: the micro step at [`LEVEL_MICRO_STEP`] with the standing
    /// start and the rules [`LEVEL_RULES`]; no leader credit, no car step.
    Helper,
}

impl StepFixLevel {
    /// Every level, in order.
    pub const ALL: [Self; 5] = [
        Self::Off,
        Self::Credit,
        Self::Budget,
        Self::Fixed,
        Self::Helper,
    ];

    /// `off`, `credit`, `budget`, `fixed` or `helper` (ASCII
    /// case-insensitive, surrounding whitespace ignored).
    #[must_use]
    pub fn parse(v: &str) -> Option<Self> {
        let v = v.trim();
        Self::ALL
            .into_iter()
            .find(|l| v.eq_ignore_ascii_case(l.name()))
    }

    /// The name in the environment and in the log.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Credit => "credit",
            Self::Budget => "budget",
            Self::Fixed => "fixed",
            Self::Helper => "helper",
        }
    }

    /// `true` if the level sets a value for `part`.
    #[must_use]
    pub const fn covers(self, part: Part) -> bool {
        match part {
            Part::Credit => matches!(self, Self::Credit | Self::Budget | Self::Fixed),
            Part::Max => matches!(self, Self::Budget | Self::Fixed),
            // §36.38: no level sets the share.
            Part::Share => false,
            Part::Floor => matches!(self, Self::Budget),
            Part::Micro | Part::MicroStart | Part::MicroRules => matches!(self, Self::Helper),
        }
    }
}

/// One of the settings a level resolves or the line shows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    /// [`LEADER_CREDIT_ENV`].
    Credit,
    /// [`CAR_STEP_MAX_ENV`].
    Max,
    /// [`CAR_STEP_SHARE_ENV`] (no level sets it since §36.38; shown when
    /// set explicitly).
    Share,
    /// [`CAR_STEP_FLOOR_FPS_ENV`] (§36.38).
    Floor,
    /// [`MICRO_STEP_ENV`] (§36.53).
    Micro,
    /// [`MICRO_START_ENV`] (§36.53).
    MicroStart,
    /// [`MICRO_RULES_ENV`] (§36.53).
    MicroRules,
}

impl Part {
    /// Every part, in the order of the line.
    pub const ALL: [Self; 7] = [
        Self::Credit,
        Self::Max,
        Self::Share,
        Self::Floor,
        Self::Micro,
        Self::MicroStart,
        Self::MicroRules,
    ];

    /// The micro-step parts: the settings the micro step's parser reads
    /// that a level can set.
    pub const MICRO: [Self; 3] = [Self::Micro, Self::MicroStart, Self::MicroRules];

    /// The variable.
    #[must_use]
    pub const fn var(self) -> &'static str {
        match self {
            Self::Credit => LEADER_CREDIT_ENV,
            Self::Max => CAR_STEP_MAX_ENV,
            Self::Share => CAR_STEP_SHARE_ENV,
            Self::Floor => CAR_STEP_FLOOR_FPS_ENV,
            Self::Micro => MICRO_STEP_ENV,
            Self::MicroStart => MICRO_START_ENV,
            Self::MicroRules => MICRO_RULES_ENV,
        }
    }

    /// The name in the line.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Credit => "leader credit",
            Self::Max => "car step max",
            Self::Share => "share",
            Self::Floor => "floor",
            Self::Micro => "micro step",
            Self::MicroStart => "standing start",
            Self::MicroRules => "rules",
        }
    }

    /// The level value as the text a user would type ([`LEVEL_CREDIT`],
    /// [`LEVEL_MAX`], [`LEVEL_MICRO_STEP`]: the shortest decimal that reads
    /// back to the same `f32`; [`LEVEL_FLOOR`]: the integer; the standing
    /// start: `1`; the rules: [`LEVEL_RULES`]); `None` for the share, which
    /// no level sets.
    #[must_use]
    pub fn level_text(self) -> Option<String> {
        match self {
            Self::Credit => Some(LEVEL_CREDIT.to_string()),
            Self::Max => Some(LEVEL_MAX.to_string()),
            Self::Share => None,
            Self::Floor => Some(LEVEL_FLOOR.to_string()),
            Self::Micro => Some(LEVEL_MICRO_STEP.to_string()),
            Self::MicroStart => Some("1".to_owned()),
            Self::MicroRules => Some(LEVEL_RULES.to_owned()),
        }
    }

    const fn index(self) -> usize {
        match self {
            Self::Credit => 0,
            Self::Max => 1,
            Self::Share => 2,
            Self::Floor => 3,
            Self::Micro => 4,
            Self::MicroStart => 5,
            Self::MicroRules => 6,
        }
    }
}

/// An invalid [`STEP_FIX_ENV`] value.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StepFixEnvError {
    /// Raw value.
    pub value: String,
}

impl core::fmt::Display for StepFixEnvError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "{STEP_FIX_ENV}={:?}: expected off, credit, budget, fixed or helper",
            self.value
        )
    }
}

/// The resolved switch: the level and which of the [`Part`] variables were
/// set explicitly (those win over the level).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StepFix {
    /// The level.
    pub level: StepFixLevel,
    /// Per [`Part`] (in [`Part::ALL`] order): the variable is set in the
    /// environment.
    pub explicit: [bool; Part::ALL.len()],
}

impl StepFix {
    /// Unset: resolves nothing.
    pub const OFF: Self = Self {
        level: StepFixLevel::Off,
        explicit: [false; Part::ALL.len()],
    };

    /// Reads [`STEP_FIX_ENV`] and notes which of the [`Part`] variables are
    /// set explicitly (`get` = variable lookup, the raw environment).
    ///
    /// # Errors
    /// A value other than `off`, `credit`, `budget`, `fixed` or `helper`.
    pub fn from_env(get: impl Fn(&str) -> Option<String>) -> Result<Self, StepFixEnvError> {
        let level = match get(STEP_FIX_ENV) {
            None => StepFixLevel::Off,
            Some(v) => StepFixLevel::parse(&v).ok_or(StepFixEnvError { value: v })?,
        };
        Ok(Self {
            level,
            explicit: Part::ALL.map(|p| get(p.var()).is_some()),
        })
    }

    /// `true` if the variable of `part` is set in the environment.
    #[must_use]
    pub const fn is_explicit(&self, part: Part) -> bool {
        self.explicit[part.index()]
    }

    /// `true` if the value of `part` comes from the level: the level covers
    /// it and the variable is not set.
    #[must_use]
    pub const fn from_level(&self, part: Part) -> bool {
        self.level.covers(part) && !self.is_explicit(part)
    }

    /// The overlay on the environment: the level's value of `var` as the
    /// text a user would type, when the level covers it and the variable is
    /// not set; `None` otherwise (then the environment's own value, or
    /// nothing, is used). The text is [`Part::level_text`] (`1`, `0.0111`,
    /// `30`, `0.0125`, [`LEVEL_RULES`]), so it parses to exactly the
    /// constant.
    #[must_use]
    pub fn level_value(&self, var: &str) -> Option<String> {
        Part::ALL
            .into_iter()
            .find(|p| p.var() == var && self.from_level(*p))
            .and_then(Part::level_text)
    }

    /// `SC13_CAR_STEP_MAX=0.0111, SC13_CAR_STEP_FLOOR_FPS=30`: the
    /// variables among `parts` whose value comes from the level (empty if
    /// none).
    #[must_use]
    pub fn level_vars(&self, parts: &[Part]) -> String {
        let mut s = String::new();
        for p in parts.iter().filter(|p| self.from_level(**p)) {
            let Some(v) = p.level_text() else { continue };
            if !s.is_empty() {
                s.push_str(", ");
            }
            s.push_str(p.var());
            s.push('=');
            s.push_str(&v);
        }
        s
    }

    /// The resolved value of `part` in `cfg`, as the line prints it
    /// (`None` if the part is not in effect).
    fn resolved(part: Part, cfg: &SessionConfig) -> Option<String> {
        match part {
            Part::Credit => cfg.leader.requested.then(|| {
                if cfg.leader.c > 0.0 {
                    cfg.leader.c.to_string()
                } else {
                    "probe".to_owned()
                }
            }),
            Part::Max => match cfg.car_step.mode {
                Some(CarStepMode::MaxStep(h)) => Some(h.to_string()),
                _ => None,
            },
            Part::Share => cfg.car_step.share.map(|s| s.to_string()),
            Part::Floor => cfg.car_step.floor_fps.map(|f| format!("{f} fps")),
            Part::Micro => match cfg.micro.mode {
                MicroMode::Off => None,
                MicroMode::Count => Some("count".to_owned()),
                MicroMode::On => Some(cfg.micro.target.to_string()),
            },
            // The start and the rules only with the micro step (else they
            // are not in effect).
            Part::MicroStart => cfg.micro.requested().then(|| {
                match cfg.micro.start {
                    StartMode::Off => "off",
                    StartMode::Count => "count",
                    StartMode::On => "on",
                }
                .to_owned()
            }),
            Part::MicroRules => cfg
                .micro
                .requested()
                .then(|| RuleList(cfg.micro.rules).to_string()),
        }
    }

    /// The line at prepare, at install and at drain; `None` with the level
    /// unset or `off`. `cfg` is the resolved session. It names the level
    /// and, for each of the settings the level covers or the environment
    /// sets, its resolved value and its source: `(level)` or the variable
    /// that set it, e.g.
    /// `step fix: budget -> leader credit 1 (level), car step max 0.0111 (level), share 0.4 (SC13_CAR_STEP_SHARE), floor 30 fps (level)`
    /// or
    /// `step fix: helper -> micro step 0.0125 (level), standing start on (level), rules gen+path+other+flags+predict+lane+lanelead+startpredict+boxexact+arrive (level)`
    /// (the rules as the micro step's install line prints them).
    #[must_use]
    pub fn line(&self, cfg: &SessionConfig) -> Option<String> {
        if self.level == StepFixLevel::Off {
            return None;
        }
        let mut s = format!("step fix: {} ->", self.level.name());
        let mut first = true;
        for p in Part::ALL {
            if !self.level.covers(p) && !self.is_explicit(p) {
                continue;
            }
            let Some(v) = Self::resolved(p, cfg) else {
                continue;
            };
            let src = if self.is_explicit(p) {
                p.var()
            } else {
                "level"
            };
            s.push_str(if first { " " } else { ", " });
            first = false;
            s.push_str(&format!("{} {v} ({src})", p.label()));
        }
        Some(s)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn env<'a>(pairs: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<String> + 'a {
        move |k| {
            pairs
                .iter()
                .find(|(n, _)| *n == k)
                .map(|(_, v)| (*v).to_owned())
        }
    }

    #[test]
    fn the_level_parser() {
        assert_eq!(StepFix::from_env(env(&[])), Ok(StepFix::OFF));
        for (raw, level) in [
            ("off", StepFixLevel::Off),
            ("credit", StepFixLevel::Credit),
            ("budget", StepFixLevel::Budget),
            ("fixed", StepFixLevel::Fixed),
            ("OFF", StepFixLevel::Off),
            ("Credit", StepFixLevel::Credit),
            (" BUDGET ", StepFixLevel::Budget),
            ("\tfIxEd\n", StepFixLevel::Fixed),
            ("helper", StepFixLevel::Helper),
            (" HELPER ", StepFixLevel::Helper),
            ("Helper\t", StepFixLevel::Helper),
        ] {
            assert_eq!(StepFixLevel::parse(raw), Some(level), "{raw:?}");
            let f = StepFix::from_env(env(&[(STEP_FIX_ENV, raw)])).unwrap();
            assert_eq!(f.level, level, "{raw:?}");
            assert_eq!(f.explicit, [false; 7]);
        }
        assert_eq!(
            StepFixLevel::ALL.map(StepFixLevel::name),
            ["off", "credit", "budget", "fixed", "helper"]
        );
        for bad in [
            "",
            " ",
            "on",
            "1",
            "0",
            "true",
            "budget,fixed",
            "credits",
            "fix",
            "max",
            "b udget",
            "budget1",
            "ﬁxed",
            "help",
            "helpers",
            "micro",
            "helper,fixed",
        ] {
            let e = StepFix::from_env(env(&[(STEP_FIX_ENV, bad)])).unwrap_err();
            assert_eq!(e.value, bad);
            assert_eq!(
                e.to_string(),
                format!("SC13_STEP_FIX={bad:?}: expected off, credit, budget, fixed or helper")
            );
        }
        // The explicit flags follow the environment, whatever the level.
        let f = StepFix::from_env(env(&[
            (STEP_FIX_ENV, "budget"),
            (CAR_STEP_SHARE_ENV, "0.4"),
            (LEADER_CREDIT_ENV, "probe"),
        ]))
        .unwrap();
        assert_eq!(f.explicit, [true, false, true, false, false, false, false]);
        assert!(f.from_level(Part::Max) && f.from_level(Part::Floor));
        assert!(!f.from_level(Part::Share) && !f.from_level(Part::Credit));
        let f = StepFix::from_env(env(&[
            (STEP_FIX_ENV, "budget"),
            (CAR_STEP_FLOOR_FPS_ENV, "30"),
        ]))
        .unwrap();
        assert_eq!(f.explicit, [false, false, false, true, false, false, false]);
        assert!(!f.from_level(Part::Floor));
        // The micro-step variables.
        let f = StepFix::from_env(env(&[
            (STEP_FIX_ENV, "helper"),
            (MICRO_RULES_ENV, "gen"),
            (LEADER_CREDIT_ENV, "probe"),
        ]))
        .unwrap();
        assert_eq!(f.explicit, [true, false, false, false, false, false, true]);
        assert!(f.from_level(Part::Micro) && f.from_level(Part::MicroStart));
        assert!(!f.from_level(Part::MicroRules) && !f.from_level(Part::Credit));
        let f = StepFix::from_env(env(&[
            (STEP_FIX_ENV, "helper"),
            (MICRO_STEP_ENV, "0.02"),
            (MICRO_START_ENV, "off"),
        ]))
        .unwrap();
        assert_eq!(f.explicit, [false, false, false, false, true, true, false]);
        assert_eq!(Part::ALL.map(Part::index), [0, 1, 2, 3, 4, 5, 6]);
        assert_eq!(
            Part::ALL.map(Part::label),
            [
                "leader credit",
                "car step max",
                "share",
                "floor",
                "micro step",
                "standing start",
                "rules"
            ]
        );
    }

    #[test]
    fn coverage_and_the_overlay() {
        use StepFixLevel::*;
        // (credit, max, share, floor, micro, start, rules): no level sets
        // the share (§36.38); only `helper` sets the micro step, and it sets
        // nothing else (§36.53).
        let want = [
            (Off, [false; 7]),
            (Credit, [true, false, false, false, false, false, false]),
            (Budget, [true, true, false, true, false, false, false]),
            (Fixed, [true, true, false, false, false, false, false]),
            (Helper, [false, false, false, false, true, true, true]),
        ];
        assert_eq!(want.map(|(l, _)| l), StepFixLevel::ALL);
        for (level, covers) in want {
            let f = StepFix {
                level,
                explicit: [false; 7],
            };
            for p in Part::ALL {
                assert_eq!(level.covers(p), covers[p.index()], "{level:?} {p:?}");
                let v = f.level_value(p.var());
                if covers[p.index()] {
                    let v = v.unwrap();
                    // The text reads back to the constant exactly.
                    match p {
                        Part::Credit => {
                            assert_eq!(v.parse::<f32>().unwrap().to_bits(), LEVEL_CREDIT.to_bits());
                        }
                        Part::Max => {
                            assert_eq!(v.parse::<f32>().unwrap().to_bits(), LEVEL_MAX.to_bits());
                        }
                        Part::Floor => assert_eq!(v.parse::<u32>().unwrap(), LEVEL_FLOOR),
                        Part::Micro => assert_eq!(
                            v.parse::<f32>().unwrap().to_bits(),
                            LEVEL_MICRO_STEP.to_bits()
                        ),
                        Part::MicroStart => assert_eq!(v, "1"),
                        Part::MicroRules => assert_eq!(
                            crate::micro_step::parse_rules(&v),
                            crate::micro_step::parse_rules(LEVEL_RULES)
                        ),
                        Part::Share => unreachable!(),
                    }
                } else {
                    assert_eq!(v, None);
                }
                // An explicit variable is never overlaid.
                let mut g = f;
                g.explicit[p.index()] = true;
                assert_eq!(g.level_value(p.var()), None);
            }
            assert_eq!(f.level_value("SC13_CAR_STEP_SPLIT"), None);
            assert_eq!(f.level_value(STEP_FIX_ENV), None);
            assert_eq!(f.level_value(CAR_STEP_SHARE_ENV), None);
        }
        assert_eq!(Part::Share.level_text(), None);
        let f = StepFix {
            level: Budget,
            explicit: [false; 7],
        };
        assert_eq!(f.level_value(LEADER_CREDIT_ENV).as_deref(), Some("1"));
        assert_eq!(f.level_value(CAR_STEP_MAX_ENV).as_deref(), Some("0.0111"));
        assert_eq!(f.level_value(CAR_STEP_SHARE_ENV), None);
        assert_eq!(f.level_value(CAR_STEP_FLOOR_FPS_ENV).as_deref(), Some("30"));
        assert_eq!(
            f.level_vars(&Part::ALL),
            "SC13_LEADER_CREDIT=1, SC13_CAR_STEP_MAX=0.0111, SC13_CAR_STEP_FLOOR_FPS=30"
        );
        assert_eq!(f.level_vars(&[]), "");
        assert_eq!(StepFix::OFF.level_vars(&Part::ALL), "");
        let f = StepFix {
            level: Helper,
            explicit: [false; 7],
        };
        assert_eq!(f.level_value(MICRO_STEP_ENV).as_deref(), Some("0.0125"));
        assert_eq!(f.level_value(MICRO_START_ENV).as_deref(), Some("1"));
        assert_eq!(
            f.level_value(MICRO_RULES_ENV).as_deref(),
            Some("gen,path,other,flags,predict,lane,lanelead,startpredict,boxexact,arrive")
        );
        for var in [
            LEADER_CREDIT_ENV,
            CAR_STEP_MAX_ENV,
            CAR_STEP_SHARE_ENV,
            CAR_STEP_FLOOR_FPS_ENV,
            crate::micro_step::MICRO_STEP_HORIZON_ENV,
            crate::micro_step::history::MICRO_HISTORY_ENV,
        ] {
            assert_eq!(f.level_value(var), None, "{var}");
        }
        assert_eq!(
            f.level_vars(&Part::ALL),
            "SC13_MICRO_STEP=0.0125, SC13_MICRO_START=1, SC13_MICRO_RULES=gen,path,other,flags,predict,lane,lanelead,startpredict,boxexact,arrive"
        );
        assert_eq!(f.level_vars(&[Part::Credit]), "");
        // No other level sets a micro-step variable.
        for level in [Off, Credit, Budget, Fixed] {
            let g = StepFix {
                level,
                explicit: [false; 7],
            };
            assert_eq!(g.level_vars(&Part::MICRO), "", "{level:?}");
        }
    }

    /// The constants are the values of the brief.
    #[test]
    fn the_level_values() {
        assert_eq!(LEVEL_CREDIT.to_bits(), 1.0f32.to_bits());
        assert_eq!(LEVEL_MAX.to_bits(), 0.0111f32.to_bits());
        assert_eq!(LEVEL_FLOOR, 30);
        assert!(crate::car_budget::floor_valid(LEVEL_FLOOR));
        assert_eq!(LEVEL_MICRO_STEP.to_bits(), 0.0125f32.to_bits());
        assert_eq!(
            LEVEL_RULES,
            "gen,path,other,flags,predict,lane,lanelead,startpredict,boxexact,arrive"
        );
    }

    /// §36.53: the rule list of `helper` parses with the micro step's own
    /// parser to a mask with no retired and no diagnostic rule, which the
    /// micro step's own rules accept (with a small step and the start).
    #[test]
    fn the_level_rules_parse() {
        use crate::micro_step::{
            MicroConfig, MicroMode, RETIRED_RULES, RULE_BOXEXACT, RULE_GEN, RULE_NOLINE,
            RULE_OTHER, RULE_PREDICT, RULES_ALL, RULES_NEED_GEN, parse_rules,
        };
        let mask = parse_rules(LEVEL_RULES).expect("LEVEL_RULES parses");
        assert_ne!(mask, 0);
        // `all` and `boxexact`, nothing else.
        const LEVEL: u32 = RULES_ALL | RULE_BOXEXACT | crate::micro_step::RULE_ARRIVE;
        assert_eq!(mask & !LEVEL, 0, "only rules of `all`, boxexact and arrive");
        assert_eq!(
            mask, LEVEL,
            "the scored combination: `all` + boxexact + arrive"
        );
        assert_eq!(mask & RULE_NOLINE, 0);
        // Every name is a rule name, none retired, none diagnostic.
        for name in LEVEL_RULES.split(',') {
            assert!(
                !RETIRED_RULES.iter().any(|(n, _)| *n == name),
                "{name} is retired"
            );
            let bit = crate::micro_step::RULE_NAMES
                .iter()
                .find(|(n, _)| *n == name)
                .map(|(_, b)| *b)
                .unwrap_or_else(|| panic!("{name} is not a rule"));
            assert_ne!(bit & LEVEL, 0, "{name} is diagnostic");
        }
        // The rules' own dependencies hold.
        assert!(mask & RULES_NEED_GEN == 0 || mask & RULE_GEN != 0);
        assert!(mask & RULE_PREDICT == 0 || mask & RULE_OTHER != 0);
        // The three level values together, through the micro step's own
        // parser.
        let get = |k: &str| match k {
            MICRO_STEP_ENV => Some(LEVEL_MICRO_STEP.to_string()),
            MICRO_START_ENV => Some("1".to_owned()),
            MICRO_RULES_ENV => Some(LEVEL_RULES.to_owned()),
            _ => None,
        };
        let c = MicroConfig::from_env(
            get,
            false,
            &crate::car_step::CarStepConfig::default(),
            false,
        )
        .expect("the level's micro step");
        assert_eq!(c.mode, MicroMode::On);
        assert_eq!(c.target.to_bits(), LEVEL_MICRO_STEP.to_bits());
        assert_eq!(c.start, StartMode::On);
        assert_eq!(c.rules, mask);
        assert_eq!(
            RuleList(mask).to_string(),
            "gen+path+other+flags+predict+lane+lanelead+startpredict+boxexact+arrive"
        );
    }

    /// The line for each level and for each override, on the resolved
    /// session; none with the level unset or `off`.
    #[test]
    fn the_line_for_each_level_and_an_override() {
        use crate::session::session_config_and_step_fix_from_env;
        let line = |pairs: &[(&str, &str)]| {
            let (_, cfg, fix) = session_config_and_step_fix_from_env(env(pairs)).unwrap();
            fix.line(&cfg)
        };
        assert_eq!(line(&[]), None);
        assert_eq!(line(&[(STEP_FIX_ENV, "off")]), None);
        assert_eq!(
            line(&[
                (STEP_FIX_ENV, "off"),
                (LEADER_CREDIT_ENV, "1"),
                (CAR_STEP_MAX_ENV, "0.02")
            ]),
            None,
            "no line without a level, even with the variables"
        );
        let want: [(&[(&str, &str)], &str); 12] = [
            (
                &[(STEP_FIX_ENV, "credit")],
                "step fix: credit -> leader credit 1 (level)",
            ),
            (
                &[(STEP_FIX_ENV, "budget")],
                "step fix: budget -> leader credit 1 (level), car step max 0.0111 (level), floor 30 fps (level)",
            ),
            (
                &[(STEP_FIX_ENV, "fixed")],
                "step fix: fixed -> leader credit 1 (level), car step max 0.0111 (level)",
            ),
            (
                &[(STEP_FIX_ENV, " FIXED ")],
                "step fix: fixed -> leader credit 1 (level), car step max 0.0111 (level)",
            ),
            (
                &[(STEP_FIX_ENV, "budget"), (CAR_STEP_SHARE_ENV, "0.4")],
                "step fix: budget -> leader credit 1 (level), car step max 0.0111 (level), share 0.4 (SC13_CAR_STEP_SHARE), floor 30 fps (level)",
            ),
            (
                &[(STEP_FIX_ENV, "budget"), (LEADER_CREDIT_ENV, "probe")],
                "step fix: budget -> leader credit probe (SC13_LEADER_CREDIT), car step max 0.0111 (level), floor 30 fps (level)",
            ),
            (
                &[(STEP_FIX_ENV, "budget"), (CAR_STEP_MAX_ENV, "0.02")],
                "step fix: budget -> leader credit 1 (level), car step max 0.02 (SC13_CAR_STEP_MAX), floor 30 fps (level)",
            ),
            (
                &[(STEP_FIX_ENV, "credit"), (LEADER_CREDIT_ENV, "0.5")],
                "step fix: credit -> leader credit 0.5 (SC13_LEADER_CREDIT)",
            ),
            (
                &[(STEP_FIX_ENV, "credit"), (CAR_STEP_MAX_ENV, "0.02")],
                "step fix: credit -> leader credit 1 (level), car step max 0.02 (SC13_CAR_STEP_MAX)",
            ),
            (
                &[(STEP_FIX_ENV, "fixed"), (CAR_STEP_SHARE_ENV, "0.4")],
                "step fix: fixed -> leader credit 1 (level), car step max 0.0111 (level), share 0.4 (SC13_CAR_STEP_SHARE)",
            ),
            (
                &[(STEP_FIX_ENV, "budget"), (CAR_STEP_FLOOR_FPS_ENV, "30")],
                "step fix: budget -> leader credit 1 (level), car step max 0.0111 (level), floor 30 fps (SC13_CAR_STEP_FLOOR_FPS)",
            ),
            (
                &[(STEP_FIX_ENV, "fixed"), (CAR_STEP_FLOOR_FPS_ENV, "90")],
                "step fix: fixed -> leader credit 1 (level), car step max 0.0111 (level), floor 90 fps (SC13_CAR_STEP_FLOOR_FPS)",
            ),
        ];
        for (pairs, text) in want {
            assert_eq!(line(pairs).as_deref(), Some(text), "{pairs:?}");
        }
        // The values in the line are the resolved ones: the constants.
        assert_eq!(
            line(&[(STEP_FIX_ENV, "budget")]).unwrap(),
            format!(
                "step fix: budget -> leader credit {LEVEL_CREDIT} (level), car step max {LEVEL_MAX} (level), floor {LEVEL_FLOOR} fps (level)"
            )
        );
    }

    /// §36.53: the line of `helper`, alone and with each micro-step
    /// variable set explicitly (its source is then that variable).
    #[test]
    fn the_line_for_helper() {
        use crate::session::session_config_and_step_fix_from_env;
        let line = |pairs: &[(&str, &str)]| {
            let (_, cfg, fix) = session_config_and_step_fix_from_env(env(pairs))
                .unwrap_or_else(|e| panic!("{pairs:?}: {e}"));
            fix.line(&cfg)
        };
        const R: &str = "gen+path+other+flags+predict+lane+lanelead+startpredict+boxexact+arrive";
        let want: [(&[(&str, &str)], String); 8] = [
            (
                &[(STEP_FIX_ENV, "helper")],
                format!(
                    "step fix: helper -> micro step 0.0125 (level), standing start on (level), rules {R} (level)"
                ),
            ),
            (
                &[(STEP_FIX_ENV, " HELPER ")],
                format!(
                    "step fix: helper -> micro step 0.0125 (level), standing start on (level), rules {R} (level)"
                ),
            ),
            (
                &[(STEP_FIX_ENV, "helper"), (MICRO_RULES_ENV, "gen,path,flags")],
                "step fix: helper -> micro step 0.0125 (level), standing start on (level), rules gen+path+flags (SC13_MICRO_RULES)".to_owned(),
            ),
            (
                &[(STEP_FIX_ENV, "helper"), (MICRO_RULES_ENV, "none")],
                "step fix: helper -> micro step 0.0125 (level), standing start on (level), rules none (SC13_MICRO_RULES)".to_owned(),
            ),
            (
                &[(STEP_FIX_ENV, "helper"), (MICRO_STEP_ENV, "0.0111")],
                format!(
                    "step fix: helper -> micro step 0.0111 (SC13_MICRO_STEP), standing start on (level), rules {R} (level)"
                ),
            ),
            (
                &[(STEP_FIX_ENV, "helper"), (MICRO_START_ENV, "off")],
                format!(
                    "step fix: helper -> micro step 0.0125 (level), standing start off (SC13_MICRO_START), rules {R} (level)"
                ),
            ),
            (
                &[
                    (STEP_FIX_ENV, "helper"),
                    (MICRO_STEP_ENV, "count"),
                    (MICRO_START_ENV, "count"),
                ],
                format!(
                    "step fix: helper -> micro step count (SC13_MICRO_STEP), standing start count (SC13_MICRO_START), rules {R} (level)"
                ),
            ),
            (
                // The probe is not a strength above 0: allowed, and shown
                // as an explicit variable.
                &[(STEP_FIX_ENV, "helper"), (LEADER_CREDIT_ENV, "probe")],
                format!(
                    "step fix: helper -> leader credit probe (SC13_LEADER_CREDIT), micro step 0.0125 (level), standing start on (level), rules {R} (level)"
                ),
            ),
        ];
        for (pairs, text) in &want {
            assert_eq!(line(pairs).as_deref(), Some(text.as_str()), "{pairs:?}");
        }
        // The values in the line are the resolved ones: the constants, the
        // rules as the micro step's install line prints them.
        let (_, cfg, fix) =
            session_config_and_step_fix_from_env(env(&[(STEP_FIX_ENV, "helper")])).unwrap();
        assert_eq!(
            fix.line(&cfg).unwrap(),
            format!(
                "step fix: helper -> micro step {LEVEL_MICRO_STEP} (level), standing start on (level), rules {} (level)",
                RuleList(cfg.micro.rules)
            )
        );
        assert!(
            cfg.micro
                .to_string()
                .ends_with(&format!(", rules {}", RuleList(cfg.micro.rules)))
        );
    }
}
