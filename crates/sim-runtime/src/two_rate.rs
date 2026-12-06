//! §36.33 Two-rate stepping by link direction (`SC13_CAR_STEP_TWO_RATE`).
//!
//! **Idea.** With `k >= 2` car sub-steps per frame, only link directions
//! where something happens need the fine step. Every link direction is
//! processed on the first piece of a frame; on the later pieces only the
//! active ones are. Experimental: this CHANGES the game.
//!
//! **Sites** (links only): car-following #7 `0x736135` →
//! `0x735300(vec, link, dir, laneCount)` and the integrator #12 `0x736381`
//! → `0x7339e0(linkRec, link, dir, vec)`, both `ret 0x10` (§36.15.2,
//! §36.17). Boxes (#8, #13), the pre-pass, the lot passes, pose / commit,
//! spawn and cull run on every piece as before.
//!
//! **Rule** (one decision per direction per piece, taken at #7 and reused
//! at #12): piece 1 processes everything. On piece `j >= 2` a direction is
//! processed if it is *active*:
//! - an entry of its vector moved in piece `j - 1` (after its integrator
//!   call: some live entry with `+4 != +0` or `+0xc != +8`, the §36.32 walk);
//! - its vector changed since its car-following call of piece `j - 1`: the
//!   `begin`, `end` and live count differ (a hand-in appends, a removal
//!   marks `transIdx = -1` and the next compaction shrinks the vector, a
//!   reallocation moves `begin`);
//! - a read was refused, or the direction has no record for piece `j - 1`
//!   (fail open: process, the game's behaviour);
//! - its link is at or above [`TABLE_LINKS`] (always processed).
//!
//! Otherwise both calls of that piece are skipped: the stub returns with
//! the callee's cleanup and `eax` as the caller had it. The integrator site
//! processes a direction that has no decision for the piece.
//!
//! **Frames.** The slot-37 stub sets [`PIECE`] (1-based) and advances
//! [`SERIAL`] before each piece of a split plan of `k >= 2` pieces without
//! extra sub-steps, and checks the hook is still armed and the kill switch
//! clear before each piece (otherwise the rest of the frame processes
//! everything). Every other frame (one piece, pass-through, the engine's own
//! loop, kill switch, disarm) runs with `PIECE = 0` (nothing skipped) and
//! resets the table ([`reset`]: the serial jumps, so no record of an earlier
//! piece matches).
//!
//! **Classes** (§36.33.7, `SC13_CAR_STEP_TWO_RATE=<classes>`, the F3
//! rule). Each link direction gets one class per frame from the previous
//! frame's integrator walks: `still` (no live entry moved in any processed
//! piece, or no live entry), `flow` (every live entry moved in every
//! processed piece), `queue` (anything else; also no record, a refused
//! walk, a link beyond the table). The classes in the list take the fine
//! step on every piece; the others take ONE coarse step per frame: on
//! piece 1 their car-following and integrator calls run with
//! `[veh + 0x29c]` = the frame's `dt` (swapped around the call and put
//! back after it), and on pieces 2..k both are skipped. The pre-pass
//! horizon writer `0x72e2c0` at `0x735ecc` runs for their cars with the
//! same swap on every piece, so their horizon is always the one of a `dt`
//! step. Only frames with `dt <= 0.1` (one engine step) use classes.
//!
//! **Parts** (§36.36, the new form: `SC13_CAR_STEP_TWO_RATE=none` or
//! [`CAR_STEP_TWO_RATE_PARTS_ENV`] set). The junction boxes (#8, #13), the
//! pre-pass work of coarse cars (#6 and the horizon writer at `0x735e29` /
//! `0x735ecc`) and the lot passes (#11, #14, #15) take the fine step only
//! when listed in the parts; otherwise the coarse step: once on piece 1
//! with `[veh + 0x29c]` = `dt`, nothing on pieces 2..k. The pre-pass body
//! itself is skipped on pieces 2..k only when no part is at the fine step
//! (no car steps then); otherwise it runs and only the writer calls of
//! coarse cars return at once on pieces 2..k. Each piece's decisions are
//! one plan word ([`plan_for`]) that the part stubs test. The old form (a
//! list of `queue`, `flow`, `still` without the parts setting) redirects
//! exactly the sites it did before, with the same mode word.
//!
//! **The pre-pass by class and the flow share** (§36.39). With
//! [`CAR_STEP_TWO_RATE_PREPASS_ENV`] = `walk` (or `walk,lanes`), on pieces
//! 2..k of a class frame the stop-line walk call `0x73602b` of a link car
//! returns at once when the car stands in a coarse direction: it was live
//! in the vector at the direction's piece-1 car-following call and did not
//! move in the coarse integrator call ([`Marks`], keyed by `transIdx`).
//! With `lanes` the lane-pass call `0x73604c` of a coarse direction also
//! returns at once on pieces 2..k. The horizon writer `0x735ecc` and the
//! intents `0x735ed6` are untouched. [`CAR_STEP_TWO_RATE_FLOW_MIN_ENV`]
//! puts a direction with a share of movers of at least the threshold in
//! `flow` ([`classify_share`]).
//!
//! Everything here except [`live`] is portable and allocation-free.

use core::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use crate::car_step::{CarStepPlan, PlanKind, add64};
use crate::substep_probe::{Refusal, VecCount};

/// Environment variable (§36.33): `1` = two-rate stepping on (`0` or unset
/// = off). Needs `SC13_CAR_STEP_MAX` or `SC13_CAR_STEP_SPLIT` of 2 or
/// more; not valid with `SC13_CAR_STEP_EXTRA` or
/// `SC13_CAR_STEP_PART_TIME`.
pub const CAR_STEP_TWO_RATE_ENV: &str = "SC13_CAR_STEP_TWO_RATE";

/// Class `still`.
pub const CLASS_STILL: u32 = 1;
/// Class `flow`.
pub const CLASS_FLOW: u32 = 2;
/// Class `queue`.
pub const CLASS_QUEUE: u32 = 4;
/// Every class.
pub const CLASSES_ALL: u32 = 7;
/// The skip rule (`1` / `skip`; §36.33.2).
pub const MODE_SKIP: u32 = 8;

/// Class names, in bit order.
pub const CLASS_NAMES: [(&str, u32); 3] = [
    ("still", CLASS_STILL),
    ("flow", CLASS_FLOW),
    ("queue", CLASS_QUEUE),
];

/// §36.36: the class list `none`: no link class at the fine step (every
/// link direction coarse). A class mode with an empty fine mask.
pub const MODE_NONE: u32 = 16;
/// §36.36: the junction boxes (#8, #13) take the coarse step.
pub const COARSE_BOXES: u32 = 32;
/// §36.36: the pre-pass work of coarse cars runs once per frame (the
/// horizon writer of a coarse car on piece 1 only; the whole pre-pass
/// call #6 on piece 1 only when no part is at the fine step).
pub const COARSE_PREPASS: u32 = 64;
/// §36.36: the lot passes (#11, #14, #15) take the coarse step.
pub const COARSE_LOTS: u32 = 128;
/// §36.36: every part bit.
pub const COARSE_PARTS: u32 = COARSE_BOXES | COARSE_PREPASS | COARSE_LOTS;
/// §36.36: the new form (`none`, or [`CAR_STEP_TWO_RATE_PARTS_ENV`] set):
/// the part sites (#6, #8, #11, #13, #14, #15) are redirected and counted.
/// Without it (the old form, a list of `queue`, `flow`, `still` only) the
/// mode word is exactly the §36.33.7 mask.
pub const PARTS_FORM: u32 = 256;
/// The class-mode bits: a class, or `none`.
pub const CLASS_MASK: u32 = CLASSES_ALL | MODE_NONE;

/// §36.39: the pre-pass by class, `all` (default: today's pre-pass),
/// `walk` or `walk,lanes`. Valid only with a class list (or `none`) in
/// [`CAR_STEP_TWO_RATE_ENV`], and (other than `all`) not with
/// [`CAR_STEP_TWO_RATE_PARTS_ENV`] values that put the pre-pass on the
/// coarse step.
pub const CAR_STEP_TWO_RATE_PREPASS_ENV: &str = "SC13_CAR_STEP_TWO_RATE_PREPASS";
/// §36.39 mode bit: on pieces 2..k the stop-line walk call `0x73602b` of a
/// car standing in a coarse direction returns at once.
pub const PREPASS_WALK: u32 = 512;
/// §36.39 mode bit (only with [`PREPASS_WALK`]): on pieces 2..k the
/// lane-pass call `0x73604c` of a coarse direction returns at once.
pub const PREPASS_LANES: u32 = 1024;

/// §36.39: the flow share, a decimal in `[0.05, 1.0]` with at most 4
/// decimals (unset = `1.0`, today's rule). Valid only with a class list
/// (or `none`).
pub const CAR_STEP_TWO_RATE_FLOW_MIN_ENV: &str = "SC13_CAR_STEP_TWO_RATE_FLOW_MIN";
/// §36.39: the share unit: the threshold is kept in 1/10,000 (`1.0` =
/// 10,000), so every value of the setting is exact.
pub const FLOW_ONE: u32 = 10_000;
/// §36.39: the lowest threshold (`0.05`).
pub const FLOW_MIN_LOW: u32 = 500;

/// §36.39: parses [`CAR_STEP_TWO_RATE_PREPASS_ENV`] (trimmed, ASCII
/// case-insensitive): `all` = `0`; a comma list of `walk` and `lanes`
/// (spaces around items, repeats allowed) that names `walk` = the mode
/// bits. `None` for anything else (`lanes` alone included).
#[must_use]
pub fn parse_prepass(v: &str) -> Option<u32> {
    let v = v.trim();
    if v.eq_ignore_ascii_case("all") {
        return Some(0);
    }
    let mut m = 0;
    for item in v.split(',') {
        let item = item.trim();
        if item.eq_ignore_ascii_case("walk") {
            m |= PREPASS_WALK;
        } else if item.eq_ignore_ascii_case("lanes") {
            m |= PREPASS_LANES;
        } else {
            return None;
        }
    }
    (m & PREPASS_WALK != 0).then_some(m)
}

/// §36.39: parses [`CAR_STEP_TWO_RATE_FLOW_MIN_ENV`] (trimmed): digits,
/// optionally a point and at most 4 decimals (`0.05`, `.5`, `1`, `1.0`,
/// `0.3333`), in `[0.05, 1.0]`. Returns the threshold in 1/10,000
/// ([`FLOW_ONE`] = `1.0`); `None` for anything else (a sign, an exponent,
/// more decimals, out of range).
#[must_use]
pub fn parse_flow_min(v: &str) -> Option<u32> {
    let v = v.trim();
    let (int, frac) = v.split_once('.').unwrap_or((v, ""));
    if (int.is_empty() && frac.is_empty())
        || int.len() > 2
        || frac.len() > 4
        || !int.bytes().chain(frac.bytes()).all(|b| b.is_ascii_digit())
    {
        return None;
    }
    let mut x = 0u32;
    for b in int.bytes() {
        x = x * 10 + u32::from(b - b'0');
    }
    let mut f = 0u32;
    let mut scale = 1_000u32;
    for b in frac.bytes() {
        f += u32::from(b - b'0') * scale;
        scale /= 10;
    }
    let bp = x.checked_mul(FLOW_ONE)?.checked_add(f)?;
    (FLOW_MIN_LOW..=FLOW_ONE).contains(&bp).then_some(bp)
}

/// §36.39: a threshold in 1/10,000 as the log prints it (`0.5000`;
/// `1.0000` for `0`, the unset default).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FlowMin(pub u32);

impl core::fmt::Display for FlowMin {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let bp = if self.0 == 0 { FLOW_ONE } else { self.0 };
        write!(f, "{}.{:04}", bp / FLOW_ONE, bp % FLOW_ONE)
    }
}

/// §36.39: the pre-pass setting of `mode` as the log prints it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrepassName(pub u32);

impl core::fmt::Display for PrepassName {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(
            match (self.0 & PREPASS_WALK != 0, self.0 & PREPASS_LANES != 0) {
                (false, _) => "all",
                (true, false) => "walk",
                (true, true) => "walk,lanes",
            },
        )
    }
}

/// §36.36: the parts at the fine step, a comma list of `boxes`, `prepass`,
/// `lots` (or `none`, or empty: no part at the fine step). Unset = all
/// three (the old form). Valid only with a class list (or `none`) in
/// [`CAR_STEP_TWO_RATE_ENV`].
pub const CAR_STEP_TWO_RATE_PARTS_ENV: &str = "SC13_CAR_STEP_TWO_RATE_PARTS";

/// Part names and the bit each one clears (in print order).
pub const PART_NAMES: [(&str, u32); 3] = [
    ("boxes", COARSE_BOXES),
    ("prepass", COARSE_PREPASS),
    ("lots", COARSE_LOTS),
];

/// Parses [`CAR_STEP_TWO_RATE_ENV`] (trimmed, ASCII case-insensitive):
/// `0` = off (`0`), `1` or `skip` = [`MODE_SKIP`], `none` =
/// [`MODE_NONE`] | [`PARTS_FORM`] (§36.36), or a comma list of `queue`,
/// `flow`, `still` (spaces around items allowed; no empty item, no repeat
/// needed) = the mask of the classes at the fine step. `none` cannot be
/// combined with a class. `None` for anything else.
#[must_use]
pub fn parse_mode(v: &str) -> Option<u32> {
    let v = v.trim();
    if v == "0" {
        return Some(0);
    }
    if v == "1" || v.eq_ignore_ascii_case("skip") {
        return Some(MODE_SKIP);
    }
    let mut m = 0;
    let mut none = false;
    for item in v.split(',') {
        let item = item.trim();
        if item.eq_ignore_ascii_case("none") {
            none = true;
            continue;
        }
        let (_, bit) = CLASS_NAMES
            .iter()
            .find(|(n, _)| item.eq_ignore_ascii_case(n))?;
        m |= bit;
    }
    match (none, m) {
        (true, 0) => Some(MODE_NONE | PARTS_FORM),
        (true, _) | (false, 0) => None,
        (false, m) => Some(m),
    }
}

/// §36.36: parses [`CAR_STEP_TWO_RATE_PARTS_ENV`] (trimmed, ASCII
/// case-insensitive): a comma list of the parts at the fine step from
/// `boxes`, `prepass`, `lots` (spaces around items allowed, repeats
/// allowed, no empty item in a non-empty list), or `none` / an empty value
/// (no part at the fine step; an empty value cannot be set on Windows, so
/// `none` is the usable spelling there). Returns the [`COARSE_PARTS`] bits
/// of the parts NOT listed; `None` for anything else.
#[must_use]
pub fn parse_parts(v: &str) -> Option<u32> {
    let v = v.trim();
    if v.is_empty() || v.eq_ignore_ascii_case("none") {
        return Some(COARSE_PARTS);
    }
    let mut coarse = COARSE_PARTS;
    for item in v.split(',') {
        let item = item.trim();
        let (_, bit) = PART_NAMES
            .iter()
            .find(|(n, _)| item.eq_ignore_ascii_case(n))?;
        coarse &= !bit;
    }
    Some(coarse)
}

/// `true` for a class list (not off, not the skip rule); §36.36: `none`
/// included.
#[must_use]
pub const fn is_classes(mode: u32) -> bool {
    mode & MODE_SKIP == 0 && mode & CLASS_MASK != 0
}

/// §36.36: the parts at the fine step of `mode`, as the log prints them:
/// `boxes,prepass,lots` (the old form always), or `none`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PartsName(pub u32);

impl core::fmt::Display for PartsName {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let mut first = true;
        for (n, b) in PART_NAMES {
            if self.0 & b == 0 {
                if !first {
                    f.write_str(",")?;
                }
                f.write_str(n)?;
                first = false;
            }
        }
        if first {
            f.write_str("none")?;
        }
        Ok(())
    }
}

/// §36.36: the install line of the new form (`car_step two-rate classes:
/// ...`), with the redirected sites `sites` and the walk name `walk`.
#[derive(Clone, Copy, Debug)]
pub struct ClassInstall<'a> {
    /// The mode.
    pub mode: u32,
    /// The site list (` #7 0x736135->0x735300 follow ret 0x10 two-rate;
    /// ...`).
    pub sites: &'a str,
    /// `walk fast` or `walk checked`.
    pub walk: &'a str,
}

impl core::fmt::Display for ClassInstall<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let m = self.mode;
        write!(
            f,
            "car_step two-rate classes: {}; parts fine {}; link directions: one class per frame from the previous frame's integrator walks (still, flow, queue; no record, refused walk, beyond the table: queue); fine classes run on every piece with the piece's step, the others once on piece 1 with [veh + 0x29c] = dt (swapped around the call, h put back) and return at once on pieces 2..k (eax kept); ",
            ModeName(m),
            PartsName(m)
        )?;
        f.write_str(if m & COARSE_BOXES != 0 {
            "boxes coarse: #8 and #13 once on piece 1 with h = dt (the box writer 0x735e29 too), return at once on pieces 2..k; "
        } else {
            "boxes fine on every piece (#8 and #13 counted); "
        })?;
        f.write_str(if m & COARSE_PREPASS == 0 {
            "pre-pass fine: the writer of coarse cars with h = dt on every piece; "
        } else if m & CLASSES_ALL == 0 && m & COARSE_BOXES != 0 && m & COARSE_LOTS != 0 {
            "pre-pass coarse: the writer of coarse cars with h = dt on piece 1; no part is fine, so #6 returns at once on pieces 2..k; "
        } else {
            "pre-pass coarse: the body runs on every piece (fine cars need it), the writer of coarse cars with h = dt on piece 1 and left alone on pieces 2..k; "
        })?;
        f.write_str(if m & COARSE_LOTS != 0 {
            "lots coarse: #11, #14, #15 once on piece 1 with h = dt, return at once on pieces 2..k; "
        } else {
            "lots fine on every piece (counted); "
        })?;
        write!(
            f,
            "pose / commit, compaction, sorts, spawn on every piece; the cull of a link direction on piece 1 and on later pieces where it is fine; dt > 0.1, one piece, pass-through, kill switch, disarm: all fine, table reset; a part call on another this: fine (counted); table {TABLE_LINKS} links; CHANGES the game;{} {}",
            self.sites, self.walk
        )
    }
}

// ---------------------------------------------------------------------------
// §36.36 the per-piece plan of the parts.

/// Plan bit: a class-mode two-rate piece of the new form (the part stubs
/// act and count only with it; `0` = every part at the fine step, nothing
/// counted).
pub const PLAN_ON: u32 = 1;
/// Plan bit: a later piece (`j >= 2`).
pub const PLAN_LATER: u32 = 2;
/// Plan bit: box calls (#8, #13) run with `[veh + 0x29c]` = `dt` (piece 1,
/// boxes coarse).
pub const PLAN_BOX_COARSE: u32 = 4;
/// Plan bit: box calls return at once (later piece, boxes coarse).
pub const PLAN_BOX_SKIP: u32 = 8;
/// Plan bit: lot calls (#11, #14, #15) run with `dt` (piece 1, lots
/// coarse).
pub const PLAN_LOT_COARSE: u32 = 16;
/// Plan bit: lot calls return at once (later piece, lots coarse).
pub const PLAN_LOT_SKIP: u32 = 32;
/// Plan bit: the pre-pass call #6 returns at once (later piece, every
/// part coarse: no car steps in this piece).
pub const PLAN_PREPASS_SKIP: u32 = 64;
/// Plan bit: the horizon writer calls of coarse cars return at once
/// (later piece, pre-pass coarse).
pub const PLAN_WRITER_LEAVE: u32 = 128;
/// Plan bit: the box horizon writer `0x735e29` runs with `dt` (boxes
/// coarse; piece 1, or a later piece with the pre-pass fine).
pub const PLAN_BOX_WRITER_SWAP: u32 = 256;
/// §36.39 plan bit: a piece of a class frame with [`PREPASS_WALK`] (the
/// walk and lane stubs count piece-1 calls with it). Independent of the
/// part bits above (also in the old form).
pub const PLAN_PC: u32 = 512;
/// §36.39 plan bit: a later piece (`j >= 2`) of such a frame: the walk and
/// lane stubs decide.
pub const PLAN_PC_LATER: u32 = 1024;

/// §36.39: the pre-pass bits of the plan of piece `piece` of `mode`.
#[must_use]
pub const fn plan_prepass(mode: u32, piece: u32) -> u32 {
    if piece == 0 || !is_classes(mode) || mode & PREPASS_WALK == 0 {
        0
    } else if piece >= 2 {
        PLAN_PC | PLAN_PC_LATER
    } else {
        PLAN_PC
    }
}

/// §36.36: the plan of piece `piece` (1-based; `0` = not in a two-rate
/// piece) of a frame of `mode`. `0` for the skip rule, the old form, and
/// outside two-rate pieces. §36.39: plus [`plan_prepass`] (`0` without
/// [`PREPASS_WALK`], so every earlier plan is unchanged).
#[must_use]
pub const fn plan_for(mode: u32, piece: u32) -> u32 {
    let pc = plan_prepass(mode, piece);
    if piece == 0 || !is_classes(mode) || mode & PARTS_FORM == 0 {
        return pc;
    }
    let later = piece >= 2;
    let boxes = mode & COARSE_BOXES != 0;
    let lots = mode & COARSE_LOTS != 0;
    let prepass = mode & COARSE_PREPASS != 0;
    let mut p = PLAN_ON;
    if later {
        p |= PLAN_LATER;
    }
    if boxes {
        p |= if later {
            PLAN_BOX_SKIP
        } else {
            PLAN_BOX_COARSE
        };
    }
    if lots {
        p |= if later {
            PLAN_LOT_SKIP
        } else {
            PLAN_LOT_COARSE
        };
    }
    if later && prepass {
        p |= PLAN_WRITER_LEAVE;
        // No car steps on a later piece: no link class, no box, no lot at
        // the fine step.
        if mode & CLASSES_ALL == 0 && boxes && lots {
            p |= PLAN_PREPASS_SKIP;
        }
    }
    if boxes && !(later && prepass) {
        p |= PLAN_BOX_WRITER_SWAP;
    }
    p | pc
}

/// §36.36: a part call site.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PartSite {
    /// #8 `0x7361c8` → `0x735300`, car-following of a box direction.
    BoxFollow,
    /// #13 `0x736406` → `0x7339e0`, the integrator of a box direction.
    BoxIntegrate,
    /// #11 `0x7362c9` → `0x72f5f0`, lot-path following.
    LotFollow,
    /// #14 `0x7364df` → `0x72d3d0`, lot drive.
    LotDrive,
    /// #15 `0x7364f7` → `0x72e970`, lot departure.
    LotDepart,
    /// #6 `0x7360b7` → `0x735d90`, the pre-pass.
    Prepass,
    /// `0x735e29` → `0x72e2c0`, the pre-pass horizon writer of box cars.
    BoxWriter,
}

/// §36.36: what a part call does under `plan` and how it is counted:
/// exactly the tests of the part stubs (`live`), in their order. `this_ok`:
/// the call's `this` is the frame's vehicle (otherwise the call runs at
/// the fine step and counts `other this`).
pub fn part_call(cells: &Cells, plan: u32, this_ok: bool, site: PartSite) -> Act {
    if plan & PLAN_ON == 0 {
        return Act::Fine;
    }
    if !this_ok {
        cells.add(Cell::OtherThis, 1);
        return Act::Fine;
    }
    let pick = |skip: u32, coarse: u32, cs: Cell, cc: Cell, cf: Cell| {
        if plan & skip != 0 {
            cells.add(cs, 1);
            Act::Skip
        } else if plan & coarse != 0 {
            cells.add(cc, 1);
            Act::Coarse
        } else {
            cells.add(cf, 1);
            Act::Fine
        }
    };
    match site {
        PartSite::BoxFollow => pick(
            PLAN_BOX_SKIP,
            PLAN_BOX_COARSE,
            Cell::BoxFollowSkip,
            Cell::BoxFollowCoarse,
            Cell::BoxFollowFine,
        ),
        PartSite::BoxIntegrate => pick(
            PLAN_BOX_SKIP,
            PLAN_BOX_COARSE,
            Cell::BoxIntSkip,
            Cell::BoxIntCoarse,
            Cell::BoxIntFine,
        ),
        PartSite::LotFollow | PartSite::LotDrive | PartSite::LotDepart => pick(
            PLAN_LOT_SKIP,
            PLAN_LOT_COARSE,
            Cell::LotSkip,
            Cell::LotCoarse,
            Cell::LotFine,
        ),
        PartSite::Prepass => {
            if plan & PLAN_LATER == 0 {
                Act::Fine
            } else if plan & PLAN_PREPASS_SKIP != 0 {
                cells.add(Cell::PrepassSkip, 1);
                Act::Skip
            } else {
                cells.add(Cell::PrepassRun, 1);
                Act::Fine
            }
        }
        PartSite::BoxWriter => {
            if plan & PLAN_BOX_WRITER_SWAP != 0 {
                cells.add(Cell::BoxSwaps, 1);
                Act::Coarse
            } else if plan & PLAN_WRITER_LEAVE != 0 && plan & PLAN_BOX_SKIP != 0 {
                cells.add(Cell::WriterLeftBoxes, 1);
                Act::Skip
            } else {
                Act::Fine
            }
        }
    }
}

/// §36.36: the box cars of a box direction's car-following call on piece 1
/// (the `Live` walk of its vector; `fell_back`: the walk took the checked
/// path).
pub fn box_cars(cells: &Cells, walk: Result<VecCount, Refusal>, fell_back: bool) {
    if fell_back {
        cells.add(Cell::WalkChecked, 1);
    }
    match walk {
        Ok(w) => cells.add(Cell::BoxCars, w.live),
        Err(_) => cells.add(Cell::BoxWalkRefused, 1),
    }
}

/// A mode as the log prints it: `skip`, or `fine queue,flow`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ModeName(pub u32);

impl core::fmt::Display for ModeName {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        if self.0 & MODE_SKIP != 0 {
            return f.write_str("skip");
        }
        f.write_str("fine ")?;
        let mut first = true;
        for (n, b) in [
            ("queue", CLASS_QUEUE),
            ("flow", CLASS_FLOW),
            ("still", CLASS_STILL),
        ] {
            if self.0 & b != 0 {
                if !first {
                    f.write_str(",")?;
                }
                f.write_str(n)?;
                first = false;
            }
        }
        if first {
            f.write_str("none")?;
        }
        Ok(())
    }
}

/// Links per direction table (links at or above are always processed).
pub const TABLE_LINKS: u32 = 32_768;
/// Table entries (`link · 2 + dir`).
pub const TABLE_DIRS: usize = TABLE_LINKS as usize * 2;

/// One direction's record (main thread; plain loads and stores).
#[derive(Debug)]
pub struct Rec {
    /// Serial of the piece of the last car-following call (`0` = none).
    follow: AtomicU32,
    /// `begin`, `end`, live count of the vector at that call.
    begin: AtomicU32,
    end: AtomicU32,
    live: AtomicU32,
    /// Serial of the last piece in which an entry moved (or whose walk was
    /// refused).
    moved: AtomicU32,
    /// Serial of the piece whose two calls are skipped.
    skip: AtomicU32,
    /// Classes: the frame serial the accumulators belong to.
    acc_frame: AtomicU32,
    /// Classes: accumulator flags of that frame ([`ACC_MOVED`],
    /// [`ACC_NOT_ALL`], [`ACC_REFUSED`]).
    acc_flags: AtomicU32,
    /// Classes: the frame serial of `class`.
    class_frame: AtomicU32,
    /// Classes: the class of that frame.
    class: AtomicU32,
    /// Classes: cars that left in the coarse step of that frame.
    left: AtomicU32,
    /// §36.39: live entries that moved, summed over the processed
    /// integrator calls of the accumulator frame (read with the share rule
    /// only, where those walks count every entry).
    acc_moved: AtomicU32,
    /// §36.39: live entries, summed likewise.
    acc_live: AtomicU32,
    /// §36.39: the frame serial in which the piece-1 car-following walk of
    /// this (coarse) direction stamped its live cars in [`Marks`].
    present: AtomicU32,
    /// §36.39: the frame serial in which the coarse integrator walk marked
    /// its standing cars (the walk stub skips only in that frame; any
    /// other value = every car of the direction counts as moved).
    stand: AtomicU32,
}

/// Accumulator flag: some live entry moved in a processed piece.
pub const ACC_MOVED: u32 = 1;
/// Accumulator flag: some processed piece had a live entry that did not
/// move.
pub const ACC_NOT_ALL: u32 = 2;
/// Accumulator flag: a walk was refused.
pub const ACC_REFUSED: u32 = 4;

impl Rec {
    const fn new() -> Self {
        Self {
            follow: AtomicU32::new(0),
            begin: AtomicU32::new(0),
            end: AtomicU32::new(0),
            live: AtomicU32::new(0),
            moved: AtomicU32::new(0),
            skip: AtomicU32::new(0),
            acc_frame: AtomicU32::new(0),
            acc_flags: AtomicU32::new(0),
            class_frame: AtomicU32::new(0),
            class: AtomicU32::new(0),
            left: AtomicU32::new(0),
            acc_moved: AtomicU32::new(0),
            acc_live: AtomicU32::new(0),
            present: AtomicU32::new(0),
            stand: AtomicU32::new(0),
        }
    }

    fn clear(&self) {
        for w in [
            &self.follow,
            &self.begin,
            &self.end,
            &self.live,
            &self.moved,
            &self.skip,
            &self.acc_frame,
            &self.acc_flags,
            &self.class_frame,
            &self.class,
            &self.left,
            &self.acc_moved,
            &self.acc_live,
            &self.present,
            &self.stand,
        ] {
            w.store(0, Ordering::Relaxed);
        }
    }
}

/// The direction table.
#[derive(Debug)]
pub struct Table {
    recs: [Rec; TABLE_DIRS],
    /// §36.39: the flow threshold in 1/10,000 (`0` or [`FLOW_ONE`] =
    /// today's rule, [`classify`]); not cleared by [`Self::clear`].
    flow_min: AtomicU32,
}

impl Default for Table {
    fn default() -> Self {
        Self::new()
    }
}

impl Table {
    /// Every record empty.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            recs: [const { Rec::new() }; TABLE_DIRS],
            flow_min: AtomicU32::new(0),
        }
    }

    /// §36.39: sets the flow threshold (1/10,000; `0` = unset).
    pub fn set_flow_min(&self, bp: u32) {
        self.flow_min.store(bp, Ordering::Relaxed);
    }

    /// §36.39: the flow threshold (1/10,000; `0` = unset).
    #[must_use]
    pub fn flow_min(&self) -> u32 {
        self.flow_min.load(Ordering::Relaxed)
    }

    /// §36.39: `true` if the share rule is on (a threshold below `1.0`):
    /// the integrator walks of fine calls must then count every entry.
    #[must_use]
    pub fn share_rule(&self) -> bool {
        let bp = self.flow_min();
        bp != 0 && bp < FLOW_ONE
    }

    /// Clears every record.
    pub fn clear(&self) {
        for r in &self.recs {
            r.clear();
        }
    }

    fn rec(&self, link: u32, dir: u32) -> Option<&Rec> {
        if link >= TABLE_LINKS || dir > 1 {
            return None;
        }
        self.recs.get((link * 2 + dir) as usize)
    }
}

/// The piece state of the call now running (main thread).
#[derive(Debug)]
pub struct PieceState {
    /// 1-based piece of the current two-rate frame; `0` = not in one.
    piece: AtomicU32,
    /// Serial of the current piece (never `0` while `piece != 0`).
    serial: AtomicU32,
    /// Classes: serial of the current frame (never `0`).
    frame: AtomicU32,
    /// Classes: the frame's `dt` (`f32` bits), the coarse step (the stubs
    /// read it).
    dt: AtomicU32,
    /// Classes: the frame's last piece (`k`).
    last: AtomicU32,
    /// The mode of this frame (`0` = none, [`MODE_SKIP`], or a class
    /// mask): set with the frame.
    mode: AtomicU32,
    /// §36.36: the plan of the parts for the current piece ([`plan_for`];
    /// `0` outside a two-rate piece). The part stubs read it raw (the last
    /// field, so the offsets of the others are unchanged).
    plan: AtomicU32,
}

/// The highest serial before the table is cleared and the serial starts
/// again (never reached in practice: about 236 days of 7 pieces at 30 fps).
const SERIAL_WRAP: u32 = u32::MAX - 8;

impl Default for PieceState {
    fn default() -> Self {
        Self::new()
    }
}

impl PieceState {
    /// Not in a two-rate frame.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            piece: AtomicU32::new(0),
            serial: AtomicU32::new(1),
            frame: AtomicU32::new(1),
            dt: AtomicU32::new(0),
            last: AtomicU32::new(0),
            mode: AtomicU32::new(0),
            plan: AtomicU32::new(0),
        }
    }

    /// Classes: `(frame serial, dt bits, last piece)` now.
    #[must_use]
    pub fn frame(&self) -> (u32, u32, u32) {
        (
            self.frame.load(Ordering::Relaxed),
            self.dt.load(Ordering::Relaxed),
            self.last.load(Ordering::Relaxed),
        )
    }

    /// The mode of the frame now running (`0` outside a two-rate frame).
    #[must_use]
    pub fn mode(&self) -> u32 {
        self.mode.load(Ordering::Relaxed)
    }

    /// §36.36: the plan of the parts for the piece now running (`0`
    /// outside a two-rate piece).
    #[must_use]
    pub fn plan(&self) -> u32 {
        self.plan.load(Ordering::Relaxed)
    }

    /// Starts a two-rate frame of `mode` with `dt` (bits) and `k` pieces:
    /// the next frame serial (classes).
    pub fn begin_frame(&self, table: &Table, mode: u32, dt_bits: u32, k: u32) {
        let mut f = self.frame.load(Ordering::Relaxed).wrapping_add(1);
        if f >= SERIAL_WRAP || f == 0 {
            table.clear();
            f = 1;
        }
        self.frame.store(f, Ordering::Relaxed);
        self.dt.store(dt_bits, Ordering::Relaxed);
        self.last.store(k, Ordering::Relaxed);
        self.mode.store(mode, Ordering::Relaxed);
    }

    /// `(piece, serial)` now.
    #[must_use]
    pub fn now(&self) -> (u32, u32) {
        (
            self.piece.load(Ordering::Relaxed),
            self.serial.load(Ordering::Relaxed),
        )
    }

    /// Starts piece `piece` (1-based) of a two-rate frame: the next serial.
    pub fn begin(&self, table: &Table, piece: u32) {
        let mut s = self.serial.load(Ordering::Relaxed).wrapping_add(1);
        if s >= SERIAL_WRAP || s == 0 {
            table.clear();
            s = 1;
        }
        self.serial.store(s, Ordering::Relaxed);
        self.piece.store(piece, Ordering::Relaxed);
        self.plan.store(
            plan_for(self.mode.load(Ordering::Relaxed), piece),
            Ordering::Relaxed,
        );
    }

    /// Ends the frame's two-rate pieces: nothing is skipped until the next
    /// [`Self::begin`].
    pub fn end(&self) {
        self.piece.store(0, Ordering::Relaxed);
        self.mode.store(0, Ordering::Relaxed);
        self.plan.store(0, Ordering::Relaxed);
    }

    /// Resets: nothing is skipped and no record of an earlier piece or
    /// frame matches the next one (both serials jump by 2).
    pub fn reset(&self, table: &Table) {
        self.piece.store(0, Ordering::Relaxed);
        self.mode.store(0, Ordering::Relaxed);
        self.plan.store(0, Ordering::Relaxed);
        let mut s = self.serial.load(Ordering::Relaxed).wrapping_add(2);
        let mut f = self.frame.load(Ordering::Relaxed).wrapping_add(2);
        if s >= SERIAL_WRAP || s == 0 || f >= SERIAL_WRAP || f == 0 {
            table.clear();
            s = 1;
            f = 1;
        }
        self.serial.store(s, Ordering::Relaxed);
        self.frame.store(f, Ordering::Relaxed);
    }
}

// ---------------------------------------------------------------------------
// Decisions.

/// Why a car-following call ran.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Why {
    /// Not in a two-rate piece.
    Inactive,
    /// Piece 1.
    First,
    /// An entry moved in the previous piece.
    Moved,
    /// The vector changed since the previous piece's call.
    Changed,
    /// A read was refused.
    Refused,
    /// No record for the previous piece.
    NoRecord,
    /// The link is beyond the table.
    Overflow,
}

/// The decision at the car-following site.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Decision {
    /// Call the original.
    Process(Why),
    /// Skip this piece's car-following and integrator calls.
    Skip,
}

/// One frame's two-rate cells (main thread; plain loads and stores).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Cell {
    /// Car-following calls on piece 1.
    FollowFirst = 0,
    /// Car-following calls processed on later pieces.
    FollowLater = 1,
    /// Car-following calls skipped.
    FollowSkip = 2,
    /// Integrator calls on piece 1.
    IntFirst = 3,
    /// Integrator calls processed on later pieces.
    IntLater = 4,
    /// Integrator calls skipped.
    IntSkip = 5,
    /// Integrator calls on later pieces with no decision for the piece
    /// (processed; also in `IntLater`).
    IntNoDecision = 6,
    /// Live cars of the car-following calls on later pieces (all
    /// directions).
    LiveLater = 7,
    /// Live cars of the skipped directions on later pieces.
    LiveSkip = 8,
    /// Activations: an entry moved in the previous piece.
    ActMoved = 9,
    /// Activations: the vector changed.
    ActChanged = 10,
    /// Activations: a read was refused.
    ActRefused = 11,
    /// Activations: no record for the previous piece.
    ActNoRecord = 12,
    /// Calls of links beyond the table (both sites, later pieces).
    Overflow = 13,
    /// Calls of either site outside a two-rate piece.
    Inactive = 14,
    /// Classes: directions classed `still` (once per frame each).
    DirsStill = 15,
    /// Classes: directions classed `flow`.
    DirsFlow = 16,
    /// Classes: directions classed `queue` (no record, refused and
    /// overflow included).
    DirsQueue = 17,
    /// Classes: of the `queue` directions, those with no record of the
    /// previous frame.
    NoRecord = 18,
    /// Classes: of those, those with a refused walk in the previous frame.
    Refused = 19,
    /// Classes: live cars of `still` directions (at their piece-1
    /// car-following call).
    LiveStill = 20,
    /// Classes: live cars of `flow` directions.
    LiveFlow = 21,
    /// Classes: live cars of `queue` directions.
    LiveQueue = 22,
    /// Classes: car-following calls at the fine step.
    FollowFine = 23,
    /// Classes: car-following calls at the coarse step (piece 1).
    FollowCoarse = 24,
    /// Classes: integrator calls at the fine step.
    IntFine = 25,
    /// Classes: integrator calls at the coarse step (piece 1).
    IntCoarse = 26,
    /// Classes: `still` -> `queue`.
    StillToQueue = 27,
    /// Classes: `flow` -> `queue`.
    FlowToQueue = 28,
    /// Classes: `queue` -> `flow`.
    QueueToFlow = 29,
    /// Classes: `queue` -> `still`.
    QueueToStill = 30,
    /// Classes: `still` <-> `flow`.
    StillFlow = 31,
    /// Classes: cars that left a coarse direction in its coarse step (dead
    /// entries after the call: to any link or box, or an arrival).
    LeftCoarse = 32,
    /// Classes: cars a coarse direction gained after its coarse step
    /// (live at its last car-following call + left - live at piece 1; a
    /// lower bound).
    GainedCoarse = 33,
    /// Classes: horizon writer calls swapped to `dt` (pre-pass, coarse
    /// cars).
    Swaps = 34,
    /// Classes: horizon writer calls of fine cars (not swapped).
    PrepassFine = 35,
    /// §36.35: two-rate walks (car-following signature, after the
    /// integrator) that took the checked path because the container window
    /// was invalid (`SC13_CAR_STEP_WALK=fast`).
    WalkChecked = 36,
    /// §36.35.8: gridlock-cull calls (#19) on later pieces that ran (a
    /// fine direction, or fail open).
    CullRun = 37,
    /// §36.35.8: gridlock-cull calls on later pieces skipped (the
    /// direction's car-following and integrator are skipped or were coarse
    /// in this frame).
    CullSkip = 38,
    /// §36.35.8: of the cull calls that ran on later pieces, those whose
    /// `vec` is not a link direction's vector of the container (run, fail
    /// open).
    CullUnmatched = 39,
    /// §36.36: box car-following calls (#8) at the fine step in a
    /// two-rate piece of the new form.
    BoxFollowFine = 40,
    /// §36.36: box car-following calls at the coarse step (piece 1).
    BoxFollowCoarse = 41,
    /// §36.36: box car-following calls skipped (later pieces).
    BoxFollowSkip = 42,
    /// §36.36: box integrator calls (#13) at the fine step.
    BoxIntFine = 43,
    /// §36.36: box integrator calls at the coarse step (piece 1).
    BoxIntCoarse = 44,
    /// §36.36: box integrator calls skipped (later pieces).
    BoxIntSkip = 45,
    /// §36.36: live cars of the box directions at their piece-1
    /// car-following call.
    BoxCars = 46,
    /// §36.36: of those calls, the walks that were refused (not counted in
    /// `BoxCars`; the decision does not read the vector).
    BoxWalkRefused = 47,
    /// §36.36: box horizon writer calls (`0x735e29`) swapped to `dt`.
    BoxSwaps = 48,
    /// §36.36: link horizon writer calls (`0x735ecc`) of coarse cars left
    /// alone on later pieces (pre-pass coarse).
    WriterLeftLinks = 49,
    /// §36.36: box horizon writer calls left alone on later pieces.
    WriterLeftBoxes = 50,
    /// §36.36: pre-pass calls (#6) that ran on later pieces.
    PrepassRun = 51,
    /// §36.36: pre-pass calls skipped on later pieces (every part coarse).
    PrepassSkip = 52,
    /// §36.36: lot calls (#11, #14, #15) at the fine step.
    LotFine = 53,
    /// §36.36: lot calls at the coarse step (piece 1).
    LotCoarse = 54,
    /// §36.36: lot calls skipped (later pieces).
    LotSkip = 55,
    /// §36.36: part calls whose `this` is not the frame's vehicle (run at
    /// the fine step).
    OtherThis = 56,
    /// §36.39: stop-line walk calls (`0x73602b`) on piece 1 (run).
    WalkFirst = 57,
    /// §36.39: walk calls on later pieces that ran because the direction
    /// is at the fine step (a fine class, no class this frame, or a link
    /// beyond the table).
    WalkFine = 58,
    /// §36.39: walk calls on later pieces of a coarse direction without
    /// marks this frame (its piece-1 walks were refused or took the
    /// checked path): every car counts as moved (run).
    WalkAllMoved = 59,
    /// §36.39: walk calls on later pieces of a marked coarse direction
    /// whose car is not marked standing (it moved, it arrived after the
    /// piece-1 car-following call, or its `+0` changed) (run).
    WalkNotStanding = 60,
    /// §36.39: walk calls on later pieces whose `transIdx` is negative or
    /// at or above [`MARK_IDX`] (run).
    WalkIndex = 61,
    /// §36.39: walk calls skipped (`ret 0xc`).
    WalkSkip = 62,
    /// §36.39: lane-pass calls (`0x73604c`) on piece 1 (run).
    LaneFirst = 63,
    /// §36.39: lane-pass calls on later pieces that ran (a fine class, no
    /// class this frame, or a link beyond the table).
    LaneFine = 64,
    /// §36.39: lane-pass calls skipped (`ret 0x10`).
    LaneSkip = 65,
    /// §36.39: walk or lane-pass calls on later pieces whose `this` is not
    /// the frame's vehicle (run).
    PrepassOtherThis = 66,
    /// §36.39: cars marked standing on piece 1 (coarse directions).
    StandCars = 67,
    /// §36.39: coarse directions whose piece-1 walks gave marks.
    StandDirs = 68,
    /// §36.39: coarse directions whose piece-1 walks gave no marks (a
    /// refused walk, the checked path, or no piece-1 stamp).
    StandUnavailable = 69,
    /// §36.39: directions classed `flow` by the share rule that the flag
    /// rule would class `queue` (some live entry did not move).
    FlowByShare = 70,
}

/// Number of [`Cell`]s.
pub const CELLS: usize = 71;

/// Per-frame cells. §36.36: `repr(transparent)`, so the part stubs can
/// count with a plain `inc` at `CELLS_LIVE + 4 · cell`.
#[derive(Debug)]
#[repr(transparent)]
pub struct Cells {
    c: [AtomicU32; CELLS],
}

impl Default for Cells {
    fn default() -> Self {
        Self::new()
    }
}

impl Cells {
    /// Zeroed.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            c: [const { AtomicU32::new(0) }; CELLS],
        }
    }

    /// Adds `v` to `cell`.
    pub fn add(&self, cell: Cell, v: u32) {
        if let Some(c) = self.c.get(cell as usize) {
            c.store(c.load(Ordering::Relaxed).wrapping_add(v), Ordering::Relaxed);
        }
    }

    /// Takes (reads and zeroes) every cell.
    #[must_use]
    pub fn take(&self) -> [u32; CELLS] {
        let mut out = [0u32; CELLS];
        for (d, c) in out.iter_mut().zip(&self.c) {
            *d = c.swap(0, Ordering::Relaxed);
        }
        out
    }
}

/// The decision at the car-following site of `(link, dir)` with the
/// vector census `sig` (begin, end, live) read before the call; writes the
/// direction's record and counts. Pure apart from `table` and `cells`.
pub fn decide(
    table: &Table,
    cells: &Cells,
    (piece, serial): (u32, u32),
    link: u32,
    dir: u32,
    sig: Result<VecCount, Refusal>,
) -> Decision {
    if piece == 0 {
        cells.add(Cell::Inactive, 1);
        return Decision::Process(Why::Inactive);
    }
    let first = piece == 1;
    let count = |why: Why| {
        if first {
            cells.add(Cell::FollowFirst, 1);
        } else {
            cells.add(Cell::FollowLater, 1);
            let c = match why {
                Why::Moved => Some(Cell::ActMoved),
                Why::Changed => Some(Cell::ActChanged),
                Why::Refused => Some(Cell::ActRefused),
                Why::NoRecord => Some(Cell::ActNoRecord),
                Why::Overflow => Some(Cell::Overflow),
                Why::First | Why::Inactive => None,
            };
            if let Some(c) = c {
                cells.add(c, 1);
            }
        }
        Decision::Process(why)
    };
    if !first && let Ok(s) = sig {
        cells.add(Cell::LiveLater, s.live);
    }
    let Some(r) = table.rec(link, dir) else {
        return count(if first { Why::First } else { Why::Overflow });
    };
    let Ok(s) = sig else {
        // No record for this piece: the next piece processes too.
        r.follow.store(0, Ordering::Relaxed);
        return count(if first { Why::First } else { Why::Refused });
    };
    let prev = serial.wrapping_sub(1);
    let had = r.follow.load(Ordering::Relaxed) == prev && prev != 0;
    let moved = r.moved.load(Ordering::Relaxed) == prev && prev != 0;
    let changed = r.begin.load(Ordering::Relaxed) != s.begin
        || r.end.load(Ordering::Relaxed) != s.end
        || r.live.load(Ordering::Relaxed) != s.live;
    r.follow.store(serial, Ordering::Relaxed);
    r.begin.store(s.begin, Ordering::Relaxed);
    r.end.store(s.end, Ordering::Relaxed);
    r.live.store(s.live, Ordering::Relaxed);
    if first {
        return count(Why::First);
    }
    if !had {
        return count(Why::NoRecord);
    }
    if moved {
        return count(Why::Moved);
    }
    if changed {
        return count(Why::Changed);
    }
    r.skip.store(serial, Ordering::Relaxed);
    cells.add(Cell::FollowSkip, 1);
    cells.add(Cell::LiveSkip, s.live);
    Decision::Skip
}

/// `true` if the integrator call of `(link, dir)` is skipped in this
/// piece (its car-following call decided so); counts the call.
pub fn integrator_skips(
    table: &Table,
    cells: &Cells,
    (piece, serial): (u32, u32),
    link: u32,
    dir: u32,
) -> bool {
    if piece == 0 {
        cells.add(Cell::Inactive, 1);
        return false;
    }
    if piece == 1 {
        cells.add(Cell::IntFirst, 1);
        return false;
    }
    let Some(r) = table.rec(link, dir) else {
        cells.add(Cell::IntLater, 1);
        cells.add(Cell::Overflow, 1);
        return false;
    };
    if r.skip.load(Ordering::Relaxed) == serial {
        cells.add(Cell::IntSkip, 1);
        return true;
    }
    cells.add(Cell::IntLater, 1);
    if r.follow.load(Ordering::Relaxed) != serial {
        cells.add(Cell::IntNoDecision, 1);
    }
    false
}

/// After a processed integrator call of `(link, dir)`: notes a move (any
/// live entry with a position or lane not yet committed) or a refused walk
/// (fail open) for the next piece.
pub fn after_integrator(
    table: &Table,
    (piece, serial): (u32, u32),
    link: u32,
    dir: u32,
    walk: Result<VecCount, Refusal>,
) {
    if piece == 0 {
        return;
    }
    let Some(r) = table.rec(link, dir) else {
        return;
    };
    let active = match walk {
        Ok(c) => c.changed > 0,
        Err(_) => true,
    };
    if active {
        r.moved.store(serial, Ordering::Relaxed);
    }
}

// ---------------------------------------------------------------------------
// Classes (§36.33.7).

/// What a call of a class-mode site does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Act {
    /// The original with the piece's step.
    Fine = 0,
    /// Return at once (pieces 2..k of a coarse direction).
    Skip = 1,
    /// The original with `[veh + 0x29c]` = the frame's `dt` (piece 1 of a
    /// coarse direction; the pre-pass writer on every piece).
    Coarse = 2,
}

/// The class from one frame's accumulator flags.
#[must_use]
pub const fn classify(flags: u32) -> u32 {
    if flags & ACC_REFUSED != 0 {
        CLASS_QUEUE
    } else if flags & ACC_MOVED == 0 {
        CLASS_STILL
    } else if flags & ACC_NOT_ALL == 0 {
        CLASS_FLOW
    } else {
        CLASS_QUEUE
    }
}

/// §36.39: the class from one frame's accumulator flags and counts with
/// the flow threshold `bp` (1/10,000). `bp` of `0` or at least
/// [`FLOW_ONE`]: exactly [`classify`]. Otherwise a refused walk is
/// `queue`, no mover `still`, and a direction with at least one mover is
/// `flow` if `moved / live >= bp / 10,000`, compared as `moved · 10,000 >=
/// live · bp` in 64 bits (exact), else `queue`.
#[must_use]
pub const fn classify_share(flags: u32, moved: u32, live: u32, bp: u32) -> u32 {
    if bp == 0 || bp >= FLOW_ONE || flags & ACC_REFUSED != 0 || flags & ACC_MOVED == 0 {
        return classify(flags);
    }
    if moved as u64 * FLOW_ONE as u64 >= live as u64 * bp as u64 {
        CLASS_FLOW
    } else {
        CLASS_QUEUE
    }
}

/// The class of `(link, dir)` in the frame now running: computed at the
/// first call of the frame from the previous frame's accumulators (no
/// record, or a link beyond the table: `queue`), which then start again
/// for this frame. Counts the class and its change.
pub fn class_of(table: &Table, cells: &Cells, frame: u32, link: u32, dir: u32) -> u32 {
    let Some(r) = table.rec(link, dir) else {
        return CLASS_QUEUE;
    };
    if r.class_frame.load(Ordering::Relaxed) == frame {
        return r.class.load(Ordering::Relaxed);
    }
    let prev = frame.wrapping_sub(1);
    let had = prev != 0 && r.acc_frame.load(Ordering::Relaxed) == prev;
    let flags = r.acc_flags.load(Ordering::Relaxed);
    // §36.39: with the share rule (a threshold below 1) from the counts;
    // otherwise exactly the flag rule.
    let c = if had {
        classify_share(
            flags,
            r.acc_moved.load(Ordering::Relaxed),
            r.acc_live.load(Ordering::Relaxed),
            table.flow_min(),
        )
    } else {
        CLASS_QUEUE
    };
    if had && c == CLASS_FLOW && classify(flags) != CLASS_FLOW {
        cells.add(Cell::FlowByShare, 1);
    }
    if r.class_frame.load(Ordering::Relaxed) == prev && prev != 0 {
        let old = r.class.load(Ordering::Relaxed);
        let ch = match (old, c) {
            (CLASS_STILL, CLASS_QUEUE) => Some(Cell::StillToQueue),
            (CLASS_FLOW, CLASS_QUEUE) => Some(Cell::FlowToQueue),
            (CLASS_QUEUE, CLASS_FLOW) => Some(Cell::QueueToFlow),
            (CLASS_QUEUE, CLASS_STILL) => Some(Cell::QueueToStill),
            (CLASS_STILL, CLASS_FLOW) | (CLASS_FLOW, CLASS_STILL) => Some(Cell::StillFlow),
            _ => None,
        };
        if let Some(ch) = ch {
            cells.add(ch, 1);
        }
    }
    cells.add(
        match c {
            CLASS_STILL => Cell::DirsStill,
            CLASS_FLOW => Cell::DirsFlow,
            _ => Cell::DirsQueue,
        },
        1,
    );
    if !had {
        cells.add(Cell::NoRecord, 1);
    } else if flags & ACC_REFUSED != 0 {
        cells.add(Cell::Refused, 1);
    }
    r.class_frame.store(frame, Ordering::Relaxed);
    r.class.store(c, Ordering::Relaxed);
    r.acc_frame.store(frame, Ordering::Relaxed);
    r.acc_flags.store(0, Ordering::Relaxed);
    r.acc_moved.store(0, Ordering::Relaxed);
    r.acc_live.store(0, Ordering::Relaxed);
    r.left.store(0, Ordering::Relaxed);
    c
}

/// `(piece, frame)` and the fine mask a class-mode call needs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClassNow {
    /// 1-based piece (`0` = not in a two-rate piece).
    pub piece: u32,
    /// The frame serial.
    pub frame: u32,
    /// The last piece of the frame.
    pub last: u32,
    /// The classes at the fine step.
    pub fine: u32,
}

/// The car-following site in class mode. `sig` (the §36.32 walk) is read
/// on piece 1 (live cars by class, the base of `gained`) and on the last
/// piece of a coarse direction (`gained`); `None` on other pieces.
pub fn follow_classes(
    table: &Table,
    cells: &Cells,
    now: ClassNow,
    link: u32,
    dir: u32,
    sig: Option<Result<VecCount, Refusal>>,
) -> Act {
    if now.piece == 0 {
        cells.add(Cell::Inactive, 1);
        return Act::Fine;
    }
    let c = class_of(table, cells, now.frame, link, dir);
    let fine = now.fine & c != 0;
    let r = table.rec(link, dir);
    if r.is_none() {
        cells.add(Cell::Overflow, 1);
    }
    if now.piece == 1 {
        if let Some(Ok(s)) = sig {
            cells.add(
                match c {
                    CLASS_STILL => Cell::LiveStill,
                    CLASS_FLOW => Cell::LiveFlow,
                    _ => Cell::LiveQueue,
                },
                s.live,
            );
            if let Some(r) = r {
                r.live.store(s.live, Ordering::Relaxed);
            }
        }
        if fine {
            cells.add(Cell::FollowFine, 1);
            return Act::Fine;
        }
        cells.add(Cell::FollowCoarse, 1);
        return Act::Coarse;
    }
    if fine {
        cells.add(Cell::FollowFine, 1);
        return Act::Fine;
    }
    cells.add(Cell::FollowSkip, 1);
    if now.piece == now.last
        && let (Some(Ok(s)), Some(r)) = (sig, r)
    {
        let base = r.live.load(Ordering::Relaxed);
        let left = r.left.load(Ordering::Relaxed);
        let gained = s.live.saturating_add(left).saturating_sub(base);
        cells.add(Cell::GainedCoarse, gained);
    }
    Act::Skip
}

/// `true` if the car-following call of `(link, dir)` on this piece needs
/// the walk (`piece 1`, or the last piece of a coarse direction).
pub fn follow_needs_walk(table: &Table, cells: &Cells, now: ClassNow, link: u32, dir: u32) -> bool {
    if now.piece == 1 {
        return true;
    }
    if now.piece == 0 || now.piece != now.last {
        return false;
    }
    now.fine & class_of(table, cells, now.frame, link, dir) == 0
}

/// The integrator site in class mode (before the call).
pub fn integrate_classes(table: &Table, cells: &Cells, now: ClassNow, link: u32, dir: u32) -> Act {
    if now.piece == 0 {
        cells.add(Cell::Inactive, 1);
        return Act::Fine;
    }
    if table.rec(link, dir).is_none() {
        cells.add(Cell::Overflow, 1);
    }
    let c = class_of(table, cells, now.frame, link, dir);
    if now.fine & c != 0 {
        cells.add(Cell::IntFine, 1);
        return Act::Fine;
    }
    if now.piece == 1 {
        cells.add(Cell::IntCoarse, 1);
        return Act::Coarse;
    }
    cells.add(Cell::IntSkip, 1);
    Act::Skip
}

/// After a processed integrator call in class mode: the frame's
/// accumulators, and for a coarse call the cars that left.
pub fn after_integrator_classes(
    table: &Table,
    cells: &Cells,
    now: ClassNow,
    link: u32,
    dir: u32,
    coarse: bool,
    walk: Result<VecCount, Refusal>,
) {
    if now.piece == 0 {
        return;
    }
    let Some(r) = table.rec(link, dir) else {
        return;
    };
    if r.acc_frame.load(Ordering::Relaxed) != now.frame {
        // No class this frame (cannot happen after `integrate_classes`).
        return;
    }
    let mut f = r.acc_flags.load(Ordering::Relaxed);
    match walk {
        Ok(w) => {
            if w.moved > 0 {
                f |= ACC_MOVED;
            }
            if w.moved < w.live {
                f |= ACC_NOT_ALL;
            }
            // §36.39: the counts of the share rule (exact only with the
            // walks that count every entry, which the share rule uses).
            let am = r.acc_moved.load(Ordering::Relaxed);
            r.acc_moved
                .store(am.saturating_add(w.moved), Ordering::Relaxed);
            let al = r.acc_live.load(Ordering::Relaxed);
            r.acc_live
                .store(al.saturating_add(w.live), Ordering::Relaxed);
            if coarse {
                let total = w.end.wrapping_sub(w.begin) / crate::substep_probe::ENTRY_BYTES;
                let dead = total.saturating_sub(w.live);
                r.left.store(dead, Ordering::Relaxed);
                cells.add(Cell::LeftCoarse, dead);
            }
        }
        Err(_) => f |= ACC_REFUSED,
    }
    r.acc_flags.store(f, Ordering::Relaxed);
}

/// §36.35.8: the class of `(link, dir)` decided in `frame`, without the
/// side effects of [`class_of`]: a link beyond the table is `queue` (as
/// [`class_of`] says); `None` if the direction has no class this frame.
#[must_use]
pub fn class_peek(table: &Table, frame: u32, link: u32, dir: u32) -> Option<u32> {
    let Some(r) = table.rec(link, dir) else {
        return Some(CLASS_QUEUE);
    };
    (r.class_frame.load(Ordering::Relaxed) == frame).then(|| r.class.load(Ordering::Relaxed))
}

/// §36.35.8: `true` if the gridlock-cull call (#19) of the link direction
/// `at` (`None`: its `vec` was not matched) is skipped in the piece now
/// running, and counts the call (later pieces only).
///
/// The cull runs on piece 1, outside a two-rate piece, and on a later
/// piece for a direction whose car-following and integrator run at the
/// fine step in that piece. It is skipped on a later piece when they do
/// not: the skip rule skipped the direction in this piece
/// ([`integrator_skips`]: its record's skip serial is this piece's), or
/// in class mode (`class` = the class-mode state) its class this frame is
/// not in the fine list (coarse: one step on piece 1). Fail open (run): no
/// match, no record in the skip rule, no class this frame.
pub fn cull_skips(
    table: &Table,
    cells: &Cells,
    (piece, serial): (u32, u32),
    class: Option<ClassNow>,
    at: Option<(u32, u32)>,
) -> bool {
    if piece < 2 {
        return false;
    }
    let Some((link, dir)) = at else {
        cells.add(Cell::CullRun, 1);
        cells.add(Cell::CullUnmatched, 1);
        return false;
    };
    let skip = match class {
        Some(c) => class_peek(table, c.frame, link, dir).is_some_and(|k| c.fine & k == 0),
        None => table
            .rec(link, dir)
            .is_some_and(|r| r.skip.load(Ordering::Relaxed) == serial),
    };
    cells.add(if skip { Cell::CullSkip } else { Cell::CullRun }, 1);
    skip
}

/// The pre-pass horizon writer in class mode: [`Act::Coarse`] (swap) for
/// a car of a coarse direction on every piece, else [`Act::Fine`].
pub fn prepass_classes(table: &Table, cells: &Cells, now: ClassNow, link: u32, dir: u32) -> Act {
    if now.piece == 0 {
        return Act::Fine;
    }
    if now.fine & class_of(table, cells, now.frame, link, dir) != 0 {
        cells.add(Cell::PrepassFine, 1);
        return Act::Fine;
    }
    cells.add(Cell::Swaps, 1);
    Act::Coarse
}

/// §36.36: [`prepass_classes`] with the pre-pass coarse
/// ([`COARSE_PREPASS`]): a car of a coarse direction gets the writer with
/// `h = dt` on piece 1 and is left alone ([`Act::Skip`], the writer returns
/// at once) on later pieces ([`PLAN_WRITER_LEAVE`] in `plan`); a car of a
/// fine direction gets the writer with the piece's step on every piece.
pub fn prepass_classes_parts(
    table: &Table,
    cells: &Cells,
    now: ClassNow,
    plan: u32,
    link: u32,
    dir: u32,
) -> Act {
    if now.piece == 0 {
        return Act::Fine;
    }
    if now.fine & class_of(table, cells, now.frame, link, dir) != 0 {
        cells.add(Cell::PrepassFine, 1);
        return Act::Fine;
    }
    if plan & PLAN_WRITER_LEAVE != 0 {
        cells.add(Cell::WriterLeftLinks, 1);
        return Act::Skip;
    }
    cells.add(Cell::Swaps, 1);
    Act::Coarse
}

// ---------------------------------------------------------------------------
// §36.39 the pre-pass by class: the per-car marks and the two decisions.

/// §36.39: the `transIdx` range of the marks (`0..MARK_IDX`; the agent
/// table range the code base already uses, `horizon::MAX_IDX`). A car at
/// or above it (or negative) has no mark: its walk runs.
pub const MARK_IDX: u32 = crate::horizon::MAX_IDX;
/// §36.39: the bit of a [`Marks`] key word that says "standing".
pub const STANDING: u32 = 1 << 31;
const MARK_LEN: usize = MARK_IDX as usize;

/// §36.39: the per-car marks of the current frame, indexed by
/// `transIdx` (main thread; plain loads and stores; `.bss`, no heap).
/// For a car `t`:
/// - `stamp[t]` = the frame serial in which it was seen live in a coarse
///   direction's vector at the piece-1 car-following call;
/// - `key[t]` = that direction (`link · 2 + dir`), with [`STANDING`] set
///   when the same direction's coarse integrator call left it unmoved
///   (`+4 == +0` and `+0xc == +8`);
/// - `pos[t]` = its `+0` then.
///
/// A frame serial is never reused before the table is cleared, so no
/// stamp of an earlier frame matches; nothing is cleared per frame.
#[derive(Debug)]
#[repr(C)]
pub struct Marks {
    stamp: [AtomicU32; MARK_LEN],
    key: [AtomicU32; MARK_LEN],
    pos: [AtomicU32; MARK_LEN],
}

impl Default for Marks {
    fn default() -> Self {
        Self::new()
    }
}

impl Marks {
    /// Every mark empty.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            stamp: [const { AtomicU32::new(0) }; MARK_LEN],
            key: [const { AtomicU32::new(0) }; MARK_LEN],
            pos: [const { AtomicU32::new(0) }; MARK_LEN],
        }
    }

    /// Clears every mark.
    pub fn clear(&self) {
        for w in self.stamp.iter().chain(&self.key).chain(&self.pos) {
            w.store(0, Ordering::Relaxed);
        }
    }

    /// `true` if car `t` (its `+0` now `pos0`) is marked standing in
    /// direction `key` in `frame` (exactly the tests of the walk stub).
    #[must_use]
    pub fn standing(&self, frame: u32, key: u32, t: u32, pos0: u32) -> bool {
        let i = t as usize;
        match (self.stamp.get(i), self.key.get(i), self.pos.get(i)) {
            (Some(s), Some(k), Some(p)) => {
                s.load(Ordering::Relaxed) == frame
                    && k.load(Ordering::Relaxed) == key | STANDING
                    && p.load(Ordering::Relaxed) == pos0
            }
            _ => false,
        }
    }
}

/// §36.39: stamps every live car of `[b, e)` (in range) as present in
/// direction `key` in `frame`; returns how many were stamped.
///
/// # Safety
/// `[b, e)` is readable and `e − b` a multiple of 20 (the vector of a
/// fast walk that just succeeded).
#[inline(never)]
pub unsafe fn mark_present<R: crate::memory::RawWords + ?Sized>(
    raw: &R,
    m: &Marks,
    frame: u32,
    key: u32,
    b: u32,
    e: u32,
) -> u32 {
    let mut n = 0u32;
    let mut p = b;
    while p != e {
        // SAFETY: inside `[b, e)` (the caller's contract).
        let t = unsafe { raw.word(p + 16) } as usize;
        if let (Some(s), Some(k)) = (m.stamp.get(t), m.key.get(t)) {
            s.store(frame, Ordering::Relaxed);
            k.store(key, Ordering::Relaxed);
            n += 1;
        }
        p += crate::substep_probe::ENTRY_BYTES;
    }
    n
}

/// §36.39: after the coarse integrator call of direction `key`: marks
/// standing every live car of `[b, e)` that was stamped present in this
/// direction in `frame` and did not move in the call (`+4 == +0` and
/// `+0xc == +8`, bitwise), keeping its `+0`; returns how many.
///
/// # Safety
/// As [`mark_present`].
#[inline(never)]
pub unsafe fn mark_standing<R: crate::memory::RawWords + ?Sized>(
    raw: &R,
    m: &Marks,
    frame: u32,
    key: u32,
    b: u32,
    e: u32,
) -> u32 {
    let mut n = 0u32;
    let mut p = b;
    while p != e {
        // SAFETY: inside `[b, e)` (the caller's contract).
        unsafe {
            let t = raw.word(p + 16) as usize;
            if let (Some(s), Some(k), Some(q)) = (m.stamp.get(t), m.key.get(t), m.pos.get(t))
                && s.load(Ordering::Relaxed) == frame
                && k.load(Ordering::Relaxed) == key
            {
                let x0 = raw.word(p);
                if x0 == raw.word(p + 4) && raw.word(p + 8) == raw.word(p + 12) {
                    k.store(key | STANDING, Ordering::Relaxed);
                    q.store(x0, Ordering::Relaxed);
                    n += 1;
                }
            }
        }
        p += crate::substep_probe::ENTRY_BYTES;
    }
    n
}

/// §36.39: after the piece-1 car-following walk `walk` of a coarse
/// direction: stamps its live cars (`fast`: the walk read the vector raw
/// in the validated window, so `[begin, end)` may be read again) and
/// notes the frame in the record; otherwise (refused, or the checked
/// path) the record gets no stamp and the direction will have no marks.
///
/// # Safety
/// With `fast` and `Ok`, `[begin, end)` of the walk is readable (the
/// game's own vector, just walked).
#[allow(clippy::too_many_arguments)]
pub unsafe fn note_present<R: crate::memory::RawWords + ?Sized>(
    raw: &R,
    table: &Table,
    m: &Marks,
    frame: u32,
    link: u32,
    dir: u32,
    walk: Result<VecCount, Refusal>,
    fast: bool,
) {
    let Some(r) = table.rec(link, dir) else {
        return;
    };
    match walk {
        Ok(w) if fast => {
            // SAFETY: the caller's contract.
            unsafe { mark_present(raw, m, frame, link * 2 + dir, w.begin, w.end) };
            r.present.store(frame, Ordering::Relaxed);
        }
        _ => r.present.store(0, Ordering::Relaxed),
    }
}

/// §36.39: after the coarse integrator call of `(link, dir)` (piece 1)
/// with its walk `walk`: marks its standing cars and the frame in the
/// record when the car-following stamp of this frame and this walk are
/// both fast reads; otherwise the direction has no marks this frame
/// (counted: every car of it counts as moved). A link beyond the table
/// has no record and no marks.
///
/// # Safety
/// As [`note_present`].
#[allow(clippy::too_many_arguments)]
pub unsafe fn note_standing<R: crate::memory::RawWords + ?Sized>(
    raw: &R,
    table: &Table,
    m: &Marks,
    cells: &Cells,
    frame: u32,
    link: u32,
    dir: u32,
    walk: Result<VecCount, Refusal>,
    fast: bool,
) {
    let Some(r) = table.rec(link, dir) else {
        return;
    };
    match walk {
        Ok(w) if fast && r.present.load(Ordering::Relaxed) == frame => {
            // SAFETY: the caller's contract.
            let n = unsafe { mark_standing(raw, m, frame, link * 2 + dir, w.begin, w.end) };
            r.stand.store(frame, Ordering::Relaxed);
            cells.add(Cell::StandCars, n);
            cells.add(Cell::StandDirs, 1);
        }
        _ => {
            r.stand.store(0, Ordering::Relaxed);
            cells.add(Cell::StandUnavailable, 1);
        }
    }
}

/// §36.39: what a pre-pass stub call did (the order of the stub's tests).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrepassAct {
    /// Not a piece of a class frame with [`PREPASS_WALK`]: the original,
    /// not counted.
    Inactive,
    /// Piece 1: the original, counted.
    First,
    /// A later piece, another `this`: the original.
    OtherThis,
    /// A later piece, a direction at the fine step (a fine class, no class
    /// this frame, or a link beyond the table): the original.
    Fine,
    /// A later piece, a coarse direction without marks: the original.
    AllMoved,
    /// A later piece, a marked direction, the car not standing.
    NotStanding,
    /// A later piece, `transIdx` out of range.
    Index,
    /// Returned at once.
    Skip,
}

/// §36.39: the coarse test of the stubs: `Some(true)` if `(link, dir)` has
/// a class this frame that is not at the fine step, `Some(false)` if it is
/// at the fine step or has no class, `None` beyond the table.
fn coarse_now(st: &PieceState, table: &Table, link: u32, dir: u32) -> Option<bool> {
    let r = table.rec(link, dir)?;
    let (frame, _, _) = st.frame();
    Some(
        r.class_frame.load(Ordering::Relaxed) == frame
            && r.class.load(Ordering::Relaxed) & st.mode() == 0,
    )
}

/// §36.39: the stop-line walk call `0x73602b` → `0x72fbc0(entry, link,
/// dir)` of the car `trans` (`[entry + 0x10]`) whose `+0` is `pos0`:
/// exactly the tests of `live::walk_stub`, in its order, and its count.
/// `this_ok`: the call's `ecx` is the frame's vehicle.
pub fn walk_call(
    st: &PieceState,
    table: &Table,
    m: &Marks,
    cells: &Cells,
    this_ok: bool,
    (link, dir): (u32, u32),
    (trans, pos0): (u32, u32),
) -> PrepassAct {
    let plan = st.plan();
    if plan & PLAN_PC_LATER == 0 {
        if plan & PLAN_PC == 0 {
            return PrepassAct::Inactive;
        }
        cells.add(Cell::WalkFirst, 1);
        return PrepassAct::First;
    }
    if !this_ok {
        cells.add(Cell::PrepassOtherThis, 1);
        return PrepassAct::OtherThis;
    }
    let Some(r) = table.rec(link, dir) else {
        cells.add(Cell::WalkFine, 1);
        return PrepassAct::Fine;
    };
    let (frame, _, _) = st.frame();
    if r.stand.load(Ordering::Relaxed) != frame {
        return if coarse_now(st, table, link, dir) == Some(true) {
            cells.add(Cell::WalkAllMoved, 1);
            PrepassAct::AllMoved
        } else {
            cells.add(Cell::WalkFine, 1);
            PrepassAct::Fine
        };
    }
    if trans >= MARK_IDX {
        cells.add(Cell::WalkIndex, 1);
        return PrepassAct::Index;
    }
    if !m.standing(frame, link * 2 + dir, trans, pos0) {
        cells.add(Cell::WalkNotStanding, 1);
        return PrepassAct::NotStanding;
    }
    cells.add(Cell::WalkSkip, 1);
    PrepassAct::Skip
}

/// §36.39: the lane-pass call `0x73604c` → `0x734b80(vecHdr, link, dir,
/// laneCount)`: exactly the tests of `live::lane_stub` and its count.
pub fn lane_call(
    st: &PieceState,
    table: &Table,
    cells: &Cells,
    this_ok: bool,
    (link, dir): (u32, u32),
) -> PrepassAct {
    let plan = st.plan();
    if plan & PLAN_PC_LATER == 0 {
        if plan & PLAN_PC == 0 {
            return PrepassAct::Inactive;
        }
        cells.add(Cell::LaneFirst, 1);
        return PrepassAct::First;
    }
    if !this_ok {
        cells.add(Cell::PrepassOtherThis, 1);
        return PrepassAct::OtherThis;
    }
    if coarse_now(st, table, link, dir) == Some(true) {
        cells.add(Cell::LaneSkip, 1);
        PrepassAct::Skip
    } else {
        cells.add(Cell::LaneFine, 1);
        PrepassAct::Fine
    }
}

/// `true` if `plan` is a two-rate frame: the cartraffic instance, a split
/// plan of at least two pieces and no §36.16 extra sub-steps.
#[must_use]
pub const fn eligible(plan: &CarStepPlan) -> bool {
    plan.car
        && matches!(
            plan.kind,
            PlanKind::Split { pieces, extra: 0, .. } if pieces.k >= 2
        )
}

// ---------------------------------------------------------------------------
// The live state and the frame of the slot-37 stub.

/// The live direction table.
pub static TABLE: Table = Table::new();
/// The live piece state.
pub static PIECE: PieceState = PieceState::new();
/// The live per-frame cells.
pub static CELLS_LIVE: Cells = Cells::new();
/// §36.39: the live per-car marks.
pub static MARKS: Marks = Marks::new();
/// The installed mode (`0` = not installed, [`MODE_SKIP`], or a class
/// mask).
pub static BOUND: AtomicU32 = AtomicU32::new(0);

/// `true` while installed (one atomic load).
#[must_use]
pub fn bound() -> bool {
    BOUND.load(Ordering::Acquire) != 0
}

/// The installed mode (`0` = none).
#[must_use]
pub fn mode() -> u32 {
    BOUND.load(Ordering::Acquire)
}

/// `true` if `plan` with `dt` is a two-rate frame of `mode`: [`eligible`],
/// and for classes also `0 < dt <= 0.1` (one engine step: the coarse step
/// is the unmodded step).
#[must_use]
pub fn eligible_for(mode: u32, plan: &CarStepPlan, dt: f32) -> bool {
    eligible(plan) && (!is_classes(mode) || (dt > 0.0 && dt <= crate::car_step::ENGINE_MAX_STEP))
}

/// What the slot-37 stub tracks in one frame.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Frame {
    /// A two-rate frame (eligible plan, installed).
    pub on: bool,
    /// Pieces begun.
    pub piece: u32,
    /// The hook was disarmed or the kill switch tripped during the frame:
    /// the rest of it processes everything.
    pub dead: bool,
    /// The mode of the frame (`0` when not on).
    pub mode: u32,
    /// The frame's `dt` (`f32` bits).
    pub dt_bits: u32,
    /// The frame's pieces.
    pub k: u32,
    /// A cartraffic frame of class mode that was not a two-rate frame
    /// because `dt > 0.1`.
    pub above: bool,
}

impl Frame {
    /// Not a two-rate frame.
    pub const OFF: Self = Self {
        on: false,
        piece: 0,
        dead: false,
        mode: 0,
        dt_bits: 0,
        k: 0,
        above: false,
    };

    /// A frame of the skip rule (`on`: eligible and installed).
    #[must_use]
    pub const fn new(on: bool) -> Self {
        Self {
            on,
            mode: if on { MODE_SKIP } else { 0 },
            ..Self::OFF
        }
    }

    /// The frame of installed `mode` for `plan` with `dt` (not on unless
    /// [`eligible_for`]).
    #[must_use]
    pub fn of(mode: u32, plan: &CarStepPlan, dt: f32) -> Self {
        if mode == 0 {
            return Self::OFF;
        }
        let on = eligible_for(mode, plan, dt);
        let k = match plan.kind {
            PlanKind::Split { pieces, .. } => pieces.k,
            PlanKind::Pass(_) => 0,
        };
        Self {
            on,
            mode: if on { mode } else { 0 },
            dt_bits: dt.to_bits(),
            k,
            above: !on && is_classes(mode) && eligible(plan),
            ..Self::OFF
        }
    }

    /// Before each piece: the next piece number, or a reset if `live` is
    /// false (disarm, kill switch) now or earlier in the frame.
    pub fn begin_piece(&mut self, st: &PieceState, table: &Table, live: bool) {
        if !self.on {
            return;
        }
        self.piece = self.piece.saturating_add(1);
        if !live {
            self.dead = true;
        }
        if self.dead {
            st.reset(table);
            return;
        }
        if self.piece == 1 {
            st.begin_frame(table, self.mode, self.dt_bits, self.k);
        }
        st.begin(table, self.piece);
    }
}

/// Lock-free whole-run counters.
#[derive(Debug)]
pub struct Stats {
    frames: AtomicU64,
    pieces: AtomicU64,
    dead: AtomicU64,
    resets: AtomicU64,
    above: AtomicU64,
    cells: [AtomicU64; CELLS],
}

impl Default for Stats {
    fn default() -> Self {
        Self::new()
    }
}

/// Plain copy of [`Stats`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Snapshot {
    /// Two-rate frames.
    pub frames: u64,
    /// Their pieces.
    pub pieces: u64,
    /// Frames cut short by a disarm or the kill switch.
    pub dead: u64,
    /// Cartraffic frames that reset the table (not two-rate frames).
    pub resets: u64,
    /// Of those, class-mode frames of a split plan with `dt > 0.1` (every
    /// direction at the fine step).
    pub above: u64,
    /// The cells ([`Cell`] order).
    pub cells: [u64; CELLS],
}

impl Default for Snapshot {
    fn default() -> Self {
        Self {
            frames: 0,
            pieces: 0,
            dead: 0,
            resets: 0,
            above: 0,
            cells: [0; CELLS],
        }
    }
}

impl Snapshot {
    /// Counters since `base` (saturating).
    #[must_use]
    pub fn since(&self, base: &Self) -> Self {
        let mut cells = [0u64; CELLS];
        for ((d, a), b) in cells.iter_mut().zip(&self.cells).zip(&base.cells) {
            *d = a.saturating_sub(*b);
        }
        Self {
            frames: self.frames.saturating_sub(base.frames),
            pieces: self.pieces.saturating_sub(base.pieces),
            dead: self.dead.saturating_sub(base.dead),
            resets: self.resets.saturating_sub(base.resets),
            above: self.above.saturating_sub(base.above),
            cells,
        }
    }

    /// One cell.
    #[must_use]
    pub fn get(&self, c: Cell) -> u64 {
        self.cells.get(c as usize).copied().unwrap_or(0)
    }
}

impl Stats {
    /// Zeroed.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            frames: AtomicU64::new(0),
            pieces: AtomicU64::new(0),
            dead: AtomicU64::new(0),
            resets: AtomicU64::new(0),
            above: AtomicU64::new(0),
            cells: [const { AtomicU64::new(0) }; CELLS],
        }
    }

    /// Folds one slot-37 call (`car`: the cartraffic instance) and the
    /// cells it took. Never inlined; every 64-bit add goes through
    /// [`add64`]; zero cells add nothing.
    #[inline(never)]
    pub fn record_frame(&self, car: bool, f: &Frame, cells: &[u32; CELLS]) {
        if car {
            if f.on {
                add64(&self.frames, 1);
                add64(&self.pieces, u64::from(f.piece));
                if f.dead {
                    add64(&self.dead, 1);
                }
            } else {
                add64(&self.resets, 1);
                if f.above {
                    add64(&self.above, 1);
                }
            }
        }
        for (d, v) in self.cells.iter().zip(cells) {
            if *v != 0 {
                add64(d, u64::from(*v));
            }
        }
    }

    /// Current values.
    #[must_use]
    pub fn snapshot(&self) -> Snapshot {
        let l = |c: &AtomicU64| c.load(Ordering::Relaxed);
        let mut cells = [0u64; CELLS];
        for (d, c) in cells.iter_mut().zip(&self.cells) {
            *d = l(c);
        }
        Snapshot {
            frames: l(&self.frames),
            pieces: l(&self.pieces),
            dead: l(&self.dead),
            resets: l(&self.resets),
            above: l(&self.above),
            cells,
        }
    }

    /// Zeroes every counter.
    pub fn reset(&self) {
        for c in [
            &self.frames,
            &self.pieces,
            &self.dead,
            &self.resets,
            &self.above,
        ]
        .into_iter()
        .chain(&self.cells)
        {
            c.store(0, Ordering::Relaxed);
        }
    }
}

/// The live counters.
pub static STATS: Stats = Stats::new();

/// Installs `mode` ([`MODE_SKIP`] or a class mask): binds and clears the
/// table and the counters.
pub fn bind(mode: u32) {
    crate::substep_probe::invalidate_windows();
    TABLE.clear();
    MARKS.clear();
    PIECE.reset(&TABLE);
    let _ = CELLS_LIVE.take();
    STATS.reset();
    BOUND.store(mode, Ordering::Release);
}

/// Drain: unbinds and clears.
pub fn unbind() {
    BOUND.store(0, Ordering::Release);
    crate::substep_probe::invalidate_windows();
    PIECE.reset(&TABLE);
    let _ = CELLS_LIVE.take();
    TABLE.clear();
    TABLE.set_flow_min(0);
    MARKS.clear();
}

/// The fields of the `car_step two-rate` lines (no allocation).
#[derive(Clone, Copy, Debug)]
pub struct Line<'a>(pub &'a Snapshot);

impl core::fmt::Display for Line<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let s = self.0;
        let g = |c| s.get(c);
        let pct = |a: u64, b: u64| {
            if b == 0 {
                0.0
            } else {
                a as f64 * 100.0 / b as f64
            }
        };
        write!(
            f,
            "frames {} (cut short {}), pieces {}, reset frames {}; follow: first {} later processed {} skipped {}; integrate: first {} later processed {} skipped {} (no decision {}); live cars on later pieces: in skipped dirs {} of {} ({:.1}%); activations: moved {} vector changed {} refused {} no record {}; overflow calls {}; calls outside two-rate pieces {}; window invalid, checked walks {}; cull on later pieces: run {} skipped {} (vec not matched {})",
            s.frames,
            s.dead,
            s.pieces,
            s.resets,
            g(Cell::FollowFirst),
            g(Cell::FollowLater),
            g(Cell::FollowSkip),
            g(Cell::IntFirst),
            g(Cell::IntLater),
            g(Cell::IntSkip),
            g(Cell::IntNoDecision),
            g(Cell::LiveSkip),
            g(Cell::LiveLater),
            pct(g(Cell::LiveSkip), g(Cell::LiveLater)),
            g(Cell::ActMoved),
            g(Cell::ActChanged),
            g(Cell::ActRefused),
            g(Cell::ActNoRecord),
            g(Cell::Overflow),
            g(Cell::Inactive),
            g(Cell::WalkChecked),
            g(Cell::CullRun),
            g(Cell::CullSkip),
            g(Cell::CullUnmatched),
        )
    }
}

/// The fields of the `car_step two-rate classes` lines (no allocation).
#[derive(Clone, Copy, Debug)]
pub struct ClassLine<'a>(pub &'a Snapshot, pub u32);

impl core::fmt::Display for ClassLine<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let s = self.0;
        let g = |c| s.get(c);
        write!(
            f,
            "{}; frames {} (cut short {}), pieces {}, reset frames {} (dt above 0.1: {}); dirs still {} flow {} queue {} (no record {}, refused {}); live cars still {} flow {} queue {}; follow fine {} coarse {} skipped {}; integrate fine {} coarse {} skipped {}; class changes still->queue {} flow->queue {} queue->flow {} queue->still {} still<->flow {}; hand-offs: left in the coarse step {}, gained after it {}; horizon writer swapped {} fine {}; overflow calls {}; calls outside two-rate pieces {}; window invalid, checked walks {}; cull on later pieces: run {} skipped {} (vec not matched {})",
            ModeName(self.1),
            s.frames,
            s.dead,
            s.pieces,
            s.resets,
            s.above,
            g(Cell::DirsStill),
            g(Cell::DirsFlow),
            g(Cell::DirsQueue),
            g(Cell::NoRecord),
            g(Cell::Refused),
            g(Cell::LiveStill),
            g(Cell::LiveFlow),
            g(Cell::LiveQueue),
            g(Cell::FollowFine),
            g(Cell::FollowCoarse),
            g(Cell::FollowSkip),
            g(Cell::IntFine),
            g(Cell::IntCoarse),
            g(Cell::IntSkip),
            g(Cell::StillToQueue),
            g(Cell::FlowToQueue),
            g(Cell::QueueToFlow),
            g(Cell::QueueToStill),
            g(Cell::StillFlow),
            g(Cell::LeftCoarse),
            g(Cell::GainedCoarse),
            g(Cell::Swaps),
            g(Cell::PrepassFine),
            g(Cell::Overflow),
            g(Cell::Inactive),
            g(Cell::WalkChecked),
            g(Cell::CullRun),
            g(Cell::CullSkip),
            g(Cell::CullUnmatched),
        )?;
        // §36.36, appended: the parts.
        write!(
            f,
            "; parts fine {}; boxes: follow fine {} coarse {} skipped {}, integrate fine {} coarse {} skipped {}, box cars {} (refused {}), writer swapped {}; pre-pass later: run {} skipped {}; writer left alone: links {} boxes {}; lots fine {} coarse {} skipped {}; other this {}",
            PartsName(self.1),
            g(Cell::BoxFollowFine),
            g(Cell::BoxFollowCoarse),
            g(Cell::BoxFollowSkip),
            g(Cell::BoxIntFine),
            g(Cell::BoxIntCoarse),
            g(Cell::BoxIntSkip),
            g(Cell::BoxCars),
            g(Cell::BoxWalkRefused),
            g(Cell::BoxSwaps),
            g(Cell::PrepassRun),
            g(Cell::PrepassSkip),
            g(Cell::WriterLeftLinks),
            g(Cell::WriterLeftBoxes),
            g(Cell::LotFine),
            g(Cell::LotCoarse),
            g(Cell::LotSkip),
            g(Cell::OtherThis),
        )
    }
}

/// §36.39: the fields of the `car_step two-rate pre-pass` lines (no
/// allocation): `(snapshot, mode, flow threshold in 1/10,000)`. Printed
/// after the classes line when the pre-pass setting is not `all` or the
/// flow threshold is set (the classes line itself is unchanged).
#[derive(Clone, Copy, Debug)]
pub struct PrepassLine<'a>(pub &'a Snapshot, pub u32, pub u32);

impl core::fmt::Display for PrepassLine<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let s = self.0;
        let g = |c| s.get(c);
        write!(
            f,
            "flow min {} (flow by share {}); pre-pass {}; ",
            FlowMin(self.2),
            g(Cell::FlowByShare),
            PrepassName(self.1)
        )?;
        if self.1 & PREPASS_WALK == 0 {
            return f.write_str("walk and lane pass not redirected");
        }
        write!(
            f,
            "walk: piece 1 {}, later run {} (fine {}, all moved {}, not standing {}, index out of range {}), skipped {}; standing marks: cars {} in dirs {} (unavailable {}); ",
            g(Cell::WalkFirst),
            g(Cell::WalkFine)
                .saturating_add(g(Cell::WalkAllMoved))
                .saturating_add(g(Cell::WalkNotStanding))
                .saturating_add(g(Cell::WalkIndex)),
            g(Cell::WalkFine),
            g(Cell::WalkAllMoved),
            g(Cell::WalkNotStanding),
            g(Cell::WalkIndex),
            g(Cell::WalkSkip),
            g(Cell::StandCars),
            g(Cell::StandDirs),
            g(Cell::StandUnavailable),
        )?;
        if self.1 & PREPASS_LANES == 0 {
            f.write_str("lane pass not redirected")?;
        } else {
            write!(
                f,
                "lane pass: piece 1 {}, later run {} (fine), skipped {}",
                g(Cell::LaneFirst),
                g(Cell::LaneFine),
                g(Cell::LaneSkip),
            )?;
        }
        write!(f, "; other this {}", g(Cell::PrepassOtherThis))
    }
}

/// §36.39: the install line of the pre-pass by class and the flow share
/// (`car_step two-rate pre-pass: ...`), printed when either is set.
/// `(mode, flow threshold in 1/10,000, the site list)`.
#[derive(Clone, Copy, Debug)]
pub struct PrepassInstall<'a>(pub u32, pub u32, pub &'a str);

impl core::fmt::Display for PrepassInstall<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let m = self.0;
        write!(
            f,
            "car_step two-rate pre-pass: {}; flow min {}; flow = at least one mover and movers / live cars >= the threshold over the previous frame's processed integrator calls (1.0000: every live entry moved in every processed piece, the rule of 36.33.7); ",
            PrepassName(m),
            FlowMin(self.1)
        )?;
        if m & PREPASS_WALK == 0 {
            f.write_str("the pre-pass runs as before;")?;
        } else {
            write!(
                f,
                "on pieces 2..k of a class frame the stop-line walk call of a link car returns at once (ret 0xc, eax kept) when its direction is coarse this frame, the direction's piece-1 walks gave marks, and the car (transIdx below {MARK_IDX}) was live in the vector at the piece-1 car-following call, did not move in the coarse integrator call (+4 == +0 and +0xc == +8) and has the same +0 now; every other walk call runs; {}; the horizon writer 0x735ecc and the intents 0x735ed6 run as before; piece 1, dt > 0.1, one piece, pass-through, kill switch, disarm: every call runs; CHANGES the game;",
                if m & PREPASS_LANES != 0 {
                    "the lane-pass call of a coarse direction returns at once on pieces 2..k (ret 0x10, eax kept)"
                } else {
                    "the lane pass runs on every piece"
                }
            )?;
        }
        f.write_str(self.2)
    }
}

// ---------------------------------------------------------------------------
// Live (x86).

/// The live two-rate stubs and bodies (x86 only).
#[cfg(target_arch = "x86")]
pub mod live {
    use super::{CELLS_LIVE, ClassNow, Decision, PIECE, TABLE};
    use crate::profiles::CAR_SUBSTEP_SITES as T;
    use crate::substep_probe::live::walk;
    use crate::substep_probe::{
        BOXES, BUCKET, Bucket, CENSUS, LINKS, Need, PROBE, Refusal, STILL, VecCount,
    };
    use crate::substep_skip::SITE_ORIG;
    use core::sync::atomic::{AtomicU32, Ordering};

    /// Row of #7 (car-following on links) and #12 (integrator on links).
    pub const ROW_FOLLOW: usize = 5;
    /// See [`ROW_FOLLOW`].
    pub const ROW_INTEGRATE: usize = 8;
    /// §36.35.8: row of the gridlock cull #19 (`0x89daa0(vec, k)`, `ret 8`).
    pub const ROW_CULL: usize = crate::substep_skip::CULL_SITE;
    const _: () = assert!(T[ROW_CULL].num == 19 && T[ROW_CULL].stack_bytes == 8);
    const _: () = assert!(T[ROW_CULL].callee_va == 0x0089_DAA0);
    const _: () = assert!(T[ROW_FOLLOW].num == 7 && T[ROW_INTEGRATE].num == 12);
    const _: () = assert!(T[ROW_FOLLOW].stack_bytes == 16 && T[ROW_INTEGRATE].stack_bytes == 16);
    const _: () = assert!(
        T[ROW_FOLLOW].callee_va == 0x0073_5300 && T[ROW_INTEGRATE].callee_va == 0x0073_39E0
    );

    /// `[veh + H_OFF]` is the car step `h` (§36.10 [V]; the install checks
    /// the profile's `h_offset` is this value).
    pub const H_OFF: u32 = 0x29c;
    /// `xmm0..7` around the post body.
    const XMM: usize = 128;
    /// Saved `eax`, `ecx`, `edx`.
    const SAVED: usize = 12;

    /// The verified pre-pass horizon writer `0x72e2c0` (written before the
    /// site `0x735ecc` is patched and never cleared).
    pub static PREPASS_ORIG: AtomicU32 = AtomicU32::new(0);
    /// The coarse step the stubs write: the frame's `dt` (`f32` bits; set
    /// by the slot-37 stub at the start of each class-mode frame).
    pub static FRAME_DT: AtomicU32 = AtomicU32::new(0);
    /// §36.36: the frame's vehicle (the slot-37 `this`, which the
    /// slot-37 stub passes to every `0x736080` piece; set with
    /// [`FRAME_DT`]). A part stub acts only on a call whose `ecx` is this
    /// object; any other call runs at the fine step (counted).
    pub static FRAME_THIS: AtomicU32 = AtomicU32::new(0);
    /// §36.36: the target of the box integrator stub (#13): the original
    /// `0x7339e0`, or the §36.32 census stub of #13 when the census is
    /// installed (it calls the original itself and counts). Written
    /// before the site is patched.
    pub static BOX_INT_TARGET: AtomicU32 = AtomicU32::new(0);
    /// §36.39: the verified stop-line walk `0x72fbc0` (written before the
    /// site `0x73602b` is patched and never cleared).
    pub static WALK_ORIG: AtomicU32 = AtomicU32::new(0);
    /// §36.39: the lane pass `0x734b80` (written before the site
    /// `0x73604c` is patched and never cleared).
    pub static LANE_ORIG: AtomicU32 = AtomicU32::new(0);

    /// §36.36: row of the pre-pass call #6 (`0x735d90`, no stack argument).
    pub const ROW_PREPASS: usize = 4;
    /// §36.36: row of #8 (car-following of a box direction).
    pub const ROW_BOX_FOLLOW: usize = 6;
    /// §36.36: row of #11 (lot-path following `0x72f5f0`, `ret 0x14`).
    pub const ROW_LOT_FOLLOW: usize = 7;
    /// §36.36: row of #13 (the integrator of a box direction).
    pub const ROW_BOX_INTEGRATE: usize = 9;
    /// §36.36: row of #14 (lot drive `0x72d3d0`, `ret 8`).
    pub const ROW_LOT_DRIVE: usize = 10;
    /// §36.36: row of #15 (lot departure `0x72e970`, `ret 8`).
    pub const ROW_LOT_DEPART: usize = 11;
    const _: () = assert!(T[ROW_PREPASS].num == 6 && T[ROW_PREPASS].stack_bytes == 0);
    const _: () = assert!(T[ROW_PREPASS].callee_va == 0x0073_5D90);
    const _: () = assert!(T[ROW_BOX_FOLLOW].num == 8 && T[ROW_BOX_FOLLOW].stack_bytes == 16);
    const _: () = assert!(T[ROW_BOX_FOLLOW].callee_va == 0x0073_5300);
    const _: () = assert!(T[ROW_LOT_FOLLOW].num == 11 && T[ROW_LOT_FOLLOW].stack_bytes == 0x14);
    const _: () = assert!(T[ROW_LOT_FOLLOW].callee_va == 0x0072_F5F0);
    const _: () = assert!(T[ROW_BOX_INTEGRATE].num == 13 && T[ROW_BOX_INTEGRATE].stack_bytes == 16);
    const _: () = assert!(T[ROW_BOX_INTEGRATE].callee_va == 0x0073_39E0);
    const _: () = assert!(T[ROW_LOT_DRIVE].num == 14 && T[ROW_LOT_DRIVE].stack_bytes == 8);
    const _: () = assert!(T[ROW_LOT_DRIVE].callee_va == 0x0072_D3D0);
    const _: () = assert!(T[ROW_LOT_DEPART].num == 15 && T[ROW_LOT_DEPART].stack_bytes == 8);
    const _: () = assert!(T[ROW_LOT_DEPART].callee_va == 0x0072_E970);
    const _: () = assert!(
        crate::substep_probe::live::ROW_BOXES == ROW_BOX_INTEGRATE
            && crate::substep_probe::live::ROW_LINKS == ROW_INTEGRATE
    );

    /// §36.36: `[PIECE + PLAN]` is the plan word of the piece now running.
    const PLAN: usize = core::mem::offset_of!(super::PieceState, plan);
    /// §36.36: `[CELLS_LIVE + cell(c)]` is the cell `c`.
    const fn cell(c: super::Cell) -> usize {
        core::mem::offset_of!(super::Cells, c) + 4 * c as usize
    }

    /// §36.39: `[PIECE + P_FRAME]` is the frame serial, `[PIECE + P_MODE]`
    /// the frame's mode word.
    const P_FRAME: usize = core::mem::offset_of!(super::PieceState, frame);
    /// See [`P_FRAME`].
    const P_MODE: usize = core::mem::offset_of!(super::PieceState, mode);
    /// §36.39: the bytes of one record; record `link · 2 + dir` is at
    /// `TABLE + T_RECS + REC · (link · 2 + dir)`.
    const REC: usize = core::mem::size_of::<super::Rec>();
    const T_RECS: usize = core::mem::offset_of!(super::Table, recs);
    /// §36.39: `[TABLE + REC·i + R_STAND]`, `R_CF`, `R_CLASS`.
    const R_STAND: usize = T_RECS + core::mem::offset_of!(super::Rec, stand);
    /// See [`R_STAND`].
    const R_CF: usize = T_RECS + core::mem::offset_of!(super::Rec, class_frame);
    /// See [`R_STAND`].
    const R_CLASS: usize = T_RECS + core::mem::offset_of!(super::Rec, class);
    /// §36.39: `[MARKS + 4·t + M_STAMP]`, `M_KEY`, `M_POS`.
    const M_STAMP: usize = core::mem::offset_of!(super::Marks, stamp);
    /// See [`M_STAMP`].
    const M_KEY: usize = core::mem::offset_of!(super::Marks, key);
    /// See [`M_STAMP`].
    const M_POS: usize = core::mem::offset_of!(super::Marks, pos);
    const _: () = assert!(REC < 128 && super::TABLE_LINKS < 0x8000_0000);

    /// The car-following stub (#7, `0x735300(vec, link, dir, laneCount)`,
    /// `ret 0x10`). The decision runs before the call; `eax` = 0 fine, 1
    /// skip, 2 coarse:
    ///
    /// ```text
    /// push eax; push edx; push ecx      ; eax / edx as the caller had them, this
    /// lea eax,[esp+16]; push eax        ; &arguments
    /// push ecx                          ; this
    /// call follow_body                  ; stdcall(this, &args) -> eax; pops 8
    /// cmp eax,1
    /// pop ecx; pop edx; pop eax         ; registers back, flags kept
    /// je 2f                             ; skip
    /// ja 3f                             ; coarse
    /// jmp [SITE_ORIG + 4·5]             ; fine: a tail jump, the frame untouched
    /// 2: ret 16                         ; skip: the callee's cleanup, eax kept
    /// 3: push ecx; push [ecx+0x29c]     ; this, the piece's h
    ///    push eax; mov eax,[FRAME_DT]; mov [ecx+0x29c],eax; pop eax
    ///    push [esp+24] x4               ; the arguments again
    ///    call [SITE_ORIG + 4·5]         ; the original with h = dt; pops 16
    ///    push eax; push ecx
    ///    mov ecx,[esp+12]; mov eax,[esp+8]; mov [ecx+0x29c],eax  ; h back
    ///    pop ecx; pop eax; add esp,8
    ///    ret 16
    /// ```
    /// `ebx/esi/edi/ebp` are never written. The Rust body runs before the
    /// callee, where `eax`, `edx`, EFLAGS and `xmm0..7` are dead (§36.17,
    /// §36.26); on the skip path they go back to the body, which reads none
    /// of them after the call; on the coarse path `eax` / `ecx` are the
    /// callee's.
    ///
    /// # Safety
    /// Never called from Rust except by the x86 tests: only its address is
    /// written into the game's code.
    #[unsafe(naked)]
    pub unsafe extern "C" fn follow_stub() {
        core::arch::naked_asm!(
            "push eax",
            "push edx",
            "push ecx",
            "lea eax, [esp + 16]",
            "push eax",
            "push ecx",
            "call {body}",
            "cmp eax, 1",
            "pop ecx",
            "pop edx",
            "pop eax",
            "je 2f",
            "ja 3f",
            "jmp dword ptr [{orig} + {off}]",
            "2:",
            "ret 16",
            "3:",
            "push ecx",
            "push dword ptr [ecx + {h}]",
            "push eax",
            "mov eax, dword ptr [{dt}]",
            "mov dword ptr [ecx + {h}], eax",
            "pop eax",
            ".rept 4",
            "push dword ptr [esp + 24]",
            ".endr",
            "call dword ptr [{orig} + {off}]",
            "push eax",
            "push ecx",
            "mov ecx, dword ptr [esp + 12]",
            "mov eax, dword ptr [esp + 8]",
            "mov dword ptr [ecx + {h}], eax",
            "pop ecx",
            "pop eax",
            "add esp, 8",
            "ret 16",
            body = sym follow_body,
            orig = sym SITE_ORIG,
            off = const ROW_FOLLOW * 4,
            h = const H_OFF,
            dt = sym FRAME_DT,
        )
    }

    /// The integrator stub (#12, `0x7339e0(linkRec, link, dir, vec)`, `ret
    /// 0x10`): the decision before the call (`eax` = 0 fine, 1 skip, 2
    /// coarse), then (fine or coarse) the original for real, `h` back, and
    /// the post body (the move record, the class accumulators, and the
    /// §36.32 census when it is installed: one stub for every job).
    ///
    /// ```text
    /// push eax; push edx; push ecx
    /// lea eax,[esp+16]; push eax; push ecx
    /// call int_pre_body                 ; stdcall(this, &args) -> eax
    /// cmp eax,1
    /// pop ecx; pop edx; pop eax         ; flags kept
    /// je 3f                             ; skip
    /// push ecx; push [ecx+0x29c]        ; this, the piece's h
    /// push 0 / push 2                   ; the mode (jb: fine)
    /// coarse: push eax; mov eax,[FRAME_DT]; mov [ecx+0x29c],eax; pop eax
    /// push [esp+28] x4                  ; the four arguments again
    /// call [SITE_ORIG + 4·8]            ; the original; pops 16
    /// push eax; push ecx; push edx      ; what the callee left
    /// cmp [esp+12],2; jne 5f            ; coarse: h back
    /// mov ecx,[esp+20]; mov eax,[esp+16]; mov [ecx+0x29c],eax
    /// 5: sub esp,128; movdqu [esp..], xmm0..7
    /// lea eax,[esp+156]; push eax; push [esp+152]
    /// call int_post_body                ; stdcall(this, &args)
    /// movdqu xmm0..7,[esp..]; add esp,128
    /// pop edx; pop ecx; pop eax
    /// add esp,12                        ; mode, h, this
    /// ret 16
    /// 3: ret 16                         ; skip: eax kept
    /// ```
    ///
    /// # Safety
    /// Never called from Rust except by the x86 tests: only its address is
    /// written into the game's code.
    #[unsafe(naked)]
    pub unsafe extern "C" fn integrate_stub() {
        core::arch::naked_asm!(
            "push eax",
            "push edx",
            "push ecx",
            "lea eax, [esp + 16]",
            "push eax",
            "push ecx",
            "call {pre}",
            "cmp eax, 1",
            "pop ecx",
            "pop edx",
            "pop eax",
            "je 3f",
            "push ecx",
            "push dword ptr [ecx + {h}]",
            "jb 4f",
            "push 2",
            "push eax",
            "mov eax, dword ptr [{dt}]",
            "mov dword ptr [ecx + {h}], eax",
            "pop eax",
            "jmp 6f",
            "4:",
            "push 0",
            "6:",
            ".rept 4",
            "push dword ptr [esp + 28]",
            ".endr",
            "call dword ptr [{orig} + {off}]",
            "push eax",
            "push ecx",
            "push edx",
            "cmp dword ptr [esp + 12], 2",
            "jne 5f",
            "mov ecx, dword ptr [esp + 20]",
            "mov eax, dword ptr [esp + 16]",
            "mov dword ptr [ecx + {h}], eax",
            "5:",
            "sub esp, {xmm}",
            "movdqu xmmword ptr [esp], xmm0",
            "movdqu xmmword ptr [esp + 16], xmm1",
            "movdqu xmmword ptr [esp + 32], xmm2",
            "movdqu xmmword ptr [esp + 48], xmm3",
            "movdqu xmmword ptr [esp + 64], xmm4",
            "movdqu xmmword ptr [esp + 80], xmm5",
            "movdqu xmmword ptr [esp + 96], xmm6",
            "movdqu xmmword ptr [esp + 112], xmm7",
            "lea eax, [esp + {args}]",
            "push eax",
            "push dword ptr [esp + {this}]",
            "call {post}",
            "movdqu xmm0, xmmword ptr [esp]",
            "movdqu xmm1, xmmword ptr [esp + 16]",
            "movdqu xmm2, xmmword ptr [esp + 32]",
            "movdqu xmm3, xmmword ptr [esp + 48]",
            "movdqu xmm4, xmmword ptr [esp + 64]",
            "movdqu xmm5, xmmword ptr [esp + 80]",
            "movdqu xmm6, xmmword ptr [esp + 96]",
            "movdqu xmm7, xmmword ptr [esp + 112]",
            "add esp, {xmm}",
            "pop edx",
            "pop ecx",
            "pop eax",
            "add esp, 12",
            "ret 16",
            "3:",
            "ret 16",
            pre = sym int_pre_body,
            post = sym int_post_body,
            orig = sym SITE_ORIG,
            off = const ROW_INTEGRATE * 4,
            h = const H_OFF,
            dt = sym FRAME_DT,
            xmm = const XMM,
            // xmm, saved, mode, h, this, return address.
            args = const XMM + SAVED + 4 + 4 + 4 + 4,
            // After `push eax`: xmm, saved, mode, h, then this.
            this = const 4 + XMM + SAVED + 4 + 4,
        )
    }

    /// The pre-pass horizon writer stub (`0x735ecc` → `0x72e2c0(entry,
    /// link, dir)`, `ret 0xc`; §36.28 facts 3, 4, 7): for a car of a
    /// coarse direction the writer runs with `[veh+0x29c]` = the frame's
    /// `dt` (fact 1: `h` is read once, for the horizon only), on every
    /// piece; otherwise a tail jump.
    ///
    /// ```text
    /// push eax; push edx; push ecx; lea eax,[esp+16]; push eax; push ecx
    /// call prepass_body                 ; eax 2 = swap
    /// test eax,eax; pop ecx; pop edx; pop eax
    /// jnz 3f
    /// jmp [PREPASS_ORIG]
    /// 3: push ecx; push [ecx+0x29c]
    ///    push eax; mov eax,[FRAME_DT]; mov [ecx+0x29c],eax; pop eax
    ///    push [esp+20] x3; call [PREPASS_ORIG]   ; pops 12
    ///    push eax; push ecx
    ///    mov ecx,[esp+12]; mov eax,[esp+8]; mov [ecx+0x29c],eax
    ///    pop ecx; pop eax; add esp,8
    ///    ret 12
    /// ```
    ///
    /// # Safety
    /// Never called from Rust except by the x86 tests: only its address is
    /// written into the game's code.
    #[unsafe(naked)]
    pub unsafe extern "C" fn prepass_stub() {
        core::arch::naked_asm!(
            "push eax",
            "push edx",
            "push ecx",
            "lea eax, [esp + 16]",
            "push eax",
            "push ecx",
            "call {body}",
            "test eax, eax",
            "pop ecx",
            "pop edx",
            "pop eax",
            "jnz 3f",
            "jmp dword ptr [{orig}]",
            "3:",
            "push ecx",
            "push dword ptr [ecx + {h}]",
            "push eax",
            "mov eax, dword ptr [{dt}]",
            "mov dword ptr [ecx + {h}], eax",
            "pop eax",
            ".rept 3",
            "push dword ptr [esp + 20]",
            ".endr",
            "call dword ptr [{orig}]",
            "push eax",
            "push ecx",
            "mov ecx, dword ptr [esp + 12]",
            "mov eax, dword ptr [esp + 8]",
            "mov dword ptr [ecx + {h}], eax",
            "pop ecx",
            "pop eax",
            "add esp, 8",
            "ret 12",
            body = sym prepass_body,
            orig = sym PREPASS_ORIG,
            h = const H_OFF,
            dt = sym FRAME_DT,
        )
    }

    /// §36.35.8: the gridlock-cull stub (#19 `0x736698` →
    /// `0x89daa0(vec, k)`, `__thiscall`, `ret 8`). The decision runs
    /// before the call, as in [`follow_stub`]; `eax` = 1 skip:
    ///
    /// ```text
    /// push eax; push edx; push ecx; lea eax,[esp+16]; push eax; push ecx
    /// call cull_body                    ; stdcall(this, &args) -> eax
    /// test eax,eax
    /// pop ecx; pop edx; pop eax         ; registers back, flags kept
    /// jnz 1f
    /// jmp [SITE_ORIG + 4·12]            ; run: a tail jump, the frame untouched
    /// 1: ret 8                          ; skip: the callee's cleanup, eax kept
    /// ```
    /// A skipped call keeps `eax` as the caller had it: the body discards
    /// the cull's result (`inc ebx` after the call, §36.17 [V]; the row's
    /// result rule is `eax kept`, as every skip stub of the row).
    /// `ebx/esi/edi/ebp` are never written.
    ///
    /// # Safety
    /// Never called from Rust except by the x86 tests: only its address is
    /// written into the game's code.
    #[unsafe(naked)]
    pub unsafe extern "C" fn cull_stub() {
        core::arch::naked_asm!(
            "push eax",
            "push edx",
            "push ecx",
            "lea eax, [esp + 16]",
            "push eax",
            "push ecx",
            "call {body}",
            "test eax, eax",
            "pop ecx",
            "pop edx",
            "pop eax",
            "jnz 1f",
            "jmp dword ptr [{orig} + {off}]",
            "1:",
            "ret {pop}",
            body = sym cull_body,
            orig = sym SITE_ORIG,
            off = const ROW_CULL * 4,
            pop = const T[ROW_CULL].stack_bytes,
        )
    }

    /// §36.35.8: [`cull_stub`] with the §36.17 cull counter (one stub, both
    /// jobs): a call that runs is made and counted exactly as
    /// `substep_skip::live::cull_count_stub` does (calls, delivering calls,
    /// cars, odd); a skipped call is counted apart in
    /// [`crate::substep_skip::CULL_TWO_RATE_SKIPPED`]:
    ///
    /// ```text
    /// (the decision of cull_stub); jnz 3f
    /// push [esp+8]; push [esp+8]; call [SITE_ORIG + 4·12]   ; pops 8
    /// inc [CULL_CELLS]; cmp eax,0x10000; jae 4f
    /// add [CULL_CELLS+8],eax; test eax,eax; jz 5f; inc [CULL_CELLS+4]
    /// 5: ret 8
    /// 4: inc [CULL_CELLS+12]; ret 8
    /// 3: inc [CULL_TWO_RATE_SKIPPED]; ret 8
    /// ```
    /// No extra-piece skip test: two-rate is not valid with extra
    /// sub-steps, so no skip bit is ever set while this stub is installed.
    ///
    /// # Safety
    /// As [`cull_stub`].
    #[unsafe(naked)]
    pub unsafe extern "C" fn cull_count_stub() {
        core::arch::naked_asm!(
            "push eax",
            "push edx",
            "push ecx",
            "lea eax, [esp + 16]",
            "push eax",
            "push ecx",
            "call {body}",
            "test eax, eax",
            "pop ecx",
            "pop edx",
            "pop eax",
            "jnz 3f",
            "push dword ptr [esp + 8]",
            "push dword ptr [esp + 8]",
            "call dword ptr [{orig} + {off}]",
            "inc dword ptr [{cull}]",
            "cmp eax, {odd}",
            "jae 4f",
            "add dword ptr [{cull} + 8], eax",
            "test eax, eax",
            "jz 5f",
            "inc dword ptr [{cull} + 4]",
            "5:",
            "ret {pop}",
            "4:",
            "inc dword ptr [{cull} + 12]",
            "ret {pop}",
            "3:",
            "inc dword ptr [{skipped}]",
            "ret {pop}",
            body = sym cull_body,
            orig = sym SITE_ORIG,
            off = const ROW_CULL * 4,
            pop = const T[ROW_CULL].stack_bytes,
            cull = sym crate::substep_skip::CULL_CELLS,
            skipped = sym crate::substep_skip::CULL_TWO_RATE_SKIPPED,
            odd = const crate::substep_skip::CULL_ODD_LIMIT,
        )
    }

    /// §36.36: one part stub of the plain shape (the lot calls #11, #14,
    /// #15 and the box integrator #13). The decision is the plan word of
    /// the piece, tested in the order of [`super::part_call`]:
    ///
    /// ```text
    /// test [PIECE+PLAN],PLAN_ON; jz 9f          ; not a part piece: tail jump
    /// cmp ecx,[FRAME_THIS]; jne 8f              ; another object: fine, counted
    /// test [PIECE+PLAN],SKIP; jnz 3f
    /// test [PIECE+PLAN],COARSE; jnz 4f
    /// inc [CELLS_LIVE+fine]
    /// 9: jmp [target]                           ; fine: tail jump, frame untouched
    /// 8: inc [CELLS_LIVE+other]; jmp [target]
    /// 3: inc [CELLS_LIVE+skip]; ret N           ; skip: the callee's cleanup, eax kept
    /// 4: inc [CELLS_LIVE+coarse]
    ///    push ecx; push [ecx+0x29c]             ; this, the piece's h
    ///    push eax; mov eax,[FRAME_DT]; mov [ecx+0x29c],eax; pop eax
    ///    push [esp+8+4n] x n                    ; the n arguments again
    ///    call [target]                          ; the original with h = dt
    ///    push eax; push ecx
    ///    mov ecx,[esp+12]; mov eax,[esp+8]; mov [ecx+0x29c],eax   ; h back
    ///    pop ecx; pop eax; add esp,8
    ///    ret N
    /// ```
    /// Only EFLAGS change on the fine and skip paths; `ebx/esi/edi/ebp`
    /// are never written; on the coarse path `eax` / `ecx` are the
    /// callee's (`edx` too: the stub does not touch it after the call).
    macro_rules! part_stub {
        ($(#[$m:meta])* $name:ident, $target:path, $off:expr, $n:expr,
         $skip:expr, $coarse:expr, $cs:expr, $cc:expr, $cf:expr) => {
            $(#[$m])*
            ///
            /// # Safety
            /// Never called from Rust except by the x86 tests: only its
            /// address is written into the game's code.
            #[unsafe(naked)]
            pub unsafe extern "C" fn $name() {
                core::arch::naked_asm!(
                    "test dword ptr [{piece} + {plan}], {on}",
                    "jz 9f",
                    "cmp ecx, dword ptr [{this}]",
                    "jne 8f",
                    "test dword ptr [{piece} + {plan}], {skip}",
                    "jnz 3f",
                    "test dword ptr [{piece} + {plan}], {coarse}",
                    "jnz 4f",
                    "inc dword ptr [{cells} + {cf}]",
                    "9:",
                    "jmp dword ptr [{orig} + {off}]",
                    "8:",
                    "inc dword ptr [{cells} + {co}]",
                    "jmp dword ptr [{orig} + {off}]",
                    "3:",
                    "inc dword ptr [{cells} + {cs}]",
                    "ret {ret}",
                    "4:",
                    "inc dword ptr [{cells} + {cc}]",
                    "push ecx",
                    "push dword ptr [ecx + {h}]",
                    "push eax",
                    "mov eax, dword ptr [{dt}]",
                    "mov dword ptr [ecx + {h}], eax",
                    "pop eax",
                    ".rept {n}",
                    "push dword ptr [esp + {top}]",
                    ".endr",
                    "call dword ptr [{orig} + {off}]",
                    "push eax",
                    "push ecx",
                    "mov ecx, dword ptr [esp + 12]",
                    "mov eax, dword ptr [esp + 8]",
                    "mov dword ptr [ecx + {h}], eax",
                    "pop ecx",
                    "pop eax",
                    "add esp, 8",
                    "ret {ret}",
                    piece = sym PIECE,
                    plan = const PLAN,
                    on = const super::PLAN_ON,
                    this = sym FRAME_THIS,
                    skip = const $skip,
                    coarse = const $coarse,
                    cells = sym CELLS_LIVE,
                    cf = const cell($cf),
                    cs = const cell($cs),
                    cc = const cell($cc),
                    co = const cell(super::Cell::OtherThis),
                    orig = sym $target,
                    off = const $off,
                    h = const H_OFF,
                    dt = sym FRAME_DT,
                    n = const $n,
                    // this, h, then the n arguments above the return
                    // address: the last one at esp + 8 + 4 n.
                    top = const 8 + 4 * $n,
                    ret = const 4 * $n,
                )
            }
        };
    }

    part_stub!(
        /// §36.36: the lot-path following stub (#11 `0x7362c9` →
        /// `0x72f5f0(vec, &node+4, unit, elemIdx, dir)`, `ret 0x14`). With
        /// the coarse step the whole call, including its own horizon
        /// writer call `0x72f61f` and the reads of `[veh+0x29c]` after it
        /// (§36.28 fact 6), sees `dt`.
        lot_follow_stub,
        SITE_ORIG,
        ROW_LOT_FOLLOW * 4,
        5,
        super::PLAN_LOT_SKIP,
        super::PLAN_LOT_COARSE,
        super::Cell::LotSkip,
        super::Cell::LotCoarse,
        super::Cell::LotFine
    );
    part_stub!(
        /// §36.36: the lot drive stub (#14 `0x7364df` → `0x72d3d0(vec0,
        /// elemIdx)`, `ret 8`).
        lot_drive_stub,
        SITE_ORIG,
        ROW_LOT_DRIVE * 4,
        2,
        super::PLAN_LOT_SKIP,
        super::PLAN_LOT_COARSE,
        super::Cell::LotSkip,
        super::Cell::LotCoarse,
        super::Cell::LotFine
    );
    part_stub!(
        /// §36.36: the lot departure stub (#15 `0x7364f7` →
        /// `0x72e970(vec1, elemIdx)`, `ret 8`).
        lot_depart_stub,
        SITE_ORIG,
        ROW_LOT_DEPART * 4,
        2,
        super::PLAN_LOT_SKIP,
        super::PLAN_LOT_COARSE,
        super::Cell::LotSkip,
        super::Cell::LotCoarse,
        super::Cell::LotFine
    );
    part_stub!(
        /// §36.36: the box integrator stub (#13 `0x736406` →
        /// `0x7339e0(linkRec, box, dir, vec)`, `ret 0x10`). Its target is
        /// [`BOX_INT_TARGET`]: the original, or the §36.32 census stub of
        /// #13 when the census is installed (one stub for both jobs; the
        /// census then counts the calls that run, coarse ones included).
        box_integrate_stub,
        BOX_INT_TARGET,
        0,
        4,
        super::PLAN_BOX_SKIP,
        super::PLAN_BOX_COARSE,
        super::Cell::BoxIntSkip,
        super::Cell::BoxIntCoarse,
        super::Cell::BoxIntFine
    );

    /// §36.36: the box car-following stub (#8 `0x7361c8` →
    /// `0x735300(vec, box, dir, laneCount)`, `ret 0x10`): the shape of
    /// [`part_stub!`] (box bits), plus, on piece 1 for a call of the
    /// frame's vehicle, one Rust call that counts the direction's live cars
    /// before the decision:
    ///
    /// ```text
    /// test [PIECE+PLAN],PLAN_ON; jz 9f
    /// cmp ecx,[FRAME_THIS]; jne 8f
    /// test [PIECE+PLAN],PLAN_LATER; jnz 5f
    /// push eax; push edx; push ecx; lea eax,[esp+16]; push eax; push ecx
    /// call box_cars_body                      ; stdcall(this, &args)
    /// pop ecx; pop edx; pop eax
    /// 5: (the part_stub! decision: BOX_SKIP, BOX_COARSE, fine)
    /// ```
    /// The Rust body runs before the callee, where `eax`, `edx`, EFLAGS and
    /// `xmm0..7` are dead (the callee is `0x735300`, as at #7: §36.17,
    /// §36.26); `eax` / `edx` are restored anyway.
    ///
    /// # Safety
    /// Never called from Rust except by the x86 tests: only its address is
    /// written into the game's code.
    #[unsafe(naked)]
    pub unsafe extern "C" fn box_follow_stub() {
        core::arch::naked_asm!(
            "test dword ptr [{piece} + {plan}], {on}",
            "jz 9f",
            "cmp ecx, dword ptr [{this}]",
            "jne 8f",
            "test dword ptr [{piece} + {plan}], {later}",
            "jnz 5f",
            "push eax",
            "push edx",
            "push ecx",
            "lea eax, [esp + 16]",
            "push eax",
            "push ecx",
            "call {body}",
            "pop ecx",
            "pop edx",
            "pop eax",
            "5:",
            "test dword ptr [{piece} + {plan}], {skip}",
            "jnz 3f",
            "test dword ptr [{piece} + {plan}], {coarse}",
            "jnz 4f",
            "inc dword ptr [{cells} + {cf}]",
            "9:",
            "jmp dword ptr [{orig} + {off}]",
            "8:",
            "inc dword ptr [{cells} + {co}]",
            "jmp dword ptr [{orig} + {off}]",
            "3:",
            "inc dword ptr [{cells} + {cs}]",
            "ret 16",
            "4:",
            "inc dword ptr [{cells} + {cc}]",
            "push ecx",
            "push dword ptr [ecx + {h}]",
            "push eax",
            "mov eax, dword ptr [{dt}]",
            "mov dword ptr [ecx + {h}], eax",
            "pop eax",
            ".rept 4",
            "push dword ptr [esp + 24]",
            ".endr",
            "call dword ptr [{orig} + {off}]",
            "push eax",
            "push ecx",
            "mov ecx, dword ptr [esp + 12]",
            "mov eax, dword ptr [esp + 8]",
            "mov dword ptr [ecx + {h}], eax",
            "pop ecx",
            "pop eax",
            "add esp, 8",
            "ret 16",
            piece = sym PIECE,
            plan = const PLAN,
            on = const super::PLAN_ON,
            later = const super::PLAN_LATER,
            this = sym FRAME_THIS,
            body = sym box_cars_body,
            skip = const super::PLAN_BOX_SKIP,
            coarse = const super::PLAN_BOX_COARSE,
            cells = sym CELLS_LIVE,
            cf = const cell(super::Cell::BoxFollowFine),
            cs = const cell(super::Cell::BoxFollowSkip),
            cc = const cell(super::Cell::BoxFollowCoarse),
            co = const cell(super::Cell::OtherThis),
            orig = sym SITE_ORIG,
            off = const ROW_BOX_FOLLOW * 4,
            h = const H_OFF,
            dt = sym FRAME_DT,
        )
    }

    /// §36.36: the pre-pass call stub (#6 `0x7360b7` → `0x735d90`, no
    /// stack argument, `ret`): on a later piece with every part coarse
    /// ([`super::PLAN_PREPASS_SKIP`]) the call returns at once; otherwise a
    /// tail jump (counted on later pieces).
    ///
    /// ```text
    /// test [PIECE+PLAN],PLAN_ON; jz 9f
    /// cmp ecx,[FRAME_THIS]; jne 8f
    /// test [PIECE+PLAN],PLAN_LATER; jz 9f
    /// test [PIECE+PLAN],PLAN_PREPASS_SKIP; jnz 3f
    /// inc [CELLS_LIVE+PrepassRun]
    /// 9: jmp [SITE_ORIG + 4·4]
    /// 8: inc [CELLS_LIVE+OtherThis]; jmp [SITE_ORIG + 4·4]
    /// 3: inc [CELLS_LIVE+PrepassSkip]; ret    ; eax kept (the body does not read it)
    /// ```
    ///
    /// # Safety
    /// Never called from Rust except by the x86 tests: only its address is
    /// written into the game's code.
    #[unsafe(naked)]
    pub unsafe extern "C" fn prepass_call_stub() {
        core::arch::naked_asm!(
            "test dword ptr [{piece} + {plan}], {on}",
            "jz 9f",
            "cmp ecx, dword ptr [{this}]",
            "jne 8f",
            "test dword ptr [{piece} + {plan}], {later}",
            "jz 9f",
            "test dword ptr [{piece} + {plan}], {skip}",
            "jnz 3f",
            "inc dword ptr [{cells} + {run}]",
            "9:",
            "jmp dword ptr [{orig} + {off}]",
            "8:",
            "inc dword ptr [{cells} + {co}]",
            "jmp dword ptr [{orig} + {off}]",
            "3:",
            "inc dword ptr [{cells} + {cs}]",
            "ret",
            piece = sym PIECE,
            plan = const PLAN,
            on = const super::PLAN_ON,
            later = const super::PLAN_LATER,
            this = sym FRAME_THIS,
            skip = const super::PLAN_PREPASS_SKIP,
            cells = sym CELLS_LIVE,
            run = const cell(super::Cell::PrepassRun),
            cs = const cell(super::Cell::PrepassSkip),
            co = const cell(super::Cell::OtherThis),
            orig = sym SITE_ORIG,
            off = const ROW_PREPASS * 4,
        )
    }

    /// §36.36: the box horizon writer stub (`0x735e29` → `0x72e2c0(entry,
    /// box, dir)`, `ret 0xc`; installed only with the boxes coarse; every
    /// box car is then coarse): the writer runs with `[veh+0x29c]` = `dt`
    /// ([`super::PLAN_BOX_WRITER_SWAP`]: piece 1, or a later piece with
    /// the pre-pass fine), or returns at once (a later piece with the
    /// pre-pass coarse); otherwise a tail jump. The swap is the one of
    /// [`prepass_stub`] (§36.28 facts 1 to 4 hold at both sites).
    ///
    /// ```text
    /// test [PIECE+PLAN],PLAN_ON; jz 9f
    /// cmp ecx,[FRAME_THIS]; jne 8f
    /// test [PIECE+PLAN],PLAN_BOX_WRITER_SWAP; jnz 4f
    /// test [PIECE+PLAN],PLAN_WRITER_LEAVE; jz 9f
    /// test [PIECE+PLAN],PLAN_BOX_SKIP; jz 9f
    /// inc [CELLS_LIVE+WriterLeftBoxes]; ret 12
    /// 9: jmp [PREPASS_ORIG]
    /// 8: inc [CELLS_LIVE+OtherThis]; jmp [PREPASS_ORIG]
    /// 4: inc [CELLS_LIVE+BoxSwaps]; (the swap call of prepass_stub); ret 12
    /// ```
    ///
    /// # Safety
    /// Never called from Rust except by the x86 tests: only its address is
    /// written into the game's code.
    #[unsafe(naked)]
    pub unsafe extern "C" fn box_writer_stub() {
        core::arch::naked_asm!(
            "test dword ptr [{piece} + {plan}], {on}",
            "jz 9f",
            "cmp ecx, dword ptr [{this}]",
            "jne 8f",
            "test dword ptr [{piece} + {plan}], {swap}",
            "jnz 4f",
            "test dword ptr [{piece} + {plan}], {leave}",
            "jz 9f",
            "test dword ptr [{piece} + {plan}], {bskip}",
            "jz 9f",
            "inc dword ptr [{cells} + {cl}]",
            "ret 12",
            "9:",
            "jmp dword ptr [{orig}]",
            "8:",
            "inc dword ptr [{cells} + {co}]",
            "jmp dword ptr [{orig}]",
            "4:",
            "inc dword ptr [{cells} + {cw}]",
            "push ecx",
            "push dword ptr [ecx + {h}]",
            "push eax",
            "mov eax, dword ptr [{dt}]",
            "mov dword ptr [ecx + {h}], eax",
            "pop eax",
            ".rept 3",
            "push dword ptr [esp + 20]",
            ".endr",
            "call dword ptr [{orig}]",
            "push eax",
            "push ecx",
            "mov ecx, dword ptr [esp + 12]",
            "mov eax, dword ptr [esp + 8]",
            "mov dword ptr [ecx + {h}], eax",
            "pop ecx",
            "pop eax",
            "add esp, 8",
            "ret 12",
            piece = sym PIECE,
            plan = const PLAN,
            on = const super::PLAN_ON,
            this = sym FRAME_THIS,
            swap = const super::PLAN_BOX_WRITER_SWAP,
            leave = const super::PLAN_WRITER_LEAVE,
            bskip = const super::PLAN_BOX_SKIP,
            cells = sym CELLS_LIVE,
            cl = const cell(super::Cell::WriterLeftBoxes),
            cw = const cell(super::Cell::BoxSwaps),
            co = const cell(super::Cell::OtherThis),
            orig = sym PREPASS_ORIG,
            h = const H_OFF,
            dt = sym FRAME_DT,
        )
    }

    /// §36.36: the link horizon writer stub with the pre-pass coarse
    /// (`0x735ecc` → `0x72e2c0(entry, link, dir)`, `ret 0xc`; installed
    /// instead of [`prepass_stub`] when [`super::COARSE_PREPASS`] is set).
    /// The decision is [`super::prepass_classes_parts`]: `eax` = 0 fine
    /// (tail jump), 1 left alone (`ret 12`, a coarse car on a later piece),
    /// 2 the swap of [`prepass_stub`] (a coarse car on piece 1):
    ///
    /// ```text
    /// push eax; push edx; push ecx; lea eax,[esp+16]; push eax; push ecx
    /// call prepass_parts_body          ; stdcall(this, &args) -> eax
    /// cmp eax,1
    /// pop ecx; pop edx; pop eax        ; flags kept
    /// je 2f; ja 3f
    /// jmp [PREPASS_ORIG]
    /// 2: ret 12
    /// 3: (the swap call of prepass_stub); ret 12
    /// ```
    ///
    /// # Safety
    /// Never called from Rust except by the x86 tests: only its address is
    /// written into the game's code.
    #[unsafe(naked)]
    pub unsafe extern "C" fn prepass_parts_stub() {
        core::arch::naked_asm!(
            "push eax",
            "push edx",
            "push ecx",
            "lea eax, [esp + 16]",
            "push eax",
            "push ecx",
            "call {body}",
            "cmp eax, 1",
            "pop ecx",
            "pop edx",
            "pop eax",
            "je 2f",
            "ja 3f",
            "jmp dword ptr [{orig}]",
            "2:",
            "ret 12",
            "3:",
            "push ecx",
            "push dword ptr [ecx + {h}]",
            "push eax",
            "mov eax, dword ptr [{dt}]",
            "mov dword ptr [ecx + {h}], eax",
            "pop eax",
            ".rept 3",
            "push dword ptr [esp + 20]",
            ".endr",
            "call dword ptr [{orig}]",
            "push eax",
            "push ecx",
            "mov ecx, dword ptr [esp + 12]",
            "mov eax, dword ptr [esp + 8]",
            "mov dword ptr [ecx + {h}], eax",
            "pop ecx",
            "pop eax",
            "add esp, 8",
            "ret 12",
            body = sym prepass_parts_body,
            orig = sym PREPASS_ORIG,
            h = const H_OFF,
            dt = sym FRAME_DT,
        )
    }

    /// §36.39: the stop-line walk stub (`0x73602b` → `0x72fbc0(entry,
    /// link, dir)`, `ret 0xc`; Q7 item 3: at entry `[esp+4]` = entry,
    /// `[esp+8]` = link, `[esp+0xc]` = dir, `ecx` = veh; `eax` / `ecx`
    /// reloaded after the call, the result unused). The decision is
    /// [`super::walk_call`], read from the plan, the table and the marks
    /// (no game memory but the entry's `+0x10` and `+0`, which the caller
    /// passed and the callee reads):
    ///
    /// ```text
    /// test [PIECE+PLAN],PLAN_PC_LATER; jnz 1f
    /// test [PIECE+PLAN],PLAN_PC; jz 9f
    /// inc [CELLS+WalkFirst]
    /// 9: jmp [WALK_ORIG]                          ; not decided: tail jump
    /// 1: cmp ecx,[FRAME_THIS]; jne 8f
    /// push eax; push edx; push ecx
    /// mov eax,[esp+20]; mov edx,[esp+24]          ; link, dir
    /// cmp eax,TABLE_LINKS; jae 5f; cmp edx,1; ja 5f
    /// lea eax,[edx+eax*2]                         ; key
    /// imul edx,eax,REC                            ; the record
    /// mov ecx,[PIECE+FRAME]
    /// cmp ecx,[TABLE+edx+STAND]; jne 6f           ; no marks this frame
    /// mov edx,[esp+16]; mov edx,[edx+0x10]        ; transIdx
    /// cmp edx,MARK_IDX; jae 4f                    ; negative or too large
    /// cmp ecx,[MARKS+edx*4+STAMP]; jne 3f
    /// or eax,STANDING; cmp eax,[MARKS+edx*4+KEY]; jne 3f
    /// mov eax,[esp+16]; mov eax,[eax]; cmp eax,[MARKS+edx*4+POS]; jne 3f
    /// pop ecx; pop edx; pop eax
    /// inc [CELLS+WalkSkip]; ret 12                ; skip: eax kept
    /// 6: cmp ecx,[TABLE+edx+CLASS_FRAME]; jne 5f  ; no class: fine
    ///    mov ecx,[TABLE+edx+CLASS]; test ecx,[PIECE+MODE]; jnz 5f
    ///    inc [CELLS+WalkAllMoved]; jmp 7f
    /// 5: inc [CELLS+WalkFine]; jmp 7f
    /// 4: inc [CELLS+WalkIndex]; jmp 7f
    /// 3: inc [CELLS+WalkNotStanding]
    /// 7: pop ecx; pop edx; pop eax; jmp [WALK_ORIG]
    /// 8: inc [CELLS+PrepassOtherThis]; jmp [WALK_ORIG]
    /// ```
    /// Instructions to the `ret` or the tail jump (i686 release listing):
    /// skip 36; outside a decided piece 5 (piece 1: 6); another `this` 6;
    /// a later piece that runs: a link beyond the table 17, out of range
    /// 28, a fine direction, a coarse one without marks or a car not
    /// stamped 29, another direction's mark 32, a changed `+0` 36.
    /// `ebx/esi/edi/ebp` are never written; on every path that runs the
    /// original `eax`, `ecx`, `edx` are the caller's.
    ///
    /// # Safety
    /// Never called from Rust except by the x86 tests: only its address is
    /// written into the game's code.
    #[unsafe(naked)]
    pub unsafe extern "C" fn walk_stub() {
        core::arch::naked_asm!(
            "test dword ptr [{piece} + {plan}], {later}",
            "jnz 1f",
            "test dword ptr [{piece} + {plan}], {pc}",
            "jz 9f",
            "inc dword ptr [{cells} + {c_first}]",
            "9:",
            "jmp dword ptr [{orig}]",
            "1:",
            "cmp ecx, dword ptr [{this}]",
            "jne 8f",
            "push eax",
            "push edx",
            "push ecx",
            "mov eax, dword ptr [esp + 20]",
            "mov edx, dword ptr [esp + 24]",
            "cmp eax, {links}",
            "jae 5f",
            "cmp edx, 1",
            "ja 5f",
            "lea eax, [edx + eax*2]",
            "imul edx, eax, {rec}",
            "mov ecx, dword ptr [{piece} + {frame}]",
            "cmp ecx, dword ptr [{table} + edx + {stand}]",
            "jne 6f",
            "mov edx, dword ptr [esp + 16]",
            "mov edx, dword ptr [edx + 16]",
            "cmp edx, {idx}",
            "jae 4f",
            "cmp ecx, dword ptr [{marks} + edx*4 + {mstamp}]",
            "jne 3f",
            "or eax, {standing}",
            "cmp eax, dword ptr [{marks} + edx*4 + {mkey}]",
            "jne 3f",
            "mov eax, dword ptr [esp + 16]",
            "mov eax, dword ptr [eax]",
            "cmp eax, dword ptr [{marks} + edx*4 + {mpos}]",
            "jne 3f",
            "pop ecx",
            "pop edx",
            "pop eax",
            "inc dword ptr [{cells} + {c_skip}]",
            "ret 12",
            "6:",
            "cmp ecx, dword ptr [{table} + edx + {cf}]",
            "jne 5f",
            "mov ecx, dword ptr [{table} + edx + {cls}]",
            "test ecx, dword ptr [{piece} + {mode}]",
            "jnz 5f",
            "inc dword ptr [{cells} + {c_all}]",
            "jmp 7f",
            "5:",
            "inc dword ptr [{cells} + {c_fine}]",
            "jmp 7f",
            "4:",
            "inc dword ptr [{cells} + {c_index}]",
            "jmp 7f",
            "3:",
            "inc dword ptr [{cells} + {c_not}]",
            "7:",
            "pop ecx",
            "pop edx",
            "pop eax",
            "jmp dword ptr [{orig}]",
            "8:",
            "inc dword ptr [{cells} + {c_other}]",
            "jmp dword ptr [{orig}]",
            piece = sym PIECE,
            plan = const PLAN,
            later = const super::PLAN_PC_LATER,
            pc = const super::PLAN_PC,
            frame = const P_FRAME,
            mode = const P_MODE,
            this = sym FRAME_THIS,
            cells = sym CELLS_LIVE,
            table = sym TABLE,
            marks = sym super::MARKS,
            links = const super::TABLE_LINKS,
            rec = const REC,
            stand = const R_STAND,
            cf = const R_CF,
            cls = const R_CLASS,
            idx = const super::MARK_IDX,
            mstamp = const M_STAMP,
            mkey = const M_KEY,
            mpos = const M_POS,
            standing = const super::STANDING,
            c_first = const cell(super::Cell::WalkFirst),
            c_skip = const cell(super::Cell::WalkSkip),
            c_all = const cell(super::Cell::WalkAllMoved),
            c_fine = const cell(super::Cell::WalkFine),
            c_index = const cell(super::Cell::WalkIndex),
            c_not = const cell(super::Cell::WalkNotStanding),
            c_other = const cell(super::Cell::PrepassOtherThis),
            orig = sym WALK_ORIG,
        )
    }

    /// §36.39: the lane-pass stub (`0x73604c` → `0x734b80(vecHdr, link,
    /// dir, laneCount)`, `ret 0x10`; Q7 item 1: at entry `[esp+8]` = link,
    /// `[esp+0xc]` = dir, `ecx` = veh; the caller keeps `ebx`, `ebp`,
    /// `esi`, `edi` live and reloads `edi`, `ecx`; `eax` / `edx` dead; the
    /// result unused). The decision is [`super::lane_call`]:
    ///
    /// ```text
    /// test [PIECE+PLAN],PLAN_PC_LATER; jnz 1f
    /// test [PIECE+PLAN],PLAN_PC; jz 9f
    /// inc [CELLS+LaneFirst]
    /// 9: jmp [LANE_ORIG]
    /// 1: cmp ecx,[FRAME_THIS]; jne 8f
    /// push eax; push edx
    /// mov eax,[esp+16]; mov edx,[esp+20]          ; link, dir
    /// cmp eax,TABLE_LINKS; jae 5f; cmp edx,1; ja 5f
    /// lea eax,[edx+eax*2]; imul eax,eax,REC
    /// mov edx,[PIECE+FRAME]
    /// cmp edx,[TABLE+eax+CLASS_FRAME]; jne 5f     ; no class: run
    /// mov edx,[TABLE+eax+CLASS]; test edx,[PIECE+MODE]; jnz 5f
    /// pop edx; pop eax; inc [CELLS+LaneSkip]; ret 16
    /// 5: pop edx; pop eax; inc [CELLS+LaneFine]; jmp [LANE_ORIG]
    /// 8: inc [CELLS+PrepassOtherThis]; jmp [LANE_ORIG]
    /// ```
    /// Instructions to the `ret` or the tail jump (i686 release listing):
    /// skip 24; a later piece that runs: a fine class 24, no class this
    /// frame 21, a link beyond the table 14; outside a decided piece 5
    /// (piece 1: 6); another `this` 6. `ebx/esi/edi/ebp` are never
    /// written.
    ///
    /// # Safety
    /// Never called from Rust except by the x86 tests: only its address is
    /// written into the game's code.
    #[unsafe(naked)]
    pub unsafe extern "C" fn lane_stub() {
        core::arch::naked_asm!(
            "test dword ptr [{piece} + {plan}], {later}",
            "jnz 1f",
            "test dword ptr [{piece} + {plan}], {pc}",
            "jz 9f",
            "inc dword ptr [{cells} + {c_first}]",
            "9:",
            "jmp dword ptr [{orig}]",
            "1:",
            "cmp ecx, dword ptr [{this}]",
            "jne 8f",
            "push eax",
            "push edx",
            "mov eax, dword ptr [esp + 16]",
            "mov edx, dword ptr [esp + 20]",
            "cmp eax, {links}",
            "jae 5f",
            "cmp edx, 1",
            "ja 5f",
            "lea eax, [edx + eax*2]",
            "imul eax, eax, {rec}",
            "mov edx, dword ptr [{piece} + {frame}]",
            "cmp edx, dword ptr [{table} + eax + {cf}]",
            "jne 5f",
            "mov edx, dword ptr [{table} + eax + {cls}]",
            "test edx, dword ptr [{piece} + {mode}]",
            "jnz 5f",
            "pop edx",
            "pop eax",
            "inc dword ptr [{cells} + {c_skip}]",
            "ret 16",
            "5:",
            "pop edx",
            "pop eax",
            "inc dword ptr [{cells} + {c_fine}]",
            "jmp dword ptr [{orig}]",
            "8:",
            "inc dword ptr [{cells} + {c_other}]",
            "jmp dword ptr [{orig}]",
            piece = sym PIECE,
            plan = const PLAN,
            later = const super::PLAN_PC_LATER,
            pc = const super::PLAN_PC,
            frame = const P_FRAME,
            mode = const P_MODE,
            this = sym FRAME_THIS,
            cells = sym CELLS_LIVE,
            table = sym TABLE,
            links = const super::TABLE_LINKS,
            rec = const REC,
            cf = const R_CF,
            cls = const R_CLASS,
            c_first = const cell(super::Cell::LaneFirst),
            c_skip = const cell(super::Cell::LaneSkip),
            c_fine = const cell(super::Cell::LaneFine),
            c_other = const cell(super::Cell::PrepassOtherThis),
            orig = sym LANE_ORIG,
        )
    }

    fn addr(f: unsafe extern "C" fn()) -> u32 {
        f as usize as u32
    }

    /// §36.39: the walk stub's address.
    #[must_use]
    pub fn walk_stub_addr() -> u32 {
        addr(walk_stub)
    }

    /// §36.39: the lane stub's address.
    #[must_use]
    pub fn lane_stub_addr() -> u32 {
        addr(lane_stub)
    }

    /// The two-rate stub of row `i` (`None` for another row); the cull row
    /// takes the counting variant with the §36.17 cull counter (`count`).
    /// §36.36: in the new form of a class mode (`mode` has
    /// [`super::PARTS_FORM`]) also the part rows #6, #8, #11, #13, #14,
    /// #15; the old form and the skip rule take exactly the rows they took
    /// before.
    #[must_use]
    pub fn stub_for(i: usize, count: bool, mode: u32) -> Option<u32> {
        let parts = super::is_classes(mode) && mode & super::PARTS_FORM != 0;
        match i {
            ROW_FOLLOW => Some(addr(follow_stub)),
            ROW_INTEGRATE => Some(addr(integrate_stub)),
            ROW_CULL if count => Some(addr(cull_count_stub)),
            ROW_CULL => Some(addr(cull_stub)),
            ROW_PREPASS if parts => Some(addr(prepass_call_stub)),
            ROW_BOX_FOLLOW if parts => Some(addr(box_follow_stub)),
            ROW_LOT_FOLLOW if parts => Some(addr(lot_follow_stub)),
            ROW_BOX_INTEGRATE if parts => Some(addr(box_integrate_stub)),
            ROW_LOT_DRIVE if parts => Some(addr(lot_drive_stub)),
            ROW_LOT_DEPART if parts => Some(addr(lot_depart_stub)),
            _ => None,
        }
    }

    /// The pre-pass stub's address.
    #[must_use]
    pub fn prepass_stub_addr() -> u32 {
        addr(prepass_stub)
    }

    /// §36.36: the stub of the links writer site `0x735ecc` for `mode`:
    /// [`prepass_parts_stub`] in the new form with the pre-pass coarse,
    /// else [`prepass_stub`] (unchanged).
    #[must_use]
    pub fn prepass_links_stub_addr(mode: u32) -> u32 {
        if mode & super::PARTS_FORM != 0 && mode & super::COARSE_PREPASS != 0 {
            addr(prepass_parts_stub)
        } else {
            addr(prepass_stub)
        }
    }

    /// §36.36: the box writer stub's address.
    #[must_use]
    pub fn box_writer_stub_addr() -> u32 {
        addr(box_writer_stub)
    }

    /// The call's `N` stack arguments.
    fn args<const N: usize>(at: u32) -> [u32; N] {
        let mut a = [0u32; N];
        for (i, d) in (0u32..).zip(a.iter_mut()) {
            // SAFETY: the stub's own incoming stack arguments (N words
            // above its return address, pushed by the game for this call).
            *d = unsafe { core::ptr::read_unaligned((at + 4 * i) as usize as *const u32) };
        }
        a
    }

    /// The class-mode state of this piece.
    fn class_now() -> ClassNow {
        let (piece, _) = PIECE.now();
        let (frame, _, last) = PIECE.frame();
        ClassNow {
            piece,
            frame,
            last,
            fine: PIECE.mode() & super::CLASSES_ALL,
        }
    }

    /// `true` if this piece runs in class mode.
    fn classes() -> bool {
        super::is_classes(PIECE.mode())
    }

    /// §36.35: the car-following signature of `(vec, link, dir, _)`: the
    /// walk for `begin`, `end` and the live count only (`vec` is argument 1
    /// of `0x735300`); a checked walk forced by an invalid window counted.
    #[inline(always)]
    fn follow_sig(this: u32, a: &[u32; 4]) -> Result<VecCount, Refusal> {
        let (r, fell_back) = walk(0, &LINKS, this, a[1], a[2], a[0], Need::Live);
        if fell_back {
            CELLS_LIVE.add(super::Cell::WalkChecked, 1);
        }
        r
    }

    /// §36.39: [`follow_sig`] and whether the vector was read raw (the
    /// fast walk in a valid window), so that it may be read again.
    #[inline(always)]
    fn follow_walk(this: u32, a: &[u32; 4]) -> (Result<VecCount, Refusal>, bool) {
        let (r, fell_back) = walk(0, &LINKS, this, a[1], a[2], a[0], Need::Live);
        if fell_back {
            CELLS_LIVE.add(super::Cell::WalkChecked, 1);
        }
        (r, !fell_back && walk_is_fast())
    }

    /// §36.39: the walk setting is fast.
    fn walk_is_fast() -> bool {
        crate::substep_probe::WALK.load(Ordering::Relaxed) == crate::substep_probe::WALK_FAST
    }

    /// The car-following decision: `0` fine, `1` skip, `2` coarse.
    ///
    /// # Safety
    /// Only called by [`follow_stub`] with the call's `this` and a pointer
    /// to its four stack arguments `(vec, link, dir, laneCount)`.
    unsafe extern "stdcall" fn follow_body(this: u32, at: u32) -> u32 {
        let now = PIECE.now();
        if now.0 == 0 {
            CELLS_LIVE.add(super::Cell::Inactive, 1);
            return 0;
        }
        let a = args::<4>(at);
        if classes() {
            let c = class_now();
            let (sig, fast) = if super::follow_needs_walk(&TABLE, &CELLS_LIVE, c, a[1], a[2]) {
                let (r, fast) = follow_walk(this, &a);
                (Some(r), fast)
            } else {
                (None, false)
            };
            let act = super::follow_classes(&TABLE, &CELLS_LIVE, c, a[1], a[2], sig);
            // §36.39: the cars present at the coarse direction's piece-1
            // call (`Coarse` is piece 1 only).
            if act == super::Act::Coarse
                && PIECE.mode() & super::PREPASS_WALK != 0
                && let Some(r) = sig
            {
                // SAFETY: with `fast` the walk just read `[begin, end)` of
                // the game's own vector raw in the validated window, on
                // this thread before the callee (§36.35.2).
                unsafe {
                    super::note_present(
                        &crate::memory::live::RawProcess,
                        &TABLE,
                        &super::MARKS,
                        c.frame,
                        a[1],
                        a[2],
                        r,
                        fast,
                    );
                }
            }
            return act as u32;
        }
        let sig = follow_sig(this, &a);
        u32::from(super::decide(&TABLE, &CELLS_LIVE, now, a[1], a[2], sig) == Decision::Skip)
    }

    /// The integrator decision: `0` fine, `1` skip, `2` coarse.
    ///
    /// # Safety
    /// Only called by [`integrate_stub`] with the call's `this` and a
    /// pointer to its four stack arguments `(linkRec, link, dir, vec)`.
    unsafe extern "stdcall" fn int_pre_body(_this: u32, at: u32) -> u32 {
        let a = args::<4>(at);
        if classes() {
            return super::integrate_classes(&TABLE, &CELLS_LIVE, class_now(), a[1], a[2]) as u32;
        }
        u32::from(super::integrator_skips(
            &TABLE,
            &CELLS_LIVE,
            PIECE.now(),
            a[1],
            a[2],
        ))
    }

    /// After a processed integrator call: the move record (skip rule) or
    /// the class accumulators (classes) and, with the census installed,
    /// the census (one walk for all).
    ///
    /// # Safety
    /// As [`int_pre_body`].
    unsafe extern "stdcall" fn int_post_body(this: u32, at: u32) {
        let now = PIECE.now();
        let frozen = PROBE.frozen();
        let bucket = Bucket::counted(BUCKET.load(Ordering::Relaxed));
        let census = frozen && bucket.is_some();
        if frozen && bucket.is_none() {
            CENSUS.outside(0);
        }
        if now.0 == 0 && !census {
            return;
        }
        let a = args::<4>(at);
        // §36.35: what the walk must answer. The census needs every
        // count; outside a two-rate piece only the census uses it.
        let cls = classes();
        let (c, coarse) = if cls {
            let c = class_now();
            // The coarse call is the piece-1 call of a direction that is
            // not at the fine step (`class_of` only reads the class the
            // integrator decision of this call already set).
            let coarse = c.piece == 1
                && c.fine & super::class_of(&TABLE, &CELLS_LIVE, c.frame, a[1], a[2]) == 0;
            (c, coarse)
        } else {
            let none = ClassNow {
                piece: 0,
                frame: 0,
                last: 0,
                fine: 0,
            };
            (none, false)
        };
        // §36.39: the share rule needs every count of every call.
        let need = if census || coarse || (cls && TABLE.share_rule()) {
            Need::All
        } else if cls {
            Need::MovedAndStill
        } else {
            Need::AnyChanged
        };
        let (r, fell_back) = walk(0, &LINKS, this, a[1], a[2], a[3], need);
        if fell_back {
            if now.0 != 0 {
                CELLS_LIVE.add(super::Cell::WalkChecked, 1);
            }
            if census {
                CENSUS.checked(0);
            }
        }
        if now.0 != 0 {
            if cls {
                super::after_integrator_classes(&TABLE, &CELLS_LIVE, c, a[1], a[2], coarse, r);
                if coarse && PIECE.mode() & super::PREPASS_WALK != 0 {
                    // SAFETY: with a fast walk (not the checked path) the
                    // walk just read `[begin, end)` of the game's own
                    // vector raw in the validated window, right after the
                    // callee iterated it (§36.35.2).
                    unsafe {
                        super::note_standing(
                            &crate::memory::live::RawProcess,
                            &TABLE,
                            &super::MARKS,
                            &CELLS_LIVE,
                            c.frame,
                            a[1],
                            a[2],
                            r,
                            !fell_back && walk_is_fast(),
                        );
                    }
                }
            } else {
                super::after_integrator(&TABLE, now, a[1], a[2], r);
            }
        }
        if let (true, Some(b), Some(t)) = (census, bucket, STILL.first()) {
            CENSUS.record(t, 0, b, a[1], a[2], r);
        }
    }

    /// §36.35.8: the cull decision: `1` = skip this call (a later piece, a
    /// link direction not at the fine step in this piece), else `0`. The
    /// direction is found from `vec` (argument 1) by arithmetic on the
    /// links container (the window, or the checked container read with
    /// `SC13_CAR_STEP_WALK=checked` or an invalid window); a `vec` that is
    /// no link direction's vector runs (fail open, counted).
    ///
    /// # Safety
    /// Only called by [`cull_stub`] / [`cull_count_stub`] with the call's
    /// `this` and a pointer to its two stack arguments `(vec, k)`.
    unsafe extern "stdcall" fn cull_body(this: u32, at: u32) -> u32 {
        let now = PIECE.now();
        if now.0 < 2 {
            return 0;
        }
        let a = args::<2>(at);
        let w = crate::substep_probe::live::container(0, &LINKS, this);
        let loc = w.and_then(|w| crate::substep_probe::locate(w, &LINKS, a[0]));
        let class = classes().then(class_now);
        u32::from(super::cull_skips(&TABLE, &CELLS_LIVE, now, class, loc))
    }

    /// The pre-pass decision: `2` = swap `h` to `dt` (a car of a coarse
    /// direction in class mode), else `0`.
    ///
    /// # Safety
    /// Only called by [`prepass_stub`] with the call's `this` and a pointer
    /// to its three stack arguments `(entry, link, dir)` (§36.28 fact 7).
    unsafe extern "stdcall" fn prepass_body(_this: u32, at: u32) -> u32 {
        if !classes() {
            return 0;
        }
        let a = args::<3>(at);
        super::prepass_classes(&TABLE, &CELLS_LIVE, class_now(), a[1], a[2]) as u32
    }

    /// §36.36: the box cars of a box direction's car-following call on
    /// piece 1 (the `Live` walk of its vector, `vec` = argument 1, through
    /// the boxes container window; nothing else is read).
    ///
    /// # Safety
    /// Only called by [`box_follow_stub`] with the call's `this` (checked
    /// to be the frame's vehicle) and a pointer to its four stack
    /// arguments `(vec, box, dir, laneCount)`.
    unsafe extern "stdcall" fn box_cars_body(this: u32, at: u32) {
        let a = args::<4>(at);
        let (r, fell_back) = walk(1, &BOXES, this, a[1], a[2], a[0], Need::Live);
        super::box_cars(&CELLS_LIVE, r, fell_back);
    }

    /// §36.36: the links writer decision with the pre-pass coarse: `0`
    /// fine, `1` left alone, `2` swap (`h = dt`). A call whose `this` is
    /// not the frame's vehicle runs at the fine step (counted in a
    /// two-rate piece).
    ///
    /// # Safety
    /// Only called by [`prepass_parts_stub`] with the call's `this` and a
    /// pointer to its three stack arguments `(entry, link, dir)`.
    unsafe extern "stdcall" fn prepass_parts_body(this: u32, at: u32) -> u32 {
        if !classes() {
            return 0;
        }
        let plan = PIECE.plan();
        if this != FRAME_THIS.load(Ordering::Relaxed) {
            if plan & super::PLAN_ON != 0 {
                CELLS_LIVE.add(super::Cell::OtherThis, 1);
            }
            return 0;
        }
        let a = args::<3>(at);
        super::prepass_classes_parts(&TABLE, &CELLS_LIVE, class_now(), plan, a[1], a[2]) as u32
    }

    /// Start of a class-mode frame (slot-37 stub): the coarse step the
    /// stubs write.
    pub fn set_frame_dt(dt_bits: u32) {
        FRAME_DT.store(dt_bits, Ordering::Relaxed);
    }

    /// §36.36: start of a class-mode frame (slot-37 stub): the frame's
    /// vehicle, the only `this` the part stubs act on.
    pub fn set_frame_this(this: u32) {
        FRAME_THIS.store(this, Ordering::Relaxed);
    }

    /// End of a slot-37 call with two-rate installed (main thread): no
    /// piece is open any more; the cells are taken and folded.
    #[inline(never)]
    pub fn end_frame(car: bool, f: &super::Frame) {
        if f.on {
            PIECE.end();
        } else if car {
            PIECE.reset(&TABLE);
        }
        let c = CELLS_LIVE.take();
        super::STATS.record_frame(car, f, &c);
    }

    /// x86 tests, run from the sequential live test in `runtime`.
    #[cfg(test)]
    pub(crate) mod tests {
        use core::sync::atomic::{AtomicU32, Ordering};

        use super::super::{CELLS_LIVE, Cell, Frame, PIECE, TABLE};
        use super::{ROW_FOLLOW, ROW_INTEGRATE, SITE_ORIG};
        use crate::substep_probe::{WALK, WALK_FAST, WINDOWS};

        #[repr(C)]
        #[derive(Clone, Copy, Debug, Default)]
        struct Probe {
            stub: u32,      // 0
            args: [u32; 4], // 4
            ecx_in: u32,    // 20
            eax_in: u32,    // 24
            eax: u32,       // 28
            ebx: u32,       // 32
            esi: u32,       // 36
            edi: u32,       // 40
            ebp: u32,       // 44
            esp_delta: u32, // 48
        }

        const EBX: u32 = 0x0B0B_0B0B;
        const ESI: u32 = 0x0515_1515;
        const EDI: u32 = 0x0D1D_1D1D;
        const EBP: u32 = 0x0EBE_BEBE;
        static PP: AtomicU32 = AtomicU32::new(0);
        static SP0: AtomicU32 = AtomicU32::new(0);
        static SP1: AtomicU32 = AtomicU32::new(0);

        /// A fake call site of four arguments (`args[0]` nearest the
        /// return address): markers in `ebx/esi/edi/ebp`, `eax = eax_in`,
        /// `ecx = ecx_in`, `call stub`, then the registers and the stack
        /// change recorded.
        #[unsafe(naked)]
        unsafe extern "C" fn probe_call(_p: *mut Probe) {
            core::arch::naked_asm!(
                "push ebp",
                "push ebx",
                "push esi",
                "push edi",
                "mov edx, dword ptr [esp + 20]",
                "mov dword ptr [{pp}], edx",
                "mov dword ptr [{sp0}], esp",
                "push dword ptr [edx + 16]",
                "push dword ptr [edx + 12]",
                "push dword ptr [edx + 8]",
                "push dword ptr [edx + 4]",
                "mov ebx, {ebx}",
                "mov esi, {esi}",
                "mov edi, {edi}",
                "mov ebp, {ebp}",
                "mov ecx, dword ptr [edx + 20]",
                "mov eax, dword ptr [edx + 24]",
                "call dword ptr [edx]",
                "mov dword ptr [{sp1}], esp",
                "mov esp, dword ptr [{sp0}]",
                "mov edx, dword ptr [{pp}]",
                "mov dword ptr [edx + 28], eax",
                "mov dword ptr [edx + 32], ebx",
                "mov dword ptr [edx + 36], esi",
                "mov dword ptr [edx + 40], edi",
                "mov dword ptr [edx + 44], ebp",
                "mov ecx, dword ptr [{sp1}]",
                "sub ecx, dword ptr [{sp0}]",
                "mov dword ptr [edx + 48], ecx",
                "pop edi",
                "pop esi",
                "pop ebx",
                "pop ebp",
                "ret",
                pp = sym PP,
                sp0 = sym SP0,
                sp1 = sym SP1,
                ebx = const EBX,
                esi = const ESI,
                edi = const EDI,
                ebp = const EBP,
            )
        }

        const MARKER: u32 = 0x600D_F00D;
        const EAX_IN: u32 = 0x00EA_A5ED;
        /// Calls per link (0 = A, 1 = B) of the fake car-following and
        /// integrator.
        static FOLLOW: [AtomicU32; 2] = [const { AtomicU32::new(0) }; 2];
        static INTEGRATE: [AtomicU32; 2] = [const { AtomicU32::new(0) }; 2];
        /// Entry of link A's vector that the fake integrator "moves".
        static MOVE_AT: AtomicU32 = AtomicU32::new(0);

        unsafe extern "thiscall" fn fake_follow(
            _t: u32,
            _v: u32,
            link: u32,
            _d: u32,
            _l: u32,
        ) -> u32 {
            if let Some(c) = FOLLOW.get(link as usize) {
                c.fetch_add(1, Ordering::SeqCst);
            }
            MARKER
        }

        unsafe extern "thiscall" fn fake_integrate(
            _t: u32,
            _r: u32,
            link: u32,
            _d: u32,
            _v: u32,
        ) -> u32 {
            if let Some(c) = INTEGRATE.get(link as usize) {
                c.fetch_add(1, Ordering::SeqCst);
            }
            if link == 0 {
                let e = MOVE_AT.load(Ordering::SeqCst) as usize as *mut u32;
                // SAFETY: the test's own entry of link A (`+0`, `+4`).
                unsafe {
                    let p0 = e.read();
                    e.add(1).write(p0.wrapping_add(1));
                }
            }
            MARKER
        }

        /// Fake vehicle: 2 links, dir 0 of each with a vector of entries.
        #[repr(C, align(16))]
        struct World {
            veh: [u32; 0x240 / 4],
            links: [u32; 2 * 0x38 / 4],
            ea: [[u32; 5]; 2],
            eb: [[u32; 5]; 3],
        }

        fn call(stub: u32, this: u32, args: [u32; 4]) -> Probe {
            let mut p = Probe {
                stub,
                args,
                ecx_in: this,
                eax_in: EAX_IN,
                ..Probe::default()
            };
            // SAFETY: `stub` is a two-rate stub with four stack arguments
            // it pops itself; `SITE_ORIG` points at the fakes.
            unsafe { probe_call(&raw mut p) };
            p
        }

        fn counts() -> [u32; 4] {
            [
                FOLLOW[0].load(Ordering::SeqCst),
                INTEGRATE[0].load(Ordering::SeqCst),
                FOLLOW[1].load(Ordering::SeqCst),
                INTEGRATE[1].load(Ordering::SeqCst),
            ]
        }

        /// One piece over both links, as the body would run it: pass A
        /// (car-following of A, then B), pass C (integrator of A, then B),
        /// then the pose commit (`+0 = +4`), which this test does by hand.
        fn piece(w: &mut World, this: u32, fs: u32, is: u32) {
            let links = w.links.as_ptr() as usize as u32;
            let (va_a, va_b) = (links + 0x18, links + 0x38 + 0x18);
            for (link, v) in [(0u32, va_a), (1, va_b)] {
                let p = call(fs, this, [v, link, 0, 2]);
                assert_eq!(p.esp_delta, 0, "follow ret 16 balanced");
                assert_eq!((p.ebx, p.esi, p.edi, p.ebp), (EBX, ESI, EDI, EBP));
                assert!(p.eax == MARKER || p.eax == EAX_IN, "eax: callee's or kept");
            }
            for (link, v) in [(0u32, va_a), (1, va_b)] {
                let p = call(is, this, [0x11, link, 0, v]);
                assert_eq!(p.esp_delta, 0, "integrate ret 16 balanced");
                assert_eq!((p.ebx, p.esi, p.edi, p.ebp), (EBX, ESI, EDI, EBP));
                assert!(p.eax == MARKER || p.eax == EAX_IN);
            }
            // Pose commit: +0 = +4 for every entry.
            for e in w.ea.iter_mut().chain(w.eb.iter_mut()) {
                e[0] = e[1];
            }
        }

        /// A three-piece frame over a moving link A and a still link B,
        /// then a frame in which B gets a hand-in after piece 2.
        pub(crate) fn two_rate_round_trip() {
            let ff: unsafe extern "thiscall" fn(u32, u32, u32, u32, u32) -> u32 = fake_follow;
            let fi: unsafe extern "thiscall" fn(u32, u32, u32, u32, u32) -> u32 = fake_integrate;
            SITE_ORIG[ROW_FOLLOW].store(ff as usize as u32, Ordering::SeqCst);
            SITE_ORIG[ROW_INTEGRATE].store(fi as usize as u32, Ordering::SeqCst);
            let mut w = Box::new(World {
                veh: [0; 0x240 / 4],
                links: [0; 2 * 0x38 / 4],
                ea: [[0; 5]; 2],
                eb: [[0; 5]; 3],
            });
            let links = w.links.as_ptr() as usize as u32;
            w.veh[0x110 / 4] = links;
            w.veh[0x114 / 4] = links + 2 * 0x38;
            let ea = w.ea.as_ptr() as usize as u32;
            let eb = w.eb.as_ptr() as usize as u32;
            // Link A dir 0: two live cars; link B dir 0: two live cars (the
            // third slot is room for the hand-in).
            w.links[0x18 / 4] = ea;
            w.links[0x1c / 4] = ea + 2 * 20;
            w.links[(0x38 + 0x18) / 4] = eb;
            w.links[(0x38 + 0x1c) / 4] = eb + 2 * 20;
            w.ea = [[5, 5, 0, 0, 1], [9, 9, 0, 0, 2]];
            w.eb = [[3, 3, 0, 0, 3], [4, 4, 0, 0, 4], [0, 0, 0, 0, 0]];
            MOVE_AT.store(ea, Ordering::SeqCst);
            let this = w.veh.as_ptr() as usize as u32;
            let fs = super::stub_for(ROW_FOLLOW, false, 0).unwrap();
            let is = super::stub_for(ROW_INTEGRATE, false, 0).unwrap();
            super::super::bind(super::super::MODE_SKIP);
            for c in FOLLOW.iter().chain(&INTEGRATE) {
                c.store(0, Ordering::SeqCst);
            }
            // §36.35: the fast walk; `bind` emptied the windows.
            WALK.store(WALK_FAST, Ordering::SeqCst);
            let _ = WINDOWS[0].take_refreshes();
            // Frame 1, three pieces. Piece 1: everything runs (A 1/1, B
            // 1/1); A's integrator moves entry 0. Piece 2: A moved in piece
            // 1 -> runs (A 2/2); B: record of piece 1, same vector, no move
            // -> skipped (B 1/1). Piece 3: A moved in piece 2 -> runs (A
            // 3/3); B skipped again (B 1/1).
            let mut f = Frame::new(true);
            for _ in 0..3 {
                f.begin_piece(&PIECE, &TABLE, true);
                piece(&mut w, this, fs, is);
            }
            PIECE.end();
            assert_eq!(counts(), [3, 3, 1, 1], "A every piece, B piece 1 only");
            let c = CELLS_LIVE.take();
            // Follow: first 2 (A, B), later processed 2 (A twice), skipped
            // 2 (B twice); integrate: first 2, later 2, skipped 2; live cars
            // on later pieces: 2 pieces x (2 + 2) = 8, in skipped dirs 2 x
            // 2 = 4; activations moved 2.
            assert_eq!(c[Cell::FollowFirst as usize], 2);
            assert_eq!(c[Cell::FollowLater as usize], 2);
            assert_eq!(c[Cell::FollowSkip as usize], 2);
            assert_eq!(c[Cell::IntFirst as usize], 2);
            assert_eq!(c[Cell::IntLater as usize], 2);
            assert_eq!(c[Cell::IntSkip as usize], 2);
            assert_eq!(c[Cell::LiveLater as usize], 8);
            assert_eq!(c[Cell::LiveSkip as usize], 4);
            assert_eq!(c[Cell::ActMoved as usize], 2);
            assert_eq!(c[Cell::ActChanged as usize], 0);
            assert_eq!(c[Cell::WalkChecked as usize], 0, "every walk fast");
            // Frame 2: piece 1 runs all (A 4/4, B 2/2); piece 2: B skipped
            // (B 2/2); then a hand-in into B (end + 20, a live entry) before
            // piece 3: B's vector changed -> runs (B 3/3); A runs every
            // piece (A 6/6).
            let mut f = Frame::new(true);
            f.begin_piece(&PIECE, &TABLE, true);
            piece(&mut w, this, fs, is);
            f.begin_piece(&PIECE, &TABLE, true);
            piece(&mut w, this, fs, is);
            assert_eq!(counts(), [5, 5, 2, 2]);
            w.eb[2] = [7, 7, 0, 0, 5];
            w.links[(0x38 + 0x1c) / 4] = eb + 3 * 20;
            f.begin_piece(&PIECE, &TABLE, true);
            piece(&mut w, this, fs, is);
            PIECE.end();
            assert_eq!(counts(), [6, 6, 3, 3], "the hand-in activates B");
            let c = CELLS_LIVE.take();
            assert_eq!(c[Cell::ActChanged as usize], 1);
            // A disarm before piece 2 of a frame: the rest of the frame
            // processes everything (B 4/4 then 5/5).
            let mut f = Frame::new(true);
            f.begin_piece(&PIECE, &TABLE, true);
            piece(&mut w, this, fs, is);
            f.begin_piece(&PIECE, &TABLE, false);
            piece(&mut w, this, fs, is);
            PIECE.end();
            assert_eq!(counts()[2..], [5, 5], "disarm: B processed");
            let c = CELLS_LIVE.take();
            assert_eq!(c[Cell::WalkChecked as usize], 0);
            // One window refresh for the whole block: no frame begin ran
            // between the frames, the container words never changed (the
            // hand-in moved a vector's `end` inside a record).
            assert_eq!(WINDOWS[0].take_refreshes(), 1);
            super::super::unbind();
            invalid_window_round_trip(fs, is);
            for (slot, row) in SITE_ORIG.iter().zip(&crate::profiles::CAR_SUBSTEP_SITES) {
                slot.store(row.callee_va, Ordering::SeqCst);
            }
            classes_round_trip();
            parts_round_trip();
            prepass_round_trip();
        }

        /// §36.35: frame 1 of [`two_rate_round_trip`] again on a fresh
        /// world whose links container is 2 records and 4 bytes, so the
        /// window is invalid and every walk takes the checked path: the
        /// same calls and cells, plus the fallback counter.
        fn invalid_window_round_trip(fs: u32, is: u32) {
            let mut w = Box::new(World {
                veh: [0; 0x240 / 4],
                links: [0; 2 * 0x38 / 4],
                ea: [[0; 5]; 2],
                eb: [[0; 5]; 3],
            });
            let links = w.links.as_ptr() as usize as u32;
            w.veh[0x110 / 4] = links;
            w.veh[0x114 / 4] = links + 2 * 0x38 + 4;
            let ea = w.ea.as_ptr() as usize as u32;
            let eb = w.eb.as_ptr() as usize as u32;
            w.links[0x18 / 4] = ea;
            w.links[0x1c / 4] = ea + 2 * 20;
            w.links[(0x38 + 0x18) / 4] = eb;
            w.links[(0x38 + 0x1c) / 4] = eb + 2 * 20;
            w.ea = [[5, 5, 0, 0, 1], [9, 9, 0, 0, 2]];
            w.eb = [[3, 3, 0, 0, 3], [4, 4, 0, 0, 4], [0, 0, 0, 0, 0]];
            MOVE_AT.store(ea, Ordering::SeqCst);
            let this = w.veh.as_ptr() as usize as u32;
            super::super::bind(super::super::MODE_SKIP);
            WALK.store(WALK_FAST, Ordering::SeqCst);
            let _ = WINDOWS[0].take_refreshes();
            let _ = CELLS_LIVE.take();
            for c in FOLLOW.iter().chain(&INTEGRATE) {
                c.store(0, Ordering::SeqCst);
            }
            let mut f = Frame::new(true);
            for _ in 0..3 {
                f.begin_piece(&PIECE, &TABLE, true);
                piece(&mut w, this, fs, is);
            }
            PIECE.end();
            // Hand walk: as frame 1 of `two_rate_round_trip` (the checked
            // path sees count = 0x74 / 0x38 = 2, so both links pass the
            // shape check and every count is the fast walk's): A 3/3, B
            // 1/1, the same cells. Walks: car-following walks on every
            // call (2 per piece, 6), the post body after every processed
            // integrator call (A and B in piece 1, A in pieces 2 and 3:
            // 4): 10 checked walks; the window refreshed once and failed.
            assert_eq!(counts(), [3, 3, 1, 1]);
            let c = CELLS_LIVE.take();
            assert_eq!(c[Cell::FollowFirst as usize], 2);
            assert_eq!(c[Cell::FollowLater as usize], 2);
            assert_eq!(c[Cell::FollowSkip as usize], 2);
            assert_eq!(c[Cell::IntFirst as usize], 2);
            assert_eq!(c[Cell::IntLater as usize], 2);
            assert_eq!(c[Cell::IntSkip as usize], 2);
            assert_eq!(c[Cell::LiveLater as usize], 8);
            assert_eq!(c[Cell::LiveSkip as usize], 4);
            assert_eq!(c[Cell::ActMoved as usize], 2);
            assert_eq!(c[Cell::ActChanged as usize], 0);
            assert_eq!(c[Cell::ActRefused as usize], 0);
            assert_eq!(c[Cell::WalkChecked as usize], 10);
            assert_eq!(WINDOWS[0].take_refreshes(), 1);
            super::super::unbind();
        }

        // ------------------------------------------------------------------
        // §36.33.7 classes.

        /// A generic fake call site: `n` arguments (`args[0]` nearest the
        /// return address), markers in `ebx/esi/edi/ebp`, `ecx = this`.
        #[repr(C)]
        #[derive(Clone, Copy, Debug, Default)]
        struct ProbeN {
            stub: u32,      // 0
            nargs: u32,     // 4
            args: [u32; 4], // 8
            ecx_in: u32,    // 24
            eax: u32,       // 28
            ebx: u32,       // 32
            esi: u32,       // 36
            edi: u32,       // 40
            ebp: u32,       // 44
            esp_delta: u32, // 48
        }

        #[unsafe(naked)]
        unsafe extern "C" fn probe_n(_p: *mut ProbeN) {
            core::arch::naked_asm!(
                "push ebp",
                "push ebx",
                "push esi",
                "push edi",
                "mov edx, dword ptr [esp + 20]",
                "mov dword ptr [{pp}], edx",
                "mov dword ptr [{sp0}], esp",
                "mov ecx, dword ptr [edx + 4]",
                "2:",
                "test ecx, ecx",
                "jz 3f",
                "push dword ptr [edx + ecx*4 + 4]",
                "dec ecx",
                "jmp 2b",
                "3:",
                "mov ebx, {ebx}",
                "mov esi, {esi}",
                "mov edi, {edi}",
                "mov ebp, {ebp}",
                "mov ecx, dword ptr [edx + 24]",
                // §36.35.8: `eax` in = the `eax` field (0 unless a test
                // sets it), overwritten with `eax` out below.
                "mov eax, dword ptr [edx + 28]",
                "call dword ptr [edx]",
                "mov dword ptr [{sp1}], esp",
                "mov esp, dword ptr [{sp0}]",
                "mov edx, dword ptr [{pp}]",
                "mov dword ptr [edx + 28], eax",
                "mov dword ptr [edx + 32], ebx",
                "mov dword ptr [edx + 36], esi",
                "mov dword ptr [edx + 40], edi",
                "mov dword ptr [edx + 44], ebp",
                "mov ecx, dword ptr [{sp1}]",
                "sub ecx, dword ptr [{sp0}]",
                "mov dword ptr [edx + 48], ecx",
                "pop edi",
                "pop esi",
                "pop ebx",
                "pop ebp",
                "ret",
                pp = sym PP,
                sp0 = sym SP0,
                sp1 = sym SP1,
                ebx = const EBX,
                esi = const ESI,
                edi = const EDI,
                ebp = const EBP,
            )
        }

        fn call_n(stub: u32, this: u32, args: &[u32]) -> ProbeN {
            call_n_eax(stub, this, args, 0)
        }

        /// [`call_n`] with `eax` = `eax_in` at the call.
        fn call_n_eax(stub: u32, this: u32, args: &[u32], eax_in: u32) -> ProbeN {
            let mut p = ProbeN {
                stub,
                nargs: args.len() as u32,
                ecx_in: this,
                eax: eax_in,
                ..ProbeN::default()
            };
            p.args[..args.len()].copy_from_slice(args);
            // SAFETY: `stub` is a two-rate stub with `args.len()` stack
            // arguments it pops itself.
            unsafe { probe_n(&raw mut p) };
            assert_eq!(p.esp_delta, 0, "balanced");
            assert_eq!((p.ebx, p.esi, p.edi, p.ebp), (EBX, ESI, EDI, EBP));
            p
        }

        const H_P: f32 = 0.02;
        const DT: f32 = 0.06;
        /// Per link (0, 1, 2): calls that saw `h_p` and calls that saw
        /// `dt` in `[veh + 0x29c]`; follow, integrate, writer.
        static F_HP: [AtomicU32; 3] = [const { AtomicU32::new(0) }; 3];
        static F_DT: [AtomicU32; 3] = [const { AtomicU32::new(0) }; 3];
        static I_HP: [AtomicU32; 3] = [const { AtomicU32::new(0) }; 3];
        static I_DT: [AtomicU32; 3] = [const { AtomicU32::new(0) }; 3];
        static W_HP: [AtomicU32; 3] = [const { AtomicU32::new(0) }; 3];
        static W_DT: [AtomicU32; 3] = [const { AtomicU32::new(0) }; 3];
        /// The entries of links 0, 1 (`+0`, `+4`; two entries each).
        static ENTRIES: [AtomicU32; 2] = [const { AtomicU32::new(0) }; 2];

        fn seen_h(this: u32, link: u32, hp: &[AtomicU32; 3], dt: &[AtomicU32; 3]) {
            // SAFETY: `this` is the test's fake vehicle (`+0x29c` inside).
            let h = unsafe { ((this + 0x29c) as usize as *const u32).read() };
            let cell = if h == H_P.to_bits() {
                hp.get(link as usize)
            } else if h == DT.to_bits() {
                dt.get(link as usize)
            } else {
                None
            };
            if let Some(c) = cell {
                c.fetch_add(1, Ordering::SeqCst);
            }
        }

        unsafe extern "thiscall" fn c_follow(t: u32, _v: u32, link: u32, _d: u32, _l: u32) -> u32 {
            seen_h(t, link, &F_HP, &F_DT);
            MARKER
        }

        /// Link 0 (queue): entry 0 moves, entry 1 does not; link 1 (flow):
        /// both move; link 2 (still): nothing moves.
        unsafe extern "thiscall" fn c_integrate(
            t: u32,
            _r: u32,
            link: u32,
            _d: u32,
            _v: u32,
        ) -> u32 {
            seen_h(t, link, &I_HP, &I_DT);
            let moves: &[usize] = match link {
                0 => &[0],
                1 => &[0, 1],
                _ => &[],
            };
            if let Some(e) = ENTRIES.get(link as usize) {
                let e = e.load(Ordering::SeqCst) as usize as *mut [u32; 5];
                for &i in moves {
                    // SAFETY: the test's own entries of this link.
                    unsafe {
                        let p = e.add(i);
                        (*p)[1] = (*p)[0].wrapping_add(1);
                    }
                }
            }
            MARKER
        }

        unsafe extern "thiscall" fn c_writer(t: u32, _e: u32, link: u32, _d: u32) -> u32 {
            seen_h(t, link, &W_HP, &W_DT);
            MARKER
        }

        /// §36.35.8: cull calls per link (0, 1, 2) that reached the fake
        /// `0x89daa0`, found from `vec` and the links base.
        static CULL: [AtomicU32; 3] = [const { AtomicU32::new(0) }; 3];
        static CULL_LINKS: AtomicU32 = AtomicU32::new(0);
        /// What the fake cull returns: one car delivered.
        const CULL_RET: u32 = 1;

        unsafe extern "thiscall" fn c_cull(_t: u32, vec: u32, _k: u32) -> u32 {
            let off = vec.wrapping_sub(CULL_LINKS.load(Ordering::SeqCst) + 0x18);
            if let Some(c) = CULL.get((off / 0x38) as usize) {
                c.fetch_add(1, Ordering::SeqCst);
            }
            CULL_RET
        }

        #[repr(C, align(16))]
        struct CWorld {
            veh: [u32; 0x300 / 4],
            links: [u32; 3 * 0x38 / 4],
            e: [[[u32; 5]; 2]; 3],
        }

        /// Three directions (links 0, 1, 2, dir 0) of the classes queue,
        /// flow and still, the list `queue`, two frames of three pieces.
        fn classes_round_trip() {
            use super::super::{CLASS_QUEUE, Frame};
            let f: unsafe extern "thiscall" fn(u32, u32, u32, u32, u32) -> u32 = c_follow;
            let i: unsafe extern "thiscall" fn(u32, u32, u32, u32, u32) -> u32 = c_integrate;
            let w: unsafe extern "thiscall" fn(u32, u32, u32, u32) -> u32 = c_writer;
            let cf: unsafe extern "thiscall" fn(u32, u32, u32) -> u32 = c_cull;
            SITE_ORIG[ROW_FOLLOW].store(f as usize as u32, Ordering::SeqCst);
            SITE_ORIG[ROW_INTEGRATE].store(i as usize as u32, Ordering::SeqCst);
            SITE_ORIG[super::ROW_CULL].store(cf as usize as u32, Ordering::SeqCst);
            super::PREPASS_ORIG.store(w as usize as u32, Ordering::SeqCst);
            let mut cw = Box::new(CWorld {
                veh: [0; 0x300 / 4],
                links: [0; 3 * 0x38 / 4],
                e: [[[0; 5]; 2]; 3],
            });
            let links = cw.links.as_ptr() as usize as u32;
            cw.veh[0x110 / 4] = links;
            cw.veh[0x114 / 4] = links + 3 * 0x38;
            CULL_LINKS.store(links, Ordering::SeqCst);
            for c in &CULL {
                c.store(0, Ordering::SeqCst);
            }
            for l in 0..3usize {
                let e = cw.e[l].as_ptr() as usize as u32;
                cw.links[(l * 0x38 + 0x18) / 4] = e;
                cw.links[(l * 0x38 + 0x1c) / 4] = e + 2 * 20;
                cw.e[l] = [[5, 5, 0, 0, 1], [9, 9, 0, 0, 2]];
            }
            ENTRIES[0].store(cw.e[0].as_ptr() as usize as u32, Ordering::SeqCst);
            ENTRIES[1].store(cw.e[1].as_ptr() as usize as u32, Ordering::SeqCst);
            let this = cw.veh.as_ptr() as usize as u32;
            for c in F_HP
                .iter()
                .chain(&F_DT)
                .chain(&I_HP)
                .chain(&I_DT)
                .chain(&W_HP)
                .chain(&W_DT)
            {
                c.store(0, Ordering::SeqCst);
            }
            super::super::bind(CLASS_QUEUE);
            super::set_frame_dt(DT.to_bits());
            let fs = super::stub_for(ROW_FOLLOW, false, 0).unwrap();
            let is = super::stub_for(ROW_INTEGRATE, false, 0).unwrap();
            let ps = super::prepass_stub_addr();
            let h_at = (0x29c / 4) as usize;
            // §36.35.8: the cull cells and the counter cells, zeroed.
            WALK.store(WALK_FAST, Ordering::SeqCst);
            let _ = CELLS_LIVE.take();
            let _ = crate::substep_skip::take_cells(None);
            let run_frame = |cw: &mut CWorld, cs: u32| {
                let mut fr = Frame {
                    on: true,
                    mode: CLASS_QUEUE,
                    dt_bits: DT.to_bits(),
                    k: 3,
                    ..Frame::OFF
                };
                for _ in 0..3 {
                    fr.begin_piece(&PIECE, &TABLE, true);
                    // The slot-37 stub writes the piece's h.
                    cw.veh[h_at] = H_P.to_bits();
                    let links = cw.links.as_ptr() as usize as u32;
                    for l in 0..3u32 {
                        // Pre-pass: one car per link.
                        let p = call_n(ps, this, &[0xE0, l, 0]);
                        assert_eq!(p.eax, MARKER);
                        assert_eq!(cw.veh[h_at], H_P.to_bits(), "h back after the writer");
                    }
                    for l in 0..3u32 {
                        let v = links + l * 0x38 + 0x18;
                        let _ = call_n(fs, this, &[v, l, 0, 2]);
                        assert_eq!(cw.veh[h_at], H_P.to_bits(), "h back after follow");
                    }
                    for l in 0..3u32 {
                        let v = links + l * 0x38 + 0x18;
                        let _ = call_n(is, this, &[0x11, l, 0, v]);
                        assert_eq!(cw.veh[h_at], H_P.to_bits(), "h back after integrate");
                    }
                    // Pass E: the cull of every direction (#19, `(vec, k)`);
                    // a call that runs returns the fake's 1, a skipped one
                    // keeps the caller's `eax`.
                    for l in 0..3u32 {
                        let v = links + l * 0x38 + 0x18;
                        let before = CULL[l as usize].load(Ordering::SeqCst);
                        let p = call_n_eax(cs, this, &[v, 2], 0x00EA_A5ED);
                        let ran = CULL[l as usize].load(Ordering::SeqCst) != before;
                        assert_eq!(p.eax, if ran { CULL_RET } else { 0x00EA_A5ED });
                    }
                    // Pose commit.
                    for e in cw.e.iter_mut().flatten() {
                        e[0] = e[1];
                    }
                }
                PIECE.end();
            };
            let load = |a: &[AtomicU32; 3]| a.each_ref().map(|c| c.load(Ordering::SeqCst));
            let cs = super::stub_for(super::ROW_CULL, false, 0).unwrap();
            // Frame 1: no record, every direction queue, fine: 3 calls each
            // with h_p at every site; no dt.
            run_frame(&mut cw, cs);
            assert_eq!(load(&F_HP), [3, 3, 3]);
            assert_eq!(load(&I_HP), [3, 3, 3]);
            assert_eq!(load(&W_HP), [3, 3, 3]);
            assert_eq!(load(&F_DT), [0, 0, 0]);
            // Frame 2: link 0 queue (entry 0 moved, entry 1 not) fine: 3
            // more with h_p (6); link 1 flow and link 2 still coarse: one
            // car-following and one integrator call each, with dt (1), none
            // more with h_p (3); their writer calls see dt on all 3 pieces.
            run_frame(&mut cw, cs);
            assert_eq!(load(&F_HP), [6, 3, 3]);
            assert_eq!(load(&F_DT), [0, 1, 1]);
            assert_eq!(load(&I_HP), [6, 3, 3]);
            assert_eq!(load(&I_DT), [0, 1, 1]);
            assert_eq!(load(&W_HP), [6, 3, 3]);
            assert_eq!(load(&W_DT), [0, 3, 3]);
            // §36.35.8, hand walk of the cull. Frame 1: every direction is
            // fine (queue, no record): 3 cull calls each; the later pieces
            // count run 2 × 3 = 6. Frame 2: link 0 (queue) fine: 3 calls (6
            // in all), run 2 more; links 1 (flow) and 2 (still) coarse: the
            // piece-1 call only (4 in all), skipped on pieces 2 and 3: 4.
            assert_eq!(load(&CULL), [6, 4, 4], "fine 3 + 3, coarse 3 + 1");
            let c = CELLS_LIVE.take();
            assert_eq!(c[Cell::CullRun as usize], 8);
            assert_eq!(c[Cell::CullSkip as usize], 4);
            assert_eq!(c[Cell::CullUnmatched as usize], 0);
            assert_eq!(c[Cell::WalkChecked as usize], 0);
            // Frame 3 with the cull counter's stub. Classes from frame 2:
            // link 0 queue (entry 0 moved, entry 1 not), link 1 flow (its
            // one coarse call moved both entries), link 2 still: the same
            // as frame 2. Calls made and counted: link 0 3, links 1 and 2
            // one each = 5, each delivering 1 car (delivering 5, cars 5,
            // odd 0); skipped and counted apart: 2 + 2 = 4.
            let ccs = super::stub_for(super::ROW_CULL, true, 0).unwrap();
            run_frame(&mut cw, ccs);
            assert_eq!(load(&CULL), [9, 5, 5]);
            let k = crate::substep_skip::take_cells(None);
            assert_eq!(k.cull[0], [5, 5, 5, 0]);
            assert_eq!(k.cull[1], [0, 0, 0, 0]);
            assert_eq!(k.cull_skipped, 4);
            let c = CELLS_LIVE.take();
            assert_eq!(c[Cell::CullRun as usize], 2);
            assert_eq!(c[Cell::CullSkip as usize], 4);
            super::super::unbind();
            super::PREPASS_ORIG.store(0x0072_E2C0, Ordering::SeqCst);
            for (slot, row) in SITE_ORIG.iter().zip(&crate::profiles::CAR_SUBSTEP_SITES) {
                slot.store(row.callee_va, Ordering::SeqCst);
            }
        }

        // ------------------------------------------------------------------
        // §36.36 the parts.

        /// Site indices of [`PS_HP`] / [`PS_DT`].
        const S_BF: usize = 0;
        const S_BI: usize = 1;
        const S_LOT: usize = 2;
        const S_PRE: usize = 3;
        const S_BW: usize = 4;
        const S_LW: usize = 5;
        const S_LF: usize = 6;
        const S_LI: usize = 7;
        /// Per site: fake calls that saw `h_p` / `dt` in `[veh + 0x29c]`.
        static PS_HP: [AtomicU32; 8] = [const { AtomicU32::new(0) }; 8];
        static PS_DT: [AtomicU32; 8] = [const { AtomicU32::new(0) }; 8];
        /// The fake pre-pass ran in this piece (the writers are inside it).
        static PRE_RAN: AtomicU32 = AtomicU32::new(0);
        /// The first argument the box writer is called with (the link
        /// writer gets another entry), so one fake serves both sites.
        const BOX_ENTRY: u32 = 0xB0;

        fn seen_at(this: u32, i: usize) {
            // SAFETY: `this` is one of the test's fake vehicles.
            let h = unsafe { ((this + 0x29c) as usize as *const u32).read() };
            let cell = if h == H_P.to_bits() {
                PS_HP.get(i)
            } else if h == DT.to_bits() {
                PS_DT.get(i)
            } else {
                None
            };
            if let Some(c) = cell {
                c.fetch_add(1, Ordering::SeqCst);
            }
        }

        unsafe extern "thiscall" fn p_follow(t: u32, _v: u32, _l: u32, _d: u32, _n: u32) -> u32 {
            seen_at(t, S_LF);
            MARKER
        }
        unsafe extern "thiscall" fn p_integrate(t: u32, _r: u32, _l: u32, _d: u32, _v: u32) -> u32 {
            seen_at(t, S_LI);
            MARKER
        }
        unsafe extern "thiscall" fn p_box_follow(
            t: u32,
            _v: u32,
            _b: u32,
            _d: u32,
            _n: u32,
        ) -> u32 {
            seen_at(t, S_BF);
            MARKER
        }
        unsafe extern "thiscall" fn p_box_integrate(
            t: u32,
            _r: u32,
            _b: u32,
            _d: u32,
            _v: u32,
        ) -> u32 {
            seen_at(t, S_BI);
            MARKER
        }
        unsafe extern "thiscall" fn p_lot(t: u32, _v: u32, _e: u32) -> u32 {
            seen_at(t, S_LOT);
            MARKER
        }
        unsafe extern "thiscall" fn p_prepass(t: u32) -> u32 {
            seen_at(t, S_PRE);
            PRE_RAN.store(1, Ordering::SeqCst);
            MARKER
        }
        unsafe extern "thiscall" fn p_writer(t: u32, e: u32, _i: u32, _d: u32) -> u32 {
            seen_at(t, if e == BOX_ENTRY { S_BW } else { S_LW });
            MARKER
        }

        /// A fake vehicle with one link (dir 0: two still cars) and one
        /// box (dir 0: two still cars), and a second object for the
        /// another-`this` case.
        #[repr(C, align(16))]
        struct PWorld {
            veh: [u32; 0x300 / 4],
            other: [u32; 0x300 / 4],
            links: [u32; 0x38 / 4],
            boxes: [u32; 0x40 / 4],
            le: [[u32; 5]; 2],
            be: [[u32; 5]; 2],
        }

        fn ps_load(a: &[AtomicU32; 8]) -> [u32; 8] {
            a.each_ref().map(|c| c.load(Ordering::SeqCst))
        }

        /// One frame of 3 pieces of `mode` in the body's order: the
        /// pre-pass #6 (inside it, if it ran, the box writer and the link
        /// writer), car-following #7 and #8, the lot call #14, the
        /// integrators #12 and #13. `bw`: the box writer stub, or `None`
        /// when `0x735e29` is not redirected (the fake is called
        /// directly). `other_at`: the piece in which the lot call is made
        /// once more with another object as `this`. Every call: balanced,
        /// `ebx/esi/edi/ebp` kept, `[veh+0x29c]` = `h_p` after it; a call
        /// that ran returns the fake's `MARKER`, a skipped one the
        /// caller's `eax`.
        fn parts_frame(w: &mut PWorld, mode: u32, bw: Option<u32>, other_at: u32) {
            let this = w.veh.as_ptr() as usize as u32;
            let other = w.other.as_ptr() as usize as u32;
            let vlink = w.links.as_ptr() as usize as u32 + 0x18;
            let vbox = w.boxes.as_ptr() as usize as u32;
            let h_at = 0x29c / 4;
            let pre = super::stub_for(super::ROW_PREPASS, false, mode).unwrap();
            let fs = super::stub_for(ROW_FOLLOW, false, mode).unwrap();
            let is = super::stub_for(ROW_INTEGRATE, false, mode).unwrap();
            let bfs = super::stub_for(super::ROW_BOX_FOLLOW, false, mode).unwrap();
            let bis = super::stub_for(super::ROW_BOX_INTEGRATE, false, mode).unwrap();
            let lot = super::stub_for(super::ROW_LOT_DRIVE, false, mode).unwrap();
            let lw = super::prepass_links_stub_addr(mode);
            let pw: unsafe extern "thiscall" fn(u32, u32, u32, u32) -> u32 = p_writer;
            let bw = bw.unwrap_or(pw as usize as u32);
            let mut fr = Frame {
                on: true,
                mode,
                dt_bits: DT.to_bits(),
                k: 3,
                ..Frame::OFF
            };
            let check = |w: &PWorld, p: &ProbeN, ran: bool| {
                assert_eq!(w.veh[h_at], H_P.to_bits(), "h_p back after the call");
                assert_eq!(p.eax, if ran { MARKER } else { EAX_IN });
            };
            for piece in 1..=3u32 {
                fr.begin_piece(&PIECE, &TABLE, true);
                w.veh[h_at] = H_P.to_bits();
                w.other[h_at] = H_P.to_bits();
                PRE_RAN.store(0, Ordering::SeqCst);
                let p = call_n_eax(pre, this, &[], EAX_IN);
                let ran = PRE_RAN.load(Ordering::SeqCst) != 0;
                check(w, &p, ran);
                if ran {
                    let before =
                        PS_HP[S_BW].load(Ordering::SeqCst) + PS_DT[S_BW].load(Ordering::SeqCst);
                    let p = call_n_eax(bw, this, &[BOX_ENTRY, 0, 0], EAX_IN);
                    let after =
                        PS_HP[S_BW].load(Ordering::SeqCst) + PS_DT[S_BW].load(Ordering::SeqCst);
                    check(w, &p, after != before);
                    let before =
                        PS_HP[S_LW].load(Ordering::SeqCst) + PS_DT[S_LW].load(Ordering::SeqCst);
                    let p = call_n_eax(lw, this, &[0xE0, 0, 0], EAX_IN);
                    let after =
                        PS_HP[S_LW].load(Ordering::SeqCst) + PS_DT[S_LW].load(Ordering::SeqCst);
                    check(w, &p, after != before);
                }
                for (stub, args, site) in [
                    (fs, [vlink, 0, 0, 2], S_LF),
                    (bfs, [vbox, 0, 0, 2], S_BF),
                    (lot, [0x40, 1, 0, 0], S_LOT),
                    (is, [0x11, 0, 0, vlink], S_LI),
                    (bis, [0x22, 0, 0, vbox], S_BI),
                ] {
                    let n = if site == S_LOT { 2 } else { 4 };
                    let before =
                        PS_HP[site].load(Ordering::SeqCst) + PS_DT[site].load(Ordering::SeqCst);
                    let p = call_n_eax(stub, this, &args[..n], EAX_IN);
                    let after =
                        PS_HP[site].load(Ordering::SeqCst) + PS_DT[site].load(Ordering::SeqCst);
                    check(w, &p, after != before);
                }
                if piece == other_at {
                    let p = call_n_eax(lot, other, &[0x40, 1], EAX_IN);
                    assert_eq!(p.eax, MARKER, "another this runs");
                    assert_eq!(w.other[h_at], H_P.to_bits());
                }
            }
            PIECE.end();
        }

        /// §36.36: a three-piece frame with one box direction, one lot call,
        /// the pre-pass and one (coarse) link direction under `none` with
        /// every part coarse, then the same frame with the boxes fine.
        fn parts_round_trip() {
            use super::super::{
                COARSE_BOXES, COARSE_LOTS, COARSE_PARTS, COARSE_PREPASS, MODE_NONE, PARTS_FORM,
            };
            let f: unsafe extern "thiscall" fn(u32, u32, u32, u32, u32) -> u32 = p_follow;
            let i: unsafe extern "thiscall" fn(u32, u32, u32, u32, u32) -> u32 = p_integrate;
            let bf: unsafe extern "thiscall" fn(u32, u32, u32, u32, u32) -> u32 = p_box_follow;
            let bi: unsafe extern "thiscall" fn(u32, u32, u32, u32, u32) -> u32 = p_box_integrate;
            let lo: unsafe extern "thiscall" fn(u32, u32, u32) -> u32 = p_lot;
            let pr: unsafe extern "thiscall" fn(u32) -> u32 = p_prepass;
            let wr: unsafe extern "thiscall" fn(u32, u32, u32, u32) -> u32 = p_writer;
            SITE_ORIG[ROW_FOLLOW].store(f as usize as u32, Ordering::SeqCst);
            SITE_ORIG[ROW_INTEGRATE].store(i as usize as u32, Ordering::SeqCst);
            SITE_ORIG[super::ROW_BOX_FOLLOW].store(bf as usize as u32, Ordering::SeqCst);
            SITE_ORIG[super::ROW_LOT_DRIVE].store(lo as usize as u32, Ordering::SeqCst);
            SITE_ORIG[super::ROW_PREPASS].store(pr as usize as u32, Ordering::SeqCst);
            super::BOX_INT_TARGET.store(bi as usize as u32, Ordering::SeqCst);
            super::PREPASS_ORIG.store(wr as usize as u32, Ordering::SeqCst);
            let mut w = Box::new(PWorld {
                veh: [0; 0x300 / 4],
                other: [0; 0x300 / 4],
                links: [0; 0x38 / 4],
                boxes: [0; 0x40 / 4],
                le: [[5, 5, 0, 0, 1], [9, 9, 0, 0, 2]],
                be: [[3, 3, 0, 0, 7], [4, 4, 0, 0, 8]],
            });
            let links = w.links.as_ptr() as usize as u32;
            let boxes = w.boxes.as_ptr() as usize as u32;
            let le = w.le.as_ptr() as usize as u32;
            let be = w.be.as_ptr() as usize as u32;
            w.veh[0x110 / 4] = links;
            w.veh[0x114 / 4] = links + 0x38;
            w.veh[0x22c / 4] = boxes;
            w.veh[0x230 / 4] = boxes + 0x40;
            w.links[0x18 / 4] = le;
            w.links[0x1c / 4] = le + 2 * 20;
            w.boxes[0] = be;
            w.boxes[1] = be + 2 * 20;
            let this = w.veh.as_ptr() as usize as u32;
            let reset = || {
                for c in PS_HP.iter().chain(&PS_DT) {
                    c.store(0, Ordering::SeqCst);
                }
                let _ = CELLS_LIVE.take();
            };

            // Block 1: `none`, PARTS empty. `bind` resets the table: the
            // link direction has no record, so it is `queue`, and coarse
            // (no class is fine). Hand walk, pieces 1, 2, 3:
            // - pre-pass #6: piece 1 runs (h_p); pieces 2, 3: every part is
            //   coarse, the call returns at once: h_p 1, skipped 2.
            // - box writer (box_writer_stub): piece 1 swap: dt 1; pieces 2,
            //   3: not called (the pre-pass did not run).
            // - link writer (prepass_parts_stub): piece 1 swap: dt 1.
            // - link #7 / #12, box #8 / #13, lot #14: piece 1 once with
            //   dt; pieces 2, 3 return at once: dt 1 each, h_p 0.
            // - the box cars: 2 (piece-1 walk of the box vector).
            // - piece 2: the lot call once more with another `this`: runs
            //   at the fine step (h_p 1 at the lot), other this 1.
            let all = MODE_NONE | PARTS_FORM | COARSE_PARTS;
            super::super::bind(all);
            super::set_frame_dt(DT.to_bits());
            super::set_frame_this(this);
            WALK.store(WALK_FAST, Ordering::SeqCst);
            reset();
            parts_frame(&mut w, all, Some(super::box_writer_stub_addr()), 2);
            let (hp, dt) = (ps_load(&PS_HP), ps_load(&PS_DT));
            // Index:  BF BI LOT PRE BW LW LF LI
            assert_eq!(hp, [0, 0, 1, 1, 0, 0, 0, 0], "h_p");
            assert_eq!(dt, [1, 1, 1, 0, 1, 1, 1, 1], "dt");
            let c = CELLS_LIVE.take();
            let g = |x: Cell| c[x as usize];
            assert_eq!(
                (
                    g(Cell::BoxFollowCoarse),
                    g(Cell::BoxFollowSkip),
                    g(Cell::BoxFollowFine)
                ),
                (1, 2, 0)
            );
            assert_eq!(
                (
                    g(Cell::BoxIntCoarse),
                    g(Cell::BoxIntSkip),
                    g(Cell::BoxIntFine)
                ),
                (1, 2, 0)
            );
            assert_eq!(
                (g(Cell::LotCoarse), g(Cell::LotSkip), g(Cell::LotFine)),
                (1, 2, 0)
            );
            assert_eq!((g(Cell::PrepassRun), g(Cell::PrepassSkip)), (0, 2));
            assert_eq!((g(Cell::BoxSwaps), g(Cell::Swaps)), (1, 1));
            assert_eq!((g(Cell::WriterLeftLinks), g(Cell::WriterLeftBoxes)), (0, 0));
            assert_eq!((g(Cell::BoxCars), g(Cell::BoxWalkRefused)), (2, 0));
            assert_eq!(g(Cell::OtherThis), 1);
            assert_eq!((g(Cell::FollowCoarse), g(Cell::FollowSkip)), (1, 2));
            assert_eq!((g(Cell::IntCoarse), g(Cell::IntSkip)), (1, 2));
            assert_eq!(g(Cell::WalkChecked), 0);
            super::super::unbind();

            // Block 2: `none`, PARTS=boxes (the pre-pass and the lots
            // coarse); `0x735e29` is not redirected (the fake writer is
            // called directly). Fresh table: the link is coarse again.
            // Hand walk, pieces 1, 2, 3:
            // - pre-pass #6: runs on every piece (the boxes are fine):
            //   h_p 3; run on later pieces 2.
            // - box writer (direct): h_p 3.
            // - link writer (prepass_parts_stub): piece 1 swap (dt 1);
            //   pieces 2, 3 left alone (2).
            // - box #8 / #13: every piece with h_p: 3 each (fine 3 + 3).
            // - lot #14: piece 1 with dt, then skipped: dt 1 (skipped 2).
            // - link #7 / #12: dt 1 each.
            // - the box cars: 2.
            let boxes_fine = MODE_NONE | PARTS_FORM | COARSE_PREPASS | COARSE_LOTS;
            assert_eq!(boxes_fine & COARSE_BOXES, 0);
            super::super::bind(boxes_fine);
            super::set_frame_dt(DT.to_bits());
            super::set_frame_this(this);
            WALK.store(WALK_FAST, Ordering::SeqCst);
            reset();
            parts_frame(&mut w, boxes_fine, None, 0);
            let (hp, dt) = (ps_load(&PS_HP), ps_load(&PS_DT));
            // Index:  BF BI LOT PRE BW LW LF LI
            assert_eq!(hp, [3, 3, 0, 3, 3, 0, 0, 0], "h_p");
            assert_eq!(dt, [0, 0, 1, 0, 0, 1, 1, 1], "dt");
            let c = CELLS_LIVE.take();
            let g = |x: Cell| c[x as usize];
            assert_eq!(
                (
                    g(Cell::BoxFollowFine),
                    g(Cell::BoxFollowCoarse),
                    g(Cell::BoxFollowSkip)
                ),
                (3, 0, 0)
            );
            assert_eq!(
                (
                    g(Cell::BoxIntFine),
                    g(Cell::BoxIntCoarse),
                    g(Cell::BoxIntSkip)
                ),
                (3, 0, 0)
            );
            assert_eq!(
                (g(Cell::LotCoarse), g(Cell::LotSkip), g(Cell::LotFine)),
                (1, 2, 0)
            );
            assert_eq!((g(Cell::PrepassRun), g(Cell::PrepassSkip)), (2, 0));
            assert_eq!((g(Cell::Swaps), g(Cell::WriterLeftLinks)), (1, 2));
            assert_eq!((g(Cell::BoxSwaps), g(Cell::WriterLeftBoxes)), (0, 0));
            assert_eq!(g(Cell::BoxCars), 2);
            assert_eq!(g(Cell::OtherThis), 0);
            assert_eq!(g(Cell::WalkChecked), 0);
            super::super::unbind();

            // Put back what this block changed.
            super::set_frame_this(0);
            super::BOX_INT_TARGET.store(0, Ordering::SeqCst);
            super::PREPASS_ORIG.store(0x0072_E2C0, Ordering::SeqCst);
            for (slot, row) in SITE_ORIG.iter().zip(&crate::profiles::CAR_SUBSTEP_SITES) {
                slot.store(row.callee_va, Ordering::SeqCst);
            }
        }

        // ------------------------------------------------------------------
        // §36.39 the pre-pass by class.

        /// Walk calls per car slot (A, B, C, D, E) and lane-pass calls per
        /// link; the last `this` the fakes saw.
        static PR_WALK: [AtomicU32; 5] = [const { AtomicU32::new(0) }; 5];
        static PR_LANE: [AtomicU32; 2] = [const { AtomicU32::new(0) }; 2];
        static PR_THIS: AtomicU32 = AtomicU32::new(0);
        /// The entries `+0` / `+4` the fake integrator moves: B (link 0)
        /// and E (link 1).
        static PR_MOVE: [AtomicU32; 2] = [const { AtomicU32::new(0) }; 2];

        unsafe extern "thiscall" fn pr_follow(t: u32, _v: u32, _l: u32, _d: u32, _n: u32) -> u32 {
            PR_THIS.store(t, Ordering::SeqCst);
            MARKER
        }
        unsafe extern "thiscall" fn pr_integrate(
            t: u32,
            _r: u32,
            link: u32,
            _d: u32,
            _v: u32,
        ) -> u32 {
            PR_THIS.store(t, Ordering::SeqCst);
            if let Some(m) = PR_MOVE.get(link as usize) {
                let e = m.load(Ordering::SeqCst) as usize as *mut u32;
                // SAFETY: the test's own entry (`+0`, `+4`).
                unsafe { e.add(1).write(e.read().wrapping_add(1)) };
            }
            MARKER
        }
        unsafe extern "thiscall" fn pr_walk(t: u32, entry: u32, _l: u32, _d: u32) -> u32 {
            PR_THIS.store(t, Ordering::SeqCst);
            // SAFETY: the test's own entry.
            let tid = unsafe { ((entry + 16) as usize as *const u32).read() };
            let slot = match tid {
                1 => 0,
                2 => 1,
                20_000 => 2,
                3 => 3,
                _ => 4,
            };
            PR_WALK[slot].fetch_add(1, Ordering::SeqCst);
            MARKER
        }
        unsafe extern "thiscall" fn pr_lane(t: u32, _h: u32, link: u32, _d: u32, _n: u32) -> u32 {
            PR_THIS.store(t, Ordering::SeqCst);
            if let Some(c) = PR_LANE.get(link as usize) {
                c.fetch_add(1, Ordering::SeqCst);
            }
            MARKER
        }

        /// A fake vehicle with two links (dir 0 each): link 0 holds A
        /// (car 1), B (car 2), C (car 20,000, beyond the marks) and room
        /// for D (car 3, handed in on piece 1 of the first frame after the
        /// car-following calls); link 1 holds E (car 4).
        #[repr(C, align(16))]
        struct PrWorld {
            veh: [u32; 0x300 / 4],
            other: [u32; 0x300 / 4],
            links: [u32; 2 * 0x38 / 4],
            e0: [[u32; 5]; 4],
            e1: [[u32; 5]; 1],
        }

        fn pr_load<const N: usize>(a: &[AtomicU32; N]) -> [u32; N] {
            a.each_ref().map(|c| c.swap(0, Ordering::SeqCst))
        }

        /// One piece in the body's order: per link the walk calls of its
        /// live entries, then its lane pass; car-following of both links;
        /// (`hand_in`) D appended to link 0; the integrators; the commit
        /// (`+0 = +4`). Every call balanced with `ebx/esi/edi/ebp` kept; a
        /// call that ran returns `MARKER` and its callee saw `this`, a
        /// skipped one returns the caller's `eax`.
        fn pr_piece(w: &mut PrWorld, hand_in: bool, other_at: bool) {
            let this = w.veh.as_ptr() as usize as u32;
            let other = w.other.as_ptr() as usize as u32;
            let links = w.links.as_ptr() as usize as u32;
            let ws = super::walk_stub_addr();
            let ls = super::lane_stub_addr();
            let fs = super::stub_for(ROW_FOLLOW, false, 0).unwrap();
            let is = super::stub_for(ROW_INTEGRATE, false, 0).unwrap();
            let ran = |p: &ProbeN, before: u32, after: u32, t: u32| {
                if after != before {
                    assert_eq!(p.eax, MARKER);
                    assert_eq!(PR_THIS.load(Ordering::SeqCst), t, "ecx kept for the callee");
                } else {
                    assert_eq!(p.eax, EAX_IN, "skipped: eax kept");
                }
            };
            let total = |a: &[AtomicU32]| a.iter().map(|c| c.load(Ordering::SeqCst)).sum::<u32>();
            for link in 0..2u32 {
                let vec = links + link * 0x38 + 0x18;
                // SAFETY: the test's own vector header.
                let (b, e) = unsafe {
                    (
                        (vec as usize as *const u32).read(),
                        ((vec + 4) as usize as *const u32).read(),
                    )
                };
                let mut p = b;
                while p != e {
                    let before = total(&PR_WALK);
                    let r = call_n_eax(ws, this, &[p, link, 0], EAX_IN);
                    ran(&r, before, total(&PR_WALK), this);
                    p += 20;
                }
                let before = total(&PR_LANE);
                let r = call_n_eax(ls, this, &[vec, link, 0, 2], EAX_IN);
                ran(&r, before, total(&PR_LANE), this);
            }
            if other_at {
                // Another `this` on a later piece: both run.
                let a = w.e0.as_ptr() as usize as u32;
                let before = total(&PR_WALK);
                let r = call_n_eax(ws, other, &[a, 0, 0], EAX_IN);
                assert_ne!(total(&PR_WALK), before);
                ran(&r, before, total(&PR_WALK), other);
                let before = total(&PR_LANE);
                let r = call_n_eax(ls, other, &[links + 0x18, 0, 0, 2], EAX_IN);
                assert_ne!(total(&PR_LANE), before);
                ran(&r, before, total(&PR_LANE), other);
            }
            for link in 0..2u32 {
                let vec = links + link * 0x38 + 0x18;
                let _ = call_n_eax(fs, this, &[vec, link, 0, 2], EAX_IN);
            }
            if hand_in {
                w.links[0x1c / 4] += 20;
            }
            for link in 0..2u32 {
                let vec = links + link * 0x38 + 0x18;
                let _ = call_n_eax(is, this, &[0x11, link, 0, vec], EAX_IN);
            }
            for e in w.e0.iter_mut().chain(w.e1.iter_mut()) {
                e[0] = e[1];
            }
        }

        /// §36.39: three frames of three pieces with the list `flow` and
        /// `walk,lanes` (hand-walked in the comments); the third with the
        /// checked walk (no marks). Afterwards the stubs pass through.
        fn prepass_round_trip() {
            use super::super::{CLASS_FLOW, Frame, PREPASS_LANES, PREPASS_WALK};
            let f: unsafe extern "thiscall" fn(u32, u32, u32, u32, u32) -> u32 = pr_follow;
            let i: unsafe extern "thiscall" fn(u32, u32, u32, u32, u32) -> u32 = pr_integrate;
            let wk: unsafe extern "thiscall" fn(u32, u32, u32, u32) -> u32 = pr_walk;
            let ln: unsafe extern "thiscall" fn(u32, u32, u32, u32, u32) -> u32 = pr_lane;
            SITE_ORIG[ROW_FOLLOW].store(f as usize as u32, Ordering::SeqCst);
            SITE_ORIG[ROW_INTEGRATE].store(i as usize as u32, Ordering::SeqCst);
            super::WALK_ORIG.store(wk as usize as u32, Ordering::SeqCst);
            super::LANE_ORIG.store(ln as usize as u32, Ordering::SeqCst);
            let mut w = Box::new(PrWorld {
                veh: [0; 0x300 / 4],
                other: [0; 0x300 / 4],
                links: [0; 2 * 0x38 / 4],
                e0: [
                    [0x10, 0x10, 1, 1, 1],
                    [0x20, 0x20, 1, 1, 2],
                    [0x30, 0x30, 1, 1, 20_000],
                    [0x40, 0x40, 1, 1, 3],
                ],
                e1: [[0x50, 0x50, 1, 1, 4]],
            });
            let links = w.links.as_ptr() as usize as u32;
            let e0 = w.e0.as_ptr() as usize as u32;
            let e1 = w.e1.as_ptr() as usize as u32;
            w.veh[0x110 / 4] = links;
            w.veh[0x114 / 4] = links + 2 * 0x38;
            w.links[0x18 / 4] = e0;
            w.links[0x1c / 4] = e0 + 3 * 20;
            w.links[(0x38 + 0x18) / 4] = e1;
            w.links[(0x38 + 0x1c) / 4] = e1 + 20;
            PR_MOVE[0].store(e0 + 20, Ordering::SeqCst);
            PR_MOVE[1].store(e1, Ordering::SeqCst);
            let this = w.veh.as_ptr() as usize as u32;
            let mode = CLASS_FLOW | PREPASS_WALK | PREPASS_LANES;
            super::super::bind(mode);
            super::set_frame_dt(DT.to_bits());
            super::set_frame_this(this);
            WALK.store(WALK_FAST, Ordering::SeqCst);
            let _ = CELLS_LIVE.take();
            let _ = pr_load(&PR_WALK);
            let _ = pr_load(&PR_LANE);
            let frame = |w: &mut PrWorld, first: bool, other_at: u32| {
                let mut fr = Frame {
                    on: true,
                    mode,
                    dt_bits: DT.to_bits(),
                    k: 3,
                    ..Frame::OFF
                };
                for piece in 1..=3u32 {
                    fr.begin_piece(&PIECE, &TABLE, true);
                    w.veh[0x29c / 4] = H_P.to_bits();
                    pr_piece(w, first && piece == 1, piece == other_at);
                }
                PIECE.end();
            };

            // Frame 1: no record, so both links are `queue`, coarse (the
            // list is `flow`). Piece 1: walks A, B, C and E run (first 4;
            // D is not there yet), both lane passes (first 2). The
            // car-following stamps A, B (C is beyond the marks) and E; D
            // is handed in; the coarse integrators move B and E. Marks:
            // A standing; B moved, C no index, D not present, E moved
            // (cars 1, dirs 2). Pieces 2, 3: A skipped (2); B, D, E not
            // standing (6); C out of range (2); both lane passes skipped
            // (4).
            frame(&mut w, true, 0);
            assert_eq!(pr_load(&PR_WALK), [1, 3, 3, 2, 3]);
            assert_eq!(pr_load(&PR_LANE), [1, 1]);
            let c = CELLS_LIVE.take();
            let g = |x: Cell| c[x as usize];
            assert_eq!((g(Cell::WalkFirst), g(Cell::WalkSkip)), (4, 2));
            assert_eq!((g(Cell::WalkNotStanding), g(Cell::WalkIndex)), (6, 2));
            assert_eq!((g(Cell::WalkFine), g(Cell::WalkAllMoved)), (0, 0));
            assert_eq!(
                (g(Cell::LaneFirst), g(Cell::LaneSkip), g(Cell::LaneFine)),
                (2, 4, 0)
            );
            assert_eq!(
                (
                    g(Cell::StandCars),
                    g(Cell::StandDirs),
                    g(Cell::StandUnavailable)
                ),
                (1, 2, 0)
            );
            assert_eq!(g(Cell::PrepassOtherThis), 0);

            // Frame 2: link 0 is `queue` (1 of 4 moved), coarse; link 1
            // `flow` (1 of 1), fine. Piece 1: 5 walks, 2 lane passes
            // first; link 0 stamps A, B, D; B moves: A and D standing
            // (cars 2, dirs 1). Pieces 2, 3: A, D skipped (4); B not
            // standing (2); C out of range (2); E fine (2); the lane pass
            // of link 0 skipped (2), of link 1 run (2). Piece 2 also calls
            // both stubs with another `this` (run, other this 2).
            frame(&mut w, false, 2);
            assert_eq!(pr_load(&PR_WALK), [2, 3, 3, 1, 3]);
            assert_eq!(pr_load(&PR_LANE), [2, 3]);
            let c = CELLS_LIVE.take();
            let g = |x: Cell| c[x as usize];
            assert_eq!((g(Cell::WalkFirst), g(Cell::WalkSkip)), (5, 4));
            assert_eq!((g(Cell::WalkNotStanding), g(Cell::WalkIndex)), (2, 2));
            assert_eq!((g(Cell::WalkFine), g(Cell::WalkAllMoved)), (2, 0));
            assert_eq!(
                (g(Cell::LaneFirst), g(Cell::LaneSkip), g(Cell::LaneFine)),
                (2, 2, 2)
            );
            assert_eq!(
                (
                    g(Cell::StandCars),
                    g(Cell::StandDirs),
                    g(Cell::StandUnavailable)
                ),
                (2, 1, 0)
            );
            assert_eq!(g(Cell::PrepassOtherThis), 2);

            // Frame 3 with the checked walk: link 0 (queue, coarse) gets
            // no marks (unavailable 1): pieces 2, 3 run its 4 walks (all
            // moved 8); E fine (2); the lane passes as in frame 2.
            WALK.store(crate::substep_probe::WALK_CHECKED, Ordering::SeqCst);
            frame(&mut w, false, 0);
            assert_eq!(pr_load(&PR_WALK), [3, 3, 3, 3, 3]);
            assert_eq!(pr_load(&PR_LANE), [1, 3]);
            let c = CELLS_LIVE.take();
            let g = |x: Cell| c[x as usize];
            assert_eq!((g(Cell::WalkFirst), g(Cell::WalkSkip)), (5, 0));
            assert_eq!((g(Cell::WalkAllMoved), g(Cell::WalkFine)), (8, 2));
            assert_eq!((g(Cell::LaneSkip), g(Cell::LaneFine)), (2, 2));
            assert_eq!((g(Cell::StandDirs), g(Cell::StandUnavailable)), (0, 1));
            WALK.store(WALK_FAST, Ordering::SeqCst);

            // Outside a frame: both stubs pass through, nothing counted.
            let r = call_n_eax(super::walk_stub_addr(), this, &[e0, 0, 0], EAX_IN);
            assert_eq!(r.eax, MARKER);
            let r = call_n_eax(
                super::lane_stub_addr(),
                this,
                &[links + 0x18, 0, 0, 2],
                EAX_IN,
            );
            assert_eq!(r.eax, MARKER);
            assert_eq!(pr_load(&PR_WALK), [1, 0, 0, 0, 0]);
            assert_eq!(pr_load(&PR_LANE), [1, 0]);
            assert_eq!(CELLS_LIVE.take(), [0; super::super::CELLS]);
            super::super::unbind();

            // Put back what this block changed.
            super::set_frame_this(0);
            super::WALK_ORIG.store(0x0072_FBC0, Ordering::SeqCst);
            super::LANE_ORIG.store(0x0073_4B80, Ordering::SeqCst);
            for (slot, row) in SITE_ORIG.iter().zip(&crate::profiles::CAR_SUBSTEP_SITES) {
                slot.store(row.callee_va, Ordering::SeqCst);
            }
        }
    }
}

#[cfg(test)]
mod tests;
