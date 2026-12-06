//! §36.45 A: the model experiment. One approach lane (600 m) to a stop
//! line with a signal, a junction box (15 m) and an exit link with a
//! second line; stepped three ways from the same arrivals:
//!
//! - **fine**: the stock game at `h' = h/k` (pre-pass, A, C on every small
//!   step; the signal changes only at frame starts, as the controller
//!   `0x6c65b0` runs once per frame);
//! - **helper**: the stock game at `h` with the micro step's real R1 / R2
//!   bodies (`Micro::r1_at`, `Micro::r2`) on a fake memory;
//! - **coarse**: the stock game at `h`.
//!
//! The game rules modelled (PSEUDO_CAR_STEP §1–§2, SPEC_MICRO_STEP §1,
//! junction_step_rules §1, §5): the pre-pass horizon and the stop walk
//! (`+0x188` for a blocked line that is seen, `d + L <= H - G`; `FLT_MAX`
//! for `v = 0` or bit 9); A on committed positions: the same-link leader
//! (found iff `(g + G) + L < max(H, bit 2 ? (+0x174 + G) + L : 0)`), else
//! the look-ahead `0x730fb0`: §36.46 (SPEC_MICRO_BOX contradiction 1,
//! SPEC_LEADER_PREDICT §3.1) corrects the §36.45 model, in which a link car
//! did not see box cars: the first car behind the line is bound to the
//! rearmost box car of its approach (one lane, one curve: the gap is the
//! look-ahead's, one for one), else to the exit link's tail, by the same
//! reach test; the strict minimum, the flag writes and the brake block; C in pass order: `0x71db30`, the snap and the wait bit, `ds`,
//! the move, the crossing (bit 10, bits 0/2/4/5/9 cleared), the release of
//! a wait-bit head (bit 9). Exit-clear (scenario `spill`): the line is
//! blocked while the exit link has less room than `(L + G)` per car of
//! the approach in the box plus one.
//!
//! What it measures is what the live counters measure: the leader-gap
//! calls of link cars with a same-link leader found (the probe at
//! `0x73557a`), at the start of each coarse step (fine: also every small
//! step), with the inside-gap / overlap shares and their depth; every
//! crossing of the first line by its flags and speed (after R2); the
//! headways between crossings, stamped at the end of the (sub)step and by
//! the true crossing time; and for the helper, each coarse step against
//! the fine step run from the same state (`fine from here`).
//!
//! Run: `cargo test -p sim-runtime --lib micro_step::tests::model -- --ignored --nocapture`.

use super::*;

const KK: u32 = 6;
const BIT_WAIT: u32 = 1 << 5;
const BIT_REL: u32 = 1 << 9;
const BIT_BOX: u32 = 1 << 10;
const BX0: f32 = 15.0;
const DT_S: f64 = 120.0;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Arm {
    Fine,
    Coarse,
    Helper,
}

#[derive(Clone, Copy)]
pub(super) struct Scn {
    pub name: &'static str,
    /// The exit link is stepped before the approach in pass C.
    pub exit_first: bool,
    /// Exit-clear and a downstream signal at `xd`.
    pub spill: bool,
    /// The exit link's line (end of the model).
    pub xd: f32,
    /// Signal at the first line: cycle, green, offset (dt).
    pub cyc: f32,
    pub green: f32,
    pub off: f32,
    /// Downstream signal (with `spill`).
    pub cyc_d: f32,
    pub green_d: f32,
    pub off_d: f32,
    /// Demand (cars per dt) and the run length (dt).
    pub q: f32,
    pub dur: f32,
    pub seed: u64,
    /// The approach's start (m, the line at 0) and the box length (m).
    pub link0: f32,
    pub bx: f32,
    /// §36.56: exit-clear as stock counts the exit lane (with `spill`):
    /// a car of the exit link is "stopped" iff `v <= 10` and bit 0; from
    /// the back, a moving car adds its footprint `L + G`, the first stopped
    /// one is B*: room = its rear − the box end − the footprints; refused
    /// iff `needed >= room` (`needed` = `(L + G)` per car of the approach
    /// in the box plus one).
    pub stock_room: bool,
    /// §36.56: with [`Self::stock_room`], every car's `+0x170` (the rear
    /// offset stock subtracts from a moving footprint, `L − rear + G`).
    pub rear: f32,
    /// §36.57: the first line is also blocked on a random schedule (blocks
    /// of `U(1, 12)` s, clear spells of `U(4, 40)` s), read at the time of
    /// each car step (the fine step's small steps see it change inside a
    /// frame, as exit-clear).
    pub rblock: bool,
}

#[derive(Clone, Debug)]
struct Car {
    id: u32,
    x: f32,
    v: f32,
    a: f32,
    vmax: f32,
    flags: u32,
    g174: f32,
    line: f32,
    hz: f32,
    leader: u32,
    stuck: f32,
    stood: f32,
    tgt: f32,
    b: f32,
    trip: f32,
    /// The helper took the car's last speed update.
    helped: bool,
    /// §36.57: since the car ahead crossed the first line: it stood as the
    /// head of the approach, as a follower, and it got the release bit 9.
    stood_head: bool,
    stood_follow: bool,
    rel_since: bool,
    /// §36.57: when it got the wait bit (its stand at the line; −1: none).
    t_wait: f64,
}

/// Probe counts (leader-gap calls with a same-link leader found).
#[derive(Clone, Default, Debug)]
pub(super) struct Probe {
    pub calls: u64,
    pub inside: u64,
    pub over: u64,
    pub in_bins: [u64; 4],
    pub over_bins: [u64; 5],
    /// `[exit link][helped last step]`: calls, inside, overlap.
    pub by: [[[u64; 3]; 2]; 2],
    /// §36.46 C: the look-ahead's calls with a leader found (`0x735547`:
    /// the first car behind the line and the box cars): calls, inside,
    /// overlap; `[follower in the box]`.
    pub look: [[u64; 3]; 2],
}

impl Probe {
    fn add_look(&mut self, g: f32, in_box: bool) {
        let b = &mut self.look[usize::from(in_box)];
        b[0] += 1;
        if g < -G {
            b[2] += 1;
        } else if g < 0.0 {
            b[1] += 1;
        }
    }

    fn add_at(&mut self, g: f32, exit: bool, helped: bool) {
        let b = &mut self.by[usize::from(exit)][usize::from(helped)];
        b[0] += 1;
        if g < -G {
            b[2] += 1;
        } else if g < 0.0 {
            b[1] += 1;
        }
        self.add(g);
    }

    fn add(&mut self, g: f32) {
        self.calls += 1;
        if g < -G {
            self.over += 1;
            self.over_bins[crate::leader_credit::depth_bin(-G - g, 5)] += 1;
        } else if g < 0.0 {
            self.inside += 1;
            self.in_bins[crate::leader_credit::depth_bin(-g, 4)] += 1;
        }
    }
}

/// Everything one arm measures.
#[derive(Clone, Default, Debug)]
pub(super) struct Stats {
    /// Probe at the start of each coarse step (fine: piece 0 of a frame).
    pub probe: Probe,
    /// Probe at every small step (fine only).
    pub probe_all: Probe,
    pub cross: u64,
    pub class: [u64; 4],
    pub runs: [u64; 4],
    pub fast: [u64; 4],
    pub vsum: [f64; 4],
    /// Stop-mode crossings with `v <= 0.5`.
    pub slow_bound: u64,
    /// Crossing times: stamped (end of the step) and true (dt).
    pub t_stamp: Vec<f64>,
    pub t_true: Vec<f64>,
    /// §36.48: the frame clock (notes §36.34.1): each crossing stamped
    /// with the START of its coarse frame, in every arm, with the car.
    pub t_frame: Vec<(f64, u32)>,
    /// Bumper gap to the car ahead (any lane) at the end of the crossing
    /// step: sum, count, minimum.
    pub gap_sum: f64,
    pub gap_n: u64,
    pub gap_min: f32,
    /// Crossings by micro category (helper).
    pub cat: [u64; HELP_CATS],
    pub cat_runs: [u64; HELP_CATS],
    /// Helper against `fine from here`, per helped car-step: |dx|, |dv|
    /// sums, the largest dx (helper ahead of fine), the smallest, count;
    /// crossings the helper makes where fine holds the car (and the
    /// reverse); among them with the line blocked at the step start.
    pub fid_n: u64,
    pub fid_dx: f64,
    pub fid_dv: f64,
    pub fid_max: f32,
    pub fid_min: f32,
    pub pass_held: u64,
    pub pass_held_blocked: u64,
    pub held_pass: u64,
    /// Helper against `fine from here`: crossings with bit 0 where fine
    /// crosses free (the label) and the reverse.
    pub label_bound_free: u64,
    pub label_free_bound: u64,
    /// The smallest bumper gap between two cars of one lane after any
    /// step (all lanes, box cars excluded).
    pub min_bumper: f32,
    /// §36.46: the same along the whole axis (approach, box, exit: one
    /// lane and one curve), box cars included.
    pub min_bumper_all: f32,
    /// Helped leader-bound cars: the smallest end-of-step gap `g` to the
    /// leader A bound them to, by leader reason ([`LEAD_NAMES`]), and the
    /// same car's gap in `fine from here`.
    pub lead_min: [f32; LEADS],
    pub lead_min_fine: [f32; LEADS],
    /// Cars that left the model and the mean trip time (dt).
    pub done: u64,
    pub trip_sum: f64,
    /// §36.48: every helper car-step against fine from here, by audit
    /// category ([`KCATS`]) and by the micro step's category
    /// ([`HELP_CATS`]).
    pub kerr: Vec<CatErr>,
    pub kind_err: Vec<CatErr>,
    /// §36.57: crossings of cars that stood since the car ahead crossed:
    /// as the head of the approach without a release (bit 9), with one,
    /// and as a follower.
    pub stand_head_norel: u64,
    pub stand_head_rel: u64,
    pub stand_follow: u64,
    /// §36.57: from the wait bit (the stand at the line) to the release
    /// bit 9, game seconds, per release.
    pub stand_rel_s: Vec<f64>,
}

impl Stats {
    fn new() -> Self {
        Self {
            gap_min: f32::MAX,
            fid_max: f32::MIN,
            fid_min: f32::MAX,
            min_bumper: f32::MAX,
            min_bumper_all: f32::MAX,
            lead_min: [f32::MAX; LEADS],
            lead_min_fine: [f32::MAX; LEADS],
            kerr: vec![CatErr::default(); KCATS],
            kind_err: vec![CatErr::default(); HELP_CATS],
            ..Self::default()
        }
    }
}

#[derive(Clone)]
struct World {
    scn: Scn,
    /// §36.48: R3 (the envelope horizon) in the pre-pass (helper arm).
    env: bool,
    cars: Vec<Car>,
    t: f64,
    arrivals: Vec<(f64, f32, f32)>,
    ai: usize,
    next_id: u32,
    spawn_t: Vec<(u32, f64)>,
    /// §36.57: the time of the current car step (fine: its small step).
    t_sub: f64,
    /// §36.57: [`Scn::rblock`]'s blocks `[from, to)` (dt), in order.
    blocks: Vec<(f64, f64)>,
}

fn horizon_of(v: f32, a: f32, vmax: f32, h: f32) -> f32 {
    let mut t = a * h + v;
    if t > vmax {
        t = vmax;
    }
    ((((1.0 / D) * v) * v) * 0.5 + h * t) + G + L
}

impl World {
    fn new(scn: Scn) -> Self {
        let mut r = Rng(scn.seed | 1);
        let mut arrivals = Vec::new();
        let mut t = 0.0f64;
        while t < f64::from(scn.dur) {
            // Exponential inter-arrival times.
            let u = f64::from(r.next()).max(1e-6);
            t += -u.ln() / f64::from(scn.q);
            let vmax = 300.0 + 305.0 * r.next();
            let a = 950.0 + 100.0 * r.next();
            arrivals.push((t, vmax, a));
        }
        // §36.57: the random block schedule (its own stream).
        let mut blocks = Vec::new();
        if scn.rblock {
            let mut r = Rng((scn.seed ^ 0x57) | 1);
            let mut t = 0.0f64;
            while t < f64::from(scn.dur) {
                t += (4.0 + 36.0 * f64::from(r.next())) / DT_S;
                let b = (1.0 + 11.0 * f64::from(r.next())) / DT_S;
                blocks.push((t, t + b));
                t += b;
            }
        }
        Self {
            scn,
            env: false,
            cars: Vec::new(),
            t: 0.0,
            arrivals,
            ai: 0,
            next_id: 1,
            spawn_t: Vec::new(),
            t_sub: 0.0,
            blocks,
        }
    }

    /// §36.57: [`Scn::rblock`]'s block at the time of the car step.
    fn rblocked(&self) -> bool {
        let t = self.t_sub;
        let n = self.blocks.partition_point(|b| b.1 <= t);
        self.blocks.get(n).is_some_and(|b| b.0 <= t)
    }

    fn red_u(&self) -> bool {
        let s = &self.scn;
        ((self.t as f32 + s.off).rem_euclid(s.cyc)) >= s.green
    }

    fn red_d(&self) -> bool {
        let s = &self.scn;
        s.spill && ((self.t as f32 + s.off_d).rem_euclid(s.cyc_d)) >= s.green_d
    }

    /// Exit-clear of the first line on the committed state.
    fn exit_clear(&self) -> bool {
        if !self.scn.spill {
            return true;
        }
        if self.scn.stock_room {
            return self.exit_stock().0;
        }
        let tail = self
            .cars
            .iter()
            .filter(|c| c.x >= self.scn.bx)
            .map(|c| c.x)
            .fold(f32::MAX, f32::min);
        let room = if tail == f32::MAX {
            self.scn.xd - self.scn.bx
        } else {
            (tail - L) - self.scn.bx
        };
        let n_box = self
            .cars
            .iter()
            .filter(|c| c.x >= 0.0 && c.x < self.scn.bx)
            .count();
        room >= (L + G) * (1 + n_box) as f32
    }

    /// §36.56: [`Scn::stock_room`]'s exit-clear: `(clear, B*)` with B* =
    /// `(its index, the room to its rear, occ)` when the walk reached a
    /// stopped car.
    fn exit_stock(&self) -> (bool, Option<(usize, f32, f32)>) {
        let bx = self.scn.bx;
        let n_box = self.cars.iter().filter(|c| c.x >= 0.0 && c.x < bx).count();
        let needed = (L + G) * (1 + n_box) as f32;
        let mut back: Vec<usize> = (0..self.cars.len())
            .filter(|&i| self.cars[i].x >= bx)
            .collect();
        back.sort_by(|&a, &b| self.cars[a].x.total_cmp(&self.cars[b].x));
        let mut occ = 0.0f32;
        for i in back {
            let c = &self.cars[i];
            if c.v <= 10.0 && c.flags & 1 != 0 {
                let room = ((c.x - L) - bx) - occ;
                return (needed < room, Some((i, room, occ)));
            }
            occ += (L - self.scn.rear) + G;
        }
        (needed < (self.scn.xd - bx) - occ, None)
    }

    fn spawn(&mut self) {
        while self.ai < self.arrivals.len() && self.arrivals[self.ai].0 <= self.t {
            let tail = self
                .cars
                .iter()
                .filter(|c| c.x < 0.0)
                .map(|c| c.x - L)
                .fold(f32::MAX, f32::min);
            // Room for a car at 300 m/dt to stop (v²/2D = 25 m) plus one
            // coarse step of travel.
            if tail < self.scn.link0 + G + 50.0 {
                return;
            }
            let (_, vmax, a) = self.arrivals[self.ai];
            self.ai += 1;
            let id = self.next_id;
            self.next_id += 1;
            self.spawn_t.push((id, self.t));
            self.cars.push(Car {
                id,
                x: self.scn.link0,
                v: vmax.min(300.0),
                a,
                vmax,
                flags: 0,
                g174: 0.0,
                line: f32::MAX,
                hz: 0.0,
                leader: u32::MAX,
                stuck: 5.0,
                stood: 0.0,
                tgt: 0.0,
                b: 0.0,
                trip: 1.5,
                helped: false,
                stood_head: false,
                stood_follow: false,
                rel_since: false,
                t_wait: -1.0,
            });
        }
    }

    /// Indices sorted by `x` descending (front first).
    fn order(&self, pred: impl Fn(&Car) -> bool) -> Vec<usize> {
        let mut v: Vec<usize> = (0..self.cars.len())
            .filter(|&i| pred(&self.cars[i]))
            .collect();
        v.sort_by(|&a, &b| self.cars[b].x.total_cmp(&self.cars[a].x));
        v
    }

    /// Pre-pass and A on the committed state for a step of `h`; the probe
    /// is recorded into `probe` (if any).
    fn pre_and_a(
        &mut self,
        h: f32,
        mut probe: Option<&mut Probe>,
        blocked_u: bool,
        blocked_d: bool,
    ) {
        // Pre-pass: horizon and the stop walk.
        let env = self.env;
        for c in &mut self.cars {
            c.hz = horizon_of(c.v, c.a, c.vmax, h);
            if env && c.v > 0.0 {
                // §36.48: R3, the envelope horizon of the free run over the
                // small steps (SPEC_MICRO_STEP §3), when above the game's.
                let hp = h / KK as f32;
                let (mut v, mut s, mut best) = (c.v, 0.0f32, 0.0f32);
                for _ in 0..KK {
                    best = best.max(s + horizon_of(v, c.a, c.vmax, hp));
                    if c.vmax > v {
                        let w = c.a * hp + v;
                        v = if w > c.vmax { c.vmax } else { w };
                    }
                    s += hp * v;
                }
                if best > c.hz {
                    c.hz = best;
                }
            }
            c.line = f32::MAX;
            let (xl, blocked) = if c.x < 0.0 {
                (0.0, blocked_u)
            } else if c.x >= self.scn.bx {
                (self.scn.xd, blocked_d)
            } else {
                continue;
            };
            if blocked && c.flags & BIT_REL == 0 && c.v != 0.0 {
                let d = xl - c.x;
                if d + L <= c.hz - G {
                    c.line = d;
                }
            }
        }
        let u = self.order(|c| c.x < 0.0);
        let dl = self.order(|c| c.x >= 0.0);
        let xs: Vec<f32> = self.cars.iter().map(|c| c.x).collect();
        let ids: Vec<u32> = self.cars.iter().map(|c| c.id).collect();
        // §36.46: the look-ahead of the first car behind the line returns
        // the rearmost box car of its approach, else the exit link's tail.
        let look = dl.last().copied();
        let mut work: Vec<(usize, Option<(usize, bool)>)> = Vec::new();
        for (n, &i) in u.iter().enumerate() {
            // Same-link leader (probed), else the look-ahead.
            let lead = if n > 0 {
                Some((u[n - 1], true))
            } else {
                look.map(|t| (t, false))
            };
            work.push((i, lead));
        }
        for (n, &i) in dl.iter().enumerate() {
            let lead = (n > 0).then(|| {
                (
                    dl[n - 1],
                    xs[i] >= self.scn.bx && xs[dl[n - 1]] >= self.scn.bx,
                )
            });
            work.push((i, lead));
        }
        for (i, lead) in work {
            let c = &mut self.cars[i];
            c.leader = u32::MAX;
            if c.flags & BIT_WAIT != 0 {
                c.tgt = 0.0;
                c.b = 0.0;
                continue;
            }
            let mut cand_l = None;
            if let Some((j, probed)) = lead {
                let g = ((xs[j] - c.x) - G) - L;
                let r0 = (c.g174 + G) + L;
                let reach = if c.flags & f::BIT_LEADER != 0 && r0 > c.hz {
                    r0
                } else {
                    c.hz
                };
                if (g + G) + L < reach {
                    c.leader = ids[j];
                    if let Some(p) = probe.as_deref_mut() {
                        if probed {
                            p.add_at(g, c.x >= self.scn.bx, c.helped);
                        } else if c.x < self.scn.bx {
                            // §36.46 C: the look-ahead (a box car, or the
                            // first car behind the line).
                            p.add_look(g, c.x >= 0.0);
                        }
                    }
                    cand_l = Some(g);
                }
            }
            let cand_d = (c.line < f32::MAX).then_some(c.line);
            // The strict minimum (a tie goes nowhere).
            let bind = match (cand_l, cand_d) {
                (Some(g), Some(d)) if g < d => Some((Bind::Leader, g)),
                (Some(g), Some(d)) if d < g => Some((Bind::Line, d)),
                (Some(_), Some(_)) => None,
                (Some(g), None) => Some((Bind::Leader, g)),
                (None, Some(d)) => Some((Bind::Line, d)),
                (None, None) => None,
            };
            let dh = D * h;
            let mut stop;
            let gap;
            match bind {
                Some((Bind::Leader, g)) => {
                    c.flags = (c.flags | 5) & !f::BIT_LINE;
                    c.g174 = g;
                    stop = true;
                    gap = g;
                }
                Some((_, d)) => {
                    c.flags = (c.flags | f::BIT_LINE) & !f::BIT_LEADER;
                    stop = d <= c.v;
                    if stop {
                        c.flags |= 1;
                    } else {
                        c.flags &= !1;
                    }
                    c.g174 = d;
                    gap = d;
                }
                None => {
                    c.flags &= !(1 | f::BIT_LEADER | f::BIT_LINE);
                    stop = false;
                    gap = 0.0;
                }
            }
            let v = c.v;
            if stop {
                c.tgt = 0.0;
                let r0 = if v == 0.0 {
                    0.0
                } else if !(gap > 0.0) {
                    D
                } else if gap > c.hz {
                    stop = false;
                    c.flags &= !1;
                    c.tgt = c.vmax;
                    D
                } else {
                    (v * v) / (gap * 2.0)
                };
                let r = if r0 > D * 1.1 { D * 1.1 } else { r0 };
                let bb = r * h;
                c.b = if stop {
                    if bb > v { v } else { bb }
                } else {
                    dh
                };
            } else {
                c.tgt = c.vmax;
                c.b = dh;
            }
            if c.b > dh {
                c.b = dh;
            }
        }
    }

    /// `0x71db30` for car `i` with `h`.
    fn speed_rule(c: &mut Car, h: f32) {
        let mut v = c.v;
        if v > c.tgt {
            let w = v - c.b;
            v = if c.tgt > w { c.tgt } else { w };
        } else if c.tgt > v {
            let w = c.a * h + v;
            v = if w > c.tgt { c.tgt } else { w };
        }
        if !(v > 0.0) {
            c.stuck -= h;
            c.stood += h;
        } else {
            c.stuck = 5.0;
            c.stood = 0.0;
        }
        c.trip += h;
        c.v = v;
    }
}

const AG: u32 = 0x0100_0000;
const RC: u32 = 0x0800_0000;
const VEC_U: u32 = 0x0400_0000;
const VEC_D: u32 = 0x0500_0000;
const VEC_B: u32 = 0x0600_0000;

fn agent_of(id: u32) -> u32 {
    AG + id * 0x400
}
fn rec_of(id: u32) -> u32 {
    // §36.56: the game's stride (`[[veh+0xc]+0x14] + transIdx·0x5c`).
    RC + id * 0x5c
}
/// §36.56: the trips object (`[veh+0xc]`, its `+0x14` = [`RC`]).
const TRIPS: u32 = 0x0900_0000;

/// Copies car `c`'s fields into the fake memory (entry `e`, leg `leg`).
fn put(m: &FakeMem, c: &Car, e: u32, leg: u32) {
    let (a, r) = (agent_of(c.id), rec_of(c.id));
    m.wr(e + f::TI, c.id);
    m.wr(a + f::LEG, leg);
    m.wr(a + f::LANES, 1 << 16);
    m.wr(a + f::FLAGS, c.flags);
    m.f(a + f::V, c.v);
    m.f(a + f::GAP, c.g174);
    m.f(a + f::LINE, c.line);
    m.f(a + f::H, c.hz);
    m.f(a + f::ACCEL, c.a);
    m.f(a + f::DECEL, D);
    m.f(a + f::INV_D, 1.0 / D);
    m.f(a + f::LEN, L);
    m.f(a + f::WDIST, f32::MAX);
    m.f(a + f::WSPEED, f32::MAX);
    m.f(a + f::STUCK, c.stuck);
    m.f(a + f::STOOD, c.stood);
    m.wr(a + f::LEADER, c.leader);
    m.f(r + f::REC_VMAX, c.vmax);
    m.f(r + f::REC_TRIP, c.trip);
}

/// §36.46: the agent map's buckets in the fake memory (`veh + 0x1d0`).
const MAP_B: u32 = 0x0A00_0000;
/// Its bucket count.
const MAP_N: u32 = 4096;

/// §36.46: every car's A / A′ state into the fake memory before pass C (a
/// leader stepped later is read by `predict` at its follower's R1, as the
/// game's agent holds A's state), with the agent map (node = agent - 4,
/// key = id, chained through node + 0x1dc), the junction curve of the one
/// box (a straight 10-entry table of the box length, the box cars' own and
/// the link cars' probe curve), a box car's parameter `x / bx`, the next
/// leg, the target and the brake A left.
fn put_all(m: &FakeMem, w: &World, used: &mut Vec<u32>) {
    use super::super::predict::p as pp;
    for b in used.drain(..) {
        m.wr(MAP_B + 4 * b, 0);
    }
    m.wr(VEH + f::LANES + 4, MAP_B);
    m.wr(VEH + f::LANES + 8, MAP_N);
    m.wr(MAP_B + 4 * MAP_N, u32::MAX);
    let bx = w.scn.bx;
    for c in &w.cars {
        let leg = if c.x < 0.0 {
            0x42
        } else if c.x < bx {
            0x46
        } else {
            0x44
        };
        put(m, c, 0, leg);
        let a = agent_of(c.id);
        m.f(a + pp::TGT, c.tgt);
        m.f(a + pp::BRAKE, c.b);
        m.wr(a + pp::NEXT_LEG, 0x48);
        for i in 0..10u32 {
            m.f(a + pp::CURVE + 4 * i, bx * (i + 1) as f32 / 10.0);
        }
        m.f(a + pp::PARAM, (c.x / bx).clamp(0.0, 1.0));
        // §36.56: the rear offset of the stock exit room.
        m.f(a + super::super::unblock::REAR, w.scn.rear);
        let node = a - 4;
        let slot = c.id % MAP_N;
        m.wr(node, c.id);
        m.wr(node + 0x1dc, m.rd(MAP_B + 4 * slot));
        m.wr(MAP_B + 4 * slot, node);
        used.push(slot);
    }
}

/// What one step returns: the ids the helper took, the crossings `(id,
/// flags, v)`, for helped leader-bound cars `(id, (leader, reason))`, and
/// (§36.48, helper only) every car's audit category before refinement
/// ([`StepCat`]).
type StepOut = (
    Vec<u32>,
    Vec<(u32, u32, f32)>,
    Vec<(u32, (u32, usize))>,
    Vec<StepCat>,
);

/// §36.48: one car-step of the helper arm: the car, its base category
/// ([`k_name`]), the leader A bound it to (`u32::MAX`: none), the micro
/// step's category of it ([`HELP_CAT_NAMES`] index) and its `x` at the
/// start of the step.
#[derive(Clone, Copy, Debug)]
pub(super) struct StepCat {
    pub id: u32,
    pub base: usize,
    pub lead: u32,
    pub help: usize,
    pub x0: f32,
}

// §36.48: the audit's car-step categories (every car-step of the helper
// arm, first match), against `fine from here`.
/// A junction-box car (bit 10; the helper never takes it).
pub(super) const K_BOX: usize = 0;
/// Wait bits 5–8 or the released head (bit 9).
pub(super) const K_WAIT: usize = 1;
/// `v == 0`, not a standing follower (bits 0 and 2 not both set).
pub(super) const K_STAND_OTHER: usize = 2;
/// A standing follower the standing start started.
pub(super) const K_STARTED: usize = 3;
/// A standing follower refused by an exclusion ([`START_EXCL_NAMES`]).
pub(super) const K_ST_EXCL: usize = 4;
/// A standing follower refused after the exclusions ([`START_WHY_NAMES`]).
pub(super) const K_ST_WHY: usize = K_ST_EXCL + START_EXCL;
/// A standing follower with the standing start off.
pub(super) const K_START_OFF: usize = K_ST_WHY + START_WHY;
/// Moving with bit 0 clear (free at the start of the step), and the fine
/// step keeps it free on every small step.
pub(super) const K_FREE: usize = K_START_OFF + 1;
/// Moving with bit 0 clear, and the fine step binds it (bit 0) on some
/// small step: the "never counted" hole.
pub(super) const K_FREE_BINDS: usize = K_FREE + 1;
/// Helped, bound to its stop line.
pub(super) const K_LINE: usize = K_FREE_BINDS + 1;
/// Helped, bound to its stop line, and the line's blocked state changes
/// on a small step of the fine step (held for the step by the helper).
pub(super) const K_LINE_CHANGED: usize = K_LINE + 1;
/// Helped, the block gap.
pub(super) const K_BLOCK: usize = K_LINE_CHANGED + 1;
/// Helped, leader-bound, and the leader crosses its line inside the step
/// (the leader's identity held for the step).
pub(super) const K_LEAD_CROSSES: usize = K_BLOCK + 1;
/// Helped, leader-bound, by the leader reason ([`LEAD_NAMES`]).
pub(super) const K_LEAD: usize = K_LEAD_CROSSES + 1;
/// Stop mode and moving, left to the game: no binding kind.
pub(super) const K_NOBIND: usize = K_LEAD + LEADS;
/// Left to the game: `k = 1`.
pub(super) const K_K1: usize = K_NOBIND + 1;
/// Left to the game: its own lane change (bits 12 / 13).
pub(super) const K_LANE: usize = K_K1 + 1;
/// Left to the game: `noline`.
pub(super) const K_NOLINE: usize = K_LANE + 1;
/// Left to the game: an excluded flag bit or a bad entry.
pub(super) const K_OTHER: usize = K_NOLINE + 1;
/// Moving, bit 0 clear but bit 4 set (its stop line seen, `d > v`: not yet
/// in stop mode), and the fine step keeps it out of stop mode.
pub(super) const K_FREE_LINE: usize = K_OTHER + 1;
/// The same, and the fine step puts it in stop mode (`d <= v`) inside.
pub(super) const K_FREE_LINE_BINDS: usize = K_FREE_LINE + 1;
/// Categories.
pub(super) const KCATS: usize = K_FREE_LINE_BINDS + 1;

/// The category names.
pub(super) fn k_name(k: usize) -> String {
    match k {
        K_BOX => "box car (bit 10)".into(),
        K_WAIT => "wait bit / released head (bits 5-9)".into(),
        K_STAND_OTHER => "standing, not a follower".into(),
        K_STARTED => "standing follower: started".into(),
        k if (K_ST_EXCL..K_ST_WHY).contains(&k) => {
            format!(
                "standing follower, refused: {}",
                START_EXCL_NAMES[k - K_ST_EXCL]
            )
        }
        k if (K_ST_WHY..K_START_OFF).contains(&k) => {
            format!(
                "standing follower, refused: {}",
                START_WHY_NAMES[k - K_ST_WHY]
            )
        }
        K_START_OFF => "standing follower, start off".into(),
        K_FREE => "free at the step start, fine keeps it free".into(),
        K_FREE_BINDS => "free at the step start, fine binds it inside".into(),
        K_LINE => "helped, stop line".into(),
        K_LINE_CHANGED => "helped, stop line, its state changes inside".into(),
        K_BLOCK => "helped, block gap".into(),
        K_LEAD_CROSSES => "helped, leader, the leader crosses inside".into(),
        k if (K_LEAD..K_NOBIND).contains(&k) => {
            format!("helped, leader: {}", LEAD_NAMES[k - K_LEAD])
        }
        K_NOBIND => "left to the game: no binding kind".into(),
        K_K1 => "left to the game: k = 1".into(),
        K_LANE => "left to the game: own lane change".into(),
        K_NOLINE => "left to the game: noline".into(),
        K_FREE_LINE => "line seen (bit 4, d > v), fine keeps it out of stop mode".into(),
        K_FREE_LINE_BINDS => "line seen (bit 4, d > v), fine puts it in stop mode inside".into(),
        _ => "left to the game: excluded bit / bad entry".into(),
    }
}

/// §36.48: the base category of one car from its state before R1 and the
/// cells R1 bumped (the real code's own counters).
fn base_cat(x: &Micro<'_>, a: u32, before: &[u32; CELLS], fl: u32, v: f32, in_box: bool) -> usize {
    let d = |i: usize| x.cells.get(i).wrapping_sub(before[i]);
    if in_box || fl & BIT_BOX != 0 {
        return K_BOX;
    }
    if fl & ((0xF << 5) | BIT_REL) != 0 {
        return K_WAIT;
    }
    if v == 0.0 {
        if fl & 5 != 5 {
            return K_STAND_OTHER;
        }
        if d(C_ST_SEEN) == 0 {
            return K_START_OFF;
        }
        if (0..MAX_K as usize).any(|j| d(C_ST_PIECE + j) != 0) {
            return K_STARTED;
        }
        if let Some(e) = (0..START_EXCL).find(|&e| d(C_ST_EXCL + e) != 0) {
            return K_ST_EXCL + e;
        }
        if let Some(w) = (0..START_WHY).find(|&w| d(C_ST_WHY + w) != 0) {
            return K_ST_WHY + w;
        }
        return K_START_OFF;
    }
    if (0..KINDS).any(|k| d(C_KIND + k) != 0) {
        if d(C_SEL + 1) != 0 {
            return K_LINE;
        }
        if d(C_SEL + 2) != 0 {
            return K_BLOCK;
        }
        return K_LEAD + x.help_of(a).1.unwrap_or(0);
    }
    if fl & 1 == 0 {
        return if fl & f::BIT_LINE != 0 {
            K_FREE_LINE
        } else {
            K_FREE
        };
    }
    if d(C_NO_BIND) != 0 {
        K_NOBIND
    } else if d(C_K1) != 0 {
        K_K1
    } else if d(C_LANE_SKIP) != 0 {
        K_LANE
    } else if d(C_LINE_SKIP) != 0 {
        K_NOLINE
    } else {
        K_OTHER
    }
}

/// §36.48: one category's error against `fine from here` (helper − fine
/// and, for the same car-steps, coarse − fine): count, sums of `|dx|`,
/// `dx`, `|dv|`, the largest `dx` (ahead of fine: closer to what is ahead).
#[derive(Clone, Copy, Debug)]
pub(super) struct CatErr {
    pub n: u64,
    pub adx: f64,
    pub sdx: f64,
    pub max: f32,
    pub adv: f64,
    pub cadx: f64,
    pub cmax: f32,
    pub cadv: f64,
}

impl Default for CatErr {
    fn default() -> Self {
        Self {
            n: 0,
            adx: 0.0,
            sdx: 0.0,
            max: f32::NEG_INFINITY,
            adv: 0.0,
            cadx: 0.0,
            cmax: f32::NEG_INFINITY,
            cadv: 0.0,
        }
    }
}

impl CatErr {
    fn add(&mut self, dx: f32, dv: f32, cdx: f32, cdv: f32) {
        self.n += 1;
        self.adx += f64::from(dx.abs());
        self.sdx += f64::from(dx);
        self.max = self.max.max(dx);
        self.adv += f64::from(dv.abs());
        self.cadx += f64::from(cdx.abs());
        self.cmax = self.cmax.max(cdx);
        self.cadv += f64::from(cdv.abs());
    }

    fn merge(&mut self, o: &Self) {
        self.n += o.n;
        self.adx += o.adx;
        self.sdx += o.sdx;
        self.max = self.max.max(o.max);
        self.adv += o.adv;
        self.cadx += o.cadx;
        self.cmax = self.cmax.max(o.cmax);
        self.cadv += o.cadv;
    }
}

/// One game step of `h` (pre-pass, A, C, commit). `piece0`: the start of
/// a coarse step (the probe of `st.probe`). `helper`: the micro step's
/// bodies. Returns the ids the helper took (R1 returned `true`) and the
/// crossings `(id, flags, v)`.
#[allow(clippy::too_many_lines)]
fn game_step(
    w: &mut World,
    h: f32,
    t_frame_end: f64,
    piece0: bool,
    st: &mut Stats,
    helper: Option<(&Micro<'_>, &FakeMem, u32, &RefCell<Vec<u32>>)>,
    fine: bool,
) -> StepOut {
    // §36.56: the walk's exitClear on the committed state (before A), with
    // its B* in the stock form.
    let walk = if w.scn.spill && w.scn.stock_room {
        w.exit_stock()
    } else {
        (w.exit_clear(), None)
    };
    let blocked_u = w.red_u() || !walk.0 || w.rblocked();
    let blocked_d = w.red_d();
    {
        let mut p0 = if piece0 { Some(&mut st.probe) } else { None };
        if fine {
            let mut all = st.probe_all.clone();
            let mut both = Probe::default();
            w.pre_and_a(h, Some(&mut both), blocked_u, blocked_d);
            all.calls += both.calls;
            all.inside += both.inside;
            all.over += both.over;
            for (a, b) in all
                .look
                .iter_mut()
                .flatten()
                .zip(both.look.iter().flatten())
            {
                *a += b;
            }
            for (a, b) in all.in_bins.iter_mut().zip(both.in_bins) {
                *a += b;
            }
            for (a, b) in all.over_bins.iter_mut().zip(both.over_bins) {
                *a += b;
            }
            for (a, b) in all
                .by
                .iter_mut()
                .flatten()
                .flatten()
                .zip(both.by.iter().flatten().flatten())
            {
                *a += b;
            }
            st.probe_all = all;
            if let Some(p) = p0.as_deref_mut() {
                p.calls += both.calls;
                p.inside += both.inside;
                p.over += both.over;
                for (a, b) in p.look.iter_mut().flatten().zip(both.look.iter().flatten()) {
                    *a += b;
                }
                for (a, b) in p.in_bins.iter_mut().zip(both.in_bins) {
                    *a += b;
                }
                for (a, b) in p.over_bins.iter_mut().zip(both.over_bins) {
                    *a += b;
                }
                for (a, b) in
                    p.by.iter_mut()
                        .flatten()
                        .flatten()
                        .zip(both.by.iter().flatten().flatten())
                {
                    *a += b;
                }
            }
        } else {
            w.pre_and_a(h, p0, blocked_u, blocked_d);
        }
    }
    if let Some((_, m, _, used)) = helper {
        put_all(m, w, &mut used.borrow_mut());
    }
    // Pass C order.
    let u = w.order(|c| c.x < 0.0);
    let ex = w.order(|c| c.x >= w.scn.bx);
    let bx = w.order(|c| c.x >= 0.0 && c.x < w.scn.bx);
    let mut pass: Vec<(usize, u32, u32)> = Vec::new();
    let (first, second, fv, sv, fl, sl) = if w.scn.exit_first {
        (&ex, &u, VEC_D, VEC_U, 0x44u32, 0x42u32)
    } else {
        (&u, &ex, VEC_U, VEC_D, 0x42, 0x44)
    };
    for (n, &i) in first.iter().enumerate() {
        pass.push((i, fv + 20 * (n as u32 + 1), fl));
    }
    for (n, &i) in second.iter().enumerate() {
        pass.push((i, sv + 20 * (n as u32 + 1), sl));
    }
    for (n, &i) in bx.iter().enumerate() {
        pass.push((i, VEC_B + 20 * (n as u32 + 1), 0x46));
    }
    // §36.56: the exit link's lane vector M as the game keeps it
    // (`[veh+0x110] + link·0x38 + 0x18 + dir·0x10`, §36.15.1), front first,
    // with every entry's transIdx, for the rule's room check at R1.
    if let Some((_, m, _, _)) = helper {
        let lt = 0x0A80_0000u32;
        m.wr(VEH + 0x110, lt);
        m.wr(VEH + 0x114, lt + 0x23 * 0x38);
        let v = lt + 0x22 * 0x38 + 0x18;
        m.wr(v, VEC_D + 20);
        m.wr(v + 4, VEC_D + 20 * (ex.len() as u32 + 1));
        for (n, &i) in ex.iter().enumerate() {
            m.wr(VEC_D + 20 * (n as u32 + 1) + f::TI, w.cars[i].id);
        }
    }
    let bxc = &bx;
    // §36.56 / §36.52: the walk of the helper arm (before A, on the
    // committed state): exitClear first; a refusal behind a stopped B*
    // stores the record for each car its walk binds to the line; an accept
    // at a red light marks the car red.
    if let Some((x, _, stamp, _)) = helper {
        let (clear, bstar) = walk;
        let red = w.red_u() || w.rblocked();
        let rec = bstar.and_then(|(bi, room, occ)| {
            let bid = w.cars[bi].id;
            let n = ex.iter().position(|&i| i == bi)?;
            Some(super::super::unblock::Rec {
                bstar: agent_of(bid),
                bid,
                bentry: VEC_D + 20 * (n as u32 + 1),
                room: room - 1e-3,
                occ,
                u: w.scn.xd - w.scn.bx,
                needed: (L + G) * (1 + bxc.len()) as f32,
            })
        });
        for c in w.cars.iter().filter(|c| c.x < 0.0 && c.line < f32::MAX) {
            let a = agent_of(c.id);
            if !clear {
                if let Some(r) = &rec {
                    let _ = x.ub.store(a, stamp, r);
                }
            } else if red {
                let _ = x.red.mark(a, stamp);
            }
        }
    }
    let mut helped = Vec::new();
    let mut crossed = Vec::new();
    let mut leads = Vec::new();
    let mut cats = Vec::new();
    let bxl = w.scn.bx;
    for (i, e, leg) in pass {
        let c = &mut w.cars[i];
        // Release of a wait-bit head (C).
        if c.flags & BIT_WAIT != 0 {
            let blocked = if c.x < 0.0 { blocked_u } else { blocked_d };
            if !blocked {
                // Bit 9 replaces the wait bit; the car moves from the next
                // step (the dead release step); A's stop-mode bits of the
                // wait no longer apply.
                c.flags = (c.flags & !(BIT_WAIT | 1 | f::BIT_LINE)) | BIT_REL;
                if c.t_wait >= 0.0 {
                    st.stand_rel_s.push((t_frame_end - c.t_wait) * DT_S);
                    c.t_wait = -1.0;
                }
            }
        }
        let mut done = false;
        c.helped = false;
        if let Some((x, m, stamp, _)) = helper {
            put(m, c, e, leg);
            let a = agent_of(c.id);
            let before: [u32; CELLS] = core::array::from_fn(|i| x.cells.get(i));
            let (fl0, v0, l0, x0) = (c.flags, c.v, c.leader, c.x);
            done = x.r1_at(m, &|| {}, VEH, a, rec_of(c.id), e, stamp);
            cats.push(StepCat {
                id: c.id,
                base: base_cat(x, a, &before, fl0, v0, x0 >= 0.0 && x0 < bxl),
                lead: l0,
                help: x.help_of(a).0,
                x0,
            });
            if done {
                c.v = m.get_f(a + f::V);
                c.flags = m.rd(a + f::FLAGS);
                c.stuck = m.get_f(a + f::STUCK);
                c.stood = m.get_f(a + f::STOOD);
                c.g174 = m.get_f(a + f::GAP);
                c.leader = m.rd(a + f::LEADER);
                c.trip = m.get_f(rec_of(c.id) + f::REC_TRIP);
                helped.push(c.id);
                c.helped = true;
                if let (_, Some(r)) = x.help_of(a)
                    && c.leader != u32::MAX
                {
                    leads.push((c.id, (c.leader, r)));
                }
            }
        }
        if !done {
            World::speed_rule(c, h);
        }
        // The snap and the wait bit.
        if c.flags & 1 != 0 && c.v <= 0.5 {
            c.v = 0.0;
            if c.flags & f::BIT_LINE != 0 && c.g174 < 0.5 {
                if c.flags & BIT_WAIT == 0 && c.t_wait < 0.0 {
                    c.t_wait = t_frame_end;
                }
                c.flags |= BIT_WAIT;
            }
        }
        let ds = h * c.v;
        if let Some((x, m, _, _)) = helper {
            let a = agent_of(c.id);
            m.f(a + f::V, c.v);
            x.r2(m, a);
            c.v = m.get_f(a + f::V);
        }
        let x0 = c.x;
        c.x += ds;
        if x0 < 0.0 && c.x >= 0.0 {
            // The crossing: flags and v as the counter reads them.
            crossed.push((c.id, c.flags, c.v));
            let frac = if ds > 0.0 { f64::from(-x0 / ds) } else { 1.0 };
            st.t_stamp.push(t_frame_end);
            st.t_true.push(t_frame_end - f64::from(h) * (1.0 - frac));
            st.t_frame.push((w.t, c.id));
            if let Some((x, _, _, _)) = helper {
                let (cat, _) = x.help_of(agent_of(c.id));
                st.cat[cat] += 1;
                let run = c.flags & (1 | f::BIT_LINE) != 0 && c.v > 0.5;
                if run {
                    st.cat_runs[cat] += 1;
                }
            }
            c.flags = (c.flags | BIT_BOX) & !(1 | f::BIT_LEADER | f::BIT_LINE | BIT_WAIT | BIT_REL);
        }
        if c.x >= w.scn.bx {
            c.flags &= !BIT_BOX;
        }
    }
    // §36.57: the stands since the car ahead crossed, read at the crossing;
    // then every approach car starts again; then this step's stands.
    for &(id, _, _) in &crossed {
        if let Some(c) = w.cars.iter().find(|c| c.id == id) {
            if c.stood_head {
                if c.rel_since {
                    st.stand_head_rel += 1;
                } else {
                    st.stand_head_norel += 1;
                }
            } else if c.stood_follow {
                st.stand_follow += 1;
            }
        }
    }
    if !crossed.is_empty() {
        for c in w.cars.iter_mut().filter(|c| c.x < 0.0) {
            (c.stood_head, c.stood_follow, c.rel_since) = (false, false, false);
        }
    }
    let head_x = w
        .cars
        .iter()
        .filter(|c| c.x < 0.0)
        .map(|c| c.x)
        .fold(f32::MIN, f32::max);
    for c in w.cars.iter_mut().filter(|c| c.x < 0.0) {
        if c.v == 0.0 {
            if c.x == head_x {
                c.stood_head = true;
            } else {
                c.stood_follow = true;
            }
        }
        if c.flags & BIT_REL != 0 {
            c.rel_since = true;
        }
    }
    // Crossing statistics, gap at the line.
    for &(id, fl, v) in &crossed {
        let cl = crate::crossing::class_of(fl);
        st.cross += 1;
        st.class[cl] += 1;
        let run = fl & (1 | f::BIT_LINE) != 0 && v > 0.5;
        if run {
            st.runs[cl] += 1;
        }
        if run && v > 100.0 {
            st.fast[cl] += 1;
        }
        if fl & (1 | f::BIT_LINE) != 0 && v <= 0.5 {
            st.slow_bound += 1;
        }
        if v.is_finite() {
            st.vsum[cl] += f64::from(v);
        }
        let me = w.cars.iter().find(|c| c.id == id).map_or(0.0, |c| c.x);
        let ahead = w
            .cars
            .iter()
            .filter(|c| c.x > me)
            .map(|c| c.x)
            .fold(f32::MAX, f32::min);
        if ahead < f32::MAX {
            let g = (ahead - L) - me;
            st.gap_sum += f64::from(g);
            st.gap_n += 1;
            st.gap_min = st.gap_min.min(g);
        }
    }
    // Leave the model at the exit line.
    let xd = w.scn.xd;
    let mut k = 0;
    while k < w.cars.len() {
        if w.cars[k].x >= xd {
            let id = w.cars[k].id;
            if let Some(&(_, t0)) = w.spawn_t.iter().find(|(i, _)| *i == id) {
                st.done += 1;
                st.trip_sum += t_frame_end - t0;
            }
            w.cars.swap_remove(k);
        } else {
            k += 1;
        }
    }
    // Smallest bumper gap within a lane (approach; exit link).
    for lane in [w.order(|c| c.x < 0.0), w.order(|c| c.x >= w.scn.bx)] {
        for p in lane.windows(2) {
            let g = (w.cars[p[0]].x - L) - w.cars[p[1]].x;
            st.min_bumper = st.min_bumper.min(g);
        }
    }
    // §36.46: along the whole axis, box cars included.
    for p in w.order(|_| true).windows(2) {
        let g = (w.cars[p[0]].x - L) - w.cars[p[1]].x;
        st.min_bumper_all = st.min_bumper_all.min(g);
    }
    (helped, crossed, leads, cats)
}

/// Runs one arm of `scn`; for the helper arm `rules` are the micro
/// step's rule bits ([`MicroConfig::rules`]).
pub(super) fn run_arm(scn: Scn, arm: Arm, rules: u32) -> (Stats, [u64; CELLS]) {
    run_arm_with(scn, arm, rules, StartMode::Off, false)
}

/// [`run_arm_with`] with an oracle (§36.48): the car-steps of the
/// categories `oracle` takes ([`k_name`] index → `true`) get the fine
/// step's result from the same state (the car's whole state and its
/// crossing).
pub(super) fn run_arm_with(
    scn: Scn,
    arm: Arm,
    rules: u32,
    start: StartMode,
    env: bool,
) -> (Stats, [u64; CELLS]) {
    run_arm_oracle(scn, arm, rules, start, env, &|_| false)
}

/// [`run_arm`] with the standing start's mode (§36.48: the live set of run
/// MSO2 has it on).
pub(super) fn run_arm_oracle(
    scn: Scn,
    arm: Arm,
    rules: u32,
    start: StartMode,
    env: bool,
    oracle: &dyn Fn(usize) -> bool,
) -> (Stats, [u64; CELLS]) {
    let x = micro!();
    let m = FakeMem::default();
    m.f(VEH + f::VEH_H, H);
    m.f(VEH + f::VEH_G, G);
    m.wr(VEH + 0xc, TRIPS);
    m.wr(TRIPS + 0x14, RC);
    x.arm(&MicroConfig {
        mode: MicroMode::On,
        target: 1.0 / 90.0,
        horizon: false,
        start,
        ..MicroConfig::OFF
    });
    x.state.rules.store(rules, Ordering::Relaxed);
    x.state.horizon.store(u32::from(env), Ordering::Relaxed);
    let mut w = World::new(scn);
    let mut st = Stats::new();
    let mut stamp = 1u32;
    let used = RefCell::new(Vec::new());
    let hp = H / KK as f32;
    while w.t < f64::from(scn.dur) {
        w.spawn();
        let t_end = w.t + f64::from(H);
        match arm {
            Arm::Fine => {
                let mut t = w.t;
                for j in 0..KK {
                    w.t_sub = t;
                    let te = t + f64::from(hp);
                    // The signal is the frame's: keep w.t at the frame start.
                    let _ = game_step(&mut w, hp, te, j == 0, &mut st, None, true);
                    t = te;
                }
            }
            Arm::Coarse => {
                w.t_sub = w.t;
                let _ = game_step(&mut w, H, t_end, true, &mut st, None, false);
            }
            Arm::Helper => {
                // Fine from the same state, for the physical comparison.
                w.env = env;
                w.t_sub = w.t;
                let mut wf = w.clone();
                wf.env = false;
                let mut sf = Stats::new();
                let mut fcross = Vec::new();
                // §36.48: the cars the fine step binds (bit 0) on some small
                // step, and whether the first line's blocked state changes
                // between its small steps (exit-clear on the committed state).
                let mut fbound: Vec<u32> = Vec::new();
                let fb0 = wf.red_u() || !wf.exit_clear() || wf.rblocked();
                let mut line_changed = false;
                for jf in 0..KK {
                    wf.t_sub = w.t + f64::from(hp) * f64::from(jf);
                    line_changed |= (wf.red_u() || !wf.exit_clear() || wf.rblocked()) != fb0;
                    let (_, c, _, _) = game_step(&mut wf, hp, t_end, false, &mut sf, None, true);
                    fcross.extend(c);
                    fbound.extend(wf.cars.iter().filter(|c| c.flags & 1 != 0).map(|c| c.id));
                }
                // §36.48: coarse from the same state (what a car-step left to
                // the game costs).
                let mut wc = w.clone();
                wc.env = false;
                let mut sc = Stats::new();
                let _ = game_step(&mut wc, H, t_end, false, &mut sc, None, false);
                let blocked0 = w.red_u() || !w.exit_clear() || w.rblocked();
                stamp += 1;
                let (helped, crossed, lead_of, cats) = game_step(
                    &mut w,
                    H,
                    t_end,
                    true,
                    &mut st,
                    Some((&x, &m, stamp, &used)),
                    false,
                );
                for id in &helped {
                    if let Some((l, r)) = lead_of.iter().find(|(i, _)| i == id).map(|(_, x)| *x) {
                        let pos =
                            |ww: &World, i: u32| ww.cars.iter().find(|c| c.id == i).map(|c| c.x);
                        if let (Some(fx), Some(lx), Some(ffx), Some(flx)) =
                            (pos(&w, *id), pos(&w, l), pos(&wf, *id), pos(&wf, l))
                        {
                            let g = ((lx - fx) - G) - L;
                            let gf = ((flx - ffx) - G) - L;
                            st.lead_min[r] = st.lead_min[r].min(g);
                            st.lead_min_fine[r] = st.lead_min_fine[r].min(gf);
                        }
                    }
                    let (Some(a), Some(b)) = (
                        w.cars.iter().find(|c| c.id == *id),
                        wf.cars.iter().find(|c| c.id == *id),
                    ) else {
                        continue;
                    };
                    let dx = a.x - b.x;
                    st.fid_n += 1;
                    st.fid_dx += f64::from(dx.abs());
                    st.fid_dv += f64::from((a.v - b.v).abs());
                    st.fid_max = st.fid_max.max(dx);
                    st.fid_min = st.fid_min.min(dx);
                }
                for &(id, fl, _) in &crossed {
                    match fcross.iter().find(|c| c.0 == id) {
                        None => {
                            if helped.contains(&id) {
                                st.pass_held += 1;
                                if blocked0 {
                                    st.pass_held_blocked += 1;
                                }
                            }
                        }
                        Some(&(_, ffl, _)) => {
                            let hb = fl & (1 | f::BIT_LINE) != 0;
                            let fb = ffl & (1 | f::BIT_LINE) != 0;
                            if hb && !fb {
                                st.label_bound_free += 1;
                            }
                            if fb && !hb {
                                st.label_free_bound += 1;
                            }
                        }
                    }
                }
                for &(id, _, _) in &fcross {
                    if helped.contains(&id) && !crossed.iter().any(|c| c.0 == id) {
                        st.held_pass += 1;
                    }
                }
                // §36.48: every car-step by category, helper and coarse
                // against fine from here.
                for sc in &cats {
                    let k = match sc.base {
                        K_FREE if fbound.contains(&sc.id) => K_FREE_BINDS,
                        K_FREE_LINE if fbound.contains(&sc.id) => K_FREE_LINE_BINDS,
                        K_LINE if line_changed && sc.x0 < 0.0 => K_LINE_CHANGED,
                        b if (K_LEAD..K_NOBIND).contains(&b)
                            && crossed.iter().any(|c| c.0 == sc.lead) =>
                        {
                            K_LEAD_CROSSES
                        }
                        b => b,
                    };
                    let find =
                        |ww: &World| ww.cars.iter().find(|c| c.id == sc.id).map(|c| (c.x, c.v));
                    let (Some((xh, vh)), Some((xf, vf)), Some((xc, vc))) =
                        (find(&w), find(&wf), find(&wc))
                    else {
                        continue;
                    };
                    let (dx, dv, cdx, cdv) = (xh - xf, vh - vf, xc - xf, vc - vf);
                    st.kerr[k].add(dx, dv, cdx, cdv);
                    st.kind_err[sc.help.min(HELP_CATS - 1)].add(dx, dv, cdx, cdv);
                    if oracle(k) {
                        // The fine step's result for this car-step: its
                        // state, and its crossing on the frame clock.
                        let fc = wf.cars.iter().find(|c| c.id == sc.id).cloned();
                        if let (Some(fc), Some(hc)) =
                            (fc, w.cars.iter_mut().find(|c| c.id == sc.id))
                        {
                            let helped = hc.helped;
                            *hc = Car { helped, ..fc };
                        }
                        let h_cross = crossed.iter().any(|c| c.0 == sc.id);
                        let f_cross = fcross.iter().any(|c| c.0 == sc.id);
                        if h_cross && !f_cross {
                            if let Some(p) = st.t_frame.iter().rposition(|c| c.1 == sc.id) {
                                st.t_frame.remove(p);
                            }
                        } else if f_cross && !h_cross {
                            st.t_frame.push((w.t, sc.id));
                        }
                    }
                }
            }
        }
        w.t = t_end;
    }
    let mut cells = [0u64; CELLS];
    for (d, c) in cells.iter_mut().zip(&x.cells.cells) {
        *d = u64::from(c.load(Ordering::Relaxed));
    }
    (st, cells)
}

/// The scenarios of the table.
pub(super) fn scenarios(seed: u64) -> [Scn; 6] {
    let base = Scn {
        name: "signal, free exit, exit stepped after",
        exit_first: false,
        spill: false,
        xd: BX0 + 400.0,
        cyc: 0.5,
        green: 0.25,
        off: 0.0,
        cyc_d: 0.5,
        green_d: 0.25,
        off_d: 0.2,
        q: 4.5,
        dur: 40.0,
        seed,
        link0: -600.0,
        bx: BX0,
        stock_room: false,
        rear: 0.0,
        rblock: false,
    };
    [
        base,
        Scn {
            name: "signal, free exit, exit stepped first",
            exit_first: true,
            ..base
        },
        Scn {
            name: "signal + spillback (exit clear, downstream signal at 60 m)",
            spill: true,
            xd: BX0 + 60.0,
            q: 3.5,
            ..base
        },
        Scn {
            name: "spillback, exit stepped first",
            spill: true,
            exit_first: true,
            xd: BX0 + 60.0,
            q: 3.5,
            ..base
        },
        Scn {
            name: "short links (approach 150 m, box 10 m, exit 80 m), exit stepped after",
            link0: -150.0,
            bx: 10.0,
            xd: 90.0,
            q: 4.0,
            ..base
        },
        Scn {
            name: "short links, exit stepped first",
            link0: -150.0,
            bx: 10.0,
            xd: 90.0,
            q: 4.0,
            exit_first: true,
            ..base
        },
    ]
}

/// §36.48: the scenarios of the audit: those of the table plus one with
/// long queues (a long red and a heavy demand), where most car-steps are
/// standing followers, as live.
pub(super) fn scenarios48(seed: u64) -> Vec<Scn> {
    let mut v = scenarios(seed).to_vec();
    v.push(Scn {
        name: "queues (approach 1500 m, cycle 120 s, green 30 %, demand 4/dt), exit stepped after",
        cyc: 1.0,
        green: 0.3,
        q: 4.0,
        link0: -1500.0,
        ..scenarios(seed)[0]
    });
    v
}

/// §36.48: headways on the frame clock (each crossing stamped with the
/// start of its coarse frame): share under 30 s and the counts at 0, 1, 2
/// and 3 frames.
pub(super) fn frame_headways(t: &[(f64, u32)]) -> (f64, [u64; 4], usize) {
    let mut t: Vec<f64> = t.iter().map(|x| x.0).collect();
    t.sort_by(f64::total_cmp);
    let hs: Vec<u64> = t
        .windows(2)
        .map(|p| ((p[1] - p[0]) / f64::from(H)).round() as u64)
        .collect();
    let mut by = [0u64; 4];
    for &n in &hs {
        if let Some(b) = by.get_mut(n as usize) {
            *b += 1;
        }
    }
    let short = hs
        .iter()
        .filter(|&&n| (n as f64) * f64::from(H) * DT_S < 30.0)
        .count();
    (pct(short as u64, hs.len() as u64), by, hs.len())
}

fn pct(n: u64, d: u64) -> f64 {
    if d == 0 {
        0.0
    } else {
        100.0 * n as f64 / d as f64
    }
}

/// Headways from crossing times (dt): share under 30 s, mean short (s),
/// share 9–13 s of the short ones, by coarse steps between (0, 1, 2, 3,
/// more) of the short ones.
pub(super) fn headways(t: &[f64]) -> (f64, f64, f64, [u64; 5], usize) {
    let mut t = t.to_vec();
    t.sort_by(f64::total_cmp);
    let hs: Vec<f64> = t.windows(2).map(|p| (p[1] - p[0]) * DT_S).collect();
    let short: Vec<f64> = hs.iter().copied().filter(|&x| x < 30.0).collect();
    let mut by = [0u64; 5];
    let hstep = f64::from(H) * DT_S;
    for &x in &short {
        let n = ((x / hstep) + 1e-6).floor() as usize;
        by[n.min(4)] += 1;
    }
    let band = short.iter().filter(|&&x| (9.0..13.0).contains(&x)).count();
    (
        pct(short.len() as u64, hs.len() as u64),
        if short.is_empty() {
            0.0
        } else {
            short.iter().sum::<f64>() / short.len() as f64
        },
        pct(band as u64, short.len() as u64),
        by,
        hs.len(),
    )
}

pub(super) fn report(label: &str, s: &Stats, cells: Option<&[u64; CELLS]>) -> String {
    use core::fmt::Write;
    let mut o = String::new();
    let p = &s.probe;
    let _ = write!(
        o,
        "{label:<14} lead calls {:>6}: inside {:>5.2} % [{} {} {} {}], overlap {:>5.2} % [{} {} {} {} {}]",
        p.calls,
        pct(p.inside, p.calls),
        p.in_bins[0],
        p.in_bins[1],
        p.in_bins[2],
        p.in_bins[3],
        pct(p.over, p.calls),
        p.over_bins[0],
        p.over_bins[1],
        p.over_bins[2],
        p.over_bins[3],
        p.over_bins[4],
    );
    let by = |o: &mut String, e: usize, hl: usize, name: &str| {
        let b = p.by[e][hl];
        let _ = write!(
            o,
            " {name} {} ({:.2} / {:.2} %)",
            b[0],
            pct(b[1], b[0]),
            pct(b[2], b[0])
        );
    };
    o.push_str("; by place (inside / overlap):");
    by(&mut o, 0, 0, "approach");
    by(&mut o, 0, 1, "approach helped");
    by(&mut o, 1, 0, "exit");
    by(&mut o, 1, 1, "exit helped");
    if s.probe_all.calls > 0 {
        let q = &s.probe_all;
        let _ = write!(
            o,
            "; every small step {}: inside {:.2} % [{} {} {} {}], overlap {:.2} %",
            q.calls,
            pct(q.inside, q.calls),
            q.in_bins[0],
            q.in_bins[1],
            q.in_bins[2],
            q.in_bins[3],
            pct(q.over, q.calls)
        );
    }
    let fast: u64 = s.fast.iter().sum();
    let runs: u64 = s.runs.iter().sum();
    let _ = write!(
        o,
        "\n{:14} crossings {}: bit 4 {:.1} %, bit 0+2 {:.1} %, bit 0 only {:.1} %, free {:.1} %; runs {} (fast {} = {:.1} per 1000; bit 4 fast {}); bound at v <= 0.5: {}; mean v [{:.0} {:.0} {:.0} {:.0}]",
        "",
        s.cross,
        pct(s.class[0], s.cross),
        pct(s.class[1], s.cross),
        pct(s.class[2], s.cross),
        pct(s.class[3], s.cross),
        runs,
        fast,
        1000.0 * fast as f64 / s.cross.max(1) as f64,
        s.fast[0],
        s.slow_bound,
        s.vsum[0] / s.class[0].max(1) as f64,
        s.vsum[1] / s.class[1].max(1) as f64,
        s.vsum[2] / s.class[2].max(1) as f64,
        s.vsum[3] / s.class[3].max(1) as f64,
    );
    let (sh, mean, band, by, n) = headways(&s.t_stamp);
    let (sh2, mean2, band2, _, _) = headways(&s.t_true);
    let _ = write!(
        o,
        "\n{:14} headways {n}: stamped < 30 s {sh:.1} %, mean short {mean:.2} s, 9-13 s {band:.1} %, by coarse steps [0 {} 1 {} 2 {} 3 {} 4+ {}]; true time < 30 s {sh2:.1} %, mean short {mean2:.2} s, 9-13 s {band2:.1} %; gap at the line mean {:.2} m min {:.2}; min bumper {:.2} m; trips {} mean {:.3} dt",
        "",
        by[0],
        by[1],
        by[2],
        by[3],
        by[4],
        s.gap_sum / s.gap_n.max(1) as f64,
        s.gap_min,
        s.min_bumper,
        s.done,
        s.trip_sum / s.done.max(1) as f64,
    );
    if let Some(c) = cells {
        let _ = write!(
            o,
            "\n{:14} vs fine from here: {} helped car-steps, mean |dx| {:.3} m, dx [{:.2}, {:.2}] m, mean |dv| {:.2}; crosses where fine holds {} (line blocked {}), holds where fine crosses {}; crosses bound where fine crosses free {}, the reverse {}",
            "",
            s.fid_n,
            s.fid_dx / s.fid_n.max(1) as f64,
            s.fid_min,
            s.fid_max,
            s.fid_dv / s.fid_n.max(1) as f64,
            s.pass_held,
            s.pass_held_blocked,
            s.held_pass,
            s.label_bound_free,
            s.label_free_bound,
        );
        let _ = write!(
            o,
            "\n{:14} selected leader {} line {} block {}; leader known {} wall: none {} not ahead {} not stepped {} lane {}; kinds",
            "",
            c[C_SEL],
            c[C_SEL + 1],
            c[C_SEL + 2],
            c[C_LEAD_KNOWN],
            c[C_LEAD_NONE],
            c[C_LEAD_NOT_AHEAD],
            c[C_LEAD_NOT_STEPPED],
            c[C_LEAD_LANE],
        );
        for (k, name) in KIND_NAMES.iter().enumerate() {
            let _ = write!(o, " {name} {}", c[C_KIND + k]);
        }
        let _ = write!(
            o,
            " ; stale {} record used {}; binding ended inside the step: leader out of reach {}; flags written {}",
            c[C_LEAD_STALE], c[C_LEAD_PATH], c[C_END], c[C_FLAGS]
        );
        let _ = write!(
            o,
            "; smallest end gap to the bound leader (helper / fine from here):"
        );
        for (k, name) in LEAD_NAMES.iter().enumerate() {
            if s.lead_min[k] < f32::MAX {
                let _ = write!(
                    o,
                    " {name} {:.2} / {:.2}",
                    s.lead_min[k], s.lead_min_fine[k]
                );
            }
        }
        let _ = write!(o, "; crossings by category (runs):");
        for (k, name) in HELP_CAT_NAMES.iter().enumerate() {
            let _ = write!(o, " {name} {} ({})", s.cat[k], s.cat_runs[k]);
        }
    }
    o
}

/// Every arm of every scenario, summed over `seeds`.
pub(super) fn table(seeds: &[u64], helper_rules: &[(&str, u32)]) -> String {
    let mut out = String::new();
    for si in 0..scenarios(1).len() {
        let name = scenarios(1)[si].name;
        out.push_str(&format!("\n=== {name} (seeds {seeds:?}) ===\n"));
        let mut arms: Vec<(String, Arm, u32)> = vec![("fine".into(), Arm::Fine, 0)];
        for (n, r) in helper_rules {
            arms.push(((*n).into(), Arm::Helper, *r));
        }
        arms.push(("coarse".into(), Arm::Coarse, 0));
        for (label, arm, rules) in arms {
            let mut tot = Stats::new();
            let mut cells = [0u64; CELLS];
            for &seed in seeds {
                let (s, c) = run_arm(scenarios(seed)[si], arm, rules);
                merge(&mut tot, &s);
                for (a, b) in cells.iter_mut().zip(c) {
                    *a += b;
                }
            }
            out.push_str(&report(
                &label,
                &tot,
                (arm == Arm::Helper).then_some(&cells),
            ));
            out.push('\n');
        }
    }
    out
}

pub(super) fn merge(a: &mut Stats, b: &Stats) {
    let pm = |a: &mut Probe, b: &Probe| {
        for (x, y) in
            a.by.iter_mut()
                .flatten()
                .flatten()
                .zip(b.by.iter().flatten().flatten())
        {
            *x += y;
        }
        a.calls += b.calls;
        a.inside += b.inside;
        a.over += b.over;
        for (x, y) in a.look.iter_mut().flatten().zip(b.look.iter().flatten()) {
            *x += y;
        }
        for (x, y) in a.in_bins.iter_mut().zip(b.in_bins) {
            *x += y;
        }
        for (x, y) in a.over_bins.iter_mut().zip(b.over_bins) {
            *x += y;
        }
    };
    pm(&mut a.probe, &b.probe);
    pm(&mut a.probe_all, &b.probe_all);
    a.cross += b.cross;
    for i in 0..4 {
        a.class[i] += b.class[i];
        a.runs[i] += b.runs[i];
        a.fast[i] += b.fast[i];
        a.vsum[i] += b.vsum[i];
    }
    a.slow_bound += b.slow_bound;
    // Offset each run's times so that headways never span two runs.
    let off = a.t_stamp.iter().copied().fold(0.0, f64::max) + 1000.0;
    a.t_stamp.extend(b.t_stamp.iter().map(|t| t + off));
    a.t_true.extend(b.t_true.iter().map(|t| t + off));
    let off_f = a.t_frame.iter().map(|x| x.0).fold(0.0, f64::max) + 1000.0;
    a.t_frame
        .extend(b.t_frame.iter().map(|&(t, id)| (t + off_f, id)));
    a.gap_sum += b.gap_sum;
    a.gap_n += b.gap_n;
    a.gap_min = a.gap_min.min(b.gap_min);
    for i in 0..HELP_CATS {
        a.cat[i] += b.cat[i];
        a.cat_runs[i] += b.cat_runs[i];
    }
    a.fid_n += b.fid_n;
    a.fid_dx += b.fid_dx;
    a.fid_dv += b.fid_dv;
    a.fid_max = a.fid_max.max(b.fid_max);
    a.fid_min = a.fid_min.min(b.fid_min);
    a.pass_held += b.pass_held;
    a.pass_held_blocked += b.pass_held_blocked;
    a.held_pass += b.held_pass;
    a.label_bound_free += b.label_bound_free;
    a.label_free_bound += b.label_free_bound;
    a.min_bumper = a.min_bumper.min(b.min_bumper);
    a.min_bumper_all = a.min_bumper_all.min(b.min_bumper_all);
    for k in 0..LEADS {
        a.lead_min[k] = a.lead_min[k].min(b.lead_min[k]);
        a.lead_min_fine[k] = a.lead_min_fine[k].min(b.lead_min_fine[k]);
    }
    a.done += b.done;
    a.trip_sum += b.trip_sum;
    a.kerr.resize(KCATS, CatErr::default());
    a.kind_err.resize(HELP_CATS, CatErr::default());
    for (x, y) in a.kerr.iter_mut().zip(&b.kerr) {
        x.merge(y);
    }
    for (x, y) in a.kind_err.iter_mut().zip(&b.kind_err) {
        x.merge(y);
    }
    a.stand_head_norel += b.stand_head_norel;
    a.stand_head_rel += b.stand_head_rel;
    a.stand_follow += b.stand_follow;
    a.stand_rel_s.extend_from_slice(&b.stand_rel_s);
}

/// The table of §36.45 (prints; `--ignored --nocapture`).
#[test]
#[ignore = "model experiment: prints the table of 36.45 (about 30 s in debug)"]
fn model_table() {
    let t = table(
        &[11, 12, 13],
        &[
            ("helper before", 0),
            ("+gen", RULE_GEN),
            ("+path", RULE_GEN | RULE_PATH),
            ("+other", RULE_GEN | RULE_PATH | RULE_OTHER),
            ("+flags", RULE_GEN | RULE_PATH | RULE_OTHER | RULE_FLAGS),
            ("default", RULES_DEFAULT),
            ("+predict (all)", RULES_ALL),
        ],
    );
    println!("{t}");
}

/// §36.46 D: the compact table (fine, coarse, the helper with a wall for
/// a leader stepped later, with `other`, with `predict`), one markdown row
/// per scenario and arm.
pub(super) fn table46(seeds: &[u64]) -> String {
    use core::fmt::Write;
    let arms: [(&str, Arm, u32); 5] = [
        ("fine", Arm::Fine, 0),
        ("coarse", Arm::Coarse, 0),
        ("helper, wall (gen,path,flags)", Arm::Helper, RULES_DEFAULT),
        (
            "helper, +other",
            Arm::Helper,
            RULE_GEN | RULE_PATH | RULE_OTHER | RULE_FLAGS,
        ),
        ("helper, predict (all)", Arm::Helper, RULES_ALL),
    ];
    let mut o = String::from(
        "| scenario | arm | headway < 30 s stamped: share, mean | true time: share, mean | short ones by coarse steps between [0 1 2 3 4+] (stamped) | min bumper gap lanes / whole axis (m) | crossings bit 4 / bit 0+2 / bit 0 / free (%) | look-ahead, link follower: calls, inside %, overlap % | box follower: calls, inside %, overlap % | predicted link / box / bound, walls | vs fine from here: mean abs dx (m) |\n|---|---|---|---|---|---|---|---|---|---|---|\n",
    );
    for si in 0..scenarios(1).len() {
        let name = scenarios(1)[si].name;
        for (label, arm, rules) in arms {
            let mut tot = Stats::new();
            let mut cells = [0u64; CELLS];
            for &seed in seeds {
                let (st, c) = run_arm(scenarios(seed)[si], arm, rules);
                merge(&mut tot, &st);
                for (a, b) in cells.iter_mut().zip(c) {
                    *a += b;
                }
            }
            let (sh, mean, _, by, _) = headways(&tot.t_stamp);
            let (sh2, mean2, _, _, _) = headways(&tot.t_true);
            let lk = |i: usize| {
                let b = tot.probe.look[i];
                format!("{}, {:.2}, {:.2}", b[0], pct(b[1], b[0]), pct(b[2], b[0]))
            };
            let walls: u64 = (0..super::super::predict::WALLS)
                .map(|w| cells[C_PR_WALL + w])
                .sum();
            let pred = if arm == Arm::Helper {
                format!(
                    "{} / {} / {}, {walls}",
                    cells[C_PR_KIND],
                    cells[C_PR_KIND + 1],
                    cells[C_PR_KIND + 2]
                )
            } else {
                String::new()
            };
            let fid = if arm == Arm::Helper {
                format!("{:.3}", tot.fid_dx / tot.fid_n.max(1) as f64)
            } else {
                String::new()
            };
            let c = tot.cross.max(1);
            let _ = writeln!(
                o,
                "| {name} | {label} | {sh:.1} %, {mean:.2} s | {sh2:.1} %, {mean2:.2} s | {} {} {} {} {} | {:.2} / {:.2} | {:.1} / {:.1} / {:.1} / {:.1} | {} | {} | {pred} | {fid} |",
                by[0],
                by[1],
                by[2],
                by[3],
                by[4],
                tot.min_bumper,
                tot.min_bumper_all,
                pct(tot.class[0], c),
                pct(tot.class[1], c),
                pct(tot.class[2], c),
                pct(tot.class[3], c),
                lk(0),
                lk(1),
            );
        }
    }
    o
}

/// The table of §36.46 (prints; `--ignored --nocapture`).
#[test]
#[ignore = "model experiment: prints the table of 36.46"]
fn model_table_46() {
    println!("{}", table46(&[11, 12, 13]));
}

/// §36.48: the audit's arms: (label, arm, rules, standing start).
pub(super) type Arm48 = (&'static str, Arm, u32, StartMode, bool);

/// §36.48: per arm, one row per scenario (headways stamped and by true
/// time, the smallest bumper gaps), then for a helper arm the error of
/// every car-step against fine from here by category, summed over the
/// scenarios and `seeds` (and the same car-steps stepped coarse).
pub(super) fn table48(seeds: &[u64], arms: &[Arm48]) -> String {
    use core::fmt::Write;
    let mut o = String::from(
        "| arm | scenario | headway < 30 s stamped: share, mean | true time: share, mean | **frame clock: share < 30 s; frames 0 / 1 / 2 / 3** | min bumper lanes / whole axis (m) | leader calls: inside -G..0 / overlap (%) | vs fine from here, helped car-steps: mean abs dx (m) |\n|---|---|---|---|---|---|---|---|\n",
    );
    let mut cat_tables = String::new();
    for &(label, arm, rules, start, env) in arms {
        let mut all = Stats::new();
        for si in 0..scenarios48(1).len() {
            let mut tot = Stats::new();
            for &seed in seeds {
                let (st, _) = run_arm_with(scenarios48(seed)[si], arm, rules, start, env);
                merge(&mut tot, &st);
            }
            let (sh, mean, _, _, _) = headways(&tot.t_stamp);
            let (sh2, mean2, _, _, _) = headways(&tot.t_true);
            let (fs, fb, _) = frame_headways(&tot.t_frame);
            let fid = if arm == Arm::Helper {
                format!("{:.3}", tot.fid_dx / tot.fid_n.max(1) as f64)
            } else {
                String::new()
            };
            let _ = writeln!(
                o,
                "| {label} | {} | {sh:.1} %, {mean:.2} s | {sh2:.1} %, {mean2:.2} s | {fs:.1} %; {} / {} / {} / {} | {:.2} / {:.2} | {:.2} / {:.2} | {fid} |",
                scenarios48(1)[si].name,
                fb[0],
                fb[1],
                fb[2],
                fb[3],
                tot.min_bumper,
                tot.min_bumper_all,
                pct(tot.probe.inside, tot.probe.calls),
                pct(tot.probe.over, tot.probe.calls),
            );
            merge(&mut all, &tot);
        }
        if arm == Arm::Helper {
            let _ = writeln!(cat_tables, "\n{}", cat_table(label, &all));
        }
    }
    o.push_str(&cat_tables);
    o
}

/// §36.48: the category table of one helper arm (every car-step).
pub(super) fn cat_table(label: &str, s: &Stats) -> String {
    use core::fmt::Write;
    let n_all: u64 = s.kerr.iter().map(|c| c.n).sum();
    let mass: f64 = s.kerr.iter().map(|c| c.adx).sum();
    let mut o = format!(
        "{label}: {n_all} car-steps, helper sum |dx| {mass:.1} m\n| category | car-steps | share | helper: mean abs dx (m), mean dx, max dx, mean abs dv | coarse from here: mean abs dx, max dx, mean abs dv | share of the helper's abs dx |\n|---|---|---|---|---|---|\n"
    );
    let row = |o: &mut String, name: &str, c: &CatErr| {
        let n = c.n.max(1) as f64;
        let _ = writeln!(
            o,
            "| {name} | {} | {:.1} % | {:.3}, {:+.3}, {:+.2}, {:.2} | {:.3}, {:+.2}, {:.2} | {:.1} % |",
            c.n,
            pct(c.n, n_all),
            c.adx / n,
            c.sdx / n,
            c.max,
            c.adv / n,
            c.cadx / n,
            c.cmax,
            c.cadv / n,
            if mass > 0.0 {
                100.0 * c.adx / mass
            } else {
                0.0
            },
        );
    };
    for (k, c) in s.kerr.iter().enumerate() {
        if c.n > 0 {
            row(&mut o, &k_name(k), c);
        }
    }
    let _ = writeln!(o, "| **by the micro step's category** | | | | | |");
    for (k, c) in s.kind_err.iter().enumerate() {
        if c.n > 0 {
            row(&mut o, HELP_CAT_NAMES[k], c);
        }
    }
    o
}

/// The live set of MSO2: `gen,path,flags,other` with the standing start.
pub(super) const RULES_MSO2: u32 = RULE_GEN | RULE_PATH | RULE_FLAGS | RULE_OTHER;

/// The audit table of §36.48 (prints; `--ignored --nocapture`).
#[test]
#[ignore = "model experiment: prints the audit table of 36.48"]
fn model_table_48() {
    println!(
        "{}",
        table48(
            &[11, 12, 13],
            &[
                ("fine", Arm::Fine, 0, StartMode::Off, false),
                ("coarse", Arm::Coarse, 0, StartMode::Off, false),
                (
                    "helper MSO2 (gen,path,flags,other), no start",
                    Arm::Helper,
                    RULES_MSO2,
                    StartMode::Off,
                    false
                ),
                (
                    "helper MSO2 (gen,path,flags,other), start",
                    Arm::Helper,
                    RULES_MSO2,
                    StartMode::On,
                    false
                ),
                (
                    "helper MSO2, start, R3 envelope",
                    Arm::Helper,
                    RULES_MSO2,
                    StartMode::On,
                    true
                ),
                (
                    "helper old all (+predict), start",
                    Arm::Helper,
                    RULES_ALL & !RULES_49,
                    StartMode::On,
                    false,
                ),
                // §36.49: the new rules, one at a time on the live set,
                // then together (lane and lanelead cannot act: the model
                // has no lane changes).
                (
                    "MSO2 + start + free (model only; refused live)",
                    Arm::Helper,
                    RULES_MSO2 | RULE_FREE,
                    StartMode::On,
                    false
                ),
                (
                    "MSO2 + start + startpredict",
                    Arm::Helper,
                    RULES_MSO2 | RULE_STARTPRED,
                    StartMode::On,
                    false,
                ),
                (
                    "MSO2 + start + lane, lanelead (no-op here)",
                    Arm::Helper,
                    RULES_MSO2 | RULE_LANE | RULE_LANELEAD,
                    StartMode::On,
                    false,
                ),
                (
                    "old all + startpredict, start",
                    Arm::Helper,
                    (RULES_ALL & !RULES_49) | RULE_STARTPRED,
                    StartMode::On,
                    false,
                ),
                (
                    "new all, start",
                    Arm::Helper,
                    RULES_ALL,
                    StartMode::On,
                    false
                ),
                (
                    "new all + free (model only; refused live), start",
                    Arm::Helper,
                    RULES_ALL | RULE_FREE,
                    StartMode::On,
                    false,
                ),
            ],
        )
    );
}

/// §36.48: the per-category comparison covers every car-step, and the
/// helped categories are never further from fine than the same car-steps
/// left coarse, summed (a quick, not ignored, check on one seed).
#[test]
fn audit_categories_cover_every_car_step() {
    let scn = scenarios(11)[0];
    let (st, cells) = run_arm_with(scn, Arm::Helper, RULES_MSO2, StartMode::On, false);
    let n: u64 = st.kerr.iter().map(|c| c.n).sum();
    let nk: u64 = st.kind_err.iter().map(|c| c.n).sum();
    assert!(n > 1000, "{n}");
    assert_eq!(n, nk);
    let helped: u64 = (0..KINDS).map(|k| cells[C_KIND + k]).sum::<u64>()
        + (0..MAX_K as usize)
            .map(|j| cells[C_ST_PIECE + j])
            .sum::<u64>();
    let helped_n: u64 = st.kind_err[1..].iter().map(|c| c.n).sum();
    // Every helped car-step is categorised (cars that left the model in
    // the step are not compared).
    assert!(
        helped_n <= helped && helped_n + 50 >= helped,
        "{helped_n} {helped}"
    );
    let h = &st.kind_err[1..];
    let (hx, cx): (f64, f64) = (
        h.iter().map(|c| c.adx).sum(),
        h.iter().map(|c| c.cadx).sum(),
    );
    assert!(hx < cx, "{hx} {cx}");
}

/// §36.48: the frame-clock share and frame counts of one helper set with
/// an oracle, summed over the scenarios and seeds.
fn oracle_row(
    seeds: &[u64],
    rules: u32,
    start: StartMode,
    oracle: &dyn Fn(usize) -> bool,
) -> (f64, [u64; 4], u64) {
    let mut all = Stats::new();
    for si in 0..scenarios48(1).len() {
        for &seed in seeds {
            let (st, _) = run_arm_oracle(
                scenarios48(seed)[si],
                Arm::Helper,
                rules,
                start,
                false,
                oracle,
            );
            merge(&mut all, &st);
        }
    }
    let (fs, fb, _) = frame_headways(&all.t_frame);
    let n: u64 = all.kerr.iter().map(|c| c.n).sum();
    (fs, fb, n)
}

/// §36.48 (the coordinator's question): does the model reproduce, on the
/// frame clock, the live shift of headways from two frames (fine) to three
/// (helper), and which category carries it: the live set (MSO2 + start)
/// with one category at a time given the fine step's result.
#[test]
#[ignore = "model experiment: the frame clock and the oracle of 36.48"]
fn model_frame_clock_oracle() {
    use core::fmt::Write;
    let seeds = [11u64, 12, 13];
    let mut o =
        String::from("| set | frame clock: share < 30 s | frames 0 / 1 / 2 / 3 |\n|---|---|---|\n");
    for (label, arm) in [("fine", Arm::Fine), ("coarse", Arm::Coarse)] {
        let mut all = Stats::new();
        for si in 0..scenarios48(1).len() {
            for &seed in &seeds {
                let (st, _) = run_arm_with(scenarios48(seed)[si], arm, 0, StartMode::Off, false);
                merge(&mut all, &st);
            }
        }
        let (fs, fb, _) = frame_headways(&all.t_frame);
        let _ = writeln!(
            o,
            "| {label} | {fs:.1} % | {} / {} / {} / {} |",
            fb[0], fb[1], fb[2], fb[3]
        );
    }
    let base = oracle_row(&seeds, RULES_MSO2, StartMode::On, &|_| false);
    let _ = writeln!(
        o,
        "| helper MSO2 + start | {:.1} % | {} / {} / {} / {} |",
        base.0, base.1[0], base.1[1], base.1[2], base.1[3]
    );
    let row = |o: &mut String, name: &str, f: &dyn Fn(usize) -> bool| {
        let r = oracle_row(&seeds, RULES_MSO2, StartMode::On, f);
        let _ = writeln!(
            o,
            "| + fine for: {name} | {:.1} % ({:+.1}) | {} / {} / {} / {} |",
            r.0,
            r.0 - base.0,
            r.1[0],
            r.1[1],
            r.1[2],
            r.1[3]
        );
    };
    row(&mut o, "every car-step", &|_| true);
    row(&mut o, "every link car-step (not box)", &|k| k != K_BOX);
    row(&mut o, "box cars", &|k| k == K_BOX);
    row(&mut o, "free at the step start (both)", &|k| {
        k == K_FREE || k == K_FREE_BINDS
    });
    row(&mut o, "free, fine binds inside", &|k| k == K_FREE_BINDS);
    row(&mut o, "helped, leader known", &|k| k == K_LEAD);
    row(&mut o, "helped, leader walls (not stepped)", &|k| {
        k == K_LEAD + 3
    });
    row(&mut o, "helped, leader crosses inside", &|k| {
        k == K_LEAD_CROSSES
    });
    row(&mut o, "helped, stop line (both)", &|k| {
        k == K_LINE || k == K_LINE_CHANGED
    });
    row(&mut o, "wait bit / released head", &|k| k == K_WAIT);
    row(&mut o, "standing followers (started or refused)", &|k| {
        k == K_STARTED || (K_ST_EXCL..K_FREE).contains(&k)
    });
    row(&mut o, "standing followers refused", &|k| {
        (K_ST_EXCL..K_FREE).contains(&k)
    });
    row(&mut o, "standing, not a follower", &|k| k == K_STAND_OTHER);
    println!("{o}");
}

/// §36.56: the spillback scenarios with the stock exit room (a stopped B*
/// at the tail of the exit lane's queue), the exit link stepped after and
/// before the approach in pass C.
pub(super) fn scenarios54(seed: u64) -> [Scn; 2] {
    let ev = |k: &str, d: f32| {
        std::env::var(k)
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(d)
    };
    // A 30 m exit link (about four cars) whose downstream signal is red
    // 80 % of a 60 s cycle, a heavy steady demand with the first signal
    // always green: the exit lane fills, spills back over the box, and its
    // queue starts at the downstream green, inside a frame. The rear
    // offset L/2 [I] makes a moving footprint (L − rear + G = 5.1 m)
    // shorter than the jam spacing (L + G = 7.2 m), so the tail's flip can
    // open the room (with rear 0 it never can: only departures do).
    let base = Scn {
        name: "spillback (stock exit room, B*, rear L/2): the exit lane's queue starts inside the frame, exit stepped after",
        spill: true,
        stock_room: true,
        rear: ev("R54", L / 2.0),
        xd: BX0 + ev("X54", 30.0),
        q: ev("Q54", 12.0),
        green_d: ev("GD54", 0.2),
        off_d: ev("OD54", 0.0),
        green: ev("GU54", 0.5),
        ..scenarios(seed)[0]
    };
    [
        base,
        Scn {
            name: "the same, exit stepped first",
            exit_first: true,
            ..base
        },
    ]
}

/// §36.56: the arms of the table (label, arm, rules, start).
fn arms54() -> Vec<(&'static str, Arm, u32, StartMode)> {
    let live = parse_rules(crate::step_fix::LEVEL_RULES).expect("the live set parses");
    vec![
        ("fine", Arm::Fine, 0, StartMode::Off),
        ("coarse", Arm::Coarse, 0, StartMode::Off),
        ("live set", Arm::Helper, live, StartMode::On),
        (
            "live + noline",
            Arm::Helper,
            live | RULE_NOLINE,
            StartMode::On,
        ),
        (
            "live + redline",
            Arm::Helper,
            live | RULE_REDLINE,
            StartMode::On,
        ),
        (
            "live + unblock",
            Arm::Helper,
            live | RULE_UNBLOCK,
            StartMode::On,
        ),
        (
            "live + unblock + redline",
            Arm::Helper,
            live | RULE_UNBLOCK | RULE_REDLINE,
            StartMode::On,
        ),
    ]
}

/// §36.56: per arm and scenario, the frame-clock headways, the smallest
/// bumper gaps, the crossings and (helper) the rule's counts; returns the
/// table and, per scenario, the smallest bumper gaps of the live set and
/// of `live + unblock`.
/// Per scenario: the smallest bumper gaps (lanes, whole axis) of the live
/// set and of `live + unblock`.
pub(super) type Bump54 = ((f32, f32), (f32, f32));

#[allow(clippy::needless_range_loop)]
pub(super) fn table54(seeds: &[u64]) -> (String, Vec<Bump54>) {
    use core::fmt::Write;
    let mut o = String::from(
        "| arm | scenario | frame clock: share < 30 s; frames 0 / 1 / 2 / 3 | min bumper lanes / whole axis (m) | crossings | unblock: records at R1, released (followed B*), beyond, guard reach |\n|---|---|---|---|---|---|\n",
    );
    let mut bump = vec![((0.0f32, 0.0f32), (0.0f32, 0.0f32)); 2];
    let mut lines = String::new();
    for (label, arm, rules, start) in arms54() {
        for si in 0..2 {
            let mut tot = Stats::new();
            let mut cells = [0u64; CELLS];
            for &seed in seeds {
                let (st, c) = run_arm_with(scenarios54(seed)[si], arm, rules, start, false);
                merge(&mut tot, &st);
                for (d, x) in cells.iter_mut().zip(c) {
                    *d += x;
                }
            }
            let (fs, fb, _) = frame_headways(&tot.t_frame);
            let ub = if rules & RULE_UNBLOCK != 0 {
                format!(
                    "{}, {} ({}), {}, {}",
                    cells[C_UB_REC],
                    cells[C_UB_RELEASED],
                    cells[C_UB_FOLLOW],
                    cells[C_UB_BEYOND],
                    cells[C_UB_GUARD + super::super::unblock::Guard::Reach as usize],
                )
            } else {
                String::new()
            };
            let _ = writeln!(
                o,
                "| {label} | {} | {fs:.1} %; {} / {} / {} / {} | {:.2} / {:.2} | {} | {ub} |",
                scenarios54(1)[si].name,
                fb[0],
                fb[1],
                fb[2],
                fb[3],
                tot.min_bumper,
                tot.min_bumper_all,
                tot.cross,
            );
            if label == "live set" {
                bump[si].0 = (tot.min_bumper, tot.min_bumper_all);
            }
            if rules & RULE_UNBLOCK != 0 {
                let snap = MicroSnapshot {
                    cells,
                    ..MicroSnapshot::default()
                };
                let _ = writeln!(
                    lines,
                    "\n{label}, {}: micro_step unblock: {}",
                    scenarios54(1)[si].name,
                    super::super::unblock::UnblockLine(&snap)
                );
            }
            if label == "live + unblock" {
                bump[si].1 = (tot.min_bumper, tot.min_bumper_all);
            }
        }
    }
    o.push_str(&lines);
    (o, bump)
}

/// §36.56 item 3: the table (prints) and the smallest bumper gap: with
/// `unblock` it does not fall below the live set's.
#[test]
#[ignore = "model experiment: prints the table of 36.56"]
fn model_table_54() {
    let (t, bump) = table54(&[11, 12, 13]);
    println!("{t}");
    for ((live, ub), si) in bump.iter().zip(0..) {
        assert!(
            ub.0 >= live.0 - 1e-3 && ub.1 >= live.1 - 1e-3,
            "scenario {si}: smallest bumper gap fell: {ub:?} < {live:?}"
        );
    }
}

/// §36.57: the scenarios of the `rollhold` table: §36.56's spillback, and
/// a signal with blocks of a random 1 to 12 s (read at each car step, so
/// the fine step sees them end inside a frame) on top of its 60 s cycle
/// with a 30 s green, so that they meet the slow cars of a discharging
/// queue. (Blocks alone on an always green light make no car stand in any
/// arm: at 2.5 m/s and 0.125 m/s² no car comes to rest within 12 s.)
pub(super) fn scenarios57(seed: u64) -> [Scn; 2] {
    [
        scenarios54(seed)[0],
        Scn {
            name: "signal (60 s cycle, 30 s green) plus random blocks of 1 to 12 s (clear 4 to 40 s), free exit, exit stepped after",
            q: 6.0,
            rblock: true,
            ..scenarios(seed)[0]
        },
    ]
}

/// §36.57: the arms of the table (label, arm, rules, start).
fn arms57() -> Vec<(&'static str, Arm, u32, StartMode)> {
    let live = parse_rules(crate::step_fix::LEVEL_RULES).expect("the live set parses");
    vec![
        ("fine", Arm::Fine, 0, StartMode::Off),
        ("coarse", Arm::Coarse, 0, StartMode::Off),
        ("live set", Arm::Helper, live, StartMode::On),
        (
            "live + noline",
            Arm::Helper,
            live | RULE_NOLINE,
            StartMode::On,
        ),
        (
            "live + rollhold",
            Arm::Helper,
            live | RULE_ROLLHOLD,
            StartMode::On,
        ),
        (
            "live + rollhold + redline",
            Arm::Helper,
            live | RULE_ROLLHOLD | RULE_REDLINE,
            StartMode::On,
        ),
    ]
}

/// §36.57: per scenario the smallest bumper gaps (lanes, whole axis) of
/// the live set and of `live + rollhold`.
pub(super) type Bump57 = ((f32, f32), (f32, f32));

/// §36.57: per arm and scenario the frame-clock headways, the stands since
/// the car ahead crossed (head without / with a release, follower), the
/// time from the stand at the line to its release, the smallest bumper
/// gaps, the crossings and (`rollhold`) the rule's counts.
#[allow(clippy::needless_range_loop)]
pub(super) fn table57(seeds: &[u64]) -> (String, Vec<Bump57>) {
    use core::fmt::Write;
    let mut o = String::from(
        "| arm | scenario | frame clock: share < 30 s; frames 0 / 1 / 2 / 3 | stood since the car ahead crossed: head without release / head with release / follower | stand to release: mean s (n) | min bumper lanes / whole axis (m) | crossings | rollhold: examined, rolled, blocked again, block gone |\n|---|---|---|---|---|---|---|---|\n",
    );
    let mut bump = vec![((0.0f32, 0.0f32), (0.0f32, 0.0f32)); 2];
    let mut lines = String::new();
    for (label, arm, rules, start) in arms57() {
        for si in 0..2 {
            let mut tot = Stats::new();
            let mut cells = [0u64; CELLS];
            for &seed in seeds {
                let (st, c) = run_arm_with(scenarios57(seed)[si], arm, rules, start, false);
                merge(&mut tot, &st);
                for (d, x) in cells.iter_mut().zip(c) {
                    *d += x;
                }
            }
            let (fs, fb, _) = frame_headways(&tot.t_frame);
            let n_rel = tot.stand_rel_s.len();
            let m_rel = if n_rel == 0 {
                0.0
            } else {
                tot.stand_rel_s.iter().sum::<f64>() / n_rel as f64
            };
            let rh = if rules & RULE_ROLLHOLD != 0 {
                format!(
                    "{}, {}, {}, {}",
                    cells[C_RH_SEEN], cells[C_RH_ROLLED], cells[C_RH_AGAIN], cells[C_RH_GONE],
                )
            } else {
                String::new()
            };
            let _ = writeln!(
                o,
                "| {label} | {} | {fs:.1} %; {} / {} / {} / {} | {} / {} / {} | {m_rel:.1} ({n_rel}) | {:.2} / {:.2} | {} | {rh} |",
                scenarios57(1)[si].name,
                fb[0],
                fb[1],
                fb[2],
                fb[3],
                tot.stand_head_norel,
                tot.stand_head_rel,
                tot.stand_follow,
                tot.min_bumper,
                tot.min_bumper_all,
                tot.cross,
            );
            if label == "live set" {
                bump[si].0 = (tot.min_bumper, tot.min_bumper_all);
            }
            if rules & RULE_ROLLHOLD != 0 {
                let snap = MicroSnapshot {
                    cells,
                    ..MicroSnapshot::default()
                };
                let _ = writeln!(
                    lines,
                    "\n{label}, {}: micro_step rollhold: {}",
                    scenarios57(1)[si].name,
                    crate::micro_step::rollhold::RollholdLine(&snap)
                );
            }
            if label == "live + rollhold" {
                bump[si].1 = (tot.min_bumper, tot.min_bumper_all);
            }
        }
    }
    o.push_str(&lines);
    (o, bump)
}

/// §36.57 item 7: the table (prints) and the smallest bumper gap: with
/// `rollhold` it does not fall below the live set's.
#[test]
#[ignore = "model experiment: prints the table of 36.57"]
fn model_table_57() {
    let (t, bump) = table57(&[11, 12, 13]);
    println!("{t}");
    for ((live, rh), si) in bump.iter().zip(0..) {
        assert!(
            rh.0 >= live.0 - 1e-3 && rh.1 >= live.1 - 1e-3,
            "scenario {si}: smallest bumper gap fell: {rh:?} < {live:?}"
        );
    }
}
