//! Adaptive per-intersection traffic-signal controller (Phase 2b, §15).
//!
//! SimCity (2013) runs a real per-intersection, two-phase, actuated signal
//! controller (`0x6c65b0`) over junction records stored in the road-network
//! geometry object `geom = [SC::cTransportVehicle + 0xdc]`:
//!
//! * Junction vector at `[geom + 0x14 .. + 0x18]`: `0xd4`-byte (212 B) records.
//! * Record `+0x00`: `std::vector` of `0x5c`-byte (92 B) approaches, where
//!   `+0x00` is `link * 2 | end` and `+0x08` is `control_type` (`5` or `6` =
//!   traffic signal).
//! * Record `+0x94` and `+0xb4`: two `0x20`-byte (32 B) [`SignalGroup`]s
//!   controlling the two opposing arm pairs (`ring[0]+ring[2]` vs.
//!   `ring[1]+ring[3]`).
//!
//! Visual signal heads (`0x6c62f0`) render directly from each group's state
//! byte, so tuning `green` durations and clamping `timer` for empty-green
//! gap-outs from our existing post-`DtUpdate` main-thread hook automatically
//! keeps vehicle gating (`0x6c74a0`) and rendered lights in lockstep without
//! installing any inline detour.
//!
//! ## Safety invariants
//!
//! * Strictly main-thread, validated against `EngineMemory` on every tick
//!   (junction vector base/count agreement + finite/in-range field checks).
//! * Never modifies `yellow`, never cuts a yellow (`state == 1`) or long-green
//!   (`state == 3`) phase, and skips any junction with active emergency
//!   pre-emption (`preempt != 0`), pedestrian call (`ped_call != 0`), or
//!   junction-box hold (`box_hold != 0`).
//! * Zero steady-state heap allocations once the junction cache is synced.
//! * Kill-switch restore writes back every modified junction's original
//!   vanilla `green` durations (only where our last written value still sits).

use core::mem::{offset_of, size_of};

use crate::memory::{EngineMemory, EngineMemoryExt, Pod};
use crate::mirror::{
    EngineVec, GraphSnapshot, LinkLoads, is_car_road_type, is_highway_road_type,
    road_type_lanes_and_speed_kmh,
};

/// Maximum degree-2 links stored per arm's upstream chain.
pub const MAX_UPSTREAM_HOPS: usize = 8;

/// Control types in a junction approach record (`+0x08`) that represent
/// signalised intersections (Phase 1 §15).
pub const CONTROL_SIGNAL_A: u32 = 5;
/// Second signalised control type (Phase 1 §15).
pub const CONTROL_SIGNAL_B: u32 = 6;

/// Signal group states (`SignalGroup::state`, `+0x14`, `u32`).
pub const STATE_RED: u32 = 0;
/// Yellow clearance interval (never cut).
pub const STATE_YELLOW: u32 = 1;
/// Normal green phase (eligible for empty-green gap-out).
pub const STATE_GREEN: u32 = 2;
/// Extended "long green" phase.
pub const STATE_LONG_GREEN: u32 = 3;

/// Build-specific offsets inside `geom = [cTransportVehicle + 0xdc]`
/// (Phase 1 §15).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SignalLayout {
    /// `std::vector` of `0xd4`-byte junction records (`geom + 0x14`).
    pub junctions: u32,
    /// Stride of one junction record (`0xd4` = 212 bytes).
    pub junction_stride: u32,
    /// Offset of the approaches `EngineVec` inside a junction record (`0x00`).
    pub approaches_offset: u32,
    /// Stride of one approach record (`0x5c` = 92 bytes).
    pub approach_stride: u32,
    /// Offset of `link * 2 | end` inside an approach record (`0x00`).
    pub approach_link_end: u32,
    /// Offset of `control_type` (`u32`) inside an approach record (`0x08`).
    pub approach_control_type: u32,
    /// Offset of `[SignalGroup; 2]` inside a junction record (`0x94`).
    pub groups_offset: u32,
    /// Whether approach `end == 1` corresponds to incoming direction `0`
    /// (`nodeA -> nodeB`). When `true`, `incoming_dir = 1 - end`; when
    /// `false`, `incoming_dir = end`.
    pub end_one_is_dir_zero: bool,
}

impl SignalLayout {
    /// EA App 10.3.6.0 layout verified live on Riverbend (Phase 1 §15).
    pub const EA_10_3_6_0: Self = Self {
        junctions: 0x14,
        junction_stride: 0xd4,
        approaches_offset: 0x00,
        approach_stride: 0x5c,
        approach_link_end: 0x00,
        approach_control_type: 0x08,
        groups_offset: 0x94,
        end_one_is_dir_zero: true,
    };
}

/// One signal group (`0x20` = 32 bytes) at `junction + 0x94 + g * 0x20`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SignalGroup {
    /// The two opposing link indices served by this group (`-1` = unused).
    pub links: [i32; 2],
    /// Configured green duration in 4-second clock units (vanilla 1.75–5.25).
    pub green: f32,
    /// Configured yellow duration in clock units (vanilla 0.25).
    pub yellow: f32,
    /// Countdown timer remaining in the current state.
    pub timer: f32,
    /// Current state (`u32`): `0` red, `1` yellow, `2` green, `3` long green.
    pub state: u32,
    /// Vehicle demand flag (`+0x18`).
    pub vehicle_demand: u8,
    /// Pedestrian crosswalk call (`+0x19`).
    pub ped_call: u8,
    /// Emergency vehicle pre-emption (`+0x1a`).
    pub preempt: u8,
    /// Junction-box hold flag (`+0x1b`).
    pub box_hold: u8,
    /// Next green will be long (`5 * green`, `+0x1c`).
    pub next_long: u8,
    /// Padding / unmapped bytes `+0x1d..+0x1f`.
    pub pad_1d: [u8; 3],
}

// SAFETY: plain integer/f32 repr(C) struct with explicit padding bytes.
unsafe impl Pod for SignalGroup {}

const _: () = assert!(size_of::<SignalGroup>() == 0x20);
const _: () = assert!(offset_of!(SignalGroup, links) == 0x00);
const _: () = assert!(offset_of!(SignalGroup, green) == 0x08);
const _: () = assert!(offset_of!(SignalGroup, yellow) == 0x0c);
const _: () = assert!(offset_of!(SignalGroup, timer) == 0x10);
const _: () = assert!(offset_of!(SignalGroup, state) == 0x14);
const _: () = assert!(offset_of!(SignalGroup, vehicle_demand) == 0x18);
const _: () = assert!(offset_of!(SignalGroup, ped_call) == 0x19);
const _: () = assert!(offset_of!(SignalGroup, preempt) == 0x1a);
const _: () = assert!(offset_of!(SignalGroup, box_hold) == 0x1b);
const _: () = assert!(offset_of!(SignalGroup, next_long) == 0x1c);

/// Tunables for [`AdaptiveSignalController`]. All durations are in engine
/// clock units (`1.0` unit = `4.0` s at normal speed, §15).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SignalConfig {
    /// Master enable switch.
    pub enabled: bool,
    /// Maximum junction records accepted before failing closed.
    pub max_junctions: u32,
    /// Maximum approaches per junction record.
    pub max_approaches: u32,
    /// Minimum adaptive green duration (clock units; default `1.25` = 5 s).
    pub min_green: f32,
    /// Maximum adaptive green duration (clock units; default `14.0` = 56 s).
    pub max_green: f32,
    /// Minimum combined two-phase cycle (`green[0] + green[1]`).
    pub min_cycle: f32,
    /// Maximum combined two-phase cycle under heavy load (`18.0` = 72 s).
    pub max_cycle: f32,
    /// Total smoothed junction cars (`q0 + q1`) at which the cycle expands
    /// all the way from vanilla baseline to `max_cycle`.
    pub cycle_saturation_cars: f32,
    /// Demand multiplier applied to incoming bridge / highway-gateway arms
    /// so entrance funnels (e.g. Link #31) clear aggressively.
    pub gateway_weight: f32,
    /// EMA smoothing factor (`0..=1`) for per-group incoming queue counts.
    pub demand_ema_alpha: f32,
    /// Additive smoothing bias (in cars) so splits stay gentle under light
    /// traffic and never swing instantaneously to extremes.
    pub split_bias_cars: f32,
    /// Minimum smoothed total demand (`q0 + q1`) before proportional splits
    /// engage; below this, greens relax toward the vanilla baseline.
    pub min_total_demand: f32,
    /// Minimum change in `green` (clock units) required before writing.
    pub green_hysteresis: f32,
    /// Enable spillback (Max-Pressure) throttling: discount a group's demand
    /// when its downstream exit links are already packed.
    pub enable_spillback: bool,
    /// Downstream exit fill ratio (`0..1`) where spillback throttling starts.
    pub spillback_start_fill: f32,
    /// Maximum demand discount (`0..0.95`) applied at 100% exit fill.
    pub spillback_max_discount: f32,
    /// Enable timed-green arterial wave coordination (gentle bounded `timer`
    /// nudges toward a corridor progression offset, at most once per green).
    pub enable_green_wave: bool,
    /// Master green-wave corridor cycle (clock units; `12.0` = 48 s).
    pub green_wave_period: f32,
    /// Corridor progression speed in metres per 4-second clock unit
    /// (`55.0` m/unit ≈ `50 km/h`).
    pub green_wave_speed_m_per_unit: f32,
    /// Minimum smoothed demand on the dominant group before green-wave
    /// nudges engage (keeps quiet junctions free-running).
    pub green_wave_min_cars: f32,
    /// Maximum bounded `timer` nudge per green phase (clock units; `0.40` = 1.6 s).
    pub green_wave_max_nudge: f32,
    /// Enable early empty-green gap-out (clamping `timer` when the active
    /// green has no incoming cars and the red cross-street has heavy demand).
    pub enable_gap_out: bool,
    /// Minimum instant waiting cars on the red cross-street to trigger
    /// empty-green gap-out (default `8`: avoids wasting long greens without
    /// thrashing on light side streets).
    pub gap_out_min_cross_cars: u16,
    /// Minimum time the current green must have already run before gap-out
    /// may cut it (clock units; default `1.25` = 5 s).
    pub gap_out_min_elapsed: f32,
    /// Countdown timer value written on empty-green gap-out (clock units;
    /// default `0.20` = 0.8 s before yellow).
    pub gap_out_clamp_timer: f32,
    /// Only write updated `green` durations to a group while that group is in
    /// `STATE_RED` (avoids mid-phase `elapsed` distortion and timer truncation).
    pub write_green_only_on_red: bool,
    /// When `loads.mean_speed` is populated (`> 0.0`), spillback throttling
    /// only counts exit links moving slower than this engine speed threshold
    /// (prevents throttling free-flowing multi-lane avenues).
    ///
    /// **WARNING (Phase 1 §25):** in the live runtime `loads.mean_speed` is
    /// the mean `+0x08` word of the `+0x110` link-vector entries, which is the
    /// *lateral lane coordinate* (`0.5 / 1.5 / 2.5`), not a speed (real speed
    /// is `cVehicleAgent + 0x15c`, via `cartraffic + 0x1d0`). The session
    /// does not read it by default (`read_speeds = false`), so this test is
    /// inert live; only `sim-sandbox` fills true speeds.
    pub spillback_max_speed: f32,
    /// Normalize each approach's incoming count by its lane count and link
    /// length (`count / lanes * (126 / clamp(len, 80, 400))`, Webster density
    /// pressure) so long multi-lane links with cruising cars never starve
    /// shorter cross streets.
    pub normalize_demand: bool,
    /// v4.1 S1/S2: add the incoming counts of each arm's upstream degree-2
    /// chain (walked at sync time, at most [`MAX_UPSTREAM_HOPS`] links /
    /// `upstream_chain_max_m`, stopping at any node of degree != 2) to the
    /// arm's demand, and treat the arm as a gateway when any chain link is a
    /// highway road type (`36/2/34/110`; a bridge when road types are
    /// unknown). Lets a 60 m stub (n125 `L122`) see its queue upstream
    /// (`L116 → L27 → L26`).
    pub use_upstream_chain: bool,
    /// Upstream chain length cap (metres, summed over chain links).
    pub upstream_chain_max_m: f32,
    /// v4.1 S3: clamp each link's count at its storage
    /// (`lanes * len / 4.5` cars) so parking-lot stacks on one link cannot
    /// hijack the split.
    pub clamp_at_storage: bool,
    /// v4.1 S4: never clamp a group's green below its recorded vanilla green
    /// (the effective `max_green` is `max(max_green, vanilla_green)`), and
    /// restore the exact vanilla green on quiet junctions (n125 keeps 5.25).
    pub respect_vanilla_green_floor: bool,
}

impl Default for SignalConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            max_junctions: 16_384,
            max_approaches: 16,
            // Phase 2b v4: Webster short-cycle adaptive splits written cleanly on
            // STATE_RED, per-lane/length-normalized pressure, capped <= 3.75 so
            // retail 5x next_long never exceeds vanilla's 18.75-unit ceiling,
            // and highway-only gateway priority.
            min_green: 0.75,
            max_green: 3.75,
            min_cycle: 2.00,
            max_cycle: 4.50,
            cycle_saturation_cars: 20.0,
            gateway_weight: 1.25,
            demand_ema_alpha: 0.14,
            split_bias_cars: 1.0,
            min_total_demand: 0.5,
            green_hysteresis: 0.30,
            enable_spillback: false,
            spillback_start_fill: 0.65,
            spillback_max_discount: 0.50,
            enable_green_wave: false,
            green_wave_period: 10.5,
            green_wave_speed_m_per_unit: 55.0,
            green_wave_min_cars: 6.0,
            green_wave_max_nudge: 0.40,
            enable_gap_out: false,
            gap_out_min_cross_cars: 8,
            gap_out_min_elapsed: 1.25,
            gap_out_clamp_timer: 0.20,
            write_green_only_on_red: true,
            spillback_max_speed: 0.75,
            normalize_demand: true,
            use_upstream_chain: false,
            upstream_chain_max_m: 600.0,
            clamp_at_storage: false,
            respect_vanilla_green_floor: false,
        }
    }
}

impl SignalConfig {
    /// v4.1 (Phase 1 §24): v4 plus upstream degree-2 chain demand and chain
    /// gateways (S1/S2), storage-clamped counts (S3), the vanilla green floor
    /// (S4), and a longer cycle range (`2.5..=9.0`, green `1.0..=5.25`) that
    /// expands at saturation.
    ///
    /// §24.2 proved vanilla never arms `next_long` (state 3, 5x green), so
    /// greens up to vanilla's own 5.25 are safe; the controller still never
    /// writes `next_long`. Stopped-car weighting is not included: the live
    /// `+0x110` entries carry no speed (§25).
    #[must_use]
    pub fn v4_1() -> Self {
        Self {
            min_green: 1.0,
            max_green: 5.25,
            min_cycle: 2.5,
            max_cycle: 9.0,
            cycle_saturation_cars: 20.0,
            gateway_weight: 1.35,
            write_green_only_on_red: true,
            use_upstream_chain: true,
            clamp_at_storage: true,
            respect_vanilla_green_floor: true,
            ..Self::default()
        }
    }
}

/// Signal-controller errors (fail closed; never write partial garbage).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SignalError {
    /// Null or misaligned `geom` pointer.
    BadGeomPtr(u32),
    /// Could not read engine memory at this address.
    Unreadable(u32),
    /// Could not write engine memory at this address.
    Unwritable(u32),
    /// Junction or approach vector header is malformed or exceeds bounds.
    BadVector(&'static str),
}

/// Summary of one adaptive-signal pass.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SignalTickReport {
    /// Total junction records present in `geom`.
    pub total_junctions: u32,
    /// Signalised junctions currently tracked.
    pub signalised: u32,
    /// `green` duration writes performed this tick.
    pub green_writes: u32,
    /// Empty-green gap-out timer clamps performed this tick.
    pub gap_outs: u32,
    /// Junctions where downstream spillback discounted a group's demand.
    pub spillback_throttles: u32,
    /// Gentle green-wave `timer` nudges applied this tick.
    pub green_wave_nudges: u32,
    /// Junctions skipped because of pre-emption, pedestrian call, or box-hold.
    pub deferred_safety: u32,
    /// Junctions skipped because live fields failed sanity validation.
    pub invalid_records: u32,
    /// True if the junction cache was rebuilt this tick.
    pub resynced: bool,
}

/// Result of restoring original vanilla `green` durations on kill-switch trip.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SignalRestoreReport {
    /// `green` fields restored to vanilla.
    pub restored: u32,
    /// `green` fields left alone (already overwritten by the engine).
    pub left: u32,
    /// Restore skipped because the junction vector moved or disappeared.
    pub skipped: bool,
}

/// Resolved `(link, incoming_dir)` pair for one arm of a signal group.
/// `dir == Some(d)` reads `loads.counts[link][d]` for incoming load and
/// `loads.counts[link][1 - d]` for downstream exit fill.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct GroupArm {
    link: u32,
    dir: Option<u8>,
    /// Measured lanes per direction for this arm (`1..=3`).
    lanes: u8,
    /// Link length in metres (used for density normalization).
    length_m: f32,
    /// Estimated downstream storage capacity (cars per direction).
    exit_cap: f32,
    /// True if this link is a Tarjan bridge / highway gateway.
    is_gateway: bool,
    /// Storage of this arm's link (`lanes * len / 4.5` cars, `>= 1`).
    storage_cars: f32,
    /// Upstream degree-2 chain `(link, incoming_dir)`, nearest first
    /// (fixed inline storage: no heap).
    upstream: [(u32, u8); MAX_UPSTREAM_HOPS],
    /// Storage (cars) of each upstream chain link.
    upstream_storage: [f32; MAX_UPSTREAM_HOPS],
    /// Valid entries in `upstream`.
    upstream_len: u8,
    /// Summed length of the upstream chain links (metres).
    upstream_m: f32,
    /// True if any upstream chain link is a highway road type (or a bridge
    /// when road types are unknown).
    upstream_gateway: bool,
}

/// Cached per-junction state (allocated once on city/topology sync).
#[derive(Clone, Copy, Debug)]
struct CachedJunction {
    /// Index in `[geom + 0x14]`.
    record_index: u32,
    /// Stable link signature `[g0.links[0], g0.links[1], g1.links[0], g1.links[1]]`
    /// used to preserve original `vanilla_green` across road-edit resyncs.
    link_sig: [i32; 4],
    /// Up to 2 incoming arms per signal group (`None` = unused link slot `-1`).
    arms: [[Option<GroupArm>; 2]; 2],
    /// Original vanilla `green` duration captured on first sync.
    vanilla_green: [f32; 2],
    /// Smoothed incoming queue demand per group.
    ema_q: [f32; 2],
    /// Corridor green-wave phase offset (clock units) per group, if geometry is known.
    wave_offset: [Option<f32>; 2],
    /// Which group was last nudged during its active `STATE_GREEN` phase
    /// (ensures at most one nudge per green phase).
    nudged_green_group: Option<u8>,
    /// Last `green` value written by us (for restore-on-kill).
    last_written_green: [Option<f32>; 2],
}

/// Preserved pre-resync vanilla baseline for one junction.
#[derive(Clone, Copy, Debug)]
struct SavedVanilla {
    link_sig: [i32; 4],
    vanilla_green: [f32; 2],
    last_written_green: [Option<f32>; 2],
    ema_q: [f32; 2],
}

/// Main-thread adaptive traffic-signal controller.
#[derive(Debug)]
pub struct AdaptiveSignalController {
    cfg: SignalConfig,
    layout: SignalLayout,
    /// Monotonic sim-time clock in 4-second engine clock units (for green waves).
    clock_units: f32,
    /// Last validated `(geom_addr, junctions_vec.first, junction_count,
    /// graph fingerprint)`. The fingerprint (0 without a snapshot) makes an
    /// in-place road edit re-read arm lengths, lanes, chains and gateways.
    synced_key: Option<(u32, u32, u32, u64)>,
    /// Cached signalised junctions (reused across ticks; zero steady-state alloc).
    junctions: Vec<CachedJunction>,
    /// Scratch buffer for approach `{link_end, control_type}` lookup during sync.
    approach_scratch: Vec<(u32, u8, u32)>,
    /// Reusable snapshot preserved across road-edit resyncs so we never
    /// overwrite `vanilla_green` with our own modified green.
    prev_vanilla_scratch: Vec<SavedVanilla>,
    /// Sync-time car-link adjacency (CSR offsets per node).
    adj_offsets: Vec<u32>,
    /// Sync-time car-link adjacency (link ids).
    adj_links: Vec<u32>,
}

impl AdaptiveSignalController {
    /// Creates an empty controller.
    #[must_use]
    pub fn new(cfg: SignalConfig, layout: SignalLayout) -> Self {
        Self {
            cfg,
            layout,
            clock_units: 0.0,
            synced_key: None,
            junctions: Vec::new(),
            approach_scratch: Vec::new(),
            prev_vanilla_scratch: Vec::new(),
            adj_offsets: Vec::new(),
            adj_links: Vec::new(),
        }
    }

    /// Configuration.
    #[must_use]
    pub fn config(&self) -> &SignalConfig {
        &self.cfg
    }

    /// Advances the internal green-wave master clock by `dt_clock_units`
    /// (the engine `DtUpdate` `dt` parameter, already in 4-second clock units).
    pub fn advance_clock(&mut self, dt_clock_units: f32) {
        if dt_clock_units.is_finite() && dt_clock_units > 0.0 {
            self.clock_units += dt_clock_units;
        }
    }

    /// Clears all cached junction state (e.g. on city change or re-arm).
    pub fn reset(&mut self) {
        self.clock_units = 0.0;
        self.synced_key = None;
        self.junctions.clear();
        self.prev_vanilla_scratch.clear();
    }

    /// Number of currently cached signalised junctions.
    #[must_use]
    pub fn signalised_count(&self) -> usize {
        self.junctions.len()
    }

    /// Runs one adaptive-signal pass on the main thread.
    ///
    /// Rebuilds the junction cache automatically when `geom`, the junction
    /// vector base address, or the junction count changes (e.g. city load or
    /// road edit). When `snap` is provided, every approach's `end` bit is
    /// cross-checked against `GraphSnapshot::links` (all approaches at a
    /// junction must agree on a single shared graph node, failing closed per
    /// junction on mismatch). In steady state this performs **zero** heap
    /// allocations.
    ///
    /// Returns an empty report cleanly when disabled or `geom == 0`.
    ///
    /// # Errors
    /// [`SignalError`] if `geom` or its junction vector header is unreadable
    /// or malformed.
    pub fn tick(
        &mut self,
        mem: &mut impl EngineMemory,
        geom: u32,
        snap: Option<&GraphSnapshot>,
        loads: &LinkLoads,
    ) -> Result<SignalTickReport, SignalError> {
        self.tick_with_bridges(mem, geom, snap, &[], loads)
    }

    /// Runs one adaptive-signal pass with optional Tarjan bridge flags
    /// (`mirror.bridges()`) so highway/bridge gateway arms get priority green.
    ///
    /// # Errors
    /// [`SignalError`] if `geom` or its junction vector header is unreadable
    /// or malformed.
    pub fn tick_with_bridges(
        &mut self,
        mem: &mut impl EngineMemory,
        geom: u32,
        snap: Option<&GraphSnapshot>,
        bridges: &[bool],
        loads: &LinkLoads,
    ) -> Result<SignalTickReport, SignalError> {
        if !self.cfg.enabled || geom == 0 {
            return Ok(SignalTickReport::default());
        }
        let (vec, total_junctions) = self.read_junction_vec(mem, geom)?;
        let key = (
            geom,
            vec.first,
            total_junctions,
            snap.map_or(0, |s| s.fingerprint),
        );
        let mut resynced = false;
        if self.synced_key != Some(key) {
            self.sync_junctions(
                mem,
                vec.first,
                total_junctions,
                snap,
                bridges,
                loads.counts.len(),
            )?;
            self.synced_key = Some(key);
            resynced = true;
        }

        let mut report = SignalTickReport {
            total_junctions,
            signalised: u32::try_from(self.junctions.len()).unwrap_or(u32::MAX),
            resynced,
            ..SignalTickReport::default()
        };

        let stride = self.layout.junction_stride;
        let groups_off = self.layout.groups_offset;
        let cfg = self.cfg;
        let clock_units = self.clock_units;

        for j in &mut self.junctions {
            let rec_addr = vec.first.wrapping_add(j.record_index.wrapping_mul(stride));
            let groups_addr = rec_addr.wrapping_add(groups_off);
            let mut groups = [SignalGroup::default(); 2];
            if !mem.read_slice(groups_addr, &mut groups) {
                report.invalid_records += 1;
                continue;
            }
            if !groups_sane(&groups) {
                report.invalid_records += 1;
                continue;
            }

            // Compute live incoming vehicle counts (plus gateway-weighted
            // demand) for group 0 and group 1.
            let instant_q = [
                group_queue(&j.arms[0], loads),
                group_queue(&j.arms[1], loads),
            ];
            let weighted_q = [
                group_weighted_queue(&j.arms[0], loads, &cfg),
                group_weighted_queue(&j.arms[1], loads, &cfg),
            ];
            let alpha = cfg.demand_ema_alpha.clamp(0.01, 1.0);
            for g in 0..2 {
                j.ema_q[g] += alpha * (weighted_q[g] - j.ema_q[g]);
            }

            // Track green-phase transitions so timed-green nudges fire at most
            // once per green phase.
            let active_green_group = if groups[0].state == STATE_GREEN {
                Some(0u8)
            } else if groups[1].state == STATE_GREEN {
                Some(1u8)
            } else {
                None
            };
            if active_green_group != j.nudged_green_group {
                j.nudged_green_group = None;
            }

            // Safety defer: never interfere with emergency pre-emption,
            // pedestrian crosswalk calls, or active junction-box holds.
            if groups
                .iter()
                .any(|gr| gr.preempt != 0 || gr.ped_call != 0 || gr.box_hold != 0)
            {
                report.deferred_safety += 1;
                continue;
            }

            // 1) Spillback-aware (Max-Pressure) effective demand.
            let mut eff_q = j.ema_q;
            let mut throttled_group = [false; 2];
            if cfg.enable_spillback {
                let start = cfg.spillback_start_fill.clamp(0.05, 0.99);
                let max_disc = cfg.spillback_max_discount.clamp(0.0, 0.95);
                for g in 0..2 {
                    let exit_fill =
                        group_exit_fill(&j.arms[g], &j.arms[1 - g], loads, cfg.spillback_max_speed);
                    if exit_fill > start {
                        let excess = ((exit_fill - start) / (1.0 - start)).clamp(0.0, 1.0);
                        eff_q[g] *= 1.0 - max_disc * excess;
                        throttled_group[g] = true;
                    }
                }
            }
            if throttled_group[0] || throttled_group[1] {
                report.spillback_throttles += 1;
            }

            // 2) Demand-scaled cycle length + proportional green split.
            //    Never expand cycle length when BOTH exits are experiencing spillback.
            let raw_total = j.ema_q[0] + j.ema_q[1];
            let vanilla_cycle =
                (j.vanilla_green[0] + j.vanilla_green[1]).clamp(cfg.min_cycle, cfg.max_cycle);
            let sat = cfg.cycle_saturation_cars.max(1.0);
            let load_frac = if throttled_group[0] && throttled_group[1] {
                0.0
            } else {
                (raw_total / sat).clamp(0.0, 1.0)
            };
            let base_cycle = if cfg.normalize_demand {
                cfg.min_cycle
            } else {
                vanilla_cycle
            };
            let target_cycle = (base_cycle + load_frac * (cfg.max_cycle - base_cycle))
                .clamp(cfg.min_cycle, cfg.max_cycle);

            // S4: the vanilla green is a ceiling floor (never clamp below it).
            let max_green = |g: usize| {
                if cfg.respect_vanilla_green_floor && j.vanilla_green[g].is_finite() {
                    cfg.max_green.max(j.vanilla_green[g])
                } else {
                    cfg.max_green
                }
            };
            let targets = if raw_total >= cfg.min_total_demand {
                let denom = eff_q[0] + eff_q[1] + 2.0 * cfg.split_bias_cars;
                let share0 = (eff_q[0] + cfg.split_bias_cars) / denom;
                let share1 = 1.0 - share0;
                let g0 =
                    (target_cycle * share0).clamp(cfg.min_green, max_green(0).max(cfg.min_green));
                let g1 =
                    (target_cycle * share1).clamp(cfg.min_green, max_green(1).max(cfg.min_green));
                [g0, g1]
            } else if cfg.respect_vanilla_green_floor {
                // Quiet intersection: exact vanilla greens.
                j.vanilla_green
            } else {
                // Quiet intersection: relax gently toward vanilla baseline
                // clamped into [min_green, max_green].
                [
                    j.vanilla_green[0].clamp(cfg.min_green, cfg.max_green),
                    j.vanilla_green[1].clamp(cfg.min_green, cfg.max_green),
                ]
            };

            let mut current_green = [groups[0].green, groups[1].green];
            for g in 0..2 {
                if cfg.write_green_only_on_red && groups[g].state != STATE_RED {
                    continue;
                }
                let target = targets[g];
                let current = groups[g].green;
                if (target - current).abs() >= cfg.green_hysteresis {
                    let green_addr = groups_addr
                        .wrapping_add((g as u32) * (size_of::<SignalGroup>() as u32))
                        .wrapping_add(offset_of!(SignalGroup, green) as u32);
                    if !mem.write_pod(green_addr, target) {
                        return Err(SignalError::Unwritable(green_addr));
                    }
                    j.last_written_green[g] = Some(target);
                    current_green[g] = target;
                    report.green_writes += 1;
                }
            }

            // 3) Smart empty-green gap-out (never cut yellow or long green;
            //    only fires when the active green is completely empty and the
            //    cross-street has heavy waiting demand).
            let mut gapped_out = false;
            if cfg.enable_gap_out {
                for g in 0..2 {
                    let other = 1 - g;
                    let gr = groups[g];
                    let elapsed = gr.green - gr.timer;
                    if gr.state == STATE_GREEN
                        && groups[other].state == STATE_RED
                        && instant_q[g] == 0
                        && instant_q[other] >= cfg.gap_out_min_cross_cars
                        && elapsed >= cfg.gap_out_min_elapsed
                        && gr.timer > cfg.gap_out_clamp_timer
                    {
                        let timer_addr = groups_addr
                            .wrapping_add((g as u32) * (size_of::<SignalGroup>() as u32))
                            .wrapping_add(offset_of!(SignalGroup, timer) as u32);
                        if !mem.write_pod(timer_addr, cfg.gap_out_clamp_timer) {
                            return Err(SignalError::Unwritable(timer_addr));
                        }
                        report.gap_outs += 1;
                        gapped_out = true;
                    }
                }
            }

            // 4) Timed greens (arterial green-wave coordination): gently nudge
            //    the active green timer at most once per green phase toward
            //    the corridor's world-position wave offset.
            if !gapped_out
                && cfg.enable_green_wave
                && cfg.green_wave_period >= 2.0
                && cfg.green_wave_max_nudge > 0.0
                && let Some(ag) = active_green_group
            {
                let g = ag as usize;
                let dominant = if eff_q[0] >= eff_q[1] { 0 } else { 1 };
                let gr = groups[g];
                if g == dominant
                    && j.nudged_green_group.is_none()
                    && j.ema_q[g] >= cfg.green_wave_min_cars
                    && gr.timer > 0.60
                    && let Some(offset) = j.wave_offset[g]
                {
                    let period = cfg.green_wave_period;
                    let phase = (clock_units - offset).rem_euclid(period);
                    // Desired remaining green inside the corridor window
                    // [0, target_g]: pull gently toward that boundary.
                    let target_g = current_green[g].min(period * 0.8);
                    let desired_rem = if phase < target_g {
                        target_g - phase
                    } else {
                        // Outside the corridor green window: shorten gently.
                        0.45
                    };
                    let delta = (desired_rem - gr.timer)
                        .clamp(-cfg.green_wave_max_nudge, cfg.green_wave_max_nudge);
                    if delta.abs() >= 0.08 {
                        // Never destructively truncate an active timer below its
                        // current ceiling if `current_green` shrank mid-phase.
                        let upper = gr.timer.max(current_green[g]);
                        let new_timer = (gr.timer + delta).clamp(0.45, upper);
                        if (new_timer - gr.timer).abs() >= 0.08 {
                            let timer_addr = groups_addr
                                .wrapping_add((g as u32) * (size_of::<SignalGroup>() as u32))
                                .wrapping_add(offset_of!(SignalGroup, timer) as u32);
                            if !mem.write_pod(timer_addr, new_timer) {
                                return Err(SignalError::Unwritable(timer_addr));
                            }
                            j.nudged_green_group = Some(ag);
                            report.green_wave_nudges += 1;
                        }
                    }
                }
            }
        }

        Ok(report)
    }

    /// Restores vanilla `green` durations on kill-switch trip. Only overwrites
    /// entries that still hold our last written value.
    pub fn restore_vanilla(
        &mut self,
        mem: &mut impl EngineMemory,
        geom: u32,
    ) -> SignalRestoreReport {
        let Some((saved_geom, saved_first, saved_total, _)) = self.synced_key else {
            return SignalRestoreReport::default();
        };
        if saved_geom != geom {
            return SignalRestoreReport {
                skipped: true,
                ..SignalRestoreReport::default()
            };
        }
        let Ok((vec, total)) = self.read_junction_vec(mem, geom) else {
            return SignalRestoreReport {
                skipped: true,
                ..SignalRestoreReport::default()
            };
        };
        if vec.first != saved_first || total != saved_total {
            return SignalRestoreReport {
                skipped: true,
                ..SignalRestoreReport::default()
            };
        }

        let mut report = SignalRestoreReport::default();
        let stride = self.layout.junction_stride;
        let groups_off = self.layout.groups_offset;

        for j in &mut self.junctions {
            let rec_addr = vec.first.wrapping_add(j.record_index.wrapping_mul(stride));
            let groups_addr = rec_addr.wrapping_add(groups_off);
            for g in 0..2 {
                let Some(written) = j.last_written_green[g].take() else {
                    continue;
                };
                let green_addr = groups_addr
                    .wrapping_add((g as u32) * (size_of::<SignalGroup>() as u32))
                    .wrapping_add(offset_of!(SignalGroup, green) as u32);
                let current = mem.read_pod::<f32>(green_addr);
                if current.is_some_and(|v| v.to_bits() == written.to_bits()) {
                    if mem.write_pod(green_addr, j.vanilla_green[g]) {
                        report.restored += 1;
                    } else {
                        report.left += 1;
                    }
                } else {
                    report.left += 1;
                }
            }
        }
        report
    }

    fn read_junction_vec(
        &self,
        mem: &impl EngineMemory,
        geom: u32,
    ) -> Result<(EngineVec, u32), SignalError> {
        if geom == 0 || !geom.is_multiple_of(4) {
            return Err(SignalError::BadGeomPtr(geom));
        }
        let vec_addr = geom.wrapping_add(self.layout.junctions);
        let vec = mem
            .read_pod::<EngineVec>(vec_addr)
            .ok_or(SignalError::Unreadable(vec_addr))?;
        let count = count_with_stride(
            vec,
            self.layout.junction_stride,
            self.cfg.max_junctions,
            "junctions",
        )?;
        Ok((vec, count))
    }

    fn sync_junctions(
        &mut self,
        mem: &impl EngineMemory,
        first: u32,
        total_junctions: u32,
        snap: Option<&GraphSnapshot>,
        bridges: &[bool],
        link_count: usize,
    ) -> Result<(), SignalError> {
        // Preserve original `vanilla_green` and `last_written_green` across
        // road-edit resyncs so we never capture our own modified green as vanilla.
        self.prev_vanilla_scratch.clear();
        for j in &self.junctions {
            self.prev_vanilla_scratch.push(SavedVanilla {
                link_sig: j.link_sig,
                vanilla_green: j.vanilla_green,
                last_written_green: j.last_written_green,
                ema_q: j.ema_q,
            });
        }
        self.junctions.clear();
        let stride = self.layout.junction_stride;
        let app_off = self.layout.approaches_offset;
        let app_stride = self.layout.approach_stride;
        let groups_off = self.layout.groups_offset;
        let wave_speed = self.cfg.green_wave_speed_m_per_unit.max(1.0);
        // If `snap` has real SC13 highway road types, restrict `is_gateway` to
        // true highway bridges (`rt` 36/2/34/110) so residential cul-de-sac
        // bridges never steal green time from arterials.
        let has_real_road_types = snap.is_some_and(|gs| {
            gs.segments
                .iter()
                .any(|g| g.road_type != 0 && (0..256).contains(&g.road_type))
        });
        if let Some(gs) = snap {
            build_car_adjacency(
                gs,
                has_real_road_types,
                &mut self.adj_offsets,
                &mut self.adj_links,
            );
        } else {
            self.adj_offsets.clear();
            self.adj_links.clear();
        }
        let chain_max_m = self.cfg.upstream_chain_max_m;

        for idx in 0..total_junctions {
            let rec_addr = first.wrapping_add(idx.wrapping_mul(stride));
            let Some(app_vec) = mem.read_pod::<EngineVec>(rec_addr.wrapping_add(app_off)) else {
                continue;
            };
            let Ok(app_count) = count_with_stride(
                app_vec,
                app_stride,
                self.cfg.max_approaches,
                "junction approaches",
            ) else {
                continue;
            };
            if app_count == 0 {
                continue;
            }

            self.approach_scratch.clear();
            let mut has_signal = false;
            for a in 0..app_count {
                let a_addr = app_vec.first.wrapping_add(a.wrapping_mul(app_stride));
                let Some(link_end) =
                    mem.read_pod::<i32>(a_addr.wrapping_add(self.layout.approach_link_end))
                else {
                    continue;
                };
                let Some(ctrl) =
                    mem.read_pod::<u32>(a_addr.wrapping_add(self.layout.approach_control_type))
                else {
                    continue;
                };
                if ctrl == CONTROL_SIGNAL_A || ctrl == CONTROL_SIGNAL_B {
                    has_signal = true;
                }
                if link_end >= 0 {
                    let link = (link_end as u32) >> 1;
                    let end = (link_end as u32 & 1) as u8;
                    self.approach_scratch.push((link, end, ctrl));
                }
            }
            if !has_signal {
                continue;
            }

            // Cross-check approach `end` polarity against GraphSnapshot:
            // every approach's `link.node[end]` must agree on one shared graph node.
            let mut shared_node: Option<i32> = None;
            if let Some(s) = snap {
                let mut consistent = !self.approach_scratch.is_empty();
                for &(link, end, _) in &self.approach_scratch {
                    let Some(gl) = s.links.get(link as usize) else {
                        consistent = false;
                        break;
                    };
                    let node_at_end = if end == 0 { gl.node_a } else { gl.node_b };
                    match shared_node {
                        None => shared_node = Some(node_at_end),
                        Some(n) if n != node_at_end => {
                            consistent = false;
                            break;
                        }
                        Some(_) => {}
                    }
                }
                if !consistent {
                    continue;
                }
            }

            let mut groups = [SignalGroup::default(); 2];
            if !mem.read_slice(rec_addr.wrapping_add(groups_off), &mut groups) {
                continue;
            }
            if !groups_sane(&groups) {
                continue;
            }

            let mut arms = [[None; 2]; 2];
            for (g, group) in groups.iter().enumerate() {
                for (s, &raw_link) in group.links.iter().enumerate() {
                    if raw_link < 0 {
                        continue;
                    }
                    let link = raw_link as u32;
                    if (link as usize) >= link_count && link_count > 0 {
                        continue;
                    }
                    let dir = self
                        .approach_scratch
                        .iter()
                        .find(|&&(l, _, _)| l == link)
                        .map(|&(_, end, _)| {
                            if self.layout.end_one_is_dir_zero {
                                1 - end
                            } else {
                                end
                            }
                        });
                    let rt = snap.and_then(|gs| gs.road_type(link as usize));
                    let lanes = rt.map_or(1u8, |r| road_type_lanes_and_speed_kmh(r, 1, 50).0);
                    let length_m = snap
                        .and_then(|gs| gs.lengths.get(link as usize).copied())
                        .filter(|l| l.is_finite() && *l > 0.0)
                        .unwrap_or(126.0);
                    let exit_cap = snap
                        .and_then(|gs| gs.lengths.get(link as usize).copied())
                        .filter(|l| l.is_finite() && *l > 0.0)
                        .map_or(14.0, |len| {
                            (f32::from(lanes) * len / 4.5).clamp(10.0, 240.0)
                        });
                    let is_bridge = bridges.get(link as usize).copied().unwrap_or(false);
                    let is_gateway = if has_real_road_types {
                        is_bridge && rt.is_some_and(is_highway_road_type)
                    } else {
                        is_bridge
                    };
                    let mut arm = GroupArm {
                        link,
                        dir,
                        lanes,
                        length_m,
                        exit_cap,
                        is_gateway,
                        storage_cars: storage_cars(lanes, length_m),
                        ..GroupArm::default()
                    };
                    if let (Some(gs), Some(d)) = (snap, dir) {
                        walk_upstream(
                            gs,
                            &self.adj_offsets,
                            &self.adj_links,
                            bridges,
                            has_real_road_types,
                            chain_max_m,
                            d,
                            &mut arm,
                        );
                    }
                    arms[g][s] = Some(arm);
                }
            }

            // Require at least one valid link on each group before controlling
            // this junction's splits.
            if arms[0].iter().all(Option::is_none) || arms[1].iter().all(Option::is_none) {
                continue;
            }

            let wave_offset = compute_wave_offsets(snap, shared_node, &arms, wave_speed);
            let link_sig = [
                groups[0].links[0],
                groups[0].links[1],
                groups[1].links[0],
                groups[1].links[1],
            ];
            let (vanilla_green, last_written_green, ema_q) = self
                .prev_vanilla_scratch
                .iter()
                .find(|sv| sv.link_sig == link_sig)
                .map_or(
                    ([groups[0].green, groups[1].green], [None, None], [0.0, 0.0]),
                    |sv| (sv.vanilla_green, sv.last_written_green, sv.ema_q),
                );

            self.junctions.push(CachedJunction {
                record_index: idx,
                link_sig,
                arms,
                vanilla_green,
                ema_q,
                wave_offset,
                nudged_green_group: None,
                last_written_green,
            });
        }
        Ok(())
    }
}

fn count_with_stride(
    v: EngineVec,
    stride: u32,
    max: u32,
    what: &'static str,
) -> Result<u32, SignalError> {
    if v.first == 0 && v.last == 0 && v.end == 0 {
        return Ok(0);
    }
    if v.first == 0 || v.last < v.first || v.end < v.last || stride == 0 {
        return Err(SignalError::BadVector(what));
    }
    let bytes = v.last - v.first;
    if !bytes.is_multiple_of(stride) {
        return Err(SignalError::BadVector(what));
    }
    let n = bytes / stride;
    if n > max {
        return Err(SignalError::BadVector(what));
    }
    Ok(n)
}

fn groups_sane(groups: &[SignalGroup; 2]) -> bool {
    groups.iter().all(|g| {
        // The vanilla controller (0x6c65b0) runs `timer -= dt` on both groups
        // every frame and only resets a group's timer when it turns green, so
        // a red group's timer is unused and drifts far below zero (live
        // Riverbend: min -2431, median -3.5). Only bound it while it matters.
        let timer_ok =
            g.timer.is_finite() && (g.state == STATE_RED || (-1.0..=180.0).contains(&g.timer));
        g.green.is_finite()
            && (0.25..=30.0).contains(&g.green)
            && g.yellow.is_finite()
            && (0.0..=5.0).contains(&g.yellow)
            && timer_ok
            && g.state <= STATE_LONG_GREEN
    })
}

fn group_queue(arms: &[Option<GroupArm>; 2], loads: &LinkLoads) -> u16 {
    let mut sum: u16 = 0;
    for arm in arms.iter().flatten() {
        let Some(dirs) = loads.counts.get(arm.link as usize) else {
            continue;
        };
        let c = match arm.dir {
            Some(0) => dirs[0],
            Some(1) => dirs[1],
            _ => dirs[0].saturating_add(dirs[1]),
        };
        sum = sum.saturating_add(c);
    }
    sum
}

fn group_weighted_queue(
    arms: &[Option<GroupArm>; 2],
    loads: &LinkLoads,
    cfg: &SignalConfig,
) -> f32 {
    let gw = cfg.gateway_weight.max(1.0);
    let mut sum = 0.0f32;
    for arm in arms.iter().flatten() {
        let Some(&dirs) = loads.counts.get(arm.link as usize) else {
            continue;
        };
        let clamp = |c: u16, storage: f32| {
            let c = f32::from(c);
            if cfg.clamp_at_storage {
                c.min(storage.max(1.0))
            } else {
                c
            }
        };
        let mut c = match arm.dir {
            Some(0) => clamp(dirs[0], arm.storage_cars),
            Some(1) => clamp(dirs[1], arm.storage_cars),
            _ => clamp(dirs[0], arm.storage_cars) + clamp(dirs[1], arm.storage_cars),
        };
        let mut len = arm.length_m;
        let mut gateway = arm.is_gateway;
        if cfg.use_upstream_chain {
            let n = usize::from(arm.upstream_len).min(MAX_UPSTREAM_HOPS);
            for (&(link, d), &storage) in arm.upstream[..n].iter().zip(&arm.upstream_storage[..n]) {
                if let Some(up) = loads.counts.get(link as usize) {
                    c += clamp(up[usize::from(d & 1)], storage);
                }
            }
            len += arm.upstream_m;
            gateway |= arm.upstream_gateway;
        }
        let w = if gateway { gw } else { 1.0 };
        let base = if cfg.normalize_demand {
            let lanes = f32::from(arm.lanes.max(1));
            let len_norm = 126.0 / len.clamp(80.0, 400.0);
            (c / lanes) * len_norm
        } else {
            c
        };
        sum += base * w;
    }
    sum
}

/// Storage of a link in cars (`lanes * len / 4.5`, at least 1).
fn storage_cars(lanes: u8, length_m: f32) -> f32 {
    let s = f32::from(lanes.max(1)) * length_m / 4.5;
    if s.is_finite() { s.max(1.0) } else { 1.0 }
}

/// Whether `link` is a car link for upstream-chain degree counting: valid
/// nodes, not in an excluded segment, and (when the snapshot carries real
/// road types) a car road type.
fn car_link_ok(snap: &GraphSnapshot, link: usize, has_real_road_types: bool) -> bool {
    let Some(l) = snap.links.get(link) else {
        return false;
    };
    let n = snap.nodes.len();
    let node_ok = |v: i32| usize::try_from(v).is_ok_and(|v| v < n);
    if !node_ok(l.node_a) || !node_ok(l.node_b) || l.node_a == l.node_b {
        return false;
    }
    if let Ok(seg) = usize::try_from(l.segment)
        && snap.segment_flags.get(seg).is_some_and(|f| f & 1 != 0)
    {
        return false;
    }
    !has_real_road_types || snap.road_type(link).is_some_and(is_car_road_type)
}

/// Rebuilds the node → car-link CSR adjacency (sync time only).
fn build_car_adjacency(
    snap: &GraphSnapshot,
    has_real_road_types: bool,
    offsets: &mut Vec<u32>,
    links: &mut Vec<u32>,
) {
    let n = snap.nodes.len();
    offsets.clear();
    offsets.resize(n + 1, 0);
    links.clear();
    for (i, l) in snap.links.iter().enumerate() {
        if !car_link_ok(snap, i, has_real_road_types) {
            continue;
        }
        for v in [l.node_a, l.node_b] {
            if let Some(o) = usize::try_from(v).ok().and_then(|v| offsets.get_mut(v + 1)) {
                *o += 1;
            }
        }
    }
    for v in 0..n {
        let prev = offsets.get(v).copied().unwrap_or(0);
        if let Some(o) = offsets.get_mut(v + 1) {
            *o += prev;
        }
    }
    links.resize(offsets.get(n).copied().unwrap_or(0) as usize, u32::MAX);
    let mut fill: Vec<u32> = offsets.get(..n).map(<[u32]>::to_vec).unwrap_or_default();
    for (i, l) in snap.links.iter().enumerate() {
        if !car_link_ok(snap, i, has_real_road_types) {
            continue;
        }
        for v in [l.node_a, l.node_b] {
            let Some(f) = usize::try_from(v).ok().and_then(|v| fill.get_mut(v)) else {
                continue;
            };
            if let Some(slot) = links.get_mut(*f as usize) {
                *slot = u32::try_from(i).unwrap_or(u32::MAX);
            }
            *f += 1;
        }
    }
}

/// Walks upstream from `arm` (incoming direction `dir`) through degree-2
/// nodes, filling the arm's fixed inline chain. Stops at any node whose car
/// degree is not 2 (junctions, dead ends), on a loop, after
/// [`MAX_UPSTREAM_HOPS`] links, or once the chain reaches `max_m` metres.
#[allow(clippy::too_many_arguments)]
fn walk_upstream(
    snap: &GraphSnapshot,
    adj_offsets: &[u32],
    adj_links: &[u32],
    bridges: &[bool],
    has_real_road_types: bool,
    max_m: f32,
    dir: u8,
    arm: &mut GroupArm,
) {
    arm.upstream_len = 0;
    arm.upstream_m = 0.0;
    arm.upstream_gateway = false;
    let Some(gl) = snap.links.get(arm.link as usize) else {
        return;
    };
    // Incoming dir 0 flows node_a -> node_b, so upstream is node_a.
    let mut node = if dir == 0 { gl.node_a } else { gl.node_b };
    let mut prev = arm.link;
    let mut n = 0usize;
    while n < MAX_UPSTREAM_HOPS && arm.upstream_m < max_m {
        let Ok(v) = usize::try_from(node) else { break };
        let (Some(&lo), Some(&hi)) = (adj_offsets.get(v), adj_offsets.get(v + 1)) else {
            break;
        };
        if hi.saturating_sub(lo) != 2 {
            break;
        }
        let Some(pair) = adj_links.get(lo as usize..hi as usize) else {
            break;
        };
        let next = if pair[0] == prev { pair[1] } else { pair[0] };
        if next == prev || next == arm.link || arm.upstream[..n].iter().any(|&(l, _)| l == next) {
            break;
        }
        let Some(nl) = snap.links.get(next as usize) else {
            break;
        };
        // Direction of travel INTO `node` on `next`.
        let (d, far) = if nl.node_b == node {
            (0u8, nl.node_a)
        } else if nl.node_a == node {
            (1u8, nl.node_b)
        } else {
            break;
        };
        let rt = snap.road_type(next as usize);
        let lanes = rt.map_or(1u8, |r| road_type_lanes_and_speed_kmh(r, 1, 50).0);
        let len = snap
            .lengths
            .get(next as usize)
            .copied()
            .filter(|l| l.is_finite() && *l > 0.0)
            .unwrap_or(126.0);
        if let (Some(e), Some(st)) = (arm.upstream.get_mut(n), arm.upstream_storage.get_mut(n)) {
            *e = (next, d);
            *st = storage_cars(lanes, len);
        }
        n += 1;
        arm.upstream_m += len;
        let is_bridge = bridges.get(next as usize).copied().unwrap_or(false);
        arm.upstream_gateway |= if has_real_road_types {
            rt.is_some_and(is_highway_road_type)
        } else {
            is_bridge
        };
        prev = next;
        node = far;
    }
    arm.upstream_len = u8::try_from(n).unwrap_or(0);
}

/// Average downstream exit fill ratio (`0..=1+`) for a signal group.
///
/// For a 2-arm opposing group, through-traffic exits onto the opposing arm's
/// outgoing direction (`1 - incoming_dir`), so averaging outgoing fill across
/// the group's own arms directly measures downstream spillback. On a 1-arm
/// T-junction stem, traffic must turn onto the cross group's outgoing arms, so
/// we inspect `other_arms` instead.
fn group_exit_fill(
    own_arms: &[Option<GroupArm>; 2],
    other_arms: &[Option<GroupArm>; 2],
    loads: &LinkLoads,
    max_speed: f32,
) -> f32 {
    let own_count = own_arms.iter().flatten().count();
    let probe = if own_count >= 2 { own_arms } else { other_arms };
    let mut fill_sum = 0.0f32;
    let mut n = 0u32;
    for arm in probe.iter().flatten() {
        let Some(in_dir) = arm.dir else {
            continue;
        };
        let Some(dirs) = loads.counts.get(arm.link as usize) else {
            continue;
        };
        let out_dir = usize::from(1 - in_dir);
        let cap = arm.exit_cap.max(1.0);
        // When live mean speeds are available (> 0.0), ignore fast-moving
        // free-flowing exits (`speed >= max_speed`) so healthy multi-lane
        // avenues are never mistaken for stopped spillback queues.
        let spd = loads
            .mean_speed
            .get(arm.link as usize)
            .map_or(0.0, |s| s[out_dir]);
        let fill = if spd > 0.0 && max_speed > 0.0 && spd >= max_speed {
            0.0
        } else {
            f32::from(dirs[out_dir]) / cap
        };
        fill_sum += fill;
        n += 1;
    }
    if n == 0 { 0.0 } else { fill_sum / (n as f32) }
}

/// Computes each group's green-wave progression offset (in 4 s clock units) by
/// projecting the junction's world `(x, z)` coordinate onto the unit axis of
/// that group's primary road link and dividing by `wave_speed`.
fn compute_wave_offsets(
    snap: Option<&GraphSnapshot>,
    shared_node: Option<i32>,
    arms: &[[Option<GroupArm>; 2]; 2],
    wave_speed: f32,
) -> [Option<f32>; 2] {
    let (Some(s), Some(nid)) = (snap, shared_node) else {
        return [None, None];
    };
    let Ok(ni) = usize::try_from(nid) else {
        return [None, None];
    };
    let Some(jn) = s.nodes.get(ni) else {
        return [None, None];
    };
    if !jn.x.is_finite() || !jn.z.is_finite() {
        return [None, None];
    }
    let mut out = [None; 2];
    for g in 0..2 {
        let Some(arm) = arms[g].iter().flatten().next() else {
            continue;
        };
        let Some(gl) = s.links.get(arm.link as usize) else {
            continue;
        };
        let (Ok(a), Ok(b)) = (usize::try_from(gl.node_a), usize::try_from(gl.node_b)) else {
            continue;
        };
        let (Some(na), Some(nb)) = (s.nodes.get(a), s.nodes.get(b)) else {
            continue;
        };
        let mut dx = nb.x - na.x;
        let mut dz = nb.z - na.z;
        let len = (dx * dx + dz * dz).sqrt();
        if !len.is_finite() || len < 1.0 {
            continue;
        }
        dx /= len;
        dz /= len;
        // Canonicalise axis sign so opposing links along the same corridor
        // share one consistent progression direction.
        if dx < -0.01 || (dx.abs() <= 0.01 && dz < 0.0) {
            dx = -dx;
            dz = -dz;
        }
        let proj = jn.x * dx + jn.z * dz;
        if proj.is_finite() {
            out[g] = Some(proj / wave_speed);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::SparseMemory;

    /// Helper that builds a synthetic `geom` object in `SparseMemory` with
    /// one 4-way signalised junction (group 0 = links 0 & 1, group 1 = links 2 & 3).
    struct FakeGeom {
        mem: SparseMemory,
        geom: u32,
        junc_addr: u32,
    }

    impl FakeGeom {
        fn one_signal(groups: [SignalGroup; 2], control_type: u32) -> Self {
            let mut mem = SparseMemory::new();
            let geom = 0x2000_0000u32;
            let junc_base = 0x2001_0000u32;
            let app_base = 0x2002_0000u32;
            let layout = SignalLayout::EA_10_3_6_0;

            // Map geom, junction vector (1 record), and 4 approaches.
            mem.map_zeroed(geom, 0x100);
            mem.map_zeroed(junc_base, layout.junction_stride as usize);
            mem.map_zeroed(app_base, (4 * layout.approach_stride) as usize);

            // Write geom + 0x14 junction vector (1 record of 0xd4 bytes).
            let jvec = EngineVec {
                first: junc_base,
                last: junc_base + layout.junction_stride,
                end: junc_base + layout.junction_stride,
            };
            mem.poke_slice(geom + layout.junctions, &[jvec]);

            // Write 4 approaches (links 0, 1, 2, 3, all end == 1 -> incoming dir 0).
            let avec = EngineVec {
                first: app_base,
                last: app_base + 4 * layout.approach_stride,
                end: app_base + 4 * layout.approach_stride,
            };
            mem.poke_slice(junc_base + layout.approaches_offset, &[avec]);
            for i in 0..4u32 {
                let a_addr = app_base + i * layout.approach_stride;
                let link_end = ((i << 1) | 1) as i32; // end == 1 -> dir 0 incoming
                mem.poke_slice(a_addr + layout.approach_link_end, &[link_end]);
                mem.poke_slice(a_addr + layout.approach_control_type, &[control_type]);
            }

            // Write the two signal groups at +0x94.
            mem.poke_slice(junc_base + layout.groups_offset, &groups);

            Self {
                mem,
                geom,
                junc_addr: junc_base,
            }
        }

        fn read_groups(&self) -> [SignalGroup; 2] {
            let mut out = [SignalGroup::default(); 2];
            let ok = self.mem.read_slice(
                self.junc_addr + SignalLayout::EA_10_3_6_0.groups_offset,
                &mut out,
            );
            assert!(ok);
            out
        }
    }

    fn default_groups() -> [SignalGroup; 2] {
        [
            SignalGroup {
                links: [0, 1],
                green: 3.75,
                yellow: 0.25,
                timer: 2.0,
                state: STATE_GREEN,
                ..SignalGroup::default()
            },
            SignalGroup {
                links: [2, 3],
                green: 3.75,
                yellow: 0.25,
                timer: 0.0,
                state: STATE_RED,
                ..SignalGroup::default()
            },
        ]
    }

    fn loads_for(counts: &[[u16; 2]]) -> LinkLoads {
        let mut l = LinkLoads::default();
        l.counts = counts.to_vec();
        l.mean_speed = vec![[0.0; 2]; counts.len()];
        l
    }

    #[test]
    fn proportional_split_favors_heavy_avenue_and_restores_on_kill() {
        let mut groups = default_groups();
        groups[0].green = 2.50;
        groups[1].green = 2.50;
        let mut fg = FakeGeom::one_signal(groups, CONTROL_SIGNAL_A);
        let cfg = SignalConfig {
            demand_ema_alpha: 1.0,
            enable_gap_out: false,
            write_green_only_on_red: false,
            ..SignalConfig::default()
        };
        let mut ctrl = AdaptiveSignalController::new(cfg, SignalLayout::EA_10_3_6_0);

        // Heavy demand on group 0 (links 0+1: 20 cars incoming dir 0), light on group 1 (2 cars).
        let loads = loads_for(&[[12, 0], [8, 0], [1, 0], [1, 0]]);
        let r = ctrl.tick(&mut fg.mem, fg.geom, None, &loads).unwrap();
        assert!(r.resynced);
        assert_eq!(r.signalised, 1);
        assert_eq!(r.green_writes, 2);

        let g = fg.read_groups();
        assert!(
            g[0].green > 3.2 && g[1].green < 1.2,
            "expected heavy group 0 to get much longer green, got {:?}",
            [g[0].green, g[1].green]
        );

        // Kill-switch restore returns both groups to exact vanilla 2.50.
        let rr = ctrl.restore_vanilla(&mut fg.mem, fg.geom);
        assert_eq!(rr.restored, 2);
        assert_eq!(rr.left, 0);
        let g_after = fg.read_groups();
        assert_eq!(g_after[0].green, 2.50);
        assert_eq!(g_after[1].green, 2.50);
    }

    #[test]
    fn write_green_only_on_red_defers_active_green_and_preserves_vanilla_on_resync() {
        let mut fg = FakeGeom::one_signal(default_groups(), CONTROL_SIGNAL_A);
        let cfg = SignalConfig {
            demand_ema_alpha: 1.0,
            write_green_only_on_red: true,
            ..SignalConfig::default()
        };
        let mut ctrl = AdaptiveSignalController::new(cfg, SignalLayout::EA_10_3_6_0);

        // Group 0 is STATE_GREEN, group 1 is STATE_RED -> only group 1 should be written.
        let loads = loads_for(&[[12, 0], [8, 0], [1, 0], [1, 0]]);
        let r = ctrl.tick(&mut fg.mem, fg.geom, None, &loads).unwrap();
        assert_eq!(r.green_writes, 1);
        let g1 = fg.read_groups();
        assert_eq!(g1[0].green, 3.75);
        assert!(g1[1].green < 2.5);

        // Force a resync (e.g. road edit elsewhere) while group 1 holds our modified green:
        // original vanilla_green (3.75) MUST be preserved for kill-switch restore!
        ctrl.synced_key = None;
        let r2 = ctrl.tick(&mut fg.mem, fg.geom, None, &loads).unwrap();
        assert!(r2.resynced);
        let rr = ctrl.restore_vanilla(&mut fg.mem, fg.geom);
        assert_eq!(rr.restored, 1);
        assert_eq!(fg.read_groups()[1].green, 3.75);
    }

    #[test]
    fn empty_green_gaps_out_immediately_when_cross_street_waits() {
        let mut groups = default_groups();
        // Group 0 has been green for 1.75 units (3.75 - 2.0) and still has 2.0 left.
        groups[0].state = STATE_GREEN;
        groups[0].timer = 2.0;
        groups[1].state = STATE_RED;

        let mut fg = FakeGeom::one_signal(groups, CONTROL_SIGNAL_A);
        let cfg = SignalConfig {
            demand_ema_alpha: 1.0,
            enable_gap_out: true,
            gap_out_min_cross_cars: 2,
            gap_out_min_elapsed: 0.75,
            ..SignalConfig::default()
        };
        let mut ctrl = AdaptiveSignalController::new(cfg, SignalLayout::EA_10_3_6_0);

        // 0 cars on active green (links 0, 1); 5 cars waiting on red cross-street (links 2, 3).
        let loads = loads_for(&[[0, 4], [0, 3], [3, 0], [2, 0]]);
        let r = ctrl.tick(&mut fg.mem, fg.geom, None, &loads).unwrap();
        assert_eq!(r.gap_outs, 1);

        let g = fg.read_groups();
        assert!((g[0].timer - cfg.gap_out_clamp_timer).abs() < 1e-6);
    }

    #[test]
    fn respects_emergency_preemption_ped_calls_and_yellow() {
        // 1) Emergency pre-emption defers all writes.
        let mut groups = default_groups();
        groups[0].preempt = 1;
        let mut fg = FakeGeom::one_signal(groups, CONTROL_SIGNAL_A);
        let mut ctrl =
            AdaptiveSignalController::new(SignalConfig::default(), SignalLayout::EA_10_3_6_0);
        let loads = loads_for(&[[0, 0], [0, 0], [10, 0], [10, 0]]);
        let r = ctrl.tick(&mut fg.mem, fg.geom, None, &loads).unwrap();
        assert_eq!(r.deferred_safety, 1);
        assert_eq!(r.green_writes, 0);
        assert_eq!(r.gap_outs, 0);

        // 2) Yellow phase is never cut by gap-out.
        let mut ygroups = default_groups();
        ygroups[0].state = STATE_YELLOW;
        ygroups[0].timer = 0.25;
        let mut fg2 = FakeGeom::one_signal(ygroups, CONTROL_SIGNAL_A);
        let mut ctrl2 =
            AdaptiveSignalController::new(SignalConfig::default(), SignalLayout::EA_10_3_6_0);
        let r2 = ctrl2.tick(&mut fg2.mem, fg2.geom, None, &loads).unwrap();
        assert_eq!(r2.gap_outs, 0);
        assert_eq!(fg2.read_groups()[0].timer, 0.25);
    }

    #[test]
    fn skips_non_signalised_intersections() {
        // Control type 3 = all-way stop, not a traffic signal.
        let mut fg = FakeGeom::one_signal(default_groups(), 3);
        let mut ctrl =
            AdaptiveSignalController::new(SignalConfig::default(), SignalLayout::EA_10_3_6_0);
        let loads = loads_for(&[[10, 0], [10, 0], [0, 0], [0, 0]]);
        let r = ctrl.tick(&mut fg.mem, fg.geom, None, &loads).unwrap();
        assert_eq!(r.total_junctions, 1);
        assert_eq!(r.signalised, 0);
        assert_eq!(r.green_writes, 0);
    }

    /// Live Riverbend: the vanilla controller keeps decrementing the red
    /// group's timer (min -2431 observed). Such junctions must still be
    /// controlled; a green group with a wild timer must still be rejected.
    #[test]
    fn red_group_timer_drift_is_accepted_but_green_timer_is_bounded() {
        let mut groups = default_groups();
        groups[1].state = STATE_RED;
        groups[1].timer = -2400.0;
        let mut fg = FakeGeom::one_signal(groups, CONTROL_SIGNAL_A);
        let mut ctrl =
            AdaptiveSignalController::new(SignalConfig::default(), SignalLayout::EA_10_3_6_0);
        let loads = loads_for(&[[12, 0], [8, 0], [1, 0], [1, 0]]);
        let r = ctrl.tick(&mut fg.mem, fg.geom, None, &loads).unwrap();
        assert_eq!(r.signalised, 1);
        assert_eq!(r.invalid_records, 0);
        assert!(r.green_writes > 0);

        let mut bad = default_groups();
        bad[0].state = STATE_GREEN;
        bad[0].timer = -2400.0;
        let mut fg2 = FakeGeom::one_signal(bad, CONTROL_SIGNAL_A);
        let mut ctrl2 =
            AdaptiveSignalController::new(SignalConfig::default(), SignalLayout::EA_10_3_6_0);
        let r2 = ctrl2.tick(&mut fg2.mem, fg2.geom, None, &loads).unwrap();
        assert_eq!(r2.signalised, 0);
        assert_eq!(r2.green_writes, 0);
    }

    #[test]
    fn graph_snapshot_crosscheck_rejects_inconsistent_end_bits() {
        use crate::mirror::GraphLink;
        let mut fg = FakeGeom::one_signal(default_groups(), CONTROL_SIGNAL_A);
        let loads = loads_for(&[[10, 0], [10, 0], [1, 0], [1, 0]]);

        // Valid: all 4 links have node_b == 99 (matches end == 1).
        let mut good = GraphSnapshot::default();
        for i in 0..4i32 {
            good.links.push(GraphLink {
                node_a: i,
                node_b: 99,
                ..GraphLink::default()
            });
        }
        let mut ctrl =
            AdaptiveSignalController::new(SignalConfig::default(), SignalLayout::EA_10_3_6_0);
        let r = ctrl
            .tick(&mut fg.mem, fg.geom, Some(&good), &loads)
            .unwrap();
        assert_eq!(r.signalised, 1);

        // Invalid: link 2 has node_b == 77 != 99 -> fails closed (signalised == 0).
        good.links[2].node_b = 77;
        ctrl.reset();
        let r_bad = ctrl
            .tick(&mut fg.mem, fg.geom, Some(&good), &loads)
            .unwrap();
        assert_eq!(r_bad.signalised, 0);
        assert_eq!(r_bad.green_writes, 0);
    }

    #[test]
    fn heavy_load_expands_cycle_and_gateway_bridge_boosts_priority() {
        let mut groups = default_groups();
        groups[0].green = 2.00;
        groups[1].green = 2.00;
        let mut fg = FakeGeom::one_signal(groups, CONTROL_SIGNAL_A);
        let cfg = SignalConfig {
            demand_ema_alpha: 1.0,
            enable_gap_out: false,
            enable_spillback: false,
            enable_green_wave: false,
            write_green_only_on_red: false,
            ..SignalConfig::default()
        };
        let mut ctrl = AdaptiveSignalController::new(cfg, SignalLayout::EA_10_3_6_0);

        // 40 incoming cars on group 0 (link 0 is a highway gateway bridge), 2 on group 1.
        let loads = loads_for(&[[30, 0], [10, 0], [1, 0], [1, 0]]);
        let bridges = [true, false, false, false];
        let r = ctrl
            .tick_with_bridges(&mut fg.mem, fg.geom, None, &bridges, &loads)
            .unwrap();
        assert_eq!(r.green_writes, 2);

        let g = fg.read_groups();
        assert!(
            g[0].green > 3.2 && g[0].green <= cfg.max_green,
            "expected expanded arterial green in (3.2, {}], got {:?}",
            cfg.max_green,
            [g[0].green, g[1].green]
        );
        assert!(
            g[0].green + g[1].green >= cfg.max_cycle - 0.1
                && g[0].green + g[1].green <= cfg.max_cycle + 0.01,
            "expected bounded expanded total cycle near {}, got {}",
            cfg.max_cycle,
            g[0].green + g[1].green
        );
    }

    #[test]
    fn spillback_throttles_packed_stopped_exit_but_ignores_fast_avenue() {
        let mut fg = FakeGeom::one_signal(default_groups(), CONTROL_SIGNAL_A);
        let cfg = SignalConfig {
            demand_ema_alpha: 1.0,
            enable_gap_out: false,
            enable_green_wave: false,
            enable_spillback: true,
            spillback_start_fill: 0.55,
            spillback_max_discount: 0.85,
            write_green_only_on_red: false,
            ..SignalConfig::default()
        };
        let mut ctrl = AdaptiveSignalController::new(cfg, SignalLayout::EA_10_3_6_0);

        // 1) Packed AND slow/stopped exit (speed = 0.0) triggers spillback throttling.
        let loads = loads_for(&[[8, 18], [8, 18], [8, 0], [8, 0]]);
        let r = ctrl.tick(&mut fg.mem, fg.geom, None, &loads).unwrap();
        assert_eq!(r.spillback_throttles, 1);

        let g = fg.read_groups();
        assert!(
            g[1].green > g[0].green + 2.0,
            "expected clear cross-street group 1 to get more green than spillback-blocked group 0, got {:?}",
            [g[0].green, g[1].green]
        );

        // 2) Same occupancy BUT moving fast (speed = 1.45 >= 0.75) must NOT be throttled!
        let mut fast_loads = loads;
        fast_loads.mean_speed = vec![[1.45, 1.45]; 4];
        let r_fast = ctrl.tick(&mut fg.mem, fg.geom, None, &fast_loads).unwrap();
        assert_eq!(r_fast.spillback_throttles, 0);
    }

    #[test]
    fn timed_green_wave_nudges_timer_once_per_green_phase() {
        use crate::mirror::{GraphLink, GraphNode};
        let mut groups = default_groups();
        groups[0].green = 8.0;
        groups[0].timer = 5.0;
        groups[0].state = STATE_GREEN;
        let mut fg = FakeGeom::one_signal(groups, CONTROL_SIGNAL_A);

        // Build geometry: shared junction node 4 at (220, 0, 0) with E-W links 0/1 and N-S links 2/3.
        let mut snap = GraphSnapshot {
            nodes: vec![
                GraphNode {
                    x: 100.0,
                    y: 0.0,
                    z: 0.0,
                },
                GraphNode {
                    x: 340.0,
                    y: 0.0,
                    z: 0.0,
                },
                GraphNode {
                    x: 220.0,
                    y: 0.0,
                    z: -120.0,
                },
                GraphNode {
                    x: 220.0,
                    y: 0.0,
                    z: 120.0,
                },
                GraphNode {
                    x: 220.0,
                    y: 0.0,
                    z: 0.0,
                },
            ],
            ..GraphSnapshot::default()
        };
        for i in 0..4i32 {
            snap.links.push(GraphLink {
                node_a: i,
                node_b: 4,
                ..GraphLink::default()
            });
            snap.lengths.push(120.0);
        }

        let cfg = SignalConfig {
            demand_ema_alpha: 1.0,
            enable_gap_out: false,
            enable_spillback: false,
            enable_green_wave: true,
            ..SignalConfig::default()
        };
        let mut ctrl = AdaptiveSignalController::new(cfg, SignalLayout::EA_10_3_6_0);
        // Set master clock directly in 4 s clock units (no 0.25 double-scaling).
        ctrl.advance_clock(10.0);
        let loads = loads_for(&[[10, 0], [8, 0], [1, 0], [1, 0]]);
        let r1 = ctrl
            .tick(&mut fg.mem, fg.geom, Some(&snap), &loads)
            .unwrap();
        assert_eq!(r1.green_wave_nudges, 1);
        let t_after_1 = fg.read_groups()[0].timer;
        assert!((t_after_1 - 5.0).abs() <= cfg.green_wave_max_nudge + 1e-5);
        assert!(t_after_1 >= 0.45);

        // Second tick in the same green phase must NOT nudge again.
        let r2 = ctrl
            .tick(&mut fg.mem, fg.geom, Some(&snap), &loads)
            .unwrap();
        assert_eq!(r2.green_wave_nudges, 0);
        assert_eq!(fg.read_groups()[0].timer, t_after_1);
    }

    // ---- v4.1 (§24) -----------------------------------------------------

    /// `(node_a, node_b, length, road_type)` links over `nodes` nodes, one
    /// segment per link.
    fn snap_of(nodes: usize, links: &[(i32, i32, f32, i32)], fingerprint: u64) -> GraphSnapshot {
        use crate::mirror::{GraphLink, GraphNode, GraphSegment};
        let mut s = GraphSnapshot {
            fingerprint,
            ..GraphSnapshot::default()
        };
        for i in 0..nodes {
            s.nodes.push(GraphNode {
                x: i as f32 * 50.0,
                y: 0.0,
                z: (i % 3) as f32 * 40.0,
            });
        }
        for (i, &(a, b, len, rt)) in links.iter().enumerate() {
            s.links.push(GraphLink {
                node_a: a,
                node_b: b,
                end_a: -1,
                end_b: -1,
                conn_a: -1,
                conn_b: -1,
                segment: i as i32,
            });
            s.lengths.push(len);
            s.segment_flags.push(0);
            s.segments.push(GraphSegment {
                road_type: rt,
                first_link: i as i32,
                last_link: i as i32,
                link_count: 1,
                reserved: [-1, -1],
            });
        }
        s
    }

    /// n125-like junction J (node 0): group 0 = links 0/1 (200 m streets),
    /// group 1 = link 2 (60 m stub `L122`, vanilla green 5.25) + link 3.
    /// Upstream of the stub: `L116` (4) → `L27` (5, highway) → `L26` (6,
    /// highway, dead end). Link 3 starts at a degree-3 node.
    fn n125_snap(stub_len: f32, fingerprint: u64) -> GraphSnapshot {
        snap_of(
            10,
            &[
                (1, 0, 200.0, 149),    // 0: A -> J
                (2, 0, 200.0, 149),    // 1: B -> J
                (3, 0, stub_len, 149), // 2: S -> J (stub)
                (4, 0, 200.0, 149),    // 3: X -> J
                (5, 3, 150.0, 149),    // 4: T -> S
                (6, 5, 150.0, 36),     // 5: U -> T (highway)
                (7, 6, 150.0, 36),     // 6: W -> U (highway, W dead end)
                (4, 8, 100.0, 149),    // 7: X -> Y
                (4, 9, 100.0, 149),    // 8: X -> Z
            ],
            fingerprint,
        )
    }

    fn n125_groups() -> [SignalGroup; 2] {
        let mut g = default_groups();
        g[0].green = 3.75;
        g[1].green = 5.25;
        g
    }

    fn n125_loads() -> LinkLoads {
        loads_for(&[
            [6, 0],
            [6, 0],
            [2, 0],
            [1, 0],
            [10, 0],
            [12, 0],
            [8, 0],
            [0, 0],
            [0, 0],
        ])
    }

    #[test]
    fn v4_1_config_enables_the_section_24_fixes() {
        let v = SignalConfig::v4_1();
        let d = SignalConfig::default();
        assert!(v.use_upstream_chain && v.clamp_at_storage && v.respect_vanilla_green_floor);
        assert!(!d.use_upstream_chain && !d.clamp_at_storage && !d.respect_vanilla_green_floor);
        assert_eq!((v.min_green, v.max_green), (1.0, 5.25));
        assert_eq!((v.min_cycle, v.max_cycle), (2.5, 9.0));
        assert_eq!(v.cycle_saturation_cars, 20.0);
        assert_eq!(v.gateway_weight, 1.35);
        assert!(v.write_green_only_on_red);
        // v4 defaults unchanged.
        assert_eq!((d.min_green, d.max_green, d.max_cycle), (0.75, 3.75, 4.50));
        assert_eq!(d.upstream_chain_max_m, 600.0);
    }

    #[test]
    fn n125_stub_sees_upstream_highway_chain_and_becomes_gateway() {
        let snap = n125_snap(60.0, 1);
        let loads = n125_loads();
        let cfg = |base: SignalConfig| SignalConfig {
            demand_ema_alpha: 1.0,
            ..base
        };

        let mut fg = FakeGeom::one_signal(n125_groups(), CONTROL_SIGNAL_A);
        let mut v41 =
            AdaptiveSignalController::new(cfg(SignalConfig::v4_1()), SignalLayout::EA_10_3_6_0);
        let r = v41.tick(&mut fg.mem, fg.geom, Some(&snap), &loads).unwrap();
        assert_eq!(r.signalised, 1);
        let stub = v41.junctions[0].arms[1][0].unwrap();
        assert_eq!(stub.link, 2);
        assert_eq!(stub.lanes, 2);
        assert_eq!(stub.upstream_len, 3);
        assert_eq!(&stub.upstream[..3], &[(4, 0), (5, 0), (6, 0)]);
        assert_eq!(stub.upstream_m, 450.0);
        assert!(stub.upstream_gateway, "L27/L26 are highway (rt 36)");
        assert!(!stub.is_gateway, "the stub itself is not a bridge");
        // Link 3 starts at a degree-3 node; link 0 at a dead end.
        assert_eq!(v41.junctions[0].arms[1][1].unwrap().upstream_len, 0);
        assert_eq!(v41.junctions[0].arms[0][0].unwrap().upstream_len, 0);
        let g41 = fg.read_groups()[1].green;

        // v4 only sees the 2 cars on the 60 m stub.
        let mut fg4 = FakeGeom::one_signal(n125_groups(), CONTROL_SIGNAL_A);
        let mut v4 =
            AdaptiveSignalController::new(cfg(SignalConfig::default()), SignalLayout::EA_10_3_6_0);
        v4.tick(&mut fg4.mem, fg4.geom, Some(&snap), &loads)
            .unwrap();
        let g4 = fg4.read_groups()[1].green;
        assert!(
            g41 > g4 + 2.0,
            "upstream chain demand must lengthen the stub's green: v4.1 {g41} vs v4 {g4}"
        );
        assert!(g41 <= 5.25 + 1e-6);
        // The chain is sync-time only: the same arms without the flag.
        let mut no_chain = AdaptiveSignalController::new(
            cfg(SignalConfig {
                use_upstream_chain: false,
                ..SignalConfig::v4_1()
            }),
            SignalLayout::EA_10_3_6_0,
        );
        let mut fg5 = FakeGeom::one_signal(n125_groups(), CONTROL_SIGNAL_A);
        no_chain
            .tick(&mut fg5.mem, fg5.geom, Some(&snap), &loads)
            .unwrap();
        assert!(fg5.read_groups()[1].green < g41);
    }

    #[test]
    fn upstream_walk_caps_at_600m_and_8_hops() {
        // Straight chain: arm link 0 (node 1 -> J 0), then node k+1 -> k.
        let chain = |len: f32| {
            let mut links = vec![(1, 0, 100.0, 149)];
            for k in 1..14 {
                links.push((k + 1, k, len, 149));
            }
            snap_of(16, &links, 7)
        };
        let walk = |snap: &GraphSnapshot| {
            let (mut off, mut adj) = (Vec::new(), Vec::new());
            build_car_adjacency(snap, true, &mut off, &mut adj);
            let mut arm = GroupArm {
                link: 0,
                dir: Some(0),
                ..GroupArm::default()
            };
            walk_upstream(snap, &off, &adj, &[], true, 600.0, 0, &mut arm);
            arm
        };
        let a = walk(&chain(100.0));
        assert_eq!((a.upstream_len, a.upstream_m), (6, 600.0), "600 m cap");
        assert_eq!(a.upstream[0], (1, 0));
        assert_eq!(a.upstream[5], (6, 0));
        assert!(!a.upstream_gateway);
        let b = walk(&chain(50.0));
        assert_eq!((b.upstream_len, b.upstream_m), (8, 400.0), "8-hop cap");
        // Reversed link orientation upstream: incoming dir is 1.
        let mut rev = chain(100.0);
        rev.links[1].node_a = 1;
        rev.links[1].node_b = 2;
        let c = walk(&rev);
        assert_eq!(c.upstream[0], (1, 1));
        assert_eq!(c.upstream[1], (2, 0));
        // An excluded / non-car link counts for nothing: the walk stops there.
        let mut cut = chain(100.0);
        cut.segment_flags[3] = 1;
        assert_eq!(walk(&cut).upstream_len, 2);
        let mut rail = chain(100.0);
        rail.segments[2].road_type = 38; // not a car road type
        assert_eq!(walk(&rail).upstream_len, 1);
    }

    #[test]
    fn respect_vanilla_green_floor_preserves_5_25() {
        let snap = n125_snap(60.0, 1);
        let quiet = loads_for(&[[0, 0]; 9]);
        // v4: the quiet branch clamps 5.25 down to max_green 3.75.
        let mut fg = FakeGeom::one_signal(n125_groups(), CONTROL_SIGNAL_A);
        let mut v4 =
            AdaptiveSignalController::new(SignalConfig::default(), SignalLayout::EA_10_3_6_0);
        let r = v4.tick(&mut fg.mem, fg.geom, Some(&snap), &quiet).unwrap();
        assert_eq!(r.green_writes, 1);
        assert_eq!(fg.read_groups()[1].green, 3.75);

        // v4.1: exact vanilla, nothing written.
        let mut fg = FakeGeom::one_signal(n125_groups(), CONTROL_SIGNAL_A);
        let mut v41 =
            AdaptiveSignalController::new(SignalConfig::v4_1(), SignalLayout::EA_10_3_6_0);
        for _ in 0..5 {
            let r = v41.tick(&mut fg.mem, fg.geom, Some(&snap), &quiet).unwrap();
            assert_eq!(r.green_writes, 0);
        }
        assert_eq!(fg.read_groups()[1].green, 5.25);

        // Busy junction with a cfg max_green below vanilla: the floor lifts
        // the ceiling to 5.25 instead of clamping at 3.75.
        let mut heavy = n125_loads();
        heavy.counts[2] = [20, 0];
        heavy.counts[0] = [0, 0];
        heavy.counts[1] = [0, 0];
        let run = |floor: bool| {
            let mut fg = FakeGeom::one_signal(n125_groups(), CONTROL_SIGNAL_A);
            let cfg = SignalConfig {
                demand_ema_alpha: 1.0,
                max_green: 3.75,
                respect_vanilla_green_floor: floor,
                ..SignalConfig::v4_1()
            };
            let mut c = AdaptiveSignalController::new(cfg, SignalLayout::EA_10_3_6_0);
            c.tick(&mut fg.mem, fg.geom, Some(&snap), &heavy).unwrap();
            fg.read_groups()[1].green
        };
        assert_eq!(run(false), 3.75);
        assert_eq!(run(true), 5.25);
    }

    #[test]
    fn road_edit_in_place_invalidates_cached_arms() {
        let loads = n125_loads();
        let cfg = SignalConfig {
            demand_ema_alpha: 1.0,
            ..SignalConfig::v4_1()
        };
        let mut fg = FakeGeom::one_signal(n125_groups(), CONTROL_SIGNAL_A);
        let mut c = AdaptiveSignalController::new(cfg, SignalLayout::EA_10_3_6_0);
        let snap = n125_snap(60.0, 1);
        assert!(
            c.tick(&mut fg.mem, fg.geom, Some(&snap), &loads)
                .unwrap()
                .resynced
        );
        assert!(
            !c.tick(&mut fg.mem, fg.geom, Some(&snap), &loads)
                .unwrap()
                .resynced
        );
        let written = fg.read_groups()[1].green;
        assert_ne!(written, 5.25, "the test needs a modified green");

        // Same geom, same junction vector: only the graph changed (the stub
        // was redrawn longer and L26 became a plain street).
        let mut edited = n125_snap(90.0, 2);
        edited.segments[5].road_type = 149;
        edited.segments[6].road_type = 149;
        let r = c.tick(&mut fg.mem, fg.geom, Some(&edited), &loads).unwrap();
        assert!(r.resynced, "fingerprint change must resync");
        let stub = c.junctions[0].arms[1][0].unwrap();
        assert_eq!(stub.length_m, 90.0);
        assert_eq!(stub.storage_cars, 2.0 * 90.0 / 4.5);
        assert!(!stub.upstream_gateway, "stale gateway flag cleared");
        // Vanilla baseline survives the resync.
        assert_eq!(c.junctions[0].vanilla_green, [3.75, 5.25]);
        let rr = c.restore_vanilla(&mut fg.mem, fg.geom);
        assert_eq!(rr.restored, 1);
        assert_eq!(fg.read_groups()[1].green, 5.25);
    }

    #[test]
    fn clamp_at_storage_caps_lot_stacks() {
        let arm = GroupArm {
            link: 0,
            dir: Some(0),
            lanes: 1,
            length_m: 90.0,
            storage_cars: storage_cars(1, 90.0),
            ..GroupArm::default()
        };
        assert_eq!(arm.storage_cars, 20.0);
        let arms = [Some(arm), None];
        let loads = loads_for(&[[200, 0]]);
        let raw = SignalConfig {
            normalize_demand: false,
            ..SignalConfig::default()
        };
        assert_eq!(group_weighted_queue(&arms, &loads, &raw), 200.0);
        let clamped = SignalConfig {
            clamp_at_storage: true,
            ..raw
        };
        assert_eq!(group_weighted_queue(&arms, &loads, &clamped), 20.0);
        let small = loads_for(&[[7, 0]]);
        assert_eq!(group_weighted_queue(&arms, &small, &clamped), 7.0);
    }
}
