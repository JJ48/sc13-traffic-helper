//! Multi-build live-memory profile resolver.
//!
//! Hook targets are never trusted as bare VAs. A [`BuildProfile`] names the
//! exact build (on-disk SHA-256 + in-memory PE identity) and carries a set of
//! anchors that must *all* verify against the **live, decrypted** image
//! before anything is hooked:
//!
//! 1. PE identity: `MZ`/`PE`, machine `i386`, `TimeDateStamp`, `SizeOfImage`,
//!    `ImageBase` and the large-address-aware flag.
//! 2. RTTI class anchors: `vtable[-1]` → MSVC complete object locator
//!    (signature 0, expected `this` offset) → type descriptor name, plus the
//!    expected function in each listed vtable slot.
//! 3. Code anchors: byte signatures (with `??` wildcards for relocated
//!    operands) at each function we hook or whose semantics we rely on.
//!
//! Any mismatch makes the resolver return an error, and the runtime stays
//! vanilla (fail closed). A profile that is not fully captured yet is
//! [`ProfileStatus::Incomplete`] and never resolves.
//!
//! The struct layouts the mirror reads (`cTransportVehicle`, road graph) are
//! also build-specific and live in the profile ([`TransportLayout`],
//! [`GraphLayout`]).

use core::fmt;

use crate::bus_dispatch::BusLayout;
use crate::flow_writer::PathPoolLayout;
use crate::memory::{EngineMemory, EngineMemoryExt};
use crate::signals::SignalLayout;

/// `IMAGE_FILE_LARGE_ADDRESS_AWARE`.
pub const IMAGE_FILE_LARGE_ADDRESS_AWARE: u16 = 0x0020;
/// `IMAGE_FILE_MACHINE_I386`.
pub const IMAGE_FILE_MACHINE_I386: u16 = 0x014c;

/// In-memory PE header identity of a build.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PeIdentity {
    /// Preferred and actual image base (no ASLR on the supported builds).
    pub image_base: u32,
    /// `IMAGE_FILE_HEADER::TimeDateStamp`.
    pub time_date_stamp: u32,
    /// `IMAGE_OPTIONAL_HEADER32::SizeOfImage`.
    pub size_of_image: u32,
    /// Require `IMAGE_FILE_LARGE_ADDRESS_AWARE` (4 GiB VAS for the runtime).
    pub require_laa: bool,
}

/// MSVC RTTI class anchor: a vtable whose RTTI and slots must match.
#[derive(Clone, Copy, Debug)]
pub struct ClassAnchor {
    /// Mangled type descriptor name, e.g. `.?AVcTransportVehicle@SC@@`.
    pub mangled: &'static str,
    /// VA of the vtable (first slot).
    pub vtable: u32,
    /// Expected complete-object-locator `offset` (0 = primary vtable).
    pub this_offset: u32,
    /// `(slot index, expected function VA)` pairs.
    pub slots: &'static [(u32, u32)],
}

/// Code byte signature anchor.
#[derive(Clone, Copy, Debug)]
pub struct CodeAnchor {
    /// Human name (for diagnostics).
    pub name: &'static str,
    /// VA of the first signature byte.
    pub va: u32,
    /// Space-separated hex bytes; `??` matches any byte.
    pub signature: &'static str,
}

/// A hook installed by patching one vtable slot.
#[derive(Clone, Copy, Debug)]
pub struct VtableHookTarget {
    /// Index into [`BuildProfile::classes`].
    pub class: usize,
    /// Slot index.
    pub slot: u32,
}

/// Build-specific `SC::cTransportVehicle` offsets (Phase 1 §10, §12, §14).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TransportLayout {
    /// Handler ID (`+0x30`): cartraffic `0x54ABDF8C`, drone `0xCAD37BD0`,
    /// boat `0x6AFE622F` (all three share the vtable and the road graph).
    pub handler_id: u32,
    /// `std::vector<f32>` extra link cost, per direction (`+0x84`, `+0x94`).
    /// Read by `cVehiclePathPool::UpdateVertex` through `[pool+8|+0xc]`.
    pub extra_cost: [u32; 2],
    /// Road graph pointer (same value as every pool's `[pool+4]`).
    pub graph_ptr: u32,
    /// `std::vector` of 56-byte per-link load records (`+0x110`).
    pub link_loads: u32,
    /// Graph revision last synced by `DtUpdate` (`+0xd8`; diagnostic).
    pub synced_revision: u32,
    /// Road-network geometry pointer (`+0xdc`: per-intersection signal records).
    pub geom_ptr: u32,
}

/// Build-specific shared road graph offsets (Phase 1 §10).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GraphLayout {
    /// `std::vector` of 12-byte nodes `{x, y, z}`.
    pub nodes: u32,
    /// `std::vector` of 28-byte links.
    pub links: u32,
    /// `std::vector<f32>` static link length.
    pub lengths: u32,
    /// `std::vector<u32>` per-segment flags (bit 0 = excluded).
    pub segment_flags: u32,
    /// `std::vector` of 24-byte segments.
    pub segments: u32,
}

/// `cTransportVehicle` vtable slot of vanilla's congestion-penalty writer
/// (§24.1): slot 37 (`0x7368E0`) calls `[vtable + 0xFC]` at `0x736903`.
pub const PENALTY_WRITER_SLOT: u32 = 63;
/// Vanilla penalty writer `0x7210B0` (the 2/6/16 occupancy-band formula).
pub const PENALTY_WRITER_VA: u32 = 0x0072_10B0;
/// VA of slot 63 in the `cTransportVehicle` vtable (`0xD26B84 + 63 * 4`).
pub const PENALTY_WRITER_SLOT_VA: u32 = 0x00D2_6C80;
/// Notify-record vector, direction 0 (`cTransportVehicle + 0x188`).
pub const NOTIFY_VEC_0_OFFSET: u32 = 0x188;
/// Notify-record vector, direction 1 (`cTransportVehicle + 0x198`).
pub const NOTIFY_VEC_1_OFFSET: u32 = 0x198;
/// Cyclic notify stamp cursor (`cTransportVehicle + 0x130`, `i32`), bumped
/// by slot 46 (`0x721F40`) from inside `0x7210B0` (§25 `[V]`).
pub const NOTIFY_CURSOR_OFFSET: u32 = 0x130;
/// Relocation-agnostic prologue of `0x7210B0` (§25 `[V]`):
/// `push ebp; mov ebp,esp; and esp,-8; sub esp,0x40; push ebx/ebp/esi/edi;
/// mov ebp,ecx; movss xmm0,[0xD84CDC]` (the absolute operand is wildcarded).
pub const PENALTY_WRITER_PROLOGUE: &str =
    "55 8B EC 83 E4 F8 83 EC 40 53 55 56 57 8B E9 F3 0F 10 05 ?? ?? ?? ??";

/// Slot-63 penalty writer + `changed` notify records (Phase 1 §24.1, §25).
///
/// Vanilla `0x7210B0` is `void __thiscall(cTransportVehicle* this)` (no
/// stack arguments, plain `ret` at `0x721457`, §25 `[V]`). It stores, for
/// every link `i` and direction `d`, `extra[d][i]` (`+0x84/+0x94`), bumps
/// the cyclic cursor `+0x130` through slot 46 (`0x721F40`), updates the
/// dynamic fleet cap `+0x2AC` and a 12-byte notify record in the
/// `std::vector` at `+0x188/+0x198`:
///
/// | offset | type  | field                                                 |
/// |--------|-------|-------------------------------------------------------|
/// | `+0x00`| `f32` | `ratio` (clamped to `[0, 1]`)                         |
/// | `+0x04`| `i32` | `stamp` (cursor `+0x130` at the crossing)             |
/// | `+0x08`| `u8`  | `changed` (auto-cleared once `stamp == cursor` again) |
/// | `+0x09`| -     | padding (3 bytes)                                     |
///
/// Slot 42 (`0x7240A0`) calls `0x89F410 → UpdateVertex` when
/// `rec188[i].changed | rec198[i].changed` is set (or the load delta is
/// non-zero), which is how LPA\* learns about a new penalty. A writer that
/// sets `changed` must also set `stamp = cursor`, or `0x7210B0` would only
/// clear it at an arbitrary later wrap.
///
/// Only [`ProfileStatus::Verified`] layouts with a known hook ABI are ever
/// hooked (fail closed otherwise).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PenaltyWriterLayout {
    /// Index into [`BuildProfile::classes`] (`cTransportVehicle`).
    pub class: usize,
    /// Vtable slot index (63).
    pub penalty_writer_slot: u32,
    /// Original function in that slot (`0x7210B0`).
    pub penalty_writer_va: u32,
    /// VA of the slot itself (`0xD26C80`); cross-checked against
    /// `vtable + slot * 4`.
    pub penalty_writer_slot_va: u32,
    /// Bytes of stack arguments popped by the original (`ret N`): `Some(0)`
    /// = `void __thiscall(this)`, `Some(4)` = `void __thiscall(this, f32)`.
    /// `None` until captured from the image (the hook is never installed).
    pub stack_arg_bytes: Option<u32>,
    /// Byte signature of the original's prologue at `penalty_writer_va`
    /// (`??` = relocated operand), checked live before hooking.
    pub prologue_signature: &'static str,
    /// Notify-record vector, direction 0 (`+0x188`).
    pub notify_vec_0_offset: u32,
    /// Notify-record vector, direction 1 (`+0x198`).
    pub notify_vec_1_offset: u32,
    /// Notify record size (12 bytes, §24.1).
    pub notify_record_stride: u32,
    /// Offset of the `f32` occupancy `ratio` inside a record.
    pub notify_ratio_offset: u32,
    /// Offset of the `i32` `stamp` (cursor at the crossing) inside a record.
    pub notify_stamp_offset: u32,
    /// Offset of the `u8` `changed` flag inside a record.
    pub notify_changed_offset: u32,
    /// Offset of the `i32` cyclic stamp cursor in `cTransportVehicle`.
    pub notify_cursor_offset: u32,
    /// Whether the hook ABI and the record field offsets are verified.
    pub status: ProfileStatus,
}

impl PenaltyWriterLayout {
    /// Notify vector offsets per direction.
    #[must_use]
    pub const fn notify_vecs(&self) -> [u32; 2] {
        [self.notify_vec_0_offset, self.notify_vec_1_offset]
    }

    /// `true` if the record fields (`f32` ratio, `i32` stamp, `u8` changed)
    /// fit in one record and do not overlap.
    #[must_use]
    pub const fn notify_record_layout_ok(&self) -> bool {
        const fn disjoint(a: u32, alen: u32, b: u32, blen: u32) -> bool {
            a.saturating_add(alen) <= b || b.saturating_add(blen) <= a
        }
        let s = self.notify_record_stride;
        let (r, t, c) = (
            self.notify_ratio_offset,
            self.notify_stamp_offset,
            self.notify_changed_offset,
        );
        s != 0
            && r.saturating_add(4) <= s
            && t.saturating_add(4) <= s
            && c < s
            && disjoint(r, 4, t, 4)
            && disjoint(r, 4, c, 1)
            && disjoint(t, 4, c, 1)
    }

    /// Code anchor for the original's prologue.
    #[must_use]
    pub const fn prologue_anchor(&self) -> CodeAnchor {
        CodeAnchor {
            name: "cTransportVehicle slot 63 penalty writer prologue",
            va: self.penalty_writer_va,
            signature: self.prologue_signature,
        }
    }
}

/// How complete a profile is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProfileStatus {
    /// All anchors captured and verified offline against the decrypted image.
    Verified,
    /// Known build, anchors not captured: never resolves (fail closed).
    Incomplete(&'static str),
}

/// `EnterLink` (`0x72e4e0`, §28.1 `[V]`): `__thiscall(veh; req*, agent*,
/// u8* outFlag, int* outKey, float* pos, f32 overshoot)`, `ret 0x18`.
pub const ENTER_LINK_VA: u32 = 0x0072_E4E0;
/// `ShiftRefill` (`0x7295e0`, §28.1 `[V]`): `__thiscall(veh; agent*, req*,
/// link, dir)`, `ret 0x10`. Exactly four `E8` callers, no `E9`, no absolute
/// references.
pub const SHIFT_REFILL_VA: u32 = 0x0072_95E0;
/// `FullReplan` (`0x7294b0`, §27.3 / §28.3 `[V]`): `__thiscall(veh; agent*,
/// rec*, req*, link, dir, allowU)`, `ret 0x18`.
pub const FULL_REPLAN_VA: u32 = 0x0072_94B0;
/// `E8 rel32` → `ShiftRefill` inside `EnterLink` (`e8 6b af ff ff`, §28.4):
/// the normal link-entry shift (non-empty waypoint queue, no overshoot).
pub const CALL_SITE_ENTER_LINK: u32 = 0x0072_E670;
/// `E8 rel32` → `ShiftRefill` inside `AdvanceAlongPath` (`0x72acd0`,
/// `e8 a9 e7 ff ff`, §28.4): the landing link of an overshooting entry.
pub const CALL_SITE_OVERSHOOT: u32 = 0x0072_AE32;
/// `cTransportVehicle` vfunc `+0xf4` (slot 61) = pool getter `0x733760`
/// (`(key, 1)`; §27.1 / §28.1 `[V]`).
pub const GET_POOL_VA: u32 = 0x0073_3760;
/// `cVehiclePathPool` vfunc `+0x1c` (slot 7) = candidate lister `0x89eed0`
/// (`(link, dir, int keys[4], f32 costs[4])` → n, `ret 0x10`, no RNG; §28.4).
pub const POOL_CANDIDATES_VA: u32 = 0x0089_EED0;
/// `EnterLink` prologue (§28.1 `[V]`; the trailing `e8 96 29` is the start of
/// a relative call, so it is position-independent on this no-`.reloc` image).
pub const ENTER_LINK_PROLOGUE: &str =
    "53 55 56 8B 74 24 14 8B 46 40 C1 E8 0A 57 8B F9 A8 01 74 18 56 E8 96 29";
/// `ShiftRefill` prologue (§28.1 `[V]`): reads `req+0x10` (transIdx) and
/// scales it by `0x5c` (`imul edx,edx,0x5c`), pinning the `rec92` stride.
pub const SHIFT_REFILL_PROLOGUE: &str =
    "83 EC 14 8B 44 24 1C 8B 50 10 53 6B D2 5C 8B 5C 24 1C 55 56 8B 74 24 2C";
/// `FullReplan` prologue (§27.3 `[V]`).
pub const FULL_REPLAN_PROLOGUE: &str = "51 53 57 8B 7C 24 1C";
/// `call ShiftRefill` at [`CALL_SITE_ENTER_LINK`]: `0x72e675 + 0xffffaf6b`
/// = `0x7295e0`. Displacement pinned: a foreign patch fails closed.
pub const CALL_SITE_ENTER_LINK_BYTES: &str = "E8 6B AF FF FF";
/// `call ShiftRefill` at [`CALL_SITE_OVERSHOOT`]: `0x72ae37 + 0xffffe7a9`
/// = `0x7295e0`.
pub const CALL_SITE_OVERSHOOT_BYTES: &str = "E8 A9 E7 FF FF";

/// `rel32` of an `E8 rel32` at `call_va` that calls `target`.
#[must_use]
pub const fn call_rel32(call_va: u32, target: u32) -> u32 {
    target.wrapping_sub(call_va.wrapping_add(5))
}

/// Link-entry hysteresis (`H_i`) hook: every VA, ABI and struct offset of
/// §27–§28 the `ShiftRefill` wrapper ([`crate::hyst_replan`]) relies on.
///
/// The hook redirects the two `E8 rel32` call sites [`Self::call_site_enter_link`]
/// and [`Self::call_site_overshoot`] (both → `ShiftRefill`) to a
/// `__thiscall(veh; agent, req, link, dir)`, `ret 0x10` stub. No trampoline,
/// no instruction relocation, no return-address gating (§28.4). The other two
/// callers (`0x72e5b9`, reached again through `0x72ae32`; `0x732295`, the lot
/// branch) stay vanilla.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HystLayout {
    /// `EnterLink` (`0x72e4e0`).
    pub enter_link_va: u32,
    /// `ShiftRefill` (`0x7295e0`): the call sites' original target.
    pub shift_refill_va: u32,
    /// `FullReplan` (`0x7294b0`).
    pub full_replan_va: u32,
    /// `E8` call site in `EnterLink` (`0x72e670`).
    pub call_site_enter_link: u32,
    /// `E8` call site in `AdvanceAlongPath` (`0x72ae32`).
    pub call_site_overshoot: u32,
    /// `cTransportVehicle + 0x30`: handler ID (cartraffic `0x54ABDF8C`;
    /// drone and boat run the same code and are skipped).
    pub vehicle_handler_offset: u32,
    /// Byte offset of the pool getter in the `cTransportVehicle` vtable
    /// (`+0xf4`, slot 61).
    pub get_pool_slot_offset: u32,
    /// Expected pool getter (`0x733760`).
    pub get_pool_va: u32,
    /// `cVehiclePathPool` vtable (`0xd26b3c`): a pool is only queried when its
    /// vtable word matches.
    pub pool_vtable: u32,
    /// Byte offset of the candidate lister in the pool vtable (`+0x1c`).
    pub pool_candidates_slot_offset: u32,
    /// Expected candidate lister (`0x89eed0`).
    pub pool_candidates_va: u32,
    /// `[veh + 0x0c]` = owner of the `rec92` vector.
    pub rec92_owner_offset: u32,
    /// `[owner + 0x14]` = `rec92` vector begin (`+0x18` = end).
    pub rec92_vec_offset: u32,
    /// `rec92` stride (`0x5c`).
    pub rec92_stride: u32,
    /// `[rec + 0x30]` = destination unit-type key = pool key.
    pub rec92_pool_key_offset: u32,
    /// `[req + 0x10]` = transaction index (`req` = 20-byte link entry).
    pub req_trans_idx_offset: u32,
    /// `cVehicleAgent + 0x40` flags.
    pub agent_flags_offset: u32,
    /// Flags that skip the re-check (§28.4): `0x800` pull-in / `TruncRefill`,
    /// `0x20000` pull-out, `0x400000` lot drive, `0x100000` within 10 m of
    /// the stop.
    pub agent_flags_skip_mask: u32,
    /// `cVehicleAgent + 0x9c`: 12 four-byte path entries
    /// `{i16 key = link*2|dir, u8 ctrl, u8 turn}`; `path[1]` at `+0xa0`.
    pub agent_path_offset: u32,
    /// Path entry stride (4).
    pub agent_path_stride: u32,
    /// Offset of the `u8 ctrl` inside a path entry (2).
    pub agent_path_ctrl_offset: u32,
    /// `cVehicleAgent + 0xcc .. +0xd0`: waypoint queue of 12-byte
    /// `{waypoint_id, half_edge, flags}` items (`bus_dispatch`, §14).
    pub agent_waypoint_queue_offset: u32,
    /// Offset of the half-edge key inside a queue item (`+4`, §28.4
    /// `[+0xcc]+4`).
    pub waypoint_item_key_offset: u32,
    /// `ctrl` values of a destination hop (8 `[V]`, 9 `[I]`).
    pub destination_ctrls: [u8; 2],
    /// LPA\* slot vectors per direction bit (`pool + 0xcc`, `pool + 0xdc`).
    pub pool_g_slots: [u32; 2],
    /// LPA\* slot stride (16).
    pub pool_g_stride: u32,
    /// Offset of `f32 g` inside a slot (8).
    pub pool_g_value_offset: u32,
    /// §30 stop-line timer nudge: `cTransportVehicle + 0x1d0`, the EASTL
    /// `hash_map<u32 transIdx, cVehicleAgent>` (`0x728e30` is its
    /// `operator[]`; Phase 1 §14 / §25, `ab_day_bench.py` metrics v2).
    pub agent_map_offset: u32,
    /// `[veh + 0x1d4]` = bucket array (`u32` node pointers).
    pub agent_map_buckets_offset: u32,
    /// `[veh + 0x1d8]` = bucket count (bucket = `key % count`).
    pub agent_map_bucket_count_offset: u32,
    /// Node layout: `{u32 key, cVehicleAgent value (inline) at +4, …, next
    /// node at +0x1dc}`; the agent pointer is `node + 4`.
    pub agent_node_value_offset: u32,
    /// `node + 0x1dc` = next node in the bucket chain (0 = end).
    pub agent_node_next_offset: u32,
    /// `cVehicleAgent` vtable (`0xd26b20`, live §25): every looked-up agent
    /// must carry it.
    pub agent_vtable: u32,
    /// `cVehicleAgent + 0x15c`: speed (metres per dt unit, §27.4).
    pub agent_speed_offset: u32,
    /// `cVehicleAgent + 0x180`: stuck timer. `0x71db30` counts it down by
    /// `h` while stopped and resets it to 5.0 when the car moves; the
    /// integrator's stuck block (`0x733a65`) re-plans when it is `<= 0`.
    pub agent_stuck_timer_offset: u32,
    /// `f32` bits of the timer's re-arm value (`0xd26ad0` = 5.0).
    pub stuck_timer_rearm_bits: u32,
    /// `cVehicleAgent + 0x1d4` (byte): timer hold flags.
    pub agent_timer_hold_offset: u32,
    /// Bit 1 of `+0x1d4`: the timer does not count (§30.1).
    pub agent_timer_hold_mask: u8,
    /// Flags that skip the nudge (§28.4 gates + §30): `0x400` in the
    /// junction box, `0x20000` pull-out (vanilla's own block skips both),
    /// `0x400000` lot drive, `0x800` pull-in / `TruncRefill`, `0x100000`
    /// within 10 m of the stop.
    pub stopline_skip_mask: u32,
    /// Stop-line state bits `0x80 | 0x100 | 0x200` (red / at the line /
    /// latched): a car carrying any of them is "at the line" regardless of
    /// its position.
    pub stopline_line_flags: u32,
    /// Start of the integrator's stuck block (`0x733a65`); the
    /// `comiss xmm0, [esi+0x180]; jb` timer test is searched in the next 16
    /// bytes (soft anchor, [`resolve_stopline`]).
    pub stuck_check_window_va: u32,
    /// `E8 → FullReplan` inside the stuck block (`0x733ad1`, `allowU = 0`).
    pub stuck_replan_call_va: u32,
    /// Whether every field above is verified.
    pub status: ProfileStatus,
}

impl HystLayout {
    /// §27–§28 layout of 10.3.6.0.
    pub const EA_10_3_6_0: Self = Self {
        enter_link_va: ENTER_LINK_VA,
        shift_refill_va: SHIFT_REFILL_VA,
        full_replan_va: FULL_REPLAN_VA,
        call_site_enter_link: CALL_SITE_ENTER_LINK,
        call_site_overshoot: CALL_SITE_OVERSHOOT,
        vehicle_handler_offset: 0x30,
        get_pool_slot_offset: 0xf4,
        get_pool_va: GET_POOL_VA,
        pool_vtable: 0x00d2_6b3c,
        pool_candidates_slot_offset: 0x1c,
        pool_candidates_va: POOL_CANDIDATES_VA,
        rec92_owner_offset: 0x0c,
        rec92_vec_offset: 0x14,
        rec92_stride: 0x5c,
        rec92_pool_key_offset: 0x30,
        req_trans_idx_offset: 0x10,
        agent_flags_offset: 0x40,
        agent_flags_skip_mask: 0x800 | 0x2_0000 | 0x40_0000 | 0x10_0000,
        agent_path_offset: 0x9c,
        agent_path_stride: 4,
        agent_path_ctrl_offset: 2,
        agent_waypoint_queue_offset: 0xcc,
        waypoint_item_key_offset: 4,
        destination_ctrls: [8, 9],
        pool_g_slots: [0xcc, 0xdc],
        pool_g_stride: 16,
        pool_g_value_offset: 8,
        agent_map_offset: 0x1d0,
        agent_map_buckets_offset: 0x1d4,
        agent_map_bucket_count_offset: 0x1d8,
        agent_node_value_offset: 4,
        agent_node_next_offset: 0x1dc,
        agent_vtable: 0x00d2_6b20,
        agent_speed_offset: 0x15c,
        agent_stuck_timer_offset: 0x180,
        stuck_timer_rearm_bits: 0x40a0_0000, // 5.0f32
        agent_timer_hold_offset: 0x1d4,
        agent_timer_hold_mask: 0x02,
        stopline_skip_mask: 0x400 | 0x2_0000 | 0x40_0000 | 0x800 | 0x10_0000,
        stopline_line_flags: 0x80 | 0x100 | 0x200,
        stuck_check_window_va: STUCK_CHECK_WINDOW_VA,
        stuck_replan_call_va: STUCK_REPLAN_CALL_VA,
        status: ProfileStatus::Verified,
    };

    /// The two `E8` call sites in install order (`EnterLink`, overshoot).
    #[must_use]
    pub const fn call_sites(&self) -> [u32; 2] {
        [self.call_site_enter_link, self.call_site_overshoot]
    }

    /// Byte offset of `path[i]` in the agent.
    #[must_use]
    pub const fn path_entry(&self, i: u32) -> u32 {
        self.agent_path_offset
            .wrapping_add(i.wrapping_mul(self.agent_path_stride))
    }

    /// The stuck timer's re-arm value (5.0).
    #[must_use]
    pub const fn stuck_timer_rearm(&self) -> f32 {
        f32::from_bits(self.stuck_timer_rearm_bits)
    }
}

/// §30.1: start of the integrator's stuck re-plan block.
pub const STUCK_CHECK_WINDOW_VA: u32 = 0x0073_3A65;
/// §30.1: `call FullReplan` (`e8 da 59 ff ff` → `0x7294b0`) in that block.
pub const STUCK_REPLAN_CALL_VA: u32 = 0x0073_3AD1;
/// `comiss xmm0, [esi + disp32]` opcode + ModRM (`0f 2f 86`).
pub const STUCK_CHECK_COMISS: [u8; 3] = [0x0F, 0x2F, 0x86];
/// `jb rel8` opcode.
pub const STUCK_CHECK_JB: u8 = 0x72;

/// `lane_opt` part A (§27.3): `movss xmm0, [0xD22DD0]` at `0x731e78`, the
/// 200 m rear-follower search range of the lane-change veto (`0x731dc0`).
pub const LANE_VETO_INSN_VA: u32 = 0x0073_1E78;
/// The instruction's aligned 4-byte absolute operand.
pub const LANE_VETO_OPERAND_VA: u32 = 0x0073_1E7C;
/// Bytes before the operand (`movss xmm0, [abs32]`).
pub const LANE_VETO_PREFIX: [u8; 4] = [0xF3, 0x0F, 0x10, 0x05];
/// Original operand: read-only `.rdata` `200.0f`.
pub const LANE_VETO_RANGE_200: u32 = 0x00D2_2DD0;
/// Replacement operand: existing read-only `.rdata` `35.0f` (never written).
pub const LANE_VETO_RANGE_35: u32 = 0x00D2_13C8;
/// `lane_opt` part B (§27.3 / §28.5): entry-lane function
/// `int __thiscall(veh; agent*, int recIdx, int idx)`, `ret 0xc`.
pub const ENTRY_LANE_VA: u32 = 0x0072_0A60;
/// Its first 24 bytes (§27.3 `[V]`); the first 8 are position-independent
/// (`push ebx/ebp/esi/edi; mov edi,[esp+0x14]`) and are relocated into the
/// trampoline, byte 8 (`movsx eax, byte [edi+0x1d2]`) is an instruction
/// boundary.
pub const ENTRY_LANE_PROLOGUE: &str =
    "53 55 56 57 8B 7C 24 14 0F BE 87 D2 01 00 00 89 44 24 14 8B 44 24 1C 8D";

/// `lane_opt` (§27.3 / §28.5): the 35 m lane-change veto operand patch and
/// the cached room-based entry lane behind a detour of `0x720a60`.
///
/// Resolved separately from the hard profile anchors by [`resolve_lane_opt`]:
/// a mismatch only disables `lane_opt` (v4.2a keeps running).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LaneOptLayout {
    /// `movss xmm0, [abs32]` (`0x731e78`).
    pub veto_insn_va: u32,
    /// Its operand (`0x731e7c`, 4-aligned).
    pub veto_operand_va: u32,
    /// Original operand (`0xD22DD0`, `200.0f`).
    pub veto_original_operand: u32,
    /// Replacement operand (`0xD213C8`, `35.0f`).
    pub veto_replacement_operand: u32,
    /// `f32` bits expected at the original operand (`200.0`).
    pub veto_original_bits: u32,
    /// `f32` bits expected at the replacement operand (`35.0`).
    pub veto_replacement_bits: u32,
    /// Entry-lane function (`0x720a60`, 8-aligned).
    pub entry_lane_va: u32,
    /// Return addresses of the **freeze points** (§28.5 "lane decision"):
    /// `0x733c37` (stopped at the line), `0x7347b7` (moving car passes the
    /// lane end), `0x722e6f` (curve builder: box entry / look-ahead).
    pub freeze_returns: [u32; 3],
    /// Return address of the only store, in `EnterLink` (`0x72e575`): a
    /// query from there commits the lane and evicts the agent.
    pub commit_return: u32,
    /// Return addresses of other cars reading a box car's lane (`0x72bb14`,
    /// `0x72bf34`, `0x72c4db`, `0x72c5e5`): never a decision point.
    pub box_reader_returns: [u32; 4],
    /// `cTransportVehicle + 0x30` handler ID (decide for cartraffic only).
    pub vehicle_handler_offset: u32,
    /// `cVehicleAgent + 0x40` flags.
    pub agent_flags_offset: u32,
    /// Flag bits 8 / 9 (`0x300`): the car is at / latched to the line, so
    /// any query is a freeze point.
    pub freeze_flag_mask: u32,
    /// Bit 17 (`0x20000`, lot pull-out): never touched.
    pub lot_pullout_flag: u32,
    /// `cVehicleAgent + 0x9c`: path entries `{i16 key, u8 ctrl, u8 turn}`.
    pub agent_path_offset: u32,
    /// Path entry stride (4).
    pub agent_path_stride: u32,
    /// Offset of the `u8 turn` inside a path entry (3: `agent[0xa3]` for
    /// `idx = 0`).
    pub agent_path_turn_offset: u32,
    /// `cVehicleAgent + 0x1d2`: current lane.
    pub agent_cur_lane_offset: u32,
    /// Bytes of the agent the hot path reads (`0x40 ..= 0x1d2`).
    pub agent_size: u32,
    /// `cTransportVehicle + 0x110`: `std::vector` of per-link records.
    pub link_records_offset: u32,
    /// Per-link record stride (`0x38`).
    pub link_record_stride: u32,
    /// `[record + 0x14]` = road-type index `rt`.
    pub link_record_road_type_offset: u32,
    /// Per-direction vehicle vectors in a record (`+0x18`, `+0x28`):
    /// dir 0 sorted by `pos` descending, dir 1 ascending, newest at the back.
    pub link_record_dir_vecs: [u32; 2],
    /// Vehicle entry stride (20).
    pub vehicle_entry_stride: u32,
    /// `f32 pos` (0..1 link parameter) in a vehicle entry.
    pub vehicle_entry_pos_offset: u32,
    /// `f32` lateral lane coordinate (`0.5 / 1.5 / 2.5`) in a vehicle entry.
    pub vehicle_entry_lat_offset: u32,
    /// `[cTransportVehicle + 0xa8]` = road-type table base.
    pub lane_table_offset: u32,
    /// Road-type table stride (32).
    pub lane_table_stride: u32,
    /// Lane count inside a road-type row (`+4`).
    pub lane_table_count_offset: u32,
    /// `cTransportVehicle + 0x21c`: `std::vector` of static lane geometry.
    pub lane_geom_offset: u32,
    /// Lane geometry stride (`0x4c`).
    pub lane_geom_stride: u32,
    /// `A[e][lane]` (`+0x00`): lane end at node end `e` (spline param).
    pub lane_geom_end_offset: u32,
    /// `B[e][lane]` (`+0x20`): lane start.
    pub lane_geom_start_offset: u32,
    /// `cTransportVehicle + 0xa4`: road graph pointer.
    pub graph_ptr_offset: u32,
    /// `graph + 0x90`: `std::vector<f32>` link length (metres).
    pub graph_lengths_offset: u32,
    /// Arc-length helper `0x6c6810(param, link, fromEnd)` (§28.5). Its ABI is
    /// not pinned, so it is **not called**: `s(p) = p · length`, exact on
    /// straight links and order-preserving on curves.
    pub arc_length_va: u32,
    /// Lanes per direction (the engine clamps lanes to `0..=3`).
    pub max_lanes: u8,
    /// Vehicle entries scanned per link direction at most.
    pub max_vehicles_per_dir: u32,
    /// Minimum gap behind the last car (`cartraffic + 0x2a4` = 3.0 m).
    pub min_gap_m: f32,
    /// Length a car occupies (`len - off` in exitClear `0x72bd10`; `[I]`).
    pub vehicle_extent_m: f32,
    /// Whether every field above is verified.
    pub status: ProfileStatus,
}

impl LaneOptLayout {
    /// §27.3 / §28.5 layout of 10.3.6.0.
    pub const EA_10_3_6_0: Self = Self {
        veto_insn_va: LANE_VETO_INSN_VA,
        veto_operand_va: LANE_VETO_OPERAND_VA,
        veto_original_operand: LANE_VETO_RANGE_200,
        veto_replacement_operand: LANE_VETO_RANGE_35,
        veto_original_bits: 0x4348_0000,
        veto_replacement_bits: 0x420C_0000,
        entry_lane_va: ENTRY_LANE_VA,
        freeze_returns: [0x0073_3C37, 0x0073_47B7, 0x0072_2E6F],
        commit_return: 0x0072_E575,
        box_reader_returns: [0x0072_BB14, 0x0072_BF34, 0x0072_C4DB, 0x0072_C5E5],
        vehicle_handler_offset: 0x30,
        agent_flags_offset: 0x40,
        freeze_flag_mask: 0x300,
        lot_pullout_flag: 0x2_0000,
        agent_path_offset: 0x9c,
        agent_path_stride: 4,
        agent_path_turn_offset: 3,
        agent_cur_lane_offset: 0x1d2,
        agent_size: 0x1d4,
        link_records_offset: 0x110,
        link_record_stride: 0x38,
        link_record_road_type_offset: 0x14,
        link_record_dir_vecs: [0x18, 0x28],
        vehicle_entry_stride: 20,
        vehicle_entry_pos_offset: 0,
        vehicle_entry_lat_offset: 8,
        lane_table_offset: 0xa8,
        lane_table_stride: 32,
        lane_table_count_offset: 4,
        lane_geom_offset: 0x21c,
        lane_geom_stride: 0x4c,
        lane_geom_end_offset: 0x00,
        lane_geom_start_offset: 0x20,
        graph_ptr_offset: 0xa4,
        graph_lengths_offset: 0x90,
        arc_length_va: 0x006C_6810,
        max_lanes: 4,
        max_vehicles_per_dir: 4096,
        min_gap_m: 3.0,
        vehicle_extent_m: 5.0,
        status: ProfileStatus::Verified,
    };

    /// `E8` call sites of the entry-lane function whose return addresses the
    /// hook gates on (freeze points, commit, box readers): `ret - 5`.
    #[must_use]
    pub const fn gated_call_sites(&self) -> [u32; 8] {
        let f = self.freeze_returns;
        let b = self.box_reader_returns;
        [
            f[0].wrapping_sub(5),
            f[1].wrapping_sub(5),
            f[2].wrapping_sub(5),
            self.commit_return.wrapping_sub(5),
            b[0].wrapping_sub(5),
            b[1].wrapping_sub(5),
            b[2].wrapping_sub(5),
            b[3].wrapping_sub(5),
        ]
    }

    /// Byte offset of `path[i]` in the agent.
    #[must_use]
    pub const fn path_entry(&self, i: u32) -> u32 {
        self.agent_path_offset
            .wrapping_add(i.wrapping_mul(self.agent_path_stride))
    }
}

/// Ultra-Cheetah: per-frame sim-speed clamp
/// `movss xmm0, [0xCF850C]; movss xmm1, [esi+0x184]; comiss xmm1, xmm0`.
pub const SPEED_CLAMP_INSN_VA: u32 = 0x0041_B4C9;
/// Its absolute operand (`insn + 4`): straddles the 8-byte blocks
/// `0x41b4c8 | 0x41b4d0` (3 + 1 bytes).
pub const SPEED_CLAMP_OPERAND_VA: u32 = 0x0041_B4CD;
/// First 4 clamp bytes (`movss xmm0, [abs32]`).
pub const SPEED_CLAMP_PREFIX: [u8; 4] = [0xF3, 0x0F, 0x10, 0x05];
/// First 4 Cheetah button bytes (`movss xmm1, [abs32]`).
pub const SPEED_CHEETAH_PREFIX: [u8; 4] = [0xF3, 0x0F, 0x10, 0x0D];
/// The 19 verified clamp bytes.
pub const SPEED_CLAMP_BYTES: [u8; 19] = [
    0xF3, 0x0F, 0x10, 0x05, 0x0C, 0x85, 0xCF, 0x00, // movss xmm0, [0xCF850C]
    0xF3, 0x0F, 0x10, 0x8E, 0x84, 0x01, 0x00, 0x00, // movss xmm1, [esi+0x184]
    0x0F, 0x2F, 0xC8, // comiss xmm1, xmm0
];
/// Ultra-Cheetah: the Cheetah button's `movss xmm1, [0xCF850C]`.
pub const SPEED_CHEETAH_INSN_VA: u32 = 0x0076_D697;
/// Its absolute operand (`insn + 4`, offset 3 in block `0x76d698`).
pub const SPEED_CHEETAH_OPERAND_VA: u32 = 0x0076_D69B;
/// The 8 verified Cheetah button bytes.
pub const SPEED_CHEETAH_BYTES: [u8; 8] = [0xF3, 0x0F, 0x10, 0x0D, 0x0C, 0x85, 0xCF, 0x00];
/// Shared read-only `.rdata` `2.0f` both instructions load (818 xrefs:
/// **never written**, only the two operands are redirected).
pub const SPEED_TWO_F32_VA: u32 = 0x00CF_850C;
/// `App` singleton pointer.
pub const APP_SINGLETON_VA: u32 = 0x00E4_FF44;
/// `App` vtable (soft identity check before a live speed write).
pub const APP_VTABLE: u32 = 0x00CF_9730;
/// `cTransportPipe` vtable `0xD27324`, slot 8 at `0xD27344` (§36.6 `[V]`):
/// the per-frame `cTransportPipe::DtUpdate(f32 dt)` entry
/// [`crate::hooks::HookId::PipeDtUpdateSubstep`] replaces.
pub const PIPE_DT_UPDATE_VTABLE_SLOT: u32 = 0x00D2_7324 + 8 * 4;
/// `cTransportPipe::DtUpdate(f32 dt)` (`0x7620a0`, `void __thiscall`,
/// `ret 4`, §36.6 `[V]`): one round-robin pool refresh per list (pop budget
/// `100`) plus the per-agent passes, once per call.
pub const PIPE_DT_UPDATE_VA: u32 = 0x0076_20A0;
/// The three `push 0x64` pop-budget immediates inside
/// `cTransportPipe::DtUpdate` (§36.6 `[V]`: lists `+0x64`, `+0x94` and the
/// current pool `+0x124`), checked as a code anchor of the sub-step target.
pub const PIPE_BUDGET_PUSH_VAS: [u32; 3] = [0x0076_211F, 0x0076_217D, 0x0076_21B6];
/// `push 0x64` (`6a 64`).
pub const PIPE_BUDGET_PUSH_BYTES: [u8; 2] = [0x6A, 0x64];
/// First 12 bytes of `cTransportPipe::DtUpdate` (`0x7620a0`): `push ebp;
/// mov ebp, esp; and esp, -16; push ecx; push ebx; push esi; mov esi, ecx;
/// mov …`.
pub const PIPE_DT_UPDATE_PROLOGUE: [u8; 12] = [
    0x55, 0x8B, 0xEC, 0x83, 0xE4, 0xF0, 0x51, 0x53, 0x56, 0x8B, 0xF1, 0x8B,
];
/// `cTransportPipe` vtable (slot 8 is [`PIPE_DT_UPDATE_VTABLE_SLOT`]).
pub const PIPE_VTABLE: u32 = 0x00D2_7324;
/// Deque A (`pipe + 0x64`, `cPool*`) `size()` (`0x759e10`, `__thiscall`,
/// plain `ret`).
pub const PIPE_DEQUE_A_SIZE_VA: u32 = 0x0075_9E10;
/// Its first 12 bytes (`mov edx, [ecx+0x18]; sub edx, [ecx+0x1c]; mov eax,
/// 0x043b3d5b; …`).
pub const PIPE_DEQUE_A_SIZE_BYTES: [u8; 12] = [
    0x8B, 0x51, 0x18, 0x2B, 0x51, 0x1C, 0xB8, 0x5B, 0x3D, 0x3B, 0x04, 0xF7,
];
/// Deque A `operator[](u32) -> cPool*` (`0x759e60`, `ret 4`).
pub const PIPE_DEQUE_A_AT_VA: u32 = 0x0075_9E60;
/// Its first 24 bytes (the first 15 equal deque B's: all 24 are checked).
pub const PIPE_DEQUE_A_AT_BYTES: [u8; 24] = [
    0x8B, 0x51, 0x0C, 0x8B, 0x41, 0x08, 0x2B, 0xC2, 0x56, 0x8B, 0x71, 0x14, 0x8B, 0xC8, 0xB8, 0x5B,
    0x3D, 0x3B, 0x04, 0xF7, 0xE9, 0xC1, 0xFA, 0x03,
];
/// Deque B (`pipe + 0x94`, `cDirectionPool*`) `size()` (`0x759eb0`, plain
/// `ret`).
pub const PIPE_DEQUE_B_SIZE_VA: u32 = 0x0075_9EB0;
/// Its first 12 bytes.
pub const PIPE_DEQUE_B_SIZE_BYTES: [u8; 12] = [
    0x8B, 0x51, 0x18, 0x2B, 0x51, 0x1C, 0xB8, 0xFD, 0xB0, 0x48, 0x19, 0xF7,
];
/// Deque B `operator[](u32) -> cDirectionPool*` (`0x759f00`, `ret 4`).
pub const PIPE_DEQUE_B_AT_VA: u32 = 0x0075_9F00;
/// Its first 24 bytes.
pub const PIPE_DEQUE_B_AT_BYTES: [u8; 24] = [
    0x8B, 0x51, 0x0C, 0x8B, 0x41, 0x08, 0x2B, 0xC2, 0x56, 0x8B, 0x71, 0x14, 0x8B, 0xC8, 0xB8, 0xFD,
    0xB0, 0x48, 0x19, 0xF7, 0xE9, 0xC1, 0xFA, 0x06,
];
/// Per-resource refresh `__thiscall(pipe; pool)` (`0x759db0`, `ret 4`).
pub const PIPE_RESOURCE_REFRESH_VA: u32 = 0x0075_9DB0;
/// `cPool` vtable (deque A entries).
pub const PIPE_POOL_VTABLE: u32 = 0x00D2_72C0;
/// `cDirectionPool` vtable (deque B entries).
pub const PIPE_DIRECTION_POOL_VTABLE: u32 = 0x00D2_72EC;
/// `GB::cPathRouteInfo` vtable (the route field at `cPool + 0x160`).
pub const PATH_ROUTE_INFO_VTABLE: u32 = 0x00D2_5044;
/// `GB::cPathRouteInfo` `vt[2]` `ComputeShortestPath(budget)` (`0xc2c370`,
/// `ret 4`).
pub const PATH_ROUTE_INFO_COMPUTE_VA: u32 = 0x00C2_C370;
/// Its first 12 bytes.
pub const PATH_ROUTE_INFO_COMPUTE_BYTES: [u8; 12] = [
    0x83, 0xEC, 0x08, 0x83, 0x7C, 0x24, 0x0C, 0x00, 0x53, 0x8B, 0xD9, 0xC7,
];
/// `SC::cVehiclePathPool` vtable (the route field at `cDirectionPool +
/// 0x160`).
pub const VEHICLE_PATH_POOL_VTABLE: u32 = 0x00D2_6B3C;
/// `SC::cVehiclePathPool` `vt[2]` `ComputeShortestPath(budget)`
/// (`0x89f480`, `ret 4`).
pub const VEHICLE_PATH_POOL_COMPUTE_VA: u32 = 0x0089_F480;
/// Its first 12 bytes.
pub const VEHICLE_PATH_POOL_COMPUTE_BYTES: [u8; 12] = [
    0x83, 0xEC, 0x10, 0x83, 0x7C, 0x24, 0x14, 0x00, 0x53, 0x8B, 0xD9, 0xC7,
];

/// One of the two round-robin pool lists `cTransportPipe::DtUpdate`
/// refreshes once per call (`0x7620cc..0x76217f`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PipeRrList {
    /// `pipe + this`: the deque (`ecx` of `size` / `operator[]`).
    pub deque_offset: u32,
    /// `pipe + this` and [`Self::tail_offset`]: the list is non-empty when
    /// the two `u32`s differ (vanilla's guard).
    pub head_offset: u32,
    /// See [`Self::head_offset`].
    pub tail_offset: u32,
    /// `pipe + this`: `u32` round-robin cursor (last refreshed index).
    pub cursor_offset: u32,
    /// `deque::size()` (plain `ret`).
    pub size_va: u32,
    /// `deque::operator[](u32)` (`ret 4`).
    pub at_va: u32,
    /// Expected vtable of every entry.
    pub pool_vtable: u32,
    /// Expected vtable of the entry's route field.
    pub route_vtable: u32,
    /// `route vt[2]` (`ComputeShortestPath(budget)`, `ret 4`).
    pub route_compute_va: u32,
}

/// The cheap O(1) round-robin route-field refresh of
/// `cTransportPipe::DtUpdate` (`0x7620ab..0x76217f`), replayed by Super
/// Cheetah without the O(all pools) `0x760ab0` pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PipeRrLayout {
    /// `cTransportPipe` vtable (checked on `this`).
    pub pipe_vtable: u32,
    /// `pipe + this`: owning network (`0` = none: no refresh).
    pub net_offset: u32,
    /// `pipe + this`: `u32` network version the pipe last synced to.
    pub pipe_version_offset: u32,
    /// `net + this`: `u32` current network version.
    pub net_version_offset: u32,
    /// Per-resource refresh `__thiscall(pipe; pool)` (`ret 4`).
    pub refresh_va: u32,
    /// `pool + this`: the embedded route field.
    pub route_offset: u32,
    /// `ComputeShortestPath` pop budget (`push 0x64`).
    pub route_budget: u32,
    /// Deque A (`cPool`, `GB::cPathRouteInfo`).
    pub a: PipeRrList,
    /// Deque B (`cDirectionPool`, `SC::cVehiclePathPool`).
    pub b: PipeRrList,
}

impl PipeRrLayout {
    /// Layout of 10.3.6.0.
    pub const EA_10_3_6_0: Self = Self {
        pipe_vtable: PIPE_VTABLE,
        net_offset: 0x50,
        pipe_version_offset: 0x120,
        net_version_offset: 0x12c,
        refresh_va: PIPE_RESOURCE_REFRESH_VA,
        route_offset: 0x160,
        route_budget: 100,
        a: PipeRrList {
            deque_offset: 0x64,
            head_offset: 0x6c,
            tail_offset: 0x7c,
            cursor_offset: 0x90,
            size_va: PIPE_DEQUE_A_SIZE_VA,
            at_va: PIPE_DEQUE_A_AT_VA,
            pool_vtable: PIPE_POOL_VTABLE,
            route_vtable: PATH_ROUTE_INFO_VTABLE,
            route_compute_va: PATH_ROUTE_INFO_COMPUTE_VA,
        },
        b: PipeRrList {
            deque_offset: 0x94,
            head_offset: 0x9c,
            tail_offset: 0xac,
            cursor_offset: 0xc0,
            size_va: PIPE_DEQUE_B_SIZE_VA,
            at_va: PIPE_DEQUE_B_AT_VA,
            pool_vtable: PIPE_DIRECTION_POOL_VTABLE,
            route_vtable: VEHICLE_PATH_POOL_VTABLE,
            route_compute_va: VEHICLE_PATH_POOL_COMPUTE_VA,
        },
    };
}

/// Ultra-Cheetah (`SC13_SPEED_MULT`): the two `2.0f` operands (frame clamp
/// and Cheetah button) and the `App` live speed fields.
///
/// Resolved separately from every other anchor by [`resolve_speed_mod`]: a
/// mismatch only disables Ultra-Cheetah (v4.2a / v4.2b keep running).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpeedModLayout {
    /// Frame clamp `movss xmm0, [abs32]` (`0x41b4c9`).
    pub clamp_insn_va: u32,
    /// Cheetah button `movss xmm1, [abs32]` (`0x76d697`).
    pub cheetah_insn_va: u32,
    /// Original operand of both (`0xCF850C`).
    pub two_f32_va: u32,
    /// `f32` bits expected there (`2.0`).
    pub two_f32_bits: u32,
    /// `App*` singleton (`0xE4FF44`).
    pub app_singleton_va: u32,
    /// `App` vtable (`0xCF9730`).
    pub app_vtable: u32,
    /// `App + 0x180`: `u32` pause counter (`0` = running).
    pub app_pause_offset: u32,
    /// `App + 0x184`: `f32` current sim speed (0.25 / 1.0 / 2.0).
    pub app_speed_offset: u32,
    /// `cTransportPipe` vtable slot 8 (`DtUpdate(dt)`, `0xD27344`, §36.6).
    pub pipe_dt_update_vtable_slot: u32,
    /// `cTransportPipe::DtUpdate` (`0x7620a0`): the value that slot must
    /// hold.
    pub pipe_dt_update_va: u32,
    /// The three `push 0x64` (`6a 64`) budget sites inside it.
    pub pipe_budget_push_vas: [u32; 3],
    /// The cheap round-robin route refresh replayed between phase steps.
    pub pipe_rr: PipeRrLayout,
    /// Whether every field above is verified.
    pub status: ProfileStatus,
}

impl SpeedModLayout {
    /// Layout of 10.3.6.0.
    pub const EA_10_3_6_0: Self = Self {
        clamp_insn_va: SPEED_CLAMP_INSN_VA,
        cheetah_insn_va: SPEED_CHEETAH_INSN_VA,
        two_f32_va: SPEED_TWO_F32_VA,
        two_f32_bits: 0x4000_0000,
        app_singleton_va: APP_SINGLETON_VA,
        app_vtable: APP_VTABLE,
        app_pause_offset: 0x180,
        app_speed_offset: 0x184,
        pipe_dt_update_vtable_slot: PIPE_DT_UPDATE_VTABLE_SLOT,
        pipe_dt_update_va: PIPE_DT_UPDATE_VA,
        pipe_budget_push_vas: PIPE_BUDGET_PUSH_VAS,
        pipe_rr: PipeRrLayout::EA_10_3_6_0,
        status: ProfileStatus::Verified,
    };

    /// Operand VAs `[clamp, cheetah]` (`insn + 4`).
    #[must_use]
    pub const fn operand_vas(&self) -> [u32; 2] {
        [
            self.clamp_insn_va.wrapping_add(4),
            self.cheetah_insn_va.wrapping_add(4),
        ]
    }
}

/// §36.10 car step split: `cTransportVehicle` vtable slot 37 (`0xD26B84 +
/// 37 * 4 = 0xD26C18`, `[V]`), holding the per-frame car step `0x7368e0`.
pub const CAR_STEP_SLOT: u32 = 37;
/// VA of slot 37 (`0xD26C18`, `[V]`).
pub const CAR_STEP_SLOT_VA: u32 = 0x00D2_6C18;
/// `0x7368e0`: `void __thiscall(cTransportVehicle* this, f32 dt)`, callee
/// pops (`ret 4` at `0x7368fe` and `0x736975`, `[V]`).
pub const CAR_STEP_VA: u32 = 0x0073_68E0;
/// First 25 bytes of `0x7368e0` (`[V]`, image read): `xorps xmm0, xmm0;
/// movss xmm1, [esp+4]; ucomiss xmm1, xmm0; lahf; push esi; mov esi, ecx;
/// test ah, 0x44; jp 0x736901; movss [esi+disp32], …`.
pub const CAR_STEP_PROLOGUE: &str =
    "0F 57 C0 F3 0F 10 4C 24 04 0F 2E C8 9F 56 8B F1 F6 C4 44 7A 0C F3 0F 11 86";
/// The `disp32` of the `movss [esi+0x29c], xmm0` that ends the prologue
/// (`0x7368f9`): the `h` field offset. Derived from the `[V]` listing
/// (`0x7368f5 movss [esi+29c], 0`), not read from the image as bytes.
pub const CAR_STEP_H_DISP_VA: u32 = 0x0073_68F9;
/// `0x736901`: `mov eax, [esi]; mov edx, [eax+0xFC]; call edx`, the one
/// slot-63 call per slot-37 call. Encoding derived from the `[V]` listing
/// (10 bytes, `0x736901` to `0x73690b`); the `0xFC` is checked separately.
pub const CAR_STEP_COST_CALL_VA: u32 = 0x0073_6901;
/// `0x73690b`: `movss xmm1, [0xd851a8]` (the 0.1 ceiling). Encoding derived
/// from the `[V]` listing (8 bytes, `0x73690b` to `0x736913`).
pub const CAR_STEP_MAX_LOAD_VA: u32 = 0x0073_690B;
/// `.rdata` `0.1f` (`0x3dcccccd`), shared with slot 63: read, never patched.
pub const CAR_STEP_MAX_STEP_VA: u32 = 0x00D8_51A8;
/// `.rdata` `2^-16 = 1.52588e-5` (`0x37800000`), the sub-step floor.
pub const CAR_STEP_MIN_STEP_VA: u32 = 0x00D2_6AB4;
/// `0x736940`: `mov ecx, esi; call 0x736080`, the sub-step call inside the
/// loop. No push before it and `[esp+8]` read after it: the sub-step takes
/// no stack argument and pops none. Encoding derived from the `[V]`
/// listing (`8B CE E8 rel32`, 7 bytes, `0x736940` to `0x736947`).
pub const CAR_STEP_SUBSTEP_CALL_VA: u32 = 0x0073_6940;
/// The car sub-step `0x736080` (`void __thiscall(this)`, `[V]` from its
/// caller).
pub const CAR_SUBSTEP_VA: u32 = 0x0073_6080;
/// First 22 bytes of the sub-step `0x736080` (`[V]`, image read): `push
/// ebp; mov ebp, esp; and esp, -8; sub esp, 0x78; push ebx; push ebp; push
/// esi; push edi; mov esi, ecx; call 0x71e920; mov ecx, esi`. One return,
/// a plain `ret` at `0x7368b8`: `this` in ecx, no stack argument. Its only
/// caller in the image is `0x736942`. An empty value makes
/// [`resolve_car_step`] fail with [`ResolveError::Incomplete`], so the car
/// step hook is never installed.
pub const CAR_SUBSTEP_PROLOGUE: &str =
    "55 8B EC 83 E4 F8 83 EC 78 53 55 56 57 8B F1 E8 8C 88 FE FF 8B CE";

/// §36.17: `this + 0x2bc`, the cars-waiting counter of the spawn service.
/// The sub-step zeroes it at `0x736832` before the spawn loop and each
/// `0x730810` call adds its queue length (§36.15.4 `[V]`). Saved and
/// restored around an extra piece that skips the `spawn` group.
pub const CAR_SPAWN_WAIT_OFFSET: u32 = 0x2bc;
/// §36.17: the `disp32` of the `[this + 0x2bc] = 0` store at `0x736832`
/// (`opcode, ModRM, disp32`: the displacement at `+2`). The store's VA is
/// `[V]` (§36.15.2); the encoding (one opcode byte, no SIB) is inferred,
/// so the bytes `BC 02 00 00` are checked here before the `spawn` group
/// may install (fail closed: the real-image gate test shows the bytes).
pub const CAR_SPAWN_WAIT_DISP_VA: u32 = 0x0073_6834;

/// §36.21: the leader-gap call in car-following `0x735300`: `call
/// 0x71f170` at `0x73557a` (the same-lane slot leader of the stepped car,
/// pass A). The only one of the four callers of `0x71f170` that gets the
/// leader credit; the other three (`0x731e45`, `0x734fa3`, `0x735101`,
/// lane-change checks) and the look-ahead `0x730fb0` stay vanilla.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LeaderGapSite {
    /// VA of the `E8` (`e8 f1 9b fe ff`) [V].
    pub site_va: u32,
    /// The callee `0x71f170` [V].
    pub callee_va: u32,
    /// Its first bytes: `sub esp, 0x10; push ebx; push ebp; push esi; push
    /// edi` [V].
    pub callee_prologue: &'static [u8],
    /// `.rdata` `FLT_MAX` the callee returns when it finds no leader [V].
    pub flt_max_va: u32,
    /// Its bits [V].
    pub flt_max_bits: u32,
}

/// §36.21: the leader-gap call site of 10.3.6.0 (listings of 2026-12-03,
/// image only; every value `[V]`).
pub const LEADER_GAP_SITE: LeaderGapSite = LeaderGapSite {
    site_va: 0x0073_557A,
    callee_va: 0x0071_F170,
    callee_prologue: &LEADER_GAP_PROLOGUE,
    flt_max_va: 0x00D2_6AB0,
    flt_max_bits: 0x7F7F_FFFF,
};

/// §36.21: the first 7 bytes of `0x71f170` [V].
pub const LEADER_GAP_PROLOGUE: [u8; 7] = [0x83, 0xEC, 0x10, 0x53, 0x55, 0x56, 0x57];

/// §36.23: the calls of one horizon reader: `E8 rel32` sites to one
/// callee.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HorizonReaderSites {
    /// VAs of the `E8`s (checked as `E8` + displacement to
    /// [`Self::callee_va`] at resolve).
    pub site_vas: &'static [u32],
    /// The callee.
    pub callee_va: u32,
    /// Its first bytes. `None` = an UNVERIFIED placeholder: the resolver
    /// refuses this reader, so none of its sites is patched.
    pub callee_prologue: Option<&'static [u8]>,
    /// For the log and the error text.
    pub what: &'static str,
}

/// §36.23: the horizon readers' calls (index = `horizon::Reader as
/// usize`), the find the bodies call, and the lot-pass caller of
/// `0x72e2c0` that stays vanilla.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HorizonSites {
    /// `all`, `curve`, `stopline`, `stopline_box`.
    pub readers: [HorizonReaderSites; 4],
    /// The agent-map find `0x7232d0` (§36.19 [V]).
    pub find_va: u32,
    /// Its verified bytes (all 96, [`FAST_FIND_BYTES`]), checked at
    /// resolve on the pristine image (resolve runs before any install).
    pub find_bytes: &'static [u8],
    /// The lot-pass call `0x72f61f` → `0x72e2c0` (stays vanilla; printed
    /// by the real-image gate test).
    pub lot_site_va: u32,
}

/// §36.23: the first 16 bytes of `0x72e2c0` [V]: `sub esp, 0xc; push ebx;
/// push ebp; mov ebp, [esp+0x18]; push esi; mov ebx, ecx; add ebp, 0x10;
/// push ebp`.
pub const HORIZON_CALLEE_PROLOGUE: [u8; 16] = [
    0x83, 0xEC, 0x0C, 0x53, 0x55, 0x8B, 0x6C, 0x24, 0x18, 0x56, 0x8B, 0xD9, 0x83, 0xC5, 0x10, 0x55,
];
/// §36.23: the first 16 bytes of the curve look-ahead `0x71f530` [V].
pub const HORIZON_CURVE_PROLOGUE: [u8; 16] = [
    0x83, 0xEC, 0x14, 0x0F, 0x57, 0xC0, 0x8B, 0x44, 0x24, 0x24, 0x53, 0x55, 0x8B, 0x6C, 0x24, 0x28,
];
/// §36.23: the first 16 bytes of the stop-line walk `0x72fbc0` [V].
pub const HORIZON_STOPLINE_PROLOGUE: [u8; 16] = [
    0x83, 0xEC, 0x28, 0x53, 0x55, 0x56, 0x57, 0x8B, 0x7C, 0x24, 0x3C, 0x8B, 0xF1, 0x8D, 0x47, 0x10,
];

/// §36.23: the horizon sites of 10.3.6.0 (listings of 2026-12-03, all
/// [V]).
pub const HORIZON_SITES: HorizonSites = HorizonSites {
    readers: [
        // `e8 92 84 ff ff` (boxes, in one block), `e8 ef 83 ff ff` (links,
        // straddles `0x735ed0`).
        HorizonReaderSites {
            site_vas: &[0x0073_5E29, 0x0073_5ECC],
            callee_va: 0x0072_E2C0,
            callee_prologue: Some(&HORIZON_CALLEE_PROLOGUE),
            what: "horizon 0x72e2c0 at 0x735e29 / 0x735ecc",
        },
        // `e8 46 99 fe ff` (straddles `0x735be8`).
        HorizonReaderSites {
            site_vas: &[0x0073_5BE5],
            callee_va: 0x0071_F530,
            callee_prologue: Some(&HORIZON_CURVE_PROLOGUE),
            what: "curve look-ahead 0x71f530 at 0x735be5",
        },
        // `e8 90 9b ff ff` (links, in one block).
        HorizonReaderSites {
            site_vas: &[0x0073_602B],
            callee_va: 0x0072_FBC0,
            callee_prologue: Some(&HORIZON_STOPLINE_PROLOGUE),
            what: "stop-line walk 0x72fbc0 at 0x73602b",
        },
        // `e8 5a 9c ff ff` (boxes, in one block).
        HorizonReaderSites {
            site_vas: &[0x0073_5F61],
            callee_va: 0x0072_FBC0,
            callee_prologue: Some(&HORIZON_STOPLINE_PROLOGUE),
            what: "stop-line walk 0x72fbc0 at 0x735f61",
        },
    ],
    find_va: 0x0072_32D0,
    find_bytes: &FAST_FIND_BYTES,
    lot_site_va: 0x0072_F61F,
};

/// §36.23: the crossing counter's call: `call 0x71f7f0` at `0x73478f` in
/// the integrator's normal-advance path (`e8 5c b0 fe ff`; rel32 at
/// `0x734790..0x734793`, one aligned block). At the call `esi` = the car's
/// agent and `edi` = veh [V].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CrossingSite {
    /// VA of the `E8` [V].
    pub site_va: u32,
    /// `0x71f7f0` `__thiscall(veh; int link, int dir, float pos, int
    /// lane)`, `ret 0x10`, result in `al` [V].
    pub callee_va: u32,
    /// Its first 16 bytes [V].
    pub callee_prologue: &'static [u8],
}

/// §36.23: the first 16 bytes of `0x71f7f0` [V].
pub const CROSSING_PROLOGUE: [u8; 16] = [
    0x8B, 0x44, 0x24, 0x04, 0x6B, 0xC0, 0x4C, 0x03, 0x81, 0x1C, 0x02, 0x00, 0x00, 0x8B, 0x4C, 0x24,
];

/// §36.23: the crossing site of 10.3.6.0.
pub const CROSSING_SITE: CrossingSite = CrossingSite {
    site_va: 0x0073_478F,
    callee_va: 0x0071_F7F0,
    callee_prologue: &CROSSING_PROLOGUE,
};

/// §36.39: the pre-pass lane-pass call `0x73604c` → `0x734b80(vecHdr,
/// linkIdx, dir, laneCount)`, `ret 0x10` (`e8 2f eb ff ff`, [V] in
/// `docs/re/Q7_PREPASS_BY_CLASS.md` item 1; the displacement straddles
/// `0x736050`). The callee's first bytes are not recorded: the resolver
/// checks the `E8` and the displacement only.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LanePassSite {
    /// VA of the `E8`.
    pub site_va: u32,
    /// The lane pass `0x734b80`.
    pub callee_va: u32,
}

/// §36.39: the lane-pass site of 10.3.6.0.
pub const LANE_PASS_SITE: LanePassSite = LanePassSite {
    site_va: 0x0073_604C,
    callee_va: 0x0073_4B80,
};

/// §36.40: the sleep's own sites and game addresses (SPEC_SKIP §2.3, §3.4,
/// §5.4; image only, not yet checked live). The H1a / H2 sites are the
/// pre-pass links calls of [`HORIZON_SITES`] (`0x735ecc`, `0x73602b`) and
/// H5 is the #12 row of [`CAR_SUBSTEP_SITES`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SleepSites {
    /// H4: `0x7353f6` `e8 35 3a ff ff` → the agent lookup `0x728e30`
    /// (`ret 4`) in car-following.
    pub follow_lookup: LanePassSite,
    /// H3: `0x734c4a` `e8 e1 41 ff ff` → `0x728e30` in the lane pass.
    pub lane_lookup: LanePassSite,
    /// H1b: `0x735ed6` `e8 b5 57 ff ff` → the intents `0x72b690` (`ret 0xc`).
    pub intents: LanePassSite,
    /// A's slot-write tail, where H4 resumes (`0x735ce1`).
    pub follow_resume: u32,
    /// The lane pass's slot update, where H3 resumes (`0x734e35`).
    pub lane_resume: u32,
    /// Signal demand `0x720f60` (`thiscall(veh; A)`, `ret 4`), replayed.
    pub signal_fn: u32,
    /// The reservation test `0x7250f0` (`thiscall(veh; A, rec, entry,
    /// link, dir)`, `ret 0x14`), replayed.
    pub reserve_fn: u32,
}

/// §36.40: the sleep sites of 10.3.6.0. No callee bytes are recorded for
/// `0x728e30` here (the §36.19 memo detours its entry), `0x72b690`,
/// `0x720f60` or `0x7250f0`, nor bytes at the two resume points: the
/// resolver checks the `E8` and the displacement of the three sites; the
/// Windows gate checks the rest.
pub const SLEEP_SITES: SleepSites = SleepSites {
    follow_lookup: LanePassSite {
        site_va: 0x0073_53F6,
        callee_va: 0x0072_8E30,
    },
    lane_lookup: LanePassSite {
        site_va: 0x0073_4C4A,
        callee_va: 0x0072_8E30,
    },
    intents: LanePassSite {
        site_va: 0x0073_5ED6,
        callee_va: 0x0072_B690,
    },
    follow_resume: 0x0073_5CE1,
    lane_resume: 0x0073_4E35,
    signal_fn: 0x0072_0F60,
    reserve_fn: 0x0072_50F0,
};

/// §36.37: one redirected call of the stop-line walk `0x72fbc0`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeadReleaseSite {
    /// VA of the `E8` [V].
    pub site_va: u32,
    /// The callee [V].
    pub callee_va: u32,
    /// The callee's first bytes, when recorded (`None` = not recorded in
    /// this repo: only the site bytes and the displacement are verified;
    /// the Windows gate fills them in).
    pub callee_prologue: Option<&'static [u8]>,
    /// For the refusal message.
    pub what: &'static str,
}

/// §36.37: the three D3 sites of the stop-line walk (SPEC_DISCHARGE.md §4
/// D3, image only, not yet checked live).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeadReleaseSites {
    /// `0x730176`: `e8 25 73 f9 ff` → the stop query `0x6c74a0` (`ret 8`,
    /// `al`).
    pub stop: HeadReleaseSite,
    /// `0x73018b`: `e8 50 71 f9 ff` → the control type `0x6c72e0`
    /// (`ret 8`, `eax`).
    pub ctype: HeadReleaseSite,
    /// `0x7301ae`: `e8 0d f8 ff ff` → the turn / merge test `0x72f9c0`
    /// (`ret 0x14`, `al`).
    pub turn: HeadReleaseSite,
}

impl HeadReleaseSites {
    /// The three sites in install order.
    #[must_use]
    pub const fn all(&self) -> [HeadReleaseSite; 3] {
        [self.stop, self.ctype, self.turn]
    }
}

/// §36.37: the D3 sites of 10.3.6.0. No first bytes of `0x6c74a0`,
/// `0x6c72e0` or `0x72f9c0` are recorded in this repo (neither here nor in
/// `docs/re/phase0_notes.md`), so only the site bytes and the displacement
/// are verified until the Windows gate fills them in.
pub const HEAD_RELEASE_SITES: HeadReleaseSites = HeadReleaseSites {
    stop: HeadReleaseSite {
        site_va: 0x0073_0176,
        callee_va: 0x006C_74A0,
        callee_prologue: None,
        what: "stop-line walk call 0x730176 (E8 rel32 to 0x6c74a0)",
    },
    ctype: HeadReleaseSite {
        site_va: 0x0073_018B,
        callee_va: 0x006C_72E0,
        callee_prologue: None,
        what: "stop-line walk call 0x73018b (E8 rel32 to 0x6c72e0)",
    },
    turn: HeadReleaseSite {
        site_va: 0x0073_01AE,
        callee_va: 0x0072_F9C0,
        callee_prologue: None,
        what: "stop-line walk call 0x7301ae (E8 rel32 to 0x72f9c0)",
    },
};

/// §36.41: one redirected call of the delay count (SPEC_COUNT, image
/// only, not yet checked live).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DelaySite {
    /// The registry id that owns the site.
    pub id: crate::hooks::HookId,
    /// VA of the `E8` [V].
    pub site_va: u32,
    /// The callee [V].
    pub callee_va: u32,
    /// The callee's stack cleanup (`ret N`) [V].
    pub stack_bytes: u16,
    /// For the refusal message.
    pub what: &'static str,
}

/// §36.41: the delay count's sites in `crate::delay_count::Site` order.
/// ONE table: the stubs take their cleanup from it at compile time, the
/// resolver its VAs. Every value is [V] from SPEC_COUNT (§A.1, §4.1,
/// §4.2); no callee first bytes are recorded (the resolver checks `E8`
/// and the displacement). The pre-pass call #6 is the car-step table's
/// row (the same registry id): the session refuses the settings that
/// install a stub there.
pub const DELAY_SITES: [DelaySite; crate::delay_count::SITES] = {
    use crate::hooks::HookId as H;
    const fn row(
        id: H,
        site_va: u32,
        callee_va: u32,
        stack_bytes: u16,
        what: &'static str,
    ) -> DelaySite {
        DelaySite {
            id,
            site_va,
            callee_va,
            stack_bytes,
            what,
        }
    }
    [
        row(
            H::SubstepPrepass,
            0x0073_60B7,
            0x0073_5D90,
            0,
            "pre-pass call #6 0x7360b7 (E8 rel32 to 0x735d90)",
        ),
        row(
            H::DelayGreen,
            0x0073_43DD,
            0x006C_74A0,
            8,
            "green test 0x7343dd (E8 rel32 to 0x6c74a0)",
        ),
        row(
            H::DelayYield,
            0x0073_411B,
            0x006C_74A0,
            8,
            "yield test 0x73411b (E8 rel32 to 0x6c74a0)",
        ),
        row(
            H::DelayAllway,
            0x0073_3F1D,
            0x0072_C3A0,
            0x10,
            "all-way decision 0x733f1d (E8 rel32 to 0x72c3a0)",
        ),
        row(
            H::DelayStopNoOpp,
            0x0073_3FB8,
            0x006C_7030,
            8,
            "opposing approach 0x733fb8 (E8 rel32 to 0x6c7030)",
        ),
        row(
            H::DelayStopEmpty,
            0x0073_401B,
            0x0072_E6D0,
            0x1c,
            "upstream search 0x73401b (E8 rel32 to 0x72e6d0)",
        ),
        row(
            H::DelayCross,
            0x0073_3F53,
            0x0071_F7F0,
            0x10,
            "release crossing test 0x733f53 (E8 rel32 to 0x71f7f0)",
        ),
        row(
            H::DelayRtor,
            0x0073_4362,
            0x0071_F7F0,
            0x10,
            "right-on-red crossing test 0x734362 (E8 rel32 to 0x71f7f0)",
        ),
        row(
            H::DelayMerge,
            0x0073_3CF5,
            0x0072_F9C0,
            0x14,
            "merge test 0x733cf5 (E8 rel32 to 0x72f9c0)",
        ),
        row(
            H::DelayMove,
            0x0073_3ADA,
            0x0071_DB30,
            8,
            "speed update 0x733ada (E8 rel32 to 0x71db30)",
        ),
        row(
            H::DelayExitPre,
            0x0073_0051,
            0x0072_BD10,
            0x10,
            "exitClear call 0x730051 (E8 rel32 to 0x72bd10)",
        ),
        row(
            H::DelayExitTurn,
            0x0072_F9E1,
            0x0072_BD10,
            0x10,
            "exitClear call 0x72f9e1 (E8 rel32 to 0x72bd10)",
        ),
        row(
            H::DelayExitAllway,
            0x0073_3F0A,
            0x0072_BD10,
            0x10,
            "exitClear call 0x733f0a (E8 rel32 to 0x72bd10)",
        ),
        row(
            H::DelayExitStop,
            0x0073_3F9B,
            0x0072_BD10,
            0x10,
            "exitClear call 0x733f9b (E8 rel32 to 0x72bd10)",
        ),
        row(
            H::DelayExitLane,
            0x0072_BF2F,
            0x0072_0A60,
            0xc,
            "exitClear box loop call 0x72bf2f (E8 rel32 to 0x720a60)",
        ),
        row(
            H::DelayEnter0,
            0x0072_ADE8,
            0x0073_1EC0,
            0x20,
            "box entry call 0x72ade8 (E8 rel32 to 0x731ec0)",
        ),
        row(
            H::DelayEnter1,
            0x0073_3F87,
            0x0073_1EC0,
            0x20,
            "box entry call 0x733f87 (E8 rel32 to 0x731ec0)",
        ),
        row(
            H::DelayEnter2,
            0x0073_4396,
            0x0073_1EC0,
            0x20,
            "box entry call 0x734396 (E8 rel32 to 0x731ec0)",
        ),
        row(
            H::DelayEnter3,
            0x0073_46C0,
            0x0073_1EC0,
            0x20,
            "box entry call 0x7346c0 (E8 rel32 to 0x731ec0)",
        ),
        row(
            H::DelayEnter4,
            0x0073_4769,
            0x0073_1EC0,
            0x20,
            "box entry call 0x734769 (E8 rel32 to 0x731ec0)",
        ),
        row(
            H::DelayEnter5,
            0x0073_4826,
            0x0073_1EC0,
            0x20,
            "box entry call 0x734826 (E8 rel32 to 0x731ec0)",
        ),
        row(
            H::DelayBoxZero,
            0x0073_2394,
            0x0072_E4E0,
            0x18,
            "zero-time box exit call 0x732394 (E8 rel32 to 0x72e4e0)",
        ),
        row(
            H::DelayBoxExit,
            0x0073_4979,
            0x0072_E4E0,
            0x18,
            "box exit call 0x734979 (E8 rel32 to 0x72e4e0)",
        ),
    ]
};

/// One redirectable direct call of the car sub-step `0x736080` (§36.15.2,
/// §36.17): `E8 rel32` at `site_va` calling `callee_va`, `this` in `ecx`,
/// `stack_bytes` popped by the callee on every return path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SubstepSite {
    /// The §36.15.2 call-site number.
    pub num: u8,
    /// The registry id that owns the site.
    pub id: crate::hooks::HookId,
    /// The skip group.
    pub group: crate::substep_skip::SkipGroup,
    /// VA of the `E8`.
    pub site_va: u32,
    /// The callee the displacement must reach.
    pub callee_va: u32,
    /// The callee's stack cleanup (`ret N`).
    pub stack_bytes: u16,
    /// What a skipped call leaves in `eax`.
    pub result: crate::substep_skip::SkipResult,
}

/// §36.17: the sub-step call sites the extra-piece skips and the cull
/// counter may redirect, in address order. ONE table: the stubs take their
/// group bit, cleanup and result rule from it at compile time, the resolver
/// its VAs, so a correction is a one-line change.
///
/// Every value is `[V]` from the image (§36.15.2 call map; ABI facts read on
/// the Windows machine, 2026-12-03, image only): `this` in `ecx` and no
/// other register argument; one cleanup value on all return paths; no
/// callee tail-jumps; no in-scope site reads `eax` / `al` or the flags after
/// the call (only #17 and #18 do, and they are not here), and the body keeps
/// only `ebx/esi/edi/ebp` live across calls. Hence result `Keep` everywhere,
/// #19 included (the body discards the cull count). Not here: #3, #9, #10
/// (indirect), #16, #17, #20, #21 (pose and commit: must always run), #18
/// (`_ftol`), #22 (lot commit), #24 (`0x699e70` cache clear: `stdcall`, and
/// the body zeroes `+0x144` after it, so a skip would leave live nodes in a
/// map of count 0; never redirected).
pub const CAR_SUBSTEP_SITES: [SubstepSite; 14] = {
    use crate::hooks::HookId as H;
    use crate::substep_skip::SkipGroup as G;
    use crate::substep_skip::SkipResult::Keep;
    const fn row(
        num: u8,
        id: H,
        group: G,
        site_va: u32,
        callee_va: u32,
        stack_bytes: u16,
    ) -> SubstepSite {
        SubstepSite {
            num,
            id,
            group,
            site_va,
            callee_va,
            stack_bytes,
            result: Keep,
        }
    }
    [
        // #1 compaction (links, boxes): thiscall, no args, `ret` [V].
        row(
            1,
            H::SubstepCompactLinks,
            G::Compact,
            0x0073_608F,
            0x0071_E920,
            0,
        ),
        // #2 compaction (lots): thiscall, no args, `ret` [V]; rel32 straddles.
        row(
            2,
            H::SubstepCompactLots,
            G::Compact,
            0x0073_6096,
            0x0072_35A0,
            0,
        ),
        // #4 sort boxes: thiscall, no args, `ret` [V].
        row(4, H::SubstepSortBoxes, G::Sort, 0x0073_60A9, 0x0072_6A10, 0),
        // #5 sort lots: thiscall, no args, `ret` [V].
        row(5, H::SubstepSortLots, G::Sort, 0x0073_60B0, 0x0072_6A90, 0),
        // #6 pre-pass: thiscall, no args, `ret` [V].
        row(
            6,
            H::SubstepPrepass,
            G::Prepass,
            0x0073_60B7,
            0x0073_5D90,
            0,
        ),
        // #7 car-following per link-dir: thiscall, 4 args, `ret 0x10` [V];
        // rel32 straddles.
        row(
            7,
            H::SubstepFollowLinks,
            G::Follow,
            0x0073_6135,
            0x0073_5300,
            0x10,
        ),
        // #8 car-following per box-dir: `ret 0x10` [V].
        row(
            8,
            H::SubstepFollowBoxes,
            G::Follow,
            0x0073_61C8,
            0x0073_5300,
            0x10,
        ),
        // #11 lot-path following: thiscall, 5 args, `ret 0x14` [V].
        row(
            11,
            H::SubstepLotFollow,
            G::LotFollow,
            0x0073_62C9,
            0x0072_F5F0,
            0x14,
        ),
        // #12 integrator per link-dir: thiscall, 4 args, `ret 0x10` [V].
        row(
            12,
            H::SubstepIntegrateLinks,
            G::Integrate,
            0x0073_6381,
            0x0073_39E0,
            0x10,
        ),
        // #13 integrator per box-dir: `ret 0x10` [V]; rel32 straddles.
        row(
            13,
            H::SubstepIntegrateBoxes,
            G::Integrate,
            0x0073_6406,
            0x0073_39E0,
            0x10,
        ),
        // #14 lot drive: thiscall, 2 args, `ret 8` [V]; the body re-finds
        // its lot node after the call.
        row(
            14,
            H::SubstepLotDrive,
            G::LotMove,
            0x0073_64DF,
            0x0072_D3D0,
            8,
        ),
        // #15 lot departure: thiscall, 2 args, `ret 8` [V]; same re-lookup.
        row(
            15,
            H::SubstepLotDepart,
            G::LotMove,
            0x0073_64F7,
            0x0072_E970,
            8,
        ),
        // #19 gridlock cull: thiscall `(vec, k)`, two returns, both `ret 8`;
        // `eax` = cars delivered (`0x89db32`), 0 on the `k <= 0` path [V];
        // the body ignores it (`inc ebx`) [V], so a skip keeps `eax`.
        row(19, H::SubstepCull, G::Cull, 0x0073_6698, 0x0089_DAA0, 8),
        // #23 spawn service: thiscall `(key)`, `ret 4` [V]; rel32 straddles;
        // `[this + 0x2bc] = 0` at `0x736832` before the loop.
        row(23, H::SubstepSpawn, G::Spawn, 0x0073_6875, 0x0073_0810, 4),
    ]
};

/// §36.19: one entry the memo front ends detour (an 8-byte `E9` write,
/// `stolen` bytes relocated into the trampoline, which jumps back to
/// `va + stolen`). `bytes` are checked exactly at resolve; the first 8 are
/// the bytes the patch replaces and uninstall writes back.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FastEntry {
    /// Entry VA (8-aligned).
    pub va: u32,
    /// The verified leading bytes (at least 8).
    pub bytes: &'static [u8],
    /// Bytes relocated (`5..=8`; the next instruction starts there).
    pub stolen: u8,
}

/// §36.19: the agent-map find `0x7232d0`, all 96 bytes of the function
/// (`[V]` listing, 2026-12-03): one `ret 8`; found `*out = {node,
/// &buckets[key % count]}`, missing `*out = {buckets[count] = 0xFFFFFFFF,
/// &buckets[count]}`; `eax = out`. Boundaries +4, +7, +8: 8 relocated.
pub const FAST_FIND_BYTES: [u8; 96] = [
    0x8B, 0x44, 0x24, 0x08, 0x83, 0xEC, 0x08, 0x56, 0x8B, 0x30, 0x33, 0xD2, 0x57, 0x8B, 0x79, 0x08,
    0x8B, 0xC6, 0xF7, 0xF7, 0x8B, 0x49, 0x04, 0x8B, 0x04, 0x91, 0x8D, 0x14, 0x91, 0x85, 0xC0, 0x74,
    0x0E, 0x3B, 0x30, 0x74, 0x31, 0x8B, 0x80, 0xDC, 0x01, 0x00, 0x00, 0x85, 0xC0, 0x75, 0xF2, 0x8D,
    0x04, 0xB9, 0x8B, 0x08, 0x89, 0x4C, 0x24, 0x08, 0x89, 0x44, 0x24, 0x0C, 0x8B, 0x44, 0x24, 0x14,
    0x8D, 0x4C, 0x24, 0x08, 0x8B, 0x11, 0x8B, 0x49, 0x04, 0x5F, 0x89, 0x10, 0x89, 0x48, 0x04, 0x5E,
    0x83, 0xC4, 0x08, 0xC2, 0x08, 0x00, 0x89, 0x44, 0x24, 0x08, 0x89, 0x54, 0x24, 0x0C, 0xEB, 0xDC,
];
/// §36.19: `operator[]` `0x728e30`, first 27 bytes (`[V]`): `mov eax,
/// fs:[0]; push -1; push 0xc4ddf6; push eax; mov fs:[0], esp; sub esp,
/// 0x3c0`. `__thiscall(map; const u32* key)`, one `ret 4` at `0x728f19`,
/// `eax = node + 4`. Boundary at +8: 8 relocated.
pub const FAST_INDEX_BYTES: [u8; 27] = [
    0x64, 0xA1, 0x00, 0x00, 0x00, 0x00, 0x6A, 0xFF, 0x68, 0xF6, 0xDD, 0xC4, 0x00, 0x50, 0x64, 0x89,
    0x25, 0x00, 0x00, 0x00, 0x00, 0x81, 0xEC, 0xC0, 0x03, 0x00, 0x00,
];
/// §36.19: the erase `0x726460` (EASTL `erase(const key&)`), first 11
/// bytes (`[V]`): `push ecx; push ebx; mov ebx, ecx; mov eax, [ebx+0xc];
/// mov ecx, [esp+0xc]`. `__thiscall(map; const u32* key)`, one `ret 4`.
/// Boundaries +1, +2, +4, +7, +11: 7 relocated, byte +7 (`8b`) kept.
pub const FAST_ERASE_BYTES: [u8; 11] = [
    0x51, 0x53, 0x8B, 0xD9, 0x8B, 0x43, 0x0C, 0x8B, 0x4C, 0x24, 0x0C,
];
/// §36.19: `DoFreeNodes(buckets, count)` `0x725950` (the clear), first 10
/// bytes (`[V]`): `push ebx; xor ebx, ebx; cmp [esp+0xc], ebx; jbe +0x57;
/// push ebp`. One `ret 8`; `ecx` not read. The `jbe rel8` at +7 must stay
/// in place and gets its flags from the relocated `cmp`: 7 relocated, byte
/// +7 (`76`) kept.
pub const FAST_CLEAR_BYTES: [u8; 10] = [0x53, 0x33, 0xDB, 0x39, 0x5C, 0x24, 0x0C, 0x76, 0x57, 0x55];
/// §36.19: the curve table `0x6c68e0`, first 16 bytes (`[V]`): `sub esp,
/// 0x20; fldz; xorps xmm0, xmm0; push ebx; push esi; push edi; mov edi,
/// [esp+0x30]; push ecx`. `(bez, outTbl)`, one `ret 8`. Boundary at +8:
/// 8 relocated (the trampoline runs the `fldz`; a hit never does).
pub const FAST_CURVE_BYTES: [u8; 16] = [
    0x83, 0xEC, 0x20, 0xD9, 0xEE, 0x0F, 0x57, 0xC0, 0x53, 0x56, 0x57, 0x8B, 0x7C, 0x24, 0x30, 0x51,
];
/// §36.19: direct calls that tie the agent memo's entries together, each
/// checked as `E8 rel32` to the expected callee (`[V]` sites): the find
/// inside `operator[]`, the erase's only caller (slot 35), and the three
/// clear callers (slot-4 reset, the destructor body, `~hashtable`).
pub const FAST_AGENT_CALLS: [(u32, u32); 5] = [
    (0x0072_8E5C, 0x0072_32D0),
    (0x0072_69F5, 0x0072_6460),
    (0x0072_D2AC, 0x0072_5950),
    (0x0073_33F9, 0x0072_5950),
    (0x0072_750D, 0x0072_5950),
];

/// §36.19 memo anchors. Resolved separately from every other anchor (and
/// the two memos separately from each other): a mismatch only disables
/// that memo.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FastStepLayout {
    /// Find `0x7232d0`.
    pub find: FastEntry,
    /// `operator[]` `0x728e30`.
    pub index: FastEntry,
    /// Erase `0x726460`.
    pub erase: FastEntry,
    /// Clear `0x725950`.
    pub clear: FastEntry,
    /// Curve table `0x6c68e0`.
    pub curve: FastEntry,
    /// Agent memo call anchors `(site, callee)`.
    pub agent_calls: &'static [(u32, u32)],
    /// Whether every field above is verified.
    pub status: ProfileStatus,
}

impl FastStepLayout {
    /// Layout of 10.3.6.0 (every row `[V]`, listings of 2026-12-03).
    pub const EA_10_3_6_0: Self = Self {
        find: FastEntry {
            va: 0x0072_32D0,
            bytes: &FAST_FIND_BYTES,
            stolen: 8,
        },
        index: FastEntry {
            va: 0x0072_8E30,
            bytes: &FAST_INDEX_BYTES,
            stolen: 8,
        },
        erase: FastEntry {
            va: 0x0072_6460,
            bytes: &FAST_ERASE_BYTES,
            stolen: 7,
        },
        clear: FastEntry {
            va: 0x0072_5950,
            bytes: &FAST_CLEAR_BYTES,
            stolen: 7,
        },
        curve: FastEntry {
            va: 0x006C_68E0,
            bytes: &FAST_CURVE_BYTES,
            stolen: 8,
        },
        agent_calls: &FAST_AGENT_CALLS,
        status: ProfileStatus::Verified,
    };
}

/// §36.10 car step split: every anchor the slot-37 replacement relies on.
///
/// Resolved separately from every other anchor by [`resolve_car_step`]: a
/// mismatch only disables the car step hook.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CarStepLayout {
    /// Index of `cTransportVehicle` in [`BuildProfile::classes`].
    pub class: usize,
    /// Slot index (37).
    pub slot: u32,
    /// VA of the slot (`0xD26C18`).
    pub slot_va: u32,
    /// The value the slot must hold (`0x7368e0`).
    pub car_step_va: u32,
    /// Leading bytes of `0x7368e0` (signature pattern).
    pub car_step_prologue: &'static str,
    /// VA of the `h` field `disp32` in the prologue.
    pub h_disp_va: u32,
    /// `this + 0x29c`: `f32` current sub-step `h`.
    pub h_offset: u32,
    /// `this + 0x2a0`: `f32` last sub-step `h`.
    pub last_h_offset: u32,
    /// VA of the slot-63 call sequence.
    pub cost_call_va: u32,
    /// Vtable offset of slot 63 (`0xFC`).
    pub cost_slot_offset: u32,
    /// VA of the `movss xmm1, [0.1]` load.
    pub max_load_va: u32,
    /// VA of the `0.1f` constant.
    pub max_step_va: u32,
    /// Its bits (`0x3dcccccd`).
    pub max_step_bits: u32,
    /// VA of the `2^-16` floor constant.
    pub min_step_va: u32,
    /// Its bits (`0x37800000`).
    pub min_step_bits: u32,
    /// VA of `mov ecx, esi; call sub-step`.
    pub substep_call_va: u32,
    /// The sub-step (`0x736080`).
    pub substep_va: u32,
    /// Leading bytes of the sub-step (signature pattern; empty = not
    /// captured, never resolves).
    pub substep_prologue: &'static str,
    /// §36.17: the redirectable call sites of the sub-step.
    pub substep_sites: &'static [SubstepSite],
    /// §36.17: `this + 0x2bc`, the spawn service's cars-waiting counter.
    pub spawn_wait_offset: u32,
    /// §36.17: VA of its `disp32` in the store at `0x736832`.
    pub spawn_wait_disp_va: u32,
    /// §36.21: the leader-gap call site (resolved on its own by
    /// [`resolve_leader_credit`]).
    pub leader_gap: LeaderGapSite,
    /// §36.23: the horizon call sites (resolved on their own by
    /// [`resolve_horizon`]).
    pub horizon: HorizonSites,
    /// §36.23: the crossing counter's call site ([`resolve_crossing`]).
    pub crossing: CrossingSite,
    /// §36.37: the head-release sites ([`resolve_head_release`]).
    pub head_release: HeadReleaseSites,
    /// §36.41: the delay count's sites ([`resolve_delay_count`]).
    pub delay: &'static [DelaySite],
    /// §36.39: the pre-pass lane-pass call (resolved with the sub-step
    /// sites on [`PREPASS_LANES_BIT`]).
    pub lane_pass: LanePassSite,
    /// §36.40: the sleep's sites (resolved with the sub-step sites on
    /// [`SLEEP_FOLLOW_BIT`], [`SLEEP_LANE_BIT`], [`SLEEP_INTENTS_BIT`]).
    pub sleep: SleepSites,
    /// Whether every field above is verified.
    pub status: ProfileStatus,
}

impl CarStepLayout {
    /// Layout of 10.3.6.0.
    pub const EA_10_3_6_0: Self = Self {
        class: 0,
        slot: CAR_STEP_SLOT,
        slot_va: CAR_STEP_SLOT_VA,
        car_step_va: CAR_STEP_VA,
        car_step_prologue: CAR_STEP_PROLOGUE,
        h_disp_va: CAR_STEP_H_DISP_VA,
        h_offset: 0x29c,
        last_h_offset: 0x2a0,
        cost_call_va: CAR_STEP_COST_CALL_VA,
        cost_slot_offset: PENALTY_WRITER_SLOT * 4,
        max_load_va: CAR_STEP_MAX_LOAD_VA,
        max_step_va: CAR_STEP_MAX_STEP_VA,
        max_step_bits: 0x3dcc_cccd,
        min_step_va: CAR_STEP_MIN_STEP_VA,
        min_step_bits: 0x3780_0000,
        substep_call_va: CAR_STEP_SUBSTEP_CALL_VA,
        substep_va: CAR_SUBSTEP_VA,
        substep_prologue: CAR_SUBSTEP_PROLOGUE,
        substep_sites: &CAR_SUBSTEP_SITES,
        spawn_wait_offset: CAR_SPAWN_WAIT_OFFSET,
        spawn_wait_disp_va: CAR_SPAWN_WAIT_DISP_VA,
        leader_gap: LEADER_GAP_SITE,
        horizon: HORIZON_SITES,
        crossing: CROSSING_SITE,
        head_release: HEAD_RELEASE_SITES,
        delay: &DELAY_SITES,
        lane_pass: LANE_PASS_SITE,
        sleep: SLEEP_SITES,
        status: ProfileStatus::Verified,
    };

    /// The 10 slot-63 call bytes: `mov eax, [esi]; mov edx, [eax+off];
    /// call edx`.
    #[must_use]
    pub const fn cost_call_bytes(&self) -> [u8; 10] {
        let o = self.cost_slot_offset.to_le_bytes();
        [0x8B, 0x06, 0x8B, 0x90, o[0], o[1], o[2], o[3], 0xFF, 0xD2]
    }

    /// The 8 ceiling-load bytes: `movss xmm1, [max_step_va]`.
    #[must_use]
    pub const fn max_load_bytes(&self) -> [u8; 8] {
        let a = self.max_step_va.to_le_bytes();
        [0xF3, 0x0F, 0x10, 0x0D, a[0], a[1], a[2], a[3]]
    }

    /// The 7 sub-step call bytes: `mov ecx, esi; call substep_va`.
    #[must_use]
    pub const fn substep_call_bytes(&self) -> [u8; 7] {
        let r = call_rel32(self.substep_call_va.wrapping_add(2), self.substep_va).to_le_bytes();
        [0x8B, 0xCE, 0xE8, r[0], r[1], r[2], r[3]]
    }
}

/// A verified car step target (§36.10).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResolvedCarStep {
    /// The layout.
    pub layout: CarStepLayout,
    /// VA of slot 37.
    pub slot_addr: u32,
    /// Its verified original (`0x7368e0`).
    pub original: u32,
    /// `cTransportVehicle` vtable.
    pub vehicle_vtable: u32,
    /// `this + this`: handler ID (`0x30`).
    pub handler_offset: u32,
    /// cartraffic handler ID.
    pub car_handler: u32,
}

/// Phase 3a bus de-clumping (§14 / §29.2): `DispatchToWaypoint` (`0x722130`)
/// `bool __thiscall(cTransportVehicle* this, cVehicleAgent* agent, rec92* rec, int transIdx)`,
/// `ret 0x0c`.
///
/// Starts with §29.2's verified 5-byte prologue `53 8B 5C 24 08` (`push ebx;
/// mov ebx,[esp+8]`), then pins `agent+0xcc` (`8B 83 CC 00 00 00`) and
/// `this+0x44 = sim` (`8B 4E 44`).
pub const DISPATCH_TO_WAYPOINT_PROLOGUE: &str =
    "53 8B 5C 24 08 8B 83 CC 00 00 00 8B 00 55 56 8B F1 8B 4E 44 8B 11 57 50";
/// Direct `call DispatchToWaypoint` at `0x733df0` (`bus stop -> next stop`,
/// §14): `0x733df5 + 0xfffee33b == 0x722130`, followed by `test al, al; jz …`
/// (pinning the `bool` return in `al`).
pub const BUS_STOP_CALLSITE_BYTES: &str =
    "E8 3B E3 FE FF 84 C0 0F 84 DD FE FF FF C6 44 24 68 01 E9 D3 FE FF FF 8B";

/// Phase 3c (§29.3 / §33.2 `[V]`): `SelectKey + CurbSpawn` (`0x83c570`,
/// slot 67 of three vtables, `__thiscall(veh; int transIdx, bool forceCurb)`,
/// `ret 8`, returns `al` = slot-44 CurbSpawn's bool; `false` aborts the trip).
pub const SELECT_KEY_VA: u32 = 0x0083_C570;
/// `SelectKey` prologue (§29.3 `[V]`): `push ecx; push ebx; push ebp; push esi;
/// mov esi, [esp+0x14]; imul esi, esi, 0x5c`.
pub const SELECT_KEY_PROLOGUE: &str = "51 53 55 56 8B 74 24 14 6B F6 5C";
/// The ONLY two direct `E8 rel32` callers of `SelectKey`, both in car spawn
/// slot 59 (`0x72a5d8`, `0x72a645`), guaranteeing pedestrians are never touched.
pub const SELECT_KEY_CALL_SITES: [u32; 2] = [0x0072_A5D8, 0x0072_A645];
/// Phase 3c (§29.3): `ReserveStops` (`0x726cc0`,
/// `__thiscall(veh; pool*, agent*, link, dir, f32, f32, flag)`, `ret 0x1c`,
/// returns `f32` with `-1.0` = none).
pub const RESERVE_STOPS_VA: u32 = 0x0072_6CC0;
/// `ReserveStops` prologue (§29.3 `[V]`): `sub esp, 0x20; movss xmm0, [0x00cf8d54]`.
pub const RESERVE_STOPS_PROLOGUE: &str = "83 EC 20 F3 0F 10 05 54 8D CF 00";
/// Slot 88 `E8 rel32` callers of `ReserveStops` (`0x7279f3`, `0x727a15`,
/// §29.5). §33.1 `[V]`: both pass `reserve = 0` (spawn-direction **probe
/// only**, never change occupancy), so they are verified but **not** patched;
/// the filter point is [`SCAN_STOP_CALL_SITES`].
pub const RESERVE_STOPS_CALL_SITES: [u32; 2] = [0x0072_79F3, 0x0072_7A15];
/// `ScanStop` (`0x724b30`, §33.1 `[V]`): `__thiscall(veh; agent*, entry*,
/// f32 lo, f32 hi, int dir, bool eitherSide, bool bit3, int* outWp,
/// f32* outParam)`, `ret 0x24`, returns `al` (accept). `entry` = 8-byte
/// stop-list entry `{f32 param, i32 wpId}`. Accepts iff
/// `occ(wpId)+4 < [wp+0xc]`.
pub const SCAN_STOP_VA: u32 = 0x0072_4B30;
/// The only four `E8 rel32` callers of `ScanStop`, all inside `ReserveStops`
/// (§33.1 `[V]`): filtering here covers the `reserve = 1` reservations in
/// `0x727b80` and the slot-88 probes, while native occupancy (`occ+4 += n`),
/// release (`0x727da5`) and the `agent+0xcc` push stay untouched.
/// Displacements: `0x726dc9` / `0x726e59` fit one 8-byte block,
/// `0x726edf` / `0x726f7f` (offset 7) straddle one.
pub const SCAN_STOP_CALL_SITES: [u32; 4] = [0x0072_6DC8, 0x0072_6E58, 0x0072_6EDE, 0x0072_6F7E];
/// `ScanStop` prologue (§34.4 `[V]`): `mov eax,[esp+0x14]` (dir); `sub esp,8`;
/// `push ebx/ebp/esi/edi`; `mov esi,ecx`; `test eax,eax; jnz`.
pub const SCAN_STOP_PROLOGUE: &str = "8B 44 24 14 83 EC 08 53 55 56 57 8B F1 85 C0 75";
/// `PickNext` (`0x89c110`, §27.3 `[V]`): `cdecl (graph, pool, u8* uFlag,
/// int link, int dir, A, int allowU, B)`, plain `ret`, returns the next key
/// (`link*2|dir`) or `-1`.
pub const PICK_NEXT_VA: u32 = 0x0089_C110;
/// `PickNext` prologue (§27.3 `[V]`): `sub esp,0xc0; xorps xmm0,xmm0; push
/// ebx; mov ebx,[esp+0xd4]; push esi; mov esi,[esp+0xd0]…`.
pub const PICK_NEXT_PROLOGUE: &str =
    "81 EC C0 00 00 00 0F 57 C0 53 8B 9C 24 D4 00 00 00 56 8B B4 24 D0 00 00";
/// `FillSlot` (`0x7289f0`, §27.3 `[V]`): `__thiscall(veh; agent*, int*
/// ioKey, int* ioLink, int* ioDir, u8* ioAllowU, int idx, pool*, req*)`,
/// `ret 0x20`.
pub const FILL_SLOT_VA: u32 = 0x0072_89F0;
/// `FillSlot` prologue (§27.3 `[V]`): `sub esp,0xc; mov eax,[esp+0x20]; mov
/// al,[eax]; push ebx; push ebp; mov ebp,[esp+0x20]; push esi; push edi;
/// mov edi,ecx; mov [esp+0x10],al; test…`. Pins the body frame: `esp` =
/// entry `- 0x1c` (12 bytes of locals + 4 saved registers).
pub const FILL_SLOT_PROLOGUE: &str =
    "83 EC 0C 8B 44 24 20 8A 00 53 55 8B 6C 24 20 56 57 8B F9 88 44 24 10 84";
/// The four `E8 rel32` `PickNext` calls inside `FillSlot` (§34.4 `[V]`). The
/// displacement of `0x728cec` (`0x728ced..0x728cf0`) straddles an 8-byte
/// block (guarded `jmp $` protocol); the other three fit one block.
pub const FILL_SLOT_PICK_NEXT_SITES: [u32; 4] =
    [0x0072_8AEF, 0x0072_8B3B, 0x0072_8CA1, 0x0072_8CEC];
/// `PickNextStop` (`0x729160`, vtable slot 32, §29.3).
pub const PICK_NEXT_STOP_VA: u32 = 0x0072_9160;
/// `trans + 0xc0`: transaction creation tick (`CreateTransaction 0x5eb130`,
/// verified live on Riverbend, §29.1).
pub const TRANS_CREATED_TICK_OFFSET: u32 = 0xC0;

/// Phase 3c (§29.3) live persistent OD binding ("merry-go-round" fix): every
/// VA and struct offset used by [`crate::od_persist`].
///
/// Resolved separately from core anchors by [`resolve_od_persist`]: a mismatch
/// only disables OD persistence and never blocks v4.2.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OdPersistLayout {
    /// `SelectKey + CurbSpawn` (`0x83c570`, `__thiscall(veh; trans, lotKey)`, `ret 8`).
    pub select_key_va: u32,
    /// The only two direct `E8 rel32` callers of `SelectKey`, both in car spawn
    /// slot 59 (`0x72a5d8`, `0x72a645`).
    pub select_key_call_sites: [u32; 2],
    /// `ReserveStops` (`0x726cc0`, `__thiscall(veh; pool*, agent*, link, dir, f32, f32, reserve)`,
    /// `ret 0x1c`, returns `-1.0f` when no stop is reserved).
    pub reserve_stops_va: u32,
    /// Slot 88 `E8 rel32` callers of `ReserveStops` (`0x7279f3`, `0x727a15`):
    /// probe only (`reserve = 0`, §33.1); verified, not patched.
    pub reserve_stops_call_sites: [u32; 2],
    /// `ScanStop` (`0x724b30`, §33.1): the per-entry accept test.
    pub scan_stop_va: u32,
    /// Its four `E8 rel32` callers inside `ReserveStops` (the patched sites).
    pub scan_stop_call_sites: [u32; 4],
    /// Offset from `ScanStop`'s entry `esp` (return-address slot, `E_s`) to
    /// `ReserveStops`'s `bool reserve` argument (arg 7, `[E_r + 0x1c]`):
    /// `E_r = E_s + 0x58` at all four sites, so `[E_s + 0x74]`. Never written
    /// by `ReserveStops` (only read at `0x726fd6`, after the scan loops;
    /// §36.5 `[R1]` `[V]`). `reserve == 0` is a slot-88 probe: the `ScanStop`
    /// hook passes it through untouched.
    pub reserve_arg_offset: u32,
    /// Stop-list entry `{f32 param, i32 wpId}`: `wpId` at `+4` (§33.1).
    pub stop_entry_wp_offset: u32,
    /// `[sim + 0x2dc]`: waypoint array base (`sim->vf[0x1f8]` = `0x5e4a80`, §33.1).
    pub sim_waypoints_offset: u32,
    /// `sim + 0x17a0`: `u32` game-minute counter, `++` once per GlassBox
    /// tick at `0x5e54d0` (§36.6 `[V]`; the bench clock).
    pub sim_game_minutes_offset: u32,
    /// Waypoint record stride (32).
    pub waypoint_stride: u32,
    /// `wp + 4`: owning unit index (§33.1).
    pub waypoint_unit_offset: u32,
    /// `wp + 0xc`: `i32` capacity (§33.1; *not* occupancy, corrects §14).
    pub waypoint_capacity_offset: u32,
    /// `veh + 0x64`: waypoint occupancy hash map (§33.1).
    pub vehicle_occupancy_offset: u32,
    /// Occupancy map `+4`: bucket array (`u32` node pointers).
    pub occupancy_buckets_offset: u32,
    /// Occupancy map `+8`: bucket count (`bucket = wpId % count`).
    pub occupancy_bucket_count_offset: u32,
    /// Occupancy node `+0`: `i32 wpId` key.
    pub occupancy_node_key_offset: u32,
    /// Occupancy node `+4`: occupancy record pointer.
    pub occupancy_node_value_offset: u32,
    /// Occupancy node `+0x14`: next node in the bucket chain (0 = end).
    pub occupancy_node_next_offset: u32,
    /// Occupancy record `+4`: `i32` reserved count (`+2` = u8 stop side).
    pub occupancy_reserved_offset: u32,
    /// `[sim + 0x554]`: unit array (`0x380`-byte units, §29.1 / §33.1).
    pub sim_units_offset: u32,
    /// Unit stride (`0x380`).
    pub unit_stride: u32,
    /// `unit + 0x64`: active flag (§29.1).
    pub unit_active_offset: u32,
    /// `unit + 0x36c`: `std::vector` of 8-byte `{i32 wpId (-1 = none), …}` (§33.1).
    pub unit_waypoints_offset: u32,
    /// `trans + 4`: handler ID (cartraffic for car trips, §33.2).
    pub trans_handler_offset: u32,
    /// `trans + 0x1c`: cargo resource map (§29.1 / §33.2); `[map]` / `[map+4]`
    /// = entries begin / end of 12-byte `{i16 res, u16 next, i32 amount, i32 cap}`.
    pub trans_cargo_map_offset: u32,
    /// Resource-map entry stride (12).
    pub resource_entry_stride: u32,
    /// Resource-map entry `+4`: `i32 amount`.
    pub resource_entry_amount_offset: u32,
    /// Content DB `+0x90` / `+0x94`: sorted vector of 8-byte `{u32 mID, i32 idx}`
    /// (§33.3, read live by `rpm_resources.py`).
    pub content_mid_vec_offset: u32,
    /// `veh + 0x1d4`: bucket array of the `hash_map<u32 transIdx, cVehicleAgent>`
    /// at `veh + 0x1d0` (same verified map as [`HystLayout::agent_map_offset`]).
    pub agent_map_buckets_offset: u32,
    /// `veh + 0x1d8`: its bucket count (`bucket = transIdx % count`).
    pub agent_map_bucket_count_offset: u32,
    /// Node `{u32 transIdx, cVehicleAgent inline at +4, …}`: agent = node + 4,
    /// so `transIdx = [agent - 4]` (verified by walking the bucket chain).
    pub agent_node_value_offset: u32,
    /// Node `+0x1dc`: next node in the bucket chain.
    pub agent_node_next_offset: u32,
    /// `cVehicleAgent` vtable (`0xd26b20`).
    pub agent_vtable: u32,
    /// `PickNextStop` (`0x729160`, fallback arrival hook anchor, §29.3).
    pub pick_next_stop_va: u32,
    /// `cTransportVehicle + 0x30`: handler ID (cartraffic `0x54ABDF8C`).
    pub vehicle_handler_offset: u32,
    /// `[veh + 0x0c]` = owner of the `rec92` vector.
    pub rec92_owner_offset: u32,
    /// `[owner + 0x14]` = `rec92` vector begin (`+0x18` = end).
    pub rec92_vec_offset: u32,
    /// `rec92` stride (`0x5c`).
    pub rec92_stride: u32,
    /// `[rec + 0x30]` = destination class key / pool key.
    pub rec92_pool_key_offset: u32,
    /// `trans + 0x08`: source unit index (`CreateTransaction 0x5eb130`, §29.1).
    pub trans_source_unit_offset: u32,
    /// `trans + 0x10`: destination unit index (equals source at creation, §29.1).
    pub trans_dest_unit_offset: u32,
    /// `trans + 0x18`: trip definition handle (`StartTransaction 0x5db460`, §29.1).
    pub trans_def_handle_offset: u32,
    /// `trans + 0xc0`: creation tick (`CreateTransaction 0x5eb130`, verified live on Riverbend).
    pub trans_created_tick_offset: u32,
    /// `cVehicleAgent + 0xcc`: waypoint queue vector (`{wpId, linkEnd, n}`).
    pub agent_waypoint_queue_offset: u32,
    /// `PickNext` (`0x89c110`, §27.3 / §34.4): the per-hop chooser that
    /// `FillSlot` calls; the engine-native steering point.
    pub pick_next_va: u32,
    /// `FillSlot` (`0x7289f0`): owner of the four `PickNext` call sites.
    pub fill_slot_va: u32,
    /// The four `E8 rel32` `PickNext` calls inside `FillSlot` (§34.4 `[V]`).
    pub fill_slot_pick_next_sites: [u32; 4],
    /// At a `FillSlot -> PickNext` call, offset from the callee-entry `esp`
    /// (return address) to `FillSlot`'s `agent*` argument: `4` (ret) + `0x20`
    /// (eight cdecl args) + `0x1c` (body frame, [`FILL_SLOT_PROLOGUE`]) + `4`
    /// = `0x44`. §27.3 `[V]` for sites 0/1 (`idx` at `+0x58`, return
    /// addresses `0x728af4` / `0x728b40`); sites 2/3 `[I]` (same frame) and
    /// cross-checked at run time (agent vtable, agent-map walk, `esi`,
    /// `pool`, `req -> transIdx`), any mismatch passes vanilla through.
    pub fill_slot_frame_agent_offset: u32,
    /// Same frame: `FillSlot`'s `idx` argument (`+0x58`, §27.3 `[V]`).
    pub fill_slot_frame_idx_offset: u32,
    /// Same frame: `FillSlot`'s `pool*` argument (`+0x5c`).
    pub fill_slot_frame_pool_offset: u32,
    /// Same frame: `FillSlot`'s `req*` argument (`+0x60`).
    pub fill_slot_frame_req_offset: u32,
    /// `wp + 0`: pool (destination-class) key of the waypoint (§34.2 `[V]`,
    /// corrects §33.1's "slot-rule index").
    pub waypoint_pool_key_offset: u32,
    /// `wp + 0x10`: maximum capacity (§34.2 `[V]`).
    pub waypoint_max_capacity_offset: u32,
    /// `[sim + 0x558]`: end of the unit vector (`[sim + 0x554]` = begin,
    /// MSVC `std::vector`) `[I]`; validated (`0x380` multiple, bounded).
    pub sim_units_end_offset: u32,
    /// `unit + 0x210`: per-unit resource map (§29.1 `[V]`; entries vector
    /// `[map]` / `[map + 4]` of 12-byte `{i16 res, u16 next, i32 amount,
    /// i32 capacity}`).
    pub unit_resource_map_offset: u32,
    /// Resource-map entry `+8`: `i32 capacity`.
    pub resource_entry_capacity_offset: u32,
    /// `unit + 0x36c` vector entry stride (8: `{i32 wpId, …}`, §34.2).
    pub unit_waypoint_entry_stride: u32,
    /// `cartraffic + 0x120`: `std::vector<i32>` pool key -> pool index
    /// (`-1` = none; `rpm_pools_census.py`, §27 `[V]`).
    pub vehicle_pool_keymap_offset: u32,
    /// `cartraffic + 0x1f8`: begin iterator `{cur, first, last, node}` of the
    /// `cVehiclePathPool` deque (`+0x1f0`, §27 `[V]`).
    pub vehicle_pool_deque_iter_offset: u32,
    /// `cVehiclePathPool` size in the deque (`0x108`).
    pub pool_stride: u32,
    /// Pools per deque block (4).
    pub pools_per_block: u32,
    /// `pool + 0x30`: citywide free capacity (`SelectKey` takes the first key
    /// whose pool has `> 0`, §33.2 `[V]`).
    pub pool_free_capacity_offset: u32,
    /// `pool + 0xac + end * 0x10`: per-link stop-list record vectors
    /// (§33.1 / §34.2 `[V]`).
    pub pool_stop_lists_offset: u32,
    /// Stride between the two end vectors (`0x10`).
    pub pool_stop_list_end_stride: u32,
    /// Per-link stop record stride (20: `{i32 count, ptr begin, ptr end, …}`).
    pub stop_link_record_stride: u32,
    /// Stop-list entry stride (8: `{f32 param, i32 wpId}`).
    pub stop_entry_stride: u32,
    /// `rec92 + 0xc` / `+0x10`: candidate pool-key vector (`SelectKey`
    /// walks it in order, §33.2 `[V]`).
    pub rec92_keys_vec_offset: u32,
    /// `cVehiclePathPool` vtable (same as [`HystLayout::pool_vtable`]).
    pub pool_vtable: u32,
    /// `agent + 0x9c`: `path[0].key` (`i16 link*2|dir`, §34.4 `[V]`): the
    /// link the car is on, used for the per-link reject budget.
    pub agent_path_key_offset: u32,
    /// Whether every field above is verified.
    pub status: ProfileStatus,
}

impl OdPersistLayout {
    /// §29.1 / §29.3 / §29.5 layout of EA App 10.3.6.0.
    pub const EA_10_3_6_0: Self = Self {
        select_key_va: SELECT_KEY_VA,
        select_key_call_sites: SELECT_KEY_CALL_SITES,
        reserve_stops_va: RESERVE_STOPS_VA,
        reserve_stops_call_sites: RESERVE_STOPS_CALL_SITES,
        scan_stop_va: SCAN_STOP_VA,
        scan_stop_call_sites: SCAN_STOP_CALL_SITES,
        reserve_arg_offset: 0x74,
        stop_entry_wp_offset: 4,
        sim_waypoints_offset: 0x2dc,
        sim_game_minutes_offset: 0x17a0,
        waypoint_stride: 32,
        waypoint_unit_offset: 4,
        waypoint_capacity_offset: 0xc,
        vehicle_occupancy_offset: 0x64,
        occupancy_buckets_offset: 4,
        occupancy_bucket_count_offset: 8,
        occupancy_node_key_offset: 0,
        occupancy_node_value_offset: 4,
        occupancy_node_next_offset: 0x14,
        occupancy_reserved_offset: 4,
        sim_units_offset: 0x554,
        unit_stride: 0x380,
        unit_active_offset: 0x64,
        unit_waypoints_offset: 0x36c,
        trans_handler_offset: 4,
        trans_cargo_map_offset: 0x1c,
        resource_entry_stride: 12,
        resource_entry_amount_offset: 4,
        content_mid_vec_offset: 0x90,
        agent_map_buckets_offset: 0x1d4,
        agent_map_bucket_count_offset: 0x1d8,
        agent_node_value_offset: 4,
        agent_node_next_offset: 0x1dc,
        agent_vtable: 0x00d2_6b20,
        pick_next_stop_va: PICK_NEXT_STOP_VA,
        vehicle_handler_offset: 0x30,
        rec92_owner_offset: 0x0c,
        rec92_vec_offset: 0x14,
        rec92_stride: 0x5c,
        rec92_pool_key_offset: 0x30,
        trans_source_unit_offset: 0x08,
        trans_dest_unit_offset: 0x10,
        trans_def_handle_offset: 0x18,
        trans_created_tick_offset: TRANS_CREATED_TICK_OFFSET,
        agent_waypoint_queue_offset: 0xcc,
        pick_next_va: PICK_NEXT_VA,
        fill_slot_va: FILL_SLOT_VA,
        fill_slot_pick_next_sites: FILL_SLOT_PICK_NEXT_SITES,
        fill_slot_frame_agent_offset: 0x44,
        fill_slot_frame_idx_offset: 0x58,
        fill_slot_frame_pool_offset: 0x5c,
        fill_slot_frame_req_offset: 0x60,
        waypoint_pool_key_offset: 0,
        waypoint_max_capacity_offset: 0x10,
        sim_units_end_offset: 0x558,
        unit_resource_map_offset: 0x210,
        resource_entry_capacity_offset: 8,
        unit_waypoint_entry_stride: 8,
        vehicle_pool_keymap_offset: 0x120,
        vehicle_pool_deque_iter_offset: 0x1f8,
        pool_stride: 0x108,
        pools_per_block: 4,
        pool_free_capacity_offset: 0x30,
        pool_stop_lists_offset: 0xac,
        pool_stop_list_end_stride: 0x10,
        stop_link_record_stride: 20,
        stop_entry_stride: 8,
        rec92_keys_vec_offset: 0xc,
        pool_vtable: 0x00d2_6b3c,
        agent_path_key_offset: 0x9c,
        status: ProfileStatus::Verified,
    };
}

/// One supported game build.
#[derive(Clone, Copy, Debug)]
pub struct BuildProfile {
    /// Profile name, e.g. `ea-app-10.3.6.0-cl997255`.
    pub name: &'static str,
    /// SHA-256 of the on-disk `SimCity.exe` (lower-case hex).
    pub sha256: &'static str,
    /// Completeness.
    pub status: ProfileStatus,
    /// PE identity (`None` while incomplete).
    pub pe: Option<PeIdentity>,
    /// RTTI class anchors.
    pub classes: &'static [ClassAnchor],
    /// Code signature anchors.
    pub code: &'static [CodeAnchor],
    /// `cTransportVehicle` per-tick `DtUpdate` (`void __thiscall(this, f32)`).
    pub vehicle_dt_update: Option<VtableHookTarget>,
    /// Handler ID of the car transport instance (OpenSCP `cartraffic`).
    pub car_handler_id: u32,
    /// `cTransportVehicle` layout.
    pub transport: TransportLayout,
    /// Road graph layout.
    pub graph: GraphLayout,
    /// Per-intersection signal layout (`geom = [cTransportVehicle + 0xdc]`).
    pub signals: SignalLayout,
    /// Phase 2b bus dispatch & waypoint queue layout (§14).
    pub bus: BusLayout,
    /// Phase 3a path-pool `LpaSlot` vector layout (§10, §12).
    pub pools: PathPoolLayout,
    /// Optional slot-63 penalty-writer replacement hook (§24.1). Never part
    /// of [`resolve`]: an unverified or mismatching slot only disables the
    /// opt-in hook, never the runtime.
    pub penalty_writer: Option<PenaltyWriterLayout>,
    /// Optional v4.2a link-entry hysteresis hook (§28.4). Never part of
    /// [`resolve`]'s hook targets: [`resolve_hyst`] verifies it separately and
    /// a failure only disables the opt-in hook.
    pub hyst: Option<HystLayout>,
    /// Optional v4.2b `lane_opt` (§27.3 / §28.5). Never part of
    /// [`resolve`]: [`resolve_lane_opt`] verifies it separately and a
    /// failure only disables `lane_opt`.
    pub lane_opt: Option<LaneOptLayout>,
    /// Optional Ultra-Cheetah (`SC13_SPEED_MULT`). Never part of
    /// [`resolve`]: [`resolve_speed_mod`] verifies it separately and a
    /// failure only disables the speed mod.
    pub speed_mod: Option<SpeedModLayout>,
    /// Optional Phase 3c persistent OD binding (§29.3). Never part of
    /// [`resolve`]: [`resolve_od_persist`] verifies it separately and a
    /// failure only disables OD persistence.
    pub od_persist: Option<OdPersistLayout>,
    /// Optional §36.10 car step split (`SC13_CAR_STEP_SPLIT` /
    /// `SC13_CAR_STEP_MAX`). Never part of [`resolve`]:
    /// [`resolve_car_step`] verifies it separately and a failure only
    /// disables the car step hook.
    pub car_step: Option<CarStepLayout>,
    /// §36.19 memo entries (agent lookup, curve table). `None` = the build
    /// cannot run the memos.
    pub fast_step: Option<FastStepLayout>,
}

/// EA app `SimCity.exe` 10.3.6.0, changelist 997255.
///
/// Anchors were taken from the decrypted in-memory image (`.text` is
/// encrypted on disk) and cross-checked against `out/rtti-index-10.3.6.0.json`
/// and live Frida probes (Phase 1 §5, §10, §12).
pub const EA_APP_10_3_6_0: BuildProfile = BuildProfile {
    name: "ea-app-10.3.6.0-cl997255",
    sha256: "4e5f136a7bf58a52c4b97ed9c9a615a118d4a696e13aa8caa6a0a51fd4516d35",
    status: ProfileStatus::Verified,
    pe: Some(PeIdentity {
        image_base: 0x0040_0000,
        time_date_stamp: 0x69eb_fe4d,
        size_of_image: 0x00c6_e000,
        require_laa: true,
    }),
    classes: &[
        ClassAnchor {
            mangled: ".?AVcTransportVehicle@SC@@",
            vtable: 0x00d2_6b84,
            this_offset: 0,
            // Slot 8: DtUpdate / lazy graph sync (shared with Pedestrian,
            // Traffic, but this vtable is Vehicle-only).
            slots: &[(8, 0x0083_e5a0)],
        },
        ClassAnchor {
            mangled: ".?AVcVehiclePathPool@SC@@",
            vtable: 0x00d2_6b3c,
            this_offset: 0,
            // Slot 4: LPA* Propagate (shared base), slot 6: DirDecide.
            slots: &[(4, 0x00c2_c440), (6, 0x0089_ee20)],
        },
    ],
    code: &[
        CodeAnchor {
            name: "cTransportVehicle::DtUpdate prologue",
            va: 0x0083_e5a0,
            signature: "56 8B F1 8B 8E DC 00 00 00 80 B9 5C 01 00 00 00 74 05 E8 ?? ?? ?? ?? 53 8B 5E 58 2B 5E 54",
        },
        CodeAnchor {
            // DtUpdate calls vfunc +0x94 (slot 37, the per-vehicle step that
            // rewrites +0x84/+0x94) then +0x9c, and returns: our work runs
            // after the original so it survives until the next step. Also
            // pins the hook ABI: `pop esi; ret 4` = __thiscall with exactly
            // one 4-byte stack argument (f32 dt).
            name: "cTransportVehicle::DtUpdate calls slot 37 then 39",
            va: 0x0083_e659,
            signature: "D9 44 24 08 8B 06 8B 90 94 00 00 00 51 8B CE D9 1C 24 FF D2 8B 06 8B 90 9C 00 00 00 8B CE FF D2 5E C2 04 00",
        },
        CodeAnchor {
            // `[this+0x30]` is the handler ID (cartraffic / drone check in
            // vtable slot 3, 0x733460).
            name: "cTransportVehicle handler ID at +0x30",
            va: 0x0073_34c3,
            signature: "8B 46 30 3D 8C DF AB 54 74 16 3D D0 7B D3 CA 74 0F",
        },
        CodeAnchor {
            name: "cVehiclePathPool::UpdateVertex prologue",
            va: 0x0089_f020,
            signature: "83 EC 24 8B 54 24 30 F3 0F 10 0D ?? ?? ?? ?? 53 55 8B 6C 24 34 56 8B F1",
        },
        CodeAnchor {
            // extra = *[pool + 8 + dir*4]; cost = extra[link] + graph+0x90[link] + g
            // — the exact read our BPR writer feeds.
            name: "cVehiclePathPool::UpdateVertex extra-cost read",
            va: 0x0089_f1c3,
            signature: "8B 44 86 08 8B 08 8B 93 90 00 00 00 F3 0F 10 04 B9 F3 0F 58 04 BA F3 0F 58 C1",
        },
        CodeAnchor {
            name: "cVehiclePathPool::DirDecide prologue",
            va: 0x0089_ee20,
            signature: "8B 91 EC 00 00 00 8B 44 24 04 80 7C 42 01 00 74 09 8B 81 00 01 00 00 C2",
        },
        CodeAnchor {
            // Per-intersection actuated traffic-signal controller (Phase 1 §15).
            name: "SignalController::DtUpdate prologue",
            va: 0x006c_65b0,
            signature: "83 EC 08 53 55 56 8B E9 83 CE FF E8 ?? ?? ?? ?? 0F 57 C9 F3 0F 10 54 24",
        },
        CodeAnchor {
            // SignalGroup layout anchor: lea eax,[rec+0xa4] (= timer), cmp [eax-0x10],-1 (= link0).
            name: "SignalController::DtUpdate group layout",
            va: 0x006c_6690,
            signature: "8D 82 A4 00 00 00 83 78 F0 FF 0F 84",
        },
        CodeAnchor {
            // Vehicle signal gating: MustStop(geom, nodeId, link).
            name: "SignalController::MustStop prologue",
            va: 0x006c_74a0,
            signature: "51 53 55 56 8B F1 8D 44 24 14 50 8D 4C 24 10 51 8D 4E 24 32 DB E8",
        },
        CodeAnchor {
            // Directional next half-edge choice: NextHop(pool, link, dir), ret 8.
            name: "cPathPool::NextHop prologue",
            va: 0x00c2_c7a0,
            signature: "83 EC 28 8B 44 24 2C 8D 14 C5 00 00 00 00 2B D0 8B 44 24 30 56 83 F0 01",
        },
        CodeAnchor {
            // §28.1 [V]: link entry (`ret 0x18`), owner of call site 0x72e670.
            name: "cTransportVehicle::EnterLink prologue",
            va: ENTER_LINK_VA,
            signature: ENTER_LINK_PROLOGUE,
        },
        CodeAnchor {
            // §28.1 [V]: shift path[] by one and refill the tail (`ret 0x10`).
            name: "cTransportVehicle::ShiftRefill prologue",
            va: SHIFT_REFILL_VA,
            signature: SHIFT_REFILL_PROLOGUE,
        },
        CodeAnchor {
            // §27.3 / §28.3 [V]: path[0] = key, FillSlot 1..11 (`ret 0x18`).
            name: "cTransportVehicle::FullReplan prologue",
            va: FULL_REPLAN_VA,
            signature: FULL_REPLAN_PROLOGUE,
        },
        CodeAnchor {
            // §28.4 [V]: `call ShiftRefill` in EnterLink; rel32 pinned.
            name: "EnterLink ShiftRefill callsite",
            va: CALL_SITE_ENTER_LINK,
            signature: CALL_SITE_ENTER_LINK_BYTES,
        },
        CodeAnchor {
            // §28.4 [V]: `call ShiftRefill` in AdvanceAlongPath; rel32 pinned.
            name: "AdvanceAlongPath ShiftRefill callsite",
            va: CALL_SITE_OVERSHOOT,
            signature: CALL_SITE_OVERSHOOT_BYTES,
        },
    ],
    vehicle_dt_update: Some(VtableHookTarget { class: 0, slot: 8 }),
    car_handler_id: 0x54AB_DF8C,
    transport: TransportLayout {
        handler_id: 0x30,
        extra_cost: [0x84, 0x94],
        graph_ptr: 0xa4,
        link_loads: 0x110,
        synced_revision: 0xd8,
        geom_ptr: 0xdc,
    },
    graph: GraphLayout {
        nodes: 0x20,
        links: 0x7c,
        lengths: 0x90,
        segment_flags: 0xc0,
        segments: 0xd0,
    },
    signals: SignalLayout::EA_10_3_6_0,
    bus: BusLayout::EA_10_3_6_0,
    pools: PathPoolLayout::EA_10_3_6_0,
    penalty_writer: Some(PenaltyWriterLayout {
        class: 0,
        penalty_writer_slot: PENALTY_WRITER_SLOT,
        penalty_writer_va: PENALTY_WRITER_VA,
        penalty_writer_slot_va: PENALTY_WRITER_SLOT_VA,
        // [V] §25: `void __thiscall(this)`, plain `ret` (pops 0) at 0x721457.
        stack_arg_bytes: Some(0),
        prologue_signature: PENALTY_WRITER_PROLOGUE,
        notify_vec_0_offset: NOTIFY_VEC_0_OFFSET,
        notify_vec_1_offset: NOTIFY_VEC_1_OFFSET,
        // [V] §25: `{f32 ratio; i32 stamp; u8 changed; u8 pad[3]}`.
        notify_record_stride: 12,
        notify_ratio_offset: 0x00,
        notify_stamp_offset: 0x04,
        notify_changed_offset: 0x08,
        notify_cursor_offset: NOTIFY_CURSOR_OFFSET,
        status: ProfileStatus::Verified,
    }),
    hyst: Some(HystLayout::EA_10_3_6_0),
    lane_opt: Some(LaneOptLayout::EA_10_3_6_0),
    speed_mod: Some(SpeedModLayout::EA_10_3_6_0),
    od_persist: Some(OdPersistLayout::EA_10_3_6_0),
    car_step: Some(CarStepLayout::EA_10_3_6_0),
    fast_step: Some(FastStepLayout::EA_10_3_6_0),
};

/// OpenSCP RE baseline retail build (`2b0aff52…`).
///
/// Only bare VAs from OpenSCP's docs are known (e.g. LazySync `0x83b530`,
/// DirDecide `0x896240`). Without a decrypted-image capture there are no
/// RTTI/vtable or signature anchors, so this profile never resolves.
pub const OPENSCP_RETAIL_2B0AFF52: BuildProfile = BuildProfile {
    name: "openscp-retail-2b0aff52",
    sha256: "2b0aff527baa3aa536aca6c68332c208d1dbd904695f0f985d17d56b128d48ab",
    status: ProfileStatus::Incomplete(
        "PE identity, vtables and code signatures not yet captured on this build",
    ),
    pe: None,
    classes: &[],
    code: &[],
    vehicle_dt_update: None,
    car_handler_id: 0x54AB_DF8C,
    // Assumed identical to 10.3.6.0 until verified (same engine, shifted code).
    transport: EA_APP_10_3_6_0.transport,
    graph: EA_APP_10_3_6_0.graph,
    signals: EA_APP_10_3_6_0.signals,
    bus: EA_APP_10_3_6_0.bus,
    pools: EA_APP_10_3_6_0.pools,
    penalty_writer: None,
    hyst: None,
    lane_opt: None,
    speed_mod: None,
    od_persist: None,
    car_step: None,
    fast_step: None,
};

/// All known builds, most likely first.
pub const PROFILES: &[BuildProfile] = &[EA_APP_10_3_6_0, OPENSCP_RETAIL_2B0AFF52];

/// A profile whose every anchor verified against live memory.
#[derive(Clone, Copy, Debug)]
pub struct ResolvedProfile {
    /// The verified profile.
    pub profile: &'static BuildProfile,
    /// VA of the vtable slot to patch for `cTransportVehicle::DtUpdate`.
    pub dt_update_slot_addr: u32,
    /// Original function in that slot.
    pub dt_update_original: u32,
    /// `cTransportVehicle` vtable VA (to validate `this`).
    pub vehicle_vtable: u32,
}

/// Why a profile did not resolve.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResolveError {
    /// The profile is not fully captured.
    Incomplete(&'static str),
    /// Memory at `addr` could not be read.
    Unreadable(u32),
    /// Not an `i386` PE image at the image base.
    NotPe,
    /// A PE identity field differs.
    PeMismatch {
        /// Field name.
        field: &'static str,
        /// Expected value.
        expected: u32,
        /// Found value.
        found: u32,
    },
    /// The image is not large-address-aware.
    LaaMissing,
    /// RTTI of a class anchor does not match.
    Rtti(&'static str),
    /// A vtable slot holds an unexpected function.
    Slot {
        /// Class mangled name.
        class: &'static str,
        /// Slot index.
        slot: u32,
        /// Expected function VA.
        expected: u32,
        /// Found value.
        found: u32,
    },
    /// A code signature does not match.
    Signature(&'static str),
    /// A signature pattern in the profile is malformed (profile bug).
    BadPattern(&'static str),
    /// The profile has no hook target for the vehicle tick.
    NoHookTarget,
    /// No profile's PE identity matched the running image.
    UnknownBuild,
    /// On-disk SHA-256 differs from the profile.
    FileHash,
}

impl fmt::Display for ResolveError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Incomplete(why) => write!(f, "profile incomplete: {why}"),
            Self::Unreadable(a) => write!(f, "unreadable memory at {a:#x}"),
            Self::NotPe => f.write_str("no i386 PE image at the image base"),
            Self::PeMismatch {
                field,
                expected,
                found,
            } => write!(f, "PE {field}: expected {expected:#x}, found {found:#x}"),
            Self::LaaMissing => f.write_str("image is not large-address-aware"),
            Self::Rtti(c) => write!(f, "RTTI mismatch for {c}"),
            Self::Slot {
                class,
                slot,
                expected,
                found,
            } => write!(
                f,
                "{class} vtable slot {slot}: expected {expected:#x}, found {found:#x}"
            ),
            Self::Signature(n) => write!(f, "signature mismatch: {n}"),
            Self::BadPattern(n) => write!(f, "malformed signature pattern: {n}"),
            Self::NoHookTarget => f.write_str("profile has no vehicle tick hook target"),
            Self::UnknownBuild => f.write_str("no known build profile matches"),
            Self::FileHash => f.write_str("on-disk SHA-256 does not match the profile"),
        }
    }
}

impl std::error::Error for ResolveError {}

/// Maximum signature length in bytes.
pub const MAX_SIGNATURE: usize = 64;

/// Parses a `"8B 44 ?? 08"` pattern into `(bytes, mask)`; `mask[i] == false`
/// is a wildcard. Returns the pattern length, or `None` if malformed.
#[must_use]
pub fn parse_signature(
    pattern: &str,
    bytes: &mut [u8; MAX_SIGNATURE],
    mask: &mut [bool; MAX_SIGNATURE],
) -> Option<usize> {
    let mut n = 0;
    for tok in pattern.split_ascii_whitespace() {
        let (b, m) = if tok == "??" {
            (0, false)
        } else if tok.len() == 2 {
            (u8::from_str_radix(tok, 16).ok()?, true)
        } else {
            return None;
        };
        *bytes.get_mut(n)? = b;
        *mask.get_mut(n)? = m;
        n += 1;
    }
    (n > 0).then_some(n)
}

/// Checks one code anchor against memory.
///
/// # Errors
/// [`ResolveError::BadPattern`], [`ResolveError::Unreadable`] or
/// [`ResolveError::Signature`].
pub fn verify_code(mem: &impl EngineMemory, anchor: &CodeAnchor) -> Result<(), ResolveError> {
    let mut want = [0u8; MAX_SIGNATURE];
    let mut mask = [false; MAX_SIGNATURE];
    let n = parse_signature(anchor.signature, &mut want, &mut mask)
        .ok_or(ResolveError::BadPattern(anchor.name))?;
    let mut got = [0u8; MAX_SIGNATURE];
    let buf = got
        .get_mut(..n)
        .ok_or(ResolveError::BadPattern(anchor.name))?;
    if !mem.read_bytes(anchor.va, buf) {
        return Err(ResolveError::Unreadable(anchor.va));
    }
    let ok = buf
        .iter()
        .zip(want.iter().zip(mask.iter()))
        .all(|(g, (w, m))| !m || g == w);
    if ok {
        Ok(())
    } else {
        Err(ResolveError::Signature(anchor.name))
    }
}

fn read_u32(mem: &impl EngineMemory, addr: u32) -> Result<u32, ResolveError> {
    mem.read_pod::<u32>(addr)
        .ok_or(ResolveError::Unreadable(addr))
}

fn read_u16(mem: &impl EngineMemory, addr: u32) -> Result<u16, ResolveError> {
    mem.read_pod::<u16>(addr)
        .ok_or(ResolveError::Unreadable(addr))
}

/// Reads the PE identity of the image at `image_base`.
///
/// # Errors
/// [`ResolveError::NotPe`] or [`ResolveError::Unreadable`].
pub fn read_pe_identity(
    mem: &impl EngineMemory,
    image_base: u32,
) -> Result<(PeIdentity, u16), ResolveError> {
    if read_u16(mem, image_base)? != 0x5a4d {
        return Err(ResolveError::NotPe);
    }
    let lfanew = read_u32(mem, image_base.wrapping_add(0x3c))?;
    if lfanew > 0x1000 {
        return Err(ResolveError::NotPe);
    }
    let pe = image_base.wrapping_add(lfanew);
    if read_u32(mem, pe)? != 0x0000_4550 {
        return Err(ResolveError::NotPe);
    }
    if read_u16(mem, pe + 4)? != IMAGE_FILE_MACHINE_I386 {
        return Err(ResolveError::NotPe);
    }
    let time_date_stamp = read_u32(mem, pe + 8)?;
    let characteristics = read_u16(mem, pe + 0x16)?;
    // IMAGE_OPTIONAL_HEADER32 starts at pe + 0x18; magic 0x10b.
    if read_u16(mem, pe + 0x18)? != 0x010b {
        return Err(ResolveError::NotPe);
    }
    let image_base_hdr = read_u32(mem, pe + 0x34)?;
    let size_of_image = read_u32(mem, pe + 0x50)?;
    Ok((
        PeIdentity {
            image_base: image_base_hdr,
            time_date_stamp,
            size_of_image,
            require_laa: characteristics & IMAGE_FILE_LARGE_ADDRESS_AWARE != 0,
        },
        characteristics,
    ))
}

fn check_pe(mem: &impl EngineMemory, want: &PeIdentity) -> Result<(), ResolveError> {
    let (got, characteristics) = read_pe_identity(mem, want.image_base)?;
    for (field, expected, found) in [
        ("ImageBase", want.image_base, got.image_base),
        ("TimeDateStamp", want.time_date_stamp, got.time_date_stamp),
        ("SizeOfImage", want.size_of_image, got.size_of_image),
    ] {
        if expected != found {
            return Err(ResolveError::PeMismatch {
                field,
                expected,
                found,
            });
        }
    }
    if want.require_laa && characteristics & IMAGE_FILE_LARGE_ADDRESS_AWARE == 0 {
        return Err(ResolveError::LaaMissing);
    }
    Ok(())
}

/// Verifies one RTTI class anchor (COL, type name, slots).
///
/// # Errors
/// [`ResolveError::Rtti`], [`ResolveError::Slot`] or
/// [`ResolveError::Unreadable`].
pub fn verify_class(mem: &impl EngineMemory, class: &ClassAnchor) -> Result<(), ResolveError> {
    let col = read_u32(mem, class.vtable.wrapping_sub(4))?;
    // x86 RTTICompleteObjectLocator: {signature, offset, cdOffset, pTypeDescriptor, pClassDescriptor}.
    let signature = read_u32(mem, col)?;
    let offset = read_u32(mem, col.wrapping_add(4))?;
    let type_desc = read_u32(mem, col.wrapping_add(12))?;
    if signature != 0 || offset != class.this_offset {
        return Err(ResolveError::Rtti(class.mangled));
    }
    // TypeDescriptor: {pVFTable, spare, char name[]}; compare name + NUL.
    let name = class.mangled.as_bytes();
    let mut buf = [0u8; 128];
    let Some(dst) = buf.get_mut(..=name.len()) else {
        return Err(ResolveError::Rtti(class.mangled));
    };
    if !mem.read_bytes(type_desc.wrapping_add(8), dst) {
        return Err(ResolveError::Unreadable(type_desc.wrapping_add(8)));
    }
    if dst.get(..name.len()) != Some(name) || dst.last() != Some(&0) {
        return Err(ResolveError::Rtti(class.mangled));
    }
    for &(slot, expected) in class.slots {
        let found = read_u32(mem, class.vtable.wrapping_add(slot.wrapping_mul(4)))?;
        if found != expected {
            return Err(ResolveError::Slot {
                class: class.mangled,
                slot,
                expected,
                found,
            });
        }
    }
    Ok(())
}

/// Verifies every anchor of `profile` against `mem`.
///
/// # Errors
/// The first failing check (fail closed).
pub fn resolve(
    profile: &'static BuildProfile,
    mem: &impl EngineMemory,
) -> Result<ResolvedProfile, ResolveError> {
    if let ProfileStatus::Incomplete(why) = profile.status {
        return Err(ResolveError::Incomplete(why));
    }
    let pe = profile
        .pe
        .ok_or(ResolveError::Incomplete("no PE identity"))?;
    check_pe(mem, &pe)?;
    for class in profile.classes {
        verify_class(mem, class)?;
    }
    for anchor in profile.code {
        verify_code(mem, anchor)?;
    }
    let target = profile
        .vehicle_dt_update
        .ok_or(ResolveError::NoHookTarget)?;
    let class = profile
        .classes
        .get(target.class)
        .ok_or(ResolveError::NoHookTarget)?;
    let original = class
        .slots
        .iter()
        .find(|(s, _)| *s == target.slot)
        .map(|&(_, f)| f)
        .ok_or(ResolveError::NoHookTarget)?;
    Ok(ResolvedProfile {
        profile,
        dt_update_slot_addr: class.vtable.wrapping_add(target.slot.wrapping_mul(4)),
        dt_update_original: original,
        vehicle_vtable: class.vtable,
    })
}

/// A verified slot-63 penalty-writer hook target.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResolvedPenaltyWriter {
    /// VA of the vtable slot to patch.
    pub slot_addr: u32,
    /// Original function in that slot (`0x7210B0`).
    pub original: u32,
    /// Stack argument bytes of the original (`0` on 10.3.6.0, §25).
    pub stack_arg_bytes: u32,
    /// The layout (notify records).
    pub layout: PenaltyWriterLayout,
}

/// Verifies the optional slot-63 penalty-writer target of an already
/// resolved `profile` against live memory: status, hook ABI, record layout,
/// slot address arithmetic, the live slot value and the original's prologue
/// bytes (a foreign vtable or inline patch fails closed).
///
/// # Errors
/// [`ResolveError::NoHookTarget`] (no layout), [`ResolveError::Incomplete`]
/// (not verified / unknown `ret N`), [`ResolveError::BadPattern`] (record
/// layout or prologue pattern), [`ResolveError::Slot`],
/// [`ResolveError::Signature`] or [`ResolveError::Unreadable`].
pub fn resolve_penalty_writer(
    profile: &BuildProfile,
    mem: &impl EngineMemory,
) -> Result<ResolvedPenaltyWriter, ResolveError> {
    let pw = profile.penalty_writer.ok_or(ResolveError::NoHookTarget)?;
    if let ProfileStatus::Incomplete(why) = pw.status {
        return Err(ResolveError::Incomplete(why));
    }
    let stack_arg_bytes = match pw.stack_arg_bytes {
        Some(n @ (0 | 4)) => n,
        _ => return Err(ResolveError::Incomplete("slot 63 hook ABI unknown")),
    };
    if !pw.notify_record_layout_ok() {
        return Err(ResolveError::BadPattern("notify record layout"));
    }
    let class = profile
        .classes
        .get(pw.class)
        .ok_or(ResolveError::NoHookTarget)?;
    let slot_addr = class
        .vtable
        .wrapping_add(pw.penalty_writer_slot.wrapping_mul(4));
    if slot_addr != pw.penalty_writer_slot_va {
        return Err(ResolveError::Slot {
            class: class.mangled,
            slot: pw.penalty_writer_slot,
            expected: pw.penalty_writer_slot_va,
            found: slot_addr,
        });
    }
    let found = read_u32(mem, slot_addr)?;
    if found != pw.penalty_writer_va {
        return Err(ResolveError::Slot {
            class: class.mangled,
            slot: pw.penalty_writer_slot,
            expected: pw.penalty_writer_va,
            found,
        });
    }
    verify_code(mem, &pw.prologue_anchor())?;
    Ok(ResolvedPenaltyWriter {
        slot_addr,
        original: found,
        stack_arg_bytes,
        layout: pw,
    })
}

/// A verified link-entry hysteresis hook target (§28.4).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResolvedHyst {
    /// The layout.
    pub layout: HystLayout,
    /// `E8` call sites to patch, in install order.
    pub call_sites: [u32; 2],
    /// Their verified original target (`ShiftRefill`).
    pub original: u32,
    /// `cTransportVehicle` vtable (pool getter slot verified in it).
    pub vehicle_vtable: u32,
}

/// The v4.2a hysteresis **layout** verified without its two patchable
/// `ShiftRefill` `E8` call sites (see [`resolve_hyst_layout`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResolvedHystLayout {
    /// The layout.
    pub layout: HystLayout,
    /// `cTransportVehicle` vtable (pool getter slot verified in it).
    pub vehicle_vtable: u32,
}

/// Verifies the v4.2a hysteresis **layout** of an already resolved
/// `profile` against live memory: status, the `EnterLink` / `ShiftRefill` /
/// `FullReplan` prologues, the pool getter in `cTransportVehicle` vtable
/// `+0xf4` and the candidate lister in the `cVehiclePathPool` vtable `+0x1c`.
///
/// Unlike [`resolve_hyst`] it does **not** check the `E8` bytes at
/// [`HystLayout::call_site_enter_link`] / [`HystLayout::call_site_overshoot`]:
/// readers of the pool / agent layout (§34.4 `PickNext` steering,
/// [`resolve_od_steering`]) must still verify after the v4.2a hooks patched
/// those two call sites (`0x72e670` / `0x72ae32`).
///
/// # Errors
/// [`ResolveError::NoHookTarget`], [`ResolveError::Incomplete`],
/// [`ResolveError::Signature`], [`ResolveError::Slot`] or
/// [`ResolveError::Unreadable`].
pub fn resolve_hyst_layout(
    profile: &BuildProfile,
    mem: &impl EngineMemory,
) -> Result<ResolvedHystLayout, ResolveError> {
    let h = profile.hyst.ok_or(ResolveError::NoHookTarget)?;
    if let ProfileStatus::Incomplete(why) = h.status {
        return Err(ResolveError::Incomplete(why));
    }
    for anchor in [
        CodeAnchor {
            name: "cTransportVehicle::EnterLink prologue",
            va: h.enter_link_va,
            signature: ENTER_LINK_PROLOGUE,
        },
        CodeAnchor {
            name: "cTransportVehicle::ShiftRefill prologue",
            va: h.shift_refill_va,
            signature: SHIFT_REFILL_PROLOGUE,
        },
        CodeAnchor {
            name: "cTransportVehicle::FullReplan prologue",
            va: h.full_replan_va,
            signature: FULL_REPLAN_PROLOGUE,
        },
    ] {
        verify_code(mem, &anchor)?;
    }
    let vehicle = profile
        .classes
        .iter()
        .find(|c| c.mangled == ".?AVcTransportVehicle@SC@@")
        .ok_or(ResolveError::NoHookTarget)?;
    let pool = profile
        .classes
        .iter()
        .find(|c| c.mangled == ".?AVcVehiclePathPool@SC@@")
        .ok_or(ResolveError::NoHookTarget)?;
    if pool.vtable != h.pool_vtable {
        return Err(ResolveError::Incomplete(
            "pool vtable differs from class anchor",
        ));
    }
    for (class, off, want) in [
        (vehicle, h.get_pool_slot_offset, h.get_pool_va),
        (pool, h.pool_candidates_slot_offset, h.pool_candidates_va),
    ] {
        let found = read_u32(mem, class.vtable.wrapping_add(off))?;
        if found != want {
            return Err(ResolveError::Slot {
                class: class.mangled,
                slot: off / 4,
                expected: want,
                found,
            });
        }
    }
    Ok(ResolvedHystLayout {
        layout: h,
        vehicle_vtable: vehicle.vtable,
    })
}

/// Verifies the optional link-entry hysteresis hook of an already resolved
/// `profile` against live memory: [`resolve_hyst_layout`] (status, the
/// `EnterLink` / `ShiftRefill` / `FullReplan` prologues, the pool getter in
/// `cTransportVehicle` vtable `+0xf4` and the candidate lister in the
/// `cVehiclePathPool` vtable `+0x1c`) plus both `E8` call sites (opcode
/// **and** exact `rel32` → `ShiftRefill`), i.e. the pristine, unpatched
/// image.
///
/// # Errors
/// [`ResolveError::NoHookTarget`], [`ResolveError::Incomplete`],
/// [`ResolveError::Signature`], [`ResolveError::Slot`] or
/// [`ResolveError::Unreadable`] (fail closed: the hook is not installed).
pub fn resolve_hyst(
    profile: &BuildProfile,
    mem: &impl EngineMemory,
) -> Result<ResolvedHyst, ResolveError> {
    let ResolvedHystLayout {
        layout: h,
        vehicle_vtable,
    } = resolve_hyst_layout(profile, mem)?;
    for (name, site) in [
        ("EnterLink ShiftRefill callsite", h.call_site_enter_link),
        (
            "AdvanceAlongPath ShiftRefill callsite",
            h.call_site_overshoot,
        ),
    ] {
        let mut b = [0u8; 5];
        if !mem.read_bytes(site, &mut b) {
            return Err(ResolveError::Unreadable(site));
        }
        let [op, r0, r1, r2, r3] = b;
        if op != 0xE8 || u32::from_le_bytes([r0, r1, r2, r3]) != call_rel32(site, h.shift_refill_va)
        {
            return Err(ResolveError::Signature(name));
        }
    }
    Ok(ResolvedHyst {
        layout: h,
        call_sites: h.call_sites(),
        original: h.shift_refill_va,
        vehicle_vtable,
    })
}

/// Verifies the §30 stop-line timer nudge's assumptions about vanilla code
/// (soft anchor: a mismatch only disables the nudge, never the link-entry
/// hook). The nudge patches no code; it only relies on the integrator's
/// stuck block:
///
/// * `E8 rel32` at [`HystLayout::stuck_replan_call_va`] (`0x733ad1`) calls
///   `FullReplan` exactly;
/// * within 16 bytes of [`HystLayout::stuck_check_window_va`] (`0x733a65`)
///   there is `comiss xmm0, [esi + 0x180]` (the timer offset) followed within
///   0..=8 bytes (retail has the 4-byte `mov [esp+0x1c], ebp`, `89 6c 24 1c`,
///   between them) by a `jb rel8` whose target is the instruction right after
///   that call (`0x733ad6`): "timer > 0 → skip the re-plan".
///
/// # Errors
/// [`ResolveError::NoHookTarget`], [`ResolveError::Incomplete`],
/// [`ResolveError::Signature`] or [`ResolveError::Unreadable`].
pub fn resolve_stopline(
    profile: &BuildProfile,
    mem: &impl EngineMemory,
) -> Result<HystLayout, ResolveError> {
    let h = profile.hyst.ok_or(ResolveError::NoHookTarget)?;
    if let ProfileStatus::Incomplete(why) = h.status {
        return Err(ResolveError::Incomplete(why));
    }
    let site = h.stuck_replan_call_va;
    let mut call = [0u8; 5];
    if !mem.read_bytes(site, &mut call) {
        return Err(ResolveError::Unreadable(site));
    }
    let [op, r0, r1, r2, r3] = call;
    if op != 0xE8 || u32::from_le_bytes([r0, r1, r2, r3]) != call_rel32(site, h.full_replan_va) {
        return Err(ResolveError::Signature("stuck block FullReplan callsite"));
    }
    let after_call = site.wrapping_add(5);
    // Window: up to 16 start offsets + 7-byte comiss + up to 8-byte gap + 2-byte jb.
    let mut win = [0u8; 16 + 7 + 8 + 2];
    if !mem.read_bytes(h.stuck_check_window_va, &mut win) {
        return Err(ResolveError::Unreadable(h.stuck_check_window_va));
    }
    let disp = h.agent_stuck_timer_offset.to_le_bytes();
    let found = (0..16usize).any(|o| {
        let Some(&[c0, c1, c2, d0, d1, d2, d3]) = win.get(o..o + 7) else {
            return false;
        };
        if [c0, c1, c2] != STUCK_CHECK_COMISS || [d0, d1, d2, d3] != disp {
            return false;
        }
        (0..=8usize).any(|gap| {
            let jb_off = o + 7 + gap;
            let Some(&[jb, rel]) = win.get(jb_off..jb_off + 2) else {
                return false;
            };
            let target = h
                .stuck_check_window_va
                .wrapping_add(jb_off as u32 + 2)
                .wrapping_add(i32::from(rel as i8) as u32);
            jb == STUCK_CHECK_JB && target == after_call
        })
    });
    if !found {
        return Err(ResolveError::Signature("stuck block timer test"));
    }
    Ok(h)
}

/// A verified `lane_opt` target (§27.3 / §28.5).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ResolvedLaneOpt {
    /// The layout.
    pub layout: LaneOptLayout,
    /// The 8 bytes the detour replaces (relocated into the trampoline).
    pub entry_stolen: [u8; 8],
    /// `cTransportVehicle` vtable (decisions only for this vtable).
    pub vehicle_vtable: u32,
}

/// Verifies the optional `lane_opt` patches of an already resolved
/// `profile` against live memory, **without** touching the hard anchors:
///
/// * part A: `F3 0F 10 05` at `0x731e78`, operand `== 0x00D22DD0`, `200.0f`
///   at `0xD22DD0` and `35.0f` at `0xD213C8` (the replacement target);
/// * part B: the 24-byte `0x720a60` prologue, and every gated call site
///   (`ret - 5`: 3 freeze points, the `EnterLink` commit, 4 box readers) is
///   an `E8 rel32` to `0x720a60`, so the return-address gates are exact.
///
/// # Errors
/// [`ResolveError::NoHookTarget`], [`ResolveError::Incomplete`],
/// [`ResolveError::Signature`] or [`ResolveError::Unreadable`] (fail closed:
/// `lane_opt` stays off, the rest of the runtime is unaffected).
pub fn resolve_lane_opt(
    profile: &BuildProfile,
    mem: &impl EngineMemory,
) -> Result<ResolvedLaneOpt, ResolveError> {
    let l = profile.lane_opt.ok_or(ResolveError::NoHookTarget)?;
    if let ProfileStatus::Incomplete(why) = l.status {
        return Err(ResolveError::Incomplete(why));
    }
    // Part A.
    let mut insn = [0u8; 8];
    if !mem.read_bytes(l.veto_insn_va, &mut insn) {
        return Err(ResolveError::Unreadable(l.veto_insn_va));
    }
    let [p0, p1, p2, p3, o0, o1, o2, o3] = insn;
    if [p0, p1, p2, p3] != LANE_VETO_PREFIX
        || l.veto_insn_va.wrapping_add(4) != l.veto_operand_va
        || !l.veto_operand_va.is_multiple_of(4)
        || u32::from_le_bytes([o0, o1, o2, o3]) != l.veto_original_operand
    {
        return Err(ResolveError::Signature("lane-change veto movss operand"));
    }
    if read_u32(mem, l.veto_original_operand)? != l.veto_original_bits {
        return Err(ResolveError::Signature("lane-change veto 200.0f constant"));
    }
    if read_u32(mem, l.veto_replacement_operand)? != l.veto_replacement_bits {
        return Err(ResolveError::Signature("lane-change veto 35.0f constant"));
    }
    // Part B.
    if !l.entry_lane_va.is_multiple_of(8) {
        return Err(ResolveError::BadPattern(
            "entry-lane function not 8-aligned",
        ));
    }
    verify_code(
        mem,
        &CodeAnchor {
            name: "entry-lane function prologue",
            va: l.entry_lane_va,
            signature: ENTRY_LANE_PROLOGUE,
        },
    )?;
    for site in l.gated_call_sites() {
        let mut b = [0u8; 5];
        if !mem.read_bytes(site, &mut b) {
            return Err(ResolveError::Unreadable(site));
        }
        let [op, r0, r1, r2, r3] = b;
        if op != 0xE8 || u32::from_le_bytes([r0, r1, r2, r3]) != call_rel32(site, l.entry_lane_va) {
            return Err(ResolveError::Signature("entry-lane gated call site"));
        }
    }
    let mut stolen = [0u8; 8];
    if !mem.read_bytes(l.entry_lane_va, &mut stolen) {
        return Err(ResolveError::Unreadable(l.entry_lane_va));
    }
    let vehicle = profile
        .classes
        .iter()
        .find(|c| c.mangled == ".?AVcTransportVehicle@SC@@")
        .ok_or(ResolveError::NoHookTarget)?;
    Ok(ResolvedLaneOpt {
        layout: l,
        entry_stolen: stolen,
        vehicle_vtable: vehicle.vtable,
    })
}

/// Verifies the optional Ultra-Cheetah patch sites of `profile` against
/// live memory, **without** touching any other anchor: the exact 19 clamp
/// bytes at `0x41b4c9`, the exact 8 Cheetah bytes at `0x76d697` (both
/// operands `== 0xCF850C`, i.e. unpatched), `2.0f` at `0xCF850C`, and the
/// `cTransportPipe` vtable slot 8 (`0xD27344`) holding exactly
/// `cTransportPipe::DtUpdate` (`0x7620a0`, i.e. not hooked by anyone) and
/// its three `push 0x64` budget immediates (`0x76211f`, `0x76217d`,
/// `0x7621b6`; §36.6 `[V]`, together with the PE identity they pin the
/// sub-step target).
///
/// # Errors
/// [`ResolveError::NoHookTarget`], [`ResolveError::Incomplete`],
/// [`ResolveError::Signature`] or [`ResolveError::Unreadable`] (fail closed:
/// the game keeps its retail 2.0x Cheetah, the rest of the runtime is
/// unaffected).
pub fn resolve_speed_mod(
    profile: &BuildProfile,
    mem: &impl EngineMemory,
) -> Result<SpeedModLayout, ResolveError> {
    let l = profile.speed_mod.ok_or(ResolveError::NoHookTarget)?;
    if let ProfileStatus::Incomplete(why) = l.status {
        return Err(ResolveError::Incomplete(why));
    }
    let two = l.two_f32_va.to_le_bytes();
    let mut clamp = [0u8; 19];
    if !mem.read_bytes(l.clamp_insn_va, &mut clamp) {
        return Err(ResolveError::Unreadable(l.clamp_insn_va));
    }
    let speed = l.app_speed_offset.to_le_bytes();
    if clamp != SPEED_CLAMP_BYTES
        || clamp.get(4..8) != Some(&two[..])
        || clamp.get(12..16) != Some(&speed[..])
    {
        return Err(ResolveError::Signature("sim-speed clamp movss/comiss"));
    }
    let mut cheetah = [0u8; 8];
    if !mem.read_bytes(l.cheetah_insn_va, &mut cheetah) {
        return Err(ResolveError::Unreadable(l.cheetah_insn_va));
    }
    if cheetah != SPEED_CHEETAH_BYTES || cheetah.get(4..8) != Some(&two[..]) {
        return Err(ResolveError::Signature("Cheetah button movss"));
    }
    if read_u32(mem, l.two_f32_va)? != l.two_f32_bits {
        return Err(ResolveError::Signature("Cheetah 2.0f constant"));
    }
    if !l.pipe_dt_update_vtable_slot.is_multiple_of(4)
        || read_u32(mem, l.pipe_dt_update_vtable_slot)? != l.pipe_dt_update_va
    {
        return Err(ResolveError::Signature(
            "cTransportPipe::DtUpdate vtable slot",
        ));
    }
    for va in l.pipe_budget_push_vas {
        let mut push = [0u8; 2];
        if !mem.read_bytes(va, &mut push) {
            return Err(ResolveError::Unreadable(va));
        }
        if push != PIPE_BUDGET_PUSH_BYTES {
            return Err(ResolveError::Signature(
                "cTransportPipe::DtUpdate push 0x64",
            ));
        }
    }
    expect_code(
        mem,
        l.pipe_dt_update_va,
        &PIPE_DT_UPDATE_PROLOGUE,
        "cTransportPipe::DtUpdate prologue",
    )?;
    resolve_pipe_rr(&l.pipe_rr, mem)?;
    Ok(l)
}

/// Verifies the §36.10 car step target of an already resolved `profile`:
/// slot 37 of the `cTransportVehicle` vtable holds `0x7368e0`, its leading
/// bytes, the `+0x29c` field in its prologue, the slot-63 call sequence,
/// the `0.1` ceiling load and both step constants, the sub-step call and
/// the sub-step's leading bytes ([`CAR_SUBSTEP_PROLOGUE`]). Read-only.
///
/// # Errors
/// [`ResolveError::NoHookTarget`], [`ResolveError::Incomplete`] (status, or
/// a sub-step prologue not yet captured), [`ResolveError::Slot`],
/// [`ResolveError::BadPattern`], [`ResolveError::Signature`] or
/// [`ResolveError::Unreadable`] (fail closed: slot 37 stays vanilla, the
/// rest of the runtime is unaffected).
pub fn resolve_car_step(
    profile: &BuildProfile,
    mem: &impl EngineMemory,
) -> Result<ResolvedCarStep, ResolveError> {
    let l = profile.car_step.ok_or(ResolveError::NoHookTarget)?;
    resolve_car_step_layout(profile, &l, mem)
}

/// [`resolve_car_step`] with an explicit layout (tests supply a captured
/// sub-step prologue).
///
/// # Errors
/// As [`resolve_car_step`].
pub fn resolve_car_step_layout(
    profile: &BuildProfile,
    l: &CarStepLayout,
    mem: &impl EngineMemory,
) -> Result<ResolvedCarStep, ResolveError> {
    if let ProfileStatus::Incomplete(why) = l.status {
        return Err(ResolveError::Incomplete(why));
    }
    if l.substep_prologue.trim().is_empty() {
        return Err(ResolveError::Incomplete(
            "car sub-step 0x736080 prologue not captured (CAR_SUBSTEP_PROLOGUE)",
        ));
    }
    let class = profile
        .classes
        .get(l.class)
        .ok_or(ResolveError::NoHookTarget)?;
    let slot_addr = class.vtable.wrapping_add(l.slot.wrapping_mul(4));
    if slot_addr != l.slot_va || !slot_addr.is_multiple_of(4) {
        return Err(ResolveError::Slot {
            class: class.mangled,
            slot: l.slot,
            expected: l.slot_va,
            found: slot_addr,
        });
    }
    let found = read_u32(mem, slot_addr)?;
    if found != l.car_step_va {
        return Err(ResolveError::Slot {
            class: class.mangled,
            slot: l.slot,
            expected: l.car_step_va,
            found,
        });
    }
    verify_code(
        mem,
        &CodeAnchor {
            name: "cTransportVehicle slot 37 car step prologue",
            va: l.car_step_va,
            signature: l.car_step_prologue,
        },
    )?;
    expect_code(
        mem,
        l.h_disp_va,
        &l.h_offset.to_le_bytes(),
        "car step h field +0x29c",
    )?;
    expect_code(
        mem,
        l.cost_call_va,
        &l.cost_call_bytes(),
        "car step slot-63 call",
    )?;
    if l.cost_slot_offset != PENALTY_WRITER_SLOT * 4 {
        return Err(ResolveError::BadPattern("car step slot-63 offset"));
    }
    expect_code(
        mem,
        l.max_load_va,
        &l.max_load_bytes(),
        "car step 0.1 ceiling load",
    )?;
    if read_u32(mem, l.max_step_va)? != l.max_step_bits {
        return Err(ResolveError::Signature("car step 0.1 ceiling constant"));
    }
    if read_u32(mem, l.min_step_va)? != l.min_step_bits {
        return Err(ResolveError::Signature("car step 2^-16 floor constant"));
    }
    expect_code(
        mem,
        l.substep_call_va,
        &l.substep_call_bytes(),
        "car step sub-step call",
    )?;
    verify_code(
        mem,
        &CodeAnchor {
            name: "car sub-step 0x736080 prologue",
            va: l.substep_va,
            signature: l.substep_prologue,
        },
    )?;
    Ok(ResolvedCarStep {
        layout: *l,
        slot_addr,
        original: found,
        vehicle_vtable: class.vtable,
        handler_offset: profile.transport.handler_id,
        car_handler: profile.car_handler_id,
    })
}

/// §36.17: the verified sub-step call sites of the requested groups.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResolvedSubstepSites {
    /// The table the rows came from (the layout's [`CarStepLayout::substep_sites`]).
    pub sites: &'static [SubstepSite],
    /// The groups whose rows verified (= the requested mask).
    pub groups: u32,
    /// `this + 0x2bc` (verified only when `groups` has `spawn`).
    pub spawn_wait_offset: u32,
    /// §36.33: the pre-pass links call of the horizon writer
    /// (`0x735ecc` → `0x72e2c0`), verified only when the request has
    /// [`PREPASS_LINKS_BIT`]; `(0, 0)` otherwise.
    pub prepass_links: (u32, u32),
    /// §36.36: the pre-pass boxes call of the horizon writer (`0x735e29`
    /// → `0x72e2c0`), verified only when the request has
    /// [`PREPASS_BOXES_BIT`]; `(0, 0)` otherwise.
    pub prepass_boxes: (u32, u32),
    /// §36.39: the pre-pass links call of the stop-line walk (`0x73602b`
    /// → `0x72fbc0`), verified only when the request has
    /// [`PREPASS_WALK_BIT`]; `(0, 0)` otherwise.
    pub prepass_walk: (u32, u32),
    /// §36.39: the pre-pass lane-pass call (`0x73604c` → `0x734b80`),
    /// verified only when the request has [`PREPASS_LANES_BIT`]; `(0, 0)`
    /// otherwise.
    pub prepass_lanes: (u32, u32),
    /// §36.40: H4 `0x7353f6` → `0x728e30`, verified only on
    /// [`SLEEP_FOLLOW_BIT`]; `(0, 0)` otherwise.
    pub sleep_follow: (u32, u32),
    /// §36.40: H3 `0x734c4a` → `0x728e30`, only on [`SLEEP_LANE_BIT`].
    pub sleep_lane: (u32, u32),
    /// §36.40: H1b `0x735ed6` → `0x72b690`, only on [`SLEEP_INTENTS_BIT`].
    pub sleep_intents: (u32, u32),
}

/// §36.33: a request bit (above the skip groups) for the pre-pass links
/// call of the horizon writer `0x72e2c0` at `0x735ecc` (the `all` reader's
/// links site, §36.23 / §36.28): `E8` with the displacement to `0x72e2c0`
/// and the callee's 16 verified first bytes.
pub const PREPASS_LINKS_BIT: u32 = 1 << 16;

/// §36.36: a request bit for the pre-pass boxes call of the horizon writer
/// `0x72e2c0` at `0x735e29` (the `all` reader's boxes site, §36.23 /
/// §36.28): `E8` with the displacement to `0x72e2c0` and the callee's 16
/// verified first bytes.
pub const PREPASS_BOXES_BIT: u32 = 1 << 17;

/// §36.39: a request bit for the pre-pass links call of the stop-line walk
/// `0x72fbc0` at `0x73602b` (the §36.23 `stopline` reader's site): `E8`
/// with the displacement to `0x72fbc0` and the callee's 16 verified first
/// bytes.
pub const PREPASS_WALK_BIT: u32 = 1 << 18;

/// §36.39: a request bit for the pre-pass lane-pass call `0x73604c` →
/// `0x734b80`: `E8` with the displacement (the callee's bytes are not
/// recorded).
pub const PREPASS_LANES_BIT: u32 = 1 << 19;

/// §36.40: a request bit for H4, the agent lookup `0x7353f6` → `0x728e30`
/// in car-following (`E8` and the displacement).
pub const SLEEP_FOLLOW_BIT: u32 = 1 << 20;

/// §36.40: a request bit for H3, the agent lookup `0x734c4a` → `0x728e30`
/// in the lane pass.
pub const SLEEP_LANE_BIT: u32 = 1 << 21;

/// §36.40: a request bit for H1b, the intents call `0x735ed6` →
/// `0x72b690` in the pre-pass.
pub const SLEEP_INTENTS_BIT: u32 = 1 << 22;

/// Every pre-pass request bit (§36.40: and the sleep's own sites).
pub const PREPASS_BITS: u32 = PREPASS_LINKS_BIT
    | PREPASS_BOXES_BIT
    | PREPASS_WALK_BIT
    | PREPASS_LANES_BIT
    | SLEEP_FOLLOW_BIT
    | SLEEP_LANE_BIT
    | SLEEP_INTENTS_BIT;

impl ResolvedSubstepSites {
    /// The verified rows (`groups` only), with their table index.
    pub fn rows(&self) -> impl Iterator<Item = (usize, &'static SubstepSite)> + '_ {
        let groups = self.groups;
        self.sites
            .iter()
            .enumerate()
            .filter(move |(_, r)| groups & r.group.bit() != 0)
    }
}

/// Verifies the §36.17 sub-step call sites of the groups in `groups` (a
/// [`crate::substep_skip::SkipGroup`] mask; the cull counter asks for
/// `cull`) on top of the profile's car step layout: each row's byte at
/// `site_va` is `E8` and its displacement reaches `callee_va`; with `spawn`,
/// the `+0x2bc` displacement of the store at `0x736832`. Rows of other
/// groups are not read. Read-only.
///
/// # Errors
/// [`ResolveError::NoHookTarget`] (no car step layout, empty mask or no
/// row in it), [`ResolveError::Incomplete`], [`ResolveError::Signature`] or
/// [`ResolveError::Unreadable`] (fail closed: no site is redirected).
pub fn resolve_car_step_sites(
    profile: &BuildProfile,
    mem: &impl EngineMemory,
    groups: u32,
) -> Result<ResolvedSubstepSites, ResolveError> {
    let l = profile.car_step.ok_or(ResolveError::NoHookTarget)?;
    resolve_car_step_sites_layout(&l, mem, groups)
}

/// [`resolve_car_step_sites`] with an explicit layout.
///
/// # Errors
/// As [`resolve_car_step_sites`].
pub fn resolve_car_step_sites_layout(
    l: &CarStepLayout,
    mem: &impl EngineMemory,
    groups: u32,
) -> Result<ResolvedSubstepSites, ResolveError> {
    if let ProfileStatus::Incomplete(why) = l.status {
        return Err(ResolveError::Incomplete(why));
    }
    let prepass = groups & PREPASS_LINKS_BIT != 0;
    let prepass_boxes = groups & PREPASS_BOXES_BIT != 0;
    let prepass_walk = groups & PREPASS_WALK_BIT != 0;
    let prepass_lanes = groups & PREPASS_LANES_BIT != 0;
    let groups = groups & (crate::substep_skip::ALL_GROUPS | PREPASS_BITS);
    let mut r = ResolvedSubstepSites {
        sites: l.substep_sites,
        groups,
        spawn_wait_offset: l.spawn_wait_offset,
        prepass_links: (0, 0),
        prepass_boxes: (0, 0),
        prepass_walk: (0, 0),
        prepass_lanes: (0, 0),
        sleep_follow: (0, 0),
        sleep_lane: (0, 0),
        sleep_intents: (0, 0),
    };
    if groups == 0 || r.rows().next().is_none() {
        return Err(ResolveError::NoHookTarget);
    }
    for (_, row) in r.rows() {
        let mut call = [0u8; 5];
        if !mem.read_bytes(row.site_va, &mut call) {
            return Err(ResolveError::Unreadable(row.site_va));
        }
        let [op, r0, r1, r2, r3] = call;
        if op != 0xE8
            || u32::from_le_bytes([r0, r1, r2, r3]) != call_rel32(row.site_va, row.callee_va)
            || row.callee_va == 0
        {
            return Err(ResolveError::Signature(
                "car sub-step call site (E8 rel32 to the expected callee)",
            ));
        }
    }
    if prepass {
        // The `all` reader's sites: [boxes 0x735e29, links 0x735ecc].
        let w = l.horizon.readers[0];
        let (Some(&site), Some(p)) = (w.site_vas.get(1), w.callee_prologue) else {
            return Err(ResolveError::NoHookTarget);
        };
        let mut call = [0u8; 5];
        if !mem.read_bytes(site, &mut call) {
            return Err(ResolveError::Unreadable(site));
        }
        let [op, r0, r1, r2, r3] = call;
        if op != 0xE8 || u32::from_le_bytes([r0, r1, r2, r3]) != call_rel32(site, w.callee_va) {
            return Err(ResolveError::Signature(
                "pre-pass links call 0x735ecc (E8 rel32 to 0x72e2c0)",
            ));
        }
        expect_code(mem, w.callee_va, p, "horizon writer 0x72e2c0 prologue")?;
        r.prepass_links = (site, w.callee_va);
    }
    if prepass_boxes {
        // §36.36: the `all` reader's boxes site 0x735e29.
        let w = l.horizon.readers[0];
        let (Some(&site), Some(p)) = (w.site_vas.first(), w.callee_prologue) else {
            return Err(ResolveError::NoHookTarget);
        };
        let mut call = [0u8; 5];
        if !mem.read_bytes(site, &mut call) {
            return Err(ResolveError::Unreadable(site));
        }
        let [op, r0, r1, r2, r3] = call;
        if op != 0xE8 || u32::from_le_bytes([r0, r1, r2, r3]) != call_rel32(site, w.callee_va) {
            return Err(ResolveError::Signature(
                "pre-pass boxes call 0x735e29 (E8 rel32 to 0x72e2c0)",
            ));
        }
        expect_code(mem, w.callee_va, p, "horizon writer 0x72e2c0 prologue")?;
        r.prepass_boxes = (site, w.callee_va);
    }
    if prepass_walk {
        // §36.39: the `stopline` reader's site 0x73602b.
        let w = l.horizon.readers[2];
        let (Some(&site), Some(p)) = (w.site_vas.first(), w.callee_prologue) else {
            return Err(ResolveError::NoHookTarget);
        };
        let mut call = [0u8; 5];
        if !mem.read_bytes(site, &mut call) {
            return Err(ResolveError::Unreadable(site));
        }
        let [op, r0, r1, r2, r3] = call;
        if op != 0xE8 || u32::from_le_bytes([r0, r1, r2, r3]) != call_rel32(site, w.callee_va) {
            return Err(ResolveError::Signature(
                "pre-pass walk call 0x73602b (E8 rel32 to 0x72fbc0)",
            ));
        }
        expect_code(mem, w.callee_va, p, "stop-line walk 0x72fbc0 prologue")?;
        r.prepass_walk = (site, w.callee_va);
    }
    if prepass_lanes {
        // §36.39: the lane-pass call 0x73604c (no callee bytes recorded).
        let x = l.lane_pass;
        if x.site_va == 0 || x.callee_va == 0 {
            return Err(ResolveError::NoHookTarget);
        }
        let mut call = [0u8; 5];
        if !mem.read_bytes(x.site_va, &mut call) {
            return Err(ResolveError::Unreadable(x.site_va));
        }
        let [op, r0, r1, r2, r3] = call;
        if op != 0xE8 || u32::from_le_bytes([r0, r1, r2, r3]) != call_rel32(x.site_va, x.callee_va)
        {
            return Err(ResolveError::Signature(
                "pre-pass lane-pass call 0x73604c (E8 rel32 to 0x734b80)",
            ));
        }
        r.prepass_lanes = (x.site_va, x.callee_va);
    }
    // §36.40: the sleep's own sites (no callee bytes recorded).
    for (bit, x, what, out) in [
        (
            SLEEP_FOLLOW_BIT,
            l.sleep.follow_lookup,
            "car-following call 0x7353f6 (E8 rel32 to 0x728e30)",
            &mut r.sleep_follow,
        ),
        (
            SLEEP_LANE_BIT,
            l.sleep.lane_lookup,
            "lane pass call 0x734c4a (E8 rel32 to 0x728e30)",
            &mut r.sleep_lane,
        ),
        (
            SLEEP_INTENTS_BIT,
            l.sleep.intents,
            "pre-pass intents call 0x735ed6 (E8 rel32 to 0x72b690)",
            &mut r.sleep_intents,
        ),
    ] {
        if groups & bit == 0 {
            continue;
        }
        if x.site_va == 0 || x.callee_va == 0 {
            return Err(ResolveError::NoHookTarget);
        }
        let mut call = [0u8; 5];
        if !mem.read_bytes(x.site_va, &mut call) {
            return Err(ResolveError::Unreadable(x.site_va));
        }
        let [op, r0, r1, r2, r3] = call;
        if op != 0xE8 || u32::from_le_bytes([r0, r1, r2, r3]) != call_rel32(x.site_va, x.callee_va)
        {
            return Err(ResolveError::Signature(what));
        }
        *out = (x.site_va, x.callee_va);
    }
    if groups & crate::substep_skip::SkipGroup::Spawn.bit() != 0 {
        if l.spawn_wait_offset == 0 {
            return Err(ResolveError::BadPattern("car sub-step +0x2bc offset"));
        }
        expect_code(
            mem,
            l.spawn_wait_disp_va,
            &l.spawn_wait_offset.to_le_bytes(),
            "car sub-step [this + 0x2bc] = 0 store",
        )?;
    }
    Ok(r)
}

/// A verified §36.21 leader-credit target.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResolvedLeaderCredit {
    /// The site and its callee.
    pub site: LeaderGapSite,
    /// cartraffic handler ID.
    pub car_handler: u32,
}

/// Verifies the §36.21 leader-credit site of `profile` on its own (a
/// failure disables only the leader credit): the 5 bytes at `0x73557a`
/// are `E8` with the displacement to `0x71f170`, the callee starts with
/// its 7 verified bytes, and the `FLT_MAX` it returns for "no leader" is
/// at `0xd26ab0`. Read-only.
///
/// # Errors
/// [`ResolveError::NoHookTarget`], [`ResolveError::Incomplete`],
/// [`ResolveError::Signature`] or [`ResolveError::Unreadable`] (fail
/// closed: the site is not redirected).
pub fn resolve_leader_credit(
    profile: &BuildProfile,
    mem: &impl EngineMemory,
) -> Result<ResolvedLeaderCredit, ResolveError> {
    let l = profile.car_step.ok_or(ResolveError::NoHookTarget)?;
    resolve_leader_credit_layout(profile, &l, mem)
}

/// [`resolve_leader_credit`] with an explicit layout.
///
/// # Errors
/// As [`resolve_leader_credit`].
pub fn resolve_leader_credit_layout(
    profile: &BuildProfile,
    l: &CarStepLayout,
    mem: &impl EngineMemory,
) -> Result<ResolvedLeaderCredit, ResolveError> {
    if let ProfileStatus::Incomplete(why) = l.status {
        return Err(ResolveError::Incomplete(why));
    }
    let g = l.leader_gap;
    if g.site_va == 0 || g.callee_va == 0 {
        return Err(ResolveError::NoHookTarget);
    }
    let mut call = [0u8; 5];
    if !mem.read_bytes(g.site_va, &mut call) {
        return Err(ResolveError::Unreadable(g.site_va));
    }
    let [op, r0, r1, r2, r3] = call;
    if op != 0xE8 || u32::from_le_bytes([r0, r1, r2, r3]) != call_rel32(g.site_va, g.callee_va) {
        return Err(ResolveError::Signature(
            "leader-gap call 0x73557a (E8 rel32 to 0x71f170)",
        ));
    }
    expect_code(
        mem,
        g.callee_va,
        g.callee_prologue,
        "leader-gap function 0x71f170 prologue",
    )?;
    if read_u32(mem, g.flt_max_va)? != g.flt_max_bits {
        return Err(ResolveError::Signature("FLT_MAX constant 0xd26ab0"));
    }
    Ok(ResolvedLeaderCredit {
        site: g,
        car_handler: profile.car_handler_id,
    })
}

/// A resolved §36.23 horizon target: the common checks passed; each
/// reader's own result.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResolvedHorizon {
    /// The sites, the callees and the find.
    pub sites: HorizonSites,
    /// cartraffic handler ID.
    pub car_handler: u32,
    /// Per reader (index = `horizon::Reader as usize`): its sites and its
    /// callee's first bytes verified, or why not.
    pub readers: [Result<(), ResolveError>; 4],
}

/// A placeholder refusal (see [`HorizonReaderSites::callee_prologue`]).
pub const HORIZON_PROLOGUE_UNVERIFIED: &str =
    "callee first bytes UNVERIFIED (placeholder in profiles::HORIZON_SITES)";

/// One reader's sites and callee bytes.
fn resolve_horizon_reader(
    mem: &impl EngineMemory,
    r: &HorizonReaderSites,
) -> Result<(), ResolveError> {
    if r.callee_va == 0 || r.site_vas.is_empty() || r.site_vas.contains(&0) {
        return Err(ResolveError::NoHookTarget);
    }
    for &site in r.site_vas {
        let mut call = [0u8; 5];
        if !mem.read_bytes(site, &mut call) {
            return Err(ResolveError::Unreadable(site));
        }
        let [op, r0, r1, r2, r3] = call;
        if op != 0xE8 || u32::from_le_bytes([r0, r1, r2, r3]) != call_rel32(site, r.callee_va) {
            return Err(ResolveError::Signature(r.what));
        }
    }
    match r.callee_prologue {
        Some(p) if !p.is_empty() => expect_code(mem, r.callee_va, p, r.what),
        _ => Err(ResolveError::Incomplete(HORIZON_PROLOGUE_UNVERIFIED)),
    }
}

/// Verifies the §36.23 horizon targets of `profile` on their own (a
/// failure disables only the horizon readers): the find `0x7232d0` has its
/// 96 verified bytes (a failure refuses every reader), and per reader its
/// sites are `E8` with the displacement to its callee and the callee
/// starts with its verified first bytes. Read-only.
///
/// # Errors
/// [`ResolveError::NoHookTarget`], [`ResolveError::Incomplete`],
/// [`ResolveError::Signature`] or [`ResolveError::Unreadable`] for the
/// common checks; per-reader failures are in
/// [`ResolvedHorizon::readers`].
pub fn resolve_horizon(
    profile: &BuildProfile,
    mem: &impl EngineMemory,
) -> Result<ResolvedHorizon, ResolveError> {
    let l = profile.car_step.ok_or(ResolveError::NoHookTarget)?;
    resolve_horizon_layout(profile, &l, mem)
}

/// [`resolve_horizon`] with an explicit layout.
///
/// # Errors
/// As [`resolve_horizon`].
pub fn resolve_horizon_layout(
    profile: &BuildProfile,
    l: &CarStepLayout,
    mem: &impl EngineMemory,
) -> Result<ResolvedHorizon, ResolveError> {
    if let ProfileStatus::Incomplete(why) = l.status {
        return Err(ResolveError::Incomplete(why));
    }
    let h = l.horizon;
    if h.find_va == 0 || h.find_bytes.is_empty() {
        return Err(ResolveError::NoHookTarget);
    }
    for (i, chunk) in (0u32..).zip(h.find_bytes.chunks(32)) {
        expect_code(
            mem,
            h.find_va.wrapping_add(32 * i),
            chunk,
            "agent-map find 0x7232d0",
        )?;
    }
    Ok(ResolvedHorizon {
        sites: h,
        car_handler: profile.car_handler_id,
        readers: h.readers.map(|r| resolve_horizon_reader(mem, &r)),
    })
}

/// A verified §36.23 crossing-counter target.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResolvedCrossing {
    /// The site and its callee.
    pub site: CrossingSite,
    /// cartraffic handler ID.
    pub car_handler: u32,
}

/// Verifies the §36.23 crossing site on its own: `E8` at `0x73478f` to
/// `0x71f7f0` and the callee's 16 verified bytes. Read-only.
///
/// # Errors
/// As [`resolve_leader_credit`].
pub fn resolve_crossing(
    profile: &BuildProfile,
    mem: &impl EngineMemory,
) -> Result<ResolvedCrossing, ResolveError> {
    let l = profile.car_step.ok_or(ResolveError::NoHookTarget)?;
    if let ProfileStatus::Incomplete(why) = l.status {
        return Err(ResolveError::Incomplete(why));
    }
    let c = l.crossing;
    if c.site_va == 0 || c.callee_va == 0 {
        return Err(ResolveError::NoHookTarget);
    }
    let mut call = [0u8; 5];
    if !mem.read_bytes(c.site_va, &mut call) {
        return Err(ResolveError::Unreadable(c.site_va));
    }
    let [op, r0, r1, r2, r3] = call;
    if op != 0xE8 || u32::from_le_bytes([r0, r1, r2, r3]) != call_rel32(c.site_va, c.callee_va) {
        return Err(ResolveError::Signature(
            "crossing call 0x73478f (E8 rel32 to 0x71f7f0)",
        ));
    }
    expect_code(
        mem,
        c.callee_va,
        c.callee_prologue,
        "crossing test 0x71f7f0 prologue",
    )?;
    Ok(ResolvedCrossing {
        site: c,
        car_handler: profile.car_handler_id,
    })
}

/// A verified §36.37 head-release target (all three sites).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResolvedHeadRelease {
    /// The sites and their callees.
    pub sites: HeadReleaseSites,
    /// cartraffic handler ID.
    pub car_handler: u32,
    /// How many callees had their first bytes checked (0 while none are
    /// recorded).
    pub prologues_checked: u32,
}

/// Verifies the §36.37 head-release sites of `profile` on their own (a
/// failure disables only the head release; all three or none): each site
/// is `E8` with the displacement to its callee, and the callee starts with
/// its recorded first bytes where they are recorded. Read-only.
///
/// # Errors
/// As [`resolve_leader_credit`].
pub fn resolve_head_release(
    profile: &BuildProfile,
    mem: &impl EngineMemory,
) -> Result<ResolvedHeadRelease, ResolveError> {
    let l = profile.car_step.ok_or(ResolveError::NoHookTarget)?;
    resolve_head_release_layout(profile, &l, mem)
}

/// [`resolve_head_release`] with an explicit layout.
///
/// # Errors
/// As [`resolve_head_release`].
pub fn resolve_head_release_layout(
    profile: &BuildProfile,
    l: &CarStepLayout,
    mem: &impl EngineMemory,
) -> Result<ResolvedHeadRelease, ResolveError> {
    if let ProfileStatus::Incomplete(why) = l.status {
        return Err(ResolveError::Incomplete(why));
    }
    let mut prologues_checked = 0;
    for x in l.head_release.all() {
        if x.site_va == 0 || x.callee_va == 0 {
            return Err(ResolveError::NoHookTarget);
        }
        let mut call = [0u8; 5];
        if !mem.read_bytes(x.site_va, &mut call) {
            return Err(ResolveError::Unreadable(x.site_va));
        }
        let [op, r0, r1, r2, r3] = call;
        if op != 0xE8 || u32::from_le_bytes([r0, r1, r2, r3]) != call_rel32(x.site_va, x.callee_va)
        {
            return Err(ResolveError::Signature(x.what));
        }
        if let Some(p) = x.callee_prologue {
            expect_code(mem, x.callee_va, p, x.what)?;
            prologues_checked += 1;
        }
    }
    Ok(ResolvedHeadRelease {
        sites: l.head_release,
        car_handler: profile.car_handler_id,
        prologues_checked,
    })
}

/// §36.42: the micro step's own redirects (SPEC_MICRO_STEP §2.2, §3;
/// image only, not yet checked live): R2 `0x73452c` `call 0x6c6810` (the
/// first call of the link move, `ret 0xc`, the result in `st0`), and the
/// horizon option's R3 `0x735ecc` `call 0x72e2c0(entry, link, dir)` (the
/// pre-pass horizon writer of link cars, `ret 0xc`; the §36.23 table's
/// links row). R1 is the delay table's `0x733ada` row.
pub const MICRO_SITES: [DelaySite; 2] = [
    DelaySite {
        id: crate::hooks::HookId::MicroFinal,
        site_va: 0x0073_452C,
        callee_va: 0x006C_6810,
        stack_bytes: 0xc,
        what: "link move call 0x73452c (E8 rel32 to 0x6c6810)",
    },
    DelaySite {
        id: crate::hooks::HookId::MicroHorizon,
        site_va: 0x0073_5ECC,
        callee_va: 0x0072_E2C0,
        stack_bytes: 0xc,
        what: "pre-pass links horizon call 0x735ecc (E8 rel32 to 0x72e2c0)",
    },
];

/// §36.56: the micro step's rule `unblock`: the three arc calls of
/// exitClear's stopped branch (Q19 §1 [V]): `e8 06 a6 f9 ff` at
/// `0x72c205`, `e8 b2 a5 f9 ff` at `0x72c259`, `e8 80 a5 f9 ff` at
/// `0x72c28b`, all to `0x6c6810` (`__thiscall(geom; pos, link, end)`, `ret
/// 0xc`, the arc in `st0`), the callee R2 (`0x73452c`) redirects too. The
/// other `0x6c6810` calls of exitClear (`0x72c08e`, `0x72c0bf`,
/// `0x72c1e8`, `0x72c23c`) are never redirected.
pub const UNBLOCK_SITES: [DelaySite; 3] = [
    DelaySite {
        id: crate::hooks::HookId::UnblockArc0,
        site_va: 0x0072_C205,
        callee_va: 0x006C_6810,
        stack_bytes: 0xc,
        what: "exitClear stopped-car arc call 0x72c205 (E8 rel32 to 0x6c6810)",
    },
    DelaySite {
        id: crate::hooks::HookId::UnblockArc1,
        site_va: 0x0072_C259,
        callee_va: 0x006C_6810,
        stack_bytes: 0xc,
        what: "exitClear stopped-car arc call 0x72c259 (E8 rel32 to 0x6c6810)",
    },
    DelaySite {
        id: crate::hooks::HookId::UnblockArc2,
        site_va: 0x0072_C28B,
        callee_va: 0x006C_6810,
        stack_bytes: 0xc,
        what: "exitClear stopped-car arc call 0x72c28b (E8 rel32 to 0x6c6810)",
    },
];

/// §36.46 C: the look-ahead call in car-following `0x735300`: `call
/// 0x730fb0` at `0x735547` (`__thiscall(veh; e, A, lane, link, dir,
/// &A.leaderIdx)`, `ret 0x18`, the gap in `st0`; Q15 §1.3, PSEUDO_CAR_STEP
/// §1 [V]). The next instruction is `0x73554c` [V Q15 §1.0], so the call is
/// `e8 64 ba ff ff`. No other feature redirects it.
pub const LOOKAHEAD_SITE: DelaySite = DelaySite {
    id: crate::hooks::HookId::LookaheadProbe,
    site_va: 0x0073_5547,
    callee_va: 0x0073_0FB0,
    stack_bytes: 0x18,
    what: "car-following look-ahead call 0x735547 (E8 rel32 to 0x730fb0)",
};

/// A verified §36.46 C look-ahead probe target.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResolvedLookahead {
    /// The site and its callee.
    pub site: DelaySite,
    /// cartraffic handler ID.
    pub car_handler: u32,
}

/// Verifies the §36.46 C look-ahead site of `profile` on its own (a failure
/// disables only the probe): `0x735547` is `E8` with the displacement to
/// `0x730fb0`, and the agent-map find `0x7232d0` has its 96 verified bytes
/// (the probe walks the same map read-only: buckets `+4`, count `+8`, key
/// `+0`, next `+0x1dc`, the layout those bytes encode). Read-only.
///
/// # Errors
/// As [`resolve_delay_count`] (fail closed: the site is not redirected).
pub fn resolve_lookahead(
    profile: &BuildProfile,
    mem: &impl EngineMemory,
) -> Result<ResolvedLookahead, ResolveError> {
    let l = profile.car_step.ok_or(ResolveError::NoHookTarget)?;
    if let ProfileStatus::Incomplete(why) = l.status {
        return Err(ResolveError::Incomplete(why));
    }
    verify_call_sites(&[LOOKAHEAD_SITE], mem)?;
    verify_find(&l, mem)?;
    Ok(ResolvedLookahead {
        site: LOOKAHEAD_SITE,
        car_handler: profile.car_handler_id,
    })
}

/// The agent-map find `0x7232d0` of the layout `l` has its 96 verified
/// bytes.
fn verify_find(l: &CarStepLayout, mem: &impl EngineMemory) -> Result<(), ResolveError> {
    let h = l.horizon;
    if h.find_va == 0 || h.find_bytes.is_empty() {
        return Err(ResolveError::NoHookTarget);
    }
    for (i, chunk) in (0u32..).zip(h.find_bytes.chunks(32)) {
        expect_code(
            mem,
            h.find_va.wrapping_add(32 * i),
            chunk,
            "agent-map find 0x7232d0",
        )?;
    }
    Ok(())
}

/// A verified §36.42 micro-step target (R2, and R3 with the horizon
/// option).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResolvedMicro {
    /// The sites and their callees (R2 alone, or R2 and R3).
    pub sites: &'static [DelaySite],
    /// The agent-map find `0x7232d0` (its 96 bytes verified) for R3; 0
    /// without the horizon option.
    pub find_va: u32,
    /// §36.56: the three arc calls of `unblock` ([`UNBLOCK_SITES`]), empty
    /// without the rule.
    pub arcs: &'static [DelaySite],
}

/// Verifies the §36.42 micro-step sites of `profile` (a failure disables
/// only the micro step): each site is `E8` with the displacement to its
/// callee. Read-only. The profile must have a complete car step layout
/// (the same build as the delay table's sites).
///
/// # Errors
/// As [`resolve_delay_count`].
pub fn resolve_micro_step(
    profile: &BuildProfile,
    mem: &impl EngineMemory,
    horizon: bool,
) -> Result<ResolvedMicro, ResolveError> {
    resolve_micro_step_with(profile, mem, horizon, false)
}

/// [`resolve_micro_step`] with the §36.56 arc sites of `unblock`: all
/// three `E8` with the displacement to `0x6c6810`, which must be R2's
/// callee too (fail closed: one that does not verify fails the whole micro
/// step).
///
/// # Errors
/// As [`resolve_delay_count`].
pub fn resolve_micro_step_with(
    profile: &BuildProfile,
    mem: &impl EngineMemory,
    horizon: bool,
    unblock: bool,
) -> Result<ResolvedMicro, ResolveError> {
    let l = profile.car_step.ok_or(ResolveError::NoHookTarget)?;
    if let ProfileStatus::Incomplete(why) = l.status {
        return Err(ResolveError::Incomplete(why));
    }
    let n = if horizon { 2 } else { 1 };
    verify_call_sites(&MICRO_SITES[..n], mem)?;
    let mut find_va = 0;
    if horizon {
        verify_find(&l, mem)?;
        find_va = l.horizon.find_va;
    }
    let arcs: &'static [DelaySite] = if unblock {
        if UNBLOCK_SITES
            .iter()
            .any(|x| x.callee_va != MICRO_SITES[0].callee_va)
        {
            return Err(ResolveError::Signature(UNBLOCK_SITES[0].what));
        }
        verify_call_sites(&UNBLOCK_SITES, mem)?;
        &UNBLOCK_SITES
    } else {
        &[]
    };
    Ok(ResolvedMicro {
        sites: &MICRO_SITES[..n],
        find_va,
        arcs,
    })
}

/// Each of `sites` is `E8` with the displacement to its callee.
fn verify_call_sites(sites: &[DelaySite], mem: &impl EngineMemory) -> Result<(), ResolveError> {
    for x in sites {
        if x.site_va == 0 || x.callee_va == 0 {
            return Err(ResolveError::NoHookTarget);
        }
        let mut call = [0u8; 5];
        if !mem.read_bytes(x.site_va, &mut call) {
            return Err(ResolveError::Unreadable(x.site_va));
        }
        let [op, r0, r1, r2, r3] = call;
        if op != 0xE8 || u32::from_le_bytes([r0, r1, r2, r3]) != call_rel32(x.site_va, x.callee_va)
        {
            return Err(ResolveError::Signature(x.what));
        }
    }
    Ok(())
}

/// A verified §36.41 delay-count target (every site).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResolvedDelay {
    /// The sites and their callees.
    pub sites: &'static [DelaySite],
    /// cartraffic handler ID.
    pub car_handler: u32,
}

/// Verifies the §36.41 delay-count sites of `profile` on their own (a
/// failure disables only the delay count; every site or none): each site
/// is `E8` with the displacement to its callee. Read-only.
///
/// # Errors
/// As [`resolve_leader_credit`].
pub fn resolve_delay_count(
    profile: &BuildProfile,
    mem: &impl EngineMemory,
) -> Result<ResolvedDelay, ResolveError> {
    let l = profile.car_step.ok_or(ResolveError::NoHookTarget)?;
    resolve_delay_count_layout(profile, &l, mem)
}

/// [`resolve_delay_count`] with an explicit layout.
///
/// # Errors
/// As [`resolve_delay_count`].
pub fn resolve_delay_count_layout(
    profile: &BuildProfile,
    l: &CarStepLayout,
    mem: &impl EngineMemory,
) -> Result<ResolvedDelay, ResolveError> {
    if let ProfileStatus::Incomplete(why) = l.status {
        return Err(ResolveError::Incomplete(why));
    }
    if l.delay.len() != crate::delay_count::SITES {
        return Err(ResolveError::NoHookTarget);
    }
    for x in l.delay {
        if x.site_va == 0 || x.callee_va == 0 {
            return Err(ResolveError::NoHookTarget);
        }
        let mut call = [0u8; 5];
        if !mem.read_bytes(x.site_va, &mut call) {
            return Err(ResolveError::Unreadable(x.site_va));
        }
        let [op, r0, r1, r2, r3] = call;
        if op != 0xE8 || u32::from_le_bytes([r0, r1, r2, r3]) != call_rel32(x.site_va, x.callee_va)
        {
            return Err(ResolveError::Signature(x.what));
        }
    }
    Ok(ResolvedDelay {
        sites: l.delay,
        car_handler: profile.car_handler_id,
    })
}

/// §36.19: a verified memo entry: the 8 bytes the patch replaces.
fn resolve_fast_entry(
    mem: &impl EngineMemory,
    e: &FastEntry,
    what: &'static str,
) -> Result<[u8; 8], ResolveError> {
    if !e.va.is_multiple_of(8) || e.bytes.len() < 8 || !(5..=8).contains(&e.stolen) {
        return Err(ResolveError::BadPattern(what));
    }
    let mut got = [0u8; 96];
    let buf = got
        .get_mut(..e.bytes.len())
        .ok_or(ResolveError::BadPattern(what))?;
    if !mem.read_bytes(e.va, buf) {
        return Err(ResolveError::Unreadable(e.va));
    }
    if buf != e.bytes {
        return Err(ResolveError::Signature(what));
    }
    let mut first = [0u8; 8];
    first.copy_from_slice(buf.get(..8).ok_or(ResolveError::BadPattern(what))?);
    Ok(first)
}

/// A verified §36.19 agent lookup memo target: the find, `operator[]`,
/// erase and clear entries and their call anchors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResolvedFastAgent {
    /// The layout.
    pub layout: FastStepLayout,
    /// The 8 original bytes at find, `operator[]`, erase, clear.
    pub original: [[u8; 8]; 4],
    /// cartraffic handler ID.
    pub car_handler: u32,
}

impl ResolvedFastAgent {
    /// The four entries, in install order (invalidation first: erase,
    /// clear; then the answering front ends: find, `operator[]`), with
    /// their original bytes.
    #[must_use]
    pub fn entries(&self) -> [(FastEntry, [u8; 8]); 4] {
        let l = &self.layout;
        let [find, index, erase, clear] = self.original;
        [
            (l.erase, erase),
            (l.clear, clear),
            (l.find, find),
            (l.index, index),
        ]
    }
}

/// A verified §36.19 curve table memo target.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResolvedFastCurve {
    /// The layout.
    pub layout: FastStepLayout,
    /// The 8 original bytes at `0x6c68e0`.
    pub original: [u8; 8],
}

/// Verifies the §36.19 agent lookup memo of `profile`: the 96 bytes of the
/// find, the leading bytes of `operator[]`, the erase and the clear, and
/// each call anchor (`E8 rel32` to the expected entry). Read-only.
///
/// # Errors
/// [`ResolveError::NoHookTarget`], [`ResolveError::Incomplete`],
/// [`ResolveError::BadPattern`], [`ResolveError::Signature`] or
/// [`ResolveError::Unreadable`] (fail closed: no entry is patched).
pub fn resolve_fast_agent(
    profile: &BuildProfile,
    mem: &impl EngineMemory,
) -> Result<ResolvedFastAgent, ResolveError> {
    let l = profile.fast_step.ok_or(ResolveError::NoHookTarget)?;
    resolve_fast_agent_layout(profile, &l, mem)
}

/// [`resolve_fast_agent`] with an explicit layout (tests).
///
/// # Errors
/// As [`resolve_fast_agent`].
pub fn resolve_fast_agent_layout(
    profile: &BuildProfile,
    l: &FastStepLayout,
    mem: &impl EngineMemory,
) -> Result<ResolvedFastAgent, ResolveError> {
    if let ProfileStatus::Incomplete(why) = l.status {
        return Err(ResolveError::Incomplete(why));
    }
    let original = [
        resolve_fast_entry(mem, &l.find, "agent-map find 0x7232d0")?,
        resolve_fast_entry(mem, &l.index, "agent-map operator[] 0x728e30 prologue")?,
        resolve_fast_entry(mem, &l.erase, "agent-map erase 0x726460 prologue")?,
        resolve_fast_entry(mem, &l.clear, "agent-map DoFreeNodes 0x725950 prologue")?,
    ];
    for &(site, callee) in l.agent_calls {
        let mut call = [0u8; 5];
        if !mem.read_bytes(site, &mut call) {
            return Err(ResolveError::Unreadable(site));
        }
        let [op, r0, r1, r2, r3] = call;
        if op != 0xE8 || u32::from_le_bytes([r0, r1, r2, r3]) != call_rel32(site, callee) {
            return Err(ResolveError::Signature(
                "agent-map call anchor (E8 rel32 to the expected entry)",
            ));
        }
    }
    Ok(ResolvedFastAgent {
        layout: *l,
        original,
        car_handler: profile.car_handler_id,
    })
}

/// Verifies the §36.19 curve table memo of `profile`: the leading 16
/// bytes of `0x6c68e0`. Read-only.
///
/// # Errors
/// As [`resolve_fast_agent`].
pub fn resolve_fast_curve(
    profile: &BuildProfile,
    mem: &impl EngineMemory,
) -> Result<ResolvedFastCurve, ResolveError> {
    let l = profile.fast_step.ok_or(ResolveError::NoHookTarget)?;
    if let ProfileStatus::Incomplete(why) = l.status {
        return Err(ResolveError::Incomplete(why));
    }
    Ok(ResolvedFastCurve {
        layout: l,
        original: resolve_fast_entry(mem, &l.curve, "curve table 0x6c68e0 prologue")?,
    })
}

/// `bytes` must sit at `va` exactly.
fn expect_code(
    mem: &impl EngineMemory,
    va: u32,
    bytes: &[u8],
    what: &'static str,
) -> Result<(), ResolveError> {
    let mut buf = [0u8; 32];
    let Some(buf) = buf.get_mut(..bytes.len()) else {
        return Err(ResolveError::Signature(what));
    };
    if !mem.read_bytes(va, buf) {
        return Err(ResolveError::Unreadable(va));
    }
    if buf != bytes {
        return Err(ResolveError::Signature(what));
    }
    Ok(())
}

/// The round-robin replay anchors (§36.6 adaptive Super Cheetah): both
/// deques' `size` (12 bytes) and `operator[]` (all 24 bytes: their first 15
/// are shared), the two route `vt[2]` slots holding the expected
/// `ComputeShortestPath` (12 bytes each), and the two pool vtables readable.
fn resolve_pipe_rr(r: &PipeRrLayout, mem: &impl EngineMemory) -> Result<(), ResolveError> {
    for (list, size_bytes, at_bytes, compute_bytes) in [
        (
            &r.a,
            &PIPE_DEQUE_A_SIZE_BYTES,
            &PIPE_DEQUE_A_AT_BYTES,
            &PATH_ROUTE_INFO_COMPUTE_BYTES,
        ),
        (
            &r.b,
            &PIPE_DEQUE_B_SIZE_BYTES,
            &PIPE_DEQUE_B_AT_BYTES,
            &VEHICLE_PATH_POOL_COMPUTE_BYTES,
        ),
    ] {
        expect_code(mem, list.size_va, size_bytes, "pipe deque size")?;
        expect_code(mem, list.at_va, at_bytes, "pipe deque operator[]")?;
        if read_u32(mem, list.route_vtable.wrapping_add(8))? != list.route_compute_va {
            return Err(ResolveError::Signature("pipe route vt[2] slot"));
        }
        expect_code(
            mem,
            list.route_compute_va,
            compute_bytes,
            "pipe route ComputeShortestPath",
        )?;
        if read_u32(mem, list.pool_vtable)? == 0 {
            return Err(ResolveError::Signature("pipe pool vtable"));
        }
    }
    Ok(())
}

/// A verified Phase 3a bus de-clumping hook target (§14 / §29.2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResolvedBusDispatch {
    /// Verified bus layout (`agent+0xcc`, `0x722130`, `0x733df0`, simulator offsets).
    pub layout: BusLayout,
    /// Direct `E8 rel32` call site to patch (`0x733df0`: bus stop -> next stop).
    pub call_site: u32,
    /// Verified original callee (`0x722130`: `DispatchToWaypoint`).
    pub original: u32,
    /// Verified `cTransportVehicle` vtable (`0xd26b84`).
    pub vehicle_vtable: u32,
}

/// Verifies the optional Phase 3a bus de-clumping hook of `profile` against
/// live memory, **without** touching any hard core anchor (a mismatch only
/// disables bus de-clumping; core v4.2 keeps running):
///
/// * `E8 rel32` at [`BusLayout::bus_stop_callsite_va`] (`0x733df0`) targets
///   [`BusLayout::dispatch_to_waypoint_va`] (`0x722130`) exactly, followed by
///   `84 C0` (`test al, al`, pinning the `bool` return ABI), and its 4-byte
///   displacement lies inside one 8-byte atomic CAS block;
/// * [`BusLayout::dispatch_to_waypoint_va`] (`0x722130`) starts with the §29.2
///   verified prologue (`53 8B 5C 24 08 …`, pinning `agent+0xcc` and
///   `this+0x44 = sim`).
///
/// `end_of_path_callsite_va` (`0x72d808`, depot return) is not patched and is
/// intentionally left optional.
///
/// # Errors
/// [`ResolveError::Incomplete`], [`ResolveError::NoHookTarget`],
/// [`ResolveError::BadPattern`], [`ResolveError::Signature`] or
/// [`ResolveError::Unreadable`] (fail closed: buses stay vanilla).
pub fn resolve_bus_dispatch(
    profile: &BuildProfile,
    mem: &impl EngineMemory,
) -> Result<ResolvedBusDispatch, ResolveError> {
    if let ProfileStatus::Incomplete(why) = profile.status {
        return Err(ResolveError::Incomplete(why));
    }
    let vehicle = profile
        .classes
        .iter()
        .find(|c| c.mangled == ".?AVcTransportVehicle@SC@@")
        .ok_or(ResolveError::NoHookTarget)?;
    let b = profile.bus;
    if b.bus_stop_callsite_va == 0
        || b.dispatch_to_waypoint_va == 0
        || !crate::hooks::rel32_fits_atomic_block(b.bus_stop_callsite_va.wrapping_add(1))
    {
        return Err(ResolveError::BadPattern(
            "bus-stop callsite not atomically patchable",
        ));
    }
    verify_code(
        mem,
        &CodeAnchor {
            name: "cTransportVehicle::DispatchToWaypoint prologue",
            va: b.dispatch_to_waypoint_va,
            signature: DISPATCH_TO_WAYPOINT_PROLOGUE,
        },
    )?;
    let site = b.bus_stop_callsite_va;
    let mut call = [0u8; 7];
    if !mem.read_bytes(site, &mut call) {
        return Err(ResolveError::Unreadable(site));
    }
    let [op, r0, r1, r2, r3, t0, t1] = call;
    if op != 0xE8
        || u32::from_le_bytes([r0, r1, r2, r3]) != call_rel32(site, b.dispatch_to_waypoint_va)
        || [t0, t1] != [0x84, 0xC0]
    {
        return Err(ResolveError::Signature(
            "cTransportVehicle bus-stop DispatchToWaypoint callsite",
        ));
    }
    Ok(ResolvedBusDispatch {
        layout: b,
        call_site: site,
        original: b.dispatch_to_waypoint_va,
        vehicle_vtable: vehicle.vtable,
    })
}

/// A verified Phase 3c (§29.3) persistent OD binding target.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResolvedOdPersist {
    /// The verified layout.
    pub layout: OdPersistLayout,
    /// Verified `E8 rel32` call sites to `SelectKey` (`0x72a5d8`, `0x72a645`).
    pub select_key_call_sites: [u32; 2],
    /// Verified slot-88 `E8 rel32` call sites to `ReserveStops` (`0x7279f3`,
    /// `0x727a15`; probe only, not patched).
    pub reserve_stops_call_sites: [u32; 2],
    /// Verified `E8 rel32` call sites to `ScanStop` inside `ReserveStops`
    /// (`0x726dc8`, `0x726e58`, `0x726ede`, `0x726f7e`; the patched filter).
    pub scan_stop_call_sites: [u32; 4],
    /// `cTransportVehicle` vtable VA.
    pub vehicle_vtable: u32,
}

/// Verifies the optional Phase 3c (§29.3) persistent OD binding hooks of
/// `profile` against live memory, **without** touching any core v4.2 anchor:
///
/// * `SelectKey` prologue at `0x83c570` (`51 53 55 56 8B 74 24 14 6B F6 5C`);
/// * both `E8 rel32` call sites (`0x72a5d8`, `0x72a645`) targeting `0x83c570`
///   (car spawn slot 59 only — pedestrians are never touched);
/// * `ReserveStops` prologue at `0x726cc0` (`83 EC 20 F3 0F 10 05 54 8D CF 00`);
/// * both slot-88 `E8 rel32` call sites (`0x7279f3`, `0x727a15`) targeting
///   `0x726cc0`;
/// * all four `E8 rel32` call sites of `ScanStop` inside `ReserveStops`
///   (`0x726dc8`, `0x726e58`, `0x726ede`, `0x726f7e`) targeting `0x724b30`
///   (§33.1).
///
/// # Errors
/// [`ResolveError::NoHookTarget`], [`ResolveError::Incomplete`],
/// [`ResolveError::Signature`] or [`ResolveError::Unreadable`] (fail closed:
/// OD persistence stays off, core v4.2 keeps running).
pub fn resolve_od_persist(
    profile: &BuildProfile,
    mem: &impl EngineMemory,
) -> Result<ResolvedOdPersist, ResolveError> {
    let l = profile.od_persist.ok_or(ResolveError::NoHookTarget)?;
    if let ProfileStatus::Incomplete(why) = l.status {
        return Err(ResolveError::Incomplete(why));
    }
    verify_code(
        mem,
        &CodeAnchor {
            name: "cTransportVehicle::SelectKey prologue",
            va: l.select_key_va,
            signature: SELECT_KEY_PROLOGUE,
        },
    )?;
    for site in l.select_key_call_sites {
        let mut b = [0u8; 5];
        if !mem.read_bytes(site, &mut b) {
            return Err(ResolveError::Unreadable(site));
        }
        let [op, r0, r1, r2, r3] = b;
        if op != 0xE8 || u32::from_le_bytes([r0, r1, r2, r3]) != call_rel32(site, l.select_key_va) {
            return Err(ResolveError::Signature("SelectKey car-spawn callsite"));
        }
    }
    verify_code(
        mem,
        &CodeAnchor {
            name: "cTransportVehicle::ReserveStops prologue",
            va: l.reserve_stops_va,
            signature: RESERVE_STOPS_PROLOGUE,
        },
    )?;
    for site in l.reserve_stops_call_sites {
        let mut b = [0u8; 5];
        if !mem.read_bytes(site, &mut b) {
            return Err(ResolveError::Unreadable(site));
        }
        let [op, r0, r1, r2, r3] = b;
        if op != 0xE8
            || u32::from_le_bytes([r0, r1, r2, r3]) != call_rel32(site, l.reserve_stops_va)
        {
            return Err(ResolveError::Signature("ReserveStops slot-88 callsite"));
        }
    }
    verify_code(
        mem,
        &CodeAnchor {
            name: "cTransportVehicle::ScanStop prologue",
            va: l.scan_stop_va,
            signature: SCAN_STOP_PROLOGUE,
        },
    )?;
    for site in l.scan_stop_call_sites {
        let mut b = [0u8; 5];
        if !mem.read_bytes(site, &mut b) {
            return Err(ResolveError::Unreadable(site));
        }
        let [op, r0, r1, r2, r3] = b;
        if op != 0xE8 || u32::from_le_bytes([r0, r1, r2, r3]) != call_rel32(site, l.scan_stop_va) {
            return Err(ResolveError::Signature("ScanStop ReserveStops callsite"));
        }
    }
    let vehicle = profile
        .classes
        .iter()
        .find(|c| c.mangled == ".?AVcTransportVehicle@SC@@")
        .ok_or(ResolveError::NoHookTarget)?;
    Ok(ResolvedOdPersist {
        layout: l,
        select_key_call_sites: l.select_key_call_sites,
        reserve_stops_call_sites: l.reserve_stops_call_sites,
        scan_stop_call_sites: l.scan_stop_call_sites,
        vehicle_vtable: vehicle.vtable,
    })
}

/// A verified §34.4 engine-native steering target: the four `FillSlot ->
/// PickNext` call sites plus the (verified) v4.2a pool layout used to list
/// `PickNext`'s own candidates (`pool->vt[0x1c]`, `0x89eed0`) and read `g`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResolvedOdSteering {
    /// `PickNext` (`0x89c110`).
    pub pick_next_va: u32,
    /// Verified `E8 rel32` call sites inside `FillSlot`.
    pub call_sites: [u32; 4],
    /// The [`resolve_hyst_layout`]-verified pool / agent / `req` layout.
    pub hyst: HystLayout,
}

/// Verifies the optional §34.4 `PickNext` steering sites, **without**
/// touching any core anchor:
///
/// * `PickNext` prologue at `0x89c110` ([`PICK_NEXT_PROLOGUE`]);
/// * `FillSlot` prologue at `0x7289f0` ([`FILL_SLOT_PROLOGUE`], pins the
///   frame offsets of [`OdPersistLayout::fill_slot_frame_agent_offset`]);
/// * all four `E8 rel32` call sites (`0x728aef`, `0x728b3b`, `0x728ca1`,
///   `0x728cec`) targeting `0x89c110`, each inside `FillSlot`;
/// * [`resolve_hyst_layout`] (pool vtable, `get_pool` / candidate slots;
///   **not** the two v4.2a `ShiftRefill` call sites, so steering still
///   verifies once the hysteresis hooks patched them).
///
/// Never enable `ScanStop` filtering without these hooks (§34.4).
///
/// # Errors
/// Fail closed like [`resolve_od_persist`].
pub fn resolve_od_steering(
    profile: &BuildProfile,
    mem: &impl EngineMemory,
) -> Result<ResolvedOdSteering, ResolveError> {
    let l = profile.od_persist.ok_or(ResolveError::NoHookTarget)?;
    if let ProfileStatus::Incomplete(why) = l.status {
        return Err(ResolveError::Incomplete(why));
    }
    for anchor in [
        CodeAnchor {
            name: "PickNext prologue",
            va: l.pick_next_va,
            signature: PICK_NEXT_PROLOGUE,
        },
        CodeAnchor {
            name: "cTransportVehicle::FillSlot prologue",
            va: l.fill_slot_va,
            signature: FILL_SLOT_PROLOGUE,
        },
    ] {
        verify_code(mem, &anchor)?;
    }
    for site in l.fill_slot_pick_next_sites {
        if !(l.fill_slot_va..l.fill_slot_va.saturating_add(0x400)).contains(&site) {
            return Err(ResolveError::Signature("FillSlot PickNext callsite range"));
        }
        let mut b = [0u8; 5];
        if !mem.read_bytes(site, &mut b) {
            return Err(ResolveError::Unreadable(site));
        }
        let [op, r0, r1, r2, r3] = b;
        if op != 0xE8 || u32::from_le_bytes([r0, r1, r2, r3]) != call_rel32(site, l.pick_next_va) {
            return Err(ResolveError::Signature("FillSlot PickNext callsite"));
        }
    }
    let h = resolve_hyst_layout(profile, mem)?;
    Ok(ResolvedOdSteering {
        pick_next_va: l.pick_next_va,
        call_sites: l.fill_slot_pick_next_sites,
        hyst: h.layout,
    })
}

/// Resolves the first profile whose PE identity matches the image.
///
/// Profiles whose PE identity does not match are skipped; the first one that
/// matches must verify completely, otherwise its error is returned (a known
/// build with a broken anchor never falls through to another profile).
///
/// # Errors
/// [`ResolveError::UnknownBuild`] if no PE identity matches, or the matching
/// profile's first failing check.
pub fn resolve_any(
    profiles: &'static [BuildProfile],
    mem: &impl EngineMemory,
) -> Result<ResolvedProfile, ResolveError> {
    for profile in profiles {
        let Some(pe) = profile.pe else { continue };
        match check_pe(mem, &pe) {
            Ok(()) => return resolve(profile, mem),
            Err(ResolveError::LaaMissing) => return Err(ResolveError::LaaMissing),
            Err(_) => {}
        }
    }
    Err(ResolveError::UnknownBuild)
}

/// Lower-case hex SHA-256 of `bytes`.
#[must_use]
pub fn sha256_hex(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    let digest = Sha256::digest(bytes);
    let mut s = String::with_capacity(64);
    for b in digest {
        use fmt::Write;
        let _ = write!(s, "{b:02x}");
    }
    s
}

/// Checks the on-disk executable hash against `profile`.
///
/// # Errors
/// [`ResolveError::FileHash`] on mismatch or unreadable file.
pub fn verify_file_hash(
    profile: &BuildProfile,
    exe_path: &std::path::Path,
) -> Result<(), ResolveError> {
    let bytes = std::fs::read(exe_path).map_err(|_| ResolveError::FileHash)?;
    if sha256_hex(&bytes) == profile.sha256 {
        Ok(())
    } else {
        Err(ResolveError::FileHash)
    }
}

/// Synthetic decrypted-image builder for tests (portable).
#[doc(hidden)]
pub mod synthetic {
    use super::{BuildProfile, MAX_SIGNATURE, parse_signature};
    use crate::memory::SparseMemory;

    /// Builds a minimal in-memory image that satisfies every anchor of
    /// `profile` (PE header, RTTI COL + type descriptors, vtable slots, code
    /// signatures with wildcards filled by `0xcc`).
    #[must_use]
    pub fn image_for(profile: &BuildProfile) -> SparseMemory {
        let mut m = SparseMemory::new();
        let Some(pe) = profile.pe else { return m };
        let base = pe.image_base;
        let mut hdr = vec![0u8; 0x400];
        hdr[0..2].copy_from_slice(b"MZ");
        hdr[0x3c..0x40].copy_from_slice(&0x100u32.to_le_bytes());
        hdr[0x100..0x104].copy_from_slice(b"PE\0\0");
        hdr[0x104..0x106].copy_from_slice(&super::IMAGE_FILE_MACHINE_I386.to_le_bytes());
        hdr[0x108..0x10c].copy_from_slice(&pe.time_date_stamp.to_le_bytes());
        let ch: u16 = 0x0102 | if pe.require_laa { 0x20 } else { 0 };
        hdr[0x116..0x118].copy_from_slice(&ch.to_le_bytes());
        hdr[0x118..0x11a].copy_from_slice(&0x010bu16.to_le_bytes());
        hdr[0x134..0x138].copy_from_slice(&base.to_le_bytes());
        hdr[0x150..0x154].copy_from_slice(&pe.size_of_image.to_le_bytes());
        m.map(base, hdr);

        // RTTI: one COL + type descriptor per class in a scratch area.
        let mut rtti_at = 0x7000_0000u32;
        for class in profile.classes {
            let max_slot = class.slots.iter().map(|s| s.0).max().unwrap_or(0);
            let mut vt = vec![0u8; 4 * (max_slot as usize + 2)];
            let col = rtti_at;
            let td = rtti_at + 0x40;
            vt[0..4].copy_from_slice(&col.to_le_bytes());
            for &(slot, f) in class.slots {
                let o = 4 + 4 * slot as usize;
                vt[o..o + 4].copy_from_slice(&f.to_le_bytes());
            }
            m.map(class.vtable - 4, vt);
            let mut c = vec![0u8; 0x40];
            c[4..8].copy_from_slice(&class.this_offset.to_le_bytes());
            c[12..16].copy_from_slice(&td.to_le_bytes());
            m.map(col, c);
            let mut t = vec![0u8; 8];
            t.extend_from_slice(class.mangled.as_bytes());
            t.push(0);
            m.map(td, t);
            rtti_at += 0x1000;
        }
        for anchor in profile.code {
            let mut b = [0u8; MAX_SIGNATURE];
            let mut k = [false; MAX_SIGNATURE];
            let n = parse_signature(anchor.signature, &mut b, &mut k).unwrap_or(0);
            let bytes = b[..n]
                .iter()
                .zip(&k[..n])
                .map(|(v, keep)| if *keep { *v } else { 0xcc })
                .collect();
            m.map(anchor.va, bytes);
        }
        m
    }

    /// Writes `bytes` at `va`: pokes them when `va..va + len` is already
    /// mapped (e.g. a shared code arena, [`admit_image`]), maps them
    /// otherwise.
    fn put(m: &mut SparseMemory, va: u32, bytes: Vec<u8>) {
        use crate::memory::EngineMemory as _;
        let mut probe = vec![0u8; bytes.len()];
        if m.read_bytes(va, &mut probe) {
            m.poke_slice(va, &bytes);
        } else {
            m.map(va, bytes);
        }
    }

    /// A writable image holding **every** anchor of `profile` that
    /// `SdAdmit` resolves and patches (core code anchors, hysteresis,
    /// stop-line, bus dispatch, OD persist, §34.4 steering and Super
    /// Cheetah) inside one
    /// `0xcc`-filled code arena, so the hook registry can patch straddling
    /// `E8` call sites through aligned 8-byte blocks (two-phase admit tests).
    #[must_use]
    pub fn admit_image(profile: &BuildProfile) -> SparseMemory {
        const ARENA: u32 = 0x0070_0000;
        const ARENA_LEN: usize = 0x0020_0000;
        let mut m = SparseMemory::new();
        m.map(ARENA, vec![0xcc; ARENA_LEN]);
        for anchor in profile.code {
            let mut b = [0u8; MAX_SIGNATURE];
            let mut k = [false; MAX_SIGNATURE];
            let n = parse_signature(anchor.signature, &mut b, &mut k).unwrap_or(0);
            let bytes = b[..n]
                .iter()
                .zip(&k[..n])
                .map(|(v, keep)| if *keep { *v } else { 0xcc })
                .collect();
            put(&mut m, anchor.va, bytes);
        }
        map_hyst(&mut m, profile);
        map_stopline(&mut m, profile);
        map_bus_dispatch(&mut m, profile);
        map_od_persist(&mut m, profile);
        map_od_steering(&mut m, profile);
        map_speed_mod(&mut m, profile);
        if let Some(l) = profile.car_step {
            map_car_step(&mut m, profile, &l);
        }
        if let Some(l) = profile.fast_step {
            map_fast_step(&mut m, &l);
        }
        m
    }

    /// Maps the §36.19 memo entries of `l` (their verified bytes, the rest
    /// of each function `0xcc`) and the agent call anchors.
    pub fn map_fast_step(m: &mut SparseMemory, l: &super::FastStepLayout) {
        for e in [l.find, l.index, l.erase, l.clear, l.curve] {
            put(m, e.va, e.bytes.to_vec());
        }
        for &(site, callee) in l.agent_calls {
            let mut b = vec![0xE8u8];
            b.extend_from_slice(&super::call_rel32(site, callee).to_le_bytes());
            put(m, site, b);
        }
    }

    /// Maps the car step anchors of `l` (§36.10): slot 37, the `0x7368e0`
    /// prologue with its `+0x29c` displacement, the slot-63 call, the
    /// ceiling load, both constants, the sub-step call and (when captured)
    /// the sub-step prologue. Wildcards become `0xcc`.
    pub fn map_car_step(m: &mut SparseMemory, profile: &BuildProfile, l: &super::CarStepLayout) {
        let Some(class) = profile.classes.get(l.class) else {
            return;
        };
        put(
            m,
            class.vtable + l.slot * 4,
            l.car_step_va.to_le_bytes().to_vec(),
        );
        let sig = |p: &str| {
            let mut b = [0u8; MAX_SIGNATURE];
            let mut k = [false; MAX_SIGNATURE];
            let n = parse_signature(p, &mut b, &mut k).unwrap_or(0);
            b[..n]
                .iter()
                .zip(&k[..n])
                .map(|(v, keep)| if *keep { *v } else { 0xcc })
                .collect::<Vec<u8>>()
        };
        put(m, l.car_step_va, sig(l.car_step_prologue));
        put(m, l.h_disp_va, l.h_offset.to_le_bytes().to_vec());
        put(m, l.cost_call_va, l.cost_call_bytes().to_vec());
        put(m, l.max_load_va, l.max_load_bytes().to_vec());
        put(m, l.max_step_va, l.max_step_bits.to_le_bytes().to_vec());
        put(m, l.min_step_va, l.min_step_bits.to_le_bytes().to_vec());
        put(m, l.substep_call_va, l.substep_call_bytes().to_vec());
        let sub = sig(l.substep_prologue);
        if !sub.is_empty() {
            put(m, l.substep_va, sub);
        }
        // §36.17: the sub-step call sites (`E8 rel32`; #1 and #2 also sit in
        // the prologue, with the same bytes) and the `+0x2bc` displacement.
        for row in l.substep_sites {
            let mut b = vec![0xE8u8];
            b.extend_from_slice(&super::call_rel32(row.site_va, row.callee_va).to_le_bytes());
            put(m, row.site_va, b);
        }
        // §36.21: the leader-gap call, its callee's prologue, FLT_MAX.
        let g = l.leader_gap;
        let mut b = vec![0xE8u8];
        b.extend_from_slice(&super::call_rel32(g.site_va, g.callee_va).to_le_bytes());
        put(m, g.site_va, b);
        put(m, g.callee_va, g.callee_prologue.to_vec());
        put(m, g.flt_max_va, g.flt_max_bits.to_le_bytes().to_vec());
        // §36.23: the horizon readers' calls and callees' first bytes, the
        // find, and the crossing call with its callee.
        let hz = l.horizon;
        for r in hz.readers {
            for &site in r.site_vas {
                let mut b = vec![0xE8u8];
                b.extend_from_slice(&super::call_rel32(site, r.callee_va).to_le_bytes());
                put(m, site, b);
            }
            if let Some(p) = r.callee_prologue {
                put(m, r.callee_va, p.to_vec());
            }
        }
        put(m, hz.find_va, hz.find_bytes.to_vec());
        let c = l.crossing;
        let mut b = vec![0xE8u8];
        b.extend_from_slice(&super::call_rel32(c.site_va, c.callee_va).to_le_bytes());
        put(m, c.site_va, b);
        put(m, c.callee_va, c.callee_prologue.to_vec());
        // §36.39: the lane-pass call; §36.40 the sleep's own calls.
        for x in [
            l.lane_pass,
            l.sleep.follow_lookup,
            l.sleep.lane_lookup,
            l.sleep.intents,
        ] {
            let mut b = vec![0xE8u8];
            b.extend_from_slice(&super::call_rel32(x.site_va, x.callee_va).to_le_bytes());
            put(m, x.site_va, b);
        }
        // §36.41: the delay count's calls; §36.42 the micro step's.
        for x in l
            .delay
            .iter()
            .chain(&super::MICRO_SITES)
            .chain(&super::UNBLOCK_SITES)
            .chain([&super::LOOKAHEAD_SITE])
        {
            let mut b = vec![0xE8u8];
            b.extend_from_slice(&super::call_rel32(x.site_va, x.callee_va).to_le_bytes());
            put(m, x.site_va, b);
        }
        // §36.37: the three stop-line walk calls (and any recorded callee
        // bytes).
        for x in l.head_release.all() {
            let mut b = vec![0xE8u8];
            b.extend_from_slice(&super::call_rel32(x.site_va, x.callee_va).to_le_bytes());
            put(m, x.site_va, b);
            if let Some(p) = x.callee_prologue {
                put(m, x.callee_va, p.to_vec());
            }
        }
        put(
            m,
            l.spawn_wait_disp_va,
            l.spawn_wait_offset.to_le_bytes().to_vec(),
        );
    }

    /// Maps the optional slot-63 target of `profile` into `m`: the vtable
    /// slot holding the original and its prologue (wildcards `0xcc`).
    pub fn map_penalty_writer(m: &mut SparseMemory, profile: &BuildProfile) {
        let Some(pw) = profile.penalty_writer else {
            return;
        };
        put(
            m,
            pw.penalty_writer_slot_va,
            pw.penalty_writer_va.to_le_bytes().to_vec(),
        );
        let mut b = [0u8; MAX_SIGNATURE];
        let mut k = [false; MAX_SIGNATURE];
        let n = parse_signature(pw.prologue_signature, &mut b, &mut k).unwrap_or(0);
        let bytes = b[..n]
            .iter()
            .zip(&k[..n])
            .map(|(v, keep)| if *keep { *v } else { 0xcc })
            .collect();
        put(m, pw.penalty_writer_va, bytes);
    }

    /// Maps the vtable slots the optional hysteresis hook verifies (pool
    /// getter `+0xf4`, candidate lister `+0x1c`); its code anchors are part
    /// of [`image_for`].
    pub fn map_hyst(m: &mut SparseMemory, profile: &BuildProfile) {
        let Some(h) = profile.hyst else {
            return;
        };
        let vehicle = profile.classes.first().map_or(0, |c| c.vtable);
        put(
            m,
            vehicle + h.get_pool_slot_offset,
            h.get_pool_va.to_le_bytes().to_vec(),
        );
        put(
            m,
            h.pool_vtable + h.pool_candidates_slot_offset,
            h.pool_candidates_va.to_le_bytes().to_vec(),
        );
    }
    /// Maps the §30 stuck block the stop-line nudge verifies: the retail
    /// `comiss xmm0, [esi+0x180]` (`0x733a65`), `mov [esp+0x1c], ebp`
    /// (`0x733a6c`), `jb → 0x733ad6` (`0x733a70`) timer test and the
    /// `E8 → FullReplan` at `0x733ad1`.
    pub fn map_stopline(m: &mut SparseMemory, profile: &BuildProfile) {
        let Some(h) = profile.hyst else {
            return;
        };
        let call = h.stuck_replan_call_va;
        let mut win = vec![0x90u8; (call + 5 - h.stuck_check_window_va) as usize];
        let mut test = super::STUCK_CHECK_COMISS.to_vec();
        test.extend_from_slice(&h.agent_stuck_timer_offset.to_le_bytes());
        // Retail 4-byte `mov [esp+0x1c], ebp` between comiss and jb.
        test.extend_from_slice(&[0x89, 0x6c, 0x24, 0x1c]);
        test.extend_from_slice(&[super::STUCK_CHECK_JB, 0x64]);
        win[..test.len()].copy_from_slice(&test);
        let c = (call - h.stuck_check_window_va) as usize;
        win[c] = 0xE8;
        win[c + 1..c + 5].copy_from_slice(&super::call_rel32(call, h.full_replan_va).to_le_bytes());
        put(m, h.stuck_check_window_va, win);
    }

    /// Maps the code and constants `lane_opt` verifies (§27.3 / §28.5): the
    /// `movss` instruction, both `.rdata` floats, the `0x720a60` prologue and
    /// an `E8 → 0x720a60` at every gated call site.
    pub fn map_lane_opt(m: &mut SparseMemory, profile: &BuildProfile) {
        let Some(l) = profile.lane_opt else {
            return;
        };
        let mut insn = super::LANE_VETO_PREFIX.to_vec();
        insn.extend_from_slice(&l.veto_original_operand.to_le_bytes());
        put(m, l.veto_insn_va, insn);
        put(
            m,
            l.veto_original_operand,
            l.veto_original_bits.to_le_bytes().to_vec(),
        );
        put(
            m,
            l.veto_replacement_operand,
            l.veto_replacement_bits.to_le_bytes().to_vec(),
        );
        let mut b = [0u8; MAX_SIGNATURE];
        let mut k = [false; MAX_SIGNATURE];
        let n = parse_signature(super::ENTRY_LANE_PROLOGUE, &mut b, &mut k).unwrap_or(0);
        put(m, l.entry_lane_va, b[..n].to_vec());
        for site in l.gated_call_sites() {
            let mut call = vec![0xE8];
            call.extend_from_slice(&super::call_rel32(site, l.entry_lane_va).to_le_bytes());
            put(m, site, call);
        }
    }

    /// Maps the code and constant Ultra-Cheetah verifies: the 8-aligned
    /// blocks around the 19 clamp bytes (`0x41b4c8..0x41b4e0`, `nop` pad)
    /// and the 8 Cheetah bytes (`0x76d690..0x76d6a0`), `2.0f` at
    /// `0xCF850C`, the `cTransportPipe` vtable slot `0xD27344` holding
    /// `0x7620a0` and its three `6a 64` budget pushes.
    pub fn map_speed_mod(m: &mut SparseMemory, profile: &BuildProfile) {
        let Some(l) = profile.speed_mod else {
            return;
        };
        for (insn, bytes) in [
            (l.clamp_insn_va, &super::SPEED_CLAMP_BYTES[..]),
            (l.cheetah_insn_va, &super::SPEED_CHEETAH_BYTES[..]),
        ] {
            let base = insn & !7;
            let lead = (insn - base) as usize;
            let mut v = vec![0x90u8; (lead + bytes.len()).next_multiple_of(8) + 8];
            v[lead..lead + bytes.len()].copy_from_slice(bytes);
            put(m, base, v);
        }
        put(m, l.two_f32_va, l.two_f32_bits.to_le_bytes().to_vec());
        put(
            m,
            l.pipe_dt_update_vtable_slot,
            l.pipe_dt_update_va.to_le_bytes().to_vec(),
        );
        for va in l.pipe_budget_push_vas {
            put(m, va, super::PIPE_BUDGET_PUSH_BYTES.to_vec());
        }
        put(
            m,
            l.pipe_dt_update_va,
            super::PIPE_DT_UPDATE_PROLOGUE.to_vec(),
        );
        let r = l.pipe_rr;
        for (list, size, at, compute) in [
            (
                r.a,
                &super::PIPE_DEQUE_A_SIZE_BYTES,
                &super::PIPE_DEQUE_A_AT_BYTES,
                &super::PATH_ROUTE_INFO_COMPUTE_BYTES,
            ),
            (
                r.b,
                &super::PIPE_DEQUE_B_SIZE_BYTES,
                &super::PIPE_DEQUE_B_AT_BYTES,
                &super::VEHICLE_PATH_POOL_COMPUTE_BYTES,
            ),
        ] {
            put(m, list.size_va, size.to_vec());
            put(m, list.at_va, at.to_vec());
            put(m, list.route_compute_va, compute.to_vec());
            let mut vt = vec![0u8; 12];
            vt[..4].copy_from_slice(&0x0040_1000u32.to_le_bytes());
            vt[8..12].copy_from_slice(&list.route_compute_va.to_le_bytes());
            put(m, list.route_vtable, vt);
            put(m, list.pool_vtable, 0x0040_1000u32.to_le_bytes().to_vec());
        }
    }

    /// Maps the soft-resolved Phase 3a bus de-clumping anchors of `profile`:
    /// `DispatchToWaypoint` prologue at `0x722130` and the `E8 rel32` +
    /// `test al, al` call site at `0x733df0`.
    pub fn map_bus_dispatch(m: &mut SparseMemory, profile: &BuildProfile) {
        let b = profile.bus;
        let mut buf = [0u8; MAX_SIGNATURE];
        let mut mask = [false; MAX_SIGNATURE];
        let n =
            parse_signature(super::DISPATCH_TO_WAYPOINT_PROLOGUE, &mut buf, &mut mask).unwrap_or(0);
        put(m, b.dispatch_to_waypoint_va, buf[..n].to_vec());
        let n = parse_signature(super::BUS_STOP_CALLSITE_BYTES, &mut buf, &mut mask).unwrap_or(0);
        let mut site = buf[..n].to_vec();
        if site.len() >= 5 {
            site[0] = 0xE8;
            site[1..5].copy_from_slice(
                &super::call_rel32(b.bus_stop_callsite_va, b.dispatch_to_waypoint_va).to_le_bytes(),
            );
        }
        put(m, b.bus_stop_callsite_va, site);
    }

    /// Maps the code sites Phase 3c (`od_persist`, §29.3 / §29.5) verifies:
    /// `SelectKey` (`0x83c570`) prologue and its two car-spawn `E8` call sites
    /// (`0x72a5d8`, `0x72a645`), plus `ReserveStops` (`0x726cc0`) prologue,
    /// its two slot-88 `E8` call sites (`0x7279f3`, `0x727a15`) and the four
    /// `ScanStop` (`0x724b30`) `E8` call sites inside it.
    pub fn map_od_persist(m: &mut SparseMemory, profile: &BuildProfile) {
        let Some(l) = profile.od_persist else {
            return;
        };
        let mut b = [0u8; MAX_SIGNATURE];
        let mut k = [false; MAX_SIGNATURE];
        let n = parse_signature(super::SELECT_KEY_PROLOGUE, &mut b, &mut k).unwrap_or(0);
        put(m, l.select_key_va, b[..n].to_vec());
        for site in l.select_key_call_sites {
            let mut call = vec![0xE8];
            call.extend_from_slice(&super::call_rel32(site, l.select_key_va).to_le_bytes());
            put(m, site, call);
        }
        let n = parse_signature(super::RESERVE_STOPS_PROLOGUE, &mut b, &mut k).unwrap_or(0);
        put(m, l.reserve_stops_va, b[..n].to_vec());
        for site in l.reserve_stops_call_sites {
            let mut call = vec![0xE8];
            call.extend_from_slice(&super::call_rel32(site, l.reserve_stops_va).to_le_bytes());
            put(m, site, call);
        }
        for site in l.scan_stop_call_sites {
            let mut call = vec![0xE8];
            call.extend_from_slice(&super::call_rel32(site, l.scan_stop_va).to_le_bytes());
            put(m, site, call);
        }
        let n = parse_signature(super::SCAN_STOP_PROLOGUE, &mut b, &mut k).unwrap_or(0);
        put(m, l.scan_stop_va, b[..n].to_vec());
    }

    /// Maps the §34.4 steering sites: `PickNext` / `FillSlot` prologues and
    /// the four `FillSlot -> PickNext` `E8` calls ([`map_hyst`] too).
    pub fn map_od_steering(m: &mut SparseMemory, profile: &BuildProfile) {
        let Some(l) = profile.od_persist else {
            return;
        };
        let mut b = [0u8; MAX_SIGNATURE];
        let mut k = [false; MAX_SIGNATURE];
        let n = parse_signature(super::PICK_NEXT_PROLOGUE, &mut b, &mut k).unwrap_or(0);
        put(m, l.pick_next_va, b[..n].to_vec());
        let n = parse_signature(super::FILL_SLOT_PROLOGUE, &mut b, &mut k).unwrap_or(0);
        put(m, l.fill_slot_va, b[..n].to_vec());
        for site in l.fill_slot_pick_next_sites {
            let mut call = vec![0xE8];
            call.extend_from_slice(&super::call_rel32(site, l.pick_next_va).to_le_bytes());
            put(m, site, call);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::SparseMemory;

    #[test]
    fn signatures_parse_with_wildcards() {
        let mut b = [0; MAX_SIGNATURE];
        let mut m = [false; MAX_SIGNATURE];
        assert_eq!(parse_signature("8B ?? 0c", &mut b, &mut m), Some(3));
        assert_eq!((b[0], m[0], m[1], b[2]), (0x8b, true, false, 0x0c));
        assert_eq!(parse_signature("8B 4", &mut b, &mut m), None);
        assert_eq!(parse_signature("", &mut b, &mut m), None);
        assert_eq!(parse_signature("GG", &mut b, &mut m), None);
        for p in PROFILES {
            for a in p.code {
                assert!(
                    parse_signature(a.signature, &mut b, &mut m).is_some(),
                    "{}",
                    a.name
                );
            }
        }
    }

    #[test]
    fn ea_profile_resolves_on_matching_image() {
        let mem = synthetic::image_for(&EA_APP_10_3_6_0);
        let r = resolve_any(PROFILES, &mem).unwrap();
        assert_eq!(r.profile.name, "ea-app-10.3.6.0-cl997255");
        assert_eq!(r.dt_update_slot_addr, 0x00d2_6b84 + 8 * 4);
        assert_eq!(r.dt_update_original, 0x0083_e5a0);
        assert_eq!(r.vehicle_vtable, 0x00d2_6b84);
    }

    #[test]
    fn any_anchor_mismatch_fails_closed() {
        // PE timestamp.
        let mut mem = synthetic::image_for(&EA_APP_10_3_6_0);
        mem.poke(0x0040_0108, 0x1234_5678u32);
        assert_eq!(
            resolve_any(PROFILES, &mem).unwrap_err(),
            ResolveError::UnknownBuild
        );
        assert!(matches!(
            resolve(&EA_APP_10_3_6_0, &mem).unwrap_err(),
            ResolveError::PeMismatch {
                field: "TimeDateStamp",
                ..
            }
        ));

        // LAA flag cleared.
        let mut mem = synthetic::image_for(&EA_APP_10_3_6_0);
        mem.poke(0x0040_0116, 0x0102u16);
        assert_eq!(
            resolve_any(PROFILES, &mem).unwrap_err(),
            ResolveError::LaaMissing
        );

        // Someone else already patched the vtable slot.
        let mut mem = synthetic::image_for(&EA_APP_10_3_6_0);
        mem.poke(0x00d2_6b84 + 32, 0x1000_0000u32);
        assert!(matches!(
            resolve_any(PROFILES, &mem).unwrap_err(),
            ResolveError::Slot { slot: 8, .. }
        ));

        // Code byte changed (e.g. an inline hook by another tool).
        let mut mem = synthetic::image_for(&EA_APP_10_3_6_0);
        mem.poke(0x0083_e5a0, 0xe9u8);
        assert_eq!(
            resolve_any(PROFILES, &mem).unwrap_err(),
            ResolveError::Signature("cTransportVehicle::DtUpdate prologue")
        );

        // Arity anchor: `ret 8` instead of `ret 4`.
        let mut mem = synthetic::image_for(&EA_APP_10_3_6_0);
        mem.poke(0x0083_e67b, 0x08u8);
        assert!(matches!(
            resolve_any(PROFILES, &mem).unwrap_err(),
            ResolveError::Signature(_)
        ));

        // RTTI name.
        let mut mem = synthetic::image_for(&EA_APP_10_3_6_0);
        let col = mem.read_pod::<u32>(0x00d2_6b80).unwrap();
        let td = mem.read_pod::<u32>(col + 12).unwrap();
        mem.poke(td + 8 + 4, b'X');
        assert_eq!(
            resolve_any(PROFILES, &mem).unwrap_err(),
            ResolveError::Rtti(".?AVcTransportVehicle@SC@@")
        );

        // Wildcard bytes may differ.
        let mut mem = synthetic::image_for(&EA_APP_10_3_6_0);
        mem.poke(0x0083_e5a0 + 19, 0x11u8);
        assert!(resolve_any(PROFILES, &mem).is_ok());
    }

    #[test]
    fn incomplete_profile_never_resolves() {
        let mem = SparseMemory::new();
        assert!(matches!(
            resolve(&OPENSCP_RETAIL_2B0AFF52, &mem),
            Err(ResolveError::Incomplete(_))
        ));
        assert_eq!(
            resolve_any(PROFILES, &mem).unwrap_err(),
            ResolveError::UnknownBuild
        );
    }

    #[test]
    fn sha256_hex_matches_known_vector() {
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn penalty_writer_metadata_matches_section_25() {
        let pw = EA_APP_10_3_6_0.penalty_writer.unwrap();
        assert_eq!(pw.status, ProfileStatus::Verified);
        assert_eq!(pw.penalty_writer_slot, 63);
        assert_eq!(pw.penalty_writer_va, 0x0072_10B0);
        assert_eq!(pw.penalty_writer_slot_va, 0x00D2_6C80);
        assert_eq!(
            EA_APP_10_3_6_0.classes[pw.class].vtable + 63 * 4,
            0x00D2_6C80,
            "slot 63 = vtable + 0xFC"
        );
        // `void __thiscall(this)`, plain `ret`.
        assert_eq!(pw.stack_arg_bytes, Some(0));
        assert_eq!(pw.notify_vecs(), [0x188, 0x198]);
        // `{f32 ratio @0; i32 stamp @4; u8 changed @8; pad[3]}`, cursor @0x130.
        assert_eq!(pw.notify_record_stride, 12);
        assert_eq!(pw.notify_ratio_offset, 0x00);
        assert_eq!(pw.notify_stamp_offset, 0x04);
        assert_eq!(pw.notify_changed_offset, 0x08);
        assert_eq!(pw.notify_cursor_offset, 0x130);
        assert!(pw.notify_record_layout_ok());
        let mut b = [0; MAX_SIGNATURE];
        let mut m = [false; MAX_SIGNATURE];
        assert_eq!(
            parse_signature(pw.prologue_signature, &mut b, &mut m),
            Some(23)
        );
        assert_eq!(
            &b[..19],
            &[
                0x55, 0x8B, 0xEC, 0x83, 0xE4, 0xF8, 0x83, 0xEC, 0x40, 0x53, 0x55, 0x56, 0x57, 0x8B,
                0xE9, 0xF3, 0x0F, 0x10, 0x05
            ]
        );
        assert!(m[..19].iter().all(|k| *k) && m[19..23].iter().all(|k| !*k));
        assert!(OPENSCP_RETAIL_2B0AFF52.penalty_writer.is_none());
    }

    #[test]
    fn notify_record_layout_rejects_overlaps() {
        let ok = EA_APP_10_3_6_0.penalty_writer.unwrap();
        for (r, t, c, stride) in [(0, 4, 4, 12), (0, 2, 8, 12), (0, 4, 12, 12), (0, 9, 8, 12)] {
            let bad = PenaltyWriterLayout {
                notify_ratio_offset: r,
                notify_stamp_offset: t,
                notify_changed_offset: c,
                notify_record_stride: stride,
                ..ok
            };
            assert!(!bad.notify_record_layout_ok(), "{r} {t} {c} {stride}");
        }
        let zero = PenaltyWriterLayout {
            notify_record_stride: 0,
            ..ok
        };
        assert!(!zero.notify_record_layout_ok());
    }

    #[test]
    fn penalty_writer_resolves_only_when_verified_unpatched_and_prologue_matches() {
        let mut mem = synthetic::image_for(&EA_APP_10_3_6_0);
        synthetic::map_penalty_writer(&mut mem, &EA_APP_10_3_6_0);
        // The shipped §25 layout resolves against the live slot + prologue.
        let r = resolve_penalty_writer(&EA_APP_10_3_6_0, &mem).unwrap();
        assert_eq!(r.slot_addr, 0x00D2_6C80);
        assert_eq!(r.original, 0x0072_10B0);
        assert_eq!(r.stack_arg_bytes, 0);
        assert_eq!(r.layout.notify_changed_offset, 0x08);
        // The main profile still resolves: slot 63 is not a hard anchor.
        assert!(resolve(&EA_APP_10_3_6_0, &mem).is_ok());

        // Relocated `movss` operand ([0xD84CDC]) is wildcarded.
        mem.poke(PENALTY_WRITER_VA + 19, 0x00D8_4CDCu32);
        assert!(resolve_penalty_writer(&EA_APP_10_3_6_0, &mem).is_ok());

        // Inline-patched prologue (`jmp rel32` by another tool): fail closed.
        mem.poke(PENALTY_WRITER_VA, 0xE9u8);
        assert_eq!(
            resolve_penalty_writer(&EA_APP_10_3_6_0, &mem),
            Err(ResolveError::Signature(
                "cTransportVehicle slot 63 penalty writer prologue"
            ))
        );
        mem.poke(PENALTY_WRITER_VA, 0x55u8);
        // A changed non-wildcard byte deeper in (`sub esp,0x40` → 0x48).
        mem.poke(PENALTY_WRITER_VA + 8, 0x48u8);
        assert!(matches!(
            resolve_penalty_writer(&EA_APP_10_3_6_0, &mem),
            Err(ResolveError::Signature(_))
        ));
        mem.poke(PENALTY_WRITER_VA + 8, 0x40u8);
        assert!(resolve_penalty_writer(&EA_APP_10_3_6_0, &mem).is_ok());

        // Prologue not mapped: fail closed.
        let mut bare = synthetic::image_for(&EA_APP_10_3_6_0);
        bare.map_zeroed(PENALTY_WRITER_SLOT_VA, 4);
        bare.poke(PENALTY_WRITER_SLOT_VA, PENALTY_WRITER_VA);
        assert_eq!(
            resolve_penalty_writer(&EA_APP_10_3_6_0, &bare),
            Err(ResolveError::Unreadable(PENALTY_WRITER_VA))
        );

        // Someone else patched slot 63: fail closed.
        mem.poke(PENALTY_WRITER_SLOT_VA, 0x1234_5678u32);
        assert!(matches!(
            resolve_penalty_writer(&EA_APP_10_3_6_0, &mem),
            Err(ResolveError::Slot {
                slot: 63,
                found: 0x1234_5678,
                ..
            })
        ));
        mem.poke(PENALTY_WRITER_SLOT_VA, PENALTY_WRITER_VA);

        // Unknown ABI or unverified status: fail closed.
        static NO_ABI: BuildProfile = {
            let mut p = EA_APP_10_3_6_0;
            if let Some(pw) = &mut p.penalty_writer {
                pw.stack_arg_bytes = Some(8);
            }
            p
        };
        assert!(matches!(
            resolve_penalty_writer(&NO_ABI, &mem),
            Err(ResolveError::Incomplete(_))
        ));
        static UNVERIFIED: BuildProfile = {
            let mut p = EA_APP_10_3_6_0;
            if let Some(pw) = &mut p.penalty_writer {
                pw.status = ProfileStatus::Incomplete("test");
            }
            p
        };
        assert_eq!(
            resolve_penalty_writer(&UNVERIFIED, &mem),
            Err(ResolveError::Incomplete("test"))
        );
        // Overlapping record fields: fail closed.
        static BAD_RECORD: BuildProfile = {
            let mut p = EA_APP_10_3_6_0;
            if let Some(pw) = &mut p.penalty_writer {
                pw.notify_changed_offset = 4;
            }
            p
        };
        assert_eq!(
            resolve_penalty_writer(&BAD_RECORD, &mem),
            Err(ResolveError::BadPattern("notify record layout"))
        );
        assert_eq!(
            resolve_penalty_writer(&OPENSCP_RETAIL_2B0AFF52, &mem),
            Err(ResolveError::NoHookTarget)
        );
    }

    #[test]
    fn hyst_layout_matches_sections_27_28() {
        let h = EA_APP_10_3_6_0.hyst.unwrap();
        assert_eq!(h.status, ProfileStatus::Verified);
        assert_eq!(
            (h.enter_link_va, h.shift_refill_va, h.full_replan_va),
            (0x0072_e4e0, 0x0072_95e0, 0x0072_94b0)
        );
        assert_eq!(h.call_sites(), [0x0072_e670, 0x0072_ae32]);
        // §28.4 bytes: e8 6b af ff ff / e8 a9 e7 ff ff, both → 0x7295e0.
        assert_eq!(call_rel32(0x0072_e670, 0x0072_95e0), 0xffff_af6b);
        assert_eq!(call_rel32(0x0072_ae32, 0x0072_95e0), 0xffff_e7a9);
        assert_eq!((h.get_pool_slot_offset, h.get_pool_va), (0xf4, 0x0073_3760));
        assert_eq!(
            (h.pool_candidates_slot_offset, h.pool_candidates_va),
            (0x1c, 0x0089_eed0)
        );
        assert_eq!(h.pool_vtable, EA_APP_10_3_6_0.classes[1].vtable);
        assert_eq!(
            (h.rec92_owner_offset, h.rec92_vec_offset, h.rec92_stride),
            (0x0c, 0x14, 0x5c)
        );
        assert_eq!(
            (h.rec92_pool_key_offset, h.req_trans_idx_offset),
            (0x30, 0x10)
        );
        assert_eq!(h.agent_flags_offset, 0x40);
        assert_eq!(
            h.vehicle_handler_offset,
            EA_APP_10_3_6_0.transport.handler_id
        );
        assert_eq!(h.agent_flags_skip_mask, 0x0050_0800 | 0x2_0000);
        assert_eq!((h.path_entry(0), h.path_entry(1)), (0x9c, 0xa0));
        assert_eq!(h.path_entry(1) + h.agent_path_ctrl_offset, 0xa2);
        assert_eq!(
            h.agent_waypoint_queue_offset,
            EA_APP_10_3_6_0.bus.agent_queue_offset
        );
        assert_eq!(h.waypoint_item_key_offset, 4);
        assert_eq!(h.pool_g_slots, [0xcc, 0xdc]);
        assert_eq!((h.pool_g_stride, h.pool_g_value_offset), (16, 8));
        // The call sites are also hard profile anchors (byte-exact).
        for (va, sig) in [
            (0x0072_e670, CALL_SITE_ENTER_LINK_BYTES),
            (0x0072_ae32, CALL_SITE_OVERSHOOT_BYTES),
            (0x0072_e4e0, ENTER_LINK_PROLOGUE),
            (0x0072_95e0, SHIFT_REFILL_PROLOGUE),
            (0x0072_94b0, FULL_REPLAN_PROLOGUE),
        ] {
            assert!(
                EA_APP_10_3_6_0
                    .code
                    .iter()
                    .any(|a| a.va == va && a.signature == sig),
                "{va:#x}"
            );
        }
        assert!(OPENSCP_RETAIL_2B0AFF52.hyst.is_none());
    }

    #[test]
    fn stopline_layout_matches_section_30_and_ab_day_bench() {
        let h = EA_APP_10_3_6_0.hyst.unwrap();
        // ab_day_bench.py metrics v2: buckets [+0x1d4], count [+0x1d8],
        // node {u32 key, agent at +4 (vtable 0xd26b20), next at +0x1dc}.
        assert_eq!(
            (
                h.agent_map_offset,
                h.agent_map_buckets_offset,
                h.agent_map_bucket_count_offset
            ),
            (0x1d0, 0x1d4, 0x1d8)
        );
        assert_eq!(
            (h.agent_node_value_offset, h.agent_node_next_offset),
            (4, 0x1dc)
        );
        assert_eq!(h.agent_vtable, 0x00d2_6b20);
        assert_eq!(
            (h.agent_speed_offset, h.agent_stuck_timer_offset),
            (0x15c, 0x180)
        );
        assert_eq!(h.stuck_timer_rearm(), 5.0);
        assert_eq!(
            (h.agent_timer_hold_offset, h.agent_timer_hold_mask),
            (0x1d4, 2)
        );
        assert_eq!(h.stopline_skip_mask, 0x0052_0c00 | 0x10_0000);
        assert_eq!(
            h.stopline_skip_mask & h.agent_flags_skip_mask,
            h.agent_flags_skip_mask,
            "every link-entry gate also gates the nudge"
        );
        assert_eq!(h.stopline_skip_mask & !h.agent_flags_skip_mask, 0x400);
        assert_eq!(h.stopline_line_flags, 0x380);
        assert_eq!(
            (h.stuck_check_window_va, h.stuck_replan_call_va),
            (0x0073_3a65, 0x0073_3ad1)
        );
        // §30.1: e8 da 59 ff ff at 0x733ad1 → FullReplan 0x7294b0.
        assert_eq!(call_rel32(0x0073_3ad1, h.full_replan_va), 0xffff_59da);
    }

    #[test]
    fn stopline_resolves_only_on_the_stuck_block() {
        let mut mem = synthetic::image_for(&EA_APP_10_3_6_0);
        assert!(matches!(
            resolve_stopline(&EA_APP_10_3_6_0, &mem),
            Err(ResolveError::Unreadable(_))
        ));
        synthetic::map_stopline(&mut mem, &EA_APP_10_3_6_0);
        let h = resolve_stopline(&EA_APP_10_3_6_0, &mem).unwrap();
        assert_eq!(Some(h), EA_APP_10_3_6_0.hyst);
        // Retail stuck block bytes at 0x733a65: comiss + mov [esp+0x1c],ebp + jb +0x64 → 0x733ad6.
        let mut b = [0u8; 13];
        assert!(mem.read_bytes(0x0073_3a65, &mut b));
        assert_eq!(
            b,
            [
                0x0f, 0x2f, 0x86, 0x80, 0x01, 0x00, 0x00, 0x89, 0x6c, 0x24, 0x1c, 0x72, 0x64
            ]
        );
        // Adjacent comiss+jb anywhere else in the window (same target) is also fine.
        let mut moved = synthetic::image_for(&EA_APP_10_3_6_0);
        synthetic::map_stopline(&mut moved, &EA_APP_10_3_6_0);
        moved.poke(0x0073_3a65, [0x90u8; 13]);
        moved.poke(
            0x0073_3a69,
            [0x0fu8, 0x2f, 0x86, 0x80, 0x01, 0x00, 0x00, 0x72, 0x64],
        );
        assert!(resolve_stopline(&EA_APP_10_3_6_0, &moved).is_ok());
        type Patch = fn(&mut SparseMemory);
        let bad: [(&str, Patch, &str); 4] = [
            (
                "call opcode",
                |m| m.poke(0x0073_3ad1, 0xe9u8),
                "stuck block FullReplan callsite",
            ),
            (
                "call target",
                |m| m.poke(0x0073_3ad2, 0xffff_59dbu32),
                "stuck block FullReplan callsite",
            ),
            (
                "jb target",
                |m| m.poke(0x0073_3a71, 0x60u8),
                "stuck block timer test",
            ),
            (
                "timer offset",
                |m| m.poke(0x0073_3a68, 0x184u32),
                "stuck block timer test",
            ),
        ];
        for (name, patch, want) in bad {
            let mut m = synthetic::image_for(&EA_APP_10_3_6_0);
            synthetic::map_stopline(&mut m, &EA_APP_10_3_6_0);
            patch(&mut m);
            assert_eq!(
                resolve_stopline(&EA_APP_10_3_6_0, &m),
                Err(ResolveError::Signature(want)),
                "{name}"
            );
        }
        assert_eq!(
            resolve_stopline(&OPENSCP_RETAIL_2B0AFF52, &mem),
            Err(ResolveError::NoHookTarget)
        );
    }

    #[test]
    fn hyst_resolves_only_on_exact_bytes_and_slots() {
        let mut mem = synthetic::image_for(&EA_APP_10_3_6_0);
        assert!(matches!(
            resolve_hyst(&EA_APP_10_3_6_0, &mem),
            Err(ResolveError::Unreadable(_))
        ));
        synthetic::map_hyst(&mut mem, &EA_APP_10_3_6_0);
        let r = resolve_hyst(&EA_APP_10_3_6_0, &mem).unwrap();
        assert_eq!(r.call_sites, [0x0072_e670, 0x0072_ae32]);
        assert_eq!(r.original, 0x0072_95e0);
        assert_eq!(r.vehicle_vtable, 0x00d2_6b84);
        assert!(resolve(&EA_APP_10_3_6_0, &mem).is_ok());

        // Exact call-site bytes (and the main profile anchor fails too).
        let mut bytes = [0u8; 5];
        assert!(mem.read_bytes(0x0072_e670, &mut bytes));
        assert_eq!(bytes, [0xe8, 0x6b, 0xaf, 0xff, 0xff]);
        assert!(mem.read_bytes(0x0072_ae32, &mut bytes));
        assert_eq!(bytes, [0xe8, 0xa9, 0xe7, 0xff, 0xff]);
        mem.poke(0x0072_ae33, 0x1234_5678u32);
        assert_eq!(
            resolve_hyst(&EA_APP_10_3_6_0, &mem),
            Err(ResolveError::Signature(
                "AdvanceAlongPath ShiftRefill callsite"
            ))
        );
        assert_eq!(
            resolve(&EA_APP_10_3_6_0, &mem).unwrap_err(),
            ResolveError::Signature("AdvanceAlongPath ShiftRefill callsite")
        );
        mem.poke(0x0072_ae33, 0xffff_e7a9u32);
        mem.poke(0x0072_e670, 0xe9u8);
        assert_eq!(
            resolve_hyst(&EA_APP_10_3_6_0, &mem),
            Err(ResolveError::Signature("EnterLink ShiftRefill callsite"))
        );
        mem.poke(0x0072_e670, 0xe8u8);
        mem.poke(0x0072_95e0, 0xe9u8);
        assert_eq!(
            resolve_hyst(&EA_APP_10_3_6_0, &mem),
            Err(ResolveError::Signature(
                "cTransportVehicle::ShiftRefill prologue"
            ))
        );
        mem.poke(0x0072_95e0, 0x83u8);
        assert!(resolve_hyst(&EA_APP_10_3_6_0, &mem).is_ok());

        // Pool getter / candidate lister slots.
        mem.poke(0x00d2_6b84 + 0xf4, 0x1111_1111u32);
        assert!(matches!(
            resolve_hyst(&EA_APP_10_3_6_0, &mem),
            Err(ResolveError::Slot { slot: 61, .. })
        ));
        mem.poke(0x00d2_6b84 + 0xf4, GET_POOL_VA);
        mem.poke(0x00d2_6b3c + 0x1c, 0x2222_2222u32);
        assert!(matches!(
            resolve_hyst(&EA_APP_10_3_6_0, &mem),
            Err(ResolveError::Slot { slot: 7, .. })
        ));
        mem.poke(0x00d2_6b3c + 0x1c, POOL_CANDIDATES_VA);
        assert!(resolve_hyst(&EA_APP_10_3_6_0, &mem).is_ok());

        static UNVERIFIED: BuildProfile = {
            let mut p = EA_APP_10_3_6_0;
            if let Some(h) = &mut p.hyst {
                h.status = ProfileStatus::Incomplete("test");
            }
            p
        };
        assert_eq!(
            resolve_hyst(&UNVERIFIED, &mem),
            Err(ResolveError::Incomplete("test"))
        );
        assert_eq!(
            resolve_hyst(&OPENSCP_RETAIL_2B0AFF52, &mem),
            Err(ResolveError::NoHookTarget)
        );
    }

    #[test]
    fn lane_opt_layout_matches_sections_27_28() {
        let l = EA_APP_10_3_6_0.lane_opt.unwrap();
        assert_eq!(l.status, ProfileStatus::Verified);
        assert_eq!(
            (l.veto_insn_va, l.veto_operand_va),
            (0x0073_1e78, 0x0073_1e7c)
        );
        assert_eq!(
            (l.veto_original_operand, l.veto_replacement_operand),
            (0x00d2_2dd0, 0x00d2_13c8)
        );
        assert_eq!(f32::from_bits(l.veto_original_bits), 200.0);
        assert_eq!(f32::from_bits(l.veto_replacement_bits), 35.0);
        assert_eq!(l.entry_lane_va, 0x0072_0a60);
        assert!(l.entry_lane_va.is_multiple_of(8));
        assert_eq!(
            l.gated_call_sites(),
            [
                0x0073_3c32,
                0x0073_47b2,
                0x0072_2e6a,
                0x0072_e570,
                0x0072_bb0f,
                0x0072_bf2f,
                0x0072_c4d6,
                0x0072_c5e0
            ],
            "§28.5 call sites"
        );
        assert_eq!(
            (l.path_entry(0), l.path_entry(1) + l.agent_path_turn_offset),
            (0x9c, 0xa3)
        );
        assert_eq!(l.agent_cur_lane_offset, 0x1d2);
        assert_eq!(l.freeze_flag_mask, (1 << 8) | (1 << 9));
        assert_eq!(l.lot_pullout_flag, 1 << 17);
        assert_eq!(l.link_records_offset, EA_APP_10_3_6_0.transport.link_loads);
        assert_eq!(l.graph_ptr_offset, EA_APP_10_3_6_0.transport.graph_ptr);
        assert_eq!(l.graph_lengths_offset, EA_APP_10_3_6_0.graph.lengths);
        assert_eq!(
            l.vehicle_handler_offset,
            EA_APP_10_3_6_0.transport.handler_id
        );
        assert_eq!(
            (l.link_record_stride, l.link_record_dir_vecs),
            (0x38, [0x18, 0x28])
        );
        assert_eq!(
            core::mem::size_of::<crate::mirror::VehicleOnLink>() as u32,
            l.vehicle_entry_stride
        );
        assert_eq!((l.lane_geom_offset, l.lane_geom_stride), (0x21c, 0x4c));
        // Not a hard anchor: a lane_opt byte mismatch never blocks v4.2a.
        for va in [l.veto_insn_va, l.entry_lane_va] {
            assert!(!EA_APP_10_3_6_0.code.iter().any(|a| a.va == va), "{va:#x}");
        }
        assert!(OPENSCP_RETAIL_2B0AFF52.lane_opt.is_none());
    }

    #[test]
    fn lane_opt_resolves_only_on_exact_bytes_and_never_blocks_core() {
        let mut mem = synthetic::image_for(&EA_APP_10_3_6_0);
        synthetic::map_hyst(&mut mem, &EA_APP_10_3_6_0);
        assert!(matches!(
            resolve_lane_opt(&EA_APP_10_3_6_0, &mem),
            Err(ResolveError::Unreadable(_))
        ));
        synthetic::map_lane_opt(&mut mem, &EA_APP_10_3_6_0);
        let r = resolve_lane_opt(&EA_APP_10_3_6_0, &mem).unwrap();
        assert_eq!(
            r.entry_stolen,
            [0x53, 0x55, 0x56, 0x57, 0x8b, 0x7c, 0x24, 0x14]
        );
        assert_eq!(r.vehicle_vtable, 0x00d2_6b84);

        type Poke = fn(&mut SparseMemory);
        let cases: [(&str, Poke, ResolveError); 6] = [
            (
                "movsd instead of movss",
                |m| m.poke(0x0073_1e78, 0xf2u8),
                ResolveError::Signature("lane-change veto movss operand"),
            ),
            (
                "operand already patched",
                |m| m.poke(0x0073_1e7c, 0x00d2_13c8u32),
                ResolveError::Signature("lane-change veto movss operand"),
            ),
            (
                "35.0f constant missing",
                |m| m.poke(0x00d2_13c8, 36.0f32),
                ResolveError::Signature("lane-change veto 35.0f constant"),
            ),
            (
                "200.0f constant changed",
                |m| m.poke(0x00d2_2dd0, 150.0f32),
                ResolveError::Signature("lane-change veto 200.0f constant"),
            ),
            (
                "foreign detour on 0x720a60",
                |m| m.poke(0x0072_0a60, 0xe9u8),
                ResolveError::Signature("entry-lane function prologue"),
            ),
            (
                "freeze call site retargeted",
                |m| m.poke(0x0072_2e6b, 0x1111_1111u32),
                ResolveError::Signature("entry-lane gated call site"),
            ),
        ];
        for (name, poke, want) in cases {
            let mut m = mem.clone();
            poke(&mut m);
            assert_eq!(resolve_lane_opt(&EA_APP_10_3_6_0, &m), Err(want), "{name}");
            // v4.2a still resolves: lane_opt fails closed on its own.
            assert!(resolve(&EA_APP_10_3_6_0, &m).is_ok(), "{name}");
            assert!(resolve_hyst(&EA_APP_10_3_6_0, &m).is_ok(), "{name}");
        }
        static UNVERIFIED: BuildProfile = {
            let mut p = EA_APP_10_3_6_0;
            if let Some(l) = &mut p.lane_opt {
                l.status = ProfileStatus::Incomplete("test");
            }
            p
        };
        assert_eq!(
            resolve_lane_opt(&UNVERIFIED, &mem),
            Err(ResolveError::Incomplete("test"))
        );
        assert_eq!(
            resolve_lane_opt(&OPENSCP_RETAIL_2B0AFF52, &mem),
            Err(ResolveError::NoHookTarget)
        );
    }

    #[test]
    fn speed_mod_layout_matches_re_spec() {
        let l = EA_APP_10_3_6_0.speed_mod.unwrap();
        assert_eq!(l, SpeedModLayout::EA_10_3_6_0);
        assert_eq!(l.status, ProfileStatus::Verified);
        assert_eq!(
            (l.clamp_insn_va, l.cheetah_insn_va),
            (0x0041_b4c9, 0x0076_d697)
        );
        assert_eq!(
            l.operand_vas(),
            [SPEED_CLAMP_OPERAND_VA, SPEED_CHEETAH_OPERAND_VA]
        );
        assert_eq!(l.operand_vas(), [0x0041_b4cd, 0x0076_d69b]);
        // 0x41b4cd straddles 0x41b4d0; 0x76d69b sits at offset 3 of 0x76d698.
        assert!(!crate::hooks::rel32_fits_atomic_block(0x0041_b4cd));
        assert!(crate::hooks::rel32_fits_atomic_block(0x0076_d69b));
        assert_eq!(f32::from_bits(l.two_f32_bits), 2.0);
        assert_eq!(l.two_f32_va, 0x00cf_850c);
        assert_eq!(
            SPEED_CLAMP_BYTES,
            [
                0xf3, 0x0f, 0x10, 0x05, 0x0c, 0x85, 0xcf, 0x00, 0xf3, 0x0f, 0x10, 0x8e, 0x84, 0x01,
                0x00, 0x00, 0x0f, 0x2f, 0xc8
            ]
        );
        assert_eq!(
            SPEED_CHEETAH_BYTES,
            [0xf3, 0x0f, 0x10, 0x0d, 0x0c, 0x85, 0xcf, 0x00]
        );
        assert_eq!(SPEED_CLAMP_BYTES[..4], SPEED_CLAMP_PREFIX);
        assert_eq!(SPEED_CHEETAH_BYTES[..4], SPEED_CHEETAH_PREFIX);
        assert_eq!(
            (l.app_singleton_va, l.app_vtable),
            (0x00e4_ff44, 0x00cf_9730)
        );
        assert_eq!((l.app_pause_offset, l.app_speed_offset), (0x180, 0x184));
        // §36.6 [V]: cTransportPipe::DtUpdate(dt) at 0xD27324 slot 8.
        assert_eq!(
            (l.pipe_dt_update_vtable_slot, l.pipe_dt_update_va),
            (0x00d2_7344, 0x0076_20a0)
        );
        assert!(l.pipe_dt_update_vtable_slot.is_multiple_of(4));
        assert_eq!(
            l.pipe_budget_push_vas,
            [0x0076_211f, 0x0076_217d, 0x0076_21b6]
        );
        assert_eq!(PIPE_BUDGET_PUSH_BYTES, [0x6a, 0x64]);
        // Adaptive Super Cheetah round-robin replay (0x7620ab..0x76217f).
        let r = l.pipe_rr;
        assert_eq!(r, PipeRrLayout::EA_10_3_6_0);
        assert_eq!(r.pipe_vtable + 8 * 4, l.pipe_dt_update_vtable_slot);
        assert_eq!(
            (r.net_offset, r.pipe_version_offset, r.net_version_offset),
            (0x50, 0x120, 0x12c)
        );
        assert_eq!(
            (r.refresh_va, r.route_offset, r.route_budget),
            (0x0075_9db0, 0x160, 100)
        );
        assert_eq!(
            (
                r.a.deque_offset,
                r.a.head_offset,
                r.a.tail_offset,
                r.a.cursor_offset
            ),
            (0x64, 0x6c, 0x7c, 0x90)
        );
        assert_eq!(
            (
                r.b.deque_offset,
                r.b.head_offset,
                r.b.tail_offset,
                r.b.cursor_offset
            ),
            (0x94, 0x9c, 0xac, 0xc0)
        );
        assert_eq!(
            (r.a.size_va, r.a.at_va, r.b.size_va, r.b.at_va),
            (0x0075_9e10, 0x0075_9e60, 0x0075_9eb0, 0x0075_9f00)
        );
        assert_eq!(
            (r.a.pool_vtable, r.a.route_vtable, r.a.route_compute_va),
            (0x00d2_72c0, 0x00d2_5044, 0x00c2_c370)
        );
        assert_eq!(
            (r.b.pool_vtable, r.b.route_vtable, r.b.route_compute_va),
            (0x00d2_72ec, 0x00d2_6b3c, 0x0089_f480)
        );
        // operator[] A / B share their first 15 bytes: all 24 are checked.
        assert_eq!(PIPE_DEQUE_A_AT_BYTES[..15], PIPE_DEQUE_B_AT_BYTES[..15]);
        assert_ne!(PIPE_DEQUE_A_AT_BYTES, PIPE_DEQUE_B_AT_BYTES);
        assert_eq!(PIPE_DT_UPDATE_PROLOGUE[..3], [0x55, 0x8b, 0xec]);
        // Not a hard anchor: a speed-mod mismatch never blocks the runtime.
        for va in [l.clamp_insn_va, l.cheetah_insn_va] {
            assert!(!EA_APP_10_3_6_0.code.iter().any(|a| a.va == va), "{va:#x}");
        }
        assert!(OPENSCP_RETAIL_2B0AFF52.speed_mod.is_none());
    }

    /// The shipped car step layout (every anchor `[V]`, §36.10).
    pub(crate) fn car_step_test_layout() -> CarStepLayout {
        CarStepLayout::EA_10_3_6_0
    }

    #[test]
    fn car_step_layout_matches_re_spec() {
        let l = CarStepLayout::EA_10_3_6_0;
        let vt = EA_APP_10_3_6_0.classes[0].vtable;
        assert_eq!(vt, 0x00d2_6b84);
        assert_eq!(vt + l.slot * 4, 0x00d2_6c18, "slot 37");
        assert_eq!((l.slot_va, l.car_step_va), (0x00d2_6c18, 0x0073_68e0));
        assert_eq!(l.cost_slot_offset, 0xfc, "slot 63 = vtable + 0xFC");
        assert_eq!(vt + l.cost_slot_offset, PENALTY_WRITER_SLOT_VA);
        assert_eq!((l.h_offset, l.last_h_offset), (0x29c, 0x2a0));
        // The prologue ends with `movss [esi+disp32]` at 0x7368f5.
        assert_eq!(l.h_disp_va, l.car_step_va + 25);
        let mut b = [0u8; MAX_SIGNATURE];
        let mut k = [false; MAX_SIGNATURE];
        assert_eq!(
            parse_signature(l.car_step_prologue, &mut b, &mut k),
            Some(25)
        );
        assert!(k[..25].iter().all(|x| *x), "no wildcard in the [V] bytes");
        assert_eq!(&b[21..25], &[0xF3, 0x0F, 0x11, 0x86]);
        assert_eq!(
            l.cost_call_bytes(),
            [0x8B, 0x06, 0x8B, 0x90, 0xFC, 0x00, 0x00, 0x00, 0xFF, 0xD2]
        );
        assert_eq!(l.cost_call_va + 10, l.max_load_va, "0x736901 -> 0x73690b");
        assert_eq!(
            l.max_load_bytes(),
            [0xF3, 0x0F, 0x10, 0x0D, 0xA8, 0x51, 0xD8, 0x00]
        );
        assert_eq!(
            l.substep_call_bytes(),
            [0x8B, 0xCE, 0xE8, 0x39, 0xF7, 0xFF, 0xFF],
            "0x736947 + rel32 == 0x736080"
        );
        assert_eq!(f32::from_bits(l.max_step_bits), 0.1);
        assert_eq!(
            f32::from_bits(l.min_step_bits),
            crate::car_step::ENGINE_MIN_STEP
        );
        assert_eq!(f32::from_bits(l.min_step_bits), 2f32.powi(-16));
        assert_eq!(EA_APP_10_3_6_0.car_step, Some(l));
        assert_eq!(OPENSCP_RETAIL_2B0AFF52.car_step, None);
        // The sub-step's leading bytes: 22 `[V]` bytes, no wildcard, and
        // the `call rel32` at +15 lands on its first callee `0x71e920`.
        assert_eq!(
            parse_signature(CAR_SUBSTEP_PROLOGUE, &mut b, &mut k),
            Some(22)
        );
        assert!(k[..22].iter().all(|x| *x));
        assert_eq!(&b[..3], &[0x55, 0x8B, 0xEC]);
        assert_eq!(b[15], 0xE8);
        let rel = u32::from_le_bytes([b[16], b[17], b[18], b[19]]);
        assert_eq!((CAR_SUBSTEP_VA + 20).wrapping_add(rel), 0x0071_e920);
        assert_eq!(l.substep_prologue, CAR_SUBSTEP_PROLOGUE);
    }

    #[test]
    fn car_step_resolves_only_on_exact_bytes_and_never_without_the_substep_prologue() {
        let p = &EA_APP_10_3_6_0;
        let mut mem = synthetic::image_for(p);
        let l = car_step_test_layout();
        synthetic::map_car_step(&mut mem, p, &l);
        // Without the sub-step bytes nothing resolves, even on a perfect
        // image; the shipped layout carries them.
        let blank = CarStepLayout {
            substep_prologue: "",
            ..l
        };
        assert!(matches!(
            resolve_car_step_layout(p, &blank, &mem),
            Err(ResolveError::Incomplete(_))
        ));
        assert!(resolve_car_step(p, &mem).is_ok());
        assert!(matches!(
            resolve_car_step(&OPENSCP_RETAIL_2B0AFF52, &mem),
            Err(ResolveError::NoHookTarget)
        ));
        let r = resolve_car_step_layout(p, &l, &mem).unwrap();
        assert_eq!((r.slot_addr, r.original), (0x00d2_6c18, 0x0073_68e0));
        assert_eq!((r.vehicle_vtable, r.handler_offset), (0x00d2_6b84, 0x30));
        assert_eq!(r.car_handler, 0x54AB_DF8C);
        // Core resolution is untouched by the optional target.
        assert!(resolve(p, &mem).is_ok());

        type Poke = fn(&mut SparseMemory);
        let cases: [(&str, Poke, ResolveError); 11] = [
            (
                "slot 37 already hooked",
                |m| m.poke(0x00d2_6c18, 0x1000_4000u32),
                ResolveError::Slot {
                    class: ".?AVcTransportVehicle@SC@@",
                    slot: 37,
                    expected: 0x0073_68e0,
                    found: 0x1000_4000,
                },
            ),
            (
                "prologue byte changed",
                |m| m.poke(0x0073_68e9, 0x2fu8),
                ResolveError::Signature("cTransportVehicle slot 37 car step prologue"),
            ),
            (
                "entry detoured",
                |m| m.poke(0x0073_68e0, 0xe9u8),
                ResolveError::Signature("cTransportVehicle slot 37 car step prologue"),
            ),
            (
                "h field moved",
                |m| m.poke(0x0073_68f9, 0x2a0u32),
                ResolveError::Signature("car step h field +0x29c"),
            ),
            (
                "slot 63 call reads another slot",
                |m| m.poke(0x0073_6905, 0x100u32),
                ResolveError::Signature("car step slot-63 call"),
            ),
            (
                "ceiling load changed",
                |m| m.poke(0x0073_690e, 0x05u8),
                ResolveError::Signature("car step 0.1 ceiling load"),
            ),
            (
                "ceiling constant changed",
                |m| m.poke(0x00d8_51a8, 0.2f32),
                ResolveError::Signature("car step 0.1 ceiling constant"),
            ),
            (
                "floor constant changed",
                |m| m.poke(0x00d2_6ab4, 1.0e-4f32),
                ResolveError::Signature("car step 2^-16 floor constant"),
            ),
            (
                "sub-step call redirected",
                |m| m.poke(0x0073_6943, 0x1234_5678u32),
                ResolveError::Signature("car step sub-step call"),
            ),
            (
                "sub-step call through another register",
                |m| m.poke(0x0073_6941, 0xcfu8),
                ResolveError::Signature("car step sub-step call"),
            ),
            (
                "sub-step prologue differs",
                |m| m.poke(0x0073_6080, 0xc3u8),
                ResolveError::Signature("car sub-step 0x736080 prologue"),
            ),
        ];
        for (name, poke, want) in cases {
            let mut m = synthetic::image_for(p);
            synthetic::map_car_step(&mut m, p, &l);
            poke(&mut m);
            assert_eq!(resolve_car_step_layout(p, &l, &m), Err(want), "{name}");
        }
        // Unmapped sub-step / slot: unreadable, fail closed.
        let mut bare = synthetic::image_for(p);
        assert!(matches!(
            resolve_car_step_layout(p, &l, &bare),
            Err(ResolveError::Unreadable(0x00d2_6c18))
        ));
        // Everything mapped except the sub-step's own bytes.
        synthetic::map_car_step(&mut bare, p, &blank);
        assert!(matches!(
            resolve_car_step_layout(p, &l, &bare),
            Err(ResolveError::Unreadable(0x0073_6080))
        ));
        // A wrong slot index or an incomplete status never resolves.
        let wrong = CarStepLayout { slot: 38, ..l };
        assert!(matches!(
            resolve_car_step_layout(p, &wrong, &mem),
            Err(ResolveError::Slot { .. })
        ));
        let inc = CarStepLayout {
            status: ProfileStatus::Incomplete("test"),
            ..l
        };
        assert_eq!(
            resolve_car_step_layout(p, &inc, &mem),
            Err(ResolveError::Incomplete("test"))
        );
    }

    #[test]
    fn speed_mod_resolves_only_on_exact_bytes_and_never_blocks_core() {
        let mut mem = synthetic::image_for(&EA_APP_10_3_6_0);
        synthetic::map_hyst(&mut mem, &EA_APP_10_3_6_0);
        synthetic::map_lane_opt(&mut mem, &EA_APP_10_3_6_0);
        assert!(matches!(
            resolve_speed_mod(&EA_APP_10_3_6_0, &mem),
            Err(ResolveError::Unreadable(_))
        ));
        synthetic::map_speed_mod(&mut mem, &EA_APP_10_3_6_0);
        assert_eq!(
            resolve_speed_mod(&EA_APP_10_3_6_0, &mem),
            Ok(SpeedModLayout::EA_10_3_6_0)
        );

        type Poke = fn(&mut SparseMemory);
        let cases: [(&str, Poke, ResolveError); 21] = [
            (
                "clamp operand already redirected",
                |m| m.poke(0x0041_b4cd, [0x00u8, 0x10, 0x00, 0x10]),
                ResolveError::Signature("sim-speed clamp movss/comiss"),
            ),
            (
                "clamp guard left behind (jmp $)",
                |m| m.poke(0x0041_b4c9, [0xebu8, 0xfe]),
                ResolveError::Signature("sim-speed clamp movss/comiss"),
            ),
            (
                "clamp reads another App field",
                |m| m.poke(0x0041_b4d5, 0x188u32),
                ResolveError::Signature("sim-speed clamp movss/comiss"),
            ),
            (
                "comiss replaced",
                |m| m.poke(0x0041_b4d9, 0x2eu8),
                ResolveError::Signature("sim-speed clamp movss/comiss"),
            ),
            (
                "Cheetah operand redirected",
                |m| m.poke(0x0076_d69b, 0x00cf_8510u32),
                ResolveError::Signature("Cheetah button movss"),
            ),
            (
                "Cheetah loads into xmm0",
                |m| m.poke(0x0076_d69a, 0x05u8),
                ResolveError::Signature("Cheetah button movss"),
            ),
            (
                "2.0f constant changed",
                |m| m.poke(0x00cf_850c, 3.0f32),
                ResolveError::Signature("Cheetah 2.0f constant"),
            ),
            (
                "cTransportPipe::DtUpdate slot already hooked",
                |m| m.poke(0x00d2_7344, 0x1000_4000u32),
                ResolveError::Signature("cTransportPipe::DtUpdate vtable slot"),
            ),
            (
                "cTransportPipe::DtUpdate slot one function off",
                |m| m.poke(0x00d2_7344, 0x0076_20a1u32),
                ResolveError::Signature("cTransportPipe::DtUpdate vtable slot"),
            ),
            (
                "pipe budget push patched (list +0x64)",
                |m| m.poke(0x0076_2120, 0xc8u8),
                ResolveError::Signature("cTransportPipe::DtUpdate push 0x64"),
            ),
            (
                "pipe budget push patched (list +0x94)",
                |m| m.poke(0x0076_217d, 0x68u8),
                ResolveError::Signature("cTransportPipe::DtUpdate push 0x64"),
            ),
            (
                "pipe budget push patched (current pool)",
                |m| m.poke(0x0076_21b7, 0x00u8),
                ResolveError::Signature("cTransportPipe::DtUpdate push 0x64"),
            ),
            (
                "cTransportPipe::DtUpdate detoured (jmp rel32)",
                |m| m.poke(0x0076_20a0, 0xe9u8),
                ResolveError::Signature("cTransportPipe::DtUpdate prologue"),
            ),
            (
                "deque A size patched",
                |m| m.poke(0x0075_9e1b, 0x00u8),
                ResolveError::Signature("pipe deque size"),
            ),
            (
                "deque B size patched",
                |m| m.poke(0x0075_9eb7, 0x00u8),
                ResolveError::Signature("pipe deque size"),
            ),
            (
                "deque A operator[] shift differs (byte 23)",
                |m| m.poke(0x0075_9e77, 0x06u8),
                ResolveError::Signature("pipe deque operator[]"),
            ),
            (
                "deque B operator[] = deque A's (byte 15)",
                |m| m.poke(0x0075_9f0f, 0x5bu8),
                ResolveError::Signature("pipe deque operator[]"),
            ),
            (
                "cPathRouteInfo vt[2] hooked",
                |m| m.poke(0x00d2_504c, 0x1000_4000u32),
                ResolveError::Signature("pipe route vt[2] slot"),
            ),
            (
                "cVehiclePathPool vt[2] hooked",
                |m| m.poke(0x00d2_6b44, 0x1000_4000u32),
                ResolveError::Signature("pipe route vt[2] slot"),
            ),
            (
                "cPathRouteInfo::ComputeShortestPath patched",
                |m| m.poke(0x00c2_c370, 0xe9u8),
                ResolveError::Signature("pipe route ComputeShortestPath"),
            ),
            (
                "cVehiclePathPool::ComputeShortestPath patched",
                |m| m.poke(0x0089_f48b, 0x00u8),
                ResolveError::Signature("pipe route ComputeShortestPath"),
            ),
        ];
        for (name, poke, want) in cases {
            let mut m = mem.clone();
            poke(&mut m);
            assert_eq!(resolve_speed_mod(&EA_APP_10_3_6_0, &m), Err(want), "{name}");
            // Everything else still resolves: the speed mod fails closed alone.
            assert!(resolve(&EA_APP_10_3_6_0, &m).is_ok(), "{name}");
            assert!(resolve_hyst(&EA_APP_10_3_6_0, &m).is_ok(), "{name}");
            assert!(resolve_lane_opt(&EA_APP_10_3_6_0, &m).is_ok(), "{name}");
        }
        static UNVERIFIED: BuildProfile = {
            let mut p = EA_APP_10_3_6_0;
            if let Some(l) = &mut p.speed_mod {
                l.status = ProfileStatus::Incomplete("test");
            }
            p
        };
        assert_eq!(
            resolve_speed_mod(&UNVERIFIED, &mem),
            Err(ResolveError::Incomplete("test"))
        );
        assert_eq!(
            resolve_speed_mod(&OPENSCP_RETAIL_2B0AFF52, &mem),
            Err(ResolveError::NoHookTarget)
        );
    }

    #[test]
    fn bus_dispatch_resolves_only_on_exact_bytes() {
        let mut mem = synthetic::image_for(&EA_APP_10_3_6_0);
        synthetic::map_hyst(&mut mem, &EA_APP_10_3_6_0);
        // Soft-resolved: missing bus bytes never block core v4.2.
        assert!(matches!(
            resolve_bus_dispatch(&EA_APP_10_3_6_0, &mem),
            Err(ResolveError::Unreadable(_))
        ));
        assert!(resolve(&EA_APP_10_3_6_0, &mem).is_ok());

        let b = EA_APP_10_3_6_0.bus;
        assert_eq!(b, BusLayout::EA_10_3_6_0);
        assert_eq!(b.bus_stop_callsite_va, 0x0073_3df0);
        assert_eq!(b.end_of_path_callsite_va, 0x0072_d808);
        assert_eq!(b.dispatch_to_waypoint_va, 0x0072_2130);
        assert_eq!(b.agent_queue_offset, 0xcc);
        assert_eq!(call_rel32(0x0073_3df0, 0x0072_2130), 0xfffe_e33b);
        assert!(crate::hooks::rel32_fits_atomic_block(0x0073_3df0 + 1));
        for va in [b.dispatch_to_waypoint_va, b.bus_stop_callsite_va] {
            assert!(!EA_APP_10_3_6_0.code.iter().any(|a| a.va == va), "{va:#x}");
        }

        synthetic::map_bus_dispatch(&mut mem, &EA_APP_10_3_6_0);
        let r = resolve_bus_dispatch(&EA_APP_10_3_6_0, &mem).unwrap();
        assert_eq!(r.call_site, 0x0073_3df0);
        assert_eq!(r.original, 0x0072_2130);
        assert_eq!(r.vehicle_vtable, 0x00d2_6b84);
        assert_eq!(r.layout, BusLayout::EA_10_3_6_0);
        // Verify exact §29.2 prologue prefix and callsite bytes.
        let mut pro = [0u8; 5];
        assert!(mem.read_bytes(0x0072_2130, &mut pro));
        assert_eq!(pro, [0x53, 0x8b, 0x5c, 0x24, 0x08]);
        let mut cs = [0u8; 7];
        assert!(mem.read_bytes(0x0073_3df0, &mut cs));
        assert_eq!(cs, [0xe8, 0x3b, 0xe3, 0xfe, 0xff, 0x84, 0xc0]);

        type Poke = fn(&mut SparseMemory);
        let cases: [(&str, Poke, ResolveError); 5] = [
            (
                "call opcode replaced with jmp",
                |m| m.poke(0x0073_3df0, 0xe9u8),
                ResolveError::Signature("cTransportVehicle bus-stop DispatchToWaypoint callsite"),
            ),
            (
                "foreign callsite displacement",
                |m| m.poke(0x0073_3df1, 0x1234_5678u32),
                ResolveError::Signature("cTransportVehicle bus-stop DispatchToWaypoint callsite"),
            ),
            (
                "test al, al missing after call",
                |m| m.poke(0x0073_3df5, 0x90u8),
                ResolveError::Signature("cTransportVehicle bus-stop DispatchToWaypoint callsite"),
            ),
            (
                "foreign detour on DispatchToWaypoint",
                |m| m.poke(0x0072_2130, 0xe9u8),
                ResolveError::Signature("cTransportVehicle::DispatchToWaypoint prologue"),
            ),
            (
                "agent+0xcc queue offset shifted in prologue",
                |m| m.poke(0x0072_2137, 0xd0u8),
                ResolveError::Signature("cTransportVehicle::DispatchToWaypoint prologue"),
            ),
        ];
        for (name, poke, want) in cases {
            let mut m = mem.clone();
            poke(&mut m);
            assert_eq!(
                resolve_bus_dispatch(&EA_APP_10_3_6_0, &m),
                Err(want),
                "{name}"
            );
            // Core v4.2 still resolves: bus de-clumping fails closed alone.
            assert!(resolve(&EA_APP_10_3_6_0, &m).is_ok(), "{name}");
            assert!(resolve_hyst(&EA_APP_10_3_6_0, &m).is_ok(), "{name}");
        }
        assert!(matches!(
            resolve_bus_dispatch(&OPENSCP_RETAIL_2B0AFF52, &mem),
            Err(ResolveError::Incomplete(_))
        ));
    }

    #[test]
    fn od_persist_layout_matches_section_29_3() {
        let l = EA_APP_10_3_6_0.od_persist.unwrap();
        assert_eq!(l, OdPersistLayout::EA_10_3_6_0);
        assert_eq!(l.status, ProfileStatus::Verified);
        assert_eq!(l.select_key_va, 0x0083_c570);
        assert_eq!(l.select_key_call_sites, [0x0072_a5d8, 0x0072_a645]);
        assert_eq!(l.reserve_stops_va, 0x0072_6cc0);
        assert_eq!(l.reserve_stops_call_sites, [0x0072_79f3, 0x0072_7a15]);
        assert_eq!(l.scan_stop_va, 0x0072_4b30);
        assert_eq!(
            l.scan_stop_call_sites,
            [0x0072_6dc8, 0x0072_6e58, 0x0072_6ede, 0x0072_6f7e]
        );
        // §36.5 [R1]: `reserve` = ReserveStops arg 7 = [E_r + 0x1c] with
        // E_r = E_s + 0x58 at all four sites, i.e. [E_s + 0x74].
        assert_eq!(l.reserve_arg_offset, 0x58 + 0x1c);
        assert_eq!(l.reserve_arg_offset, 0x74);
        // All four ScanStop sites sit inside ReserveStops (before slot 88).
        for site in l.scan_stop_call_sites {
            assert!(
                (l.reserve_stops_va..0x0072_7000).contains(&site),
                "{site:#x}"
            );
        }
        // §33.1 waypoint / occupancy / cargo layout.
        assert_eq!(
            (
                l.sim_waypoints_offset,
                l.waypoint_stride,
                l.waypoint_unit_offset,
                l.waypoint_capacity_offset
            ),
            (0x2dc, 32, 4, 0xc)
        );
        assert_eq!(l.sim_game_minutes_offset, 0x17a0, "§36.6 game minutes");
        assert_eq!(
            (
                l.vehicle_occupancy_offset,
                l.occupancy_buckets_offset,
                l.occupancy_bucket_count_offset,
                l.occupancy_node_key_offset,
                l.occupancy_node_value_offset,
                l.occupancy_node_next_offset,
                l.occupancy_reserved_offset
            ),
            (0x64, 4, 8, 0, 4, 0x14, 4)
        );
        assert_eq!(
            (
                l.sim_units_offset,
                l.unit_stride,
                l.unit_active_offset,
                l.unit_waypoints_offset
            ),
            (0x554, 0x380, 0x64, 0x36c)
        );
        assert_eq!(
            (
                l.trans_handler_offset,
                l.trans_cargo_map_offset,
                l.resource_entry_stride,
                l.resource_entry_amount_offset,
                l.content_mid_vec_offset,
                l.stop_entry_wp_offset
            ),
            (4, 0x1c, 12, 4, 0x90, 4)
        );
        // The agent map is the verified hysteresis / stop-line one.
        let h = EA_APP_10_3_6_0.hyst.unwrap();
        assert_eq!(
            (
                l.agent_map_buckets_offset,
                l.agent_map_bucket_count_offset,
                l.agent_node_value_offset,
                l.agent_node_next_offset,
                l.agent_vtable
            ),
            (
                h.agent_map_buckets_offset,
                h.agent_map_bucket_count_offset,
                h.agent_node_value_offset,
                h.agent_node_next_offset,
                h.agent_vtable
            )
        );
        assert_eq!(l.pick_next_stop_va, 0x0072_9160);
        assert_eq!(l.trans_created_tick_offset, 0xc0);
        assert_eq!(
            (l.trans_source_unit_offset, l.trans_dest_unit_offset),
            (0x08, 0x10)
        );
        assert_eq!(
            l.vehicle_handler_offset,
            EA_APP_10_3_6_0.transport.handler_id
        );
        assert_eq!(
            l.agent_waypoint_queue_offset,
            EA_APP_10_3_6_0.bus.agent_queue_offset
        );
        // Soft-resolved: never in hard code anchors so a mismatch never blocks v4.2.
        for va in [
            l.select_key_va,
            l.select_key_call_sites[0],
            l.select_key_call_sites[1],
            l.reserve_stops_va,
            l.reserve_stops_call_sites[0],
            l.reserve_stops_call_sites[1],
            l.scan_stop_va,
            l.scan_stop_call_sites[0],
            l.scan_stop_call_sites[1],
            l.scan_stop_call_sites[2],
            l.scan_stop_call_sites[3],
        ] {
            assert!(!EA_APP_10_3_6_0.code.iter().any(|a| a.va == va), "{va:#x}");
        }
        assert!(OPENSCP_RETAIL_2B0AFF52.od_persist.is_none());
        let h = EA_APP_10_3_6_0.hyst.unwrap();
        assert_eq!(l.pool_vtable, h.pool_vtable);
        assert_eq!(l.agent_path_key_offset, h.agent_path_offset);
        assert_eq!(l.scan_stop_va, SCAN_STOP_VA);
    }

    #[test]
    fn od_persist_resolves_only_on_exact_bytes_and_never_blocks_core() {
        let mut mem = synthetic::image_for(&EA_APP_10_3_6_0);
        synthetic::map_hyst(&mut mem, &EA_APP_10_3_6_0);
        assert!(matches!(
            resolve_od_persist(&EA_APP_10_3_6_0, &mem),
            Err(ResolveError::Unreadable(_))
        ));
        synthetic::map_od_persist(&mut mem, &EA_APP_10_3_6_0);
        let r = resolve_od_persist(&EA_APP_10_3_6_0, &mem).unwrap();
        assert_eq!(r.layout, OdPersistLayout::EA_10_3_6_0);
        assert_eq!(r.select_key_call_sites, [0x0072_a5d8, 0x0072_a645]);
        assert_eq!(r.reserve_stops_call_sites, [0x0072_79f3, 0x0072_7a15]);
        assert_eq!(
            r.scan_stop_call_sites,
            [0x0072_6dc8, 0x0072_6e58, 0x0072_6ede, 0x0072_6f7e]
        );
        assert_eq!(r.vehicle_vtable, 0x00d2_6b84);

        type Poke = fn(&mut SparseMemory);
        let cases: [(&str, Poke, ResolveError); 9] = [
            (
                "ScanStop prologue patched",
                |m| m.poke(0x0072_4b3d, 0x90u8),
                ResolveError::Signature("cTransportVehicle::ScanStop prologue"),
            ),
            (
                "SelectKey prologue patched",
                |m| m.poke(0x0083_c570, 0xe9u8),
                ResolveError::Signature("cTransportVehicle::SelectKey prologue"),
            ),
            (
                "SelectKey callsite 0 opcode changed",
                |m| m.poke(0x0072_a5d8, 0xe9u8),
                ResolveError::Signature("SelectKey car-spawn callsite"),
            ),
            (
                "SelectKey callsite 1 rel32 retargeted",
                |m| m.poke(0x0072_a646, 0x1111_1111u32),
                ResolveError::Signature("SelectKey car-spawn callsite"),
            ),
            (
                "ReserveStops prologue patched",
                |m| m.poke(0x0072_6cc0, 0xe9u8),
                ResolveError::Signature("cTransportVehicle::ReserveStops prologue"),
            ),
            (
                "ReserveStops callsite 0 opcode changed",
                |m| m.poke(0x0072_79f3, 0x90u8),
                ResolveError::Signature("ReserveStops slot-88 callsite"),
            ),
            (
                "ReserveStops callsite 1 rel32 retargeted",
                |m| m.poke(0x0072_7a16, 0x2222_2222u32),
                ResolveError::Signature("ReserveStops slot-88 callsite"),
            ),
            (
                "ScanStop callsite 0 opcode changed",
                |m| m.poke(0x0072_6dc8, 0xe9u8),
                ResolveError::Signature("ScanStop ReserveStops callsite"),
            ),
            (
                "ScanStop straddling callsite 3 rel32 retargeted",
                |m| m.poke(0x0072_6f7f, 0x3333_3333u32),
                ResolveError::Signature("ScanStop ReserveStops callsite"),
            ),
        ];
        for (name, poke, want) in cases {
            let mut m = mem.clone();
            poke(&mut m);
            assert_eq!(
                resolve_od_persist(&EA_APP_10_3_6_0, &m),
                Err(want),
                "{name}"
            );
            // Core v4.2 still resolves: od_persist fails closed on its own.
            assert!(resolve(&EA_APP_10_3_6_0, &m).is_ok(), "{name}");
            assert!(resolve_hyst(&EA_APP_10_3_6_0, &m).is_ok(), "{name}");
        }
        static UNVERIFIED: BuildProfile = {
            let mut p = EA_APP_10_3_6_0;
            if let Some(l) = &mut p.od_persist {
                l.status = ProfileStatus::Incomplete("test");
            }
            p
        };
        assert_eq!(
            resolve_od_persist(&UNVERIFIED, &mem),
            Err(ResolveError::Incomplete("test"))
        );
        assert_eq!(
            resolve_od_persist(&OPENSCP_RETAIL_2B0AFF52, &mem),
            Err(ResolveError::NoHookTarget)
        );
    }

    #[test]
    fn od_steering_resolves_only_on_exact_bytes_and_never_blocks_core() {
        let l = OdPersistLayout::EA_10_3_6_0;
        assert_eq!(l.pick_next_va, 0x0089_c110);
        assert_eq!(l.fill_slot_va, 0x0072_89f0);
        assert_eq!(
            l.fill_slot_pick_next_sites,
            [0x0072_8aef, 0x0072_8b3b, 0x0072_8ca1, 0x0072_8cec]
        );
        // Frame: 4 (ret) + 8 cdecl args + FillSlot's 0x1c body frame.
        assert_eq!(l.fill_slot_frame_agent_offset, 4 + 0x20 + 0x1c + 4);
        assert_eq!(
            l.fill_slot_frame_idx_offset,
            l.fill_slot_frame_agent_offset + 0x14
        );
        assert_eq!(
            l.fill_slot_frame_pool_offset,
            l.fill_slot_frame_idx_offset + 4
        );
        assert_eq!(
            l.fill_slot_frame_req_offset,
            l.fill_slot_frame_pool_offset + 4
        );
        let mut mem = synthetic::image_for(&EA_APP_10_3_6_0);
        synthetic::map_hyst(&mut mem, &EA_APP_10_3_6_0);
        synthetic::map_od_persist(&mut mem, &EA_APP_10_3_6_0);
        assert!(matches!(
            resolve_od_steering(&EA_APP_10_3_6_0, &mem),
            Err(ResolveError::Unreadable(_))
        ));
        synthetic::map_od_steering(&mut mem, &EA_APP_10_3_6_0);
        let r = resolve_od_steering(&EA_APP_10_3_6_0, &mem).unwrap();
        assert_eq!(r.pick_next_va, 0x0089_c110);
        assert_eq!(r.call_sites, l.fill_slot_pick_next_sites);
        assert_eq!(r.hyst, EA_APP_10_3_6_0.hyst.unwrap());
        type Poke = fn(&mut SparseMemory);
        let cases: [(&str, Poke, ResolveError); 4] = [
            (
                "PickNext prologue patched",
                |m| m.poke(0x0089_c110, 0xe9u8),
                ResolveError::Signature("PickNext prologue"),
            ),
            (
                "FillSlot prologue patched",
                |m| m.poke(0x0072_89f0, 0xe9u8),
                ResolveError::Signature("cTransportVehicle::FillSlot prologue"),
            ),
            (
                "PickNext callsite 0 opcode changed",
                |m| m.poke(0x0072_8aef, 0xe9u8),
                ResolveError::Signature("FillSlot PickNext callsite"),
            ),
            (
                "PickNext straddling callsite 3 rel32 retargeted",
                |m| m.poke(0x0072_8ced, 0x4444_4444u32),
                ResolveError::Signature("FillSlot PickNext callsite"),
            ),
        ];
        for (name, poke, want) in cases {
            let mut m = mem.clone();
            poke(&mut m);
            assert_eq!(
                resolve_od_steering(&EA_APP_10_3_6_0, &m),
                Err(want),
                "{name}"
            );
            // Core v4.2 and the SelectKey / ScanStop sites still resolve.
            assert!(resolve(&EA_APP_10_3_6_0, &m).is_ok(), "{name}");
            assert!(resolve_od_persist(&EA_APP_10_3_6_0, &m).is_ok(), "{name}");
        }
        // Soft-resolved: never part of the hard code anchors.
        for va in [l.pick_next_va, l.fill_slot_va]
            .into_iter()
            .chain(l.fill_slot_pick_next_sites)
        {
            assert!(!EA_APP_10_3_6_0.code.iter().any(|a| a.va == va), "{va:#x}");
        }
        assert_eq!(
            resolve_od_steering(&OPENSCP_RETAIL_2B0AFF52, &mem),
            Err(ResolveError::NoHookTarget)
        );
    }

    /// Optional: verify the EA profile against a real decrypted image dump
    /// (`rtti_index.py` output) when `SC13_IMAGE_DUMP` points at one.
    /// §36.17: the sub-step sites resolve per requested group on exact
    /// bytes only; a wrong displacement, a wrong opcode or a wrong `+0x2bc`
    /// fails closed, and rows of groups not asked for are not read.
    /// §36.21: the leader-gap site resolves on its own, only on exact
    /// bytes (call, callee prologue, FLT_MAX), and its displacement fits
    /// one aligned 8-byte block.
    #[test]
    fn leader_credit_site_resolves_only_on_exact_bytes() {
        let p = &EA_APP_10_3_6_0;
        let g = CarStepLayout::EA_10_3_6_0.leader_gap;
        assert_eq!(g, LEADER_GAP_SITE);
        assert_eq!((g.site_va, g.callee_va), (0x0073_557a, 0x0071_f170));
        // `e8 f1 9b fe ff` [V].
        assert_eq!(call_rel32(g.site_va, g.callee_va), 0xfffe_9bf1);
        assert!(crate::hooks::rel32_fits_atomic_block(g.site_va + 1));
        assert_eq!(
            g.callee_prologue,
            &[0x83, 0xec, 0x10, 0x53, 0x55, 0x56, 0x57]
        );
        assert_eq!(f32::from_bits(g.flt_max_bits), f32::MAX);
        assert_eq!(g.flt_max_bits, crate::leader_credit::FACTS.flt_max_bits);
        assert_eq!(g.flt_max_va, crate::leader_credit::FACTS.flt_max_va);
        let mem = synthetic::admit_image(p);
        let r = resolve_leader_credit(p, &mem).expect("pristine");
        assert_eq!(r.site, g);
        assert_eq!(r.car_handler, 0x54AB_DF8C);
        assert_eq!(
            resolve_leader_credit(&OPENSCP_RETAIL_2B0AFF52, &mem),
            Err(ResolveError::NoHookTarget)
        );
        type Poke = fn(&mut SparseMemory);
        let cases: [(&str, Poke); 5] = [
            ("not a call", |m| m.poke(0x0073_557a, 0x90u8)),
            ("foreign displacement", |m| {
                m.poke(0x0073_557b, 0x1234_5678u32);
            }),
            ("callee prologue", |m| m.poke(0x0071_f172, 0x20u8)),
            ("FLT_MAX", |m| m.poke(0x00d2_6ab0, 0x7f80_0000u32)),
            ("unreadable", |m| {
                *m = SparseMemory::new();
            }),
        ];
        for (what, poke) in cases {
            let mut m = synthetic::admit_image(p);
            poke(&mut m);
            assert!(resolve_leader_credit(p, &m).is_err(), "{what}");
        }
        let inc = CarStepLayout {
            status: ProfileStatus::Incomplete("test"),
            ..CarStepLayout::EA_10_3_6_0
        };
        assert!(matches!(
            resolve_leader_credit_layout(p, &inc, &mem),
            Err(ResolveError::Incomplete(_))
        ));
    }

    /// §36.37: the three head-release sites resolve together, only on
    /// exact site bytes (the spec's bytes, `0x730176` and `0x7301ae`
    /// straddling an 8-byte block), and no callee bytes are recorded yet.
    /// §36.41: every delay-count site resolves on the spec's bytes only; a
    /// change of any one disables the whole count.
    #[test]
    fn delay_count_sites_resolve_only_on_exact_bytes() {
        let p = &EA_APP_10_3_6_0;
        assert_eq!(CarStepLayout::EA_10_3_6_0.delay, &DELAY_SITES[..]);
        // SPEC_COUNT §A.1, §4.1, §4.2 bytes [V], in `Site` order.
        let spec: [[u8; 5]; crate::delay_count::SITES] = [
            [0xe8, 0xd4, 0xfc, 0xff, 0xff],
            [0xe8, 0xbe, 0x30, 0xf9, 0xff],
            [0xe8, 0x80, 0x33, 0xf9, 0xff],
            [0xe8, 0x7e, 0x84, 0xff, 0xff],
            [0xe8, 0x73, 0x30, 0xf9, 0xff],
            [0xe8, 0xb0, 0xa6, 0xff, 0xff],
            [0xe8, 0x98, 0xb8, 0xfe, 0xff],
            [0xe8, 0x89, 0xb4, 0xfe, 0xff],
            [0xe8, 0xc6, 0xbc, 0xff, 0xff],
            [0xe8, 0x51, 0xa0, 0xfe, 0xff],
            [0xe8, 0xba, 0xbc, 0xff, 0xff],
            [0xe8, 0x2a, 0xc3, 0xff, 0xff],
            [0xe8, 0x01, 0x7e, 0xff, 0xff],
            [0xe8, 0x70, 0x7d, 0xff, 0xff],
            [0xe8, 0x2c, 0x4b, 0xff, 0xff],
            [0xe8, 0xd3, 0x70, 0x00, 0x00],
            [0xe8, 0x34, 0xdf, 0xff, 0xff],
            [0xe8, 0x25, 0xdb, 0xff, 0xff],
            [0xe8, 0xfb, 0xd7, 0xff, 0xff],
            [0xe8, 0x52, 0xd7, 0xff, 0xff],
            [0xe8, 0x95, 0xd6, 0xff, 0xff],
            [0xe8, 0x47, 0xc1, 0xff, 0xff],
            [0xe8, 0x62, 0x9b, 0xff, 0xff],
        ];
        for (x, bytes) in DELAY_SITES.iter().zip(spec) {
            let mut want = vec![0xe8u8];
            want.extend_from_slice(&call_rel32(x.site_va, x.callee_va).to_le_bytes());
            assert_eq!(want, bytes, "{}", x.what);
            assert!(
                x.stack_bytes % 4 == 0 && x.stack_bytes <= 0x20,
                "{}",
                x.what
            );
        }
        assert_eq!(DELAY_SITES[0].id, crate::hooks::HookId::SubstepPrepass);
        assert_eq!(
            DELAY_SITES[0].site_va, CAR_SUBSTEP_SITES[4].site_va,
            "#6 is the car-step row"
        );
        let mem = synthetic::admit_image(p);
        let r = resolve_delay_count(p, &mem).expect("pristine");
        assert_eq!(
            (r.sites.len(), r.car_handler),
            (DELAY_SITES.len(), 0x54AB_DF8C)
        );
        assert_eq!(
            resolve_delay_count(&OPENSCP_RETAIL_2B0AFF52, &mem),
            Err(ResolveError::NoHookTarget)
        );
        for x in &DELAY_SITES {
            let mut m = synthetic::admit_image(p);
            m.poke(x.site_va, 0x90u8);
            assert!(
                resolve_delay_count(p, &m).is_err(),
                "not a call: {}",
                x.what
            );
            let mut m = synthetic::admit_image(p);
            m.poke(x.site_va + 1, 0x1234_5678u32);
            assert!(resolve_delay_count(p, &m).is_err(), "foreign: {}", x.what);
        }
        assert!(resolve_delay_count(p, &SparseMemory::new()).is_err());
        let inc = CarStepLayout {
            status: ProfileStatus::Incomplete("test"),
            ..CarStepLayout::EA_10_3_6_0
        };
        assert!(matches!(
            resolve_delay_count_layout(p, &inc, &mem),
            Err(ResolveError::Incomplete(_))
        ));
        let short = CarStepLayout {
            delay: &DELAY_SITES[..3],
            ..CarStepLayout::EA_10_3_6_0
        };
        assert_eq!(
            resolve_delay_count_layout(p, &short, &mem),
            Err(ResolveError::NoHookTarget)
        );
    }

    /// §36.42: R2 resolves on the call to `0x6c6810` at `0x73452c` only
    /// (SPEC_MICRO_STEP §2.2: `e8 df 22 f9 ff`; the displacement
    /// straddles the 8-byte block at `0x734530`).
    #[test]
    fn micro_step_sites_resolve_only_on_exact_bytes() {
        let p = &EA_APP_10_3_6_0;
        let x = MICRO_SITES[0];
        let mut want = vec![0xe8u8];
        want.extend_from_slice(&call_rel32(x.site_va, x.callee_va).to_le_bytes());
        assert_eq!(want, [0xe8, 0xdf, 0x22, 0xf9, 0xff]);
        assert_eq!((x.site_va + 1) / 8, 0x0073_452D / 8);
        assert_ne!((x.site_va + 4) / 8, (x.site_va + 1) / 8, "straddles");
        assert_eq!(x.stack_bytes, 0xc);
        assert_eq!(x.id, crate::hooks::HookId::MicroFinal);
        let mem = synthetic::admit_image(p);
        let r = resolve_micro_step(p, &mem, false).expect("pristine");
        assert_eq!((r.sites, r.find_va), (&MICRO_SITES[..1], 0));
        let r = resolve_micro_step(p, &mem, true).expect("pristine");
        assert_eq!((r.sites, r.find_va), (&MICRO_SITES[..], 0x0072_32D0));
        // R3 is the horizon table's links row (`e8 ef 83 ff ff`).
        let hz = MICRO_SITES[1];
        assert_eq!(hz.site_va, HORIZON_SITES.readers[0].site_vas[1]);
        assert_eq!(hz.callee_va, HORIZON_SITES.readers[0].callee_va);
        let mut want = vec![0xe8u8];
        want.extend_from_slice(&call_rel32(hz.site_va, hz.callee_va).to_le_bytes());
        assert_eq!(want, [0xe8, 0xef, 0x83, 0xff, 0xff]);
        assert_eq!(
            resolve_micro_step(&OPENSCP_RETAIL_2B0AFF52, &mem, false),
            Err(ResolveError::NoHookTarget)
        );
        for (site, horizon) in [(x.site_va, false), (hz.site_va, true)] {
            let mut m = synthetic::admit_image(p);
            m.poke(site, 0x90u8);
            assert!(resolve_micro_step(p, &m, horizon).is_err(), "not a call");
            let mut m = synthetic::admit_image(p);
            m.poke(site + 1, 0x1234_5678u32);
            assert!(resolve_micro_step(p, &m, horizon).is_err(), "foreign");
        }
        let mut m = synthetic::admit_image(p);
        m.poke(hz.site_va, 0x90u8);
        assert!(resolve_micro_step(p, &m, false).is_ok(), "R3 not needed");
        let mut m = synthetic::admit_image(p);
        m.poke(0x0072_32D0 + 40, 0xccu8);
        assert!(resolve_micro_step(p, &m, true).is_err(), "find bytes");
        assert!(resolve_micro_step(p, &SparseMemory::new(), false).is_err());
    }

    /// §36.56: the three arc calls of `unblock` resolve only on Q19's exact
    /// bytes (`e8 06 a6 f9 ff`, `e8 b2 a5 f9 ff`, `e8 80 a5 f9 ff`), to
    /// R2's callee `0x6c6810`; any one that does not verify fails the whole
    /// micro step; without the rule they are not read.
    #[test]
    fn unblock_arc_sites_resolve_only_on_exact_bytes() {
        let p = &EA_APP_10_3_6_0;
        let spec: [[u8; 5]; 3] = [
            [0xe8, 0x06, 0xa6, 0xf9, 0xff],
            [0xe8, 0xb2, 0xa5, 0xf9, 0xff],
            [0xe8, 0x80, 0xa5, 0xf9, 0xff],
        ];
        let ids = [
            crate::hooks::HookId::UnblockArc0,
            crate::hooks::HookId::UnblockArc1,
            crate::hooks::HookId::UnblockArc2,
        ];
        for ((x, bytes), id) in UNBLOCK_SITES.iter().zip(spec).zip(ids) {
            let mut want = vec![0xe8u8];
            want.extend_from_slice(&call_rel32(x.site_va, x.callee_va).to_le_bytes());
            assert_eq!(want, bytes, "{}", x.what);
            assert_eq!((x.callee_va, x.stack_bytes, x.id), (0x006C_6810, 0xc, id));
            assert_eq!(x.callee_va, MICRO_SITES[0].callee_va, "R2's callee");
        }
        let mem = synthetic::admit_image(p);
        let r = resolve_micro_step_with(p, &mem, false, true).expect("pristine");
        assert_eq!((r.sites, r.arcs), (&MICRO_SITES[..1], &UNBLOCK_SITES[..]));
        let r = resolve_micro_step_with(p, &mem, true, false).expect("pristine");
        assert!(r.arcs.is_empty());
        for x in &UNBLOCK_SITES {
            let mut m = synthetic::admit_image(p);
            m.poke(x.site_va, 0x90u8);
            assert!(
                resolve_micro_step_with(p, &m, false, true).is_err(),
                "not a call"
            );
            assert!(
                resolve_micro_step_with(p, &m, false, false).is_ok(),
                "not read"
            );
            let mut m = synthetic::admit_image(p);
            m.poke(x.site_va + 1, 0x1234_5678u32);
            assert_eq!(
                resolve_micro_step_with(p, &m, false, true),
                Err(ResolveError::Signature(x.what)),
                "foreign"
            );
        }
        // The other 0x6c6810 calls of exitClear are not in the table.
        for va in [0x0072_C08E, 0x0072_C0BF, 0x0072_C1E8, 0x0072_C23C] {
            assert!(UNBLOCK_SITES.iter().all(|x| x.site_va != va));
        }
    }

    /// §36.46 C: the look-ahead probe resolves on `e8 64 ba ff ff` at
    /// `0x735547` (the next instruction `0x73554c`, Q15 §1.0) and the find's
    /// 96 bytes only; its displacement fits one aligned 8-byte block.
    #[test]
    fn lookahead_site_resolves_only_on_exact_bytes() {
        let p = &EA_APP_10_3_6_0;
        let x = LOOKAHEAD_SITE;
        let mut want = vec![0xe8u8];
        want.extend_from_slice(&call_rel32(x.site_va, x.callee_va).to_le_bytes());
        assert_eq!(want, [0xe8, 0x64, 0xba, 0xff, 0xff]);
        assert_eq!(x.site_va + 5, 0x0073_554C);
        assert!(crate::hooks::rel32_fits_atomic_block(x.site_va + 1));
        assert_eq!(x.stack_bytes, 0x18);
        assert_eq!(x.id, crate::hooks::HookId::LookaheadProbe);
        // No other site of the crate is this one.
        let l = CarStepLayout::EA_10_3_6_0;
        assert_ne!(x.site_va, l.leader_gap.site_va);
        assert!(
            l.delay
                .iter()
                .chain(&MICRO_SITES)
                .all(|d| d.site_va != x.site_va)
        );
        assert!(
            HORIZON_SITES
                .readers
                .iter()
                .all(|r| !r.site_vas.contains(&x.site_va))
        );
        let mem = synthetic::admit_image(p);
        let r = resolve_lookahead(p, &mem).expect("pristine");
        assert_eq!(r.site, x);
        assert_eq!(
            resolve_lookahead(&OPENSCP_RETAIL_2B0AFF52, &mem),
            Err(ResolveError::NoHookTarget)
        );
        let mut m = synthetic::admit_image(p);
        m.poke(x.site_va, 0x90u8);
        assert!(resolve_lookahead(p, &m).is_err(), "not a call");
        let mut m = synthetic::admit_image(p);
        m.poke(x.site_va + 1, 0x1234_5678u32);
        assert!(resolve_lookahead(p, &m).is_err(), "foreign");
        let mut m = synthetic::admit_image(p);
        m.poke(0x0072_32D0 + 40, 0xccu8);
        assert!(resolve_lookahead(p, &m).is_err(), "find bytes");
        assert!(resolve_lookahead(p, &SparseMemory::new()).is_err());
    }

    #[test]
    fn head_release_sites_resolve_only_on_exact_bytes() {
        let p = &EA_APP_10_3_6_0;
        let h = CarStepLayout::EA_10_3_6_0.head_release;
        assert_eq!(h, HEAD_RELEASE_SITES);
        // SPEC_DISCHARGE.md §4 D3 bytes [V].
        for (x, bytes, fits) in [
            (h.stop, [0xe8u8, 0x25, 0x73, 0xf9, 0xff], false),
            (h.ctype, [0xe8, 0x50, 0x71, 0xf9, 0xff], true),
            (h.turn, [0xe8, 0x0d, 0xf8, 0xff, 0xff], false),
        ] {
            let mut want = vec![0xe8u8];
            want.extend_from_slice(&call_rel32(x.site_va, x.callee_va).to_le_bytes());
            assert_eq!(want, bytes, "{}", x.what);
            assert_eq!(
                crate::hooks::rel32_fits_atomic_block(x.site_va + 1),
                fits,
                "{}",
                x.what
            );
            assert!(x.callee_prologue.is_none(), "not recorded: {}", x.what);
        }
        assert_eq!(
            [h.stop.callee_va, h.ctype.callee_va, h.turn.callee_va],
            [0x006c_74a0, 0x006c_72e0, 0x0072_f9c0]
        );
        let mem = synthetic::admit_image(p);
        let r = resolve_head_release(p, &mem).expect("pristine");
        assert_eq!(
            (r.sites, r.car_handler, r.prologues_checked),
            (h, 0x54AB_DF8C, 0)
        );
        assert_eq!(
            resolve_head_release(&OPENSCP_RETAIL_2B0AFF52, &mem),
            Err(ResolveError::NoHookTarget)
        );
        type Poke = fn(&mut SparseMemory);
        let cases: [(&str, Poke); 6] = [
            ("stop: not a call", |m| m.poke(0x0073_0176, 0x90u8)),
            ("stop: foreign displacement", |m| {
                m.poke(0x0073_0177, 0x1234_5678u32);
            }),
            ("ctype: not a call", |m| m.poke(0x0073_018b, 0xe9u8)),
            ("ctype: foreign displacement", |m| {
                m.poke(0x0073_018c, 0x0000_0010u32);
            }),
            ("turn: foreign displacement", |m| {
                m.poke(0x0073_01af, 0xffff_f80eu32);
            }),
            ("unreadable", |m| {
                *m = SparseMemory::new();
            }),
        ];
        for (what, poke) in cases {
            let mut m = synthetic::admit_image(p);
            poke(&mut m);
            assert!(resolve_head_release(p, &m).is_err(), "{what}");
        }
        // A recorded prologue is checked.
        let l = CarStepLayout {
            head_release: HeadReleaseSites {
                turn: HeadReleaseSite {
                    callee_prologue: Some(&[0x83, 0xec, 0x08]),
                    ..h.turn
                },
                ..h
            },
            ..CarStepLayout::EA_10_3_6_0
        };
        let mut m = synthetic::admit_image(p);
        m.poke(0x0072_f9c0, [0x83u8, 0xec, 0x08]);
        let r = resolve_head_release_layout(p, &l, &m).expect("recorded bytes");
        assert_eq!(r.prologues_checked, 1);
        m.poke(0x0072_f9c2, 0x10u8);
        assert!(resolve_head_release_layout(p, &l, &m).is_err());
        let inc = CarStepLayout {
            status: ProfileStatus::Incomplete("test"),
            ..CarStepLayout::EA_10_3_6_0
        };
        assert!(matches!(
            resolve_head_release_layout(p, &inc, &mem),
            Err(ResolveError::Incomplete(_))
        ));
    }

    /// §36.23: the horizon readers resolve on exact bytes only, each on its
    /// own (the listing's bytes, the straddling displacements), a bad find
    /// refuses every reader, a placeholder refuses only its reader, and the
    /// crossing site resolves on its own.
    #[test]
    fn horizon_sites_resolve_per_reader_on_exact_bytes() {
        let p = &EA_APP_10_3_6_0;
        let h = CarStepLayout::EA_10_3_6_0.horizon;
        assert_eq!(h, HORIZON_SITES);
        // The listing's call bytes [V].
        for (site, callee, rel) in [
            (0x0073_5e29u32, 0x0072_e2c0u32, 0xffff_8492u32),
            (0x0073_5ecc, 0x0072_e2c0, 0xffff_83ef),
            (0x0072_f61f, 0x0072_e2c0, 0xffff_ec9c),
            (0x0073_5be5, 0x0071_f530, 0xfffe_9946),
            (0x0073_5f61, 0x0072_fbc0, 0xffff_9c5a),
            (0x0073_602b, 0x0072_fbc0, 0xffff_9b90),
            (0x0073_478f, 0x0071_f7f0, 0xfffe_b05c),
        ] {
            assert_eq!(call_rel32(site, callee), rel, "{site:#x}");
        }
        // Which displacements straddle an 8-byte block.
        use crate::hooks::rel32_fits_atomic_block as fits;
        assert!(fits(0x0073_5e2a) && !fits(0x0073_5ecd));
        assert!(!fits(0x0073_5be6) && fits(0x0073_5f62) && fits(0x0073_602c));
        assert!(fits(0x0073_4790));
        let sites = |i: usize| h.readers[i].site_vas;
        assert_eq!(sites(0), &[0x0073_5e29, 0x0073_5ecc]);
        assert_eq!(sites(1), &[0x0073_5be5]);
        assert_eq!(sites(2), &[0x0073_602b], "stopline = the link site");
        assert_eq!(sites(3), &[0x0073_5f61], "stopline_box = the box site");
        let mem = synthetic::admit_image(p);
        let r = resolve_horizon(p, &mem).expect("pristine");
        assert_eq!(r.readers, [Ok(()); 4]);
        assert_eq!(r.car_handler, 0x54AB_DF8C);
        assert_eq!(
            resolve_horizon(&OPENSCP_RETAIL_2B0AFF52, &mem),
            Err(ResolveError::NoHookTarget)
        );
        // Per-reader failures.
        type Poke = fn(&mut SparseMemory);
        let cases: [(&str, usize, Poke); 7] = [
            ("boxes site not a call", 0, |m| m.poke(0x0073_5e29, 0x90u8)),
            ("links site foreign displacement", 0, |m| {
                m.poke(0x0073_5ecd, 0x1234_5678u32);
            }),
            ("0x72e2c0 bytes", 0, |m| m.poke(0x0072_e2c2, 0x10u8)),
            ("curve site", 1, |m| m.poke(0x0073_5be6, 0x1234_5678u32)),
            ("0x71f530 bytes", 1, |m| m.poke(0x0071_f53f, 0x00u8)),
            ("stopline link site", 2, |m| m.poke(0x0073_602b, 0x90u8)),
            ("stopline box site", 3, |m| m.poke(0x0073_5f62, 0u32)),
        ];
        for (what, bad, poke) in cases {
            let mut m = synthetic::admit_image(p);
            poke(&mut m);
            let r = resolve_horizon(p, &m).expect(what);
            for (i, x) in r.readers.iter().enumerate() {
                assert_eq!(x.is_err(), i == bad, "{what}: reader {i}");
            }
        }
        // 0x72fbc0's bytes refuse both stop-line readers.
        let mut m = synthetic::admit_image(p);
        m.poke(0x0072_fbc5, 0x00u8);
        let r = resolve_horizon(p, &m).unwrap();
        assert!(r.readers[0].is_ok() && r.readers[1].is_ok());
        assert!(r.readers[2].is_err() && r.readers[3].is_err());
        // A bad find refuses everything.
        for a in [0x0072_32d0u32, 0x0072_332f] {
            let mut m = synthetic::admit_image(p);
            m.poke(a, 0xE9u8);
            assert!(resolve_horizon(p, &m).is_err(), "{a:#x}");
        }
        // A placeholder refuses only its reader.
        let mut l = CarStepLayout::EA_10_3_6_0;
        l.horizon.readers[1].callee_prologue = None;
        let r = resolve_horizon_layout(p, &l, &mem).unwrap();
        assert_eq!(
            r.readers[1],
            Err(ResolveError::Incomplete(HORIZON_PROLOGUE_UNVERIFIED))
        );
        assert!(r.readers[0].is_ok() && r.readers[2].is_ok());
        let inc = CarStepLayout {
            status: ProfileStatus::Incomplete("test"),
            ..CarStepLayout::EA_10_3_6_0
        };
        assert!(matches!(
            resolve_horizon_layout(p, &inc, &mem),
            Err(ResolveError::Incomplete("test"))
        ));
        // The crossing site.
        let c = resolve_crossing(p, &mem).expect("pristine");
        assert_eq!(c.site, CROSSING_SITE);
        for poke in [
            (|m: &mut SparseMemory| m.poke(0x0073_478f, 0x90u8)) as Poke,
            |m| m.poke(0x0073_4790, 0u32),
            |m| m.poke(0x0071_f7f2, 0u8),
        ] {
            let mut m = synthetic::admit_image(p);
            poke(&mut m);
            assert!(resolve_crossing(p, &m).is_err());
        }
    }

    #[test]
    fn prepass_walk_and_lane_sites_resolve_only_with_their_bits() {
        use crate::substep_skip::SkipGroup;
        let p = &EA_APP_10_3_6_0;
        let tr = SkipGroup::Follow.bit() | SkipGroup::Integrate.bit() | SkipGroup::Cull.bit();
        let base = tr | PREPASS_LINKS_BIT;
        let walk = base | PREPASS_WALK_BIT;
        let lanes = walk | PREPASS_LANES_BIT;
        // The bytes of Q7 items 1 and 3 [V]: `e8 90 9b ff ff` at 0x73602b
        // and `e8 2f eb ff ff` at 0x73604c.
        assert_eq!(call_rel32(0x0073_602B, 0x0072_FBC0), 0xFFFF_9B90);
        assert_eq!(call_rel32(0x0073_604C, 0x0073_4B80), 0xFFFF_EB2F);
        assert_eq!(LANE_PASS_SITE, CarStepLayout::EA_10_3_6_0.lane_pass);
        // The walk displacement fits one aligned block; the lane pass's
        // straddles 0x736050.
        assert!(crate::hooks::rel32_fits_atomic_block(0x0073_602C));
        assert!(!crate::hooks::rel32_fits_atomic_block(0x0073_604D));
        let mem = synthetic::admit_image(p);
        let plain = resolve_car_step_sites(p, &mem, base).unwrap();
        assert_eq!((plain.prepass_walk, plain.prepass_lanes), ((0, 0), (0, 0)));
        let w = resolve_car_step_sites(p, &mem, walk).unwrap();
        assert_eq!(w.prepass_walk, (0x0073_602B, 0x0072_FBC0));
        assert_eq!(w.prepass_lanes, (0, 0));
        assert_eq!(w.groups, walk);
        let l = resolve_car_step_sites(p, &mem, lanes).unwrap();
        assert_eq!(l.prepass_walk, (0x0073_602B, 0x0072_FBC0));
        assert_eq!(l.prepass_lanes, (0x0073_604C, 0x0073_4B80));
        assert_eq!(l.groups, lanes);
        assert_eq!(l.prepass_links, (0x0073_5ECC, 0x0072_E2C0));
        // A foreign displacement at the walk refuses `walk` (and only it).
        let mut mem = synthetic::admit_image(p);
        mem.poke(0x0073_602C, 0x1234_5678u32);
        assert!(matches!(
            resolve_car_step_sites(p, &mem, walk),
            Err(ResolveError::Signature(_))
        ));
        assert!(resolve_car_step_sites(p, &mem, base).is_ok());
        // Wrong walk callee bytes refuse it.
        let mut mem = synthetic::admit_image(p);
        mem.poke(0x0072_FBC2, 0x90u8);
        assert!(resolve_car_step_sites(p, &mem, walk).is_err());
        assert!(resolve_car_step_sites(p, &mem, base).is_ok());
        // A foreign displacement or another opcode at the lane pass
        // refuses `lanes` (and only it).
        let mut mem = synthetic::admit_image(p);
        mem.poke(0x0073_604D, 0x1234_5678u32);
        assert!(matches!(
            resolve_car_step_sites(p, &mem, lanes),
            Err(ResolveError::Signature(_))
        ));
        assert!(resolve_car_step_sites(p, &mem, walk).is_ok());
        let mut mem = synthetic::admit_image(p);
        mem.poke(0x0073_604C, 0xE9u8);
        assert!(resolve_car_step_sites(p, &mem, lanes).is_err());
        // No lane site in the layout: refused.
        let none = CarStepLayout {
            lane_pass: LanePassSite {
                site_va: 0,
                callee_va: 0,
            },
            ..CarStepLayout::EA_10_3_6_0
        };
        let mem = synthetic::admit_image(p);
        assert_eq!(
            resolve_car_step_sites_layout(&none, &mem, lanes),
            Err(ResolveError::NoHookTarget)
        );
        // Unreadable.
        let empty = SparseMemory::new();
        assert!(resolve_car_step_sites(p, &empty, lanes).is_err());
    }

    #[test]
    fn sleep_sites_resolve_only_with_their_bits() {
        use crate::substep_skip::SkipGroup;
        let p = &EA_APP_10_3_6_0;
        let base = SkipGroup::Integrate.bit();
        let h4 = base | SLEEP_FOLLOW_BIT;
        let all = h4 | PREPASS_LINKS_BIT | PREPASS_WALK_BIT | SLEEP_LANE_BIT | SLEEP_INTENTS_BIT;
        // The bytes of SPEC_SKIP 5.4 [V]: `e8 35 3a ff ff` at 0x7353f6,
        // `e8 e1 41 ff ff` at 0x734c4a, `e8 b5 57 ff ff` at 0x735ed6.
        assert_eq!(call_rel32(0x0073_53F6, 0x0072_8E30), 0xFFFF_3A35);
        assert_eq!(call_rel32(0x0073_4C4A, 0x0072_8E30), 0xFFFF_41E1);
        assert_eq!(call_rel32(0x0073_5ED6, 0x0072_B690), 0xFFFF_57B5);
        assert_eq!(SLEEP_SITES, CarStepLayout::EA_10_3_6_0.sleep);
        assert_eq!(
            (SLEEP_SITES.follow_resume, SLEEP_SITES.lane_resume),
            (0x0073_5CE1, 0x0073_4E35)
        );
        assert_eq!(
            (SLEEP_SITES.signal_fn, SLEEP_SITES.reserve_fn),
            (0x0072_0F60, 0x0072_50F0)
        );
        // 0x7353f7 and 0x735ed7 straddle an 8-byte block; 0x734c4b fits.
        assert!(!crate::hooks::rel32_fits_atomic_block(0x0073_53F7));
        assert!(crate::hooks::rel32_fits_atomic_block(0x0073_4C4B));
        assert!(!crate::hooks::rel32_fits_atomic_block(0x0073_5ED7));
        let mem = synthetic::admit_image(p);
        let plain = resolve_car_step_sites(p, &mem, base).unwrap();
        assert_eq!(
            (plain.sleep_follow, plain.sleep_lane, plain.sleep_intents),
            ((0, 0), (0, 0), (0, 0))
        );
        let r = resolve_car_step_sites(p, &mem, h4).unwrap();
        assert_eq!(r.sleep_follow, (0x0073_53F6, 0x0072_8E30));
        assert_eq!((r.sleep_lane, r.sleep_intents), ((0, 0), (0, 0)));
        assert_eq!(r.groups, h4);
        let r = resolve_car_step_sites(p, &mem, all).unwrap();
        assert_eq!(r.sleep_follow, (0x0073_53F6, 0x0072_8E30));
        assert_eq!(r.sleep_lane, (0x0073_4C4A, 0x0072_8E30));
        assert_eq!(r.sleep_intents, (0x0073_5ED6, 0x0072_B690));
        assert_eq!(r.prepass_links, (0x0073_5ECC, 0x0072_E2C0));
        assert_eq!(r.prepass_walk, (0x0073_602B, 0x0072_FBC0));
        assert_eq!(r.groups, all);
        // A foreign displacement or another opcode at one site refuses the
        // request that names it, and only it.
        for (at, v, bit) in [
            (0x0073_53F7u32, 0x1234_5678u32, SLEEP_FOLLOW_BIT),
            (0x0073_4C4B, 0x1234_5678, SLEEP_LANE_BIT),
            (0x0073_5ED7, 0x1234_5678, SLEEP_INTENTS_BIT),
        ] {
            let mut mem = synthetic::admit_image(p);
            mem.poke(at, v);
            assert!(matches!(
                resolve_car_step_sites(p, &mem, base | bit),
                Err(ResolveError::Signature(_))
            ));
            assert!(resolve_car_step_sites(p, &mem, base).is_ok());
            let mut mem = synthetic::admit_image(p);
            mem.poke(at - 1, 0xE9u8);
            assert!(resolve_car_step_sites(p, &mem, base | bit).is_err());
        }
        // No site in the layout: refused.
        let none = CarStepLayout {
            sleep: SleepSites {
                intents: LanePassSite {
                    site_va: 0,
                    callee_va: 0,
                },
                ..SLEEP_SITES
            },
            ..CarStepLayout::EA_10_3_6_0
        };
        assert_eq!(
            resolve_car_step_sites_layout(&none, &mem, all),
            Err(ResolveError::NoHookTarget)
        );
        assert!(resolve_car_step_sites_layout(&none, &mem, h4).is_ok());
        // Unreadable.
        let empty = SparseMemory::new();
        assert!(resolve_car_step_sites(p, &empty, h4).is_err());
    }

    #[test]
    fn car_step_sites_resolve_per_group_and_fail_closed() {
        use crate::substep_skip::{ALL_GROUPS, PHYSICS_GROUPS, SkipGroup};
        let p = &EA_APP_10_3_6_0;
        let l = CarStepLayout::EA_10_3_6_0;
        let mut mem = synthetic::admit_image(p);
        let all = resolve_car_step_sites(p, &mem, ALL_GROUPS).expect("pristine");
        assert_eq!(all.rows().count(), 14);
        assert_eq!(all.spawn_wait_offset, 0x2bc);
        let phys = resolve_car_step_sites(p, &mem, PHYSICS_GROUPS).unwrap();
        assert_eq!(
            phys.rows().map(|(_, r)| r.num).collect::<Vec<_>>(),
            vec![4, 5, 6, 7, 8, 11, 12, 13, 14, 15]
        );
        assert_eq!(
            resolve_car_step_sites(p, &mem, 0),
            Err(ResolveError::NoHookTarget)
        );
        assert_eq!(
            resolve_car_step_sites(&OPENSCP_RETAIL_2B0AFF52, &mem, ALL_GROUPS),
            Err(ResolveError::NoHookTarget)
        );
        // The four straddling displacements of §36.17.
        let straddle: Vec<u8> = CAR_SUBSTEP_SITES
            .iter()
            .filter(|r| !crate::hooks::rel32_fits_atomic_block(r.site_va + 1))
            .map(|r| r.num)
            .collect();
        assert_eq!(straddle, vec![2, 7, 13, 23]);
        // A foreign displacement at #19: only requests with `cull` fail.
        let cull = CAR_SUBSTEP_SITES[crate::substep_skip::CULL_SITE];
        mem.poke(cull.site_va + 1, 0x1234_5678u32);
        assert!(matches!(
            resolve_car_step_sites(p, &mem, SkipGroup::Cull.bit()),
            Err(ResolveError::Signature(_))
        ));
        assert!(resolve_car_step_sites(p, &mem, PHYSICS_GROUPS).is_ok());
        mem.poke(cull.site_va + 1, call_rel32(cull.site_va, cull.callee_va));
        // Not a call at #6.
        mem.poke(0x0073_60B7, 0x90u8);
        assert!(resolve_car_step_sites(p, &mem, SkipGroup::Prepass.bit()).is_err());
        mem.poke(0x0073_60B7, 0xE8u8);
        assert!(resolve_car_step_sites(p, &mem, ALL_GROUPS).is_ok());
        // `+0x2bc` checked only with `spawn`.
        mem.poke(l.spawn_wait_disp_va, 0x2c0u32);
        assert!(matches!(
            resolve_car_step_sites(p, &mem, SkipGroup::Spawn.bit()),
            Err(ResolveError::Signature(_))
        ));
        assert!(resolve_car_step_sites(p, &mem, ALL_GROUPS & !SkipGroup::Spawn.bit()).is_ok());
        // Unreadable.
        let empty = crate::memory::SparseMemory::new();
        assert!(matches!(
            resolve_car_step_sites(p, &empty, SkipGroup::Follow.bit()),
            Err(ResolveError::Unreadable(_))
        ));
        // §36.33.7: the pre-pass links call, only with its request bit.
        let mut mem = synthetic::admit_image(p);
        let tr = SkipGroup::Follow.bit() | SkipGroup::Integrate.bit();
        let plain = resolve_car_step_sites(p, &mem, tr).unwrap();
        assert_eq!(plain.prepass_links, (0, 0));
        let with = resolve_car_step_sites(p, &mem, tr | PREPASS_LINKS_BIT).unwrap();
        assert_eq!(with.prepass_links, (0x0073_5ECC, 0x0072_E2C0));
        assert_eq!(with.groups, tr | PREPASS_LINKS_BIT);
        assert_eq!(with.rows().count(), 4, "#7, #8, #12, #13");
        // A foreign displacement or callee bytes refuse it (and only then).
        mem.poke(0x0073_5ECD, 0x1234_5678u32);
        assert!(matches!(
            resolve_car_step_sites(p, &mem, tr | PREPASS_LINKS_BIT),
            Err(ResolveError::Signature(_))
        ));
        assert!(resolve_car_step_sites(p, &mem, tr).is_ok());
        let mut mem = synthetic::admit_image(p);
        mem.poke(0x0072_E2C3, 0x90u8);
        assert!(resolve_car_step_sites(p, &mem, tr | PREPASS_LINKS_BIT).is_err());
        // §36.36: the pre-pass boxes call and the part rows (#6, #11, #14,
        // #15), only with their request bits.
        let mut mem = synthetic::admit_image(p);
        let parts =
            tr | SkipGroup::Prepass.bit() | SkipGroup::LotFollow.bit() | SkipGroup::LotMove.bit();
        let plain = resolve_car_step_sites(p, &mem, parts | PREPASS_LINKS_BIT).unwrap();
        assert_eq!(plain.prepass_boxes, (0, 0));
        assert_eq!(
            plain.rows().count(),
            8,
            "#6, #7, #8, #11, #12, #13, #14, #15"
        );
        let all = parts | PREPASS_LINKS_BIT | PREPASS_BOXES_BIT;
        let with = resolve_car_step_sites(p, &mem, all).unwrap();
        assert_eq!(with.prepass_boxes, (0x0073_5E29, 0x0072_E2C0));
        assert_eq!(with.prepass_links, (0x0073_5ECC, 0x0072_E2C0));
        assert_eq!(with.groups, all);
        mem.poke(0x0073_5E2A, 0x1234_5678u32);
        assert!(matches!(
            resolve_car_step_sites(p, &mem, all),
            Err(ResolveError::Signature(_))
        ));
        assert!(resolve_car_step_sites(p, &mem, parts | PREPASS_LINKS_BIT).is_ok());
        let mut mem = synthetic::admit_image(p);
        mem.poke(0x0072_E2C3, 0x90u8);
        assert!(resolve_car_step_sites(p, &mem, tr | PREPASS_BOXES_BIT).is_err());
        assert!(resolve_car_step_sites(p, &mem, tr).is_ok());
    }

    /// §36.19: the memo entries resolve on exact bytes only (all 96 bytes
    /// of the find, the 11 / 10 leading bytes of the erase / clear, beyond
    /// the 8 the patch replaces), the agent call anchors are checked, the
    /// two memos fail independently, and the relocation lengths keep the
    /// instruction at +7 of the erase and the clear intact.
    #[test]
    fn fast_step_entries_resolve_and_fail_closed() {
        use crate::hooks::{detour_patch_bytes_len, trampoline_bytes_len};
        let p = &EA_APP_10_3_6_0;
        let l = FastStepLayout::EA_10_3_6_0;
        let mut mem = synthetic::admit_image(p);
        let a = resolve_fast_agent(p, &mem).expect("pristine");
        assert_eq!(
            a.original[0],
            [0x8B, 0x44, 0x24, 0x08, 0x83, 0xEC, 0x08, 0x56]
        );
        assert_eq!(a.original[1], [0x64, 0xA1, 0, 0, 0, 0, 0x6A, 0xFF]);
        assert_eq!(
            a.original[2],
            [0x51, 0x53, 0x8B, 0xD9, 0x8B, 0x43, 0x0C, 0x8B]
        );
        assert_eq!(
            a.original[3],
            [0x53, 0x33, 0xDB, 0x39, 0x5C, 0x24, 0x0C, 0x76]
        );
        assert_eq!(a.car_handler, 0x54AB_DF8C);
        let order: Vec<u32> = a.entries().iter().map(|(e, _)| e.va).collect();
        assert_eq!(
            order,
            vec![0x0072_6460, 0x0072_5950, 0x0072_32D0, 0x0072_8E30]
        );
        let c = resolve_fast_curve(p, &mem).expect("pristine");
        assert_eq!(c.original, [0x83, 0xEC, 0x20, 0xD9, 0xEE, 0x0F, 0x57, 0xC0]);
        // Relocation: 8 at find / operator[] / curve, 7 at erase / clear;
        // the patch's eighth byte is the original byte +7 there.
        for (e, len) in [
            (l.find, 8),
            (l.index, 8),
            (l.curve, 8),
            (l.erase, 7),
            (l.clear, 7),
        ] {
            assert_eq!(e.stolen, len, "{:#x}", e.va);
            assert!(e.va.is_multiple_of(16), "16-aligned [V]");
        }
        let mut erase8 = [0u8; 8];
        erase8.copy_from_slice(&FAST_ERASE_BYTES[..8]);
        let d = detour_patch_bytes_len(l.erase.va, 0x1000_0000, erase8, 7).unwrap();
        assert_eq!((d[0], d[5], d[6], d[7]), (0xE9, 0x90, 0x90, 0x8B));
        let mut clear8 = [0u8; 8];
        clear8.copy_from_slice(&FAST_CLEAR_BYTES[..8]);
        let d = detour_patch_bytes_len(l.clear.va, 0x1000_0000, clear8, 7).unwrap();
        assert_eq!(d[7], 0x76, "the jbe stays in place");
        let t = trampoline_bytes_len(0x2000_0000, l.clear.va, clear8, 7).unwrap();
        assert_eq!(t[..7], FAST_CLEAR_BYTES[..7]);
        assert_eq!(t[7], 0xE9);
        let rel = u32::from_le_bytes([t[8], t[9], t[10], t[11]]);
        assert_eq!((0x2000_0000u32 + 12).wrapping_add(rel), l.clear.va + 7);
        // A byte past the 8 patched ones (erase +9) fails the agent memo only.
        mem.poke(l.erase.va + 9, 0x00u8);
        assert!(matches!(
            resolve_fast_agent(p, &mem),
            Err(ResolveError::Signature(_))
        ));
        assert!(resolve_fast_curve(p, &mem).is_ok());
        mem.poke(l.erase.va + 9, 0x24u8);
        // The last byte of the find.
        mem.poke(l.find.va + 95, 0xDDu8);
        assert!(resolve_fast_agent(p, &mem).is_err());
        mem.poke(l.find.va + 95, 0xDCu8);
        // A call anchor that reaches somewhere else.
        mem.poke(0x0073_33FA, 0x1234_5678u32);
        assert!(matches!(
            resolve_fast_agent(p, &mem),
            Err(ResolveError::Signature(_))
        ));
        mem.poke(0x0073_33FA, call_rel32(0x0073_33F9, 0x0072_5950));
        assert!(resolve_fast_agent(p, &mem).is_ok());
        // The curve prologue: the agent memo is unaffected.
        mem.poke(l.curve.va + 3, 0x90u8);
        assert!(matches!(
            resolve_fast_curve(p, &mem),
            Err(ResolveError::Signature(_))
        ));
        assert!(resolve_fast_agent(p, &mem).is_ok());
        // No layout, an incomplete layout, unreadable memory.
        assert_eq!(
            resolve_fast_agent(&OPENSCP_RETAIL_2B0AFF52, &mem),
            Err(ResolveError::NoHookTarget)
        );
        let inc = FastStepLayout {
            status: ProfileStatus::Incomplete("test"),
            ..l
        };
        assert_eq!(
            resolve_fast_agent_layout(p, &inc, &mem),
            Err(ResolveError::Incomplete("test"))
        );
        let empty = crate::memory::SparseMemory::new();
        assert!(matches!(
            resolve_fast_curve(p, &empty),
            Err(ResolveError::Unreadable(_))
        ));
        // A misaligned entry or a bad relocation length is refused.
        let bad = FastStepLayout {
            erase: FastEntry {
                stolen: 9,
                ..l.erase
            },
            ..l
        };
        assert!(matches!(
            resolve_fast_agent_layout(p, &bad, &synthetic::admit_image(p)),
            Err(ResolveError::BadPattern(_))
        ));
    }

    #[test]
    fn ea_profile_matches_real_image_dump_if_available() {
        let Ok(path) = std::env::var("SC13_IMAGE_DUMP") else {
            eprintln!("SC13_IMAGE_DUMP not set; skipping real-image profile check");
            return;
        };
        let bytes = std::fs::read(&path).expect("read SC13_IMAGE_DUMP");
        let mut mem = SparseMemory::new();
        mem.map_readonly(0x0040_0000, bytes);
        let r = resolve_any(PROFILES, &mem).expect("EA profile must verify on the real image");
        assert_eq!(r.profile.name, EA_APP_10_3_6_0.name);
        let pw = resolve_penalty_writer(r.profile, &mem)
            .expect("slot 63 penalty writer must verify on the real image");
        assert_eq!(pw.slot_addr, 0x00D2_6C80);
        assert_eq!(pw.original, 0x0072_10B0);
        assert_eq!(pw.stack_arg_bytes, 0);
        let h = resolve_hyst(r.profile, &mem)
            .expect("v4.2a ShiftRefill call sites must verify on the real image");
        assert_eq!(h.call_sites, [0x0072_e670, 0x0072_ae32]);
        assert_eq!(h.original, 0x0072_95e0);
        let sl = resolve_stopline(r.profile, &mem)
            .expect("v4.2b §30 stop-line stuck block must verify on the real image");
        assert_eq!(sl.stuck_check_window_va, 0x0073_3a65);
        assert_eq!(sl.stuck_replan_call_va, 0x0073_3ad1);
        let l = resolve_lane_opt(r.profile, &mem)
            .expect("v4.2b lane_opt (35 m veto operand, 0x720a60 prologue) must verify");
        assert_eq!(l.layout.veto_operand_va, 0x0073_1e7c);
        assert_eq!(
            l.entry_stolen,
            [0x53, 0x55, 0x56, 0x57, 0x8b, 0x7c, 0x24, 0x14]
        );
        let s = resolve_speed_mod(r.profile, &mem)
            .expect("Ultra-Cheetah (0x41b4c9 clamp, 0x76d697 Cheetah, 2.0f @0xCF850C) must verify");
        assert_eq!(s, SpeedModLayout::EA_10_3_6_0);
        assert_eq!(s.operand_vas(), [0x0041_b4cd, 0x0076_d69b]);
        // §36.6 [V]: the sub-step target (verified inside resolve_speed_mod).
        assert_eq!(
            read_u32(&mem, s.pipe_dt_update_vtable_slot),
            Ok(0x0076_20a0),
            "cTransportPipe vtable 0xD27324 slot 8 must hold cTransportPipe::DtUpdate"
        );
        for va in s.pipe_budget_push_vas {
            let mut push = [0u8; 2];
            assert!(mem.read_bytes(va, &mut push), "{va:#x}");
            assert_eq!(push, [0x6a, 0x64], "{va:#x}: push 0x64");
        }
        // Adaptive Super Cheetah round-robin replay anchors (also verified
        // inside resolve_speed_mod): DtUpdate prologue, deque size /
        // operator[] (all 24 bytes), route vt[2] slots and their code.
        let code = |va: u32, n: usize| {
            let mut b = [0u8; 24];
            assert!(mem.read_bytes(va, &mut b[..n]), "{va:#x}");
            b[..n].to_vec()
        };
        assert_eq!(code(0x0076_20a0, 12), PIPE_DT_UPDATE_PROLOGUE);
        assert_eq!(code(0x0075_9e10, 12), PIPE_DEQUE_A_SIZE_BYTES);
        assert_eq!(code(0x0075_9e60, 24), PIPE_DEQUE_A_AT_BYTES);
        assert_eq!(code(0x0075_9eb0, 12), PIPE_DEQUE_B_SIZE_BYTES);
        assert_eq!(code(0x0075_9f00, 24), PIPE_DEQUE_B_AT_BYTES);
        assert_eq!(read_u32(&mem, 0x00d2_5044 + 8), Ok(0x00c2_c370));
        assert_eq!(read_u32(&mem, 0x00d2_6b3c + 8), Ok(0x0089_f480));
        assert_eq!(code(0x00c2_c370, 12), PATH_ROUTE_INFO_COMPUTE_BYTES);
        assert_eq!(code(0x0089_f480, 12), VEHICLE_PATH_POOL_COMPUTE_BYTES);
        assert_ne!(read_u32(&mem, 0x00d2_72c0), Ok(0), "cPool vtable");
        assert_ne!(read_u32(&mem, 0x00d2_72ec), Ok(0), "cDirectionPool vtable");
        let bus = resolve_bus_dispatch(r.profile, &mem).expect(
            "Phase 3a bus de-clumping (0x733df0 -> 0x722130) must verify on the real image",
        );
        assert_eq!(bus.call_site, 0x0073_3df0);
        assert_eq!(bus.original, 0x0072_2130);
        assert_eq!(bus.vehicle_vtable, 0x00d2_6b84);
        let od = resolve_od_persist(r.profile, &mem).expect(
            "Phase 3c §29.3 / §33 OD persist (SelectKey + ReserveStops + ScanStop) must verify",
        );
        assert_eq!(od.layout, OdPersistLayout::EA_10_3_6_0);
        assert_eq!(od.select_key_call_sites, [0x0072_a5d8, 0x0072_a645]);
        assert_eq!(od.reserve_stops_call_sites, [0x0072_79f3, 0x0072_7a15]);
        assert_eq!(
            od.scan_stop_call_sites,
            [0x0072_6dc8, 0x0072_6e58, 0x0072_6ede, 0x0072_6f7e]
        );
        // §34.4: ScanStop prologue (checked inside resolve_od_persist) and
        // the four FillSlot -> PickNext E8 sites + PickNext / FillSlot
        // prologues.
        let steer = resolve_od_steering(r.profile, &mem)
            .expect("§34.4 PickNext steering (0x89c110 + 4 FillSlot E8 sites) must verify");
        assert_eq!(steer.pick_next_va, 0x0089_c110);
        assert_eq!(
            steer.call_sites,
            [0x0072_8aef, 0x0072_8b3b, 0x0072_8ca1, 0x0072_8cec]
        );
        // §36.10: the car step (slot 37 `0x7368e0`, the slot-63 call, the
        // step constants, the sub-step call and `0x736080`). Until the
        // sub-step's leading bytes are captured the hook cannot install;
        // print them so one gate run on the real image supplies them.
        if CAR_SUBSTEP_PROLOGUE.trim().is_empty() {
            eprintln!(
                "car sub-step 0x736080 leading bytes: {:02x?}",
                code(CAR_SUBSTEP_VA, 24)
            );
            assert!(matches!(
                resolve_car_step(r.profile, &mem),
                Err(ResolveError::Incomplete(_))
            ));
        } else {
            let cs = resolve_car_step(r.profile, &mem)
                .expect("§36.10 car step (slot 37 + sub-step 0x736080) must verify on the image");
            assert_eq!((cs.slot_addr, cs.original), (0x00d2_6c18, 0x0073_68e0));
            assert_eq!(cs.layout.substep_va, 0x0073_6080);
            assert_eq!(cs.vehicle_vtable, 0x00d2_6b84);
        }
        // §36.17: every row of the sub-step call-site table (`E8` and the
        // displacement to the expected callee) and the `+0x2bc` store. The
        // bytes around the store are printed first, so a failure here shows
        // the encoding to correct `CAR_SPAWN_WAIT_DISP_VA`.
        eprintln!(
            "car sub-step +0x2bc store 0x736832: {:02x?}",
            code(0x0073_6832, 12)
        );
        for row in &CAR_SUBSTEP_SITES {
            let b = code(row.site_va, 5);
            assert_eq!(b[0], 0xE8, "#{} {:#x}: E8", row.num, row.site_va);
            assert_eq!(
                u32::from_le_bytes([b[1], b[2], b[3], b[4]]),
                call_rel32(row.site_va, row.callee_va),
                "#{} {:#x} -> {:#x}",
                row.num,
                row.site_va,
                row.callee_va
            );
        }
        let sites = resolve_car_step_sites(r.profile, &mem, crate::substep_skip::ALL_GROUPS)
            .expect("§36.17 sub-step call sites and the +0x2bc store must verify on the image");
        assert_eq!(sites.rows().count(), CAR_SUBSTEP_SITES.len());
        assert_eq!(sites.spawn_wait_offset, 0x2bc);
        // §36.19: the five memo entries (exact leading bytes, the whole find)
        // and the agent call anchors. The bytes are printed first, so a
        // failure shows what is there.
        let fl = FastStepLayout::EA_10_3_6_0;
        for (name, e) in [
            ("find", fl.find),
            ("operator[]", fl.index),
            ("erase", fl.erase),
            ("clear", fl.clear),
            ("curve", fl.curve),
        ] {
            eprintln!(
                "§36.19 {name} {:#x}: {:02x?}",
                e.va,
                code(e.va, e.bytes.len().min(24))
            );
        }
        for &(site, callee) in fl.agent_calls {
            let b = code(site, 5);
            assert_eq!(b[0], 0xE8, "{site:#x}: E8");
            assert_eq!(
                u32::from_le_bytes([b[1], b[2], b[3], b[4]]),
                call_rel32(site, callee),
                "{site:#x} -> {callee:#x}"
            );
        }
        let fa = resolve_fast_agent(r.profile, &mem)
            .expect("§36.19 agent memo (find, operator[], erase, clear) must verify on the image");
        assert_eq!(
            fa.original[0],
            [0x8b, 0x44, 0x24, 0x08, 0x83, 0xec, 0x08, 0x56]
        );
        assert_eq!(
            fa.original[1],
            [0x64, 0xa1, 0x00, 0x00, 0x00, 0x00, 0x6a, 0xff]
        );
        assert_eq!(
            fa.original[2],
            [0x51, 0x53, 0x8b, 0xd9, 0x8b, 0x43, 0x0c, 0x8b]
        );
        assert_eq!(
            fa.original[3],
            [0x53, 0x33, 0xdb, 0x39, 0x5c, 0x24, 0x0c, 0x76]
        );
        let fc = resolve_fast_curve(r.profile, &mem)
            .expect("§36.19 curve table 0x6c68e0 must verify on the image");
        assert_eq!(
            fc.original,
            [0x83, 0xec, 0x20, 0xd9, 0xee, 0x0f, 0x57, 0xc0]
        );
        // §36.21: the leader-gap call, its callee's prologue and FLT_MAX.
        // The bytes are printed first, so a failure shows what is there.
        let g = LEADER_GAP_SITE;
        eprintln!(
            "§36.21 leader-gap call {:#x}: {:02x?}; callee {:#x}: {:02x?}; FLT_MAX {:#x}: {:02x?}",
            g.site_va,
            code(g.site_va, 5),
            g.callee_va,
            code(g.callee_va, 16),
            g.flt_max_va,
            code(g.flt_max_va, 4)
        );
        assert_eq!(code(g.site_va, 5), [0xe8, 0xf1, 0x9b, 0xfe, 0xff]);
        let lc = resolve_leader_credit(r.profile, &mem)
            .expect("§36.21 leader-gap call 0x73557a -> 0x71f170 must verify on the image");
        assert_eq!(lc.site, g);
        // §36.23: every horizon reader's calls and callee bytes, the
        // lot-pass call (stays vanilla) and the crossing call. Printed
        // first.
        let hz = HORIZON_SITES;
        for r in hz.readers {
            for &site in r.site_vas {
                eprintln!("§36.23 {} call {site:#x}: {:02x?}", r.what, code(site, 5));
            }
            eprintln!(
                "§36.23 callee {:#x}: {:02x?}",
                r.callee_va,
                code(r.callee_va, 16)
            );
        }
        eprintln!(
            "§36.23 lot-pass call {:#x}: {:02x?}; crossing call {:#x}: {:02x?}; callee {:#x}: {:02x?}",
            hz.lot_site_va,
            code(hz.lot_site_va, 5),
            CROSSING_SITE.site_va,
            code(CROSSING_SITE.site_va, 5),
            CROSSING_SITE.callee_va,
            code(CROSSING_SITE.callee_va, 16)
        );
        assert_eq!(code(0x0073_5e29, 5), [0xe8, 0x92, 0x84, 0xff, 0xff]);
        assert_eq!(code(0x0073_5ecc, 5), [0xe8, 0xef, 0x83, 0xff, 0xff]);
        assert_eq!(code(0x0072_f61f, 5), [0xe8, 0x9c, 0xec, 0xff, 0xff]);
        assert_eq!(code(0x0073_5be5, 5), [0xe8, 0x46, 0x99, 0xfe, 0xff]);
        assert_eq!(code(0x0073_5f61, 5), [0xe8, 0x5a, 0x9c, 0xff, 0xff]);
        assert_eq!(code(0x0073_602b, 5), [0xe8, 0x90, 0x9b, 0xff, 0xff]);
        assert_eq!(code(0x0073_478f, 5), [0xe8, 0x5c, 0xb0, 0xfe, 0xff]);
        let hr = resolve_horizon(r.profile, &mem)
            .expect("§36.23 find 0x7232d0 must verify on the image");
        for (i, x) in hr.readers.iter().enumerate() {
            assert_eq!(*x, Ok(()), "§36.23 reader {i} ({})", hz.readers[i].what);
        }
        let cr = resolve_crossing(r.profile, &mem)
            .expect("§36.23 crossing call 0x73478f -> 0x71f7f0 must verify on the image");
        assert_eq!(cr.site, CROSSING_SITE);
    }
}
