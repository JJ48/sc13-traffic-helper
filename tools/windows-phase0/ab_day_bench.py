r"""Time-of-day controlled 3-day A/B bench: vanilla vs. sim-runtime BPR (Riverbend).

ONE sc13probe session, zero Interceptor hooks (memory reads + the runtime's own
exports only):

  Day 1  vanilla              ticks [T0,        T0 + 1440)
  Day 2  modded (warm-up)     ticks [T0 + 1440, T0 + 2880)   DLL injected at T0 + 1440
  Day 3  modded (steady)      ticks [T0 + 2880, T0 + 4320)

Clock (Phase 1 §18): `[cTransportVehicle(cartraffic)+0x44]` is the GlassBox
simulator (vtable 0xd20888) and `sim+0x17a0` is a u32 game-minute counter
(calibrated live: 74 ticks for 20:30 -> 21:44). Minute of day =
(tick + clock_offset) mod 1440; Riverbend's offset is 420 (pass --clock-offset
for another city). Samples are taken only when the tick advanced (pauses are
skipped), at up to --hz per wall second.

Per sample (aggregated inside the game process): per link direction car count,
speed sum and stopped count (speed < 0.5) from cartraffic `+0x110`; extra-cost
`+0x84/+0x94` stats; cTransportSignal `+0x74` (redirects) / `+0x78` (fallbacks)
counters; and, on modded days, `Sc13RuntimeStatus`.

Outputs:
  out/ab-day-riverbend-raw.json        full per-sample trace (git-ignored)
  fixtures/riverbend_ab_24h.json       sanitized summary: graph geometry,
                                       per-link per-day means, hourly buckets,
                                       scorecard (numbers only)

usage: ab_day_bench.py <pid> [--car 0x19ffc408] [--clock-offset 420] [--hz 2]
                       [--dll PATH] [--days 3 | --pattern ABBA]
                       [--preset vanilla|v4|v4_2a|v4_2b] [--hyst-min M] [--hyst-max M]
                       [--stopline-nudge] [--bus-declump] [--od-persist [--od-mode M] [--od-shadow] [--od-detour-ratio R]] [--speed-mult 1..4] [--env SC13_X=V ...] [--max-seconds S]
                       [--align-hour H]

Runtime presets/toggles are set in the game process (SetEnvironmentVariableW) right before
SdPrepare and cleared right after. --speed-mult > 1 also injects A days with preset=vanilla so A
and B run at the same sim speed (each block loads a fresh DLL copy); otherwise A days stay
uninjected. Status exports read when present: Sc13RuntimeStatus, Sc13HystStatus,
Sc13LaneOptStatus, Sc13StopLineStatus, Sc13BusStatus, Sc13OdStatus (v2 232 B, v1 112 B fallback). Trip durations (metrics v2): per trip (transaction idx,
created tick trans+0xc0) until the agent leaves cartraffic +0x1d0; only trips created and ended
on the same day are counted (no left/right censoring); littles_law_min = mean cars / (trips / day minutes).

Fail-fast guards (exit code 2, raw segments still written): right after a modded SdAdmit the
requested hooks must be live, else "degraded_admit" (--od-persist active: Sc13OdStatus
installed_sites == 10, shadow == 0, steering_sites == 4; --od-shadow: >= 2 sites, shadow == 1;
--bus-declump: the 0x733df0 hook patched + enabled and >= 8 OD ScanStop/PickNext sites). A teardown
whose SdDrain does not return OK after its retries, whose runtime log reports abandoned hook sites,
or that leaves any site installed is "drain_failed": the run stops there (never advances to the
next phase).
Crash-safe outputs: every sample / finished trip / city snapshot is appended (flushed) to
out/<label>-raw.jsonl as it is measured, and out/<label>-checkpoint.json (per-day scorecard, hourly,
per-link, per-trip data, day_info = start cars / pop / funds and wall seconds per game hour) is
rewritten atomically (temp + os.replace) at every day boundary and on every exit path (complete,
--stop-file, Ctrl+C, --max-seconds, stall, --abort-backlog-ratio, drain failure, exception). Creating
the --stop-file (default out/STOP) stops the run cleanly: drain + unload, partial results kept.
Zero-patch extras (§33): hourly city resource snapshots of the city map sim+0x478 (resources resolved by
FNV-1 mID from the content DB at start, fail-soft), OD repeatability per source unit (trans+0x08) and
end link-dir across days, and bus bunching (TransportEntry mID in bust1/bust2/schoolbust1/2/coacht2).
"""
import argparse
import hashlib
import json
import math
import os
import re
import shutil
import statistics
import struct
import sys
import tempfile
import time

import sc13probe

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DLL = os.path.join(HERE, "..", "..", "target", "i686-pc-windows-msvc", "release", "sim_runtime.dll")
CARTRAFFIC = 0x54ABDF8C
DAY = 1440
PHASES = ["day1_vanilla", "day2_modded_warmup", "day3_modded_steady", "day4_vanilla_return"]
SD = {0: "OK", 1: "INVALID", 2: "VERSION", 3: "STALE", 4: "DENIED", 5: "NOT_READY", 6: "BUSY",
      7: "CONFLICT", 8: "CANCELLED", 9: "INDETERMINATE", 10: "RESTART_REQUIRED", 11: "BUFFER_SMALL"}
STATUS = struct.Struct("<6I7Q4I2fI")
FIELDS = ("size version lifecycle kill_reason kill_trips panics hook_calls pricing_ticks reapplied "
          "reapply_writes foreign other_instances errors cities links last_written last_nonzero "
          "last_max_penalty last_sum_penalty engine_busy").split()

JS = r"""
var car = null, sim = null, signal = null, mod = null, fns = {}, host = null, statusBuf = Memory.alloc(108), hystBuf = Memory.alloc(88),
    laneBuf = Memory.alloc(112), stopBuf = Memory.alloc(96), busBuf = Memory.alloc(96),
    odBuf = Memory.alloc(232);
// Trip tracking (§31b): transaction idx -> [created tick (trans+0xc0), first tick on a link, last tick on a link].
var trips = new Map(), TRIP_CAR = 0x54ABDF8C, busEntries = new Set();
var setEnvW = new NativeFunction(Process.getModuleByName('kernel32.dll').getExportByName('SetEnvironmentVariableW'), 'int', ['pointer', 'pointer']);
var PROPAGATE = { exceptions: 'propagate' };
var STOP_V = 1.0;  // real speed (agent +0x15c) below this = stopped; free flow ~96 on streets, ~500-750 on highways
function vec(p) { return [p.readU32(), p.add(4).readU32()]; }
function scan(pat) {
  var hits = [];
  Process.enumerateRanges({ protection: 'rw-', coalesce: false }).forEach(function (r) {
    if (r.size > 0x4000000) return;
    try { Memory.scanSync(r.base, r.size, pat).forEach(function (m) {
      if (m.address.and(3).toInt32() === 0) hits.push(m.address); }); } catch (e) {}
  });
  return hits;
}
rpc.exports = {
  init: function (carHint) {
    var cands = carHint ? [ptr(carHint)] : scan('84 6b d2 00');
    cands.forEach(function (p) {
      try { if (p.readU32() === 0xd26b84 && (p.add(0x30).readU32() >>> 0) === 0x54ABDF8C) car = p; } catch (e) {}
    });
    if (car === null) throw new Error('cartraffic cTransportVehicle not found');
    sim = car.add(0x44).readPointer();
    if (sim.readU32() !== 0xd20888) throw new Error('simulator vtable mismatch');
    var nb0 = car.add(0x1d8).readU32();
    if (!(nb0 > 0 && nb0 < 1 << 20)) throw new Error('agent hash map (+0x1d0) bucket count implausible: ' + nb0);
    var sig = scan('5c 70 d2 00');
    signal = sig.length === 1 ? sig[0] : null;
    return { car: car.toString(), sim: sim.toString(), signal: signal ? signal.toString() : null, signals: sig.length };
  },
  tick: function () { return sim.add(0x17a0).readU32(); },
  graph: function () {
    var g = car.add(0xa4).readPointer();
    // Nested ArrayBuffers do not survive Frida RPC: return plain number arrays.
    function rdv(off, elem, Typed) { var v = vec(g.add(off)), n = (v[1] - v[0]) / elem;
      return Array.from(new Typed(ptr(v[0]).readByteArray(n * elem))); }
    return { graph: g.toString(), nodes: rdv(0x20, 12, Float32Array), links: rdv(0x7c, 28, Int32Array),
             lens: rdv(0x90, 4, Float32Array), flags: rdv(0xc0, 4, Uint32Array), segs: rdv(0xd0, 24, Int32Array) };
  },
  sample: function () {
    var tick = sim.add(0x17a0).readU32();
    var lv = vec(car.add(0x110)), n = (lv[1] - lv[0]) / 56;
    var rec = new DataView(ptr(lv[0]).readByteArray(n * 56));
    // Agent lookup (§25): cartraffic +0x1d0 EASTL hash map, buckets [+0x1d4], count [+0x1d8];
    // node = {u32 key (transaction idx), cVehicleAgent at +4 (vtable 0xd26b20), next at +0x1dc}.
    var nb = car.add(0x1d8).readU32(), bucketArr = car.add(0x1d4).readPointer();
    var buckets = nb > 0 && nb < 1 << 20 ? new Uint32Array(bucketArr.readByteArray(nb * 4)) : null;
    function agentOf(key) {
      if (!buckets) return null;
      var nd = buckets[key % nb], guard = 0;
      while (nd && guard++ < 64) { var np = ptr(nd); if (np.readU32() === key) return np.add(4); nd = np.add(0x1dc).readU32(); }
      return null;
    }
    // Trips: a transaction slot is recycled, so a trip is (idx, created tick at trans+0xc0, written by
    // CreateTransaction 0x5eb130). Completed = left the agent map (or the slot was re-created).
    var tbase = sim.add(0x166c).readPointer(), done = [];
    function createdOf(idx) {
      var t = tbase.add(idx * 200);
      return (t.add(4).readU32() >>> 0) === TRIP_CAR ? t.add(0xc0).readU32() : -1;
    }
    function seenTrip(idx, tk, ld) {
      var e = trips.get(idx), c;
      if (e === undefined) {
        try { c = createdOf(idx); } catch (err) { c = -1; }
        if (c >= 0) { var src = -1; try { src = tbase.add(idx * 200 + 8).readS32(); } catch (err) {}
          trips.set(idx, [c, tk, tk, src, ld]); }
        return;
      }
      e[2] = tk; e[4] = ld;
    }
    // lane = entry +8 (lateral lane coordinate, lane index + 0.5; NOT speed). Real speed = agent +0x15c, flags = agent +0x40.
    var counts = new Array(2 * n), lane = new Array(2 * n), lane0 = new Array(2 * n);
    var vsum = new Array(2 * n), vstop = new Array(2 * n), speeds = [], cause = [0, 0, 0, 0, 0, 0, 0];
    var bus = [0, 0, 0, 0], busLd = new Map();  // active buses, speed sum, stopped, clumped (sharing a link-dir)
    for (var i = 0; i < n; i++) {
      for (var d = 0; d < 2; d++) {
        var o = i * 56 + 0x18 + d * 16, vb = rec.getUint32(o, true), ve = rec.getUint32(o + 4, true);
        var c = vb && ve >= vb ? (ve - vb) / 20 : 0, s = 0, l0 = 0, vs = 0, vst = 0;
        if (c > 0 && c < 4096) {
          var vv = new DataView(ptr(vb).readByteArray(c * 20));
          for (var k = 0; k < c; k++) {
            var x = vv.getFloat32(k * 20 + 8, true); s += x; if (x < 0.5) l0++;
            var tid = vv.getInt32(k * 20 + 16, true) >>> 0;
            var ag = null; try { ag = agentOf(tid); } catch (e) { ag = null; }
            if (ag === null) { cause[6]++; continue; }
            seenTrip(tid, tick, 2 * i + d);
            var v = ag.add(0x15c).readFloat(), fl = ag.add(0x40).readU32();
            if (busEntries.size) {
              var ei = -1; try { ei = tbase.add(tid * 200).readS32(); } catch (err) {}
              if (busEntries.has(ei)) { bus[0]++; bus[1] += v; if (v < STOP_V) bus[2]++;
                busLd.set(2 * i + d, (busLd.get(2 * i + d) || 0) + 1); }
            }
            vs += v; speeds.push(v);
            if (v < STOP_V) {
              vst++;
              cause[fl & 0x80 ? 0 : fl & 0x200 ? 1 : fl & 0x100 ? 2 : fl & 0x40 ? 3 : fl & 0x20 ? 4 : 5]++;
            }
          }
        } else { c = 0; }
        counts[2 * i + d] = c; lane[2 * i + d] = s; lane0[2 * i + d] = l0; vsum[2 * i + d] = vs; vstop[2 * i + d] = vst;
      }
    }
    var ex = [];
    for (var d2 = 0; d2 < 2; d2++) {
      var ev = vec(car.add(d2 ? 0x94 : 0x84)), m = (ev[1] - ev[0]) / 4;
      var fa = new Float32Array(ptr(ev[0]).readByteArray(m * 4));
      for (var j = 0; j < m; j++) ex[2 * j + d2] = fa[j];
    }
    // Trips not on a link this sample: finished if the agent left the map or the slot was re-created
    // (cars inside junction boxes / lots are still in the map and keep their trip).
    trips.forEach(function (e, idx) {
      if (e[2] === tick) return;
      var gone = false;
      try { gone = agentOf(idx) === null || createdOf(idx) !== e[0]; } catch (err) { gone = true; }
      if (gone) { done.push([e[0], e[1], e[2], e[3], e[4]]); trips.delete(idx); }
    });
    busLd.forEach(function (k) { if (k > 1) bus[3] += k; });
    speeds.sort(function (a, b) { return a - b; });
    var sig = signal ? [signal.add(0x74).readU32(), signal.add(0x78).readU32()] : null;
    return { tick: tick, counts: counts, spd: vsum, stop: vstop, lane: lane, lane0: lane0, cause: cause, extra: ex,
             median: speeds.length ? speeds[speeds.length >> 1] : 0, sig: sig, trips_done: done, trips_active: trips.size,
             bus: busEntries.size ? bus : null };
  },
  // §33 zero-patch reads. TransportEntry deque [sim+0x10]+0x284 {cur, first, last, node} .. end cur +0x294,
  // 212-byte entries, 4 per block, mID at +8: entry indices whose mID is in mids.
  entriesByMid: function (mids) {
    var db = sim.add(0x10).readPointer(), cur = db.add(0x284).readU32(), first = db.add(0x288).readU32(),
        node = db.add(0x290).readPointer(), endCur = db.add(0x294).readU32(), off = (cur - first) / 212, out = [];
    var want = new Set(mids);
    for (var j = 0; j < 8192; j++) {
      var k = off + j, a = node.add(Math.floor(k / 4) * 4).readPointer().add((k % 4) * 212);
      if (a.toUInt32() === endCur) break;
      if (want.has(a.add(8).readU32())) out.push([j, a.add(8).readU32()]);
    }
    return out;
  },
  setBusEntries: function (idx) { busEntries = new Set(idx); return busEntries.size; },
  // Content DB resource id table db+0x90: 8-byte {mID, i32 idx} -> [[mID, idx]] for the requested mIDs.
  resolveRes: function (mids) {
    var db = sim.add(0x10).readPointer(), b = db.add(0x90).readU32(), e = db.add(0x94).readU32(), n = (e - b) / 8;
    if (!(n > 0 && n < 100000)) return [];
    var v = new DataView(ptr(b).readByteArray(n * 8)), want = new Set(mids), out = [];
    for (var i = 0; i < n; i++) { var m = v.getUint32(i * 8, true); if (want.has(m)) out.push([m, v.getInt32(i * 8 + 4, true)]); }
    return out;
  },
  // City resource map sim+0x478: entries vector of 12-byte {i16 res, u16 next, i32 amount, i32 capacity}.
  cityRes: function (idxs) {
    var m = sim.add(0x478), b = m.readU32(), e = m.add(4).readU32(), n = (e - b) / 12, want = new Set(idxs), out = {};
    if (!(n > 0 && n < 100000)) return out;
    var v = new DataView(ptr(b).readByteArray(n * 12));
    for (var i = 0; i < n; i++) { var r = v.getInt16(i * 12, true);
      if (want.has(r)) out[r] = [v.getInt32(i * 12 + 4, true), v.getInt32(i * 12 + 8, true)]; }
    return out;
  },
  load: function (path) {
    mod = Module.load(path);
    fns.prepare = new NativeFunction(mod.getExportByName('SdPrepare'), 'int', ['pointer'], PROPAGATE);
    ['SdAdmit', 'SdQuiesce', 'SdDrain'].forEach(function (nm) {
      fns[nm] = new NativeFunction(mod.getExportByName(nm), 'int', ['uint32', 'uint32'], PROPAGATE);
    });
    fns.status = new NativeFunction(mod.getExportByName('Sc13RuntimeStatus'), 'int', ['pointer', 'uint32'], PROPAGATE);
    var hx = mod.findExportByName('Sc13HystStatus');
    fns.hyst = hx ? new NativeFunction(hx, 'int', ['pointer', 'uint32'], PROPAGATE) : null;
    var lx = mod.findExportByName('Sc13LaneOptStatus'), sx = mod.findExportByName('Sc13StopLineStatus');
    fns.lane = lx ? new NativeFunction(lx, 'int', ['pointer', 'uint32'], PROPAGATE) : null;
    fns.stopline = sx ? new NativeFunction(sx, 'int', ['pointer', 'uint32'], PROPAGATE) : null;
    var bx = mod.findExportByName('Sc13BusStatus');
    fns.bus = bx ? new NativeFunction(bx, 'int', ['pointer', 'uint32'], PROPAGATE) : null;
    var ox = mod.findExportByName('Sc13OdStatus');
    fns.od = ox ? new NativeFunction(ox, 'int', ['pointer', 'uint32'], PROPAGATE) : null;
    host = Memory.alloc(28);
    host.writeU32(28); host.add(4).writeU32(1); host.add(8).writeU32(1); host.add(12).writeU32(1);
    host.add(16).writePointer(NULL); host.add(20).writePointer(NULL); host.add(24).writePointer(NULL);
    return mod.base.toString();
  },
  prepare: function () { return fns.prepare(host); },
  call: function (nm) { return fns[nm](1, 1); },
  status: function () { if (!fns.status) return null; var r = fns.status(statusBuf, 108); return [r, statusBuf.readByteArray(108)]; },
  hyst: function () { if (!fns.hyst) return null; var r = fns.hyst(hystBuf, 88); return [r, hystBuf.readByteArray(88)]; },
  laneStatus: function () { if (!fns.lane) return null; var r = fns.lane(laneBuf, 112); return [r, laneBuf.readByteArray(112)]; },
  stoplineStatus: function () { if (!fns.stopline) return null; var r = fns.stopline(stopBuf, 96); return [r, stopBuf.readByteArray(96)]; },
  busStatus: function () { if (!fns.bus) return null; var r = fns.bus(busBuf, 96); return [r, busBuf.readByteArray(96)]; },
  // v2 (232 B) buffer; a v1-only DLL writes the 112-byte prefix (size field 112) or rejects -> retry with 112.
  odStatus: function () {
    if (!fns.od) return null;
    var r = fns.od(odBuf, 232);
    if (r !== 0) { r = fns.od(odBuf, 112); return [r, odBuf.readByteArray(112)]; }
    return [r, odBuf.readByteArray(232)];
  },
  // Process environment for the runtime's SdPrepare preset (value null = delete the variable).
  setEnv: function (name, value) {
    return setEnvW(Memory.allocUtf16String(name), value === null ? NULL : Memory.allocUtf16String(value));
  }
};
"""


def parse_status(raw):
    return dict(zip(FIELDS, STATUS.unpack(bytes(raw))))


# Sc13HystStatus v1 (88 bytes, packed(4)): v4.2a link-entry hysteresis settings + counters.
HYST = struct.Struct("<4I2f2I7Q")
HYST_FIELDS = ("size", "version", "enabled", "installed_sites", "min_hyst_m", "max_hyst_m", "allow_uturn_fallback",
               "panics", "calls", "bypassed", "gated_skip", "kept", "switched", "uturn_fallbacks", "errors")
RUNTIME_ENV = ("SC13_SIM_RUNTIME_PRESET", "SC13_HYST_MIN_M", "SC13_HYST_MAX_M", "SC13_STOPLINE_NUDGE",
               "SC13_SPEED_MULT", "SC13_LANE_VETO_35M", "SC13_LANE_OPT", "SC13_LANE_MIN_GAIN_M", "SC13_BUS_DECLUMP",
               "SC13_OD_PERSIST", "SC13_OD_MODE", "SC13_OD_SHADOW", "SC13_OD_DETOUR_RATIO", "SC13_OD_STEER")
# Sc13LaneOptStatus v1 (112 bytes) and Sc13StopLineStatus v1 (96 bytes), packed(4).
LANE = struct.Struct("<6IfI10Q")
LANE_FIELDS = ("size", "version", "veto_requested", "veto_patched", "entry_enabled", "entry_installed", "min_room_gain_m",
               "panics", "calls", "bypassed", "passthrough", "cache_hits", "misses", "decisions", "changed_lane",
               "evictions", "errors", "cache_len")
STOPLINE = struct.Struct("<4I4f8Q")
STOPLINE_FIELDS = ("size", "version", "enabled", "armed", "min_hyst_m", "max_hyst_m", "cooldown_units", "pos_margin_m",
                   "passes", "scans", "gated", "cooldown_skips", "kept", "nudges", "lookup_misses", "errors")
# Sc13BusStatus v1 (96 bytes, bus_dispatch.rs BusStatusV1): Phase 3a bus de-clumping (SC13_BUS_DECLUMP=1).
BUS = struct.Struct("<6I9Q")
BUS_FIELDS = ("size", "version", "enabled", "sites_patched", "load_aware", "panics", "calls", "bus_calls", "promoted",
              "kept", "non_bus_skipped", "overflow_departures", "gated", "bypassed", "errors")
assert BUS.size == 96
# Sc13OdStatus (od_persist.rs, packed(4)): Phase 3c OD persistence (SC13_OD_PERSIST=1).
# v1 = 112-byte prefix <6I11Q; v2 (41e127e) = 232 bytes <6I11Q8I11Q (roster, shadow mode, PickNext steering).
OD_V1 = struct.Struct("<6I11Q")
OD = struct.Struct("<6I11Q8I11Q")
OD_V1_FIELDS = ("size", "version", "enabled", "mode", "installed_sites", "active_pins", "spawns_seen", "outbound_pinned",
                "return_home_pinned", "reserve_matched", "reserve_filtered", "steer_hits", "full_target_fallbacks",
                "stale_or_unmapped", "oob_trans_idx", "errors", "panics")
OD_FIELDS = OD_V1_FIELDS + (
    "shadow", "steering_sites", "roster_residences", "roster_workplaces", "roster_outbound", "roster_return",
    "roster_wp_mapped", "roster_builds",
    "shadow_pinned", "shadow_detour_sum_m", "shadow_detour_count", "shadow_pool_mismatch", "shadow_full_target",
    "pool_mismatch", "pick_overrides", "pick_kept", "pin_unreachable", "frame_mismatch", "reject_budget_drops")
assert OD_V1.size == 112 and OD.size == 232 and len(OD_FIELDS) == 36


def parse_od(raw):
    """Sc13OdStatus v2 (size >= 232) or the v1 prefix (v2-only fields None)."""
    raw = bytes(raw)
    if len(raw) < OD_V1.size:
        return None
    size = struct.unpack_from("<I", raw)[0]
    if size >= OD.size and len(raw) >= OD.size:
        d = dict(zip(OD_FIELDS, OD.unpack_from(raw)))
    else:
        d = dict(zip(OD_V1_FIELDS, OD_V1.unpack_from(raw)))
        d.update({k: None for k in OD_FIELDS[len(OD_V1_FIELDS):]})
    n = d.get("shadow_detour_count")
    d["shadow_detour_mean_m"] = round(d["shadow_detour_sum_m"] / n, 1) if n else None
    return d


OD_REPORT_FIELDS = OD_FIELDS[2:] + ("shadow_detour_mean_m",)


def fnv1(name):
    """SimCity content mID: 32-bit FNV-1 of the lower-cased internal name."""
    h = 0x811C9DC5
    for c in name.lower().encode():
        h = ((h * 0x01000193) & 0xFFFFFFFF) ^ c
    return h


# §33: city-map resources cracked by FNV-1 (tier families are "<noun>w1..3" = wealth §/§§/§§§). Missing ones are skipped.
CITY_RESOURCES = ("simoleons", "totaljobs", "jobsw1", "jobsw2", "jobsw3", "workersneeded", "workersneededw1",
                  "workersneededw2", "workersneededw3", "totalresidential", "totalworkers", "totalresidents",
                  "totalresidentworkersw1", "totalresidentworkersw2", "totalresidentworkersw3", "totalshoppers",
                  "shoppersneeded", "shoppersneededw1", "shoppersneededw2", "shoppersneededw3", "totalstudents",
                  "universitystudents", "totalkids", "patientsneeded", "homelesstotal", "homelessdead",
                  "powerneeded", "waterneeded", "wateravailable", "garbagecapacity", "recyclingcapacity")
BUS_MIDS = {fnv1(n): n for n in ("bust1", "bust2", "schoolbust1", "schoolbust2", "coacht2")}


def parse_struct(st, fields, raw):
    d = dict(zip(fields, st.unpack(bytes(raw))))
    return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in d.items()}


def parse_hyst(raw):
    d = dict(zip(HYST_FIELDS, HYST.unpack(bytes(raw))))
    d["min_hyst_m"] = round(d["min_hyst_m"], 2)
    d["max_hyst_m"] = round(d["max_hyst_m"], 2)
    return d


class DayAcc:
    """Per-phase accumulators (per link direction + hourly + per sample totals)."""

    def __init__(self, nd):
        self.n = 0
        self.count = [0.0] * nd
        self.spd = [0.0] * nd
        self.stop = [0.0] * nd
        self.extra = [0.0] * nd
        self.lane = [0.0] * nd
        self.cause = [0] * 7  # stopped cars by gate flag: red, exitClear/permission, at-line, yield, all-way, queued, (missing agent)
        self.hours = [dict(samples=0, cars=0.0, stopped=0.0, speed_sum=0.0, median=0.0, maxq=0.0, jam10=0.0,
                           jam15=0.0, ex_nz=0.0, ex_sum=0.0, ex_max=0.0, maxsq=0.0, sjam5=0.0, lane_sum=0.0)
                      for _ in range(24)]
        self.series = []  # per-sample totals
        self.sig0 = None
        self.sig1 = None
        self.t0 = None
        self.t1 = None
        self.status = None
        self.hyst = None
        self.lane_opt = None
        self.stopline = None
        self.bus = None
        self.od_status = None
        self.bus_acc = [0, 0, 0.0, 0, 0]  # samples, buses, speed sum, stopped, clumped
        self.city = {}  # resource name -> [values]
        self.od = []  # (source unit, end link-dir) of trips counted on this day
        self.od_repeat = None
        self.trips = []  # (created->end min, first-on-link->end min) for trips that started and ended this day

    def add(self, s, hour):
        c, sp, st, ex = s["counts"], s["spd"], s["stop"], s["extra"]
        ln = s.get("lane") or [0.0] * len(c)
        self.n += 1
        for i, v in enumerate(c):
            self.count[i] += v
            self.spd[i] += sp[i]
            self.stop[i] += st[i]
            self.lane[i] += ln[i]
        for i, v in enumerate(s.get("cause") or []):
            self.cause[i] += v
        for i, v in enumerate(ex):
            if i < len(self.extra):
                self.extra[i] += v
        cars = sum(c)
        stopped = sum(st)
        tot = dict(tick=s["tick"], hour=hour, cars=cars, stopped=stopped,
                   mean_speed=(sum(sp) / cars) if cars else 0.0, median_speed=s["median"],
                   max_queue=max(c) if c else 0, jam10=sum(1 for v in c if v >= 10), jam15=sum(1 for v in c if v >= 15),
                   max_stopq=max(st) if st else 0, stop_jam5=sum(1 for v in st if v >= 5),
                   stop_jam10=sum(1 for v in st if v >= 10), lane_sum=sum(ln),
                   extra_nonzero=sum(1 for v in ex if v != 0), extra_sum=sum(ex), extra_max=max(ex) if ex else 0.0,
                   sig=s["sig"])
        self.series.append(tot)
        b = s.get("bus")
        if b:
            self.bus_acc[0] += 1
            self.bus_acc[1] += b[0]
            self.bus_acc[2] += b[1]
            self.bus_acc[3] += b[2]
            self.bus_acc[4] += b[3]
        h = self.hours[hour]
        h["samples"] += 1
        h["cars"] += cars
        h["stopped"] += stopped
        h["speed_sum"] += sum(sp)
        h["median"] += s["median"]
        h["maxq"] += tot["max_queue"]
        h["jam10"] += tot["jam10"]
        h["jam15"] += tot["jam15"]
        h["maxsq"] += tot["max_stopq"]
        h["sjam5"] += tot["stop_jam5"]
        h["lane_sum"] += tot["lane_sum"]
        h["ex_nz"] += tot["extra_nonzero"]
        h["ex_sum"] += tot["extra_sum"]
        h["ex_max"] = max(h["ex_max"], tot["extra_max"])
        if s["sig"] is not None:
            if self.sig0 is None:
                self.sig0 = (s["tick"], s["sig"])
            self.sig1 = (s["tick"], s["sig"])
        self.t0 = self.t0 if self.t0 is not None else s["tick"]
        self.t1 = s["tick"]

    def hourly(self):
        out = []
        for hr, h in enumerate(self.hours):
            k = h["samples"]
            if not k:
                out.append(dict(hour=hr, samples=0))
                continue
            out.append(dict(hour=hr, samples=k, cars=round(h["cars"] / k, 2),
                            stopped_pct=round(100 * h["stopped"] / h["cars"], 2) if h["cars"] else 0.0,
                            mean_speed=round(h["speed_sum"] / h["cars"], 4) if h["cars"] else 0.0,
                            median_speed=round(h["median"] / k, 4), max_queue=round(h["maxq"] / k, 2),
                            jam10=round(h["jam10"] / k, 2), jam15=round(h["jam15"] / k, 2),
                            max_stopped_queue=round(h["maxsq"] / k, 2), stop_jam5=round(h["sjam5"] / k, 2),
                            mean_lane_coord=round(h["lane_sum"] / h["cars"], 4) if h["cars"] else 0.0,
                            extra_nonzero=round(h["ex_nz"] / k, 2), extra_sum_m=round(h["ex_sum"] / k, 1),
                            extra_max_m=round(h["ex_max"], 1)))
        return out

    def per_link(self, n_links):
        k = max(self.n, 1)
        rows = []
        for li in range(n_links):
            row = []
            for d in range(2):
                i = 2 * li + d
                cnt = self.count[i]
                row += [round(cnt / k, 3), round(self.spd[i] / cnt, 4) if cnt else None,
                        round(self.stop[i] / cnt, 4) if cnt else None, round(self.extra[i] / k, 2),
                        round(self.lane[i] / cnt, 4) if cnt else None]
            rows.append(row)
        return rows

    def scorecard(self):
        s = self.series
        if not s:
            return {}
        cars = sum(x["cars"] for x in s)
        mq = sorted(x["max_queue"] for x in s)
        out = dict(samples=len(s), ticks=[self.t0, self.t1],
                   mean_cars_on_links=round(statistics.fmean(x["cars"] for x in s), 2),
                   stopped_pct=round(100 * sum(x["stopped"] for x in s) / cars, 2) if cars else 0.0,
                   mean_speed=round(sum(x["mean_speed"] * x["cars"] for x in s) / cars, 4) if cars else 0.0,
                   median_speed=round(statistics.median(x["median_speed"] for x in s), 4),
                   mean_max_queue=round(statistics.fmean(mq), 2), p95_max_queue=mq[int(0.95 * (len(mq) - 1))],
                   peak_max_queue=mq[-1],
                   mean_jam10=round(statistics.fmean(x["jam10"] for x in s), 2),
                   mean_jam15=round(statistics.fmean(x["jam15"] for x in s), 2),
                   mean_max_stopped_queue=round(statistics.fmean(x["max_stopq"] for x in s), 2),
                   p95_max_stopped_queue=sorted(x["max_stopq"] for x in s)[int(0.95 * (len(s) - 1))],
                   peak_max_stopped_queue=max(x["max_stopq"] for x in s),
                   mean_stop_jam5=round(statistics.fmean(x["stop_jam5"] for x in s), 2),
                   mean_stop_jam10=round(statistics.fmean(x["stop_jam10"] for x in s), 2),
                   mean_lane_coord=round(sum(x["lane_sum"] for x in s) / cars, 4) if cars else 0.0,
                   stopped_by_cause_pct=({k: round(100 * v / max(1, sum(self.cause[:6])), 2) for k, v in
                                          zip(("red", "exit_clear_hold", "at_line", "yield", "all_way", "queued"),
                                              self.cause[:6])}),
                   agent_lookup_misses=self.cause[6],
                   extra_nonzero=round(statistics.fmean(x["extra_nonzero"] for x in s), 2),
                   extra_sum_m=round(statistics.fmean(x["extra_sum"] for x in s), 1),
                   extra_max_m=round(max(x["extra_max"] for x in s), 1))
        if self.sig0 and self.sig1 and self.sig1[0] > self.sig0[0]:
            mins = self.sig1[0] - self.sig0[0]
            out["signal_redirects_per_game_hour"] = round(60 * (self.sig1[1][0] - self.sig0[1][0]) / mins, 2)
            out["signal_fallbacks_per_game_hour"] = round(60 * (self.sig1[1][1] - self.sig0[1][1]) / mins, 2)
        if self.status:
            st = self.status
            out["runtime"] = {k: st[k] for k in ("errors", "panics", "cities", "pricing_ticks", "reapplied",
                                                 "foreign", "other_instances", "kill_reason")}
        if self.hyst:
            out["hyst"] = {k: self.hyst[k] for k in HYST_FIELDS[2:]}
        if self.lane_opt:
            out["lane_opt"] = {k: self.lane_opt[k] for k in LANE_FIELDS[2:]}
        if self.stopline:
            out["stopline"] = {k: self.stopline[k] for k in STOPLINE_FIELDS[2:]}
        if self.bus:
            out["bus"] = {k: self.bus[k] for k in BUS_FIELDS[2:]}
        if self.od_status:
            out["od_persist"] = {k: self.od_status[k] for k in OD_REPORT_FIELDS}
        ba = self.bus_acc
        if ba[0]:
            out.update(mean_buses_active=round(ba[1] / ba[0], 2),
                       bus_mean_speed=round(ba[2] / ba[1], 3) if ba[1] else None,
                       bus_stopped_pct=round(100 * ba[3] / ba[1], 2) if ba[1] else None,
                       bus_clump_pct=round(100 * ba[4] / ba[1], 2) if ba[1] else None)
        if self.city:
            out["city"] = {k: dict(mean=round(statistics.fmean(v), 1), min=min(v), max=max(v), last=v[-1], n=len(v))
                           for k, v in self.city.items()}
        if self.od_repeat:
            out["od_repeat"] = self.od_repeat
        tm = sorted(t for t, _ in self.trips)
        rm = sorted(r for _, r in self.trips)
        q = lambda v, f: v[min(len(v) - 1, int(f * (len(v) - 1) + 0.5))] if v else None
        span = max(1, (self.t1 or 0) - (self.t0 or 0))
        out.update(trips_completed=len(tm),
                   trip_min_mean=round(statistics.fmean(tm), 2) if tm else None,
                   trip_min_p50=q(tm, 0.5), trip_min_p90=q(tm, 0.9), trip_min_p95=q(tm, 0.95),
                   road_min_mean=round(statistics.fmean(rm), 2) if rm else None, road_min_p50=q(rm, 0.5),
                   littles_law_min=round(out["mean_cars_on_links"] / (len(tm) / span), 2) if tm else None)
        return out


def atomic_write_json(path, obj, **kw):
    """Writes `obj` as JSON to `path` atomically (temp file in the same directory + os.replace), so a crash or
    Ctrl+C mid-write never leaves a truncated file behind (the previous version stays intact)."""
    d = os.path.dirname(os.path.abspath(path))
    os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=os.path.basename(path) + ".", suffix=".tmp", dir=d)
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(obj, f, **kw)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


class JsonlLog:
    """Append-only JSON-lines log, flushed per record: whatever happens later (crash, kill, drain failure),
    every record already appended is on disk."""

    def __init__(self, path):
        self.path = path
        self.f = None
        if path is not None:
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
            self.f = open(path, "a", encoding="utf-8")

    def write(self, kind, **rec):
        if self.f is None:
            return
        try:
            self.f.write(json.dumps({"kind": kind, "wall": round(time.time(), 3), **rec}, separators=(",", ":")) + "\n")
            self.f.flush()
        except (OSError, ValueError) as e:  # never let logging kill a run
            print(f"raw jsonl append failed ({e}); continuing without it", flush=True)
            self.close()

    def close(self):
        if self.f is not None:
            try:
                self.f.close()
            except OSError:
                pass
            self.f = None


def safe_label(label):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", label or "run")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("pid", type=int)
    ap.add_argument("--car", default=None, help="cartraffic object address hint (verified)")
    ap.add_argument("--clock-offset", type=int, default=420)
    ap.add_argument("--hz", type=float, default=2.0)
    ap.add_argument("--dll", default=DEFAULT_DLL)
    ap.add_argument("--days", type=int, default=3, choices=(2, 3, 4),
                    help="2: AB, 3: ABB, 4: ABBA (ignored when --pattern is given)")
    ap.add_argument("--pattern", default=None,
                    help="arbitrary day schedule of A (vanilla) and B (modded), e.g. abba or aabbbaa "
                         "(each modded block loads a fresh DLL copy)")
    ap.add_argument("--phase-hours", type=float, default=24.0, metavar="H",
                    help="game hours per phase in --pattern/--days (default 24; e.g. 30 for a 30h golden-save run)")
    ap.add_argument("--dry-init", action="store_true", help="init + graph + one sample, then exit")
    ap.add_argument("--align-hour", type=int, default=None, metavar="H",
                    help="wait (read-only) until the game clock reaches H:00 before day 1, so every A/B switch "
                         "happens at H:00 (e.g. 3 = 03:00 night lull); default: start immediately")
    ap.add_argument("--fixture", default="riverbend_ab_24h.json", help="summary file name under fixtures/")
    ap.add_argument("--raw", default="ab-day-riverbend-raw.json", help="raw trace file name under out/")
    ap.add_argument("--label", default="bpr", help="what the modded days run (stored in meta)")
    ap.add_argument("--stall-minutes", type=float, default=3.0,
                    help="stop gracefully (keeping partial results) if the game clock is frozen this long")
    ap.add_argument("--max-seconds", type=float, default=None,
                    help="stop gracefully (teardown + outputs) after this many wall seconds of sampling (smoke tests)")
    ap.add_argument("--stop-file", default=os.path.join(HERE, "out", "STOP"),
                    help="checked every loop iteration: when this file exists the run stops cleanly (stop_reason "
                         "stop_file: drain + unload, partial results and checkpoint written); a stale one is removed "
                         "at start")
    ap.add_argument("--abort-backlog-ratio", type=float, default=None, metavar="R",
                    help="opt-in: stop a modded (B) phase cleanly (stop_reason backlog_abort, partial results kept) "
                         "once --abort-backlog-samples consecutive samples carry more than R x the cars of day 1 at "
                         "the same game hour")
    ap.add_argument("--abort-backlog-samples", type=int, default=2, metavar="N",
                    help="consecutive samples over --abort-backlog-ratio before the abort (default 2)")
    ap.add_argument("--preset", default=None,
                    help="runtime preset for modded days: vanilla | v4 | v4_2a | v4_2b (sets SC13_SIM_RUNTIME_PRESET "
                         "before SdPrepare); omitted = runtime default, environment untouched")
    ap.add_argument("--speed-mult", type=float, default=1.0,
                    help="Ultra-Cheetah SC13_SPEED_MULT in [1, 4] on ALL days: > 1 also loads the DLL on A days with "
                         "preset=vanilla (zero traffic patches) so A and B run at the same sim speed; 1 = A days uninjected")
    ap.add_argument("--stopline-nudge", action="store_true", help="SC13_STOPLINE_NUDGE=1 (§30); needs a hysteresis --preset")
    ap.add_argument("--bus-declump", action="store_true",
                    help="SC13_BUS_DECLUMP=1 (Phase 3a bus de-clumping at 0x733df0) on modded days; any preset")
    ap.add_argument("--od-persist", action="store_true",
                    help="SC13_OD_PERSIST=1 (Phase 3c OD persistence: SelectKey x2 + ScanStop x4) on modded days")
    ap.add_argument("--od-mode", choices=("vanilla_plus", "full_overhaul"), default=None,
                    help="SC13_OD_MODE (needs --od-persist); runtime default vanilla_plus")
    ap.add_argument("--od-shadow", action="store_true",
                    help="SC13_OD_SHADOW=1 (needs --od-persist): roster + pins + detour counters only, no ScanStop "
                         "filtering and no PickNext steering (zero behaviour change)")
    ap.add_argument("--od-detour-ratio", type=float, default=None, metavar="R",
                    help="SC13_OD_DETOUR_RATIO in [1, 10] (needs --od-persist): per-origin detour cap ratio")
    ap.add_argument("--od-no-steer", action="store_true",
                    help="SC13_OD_STEER=0 (needs --od-persist, not --od-shadow): ablation, SelectKey pins + ScanStop "
                         "filter only, no commuter PickNext steering")
    ap.add_argument("--env", action="append", default=[], metavar="KEY=VALUE",
                    help="extra SC13_* runtime variable for modded days (e.g. SC13_LANE_OPT=0); repeatable")
    ap.add_argument("--hyst-min", type=float, default=None, help="SC13_HYST_MIN_M (m); needs --preset")
    ap.add_argument("--hyst-max", type=float, default=None, help="SC13_HYST_MAX_M (m); needs --preset")
    args = ap.parse_args()
    if (args.hyst_min is not None or args.hyst_max is not None or args.stopline_nudge) and not args.preset:
        ap.error("--hyst-min/--hyst-max/--stopline-nudge need --preset")
    if args.align_hour is not None and not 0 <= args.align_hour <= 23:
        ap.error("--align-hour must be in 0..23")
    if not 1.0 <= args.speed_mult <= 4.0:
        ap.error("--speed-mult must be in [1, 4]")
    if args.abort_backlog_ratio is not None and not (math.isfinite(args.abort_backlog_ratio)
                                                     and args.abort_backlog_ratio > 1.0):
        ap.error("--abort-backlog-ratio must be a finite ratio > 1")
    if args.abort_backlog_samples < 1:
        ap.error("--abort-backlog-samples must be >= 1")
    if not (math.isfinite(args.phase_hours) and args.phase_hours > 0.0):
        ap.error("--phase-hours must be a finite positive number")
    phase_min = max(1, int(round(args.phase_hours * 60.0)))
    runtime_env = {}  # modded (B) days
    if args.preset:
        runtime_env["SC13_SIM_RUNTIME_PRESET"] = args.preset
        if args.hyst_min is not None:
            runtime_env["SC13_HYST_MIN_M"] = repr(args.hyst_min)
        if args.hyst_max is not None:
            runtime_env["SC13_HYST_MAX_M"] = repr(args.hyst_max)
        if args.stopline_nudge:
            runtime_env["SC13_STOPLINE_NUDGE"] = "1"
    if args.bus_declump:
        runtime_env["SC13_BUS_DECLUMP"] = "1"
    if args.od_mode and not args.od_persist:
        ap.error("--od-mode needs --od-persist")
    if args.od_shadow and not args.od_persist:
        ap.error("--od-shadow needs --od-persist")
    if args.od_no_steer and (not args.od_persist or args.od_shadow):
        ap.error("--od-no-steer needs --od-persist (and is meaningless with --od-shadow)")
    if args.od_detour_ratio is not None:
        if not args.od_persist:
            ap.error("--od-detour-ratio needs --od-persist")
        if not (math.isfinite(args.od_detour_ratio) and 1.0 <= args.od_detour_ratio <= 10.0):
            ap.error("--od-detour-ratio must be in [1, 10]")
    if args.od_persist:
        runtime_env["SC13_OD_PERSIST"] = "1"
        if args.od_mode:
            runtime_env["SC13_OD_MODE"] = args.od_mode
        if args.od_shadow:
            runtime_env["SC13_OD_SHADOW"] = "1"
        if args.od_detour_ratio is not None:
            runtime_env["SC13_OD_DETOUR_RATIO"] = repr(args.od_detour_ratio)
        if args.od_no_steer:
            runtime_env["SC13_OD_STEER"] = "0"
    for kv in args.env:
        key, sep, value = kv.partition("=")
        if not sep or key not in RUNTIME_ENV:
            ap.error(f"--env {kv!r}: expected KEY=VALUE with KEY in {RUNTIME_ENV}")
        runtime_env[key] = value
    vanilla_env = {}  # A days: only when Ultra-Cheetah is on (otherwise A days stay uninjected)
    if args.speed_mult > 1.0:
        runtime_env["SC13_SPEED_MULT"] = repr(args.speed_mult)
        vanilla_env = {"SC13_SIM_RUNTIME_PRESET": "vanilla", "SC13_SPEED_MULT": repr(args.speed_mult)}

    # Resolve day schedule (either explicit --pattern like "aabbbaa" or legacy --days).
    if args.pattern:
        pat = args.pattern.strip().upper()
        if not pat or any(ch not in ("A", "B") for ch in pat):
            ap.error("--pattern must be non-empty and contain only A (vanilla) and B (modded)")
        phases = [f"day{i + 1}_{'vanilla' if ch == 'A' else 'modded'}" for i, ch in enumerate(pat)]
        is_modded_day = [ch == "B" for ch in pat]
    else:
        pat = {2: "AB", 3: "ABB", 4: "ABBA"}[args.days]
        phases = PHASES[:args.days] if args.days >= 3 else ["day1_vanilla", "day3_modded_steady"]
        is_modded_day = [ch == "B" for ch in pat]
    n_days = len(phases)

    log_path = os.path.join(tempfile.gettempdir(), "sc13-sim-runtime.log")
    log_start = os.path.getsize(log_path) if os.path.exists(log_path) else 0
    data = open(os.path.abspath(args.dll), "rb").read()
    sha = hashlib.sha256(data).hexdigest()
    print(f"DLL sha256 {sha}")

    def fresh_copy():
        # The game pins a loaded module, so every injection uses a new, uniquely named copy.
        path = os.path.join(tempfile.gettempdir(), f"sc13-sim-runtime-{sha[:8]}-{time.time_ns()}.dll")
        shutil.copyfile(os.path.abspath(args.dll), path)
        return path

    session = sc13probe.attach_verified(args.pid)
    sc = session.create_script(JS)
    sc.load()
    api = sc.exports_sync
    active = None  # None (uninjected) | "A" (preset vanilla + speed mult) | "B" (treatment)

    def clear_runtime_env():
        if runtime_env or vanilla_env:
            for name in RUNTIME_ENV:
                api.set_env(name, None)

    def read_opt(fn, st, fields):
        r = fn()
        return parse_struct(st, fields, r[1]) if r and r[0] == 0 else None

    def read_od():
        r = api.od_status()
        return parse_od(r[1]) if r and r[0] == 0 else None

    def read_hyst():
        h = api.hyst()
        return parse_hyst(h[1]) if h and h[0] == 0 else None

    # Features the modded (B) runtime environment asks for (flags or --env).
    want_od = runtime_env.get("SC13_OD_PERSIST") == "1"
    want_od_shadow = want_od and runtime_env.get("SC13_OD_SHADOW") == "1"
    want_bus = runtime_env.get("SC13_BUS_DECLUMP") == "1"
    fatal = {"reason": None, "detail": None}

    def admit_preflight():
        """Right after a modded SdAdmit: the requested hooks must really be live.
        Returns None, or a failure detail (the run aborts with "degraded_admit")."""
        problems = []
        oo = read_od() if (want_od or want_bus) else None
        if want_od:
            if oo is None:
                problems.append("Sc13OdStatus unreadable")
            elif want_od_shadow:
                if oo["installed_sites"] < 2 or oo["shadow"] != 1 or not oo["enabled"]:
                    problems.append(f"od shadow: sites {oo['installed_sites']} (want >= 2), shadow {oo['shadow']}, "
                                    f"enabled {oo['enabled']}")
            elif oo["installed_sites"] != 10 or oo["shadow"] != 0 or oo["steering_sites"] != 4 or not oo["enabled"]:
                problems.append(f"od active: sites {oo['installed_sites']} (want 10), shadow {oo['shadow']} (want 0), "
                                f"steering {oo['steering_sites']} (want 4), enabled {oo['enabled']}")
        if want_bus:
            bo = read_opt(api.bus_status, BUS, BUS_FIELDS)
            if bo is None or bo["sites_patched"] < 1 or not bo["enabled"]:
                problems.append(f"bus 0x733df0 hook not live: {bo and {k: bo[k] for k in ('sites_patched', 'enabled')}}")
            if oo is None or oo["installed_sites"] < 8:
                problems.append(f"bus ScanStop/PickNext hooks not live: od sites {oo and oo['installed_sites']} (want >= 8)")
        return "; ".join(problems) or None

    def drain_report_since(pos):
        """(restored, abandoned) of the runtime's last "unhooked:" log line after byte `pos`."""
        if not os.path.exists(log_path):
            return None
        with open(log_path, "rb") as f:
            f.seek(pos)
            text = f.read().decode("utf-8", "replace")
        hits = re.findall(r"unhooked: restored (\d+), abandoned (\d+)", text)
        return tuple(map(int, hits[-1])) if hits else None

    def wait_drain_report(pos, seconds=3.0):
        """drain_report_since(pos), polled briefly (the runtime may flush its log line a moment later)."""
        t_end = time.time() + seconds
        while True:
            r = drain_report_since(pos)
            if r is not None or time.time() >= t_end:
                return r
            time.sleep(0.1)

    def teardown():
        """Quiesce + drain. Returns None, or a failure detail ("drain_failed")."""
        problems = []
        log_pos = os.path.getsize(log_path) if os.path.exists(log_path) else 0
        r = api.call("SdQuiesce")
        print(f"SdQuiesce -> {SD.get(r, r)}")
        for _ in range(60):
            r = api.call("SdDrain")
            if r != 6:
                break
            time.sleep(0.25)
        print(f"SdDrain   -> {SD.get(r, r)}")
        if r != 0:
            problems.append(f"SdDrain -> {SD.get(r, r)} after retries")
        rep_drain = wait_drain_report(log_pos) if r == 0 else drain_report_since(log_pos)
        if rep_drain is None:
            # No proof that every site was restored: never treat silence as success.
            problems.append("no 'unhooked: restored N, abandoned M' drain report in the runtime log"
                            + ("" if os.path.exists(log_path) else f" ({log_path} missing)"))
        elif rep_drain[1] > 0:
            problems.append(f"{rep_drain[1]} hook site(s) abandoned (restored {rep_drain[0]})")
        try:
            st = api.status()
        except Exception as e:  # noqa: BLE001 - an unreadable status is a failed drain, not a crash
            st = None
            problems.append(f"runtime status read failed after drain ({e})")
        ps = None
        if st and st[0] == 0:
            ps = parse_status(st[1])
            if active == "B":
                raw["final_status"] = ps
            print("final runtime status:", {k: ps[k] for k in ("lifecycle", "kill_reason", "errors", "panics",
                                                               "pricing_ticks", "reapplied", "foreign")})
        elif st is not None:
            problems.append(f"runtime status unreadable after drain (rc {st[0] if st else st})")
        seg = {"kind": active, "final_status": ps}
        hs = read_hyst()
        if hs:
            seg["final_hyst"] = hs
            if active == "B":
                raw["final_hyst"] = hs
            print("final hyst status:", {k: hs[k] for k in HYST_FIELDS[2:]})
        lo = read_opt(api.lane_status, LANE, LANE_FIELDS)
        if lo:
            seg["final_lane_opt"] = lo
            print("final lane_opt status:", {k: lo[k] for k in LANE_FIELDS[2:]})
        so = read_opt(api.stopline_status, STOPLINE, STOPLINE_FIELDS)
        if so:
            seg["final_stopline"] = so
            print("final stopline status:", {k: so[k] for k in STOPLINE_FIELDS[2:]})
        bo = read_opt(api.bus_status, BUS, BUS_FIELDS)
        if bo:
            seg["final_bus"] = bo
            print("final bus status:", {k: bo[k] for k in BUS_FIELDS[2:]})
        oo = read_od()
        if oo:
            seg["final_od_persist"] = oo
            print("final od_persist status:", {k: oo[k] for k in OD_REPORT_FIELDS})
        elif active == "B" and (want_od or want_bus):
            problems.append("Sc13OdStatus unreadable after drain (cannot prove the OD sites were restored)")
        # Nothing may stay patched after a drain.
        left = {"hyst": hs and hs["installed_sites"], "lane": lo and (lo["veto_patched"] or lo["entry_installed"]),
                "bus": bo and bo["sites_patched"], "od": oo and oo["installed_sites"]}
        left = {k: v for k, v in left.items() if v}
        if left:
            problems.append(f"sites still installed after drain: {left}")
        detail = "; ".join(problems) or None
        seg["drain_ok"] = detail is None
        if detail:
            seg["drain_failed"] = detail
            print(f"DRAIN FAILED: {detail}", flush=True)
        raw["segments"].append(seg)
        clear_runtime_env()
        return detail
    accs = {}
    raw = {"meta": {}, "samples": {p: [] for p in phases}, "status": [], "hyst": [], "segments": []}
    stop_reason = "complete"
    day_info = {}  # phase -> start tick / wall / cars / pop / funds, last tick / wall
    ctx = {"nl": 0, "T0": None, "rate": None}
    out_dir = os.path.join(HERE, "out")
    label = safe_label(args.label)
    ckpt_path = os.path.join(out_dir, f"{label}-checkpoint.json")
    if not args.dry_init and os.path.exists(args.stop_file):
        print(f"removing stale stop file {args.stop_file}", flush=True)
        os.remove(args.stop_file)
    jl = JsonlLog(None if args.dry_init else os.path.join(out_dir, f"{label}-raw.jsonl"))
    jl.write("start", label=args.label, pattern=pat, phases=phases, dll_sha256=sha, argv=sys.argv[1:],
             runtime_env=runtime_env, vanilla_env=vanilla_env)

    def day_payload(p):
        a = accs.get(p)
        if a is None or not a.series:
            return None
        info = dict(day_info.get(p) or {})
        if info.get("last_tick") is not None and info.get("start_tick") is not None:
            gm = info["last_tick"] - info["start_tick"]
            ws = info["last_wall"] - info["start_wall"]
            info["game_minutes"] = gm
            info["wall_seconds"] = round(ws, 1)
            info["wall_seconds_per_game_hour"] = round(60 * ws / gm, 2) if gm > 0 else None
        return {"day_info": info, "scorecard": a.scorecard(), "hourly": a.hourly(), "per_link": a.per_link(ctx["nl"]),
                "trips": a.trips, "od": a.od, "city": a.city}

    def checkpoint(reason):
        """Atomic snapshot of every day measured so far (per-day scorecard, hourly, per-link, per-trip data):
        written at each day / phase boundary and on every exit path, so no stop can lose a completed day."""
        if args.dry_init:
            return
        days = {}
        for p in phases:
            d = day_payload(p)
            if d is not None:
                days[p] = d
        obj = {"meta": {"label": args.label, "pattern": pat, "phases": phases, "checkpoint": reason,
                        "stop_reason": stop_reason, "fatal": dict(fatal), "T0": ctx["T0"],
                        "game_minutes_per_wall_s": ctx["rate"], "dll_sha256": sha, "written": time.time(),
                        "clock_offset": args.clock_offset},
               "days": days, "segments": raw["segments"]}
        atomic_write_json(ckpt_path, obj, separators=(",", ":"))
        jl.write("checkpoint", reason=reason, days=sorted(days),
                 day_info={p: d["day_info"] for p, d in days.items()})
        print(f"checkpoint ({reason}): {len(days)} day(s) -> {ckpt_path}", flush=True)

    try:
        info = api.init(args.car)
        print("init:", info)
        g = api.graph()
        chunk = lambda a, k: [a[i:i + k] for i in range(0, len(a), k)]
        nodes = chunk(g["nodes"], 3)
        links = chunk(g["links"], 7)
        lens = g["lens"]
        flags = g["flags"]
        segs = chunk(g["segs"], 6)
        nl = len(links)
        nd = 2 * nl
        assert nl and len(lens) == nl and len(flags) == len(segs), "graph vectors inconsistent"
        ctx["nl"] = nl
        print(f"graph: {len(nodes)} nodes, {nl} links, {len(segs)} segments")

        res_idx = {}
        try:
            want = {fnv1(n): n for n in CITY_RESOURCES}
            res_idx = {want[m]: i for m, i in api.resolve_res(list(want))}
        except Exception as e:  # noqa: BLE001 - fail soft: zero-patch extras only
            print(f"city resources unavailable ({e})")
        print(f"city resources: {len(res_idx)}/{len(CITY_RESOURCES)} resolved")
        bus_entries = []
        try:
            bus_entries = api.entries_by_mid(list(BUS_MIDS))
            api.set_bus_entries([j for j, _ in bus_entries])
        except Exception as e:  # noqa: BLE001
            print(f"bus entries unavailable ({e})")
        print("bus TransportEntries:", {BUS_MIDS[m]: j for j, m in bus_entries} or "none")

        def read_city():
            if not res_idx:
                return {}
            try:
                vals = api.city_res(list(res_idx.values()))
            except Exception:  # noqa: BLE001
                return {}
            return {n: vals[str(i)][0] for n, i in res_idx.items() if str(i) in vals}

        if args.dry_init:
            print("dry-init city resources:", read_city())
            smp = api.sample()
            nc = sum(smp['counts'])
            print(f"dry-init sample: tick {smp['tick']}, cars {nc}, real mean speed "
                  f"{sum(smp['spd']) / max(1, nc - smp['cause'][6]):.1f}, stopped {sum(smp['stop'])} "
                  f"(red/exitClear/atline/yield/allway/queued/miss {smp['cause']}), max stopped queue {max(smp['stop'])}, "
                  f"extra nz {sum(1 for v in smp['extra'] if v)}, sig {smp['sig']}, bus {smp.get('bus')}")
            return 0
        # Wait for the clock to run, then measure speed.
        t_start = api.tick()
        w0 = time.time()
        while api.tick() == t_start:
            if time.time() - w0 > 2:
                print("game clock not advancing (paused?) - waiting...")
                w0 = time.time()
            time.sleep(0.25)
        a_t, a_w = api.tick(), time.time()
        time.sleep(3.0)
        b_t, b_w = api.tick(), time.time()
        rate = (b_t - a_t) / (b_w - a_w)
        ctx["rate"] = round(rate, 3)
        total_min = n_days * phase_min
        print(f"game speed: {rate:.2f} game min / s -> one phase ({args.phase_hours:g}h) ~ {phase_min / max(rate, 1e-6) / 60:.1f} min, "
              f"{n_days} phases ({pat}) ~ {total_min / max(rate, 1e-6) / 60:.1f} min wall")
        hhmm = lambda t: "%02d:%02d" % divmod((t + args.clock_offset) % DAY, 60)
        if args.align_hour is not None:
            target = args.align_hour * 60
            wait_min = (target - (api.tick() + args.clock_offset)) % DAY
            print(f"aligning day 1 to {args.align_hour:02d}:00: waiting ~{wait_min} game min "
                  f"(~{wait_min / max(rate, 1e-6) / 60:.1f} min wall), read-only", flush=True)
            while True:
                t = api.tick()
                if (t + args.clock_offset - target) % DAY < 30:  # first poll at/after H:00 (polled ~4x per game minute)
                    break
                time.sleep(0.25)
            T0 = t - (t + args.clock_offset - target) % DAY
        else:
            T0 = api.tick()
        ctx["T0"] = T0
        b_indices = [i for i, m in enumerate(is_modded_day) if m]
        b_start = b_indices[0] if b_indices else n_days
        b_end = (b_indices[-1] + 1) if b_indices else n_days
        print(f"T0 = tick {T0} ({hhmm(T0)}); pattern {pat} (modded days {b_start + 1}..{b_end})"
              + (f"; Ultra-Cheetah x{args.speed_mult:g} on all days" if vanilla_env else ""))
        for p in phases:
            accs[p] = DayAcc(nd)
        last = None
        last_city_hour = None
        last_advance = time.time()
        next_report = T0
        period = 1.0 / args.hz
        t_sampling = time.time()
        last_phase = None
        backlog_hits = 0
        while True:
            try:
                t_loop = time.time()
                if os.path.exists(args.stop_file):
                    stop_reason = "stop_file"
                    print(f"stop file {args.stop_file} found - stopping cleanly (drain + partial results)", flush=True)
                    break
                if args.max_seconds is not None and t_loop - t_sampling > args.max_seconds:
                    stop_reason = f"max-seconds {args.max_seconds:g}"
                    print(f"{stop_reason} reached - stopping cleanly", flush=True)
                    break
                s = api.sample()
                tick = s["tick"]
                for tr in s.get("trips_done") or []:
                    c, f, e = tr[0], tr[1], tr[2]
                    kd = (e - T0) // phase_min
                    # Only trips that started (created) and ended inside the same phase: no left/right censoring.
                    if 0 <= kd < n_days and c >= T0 + kd * phase_min and accs[phases[kd]].t0 is not None:
                        accs[phases[kd]].trips.append((e - c, e - f))
                        od = None
                        if len(tr) >= 5 and tr[3] >= 0 and tr[4] is not None and tr[4] >= 0:
                            od = (tr[3], tr[4])
                            accs[phases[kd]].od.append(od)
                        jl.write("trip", phase=phases[kd], created=c, first=f, end=e, od=od)
                if tick >= T0 + total_min:
                    break
                if tick == last:
                    if time.time() - last_advance > 60 * args.stall_minutes:
                        # E.g. the game auto-paused (bankruptcy dialog, menu): stop
                        # cleanly and keep what was measured.
                        stop_reason = f"game clock frozen at tick {tick} for {args.stall_minutes} min"
                        print(f"[{hhmm(tick)}] {stop_reason} - stopping with partial results", flush=True)
                        break
                    time.sleep(period)
                    continue
                last = tick
                last_advance = time.time()
                k = min((tick - T0) // phase_min, n_days - 1)
                phase = phases[k]
                if phase != last_phase:
                    if last_phase is not None:
                        # Day / phase boundary: the finished day is on disk before anything else happens.
                        checkpoint(f"day_end {last_phase}")
                    last_phase = phase
                want_mod = is_modded_day[k]
                desired = "B" if want_mod else ("A" if vanilla_env else None)
                if active is not None and desired != active:
                    print(f"[{hhmm(tick)}] removing runtime ({active}) at tick {tick} for {phase}")
                    detail = teardown()
                    active = None
                    if detail:
                        # Never silently advance to the next (e.g. day-4 A) phase.
                        fatal.update(reason="drain_failed", detail=detail)
                        stop_reason = "drain_failed"
                        break
                    continue
                if desired is not None and active is None:
                    env = runtime_env if desired == "B" else vanilla_env
                    for name, value in env.items():
                        if not api.set_env(name, value):
                            raise RuntimeError(f"SetEnvironmentVariableW({name}) failed")
                    base = api.load(fresh_copy())
                    active = desired
                    r = api.prepare()
                    clear_runtime_env()  # SdPrepare read the preset; uninjected days see a clean environment
                    if env:
                        print(f"[{hhmm(tick)}] runtime env ({desired}) {env}")
                    print(f"[{hhmm(tick)}] injected ({desired}) at tick {tick}: module {base}, SdPrepare -> {SD.get(r, r)}", end="")
                    if r != 0:
                        print(" - ABORT (runtime stayed vanilla)")
                        stop_reason = "prepare_failed"
                        break
                    r = api.call("SdAdmit")
                    print(f", SdAdmit -> {SD.get(r, r)}")
                    if r != 0:
                        stop_reason = "admit_failed"
                        break
                    if desired == "B":
                        detail = admit_preflight()
                        if detail:
                            # Fail fast: never run a 24-min benchmark on a degraded stack.
                            print(f"[{hhmm(tick)}] PRE-FLIGHT FAILED (degraded_admit): {detail}", flush=True)
                            fatal.update(reason="degraded_admit", detail=detail)
                            stop_reason = "degraded_admit"
                            break
                        print(f"[{hhmm(tick)}] pre-flight ok: od {want_od} (shadow {want_od_shadow}), bus {want_bus}")
                    continue  # first sample after the hook is live
                hour = ((tick + args.clock_offset) % DAY) // 60
                first_of_day = accs[phase].t0 is None
                accs[phase].add(s, hour)
                cars_now = sum(s["counts"])
                snap = None
                if res_idx and (hour != last_city_hour or first_of_day):
                    last_city_hour = hour
                    snap = read_city()
                    for name, v in snap.items():
                        accs[phase].city.setdefault(name, []).append(v)
                    raw.setdefault("city", []).append({"tick": tick, **snap})
                    jl.write("city", phase=phase, tick=tick, values=snap)
                if first_of_day:
                    snap = snap or {}
                    day_info[phase] = dict(start_tick=tick, start_wall=round(time.time(), 3), start_cars=cars_now,
                                           start_pop=snap.get("totalresidents"), start_funds=snap.get("simoleons"),
                                           runtime=active)
                    print(f"[{hhmm(tick)}] {phase} starts: cars {cars_now}, pop {day_info[phase]['start_pop']}, "
                          f"funds {day_info[phase]['start_funds']}, runtime {active}", flush=True)
                day_info[phase].update(last_tick=tick, last_wall=round(time.time(), 3))
                rec = {"tick": tick, "counts": s["counts"], "stop": s["stop"],
                       "spd": [round(x, 3) for x in s["spd"]],
                       "lane": [round(x, 3) for x in s["lane"]], "cause": s["cause"],
                       "extra": [round(x, 2) for x in s["extra"]], "median": s["median"], "sig": s["sig"]}
                raw["samples"][phase].append(rec)
                jl.write("sample", phase=phase, hour=hour, bus=s.get("bus"), **rec)
                if active is not None:
                    st = api.status()
                    if st and st[0] == 0:
                        ps = parse_status(st[1])
                        if not ps.get("engine_busy"):
                            accs[phase].status = ps
                        raw["status"].append({"tick": tick, **ps})
                    hs = read_hyst()
                    if hs and hs["installed_sites"]:
                        accs[phase].hyst = hs
                        if tick >= next_report:
                            raw["hyst"].append({"tick": tick, **hs})
                    lo = read_opt(api.lane_status, LANE, LANE_FIELDS)
                    if lo and (lo["veto_patched"] or lo["entry_installed"]):
                        accs[phase].lane_opt = lo
                    so = read_opt(api.stopline_status, STOPLINE, STOPLINE_FIELDS)
                    if so and so["armed"]:
                        accs[phase].stopline = so
                    bo = read_opt(api.bus_status, BUS, BUS_FIELDS)
                    if bo and bo["sites_patched"]:
                        accs[phase].bus = bo
                    oo = read_od()
                    if oo and (oo["installed_sites"] or oo["enabled"]):
                        accs[phase].od_status = oo
                # Opt-in backlog guard: a modded phase whose car count runs away from day 1 at the same hour.
                if args.abort_backlog_ratio is not None and want_mod and phase != phases[0]:
                    ref = accs[phases[0]].hours[hour]
                    ref_cars = ref["cars"] / ref["samples"] if ref["samples"] else None
                    if ref_cars and cars_now > args.abort_backlog_ratio * ref_cars:
                        backlog_hits += 1
                        if backlog_hits >= args.abort_backlog_samples:
                            stop_reason = "backlog_abort"
                            msg = (f"{cars_now} cars > {args.abort_backlog_ratio:g} x day-1 {ref_cars:.0f} at "
                                   f"{hour:02d}h for {backlog_hits} consecutive samples")
                            raw.setdefault("backlog_abort", {}).update(phase=phase, tick=tick, detail=msg)
                            print(f"[{hhmm(tick)}] BACKLOG ABORT: {msg} - stopping cleanly", flush=True)
                            break
                    else:
                        backlog_hits = 0
                if tick >= next_report:
                    tot = accs[phase].series[-1]
                    line = (f"[{hhmm(tick)}] {phase:20s} cars {tot['cars']:4d} stopped {100 * tot['stopped'] / max(tot['cars'], 1):5.1f}% "
                            f"spd {tot['mean_speed']:6.1f} maxq {tot['max_queue']:3d} maxStopQ {tot['max_stopq']:3d} "
                            f"jam10 {tot['jam10']:3d} extra nz {tot['extra_nonzero']:3d} "
                            f"sum {tot['extra_sum']:8.0f}")
                    if active is not None and accs[phase].status:
                        ps = accs[phase].status
                        line += f" | rt err {ps['errors']} panics {ps['panics']} cities {ps['cities']} price {ps['pricing_ticks']}"
                    if active is not None and accs[phase].hyst:
                        hs = accs[phase].hyst
                        line += (f" | hyst sites {hs['installed_sites']} calls {hs['calls']} switched {hs['switched']} "
                                 f"kept {hs['kept']} gated {hs['gated_skip']} err {hs['errors']}")
                    if active is not None and accs[phase].stopline:
                        so = accs[phase].stopline
                        line += f" | stopline nudges {so['nudges']} kept {so['kept']} err {so['errors']}"
                    if active is not None and accs[phase].lane_opt:
                        lo = accs[phase].lane_opt
                        line += f" | lane decisions {lo['decisions']} changed {lo['changed_lane']} err {lo['errors']}"
                    if active is not None and accs[phase].bus:
                        bo = accs[phase].bus
                        line += (f" | bus calls {bo['bus_calls']} promoted {bo['promoted']} kept {bo['kept']} "
                                 f"overflow {bo['overflow_departures']} err {bo['errors']}")
                    if active is not None and accs[phase].od_status:
                        oo = accs[phase].od_status
                        line += (f" | od sites {oo['installed_sites']} pins {oo['active_pins']} out {oo['outbound_pinned']} "
                                 f"home {oo['return_home_pinned']} match {oo['reserve_matched']} filt {oo['reserve_filtered']} "
                                 f"fallback {oo['full_target_fallbacks']} err {oo['errors']}")
                        if oo["version"] is not None and oo["version"] >= 2 and oo["shadow"] is not None:
                            line += (f" shadow {oo['shadow']} steer {oo['steering_sites']} roster {oo['roster_residences']}/"
                                     f"{oo['roster_workplaces']} wpmap {oo['roster_wp_mapped']} spin {oo['shadow_pinned']} "
                                     f"detour {oo['shadow_detour_mean_m']} pick {oo['pick_overrides']}/{oo['pick_kept']} "
                                     f"unreach {oo['pin_unreachable']} frame_mm {oo['frame_mismatch']} "
                                     f"pool_mm {oo['pool_mismatch']}")
                    line += f" | trips done {len(accs[phase].trips)} active {s.get('trips_active', 0)}"
                    if s.get("bus"):
                        b = s["bus"]
                        line += f" | buses {b[0]} stopped {b[2]} clumped {b[3]}"
                    print(line, flush=True)
                    next_report = tick + 120
                time.sleep(max(0.0, period - (time.time() - t_loop)))
            except KeyboardInterrupt:
                stop_reason = "interrupted"
                print("interrupted - stopping with partial results (drain + checkpoint)", flush=True)
                break
    except KeyboardInterrupt:
        stop_reason = "interrupted"
        print("interrupted before sampling - draining", flush=True)
    except BaseException as e:
        if fatal["reason"] is None:
            fatal.update(reason="exception", detail=f"{type(e).__name__}: {e}")
        stop_reason = "exception"
        raise
    finally:
        try:
            if active is not None:
                try:
                    detail = teardown()
                except KeyboardInterrupt:
                    detail = "teardown interrupted (Ctrl+C) - the DLL may still be loaded"
                except Exception as e:  # noqa: BLE001 - keep the checkpoint below no matter what
                    detail = f"teardown raised {type(e).__name__}: {e}"
                if detail and fatal["reason"] is None:
                    fatal.update(reason="drain_failed", detail=detail)
                    stop_reason = "drain_failed"
        finally:
            # Partial results are on disk whatever happened (stop file, Ctrl+C, fatal, exception).
            try:
                checkpoint(f"final ({fatal['reason'] or stop_reason})")
            except Exception as e:  # noqa: BLE001
                print(f"final checkpoint failed ({e})", flush=True)
            jl.write("end", stop_reason=stop_reason, fatal=dict(fatal))
            jl.close()
            try:
                sc.unload()
            except Exception:  # noqa: BLE001
                pass
            try:
                session.detach()
            except Exception:  # noqa: BLE001
                pass

    if fatal["reason"] is not None:
        # Keep the raw segments (and every completed day, see the checkpoint) for diagnosis, then exit non-zero.
        raw["meta"] = {"label": args.label, "pattern": pat, "stop_reason": fatal["reason"],
                       "fatal": dict(fatal), "dll_sha256": sha, "checkpoint": ckpt_path}
        raw["day_info"] = day_info
        atomic_write_json(os.path.join(out_dir, args.raw), raw)
        print(f"FATAL {fatal['reason']}: {fatal['detail']} (partial days in {ckpt_path})", flush=True)
        return 2
    if not accs:
        return 1
    # ---- outputs
    fix_dir = os.path.join(HERE, "fixtures")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(fix_dir, exist_ok=True)
    runtime_log = []
    if os.path.exists(log_path):
        with open(log_path, "rb") as f:
            f.seek(log_start)
            runtime_log = [ln.split("] ", 1)[-1] for ln in f.read().decode("utf-8", "replace").splitlines()
                           if "[sc13 sim-runtime]" in ln]
    meta = dict(label=args.label, pattern=pat, stop_reason=stop_reason, runtime_log=runtime_log, clock="sim+0x17a0 u32 game minutes; minute_of_day = (tick + clock_offset) % 1440",
                clock_offset=args.clock_offset, game_minutes_per_wall_s=round(rate, 3), T0=T0,
                dll_sha256=sha, stopped_threshold=1.0, sample_hz=args.hz, metrics_version=2,
                preset=args.preset, hyst_min_m=args.hyst_min, hyst_max_m=args.hyst_max,
                speed_mult=args.speed_mult, stopline_nudge=args.stopline_nudge, bus_declump=args.bus_declump, od_persist=args.od_persist, od_mode=args.od_mode,
                od_shadow=args.od_shadow, od_detour_ratio=args.od_detour_ratio,
                extra_env=args.env, od_no_steer=args.od_no_steer,
                abort_backlog_ratio=args.abort_backlog_ratio, checkpoint=ckpt_path,
                align_hour=args.align_hour, city_resources=sorted(res_idx), bus_entries={BUS_MIDS[m]: j for j, m in bus_entries},
                trip_method="trip = (transaction idx, created tick trans+0xc0); end = last tick on a link before the "
                            "agent left cartraffic +0x1d0 (or the slot was re-created); counted on its end day only if "
                            "created on that day; trip_min = end - created, road_min = end - first tick on a link",
                speed_source="agent +0x15c via cartraffic +0x1d0 hash map (real speed); lane = link entry +8 (lane index + 0.5)",
                signal_counters="cTransportSignal +0x74 redirects / +0x78 fallbacks" if info.get("signal") else None)
    raw["meta"] = meta
    raw["day_info"] = day_info
    atomic_write_json(os.path.join(out_dir, args.raw), raw)
    print("runtime log:")
    for ln in runtime_log:
        print("  " + ln)
    # §33 zero-patch Phase 3c proxy: share of a day's trips whose (source unit -> end link-dir) was already
    # seen for that source unit on the previous day (among source units active on both days), and the
    # within-day share of trips that end on their source unit's modal end link-dir.
    prev = None
    for p, a in accs.items():
        by_src = {}
        for src, ld in a.od:
            by_src.setdefault(src, []).append(ld)
        modal = sum(max(lds.count(x) for x in set(lds)) for lds in by_src.values() if len(lds) > 1)
        multi = sum(len(lds) for lds in by_src.values() if len(lds) > 1)
        rep_d = dict(trips=len(a.od), sources=len(by_src),
                     within_day_modal_pct=round(100 * modal / multi, 2) if multi else None)
        if prev is not None:
            hits = tot = 0
            for src, lds in by_src.items():
                seen = prev.get(src)
                if seen:
                    tot += len(lds)
                    hits += sum(1 for x in lds if x in seen)
            rep_d.update(prev_day_trips_comparable=tot, prev_day_same_end_pct=round(100 * hits / tot, 2) if tot else None)
        a.od_repeat = rep_d
        prev = {src: set(lds) for src, lds in by_src.items()}
    summary = {
        "meta": {k: meta[k] for k in ("label", "pattern", "stop_reason", "runtime_log", "clock", "clock_offset", "game_minutes_per_wall_s",
                                      "stopped_threshold", "sample_hz", "signal_counters", "metrics_version", "speed_source",
                                      "preset", "hyst_min_m", "hyst_max_m", "speed_mult", "stopline_nudge", "bus_declump", "od_persist", "od_mode",
                                      "od_shadow", "od_detour_ratio", "od_no_steer", "abort_backlog_ratio",
                                      "align_hour", "city_resources", "bus_entries", "extra_env", "trip_method")},
        "graph": {
            "nodes_xz": [[round(n[0], 2), round(n[2], 2)] for n in nodes],
            "links": [[l[0], l[1], round(lens[i], 2), segs[l[6]][0] if 0 <= l[6] < len(segs) else -1,
                       (flags[l[6]] & 1) if 0 <= l[6] < len(flags) else 1] for i, l in enumerate(links)],
            "link_fields": ["nodeA", "nodeB", "length_m", "road_type", "excluded"],
        },
        "per_link_fields": ["dir0_mean_cars", "dir0_mean_speed", "dir0_stopped_frac", "dir0_mean_extra_m", "dir0_mean_lane",
                            "dir1_mean_cars", "dir1_mean_speed", "dir1_stopped_frac", "dir1_mean_extra_m", "dir1_mean_lane"],
        "days": {p: {"scorecard": a.scorecard(), "hourly": a.hourly(), "per_link": a.per_link(nl),
                     "day_info": (day_payload(p) or {}).get("day_info")} for p, a in accs.items()},
    }
    atomic_write_json(os.path.join(fix_dir, args.fixture), summary, separators=(",", ":"))
    print("\nSCORECARD")
    keys = ["samples", "mean_cars_on_links", "stopped_pct", "mean_speed", "median_speed", "mean_max_queue",
            "p95_max_queue", "peak_max_queue", "mean_jam10", "mean_jam15", "mean_max_stopped_queue",
            "p95_max_stopped_queue", "peak_max_stopped_queue", "mean_stop_jam5", "mean_stop_jam10", "mean_lane_coord",
            "trips_completed", "trip_min_mean", "trip_min_p50", "trip_min_p90", "trip_min_p95", "road_min_mean",
            "road_min_p50", "littles_law_min",
            "agent_lookup_misses", "extra_nonzero", "extra_sum_m",
            "extra_max_m", "signal_redirects_per_game_hour", "signal_fallbacks_per_game_hour",
            "mean_buses_active", "bus_mean_speed", "bus_stopped_pct", "bus_clump_pct"]
    print(f"{'metric':32s}" + "".join(f"{p:>22s}" for p in accs))
    for k in keys:
        print(f"{k:32s}" + "".join(f"{str(a.scorecard().get(k, '-')):>22s}" for a in accs.values()))
    for k in ("prev_day_same_end_pct", "within_day_modal_pct", "prev_day_trips_comparable"):
        print(f"od_{k:29s}" + "".join(f"{str((a.od_repeat or {}).get(k, '-')):>22s}" for a in accs.values()))
    names = sorted({n for a in accs.values() for n in a.city})
    for n in names:
        print(f"city_{n:27s}" + "".join(f"{str(round(statistics.fmean(a.city[n]), 1)) if a.city.get(n) else '-':>22s}"
                                         for a in accs.values()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
