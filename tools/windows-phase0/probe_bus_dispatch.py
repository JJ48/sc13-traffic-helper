"""Probe 1 — bus arrivals, redirects and stop dispatch (read-only, ONE session).

Layouts this relies on (EA App 10.3.6.0, see PHASE1_FINDINGS.md §14):
  * agent simulator `sim` (vtable 0xd20888): transactions = 200-byte records at
    [sim+0x166c]; generation per slot at [sim+0x165c] (bit 0 set = free slot);
    unit records = 896 bytes at [sim+0x554].
  * transaction +0x00 = TransportEntry index, +0x04 = handler ID,
    +0x08 = source unit handle {idx, gen}, +0x10 = destination unit handle.
  * TransportEntry table = std::deque of 212-byte entries (4 per block) at
    [[sim+0x10]+0x284] (begin iterator) / +0x294 (end); entry +0x08 = mID
    (FNV-1 of the lower-cased name, e.g. fnv1("bust2") = 0xDF88E6C3), +0xac = handler.
  * unit-type defs = std::deque of 0x440-byte entries at [[sim+0x10]+0x1b0].
  * ArriveUnload 0x729ed0 (cTransportVehicle, thiscall, ret 0x10):
    (transactionIdx, link, dir, f32 pos 0..1) -> bool.
  * per-link vehicle lists at transport+0x110 (56-byte record per link,
    vectors at +0x18/+0x28 of 20-byte {f32 pos, f32, f32 speed, f32, i32 transactionIdx}).

Hooks, for `seconds` (bus = transaction whose TransportEntry mID is a bus name below):
  * 0x729160 cTransportVehicle slot 32 "PickNextStop"(transactionIdx): log for buses
    with the vehicle's line/depot id (rec92+0x30), the global RNG (0xe7ad80) before/after
    and the resulting destination and waypoint queue (agent+0xcc, 12-byte entries).
  * 0x722130 DispatchToWaypoint(agent, rec92, transactionIdx): CanRedirect+DoRedirect
    to the queue head; log for buses (remembers each bus's cVehicleAgent*).
  * 0x729ed0 ArriveUnload: every call, with the transaction's TransportEntry,
    destination unit, the 92-byte per-vehicle record before/after, return value.
  * 0x5df580 DoRedirect: full log for bus transactions, counts for the rest.
  * 0x83eda0 (per-tick sweep, shared base slot 38): collects the transport objects.
And a 1 Hz sampler: every bus on every link of every transport object
(position, speed, destination unit), plus a census of live bus transactions.

usage: probe_bus_dispatch.py <pid> <seconds> <out.json>
"""
import json
import sys
import time

import sc13probe


def fnv1(s: str) -> int:
    h = 0x811C9DC5
    for c in s.lower().encode():
        h = ((h * 0x01000193) & 0xFFFFFFFF) ^ c
    return h


BUS_NAMES = ["bust1", "bust2", "schoolbust1", "schoolbust2", "coacht1", "coacht2"]
# unit-type indices seen live in Riverbend (10.3.6.0): 574 = bus stop (mID 0xfe043fdc), 1026 = depot bay (0x06dca4b9)
STOP_UNIT_TYPES = [574, 1026]
UNIT_NAMES = ["busstop", "busdepot", "bustermina", "busterminal", "schoolbusstop", "busstation", "coachstation"]

JS = r"""
var BUSIDS = %BUSIDS%;
var t0 = Date.now(), log = [], counts = {}, samples = [], census = [], hooks = [], transports = {}, sim = null;
var STOPTYPES = %STOPTYPES%, stopLog = [];
var entryMid = null, busEntry = {}, unitTypeMid = null;
function hex(p, n) { try { return Array.from(new Uint8Array(p.readByteArray(n))).map(function (b) { return ('0' + b.toString(16)).slice(-2); }).join(''); } catch (e) { return null; } }
function rtti(p) { try { var vt = p.readPointer(); return vt.sub(4).readPointer().add(0xc).readPointer().add(8).readCString(); } catch (e) { return null; } }
function walkDeque(g, off, es, n) {
  var out = [];
  try {
    var cur = g.add(off).readPointer(), last = g.add(off + 8).readPointer(), node = g.add(off + 12).readPointer();
    var end = g.add(off + 16).readPointer();
    for (var i = 0; i < 5000 && !cur.equals(end); i++) {
      out.push(cur.add(8).readU32());
      cur = cur.add(es);
      if (cur.equals(last)) { node = node.add(4); cur = node.readPointer(); last = cur.add(es * 4); }
    }
  } catch (e) { out.push(-1); }
  return out;
}
function initTables(s) {
  var g = s.add(0x10).readPointer();
  entryMid = walkDeque(g, 0x284, 0xd4); unitTypeMid = walkDeque(g, 0x1b0, 0x440);
  for (var i = 0; i < entryMid.length; i++) if (BUSIDS.indexOf(entryMid[i] >>> 0) >= 0) busEntry[i] = entryMid[i] >>> 0;
}
function ntrans(s) { return (s.add(0x1660).readPointer().sub(s.add(0x165c).readPointer()).toInt32()) >> 2; }
function tr(s, idx) { return s.add(0x166c).readPointer().add(idx * 0xc8); }
function unitInfo(s, u) {
  try { if (u < 0) return null; var r = s.add(0x554).readPointer().add(u * 0x380); var ty = r.readU32();
    return { u: u, type: ty, mid: unitTypeMid && ty < unitTypeMid.length ? (unitTypeMid[ty] >>> 0) : null,
             f: [0x20, 0x24, 0x28, 0x2c, 0x30].map(function (o) { return r.add(o).readFloat(); }) }; } catch (e) { return null; }
}
function transInfo(s, idx) {
  try { var t = tr(s, idx), e = t.readU32();
    return { idx: idx, entry: e, mid: entryMid && e < entryMid.length ? (entryMid[e] >>> 0) : null, handler: t.add(4).readU32(),
             src: t.add(8).readS32(), dst: t.add(0x10).readS32(), gen: s.add(0x165c).readPointer().add(idx * 4).readU32(), head: hex(t, 0x30) }; } catch (e) { return null; }
}
function isBusTrans(s, idx) { try { return busEntry.hasOwnProperty(tr(s, idx).readU32()); } catch (e) { return false; } }
hooks.push(Interceptor.attach(ptr(0x5df580), { onEnter: function (a) {
  if (!sim) { sim = this.context.ecx; initTables(sim); }
  var ag = a[0].toInt32(), u = a[1].toInt32(), ty = a[2].toInt32();
  var e = -1; try { e = tr(sim, ag).readU32(); } catch (x) {}
  var k = this.returnAddress + '|' + e; counts[k] = (counts[k] || 0) + 1;
  var ut = -1; try { ut = sim.add(0x554).readPointer().add(u * 0x380).readU32(); } catch (x) {}
  if (STOPTYPES.indexOf(ut) >= 0) { var k2 = 'stop|' + this.returnAddress + '|' + e + '|' + ty; counts[k2] = (counts[k2] || 0) + 1;
    if (stopLog.length < 3000) stopLog.push({ t: Date.now() - t0, caller: this.returnAddress.toString(), trans: transInfo(sim, ag), unit: u, utype: ut, slot: ty }); }
  this.bus = busEntry.hasOwnProperty(e) && log.length < 20000;
  if (this.bus) this.ev = { ev: 'redirect', t: Date.now() - t0, caller: this.returnAddress.toString(), trans: transInfo(sim, ag), unit: unitInfo(sim, u), slot: ty };
}, onLeave: function (r) { if (!this.bus) return; this.ev.ret = r.toInt32() & 0xff; var ti = transInfo(sim, this.ev.trans.idx); this.ev.dst1 = ti ? ti.dst : null; log.push(this.ev); } }));
hooks.push(Interceptor.attach(ptr(0x729ed0), {
  onEnter: function () {
    var sp = this.context.esp, idx = sp.add(4).readS32(), link = sp.add(8).readS32(), dir = sp.add(12).readS32(), pos = sp.add(16).readFloat();
    var T = this.context.ecx; this.T = T; this.idx = idx;
    var s = T.add(0x44).readPointer(); if (!sim) { sim = s; initTables(sim); }
    try { this.rec = T.add(0xc).readPointer().add(0x14).readPointer().add(idx * 0x5c); } catch (e) { this.rec = null; }
    var ti = transInfo(sim, idx);
    this.ev = { ev: 'arrive', t: Date.now() - t0, T: T.toString(), link: link, dir: dir, pos: pos, trans: ti,
                bus: ti ? busEntry.hasOwnProperty(ti.entry) : false, dstUnit: ti ? unitInfo(sim, ti.dst) : null,
                recBefore: this.rec ? hex(this.rec, 0x5c) : null };
  },
  onLeave: function (r) {
    if (log.length >= 20000) return;
    this.ev.ret = r.toInt32() & 0xff; this.ev.recAfter = this.rec ? hex(this.rec, 0x5c) : null;
    var ti = transInfo(sim, this.idx); this.ev.transAfter = ti; this.ev.dstAfter = ti ? unitInfo(sim, ti.dst) : null;
    log.push(this.ev);
  } }));
var agents = {};  // bus transactionIdx -> cVehicleAgent*
function wp(id) { try { return hex(sim.add(0x2dc).readPointer().add(id * 32), 32); } catch (e) { return null; } }
function queue(ag) { try { var b = ag.add(0xcc).readPointer(), e = ag.add(0xd0).readPointer(), n = e.sub(b).toInt32() / 12, q = [];
  for (var i = 0; i < n && i < 8; i++) { var id = b.add(i * 12).readS32(); q.push([id, b.add(i * 12 + 4).readS32(), b.add(i * 12 + 8).readS32(), wp(id)]); } return q; } catch (x) { return null; } }
function rng() { return ptr(0xe7ad80).readU32(); }
// 0x729160 = cTransportVehicle slot 32 "PickNextStop"(transactionIdx) -> bool
hooks.push(Interceptor.attach(ptr(0x729160), {
  onEnter: function () { this.idx = this.context.esp.add(4).readS32(); this.bus = sim ? isBusTrans(sim, this.idx) : false;
    var k = 'pick|' + this.returnAddress + '|' + this.bus; counts[k] = (counts[k] || 0) + 1;
    if (!this.bus) return; var T = this.context.ecx;
    try { this.line = T.add(0xc).readPointer().add(0x14).readPointer().add(this.idx * 0x5c).add(0x30).readS32(); } catch (e) { this.line = null; }
    this.r0 = rng(); this.t = Date.now() - t0; this.caller = this.returnAddress.toString(); this.dst0 = transInfo(sim, this.idx); },
  onLeave: function (r) { if (!this.bus || log.length >= 20000) return;
    var ag = agents[this.idx] ? ptr(agents[this.idx]) : null, ti = transInfo(sim, this.idx);
    log.push({ ev: 'pick', t: this.t, caller: this.caller, idx: this.idx, line: this.line, ret: r.toInt32() & 0xff, rng0: this.r0, rng1: rng(),
               dst0: this.dst0 ? this.dst0.dst : null, dst1: ti ? ti.dst : null, unit: ti ? unitInfo(sim, ti.dst) : null, queue: ag ? queue(ag) : null }); } }));
// 0x722130 = DispatchToWaypoint(agent, rec92, transactionIdx): CanRedirect + DoRedirect to the queue head
hooks.push(Interceptor.attach(ptr(0x722130), {
  onEnter: function () { var sp = this.context.esp; this.ag = sp.add(4).readPointer(); this.idx = sp.add(12).readS32();
    this.bus = sim ? isBusTrans(sim, this.idx) : false; if (!this.bus) return;
    agents[this.idx] = this.ag.toString(); this.q = queue(this.ag); this.caller = this.returnAddress.toString(); this.t = Date.now() - t0; },
  onLeave: function (r) { if (!this.bus || log.length >= 20000) return;
    var ti = transInfo(sim, this.idx);
    log.push({ ev: 'dispatch', t: this.t, caller: this.caller, idx: this.idx, agent: this.ag.toString(), ret: r.toInt32() & 0xff, queue: this.q,
               dst1: ti ? ti.dst : null, unit: ti ? unitInfo(sim, ti.dst) : null }); } }));
// 0x72b890 / 0x72e6d0: tried by the end-of-path handler 0x72e970 before ArriveUnload; first stack arg = transactionIdx,
// a result != -1 means the vehicle continues instead of unloading.
[0x72b890, 0x72e6d0].forEach(function (fa) { hooks.push(Interceptor.attach(ptr(fa), {
  onEnter: function () { var sp = this.context.esp; this.idx = sp.add(4).readS32(); this.bus = sim ? isBusTrans(sim, this.idx) : false;
    var k = 'fn|' + fa.toString(16) + '|' + this.bus; counts[k] = (counts[k] || 0) + 1;
    if (this.bus) { this.a = []; for (var i = 1; i <= 8; i++) this.a.push(sp.add(4 * i).readS32()); this.t = Date.now() - t0; } },
  onLeave: function (r) { if (!this.bus || log.length >= 20000) return;
    var ti = transInfo(sim, this.idx);
    log.push({ ev: 'f' + fa.toString(16), t: this.t, idx: this.idx, args: this.a, ret: r.toInt32(), dst1: ti ? ti.dst : null, unit: ti ? unitInfo(sim, ti.dst) : null }); } })); });
hooks.push(Interceptor.attach(ptr(0x83eda0), { onEnter: function () {
  var k = this.context.ecx.toString(); if (!transports[k]) transports[k] = rtti(this.context.ecx);
} }));
function sample() {
  if (!sim || !entryMid) return;
  var t = Date.now() - t0, rows = [];
  Object.keys(transports).forEach(function (k) {
    if (transports[k] && transports[k].indexOf('Pedestrian') >= 0) return;
    try {
      var T = ptr(k), b = T.add(0x110).readPointer(), e = T.add(0x114).readPointer(), n = e.sub(b).toInt32() / 56;
      for (var i = 0; i < n; i++) {
        for (var h = 0; h < 2; h++) {
          var v = b.add(i * 56 + 0x18 + 16 * h), vb = v.readPointer(), ve = v.add(4).readPointer(), m = ve.sub(vb).toInt32() / 20;
          for (var j = 0; j < m; j++) {
            var en = vb.add(j * 20), ag = en.add(16).readS32();
            if (ag >= 0 && isBusTrans(sim, ag)) {
              var t2 = tr(sim, ag);
              rows.push([k, i, h, j, m, en.readFloat(), en.add(8).readFloat(), ag, t2.readU32(), t2.add(0x10).readS32()]);
            }
          }
        }
      }
    } catch (x) {}
  });
  var ags = [];
  Object.keys(agents).forEach(function (k) { try { var a = ptr(agents[k]);
    ags.push([+k, a.add(0x40).readU32(), a.add(0x5c).readU8(), a.add(0x15c).readFloat(), a.add(0x160).readFloat(), a.add(0x164).readFloat(),
              a.add(0x168).readFloat(), a.add(0x174).readFloat(), a.add(0x184).readFloat(), a.add(0x19c).readFloat(), (a.add(0xd0).readPointer().sub(a.add(0xcc).readPointer()).toInt32() / 12),
              tr(sim, +k).add(0x10).readS32()]); } catch (x) {} });
  samples.push({ t: t, rows: rows, agents: ags });
  if (samples.length % 5 === 1) {
    var c = {}, nt = ntrans(sim), gen = sim.add(0x165c).readPointer(), base = sim.add(0x166c).readPointer(), live = [];
    for (var i = 0; i < nt; i++) {
      if (gen.add(i * 4).readU32() & 1) continue;
      var en = base.add(i * 0xc8).readU32(); c[en] = (c[en] || 0) + 1;
      if (busEntry.hasOwnProperty(en)) live.push([i, en, base.add(i * 0xc8 + 8).readS32(), base.add(i * 0xc8 + 0x10).readS32()]);
    }
    census.push({ t: t, nt: nt, byEntry: c, busLive: live });
  }
}
var timer = setInterval(sample, 1000);
rpc.exports = {
  result: function () { return { log: log, stopLog: stopLog, counts: counts, samples: samples, census: census, transports: transports, sim: sim ? sim.toString() : null,
                                  entryMid: entryMid, unitTypeMid: unitTypeMid, busEntry: busEntry }; },
  unhook: function () { clearInterval(timer); hooks.forEach(function (h) { h.detach(); }); Interceptor.flush(); return true; }
};
"""


def main() -> int:
    pid, secs, out = int(sys.argv[1]), float(sys.argv[2]), sys.argv[3]
    js = JS.replace("%BUSIDS%", json.dumps([fnv1(n) for n in BUS_NAMES])).replace("%STOPTYPES%", json.dumps(STOP_UNIT_TYPES))
    session = sc13probe.attach_verified(pid)
    sc = session.create_script(js)
    msgs = []
    sc.on("message", lambda m, d: msgs.append(m))
    sc.load()
    api = sc.exports_sync
    try:
        time.sleep(secs)
    finally:
        api.unhook()
    res = api.result()
    sc.unload()
    session.detach()
    res["bus_names"] = {n: fnv1(n) for n in BUS_NAMES}
    res["unit_names"] = {n: fnv1(n) for n in UNIT_NAMES}
    res["messages"] = msgs
    json.dump(res, open(out, "w"), indent=0)
    arr = [e for e in res["log"] if e["ev"] == "arrive"]
    print(f"arrivals={len(arr)} bus-arrivals={sum(1 for e in arr if e['bus'])} "
          f"bus-redirects={sum(1 for e in res['log'] if e['ev'] == 'redirect')} samples={len(res['samples'])} "
          f"busEntry={res['busEntry']} transports={res['transports']} msgs={msgs[:3]} -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
