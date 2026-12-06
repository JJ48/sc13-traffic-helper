"""Phase 2a pre-injection check (read-only, ONE session, count-only hooks).

Answers two questions for the sim-runtime BPR writer:

1. Which `SC::cTransportVehicle` instances run `DtUpdate` (0x83e5a0, vtable slot 8),
   and what is each one's handler ID at `+0x30` (cartraffic = 0x54ABDF8C), graph
   pointer `+0xa4` and per-link vector sizes (`+0x84`, `+0x94`, `+0x110`)?
2. How do vanilla changes to `cTransportVehicle +0x84/+0x94` reach the car LPA*?
   Counts `cVehiclePathPool` vtable slot 5 `0x89f300` ("link cost changed": calls
   UpdateVertex 0x89f020 for both end nodes) and `0x89f410` (per-dir load delta
   + UpdateVertex) by caller, and samples the extra-cost vectors of every vehicle
   instance every 250 ms, logging each changed (link, dir) with the slot-5 calls
   for that link seen since the previous sample.

usage: probe_vehicle_costs.py <pid> <seconds> <out.json>
"""
import json
import sys
import time

import sc13probe

JS = r"""
var inst = {}, notify = {}, delta = {}, changes = [], hooks = [], notifyByLink = {};
function vec(p) { var b = p.readU32(), e = p.add(4).readU32(); return [b, e]; }
function info(t) {
  var x = { handler: t.add(0x30).readU32() >>> 0, graph: t.add(0xa4).readU32() >>> 0, calls: 0 };
  var e0 = vec(t.add(0x84)), e1 = vec(t.add(0x94)), l = vec(t.add(0x110));
  x.extra0 = (e0[1] - e0[0]) / 4; x.extra1 = (e1[1] - e1[0]) / 4; x.loads = (l[1] - l[0]) / 56;
  x.vtable = t.readU32() >>> 0; x.ptr = t; x.snap = null; return x;
}
function readExtra(x) {
  var out = [];
  for (var d = 0; d < 2; d++) {
    var v = vec(x.ptr.add(d ? 0x94 : 0x84)), n = (v[1] - v[0]) / 4;
    if (n <= 0 || n > 100000) { out.push(null); continue; }
    out.push(new Float32Array(ptr(v[0]).readByteArray(n * 4)));
  }
  return out;
}
hooks.push(Interceptor.attach(ptr(0x83e5a0), { onEnter: function () {
  var k = this.context.ecx.toString();
  var x = inst[k]; if (!x) { try { x = inst[k] = info(this.context.ecx); } catch (e) { return; } }
  x.calls++;
} }));
hooks.push(Interceptor.attach(ptr(0x89f300), { onEnter: function (a) {
  var k = this.returnAddress.toString(); notify[k] = (notify[k] || 0) + 1;
  var link = a[0].toInt32(); notifyByLink[link] = (notifyByLink[link] || 0) + 1;
} }));
hooks.push(Interceptor.attach(ptr(0x89f410), { onEnter: function () {
  var k = this.returnAddress.toString(); delta[k] = (delta[k] || 0) + 1;
} }));
var t0 = Date.now();
var timer = setInterval(function () {
  Object.keys(inst).forEach(function (k) {
    var x = inst[k], cur;
    try { cur = readExtra(x); } catch (e) { return; }
    if (x.snap) {
      for (var d = 0; d < 2; d++) {
        var a = x.snap[d], b = cur[d]; if (!a || !b || a.length !== b.length) continue;
        for (var i = 0; i < a.length; i++) if (a[i] !== b[i] && changes.length < 4000)
          changes.push({ t: Date.now() - t0, inst: k, link: i, dir: d, from: a[i], to: b[i], notifies: notifyByLink[i] || 0 });
      }
    }
    x.snap = cur;
  });
  notifyByLink = {};
}, 250);
rpc.exports = {
  result: function () {
    var o = {};
    Object.keys(inst).forEach(function (k) { var x = inst[k]; o[k] = { handler: '0x' + x.handler.toString(16), graph: '0x' + x.graph.toString(16),
      vtable: '0x' + x.vtable.toString(16), calls: x.calls, extra0: x.extra0, extra1: x.extra1, loads: x.loads,
      nonzero: x.snap ? [0, 1].map(function (d) { var s = x.snap[d]; if (!s) return -1; var n = 0; for (var i = 0; i < s.length; i++) if (s[i] !== 0) n++; return n; }) : null }; });
    return { instances: o, notify_callers: notify, delta_callers: delta, changes: changes };
  },
  unhook: function () { clearInterval(timer); hooks.forEach(function (h) { h.detach(); }); Interceptor.flush(); return true; }
};
"""


def main() -> int:
    pid, secs, out = int(sys.argv[1]), float(sys.argv[2]), sys.argv[3]
    session = sc13probe.attach_verified(pid)
    sc = session.create_script(JS)
    sc.load()
    try:
        time.sleep(secs)
        res = sc.exports_sync.result()
    finally:
        sc.exports_sync.unhook()
        sc.unload()
        session.detach()
    json.dump(res, open(out, "w"), indent=1)
    for k, v in res["instances"].items():
        print("instance", k, v)
    print("slot5 0x89f300 callers:", res["notify_callers"])
    print("0x89f410 callers:", dict(sorted(res["delta_callers"].items(), key=lambda kv: -kv[1])[:8]))
    ch = res["changes"]
    print(f"extra-cost changes: {len(ch)}; with a slot-5 notify for that link in the same 250 ms: "
          f"{sum(1 for c in ch if c['notifies'])}")
    for c in ch[:25]:
        print("  ", c)
    return 0


if __name__ == "__main__":
    sys.exit(main())
