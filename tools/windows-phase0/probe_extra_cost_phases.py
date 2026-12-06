"""Phase 2a: WHEN does vanilla write cTransportVehicle +0x84/+0x94, and when does the
car LPA* read them? (read-only, ONE session, count/snapshot-only hooks)

Only the cartraffic instance (handler `[this+0x30] == 0x54ABDF8C`) is tracked.
Phases of one engine tick:

  E  = DtUpdate (0x83e5a0) entry
  A  = vtable slot 37 entry (vfunc +0x94, the per-vehicle simulation step)
  B  = vtable slot 37 exit
  L  = DtUpdate exit

The extra-cost vectors are snapshotted at each boundary and the number of changed
(link, dir) entries is summed per interval: E→A, A→B, B→L and L→E' (outside
DtUpdate). `0x89f410` (load delta → UpdateVertex) and `0x89f020` (UpdateVertex)
calls on the main thread are attributed to the same intervals.

usage: probe_extra_cost_phases.py <pid> <seconds> <out.json>
"""
import json
import sys
import time

import sc13probe

JS = r"""
var CAR = 0x54ABDF8C, car = null, phase = 'out', snap = null, mainTid = -1;
var changed = { 'E-A': 0, 'A-B': 0, 'B-L': 0, 'L-E': 0 }, calls410 = {}, calls020 = {}, ticks = 0, hooks = [];
var vt = ptr(0xd26b84), slot37 = vt.add(37 * 4).readPointer(), slot39 = vt.add(39 * 4).readPointer();
function rd(t) {
  var out = [];
  for (var d = 0; d < 2; d++) {
    var p = t.add(d ? 0x94 : 0x84), b = p.readU32(), e = p.add(4).readU32(), n = (e - b) / 4;
    out.push(n > 0 && n < 100000 ? new Float32Array(ptr(b).readByteArray(n * 4)) : null);
  }
  return out;
}
function diff(a, b) {
  var n = 0; if (!a || !b) return 0;
  for (var d = 0; d < 2; d++) { var x = a[d], y = b[d]; if (!x || !y || x.length !== y.length) continue;
    for (var i = 0; i < x.length; i++) if (x[i] !== y[i]) n++; }
  return n;
}
function mark(key, t) { var s = rd(t); changed[key] += diff(snap, s); snap = s; }
function isCar(t) { try { return (t.add(0x30).readU32() >>> 0) === CAR; } catch (e) { return false; } }
hooks.push(Interceptor.attach(ptr(0x83e5a0), {
  onEnter: function () { this.car = isCar(this.context.ecx); if (!this.car) return;
    car = this.context.ecx; mainTid = Process.getCurrentThreadId(); mark('L-E', car); phase = 'E-A'; ticks++; },
  onLeave: function () { if (!this.car) return; mark('B-L', car); phase = 'out'; } }));
hooks.push(Interceptor.attach(slot37, {
  onEnter: function () { this.car = isCar(this.context.ecx) && phase !== 'out'; if (!this.car) return; mark('E-A', car); phase = 'A-B'; },
  onLeave: function () { if (!this.car) return; mark('A-B', car); phase = 'B-L'; } }));
function bump(m) { var k = Process.getCurrentThreadId() === mainTid ? (phase === 'out' ? 'L-E' : phase) : 'other-thread'; m[k] = (m[k] || 0) + 1; }
hooks.push(Interceptor.attach(ptr(0x89f410), { onEnter: function () { bump(calls410); } }));
hooks.push(Interceptor.attach(ptr(0x89f020), { onEnter: function () { bump(calls020); } }));
rpc.exports = {
  result: function () { return { ticks: ticks, car: car ? car.toString() : null, slot37: slot37.toString(), slot39: slot39.toString(),
    changed: changed, calls_89f410: calls410, calls_89f020: calls020 }; },
  unhook: function () { hooks.forEach(function (h) { h.detach(); }); Interceptor.flush(); return true; }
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
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
