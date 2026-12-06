"""Read-only (ONE session, no hooks): dump geom junction records and replay the
sim-runtime adaptive-signal acceptance checks, tallying rejection reasons.

usage: probe_junctions.py <pid> <cartraffic_addr> [samples]
"""
import collections
import struct
import sys
import time

import sc13probe

JS = r"""
function vec(p) { return [p.readU32(), p.add(4).readU32()]; }
rpc.exports = {
  dump: function (carAddr) {
    var car = ptr(carAddr);
    if (car.readU32() !== 0xd26b84 || (car.add(0x30).readU32() >>> 0) !== 0x54ABDF8C) throw new Error('not cartraffic');
    var geom = car.add(0xdc).readPointer(), g = car.add(0xa4).readPointer();
    var jv = vec(geom.add(0x14)), n = (jv[1] - jv[0]) / 0xd4, recs = [];
    for (var i = 0; i < n; i++) {
      var r = ptr(jv[0] + i * 0xd4), av = vec(r), m = (av[1] - av[0]) / 0x5c, apps = [];
      for (var k = 0; k < m && k < 32; k++) { var a = ptr(av[0] + k * 0x5c); apps.push([a.readS32(), a.add(8).readU32()]); }
      var grp = [];
      for (var q = 0; q < 2; q++) { var b = r.add(0x94 + q * 0x20);
        grp.push([b.readS32(), b.add(4).readS32(), b.add(8).readFloat(), b.add(12).readFloat(), b.add(16).readFloat(),
                  b.add(20).readU32(), b.add(24).readU8(), b.add(25).readU8(), b.add(26).readU8(), b.add(27).readU8(), b.add(28).readU8()]); }
      recs.push([apps, grp]);
    }
    var lv = vec(g.add(0x7c)), nl = (lv[1] - lv[0]) / 28;
    var links = Array.from(new Int32Array(ptr(lv[0]).readByteArray(nl * 28)));
    return { geom: geom.toString(), recs: recs, links: links };
  }
};
"""


def sane(gr):
    green, yellow, timer, state = gr[2], gr[3], gr[4], gr[5]
    bad = []
    if not (0.25 <= green <= 30.0):
        bad.append("green")
    if not (0.0 <= yellow <= 5.0):
        bad.append("yellow")
    if not (-1.0 <= timer <= 180.0):
        bad.append("timer")
    if state > 3:
        bad.append("state")
    return bad


def main() -> int:
    pid, car = int(sys.argv[1]), sys.argv[2]
    samples = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    s = sc13probe.attach_verified(pid)
    sc = s.create_script(JS)
    sc.load()
    dumps = []
    try:
        for _ in range(samples):
            dumps.append(sc.exports_sync.dump(car))
            time.sleep(1.0)
    finally:
        sc.unload()
        s.detach()
    for si, d in enumerate(dumps):
        L = d["links"]
        node = lambda link, end: L[link * 7 + end]
        reasons = collections.Counter()
        timers_red = []
        for apps, grp in d["recs"]:
            if not any(c in (5, 6) for _, c in apps):
                reasons["no_signal_approach"] += 1
                continue
            nodes = {node(le >> 1, le & 1) for le, _ in apps if le >= 0 and (le >> 1) * 7 + 1 < len(L)}
            if len(nodes) != 1:
                reasons["end_polarity_mismatch"] += 1
                continue
            bad = sane(grp[0]) + sane(grp[1])
            for gr in grp:
                if gr[5] == 0:
                    timers_red.append(gr[4])
            if bad:
                reasons["insane:" + "+".join(sorted(set(bad)))] += 1
                continue
            if all(x < 0 for x in grp[0][:2]) or all(x < 0 for x in grp[1][:2]):
                reasons["group_without_links"] += 1
                continue
            reasons["ACCEPTED"] += 1
        timers_red.sort()
        print(f"sample {si}: {len(d['recs'])} junction records -> {dict(reasons)}")
        if timers_red:
            print(f"   red-group timers: n={len(timers_red)} min {timers_red[0]:.2f} "
                  f"median {timers_red[len(timers_red) // 2]:.2f} max {timers_red[-1]:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
