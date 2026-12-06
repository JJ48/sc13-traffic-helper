"""Probe 2b — live per-intersection signal phases (read-only, ONE session).

Layout (EA App 10.3.6.0, from static analysis, see PHASE1_FINDINGS.md §15):
  geom = [cTransportVehicle+0xdc]; junction records = vector [geom+0x14..+0x18], 0xd4 bytes;
  node id -> record index: EASTL rb-tree at geom+0x24 (anchor geom+0x28, root [geom+0x30],
  tree node {+0 right, +4 left, +8 parent, +0xc colour, +0x10 nodeId, +0x14 recordIdx}).
  record +0x00 = vector of 0x5c-byte approaches {+0 link*2|end, +8 controlType 1..6, +0xc prop unit};
  two signal groups at +0x94 + g*0x20: {+0 linkA, +4 linkB, +8 green, +0xc yellow, +0x10 timer,
  +0x14 u8 state (0 red, 1 yellow, 2 green, 3 long green), +0x18 demand, +0x19 ped call,
  +0x1a pre-empt, +0x1b box hold, +0x1c long next}.
  Controller 0x6c65b0(this = geom, f32 dt) runs every frame.

Polls at `hz` for `seconds`: every signalised record's two groups, and the agents of the
vehicles near the watched node (pos within 0.25 of the node on incoming arms):
flags +0x40, speed +0x15c, target +0x160, brake +0x168, gap +0x174, wait timers
+0x180/+0x184, stop-line distance +0x188, reservation distance +0x1a0, ticket +0x1ce.
Hooks 0x6c65b0 (count, this, dt) for the whole run.

usage: probe_signal_phase.py <pid> <seconds> <out.json> --transport 0xT --graph 0xG --node N [--hz 10]
"""
import argparse
import json
import sys
import time

import sc13probe

JS = r"""
var T = ptr('%T%'), GR = ptr('%G%'), NODE = %NODE%, t0 = Date.now();
var geom = T.add(0xdc).readPointer(), ctl = { n: 0, thisOk: 0, dts: [] }, frames = [], hooks = [];
function vec(p, es) { var b = p.readPointer(), e = p.add(4).readPointer(); return { b: b, n: e.isNull() ? 0 : e.sub(b).toInt32() / es }; }
hooks.push(Interceptor.attach(ptr(0x6c65b0), { onEnter: function () {
  ctl.n++; if (this.context.ecx.equals(geom)) ctl.thisOk++;
  if (ctl.dts.length < 4000) ctl.dts.push([Date.now() - t0, this.context.esp.add(4).readFloat()]); } }));
function treeMap() {
  var anchor = geom.add(0x28), root = geom.add(0x30).readPointer(), out = {}, st = [root], k = 0;
  while (st.length && k < 20000) { var n = st.pop(); k++; if (n.isNull() || n.equals(anchor)) continue;
    out[n.add(0x10).readS32()] = n.add(0x14).readS32(); st.push(n.readPointer()); st.push(n.add(4).readPointer()); }
  return out;
}
function recs() { return vec(geom.add(0x14), 0xd4); }
function approaches(r) { var v = vec(r, 0x5c), a = []; for (var i = 0; i < v.n; i++) { var p = v.b.add(i * 0x5c); a.push([p.readS32(), p.add(8).readS32(), p.add(0xc).readS32()]); } return a; }
function groups(r) { var g = []; for (var i = 0; i < 2; i++) { var p = r.add(0x94 + i * 0x20);
  g.push([p.readS32(), p.add(4).readS32(), p.add(8).readFloat(), p.add(0xc).readFloat(), p.add(0x10).readFloat(), p.add(0x14).readU8(),
          p.add(0x18).readU8(), p.add(0x19).readU8(), p.add(0x1a).readU8(), p.add(0x1b).readU8(), p.add(0x1c).readU8()]); } return g; }
function agentOf(idx) {
  try { var m = T.add(0x1d0), bk = m.add(4).readPointer(), nb = m.add(8).readU32(); var n = bk.add((idx >>> 0) % nb * 4).readPointer();
    for (var k = 0; k < 64 && !n.isNull(); k++) { if (n.readS32() === idx) return n.add(4); n = n.add(0x1dc).readPointer(); } } catch (e) {}
  return null;
}
var sig = [], arms = [];
rpc.exports = {
  setup: function () {
    var tm = treeMap(), rv = recs(), info = { geom: geom.toString(), nrec: rv.n, treeSize: Object.keys(tm).length, nodeRec: tm[NODE], sig: [] };
    for (var i = 0; i < rv.n; i++) { var r = rv.b.add(i * 0xd4), ap = approaches(r);
      if (ap.some(function (a) { return a[1] === 5 || a[1] === 6; })) { sig.push(i); info.sig.push({ rec: i, approaches: ap, groups: groups(r) }); } }
    var lv = vec(GR.add(0x7c), 28);
    for (var j = 0; j < lv.n; j++) { var q = lv.b.add(j * 28), a = q.readS32(), b = q.add(4).readS32(); if (a === NODE) arms.push([j, 'A']); if (b === NODE) arms.push([j, 'B']); }
    info.arms = arms; info.nodeToRec = tm; return info;
  },
  frame: function () {
    var f = { t: Date.now() - t0, g: {}, cars: [] }, rv = recs();
    sig.forEach(function (i) { f.g[i] = groups(rv.b.add(i * 0xd4)); });
    arms.forEach(function (arm) { var li = arm[0], inDir = arm[1] === 'B' ? 0 : 1;
      try { var v = vec(T.add(0x110).readPointer().add(li * 56).add(0x18 + 16 * inDir), 20);
        for (var j = 0; j < v.n; j++) { var e = v.b.add(j * 20), pos = e.readFloat(), d = arm[1] === 'B' ? 1 - pos : pos;
          if (d > 0.25) continue; var idx = e.add(16).readS32(), a = agentOf(idx); if (!a) continue;
          f.cars.push([li, idx, d, a.add(0x40).readU32(), a.add(0x15c).readFloat(), a.add(0x160).readFloat(), a.add(0x168).readFloat(), a.add(0x174).readFloat(),
                       a.add(0x180).readFloat(), a.add(0x184).readFloat(), a.add(0x188).readFloat(), a.add(0x1a0).readFloat(), a.add(0x1ce).readU16()]); } } catch (x) {} });
    frames.push(f); return frames.length; },
  result: function () { return { frames: frames, ctl: ctl }; },
  unhook: function () { hooks.forEach(function (h) { h.detach(); }); Interceptor.flush(); return true; }
};
"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("pid", type=int)
    ap.add_argument("seconds", type=float)
    ap.add_argument("out")
    ap.add_argument("--transport", required=True)
    ap.add_argument("--graph", required=True)
    ap.add_argument("--node", type=int, required=True)
    ap.add_argument("--hz", type=float, default=10.0)
    a = ap.parse_args()
    js = JS.replace("%T%", a.transport).replace("%G%", a.graph).replace("%NODE%", str(a.node))
    session = sc13probe.attach_verified(a.pid)
    sc = session.create_script(js)
    sc.load()
    api = sc.exports_sync
    try:
        info = api.setup()
        t_end = time.time() + a.seconds
        while time.time() < t_end:
            api.frame()
            time.sleep(1.0 / a.hz)
    finally:
        api.unhook()
    res = api.result()
    sc.unload()
    session.detach()
    res["info"] = info
    json.dump(res, open(a.out, "w"), indent=0)
    print(f"geom={info['geom']} records={info['nrec']} signalised={len(info['sig'])} node {a.node} -> record {info['nodeRec']} "
          f"arms={info['arms']} frames={len(res['frames'])} controller calls={res['ctl']['n']} (this==geom {res['ctl']['thisOk']}) -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
