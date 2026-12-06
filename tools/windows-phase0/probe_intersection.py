"""Probe 2 — watch one busy 4-way junction: do opposing arms alternate? (read-only, ONE session)

Reads, for `seconds` at `hz`:
  * the road graph (nodes [g+0x20] 12 B, links [g+0x7c] 28 B {nodeA, nodeB, ...});
  * every cTransportVehicle's per-link vehicle lists (+0x110: 56-byte record per link,
    vectors at +0x18 (dir 0, A->B, pos rising) / +0x28 (dir 1, B->A, pos falling) of
    20-byte entries {f32 pos, f32 f1, f32 f2, f32 f3, i32 transactionIdx});
  * the cVehicleAgent of each vehicle near the junction via the agent hash map at
    transport+0x1d0 ({+4 buckets, +8 nbuckets}; node {+0 key, +4 agent..., +0x1dc next}):
    flags +0x40, speed +0x15c, targetSpeed +0x160, limit +0x164, brake +0x168,
    gap +0x174, stopTimer +0x184 (offsets relative to the agent = node+4) plus a raw
    0x40-byte window at +0x150 and +0x170.
Optional hooks (--hook ADDR[:name], repeatable): call counts keyed by caller, and for
calls whose ECX is one of the watched agents, a log of the first 6 stack args.

Junction choice: degree-4 node with the most vehicles within 25% of the node end on
its incoming arms (dir 0 with pos > 0.75 on links ending at the node, dir 1 with
pos < 0.25 on links starting there), unless --node N is given.

usage: probe_intersection.py <pid> <seconds> <out.json> --graph 0xADDR [--node N] [--hz 5] [--hook 0x...]
"""
import argparse
import json
import sys
import time

import sc13probe

JS = r"""
var G = ptr('%GRAPH%'), HOOKS = %HOOKS%, t0 = Date.now();
var transports = [], frames = [], counts = {}, hookLog = [], hooks = [], watched = {}, node = %NODE%, arms = null;
function rtti(p) { try { var vt = p.readPointer(); return vt.sub(4).readPointer().add(0xc).readPointer().add(8).readCString(); } catch (e) { return null; } }
function hex(p, n) { try { return Array.from(new Uint8Array(p.readByteArray(n))).map(function (b) { return ('0' + b.toString(16)).slice(-2); }).join(''); } catch (e) { return null; } }
function vec(p, es) { var b = p.readPointer(), e = p.add(4).readPointer(); return { b: b, n: e.isNull() ? 0 : e.sub(b).toInt32() / es }; }
function graph() {
  var nv = vec(G.add(0x20), 12), lv = vec(G.add(0x7c), 28), nodes = [], links = [];
  for (var i = 0; i < nv.n; i++) { var p = nv.b.add(i * 12); nodes.push([p.readFloat(), p.add(4).readFloat(), p.add(8).readFloat()]); }
  for (var j = 0; j < lv.n; j++) { var q = lv.b.add(j * 28); links.push([q.readS32(), q.add(4).readS32()]); }
  return { nodes: nodes, links: links };
}
function agentOf(T, idx) {
  try { var m = T.add(0x1d0), bk = m.add(4).readPointer(), nb = m.add(8).readU32(); if (nb === 0) return null;
    var n = bk.add((idx >>> 0) % nb * 4).readPointer();
    for (var k = 0; k < 64 && !n.isNull(); k++) { if (n.readS32() === idx) return n.add(4); n = n.add(0x1dc).readPointer(); } } catch (e) {}
  return null;
}
function linkVehicles(T, li) {
  var out = [[], []];
  try { var b = T.add(0x110).readPointer().add(li * 56);
    for (var h = 0; h < 2; h++) { var v = vec(b.add(0x18 + 16 * h), 20);
      for (var j = 0; j < v.n; j++) { var e = v.b.add(j * 20); out[h].push([e.readFloat(), e.add(4).readFloat(), e.add(8).readFloat(), e.add(12).readFloat(), e.add(16).readS32()]); } }
  } catch (x) {}
  return out;
}
function agentState(a) {
  try { return { a: a.toString(), flags: a.add(0x40).readU32(), speed: a.add(0x15c).readFloat(), target: a.add(0x160).readFloat(), limit: a.add(0x164).readFloat(),
                 brake: a.add(0x168).readFloat(), gap: a.add(0x174).readFloat(), stopT: a.add(0x184).readFloat(), w150: hex(a.add(0x150), 0x40), w170: hex(a.add(0x170), 0x40) }; }
  catch (e) { return null; }
}
HOOKS.forEach(function (h) {
  hooks.push(Interceptor.attach(ptr(h[0]), { onEnter: function () {
    var k = h[1] + '|' + this.returnAddress; counts[k] = (counts[k] || 0) + 1;
    if (watched[this.context.ecx.toString()] && hookLog.length < 20000) {
      var sp = this.context.esp, a = []; for (var i = 1; i <= 6; i++) a.push(sp.add(4 * i).readU32());
      hookLog.push({ t: Date.now() - t0, fn: h[1], caller: this.returnAddress.toString(), ecx: this.context.ecx.toString(), args: a });
    } } }));
});
rpc.exports = {
  setup: function (ts) { transports = ts.map(function (t) { return ptr(t); }); var g = graph(); return g; },
  setNode: function (n, a) { node = n; arms = a; return true; },
  counts: function () { // vehicles per link/dir near each end, all transports
    var res = {};
    transports.forEach(function (T) { var n = T.add(0x114).readPointer().sub(T.add(0x110).readPointer()).toInt32() / 56;
      for (var li = 0; li < n; li++) { var lv = linkVehicles(T, li), c = res[li] || [0, 0, 0, 0];
        lv[0].forEach(function (e) { c[0]++; if (e[0] > 0.75) c[2]++; }); lv[1].forEach(function (e) { c[1]++; if (e[0] < 0.25) c[3]++; }); res[li] = c; } });
    return res; },
  frame: function () {
    var f = { t: Date.now() - t0, arms: [] }, w = {};
    arms.forEach(function (arm) { var li = arm[0], end = arm[1], row = { link: li, end: end, inc: [], out: [] };
      transports.forEach(function (T, ti) { var lv = linkVehicles(T, li);
        var inDir = end === 'B' ? 0 : 1, outDir = 1 - inDir;
        lv[inDir].forEach(function (e) { var d = end === 'B' ? 1 - e[0] : e[0]; if (d < 0.35) { var a = agentOf(T, e[4]); if (a) w[a.toString()] = 1;
          row.inc.push({ T: ti, d: d, e: e, ag: a ? agentState(a) : null }); } });
        lv[outDir].forEach(function (e) { var d = end === 'B' ? 1 - e[0] : e[0]; if (d < 0.2) row.out.push({ T: ti, d: d, idx: e[4] }); });
      });
      f.arms.push(row); });
    watched = w; frames.push(f); return frames.length; },
  result: function () { return { frames: frames, counts: counts, hookLog: hookLog }; },
  unhook: function () { hooks.forEach(function (h) { h.detach(); }); Interceptor.flush(); return true; }
};
"""



def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("pid", type=int)
    ap.add_argument("seconds", type=float)
    ap.add_argument("out")
    ap.add_argument("--graph", required=True)
    ap.add_argument("--transports", required=True, help="comma-separated cTransportVehicle addresses")
    ap.add_argument("--node", type=int, default=-1)
    ap.add_argument("--hz", type=float, default=5.0)
    ap.add_argument("--hook", action="append", default=[])
    a = ap.parse_args()
    hooks = []
    for h in a.hook:
        addr, _, name = h.partition(":")
        hooks.append([addr, name or addr])
    js = JS.replace("%GRAPH%", a.graph).replace("%HOOKS%", json.dumps(hooks)).replace("%NODE%", str(a.node))
    session = sc13probe.attach_verified(a.pid)
    sc = session.create_script(js)
    sc.load()
    api = sc.exports_sync
    try:
        ts = a.transports.split(",")
        g = api.setup(ts)
        links = g["links"]
        cnt = {int(k): v for k, v in api.counts().items()}
        inc = {}
        for li, (na, nb) in enumerate(links):
            inc.setdefault(na, []).append((li, "A"))
            inc.setdefault(nb, []).append((li, "B"))
        if a.node >= 0:
            node = a.node
        else:
            best = None
            for n, ls in inc.items():
                if len(ls) != 4:
                    continue
                near = sum(cnt.get(li, [0, 0, 0, 0])[2 if end == "B" else 3] for li, end in ls)
                tot = sum(sum(cnt.get(li, [0, 0, 0, 0])[:2]) for li, _ in ls)
                if best is None or (near, tot) > best[0]:
                    best = ((near, tot), n)
            node = best[1]
        arms = [[li, end] for li, end in inc[node]]
        api.set_node(node, arms)
        t_end = time.time() + a.seconds
        while time.time() < t_end:
            api.frame()
            time.sleep(1.0 / a.hz)
    finally:
        api.unhook()
    res = api.result()
    sc.unload()
    session.detach()
    res.update({"node": node, "arms": arms, "node_pos": g["nodes"][node], "link_counts": cnt,
                "degree4_nodes": [n for n, ls in inc.items() if len(ls) == 4], "graph_links": links, "graph_nodes": g["nodes"]})
    json.dump(res, open(a.out, "w"), indent=0)
    print(f"node={node} arms={arms} frames={len(res['frames'])} hook-counts={len(res['counts'])} hook-log={len(res['hookLog'])} -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
