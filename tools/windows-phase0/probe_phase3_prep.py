r"""Phase 3a prep capture (ONE session; one read-only observing hook): NextHop replay
fixture + live SC::cVehiclePathPool inventory.

1. NextHop `0xc2c7a0` = `int __thiscall NextHop(cPathPool* pool, int link, int dir)`,
   `ret 8`. Starting node = links[link*7 + (dir^1)]; candidates = up to 8 half-edges
   `link2*2|e2` around that node (graph+0x130 first half-edge, ring via the link-end
   connection at link+0x10+e*4), filtered by road-type bit in the pool mask +0x38.
   cost = g(next) [+ w[e2][link2] * scale(+0x80) when dest[+0x20 + link2*20] == 0]
        + rng * C * jitter(+0x74)   (rng = [+0x68], then rng *= 0x278DDE6D)
        + uturn(+0x78) if link2 == link;  returns the min-cost half-edge or -1.
   For each of the first --calls calls the hook records the inputs, the RNG state
   before/after, the return value and every candidate's inputs, read from memory
   only (no engine functions are called). Pool parameters and constants are
   recorded once per pool.
2. Inventory of SC::cVehiclePathPool objects (vtable 0xd26b3c, found by a memory
   scan): header fields and vector sizes, incl. the +0xcc/+0xdc per-end slot
   vectors and whether +8/+0xc point at cartraffic +0x84/+0x94.

Outputs (numbers only, no paths or account data):
  fixtures/nexthop_<city>.json   replay fixture (committed)
  out/phase3-prep-<city>.json    full capture incl. pool inventory (git-ignored)

usage: probe_phase3_prep.py <pid> [--car 0x...] [--calls 600] [--seconds 20] [--city twain]
"""
import argparse
import json
import os
import sys
import time

import sc13probe

HERE = os.path.dirname(os.path.abspath(__file__))

JS = r"""
var MAXC = %MAXC%, W0 = %W0%, matched = 0, calls = [], pools = {}, total = 0, hook = null, consts = null;
function u32(p) { return p.readU32(); }
function vecInfo(p, elem) { var b = u32(p), e = u32(p.add(4)), c = u32(p.add(8));
  return { begin: b, count: e >= b && elem ? (e - b) / elem : -1, cap: c >= b && elem ? (c - b) / elem : -1 }; }
function poolParams(pool) {
  var k = pool.toString();
  if (pools[k]) return;
  var mask = []; for (var i = 0; i < 8; i++) mask.push(u32(pool.add(0x38 + 4 * i)) >>> 0);
  pools[k] = { id: Object.keys(pools).length, vt: u32(pool) >>> 0, graph: u32(pool.add(4)) >>> 0,
    w0: u32(pool.add(8)) >>> 0, w1: u32(pool.add(0xc)) >>> 0, mask: mask,
    jitter: pool.add(0x74).readFloat(), uturn: pool.add(0x78).readFloat(), scale: pool.add(0x80).readFloat() };
}
function snapshot(pool, link, dir) {
  var g = pool.add(4).readPointer(), links = g.add(0x7c).readPointer(), segs = g.add(0xd0).readPointer();
  var firstHe = g.add(0x130).readPointer();
  var node = links.add((link * 7 + (dir ^ 1)) * 4).readS32();
  var he = firstHe.add(node * 4).readS32(), cands = [], guard = 0;
  var slots = pool.add(0x10).readPointer(), dest = pool.add(0x20).readPointer();
  while (he >= 0 && guard++ < 16) {
    var l2 = he >> 1, e2 = he & 1;
    var seg = links.add((l2 * 7 + 6) * 4).readS32();
    var rt = seg >= 0 ? segs.add(seg * 24).readS32() : -1;
    var inMask = rt >= 0 && rt < 256 && ((pool.add(0x38 + (rt >> 5) * 4).readU32() >>> (rt & 31)) & 1) === 1;
    var next = links.add((l2 * 7 + (e2 ^ 1)) * 4).readS32();
    var gNext = slots.add(next * 16 + 8).readFloat();
    var dst = dest.add(l2 * 20).readU32();
    var w = pool.add(8 + e2 * 4).readPointer().readPointer().add(l2 * 4).readFloat();
    cands.push([he, rt, inMask ? 1 : 0, next, gNext, dst, w]);
    he = links.add((l2 * 7 + 4 + e2) * 4).readS32();
    if (he === cands[0][0]) break;
  }
  return { node: node, cands: cands };
}
rpc.exports = {
  start: function () {
    consts = { inf: ptr(0xda6b60).readFloat(), jitterScale: ptr(0xd677ac).readFloat() };
    hook = Interceptor.attach(ptr(0xc2c7a0), {
      onEnter: function (args) {
        total++;
        var pool = this.context.ecx;
        if (W0 && (pool.add(8).readU32() >>> 0) !== W0) { this.rec = null; return; }
        matched++;
        if (calls.length >= MAXC) { this.rec = null; return; }
        try {
          poolParams(pool);
          var link = args[0].toInt32(), dir = args[1].toInt32();
          this.rec = { pool: pools[pool.toString()].id, caller: this.returnAddress.toString(), link: link, dir: dir,
                       rngIn: pool.add(0x68).readU32() >>> 0, snap: snapshot(pool, link, dir) };
          this.pool = pool;
        } catch (e) { this.rec = null; }
      },
      onLeave: function (ret) {
        if (!this.rec) return;
        this.rec.ret = ret.toInt32();
        this.rec.rngOut = this.pool.add(0x68).readU32() >>> 0;
        calls.push(this.rec);
      }
    });
    return consts;
  },
  stop: function () { if (hook) { hook.detach(); Interceptor.flush(); hook = null; }
    return { calls: calls, pools: pools, total: total, matched: matched, consts: consts }; },
  scanPools: function (carAddr) {
    var car = ptr(carAddr), extra0 = car.add(0x84), extra1 = car.add(0x94), out = [];
    Process.enumerateRanges({ protection: 'rw-', coalesce: false }).forEach(function (r) {
      if (r.size > 0x4000000) return;
      try { Memory.scanSync(r.base, r.size, '3c 6b d2 00').forEach(function (m) {
        if (m.address.and(3).toInt32() !== 0) return;
        var p = m.address;
        try {
          var mask = []; for (var i = 0; i < 8; i++) mask.push(u32(p.add(0x38 + 4 * i)) >>> 0);
          out.push({ graph: u32(p.add(4)) >>> 0,
            w0IsCar84: p.add(8).readPointer().equals(extra0), w1IsCar94: p.add(0xc).readPointer().equals(extra1),
            nodeSlots: vecInfo(p.add(0x10), 16), dest: vecInfo(p.add(0x20), 20), mask: mask,
            rng: u32(p.add(0x68)) >>> 0, jitter: p.add(0x74).readFloat(), uturn: p.add(0x78).readFloat(),
            scale: p.add(0x80).readFloat(),
            perDir0: vecInfo(p.add(0xac), 20), perDir1: vecInfo(p.add(0xbc), 20),
            slotsCC: vecInfo(p.add(0xcc), 16), slotsDC: vecInfo(p.add(0xdc), 16),
            forced: vecInfo(p.add(0xec), 2) });
        } catch (e) {}
      }); } catch (e) {}
    });
    return out;
  }
};
"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("pid", type=int)
    ap.add_argument("--car", default="0x1a02c4c8", help="cartraffic cTransportVehicle address")
    ap.add_argument("--calls", type=int, default=600)
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--cars-only", action="store_true",
                    help="record only pools whose weights are cartraffic +0x84/+0x94")
    ap.add_argument("--city", default="riverbend", help="output name tag (letters only)")
    args = ap.parse_args()

    session = sc13probe.attach_verified(args.pid)
    w0 = int(args.car, 16) + 0x84 if args.cars_only else 0
    sc = session.create_script(JS.replace("%MAXC%", str(args.calls)).replace("%W0%", str(w0)))
    sc.load()
    api = sc.exports_sync
    try:
        consts = api.start()
        t0 = time.time()
        time.sleep(args.seconds)
        res = api.stop()
        print(f"NextHop: {res['total']} calls ({res['matched']} matched filter) in {time.time() - t0:.1f}s, recorded {len(res['calls'])}, "
              f"pools {len(res['pools'])}, consts {consts}")
        vpools = api.scan_pools(args.car)
    finally:
        sc.unload()
        session.detach()

    print(f"cVehiclePathPool objects: {len(vpools)}")
    for v in vpools[:40]:
        print(f"  graph {v['graph']:#x} w=car84/94 {v['w0IsCar84']}/{v['w1IsCar94']} nodes {v['nodeSlots']['count']} "
              f"cc {v['slotsCC']['count']} dc {v['slotsDC']['count']} dest {v['dest']['count']} "
              f"jitter {v['jitter']} uturn {v['uturn']} scale {v['scale']}")
    out_dir = os.path.join(HERE, "out")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"phase3-prep-{args.city}.json"), "w") as f:
        json.dump({"nexthop": res, "vehicle_pools": vpools}, f)
    # Sanitized replay fixture: ids instead of pointers.
    pool_ids = {k: v["id"] for k, v in res["pools"].items()}
    fixture = {
        "function": "NextHop 0xc2c7a0 (ea-app-10.3.6.0)",
        "filter": "cartraffic pools (w = car +0x84/+0x94)" if args.cars_only else "none (first calls of any pool)",
        "total_calls": res["total"], "matched_calls": res["matched"], "seconds": args.seconds,
        "consts": res["consts"],
        "pools": sorted(({"id": v["id"], "mask": v["mask"], "jitter": v["jitter"], "uturn": v["uturn"],
                          "scale": v["scale"]} for v in res["pools"].values()), key=lambda x: x["id"]),
        "candidate_fields": ["half_edge", "road_type", "in_mask", "next_node", "g_next", "dest", "w"],
        "calls": [{"pool": c["pool"], "link": c["link"], "dir": c["dir"], "rng_in": c["rngIn"],
                   "rng_out": c["rngOut"], "ret": c["ret"], "node": c["snap"]["node"],
                   "cands": c["snap"]["cands"]} for c in res["calls"]],
        "vehicle_pools": [{k: v[k] for k in ("w0IsCar84", "w1IsCar94", "jitter", "uturn", "scale", "mask")}
                          | {k: v[k]["count"] for k in ("nodeSlots", "dest", "perDir0", "perDir1", "slotsCC",
                                                         "slotsDC", "forced")}
                          for v in vpools],
    }
    del pool_ids
    fix_dir = os.path.join(HERE, "fixtures")
    os.makedirs(fix_dir, exist_ok=True)
    with open(os.path.join(fix_dir, f"nexthop_{args.city}.json"), "w") as f:
        json.dump(fixture, f, separators=(",", ":"))
    print(f"wrote fixtures/nexthop_{args.city}.json ({len(fixture['calls'])} calls)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
