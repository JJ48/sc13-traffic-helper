"""Probe A (read-only): map the road graph and LPA* pool layout behind GB::cPathRouteInfo.

One session. Phase 1 hooks the LPA* queue processor (0xc2c370) for a few seconds
only to discover every live pool and how often each runs, then removes the hook.
Phase 2 is pure memory reads (no hooks): pool headers, the shared road graph,
its 28-byte link records, 24-byte segment records, per-node 16-byte slots, the
directional link-cost arrays and candidate node-position arrays.

usage: probe_roadgraph.py <pid> <discover_seconds> <out.json>
"""
import json
import struct
import sys
import time
from collections import Counter

import sc13probe

JS = r"""
var pools = {};
var hook = Interceptor.attach(ptr(0xc2c370), { onEnter: function (a) {
  var k = this.context.ecx.toString(), p = pools[k];
  if (!p) { p = pools[k] = { calls: 0, budgets: {} }; }
  p.calls++; var b = a[0].toInt32(); p.budgets[b] = (p.budgets[b] || 0) + 1;
} });
rpc.exports = {
  pools: function () { return pools; },
  unhook: function () { hook.detach(); Interceptor.flush(); return true; },
  read: function (a, n) { try { return ptr(a).readByteArray(n); } catch (e) { return null; } },
  rtti: function (a) {
    try { var vt = ptr(a).readPointer(); return vt.sub(4).readPointer().add(0xc).readPointer().add(8).readCString(); }
    catch (e) { return null; }
  }
};
"""

MAX_ARRAY = 8 << 20  # never pull more than 8 MiB for one array


def main() -> int:
    pid, secs, out = int(sys.argv[1]), float(sys.argv[2]), sys.argv[3]
    session = sc13probe.attach_verified(pid)
    sc = session.create_script(JS)
    sc.load()
    api = sc.exports_sync
    t0 = time.time()
    time.sleep(secs)
    pools = api.pools()
    api.unhook()  # everything below is read-only memory access, no hooks installed
    elapsed = time.time() - t0

    def read(addr, n):
        if not addr or n <= 0:
            return None
        buf = bytearray()
        for off in range(0, n, 1 << 20):
            chunk = api.read(hex(addr + off), min(1 << 20, n - off))
            if chunk is None:
                return None
            buf += bytes(chunk)
        return bytes(buf)

    u32 = lambda b, o: struct.unpack_from("<I", b, o)[0]
    i32 = lambda b, o: struct.unpack_from("<i", b, o)[0]
    f32 = lambda b, o: struct.unpack_from("<f", b, o)[0]

    def vector(hdr, off, elem):
        """Interpret hdr[off:off+12] as an MSVC std::vector {begin, end, cap}."""
        b, e, c = u32(hdr, off), u32(hdr, off + 4), u32(hdr, off + 8)
        if b and b <= e <= c and (e - b) % elem == 0 and (e - b) <= MAX_ARRAY:
            return b, (e - b) // elem
        return None

    # ---- pools ----
    pool_rows = []
    graphs = Counter()
    for k, info in pools.items():
        p = int(k, 16)
        h = read(p, 0x100)
        if h is None:
            continue
        graphs[u32(h, 4)] += 1
        mask = h[0x38:0x58]
        classes = [i for i in range(256) if mask[i >> 3] >> (i & 7) & 1]
        pool_rows.append({
            "pool": k, "calls": info["calls"], "budgets": info["budgets"], "rtti": api.rtti(hex(p)),
            "graph": hex(u32(h, 4)), "w1_pp": hex(u32(h, 8)), "w0_pp": hex(u32(h, 0xC)),
            "slots": hex(u32(h, 0x10)), "slots_end": hex(u32(h, 0x14)), "table": hex(u32(h, 0x20)),
            "classes": classes, "queue_len": (u32(h, 0x5C) - u32(h, 0x58)) // 4,
            "rng": u32(h, 0x68), "f6c": i32(h, 0x6C), "f70": f32(h, 0x70), "jitter_74": f32(h, 0x74),
            "uturn_78": f32(h, 0x78), "b7c": h[0x7C], "scale_80": f32(h, 0x80),
            "hdr_hex": h.hex(),
        })
    pool_rows.sort(key=lambda r: -r["calls"])

    # ---- shared graph ----
    graph = graphs.most_common(1)[0][0] if graphs else 0
    gh = read(graph, 0x200) or b""
    gvectors = []
    for off in range(0, len(gh) - 12, 4):
        for elem in (4, 8, 12, 16, 20, 24, 28, 32):
            v = vector(gh, off, elem)
            if v and v[1] > 0:
                gvectors.append({"off": hex(off), "elem": elem, "begin": hex(v[0]), "count": v[1]})

    link_v = vector(gh, 0x7C, 28)
    links = []
    if link_v:
        raw = read(link_v[0], link_v[1] * 28) or b""
        for i in range(len(raw) // 28):
            links.append(list(struct.unpack_from("<7i", raw, i * 28)))
    seg_flags_v = vector(gh, 0xC0, 4)
    segs = []
    seg_base = u32(gh, 0xD0) if len(gh) > 0xD4 else 0
    seg_ids = sorted({l[6] for l in links if l[6] >= 0})
    if seg_base and seg_ids:
        top = max(seg_ids) + 1
        raw = read(seg_base, top * 24) or b""
        flags = read(seg_flags_v[0], seg_flags_v[1] * 4) if seg_flags_v else b""
        for s in range(len(raw) // 24):
            rec = struct.unpack_from("<6i", raw, s * 24)
            segs.append({"seg": s, "i32": rec, "f32": [round(f32(raw, s * 24 + 4 * j), 3) for j in range(6)],
                         "flag": (u32(flags, s * 4) if flags and s * 4 + 4 <= len(flags) else None)})

    # ---- candidate node / link arrays: first elements as floats ----
    samples = []
    for v in gvectors:
        if v["elem"] in (12, 16, 20, 24, 28, 32) and v["count"] >= 50:
            raw = read(int(v["begin"], 16), min(v["count"], 8) * v["elem"]) or b""
            samples.append({**v, "first_f32": [round(f32(raw, o), 2) for o in range(0, len(raw), 4)][:40],
                            "first_i32": [i32(raw, o) for o in range(0, len(raw), 4)][:40]})

    # ---- per-pool slot + directional cost sample (hottest and a few others) ----
    pool_detail = []
    for r in pool_rows[:1] + pool_rows[1::max(1, len(pool_rows) // 6)][:6]:
        n_nodes = (int(r["slots_end"], 16) - int(r["slots"], 16)) // 16
        slots = read(int(r["slots"], 16), min(n_nodes, 200000) * 16) or b""
        g = [f32(slots, i * 16 + 8) for i in range(len(slots) // 16)]
        rhs = [f32(slots, i * 16 + 12) for i in range(len(slots) // 16)]
        heap = [i32(slots, i * 16 + 4) for i in range(len(slots) // 16)]
        finite = [x for x in g if x < 3.0e38]
        costs = {}
        for name in ("w0_pp", "w1_pp"):
            pp = int(r[name], 16)
            arr_ptr = struct.unpack("<I", read(pp, 4) or b"\0\0\0\0")[0]
            arr = read(arr_ptr, len(links) * 4) if arr_ptr and links else None
            if arr:
                vals = [f32(arr, i * 4) for i in range(len(arr) // 4)]
                fin = [x for x in vals if x < 3.0e38]
                costs[name] = {"n": len(vals), "finite": len(fin), "min": min(fin) if fin else None,
                               "max": max(fin) if fin else None, "first": [round(x, 3) for x in vals[:12]]}
        pool_detail.append({
            "pool": r["pool"], "calls": r["calls"], "nodes": n_nodes, "g_finite": len(finite),
            "g_min": min(finite) if finite else None, "g_max": max(finite) if finite else None,
            "g_eq_rhs": sum(1 for a, b in zip(g, rhs) if a == b), "queued": sum(1 for h in heap if h >= 0),
            "slot0_word0": [u32(slots, i * 16) for i in range(min(8, len(slots) // 16))],
            "costs": costs,
        })

    sc.unload()
    session.detach()
    report = {
        "discover_seconds": round(elapsed, 1), "pool_count": len(pool_rows),
        "graphs": {hex(k): v for k, v in graphs.items()}, "graph": hex(graph), "graph_hdr_hex": gh.hex(),
        "graph_vectors": gvectors, "array_samples": samples,
        "link_count": len(links), "links_first": links[:400], "segment_count": len(segs), "segments_first": segs[:400],
        "pools": pool_rows, "pool_detail": pool_detail,
    }
    json.dump(report, open(out, "w"), indent=1)
    print(f"pools={len(pool_rows)} graphs={dict(report['graphs'])} links={len(links)} segments={len(segs)} -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
