r"""Read-only sparse snapshot of everything the §34–§36 OD-persist / bus-declump readers touch (§36.5).

ReadProcessMemory only: no Frida, no injection, no writes. Intended for a PAUSED city so the
snapshot is self-consistent (the script refuses to run if the sim tick advances during capture
unless --allow-running is given).

Covers the memory read by sim-runtime's `build_live_roster`, `resolve_od_resources`,
`resolve_city_bus_entries`, `before_select_key`, `before_scan_stop` and `bus_declump`:

  sim struct, content db [sim+0x10] (+0x90 mID vector, +0x284/+0x294 TransportEntry deque map+blocks),
  units vector [sim+0x554..0x558] (0x380 each) + each active unit's +0x210 resource map and
  +0x36c waypoint vector, waypoints [sim+0x2dc] (32 B each), cartraffic struct, veh+0x120 pool keymap,
  veh+0x1f8 pool deque map + blocks (4 x 0x108 pools/block) + each live pool's +0xac/+0xbc stop-list
  link records and 8-B entries, veh+0x64 occupancy map (buckets incl. end sentinel, 0x18-B nodes,
  occ records), veh+0x1d0 agent map (buckets, 0x1e0-B nodes with the inline agent, +0xcc queues),
  sim+0x165c transaction generation vector, [sim+0x166c] 200-B transactions for every live idx +
  their +0x1c cargo maps, rec92 table [[veh+0xc]+0x14] (0x5c each) + every +0xc key vector, and
  (unless --no-graph) the road graph [veh+0xa4] arrays, extra-cost vectors +0x84/+0x94 and the
  +0x110 link-load records with their +0x18/+0x28 vehicle vectors (RoadMirror sync).

Binary format (little-endian):
  header  = struct "<8sIIIIIII": magic b"SC13OD01", sim, veh, car_handler, vehicle_vtable,
            sim_vtable, tick, n_blocks                                   (36 bytes)
  block_i = struct "<II": va, len, then `len` raw bytes                 (8 + len bytes)
Blocks are sorted by va, non-overlapping, and adjacent/overlapping ranges are merged. Any address
the runtime reads is either inside one block or was unreadable at capture time.
A sidecar <out>.idx.json lists per-region byte counts (numbers only, no PII).

usage: capture_od_snapshot.py <pid> <cartraffic hex> <out.bin> [--no-graph] [--allow-running]
"""
import ctypes
import json
import struct
import sys
import time
from collections import defaultdict

k32 = ctypes.WinDLL("kernel32", use_last_error=True)

MAGIC = b"SC13OD01"
CAR_HANDLER = 0x54ABDF8C
VEHICLE_VTABLE = 0x00D26B84
SIM_VTABLE = 0x00D20888
CONTENT_VTABLE = 0x00D20CA0
POOL_VTABLE = 0x00D26B3C
AGENT_VTABLE = 0x00D26B20
TICK_OFF = 0x17A0

SIM_STRUCT = 0x1800        # covers +0x2dc, +0x554, +0x165c, +0x166c, +0x17a0
VEH_STRUCT = 0x240         # covers +0x44, +0x64, +0xa4, +0x110, +0x120, +0x1d0..0x1dc, +0x1f8..0x214
DB_STRUCT = 0x2B0          # covers +0x90, +0x284..0x2a4
UNIT_STRIDE = 0x380
WP_STRIDE = 32
POOL_STRIDE, POOLS_PER_BLOCK = 0x108, 4
TE_STRIDE, TE_PER_BLOCK = 0xD4, 4
TRANS_STRIDE = 200
REC92_STRIDE = 0x5C
AGENT_NODE = 0x1E0         # key +0, agent inline +4 (0x1d4 B), next +0x1dc
OCC_NODE = 0x18            # key +0, occ* +4, next +0x14
OCC_REC = 0x10             # reserved at +4
MAX_N = 1 << 22


class Proc:
    def __init__(self, pid):
        self.h = k32.OpenProcess(0x0010 | 0x0400, False, pid)  # VM_READ | QUERY_INFORMATION only
        if not self.h:
            raise OSError(f"OpenProcess({pid}) failed: {ctypes.get_last_error()}")

    def rd(self, a, n):
        if a == 0 or n <= 0:
            return None
        b = ctypes.create_string_buffer(n)
        r = ctypes.c_size_t()
        if not k32.ReadProcessMemory(self.h, ctypes.c_void_p(a), b, n, ctypes.byref(r)) or r.value != n:
            return None
        return b.raw

    def u(self, a):
        d = self.rd(a, 4)
        return struct.unpack("<I", d)[0] if d else 0


class Capture:
    def __init__(self, p):
        self.p = p
        self.ranges = []
        self.regions = defaultdict(lambda: [0, 0])  # label -> [blocks, bytes]
        self.unreadable = defaultdict(int)

    def add(self, label, va, n):
        """Record [va, va+n) if readable; returns the bytes (or None)."""
        if va == 0 or n <= 0 or n > 64 << 20:
            return None
        d = self.p.rd(va, n)
        if d is None:
            self.unreadable[label] += 1
            return None
        self.ranges.append((va, n))
        self.regions[label][0] += 1
        self.regions[label][1] += n
        return d

    def vec(self, label, at, stride, struct_bytes=None, max_n=MAX_N):
        """std::vector {begin, end, ...} at `at`; records the element array. Returns (begin, n, data)."""
        hdr = struct_bytes if struct_bytes is not None else self.p.rd(at, 8)
        if not hdr:
            return 0, 0, b""
        b, e = struct.unpack_from("<II", hdr)
        if b == 0 or e <= b or (e - b) % stride or (e - b) // stride > max_n:
            return b, 0, b""
        d = self.add(label, b, e - b)
        return (b, (e - b) // stride, d) if d else (b, 0, b"")

    def deque_blocks(self, label, begin_it, end_it, stride, per):
        """MSVC-style deque iterators {cur, first, last, node}: map slice + every block. Returns blocks list."""
        bc, bf, bl, bn = struct.unpack("<4I", begin_it)
        ec, ef, el, en = struct.unpack("<4I", end_it)
        if bn == 0 or en < bn or (en - bn) // 4 > MAX_N:
            return []
        m = self.add(label + ".map", bn, en - bn + 4)
        if not m:
            return []
        blocks = []
        for i in range((en - bn) // 4 + 1):
            blk = struct.unpack_from("<I", m, i * 4)[0]
            if blk and self.add(label + ".block", blk, stride * per):
                blocks.append(blk)
        return blocks

    def merged(self):
        out = []
        for va, n in sorted(self.ranges):
            if out and va <= out[-1][0] + out[-1][1]:
                pv, pn = out[-1]
                out[-1] = (pv, max(pn, va + n - pv))
            else:
                out.append((va, n))
        return out


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    flags = {a for a in sys.argv[1:] if a.startswith("--")}
    pid, veh, out_path = int(args[0]), int(args[1], 16), args[2]
    p = Proc(pid)
    c = Capture(p)

    vs = c.add("veh", veh, VEH_STRUCT)
    if not vs:
        sys.exit("cartraffic unreadable")
    V = lambda off: struct.unpack_from("<I", vs, off)[0]  # noqa: E731
    vehicle_vtable, car_handler, sim = V(0), V(0x30), V(0x44)
    if vehicle_vtable != VEHICLE_VTABLE or car_handler != CAR_HANDLER:
        sys.exit(f"not cartraffic: vt={vehicle_vtable:#x} handler={car_handler:#x}")
    ss = c.add("sim", sim, SIM_STRUCT)
    if not ss:
        sys.exit("sim unreadable")
    S = lambda off: struct.unpack_from("<I", ss, off)[0]  # noqa: E731
    sim_vtable, tick = S(0), S(TICK_OFF)
    if sim_vtable != SIM_VTABLE:
        sys.exit(f"sim vtable {sim_vtable:#x}")

    # --- content db: mID vector + TransportEntry deque -------------------------------------------
    db = S(0x10)
    ds = c.add("db", db, DB_STRUCT)
    D = lambda off: struct.unpack_from("<I", ds, off)[0]  # noqa: E731
    if D(0) != CONTENT_VTABLE:
        print(f"WARN content vtable {D(0):#x}")
    _, n_mid, _ = c.vec("db.mid_vec", db + 0x90, 8, ds[0x90:0x98])
    te_blocks = c.deque_blocks("db.transport_entries", ds[0x284:0x294], ds[0x294:0x2A4], TE_STRIDE, TE_PER_BLOCK)

    # --- units ----------------------------------------------------------------------------------
    ub, n_units, units = c.vec("units", sim + 0x554, UNIT_STRIDE, ss[0x554:0x55C], 1 << 16)
    wp_ids = set()
    n_active = 0
    for i in range(n_units):
        u = units[i * UNIT_STRIDE:(i + 1) * UNIT_STRIDE]
        if u[0x64] == 0:
            continue
        n_active += 1
        c.vec("unit.resources", ub + i * UNIT_STRIDE + 0x210, 12, u[0x210:0x218], 4096)
        _, nw, wd = c.vec("unit.waypoints", ub + i * UNIT_STRIDE + 0x36C, 8, u[0x36C:0x374], 4096)
        for j in range(nw):
            wp_ids.add(struct.unpack_from("<I", wd, j * 8 + 4)[0])

    # --- pools: keymap + deque + stop lists -------------------------------------------------------
    _, n_keys, km = c.vec("veh.pool_keymap", veh + 0x120, 4, vs[0x120:0x128], 1 << 16)
    pool_blocks = c.deque_blocks("veh.pool_deque", vs[0x1F8:0x208], vs[0x208:0x218], POOL_STRIDE, POOLS_PER_BLOCK)
    cur, first, _last, node = struct.unpack_from("<4I", vs, 0x1F8)
    live_pools = 0
    stop_entries = 0
    if first and node and cur >= first:
        base_j = (cur - first) // POOL_STRIDE
        for key in range(n_keys):
            pi = struct.unpack_from("<i", km, key * 4)[0]
            if pi < 0:
                continue
            j = base_j + pi
            blk = p.u(node + (j // POOLS_PER_BLOCK) * 4)
            pool = blk + (j % POOLS_PER_BLOCK) * POOL_STRIDE if blk else 0
            pd = c.add("pool", pool, POOL_STRIDE) if pool else None
            if not pd or struct.unpack_from("<I", pd, 0)[0] != POOL_VTABLE:
                continue
            live_pools += 1
            for end in range(2):
                off = 0xAC + end * 0x10
                rb, nrec, recs = c.vec("pool.stop_link_records", pool + off, 20, pd[off:off + 8], 1 << 16)
                for r in range(nrec):
                    cnt, eb, ee = struct.unpack_from("<iII", recs, r * 20)
                    if cnt <= 0 or eb == 0 or ee <= eb or (ee - eb) % 8 or (ee - eb) > 1 << 20:
                        continue
                    ed = c.add("pool.stop_entries", eb, ee - eb)
                    if ed:
                        stop_entries += (ee - eb) // 8
                        for k in range(0, ee - eb, 8):
                            wp_ids.add(struct.unpack_from("<I", ed, k + 4)[0])

    # --- occupancy map veh+0x64 -------------------------------------------------------------------
    ob, ocount = struct.unpack_from("<II", vs, 0x68)
    occ_nodes = 0
    bk = c.add("veh.occ_buckets", ob, ocount * 4 + 4) if 0 < ocount < 1 << 22 else None
    if bk:
        for bi in range(ocount):
            n = struct.unpack_from("<I", bk, bi * 4)[0]
            for _ in range(4096):
                if n == 0 or n == 0xFFFFFFFF:
                    break
                nd = c.add("occ.node", n, OCC_NODE)
                if not nd:
                    break
                occ_nodes += 1
                k, occ = struct.unpack_from("<II", nd, 0)
                wp_ids.add(k)
                if occ:
                    c.add("occ.record", occ, OCC_REC)
                n = struct.unpack_from("<I", nd, 0x14)[0]

    # --- agent map veh+0x1d0 ----------------------------------------------------------------------
    ab, acount = struct.unpack_from("<II", vs, 0x1D4)
    agents, queue_items, agent_trans = 0, 0, set()
    ak = c.add("veh.agent_buckets", ab, acount * 4) if 0 < acount < 1 << 22 else None
    if ak:
        c.add("veh.agent_buckets", ab + acount * 4, 4)  # sentinel, if any
        for bi in range(acount):
            n = struct.unpack_from("<I", ak, bi * 4)[0]
            for _ in range(4096):
                if n == 0 or n == 0xFFFFFFFF:
                    break
                nd = c.add("agent.node", n, AGENT_NODE)
                if not nd:
                    break
                agents += 1
                agent_trans.add(struct.unpack_from("<I", nd, 0)[0])
                _, nq, qd = c.vec("agent.queue", n + 4 + 0xCC, 12, nd[4 + 0xCC:4 + 0xD4], 4096)
                queue_items += nq
                for q in range(nq):
                    wp_ids.add(struct.unpack_from("<I", qd, q * 12)[0])
                n = struct.unpack_from("<I", nd, 0x1DC)[0]

    # --- waypoints [sim+0x2dc] --------------------------------------------------------------------
    wps = S(0x2DC)
    wps_end = S(0x2E0)
    if wps and wps_end > wps and (wps_end - wps) % WP_STRIDE == 0 and (wps_end - wps) < 64 << 20:
        n_wps = (wps_end - wps) // WP_STRIDE
        wp_src = "sim+0x2e0 end"
    else:
        sane = [w for w in wp_ids if w < 1 << 20]
        n_wps = (max(sane) + 1) if sane else 0
        wp_src = "max referenced id"
    if not c.add("waypoints", wps, n_wps * WP_STRIDE):
        # fall back to per-referenced-id records
        for w in sorted(w for w in wp_ids if w < 1 << 20):
            c.add("waypoints", wps + w * WP_STRIDE, WP_STRIDE)

    # --- transactions -----------------------------------------------------------------------------
    gb, n_gen, gen = c.vec("sim.trans_gen", sim + 0x165C, 4, ss[0x165C:0x1664], 1 << 22)
    tbase = S(0x166C)
    live_trans, cargo_entries = 0, 0
    for idx in range(n_gen):
        if struct.unpack_from("<I", gen, idx * 4)[0] & 1:
            continue
        td = c.add("trans", tbase + idx * TRANS_STRIDE, TRANS_STRIDE)
        if not td:
            continue
        live_trans += 1
        _, nc, _ = c.vec("trans.cargo", tbase + idx * TRANS_STRIDE + 0x1C, 12, td[0x1C:0x24], 4096)
        cargo_entries += nc
    for idx in agent_trans:  # agent-map keys even if the gen word says free (diagnostic)
        if idx < n_gen and struct.unpack_from("<I", gen, idx * 4)[0] & 1:
            c.add("trans.agent_free_gen", tbase + idx * TRANS_STRIDE, TRANS_STRIDE)

    # --- rec92 table [[veh+0xc]+0x14] -------------------------------------------------------------
    owner = V(0xC)
    od = c.add("rec92.owner", owner, 0x20)
    n_rec, rec_keys = 0, 0
    if od:
        rb, n_rec, recs = c.vec("rec92.table", owner + 0x14, REC92_STRIDE, od[0x14:0x1C], 1 << 20)
        for r in range(n_rec):
            _, nk, _ = c.vec("rec92.keys", rb + r * REC92_STRIDE + 0xC, 4, recs[r * REC92_STRIDE + 0xC:r * REC92_STRIDE + 0x14], 4096)
            rec_keys += nk

    # --- road graph (RoadMirror sync) -------------------------------------------------------------
    graph_info = {}
    if "--no-graph" not in flags:
        graph = V(0xA4)
        gs = c.add("graph", graph, 0x100)
        if gs:
            for name, off, stride in (("nodes", 0x20, 12), ("links", 0x7C, 28), ("lengths", 0x90, 4),
                                      ("segment_flags", 0xC0, 4), ("segments", 0xD0, 24)):
                _, n, _ = c.vec("graph." + name, graph + off, stride, gs[off:off + 8])
                graph_info[name] = n
        for name, off in (("extra0", 0x84), ("extra1", 0x94)):
            _, n, _ = c.vec("veh." + name, veh + off, 4, vs[off:off + 8])
            graph_info[name] = n
        lb, nl, ld = c.vec("veh.link_loads", veh + 0x110, 56, vs[0x110:0x118])
        graph_info["link_loads"] = nl
        veh_entries = 0
        for i in range(nl):
            for off in (0x18, 0x28):
                _, n, _ = c.vec("link_load.vehicles", lb + i * 56 + off, 20, ld[i * 56 + off:i * 56 + off + 8], 4096)
                veh_entries += n
        graph_info["link_vehicle_entries"] = veh_entries

    # --- consistency: paused? ---------------------------------------------------------------------
    time.sleep(0.5)
    tick2 = p.u(sim + TICK_OFF)
    if tick2 != tick and "--allow-running" not in flags:
        sys.exit(f"tick advanced {tick} -> {tick2} during capture: pause the city or pass --allow-running")

    # --- write ------------------------------------------------------------------------------------
    blocks = c.merged()
    total_payload = 0
    with open(out_path, "wb") as f:
        f.write(struct.pack("<8sIIIIIII", MAGIC, sim, veh, car_handler, vehicle_vtable, sim_vtable, tick, len(blocks)))
        for va, n in blocks:
            d = p.rd(va, n)
            if d is None:  # union of readable adjacent ranges; should not happen
                sys.exit(f"merged block {va:#x}+{n:#x} unreadable")
            f.write(struct.pack("<II", va, n))
            f.write(d)
            total_payload += n
    size = 36 + 8 * len(blocks) + total_payload
    summary = {
        "format": "SC13OD01: <8sIIIIIII header (36 B) + n_blocks x (<II va,len + bytes), sorted, merged",
        "tick": tick, "tick_after": tick2, "file_bytes": size, "n_blocks": len(blocks),
        "payload_bytes": total_payload,
        "counts": {
            "mid_entries": n_mid, "transport_entry_blocks": len(te_blocks), "units": n_units,
            "active_units": n_active, "pool_keys": n_keys, "pool_blocks": len(pool_blocks),
            "live_pools": live_pools, "stop_entries": stop_entries, "occ_buckets": ocount,
            "occ_nodes": occ_nodes, "agent_buckets": acount, "agents": agents,
            "queue_items": queue_items, "waypoints": n_wps, "waypoints_source": wp_src,
            "trans_gen": n_gen, "live_trans": live_trans, "cargo_entries": cargo_entries,
            "rec92": n_rec, "rec92_keys": rec_keys, "graph": graph_info,
        },
        "regions": {k: {"blocks": v[0], "bytes": v[1]} for k, v in sorted(c.regions.items())},
        "unreadable": dict(c.unreadable),
    }
    with open(out_path + ".idx.json", "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps({k: summary[k] for k in ("tick", "tick_after", "file_bytes", "n_blocks", "payload_bytes", "counts", "unreadable")}, indent=1))


if __name__ == "__main__":
    main()
