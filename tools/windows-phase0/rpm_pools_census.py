r"""Read-only (ReadProcessMemory only, no Frida, no writes) snapshot of car path pools,
their goal/sink link-ends, and the live car fleet, for sim-sandbox calibration (§27).

Layout (10.3.6.0, see PHASE1_FINDINGS §25 and docs/re/phase0_notes.md §27):
  cartraffic +0x120  std::vector<int32>  key (destination unit-type index) -> pool index (-1 none)
  cartraffic +0x1f0  deque of 0x108-byte SC::cVehiclePathPool, 4 per block, begin iterator at +0x1f8
                     {cur, first, last, node}
  pool +0x04 graph, +0x08/+0x0c weight vector ptrs, +0x38 256-bit road-type mask, +0x78 U-turn penalty
       (pedestrian-only), +0xac/+0xbc per-link-end dest records (20 B, dword0 = free capacity count),
       +0xcc/+0xdc per-link-end LPA* slots (16 B: +4 queue idx, +8 g, +0xc rhs), +0x100, +0x104
  agents: cartraffic +0x1d0 hash map (buckets [+0x1d4], count [+0x1d8], node {key, agent @+4, next @+0x1dc})
  per-trip 92-byte record: [[cartraffic+0xc]+0x14] + idx*0x5c: +0x30 pool key, +0x3c f32 pos[3], +0x54 vmax
  transaction: [sim+0x166c] + idx*200: +0 TransportEntry idx, +4 handler, +8 src {idx,gen}, +0x10 dst
  TransportEntry deque: [sim+0x10] +0x284 {cur, first, last, node}, 212-B entries, 4 per block; +8 mID

usage: rpm_pools_census.py <pid> <cartraffic hex> <out.json> [--focus 31:0,28:0,28:1] [--fields] [--label L]
--fields (Q30, Mac 12-04): adds a "fields" block, read first in one pass: for EVERY pool the whole LPA* field per link end
  (+0xcc end 0 / +0xdc end 1 slots: g, rhs, queue idx) and the free count of every link end (+0xac/+0xbc dword0), plus the
  slot-63 extra cost of every link-dir (cartraffic +0x84 dir 0 / +0x94 dir 1, f32 per link, PHASE1_FINDINGS 24.1) and the
  static link cost graph+0x90; ticks read before and after the pass. Non-finite floats are written as null.
Output is numbers only (no paths, names or account data).
"""
import ctypes
import json
import struct
import sys
from collections import Counter, defaultdict

k32 = ctypes.WinDLL("kernel32", use_last_error=True)


class Proc:
    def __init__(self, pid):
        self.h = k32.OpenProcess(0x0010 | 0x0400, False, pid)
        if not self.h:
            raise OSError(f"OpenProcess({pid}) failed: {ctypes.get_last_error()}")

    def rd(self, a, n):
        b = ctypes.create_string_buffer(n)
        r = ctypes.c_size_t()
        if not k32.ReadProcessMemory(self.h, ctypes.c_void_p(a), b, n, ctypes.byref(r)):
            raise OSError(hex(a))
        return b.raw

    def u(self, a):
        return struct.unpack("<I", self.rd(a, 4))[0]

    def i(self, a):
        return struct.unpack("<i", self.rd(a, 4))[0]

    def f(self, a):
        return struct.unpack("<f", self.rd(a, 4))[0]


def main():
    pid, car, out_path = int(sys.argv[1]), int(sys.argv[2], 16), sys.argv[3]
    focus = [(31, 0), (28, 0), (28, 1), (31, 1)]
    if "--focus" in sys.argv:
        focus = [tuple(int(x) for x in t.split(":")) for t in sys.argv[sys.argv.index("--focus") + 1].split(",")]
    p = Proc(pid)
    sim = p.u(car + 0x44)
    tick = p.u(sim + 0x17a0)
    graph = p.u(car + 0xa4)
    n_links = (p.u(graph + 0x94) - p.u(graph + 0x90)) // 4
    links = struct.unpack(f"<{n_links * 7}i", p.rd(p.u(graph + 0x7c), n_links * 28))
    node_of_end = lambda li, end: links[li * 7 + end]  # noqa: E731

    # pool table + deque
    kb, ke = p.u(car + 0x120), p.u(car + 0x124)
    keymap = struct.unpack(f"<{(ke - kb) // 4}i", p.rd(kb, ke - kb)) if ke > kb else ()
    cur, first, _last, node = struct.unpack("<IIII", p.rd(car + 0x1f8, 16))

    def pool_addr(pi):
        j = (cur - first) // 0x108 + pi
        return p.u(node + (j // 4) * 4) + (j % 4) * 0x108

    def vec(a, elem):
        b, e = p.u(a), p.u(a + 4)
        n = (e - b) // elem if e >= b else 0
        return (b, n)

    fields = None
    if "--fields" in sys.argv:
        fields = read_fields(p, car, graph, n_links, keymap, pool_addr, vec, sim, tick)
        with open(out_path, "w") as fh:  # fields first: a later read failure still leaves the fields block on disk
            json.dump(dict(tick=tick, n_links=n_links, partial="fields only", fields=fields), fh, separators=(",", ":"))
    pools = []
    for key, pi in enumerate(keymap):
        if pi < 0:
            continue
        pa = pool_addr(pi)
        vt = p.u(pa)
        if vt != 0xD26B3C:
            pools.append(dict(key=key, pool_idx=pi, error=f"vtable {vt:#x}"))
            continue
        w0 = p.u(pa + 8)
        mask = list(struct.unpack("<8I", p.rd(pa + 0x38, 32)))
        sinks = []
        for end, off_d, off_s in ((0, 0xAC, 0xCC), (1, 0xBC, 0xDC)):
            db, dn = vec(pa + off_d, 20)
            sb, sn = vec(pa + off_s, 16)
            dd = p.rd(db, dn * 20) if dn else b""
            ss = p.rd(sb, sn * 16) if sn else b""
            for li in range(min(dn, n_links)):
                cnt = struct.unpack_from("<i", dd, li * 20)[0]
                if cnt > 0:
                    g = struct.unpack_from("<f", ss, li * 16 + 8)[0] if li < sn else None
                    sinks.append([li, end, node_of_end(li, end ^ 1), cnt, round(g, 2) if g is not None else None])
        g_at = {}
        for li, d in focus:
            sb, sn = vec(pa + (0xDC if d else 0xCC), 16)
            g_at[f"L{li}/d{d}"] = round(p.f(sb + li * 16 + 8), 2) if li < sn else None
        pools.append(dict(key=key, pool_idx=pi, weights_are_cartraffic=(w0 == car + 0x84),
                          uturn_penalty=p.f(pa + 0x78), jitter=p.f(pa + 0x74), scale=p.f(pa + 0x80),
                          road_type_mask=mask, oneway_side=p.i(pa + 0x100), dest_either_side_flag=p.rd(pa + 0x104, 1)[0],
                          n_sinks=len(sinks), sinks=sinks, g_at_focus=g_at))

    # agents
    B, nb = p.u(car + 0x1d4), p.u(car + 0x1d8)
    rec92 = p.u(p.u(car + 0xc) + 0x14)
    tb = p.u(sim + 0x166c)
    te = p.u(sim + 0x10)
    tcur, tfirst, _tl, tnode = struct.unpack("<IIII", p.rd(te + 0x284, 16))

    def mid(ei):
        try:
            j = (tcur - tfirst) // 212 + ei
            return p.u(p.u(tnode + (j // 4) * 4) + (j % 4) * 212 + 8)
        except OSError:
            return None

    agents = {}
    for bi in range(nb):
        nd = p.u(B + bi * 4)
        guard = 0
        while nd and guard < 64:
            try:
                raw = p.rd(nd, 0x1e0)
            except OSError:
                break
            key = struct.unpack_from("<I", raw, 0)[0]
            agents[key] = dict(ln=struct.unpack_from("<f", raw, 4 + 0x16C)[0], spd=struct.unpack_from("<f", raw, 4 + 0x15C)[0],
                               fl=struct.unpack_from("<I", raw, 4 + 0x40)[0])
            nd = struct.unpack_from("<I", raw, 0x1DC)[0]
            guard += 1
    # on-link positions
    recb = p.u(car + 0x110)
    on = {}
    for li in range(n_links):
        for d in (0, 1):
            vb, ve = struct.unpack("<II", p.rd(recb + li * 56 + 0x18 + d * 16, 8))
            c = (ve - vb) // 20 if ve >= vb else 0
            if 0 < c < 4096:
                data = p.rd(vb, c * 20)
                for kk in range(c):
                    on[struct.unpack_from("<i", data, kk * 20 + 16)[0]] = (li, d)
    pool_users = Counter()
    pool_users_on_links = Counter()
    by_mid = defaultdict(lambda: dict(n=0, on_links=0, len=[], vmax=[]))
    focus_rows = defaultdict(list)
    for key, ag in agents.items():
        try:
            r = p.rd(rec92 + key * 0x5C, 0x5C)
            tr = p.rd(tb + key * 200, 0x18)
        except OSError:
            continue
        pkey = struct.unpack_from("<i", r, 0x30)[0]
        pos = struct.unpack_from("<3f", r, 0x3C)
        vmax = struct.unpack_from("<f", r, 0x54)[0]
        ei, hid, si, sg, di, dg = struct.unpack_from("<iIiIiI", tr, 0)
        m = mid(ei) if hid == 0x54ABDF8C else None
        pool_users[pkey] += 1
        loc = on.get(key)
        if loc:
            pool_users_on_links[pkey] += 1
        b = by_mid[f"{m:#010x}" if m is not None else f"handler_{hid:#x}"]
        b["n"] += 1
        b["on_links"] += 1 if loc else 0
        b["len"].append(ag["ln"])
        b["vmax"].append(vmax)
        if loc in focus:
            focus_rows[f"L{loc[0]}/d{loc[1]}"].append([pkey, round(ag["spd"], 1), [round(x, 1) for x in pos], si, di])

    def med(v):
        v = sorted(v)
        return round(v[len(v) // 2], 2) if v else None

    fleet = sorted(([k, v["n"], v["on_links"], med(v["len"]), med(v["vmax"])] for k, v in by_mid.items()), key=lambda r: -r[1])
    for pl in pools:
        pl["agents"] = pool_users.get(pl["key"], 0)
        pl["agents_on_links"] = pool_users_on_links.get(pl["key"], 0)
    out = dict(
        label=sys.argv[sys.argv.index("--label") + 1] if "--label" in sys.argv else None,
        note="Read-only RPM snapshot; sinks = [link, end, node, free_capacity_count, g]; focus rows = [pool_key, speed, spawn_pos_xyz(rec92+0x3c), src_unit_idx, dst_unit_idx]",
        tick=tick, n_links=n_links, n_pools=len(pools), agents_total=len(agents), agents_on_links=sum(1 for a in agents if a in on),
        pools=pools, fleet_by_mid_fields=["mID_or_handler", "agents", "on_links", "median_len", "median_vmax"], fleet_by_mid=fleet,
        focus_linkdirs={k: dict(n=len(v), pools=Counter(r[0] for r in v).most_common(), rows=v[:60]) for k, v in focus_rows.items()},
    )
    if fields is not None:
        out["fields"] = fields
    with open(out_path, "w") as fh:
        json.dump(out, fh, separators=(",", ":"))
    print(f"tick {tick}: {len(pools)} pools, {len(agents)} agents ({out['agents_on_links']} on links) -> {out_path}")


def _fl(v, nd=3):
    return round(v, nd) if v == v and abs(v) != float("inf") else None


def read_fields(p, car, graph, n_links, keymap, pool_addr, vec, sim, tick0):
    """Q30: whole-field pass, raw buffers first (one RPM per vector), decoding after."""
    raw = {}
    done = set()
    for key, pi in enumerate(keymap):
        if pi < 0 or pi in done:
            continue
        done.add(pi)
        pa = pool_addr(pi)
        r = dict(pa=pa, vt=p.u(pa), w=(p.u(pa + 8), p.u(pa + 0xC)))
        for nm, off, el in (("s0", 0xCC, 16), ("s1", 0xDC, 16), ("d0", 0xAC, 20), ("d1", 0xBC, 20)):
            b, n = vec(pa + off, el)
            r[nm] = (n, p.rd(b, n * el) if 0 < n <= 65536 else b"")
        raw[pi] = r
    ex = []
    for d in (0, 1):
        b, n = vec(car + 0x84 + 0x10 * d, 4)
        ex.append(list(struct.unpack(f"<{n}f", p.rd(b, n * 4))) if 0 < n <= 65536 else [])
    sb, sn = vec(graph + 0x90, 4)
    static = list(struct.unpack(f"<{sn}f", p.rd(sb, sn * 4))) if 0 < sn <= 65536 else []
    tick1 = p.u(sim + 0x17A0)
    keys_of = defaultdict(list)
    for key, pi in enumerate(keymap):
        if pi >= 0:
            keys_of[pi].append(key)
    pools, nonfinite = [], 0
    for pi, r in raw.items():
        pf = dict(pool_idx=pi, keys=keys_of[pi], vtable_ok=(r["vt"] == 0xD26B3C),
                  extra_is_cartraffic=[r["w"][0] == car + 0x84, r["w"][1] == car + 0x94])
        for end in (0, 1):
            n, b = r[f"s{end}"]
            g, rhs, q = [], [], []
            for li in range(n):
                qi, gv, rv = struct.unpack_from("<iff", b, li * 16 + 4)
                g.append(_fl(gv)); rhs.append(_fl(rv)); q.append(qi)
            nonfinite += sum(1 for v in g + rhs if v is None)
            n2, b2 = r[f"d{end}"]
            free = [struct.unpack_from("<i", b2, li * 20)[0] for li in range(n2)]
            pf[f"end{end}"] = dict(n=n, g=g, rhs=rhs, queue_idx=q, free=free,
                                   sinks=[li for li, c in enumerate(free) if c > 0])
        pf["g_equals_rhs"] = sum(1 for e in (0, 1) for a, b in zip(pf[f"end{e}"]["g"], pf[f"end{e}"]["rhs"]) if a == b)
        pools.append(pf)
    return dict(
        tick_before=tick0, tick_after=tick1, n_links=n_links, n_link_dirs=2 * n_links,
        layout="pool slots +0xcc (end 0) / +0xdc (end 1), 16 B {?, queue idx +4, g +8, rhs +0xc}, index = link; dest records "
               "+0xac / +0xbc 20 B, dword0 = free count; extra[d][link] = cartraffic +0x84 (d 0) / +0x94 (d 1) f32 (slot 63 "
               "0x7210b0: mult*len when occupancy > 0.25); static = graph+0x90 f32 per link; null = non-finite",
        n_pools=len(pools), nonfinite_g_rhs=nonfinite, extra_d0=[_fl(v) for v in ex[0]], extra_d1=[_fl(v) for v in ex[1]],
        extra_nonzero=sum(1 for v in ex[0] + ex[1] if v), static_cost=[_fl(v) for v in static], pools=pools)


if __name__ == "__main__":
    main()
