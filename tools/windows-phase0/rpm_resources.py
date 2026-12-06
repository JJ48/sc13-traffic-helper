r"""Read-only (ReadProcessMemory only, no Frida, no writes) snapshot of the GlassBox resource tables (§33).

  content DB [sim+0x10]: +0x90 vector of 8-byte {mID, i32 idx} (sorted by mID), +0xa4 20-byte records
  city resource map sim+0x478: entries vector of 12-byte {i16 res, u16 next, i32 amount, i32 capacity},
                               u16 buckets at +0x80 (hash = res % n), find = 0x58ec70
  car trip cargo: transaction [sim+0x166c] + idx*200, cargo map at trans+0x1c (same map type)
  mID = FNV-1 32-bit of the lower-cased internal name. Wealth-tier families are "<noun>w1..3".

usage: rpm_resources.py <pid> <cartraffic hex> <out.json>
Output is numbers plus cracked resource names only (no paths, names or account data).
"""
import ctypes
import json
import struct
import sys
from collections import Counter

k32 = ctypes.WinDLL("kernel32", use_last_error=True)
CARTRAFFIC = 0x54ABDF8C
# Names cracked by FNV-1 dictionary search against the 10.3.6.0 Riverbend resource table (§33).
KNOWN = ("simoleons totaljobs workersneeded totalresidential totalworkers totalresidents totalshoppers shoppersneeded "
         "totalstudents universitystudents totalkids totalsims patientsneeded homelesstotal homelessdead homeless "
         "powerneeded waterneeded wateravailable garbagecapacity recyclingcapacity power water sewage garbage freight "
         "people population residents jobs student kid sick wealth abandoned vacant goingtowork openshoppers").split()
TIER_NOUNS = ("jobs simworker simshopper residentworker resident commuter home worker shop work tourist shopper sick "
              "sim shoppersneeded workersneeded leavingshoppers leavingworkers workersleaving residentshopper "
              "totalresidentshoppers totalresidentworkers travelerstouristswealth").split()


def fnv1(name):
    h = 0x811C9DC5
    for c in name.lower().encode():
        h = ((h * 0x01000193) & 0xFFFFFFFF) ^ c
    return h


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


def main():
    pid, car, out_path = int(sys.argv[1]), int(sys.argv[2], 16), sys.argv[3]
    p = Proc(pid)
    sim = p.u(car + 0x44)
    db = p.u(sim + 0x10)
    tick = p.u(sim + 0x17a0)
    b, e = p.u(db + 0x90), p.u(db + 0x94)
    table = dict(struct.unpack_from("<Ii", p.rd(b, e - b), i) for i in range(0, e - b, 8))

    def rmap(base):
        eb, ee = p.u(base), p.u(base + 4)
        n = (ee - eb) // 12 if ee >= eb else 0
        if not 0 < n < 100000:
            return []
        raw = p.rd(eb, n * 12)
        return [struct.unpack_from("<hHii", raw, i * 12) for i in range(n)]

    city = {r: (amt, cap) for r, _n, amt, cap in rmap(sim + 0x478)}
    names = {n: table[fnv1(n)] for n in KNOWN if fnv1(n) in table}
    for noun in TIER_NOUNS:
        for t in "123":
            if fnv1(f"{noun}w{t}") in table:
                names[f"{noun}w{t}"] = table[fnv1(f"{noun}w{t}")]
    # car cargo (amount > 0) by resource
    nb, buckets = p.u(car + 0x1d8), p.u(car + 0x1d4)
    tb = p.u(sim + 0x166c)
    keys = []
    for bi in range(nb):
        nd, g = p.u(buckets + bi * 4), 0
        while nd and g < 64:
            keys.append(p.u(nd))
            nd, g = p.u(nd + 0x1dc), g + 1
    cargo = Counter()
    for k in keys:
        if p.u(tb + k * 200 + 4) != CARTRAFFIC:
            continue
        for r, _n, amt, _c in rmap(tb + k * 200 + 0x1c):
            if amt:
                cargo[r] += 1
    idx_name = {i: n for n, i in names.items()}
    out = dict(
        note="Read-only RPM; resource idx is per city load (resolve by mID = FNV-1 of the name at runtime)",
        tick=tick, n_resources=len(table), city_map_entries=len(city), car_trips=len(keys),
        named={n: dict(idx=i, mid=f"{fnv1(n):#010x}", city=list(city[i]) if i in city else None,
                       cargo_trips=cargo.get(i, 0)) for n, i in sorted(names.items())},
        cargo_top=[[r, f"{next((m for m, i in table.items() if i == r), 0):#010x}", idx_name.get(r), c]
                   for r, c in cargo.most_common(20)],
    )
    with open(out_path, "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"tick {tick}: {len(table)} resources, {len(city)} city-map entries, {len(names)} named, {len(keys)} car trips -> {out_path}")


if __name__ == "__main__":
    main()
