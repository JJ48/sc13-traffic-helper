"""Read-only: per-car metres per GAME minute while traversing long links (no selection bias:
every car on the link is tracked across many fast polls). usage: rpm_traverse.py <pid> <car> <seconds> <link,link,...>"""
import ctypes, sys, struct, time

_k32 = ctypes.WinDLL("kernel32", use_last_error=True)


class P:
    """Minimal ReadProcessMemory reader (PROCESS_VM_READ | PROCESS_QUERY_INFORMATION only)."""

    def __init__(self, pid):
        self.h = _k32.OpenProcess(0x0010 | 0x0400, False, pid)

    def rd(self, a, n):
        b = ctypes.create_string_buffer(n)
        r = ctypes.c_size_t()
        if not _k32.ReadProcessMemory(self.h, ctypes.c_void_p(a), b, n, ctypes.byref(r)):
            raise OSError(hex(a))
        return b.raw

    def u(self, a):
        return struct.unpack("<I", self.rd(a, 4))[0]


pid, car, secs = int(sys.argv[1]), int(sys.argv[2], 16), float(sys.argv[3])
links = [int(x) for x in sys.argv[4].split(",")]
p = P(pid); sim = p.u(car + 0x44); recb = p.u(car + 0x110); graph = p.u(car + 0xa4)
n_links = (p.u(graph + 0x94) - p.u(graph + 0x90)) // 4
lens = struct.unpack(f"<{n_links}f", p.rd(p.u(graph + 0x90), n_links * 4))
B = p.u(car + 0x1d4); nb = p.u(car + 0x1d8)
def agent(key):
    n = p.u(B + (key % nb) * 4)
    while n:
        if p.u(n) == key: return n + 4
        n = p.u(n + 0x1dc)
obs = {}  # (link,dir,idx) -> [(tick, pos, speed)]
t0 = p.u(sim + 0x17a0); w0 = time.time(); polls = 0
while time.time() - w0 < secs:
    tk = p.u(sim + 0x17a0)
    for li in links:
        for d in (0, 1):
            vb, ve = struct.unpack("<II", p.rd(recb + li * 56 + 0x18 + d * 16, 8)); c = (ve - vb) // 20
            if not 0 < c < 4096: continue
            data = p.rd(vb, c * 20)
            for k in range(c):
                pos, _, _, _, idx = struct.unpack_from("<ffffi", data, k * 20)
                obs.setdefault((li, d, idx), []).append((tk, pos))
    polls += 1
t1 = p.u(sim + 0x17a0); w1 = time.time()
rates = []
for (li, d, idx), o in obs.items():
    (ta, pa), (tb, pb) = o[0], o[-1]
    if tb - ta >= 2 and abs(pb - pa) * lens[li] > 0.25 * lens[li]:
        rates.append(abs(pb - pa) * lens[li] / (tb - ta))
rates.sort()
q = lambda f: round(rates[int(f * (len(rates) - 1))], 1) if rates else None
print(f"polls {polls} ({polls / (w1 - w0):.0f}/s), game min/s {(t1 - t0) / (w1 - w0):.2f}, cars tracked {len(obs)}, "
      f"moving cars measured {len(rates)}; metres per GAME minute p25/p50/p75/p90: {q(.25)}/{q(.5)}/{q(.75)}/{q(.9)}")
