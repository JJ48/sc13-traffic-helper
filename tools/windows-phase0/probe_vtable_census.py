"""Read-only call census over the virtual functions of chosen classes (one session).

Counts calls per vtable slot for `seconds`, with the first caller and a sample
`this`, to find which methods run during simulation. Functions shared by more
than `--max-shared` classes (generic stubs) and functions too short to hook
safely are skipped.

usage: probe_vtable_census.py <pid> <seconds> <out.json> <ClassName> [<ClassName> ...]
       (class names as in out/rtti-index-10.3.6.0.json, e.g. cTransportTraffic@SC)
"""
import argparse
import json
import pathlib
import time
from collections import Counter

import sc13probe

JS = r"""
var stats = {};
rpc.exports = {
  hook: function (list) {
    var ok = 0, failed = [];
    list.forEach(function (f) {
      try {
        var b = ptr(f.addr).readByteArray(8), u = new Uint8Array(b);
        // Refuse functions whose first instruction is a return (stubs too short to patch).
        if (u[0] === 0xc3 || u[0] === 0xc2) { failed.push([f.addr, 'ret stub']); return; }
        stats[f.addr] = { calls: 0, caller: null, thisPtr: null };
        Interceptor.attach(ptr(f.addr), { onEnter: function () {
          var s = stats[f.addr]; s.calls++;
          if (s.caller === null) { s.caller = this.returnAddress.toString(); s.thisPtr = this.context.ecx.toString(); }
        } });
        ok++;
      } catch (e) { failed.push([f.addr, String(e)]); }
    });
    return { ok: ok, failed: failed };
  },
  stats: function () { return stats; }
};
"""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pid", type=int)
    ap.add_argument("seconds", type=float)
    ap.add_argument("out")
    ap.add_argument("classes", nargs="+")
    ap.add_argument("--max-shared", type=int, default=3)
    a = ap.parse_args()

    idx = json.load(open(pathlib.Path(__file__).parent / "out" / "rtti-index-10.3.6.0.json"))["classes"]
    owners = Counter()
    for vts in idx.values():
        for v in vts:
            for e in set(v["entries"]):
                owners[e] += 1
    targets, seen = [], set()
    for cls in a.classes:
        key = next((k for k in idx if k.endswith(cls + "@@")), None)
        if not key:
            raise SystemExit(f"class {cls} not in RTTI index")
        for v in idx[key]:
            if v["thisOffset"] != 0:
                continue
            for slot, e in enumerate(v["entries"]):
                if e in seen or owners[e] > a.max_shared:
                    continue
                seen.add(e)
                targets.append({"addr": e, "cls": cls, "slot": slot})

    session = sc13probe.attach_verified(a.pid)
    sc = session.create_script(JS)
    sc.load()
    res = sc.exports_sync.hook(targets)
    time.sleep(a.seconds)
    stats = sc.exports_sync.stats()
    sc.unload()  # removes all hooks in this single script
    session.detach()

    rows = []
    for t in targets:
        s = stats.get(t["addr"])
        if s:
            rows.append({**t, "calls": s["calls"], "per_s": round(s["calls"] / a.seconds, 1),
                         "caller": s["caller"], "this": s["thisPtr"]})
    rows.sort(key=lambda r: -r["calls"])
    json.dump({"hooked": res["ok"], "skipped": res["failed"], "rows": rows}, open(a.out, "w"), indent=1)
    print(f"hooked {res['ok']} functions, skipped {len(res['failed'])}")
    for r in rows:
        if r["calls"]:
            print(f"{r['cls']:24} slot {r['slot']:3} {r['addr']:>10} {r['per_s']:>10}/s  caller {r['caller']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
