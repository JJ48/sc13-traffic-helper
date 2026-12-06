"""Read-only, count-only (ONE session): do the signal controller 0x6c65b0 and
cTransportVehicle::DtUpdate 0x83e5a0 run on the same OS thread?

Records per-function call counts by thread id, plus the call order of the first
events (to see where the controller runs relative to the vehicle ticks).

usage: probe_signal_thread.py <pid> <seconds> <out.json>
"""
import json
import sys
import time

import sc13probe

JS = r"""
var counts = {}, seq = [], hooks = [];
function hit(name, ecx) {
  var tid = Process.getCurrentThreadId(), k = name + '|' + tid;
  counts[k] = (counts[k] || 0) + 1;
  if (seq.length < 300) seq.push([name, tid, ecx.toString()]);
}
hooks.push(Interceptor.attach(ptr(0x83e5a0), { onEnter: function () { hit('DtUpdate', this.context.ecx); } }));
hooks.push(Interceptor.attach(ptr(0x6c65b0), { onEnter: function () { hit('SignalCtl', this.context.ecx); } }));
rpc.exports = {
  result: function () { return { counts: counts, seq: seq }; },
  unhook: function () { hooks.forEach(function (h) { h.detach(); }); Interceptor.flush(); return true; }
};
"""


def main() -> int:
    pid, secs, out = int(sys.argv[1]), float(sys.argv[2]), sys.argv[3]
    session = sc13probe.attach_verified(pid)
    sc = session.create_script(JS)
    sc.load()
    try:
        time.sleep(secs)
        res = sc.exports_sync.result()
    finally:
        sc.exports_sync.unhook()
        sc.unload()
        session.detach()
    json.dump(res, open(out, "w"), indent=1)
    print("calls by function|thread:", res["counts"])
    order = []
    for name, tid, ecx in res["seq"][:60]:
        tag = "C" if name == "SignalCtl" else "d"
        if not order or order[-1][0] != tag:
            order.append([tag, 1])
        else:
            order[-1][1] += 1
    print("call order (first 60; d = DtUpdate, C = signal controller):",
          " ".join(f"{t}x{n}" for t, n in order))
    return 0


if __name__ == "__main__":
    sys.exit(main())
