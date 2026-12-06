import frida
import sc13probe, sys, time, json
pid = int(sys.argv[1]); secs = float(sys.argv[2])
js = r"""
var st = { proc: 0, budgets: {}, emptied: 0, qBefore: [], qAfter: [], pops: [], props: [], ticks: 0, procPerTickHist: {}, thisPtrs: {} };
var inProc = {}; var procThisTick = 0;
function qsize(t) { var b = t.add(0x58).readPointer(), e = t.add(0x5c).readPointer(); return e.sub(b).toInt32() >> 2; }
Interceptor.attach(ptr(0xc2c370), {
  onEnter: function (a) {
    var t = this.context.ecx; this.t = t; var budget = a[0].toInt32();
    st.proc++; procThisTick++; st.budgets[budget] = (st.budgets[budget] || 0) + 1;
    st.thisPtrs[t.toString()] = (st.thisPtrs[t.toString()] || 0) + 1;
    this.q0 = qsize(t); inProc[this.threadId] = { pops: 0, props: 0 };
  },
  onLeave: function () {
    var q1 = qsize(this.t), c = inProc[this.threadId]; delete inProc[this.threadId];
    if (q1 === 0) st.emptied++;
    if (st.qBefore.length < 4000) { st.qBefore.push(this.q0); st.qAfter.push(q1); st.pops.push(c.pops); st.props.push(c.props); }
  }
});
Interceptor.attach(ptr(0x562110), { onEnter: function () { var c = inProc[this.threadId]; if (c) c.pops++; } });
Interceptor.attach(ptr(0xc2c440), { onEnter: function () { var c = inProc[this.threadId]; if (c) c.props++; } });
Interceptor.attach(ptr(0x7620a0), { onEnter: function () { st.ticks++; st.procPerTickHist[procThisTick] = (st.procPerTickHist[procThisTick] || 0) + 1; procThisTick = 0; } });
rpc.exports = { get: function () { return st; } };
"""
s = sc13probe.attach_verified(pid); sc = s.create_script(js); sc.load(); time.sleep(secs)
st = sc.exports_sync.get(); sc.unload(); s.detach()
import statistics as S
def q(v):
    v = sorted(v); return {"n": len(v), "min": v[0], "p50": v[len(v)//2], "p90": v[int(len(v)*.9)], "max": v[-1], "mean": round(S.mean(v), 1)} if v else {}
print("processor calls", st["proc"], "in", secs, "s; ticks (DtUpdate)", st["ticks"])
print("budgets", st["budgets"]); print("distinct pools", len(st["thisPtrs"]), sorted(st["thisPtrs"].values(), reverse=True)[:12])
print("queue emptied on exit", st["emptied"], "of", st["proc"])
print("queue before", q(st["qBefore"])); print("queue after ", q(st["qAfter"]))
print("pops/call   ", q(st["pops"])); print("Propagate/call", q(st["props"]))
print("processor calls per tick hist", dict(sorted(((int(k), v) for k, v in st["procPerTickHist"].items()))[:20]))
