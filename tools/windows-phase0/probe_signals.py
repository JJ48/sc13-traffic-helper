"""Read-only: watch cTransportSignal_DtUpdate (0x7518a0) and summarize signal timing records."""
import frida
import sc13probe, sys, time, json, collections, struct
pid = int(sys.argv[1]); secs = float(sys.argv[2])
js = r"""
var st = { calls: 0, dts: {}, nsig: {}, switchesHonored: 0, switchesDefault: 0, snaps: [], phaseChanges: [] };
var last = {};
function recs(t) {
  var b = t.add(0x10).readPointer(), n = t.add(0x14).readPointer().sub(b).toInt32() >> 2;
  var base = t.add(0xc).readPointer().add(0x14).readPointer(), out = [];
  for (var i = 0; i < n; i++) {
    var id = b.add(i * 4).readS32(), r = base.add(id * 0x5c);
    out.push([id, r.readFloat(), r.add(0x58).readFloat(), r.add(0x30).readS32(), r.add(4).readS32(), r.add(8).readS32()]);
  }
  return out;
}
Interceptor.attach(ptr(0x7518a0), {
  onEnter: function (a) {
    var t = this.context.ecx; this.t = t; st.calls++;
    var dt = a[0].readFloat ? 0 : 0;
    var bits = this.context.esp.add(4).readFloat(); st.dts[bits.toFixed(6)] = (st.dts[bits.toFixed(6)] || 0) + 1;
    this.h0 = t.add(0x74).readU32(); this.d0 = t.add(0x78).readU32();
    this.before = recs(t); st.nsig[this.before.length] = (st.nsig[this.before.length] || 0) + 1;
  },
  onLeave: function () {
    var t = this.t;
    st.switchesHonored += t.add(0x74).readU32() - this.h0; st.switchesDefault += t.add(0x78).readU32() - this.d0;
    var after = recs(t);
    for (var i = 0; i < after.length && i < this.before.length; i++) {
      var b = this.before[i], c = after[i];
      if ((b[1] !== c[1] || c[2] < b[2] || b[4] !== c[4] || b[5] !== c[5]) && st.phaseChanges.length < 3000)
        st.phaseChanges.push({ id: b[0], before: b, after: c });
    }
    if (st.snaps.length < 3) st.snaps.push(after.slice(0, 40));
  }
});
rpc.exports = { get: function () { return st; } };
"""
s = sc13probe.attach_verified(pid); sc = s.create_script(js); sc.load(); time.sleep(secs)
st = sc.exports_sync.get(); sc.unload(); s.detach()
json.dump(st, open(sys.argv[3], "w"))
print("calls", st["calls"], "signals per call", st["nsig"], "dt values", dict(list(st["dts"].items())[:8]))
print("phase switches: honored", st["switchesHonored"], "default", st["switchesDefault"])
pc = st["phaseChanges"]; print("record changes captured", len(pc))
durs = collections.Counter(round(p["before"][1], 3) for p in pc); print("durations at switch", durs.most_common(10))
over = [p["before"][2] - p["before"][1] for p in pc]; print("timer-duration at switch min/max", (min(over), max(over)) if over else None)
newd = collections.Counter(round(p["after"][1], 3) for p in pc); print("new durations", newd.most_common(10))
print("timer after switch", collections.Counter(round(p["after"][2], 4) for p in pc).most_common(6))
print("examples", json.dumps(pc[:6]))
