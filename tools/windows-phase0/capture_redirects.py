"""Read-only: log every DoRedirect (0x5df580) with caller, args and the agent/unit records.
usage: <pid> <seconds> <out.json>"""
import frida
import sc13probe, time, json, sys
js = r"""
var t0 = Date.now(), log = [];
function hex(p, n) { try { return Array.from(new Uint8Array(p.readByteArray(n))).map(function (b) { return ('0' + b.toString(16)).slice(-2); }).join(''); } catch (e) { return null; } }
Interceptor.attach(ptr(0x5df580), { onEnter: function (a) {
  if (log.length >= 5000) return;
  var sim = this.context.ecx, agent = a[0].toInt32(), unit = a[1].toInt32();
  log.push({ tMs: Date.now() - t0, caller: this.returnAddress.toString(), agent: agent, unit: unit, type: a[2].toInt32(),
    agentRec: hex(sim.add(0x166c).readPointer().add(agent * 0xc8), 0xc8),
    unitRec: hex(sim.add(0x554).readPointer().add(unit * 0x380), 0x40) });
} });
rpc.exports = { get: function () { return log; } };
"""
s = sc13probe.attach_verified(int(sys.argv[1])); sc = s.create_script(js); sc.load()
end = time.time() + float(sys.argv[2])
while time.time() < end:
    time.sleep(5); json.dump(sc.exports_sync.get(), open(sys.argv[3], "w"))
sc.unload(); s.detach(); print("redirects logged:", len(json.load(open(sys.argv[3]))))
