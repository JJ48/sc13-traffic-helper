"""Read-only: log DoRedirect (0x5df580) and cTransportVehicle ArriveUnload (0x729ed0) together.
usage: <pid> <seconds> <out.json>"""
import frida
import sc13probe, time, json, sys
js = r"""
var t0 = Date.now(), log = [];
function pos(sim, unit) { try { var r = sim.add(0x554).readPointer().add(unit * 0x380);
  return [r.readU32(), r.add(0x28).readFloat(), r.add(0x2c).readFloat()]; } catch (e) { return null; } }
var simPtr = null;
Interceptor.attach(ptr(0x5df580), { onEnter: function (a) {
  if (log.length >= 20000) return; simPtr = this.context.ecx;
  log.push({ ev: 'redirect', tMs: Date.now() - t0, caller: this.returnAddress.toString(), agent: a[0].toInt32(),
    unit: a[1].toInt32(), type: a[2].toInt32(), unitInfo: pos(this.context.ecx, a[1].toInt32()) });
} });
Interceptor.attach(ptr(0x729ed0), { onEnter: function (a) {
  if (log.length >= 20000) return;
  var sp = this.context.esp, s = [];
  for (var i = 1; i <= 4; i++) s.push(sp.add(4 * i).readS32());
  log.push({ ev: 'arriveUnload', tMs: Date.now() - t0, caller: this.returnAddress.toString(), ecx: this.context.ecx.toString(), args: s });
} });
rpc.exports = { get: function () { return log; } };
"""
s = sc13probe.attach_verified(int(sys.argv[1])); sc = s.create_script(js); sc.load()
end = time.time() + float(sys.argv[2])
while time.time() < end:
    time.sleep(3); json.dump(sc.exports_sync.get(), open(sys.argv[3], "w"))
sc.unload(); s.detach(); print("events:", len(json.load(open(sys.argv[3]))))
