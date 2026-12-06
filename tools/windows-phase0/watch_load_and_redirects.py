"""Read-only watcher: catches cZoningGame_ParcelIndexInit (0x860840, runs on city load) and
censuses DoRedirect (0x5df580) call sites per 10 s window. usage: <pid> <seconds> <out.json>"""
import frida
import sc13probe, time, json, sys
js = r"""
function rtti(p) { try { var vt = p.readPointer(); return vt.sub(4).readPointer().add(0xc).readPointer().add(8).readCString(); } catch (e) { return '?'; } }
var st = { parcel: [], windows: [], cur: {} , t0: Date.now() };
Interceptor.attach(ptr(0x860840), {
  onEnter: function (a) {
    var sp = this.context.esp, f = [];
    for (var i = 1; i <= 6; i++) f.push([sp.add(4 * i).readU32(), sp.add(4 * i).readFloat()]);
    this.t = this.context.ecx;
    this.rec = { tMs: Date.now() - st.t0, caller: this.returnAddress.toString(), thisClass: rtti(this.t), stackArgs: f };
  },
  onLeave: function () {
    var o = [];
    for (var i = 0; i < 0x60; i += 4) o.push([i, this.t.add(i).readU32(), this.t.add(i).readFloat()]);
    this.rec.thisAfter = o; if (st.parcel.length < 50) st.parcel.push(this.rec);
  }
});
Interceptor.attach(ptr(0x5df580), { onEnter: function (a) {
  var k = this.returnAddress.toString() + '|' + a[2].toInt32(); st.cur[k] = (st.cur[k] || 0) + 1; } });
setInterval(function () { st.windows.push({ tMs: Date.now() - st.t0, sites: st.cur }); st.cur = {}; }, 10000);
rpc.exports = { get: function () { return st; } };
"""
s = sc13probe.attach_verified(int(sys.argv[1])); sc = s.create_script(js); sc.load()
end = time.time() + float(sys.argv[2])
while time.time() < end:
    time.sleep(5)
    st = sc.exports_sync.get(); json.dump(st, open(sys.argv[3], "w"))
sc.unload(); s.detach(); print("parcel calls:", len(st["parcel"]), "windows:", len(st["windows"]))
