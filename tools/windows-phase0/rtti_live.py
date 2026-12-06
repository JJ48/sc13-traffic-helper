"""Read-only: name the C++ classes behind objects passed to our hooks, using MSVC RTTI."""
import frida
import sc13probe, sys, time, json
pid = int(sys.argv[1]); secs = float(sys.argv[2])
js = r"""
function rtti(p) {
  try {
    var vt = p.readPointer(); var col = vt.sub(4).readPointer(); var td = col.add(0xc).readPointer();
    return td.add(8).readCString() + ' vt=' + vt;
  } catch (e) { return 'n/a'; }
}
var seen = {};
var hooks = {
  'Pipe_DtUpdate': [0x7620a0, ['this']], 'Signal_DtUpdate': [0x7518a0, ['this', 'this+0x44', 'this+0xc']],
  'LazySync': [0x83e5a0, ['this']], 'Propagate': [0xc2c440, ['this', 'this+4']], 'SelectTurn': [0xc2c980, ['this']],
  'DirDecide': [0x89ee20, ['this']], 'EnterEdge': [0x7616d0, ['this']], 'ArriveUnload': [0x729ed0, ['this']],
  'QueueProc': [0xc2c370, ['this']], 'NextHop': [0xc2c7a0, ['this']], 'PhaseFallback': [0xc27a70, []]
};
Object.keys(hooks).forEach(function (name) {
  var h = hooks[name];
  Interceptor.attach(ptr(h[0]), { onEnter: function () {
    if (seen[name]) return; var c = this.context.ecx; var o = {};
    h[1].forEach(function (f) {
      var p = f === 'this' ? c : c.add(parseInt(f.split('+')[1])).readPointer();
      o[f] = rtti(p);
    });
    o.caller = this.returnAddress.toString(); seen[name] = o;
  } });
});
rpc.exports = { get: function () { return seen; } };
"""
s = sc13probe.attach_verified(pid); sc = s.create_script(js); sc.load(); time.sleep(secs)
print(json.dumps(sc.exports_sync.get(), indent=1)); sc.unload(); s.detach()
