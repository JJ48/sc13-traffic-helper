import frida
import sc13probe, sys
pid = int(sys.argv[1]); start = int(sys.argv[2], 16); end = int(sys.argv[3], 16)
js = """
rpc.exports = { dis: function (a, e) {
  var out = [], p = ptr(a), end = ptr(e);
  while (p.compare(end) < 0) { var i = Instruction.parse(p); out.push(p.toString() + '  ' + i.toString()); p = i.next; }
  return out; } };
"""
s = sc13probe.attach_verified(pid); sc = s.create_script(js); sc.load()
for l in sc.exports_sync.dis(hex(start), hex(end)): print(l)
sc.unload(); s.detach()
