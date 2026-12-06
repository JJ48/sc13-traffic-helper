"""Probe B + pool roles + per-link load (read-only, ONE session).

Hooks, for `seconds`:
  * 0x729ed0 ArriveUnload (DeliverTransaction) and 0x5df580 DoRedirect: every call
    with caller, args, the 200-byte transaction record (sim+0x166c) and the target
    unit's type and position (sim+0x554, 896-byte records), capped.
  * 0xc2c7a0 NextHop, 0xc2c980 SelectTurn, 0x89ee20 DirDecide: call counts keyed by
    (caller, this) to tie each routing pool to the subsystem that queries it.
  * 0x83eda0 (cTransportTraffic per-tick sweep): grabs the traffic object once.
Then removes every hook and only reads memory: the per-link-direction vehicle
lists at cTransportTraffic+0x110 (56-byte records, two 16-byte vectors of
20-byte entries at +0x18/+0x28).

usage: probe_bus_roles.py <pid> <seconds> <out.json>
"""
import json
import struct
import sys
import time

import sc13probe

JS = r"""
var t0 = Date.now(), log = [], counts = {}, traffic = null, sim = null, hooks = [];
function hex(p, n) { try { return Array.from(new Uint8Array(p.readByteArray(n))).map(function (b) { return ('0' + b.toString(16)).slice(-2); }).join(''); } catch (e) { return null; } }
function rtti(p) { try { var vt = p.readPointer(); return vt.sub(4).readPointer().add(0xc).readPointer().add(8).readCString(); } catch (e) { return null; } }
function unitInfo(s, unit) { try { var r = s.add(0x554).readPointer().add(unit * 0x380); return [r.readU32(), r.add(0x28).readFloat(), r.add(0x2c).readFloat(), r.add(0x30).readFloat()]; } catch (e) { return null; } }
function trans(s, idx) { try { return hex(s.add(0x166c).readPointer().add(idx * 0xc8), 0xc8); } catch (e) { return null; } }
function count(kind, ctx, ra) {
  var k = kind + '|' + ra + '|' + ctx.ecx; var c = counts[k];
  if (!c) { c = counts[k] = { n: 0, cls: rtti(ctx.ecx) }; } c.n++;
}
hooks.push(Interceptor.attach(ptr(0x5df580), { onEnter: function (a) {
  sim = this.context.ecx; if (log.length >= 8000) return;
  var ag = a[0].toInt32(), u = a[1].toInt32();
  log.push({ ev: 'redirect', t: Date.now() - t0, caller: this.returnAddress.toString(), agent: ag, unit: u,
             type: a[2].toInt32(), unitInfo: unitInfo(this.context.ecx, u), trans: trans(this.context.ecx, ag) });
} }));
hooks.push(Interceptor.attach(ptr(0x729ed0), { onEnter: function (a) {
  if (log.length >= 8000) return;
  var sp = this.context.esp, args = [];
  for (var i = 1; i <= 4; i++) args.push(sp.add(4 * i).readS32());
  var e = { ev: 'arrive', t: Date.now() - t0, caller: this.returnAddress.toString(), args: args, ecx: this.context.ecx.toString() };
  if (sim) { e.trans1 = trans(sim, args[1]); e.unit2 = unitInfo(sim, args[2]); }
  log.push(e);
} }));
hooks.push(Interceptor.attach(ptr(0xc2c7a0), { onEnter: function () { count('nexthop', this.context, this.returnAddress); } }));
hooks.push(Interceptor.attach(ptr(0xc2c980), { onEnter: function () { count('selectturn', this.context, this.returnAddress); } }));
hooks.push(Interceptor.attach(ptr(0x89ee20), { onEnter: function () { count('dirdecide', this.context, this.returnAddress); } }));
hooks.push(Interceptor.attach(ptr(0x83eda0), { onEnter: function () { if (!traffic) traffic = this.context.ecx; } }));
rpc.exports = {
  result: function () { return { log: log, counts: counts, traffic: traffic ? traffic.toString() : null, sim: sim ? sim.toString() : null }; },
  unhook: function () { hooks.forEach(function (h) { h.detach(); }); Interceptor.flush(); return true; },
  read: function (a, n) { try { return ptr(a).readByteArray(n); } catch (e) { return null; } },
  rtti: function (a) { return rtti(ptr(a)); }
};
"""


def main() -> int:
    pid, secs, out = int(sys.argv[1]), float(sys.argv[2]), sys.argv[3]
    session = sc13probe.attach_verified(pid)
    sc = session.create_script(JS)
    sc.load()
    api = sc.exports_sync
    time.sleep(secs)
    res = api.result()
    api.unhook()  # below: memory reads only

    u32 = lambda b, o: struct.unpack_from("<I", b, o)[0]
    links = []
    if res["traffic"]:
        tr = int(res["traffic"], 16)
        hdr = bytes(api.read(hex(tr), 0x200) or b"")
        b, e = u32(hdr, 0x110), u32(hdr, 0x114)
        n = (e - b) // 56 if b and e >= b else 0
        raw = bytes(api.read(hex(b), n * 56) or b"") if n else b""
        for i in range(len(raw) // 56):
            row = []
            for half in (0x18, 0x28):
                vb, ve = u32(raw, i * 56 + half), u32(raw, i * 56 + half + 4)
                row.append((ve - vb) // 20 if vb and ve >= vb else -1)
            links.append(row)
        res["traffic_hdr"] = hdr.hex()
        res["traffic_rtti"] = api.rtti(hex(tr))
    res["per_link_vehicles"] = links
    sc.unload()
    session.detach()
    json.dump(res, open(out, "w"), indent=0)
    print(f"events={len(res['log'])} count-keys={len(res['counts'])} link-records={len(links)} "
          f"vehicles-on-links={sum(max(0, a) + max(0, b) for a, b in links)} -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
