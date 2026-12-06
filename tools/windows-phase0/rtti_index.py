"""Read-only: dump SimCity.exe's decrypted image from memory and index MSVC RTTI classes -> vtables.
usage: rtti_index.py <pid> <image_dump.bin> <out.json>"""
import frida
import sc13probe, sys, struct, re, json, os
pid, dump, out = int(sys.argv[1]), sys.argv[2], sys.argv[3]
if not os.path.exists(dump):
    js = """rpc.exports = {
      info: function () { var m = Process.getModuleByName('SimCity.exe'); return [m.base.toString(), m.size]; },
      read: function (a, n) { try { return ptr(a).readByteArray(n); } catch (e) { return null; } } };"""
    s = sc13probe.attach_verified(pid); sc = s.create_script(js); sc.load()
    base, size = sc.exports_sync.info(); base = int(base, 16)
    buf = bytearray()
    for a in range(base, base + size, 0x1000):
        b = sc.exports_sync.read(hex(a), 0x1000)
        buf += bytes(b) if b else b"\0" * 0x1000
    sc.unload(); s.detach(); open(dump, "wb").write(buf)
img = open(dump, "rb").read(); BASE = 0x400000
u32 = lambda o: struct.unpack_from("<I", img, o)[0]
idx = {}
for m in re.finditer(rb"\.\?A[VU][^\x00]{1,200}?@@\x00", img):
    td = BASE + m.start() - 8
    idx.setdefault(td, m.group()[:-1].decode("latin1"))
# map dword value -> offsets for COL / vtable search
from collections import defaultdict
pos = defaultdict(list)
tds = set(idx)
for o in range(0, len(img) - 4, 4):
    v = u32(o)
    if v in tds: pos[v].append(o)
classes = {}
cols = {}
for td, name in idx.items():
    for o in pos.get(td, []):
        c = o - 12
        if c >= 0 and u32(c) == 0:
            cols[BASE + c] = (name, u32(c + 4))
colset = set(cols)
vt = defaultdict(list)
for o in range(0, len(img) - 4, 4):
    v = u32(o)
    if v in colset:
        name, off = cols[v]
        vtab = BASE + o + 4
        ents = []
        for k in range(0, 400):
            f = u32(o + 4 + 4 * k)
            if not (0x401000 <= f < 0xced200): break
            ents.append(hex(f))
        vt[name].append({"vtable": hex(vtab), "thisOffset": off, "entries": ents})
json.dump({"types": len(idx), "classes": vt}, open(out, "w"), indent=0)
print("RTTI type names:", len(idx), "classes with vtables:", len(vt))
