'use strict';

/**
 * Phase 1 Read-Only Transport & Zoning Frida Probe for SimCity (2013) Windows Retail.
 *
 * Baseline binary (OpenSCP RE docs):
 *   SHA-256: 2b0aff527baa3aa536aca6c68332c208d1dbd904695f0f985d17d56b128d48ab
 *   Preferred ImageBase: 0x00400000
 *
 * STRICTLY READ-ONLY:
 *   - Never writes to game memory.
 *   - Never alters return values or registers.
 *   - Bounds sample arrays to prevent heap blowup or sim stalls.
 */

const PREFERRED_BASE = 0x00400000;

// Verified retail VAs from OpenSCP docs/overview/glass-box/transport.md & half-coast-region-authoring.md
const TARGETS = [
  { name: 'cTransportVehicle_LazySync', va: 0x0083b530, group: 'topology',   confidence: '3-star' },
  { name: 'cTransportPipe_DtUpdate',    va: 0x0075fdc0, group: 'pipe',       confidence: '2-star' },
  { name: 'cTransportSignal_DtUpdate',  va: 0x0074f6c0, group: 'signal',     confidence: '2-star' },
  { name: 'cPathPool_Propagate',        va: 0x00c25ed0, group: 'pathpool',   confidence: '2-star' },
  { name: 'cPathPool_SelectTurn',       va: 0x00c26410, group: 'pathpool',   confidence: '2-star' },
  { name: 'cVehiclePathPool_DirDecide', va: 0x00896240, group: 'pathpool',   confidence: '2-star' },
  { name: 'cTransportPipe_EnterEdge',   va: 0x0075f3f0, group: 'lifecycle',  confidence: '3-star' },
  { name: 'cTransportPipe_LeaveEdge',   va: 0x0075cc60, group: 'lifecycle',  confidence: '3-star' },
  { name: 'cVehicle_ArriveUnload',      va: 0x00727ca0, group: 'lifecycle',  confidence: '2-star' },
  { name: 'cZoningGame_ParcelIndexInit',va: 0x0085b040, group: 'zoning_4km', confidence: '3-star' }
];

let config = {
  mode: 'counts', // 'verify' | 'counts' | 'sample'
  maxSamplesPerHook: 150,
  sampleEvery: 1, // in 'sample' mode, record only every Nth call per hook
  groups: null, // null = all groups
  targets: null // optional per-build verified target table
};

// Hooks whose return value is the routing decision we want to replay.
const RETVAL_HOOKS = new Set(['cPathPool_SelectTurn', 'cVehiclePathPool_DirDecide', 'cPathPool_Propagate']);

const stats = {};
const samples = {};
const attached = [];

function readPrologueHex(addr, len) {
  try {
    const buf = addr.readByteArray(len);
    if (!buf) return null;
    const u8 = new Uint8Array(buf);
    return Array.from(u8).map(b => b.toString(16).padStart(2, '0')).join(' ');
  } catch (_) {
    return null;
  }
}

function safeReadU32(ptrVal) {
  try {
    if (ptrVal.isNull()) return null;
    return ptrVal.readU32();
  } catch (_) {
    return null;
  }
}

const MAX_TURN_ITEMS = 32;

// Read-only snapshot of everything cPathPool_SelectTurn's fast path depends on.
function readTurnInputs(pool, args) {
  try {
    const index = args[0].toInt32();
    const xBits = args[1].toUInt32();
    const maskPtr = args[2];
    const table = pool.add(0x20).readPointer();
    const entry = table.add(index * 20);
    const count = entry.readS32();
    const begin = entry.add(4).readPointer();
    const end = entry.add(8).readPointer();
    const n = Math.max(0, end.sub(begin).toInt32() >> 3);
    const keys = [];
    const aux = [];
    const mask = [];
    const take = Math.min(n, MAX_TURN_ITEMS);
    for (let i = 0; i < take; i++) {
      keys.push(begin.add(i * 8).readFloat());
      aux.push(begin.add(i * 8 + 4).readU32());
      if (!maskPtr.isNull()) mask.push(maskPtr.add(i * 4).readS32());
    }
    let fallback = null;
    // The fallback also runs when every table item is masked out, so read its inputs whenever a mask exists.
    if (count <= 0 || !maskPtr.isNull()) {
      // Fallback inputs (0xc2cb11..0xc2cbfb): per-index weights, two 28-byte
      // link records -> 16-byte value slots, scale at +0x80, jitter weight at +0x74.
      const link = pool.add(4).readPointer().add(0x7c).readPointer().add(index * 28);
      const slot0 = link.readS32();
      const slot1 = link.add(4).readS32();
      const values = pool.add(0x10).readPointer();
      fallback = {
        w0: pool.add(0xc).readPointer().readPointer().add(index * 4).readFloat(),
        w1: pool.add(0x8).readPointer().readPointer().add(index * 4).readFloat(),
        s80: pool.add(0x80).readFloat(),
        s74: pool.add(0x74).readFloat(),
        slot0: slot0,
        slot1: slot1,
        v0: values.add(slot0 * 16 + 8).readFloat(),
        v1: values.add(slot1 * 16 + 8).readFloat()
      };
    }
    return {
      index: index,
      fallback: fallback,
      x: args[1].isNull() ? 0 : new Float32Array(new Uint32Array([xBits]).buffer)[0],
      xBits: xBits,
      hasMask: !maskPtr.isNull(),
      entryCount: count,
      items: n,
      keys: keys,
      aux: aux,
      mask: mask
    };
  } catch (e) {
    return { readError: String(e) };
  }
}

function installHooks(userConfig) {
  if (userConfig) {
    config = Object.assign(config, userConfig);
  }

  const mod = Process.getModuleByName('SimCity.exe');
  if (!mod) {
    throw new Error('SimCity.exe module not found in process');
  }

  const meta = {
    moduleName: mod.name,
    base: mod.base.toString(),
    size: mod.size,
    pid: Process.id,
    arch: Process.arch,
    mode: config.mode,
    startedAtMs: Date.now(),
    prologues: {}
  };

  const activeTargets = Array.isArray(config.targets) && config.targets.length > 0
    ? config.targets
    : TARGETS;

  for (const t of activeTargets) {
    if (config.groups && !config.groups.includes(t.group)) {
      continue;
    }
    const rva = t.va - PREFERRED_BASE;
    const addr = mod.base.add(rva);
    const preBytes = readPrologueHex(addr.sub(4), 4);
    const prologue = readPrologueHex(addr, 16);
    meta.prologues[t.name] = {
      va: '0x' + t.va.toString(16),
      rva: '0x' + rva.toString(16),
      liveAddr: addr.toString(),
      preBytes: preBytes,
      prologue: prologue
    };

    stats[t.name] = {
      calls: 0,
      dropped: 0,
      threads: {},
      firstMs: null,
      lastMs: null
    };
    samples[t.name] = [];

    if (config.mode === 'verify') {
      continue;
    }

    const listener = Interceptor.attach(addr, {
      onEnter(args) {
        const s = stats[t.name];
        const now = Date.now();
        s.calls += 1;
        if (s.firstMs === null) s.firstMs = now;
        s.lastMs = now;
        const tid = String(this.threadId);
        s.threads[tid] = (s.threads[tid] || 0) + 1;

        if (config.mode !== 'sample') return;

        const bucket = samples[t.name];
        if (config.sampleEvery > 1 && (s.calls % config.sampleEvery) !== 0) return;
        if (bucket.length >= config.maxSamplesPerHook) {
          s.dropped += 1;
          return;
        }

        // Capture x86 __thiscall/register context safely without mutating anything.
        const ctx = this.context;
        const rec = {
          tMs: now - meta.startedAtMs,
          tid: this.threadId,
          ecx: ctx.ecx.toString(),
          eax: ctx.eax.toString(),
          edx: ctx.edx.toString(),
          arg0: args[0].toString(),
          arg1: args[1].toString(),
          arg2: args[2].toString()
        };

        // Light read-only probe of known offsets for pathpool / zoning verification
        if (t.name === 'cPathPool_SelectTurn') {
          rec.lcgSeed = safeReadU32(ctx.ecx.add(0x68));
          rec.jitterWeightBits = safeReadU32(ctx.ecx.add(0x74));
          // Decision inputs (see 0xc2c980 disassembly): stdcall-style args
          // (int index, float x, int *mask); per-index entry is 20 bytes at
          // [this+0x20] = { int count, Item *begin, Item *end, ... }, Item = { float key, u32 aux }.
          const t2 = readTurnInputs(ctx.ecx, args);
          if (t2) Object.assign(rec, t2);
        } else if (t.name === 'cVehiclePathPool_DirDecide') {
          // 0x89ee20: forced = [this+0xec][node*2+1] ? [this+0x100] : compare field0/field1 at node.
          try {
            const node = args[0].toInt32();
            rec.node = node;
            rec.forcedFlag = ctx.ecx.add(0xec).readPointer().add(node * 2 + 1).readU8();
            rec.forcedDir = ctx.ecx.add(0x100).readS32();
            rec.field0 = ctx.ecx.add(0xcc).readPointer().add(node * 16 + 8).readFloat();
            rec.field1 = ctx.ecx.add(0xdc).readPointer().add(node * 16 + 8).readFloat();
          } catch (e) {
            rec.readError = String(e);
          }
        } else if (t.name === 'cTransportPipe_DtUpdate') {
          rec.phaseCounter = safeReadU32(ctx.ecx.add(0x11c));
        } else if (t.name === 'cZoningGame_ParcelIndexInit') {
          // Retail 0x85B040 receives PlayArea bounds & 256m chunk width
          rec.arg3 = args[3].toString();
          rec.arg4 = args[4].toString();
        }

        rec.arg3 = rec.arg3 || args[3].toString();
        bucket.push(rec);
        if (RETVAL_HOOKS.has(t.name)) this.rec = rec;
        if (t.name === 'cPathPool_SelectTurn') this.poolPtr = ctx.ecx;
      },
      onLeave(retval) {
        // Read-only: record the decision the game returned, never replace it.
        if (!this.rec) return;
        this.rec.ret = retval.toString();
        // ecx is clobbered by return time, so use the pool pointer saved on entry.
        if (this.poolPtr) this.rec.rngAfter = safeReadU32(this.poolPtr.add(0x68));
      }
    });
    attached.push(listener);
  }

  return meta;
}

rpc.exports = {
  start(userConfig) {
    return installHooks(userConfig);
  },
  snapshot() {
    return {
      capturedAtMs: Date.now(),
      stats: stats,
      samples: samples
    };
  },
  stop() {
    for (const listener of attached) {
      try {
        listener.detach();
      } catch (_) {}
    }
    attached.length = 0;
    return {
      stoppedAtMs: Date.now(),
      stats: stats,
      samples: samples
    };
  }
};
