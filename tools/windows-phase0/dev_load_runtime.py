r"""Dev loader for crates/sim-runtime (Simoder is not installed on this PC).

Plays the Simoder host for one controlled live test:

  1. Takes the sc13probe single-session lock, attaches with Frida and verifies
     the running SimCity.exe build (no Interceptor hooks are used: the script
     only loads the DLL and calls its exports).
  2. Copies the DLL to a unique temp path (the game keeps it pinned, so the
     cargo output stays rebuildable) and loads it with LoadLibrary.
  3. SdPrepare(host) — profile verified against live memory + exe SHA-256;
     anything but SD_OK stops here (fail closed, nothing hooked).
  4. SdAdmit(owner) — installs the vtable hook (skipped with --prepare-only).
  5. Prints Sc13RuntimeStatus once per second for --seconds (default 60).
  6. On timeout or Ctrl+C: SdQuiesce (kill switch, non-blocking) then SdDrain,
     retried until SD_OK (max 15 s), prints the final status and detaches.

The DLL stays mapped (pinned) after drain, by design. A second run in the same
game process loads a fresh uniquely named temp copy, i.e. a new module. The runtime logs state changes to
%TEMP%\sc13-sim-runtime.log; this script tails it. In game, Ctrl+Shift+F12
toggles the kill switch.

Exports are called with Frida `exceptions: 'propagate'`: the default 'steal'
intercepts every SEH exception raised during the call (Rust panics on their way
to catch_unwind, OutputDebugString's DBG_PRINTEXCEPTION_C) and reports it as
"system error".

Settings: the runtime reads its `SC13_*` variables once, in SdPrepare, from the
game process environment. `--env NAME=VALUE` (repeatable) sets them in the game
process with SetEnvironmentVariableW before the DLL is loaded, for example
`--env SC13_STEP_FIX=helper`. If no `SC13_SIM_RUNTIME_PRESET` is given the loader
sets `vanilla` (the DLL's own default is `v4`). `--stay` keeps the runtime in until Ctrl+C (or
until the game closes) and prints the status once a minute.

usage: dev_load_runtime.py <pid> [--dll PATH] [--seconds N | --stay]
                           [--env NAME=VALUE ...] [--prepare-only]
"""
import argparse
import hashlib
import os
import shutil
import signal
import struct
import sys
import tempfile
import time

import sc13probe

DEFAULT_DLL = os.path.join(os.path.dirname(__file__), "..", "..", "target",
                           "i686-pc-windows-msvc", "release", "sim_runtime.dll")

SD = {0: "OK", 1: "INVALID", 2: "VERSION", 3: "STALE", 4: "DENIED", 5: "NOT_READY", 6: "BUSY",
      7: "CONFLICT", 8: "CANCELLED", 9: "INDETERMINATE", 10: "RESTART_REQUIRED", 11: "BUFFER_SMALL"}
LIFECYCLE = {0: "cold", 1: "starting", 2: "ready", 3: "stopping", 4: "stopped", 5: "faulted",
             0xFFFFFFFF: "(busy)"}
KILL = {0: "armed", 1: "manual", 2: "fault", 3: "PANIC", 4: "shutdown"}

# RuntimeStatusV1, #[repr(C, packed(4))], 108 bytes.
STATUS = struct.Struct("<6I7Q4I2fI")
assert STATUS.size == 108
FIELDS = ("size version lifecycle kill_reason kill_trips panics hook_calls pricing_ticks reapplied "
          "reapply_writes foreign other_instances errors cities links last_written last_nonzero "
          "last_max_penalty last_sum_penalty engine_busy").split()

JS = r"""
var mod = null, fns = {}, host = null, statusBuf = Memory.alloc(108), OWNER = [1, 1];
var PROPAGATE = { exceptions: 'propagate' };
var setEnvW = new NativeFunction(Process.getModuleByName('kernel32.dll').getExportByName('SetEnvironmentVariableW'), 'int', ['pointer', 'pointer']);
rpc.exports = {
  setEnv: function (name, value) {
    return setEnvW(Memory.allocUtf16String(name), Memory.allocUtf16String(value));
  },
  load: function (path) {
    mod = Module.load(path);
    fns.prepare = new NativeFunction(mod.getExportByName('SdPrepare'), 'int', ['pointer'], PROPAGATE);
    ['SdAdmit', 'SdQuiesce', 'SdDrain'].forEach(function (n) {
      // SdHandle {u32 slot, u32 generation} by value == two cdecl dwords.
      fns[n] = new NativeFunction(mod.getExportByName(n), 'int', ['uint32', 'uint32'], PROPAGATE);
    });
    fns.status = new NativeFunction(mod.getExportByName('Sc13RuntimeStatus'), 'int', ['pointer', 'uint32'], PROPAGATE);
    // SdHostApi v1 (28 bytes): header {size, version}, owner, 3 interface pointers (none offered).
    host = Memory.alloc(28);
    host.writeU32(28); host.add(4).writeU32(1);
    host.add(8).writeU32(OWNER[0]); host.add(12).writeU32(OWNER[1]);
    host.add(16).writePointer(NULL); host.add(20).writePointer(NULL); host.add(24).writePointer(NULL);
    return [mod.base.toString(), mod.size];
  },
  prepare: function () { return fns.prepare(host); },
  call: function (name) { return fns[name](OWNER[0], OWNER[1]); },
  status: function () { var r = fns.status(statusBuf, 108); return [r, statusBuf.readByteArray(108)]; }
};
"""


LOG_PATH = os.path.join(tempfile.gettempdir(), "sc13-sim-runtime.log")


class LogTail:
    """Prints lines appended to the runtime log since construction."""

    def __init__(self) -> None:
        self.pos = os.path.getsize(LOG_PATH) if os.path.exists(LOG_PATH) else 0

    def pump(self) -> None:
        if not os.path.exists(LOG_PATH):
            return
        with open(LOG_PATH, "rb") as f:
            f.seek(self.pos)
            data = f.read()
            self.pos += len(data)
        for line in data.decode("utf-8", "replace").splitlines():
            print("  log| " + line)


def fmt_status(raw: bytes) -> str:
    s = dict(zip(FIELDS, STATUS.unpack(raw)))
    return (f"{LIFECYCLE.get(s['lifecycle'], s['lifecycle'])} kill={KILL.get(s['kill_reason'], s['kill_reason'])}"
            f" hooks={s['hook_calls']} price={s['pricing_ticks']} reapply={s['reapplied']}"
            f"(+{s['reapply_writes']} w) foreign={s['foreign']} other={s['other_instances']}"
            f" err={s['errors']} panics={s['panics']} links={s['links']} cities={s['cities']}"
            f" | last: {s['last_nonzero']} priced, {s['last_written']} written,"
            f" max {s['last_max_penalty']:.0f} m, sum {s['last_sum_penalty']:.0f} m"
            + (" [engine busy]" if s["engine_busy"] else ""))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("pid", type=int)
    ap.add_argument("--dll", default=DEFAULT_DLL)
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--stay", action="store_true",
                    help="keep the runtime in until Ctrl+C or until the game closes")
    ap.add_argument("--env", action="append", default=[], metavar="NAME=VALUE",
                    help="set an SC13_* variable in the game process before the DLL is loaded (repeatable)")
    ap.add_argument("--prepare-only", action="store_true",
                    help="verify the profile live (SdPrepare) without installing hooks")
    args = ap.parse_args()

    env = []
    for item in args.env:
        name, sep, value = item.partition("=")
        if not sep or not name.startswith("SC13_") or not value:
            ap.error(f"--env takes SC13_NAME=VALUE, got {item!r}")
        env.append((name, value))
    # The DLL's own default preset is v4 (the routing-penalty writer). A loader
    # session that names no preset gets "vanilla": only what --env switches on.
    if not any(name == "SC13_SIM_RUNTIME_PRESET" for name, _ in env):
        env.insert(0, ("SC13_SIM_RUNTIME_PRESET", "vanilla"))
        print("no preset given: SC13_SIM_RUNTIME_PRESET=vanilla")

    dll = os.path.abspath(args.dll)
    data = open(dll, "rb").read()
    digest = hashlib.sha256(data).hexdigest()
    # Unique per run: always a fresh module, even in a process where an earlier
    # copy is still pinned.
    copy = os.path.join(tempfile.gettempdir(), f"sc13-sim-runtime-{digest[:8]}-{int(time.time())}.dll")
    shutil.copyfile(dll, copy)
    print(f"DLL {dll}\n  sha256 {digest}\n  loading copy {copy}")

    stop = {"flag": False}
    signal.signal(signal.SIGINT, lambda *_: stop.__setitem__("flag", True))

    tail = LogTail()
    session = sc13probe.attach_verified(args.pid)
    sc = session.create_script(JS)
    sc.load()
    api = sc.exports_sync
    admitted = False
    gone = False
    try:
        for name, value in env:
            if not api.set_env(name, value):
                raise RuntimeError(f"SetEnvironmentVariableW({name}) failed")
            print(f"set {name}={value}")
        base, size = api.load(copy)
        print(f"loaded at {base} ({size:#x} bytes)")
        r = api.prepare()
        print(f"SdPrepare -> {SD.get(r, r)}")
        tail.pump()
        if r != 0:
            print("profile/host check failed: runtime stays vanilla (nothing hooked)")
        elif args.prepare_only:
            print("--prepare-only: not admitting")
        else:
            r = api.call("SdAdmit")
            print(f"SdAdmit   -> {SD.get(r, r)}")
            tail.pump()
            admitted = r == 0
        deadline = float("inf") if args.stay else time.time() + (args.seconds if admitted else 0)
        every = 60 if args.stay else 1
        n = 0
        if admitted and args.stay:
            print("runtime is in; press Ctrl+C here to take it out before you close the game")
        while admitted and not stop["flag"] and time.time() < deadline:
            time.sleep(1.0)
            n += 1
            try:
                rc, raw = api.status()
            except Exception as e:  # the game closed or the session was lost
                print(f"lost the game process ({e}); nothing left to restore")
                gone = True
                break
            if n % every == 0:
                print(f"[{time.strftime('%H:%M:%S')}] " + (fmt_status(bytes(raw)) if rc == 0 else f"status {SD.get(rc, rc)}"))
            tail.pump()
    finally:
        if gone:
            tail.pump()
        else:
            r = api.call("SdQuiesce")
            print(f"SdQuiesce -> {SD.get(r, r)}")
            for _ in range(60):
                r = api.call("SdDrain")
                if r != 6:  # BUSY: main thread restoring / hook in flight
                    break
                time.sleep(0.25)
            print(f"SdDrain   -> {SD.get(r, r)}")
            rc, raw = api.status()
            if rc == 0:
                print("final: " + fmt_status(bytes(raw)))
            tail.pump()
            sc.unload()
            session.detach()
    return 0


if __name__ == "__main__":
    sys.exit(main())
