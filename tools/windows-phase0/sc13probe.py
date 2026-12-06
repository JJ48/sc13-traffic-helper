"""Shared safety guard for every Frida probe in this folder.

Two rules, both learned the hard way on 2026-11-30:

1. **One probe session at a time.** Three overlapping sessions hooking the same
   function crashed SimCity (0xc0000409 in freed trampoline memory) when one
   unloaded. `acquire_single_session_lock()` takes an OS file lock that is
   released automatically when the probe process exits, so a second probe
   refuses to start instead of attaching on top.
   A second crash with the same signature (23:33) came from killing a probe host
   mid-session and attaching again within seconds: the OS lock is released when
   the host dies, but the agent inside the game is still tearing down. So
   `attach_verified()` also records a per-game-process session state: after a
   clean host exit it waits a short cooldown, and after an unclean end (host
   killed) on the *same* game process it refuses to attach unless
   `SC13_PROBE_FORCE=1` (restarting SimCity is the safe fix).
2. **Fail closed on unknown builds.** The standalone probes hard-code EA App
   10.3.6.0 addresses. `attach_verified()` hashes the running process's
   `SimCity.exe` and refuses any other build.
"""
import atexit
import hashlib
import json
import msvcrt
import os
import sys
import tempfile
import time

EA_APP_10360 = "ea-app-10.3.6.0-cl997255"
OPENSCP_RETAIL = "openscp-retail-2b0aff52"
KNOWN_BUILDS = {
    "4e5f136a7bf58a52c4b97ed9c9a615a118d4a696e13aa8caa6a0a51fd4516d35": EA_APP_10360,
    "2b0aff527baa3aa536aca6c68332c208d1dbd904695f0f985d17d56b128d48ab": OPENSCP_RETAIL,
}
LOCK_PATH = os.path.join(tempfile.gettempdir(), "sc13-overhaul-frida-probe.lock")
STATE_PATH = os.path.join(tempfile.gettempdir(), "sc13-overhaul-frida-probe.state.json")
CLEAN_COOLDOWN_S = 10.0

_lock_file = None  # kept open for the life of the process


def acquire_single_session_lock() -> None:
    """Exit with an error if another probe from this folder is attached."""
    global _lock_file
    if _lock_file is not None:
        return
    f = open(LOCK_PATH, "a+b")
    try:
        f.seek(0)
        msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError:
        f.close()
        sys.exit(f"REFUSING TO ATTACH: another SimCity probe session is running ({LOCK_PATH} is locked). "
                 "Wait for it to finish; never overlap Frida sessions.")
    _lock_file = f


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_state() -> dict:
    try:
        with open(STATE_PATH, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def _write_state(state: dict) -> None:
    try:
        with open(STATE_PATH, "w", encoding="utf-8") as f:
            json.dump(state, f)
    except OSError:
        pass


def _check_previous_session(pid: int) -> None:
    """Cooldown after a clean session; refuse after an unclean one (same game pid)."""
    prev = _read_state()
    if prev.get("game_pid") != pid:
        return  # different (or new) game process: nothing in flight there
    if not prev.get("clean"):
        if os.environ.get("SC13_PROBE_FORCE") == "1":
            print("WARNING: previous probe session on this game process ended uncleanly; "
                  "SC13_PROBE_FORCE=1 set, attaching anyway.", file=sys.stderr)
            return
        sys.exit("REFUSING TO ATTACH: the previous probe session on this SimCity process ended "
                 "uncleanly (host killed mid-session). Re-attaching right after such an end crashed the "
                 "game on 2026-11-30. Restart SimCity, or set SC13_PROBE_FORCE=1 if you accept the risk.")
    wait = prev.get("ended_at", 0) + CLEAN_COOLDOWN_S - time.time()
    if wait > 0:
        print(f"probe cooldown: waiting {wait:.1f}s after the previous session", file=sys.stderr)
        time.sleep(wait)


def _mark_clean(state: dict) -> None:
    state["clean"] = True
    state["ended_at"] = time.time()
    _write_state(state)


def attach_verified(pid: int, require: str = EA_APP_10360):
    """Take the single-session lock, attach, and verify the running build. Returns the session."""
    import frida  # type: ignore

    acquire_single_session_lock()
    _check_previous_session(pid)
    state = {"game_pid": pid, "host_pid": os.getpid(), "attached_at": time.time(), "clean": False}
    _write_state(state)
    # Runs on normal exit, exceptions and Ctrl+C; not when the host is killed.
    atexit.register(_mark_clean, state)
    session = frida.attach(pid)
    probe = session.create_script(
        "rpc.exports = { path: function () { return Process.getModuleByName('SimCity.exe').path; } };")
    probe.load()
    exe = probe.exports_sync.path()
    probe.unload()
    build = KNOWN_BUILDS.get(sha256_file(exe))
    if build != require:
        session.detach()
        sys.exit(f"REFUSING TO HOOK: {exe} is build {build or 'UNKNOWN'}, this probe needs {require}.")
    return session
