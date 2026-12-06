r"""Hands-free golden Riverbend A/B suite: one fresh golden load per arm, same T0, combined scorecard.

Per arm:
  golden_reset.ps1 -BenchExitCode <0> -NoLaunch       stop SimCity (refuses if a DLL/Frida/bench is live), restore golden
  auto_launch_riverbend.py                            EA Ok -> patcher Play -> menu RESUME -> RPM until RIVERBEND_PID=<pid>
  ab_day_bench.py <pid> <arm flags> ...               own process group (console Ctrl+C never reaches it)
    on "aligning day 1" (or "T0 =")                   auto_launch_riverbend.py --cheetah <pid>   (key 3 once, RPM-verified)
    if the alignment is late by > --align-max-late    stop-file -> clean drain -> arm FAILED (never a skewed T0)
  verify: bench exit 0, stop_reason complete, drain_ok, every errors/panics counter == 0
Finally golden_reset.ps1 -NoLaunch, then out\suite-<tag>-scorecard.json + .md (full window, plus a post-warmup
steady-state window recomputed from out\<label>-raw.jsonl with ab_day_bench.DayAcc when --warmup-hours > 0).

Fail-fast, never retries. Exit codes: 0 ok | 1 usage/self-test | 2 launch failed (out\launch_fail.png) |
3 bench failed (non-zero exit: SimCity left untouched) | 4 arm validation failed (errors/panics/partial/late T0) |
5 golden reset failed.

usage:
  run_golden_suite.py [--arms vanilla,v4_2b,vanilla_plus] [--phase-hours 30] [--warmup-hours 0] [--align-hour 1]
                      [--align-max-late 2] [--speed-mult 1.0] [--hz 2] [--max-seconds 3600]
                      [--abort-backlog-ratio R] [--tag TAG] [--skip-initial-reset] [--dry-run] [--self-test]
Arms: vanilla, v4_2b, vanilla_plus, od_shadow, bus_only, od_no_steer (see ARMS).
"""
import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
FIX = os.path.join(HERE, "fixtures")
PY = sys.executable
PS = ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File"]
DAY = 1440

V42B = ["--pattern", "B", "--preset", "v4_2b", "--hyst-min", "100", "--hyst-max", "300", "--stopline-nudge"]
ARMS = {
    "vanilla": ["--pattern", "A"],                                       # golden vanilla (DLL only if --speed-mult > 1)
    "v4_2b": V42B,                                                      # clean v4.2b alone
    "vanilla_plus": V42B + ["--bus-declump", "--od-persist"],           # Fixed Vanilla+
    "od_shadow": V42B + ["--bus-declump", "--od-persist", "--od-shadow"],   # V+ with OD counters only (no steering)
    "bus_only": V42B + ["--bus-declump"],                               # v4.2b + bus de-clump, no OD
    "od_no_steer": V42B + ["--bus-declump", "--od-persist", "--od-no-steer"],  # V+ minus PickNext steering
}
TABLE = [  # (scorecard key, markdown label)
    ("samples", "samples"), ("sampling_game_min_per_s", "game min/s (sampling)"),
    ("mean_cars_on_links", "mean cars"), ("stopped_pct", "stopped %"), ("mean_speed", "mean speed"),
    ("median_speed", "median speed"), ("mean_max_stopped_queue", "maxStopQ mean"),
    ("p95_max_stopped_queue", "maxStopQ p95"), ("peak_max_stopped_queue", "maxStopQ peak"),
    ("mean_jam10", "jam10"), ("mean_stop_jam10", "stop_jam10"), ("trips_completed", "trips done"),
    ("trip_min_p50", "trip p50 (min)"), ("trip_min_p90", "trip p90 (min)"), ("trip_min_p95", "trip p95 (min)"),
    ("road_min_p50", "road p50 (min)"), ("littles_law_min", "Little's law (min)"),
    ("bus_mean_speed", "bus speed"), ("bus_stopped_pct", "bus stopped %"), ("bus_clump_pct", "bus clump %"),
    ("od_within_day_modal_pct", "OD modal %"), ("city_simoleons", "funds (mean)"),
    ("city_totalresidential", "residential (mean)"), ("t0_late_min", "T0 late (game min)"),
]


class SuiteError(Exception):
    def __init__(self, code, msg):
        super().__init__(msg)
        self.code = code


def safe_label(label):  # == ab_day_bench.safe_label
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", label or "run")


def log(msg):
    print(f"[suite {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------- stdout parsing (pure, self-tested)
RE_PID = re.compile(r"^RIVERBEND_PID=(\d+) TICK=(\d+)\s*$")
RE_ALIGN = re.compile(r"aligning day 1 to (\d+):00: waiting ~(\d+) game min")
RE_T0 = re.compile(r"^T0 = tick (\d+) ")
RE_INJ = re.compile(r"^\[\d\d:\d\d\] injected \((?:A|B)\) at tick (\d+):")
RE_START = re.compile(r"^\[(\d\d):(\d\d)\] \S+ starts: ")


def parse_launch(stdout):
    for line in stdout.splitlines()[::-1]:
        m = RE_PID.match(line.strip())
        if m:
            return int(m.group(1)), int(m.group(2))
    return None


def align_late_min(line):
    """Game minutes the bench is PAST the align hour when it starts aligning (0 if early / on time), or None."""
    m = RE_ALIGN.search(line)
    if not m:
        return None
    wait = int(m.group(2))
    return DAY - wait if wait > DAY // 2 else 0


# ---------------------------------------------------------------- arm validation (pure, self-tested)
def find_bad_counters(obj, path=""):
    """Every errors/panics/err counter != 0 anywhere in a nested scorecard / status dict."""
    bad = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            p = f"{path}.{k}" if path else k
            if k in ("errors", "panics") and isinstance(v, (int, float)) and v != 0:
                bad.append(f"{p}={v}")
            elif isinstance(v, (dict, list)):
                bad += find_bad_counters(v, p)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            bad += find_bad_counters(v, f"{path}[{i}]")
    return bad


def validate_arm(fixture, raw):
    problems = []
    meta = fixture.get("meta", {})
    if meta.get("stop_reason") != "complete":
        problems.append(f"stop_reason {meta.get('stop_reason')!r} != 'complete'")
    for seg in raw.get("segments", []):
        if seg.get("drain_ok") is False:
            problems.append(f"segment {seg.get('kind')} drain_ok False")
    for p, day in fixture.get("days", {}).items():
        sc = day.get("scorecard", {})
        problems += [f"{p}: {b}" for b in find_bad_counters({k: sc.get(k) for k in
                     ("runtime", "hyst", "lane_opt", "stopline", "bus", "od_persist") if sc.get(k) is not None})]
    for k in ("final_status", "final_hyst"):
        problems += [f"{k}: {b}" for b in find_bad_counters(raw.get(k) or {})]
    for seg in raw.get("segments", []):
        problems += [f"segment: {b}" for b in find_bad_counters({k: v for k, v in seg.items() if k.startswith("final_")})]
    return problems


# ---------------------------------------------------------------- scorecards
def flat_scorecard(sc, extra=None):
    """Scorecard + the od/city means flattened into TABLE keys."""
    out = {k: v for k, v in sc.items() if not isinstance(v, (dict, list))}
    od = sc.get("od_repeat") or {}
    out["od_within_day_modal_pct"] = od.get("within_day_modal_pct")
    for name, st in (sc.get("city") or {}).items():
        out[f"city_{name}"] = st.get("mean") if isinstance(st, dict) else st
    out.update(extra or {})
    return out


def od_modal_pct(od_pairs):
    by_src = {}
    for src, ld in od_pairs:
        by_src.setdefault(src, []).append(tuple(ld) if isinstance(ld, list) else ld)
    multi = sum(len(v) for v in by_src.values() if len(v) > 1)
    modal = sum(max(v.count(x) for x in set(v)) for v in by_src.values() if len(v) > 1)
    return round(100 * modal / multi, 2) if multi else None


def load_jsonl(path):
    recs = []
    with open(path, encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if ln:
                try:
                    recs.append(json.loads(ln))
                except json.JSONDecodeError:
                    pass  # a torn last line after a crash
    return recs


def sampling_rate(samples):
    """Effective game min / wall s over the sampled window (Cheetah / Super Cheetah actually achieved)."""
    if len(samples) < 2 or samples[-1]["wall"] <= samples[0]["wall"]:
        return None
    return round((samples[-1]["tick"] - samples[0]["tick"]) / (samples[-1]["wall"] - samples[0]["wall"]), 3)


def window_scorecards(recs, T0, phase_min, warmup_min, DayAcc):
    """Per phase: scorecard over samples/trips/city with tick >= phase start + warmup_min (trips: created >= cut).
    Mirrors ab_day_bench's accounting (DayAcc.add per sample, trips (end-created, end-first), city per hour)."""
    start = next((r for r in recs if r["kind"] == "start"), {})
    phases = start.get("phases") or sorted({r["phase"] for r in recs if r["kind"] == "sample"})
    out = {}
    for k, ph in enumerate(phases):
        cut = T0 + k * phase_min + warmup_min
        smp = [r for r in recs if r["kind"] == "sample" and r["phase"] == ph and r["tick"] >= cut]
        acc = DayAcc(len(smp[0]["counts"]) if smp else 0)
        for r in smp:
            acc.add(r, r["hour"])
        if not smp:
            out[ph] = {"samples": 0, "window_start_tick": cut}
            continue
        ods = []
        for r in recs:
            if r["kind"] == "trip" and r["phase"] == ph and r["created"] >= cut:
                acc.trips.append((r["end"] - r["created"], r["end"] - r["first"]))
                if r.get("od"):
                    ods.append(r["od"])
        for r in recs:
            if r["kind"] == "city" and r["phase"] == ph and r["tick"] >= cut:
                for name, v in (r.get("values") or {}).items():
                    acc.city.setdefault(name, []).append(v)
        sc = acc.scorecard()
        sc["od_repeat"] = {"trips": len(ods), "within_day_modal_pct": od_modal_pct(ods)}
        out[ph] = flat_scorecard(sc, {"window_start_tick": cut, "sampling_game_min_per_s": sampling_rate(smp)})
    return out


def markdown(arms, results, key):
    phases = sorted({p for a in arms for p in (results[a].get(key) or {})})
    lines = []
    for ph in phases:
        cols = [a for a in arms if ph in (results[a].get(key) or {})]
        lines.append(f"\n**{key} - {ph}**\n")
        lines.append("| metric | " + " | ".join(cols) + " |")
        lines.append("|---|" + "---|" * len(cols))
        for k, label in TABLE:
            vals = [results[a][key][ph].get(k) for a in cols]
            if all(v is None for v in vals):
                continue
            fmt = lambda v: "-" if v is None else (f"{v:,.2f}" if isinstance(v, float) else f"{v:,}" if isinstance(v, int) else str(v))
            lines.append(f"| {label} | " + " | ".join(fmt(v) for v in vals) + " |")
    return "\n".join(lines)


# ---------------------------------------------------------------- side effects
def run_reset(bench_exit, dry):
    cmd = PS + [os.path.join(HERE, "golden_reset.ps1"), "-BenchExitCode", str(bench_exit), "-NoLaunch"]
    if dry:
        log("DRY: " + " ".join(cmd))
        return
    log("golden_reset.ps1 -NoLaunch ...")
    r = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True)
    for ln in (r.stdout + r.stderr).splitlines():
        print("    " + ln, flush=True)
    if r.returncode != 0:
        raise SuiteError(5, f"golden_reset.ps1 exit {r.returncode}")


def run_launch(dry):
    cmd = [PY, os.path.join(HERE, "auto_launch_riverbend.py")]
    if dry:
        log("DRY: " + " ".join(cmd))
        return 0, 28396
    log("auto_launch_riverbend.py (EA Ok -> Play -> RESUME -> RPM) ...")
    r = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True, timeout=1500)
    for ln in r.stdout.splitlines():
        print("    " + ln, flush=True)
    hit = parse_launch(r.stdout)
    if r.returncode != 0 or not hit:
        raise SuiteError(2, f"auto_launch exit {r.returncode} (see out\\launch_fail.png): {r.stderr.strip()[-300:]}")
    return hit


def run_cheetah(pid):
    r = subprocess.run([PY, os.path.join(HERE, "auto_launch_riverbend.py"), "--cheetah", str(pid)],
                       cwd=HERE, capture_output=True, text=True, timeout=60)
    ok = r.returncode == 0 and "CHEETAH_OK" in r.stdout
    log(("cheetah: " + r.stdout.strip().splitlines()[-1]) if r.stdout.strip() else f"cheetah exit {r.returncode}")
    return ok


def bench_cmd(a, arm, pid, names):
    cmd = [PY, os.path.join(HERE, "ab_day_bench.py"), str(pid)] + ARMS[arm] + [
        "--phase-hours", f"{a.phase_hours:g}", "--hz", f"{a.hz:g}", "--label", names["label"],
        "--fixture", names["fixture"], "--raw", names["raw"], "--stop-file", names["stop"],
        "--max-seconds", f"{a.max_seconds:g}"]
    if a.align_hour is not None:
        cmd += ["--align-hour", str(a.align_hour)]
    if a.speed_mult != 1.0:
        cmd += ["--speed-mult", f"{a.speed_mult:g}"]
    if a.abort_backlog_ratio is not None:
        cmd += ["--abort-backlog-ratio", f"{a.abort_backlog_ratio:g}"]
    return cmd


ECHO = re.compile(r"^(T0 =|aligning|game speed|init:|\[\d\d:\d\d\] (injected|pre-flight|runtime env|\S+ starts|\S+ +cars)|"
                  r"Sd\w+ +->|FATAL|PRE-FLIGHT|stop file|max-seconds|.*Traceback|checkpoint \(final)")


def run_bench(a, arm, pid, names):
    """Runs the bench in its own process group, tees stdout to the console log, presses Cheetah once at
    alignment, enforces --align-max-late via the stop file. Returns (exit code, info dict)."""
    cmd = bench_cmd(a, arm, pid, names)
    info = {"cmd": cmd[1:], "cheetah_ok": None, "align_late_min": None, "T0": None, "first_tick": None}
    if os.path.exists(names["stop"]):
        os.remove(names["stop"])
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    env.pop("SC13_SPEED_MULT", None)
    log(f"bench {arm}: " + " ".join(cmd[2:]))
    p = subprocess.Popen(cmd, cwd=HERE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env,
                         encoding="utf-8", errors="replace",
                         creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))
    trigger = "aligning day 1" if a.align_hour is not None else "T0 = tick"
    deadline = time.time() + a.max_seconds + 3600   # init + alignment + drain head-room
    watchdog_hit = []

    def watchdog():
        while p.poll() is None:
            if time.time() > deadline and not watchdog_hit:
                watchdog_hit.append(1)
                log("watchdog: bench overran - writing stop file (clean drain)")
                open(names["stop"], "w").close()
            time.sleep(5)
    threading.Thread(target=watchdog, daemon=True).start()
    try:
        with open(names["console"], "w", encoding="utf-8") as con:
            for line in p.stdout:
                con.write(line)
                con.flush()
                s = line.rstrip("\n")
                if ECHO.match(s):
                    print("    | " + s[:220], flush=True)
                late = align_late_min(s)
                if late is not None:
                    info["align_late_min"] = late
                    if late > a.align_max_late:
                        log(f"alignment is {late} game min late (> {a.align_max_late}) - stop file, arm will FAIL")
                        open(names["stop"], "w").close()
                m = RE_T0.match(s)
                if m:
                    info["T0"] = int(m.group(1))
                m = RE_INJ.match(s)
                if m and info["first_tick"] is None:
                    info["first_tick"] = int(m.group(1))
                if trigger in s and info["cheetah_ok"] is None:
                    info["cheetah_ok"] = run_cheetah(pid)
                    if not info["cheetah_ok"]:
                        log("Cheetah NOT verified - stop file (clean drain), arm will FAIL")
                        open(names["stop"], "w").close()
    except KeyboardInterrupt:
        log("Ctrl+C: stop file written - waiting for the bench to drain (never killing it)")
        open(names["stop"], "w").close()
    code = p.wait()
    info["watchdog"] = bool(watchdog_hit)
    return code, info


def run_arm(a, arm, names):
    pid, tick = run_launch(a.dry_run)
    log(f"Riverbend loaded: pid {pid}, tick {tick}")
    if a.dry_run:
        log("DRY: " + " ".join(bench_cmd(a, arm, pid, names)[1:]))
        log(f"DRY: on '{'aligning day 1' if a.align_hour is not None else 'T0 = tick'}' -> "
            f"auto_launch_riverbend.py --cheetah {pid}")
        return {"dry_run": True}
    code, info = run_bench(a, arm, pid, names)
    log(f"bench {arm} exit {code}")
    if code != 0:
        raise SuiteError(3, f"bench {arm} exit {code} - SimCity left untouched (DLL/Frida state unknown)")
    with open(os.path.join(FIX, names["fixture"]), encoding="utf-8") as f:
        fixture = json.load(f)
    with open(os.path.join(OUT, names["raw"]), encoding="utf-8") as f:
        raw = json.load(f)
    problems = validate_arm(fixture, raw)
    if info["cheetah_ok"] is not True:
        problems.append("Cheetah not verified")
    if info["align_late_min"] is not None and info["align_late_min"] > a.align_max_late:
        problems.append(f"alignment {info['align_late_min']} game min late")
    if info["watchdog"]:
        problems.append("watchdog stop")
    T0 = raw.get("meta", {}).get("T0")
    recs = load_jsonl(names["jsonl"]) if os.path.exists(names["jsonl"]) else []
    if T0 is not None and recs:
        first = next((r["tick"] for r in recs if r["kind"] == "sample"), None)
        info["first_sample_tick"] = first
        info["t0_late_min"] = (first - T0) if first is not None else None
        if info["t0_late_min"] is not None and info["t0_late_min"] > a.align_max_late + 2:
            problems.append(f"first sample {info['t0_late_min']} game min after T0")
    res = {"names": names, "info": info, "problems": problems, "full": {}, "steady": {}}
    phase_min = max(1, int(round(a.phase_hours * 60)))
    for ph, day in fixture.get("days", {}).items():
        smp = [r for r in recs if r["kind"] == "sample" and r["phase"] == ph]
        res["full"][ph] = flat_scorecard(day.get("scorecard", {}),
                                         {"sampling_game_min_per_s": sampling_rate(smp),
                                          "t0_late_min": info.get("t0_late_min")})
    if a.warmup_hours > 0 and T0 is not None and recs:
        from ab_day_bench import DayAcc  # noqa: E402 (imports sc13probe/frida only when needed)
        res["steady"] = window_scorecards(recs, T0, phase_min, int(round(a.warmup_hours * 60)), DayAcc)
    return res


def write_outputs(a, arms, results, status):
    path = os.path.join(OUT, f"suite-{a.tag}-scorecard.json")
    payload = {"tag": a.tag, "status": status, "arms": arms, "args": {k: v for k, v in vars(a).items()},
               "arm_flags": {k: ARMS[k] for k in arms}, "results": results}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=1)
    done = [x for x in arms if x in results and results[x].get("full")]
    md = [f"# Golden suite {a.tag} ({status})\n",
          f"phase {a.phase_hours:g} h, align {a.align_hour}:00, speed-mult {a.speed_mult:g}, warmup {a.warmup_hours:g} h\n"]
    if done:
        md.append(markdown(done, results, "full"))
        if a.warmup_hours > 0:
            md.append(markdown(done, results, "steady"))
    for x in arms:
        if x in results and results[x].get("problems"):
            md.append(f"\n- {x}: " + "; ".join(results[x]["problems"]))
    with open(path[:-5] + ".md", "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    log(f"wrote {path} and {path[:-5]}.md")
    print("\n".join(md), flush=True)


# ---------------------------------------------------------------- self-test (no SimCity)
def self_test():
    sys.path.insert(0, HERE)
    from ab_day_bench import DayAcc
    assert parse_launch("launch: x\nRIVERBEND_SIM=0x1\nRIVERBEND_PID=14464 TICK=28396\n") == (14464, 28396)
    assert parse_launch("RIVERBEND_FAIL stage=menu error=timeout") is None
    assert align_late_min("aligning day 1 to 01:00: waiting ~1429 game min (~71.5 min wall), read-only") == 11
    assert align_late_min("aligning day 1 to 01:00: waiting ~1 game min (~0.1 min wall), read-only") == 0
    assert align_late_min("[01:00] cars 10") is None
    assert RE_INJ.match("[01:11] injected (B) at tick 28451: module 0x68b50000, SdPrepare -> OK").group(1) == "28451"
    assert RE_T0.match("T0 = tick 28440 (01:00); pattern B (modded days 1..1)").group(1) == "28440"
    for arm, flags in ARMS.items():
        assert flags[0] == "--pattern", arm
    ok_fix = {"meta": {"stop_reason": "complete"}, "days": {"day1_modded": {"scorecard": {
        "runtime": {"errors": 0, "panics": 0}, "od_persist": {"errors": 0, "panics": 0}}}}}
    assert validate_arm(ok_fix, {"segments": [{"kind": "B", "drain_ok": True, "final_status": {"errors": 0}}]}) == []
    bad_fix = {"meta": {"stop_reason": "stop_file"}, "days": {"d": {"scorecard": {"hyst": {"errors": 2, "panics": 0}}}}}
    bad = validate_arm(bad_fix, {"segments": [{"kind": "B", "drain_ok": False, "final_od_persist": {"panics": 1}}]})
    assert len(bad) == 4, bad
    # mock run: T0 = 1000, 2 h phase, 2 Hz samples every game minute, warmup 30 min
    T0, recs, w = 1000, [{"kind": "start", "phases": ["day1_modded"]}], 100.0
    for t in range(T0, T0 + 120):
        cars = 50 if t < T0 + 30 else 10           # warmup has 5x the cars
        recs.append({"kind": "sample", "phase": "day1_modded", "hour": (t // 60) % 24, "wall": w, "tick": t,
                     "counts": [cars, 0], "stop": [cars // 2, 0], "spd": [cars * 10.0, 0.0], "lane": [0.0, 0.0],
                     "cause": [1, 0, 0, 0, 0, 0, 0], "extra": [0.0], "median": 10.0, "sig": None,
                     "bus": [2, 100.0, 1, 0]})
        w += 0.25                                   # 4 game min / wall s
        if t % 10 == 0:
            recs.append({"kind": "trip", "phase": "day1_modded", "created": t - 5, "first": t - 4, "end": t, "od": [t % 3, 7]})
        if t % 60 == 0:
            recs.append({"kind": "city", "phase": "day1_modded", "tick": t, "values": {"simoleons": t}})
    full = window_scorecards(recs, T0, 120, 0, DayAcc)["day1_modded"]
    steady = window_scorecards(recs, T0, 120, 30, DayAcc)["day1_modded"]
    assert full["samples"] == 120 and steady["samples"] == 90, (full["samples"], steady["samples"])
    assert steady["mean_cars_on_links"] == 10.0 and full["mean_cars_on_links"] == 20.0, (steady, full)
    assert steady["window_start_tick"] == T0 + 30 and steady["stopped_pct"] == 50.0
    assert steady["trips_completed"] == 8 and full["trips_completed"] == 11, (steady["trips_completed"], full["trips_completed"])
    assert steady["trip_min_p50"] == 5 and steady["sampling_game_min_per_s"] == 4.0
    assert steady["city_simoleons"] == 1080.0 and steady["bus_mean_speed"] == 50.0
    assert steady["od_within_day_modal_pct"] is not None
    results = {"vanilla": {"full": {"day1_modded": full}, "steady": {"day1_modded": steady}, "problems": []},
               "v4_2b": {"full": {"day1_modded": full}, "steady": {"day1_modded": steady}, "problems": ["x"]}}
    md = markdown(["vanilla", "v4_2b"], results, "steady")
    assert "| mean cars | 10.00 | 10.00 |" in md and "| trips done | 8 | 8 |" in md, md
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "x.jsonl")
        with open(p, "w") as f:
            f.write("\n".join(json.dumps(r) for r in recs[:5]) + "\n{\"kind\": \"sam")   # torn last line
        assert len(load_jsonl(p)) == 5
    print("SELF-TEST OK (parsers, arm flags, validation, warmup slicing, markdown)")
    return 0


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arms", default="vanilla,v4_2b,vanilla_plus", help="comma list of: " + ", ".join(ARMS))
    ap.add_argument("--phase-hours", type=float, default=30.0)
    ap.add_argument("--warmup-hours", type=float, default=0.0,
                    help="> 0: also a steady-state scorecard over samples/trips past T0 + warmup")
    ap.add_argument("--align-hour", type=int, default=1)
    ap.add_argument("--align-max-late", type=int, default=2,
                    help="fail the arm if the bench reaches the align hour more than this many game min late")
    ap.add_argument("--speed-mult", type=float, default=1.0, help="SC13_SPEED_MULT in [1, 4] (4 = Super Cheetah)")
    ap.add_argument("--hz", type=float, default=2.0)
    ap.add_argument("--max-seconds", type=float, default=3600.0, help="bench sampling wall-clock bound per arm")
    ap.add_argument("--abort-backlog-ratio", type=float, default=None)
    ap.add_argument("--tag", default=time.strftime("%Y%m%d-%H%M"))
    ap.add_argument("--skip-initial-reset", action="store_true",
                    help="first arm: skip golden_reset (golden already restored, SimCity closed or at the menu)")
    ap.add_argument("--dry-run", action="store_true", help="print the plan + golden manifest check; launch nothing")
    ap.add_argument("--self-test", action="store_true", help="offline unit checks (mock JSON, warmup slicing)")
    a = ap.parse_args()
    if a.self_test:
        return self_test()
    arms = [x.strip() for x in a.arms.split(",") if x.strip()]
    unknown = [x for x in arms if x not in ARMS]
    if unknown or not arms:
        ap.error(f"unknown arm(s) {unknown}; choose from {', '.join(ARMS)}")
    if not 1.0 <= a.speed_mult <= 4.0 or a.phase_hours <= 0 or a.warmup_hours < 0 or a.warmup_hours >= a.phase_hours:
        ap.error("need 1 <= --speed-mult <= 4, --phase-hours > 0, 0 <= --warmup-hours < --phase-hours")
    a.tag = safe_label(a.tag)
    os.makedirs(OUT, exist_ok=True)
    log(f"suite {a.tag}: arms {arms}, phase {a.phase_hours:g} h, warmup {a.warmup_hours:g} h, "
        f"speed-mult {a.speed_mult:g}{' (DRY RUN)' if a.dry_run else ''}")
    if a.dry_run:
        r = subprocess.run(PS + [os.path.join(HERE, "restore_golden.ps1"), "-DryRun"], cwd=HERE,
                           capture_output=True, text=True)
        log(f"restore_golden.ps1 -DryRun exit {r.returncode}: {r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr.strip()}")
        sc = subprocess.run(["tasklist", "/fi", "imagename eq SimCity.exe", "/nh"], capture_output=True, text=True).stdout
        log("SimCity.exe running: " + ("yes" if "SimCity.exe" in sc else "no"))
    results, status, code = {}, "ok", 0
    try:
        for i, arm in enumerate(arms):
            label = safe_label(f"suite-{a.tag}-{arm}")
            names = {"label": label, "fixture": f"riverbend_suite_{a.tag}_{arm}.json".replace("-", "_"),
                     "raw": f"{label}-raw.json", "jsonl": os.path.join(OUT, f"{label}-raw.jsonl"),
                     "console": os.path.join(OUT, f"{label}-console.log"),
                     "stop": os.path.join(OUT, f"STOP_{a.tag}_{arm}")}
            log(f"==== arm {i + 1}/{len(arms)}: {arm} ====")
            if i > 0 or not a.skip_initial_reset:
                run_reset(0, a.dry_run)   # previous bench exited 0 (else we already raised); the script re-checks
            results[arm] = run_arm(a, arm, names)
            if not a.dry_run:
                write_outputs(a, arms, results, f"running ({arm} done)")
            if results[arm].get("problems"):
                raise SuiteError(4, f"arm {arm}: " + "; ".join(results[arm]["problems"]))
        run_reset(0, a.dry_run)
    except SuiteError as e:
        status, code = f"FAILED: {e}", e.code
        log(status)
        if e.code == 4:   # bench exited 0 (DLL drained, Frida detached): leave a clean golden behind
            try:
                run_reset(0, a.dry_run)
            except SuiteError as e2:
                log(f"cleanup reset failed too: {e2}")
    except subprocess.TimeoutExpired as e:
        status, code = f"FAILED: timeout {e.cmd}", 2
        log(status)
    if not a.dry_run:
        write_outputs(a, arms, results, status)
    else:
        log(f"DRY RUN complete: {status}")
    return code


if __name__ == "__main__":
    sys.exit(main())
