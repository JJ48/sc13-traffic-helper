#!/usr/bin/env python3
"""Reads the `horizon groups` lines of a sim-runtime log (§36.25) and gives the
effect of each braking-reach reader on the speed of the cars it was applied to,
inside one run.

Group of a car: g = transIdx & 7.
  bit 0: the curve reader (or `all`) applies
  bit 1: the stop-line reader applies
  bit 2: replicate (no treatment)

For a metric y_g = ln(metric of group g) the seven contrasts over the eight
groups are computed per hour. A contrast that holds a treatment bit and no
replicate bit is an effect; every contrast that holds the replicate bit is
noise (it would be zero without noise or index bias). The noise contrasts give
the standard error of the effects inside the same run.

Usage:
  horizon_groups.py LOG [--mode factorial|all|aa|alt] [--phase all|on|off] [--from HH] [--to HH]
  (HH = the game hour of the line's first minute: `game min 28800 -> 28860` is hour 7.
   The first hourly line of a run also holds the frames before its hour.)
  horizon_groups.py --self-test
"""
import argparse
import math
import re
import sys
from collections import defaultdict

# `horizon groups hour (game min A -> B): g=3 n=...` and
# `horizon groups (drain): g=3 n=...` (§36.25). A is the absolute game
# minute of the tick counter: the line for 07:00 reads `game min 28800 ->
# 28860`. The hour key is ((A + MINUTE_OFFSET) % 1440) // 60.
MINUTE_OFFSET = 420
LINE = re.compile(
    r"horizon groups (?:hour \(game min (\d+) -> (\d+)\)|\((drain|kill switch)\)):"
    r"\s+g=(\d)\b(?:\s+b=(on|off)\b)?(.*)"
)
KV = re.compile(r"(\w+)=(-?\d+)")

METRICS = {
    # name: (numerator key, denominator key, scale)
    "speed (m/unit)": ("v_mm", "n", 1e-3),
    "rel speed": ("q", "n", 1.0 / 65536),
    "free rel speed": ("q_free", "n_free", 1.0 / 65536),
    "free share": ("n_free", "n", 1.0),
    "stop share": ("stop", "n", 1.0),
    "lead share": ("lead", "n", 1.0),
    "line share": ("line", "n", 1.0),
    "wait share": ("wait", "n", 1.0),
    "below share of free": ("below", "n_free", 1.0),
}


def parse_phases(lines, offset=MINUTE_OFFSET):
    """{phase: {hour_from: {g: {key: int}}}} and {phase: drain totals}. The
    phase is "on" / "off" for lines with `b=` (§36.27 alternation), else
    "all"."""
    hours = defaultdict(lambda: defaultdict(dict))
    drain = defaultdict(dict)
    for ln in lines:
        m = LINE.search(ln)
        if not m:
            continue
        g = int(m.group(4))
        ph = m.group(5) or "all"
        kv = {k: int(v) for k, v in KV.findall(m.group(6))}
        if m.group(1) is not None:
            hours[ph][((int(m.group(1)) + offset) % 1440) // 60][g] = kv
        elif m.group(3) == "drain":
            drain[ph][g] = kv
    return {p: dict(h) for p, h in hours.items()}, {p: dict(d) for p, d in drain.items()}


def merge_phases(a, b):
    """The sum of two {hour: {g: {key: int}}} tables (ON + OFF blocks)."""
    out = {}
    for h in set(a) | set(b):
        out[h] = {}
        for g in set(a.get(h, {})) | set(b.get(h, {})):
            kv = defaultdict(int)
            for src in (a, b):
                for k, v in src.get(h, {}).get(g, {}).items():
                    kv[k] += v
            out[h][g] = dict(kv)
    return out


def parse(lines, offset=MINUTE_OFFSET, phase="all"):
    """{hour_from: {g: {key: int}}} for the hourly lines, and the drain
    totals, of one phase ("all" = a run without alternation, or ON + OFF)."""
    hours, drain = parse_phases(lines, offset)
    if phase == "all" and "all" not in hours and ("on" in hours or "off" in hours):
        return merge_phases(hours.get("on", {}), hours.get("off", {})), {}
    return hours.get(phase, {}), drain.get(phase, {})


def analyse_alt(on, off, h_from, h_to, out=sys.stdout):
    """ON blocks against OFF blocks of one run, all groups together: per
    metric the mean over the hours of ln(ON / OFF), with a standard error
    from the spread over the hours (each hour holds blocks of both phases)."""
    use = sorted(h for h in on if h in off and h_from <= h < h_to and len(on[h]) == 8 and len(off[h]) == 8)
    if len(use) < 2:
        print("fewer than two complete hours with both phases", file=out)
        return {}
    res = {}
    print(f"window {h_from:02d}-{h_to:02d}, {len(use)} hours, ON blocks against OFF blocks (all groups)", file=out)
    n_on = sum(on[h][g].get("n", 0) for h in use for g in range(8))
    n_off = sum(off[h][g].get("n", 0) for h in use for g in range(8))
    if n_off > 0 and not 0.67 <= n_on / n_off <= 1.5:
        # One sample per car per car SUB-STEP: a phase with the car-step split
        # has twice the samples, each taken at the half step.
        print(
            f"WARNING: samples ON/OFF = {n_on / n_off:.2f}. The phases differ in car sub-steps per frame, so their "
            "samples are taken at different steps: the shares (free, stop, lead, line, below) and the values that "
            "depend on them mix the treatment with the sampling step. Use horizon_links.py (metric speed) and the "
            "bench blocks for such a run.",
            file=out,
        )
    for name in METRICS:
        logs = []
        tot = {"on": defaultdict(int), "off": defaultdict(int)}
        for h in use:
            v = {}
            for ph, tab in (("on", on), ("off", off)):
                kv = defaultdict(int)
                for g in range(8):
                    for k, x in tab[h][g].items():
                        kv[k] += x
                        tot[ph][k] += x
                v[ph] = metric(kv, name)
            if v["on"] and v["off"] and v["on"] > 0 and v["off"] > 0:
                logs.append(math.log(v["on"] / v["off"]))
        if len(logs) < 2:
            continue
        mean = sum(logs) / len(logs)
        sd = math.sqrt(sum((x - mean) ** 2 for x in logs) / (len(logs) - 1))
        se = sd / math.sqrt(len(logs))
        lv_on, lv_off = metric(tot["on"], name), metric(tot["off"], name)
        res[name] = {
            "effect_pct": 100 * (math.exp(mean) - 1),
            "se_pct": 100 * se,
            "z": mean / se if se > 0 else float("nan"),
            "hours": len(logs),
            "on": lv_on,
            "off": lv_off,
        }
        r = res[name]
        print(
            f"- {name}: ON/OFF {r['effect_pct']:+.2f}% (se {r['se_pct']:.2f}%, z {r['z']:+.1f}, {r['hours']} hours)"
            f" | ON {lv_on:.4g} OFF {lv_off:.4g}",
            file=out,
        )
    return res


def metric(kv, name):
    num, den, scale = METRICS[name]
    if kv.get(den, 0) <= 0:
        return None
    return kv.get(num, 0) / kv[den] * scale


def contrasts(y):
    """The seven contrasts of eight values: {mask: half-difference}."""
    out = {}
    for mask in range(1, 8):
        s = 0.0
        for g in range(8):
            sign = -1 if bin(g & mask).count("1") % 2 == 0 else 1
            # sign = +1 when the product of the mask's bits is "odd" parity:
            # for a single bit, +1 = the bit is set.
            s += sign * y[g]
        out[mask] = s / 8.0
    return out


def split(mode):
    """(effect masks with names, noise masks) for a mode."""
    if mode == "factorial":
        return {1: "curve", 2: "stopline", 3: "curve x stopline"}, [4, 5, 6, 7]
    if mode == "all":
        return {1: "all readers"}, [2, 3, 4, 5, 6, 7]
    return {}, [1, 2, 3, 4, 5, 6, 7]


def analyse(hours, mode, h_from, h_to, out=sys.stdout):
    eff_names, noise = split(mode)
    use = sorted(h for h in hours if h_from <= h < h_to and len(hours[h]) == 8)
    if not use:
        print("no complete hours in the window", file=out)
        return {}
    result = {}
    for name in METRICS:
        per_hour = {}
        for h in use:
            vals = [metric(hours[h][g], name) for g in range(8)]
            if any(v is None or v <= 0 for v in vals):
                continue
            per_hour[h] = contrasts([math.log(v) for v in vals])
        if not per_hour:
            continue
        nh = len(per_hour)
        var = sum(c[m] ** 2 for c in per_hour.values() for m in noise) / (nh * len(noise))
        se_hour = math.sqrt(var)
        se = se_hour / math.sqrt(nh)
        # day totals for the level
        tot = [defaultdict(int) for _ in range(8)]
        for h in per_hour:
            for g in range(8):
                for k, v in hours[h][g].items():
                    tot[g][k] += v
        level = [metric(tot[g], name) for g in range(8)]
        row = {"hours": nh, "se_pct": 200 * se, "level": level, "effects": {}}
        for mask, label in eff_names.items():
            e = sum(c[mask] for c in per_hour.values()) / nh
            row["effects"][label] = (100 * (math.exp(2 * e) - 1), e / se if se > 0 else float("nan"))
        row["noise_rms_pct"] = 200 * se_hour
        result[name] = row
    print(f"window {h_from:02d}-{h_to:02d}, {len(use)} hours, mode {mode}", file=out)
    print("effect = treated / untreated - 1 in percent (z from the replicate contrasts of the same run)", file=out)
    for name, row in result.items():
        lv = " ".join(f"{v:.4g}" for v in row["level"])
        eff = "; ".join(f"{k} {v[0]:+.2f}% (z {v[1]:+.1f})" for k, v in row["effects"].items())
        print(f"- {name}: {eff or 'no treatment'} | se {row['se_pct']:.2f}% | groups 0..7: {lv}", file=out)
    return result


def self_test():
    import io
    import random

    rnd = random.Random(7)
    lines = []
    for h in range(6, 17):
        for g in range(8):
            gain = 1.0 + (0.03 if g & 1 else 0.0) + (0.01 if g & 2 else 0.0)
            n = 1_000_000 + rnd.randrange(50_000)
            rel = 0.6 * gain * (1 + rnd.gauss(0, 0.002))
            n_free = int(n * 0.4)
            lines.append(
                f"[x] horizon groups hour (game min {28800 + (h - 7) * 60} -> {28860 + (h - 7) * 60}): g={g} n={n} v_mm={int(n * rel * 30000)} "
                f"q={int(n * rel * 65536)} n_free={n_free} q_free={int(n_free * 0.9 * gain * 65536)} "
                f"stop={n // 10} lead={n // 5} line={n // 20} wait={n // 50} below={n_free // 8}"
            )
    lines.append("[x] horizon groups hour (game min 28740 -> 28800): frames=1 invalid=0 links_calls=5 x87=0 refreshes=1 gate=on sampler=sample-only")
    lines.append("[x] horizon groups (drain): g=0 n=5 v_mm=1 q=1 n_free=1 q_free=1 stop=0 lead=0 line=0 wait=0 below=0")
    hours, dr = parse(lines)
    assert dr == {0: {"n": 5, "v_mm": 1, "q": 1, "n_free": 1, "q_free": 1, "stop": 0, "lead": 0, "line": 0, "wait": 0, "below": 0}}
    assert len(hours) == 11 and all(len(v) == 8 for v in hours.values())
    buf = io.StringIO()
    r = analyse(hours, "factorial", 6, 17, buf)
    c = r["rel speed"]["effects"]
    assert abs(c["curve"][0] - 3.0) < 0.3, c
    assert abs(c["stopline"][0] - 1.0) < 0.3, c
    assert abs(c["curve x stopline"][0]) < 0.3, c
    f = r["free rel speed"]["effects"]
    assert abs(f["curve"][0] - 2.96) < 0.1 and abs(f["stopline"][0] - 0.98) < 0.1, f
    assert abs(r["stop share"]["effects"]["curve"][0]) < 0.5
    r = analyse(hours, "aa", 6, 17, buf)
    assert r["rel speed"]["effects"] == {}
    # §36.27: ON / OFF blocks, the ON blocks 3 % faster for every group.
    alt = []
    for h in range(7, 17):
        for g in range(8):
            for ph, gain in (("on", 1.03), ("off", 1.0)):
                n = 500_000 + rnd.randrange(20_000)
                rel = 0.6 * gain * (1 + rnd.gauss(0, 0.004))
                nf = n // 5
                alt.append(
                    f"[x] horizon groups hour (game min {28800 + (h - 7) * 60} -> {28860 + (h - 7) * 60}): g={g} b={ph} "
                    f"n={n} v_mm={int(n * rel * 30000)} q={int(n * rel * 65536)} n_free={nf} "
                    f"q_free={int(nf * 0.9 * gain * 65536)} stop={n // 10} lead={n // 5} line={n // 20} wait={n // 50} below={nf // 8}"
                )
    ph, _ = parse_phases(alt)
    assert set(ph) == {"on", "off"} and len(ph["on"]) == 10
    r = analyse_alt(ph["on"], ph["off"], 7, 17, buf)
    assert abs(r["rel speed"]["effect_pct"] - 3.0) < 0.4, r["rel speed"]
    assert abs(r["free rel speed"]["effect_pct"] - 3.0) < 0.1, r["free rel speed"]
    assert abs(r["stop share"]["effect_pct"]) < 0.5
    both, _ = parse(alt)  # ON + OFF summed
    assert both[7][0]["n"] == ph["on"][7][0]["n"] + ph["off"][7][0]["n"]
    only_on, _ = parse(alt, phase="on")
    assert only_on[7][0] == ph["on"][7][0]
    print("self-test ok")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log", nargs="?")
    ap.add_argument("--mode", choices=["factorial", "all", "aa", "alt"], default="factorial",
                    help="alt = ON blocks against OFF blocks (§36.27), all groups together")
    ap.add_argument("--phase", choices=["all", "on", "off"], default="all",
                    help="for the group modes of a run with alternation: which blocks to use")
    ap.add_argument("--from", dest="h_from", type=int, default=6)
    ap.add_argument("--to", dest="h_to", type=int, default=17)
    ap.add_argument("--minute-offset", type=int, default=MINUTE_OFFSET,
                    help="added to the line's first game minute before the hour is taken (default 420)")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        self_test()
        return
    if not a.log:
        ap.error("LOG is required")
    with open(a.log, encoding="utf-8", errors="replace") as f:
        text = f.readlines()
    if a.mode == "alt":
        ph, _ = parse_phases(text, a.minute_offset)
        if "on" not in ph or "off" not in ph:
            print("no `b=on` / `b=off` lines: the run has no alternation")
            return
        print("hours found:", " ".join(f"{h:02d}" for h in sorted(ph["on"])))
        analyse_alt(ph["on"], ph["off"], a.h_from, a.h_to)
        return
    hours, drain = parse(text, a.minute_offset, a.phase)
    print("hours found:", " ".join(f"{h:02d}" for h in sorted(hours)), f"(phase {a.phase})")
    analyse(hours, a.mode, a.h_from, a.h_to)
    if drain:
        print(f"drain totals present for {len(drain)} groups")


if __name__ == "__main__":
    main()
