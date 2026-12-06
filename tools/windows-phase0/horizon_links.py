#!/usr/bin/env python3
"""Reads the `horizon links (drain)` lines of a sim-runtime log (§36.27) and
compares the ON blocks with the OFF blocks of one run, link by link.

Each row is one link direction with the run totals of every car sample on it
(one sample per car per car sub-step), separately for the ON and the OFF
blocks:

  horizon links (drain): l=123 d=0 on: n=.. v_mm=.. q=.. n_free=.. q_free=.. ; off: n=.. ...

Per link direction and phase:
  speed       = v_mm / n / 1000          (metres per time unit, all cars)
  rel         = q / n / 65536            (v / vmax, all cars)
  free_rel    = q_free / n_free / 65536  (v / vmax, free cars only)
  occupancy   = n / car sub-steps of the phase  (mean cars on the link direction)

The sampler runs once per car per car SUB-STEP, so a phase with the car-step
split has two samples per car per frame. The occupancy therefore divides by
the sub-steps of the phase, read from the `car_step alt (drain)` line
(§36.27); without that line it divides by the frames (one sub-step per frame
at dt <= 0.1). --per-frame ON,OFF sets the sub-steps per frame by hand (for
--against with a split run). Note: in a split phase the samples are also
taken at the half step, so flag-based values (free_rel, the group shares) mix
the treatment with the sampling step; `speed` does not depend on flags.

A link direction is used when both phases have at least --min-n samples (and
--min-free free samples for free_rel) and, with --occ-tol, the two
occupancies differ by at most that fraction. The result is the median of the
per-link ratios ON / OFF, with a bootstrap interval over the links.

Usage:
  horizon_links.py LOG [--metric speed|rel|free_rel] [--min-n N] [--min-free N]
                       [--occ-tol 0.2] [--fast FILE] [--lengths FILE] [--per-frame ON,OFF]
  horizon_links.py LOG --against LOG2 [...]     (two runs, LOG / LOG2, link by link)
  horizon_links.py --self-test

--fast FILE     lines `link dir`: only these link directions (the fast band).
--lengths FILE  lines `link length_m`: adds the ratio by length class.
"""
import argparse
import math
import random
import re
import sys

ROW = re.compile(r"horizon links \((drain|kill switch)\):\s+l=(\d+)\s+d=(\d+)\s+on:(.*?);\s*off:(.*)")
KV = re.compile(r"(\w+)=(-?\d+)")
FRAMES = re.compile(r"horizon groups \((drain|kill switch)\):.*?alt_on_frames=(\d+)\s+alt_off_frames=(\d+)")
# Sub-steps (original slot-37 calls) per phase: the number of sampler passes.
ALT = re.compile(
    r"car_step alt \((drain|kill switch)\):.*?on: frames=(\d+) step_us=\d+ substeps=(\d+) ; "
    r"off: frames=(\d+) step_us=\d+ substeps=(\d+)"
)
# A run without alternation: every frame is in the ON slot.
FRAMES_PLAIN = re.compile(r"horizon groups \((drain|kill switch)\):\s+frames=(\d+)\b")

METRICS = {
    "speed": ("v_mm", "n", 1e-3),
    "rel": ("q", "n", 1.0 / 65536),
    "free_rel": ("q_free", "n_free", 1.0 / 65536),
}
BINS = [(0, 100), (100, 150), (150, 200), (200, 300), (300, 1e9)]


def parse(lines, when="drain"):
    """(rows, passes): `passes` = the sampler passes of the ON and the OFF
    phase (car sub-steps when the log has the `car_step alt` line, else
    frames)."""
    rows = {}
    frames = None
    steps = None
    for ln in lines:
        m = ROW.search(ln)
        if m and m.group(1) == when:
            on = {k: int(v) for k, v in KV.findall(m.group(4))}
            off = {k: int(v) for k, v in KV.findall(m.group(5))}
            rows[(int(m.group(2)), int(m.group(3)))] = (on, off)
            continue
        f = ALT.search(ln)
        if f and f.group(1) == when:
            steps = (int(f.group(3)), int(f.group(5)))
            continue
        f = FRAMES.search(ln)
        if f and f.group(1) == when:
            frames = (int(f.group(2)), int(f.group(3)))
            continue
        f = FRAMES_PLAIN.search(ln)
        if f and f.group(1) == when and frames is None:
            frames = (int(f.group(2)), 0)
    if steps and frames and min(steps) > 0:
        return rows, steps
    return rows, frames


def value(kv, metric):
    num, den, scale = METRICS[metric]
    if kv.get(den, 0) <= 0:
        return None
    return kv.get(num, 0) / kv[den] * scale


def median(xs):
    s = sorted(xs)
    n = len(s)
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def quantile(xs, p):
    s = sorted(xs)
    i = p * (len(s) - 1)
    lo, hi = int(math.floor(i)), int(math.ceil(i))
    return s[lo] + (s[hi] - s[lo]) * (i - lo)


def summary(ratios, weights, seed=1):
    """median, IQR, bootstrap 95 % interval of the median, share above 1,
    and the weighted mean of the log ratios (as a ratio)."""
    rnd = random.Random(seed)
    n = len(ratios)
    boots = []
    for _ in range(2000):
        boots.append(median([ratios[rnd.randrange(n)] for _ in range(n)]))
    wsum = sum(weights)
    wmean = math.exp(sum(w * math.log(r) for r, w in zip(ratios, weights)) / wsum)
    return {
        "n": n,
        "median": median(ratios),
        "iqr": (quantile(ratios, 0.25), quantile(ratios, 0.75)),
        "ci": (quantile(boots, 0.025), quantile(boots, 0.975)),
        "above": sum(r > 1 for r in ratios) / n,
        "wmean": wmean,
    }


def line(label, s):
    return (
        f"{label}: {s['n']} link directions, median ON/OFF {s['median']:.4f} "
        f"(95 % {s['ci'][0]:.4f}-{s['ci'][1]:.4f}; IQR {s['iqr'][0]:.3f}-{s['iqr'][1]:.3f}), "
        f"ON faster on {100 * s['above']:.0f} %, sample-weighted {s['wmean']:.4f}"
    )


def analyse(rows, frames, metric, min_n, min_free, occ_tol, fast=None, lengths=None, out=sys.stdout):
    used = []
    reasons = {"not fast": 0, "few samples": 0, "few free": 0, "occupancy": 0, "no value": 0}
    for key, (on, off) in sorted(rows.items()):
        if fast is not None and key not in fast:
            reasons["not fast"] += 1
            continue
        if min(on.get("n", 0), off.get("n", 0)) < min_n:
            reasons["few samples"] += 1
            continue
        if metric == "free_rel" and min(on.get("n_free", 0), off.get("n_free", 0)) < min_free:
            reasons["few free"] += 1
            continue
        if occ_tol is not None and frames and min(frames) > 0:
            o_on, o_off = on["n"] / frames[0], off["n"] / frames[1]
            if abs(o_on - o_off) > occ_tol * max(o_on, o_off):
                reasons["occupancy"] += 1
                continue
        a, b = value(on, metric), value(off, metric)
        if not a or not b or a <= 0 or b <= 0:
            reasons["no value"] += 1
            continue
        den = METRICS[metric][1]
        used.append((key, a / b, min(on[den], off[den])))
    print(f"metric {metric}; rows {len(rows)}; sampler passes ON/OFF {frames}; left out: {reasons}", file=out)
    if len(used) < 3:
        print("too few link directions", file=out)
        return None
    res = {"all": summary([u[1] for u in used], [u[2] for u in used])}
    print(line("all", res["all"]), file=out)
    if lengths:
        for lo, hi in BINS:
            sub = [u for u in used if u[0][0] in lengths and lo <= lengths[u[0][0]] < hi]
            if len(sub) >= 3:
                label = f"{lo}-{hi} m" if hi < 1e9 else f">= {lo} m"
                res[label] = summary([u[1] for u in sub], [u[2] for u in sub])
                print(line(label, res[label]), file=out)
        for label, pick in (("< 150 m", lambda m: m < 150), (">= 300 m", lambda m: m >= 300)):
            sub = [u for u in used if u[0][0] in lengths and pick(lengths[u[0][0]])]
            if len(sub) >= 3:
                res[label] = summary([u[1] for u in sub], [u[2] for u in sub])
                print(line(label, res[label]), file=out)
    return res


def total_rows(rows):
    """Each row's ON and OFF totals added: (totals, zeros)."""
    out = {}
    for key, (on, off) in rows.items():
        kv = {}
        for k in set(on) | set(off):
            kv[k] = on.get(k, 0) + off.get(k, 0)
        out[key] = kv
    return out


def against(rows_a, frames_a, rows_b, frames_b):
    """Rows for a comparison of two RUNS: the whole run A in the ON slot and
    the whole run B in the OFF slot (so the result reads A / B)."""
    ta, tb = total_rows(rows_a), total_rows(rows_b)
    rows = {k: (ta[k], tb[k]) for k in ta if k in tb}
    fa = sum(frames_a) if frames_a else 0
    fb = sum(frames_b) if frames_b else 0
    return rows, ((fa, fb) if fa and fb else None)


def scale(frames, per_frame):
    """`frames` times the sub-steps per frame given as `ON,OFF`."""
    a, b = (float(x) for x in per_frame.split(","))
    return (int(round(frames[0] * a)), int(round(frames[1] * b)))


def read_pairs(path):
    out = set()
    with open(path, encoding="utf-8") as f:
        for ln in f:
            p = ln.split()
            if len(p) >= 2 and p[0].isdigit():
                out.add((int(p[0]), int(p[1])))
    return out


def read_lengths(path):
    out = {}
    with open(path, encoding="utf-8") as f:
        for ln in f:
            p = ln.split()
            if len(p) >= 2 and p[0].isdigit():
                out[int(p[0])] = float(p[1])
    return out


def self_test():
    import io

    rnd = random.Random(3)
    lines = ["x horizon groups (drain): frames=13000 invalid=0 links_calls=1 x87=0 refreshes=1 gate=off sampler=sample-only alt_on_frames=6500 alt_off_frames=6500"]
    lengths = {}
    for link in range(300):
        lengths[link] = 60 + 2 * link
        gain = 1.06 if lengths[link] < 150 else 1.0
        for d in (0, 1):
            n = 20000 + rnd.randrange(5000)
            sp_off = 300 * (1 + rnd.gauss(0, 0.2))
            sp_on = sp_off * gain * (1 + rnd.gauss(0, 0.01))
            nf = n // 5
            lines.append(
                f"x horizon links (drain): l={link} d={d} on: n={n} v_mm={int(n * sp_on * 1000)} q={int(n * 0.3 * 65536)} "
                f"n_free={nf} q_free={int(nf * 0.5 * gain * 65536)} ; off: n={n} v_mm={int(n * sp_off * 1000)} "
                f"q={int(n * 0.3 * 65536)} n_free={nf} q_free={int(nf * 0.5 * 65536)}"
            )
    lines.append("x horizon links (drain): l=999 d=0 on: n=5 v_mm=1 q=1 n_free=0 q_free=0 ; off: n=0 v_mm=0 q=0 n_free=0 q_free=0")
    rows, frames = parse(lines)
    assert len(rows) == 601 and frames == (6500, 6500)
    buf = io.StringIO()
    r = analyse(rows, frames, "speed", 1000, 200, 0.2, None, lengths, buf)
    assert r["all"]["n"] == 600
    assert abs(r["< 150 m"]["median"] - 1.06) < 0.01, r["< 150 m"]
    assert abs(r[">= 300 m"]["median"] - 1.0) < 0.01, r[">= 300 m"]
    r = analyse(rows, frames, "free_rel", 1000, 200, 0.2, {(0, 0), (1, 0), (2, 1), (200, 0)}, None, buf)
    assert r["all"]["n"] == 4 and abs(r["all"]["median"] - 1.06) < 0.031
    # Two runs without alternation: every sample is in the ON slot.
    plain = ["x horizon groups (drain): frames=13000 invalid=0 links_calls=1 x87=0 refreshes=1 gate=off sampler=sample-only"]
    fast = ["x horizon groups (drain): frames=13000 invalid=0 links_calls=1 x87=0 refreshes=1 gate=off sampler=sample-only"]
    for link in range(50):
        n = 30000
        zero = "off: n=0 v_mm=0 q=0 n_free=0 q_free=0"
        plain.append(f"x horizon links (drain): l={link} d=0 on: n={n} v_mm={n * 300_000} q=1 n_free=1 q_free=1 ; {zero}")
        fast.append(f"x horizon links (drain): l={link} d=0 on: n={n} v_mm={n * 309_000} q=1 n_free=1 q_free=1 ; {zero}")
    ra, fa = parse(fast)
    rb, fb = parse(plain)
    assert fa == (13000, 0)
    rows2, frames2 = against(ra, fa, rb, fb)
    assert frames2 == (13000, 13000)
    r = analyse(rows2, frames2, "speed", 1000, 200, 0.2, None, None, buf)
    assert r["all"]["n"] == 50 and abs(r["all"]["median"] - 1.03) < 1e-6
    # A split phase: two samples per car per frame. With the `car_step alt`
    # line the occupancy is per sub-step and the links stay matched; without
    # it they would all fail the match.
    split = [lines[0]]
    for link in range(40):
        split.append(
            f"x horizon links (drain): l={link} d=0 on: n=60000 v_mm={60000 * 303_000} q=1 n_free=1 q_free=1 ; "
            f"off: n=30000 v_mm={30000 * 300_000} q=1 n_free=1 q_free=1"
        )
    rs, fs = parse(split)
    assert fs == (6500, 6500)
    assert analyse(rs, fs, "speed", 1000, 200, 0.2, None, None, buf) is None
    split.append(
        "x car_step alt (drain): block 15 min phase 1; on: frames=6500 step_us=1 substeps=13000 ; "
        "off: frames=6500 step_us=1 substeps=6500 ; switches=44 unreadable=0"
    )
    rs, fs = parse(split)
    assert fs == (13000, 6500)
    r = analyse(rs, fs, "speed", 1000, 200, 0.2, None, None, buf)
    assert r["all"]["n"] == 40 and abs(r["all"]["median"] - 1.01) < 1e-6
    assert scale((6500, 6500), "2,1") == (13000, 6500)
    print("self-test ok")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log", nargs="?")
    ap.add_argument("--metric", choices=sorted(METRICS), default="speed")
    ap.add_argument("--min-n", type=int, default=2000)
    ap.add_argument("--min-free", type=int, default=300)
    ap.add_argument("--occ-tol", type=float, default=0.2)
    ap.add_argument("--no-occ", action="store_true", help="do not match the occupancy")
    ap.add_argument("--fast")
    ap.add_argument("--lengths")
    ap.add_argument("--when", choices=["drain", "kill switch"], default="drain")
    ap.add_argument("--against", metavar="LOG2",
                    help="compare the whole run LOG with the whole run LOG2 (LOG / LOG2), link by link")
    ap.add_argument("--per-frame", metavar="ON,OFF",
                    help="car sub-steps per frame of the two slots, when the log has no `car_step alt` line")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        self_test()
        return
    if not a.log:
        ap.error("LOG is required")
    with open(a.log, encoding="utf-8", errors="replace") as f:
        rows, frames = parse(f, a.when)
    if a.against:
        with open(a.against, encoding="utf-8", errors="replace") as f:
            rows_b, frames_b = parse(f, a.when)
        rows, frames = against(rows, frames, rows_b, frames_b)
        print("two runs: the first log is the numerator")
    if a.per_frame and frames:
        frames = scale(frames, a.per_frame)
    analyse(
        rows,
        frames,
        a.metric,
        a.min_n,
        a.min_free,
        None if a.no_occ else a.occ_tol,
        read_pairs(a.fast) if a.fast else None,
        read_lengths(a.lengths) if a.lengths else None,
    )


if __name__ == "__main__":
    main()
