#!/usr/bin/env python3
"""Replay recorded cPathPool_SelectTurn calls offline and score agreement with the game.

Input: a `run_probe.py --mode sample` capture made with the turn-input fields
(index, x, keys, mask, entryCount, ret, lcgSeed, rngAfter).

Model of the fast path at 0xc2c980 (build ea-app-10.3.6.0-cl997255):
    best = FLT_MAX; pred = -1
    for i, key in enumerate(keys):
        d = |key - x|                      (float32)
        if best > d and (no mask or mask[i] > 0):
            best = d; pred = 0 if key > x else 1
    if entryCount <= 0 or pred == -1: fallback path (cost compare + RNG jitter)
"""
import argparse
import collections
import json
import struct
import sys

FLT_MAX = struct.unpack("<f", bytes.fromhex("ffff7f7f"))[0]


def f32(v: float) -> float:
    return struct.unpack("<f", struct.pack("<f", v))[0]


RNG_MUL = 0x278DDE6D
RNG_SCALE = struct.unpack("<f", bytes.fromhex("00000030"))[0]  # 2^-31
FALLBACK_FLOOR = struct.unpack("<f", bytes.fromhex("cdcccc3d"))[0]  # 0.1f


def predict_fallback(rec):
    """Cost compare + jitter (0xc2cb11..0xc2cbfb). Returns (pred, predicted_rng_after)."""
    fb = rec.get("fallback")
    if not fb or rec.get("lcgSeed") is None:
        return None, None
    x = f32(rec["x"])
    floor = f32(fb["s74"] + FALLBACK_FLOOR)
    a = max(f32(f32(fb["w0"] * fb["s80"]) * x), floor)   # maxss-style select at 0xc2cb64
    b = max(f32(f32(f32(1.0 - x) * fb["w1"]) * fb["s80"]), floor)
    state = rec["lcgSeed"]
    signed = state - (1 << 32) if state & 0x80000000 else state
    u = f32(f32(float(signed)) * RNG_SCALE)
    score = f32(f32(f32(a + fb["v0"]) - f32(b + fb["v1"])) + f32(fb["s74"] * u))
    return (1 if score < 0 else 0), (state * RNG_MUL) & 0xFFFFFFFF


def predict(rec):
    if rec.get("readError"):
        return None, "read_error"
    if rec.get("entryCount", 0) <= 0:
        pred, _ = predict_fallback(rec)
        return pred, ("fallback" if pred is not None else "fallback_unmodelled")
    keys = rec.get("keys", [])
    if rec.get("items", 0) > len(keys):
        return None, "truncated_items"
    x = f32(rec["x"])
    mask = rec.get("mask") if rec.get("hasMask") else None
    best, pred = FLT_MAX, -1
    for i, k in enumerate(keys):
        k = f32(k)
        d = abs(f32(k - x))
        if best > d and (mask is None or mask[i] > 0):
            best, pred = d, (0 if k > x else 1)
    if pred == -1:
        pred, _ = predict_fallback(rec)
        return pred, ("fallback_all_masked" if pred is not None else "fallback_all_masked_unread")
    return pred, "fast_path"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("capture", help="phase1-probe-sample-*.json")
    ap.add_argument("--show-mismatches", type=int, default=10)
    a = ap.parse_args()

    data = json.load(open(a.capture, encoding="utf-8"))
    recs = data["result"]["samples"].get("cPathPool_SelectTurn", [])
    if not recs or "x" not in recs[0]:
        print("capture has no SelectTurn turn-input fields; re-run run_probe.py --mode sample", file=sys.stderr)
        return 2

    kinds = collections.Counter()
    agree = disagree = 0
    rng_moved = 0
    mismatches = []
    per_index = collections.defaultdict(lambda: [0, 0])
    rng_ok = rng_bad = 0
    by_kind = collections.defaultdict(lambda: [0, 0])
    for r in recs:
        if r.get("lcgSeed") is not None and r.get("rngAfter") is not None and r["lcgSeed"] != r["rngAfter"]:
            rng_moved += 1
        pred, kind = predict(r)
        kinds[kind] += 1
        if kind in ("fallback", "fallback_all_masked") and r.get("rngAfter") is not None:
            _, nxt = predict_fallback(r)
            rng_ok += nxt == r["rngAfter"]
            rng_bad += nxt != r["rngAfter"]
        if pred is None:
            continue
        actual = int(r["ret"], 16)
        ok = pred == actual
        agree += ok
        disagree += not ok
        by_kind[kind][0 if ok else 1] += 1
        per_index[r["index"]][0 if ok else 1] += 1
        if not ok and len(mismatches) < a.show_mismatches:
            mismatches.append({k: r.get(k) for k in ("tMs", "index", "x", "keys", "mask", "ret")} | {"pred": pred})

    scored = agree + disagree
    print(f"calls recorded       : {len(recs)}")
    print(f"path breakdown       : {dict(kinds)}")
    print(f"RNG advanced in      : {rng_moved} calls (fallback path executed)")
    if rng_ok + rng_bad:
        print(f"RNG step model       : {rng_ok}/{rng_ok + rng_bad} next states predicted exactly")
    for kind, (g, b) in sorted(by_kind.items()):
        print(f"{kind:21}: {g}/{g + b} = {100.0 * g / (g + b):.3f}%")
    if scored:
        print(f"overall agreement    : {agree}/{scored} = {100.0 * agree / scored:.3f}% of {len(recs)} calls")
    print("per junction index   : " + ", ".join(f"{hex(i)} {g}/{g + b}" for i, (g, b) in sorted(per_index.items())))
    for m in mismatches:
        print("MISMATCH", json.dumps(m))

    # cVehiclePathPool_DirDecide (0x89ee20): deterministic field comparison.
    dd = [r for r in data["result"]["samples"].get("cVehiclePathPool_DirDecide", []) if "field0" in r]
    if dd:
        ok = 0
        outcomes = collections.Counter()
        for r in dd:
            if r["forcedFlag"]:
                pred, how = r["forcedDir"], "forced"
            elif f32(r["field1"]) > f32(r["field0"]):
                pred, how = 0, "field1>field0"
            elif f32(r["field0"]) > f32(r["field1"]):
                pred, how = 1, "field0>field1"
            else:
                pred, how = 2, "tie"
            outcomes[how] += 1
            ok += pred == int(r["ret"], 16)
        print(f"DirDecide agreement  : {ok}/{len(dd)} = {100.0 * ok / len(dd):.3f}%  {dict(outcomes)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
