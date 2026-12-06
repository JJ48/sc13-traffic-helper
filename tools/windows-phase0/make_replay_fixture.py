#!/usr/bin/env python3
"""Convert a `run_probe.py --mode sample` capture into a compact, sanitized replay fixture.

The fixture keeps only the decision inputs and outputs of
`cPathPool_SelectTurn` (0xc2c980) and `cVehiclePathPool_DirDecide` (0x89ee20):
no pointers, addresses, thread ids or timestamps. Every float is stored as its
IEEE-754 bit pattern (u32) so the Rust replay test is bit-exact.

Schema (version 1):
{
  "version": 1, "build": "<profile>", "source": "<capture name>",
  "select_turn": [
    {"x": u32, "entry_count": i32, "keys": [u32], "mask": [i32] | null,
     "fallback": {"w0","w1","s80","s74","v0","v1": u32} | null,
     "rng_before": u32, "rng_after": u32, "ret": u32}
  ],
  "dir_decide": [{"forced_flag": u8, "forced_dir": i32, "f0": u32, "f1": u32, "ret": u32}]
}
"""
import argparse
import json
import struct
import sys


def fbits(v: float) -> int:
    return struct.unpack("<I", struct.pack("<f", v))[0]


def convert(capture: dict, stride: int) -> dict:
    samples = capture["result"]["samples"]
    out_st, skipped = [], 0
    fallback_seen = 0
    for r in samples.get("cPathPool_SelectTurn", []):
        if "x" not in r or r.get("readError") or r.get("items", 0) > len(r.get("keys", [])):
            skipped += 1
            continue
        fb = r.get("fallback")
        is_fallback = r.get("entryCount", 0) <= 0
        if is_fallback:
            fallback_seen += 1
            if stride > 1 and fallback_seen % stride:
                continue
        out_st.append({
            "x": r["xBits"],
            "entry_count": r["entryCount"],
            "keys": [fbits(k) for k in r.get("keys", [])],
            "mask": r["mask"] if r.get("hasMask") else None,
            "fallback": {k: fbits(fb[k]) for k in ("w0", "w1", "s80", "s74", "v0", "v1")} if fb else None,
            "rng_before": r["lcgSeed"],
            "rng_after": r["rngAfter"],
            "ret": int(r["ret"], 16),
        })
    out_dd = []
    for r in samples.get("cVehiclePathPool_DirDecide", []):
        if "field0" not in r:
            continue
        out_dd.append({
            "forced_flag": r["forcedFlag"],
            "forced_dir": r["forcedDir"],
            "f0": fbits(r["field0"]),
            "f1": fbits(r["field1"]),
            "ret": int(r["ret"], 16),
        })
    return {
        "version": 1,
        "build": capture.get("profile", "unknown"),
        "select_turn": out_st,
        "dir_decide": out_dd,
        "_skipped_unreadable": skipped,
        "_fallback_stride": stride,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("capture")
    ap.add_argument("out")
    ap.add_argument("--source", required=True, help="human label, e.g. riverbend-100k")
    ap.add_argument("--fallback-stride", type=int, default=1,
                    help="keep every Nth fallback-path call (fast-path and masked calls are always kept)")
    a = ap.parse_args()
    fx = convert(json.load(open(a.capture, encoding="utf-8")), a.fallback_stride)
    fx["source"] = a.source
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(fx, f, separators=(",", ":"))
        f.write("\n")
    print(f"{a.out}: {len(fx['select_turn'])} SelectTurn, {len(fx['dir_decide'])} DirDecide, "
          f"skipped {fx['_skipped_unreadable']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
