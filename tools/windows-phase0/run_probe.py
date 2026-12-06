#!/usr/bin/env python3
"""
Phase 1 Read-Only Frida Probe Runner for SimCity (2013) Windows Retail.

Verifies SimCity.exe SHA-256 before attaching, runs a bounded capture window,
always detaches cleanly on completion or Ctrl+C, and writes JSON output.
"""

import argparse
import datetime as dt
import hashlib
import json
import pathlib
import sys
import time

import sc13probe

EXPECTED_RETAIL_SHA256 = (
    "2b0aff527baa3aa536aca6c68332c208d1dbd904695f0f985d17d56b128d48ab"
)

VERIFIED_PROFILES = {
    # OpenSCP RE docs baseline retail build
    EXPECTED_RETAIL_SHA256: {
        "name": "openscp-retail-2b0aff52",
        "targets": [
            {"name": "cTransportVehicle_LazySync",  "va": 0x0083b530, "group": "topology",   "confidence": "3-star"},
            {"name": "cTransportPipe_DtUpdate",     "va": 0x0075fdc0, "group": "pipe",       "confidence": "2-star"},
            {"name": "cTransportSignal_DtUpdate",   "va": 0x0074f6c0, "group": "signal",     "confidence": "2-star"},
            {"name": "cPathPool_Propagate",         "va": 0x00c25ed0, "group": "pathpool",   "confidence": "2-star"},
            {"name": "cPathPool_SelectTurn",        "va": 0x00c26410, "group": "pathpool",   "confidence": "2-star"},
            {"name": "cVehiclePathPool_DirDecide",  "va": 0x00896240, "group": "pathpool",   "confidence": "2-star"},
            {"name": "cTransportPipe_EnterEdge",    "va": 0x0075f3f0, "group": "lifecycle",  "confidence": "3-star"},
            {"name": "cTransportPipe_LeaveEdge",    "va": 0x0075cc60, "group": "lifecycle",  "confidence": "3-star"},
            {"name": "cVehicle_ArriveUnload",       "va": 0x00727ca0, "group": "lifecycle",  "confidence": "2-star"},
            {"name": "cZoningGame_ParcelIndexInit", "va": 0x0085b040, "group": "zoning_4km", "confidence": "3-star"},
        ],
    },
    # EA App retail 10.3.6.0 (Changelist 997255, built 2026-04-24) — RTTI/vtable & disassembly verified
    "4e5f136a7bf58a52c4b97ed9c9a615a118d4a696e13aa8caa6a0a51fd4516d35": {
        "name": "ea-app-10.3.6.0-cl997255",
        "targets": [
            {"name": "cTransportVehicle_LazySync",  "va": 0x0083e5a0, "group": "topology",   "confidence": "3-star"},
            {"name": "cTransportPipe_DtUpdate",     "va": 0x007620a0, "group": "pipe",       "confidence": "3-star"},
            {"name": "cTransportSignal_DtUpdate",   "va": 0x007518a0, "group": "signal",     "confidence": "3-star"},
            {"name": "cPathPool_Propagate",         "va": 0x00c2c440, "group": "pathpool",   "confidence": "3-star"},
            {"name": "cPathPool_SelectTurn",        "va": 0x00c2c980, "group": "pathpool",   "confidence": "3-star"},
            {"name": "cVehiclePathPool_DirDecide",  "va": 0x0089ee20, "group": "pathpool",   "confidence": "3-star"},
            {"name": "cTransportPipe_EnterEdge",    "va": 0x007616d0, "group": "lifecycle",  "confidence": "3-star"},
            {"name": "cTransportPipe_LeaveEdge",    "va": 0x0075ef40, "group": "lifecycle",  "confidence": "3-star"},
            {"name": "cVehicle_ArriveUnload",       "va": 0x00729ed0, "group": "lifecycle",  "confidence": "3-star"},
            {"name": "cZoningGame_ParcelIndexInit", "va": 0x00860840, "group": "zoning_4km", "confidence": "3-star"},
        ],
    },
}


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run read-only Phase 1 Frida transport/zoning probe on SimCity.exe"
    )
    parser.add_argument(
        "--exe",
        required=True,
        type=pathlib.Path,
        help="Path to retail SimCity.exe (used for SHA-256 verification before attach)",
    )
    parser.add_argument(
        "--mode",
        choices=["verify", "counts", "sample"],
        default="counts",
        help="'verify' = zero-hook RAM prologue check; 'counts' = hit counts & thread IDs; 'sample' = bounded register/arg samples",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=15.0,
        help="Capture duration in seconds before clean detach (default: 15)",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=150,
        help="Max samples per hook in 'sample' mode (default: 150)",
    )
    parser.add_argument(
        "--groups",
        default="",
        help="Optional comma-separated groups to hook: topology,pipe,signal,pathpool,lifecycle,zoning_4km",
    )
    parser.add_argument(
        "--sample-every",
        type=int,
        default=1,
        help="In 'sample' mode, record only every Nth call per hook (spreads samples over the whole run)",
    )
    parser.add_argument(
        "--out-dir",
        type=pathlib.Path,
        default=pathlib.Path(__file__).resolve().parent / "out",
        help="Directory for JSON capture reports",
    )
    parser.add_argument(
        "--allow-hash-mismatch",
        action="store_true",
        help="DANGER: attach even if SimCity.exe SHA-256 differs from OpenSCP's verified retail build",
    )
    args = parser.parse_args()

    if not args.exe.is_file():
        print(f"ERROR: SimCity.exe not found at {args.exe}", file=sys.stderr)
        return 2

    actual_hash = sha256_file(args.exe)
    profile = VERIFIED_PROFILES.get(actual_hash)
    if profile is None:
        print(
            f"WARNING: SimCity.exe SHA-256 does not match any verified profile!\n"
            f"  Actual:   {actual_hash}\n"
            f"  Verified: {', '.join(f'{v['name']} ({k[:12]}...)' for k, v in VERIFIED_PROFILES.items())}",
            file=sys.stderr,
        )
        if args.mode != "verify" and not args.allow_hash_mismatch:
            print(
                "Refusing to attach hooks with unverified RVAs. Run --mode verify or map RVA deltas first "
                "(or pass --allow-hash-mismatch if you know what you're doing).",
                file=sys.stderr,
            )
            return 3
        profile_name = "unverified-fallback"
        targets = None
    else:
        profile_name = profile["name"]
        targets = profile["targets"]
        print(f"Matched verified retail profile: {profile_name} ({actual_hash[:12]}...)")

    try:
        import frida  # type: ignore
    except ImportError:
        print("ERROR: frida is not installed. Run: pip install frida frida-tools", file=sys.stderr)
        return 2

    probe_js = (pathlib.Path(__file__).resolve().parent / "transport_probe.js").read_text(
        encoding="utf-8"
    )
    groups = [g.strip() for g in args.groups.split(",") if g.strip()] or None

    print(f"Attaching read-only Frida probe to SimCity.exe (profile={profile_name}, mode={args.mode}, duration={args.duration}s)...")
    sc13probe.acquire_single_session_lock()  # never overlap probe sessions
    session = frida.attach("SimCity.exe")
    script = session.create_script(probe_js)
    script.on("message", lambda msg, _data: print("[frida]", msg))
    script.load()

    meta = script.exports_sync.start(
        {
            "mode": args.mode,
            "maxSamplesPerHook": args.max_samples,
            "sampleEvery": max(1, args.sample_every),
            "groups": groups,
            "targets": targets,
        }
    )

    try:
        if args.mode != "verify":
            deadline = time.monotonic() + max(1.0, args.duration)
            while time.monotonic() < deadline:
                time.sleep(0.25)
    except KeyboardInterrupt:
        print("\nInterrupted — detaching cleanly...")
    finally:
        result = script.exports_sync.stop()
        script.unload()
        session.detach()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d-%H%M%S")
    out_path = args.out_dir / f"phase1-probe-{args.mode}-{stamp}.json"
    payload = {
        "exePath": str(args.exe),
        "exeSha256": actual_hash,
        "profile": profile_name,
        "meta": meta,
        "result": result,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"\nDetached cleanly. Capture saved -> {out_path}\n")
    if args.mode == "verify":
        print(f"{'Hook':30s} {'VA':10s}  {'[-4]':11s}  Prologue [+0..15]")
        print("-" * 96)
        for name, p in meta["prologues"].items():
            print(f"{name:30s} {p['va']:10s}  {str(p.get('preBytes')):11s}  {p['prologue']}")
    else:
        print(f"{'Hook':30s} {'Calls':>10s} {'Dropped':>8s}  Threads (tid:count)")
        print("-" * 76)
        for name, s in result["stats"].items():
            threads = ", ".join(f"{tid}:{cnt}" for tid, cnt in s["threads"].items())
            print(f"{name:30s} {s['calls']:10d} {s['dropped']:8d}  {threads}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
