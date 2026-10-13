#!/usr/bin/env python3
"""Build a fresh expansion profiler library and seal its source/flag provenance."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "python"))
from tapid.bench.moe_acceptance import atomic_json, sha256_file, source_manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, required=True)
    parser.add_argument("--arch", default="sm_80", help="native GPU architecture (sm_80, sm_89, sm_90, ...)")
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--max-devices", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=640,
                        help="carrier row capacity, including TOPK+2 combine rows per token")
    parser.add_argument("--token-buffers", type=int, default=2)
    parser.add_argument("--gdn-accum", type=int, choices=(0, 1, 2), default=0)
    parser.add_argument("--gdn-hf-operands",action="store_true",
                        help="diagnostic HF operation order for GDN normalization and activations")
    parser.add_argument("--gdn-hf-chunk",action="store_true")
    parser.add_argument("--fa-hf-operands",action="store_true")
    parser.add_argument("--moe-hf-ffn",action="store_true")
    parser.add_argument("--router-accum",type=int,choices=(0,1,2,3,4,5,6),default=5)
    parser.add_argument("--worker-timeline",action="store_true")
    parser.add_argument("--ep-route-debug",action='store_true')
    parser.add_argument("--cccl-include", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    build_dir = args.build_dir if args.build_dir.is_absolute() else ROOT / args.build_dir
    if build_dir.exists():
        parser.error("use a new build directory; make does not invalidate objects when flags change")
    if any(value <= 0 for value in (args.workers, args.max_devices, args.max_tokens,
                                    args.token_buffers, args.jobs)):
        parser.error("capacities and build jobs must be positive")
    before = source_manifest(ROOT, build_only=True)
    flags = dict(MODEL="qwen3_5_122b_moe", ARCH=args.arch, WORKERS=args.workers,
                 MAX_DEVICES=args.max_devices, MAX_TOKENS=args.max_tokens,
                 TOKEN_BUFFERS=args.token_buffers, GDN_ACCUM=args.gdn_accum,
                 GDN_HF_OPERANDS=int(args.gdn_hf_operands),
                 GDN_HF_CHUNK=int(args.gdn_hf_chunk),FA_HF_OPERANDS=int(args.fa_hf_operands),
                 MOE_HF_FFN=int(args.moe_hf_ffn),
                 EP_SUM_PREFIX=8 if args.moe_hf_ffn else 0,
                 ROUTER_ACCUM=args.router_accum,
                 WORKER_TIMELINE=int(args.worker_timeline),
                 EP_ROUTE_DEBUG=int(args.ep_route_debug), CCCL_INCLUDE=str(args.cccl_include), BUILD_DIR=str(build_dir))
    command = ["make", f"-j{args.jobs}", *(f"{key}={value}" for key, value in flags.items()),
               "tapid-profile-pyshim"]
    build_dir.mkdir(parents=True)
    with (build_dir / "build.log").open("w") as stream:
        result = subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        print(f"build failed ({result.returncode}); see {build_dir / 'build.log'}", file=sys.stderr)
        return result.returncode
    after = source_manifest(ROOT, build_only=True)
    if before != after:
        raise RuntimeError("build sources changed during compilation; this artifact cannot be sealed")
    library = build_dir / "libtapid_profile_py.so"
    atomic_json(library.with_suffix(".build.json"), dict(
        schema="tapid.moe.build.v1", built_at_utc=datetime.now(timezone.utc).isoformat(),
        command=shlex.join(command), flags=flags, build_source_sha256=before["sha256"],
        build_sources=before["files"], library_sha256=sha256_file(library),
        build_log_sha256=sha256_file(build_dir / "build.log")))
    print(library)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
