#!/usr/bin/env python3
"""Generate per-kernel golden vectors for the Qwen3.6-27B TAPID port.

    python scripts/gen_golden.py                          # tiny tier, all analytic cases
    python scripts/gen_golden.py --tier real              # real 27B widths (large!)
    python scripts/gen_golden.py --case rmsnorm gemm      # subset
    python scripts/gen_golden.py --gdn-from-transformers  # HF-backed GDN scan

Output: <out>/<tier>/<case>.tapidgold, consumed by tests/common/golden_loader.cuh.

The tiny tier is meant to be committed. The real tier is NOT: a single gate
weight at real width is 356 MiB. Generate it on the node.
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))

import torch  # noqa: E402

from tapid.phase5b.golden import seeded, write_case  # noqa: E402
from tapid.phase5b.golden_cases import (  # noqa: E402
    CASES, HF_BACKED, TIERS, generate, resolve_cases, tier_dims,
)


def build_gdn_scan_case(tier: str, out_dir: str) -> str:
    """Capture the Gated DeltaNet scan golden from the PINNED Transformers module.

    Deliberately not a reimplementation. The GDN recurrence formulation is
    release-specific; a subtly-wrong analytic reference would certify a wrong
    kernel, which is worse than having no golden for it. The capture lives in
    `python/tapid/phase5b/golden_gdn.py`.
    """
    from tapid.phase5b.golden_cases import tier_dims  # noqa: E402
    from tapid.phase5b.golden_gdn import build_gdn_scan_case as capture  # noqa: E402

    path = f"{out_dir}/{tier}/gdn_scan.tapidgold"
    write_case(path, capture(tier_dims(tier)))
    size_mb = os.path.getsize(path) / (1 << 20)
    return f"wrote {path}  ({size_mb:.1f} MiB)  [captured from Transformers]"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tier", default="tiny", choices=sorted(TIERS))
    ap.add_argument("--out", default="tests/golden", help="output root (default: ./tests/golden)")
    ap.add_argument("--case", nargs="*", default=[], help="subset of case names")
    ap.add_argument("--gdn-from-transformers", action="store_true",
                    help="also emit the HF-backed gdn_scan case")
    ap.add_argument("--module", nargs="*", default=[], metavar="DOTTED",
                    help="extra importable case module(s), beyond the ones "
                         "auto-discovered in tapid/phase5b/cases_dev/")
    ap.add_argument("--list", action="store_true", help="list case names and exit")
    args = ap.parse_args()

    cases, hf_backed, _ = resolve_cases(args.module)

    if args.list:
        shipped = set(CASES)
        for name in sorted(cases):
            tags = []
            if name in hf_backed:
                tags.append("HF-backed")
            if name not in shipped:
                tags.append("dev drop-in")
            suffix = f"  ({', '.join(tags)})" if tags else ""
            print(f"{name}{suffix}")
        return 0

    torch.use_deterministic_algorithms(True, warn_only=True)

    # HF-backed cases are opt-in: they need a real module importable, so the
    # default sweep must stay runnable on a machine with only torch installed.
    # The flag adds them to the selection rather than writing them separately.
    selected = list(args.case)
    if args.gdn_from_transformers:
        selected = (selected or [n for n in cases if n not in hf_backed]) + \
                   [n for n in sorted(hf_backed) if n not in selected]

    written = generate(args.out, tier=args.tier, names=selected,
                       extra_modules=args.module)
    for path in written:
        size_mb = os.path.getsize(path) / (1 << 20)
        print(f"wrote {path}  ({size_mb:.1f} MiB)")

    skipped = sorted(hf_backed - set(selected))
    if skipped:
        print(f"\nNOT generated (needs --gdn-from-transformers): {', '.join(skipped)}",
              file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
