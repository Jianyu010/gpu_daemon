#!/usr/bin/env python3
"""Generate per-kernel golden vectors for the Qwen3.6-27B TAPID port.

    python scripts/gen_golden.py                          # tiny tier, all analytic cases
    python scripts/gen_golden.py --tier real              # real 27B widths (large!)
    python scripts/gen_golden.py --case rmsnorm gemm      # subset
    python scripts/gen_golden.py --gdn-from-transformers  # HF-backed GDN scan

Output: <out>/<tier>/<case>.tapidgold, consumed by include/models/golden_loader.cuh.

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
from tapid.phase5b.golden_cases import CASES, HF_BACKED, TIERS, generate  # noqa: E402


def build_gdn_scan_case(tier: str, out_dir: str) -> str:
    """Capture a Gated DeltaNet scan golden from the PINNED Transformers module.

    Deliberately not a reimplementation. The GDN recurrence formulation is
    release-specific; a subtly-wrong analytic reference would certify a wrong
    kernel, which is worse than having no golden for it.

    This function is a SCAFFOLD. Whoever owns the GDN kernel must fill in the
    module import and construction for the installed Transformers version, then
    delete the guard below. Record the exact version in the case file.
    """
    raise SystemExit(
        "build_gdn_scan_case is a scaffold and must be completed against the\n"
        "installed Transformers release before it can emit a golden.\n"
        "\n"
        "Steps:\n"
        "  1. import the Qwen3.5 linear-attention module class from the installed\n"
        "     transformers package (pin the version; record it in the case).\n"
        "  2. construct it at TIERS[tier] widths with a seeded manual_seed.\n"
        "  3. drive it with a seeded input; capture (input, every weight, output).\n"
        "  4. write_case(path, {...,'transformers_version': ...}).\n"
        "\n"
        "Until then the GDN kernel has NO golden and must not be marked done."
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tier", default="tiny", choices=sorted(TIERS))
    ap.add_argument("--out", default="golden", help="output root (default: ./golden)")
    ap.add_argument("--case", nargs="*", default=[], help="subset of case names")
    ap.add_argument("--gdn-from-transformers", action="store_true",
                    help="also emit the HF-backed gdn_scan case")
    ap.add_argument("--list", action="store_true", help="list case names and exit")
    args = ap.parse_args()

    if args.list:
        for name in sorted(CASES):
            tag = " (HF-backed)" if name in HF_BACKED else ""
            print(f"{name}{tag}")
        return 0

    torch.use_deterministic_algorithms(True, warn_only=True)

    written = generate(args.out, tier=args.tier, names=args.case)
    for path in written:
        size_mb = os.path.getsize(path) / (1 << 20)
        print(f"wrote {path}  ({size_mb:.1f} MiB)")

    if args.gdn_from_transformers:
        print(build_gdn_scan_case(args.tier, args.out))

    missing = sorted(HF_BACKED - set(args.case or []))
    if missing and not args.gdn_from_transformers:
        print(f"\nNOT generated (needs --gdn-from-transformers): {', '.join(missing)}",
              file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
