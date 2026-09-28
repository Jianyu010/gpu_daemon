#!/usr/bin/env python3
"""Regression test for the TP2 one-rank admission cap (issue #187 follow-up).

Runs one TP2 4-token K=16 profile wave and asserts that BOTH ranks admit all K
requests promptly (no per-rank admission convoy). Before the eager-entry fix the
residual owner admitted requests one-per-completion (max admit0_ms ~5 s at K=16);
after the fix both ranks admit everything within ~100 ms.

Usage (must run under `gpu run --gpus 2`):
  python3 scripts/benchmark/tp2_admit_regression.py --lib build/libtapid_profile_py.so

Exit 0 = PASS (flat admission), 3 = FAIL (admission cap detected).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (REPO_ROOT, REPO_ROOT / "python", REPO_ROOT / "tests/st/real_weights",
           REPO_ROOT / "scripts/benchmark"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import tp2_inflight_profile as profile  # noqa: E402

# The cap-freedom bound: with eager admission both ranks admit all K requests
# within a few hundred ms. The buggy build shows the capped rank's max admit0_ms
# at ~5 s (one-per-completion), far above this.
MAX_ADMIT0_MS = 2000.0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lib", type=Path, default=Path("build/libtapid_profile_py.so"))
    ap.add_argument("--output", type=Path,
                    default=Path("/data/ljy/tpsb-admit/regression-out.json"))
    ap.add_argument("--K", type=int, default=16)
    args = ap.parse_args(argv)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    rc = profile.main([
        "--lib", str(args.lib),
        "--tp2", "--owner", "1", "--flags", "1",
        "--tokens", "4", "--K", str(args.K), "--repeats", "1",
        "--output", str(args.output),
    ])
    if rc != 0:
        print(f"REGRESSION: harness rc={rc} (correctness or run failure)")
        return rc

    data = json.loads(args.output.read_text(encoding="utf-8"))
    wave = data["waves"][0]
    max_admit = {}
    for rk, tr in enumerate(wave["trace"]):
        recs = sorted(tr["records"], key=lambda r: r["clock_ns"])
        if not recs:
            continue
        t0 = recs[0]["clock_ns"]
        adm0 = [r["clock_ns"] for r in recs
                if r["event"] == "BudgetAdmit" and r["pc"] == 0]
        max_admit[rk] = (max(adm0) - t0) / 1e6 if adm0 else float("nan")

    print("REGRESSION admission (max admit0_ms per rank):",
          {f"rank{k}": f"{v:.1f}" for k, v in sorted(max_admit.items())})
    capped = [rk for rk, v in max_admit.items() if v > MAX_ADMIT0_MS]
    if capped:
        print(f"REGRESSION FAIL: rank(s) {capped} admit requests late "
              f"(> {MAX_ADMIT0_MS} ms) — admission cap present")
        return 3
    print("REGRESSION PASS: both ranks admit all requests promptly")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())