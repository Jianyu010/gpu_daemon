"""Three-way RMSNorm verification: golden-file expected vs PyTorch native vs main CPU oracle.

Reads the .tapidgold produced by scripts/gen_golden.py, recomputes RMSNorm two
independent ways, and asserts both match the golden's `expected` tensor.

Run: python scripts/verify_rmsnorm_golden.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "scripts" / "qwen36"))

from tapid.phase5b.golden import read_case  # noqa: E402
from rmsnorm_reference import rmsnorm as cpu_oracle  # noqa: E402 (main-branch oracle)


def main() -> int:
    import os, tempfile
    # Search several candidate dirs so the script works on both Linux nodes and
    # Windows shells (where /tmp is not real).
    candidates = [
        os.path.join(os.environ.get("TEMP", "/tmp"), "qwen_golden"),
        "/tmp/qwen_golden",
        os.path.join(tempfile.gettempdir(), "qwen_golden"),
        "golden",  # repo-local default from gen_golden.py
    ]
    gold = None
    for c in candidates:
        p = Path(c) / "tiny" / "rmsnorm.tapidgold"
        if p.exists():
            gold = p
            break
    if gold is None:
        print("FATAL: rmsnorm.tapidgold not found. Generate it first:")
        print("  python scripts/gen_golden.py --case rmsnorm --out golden")
        return 2

    case = read_case(str(gold))
    x = case["x"]
    w = case["weight"]
    eps = float(case["eps"].item())
    expected = case["expected"]

    print(f"=== rmsnorm.tapidgold ===")
    print(f"  x        shape={tuple(x.shape)} dtype={x.dtype}")
    print(f"  weight   shape={tuple(w.shape)} dtype={w.dtype}")
    print(f"  eps      = {eps}")
    print(f"  expected shape={tuple(expected.shape)} dtype={expected.dtype}")
    print()

    # --- (1) PyTorch native rms_norm (independent of the generator's ref_rms_norm) ---
    pt = torch.nn.functional.rms_norm(x, w.shape, w, eps)
    pt_diff = (pt - expected).abs()
    print(f"[1] PyTorch native rms_norm vs golden expected:")
    print(f"    max_abs={pt_diff.max().item():.3e}  max_rel={(pt_diff/expected.abs().clamp_min(1e-8)).max().item():.3e}")
    pt_pass = torch.allclose(pt, expected, atol=1e-6, rtol=1e-6)

    # --- (2) main-branch CPU oracle (float64 accumulation, NumPy) ---
    x_np = x.numpy()
    w_np = w.numpy()
    oracle = cpu_oracle(x_np, w_np, epsilon=eps)
    oracle_t = torch.from_numpy(oracle)
    orc_diff = (oracle_t - expected).abs()
    print(f"[2] main CPU oracle (float64 accum) vs golden expected:")
    print(f"    max_abs={orc_diff.max().item():.3e}  max_rel={(orc_diff/expected.abs().clamp_min(1e-8)).max().item():.3e}")
    orc_pass = torch.allclose(oracle_t, expected, atol=1e-6, rtol=1e-6)

    # --- (3) cross-check the two recomputations agree with each other ---
    cross_diff = (pt - oracle_t).abs()
    print(f"[3] PyTorch native vs main CPU oracle (cross-check):")
    print(f"    max_abs={cross_diff.max().item():.3e}")

    print()
    all_pass = pt_pass and orc_pass
    print(f"RESULT: {'PASS' if all_pass else 'FAIL'}  "
          f"(pytorch={'ok' if pt_pass else 'FAIL'}, oracle={'ok' if orc_pass else 'FAIL'})")
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
