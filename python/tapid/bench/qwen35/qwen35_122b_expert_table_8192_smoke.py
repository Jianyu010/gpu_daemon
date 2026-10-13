#!/usr/bin/env python3
"""Bind the enlarged expert table on a real device, only inside queued gpu run.

All entries deliberately alias two tiny BF16 tensors. This checks the table
capacity, key indexing, host-to-device copy, and clear/rebind path without
claiming a model-inference or HBM result.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT), str(ROOT / "python")]
import torch

from tapid.bench.abi import Abi, TapidError
from tapid.bench.session import ExpertWeightBinding, Session


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bindings(n: int, gate: torch.Tensor, down: torch.Tensor):
    return [ExpertWeightBinding(i // 257, i % 257, gate, down)
            for i in range(n)]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lib", type=Path, required=True)
    parser.add_argument("--report-path", type=Path, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Run only inside queued gpu run")
    report = {"library_sha256": sha256(args.lib), "counts_bound": [],
              "cleared_between_binds": False, "one_past_rejected": False}
    gate = torch.ones(1, device="cuda:0", dtype=torch.bfloat16)
    down = torch.ones(1, device="cuda:0", dtype=torch.bfloat16)
    with Session([0], synthetic_experts=False, abi=Abi(args.lib),
                 work_slabs=1) as session:
        for n in (4128, 8192):
            session.bind_expert_weights(0, bindings(n, gate, down),
                                        timeout_ms=30000)
            report["counts_bound"].append(n)
            session.clear_expert_weights(0, timeout_ms=30000)
            report["cleared_between_binds"] = True
        try:
            session.bind_expert_weights(0, [None] * 8193)
        except TapidError as exc:
            report["one_past_rejected"] = "MAX_LOCAL_EXPERT_SLOTS 8192" in str(exc)
    args.report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    return 0 if (report["counts_bound"] == [4128, 8192]
                 and report["cleared_between_binds"]
                 and report["one_past_rejected"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
