#!/usr/bin/env python3
"""CPU-only double-precision sensitivity of layer-34 gate norm to scan and z."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors import safe_open

from models.model_assembly.qwen3_5_122b_moe import loader


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def gate_norm(scan: torch.Tensor, z: torch.Tensor,
              weight: torch.Tensor) -> torch.Tensor:
    scan = scan.reshape(2, 64, 128)
    z = z.reshape(2, 64, 128)
    rms = torch.sqrt(scan.square().mean(dim=-1, keepdim=True) + 1e-6)
    return ((scan / rms) * weight * torch.nn.functional.silu(z)).reshape(2, 8192)


def comparison(actual: torch.Tensor, predicted: torch.Tensor) -> dict:
    actual, predicted = actual.flatten(), predicted.flatten()
    a = torch.linalg.vector_norm(actual)
    b = torch.linalg.vector_norm(predicted)
    return {
        "actual_rms": float(actual.square().mean().sqrt()),
        "predicted_rms": float(predicted.square().mean().sqrt()),
        "difference_rms": float((actual - predicted).square().mean().sqrt()),
        "cosine": float((actual @ predicted) / (a * b)) if a and b else None,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--stage4", type=Path, required=True)
    p.add_argument("--stage5", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if torch.cuda.is_available():
        raise RuntimeError("Run with CUDA_VISIBLE_DEVICES empty")
    with safe_open(str(args.stage4), framework="pt", device="cpu") as f:
        stage4 = {key: f.get_tensor(key).double() for key in f.keys()}
    with safe_open(str(args.stage5), framework="pt", device="cpu") as f:
        stage5 = {key: f.get_tensor(key).double() for key in f.keys()}
    if any(tuple(v.shape) != (2, 8192) for v in (*stage4.values(), *stage5.values())):
        raise ValueError("expected two 8192-column stage rows")
    weight_key = loader.tensor_names(34)["gate_norm"]
    index = json.loads((args.checkpoint / loader.INDEX_FILENAME).read_text())["weight_map"]
    with safe_open(str(args.checkpoint / index[weight_key]),
                   framework="pt", device="cpu") as f:
        weight = f.get_tensor(weight_key).double()
    if tuple(weight.shape) != (128,):
        raise ValueError("unexpected gate-norm weight shape")
    hf_scan = stage4["hf_recurrent_scan"]
    hf_z = stage4["hf_z"]
    tapid_scan = stage4["tapid_scan"]
    tapid_z = stage4["tapid_z"]
    base = gate_norm(hf_scan, hf_z, weight)
    scan_effect = gate_norm(tapid_scan, hf_z, weight) - base
    z_effect = gate_norm(hf_scan, tapid_z, weight) - base
    both_effect = gate_norm(tapid_scan, tapid_z, weight) - base
    actual_effect = stage5["tapid_normed"] - stage5["hf_recurrent_normed"]
    report = {
        "schema": "ep188.gdn.stage4_gate_sensitivity.v1",
        "stage4_sha256": sha256(args.stage4),
        "stage5_sha256": sha256(args.stage5),
        "gate_weight_key": weight_key,
        "method": "F64 mathematical gate norm; component effects are not exact GPU operation order",
        "rows": {},
    }
    for i, row in enumerate((147, 890)):
        report["rows"][str(row)] = {
            "hf_formula_vs_saved_stage5": comparison(
                base[i], stage5["hf_recurrent_normed"][i]),
            "scan_effect_vs_observed_stage5_delta": comparison(
                actual_effect[i], scan_effect[i]),
            "z_effect_vs_observed_stage5_delta": comparison(
                actual_effect[i], z_effect[i]),
            "both_effects_vs_observed_stage5_delta": comparison(
                actual_effect[i], both_effect[i]),
        }
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
