#!/usr/bin/env python3
"""CPU replay of captured GDN stage-5 rows through serial output projection."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

from models.model_assembly.qwen3_5_122b_moe import loader
from qwen35_122b_gdn_projection_order_probe import serial_project


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def metrics(a: torch.Tensor, b: torch.Tensor) -> dict:
    x, y = a.double().flatten(), b.double().flatten()
    nx, ny = torch.linalg.vector_norm(x), torch.linalg.vector_norm(y)
    return {"first_rms": float(x.square().mean().sqrt()),
            "second_rms": float(y.square().mean().sqrt()),
            "difference_rms": float((x-y).square().mean().sqrt()),
            "cosine": float((x @ y)/(nx*ny)) if nx and ny else None}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--tapid-capture", type=Path, required=True)
    p.add_argument("--stage5", type=Path, required=True)
    p.add_argument("--direct-stage5", type=Path)
    p.add_argument("--serial-source", type=Path, required=True)
    p.add_argument("--cpu-threads", type=int, default=8)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.cpu_threads < 1 or args.cpu_threads > 32:
        p.error("--cpu-threads must be in 1..32")
    if torch.cuda.is_available():
        raise RuntimeError("Run this auditor with CUDA_VISIBLE_DEVICES empty")
    with safe_open(str(args.stage5), framework="pt", device="cpu") as f:
        stage = {key: f.get_tensor(key) for key in f.keys()}
    if tuple(stage["tapid_normed"].shape) != (2, 8192):
        raise ValueError("expected captured stage-5 rows 147 and 890")
    direct = None
    if args.direct_stage5 is not None:
        with safe_open(str(args.direct_stage5), framework="pt", device="cpu") as f:
            direct = {key: f.get_tensor(key) for key in f.keys()}
        if tuple(direct["tapid_normed"].shape) != (2, 8192):
            raise ValueError("unexpected direct stage-5 shape")
        for key in ("hf_chunk_normed", "hf_recurrent_normed"):
            if not torch.equal(direct[key], stage[key]):
                raise ValueError(f"direct and identity-slice HF captures differ: {key}")
    with safe_open(str(args.tapid_capture), framework="pt", device="cpu") as f:
        actual = f.get_tensor("mixed")
        golden = f.get_tensor("mixgold")
    with safe_open(str(args.reference), framework="pt", device="cpu") as f:
        residual = f.get_tensor("layer.33.residual_out")
        hf_mixer = f.get_tensor("layer.34.mixer_out")
    if not torch.equal(golden, residual + hf_mixer):
        raise ValueError("saved TAPID golden residual differs from HF")
    index = json.loads((args.checkpoint / loader.INDEX_FILENAME).read_text())["weight_map"]
    key = loader.tensor_names(34)["gdn_out"]
    with safe_open(str(args.checkpoint / index[key]), framework="pt", device="cpu") as f:
        weight = f.get_tensor(key).float().contiguous().numpy()
    if weight.shape != (3072, 8192):
        raise ValueError("unexpected output projection weight shape")
    rows = (147, 890)
    residual_rows = residual[list(rows)]
    residual_slices = torch.cat((residual_rows, residual_rows,
                                 residual_rows[:, :2048]), dim=1)
    if direct is not None:
        if not torch.equal(direct["tapid_normed"] + residual_slices,
                           stage["tapid_paired"]):
            raise ValueError("direct stage-5 plus residual differs from GPU identity slice")
        stage["tapid_direct_normed"] = direct["tapid_normed"]
    stage["hf_recurrent_reconstructed"] = (
        stage["hf_recurrent_paired"].double() - residual_slices.double()).float()
    stage["hf_chunk_reconstructed"] = (
        stage["hf_chunk_paired"].double() - residual_slices.double()).float()
    names = ["tapid_normed", "hf_recurrent_normed", "hf_chunk_normed",
             "hf_recurrent_reconstructed", "hf_chunk_reconstructed"]
    if direct is not None:
        names.append("tapid_direct_normed")
    projected = {}
    for name in names:
        x = stage[name].float().contiguous().numpy()
        projected[name] = torch.from_numpy(np.array(serial_project(
            x, weight, args.serial_source, args.cpu_threads), copy=True))
    report = {"schema": "ep188.gdn.stage5_projection_replay.v1",
              "stage5_sha256": sha256(args.stage5),
              "direct_stage5_sha256": sha256(args.direct_stage5) if args.direct_stage5 else None,
              "tapid_capture_sha256": sha256(args.tapid_capture),
              "reference_sha256": sha256(args.reference),
              "serial_source_sha256": sha256(args.serial_source),
              "rows": {}}
    for i, row in enumerate(rows):
        base = residual[row]
        actual_error = actual[row].double() - golden[row].double()
        pred_tapid = base + projected["tapid_normed"][i]
        pred_rec = base + projected["hf_recurrent_normed"][i]
        pred_chunk = base + projected["hf_chunk_normed"][i]
        pred_tapid_error = pred_tapid.double() - golden[row].double()
        rec_serial_error = pred_rec.double() - golden[row].double()
        input_effect = pred_tapid.double() - pred_rec.double()
        leftover = actual_error - rec_serial_error
        hf_reconstruction_effect = (
            (base + projected["hf_recurrent_reconstructed"][i]).double()
            - pred_rec.double())
        tapid_replay_residual = pred_tapid.double() - actual[row].double()
        report["rows"][str(row)] = {
            "tapid_serial_vs_actual": metrics(pred_tapid, actual[row]),
            "tapid_serial_error_vs_actual_error": metrics(pred_tapid_error, actual_error),
            "stage5_input_effect_vs_leftover": metrics(input_effect, leftover),
            "hf_chunk_serial_vs_golden": metrics(pred_chunk, golden[row]),
            "hf_recurrent_reconstruction_input": metrics(
                stage["hf_recurrent_reconstructed"][i],
                stage["hf_recurrent_normed"][i]),
            "hf_recurrent_reconstruction_projection": metrics(
                projected["hf_recurrent_reconstructed"][i],
                projected["hf_recurrent_normed"][i]),
            "hf_chunk_reconstruction_projection": metrics(
                projected["hf_chunk_reconstructed"][i],
                projected["hf_chunk_normed"][i]),
            "tapid_replay_residual_vs_hf_reconstruction_effect": metrics(
                tapid_replay_residual, hf_reconstruction_effect),
            "actual_error_rms": float(actual_error.square().mean().sqrt()),
            "remaining_after_stage5_replay_over_actual_error_rms": float(
                (actual_error-pred_tapid_error).square().mean().sqrt() /
                actual_error.square().mean().sqrt()),
        }
        if direct is not None:
            pred_direct = base + projected["tapid_direct_normed"][i]
            direct_error = pred_direct.double() - golden[row].double()
            report["rows"][str(row)]["direct_tapid_serial_vs_actual"] = metrics(
                pred_direct, actual[row])
            report["rows"][str(row)]["direct_stage5_error_vs_actual_error"] = metrics(
                direct_error, actual_error)
            report["rows"][str(row)]["remaining_after_direct_replay_over_actual_error_rms"] = float(
                (actual_error-direct_error).square().mean().sqrt() /
                actual_error.square().mean().sqrt())
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
