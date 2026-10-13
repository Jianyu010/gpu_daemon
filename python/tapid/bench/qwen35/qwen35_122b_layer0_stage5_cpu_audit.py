#!/usr/bin/env python3
"""CPU-only exact layer-0 stage-5 / output-projection error decomposition."""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open


ROWS = (420, 1002, 147, 890)
EXPECTED = {
    "capture": "bedb9bb5c96c521d5413eecbded5c8927d5ef8cc6693038bbd85d97d1007986a",
    "reference": "08a058881e33ca0b14b59c885c3152220da2dae10b40e5d7f0fbaddfac414ea6",
    "serial_source": "4873cb258f393d2ae6419a1dd6d136aeb9b2635806f1fe5230c08962f4c82bff",
    "runner": "b9cad599b62e1ffb66fbc07c75727b21eaaf00a9c13bfd3fd97fff9a6bdc619e",
    "library": "103e9d663af232cbbc335c982a8c9063061d784a15121c853ffcac9cdc49e8fe",
    "worker_source": "4597a19d3b1b7ed9601a2d7d6ebc3ca5c1a1a52b0fc56c10d2eae1c665d8674b",
    "sop_source": "ed7831d0bb2dd15fccbc993d22a5cbbe1586e48b20984409420ae0daf9a59181",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def metrics(a: torch.Tensor, b: torch.Tensor) -> dict[str, float]:
    x, y = a.double().flatten(), b.double().flatten()
    d = x - y
    rms = float(d.square().mean().sqrt())
    yrms = float(y.square().mean().sqrt())
    return {"rms": rms, "max_abs": float(d.abs().max()),
            "rel_rms": rms / yrms if yrms else float("nan")}


def vector_stats(x: torch.Tensor, e: torch.Tensor) -> dict[str, float | None]:
    x, e = x.double().flatten(), e.double().flatten()
    xrms = float(x.square().mean().sqrt())
    erms = float(e.square().mean().sqrt())
    dot = float(torch.dot(x, e))
    xx = float(torch.dot(x, x))
    ee = float(torch.dot(e, e))
    return {
        "rms": xrms,
        "max_abs": float(x.abs().max()),
        "rms_over_total": xrms / erms if erms else None,
        "cosine_with_total": dot / (xx * ee) ** .5 if xx and ee else None,
        "signed_projection_fraction_of_total": dot / ee if ee else None,
    }


def serial_project(x: torch.Tensor, w: torch.Tensor, source: Path, threads: int) -> torch.Tensor:
    x_np = np.ascontiguousarray(x.float().numpy())
    w_np = np.ascontiguousarray(w.float().numpy())
    assert x_np.shape[1] == w_np.shape[1] == 8192
    result = np.empty((x_np.shape[0], w_np.shape[0]), dtype=np.float32)
    with tempfile.TemporaryDirectory(prefix="ep188-layer0-audit-") as tmp:
        so = Path(tmp) / "serial.so"
        subprocess.run(["g++", "-O2", "-std=c++17", "-fopenmp", "-fno-fast-math",
                        "-ffp-contract=off", "-shared", "-fPIC", str(source),
                        "-o", str(so)], check=True)
        fn = ctypes.CDLL(str(so)).serial_fma_projection
        ptr = ctypes.POINTER(ctypes.c_float)
        fn.argtypes = [ptr, ptr, ptr, ctypes.c_int32, ctypes.c_int32,
                       ctypes.c_int32, ctypes.c_int32]
        fn.restype = None
        fn(x_np.ctypes.data_as(ptr), w_np.ctypes.data_as(ptr),
           result.ctypes.data_as(ptr), x_np.shape[0], w_np.shape[0],
           x_np.shape[1], threads)
    return torch.from_numpy(result)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--checkout", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--cpu-threads", type=int, default=8)
    args = p.parse_args()
    assert 1 <= args.cpu_threads <= 32
    if torch.cuda.is_available() or torch.cuda.is_initialized():
        raise RuntimeError("Run only with CUDA_VISIBLE_DEVICES='' (CPU-only)")
    torch.set_num_threads(args.cpu_threads)
    capture_path = args.root / "gdn-stage5-direct-layer0/gdn-stage5-direct-rows.safetensors"
    report_path = args.root / "gdn-stage5-direct-layer0/report.json"
    reference_path = args.root / "stream48/tokens-1024.safetensors"
    source_path = args.root / "serial-projection.cc"
    path_map = {
        "capture": capture_path,
        "reference": reference_path,
        "serial_source": source_path,
        "runner": args.root / "gdn-stage5-direct-layer0.py",
        "library": args.checkout / "build/libtapid_py.so",
        "worker_source": args.checkout / "models/workerop/qwen3_5_122b_moe/gdn_stage5_slice_debug.cu",
        "sop_source": args.checkout / "models/sop/qwen3_5_122b_moe/mixer_sops.cu",
    }
    actual_hashes = {k: sha256(path) for k, path in path_map.items()}
    assert actual_hashes == EXPECTED, actual_hashes
    original = json.loads(report_path.read_text())
    assert original["rows"] == list(ROWS)
    for name in ("reference", "library", "serial_source", "worker_source", "sop_source"):
        original_name = {"worker_source": "debug_worker_source", "sop_source": "sop_source"}.get(name, name)
        assert original[f"{original_name}_sha256"] == EXPECTED[name]
    with safe_open(str(capture_path), framework="pt", device="cpu") as f:
        capture = {key: f.get_tensor(key) for key in f.keys()}
    expected_shapes = {
        "tapid_normed": (4, 8192),
        "hf_chunk_normed": (4, 8192),
        "hf_recurrent_normed": (4, 8192),
        "isolated_h1_rows": (4, 3072),
        "predicted_h1_rows": (4, 3072),
        "golden_h1_rows": (4, 3072),
    }
    assert {k: tuple(v.shape) for k, v in capture.items()} == expected_shapes
    assert all(v.dtype == torch.float32 and bool(torch.isfinite(v).all())
               for v in capture.values())
    assert torch.equal(capture["predicted_h1_rows"], capture["isolated_h1_rows"])
    with safe_open(str(reference_path), framework="pt", device="cpu") as f:
        residual = f.get_tensor("embed_out")[list(ROWS)]
        hf_mixer = f.get_tensor("layer.0.mixer_out")[list(ROWS)]
    assert torch.equal(capture["golden_h1_rows"], residual + hf_mixer)
    index = json.loads((args.checkpoint / "model.safetensors.index.json").read_text())["weight_map"]
    key = "model.language_model.layers.0.linear_attn.out_proj.weight"
    shard = args.checkpoint / index[key]
    with safe_open(str(shard), framework="pt", device="cpu") as f:
        raw_weight = f.get_tensor(key)
    assert raw_weight.dtype == torch.bfloat16 and tuple(raw_weight.shape) == (3072, 8192)
    weight = raw_weight.float().contiguous()
    # One invocation projects TAPID and HF chunk rows with identical binary/code paths.
    stage = torch.cat((capture["tapid_normed"], capture["hf_chunk_normed"]), dim=0)
    projected = serial_project(stage, weight, source_path, args.cpu_threads)
    tapid_proj, hf_serial_proj = projected[:4], projected[4:]
    isolated = capture["isolated_h1_rows"]
    golden = capture["golden_h1_rows"]
    predicted = residual + tapid_proj
    counterfactual = residual + hf_serial_proj
    assert torch.equal(predicted, capture["predicted_h1_rows"])
    assert torch.equal(predicted, isolated)
    row_results = {}
    for j, row in enumerate(ROWS):
        validations = {
            "tapid_vs_hf_chunk": metrics(capture["tapid_normed"][j], capture["hf_chunk_normed"][j]),
            "tapid_vs_hf_recurrent": metrics(capture["tapid_normed"][j], capture["hf_recurrent_normed"][j]),
            "hf_recurrent_vs_chunk": metrics(capture["hf_recurrent_normed"][j], capture["hf_chunk_normed"][j]),
            "isolated_h1_vs_golden": metrics(isolated[j], golden[j]),
            "serial_stage5_h1_vs_isolated": metrics(predicted[j], isolated[j]),
        }
        for title, item in validations.items():
            for field, value in item.items():
                assert abs(value - original["per_row"][str(row)][title][field]) <= 1e-15, (row, title, field)
        total = isolated[j].double() - golden[j].double()
        input_effect = isolated[j].double() - counterfactual[j].double()
        order_effect = counterfactual[j].double() - golden[j].double()
        closure = total - input_effect - order_effect
        raw_stage_effect = tapid_proj[j].double() - hf_serial_proj[j].double()
        residual_add_effect = input_effect - raw_stage_effect
        row_results[str(row)] = {
            "capture_metric_validation": True,
            "serial_replay_bitwise": True,
            "total_error": vector_stats(total, total),
            "stage5_input_effect_after_fp32_residual_add": vector_stats(input_effect, total),
            "serial_vs_hf_projection_order_after_fp32_residual_add": vector_stats(order_effect, total),
            "raw_serial_projection_stage5_input_effect": vector_stats(raw_stage_effect, total),
            "fp32_residual_add_adjustment": vector_stats(residual_add_effect, total),
            "closure_max_abs": float(closure.abs().max()),
            "closure_bitwise_zero": bool(torch.count_nonzero(closure) == 0),
            "serial_hf_chunk_vs_hf_mixer": metrics(hf_serial_proj[j], hf_mixer[j]),
        }
    report = {
        "schema": "ep188.gdn.layer0_stage5_cpu_decomposition.v1",
        "rows": list(ROWS),
        "source_hashes": actual_hashes,
        "checkpoint_out_proj_key": key,
        "checkpoint_out_proj_shard": str(shard),
        "checkpoint_out_proj_dtype": str(raw_weight.dtype),
        "checkpoint_out_proj_shape": list(raw_weight.shape),
        "capture_shapes": {k: list(v.shape) for k, v in capture.items()},
        "all_capture_tensors_finite_fp32": True,
        "decomposition": "total=(T-H); input=(T-C); order=(C-H); T=fp32(embed+serial(T_stage5)); C=fp32(embed+serial(HF_stage5)); H=fp32(embed+HF_mixer)",
        "row_results": row_results,
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
