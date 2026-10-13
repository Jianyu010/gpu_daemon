#!/usr/bin/env python3
"""Isolate the effect of TAPID stage-0 input drift on HF layer-34 projections.

GPU execution is permitted only inside a queued gpu run allocation. Both
F.linear calls use the same 1024-row shape, same weights, and same PyTorch
settings; only captured rows 147/890 differ in the second input.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo-root", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--stage0", type=Path, required=True)
    p.add_argument("--stage1", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--cpu-preflight", action="store_true")
    return p.parse_args()


def file_sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tensor_sha256(tensor):
    raw = tensor.contiguous().view(__import__("torch").uint8).numpy()
    return hashlib.sha256(memoryview(raw)).hexdigest()


def rms(tensor):
    return float(tensor.double().square().mean().sqrt())


def compare_vectors(a, b):
    x, y = a.double().flatten(), b.double().flatten()
    nx, ny = x.norm(), y.norm()
    return {
        "first_rms": rms(x),
        "second_rms": rms(y),
        "difference_rms": rms(x - y),
        "cosine": float((x @ y) / (nx * ny)) if nx > 0 and ny > 0 else None,
    }


def cpu_preflight(torch):
    x = torch.arange(24, dtype=torch.float32).reshape(8, 3)
    changed = x.clone()
    changed[[2, 5]] += torch.tensor([[1., 2., 3.], [-2., -1., 4.]])
    assert torch.equal(changed[[0, 1, 3, 4, 6, 7]], x[[0, 1, 3, 4, 6, 7]])
    w = torch.arange(12, dtype=torch.float32).reshape(4, 3) / 7
    base = torch.nn.functional.linear(x, w)
    perturbed = torch.nn.functional.linear(changed, w)
    assert torch.equal(base[[0, 1, 3, 4, 6, 7]], perturbed[[0, 1, 3, 4, 6, 7]])
    assert tuple(perturbed.shape) == (8, 4)
    print("CPU preflight passed; only selected input rows change", flush=True)


def main():
    args = parse_args()
    sys.path[:0] = [str(args.repo_root), str(args.repo_root / "python"),
                    str(args.repo_root / "python/tapid/bench/qwen35")]
    import torch
    from safetensors import safe_open
    from models.model_assembly.qwen3_5_122b_moe import loader
    torch.set_num_threads(4)
    if args.cpu_preflight:
        cpu_preflight(torch)
        return 0
    if not torch.cuda.is_available():
        raise RuntimeError("Run GPU work only inside a queued gpu run allocation")
    rows = (147, 890)
    with safe_open(str(args.reference), framework="pt", device="cpu") as ref:
        hf_full = ref.get_tensor("layer.34.pre_norm_out")
    with safe_open(str(args.stage0), framework="pt", device="cpu") as f:
        tapid_stage0 = f.get_tensor("tapid_stage0")
        hf_stage0 = f.get_tensor("hf_stage0")
    with safe_open(str(args.stage1), framework="pt", device="cpu") as f:
        stage1 = {key: f.get_tensor(key) for key in f.keys()}
    if tuple(hf_full.shape) != (1024, 3072) or hf_full.dtype != torch.float32:
        raise ValueError("Expected full FP32 HF pre_norm_out [1024,3072]")
    if tuple(tapid_stage0.shape) != (2, 3072) or not torch.equal(hf_stage0, hf_full[list(rows)]):
        raise ValueError("Stage0 row capture does not align with HF reference")
    sizes = {"q": 2048, "k": 2048, "v": 8192, "z": 8192, "b": 64, "a": 64}
    for name, width in sizes.items():
        if tuple(stage1["tapid_" + name].shape) != (2, width) or                 tuple(stage1["hf_" + name].shape) != (2, width):
            raise ValueError(f"Stage1 {name} row shape mismatch")
    changed = hf_full.clone()
    changed[list(rows)] = tapid_stage0
    mask = torch.ones(1024, dtype=torch.bool)
    mask[list(rows)] = False
    if not torch.equal(changed[mask], hf_full[mask]):
        raise ValueError("Rows outside 147/890 changed")
    index_path = args.checkpoint / loader.INDEX_FILENAME
    weight_map = json.loads(index_path.read_text())["weight_map"]
    names = loader.tensor_names(34)
    report = {
        "schema": "ep188.gdn.stage0_projection_input_sensitivity.v1",
        "rows": list(rows),
        "source_sha256": {
            "reference": file_sha256(args.reference),
            "stage0": file_sha256(args.stage0),
            "stage1": file_sha256(args.stage1),
            "checkpoint_index": file_sha256(index_path),
            "script": file_sha256(Path(__file__)),
        },
        "input_delta_rms": {str(row): rms(tapid_stage0[i] - hf_stage0[i])
                            for i, row in enumerate(rows)},
        "torch_version": torch.__version__,
        "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "weights": {},
        "fields": {},
    }
    x0 = hf_full.unsqueeze(0).to("cuda:0")
    x1 = changed.unsqueeze(0).to("cuda:0")
    if x0.shape != x1.shape or x0.stride() != x1.stride():
        raise ValueError("Projection input shape/stride changed")
    for field, name in (("qkv", "in_proj_qkv"), ("z", "in_proj_z"),
                        ("b", "in_proj_b"), ("a", "in_proj_a")):
        key = names[name]
        source_path = args.checkpoint / weight_map[key]
        with safe_open(str(source_path), framework="pt", device="cpu") as f:
            raw = f.get_tensor(key)
        if raw.dtype != torch.bfloat16 or tuple(raw.shape) != (
                {"qkv": 12288, "z": 8192, "b": 64, "a": 64}[field], 3072):
            raise ValueError(f"Unexpected {field} BF16 checkpoint weight shape")
        report["weights"][field] = {"checkpoint_key": key,
                                     "tensor_sha256": tensor_sha256(raw),
                                     "shape": list(raw.shape)}
        weight = raw.to("cuda:0", dtype=torch.float32)
        with torch.inference_mode():
            base = torch.nn.functional.linear(x0, weight)[0, list(rows)].cpu()
            modified = torch.nn.functional.linear(x1, weight)[0, list(rows)].cpu()
        if field == "qkv":
            parts = (("q", slice(0, 2048)), ("k", slice(2048, 4096)),
                     ("v", slice(4096, 12288)))
        else:
            parts = ((field, slice(None)),)
        for part, slc in parts:
            saved_hf = stage1["hf_" + part]
            saved_tapid = stage1["tapid_" + part]
            baseline = base[:, slc]
            altered = modified[:, slc]
            observed = saved_tapid.double() - saved_hf.double()
            input_effect = altered.double() - baseline.double()
            remainder = observed - input_effect
            report["fields"][part] = {
                "baseline_replays_saved_hf_bitwise": bool(torch.equal(baseline, saved_hf)),
                "baseline_vs_saved_hf": compare_vectors(baseline, saved_hf),
                "observed_error_vs_input_effect": compare_vectors(observed, input_effect),
                "observed_error_rms": rms(observed),
                "input_effect_rms": rms(input_effect),
                "remaining_after_input_effect_rms": rms(remainder),
                "remaining_over_observed_rms": rms(remainder) / rms(observed) if rms(observed) else None,
                "per_row": {str(row): {
                    "observed_error_rms": rms(observed[i]),
                    "input_effect_rms": rms(input_effect[i]),
                    "remaining_after_input_effect_rms": rms(remainder[i]),
                    "observed_vs_input_effect": compare_vectors(observed[i], input_effect[i]),
                } for i, row in enumerate(rows)},
            }
        del weight, raw, base, modified
        torch.cuda.empty_cache()
        print(f"projected {field}", flush=True)
    report["all_baselines_replay_saved_hf_bitwise"] = all(
        case["baseline_replays_saved_hf_bitwise"] for case in report["fields"].values())
    report["interpretation"] = (
        "Observed-minus-input-effect is attributable to projection-side differences only "
        "when all baseline F.linear outputs reproduce saved HF projections bitwise. "
        "Otherwise baseline mismatch is a measured confound."
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
