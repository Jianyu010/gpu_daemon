#!/usr/bin/env python3
"""CPU-only projection-reduction comparison for EP #188 layer-0 stage-5 rows."""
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
MODES = ("serial_fp32_fma", "serial_fp64_fma_round_fp32",
         "group2_interleaved_fp32", "group4_interleaved_fp32",
         "group8_interleaved_fp32", "block128_fp32")
CAPTURE_SHA = "bedb9bb5c96c521d5413eecbded5c8927d5ef8cc6693038bbd85d97d1007986a"
REF_SHA = "08a058881e33ca0b14b59c885c3152220da2dae10b40e5d7f0fbaddfac414ea6"
SERIAL_SHA = "4873cb258f393d2ae6419a1dd6d136aeb9b2635806f1fe5230c08962f4c82bff"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compile_so(source: Path, output: Path) -> None:
    subprocess.run(["g++", "-O2", "-std=c++17", "-fopenmp", "-fno-fast-math",
                    "-ffp-contract=off", "-shared", "-fPIC", str(source),
                    "-o", str(output)], check=True)


def projection(inputs: torch.Tensor, weight: torch.Tensor,
               source: Path, original_serial_source: Path,
               threads: int) -> tuple[torch.Tensor, bool]:
    x = np.ascontiguousarray(inputs.numpy())
    w = np.ascontiguousarray(weight.numpy())
    assert x.dtype == w.dtype == np.float32
    assert x.shape == (8, 8192) and w.shape == (3072, 8192)
    result = np.empty((len(MODES), 8, 3072), dtype=np.float32)
    original = np.empty((8, 3072), dtype=np.float32)
    ptr = ctypes.POINTER(ctypes.c_float)
    with tempfile.TemporaryDirectory(prefix="ep188-l0-projection-") as tmp:
        so, orig_so = Path(tmp) / "reduction.so", Path(tmp) / "original.so"
        compile_so(source, so)
        compile_so(original_serial_source, orig_so)
        fn = ctypes.CDLL(str(so)).project_modes
        fn.argtypes = [ptr, ptr, ptr, ctypes.c_int32, ctypes.c_int32,
                       ctypes.c_int32, ctypes.c_int32]
        fn.restype = None
        fn(x.ctypes.data_as(ptr), w.ctypes.data_as(ptr),
           result.ctypes.data_as(ptr), 8, 3072, 8192, threads)
        old = ctypes.CDLL(str(orig_so)).serial_fma_projection
        old.argtypes = fn.argtypes
        old.restype = None
        old(x.ctypes.data_as(ptr), w.ctypes.data_as(ptr),
            original.ctypes.data_as(ptr), 8, 3072, 8192, threads)
    return torch.from_numpy(result), bool(np.array_equal(result[0], original))


def vector(a: torch.Tensor, b: torch.Tensor | None = None) -> dict:
    a = a.double().flatten()
    out = {"rms": float(a.square().mean().sqrt()),
           "max_abs": float(a.abs().max())}
    if b is not None:
        b = b.double().flatten()
        aa, bb, dot = float(a @ a), float(b @ b), float(a @ b)
        out.update({
            "cosine_with_comparator": dot / (aa * bb) ** .5 if aa and bb else None,
            "signed_projection_fraction_of_comparator": dot / bb if bb else None,
        })
    return out


def comparison(a: torch.Tensor, b: torch.Tensor, comparator: torch.Tensor | None = None) -> dict:
    d = a.double() - b.double()
    return {
        "error": vector(d, comparator),
        "bitwise_matches": int(torch.count_nonzero(a == b)),
        "elements": a.numel(),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--threads", type=int, default=8)
    args = p.parse_args()
    if not 1 <= args.threads <= 32 or torch.cuda.is_available() or torch.cuda.is_initialized():
        raise RuntimeError("CPU-only with CUDA_VISIBLE_DEVICES='' and threads in 1..32")
    torch.set_num_threads(args.threads)
    cap_path = args.root / "gdn-stage5-direct-layer0/gdn-stage5-direct-rows.safetensors"
    ref_path = args.root / "stream48/tokens-1024.safetensors"
    serial_source = args.root / "serial-projection.cc"
    mode_source = args.root / "layer0-projection-reductions.cc"
    assert sha256(cap_path) == CAPTURE_SHA
    assert sha256(ref_path) == REF_SHA
    assert sha256(serial_source) == SERIAL_SHA
    with safe_open(str(cap_path), framework="pt", device="cpu") as f:
        capture = {key: f.get_tensor(key) for key in f.keys()}
    with safe_open(str(ref_path), framework="pt", device="cpu") as f:
        residual = f.get_tensor("embed_out")[list(ROWS)]
        hf_mixer = f.get_tensor("layer.0.mixer_out")[list(ROWS)]
    assert torch.equal(residual + hf_mixer, capture["golden_h1_rows"])
    index = json.loads((args.checkpoint / "model.safetensors.index.json").read_text())["weight_map"]
    key = "model.language_model.layers.0.linear_attn.out_proj.weight"
    shard = args.checkpoint / index[key]
    with safe_open(str(shard), framework="pt", device="cpu") as f:
        raw_weight = f.get_tensor(key)
    assert raw_weight.dtype == torch.bfloat16 and raw_weight.shape == (3072, 8192)
    weight = raw_weight.float().contiguous()
    inputs = torch.cat((capture["tapid_normed"], capture["hf_chunk_normed"]), dim=0)
    assert inputs.shape == (8, 8192) and inputs.dtype == torch.float32
    assert all(bool(torch.isfinite(t).all()) for t in (inputs, weight, residual, hf_mixer))
    projected, original_serial_bitwise = projection(inputs, weight, mode_source,
                                                     serial_source, args.threads)
    assert original_serial_bitwise
    actual = capture["isolated_h1_rows"]
    golden = capture["golden_h1_rows"]
    assert torch.equal(residual + projected[0, :4], actual)
    baseline_hf_error = (residual + projected[0, 4:]).double() - golden.double()
    baseline_tapid_error = actual.double() - golden.double()
    per_mode = {}
    for i, name in enumerate(MODES):
        projected_t, projected_h = projected[i, :4], projected[i, 4:]
        output_t, output_h = residual + projected_t, residual + projected_h
        per_row = {}
        for j, row in enumerate(ROWS):
            per_row[str(row)] = {
                "hf_stage5_projection_vs_hf_mixer": comparison(
                    projected_h[j], hf_mixer[j], projected[0, 4+j].double() - hf_mixer[j].double()),
                "hf_stage5_h1_vs_golden": comparison(
                    output_h[j], golden[j], baseline_hf_error[j]),
                "tapid_stage5_h1_vs_golden": comparison(
                    output_t[j], golden[j], baseline_tapid_error[j]),
                "tapid_stage5_h1_vs_isolated_tapid": comparison(
                    output_t[j], actual[j]),
                "stage5_input_effect_h1": vector(output_t[j].double() - output_h[j].double(),
                                                  baseline_tapid_error[j]),
            }
        per_mode[name] = {
            "rows": per_row,
            "all_rows_hf_projection_vs_hf_mixer": comparison(projected_h, hf_mixer),
            "all_rows_hf_h1_vs_golden": comparison(output_h, golden, baseline_hf_error),
            "all_rows_tapid_h1_vs_golden": comparison(output_t, golden, baseline_tapid_error),
        }
    report = {
        "schema": "ep188.gdn.layer0_projection_reductions_cpu.v1",
        "rows": list(ROWS), "modes": list(MODES),
        "source_hashes": {
            "capture": CAPTURE_SHA, "reference": REF_SHA,
            "original_serial_source": SERIAL_SHA,
            "mode_source": sha256(mode_source),
            "checkpoint_index": sha256(args.checkpoint / "model.safetensors.index.json"),
            "checkpoint_shard": sha256(shard),
        },
        "checkpoint_out_proj_key": key,
        "checkpoint_out_proj_shard": str(shard),
        "checkpoint_out_proj_dtype": str(raw_weight.dtype),
        "checkpoint_out_proj_shape": list(raw_weight.shape),
        "original_serial_bitwise_equal": original_serial_bitwise,
        "serial_tapid_reproduces_isolated_bitwise": True,
        "method": "Each mode uses the same captured stage5 rows and BF16 checkpoint weights widened to FP32. HF comparison uses saved chunk-mode out_proj output; h1 uses exact FP32 residual add. Grouped modes assign k modulo group to FP32 FMA streams and add streams in ascending index. Block128 uses serial FMA within 128-term blocks, then ascending FP32 block sums. FP64 uses ascending FP64 FMA then rounds once to FP32.",
        "limitations": "Four selected rows only; HF vendor GEMM's reduction algorithm is not identified. Closer agreement to HF is diagnostic, not by itself evidence of better accuracy or a production fix.",
        "results": per_mode,
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
