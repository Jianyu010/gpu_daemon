#!/usr/bin/env python3
"""Capture layer-34 TAPID input RMSNorm output directly; GPU only in queued gpu run."""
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
    p.add_argument("--lib", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--layer", type=int, default=34)
    p.add_argument("--rows", type=int, nargs="+", default=[147, 890])
    p.add_argument("--cpu-preflight", action="store_true")
    return p.parse_args()


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def metrics(torch, actual, golden):
    diff = actual.double() - golden.double()
    return {
        "rms": float(diff.square().mean().sqrt()),
        "max_abs": float(diff.abs().max()),
        "rel_rms": float(diff.square().mean().sqrt() /
                         golden.double().square().mean().sqrt()),
        "bit_identical": bool(torch.equal(actual, golden)),
    }


def main():
    args = parse_args()
    sys.path[:0] = [str(args.repo_root), str(args.repo_root / "python"),
                    str(args.repo_root / "python/tapid/bench/qwen35")]
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    from tapid.bench.abi import Abi, DTYPE_F32
    from tapid.bench.pipeline import Node, Pipeline
    from tapid.bench.session import DenseWeight, Deployment, LoadedModel, Session
    from models.model_assembly.qwen3_5_122b_moe import loader
    import qwen35_122b_g2_multi as multi

    sop_source = (args.repo_root / "models/sop/qwen3_5_122b_moe/mixer_sops.cu").read_text()
    if args.layer != 34 or any(not 0 <= r < 1024 for r in args.rows) or not args.rows:
        raise ValueError("This bounded probe supports layer34 and nonempty rows within 1024 tokens")
    if "REGISTER_SOP(qwen35_122b_gdn_stage0_norm" not in sop_source:
        raise ValueError("Diagnostic stage0 SOP is absent")
    if args.cpu_preflight:
        assert loader.HIDDEN == 3072 and loader.ROLE_GDN_NORM_SCALE == 12
        print("CPU preflight passed; no CUDA initialized", flush=True)
        return 0
    if not torch.cuda.is_available():
        raise RuntimeError("GPU run requires a queued gpu run allocation")
    from transformers import AutoConfig
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeRMSNorm

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with safe_open(str(args.reference), framework="pt", device="cpu") as ref:
        residual = ref.get_tensor(f"layer.{args.layer - 1}.residual_out")
        golden = ref.get_tensor(f"layer.{args.layer}.pre_norm_out")
    if tuple(residual.shape) != (1024, 3072) or tuple(golden.shape) != (1024, 3072):
        raise ValueError("Expected exact 1024x3072 HF residual and pre_norm_out")
    index = json.loads((args.checkpoint / loader.INDEX_FILENAME).read_text())["weight_map"]
    key = loader.tensor_names(args.layer)["input_norm"]
    with safe_open(str(args.checkpoint / index[key]), framework="pt", device="cpu") as f:
        centered = f.get_tensor(key)
    effective = loader.qwen_rms_scale(centered)
    config = AutoConfig.from_pretrained(args.checkpoint, local_files_only=True,
                                       trust_remote_code=False).text_config
    hf = Qwen3_5MoeRMSNorm(3072, eps=config.rms_norm_eps).to("cuda:0")
    with torch.no_grad():
        hf.weight.copy_(centered.to("cuda:0", dtype=torch.float32))
    with torch.inference_mode():
        hf_out = hf(residual.to("cuda:0")).cpu()
    if not torch.equal(hf_out, golden):
        raise ValueError("Standalone HF input_layernorm does not reproduce saved pre_norm_out bitwise")
    del hf, hf_out
    torch.cuda.empty_cache()

    abi = Abi(args.lib)
    program = Pipeline([Node("qwen35_122b_gdn_stage0_norm", args.layer)], abi)
    dense = [DenseWeight(args.layer, loader.ROLE_GDN_NORM_SCALE, effective)]
    with Session([0], synthetic_experts=True, abi=abi, work_slabs=9) as session:
        session.load_model(program, lambda _: LoadedModel(dense={0: dense}),
                           Deployment(), timeout_ms=120000)
        rid = next(multi.REQUEST_IDS)
        session.submit(rid, residual, 1024, 3072, dtype=DTYPE_F32)
        actual = multi._fetch_tensor(session, rid, 1024, 180000)
    if not bool(torch.isfinite(actual).all()):
        raise ValueError("Nonfinite TAPID stage0 output")
    report = {
        "schema": "ep188.gdn.stage0_direct_norm.v1",
        "layer": args.layer,
        "rows": args.rows,
        "reference_sha256": sha256(args.reference),
        "library_sha256": sha256(args.lib),
        "hf_rmsnorm_replays_reference_bitwise": True,
        "whole": metrics(torch, actual, golden),
        "per_row": {str(row): metrics(torch, actual[row], golden[row]) for row in args.rows},
    }
    save_file({"tapid_stage0": actual[args.rows].contiguous(),
               "hf_stage0": golden[args.rows].contiguous()},
              str(args.output_dir / "gdn-stage0-direct-rows.safetensors"))
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
