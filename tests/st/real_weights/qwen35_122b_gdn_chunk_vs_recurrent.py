#!/usr/bin/env python3
"""Discriminate GDN chunk-vs-recurrent rounding on an actual HF layer input.

GPU protocol: run this script only inside a queued `gpu run` job on gpu_node;
never invoke it directly on that host and never use `gpu reserve`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors import safe_open
from transformers import AutoConfig
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
    Qwen3_5MoeGatedDeltaNet,
    torch_recurrent_gated_delta_rule,
)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def error(a: torch.Tensor, b: torch.Tensor) -> dict:
    diff = (a - b).to(torch.float64)
    base = b.to(torch.float64)
    return {
        "rel_rms": (diff.square().mean().sqrt() / base.square().mean().sqrt()).item(),
        "max_abs": diff.abs().max().item(),
        "rms": diff.square().mean().sqrt().item(),
    }


def recurrent_adapter(query, key, value, g, beta, initial_state=None,
                      output_final_state=False, use_qk_l2norm_in_kernel=False,
                      **_kwargs):
    return torch_recurrent_gated_delta_rule(
        query, key, value, g, beta, initial_state, output_final_state,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--layer", type=int, default=34)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if not args.device.startswith("cuda") or not torch.cuda.is_available():
        raise RuntimeError("This experiment requires a queued gpu run CUDA device")
    config = AutoConfig.from_pretrained(args.checkpoint, local_files_only=True,
                                       trust_remote_code=False).text_config
    if config.layer_types[args.layer] != "linear_attention":
        raise ValueError("Selected layer must use linear_attention")
    from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as m
    if m.chunk_gated_delta_rule is not None:
        raise RuntimeError("Reference uses an external GDN fast path; experiment invalid")

    with safe_open(str(args.reference), framework="pt", device="cpu") as f:
        inp = f.get_tensor(f"layer.{args.layer}.pre_norm_out").unsqueeze(0)
        golden = f.get_tensor(f"layer.{args.layer}.mixer_out").unsqueeze(0)
    if inp.dtype != torch.float32 or golden.dtype != torch.float32:
        raise ValueError("Reference tensors must be FP32")
    with torch.device("meta"):
        mixer = Qwen3_5MoeGatedDeltaNet(config, args.layer)
    mixer.to_empty(device=args.device)
    index = json.loads((args.checkpoint / "model.safetensors.index.json").read_text())
    weight_map = index["weight_map"]
    prefix = f"model.language_model.layers.{args.layer}.linear_attn."
    with torch.no_grad():
        for name, param in mixer.state_dict(keep_vars=True).items():
            key = prefix + name
            shard = args.checkpoint / weight_map[key]
            with safe_open(str(shard), framework="pt", device="cpu") as f:
                value = f.get_tensor(key)
            if tuple(value.shape) != tuple(param.shape):
                raise ValueError(f"Shape mismatch: {key}")
            param.copy_(value.to(device=args.device, dtype=torch.float32))
    mixer.eval()
    inp = inp.to(args.device)
    golden = golden.to(args.device)
    with torch.inference_mode():
        chunk = mixer(inp)
        mixer.chunk_gated_delta_rule = recurrent_adapter
        recurrent = mixer(inp)
    report = {
        "layer": args.layer,
        "tokens": inp.shape[1],
        "checkpoint_index_sha256": sha256(args.checkpoint / "model.safetensors.index.json"),
        "reference_sha256": sha256(args.reference),
        "hf_chunk_reproduces_reference_bitwise": bool(torch.equal(chunk, golden)),
        "chunk_vs_reference": error(chunk, golden),
        "recurrent_vs_reference": error(recurrent, golden),
        "recurrent_vs_chunk": error(recurrent, chunk),
        "rows": {
            str(i): {
                "chunk_vs_reference": error(chunk[:, i], golden[:, i]),
                "recurrent_vs_reference": error(recurrent[:, i], golden[:, i]),
                "recurrent_vs_chunk": error(recurrent[:, i], chunk[:, i]),
            }
            for i in (147, 890) if i < inp.shape[1]
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
