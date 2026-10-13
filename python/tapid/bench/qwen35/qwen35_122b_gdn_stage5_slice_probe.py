#!/usr/bin/env python3
"""Diagnose GDN stage-5 output at HF layer-34 input; GPU work needs queued gpu run.

Three one-node TAPID programs use identical layer-34 weights except BF16 identity
slices in stage-6 GdnOut. Subtracting the known input residual from each result
recovers stage-5 gate-norm columns, subject to FP32 residual-add rounding.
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


def identity_slice(torch, start, width=3072, value_dim=8192):
    w = torch.zeros((value_dim, width), dtype=torch.bfloat16)
    n = min(width, value_dim - start)
    if n > 0:
        j = torch.arange(n)
        w[start + j, j] = 1
    return w


def cpu_preflight(torch, loader, args):
    assert loader.HIDDEN == 3072
    assert loader.GDN_N_V_HEADS * loader.GDN_HEAD_DIM == 8192
    assert args.layer == 34
    assert args.rows == [147, 890] or all(0 <= r < 1024 for r in args.rows)
    expected = [(0, 3072), (3072, 6144), (6144, 8192)]
    for i, (lo, hi) in enumerate(expected):
        w = identity_slice(torch, lo)
        assert w.shape == (8192, 3072) and w.dtype == torch.bfloat16
        assert int(w.sum().item()) == hi - lo
        probe = torch.zeros(8192, dtype=torch.float32)
        probe[lo:hi] = torch.arange(hi - lo, dtype=torch.float32) + 1
        projected = probe @ w.float()
        assert torch.equal(projected[:hi-lo], probe[lo:hi])
        assert int(torch.count_nonzero(projected[hi-lo:])) == 0
        print(f"slice {i}: [{lo},{hi}) -> diag layer {args.layer+i}, OK", flush=True)
    return expected


def recurrent_adapter(query, key, value, g, beta, initial_state=None,
                      output_final_state=False, use_qk_l2norm_in_kernel=False,
                      **_kwargs):
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import torch_recurrent_gated_delta_rule
    return torch_recurrent_gated_delta_rule(
        query, key, value, g, beta, initial_state, output_final_state,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel)


def error_metrics(torch, a, b):
    d = a.double() - b.double()
    return {
        "rms": float(d.square().mean().sqrt()),
        "max_abs": float(d.abs().max()),
        "rel_rms": float(d.square().mean().sqrt() / b.double().square().mean().sqrt()),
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
    torch.set_num_threads(4)
    slices = cpu_preflight(torch, loader, args)
    if args.cpu_preflight:
        print("CPU preflight passed; no CUDA initialized", flush=True)
        return 0
    if not torch.cuda.is_available():
        raise RuntimeError("GPU run requires a queued gpu run allocation")
    from transformers import AutoConfig
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeGatedDeltaNet
    from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as hfmod
    if hfmod.chunk_gated_delta_rule is not None:
        raise RuntimeError("HF external chunk fast path differs from validated reference")
    if args.layer + 2 >= loader.FULL_NUM_LAYERS:
        raise ValueError("Need three unused diagnostic layer indices below 48")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with safe_open(str(args.reference), framework="pt", device="cpu") as ref:
        hf_norm_input = ref.get_tensor(f"layer.{args.layer}.pre_norm_out")
        hf_mixer_out = ref.get_tensor(f"layer.{args.layer}.mixer_out")
        residual = ref.get_tensor(f"layer.{args.layer-1}.residual_out")
    if tuple(residual.shape) != (1024, 3072) or tuple(hf_norm_input.shape) != (1024, 3072):
        raise ValueError("Expected 1024-token, 3072-column exact HF reference")

    names = loader.tensor_names(args.layer)
    fields = ("input_norm", "in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a",
              "conv", "a_log", "dt_bias", "gate_norm")
    weight_map = json.loads((args.checkpoint / loader.INDEX_FILENAME).read_text())["weight_map"]
    raw = {}
    for field in fields:
        key = names[field]
        with safe_open(str(args.checkpoint / weight_map[key]), framework="pt", device="cpu") as f:
            raw[field] = f.get_tensor(key)
    proj = loader.layout_gdn_projections(raw["in_proj_qkv"], raw["in_proj_z"],
                                          raw["in_proj_b"], raw["in_proj_a"], raw["conv"])
    source_weights = (
        (loader.ROLE_GDN_NORM_SCALE, loader.qwen_rms_scale(raw["input_norm"])),
        (loader.ROLE_GDN_INPUT_QKVZ, proj["qkvz"]),
        (loader.ROLE_GDN_INPUT_BA, proj["ba"]),
        (loader.ROLE_GDN_CONV, proj["conv"]),
        (loader.ROLE_GDN_A_LOG, raw["a_log"].contiguous()),
        (loader.ROLE_GDN_DT_BIAS, raw["dt_bias"].contiguous()),
        (loader.ROLE_GDN_GATE_NORM, raw["gate_norm"].contiguous()),
    )
    dense = []
    for i, (lo, _hi) in enumerate(slices):
        dl = args.layer + i
        dense.extend(DenseWeight(dl, role, data) for role, data in source_weights)
        dense.append(DenseWeight(dl, loader.ROLE_GDN_OUT, identity_slice(torch, lo)))
    assert len({(w.layer_idx, w.role) for w in dense}) == len(dense)
    del raw, proj

    config = AutoConfig.from_pretrained(args.checkpoint, local_files_only=True,
                                       trust_remote_code=False).text_config
    with torch.device("meta"):
        mixer = Qwen3_5MoeGatedDeltaNet(config, args.layer)
    mixer.to_empty(device="cuda:0")
    hf_state = mixer.state_dict(keep_vars=True)
    # HF state names have the same leaf names as the checkpoint linear_attn block.
    prefix = f"model.language_model.layers.{args.layer}.linear_attn."
    with torch.no_grad():
        for name, param in hf_state.items():
            key = prefix + name
            with safe_open(str(args.checkpoint / weight_map[key]), framework="pt", device="cpu") as f:
                value = f.get_tensor(key)
            param.copy_(value.to("cuda:0", dtype=torch.float32))
    if mixer.out_proj.bias is not None:
        raise RuntimeError("HF out_proj unexpectedly has bias")
    mixer.eval()
    captured = {}
    def hook(_module, inputs):
        captured["normed"] = inputs[0].detach()[0, args.rows].cpu().float().clone()
    h = mixer.out_proj.register_forward_pre_hook(hook)
    with torch.inference_mode():
        chunk = mixer(hf_norm_input.unsqueeze(0).to("cuda:0"))
    h.remove()
    if not torch.equal(chunk.cpu()[0], hf_mixer_out):
        raise ValueError("HF chunk replay does not reproduce saved mixer output bitwise")
    hf_chunk_normed = captured["normed"]
    mixer.chunk_gated_delta_rule = recurrent_adapter
    h = mixer.out_proj.register_forward_pre_hook(hook)
    with torch.inference_mode():
        mixer(hf_norm_input.unsqueeze(0).to("cuda:0"))
    h.remove()
    hf_recurrent_normed = captured["normed"]
    del mixer
    torch.cuda.empty_cache()

    abi = Abi(args.lib)
    plan = Deployment()
    out_parts = []
    paired_chunk_parts = []
    paired_recurrent_parts = []
    residual_ulp_parts = []
    with Session([0], synthetic_experts=True, abi=abi, work_slabs=9) as session:
        # One model bind and one session; changing only the node layer selects a
        # different identity-slice role-19 weight without runtime rebinding.
        first = Pipeline([Node("qwen35_122b_gdn_mixer", args.layer)], abi)
        session.load_model(first, lambda _: LoadedModel(dense={0: dense}), plan,
                           timeout_ms=120000)
        for i, (lo, hi) in enumerate(slices):
            diag_layer = args.layer + i
            program = Pipeline([Node("qwen35_122b_gdn_mixer", diag_layer)], abi)
            if i:
                session.load_program(program.payload(), plan, timeout_ms=120000)
            rid = next(multi.REQUEST_IDS)
            session.submit(rid, residual, 1024, 3072, dtype=DTYPE_F32)
            out = multi._fetch_tensor(session, rid, 1024, 180000)
            if not bool(torch.isfinite(out).all()):
                raise ValueError(f"Nonfinite diagnostic output in slice {i}")
            width = hi - lo
            res = residual[args.rows, :width]
            out_parts.append(out[args.rows, :width].clone())
            # Compare in the actual FP32 mixer-output domain: both sides add
            # the same residual, avoiding cancellation from subtracting it.
            paired_chunk_parts.append(res + hf_chunk_normed[:, lo:hi])
            paired_recurrent_parts.append(res + hf_recurrent_normed[:, lo:hi])
            residual_ulp_parts.append(torch.nextafter(
                res, torch.full_like(res, float("inf"))) - res)
            print(f"TAPID gate-norm slice {i} [{lo},{hi}) fetched", flush=True)
    tapid_paired = torch.cat(out_parts, dim=1)
    hf_chunk_paired = torch.cat(paired_chunk_parts, dim=1)
    hf_recurrent_paired = torch.cat(paired_recurrent_parts, dim=1)
    tapid_normed = torch.cat([
        (out_parts[i].double() - residual[args.rows, :hi-lo].double()).float()
        for i, (lo, hi) in enumerate(slices)], dim=1)
    if tuple(tapid_normed.shape) != (len(args.rows), 8192):
        raise ValueError("Reconstructed TAPID gate-norm shape mismatch")
    ulp = torch.cat(residual_ulp_parts, dim=1).double()
    report = {
        "schema": "ep188.gdn.stage5_identity_slice.v1",
        "layer": args.layer,
        "rows": args.rows,
        "reference_sha256": sha256(args.reference),
        "library_sha256": sha256(args.lib),
        "hf_chunk_mixer_replays_reference_bitwise": True,
        "method": "three BF16 identity-slice GdnOut weights; TAPID output minus exact input residual",
        "rounding_floor_estimate": "FP32 residual-add ULP measured on input residual columns; not an exact error bound",
        "per_row": {},
    }
    for j, row in enumerate(args.rows):
        report["per_row"][str(row)] = {
            "tapid_paired_vs_hf_chunk_paired": error_metrics(
                torch, tapid_paired[j], hf_chunk_paired[j]),
            "tapid_paired_vs_hf_recurrent_paired": error_metrics(
                torch, tapid_paired[j], hf_recurrent_paired[j]),
            "tapid_reconstructed_vs_hf_chunk": error_metrics(
                torch, tapid_normed[j], hf_chunk_normed[j]),
            "tapid_reconstructed_vs_hf_recurrent": error_metrics(
                torch, tapid_normed[j], hf_recurrent_normed[j]),
            "hf_recurrent_vs_chunk": error_metrics(torch, hf_recurrent_normed[j], hf_chunk_normed[j]),
            "residual_add_ulp_rms": float(ulp[j].square().mean().sqrt()),
        }
    save_file({"tapid_normed": tapid_normed.contiguous(),
               "hf_chunk_normed": hf_chunk_normed.contiguous(),
               "hf_recurrent_normed": hf_recurrent_normed.contiguous(),
               "tapid_paired": tapid_paired.contiguous(),
               "hf_chunk_paired": hf_chunk_paired.contiguous(),
               "hf_recurrent_paired": hf_recurrent_paired.contiguous()},
              str(args.output_dir / "gdn-stage5-rows.safetensors"))
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
