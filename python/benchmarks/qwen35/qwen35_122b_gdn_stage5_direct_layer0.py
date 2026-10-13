#!/usr/bin/env python3
"""Direct GDN stage-5 capture and isolated mixer replay at HF layer-0 input.

Three debug-only one-node SOPs preserve stages 0-5 and copy 3072-column
slices directly from stage-5 scratch to the terminal output. Run GPU only
inside a queued gpu run allocation.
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
    p.add_argument("--layer", type=int, default=0)
    p.add_argument("--rows", type=int, nargs="+", default=[420, 1002, 147, 890])
    p.add_argument("--serial-source", type=Path, required=True)
    p.add_argument("--cpu-threads", type=int, default=8)
    p.add_argument("--cpu-preflight", action="store_true")
    return p.parse_args()


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def cpu_preflight(torch, loader, args):
    assert loader.HIDDEN == 3072
    assert loader.GDN_N_V_HEADS * loader.GDN_HEAD_DIM == 8192
    assert args.layer == 0 and len(set(args.rows)) == len(args.rows)
    assert all(0 <= r < 1024 for r in args.rows)
    assert 1 <= args.cpu_threads <= 32
    assert args.lib.is_file() and args.serial_source.is_file()
    assert sha256(args.lib) == "103e9d663af232cbbc335c982a8c9063061d784a15121c853ffcac9cdc49e8fe"
    assert sha256(args.serial_source) == "4873cb258f393d2ae6419a1dd6d136aeb9b2635806f1fe5230c08962f4c82bff"
    assert not torch.cuda.is_initialized()
    from safetensors import safe_open
    with safe_open(str(args.reference), framework="pt", device="cpu") as ref:
        for key in ("embed_out", "layer.0.pre_norm_out", "layer.0.mixer_out"):
            assert tuple(ref.get_slice(key).get_shape()) == (1024, 3072), key
    names = loader.tensor_names(0)
    index = json.loads((args.checkpoint / loader.INDEX_FILENAME).read_text())["weight_map"]
    for field in ("input_norm", "in_proj_qkv", "in_proj_z", "in_proj_b",
                  "in_proj_a", "conv", "a_log", "dt_bias", "gate_norm", "gdn_out"):
        assert names[field] in index, field
    expected = [(0, 3072), (3072, 6144), (6144, 8192)]
    op = (args.repo_root / "models/workerop/qwen3_5_122b_moe/gdn_stage5_slice_debug.cu").read_text()
    sop = (args.repo_root / "models/sop/qwen3_5_122b_moe/mixer_sops.cu").read_text()
    assert sha256(args.repo_root / "models/workerop/qwen3_5_122b_moe/gdn_stage5_slice_debug.cu") == "4597a19d3b1b7ed9601a2d7d6ebc3ca5c1a1a52b0fc56c10d2eae1c665d8674b"
    assert sha256(args.repo_root / "models/sop/qwen3_5_122b_moe/mixer_sops.cu") == "ed7831d0bb2dd15fccbc993d22a5cbbe1586e48b20984409420ae0daf9a59181"
    assert "qwen35_122b_gdn_mixer" in sop
    for i, (lo, hi) in enumerate(expected):
        assert f"GdnStage5SliceBody<{lo}u>" in op
        assert f"qwen35_122b_gdn_stage5_slice{i}" in sop
        assert hi - lo <= loader.HIDDEN
        print(f"direct slice {i}: [{lo},{hi})", flush=True)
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
        residual = ref.get_tensor("embed_out")
    if tuple(residual.shape) != (1024, 3072) or tuple(hf_norm_input.shape) != (1024, 3072):
        raise ValueError("Expected 1024-token, 3072-column exact HF reference")

    names = loader.tensor_names(args.layer)
    fields = ("input_norm", "in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a",
              "conv", "a_log", "dt_bias", "gate_norm", "gdn_out")
    weight_map = json.loads((args.checkpoint / loader.INDEX_FILENAME).read_text())["weight_map"]
    raw = {}
    for field in fields:
        key = names[field]
        with safe_open(str(args.checkpoint / weight_map[key]), framework="pt", device="cpu") as f:
            raw[field] = f.get_tensor(key)
    raw_out_weight = raw["gdn_out"]
    assert tuple(raw_out_weight.shape) == (3072, 8192)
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
        (loader.ROLE_GDN_OUT, loader.linear_kmajor(raw["gdn_out"])),
    )
    dense = []
    for i, (lo, _hi) in enumerate(slices):
        dl = args.layer + i
        dense.extend(DenseWeight(dl, role, data) for role, data in source_weights)
    assert len({(w.layer_idx, w.role) for w in dense}) == len(dense)
    # All three debug layer slots must bind the same tensor objects and roles.
    for i in (1, 2):
        for j in range(len(source_weights)):
            assert dense[i * len(source_weights) + j].data is dense[j].data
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
    with Session([0], synthetic_experts=True, abi=abi, work_slabs=9) as session:
        # One model bind and one session; node kind selects the debug copy
        # offset, while duplicated layer slots select identical source weights.
        first = Pipeline([Node("qwen35_122b_gdn_stage5_slice0", args.layer)], abi)
        session.load_model(first, lambda _: LoadedModel(dense={0: dense}), plan,
                           timeout_ms=120000)
        for i, (lo, hi) in enumerate(slices):
            diag_layer = args.layer + i
            program = Pipeline([Node(f"qwen35_122b_gdn_stage5_slice{i}", diag_layer)], abi)
            if i:
                session.load_program(program.payload(), plan, timeout_ms=120000)
            rid = next(multi.REQUEST_IDS)
            session.submit(rid, residual, 1024, 3072, dtype=DTYPE_F32)
            out = multi._fetch_tensor(session, rid, 1024, 180000)
            if not bool(torch.isfinite(out).all()):
                raise ValueError(f"Nonfinite diagnostic output in slice {i}")
            out_parts.append(out[args.rows, :hi-lo].clone())
            if i == 2 and bool(torch.count_nonzero(out[args.rows, hi-lo:])):
                raise ValueError("third debug slice padding is not zero")
            print(f"TAPID direct stage-5 slice {i} [{lo},{hi}) fetched", flush=True)
        program = Pipeline([Node("qwen35_122b_gdn_mixer", args.layer)], abi)
        session.load_program(program.payload(), plan, timeout_ms=120000)
        rid = next(multi.REQUEST_IDS)
        session.submit(rid, residual, 1024, 3072, dtype=DTYPE_F32)
        isolated_h1 = multi._fetch_tensor(session, rid, 1024, 180000)
    tapid_normed = torch.cat(out_parts, dim=1)
    if tuple(tapid_normed.shape) != (len(args.rows), 8192):
        raise ValueError("Direct stage-5 capture shape mismatch")
    if tuple(isolated_h1.shape) != (1024, 3072):
        raise ValueError("Isolated mixer output shape mismatch")
    golden_h1 = residual + hf_mixer_out
    capture_path = args.output_dir / "gdn-stage5-direct-rows.safetensors"
    # The serial-K FMA kernel is a CPU postprocess; no debug GPU library rebuild.
    import numpy as np
    from qwen35_122b_gdn_projection_order_probe import serial_project
    projected = torch.from_numpy(np.array(serial_project(
        tapid_normed.float().contiguous().numpy(),
        raw_out_weight.float().contiguous().numpy(),
        args.serial_source, args.cpu_threads), copy=True))
    predicted_h1 = residual[args.rows] + projected
    report = {
        "schema": "ep188.gdn.stage5_direct_layer0.v1",
        "layer": args.layer,
        "rows": args.rows,
        "reference_sha256": sha256(args.reference),
        "library_sha256": sha256(args.lib),
        "debug_worker_source_sha256": sha256(args.repo_root / "models/workerop/qwen3_5_122b_moe/gdn_stage5_slice_debug.cu"),
        "sop_source_sha256": sha256(args.repo_root / "models/sop/qwen3_5_122b_moe/mixer_sops.cu"),
        "serial_source_sha256": sha256(args.serial_source),
        "weight_slot_identity": True,
        "hf_chunk_mixer_replays_reference_bitwise": True,
        "method": "debug stage6 copies stage5 scratch; normal mixer reuses slot0; CPU serial-K FMA projects captured rows",
        "per_row": {},
    }
    for j, row in enumerate(args.rows):
        report["per_row"][str(row)] = {
            "tapid_vs_hf_chunk": error_metrics(torch, tapid_normed[j], hf_chunk_normed[j]),
            "tapid_vs_hf_recurrent": error_metrics(torch, tapid_normed[j], hf_recurrent_normed[j]),
            "hf_recurrent_vs_chunk": error_metrics(torch, hf_recurrent_normed[j], hf_chunk_normed[j]),
            "isolated_h1_vs_golden": error_metrics(torch, isolated_h1[row], golden_h1[row]),
            "serial_stage5_h1_vs_isolated": error_metrics(torch, predicted_h1[j], isolated_h1[row]),
            "serial_stage5_h1_bitwise_matches_isolated": bool(torch.equal(predicted_h1[j], isolated_h1[row])),
        }
    save_file({"tapid_normed": tapid_normed.contiguous(),
               "hf_chunk_normed": hf_chunk_normed.contiguous(),
               "hf_recurrent_normed": hf_recurrent_normed.contiguous(),
               "isolated_h1_rows": isolated_h1[args.rows].contiguous(),
               "predicted_h1_rows": predicted_h1.contiguous(),
               "golden_h1_rows": golden_h1[args.rows].contiguous()},
              str(capture_path))
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
