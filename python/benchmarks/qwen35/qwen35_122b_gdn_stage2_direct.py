#!/usr/bin/env python3
"""Direct no-residual capture of GDN stage-2 conv/SiLU and z/b/a at HF layer-34 input.

Seven debug-only one-node SOPs preserve stages 0-2 and copy 3072-column
slices directly from stage-2 scratch to the terminal output. Run GPU only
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
    p.add_argument("--stage3-capture", type=Path)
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


def cpu_preflight(torch, loader, args):
    assert loader.HIDDEN == 3072
    assert loader.GDN_N_K_HEADS == 16 and loader.GDN_N_V_HEADS == 64
    assert loader.GDN_HEAD_DIM == 128
    assert args.layer == 34 and all(0 <= r < 1024 for r in args.rows)
    prepared = 2 * 16 * 128 + 2 * 64 * 128 + 2 * 64 + 4
    assert prepared == 20612
    expected = [(i * loader.HIDDEN, min((i + 1) * loader.HIDDEN, prepared))
                for i in range(7)]
    op = (args.repo_root / "models/workerop/qwen3_5_122b_moe/gdn_stage3_slice_debug.cu").read_text()
    sop = (args.repo_root / "models/sop/qwen3_5_122b_moe/mixer_sops.cu").read_text()
    assert expected[-1] == (18432, 20612)
    for i, (lo, hi) in enumerate(expected):
        assert f"GdnStage3SliceBody<{lo}u>" in op
        assert f"qwen35_122b_gdn_stage2_slice{i}" in sop
        assert hi - lo <= loader.HIDDEN
        print(f"direct stage2 slice {i}: [{lo},{hi})", flush=True)
    return expected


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
    if args.layer + 6 >= loader.FULL_NUM_LAYERS:
        raise ValueError("Need seven diagnostic layer indices below 48")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with safe_open(str(args.reference), framework="pt", device="cpu") as ref:
        hf_norm_input = ref.get_tensor(f"layer.{args.layer}.pre_norm_out")
        hf_mixer_out = ref.get_tensor(f"layer.{args.layer}.mixer_out")
        residual = ref.get_tensor(f"layer.{args.layer-1}.residual_out")
    if tuple(residual.shape) != (1024, 3072) or tuple(hf_norm_input.shape) != (1024, 3072):
        raise ValueError("Expected 1024-token, 3072-column exact HF reference")

    names = loader.tensor_names(args.layer)
    fields = ("input_norm", "in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a",
              "conv")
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
    )
    dense = []
    for i, (lo, _hi) in enumerate(slices):
        dl = args.layer + i
        dense.extend(DenseWeight(dl, role, data) for role, data in source_weights)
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
    if mixer.causal_conv1d_fn is not None:
        raise RuntimeError("HF uses causal-conv fast path; Conv1d hook would not observe it")
    captured = {}
    def hook_proj(key):
        def hook(_module, _inputs, output):
            captured[key] = output.detach()[0, args.rows].cpu().float().clone()
        return hook
    def hook_conv(_module, _inputs, output):
        if tuple(output.shape) != (1, 12288, 1027):
            raise ValueError(f"unexpected HF causal Conv1d output shape: {tuple(output.shape)}")
        conv_silu = torch.nn.functional.silu(output[:, :, :1024])
        captured["conv"] = conv_silu.transpose(1, 2)[0, args.rows].cpu().float().clone()
    handles = [
        mixer.in_proj_z.register_forward_hook(hook_proj("z")),
        mixer.in_proj_b.register_forward_hook(hook_proj("b")),
        mixer.in_proj_a.register_forward_hook(hook_proj("a")),
        mixer.conv1d.register_forward_hook(hook_conv),
    ]
    with torch.inference_mode():
        chunk = mixer(hf_norm_input.unsqueeze(0).to("cuda:0"))
    for handle in handles:
        handle.remove()
    if not torch.equal(chunk.cpu()[0], hf_mixer_out):
        raise ValueError("HF chunk replay does not reproduce saved mixer output bitwise")
    for key, shape in (("conv", (len(args.rows), 12288)),
                       ("z", (len(args.rows), 8192)),
                       ("b", (len(args.rows), 64)),
                       ("a", (len(args.rows), 64))):
        if tuple(captured[key].shape) != shape:
            raise ValueError(f"HF {key} capture shape differs from {shape}")
    del mixer
    torch.cuda.empty_cache()

    abi = Abi(args.lib)
    plan = Deployment()
    out_parts = []
    with Session([0], synthetic_experts=True, abi=abi, work_slabs=9) as session:
        # One model bind and one session; node kind selects the debug copy
        # offset, while duplicated layer slots select identical source weights.
        first = Pipeline([Node("qwen35_122b_gdn_stage2_slice0", args.layer)], abi)
        session.load_model(first, lambda _: LoadedModel(dense={0: dense}), plan,
                           timeout_ms=120000)
        for i, (lo, hi) in enumerate(slices):
            diag_layer = args.layer + i
            program = Pipeline([Node(f"qwen35_122b_gdn_stage2_slice{i}", diag_layer)], abi)
            if i:
                session.load_program(program.payload(), plan, timeout_ms=120000)
            rid = next(multi.REQUEST_IDS)
            session.submit(rid, residual, 1024, 3072, dtype=DTYPE_F32)
            out = multi._fetch_tensor(session, rid, 1024, 180000)
            if not bool(torch.isfinite(out).all()):
                raise ValueError(f"Nonfinite diagnostic output in slice {i}")
            out_parts.append(out[args.rows, :hi-lo].clone())
            if i == 6 and bool(torch.count_nonzero(out[args.rows, hi-lo:])):
                raise ValueError("seventh debug slice padding is not zero")
            print(f"TAPID direct stage-2 slice {i} [{lo},{hi}) fetched", flush=True)
    tapid_stage2 = torch.cat(out_parts, dim=1)
    if tuple(tapid_stage2.shape) != (len(args.rows), 20612):
        raise ValueError("Direct stage-2 capture shape mismatch")
    tapid = {
        "conv_q": tapid_stage2[:, :2048],
        "conv_k": tapid_stage2[:, 2048:4096],
        "conv_v": tapid_stage2[:, 4096:12288],
        "z": tapid_stage2[:, 12288:20480],
        "b": tapid_stage2[:, 20480:20544],
        "a": tapid_stage2[:, 20544:20608],
    }
    expected_dims = torch.tensor([16, 128, 64, 128], dtype=torch.float32)
    if not torch.equal(tapid_stage2[:, 20608:], expected_dims.expand(len(args.rows), 4)):
        raise ValueError("TAPID stage2 dimension tail differs from model contract")
    cross_stage = None
    if args.stage3_capture is not None:
        with safe_open(str(args.stage3_capture), framework="pt", device="cpu") as prior:
            prior_z = prior.get_tensor("tapid_z")
            prior_v = prior.get_tensor("tapid_v")
        if not torch.equal(tapid["z"], prior_z) or not torch.equal(tapid["conv_v"], prior_v):
            raise ValueError("Stage2 z/v differs from stage3 pass-through capture")
        cross_stage = True
    hf = {
        "conv_q": captured["conv"][:, :2048],
        "conv_k": captured["conv"][:, 2048:4096],
        "conv_v": captured["conv"][:, 4096:12288],
        "z": captured["z"],
        "b": captured["b"],
        "a": captured["a"],
    }
    report = {
        "schema": "ep188.gdn.stage2_direct_no_residual.v1",
        "layer": args.layer,
        "rows": args.rows,
        "reference_sha256": sha256(args.reference),
        "library_sha256": sha256(args.lib),
        "hf_chunk_mixer_replays_reference_bitwise": True,
        "stage2_z_v_equal_prior_stage3_bitwise": cross_stage,
        "method": "debug-only terminal copies raw stage2 [conv_q|conv_k|conv_v|z|b|a|dims] scratch",
        "per_row": {},
    }
    for j, row in enumerate(args.rows):
        report["per_row"][str(row)] = {
            field: error_metrics(torch, tapid[field][j], hf[field][j])
            for field in ("conv_q", "conv_k", "conv_v", "z", "b", "a")
        }
    saved = {"tapid_" + key: value.contiguous() for key, value in tapid.items()}
    saved.update({"hf_" + key: value.contiguous() for key, value in hf.items()})
    save_file(saved, str(args.output_dir / "gdn-stage2-direct-rows.safetensors"))
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
