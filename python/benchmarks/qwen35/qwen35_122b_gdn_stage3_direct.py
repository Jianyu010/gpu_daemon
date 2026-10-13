#!/usr/bin/env python3
"""Direct no-residual capture of GDN stage-3 scan-prepared q/k/v/z/g/beta at HF layer-34 input.

Seven debug-only one-node SOPs preserve stages 0-3 and copy 3072-column
slices directly from stage-3 scratch to the terminal output. Run GPU only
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
    p.add_argument("--stage4-capture", type=Path)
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
        assert f"qwen35_122b_gdn_stage3_slice{i}" in sop
        assert hi - lo <= loader.HIDDEN
        print(f"direct stage3 slice {i}: [{lo},{hi})", flush=True)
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
              "conv", "a_log", "dt_bias")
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
    def capture_rule(target, bucket):
        def wrapped(query, key, value, **kwargs):
            q = query[0, args.rows].reshape(len(args.rows), 16, 4, 128)
            k = key[0, args.rows].reshape(len(args.rows), 16, 4, 128)
            if not torch.equal(q, q[:, :, :1].expand_as(q)) or not torch.equal(
                    k, k[:, :, :1].expand_as(k)):
                raise ValueError("HF q/k GQA repeat groups are not identical")
            bucket["q"] = hfmod.l2norm(q[:, :, 0], dim=-1, eps=1e-6).reshape(len(args.rows), 2048).cpu().clone()
            bucket["k"] = hfmod.l2norm(k[:, :, 0], dim=-1, eps=1e-6).reshape(len(args.rows), 2048).cpu().clone()
            bucket["v"] = value[0, args.rows].reshape(len(args.rows), 8192).cpu().float().clone()
            bucket["g"] = kwargs["g"][0, args.rows].cpu().float().clone()
            bucket["beta"] = kwargs["beta"][0, args.rows].cpu().float().clone()
            return target(query, key, value, **kwargs)
        return wrapped
    def capture_z(bucket):
        def hook(_module, inputs):
            z = inputs[1]
            if tuple(z.shape) != (1024 * 64, 128):
                raise ValueError(f"unexpected HF z shape: {tuple(z.shape)}")
            bucket["z"] = z.detach().reshape(1024, 8192)[args.rows].cpu().float().clone()
        return hook
    chunk_fields = {}
    chunk_target = mixer.chunk_gated_delta_rule
    mixer.chunk_gated_delta_rule = capture_rule(chunk_target, chunk_fields)
    h = mixer.norm.register_forward_pre_hook(capture_z(chunk_fields))
    with torch.inference_mode():
        chunk = mixer(hf_norm_input.unsqueeze(0).to("cuda:0"))
    h.remove()
    if not torch.equal(chunk.cpu()[0], hf_mixer_out):
        raise ValueError("HF chunk replay does not reproduce saved mixer output bitwise")
    recurrent_fields = {}
    mixer.chunk_gated_delta_rule = capture_rule(recurrent_adapter, recurrent_fields)
    h = mixer.norm.register_forward_pre_hook(capture_z(recurrent_fields))
    with torch.inference_mode():
        mixer(hf_norm_input.unsqueeze(0).to("cuda:0"))
    h.remove()
    for key in ("q", "k", "v", "z", "g", "beta"):
        if not torch.equal(chunk_fields[key], recurrent_fields[key]):
            raise ValueError(f"HF chunk/recurrent stage3 input {key} differs")
    del mixer
    torch.cuda.empty_cache()

    abi = Abi(args.lib)
    plan = Deployment()
    out_parts = []
    with Session([0], synthetic_experts=True, abi=abi, work_slabs=9) as session:
        # One model bind and one session; node kind selects the debug copy
        # offset, while duplicated layer slots select identical source weights.
        first = Pipeline([Node("qwen35_122b_gdn_stage3_slice0", args.layer)], abi)
        session.load_model(first, lambda _: LoadedModel(dense={0: dense}), plan,
                           timeout_ms=120000)
        for i, (lo, hi) in enumerate(slices):
            diag_layer = args.layer + i
            program = Pipeline([Node(f"qwen35_122b_gdn_stage3_slice{i}", diag_layer)], abi)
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
            print(f"TAPID direct stage-3 slice {i} [{lo},{hi}) fetched", flush=True)
    tapid_stage3 = torch.cat(out_parts, dim=1)
    if tuple(tapid_stage3.shape) != (len(args.rows), 20612):
        raise ValueError("Direct stage-3 capture shape mismatch")
    tapid = {
        "q": tapid_stage3[:, :2048],
        "k": tapid_stage3[:, 2048:4096],
        "v": tapid_stage3[:, 4096:12288],
        "z": tapid_stage3[:, 12288:20480],
        "g": tapid_stage3[:, 20480:20544],
        "beta": tapid_stage3[:, 20544:20608],
    }
    expected_dims = torch.tensor([16, 128, 64, 128], dtype=torch.float32)
    if not torch.equal(tapid_stage3[:, 20608:], expected_dims.expand(len(args.rows), 4)):
        raise ValueError("TAPID prepared dimension tail differs from model contract")
    if args.stage4_capture is not None:
        with safe_open(str(args.stage4_capture), framework="pt", device="cpu") as prior:
            prior_z = prior.get_tensor("tapid_z")
        if not torch.equal(tapid["z"], prior_z):
            raise ValueError("Stage3 z differs from prior stage4 pass-through capture")
    report = {
        "schema": "ep188.gdn.stage3_direct_no_residual.v1",
        "layer": args.layer,
        "rows": args.rows,
        "reference_sha256": sha256(args.reference),
        "library_sha256": sha256(args.lib),
        "hf_chunk_mixer_replays_reference_bitwise": True,
        "hf_chunk_recurrent_stage3_inputs_bitwise_equal": True,
        "stage3_z_equals_prior_stage4_bitwise": True if args.stage4_capture else None,
        "method": "debug-only terminal copies raw stage3 [q_norm|k_norm|v|z|g|beta|dims] scratch",
        "per_row": {},
    }
    for j, row in enumerate(args.rows):
        report["per_row"][str(row)] = {
            field: error_metrics(torch, tapid[field][j], chunk_fields[field][j])
            for field in ("q", "k", "v", "z", "g", "beta")
        }
    saved = {"tapid_" + key: value.contiguous() for key, value in tapid.items()}
    saved.update({"hf_" + key: value.contiguous() for key, value in chunk_fields.items()})
    save_file(saved, str(args.output_dir / "gdn-stage3-direct-rows.safetensors"))
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
