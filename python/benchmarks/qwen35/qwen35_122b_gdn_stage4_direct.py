#!/usr/bin/env python3
"""Direct no-residual capture of GDN stage-4 scan output and z at HF layer-34 input.

Six debug-only one-node SOPs preserve stages 0-4 and copy 3072-column
slices directly from stage-4 scratch to the terminal output. Run GPU only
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
    assert loader.GDN_N_V_HEADS * loader.GDN_HEAD_DIM == 8192
    assert args.layer == 34 and all(0 <= r < 1024 for r in args.rows)
    expected = [(i * loader.HIDDEN, min((i + 1) * loader.HIDDEN, 16384))
                for i in range(6)]
    op = (args.repo_root / "models/workerop/qwen3_5_122b_moe/gdn_stage4_slice_debug.cu").read_text()
    sop = (args.repo_root / "models/sop/qwen3_5_122b_moe/mixer_sops.cu").read_text()
    assert expected[-1] == (15360, 16384)
    for i, (lo, hi) in enumerate(expected):
        assert f"GdnStage4SliceBody<{lo}u>" in op
        assert f"qwen35_122b_gdn_stage4_slice{i}" in sop
        assert hi - lo <= loader.HIDDEN
        print(f"direct stage4 slice {i}: [{lo},{hi})", flush=True)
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
    if args.layer + 5 >= loader.FULL_NUM_LAYERS:
        raise ValueError("Need six diagnostic layer indices below 48")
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
    captured = {}
    def hook(_module, inputs):
        core, z = inputs[:2]
        if tuple(core.shape) != (1024 * 64, 128) or core.shape != z.shape:
            raise ValueError(f"unexpected HF pre-norm scan/z shape: {tuple(core.shape)}, {tuple(z.shape)}")
        captured["core"] = core.detach().reshape(1024, 8192)[args.rows].cpu().float().clone()
        captured["z"] = z.detach().reshape(1024, 8192)[args.rows].cpu().float().clone()
    h = mixer.norm.register_forward_pre_hook(hook)
    with torch.inference_mode():
        chunk = mixer(hf_norm_input.unsqueeze(0).to("cuda:0"))
    h.remove()
    if not torch.equal(chunk.cpu()[0], hf_mixer_out):
        raise ValueError("HF chunk replay does not reproduce saved mixer output bitwise")
    hf_chunk_core, hf_chunk_z = captured["core"], captured["z"]
    mixer.chunk_gated_delta_rule = recurrent_adapter
    h = mixer.norm.register_forward_pre_hook(hook)
    with torch.inference_mode():
        mixer(hf_norm_input.unsqueeze(0).to("cuda:0"))
    h.remove()
    hf_recurrent_core, hf_recurrent_z = captured["core"], captured["z"]
    if not torch.equal(hf_chunk_z, hf_recurrent_z):
        raise ValueError("HF chunk/recurrent z differs despite shared projection path")
    del mixer
    torch.cuda.empty_cache()

    abi = Abi(args.lib)
    plan = Deployment()
    out_parts = []
    with Session([0], synthetic_experts=True, abi=abi, work_slabs=9) as session:
        # One model bind and one session; node kind selects the debug copy
        # offset, while duplicated layer slots select identical source weights.
        first = Pipeline([Node("qwen35_122b_gdn_stage4_slice0", args.layer)], abi)
        session.load_model(first, lambda _: LoadedModel(dense={0: dense}), plan,
                           timeout_ms=120000)
        for i, (lo, hi) in enumerate(slices):
            diag_layer = args.layer + i
            program = Pipeline([Node(f"qwen35_122b_gdn_stage4_slice{i}", diag_layer)], abi)
            if i:
                session.load_program(program.payload(), plan, timeout_ms=120000)
            rid = next(multi.REQUEST_IDS)
            session.submit(rid, residual, 1024, 3072, dtype=DTYPE_F32)
            out = multi._fetch_tensor(session, rid, 1024, 180000)
            if not bool(torch.isfinite(out).all()):
                raise ValueError(f"Nonfinite diagnostic output in slice {i}")
            out_parts.append(out[args.rows, :hi-lo].clone())
            if i == 5 and bool(torch.count_nonzero(out[args.rows, hi-lo:])):
                raise ValueError("sixth debug slice padding is not zero")
            print(f"TAPID direct stage-4 slice {i} [{lo},{hi}) fetched", flush=True)
    tapid_stage4 = torch.cat(out_parts, dim=1)
    if tuple(tapid_stage4.shape) != (len(args.rows), 16384):
        raise ValueError("Direct stage-4 capture shape mismatch")
    tapid_core, tapid_z = tapid_stage4[:, :8192], tapid_stage4[:, 8192:]
    report = {
        "schema": "ep188.gdn.stage4_direct_no_residual.v1",
        "layer": args.layer,
        "rows": args.rows,
        "reference_sha256": sha256(args.reference),
        "library_sha256": sha256(args.lib),
        "hf_chunk_mixer_replays_reference_bitwise": True,
        "method": "debug-only terminal copies raw stage4 [scan_out | z] scratch",
        "per_row": {},
    }
    for j, row in enumerate(args.rows):
        report["per_row"][str(row)] = {
            "tapid_scan_vs_hf_chunk": error_metrics(torch, tapid_core[j], hf_chunk_core[j]),
            "tapid_scan_vs_hf_recurrent": error_metrics(torch, tapid_core[j], hf_recurrent_core[j]),
            "hf_recurrent_scan_vs_chunk": error_metrics(torch, hf_recurrent_core[j], hf_chunk_core[j]),
            "tapid_z_vs_hf": error_metrics(torch, tapid_z[j], hf_chunk_z[j]),
        }
    save_file({"tapid_scan": tapid_core.contiguous(),
               "tapid_z": tapid_z.contiguous(),
               "hf_chunk_scan": hf_chunk_core.contiguous(),
               "hf_recurrent_scan": hf_recurrent_core.contiguous(),
               "hf_z": hf_chunk_z.contiguous()},
              str(args.output_dir / "gdn-stage4-direct-rows.safetensors"))
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
