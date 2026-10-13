#!/usr/bin/env python3
"""Compare real HF RMSNorm/GEMM and captured router arithmetic on one layer.

First reproduce saved HF logits with the full original GEMM shape. Only then
interpret alternate normalization/projection combinations. This does not
change router behavior or relax the full-model numerical gate.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "python"), str(Path(__file__).parent)]
from tapid.bench.moe_acceptance import atomic_json, sha256_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "reference-dir", "carrier", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--layer", type=int, required=True)
    parser.add_argument("--tokens", type=int, default=1024)
    args = parser.parse_args()
    if not 0 <= args.layer < 48 or args.tokens < 1:
        parser.error("valid layer and positive token count required")
    if args.output_dir.exists():
        raise FileExistsError("use a new output directory")
    args.output_dir.mkdir(parents=True)
    report = dict(schema="tapid.qwen35_122b.router_math.v1", status="running",
                  layer=args.layer, tokens=args.tokens, precision_fixed=False)
    try:
        run(args, report)
    except BaseException as error:
        report.update(status="failed", error=dict(type=type(error).__name__, message=str(error)))
        raise
    else:
        report["status"] = "completed"
    finally:
        atomic_json(args.output_dir / "report.json", report)
    return 0


def run(args, report):
    import torch
    import transformers
    from safetensors import safe_open
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeRMSNorm
    from models.model_assembly.qwen3_5_122b_moe import loader
    from qwen35_122b_g2_1 import error_metrics

    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    manifest = json.loads((args.reference_dir / "manifest.json").read_text())
    entry = manifest["artifacts"][str(args.tokens)]
    path = args.reference_dir / entry["file"]
    if sha256_file(path) != entry["sha256"]:
        raise ValueError("reference checksum mismatch")
    width = 2 * loader.HIDDEN + 30
    if args.carrier.stat().st_size != args.tokens * width * 4:
        raise ValueError("carrier shape/byte count mismatch")
    carrier = torch.frombuffer(bytearray(args.carrier.read_bytes()), dtype=torch.float32).reshape(args.tokens,width)
    index = json.loads((args.checkpoint / loader.INDEX_FILENAME).read_text())["weight_map"]
    names = loader.tensor_names(args.layer)
    weights = {}
    for key in ("post_norm", "router"):
        with safe_open(str(args.checkpoint / index[names[key]]), framework="pt", device="cpu") as handle:
            weights[key] = handle.get_tensor(names[key])
    config = json.loads((args.checkpoint / "config.json").read_text())
    eps = config.get("text_config", config)["rms_norm_eps"]
    with safe_open(str(path), framework="pt", device="cpu") as reference:
        incoming = reference.get_tensor("embed_out" if args.layer == 0 else f"layer.{args.layer-1}.residual_out")
        h1 = (incoming + reference.get_tensor(f"layer.{args.layer}.mixer_out")).contiguous()
        golden_logits = reference.get_tensor(f"layer.{args.layer}.router_logits")
        golden_ids = reference.get_tensor(f"layer.{args.layer}.router_topk_ids").int()
    if not torch.equal(carrier[:,loader.HIDDEN:2*loader.HIDDEN],h1):
        raise ValueError("use the exact_hf_mixer carrier; its residual payload must match HF bitwise")
    norm = Qwen3_5MoeRMSNorm(loader.HIDDEN,eps=eps).to("cuda:0",dtype=torch.float32)
    with torch.no_grad():
        norm.weight.copy_(weights["post_norm"].to("cuda:0",dtype=torch.float32))
        hf_norm = norm(h1.to("cuda:0"))
        actual_norm = carrier[:,:loader.HIDDEN].contiguous().to("cuda:0")
        router = weights["router"].to("cuda:0",dtype=torch.float32)
        logits = {
            "hf_norm_fp32_projection": torch.nn.functional.linear(hf_norm,router),
            "captured_norm_fp32_projection": torch.nn.functional.linear(actual_norm,router),
            "hf_norm_fp64_projection": torch.nn.functional.linear(hf_norm.double(),router.double()).float(),
            "captured_norm_fp64_projection": torch.nn.functional.linear(actual_norm.double(),router.double()).float(),
        }
        report.update(torch=torch.__version__,transformers=transformers.__version__,cuda=torch.version.cuda,
            gpu=torch.cuda.get_device_name(0),tf32=torch.backends.cuda.matmul.allow_tf32,
            matmul_precision=torch.get_float32_matmul_precision(),reference_sha256=entry["sha256"],
            carrier_sha256=sha256_file(args.carrier),rms_norm_eps=eps,
            normalization_drift=error_metrics(actual_norm.cpu(),hf_norm.cpu()))
        report["cases"] = {}
        for name, gpu_logits in logits.items():
            cpu_logits = gpu_logits.cpu()
            selected = gpu_logits.softmax(-1,dtype=torch.float32).topk(loader.TOPK,dim=-1).indices.cpu().int()
            bad = torch.where((selected.sort(-1).values != golden_ids.sort(-1).values).any(-1))[0].tolist()
            details = []
            for row in bad[:20]:
                top = cpu_logits[row].topk(loader.TOPK+1)
                details.append(dict(row=row,actual_ids=selected[row].tolist(),hf_ids=golden_ids[row].tolist(),
                    top9_ids=top.indices.tolist(),top9_logits=top.values.tolist(),
                    eighth_ninth_margin=float(top.values[-2]-top.values[-1])))
            report["cases"][name] = dict(logits_bitwise_equal_hf=torch.equal(cpu_logits,golden_logits),
                logits_error=error_metrics(cpu_logits,golden_logits),router_set_mismatch_rows=bad,details=details)
            print(name,"bitwise_hf_logits",torch.equal(cpu_logits,golden_logits),"routing_flips",bad,flush=True)
    report["reference_reproduced"] = report["cases"]["hf_norm_fp32_projection"]["logits_bitwise_equal_hf"]
    report["interpretation_gate"] = ("HF logits reproduced bitwise; normalization and projection variants can be compared"
        if report["reference_reproduced"] else "HF logits were not reproduced bitwise; backend/input confounding remains")


if __name__ == "__main__":
    raise SystemExit(main())
