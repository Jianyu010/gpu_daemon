#!/usr/bin/env python3
"""Separate upstream hidden drift, local mixer drift and router arithmetic.

Use the CURRENT first routing divergence from the streamed report, rather than
a historical hardcoded layer. Real checkpoint weights are relabeled to runtime
layer zero because standalone terminal ingest enters that layer. This is an
isolated diagnostic, not full-model or multi-GPU precision acceptance.
"""
from __future__ import annotations
import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT), str(ROOT / "python"), str(Path(__file__).parent)]
from tapid.bench.moe_acceptance import atomic_json, sha256_file, source_manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "reference-dir", "lib", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--layer", type=int, required=True)
    parser.add_argument("--tokens", type=int, default=1024)
    parser.add_argument("--observed-input", type=Path,
                        help="raw F32 residual from the previous actual layer")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--work-slabs", type=int, default=9)
    parser.add_argument("--timeout-ms", type=int, default=180000)
    args = parser.parse_args()
    if not 0 <= args.layer < 48 or args.tokens < 1 or args.repeats < 2:
        parser.error("layer must be 0..47, tokens positive, and repeats at least two")
    if args.output_dir.exists():
        raise FileExistsError("use a new diagnostic output directory")
    args.output_dir.mkdir(parents=True)
    report = dict(schema="tapid.qwen35_122b.router_drift.v1", status="running",
                  actual_checkpoint_layer=args.layer, runtime_layer=0, tokens=args.tokens,
                  precision_fixed=False, cases={},
                  semantics="isolated router on HF mixer residual; mixer/router on HF and actual incoming hidden")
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
    from safetensors import safe_open
    from tapid.bench.abi import Abi, N_ROWS_BUFFER
    from tapid.bench.session import Deployment, LoadedModel, Session
    from tapid.bench.pipeline import Node, Pipeline
    from models.model_assembly.qwen3_5_122b_moe import loader
    from qwen35_122b_native_common import compare, submit_fetch
    import qwen35_122b_g2_multi as multi

    torch.set_num_threads(4)
    manifest_path = args.reference_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("layer_count") != 48:
        raise ValueError("a full 48-layer reference is required")
    entry = manifest["artifacts"][str(args.tokens)]
    reference_path = args.reference_dir / entry["file"]
    if sha256_file(reference_path) != entry["sha256"]:
        raise ValueError("reference checksum mismatch")
    report.update(source_manifest=source_manifest(ROOT), library_sha256=sha256_file(args.lib),
                  reference_manifest_sha256=sha256_file(manifest_path),
                  reference_sha256=entry["sha256"], checkpoint_revision=manifest.get("checkpoint_revision"),
                  torch=torch.__version__, cuda=torch.version.cuda)
    index = json.loads((args.checkpoint / loader.INDEX_FILENAME).read_text())["weight_map"]
    names = loader.tensor_names(args.layer)
    raw = {}
    excluded = {"experts_gate_up", "experts_down", "shared_gate_proj", "shared_up_proj", "shared_down_proj"}
    for key, name in names.items():
        if key not in excluded:
            with safe_open(str(args.checkpoint / index[name]), framework="pt", device="cpu") as handle:
                raw[name] = handle.get_tensor(name)
    router_weights = raw[names["router"]]
    dense = [replace(weight, layer_idx=0) for weight in loader.build_dense_weights(
        raw, num_layers=48, layers=[args.layer], include_final=False)]
    abi = Abi(args.lib)
    if args.tokens > abi[N_ROWS_BUFFER]:
        raise ValueError("token rows exceed the compiled input capacity")
    mixer_name = "qwen35_122b_fa_mixer" if args.layer % 4 == 3 else "qwen35_122b_gdn_mixer"
    router = Pipeline([Node("qwen35_122b_router_topk", 0)], abi)
    both = Pipeline([Node(mixer_name, 0), Node("qwen35_122b_router_topk", 0)], abi)
    deployment = Deployment(inflight_quota=1)
    with safe_open(str(reference_path), framework="pt", device="cpu") as reference:
        incoming = reference.get_tensor("embed_out" if args.layer == 0
                                        else f"layer.{args.layer - 1}.residual_out")
        golden_h1 = (incoming + reference.get_tensor(f"layer.{args.layer}.mixer_out")).contiguous()
        golden_ids = reference.get_tensor(f"layer.{args.layer}.router_topk_ids").int()
        golden_logits = reference.get_tensor(f"layer.{args.layer}.router_logits")
        inputs = [("exact_hf_mixer", router, golden_h1), ("exact_hf_incoming", both, incoming)]
        if args.observed_input:
            expected_bytes = args.tokens * loader.HIDDEN * 4
            if args.observed_input.stat().st_size != expected_bytes:
                raise ValueError("observed input byte count does not match the requested F32 shape")
            observed = torch.frombuffer(bytearray(args.observed_input.read_bytes()),
                                        dtype=torch.float32).reshape(args.tokens, loader.HIDDEN)
            report["observed_input"] = dict(path=str(args.observed_input.resolve()),
                sha256=sha256_file(args.observed_input), drift_vs_hf=compare(observed, incoming))
            inputs.append(("observed_incoming", both, observed))
        with Session([args.gpu], synthetic_experts=False, abi=abi,
                     work_slabs=args.work_slabs, recv_ring_depth=1) as session:
            session.load_model(both, lambda _: LoadedModel(dense={0: dense}), deployment,
                               timeout_ms=args.timeout_ms)
            for name, pipeline, hidden in inputs:
                samples = []
                for repeat in range(args.repeats):
                    session.load_program(pipeline.payload(), deployment, timeout_ms=args.timeout_ms)
                    carrier = submit_fetch(session, hidden, 2 * loader.HIDDEN + 30, args.timeout_ms)
                    ids = carrier[:, 2 * loader.HIDDEN::3].contiguous().view(torch.int32)[:, :loader.TOPK]
                    bad = torch.where((ids.sort(-1).values != golden_ids.sort(-1).values).any(-1))[0]
                    def top(values):
                        selected = values.topk(loader.TOPK + 1)
                        return dict(ids=selected.indices.tolist(), values=selected.values.tolist(),
                                    eighth_ninth_margin=float(selected.values[-2] - selected.values[-1]))
                    details = []
                    for row in bad.tolist()[:20]:
                        actual_logits = carrier[row, :loader.HIDDEN].double() @ router_weights.double().T
                        details.append(dict(row=row, actual_ids=ids[row].tolist(),
                            hf_ids=golden_ids[row].tolist(), actual_fp64_logits=top(actual_logits),
                            hf_logits=top(golden_logits[row]), hf_probs=top(golden_logits[row].softmax(-1))))
                    destination = args.output_dir / f"{name}-r{repeat}-carrier.f32"
                    destination.write_bytes(multi._raw_bytes(carrier))
                    sample = dict(repeat=repeat, router_set_mismatch_rows=bad.tolist(),
                        router_order_mismatch_rows=int((ids != golden_ids).any(-1).sum()),
                        mixer_residual=compare(carrier[:, loader.HIDDEN:2 * loader.HIDDEN], golden_h1),
                        carrier_sha256=sha256_file(destination), details=details)
                    samples.append(sample)
                    report["cases"][name] = dict(samples=samples,
                        repeat_identity=len({s["carrier_sha256"] for s in samples}) == 1)
                    atomic_json(args.output_dir / "report.json", report)
                    print(f"{name} repeat={repeat} mismatch_rows={bad.tolist()} mixer_rel_rms={sample['mixer_residual']['rel_rms']}", flush=True)
    report["summary"] = {name: dict(
        router_set_matches_hf=all(not s["router_set_mismatch_rows"] for s in case["samples"]),
        repeat_identity=case["repeat_identity"]) for name, case in report["cases"].items()}
    if all(report["summary"][name]["router_set_matches_hf"] for name in ("exact_hf_mixer", "exact_hf_incoming")):
        report["interpretation"] = (
            "Exact HF inputs preserve the expert sets. Any flip on observed incoming hidden supports upstream accumulated drift; it does not identify the upstream operation."
            if "observed_incoming" in report["summary"] and not report["summary"]["observed_incoming"]["router_set_matches_hf"] else
            "These isolated cases preserve the expert sets; compare original carrier and library provenance before attributing the full-run flip.")
    else:
        report["interpretation"] = "An exact HF input already changes routing; inspect the corresponding router/mixer case before attributing the flip to earlier layers."


if __name__ == "__main__":
    raise SystemExit(main())
