#!/usr/bin/env python3
"""Memory-bounded arithmetic diagnosis with one fresh process per real layer.

Exact F32 hidden bytes pass between processes. This is not resident EP8
acceptance. Establish four-layer resident equivalence before full48 diagnosis.
Device globals and borrowed tables do not survive a layer boundary.
"""
from __future__ import annotations
import argparse
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "python"), str(Path(__file__).parent)]
import qwen35_122b_g2_multi as multi
from tapid.bench.moe_acceptance import atomic_json, source_manifest


def child(a):
    import torch
    from safetensors import safe_open
    from tapid.bench.abi import Abi, N_ROWS_BUFFER
    from tapid.bench.pipeline import Node, Pipeline
    from tapid.bench.session import LoadedModel, Deployment, Session
    from models.model_assembly.qwen3_5_122b_moe import loader
    from qwen35_122b_native_common import load_layer, submit_fetch, compare
    torch.set_num_threads(4)
    layer = a.child_layer
    abi = Abi(a.lib)
    if max(a.token_lengths) * (loader.TOPK + 2) > abi[N_ROWS_BUFFER]:
        raise ValueError("combine exceeds compiled row capacity")
    manifest = json.loads((a.reference_dir / "manifest.json").read_text())
    raw = load_layer(a.checkpoint, layer)
    if layer == a.layers - 1:
        weight_map = json.loads((a.checkpoint / loader.INDEX_FILENAME).read_text())["weight_map"]
        with safe_open(str(a.checkpoint / weight_map[loader.FINAL_NORM_NAME]),
                       framework="pt", device="cpu") as handle:
            raw[loader.FINAL_NORM_NAME] = handle.get_tensor(loader.FINAL_NORM_NAME)
    dense = loader.build_dense_weights(raw, num_layers=a.layers, layers=[layer],
                                      include_final=layer == a.layers - 1)
    experts = loader.build_expert_bindings(raw, device=f"cuda:{a.gpu}",
                                          num_layers=a.layers, layers=[layer])
    # A standalone terminal request enters runtime layer zero. Relabel only
    # descriptor keys, retaining the actual checkpoint layer and mixer type.
    dense = [replace(weight, layer_idx=0) for weight in dense]
    experts = [replace(weight, layer=0) for weight in experts]
    model = LoadedModel(dense={0: dense}, experts={0: experts})
    del raw
    mixer = "qwen35_122b_fa_mixer" if layer % 4 == 3 else "qwen35_122b_gdn_mixer"
    detector = Pipeline([Node(mixer, 0), Node("qwen35_122b_router_topk", 0)], abi)
    pipe = Pipeline([Node(mixer, 0), Node("qwen35_122b_router_topk", 0, marks=loader.EP_DISPATCH_MARK),
                     Node("qwen35_122b_moe_expert", 0, marks=loader.EP_RETURN_MARK)], abi)
    plan = Deployment(inflight_quota=1)
    records = {}
    with Session([a.gpu], synthetic_experts=False, abi=abi, work_slabs=a.work_slabs,
                 recv_ring_depth=1) as session:
        session.load_model(pipe, lambda _: model, plan, timeout_ms=a.timeout_ms)
        for tokens in a.token_lengths:
            path = a.reference_dir / manifest["artifacts"][str(tokens)]["file"]
            with safe_open(str(path), framework="pt", device="cpu") as ref:
                layer_ref = ref.get_tensor(f"layer.{layer}.residual_out")
                golden_ids = ref.get_tensor(f"layer.{layer}.router_topk_ids").int()
                golden_h1 = (ref.get_tensor("embed_out") if layer == 0 else
                    ref.get_tensor(f"layer.{layer - 1}.residual_out")) + ref.get_tensor(f"layer.{layer}.mixer_out")
                for repeat in range(a.repeats):
                    key = f"{tokens}-r{repeat}"
                    if layer == 0:
                        incoming = ref.get_tensor("embed_out")
                    else:
                        previous = a.output_dir / f"tokens-{tokens}-r{repeat}-layer-{layer - 1}.f32"
                        incoming = torch.frombuffer(bytearray(previous.read_bytes()), dtype=torch.float32).reshape(tokens, loader.HIDDEN)
                    session.load_program(detector.payload(), plan, timeout_ms=a.timeout_ms)
                    carrier = submit_fetch(session, incoming, 2 * loader.HIDDEN + 30, a.timeout_ms)
                    actual_ids = carrier[:, 2 * loader.HIDDEN::3].contiguous().view(torch.int32)[:, :loader.TOPK]
                    different = torch.where((actual_ids.sort(-1).values != golden_ids.sort(-1).values).any(-1))[0]
                    session.load_program(pipe.payload(), plan, timeout_ms=a.timeout_ms)
                    started = time.monotonic()
                    output = submit_fetch(session, incoming, timeout_ms=a.timeout_ms)
                    out_path = a.output_dir / f"tokens-{tokens}-r{repeat}-layer-{layer}.f32"
                    out_path.write_bytes(multi._raw_bytes(output))
                    record = dict(output=compare(output, layer_ref),
                        mixer_residual=compare(carrier[:, loader.HIDDEN:2 * loader.HIDDEN], golden_h1),
                        router_set_mismatch_rows=different.tolist(),
                        router_order_mismatch_rows=int((actual_ids != golden_ids).any(-1).sum()),
                        request_seconds=time.monotonic() - started, raw_output=str(out_path))
                    if len(different):
                        first = int(different[0])
                        record["first_route_mismatch"] = dict(row=first, actual=actual_ids[first].tolist(), golden=golden_ids[first].tolist())
                        carrier_path = a.output_dir / f"tokens-{tokens}-r{repeat}-layer-{layer}-carrier.f32"
                        carrier_path.write_bytes(multi._raw_bytes(carrier))
                        record["raw_router_carrier"] = str(carrier_path)
                    print(f"layer={layer} tokens={tokens} repeat={repeat} rel_rms={record['output']['rel_rms']:.9g} route_flips={len(different)}", flush=True)
                    entry = dict(layer=record, final=None)
                    if layer == a.layers - 1:
                        norm = Pipeline([Node("qwen35_122b_final_norm", 0)], abi)
                        session.load_program(norm.payload(), plan, timeout_ms=a.timeout_ms)
                        final = submit_fetch(session, output, timeout_ms=a.timeout_ms)
                        entry["final"] = compare(final, ref.get_tensor("final_norm_out"))
                        final_path = a.output_dir / f"tokens-{tokens}-r{repeat}-final.f32"
                        final_path.write_bytes(multi._raw_bytes(final))
                        entry["final"]["raw_output"] = str(final_path)
                    records[key] = entry
    metadata = dict(gpu_name=torch.cuda.get_device_name(a.gpu), torch=torch.__version__, cuda=torch.version.cuda)
    destination = a.output_dir / f"layer-{layer}.json"
    temporary = destination.with_suffix(".tmp")
    temporary.write_text(json.dumps(dict(metadata=metadata, cases=records), indent=2) + "\n")
    temporary.replace(destination)
    return 0


def run(a):
    manifest = json.loads((a.reference_dir / "manifest.json").read_text())
    if manifest.get("layer_count") != a.layers:
        raise ValueError("reference layer count differs from requested depth")
    for tokens in a.token_lengths:
        entry = manifest["artifacts"][str(tokens)]
        if multi._sha256(a.reference_dir / entry["file"]) != entry["sha256"]:
            raise ValueError("reference checksum mismatch")
    if a.output_dir.exists():
        raise FileExistsError("use a new output directory")
    a.output_dir.mkdir(parents=True)
    build_path = a.lib.with_suffix(".build.json")
    build = json.loads(build_path.read_text()) if build_path.exists() else None
    build_verified = bool(build and build.get("library_sha256") == multi._sha256(a.lib)
        and build.get("build_source_sha256") == source_manifest(ROOT, build_only=True)["sha256"])
    if a.require_build_provenance and not build_verified:
        raise ValueError("library does not match the current build sources and sealed build manifest")
    report = dict(schema="tapid.qwen35_122b.streamed.v3", layers=a.layers, status="running",
        diagnostic_semantics="sequential real checkpoint layers relabeled to runtime layer 0; fresh process/CUDA context per layer; not resident EP acceptance",
        source_sha=multi._git_sha(), library_sha256=multi._sha256(a.lib),
        reference_manifest_sha256=multi._sha256(a.reference_dir / "manifest.json"),
        checkpoint_revision=manifest.get("checkpoint_revision"), arithmetic_candidate=a.candidate,
        build_source_verified=build_verified, build_manifest=build,
        cases={}, completed_layers=0, passed=False)
    atomic_json(a.output_dir / "report.json", report)
    for layer in range(a.layers):
        print(f"starting fresh process for layer {layer}", flush=True)
        command = [sys.executable, "-u", str(Path(__file__).resolve()), "--child-layer", str(layer),
            "--checkpoint", str(a.checkpoint.resolve()), "--reference-dir", str(a.reference_dir.resolve()),
            "--lib", str(a.lib.resolve()), "--output-dir", str(a.output_dir.resolve()),
            "--layers", str(a.layers), "--gpu", str(a.gpu), "--repeats", str(a.repeats),
            "--timeout-ms", str(a.timeout_ms), "--work-slabs", str(a.work_slabs),
            "--candidate", a.candidate, "--token-lengths", ",".join(map(str, a.token_lengths))]
        with (a.output_dir / f"layer-{layer}.log").open("w") as log:
            try:
                subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                               check=True, timeout=a.timeout_ms / 1000 + 120)
            except BaseException as error:
                report.update(status="failed", error=dict(type=type(error).__name__,
                    message=str(error), layer=layer))
                atomic_json(a.output_dir / "report.json", report)
                raise
        result = json.loads((a.output_dir / f"layer-{layer}.json").read_text())
        report.update(result["metadata"])
        for key, entry in result["cases"].items():
            case = report["cases"].setdefault(key, dict(layers={}, final=None))
            case["layers"][str(layer)] = entry["layer"]
            case["final"] = entry["final"]
        report["completed_layers"] = layer + 1
        atomic_json(a.output_dir / "report.json", report)
        print(f"completed layer {layer}; route flips=" + str({k: len(v['layer']['router_set_mismatch_rows']) for k, v in result['cases'].items()}), flush=True)
    report["repeat_identity"] = {str(tokens): len({report["cases"][f"{tokens}-r{r}"]["final"]["sha256"]
        for r in range(a.repeats)}) == 1 for tokens in a.token_lengths}
    if a.resident_report:
        resident = json.loads(a.resident_report.read_text())
        report["resident_control_sha256"] = multi._sha256(a.resident_report)
        report["resident_bitwise_equivalence"] = {str(tokens): all(
            report["cases"][f"{tokens}-r{r}"]["final"]["sha256"] in
            resident["results"][str(tokens)]["repeat_digests"] for r in range(a.repeats))
            for tokens in a.token_lengths}
    report["intermediate_outputs_passed"] = all(
        layer["output"]["passed"] and layer["output"]["finite"]
        for case in report["cases"].values() for layer in case["layers"].values())
    report["router_sets_match_reference"] = all(
        not layer["router_set_mismatch_rows"]
        for case in report["cases"].values() for layer in case["layers"].values())
    report["passed"] = (report["intermediate_outputs_passed"]
        and all(c["final"]["passed"] and c["final"]["finite"] for c in report["cases"].values())
        and all(report["repeat_identity"].values()) and all(report.get("resident_bitwise_equivalence", {}).values()))
    report["status"] = "completed"
    atomic_json(a.output_dir / "report.json", report)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "reference-dir", "lib", "output-dir"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--layers", type=int, choices=(4, 48), required=True)
    p.add_argument("--token-lengths", type=multi.parse_token_lengths, default=(4, 32, 64, 1024))
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--candidate", choices=("baseline", "fp64-out", "fp64-in-out", "router-fp32", "router-hf-order", "router-hf-norm", "router-hf-cublas", "router-hf-gated-norm", "router-hf-fp64", "hf-moe-ffn"), default="baseline")
    p.add_argument("--require-build-provenance", action="store_true")
    p.add_argument("--resident-report", type=Path)
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--timeout-ms", type=int, default=180000)
    p.add_argument("--work-slabs", type=int, default=9)
    p.add_argument("--child-layer", type=int)
    a = p.parse_args()
    if a.repeats < 2:
        p.error("at least two repeats required")
    if a.child_layer is not None:
        return child(a)
    return 0 if run(a)["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

