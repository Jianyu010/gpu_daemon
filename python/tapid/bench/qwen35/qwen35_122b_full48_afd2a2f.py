#!/usr/bin/env python3
"""Full48 AFD 2A+2F acceptance; invoke only inside a queued gpu run allocation.

This runner is preparatory. The production expert table must hold at least 6144
entries per expert rank, and HBM fit must be measured before treating a run as
acceptance. Never invoke bare CUDA outside gpu run.
"""
from pathlib import Path
import argparse
import json
import sys
import time

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT), str(ROOT / "python"), str(Path(__file__).parent)]
import torch
from safetensors import safe_open
from safetensors.torch import load_file
from tapid.bench.abi import Abi, DTYPE_F32
from tapid.bench.session import Session, Deployment, LoadedModel
from models.model_assembly.qwen3_5_122b_moe import loader
import qwen35_122b_g2_multi as multi


def stream_afd(checkpoint: Path, gpu_ids):
    """Dense/shared on mixers 0/1; routed 0:128 on 2, 128:256 on 3."""
    if len(gpu_ids) != 4:
        raise ValueError("AFD 2A+2F requires four GPU ids")
    weight_map = json.loads((checkpoint / loader.INDEX_FILENAME).read_text())["weight_map"]
    dense = {0: [], 1: []}
    experts = {0: [], 1: [], 2: [], 3: []}
    for layer in range(48):
        raw = {}
        for name in loader.tensor_names(layer).values():
            with safe_open(str(checkpoint / weight_map[name]), framework="pt", device="cpu") as handle:
                raw[name] = handle.get_tensor(name)
        layer_dense = loader.build_dense_weights(
            raw, num_layers=48, layers=[layer], include_final=False)
        dense[0].extend(layer_dense)
        dense[1].extend(layer_dense)
        for logical_id, begin, end in ((2, 0, 128), (3, 128, 256)):
            experts[logical_id].extend(loader.build_expert_bindings(
                raw, device=f"cuda:{gpu_ids[logical_id]}",
                expert_ids=range(begin, end), include_shared=False,
                num_layers=48, layers=[layer]))
        for logical_id in (0, 1):
            experts[logical_id].extend(loader.build_expert_bindings(
                raw, device=f"cuda:{gpu_ids[logical_id]}",
                expert_ids=(), include_shared=True,
                num_layers=48, layers=[layer]))
        del raw
    with safe_open(str(checkpoint / weight_map[loader.FINAL_NORM_NAME]),
                   framework="pt", device="cpu") as handle:
        norm = loader.qwen_rms_scale(handle.get_tensor(loader.FINAL_NORM_NAME))
    final = loader.DenseWeight(47, loader.ROLE_GDN_NORM_SCALE, norm)
    dense[0].append(final)
    dense[1].append(final)
    counts = {str(i): len(experts[i]) for i in range(4)}
    if counts != {"0": 48, "1": 48, "2": 6144, "3": 6144}:
        raise AssertionError(f"unexpected AFD expert counts: {counts}")
    return LoadedModel(dense=dense, experts=experts), counts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--reference-dir", type=Path, required=True)
    p.add_argument("--lib", type=Path, required=True)
    p.add_argument("--report-path", type=Path, required=True)
    p.add_argument("--gpus", type=int, nargs=4, default=[0, 1, 2, 3])
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--work-slabs", type=int, default=9)
    p.add_argument("--timeout-ms", type=int, default=600000)
    args = p.parse_args()
    if args.repeats < 2:
        p.error("at least two repeats required")
    manifest_path = args.reference_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("layer_count") != 48:
        raise ValueError("48-layer reference required")
    abi = Abi(args.lib)
    with Session(args.gpus, synthetic_experts=False, abi=abi,
                 work_slabs=args.work_slabs) as session:
        # Match the HBM preflight: allocate the persistent runtime before
        # retaining the 6144 borrowed expert pairs on each expert rank.
        session.launch()
        model, counts = stream_afd(args.checkpoint, args.gpus)
        report = {"layers": 48, "topology": "afd-2a2f", "ep_group": 12,
              "mixer_group": 3, "repeats_per_origin": args.repeats,
              "work_slabs": args.work_slabs,
              "expert_binding_count_by_rank": counts,
              "library_sha256": multi._sha256(args.lib),
              "source_sha": multi._git_sha(),
              "reference_manifest_sha256": multi._sha256(manifest_path),
              "gpu_ids": args.gpus, "tolerance": {"atol": .01, "rtol": .01},
              "results": {}, "passed": False}
        compare_args = argparse.Namespace(atol=.01, rtol=.01)
        session.load_model(
            loader.ep_pipeline(abi, num_layers=48), lambda _: model,
            Deployment(ep_group=12, mixer_group=3, inflight_quota=1),
            timeout_ms=args.timeout_ms)
        for tokens in (4, 32, 64, 1024):
            entry = manifest["artifacts"][str(tokens)]
            path = args.reference_dir / entry["file"]
            if multi._sha256(path) != entry["sha256"]:
                raise ValueError(f"corrupted reference: {path}")
            reference = load_file(str(path))
            outputs, elapsed, raw_paths = [], [], []
            for repeat in range(args.repeats):
                for origin in (0, 1):
                    request_id = next(multi.REQUEST_IDS)
                    started = time.monotonic()
                    session.submit(request_id, reference["embed_out"],
                                   tokens, loader.HIDDEN, dtype=DTYPE_F32)
                    output = multi._fetch_tensor(session, request_id,
                                                 tokens, args.timeout_ms)
                    outputs.append(output)
                    elapsed.append(time.monotonic() - started)
                    raw_paths.append(multi._persist_raw(
                        args.report_path, "full48-afd2a2f", tokens,
                        origin, repeat, output))
            report["results"][str(tokens)] = multi._outputs_result(
                outputs, reference["final_norm_out"], tokens,
                compare_args, "full48-afd2a2f", (0, 1), elapsed,
                raw_paths, [])
            args.report_path.write_text(json.dumps(report, indent=2))
            print(tokens, report["results"][str(tokens)]["passed"], flush=True)
    report["passed"] = all(result["passed"] for result in report["results"].values())
    args.report_path.write_text(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
