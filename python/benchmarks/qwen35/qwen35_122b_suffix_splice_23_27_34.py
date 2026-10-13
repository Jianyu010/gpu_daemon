#!/usr/bin/env python3
"""EP4 causal suffix splices at FA23 and FA27 (GPU only via queued gpu run).

A23/H23: actual/HF residual entering FA23 -> layers 23..terminal router34.
A27/H27: actual/HF residual entering FA27 -> layers 27..terminal router34.
Each arm runs twice in one model/session. Actual arms must reproduce the saved
full-prefix baseline. Device carrier and IDs are captured;
logits are explicitly CPU-recomputed from carrier xnorm and exact BF16 weight.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import replace
from pathlib import Path


EXPECTED = {
    "lib": "67c53ba259bee5306d2528d41803f37ea618c1577f210650ac2bb4d2be4655eb",
    "loader_source": "82cd2aaf80c3cfae5ad2cefd645eb372aa39a454452a9d779f8889a07c3d53a6",
    "router_source": "07b912a5c2c5470f4df9465b3f5d8b2f36e69c30120b6d7b26b91d46ce4f1829",
    "manifest": "8ed658f5e15e612ba8d35a2e53896e1278db260062d6c6cc5cad1fd250fb4e93",
    "reference": "08a058881e33ca0b14b59c885c3152220da2dae10b40e5d7f0fbaddfac414ea6",
    "fa23_capture": "b3d298f235f77e9f7445246d76c001cf26934566fb185b8dad7f77386e4e2bc2",
    "fa27_capture": "e9078d9998829cf3be706ba9b4625d3c642a59ae27a76b53b4f0d77e2f6f1d61",
    "fa_report": "586cbd0ac580f0abccaf0f3ac243a555b895057d61ce931611ad323279202f0a",
    "baseline_router": "bceedd7b5d30ce4e1b907942630a9eacc8dc4dd5cd9e7c8fc930775fb0a6c7ce",
    "baseline_report": "40b38c868951aee3f688978c1e94fb8e19c9a7d1b35af59ab12a67dcb7efd983",
    "checkpoint_index": "c77116075a29fc3472512618b981645c84752348c350e34a87ca87d7bf6d2ba7",
    "router_weight_tensor": "dfcbb5414b3b901aec3364bd51bd6ca71098bc87fe7fcc2c1e34e0c8b19afab2",
}
ROWS = (147, 890)
PAIRS = {147: (21, 249), 890: (231, 205)}


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo-root", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--reference-dir", type=Path, required=True)
    p.add_argument("--task-root", type=Path, required=True)
    p.add_argument("--lib", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--cpu-preflight", action="store_true")
    return p.parse_args()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tensor_sha256(torch, tensor) -> str:
    return hashlib.sha256(tensor.contiguous().view(torch.uint16).numpy().tobytes()).hexdigest()


def ids_from_carrier(torch, carrier):
    assert tuple(carrier.shape) == (1024, 6174) and carrier.dtype == torch.float32
    return carrier[:, 6144:6174:3].contiguous().view(torch.int32)[:, :8].clone()


def metrics(torch, actual, golden):
    d = actual.double() - golden.double()
    rms = d.square().mean().sqrt()
    return {"rms": float(rms), "max_abs": float(d.abs().max()),
            "rel_rms": float(rms / golden.double().square().mean().sqrt())}


def nodes(loader, Node, layer, delta=0):
    return (Node("qwen35_122b_fa_mixer" if layer % 4 == 3 else
                 "qwen35_122b_gdn_mixer", layer, delta=delta),
            Node("qwen35_122b_router_topk", layer, delta=delta,
                 marks=loader.EP_DISPATCH_MARK),
            Node("qwen35_122b_moe_expert", layer, delta=delta,
                 marks=loader.EP_RETURN_MARK))


def suffix_program(loader, Node, Pipeline, Repeat, abi, start):
    assert start in (23, 27) and start % 4 == 3
    # Flat starting FA; repeated 4-layer cadence to layer31; flat tail
    # 32..terminal router34. Three sections and 3*(35-start)-1 steps.
    out = list(nodes(loader, Node, start))
    body = tuple(node for delta in range(4)
                 for node in nodes(loader, Node, delta, delta=delta))
    out.append(Repeat(body, count=(31-start)//4, stride=4, base=start+1))
    for layer in (32, 33):
        out.extend(nodes(loader, Node, layer))
    out.extend(nodes(loader, Node, 34)[:2])
    out[-1] = replace(out[-1], marks=0)  # terminal router, no dispatch
    return Pipeline(out, abi)


def preflight(args, torch, safe_open, loader):
    root, checkout = args.task_root, args.repo_root
    paths = {
        "lib": args.lib,
        "loader_source": checkout / "models/model_assembly/qwen3_5_122b_moe/loader.py",
        "router_source": checkout / "models/workerop/qwen3_5_122b_moe/router_topk.cu",
        "manifest": args.reference_dir / "manifest.json",
        "fa23_capture": root / "fa-earlier-input-decomposition/layer-23-inputs-and-outputs.safetensors",
        "fa27_capture": root / "fa-earlier-input-decomposition/layer-27-inputs-and-outputs.safetensors",
        "fa_report": root / "fa-earlier-input-decomposition/report.json",
        "baseline_router": root / "full48-route-at34/34.router.safetensors",
        "baseline_report": root / "full48-route-at34/report.json",
        "checkpoint_index": args.checkpoint / loader.INDEX_FILENAME,
    }
    manifest = json.loads(paths["manifest"].read_text())
    assert manifest["layer_count"] == 48
    entry = manifest["artifacts"]["1024"]
    reference_path = args.reference_dir / entry["file"]
    assert entry["sha256"] == EXPECTED["reference"]
    paths["reference"] = reference_path
    hashes = {name: sha256(path) for name, path in paths.items()}
    assert hashes == {name: EXPECTED[name] for name in paths}, hashes
    fa_report = json.loads(paths["fa_report"].read_text())
    baseline_report = json.loads(paths["baseline_report"].read_text())
    assert fa_report["source_sha256"]["lib"] == EXPECTED["lib"]
    for layer in (23, 27):
        assert fa_report["cases"][str(layer)]["raw_capture_sha256"] == EXPECTED[f"fa{layer}_capture"]
    assert baseline_report["library_sha256"] == EXPECTED["lib"]
    assert hasattr(loader, "stream_loaded_model")
    index = json.loads(paths["checkpoint_index"].read_text())["weight_map"]
    router_key = loader.tensor_names(34)["router"]
    with safe_open(str(args.checkpoint / index[router_key]), framework="pt", device="cpu") as f:
        router_weight = f.get_tensor(router_key)
    assert router_weight.dtype == torch.bfloat16
    assert tuple(router_weight.shape) == (256, 3072)
    hashes["router_weight_tensor"] = tensor_sha256(torch, router_weight)
    assert hashes["router_weight_tensor"] == EXPECTED["router_weight_tensor"]
    feeds = {}
    for layer in (23, 27):
        with safe_open(str(paths[f"fa{layer}_capture"]), framework="pt", device="cpu") as f:
            feeds[f"A_actual{layer}"] = f.get_tensor("actual_residual_in")
            feeds[f"H_hf{layer}"] = f.get_tensor("hf_residual_in")
        for name in (f"A_actual{layer}", f"H_hf{layer}"):
            assert feeds[name].dtype == torch.float32
            assert tuple(feeds[name].shape) == (1024, 3072)
    with safe_open(str(reference_path), framework="pt", device="cpu") as f:
        ref22 = f.get_tensor("layer.22.residual_out")
        ref26 = f.get_tensor("layer.26.residual_out")
        hf34 = f.get_tensor("layer.33.residual_out")
        hf34_h1 = hf34 + f.get_tensor("layer.34.mixer_out")
        hf_ids = f.get_tensor("layer.34.router_topk_ids").int()
        hf_logits = f.get_tensor("layer.34.router_logits")
    assert torch.equal(feeds["H_hf23"], ref22)
    assert torch.equal(feeds["H_hf27"], ref26)
    assert tuple(hf34.shape) == tuple(hf34_h1.shape) == (1024, 3072)
    assert tuple(hf_ids.shape) == (1024, 8)
    assert tuple(hf_logits.shape) == (1024, 256)
    with safe_open(str(paths["baseline_router"]), framework="pt", device="cpu") as f:
        baseline = f.get_tensor("carrier")
        expected_ids = f.get_tensor("expected_ids").int()
    baseline_ids = ids_from_carrier(torch, baseline)
    assert torch.equal(expected_ids, hf_ids)
    bad = torch.where((baseline_ids.sort(-1).values != hf_ids.sort(-1).values)
                      .any(dim=1))[0].tolist()
    assert bad == list(ROWS), bad
    for row in ROWS:
        pair = hf_logits[row].softmax(-1).topk(9).indices[7:9].tolist()
        assert pair == list(PAIRS[row]), (row, pair)
    # CPU cross-check of the *saved* baseline carrier: these are recomputed
    # logits, not device-captured logits. Stable sort implements strict `>` ties.
    torch.set_num_threads(8)
    scores = (baseline[:, :3072].double() @ router_weight.double().T).float()
    recomputed_ids = torch.argsort(scores, dim=-1, descending=True,
                                   stable=True)[:, :8].int()
    assert torch.equal(recomputed_ids, baseline_ids)
    assert all(bool(torch.isfinite(x).all()) for x in
               (*feeds.values(), hf34, baseline[:, :6144], hf_logits, scores))
    from tapid.bench.abi import Abi
    from tapid.bench.pipeline import Node, Pipeline, Repeat
    abi = Abi(args.lib)
    for start, count, total in ((23, 2, 35), (27, 1, 23)):
        program = suffix_program(loader, Node, Pipeline, Repeat, abi, start)
        payload = program.payload()
        assert program._n_steps == total and payload.n_sections == 3
        assert payload.sections[0].n_steps == 3
        assert payload.sections[0].steps[0].layer_idx == start
        assert payload.sections[1].n_steps == 12
        assert (payload.sections[1].base_layer, payload.sections[1].count,
                payload.sections[1].layer_stride) == (start+1, count, 4)
        assert payload.sections[1].steps[0].layer_delta == 0
        assert payload.sections[1].steps[11].layer_delta == 3
        assert payload.sections[2].n_steps == 8
        assert payload.sections[2].steps[0].layer_idx == 32
        assert payload.sections[2].steps[6].layer_idx == 34
    assert not torch.cuda.is_initialized()
    return {
        "paths": paths, "hashes": hashes,
        "feeds": feeds,
        "hf34_h1": hf34_h1, "hf_ids": hf_ids, "hf_logits": hf_logits,
        "baseline": baseline, "baseline_ids": baseline_ids,
        "router_weight": router_weight,
        "cpu_baseline_recomputed_ids_match_all_1024": True,
    }


def main():
    args = cli()
    sys.path[:0] = [str(args.repo_root), str(args.repo_root / "python"),
                    str(args.repo_root / "python/tapid/bench/qwen35")]
    import torch
    from safetensors import safe_open
    from models.model_assembly.qwen3_5_122b_moe import loader
    torch.set_num_threads(4)
    data = preflight(args, torch, safe_open, loader)
    if args.cpu_preflight:
        print(json.dumps({"cpu_preflight": "passed", "source_hashes": data["hashes"],
                          "feed_sources": {k: list(v.shape) for k, v in data["feeds"].items()},
                          "suffix_steps": {"23": 35, "27": 23},
                          "baseline_route_mismatch_rows": list(ROWS),
                          "cpu_baseline_recomputed_ids_match_all_1024": True}, indent=2),
              flush=True)
        return 0
    if not torch.cuda.is_available() or torch.cuda.device_count() < 4:
        raise RuntimeError("GPU execution requires queued gpu run --gpus 4")
    from safetensors.torch import save_file
    from tapid.bench.abi import Abi, DTYPE_F32
    from tapid.bench.pipeline import Node, Pipeline, Repeat
    from tapid.bench.session import Deployment, Session
    import qwen35_122b_g2_multi as multi

    abi = Abi(args.lib)
    model = loader.stream_loaded_model(args.checkpoint, [0, 1, 2, 3], num_layers=48)
    bound_router = [w.data for w in model.dense[0]
                    if w.layer_idx == 34 and w.role == loader.ROLE_ROUTER_WEIGHT]
    assert len(bound_router) == 1
    assert torch.equal(bound_router[0], data["router_weight"])
    plan = Deployment(ep_group=15, mixer_group=1, inflight_quota=1)
    programs = {start: suffix_program(loader, Node, Pipeline, Repeat, abi, start)
                for start in (23, 27)}
    captures = {}
    with Session([0, 1, 2, 3], synthetic_experts=False, abi=abi,
                 work_slabs=16) as session:
        first = Pipeline([nodes(loader, Node, 0)[0]], abi)
        session.load_model(first, lambda _: model, plan, timeout_ms=120000)
        for arm, start in (("A_actual23", 23), ("H_hf23", 23),
                           ("A_actual27", 27), ("H_hf27", 27)):
            feed = data["feeds"][arm]
            session.load_program(programs[start].payload(), plan, timeout_ms=120000)
            for repeat in range(2):
                rid = next(multi.REQUEST_IDS)
                session.submit(rid, feed, 1024, 3072, dtype=DTYPE_F32)
                values, nrows, ncols = session.fetch(rid, 1024 * 6174,
                                                     timeout_ms=180000)
                if (nrows, ncols) != (1024, 6174):
                    raise ValueError(f"{arm}/{repeat}: carrier shape {(nrows, ncols)}")
                carrier = torch.tensor(values, dtype=torch.float32).reshape(nrows, ncols)
                captures[f"{arm}_r{repeat}"] = carrier
                print(f"captured {arm} repeat {repeat}", flush=True)

    checks = {
        f"A{start}_carrier_matches_saved_baseline_bitwise": torch.equal(
            captures[f"A_actual{start}_r0"], data["baseline"])
        for start in (23, 27)
    }
    for start in (23, 27):
        checks[f"A{start}_ids_match_saved_baseline_bitwise"] = torch.equal(
            ids_from_carrier(torch, captures[f"A_actual{start}_r0"]), data["baseline_ids"])
    for arm in ("A_actual23", "H_hf23", "A_actual27", "H_hf27"):
        checks[f"{arm}_repeats_bitwise"] = torch.equal(
            captures[f"{arm}_r0"], captures[f"{arm}_r1"])
    # Saved logits are CPU recomputations from the raw device xnorm carrier.
    # The WorkerOP does not export its pre-topk device logits.
    out = {}
    report_cases = {}
    router_w64 = data["router_weight"].double()
    hf_ids = data["hf_ids"]
    for name, carrier in captures.items():
        ids = ids_from_carrier(torch, carrier)
        logits64 = carrier[:, :3072].double() @ router_w64.T
        logits32 = logits64.float()
        recomputed_ids = torch.argsort(logits32, dim=-1, descending=True,
                                       stable=True)[:, :8].int()
        bad_set = torch.where((ids.sort(-1).values != hf_ids.sort(-1).values)
                              .any(dim=1))[0].tolist()
        bad_order = torch.where((ids != hf_ids).any(dim=1))[0].tolist()
        h1 = carrier[:, 3072:6144]
        details = {}
        for row in ROWS:
            e8, e9 = PAIRS[row]
            details[str(row)] = {
                "device_ids": ids[row].tolist(),
                "hf_ids": hf_ids[row].tolist(),
                "recomputed_logits_gap_fp64": float(logits64[row, e8] - logits64[row, e9]),
                "recomputed_logits_gap_fp32": float(logits32[row, e8] - logits32[row, e9]),
                "hf_logits_gap": float(data["hf_logits"][row, e8] -
                                       data["hf_logits"][row, e9]),
                "h1_vs_hf": metrics(torch, h1[row], data["hf34_h1"][row]),
            }
        report_cases[name] = {
            "route_membership_mismatch_rows": bad_set,
            "route_order_mismatch_count": len(bad_order),
            "recomputed_top8_vs_device_mismatch_rows": torch.where(
                (recomputed_ids != ids).any(dim=1))[0].tolist(),
            "h1_vs_hf": metrics(torch, h1, data["hf34_h1"]),
            "rows_147_890": details,
        }
        out[f"carrier_{name}"] = carrier.contiguous()
        out[f"device_ids_{name}"] = ids.contiguous()
        out[f"recomputed_logits_fp64_{name}"] = logits64.contiguous()
        out[f"recomputed_logits_fp32_{name}"] = logits32.contiguous()
    for start in (23, 27):
        checks[f"A{start}_recomputed_top8_matches_device_all_rows"] = (
            report_cases[f"A_actual{start}_r0"]["recomputed_top8_vs_device_mismatch_rows"] == [])
    out["hf_router_logits"] = data["hf_logits"].contiguous()
    out["hf_router_ids"] = hf_ids.contiguous()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    raw_path = args.output_dir / "suffix-splice-23-27-34.safetensors"
    save_file(out, str(raw_path))
    report = {
        "schema": "ep188.suffix_splice_23_27_34.v1",
        "source_sha256": {"script": sha256(Path(__file__)), **data["hashes"]},
        "raw_path": str(raw_path), "raw_sha256": sha256(raw_path),
        "feed_origins": {
            **{f"A_actual{start}": str(data["paths"][f"fa{start}_capture"]) + ":actual_residual_in"
               for start in (23, 27)},
            **{f"H_hf{start}": str(data["paths"][f"fa{start}_capture"]) + ":hf_residual_in"
               for start in (23, 27)},
        },
        "logits_provenance": "CPU FP64 matmul of device-captured normalized carrier and exact BF16 checkpoint router weight, rounded to FP32 separately; not raw device logits",
        "controls": checks,
        "cases": report_cases,
    }
    report_path = args.output_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"controls": checks, "raw_sha256": report["raw_sha256"],
                      "case_membership_mismatches":
                      {k: v["route_membership_mismatch_rows"]
                       for k, v in report_cases.items()}}, indent=2), flush=True)
    if not all(checks.values()):
        raise ValueError("Suffix-splice control failed; inspect saved raw/report")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
