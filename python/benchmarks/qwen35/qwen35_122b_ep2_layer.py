#!/usr/bin/env python3
"""Real layer-0 EP2 with all 256 routed experts sharded, versus fresh EP1.

This deliberately uses a single layer: the shared helper has room for half of
one real layer, but not half of a resident four-layer model. It is not EP8.
"""
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT), str(ROOT / "python"), str(Path(__file__).parent)]
from tapid.bench.moe_acceptance import atomic_json, run_provenance, sha256_file


def child(a, ranks):
    import torch
    from safetensors import safe_open
    from tapid.bench.abi import Abi, N_ROWS_BUFFER, N_TOKEN_BUFFER
    from tapid.bench.core_profile import CoreProfileLayout
    from tapid.bench.moe_acceptance import expert_compute_evidence
    from tapid.bench.session import Deployment, LoadedModel, Session
    from qwen35_122b_native_common import (capture, compare, layer_pipeline,
        load_layer, load_summary, loader, multi)

    destination = a.output_dir / f"ep{ranks}"
    destination.mkdir()
    report = dict(schema="tapid.moe.ep_layer.v1", status="running", passed=False,
        ranks=ranks, layer=0, mixer_ranks=[0], expert_partition="contiguous; helper shard chosen for available HBM",
        semantics="resident real layer 0; all 256 experts; fresh process for each placement",
        cases={}, stage="validate")
    atomic_json(destination / "report.json", report)
    try:
        torch.set_num_threads(4)
        provenance = run_provenance(ROOT, a.lib, a.clock_lib,
            {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()})
        atomic_json(destination / "provenance.json", provenance)
        if not provenance["build_source_verified"]:
            raise ValueError("sealed library does not match current sources")
        report.update(build_source_verified=True, library_sha256=sha256_file(a.lib))
        manifest = json.loads((a.reference_dir / "manifest.json").read_text())
        report.update(checkpoint_revision=manifest["checkpoint_revision"],
            reference_manifest_sha256=sha256_file(a.reference_dir / "manifest.json"))
        abi = Abi(a.lib)
        if max(a.tokens) * (loader.TOPK + 2) > abi[N_ROWS_BUFFER]:
            raise ValueError("compiled combine carrier capacity is too small")
        references = {}
        for tokens in a.tokens:
            entry = manifest["artifacts"][str(tokens)]
            path = a.reference_dir / entry["file"]
            if sha256_file(path) != entry["sha256"]:
                raise ValueError("reference checksum mismatch")
            with safe_open(str(path), framework="pt", device="cpu") as ref:
                references[tokens] = (ref.get_tensor("embed_out"), ref.get_tensor("layer.0.residual_out"))
        gpus = a.gpus[:ranks]
        shard_ids = [list(range(loader.NUM_EXPERTS))] if ranks == 1 else [
            list(range(loader.NUM_EXPERTS - a.helper_experts)),
            list(range(loader.NUM_EXPERTS - a.helper_experts, loader.NUM_EXPERTS))]
        if ranks == 2 and not all(torch.cuda.can_device_access_peer(x, y)
                for x, y in ((gpus[0], gpus[1]), (gpus[1], gpus[0]))):
            raise ValueError("mutual CUDA P2P required")
        # Include the fixed native arenas, not only expert tensors. Long builds
        # reserve every terminal/work/active-receive slot at full compile size.
        # The source is part of the verified build manifest; no guessed ABI width.
        config = (ROOT / 'include/core/shared/config.cuh').read_text()
        match = re.search(r'TOKEN_COL_CAP\s*=\s*(\d+)\s*;', config)
        if match is None: raise ValueError('cannot determine native row column capacity')
        block_bytes = abi[N_ROWS_BUFFER] * int(match[1]) * 4
        pool_bytes = (2*abi[N_TOKEN_BUFFER] + a.work_slabs + ranks*a.recv_ring_depth) * block_bytes
        expert_bytes = 3 * loader.HIDDEN * loader.MOE_INTERMEDIATE * 2
        report['memory_preflight'] = []
        for rank, gpu in enumerate(gpus):
            # Allow for native metadata/dense descriptors and the megakernel's
            # local-memory reservation on this sm80 platform, beyond its pools.
            # sm80's full module/graph/scoreboard/local-memory cost exceeds just
            # the explicit matrix arenas. Keep 4 GiB beyond those and tensors.
            allowance = 4 * 1024**3
            needed = len(shard_ids[rank]) * expert_bytes + pool_bytes + allowance
            free, total = torch.cuda.mem_get_info(gpu)
            report['memory_preflight'].append(dict(rank=rank, free_bytes=free,
                required_bytes=needed, fixed_pool_bytes=pool_bytes, kernel_and_metadata_allowance_bytes=allowance))
            if free < needed:
                raise ValueError(f"rank {rank} needs {needed} bytes; only {free} free")
        raw = load_layer(a.checkpoint)
        dense = loader.build_dense_weights(raw, layers=[0], include_final=False)
        experts = {rank: loader.build_expert_bindings(raw, device=f"cuda:{gpu}",
            expert_ids=shard_ids[rank],
            layers=[0], include_shared=(rank == 0)) for rank, gpu in enumerate(gpus)}
        report["expert_shards"] = {str(rank): [b.expert_id for b in bindings if b.expert_id < loader.NUM_EXPERTS]
                                    for rank, bindings in experts.items()}
        if sorted(e for shard in report["expert_shards"].values() for e in shard) != list(range(loader.NUM_EXPERTS)):
            raise ValueError("partition does not cover every routed expert exactly once")
        model = LoadedModel(dense={0: dense}, experts=experts)
        del raw
        # Packing the borrowed tensors leaves allocator cache behind. Release
        # that cache before native arenas/local memory are reserved, while no
        # persistent kernel is resident. Borrowed live expert tensors remain.
        for gpu in gpus:
            with torch.cuda.device(gpu):
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
        report['memory_after_weight_packing'] = [{"rank": rank,
            "free_bytes": torch.cuda.mem_get_info(gpu)[0],
            "torch_allocated_bytes": torch.cuda.memory_allocated(gpu),
            "torch_reserved_bytes": torch.cuda.memory_reserved(gpu)} for rank, gpu in enumerate(gpus)]
        workers = CoreProfileLayout.from_abi(abi).n_workers
        report.update(stage="resident_execution", worker_count=workers)
        atomic_json(destination / "report.json", report)
        with Session(gpus, synthetic_experts=False, abi=abi, work_slabs=a.work_slabs, recv_ring_depth=a.recv_ring_depth) as session:
            session.load_model(layer_pipeline(abi), lambda _: model,
                Deployment(ep_group=(1 << ranks)-1, mixer_group=1, inflight_quota=1), timeout_ms=a.timeout_ms)
            for tokens, (hidden, golden) in references.items():
                case = dict(samples=[])
                report["cases"][str(tokens)] = case
                for repeat in range(a.repeats):
                    output, profiles, traces, wall = capture(session, hidden, gpus, timeout_ms=a.timeout_ms)
                    occupancy = load_summary(profiles, workers)
                    numeric = compare(output, golden)
                    compute = [expert_compute_evidence(p) for p in profiles]
                    routes = sum(v["routed_tokens"] for e, v in profiles[0]["expert_telemetry"]["0"].items()
                                 if int(e) < loader.NUM_EXPERTS)
                    ok = numeric["passed"] and numeric["finite"] and routes == tokens*loader.TOPK
                    ok = ok and all(c["passed"] for c in compute) and all(u is not None for u in occupancy["worker_op_utilisation"])
                    path = destination / f"T{tokens}-r{repeat}.f32"
                    path.write_bytes(multi._raw_bytes(output))
                    case["samples"].append(dict(repeat=repeat, output=numeric, passed=ok,
                        routed_tokens=routes, expert_compute=compute, occupancy=occupancy,
                        profiled_wall_seconds=wall, raw_output=str(path), profiles=profiles))
                    atomic_json(destination / "report.json", report)
                    if not ok: raise RuntimeError(f"EP{ranks} T{tokens} numerical/partition/worker gate failed")
                    print(f"EP{ranks} T{tokens} repeat {repeat} passed", flush=True)
        report.update(status="completed", stage="closed", session_closed=True,
            passed=all(len(c["samples"]) == a.repeats and all(s["passed"] for s in c["samples"])
                       for c in report["cases"].values()))
    except BaseException as error:
        report.update(status="failed", error=dict(type=type(error).__name__, message=str(error)))
        raise
    finally:
        atomic_json(destination / "report.json", report)
    return 0 if report["passed"] else 1


def run(a):
    if a.output_dir.exists(): raise FileExistsError(a.output_dir)
    a.output_dir.mkdir(parents=True)
    report = dict(schema="tapid.moe.ep2_layer_compare.v1", status="running", passed=False,
        semantics="single resident real layer; all expert weights sharded across two GPUs; not resident four-layer or EP8",
        cases={})
    atomic_json(a.output_dir / "report.json", report)
    try:
        for ranks in (1, 2):
            command = [sys.executable, "-u", str(Path(__file__).resolve()), *sys.argv[1:], "--child-ranks", str(ranks)]
            with (a.output_dir / f"ep{ranks}.log").open("w") as log:
                subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=900)
        single, ep2 = [json.loads((a.output_dir / f"ep{r}/report.json").read_text()) for r in (1, 2)]
        for tokens in a.tokens:
            samples = single["cases"][str(tokens)]["samples"] + ep2["cases"][str(tokens)]["samples"]
            identity = len({s["output"]["sha256"] for s in samples}) == 1
            report["cases"][str(tokens)] = dict(ep1_ep2_repeat_bitwise_identity=identity,
                passed=identity and all(s["passed"] for s in samples),
                samples_per_placement=a.repeats)
        report.update(status="completed", passed=single["passed"] and ep2["passed"] and
            all(c["passed"] for c in report["cases"].values()),
            library_sha256=ep2["library_sha256"], build_source_verified=ep2["build_source_verified"],
            expert_shards=ep2["expert_shards"], child_reports=[str(a.output_dir/f"ep{r}/report.json") for r in (1, 2)])
    except BaseException as error:
        report.update(status="failed", error=dict(type=type(error).__name__, message=str(error)))
        raise
    finally:
        atomic_json(a.output_dir / "report.json", report)
    print(json.dumps({k:report[k] for k in ("status", "passed", "cases")}, indent=2))
    return 0 if report["passed"] else 1


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "reference-dir", "lib", "clock-lib", "output-dir"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--gpus", nargs=2, type=int, default=[0, 1])
    p.add_argument("--tokens", nargs="+", type=int, default=[4, 32, 64, 1024])
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--timeout-ms", type=int, default=180000)
    p.add_argument("--work-slabs", type=int, default=9)
    p.add_argument("--recv-ring-depth", type=int, default=1)
    p.add_argument("--helper-experts", type=int, default=128,
                   help="static helper shard size; use 32 on the shared current-server A800")
    p.add_argument("--child-ranks", type=int, choices=(1, 2))
    a = p.parse_args()
    if a.repeats < 2 or min(a.tokens) < 1 or len(set(a.gpus)) != 2 or not 0 < a.helper_experts < 256:
        p.error("two distinct GPUs, positive tokens, and two repeats required")
    return child(a, a.child_ranks) if a.child_ranks else run(a)


if __name__ == "__main__": raise SystemExit(main())
