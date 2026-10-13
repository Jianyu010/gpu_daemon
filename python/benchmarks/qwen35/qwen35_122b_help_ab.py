#!/usr/bin/env python3
"""Paired help off/on steady-state prefill with a fixed physical GPU pool.

Real layer-0 BF16 weights, identical deterministic inputs and output gates are
used in both arms. Runtime core profiling is OFF during measured batches;
separate profiling captures prove the added rank executes both expert stages.
The library still contains compiled trace/profiler instrumentation. Host
submit/fetch latency is reported, not generation throughput or GPU-only time.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT), str(ROOT / "python"), str(Path(__file__).parent)]
from tapid.bench.moe_acceptance import (atomic_json, expert_compute_evidence,
    expert_job_count, run_provenance, sha256_file)
from tapid.bench.moe_metrics import Timeline, distribution


def measured_batch(session, hidden, *, tokens, width, quota, dtype,
                   next_request, verify_output, timeout_ms, on_failure=None):
    """Submit a real bounded batch before fetching; check every result afterward."""
    pending, outputs, latencies = [], [], []
    started = time.perf_counter_ns()
    for _ in range(quota):
        request = next_request()
        pending.append((request, time.perf_counter_ns()))
        session.submit(request, hidden, tokens, width, dtype=dtype)
    for request, submitted in pending:
        try:
            values, rows, cols = session.fetch(request, tokens * width, timeout_ms=timeout_ms)
        except Exception:
            if on_failure is not None:
                try:
                    on_failure(request, [rid for rid, _ in pending])
                except Exception:
                    pass  # A failed snapshot must not replace the fetch error.
            raise
        latencies.append((time.perf_counter_ns() - submitted) / 1e6)
        if (rows, cols) != (tokens, width):
            raise ValueError(f"unexpected terminal shape {rows, cols}")
        outputs.append(values)
    elapsed = (time.perf_counter_ns() - started) / 1e9
    return dict(wall_seconds=elapsed, prefill_tokens_per_second=tokens * quota / elapsed,
                request_latency_ms=latencies,
                numerical_passed=all(verify_output(values) for values in outputs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "reference-dir", "lib", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--clock-lib", type=Path, required=True)
    parser.add_argument("--gpus", type=int, nargs="+", required=True)
    parser.add_argument("--baseline-ranks", type=int, default=1)
    parser.add_argument("--delta", type=int, choices=(1, 2), default=1)
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--quota", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--timeout-ms", type=int, default=120000)
    parser.add_argument("--work-slabs", type=int, default=16)
    parser.add_argument("--recv-ring-depth", type=int, default=2)
    parser.add_argument("--hbm-reserve-mib", type=int, default=256)
    parser.add_argument("--require-build-provenance", action="store_true")
    parser.add_argument("--profile-occupancy", action="store_true",
                        help="separate full-quota profile windows outside latency timing")
    args = parser.parse_args()
    if (args.repeats < 2 or args.quota < 1 or args.warmups < 0 or args.hbm_reserve_mib < 0
            or not 1 <= args.baseline_ranks <= 7
            or len(args.gpus) != args.baseline_ranks + args.delta
            or len(set(args.gpus)) != len(args.gpus)):
        parser.error("positive quota, >=2 repeats, and distinct baseline+delta GPUs are required")
    if args.output_dir.exists():
        raise FileExistsError("use a new A/B result directory")
    args.output_dir.mkdir(parents=True)
    report = dict(schema="tapid.qwen35_122b.help_ab.v1", status="running", passed=False,
        stage="preflight", samples=[], tokens=args.tokens, quota=args.quota,
        expected_pairs=args.repeats, baseline_ranks=args.baseline_ranks, delta=args.delta,
        physical_pool_size=len(args.gpus), measured_profile_mode=0,
        timing_semantics="host submit to all batch fetches; input copies and Python fetch included",
        throughput_semantics="layer-0 prefill input tokens/s; includes mixer/router/all experts",
        instrumentation="runtime core profiler disabled; compiled pipeline trace/profiler present")
    try:
        run(args, report)
    except BaseException as error:
        report.update(status="failed", error=dict(type=type(error).__name__, message=str(error),
                                                   stage=report.get("stage")))
        raise
    else:
        report.update(status="completed", stage="complete")
        report["passed"] = (len(report["samples"]) == args.repeats
                            and all(s["off"]["numerical_passed"] and s["on"]["numerical_passed"]
                                    for s in report["samples"]))
    finally:
        atomic_json(args.output_dir / "report.json", report)
    return 0 if report["passed"] else 1


def run(args, report):
    import torch
    from safetensors import safe_open
    from tapid.bench.abi import (Abi, DTYPE_F32, MAX_DEVICES, N_ROWS_BUFFER,
        N_TOKEN_BUFFER, MAX_WORK_SLABS_CAP, MAX_RECV_RING_DEPTH_CAP)
    from tapid.bench.session import Deployment, LoadedModel, Session
    from tapid.bench.expert_migration import replicate_expert, reserve_migration_slot
    from qwen35_122b_warm_scale import (REQUESTS, capture, compare, layer_pipeline,
                                      load_layer, loader, multi, submit_fetch,load_summary)
    from tapid.bench.core_profile import CoreProfileLayout,profile_to_dict

    provenance = run_provenance(ROOT, args.lib, args.clock_lib,
        {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()})
    atomic_json(args.output_dir / "provenance.json", provenance)
    if args.require_build_provenance and not provenance["build_source_verified"]:
        raise ValueError("library provenance does not match current build sources")
    report["build_source_verified"] = provenance["build_source_verified"]
    torch.set_num_threads(4)
    abi = Abi(args.lib)
    n, total = args.baseline_ranks, len(args.gpus)
    if total > abi[MAX_DEVICES] or args.tokens * (loader.TOPK + 2) > abi[N_ROWS_BUFFER]:
        raise ValueError("GPU count or carrier combine rows exceed compiled capacity")
    if (args.quota > abi[N_TOKEN_BUFFER] or not 1 <= args.work_slabs <= abi[MAX_WORK_SLABS_CAP]
            or not 1 <= args.recv_ring_depth <= abi[MAX_RECV_RING_DEPTH_CAP]):
        raise ValueError("quota/work/receive pools exceed compiled capacities; rebuild or choose valid launch pools")
    if args.quota >= abi[N_TOKEN_BUFFER]:
        raise ValueError("EP helper arrivals need a spare scoreboard: build TOKEN_BUFFERS > quota")
    report["scoreboard_capacity"] = abi[N_TOKEN_BUFFER]
    manifest = json.loads((args.reference_dir / "manifest.json").read_text())
    entry = manifest["artifacts"][str(args.tokens)]
    path = args.reference_dir / entry["file"]
    if sha256_file(path) != entry["sha256"]:
        raise ValueError("reference checksum mismatch")
    with safe_open(str(path), framework="pt", device="cpu") as reference:
        hidden = reference.get_tensor("embed_out")
        golden = reference.get_tensor("layer.0.residual_out")
    report.update(checkpoint_revision=manifest.get("checkpoint_revision"),
                  reference_sha256=entry["sha256"], torch=torch.__version__, cuda=torch.version.cuda,
                  gpu_names=[torch.cuda.get_device_name(gpu) for gpu in args.gpus])
    report["stage"] = "load_and_preallocate"
    raw = load_layer(args.checkpoint)
    dense = loader.build_dense_weights(raw, layers=[0], include_final=False)
    model = LoadedModel(dense={rank: dense for rank in range(total)}, experts={
        rank: loader.build_expert_bindings(raw, device=f"cuda:{args.gpus[rank]}",
            expert_ids=[e for e in range(loader.NUM_EXPERTS) if e % n == rank],
            layers=[0], include_shared=True) if rank < n else [] for rank in range(total)})
    del raw
    template = next(b for b in model.experts[0] if b.expert_id < loader.NUM_EXPERTS)
    weight_bytes = sum(t.numel() * t.element_size() for t in (template.gate_up, template.down))
    reserve = args.hbm_reserve_mib * 1024 * 1024
    for helper in range(n, total):
        if torch.cuda.mem_get_info(args.gpus[helper])[0] < weight_bytes + reserve:
            raise ValueError(f"helper {helper} lacks migration-slot bytes plus the HBM safety reserve")
    slots = {h: reserve_migration_slot(template, args.gpus[h]) for h in range(n, total)}
    pipe, detector = layer_pipeline(abi), layer_pipeline(abi, router_only=True)
    plan = Deployment(ep_group=(1 << total) - 1, mixer_group=1, inflight_quota=args.quota)
    timeline = Timeline(args.output_dir / "setup_events.jsonl")
    with Session(args.gpus, synthetic_experts=False, abi=abi, work_slabs=args.work_slabs,
                 recv_ring_depth=args.recv_ring_depth) as session:
        report["stage"] = "helper_execution_proof"
        session.load_model(pipe, lambda _: model, plan, timeout_ms=args.timeout_ms)
        before, before_profiles, _, _ = capture(session, hidden, args.gpus, timeout_ms=args.timeout_ms)
        if not compare(before, golden)["passed"] or any(expert_job_count(before_profiles[h]) for h in range(n, total)):
            raise RuntimeError("baseline numerical gate or idle-helper gate failed")
        baseline_digest = multi.bitwise_sha256(before)
        session.load_program(detector.payload(), Deployment(ep_group=1, mixer_group=1, inflight_quota=1),
                             timeout_ms=args.timeout_ms)
        carrier = submit_fetch(session, hidden, 2 * loader.HIDDEN + 30, args.timeout_ms)
        ids = carrier[:, 2 * loader.HIDDEN::3].contiguous().view(torch.int32)[:, :loader.TOPK]
        counts = torch.bincount(ids.flatten().long(), minlength=loader.NUM_EXPERTS)
        expert = int(counts.argmax())
        source = next(b for b in model.experts[expert % n] if b.expert_id == expert)
        session.load_program(pipe.payload(), plan, timeout_ms=args.timeout_ms)
        bindings, migrations = {}, []
        for helper in range(n, total):
            bindings[helper], info = replicate_expert(session, source, helper, [], timeline,
                f"setup-{helper}", timeout_ms=args.timeout_ms, slot=slots[helper])
            migrations.append(info)
        after, after_profiles, _, _ = capture(session, hidden, args.gpus, timeout_ms=args.timeout_ms)
        proof = [dict(rank=h, bound_experts=[[0, expert]], **expert_compute_evidence(after_profiles[h]))
                 for h in range(n, total)]
        atomic_json(args.output_dir / "execution_proof.json", dict(helper_compute=proof,
            baseline=compare(before, golden), expanded=compare(after, golden),
            bitwise_identity=multi.bitwise_sha256(after) == baseline_digest,
            baseline_profiles=before_profiles, expanded_profiles=after_profiles))
        if (not all(h["passed"] for h in proof) or not compare(after, golden)["passed"]
                or multi.bitwise_sha256(after) != baseline_digest):
            raise RuntimeError("helper compute or expansion output gate failed")
        report.update(hot_expert=expert, router_counts=counts.tolist(), migrations=migrations,
                      helper_compute=proof, hbm_reserve_bytes=reserve)

        def configure(kind):
            for h in range(n, total):
                if kind == "on":
                    session.bind_expert_weights(h, bindings[h], timeout_ms=args.timeout_ms)
                else:
                    session.clear_expert_weights(h, timeout_ms=args.timeout_ms)
            for rank in range(total):
                session.reset_core_profile(0, rank)
                session.reset_trace(rank)

        def batch():
            def failed(request, pending):
                debug = dict(failed_request=request, pending_requests=pending, ranks=[])
                for rank in range(total):
                    snapshot = dict(rank=rank)
                    try:
                        session.debug_dump(rank)
                        snapshot["trace"] = [{name:int(getattr(record,name)) for name,_ in record._fields_
                            if not name.startswith("_")} for record in session.read_trace(rank,16384)]
                    except Exception as error:
                        snapshot["snapshot_error"] = str(error)
                    debug["ranks"].append(snapshot)
                atomic_json(args.output_dir/"fetch_failure.json",debug)
            def verify(values):
                tensor = torch.tensor(values, dtype=torch.float32).reshape(args.tokens, loader.HIDDEN)
                metrics = compare(tensor, golden)
                return metrics["passed"] and metrics["finite"] and multi.bitwise_sha256(tensor) == baseline_digest
            return measured_batch(session, hidden, tokens=args.tokens, width=loader.HIDDEN,
                quota=args.quota, dtype=DTYPE_F32, next_request=lambda: next(REQUESTS),
                verify_output=verify, timeout_ms=args.timeout_ms,on_failure=failed)

        report["stage"] = "profile_off_pairs"
        if args.profile_occupancy and not session.supports_core_profile_window:
            raise ValueError("occupancy A/B needs explicit profile windows; rebuild")
        for repeat in range(args.repeats):
            order = ("off", "on") if repeat % 2 == 0 else ("on", "off")
            case = dict(repeat=repeat, order=list(order))
            for kind in order:
                configure(kind)
                for _ in range(args.warmups):
                    if not batch()["numerical_passed"]:
                        raise RuntimeError(f"{kind} warmup output gate failed")
                case[kind] = batch()
                if not case[kind]["numerical_passed"]:
                    raise RuntimeError(f"{kind} measured batch output gate failed")
                if args.profile_occupancy:
                    for rank in range(total): session.reset_core_profile(3,rank)
                    profiled=batch()
                    for rank in range(total): session.finish_core_profile_window(rank)
                    profiles=[profile_to_dict(session.read_core_profile(rank),session.registry(),
                        wall_seconds=profiled['wall_seconds'],tokens=args.tokens*args.quota)
                        for rank in range(total)]
                    case[kind]['occupancy']=load_summary(profiles,CoreProfileLayout.from_abi(abi).n_workers)
                    case[kind]['profiled_numerical_passed']=profiled['numerical_passed']
                    if not profiled['numerical_passed'] or any(u is None for u in case[kind]['occupancy']['worker_compute_utilisation']):
                        raise RuntimeError('profiled full-quota numerical/occupancy gate failed')
                    if kind=='on' and not all(expert_compute_evidence(profiles[h])['passed'] for h in range(n,total)):
                        raise RuntimeError('profiled full-quota helper compute gate failed')
                    for rank in range(total): session.reset_core_profile(0,rank)
            case["paired_speedup"] = case["off"]["wall_seconds"] / case["on"]["wall_seconds"]
            report["samples"].append(case)
            atomic_json(args.output_dir / "report.json", report)
            print(f"pair={repeat} speedup={case['paired_speedup']:.4f} off={case['off']['wall_seconds']:.6f}s on={case['on']['wall_seconds']:.6f}s", flush=True)
        for h in range(n, total):
            session.clear_expert_weights(h, timeout_ms=args.timeout_ms)
    report["summary"] = {kind: dict(
        batch_wall=distribution([s[kind]["wall_seconds"] * 1000 for s in report["samples"]]),
        request_latency=distribution([ms for s in report["samples"] for ms in s[kind]["request_latency_ms"]]),
        median_prefill_tokens_per_second=statistics.median(s[kind]["prefill_tokens_per_second"] for s in report["samples"]))
        for kind in ("off", "on")}
    speedups = sorted(s["paired_speedup"] for s in report["samples"])
    report["paired_speedup"] = dict(count=len(speedups), median=statistics.median(speedups),
                                    minimum=min(speedups), maximum=max(speedups),
                                    pairs_faster_with_help=sum(value > 1 for value in speedups))
    report["speedup_claim"] = "descriptive paired measurements; shared GPUs, no statistical superiority claim"
    if args.profile_occupancy:
        report['occupancy_summary']={kind:[{key.replace('_ms','_fraction'):value for key,value in distribution([
            s[kind]['occupancy']['worker_compute_utilisation'][rank] for s in report['samples']]).items()}
            for rank in range(total)] for kind in ('off','on')}
        for field, label in (('worker_op_utilisation', 'worker_op_occupancy_summary'),
                             ('worker_transport_utilisation', 'transport_occupancy_summary')):
            report[label]={kind:[{key.replace('_ms','_fraction'):value for key,value in distribution([
                s[kind]['occupancy'][field][rank] for s in report['samples']]).items()}
                for rank in range(total)] for kind in ('off','on')}
        report['occupancy_semantics']='separate full-quota explicit GPU windows; all WorkerOP, model-only and core_ep transport; fractions, not milliseconds'


if __name__ == "__main__":
    raise SystemExit(main())
