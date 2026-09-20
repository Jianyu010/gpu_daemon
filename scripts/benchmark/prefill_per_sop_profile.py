#!/usr/bin/env python3
"""Per-SOP profile with REAL Qwen3.6-27B weights and a 4-token sequence.

For each of the four production Qwen3.6-27B SOPs (gdn, mlp, fa, final_norm),
runs a 1-step pipeline at layer 0 (final_norm at layer 63) with the actual
checkpoint weights and the 4-token reference embedding, captures the
CoreProfile snapshot, and emits the four user-requested metrics per SOP:

  1. peak concurrent workers activated by the SOP
     (plus a true-peak derived from per-(worker,op) [first_start,last_end])
  2. number of tasks the SOP dispatched
  3. per-worker compute time (89 entries) + JobQueue/PromotionQueue empty time
  4. time during which no worker was executing any computation task

Mirrors the prefill_core_profile.py setup (same checkpoint, reference,
embedding, weights) but swaps the multi-step production pipeline for a 1-step
program per SOP so the captured profile is naturally per-SOP.

Usage (after `make tapid-profile-pyshim`):

  python3 scripts/benchmark/prefill_per_sop_profile.py \\
      --checkpoint /data/models/models--Qwen--Qwen3.6-27B/snapshots/6a9e13bd6fc8f0983b9b99948120bc37f49c13e9 \\
      --reference-dir tests/golden/real/issue122-core-profile/reference \\
      --prompts tests/golden/real/issue122-core-profile-prompts.json \\
      --prompt-indices 0 \\
      --lib build/libtapid_profile_py.so \\
      --gpu 0 \\
      --out-dir /tmp/per_sop_real
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (REPO_ROOT, REPO_ROOT / "python", REPO_ROOT / "tests/st/real_weights"):
    _p = str(_p)
    if _p not in sys.path:
        sys.path.insert(0, _p)

from models.model_assembly.qwen3_6_27b_dense import prefill as common  # noqa: E402
import qwen36_prefill_tapid as tapid_runner  # noqa: E402
from tapid.bench.abi import Abi, DTYPE_F32  # noqa: E402
from tapid.bench.core_profile import (  # noqa: E402
    CORE_PROFILE_SCHEMA_VERSION,
    CoreProfileLayout,
    decode_core_profile,
    format_profile_summary,
    profile_to_dict,
)
from tapid.bench.pipeline import Node, Pipeline  # noqa: E402
from tapid.bench.session import Session  # noqa: E402

PROFILE_MODE_SAMPLED = 2

# Production SOP name -> layer_idx used in the 1-step program. final_norm
# lives at layer 63 (its GdnNormScale slot is bound there per the production
# pipeline); FA only has weights at full-attention layers (3, 7, ..., 63, the
# (layer+1)%4==0 ones), so pick layer 3 — layer 0 is GDN, has no Attn* weights.
# GDN and MLP run at layer 0.
SOP_LAYER = {
    "gdn": 0,
    "mlp": 0,
    "fa": 3,
    "final_norm": 63,
}
SOP_NODE = {
    "gdn": "qwen27b_gdn",
    "mlp": "qwen27b_mlp",
    "fa": "qwen27b_fa",
    "final_norm": "qwen27b_final_norm",
}


def _tasks_dispatched(report: dict) -> int:
    return int(sum(
        fn["enqueue"]["published"] for fn in report["issuer"]["functions"].values()
    ))


def _peak_concurrent_workers(report: dict) -> int:
    return max(
        (entry["peak_active_workers"] for entry in report.get("scoreboards", [])),
        default=0,
    )


def _true_peak_concurrent_workers(report: dict) -> int:
    """True peak from per-(worker,op) [first_start,last_end] intervals.

    Accurate when each (worker, op) ran exactly one job (the case for these
    1-step SOP tests).  Overcounts when jobs_seen > 1 (interval spans gaps).
    """
    intervals = []
    for op_data in report["worker"]["ops"].values():
        for w in op_data.get("per_worker", []):
            s = int(w.get("first_start_ns", 0))
            e = int(w.get("last_end_ns", 0))
            if s > 0 and e >= s:
                intervals.append((s, e))
    if not intervals:
        return 0
    peak = 0
    for s, _ in intervals:
        n = sum(1 for s2, e2 in intervals if s2 <= s <= e2)
        if n > peak:
            peak = n
    return peak


def _queue_empty_summary(report: dict) -> dict:
    q = report["worker"]["queue_states"]
    return {
        "ready_queues_empty_waitlist_empty_ns":
            int(q["ready_queues_empty_waitlist_empty_ns"]),
        "ready_queues_empty_waitlist_nonempty_ns":
            int(q["ready_queues_empty_waitlist_nonempty_ns"]),
        "longest_empty_waitlist_empty_ns":
            int(q["longest_empty_waitlist_empty_ns"]),
        "longest_empty_waitlist_nonempty_ns":
            int(q["longest_empty_waitlist_nonempty_ns"]),
    }


def _per_worker_compute(report: dict) -> dict:
    out = {}
    for op_name, op_data in report["worker"]["ops"].items():
        per_worker = op_data.get("per_worker", [])
        out[op_name] = {
            "jobs_seen_total": int(op_data["jobs_seen"]),
            "body_total_ns_estimate": int(op_data["body_total_ns_estimate"]),
            "n_workers": len(per_worker),
            "per_worker": per_worker,
        }
    return out


def _all_workers_idle(report: dict) -> dict:
    sbw = report["sbw"]
    return {
        "all_workers_idle_ns": int(sbw["all_workers_idle_ns"]),
        "all_workers_idle_longest_ns": int(sbw["all_workers_idle_longest_ns"]),
        "all_workers_idle_entries": int(sbw["all_workers_idle_entries"]),
    }


def _issuer_phase_breakdown(report: dict) -> dict:
    """JobIssuer phase breakdown: the 6 CoreIssuerPhase buckets
    (source_poll, sink_claim, scoreboard_claim, plan_and_bind, pre_issue,
    stage_issue), plus the 4 PreIssue sub-buckets (reserved_claim, init_scoreboard,
    threadfence, other).  All are summed-where-appropriate; for a 1-step
    program there is exactly one PC step so the per-SOP aggregation is
    automatic.  Plus per-WorkerOP enqueue counters that distinguish how many
    jobs went to JobQueue (stage-0 → try_enqueue) vs WaitList (stage-i>0 →
    try_enqueue_waiting)."""
    phases = report["issuer"]["phases"]
    sbw = report["sbw"]
    # Per-func enqueue.published summed across funcs = total jobs issued.
    total_published = sum(int(fn["enqueue"]["published"])
                          for fn in report["issuer"]["functions"].values())
    promoted = int(sbw["promoted"])  # jobs that came OUT of the WaitList
    # jobs to JobQueue (stage-0) = total - promoted (the WaitList jobs that
    # later promoted); jobs to WaitList = promoted.
    to_jq = max(0, total_published - promoted)
    to_wl = promoted
    return {
        "phases": phases,
        "preissue_reserved_claim": report["issuer"].get("preissue_reserved_claim",
                                                       {"total_ns": 0, "count": 0}),
        "preissue_init_scoreboard": report["issuer"].get("preissue_init_scoreboard",
                                                        {"total_ns": 0, "count": 0}),
        "preissue_threadfence": report["issuer"].get("preissue_threadfence",
                                                    {"total_ns": 0, "count": 0}),
        "preissue_other": report["issuer"].get("preissue_other",
                                              {"total_ns": 0, "count": 0}),
        "sbw_promotion_scan": sbw["promotion_scan"],
        "sbw_completion_check": sbw["completion_check"],
        "sbw_cleanup": sbw["cleanup"],
        "sbw_inactive_scan": sbw["inactive_scan"],
        "sbw_active_visit_gap": sbw["active_visit_gap"],
        "sbw_readiness_to_promotion": sbw["readiness_to_promotion"],
        "sbw_promoted": promoted,
        "sbw_dependencies_ready": int(sbw["dependencies_ready"]),
        "sbw_slots_scanned": int(sbw["slots_scanned"]),
        "jobs_to_jobqueue": to_jq,
        "jobs_to_waitlist": to_wl,
        "jobs_total_issued": total_published,
    }


def _format_issuer_breakdown(report: dict) -> str:
    b = _issuer_phase_breakdown(report)
    lines = ["JobIssuer phase breakdown (capture = sum of all phases; for 1-step SOP it's the per-SOP step):"]
    cap = int(report["capture_span_ns"])
    for name, d in b["phases"].items():
        total = int(d["total_ns"])
        pct = total / cap * 100 if cap else 0.0
        lines.append(f"  {name:18s} {total/1e9:7.4f}s  ({pct:5.1f}% of capture)  [{int(d['count'])} samples]")
    lines.append("  pre-issue sub-buckets:")
    for k in ("preissue_reserved_claim", "preissue_init_scoreboard",
              "preissue_threadfence", "preissue_other"):
        d = b[k]
        total = int(d.get("total_ns", 0))
        pct = total / cap * 100 if cap else 0.0
        lines.append(f"    {k:24s} {total/1e9:7.4f}s  ({pct:5.1f}% of capture)")
    lines.append("  JobQueue vs WaitList (jobs):")
    lines.append(f"    to_jobqueue  {b['jobs_to_jobqueue']}   (stage-0 → try_enqueue)")
    lines.append(f"    to_waitlist  {b['jobs_to_waitlist']}   (stage-i>0 → try_enqueue_waiting; "
                 f"later promoted = {b['sbw_promoted']})")
    lines.append(f"    total_issued {b['jobs_total_issued']}")
    lines.append("  SBW/JobPromoter:")
    for k in ("sbw_promotion_scan", "sbw_completion_check", "sbw_cleanup",
              "sbw_inactive_scan", "sbw_active_visit_gap", "sbw_readiness_to_promotion"):
        d = b[k]
        total = int(d["total_ns"])
        pct = total / cap * 100 if cap else 0.0
        extra = ""
        if k == "sbw_readiness_to_promotion":
            extra = f"  [count={int(d['count'])}, min={int(d['min_ns'])/1e6:.2f}ms, max={int(d['max_ns'])/1e6:.2f}ms]"
        lines.append(f"    {k:30s} {total/1e9:7.4f}s  ({pct:5.1f}%){extra}")
    lines.append(f"    sbw_promoted={b['sbw_promoted']}, "
                 f"dependencies_ready={b['sbw_dependencies_ready']}, "
                 f"slots_scanned={b['sbw_slots_scanned']}")
    return "\n".join(lines)


def _worker_phase_breakdown(report: dict) -> dict:
    """Per-op breakdown of where each worker-CTA's time goes, between the four
    hooks the profile already exposes:

      dequeue_to_dispatch = CoreWorkerOnDequeue -> CoreWorkerOnDispatch
                            (worker holds the job, hasn't entered the body —
                             weight fetch / setup / sync)
      body                = CoreWorkerOnDispatch -> CoreWorkerOnBodyComplete
                            (the actual WorkerOP kernel; this is the 'on-time')
      retirement          = CoreWorkerOnBodyComplete -> CoreWorkerOnRetirement
                            (post-body before MarkJobFinished)
      retirement_to_next_dequeue = CoreWorkerOnRetirement -> next
                            CoreWorkerOnDequeue (worker idle BETWEEN two
                            consecutive jobs; trailing idle after the last job
                            is NOT here, it shows up in queue-empty states)

    All four are summed across all 89 workers per op, then totalled across ops.
    Capture_span × n_workers is the total worker-CTA budget; the four phases
    plus the queue-empty states account for most of it (with overlap: the
    queue-empty states overlap with retirement_to_next_dequeue on the trailing
    gap, since the trailing gap is only recorded when a next job arrives).
    """
    capture = int(report["capture_span_ns"])
    n_workers = 0
    if report["worker"]["ops"]:
        first_op = next(iter(report["worker"]["ops"].values()))
        n_workers = len(first_op.get("per_worker", []))
    per_op = {}
    totals = {"dequeue_to_dispatch": 0, "body": 0,
              "retirement": 0, "retirement_to_next_dequeue": 0}
    for op_name, op_data in report["worker"]["ops"].items():
        d2d = int(op_data["dequeue_to_dispatch"]["total_ns"])
        body = int(op_data["body"]["total_ns"])
        ret = int(op_data["retirement"]["total_ns"])
        r2d = int(op_data["retirement_to_next_dequeue"]["total_ns"])
        per_op[op_name] = {
            "jobs_seen": int(op_data["jobs_seen"]),
            "dequeue_to_dispatch_ns": d2d,
            "body_ns": body,
            "retirement_ns": ret,
            "retirement_to_next_dequeue_ns": r2d,
        }
        totals["dequeue_to_dispatch"] += d2d
        totals["body"] += body
        totals["retirement"] += ret
        totals["retirement_to_next_dequeue"] += r2d
    q = report["worker"]["queue_states"]
    return {
        "capture_span_ns": capture,
        "n_workers": n_workers,
        "worker_cta_budget_ns": capture * n_workers,
        "per_op": per_op,
        "totals": totals,
        "queue_empty_waitlist_empty_ns": int(q["ready_queues_empty_waitlist_empty_ns"]),
        "queue_empty_waitlist_nonempty_ns":
            int(q["ready_queues_empty_waitlist_nonempty_ns"]),
    }


def _format_phase_breakdown(report: dict) -> str:
    b = _worker_phase_breakdown(report)
    cap = b["capture_span_ns"]
    n = b["n_workers"]
    budget = b["worker_cta_budget_ns"]
    if n == 0:
        return "(no workers)"
    lines = [
        f"worker phase breakdown (capture={cap/1e9:.4f}s × {n} = "
        f"{budget/1e9:.3f}s of worker-CTA budget):",
        "  per-op (summed across workers)  d2d / body / retire / r2d (jobs):",
    ]
    for op_name, d in b["per_op"].items():
        lines.append(
            f"    {op_name:32s} d2d={d['dequeue_to_dispatch_ns']/1e6:7.2f}ms "
            f"body={d['body_ns']/1e6:7.2f}ms ret={d['retirement_ns']/1e6:7.2f}ms "
            f"r2d={d['retirement_to_next_dequeue_ns']/1e6:7.2f}ms "
            f"({d['jobs_seen']} jobs)"
        )
    t = b["totals"]
    lines.append("  totals across all (op, worker):")
    for k in ("dequeue_to_dispatch", "body", "retirement",
              "retirement_to_next_dequeue"):
        v = t[k]
        pct = (v / budget * 100) if budget else 0.0
        lines.append(f"    {k:28s} {v/1e9:7.3f}s  ({pct:5.1f}% of CTA budget)")
    qe = (b["queue_empty_waitlist_empty_ns"] + b["queue_empty_waitlist_nonempty_ns"])
    pct_qe = (qe / budget * 100) if budget else 0.0
    lines.append(
        f"    {'queue-empty (empty+nonempty)':28s} {qe/1e9:7.3f}s  "
        f"({pct_qe:5.1f}% of CTA budget)  [empty {b['queue_empty_waitlist_empty_ns']/1e9:.3f}s, "
        f"nonempty {b['queue_empty_waitlist_nonempty_ns']/1e9:.3f}s]"
    )
    return "\n".join(lines)


def _per_worker_on_time(report: dict) -> dict:
    """Per-worker on-time: total body time per worker, and fraction of the
    capture span.  This is what tells us whether each worker is kept busy
    across the SOP's whole run, not just at one sampled instant.

    body_total_ns per (worker, op) already excludes dequeue, retirement,
    and idle gaps — it is the time the worker spent INSIDE WorkerDispatch.
    """
    capture_ns = int(report["capture_span_ns"])
    n_workers = 0
    if report["worker"]["ops"]:
        first_op = next(iter(report["worker"]["ops"].values()))
        n_workers = len(first_op.get("per_worker", []))
    per_worker = []
    for w in range(n_workers):
        on_time_ns = 0
        for op_data in report["worker"]["ops"].values():
            pw = op_data.get("per_worker", [])
            if w < len(pw):
                on_time_ns += int(pw[w]["body_total_ns"])
        per_worker.append({
            "worker_id": w,
            "on_time_ns": on_time_ns,
            "on_time_fraction": (on_time_ns / capture_ns) if capture_ns else 0.0,
        })
    if not per_worker:
        return {"per_worker": [], "summary": {"capture_span_ns": capture_ns,
                "n_workers": 0}}
    on_times = [p["on_time_ns"] for p in per_worker]
    on_fracs = [p["on_time_fraction"] for p in per_worker]
    summary = {
        "capture_span_ns": capture_ns,
        "n_workers": n_workers,
        "max_on_time_ns": max(on_times),
        "min_on_time_ns": min(on_times),
        "avg_on_time_ns": sum(on_times) / n_workers,
        "max_on_time_fraction": max(on_fracs),
        "n_workers_above_50pct": sum(1 for f in on_fracs if f > 0.5),
        "n_workers_above_25pct": sum(1 for f in on_fracs if f > 0.25),
        "n_workers_above_10pct": sum(1 for f in on_fracs if f > 0.10),
        "n_workers_zero": sum(1 for o in on_times if o == 0),
    }
    return {"per_worker": per_worker, "summary": summary}


def _format_on_time_histogram(report: dict) -> str:
    """10-bucket histogram of per-worker on-time fraction (0-10%, ..., 90-100%)."""
    ot = _per_worker_on_time(report)
    per_worker = ot["per_worker"]
    if not per_worker:
        return "(no workers)"
    buckets = [0] * 10  # [0-10%, 10-20%, ..., 90-100%]
    for p in per_worker:
        f = p["on_time_fraction"]
        idx = min(9, int(f * 10)) if f > 0 else 0
        buckets[idx] += 1
    s = ot["summary"]
    lines = [f"per-worker on-time (capture={s['capture_span_ns']/1e9:.4f}s, "
             f"max={s['max_on_time_fraction']*100:.1f}%, "
             f"avg={s['avg_on_time_ns']/1e9:.4f}s, "
             f"zero-workers={s['n_workers_zero']}/{s['n_workers']})"]
    bar = "  " + " ".join(f"{b*100//max(1,s['n_workers']):>3}" for b in buckets)
    labels = "  " + " ".join(f"{i*10:>3}" for i in range(10))
    lines.append("  buckets (% of wall):")
    lines.append(labels)
    lines.append(bar)
    return "\n".join(lines)


def _run_one_sop(sop: str, abi: Abi, gpu: int, weights, embedding, tokens: int,
                 hidden: int, out_dir: Path, timeout_ms: int) -> dict:
    layer_idx = SOP_LAYER[sop]
    node = SOP_NODE[sop]
    pipeline = Pipeline([Node(node, layer_idx)], abi)
    with Session([gpu], synthetic_experts=False, abi=abi) as session:
        session.bind_weights_from_host(0, weights, timeout_ms=timeout_ms)
        session.launch()
        time.sleep(0.3)
        session.set_program(pipeline.payload(), timeout_ms=timeout_ms)
        session.reset_core_profile(PROFILE_MODE_SAMPLED, 0)
        request_id = 0x7000_0000
        started = time.monotonic()
        session.submit(request_id, embedding, tokens, hidden, dtype=DTYPE_F32)
        try:
            got, rows, cols = session.fetch(request_id, tokens * hidden,
                                             timeout_ms=timeout_ms)
            print(f"  [fetch] {sop}: result {rows}x{cols}, "
                  f"wall {time.monotonic() - started:.4f}s")
        except Exception as exc:
            # The SOP hung; the profile still holds partial data up to the
            # hang point (capture_end_ns may be 0).  Read it anyway so the
            # worker on-time / queue-empty view is available for diagnosis.
            print(f"  [fetch failed] {sop}: {exc}")
            rows, cols = 0, 0
        wall_seconds = time.monotonic() - started
        snapshot = session.read_core_profile(0)
    if snapshot.schema_version != CORE_PROFILE_SCHEMA_VERSION:
        raise RuntimeError(
            f"snapshot schema v{snapshot.schema_version} != expected "
            f"v{CORE_PROFILE_SCHEMA_VERSION}"
        )
    report = profile_to_dict(
        snapshot, abi.registry(), wall_seconds=wall_seconds, tokens=tokens,
    )
    report["rows"] = rows
    report["cols"] = cols
    return report


def _emit_metrics(sop: str, report: dict) -> dict:
    n_workers = 0
    if report["worker"]["ops"]:
        first_op = next(iter(report["worker"]["ops"].values()))
        n_workers = len(first_op.get("per_worker", []))
    on_time = _per_worker_on_time(report)
    phase = _worker_phase_breakdown(report)
    issuer = _issuer_phase_breakdown(report)
    return {
        "sop": sop,
        "wall_seconds": report["wall_seconds"],
        "capture_span_ns": report["capture_span_ns"],
        "rows": report.get("rows", 0),
        "cols": report.get("cols", 0),
        "n_workers_in_profile": n_workers,
        "q1_peak_concurrent_workers_sbw_sampled": _peak_concurrent_workers(report),
        "q1_true_peak_concurrent_workers": _true_peak_concurrent_workers(report),
        "q2_tasks_dispatched": _tasks_dispatched(report),
        "q3_per_worker_compute": _per_worker_compute(report),
        "q3_queue_empty": _queue_empty_summary(report),
        "q4_all_workers_idle": _all_workers_idle(report),
        "q5_per_worker_on_time": on_time["per_worker"],
        "q5_on_time_summary": on_time["summary"],
        "q6_worker_phase_breakdown": phase,
        "q7_issuer_breakdown": issuer,
        "useful_cta_concurrency": report["worker"]["useful_cta_concurrency"],
        "issuer_sop_count": report["issuer"]["sop_count"],
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True,
                   help="path to Qwen3.6-27B checkpoint (model.safetensors.index.json dir)")
    p.add_argument("--reference-dir", type=Path, required=True,
                   help="dir with manifest.json + prompt artifacts")
    p.add_argument("--prompts", type=Path, required=True,
                   help="prompts.json (same as prefill_core_profile.py)")
    p.add_argument("--prompt-indices", default="0",
                   help="prompt index (0 = the 4-token prompt)")
    p.add_argument("--lib", type=Path,
                   default=Path("build/libtapid_profile_py.so"))
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--out-dir", type=Path, default=Path("/tmp/per_sop_real"))
    p.add_argument("--sops", nargs="+",
                   default=["gdn", "mlp", "fa", "final_norm"],
                   choices=list(SOP_NODE))
    p.add_argument("--timeout-ms", type=int, default=300_000)
    p.add_argument("--repeats", type=int, default=1,
                   help="Sample each SOP N times off ONE checkpoint load. A single "
                        "capture is 20-200ms and varies run to run by ~2x, so any "
                        "before/after comparison needs medians, not one shot.")
    args = p.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    abi = Abi(args.lib)
    if abi.core_profile_size <= 0:
        raise SystemExit(
            f"{args.lib} was built without TAPID_TEST_CORE_PROFILE "
            f"(run `make tapid-profile-pyshim`)"
        )
    layout = CoreProfileLayout.from_abi(abi)
    if layout.schema_version != CORE_PROFILE_SCHEMA_VERSION:
        raise SystemExit(
            f"library schema v{layout.schema_version} != runner schema "
            f"v{CORE_PROFILE_SCHEMA_VERSION}"
        )

    index_path = args.checkpoint / "model.safetensors.index.json"
    if not index_path.is_file():
        raise SystemExit(f"checkpoint index missing: {index_path}")
    index = json.loads(index_path.read_text(encoding="utf-8"))
    shards = tapid_runner.required_shards(index["weight_map"])

    prompts = common.load_prompts(args.prompts)
    selected = common.parse_prompt_indices(args.prompt_indices, len(prompts))
    if len(selected) != 1:
        raise SystemExit("exactly one --prompt-indices value is required")
    prompt_index = selected[0]

    reference_manifest = tapid_runner._load_manifest(
        args.reference_dir / "manifest.json"
    )
    entry = reference_manifest["prompts"].get(str(prompt_index))
    if entry is None:
        raise SystemExit(f"prompt {prompt_index} not captured in reference")
    tokens = int(entry["token_count"])
    reference = common.load_reference_artifact(
        args.reference_dir / entry["artifact"], expected_tokens=tokens,
    )
    embedding = reference["embedding"].contiguous()
    print(f"=== per-SOP profile (real weights, {tokens} tokens) ===")
    print(f"    lib   {abi.path}")
    print(f"    gpu   {args.gpu}")
    print(f"    sops  {args.sops}")
    print(f"    embedding shape: {tuple(embedding.shape)}")
    print()

    load_started = time.monotonic()
    raw = tapid_runner._load_raw(args.checkpoint, shards)
    weights = tapid_runner.build_dense_weights(raw, abi)
    del raw
    print(f"    weights loaded in {time.monotonic() - load_started:.1f}s")
    print()

    all_metrics = {}
    all_repeats = {}
    for sop in args.sops:
        for rep in range(args.repeats):
            try:
                report = _run_one_sop(sop, abi, args.gpu, weights, embedding,
                                      tokens, common.HIDDEN, args.out_dir,
                                      args.timeout_ms)
            except Exception as exc:
                print(f"  [ERROR] {sop} rep {rep}: {exc}")
                continue
            metrics = _emit_metrics(sop, report)
            metrics["repeat"] = rep
            all_repeats.setdefault(sop, []).append(metrics)
            # Last repeat wins the singular file names, so existing consumers
            # (and the --repeats 1 default) behave exactly as before.
            all_metrics[sop] = metrics
            suffix = "" if args.repeats == 1 else f".rep{rep:02d}"
            (args.out_dir / f"{sop}{suffix}.report.json").write_text(
                json.dumps(report, indent=2, sort_keys=True) + "\n")
            (args.out_dir / f"{sop}{suffix}.metrics.json").write_text(
                json.dumps(metrics, indent=2, sort_keys=True) + "\n")
            print(format_profile_summary(report))
            print(_format_on_time_histogram(report))
            print(_format_phase_breakdown(report))
            print(_format_issuer_breakdown(report))
            print()

    (args.out_dir / "all_metrics.json").write_text(
        json.dumps(all_metrics, indent=2, sort_keys=True) + "\n")
    if args.repeats > 1:
        (args.out_dir / "all_repeats.json").write_text(
            json.dumps(all_repeats, indent=2, sort_keys=True) + "\n")
    print(f"=== summary written to {args.out_dir / 'all_metrics.json'} ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
