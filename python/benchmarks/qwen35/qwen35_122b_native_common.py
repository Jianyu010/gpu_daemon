"""Policy-independent native checkpoint/verification helpers."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import itertools
import json
from pathlib import Path
import platform
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "python"), str(Path(__file__).parent)]
import torch
from safetensors import safe_open
from tapid.bench.abi import Abi, DTYPE_F32, MAX_DEVICES, N_ROWS_BUFFER
from tapid.bench.core_profile import CoreProfileLayout, profile_to_dict
from tapid.bench.expert_migration import replicate_expert, reserve_migration_slot
from tapid.bench.moe_acceptance import (WARM_BUDGET_METRICS, atomic_json,
    expert_compute_evidence, expert_job_count, recorded_run, run_provenance,
    write_run_report)
from tapid.bench.moe_clock import ClockProbe
from tapid.bench.moe_metrics import Timeline, analyse, imbalance, worker_body_occupancy
from tapid.bench.pipeline import Node, Pipeline
from tapid.bench.session import Deployment, LoadedModel, Session
from models.model_assembly.qwen3_5_122b_moe import loader
import qwen35_122b_g2_1 as g21
import qwen35_122b_g2_multi as multi

REQUESTS = itertools.count(0x74000000)
_LOGGED_PATHS=set()


def load_layer(checkpoint, layer=0):
    weight_map = json.loads((checkpoint / loader.INDEX_FILENAME).read_text())["weight_map"]
    by_shard = {}
    for name in loader.tensor_names(layer).values():
        by_shard.setdefault(weight_map[name], []).append(name)
    raw = {}
    for shard, names in sorted(by_shard.items()):
        with safe_open(str(checkpoint / shard), framework="pt", device="cpu") as handle:
            raw.update((name, handle.get_tensor(name)) for name in names)
    return raw


def layer_pipeline(abi, layer=0, *, router_only=False):
    mixer = "qwen35_122b_fa_mixer" if layer % 4 == 3 else "qwen35_122b_gdn_mixer"
    nodes = [Node(mixer, layer), Node("qwen35_122b_router_topk", layer,
        marks=0 if router_only else loader.EP_DISPATCH_MARK)]
    if not router_only:
        nodes.append(Node("qwen35_122b_moe_expert", layer, marks=loader.EP_RETURN_MARK))
    return Pipeline(nodes, abi)


def submit_fetch(session, hidden, cols=loader.HIDDEN, timeout_ms=120000):
    key=(len(hidden), str(getattr(session.abi,"path","")))
    if key not in _LOGGED_PATHS:
        from arithmetic_paths import log_arithmetic_paths
        seal=Path(session.abi.path).with_suffix(".build.json")
        flags=json.loads(seal.read_text()).get("flags",{}) if seal.exists() else {}
        log_arithmetic_paths(len(hidden),flags)
        _LOGGED_PATHS.add(key)
    request = next(REQUESTS)
    session.submit(request, hidden, len(hidden), loader.HIDDEN, dtype=DTYPE_F32)
    values, rows, width = session.fetch(request, len(hidden)*cols, timeout_ms=timeout_ms)
    if (rows, width) != (len(hidden), cols):
        raise ValueError(f"unexpected terminal shape: {(rows,width)}")
    return torch.tensor(values, dtype=torch.float32).reshape(rows, width)


def compare(actual, golden):
    close = torch.isclose(actual, golden, atol=.01, rtol=.01)
    return dict(g21.error_metrics(actual, golden), finite=bool(torch.isfinite(actual).all()),
                mismatched_elements=int((~close).sum()), passed=bool(close.all()),
                sha256=multi.bitwise_sha256(actual))


def capture(session, hidden, gpu_ids, *, timeout_ms=120000, timeline=None,
            operation_id=None, fields=None):
    fields = fields or {}
    if timeline is not None:
        timeline.mark(operation_id, "capture_prepare_begin", **fields)
    explicit_window = session.supports_core_profile_window
    for rank in range(len(gpu_ids)):
        session.reset_core_profile(3 if explicit_window else 1, rank)
        session.reset_trace(rank)
    if timeline is not None:
        timeline.mark(operation_id, "capture_prepare_end", **fields)
        timeline.mark(operation_id, "request_submit_begin", **fields)
    start = time.perf_counter()
    output = submit_fetch(session, hidden, timeout_ms=timeout_ms)
    wall = time.perf_counter()-start
    if explicit_window:
        for rank in range(len(gpu_ids)):
            session.finish_core_profile_window(rank)
    profiles = [profile_to_dict(session.read_core_profile(rank), session.registry(),
                    wall_seconds=wall, tokens=len(hidden)) for rank in range(len(gpu_ids))]
    traces = [[{name: int(getattr(record, name)) for name, _ in record._fields_
                if not name.startswith("_")} for record in session.read_trace(rank)]
              for rank in range(len(gpu_ids))]
    return output, profiles, traces, wall


def expert_ops(profile):
    return {name: op for name, op in profile["worker"]["ops"].items()
            if "moe_gate_up" in name or "moe_down" in name}


def compute_start(profile):
    return expert_compute_evidence(profile)["first_start_ns"]


def load_summary(profiles, workers):
    expert_loads = [sum(op["body_total_ns_estimate"] for op in expert_ops(p).values())
                   for p in profiles]
    return dict(worker_body_occupancy(profiles, workers),
                expert_worker_body_ns=expert_loads, imbalance=imbalance(expert_loads))

