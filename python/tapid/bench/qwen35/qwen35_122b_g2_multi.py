#!/usr/bin/env python3
"""G2.2-G2.7 multi-card EP harness for Qwen3.5-122B-A10B (issue #188).

One runner, several gates selected by ``--mode``:

    single      {dev0} all-local (G2.1 regression, self-lane)     1 GPU
    ep2         EP2 DP-attention: dev0/dev1 mixers + experts
                0-127 / 128-255 (G2.2)                            2 GPUs
    ep2-skew    EP2 with dev1 owning ZERO routed experts (G2.3,
                zero-destination fan-out + budget return)         2 GPUs
    ep4         EP4 DP-attention: all four mixers, 64 experts each
                (G2.6 first half)                                 4 GPUs
    k2          EP2, Mode T, in-flight quota = 2, two requests
                in flight (G2.4)                                  2 GPUs
    redeploy    {dev0} -> EP2 -> AFD-1A+1F in one process (G2.5)   2 GPUs
    afd-1a1f    AFD 1A+1F (G2.7)                                  2 GPUs
    afd-2a2f    AFD 2A+2F (G2.7)                                  4 GPUs
    afd-1a3f    AFD 1A+3F (full48 memory candidate)                4 GPUs
    full48      use the separate qwen35_122b_full48.py runner

DP-attention uses one mixer origin per request. The host selects the shortest
mixer queue and rotates ties. Consecutive completed requests visit every mixer;
trace-build [feed] lines record actual origins and must be audited with results.

Determinism contract (REQUIRED, per user override of the old tolerance
exception): across REPEATS (and, for DP gates, across mixer origins) the F32
outputs must be BITWISE identical. The comparison is over raw little-endian F32
bytes / their SHA-256 digests, NOT ``torch.equal`` (numeric equality would hide a
same-sign NaN payload or a +0/-0 flip). Every repeat (and every origin) must also
be finite, and every repeat must sit within the golden tolerance (atol/rtol). Raw
outputs are persisted beside the report when ``--report-path`` is given. When
repeats disagree bitwise, the gate FAILS — it is not relaxed to a tolerance.

Run (queued; never ``gpu reserve``):
    gpu run --gpus 2 --wait 30m --timeout 90m -- \
      python3 python/tapid/bench/qwen35/qwen35_122b_g2_multi.py \
        --mode ep2 --checkpoint /data/models/Qwen3.5-122B-A10B \
        --reference-dir /data/ljy/g2_1/qwen35-122b-4layer-reference-20260925 \
        --lib /data/ljy/worktrees/mc-ep/build/libtapid_py.so --gpus 0 1 \
        --work-slabs 16
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
for _p in (REPO_ROOT, REPO_ROOT / "python", REPO_ROOT / "tests" / "st" / "real_weights"):
    _p = str(_p)
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch  # noqa: E402

from tapid.bench.abi import CONFIG_SCHED_MODE, DTYPE_F32  # noqa: E402
from models.model_assembly.qwen3_5_122b_moe import loader as moe_loader  # noqa: E402
from models.model_assembly.qwen3_5_122b_moe import placement  # noqa: E402
import qwen35_122b_g2_1 as g21  # noqa: E402

REPORT_SCHEMA = "tapid.qwen35_122b.g2_multi.report.v1"
REQUEST_IDS = itertools.count(0x63000000)
DEFAULT_TOKEN_LENGTHS = (4, 32, 64, 1024)

# Gate -> number of physical GPUs the session must launch (and the logical ids
# used are 0..n-1). Blocked gates are absent here and handled by blocker_for().
GATE_GPU_COUNT = {
    "single": 1, "ep2": 2, "ep2-skew": 2, "ep4": 4, "ep8": 8, "k2": 2, "redeploy": 2,
    "afd-1a1f": 2, "afd-2a2f": 4, "afd-1a3f": 4,
}

EXIT_UNSUPPORTED = 3  # blocked/pending production path, distinct from pass(0)/fail(1)


# ---- bitwise helpers ---------------------------------------------------------

def _raw_bytes(tensor) -> bytes:
    """Raw little-endian F32 bytes of a CPU float32 tensor (the determinism unit).

    Numeric equality hides signed-zero differences. Hashing raw F32 storage
    enforces the bitwise contract; a separate finite check rejects NaNs.
    """
    return tensor.detach().cpu().contiguous().to(torch.float32) \
        .numpy().astype("<f4", copy=False).tobytes(order="C")


def bitwise_sha256(tensor) -> str:
    return hashlib.sha256(_raw_bytes(tensor)).hexdigest()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(REPO_ROOT), text=True, stderr=subprocess.DEVNULL)
        return out.strip()
    except Exception:  # noqa: BLE001 - the source sha is best-effort metadata
        return "unknown"


def _persist_raw(report_path, mode, length, origin, repeat, tensor):
    if report_path is None:
        return None
    raw_dir = Path(f"{report_path}.raw")
    raw_dir.mkdir(parents=True, exist_ok=True)
    path = raw_dir / f"{mode}_{length}_o{origin}_r{repeat}.f32"
    path.write_bytes(_raw_bytes(tensor))
    return str(path)


# ---- watchdogs ---------------------------------------------------------------

def _start_watchdog(session, period_ms: int, n_devices: int):
    """Periodically dump every device while the session runs (triage aid)."""
    if period_ms <= 0:
        return None
    import threading

    started = time.monotonic()
    stop = threading.Event()

    def _loop():
        while not stop.wait(period_ms / 1000.0):
            try:
                print(f"[watchdog +{time.monotonic() - started:.0f}s]", flush=True)
                for dev in range(n_devices):
                    session.debug_dump(dev)
                    records = session.read_trace(dev, max_n=4096)
                    for r in records[-8:]:
                        print(f"[trace d{dev}] round={r.round} event={r.event} "
                              f"pc={r.pc} kind={r.node_kind} layer={r.layer_idx} "
                              f"src={r.source_dblock} sink={r.sink_dblock} "
                              f"peak={r.reserve_peak} free={r.free_before}->{r.free_after}",
                              flush=True)
            except Exception as exc:  # noqa: BLE001 - never kill the gate
                print(f"[watchdog error] {exc}", flush=True)

    threading.Thread(target=_loop, daemon=True).start()
    return stop


# ---- submit / fetch ----------------------------------------------------------

def _submit(session, request_id, embedding, tokens, expert_hint=0):
    print(f"[runner] submit rid={request_id:#x} tokens={tokens} hint={expert_hint}",
          flush=True)
    session.submit(request_id, embedding, tokens, moe_loader.HIDDEN,
                   expert_hint=expert_hint, dtype=DTYPE_F32)


def _fetch_tensor(session, request_id, tokens, timeout_ms):
    values, rows, cols = session.fetch(
        request_id, tokens * moe_loader.HIDDEN, timeout_ms=timeout_ms)
    print(f"[runner] fetched rid={request_id:#x} rows={rows} cols={cols}", flush=True)
    if (rows, cols) != (tokens, moe_loader.HIDDEN):
        raise RuntimeError(
            f"{tokens} tokens returned {rows}x{cols}, expected "
            f"{tokens}x{moe_loader.HIDDEN}")
    return torch.tensor(values, dtype=torch.float32) \
        .reshape(tokens, moe_loader.HIDDEN).contiguous()


# ---- compare -----------------------------------------------------------------

def _outputs_result(outputs, golden, tokens, args, mode, origins,
                    per_request_seconds, raw_paths, unfeedable):
    if len(outputs) < 2:
        raise ValueError("at least two outputs are required")
    digests = [bitwise_sha256(o) for o in outputs]
    finite = [bool(torch.isfinite(o).all()) for o in outputs]
    if not all(finite):
        bad = [i for i, ok in enumerate(finite) if not ok]
        raise ValueError(f"{mode} {tokens} tokens: non-finite TAPID output at {bad}")
    bitwise_stable = len(set(digests)) == 1
    closes = [torch.isclose(o, golden, atol=args.atol, rtol=args.rtol) for o in outputs]
    per = []
    for o, close, digest in zip(outputs, closes, digests):
        metrics = g21.error_metrics(o, golden)
        per.append({
            "sha256": digest,
            "mismatched_elements": int((~close).sum()),
            **metrics,
        })
    golden_within_tolerance = all(bool(close.all()) for close in closes)
    result = {
        "passed": bitwise_stable and golden_within_tolerance,
        "token_count": tokens,
        "bitwise_stable_across_origins_repeats": bitwise_stable,
        "all_finite": True,
        "expected_sequential_origins": list(origins),
        "origin_verification": "audit actual [feed] log records",
        "golden_within_tolerance": golden_within_tolerance,
        "mismatched_elements": int(sum(p["mismatched_elements"] for p in per)),
        "max_abs": float(max(p["max_abs"] for p in per)),
        "max_rel": float(max(p["max_rel"] for p in per)),
        "rel_rms": float(max(p["rel_rms"] for p in per)),
        "per_request_seconds": per_request_seconds,
        "raw_outputs": raw_paths,
        "repeat_digests": digests,
        "per_repeat": per,
    }
    if unfeedable:
        result["unfeedable_mixer_origins"] = list(unfeedable)
    return result


def _run_length(session, reference, tokens, length, args, mode):
    """One token length for a single gate: per-origin submits, bitwise identity
    across origins and repeats, plus golden tolerance."""
    embedding = reference["embed_out"]
    golden = reference["final_norm_out"]
    if tuple(golden.shape) != (tokens, moe_loader.HIDDEN):
        raise ValueError(f"final_norm_out shape {tuple(golden.shape)} != "
                         f"({tokens}, {moe_loader.HIDDEN})")

    origins = list(placement.placement_for(mode).mixer_devices)
    outputs = []
    per_request_seconds = []
    raw_paths = []
    unfeedable = []
    for repeat in range(args.repeats):
        for origin in origins:
            request_id = next(REQUEST_IDS)
            started = time.monotonic()
            _submit(session, request_id, embedding, tokens, expert_hint=0)
            out = _fetch_tensor(session, request_id, tokens, args.timeout_ms)
            outputs.append(out)
            per_request_seconds.append(time.monotonic() - started)
            raw_paths.append(
                _persist_raw(args.report_path, mode, length, origin, repeat, out))

    if not outputs:
        raise RuntimeError(
            f"{mode} {tokens} tokens: no mixer origin produced output; origins "
            f"{unfeedable} own no routed expert and need the mixer-aware host feed "
            "(pass --allow-afd once it lands)")
    return _outputs_result(outputs, golden, tokens, args, mode, origins,
                           per_request_seconds, raw_paths, unfeedable)


def _run_k2_cohort(session, reference, length, args, other_reference=None, other_length=None):
    """EP2 in-flight quota=2: submit two ids once each, fetch both, repeat the
    whole cohort, and bitwise-compare each slot across repeats + golden."""
    references = [reference, other_reference if other_reference is not None else reference]
    lengths = [length, other_length if other_length is not None else length]
    cohorts = []
    overlap_checks = []
    raw_paths = []
    for repeat in range(args.repeats):
        session.reset_trace(0)
        ids = (next(REQUEST_IDS), next(REQUEST_IDS))
        for slot, rid in enumerate(ids):
            _submit(session, rid, references[slot]["embed_out"], lengths[slot])
        fetched = [_fetch_tensor(session, rid, lengths[slot], args.timeout_ms)
                   for slot, rid in enumerate(ids)]
        trace = [r for r in session.read_trace(0, max_n=4096)
                 if int(r.batch_id) in ids and int(r.event) in (1, 8)]
        admits = {int(r.batch_id): int(r.clock_ns) for r in trace if int(r.event) == 1}
        terminals = {int(r.batch_id): int(r.clock_ns) for r in trace if int(r.event) == 8}
        complete = all(rid in admits and rid in terminals for rid in ids)
        overlap_checks.append({"ids": list(ids), "admit_ns": admits,
            "terminal_ns": terminals, "trace_complete": complete,
            "overlap": complete and max(admits.values()) < min(terminals.values())})
        cohorts.append(fetched)
        for slot, out in enumerate(fetched):
            raw_paths.append(_persist_raw(args.report_path, "k2", length, slot, repeat, out))

    slots = []
    for slot in range(2):
        golden = references[slot]["final_norm_out"]
        slot_outputs = [cohorts[r][slot] for r in range(args.repeats)]
        digests = [bitwise_sha256(o) for o in slot_outputs]
        if not all(bool(torch.isfinite(o).all()) for o in slot_outputs):
            raise ValueError(f"k2 {length} tokens slot {slot}: non-finite TAPID output")
        slot_stable = len(set(digests)) == 1
        closes = [torch.isclose(o, golden, atol=args.atol, rtol=args.rtol)
                  for o in slot_outputs]
        per = []
        for o, close, digest in zip(slot_outputs, closes, digests):
            metrics = g21.error_metrics(o, golden)
            per.append({"sha256": digest,
                        "mismatched_elements": int((~close).sum()), **metrics})
        slots.append({
            "slot": slot,
            "bitwise_stable_across_repeats": slot_stable,
            "all_finite": True,
            "golden_within_tolerance": all(bool(c.all()) for c in closes),
            "mismatched_elements": int(sum(p["mismatched_elements"] for p in per)),
            "max_abs": float(max(p["max_abs"] for p in per)),
            "max_rel": float(max(p["max_rel"] for p in per)),
            "rel_rms": float(max(p["rel_rms"] for p in per)),
            "digests": digests,
            "per_repeat": per,
        })
    passed = all(s["bitwise_stable_across_repeats"] and s["golden_within_tolerance"]
                 for s in slots)
    overlap = any(v["overlap"] for v in overlap_checks)
    return {
        "passed": passed and overlap,
        "device_overlap_observed": overlap,
        "cohort_trace_checks": overlap_checks,
        "token_count": length,
        "cohort_size": 2,
        "cohort_token_lengths": lengths,
        "cohort_repeats": args.repeats,
        "raw_outputs": raw_paths,
        "cohort_slots": slots,
    }


# ---- load + control flow -----------------------------------------------------

def _load_one(session, gate, raw, gpu_ids, args, inflight_quota=1):
    deployment = placement.build_plan(gate, inflight_quota=inflight_quota,
                                      allow_afd=args.allow_afd)
    loaded = placement.build_loaded_model_for_plan(
        raw, deployment, gpu_ids, placement=placement.placement_for(gate))
    pipeline = moe_loader.ep_pipeline(session.abi)
    session.load_model(pipeline, lambda _deployment: loaded, deployment,
                       timeout_ms=args.timeout_ms)
    return deployment


def run_mode(session, mode, raw, gpu_ids, references, token_lengths, args) -> dict:
    """Execute one mode's control flow against an open session (duck-typed, so it
    is CPU-testable with a fake Session). Returns the per-length result dict."""
    results: dict = {}
    if mode in ("single", "ep2", "ep2-skew", "ep4", "ep8", "afd-1a1f", "afd-2a2f", "afd-1a3f"):
        _load_one(session, mode, raw, gpu_ids, args)
        for length in token_lengths:
            results[str(length)] = _run_length(
                session, references[length], length, length, args, mode)
        if mode in ("afd-1a1f", "afd-2a2f", "afd-1a3f"):
            # All requests are fetched. Clearing an expert-only rank must revoke
            # admission; stale dense bindings in redeploy can mask this defect.
            from tapid.bench.abi import TapidError
            expert_rank = placement.placement_for(mode).expert_devices[0]
            session.clear_expert_weights(expert_rank, timeout_ms=args.timeout_ms)
            try:
                _submit(session, next(REQUEST_IDS),
                        references[token_lengths[0]]["embed_out"], token_lengths[0])
            except TapidError as exc:
                if "weight source before submit" not in str(exc):
                    raise
                results["cleared_expert_admission"] = {
                    "passed": True, "expert_rank": expert_rank,
                    "rejected_after_clear": True, "error": str(exc)}
            else:
                raise RuntimeError("cleared expert-only rank incorrectly accepted input")
    elif mode == "k2":
        deployment = placement.build_plan("ep2", inflight_quota=2,
                                          allow_afd=args.allow_afd)
        # Both requests enter the same mixer: quota=2 must exercise overlapping
        # sequences in one origin's windows, not merely one request per GPU.
        from dataclasses import replace
        deployment = replace(deployment, mixer_group=1)
        loaded = placement.build_loaded_model_for_plan(
            raw, deployment, gpu_ids, placement=placement.placement_for("ep2"))
        pipeline = moe_loader.ep_pipeline(session.abi)
        session.load_model(pipeline, lambda _dep: loaded, deployment,
                           timeout_ms=args.timeout_ms)
        session.set_config_verified(CONFIG_SCHED_MODE, 0, timeout_ms=args.timeout_ms)  # Mode T
        if len(token_lengths) < 2:
            raise ValueError("K2 requires at least two distinct token lengths")
        for index, length in enumerate(token_lengths):
            other = token_lengths[(index + 1) % len(token_lengths)]
            results[str(length)] = _run_k2_cohort(
                session, references[length], length, args, references[other], other)
        largest = max(token_lengths)
        results["max_length_pair"] = _run_k2_cohort(
            session, references[largest], largest, args)
    elif mode == "redeploy":
        for step, (gate, quota) in enumerate(placement.REDEPLOY_SEQUENCE):
            _load_one(session, gate, raw, gpu_ids, args, inflight_quota=quota)
            for length in token_lengths:
                results[f"step{step}_{gate}_{length}"] = _run_length(
                    session, references[length], length, length, args, gate)
    else:
        raise ValueError(f"mode {mode!r} has no run branch")
    if not results:
        raise RuntimeError(f"mode {mode!r} produced no results (vacuous-PASS guard)")
    return results


def run(args) -> dict:
    from tapid.bench.abi import Abi

    # Blocked/pending gates are reported explicitly, never faked or skipped —
    # before any checkpoint/reference I/O so the blocker stands alone and needs
    # no CUDA.
    blocker = placement.blocker_for(args.mode, allow_afd=args.allow_afd)
    if blocker is not None:
        report = {"schema": REPORT_SCHEMA, "mode": args.mode,
                  "status": "unsupported", "blocker": blocker}
        print(f"UNSUPPORTED [{args.mode}]: {blocker}", flush=True)
        g21.write_report(report, args.report_path, "unsupported")
        return report

    checkpoint = args.checkpoint.resolve()
    reference_dir = args.reference_dir.resolve()
    if not (checkpoint / "model.safetensors.index.json").is_file():
        raise FileNotFoundError(f"checkpoint index is missing: {checkpoint}")

    n_gpus = GATE_GPU_COUNT.get(args.mode)
    if n_gpus is None:
        raise ValueError(f"no GPU count for mode {args.mode!r}")
    if len(args.gpus) < n_gpus:
        raise ValueError(
            f"mode {args.mode!r} needs {n_gpus} GPU(s) but --gpus supplied "
            f"{len(args.gpus)}: {list(args.gpus)}")
    gpu_ids = args.gpus[:n_gpus]

    manifest = g21.load_reference_manifest(reference_dir)
    token_lengths = [
        length for length in args.token_lengths if str(length) in manifest["artifacts"]]
    missing = [str(l) for l in args.token_lengths
               if str(l) not in manifest["artifacts"]]
    if missing:
        raise ValueError(f"reference is missing token lengths: {missing}")
    if not token_lengths:
        raise ValueError("no requested token lengths are present in the reference")

    report = {
        "schema": REPORT_SCHEMA,
        "mode": args.mode,
        "status": "running",
        "checkpoint": str(checkpoint),
        "reference_dir": str(reference_dir),
        "gpu_ids": gpu_ids,
        "token_lengths": token_lengths,
        "activation_dtype": "float32",
        "weights_dtype": "BF16 matrices; FP32 effective RMS scales",
        "work_slabs": args.work_slabs,
        "determinism_contract": "bitwise_identity_across_origins_and_repeats",
        "tolerance": {"atol": args.atol, "rtol": args.rtol},
        "allow_afd": bool(args.allow_afd),
        "results": {},
    }

    load_started = time.monotonic()
    raw = moe_loader.load_raw(checkpoint)
    shape_problems = moe_loader.validate_shapes(raw)
    if shape_problems:
        raise ValueError(f"checkpoint shape problems: {shape_problems[:8]}")
    report["dense_weight_count"] = len(moe_loader.build_dense_weights(raw))
    report["placement"] = {
        "mixer_devices": list(placement.placement_for(args.mode).mixer_devices),
        "expert_shards": placement.placement_for(args.mode).routed_expert_shards(),
    }

    if args.check_only:
        report["status"] = "check_only"
        report["weight_prepare_seconds"] = time.monotonic() - load_started
        return report

    if args.lib is None:
        raise ValueError("--lib is required for a CUDA run (omit it only with --check-only)")

    abi = Abi(args.lib)
    from tapid.bench.abi import MAX_DEVICES, N_ROWS_BUFFER
    if len(gpu_ids) > abi[MAX_DEVICES] or max(token_lengths)*(moe_loader.TOPK+2) > abi[N_ROWS_BUFFER]:
        raise ValueError("GPU count or ten-contribution combine exceeds library capacity")
    report["pipeline_names"] = list(moe_loader.ep_pipeline(abi).names)
    report["source_sha"] = _git_sha()
    report["library_sha"] = _sha256(abi.path)

    session_started = time.monotonic()
    from tapid.bench.session import Session

    with Session(gpu_ids, synthetic_experts=False, abi=abi,
                 work_slabs=args.work_slabs) as session:
        references = {
            length: g21.collect_layer_references(
                g21.load_reference_artifact(reference_dir,
                                            manifest["artifacts"][str(length)]))
            for length in token_lengths
        }
        print(f"[runner] references loaded for {token_lengths}", flush=True)

        watchdog = _start_watchdog(session, args.watchdog_ms, n_gpus)
        try:
            report["results"] = run_mode(
                session, args.mode, raw, gpu_ids, references, token_lengths, args)
        finally:
            if watchdog is not None:
                watchdog.set()

    report["status"] = "complete"
    report.update({
        "gpu": torch.cuda.get_device_name(gpu_ids[0]),
        "cuda": torch.version.cuda,
        "torch": torch.__version__,
        "python": platform.python_version(),
        "tapid_library": str(abi.path.resolve()),
        "session_seconds": time.monotonic() - session_started,
    })
    report["passed"] = bool(report["results"]) and all(
        r.get("passed", False) for r in report["results"].values())
    g21.write_report(report, args.report_path, "final")
    return report


def parse_token_lengths(value: str) -> tuple[int, ...]:
    lengths = tuple(int(part) for part in value.split(","))
    if not lengths or any(l <= 0 for l in lengths) or len(set(lengths)) != len(lengths):
        raise argparse.ArgumentTypeError("token lengths must be unique positive integers")
    return lengths


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", required=True,
                        choices=["single", "ep2", "ep2-skew", "ep4", "ep8", "k2",
                                 "redeploy", "afd-1a1f", "afd-2a2f", "afd-1a3f", "full48"],
                        help="which gate to run (blocked gates exit 3 with a reason)")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--lib", type=Path)
    parser.add_argument("--gpus", type=int, nargs="+", default=[0, 1, 2, 3],
                        help="physical GPU ids; the gate uses the first N it needs")
    parser.add_argument("--token-lengths", type=parse_token_lengths,
                        default=DEFAULT_TOKEN_LENGTHS)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--atol", type=float, default=0.01)
    parser.add_argument("--rtol", type=float, default=0.01)
    parser.add_argument("--timeout-ms", type=int, default=7_200_000)
    parser.add_argument("--watchdog-ms", type=int, default=0)
    parser.add_argument("--work-slabs", type=int, default=16,
                        help="work-slab pool; K=2/quota=2 needs >= 10 "
                             "(quota*reserve_peak + MAX_COMBINE_WINDOWS)")
    parser.add_argument("--allow-afd", action="store_true",
                        help="compatibility flag; mixer-aware feeding is always enabled")
    parser.add_argument("--check-only", action="store_true",
                        help="validate checkpoint + sharding without a CUDA run")
    parser.add_argument("--report-path", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.repeats < 2:
        parser.error("--repeats must be >= 2")
    return args


def main(argv=None) -> int:
    try:
        report = run(parse_args(argv))
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    if report.get("status") == "unsupported":
        return EXIT_UNSUPPORTED
    if report.get("status") == "check_only":
        return 0
    # A run that recorded no results must never exit 0 (see run()'s vacuous-PASS
    # guard; this is the backstop in case `passed` is missing entirely).
    if not report.get("results"):
        return 2
    return 0 if report.get("passed", False) else 1


if __name__ == "__main__":
    raise SystemExit(main())
