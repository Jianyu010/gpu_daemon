"""Fail-closed acceptance and durable evidence for real MoE expansion runs.

Functional correctness and latency budgets are independent gates. A partial
run, an idle helper, or absent timing boundaries cannot become a passing run.
This module deliberately has no torch/CUDA dependency, so failed GPU runs can
still be recorded and these gates can be tested on a CPU.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile

from .moe_metrics import Timeline, analyse


WARM_BUDGET_METRICS = (
    "weight_transfer", "weight_service_ready", "token_transfer", "token_queue",
    "hot_response", "warm_expansion",
)
COLD_BUDGET_METRICS = ("cold_expansion",)


def atomic_json(path, value):
    """Publish a whole report, retaining the previous one if serialization fails."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    def finite_json(item):
        if isinstance(item, float) and not math.isfinite(item):
            return None
        if isinstance(item, dict):
            return {key: finite_json(val) for key, val in item.items()}
        if isinstance(item, (list, tuple)):
            return [finite_json(val) for val in item]
        return item
    encoded = json.dumps(finite_json(value), indent=2, allow_nan=False) + "\n"
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp",
                                     dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def expert_compute_evidence(profile):
    """Require sampled bodies and timestamps for BOTH expert matrix stages.

    The profiler aggregates by WorkerOP, not by expert. The caller must also
    record the helper's binding table; single-expert helpers make attribution
    unambiguous. Dispatch/receive jobs alone are not compute evidence.
    """
    ops = profile.get("worker", {}).get("ops", {})
    stages = {}
    for stage, suffix in (("gate_up", "moe_gate_up"), ("down", "moe_down")):
        selected = {name: op for name, op in ops.items() if suffix in name}
        valid = [op for op in selected.values()
                 if op.get("jobs_seen", 0) > 0
                 and op.get("body", {}).get("count", 0) > 0
                 and op.get("body", {}).get("total_ns", 0) > 0
                 and op.get("first_start_ns", 0) > 0
                 and op.get("last_end_ns", 0) >= op["first_start_ns"]]
        stages[stage] = dict(
            passed=bool(valid), op_names=sorted(selected),
            jobs_seen=sum(op.get("jobs_seen", 0) for op in selected.values()),
            timing_samples=sum(op.get("body", {}).get("count", 0)
                               for op in selected.values()),
            body_ns=sum(op.get("body", {}).get("total_ns", 0)
                        for op in selected.values()),
            first_start_ns=min((op["first_start_ns"] for op in valid), default=None),
            last_end_ns=max((op["last_end_ns"] for op in valid), default=None),
        )
    passed = all(stage["passed"] for stage in stages.values())
    return dict(passed=passed, stages=stages,
                first_start_ns=stages["gate_up"]["first_start_ns"] if passed else None,
                attribution="WorkerOP aggregate; verify recorded helper bindings")


def expert_job_count(profile):
    return sum(op.get("jobs_seen", 0)
               for name, op in profile.get("worker", {}).get("ops", {}).items()
               if "moe_gate_up" in name or "moe_down" in name)


def _numerical(sample):
    before = sample.get("baseline", sample.get("before", {}).get("output", {}))
    after = sample.get("expanded", sample.get("after", {}).get("output", {}))
    return (before.get("passed") is True and after.get("passed") is True
            and before.get("finite") is True and after.get("finite") is True
            and sample.get("expansion_bitwise_identity") is True)


def acceptance(report, required_metrics):
    samples = report.get("samples", [])
    completed = (report.get("status") == "completed"
                 and len(samples) == report["expected_samples"] and bool(samples))
    numerical = completed and all(_numerical(s) for s in samples)
    expected_helpers = set(range(report["baseline_ranks"],
                                 report["baseline_ranks"] + report["delta"]))
    helper_compute = completed
    for sample in samples:
        helpers = sample.get("helper_compute",
                             sample.get("after", {}).get("helper_compute", []))
        helper_compute = (helper_compute and len(helpers) == len(expected_helpers)
                          and {h.get("rank") for h in helpers} == expected_helpers
                          and all(h.get("passed") is True for h in helpers))
    lifecycle = completed
    if report.get("retraction_checked"):
        lifecycle = lifecycle and all(
            s.get("retraction", {}).get("output", {}).get("passed") is True
            and s["retraction"]["output"].get("finite") is True
            and s["retraction"].get("bitwise_identity") is True
            and s["retraction"].get("helpers_idle") is True for s in samples)
    verdicts = {name: report.get("metrics", {}).get("metrics", {}).get(name, {})
                .get("verdict", "missing") for name in required_metrics}
    performance = completed and bool(verdicts) and all(v == "pass" for v in verdicts.values())
    functional = numerical and helper_compute and lifecycle
    return dict(numerical_passed=numerical, helper_compute_passed=helper_compute,
                lifecycle_passed=lifecycle, functional_passed=functional,
                performance_budget_passed=performance,
                overall_passed=functional and performance,
                latency_verdicts=verdicts,
                completed_samples=len(samples), expected_samples=report["expected_samples"],
                passed_field_semantics="functional correctness; overall_passed also requires latency budgets")


def write_run_report(path, report, events, *, budget_ms, min_samples, required_metrics):
    try:
        report["metrics"] = analyse(events, budget_ms=budget_ms, min_samples=min_samples)
        report.pop("metrics_error", None)
    except Exception as error:
        # Retain the original run failure, even if its partial clock timeline is
        # itself invalid. Invalid metrics must never inherit an earlier pass.
        report["metrics"] = {}
        report["metrics_error"] = dict(type=type(error).__name__, message=str(error))
    report["acceptance"] = acceptance(report, required_metrics)
    for name in ("functional_passed", "performance_budget_passed", "overall_passed"):
        report[name] = report["acceptance"][name]
    report["passed"] = report["functional_passed"]
    atomic_json(path, report)


@contextmanager
def recorded_run(output_dir, report, *, repeats, budget_ms, min_samples, required_metrics):
    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError("use a fresh output directory to keep samples auditable")
    output_dir.mkdir(parents=True, exist_ok=True)
    timeline = Timeline(output_dir / "events.jsonl")
    report.update(status="running", stage="preflight", expected_samples=repeats, samples=[])
    options = dict(budget_ms=budget_ms, min_samples=min_samples, required_metrics=required_metrics)
    write_run_report(output_dir / "report.json", report, timeline.events, **options)
    try:
        yield timeline
    except BaseException as error:
        report["status"] = "failed"
        report["error"] = dict(type=type(error).__name__, message=str(error),
                               stage=report.get("stage"), repeat=report.get("repeat"))
        raise
    else:
        report.update(status="completed", stage="complete")
    finally:
        # Cold children append to the same JSONL in separate processes.
        if timeline.path.exists():
            try:
                timeline.events = [json.loads(line) for line in timeline.path.read_text().splitlines()
                                   if line.strip()]
            except (ValueError, OSError) as error:
                report["timeline_read_error"] = str(error)
                report["status"] = "failed"
        write_run_report(output_dir / "report.json", report, timeline.events, **options)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_manifest(root, *, build_only=False):
    root = Path(root)
    suffixes = {".cu", ".cuh", ".h", ".hpp", ".c", ".cpp"}
    if not build_only:
        suffixes.update((".py", ".json"))
    directories = ("include", "src", "models") if build_only else (
        "include", "src", "models", "python", "tests/st/real_weights", "tools")
    files = [root / "Makefile"]
    for directory in directories:
        files.extend(p for p in (root / directory).rglob("*")
                     if p.is_file() and p.suffix in suffixes and "__pycache__" not in p.parts)
    manifest = {p.relative_to(root).as_posix(): sha256_file(p)
                for p in sorted(set(files)) if p.is_file()}
    return dict(sha256=hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest(),
                files=manifest)


def run_provenance(root, library, clock_library, config):
    root, library, clock_library = Path(root), Path(library), Path(clock_library)
    def git(*args):
        result = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True)
        return result.stdout.strip() if result.returncode == 0 else None
    source = source_manifest(root)
    build_source = source_manifest(root, build_only=True)
    library_sha = sha256_file(library)
    build_path = library.with_suffix(".build.json")
    build = json.loads(build_path.read_text()) if build_path.exists() else None
    verified = bool(build and build.get("library_sha256") == library_sha
                    and build.get("build_source_sha256") == build_source["sha256"])
    return dict(schema="tapid.moe.run_provenance.v1", source_git=git("rev-parse", "HEAD"),
                source_status=git("status", "--short", "--untracked-files=no"),
                source_manifest=source, build_source_sha256=build_source["sha256"],
                library=str(library.resolve()), library_sha256=library_sha,
                clock_library=str(clock_library.resolve()), clock_library_sha256=sha256_file(clock_library),
                build_manifest=build, build_source_verified=verified, config=config,
                environment={name: os.environ.get(name) for name in (
                    "CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER", "CUDA_MODULE_LOADING",
                    "PYTORCH_CUDA_ALLOC_CONF", "OMP_NUM_THREADS", "MKL_NUM_THREADS")})
