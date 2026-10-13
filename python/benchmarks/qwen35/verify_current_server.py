#!/usr/bin/env python3
"""Serial real-GPU verification; every phase keeps its own raw report and log.

This runner covers the current two-rank platform. Streamed full48 is an
arithmetic check with fresh contexts, not resident EP8 acceptance. Functional
return codes and the individual latency-budget verdicts remain separate.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "python"))
from tapid.bench.moe_acceptance import atomic_json, sha256_file, source_manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "reference4", "reference48", "short-lib", "long-lib",
                 "clock-lib", "cached-workloads", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    phase_files = {"ep2-layer":"qwen35_122b_ep2_layer.py", "resident4":"qwen35_122b_g2_multi.py",
        "warm":"qwen35_122b_warm_scale.py", "cold":"qwen35_122b_cold_scale.py",
        "hot-loop":"qwen35_122b_hot_loop.py", "help-ab1":"qwen35_122b_help_ab.py",
        "help-ab2":"qwen35_122b_help_ab.py", "stream4":"qwen35_122b_streamed.py", "stream48":"qwen35_122b_streamed.py"}
    names = tuple(name for name,file in phase_files.items() if (Path(__file__).parent/file).is_file())
    parser.add_argument("--phases", nargs="+", choices=names, default=["ep2-layer", "resident4"])
    parser.add_argument("--pairs", type=int, default=20)
    parser.add_argument("--cycles", type=int, default=12)
    parser.add_argument("--resident-report", type=Path,
                        help="matching resident4 report when skipping its phase")
    parser.add_argument("--arithmetic-candidate",choices=('baseline','router-fp32','router-hf-order','router-hf-norm','router-hf-cublas','router-hf-gated-norm','router-hf-fp64'),default='router-hf-gated-norm')
    a = parser.parse_args()
    if a.output_dir.exists(): raise FileExistsError(a.output_dir)
    if a.pairs < 20 or a.cycles < 10: parser.error("at least 20 pairs and 10 cycles required")
    source = source_manifest(ROOT, build_only=True)["sha256"]
    libraries = {}
    for key, path in (("short", a.short_lib), ("long", a.long_lib)):
        path = path.resolve()
        manifest = json.loads(path.with_suffix(".build.json").read_text())
        if manifest["library_sha256"] != sha256_file(path) or manifest["build_source_sha256"] != source:
            raise ValueError("sealed library/current build source mismatch: " + str(path))
        libraries[key] = str(path)
    a.output_dir = a.output_dir.resolve()
    a.output_dir.mkdir(parents=True)
    report = dict(schema="tapid.moe.current_server_suite.v1", status="running", passed=False,
        acceptance="functional return codes; consult each raw report for independent performance gates",
        libraries=libraries, build_source_sha256=source, phases=[])
    def launch(name, script, options):
        destination = a.output_dir / name
        command = [sys.executable, "-u", str(Path(__file__).parent / script), *options]
        entry = dict(name=name, command=command, status="running", log=str(a.output_dir / (name + ".log")))
        report["phases"].append(entry)
        atomic_json(a.output_dir / "suite.json", report)
        print("starting", name, flush=True)
        start = time.monotonic()
        with Path(entry["log"]).open("w") as log:
            result = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        entry.update(status="completed" if result.returncode == 0 else "failed",
            returncode=result.returncode, wall_seconds=time.monotonic() - start)
        candidate = destination if destination.suffix == ".json" else destination / "report.json"
        if candidate.exists(): entry.update(report=str(candidate), report_sha256=sha256_file(candidate))
        atomic_json(a.output_dir / "suite.json", report)
        print("finished", name, "returncode", result.returncode, flush=True)
        if result.returncode: raise RuntimeError(name + " failed; see " + entry["log"])
    common = ["--checkpoint", str(a.checkpoint.resolve()), "--reference-dir", str(a.reference4.resolve()),
        "--lib", libraries["short"], "--clock-lib", str(a.clock_lib.resolve()),
        "--gpus", "0", "1", "--work-slabs", "16", "--recv-ring-depth", "2"]
    resident = a.resident_report.resolve() if a.resident_report else a.output_dir / "resident4.json"
    try:
        for name in a.phases:
            destination = a.output_dir / name
            if name == "ep2-layer":
                launch(name, "qwen35_122b_ep2_layer.py", ["--checkpoint", str(a.checkpoint.resolve()),
                    "--reference-dir", str(a.reference4.resolve()), "--lib", libraries["short"],
                    "--clock-lib", str(a.clock_lib.resolve()), "--gpus", "0", "1",
                    "--tokens", "4", "32", "64",
                    "--helper-experts", "32",
                    "--output-dir", str(destination)])
            elif name in ("warm", "cold"):
                options = [*common, "--delta", "1", "--repeats", str(a.pairs),
                    "--require-build-provenance", "--output-dir", str(destination)]
                if name == "cold": options += ["--new-placement", "replicas"]
                launch(name, "qwen35_122b_" + name + "_scale.py", options)
            elif name == "hot-loop":
                launch(name, "qwen35_122b_hot_loop.py", [*common, "--cycles", str(a.cycles),
                    "--phase-requests", "8", "--quota", "2", "--workload-dir", str(a.cached_workloads.resolve()),
                    "--output-dir", str(destination)])
            elif name.startswith("help-ab"):
                launch(name, "qwen35_122b_help_ab.py", [*common, "--delta", "1", "--repeats", str(a.pairs),
                    "--quota", name[-1], "--warmups", "1", "--profile-occupancy",
                    "--require-build-provenance", "--output-dir", str(destination)])
            elif name == "resident4":
                launch("resident4.json", "qwen35_122b_g2_multi.py", ["--mode", "single", "--gpus", "0",
                    "--checkpoint", str(a.checkpoint.resolve()), "--reference-dir", str(a.reference4.resolve()),
                    "--lib", libraries["long"], "--token-lengths", "4,32,64,1024", "--repeats", "2",
                    "--work-slabs", "16", "--timeout-ms", "180000", "--report-path", str(resident)])
            else:
                depth = "4" if name == "stream4" else "48"
                reference = a.reference4 if depth == "4" else a.reference48
                options = ["--checkpoint", str(a.checkpoint.resolve()), "--reference-dir", str(reference.resolve()),
                    "--lib", libraries["long"], "--layers", depth, "--gpu", "0", "--work-slabs", "16",
                    "--timeout-ms", "180000", "--token-lengths", "4,32,64,1024", "--repeats", "2",
                    "--candidate", a.arithmetic_candidate, "--require-build-provenance", "--output-dir", str(destination)]
                if depth == "4": options += ["--resident-report", str(resident)]
                launch(name, "qwen35_122b_streamed.py", options)
    except BaseException as error:
        report.update(status="failed", error=dict(type=type(error).__name__, message=str(error)))
        raise
    else:
        report.update(status="completed", passed=True)
    finally:
        atomic_json(a.output_dir / "suite.json", report)
    return 0


if __name__ == "__main__": raise SystemExit(main())
