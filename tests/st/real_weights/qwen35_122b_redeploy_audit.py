#!/usr/bin/env python3
"""Summarize a completed EP redeploy report; does not launch or import CUDA."""
import argparse
import json
import re
import sys
from pathlib import Path

STEPS = ("single", "ep2", "afd-1a1f")
LENGTHS = (4, 32, 64, 1024)


def summarize(report, feed_log=None):
    result = {"schema": "ep188.redeploy.all_lengths.summary.v1",
              "source_sha": report.get("source_sha"),
              "library_sha": report.get("library_sha"),
              "mode": report.get("mode"),
              "session_seconds": report.get("session_seconds"),
              "transitions": [], "rows": [], "passed": False,
              "actual_origin_audit": "pending: inspect trace-build [feed] logs"}
    if report.get("mode") != "redeploy" or report.get("status") != "complete":
        result["error"] = "missing complete redeploy report"
        return result
    rows = report.get("results", {})
    transitions = []
    all_ok = bool(report.get("passed")) and tuple(report.get("token_lengths", [])) == LENGTHS
    baseline = {}
    for step, gate in enumerate(STEPS):
        transition = {"step": step, "deployment": gate, "lengths": []}
        for length in LENGTHS:
            name = f"step{step}_{gate}_{length}"
            row = rows.get(name)
            if not isinstance(row, dict):
                all_ok = False
                transition["lengths"].append({"tokens": length, "error": "missing report"})
                continue
            origins = row.get("expected_sequential_origins", [])
            repeats = row.get("per_repeat", [])
            expected = len(origins) * 3
            digests = [x.get("sha256") for x in repeats]
            mismatches = [x.get("mismatched_elements") for x in repeats]
            valid = (row.get("passed") is True and row.get("all_finite") is True
                     and row.get("bitwise_stable_across_origins_repeats") is True
                     and row.get("golden_within_tolerance") is True
                     and len(repeats) == expected and len(set(digests)) == 1
                     and all(m == 0 for m in mismatches))
            if length in baseline and digests and digests[0] != baseline[length]:
                valid = False
            if step == 0 and digests:
                baseline[length] = digests[0]
            all_ok &= valid
            transition["lengths"].append({"tokens": length, "passed": valid})
            for idx, item in enumerate(repeats):
                result["rows"].append({"deployment_step": step, "deployment": gate,
                    "tokens": length, "expected_origin": origins[idx % len(origins)] if origins else None,
                    "repeat": idx // len(origins) if origins else None, "sha256": item.get("sha256"),
                    "mismatched_elements": item.get("mismatched_elements"),
                    "rel_rms": item.get("rel_rms")})
        transitions.append(transition)
    result["transitions"] = transitions
    if feed_log is None:
        result["actual_origin_audit"] = "missing --feed-log; cannot certify origin placement"
        all_ok = False
    else:
        feed = [(int(rid), int(origin)) for rid, origin in re.findall(
            r"^\[feed\] request=(\d+) origin=(\d+)\b", feed_log,
            flags=re.MULTILINE)]
        expected_ids = list(range(0x63000000, 0x63000000 + len(result["rows"])))
        actual_ids = [rid for rid, _ in feed]
        actual_origins = [origin for _, origin in feed]
        expected_origins = [row["expected_origin"] for row in result["rows"]]
        origin_ok = actual_ids == expected_ids and actual_origins == expected_origins
        for row, origin in zip(result["rows"], actual_origins):
            row["actual_origin"] = origin
        result["actual_origin_audit"] = {
            "passed": origin_ok, "feed_count": len(feed),
            "expected_count": len(result["rows"]),
            "request_ids_contiguous": actual_ids == expected_ids,
            "origin_sequence_equal": actual_origins == expected_origins}
        all_ok &= origin_ok
    result["passed"] = all_ok
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--feed-log", type=Path, required=True)
    args = parser.parse_args()
    result = summarize(json.loads(args.report.read_text()), args.feed_log.read_text())
    rendered = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.write_text(rendered)
    else:
        sys.stdout.write(rendered)
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
