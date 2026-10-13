#!/usr/bin/env python3
"""CPU-only independent audit of a completed full48 AFD report and feed log."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
from safetensors import safe_open


def audit(report: dict, log: str, reference_dir: Path) -> dict:
    lengths = (4, 32, 64, 1024)
    manifest = json.loads((reference_dir / "manifest.json").read_text())
    if manifest.get("layer_count") != 48:
        raise ValueError("reference is not full48")
    rows, expected_origins = {}, []
    valid = (report.get("layers") == 48 and
             report.get("reference_manifest_sha256") == hashlib.sha256(
                 (reference_dir / "manifest.json").read_bytes()).hexdigest() and
             set(report.get("results", {})) == {str(n) for n in lengths})
    for tokens in lengths:
        item = report.get("results", {}).get(str(tokens), {})
        ref_item = manifest["artifacts"][str(tokens)]
        ref_path = reference_dir / ref_item["file"]
        if hashlib.sha256(ref_path.read_bytes()).hexdigest() != ref_item["sha256"]:
            raise ValueError(f"reference checksum mismatch: {ref_path}")
        with safe_open(str(ref_path), framework="np", device="cpu") as handle:
            golden = handle.get_tensor("final_norm_out").astype(np.float64)
        raw_paths = item.get("raw_outputs", [])
        per = item.get("per_repeat", [])
        expected = report.get("repeats_per_origin", 0) * len(
            item.get("expected_sequential_origins", []))
        row_ok = len(raw_paths) == len(per) == expected and expected > 0
        digests, mismatches = [], []
        for path_str, recorded in zip(raw_paths, per):
            raw = Path(path_str).read_bytes()
            digest = hashlib.sha256(raw).hexdigest()
            out = np.frombuffer(raw, dtype="<f4")
            if out.size != tokens * golden.shape[1]:
                raise ValueError(f"wrong raw output size: {path_str}")
            out = out.reshape(golden.shape).astype(np.float64)
            finite = bool(np.isfinite(out).all())
            mismatch = int(np.count_nonzero(~np.isclose(
                out, golden, atol=.01, rtol=.01)))
            row_ok &= (finite and digest == recorded.get("sha256") and
                       mismatch == recorded.get("mismatched_elements"))
            digests.append(digest)
            mismatches.append(mismatch)
        row_ok &= digests == item.get("repeat_digests", [])
        row_ok &= (len(set(digests)) == 1) == item.get(
            "bitwise_stable_across_origins_repeats")
        row_ok &= all(m == 0 for m in mismatches) == item.get(
            "golden_within_tolerance")
        row_ok &= (len(set(digests)) == 1 and all(m == 0 for m in mismatches)) == item.get("passed")
        origins = item.get("expected_sequential_origins", [])
        if origins:
            expected_origins.extend(origins[i % len(origins)] for i in range(expected))
        rows[str(tokens)] = {"verified": bool(row_ok), "raw_count": len(digests),
                             "unique_digests": len(set(digests)),
                             "mismatched_elements_per_repeat": mismatches,
                             "numerical_pass": all(m == 0 for m in mismatches)}
        valid &= row_ok
    feed = [(int(rid), int(origin)) for rid, origin in re.findall(
        r"^\[feed\] request=(\d+) origin=(\d+)\b", log, flags=re.MULTILINE)]
    ids = [rid for rid, _ in feed]
    origins = [origin for _, origin in feed]
    feed_ok = (ids == list(range(0x63000000, 0x63000000 + len(expected_origins)))
               and origins == expected_origins)
    valid &= feed_ok
    return {"schema": "ep188.full48_afd.cpu_audit.v1", "integrity_passed": bool(valid),
            "feed_audit": {"passed": feed_ok, "count": len(feed),
                           "expected_count": len(expected_origins),
                           "actual_origins": origins}, "lengths": rows}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(json.loads(args.report.read_text()), args.log.read_text(),
                   args.reference_dir)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if result["integrity_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
