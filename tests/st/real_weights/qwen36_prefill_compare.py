#!/usr/bin/env python3
"""Compare saved Transformers and TAPID Qwen3.6-27B prefill matrices."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
for _p in (REPO_ROOT, REPO_ROOT / "python"):
    _p = str(_p)
    if _p not in sys.path:
        sys.path.insert(0, _p)

from models.model_assembly.qwen3_6_27b_dense import prefill as common  # noqa: E402


REPORT_SCHEMA = "tapid.qwen36.prefill.comparison.v1"


def diagnostic_trigger(metrics: dict[str, float]) -> bool:
    values = (metrics["rel_rms"], metrics["rel_max"])
    return not all(math.isfinite(value) for value in values) or (
        metrics["rel_rms"] > 1e-3 or metrics["rel_max"] > 1e-2
    )


def _manifest(directory: Path) -> dict:
    path = directory / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"manifest is missing: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value.get("prompts"), dict):
        raise ValueError(f"manifest has no prompts object: {path}")
    return value


def _tapid_output(path: Path, tokens: int):
    import torch
    from safetensors import safe_open

    with safe_open(str(path), framework="pt", device="cpu") as handle:
        metadata = handle.metadata() or {}
        if metadata.get("schema") != common.TAPID_ARTIFACT_SCHEMA:
            raise ValueError(f"unexpected TAPID artifact schema in {path}")
        if set(handle.keys()) != {"output"}:
            raise ValueError(f"unexpected TAPID artifact keys in {path}")
        output = handle.get_tensor("output")
    if output.dtype != torch.float32 or tuple(output.shape) != (tokens, common.HIDDEN):
        raise ValueError(
            f"TAPID output {tuple(output.shape)}/{output.dtype}, expected "
            f"({tokens}, {common.HIDDEN})/float32"
        )
    if not bool(torch.isfinite(output).all()):
        raise ValueError(f"TAPID output contains non-finite values: {path}")
    return output


def build_report(reference_dir: Path, tapid_dir: Path) -> dict:
    reference_manifest = _manifest(reference_dir)
    tapid_manifest = _manifest(tapid_dir)
    common.validate_manifest_pair(reference_manifest, tapid_manifest)
    if tapid_manifest.get("boundary") != "final":
        raise ValueError("strict comparison requires TAPID boundary=final")
    expected_indices = {str(index) for index in range(10)}
    reference_indices = set(reference_manifest["prompts"])
    tapid_indices = set(tapid_manifest["prompts"])
    if reference_indices != expected_indices or tapid_indices != expected_indices:
        raise ValueError(
            "comparison requires prompts 0..9 in both manifests; "
            f"reference={sorted(reference_indices)}, tapid={sorted(tapid_indices)}"
        )

    rows = []
    first_trigger = None
    for index in range(10):
        ref_entry = reference_manifest["prompts"][str(index)]
        tapid_entry = tapid_manifest["prompts"][str(index)]
        tokens = int(ref_entry["token_count"])
        if int(tapid_entry["token_count"]) != tokens:
            raise ValueError(f"prompt {index} token-count mismatch")
        reference = common.load_reference_artifact(
            reference_dir / ref_entry["artifact"], expected_tokens=tokens
        )["lm_head_input"]
        got = _tapid_output(tapid_dir / tapid_entry["artifact"], tokens)
        metrics = common.matrix_metrics(got, reference)
        triggered = diagnostic_trigger(metrics)
        if triggered and first_trigger is None:
            first_trigger = index
        rows.append({
            "prompt_index": index,
            "prompt": ref_entry["prompt"],
            "token_count": tokens,
            **metrics,
            "diagnostic_trigger": triggered,
            "reference_seconds": ref_entry.get("elapsed_seconds"),
            "tapid_seconds": tapid_entry.get("elapsed_seconds"),
        })
    metric_rows = [{
        key: value for key, value in row.items()
        if key in {
            "max_abs", "mean_abs", "rmse", "rel_max", "rel_rms",
            "cosine_similarity",
        }
    } for row in rows]
    return {
        "schema": REPORT_SCHEMA,
        "model_id": reference_manifest["model_id"],
        "revision": reference_manifest["revision"],
        "index_sha256": reference_manifest["index_sha256"],
        "prompts_sha256": reference_manifest["prompts_sha256"],
        "reference_weight_semantics": reference_manifest.get("weights_dtype"),
        "tapid_weight_storage_dtype": tapid_manifest.get("weight_storage_dtype"),
        "activation_dtype": "float32",
        "boundary": "final_rmsnorm_before_lm_head",
        "diagnostic_policy": {
            "rel_rms_gt": 1e-3,
            "rel_max_gt": 1e-2,
            "is_pass_fail_verdict": False,
        },
        "first_diagnostic_prompt": first_trigger,
        "per_prompt": rows,
        "aggregate": common.aggregate_metrics(metric_rows),
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--tapid-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv=None) -> int:
    try:
        args = parse_args(argv)
        report = build_report(args.reference_dir, args.tapid_dir)
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(
            json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
