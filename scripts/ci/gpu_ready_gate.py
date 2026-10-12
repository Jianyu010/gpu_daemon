#!/usr/bin/env python3
"""Pure gate decisions for automatic GPU requests and maintainer results."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any


REVIEW_CONTEXT = "TAPID Architecture + Codex"
GPU_CONTEXT = "TAPID GPU smoke"


def latest_status(statuses: list[dict[str, Any]], context: str, head_sha: str) -> dict[str, Any] | None:
    return max(
        (item for item in statuses if item.get("context") == context and item.get("sha") == head_sha),
        key=lambda item: (item.get("created_at") or "", int(item.get("id") or 0)),
        default=None,
    )


def validate_ready_gate(
    *, head_sha: str, statuses: list[dict[str, Any]], review_run_url: str,
) -> dict[str, Any]:
    review = latest_status(statuses, REVIEW_CONTEXT, head_sha)
    if review is None or review.get("state") != "success":
        return {"ready": False, "reason": "the current commit does not have a passing architecture and Codex review gate"}
    if not review_run_url or review.get("target_url") != review_run_url:
        return {"ready": False, "reason": "the current review status does not belong to the completed workflow run"}
    gpu = latest_status(statuses, GPU_CONTEXT, head_sha)
    if gpu and gpu.get("state") in {"pending", "success"}:
        return {"ready": False, "reason": "GPU smoke is already requested or passed for the current head"}
    return {"ready": True, "reason": "current-head review workflow verified"}


def validate_gpu_result(
    *, command: str, permission: str, head_sha: str, statuses: list[dict[str, Any]], result_url: str = "",
) -> dict[str, Any]:
    parts = command.strip().split()
    if permission not in {"maintain", "admin"}:
        return {"accepted": False, "reason": "GPU result must be reported by a maintainer or repository admin"}
    if len(parts) != 3 or parts[0] != "TAPID_GPU_RESULT" or parts[1] not in {"pass", "fail", "error"}:
        return {"accepted": False, "reason": "expected TAPID_GPU_RESULT pass|fail|error <40-character-commit-sha>"}
    result, reported_sha = parts[1], parts[2]
    if len(reported_sha) != 40 or any(char not in "0123456789abcdef" for char in reported_sha) or reported_sha != head_sha:
        return {"accepted": False, "reason": "reported SHA does not match the current pull-request head"}
    review = latest_status(statuses, REVIEW_CONTEXT, head_sha)
    if review is None or review.get("state") != "success":
        return {"accepted": False, "reason": "the current architecture and Codex review gate is not passing"}
    gpu = latest_status(statuses, GPU_CONTEXT, head_sha)
    states = {"pass": "success", "fail": "failure", "error": "error"}
    # Re-running the same authenticated comment can repair a partial label write.
    same_result = bool(gpu and result_url and gpu.get("target_url") == result_url
                       and gpu.get("state") == states[result])
    if gpu is None or (gpu.get("state") != "pending" and not same_result):
        return {"accepted": False, "reason": "there is no pending local GPU smoke request for the current head"}
    return {"accepted": True, "state": states[result], "add_ready": result == "pass", "reason": "maintainer GPU result accepted"}


def normalize_statuses(payload: Any, head_sha: str) -> list[dict[str, Any]]:
    if isinstance(payload, dict):
        if payload.get("sha") != head_sha:
            raise ValueError("status response SHA does not match the current pull-request head")
        entries = payload.get("statuses")
        if not isinstance(entries, list) or not all(isinstance(entry, dict) for entry in entries):
            raise ValueError("status response must contain a list of status objects")
        payload = [{**entry, "sha": head_sha} for entry in entries]
    if not isinstance(payload, list) or not all(isinstance(entry, dict) for entry in payload):
        raise ValueError("statuses must be a list of status objects")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review-run-url", default="")
    parser.add_argument("--permission", default="")
    parser.add_argument("--head-sha", required=True)
    parser.add_argument("--statuses", required=True)
    parser.add_argument("--command")
    args = parser.parse_args()
    try:
        with open(args.statuses, encoding="utf-8") as stream:
            statuses = json.load(stream)
        statuses = normalize_statuses(statuses, args.head_sha)
        if args.command is not None:
            result = validate_gpu_result(
                command=args.command,
                permission=args.permission,
                head_sha=args.head_sha,
                statuses=statuses,
            )
            result["ready"] = result.pop("accepted")
        else:
            result = validate_ready_gate(
                review_run_url=args.review_run_url,
                head_sha=args.head_sha,
                statuses=statuses,
            )
    except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
        print(json.dumps({"ready": False, "reason": str(exc)}))
        return 2
    print(json.dumps(result))
    return 0 if result["ready"] else 1


if __name__ == "__main__":
    sys.exit(main())
