#!/usr/bin/env python3
"""Pure gate decisions for the maintainer-triggered local GPU smoke flow."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any


REVIEW_CONTEXT = "TAPID Architecture + Codex"
GPU_CONTEXT = "TAPID GPU smoke"


def validate_ready_gate(
    *,
    label: str,
    permission: str,
    head_sha: str,
    statuses: list[dict[str, Any]],
) -> dict[str, Any]:
    if label != "ready":
        return {"ready": False, "reason": "the triggering label is not ready"}
    if permission not in {"maintain", "admin"}:
        return {"ready": False, "reason": "ready must be applied by a maintainer or repository admin"}
    current_review_statuses = [
        status
        for status in statuses
        if status.get("context") == REVIEW_CONTEXT and status.get("sha") == head_sha
    ]
    latest_review_status = max(
        current_review_statuses,
        key=lambda item: (item.get("created_at") or "", int(item.get("id") or 0)),
        default=None,
    )
    if latest_review_status is None or latest_review_status.get("state") != "success":
        return {
            "ready": False,
            "reason": "the current commit does not have a passing architecture and Codex review gate",
        }
    return {"ready": True, "reason": "maintainer and current-head review verified"}


def validate_gpu_result(
    *,
    command: str,
    permission: str,
    head_sha: str,
    label_ready: bool,
    statuses: list[dict[str, Any]],
) -> dict[str, Any]:
    parts = command.strip().split()
    if permission not in {"maintain", "admin"}:
        return {"accepted": False, "reason": "GPU result must be reported by a maintainer or repository admin"}
    if not label_ready:
        return {"accepted": False, "reason": "the ready label is no longer present"}
    if len(parts) != 3 or parts[0] != "TAPID_GPU_RESULT" or parts[1] not in {"pass", "fail", "error"}:
        return {"accepted": False, "reason": "expected TAPID_GPU_RESULT pass|fail|error <40-character-commit-sha>"}
    result, reported_sha = parts[1], parts[2]
    if reported_sha != head_sha:
        return {"accepted": False, "reason": "reported SHA does not match the current pull-request head"}
    pending_statuses = [
        status
        for status in statuses
        if status.get("context") == GPU_CONTEXT and status.get("sha") == head_sha
    ]
    latest = max(
        pending_statuses,
        key=lambda item: (item.get("created_at") or "", int(item.get("id") or 0)),
        default=None,
    )
    if latest is None or latest.get("state") != "pending":
        return {"accepted": False, "reason": "there is no pending local GPU smoke request for the current head"}
    states = {"pass": "success", "fail": "failure", "error": "error"}
    return {"accepted": True, "state": states[result], "reason": "maintainer GPU result accepted"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", default="")
    parser.add_argument("--permission", required=True)
    parser.add_argument("--head-sha", required=True)
    parser.add_argument("--statuses", required=True)
    parser.add_argument("--command")
    parser.add_argument("--label-ready", action="store_true")
    args = parser.parse_args()
    try:
        with open(args.statuses, encoding="utf-8") as stream:
            statuses = json.load(stream)
        if isinstance(statuses, dict):
            # GitHub's combined-status API scopes the response by its top-level
            # SHA; individual status entries have no SHA field.
            if statuses.get("sha") != args.head_sha:
                raise ValueError("status response SHA does not match the current pull-request head")
            entries = statuses.get("statuses")
            if not isinstance(entries, list) or not all(isinstance(entry, dict) for entry in entries):
                raise ValueError("status response must contain a list of status objects")
            statuses = [{"sha": args.head_sha, **entry} for entry in entries]
        if not isinstance(statuses, list) or not all(isinstance(entry, dict) for entry in statuses):
            raise ValueError("statuses must be a list of status objects")
        if args.command is not None:
            result = validate_gpu_result(
                command=args.command,
                permission=args.permission,
                head_sha=args.head_sha,
                label_ready=args.label_ready,
                statuses=statuses,
            )
            result["ready"] = result.pop("accepted")
        else:
            result = validate_ready_gate(
                label=args.label,
                permission=args.permission,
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
