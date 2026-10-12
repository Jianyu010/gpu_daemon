#!/usr/bin/env python3
"""Post manual GPU requests after CI, record results, and maintain ready labels."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.ci.gpu_ready_gate import (
    GPU_CONTEXT, REVIEW_CONTEXT, latest_status, normalize_statuses,
    validate_gpu_result, validate_ready_gate,
)


def api(path: str, method: str = "GET", data: dict[str, Any] | None = None) -> Any:
    command = ["gh", "api", "--method", method, path]
    if data is not None:
        command += ["--input", "-"]
    elif method == "GET" and "per_page=" in path:
        command += ["--paginate", "--slurp"]
    result = subprocess.run(command, input=json.dumps(data) if data is not None else None,
                            text=True, capture_output=True, check=True)
    payload = json.loads(result.stdout) if result.stdout.strip() else None
    if "--slurp" in command and isinstance(payload, list):
        # Array endpoints paginate; combined status is an object with a statuses list.
        if all(isinstance(page, list) for page in payload):
            return [item for page in payload for item in page]
        if payload and all(isinstance(page, dict) and "statuses" in page for page in payload):
            if len({page.get("sha") for page in payload}) != 1:
                raise ValueError("status pages disagree on the commit SHA")
            return {**payload[0], "statuses": [item for page in payload for item in page["statuses"]]}
    return payload


def endpoint(suffix: str) -> str:
    return f"repos/{os.environ['REPOSITORY']}/{suffix}"


def pull(number: int) -> dict[str, Any]:
    pr = api(endpoint(f"pulls/{number}"))
    if pr["state"] != "open":
        raise ValueError("pull request is no longer open")
    return pr


def statuses(sha: str) -> list[dict[str, Any]]:
    return normalize_statuses(api(endpoint(f"commits/{sha}/status?per_page=100")), sha)


def check_head(number: int, sha: str) -> None:
    if pull(number)["head"]["sha"] != sha:
        raise ValueError("pull-request head changed; waiting for the new commit's checks")


def clear_ready(number: int) -> None:
    labels = api(endpoint(f"issues/{number}/labels?per_page=100"))
    if any(label["name"] == "ready" for label in labels):
        api(endpoint(f"issues/{number}/labels/ready"), "DELETE")


def discover() -> list[int]:
    # Private-fork pull_request_target runs can have empty pull_requests metadata.
    # The exact-head status points to the originating run and is the association.
    candidates = []
    for pr in api(endpoint("pulls?state=open&per_page=100")):
        sha = pr["head"]["sha"]
        gate = validate_ready_gate(head_sha=sha, statuses=statuses(sha),
                                   review_run_url=os.environ["REVIEW_RUN_URL"])
        if gate["ready"]:
            candidates.append(pr["number"])
    return candidates


def smoke_prompt(number: int, sha: str) -> str:
    return f"""Review and GPU-smoke-test PR #{number} in {os.environ['REPOSITORY']} at exact head commit {sha}.

Use the hp-laptop skill to access gpu_node. This is test-only: do not edit files, commit, push, merge, or post to GitHub.

1. Inspect the PR and confirm its current head is still {sha}. Use an isolated checkout/worktree for that exact commit; do not test a stale local branch.
2. Check gpu_node availability and run every CUDA command through the `gpu run` reservation wrapper. Do not launch CUDA tests outside a reservation. Use four GPUs, ARCH=sm_89, and a 120-minute timeout.
3. From the exact PR checkout, run and preserve complete output and exit status:
   `gpu run --gpus 4 --wait 60m --timeout 120m --note "TAPID PR #{number} smoke" -- bash -lc 'set -euo pipefail; make -j16 ARCH=sm_89 phase3-e2e phase4-e2e ipc-e2e; build/phase3_e2e_runner 0 1 2 3 --all; build/phase4_e2e_runner 0 1 2 3 --all; build/ipc_e2e_runner 0 1 2 3 --all'`
4. Verify the tested checkout SHA is still {sha}. Report the exact command, GPU model, test outcomes, and any failure or environment limitation. Do not claim a pass if a command was skipped or its result is unknown.
5. Based on the evidence, finish by showing me exactly one result comment to post: `TAPID_GPU_RESULT pass {sha}` if every test passed; `TAPID_GPU_RESULT fail {sha}` for a test failure; or `TAPID_GPU_RESULT error {sha}` if the run was blocked by infrastructure. Do not post the result yourself."""


def request(number: int) -> None:
    pr = pull(number)
    sha = pr["head"]["sha"]
    gate = validate_ready_gate(head_sha=sha, statuses=statuses(sha),
                               review_run_url=os.environ["REVIEW_RUN_URL"])
    if not gate["ready"]:
        print(gate["reason"])
        return
    check_head(number, sha)
    clear_ready(number)
    marker = f"<!-- tapid-gpu-local-request:{sha} -->"
    body = f"""{marker}
### Local Codex GPU smoke requested

All architecture and Codex review checks passed. Maintainer @{os.environ.get('GPU_MAINTAINER', 'Jianyu010')}, copy this prompt into your local Codex session.

PR: {pr['html_url']}
Head: `{sha}`

```text
{smoke_prompt(number, sha)}
```

Review the evidence and post the exact `TAPID_GPU_RESULT` command yourself. A passing result automatically adds `ready`; a failure or infrastructure error leaves it absent."""
    # Reuse the prompt for a retry of the same SHA, rather than adding duplicates.
    comments = api(endpoint(f"issues/{number}/comments?per_page=100"))
    previous = next((comment for comment in reversed(comments)
                     if marker in comment.get("body", "") and comment.get("user", {}).get("login") == "github-actions[bot]"), None)
    check_head(number, sha)
    if previous:
        api(endpoint(f"issues/comments/{previous['id']}"), "PATCH", {"body": body})
    else:
        api(endpoint(f"issues/{number}/comments"), "POST", {"body": body})
    api(endpoint(f"statuses/{sha}"), "POST", {
        "state": "pending", "context": GPU_CONTEXT,
        "description": "Awaiting maintainer local Codex GPU smoke run",
        "target_url": os.environ["RUN_URL"],
    })


def report(number: int) -> None:
    sha = pull(number)["head"]["sha"]
    permission = api(endpoint(f"collaborators/{os.environ['ACTOR']}/permission"))["permission"]
    result = validate_gpu_result(command=os.environ["COMMENT_BODY"], permission=permission,
                                 head_sha=sha, statuses=statuses(sha), result_url=os.environ["COMMENT_URL"])
    if not result["accepted"]:
        raise ValueError(result["reason"])
    check_head(number, sha)
    api(endpoint(f"statuses/{sha}"), "POST", {
        "state": result["state"], "context": GPU_CONTEXT,
        "description": f"Maintainer local GPU smoke result: {result['state']}",
        "target_url": os.environ["COMMENT_URL"],
    })
    check_head(number, sha)
    if result["add_ready"]:
        api(endpoint(f"issues/{number}/labels"), "POST", {"labels": ["ready"]})
        # A push can race the label API; never leave ready attached to a new head.
        try:
            check_head(number, sha)
        except ValueError:
            clear_ready(number)
            raise
    else:
        clear_ready(number)
    body = (f"<!-- tapid-gpu-result-recorded:{sha} -->\nRecorded maintainer local GPU smoke "
            f"result `{result['state']}` for commit `{sha}`. "
            + ("Added `ready` automatically." if result["add_ready"] else "The PR is not ready."))
    api(endpoint(f"issues/{number}/comments"), "POST", {"body": body})


def invalidate(number: int) -> None:
    sha = pull(number)["head"]["sha"]
    current = statuses(sha)
    review = latest_status(current, REVIEW_CONTEXT, sha)
    gpu = latest_status(current, GPU_CONTEXT, sha)
    # A queued update handler must not undo a later pass for this same head.
    if not (review and review.get("state") == "success" and gpu and gpu.get("state") == "success"):
        check_head(number, sha)
        clear_ready(number)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["discover", "request", "report", "invalidate"])
    parser.add_argument("--pr", type=int)
    args = parser.parse_args()
    try:
        if args.mode == "discover":
            print(json.dumps(discover()))
        else:
            if not args.pr or args.pr < 1:
                raise ValueError("a positive PR number is required")
            {"request": request, "report": report, "invalidate": invalidate}[args.mode](args.pr)
    except (ValueError, KeyError, subprocess.CalledProcessError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
