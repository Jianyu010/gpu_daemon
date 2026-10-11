#!/usr/bin/env python3
"""Evaluate a Codex GitHub code review for one exact pull-request head."""

from __future__ import annotations

import argparse
import json
import re
import sys
from typing import Any


SEVERITY_RE = re.compile(r"\[(P[0-3])\]", re.IGNORECASE)
FINDING_TERMS_RE = re.compile(r"\b(findings?|issues?|bugs?|problems?|concerns?|risks?)\b", re.I)
CLEAR_RE = re.compile(
    r"\b(?:no\s+(?:actionable\s+)?(?:findings?|issues?|bugs?|problems?|concerns?)|"
    r"(?:findings?|issues?|bugs?|problems?|concerns?)\s*:\s*(?:none|n/?a)|"
    r"nothing\s+(?:to\s+)?(?:fix|address|report)|none(?:\s+identified)?)\b",
    re.I,
)
FINDINGS_HEADING_RE = re.compile(r"^\s*(?:#{1,6}\s*)?(?:findings?|issues?)\s*:?[ \t]*$", re.I)


def evaluate_review(
    reviews: list[dict[str, Any]],
    comments_by_review: dict[int | str, list[dict[str, Any]]],
    head_sha: str,
    reviewer_logins: set[str],
) -> dict[str, Any]:
    """Return pending/passed/blocked/unclassified for the latest current-head review."""
    current = [
        review
        for review in reviews
        if review.get("commit_id") == head_sha
        and review.get("state") not in (None, "PENDING", "DISMISSED")
        and (review.get("user") or {}).get("login") in reviewer_logins
    ]
    if not current:
        return {"state": "pending", "reason": "no Codex review for the current commit"}

    latest = max(
        current,
        key=lambda item: (item.get("submitted_at") or "", int(item.get("id") or 0)),
    )
    review_id = latest["id"]
    comments = comments_by_review.get(review_id, comments_by_review.get(str(review_id), []))
    blockers: list[str] = []
    unclassified: list[str] = []
    if latest.get("state") == "CHANGES_REQUESTED":
        blockers.append("Codex submitted a changes-requested review")
    review_body = (latest.get("body") or "").strip()
    if review_body:
        body_severities = {item.upper() for item in SEVERITY_RE.findall(review_body)}
        if body_severities & {"P0", "P1"}:
            blockers.append(f"review summary: {review_body}")
        in_findings_section = False
        for line in review_body.splitlines():
            if FINDINGS_HEADING_RE.match(line):
                in_findings_section = True
                continue
            if line.lstrip().startswith("#"):
                in_findings_section = False
                continue
            candidate = re.sub(r"^\s*(?:[-*+]|\d+[.)])\s*", "", line).strip()
            if in_findings_section and candidate:
                if not SEVERITY_RE.search(candidate) and not CLEAR_RE.search(candidate):
                    unclassified.append(f"review summary: {candidate}")
                continue
            if (
                candidate
                and FINDING_TERMS_RE.search(candidate)
                and not SEVERITY_RE.search(candidate)
                and not CLEAR_RE.search(candidate)
            ):
                unclassified.append(f"review summary: {candidate}")
    for comment in comments:
        path = comment.get("path") or "(unknown path)"
        body = (comment.get("body") or "").strip()
        severity_match = SEVERITY_RE.search(body)
        if not severity_match:
            unclassified.append(f"{path}: {body}")
        elif severity_match.group(1).upper() in {"P0", "P1"}:
            blockers.append(f"{path}: {body}")

    if blockers:
        return {"state": "blocked", "review_id": review_id, "findings": blockers}
    if unclassified:
        return {"state": "unclassified", "review_id": review_id, "findings": unclassified}
    return {"state": "passed", "review_id": review_id, "findings": []}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--head-sha", required=True)
    parser.add_argument("--reviewer", action="append", required=True)
    parser.add_argument("--reviews", required=True, help="JSON array from the GitHub reviews API")
    parser.add_argument(
        "--comments", required=True, help="JSON object mapping review ID to inline comments"
    )
    args = parser.parse_args()
    try:
        with open(args.reviews, encoding="utf-8") as stream:
            reviews = json.load(stream)
        with open(args.comments, encoding="utf-8") as stream:
            comments = json.load(stream)
        result = evaluate_review(reviews, comments, args.head_sha, set(args.reviewer))
    except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
        print(json.dumps({"state": "error", "reason": str(exc)}))
        return 2
    print(json.dumps(result))
    return {"passed": 0, "blocked": 1, "unclassified": 1, "pending": 3}.get(
        result["state"], 2
    )


if __name__ == "__main__":
    sys.exit(main())
