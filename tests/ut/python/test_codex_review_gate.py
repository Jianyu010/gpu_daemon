import sys
import json
import os
import subprocess
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from scripts.ci.codex_review_gate import evaluate_review


HEAD = "a" * 40
BOT = "chatgpt-codex-connector[bot]"


def review(review_id=7, *, sha=HEAD, login=BOT, state="COMMENTED"):
    return {
        "id": review_id,
        "commit_id": sha,
        "user": {"login": login},
        "state": state,
        "submitted_at": "2026-10-11T00:00:00Z",
    }


def test_current_codex_review_without_findings_passes():
    result = evaluate_review([review()], {7: []}, HEAD, {BOT})

    assert result["state"] == "passed"
    assert result["review_id"] == 7


def test_p0_or_p1_finding_blocks_the_review_gate():
    comments = {7: [{"path": "src/core/runtime.cu", "body": "[P1] Leaks the slot."}]}

    result = evaluate_review([review()], comments, HEAD, {BOT})

    assert result["state"] == "blocked"
    assert result["findings"] == ["src/core/runtime.cu: [P1] Leaks the slot."]


def test_p2_and_p3_findings_do_not_block_the_review_gate():
    comments = {
        7: [
            {"path": "src/core/runtime.cu", "body": "[P2] Consider reducing this copy."},
            {"path": "include/core/runtime.cuh", "body": "[P3] This name could be clearer."},
        ]
    }

    result = evaluate_review([review()], comments, HEAD, {BOT})

    assert result["state"] == "passed"


@pytest.mark.parametrize("priority, expected", [("P0", "blocked"), ("P1", "blocked"), ("P2", "passed"), ("P3", "passed")])
def test_github_codex_severity_badges_are_classified(priority, expected):
    body = f'**<sub><sub>![{priority} Badge](https://img.shields.io/badge/{priority}-orange?style=flat)</sub></sub> Finding**'
    result = evaluate_review([review()], {7: [{"body": body}]}, HEAD, {BOT})
    assert result["state"] == expected


def test_unmarked_inline_finding_fails_closed():
    comments = {7: [{"path": "include/core/runtime.cuh", "body": "This can race."}]}

    result = evaluate_review([review()], comments, HEAD, {BOT})

    assert result["state"] == "unclassified"


def test_changes_requested_review_blocks_even_without_inline_comments():
    result = evaluate_review([review(state="CHANGES_REQUESTED")], {7: []}, HEAD, {BOT})

    assert result["state"] == "blocked"


def test_p1_in_review_summary_blocks_even_without_inline_comments():
    review_with_summary = {**review(), "body": "[P1] This breaks token output."}

    result = evaluate_review([review_with_summary], {7: []}, HEAD, {BOT})

    assert result["state"] == "blocked"


def test_unclassified_summary_finding_fails_closed_but_clean_summary_passes():
    unclassified = {**review(), "body": "Findings:\n- This can leak the cache."}
    clean = {**review(), "body": "Findings:\n- No findings."}
    unclassified_without_trigger_word = {
        **review(),
        "body": "## Findings\n- The cleanup path can race with shutdown.",
    }

    assert evaluate_review([unclassified], {7: []}, HEAD, {BOT})["state"] == "unclassified"
    assert evaluate_review([unclassified_without_trigger_word], {7: []}, HEAD, {BOT})["state"] == "unclassified"
    assert evaluate_review([clean], {7: []}, HEAD, {BOT})["state"] == "passed"


def test_stale_or_non_codex_review_does_not_pass_current_head():
    reviews = [review(7, sha="b" * 40), review(8, login="other-reviewer")]

    result = evaluate_review(reviews, {7: [], 8: []}, HEAD, {BOT})

    assert result["state"] == "pending"


def clean_signal(sha=HEAD[:7], status='✅ **Completed** <relative-time datetime="2026-10-11T01:00:00Z">now</relative-time>'):
    summary = {
        "id": 11, "user": {"login": BOT}, "updated_at": "2026-10-11T01:00:01Z",
        "body": '<!-- codex-pull-request-review-summary -->\n'
        f'| 📝 **Code Review** | {status} | `{sha}` | PR opened |\n',
    }
    reaction = {"user": {"login": BOT}, "content": "+1", "created_at": "2026-10-11T01:00:02Z"}
    return summary, reaction


def test_current_completed_summary_and_bot_thumb_pass_without_review_submission():
    summary, reaction = clean_signal()
    result = evaluate_review([], {}, HEAD, {BOT}, issue_comments=[summary], reactions=[reaction])
    assert result["state"] == "passed"


@pytest.mark.parametrize("invalid", ["stale_sha", "running", "stale_thumb", "other_author", "other_reactor", "eyes", "missing_summary", "security_only"])
def test_clean_signal_fails_closed_for_stale_running_or_untrusted_evidence(invalid):
    summary, reaction = clean_signal()
    if invalid == "stale_sha":
        summary, _ = clean_signal(sha="b" * 7)
    elif invalid == "running":
        summary, _ = clean_signal(status='🔄 **Running** since <relative-time datetime="2026-10-11T01:00:00Z">now</relative-time>')
    elif invalid == "stale_thumb":
        reaction["created_at"] = "2026-10-11T00:00:00Z"
    elif invalid == "other_author":
        summary["user"]["login"] = "developer"
    elif invalid == "other_reactor":
        reaction["user"]["login"] = "developer"
    elif invalid == "eyes":
        reaction["content"] = "eyes"
    elif invalid == "security_only":
        summary["body"] = summary["body"].replace("Code Review", "Security Review")
    result = evaluate_review([], {}, HEAD, {BOT}, issue_comments=[] if invalid == "missing_summary" else [summary], reactions=[reaction])
    assert result["state"] == "pending"


def test_severe_review_takes_precedence_over_clean_signal():
    summary, reaction = clean_signal()
    result = evaluate_review([review()], {7: [{"body": "[P1] Still broken."}]}, HEAD, {BOT}, issue_comments=[summary], reactions=[reaction])
    assert result["state"] == "blocked"


@pytest.mark.parametrize("reaction_location, expected_state", [("pr", "passed"), ("manual_request", "passed"), ("pr", "blocked")])
def test_script_gates_real_completion_signals_and_preserves_classified_failures(tmp_path, reaction_location, expected_state):
    summary, reaction = clean_signal()
    fixture = tmp_path / "responses.json"
    fixture.write_text(json.dumps({
        "repos/test/repo/pulls/1/reviews?per_page=100": [review()] if expected_state == "blocked" else [],
        "repos/test/repo/pulls/1/reviews/7/comments?per_page=100": [{"body": "![P1 Badge](https://img.shields.io/badge/P1-orange) Finding"}],
        "repos/test/repo/issues/1/comments?per_page=100": [summary, {
            "id": 9, "user": {"login": "maintainer", "type": "User"},
            "body": "@codex review", "created_at": "2026-10-10T00:00:00Z",
        }, {
            "id": 12, "user": {"login": "maintainer", "type": "User"},
            "body": "@codex review", "created_at": "2026-10-11T00:59:59Z",
        }],
        "repos/test/repo/issues/1/reactions?per_page=100": [reaction] if reaction_location == "pr" else [],
        "repos/test/repo/issues/comments/10/reactions?per_page=100": [],
        "repos/test/repo/issues/comments/12/reactions?per_page=100": [reaction] if reaction_location == "manual_request" else [],
        f"repos/test/repo/commits/{HEAD[:7]}": HEAD,
    }))
    log = tmp_path / "writes.jsonl"
    output = tmp_path / "output"
    gh = tmp_path / "gh"
    gh.write_text('''#!/usr/bin/env python3
import json, os, sys
args = sys.argv[1:]
endpoint = next(arg for arg in args if arg.startswith("repos/"))
if "POST" in args:
    with open(os.environ["FIXTURE_WRITES"], "a") as stream:
        stream.write(json.dumps({"args": args, "token": os.environ["GH_TOKEN"]}) + "\\n")
    print(json.dumps({"id": 10, "created_at": "2026-10-11T00:59:59Z"}))
else:
    value = json.load(open(os.environ["FIXTURE_RESPONSES"]))[endpoint]
    if isinstance(value, list):
        for item in value:
            print(json.dumps(item))
    else:
        print(value)
''')
    gh.chmod(0o755)
    env = {**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}",
           "GH_TOKEN": "fixture", "GITHUB_REPOSITORY": "test/repo",
           "PR_NUMBER": "1", "HEAD_SHA": HEAD, "CODEX_REVIEW_BOT": BOT,
           "GITHUB_RUN_URL": "https://example.com/run/1", "CODEX_REVIEW_TIMEOUT_SECONDS": "5",
           "GITHUB_OUTPUT": str(output),
           "CODEX_REVIEW_POLL_SECONDS": "0",
           "FIXTURE_RESPONSES": str(fixture), "FIXTURE_WRITES": str(log)}
    script = Path(__file__).resolve().parents[3] / "scripts/ci/request_and_wait_for_codex_review.sh"
    result = subprocess.run(["bash", str(script)], env=env, capture_output=True, text=True, timeout=10)
    assert result.returncode == (1 if expected_state == "blocked" else 0), result.stderr
    assert "classified=true" in output.read_text()
    writes = [json.loads(line) for line in log.read_text().splitlines()]
    assert any(f"state={'failure' if expected_state == 'blocked' else 'success'}" in write["args"] for write in writes)
    requests = [write for write in writes if "body=@codex review" in write["args"]]
    assert requests == [], "The Actions bot cannot trigger subscription-backed Codex reviews"
    assert any("automatic Codex review" in " ".join(write["args"]) for write in writes)
