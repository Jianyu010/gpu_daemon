import sys
from pathlib import Path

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
