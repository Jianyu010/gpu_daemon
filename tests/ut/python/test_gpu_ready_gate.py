import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from scripts.ci.gpu_ready_gate import validate_gpu_result, validate_ready_gate


HEAD = "c" * 40


def test_ready_gate_requires_maintainer_and_success_for_exact_head():
    result = validate_ready_gate(
        label="ready",
        permission="admin",
        head_sha=HEAD,
        statuses=[{"context": "TAPID Architecture + Codex", "state": "success", "sha": HEAD}],
    )

    assert result["ready"] is True


def test_authorization_and_each_gate_fail_closed():
    common = {
        "label": "ready",
        "permission": "write",
        "head_sha": HEAD,
        "statuses": [{"context": "TAPID Architecture + Codex", "state": "success", "sha": HEAD}],
    }

    assert not validate_ready_gate(**common)["ready"]
    assert not validate_ready_gate(**{**common, "label": "other", "permission": "admin"})["ready"]
    assert not validate_ready_gate(
        **{**common, "permission": "admin", "statuses": [{"context": "TAPID Architecture + Codex", "state": "success", "sha": "d" * 40}]}
    )["ready"]
def test_ready_gate_rejects_an_old_success_when_a_newer_status_failed():
    result = validate_ready_gate(
        label="ready",
        permission="admin",
        head_sha=HEAD,
        statuses=[
            {
                "context": "TAPID Architecture + Codex",
                "state": "failure",
                "sha": HEAD,
                "created_at": "2026-10-11T00:02:00Z",
                "id": 2,
            },
            {
                "context": "TAPID Architecture + Codex",
                "state": "success",
                "sha": HEAD,
                "created_at": "2026-10-11T00:01:00Z",
                "id": 1,
            },
        ],
    )

    assert result["ready"] is False


def test_gpu_result_requires_current_maintainer_request_and_exact_head():
    pending = [{"context": "TAPID GPU smoke", "state": "pending", "sha": HEAD}]
    result = validate_gpu_result(
        command=f"TAPID_GPU_RESULT pass {HEAD}",
        permission="maintain",
        head_sha=HEAD,
        label_ready=True,
        statuses=pending,
    )

    assert result == {"accepted": True, "state": "success", "reason": "maintainer GPU result accepted"}


def test_gpu_failure_and_infrastructure_error_map_to_nonpassing_statuses():
    pending = [{"context": "TAPID GPU smoke", "state": "pending", "sha": HEAD}]
    for command_result, expected_state in (("fail", "failure"), ("error", "error")):
        result = validate_gpu_result(
            command=f"TAPID_GPU_RESULT {command_result} {HEAD}",
            permission="admin",
            head_sha=HEAD,
            label_ready=True,
            statuses=pending,
        )
        assert result["accepted"] is True
        assert result["state"] == expected_state


def test_gpu_result_rejects_nonmaintainer_stale_sha_or_missing_pending_status():
    common = {
        "command": f"TAPID_GPU_RESULT pass {HEAD}",
        "permission": "admin",
        "head_sha": HEAD,
        "label_ready": True,
        "statuses": [{"context": "TAPID GPU smoke", "state": "pending", "sha": HEAD}],
    }
    assert not validate_gpu_result(**{**common, "permission": "write"})["accepted"]
    assert not validate_gpu_result(
        **{**common, "command": f"TAPID_GPU_RESULT pass {'d' * 40}"}
    )["accepted"]
    assert not validate_gpu_result(**{**common, "label_ready": False})["accepted"]
    assert not validate_gpu_result(**{**common, "statuses": []})["accepted"]
