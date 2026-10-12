from pathlib import Path
import sys
import re


ROOT = Path(__file__).resolve().parents[3]
WORKFLOWS = ROOT / ".github" / "workflows"
sys.path.insert(0, str(ROOT))
from scripts.ci.manage_gpu_smoke import smoke_prompt
HELPER = (ROOT / "scripts/ci/manage_gpu_smoke.py").read_text()


def test_gpu_workflows_fetch_sha_scoped_combined_status_and_can_comment_on_prs():
    for name in ("tapid-gpu-smoke.yml", "tapid-gpu-result.yml"):
        source = (WORKFLOWS / name).read_text()
        assert "manage_gpu_smoke.py" in source
        assert "pull-requests: write" in source
    assert 'commits/{sha}/status?per_page=100' in HELPER
    assert 'commits/{sha}/statuses?' not in HELPER


def test_gpu_result_uses_issue_labels_endpoint():
    assert 'issues/{number}/labels?per_page=100' in HELPER
    assert 'pulls/{number}/labels' not in HELPER


def test_smoke_prompt_includes_exact_sha_for_every_result_command(monkeypatch):
    monkeypatch.setenv("REPOSITORY", "Jianyu010/gpu_daemon")
    sha = "c" * 40
    prompt = smoke_prompt(199, sha)
    for outcome in ("pass", "fail", "error"):
        assert f"TAPID_GPU_RESULT {outcome} {sha}" in prompt


def test_trusted_helpers_use_the_running_workflow_revision():
    for name, expected_checkouts in (
        ("tapid-pr-review.yml", 2),
        ("tapid-gpu-smoke.yml", 3),
        ("tapid-gpu-result.yml", 1),
    ):
        source = (WORKFLOWS / name).read_text(encoding="utf-8")
        assert source.count("ref: ${{ github.workflow_sha }}") == expected_checkouts
        assert "ref: ${{ github.event.pull_request.base.sha }}" not in source
        assert "ref: ${{ github.event.repository.default_branch }}" not in source


def test_architecture_then_codex_workflow_is_sequential_and_scoped():
    path = WORKFLOWS / "tapid-pr-review.yml"
    source = path.read_text(encoding="utf-8")
    assert "pull_request_target:" in source
    assert "TAPID Architecture + Codex" in source
    assert "Waiting for an automatic Codex review" in (ROOT / "scripts/ci/request_and_wait_for_codex_review.sh").read_text()
    assert "persist-credentials: false" in source
    assert "contents: read" in source
    assert "statuses: write" in source
    job_env = re.search(
        r"  architecture-and-codex-review:\n(?P<job>.*?)(?=\n  [a-zA-Z0-9_-]+:\n|\Z)",
        source,
        re.DOTALL,
    ).group("job")
    job_env = job_env.split("    steps:\n", maxsplit=1)[0]
    assert "GH_TOKEN:" not in job_env
    assert "steps.codex_review.outputs.classified != 'true'" in source


def test_prompt_follows_successful_review_completion_and_never_label_application():
    source = (WORKFLOWS / "tapid-gpu-smoke.yml").read_text()
    assert "workflow_run:" in source
    assert "workflows: [TAPID PR Review]" in source
    assert "types: [completed]" in source
    assert "github.event.workflow_run.conclusion == 'success'" in source
    assert "github.event.workflow_run.event == 'pull_request_target'" in source
    assert "needs: discover-reviewed-prs" in source
    assert "github.event.label" not in source and "labeled" not in source
    assert "copy this prompt into your local Codex session" in HELPER
    assert "gpu_node" in HELPER and "gpu run" in HELPER
    assert "phase3-e2e" in HELPER and "phase4-e2e" in HELPER and "ipc-e2e" in HELPER
    assert "phase4_e2e_runner 0 1 2 3 --all" in HELPER
    assert "runs-on: [self-hosted" not in source


def test_gpu_result_is_maintainer_reported_and_ready_is_output():
    source = (WORKFLOWS / "tapid-gpu-result.yml").read_text()
    assert "issue_comment:" in source
    assert "TAPID_GPU_RESULT " in source
    assert "manage_gpu_smoke.py report" in source
    assert "collaborators/{os.environ['ACTOR']}/permission" in HELPER
    assert 'pulls/{number}' in HELPER
    assert 'if result["add_ready"]:' in HELPER
    assert '{"labels": ["ready"]}' in HELPER
    assert "label_ready" not in (ROOT / "scripts/ci/gpu_ready_gate.py").read_text()


def test_gpu_mutations_share_pr_scoped_serialization_and_invalidate_on_push():
    smoke = (WORKFLOWS / "tapid-gpu-smoke.yml").read_text()
    report = (WORKFLOWS / "tapid-gpu-result.yml").read_text()
    assert "types: [opened, synchronize, reopened]" in smoke
    assert "manage_gpu_smoke.py invalidate" in smoke
    assert smoke.count("group: tapid-gpu-state-") == 2
    assert "group: tapid-gpu-state-" in report
    assert "cancel-in-progress: false" in report
    assert smoke.count("queue: max") == 2
    assert "queue: max" in report


def test_fork_inspection_has_read_only_token_and_uses_base_repository_pr_ref():
    source = (WORKFLOWS / "tapid-pr-review.yml").read_text(encoding="utf-8")
    match = re.search(r"  architecture:\n(.*?)(?=\n  [\w-]+:\n|\Z)", source, re.DOTALL)
    assert match, "Fork inspection must have its own read-only job"
    architecture = match.group(1)
    assert "contents: read" in architecture
    assert ": write" not in architecture
    assert "GH_TOKEN:" not in architecture
    assert "secrets." not in architecture
    assert "allow-unsafe-pr-checkout: true" in architecture
    assert "refs/pull/${{ github.event.pull_request.number }}/head" in architecture
    assert "head.repo.full_name" not in architecture
    assert "git -C target rev-parse HEAD" in architecture
    assert "needs: [mark-pending, architecture]" in source
