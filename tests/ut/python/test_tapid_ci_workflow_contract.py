from pathlib import Path
import os
import re
import subprocess


ROOT = Path(__file__).resolve().parents[3]
WORKFLOWS = ROOT / ".github" / "workflows"


def test_gpu_workflows_fetch_sha_scoped_combined_status_and_can_comment_on_prs():
    for name in ("tapid-gpu-smoke.yml", "tapid-gpu-result.yml"):
        source = (WORKFLOWS / name).read_text(encoding="utf-8")
        assert '/status?per_page=100" > statuses.json' in source
        assert '/statuses?per_page=100" > statuses.json' not in source
        assert "pull-requests: write" in source


def test_gpu_result_uses_issue_labels_endpoint():
    source = (WORKFLOWS / "tapid-gpu-result.yml").read_text(encoding="utf-8")
    assert 'issues/$PR_NUMBER/labels?per_page=100' in source
    assert 'pulls/$PR_NUMBER/labels' not in source


def test_smoke_prompt_includes_exact_sha_for_every_result_command():
    source = (WORKFLOWS / "tapid-gpu-smoke.yml").read_text(encoding="utf-8")
    prompt_command = source.split("          printf -v prompt", 1)[1].split("          gh api", 1)[0]
    sha = "c" * 40
    result = subprocess.run(
        ["bash", "-eu", "-c", "printf -v prompt" + prompt_command + '\n printf "%s" "$prompt"'],
        env={**os.environ, "PR_NUMBER": "199", "REPOSITORY": "Jianyu010/gpu_daemon", "HEAD_SHA": sha},
        capture_output=True, text=True, check=True,
    )
    for outcome in ("pass", "fail", "error"):
        assert f"TAPID_GPU_RESULT {outcome} {sha}" in result.stdout


def test_trusted_helpers_use_the_running_workflow_revision():
    for name, expected_checkouts in (
        ("tapid-pr-review.yml", 2),
        ("tapid-gpu-smoke.yml", 1),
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


def test_ready_label_posts_a_local_codex_prompt_after_maintainer_and_review_checks():
    path = WORKFLOWS / "tapid-gpu-smoke.yml"
    source = path.read_text(encoding="utf-8")
    assert "pull_request_target:" in source
    assert "if: github.event.label.name == 'ready'" in source
    assert "permission" in source
    assert "TAPID Architecture + Codex" in (ROOT / "scripts/ci/gpu_ready_gate.py").read_text()
    assert "persist-credentials: false" in source
    assert "copy this prompt into your local Codex session" in source
    assert "gpu_node" in source
    assert "TAPID_GPU_RESULT pass" in source
    assert "runs-on: [self-hosted" not in source
    assert "gpu run" in source
    assert "phase3-e2e" in source and "phase4-e2e" in source and "ipc-e2e" in source
    assert "phase4_e2e_runner 0 1 2 3 --all" in source


def test_gpu_result_comment_is_maintainer_reported_and_head_scoped():
    source = (WORKFLOWS / "tapid-gpu-result.yml").read_text(encoding="utf-8")
    helper = (ROOT / "scripts/ci/gpu_ready_gate.py").read_text(encoding="utf-8")
    assert "issue_comment:" in source
    assert "TAPID_GPU_RESULT " in source
    assert "collaborators/$ACTOR/permission" in source
    assert "pulls/$PR_NUMBER" in source
    assert "TAPID GPU smoke" in source
    assert "the current pull-request head" in helper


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
