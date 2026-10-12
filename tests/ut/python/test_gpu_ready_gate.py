import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scripts.ci.gpu_ready_gate import validate_gpu_result, validate_ready_gate

HEAD = 'c' * 40
RUN_URL = 'https://github.com/Jianyu010/gpu_daemon/actions/runs/123'
REVIEW = {'context': 'TAPID Architecture + Codex', 'state': 'success', 'sha': HEAD, 'target_url': RUN_URL, 'id': 2}
PENDING = {'context': 'TAPID GPU smoke', 'state': 'pending', 'sha': HEAD, 'id': 3}


def run_gate_cli(tmp_path, payload, *extra_args):
    path = tmp_path / 'statuses.json'
    path.write_text(json.dumps(payload))
    return subprocess.run([sys.executable, str(Path(__file__).resolve().parents[3] / 'scripts/ci/gpu_ready_gate.py'),
        '--head-sha', HEAD, '--statuses', str(path), *extra_args], capture_output=True, text=True)


def test_request_is_automatic_after_current_head_review_passes():
    assert validate_ready_gate(head_sha=HEAD, statuses=[REVIEW], review_run_url=RUN_URL)['ready']


def test_request_rejects_wrong_run_stale_sha_and_nonpassing_review():
    for change in ({'target_url': RUN_URL + '4'}, {'sha': 'd' * 40}, {'state': 'pending'}, {'state': 'failure'}):
        assert not validate_ready_gate(head_sha=HEAD, statuses=[{**REVIEW, **change}], review_run_url=RUN_URL)['ready']
    assert not validate_ready_gate(head_sha=HEAD, statuses=[], review_run_url=RUN_URL)['ready']


def test_request_and_result_reject_old_success_when_newer_review_failed():
    statuses = [REVIEW, {**REVIEW, 'id': 4, 'state': 'failure'}, PENDING]
    assert not validate_ready_gate(head_sha=HEAD, statuses=statuses, review_run_url=RUN_URL)['ready']
    assert not validate_gpu_result(command=f'TAPID_GPU_RESULT pass {HEAD}', permission='admin', head_sha=HEAD, statuses=statuses)['accepted']


def test_request_does_not_duplicate_pending_or_completed_gpu_smoke():
    for state in ('pending', 'success'):
        assert not validate_ready_gate(head_sha=HEAD, statuses=[REVIEW, {**PENDING, 'state': state}], review_run_url=RUN_URL)['ready']
    for state in ('failure', 'error'):
        assert validate_ready_gate(head_sha=HEAD, statuses=[REVIEW, {**PENDING, 'state': state}], review_run_url=RUN_URL)['ready']


def test_result_without_ready_label_is_accepted_and_only_pass_adds_ready():
    for outcome, state in (('pass', 'success'), ('fail', 'failure'), ('error', 'error')):
        result = validate_gpu_result(command=f'TAPID_GPU_RESULT {outcome} {HEAD}', permission='maintain', head_sha=HEAD, statuses=[REVIEW, PENDING])
        assert result['accepted']
        assert result['state'] == state
        assert result['add_ready'] == (outcome == 'pass')


def test_result_rejects_nonmaintainer_stale_sha_bad_command_and_missing_request():
    common = dict(command=f'TAPID_GPU_RESULT pass {HEAD}', permission='admin', head_sha=HEAD, statuses=[REVIEW, PENDING])
    for override in ({'permission': 'write'}, {'command': f'TAPID_GPU_RESULT pass {"d" * 40}'},
                     {'command': f'TAPID_GPU_RESULT pass {HEAD} extra'}, {'statuses': [REVIEW]},
                     {'statuses': [PENDING]}, {'statuses': [REVIEW, {**PENDING, 'state': 'success'}]}):
        assert not validate_gpu_result(**{**common, **override})['accepted']


def test_request_cli_accepts_combined_status_without_entry_sha(tmp_path):
    entry = {key: value for key, value in REVIEW.items() if key != 'sha'}
    result = run_gate_cli(tmp_path, {'sha': HEAD, 'statuses': [entry]}, '--review-run-url', RUN_URL)
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads(result.stdout)['ready']


def test_result_cli_accepts_without_label(tmp_path):
    entries = [{key: value for key, value in status.items() if key != 'sha'} for status in (REVIEW, PENDING)]
    result = run_gate_cli(tmp_path, {'sha': HEAD, 'statuses': entries}, '--permission', 'admin', '--command', f'TAPID_GPU_RESULT pass {HEAD}')
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads(result.stdout)['add_ready']


def test_cli_rejects_stale_or_missing_combined_sha(tmp_path):
    for sha in ('d' * 40, None):
        result = run_gate_cli(tmp_path, {'sha': sha, 'statuses': [REVIEW]}, '--review-run-url', RUN_URL)
        assert result.returncode != 0
