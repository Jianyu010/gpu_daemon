import sys
from pathlib import Path
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scripts.ci import manage_gpu_smoke as flow

HEAD = 'c' * 40
RUN = 'https://github.com/Jianyu010/gpu_daemon/actions/runs/123'
REPO = 'Jianyu010/gpu_daemon'

class GitHub:
    def __init__(self, state=None, review='success', labels=None, permission='admin'):
        self.pr = {'number': 200, 'state': 'open', 'head': {'sha': HEAD}, 'html_url': f'https://github.com/{REPO}/pull/200'}
        self.statuses = [{'context': 'TAPID Architecture + Codex', 'state': review, 'target_url': RUN, 'id': 1}]
        if state:
            self.statuses.append({'context': 'TAPID GPU smoke', 'state': state, 'id': 2})
        self.labels = list(labels or [])
        self.permission = permission
        self.writes = []
        self.reads = 0
        self.change_on_read = None

    def api(self, path, method='GET', data=None):
        endpoint = path.removeprefix(f'repos/{REPO}/')
        if method != 'GET':
            self.writes.append((endpoint, method, data))
            if endpoint.endswith('/labels'):
                self.labels.extend(data['labels'])
            elif endpoint.endswith('/labels/ready'):
                self.labels = [x for x in self.labels if x != 'ready']
            return {'id': 1234}
        if endpoint.startswith('pulls?'):
            return [self.pr]
        if endpoint == 'pulls/200':
            self.reads += 1
            if self.change_on_read == self.reads:
                self.pr = {**self.pr, 'head': {'sha': 'd' * 40}}
            return self.pr
        if endpoint.startswith('commits/'):
            return {'sha': HEAD, 'statuses': self.statuses}
        if endpoint.endswith('/permission'):
            return {'permission': self.permission}
        if endpoint.endswith('/labels?per_page=100'):
            return [{'name': name} for name in self.labels]
        if endpoint.endswith('/comments?per_page=100'):
            return []
        raise AssertionError(endpoint)

@pytest.fixture
def setup(monkeypatch):
    monkeypatch.setenv('REPOSITORY', REPO)
    monkeypatch.setenv('REVIEW_RUN_URL', RUN)
    monkeypatch.setenv('RUN_URL', RUN + '4')
    monkeypatch.setenv('GPU_MAINTAINER', 'Jianyu010')
    monkeypatch.setenv('ACTOR', 'Jianyu010')
    monkeypatch.setenv('COMMENT_URL', 'https://github.com/comment/123')
    def install(**kwargs):
        fake = GitHub(**kwargs)
        monkeypatch.setattr(flow, 'api', fake.api)
        return fake
    return install


def test_completed_review_discovers_private_fork_without_run_pr_metadata(setup):
    setup()
    assert flow.discover() == [200]


def test_wrong_run_or_failed_review_is_not_discovered(setup):
    fake = setup()
    fake.statuses[0]['target_url'] += '9'
    assert flow.discover() == []
    setup(review='failure')
    assert flow.discover() == []


def test_request_posts_prompt_and_pending_without_ready_label(setup):
    fake = setup()
    flow.request(200)
    bodies = [data['body'] for endpoint, method, data in fake.writes if endpoint.endswith('/comments')]
    assert len(bodies) == 1
    for outcome in ('pass', 'fail', 'error'):
        assert f'TAPID_GPU_RESULT {outcome} {HEAD}' in bodies[0]
    assert 'gpu run' in bodies[0] and '@Jianyu010' in bodies[0]
    assert any(data.get('state') == 'pending' for _, _, data in fake.writes)
    assert 'ready' not in fake.labels


def test_request_is_idempotent_for_pending_or_success(setup):
    for state in ('pending', 'success'):
        fake = setup(state=state)
        flow.request(200)
        assert not fake.writes


@pytest.mark.parametrize('outcome,state,ready', [('pass', 'success', True), ('fail', 'failure', False), ('error', 'error', False)])
def test_maintainer_result_sets_status_and_ready_only_on_pass(setup, monkeypatch, outcome, state, ready):
    fake = setup(state='pending')
    monkeypatch.setenv('COMMENT_BODY', f'TAPID_GPU_RESULT {outcome} {HEAD}')
    flow.report(200)
    assert ('ready' in fake.labels) is ready
    assert any(endpoint == f'statuses/{HEAD}' and data['state'] == state for endpoint, _, data in fake.writes)


def test_result_rejects_unauthorized_or_stale_reports_without_writes(setup, monkeypatch):
    for permission, sha in [('write', HEAD), ('admin', 'd' * 40)]:
        fake = setup(state='pending', permission=permission)
        monkeypatch.setenv('COMMENT_BODY', f'TAPID_GPU_RESULT pass {sha}')
        with pytest.raises(ValueError):
            flow.report(200)
        assert not fake.writes


def test_head_change_before_result_publication_prevents_ready(setup, monkeypatch):
    fake = setup(state='pending')
    fake.change_on_read = 2
    monkeypatch.setenv('COMMENT_BODY', f'TAPID_GPU_RESULT pass {HEAD}')
    with pytest.raises(ValueError):
        flow.report(200)
    assert not fake.writes


def test_update_removes_stale_ready_but_preserves_current_verified_pass(setup):
    fake = setup(labels=['ready'])
    flow.invalidate(200)
    assert 'ready' not in fake.labels
    fake = setup(state='success', labels=['ready'])
    flow.invalidate(200)
    assert 'ready' in fake.labels


def test_push_during_label_addition_cleans_up_ready(setup, monkeypatch):
    fake = setup(state='pending')
    fake.change_on_read = 4
    monkeypatch.setenv('COMMENT_BODY', f'TAPID_GPU_RESULT pass {HEAD}')
    with pytest.raises(ValueError):
        flow.report(200)
    assert 'ready' not in fake.labels


def test_retry_reuses_the_bot_prompt_and_ignores_user_marker(setup, monkeypatch):
    fake = setup(state='failure')
    original_api = fake.api
    def api(path, method='GET', data=None):
        if path.endswith('/comments?per_page=100'):
            return [{'id': 42, 'body': f'<!-- tapid-gpu-local-request:{HEAD} -->', 'user': {'login': 'github-actions[bot]'}},
                    {'id': 43, 'body': f'<!-- tapid-gpu-local-request:{HEAD} -->', 'user': {'login': 'untrusted-user'}}]
        return original_api(path, method, data)
    monkeypatch.setattr(flow, 'api', api)
    flow.request(200)
    assert any(endpoint == 'issues/comments/42' and method == 'PATCH' for endpoint, method, _ in fake.writes)
    assert not any(endpoint == 'issues/comments/43' for endpoint, _, _ in fake.writes)


def test_real_api_wrapper_paginates_arrays_and_combined_statuses(monkeypatch):
    import json
    import subprocess
    for pages, expected in (([[{'number': 1}], [{'number': 2}]], [{'number': 1}, {'number': 2}]),
                            ([{'sha': HEAD, 'statuses': [{'id': 1}]}, {'sha': HEAD, 'statuses': [{'id': 2}]}],
                             {'sha': HEAD, 'statuses': [{'id': 1}, {'id': 2}]})):
        def run(command, **kwargs):
            assert '--paginate' in command and '--slurp' in command
            return subprocess.CompletedProcess(command, 0, json.dumps(pages), '')
        monkeypatch.setattr(flow.subprocess, 'run', run)
        assert flow.api('repos/example/data?per_page=100') == expected


def test_api_wrapper_passes_comment_as_json_without_shell_interpolation(monkeypatch):
    import json
    import subprocess
    body = '`$(uname)`\n${SECRET}'
    def run(command, **kwargs):
        assert command[-2:] == ['--input', '-']
        assert json.loads(kwargs['input']) == {'body': body}
        assert 'shell' not in kwargs
        return subprocess.CompletedProcess(command, 0, '{"id": 1}', '')
    monkeypatch.setattr(flow.subprocess, 'run', run)
    assert flow.api('repos/example/comments', 'POST', {'body': body}) == {'id': 1}


def test_report_rerun_recovers_when_ready_label_api_failed(setup, monkeypatch):
    import subprocess
    fake = setup(state='pending')
    monkeypatch.setenv('COMMENT_BODY', f'TAPID_GPU_RESULT pass {HEAD}')
    original_api = fake.api
    fail_label = True
    def api(path, method='GET', data=None):
        nonlocal fail_label
        if method == 'POST' and path.endswith('/labels') and fail_label:
            fail_label = False
            raise subprocess.CalledProcessError(1, ['gh', 'api'])
        response = original_api(path, method, data)
        if method == 'POST' and '/statuses/' in path:
            fake.statuses.append({**data, 'id': len(fake.statuses) + 1})
        return response
    monkeypatch.setattr(flow, 'api', api)
    with pytest.raises(subprocess.CalledProcessError):
        flow.report(200)
    assert 'ready' not in fake.labels
    flow.report(200)
    assert 'ready' in fake.labels


def test_terminal_result_from_another_comment_cannot_be_replayed(setup, monkeypatch):
    fake = setup(state='success')
    fake.statuses[-1]['target_url'] = 'https://github.com/comment/other'
    monkeypatch.setenv('COMMENT_BODY', f'TAPID_GPU_RESULT pass {HEAD}')
    with pytest.raises(ValueError):
        flow.report(200)
    assert not fake.writes
