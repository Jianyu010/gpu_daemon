from __future__ import annotations

import inspect

from tapid.bench.case import Case
from tapid.bench import runner
from tapid.bench.session import Session


def test_session_submit_requires_both_runtime_dimensions():
    parameters = inspect.signature(Session.submit).parameters

    assert parameters["n_rows"].default is inspect.Parameter.empty
    assert parameters["n_cols"].default is inspect.Parameter.empty


def test_case_has_no_legacy_submit_shape_override():
    assert "n_rows_submit" not in Case.__dataclass_fields__


def test_runner_submits_only_the_active_rectangle(monkeypatch):
    class FakePipeline:
        def __init__(self, _nodes, _abi):
            pass

        def payload(self):
            return object()

    class FakeSession:
        def __init__(self):
            self.submitted = None

        def set_program(self, _payload):
            pass

        def submit(self, request_id, data, n_rows, n_cols, expert_hint=0):
            self.submitted = (request_id, list(data), n_rows, n_cols, expert_hint)

        def fetch(self, _request_id, n_expect, timeout_ms=120000):
            assert n_expect == 6
            return [float(i) for i in range(6)]

    monkeypatch.setattr(runner, "Pipeline", FakePipeline)
    case = Case(
        name="active",
        blurb="runtime rectangle",
        nodes=[],
        rows=2,
        cols=3,
        expert_hint=7,
        make_input=lambda _case: range(6),
        expect=lambda _case, submitted: submitted,
    )
    session = FakeSession()

    ok, _detail = runner.run_case(session, case, abi={})

    assert ok
    assert session.submitted[1:] == ([0, 1, 2, 3, 4, 5], 2, 3, 7)
