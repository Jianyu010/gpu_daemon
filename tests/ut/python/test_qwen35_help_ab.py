import importlib.util
import itertools
from pathlib import Path

import pytest

PATH = Path(__file__).resolve().parents[3] / "python" / "tapid" / "bench" / "qwen35" / "qwen35_122b_help_ab.py"
SPEC = importlib.util.spec_from_file_location("qwen35_help_ab_under_test", PATH)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class FakeSession:
    def __init__(self, *, corrupt=None, bad_shape=False):
        self.submitted = []
        self.fetched = []
        self.corrupt, self.bad_shape = corrupt, bad_shape

    def submit(self, request, hidden, rows, width, **kwargs):
        assert not self.fetched  # The whole bounded batch must be submitted first.
        self.submitted.append(request)

    def fetch(self, request, count, **kwargs):
        assert len(self.submitted) == 2
        self.fetched.append(request)
        return ([99] if request == self.corrupt else [42], 1, 2 if self.bad_shape else 1)


def batch(session):
    ids = itertools.count(1)
    return MODULE.measured_batch(session, [1], tokens=1, width=1, quota=2, dtype=0,
        next_request=lambda: next(ids), verify_output=lambda values: values == [42], timeout_ms=987)


def test_quota_is_real_outstanding_requests_and_both_results_are_gated():
    session = FakeSession()
    result = batch(session)
    assert session.submitted == session.fetched == [1, 2]
    assert len(result["request_latency_ms"]) == 2
    assert result["numerical_passed"] is True
    assert result["prefill_tokens_per_second"] == pytest.approx(2 / result["wall_seconds"])
    assert batch(FakeSession(corrupt=2))["numerical_passed"] is False


def test_wrong_terminal_shape_is_a_failure():
    with pytest.raises(ValueError, match="terminal shape"):
        batch(FakeSession(bad_shape=True))


def test_failed_fetch_keeps_the_original_error_and_records_pending_ids():
    class FailingSession(FakeSession):
        def fetch(self, request, count, **kwargs):
            if request == 2:
                raise TimeoutError("original fetch timeout")
            return super().fetch(request, count, **kwargs)
    captured = []
    ids = itertools.count(1)
    with pytest.raises(TimeoutError,match="original fetch timeout"):
        MODULE.measured_batch(FailingSession(), [1], tokens=1, width=1, quota=2, dtype=0,
            next_request=lambda:next(ids),verify_output=lambda values:True,timeout_ms=987,
            on_failure=lambda request,pending:captured.append((request,pending)))
    assert captured == [(2,[1,2])]
    ids = itertools.count(1)
    def broken_snapshot(*args):
        raise OSError("snapshot could not be saved")
    with pytest.raises(TimeoutError,match="original fetch timeout"):
        MODULE.measured_batch(FailingSession(), [1], tokens=1, width=1, quota=2, dtype=0,
            next_request=lambda:next(ids),verify_output=lambda values:True,timeout_ms=987,
            on_failure=broken_snapshot)
