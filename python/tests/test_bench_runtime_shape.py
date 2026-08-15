from __future__ import annotations

import inspect
import ctypes

from tapid.bench.case import Case
from tapid.bench import runner
from tapid.bench.session import Session
from tapid.bench.session import _as_storage_ptr
from tapid.bench.abi import DTYPE_BF16


def test_session_submit_requires_both_runtime_dimensions():
    parameters = inspect.signature(Session.submit).parameters

    assert parameters["n_rows"].default is inspect.Parameter.empty
    assert parameters["n_cols"].default is inspect.Parameter.empty


def test_case_has_no_legacy_submit_shape_override():
    assert "n_rows_submit" not in Case.__dataclass_fields__


def test_uint16_numpy_storage_requires_explicit_bf16():
    import numpy as np

    words = np.array([0x3F80, 0x4000], dtype=np.uint16)
    _ptr, count, dtype = _as_storage_ptr(words, DTYPE_BF16)

    assert count == 2
    assert dtype == DTYPE_BF16


def test_session_fetch_returns_runtime_shape_metadata():
    class FakeLib:
        def tapid_fetch(self, _handle, _request_id, _timeout_ms,
                        out, cap, out_rows, out_cols):
            assert cap == 6
            for i in range(6):
                out[i] = float(i)
            ctypes.cast(out_rows, ctypes.POINTER(ctypes.c_uint32))[0] = 2
            ctypes.cast(out_cols, ctypes.POINTER(ctypes.c_uint32))[0] = 3
            return 6

        def tapid_last_error(self):
            return b""

    session = Session.__new__(Session)
    session._handle = object()
    session._lib = FakeLib()
    session.abi = None

    payload, rows, cols = session.fetch(9, 6)

    assert payload == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    assert (rows, cols) == (2, 3)


def test_runner_submits_only_the_active_rectangle(monkeypatch):
    class FakePipeline:
        def __init__(self, _nodes, _abi, _dtype):
            pass

        def payload(self):
            return object()

    class FakeSession:
        def __init__(self):
            self.submitted = None

        def set_program(self, _payload):
            pass

        def submit(self, request_id, data, n_rows, n_cols, expert_hint=0,
                   dtype=None):
            self.submitted = (request_id, list(data), n_rows, n_cols,
                              expert_hint, dtype)

        def fetch(self, _request_id, n_expect, timeout_ms=120000):
            assert n_expect == 6
            return [float(i) for i in range(6)], 2, 3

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
    assert session.submitted[1:] == ([0, 1, 2, 3, 4, 5], 2, 3, 7, 0)


def test_runner_rejects_result_metadata_with_the_same_element_count(monkeypatch):
    class FakePipeline:
        def __init__(self, _nodes, _abi, _dtype):
            pass

        def payload(self):
            return object()

    class FakeSession:
        def set_program(self, _payload):
            pass

        def submit(self, *_args, **_kwargs):
            pass

        def fetch(self, _request_id, _n_expect, timeout_ms=120000):
            return [0.0] * 6, 1, 6

    monkeypatch.setattr(runner, "Pipeline", FakePipeline)
    case = Case(
        name="shape-mismatch",
        blurb="metadata matters",
        nodes=[],
        rows=2,
        cols=3,
        make_input=lambda _case: [0.0] * 6,
        expect=lambda _case, submitted: submitted,
    )

    ok, detail = runner.run_case(FakeSession(), case, abi={})

    assert not ok
    assert "result shape 1x6" in detail
    assert "expected 2x3" in detail
