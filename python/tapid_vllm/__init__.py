"""tapid_vllm -- the vLLM door into TAPID's existing host-side instructions.

This package is glue and nothing else. It knows no model: the model-specific
half of the contract (checkpoint conversion, program assembly, skeleton tensor
names) lives in the model's own assembly package, e.g.
``models/model_assembly/qwen3_6_27b_dense/vllm_adapter.py``.

Everything here calls only the flat C ABI pyshim already exposes
(``tapid_open / bind_weights_from_host_v2 / launch / set_program /
submit_v2 / fetch``), by subclassing ``tapid.bench.session.Session``. TAPID's
kernel and core files are never touched, so anything in this package keeps
working as TAPID evolves, as long as the pyshim ABI (pinned by
``tapid_abi_sizes``) holds.

Session order (same contract bench uses):

    session = TapidVllmSession([gpu])
    session.bind_weights_from_host(0, weights, timeout_ms=...)   # HOST tensors
    session.launch()          # persistent kernel goes resident
    time.sleep(0.3)           # let the resident CTAs come up
    session.set_program(payload, timeout_ms=...)
    session.submit(req_id, host_hidden, rows, hidden_size, dtype=DTYPE_F32)
    host_out, rows, cols = session.fetch_array(req_id, rows * hidden_size)

Weights are bound while nothing is in flight (before launch) -- the boring
path the bench runner uses, and the only window Bind* guarantees.
"""

from __future__ import annotations

import ctypes

import numpy as np
import torch

from tapid.bench.abi import Abi, DTYPE_BF16, DTYPE_F32, TapidError
from tapid.bench.session import DenseWeight, Session

__all__ = [
    "Abi",
    "DTYPE_BF16",
    "DTYPE_F32",
    "DenseWeight",
    "TapidError",
    "TapidVllmSession",
    "stage_host_f32",
]


def stage_host_f32(hidden):
    """Stage a torch hidden-state matrix as a contiguous CPU float32 tensor.

    The engine's persistent kernel consumes activations through
    ``tapid_submit_v2``, which takes HOST storage. This moves one [rows, cols]
    matrix to host float32; zero-copy when it already is one. The cast/copy
    kernels involved must have been launched (warmed) before TAPID's
    persistent kernel goes resident -- that is the engine's job, not ours.
    """
    tensor = hidden.detach()
    if tensor.is_cuda:
        tensor = tensor.to("cpu", dtype=torch.float32)
    elif tensor.dtype != torch.float32:
        tensor = tensor.to(torch.float32)
    return tensor.contiguous()


class TapidVllmSession(Session):
    """bench.Session plus the two conveniences an engine needs.

    * ``submit_hidden`` takes the engine's torch tensor on any device and
      stages it to host float32 (one D2H copy).
    * ``fetch_array`` returns a numpy view of the result instead of a python
      list of floats -- materializing a 2048x5120 rectangle as a list costs
      minutes; the view is free. The view aliases the fetch buffer, which is
      freshly allocated per call and never reused, so the engine may hold it
      until the next fetch or copy out of it.
    """

    def submit_hidden(self, request_id: int, hidden, n_cols: int,
                      timeout_hint_ms: int | None = None) -> int:
        """Submit one [rows, hidden] activation rectangle. Returns the row count.

        ``timeout_hint_ms`` is accepted (and ignored) so call sites can carry a
        timeout next to the data they submit; tapid_submit_v2 itself only
        queues -- the wait happens in fetch.
        """
        del timeout_hint_ms
        staged = stage_host_f32(hidden)
        if staged.dim() != 2 or staged.shape[1] != n_cols:
            raise TapidError(
                f"submit_hidden needs [rows, {n_cols}], got "
                f"{tuple(staged.shape)}"
            )
        self.submit(request_id, staged, staged.shape[0], n_cols,
                    dtype=DTYPE_F32)
        return int(staged.shape[0])

    def fetch_array(self, request_id: int, n_expect: int,
                    timeout_ms: int = 300000) -> tuple[np.ndarray, int, int]:
        """Block for one terminal result; return (flat f32 view, rows, cols)."""
        self._require_open()
        out = (ctypes.c_float * n_expect)()
        out_rows = ctypes.c_uint32()
        out_cols = ctypes.c_uint32()
        got = self._lib.tapid_fetch(
            self._handle, request_id, timeout_ms, out, n_expect,
            ctypes.byref(out_rows), ctypes.byref(out_cols),
        )
        if got < 0:
            raise TapidError(self.abi.last_error())
        if got > n_expect:
            raise TapidError(
                f"result holds {got} elements but only {n_expect} were "
                f"requested; the fetch is one-shot, so the entry is now gone"
            )
        # Writable view over the fetch buffer; `out` stays alive through the
        # array's base reference.
        arr = np.ctypeslib.as_array(out)[:int(got)]
        return arr, int(out_rows.value), int(out_cols.value)

    def debug_dump(self, logical_id: int = 0) -> None:
        """Print one device's live scheduling state (the pyshim hang snapshot).

        Present only in TAPID_TEST_PIPELINE_TRACE builds, which tapid-pyshim
        always is; a silent no-op elsewhere. Call twice a few seconds apart —
        what did not move between the two dumps is the stall.
        """
        self._require_open()
        fn = getattr(self._lib, "tapid_debug_dump", None)
        if fn is None:
            return
        fn(self._handle, ctypes.c_int(logical_id))
