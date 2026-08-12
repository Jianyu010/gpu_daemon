"""Session — one HostScheduler, driven from python.

Thin over the shim. It adds three things the C boundary cannot:

  * exceptions instead of status codes,
  * a reference to every bound weight tensor, so python cannot free an
    allocation the engine is still reading (BindExpertPool BORROWS -- see
    include/synthetic_expert_pool.cuh),
  * name -> BlockClass resolution, so a case never hardcodes a node kind id.
"""

from __future__ import annotations

import ctypes
from typing import Iterable, Sequence

from .abi import Abi, TapidError, DTYPE_F32


def _as_float_ptr(data) -> "tuple[ctypes.POINTER(ctypes.c_float), int]":
    """Get (c_float*, count) from a numpy array, a torch CPU tensor, or a list.

    Zero-copy for a contiguous float32 numpy array; everything else is copied
    once. Refusing non-float32 rather than silently casting: a case that hands
    over float64 has a bug the oracle would otherwise absorb.
    """
    if hasattr(data, "numpy") and hasattr(data, "is_cuda"):        # torch tensor
        if data.is_cuda:
            raise TapidError("submit takes HOST data; move the tensor to CPU first")
        data = data.detach().cpu().numpy()
    if hasattr(data, "dtype") and hasattr(data, "ctypes"):         # numpy ndarray
        if data.dtype.name != "float32":
            raise TapidError(f"submit needs float32, got {data.dtype.name}")
        if not data.flags["C_CONTIGUOUS"]:
            raise TapidError("submit needs a C-contiguous array")
        flat = data.reshape(-1)
        return flat.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), flat.size
    seq = list(data)
    buf = (ctypes.c_float * len(seq))(*seq)
    return ctypes.cast(buf, ctypes.POINTER(ctypes.c_float)), len(seq)


def _u32_array(values: Sequence[int]):
    return (ctypes.c_uint32 * len(values))(*values)


class Session:
    """Open -> (bind weights) -> launch -> set_program -> submit -> fetch.

    Ordering note: BindExpertPool's safe window is "no work in flight", which
    includes before LaunchAll. Binding before launch is therefore the boring
    path and is what the runner does.
    """

    def __init__(self, gpu_ids: Sequence[int], synthetic_experts: bool = False,
                 abi: Abi | None = None):
        self.abi = abi or Abi()
        self._lib = self.abi.lib
        self._handle = None
        self._launched = False
        # BindExpertPool borrows; holding the tensors here is what stops torch
        # from freeing weight memory the daemons still dereference.
        self._bound_keepalive: list = []

        ids = (ctypes.c_int * len(gpu_ids))(*gpu_ids)
        h = self._lib.tapid_open(ids, len(gpu_ids), 1 if synthetic_experts else 0)
        if not h:
            raise TapidError(self.abi.last_error())
        self._handle = ctypes.c_void_p(h)
        self.gpu_ids = list(gpu_ids)

    # ---- lifecycle ----

    def __enter__(self) -> "Session":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def close(self) -> None:
        if self._handle is not None:
            self._lib.tapid_close(self._handle)
            self._handle = None
            self._launched = False
        self._bound_keepalive.clear()

    def _check(self, rc: int) -> None:
        if rc != 0:
            raise TapidError(self.abi.last_error())

    def _require_open(self) -> None:
        if self._handle is None:
            raise TapidError("session is closed")

    def launch(self) -> "Session":
        self._require_open()
        self._check(self._lib.tapid_launch(self._handle))
        self._launched = True
        return self

    @property
    def active_device_count(self) -> int:
        self._require_open()
        return self._lib.tapid_active_device_count(self._handle)

    # ---- weights ----

    def bind_expert_pool(self, logical_id: int, base, ids: Sequence[int],
                         offsets_elems: Sequence[int], dtype: int = DTYPE_F32,
                         timeout_ms: int = 5000) -> "Session":
        """Bind a weight pool THIS PROCESS owns onto one logical device.

        `base` is a device pointer: pass a torch CUDA tensor (its data_ptr is
        taken and the tensor is kept alive), or a raw int address.

        offsets_elems are ELEMENTS, not bytes -- the unit ExpertMapLocal uses.
        Passing bytes here yields addresses 4x too far out with no error.
        """
        self._require_open()
        if len(ids) != len(offsets_elems):
            raise TapidError(
                f"ids and offsets_elems must be the same length "
                f"({len(ids)} vs {len(offsets_elems)})"
            )
        if hasattr(base, "data_ptr"):                    # torch tensor
            if hasattr(base, "is_cuda") and not base.is_cuda:
                raise TapidError("bind_expert_pool needs a CUDA tensor; this one is on CPU")
            self._bound_keepalive.append(base)
            addr = base.data_ptr()
        else:
            addr = int(base)
        self._check(self._lib.tapid_bind_expert_pool(
            self._handle, logical_id, ctypes.c_void_p(addr),
            _u32_array(ids), _u32_array(offsets_elems), len(ids),
            dtype, timeout_ms))
        return self

    @property
    def expert_pool_bound(self) -> bool:
        self._require_open()
        return self._lib.tapid_expert_pool_bound(self._handle) == 1

    # ---- program ----

    def set_program(self, payload, timeout_ms: int = 10000) -> "Session":
        self._require_open()
        self._check(self._lib.tapid_set_program(
            self._handle, ctypes.byref(payload), ctypes.sizeof(payload), timeout_ms))
        return self

    # ---- data ----

    def submit(self, request_id: int, data, expert_hint: int = 0,
               n_rows: int = 0) -> None:
        self._require_open()
        ptr, n = _as_float_ptr(data)
        self._check(self._lib.tapid_submit(
            self._handle, request_id, ptr, n, expert_hint, n_rows))

    def fetch(self, request_id: int, timeout_ms: int = 120000,
              n_expect: int | None = None):
        """Block for the terminal result. Returns a list of floats.

        n_expect defaults to the full terminal block (N_TOKEN_BUFFER *
        EXPERT_DIM_0), the shape sop_gate_test also fetches.
        """
        from .abi import EXPERT_DIM_0, N_TOKEN_BUFFER

        self._require_open()
        if n_expect is None:
            n_expect = self.abi[N_TOKEN_BUFFER] * self.abi[EXPERT_DIM_0]
        out = (ctypes.c_float * n_expect)()
        got = self._lib.tapid_fetch(self._handle, request_id, timeout_ms,
                                    out, n_expect)
        if got < 0:
            raise TapidError(self.abi.last_error())
        if got > n_expect:
            raise TapidError(
                f"result holds {got} elements but only {n_expect} were requested; "
                f"the fetch is one-shot, so the entry is now gone — size from "
                f"abi[N_TOKEN_BUFFER] * abi[EXPERT_DIM_0] up front"
            )
        return list(out[:got])

    # ---- introspection ----

    def registry(self) -> "list[tuple[str, int, str]]":
        return self.abi.registry()

    def node_kind(self, name: str) -> int:
        """BlockClass id for a REGISTER_SOP name. Raises with the full list."""
        sops = {n: i for plane, i, n in self.abi.registry() if plane == "Sop"}
        if name not in sops:
            raise TapidError(
                f"no SOP named {name!r} in this binary. Registered: "
                f"{', '.join(sorted(sops)) or '(none)'}"
            )
        return sops[name]
