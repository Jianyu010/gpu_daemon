"""Session — one HostScheduler, driven from python.

Thin over the shim. It adds three things the C boundary cannot:

  * exceptions instead of status codes,
  * a reference to every bound weight tensor, so python cannot free an
    allocation the engine is still reading (BindExpertPool BORROWS -- see
    include/core/host_side/synthetic_expert_pool.cuh),
  * name -> BlockClass resolution, so a case never hardcodes a node kind id.
"""

from __future__ import annotations

import ctypes
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Iterable, Sequence

from .abi import (
    Abi,
    DenseWeightSpecV2,
    TapidError,
    DTYPE_F32,
    DTYPE_BF16,
    N_WORK_SLABS,
    N_RECV_RING_DEPTH,
    TokenIdMirror,
    KV_KIND_PAGED_APPEND,
    KV_KIND_FIXED_STATE,
)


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


def _as_storage_ptr(data, explicit_dtype=None):
    """Return (void*, count, dtype), preserving F32/BF16 host storage."""
    if hasattr(data, "is_cuda"):
        if data.is_cuda:
            raise TapidError("submit takes HOST data; move the tensor to CPU first")
        inferred = {"torch.float32": DTYPE_F32,
                    "torch.bfloat16": DTYPE_BF16}.get(str(data.dtype))
        if inferred is None or not data.is_contiguous():
            raise TapidError("submit tensor must be contiguous float32 or bfloat16")
        if explicit_dtype is not None and explicit_dtype != inferred:
            raise TapidError("submit dtype disagrees with tensor storage")
        return ctypes.c_void_p(int(data.data_ptr())), int(data.numel()), inferred
    if hasattr(data, "dtype") and hasattr(data, "ctypes"):
        inferred = {"float32": DTYPE_F32, "bfloat16": DTYPE_BF16}.get(data.dtype.name)
        # NumPy has no portable native bfloat16 dtype. A contiguous uint16
        # array is accepted only when the caller explicitly identifies those
        # words as BF16 storage; it is never inferred from arbitrary uint16s.
        if data.dtype.name == "uint16" and explicit_dtype == DTYPE_BF16:
            inferred = DTYPE_BF16
        if inferred is None or not data.flags["C_CONTIGUOUS"]:
            raise TapidError(
                "submit array must be contiguous float32, native bfloat16, or "
                "explicit BF16 uint16 storage"
            )
        if explicit_dtype is not None and explicit_dtype != inferred:
            raise TapidError("submit dtype disagrees with array storage")
        return ctypes.c_void_p(int(data.ctypes.data)), int(data.size), inferred
    if explicit_dtype not in (None, DTYPE_F32):
        raise TapidError("a Python sequence has no BF16 storage; pass a torch BF16 tensor")
    seq = list(data)
    buf = (ctypes.c_float * len(seq))(*seq)
    return ctypes.cast(buf, ctypes.c_void_p), len(seq), DTYPE_F32


def _u32_array(values: Sequence[int]):
    return (ctypes.c_uint32 * len(values))(*values)


@dataclass(frozen=True)
class DenseWeight:
    """One contiguous host tensor to bind into a DenseWeight table.

    dtype defaults to inference from the tensor. Set it explicitly only to make
    a model manifest's policy visible; an explicit value must still match the
    tensor storage.
    """

    layer_idx: int
    role: int
    data: object
    shard_id: int = 0
    dtype: int | None = None


@dataclass(frozen=True)
class Deployment:
    """Load-time deployment declaration (issue #187 §6.5).

    Mirrors `tapid::ps::ParallelPlan` (16 bytes) plus the loader-owned
    `expert_placement` hint that is NOT part of the plan ABI. All fields default
    to the single-card plan, so `Deployment()` == `None` == today's behavior.

    Masks are logical-device bitmasks (MAX_DEVICES <= 8). `tp_degree`/`pp_stages`
    are 1 = off; `inflight_quota` 0 = unlimited (legacy).
    """

    tp_degree: int = 1
    tp_group: int = 0
    ep_group: int = 0
    mixer_group: int = 0
    pp_stages: int = 1
    pp_group: int = 0
    pp_split: tuple = (0, 0, 0)
    inflight_quota: int = 0
    residual_owner: int = 0
    flags: int = 0
    expert_placement: object = None

    def plan_bytes(self) -> bytes:
        """Pack the ParallelPlan ABI fields into exactly 16 bytes."""
        from .abi import ParallelPlan

        p = ParallelPlan()
        p.tp_degree = self.tp_degree
        p.tp_group = self.tp_group
        p.ep_group = self.ep_group
        p.mixer_group = self.mixer_group
        p.pp_stages = self.pp_stages
        p.pp_group = self.pp_group
        for i, v in enumerate(self.pp_split[:3]):
            p.pp_split[i] = v
        p.inflight_quota = self.inflight_quota
        p.residual_owner = self.residual_owner
        p.flags = self.flags
        return bytes(p)


def _interval_dict(start, end, func_name: str) -> dict:
    """One paired worker-interval record (job or CleanupTail) for the load graph.

    Field map is TraceEvent::WorkerStart in include/core/shared/buffer_types.cuh:
    source_pool = worker id, node_kind = WorkerOp id, layer_idx = stage_idx,
    pc = job_id, source_dblock = list idx, batch_id = scoreboard idx.
    """
    start_ns = int(start.clock_ns)
    end_ns = int(end.clock_ns)
    return {
        "worker": int(start.source_pool),
        "func_id": int(start.node_kind),
        "func_name": func_name,
        "stage": int(start.layer_idx),
        "job_id": int(start.pc),
        "list_idx": int(start.source_dblock),
        "sb_idx": int(start.batch_id),
        "start_ns": start_ns,
        "end_ns": end_ns,
        "ns": end_ns - start_ns,
    }


class Session:
    """Open -> (bind weights) -> launch -> set_program -> submit -> fetch.
    Ordering note: BindExpertPool's safe window is "no work in flight", which
    includes before LaunchAll. Binding before launch is therefore the boring
    path and is what the runner does.
    """

    def __init__(self, gpu_ids: Sequence[int], synthetic_experts: bool = False,
                 abi: Abi | None = None, work_slabs: int | None = None,
                 recv_ring_depth: int | None = None):
        self.abi = abi or Abi()
        self._lib = self.abi.lib
        self._handle = None
        self._launched = False
        # BindExpertPool borrows; holding the tensors here is what stops torch
        # from freeing weight memory the daemons still dereference.
        self._bound_keepalive: list = []

        # Issue #187 launch-time pools: None -> today's compile-time defaults
        # (read back from the ABI so the C++ side stays the single source of truth).
        if work_slabs is None:
            work_slabs = self.abi[N_WORK_SLABS]
        if recv_ring_depth is None:
            recv_ring_depth = self.abi[N_RECV_RING_DEPTH]

        ids = (ctypes.c_int * len(gpu_ids))(*gpu_ids)
        h = self._lib.tapid_open_with_pools(
            ids, len(gpu_ids), 1 if synthetic_experts else 0,
            work_slabs, recv_ring_depth)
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

    def bind_weights_from_host(self, logical_id: int,
                               weights: Sequence[DenseWeight],
                               timeout_ms: int = 10000) -> "Session":
        """Bind a complete DenseWeight bundle from contiguous F32/BF16 host arrays."""
        self._require_open()
        if not weights:
            raise TapidError("bind_weights_from_host needs at least one tensor")

        specs = (DenseWeightSpecV2 * len(weights))()
        for i, weight in enumerate(weights):
            data = weight.data
            if hasattr(data, "is_cuda"):
                if data.is_cuda:
                    raise TapidError("DenseWeight upload takes a CPU tensor")
                torch_dtype = str(data.dtype)
                dtype = {"torch.float32": DTYPE_F32,
                         "torch.bfloat16": DTYPE_BF16}.get(torch_dtype)
                if dtype is None or not data.is_contiguous():
                    raise TapidError(
                        "DenseWeight torch tensor must be contiguous float32 or bfloat16"
                    )
                shape = tuple(int(d) for d in data.shape)
                addr = int(data.data_ptr())
                nbytes = int(data.numel()) * int(data.element_size())
            elif hasattr(data, "dtype") and hasattr(data, "ctypes"):
                dtype_name = data.dtype.name
                dtype = {"float32": DTYPE_F32, "bfloat16": DTYPE_BF16}.get(dtype_name)
                if dtype is None or not data.flags["C_CONTIGUOUS"]:
                    raise TapidError(
                        "DenseWeight numpy array must be contiguous float32 or bfloat16"
                    )
                shape = tuple(int(d) for d in data.shape)
                addr = int(data.ctypes.data)
                nbytes = int(data.size) * int(data.dtype.itemsize)
            else:
                raise TapidError("DenseWeight data must be a numpy array or CPU torch tensor")
            if not 1 <= len(shape) <= 4 or any(d <= 0 for d in shape):
                raise TapidError(f"DenseWeight shape must have 1..4 non-empty dims, got {shape}")
            if not 0 <= weight.layer_idx <= 0xFFFF:
                raise TapidError(f"DenseWeight layer_idx out of range: {weight.layer_idx}")
            if not 0 <= weight.role <= 0xFFFF:
                raise TapidError(f"DenseWeight role out of range: {weight.role}")
            if not 0 <= weight.shard_id <= 0xFFFF:
                raise TapidError(f"DenseWeight shard_id out of range: {weight.shard_id}")
            if weight.dtype is not None and weight.dtype != dtype:
                raise TapidError(
                    f"DenseWeight dtype {weight.dtype} disagrees with tensor storage {dtype}"
                )
            spec = specs[i]
            spec.layer_idx = weight.layer_idx
            spec.role = weight.role
            spec.shard_id = weight.shard_id
            spec.rank = len(shape)
            for d, extent in enumerate(shape):
                spec.dims[d] = extent
            spec.data = ctypes.c_void_p(addr)
            spec.nbytes = nbytes
            spec.dtype = dtype
            spec.reserved0 = 0
            spec.reserved1 = 0
        self._check(self._lib.tapid_bind_weights_from_host_v2(
            self._handle, logical_id, specs, len(weights), timeout_ms))
        return self

    # ---- program ----

    def set_program(self, payload, timeout_ms: int = 10000) -> "Session":
        self._require_open()
        self._check(self._lib.tapid_set_program(
            self._handle, ctypes.byref(payload), ctypes.sizeof(payload), timeout_ms))
        return self

    def load_program(self, payload, deployment: Deployment | None = None,
                     timeout_ms: int = 10000) -> "Session":
        """Install a program AND its load-time plan (issue #187).

        `deployment=None` (or Deployment()) is the single-card default and is
        byte-identical to set_program's behaviour.
        """
        self._require_open()
        if not hasattr(self._lib, "tapid_load_program"):
            raise TapidError("this libtapid_py.so predates tapid_load_program; rebuild the shim")
        plan = (deployment or Deployment()).plan_bytes()
        buf = ctypes.create_string_buffer(plan, len(plan))
        self._check(self._lib.tapid_load_program(
            self._handle, ctypes.byref(payload), ctypes.sizeof(payload),
            buf, timeout_ms))
        return self

    def load_model(self, pipeline, loader, deployment: Deployment | None = None,
                   timeout_ms: int = 10000) -> "Session":
        """Load a model end-to-end: shard+load weights, bind, install program+plan.

        `loader(deployment)` returns either a legacy single-device weight sequence
        or `{logical_device_id: weight_sequence}` for a multi-device deployment.
        The pipeline is a
        `Pipeline` (or payload); its terminal/marks flow through load_program.
        """
        self._require_open()
        deployment = deployment or Deployment()
        weights = loader(deployment)
        if isinstance(weights, Mapping):
            for logical_id, bundle in sorted(weights.items()):
                if bundle:
                    self.bind_weights_from_host(logical_id, bundle,
                                                timeout_ms=timeout_ms)
        elif weights:
            self.bind_weights_from_host(0, weights, timeout_ms=timeout_ms)
        payload = pipeline.payload() if hasattr(pipeline, "payload") else pipeline
        self.load_program(payload, deployment, timeout_ms=timeout_ms)
        return self

    # ---- data ----

    def submit(self, request_id: int, data, n_rows: int, n_cols: int,
               expert_hint: int = 0, dtype: int | None = None) -> None:
        self._require_open()
        ptr, n, storage_dtype = _as_storage_ptr(data, dtype)
        self._check(self._lib.tapid_submit_v2(
            self._handle, request_id, ptr, n, storage_dtype,
            n_rows, n_cols, expert_hint))

    def fetch(self, request_id: int, n_expect: int, timeout_ms: int = 120000):
        """Block for exactly one active terminal result rectangle."""
        self._require_open()
        out = (ctypes.c_float * n_expect)()
        out_rows = ctypes.c_uint32()
        out_cols = ctypes.c_uint32()
        got = self._lib.tapid_fetch(self._handle, request_id, timeout_ms,
                                    out, n_expect,
                                    ctypes.byref(out_rows), ctypes.byref(out_cols))
        if got < 0:
            raise TapidError(self.abi.last_error())
        if got > n_expect:
            raise TapidError(
                f"result holds {got} elements but only {n_expect} were requested; "
                f"the fetch is one-shot, so the entry is now gone — size from "
                f"abi[N_TOKEN_BUFFER] * abi[EXPERT_DIM_0] up front"
            )
        return list(out[:got]), out_rows.value, out_cols.value

    # ---- issue #190 decode: drain-fetch + kv cache / decode-loop doors ----

    def fetch_with_token_ids(self, request_id: int, n_expect: int,
                             timeout_ms: int = 120000,
                             token_cap: int | None = None):
        """Drain EVERY queued result for request_id in one call.

        Returns (payload_list, rows, cols, token_mirrors). Payload rows from
        multiple queued entries are concatenated (cols come from the first
        entry); token_mirrors carries one TokenIdMirror per payload row (16 B
        each: seq_id / pos / seq_rows), truncated to token_cap if given.
        Differs from fetch(), which pops exactly one entry.
        """
        self._require_open()
        if not hasattr(self._lib, "tapid_fetch_with_token_ids"):
            raise TapidError(
                "this libtapid_py.so predates tapid_fetch_with_token_ids; "
                "rebuild the shim (make tapid-pyshim)"
            )
        out = (ctypes.c_float * max(n_expect, 1))()
        out_rows = ctypes.c_uint32()
        out_cols = ctypes.c_uint32()
        if token_cap is None:
            # One sidecar per row is always enough; over-allocate by 64.
            token_cap = n_expect + 64
        tokens = (TokenIdMirror * max(token_cap, 1))()
        got = self._lib.tapid_fetch_with_token_ids(
            self._handle, request_id, timeout_ms,
            out, n_expect,
            ctypes.byref(out_rows), ctypes.byref(out_cols),
            tokens, token_cap)
        if got < 0:
            raise TapidError(self.abi.last_error())
        if got > n_expect:
            # The shim drains the whole queue and returns the FULL payload
            # size even when it copied only the first n_expect elements;
            # the remainder is consumed and unrecoverable. rows/cols still
            # describe the complete entry, so a silent return would hand
            # back a truncated payload under the entry's real shape.
            raise TapidError(
                f"fetch_all: queued payload holds {got} elements but the "
                f"caller buffer only {n_expect}; the drained remainder "
                f"cannot be recovered — call again with a larger n_expect"
            )
        rows, cols = out_rows.value, out_cols.value
        n_tokens = min(rows, token_cap) if rows else 0
        return (list(out[:got]), rows, cols,
                [tokens[i] for i in range(n_tokens)])

    def kv_configure(self, max_slots: int, max_len: int,
                     layer_kinds: Sequence[int], *,
                     paged_stride_elems: int, fixed_state_elems: int,
                     eos_id: int, timeout_ms: int = 10000) -> None:
        """Arm the kv_cache_mgr + device-side decode loop on every active device.

        layer_kinds[i] is KV_KIND_PAGED_APPEND (0) or KV_KIND_FIXED_STATE (1) for
        model layer i. (Review 1.3: the decode feed supplies token ids only — the
        model's entry Embed SOP resolves the vocabulary binding itself, so the
        old embed_layer/embed_role/hidden keys are gone.)
        """
        self._require_open()
        if not hasattr(self._lib, "tapid_kv_configure"):
            raise TapidError(
                "this libtapid_py.so predates tapid_kv_configure; rebuild the shim"
            )
        n = len(layer_kinds)
        buf = (ctypes.c_uint32 * n)()
        for i, kind in enumerate(layer_kinds):
            buf[i] = int(kind)
        self._check(self._lib.tapid_kv_configure(
            self._handle, int(max_slots), int(max_len), buf, n,
            int(paged_stride_elems), int(fixed_state_elems),
            DTYPE_BF16, DTYPE_F32,
            int(eos_id),
            int(timeout_ms)))

    def kv_alloc(self, slot: int, prompt_len: int, max_new_tokens: int) -> None:
        """Arm one decode slot: zero its regions, arm the loop state.

        remaining = max_new_tokens - 1 (the first generated token comes from
        the prefill step's own head output). Must be called BEFORE the prefill
        for this slot is submitted (alloc-before-submit runner contract).
        """
        self._require_open()
        if not hasattr(self._lib, "tapid_kv_alloc"):
            raise TapidError(
                "this libtapid_py.so predates tapid_kv_alloc; rebuild the shim"
            )
        self._check(self._lib.tapid_kv_alloc(
            self._handle, int(slot), int(prompt_len), int(max_new_tokens)))

    def kv_release(self, slot: int) -> None:
        """Free one decode slot (idempotent). Call once the loop is done."""
        self._require_open()
        if not hasattr(self._lib, "tapid_kv_release"):
            raise TapidError(
                "this libtapid_py.so predates tapid_kv_release; rebuild the shim"
            )
        self._check(self._lib.tapid_kv_release(self._handle, int(slot)))

    def kv_set_pages(self, slot: int, page_ids) -> None:
        """External page-table filler: replace a slot's FA page row.

        The vLLM runner passes KVCacheManager block ids each step so the
        engine owns page-allocation decisions; standalone callers
        (decode_smoke) never call this and keep the built-in allocator.
        Pages new to the slot are zeroed on arrival (vLLM reuses freed
        blocks with stale content).
        """
        self._require_open()
        if not hasattr(self._lib, "tapid_kv_set_pages"):
            raise TapidError(
                "this libtapid_py.so predates tapid_kv_set_pages; "
                "rebuild the shim"
            )
        ids = (ctypes.c_uint32 * len(page_ids))(
            *[int(p) for p in page_ids])
        self._check(self._lib.tapid_kv_set_pages(
            self._handle, int(slot), ids, len(ids)))

    def kv_set_filler(self, filler: bool) -> None:
        """External page-table filler mode (vLLM runner): the built-in page
        allocator stands down — kv_alloc stops popping/zeroing/tracking
        internal pages and kv_set_pages owns each slot's page row end to end.
        Call once after kv_configure, before the first kv_alloc. Standalone
        callers never call this and keep the built-in allocator.
        """
        self._require_open()
        if not hasattr(self._lib, "tapid_kv_set_filler"):
            raise TapidError(
                "this libtapid_py.so predates tapid_kv_set_filler; "
                "rebuild the shim"
            )
        self._check(self._lib.tapid_kv_set_filler(
            self._handle, 1 if filler else 0))

    def kv_audit(self) -> str:
        """Per-device descriptor-table listing (meta only, no content)."""
        self._require_open()
        if not hasattr(self._lib, "tapid_kv_audit"):
            raise TapidError(
                "this libtapid_py.so predates tapid_kv_audit; rebuild the shim"
            )
        need = self._lib.tapid_kv_audit(self._handle, None, 0)
        if need < 0:
            raise TapidError(self.abi.last_error())
        buf = ctypes.create_string_buffer(int(need) + 1)
        self._lib.tapid_kv_audit(self._handle, buf, int(need) + 1)
        return buf.value.decode(errors="replace")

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

    # ---- runtime config ----
    # update_config fans out to every active device best-effort; read_config
    # reads one device's live RuntimeConfig back. An A/B that moves a knob must
    # use both — the setter's aggregate status does not prove per-device state.

    def update_config(self, field: int, value: int, timeout_ms: int = 1000) -> None:
        self._require_open()
        if not hasattr(self._lib, "tapid_update_config"):
            raise TapidError(
                "this libtapid_py.so predates tapid_update_config; rebuild the shim"
            )
        self._check(self._lib.tapid_update_config(
            self._handle, field, value, timeout_ms))

    def read_config(self, field: int, logical_id: int = 0) -> int:
        self._require_open()
        if not hasattr(self._lib, "tapid_read_config"):
            raise TapidError(
                "this libtapid_py.so predates tapid_read_config; rebuild the shim"
            )
        out = ctypes.c_uint32()
        self._check(self._lib.tapid_read_config(
            self._handle, logical_id, field, ctypes.byref(out)))
        return out.value

    def set_config_verified(self, field: int, value: int,
                            timeout_ms: int = 1000) -> None:
        """Set on every device, then prove it landed on every device."""
        self.update_config(field, value, timeout_ms=timeout_ms)
        for logical_id in range(self.active_device_count):
            got = self.read_config(field, logical_id=logical_id)
            if got != value:
                raise TapidError(
                    f"config field {field} reads {got} on device {logical_id} "
                    f"after setting {value}"
                )

    # ---- issue #122 latency probe: device-side trace ring I/O ----
    # The ring is an N_TRACE-entry circular buffer written by the JobIssuer, SBW
    # and worker CTAs on the persistent kernel (N_TRACE lives in
    # include/core/shared/buffer_types.cuh — currently 1<<26). Read
    # non-blockingly; reset before a run to bound the snapshot to that run's
    # events. Records carry a device-global %globaltimer clock_ns so cross-CTA
    # intervals are directly comparable.

    def reset_trace(self, logical_id: int = 0) -> None:
        self._require_open()
        rc = self._lib.tapid_reset_trace(self._handle, logical_id)
        if rc != 0:
            raise TapidError(self.abi.last_error())

    def debug_dump(self, logical_id: int = 0) -> bool:
        """Print a live hang snapshot of one device; False if the library lacks it."""
        self._require_open()
        if not hasattr(self._lib, "tapid_debug_dump"):
            return False
        rc = self._lib.tapid_debug_dump(self._handle, logical_id)
        if rc != 0:
            raise TapidError(self.abi.last_error())
        return True

    # Read cap: must be >= the C++ N_TRACE or the read silently truncates to
    # the newest max_n records — ReadAgentTrace copies min(idx, N_TRACE, max_n)
    # (src/core/host_side/host_scheduler.cu), so a smaller python cap negates
    # any ring enlargement on the device side. The matching-size buffer costs a
    # transient 4 GiB host alloc per read (test-only path).
    TRACE_READ_CAP = 1 << 26

    def read_trace(self, logical_id: int = 0, max_n: int | None = None) -> "list":
        """Snapshot the device trace ring as a list of IssueTraceRecord."""
        from .abi import IssueTraceRecord
        self._require_open()
        cap = self.TRACE_READ_CAP if max_n is None else max(max_n, 1)
        buf = (IssueTraceRecord * cap)()
        got = self._lib.tapid_read_trace(self._handle, logical_id, buf, cap)
        if got < 0:
            raise TapidError(self.abi.last_error())
        return list(buf[:int(got)])

    # ---- worker job intervals (bench visualization) ----
    # PersistentCore (src/core/device_side/worker/workers.cu) emits
    # TraceEvent::WorkerStart when a worker acquires a job and WorkerEnd after
    # the job retires, one pair per job, strictly alternating per worker. The
    # records reuse the IssueTraceRecord layout (see TraceEvent::WorkerStart in
    # include/core/shared/buffer_types.cuh):
    #   source_pool = worker id, node_kind = WorkerOp id, layer_idx = stage_idx,
    #   pc = job_id, source_dblock = list idx, batch_id = scoreboard idx,
    #   clock_ns = device %globaltimer (arbitrary origin).
    #
    # Fallback names for WorkerOp ids absent from the binary's registry — the
    # Tier-1 ops hardcoded in the WorkerDispatch switch.
    FUNC_TYPE_FALLBACK_NAMES = {
        0: "MatrixSum", 1: "ElemMul", 2: "Gemm", 3: "Softmax",
        4: "ReLU", 5: "GELU", 6: "SiLU", 7: "StageTag",
        8: "GateUpSwiGLU", 9: "Down",
    }

    def read_worker_intervals(self, logical_id: int = 0,
                              max_n: int | None = None) -> "list[dict]":
        """Decode worker job intervals from the device trace ring.

        Pairs WorkerStart/WorkerEnd per worker into intervals carrying the op
        that worker ran. The interval is the job's full residence in the worker
        (acquire -> body -> retire bookkeeping), so bar gaps on the load graph
        are true idle. CleanupTail gets its own pair (WorkerCleanupStart/End,
        named "CleanupTail") because it is real busy time attributable to the
        batch, not to the last job's op. Timestamps are %globaltimer ns;
        callers subtract a baseline (e.g. min start_ns) for a relative axis.
        """
        self._require_open()
        records = self.read_trace(logical_id, max_n=max_n)
        op_names = {
            rid: name for plane, rid, name in self.abi.registry()
            if plane == "WorkerOp"
        }

        def op_name(func_id: int) -> str:
            return op_names.get(
                func_id, self.FUNC_TYPE_FALLBACK_NAMES.get(func_id, f"func_{func_id}")
            )

        pending: dict[int, list] = {}   # worker id -> pending WorkerStart records (FIFO)
        pending_cleanup: dict[int, list] = {}  # same, for WorkerCleanupStart
        intervals = []
        for rec in records:
            ev = int(rec.event)
            if ev == 17:  # WorkerStart
                pending.setdefault(int(rec.source_pool), []).append(rec)
            elif ev == 18:  # WorkerEnd
                pend = pending.get(int(rec.source_pool))
                if not pend:
                    continue  # start slot lost to ring wrap; drop the orphan end
                start = pend.pop(0)
                intervals.append(_interval_dict(start, rec, op_name(int(start.node_kind))))
            elif ev == 19:  # WorkerCleanupStart
                pending_cleanup.setdefault(int(rec.source_pool), []).append(rec)
            elif ev == 20:  # WorkerCleanupEnd
                pend = pending_cleanup.get(int(rec.source_pool))
                if not pend:
                    continue  # orphan cleanup end (ring wrap); drop
                start = pend.pop(0)
                intervals.append(_interval_dict(start, rec, "CleanupTail"))
        intervals.sort(key=lambda i: (i["worker"], i["start_ns"]))
        return intervals

    # ---- issue #122 core profiler sidecar ----

    def reset_core_profile(self, mode: int, logical_id: int = 0) -> None:
        self._require_open()
        if self.abi.core_profile_size <= 0:
            raise TapidError("library was built without TAPID_TEST_CORE_PROFILE")
        rc = self._lib.tapid_reset_core_profile(self._handle, logical_id, mode)
        if rc != 0:
            raise TapidError(self.abi.last_error())

    def read_core_profile_bytes(self, logical_id: int = 0) -> bytes:
        self._require_open()
        size = self.abi.core_profile_size
        if size <= 0:
            raise TapidError("library was built without TAPID_TEST_CORE_PROFILE")
        buf = ctypes.create_string_buffer(size)
        got = self._lib.tapid_read_core_profile(
            self._handle, logical_id, ctypes.byref(buf), size
        )
        if got < 0:
            raise TapidError(self.abi.last_error())
        if got != size:
            raise TapidError(f"core profile read returned {got} bytes, expected {size}")
        return bytes(buf.raw)

    def read_core_profile(self, logical_id: int = 0):
        """Read and decode the typed profiler sidecar snapshot."""
        from .core_profile import CoreProfileLayout, decode_core_profile
        raw = self.read_core_profile_bytes(logical_id)
        layout = CoreProfileLayout.from_abi(self.abi)
        return decode_core_profile(raw, layout, self.abi.core_profile_size)
