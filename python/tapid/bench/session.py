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
from dataclasses import dataclass, field
from typing import Iterable, Sequence

# Keep in sync with MAX_LOCAL_EXPERT_SLOTS in include/core/shared/config.cuh.
# Reject oversized lists before allocating a ctypes array or scanning tensors.
MAX_LOCAL_EXPERT_SLOTS = 8192

from .abi import (
    Abi,
    DenseWeightSpecV2,
    ExpertWeightSpec,
    TapidError,
    DTYPE_F32,
    DTYPE_BF16,
    N_WORK_SLABS,
    N_RECV_RING_DEPTH,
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
class ExpertWeightBinding:
    """One borrowed CUDA expert weight pair, keyed by layer and expert id."""

    layer: int
    expert_id: int
    gate_up: object
    down: object


@dataclass(frozen=True)
class LoadedModel:
    """The weight bundle(s) a model loader returns to ``Session.load_model``.

    ``dense`` maps a logical device id to its host-array DenseWeight sequence;
    ``experts`` maps a logical device id to its borrowed-CUDA ExpertWeightBinding
    sequence (MoE models). A logical id may appear in one mapping only, both, or
    neither. Every dense binding and every expert binding is installed before
    ``load_program`` publishes the pipeline, so a program is never installed
    with only a subset of its weights bound.
    """

    dense: Mapping[int, Sequence[DenseWeight]] = field(default_factory=dict)
    experts: Mapping[int, Sequence[ExpertWeightBinding]] = field(default_factory=dict)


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
        code = self._lib.tapid_launch(self._handle)
        if code != 0:
            # A multi-device launch may have started earlier peers before a
            # later device failed. Stop them before releasing borrowed tensors
            # or allowing callers to try launching this session again.
            message = self.abi.last_error()
            self.close()
            raise TapidError(message)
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

    def bind_expert_weights(self, logical_id: int,
                            bindings: Sequence[ExpertWeightBinding],
                            timeout_ms: int = 5000) -> "Session":
        """Bind borrowed, contiguous CUDA gate/up and down tensors to one device.

        Each binding supplies one ``(layer, expert_id)`` key. ``expert_id`` may
        equal 256 for the shared expert. Both tensors must use the same F32 or
        BF16 storage and live on the physical GPU selected by ``logical_id``.
        Successful bindings are retained until the session closes because the
        device-side table borrows their pointers.
        """
        self._require_open()
        if not isinstance(logical_id, int) or not 0 <= logical_id < len(self.gpu_ids):
            raise TapidError(f"bind_expert_weights logical_id out of range: {logical_id}")
        if not bindings:
            raise TapidError("bind_expert_weights needs at least one binding")
        if len(bindings) > MAX_LOCAL_EXPERT_SLOTS:
            raise TapidError(
                f"bind_expert_weights count {len(bindings)} exceeds "
                f"MAX_LOCAL_EXPERT_SLOTS {MAX_LOCAL_EXPERT_SLOTS}"
            )

        specs = (ExpertWeightSpec * len(bindings))()
        keepalive = []
        keys = set()
        for i, binding in enumerate(bindings):
            for name, value in (("layer", binding.layer), ("expert_id", binding.expert_id)):
                if not isinstance(value, int) or not 0 <= value <= 0xFFFFFFFF:
                    raise TapidError(f"bind_expert_weights {name} out of uint32 range: {value}")
            key = (binding.layer, binding.expert_id)
            if key in keys:
                raise TapidError(
                    f"bind_expert_weights has duplicate (layer, expert_id) key {key}"
                )
            keys.add(key)

            gate_up, down = binding.gate_up, binding.down
            if not all(hasattr(t, "is_cuda") and t.is_cuda for t in (gate_up, down)):
                raise TapidError("bind_expert_weights needs CUDA tensors")
            if not all(hasattr(t, "is_contiguous") and t.is_contiguous()
                       for t in (gate_up, down)):
                raise TapidError("bind_expert_weights tensors must be contiguous")
            dtype_codes = {"torch.float32": DTYPE_F32,
                           "torch.bfloat16": DTYPE_BF16}
            gate_dtype = dtype_codes.get(str(gate_up.dtype))
            down_dtype = dtype_codes.get(str(down.dtype))
            if gate_dtype is None or down_dtype is None:
                raise TapidError(
                    "bind_expert_weights tensors must use float32 or bfloat16 storage"
                )
            if gate_dtype != down_dtype:
                raise TapidError("bind_expert_weights tensors must have the same dtype")
            if gate_up.device != down.device:
                raise TapidError("bind_expert_weights tensors must use the same CUDA device")
            expected_gpu = self.gpu_ids[logical_id]
            if (getattr(gate_up.device, "type", None) != "cuda" or
                    getattr(gate_up.device, "index", None) != expected_gpu):
                raise TapidError(
                    f"bind_expert_weights tensors must use the logical device GPU {expected_gpu}"
                )
            gate_ptr, down_ptr = int(gate_up.data_ptr()), int(down.data_ptr())
            if gate_ptr == 0 or down_ptr == 0:
                raise TapidError("bind_expert_weights tensor data pointers must be non-null")

            spec = specs[i]
            spec.layer = binding.layer
            spec.expert_id = binding.expert_id
            spec.gate_up = ctypes.c_void_p(gate_ptr)
            spec.down = ctypes.c_void_p(down_ptr)
            spec.dtype = gate_dtype
            spec.reserved = 0
            keepalive.extend((gate_up, down))

        if not hasattr(self._lib, "tapid_bind_expert_weights"):
            raise TapidError(
                "this libtapid_py.so predates tapid_bind_expert_weights; rebuild the shim"
            )
        rc = self._lib.tapid_bind_expert_weights(
            self._handle, logical_id, specs, len(bindings), timeout_ms)
        self._check(rc)
        self._bound_keepalive.extend(keepalive)
        return self

    def clear_expert_weights(self, logical_id: int, timeout_ms: int = 5000) -> "Session":
        """Clear one device's expert table and its router-map column.

        For a redeploy where a device transitions to owning no experts (e.g. an
        F-only rank after a {dev0} -> EP2 -> AFD reload): binding an empty table
        drops the stale borrowed expert pointers and republishes an empty
        placement column, so the device is never fed experts it no longer holds.
        As with binding, callers must finish fetching all outstanding requests
        before clearing/redeploying. Borrowed tensors remain alive until close.
        """
        self._require_open()
        if not isinstance(logical_id, int) or not 0 <= logical_id < len(self.gpu_ids):
            raise TapidError(f"clear_expert_weights logical_id out of range: {logical_id}")
        if not hasattr(self._lib, "tapid_clear_expert_weights"):
            raise TapidError(
                "this libtapid_py.so predates tapid_clear_expert_weights; rebuild the shim"
            )
        self._check(self._lib.tapid_clear_expert_weights(
            self._handle, logical_id, timeout_ms))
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

        `loader(deployment)` returns a `LoadedModel` (dense and/or expert bundles
        per logical device) or one of the legacy shapes: a single-device dense
        weight sequence, or `{logical_device_id: dense_sequence}` for a
        multi-device deployment. The pipeline is a `Pipeline` (or payload); its
        terminal/marks flow through load_program.

        Ordering (issue #188): every dense and expert bind succeeds before
        `load_program` installs the pipeline, so the program is only published
        once all of its devices' weights are bound. The persistent kernel is
        launched between the two phases (the session's documented
        open -> bind -> launch -> set_program order): binds are safe in the
        pre-launch window, while the program install needs a resident daemon to
        ack it. An already-launched session (bench-style setup) is not
        relaunched.
        """
        self._require_open()
        deployment = deployment or Deployment()
        dense_bundles, expert_bundles = self._normalize_load_result(loader(deployment))
        for logical_id in sorted(set(dense_bundles) | set(expert_bundles)):
            bundle = dense_bundles.get(logical_id)
            if bundle:
                self.bind_weights_from_host(logical_id, bundle, timeout_ms=timeout_ms)
            bindings = expert_bundles.get(logical_id)
            if bindings:
                self.bind_expert_weights(logical_id, bindings, timeout_ms=timeout_ms)
            elif logical_id in expert_bundles:
                self.clear_expert_weights(logical_id, timeout_ms=timeout_ms)
        if not self._launched:
            self.launch()
        payload = pipeline.payload() if hasattr(pipeline, "payload") else pipeline
        self.load_program(payload, deployment, timeout_ms=timeout_ms)
        return self

    @staticmethod
    def _normalize_load_result(loaded):
        """Normalize a loader result into (dense_bundles, expert_bundles) dicts.

        A `LoadedModel` is used verbatim. A `Mapping` is the legacy dense-bundle
        form (`{logical_id: [DenseWeight ...]}`); any other non-empty sequence is
        the legacy single-device dense form (device 0).
        """
        if isinstance(loaded, LoadedModel):
            return {k: list(v) for k, v in loaded.dense.items()}, \
                   {k: list(v) for k, v in loaded.experts.items()}
        if loaded is None:
            return {}, {}
        if isinstance(loaded, Mapping):
            return {k: list(v) for k, v in loaded.items() if v}, {}
        return {0: list(loaded)}, {}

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
    # The ring is a 4096-entry circular buffer written by the JobIssuer and SBW
    # CTAs on the persistent kernel. Read non-blockingly; reset before a run to
    # bound the snapshot to that run's events. Records carry a device-global
    # %globaltimer clock_ns so cross-CTA intervals are directly comparable.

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

    def read_trace(self, logical_id: int = 0, max_n: int | None = None) -> "list":
        """Snapshot the device trace ring as a list of IssueTraceRecord."""
        from .abi import IssueTraceRecord
        self._require_open()
        cap = self.abi.trace_capacity if max_n is None else max_n
        if cap <= 0:
            raise ValueError("trace read capacity must be positive")
        buf = (IssueTraceRecord * cap)()
        got = self._lib.tapid_read_trace(self._handle, logical_id, buf, cap)
        if got < 0:
            raise TapidError(self.abi.last_error())
        return list(buf[:int(got)])

    def read_worker_intervals(self, logical_id, clock_before, clock_after):
        """Read after every request in the window is fetched and Window is closed.

        idx is a reservation counter, not a committed-record cursor. A live
        snapshot can contain unfinished stores; the fence does not turn it into
        an atomic snapshot. The decoder rejects incomplete/full/wrapped rings.
        """
        from .moe_worker_timeline import decode_worker_intervals
        capacity = self.abi.trace_capacity
        records = [{name: int(getattr(record, name)) for name, _ in record._fields_
                    if not name.startswith("_")}
                   for record in self.read_trace(logical_id, capacity)]
        return decode_worker_intervals(records, self.registry(), logical_id,
            clock_before, clock_after, trace_capacity=capacity)

    # ---- issue #122 core profiler sidecar ----

    def reset_core_profile(self, mode: int, logical_id: int = 0) -> None:
        self._require_open()
        if self.abi.core_profile_size <= 0:
            raise TapidError("library was built without TAPID_TEST_CORE_PROFILE")
        rc = self._lib.tapid_reset_core_profile(self._handle, logical_id, mode)
        if rc != 0:
            raise TapidError(self.abi.last_error())

    @property
    def supports_core_profile_window(self) -> bool:
        return hasattr(self._lib, "tapid_finish_core_profile_window")

    def finish_core_profile_window(self, logical_id: int = 0) -> None:
        """Close an explicit mode=3 window after all its requests are fetched.

        The window starts at reset_core_profile(3), including idle helpers,
        and spans any number of requests rather than the first terminal only.
        """
        self._require_open()
        if not self.supports_core_profile_window:
            raise TapidError("library does not support explicit core profile windows; rebuild")
        rc = self._lib.tapid_finish_core_profile_window(self._handle, logical_id)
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
