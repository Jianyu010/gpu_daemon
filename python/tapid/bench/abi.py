"""ctypes mirror of the pc-program ABI, checked against the compiled binary.

`protocol.py` mirrors the same structs for the socket path and pins them with
hardcoded sizes. That works there because the wire format is frozen by
`ipc_protocol.h`. It does NOT work here: `Step`, `ProgramSection` and
`SetProgramPayload` are shaped by `config.cuh` caps (MAX_PROGRAM_SECTIONS,
MAX_SECTION_STEPS), and those are tuning knobs that have moved before. A
hardcoded 296 would keep passing while the .so grew a 392-byte payload, and the
resulting `set_program` would be garbage past the first section.

So the source of truth is `tapid_abi_sizes()` in the loaded library, and
`validate()` runs at import. That call touches no CUDA, so it works on a machine
with no GPU.
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path

# --- core-only index order of tapid_abi_sizes(); mirrors src/core/host_side/pyshim.cu.
(
    SZ_STEP,
    SZ_SECTION,
    SZ_PAYLOAD,
    MAX_PROGRAM_SECTIONS,
    MAX_SECTION_STEPS,
    MAX_PROGRAM_STEPS,
    MAX_DEVICES,
    N_TOKEN_BUFFER,
    EXPERT_DIM_0,
    MAX_PIPELINE_STAGES,
    N_WORK_SLABS,
    MAX_BLOCK_CLASS,
    STEP_FLAG_TERMINAL,
    STEP_FLAG_TERMINAL_META,
    INVALID_PC,
    N_LOCAL_EXPERT_PER_DEVICE,
    TOTAL_NUM_EXPERT,
    EXPERT_DIM_1,
    SZ_DENSE_WEIGHT_SPEC,
    SZ_DENSE_WEIGHT_SPEC_V2,
    N_RECV_RING_DEPTH,
    MAX_WORK_SLABS_CAP,
    MAX_RECV_RING_DEPTH_CAP,
    SZ_PARALLEL_PLAN,
    SZ_TOKEN_ID,
    N_TERMINAL,
) = range(26)

SECTION_REPEAT = 1
SECTION_FLAT = 2

# Element dtype codes; mirrors `enum class DType` in buffer_types.cuh.
DTYPE_F32 = 0
DTYPE_BF16 = 2

# kv_cache layer-kind codes; mirrors KV_KIND_* in
# include/core/kv_cache/kv_cache_types.cuh (issue #190 decode).
KV_KIND_PAGED_APPEND = 0
KV_KIND_FIXED_STATE = 1

# Runtime-config field ids; mirrors `enum class ConfigField` in buffer_types.cuh.
# Kept as plain ints rather than an IntEnum so a stale library that rejects a
# newer id fails with the shim's own error text, not a python name error.
CONFIG_HOTSPOT_SB_THRESHOLD       = 0
CONFIG_NANOSLEEP_POLL_DELAY_NS    = 1
CONFIG_NANOSLEEP_SLOT_WAIT_NS     = 2
CONFIG_PROVIDER_IDLE_RETRACT_ITERS = 3
CONFIG_OMNI_RETRY_LIMIT           = 4
CONFIG_SCHED_MODE                 = 5
CONFIG_COORD_DAEMON_PASS_MAX_STEPS = 6
CONFIG_COORD_GRANT_AUDIT_BUDGET   = 7
CONFIG_COORD_REQUEST_AUDIT_BUDGET = 8
CONFIG_NANOSLEEP_POLL_MAX_NS      = 9


class TapidError(RuntimeError):
    """Raised when a shim entry returns non-zero. Carries tapid_last_error()."""


# --- struct mirrors -------------------------------------------------------
# No _pack_: the C++ side is naturally aligned by construction (buffer_types.cuh
# spells out the padding fields precisely so there is no implicit padding), and
# forcing pack=1 here would silently disagree with it. validate() proves it.


class Step(ctypes.Structure):
    _fields_ = [
        ("node_kind", ctypes.c_uint16),   # BlockClass is uint16_t, NOT 1 byte
        ("layer_idx", ctypes.c_uint16),
        ("next_pc", ctypes.c_uint32),
        ("flags", ctypes.c_uint8),
        ("layer_delta", ctypes.c_uint8),   # Direction 1 (#111): per-step offset within a REPEAT body
        ("_rsvd", ctypes.c_uint8 * 2),
    ]


# Issue #187: ParallelPlan is packed (pack=1) on the C++ side — the C struct
# spells `#pragma pack(push,1)` and is byte-walked in the program header.
class ParallelPlan(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("tp_degree", ctypes.c_uint8),
        ("tp_group", ctypes.c_uint8),
        ("ep_group", ctypes.c_uint8),
        ("mixer_group", ctypes.c_uint8),
        ("pp_stages", ctypes.c_uint8),
        ("pp_group", ctypes.c_uint8),
        ("pp_split", ctypes.c_uint16 * 3),
        ("inflight_quota", ctypes.c_uint8),
        ("residual_owner", ctypes.c_uint8),
        ("flags", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8),
    ]


class DenseWeightSpec(ctypes.Structure):
    _fields_ = [
        ("layer_idx", ctypes.c_uint16),
        ("role", ctypes.c_uint16),
        ("shard_id", ctypes.c_uint16),
        ("rank", ctypes.c_uint16),
        ("dims", ctypes.c_uint32 * 4),
        ("data", ctypes.c_void_p),
        ("nbytes", ctypes.c_uint64),
    ]


class DenseWeightSpecV2(ctypes.Structure):
    _fields_ = DenseWeightSpec._fields_ + [
        ("dtype", ctypes.c_uint16),
        ("reserved0", ctypes.c_uint16),
        ("reserved1", ctypes.c_uint32),
    ]


# Issue #190 decode: TokenId sidecar mirror (16 B; buffer_types.cuh TokenId).
# Returned by tapid_fetch_with_token_ids alongside the payload.
class TokenIdMirror(ctypes.Structure):
    _fields_ = [
        ("seq_id", ctypes.c_uint64),
        ("pos", ctypes.c_uint32),
        ("seq_rows", ctypes.c_uint32),
    ]


# Issue #122 latency probe: device-side trace record mirror.
# Layout MUST match `IssueTraceRecord` in include/core/shared/buffer_types.cuh. The struct
# is naturally aligned: every field is on its natural boundary, so no
# ctypes._pack_ is needed (matches the buffer_types.cuh ABI which spells out
# padding explicitly via _lin_pad[2]).
class IssueTraceRecord(ctypes.Structure):
    _fields_ = [
        ("round", ctypes.c_uint32),
        ("event", ctypes.c_uint8),
        ("source_pool", ctypes.c_uint8),
        ("sink_pool", ctypes.c_uint8),
        ("reserved_n", ctypes.c_uint8),
        ("node_kind", ctypes.c_uint16),
        ("layer_idx", ctypes.c_uint16),
        ("source_dblock", ctypes.c_uint32),
        ("sink_dblock", ctypes.c_uint32),
        ("pc", ctypes.c_uint32),
        ("pc_out", ctypes.c_uint32),
        ("batch_id", ctypes.c_uint32),
        ("reserve_peak", ctypes.c_uint32),
        ("free_before", ctypes.c_uint32),
        ("free_after", ctypes.c_uint32),
        ("src_device", ctypes.c_uint8),
        ("dst_device", ctypes.c_uint8),
        ("_lin_pad", ctypes.c_uint8 * 2),
        ("clock_ns", ctypes.c_uint64),
        ("sm_clock", ctypes.c_uint64),
    ]


# TraceEvent enum mirrors `enum class TraceEvent : uint8_t` in
# include/core/shared/buffer_types.cuh. Used by the issue #122 latency analysis tool.
TRACE_EVENT_NAMES = {
    0: "Issue",
    1: "BudgetAdmit",
    2: "BudgetShrink",
    3: "BudgetRelease",
    4: "ReservedSetClaim",
    5: "ReservedSetDrop",
    6: "BoundaryLeave",
    7: "BoundaryArrive",
    8: "Terminal",
    9: "IssueFail",
    10: "ParkPublish",
    11: "ReadyEmit",
    12: "StampComplete",
    13: "SbwDetect",
    14: "StampStart",
    15: "FirstJobStart",
    16: "LastJobEnd",
    17: "WorkerStart",
    18: "WorkerEnd",
    19: "WorkerCleanupStart",
    20: "WorkerCleanupEnd",
}


def _section_type(max_section_steps: int):
    class ProgramSection(ctypes.Structure):
        _fields_ = [
            ("tag", ctypes.c_uint8),
            ("n_steps", ctypes.c_uint8),
            ("base_layer", ctypes.c_uint16),
            ("layer_stride", ctypes.c_uint16),
            ("_pad", ctypes.c_uint16),
            ("count", ctypes.c_uint32),
            ("steps", Step * max_section_steps),
        ]

    return ProgramSection


def _payload_type(section_type, max_program_sections: int):
    class SetProgramPayload(ctypes.Structure):
        _fields_ = [
            ("entry_pc", ctypes.c_uint32),
            ("n_sections", ctypes.c_uint8),
            ("_pad", ctypes.c_uint8 * 3),
            ("sections", section_type * max_program_sections),
        ]

    return SetProgramPayload


# --- library loading ------------------------------------------------------

_LIB_NAME = "libtapid_py.so"


def _repo_root() -> Path:
    # python/tapid/bench/abi.py -> repo root is three levels up from `tapid`.
    return Path(__file__).resolve().parents[3]


def find_library() -> Path:
    """Locate libtapid_py.so. TAPID_PY_LIB overrides the search."""
    override = os.environ.get("TAPID_PY_LIB")
    if override:
        p = Path(override)
        if not p.is_file():
            raise FileNotFoundError(f"TAPID_PY_LIB={override} is not a file")
        return p
    candidate = _repo_root() / "build" / _LIB_NAME
    if candidate.is_file():
        return candidate
    raise FileNotFoundError(
        f"{_LIB_NAME} not found at {candidate}.\n"
        f"  Build it:  make tapid-pyshim ARCH=sm_89   (sm_89 = L20X; sm_80 = A100)\n"
        f"  Or point TAPID_PY_LIB at an existing one."
    )


def _declare(lib: ctypes.CDLL) -> None:
    """Set argtypes/restype. Without this ctypes truncates 64-bit pointers and
    returns int, which turns a valid session handle into a garbage address."""
    lib.tapid_last_error.argtypes = []
    lib.tapid_last_error.restype = ctypes.c_char_p

    lib.tapid_abi_sizes.argtypes = [ctypes.POINTER(ctypes.c_uint32), ctypes.c_size_t]
    lib.tapid_abi_sizes.restype = ctypes.c_int

    lib.tapid_registry_list.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
    lib.tapid_registry_list.restype = ctypes.c_int

    lib.tapid_open.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_uint32, ctypes.c_int]
    lib.tapid_open.restype = ctypes.c_void_p

    lib.tapid_open_with_pools.argtypes = [
        ctypes.POINTER(ctypes.c_int), ctypes.c_uint32, ctypes.c_int,
        ctypes.c_uint32, ctypes.c_uint32,
    ]
    lib.tapid_open_with_pools.restype = ctypes.c_void_p

    lib.tapid_launch.argtypes = [ctypes.c_void_p]
    lib.tapid_launch.restype = ctypes.c_int

    lib.tapid_close.argtypes = [ctypes.c_void_p]
    lib.tapid_close.restype = None

    lib.tapid_active_device_count.argtypes = [ctypes.c_void_p]
    lib.tapid_active_device_count.restype = ctypes.c_int

    lib.tapid_bind_expert_pool.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
    ]
    lib.tapid_bind_expert_pool.restype = ctypes.c_int

    lib.tapid_expert_pool_bound.argtypes = [ctypes.c_void_p]
    lib.tapid_expert_pool_bound.restype = ctypes.c_int

    lib.tapid_bind_weights_from_host.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(DenseWeightSpec),
        ctypes.c_uint32, ctypes.c_uint32,
    ]
    lib.tapid_bind_weights_from_host.restype = ctypes.c_int

    lib.tapid_bind_weights_from_host_v2.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(DenseWeightSpecV2),
        ctypes.c_uint32, ctypes.c_uint32,
    ]
    lib.tapid_bind_weights_from_host_v2.restype = ctypes.c_int

    lib.tapid_set_program.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32,
    ]
    lib.tapid_set_program.restype = ctypes.c_int

    lib.tapid_load_program.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
        ctypes.c_void_p, ctypes.c_uint32,
    ]
    lib.tapid_load_program.restype = ctypes.c_int

    lib.tapid_submit.argtypes = [
        ctypes.c_void_p, ctypes.c_uint64, ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
    ]
    lib.tapid_submit.restype = ctypes.c_int

    lib.tapid_submit_v2.argtypes = [
        ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t,
        ctypes.c_uint16, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
    ]
    lib.tapid_submit_v2.restype = ctypes.c_int

    lib.tapid_fetch.argtypes = [
        ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_float), ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.tapid_fetch.restype = ctypes.c_int64

    # Issue #190 decode: drain-fetch carrying TokenId sidecars, plus the kv
    # cache/decode-loop control doors. `hasattr` guards keep older .so files
    # usable for pre-decode flows.
    if hasattr(lib, "tapid_fetch_with_token_ids"):
        lib.tapid_fetch_with_token_ids.argtypes = [
            ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_float), ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(TokenIdMirror), ctypes.c_size_t,
        ]
        lib.tapid_fetch_with_token_ids.restype = ctypes.c_int64
    if hasattr(lib, "tapid_kv_configure"):
        # (handle, max_slots, max_len, kinds*, n_layers, paged_stride_elems,
        #  fixed_state_elems, paged_dtype, fixed_dtype, eos_id, timeout_ms)
        # — review 1.3 dropped the embed_layer/embed_role/hidden keys.
        lib.tapid_kv_configure.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32,
            ctypes.c_uint32, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
        ]
        lib.tapid_kv_configure.restype = ctypes.c_int
    if hasattr(lib, "tapid_kv_alloc"):
        lib.tapid_kv_alloc.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ]
        lib.tapid_kv_alloc.restype = ctypes.c_int
    if hasattr(lib, "tapid_kv_release"):
        lib.tapid_kv_release.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        lib.tapid_kv_release.restype = ctypes.c_int
    if hasattr(lib, "tapid_kv_set_pages"):
        lib.tapid_kv_set_pages.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32,
        ]
        lib.tapid_kv_set_pages.restype = ctypes.c_int
    if hasattr(lib, "tapid_kv_set_filler"):
        lib.tapid_kv_set_filler.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        lib.tapid_kv_set_filler.restype = ctypes.c_int
    if hasattr(lib, "tapid_kv_audit"):
        lib.tapid_kv_audit.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t,
        ]
        lib.tapid_kv_audit.restype = ctypes.c_int64

    # Issue #122 latency probe: device-side trace ring I/O.
    lib.tapid_reset_trace.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.tapid_reset_trace.restype = ctypes.c_int

    lib.tapid_read_trace.argtypes = [
        ctypes.c_void_p, ctypes.c_int,
        ctypes.POINTER(IssueTraceRecord), ctypes.c_uint32,
    ]
    lib.tapid_read_trace.restype = ctypes.c_int64

    if hasattr(lib, "tapid_debug_dump"):
        lib.tapid_debug_dump.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.tapid_debug_dump.restype = ctypes.c_int

    # Runtime config. `hasattr` because a library built before the setter
    # existed is still a usable bench library for everything else.
    if hasattr(lib, "tapid_update_config"):
        lib.tapid_update_config.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ]
        lib.tapid_update_config.restype = ctypes.c_int
        lib.tapid_read_config.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32),
        ]
        lib.tapid_read_config.restype = ctypes.c_int

    if hasattr(lib, "tapid_core_profile_size"):
        lib.tapid_core_profile_size.argtypes = []
        lib.tapid_core_profile_size.restype = ctypes.c_uint64
        lib.tapid_core_profile_layout.argtypes = [
            ctypes.POINTER(ctypes.c_uint32), ctypes.c_size_t,
        ]
        lib.tapid_core_profile_layout.restype = ctypes.c_int
        lib.tapid_reset_core_profile.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_uint32,
        ]
        lib.tapid_reset_core_profile.restype = ctypes.c_int
        lib.tapid_read_core_profile.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint64,
        ]
        lib.tapid_read_core_profile.restype = ctypes.c_int64


class Abi:
    """Loaded library plus the struct types shaped by its compiled caps."""

    def __init__(self, lib_path: Path | None = None):
        self.path = Path(lib_path) if lib_path else find_library()
        self.lib = ctypes.CDLL(str(self.path))
        _declare(self.lib)
        self.core_profile_size = (
            int(self.lib.tapid_core_profile_size())
            if hasattr(self.lib, "tapid_core_profile_size") else 0
        )
        self.core_profile_layout = []
        if self.core_profile_size:
            layout_n = self.lib.tapid_core_profile_layout(None, 0)
            if layout_n <= 0:
                raise TapidError(f"tapid_core_profile_layout reported {layout_n} values")
            layout_buf = (ctypes.c_uint32 * layout_n)()
            got = self.lib.tapid_core_profile_layout(layout_buf, layout_n)
            if got != layout_n:
                raise TapidError(
                    f"tapid_core_profile_layout changed from {layout_n} to {got} values"
                )
            self.core_profile_layout = list(layout_buf)

        n = self.lib.tapid_abi_sizes(None, 0)
        if n <= 0:
            raise TapidError(f"tapid_abi_sizes reported {n} values")
        buf = (ctypes.c_uint32 * n)()
        self.lib.tapid_abi_sizes(buf, n)
        self.values = list(buf)

        self.ProgramSection = _section_type(self.values[MAX_SECTION_STEPS])
        self.SetProgramPayload = _payload_type(
            self.ProgramSection, self.values[MAX_PROGRAM_SECTIONS]
        )
        self.validate()

        if self.core_profile_size:
            from .core_profile import CoreProfileLayout, make_core_profile_type
            profile_type = make_core_profile_type(CoreProfileLayout.from_abi(self))
            got = ctypes.sizeof(profile_type)
            if got != self.core_profile_size:
                raise TapidError(
                    f"ABI mismatch on CoreProfile: python ctypes says {got} bytes, "
                    f"{self.path.name} was compiled with {self.core_profile_size}"
                )

    def __getitem__(self, index: int) -> int:
        return self.values[index]

    def validate(self) -> None:
        """Fail at import, loudly, if the mirror disagrees with the binary."""
        for name, got, want_idx in (
            ("Step", ctypes.sizeof(Step), SZ_STEP),
            ("ProgramSection", ctypes.sizeof(self.ProgramSection), SZ_SECTION),
            ("SetProgramPayload", ctypes.sizeof(self.SetProgramPayload), SZ_PAYLOAD),
            ("DenseWeightSpec", ctypes.sizeof(DenseWeightSpec), SZ_DENSE_WEIGHT_SPEC),
            ("DenseWeightSpecV2", ctypes.sizeof(DenseWeightSpecV2),
             SZ_DENSE_WEIGHT_SPEC_V2),
            ("ParallelPlan", ctypes.sizeof(ParallelPlan), SZ_PARALLEL_PLAN),
        ):
            want = self.values[want_idx]
            if got != want:
                raise TapidError(
                    f"ABI mismatch on {name}: python ctypes says {got} bytes, "
                    f"{self.path.name} was compiled with {want}. "
                    f"config.cuh changed under this mirror — update abi.py."
                )

    def registry(self) -> "list[tuple[str, int, str]]":
        """Every registration in the binary as (plane, id, name).

        Two calls: the first sizes the buffer exactly, so a growing SOP set never
        silently truncates the listing a Pipeline resolves names against.
        """
        need = self.lib.tapid_registry_list(None, 0)
        if need < 0:
            raise TapidError(self.last_error())
        buf = ctypes.create_string_buffer(need + 1)
        self.lib.tapid_registry_list(buf, need + 1)
        out = []
        for line in buf.value.decode().splitlines():
            if not line:
                continue
            plane, rid, name = line.split("\t", 2)
            out.append((plane, int(rid), name))
        return out

    def last_error(self) -> str:
        raw = self.lib.tapid_last_error()
        return raw.decode(errors="replace") if raw else "(no detail)"
