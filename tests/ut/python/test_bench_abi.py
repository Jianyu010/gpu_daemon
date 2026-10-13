"""ABI mirror checks for tapid.bench. Needs build/libtapid_py.so, NOT a GPU.

tapid_abi_sizes and tapid_registry_list both read host-side state only -- compile
time constants and the static-init registration list -- so this whole file runs
on a laptop with the .so copied in, and catches a config.cuh drift before anyone
burns a GPU reservation on it.
"""

from __future__ import annotations

import ctypes

import pytest

from tapid.bench import abi as A

def _have_lib() -> bool:
    try:
        A.find_library()
        return True
    except FileNotFoundError:
        return False


pytestmark = pytest.mark.skipif(
    not _have_lib(), reason="build/libtapid_py.so not built (make tapid-pyshim)"
)


@pytest.fixture(scope="module")
def abi() -> A.Abi:
    return A.Abi()


def test_struct_sizes_match_compiled_binary(abi):
    # Abi.validate() already ran at construction; assert explicitly so a failure
    # names which struct rather than surfacing as a fixture error.
    assert ctypes.sizeof(A.Step) == abi[A.SZ_STEP]
    assert ctypes.sizeof(abi.ProgramSection) == abi[A.SZ_SECTION]
    assert ctypes.sizeof(abi.SetProgramPayload) == abi[A.SZ_PAYLOAD]
    assert ctypes.sizeof(A.DenseWeightSpec) == abi[A.SZ_DENSE_WEIGHT_SPEC]
    assert ctypes.sizeof(A.DenseWeightSpecV2) == abi[A.SZ_DENSE_WEIGHT_SPEC_V2]


def test_step_is_twelve_bytes(abi):
    # Pinned separately from the mirror check: buffer_types.cuh static_asserts 12
    # and warns against #pragma pack, because packing to 9 misaligns next_pc.
    assert abi[A.SZ_STEP] == 12


def test_payload_is_header_plus_sections(abi):
    assert abi[A.SZ_PAYLOAD] == 8 + abi[A.MAX_PROGRAM_SECTIONS] * abi[A.SZ_SECTION]
    assert abi[A.SZ_SECTION] == 12 + abi[A.MAX_SECTION_STEPS] * abi[A.SZ_STEP]


def test_field_offsets_are_naturally_aligned(abi):
    # A size match alone can hide two compensating layout errors, so pin the
    # offset that actually matters: next_pc must be 4-aligned for GPU loads.
    assert A.Step.node_kind.offset == 0
    assert A.Step.layer_idx.offset == 2
    assert A.Step.next_pc.offset == 4
    assert A.Step.flags.offset == 8


def test_registry_lists_the_example_sop(abi):
    entries = abi.registry()
    assert entries, "registration list is empty — no REGISTER_* ran at static init"
    sops = {name: rid for plane, rid, name in entries if plane == "Sop"}
    # The drop-in template SOP. If this is missing, the shim linked the engine but
    # not models/sop/qwen3_6_27b_dense/, and no developer SOP would be reachable.
    assert "qwen27b_example_sop" in sops


def test_registry_lists_bodies_from_both_developer_dirs(abi):
    """The reason the shim links MODEL_WORKEROP_SRCS as well as MODEL_SOP_SRCS.

    sop_gate_test links only models/sop/qwen3_6_27b_dense/, so a SOP whose stages name a
    body defined under models/workerop/qwen3_6_27b_dense/ resolves it to nothing there. This
    asserts the shim does not inherit that hole.
    """
    ops = {name for plane, _, name in abi.registry() if plane == "WorkerOp"}
    assert "qwen27b_example_scale_stage" in ops   # models/sop/qwen3_6_27b_dense/
    assert "qwen27b_example_scale" in ops         # models/workerop/qwen3_6_27b_dense/


def test_abi_sizes_reports_count_with_null_buffer(abi):
    n = abi.lib.tapid_abi_sizes(None, 0)
    assert n == len(abi.values)
    assert n == A.N_TRACE + 1


def test_trace_capacity_matches_compiled_export(abi):
    assert abi.trace_capacity == abi[A.N_TRACE]
    assert abi.trace_capacity > 0
