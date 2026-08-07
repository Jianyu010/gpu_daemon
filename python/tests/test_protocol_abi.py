"""ABI guard tests — run without a server. Verifies wire sizes and enum values
match the C++ static_asserts in ipc_protocol.h / buffer_types.cuh.

Run: python3 -m pytest python/tests/test_protocol_abi.py
 or: python3 python/tests/test_protocol_abi.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from tapid import protocol as P  # noqa: E402
from tapid.types import (  # noqa: E402
    ConfigField,
    DirectiveType,
    FuncType,
    StageDependency,
    StageDirective,
    WeightRole,
)


def test_header_size():
    assert P.HDR.size == 12


def test_stage_size():
    assert P.STAGE_SIZE == 20


def test_set_pipeline_size():
    assert P.SET_PIPELINE_SIZE == 324


def test_stage_roundtrip():
    s = StageDirective(FuncType.Gemm, DirectiveType.SplitK,
                       StageDependency.RowStripe, (128, 64, 32, 1))
    back = P.unpack_stage(P.pack_stage(s))
    assert back.func == s.func
    assert back.directive == s.directive
    assert back.dep == s.dep
    assert back.params == s.params
    assert back.dtype == s.dtype


def test_stage_dense_weight_role_in_params():
    # DenseWeight role rides KernelParams::norm.reserved0 = params tuple index 2
    # (vector_width, epsilon, reserved0, reserved1). Byte 4 of the wire stage
    # stays the PR-75 dtype_code; the role is a params word, not a flag byte.
    s = StageDirective(FuncType.Qwen36RmsNorm, DirectiveType.RowStripe1D,
                       StageDependency.RowStripe,
                       (5120, 0, int(WeightRole.InputNorm), 0))
    back = P.unpack_stage(P.pack_stage(s))
    assert back.params[0] == 5120
    assert back.params[2] == int(WeightRole.InputNorm) == 11


def test_enum_values():
    # Frozen against buffer_types.cuh — reorder here breaks the wire contract.
    assert FuncType.MatrixSum == 0
    assert FuncType.ElemMul == 1
    assert FuncType.Gemm == 2
    assert FuncType.Softmax == 3
    assert FuncType.ReLU == 4
    assert FuncType.GELU == 5
    assert FuncType.SiLU == 6
    assert FuncType.Qwen36RmsNorm == 64
    assert DirectiveType.Standard2D == 0
    assert DirectiveType.SplitK == 1
    assert DirectiveType.RowStripe1D == 2
    assert WeightRole.InputNorm == 11
    assert WeightRole.FinalNorm == 15
    assert StageDependency.TileLocal == 0
    assert StageDependency.FullBarrier == 3
    assert ConfigField.HotspotSbThreshold == 0
    assert ConfigField.OmniRetryLimit == 4


def test_set_pipeline_pack_length():
    body = P.pack_set_pipeline([StageDirective(FuncType.Gemm)])
    assert len(body) == P.SET_PIPELINE_SIZE


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for fn in fns:
        try:
            fn()
            print(f"PASS {fn.__name__}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL {fn.__name__}: {e}")
    print(f"\n{len(fns) - failed}/{len(fns)} passed")
    sys.exit(1 if failed else 0)
