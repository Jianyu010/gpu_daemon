"""Python mirrors of the C++ enums in buffer_types.cuh.

Values MUST match buffer_types.cuh byte-for-byte. Enum drift is the #1 risk:
if C++ reorders a FuncType, Python silently sends the wrong kernel. The
test_protocol_abi.py test asserts the known values to guard against accidental
reorder. A future improvement is to generate this file from buffer_types.cuh.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum


class FuncType(IntEnum):       # uint8
    MatrixSum = 0
    ElemMul = 1
    Gemm = 2
    Softmax = 3
    ReLU = 4
    GELU = 5
    SiLU = 6
    StageTag = 7
    GateUpSwiGLU = 8
    Down = 9
    # Frozen Qwen3.6 client range starts at 64.
    Qwen36RmsNorm = 64


class DirectiveType(IntEnum):  # uint8
    Standard2D = 0
    SplitK = 1
    RowStripe1D = 2


class WeightRole(IntEnum):     # encoded into KernelParams::norm.reserved0 (DenseWeight)
    AttnQ = 0
    AttnK = 1
    AttnV = 2
    AttnO = 3
    MlpGate = 4
    MlpUp = 5
    MlpDown = 6
    ExpertGate = 7
    ExpertUp = 8
    ExpertDown = 9
    NormScale = 10
    InputNorm = 11
    PostAttentionNorm = 12
    QueryNorm = 13
    KeyNorm = 14
    FinalNorm = 15


class StageDependency(IntEnum):  # uint8
    TileLocal = 0
    RowStripe = 1
    CrossStripe = 2
    FullBarrier = 3


class ConfigField(IntEnum):    # uint32
    HotspotSbThreshold = 0
    NanosleepPollDelayNs = 1
    NanosleepSlotWaitNs = 2
    ProviderIdleRetractIters = 3
    OmniRetryLimit = 4


@dataclass
class StageDirective:
    """Mirrors the fixed 20-byte C ABI struct StageDirective.

    params is the KernelParams union viewed as 4 raw uint32 (params.raw[4]);
    the C++ side reinterprets it per func.
    """
    func: FuncType
    directive: DirectiveType = DirectiveType.Standard2D
    dep: StageDependency = StageDependency.TileLocal
    params: tuple = field(default_factory=lambda: (0, 0, 0, 0))
    # Activation dtype for this stage (issue #71). Rides the byte that used to be
    # reserved0, so the 20-byte ABI is unchanged and 0 (== F32) is what every
    # existing caller already sends. Accepts a code or a name like "bf16".
    dtype: object = 0
