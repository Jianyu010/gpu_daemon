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


class DirectiveType(IntEnum):  # uint8
    Standard2D = 0
    SplitK = 1


class StageShape(IntEnum):  # uint8; becomes the directive byte at graph cutover
    Uniform = 0
    RowReduce = 1
    Sequence = 2


class StageDependency(IntEnum):  # uint8
    TileLocal = 0
    RowStripe = 1
    FullBarrier = 2


class ConfigField(IntEnum):    # uint32
    # Mirrors enum class ConfigField in include/buffer_types.cuh. 5..8 were missing here
    # since they landed C++-side; added with 9 so the two enums line up again.
    HotspotSbThreshold = 0
    NanosleepPollDelayNs = 1
    NanosleepSlotWaitNs = 2
    ProviderIdleRetractIters = 3
    OmniRetryLimit = 4
    SchedMode = 5
    CoordDaemonPassMaxSteps = 6
    CoordGrantAuditBudget = 7
    CoordRequestAuditBudget = 8
    NanosleepPollMaxNs = 9      # issue #130: idle-poll backoff ceiling; <= poll delay disables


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

    @property
    def shape(self) -> StageShape:
        """Authoritative meaning of the former directive byte."""
        return StageShape(self.directive)

    @shape.setter
    def shape(self, value: StageShape) -> None:
        self.directive = DirectiveType(int(value))
