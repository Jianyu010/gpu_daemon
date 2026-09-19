"""Case — one pipeline acceptance test.

The python counterpart of a row in kCases[] (tests/st/models/sop_gate_test.cu). Same
fields, same meaning; the difference is that make_input/expect are python, so an
oracle can call torch or read a golden instead of being a C++ lambda that has to
be compiled in.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

from .abi import DTYPE_F32


@dataclass
class Case:
    name: str                       # CLI selector
    blurb: str                      # what a pass actually proves
    nodes: Sequence                 # SOP names and/or raw BlockClass ids
    rows: int                       # rows of the output block to check
    cols: int                       # cols per row to check
    make_input: Callable            # (case) -> flat sequence, len == full block
    expect: Callable                # (case, submitted_input) -> flat expected, rows*cols
    expert_hint: int = 1            # routing + (RoutedExpert SOPs) weight selection
    tol: float = 1e-5
    # Activation storage for the host input, SOP stages, and terminal output.
    # DenseWeight tensors keep their own independently inferred dtype.
    activation_dtype: int = DTYPE_F32
    # Runs before launch and set_program. Stage weights here: bind an
    # ExpertPool and/or DenseWeight tensors. Return False to fail the
    # case before the persistent kernel is launched.
    setup: Optional[Callable] = None
    # Cross-check reference: the sop_gate_test case this was ported from, if any.
    # Reported by the runner so a divergence names the C++ case to compare with.
    ports_from: Optional[str] = None


@dataclass
class Result:
    case: str
    ok: bool
    max_err: float = 0.0
    worst_index: int = 0
    got: float = 0.0
    want: float = 0.0
    detail: str = ""


def compare(case: Case, got: Sequence[float], want: Sequence[float]) -> Result:
    """Max absolute error over the rows x cols prefix, same as sop_gate_test."""
    n = case.rows * case.cols
    if len(got) < n:
        return Result(case.name, False,
                      detail=f"result holds {len(got)} elements, need {n}")
    if len(want) < n:
        return Result(case.name, False,
                      detail=f"oracle produced {len(want)} elements, need {n}")
    max_err = 0.0
    worst = 0
    for i in range(n):
        got_i = float(got[i])
        want_i = float(want[i])
        if not math.isfinite(got_i) or not math.isfinite(want_i):
            return Result(
                case.name, False, math.inf, i, got_i, want_i,
                detail=f"non-finite comparison at index {i}: "
                       f"got {got_i}, want {want_i}",
            )
        err = abs(got_i - want_i)
        if not math.isfinite(err):
            return Result(
                case.name, False, math.inf, i, got_i, want_i,
                detail=f"non-finite error at index {i}: "
                       f"got {got_i}, want {want_i}",
            )
        if err > max_err:
            max_err = err
            worst = i
    return Result(case.name, max_err <= case.tol, max_err, worst,
                  float(got[worst]), float(want[worst]))
