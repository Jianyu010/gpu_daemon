"""FFN with weights this python process owns.

Ported from sop_gate_test's "ffn" row (Gate F) with ONE deliberate difference:
the C++ case pokes constants into the resident synthetic pool with
cudaMemcpyFromSymbol(d_config), reaching around the ingest door. Here python
allocates the pool itself with torch and hands the pointer to BindExpertPool --
the door vLLM will use. That is the whole point of the scaffold, so this case is
the one that proves it.

Everything else is verbatim: the same non-square per-stage extents (130x140 then
130x80), the same three distinct weight constants, the same closed-form oracle,
the same tolerance. Distinct constants are the point: a swapped or misoffset
weight pointer changes the result, so the oracle falsifies issuer stamping
rather than merely proving "some weights were read".
"""

from __future__ import annotations

import math

from tapid.bench.abi import (
    DTYPE_F32,
    EXPERT_DIM_0,
    EXPERT_DIM_1,
    N_LOCAL_EXPERT_PER_DEVICE,
    TapidError,
)
from tapid.bench.case import Case

# tests/st/models/sop_gate_test.cu, kFfn* — keep these in step with that file.
M = 130
D_MODEL = 80
D_FFN = 140
EXPERT = 2
W_GATE = 0.5
W_UP = -0.25
W_DOWN = 0.125


def _row_x(m: int) -> float:
    """ffn_row_x: every row constant, so both GEMMs collapse to a scalar multiply."""
    return 0.002 * (1 + (m % 5))


def _stage_weights(session) -> bool:
    """Allocate the expert pool for logical device 0 in torch, fill expert 2's
    three weight regions, and bind it.

    Layout mirrors SyntheticExpertPool exactly -- 64 experts of EXPERT_DIM_0 *
    EXPERT_DIM_1 floats, ids 0..63, offsets i * that -- so the ExpertRouterMap
    column this bind rewrites comes out identical and expert_hint=2 still lands
    on device 0.
    """
    try:
        import torch
    except ImportError:
        print("    (ffn: torch not installed — this case owns its weights in torch)")
        return False

    abi = session.abi
    n_local = abi[N_LOCAL_EXPERT_PER_DEVICE]
    expert_elems = abi[EXPERT_DIM_0] * abi[EXPERT_DIM_1]

    # ExpertMapLocal.offsets[] is uint32 in ELEMENTS. The last expert sits at
    # 63 * 8192 * 8192 = 4,227,858,432, which clears UINT32_MAX by 67,108,863 --
    # about one expert's worth. Assert it rather than discover a wrapped offset
    # as a wrong answer if EXPERT_DIM_* or N_LOCAL ever grows.
    last_offset = (n_local - 1) * expert_elems
    if last_offset > 0xFFFFFFFF:
        raise TapidError(
            f"expert offsets no longer fit uint32: last = {last_offset} > 2^32-1. "
            f"ExpertMapLocal.offsets[] must widen before this layout can be bound."
        )

    # Zeroed, not empty(): a body that reads past its declared region gets a
    # deterministic 0 instead of whatever torch's caching allocator last held,
    # which would make this case flaky rather than failing.
    physical_gpu = session.gpu_ids[0]
    pool = torch.zeros(
        n_local * expert_elems,
        dtype=torch.float32,
        device=f"cuda:{physical_gpu}",
    )

    stride = D_MODEL * D_FFN
    base = EXPERT * expert_elems
    for i, value in enumerate((W_GATE, W_UP, W_DOWN)):
        beg = base + i * stride
        pool[beg:beg + stride] = value
    torch.cuda.synchronize(device=physical_gpu)

    ids = list(range(n_local))
    offsets = [i * expert_elems for i in range(n_local)]
    session.bind_expert_pool(0, pool, ids, offsets, dtype=DTYPE_F32)
    print(f"    (ffn: bound a torch-owned pool, {pool.numel() * 4 / (1 << 30):.1f} GiB "
          f"at 0x{pool.data_ptr():x}, expert {EXPERT} Wg/Wu/Wd staged)")
    return True


def _make_input(case: Case):
    out = [0.0] * (case.rows * case.cols)
    for m in range(case.rows):
        x = _row_x(m)
        for k in range(case.cols):
            out[m * case.cols + k] = x
    return out


def _expect(case: Case, submitted):
    """Closed form: every row is constant, so both GEMMs collapse to a scalar
    multiply by the reduced dimension."""
    want = [0.0] * (case.rows * case.cols)
    for m in range(case.rows):
        x = float(submitted[m * case.cols])
        g = D_MODEL * x * W_GATE
        u = D_MODEL * x * W_UP
        h = (g / (1.0 + math.exp(-g))) * u          # SiLU(g) * u
        y = D_FFN * W_DOWN * h
        for n in range(case.cols):
            want[m * case.cols + n] = y
    return want


def build(abi):
    return [
        Case(
            name="ffn",
            blurb="GateUpSwiGLU->Down over a TORCH-OWNED expert pool bound through BindExpertPool",
            nodes=["sop_ffn"],
            rows=M, cols=D_MODEL,
            expert_hint=EXPERT, tol=1e-4,
            setup=_stage_weights,
            make_input=_make_input,
            expect=_expect,
            ports_from="ffn",
        ),
    ]
