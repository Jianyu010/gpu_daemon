"""DenseWeight MLP — RmsNorm -> GateUpSwiGLU(Wg,Wu) -> DownAccum(Wd, residual).

Mirrors the `mlp` case in tests/st/models/sop_gate_test.cu: synthetic DenseWeight
binding (MlpNormScale, MlpGate, MlpUp, MlpDown) at layer 0 over the
reduced test shape (kMlpM=8 x kMlpDModel=16, kMlpDFfn=32).  Closed-form
oracle for uniform input.
"""

from __future__ import annotations

import math

from tapid.bench.abi import DTYPE_F32
from tapid.bench.case import Case
from tapid.bench.session import DenseWeight


M = 8
D_MODEL = 16
D_FFN = 32
EXPERT = 1
TOL = 1e-4
EPS = 1.0e-6
SCALE = 1.0
W_GATE = 0.0625
W_UP = -0.03125
W_DOWN = 0.0625
TEST_INPUT_VALUE = 1.0


def _dense_weights(session):
    from models.model_assembly.qwen3_6_27b_dense.qwen27b import (
        QWEN27B_ROLE_MLP_GATE, QWEN27B_ROLE_MLP_DOWN,
        QWEN27B_ROLE_MLP_NORM_SCALE, QWEN27B_ROLE_MLP_UP,
    )
    import numpy as np

    out = [
        DenseWeight(0, QWEN27B_ROLE_MLP_NORM_SCALE,
                    np.full(D_MODEL, SCALE, dtype=np.float32)),
        DenseWeight(0, QWEN27B_ROLE_MLP_GATE,
                    np.full((D_MODEL, D_FFN), W_GATE, dtype=np.float32)),
        DenseWeight(0, QWEN27B_ROLE_MLP_UP,
                    np.full((D_MODEL, D_FFN), W_UP, dtype=np.float32)),
        DenseWeight(0, QWEN27B_ROLE_MLP_DOWN,
                    np.full((D_FFN, D_MODEL), W_DOWN, dtype=np.float32)),
    ]
    return out


def _setup(session) -> bool:
    weights = _dense_weights(session)
    for logical_id in range(session.active_device_count):
        session.bind_weights_from_host(logical_id, weights)
    return True


def _make_input(_case: Case):
    return [TEST_INPUT_VALUE] * (M * D_MODEL)


def _expect(_case: Case, submitted):
    v = float(submitted[0])
    norm = v / math.sqrt(v * v + EPS) * SCALE
    gate = D_MODEL * norm * W_GATE
    up = D_MODEL * norm * W_UP
    hidden = (gate / (1.0 + math.exp(-gate))) * up
    y = D_FFN * W_DOWN * hidden + v
    return [y] * (M * D_MODEL)


def build(_abi):
    return [
        Case(
            name="mlp",
            blurb="DenseWeight MLP: RmsNorm->GateUpSwiGLU(Wg,Wu)->DownAccum(Wd,residual)",
            nodes=["qwen27b_mlp_gate_test"],
            rows=M, cols=D_MODEL,
            expert_hint=EXPERT, tol=TOL,
            setup=_setup,
            make_input=_make_input,
            expect=_expect,
            ports_from="mlp",
        ),
    ]
