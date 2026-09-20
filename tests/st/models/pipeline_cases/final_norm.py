"""Model-wide final RMSNorm (1-stage, full hidden width).

Mirrors the `final_norm` case in tests/st/models/sop_gate_test.cu: a 1-stage SOP over
qwen27b::node::FinalNorm with qwen27b::role::GdnNormScale bound at layer 0
over the production hidden width (qwen27b::kHidden = 5120).
"""

from __future__ import annotations

import math

from tapid.bench.abi import DTYPE_F32
from tapid.bench.case import Case
from tapid.bench.session import DenseWeight


ROWS = 8
HIDDEN = 5120
EXPERT = 1
TOL = 1e-4
EPS = 1.0e-6
SCALE = 1.0
TEST_INPUT_VALUE = 1.0


def _dense_weights(session):
    from models.model_assembly.qwen3_6_27b_dense.qwen27b import QWEN27B_ROLE_GDN_NORM_SCALE
    import numpy as np

    return [
        DenseWeight(0, QWEN27B_ROLE_GDN_NORM_SCALE,
                    np.full(HIDDEN, SCALE, dtype=np.float32)),
    ]


def _setup(session) -> bool:
    weights = _dense_weights(session)
    for logical_id in range(session.active_device_count):
        session.bind_weights_from_host(logical_id, weights)
    return True


def _make_input(_case: Case):
    return [TEST_INPUT_VALUE] * (ROWS * HIDDEN)


def _expect(_case: Case, submitted):
    v = float(submitted[0])
    norm = v / math.sqrt(v * v + EPS) * SCALE
    return [norm] * (ROWS * HIDDEN)


def build(_abi):
    return [
        Case(
            name="final_norm",
            blurb="model-wide final RMSNorm (1-stage, full hidden width)",
            nodes=["qwen27b_final_norm"],
            rows=ROWS, cols=HIDDEN,
            expert_hint=EXPERT, tol=TOL,
            setup=_setup,
            make_input=_make_input,
            expect=_expect,
            ports_from="final_norm",
        ),
    ]
