"""Reduced-width seven-stage GDN prefill over a shared numerical golden."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from tapid.phase5b.golden import read_case

from models.model_assembly.qwen3_6_27b_dense.qwen27b import (
    QWEN27B_ROLE_GDN_A_LOG,
    QWEN27B_ROLE_GDN_CONV,
    QWEN27B_ROLE_GDN_DT_BIAS,
    QWEN27B_ROLE_GDN_GATE_NORM,
    QWEN27B_ROLE_GDN_INPUT_BA,
    QWEN27B_ROLE_GDN_INPUT_QKVZ,
    QWEN27B_ROLE_GDN_NORM_SCALE,
    QWEN27B_ROLE_GDN_OUT,
)
from tapid.bench.case import Case
from tapid.bench.session import DenseWeight


ROWS = 257
HIDDEN = 128
EXPERT = 1
PACKED_ELEMENTS = 131072
KEY_HEADS, KEY_HEAD_DIM = 2, 16
VALUE_HEADS, VALUE_HEAD_DIM = 6, 16
CONV_WIDTH = 4
QKV = 2 * KEY_HEADS * KEY_HEAD_DIM + VALUE_HEADS * VALUE_HEAD_DIM
VALUE = VALUE_HEADS * VALUE_HEAD_DIM
GOLDEN_PATH = (
    Path(__file__).resolve().parents[4]
    / "tests/golden/tiny/gdn_prefill_e2e.tapidgold"
)


@lru_cache(maxsize=1)
def _golden():
    case = read_case(str(GOLDEN_PATH))
    if case["x"].shape != (ROWS, HIDDEN):
        raise ValueError(f"gdn golden x has shape {tuple(case['x'].shape)}")
    if case["expected"].shape != (ROWS, HIDDEN):
        raise ValueError(
            f"gdn golden expected has shape {tuple(case['expected'].shape)}"
        )
    packed_count = (case["packed_weights"].numel()
                    if hasattr(case["packed_weights"], "numel")
                    else case["packed_weights"].size)
    if packed_count != PACKED_ELEMENTS:
        raise ValueError("gdn golden packed weight allocation has the wrong size")
    return case


def _dense_weights(_abi, layer_idx: int = 0):
    import numpy as np

    packed = _golden()["packed_weights"]
    if hasattr(packed, "detach"):
        packed = packed.detach().cpu().numpy()
    flat = np.asarray(packed, dtype=np.float32).reshape(-1)

    sizes = [
        HIDDEN,
        HIDDEN * (QKV + VALUE),
        HIDDEN * (2 * VALUE_HEADS),
        QKV * CONV_WIDTH,
        VALUE_HEADS,
        VALUE_HEADS,
        VALUE_HEAD_DIM,
        VALUE * HIDDEN,
    ]
    shapes = [
        (HIDDEN,),
        (HIDDEN, QKV + VALUE),
        (HIDDEN, 2 * VALUE_HEADS),
        (QKV, CONV_WIDTH),
        (VALUE_HEADS,),
        (VALUE_HEADS,),
        (VALUE_HEAD_DIM,),
        (VALUE, HIDDEN),
    ]
    roles = [
        QWEN27B_ROLE_GDN_NORM_SCALE,
        QWEN27B_ROLE_GDN_INPUT_QKVZ,
        QWEN27B_ROLE_GDN_INPUT_BA,
        QWEN27B_ROLE_GDN_CONV,
        QWEN27B_ROLE_GDN_A_LOG,
        QWEN27B_ROLE_GDN_DT_BIAS,
        QWEN27B_ROLE_GDN_GATE_NORM,
        QWEN27B_ROLE_GDN_OUT,
    ]
    out = []
    offset = 0
    for size, shape, role in zip(sizes, shapes, roles):
        tensor = flat[offset:offset + size].reshape(shape)
        out.append(DenseWeight(layer_idx, role, tensor))
        offset += size
    if offset != 47388:
        raise ValueError(f"GDN DenseWeight layout used {offset}, expected 47388")
    return out


def _setup(session) -> bool:
    weights = _dense_weights(session.abi)
    for logical_id in range(session.active_device_count):
        session.bind_weights_from_host(logical_id, weights)
    return True


def _make_input(_case: Case):
    return _golden()["x"].reshape(-1).tolist()


def _expect(_case: Case, _submitted):
    return _golden()["expected"].reshape(-1).tolist()


def build(_abi):
    return [
        Case(
            name="gdn",
            blurb="GDN 7-stage reduced-width prefill against shared PyTorch golden",
            nodes=["qwen27b_gdn_e2e"],
            rows=ROWS,
            cols=HIDDEN,
            expert_hint=EXPERT,
            tol=3e-4,
            setup=_setup,
            make_input=_make_input,
            expect=_expect,
            ports_from="gdn",
        )
    ]
