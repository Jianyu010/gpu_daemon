"""Reduced-width five-stage FullAttention prefill over a shared numerical golden."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from tapid.phase5b.golden import read_case

from ..abi import (
    WEIGHT_ROLE_ATTN_K,
    WEIGHT_ROLE_ATTN_K_NORM,
    WEIGHT_ROLE_ATTN_O,
    WEIGHT_ROLE_ATTN_Q,
    WEIGHT_ROLE_ATTN_Q_NORM,
    WEIGHT_ROLE_ATTN_V,
    WEIGHT_ROLE_NORM_SCALE,
)
from ..case import Case
from ..session import DenseWeight


ROWS = 257
HIDDEN = 128
NQ, NKV, HEAD_DIM = 6, 2, 32
Q_DIM, KV_DIM = NQ * HEAD_DIM, NKV * HEAD_DIM
EXPERT = 1
PACKED_ELEMENTS = 131072
GOLDEN_PATH = (
    Path(__file__).resolve().parents[4]
    / "golden/tiny/fa_prefill_e2e.tapidgold"
)


@lru_cache(maxsize=1)
def _golden():
    case = read_case(str(GOLDEN_PATH))
    if case["x"].shape != (ROWS, HIDDEN):
        raise ValueError(f"fa golden x has shape {tuple(case['x'].shape)}")
    if case["expected"].shape != (ROWS, HIDDEN):
        raise ValueError(
            f"fa golden expected has shape {tuple(case['expected'].shape)}"
        )
    packed = case["packed_weights"]
    packed_count = (packed.numel() if hasattr(packed, "numel")
                    else packed.size)
    if packed_count != PACKED_ELEMENTS:
        raise ValueError("fa golden packed weight allocation has the wrong size")
    return case


def _dense_weights(abi, layer_idx: int = 0):
    import numpy as np

    packed = _golden()["packed_weights"]
    if hasattr(packed, "detach"):
        packed = packed.detach().cpu().numpy()
    flat = np.asarray(packed, dtype=np.float32).reshape(-1)

    sizes = [
        HIDDEN,
        HIDDEN * (2 * Q_DIM),
        HIDDEN * KV_DIM,
        HIDDEN * KV_DIM,
        HEAD_DIM,
        HEAD_DIM,
        Q_DIM * HIDDEN,
    ]
    shapes = [
        (HIDDEN,),
        (HIDDEN, 2 * Q_DIM),
        (HIDDEN, KV_DIM),
        (HIDDEN, KV_DIM),
        (HEAD_DIM,),
        (HEAD_DIM,),
        (Q_DIM, HIDDEN),
    ]
    role_indices = [
        WEIGHT_ROLE_NORM_SCALE,
        WEIGHT_ROLE_ATTN_Q,
        WEIGHT_ROLE_ATTN_K,
        WEIGHT_ROLE_ATTN_V,
        WEIGHT_ROLE_ATTN_Q_NORM,
        WEIGHT_ROLE_ATTN_K_NORM,
        WEIGHT_ROLE_ATTN_O,
    ]
    out = []
    offset = 0
    for size, shape, role_index in zip(sizes, shapes, role_indices):
        tensor = flat[offset:offset + size].reshape(shape)
        out.append(DenseWeight(layer_idx, abi[role_index], tensor))
        offset += size
    if offset != 90304:
        raise ValueError(f"FA DenseWeight layout used {offset}, expected 90304")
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
            name="fa",
            blurb="DenseWeight FA 5-stage reduced-width prefill against shared PyTorch golden",
            nodes=["qwen27b_fa_e2e"],
            rows=ROWS,
            cols=HIDDEN,
            expert_hint=EXPERT,
            tol=3e-4,
            setup=_setup,
            make_input=_make_input,
            expect=_expect,
            ports_from="fa",
        )
    ]
