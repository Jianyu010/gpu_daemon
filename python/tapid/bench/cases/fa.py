"""Reduced-width five-stage FullAttention prefill over a shared numerical golden."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from tapid.phase5b.golden import read_case

from ..abi import DTYPE_F32
from ..case import Case


ROWS = 257
HIDDEN = 128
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
    if case["packed_weights"].numel() != PACKED_ELEMENTS:
        raise ValueError("fa golden packed weight allocation has the wrong size")
    return case


def _setup(session) -> bool:
    import torch

    physical_gpu = session.gpu_ids[0]
    packed = _golden()["packed_weights"].to(
        device=f"cuda:{physical_gpu}", dtype=torch.float32
    )
    session.bind_expert_pool(0, packed, [EXPERT], [0], dtype=DTYPE_F32)
    return True


def _make_input(_case: Case):
    return _golden()["x"].reshape(-1).tolist()


def _expect(_case: Case, _submitted):
    return _golden()["expected"].reshape(-1).tolist()


def build(_abi):
    return [
        Case(
            name="fa",
            blurb="FA 5-stage reduced-width prefill against shared PyTorch golden",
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
