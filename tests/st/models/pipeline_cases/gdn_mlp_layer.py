"""One reduced-width Qwen layer: GDN mixer followed by dense MLP."""

from functools import lru_cache
from models.model_assembly.qwen3_6_27b_dense.qwen27b import (
    QWEN27B_ROLE_MLP_DOWN, QWEN27B_ROLE_MLP_GATE,
    QWEN27B_ROLE_MLP_NORM_SCALE, QWEN27B_ROLE_MLP_UP)
from tapid.bench.case import Case
from tapid.bench.pipeline import Node
from tapid.bench.session import DenseWeight
from . import gdn

ROWS, HIDDEN, D_FFN, LAYER = gdn.ROWS, gdn.HIDDEN, 256, 0


@lru_cache(maxsize=1)
def _mlp_weights():
    import numpy as np
    idx = np.arange(HIDDEN)
    scale = (0.9 + 0.2 * (idx % 17) / 16.0).astype(np.float32)
    gate = np.zeros((HIDDEN, D_FFN), dtype=np.float32)
    up = np.zeros((HIDDEN, D_FFN), dtype=np.float32)
    down = np.zeros((D_FFN, HIDDEN), dtype=np.float32)
    gate[idx, idx] = (0.30 + 0.01 * (idx % 5)).astype(np.float32)
    up[idx, idx] = (0.50 - 0.01 * (idx % 7)).astype(np.float32)
    down[idx, idx] = (0.20 + 0.005 * (idx % 3)).astype(np.float32)
    gate[idx, idx + HIDDEN] = (-0.22 + 0.01 * (idx % 4)).astype(np.float32)
    up[idx, idx + HIDDEN] = (0.27 + 0.01 * (idx % 6)).astype(np.float32)
    down[idx + HIDDEN, idx] = (-0.16 + 0.004 * (idx % 5)).astype(np.float32)
    return scale, gate, up, down


def _dense_weights(_abi, layer_idx=LAYER):
    scale, gate, up, down = _mlp_weights()
    return [
        DenseWeight(layer_idx, QWEN27B_ROLE_MLP_NORM_SCALE, scale),
        DenseWeight(layer_idx, QWEN27B_ROLE_MLP_GATE, gate),
        DenseWeight(layer_idx, QWEN27B_ROLE_MLP_UP, up),
        DenseWeight(layer_idx, QWEN27B_ROLE_MLP_DOWN, down),
    ]


def _setup(session):
    weights = gdn._dense_weights(session.abi, LAYER) + _dense_weights(session.abi)
    for logical_id in range(session.active_device_count):
        session.bind_weights_from_host(logical_id, weights)
    return True


def _make_input(_case):
    return gdn._golden()["x"].reshape(-1).tolist()


def _apply_mlp(residual):
    import numpy as np

    if hasattr(residual, "detach"):
        residual = residual.detach().cpu().numpy()
    residual = np.asarray(residual, dtype=np.float32)
    scale, gate_w, up_w, down_w = _mlp_weights()
    mean_sq = np.mean(residual * residual, axis=1, keepdims=True, dtype=np.float32)
    norm = residual * (np.float32(1.0) /
                       np.sqrt(mean_sq + np.float32(1.0e-6))) * scale
    gate, up = norm @ gate_w, norm @ up_w
    hidden = (gate / (np.float32(1.0) + np.exp(-gate))) * up
    return (hidden @ down_w + residual).astype(np.float32)


def _expect(_case, _submitted):
    return _apply_mlp(gdn._golden()["expected"]).reshape(-1).tolist()


def build(_abi):
    return [Case(
        name="gdn_mlp_layer",
        blurb="one layer: GDN -> RmsNorm -> GateUpSwiGLU -> DownAccum",
        nodes=[Node("qwen27b_gdn_e2e", LAYER),
               Node("qwen27b_mlp_gdn_e2e", LAYER)],
        rows=ROWS, cols=HIDDEN, expert_hint=gdn.EXPERT, tol=5e-4,
        setup=_setup, make_input=_make_input, expect=_expect,
    )]
