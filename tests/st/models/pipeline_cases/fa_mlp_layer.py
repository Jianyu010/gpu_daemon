"""One reduced-width Qwen full-attention layer followed by its dense MLP."""

from tapid.bench.case import Case
from tapid.bench.pipeline import Node
from . import fa
from .gdn_mlp_layer import _apply_mlp, _dense_weights as _mlp_dense_weights


ROWS, HIDDEN, LAYER = fa.ROWS, fa.HIDDEN, 3


def _setup(session):
    weights = (fa._dense_weights(session.abi, LAYER) +
               _mlp_dense_weights(session.abi, LAYER))
    for logical_id in range(session.active_device_count):
        session.bind_weights_from_host(logical_id, weights)
    return True


def _make_input(_case):
    return fa._golden()["x"].reshape(-1).tolist()


def _expect(_case, _submitted):
    return _apply_mlp(fa._golden()["expected"]).reshape(-1).tolist()


def build(_abi):
    return [Case(
        name="fa_mlp_layer",
        blurb="one layer: FullAttention -> RmsNorm -> GateUpSwiGLU -> DownAccum",
        nodes=[Node("qwen27b_fa_e2e", LAYER),
               Node("qwen27b_mlp_gdn_e2e", LAYER)],
        rows=ROWS, cols=HIDDEN, expert_hint=fa.EXPERT, tol=5e-4,
        setup=_setup, make_input=_make_input, expect=_expect,
    )]
