"""Reduced Qwen cadence: three GDN layers followed by one FullAttention layer."""

from tapid.bench.case import Case
from tapid.bench.pipeline import Node
from . import fa, gdn
from ._qwen27b_reference import ref_fa_prefill, ref_gdn_prefill
from .gdn_mlp_layer import _apply_mlp, _dense_weights as _mlp_dense_weights


ROWS, HIDDEN = gdn.ROWS, gdn.HIDDEN
GDN_LAYERS = (0, 1, 2)
FA_LAYER = 3


def _all_weights(abi):
    weights = []
    for layer_idx in GDN_LAYERS:
        weights.extend(gdn._dense_weights(abi, layer_idx))
        weights.extend(_mlp_dense_weights(abi, layer_idx))
    weights.extend(fa._dense_weights(abi, FA_LAYER))
    weights.extend(_mlp_dense_weights(abi, FA_LAYER))
    return weights


def _setup(session):
    weights = _all_weights(session.abi)
    for logical_id in range(session.active_device_count):
        session.bind_weights_from_host(logical_id, weights)
    return True


def _make_input(_case):
    return gdn._golden()["x"].reshape(-1).tolist()


def _expect(_case, submitted):
    from ._qwen27b_reference import as_numpy

    x = as_numpy(submitted).reshape(ROWS, HIDDEN)
    gdn_packed = gdn._golden()["packed_weights"]
    fa_packed = fa._golden()["packed_weights"]
    for _layer_idx in GDN_LAYERS:
        x = _apply_mlp(ref_gdn_prefill(x, gdn_packed))
    x = _apply_mlp(ref_fa_prefill(x, fa_packed))
    return x.reshape(-1).tolist()


def build(_abi):
    nodes = []
    for layer_idx in GDN_LAYERS:
        nodes.extend((Node("qwen27b_gdn_e2e", layer_idx),
                      Node("qwen27b_mlp_gdn_e2e", layer_idx)))
    nodes.extend((Node("qwen27b_fa_e2e", FA_LAYER),
                  Node("qwen27b_mlp_gdn_e2e", FA_LAYER)))
    return [Case(
        name="qwen27b_four_layer",
        blurb="four layers: 3x(GDN -> MLP) -> 1x(FullAttention -> MLP)",
        nodes=nodes, rows=ROWS, cols=HIDDEN, expert_hint=gdn.EXPERT, tol=5e-4,
        setup=_setup, make_input=_make_input, expect=_expect,
    )]
