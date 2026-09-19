"""The full 64-layer Qwen cadence: 16x (3 GDN layers -> 1 FullAttention layer).

This is the whole-model reduced-width FP32 prefill gate. Unlike the four-layer
case, 64 layers cannot be written as flat Node entries -- that needs 128 steps
against a MAX_PROGRAM_SECTIONS x MAX_SECTION_STEPS budget of 21. It is folded
into a REPEAT section instead (Direction 1, issue #111): the 8-step cadence body

    [GDN, MLP, GDN, MLP, GDN, MLP, FA, MLP]

carries per-step layer_delta {0,0,1,1,2,2,3,3} and is repeated 15 times with
stride 4 (layers 0..59), with the final group (layers 60..63) written explicitly
as a flat tail so the terminal flag lands on a single step.
"""

from tapid.bench.case import Case
from tapid.bench.pipeline import Node, Repeat
from . import fa, gdn
from ._qwen27b_reference import ref_fa_prefill, ref_gdn_prefill
from .gdn_mlp_layer import _apply_mlp, _dense_weights as _mlp_dense_weights


ROWS, HIDDEN = gdn.ROWS, gdn.HIDDEN
NUM_LAYERS = 64
FULL_ATTN_INTERVAL = 4


def _is_full_attention(layer_idx: int) -> bool:
    return (layer_idx + 1) % FULL_ATTN_INTERVAL == 0


GDN_LAYERS = tuple(i for i in range(NUM_LAYERS) if not _is_full_attention(i))
FA_LAYERS = tuple(i for i in range(NUM_LAYERS) if _is_full_attention(i))

# One cadence group: 3 GDN layers (delta 0,1,2) then 1 FullAttention layer (delta 3).
_GROUP = (
    Node("qwen27b_gdn_e2e", 0, delta=0),
    Node("qwen27b_mlp_gdn_e2e", 0, delta=0),
    Node("qwen27b_gdn_e2e", 0, delta=1),
    Node("qwen27b_mlp_gdn_e2e", 0, delta=1),
    Node("qwen27b_gdn_e2e", 0, delta=2),
    Node("qwen27b_mlp_gdn_e2e", 0, delta=2),
    Node("qwen27b_fa_e2e", 0, delta=3),
    Node("qwen27b_mlp_gdn_e2e", 0, delta=3),
)

# The 16th group, written flat so the terminal flag lands on layer 63's MLP.
_TAIL = (
    Node("qwen27b_gdn_e2e", 60),
    Node("qwen27b_mlp_gdn_e2e", 60),
    Node("qwen27b_gdn_e2e", 61),
    Node("qwen27b_mlp_gdn_e2e", 61),
    Node("qwen27b_gdn_e2e", 62),
    Node("qwen27b_mlp_gdn_e2e", 62),
    Node("qwen27b_fa_e2e", 63),
    Node("qwen27b_mlp_gdn_e2e", 63),
)


def _all_weights(abi):
    weights = []
    for layer_idx in GDN_LAYERS:
        weights.extend(gdn._dense_weights(abi, layer_idx))
        weights.extend(_mlp_dense_weights(abi, layer_idx))
    for layer_idx in FA_LAYERS:
        weights.extend(fa._dense_weights(abi, layer_idx))
        weights.extend(_mlp_dense_weights(abi, layer_idx))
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
    for layer_idx in range(NUM_LAYERS):
        if _is_full_attention(layer_idx):
            x = _apply_mlp(ref_fa_prefill(x, fa_packed))
        else:
            x = _apply_mlp(ref_gdn_prefill(x, gdn_packed))
    return x.reshape(-1).tolist()


def build(_abi):
    nodes = [Repeat(_GROUP, count=15, stride=4, base=0), *_TAIL]
    # tol=1e-2 (not 1e-3): 64 layers accumulate FP32 drift; the GPU run measures
    # max|err| ~8.2e-3, vs 5e-4 for the 4-layer gate (roughly linear in depth).
    return [Case(
        name="qwen27b_sixty_four_layer",
        blurb="64 layers: 16x (3x(GDN -> MLP) -> 1x(FullAttention -> MLP))",
        nodes=nodes, rows=ROWS, cols=HIDDEN, expert_hint=gdn.EXPERT, tol=1e-2,
        setup=_setup, make_input=_make_input, expect=_expect,
    )]
