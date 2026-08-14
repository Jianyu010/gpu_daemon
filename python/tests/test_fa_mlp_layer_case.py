from tapid.bench import abi as A
from tapid.bench.cases import fa
from tapid.bench.cases.fa_mlp_layer import HIDDEN, LAYER, ROWS, build
from tapid.bench.cases.gdn_mlp_layer import _dense_weights as _mlp_dense_weights
from tapid.bench.pipeline import Node


def test_full_attention_layer_composes_mixer_and_mlp_at_layer_three():
    case = build({})[0]
    assert case.name == "fa_mlp_layer"
    assert (case.rows, case.cols) == (ROWS, HIDDEN) == (257, 128)
    assert case.nodes == [Node("qwen27b_fa_e2e", 3),
                          Node("qwen27b_mlp_gdn_e2e", 3)]


def test_full_attention_layer_oracle_includes_the_mlp_residual_branch():
    case = build({})[0]
    got = case.expect(case, None)
    residual = fa._golden()["expected"].reshape(-1).tolist()
    assert len(got) == ROWS * HIDDEN
    assert max(abs(a - b) for a, b in zip(got, residual)) > 1.0e-3


def test_full_attention_layer_binds_eleven_disjoint_roles_at_one_layer():
    role_indices = (
        A.WEIGHT_ROLE_NORM_SCALE,
        A.WEIGHT_ROLE_ATTN_Q,
        A.WEIGHT_ROLE_ATTN_K,
        A.WEIGHT_ROLE_ATTN_V,
        A.WEIGHT_ROLE_ATTN_Q_NORM,
        A.WEIGHT_ROLE_ATTN_K_NORM,
        A.WEIGHT_ROLE_ATTN_O,
        A.WEIGHT_ROLE_MLP_NORM_SCALE,
        A.WEIGHT_ROLE_MLP_GATE,
        A.WEIGHT_ROLE_MLP_UP,
        A.WEIGHT_ROLE_MLP_DOWN,
    )
    abi = {index: 100 + offset for offset, index in enumerate(role_indices)}
    weights = fa._dense_weights(abi, LAYER) + _mlp_dense_weights(abi, LAYER)

    assert len(weights) == 11
    assert len({weight.role for weight in weights}) == 11
    assert {weight.layer_idx for weight in weights} == {3}
