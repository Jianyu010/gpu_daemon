from models.model_assembly.qwen3_6_27b_dense import qwen27b as Q
from pipeline_cases import fa
from pipeline_cases.fa_mlp_layer import HIDDEN, LAYER, ROWS, build
from pipeline_cases.gdn_mlp_layer import _dense_weights as _mlp_dense_weights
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
    roles = (
        Q.QWEN27B_ROLE_NORM_SCALE,
        Q.QWEN27B_ROLE_ATTN_Q,
        Q.QWEN27B_ROLE_ATTN_K,
        Q.QWEN27B_ROLE_ATTN_V,
        Q.QWEN27B_ROLE_ATTN_Q_NORM,
        Q.QWEN27B_ROLE_ATTN_K_NORM,
        Q.QWEN27B_ROLE_ATTN_O,
        Q.QWEN27B_ROLE_MLP_NORM_SCALE,
        Q.QWEN27B_ROLE_MLP_GATE,
        Q.QWEN27B_ROLE_MLP_UP,
        Q.QWEN27B_ROLE_MLP_DOWN,
    )
    weights = fa._dense_weights({}, LAYER) + _mlp_dense_weights({}, LAYER)

    assert len(weights) == 11
    assert {weight.role for weight in weights} == set(roles)
    assert {weight.layer_idx for weight in weights} == {3}
