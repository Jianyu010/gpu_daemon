from models.model_assembly.qwen3_6_27b_dense import qwen27b as Q
from pipeline_cases import gdn
from pipeline_cases.gdn_mlp_layer import HIDDEN, ROWS, build, _dense_weights
from tapid.bench.pipeline import Node
from tapid.bench.session import Session


def test_one_layer_case_composes_gdn_and_mlp_at_the_same_layer():
    case = build({})[0]
    assert case.name == "gdn_mlp_layer"
    assert (case.rows, case.cols) == (ROWS, HIDDEN) == (257, 128)
    assert case.nodes == [Node("qwen27b_gdn_e2e", 0),
                          Node("qwen27b_mlp_gdn_e2e", 0)]


def test_one_layer_oracle_is_not_just_the_gdn_residual():
    case = build({})[0]
    got = case.expect(case, None)
    residual = gdn._golden()["expected"].reshape(-1).tolist()
    assert len(got) == ROWS * HIDDEN
    assert max(abs(a - b) for a, b in zip(got, residual)) > 1.0e-3


def test_one_layer_binds_disjoint_gdn_and_mlp_roles():
    roles = (
        Q.QWEN27B_ROLE_MLP_GATE,
        Q.QWEN27B_ROLE_MLP_UP,
        Q.QWEN27B_ROLE_MLP_DOWN,
        Q.QWEN27B_ROLE_MLP_NORM_SCALE,
        Q.QWEN27B_ROLE_GDN_NORM_SCALE,
        Q.QWEN27B_ROLE_GDN_INPUT_QKVZ,
        Q.QWEN27B_ROLE_GDN_INPUT_BA,
        Q.QWEN27B_ROLE_GDN_CONV,
        Q.QWEN27B_ROLE_GDN_A_LOG,
        Q.QWEN27B_ROLE_GDN_DT_BIAS,
        Q.QWEN27B_ROLE_GDN_GATE_NORM,
        Q.QWEN27B_ROLE_GDN_OUT,
    )
    weights = gdn._dense_weights({}) + _dense_weights({})

    assert len(weights) == 12
    assert {weight.role for weight in weights} == set(roles)
    assert {weight.layer_idx for weight in weights} == {0}


def test_session_exposes_only_the_current_denseweight_bind_vocabulary():
    assert hasattr(Session, "bind_weights_from_host")
    assert not hasattr(Session, "install_dense_weights")
    assert not hasattr(Session, "upload_expert_pool")
