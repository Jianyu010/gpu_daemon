from tapid.bench import abi as A
from tapid.bench.cases import gdn
from tapid.bench.cases.gdn_mlp_layer import HIDDEN, ROWS, build, _dense_weights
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
    role_indices = (
        A.WEIGHT_ROLE_MLP_GATE,
        A.WEIGHT_ROLE_MLP_UP,
        A.WEIGHT_ROLE_MLP_DOWN,
        A.WEIGHT_ROLE_MLP_NORM_SCALE,
        A.WEIGHT_ROLE_GDN_NORM_SCALE,
        A.WEIGHT_ROLE_GDN_INPUT_QKVZ,
        A.WEIGHT_ROLE_GDN_INPUT_BA,
        A.WEIGHT_ROLE_GDN_CONV,
        A.WEIGHT_ROLE_GDN_A_LOG,
        A.WEIGHT_ROLE_GDN_DT_BIAS,
        A.WEIGHT_ROLE_GDN_GATE_NORM,
        A.WEIGHT_ROLE_GDN_OUT,
    )
    abi = {index: 100 + offset for offset, index in enumerate(role_indices)}
    weights = gdn._dense_weights(abi) + _dense_weights(abi)

    assert len(weights) == 12
    assert len({weight.role for weight in weights}) == 12
    assert {weight.layer_idx for weight in weights} == {0}


def test_session_exposes_only_the_current_denseweight_bind_vocabulary():
    assert hasattr(Session, "bind_weights_from_host")
    assert not hasattr(Session, "install_dense_weights")
    assert not hasattr(Session, "upload_expert_pool")
