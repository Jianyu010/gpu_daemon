import numpy as np

from models.model_assembly.qwen3_6_27b_dense import qwen27b as Q
from pipeline_cases import fa, gdn
from pipeline_cases._qwen27b_reference import ref_fa_prefill, ref_gdn_prefill
from pipeline_cases.qwen27b_four_layer import (
    FA_LAYER, GDN_LAYERS, HIDDEN, ROWS, _all_weights, build,
)
from tapid.bench.pipeline import Node


def _numpy(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=np.float32)


def test_numpy_mixer_references_match_the_committed_single_layer_goldens():
    gdn_golden = gdn._golden()
    fa_golden = fa._golden()
    gdn_diff = np.max(np.abs(
        ref_gdn_prefill(gdn_golden["x"], gdn_golden["packed_weights"]) -
        _numpy(gdn_golden["expected"])
    ))
    fa_diff = np.max(np.abs(
        ref_fa_prefill(fa_golden["x"], fa_golden["packed_weights"]) -
        _numpy(fa_golden["expected"])
    ))
    assert gdn_diff <= 2.0e-6
    assert fa_diff <= 2.0e-6


def test_four_layer_case_has_eight_steps_with_shared_per_layer_indices():
    case = build({})[0]
    assert case.nodes == [
        Node("qwen27b_gdn_e2e", 0), Node("qwen27b_mlp_gdn_e2e", 0),
        Node("qwen27b_gdn_e2e", 1), Node("qwen27b_mlp_gdn_e2e", 1),
        Node("qwen27b_gdn_e2e", 2), Node("qwen27b_mlp_gdn_e2e", 2),
        Node("qwen27b_fa_e2e", 3), Node("qwen27b_mlp_gdn_e2e", 3),
    ]
    assert GDN_LAYERS == (0, 1, 2)
    assert FA_LAYER == 3


def test_four_layer_bundle_has_unique_layer_role_pairs():
    roles = (
        Q.QWEN27B_ROLE_NORM_SCALE, Q.QWEN27B_ROLE_ATTN_Q,
        Q.QWEN27B_ROLE_ATTN_K, Q.QWEN27B_ROLE_ATTN_V,
        Q.QWEN27B_ROLE_ATTN_Q_NORM, Q.QWEN27B_ROLE_ATTN_K_NORM,
        Q.QWEN27B_ROLE_ATTN_O, Q.QWEN27B_ROLE_MLP_NORM_SCALE,
        Q.QWEN27B_ROLE_MLP_GATE, Q.QWEN27B_ROLE_MLP_UP,
        Q.QWEN27B_ROLE_MLP_DOWN, Q.QWEN27B_ROLE_GDN_NORM_SCALE,
        Q.QWEN27B_ROLE_GDN_INPUT_QKVZ, Q.QWEN27B_ROLE_GDN_INPUT_BA,
        Q.QWEN27B_ROLE_GDN_CONV, Q.QWEN27B_ROLE_GDN_A_LOG,
        Q.QWEN27B_ROLE_GDN_DT_BIAS, Q.QWEN27B_ROLE_GDN_GATE_NORM,
        Q.QWEN27B_ROLE_GDN_OUT,
    )
    weights = _all_weights({})
    keys = {(weight.layer_idx, weight.role, weight.shard_id) for weight in weights}

    assert len(weights) == 47
    assert len(keys) == 47
    assert {weight.role for weight in weights} == set(roles)
    assert {weight.layer_idx for weight in weights} == {0, 1, 2, 3}


def test_four_layer_oracle_consumes_the_submitted_activation():
    case = build({})[0]
    original = np.asarray(case.make_input(case), dtype=np.float32)
    changed = original.copy()
    changed[17] += np.float32(0.02)
    want = np.asarray(case.expect(case, original), dtype=np.float32)
    changed_want = np.asarray(case.expect(case, changed), dtype=np.float32)

    assert want.shape == changed_want.shape == (ROWS * HIDDEN,)
    assert np.isfinite(want).all()
    assert np.max(np.abs(want - changed_want)) > 1.0e-4
