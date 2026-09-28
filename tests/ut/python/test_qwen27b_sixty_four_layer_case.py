import numpy as np

from tapid.bench import abi as A
from models.model_assembly.qwen3_6_27b_dense import qwen27b as Q
from pipeline_cases import fa, gdn
from pipeline_cases._qwen27b_reference import ref_fa_prefill, ref_gdn_prefill
from pipeline_cases.qwen27b_sixty_four_layer import (
    FA_LAYERS, GDN_LAYERS, HIDDEN, NUM_LAYERS, ROWS, _all_weights, build,
)
from tapid.bench.pipeline import Node, Pipeline, Repeat


def _numpy(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=np.float32)


class _FakeAbi:
    """Minimal abi double for the dense 27B case (8-step GDN:FA cadence group).

    Uses MAX_SECTION_STEPS=8 because this case's cadence is 8 steps, not because
    the compiled binary is capped at 8 (issue #188 raises it to 32 for the MoE).
    """

    def __init__(self):
        self.values = [0] * 31
        self.values[A.MAX_PROGRAM_SECTIONS] = 3
        self.values[A.MAX_SECTION_STEPS] = 8
        self.values[A.MAX_PROGRAM_STEPS] = 512
        self.values[A.STEP_FLAG_TERMINAL] = 1
        self.values[A.STEP_FLAG_TERMINAL_META] = 2
        section = A._section_type(8)
        self.SetProgramPayload = A._payload_type(section, 3)

    def __getitem__(self, index):
        return self.values[index]

    def registry(self):
        return [("Sop", 41, "qwen27b_gdn_e2e"),
                ("Sop", 42, "qwen27b_mlp_gdn_e2e"),
                ("Sop", 43, "qwen27b_fa_e2e")]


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


def test_sixty_four_layer_case_folds_15_groups_plus_a_flat_tail():
    case = build({})[0]
    nodes = case.nodes
    assert len(nodes) == 9                       # 1 Repeat + 8 flat tail nodes

    repeat = nodes[0]
    assert isinstance(repeat, Repeat)
    assert repeat.count == 15
    assert repeat.stride == 4
    assert repeat.base == 0
    assert len(repeat.body) == 8
    assert [n.kind for n in repeat.body] == [
        "qwen27b_gdn_e2e", "qwen27b_mlp_gdn_e2e",
        "qwen27b_gdn_e2e", "qwen27b_mlp_gdn_e2e",
        "qwen27b_gdn_e2e", "qwen27b_mlp_gdn_e2e",
        "qwen27b_fa_e2e", "qwen27b_mlp_gdn_e2e",
    ]
    assert [n.delta for n in repeat.body] == [0, 0, 1, 1, 2, 2, 3, 3]

    tail = nodes[1:]
    assert [n.layer_idx for n in tail] == [60, 60, 61, 61, 62, 62, 63, 63]
    assert [n.kind for n in tail] == [
        "qwen27b_gdn_e2e", "qwen27b_mlp_gdn_e2e",
        "qwen27b_gdn_e2e", "qwen27b_mlp_gdn_e2e",
        "qwen27b_gdn_e2e", "qwen27b_mlp_gdn_e2e",
        "qwen27b_fa_e2e", "qwen27b_mlp_gdn_e2e",
    ]

    assert NUM_LAYERS == 64
    assert len(GDN_LAYERS) == 48
    assert len(FA_LAYERS) == 16


def test_sixty_four_layer_bundle_has_unique_layer_role_pairs():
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

    assert len(weights) == 752   # 48 GDN x 12 + 16 FA x 11
    assert len(keys) == 752
    assert {weight.role for weight in weights} == set(roles)
    assert {weight.layer_idx for weight in weights} == set(range(64))


def test_sixty_four_layer_payload_uses_a_repeat_section():
    case = build({})[0]
    payload = Pipeline(case.nodes, _FakeAbi()).payload()

    assert payload.n_sections == 2
    sec0 = payload.sections[0]
    assert sec0.tag == A.SECTION_REPEAT
    assert sec0.n_steps == 8
    assert sec0.count == 15
    assert sec0.layer_stride == 4
    assert sec0.base_layer == 0
    assert [sec0.steps[i].layer_delta for i in range(8)] == [0, 0, 1, 1, 2, 2, 3, 3]
    assert [sec0.steps[i].node_kind for i in range(8)] == [41, 42, 41, 42, 41, 42, 43, 42]

    sec1 = payload.sections[1]
    assert sec1.tag == A.SECTION_FLAT
    assert sec1.n_steps == 8
    assert [sec1.steps[i].layer_idx for i in range(8)] == [60, 60, 61, 61, 62, 62, 63, 63]
    assert sec1.steps[7].flags == (1 | 2)      # TERMINAL | TERMINAL_META


def test_sixty_four_layer_oracle_consumes_the_submitted_activation():
    case = build({})[0]
    original = np.asarray(case.make_input(case), dtype=np.float32)
    changed = original.copy()
    changed[17] += np.float32(0.02)
    want = np.asarray(case.expect(case, original), dtype=np.float32)
    changed_want = np.asarray(case.expect(case, changed), dtype=np.float32)

    assert want.shape == changed_want.shape == (ROWS * HIDDEN,)
    assert np.isfinite(want).all()
    assert np.max(np.abs(want - changed_want)) > 1.0e-4
