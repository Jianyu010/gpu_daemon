from tapid.bench import abi as A
from tapid.bench.pipeline import Node, Pipeline


class FakeAbi:
    def __init__(self):
        self.values = [0] * 31
        self.values[A.MAX_PROGRAM_SECTIONS] = 2
        self.values[A.MAX_SECTION_STEPS] = 4
        self.values[A.MAX_PROGRAM_STEPS] = 512
        self.values[A.STEP_FLAG_TERMINAL] = 1
        self.values[A.STEP_FLAG_TERMINAL_META] = 2
        section = A._section_type(4)
        self.SetProgramPayload = A._payload_type(section, 2)

    def __getitem__(self, index):
        return self.values[index]

    def registry(self):
        return [("Sop", 41, "qwen27b_gdn_e2e"),
                ("Sop", 42, "qwen27b_mlp_gdn_e2e"),
                ("Sop", 47, "qwen27b_gdn_e2e_bf16"),
                ("Sop", 49, "qwen27b_mlp_gdn_e2e_bf16")]


def test_explicit_nodes_can_share_one_transformer_layer():
    payload = Pipeline([Node("qwen27b_gdn_e2e", 7),
                        Node("qwen27b_mlp_gdn_e2e", 7)], FakeAbi()).payload()
    assert payload.sections[0].steps[0].node_kind == 41
    assert payload.sections[0].steps[1].node_kind == 42
    assert payload.sections[0].steps[0].layer_idx == 7
    assert payload.sections[0].steps[1].layer_idx == 7


def test_bare_nodes_keep_position_as_legacy_layer_idx():
    payload = Pipeline(["qwen27b_gdn_e2e", "qwen27b_mlp_gdn_e2e"],
                       FakeAbi()).payload()
    assert payload.sections[0].steps[0].layer_idx == 0
    assert payload.sections[0].steps[1].layer_idx == 1


def test_terminal_step_keeps_semantic_marks():
    payload = Pipeline(
        [Node("qwen27b_gdn_e2e", 7, marks=0x08)], FakeAbi()).payload()
    flags = payload.sections[0].steps[0].flags
    assert flags & 0x08
    assert flags & A.STEP_FLAG_TERMINAL
    assert flags & A.STEP_FLAG_TERMINAL_META


def test_bf16_pipeline_selects_dtype_specific_sops():
    pipeline = Pipeline([Node("qwen27b_gdn_e2e", 7),
                         Node("qwen27b_mlp_gdn_e2e", 7)],
                        FakeAbi(), A.DTYPE_BF16)

    assert pipeline.names == ["qwen27b_gdn_e2e_bf16",
                              "qwen27b_mlp_gdn_e2e_bf16"]
    assert pipeline.kinds == [47, 49]
