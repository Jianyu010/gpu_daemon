from tapid.bench import abi as A

from models.model_assembly.qwen3_5_122b_moe import loader
from models.model_assembly.qwen3_5_122b_moe.loader import (
    EP_DISPATCH_MARK,
    EP_RETURN_MARK,
    NUM_EXPERTS,
    NUM_LAYERS,
    HIDDEN,
    MOE_INTERMEDIATE,
    SHARED_INTERMEDIATE,
    SHARED_EXPERT_ID,
)


class FakeAbi:
    def __init__(self):
        self.values = [0] * 31
        self.values[A.MAX_PROGRAM_SECTIONS] = 4
        self.values[A.MAX_SECTION_STEPS] = 4
        self.values[A.MAX_PROGRAM_STEPS] = 512
        self.values[A.STEP_FLAG_TERMINAL] = 1
        self.values[A.STEP_FLAG_TERMINAL_META] = 2
        section = A._section_type(4)
        self.SetProgramPayload = A._payload_type(section, 4)

    def __getitem__(self, index):
        return self.values[index]

    def registry(self):
        return [
            ("Sop", 80, "qwen35_122b_router_topk"),
            ("Sop", 81, "qwen35_122b_moe_expert"),
            ("Sop", 85, "qwen35_122b_gdn_mixer"),
            ("Sop", 86, "qwen35_122b_fa_mixer"),
            ("Sop", 87, "qwen35_122b_final_norm"),
        ]


def _unrolled_steps(payload):
    """(kind, flags, layer) per unrolled step, in execution order.

    A REPEAT section's device unroll emits its whole body once per count with
    layer_idx = base + r*stride + delta (the payload stores a 0 placeholder);
    a FLAT section has explicit layer_idx and count == 1."""
    steps = []
    for si in range(payload.n_sections):
        s = payload.sections[si]
        body = [(s.steps[i].node_kind, s.steps[i].flags, s.steps[i].layer_idx)
                for i in range(s.n_steps)]
        steps.extend(body * (s.count if s.tag == A.SECTION_REPEAT else 1))
    return steps


def test_pipeline_has_13_logical_steps_and_ep_marks():
    pipeline = loader.ep_pipeline(FakeAbi())
    assert pipeline._n_steps == 13
    assert [n for n in pipeline.names] == [
        "qwen35_122b_gdn_mixer", "qwen35_122b_router_topk",
        "qwen35_122b_moe_expert",          # repeat body
        "qwen35_122b_fa_mixer", "qwen35_122b_router_topk",
        "qwen35_122b_moe_expert", "qwen35_122b_final_norm",
    ]
    payload = pipeline.payload()
    # Unroll the sections into one (kind, marks) list. A REPEAT section records
    # its body once with a `count`; a FLAT section has `count == 1`.
    steps = []
    for si in range(payload.n_sections):
        s = payload.sections[si]
        for i in range(s.n_steps):
            steps.extend([(s.steps[i].node_kind, s.steps[i].flags)] * s.count)
    # One physical-flat view: mixer/router/expert per layer, final_norm tail.
    kinds = [k for k, _ in steps]
    assert kinds.count(85) == 3   # three GDN mixers
    assert kinds.count(86) == 1   # one FA mixer
    assert kinds.count(80) == 4   # four routers
    assert kinds.count(81) == 4   # four experts
    assert kinds.count(87) == 1   # final norm
    routers = [f for k, f in steps if k == 80]
    experts = [f for k, f in steps if k == 81]
    assert all(f & EP_DISPATCH_MARK for f in routers)
    assert all(f & EP_RETURN_MARK for f in experts)


GDN_MIXER, FA_MIXER, ROUTER, EXPERT = 85, 86, 80, 81


def _terminal_flags():
    return A.STEP_FLAG_TERMINAL | A.STEP_FLAG_TERMINAL_META


def test_prefix_pipeline_through_expert_ends_terminal_on_marked_expert():
    # stop="moe" N=3: three complete GDN groups + FA mixer/router/expert. The
    # terminal flag lands on the EP_RETURN-marked expert; lowering moves it onto
    # the inserted core_ep_combine, whose output is layer N's residual_out.
    pipeline = loader.ep_pipeline(FakeAbi(), through_layer=3, stop="moe")
    steps = _unrolled_steps(pipeline.payload())
    kinds = [k for k, _, _ in steps]
    assert kinds == [GDN_MIXER, ROUTER, EXPERT] * 3 + [FA_MIXER, ROUTER, EXPERT]
    assert all(f & EP_DISPATCH_MARK for k, f, _ in steps if k == ROUTER)
    assert all(f & EP_RETURN_MARK for k, f, _ in steps if k == EXPERT)
    last_kind, last_flags, last_layer = steps[-1]
    assert (last_kind, last_layer) == (EXPERT, 3)
    assert last_flags & _terminal_flags()
    assert last_flags & EP_RETURN_MARK
    # Earlier steps must not be terminal (a premature terminal ends execution).
    assert not any(f & _terminal_flags() for _, f, _ in steps[:-1])


def test_prefix_pipeline_layer_zero_has_no_repeat_section():
    pipeline = loader.ep_pipeline(FakeAbi(), through_layer=0, stop="moe")
    payload = pipeline.payload()
    steps = _unrolled_steps(payload)
    assert [(k, l) for k, _, l in steps] == [
        (GDN_MIXER, 0), (ROUTER, 0), (EXPERT, 0)]
    assert payload.sections[0].tag == A.SECTION_FLAT
    assert steps[-1][1] & _terminal_flags()
    assert steps[-1][1] & EP_RETURN_MARK
    assert pipeline._n_steps == 3


def test_prefix_pipeline_through_mixer_ends_terminal_on_bare_mixer():
    # stop="mixer" N=3: layers 0..2 complete + the FA mixer as the sink. Its
    # output is x_3 + mixer_out_3 (residual_out_2 + mixer_out_3 in reference
    # terms), so the mixer-half can be compared independently of the EP half.
    pipeline = loader.ep_pipeline(FakeAbi(), through_layer=3, stop="mixer")
    steps = _unrolled_steps(pipeline.payload())
    kinds = [k for k, _, _ in steps]
    assert kinds == [GDN_MIXER, ROUTER, EXPERT] * 3 + [FA_MIXER]
    last_kind, last_flags, last_layer = steps[-1]
    assert (last_kind, last_layer) == (FA_MIXER, 3)
    assert last_flags & _terminal_flags()
    # A terminal mixer carries no EP mark: nothing is lowered after it.
    assert not last_flags & (EP_DISPATCH_MARK | EP_RETURN_MARK)
    assert not any(f & _terminal_flags() for _, f, _ in steps[:-1])


def test_prefix_pipeline_middle_layer_keeps_group_structure():
    pipeline = loader.ep_pipeline(FakeAbi(), through_layer=2, stop="moe")
    steps = _unrolled_steps(pipeline.payload())
    kinds = [k for k, _, _ in steps]
    assert kinds == [GDN_MIXER, ROUTER, EXPERT] * 3
    flat_layers = [l for k, _, l in steps[-3:]]
    assert flat_layers == [2, 2, 2]


def test_prefix_pipeline_rejects_bad_arguments():
    for kwargs in (
        {"through_layer": 4, "stop": "moe"},
        {"through_layer": -1, "stop": "mixer"},
        {"through_layer": 1.5, "stop": "moe"},
        {"through_layer": 0, "stop": "final_norm"},
        {"through_layer": 0, "stop": "bogus"},
        {"stop": "moe"},  # stop without through_layer
    ):
        try:
            loader.ep_pipeline(FakeAbi(), **kwargs)
        except ValueError:
            continue
        raise AssertionError(f"ep_pipeline accepted {kwargs}")


def test_layer_tensor_names_distinguish_mixers():
    gdn = loader.tensor_names(0)
    fa = loader.tensor_names(3)
    assert "in_proj_qkv" in gdn and "gdn_out" in gdn
    assert "attn_q" in fa and "attn_o" in fa
    assert "router" in gdn and "router" in fa
    assert "experts_gate_up" in gdn and "experts_down" in fa


def test_required_tensor_names_are_unique():
    names = loader.required_tensor_names()
    assert len(names) == len(set(names))
    assert loader.EMBED_NAME in names and loader.FINAL_NORM_NAME in names
    assert len(names) == 2 + sum(len(loader.tensor_names(l)) for l in range(4))


# ---- shape-only fixtures --------------------------------------------------
# validate_shapes only reads tensor.shape, so the full contract can be exercised
# without allocating model-sized tensors (the embedding alone is ~1.5 GB of BF16).

class _Shape:
    def __init__(self, shape):
        self.shape = shape


def _canonical_shapes():
    """The loader's documented contract shapes, as a {checkpoint_key: shape} map."""
    shapes = {
        loader.EMBED_NAME: (248320, HIDDEN),
        loader.FINAL_NORM_NAME: (HIDDEN,),
    }
    for layer in range(NUM_LAYERS):
        names = loader.tensor_names(layer)
        shapes[names["input_norm"]] = (HIDDEN,)
        shapes[names["post_norm"]] = (HIDDEN,)
        shapes[names["router"]] = (NUM_EXPERTS, HIDDEN)
        shapes[names["shared_gate"]] = (1, HIDDEN)
        shapes[names["shared_gate_proj"]] = (SHARED_INTERMEDIATE, HIDDEN)
        shapes[names["shared_up_proj"]] = (SHARED_INTERMEDIATE, HIDDEN)
        shapes[names["shared_down_proj"]] = (HIDDEN, SHARED_INTERMEDIATE)
        shapes[names["experts_gate_up"]] = (NUM_EXPERTS, 2 * MOE_INTERMEDIATE, HIDDEN)
        shapes[names["experts_down"]] = (NUM_EXPERTS, HIDDEN, MOE_INTERMEDIATE)
        if loader.layer_type(layer) == "linear_attention":
            shapes[names["in_proj_qkv"]] = (12288, HIDDEN)
            shapes[names["in_proj_z"]] = (8192, HIDDEN)
            shapes[names["in_proj_b"]] = (64, HIDDEN)
            shapes[names["in_proj_a"]] = (64, HIDDEN)
            shapes[names["conv"]] = (12288, 1, 4)
            shapes[names["a_log"]] = (64,)
            shapes[names["dt_bias"]] = (64,)
            shapes[names["gate_norm"]] = (128,)
            shapes[names["gdn_out"]] = (HIDDEN, 8192)
        else:
            shapes[names["attn_q"]] = (16384, HIDDEN)
            shapes[names["attn_k"]] = (512, HIDDEN)
            shapes[names["attn_v"]] = (512, HIDDEN)
            shapes[names["attn_o"]] = (HIDDEN, 8192)
            shapes[names["attn_q_norm"]] = (256,)
            shapes[names["attn_k_norm"]] = (256,)
    return shapes


def _shape_only_raw():
    return {name: _Shape(shape) for name, shape in _canonical_shapes().items()}


def test_validate_shapes_accepts_the_full_contract_without_allocating():
    raw = _shape_only_raw()
    problems = loader.validate_shapes(raw)
    assert problems == []
    # Every required key must be present and shape-correct for the pass to be
    # empty; validate_shapes reports a missing key as a mismatch.
    assert set(raw) == set(loader.required_tensor_names())


def test_validate_shapes_reports_each_mismatch():
    raw = _shape_only_raw()
    raw[loader.tensor_names(0)["router"]] = _Shape((NUM_EXPERTS + 1, HIDDEN))
    problems = loader.validate_shapes(raw)
    assert len(problems) == 1
    assert "expected (256, 3072)" in problems[0]
    assert "got (257, 3072)" in problems[0]


# ---- layout helpers -------------------------------------------------------

def test_rms_scale_materializes_one_plus_weight():
    import torch

    w = torch.tensor([-1.0, 0.0, 1.0], dtype=torch.bfloat16)
    scale = loader.qwen_rms_scale(w)
    assert scale.dtype == torch.float32
    assert scale.tolist() == [0.0, 1.0, 2.0]


def test_rms_scale_preserves_fp32_widening_when_one_plus_w_not_bf16_exact():
    # HF runs the RMSNorm in FP32 with weights widened BF16->FP32 exactly; the
    # scale must stay FP32 because 1 + w is not always BF16-representable.
    import torch

    w = torch.tensor([0.00390625], dtype=torch.bfloat16)  # 2^-8, exact in BF16
    scale = loader.qwen_rms_scale(w)
    assert scale.dtype == torch.float32
    assert float(scale[0]) == 1.00390625
    # The old BF16 round-trip collapses 1 + 2^-8 to 1.0, which is the defect.
    assert float(scale[0].to(torch.bfloat16)) == 1.0


def test_rms_scale_rejects_non_bfloat16_or_non_rank1():
    import torch

    try:
        loader.qwen_rms_scale(torch.zeros(4, dtype=torch.float32))
    except ValueError:
        pass
    else:
        raise AssertionError("float32 RMSNorm weight must be rejected")
    try:
        loader.qwen_rms_scale(torch.zeros(2, 2, dtype=torch.bfloat16))
    except ValueError:
        pass
    else:
        raise AssertionError("rank-2 RMSNorm weight must be rejected")


def test_linear_kmajor_transposes():
    import torch

    w = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.bfloat16)
    assert loader.linear_kmajor(w).float().tolist() == [[1.0, 3.0], [2.0, 4.0]]


def test_layout_fa_q_gate_deinterleaves_q_then_gate_without_full_heads():
    import torch

    # shape[0] must be 2 * heads * head_dim; use hidden=2 columns to stay small.
    w = torch.zeros(loader.FA_N_Q_HEADS * loader.FA_HEAD_DIM * 2, 2,
                    dtype=torch.bfloat16)
    out = loader.layout_fa_q_gate(w)
    assert tuple(out.shape) == (2, loader.FA_N_Q_HEADS * loader.FA_HEAD_DIM * 2)


def test_layout_gdn_projections_packs_qkvz_ba_and_flattens_conv():
    import torch

    bf = torch.bfloat16
    qkv = torch.zeros(2, 3, dtype=bf)
    z = torch.zeros(4, 3, dtype=bf)
    b = torch.zeros(5, 3, dtype=bf)
    a = torch.zeros(6, 3, dtype=bf)
    conv = torch.zeros(7, 1, 4, dtype=bf)
    proj = loader.layout_gdn_projections(qkv, z, b, a, conv)
    assert tuple(proj["qkvz"].shape) == (3, 2 + 4)
    assert tuple(proj["ba"].shape) == (3, 5 + 6)
    assert tuple(proj["conv"].shape) == (7, 4)


def test_layout_gdn_projections_rejects_non_grouped_conv():
    import torch

    try:
        loader.layout_gdn_projections(
            torch.zeros(2, 3), torch.zeros(2, 3), torch.zeros(2, 3),
            torch.zeros(2, 3), torch.zeros(7, 2, 4))
    except ValueError:
        pass
    else:
        raise AssertionError("non-[channels,1,width] conv must be rejected")


# ---- dense / expert bundle keys -------------------------------------------

def _small_dense_raw():
    """Dense tensors with the contract ranks but minimal extents, so
    build_dense_weights runs without a model-sized allocation. Expert tensors are
    intentionally absent: build_dense_weights does not read them."""
    import torch

    bf = torch.bfloat16
    raw = {loader.FINAL_NORM_NAME: torch.zeros(HIDDEN, dtype=bf)}
    for layer in range(NUM_LAYERS):
        names = loader.tensor_names(layer)
        common = {
            names["input_norm"]: torch.zeros(HIDDEN, dtype=bf),
            names["post_norm"]: torch.zeros(HIDDEN, dtype=bf),
            names["router"]: torch.zeros(NUM_EXPERTS, HIDDEN, dtype=bf),
            names["shared_gate"]: torch.zeros(1, HIDDEN, dtype=bf),
        }
        if loader.layer_type(layer) == "linear_attention":
            common.update({
                names["in_proj_qkv"]: torch.zeros(2, 3, dtype=bf),
                names["in_proj_z"]: torch.zeros(2, 3, dtype=bf),
                names["in_proj_b"]: torch.zeros(2, 3, dtype=bf),
                names["in_proj_a"]: torch.zeros(2, 3, dtype=bf),
                names["conv"]: torch.zeros(2, 1, 4, dtype=bf),
                names["a_log"]: torch.zeros(2, dtype=bf),
                names["dt_bias"]: torch.zeros(2, dtype=bf),
                names["gate_norm"]: torch.zeros(2, dtype=bf),
                names["gdn_out"]: torch.zeros(4, 3, dtype=bf),
            })
        else:
            common.update({
                names["attn_q"]: torch.zeros(
                    loader.FA_N_Q_HEADS * loader.FA_HEAD_DIM * 2, 2, dtype=bf),
                names["attn_k"]: torch.zeros(4, 3, dtype=bf),
                names["attn_v"]: torch.zeros(4, 3, dtype=bf),
                names["attn_o"]: torch.zeros(4, 3, dtype=bf),
                names["attn_q_norm"]: torch.zeros(256, dtype=bf),
                names["attn_k_norm"]: torch.zeros(256, dtype=bf),
            })
        raw.update(common)
    return raw


def test_build_dense_weights_emits_unique_keys_and_expected_count():
    dense = loader.build_dense_weights(_small_dense_raw())
    keys = [(w.layer_idx, w.role) for w in dense]
    assert len(keys) == len(set(keys))
    assert len(dense) == 3 * 11 + 1 * 10 + 1  # 44 tensors


def test_expert_binding_keys_count_and_shared_ids():
    keys = loader.expert_binding_keys()
    assert len(keys) == NUM_LAYERS * (NUM_EXPERTS + 1)  # 1028 pairs
    assert len(set(keys)) == len(keys)
    shared = [k for k in keys if k[1] == SHARED_EXPERT_ID]
    assert len(shared) == NUM_LAYERS
    assert shared == [(layer, SHARED_EXPERT_ID) for layer in range(NUM_LAYERS)]
    # Routed experts span the full id range once per layer.
    for layer in range(NUM_LAYERS):
        routed = [k for k in keys if k[0] == layer and k[1] != SHARED_EXPERT_ID]
        assert [k[1] for k in routed] == list(range(NUM_EXPERTS))


def test_pack_gate_up_contiguous_gate_then_up_blocks():
    import torch

    bf = torch.bfloat16
    gate = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=bf)
    up = torch.tensor([[7.0, 8.0, 9.0], [10.0, 11.0, 12.0]], dtype=bf)
    packed = loader.pack_gate_up(gate, up)
    # [2*hidden, intermediate]: the K-major gate block flat first, then up block.
    assert tuple(packed.shape) == (6, 2)
    assert packed.float()[:3].tolist() == gate.t().float().tolist()
    assert packed.float()[3:].tolist() == up.t().float().tolist()


def test_full48_pipeline_folds_all_layers_with_correct_cadence():
    abi = FakeAbi()
    abi.values[A.MAX_SECTION_STEPS] = 32
    abi.SetProgramPayload = A._payload_type(A._section_type(32), 4)
    p = loader.ep_pipeline(abi, num_layers=48)
    assert p._n_steps == 145
    payload = p.payload()
    assert payload.n_sections == 2
    group = payload.sections[0]
    assert (group.n_steps, group.count, group.layer_stride) == (12, 12, 4)
    for i in range(12):
        st = group.steps[i]
        assert st.layer_delta == i // 3
        if i % 3 == 0:
            assert st.node_kind == (FA_MIXER if i // 3 == 3 else GDN_MIXER)
        elif i % 3 == 1:
            assert st.node_kind == ROUTER and st.flags & EP_DISPATCH_MARK
        else:
            assert st.node_kind == EXPERT and st.flags & EP_RETURN_MARK
    assert payload.sections[1].steps[0].layer_idx == 47
    assert payload.sections[1].steps[0].flags & 1
    keys = loader.expert_binding_keys(range(64), num_layers=48)
    assert len(keys) == 3120 and keys[-1] == (47, 256)
    assert loader.layer_type(44) == "linear_attention"
    assert loader.layer_type(47) == "full_attention"
