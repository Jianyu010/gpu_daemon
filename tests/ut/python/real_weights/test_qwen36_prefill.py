from __future__ import annotations

import importlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[3]
for _p in (REPO_ROOT, REPO_ROOT / "python", REPO_ROOT / "tests/st/real_weights"):
    _p = str(_p)
    if _p not in sys.path:
        sys.path.insert(0, _p)


@pytest.mark.parametrize(
    "script",
    [
        "tests/st/real_weights/qwen36_prefill_compare.py",
        "scripts/benchmark/prefill_latency.py",
    ],
)
def test_scripts_ignore_an_installed_models_shadow(tmp_path, script):
    # prefill.py is imported as `models.model_assembly.qwen3_6_27b_dense`, and
    # `models` is a generic top-level name another installed package can claim.
    # Put a poisoned `models` first on PYTHONPATH and run from an unrelated cwd:
    # the script's own sys.path bootstrap must still resolve the repo package.
    shadow = tmp_path / "models"
    shadow.mkdir()
    (shadow / "__init__.py").write_text(
        "raise ImportError('shadow models package was imported')\n",
        encoding="utf-8",
    )
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(tmp_path)
    completed = subprocess.run(
        [sys.executable, str(REPO_ROOT / script), "--help"],
        cwd=tmp_path,
        env=environment,
        text=True,
        capture_output=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert "shadow models package" not in completed.stderr


PROMPTS_PATH = REPO_ROOT / "tests/st/real_weights/prompts.json"
FINAL_NORM_SOURCE = REPO_ROOT / "models/sop/qwen3_6_27b_dense/final_norm_sop.cu"
HEAD_SOP_SOURCE = REPO_ROOT / "models/sop/qwen3_6_27b_dense/head_sop.cu"
LM_HEAD_SOURCE = REPO_ROOT / "models/workerop/qwen3_6_27b_dense/lm_head.cu"
ARGMAX_SOURCE = REPO_ROOT / "models/workerop/qwen3_6_27b_dense/argmax_reduce.cu"
FULL_ATTN_SOURCE = REPO_ROOT / "models/workerop/qwen3_6_27b_dense/full_attn_prefill.cu"


def _common():
    return importlib.import_module(
        "models.model_assembly.qwen3_6_27b_dense.prefill"
    )


class _FakeAbi:
    def __init__(self, max_program_sections=3):
        from tapid.bench.abi import (
            MAX_PROGRAM_SECTIONS,
            MAX_PROGRAM_STEPS,
            MAX_SECTION_STEPS,
            STEP_FLAG_TERMINAL,
            STEP_FLAG_TERMINAL_META,
        )

        self.values = {
            MAX_PROGRAM_SECTIONS: max_program_sections,
            MAX_SECTION_STEPS: 8,
            MAX_PROGRAM_STEPS: 512,
            STEP_FLAG_TERMINAL: 1,
            STEP_FLAG_TERMINAL_META: 2,
        }
        self.SetProgramPayload = _payload_type(max_program_sections)

    def __getitem__(self, index):
        return self.values[index]

    @staticmethod
    def registry():
        names = (
            "qwen27b_gdn",
            "qwen27b_fa",
            "qwen27b_mlp",
            "qwen27b_final_norm",
            "qwen27b_head",
            "qwen27b_route_to_dev1",
        )
        return [("Sop", 35 + index, name) for index, name in enumerate(names)]


def _payload_type(max_program_sections=3):
    import ctypes

    from tapid.bench.abi import Step

    class Section(ctypes.Structure):
        _fields_ = [
            ("tag", ctypes.c_uint8),
            ("n_steps", ctypes.c_uint8),
            ("base_layer", ctypes.c_uint16),
            ("layer_stride", ctypes.c_uint16),
            ("_pad", ctypes.c_uint16),
            ("count", ctypes.c_uint32),
            ("steps", Step * 8),
        ]

    class Payload(ctypes.Structure):
        _fields_ = [
            ("entry_pc", ctypes.c_uint32),
            ("n_sections", ctypes.c_uint8),
            ("_pad", ctypes.c_uint8 * 3),
            ("sections", Section * max_program_sections),
        ]

    return Payload


def test_prompt_file_has_ten_independent_nonempty_prompts():
    common = _common()
    prompts = common.load_prompts(PROMPTS_PATH)
    assert len(prompts) == 10
    assert len(set(prompts)) == 10
    assert all(isinstance(prompt, str) and prompt.strip() for prompt in prompts)
    assert len(common.prompts_sha256(prompts)) == 64


def test_gdn_tensor_names_and_layout_concatenation_order():
    torch = pytest.importorskip("torch")
    common = _common()
    names = common.layer_tensor_names(0, "linear_attention")
    assert names["input_norm"].endswith("layers.0.input_layernorm.weight")
    assert names["a_log"].endswith("layers.0.linear_attn.A_log")

    qkv = torch.tensor([[1, 2], [3, 4]], dtype=torch.bfloat16)
    z = torch.tensor([[5, 6]], dtype=torch.bfloat16)
    b = torch.tensor([[7, 8]], dtype=torch.bfloat16)
    a = torch.tensor([[9, 10]], dtype=torch.bfloat16)
    conv = torch.arange(8, dtype=torch.bfloat16).reshape(2, 1, 4)
    laid_out = common.layout_gdn_projections(qkv, z, b, a, conv)
    assert laid_out["qkvz"].float().tolist() == [[1, 3, 5], [2, 4, 6]]
    assert laid_out["ba"].float().tolist() == [[7, 9], [8, 10]]
    assert laid_out["conv"].float().tolist() == [
        [0, 1, 2, 3],
        [4, 5, 6, 7],
    ]
    assert all(tensor.is_contiguous() for tensor in laid_out.values())


def test_fa_and_mlp_linear_weights_are_transposed_contiguously():
    torch = pytest.importorskip("torch")
    common = _common()
    names = common.layer_tensor_names(3, "full_attention")
    assert names["attn_q"].endswith("layers.3.self_attn.q_proj.weight")
    assert names["mlp_down"].endswith("layers.3.mlp.down_proj.weight")

    weight = torch.arange(6, dtype=torch.bfloat16).reshape(2, 3)
    got = common.linear_kmajor(weight)
    assert got.shape == (3, 2)
    assert got.float().tolist() == [[0, 3], [1, 4], [2, 5]]
    assert got.is_contiguous()


def test_fa_q_projection_deinterleaves_per_head_q_and_gate():
    torch = pytest.importorskip("torch")
    common = _common()
    # HF rows: h0[q0,q1,g0,g1], h1[q0,q1,g0,g1].
    weight = torch.arange(16, dtype=torch.bfloat16).reshape(8, 2)
    got = common.layout_fa_q_gate(weight, num_heads=2, head_dim=2)
    assert got.shape == (2, 8)
    assert got.float().tolist() == [
        [0, 2, 8, 10, 4, 6, 12, 14],
        [1, 3, 9, 11, 5, 7, 13, 15],
    ]
    assert got.is_contiguous()


def test_tp2_fa_q_gate_slices_complete_heads_before_deinterleave():
    torch = pytest.importorskip("torch")
    common = _common()
    weight = torch.arange(32, dtype=torch.bfloat16).reshape(16, 2)
    shards = [common.layout_fa_q_gate(
        weight, num_heads=4, head_dim=2, tp_degree=2, tp_rank=rank
    ) for rank in range(2)]
    assert shards[0].shape == shards[1].shape == (2, 8)
    assert torch.equal(shards[0], common.layout_fa_q_gate(
        weight[:8], num_heads=2, head_dim=2))
    assert torch.equal(shards[1], common.layout_fa_q_gate(
        weight[8:], num_heads=2, head_dim=2))


def test_tp4_fa_q_gate_slices_one_complete_head_per_rank():
    torch = pytest.importorskip("torch")
    common = _common()
    weight = torch.arange(32, dtype=torch.bfloat16).reshape(16, 2)
    got = common.layout_fa_q_gate(
        weight, num_heads=4, head_dim=2, tp_degree=4, tp_rank=2
    )
    assert got.shape == (2, 4)
    assert torch.equal(got, common.layout_fa_q_gate(
        weight[8:12], num_heads=1, head_dim=2))


def test_tp2_gdn_slices_q_k_v_and_conv_segments_by_head():
    torch = pytest.importorskip("torch")
    common = _common()
    qkv = torch.arange(20, dtype=torch.bfloat16).reshape(20, 1)
    z = torch.arange(12, dtype=torch.bfloat16).reshape(12, 1)
    b = torch.arange(6, dtype=torch.bfloat16).reshape(6, 1)
    a = b + 10
    conv = torch.arange(80, dtype=torch.bfloat16).reshape(20, 1, 4)
    got = common.shard_gdn_projections(
        qkv, z, b, a, conv, tp_degree=2, tp_rank=1,
        nk=2, dk=2, nv=6, dv=2,
    )
    expected_rows = [2, 3, 6, 7, 14, 15, 16, 17, 18, 19]
    assert got[0][:, 0].float().tolist() == expected_rows
    assert got[1][:, 0].float().tolist() == list(range(6, 12))
    assert got[2][:, 0].float().tolist() == [3, 4, 5]
    assert got[3][:, 0].float().tolist() == [13, 14, 15]
    assert got[4][:, 0, :].float().tolist() == conv[expected_rows, 0, :].float().tolist()


def test_tp4_gdn_keeps_three_value_heads_with_each_key_head():
    torch = pytest.importorskip("torch")
    common = _common()
    qkv = torch.arange(40, dtype=torch.bfloat16).reshape(40, 1)
    z = torch.arange(24, dtype=torch.bfloat16).reshape(24, 1)
    b = torch.arange(12, dtype=torch.bfloat16).reshape(12, 1)
    a = b + 20
    conv = torch.arange(160, dtype=torch.bfloat16).reshape(40, 1, 4)
    got = common.shard_gdn_projections(
        qkv, z, b, a, conv, tp_degree=4, tp_rank=2,
        nk=4, dk=2, nv=12, dv=2,
    )
    expected_rows = [4, 5, 12, 13, 28, 29, 30, 31, 32, 33]
    assert got[0][:, 0].float().tolist() == expected_rows
    assert got[1][:, 0].float().tolist() == list(range(12, 18))
    assert got[2][:, 0].float().tolist() == [6, 7, 8]
    assert got[3][:, 0].float().tolist() == [26, 27, 28]
    assert got[4][:, 0, :].float().tolist() == conv[expected_rows, 0, :].float().tolist()


def test_tp_shard_axis_rejects_invalid_degree_and_rank():
    torch = pytest.importorskip("torch")
    common = _common()
    weight = torch.arange(6, dtype=torch.bfloat16).reshape(2, 3)
    with pytest.raises(ValueError, match="divisible"):
        common.shard_axis(weight, axis=1, tp_degree=2, tp_rank=0)
    with pytest.raises(ValueError, match="rank"):
        common.shard_axis(weight, axis=0, tp_degree=2, tp_rank=2)
    with pytest.raises(ValueError, match="positive"):
        common.layout_fa_q_gate(
            torch.empty((8, 2), dtype=torch.bfloat16),
            num_heads=2, head_dim=2, tp_degree=0)
    qkv = torch.empty((20, 1), dtype=torch.bfloat16)
    z = torch.empty((12, 1), dtype=torch.bfloat16)
    b = torch.empty((6, 1), dtype=torch.bfloat16)
    conv = torch.empty((20, 1, 4), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="positive"):
        common.shard_gdn_projections(
            qkv, z, b, b, conv, tp_degree=0, tp_rank=0,
            nk=2, dk=2, nv=6, dv=2)


def test_tp2_real_weight_loader_uses_sharded_production_shapes():
    torch = pytest.importorskip("torch")
    common = _common()
    loader = importlib.import_module("qwen36_prefill_tapid")
    meta = lambda *shape: torch.empty(shape, dtype=torch.bfloat16, device="meta")

    gdn = common.layer_tensor_names(0, "linear_attention")
    raw_gdn = {
        gdn[key]: meta(*shape) for key, shape in {
            "input_norm": (5120,), "in_proj_qkv": (10240, 5120),
            "in_proj_z": (6144, 5120), "in_proj_b": (48, 5120),
            "in_proj_a": (48, 5120), "conv": (10240, 1, 4),
            "a_log": (48,), "dt_bias": (48,), "gate_norm": (128,),
            "gdn_out": (5120, 6144),
        }.items()
    }
    gdn_shapes = [tuple(w.data.shape) for w in loader._gdn_weights(
        raw_gdn, gdn, 0, _FakeAbi(), tp_degree=2, tp_rank=1)]
    assert gdn_shapes == [
        (5120,), (5120, 8192), (5120, 48), (5120, 4),
        (24,), (24,), (128,), (3072, 5120),
    ]

    fa = common.layer_tensor_names(3, "full_attention")
    raw_fa = {
        fa[key]: meta(*shape) for key, shape in {
            "input_norm": (5120,), "attn_q": (12288, 5120),
            "attn_k": (1024, 5120), "attn_v": (1024, 5120),
            "attn_q_norm": (256,), "attn_k_norm": (256,),
            "attn_o": (5120, 6144),
        }.items()
    }
    fa_shapes = [tuple(w.data.shape) for w in loader._fa_weights(
        raw_fa, fa, 3, _FakeAbi(), tp_degree=2, tp_rank=1)]
    assert fa_shapes == [
        (5120,), (5120, 6144), (5120, 512), (5120, 512),
        (256,), (256,), (3072, 5120),
    ]

    mlp = common.layer_tensor_names(0, "linear_attention")
    raw_mlp = {mlp[key]: meta(*shape) for key, shape in {
        "post_norm": (5120,), "mlp_gate": (17408, 5120),
        "mlp_up": (17408, 5120), "mlp_down": (5120, 17408),
    }.items()}
    mlp_shapes = [tuple(w.data.shape) for w in loader._mlp_weights(
        raw_mlp, mlp, 0, _FakeAbi(), tp_degree=2, tp_rank=1)]
    assert mlp_shapes == [
        (5120,), (5120, 8704), (5120, 8704), (8704, 5120),
    ]

    gdn4_shapes = [tuple(w.data.shape) for w in loader._gdn_weights(
        raw_gdn, gdn, 0, _FakeAbi(), tp_degree=4, tp_rank=3)]
    assert gdn4_shapes == [
        (5120,), (5120, 4096), (5120, 24), (2560, 4),
        (12,), (12,), (128,), (1536, 5120),
    ]
    fa4_shapes = [tuple(w.data.shape) for w in loader._fa_weights(
        raw_fa, fa, 3, _FakeAbi(), tp_degree=4, tp_rank=3)]
    assert fa4_shapes == [
        (5120,), (5120, 3072), (5120, 256), (5120, 256),
        (256,), (256,), (1536, 5120),
    ]
    mlp4_shapes = [tuple(w.data.shape) for w in loader._mlp_weights(
        raw_mlp, mlp, 0, _FakeAbi(), tp_degree=4, tp_rank=3)]
    assert mlp4_shapes == [
        (5120,), (5120, 4352), (5120, 4352), (4352, 5120),
    ]


def test_dense_deployment_loader_groups_rank_shards_by_logical_device(monkeypatch):
    loader = importlib.import_module("qwen36_prefill_tapid")
    from tapid.bench.session import Deployment

    calls = []
    def fake_build(raw, abi, *, tp_degree=1, tp_rank=0):
        calls.append((tp_degree, tp_rank))
        return [f"rank{tp_rank}"]

    monkeypatch.setattr(loader, "build_dense_weights", fake_build)
    deployment = Deployment(tp_degree=2, tp_group=0b1010)
    got = loader.build_deployment_weights({}, _FakeAbi(), deployment)
    assert got == {1: ["rank0"], 3: ["rank1"]}
    assert calls == [(2, 0), (2, 1)]


def test_tp4_deployment_maps_four_shards_to_noncontiguous_logical_devices(monkeypatch):
    loader = importlib.import_module("qwen36_prefill_tapid")
    from tapid.bench.session import Deployment

    calls = []

    def fake_build(raw, abi, *, tp_degree=1, tp_rank=0):
        calls.append((tp_degree, tp_rank))
        return [f"rank{tp_rank}"]

    monkeypatch.setattr(loader, "build_dense_weights", fake_build)
    deployment = Deployment(tp_degree=4, tp_group=0b1010101)
    got = loader.build_deployment_weights({}, _FakeAbi(), deployment)

    assert got == {0: ["rank0"], 2: ["rank1"], 4: ["rank2"], 6: ["rank3"]}
    assert calls == [(4, 0), (4, 1), (4, 2), (4, 3)]


def test_zero_centered_qwen_rmsnorm_is_materialized_as_bf16_scale():
    torch = pytest.importorskip("torch")
    common = _common()
    centered = torch.tensor([0.0, 0.125, -0.25], dtype=torch.bfloat16)
    scale = common.qwen_rms_scale(centered)
    assert scale.dtype == torch.bfloat16
    assert scale.is_contiguous()
    assert scale.float().tolist() == [1.0, 1.125, 0.75]


def test_production_pipeline_has_129_steps_and_three_sections():
    common = _common()
    pipeline = common.production_pipeline(_FakeAbi(), include_final_norm=True)
    assert pipeline._n_steps == 129
    assert len(pipeline._sections) == 3
    assert pipeline.names[-1] == "qwen27b_final_norm"


def test_production_pipeline_marks_only_mixer_and_mlp_as_tp_partial():
    common = _common()
    pipeline = common.production_pipeline(_FakeAbi())
    repeat = pipeline._sections[0]
    assert repeat[0] == "repeat"
    assert [step[2] for step in repeat[1]] == [0x08] * 8
    tail = pipeline._sections[1]
    assert tail[0] == "flat"
    assert [step[2] for step in tail[1]] == [0x08] * 8
    assert [step[2] for step in pipeline._sections[-1][1]] == [0]


def test_prefix_pipeline_marks_all_compute_nodes_as_tp_partial():
    common = _common()
    pipeline = common.production_prefix_pipeline(_FakeAbi(), steps=8)
    assert [step[2] for step in pipeline._sections[-1][1]] == [0x08] * 8


def test_output_head_pipeline_swaps_tail_node_to_the_head_sop():
    common = _common()
    pipeline = common.production_pipeline(
        _FakeAbi(), include_final_norm=True, output_head=True
    )
    assert pipeline._n_steps == 129
    assert len(pipeline._sections) == 3
    assert pipeline.names[-1] == "qwen27b_head"
    assert pipeline.names[-2] == "qwen27b_mlp"


def test_two_card_pp_pipeline_splits_32_plus_32_with_route_boundary():
    common = _common()
    pipeline = common.production_pp_2card_pipeline(
        _FakeAbi(max_program_sections=4)
    )
    assert pipeline._n_steps == 130
    assert [section[0] for section in pipeline._sections] == [
        "repeat", "flat", "repeat", "flat"
    ]
    assert pipeline._sections[0][2:] == (8, 4, 0)
    assert pipeline._sections[1][1][0][1] == 31
    assert pipeline._sections[2][2:] == (8, 4, 32)
    assert pipeline.names[8] == "qwen27b_route_to_dev1"
    assert pipeline.names[-1] == "qwen27b_final_norm"


def test_diagnostic_prefix_pipeline_stops_after_requested_node():
    common = _common()
    mixer = common.production_prefix_pipeline(_FakeAbi(), steps=1)
    layer = common.production_prefix_pipeline(_FakeAbi(), steps=2)
    first_group = common.production_prefix_pipeline(_FakeAbi(), steps=8)
    decoder = common.production_prefix_pipeline(_FakeAbi(), steps=128)
    assert mixer._n_steps == 1
    assert mixer.names == ["qwen27b_gdn"]
    assert mixer.layer_indices == [0]
    assert layer._n_steps == 2
    assert layer.names == ["qwen27b_gdn", "qwen27b_mlp"]
    assert layer.layer_indices == [0, 0]
    assert first_group._n_steps == 8
    assert first_group.names[-2:] == ["qwen27b_fa", "qwen27b_mlp"]
    assert decoder._n_steps == 128
    assert decoder._n_steps == 128
    assert len(decoder._sections) == 2
    assert decoder._sections[0][-3:] == (15, 4, 0)
    assert decoder._sections[1][0] == "flat"
    assert decoder.names[-2:] == ["qwen27b_fa", "qwen27b_mlp"]


def test_artifact_round_trip_rejects_shape_mismatch(tmp_path):
    torch = pytest.importorskip("torch")
    common = _common()
    path = tmp_path / "prompt-00.safetensors"
    tensors = {
        "input_ids": torch.tensor([[1, 2]], dtype=torch.int64),
        "embedding": torch.zeros((2, common.HIDDEN), dtype=torch.float32),
        "decoder_output": torch.ones((2, common.HIDDEN), dtype=torch.float32),
        "lm_head_input": torch.full(
            (2, common.HIDDEN), 2.0, dtype=torch.float32
        ),
        "layer_00_mixer_output": torch.full(
            (2, common.HIDDEN), 3.0, dtype=torch.float32
        ),
        "layer_00_output": torch.full(
            (2, common.HIDDEN), 4.0, dtype=torch.float32
        ),
    }
    common.save_tensor_artifact(path, tensors)
    loaded = common.load_reference_artifact(path, expected_tokens=2)
    assert torch.equal(loaded["embedding"], tensors["embedding"])
    with pytest.raises(ValueError, match="token"):
        common.load_reference_artifact(path, expected_tokens=3)


def test_reference_artifact_round_trips_output_head_references(tmp_path):
    torch = pytest.importorskip("torch")
    common = _common()
    path = tmp_path / "prompt-00.safetensors"
    base = {
        "input_ids": torch.tensor([[1, 2]], dtype=torch.int64),
        "embedding": torch.zeros((2, common.HIDDEN), dtype=torch.float32),
        "decoder_output": torch.ones((2, common.HIDDEN), dtype=torch.float32),
        "lm_head_input": torch.full((2, common.HIDDEN), 2.0, dtype=torch.float32),
    }
    tensors = {
        **base,
        "argmax_ids": torch.tensor([5, 3], dtype=torch.int64),
        "max_logit": torch.tensor([[0.5], [-1.25]], dtype=torch.float32),
    }
    common.save_tensor_artifact(path, tensors)
    loaded = common.load_reference_artifact(path, expected_tokens=2)
    assert torch.equal(loaded["argmax_ids"], tensors["argmax_ids"])
    assert torch.equal(loaded["max_logit"], tensors["max_logit"])
    bad = {**base, "max_logit": torch.ones((3, 1), dtype=torch.float32)}
    bad_path = tmp_path / "prompt-01.safetensors"
    common.save_tensor_artifact(bad_path, bad)
    with pytest.raises(ValueError, match="max_logit"):
        common.load_reference_artifact(bad_path, expected_tokens=2)


def test_core_profile_head_mode_compares_reference_argmax():
    source = (REPO_ROOT / "scripts/benchmark/prefill_core_profile.py").read_text(
        encoding="utf-8"
    )
    assert 'reference["argmax_ids"]' in source
    assert "argmax_match" in source


def test_metrics_report_relative_rms_cosine_and_worst_coordinate():
    torch = pytest.importorskip("torch")
    common = _common()
    want = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    got = torch.tensor([[1.0, 2.0], [3.0, 5.0]])
    result = common.matrix_metrics(got, want)
    assert result["max_abs"] == 1.0
    assert result["worst_coordinate"] == [1, 1]
    assert 0.0 < result["rel_rms"] < 1.0
    assert 0.0 < result["cosine_similarity"] < 1.0


def test_final_norm_source_uses_f32_rmsnorm_and_alias_role():
    source = FINAL_NORM_SOURCE.read_text(encoding="utf-8")
    assert "qwen27b::op::RmsNorm" in source
    assert "DType::F32" in source
    assert "qwen27b::role::GdnNormScale" in source
    assert "REGISTER_SOP(qwen27b_final_norm" in source


def test_head_sop_stages_the_norm_lm_head_and_argmax():
    source = HEAD_SOP_SOURCE.read_text(encoding="utf-8")
    assert "REGISTER_SOP(qwen27b_head" in source
    assert "qwen27b::node::Head" in source
    assert "qwen27b::op::RmsNorm" in source
    assert "qwen27b::op::LmHead" in source
    assert "qwen27b::op::Argmax" in source
    assert "qwen27b::role::LmHead" in source
    assert "qwen27b::kLmHeadPartialCols" in source
    assert "(BlockClass)" not in source


def test_lm_head_body_splits_sub_blocks_and_fuses_local_argmax():
    source = LM_HEAD_SOURCE.read_text(encoding="utf-8")
    assert "qwen27b::op::LmHead" in source
    assert "qwen27b::desc::LmHead" in source
    assert "qwen27b::kLmHeadSubBlocks" in source
    assert "qwen27b::kLmHeadSubBlock" in source
    assert "ThinGemmEligible" in source
    assert "atomicMax" in source


def test_argmax_reduce_body_reads_sub_block_partials():
    source = ARGMAX_SOURCE.read_text(encoding="utf-8")
    assert "qwen27b::op::Argmax" in source
    assert "qwen27b::desc::Argmax" in source
    assert "qwen27b::kLmHeadPartialCols" in source
    # Cross-lane combines must tie-break toward the lowest vocab position:
    # a descending-offset shuffle tree folds lanes in a non-ascending order,
    # so a plain strict > hands an exact float tie to whichever index the
    # tree reaches first, not torch.argmax's first occurrence.
    assert "ov > v || (ov == v && oi < idx)" in source


def test_full_attention_uses_transformers_sigmoid_output_gate():
    source = FULL_ATTN_SOURCE.read_text(encoding="utf-8")
    gate_application = re.search(
        r"const float (?P<gate>\w+)\s*=\s*input\[.*?;\s*"
        r"(?P<value>\w+)\s*\*=\s*SigmoidGate\((?P=gate)\);",
        source,
        re.DOTALL,
    )
    assert gate_application, "attention output must be multiplied by its loaded sigmoid gate"

    torch = pytest.importorskip("torch")
    golden = importlib.import_module("tapid.phase5b.golden_cases")
    x = torch.ones((1, 2), dtype=torch.float32)
    gate = torch.zeros((1, 2), dtype=torch.float32)
    assert golden.ref_sigmoid_gate(x, gate).tolist() == [[0.5, 0.5]]


def test_required_tensor_names_cover_all_layers_and_final_norm():
    common = _common()
    names = common.required_tensor_names()
    assert len(names) == 849
    assert len(set(names)) == 849
    assert names[-1] == common.FINAL_NORM_NAME
    assert common.LM_HEAD_NAME not in names
    head_names = common.required_tensor_names(include_lm_head=True)
    assert len(head_names) == 850
    assert head_names[-1] == common.LM_HEAD_NAME
    assert head_names[:-1] == names
    assert "model.language_model.layers.62.linear_attn.in_proj_qkv.weight" in names
    assert "model.language_model.layers.63.self_attn.q_proj.weight" in names


def test_prompt_indices_are_sorted_unique_and_bounded():
    common = _common()
    assert common.parse_prompt_indices(None, 10) == list(range(10))
    assert common.parse_prompt_indices("9,0,3,3", 10) == [0, 3, 9]
    with pytest.raises(ValueError, match="range"):
        common.parse_prompt_indices("10", 10)


def test_manifest_pair_requires_identical_provenance():
    common = _common()
    reference = {
        "schema": "reference",
        "model_id": common.MODEL_ID,
        "revision": common.REVISION,
        "index_sha256": "abc",
        "prompts_sha256": "def",
    }
    tapid = {
        "schema": "tapid",
        "model_id": common.MODEL_ID,
        "revision": common.REVISION,
        "index_sha256": "abc",
        "prompts_sha256": "def",
    }
    common.validate_manifest_pair(reference, tapid)
    tapid["revision"] = "wrong"
    with pytest.raises(ValueError, match="revision"):
        common.validate_manifest_pair(reference, tapid)


def test_aggregate_metrics_reports_mean_median_and_max():
    common = _common()
    rows = [
        {"max_abs": 1.0, "rel_rms": 0.1, "worst_coordinate": [0, 0]},
        {"max_abs": 3.0, "rel_rms": 0.3, "worst_coordinate": [0, 1]},
        {"max_abs": 2.0, "rel_rms": 0.2, "worst_coordinate": [1, 0]},
    ]
    got = common.aggregate_metrics(rows)
    assert got["max_abs"] == {"mean": 2.0, "median": 2.0, "max": 3.0}
    assert got["rel_rms"]["median"] == pytest.approx(0.2)
    assert "worst_coordinate" not in got


def test_reference_resolves_the_qwen_text_decoder():
    torch = pytest.importorskip("torch")
    reference = importlib.import_module(
        "qwen36_prefill_reference"
    )

    class TextDecoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens = torch.nn.Embedding(8, 2)
            self.layers = torch.nn.ModuleList([torch.nn.Linear(2, 2)])
            self.norm = torch.nn.LayerNorm(2)

    class Container(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.language_model = TextDecoder()

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = Container()

    model = Model()
    assert reference.resolve_text_decoder(model) is model.model.language_model


def test_tapid_required_shards_fail_closed_on_missing_tensor():
    tapid_tool = importlib.import_module(
        "qwen36_prefill_tapid"
    )
    names = _common().required_tensor_names()
    weight_map = {name: "one.safetensors" for name in names[:-1]}
    with pytest.raises(ValueError, match="missing required tensors"):
        tapid_tool.required_shards(weight_map)


def test_compare_diagnostic_trigger_is_not_a_pass_fail_verdict():
    compare = importlib.import_module(
        "qwen36_prefill_compare"
    )
    assert not compare.diagnostic_trigger({"rel_rms": 1e-4, "rel_max": 1e-3})
    assert compare.diagnostic_trigger({"rel_rms": 2e-3, "rel_max": 1e-3})
    assert compare.diagnostic_trigger({"rel_rms": 1e-4, "rel_max": 2e-2})
