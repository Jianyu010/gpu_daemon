import re
from pathlib import Path

from models.model_assembly.qwen3_6_27b_dense import qwen27b as Q
from pipeline_cases import fa


def test_fa_runtime_goldens_are_present_in_a_fresh_checkout():
    golden = Path(__file__).resolve().parents[3] / "tests/golden/tiny"
    for name in (
        "fa_prefill_e2e",
        "fa_qkv_proj",
        "fa_qk_norm_rope",
        "fa_full_attn",
        "fa_out_proj_accum",
    ):
        assert (golden / f"{name}.tapidgold").is_file()


def test_fa_fixture_splits_into_seven_layer_scoped_dense_weights(monkeypatch):
    import numpy as np

    monkeypatch.setattr(
        fa,
        "_golden",
        lambda: {"packed_weights": np.zeros(fa.PACKED_ELEMENTS, dtype=np.float32)},
    )
    roles = (
        Q.QWEN27B_ROLE_NORM_SCALE,
        Q.QWEN27B_ROLE_ATTN_Q,
        Q.QWEN27B_ROLE_ATTN_K,
        Q.QWEN27B_ROLE_ATTN_V,
        Q.QWEN27B_ROLE_ATTN_Q_NORM,
        Q.QWEN27B_ROLE_ATTN_K_NORM,
        Q.QWEN27B_ROLE_ATTN_O,
    )
    weights = fa._dense_weights({}, layer_idx=3)

    assert len(weights) == 7
    assert {weight.role for weight in weights} == set(roles)
    assert {weight.layer_idx for weight in weights} == {3}
    assert [tuple(weight.data.shape) for weight in weights] == [
        (128,), (128, 384), (128, 64), (128, 64),
        (32,), (32,), (192, 128),
    ]


def test_fa_golden_loader_accepts_numpy_without_torch(monkeypatch):
    import numpy as np

    fixture = {
        "x": np.zeros((fa.ROWS, fa.HIDDEN), dtype=np.float32),
        "expected": np.zeros((fa.ROWS, fa.HIDDEN), dtype=np.float32),
        "packed_weights": np.zeros(fa.PACKED_ELEMENTS, dtype=np.float32),
    }
    fa._golden.cache_clear()
    monkeypatch.setattr(fa, "read_case", lambda _path: fixture)
    try:
        assert fa._golden()["packed_weights"].size == fa.PACKED_ELEMENTS
    finally:
        fa._golden.cache_clear()


def test_fa_sop_packs_denseweight_roles_in_final_word_separate_from_metadata():
    root = Path(__file__).resolve().parents[3]
    source = (root / "models/sop/qwen3_6_27b_dense/fa_sop.cu").read_text(
        encoding="utf-8"
    )
    params = (root / "include/core/shared/buffer_types.cuh").read_text(
        encoding="utf-8"
    )
    weights = (root / "include/tapid/weights.cuh").read_text(encoding="utf-8")

    assert "s.weight_src = WeightSource::DenseWeight" in source
    assert "WeightSource::RoutedExpert" not in source
    assert "qwen27b::fa_e2e::EncodeParams(dims), n, k, 0u" in source
    # GemmParams::split_k and DenseWeightParams::weight_roles are union views of
    # the same final ABI word. The producer spelling may use either view; the
    # decoder contract below requires the semantic DenseWeight view.
    role_writes = re.findall(
        r"s\.stage\[\d+\]\.params\.(?:weights\.weight_roles|gemm\.split_k)\s*=\s*"
        r"tapid::PackDenseWeightRoles",
        source,
    )
    assert len(role_writes) == 4

    extended = params[params.index("struct ExtendedGemmParams"):]
    assert extended.index("uint32_t metadata") < extended.index("uint32_t weight_roles")
    assert "weight_roles must remain the final KernelParams ABI word" in params
    assert "s.params.weights.weight_roles >>" in weights


def test_fa_fixture_registry_ids_do_not_collide_with_gdn_or_mlp():
    root = Path(__file__).resolve().parents[3]
    contract = (root / "models/workerop/qwen3_6_27b_dense/fa_prefill_e2e.cuh").read_text(
        encoding="utf-8"
    )

    # GDN uses node 41/directives 202-203; MLP's GDN-sized fixture uses node
    # 42/directive 204. PR105 originally reused 42/204, which only fails once
    # all three translation units are linked and InitRegistries uploads them.
    assert "kNodeKind = (BlockClass)43" in contract
    assert "kFullRowDirective = (StageShape)205" in contract


def test_fa_workerops_no_longer_slice_one_packed_expert_weight():
    root = Path(__file__).resolve().parents[3]
    qkv = (root / "models/workerop/qwen3_6_27b_dense/qkv_proj.cu").read_text(encoding="utf-8")
    qk = (root / "models/workerop/qwen3_6_27b_dense/qk_norm_rope.cu").read_text(encoding="utf-8")
    out = (root / "models/workerop/qwen3_6_27b_dense/fa_out_proj_accum.cu").read_text(
        encoding="utf-8"
    )

    assert "MakeWeightLayout" not in qkv
    assert "MakeWeightLayout" not in qk
    assert "MakeWeightLayout" not in out
    assert "ctx.params.extended.metadata" in qkv
    assert "ctx.params.extended.metadata" in qk
