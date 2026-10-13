"""Phase 5b Step 0 tests for the dense Qwen3.6-27B reference bindings.

Host-only: no checkpoint, no transformers, no GPU.
"""

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import torch

_REPO_ROOT = os.path.join(os.path.dirname(__file__), "..", "..", "..")
for _p in (_REPO_ROOT, os.path.join(_REPO_ROOT, "python")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tapid.phase5b.reference_harness import (  # noqa: E402
    DEFAULT_DENSE_TOLERANCES,
    LAYER_TYPE_FULL,
    LAYER_TYPE_LINEAR,
    HookSpec,
    ReferenceMetadata,
    ToleranceSpec,
    collect_reference_dumps,
    compare_dump,
    compare_logits,
    dense_dump_names_for_layer,
    dense_required_dump_names,
    load_reference_bundle,
    save_reference_bundle,
    validate_dense_dump_schema,
)
from models.model_assembly.qwen3_6_27b_dense.qwen27b import (  # noqa: E402
    QWEN27B_TEXT_DEFAULTS,
    QWEN27B_WEIGHT_ROLES,
    assert_text_only_supported,
    build_hook_map,
    layer_types_from_config,
    missing_internal_dumps,
    tiny_fixture_config,
    truncated_fixture_config,
)


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------


def test_dense_schema_has_no_moe_names():
    """The dense model has no router or experts; those names must not appear."""
    names = list(dense_required_dump_names([LAYER_TYPE_LINEAR, LAYER_TYPE_FULL]))
    banned = ("router_logits", "router_topk_ids", "router_topk_weights",
              "expert_out", "recombine_out")
    for name in names:
        for token in banned:
            assert token not in name, f"MoE dump name {token} leaked into dense schema: {name}"


def test_dense_layer_dumps_differ_by_layer_type():
    linear = dense_dump_names_for_layer(0, LAYER_TYPE_LINEAR)
    full = dense_dump_names_for_layer(1, LAYER_TYPE_FULL)

    assert "layer.0.gdn_scan_out" in linear
    assert "layer.0.attn_rope_out" not in linear
    assert "layer.1.attn_rope_out" in full
    assert "layer.1.gdn_scan_out" not in full
    # Both share the common spine.
    for suffix in ("input_norm_out", "mixer_out", "mlp_out", "mlp_residual_out"):
        assert f"layer.0.{suffix}" in linear
        assert f"layer.1.{suffix}" in full


def test_dense_layer_dumps_are_in_forward_order():
    names = dense_dump_names_for_layer(0, LAYER_TYPE_LINEAR)
    assert names[0] == "layer.0.input_norm_out"
    # Mixer internals precede mixer_out so a diff walks execution order.
    assert names.index("layer.0.gdn_conv_out") < names.index("layer.0.mixer_out")
    assert names.index("layer.0.mixer_out") < names.index("layer.0.mlp_residual_out")


def test_unknown_layer_type_is_rejected():
    with pytest.raises(ValueError, match="unknown layer_type"):
        dense_dump_names_for_layer(0, "sliding_window_attention")


def test_validate_dense_dump_schema_reports_missing():
    with pytest.raises(ValueError, match="layer.0.input_norm_out"):
        validate_dense_dump_schema({"embed_out": torch.zeros(1)},
                                   layer_types=[LAYER_TYPE_LINEAR])


# ---------------------------------------------------------------------------
# Config handling
# ---------------------------------------------------------------------------


def test_weight_role_contract_pins_all_model_owned_wire_values():
    assert QWEN27B_WEIGHT_ROLES == {
        "AttnQ": 0,
        "AttnK": 1,
        "AttnV": 2,
        "AttnO": 3,
        "MlpGate": 4,
        "MlpUp": 5,
        "MlpDown": 6,
        "NormScale": 10,
        "MlpNormScale": 11,
        "GdnNormScale": 12,
        "GdnInputQkvz": 13,
        "GdnInputBa": 14,
        "GdnConv": 15,
        "GdnALog": 16,
        "GdnDtBias": 17,
        "GdnGateNorm": 18,
        "GdnOut": 19,
        "AttnQNorm": 20,
        "AttnKNorm": 21,
        "LmHead": 22,
        # Issue #190 decode: the token-embedding table, bound so the entry
        # Embed SOP can gather the fed token's row on device.
        "EmbedTable": 26,
    }

    from tapid.bench import abi as bench_abi
    from models.model_assembly.qwen3_6_27b_dense import qwen27b as model_qwen27b

    assert model_qwen27b.QWEN27B_ROLE_MLP_GATE == QWEN27B_WEIGHT_ROLES["MlpGate"]
    assert model_qwen27b.QWEN27B_ROLE_GDN_OUT == QWEN27B_WEIGHT_ROLES["GdnOut"]
    # The SDK must not re-export model-owned role values (project-layout Phase
    # 6 boundary rule: python/tapid/ may not import or name model code) — the
    # role constants live only on the model module now.
    assert not any(name.startswith("WEIGHT_ROLE_") for name in vars(bench_abi))
    assert not any(name.startswith("QWEN27B_ROLE_") for name in vars(bench_abi))
    assert bench_abi.SZ_DENSE_WEIGHT_SPEC_V2 == 19
    assert bench_abi.N_RECV_RING_DEPTH == 20


def test_bench_abi_import_does_not_load_torch_or_reference_harness():
    repo = Path(__file__).resolve().parents[3]
    script = r'''
import sys

class BlockHeavyImports:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "torch" or fullname.startswith("tapid.phase5b.reference_harness"):
            raise ImportError(f"blocked heavy import: {fullname}")
        if fullname == "models" or fullname.startswith("models."):
            raise ImportError(f"blocked heavy import: {fullname}")
        return None

sys.meta_path.insert(0, BlockHeavyImports())
from tapid.bench import abi
assert not hasattr(abi, "QWEN27B_ROLE_MLP_GATE")
assert "torch" not in sys.modules
assert "tapid.phase5b.reference_harness" not in sys.modules
assert "models" not in sys.modules
'''
    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo / "python")
    result = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        text=True,
        capture_output=True,
    )
    assert result.returncode == 0, result.stderr


def test_cpp_weight_role_vocabulary_matches_the_python_model_contract():
    root = Path(__file__).resolve().parents[3]
    model_source = (root / "models/model_assembly/qwen3_6_27b_dense/model_spec.cuh").read_text()
    model_roles = {
        name: int(value)
        for name, value in re.findall(
            r"inline constexpr WeightRole (\w+) = static_cast<WeightRole>\((\d+)\);",
            model_source,
        )
    }
    assert model_roles == QWEN27B_WEIGHT_ROLES

    common_source = (root / "models/workerop/common/op_ids.cuh").read_text()
    common_roles = {
        name: int(value)
        for name, value in re.findall(
            r"inline constexpr WeightRole (Expert\w+) = static_cast<WeightRole>\((\d+)\);",
            common_source,
        )
    }
    assert common_roles == {"ExpertGate": 7, "ExpertUp": 8, "ExpertDown": 9}

    core_source = (root / "include/core/shared/buffer_types.cuh").read_text()
    enum_body = core_source.split("enum class WeightRole : uint16_t {", 1)[1].split("};", 1)[0]
    assert enum_body.strip() == "Invalid = UINT16_MAX,"


def test_layer_types_prefers_explicit_list_over_interval():
    cfg = {"text_config": {"layer_types": [LAYER_TYPE_FULL, LAYER_TYPE_LINEAR],
                           "num_hidden_layers": 2, "full_attention_interval": 4}}
    # Explicit list wins even though the interval would say [linear, linear].
    assert layer_types_from_config(cfg) == [LAYER_TYPE_FULL, LAYER_TYPE_LINEAR]


def test_layer_types_derived_from_interval_when_absent():
    cfg = {"text_config": {"num_hidden_layers": 8, "full_attention_interval": 4}}
    got = layer_types_from_config(cfg)
    assert got == [LAYER_TYPE_LINEAR] * 3 + [LAYER_TYPE_FULL] + [LAYER_TYPE_LINEAR] * 3 + [LAYER_TYPE_FULL]


def test_layer_types_rejects_unsupported_entry():
    cfg = {"text_config": {"layer_types": ["sliding_window_attention"]}}
    with pytest.raises(ValueError, match="unsupported entries"):
        layer_types_from_config(cfg)


def test_real_27b_shape_gives_48_linear_16_full():
    cfg = {"text_config": {"num_hidden_layers": 64, "full_attention_interval": 4}}
    types = layer_types_from_config(cfg)
    assert len(types) == 64
    assert types.count(LAYER_TYPE_LINEAR) == 48
    assert types.count(LAYER_TYPE_FULL) == 16


def test_vision_and_mtp_fail_loudly():
    with pytest.raises(NotImplementedError, match="vision_config"):
        assert_text_only_supported({"vision_config": {"depth": 27}, "text_config": {}})
    with pytest.raises(NotImplementedError, match="MTP"):
        assert_text_only_supported({"text_config": {"mtp_num_hidden_layers": 1}})
    with pytest.raises(NotImplementedError, match="quantization"):
        assert_text_only_supported({"quantization_config": {}, "text_config": {}})


def test_text_only_config_passes():
    assert_text_only_supported(truncated_fixture_config())


# ---------------------------------------------------------------------------
# Fixture
# ---------------------------------------------------------------------------


def test_truncated_fixture_is_one_full_period():
    cfg = truncated_fixture_config()
    types = cfg["text_config"]["layer_types"]
    assert types == [LAYER_TYPE_LINEAR] * 3 + [LAYER_TYPE_FULL]


def test_truncated_fixture_keeps_real_widths():
    cfg = truncated_fixture_config()["text_config"]
    assert cfg["hidden_size"] == QWEN27B_TEXT_DEFAULTS["hidden_size"] == 5120
    assert cfg["intermediate_size"] == 17408
    assert cfg["vocab_size"] == 248320


def test_tiny_fixture_keeps_structure_shrinks_widths():
    cfg = tiny_fixture_config(n_periods=2)["text_config"]
    assert cfg["num_hidden_layers"] == 8
    assert cfg["layer_types"].count(LAYER_TYPE_FULL) == 2
    assert cfg["hidden_size"] == 128


# ---------------------------------------------------------------------------
# Hook map, against a stand-in module tree
# ---------------------------------------------------------------------------


class _Passthrough(torch.nn.Module):
    def forward(self, x):
        return x + 1.0


class _TupleMixer(torch.nn.Module):
    """Mixer returning (hidden, *rest), like a real attention module.

    The internals are actually invoked: a forward hook on a module the forward
    pass never calls produces no dump, and the harness (correctly) fails.
    """

    def __init__(self, internals):
        super().__init__()
        self._internal_names = tuple(internals)
        for name in internals:
            setattr(self, name, _Passthrough())

    def forward(self, x):
        for name in self._internal_names:
            x = getattr(self, name)(x)
        return (x, None)


class _DecoderLayer(torch.nn.Module):
    def __init__(self, layer_type):
        super().__init__()
        self.input_layernorm = _Passthrough()
        self.post_attention_layernorm = _Passthrough()
        self.mlp = _Passthrough()
        if layer_type == LAYER_TYPE_LINEAR:
            self.linear_attn = _TupleMixer(("conv1d", "norm"))
        else:
            self.self_attn = _TupleMixer(("q_norm", "rotary_emb"))

    def forward(self, x):
        h = self.input_layernorm(x)
        mixer = self.linear_attn if hasattr(self, "linear_attn") else self.self_attn
        h = mixer(h)[0]
        h = x + h
        y = self.mlp(self.post_attention_layernorm(h))
        return (h + y, None)


class _TextModel(torch.nn.Module):
    def __init__(self, layer_types):
        super().__init__()
        self.embed_tokens = _Passthrough()
        self.layers = torch.nn.ModuleList([_DecoderLayer(t) for t in layer_types])
        self.norm = _Passthrough()


class _FakeQwen(torch.nn.Module):
    def __init__(self, layer_types):
        super().__init__()
        self.model = torch.nn.Module()
        self.model.language_model = _TextModel(layer_types)
        self.lm_head = _Passthrough()

    def forward(self, x):
        lm = self.model.language_model
        x = lm.embed_tokens(x)
        for layer in lm.layers:
            x = layer(x)[0]
        return self.lm_head(lm.norm(x))


def test_build_hook_map_resolves_both_layer_types():
    types = [LAYER_TYPE_LINEAR, LAYER_TYPE_FULL]
    hooks = build_hook_map(_FakeQwen(types), types)

    assert hooks["embed_out"].module_path == "model.language_model.embed_tokens"
    assert hooks["head_logits"].module_path == "lm_head"
    assert hooks["final_norm_out"].module_path == "model.language_model.norm"
    assert hooks["layer.0.mixer_out"].module_path == "model.language_model.layers.0.linear_attn"
    assert hooks["layer.1.mixer_out"].module_path == "model.language_model.layers.1.self_attn"
    # A tuple-returning mixer must be indexed, not captured whole.
    assert hooks["layer.0.mixer_out"].output_index == 0


def test_build_hook_map_finds_available_mixer_internals():
    types = [LAYER_TYPE_LINEAR, LAYER_TYPE_FULL]
    hooks = build_hook_map(_FakeQwen(types), types)

    assert "layer.0.gdn_conv_out" in hooks
    assert "layer.0.gdn_gate_out" in hooks       # resolved via the `norm` candidate
    assert "layer.1.attn_qk_norm_out" in hooks   # resolved via `q_norm`
    assert "layer.1.attn_rope_out" in hooks      # resolved via `rotary_emb`


def test_missing_internal_dumps_reports_unexposed_bisection_points():
    types = [LAYER_TYPE_LINEAR, LAYER_TYPE_FULL]
    hooks = build_hook_map(_FakeQwen(types), types)
    missing = missing_internal_dumps(hooks, types)

    # attn_residual_out is a sum inside the layer forward, never a module output.
    assert "layer.0.attn_residual_out" in missing
    # The stand-in has no scan submodule, so that bisection point is lost.
    assert "layer.0.gdn_scan_out" in missing
    # Mandatory spine dumps must NOT be missing.
    assert "layer.0.mixer_out" not in missing
    assert "layer.1.mlp_residual_out" not in missing


def test_layer_count_mismatch_is_rejected():
    model = _FakeQwen([LAYER_TYPE_LINEAR])
    with pytest.raises(ValueError, match="refusing to build a mismatched hook map"):
        build_hook_map(model, [LAYER_TYPE_LINEAR, LAYER_TYPE_FULL])


def test_unresolvable_module_raises_with_context():
    class Bare(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.something_else = _Passthrough()

    with pytest.raises(LookupError, match="Top-level submodules present"):
        build_hook_map(Bare(), [LAYER_TYPE_LINEAR])


def test_hook_map_actually_captures_through_the_harness():
    types = [LAYER_TYPE_LINEAR, LAYER_TYPE_FULL]
    model = _FakeQwen(types)
    hooks = build_hook_map(model, types)

    dumps = collect_reference_dumps(
        model, forward_args=(torch.zeros(2, 4),), hook_points=hooks
    )
    assert tuple(dumps) == tuple(hooks)
    assert dumps["embed_out"].device.type == "cpu"


# ---------------------------------------------------------------------------
# Tolerances
# ---------------------------------------------------------------------------


def test_compare_dump_passes_within_tolerance():
    a = torch.ones(4, 4)
    b = a + 1e-6
    result = compare_dump("x", a, b, DEFAULT_DENSE_TOLERANCES.per_layer)
    assert result.passed
    assert result.max_abs_diff < 1e-5


def test_compare_dump_fails_outside_tolerance():
    a = torch.ones(4, 4)
    result = compare_dump("x", a, a + 0.5, DEFAULT_DENSE_TOLERANCES.per_layer)
    assert not result.passed
    assert "FAIL" in result.describe()


def test_compare_dump_reports_shape_mismatch_without_raising():
    result = compare_dump("x", torch.ones(4, 4), torch.ones(4, 5),
                          DEFAULT_DENSE_TOLERANCES.per_layer)
    assert not result.passed
    assert "shape mismatch" in result.detail


def test_cumulative_tolerance_is_looser_than_per_layer():
    tol = DEFAULT_DENSE_TOLERANCES
    assert tol.cumulative.atol > tol.per_layer.atol
    assert tol.logits.atol >= tol.cumulative.atol


def test_logits_argmax_flip_fails_even_within_tolerance():
    """The failure mode that matters: values close, ranking wrong."""
    expected = torch.tensor([[1.0000, 1.0001]])
    actual = torch.tensor([[1.0001, 1.0000]])
    loose = ToleranceSpec(atol=1.0, rtol=1.0)
    from dataclasses import replace
    policy = replace(DEFAULT_DENSE_TOLERANCES, logits=loose)

    result = compare_logits(actual, expected, policy)
    assert not result.passed
    assert "argmax differs" in result.detail


def test_logits_pass_when_ranking_preserved():
    expected = torch.tensor([[0.0, 5.0, 1.0]])
    actual = expected + 1e-6
    assert compare_logits(actual, expected).passed


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------


def test_reference_bundle_round_trips(tmp_path):
    dumps = {"embed_out": torch.arange(6, dtype=torch.float32).reshape(2, 3)}
    meta = ReferenceMetadata(
        model_id="Qwen/Qwen3.6-27B",
        model_revision="deadbeef",
        transformers_version="4.57.1",
        torch_version=torch.__version__,
        dtype_policy="weights=bf16, accumulate=fp32",
        input_ids=[1, 2, 3],
        layer_types=[LAYER_TYPE_LINEAR, LAYER_TYPE_FULL],
        n_layers=2,
    )
    save_reference_bundle(str(tmp_path), dumps, meta)
    got_dumps, got_meta, got_tol = load_reference_bundle(str(tmp_path))

    assert torch.equal(got_dumps["embed_out"], dumps["embed_out"])
    # The metadata that makes the bundle reproducible must survive.
    assert got_meta["transformers_version"] == "4.57.1"
    assert got_meta["model_revision"] == "deadbeef"
    assert got_meta["dtype_policy"] == "weights=bf16, accumulate=fp32"
    assert got_meta["input_ids"] == [1, 2, 3]
    assert got_tol["per_layer"]["atol"] == DEFAULT_DENSE_TOLERANCES.per_layer.atol
    assert got_tol["require_exact_argmax"] is True
