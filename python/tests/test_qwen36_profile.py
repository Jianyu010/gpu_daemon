"""CPU-only gates for the pinned Qwen3.6-27B profile and RMSNorm oracle."""

from __future__ import annotations

import os
import sys

import numpy as np

TEST_DIR = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(TEST_DIR, ".."))
sys.path.insert(0, os.path.join(TEST_DIR, "..", "..", "scripts", "qwen36"))

from rmsnorm_reference import rmsnorm  # noqa: E402
from tapid.qwen36 import Qwen36Profile, pre_norm_dump_name  # noqa: E402
from tapid.types import WeightRole  # noqa: E402


def pinned_config() -> dict:
    layer_types = [
        "full_attention" if i % 4 == 3 else "linear_attention"
        for i in range(64)
    ]
    return {
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "text_config": {
            "model_type": "qwen3_5_text",
            "hidden_size": 5120,
            "intermediate_size": 17408,
            "num_hidden_layers": 64,
            "head_dim": 256,
            "rms_norm_eps": 1.0e-6,
            "dtype": "bfloat16",
            "layer_types": layer_types,
        },
    }


def test_profile_fingerprint():
    profile = Qwen36Profile.from_config(pinned_config())
    assert profile.hidden_size == 5120
    assert profile.intermediate_size == 17408
    assert profile.num_hidden_layers == 64
    assert profile.head_dim == 256
    assert profile.torch_dtype == "bfloat16"
    assert profile.full_attention_layers == tuple(range(3, 64, 4))


def test_profile_rejects_wrong_model_shape():
    config = pinned_config()
    config["text_config"]["hidden_size"] = 2048
    try:
        Qwen36Profile.from_config(config)
    except ValueError as exc:
        assert "hidden_size=2048" in str(exc)
    else:
        raise AssertionError("wrong hidden size was accepted")


def test_norm_tensor_keys_and_index_binding():
    profile = Qwen36Profile.from_config(pinned_config())
    expected = {
        (WeightRole.InputNorm, 0):
            "model.language_model.layers.0.input_layernorm.weight",
        (WeightRole.PostAttentionNorm, 12):
            "model.language_model.layers.12.post_attention_layernorm.weight",
        (WeightRole.QueryNorm, 3):
            "model.language_model.layers.3.self_attn.q_norm.weight",
        (WeightRole.KeyNorm, 63):
            "model.language_model.layers.63.self_attn.k_norm.weight",
        (WeightRole.FinalNorm, None): "model.language_model.norm.weight",
    }
    index = {"weight_map": {key: f"shard-{i}.safetensors"
                            for i, key in enumerate(expected.values())}}
    for (role, layer_idx), key in expected.items():
        assert profile.norm_tensor_key(role, layer_idx) == key
        binding = profile.bind_norm_weight(index, role, layer_idx)
        assert binding.tensor_key == key
        assert binding.shard_file == index["weight_map"][key]


def test_qk_norm_rejects_linear_attention_layer():
    profile = Qwen36Profile.from_config(pinned_config())
    try:
        profile.norm_tensor_key(WeightRole.QueryNorm, 0)
    except ValueError as exc:
        assert "full-attention" in str(exc)
    else:
        raise AssertionError("q_norm was accepted on a linear-attention layer")


def test_frozen_dump_name():
    assert pre_norm_dump_name(7) == "layer.7.pre_norm_out"


def test_rmsnorm_oracle_5120_width():
    rng = np.random.default_rng(20260805)
    values = rng.normal(0.0, 0.5, size=(3, 5120)).astype(np.float32)
    scale = np.linspace(0.5, 1.5, 5120, dtype=np.float32)
    output = rmsnorm(values, scale, epsilon=1.0e-6)
    expected = (
        values
        / np.sqrt(np.mean(values.astype(np.float64) ** 2, axis=-1, keepdims=True) + 1.0e-6)
        * scale
    ).astype(np.float32)
    assert output.shape == (3, 5120)
    assert output.dtype == np.float32
    assert np.array_equal(output, expected)


def test_profile_rejects_wrong_dtype():
    config = pinned_config()
    config["text_config"]["dtype"] = "float32"
    try:
        Qwen36Profile.from_config(config)
    except ValueError as exc:
        assert "torch_dtype" in str(exc)
    else:
        raise AssertionError("float32 dtype was accepted")


def test_profile_rejects_unknown_layer_type():
    config = pinned_config()
    config["text_config"]["layer_types"][0] = "unsupported_attention"
    try:
        Qwen36Profile.from_config(config)
    except ValueError as exc:
        assert "layer_types" in str(exc)
    else:
        raise AssertionError("unsupported layer type was accepted")


def test_profile_rejects_wrong_full_attention_position():
    config = pinned_config()
    # Move the full-attention marker at index 3 to index 0; this breaks the
    # i % 4 == 3 pattern that is part of the pinned fingerprint.
    config["text_config"]["layer_types"][3] = "linear_attention"
    config["text_config"]["layer_types"][0] = "full_attention"
    try:
        Qwen36Profile.from_config(config)
    except ValueError as exc:
        assert "layer_types" in str(exc) or "full_attention_layers" in str(exc)
    else:
        raise AssertionError("wrong full-attention position was accepted")


def test_rmsnorm_oracle_matches_pytorch_cpu():
    import torch

    rng = np.random.default_rng(36127)
    values = rng.normal(0.0, 0.75, size=(5, 5120)).astype(np.float32)
    scale = rng.uniform(0.5, 1.5, size=(5120,)).astype(np.float32)
    actual = rmsnorm(values, scale, epsilon=1.0e-6)
    expected = torch.nn.functional.rms_norm(
        torch.from_numpy(values),
        (5120,),
        torch.from_numpy(scale),
        1.0e-6,
    ).numpy()
    np.testing.assert_allclose(actual, expected, rtol=2.0e-6, atol=5.0e-7)


def test_rmsnorm_warp_lane_coverage_for_non_32_multiple_width():
    """Codex correction of GLM-FINDING-P2-001.

    For each width N in 1..257, simulate the lane stride pattern
    `col = lane; col < N; col += 32` for lanes 0..31 and confirm every index
    in [0, N) is covered exactly once. This proves the absence of an
    incorrect N % warpSize == 0 guard is safe for any positive width.
    """
    for width in range(1, 258):
        covered = set()
        for lane in range(32):
            col = lane
            while col < width:
                assert col not in covered, f"width={width}: col={col} covered twice"
                covered.add(col)
                col += 32
        assert len(covered) == width, (
            f"width={width}: covered {len(covered)} != {width}"
        )


if __name__ == "__main__":
    tests = [value for name, value in sorted(globals().items())
             if name.startswith("test_")]
    failures = 0
    for test in tests:
        try:
            test()
            print(f"PASS {test.__name__}")
        except Exception as exc:  # noqa: BLE001
            failures += 1
            print(f"FAIL {test.__name__}: {exc}")
    print(f"\n{len(tests) - failures}/{len(tests)} passed")
    raise SystemExit(1 if failures else 0)
