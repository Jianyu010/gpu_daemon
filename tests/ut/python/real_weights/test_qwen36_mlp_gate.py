from __future__ import annotations

import pytest

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
for _p in (REPO_ROOT, REPO_ROOT / "python", REPO_ROOT / "tests/st/real_weights"):
    _p = str(_p)
    if _p not in sys.path:
        sys.path.insert(0, _p)

from qwen36_mlp_gate import (
    HIDDEN,
    INTERMEDIATE,
    choose_activation_dtype,
    required_shards,
    tensor_names,
    validate_and_layout,
)


def test_layer_zero_uses_official_qwen36_prefix():
    names = tensor_names(0)
    assert names.norm == (
        "model.language_model.layers.0.post_attention_layernorm.weight"
    )
    assert names.gate.endswith("layers.0.mlp.gate_proj.weight")


def test_required_shards_fails_closed_on_missing_tensor():
    names = tensor_names(3)
    weight_map = {name: "one.safetensors" for name in names.values()[:-1]}
    with pytest.raises(ValueError, match="missing required tensors"):
        required_shards(weight_map, names)


def test_checkpoint_linear_layout_is_explicitly_transposed():
    torch = pytest.importorskip("torch")
    names = tensor_names(1)
    raw = {
        names.norm: torch.empty(HIDDEN, dtype=torch.bfloat16, device="meta"),
        names.gate: torch.empty((INTERMEDIATE, HIDDEN), dtype=torch.bfloat16,
                                device="meta"),
        names.up: torch.empty((INTERMEDIATE, HIDDEN), dtype=torch.bfloat16,
                              device="meta"),
        names.down: torch.empty((HIDDEN, INTERMEDIATE), dtype=torch.bfloat16,
                                device="meta"),
    }

    laid_out = validate_and_layout(raw, names)

    assert laid_out["gate"].shape == (HIDDEN, INTERMEDIATE)
    assert laid_out["up"].shape == (HIDDEN, INTERMEDIATE)
    assert laid_out["down"].shape == (INTERMEDIATE, HIDDEN)
    assert all(tensor.is_contiguous() for tensor in laid_out.values())


def test_auto_activation_dtype_follows_checkpoint_storage():
    torch = pytest.importorskip("torch")
    from tapid.bench.abi import DTYPE_BF16

    code, torch_dtype, name = choose_activation_dtype(
        "auto", {"norm": torch.ones(1, dtype=torch.bfloat16)}
    )

    assert code == DTYPE_BF16
    assert torch_dtype == torch.bfloat16
    assert name == "bf16"
