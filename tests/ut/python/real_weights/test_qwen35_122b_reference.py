from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[4]
for _path in (REPO_ROOT / "tests/st/real_weights", REPO_ROOT / "python"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import qwen35_122b_reference as reference


class _Tokenizer:
    bos_token_id = 1
    eos_token_id = 2

    def encode(self, text, add_special_tokens=False):
        assert add_special_tokens is False
        return {"a": [11, 12], "b": [21]}[text]


def test_fixture_token_ids_are_exact_length_and_separated():
    tokenizer = _Tokenizer()
    prompts = ["a", "b"]

    assert reference.build_fixture_token_ids(tokenizer, prompts, 4) == [1, 11, 12, 2]
    assert reference.build_fixture_token_ids(tokenizer, prompts, 7) == [
        1, 11, 12, 2, 21, 2, 11
    ]
    assert reference.build_fixture_token_ids(tokenizer, prompts, 7) == (
        reference.build_fixture_token_ids(tokenizer, prompts, 7)
    )


def test_truncate_text_config_keeps_first_declared_layer_types():
    config = SimpleNamespace(
        num_hidden_layers=48,
        layer_types=["linear_attention", "linear_attention", "linear_attention",
                     "full_attention", "linear_attention"],
    )

    layer_types = reference.truncate_text_config(config, 4)

    assert config.num_hidden_layers == 4
    assert config.layer_types == [
        "linear_attention", "linear_attention", "linear_attention", "full_attention"
    ]
    assert layer_types == config.layer_types


def test_selected_checkpoint_map_covers_only_truncated_model_keys():
    model_keys = ["embed_tokens.weight", "layers.0.input_layernorm.weight",
                  "layers.3.mlp.gate.weight"]
    weight_map = {
        "model.language_model.embed_tokens.weight": "shard-1.safetensors",
        "model.language_model.layers.0.input_layernorm.weight": "shard-2.safetensors",
        "model.language_model.layers.3.mlp.gate.weight": "shard-3.safetensors",
        "model.language_model.layers.4.mlp.gate.weight": "shard-4.safetensors",
    }

    selected = reference.select_checkpoint_tensors(model_keys, weight_map)

    assert selected == {
        "embed_tokens.weight": (
            "model.language_model.embed_tokens.weight", "shard-1.safetensors"
        ),
        "layers.0.input_layernorm.weight": (
            "model.language_model.layers.0.input_layernorm.weight", "shard-2.safetensors"
        ),
        "layers.3.mlp.gate.weight": (
            "model.language_model.layers.3.mlp.gate.weight", "shard-3.safetensors"
        ),
    }


def test_selected_checkpoint_map_fails_loudly_for_missing_tensor():
    with pytest.raises(ValueError, match="layers.2.mlp.experts.down_proj"):
        reference.select_checkpoint_tensors(
            ["layers.2.mlp.experts.down_proj"],
            {"model.language_model.layers.2.mlp.gate.weight": "shard.safetensors"},
        )


class _Mlp(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.gate = torch.nn.Identity()
        self.experts = torch.nn.Identity()


class _Layer(torch.nn.Module):
    def __init__(self, layer_type):
        super().__init__()
        self.input_layernorm = torch.nn.Identity()
        self.post_attention_layernorm = torch.nn.Identity()
        self.linear_attn = torch.nn.Identity()
        self.self_attn = torch.nn.Identity()
        self.mlp = _Mlp()
        self.block_type = layer_type


class _TextModel(torch.nn.Module):
    def __init__(self, layer_types):
        super().__init__()
        self.embed_tokens = torch.nn.Embedding(16, 4)
        self.layers = torch.nn.ModuleList([_Layer(kind) for kind in layer_types])
        self.norm = torch.nn.Identity()


def test_hook_map_covers_both_mixer_types_and_moe_boundaries():
    kinds = ["linear_attention", "full_attention"]
    hooks = reference.build_hook_map(_TextModel(kinds), kinds)

    assert hooks["embed_out"].module_path == "embed_tokens"
    assert hooks["final_norm_out"].module_path == "norm"
    assert hooks["layer.0.pre_norm_out"].module_path == "layers.0.input_layernorm"
    assert hooks["layer.0.mixer_out"].module_path == "layers.0.linear_attn"
    assert hooks["layer.1.mixer_out"].module_path == "layers.1.self_attn"
    assert hooks["layer.1.mixer_out"].output_index == 0
    assert hooks["layer.1.router_topk_weights"].output_index == 1
    assert hooks["layer.1.router_topk_ids"].output_index == 2
    assert hooks["layer.1.expert_out"].module_path == "layers.1.mlp.experts"
    assert hooks["layer.1.recombine_out"].module_path == "layers.1.mlp"
    assert hooks["layer.1.residual_out"].module_path == "layers.1"
