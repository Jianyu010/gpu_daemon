"""Validated Qwen/Qwen3.6-27B profile and dense norm-weight mapping.

The outer multimodal config reports ``model_type=qwen3_5`` while its text
sub-config reports ``qwen3_5_text``. Selection therefore uses the complete
shape/layer fingerprint, not the marketing name alone. No checkpoint tensor is
loaded here; this module produces deterministic logical keys for the C++
DenseWeight loader that follows.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Mapping

from .types import WeightRole


HIDDEN_SIZE = 5120
INTERMEDIATE_SIZE = 17408
NUM_HIDDEN_LAYERS = 64
HEAD_DIM = 256
RMS_NORM_EPS = 1.0e-6
FULL_ATTENTION = "full_attention"


@dataclass(frozen=True)
class DenseTensorBinding:
    tensor_key: str
    shard_file: str


@dataclass(frozen=True)
class Qwen36Profile:
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    head_dim: int
    rms_norm_eps: float
    layer_types: tuple[str, ...]
    model_type: str
    torch_dtype: str

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> "Qwen36Profile":
        text = config.get("text_config", config)
        if not isinstance(text, Mapping):
            raise ValueError("config.text_config must be an object")

        layer_types = tuple(str(v) for v in text.get("layer_types", ()))
        profile = cls(
            hidden_size=int(text.get("hidden_size", 0)),
            intermediate_size=int(text.get("intermediate_size", 0)),
            num_hidden_layers=int(text.get("num_hidden_layers", 0)),
            head_dim=int(text.get("head_dim", 0)),
            rms_norm_eps=float(text.get("rms_norm_eps", 0.0)),
            layer_types=layer_types,
            model_type=str(text.get("model_type", "")),
            torch_dtype=str(
                text.get("dtype", text.get("torch_dtype", config.get("torch_dtype", "")))
            ),
        )
        profile._validate_target()
        return profile

    def _validate_target(self) -> None:
        expected = {
            "hidden_size": HIDDEN_SIZE,
            "intermediate_size": INTERMEDIATE_SIZE,
            "num_hidden_layers": NUM_HIDDEN_LAYERS,
            "head_dim": HEAD_DIM,
            "model_type": "qwen3_5_text",
        }
        actual = {
            "hidden_size": self.hidden_size,
            "intermediate_size": self.intermediate_size,
            "num_hidden_layers": self.num_hidden_layers,
            "head_dim": self.head_dim,
            "model_type": self.model_type,
        }
        mismatches = [
            f"{name}={actual[name]!r} (expected {value!r})"
            for name, value in expected.items()
            if actual[name] != value
        ]
        if abs(self.rms_norm_eps - RMS_NORM_EPS) > 1.0e-12:
            mismatches.append(
                f"rms_norm_eps={self.rms_norm_eps!r} (expected {RMS_NORM_EPS!r})"
            )
        if self.torch_dtype != "bfloat16":
            mismatches.append(
                f"torch_dtype={self.torch_dtype!r} (expected 'bfloat16')"
            )
        if len(self.layer_types) != NUM_HIDDEN_LAYERS:
            mismatches.append(
                f"len(layer_types)={len(self.layer_types)} "
                f"(expected {NUM_HIDDEN_LAYERS})"
            )
        else:
            expected_pattern = tuple(
                FULL_ATTENTION if i % 4 == 3 else "linear_attention"
                for i in range(NUM_HIDDEN_LAYERS)
            )
            unexpected_layers = [
                str(i) for i, (kind, exp) in enumerate(zip(self.layer_types, expected_pattern))
                if kind != exp
            ]
            if unexpected_layers:
                mismatches.append(
                    f"layer_types at indices {','.join(unexpected_layers)} "
                    f"do not match the pinned Qwen3.6 pattern "
                    f"(i%4==3 -> full_attention else linear_attention)"
                )
        expected_full = tuple(range(3, NUM_HIDDEN_LAYERS, 4))
        if self.full_attention_layers != expected_full:
            mismatches.append(
                f"full_attention_layers={self.full_attention_layers!r} "
                f"(expected {expected_full!r})"
            )
        if mismatches:
            raise ValueError("not the pinned Qwen3.6-27B profile: " + "; ".join(mismatches))

    @property
    def full_attention_layers(self) -> tuple[int, ...]:
        return tuple(i for i, kind in enumerate(self.layer_types) if kind == FULL_ATTENTION)

    def norm_tensor_key(self, role: WeightRole, layer_idx: int | None = None) -> str:
        if role == WeightRole.FinalNorm:
            if layer_idx is not None:
                raise ValueError("FinalNorm is model-global and must not carry layer_idx")
            return "model.language_model.norm.weight"

        if layer_idx is None or not 0 <= layer_idx < self.num_hidden_layers:
            raise ValueError(f"invalid layer_idx for {role.name}: {layer_idx}")
        prefix = f"model.language_model.layers.{layer_idx}"
        if role == WeightRole.InputNorm:
            return f"{prefix}.input_layernorm.weight"
        if role == WeightRole.PostAttentionNorm:
            return f"{prefix}.post_attention_layernorm.weight"
        if role in (WeightRole.QueryNorm, WeightRole.KeyNorm):
            if layer_idx not in self.full_attention_layers:
                raise ValueError(
                    f"{role.name} exists only on full-attention layers; got layer {layer_idx}"
                )
            leaf = "q_norm" if role == WeightRole.QueryNorm else "k_norm"
            return f"{prefix}.self_attn.{leaf}.weight"
        raise ValueError(f"role is not a Qwen3.6 RMSNorm scale: {role!r}")

    def bind_norm_weight(
        self,
        weight_index: Mapping[str, Any],
        role: WeightRole,
        layer_idx: int | None = None,
    ) -> DenseTensorBinding:
        weight_map = weight_index.get("weight_map", weight_index)
        if not isinstance(weight_map, Mapping):
            raise ValueError("weight index must contain an object named weight_map")
        key = self.norm_tensor_key(role, layer_idx)
        shard = weight_map.get(key)
        if not isinstance(shard, str) or not shard:
            raise KeyError(f"checkpoint index is missing dense tensor {key!r}")
        return DenseTensorBinding(key, shard)


def load_qwen36_profile(path: str | Path) -> Qwen36Profile:
    with Path(path).open("r", encoding="utf-8") as stream:
        return Qwen36Profile.from_config(json.load(stream))


def load_weight_index(path: str | Path) -> Mapping[str, Any]:
    with Path(path).open("r", encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, Mapping):
        raise ValueError("weight index root must be an object")
    return value


def pre_norm_dump_name(layer_idx: int) -> str:
    if layer_idx < 0:
        raise ValueError("layer_idx must be non-negative")
    return f"layer.{layer_idx}.pre_norm_out"
