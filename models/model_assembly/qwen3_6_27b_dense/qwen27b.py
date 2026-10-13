"""Qwen3.6-27B (dense) reference bindings for the Phase 5b Step 0 harness.

Qwen3.6-27B is a DENSE model: `model_type == "qwen3_5"` (not `qwen3_5_moe`),
no router, no experts. Its text stack is 64 layers of
`3 x linear_attention + 1 x full_attention`, hidden 5120, dense MLP
intermediate 17408, vocab 248320, untied lm_head.

This module owns the model-specific half of the harness:
  * reading `layer_types` from a Hugging Face config,
  * resolving Transformers module paths for every dense dump name,
  * a truncated 4-layer fixture config so host tests never need the ~54 GiB
    checkpoint.

Module-path resolution is INTROSPECTIVE and FAIL-LOUD by design
(PROGRESS_step0 S0.1). The exact attribute names in a given Transformers
release are not treated as known: each dump point carries candidate paths, and
an unmatched point raises with the submodule names actually present. Silent
fallback to a wrong module would produce a passing gate against the wrong
tensor, which is worse than no gate at all.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict, Mapping, Optional, Sequence

if TYPE_CHECKING:
    import torch

    from tapid.phase5b.reference_harness import HookSpec


# ---------------------------------------------------------------------------
# Config handling
# ---------------------------------------------------------------------------

# Qwen3.6-27B text_config values, as inspected 2026-08-05 from
# https://huggingface.co/Qwen/Qwen3.6-27B/raw/main/config.json
QWEN27B_TEXT_DEFAULTS = {
    "hidden_size": 5120,
    "intermediate_size": 17408,
    "num_hidden_layers": 64,
    "num_attention_heads": 24,
    "num_key_value_heads": 4,
    "head_dim": 256,
    "vocab_size": 248320,
    "full_attention_interval": 4,
    "linear_num_key_heads": 16,
    "linear_num_value_heads": 48,
    "linear_key_head_dim": 128,
    "linear_value_head_dim": 128,
    "linear_conv_kernel_dim": 4,
    "partial_rotary_factor": 0.25,
    "rms_norm_eps": 1e-6,
    "attn_output_gate": True,
    "output_gate_type": "swish",
    "mamba_ssm_dtype": "float32",
    "tie_word_embeddings": False,
}

# DenseWeight role ids are part of the model contract, not the TAPID core ABI.
# Keep these values synchronized with qwen27b::role in
# models/model_assembly/qwen3_6_27b_dense/model_spec.cuh. The explicit mapping makes checkpoint
# loaders and benchmark cases independent of tapid_abi_sizes() array layout.
QWEN27B_WEIGHT_ROLES = {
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
    # Issue #190 decode: the token-embedding table, bound so the device-side
    # entry Embed SOP can gather the fed token's row itself (the host prefill
    # path embeds torch-side and submits hidden states; only the decode loop
    # needs the table inside TAPID). Mirrors qwen27b::role::EmbedTable in
    # model_spec.cuh.
    "EmbedTable": 26,
}

# Individual role-id constants, for callers that want a name instead of a dict
# lookup (pipeline cases, real-weights scripts, tests). The QWEN27B_ROLE_
# prefix makes the semantics distinct from tapid.bench.abi's tapid_abi_sizes
# indexes and lets lint/grep catch accidental index use. These used to be
# re-exported from tapid.bench.abi; that made the SDK depend on model code, so
# they live only here now — import them from
# models.model_assembly.qwen3_6_27b_dense.qwen27b.
QWEN27B_ROLE_ATTN_Q = QWEN27B_WEIGHT_ROLES["AttnQ"]
QWEN27B_ROLE_ATTN_K = QWEN27B_WEIGHT_ROLES["AttnK"]
QWEN27B_ROLE_ATTN_V = QWEN27B_WEIGHT_ROLES["AttnV"]
QWEN27B_ROLE_ATTN_O = QWEN27B_WEIGHT_ROLES["AttnO"]
QWEN27B_ROLE_MLP_GATE = QWEN27B_WEIGHT_ROLES["MlpGate"]
QWEN27B_ROLE_MLP_UP = QWEN27B_WEIGHT_ROLES["MlpUp"]
QWEN27B_ROLE_MLP_DOWN = QWEN27B_WEIGHT_ROLES["MlpDown"]
QWEN27B_ROLE_NORM_SCALE = QWEN27B_WEIGHT_ROLES["NormScale"]
QWEN27B_ROLE_MLP_NORM_SCALE = QWEN27B_WEIGHT_ROLES["MlpNormScale"]
QWEN27B_ROLE_GDN_NORM_SCALE = QWEN27B_WEIGHT_ROLES["GdnNormScale"]
QWEN27B_ROLE_GDN_INPUT_QKVZ = QWEN27B_WEIGHT_ROLES["GdnInputQkvz"]
QWEN27B_ROLE_GDN_INPUT_BA = QWEN27B_WEIGHT_ROLES["GdnInputBa"]
QWEN27B_ROLE_GDN_CONV = QWEN27B_WEIGHT_ROLES["GdnConv"]
QWEN27B_ROLE_GDN_A_LOG = QWEN27B_WEIGHT_ROLES["GdnALog"]
QWEN27B_ROLE_GDN_DT_BIAS = QWEN27B_WEIGHT_ROLES["GdnDtBias"]
QWEN27B_ROLE_GDN_GATE_NORM = QWEN27B_WEIGHT_ROLES["GdnGateNorm"]
QWEN27B_ROLE_GDN_OUT = QWEN27B_WEIGHT_ROLES["GdnOut"]
QWEN27B_ROLE_ATTN_Q_NORM = QWEN27B_WEIGHT_ROLES["AttnQNorm"]
QWEN27B_ROLE_ATTN_K_NORM = QWEN27B_WEIGHT_ROLES["AttnKNorm"]
QWEN27B_ROLE_LM_HEAD = QWEN27B_WEIGHT_ROLES["LmHead"]
QWEN27B_ROLE_EMBED_TABLE = QWEN27B_WEIGHT_ROLES["EmbedTable"]


def text_config_of(config: Mapping) -> Mapping:
    """Return the text sub-config. Qwen3.6-27B nests it under `text_config`
    because the checkpoint is multimodal; a text-only config is accepted too."""

    if "text_config" in config:
        return config["text_config"]
    return config


def layer_types_from_config(config: Mapping) -> Sequence[str]:
    """Read the explicit per-layer type list.

    Prefers the checkpoint's own `layer_types` array over re-deriving it from
    `full_attention_interval`, so the schema cannot drift from the weights.
    """

    from tapid.phase5b.reference_harness import LAYER_TYPE_FULL, LAYER_TYPE_LINEAR

    text = text_config_of(config)

    explicit = text.get("layer_types")
    if explicit:
        unknown = sorted({t for t in explicit if t not in (LAYER_TYPE_LINEAR, LAYER_TYPE_FULL)})
        if unknown:
            raise ValueError(f"config layer_types contains unsupported entries: {unknown}")
        return list(explicit)

    n_layers = text.get("num_hidden_layers")
    interval = text.get("full_attention_interval")
    if not n_layers or not interval:
        raise ValueError(
            "config has neither `layer_types` nor "
            "(`num_hidden_layers`, `full_attention_interval`); cannot derive layer pattern"
        )
    # Pattern is (interval-1) linear layers then one full-attention layer.
    return [
        LAYER_TYPE_FULL if (i + 1) % interval == 0 else LAYER_TYPE_LINEAR
        for i in range(n_layers)
    ]


def assert_text_only_supported(config: Mapping) -> None:
    """Fail loudly on the checkpoint features Phase 5b explicitly excludes.

    OVERVIEW §2 'Unsupported must be loud': vision, MTP, and quantization must
    raise rather than silently run a partial model.
    """

    problems = []
    if config.get("vision_config") is not None:
        problems.append("vision_config present (vision encoder execution is out of scope)")
    text = text_config_of(config)
    if text.get("mtp_num_hidden_layers"):
        problems.append(
            f"mtp_num_hidden_layers={text['mtp_num_hidden_layers']} (MTP is out of scope)"
        )
    if config.get("quantization_config") is not None:
        problems.append("quantization_config present (quantized checkpoints are out of scope)")

    if problems:
        raise NotImplementedError(
            "Qwen3.6-27B checkpoint carries unsupported features; text-prefill only:\n  - "
            + "\n  - ".join(problems)
            + "\nPass allow_unsupported=True to the caller only if those weights are "
              "genuinely unused by the path under test."
        )


# ---------------------------------------------------------------------------
# Introspective module resolution
# ---------------------------------------------------------------------------


def _try_submodule(root: torch.nn.Module, path: str) -> Optional[torch.nn.Module]:
    try:
        return root.get_submodule(path)
    except AttributeError:
        return None


def _resolve(root: torch.nn.Module, candidates: Sequence[str], what: str) -> str:
    """Return the first candidate path that resolves, else raise with context."""

    for path in candidates:
        if _try_submodule(root, path) is not None:
            return path
    available = sorted(name for name, _ in root.named_children())
    raise LookupError(
        f"could not resolve {what}: none of {list(candidates)} exist.\n"
        f"Top-level submodules present: {available}\n"
        "Add the correct path to the candidate list rather than renaming the dump."
    )


# Candidate paths, most-likely first. Extend these lists when a Transformers
# release moves things; never delete a working entry (older pins still use it).
_TEXT_ROOT_CANDIDATES = (
    "model.language_model",
    "language_model.model",
    "model",
    "language_model",
)
_EMBED_CANDIDATES = ("embed_tokens",)
_LAYERS_CANDIDATES = ("layers",)
_FINAL_NORM_CANDIDATES = ("norm", "final_layernorm", "final_norm")
_LM_HEAD_CANDIDATES = ("lm_head", "model.lm_head", "language_model.lm_head")

_INPUT_NORM_CANDIDATES = ("input_layernorm",)
_POST_ATTN_NORM_CANDIDATES = ("post_attention_layernorm",)
_MLP_CANDIDATES = ("mlp",)
_FULL_MIXER_CANDIDATES = ("self_attn", "attn", "attention")
_LINEAR_MIXER_CANDIDATES = ("linear_attn", "self_attn", "mixer")

# Mixer internals. These are the bisection points; if a release does not expose
# them as submodules the resolver reports them as OPTIONAL rather than failing,
# because a missing bisection point degrades debuggability, not correctness.
_LINEAR_INTERNALS = {
    "gdn_conv_out": ("conv1d",),
    "gdn_scan_out": ("scan", "recurrent", "core_attn"),
    "gdn_gate_out": ("norm", "out_norm", "gate_norm"),
}
_FULL_INTERNALS = {
    "attn_qk_norm_out": ("q_norm",),
    "attn_rope_out": ("rotary_emb", "rope"),
    "attn_probs_out": ("core_attn", "attn_probs"),
    "attn_gate_out": ("gate_proj", "output_gate"),
}


def build_hook_map(
    model: torch.nn.Module,
    layer_types: Sequence[str],
    *,
    include_mixer_internals: bool = True,
) -> "Dict[str, HookSpec]":
    """Build the dense dump-name -> HookSpec map for a loaded Qwen3.6-27B.

    Returns hooks in forward order. Mixer-internal dumps that a given
    Transformers release does not expose are omitted and reported by
    `missing_internal_dumps()`; every other dump point is mandatory and an
    unresolved one raises.
    """

    from tapid.phase5b.reference_harness import (
        DENSE_GLOBAL_PREFIX,
        DENSE_GLOBAL_SUFFIX,
        LAYER_TYPE_FULL,
        LAYER_TYPE_LINEAR,
        HookSpec,
    )

    text_root_path = _resolve(model, _TEXT_ROOT_CANDIDATES, "text decoder root")
    text_root = model.get_submodule(text_root_path)

    embed = _resolve(text_root, _EMBED_CANDIDATES, "embed_tokens")
    layers = _resolve(text_root, _LAYERS_CANDIDATES, "decoder layer list")
    final_norm = _resolve(text_root, _FINAL_NORM_CANDIDATES, "final norm")
    lm_head = _resolve(model, _LM_HEAD_CANDIDATES, "lm_head")

    n_present = len(model.get_submodule(f"{text_root_path}.{layers}"))
    if n_present != len(layer_types):
        raise ValueError(
            f"model has {n_present} decoder layers but layer_types lists "
            f"{len(layer_types)}; refusing to build a mismatched hook map"
        )

    hooks: "Dict[str, HookSpec]" = {}
    hooks[DENSE_GLOBAL_PREFIX[0]] = HookSpec(f"{text_root_path}.{embed}")

    for idx, layer_type in enumerate(layer_types):
        base = f"{text_root_path}.{layers}.{idx}"
        layer_mod = model.get_submodule(base)

        mixer_candidates = (
            _LINEAR_MIXER_CANDIDATES if layer_type == LAYER_TYPE_LINEAR else _FULL_MIXER_CANDIDATES
        )
        mixer = _resolve(layer_mod, mixer_candidates, f"layer {idx} ({layer_type}) mixer")
        input_norm = _resolve(layer_mod, _INPUT_NORM_CANDIDATES, f"layer {idx} input norm")
        post_norm = _resolve(layer_mod, _POST_ATTN_NORM_CANDIDATES, f"layer {idx} post-attn norm")
        mlp = _resolve(layer_mod, _MLP_CANDIDATES, f"layer {idx} mlp")

        hooks[f"layer.{idx}.input_norm_out"] = HookSpec(f"{base}.{input_norm}")

        if include_mixer_internals:
            mixer_mod = model.get_submodule(f"{base}.{mixer}")
            internals = _LINEAR_INTERNALS if layer_type == LAYER_TYPE_LINEAR else _FULL_INTERNALS
            for dump_suffix, candidates in internals.items():
                for cand in candidates:
                    if _try_submodule(mixer_mod, cand) is not None:
                        hooks[f"layer.{idx}.{dump_suffix}"] = HookSpec(f"{base}.{mixer}.{cand}")
                        break

        # A mixer module commonly returns (hidden, *rest); index 0 is the tensor.
        hooks[f"layer.{idx}.mixer_out"] = HookSpec(f"{base}.{mixer}", output_index=0)
        # `attn_residual_out` and `mlp_residual_out` are sums computed INSIDE the
        # decoder layer's forward, not module outputs. The decoder layer's own
        # output is `mlp_residual_out`; `attn_residual_out` needs either a custom
        # patch or derivation as (input_norm input + mixer_out). We hook the
        # layer itself for the former and let the caller derive the latter.
        hooks[f"layer.{idx}.post_attn_norm_out"] = HookSpec(f"{base}.{post_norm}")
        hooks[f"layer.{idx}.mlp_out"] = HookSpec(f"{base}.{mlp}")
        hooks[f"layer.{idx}.mlp_residual_out"] = HookSpec(base, output_index=0)

    hooks[DENSE_GLOBAL_SUFFIX[0]] = HookSpec(f"{text_root_path}.{final_norm}")
    hooks[DENSE_GLOBAL_SUFFIX[1]] = HookSpec(lm_head)
    return hooks


def missing_internal_dumps(
    hooks: Mapping[str, HookSpec], layer_types: Sequence[str]
) -> Sequence[str]:
    """Dump names the schema wants but this Transformers release does not expose.

    Report these loudly at capture time: each one is a bisection point the
    kernel authors lose. `attn_residual_out` is expected here — it is a sum
    inside the layer forward, not a module output (see build_hook_map).
    """

    from tapid.phase5b.reference_harness import dense_dump_names_for_layer

    wanted = []
    for idx, layer_type in enumerate(layer_types):
        wanted.extend(dense_dump_names_for_layer(idx, layer_type))
    return [name for name in wanted if name not in hooks]


# ---------------------------------------------------------------------------
# S0.5 — truncated fixture
# ---------------------------------------------------------------------------


def truncated_fixture_config(n_periods: int = 1, **overrides) -> Dict:
    """A 4*n_periods-layer Qwen3.6-27B-shaped text config for host tests.

    One period is exactly `3 x linear_attention + 1 x full_attention`, so a
    single period exercises BOTH mixer types and the full residual/MLP path
    while staying small enough to instantiate on CPU. Host tests must never
    require the ~54 GiB checkpoint (PROGRESS_step0 S0.5).

    Widths default to the real model's so shape bugs surface in the fixture;
    pass overrides (e.g. hidden_size=256) for a fast-instantiating variant.
    """

    if n_periods < 1:
        raise ValueError("n_periods must be >= 1")

    from tapid.phase5b.reference_harness import LAYER_TYPE_FULL, LAYER_TYPE_LINEAR

    interval = overrides.get("full_attention_interval", 4)
    n_layers = interval * n_periods

    cfg = dict(QWEN27B_TEXT_DEFAULTS)
    cfg.update(overrides)
    cfg["num_hidden_layers"] = n_layers
    cfg["full_attention_interval"] = interval
    cfg["layer_types"] = [
        LAYER_TYPE_FULL if (i + 1) % interval == 0 else LAYER_TYPE_LINEAR
        for i in range(n_layers)
    ]
    return {"model_type": "qwen3_5", "text_config": cfg, "tie_word_embeddings": False}


def tiny_fixture_config(n_periods: int = 1) -> Dict:
    """Fixture with real layer STRUCTURE but toy widths — for CPU unit tests."""

    return truncated_fixture_config(
        n_periods,
        hidden_size=128,
        intermediate_size=256,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        vocab_size=512,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
    )
