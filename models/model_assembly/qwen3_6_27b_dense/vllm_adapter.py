"""Model-specific assembly for driving Qwen3.6-27B prefill from vLLM.

This is the model half of the vLLM integration contract (see
``docs/vllm_integration.md``); the generic half is ``python/tapid_vllm``.
Everything here is ADDITIVE to TAPID: it reads the official HF checkpoint,
converts it into the DenseWeight layouts the kernels already consume, and
returns the compiled prefill program. No kernel, core, or SOP file is touched.

The single weight copy
----------------------
``load_decoder_weights`` materializes the 752-tensor decoder bundle ONCE, on
the host, in TAPID's layout. The engine binds those host tensors with
``bind_weights_from_host``; TAPID copies them into its arena, and that arena
is then the ONLY full copy of the decoder weights in memory. The engine's own
model keeps real weights for exactly three tensors (``load_skeleton_tensors``):
the token embedding (TAPID's submit takes token embeddings as its input), the
final RMSNorm scale (the program boundary is the decoder output, not the
final norm, so the engine applies the norm itself), and lm_head (the engine
samples from it). Every other parameter is freed by the engine after binding.

Program
-------
``decoder_program_payload`` is the folded 64-layer prefill program WITHOUT the
final norm node (``include_final_norm=False``): the qwen27b_final_norm SOP
consumes an F32 scale bound as a layer-63 GdnNormScale alias, and skipping it
is what lets vLLM own the final norm with real weights. The proven numeric
configuration is BF16 weights with F32 activations (submit DTYPE_F32).
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

from tapid.bench.abi import KV_KIND_PAGED_APPEND, KV_KIND_FIXED_STATE
from tapid.bench.session import DenseWeight

from .prefill import (
    FINAL_NORM_NAME,
    HIDDEN,
    INTERMEDIATE,
    MODEL_ID,
    NUM_LAYERS,
    REVISION,
    is_full_attention_layer,
    layer_tensor_names,
    layout_fa_q_gate,
    layout_gdn_projections,
    linear_kmajor,
    production_pipeline,
    qwen_rms_scale,
)
from .qwen27b import (
    QWEN27B_TEXT_DEFAULTS,
    QWEN27B_ROLE_ATTN_K,
    QWEN27B_ROLE_ATTN_K_NORM,
    QWEN27B_ROLE_ATTN_O,
    QWEN27B_ROLE_ATTN_Q,
    QWEN27B_ROLE_ATTN_Q_NORM,
    QWEN27B_ROLE_ATTN_V,
    QWEN27B_ROLE_EMBED_TABLE,
    QWEN27B_ROLE_GDN_A_LOG,
    QWEN27B_ROLE_GDN_CONV,
    QWEN27B_ROLE_GDN_DT_BIAS,
    QWEN27B_ROLE_GDN_GATE_NORM,
    QWEN27B_ROLE_GDN_INPUT_BA,
    QWEN27B_ROLE_GDN_INPUT_QKVZ,
    QWEN27B_ROLE_GDN_NORM_SCALE,
    QWEN27B_ROLE_GDN_OUT,
    QWEN27B_ROLE_LM_HEAD,
    QWEN27B_ROLE_MLP_DOWN,
    QWEN27B_ROLE_MLP_GATE,
    QWEN27B_ROLE_MLP_NORM_SCALE,
    QWEN27B_ROLE_MLP_UP,
    QWEN27B_ROLE_NORM_SCALE,
)

__all__ = [
    "DECODER_WEIGHT_COUNT",
    "FINAL_NORM_NAME",
    "HIDDEN",
    "KV_EMBED_LAYER",
    "KV_FA_STRIDE_ELEMS",
    "KV_GDN_REGION_ELEMS",
    "MAX_PREFILL_TOKENS",
    "MODEL_ID",
    "NUM_LAYERS",
    "REVISION",
    "arena_nbytes",
    "configure_decode",
    "decoder_program_payload",
    "load_decode_tail_weights",
    "load_decoder_weights",
    "load_skeleton_tensors",
]

# 48 GDN layers x 12 tensors + 16 full-attention layers x 11. The bench st
# test binds 753 by aliasing the final norm as a layer-63 GdnNormScale; the
# vLLM engine applies the final norm itself, so this bundle carries exactly
# the decoder weights.
DECODER_WEIGHT_COUNT = sum(
    11 if is_full_attention_layer(layer) else 12
    for layer in range(NUM_LAYERS)
)

# Runner-side cap on the row count a single submit may carry; must stay at or
# below the core envelope (capacity.cuh kMaxTokens). Equals the A100
# PROFILE=a100 build (2560); core-default builds (10240) allow more, and the
# runner simply stays conservative until the value is exported over the ABI.
MAX_PREFILL_TOKENS = 2560

# Checkpoint-side candidate names for the skeleton tensors. The official
# Qwen3.6-27B checkpoint keeps the VL-style "model.language_model." prefix;
# community text-only exports sometimes strip it.
_EMBED_CANDIDATES = (
    "model.language_model.embed_tokens.weight",
    "model.embed_tokens.weight",
)
_NORM_CANDIDATES = (FINAL_NORM_NAME, "model.norm.weight")
_LM_HEAD_CANDIDATES = ("lm_head.weight",)


def _checkpoint_index(checkpoint: Path) -> dict[str, str]:
    index_path = checkpoint / "model.safetensors.index.json"
    if not index_path.is_file():
        raise FileNotFoundError(f"checkpoint index is missing: {index_path}")
    index = json.loads(index_path.read_text(encoding="utf-8"))
    if not isinstance(index.get("weight_map"), dict):
        raise ValueError(f"{index_path} has no weight_map object")
    return index["weight_map"]


def _shards_for(weight_map: dict[str, str], names: list[str]) -> dict[str, list[str]]:
    missing = [name for name in names if name not in weight_map]
    if missing:
        preview = ", ".join(missing[:8])
        suffix = f" (+{len(missing) - 8} more)" if len(missing) > 8 else ""
        raise ValueError(f"checkpoint index is missing required tensors: {preview}{suffix}")
    by_shard: dict[str, list[str]] = {}
    for name in names:
        by_shard.setdefault(weight_map[name], []).append(name)
    return by_shard


def _load_raw(checkpoint: Path, by_shard: dict[str, list[str]]) -> dict[str, torch.Tensor]:
    from safetensors import safe_open

    raw: dict[str, torch.Tensor] = {}
    for shard, names in sorted(by_shard.items()):
        path = checkpoint / shard
        if not path.is_file():
            raise FileNotFoundError(f"checkpoint shard is missing: {path}")
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            available = set(handle.keys())
            absent = [name for name in names if name not in available]
            if absent:
                raise ValueError(
                    f"{shard} header is missing indexed tensors: {', '.join(absent)}"
                )
            for name in names:
                tensor = handle.get_tensor(name)
                if tensor.dtype != torch.bfloat16:
                    raise ValueError(
                        f"{name} has checkpoint dtype {tensor.dtype}, expected bfloat16"
                    )
                raw[name] = tensor
    return raw


def _checked(raw, name: str, shape: tuple[int, ...]) -> torch.Tensor:
    tensor = raw[name]
    if tuple(tensor.shape) != shape:
        raise ValueError(f"{name} has shape {tuple(tensor.shape)}, expected {shape}")
    return tensor


def _fa_weights(raw, names, layer: int) -> list[DenseWeight]:
    specs = (
        (QWEN27B_ROLE_NORM_SCALE, "input_norm", (HIDDEN,), False, True),
        (QWEN27B_ROLE_ATTN_Q, "attn_q", (12288, HIDDEN), True, False),
        (QWEN27B_ROLE_ATTN_K, "attn_k", (1024, HIDDEN), True, False),
        (QWEN27B_ROLE_ATTN_V, "attn_v", (1024, HIDDEN), True, False),
        (QWEN27B_ROLE_ATTN_Q_NORM, "attn_q_norm", (256,), False, True),
        (QWEN27B_ROLE_ATTN_K_NORM, "attn_k_norm", (256,), False, True),
        (QWEN27B_ROLE_ATTN_O, "attn_o", (HIDDEN, 6144), True, False),
    )
    out = []
    for role, key, shape, transpose, zero_centered_norm in specs:
        tensor = _checked(raw, names[key], shape)
        tensor = (
            layout_fa_q_gate(tensor) if key == "attn_q"
            else linear_kmajor(tensor) if transpose
            else qwen_rms_scale(tensor) if zero_centered_norm
            else tensor.contiguous()
        )
        out.append(DenseWeight(layer, role, tensor))
    return out


def _gdn_weights(raw, names, layer: int) -> list[DenseWeight]:
    projections = layout_gdn_projections(
        _checked(raw, names["in_proj_qkv"], (10240, HIDDEN)),
        _checked(raw, names["in_proj_z"], (6144, HIDDEN)),
        _checked(raw, names["in_proj_b"], (48, HIDDEN)),
        _checked(raw, names["in_proj_a"], (48, HIDDEN)),
        _checked(raw, names["conv"], (10240, 1, 4)),
    )
    return [
        DenseWeight(
            layer,
            QWEN27B_ROLE_GDN_NORM_SCALE,
            qwen_rms_scale(_checked(raw, names["input_norm"], (HIDDEN,))),
        ),
        DenseWeight(layer, QWEN27B_ROLE_GDN_INPUT_QKVZ, projections["qkvz"]),
        DenseWeight(layer, QWEN27B_ROLE_GDN_INPUT_BA, projections["ba"]),
        DenseWeight(layer, QWEN27B_ROLE_GDN_CONV, projections["conv"]),
        DenseWeight(
            layer, QWEN27B_ROLE_GDN_A_LOG,
            _checked(raw, names["a_log"], (48,)).contiguous(),
        ),
        DenseWeight(
            layer, QWEN27B_ROLE_GDN_DT_BIAS,
            _checked(raw, names["dt_bias"], (48,)).contiguous(),
        ),
        DenseWeight(
            layer, QWEN27B_ROLE_GDN_GATE_NORM,
            _checked(raw, names["gate_norm"], (128,)).contiguous(),
        ),
        DenseWeight(
            layer, QWEN27B_ROLE_GDN_OUT,
            linear_kmajor(_checked(raw, names["gdn_out"], (HIDDEN, 6144))),
        ),
    ]


def _mlp_weights(raw, names, layer: int) -> list[DenseWeight]:
    return [
        DenseWeight(
            layer,
            QWEN27B_ROLE_MLP_NORM_SCALE,
            qwen_rms_scale(_checked(raw, names["post_norm"], (HIDDEN,))),
        ),
        DenseWeight(
            layer, QWEN27B_ROLE_MLP_GATE,
            linear_kmajor(_checked(raw, names["mlp_gate"], (INTERMEDIATE, HIDDEN))),
        ),
        DenseWeight(
            layer, QWEN27B_ROLE_MLP_UP,
            linear_kmajor(_checked(raw, names["mlp_up"], (INTERMEDIATE, HIDDEN))),
        ),
        DenseWeight(
            layer, QWEN27B_ROLE_MLP_DOWN,
            linear_kmajor(_checked(raw, names["mlp_down"], (HIDDEN, INTERMEDIATE))),
        ),
    ]


def load_decoder_weights(checkpoint: str | Path) -> list[DenseWeight]:
    """Convert the official HF checkpoint into the TAPID decoder bundle.

    Host, BF16, TAPID layout -- exactly what bind_weights_from_host expects.
    The returned tensors must stay alive for the process lifetime (the weight
    upload copies from them); the engine keeps the list as its keepalive.
    """
    checkpoint = Path(checkpoint)
    weight_map = _checkpoint_index(checkpoint)

    names = []
    for layer in range(NUM_LAYERS):
        layer_type = (
            "full_attention" if is_full_attention_layer(layer)
            else "linear_attention"
        )
        names.extend(layer_tensor_names(layer, layer_type).values())
    raw = _load_raw(checkpoint, _shards_for(weight_map, names))

    weights: list[DenseWeight] = []
    for layer in range(NUM_LAYERS):
        layer_type = (
            "full_attention" if is_full_attention_layer(layer)
            else "linear_attention"
        )
        layer_names = layer_tensor_names(layer, layer_type)
        weights.extend(
            _fa_weights(raw, layer_names, layer)
            if layer_type == "full_attention"
            else _gdn_weights(raw, layer_names, layer)
        )
        weights.extend(_mlp_weights(raw, layer_names, layer))
    del raw

    keys = [(weight.layer_idx, weight.role) for weight in weights]
    if len(weights) != DECODER_WEIGHT_COUNT or len(set(keys)) != DECODER_WEIGHT_COUNT:
        raise ValueError(
            f"decoder bundle must contain {DECODER_WEIGHT_COUNT} unique "
            f"layer/role keys, got {len(weights)} entries and "
            f"{len(set(keys))} unique keys"
        )
    return weights


def load_skeleton_tensors(checkpoint: str | Path) -> dict[str, torch.Tensor]:
    """The tensors the vLLM model keeps real: embed, final norm, lm_head.

    Keys use the checkpoint's own names; the engine feeds them through
    ``model.load_weights``, whose ``hf_to_vllm_mapper`` strips the
    ``model.language_model.`` prefix. lm_head may be absent (returned dict
    without it) when the checkpoint ties it to the embedding -- the engine
    checks its config before requiring it.
    """
    checkpoint = Path(checkpoint)
    weight_map = _checkpoint_index(checkpoint)

    found: dict[str, str] = {}
    for candidates, key in (
        (_EMBED_CANDIDATES, "embed"),
        (_NORM_CANDIDATES, "norm"),
        (_LM_HEAD_CANDIDATES, "lm_head"),
    ):
        for candidate in candidates:
            if candidate in weight_map:
                found[key] = candidate
                break
    if "embed" not in found or "norm" not in found:
        raise ValueError(
            f"checkpoint index lacks the skeleton tensors: found={found}, "
            f"looked for embed in {_EMBED_CANDIDATES} and norm in {_NORM_CANDIDATES}"
        )

    raw = _load_raw(checkpoint, _shards_for(weight_map, list(found.values())))
    return {name: raw[name].contiguous() for name in found.values()}


def decoder_program_payload(abi, *, output_head: bool = False,
                            embed_entry: bool = False):
    """Compile the 64-layer prefill program into a payload.

    output_head=False (measurement path): program ends on the last MLP — the
    terminal output is [T, hidden] pre-final-norm states, and the engine owns
    the final norm + lm_head.
    output_head=True (decode path, issue #190): program ends on the 3-stage
    head SOP (final RMSNorm -> sub-blocked lm_head -> argmax) — the terminal
    output is [T, 2] (token id at col 1), which is exactly the contract the
    decode back edge reads. The decode tail weights must be bound
    (load_decode_tail_weights) for the head stages to resolve their weights.
    embed_entry=True (review 1.3): prepend the model's Embed SOP as the entry
    node — the program takes [T, 1] F32 token ids and gathers the vocabulary
    rows itself (the host no longer uploads gathered hidden states).
    """
    return production_pipeline(
        abi, include_final_norm=output_head, output_head=output_head,
        embed_entry=embed_entry,
    ).payload()


# ---------------------------------------------------------------------------
# Issue #190 decode: kv_cache_mgr geometry + decode tail weights.
# ---------------------------------------------------------------------------

# Mirrors model_spec.cuh kFaKvStrideElems / kGdn* — derived here from the text
# config so python and CUDA disagree loudly (the configure call validates the
# region sizing on the device side too).
KV_FA_STRIDE_ELEMS = (
    2 * QWEN27B_TEXT_DEFAULTS["num_key_value_heads"]
    * QWEN27B_TEXT_DEFAULTS["head_dim"]
)
_KV_GDN_SSM_ELEMS = (
    QWEN27B_TEXT_DEFAULTS["linear_num_value_heads"]
    * QWEN27B_TEXT_DEFAULTS["linear_value_head_dim"]
    * QWEN27B_TEXT_DEFAULTS["linear_key_head_dim"]
)
_KV_GDN_QKV_DIM = (
    2 * QWEN27B_TEXT_DEFAULTS["linear_num_key_heads"]
    * QWEN27B_TEXT_DEFAULTS["linear_key_head_dim"]
    + QWEN27B_TEXT_DEFAULTS["linear_num_value_heads"]
    * QWEN27B_TEXT_DEFAULTS["linear_value_head_dim"]
)
KV_GDN_REGION_ELEMS = _KV_GDN_SSM_ELEMS + (
    (QWEN27B_TEXT_DEFAULTS["linear_conv_kernel_dim"] - 1) * _KV_GDN_QKV_DIM
)
assert KV_FA_STRIDE_ELEMS == 2048 and KV_GDN_REGION_ELEMS == 817152, (
    "kv region geometry drifted from model_spec.cuh / design doc v2"
)

# The EmbedTable binding lives at this DenseWeight layer key: Node("embed", 0)
# (the entry SOP, review 1.3) resolves the vocabulary there, and stamping the
# gathered rows layer 0 keeps the downstream mixer-0 state binding unchanged.
KV_EMBED_LAYER = 0


def load_decode_tail_weights(checkpoint: str | Path) -> list[DenseWeight]:
    """The three weights the decode path needs bound INSIDE TAPID.

    output_head=True programs execute the final norm + lm_head + argmax on
    device, so their weights must live in the arena (the engine no longer
    applies them torch-side); and the device-side decode feed gathers the fed
    token's
    embedding row itself, which needs the embedding table under the
    EmbedTable role. Layouts mirror the existing conversions: the final norm
    rides layer 63's GdnNormScale slot (same alias as the head SOP binds),
    lm_head is K-major [hidden, vocab], the embed table stays in its native
    [vocab, hidden] row-major layout (the entry Embed SOP indexes rows
    directly).
    """
    checkpoint = Path(checkpoint)
    weight_map = _checkpoint_index(checkpoint)
    found: dict[str, str] = {}
    for candidates, key in (
        (_EMBED_CANDIDATES, "embed"),
        (_NORM_CANDIDATES, "norm"),
        (_LM_HEAD_CANDIDATES, "lm_head"),
    ):
        for candidate in candidates:
            if candidate in weight_map:
                found[key] = candidate
                break
    missing = {"embed", "norm", "lm_head"} - set(found)
    if missing:
        raise ValueError(
            "decode tail needs the untied skeleton tensors; missing "
            f"{sorted(missing)} (looked for embed in {_EMBED_CANDIDATES}, "
            f"norm in {_NORM_CANDIDATES}, lm_head in {_LM_HEAD_CANDIDATES})"
        )
    raw = _load_raw(checkpoint, _shards_for(weight_map, list(found.values())))
    return [
        DenseWeight(
            NUM_LAYERS - 1,
            QWEN27B_ROLE_GDN_NORM_SCALE,
            qwen_rms_scale(raw[found["norm"]]),
        ),
        DenseWeight(
            NUM_LAYERS - 1,
            QWEN27B_ROLE_LM_HEAD,
            linear_kmajor(raw[found["lm_head"]]),
        ),
        DenseWeight(
            KV_EMBED_LAYER,
            QWEN27B_ROLE_EMBED_TABLE,
            raw[found["embed"]].contiguous(),
        ),
    ]


def configure_decode(session, *, max_slots: int, max_len: int, eos_id: int,
                     timeout_ms: int = 10000,
                     filler: bool = False) -> None:
    """Arm the kv_cache_mgr + device-side decode loop for this model.

    Builds the per-layer kind vector from the model's 3+1 layer pattern and
    pushes the region geometry (FA stride 2048 elems, GDN region 817152
    elems). Call AFTER bind_weights_from_host (the entry Embed SOP resolves
    the vocabulary from the bound table at run time) and BEFORE arming any
    slot.

    filler=True (vLLM runner): the built-in page allocator stands down — page
    tables come entirely from session.kv_set_pages with the engine's block
    ids, and kv_alloc skips its internal pop/zero/tracking work.
    """
    kinds = [
        KV_KIND_PAGED_APPEND if is_full_attention_layer(layer) else KV_KIND_FIXED_STATE
        for layer in range(NUM_LAYERS)
    ]
    session.kv_configure(
        max_slots, max_len, kinds,
        paged_stride_elems=KV_FA_STRIDE_ELEMS,
        fixed_state_elems=KV_GDN_REGION_ELEMS,
        eos_id=eos_id,
        timeout_ms=timeout_ms,
    )
    if filler:
        session.kv_set_filler(True)


def arena_nbytes(weights: list[DenseWeight]) -> int:
    """Device bytes the weight upload will occupy -- the single full copy."""
    return sum(
        int(weight.data.numel()) * int(weight.data.element_size())
        for weight in weights
    )
