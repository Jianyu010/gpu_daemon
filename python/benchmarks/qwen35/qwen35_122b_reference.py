#!/usr/bin/env python3
"""Capture a four-layer FP32 HF reference for Qwen3.5-122B-A10B.

Only the text stack's first four layers are instantiated and loaded. BF16
checkpoint tensors are widened one at a time to FP32 on the selected GPU. The
resulting safetensors and manifest are written outside the repository.
"""

from __future__ import annotations

import argparse
from collections import OrderedDict, defaultdict
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time
from typing import Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[4]
for _path in (REPO_ROOT, REPO_ROOT / "python"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

MODEL_PREFIX = "model.language_model."
LAYER_COUNT = 4
EXPECTED_LAYER_TYPES = (
    "linear_attention", "linear_attention", "linear_attention", "full_attention"
)
DEFAULT_TOKEN_LENGTHS = (4, 32, 64, 1024)
MANIFEST_SCHEMA = "tapid.qwen35_122b.4layer.reference_manifest.v1"
ARTIFACT_SCHEMA = "tapid.qwen35_122b.4layer.reference.v1"
GLOBAL_PREFIX = ("embed_out",)
GLOBAL_SUFFIX = ("final_norm_out",)
PER_LAYER = (
    "pre_norm_out",
    "mixer_out",
    "router_logits",
    "router_topk_ids",
    "router_topk_weights",
    "expert_out",
    "recombine_out",
    "residual_out",
)
DEFAULT_PROMPTS = REPO_ROOT / "tests/st/real_weights/prompts.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def truncate_text_config(text_config, layer_count: int = LAYER_COUNT) -> list[str]:
    """Set a HF text config to its first `layer_count` declared layers."""

    full_types = list(getattr(text_config, "layer_types", ()))
    if layer_count <= 0 or len(full_types) < layer_count:
        raise ValueError(
            f"text config has {len(full_types)} layer types; cannot retain {layer_count}"
        )
    kept = full_types[:layer_count]
    if layer_count == LAYER_COUNT and tuple(kept) != EXPECTED_LAYER_TYPES:
        raise ValueError(
            f"first four layer types are {kept!r}, expected {EXPECTED_LAYER_TYPES!r}"
        )
    text_config.num_hidden_layers = layer_count
    text_config.layer_types = kept
    return kept


def select_checkpoint_tensors(
    model_keys: Sequence[str],
    weight_map: Mapping[str, str],
    prefix: str = MODEL_PREFIX,
) -> dict[str, tuple[str, str]]:
    """Map this truncated model's state keys to checkpoint keys and shard names."""

    selected = {}
    missing = []
    for model_key in model_keys:
        checkpoint_key = prefix + model_key
        shard = weight_map.get(checkpoint_key)
        if shard is None:
            missing.append(checkpoint_key)
        else:
            selected[model_key] = (checkpoint_key, shard)
    if missing:
        sample = ", ".join(missing[:8])
        more = " ..." if len(missing) > 8 else ""
        raise ValueError(f"checkpoint index is missing {len(missing)} truncated-model keys: {sample}{more}")
    return selected


def build_fixture_token_ids(tokenizer, prompts: Sequence[str], length: int) -> list[int]:
    """Build an exact-length deterministic stream: BOS once, prompt chunks + EOS."""

    if length <= 0:
        raise ValueError(f"token length must be positive, got {length}")
    chunks = [list(tokenizer.encode(prompt, add_special_tokens=False)) for prompt in prompts]
    chunks = [chunk for chunk in chunks if chunk]
    if not chunks:
        raise ValueError("fixture prompts produced no token ids")
    bos = getattr(tokenizer, "bos_token_id", None)
    eos = getattr(tokenizer, "eos_token_id", None)
    result = [] if bos is None else [int(bos)]
    cursor = 0
    while len(result) < length:
        result.extend(chunks[cursor % len(chunks)])
        cursor += 1
        if eos is not None and len(result) < length:
            result.append(int(eos))
    return result[:length]


def build_hook_map(text_model, layer_types: Sequence[str]):
    """Resolve the planned per-layer outputs against the loaded HF text model."""

    from tapid.phase5b.reference_harness import HookSpec

    if len(text_model.layers) != len(layer_types):
        raise ValueError(
            f"refusing to build a mismatched hook map: model has {len(text_model.layers)} "
            f"layers, config describes {len(layer_types)}"
        )
    hooks = OrderedDict()
    hooks["embed_out"] = HookSpec("embed_tokens")
    for layer_index, layer_type in enumerate(layer_types):
        prefix = f"layers.{layer_index}."
        mixer = "linear_attn" if layer_type == "linear_attention" else "self_attn"
        if layer_type not in ("linear_attention", "full_attention"):
            raise ValueError(f"layer {layer_index}: unsupported layer type {layer_type!r}")
        hooks[f"layer.{layer_index}.pre_norm_out"] = HookSpec(
            prefix + "input_layernorm"
        )
        hooks[f"layer.{layer_index}.mixer_out"] = HookSpec(
            prefix + mixer, 0 if layer_type == "full_attention" else None
        )
        hooks[f"layer.{layer_index}.router_logits"] = HookSpec(
            prefix + "mlp.gate", 0
        )
        hooks[f"layer.{layer_index}.router_topk_ids"] = HookSpec(
            prefix + "mlp.gate", 2
        )
        hooks[f"layer.{layer_index}.router_topk_weights"] = HookSpec(
            prefix + "mlp.gate", 1
        )
        hooks[f"layer.{layer_index}.expert_out"] = HookSpec(
            prefix + "mlp.experts"
        )
        hooks[f"layer.{layer_index}.recombine_out"] = HookSpec(prefix + "mlp")
        hooks[f"layer.{layer_index}.residual_out"] = HookSpec(f"layers.{layer_index}")
    hooks["final_norm_out"] = HookSpec("norm")
    return hooks


def capture_reference_dumps(text_model, input_ids: Sequence[int], layer_types: Sequence[str]):
    import torch

    from tapid.phase5b.reference_harness import HookSpec

    hook_map = build_hook_map(text_model, layer_types)
    captured = {}
    handles = []

    for dump_name, spec in hook_map.items():
        module = text_model.get_submodule(spec.module_path)

        def hook(_module, _inputs, output, *, name=dump_name, hook_spec=spec):
            value = output
            if hook_spec.output_index is not None:
                if not isinstance(value, (tuple, list)):
                    raise TypeError(f"{hook_spec.module_path} did not return a tuple/list")
                value = value[hook_spec.output_index]
            if not torch.is_tensor(value):
                raise TypeError(f"{name} hook produced {type(value).__name__}, not Tensor")
            captured[name] = value.detach().to(device="cpu").contiguous()

        handles.append(module.register_forward_hook(hook))

    was_training = text_model.training
    try:
        text_model.eval()
        device = next(text_model.parameters()).device
        ids = torch.tensor([list(input_ids)], dtype=torch.long, device=device)
        with torch.inference_mode():
            result = text_model(input_ids=ids, use_cache=False, return_dict=True)
        output = result.last_hidden_state if hasattr(result, "last_hidden_state") else result[0]
        final = captured.get("final_norm_out")
        if final is None or not torch.equal(final, output.detach().to(device="cpu")):
            raise RuntimeError("final_norm_out hook differs from the text model output")
    finally:
        for handle in handles:
            handle.remove()
        text_model.train(was_training)

    tokens = len(input_ids)
    ordered = OrderedDict()
    ordered["input_ids"] = torch.tensor(list(input_ids), dtype=torch.int64)
    for name in hook_map:
        if name not in captured:
            raise RuntimeError(f"reference hook did not observe {name}")
        tensor = captured[name]
        tensor = tensor.reshape(tokens, -1).contiguous()
        if name.endswith("router_topk_ids"):
            tensor = tensor.to(dtype=torch.int64)
        else:
            tensor = tensor.to(dtype=torch.float32)
            if not bool(torch.isfinite(tensor).all()):
                raise ValueError(f"{name} contains non-finite values")
        ordered[name] = tensor
    return ordered


def _materialize_rotary_buffers(text_model, text_config, device: str):
    """Recompute the text rotary embedding's non-persistent ``inv_freq`` buffers.

    The four-layer fixture is built under ``torch.device("meta")`` and then
    materialized with ``to_empty``. ``to_empty`` allocates uninitialized memory
    for tensors it cannot copy, and the rotary embedding registers ``inv_freq``
    (and its ``original_inv_freq`` shadow) with ``persistent=False``, so they are
    NOT part of ``state_dict`` and the weight-loading loop below never restores
    them. Their values are derived from the config, not the checkpoint, so after
    ``to_empty`` they are garbage — the reference would run the full-attention
    layers with a corrupted (identity/zero) RoPE and diverge from TAPID's correct
    positional RoPE. Recompute them from the config here.

    This is the layer-3 FA error that surfaced in G2.1: the reference's
    ``rope_cos`` was all-1.0 / ``rope_sin`` all-0.0 (angle 0 for every token),
    so the "error" was the reference, not TAPID.
    """

    import torch

    rotary = text_model.rotary_emb
    inv_freq, _ = rotary.compute_default_rope_parameters(
        text_config, device=torch.device(device))
    rotary.register_buffer("inv_freq", inv_freq, persistent=False)
    rotary.register_buffer("original_inv_freq", inv_freq.clone(), persistent=False)
    return inv_freq


def _load_text_model(checkpoint: Path, device: str, *, load_weights: bool, layer_count=LAYER_COUNT):
    import torch
    from safetensors import safe_open
    from transformers import AutoConfig
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeTextModel

    index_path = checkpoint / "model.safetensors.index.json"
    config_path = checkpoint / "config.json"
    if not index_path.is_file() or not config_path.is_file():
        raise FileNotFoundError(f"checkpoint needs config.json and model.safetensors.index.json: {checkpoint}")
    root_config = AutoConfig.from_pretrained(
        checkpoint, local_files_only=True, trust_remote_code=False
    )
    text_config = root_config.text_config
    layer_types = truncate_text_config(text_config, layer_count)
    # Keep the reference backend explicit and deterministic across runtime defaults.
    text_config._attn_implementation = "eager"
    with torch.device("meta"):
        text_model = Qwen3_5MoeTextModel(text_config)
    weight_map = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
    state = text_model.state_dict(keep_vars=True)
    selected = select_checkpoint_tensors(tuple(state.keys()), weight_map)
    n_parameters = sum(value.numel() for value in state.values())
    metadata = {
        "layer_types": layer_types,
        "hidden_size": int(text_config.hidden_size),
        "num_experts": int(text_config.num_experts),
        "top_k": int(text_config.num_experts_per_tok),
        "state_tensor_count": len(selected),
        "parameter_count": n_parameters,
        "fp32_parameter_bytes": n_parameters * 4,
        "source_index_sha256": sha256_file(index_path),
        "source_config_sha256": sha256_file(config_path),
    }
    if not load_weights:
        return text_model, root_config, text_config, layer_types, metadata
    if not torch.cuda.is_available() or not device.startswith("cuda"):
        raise RuntimeError("FP32 reference capture requires a CUDA device")
    free_bytes, total_bytes = torch.cuda.mem_get_info(torch.device(device))
    if free_bytes < metadata["fp32_parameter_bytes"] + (4 << 30):
        raise RuntimeError(
            f"GPU has {free_bytes / (1 << 30):.1f} GiB free; four-layer FP32 weights need "
            f"{metadata['fp32_parameter_bytes'] / (1 << 30):.1f} GiB plus runtime headroom"
        )
    text_model.to_empty(device=torch.device(device))
    _materialize_rotary_buffers(text_model, text_config, device)
    state = text_model.state_dict(keep_vars=True)
    by_shard = defaultdict(list)
    for model_key, (checkpoint_key, shard) in selected.items():
        by_shard[shard].append((model_key, checkpoint_key))
    with torch.no_grad():
        for shard, entries in sorted(by_shard.items()):
            shard_path = checkpoint / shard
            with safe_open(shard_path, framework="pt", device="cpu") as reader:
                available = set(reader.keys())
                for model_key, checkpoint_key in entries:
                    if checkpoint_key not in available:
                        raise ValueError(f"index maps {checkpoint_key} to {shard}, but the tensor is absent")
                    tensor = reader.get_tensor(checkpoint_key)
                    parameter = state[model_key]
                    if tuple(tensor.shape) != tuple(parameter.shape):
                        raise ValueError(
                            f"shape mismatch for {checkpoint_key}: checkpoint {tuple(tensor.shape)}, "
                            f"fixture {tuple(parameter.shape)}"
                        )
                    parameter.copy_(tensor.to(device=device, dtype=torch.float32))
                    del tensor
    torch.cuda.synchronize(torch.device(device))
    text_model.eval()
    metadata["model_device"] = str(device)
    metadata["gpu_name"] = torch.cuda.get_device_name(torch.device(device))
    metadata["gpu_total_bytes"] = total_bytes
    metadata["gpu_free_bytes_after_load"] = torch.cuda.mem_get_info(torch.device(device))[0]
    return text_model, root_config, text_config, layer_types, metadata


def load_streaming_text_model(checkpoint, device, layer_count):
    """Run the actual HF model while materializing one decoder layer at a time.

    Parameters are checkpoint BF16 widened exactly to FP32. Embedding/final norm
    stay resident; decoder parameters return to meta after each layer finishes.
    Hooks and forward control flow remain those of the installed HF model.
    """
    import torch
    from safetensors import safe_open
    model, root, config, types, info = _load_text_model(
        checkpoint, device, load_weights=False, layer_count=layer_count)
    if not torch.cuda.is_available():
        raise RuntimeError("streaming reference requires a queued CUDA device")
    weight_map = json.loads((checkpoint / "model.safetensors.index.json").read_text())["weight_map"]

    def materialize(module, prefix):
        module.to_empty(device=device)
        with torch.no_grad():
            for name, parameter in module.state_dict(keep_vars=True).items():
                key = MODEL_PREFIX + prefix + name
                with safe_open(str(checkpoint / weight_map[key]), framework="pt", device="cpu") as f:
                    value = f.get_tensor(key)
                    if value.shape != parameter.shape:
                        raise ValueError(f"shape mismatch for {key}")
                    parameter.copy_(value.to(device=device, dtype=torch.float32))

    materialize(model.embed_tokens, "embed_tokens.")
    materialize(model.norm, "norm.")
    _materialize_rotary_buffers(model, config, device)
    for index, layer in enumerate(model.layers):
        def before(module, inputs, *, layer_index=index):
            materialize(module, f"layers.{layer_index}.")
        def after(module, inputs, output):
            # CPU capture hooks retain outputs, not these borrowed parameters.
            module.to_empty(device="meta")
        layer.register_forward_pre_hook(before)
        layer.register_forward_hook(after)
    model.eval()
    info["gpu_name"] = torch.cuda.get_device_name(torch.device(device))
    info["streaming"] = True
    return model, root, config, types, info


def _tree_revision(checkpoint: Path):
    tree_dir = checkpoint / ".cache/huggingface/trees"
    revisions = sorted(path.stem for path in tree_dir.glob("*.json"))
    return revisions[0] if len(revisions) == 1 else None


def _write_json_atomic(path: Path, value: dict):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _save_artifact(path: Path, tensors: Mapping[str, object]):
    from safetensors.torch import save_file

    tmp = path.with_suffix(path.suffix + ".tmp")
    save_file(dict(tensors), str(tmp), metadata={"schema": ARTIFACT_SCHEMA})
    os.replace(tmp, path)


def _load_prompts(path: Path) -> list[str]:
    prompts = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(prompts, list) or not prompts or not all(isinstance(p, str) for p in prompts):
        raise ValueError(f"prompts file must contain a non-empty string list: {path}")
    return prompts


def parse_token_lengths(value: str) -> tuple[int, ...]:
    try:
        lengths = tuple(int(part) for part in value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("token lengths must be comma-separated integers") from exc
    if not lengths or any(length <= 0 for length in lengths) or len(set(lengths)) != len(lengths):
        raise argparse.ArgumentTypeError("token lengths must be unique positive integers")
    return lengths


def run(args) -> dict:
    import torch
    import transformers
    from transformers import AutoTokenizer

    checkpoint = args.checkpoint.resolve()
    prompts_path = args.prompts.resolve()
    prompts = _load_prompts(prompts_path)
    if args.stream and not args.check_only:
        text_model, root_config, text_config, layer_types, model_info = load_streaming_text_model(
            checkpoint, args.device, args.layers)
    else:
        text_model, root_config, text_config, layer_types, model_info = _load_text_model(
            checkpoint, args.device, load_weights=not args.check_only, layer_count=args.layers)
    manifest = {
        "schema": MANIFEST_SCHEMA,
        "artifact_schema": ARTIFACT_SCHEMA,
        "model": "Qwen3.5-122B-A10B",
        "checkpoint": str(checkpoint),
        "checkpoint_revision": _tree_revision(checkpoint),
        "transformers": transformers.__version__,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "python": platform.python_version(),
        "weights_dtype": "float32_exact_widening_of_bf16_checkpoint",
        "activation_dtype": "float32",
        "attention_backend": "eager",
        "prompts_file": str(prompts_path),
        "prompts_sha256": sha256_file(prompts_path),
        "input_construction": "BOS once; cycle prompts.json chunks encoded without special tokens; append EOS between chunks",
        "token_lengths": list(args.token_lengths),
        "layer_count": args.layers,
        "streaming": bool(args.stream),
        "layer_types": layer_types,
        "hidden_size": model_info["hidden_size"],
        "num_experts": model_info["num_experts"],
        "top_k": model_info["top_k"],
        "source_index_sha256": model_info["source_index_sha256"],
        "source_config_sha256": model_info["source_config_sha256"],
        "state_tensor_count": model_info["state_tensor_count"],
        "parameter_count": model_info["parameter_count"],
        "fp32_parameter_bytes": model_info["fp32_parameter_bytes"],
        "dump_semantics": {
            "pre_norm_out": "input_layernorm output before the token mixer",
            "mixer_out": "token mixer output before the first residual add",
            "router_logits": "HF router linear output before softmax",
            "router_topk_weights": "renormalized top-k probabilities",
            "router_topk_ids": "selected expert indices",
            "expert_out": "weighted routed-expert sum before the shared expert",
            "recombine_out": "routed expert sum plus gated shared expert output",
            "residual_out": "decoder layer output after the MoE residual add",
            "final_norm_out": "text model final RMSNorm output (final hidden state)",
        },
        "artifacts": {},
    }
    if args.check_only:
        manifest["check_only"] = True
        return manifest

    tokenizer = AutoTokenizer.from_pretrained(
        checkpoint, local_files_only=True, trust_remote_code=False
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest["check_only"] = False
    manifest["device"] = args.device
    manifest["gpu_name"] = model_info["gpu_name"]
    manifest_path = args.output_dir / "manifest.json"
    _write_json_atomic(manifest_path, manifest)

    for length in args.token_lengths:
        input_ids = build_fixture_token_ids(tokenizer, prompts, length)
        request_started = time.monotonic()
        tensors = capture_reference_dumps(text_model, input_ids, layer_types)
        for name, tensor in tensors.items():
            if name == "input_ids":
                continue
            if name.endswith("router_logits"):
                expected = (length, model_info["num_experts"])
            elif name.endswith("router_topk_ids") or name.endswith("router_topk_weights"):
                expected = (length, model_info["top_k"])
            else:
                expected = (length, model_info["hidden_size"])
            if tuple(tensor.shape) != expected:
                raise ValueError(f"{name} has shape {tuple(tensor.shape)}, expected {expected}")
        artifact_name = f"tokens-{length:04d}.safetensors"
        artifact_path = args.output_dir / artifact_name
        _save_artifact(artifact_path, tensors)
        manifest["artifacts"][str(length)] = {
            "file": artifact_name,
            "sha256": sha256_file(artifact_path),
            "token_count": length,
            "input_ids": input_ids,
            "tensor_shapes": {key: list(value.shape) for key, value in tensors.items()},
            "elapsed_seconds": time.monotonic() - request_started,
        }
        _write_json_atomic(manifest_path, manifest)
        print(
            f"captured {length} tokens -> {artifact_path} "
            f"({len(tensors)} tensors, {manifest['artifacts'][str(length)]['elapsed_seconds']:.1f}s)",
            flush=True,
        )
        del tensors
    return manifest


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--prompts", type=Path, default=DEFAULT_PROMPTS)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--layers", type=int, choices=(4,48), default=4)
    parser.add_argument("--stream", action="store_true", help="materialize one HF decoder layer at a time")
    parser.add_argument("--token-lengths", type=parse_token_lengths, default=DEFAULT_TOKEN_LENGTHS)
    parser.add_argument("--check-only", action="store_true", help="validate config and four-layer tensor mapping without loading weights")
    args = parser.parse_args(argv)
    if args.layers == 48 and not args.stream and not args.check_only:
        parser.error("48-layer reference requires --stream")
    if not args.check_only and args.output_dir is None:
        parser.error("--output-dir is required unless --check-only is set")
    return args


def main(argv=None) -> int:
    try:
        result = run(parse_args(argv))
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
