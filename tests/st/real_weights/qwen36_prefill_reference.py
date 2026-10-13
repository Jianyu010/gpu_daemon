#!/usr/bin/env python3
"""Capture Qwen3.6-27B embedding, pre-LM-head matrices, and per-row fp32
lm_head argmax with Transformers."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
for _p in (REPO_ROOT, REPO_ROOT / "python"):
    _p = str(_p)
    if _p not in sys.path:
        sys.path.insert(0, _p)

from models.model_assembly.qwen3_6_27b_dense import prefill as common  # noqa: E402


DEFAULT_PROMPTS = Path(__file__).with_name("prompts.json")
MANIFEST_SCHEMA = "tapid.qwen36.prefill.reference_manifest.v1"


def resolve_text_decoder(model):
    """Resolve the text stack without pinning one Transformers wrapper layout."""

    candidates = (
        "model.language_model",
        "language_model.model",
        "model",
        "language_model",
    )
    for path in candidates:
        try:
            module = model.get_submodule(path)
        except AttributeError:
            continue
        if all(hasattr(module, name) for name in ("embed_tokens", "layers", "norm")):
            return module
    children = sorted(name for name, _ in model.named_children())
    raise LookupError(
        f"could not resolve Qwen text decoder from {candidates}; "
        f"top-level children: {children}"
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _matrix(value, name: str, tokens: int):
    import torch

    if isinstance(value, (tuple, list)):
        value = value[0]
    if value.ndim == 3 and value.shape[0] == 1:
        value = value[0]
    result = value.detach().to(device="cpu", dtype=torch.float32).contiguous()
    if tuple(result.shape) != (tokens, common.HIDDEN):
        raise ValueError(
            f"{name} has shape {tuple(result.shape)}, expected "
            f"({tokens}, {common.HIDDEN})"
        )
    if not bool(torch.isfinite(result).all()):
        raise ValueError(f"{name} contains non-finite values")
    return result


def _capture_head_outputs(model, final_value, tokens: int):
    """Per-row (argmax token id, max logit) of the fp32 lm_head logits.

    These are the output-head reference values: the token id must match the
    daemon's argmax exactly, the max logit feeds the rel_rms metrics. Chunked
    so the [rows, vocab] logits matrix stays bounded on GPU.
    """
    import torch

    head = model.get_output_embeddings()
    if head is None:
        raise RuntimeError("model has no output embedding module for lm_head")
    if final_value.ndim == 3 and final_value.shape[0] == 1:
        # last_hidden_state arrives [1, tokens, hidden]; drop the batch axis
        # so the chunking below slices the sequence axis, not the batch axis
        # (with batch=1 that indexing sent the whole sequence through the
        # head per iteration and yielded empty slices past the first chunk).
        final_value = final_value[0]
    ids = torch.empty(tokens, dtype=torch.int64)
    values = torch.empty(tokens, 1, dtype=torch.float32)
    chunk_rows = 1024
    with torch.inference_mode():
        for begin in range(0, tokens, chunk_rows):
            end = min(begin + chunk_rows, tokens)
            logits = head(final_value[begin:end].to(head.weight.device)).float()
            chunk_max, chunk_ids = logits.max(dim=-1)
            ids[begin:end] = chunk_ids.detach().to("cpu")
            values[begin:end, 0] = chunk_max.detach().to("cpu")
    if not bool(torch.isfinite(values).all()):
        raise ValueError("captured max_logit contains non-finite values")
    return ids, values


def _existing_manifest(path: Path, expected: dict) -> dict:
    if not path.exists():
        return {**expected, "prompts": {}}
    current = json.loads(path.read_text(encoding="utf-8"))
    for key, value in expected.items():
        if current.get(key) != value:
            raise ValueError(
                f"existing reference manifest {key}={current.get(key)!r}, "
                f"expected {value!r}"
            )
    if not isinstance(current.get("prompts"), dict):
        raise ValueError("existing reference manifest has no prompts object")
    return current


def run(args) -> dict:
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    checkpoint = args.checkpoint.resolve()
    index_path = checkpoint / "model.safetensors.index.json"
    if not index_path.is_file():
        raise FileNotFoundError(f"checkpoint index is missing: {index_path}")
    prompts = common.load_prompts(args.prompts)
    selected = common.parse_prompt_indices(args.prompt_indices, len(prompts))
    prompt_hash = common.prompts_sha256(prompts)
    index_hash = _sha256(index_path)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    expected_manifest = {
        "schema": MANIFEST_SCHEMA,
        "model_id": common.MODEL_ID,
        "revision": common.REVISION,
        "checkpoint": str(checkpoint),
        "index_sha256": index_hash,
        "prompts_sha256": prompt_hash,
        "weights_dtype": "float32_exact_widening_of_bf16_checkpoint",
        "activation_dtype": "float32",
        "output_boundary": "final_rmsnorm_before_lm_head",
    }
    manifest_path = args.output_dir / "manifest.json"
    manifest = _existing_manifest(manifest_path, expected_manifest)

    load_started = time.monotonic()
    tokenizer = AutoTokenizer.from_pretrained(
        checkpoint, local_files_only=True, trust_remote_code=False
    )
    model = AutoModelForCausalLM.from_pretrained(
        checkpoint,
        dtype=torch.float32,
        device_map="balanced",
        attn_implementation="eager",
        low_cpu_mem_usage=True,
        local_files_only=True,
        trust_remote_code=False,
    )
    model.eval()
    text_decoder = resolve_text_decoder(model)
    if len(text_decoder.layers) != common.NUM_LAYERS:
        raise ValueError(
            f"text decoder has {len(text_decoder.layers)} layers, "
            f"expected {common.NUM_LAYERS}"
        )

    capture_layers = (
        common.parse_prompt_indices(args.capture_layers, common.NUM_LAYERS)
        if args.capture_layers else []
    )
    captured = {}

    def embedding_hook(_module, _inputs, output):
        captured["embedding"] = output

    def final_layer_hook(_module, _inputs, output):
        captured["decoder_output"] = output

    handles = [
        text_decoder.embed_tokens.register_forward_hook(embedding_hook),
        text_decoder.layers[-1].register_forward_hook(final_layer_hook),
    ]
    for layer_index in capture_layers:
        layer = text_decoder.layers[layer_index]
        if not hasattr(layer, "post_attention_layernorm"):
            raise AttributeError(
                f"layer {layer_index} has no post_attention_layernorm boundary"
            )

        def mixer_boundary_hook(_module, inputs, index=layer_index):
            captured[f"layer_{index:02d}_mixer_output"] = inputs[0]

        def layer_output_hook(_module, _inputs, output, index=layer_index):
            captured[f"layer_{index:02d}_output"] = output

        handles.extend((
            layer.post_attention_layernorm.register_forward_pre_hook(
                mixer_boundary_hook
            ),
            layer.register_forward_hook(layer_output_hook),
        ))
    load_seconds = time.monotonic() - load_started
    try:
        for index in selected:
            captured.clear()
            prompt = prompts[index]
            encoded = tokenizer(
                prompt,
                add_special_tokens=True,
                padding=False,
                return_tensors="pt",
            )
            input_ids = encoded["input_ids"]
            tokens = int(input_ids.shape[1])
            embedding_device = text_decoder.embed_tokens.weight.device
            request_started = time.monotonic()
            with torch.inference_mode():
                output = text_decoder(
                    input_ids=input_ids.to(embedding_device),
                    use_cache=False,
                    return_dict=True,
                )
            if "embedding" not in captured or "decoder_output" not in captured:
                raise RuntimeError("reference hooks did not observe both matrix boundaries")
            final_value = (
                output.last_hidden_state
                if hasattr(output, "last_hidden_state") else output[0]
            )
            argmax_ids, max_logit = _capture_head_outputs(model, final_value, tokens)
            tensors = {
                "input_ids": input_ids.to(device="cpu", dtype=torch.int64).contiguous(),
                "embedding": _matrix(captured["embedding"], "embedding", tokens),
                "decoder_output": _matrix(
                    captured["decoder_output"], "decoder_output", tokens
                ),
                "lm_head_input": _matrix(final_value, "lm_head_input", tokens),
                "argmax_ids": argmax_ids.contiguous(),
                "max_logit": max_logit.contiguous(),
            }
            for layer_index in capture_layers:
                for suffix in ("mixer_output", "output"):
                    key = f"layer_{layer_index:02d}_{suffix}"
                    if key not in captured:
                        raise RuntimeError(f"reference hook did not observe {key}")
                    tensors[key] = _matrix(captured[key], key, tokens)
            artifact_name = f"prompt-{index:02d}.safetensors"
            common.save_tensor_artifact(
                args.output_dir / artifact_name,
                tensors,
                schema=common.REFERENCE_ARTIFACT_SCHEMA,
            )
            token_ids = input_ids[0].tolist()
            manifest["prompts"][str(index)] = {
                "artifact": artifact_name,
                "prompt": prompt,
                "token_count": tokens,
                "input_ids": token_ids,
                "tokens": tokenizer.convert_ids_to_tokens(token_ids),
                "shape": [tokens, common.HIDDEN],
                "elapsed_seconds": time.monotonic() - request_started,
            }
            manifest_path.write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True)
                + "\n",
                encoding="utf-8",
            )
    finally:
        for handle in handles:
            handle.remove()

    manifest.update({
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda": torch.version.cuda,
        "gpus": [
            torch.cuda.get_device_name(device)
            for device in range(torch.cuda.device_count())
        ],
        "hf_device_map": {
            key: str(value) for key, value in getattr(model, "hf_device_map", {}).items()
        },
        "model_load_seconds": load_seconds,
    })
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--prompts", type=Path, default=DEFAULT_PROMPTS)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--prompt-indices",
        help="comma-separated prompt indices; default captures all ten",
    )
    parser.add_argument(
        "--capture-layers",
        help="optional comma-separated decoder layers for diagnostic boundaries",
    )
    return parser.parse_args(argv)


def main(argv=None) -> int:
    try:
        manifest = run(parse_args(argv))
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
