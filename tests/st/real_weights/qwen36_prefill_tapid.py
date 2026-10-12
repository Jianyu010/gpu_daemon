#!/usr/bin/env python3
"""Replay saved Qwen3.6-27B embeddings through TAPID with BF16 weights/F32 activations."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path
from typing import Mapping

REPO_ROOT = Path(__file__).resolve().parents[3]
for _p in (REPO_ROOT, REPO_ROOT / "python"):
    _p = str(_p)
    if _p not in sys.path:
        sys.path.insert(0, _p)

from models.model_assembly.qwen3_6_27b_dense import prefill as common  # noqa: E402


MANIFEST_SCHEMA = "tapid.qwen36.prefill.tapid_manifest.v1"


def required_shards(weight_map: Mapping[str, str], *,
                    include_lm_head: bool = False) -> dict[str, str]:
    names = common.required_tensor_names(include_lm_head=include_lm_head)
    missing = [name for name in names if name not in weight_map]
    if missing:
        preview = ", ".join(missing[:8])
        suffix = f" (+{len(missing) - 8} more)" if len(missing) > 8 else ""
        raise ValueError(f"checkpoint index is missing required tensors: {preview}{suffix}")
    return {name: weight_map[name] for name in names}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_raw(checkpoint: Path, shards: Mapping[str, str]):
    import torch
    from safetensors import safe_open

    by_shard = {}
    for name, shard in shards.items():
        by_shard.setdefault(shard, []).append(name)
    raw = {}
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


def _checked(raw, name: str, shape: tuple[int, ...]):
    tensor = raw[name]
    if tuple(tensor.shape) != shape:
        raise ValueError(f"{name} has shape {tuple(tensor.shape)}, expected {shape}")
    return tensor


def _mlp_weights(raw, names, layer: int, _abi, *, tp_degree=1, tp_rank=0):
    from models.model_assembly.qwen3_6_27b_dense.qwen27b import (
        QWEN27B_ROLE_MLP_DOWN,
        QWEN27B_ROLE_MLP_GATE,
        QWEN27B_ROLE_MLP_NORM_SCALE,
        QWEN27B_ROLE_MLP_UP,
    )
    from tapid.bench.session import DenseWeight

    return [
        DenseWeight(
            layer,
            QWEN27B_ROLE_MLP_NORM_SCALE,
            common.qwen_rms_scale(
                _checked(raw, names["post_norm"], (common.HIDDEN,))
            ),
        ),
        DenseWeight(
            layer,
            QWEN27B_ROLE_MLP_GATE,
            common.linear_kmajor(
                common.shard_axis(_checked(
                    raw, names["mlp_gate"], (common.INTERMEDIATE, common.HIDDEN)
                ), axis=0, tp_degree=tp_degree, tp_rank=tp_rank)
            ),
        ),
        DenseWeight(
            layer,
            QWEN27B_ROLE_MLP_UP,
            common.linear_kmajor(
                common.shard_axis(_checked(
                    raw, names["mlp_up"], (common.INTERMEDIATE, common.HIDDEN)
                ), axis=0, tp_degree=tp_degree, tp_rank=tp_rank)
            ),
        ),
        DenseWeight(
            layer,
            QWEN27B_ROLE_MLP_DOWN,
            common.linear_kmajor(
                common.shard_axis(_checked(
                    raw, names["mlp_down"], (common.HIDDEN, common.INTERMEDIATE)
                ), axis=1, tp_degree=tp_degree, tp_rank=tp_rank)
            ),
        ),
    ]


def _gdn_weights(raw, names, layer: int, _abi, *, tp_degree=1, tp_rank=0):
    from models.model_assembly.qwen3_6_27b_dense.qwen27b import (
        QWEN27B_ROLE_GDN_A_LOG,
        QWEN27B_ROLE_GDN_CONV,
        QWEN27B_ROLE_GDN_DT_BIAS,
        QWEN27B_ROLE_GDN_GATE_NORM,
        QWEN27B_ROLE_GDN_INPUT_BA,
        QWEN27B_ROLE_GDN_INPUT_QKVZ,
        QWEN27B_ROLE_GDN_NORM_SCALE,
        QWEN27B_ROLE_GDN_OUT,
    )
    from tapid.bench.session import DenseWeight

    raw_projections = (
        _checked(raw, names["in_proj_qkv"], (10240, common.HIDDEN)),
        _checked(raw, names["in_proj_z"], (6144, common.HIDDEN)),
        _checked(raw, names["in_proj_b"], (48, common.HIDDEN)),
        _checked(raw, names["in_proj_a"], (48, common.HIDDEN)),
        _checked(raw, names["conv"], (10240, 1, 4)),
    )
    if tp_degree > 1:
        raw_projections = common.shard_gdn_projections(
            *raw_projections, tp_degree=tp_degree, tp_rank=tp_rank)
    projections = common.layout_gdn_projections(*raw_projections)
    return [
        DenseWeight(
            layer,
            QWEN27B_ROLE_GDN_NORM_SCALE,
            common.qwen_rms_scale(
                _checked(raw, names["input_norm"], (common.HIDDEN,))
            ),
        ),
        DenseWeight(layer, QWEN27B_ROLE_GDN_INPUT_QKVZ, projections["qkvz"]),
        DenseWeight(layer, QWEN27B_ROLE_GDN_INPUT_BA, projections["ba"]),
        DenseWeight(layer, QWEN27B_ROLE_GDN_CONV, projections["conv"]),
        DenseWeight(
            layer,
            QWEN27B_ROLE_GDN_A_LOG,
            common.shard_axis(_checked(raw, names["a_log"], (48,)),
                              axis=0, tp_degree=tp_degree, tp_rank=tp_rank),
        ),
        DenseWeight(
            layer,
            QWEN27B_ROLE_GDN_DT_BIAS,
            common.shard_axis(_checked(raw, names["dt_bias"], (48,)),
                              axis=0, tp_degree=tp_degree, tp_rank=tp_rank),
        ),
        DenseWeight(
            layer,
            QWEN27B_ROLE_GDN_GATE_NORM,
            _checked(raw, names["gate_norm"], (128,)).contiguous(),
        ),
        DenseWeight(
            layer,
            QWEN27B_ROLE_GDN_OUT,
            common.linear_kmajor(
                common.shard_axis(
                    _checked(raw, names["gdn_out"], (common.HIDDEN, 6144)),
                    axis=1, tp_degree=tp_degree, tp_rank=tp_rank)
            ),
        ),
    ]


def _fa_weights(raw, names, layer: int, _abi, *, tp_degree=1, tp_rank=0):
    from models.model_assembly.qwen3_6_27b_dense.qwen27b import (
        QWEN27B_ROLE_ATTN_K,
        QWEN27B_ROLE_ATTN_K_NORM,
        QWEN27B_ROLE_ATTN_O,
        QWEN27B_ROLE_ATTN_Q,
        QWEN27B_ROLE_ATTN_Q_NORM,
        QWEN27B_ROLE_ATTN_V,
        QWEN27B_ROLE_NORM_SCALE,
    )
    from tapid.bench.session import DenseWeight

    specs = (
        (QWEN27B_ROLE_NORM_SCALE, "input_norm", (common.HIDDEN,), False, True),
        (QWEN27B_ROLE_ATTN_Q, "attn_q", (12288, common.HIDDEN), True, False),
        (QWEN27B_ROLE_ATTN_K, "attn_k", (1024, common.HIDDEN), True, False),
        (QWEN27B_ROLE_ATTN_V, "attn_v", (1024, common.HIDDEN), True, False),
        (QWEN27B_ROLE_ATTN_Q_NORM, "attn_q_norm", (256,), False, True),
        (QWEN27B_ROLE_ATTN_K_NORM, "attn_k_norm", (256,), False, True),
        (QWEN27B_ROLE_ATTN_O, "attn_o", (common.HIDDEN, 6144), True, False),
    )
    out = []
    for role, key, shape, transpose, zero_centered_norm in specs:
        tensor = _checked(raw, names[key], shape)
        tensor = (
            common.layout_fa_q_gate(
                tensor, tp_degree=tp_degree, tp_rank=tp_rank)
            if key == "attn_q"
            else common.linear_kmajor(common.shard_axis(
                tensor, axis=1 if key == "attn_o" else 0,
                tp_degree=tp_degree, tp_rank=tp_rank)) if transpose
            else common.qwen_rms_scale(tensor) if zero_centered_norm
            else tensor.contiguous()
        )
        out.append(DenseWeight(layer, role, tensor))
    return out


def build_dense_weights(raw, abi, *, tp_degree=1, tp_rank=0,
                        output_head: bool = False):
    from models.model_assembly.qwen3_6_27b_dense.qwen27b import (
        QWEN27B_ROLE_GDN_NORM_SCALE,
        QWEN27B_ROLE_LM_HEAD,
    )
    from tapid.bench.session import DenseWeight

    weights = []
    for layer in range(common.NUM_LAYERS):
        layer_type = (
            "full_attention" if common.is_full_attention_layer(layer)
            else "linear_attention"
        )
        names = common.layer_tensor_names(layer, layer_type)
        weights.extend(
            _fa_weights(raw, names, layer, abi, tp_degree=tp_degree, tp_rank=tp_rank)
            if layer_type == "full_attention"
            else _gdn_weights(raw, names, layer, abi, tp_degree=tp_degree, tp_rank=tp_rank)
        )
        weights.extend(_mlp_weights(
            raw, names, layer, abi, tp_degree=tp_degree, tp_rank=tp_rank))
    weights.append(DenseWeight(
        63,
        QWEN27B_ROLE_GDN_NORM_SCALE,
        common.qwen_rms_scale(
            _checked(raw, common.FINAL_NORM_NAME, (common.HIDDEN,))
        ),
    ))
    if output_head:
        # The head SOP is stamped layer 63, so the model-global lm_head binds
        # into layer 63's slot for its role (same convention as the final-norm
        # scale borrow above).
        weights.append(DenseWeight(
            63,
            QWEN27B_ROLE_LM_HEAD,
            common.linear_kmajor(
                _checked(raw, common.LM_HEAD_NAME, (common.VOCAB, common.HIDDEN))
            ),
        ))
    expected = 754 if output_head else 753
    keys = [(weight.layer_idx, weight.role) for weight in weights]
    if len(weights) != expected or len(set(keys)) != expected:
        raise ValueError(
            f"DenseWeight bundle must contain {expected} unique layer/role "
            f"keys, got {len(weights)} entries and {len(set(keys))} unique keys"
        )
    return weights


def build_deployment_weights(raw, abi, deployment):
    """Return one host weight bundle per logical TP device for Session.load_model."""

    if deployment.tp_degree == 1:
        return build_dense_weights(raw, abi)
    logical_ids = [device for device in range(8)
                   if deployment.tp_group & (1 << device)]
    if len(logical_ids) != deployment.tp_degree:
        raise ValueError("TP group size must equal tp_degree")
    return {
        device: build_dense_weights(raw, abi,
                                    tp_degree=deployment.tp_degree, tp_rank=rank)
        for rank, device in enumerate(logical_ids)
    }


def _load_manifest(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"manifest is missing: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value.get("prompts"), dict):
        raise ValueError(f"manifest has no prompts object: {path}")
    return value


def _existing_manifest(path: Path, expected: dict) -> dict:
    if not path.exists():
        return {**expected, "prompts": {}}
    current = _load_manifest(path)
    for key, value in expected.items():
        if current.get(key) != value:
            raise ValueError(
                f"existing TAPID manifest {key}={current.get(key)!r}, "
                f"expected {value!r}"
            )
    return current


def run(args) -> dict:
    import torch
    from tapid.bench.abi import Abi, DTYPE_F32
    from tapid.bench.session import Session

    checkpoint = args.checkpoint.resolve()
    index_path = checkpoint / "model.safetensors.index.json"
    if not index_path.is_file():
        raise FileNotFoundError(f"checkpoint index is missing: {index_path}")
    index = json.loads(index_path.read_text(encoding="utf-8"))
    if not isinstance(index.get("weight_map"), dict):
        raise ValueError(f"{index_path} has no weight_map object")
    shards = required_shards(index["weight_map"])

    reference_manifest = _load_manifest(args.reference_dir / "manifest.json")
    prompts = common.load_prompts(args.prompts)
    selected = common.parse_prompt_indices(args.prompt_indices, len(prompts))
    expected_provenance = {
        "model_id": common.MODEL_ID,
        "revision": common.REVISION,
        "index_sha256": _sha256(index_path),
        "prompts_sha256": common.prompts_sha256(prompts),
    }
    for key, value in expected_provenance.items():
        if reference_manifest.get(key) != value:
            raise ValueError(
                f"reference manifest {key}={reference_manifest.get(key)!r}, "
                f"expected {value!r}"
            )
    for prompt_index in selected:
        if str(prompt_index) not in reference_manifest["prompts"]:
            raise ValueError(f"reference prompt {prompt_index} has not been captured")

    abi = Abi(args.lib)
    load_started = time.monotonic()
    raw = _load_raw(checkpoint, shards)
    weights = build_dense_weights(raw, abi)
    del raw
    weight_prepare_seconds = time.monotonic() - load_started

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_boundary = (
        f"prefix_{args.prefix_steps}" if args.prefix_steps else args.boundary
    )
    expected_manifest = {
        "schema": MANIFEST_SCHEMA,
        **expected_provenance,
        "checkpoint": str(checkpoint),
        "weight_storage_dtype": "bfloat16",
        "rmsnorm_checkpoint_semantics": "zero_centered_materialized_bf16_scale",
        "activation_dtype": "float32",
        "boundary": output_boundary,
        "final_norm_alias": (
            "layer=63,role=GdnNormScale"
            if output_boundary == "final" else None
        ),
        "weight_binding_count": len(weights),
    }
    manifest_path = args.output_dir / "manifest.json"
    manifest = _existing_manifest(manifest_path, expected_manifest)

    session_started = time.monotonic()
    with Session([args.gpu], synthetic_experts=False, abi=abi) as session:
        bind_started = time.monotonic()
        session.bind_weights_from_host(
            0, weights, timeout_ms=args.timeout_ms
        )
        bind_seconds = time.monotonic() - bind_started
        session.launch()
        time.sleep(0.3)
        pipeline = (
            common.production_prefix_pipeline(abi, steps=args.prefix_steps)
            if args.prefix_steps else common.production_pipeline(
                abi, include_final_norm=args.boundary == "final"
            )
        )
        session.set_program(pipeline.payload(), timeout_ms=args.timeout_ms)
        for prompt_index in selected:
            entry = reference_manifest["prompts"][str(prompt_index)]
            tokens = int(entry["token_count"])
            reference = common.load_reference_artifact(
                args.reference_dir / entry["artifact"], expected_tokens=tokens
            )
            embedding = reference["embedding"].contiguous()
            request_id = 0x1210_0000 + prompt_index
            request_started = time.monotonic()
            session.submit(
                request_id,
                embedding,
                tokens,
                common.HIDDEN,
                dtype=DTYPE_F32,
            )
            values, rows, cols = session.fetch(
                request_id,
                tokens * common.HIDDEN,
                timeout_ms=args.timeout_ms,
            )
            if (rows, cols) != (tokens, common.HIDDEN):
                raise RuntimeError(
                    f"prompt {prompt_index} returned {rows}x{cols}, expected "
                    f"{tokens}x{common.HIDDEN}"
                )
            output = torch.tensor(values, dtype=torch.float32).reshape(
                tokens, common.HIDDEN
            ).contiguous()
            if not bool(torch.isfinite(output).all()):
                raise ValueError(f"prompt {prompt_index} TAPID output is non-finite")
            artifact_name = f"prompt-{prompt_index:02d}.safetensors"
            common.save_tensor_artifact(
                args.output_dir / artifact_name,
                {"output": output},
                schema=common.TAPID_ARTIFACT_SCHEMA,
            )
            manifest["prompts"][str(prompt_index)] = {
                "artifact": artifact_name,
                "prompt": prompts[prompt_index],
                "token_count": tokens,
                "shape": [tokens, common.HIDDEN],
                "elapsed_seconds": time.monotonic() - request_started,
            }
            manifest_path.write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True)
                + "\n",
                encoding="utf-8",
            )

    manifest.update({
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(args.gpu),
        "tapid_library": str(abi.path.resolve()),
        "weight_prepare_seconds": weight_prepare_seconds,
        "weight_bind_seconds": bind_seconds,
        "session_seconds": time.monotonic() - session_started,
    })
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--prompts", type=Path, default=Path(__file__).with_name("prompts.json")
    )
    parser.add_argument("--prompt-indices")
    parser.add_argument("--boundary", choices=("final", "decoder"), default="final")
    parser.add_argument(
        "--prefix-steps",
        type=int,
        help="diagnostic: stop after N decoder nodes, where N is in [1, 128]",
    )
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--lib", type=Path)
    parser.add_argument("--timeout-ms", type=int, default=7_200_000)
    args = parser.parse_args(argv)
    if args.timeout_ms <= 0:
        parser.error("--timeout-ms must be positive")
    if args.prefix_steps is not None and not 1 <= args.prefix_steps <= 128:
        parser.error("--prefix-steps must be in [1, 128]")
    return args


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
