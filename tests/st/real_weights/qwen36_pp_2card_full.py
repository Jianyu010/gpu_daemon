#!/usr/bin/env python3
"""Run the full real-weight Qwen3.6-27B decoder as 32+32 TAPID PP."""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
for _p in (REPO_ROOT, REPO_ROOT / "python"):
    _p = str(_p)
    if _p not in sys.path:
        sys.path.insert(0, _p)

from models.model_assembly.qwen3_6_27b_dense import prefill as common  # noqa: E402
import qwen36_prefill_tapid as tap  # noqa: E402


CANONICAL_CHECKPOINT = Path("/models/Qwen3.6-27B")


def _layer_names(layers, *, include_final_norm=False):
    names = []
    for layer in layers:
        layer_type = (
            "full_attention" if common.is_full_attention_layer(layer)
            else "linear_attention"
        )
        names.extend(common.layer_tensor_names(layer, layer_type).values())
    if include_final_norm:
        names.append(common.FINAL_NORM_NAME)
    return names


def _build_layer_weights(raw, _abi, layers, *, include_final_norm=False):
    from models.model_assembly.qwen3_6_27b_dense.qwen27b import QWEN27B_ROLE_GDN_NORM_SCALE
    from tapid.bench.session import DenseWeight

    weights = []
    for layer in layers:
        layer_type = (
            "full_attention" if common.is_full_attention_layer(layer)
            else "linear_attention"
        )
        names = common.layer_tensor_names(layer, layer_type)
        weights.extend(
            tap._fa_weights(raw, names, layer, _abi)
            if layer_type == "full_attention"
            else tap._gdn_weights(raw, names, layer, _abi)
        )
        weights.extend(tap._mlp_weights(raw, names, layer, _abi))
    if include_final_norm:
        weights.append(
            DenseWeight(
                63,
                QWEN27B_ROLE_GDN_NORM_SCALE,
                common.qwen_rms_scale(
                    tap._checked(raw, common.FINAL_NORM_NAME, (common.HIDDEN,))
                ),
            )
        )
    keys = [(weight.layer_idx, weight.role) for weight in weights]
    if len(keys) != len(set(keys)):
        raise ValueError("per-device DenseWeight bundle contains duplicate keys")
    return weights


def _bind_half(session, logical_id, checkpoint, weight_map, abi, layers,
               *, include_final_norm, timeout_ms):
    names = _layer_names(layers, include_final_norm=include_final_norm)
    missing = [name for name in names if name not in weight_map]
    if missing:
        raise ValueError(f"checkpoint index misses {missing[0]}")
    shards = {name: weight_map[name] for name in names}
    started = time.monotonic()
    print(
        f"[gpu{logical_id}] loading layers {layers.start}..{layers.stop - 1}: "
        f"{len(names)} tensors from {len(set(shards.values()))} shards",
        flush=True,
    )
    raw = tap._load_raw(checkpoint, shards)
    weights = _build_layer_weights(
        raw, abi, layers, include_final_norm=include_final_norm
    )
    prepared = time.monotonic()
    nbytes = sum(int(weight.data.numel()) * int(weight.data.element_size())
                 for weight in weights)
    print(
        f"[gpu{logical_id}] prepared {len(weights)} weights "
        f"({nbytes / (1 << 30):.2f} GiB) in {prepared - started:.1f}s; binding",
        flush=True,
    )
    session.bind_weights_from_host(logical_id, weights, timeout_ms=timeout_ms)
    print(
        f"[gpu{logical_id}] bind complete in {time.monotonic() - prepared:.1f}s",
        flush=True,
    )
    del weights, raw
    gc.collect()


def run(args):
    import torch
    from tapid.bench.abi import Abi, DTYPE_F32
    from tapid.bench.session import Session

    checkpoint = args.checkpoint.resolve()
    canonical = CANONICAL_CHECKPOINT.resolve()
    if checkpoint != canonical:
        raise ValueError(
            f"full PP validation is locked to {canonical}, got {checkpoint}"
        )
    if args.gpu0 == args.gpu1:
        raise ValueError("--gpu0 and --gpu1 must name distinct physical GPUs")
    index_path = checkpoint / "model.safetensors.index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict):
        raise ValueError(f"{index_path} has no weight_map object")

    from safetensors import safe_open

    with safe_open(
        str(args.reference_artifact), framework="pt", device="cpu"
    ) as handle:
        tokens = int(handle.get_slice("embedding").get_shape()[0])
    reference = common.load_reference_artifact(
        args.reference_artifact, expected_tokens=tokens
    )
    embedding = reference["embedding"].contiguous()
    expected = reference["lm_head_input"].contiguous()
    abi = Abi(args.lib)
    pipeline = common.production_pp_2card_pipeline(abi)
    print(
        f"[program] {pipeline._n_steps} unrolled steps, "
        f"{len(pipeline._sections)} folded sections; input GPU0, output GPU1",
        flush=True,
    )

    session_started = time.monotonic()
    with Session([args.gpu0, args.gpu1], synthetic_experts=False, abi=abi) as session:
        _bind_half(
            session, 0, checkpoint, weight_map, abi, range(0, 32),
            include_final_norm=False, timeout_ms=args.timeout_ms,
        )
        _bind_half(
            session, 1, checkpoint, weight_map, abi, range(32, 64),
            include_final_norm=True, timeout_ms=args.timeout_ms,
        )
        session.launch()
        time.sleep(0.3)
        session.set_program(pipeline.payload(), timeout_ms=args.timeout_ms)
        request_id = 0x3636_2001
        started = time.monotonic()
        # Expert ids 0..63 are owned by logical GPU0 in the default router map.
        session.submit(
            request_id, embedding, tokens, common.HIDDEN,
            expert_hint=1, dtype=DTYPE_F32,
        )
        values, rows, cols = session.fetch(
            request_id, tokens * common.HIDDEN, timeout_ms=args.timeout_ms
        )
        elapsed = time.monotonic() - started

    if (rows, cols) != (tokens, common.HIDDEN):
        raise RuntimeError(
            f"returned {rows}x{cols}, expected {tokens}x{common.HIDDEN}"
        )
    output = torch.tensor(values, dtype=torch.float32).reshape(rows, cols)
    metrics = common.matrix_metrics(output, expected)
    finite = bool(torch.isfinite(output).all())
    ok = (
        finite
        and metrics["cosine_similarity"] >= args.min_cosine
        and metrics["rel_rms"] <= args.max_rel_rms
    )
    result = {
        "ok": ok,
        "tokens": tokens,
        "request_seconds": elapsed,
        "session_seconds": time.monotonic() - session_started,
        "activation_dtype": "float32",
        "weight_storage_dtype": "bfloat16",
        "checkpoint": str(checkpoint),
        "checkpoint_revision": common.REVISION,
        "checkpoint_index_sha256": tap._sha256(index_path),
        "placement": {"gpu0": "layers 0..31", "gpu1": "layers 32..63 + final_norm"},
        "metrics": metrics,
    }
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)
    print("RESULT:", "PASS" if ok else "FAIL", flush=True)
    return result


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=CANONICAL_CHECKPOINT)
    parser.add_argument("--reference-artifact", type=Path, required=True)
    parser.add_argument("--gpu0", type=int, default=0)
    parser.add_argument("--gpu1", type=int, default=1)
    parser.add_argument("--lib", type=Path)
    parser.add_argument("--timeout-ms", type=int, default=7_200_000)
    parser.add_argument("--min-cosine", type=float, default=0.999)
    parser.add_argument("--max-rel-rms", type=float, default=0.02)
    args = parser.parse_args(argv)
    if args.gpu0 == args.gpu1:
        parser.error("--gpu0 and --gpu1 must name distinct physical GPUs")
    return args


def main(argv=None):
    try:
        result = run(parse_args(argv))
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        return 2
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
