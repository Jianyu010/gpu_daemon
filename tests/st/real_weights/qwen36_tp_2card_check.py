#!/usr/bin/env python3
"""Compare a four-layer real-weight Qwen3.6-27B TP2 prefix with one card."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
for path in (REPO_ROOT, REPO_ROOT / "python", REPO_ROOT / "tests/st/real_weights"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from models.model_assembly.qwen3_6_27b_dense import prefill as common  # noqa: E402
import qwen36_prefill_tapid as tap  # noqa: E402


def prefix_weights(raw, abi, *, tp_degree=1, tp_rank=0):
    weights = []
    for layer in range(4):
        layer_type = ("full_attention" if common.is_full_attention_layer(layer)
                      else "linear_attention")
        names = common.layer_tensor_names(layer, layer_type)
        build_mixer = tap._fa_weights if layer_type == "full_attention" else tap._gdn_weights
        weights.extend(build_mixer(raw, names, layer, abi,
                                   tp_degree=tp_degree, tp_rank=tp_rank))
        weights.extend(tap._mlp_weights(raw, names, layer, abi,
                                        tp_degree=tp_degree, tp_rank=tp_rank))
    return weights


def run(gpu_ids, pipeline, abi, embedding, bundles, *, deployment=None,
        timeout_ms=600_000):
    import torch
    from tapid.bench.abi import DTYPE_F32
    from tapid.bench.session import Session

    with Session(gpu_ids, synthetic_experts=True, abi=abi, work_slabs=10,
                 recv_ring_depth=4) as session:
        session.launch()
        session.load_model(pipeline, lambda dep: bundles, deployment,
                           timeout_ms=timeout_ms)
        request_id = 0x18720001
        session.submit(request_id, embedding, embedding.shape[0], common.HIDDEN,
                       dtype=DTYPE_F32)
        values, rows, cols = session.fetch(
            request_id, embedding.numel(), timeout_ms=timeout_ms)
        if (rows, cols) != tuple(embedding.shape):
            raise RuntimeError(f"returned {rows}x{cols}, expected {tuple(embedding.shape)}")
        return torch.tensor(values, dtype=torch.float32).reshape(rows, cols)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokens", type=int, default=4)
    parser.add_argument("--steps", type=int, default=8,
                        help="logical prefix length, 1..8 for first-layer diagnosis")
    parser.add_argument("--gpu0", type=int, default=0)
    parser.add_argument("--gpu1", type=int, default=1)
    parser.add_argument("--lib", type=Path)
    parser.add_argument("--timeout-ms", type=int, default=600_000)
    parser.add_argument("--seed", type=int, default=187)
    parser.add_argument("--max-rel-rms", type=float, default=1e-3)
    parser.add_argument("--owner", type=int, choices=(0, 1), default=0)
    parser.add_argument("--no-verify", action="store_true")
    args = parser.parse_args(argv)

    import torch
    from tapid.bench.abi import Abi
    from tapid.bench.session import Deployment

    checkpoint = args.checkpoint.resolve()
    index = json.loads((checkpoint / "model.safetensors.index.json").read_text())
    names = [name for layer in range(4)
             for name in common.layer_tensor_names(
                 layer, "full_attention" if common.is_full_attention_layer(layer)
                 else "linear_attention").values()]
    shards = {name: index["weight_map"][name] for name in names}
    abi = Abi(args.lib)
    print(f"[load] {len(names)} tensors from {len(set(shards.values()))} shards", flush=True)
    raw = tap._load_raw(checkpoint, shards)
    single = prefix_weights(raw, abi)
    tp = {rank: prefix_weights(raw, abi, tp_degree=2, tp_rank=rank)
          for rank in range(2)}
    del raw

    torch.manual_seed(args.seed)
    embedding = torch.randn(args.tokens, common.HIDDEN,
                            dtype=torch.float32).contiguous()
    if not 1 <= args.steps <= 8:
        parser.error("--steps must be in [1, 8]")
    pipeline = common.production_prefix_pipeline(abi, steps=args.steps)
    started = time.monotonic()
    one = run([args.gpu0], pipeline, abi, embedding, single,
              timeout_ms=args.timeout_ms)
    print(f"[single] {time.monotonic() - started:.1f}s", flush=True)
    deployment = Deployment(tp_degree=2, tp_group=0b11,
                            residual_owner=args.owner,
                            flags=0 if args.no_verify else 1)  # PLAN_VERIFY_REPLICAS
    started = time.monotonic()
    two = run([args.gpu0, args.gpu1], pipeline, abi, embedding, tp,
              deployment=deployment, timeout_ms=args.timeout_ms)
    print(f"[TP2] {time.monotonic() - started:.1f}s", flush=True)
    metrics = common.matrix_metrics(two, one)
    print(f"[first] single={one[0, 0].item():.9g} TP2={two[0, 0].item():.9g}",
          flush=True)
    print("[compare]", metrics, flush=True)
    ok = bool(torch.isfinite(two).all()) and metrics["rel_rms"] <= args.max_rel_rms
    print("RESULT:", "PASS" if ok else "FAIL", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
