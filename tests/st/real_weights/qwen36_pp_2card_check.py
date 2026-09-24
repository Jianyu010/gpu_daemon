#!/usr/bin/env python3
"""2-card PP correctness check for Qwen3.6-27B dense (issue: dual-card pipeline).

Runs a small real-weight prefix (layers 0..3) twice with the SAME random input
and the SAME real BF16 checkpoint weights:

  run A (1 card): layers 0..3 all on GPU0  (the proven single-card path)
  run B (2 card): layers 0..1 on GPU0 + a qwen27b_route_to_dev1 boundary node
                 + layers 2..3 on GPU1     (forward PP over the P2P recv-ring)

The route node is a pure row-copy (emit_row WriteRemote, no compute), so run A
and run B must agree to within float noise -- this is the correctness signal that
the cross-card boundary does not corrupt data. No Transformers oracle is needed.

Build first:
  make ARCH=sm_89 tapid-pyshim
Run:
  TAPID_PY_LIB=$PWD/build/libtapid_py.so PYTHONPATH=$PWD/python:$PWD \\
  python3 tests/st/real_weights/qwen36_pp_2card_check.py \\
    --checkpoint /models/Qwen3.6-27B --tokens 64 --gpu0 0 --gpu1 1
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
for _p in (REPO_ROOT, REPO_ROOT / "python"):
    _p = str(_p)
    if _p not in sys.path:
        sys.path.insert(0, _p)

from models.model_assembly.qwen3_6_27b_dense import prefill as common  # noqa: E402

# Reuse the real-weight loaders from the proven single-card prefill harness.
import qwen36_prefill_tapid as tap  # noqa: E402


def build_prefix_weights(raw, abi, layer_range):
    """Build the DenseWeight bundle for a contiguous layer prefix (no final norm)."""
    weights = []
    for layer in layer_range:
        layer_type = (
            "full_attention" if common.is_full_attention_layer(layer)
            else "linear_attention"
        )
        names = common.layer_tensor_names(layer, layer_type)
        weights.extend(
            tap._fa_weights(raw, names, layer, abi)
            if layer_type == "full_attention"
            else tap._gdn_weights(raw, names, layer, abi)
        )
        weights.extend(tap._mlp_weights(raw, names, layer, abi))
    return weights


def prefix_node_list(layer_range):
    """Flat [mixer, mlp] per layer, in order."""
    from tapid.bench.pipeline import Node
    nodes = []
    for layer in layer_range:
        mixer = "qwen27b_fa" if common.is_full_attention_layer(layer) else "qwen27b_gdn"
        nodes.append(Node(mixer, layer))
        nodes.append(Node("qwen27b_mlp", layer))
    return nodes


def run_pipeline(gpu_ids, weights_per_dev, pipeline, abi, lib, embedding, tokens, timeout_ms,
                 deployment=None):
    """Bind, launch, install, submit, fetch. Returns a (tokens, HIDDEN) F32 tensor.

    With `deployment` the LOGICAL pipeline is installed with its load-time plan
    (issue #187): the core lowers it, e.g. inserting core_pp_route at the split.
    """
    import torch
    from tapid.bench.abi import Abi, DTYPE_F32
    from tapid.bench.session import Session

    # synthetic_experts=True auto-binds a synthetic ExpertRouterMap pool (the
    # dense path still resolves weights from bind_weights_from_host; the pool is
    # required by the runtime's weight-resolution entry even for DenseWeight).
    with Session(gpu_ids, synthetic_experts=True, abi=abi) as session:
        for logical_id, w in enumerate(weights_per_dev):
            if w:
                session.bind_weights_from_host(logical_id, w, timeout_ms=timeout_ms)
        session.launch()
        time.sleep(0.3)
        if deployment is None:
            session.set_program(pipeline.payload(), timeout_ms=timeout_ms)
        else:
            session.load_program(pipeline.payload(), deployment, timeout_ms=timeout_ms)
        rid = 0x1210_0000 + 1
        session.submit(rid, embedding, tokens, common.HIDDEN, dtype=DTYPE_F32)
        values, rows, cols = session.fetch(rid, tokens * common.HIDDEN, timeout_ms=timeout_ms)
        if (rows, cols) != (tokens, common.HIDDEN):
            raise RuntimeError(f"returned {rows}x{cols}, expected {tokens}x{common.HIDDEN}")
        return torch.tensor(values, dtype=torch.float32).reshape(tokens, common.HIDDEN).contiguous()


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--tokens", type=int, default=64)
    p.add_argument("--gpu0", type=int, default=0)
    p.add_argument("--gpu1", type=int, default=1)
    p.add_argument("--lib", type=Path)
    p.add_argument("--timeout-ms", type=int, default=600_000)
    p.add_argument("--seed", type=int, default=20260827)
    p.add_argument("--skip-legacy", action="store_true",
                   help="skip run B (hand-written qwen27b_route_to_dev1 program)")
    args = p.parse_args(argv)

    import torch
    from tapid.bench.abi import Abi
    from tapid.bench.pipeline import Node, Pipeline

    checkpoint = args.checkpoint.resolve()
    index_path = checkpoint / "model.safetensors.index.json"
    if not index_path.is_file():
        print(f"ERROR: {index_path} missing", file=sys.stderr); return 2
    import json
    index = json.loads(index_path.read_text())
    # only the tensors for layers 0..3
    prefix_names = []
    for layer in range(4):
        lt = "full_attention" if common.is_full_attention_layer(layer) else "linear_attention"
        prefix_names.extend(common.layer_tensor_names(layer, lt).values())
    shards = {n: index["weight_map"][n] for n in prefix_names if n in index["weight_map"]}
    missing = [n for n in prefix_names if n not in index["weight_map"]]
    if missing:
        print(f"ERROR: missing tensors in index: {missing[:6]}", file=sys.stderr); return 2

    abi = Abi(args.lib)
    print(f"[load] {len(prefix_names)} tensors across {len(set(shards.values()))} shards ...", flush=True)
    raw = tap._load_raw(checkpoint, shards)
    w03 = build_prefix_weights(raw, abi, range(4))
    print(f"[load] {len(w03)} DenseWeights ready", flush=True)
    del raw

    torch.manual_seed(args.seed)
    embedding = torch.randn(args.tokens, common.HIDDEN, dtype=torch.float32).contiguous()
    print(f"[input] {tuple(embedding.shape)} F32, seed={args.seed}", flush=True)

    # --- run A: 1 card, layers 0..3 on GPU0 (proven path) ---
    pipeA = Pipeline(prefix_node_list(range(4)), abi)
    print(f"[A] 1-card pipeline: {pipeA}", flush=True)
    t0 = time.monotonic()
    outA = run_pipeline([args.gpu0], [w03], pipeA, abi, args.lib, embedding, args.tokens, args.timeout_ms)
    print(f"[A] done in {time.monotonic()-t0:.1f}s, {tuple(outA.shape)}", flush=True)

    w_gpu0 = [w for w in w03 if w.layer_idx in (0, 1)]
    w_gpu1 = [w for w in w03 if w.layer_idx in (2, 3)]

    # --- run B: 2 card, hand-written boundary node (legacy #148 program) ---
    outB = None
    if not args.skip_legacy:
        nodesB = prefix_node_list(range(2)) + [Node("qwen27b_route_to_dev1", 31)] + prefix_node_list(range(2, 4))
        pipeB = Pipeline(nodesB, abi)
        print(f"[B] 2-card pipeline: {pipeB} (boundary node @ index {len(prefix_node_list(range(2)))})", flush=True)
        t0 = time.monotonic()
        outB = run_pipeline([args.gpu0, args.gpu1], [w_gpu0, w_gpu1], pipeB, abi, args.lib, embedding, args.tokens, args.timeout_ms)
        print(f"[B] done in {time.monotonic()-t0:.1f}s, {tuple(outB.shape)}", flush=True)

    # --- run C: 2 card, LOGICAL program + load-time PP plan (issue #187) ---
    from tapid.bench.session import Deployment
    dep = Deployment(pp_stages=2, pp_group=0b11, pp_split=(2, 0, 0))
    print(f"[C] 2-card logical pipeline + plan {dep}", flush=True)
    t0 = time.monotonic()
    outC = run_pipeline([args.gpu0, args.gpu1], [w_gpu0, w_gpu1], pipeA, abi, args.lib, embedding,
                        args.tokens, args.timeout_ms, deployment=dep)
    print(f"[C] done in {time.monotonic()-t0:.1f}s, {tuple(outC.shape)}", flush=True)
    exact_C = bool(torch.equal(outA, outC))
    print(f"[compare] A vs C bit-identical: {exact_C}", flush=True)

    # --- compare ---
    ok = exact_C and bool(torch.isfinite(outC).all())
    if outB is not None:
        diff = (outA - outB).abs()
        metrics = dict(
            max_abs=diff.max().item(),
            mean_abs=diff.mean().item(),
            rel_max=diff.max().item() / (outA.abs().max().item() or 1.0),
            finite_A=bool(torch.isfinite(outA).all()),
            finite_B=bool(torch.isfinite(outB).all()),
            allclose=bool(torch.allclose(outA, outB, atol=1e-3, rtol=1e-3)),
        )
        print("[compare] A vs B:", metrics)
        ok = ok and metrics["max_abs"] < 1e-2 and metrics["finite_A"] and metrics["finite_B"]
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
