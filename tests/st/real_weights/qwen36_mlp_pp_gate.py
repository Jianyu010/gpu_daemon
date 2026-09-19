#!/usr/bin/env python3
"""Two-card bridge acceptance for the graph-orchestrated substrate.

Acceptance level 2. The same real Qwen3.6-27B two-layer MLP that level 1
accepts on one card, run again with the two layers on DIFFERENT cards and a
route node bridging them:

  A (one card):  MLP(layer 0) -> MLP(layer 1)                       on GPU0
  B (two cards): MLP(layer 0) -> route_to_dev1 -> MLP(layer 1)      GPU0 | GPU1

Layer 0's weights are bound on logical GPU0 and layer 1's on logical GPU1, so
B genuinely computes each layer where its weights live. The bridge is the
existing route body over the recv-ring/doorbell path — a pure row copy, no
host round trip — so A and B are not merely close, they must be BYTE
IDENTICAL. That is the whole point of the check: a boundary that reorders,
drops or re-derives a single row would not survive a SHA-256 comparison.

What "resources restored" is checked with: each configuration submits the same
input `--repeats` times inside ONE session. A batch that failed to give back
its work slabs, its recv-ring credits or its graph instance starves the next
submission, so a clean second and third pass is the observable form of
restoration — and it also proves the first pass was not a one-shot
initialization success.

Build first:
  make ARCH=sm_89 tapid-pyshim
Run:
  TAPID_PY_LIB=$PWD/build/libtapid_py.so PYTHONPATH=$PWD/python:$PWD \\
  python3 tests/st/real_weights/qwen36_mlp_pp_gate.py \\
    --checkpoint /data/models/Qwen3.6-27B --rows 4 --gpu0 0 --gpu1 1
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
for _p in (REPO_ROOT, REPO_ROOT / "python", REPO_ROOT / "tests/st/real_weights"):
    _p = str(_p)
    if _p not in sys.path:
        sys.path.insert(0, _p)

from models.model_assembly.qwen3_6_27b_dense import prefill as common  # noqa: E402
# The weight loading is shared verbatim with the one-card gate so that level 2
# cannot accidentally accept a different set of weights than level 1 did.
from qwen36_mlp_stack_gate import (  # noqa: E402
    _load_raw,
    _sha256,
    layer_weights,
    mlp_tensor_names,
)

INDEX_FILE = "model.safetensors.index.json"
BRIDGE_SOP = "qwen27b_route_to_dev1"
# The route SOP is registered against a layer that carries no weights; it is a
# boundary marker, not a computation.
BRIDGE_LAYER = 31


def _raw_bytes(tensor) -> bytes:
    return tensor.numpy().astype("<f4", copy=False).tobytes(order="C")


def _run_config(label, gpu_ids, weights_per_dev, nodes, abi, x, rows, repeats,
                timeout_ms):
    """Bind, launch, install, then submit the same input `repeats` times."""
    import torch
    from tapid.bench.abi import DTYPE_F32
    from tapid.bench.pipeline import Pipeline
    from tapid.bench.session import Session

    pipeline = Pipeline(nodes, abi, DTYPE_F32)
    outputs = []
    started = time.monotonic()
    with Session(gpu_ids, synthetic_experts=False, abi=abi) as session:
        for logical_id, w in enumerate(weights_per_dev):
            if w:
                session.bind_weights_from_host(logical_id, w, timeout_ms=timeout_ms)
        session.launch()
        time.sleep(0.3)
        session.set_program(pipeline.payload(), timeout_ms=timeout_ms)
        for repeat in range(repeats):
            request_id = 0x5171_0000 + (len(gpu_ids) << 12) + repeat
            session.submit(request_id, x, rows, common.HIDDEN, dtype=DTYPE_F32)
            values, got_rows, got_cols = session.fetch(
                request_id, rows * common.HIDDEN, timeout_ms=timeout_ms)
            if (got_rows, got_cols) != (rows, common.HIDDEN):
                raise RuntimeError(
                    f"{label} repeat {repeat} returned {got_rows}x{got_cols}, "
                    f"expected {rows}x{common.HIDDEN}")
            outputs.append(
                torch.tensor(values, dtype=torch.float32)
                .reshape(rows, common.HIDDEN).contiguous())
    elapsed = time.monotonic() - started

    first = outputs[0]
    stable = all(bool(torch.equal(first, other)) for other in outputs[1:])
    return {
        "label": label,
        "gpu_ids": list(gpu_ids),
        "pipeline": pipeline.names,
        "layer_indices": pipeline.layer_indices,
        "elapsed_seconds": elapsed,
        "repeats": repeats,
        "bitwise_stable_across_repeats": stable,
        "finite": bool(torch.isfinite(first).all()),
        "tensor": first,
    }


def run(args) -> dict:
    import torch
    from tapid.bench.abi import Abi
    from tapid.bench.pipeline import Node

    total_started = time.monotonic()
    layers = [0, 1]
    checkpoint = args.checkpoint.resolve()
    index_path = checkpoint / INDEX_FILE
    if not index_path.is_file():
        raise FileNotFoundError(f"checkpoint index is missing: {index_path}")
    index = json.loads(index_path.read_text(encoding="utf-8"))
    if not isinstance(index.get("weight_map"), dict):
        raise ValueError(f"{index_path} has no weight_map object")

    wanted = [name for layer in layers for name in mlp_tensor_names(layer).values()]
    raw, resolved = _load_raw(checkpoint, index["weight_map"], wanted)

    abi = Abi(args.lib)
    per_layer = {layer: layer_weights(raw, layer, abi) for layer in layers}
    del raw

    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    x = (torch.randn((args.rows, common.HIDDEN), generator=generator,
                     dtype=torch.float32) * 0.125).contiguous()

    # A: both layers, and both weight sets, on one card.
    one_card = _run_config(
        "one_card", [args.gpu0], [per_layer[0] + per_layer[1]],
        [Node("qwen27b_mlp", 0), Node("qwen27b_mlp", 1)],
        abi, x, args.rows, args.repeats, args.timeout_ms)

    # B: layer 0 on GPU0, the bridge, layer 1 on GPU1 — each layer computed
    # where its own weights are bound.
    two_card = _run_config(
        "two_card", [args.gpu0, args.gpu1], [per_layer[0], per_layer[1]],
        [Node("qwen27b_mlp", 0), Node(BRIDGE_SOP, BRIDGE_LAYER),
         Node("qwen27b_mlp", 1)],
        abi, x, args.rows, args.repeats, args.timeout_ms)

    a_bytes = _raw_bytes(one_card["tensor"])
    b_bytes = _raw_bytes(two_card["tensor"])
    a_sha = hashlib.sha256(a_bytes).hexdigest()
    b_sha = hashlib.sha256(b_bytes).hexdigest()
    identical = a_sha == b_sha

    passed = bool(
        identical
        and one_card["bitwise_stable_across_repeats"]
        and two_card["bitwise_stable_across_repeats"]
        and one_card["finite"] and two_card["finite"])

    if args.raw_output:
        args.raw_output.parent.mkdir(parents=True, exist_ok=True)
        args.raw_output.write_bytes(b_bytes)

    report = {
        "schema": "tapid.qwen36.real_mlp_pp_gate.v1",
        "passed": passed,
        "byte_identical": identical,
        "one_card_sha256": a_sha,
        "two_card_sha256": b_sha,
        "raw_output_bytes": len(b_bytes),
        "raw_output_dtype": "<f4",
        "raw_output_shape": [args.rows, common.HIDDEN],
        "bridge_sop": BRIDGE_SOP,
        "layers": layers,
        "rows": args.rows,
        "repeats": args.repeats,
        "seed": args.seed,
        "gpu0": args.gpu0,
        "gpu1": args.gpu1,
        "weight_binding_count": {
            "gpu0": len(per_layer[0]),
            "gpu1": len(per_layer[1]),
        },
        "weight_storage_dtype": "bfloat16",
        "activation_dtype": "float32",
        "checkpoint": str(checkpoint),
        "index_sha256": _sha256(index_path),
        "resolved_shards": resolved,
        "gpu_name": torch.cuda.get_device_name(args.gpu0),
        "cuda": torch.version.cuda,
        "torch": torch.__version__,
        "python": platform.python_version(),
        "tapid_library": str(abi.path.resolve()),
        "total_elapsed_seconds": time.monotonic() - total_started,
    }
    if not identical:
        # Only computed when they disagree, so a passing report stays small and
        # a failing one says where the bridge diverged.
        delta = (one_card["tensor"] - two_card["tensor"]).abs()
        worst = int(delta.reshape(-1).argmax())
        report["mismatch"] = {
            "max_abs": float(delta.max()),
            "mismatched_elements": int((delta != 0).sum()),
            "worst_flat_index": worst,
            "one_card_value": float(one_card["tensor"].reshape(-1)[worst]),
            "two_card_value": float(two_card["tensor"].reshape(-1)[worst]),
        }
    for cfg in (one_card, two_card):
        cfg.pop("tensor")
        report[cfg["label"]] = cfg

    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n",
                               encoding="utf-8")
    return report


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="local HF snapshot directory; no network access")
    parser.add_argument("--rows", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=2,
                        help="submissions per configuration; >1 checks both "
                             "determinism and resource restoration")
    parser.add_argument("--gpu0", type=int, default=0)
    parser.add_argument("--gpu1", type=int, default=1)
    parser.add_argument("--lib", type=Path)
    parser.add_argument("--seed", type=int, default=20260828)
    parser.add_argument("--timeout-ms", type=int, default=600000)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--raw-output", type=Path,
                        help="write the two-card contiguous little-endian F32 "
                             "output; the report carries both SHA-256 values")
    args = parser.parse_args(argv)
    if args.rows <= 0:
        parser.error("--rows must be positive")
    if args.repeats <= 0:
        parser.error("--repeats must be positive")
    if args.gpu0 == args.gpu1:
        parser.error("--gpu0 and --gpu1 must differ")
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    report = run(args)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
