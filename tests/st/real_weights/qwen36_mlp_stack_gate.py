#!/usr/bin/env python3
"""Run an N-layer pure-MLP TAPID pipeline against real Qwen3.6-27B weights.

This is the single-card fixture the graph-orchestration acceptance ladder is
built on: `Node("qwen27b_mlp", 0) + Node("qwen27b_mlp", 1)`, real layer-0 and
layer-1 dense weights, no attention, no GDN, no MoE.  It exercises the SOP
boundary handoff (sink of node k becomes the source AND the residual of node
k+1), which the production pipeline never does back-to-back because it always
interleaves a mixer.

Weight storage is BF16 and activation storage is F32, matching the issue #121
production convention (`qwen36_prefill_tapid.py`), so the torch oracle here is
comparable to the full-model one.

Like `qwen36_mlp_gate.py` this is a test adapter, not a production checkpoint
loader: it stops at the TAPID public Python/DenseWeight boundary.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path
from typing import Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[3]
for _p in (REPO_ROOT, REPO_ROOT / "python"):
    _p = str(_p)
    if _p not in sys.path:
        sys.path.insert(0, _p)

from models.model_assembly.qwen3_6_27b_dense import prefill as common  # noqa: E402

INDEX_FILE = "model.safetensors.index.json"
MLP_KEYS = ("post_norm", "mlp_gate", "mlp_up", "mlp_down")


def parse_layers(value: str) -> list[int]:
    layers = [int(piece.strip()) for piece in value.split(",") if piece.strip()]
    if not layers:
        raise ValueError("--layers cannot be empty")
    for layer in layers:
        if not 0 <= layer < common.NUM_LAYERS:
            raise ValueError(f"layer must be in [0, {common.NUM_LAYERS}), got {layer}")
    return layers


def mlp_tensor_names(layer: int) -> dict[str, str]:
    """The four dense-MLP tensor names for one layer, mixer-kind agnostic."""
    layer_type = (
        "full_attention" if common.is_full_attention_layer(layer)
        else "linear_attention"
    )
    names = common.layer_tensor_names(layer, layer_type)
    return {key: names[key] for key in MLP_KEYS}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_raw(checkpoint: Path, weight_map: Mapping[str, str], wanted: Sequence[str]):
    """Read only the shards holding `wanted`, asserting BF16 checkpoint storage."""
    import torch
    from safetensors import safe_open

    missing = [name for name in wanted if name not in weight_map]
    if missing:
        raise ValueError("checkpoint index is missing: " + ", ".join(missing))
    by_shard: dict[str, list[str]] = {}
    for name in wanted:
        by_shard.setdefault(weight_map[name], []).append(name)

    raw = {}
    for shard, names in sorted(by_shard.items()):
        path = checkpoint / shard
        if not path.is_file():
            raise FileNotFoundError(f"checkpoint shard is missing: {path}")
        with safe_open(path, framework="pt", device="cpu") as handle:
            keys = set(handle.keys())
            for name in names:
                if name not in keys:
                    raise ValueError(f"{name} is indexed into {shard} but absent")
                tensor = handle.get_tensor(name)
                if tensor.dtype != torch.bfloat16:
                    raise ValueError(
                        f"{name} has checkpoint dtype {tensor.dtype}, expected bfloat16"
                    )
                raw[name] = tensor
    return raw, {shard: str(checkpoint / shard) for shard in by_shard}


def _checked(raw, name: str, shape: tuple[int, ...]):
    tensor = raw[name]
    if tuple(tensor.shape) != shape:
        raise ValueError(f"{name} has shape {tuple(tensor.shape)}, expected {shape}")
    return tensor


def layer_weights(raw, layer: int, _abi):
    """One layer's four DenseWeight bindings in TAPID layout."""
    from models.model_assembly.qwen3_6_27b_dense.qwen27b import (
        QWEN27B_ROLE_MLP_DOWN,
        QWEN27B_ROLE_MLP_GATE,
        QWEN27B_ROLE_MLP_NORM_SCALE,
        QWEN27B_ROLE_MLP_UP,
    )
    from tapid.bench.session import DenseWeight

    names = mlp_tensor_names(layer)
    H, F = common.HIDDEN, common.INTERMEDIATE
    return [
        DenseWeight(layer, QWEN27B_ROLE_MLP_NORM_SCALE,
                    common.qwen_rms_scale(_checked(raw, names["post_norm"], (H,)))),
        DenseWeight(layer, QWEN27B_ROLE_MLP_GATE,
                    common.linear_kmajor(_checked(raw, names["mlp_gate"], (F, H)))),
        DenseWeight(layer, QWEN27B_ROLE_MLP_UP,
                    common.linear_kmajor(_checked(raw, names["mlp_up"], (F, H)))),
        DenseWeight(layer, QWEN27B_ROLE_MLP_DOWN,
                    common.linear_kmajor(_checked(raw, names["mlp_down"], (H, F)))),
    ]


def torch_reference(x_cpu, raw, layers: Sequence[int], device: int):
    """FP32 activations over BF16-widened weights, one MLP block per layer."""
    import torch

    old_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        cuda = f"cuda:{device}"
        x = x_cpu.to(device=cuda, dtype=torch.float32)
        for layer in layers:
            names = mlp_tensor_names(layer)
            scale = common.qwen_rms_scale(raw[names["post_norm"]]).to(cuda).float()
            gate_w = common.linear_kmajor(raw[names["mlp_gate"]]).to(cuda).float()
            up_w = common.linear_kmajor(raw[names["mlp_up"]]).to(cuda).float()
            down_w = common.linear_kmajor(raw[names["mlp_down"]]).to(cuda).float()
            norm = x * torch.rsqrt(x.square().mean(dim=1, keepdim=True) + 1e-6)
            norm = norm * scale
            hidden = torch.nn.functional.silu(norm @ gate_w) * (norm @ up_w)
            x = hidden @ down_w + x
            del scale, gate_w, up_w, down_w, norm, hidden
        result = x.float().cpu().contiguous()
        torch.cuda.synchronize(device)
        del x
        torch.cuda.empty_cache()
        return result
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_tf32


def error_metrics(got, want) -> dict:
    import torch

    delta = (got - want).abs()
    max_abs, flat_index = delta.reshape(-1).max(dim=0)
    rel_rms = float(
        torch.sqrt(delta.double().square().mean() / want.double().square().mean())
    )
    return {
        "max_abs": float(max_abs),
        "max_rel": float((delta / want.abs().clamp_min(1e-6)).max()),
        "rel_rms": rel_rms,
        "worst_flat_index": int(flat_index),
    }


def run(args) -> dict:
    import torch
    from tapid.bench.abi import Abi, DTYPE_F32
    from tapid.bench.pipeline import Node, Pipeline
    from tapid.bench.session import Session

    total_started = time.monotonic()
    layers = parse_layers(args.layers)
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
    dense = [w for layer in layers for w in layer_weights(raw, layer, abi)]

    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    x = (torch.randn((args.rows, common.HIDDEN), generator=generator,
                     dtype=torch.float32) * 0.125).contiguous()
    oracle = torch_reference(x, raw, layers, args.gpu)
    del raw

    pipeline = Pipeline([Node("qwen27b_mlp", layer) for layer in layers], abi,
                        DTYPE_F32)
    outputs = []
    tapid_started = time.monotonic()
    per_request = []
    with Session([args.gpu], synthetic_experts=False, abi=abi) as session:
        session.bind_weights_from_host(0, dense, timeout_ms=args.timeout_ms)
        session.launch()
        time.sleep(0.3)
        session.set_program(pipeline.payload(), timeout_ms=args.timeout_ms)
        for repeat in range(args.repeats):
            request_id = 0x5170_0000 + repeat
            started = time.monotonic()
            session.submit(request_id, x, args.rows, common.HIDDEN,
                           dtype=DTYPE_F32)
            values, rows, cols = session.fetch(
                request_id, args.rows * common.HIDDEN, timeout_ms=args.timeout_ms
            )
            per_request.append(time.monotonic() - started)
            if (rows, cols) != (args.rows, common.HIDDEN):
                raise RuntimeError(
                    f"repeat {repeat} returned {rows}x{cols}, expected "
                    f"{args.rows}x{common.HIDDEN}"
                )
            outputs.append(torch.tensor(values, dtype=torch.float32)
                           .reshape(args.rows, common.HIDDEN).contiguous())
    tapid_seconds = time.monotonic() - tapid_started

    got = outputs[0]
    if not bool(torch.isfinite(got).all()):
        raise ValueError("TAPID output is non-finite")
    # The refactor's oracle is "bit-identical to today's scheduler", which is
    # only meaningful if today's scheduler is itself deterministic. Assert it.
    bitwise_stable = all(bool(torch.equal(got, other)) for other in outputs[1:])
    metrics = error_metrics(got, oracle)
    close = torch.isclose(got, oracle, atol=args.atol, rtol=args.rtol)
    passed = bool(close.all()) and bitwise_stable

    report = {
        "schema": "tapid.qwen36.real_mlp_stack_gate.v1",
        "passed": passed,
        "pipeline": pipeline.names,
        "layer_indices": pipeline.layer_indices,
        "node_kinds": pipeline.kinds,
        "layers": layers,
        "rows": args.rows,
        "repeats": args.repeats,
        "bitwise_stable_across_repeats": bitwise_stable,
        "mismatched_elements": int((~close).sum()),
        "weight_storage_dtype": "bfloat16",
        "activation_dtype": "float32",
        "rmsnorm_checkpoint_semantics": "zero_centered_materialized_bf16_scale",
        "weight_binding_count": len(dense),
        "checkpoint": str(checkpoint),
        "index_sha256": _sha256(index_path),
        "resolved_shards": resolved,
        "gpu": torch.cuda.get_device_name(args.gpu),
        "cuda": torch.version.cuda,
        "torch": torch.__version__,
        "python": platform.python_version(),
        "tapid_library": str(abi.path.resolve()),
        "atol": args.atol,
        "rtol": args.rtol,
        "per_request_seconds": per_request,
        "tapid_elapsed_seconds": tapid_seconds,
        "total_elapsed_seconds": time.monotonic() - total_started,
        **metrics,
    }
    # --raw-output is the byte oracle the substrate refactor is gated on. It is
    # deliberately separate from the numerical comparison above: the tolerance
    # gate answers "is TAPID still correct", the raw file answers "did the
    # scheduler rewrite change a single bit". Writing it never changes either.
    if args.raw_output:
        args.raw_output.parent.mkdir(parents=True, exist_ok=True)
        payload = got.numpy().astype("<f4", copy=False).tobytes(order="C")
        args.raw_output.write_bytes(payload)
        report["raw_output"] = str(args.raw_output.resolve())
        report["raw_output_sha256"] = hashlib.sha256(payload).hexdigest()
        report["raw_output_bytes"] = len(payload)
        report["raw_output_dtype"] = "<f4"
        report["raw_output_shape"] = [args.rows, common.HIDDEN]

    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n",
                               encoding="utf-8")
    return report


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="local HF snapshot directory; no network access")
    parser.add_argument("--layers", default="0,1",
                        help="comma-separated layer ids, one qwen27b_mlp node each")
    parser.add_argument("--rows", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=2,
                        help="submissions of the same input; >1 checks determinism")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--lib", type=Path)
    parser.add_argument("--seed", type=int, default=20260828)
    parser.add_argument("--atol", type=float, default=0.02)
    parser.add_argument("--rtol", type=float, default=0.02)
    parser.add_argument("--timeout-ms", type=int, default=300000)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--raw-output", type=Path,
                        help="write the contiguous little-endian F32 output "
                             "tensor; the report then carries its sha256, "
                             "byte count, dtype and shape")
    args = parser.parse_args(argv)
    if args.rows <= 0:
        parser.error("--rows must be positive")
    if args.repeats <= 0:
        parser.error("--repeats must be positive")
    if args.timeout_ms <= 0:
        parser.error("--timeout-ms must be positive")
    return args


def main(argv=None) -> int:
    try:
        report = run(parse_args(argv))
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
