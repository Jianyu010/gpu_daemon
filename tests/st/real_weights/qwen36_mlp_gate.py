#!/usr/bin/env python3
"""Run one production-size TAPID MLP against real Qwen3.6-27B weights.

This is a test adapter, not a production checkpoint loader. It deliberately
stops at the TAPID public Python/DenseWeight boundary and has no vLLM imports.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping


DEFAULT_MODEL_ID = "Qwen/Qwen3.6-27B"
DEFAULT_REVISION = "6a9e13bd6fc8f0983b9b99948120bc37f49c13e9"
INDEX_FILE = "model.safetensors.index.json"
HIDDEN = 5120
INTERMEDIATE = 17408


@dataclass(frozen=True)
class TensorNames:
    norm: str
    gate: str
    up: str
    down: str

    def values(self) -> tuple[str, str, str, str]:
        return self.norm, self.gate, self.up, self.down


def tensor_names(layer: int) -> TensorNames:
    if not 0 <= layer < 64:
        raise ValueError(f"layer must be in [0, 64), got {layer}")
    prefix = f"model.language_model.layers.{layer}"
    return TensorNames(
        norm=f"{prefix}.post_attention_layernorm.weight",
        gate=f"{prefix}.mlp.gate_proj.weight",
        up=f"{prefix}.mlp.up_proj.weight",
        down=f"{prefix}.mlp.down_proj.weight",
    )


def required_shards(weight_map: Mapping[str, str], names: TensorNames) -> dict[str, str]:
    missing = [name for name in names.values() if name not in weight_map]
    if missing:
        raise ValueError("checkpoint index is missing required tensors: " + ", ".join(missing))
    return {name: weight_map[name] for name in names.values()}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_file(args, filename: str) -> Path:
    if args.checkpoint is not None:
        path = args.checkpoint / filename
        if not path.is_file():
            raise FileNotFoundError(f"checkpoint file is missing: {path}")
        return path

    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise RuntimeError(
            "downloading requires huggingface_hub; install requirements.txt or pass --checkpoint"
        ) from exc
    return Path(hf_hub_download(
        repo_id=args.model_id,
        filename=filename,
        revision=args.revision,
        cache_dir=str(args.cache_dir) if args.cache_dir else None,
        local_files_only=args.local_files_only,
    ))


def _load_tensors(shards: Mapping[str, str], args):
    try:
        from safetensors import safe_open
    except ImportError as exc:
        raise RuntimeError("loading requires safetensors") from exc

    by_shard: dict[str, list[str]] = {}
    for name, shard in shards.items():
        by_shard.setdefault(shard, []).append(name)
    loaded = {}
    paths = {}
    for shard, names in sorted(by_shard.items()):
        path = _resolve_file(args, shard)
        paths[shard] = path
        with safe_open(path, framework="pt", device="cpu") as handle:
            keys = set(handle.keys())
            for name in names:
                if name not in keys:
                    raise ValueError(f"{name} is indexed into {shard} but absent from its header")
                loaded[name] = handle.get_tensor(name)
    return loaded, paths


def validate_and_layout(raw, names: TensorNames):
    import torch

    expected = {
        names.norm: (HIDDEN,),
        names.gate: (INTERMEDIATE, HIDDEN),
        names.up: (INTERMEDIATE, HIDDEN),
        names.down: (HIDDEN, INTERMEDIATE),
    }
    supported = {torch.float32: "f32", torch.bfloat16: "bf16"}
    for name, shape in expected.items():
        tensor = raw[name]
        if tuple(tensor.shape) != shape:
            raise ValueError(f"{name} has shape {tuple(tensor.shape)}, expected {shape}")
        if tensor.dtype not in supported:
            raise ValueError(f"{name} has unsupported checkpoint dtype {tensor.dtype}")

    # Hugging Face Linear weights are [out, in]. Current TAPID GEMM bodies read
    # [K, N], so the test adapter materializes that explicit logical view.
    return {
        "norm": raw[names.norm].contiguous(),
        "gate": raw[names.gate].t().contiguous(),
        "up": raw[names.up].t().contiguous(),
        "down": raw[names.down].t().contiguous(),
    }


def choose_activation_dtype(policy: str, tensors) -> tuple[int, object, str]:
    import torch
    from tapid.bench.abi import DTYPE_BF16, DTYPE_F32

    if policy == "auto":
        dtypes = {tensor.dtype for tensor in tensors.values()}
        if len(dtypes) != 1:
            raise ValueError(
                "--activation-dtype auto needs a uniform checkpoint dtype; "
                f"found {sorted(map(str, dtypes))}"
            )
        dtype = next(iter(dtypes))
    else:
        dtype = {"f32": torch.float32, "bf16": torch.bfloat16}[policy]
    if dtype == torch.float32:
        return DTYPE_F32, torch.float32, "f32"
    if dtype == torch.bfloat16:
        return DTYPE_BF16, torch.bfloat16, "bf16"
    raise ValueError(f"unsupported activation dtype {dtype}")


def torch_reference(x_cpu, weights, activation_torch_dtype, device: int):
    import torch

    old_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        x = x_cpu.to(device=f"cuda:{device}", dtype=activation_torch_dtype)
        residual = x
        scale = weights["norm"].to(device=x.device)
        gate_w = weights["gate"].to(device=x.device)
        up_w = weights["up"].to(device=x.device)
        down_w = weights["down"].to(device=x.device)

        norm = x.float() * torch.rsqrt(x.float().square().mean(dim=1, keepdim=True) + 1e-6)
        norm = (norm * scale.float()).to(activation_torch_dtype)
        gate = norm.float() @ gate_w.float()
        up = norm.float() @ up_w.float()
        hidden = (torch.nn.functional.silu(gate) * up).to(activation_torch_dtype)
        out = (hidden.float() @ down_w.float() + residual.float()).to(activation_torch_dtype)
        result = out.float().cpu().contiguous()
        torch.cuda.synchronize(device)
        del x, residual, scale, gate_w, up_w, down_w, norm, gate, up, hidden, out
        torch.cuda.empty_cache()
        return result
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_tf32


def error_metrics(got, want) -> tuple[float, float, int]:
    import torch

    delta = (got - want).abs()
    max_abs, flat_index = delta.reshape(-1).max(dim=0)
    rel = delta / want.abs().clamp_min(1e-6)
    return float(max_abs), float(rel.max()), int(flat_index)


def run(args) -> dict:
    import torch
    from tapid.bench.abi import Abi
    from models.model_assembly.qwen3_6_27b_dense.qwen27b import (
        QWEN27B_ROLE_MLP_DOWN,
        QWEN27B_ROLE_MLP_GATE,
        QWEN27B_ROLE_MLP_NORM_SCALE,
        QWEN27B_ROLE_MLP_UP,
    )
    from tapid.bench.pipeline import Node, Pipeline
    from tapid.bench.session import DenseWeight, Session

    total_started = time.monotonic()
    names = tensor_names(args.layer)
    index_path = _resolve_file(args, INDEX_FILE)
    index = json.loads(index_path.read_text(encoding="utf-8"))
    if not isinstance(index.get("weight_map"), dict):
        raise ValueError(f"{index_path} has no weight_map object")
    shards = required_shards(index["weight_map"], names)
    raw, shard_paths = _load_tensors(shards, args)
    checkpoint_dtypes = {name: str(raw[name].dtype) for name in names.values()}
    checkpoint_shapes = {name: list(raw[name].shape) for name in names.values()}
    weights = validate_and_layout(raw, names)
    del raw

    abi = Abi(args.lib)
    activation_dtype, torch_dtype, activation_name = choose_activation_dtype(
        args.activation_dtype, weights
    )
    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    x = (torch.randn((args.rows, HIDDEN), generator=generator, dtype=torch.float32) * 0.125)
    x = x.to(torch_dtype).contiguous()

    oracle = torch_reference(x, weights, torch_dtype, args.gpu)
    dense = [
        DenseWeight(args.layer, QWEN27B_ROLE_MLP_NORM_SCALE, weights["norm"]),
        DenseWeight(args.layer, QWEN27B_ROLE_MLP_GATE, weights["gate"]),
        DenseWeight(args.layer, QWEN27B_ROLE_MLP_UP, weights["up"]),
        DenseWeight(args.layer, QWEN27B_ROLE_MLP_DOWN, weights["down"]),
    ]

    request_id = 0x5136_0000 + args.layer
    tapid_started = time.monotonic()
    with Session([args.gpu], synthetic_experts=False, abi=abi) as session:
        session.bind_weights_from_host(0, dense, timeout_ms=args.timeout_ms)
        session.launch()
        time.sleep(0.3)
        pipeline = Pipeline([Node("qwen27b_mlp", args.layer)], abi, activation_dtype)
        session.set_program(pipeline.payload(), timeout_ms=args.timeout_ms)
        session.submit(request_id, x, args.rows, HIDDEN, dtype=activation_dtype)
        got_values, got_rows, got_cols = session.fetch(
            request_id, args.rows * HIDDEN, timeout_ms=args.timeout_ms
        )
    if (got_rows, got_cols) != (args.rows, HIDDEN):
        raise RuntimeError(f"TAPID returned {got_rows}x{got_cols}, expected {args.rows}x{HIDDEN}")
    got = torch.tensor(got_values, dtype=torch.float32).reshape(args.rows, HIDDEN)
    max_abs, max_rel, worst = error_metrics(got, oracle)
    close = torch.isclose(got, oracle, atol=args.atol, rtol=args.rtol)
    passed = bool(close.all())

    report = {
        "schema": "tapid.qwen36.real_mlp_gate.v1",
        "passed": passed,
        "model_id": args.model_id if args.checkpoint is None else None,
        "revision": args.revision if args.checkpoint is None else None,
        "checkpoint": str(args.checkpoint.resolve()) if args.checkpoint else None,
        "index_sha256": _sha256(index_path),
        "layer": args.layer,
        "rows": args.rows,
        "activation_dtype": activation_name,
        "checkpoint_dtypes": checkpoint_dtypes,
        "checkpoint_shapes": checkpoint_shapes,
        "tensor_shards": shards,
        "resolved_shards": {name: str(path) for name, path in shard_paths.items()},
        "gpu": torch.cuda.get_device_name(args.gpu),
        "cuda": torch.version.cuda,
        "torch": torch.__version__,
        "python": platform.python_version(),
        "tapid_library": str(abi.path.resolve()),
        "hf_endpoint": os.environ.get("HF_ENDPOINT", "https://huggingface.co"),
        "max_abs": max_abs,
        "max_rel": max_rel,
        "worst_flat_index": worst,
        "atol": args.atol,
        "rtol": args.rtol,
        "tapid_elapsed_seconds": time.monotonic() - tapid_started,
        "total_elapsed_seconds": time.monotonic() - total_started,
    }
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n",
                               encoding="utf-8")
    return report


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--checkpoint", type=Path,
                        help="local HF snapshot directory; no network access is attempted")
    source.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--revision", default=DEFAULT_REVISION,
                        help="immutable HF commit; ignored with --checkpoint")
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--rows", type=int, default=1)
    parser.add_argument("--gpu", type=int, default=0,
                        help="logical CUDA id (use CUDA_VISIBLE_DEVICES for physical selection)")
    parser.add_argument("--activation-dtype", choices=("auto", "f32", "bf16"),
                        default="auto")
    parser.add_argument("--lib", type=Path,
                        help="libtapid_py.so; otherwise TAPID_PY_LIB/search rules apply")
    parser.add_argument("--seed", type=int, default=20260814)
    parser.add_argument("--atol", type=float, default=0.01)
    parser.add_argument("--rtol", type=float, default=0.01)
    parser.add_argument("--timeout-ms", type=int, default=300000)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args(argv)
    if args.rows <= 0:
        parser.error("--rows must be positive")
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
