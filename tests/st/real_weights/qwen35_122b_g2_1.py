#!/usr/bin/env python3
"""G2.1 — replay the four-layer Qwen3.5-122B-A10B fixture through TAPID EP.

Loads the four-layer fixture with `models.model_assembly.qwen3_5_122b_moe.loader`,
installs the EP-marked logical pipeline through `Session.load_model` (single-card
{dev0}, every contribution on the self-lane), then replays the HF FP32 reference
embeddings at 4 / 32 / 64 / 1024 tokens and compares the final hidden state to the
golden `final_norm_out` captured under
`/data/ljy/g2_1/qwen35-122b-4layer-reference-20260925/`.

The reference embeds its token ids itself; TAPID has no embedding stage, so the
runner feeds the widened FP32 `embed_out` tensor straight in. References are read
exactly as the `qwen35_122b_reference.py` producer wrote them (artifact keys
`input_ids`, `embed_out`, `layer.N.*`, `final_norm_out`).

Per-layer dump comparison is NOT yet wired here: the standard submit/fetch path
only surfaces the terminal hidden state. Once the layer-dump readback exists,
extend `collect_layer_dumps` below to compare `layer.N.*` too.

Run (queued, never `gpu reserve`):
    gpu run --gpus 1 --wait --timeout 90m -- \\
      python3 tests/st/real_weights/qwen35_122b_g2_1.py \
        --checkpoint /data/models/Qwen3.5-122B-A10B \
        --reference-dir /data/ljy/g2_1/qwen35-122b-4layer-reference-20260925 \
        --lib /data/ljy/worktrees/mc-ep/build/libtapid_py.so --gpu 0
"""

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

from models.model_assembly.qwen3_5_122b_moe import loader as moe_loader  # noqa: E402

REFERENCE_SCHEMA = "tapid.qwen35_122b.4layer.reference_manifest.v1"
REPORT_SCHEMA = "tapid.qwen35_122b.g2_1.report.v1"
DEFAULT_TOKEN_LENGTHS = (4, 32, 64, 1024)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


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


def load_reference_manifest(reference_dir: Path) -> dict:
    path = reference_dir / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"reference manifest is missing: {path}")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("schema") != REFERENCE_SCHEMA:
        raise ValueError(f"reference manifest schema is {manifest.get('schema')!r}")
    if not isinstance(manifest.get("artifacts"), dict) or not manifest["artifacts"]:
        raise ValueError(f"reference manifest has no artifacts: {path}")
    return manifest


def load_reference_artifact(reference_dir: Path, entry: dict) -> dict:
    from safetensors import safe_open

    path = reference_dir / entry["file"]
    if not path.is_file():
        raise FileNotFoundError(f"reference artifact is missing: {path}")
    tensors = {}
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        for name in handle.keys():
            tensors[name] = handle.get_tensor(name)
    if "embed_out" not in tensors or "final_norm_out" not in tensors:
        raise ValueError(f"artifact {path} lacks embed_out/final_norm_out")
    return tensors


def _n_parameters(raw: Mapping[str, object]) -> int:
    return sum(getattr(t, "numel", lambda: 0)() for t in raw.values())


def run(args) -> dict:
    import torch
    from tapid.bench.abi import Abi, DTYPE_F32
    from tapid.bench.session import Deployment, Session

    checkpoint = args.checkpoint.resolve()
    reference_dir = args.reference_dir.resolve()
    if not (checkpoint / "model.safetensors.index.json").is_file():
        raise FileNotFoundError(f"checkpoint index is missing: {checkpoint}")
    manifest = load_reference_manifest(reference_dir)

    token_lengths = [
        length for length in args.token_lengths if str(length) in manifest["artifacts"]
    ]
    missing = [str(length) for length in args.token_lengths
               if str(length) not in manifest["artifacts"]]
    if missing:
        raise ValueError(f"reference is missing token lengths: {missing}")

    report = {
        "schema": REPORT_SCHEMA,
        "checkpoint": str(checkpoint),
        "reference_dir": str(reference_dir),
        "reference_schema": manifest["schema"],
        "token_lengths": token_lengths,
        "activation_dtype": "float32",
        "weights_dtype": "bfloat16",
        "single_card_self_lane": True,
        "tolerance": {"atol": args.atol, "rtol": args.rtol},
        "results": {},
    }

    load_started = time.monotonic()
    raw = moe_loader.load_raw(checkpoint)  # CPU; experts move to GPU only below
    report["dense_tensor_count"] = len(raw)
    report["parameter_count"] = _n_parameters(raw)

    # Shape/contract and reference-mapping validation before any CUDA work.
    shape_problems = moe_loader.validate_shapes(raw)
    if shape_problems:
        raise ValueError(f"checkpoint shape problems: {shape_problems[:8]}")
    report["dense_weight_count"] = len(moe_loader.build_dense_weights(raw))
    report["expert_binding_count"] = len(moe_loader.expert_binding_keys())

    if args.check_only:
        # Verify the reference artifacts are loadable and sized to the loader.
        probe = load_reference_artifact(
            reference_dir, manifest["artifacts"][str(token_lengths[0])])
        if tuple(probe["final_norm_out"].shape)[1] != moe_loader.HIDDEN:
            raise ValueError("final_norm_out width != loader HIDDEN")
        report["check_only"] = True
        report["weight_prepare_seconds"] = time.monotonic() - load_started
        return report

    if args.lib is None:
        raise ValueError("--lib is required for a CUDA run (omit it only with --check-only)")

    abi = Abi(args.lib)
    loaded = moe_loader.build_loaded_model(raw, device=f"cuda:{args.gpu}")
    del raw
    report["weight_prepare_seconds"] = time.monotonic() - load_started

    pipeline = moe_loader.ep_pipeline(abi)
    report["pipeline_names"] = list(pipeline.names)
    report["pipeline_node_kinds"] = list(pipeline.kinds)

    session_started = time.monotonic()
    with Session([args.gpu], synthetic_experts=False, abi=abi) as session:
        session.load_model(
            pipeline,
            lambda _deployment: loaded,
            deployment=Deployment(),
            timeout_ms=args.timeout_ms,
        )
        for length in token_lengths:
            entry = manifest["artifacts"][str(length)]
            artifact = load_reference_artifact(reference_dir, entry)
            embedding = artifact["embed_out"].contiguous()
            golden = artifact["final_norm_out"].contiguous()
            tokens = length
            if tuple(golden.shape) != (tokens, moe_loader.HIDDEN):
                raise ValueError(
                    f"final_norm_out shape {tuple(golden.shape)} != "
                    f"({tokens}, {moe_loader.HIDDEN})"
                )

            outputs = []
            per_request_seconds = []
            for repeat in range(args.repeats):
                request_id = 0x5210_0000 + length * 16 + repeat
                started = time.monotonic()
                session.submit(
                    request_id, embedding, tokens, moe_loader.HIDDEN, dtype=DTYPE_F32
                )
                values, rows, cols = session.fetch(
                    request_id, tokens * moe_loader.HIDDEN, timeout_ms=args.timeout_ms
                )
                per_request_seconds.append(time.monotonic() - started)
                if (rows, cols) != (tokens, moe_loader.HIDDEN):
                    raise RuntimeError(
                        f"{tokens} tokens returned {rows}x{cols}, expected "
                        f"{tokens}x{moe_loader.HIDDEN}"
                    )
                outputs.append(
                    torch.tensor(values, dtype=torch.float32)
                    .reshape(tokens, moe_loader.HIDDEN)
                    .contiguous()
                )

            got = outputs[0]
            if not bool(torch.isfinite(got).all()):
                raise ValueError(f"{tokens} tokens: TAPID output is non-finite")
            bitwise_stable = all(bool(torch.equal(got, other)) for other in outputs[1:])
            metrics = error_metrics(got, golden)
            close = torch.isclose(got, golden, atol=args.atol, rtol=args.rtol)
            passed = bool(close.all()) and bitwise_stable

            report["results"][str(length)] = {
                "passed": passed,
                "token_count": tokens,
                "bitwise_stable_across_repeats": bitwise_stable,
                "mismatched_elements": int((~close).sum()),
                "per_request_seconds": per_request_seconds,
                **metrics,
            }
            del artifact, outputs, got, golden

    report.update({
        "gpu": torch.cuda.get_device_name(args.gpu),
        "cuda": torch.version.cuda,
        "torch": torch.__version__,
        "python": platform.python_version(),
        "tapid_library": str(abi.path.resolve()),
        "session_seconds": time.monotonic() - session_started,
    })
    report["passed"] = all(result["passed"] for result in report["results"].values())
    return report


def parse_token_lengths(value: str) -> tuple[int, ...]:
    lengths = tuple(int(part) for part in value.split(","))
    if not lengths or any(length <= 0 for length in lengths) or len(set(lengths)) != len(lengths):
        raise argparse.ArgumentTypeError("token lengths must be unique positive integers")
    return lengths


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--lib", type=Path)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--token-lengths", type=parse_token_lengths, default=DEFAULT_TOKEN_LENGTHS)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--atol", type=float, default=0.01)
    parser.add_argument("--rtol", type=float, default=0.01)
    parser.add_argument("--timeout-ms", type=int, default=7_200_000)
    parser.add_argument("--check-only", action="store_true",
                        help="load weights and verify reference mapping without a CUDA run")
    args = parser.parse_args(argv)
    if args.repeats < 1:
        parser.error("--repeats must be >= 1")
    return args


def main(argv=None) -> int:
    try:
        report = run(parse_args(argv))
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if report.get("passed", False) or report.get("check_only", False) else 1


if __name__ == "__main__":
    raise SystemExit(main())