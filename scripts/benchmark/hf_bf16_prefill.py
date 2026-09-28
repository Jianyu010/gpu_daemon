#!/usr/bin/env python3
"""Transformers eager prefill for Qwen3.6-27B (Qwen3_5 VL checkpoint).

Mirrors the protocol of ``transformers_prefill_timing.py`` (load once, warmup,
then timed ``text_decoder(input_ids, use_cache=False)`` forwards) but with two
adjustments:

* the loader is ``AutoModelForImageTextToText`` so the multimodal-wrapped
  checkpoint (``Qwen3_5ForConditionalGeneration``, keys ``model.language_model.*``)
  is loaded correctly.  ``AutoModelForCausalLM`` resolves this checkpoint to the
  text-only ``Qwen3_5ForCausalLM`` whose weight prefix does not match.
* ``--dtype`` selects the weight/compute dtype (default ``bfloat16``); ``fp32``
  yields a clean same-checkpoint counterpart for the dtype-effect comparison.

It also computes the greedy first token for the 4-token prompt (``[23066]*4``)
and writes it to ``--first-token-output`` so vLLM can compare.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import statistics
import sys
import time
from pathlib import Path

HELLO_TOKEN_ID = 23066  # " hello", matches the TAPID reference manifest input_ids


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_text_decoder(model):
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
        f"could not resolve Qwen text decoder; top-level children: {children}"
    )


def load_model(checkpoint, dtype):
    import torch
    import transformers

    loaded_by = None
    model = None
    errors = []
    loaders = [
        ("AutoModelForImageTextToText", None),
        ("AutoModelForCausalLM", None),
    ]
    from transformers import AutoModelForImageTextToText, AutoModelForCausalLM
    for name, fn in (("AutoModelForImageTextToText", AutoModelForImageTextToText),
                     ("AutoModelForCausalLM", AutoModelForCausalLM)):
        try:
            model = fn.from_pretrained(
                checkpoint,
                dtype=dtype,
                device_map="balanced",
                attn_implementation="eager",
                low_cpu_mem_usage=True,
                local_files_only=True,
                trust_remote_code=False,
            )
            loaded_by = name
            break
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{name}: {exc!r}")
            model = None
    if model is None:
        raise RuntimeError("; ".join(errors))
    return model, loaded_by


def _summarize(values):
    values = [float(v) for v in values]
    median = statistics.median(values)
    return {
        "count": len(values),
        "mean_seconds": statistics.fmean(values),
        "median_seconds": median,
        "mean_ms": statistics.fmean(values) * 1000.0,
        "median_ms": median * 1000.0,
        "min_ms": min(values) * 1000.0,
        "max_ms": max(values) * 1000.0,
    }


def run(args):
    import torch
    import transformers

    checkpoint = Path(args.checkpoint).resolve()
    index_path = checkpoint / "model.safetensors.index.json"
    if not index_path.is_file():
        raise FileNotFoundError(f"checkpoint index is missing: {index_path}")
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    if args.no_tf32:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    load_started = time.monotonic()
    model, loaded_by = load_model(checkpoint, dtype)
    model.eval()
    text_decoder = resolve_text_decoder(model)
    lm_head = None
    for name in ("lm_head", "model.lm_head"):
        try:
            lm_head = model.get_submodule(name)
            break
        except AttributeError:
            continue
    model_load_seconds = time.monotonic() - load_started

    device = next(text_decoder.embed_tokens.parameters()).device
    args.output_dir.mkdir(parents=True, exist_ok=True)

    reports = []
    for tokens in args.tokens:
        input_ids = torch.tensor([[HELLO_TOKEN_ID] * tokens], device=device)
        for w in range(args.warmups):
            with torch.inference_mode():
                text_decoder(input_ids=input_ids, use_cache=False, return_dict=True)
            print(f"warmup {w} ({tokens} tok): done", flush=True)
        walls = []
        for rep in range(args.repeats):
            torch.cuda.synchronize()
            started = time.monotonic()
            with torch.inference_mode():
                out = text_decoder(input_ids=input_ids, use_cache=False,
                                   return_dict=True)
            torch.cuda.synchronize()
            wall = time.monotonic() - started
            walls.append(wall)
            report = {
                "mode": "off",
                "tokens": tokens,
                "wall_seconds": wall,
                "metadata": {
                    "checkpoint": str(checkpoint),
                    "index_sha256": _sha256(index_path),
                    "dtype": args.dtype,
                    "no_tf32": args.no_tf32,
                    "loader": loaded_by,
                    "repeat": rep,
                    "warmups": args.warmups,
                    "python": platform.python_version(),
                    "torch": torch.__version__,
                    "transformers": transformers.__version__,
                    "cuda": torch.version.cuda,
                },
                "finite": bool(torch.isfinite(out.last_hidden_state).all()),
            }
            path = args.output_dir / f"tokens-{tokens:04d}-mode-off-repeat-{rep:02d}.json"
            path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
            reports.append(report)
            print(f"repeat {rep} ({tokens} tok): {wall:.6f}s -> {path.name}", flush=True)
        print(f"[hf bf16 prefill tokens={tokens}] median={statistics.median(walls)*1000:.3f} ms",
              flush=True)

    first_token_id = None
    if args.first_token_output is not None:
        with torch.inference_mode():
            input_ids = torch.tensor([[HELLO_TOKEN_ID] * 4], device=device)
            out = text_decoder(input_ids=input_ids, use_cache=False, return_dict=True)
            hidden = out.last_hidden_state[:, -1, :]
            logits = lm_head(hidden)
            first_token_id = int(torch.argmax(logits, dim=-1).item())
        args.first_token_output.parent.mkdir(parents=True, exist_ok=True)
        args.first_token_output.write_text(
            json.dumps({"first_token_id": first_token_id, "prompt": [HELLO_TOKEN_ID] * 4},
                       indent=2, sort_keys=True) + "\n"
        )
        print(f"[hf bf16 greedy first token] {first_token_id} -> {args.first_token_output}",
              flush=True)

    by_tokens = {}
    for r in reports:
        by_tokens.setdefault(r["tokens"], []).append(r["wall_seconds"])
    summary = {
        "loader": loaded_by,
        "dtype": args.dtype,
        "no_tf32": args.no_tf32,
        "model_load_seconds": model_load_seconds,
        "warmups": args.warmups,
        "repeats": args.repeats,
        "per_token": {str(t): _summarize(v) for t, v in sorted(by_tokens.items())},
        "greedy_first_token_id": first_token_id,
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return summary


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="/data/models/Qwen3.6-27B")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tokens", type=int, nargs="+", default=[4, 32, 64, 1024])
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--dtype", choices=("bf16", "fp32"), default="bf16")
    parser.add_argument("--no-tf32", action="store_true")
    parser.add_argument("--first-token-output", type=Path, default=None)
    args = parser.parse_args(argv)
    if any(t <= 0 for t in args.tokens):
        parser.error("token counts must be positive")
    return args


def main(argv=None):
    try:
        run(parse_args(argv))
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
