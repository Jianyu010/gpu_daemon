#!/usr/bin/env python3
"""Reproducible bit-identical baseline for issue #188 EP combine determinism.

Acceptance helper. Run it on gpu_node via `gpu run` (never `gpu reserve`, never bare CUDA).

It replays the four-layer Qwen3.5-122B-A10B fixture through the TAPID EP
pipeline and records, for every repeat, the raw output byte hash so that two
runs can be compared BIT-FOR-BIT, plus the first divergent element and the
strict elementwise / RMS error against the golden, computed separately.

The decision under audit (see docs/superpowers/plans/2026-09-24-multicard-ep-moe.md
"G2.1 determinism decision"): the old tolerance-only repeat check is REVOKED —
the pass criterion is now `bitwise_stable` (every repeat's raw output is
byte-identical). This script surfaces exactly that signal and localizes the
first divergent intermediate.

Provenance recorded per run:
  * source SHA  (git rev-parse HEAD of the worktree)
  * build/library hashes  (sha256 of libtapid_py.so)
  * toolchain/library versions  (nvcc, torch, cuda, transformers, python)
  * build flags (ARCH/DEBUG/MODEL read from the Makefile; the .so hash is the
    authoritative identity for bit-reproducibility)

Usage (queued, from the synced gpu_node worktree):
    gpu run --gpus 1 --timeout 90m -- \
      python3 /tmp/ep188-audit-0927/baseline_bitwise.py \
        --repo /data/ljy/worktrees/mc-ep \
        --checkpoint /data/models/Qwen3.5-122B-A10B \
        --reference-dir /data/ljy/g2_1/qwen35-122b-4layer-reference-20260925 \
        --lib /data/ljy/worktrees/mc-ep/build/libtapid_py.so --gpu 0 \
        --repeats 5 --work-slabs 9 \
        --report-path /data/ljy/issue188/primary-0927/baseline_bitwise.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _first_divergent_flat_index(a, b) -> int | None:
    """First flat index where two tensors differ bitwise, else None."""
    if a.shape != b.shape:
        return -1  # shape mismatch is a divergence of a different kind
    import torch
    flat = torch.reshape(a.contiguous().view(torch.int32) != b.contiguous().view(torch.int32), (-1,))
    if not bool(flat.any()):
        return None
    return int(torch.nonzero(flat, as_tuple=False)[0, 0].item())


def _tensor_bytes(t) -> bytes:
    import torch
    return t.detach().contiguous().cpu().numpy().tobytes()


def provenance(args, repo: Path, lib_path: Path) -> dict:
    info = {
        "source_sha": None,
        "source_dirty": None,
        "lib_sha256": None,
        "lib_mtime": None,
        "makefile_default_arch": None,
        "makefile_default_debug": None,
        "makefile_default_model": None,
        "nvcc": None,
        "python": platform.python_version(),
    }
    if repo is not None:
        try:
            info["source_sha"] = subprocess.run(
                ["git", "-C", str(repo), "rev-parse", "HEAD"],
                capture_output=True, text=True, check=True,
            ).stdout.strip()
            info["source_dirty"] = bool(
                subprocess.run(
                    ["git", "-C", str(repo), "status", "--porcelain"],
                    capture_output=True, text=True, check=True,
                ).stdout.strip()
            )
        except (subprocess.CalledProcessError, OSError) as exc:
            info["source_sha_error"] = str(exc)
    if lib_path is not None and lib_path.is_file():
        info["lib_sha256"] = _sha256_file(lib_path)
        info["lib_mtime"] = lib_path.stat().st_mtime
    makefile = repo / "Makefile" if repo is not None else None
    if makefile is not None and makefile.is_file():
        text = makefile.read_text(encoding="utf-8")
        for key in ("ARCH", "DEBUG", "MODEL"):
            for line in text.splitlines():
                if line.startswith(f"{key} "):
                    info[f"makefile_default_{key.lower()}"] = line.split("=", 1)[1].strip()
                    break
    try:
        info["nvcc"] = subprocess.run(
            ["nvcc", "--version"], capture_output=True, text=True,
        ).stdout.strip().splitlines()[-1]
    except (OSError, subprocess.CalledProcessError):
        info["nvcc"] = None
    return info


def torch_runtime_info() -> dict:
    import torch
    try:
        import transformers
        transformers_version = transformers.__version__
    except Exception:  # noqa: BLE001
        transformers_version = None
    return {
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu_name": torch.cuda.get_device_name(),
        "transformers": transformers_version,
    }


def strict_error_metrics(got, want) -> dict:
    """Strict elementwise error and RMS, computed separately (NOT tolerance-gated)."""
    import torch
    delta = got - want
    abs_delta = delta.abs()
    n = abs_delta.numel()
    max_abs, flat_index = abs_delta.reshape(-1).max(dim=0)
    elementwise_rms = float(torch.sqrt(delta.double().square().mean()))
    want_rms = float(torch.sqrt(want.double().square().mean()))
    rel_rms = elementwise_rms / want_rms if want_rms > 0.0 else float("inf")
    bitwise_equal = int((got.contiguous().view(torch.int32) == want.contiguous().view(torch.int32)).sum())
    close = torch.isclose(got, want, atol=0.01, rtol=0.01)
    finite = bool(torch.isfinite(got).all() and torch.isfinite(want).all())
    return {
        "passed": finite and bool(close.all()),
        "mismatched_elements": int((~close).sum()),
        "finite": finite,
        "tolerance": {"atol": 0.01, "rtol": 0.01},
        "elementwise_max_abs": float(max_abs),
        "elementwise_rms": elementwise_rms,
        "rel_rms": rel_rms,
        "max_rel": float((abs_delta / want.abs().clamp_min(1e-6)).max()),
        "bitwise_equal_elements": bitwise_equal,
        "bitwise_equal_fraction": bitwise_equal / n if n else 1.0,
        "worst_flat_index": int(flat_index),
        "numel": n,
    }


def repeat_verdict(outputs) -> dict:
    """Bit-identity across repeats + first divergent element per repeat."""
    base = outputs[0]
    base_bytes = _tensor_bytes(base)
    verdict = {
        "repeat_sha256": [_sha256_bytes(_tensor_bytes(o)) for o in outputs],
        "bitwise_stable": all(_tensor_bytes(o) == base_bytes for o in outputs[1:]),
        "all_finite": all(bool(__import__("torch").isfinite(o).all()) for o in outputs),
        "first_divergent_flat_index": None,
        "pairwise_first_divergent_flat_index": [],
    }
    for other in outputs[1:]:
        verdict["pairwise_first_divergent_flat_index"].append(
            _first_divergent_flat_index(base, other)
        )
    # First element where ANY pair diverges (the earliest divergent intermediate).
    first = None
    for other in outputs[1:]:
        idx = _first_divergent_flat_index(base, other)
        if idx is not None and (first is None or idx < first):
            first = idx
    verdict["first_divergent_flat_index"] = first
    return verdict


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, default=None,
                   help="TAPID worktree root (for source SHA + loader import)")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--reference-dir", type=Path, required=True)
    p.add_argument("--lib", type=Path, required=True)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--token-lengths", default="4,32,64,1024")
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--work-slabs", type=int, default=9)
    p.add_argument("--timeout-ms", type=int, default=7_200_000)
    p.add_argument("--watchdog-ms", type=int, default=0)
    p.add_argument("--skip-layers", action="store_true",
                   help="skip the per-layer prefix divergence scan")
    p.add_argument("--report-path", type=Path, default=None)
    args = p.parse_args(argv)
    if args.repeats < 2:
        p.error("--repeats must be >= 2 to check bit-identity")
    try:
        lengths = tuple(int(x) for x in args.token_lengths.split(","))
    except ValueError:
        p.error("--token-lengths must be comma-separated positive integers")
    if not lengths or any(x <= 0 for x in lengths) or len(set(lengths)) != len(lengths):
        p.error("--token-lengths must be unique positive integers")
    args.token_lengths = lengths
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    repo = args.repo

    # Locate the worktree: prefer --repo, else the repo containing this repo's loader.
    if repo is None:
        repo = Path(__file__).resolve().parents[4]
    repo = repo.resolve()
    for entry in (str(repo), str(repo / "python")):
        if entry not in sys.path:
            sys.path.insert(0, entry)

    import torch
    from tapid.bench.abi import Abi, DTYPE_F32
    from tapid.bench.session import Deployment, Session
    from models.model_assembly.qwen3_5_122b_moe import loader as moe_loader

    lengths = args.token_lengths
    report = {
        "schema": "tapid.qwen35_122b.ep.bitwise_baseline.v1",
        "criterion": "bitwise_stable (tolerance-only repeat check revoked)",
        "provenance": provenance(args, repo, args.lib),
        "runtime": torch_runtime_info(),
        "checkpoint": str(args.checkpoint.resolve()),
        "reference_dir": str(args.reference_dir.resolve()),
        "token_lengths": list(lengths),
        "repeats": args.repeats,
        "work_slabs": args.work_slabs,
        "inflight_quota": 1,
        "layer_checks_requested": not args.skip_layers,
        "captures": [],
        "results": {},
    }
    lib_path = args.lib.resolve()
    report["provenance"]["lib_sha256"] = _sha256_file(lib_path)
    report["provenance"]["checkpoint_index_sha256"] = _sha256_file(
        args.checkpoint.resolve() / "model.safetensors.index.json")

    def write_report(tag: str) -> None:
        if args.report_path is None:
            return
        path = Path(args.report_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2, sort_keys=True),
                        encoding="utf-8")
        print(f"[baseline] wrote {tag} report -> {path}", flush=True)

    abi = Abi(lib_path)
    raw = moe_loader.load_raw(args.checkpoint.resolve())
    loaded = moe_loader.build_loaded_model(raw, device=f"cuda:{args.gpu}")
    del raw
    pipeline = moe_loader.ep_pipeline(abi)

    def load_ref(length: int):
        import json as _json
        from safetensors import safe_open
        refdir = args.reference_dir.resolve()
        manifest = _json.loads((refdir / "manifest.json").read_text(encoding="utf-8"))
        entry = manifest["artifacts"][str(length)]
        tensors = {}
        with safe_open(str(refdir / entry["file"]), framework="pt", device="cpu") as h:
            for name in h.keys():
                tensors[name] = h.get_tensor(name)
        return tensors

    deployment = Deployment(inflight_quota=1)
    with Session([args.gpu], synthetic_experts=False, abi=abi,
                 work_slabs=args.work_slabs) as session:
        session.load_model(pipeline, lambda _dep: loaded, deployment=deployment,
                           timeout_ms=args.timeout_ms)

        request_serial = 0

        def submit_fetch(request_id, embedding, tokens):
            nonlocal request_serial
            requested_tag = request_id
            request_serial += 1
            request_id = 0x5B000000 + request_serial
            session.submit(request_id, embedding, tokens, moe_loader.HIDDEN,
                           dtype=DTYPE_F32)
            values, rows, cols = session.fetch(
                request_id, tokens * moe_loader.HIDDEN, timeout_ms=args.timeout_ms)
            if (rows, cols) != (tokens, moe_loader.HIDDEN):
                raise RuntimeError(f"got {rows}x{cols}, want {tokens}x{moe_loader.HIDDEN}")
            result = torch.tensor(values, dtype=torch.float32).reshape(
                tokens, moe_loader.HIDDEN).contiguous()
            if args.report_path:
                raw_dir = args.report_path.with_suffix(".raw")
                raw_dir.mkdir(parents=True, exist_ok=True)
                raw_path = raw_dir / f"{request_id:016x}.f32"
                raw_path.write_bytes(_tensor_bytes(result))
                report["captures"].append({"request_id": request_id, "requested_tag": requested_tag,
                                           "rows": rows, "cols": cols, "path": str(raw_path)})
            return result

        # ---- phase 1: final hidden, bitwise repeat check + strict error ----
        for length in lengths:
            ref = load_ref(length)
            embedding = ref["embed_out"]
            golden = ref["final_norm_out"]
            outputs = []
            for repeat in range(args.repeats):
                rid = 0x5A10_0000 + length * 64 + repeat
                outputs.append(submit_fetch(rid, embedding, length))
            rv = repeat_verdict(outputs)
            rv["strict_error_vs_golden"] = strict_error_metrics(outputs[0], golden)
            report["results"][str(length)] = rv
            print(
                f"[baseline] tokens={length} bitwise_stable={rv['bitwise_stable']} "
                f"first_div={rv['first_divergent_flat_index']} "
                f"max_abs={rv['strict_error_vs_golden']['elementwise_max_abs']:.6e} "
                f"rms={rv['strict_error_vs_golden']['elementwise_rms']:.6e} "
                f"rel_rms={rv['strict_error_vs_golden']['rel_rms']:.6e} "
                f"hashes={rv['repeat_sha256'][0][:12]}.../{rv['repeat_sha256'][-1][:12]}",
                flush=True)
            del ref, outputs, golden
        write_report("phase-1")

        # ---- phase 2: per-layer prefix, first divergent intermediate ----
        if not args.skip_layers:
            for layer in range(moe_loader.NUM_LAYERS):
                for stop in ("mixer", "moe"):
                    prefix = moe_loader.ep_pipeline(abi, through_layer=layer, stop=stop)
                    session.load_program(prefix.payload(), deployment,
                                         timeout_ms=args.timeout_ms)
                    key = f"layer{layer}.{stop}"
                    for length in lengths:
                        ref = load_ref(length)
                        embedding = ref["embed_out"]
                        if stop == "mixer":
                            golden = embedding if layer == 0 else ref[f"layer.{layer-1}.residual_out"]
                            golden = golden + ref[f"layer.{layer}.mixer_out"]
                        else:
                            golden = ref[f"layer.{layer}.residual_out"]
                        outputs = []
                        for repeat in range(args.repeats):
                            rid = 0x5A11_0000 + layer * 0x10000 + (0 if stop == "mixer" else 0x1000) + length * 16 + repeat
                            outputs.append(submit_fetch(rid, embedding, length))
                        rv = repeat_verdict(outputs)
                        rv["strict_error_vs_golden"] = strict_error_metrics(outputs[0], golden)
                        report["results"][str(length)].setdefault("layers", {})[key] = rv
                        del ref, outputs, golden
                write_report(f"phase-2-layer{layer}")

    report["passed"] = all(
        r["bitwise_stable"] and r["all_finite"] and r["strict_error_vs_golden"]["passed"]
        and all(v["bitwise_stable"] and v["all_finite"] and v["strict_error_vs_golden"]["passed"]
                for v in r.get("layers", {}).values())
        for r in report["results"].values())
    write_report("final")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
