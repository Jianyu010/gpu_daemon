#!/usr/bin/env python3
"""G2.1 — replay the four-layer Qwen3.5-122B-A10B fixture through TAPID EP.

Loads the four-layer fixture with `models.model_assembly.qwen3_5_122b_moe.loader`,
installs the EP-marked logical pipeline through `Session.load_model` (single-card
{dev0}, every contribution on the self-lane), then replays the HF FP32 reference
embeddings at 4 / 32 / 64 / 1024 tokens and gates:

1. the full pipeline's final hidden state against the golden `final_norm_out`
   (rel-rms/max-abs + repeat determinism), and
2. per-layer prefix programs against the layer reference tensors. A program
   truncated after layer N's expert step fetches `layer.N.residual_out` (the
   terminal flag lowers onto core_ep_combine); one truncated after layer N's
   mixer fetches the post-residual mixer result, compared against the reference
   `residual_out(N-1) + mixer_out(N)` (embedding for N=0). This localizes a
   mismatch to one layer and one half (mixer vs EP) without any core
   intermediate-readback support.

The reference embeds its token ids itself; TAPID has no embedding stage, so the
runner feeds the widened FP32 `embed_out` tensor straight in. References are read
exactly as the `qwen35_122b_reference.py` producer wrote them (artifact keys
`input_ids`, `embed_out`, `layer.N.*`, `final_norm_out`). The remaining dumped
tensors (pre_norm_out, router_*, expert_out, recombine_out) are internal to
stages/carriers and need a core readback feature; see `layer_reference_keys`.

Run (queued, never `gpu reserve`):
    gpu run --gpus 1 --wait 30m --timeout 90m -- \
      python3 python/tapid/bench/qwen35/qwen35_122b_g2_1.py \
        --checkpoint /data/models/Qwen3.5-122B-A10B \
        --reference-dir /data/ljy/g2_1/qwen35-122b-4layer-reference-20260925 \
        --lib /data/ljy/worktrees/mc-ep/build/libtapid_py.so --gpu 0 \
        --work-slabs 9

Pool configuration (gate-harness config, not a scheduler change): the
core_ep_combine emit reserves ``reserve_peak`` work slabs while its combine
window still retains the sink slab, so the pyshim's default 4-slab pool
cannot admit the 4-slab emit (observed as ``budget starve pc=5 want=4
free=3``). This runner keeps exactly one request in flight — every submit is
followed by its fetch before the next submit — so it deploys
``Deployment(inflight_quota=1)`` and opens the session with
``work_slabs=9`` (the full-gate build config, SETFLAGS_wheel/full
``TAPID_TEST_WORK_SLABS=9``, under MAX_WORK_SLABS_CAP=16). Together these
make the load-time plan check (issue #187 I1) enforce
``inflight_quota * reserve_peak + MAX_COMBINE_WINDOWS <= work_slabs`` —
1*4 + 2 <= 9 for this fixture — instead of silently running an
over-subscribed pool.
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

REPO_ROOT = Path(__file__).resolve().parents[4]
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


def write_report(report: dict, path, phase: str) -> None:
    """Persist the report JSON (partial after phase 1, otherwise final).

    A later hang must not hide an earlier numerical verdict, so the runner
    writes out the report the moment a phase completes rather than only at the
    end of ``run``. A missing path is a no-op: stdout carries the verdicts.
    """
    if path is None:
        return
    try:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        print(f"[runner] wrote {phase} report to {path}", flush=True)
    except OSError as exc:
        print(f"[runner] failed to write {phase} report to {path}: {exc}",
              flush=True)
        raise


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


def layer_reference_keys() -> list[str]:
    """Per-layer reference tensors the prefix-pipeline compare covers.

    ``residual_out`` is the sink of a program truncated after layer N's expert
    step (the terminal flag lowers onto core_ep_combine, whose weighted sum over
    routed/shared contributions plus the weight-1 SELF residual is exactly the
    layer output). ``mixer_out`` is compared through a program truncated after
    layer N's mixer: its sink is the post-residual mixer result, checked against
    the reference ``residual_out(N-1) + mixer_out(N)`` (embedding for N=0).

    The remaining dumped tensors (pre_norm_out, router_logits, router_topk_ids,
    router_topk_weights, expert_out, recombine_out) are stage- or carrier-
    internal: the supported submit/fetch path surfaces terminal sinks only, so
    comparing them needs a core intermediate-readback feature (tracked as the
    follow-up to this gate, not improvised here)."""
    return [f"layer.{n}.{key}"
            for n in range(moe_loader.NUM_LAYERS)
            for key in ("residual_out", "mixer_out")]


def collect_layer_references(artifact: dict) -> dict:
    """Keep only the tensors the run compares; drops the rest of the artifact."""
    keep = {"embed_out": artifact["embed_out"].contiguous(),
            "final_norm_out": artifact["final_norm_out"].contiguous()}
    for key in layer_reference_keys():
        if key not in artifact:
            raise ValueError(f"reference artifact lacks {key}")
        keep[key] = artifact[key].contiguous()
    return keep


def _start_watchdog(session, period_ms: int):
    """Periodically print the device debug dump while the session runs.

    Triage aid for GPU gates: a wedged persistent kernel shows up as a fetch
    that never returns, and the dump (buffer states, issuer status, worker
    histogram, stalled scoreboard/list) is the only device-side evidence
    available without a debugger. Returns None when disabled (period_ms <= 0).
    """
    if period_ms <= 0:
        return None
    import sys
    import threading

    started = time.monotonic()
    stop = threading.Event()

    def _loop():
        while not stop.wait(period_ms / 1000.0):
            try:
                print(f"[watchdog +{time.monotonic() - started:.0f}s]", flush=True)
                session.debug_dump(0)
                sys.stdout.flush()
                records = session.read_trace(0, max_n=4096)
                for r in records[-16:]:
                    print(f"[trace] round={r.round} event={r.event} pc={r.pc} "
                          f"kind={r.node_kind} layer={r.layer_idx} "
                          f"src={r.source_dblock} sink={r.sink_dblock} "
                          f"peak={r.reserve_peak} "
                          f"free={r.free_before}->{r.free_after}", flush=True)
            except Exception as exc:  # noqa: BLE001 - never kill the gate
                print(f"[watchdog error] {exc}", flush=True)

    threading.Thread(target=_loop, daemon=True).start()
    return stop


def _n_parameters(raw: Mapping[str, object]) -> int:
    return sum(getattr(t, "numel", lambda: 0)() for t in raw.values())


def run(args) -> dict:
    import torch
    from tapid.bench.abi import Abi, DTYPE_F32, N_ROWS_BUFFER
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
        "work_slabs": args.work_slabs,
        "inflight_quota": 1,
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
        missing_layers = [key for key in layer_reference_keys()
                          if key not in probe]
        if missing_layers:
            raise ValueError(
                f"reference artifact lacks per-layer tensors: {missing_layers}")
        report["check_only"] = True
        report["layer_reference_tensors"] = layer_reference_keys()
        report["weight_prepare_seconds"] = time.monotonic() - load_started
        return report

    if args.lib is None:
        raise ValueError("--lib is required for a CUDA run (omit it only with --check-only)")

    abi = Abi(args.lib)
    if max(token_lengths) * (moe_loader.TOPK + 2) > abi[N_ROWS_BUFFER]:
        raise ValueError("ten-contribution combine exceeds library row capacity")
    loaded = moe_loader.build_loaded_model(raw, device=f"cuda:{args.gpu}")
    del raw
    report["weight_prepare_seconds"] = time.monotonic() - load_started

    pipeline = moe_loader.ep_pipeline(abi)
    report["pipeline_names"] = list(pipeline.names)
    report["pipeline_node_kinds"] = list(pipeline.kinds)

    session_started = time.monotonic()
    # One request in flight (see module docstring): declare it in the plan so
    # the I1 load-time check sizes the pool against the real demand
    # (quota * reserve_peak + MAX_COMBINE_WINDOWS <= work_slabs), instead of
    # the legacy inflight_quota=0 that skips pool-sufficiency validation.
    deployment = Deployment(inflight_quota=1)
    with Session([args.gpu], synthetic_experts=False, abi=abi,
                 work_slabs=args.work_slabs) as session:
        session.load_model(
            pipeline,
            lambda _deployment: loaded,
            deployment=deployment,
            timeout_ms=args.timeout_ms,
        )

        # One reference load per token length; the kept tensors serve both the
        # final-hidden gate and every per-layer prefix compare below.
        references = {}
        for length in token_lengths:
            entry = manifest["artifacts"][str(length)]
            artifact = load_reference_artifact(reference_dir, entry)
            references[length] = collect_layer_references(artifact)
            del artifact
        print(f"[runner] references loaded for {token_lengths}", flush=True)

        watchdog = _start_watchdog(session, args.watchdog_ms)

        def _submit_fetch(request_id, embedding, tokens):
            print(f"[runner] submit rid={request_id:#x} tokens={tokens}",
                  flush=True)
            session.submit(
                request_id, embedding, tokens, moe_loader.HIDDEN, dtype=DTYPE_F32
            )
            values, rows, cols = session.fetch(
                request_id, tokens * moe_loader.HIDDEN, timeout_ms=args.timeout_ms
            )
            print(f"[runner] fetched rid={request_id:#x} rows={rows} cols={cols}",
                  flush=True)
            if (rows, cols) != (tokens, moe_loader.HIDDEN):
                raise RuntimeError(
                    f"{tokens} tokens returned {rows}x{cols}, expected "
                    f"{tokens}x{moe_loader.HIDDEN}"
                )
            return torch.tensor(values, dtype=torch.float32) \
                .reshape(tokens, moe_loader.HIDDEN).contiguous()

        # ---- phase 1: full pipeline, final hidden vs golden (primary gate) ----
        print("[runner] phase 1: full pipeline final-hidden gate", flush=True)
        for length in token_lengths:
            reference = references[length]
            embedding = reference["embed_out"]
            golden = reference["final_norm_out"]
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
                outputs.append(_submit_fetch(request_id, embedding, tokens))
                per_request_seconds.append(time.monotonic() - started)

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
            del outputs, got, golden

        # Phase 1 verdicts are the primary gate: surface and persist them before
        # phase 2 so a phase-2 stall cannot hide an earlier numerical result.
        print("[runner] phase 1 verdicts:", flush=True)
        for length in token_lengths:
            result = report["results"][str(length)]
            print(
                f"  tokens={length} rel_rms={result['rel_rms']:.9f} "
                f"max_abs={result['max_abs']:.6e} "
                f"max_rel={result['max_rel']:.6e} "
                f"mismatches={result['mismatched_elements']} "
                f"bitwise_stable={result['bitwise_stable_across_repeats']} "
                f"passed={result['passed']}",
                flush=True,
            )
        write_report(report, args.report_path, "phase-1")

        # ---- phase 2: per-layer prefix programs vs layer reference tensors ----
        # Each prefix installs a truncated program (weights stay bound) whose
        # terminal sink surfaces one layer-half of the network. One submit per
        # (prefix, length): the repeat-determinism gate is phase 1's job.
        layer_reports = {str(length): {} for length in token_lengths}
        for layer in range(moe_loader.NUM_LAYERS):
            for stop in ("mixer", "moe"):
                print(f"[runner] phase 2: prefix layer={layer} stop={stop}",
                      flush=True)
                prefix = moe_loader.ep_pipeline(
                    abi, through_layer=layer, stop=stop)
                session.load_program(
                    prefix.payload(), deployment, timeout_ms=args.timeout_ms
                )
                for length in token_lengths:
                    reference = references[length]
                    tokens = length
                    request_id = (0x5211_0000 if stop == "mixer" else 0x5212_0000) \
                        + layer * 0x100 + length
                    started = time.monotonic()
                    got = _submit_fetch(request_id, reference["embed_out"], tokens)
                    seconds = time.monotonic() - started
                    if stop == "mixer":
                        residual_in = reference["embed_out"] if layer == 0 \
                            else reference[f"layer.{layer - 1}.residual_out"]
                        golden = residual_in + reference[f"layer.{layer}.mixer_out"]
                    else:
                        golden = reference[f"layer.{layer}.residual_out"]
                    if not bool(torch.isfinite(got).all()):
                        raise ValueError(
                            f"layer {layer} {stop} prefix at {tokens} tokens: "
                            "TAPID output is non-finite")
                    metrics = error_metrics(got, golden)
                    close = torch.isclose(got, golden, atol=args.atol, rtol=args.rtol)
                    layer_reports[str(length)].setdefault(str(layer), {})[stop] = {
                        "passed": bool(close.all()),
                        "mismatched_elements": int((~close).sum()),
                        "request_seconds": seconds,
                        **metrics,
                    }
                    del got, golden

        for length in token_lengths:
            report["results"][str(length)]["layers"] = layer_reports[str(length)]
        report["layer_reference_tensors"] = layer_reference_keys()

    report.update({
        "gpu": torch.cuda.get_device_name(args.gpu),
        "cuda": torch.version.cuda,
        "torch": torch.__version__,
        "python": platform.python_version(),
        "tapid_library": str(abi.path.resolve()),
        "session_seconds": time.monotonic() - session_started,
    })
    report["passed"] = all(
        result["passed"]
        and all(half["passed"]
                for layer in result.get("layers", {}).values()
                for half in layer.values())
        for result in report["results"].values())
    write_report(report, args.report_path, "final")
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
    parser.add_argument("--watchdog-ms", type=int, default=0,
                        help="print a device debug dump every N ms while the "
                             "session runs (triage aid; 0 disables)")
    parser.add_argument("--work-slabs", type=int, default=9,
                        help="runtime work-slab pool size for the session "
                             "(default 9 = the full-gate build config; must "
                             "satisfy quota*reserve_peak+MAX_COMBINE_WINDOWS "
                             "or load-time validation rejects the plan)")
    parser.add_argument("--check-only", action="store_true",
                        help="load weights and verify reference mapping without a CUDA run")
    parser.add_argument("--report-path", type=Path, default=None,
                        help="write the report JSON here after phase 1 (partial) "
                             "and after phase 2 (final) so a later hang cannot "
                             "hide an earlier phase's numerical verdict")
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
