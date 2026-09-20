#!/usr/bin/env python3
"""A/B the idle-poll backoff ceiling on the full 64-layer Qwen3.6-27B decoder.

`--placement pp2` (default) runs the 32+32 two-card pipeline; `--placement 1card`
runs the production single-card program with all 64 layers on `--gpu0`.
`--label` tags the report so runs of different libraries can be pooled.

One process, one weight load, every arm. `nanosleep_poll_max_ns` is runtime-
switchable (ConfigField 9) and `src/core/device_side/worker/workers.cu` re-reads it from
`d_config.rt_cfg` inside the idle-poll loop, so an arm change takes effect on
the next idle poll with no rebuild and no 45 GiB reload. That matters more than
convenience: `scripts/benchmark/README.md` shows two libraries swapping rank across
reservations twenty minutes apart, and reloading weights per arm is the largest
single source of that drift.

Protocol (scripts/benchmark/README.md):
  * every arm inside ONE reservation and ONE process,
  * arm order rotated each round so a slow patch hits every arm equally,
  * a warmup request per token count before anything is measured,
  * median AND spread reported, never a bare median,
  * the knob read back from every device before each measured request.

Usage:
  TAPID_PY_LIB=$PWD/build/libtapid_py.so PYTHONPATH=$PWD/python:$PWD \\
    python scripts/benchmark/backoff_ceiling_sweep.py \\
      --checkpoint /data/models/Qwen3.6-27B \\
      --reference 4=/path/prompt-00.safetensors \\
      --reference 64=/path/prompt-02.safetensors \\
      --arm 1000000 --arm 100000 --arm 10000 --arm 64 \\
      --rounds 3 --out results.json
"""

from __future__ import annotations

import argparse
import gc
import json
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (REPO_ROOT, REPO_ROOT / "python", REPO_ROOT / "tests/st/real_weights"):
    _p = str(_p)
    if _p not in sys.path:
        sys.path.insert(0, _p)

from models.model_assembly.qwen3_6_27b_dense import prefill as common  # noqa: E402
import qwen36_pp_2card_full as ppfull  # noqa: E402


def _parse_reference(text: str) -> "tuple[int, Path]":
    if "=" not in text:
        raise argparse.ArgumentTypeError(
            f"--reference wants TOKENS=PATH, got {text!r}"
        )
    tokens, _, path = text.partition("=")
    return int(tokens), Path(path)


def _spread(values: "list[float]") -> float:
    """(max - min) / median. The README's spread, not a stdev."""
    med = statistics.median(values)
    return (max(values) - min(values)) / med if med else 0.0


def _node_state() -> dict:
    state = {"platform": platform.platform(), "python": platform.python_version()}
    try:
        state["loadavg"] = Path("/proc/loadavg").read_text(encoding="utf-8").strip()
    except OSError:
        state["loadavg"] = None
    try:
        state["nvidia_smi"] = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,driver_version",
             "--format=csv,noheader"],
            capture_output=True, text=True, timeout=30, check=False,
        ).stdout.strip().splitlines()
    except (OSError, subprocess.SubprocessError):
        state["nvidia_smi"] = None
    return state


def run(args):
    import torch
    from tapid.bench.abi import Abi, DTYPE_F32, CONFIG_NANOSLEEP_POLL_MAX_NS
    from tapid.bench.abi import CONFIG_NANOSLEEP_POLL_DELAY_NS
    from tapid.bench.session import Session

    checkpoint = args.checkpoint.resolve()
    two_card = args.placement == "pp2"
    if two_card and args.gpu0 == args.gpu1:
        raise ValueError("--gpu0 and --gpu1 must name distinct physical GPUs")
    index_path = checkpoint / "model.safetensors.index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict):
        raise ValueError(f"{index_path} has no weight_map object")

    from safetensors import safe_open

    # Load every reference artifact up front: a mid-sweep file read would land
    # inside a measured interval's process and perturb the arm it lands in.
    cases = {}
    for tokens, path in args.reference:
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            actual = int(handle.get_slice("embedding").get_shape()[0])
        if actual != tokens:
            raise ValueError(
                f"{path} holds {actual} tokens but was declared as {tokens}"
            )
        reference = common.load_reference_artifact(path, expected_tokens=tokens)
        cases[tokens] = {
            "artifact": str(path),
            "embedding": reference["embedding"].contiguous(),
            "expected": reference["lm_head_input"].contiguous(),
        }
    token_counts = sorted(cases)
    if not token_counts:
        raise ValueError("at least one --reference is required")

    abi = Abi(args.lib)
    if two_card:
        pipeline = common.production_pp_2card_pipeline(abi)
        where = "input GPU0, output GPU1"
    else:
        pipeline = common.production_pipeline(abi, include_final_norm=True)
        where = "single card"
    print(
        f"[program] label={args.label} placement={args.placement} "
        f"{pipeline._n_steps} unrolled steps, "
        f"{len(pipeline._sections)} folded sections; {where}",
        flush=True,
    )

    node_state_start = _node_state()
    print(f"[node] loadavg at start: {node_state_start['loadavg']}", flush=True)

    records = []
    session_started = time.monotonic()
    gpus = [args.gpu0, args.gpu1] if two_card else [args.gpu0]
    with Session(gpus, synthetic_experts=False, abi=abi) as session:
        if two_card:
            ppfull._bind_half(
                session, 0, checkpoint, weight_map, abi, range(0, 32),
                include_final_norm=False, timeout_ms=args.timeout_ms,
            )
            ppfull._bind_half(
                session, 1, checkpoint, weight_map, abi, range(32, 64),
                include_final_norm=True, timeout_ms=args.timeout_ms,
            )
        else:
            ppfull._bind_half(
                session, 0, checkpoint, weight_map, abi, range(0, 64),
                include_final_norm=True, timeout_ms=args.timeout_ms,
            )
        session.launch()
        time.sleep(0.3)
        session.set_program(pipeline.payload(), timeout_ms=args.timeout_ms)

        n_devices = session.active_device_count
        base_delay = [
            session.read_config(CONFIG_NANOSLEEP_POLL_DELAY_NS, logical_id=d)
            for d in range(n_devices)
        ]
        default_ceiling = [
            session.read_config(CONFIG_NANOSLEEP_POLL_MAX_NS, logical_id=d)
            for d in range(n_devices)
        ]
        print(
            f"[config] devices={n_devices} poll_delay_ns={base_delay} "
            f"default poll_max_ns={default_ceiling}",
            flush=True,
        )

        request_id = 0x3636_5000

        def hang_snapshot(tokens: int, rid: int, started: float) -> None:
            # A fetch that outlives --fetch-timeout-ms is a hang, not a slow
            # request. Dump the live scheduling state twice, 5 s apart: whatever
            # did not move between the two is where it is stuck.
            print(f"[hang] tokens={tokens} request_id={rid:#x} no result after "
                  f"{time.monotonic() - started:.1f}s", flush=True)
            for shot in range(2):
                for d in range(n_devices):
                    print(f"[hang] snapshot {shot} device {d}", flush=True)
                    try:
                        session.debug_dump(d)
                    except Exception as exc:  # noqa: BLE001 - diagnostics only
                        print(f"[hang] debug_dump failed: {exc}", flush=True)
                if shot == 0:
                    time.sleep(5.0)
            for d in range(n_devices):
                try:
                    recs = sorted(session.read_trace(d), key=lambda r: r.clock_ns)
                except Exception as exc:  # noqa: BLE001
                    print(f"[hang] read_trace failed: {exc}", flush=True)
                    continue
                print(f"[hang] device {d} trace: {len(recs)} records, last 24:", flush=True)
                for r in recs[-24:]:
                    print(f"[hang]   t={r.clock_ns} round={r.round} ev={r.event} "
                          f"pc={r.pc}->{r.pc_out} batch={r.batch_id} "
                          f"src={r.source_pool}/{r.source_dblock} "
                          f"sink={r.sink_pool}/{r.sink_dblock} "
                          f"free={r.free_before}->{r.free_after} "
                          f"dev={r.src_device}->{r.dst_device}", flush=True)

        def one_request(tokens: int) -> dict:
            nonlocal request_id
            request_id += 1
            case = cases[tokens]
            started = time.monotonic()
            session.submit(
                request_id, case["embedding"], tokens, common.HIDDEN,
                expert_hint=1, dtype=DTYPE_F32,
            )
            try:
                values, rows, cols = session.fetch(
                    request_id, tokens * common.HIDDEN,
                    timeout_ms=args.fetch_timeout_ms,
                )
            except Exception:
                hang_snapshot(tokens, request_id, started)
                raise
            elapsed = time.monotonic() - started
            if (rows, cols) != (tokens, common.HIDDEN):
                raise RuntimeError(
                    f"returned {rows}x{cols}, expected {tokens}x{common.HIDDEN}"
                )
            output = torch.tensor(values, dtype=torch.float32).reshape(rows, cols)
            metrics = common.matrix_metrics(output, case["expected"])
            return {
                "request_seconds": elapsed,
                "finite": bool(torch.isfinite(output).all()),
                "rel_rms": metrics["rel_rms"],
                "cosine_similarity": metrics["cosine_similarity"],
                "metrics": metrics,
            }

        # Warmup at the default ceiling. The first request after launch pays
        # weight first-touch and page-in; measuring it would charge whichever
        # arm happened to go first.
        session.set_config_verified(
            CONFIG_NANOSLEEP_POLL_MAX_NS, args.arm[0], timeout_ms=args.config_timeout_ms
        )
        for tokens in token_counts:
            for i in range(args.warmups):
                w = one_request(tokens)
                print(
                    f"[warmup] tokens={tokens} #{i} "
                    f"{w['request_seconds']:.4f}s rel_rms={w['rel_rms']:.9g}",
                    flush=True,
                )

        for rnd in range(args.rounds):
            # r0 ascending over the declared arm order, r1 descending, alternating.
            arms = list(args.arm) if rnd % 2 == 0 else list(reversed(args.arm))
            for ceiling in arms:
                session.set_config_verified(
                    CONFIG_NANOSLEEP_POLL_MAX_NS, ceiling,
                    timeout_ms=args.config_timeout_ms,
                )
                readback = [
                    session.read_config(CONFIG_NANOSLEEP_POLL_MAX_NS, logical_id=d)
                    for d in range(n_devices)
                ]
                for tokens in token_counts:
                    result = one_request(tokens)
                    result.update({
                        "round": rnd,
                        "arm_ns": ceiling,
                        "tokens": tokens,
                        "poll_max_ns_readback": readback,
                    })
                    records.append(result)
                    print(
                        f"[r{rnd}] ceiling={ceiling:>8} tokens={tokens:>4} "
                        f"{result['request_seconds']:.4f}s "
                        f"rel_rms={result['rel_rms']:.9g} "
                        f"cos={result['cosine_similarity']:.9g}",
                        flush=True,
                    )

        # Leave the runtime on the default arm; a later user of this process
        # should not inherit an experiment's knob.
        session.set_config_verified(
            CONFIG_NANOSLEEP_POLL_MAX_NS, default_ceiling[0],
            timeout_ms=args.config_timeout_ms,
        )

        # Stop latency (#161): time the whole teardown -- Stop() on every
        # device, device loops draining, host threads joined, agents freed.
        # "midbatch" closes with a request still in flight and never fetched.
        close_kind = "idle"
        if args.midbatch_close_tokens:
            tokens = args.midbatch_close_tokens
            request_id += 1
            session.submit(
                request_id, cases[tokens]["embedding"], tokens, common.HIDDEN,
                expert_hint=1, dtype=DTYPE_F32,
            )
            time.sleep(args.midbatch_close_delay_s)
            close_kind = "midbatch"
        close_started = time.monotonic()
        session.close()
        close_seconds = time.monotonic() - close_started
        print(f"[close] kind={close_kind} {close_seconds:.4f}s", flush=True)

    session_seconds = time.monotonic() - session_started
    gc.collect()

    # ---- summary ----
    summary = []
    base_arm = args.arm[0]
    for tokens in token_counts:
        for ceiling in args.arm:
            walls = [
                r["request_seconds"] for r in records
                if r["tokens"] == tokens and r["arm_ns"] == ceiling
            ]
            rel = sorted({repr(r["rel_rms"]) for r in records
                          if r["tokens"] == tokens and r["arm_ns"] == ceiling})
            if not walls:
                continue
            summary.append({
                "tokens": tokens,
                "arm_ns": ceiling,
                "n": len(walls),
                "median": statistics.median(walls),
                "min": min(walls),
                "max": max(walls),
                "spread": _spread(walls),
                "rel_rms_distinct": rel,
            })
    for row in summary:
        base = next(
            (s["median"] for s in summary
             if s["tokens"] == row["tokens"] and s["arm_ns"] == base_arm),
            None,
        )
        row["delta_vs_base_s"] = (row["median"] - base) if base else None
        row["delta_vs_base_pct"] = (
            100.0 * (row["median"] - base) / base if base else None
        )

    all_rel = sorted({repr(r["rel_rms"]) for r in records})
    rel_by_tokens = {
        str(t): sorted({repr(r["rel_rms"]) for r in records if r["tokens"] == t})
        for t in token_counts
    }

    report = {
        "schema": "tapid.qwen36.backoff_ceiling_sweep.v1",
        "checkpoint": str(checkpoint),
        "checkpoint_revision": common.REVISION,
        "checkpoint_index_sha256": ppfull.tap._sha256(index_path),
        "label": args.label,
        "placement_mode": args.placement,
        "placement": (
            {"gpu0": "layers 0..31", "gpu1": "layers 32..63 + final_norm"}
            if two_card else {"gpu0": "layers 0..63 + final_norm"}
        ),
        "gpu0": args.gpu0,
        "gpu1": args.gpu1 if two_card else None,
        "library": str(args.lib) if args.lib else None,
        "arms_ns": list(args.arm),
        "rounds": args.rounds,
        "warmups": args.warmups,
        "token_counts": token_counts,
        "reference_artifacts": {str(t): cases[t]["artifact"] for t in token_counts},
        "nanosleep_poll_delay_ns": base_delay,
        "default_nanosleep_poll_max_ns": default_ceiling,
        "node_state_start": node_state_start,
        "node_state_end": _node_state(),
        "session_seconds": session_seconds,
        "close_kind": close_kind,
        "close_seconds": close_seconds,
        "records": records,
        "summary": summary,
        "rel_rms_distinct_all": all_rel,
        "rel_rms_distinct_by_tokens": rel_by_tokens,
        "rel_rms_identical_within_token_count": all(
            len(v) <= 1 for v in rel_by_tokens.values()
        ),
    }

    report["ok"] = (
        all(r["finite"] for r in records)
        and all(r["cosine_similarity"] >= args.min_cosine for r in records)
        and all(r["rel_rms"] <= args.max_rel_rms for r in records)
    )
    ok = report["ok"]

    print(json.dumps({k: v for k, v in report.items() if k != "records"},
                     indent=2, sort_keys=True), flush=True)
    if args.out:
        args.out.write_text(json.dumps(report, indent=2, sort_keys=True),
                            encoding="utf-8")
        print(f"[out] wrote {args.out}", flush=True)

    print("RESULT:", "PASS" if ok else "FAIL", flush=True)
    if not report["rel_rms_identical_within_token_count"]:
        print(
            "WARNING: rel_rms is NOT identical across arms at a fixed token count. "
            "A sleep constant cannot legally change numerics — treat this as a "
            "latent race the backoff was masking, not a benchmark result.",
            flush=True,
        )
    return report


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path,
                        default=Path("/data/models/Qwen3.6-27B"))
    parser.add_argument("--reference", type=_parse_reference, action="append",
                        default=[], metavar="TOKENS=PATH",
                        help="repeatable; one capture artifact per token count")
    parser.add_argument("--arm", type=int, action="append", default=[],
                        help="repeatable nanosleep_poll_max_ns arm; the FIRST is "
                             "the baseline every delta is quoted against")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--placement", choices=("pp2", "1card"), default="pp2")
    parser.add_argument("--label", default=None,
                        help="free-form tag recorded in the report (e.g. the arm's library)")
    parser.add_argument("--gpu0", type=int, default=0)
    parser.add_argument("--gpu1", type=int, default=1)
    parser.add_argument("--lib", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--timeout-ms", type=int, default=7_200_000)
    parser.add_argument("--config-timeout-ms", type=int, default=5_000)
    parser.add_argument("--fetch-timeout-ms", type=int, default=180_000,
                        help="a request with no result by then is treated as a hang: "
                             "the live state is dumped and the process exits nonzero")
    parser.add_argument("--midbatch-close-tokens", type=int, default=0,
                        help="submit one request of this many tokens (must be a "
                             "--reference) and close the session before fetching it")
    parser.add_argument("--midbatch-close-delay-s", type=float, default=1.0)
    parser.add_argument("--min-cosine", type=float, default=0.999)
    parser.add_argument("--max-rel-rms", type=float, default=0.02)
    args = parser.parse_args(argv)
    if args.placement == "pp2" and args.gpu0 == args.gpu1:
        parser.error("--gpu0 and --gpu1 must name distinct physical GPUs")
    if not args.arm:
        args.arm = [1000000, 100000, 10000, 64]
    if len(set(args.arm)) != len(args.arm):
        parser.error("--arm values must be distinct")
    if not args.reference:
        parser.error("at least one --reference TOKENS=PATH is required")
    if (args.midbatch_close_tokens and
            args.midbatch_close_tokens not in {t for t, _ in args.reference}):
        parser.error("--midbatch-close-tokens must match a --reference token count")
    return args


def main(argv=None):
    try:
        report = run(parse_args(argv))
    except Exception as exc:  # noqa: BLE001 — a bench driver reports, never raises
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        return 2
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
