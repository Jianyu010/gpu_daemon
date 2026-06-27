"""
vllm_moe_probe.py — measure vLLM's *MoE-layer* wall-clock during prefill on real GPUs.

This is the vLLM half of the direct TAPID-vs-vLLM comparison (see DIRECT_COMPARISON_PLAN.md).
It runs the full DeepSeek-V2-Lite model in vLLM with expert parallelism (+ EPLB if available),
registers CUDA-event timers around each MoE module, drives prefill over the prompt sets, and
writes per-layer MoE-module times per prefill step.

Scope split (deliberate, for robustness):
  - TIMING (only a real vLLM run can give this) → produced here.
  - ROUTINGS (matched workload for TAPID replay) → produced by the existing `sampler.py`
    using the *same* checkpoint, so both systems see the same model's routing decisions.
    Capturing routings from vLLM's internal dispatch is version-fragile; if you want
    single-run capture, wire it in after confirming the installed vLLM's internals on-node.

Run on the GPU node (NOT in the build container — needs CUDA + vLLM):

    python vllm_moe_probe.py \
        --model deepseek-ai/DeepSeek-V2-Lite \
        --data-dir data --output results \
        --tp 1 --ep --eplb \
        --dtype bfloat16

Outputs (under --output):
  - vllm_moe_times.json   per-topic, per-forward MoE-module times (ms), classified prefill/decode
  - vllm_run_meta.json    model/parallel/dtype/EPLB config + GPU topology for reproducibility

Notes / caveats to validate on-node:
  - enforce_eager=True is REQUIRED so Python forward hooks fire (CUDA graphs would bypass them).
    This makes absolute numbers a bit slower than graph mode, but it is applied to *both* the
    timing here and is irrelevant to TAPID; for the headline, prefer the Nsight cross-check.
  - Multi-process EP: hooks only see the local rank's modules. For tensor/expert parallel within
    one process (tp/ep in a single LLM), this is fine. For multi-node/multi-proc, aggregate ranks.
  - Cross-check the module-hook times against `torch.profiler` (--profile) and/or Nsight, and the
    per-expert kernel cost against `benchmarks/kernels/benchmark_moe.py`.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(name)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("vllm_moe_probe")


# ---------------------------------------------------------------------------
# Model-internals discovery (defensive across vLLM versions)
# ---------------------------------------------------------------------------

def _resolve_model(llm: Any) -> Any:
    """Reach the underlying nn.Module across vLLM version layouts."""
    candidates = [
        "llm_engine.model_executor.driver_worker.model_runner.model",
        "llm_engine.model_executor.driver_worker.worker.model_runner.model",
        "llm_engine.model_executor.driver_worker.model_runner.get_model",
        "llm_engine.engine_core.model_executor.driver_worker.model_runner.model",
    ]
    for path in candidates:
        obj: Any = llm
        ok = True
        for attr in path.split("."):
            if not hasattr(obj, attr):
                ok = False
                break
            obj = getattr(obj, attr)
        if ok:
            model = obj() if callable(obj) and attr == "get_model" else obj
            logger.info("Resolved model via llm.%s -> %s", path, type(model).__name__)
            return model
    raise RuntimeError(
        "Could not resolve the underlying model object. Inspect `llm.llm_engine` on your "
        "vLLM version and add the correct attribute path to _resolve_model()."
    )


def _is_moe_module(name: str, module: Any) -> bool:
    """Heuristic: a per-layer MoE block (has routed experts + a gate)."""
    cls = type(module).__name__.lower()
    if "moe" in cls:
        return True
    # DeepSeek-V2 MoE block exposes `.experts` and `.gate`; the dense layer-0 MLP does not.
    return hasattr(module, "experts") and hasattr(module, "gate")


def _layer_index(name: str) -> int:
    """Best-effort absolute layer index from a dotted module name."""
    for tok in name.split("."):
        if tok.isdigit():
            return int(tok)
    return -1


# ---------------------------------------------------------------------------
# Timing hooks (CUDA events)
# ---------------------------------------------------------------------------

class MoETimer:
    """Registers CUDA-event start/end hooks on every MoE module and records per-forward times."""

    def __init__(self, model: Any):
        import torch  # local import: only needed on the GPU node

        self.torch = torch
        self.records: List[Dict[str, Any]] = []   # one per (module, forward) after sync
        self._pending: Dict[int, Tuple[Any, Any, int, int]] = {}  # id -> (start,end,layer,ntok)
        self.handles: List[Any] = []
        self.moe_layers: List[int] = []

        for name, module in model.named_modules():
            if not _is_moe_module(name, module):
                continue
            layer = _layer_index(name)
            self.moe_layers.append(layer)
            self._attach(name, module, layer)
        logger.info("Attached MoE timers to %d modules (layers %s)",
                    len(self.handles) // 2, sorted(set(self.moe_layers)))
        if not self.handles:
            raise RuntimeError("No MoE modules matched. Adjust _is_moe_module() for this model.")

    def _attach(self, name: str, module: Any, layer: int) -> None:
        torch = self.torch

        def pre_hook(mod: Any, args: Any) -> None:
            ntok = 0
            if args and hasattr(args[0], "shape"):
                # hidden_states is typically [num_tokens, hidden] in vLLM's flat batching
                ntok = int(args[0].shape[0])
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            self._pending[id(mod)] = (start, end, layer, ntok)

        def post_hook(mod: Any, args: Any, output: Any) -> None:
            ent = self._pending.pop(id(mod), None)
            if ent is None:
                return
            start, end, lyr, ntok = ent
            end.record()
            # store events; elapsed_time read after a device sync at flush()
            self.records.append({"layer": lyr, "n_tokens": ntok,
                                 "_start": start, "_end": end, "ms": None})

        self.handles.append(module.register_forward_pre_hook(pre_hook))
        self.handles.append(module.register_forward_hook(post_hook))

    def flush(self) -> List[Dict[str, Any]]:
        """Sync the device, read all elapsed times, and return finalized records."""
        self.torch.cuda.synchronize()
        out: List[Dict[str, Any]] = []
        for r in self.records:
            r["ms"] = float(r["_start"].elapsed_time(r["_end"]))
            out.append({"layer": r["layer"], "n_tokens": r["n_tokens"], "ms": r["ms"]})
        self.records.clear()
        return out

    def remove(self) -> None:
        for h in self.handles:
            h.remove()
        self.handles.clear()


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def load_prompts(data_dir: str) -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {}
    for path in sorted(Path(data_dir).glob("*.json")):
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        topic = d.get("topic", path.stem)
        prompts = d.get("prompts", [])
        if prompts:
            out[topic] = prompts
    if not out:
        raise FileNotFoundError(f"No prompt JSONs with a 'prompts' field in {data_dir}")
    return out


def build_llm(args: argparse.Namespace) -> Any:
    from vllm import LLM

    kwargs: Dict[str, Any] = dict(
        model=args.model,
        trust_remote_code=True,
        dtype=args.dtype,
        tensor_parallel_size=args.tp,
        enforce_eager=True,            # REQUIRED for forward hooks to fire
        gpu_memory_utilization=args.gpu_mem_util,
        max_model_len=args.max_model_len,
    )
    if args.ep:
        kwargs["enable_expert_parallel"] = True
    if args.eplb:
        # EPLB kwarg names vary across vLLM versions; pass best-effort and let vLLM validate.
        # On recent vLLM: enable_eplb=True plus an eplb_config / num_redundant_experts.
        kwargs["enable_eplb"] = True
        if args.eplb_redundant is not None:
            kwargs["num_redundant_experts"] = args.eplb_redundant
    logger.info("LLM kwargs: %s", {k: v for k, v in kwargs.items() if k != "model"})
    try:
        return LLM(**kwargs)
    except TypeError as e:
        logger.warning("LLM rejected some kwargs (%s); retrying without EPLB-specific ones.", e)
        for k in ("enable_eplb", "num_redundant_experts"):
            kwargs.pop(k, None)
        return LLM(**kwargs)


def run(args: argparse.Namespace) -> None:
    from vllm import SamplingParams

    prompts_by_topic = load_prompts(args.data_dir)
    logger.info("Topics: %s", {t: len(p) for t, p in prompts_by_topic.items()})

    llm = build_llm(args)
    model = _resolve_model(llm)
    timer = MoETimer(model)

    # Prefill-only: 1 sampled token => forwards are dominated by the prefill pass.
    # Records are classified prefill (n_tokens > 1) vs decode (n_tokens == n_seqs) downstream.
    sp = SamplingParams(max_tokens=1, temperature=0.0)

    per_topic: Dict[str, List[Dict[str, Any]]] = {}
    for topic, prompts in prompts_by_topic.items():
        if args.max_prompts:
            prompts = prompts[: args.max_prompts]
        logger.info("=== topic=%s  n_prompts=%d  batch_size=%d ===",
                    topic, len(prompts), args.batch_size)
        topic_records: List[Dict[str, Any]] = []
        for b0 in range(0, len(prompts), args.batch_size):
            batch = prompts[b0 : b0 + args.batch_size]
            _ = llm.generate(batch, sp, use_tqdm=False)
            recs = timer.flush()
            for r in recs:
                r["batch_id"] = b0 // args.batch_size
                r["topic"] = topic
                # classify: a prefill forward processes many tokens at once
                r["phase"] = "prefill" if r["n_tokens"] > len(batch) else "decode"
            topic_records.extend(recs)
        per_topic[topic] = topic_records
        n_pref = sum(1 for r in topic_records if r["phase"] == "prefill")
        logger.info("topic=%s  forwards=%d (prefill module-calls=%d)",
                    topic, len(topic_records), n_pref)

    timer.remove()

    os.makedirs(args.output, exist_ok=True)
    times_path = Path(args.output) / "vllm_moe_times.json"
    with open(times_path, "w", encoding="utf-8") as f:
        json.dump({"per_topic": per_topic}, f, indent=2)
    logger.info("Wrote %s", times_path)

    meta = {
        "model": args.model,
        "dtype": args.dtype,
        "tensor_parallel_size": args.tp,
        "expert_parallel": bool(args.ep),
        "eplb": bool(args.eplb),
        "eplb_redundant": args.eplb_redundant,
        "batch_size": args.batch_size,
        "enforce_eager": True,
        "moe_layers": sorted(set(timer.moe_layers)),
    }
    try:
        import torch
        meta["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    except Exception:  # noqa: BLE001
        pass
    meta_path = Path(args.output) / "vllm_run_meta.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    logger.info("Wrote %s", meta_path)
    logger.info("Done. Pair with sampler.py routings + tapid_moe_times.json (see compare_direct.py).")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="deepseek-ai/DeepSeek-V2-Lite")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--output", default="results")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--tp", type=int, default=1, help="tensor (and expert) parallel size")
    ap.add_argument("--ep", action="store_true", help="enable expert parallelism")
    ap.add_argument("--eplb", action="store_true", help="enable async EPLB if available")
    ap.add_argument("--eplb-redundant", type=int, default=None,
                    help="num redundant experts for EPLB (match TAPID shared-pool budget)")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-prompts", type=int, default=None)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--gpu-mem-util", type=float, default=0.85)
    args = ap.parse_args()

    if "vllm" not in sys.modules:
        try:
            import vllm  # noqa: F401
        except ImportError:
            logger.error("vLLM not installed. Run this on the GPU node, not the build container.")
            sys.exit(2)
    run(args)


if __name__ == "__main__":
    main()
