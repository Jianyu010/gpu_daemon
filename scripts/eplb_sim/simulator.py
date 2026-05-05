"""
simulator.py — Core simulation engine (Stage 2).

The simulator replays sampled inference records as if they were arriving at a
real GPU cluster.  It tracks per-GPU expert-activation load at millisecond
resolution and records every compute step as a SimEvent.

Simulation timeline
-------------------
Batches are processed sequentially (batch N+1 starts only after batch N finishes).

For each batch of N prompts:
  t₀            prefill       duration = step_time_us/1000  (sum of layer straggler times)
  t₀+x          decode step 0 same formula
  t₀+x+y        decode step 1 ...
  ...
  t₀+x+K·y      batch done    K = max(n_decoding in batch)

"Alive" prompts at a decode step k = prompts with n_decoding > k.

EPLB rebalancing
----------------
Every `eplb_interval` batches the EPLBManager recomputes the expert-to-GPU
assignment from the accumulated routing statistics of that window.  The new
strategy takes effect *instantly* at the start of the next batch (simulating
vLLM's async expert-migration which is considered near-instantaneous).

Output
------
A SimRun object containing:
  - events: List[SimEvent]  — one entry per compute step
  - strategy_changes: list of (batch_idx, strategy_version) when strategy changed
  - summary stats
"""
from __future__ import annotations

import json
import logging
import os
from dataclasses import asdict, dataclass, field
from itertools import islice
from typing import Any, Dict, Iterator, List, Optional, Tuple

from config import SimConfig
from eplb import EPLBManager, EPLBStrategy, LayerLoadResult, LoadResult, compute_loads
from scenarios import BaseScenario

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# SimEvent: one compute step
# ---------------------------------------------------------------------------

@dataclass
class SimEvent:
    """A single prefill or decode step for one batch."""

    # ── Time ─────────────────────────────────────────────────────────────
    timestamp_ms: float           # wall-clock start of this compute step (ms)
    duration_ms: float            # step_time_us/1000 — physics-based from routing load

    # ── Batch ────────────────────────────────────────────────────────────
    batch_id: int
    phase: str                    # "prefill" | "decode"
    decode_step: Optional[int]    # step index within decode; None for prefill

    # ── GPU state ────────────────────────────────────────────────────────
    gpu_loads_abs: List[int]      # absolute activation count per GPU
    gpu_loads_norm: List[float]   # normalized to sum = 1.0
    imbalance_ratio: float        # max_load / mean_load  (1.0 = perfect)
    perfect_load_per_gpu: float   # total / n_gpus (theoretical ideal)
    gap_from_perfect: float       # imbalance_ratio - 1.0

    # ── Prompt count ─────────────────────────────────────────────────────
    alive_prompts: int            # prompts still in flight in this batch

    # ── Strategy info ────────────────────────────────────────────────────
    strategy_version: int         # which EPLB strategy is active

    # ── Per-layer GPU breakdown ────────────────────────────────────────────
    step_time_us: float = 0.0
    layer_time_us: List[float] = field(default_factory=list)      # straggler time per MoE layer
    straggler_gpu: List[int] = field(default_factory=list)        # straggler GPU index per layer
    gpu_time_us: List[List[float]] = field(default_factory=list)  # [layer][gpu] compute time us
    gpu_wait_us: List[List[float]] = field(default_factory=list)  # [layer][gpu] idle wait us

    # ── Scenario info (optional, for multi-topic) ────────────────────────
    active_topic: Optional[str] = None


# ---------------------------------------------------------------------------
# SimRun: the complete output of one simulation run
# ---------------------------------------------------------------------------

@dataclass
class SimRun:
    """Result container for a complete simulation."""
    config: Dict[str, Any]
    scenario_desc: str
    events: List[SimEvent] = field(default_factory=list)
    strategy_changes: List[Dict[str, Any]] = field(default_factory=list)

    # ── Aggregate stats (filled in by Simulator after run) ───────────────
    total_batches: int = 0
    total_time_ms: float = 0.0
    mean_imbalance: float = 0.0
    max_imbalance: float = 0.0
    mean_gap_from_perfect: float = 0.0
    perfect_balance_time_ms: float = 0.0
    gap_time_ms: float = 0.0

    def compute_stats(self) -> None:
        """Recompute aggregate statistics from events in place."""
        if not self.events:
            return
        ratios = [e.imbalance_ratio for e in self.events]
        gaps = [e.gap_from_perfect for e in self.events]
        self.mean_imbalance = sum(ratios) / len(ratios)
        self.max_imbalance = max(ratios)
        self.mean_gap_from_perfect = sum(gaps) / len(gaps)

    def save(self, path: str) -> None:
        """Serialise the run to a JSON file."""
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        data = {
            "config": self.config,
            "scenario": self.scenario_desc,
            "total_batches": self.total_batches,
            "total_time_ms": self.total_time_ms,
            "mean_imbalance": self.mean_imbalance,
            "max_imbalance": self.max_imbalance,
            "mean_gap_from_perfect": self.mean_gap_from_perfect,
            "perfect_balance_time_ms": self.perfect_balance_time_ms,
            "gap_time_ms": self.gap_time_ms,
            "strategy_changes": self.strategy_changes,
            "events": [asdict(e) for e in self.events],
        }
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        os.replace(tmp, path)
        logger.info("Saved simulation run → %s  (%d events)", path, len(self.events))


# ---------------------------------------------------------------------------
# Simulator
# ---------------------------------------------------------------------------

class Simulator:
    """
    Drives the simulation loop.

    Parameters
    ----------
    cfg      : SimConfig
    scenario : a BaseScenario that yields batches
    sampled_records : all sampled records (used to build the initial EPLB strategy
                      when cfg.initial_strategy == "sampled_average")
    """

    def __init__(
        self,
        cfg: SimConfig,
        scenario: BaseScenario,
        sampled_records: Optional[List[Dict[str, Any]]] = None,
    ):
        self.cfg = cfg
        self.scenario = scenario

        # Build EPLB manager
        self.eplb = EPLBManager(
            n_experts=cfg.n_experts,
            n_gpus=cfg.n_gpus,
            n_moe_layers=cfg.n_moe_layers,
            eplb_interval=cfg.eplb_interval,
            redundancy_gpus=cfg.redundancy_gpus,
        )

        # Initialise baseline strategy
        if cfg.initial_strategy == "sampled_average" and sampled_records:
            self.eplb.init_from_sampled(sampled_records)
        else:
            if cfg.initial_strategy == "sampled_average":
                logger.warning(
                    "initial_strategy='sampled_average' but no sampled_records provided "
                    "— falling back to uniform."
                )
            self.eplb.init_uniform()

    # ------------------------------------------------------------------ #
    # Main simulation loop                                                 #
    # ------------------------------------------------------------------ #

    def run(
        self,
        n_batches: int,
        log_every: int = 500,
    ) -> SimRun:
        """
        Run the simulation for *n_batches* batches.

        Parameters
        ----------
        n_batches : total number of batches to simulate
        log_every : print progress every N batches

        Returns
        -------
        SimRun
        """
        cfg = self.cfg
        run = SimRun(
            config={
                "n_experts": cfg.n_experts,
                "n_moe_layers": cfg.n_moe_layers,
                "top_k": cfg.top_k,
                "n_gpus": cfg.n_gpus,
                "redundancy_gpus": cfg.redundancy_gpus,
                "total_gpus": cfg.total_gpus,
                "batch_size": cfg.batch_size,
                "t_load_us": cfg.t_load_us,
                "t_token_us": cfg.t_token_us,
                "eplb_interval": cfg.eplb_interval,
                "initial_strategy": cfg.initial_strategy,
                "initial_strategy_topic": cfg.initial_strategy_topic,
                "n_batches": n_batches,
            },
            scenario_desc=repr(self.scenario),
        )

        current_time_ms: float = 0.0
        perfect_time_ms: float = 0.0
        batch_gen: Iterator[List[Dict[str, Any]]] = islice(
            self.scenario.batches(cfg.batch_size), n_batches
        )

        for batch_idx, batch in enumerate(batch_gen):
            strategy = self.eplb.strategy  # current active strategy

            # ── Active topic annotation ───────────────────────────────────
            active_topic: Optional[str] = None
            if batch:
                active_topic = batch[0].get("_batch_mix") or batch[0].get("_active_topic")

            # ── Prefill step ──────────────────────────────────────────────
            load = compute_loads(
                batch,
                phase="prefill",
                strategy=strategy,
                t_load_us=cfg.t_load_us,
                t_token_us=cfg.t_token_us,
            )
            step_duration_ms = load.step_time_us / 1000.0
            perfect_step_ms = sum(
                sum(lr.gpu_time_us) / max(len(lr.gpu_time_us), 1)
                for lr in load.layer_results
            ) / 1000.0
            run.events.append(SimEvent(
                timestamp_ms=current_time_ms,
                duration_ms=step_duration_ms,
                batch_id=batch_idx,
                phase="prefill",
                decode_step=None,
                gpu_loads_abs=load.gpu_loads_abs,
                gpu_loads_norm=load.gpu_loads_norm,
                imbalance_ratio=load.imbalance_ratio,
                perfect_load_per_gpu=load.perfect_load_per_gpu,
                gap_from_perfect=load.gap_from_perfect,
                alive_prompts=len(batch),
                strategy_version=strategy.version,
                step_time_us=load.step_time_us,
                layer_time_us=[lr.layer_time_us for lr in load.layer_results],
                straggler_gpu=[lr.straggler_gpu for lr in load.layer_results],
                gpu_time_us=[lr.gpu_time_us for lr in load.layer_results],
                gpu_wait_us=[lr.wait_us for lr in load.layer_results],
                active_topic=active_topic,
            ))
            current_time_ms += step_duration_ms
            perfect_time_ms += perfect_step_ms

            # ── Decode steps ──────────────────────────────────────────────
            max_decode_steps = max(
                (p.get("n_decoding", 0) for p in batch), default=0
            )

            for step in range(max_decode_steps):
                # Prompts still alive at this decode step
                alive = [p for p in batch if p.get("n_decoding", 0) > step]
                if not alive:
                    break

                load = compute_loads(
                    alive,
                    phase="decode",
                    strategy=strategy,
                    decode_step=step,
                    t_load_us=cfg.t_load_us,
                    t_token_us=cfg.t_token_us,
                )
                step_duration_ms = load.step_time_us / 1000.0
                perfect_step_ms = sum(
                    sum(lr.gpu_time_us) / max(len(lr.gpu_time_us), 1)
                    for lr in load.layer_results
                ) / 1000.0
                run.events.append(SimEvent(
                    timestamp_ms=current_time_ms,
                    duration_ms=step_duration_ms,
                    batch_id=batch_idx,
                    phase="decode",
                    decode_step=step,
                    gpu_loads_abs=load.gpu_loads_abs,
                    gpu_loads_norm=load.gpu_loads_norm,
                    imbalance_ratio=load.imbalance_ratio,
                    perfect_load_per_gpu=load.perfect_load_per_gpu,
                    gap_from_perfect=load.gap_from_perfect,
                    alive_prompts=len(alive),
                    strategy_version=strategy.version,
                    step_time_us=load.step_time_us,
                    layer_time_us=[lr.layer_time_us for lr in load.layer_results],
                    straggler_gpu=[lr.straggler_gpu for lr in load.layer_results],
                    gpu_time_us=[lr.gpu_time_us for lr in load.layer_results],
                    gpu_wait_us=[lr.wait_us for lr in load.layer_results],
                    active_topic=active_topic,
                ))
                current_time_ms += step_duration_ms
                perfect_time_ms += perfect_step_ms

            new_strategy = self.eplb.observe_batch(batch, batch_idx)
            if new_strategy is not None:
                run.strategy_changes.append({
                    "batch_idx": batch_idx + 1,
                    "timestamp_ms": current_time_ms,
                    "strategy_version": new_strategy.version,
                })

            # ── Logging ───────────────────────────────────────────────────
            if (batch_idx + 1) % log_every == 0:
                last = run.events[-1]
                logger.info(
                    "Batch %5d/%d  t=%.1f ms  imbalance=%.3f  strategy_v%d  topic=%s",
                    batch_idx + 1,
                    n_batches,
                    current_time_ms,
                    last.imbalance_ratio,
                    last.strategy_version,
                    active_topic or "—",
                )

        # ── Finalise ──────────────────────────────────────────────────────
        run.total_batches = n_batches
        run.total_time_ms = current_time_ms
        run.perfect_balance_time_ms = perfect_time_ms
        run.gap_time_ms = current_time_ms - perfect_time_ms
        run.compute_stats()

        logger.info(
            "Simulation done: %d batches, %.1f ms total, "
            "mean_imbalance=%.4f, mean_gap=%.4f",
            run.total_batches,
            run.total_time_ms,
            run.mean_imbalance,
            run.mean_gap_from_perfect,
        )
        return run
