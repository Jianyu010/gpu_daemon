"""
tapid_sim.py — Standalone simulator for the TAPID fast-help mechanism.

TAPID adds a per-GPU globally-shared expert pool on top of a fixed EP
assignment.  Unlike EPLB, experts never migrate; overloaded GPUs post help
requests and under-loaded GPUs volunteer to serve those experts from their
shared pool slots.

Key properties (from protocol spec)
-------------------------------------
- Host CPU broadcasts one scalar: mean = total_tokens / n_gpus / slots_per_gpu.
- Requester (local): post help when expert_tok > alpha_request * mean.
- Provider (local): volunteer when GPU total load <= mean (underloaded overall).
- Grant: provider decides locally; help in effect after help_delay_ms.
- Retraction: requester retracts when expert_tok < alpha_retract * mean / (n_providers+1).
- Pending requests expire after request_ttl_ms (hotspot may have faded).
- Provider picks most-overloaded pending request (priority queue, not FIFO).
- Pool is global across layers: pool_capacity = slots_per_gpu (1 layer worth).
- No EPLB rebalancing — EP assignment is fixed for the entire run.

Threshold rationale
-------------------
alpha_request > 1 avoids noise: at alpha=1 (=mean) half all experts always trigger.
alpha_retract < alpha_request gives hysteresis: prevents chattering around threshold.
request_ttl_ms drops stale pending requests so pool slots aren't occupied by
experts whose hotspot faded before a provider could be found.

Output
------
TapidRun containing TapidSimEvents, each with raw and tapid-helped metrics.
Saved as JSON for analysis / plotting.
"""
from __future__ import annotations

import json
import logging
import os
from dataclasses import asdict, dataclass, field
from itertools import islice
from typing import Any, Dict, List, Optional, Set, Tuple

from config import SimConfig
from eplb import EPLBManager, EPLBStrategy, LayerLoadResult, LoadResult, _flatten_ints, _greedy_assign
from scenarios import BaseScenario

logger = logging.getLogger(__name__)

# expert_gpu_tok[layer_idx][expert_id][gpu_id] = tokens routed here this step
ExpertGpuTok = List[Dict[int, Dict[int, int]]]


def _total_wait_us(load: LoadResult) -> float:
    return sum(sum(layer.wait_us) for layer in load.layer_results)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class TapidConfig:
    help_delay_ms: float = 7.0
    alpha_request: float = 1.5    # request help when expert_tok > alpha_request * mean
    alpha_retract: float = 0.8    # retract when expert_tok < alpha_retract * mean / (n_prov+1)
    request_ttl_ms: float = 50.0  # pending request expires if not granted within this
    pool_capacity: Optional[int] = None  # None → global dynamic slots at runtime


# ---------------------------------------------------------------------------
# HelpSession
# ---------------------------------------------------------------------------

@dataclass
class HelpSession:
    layer_idx: int
    expert_id: int
    requester_gpu: int
    provider_gpu: int
    requested_at_ms: float
    grant_time_ms: float        # help in effect once current_time_ms >= this
    active: bool = False


# ---------------------------------------------------------------------------
# Detailed routing (like compute_loads but tracks per-expert-per-GPU counts
# and accepts extra provider candidates for active help sessions)
# ---------------------------------------------------------------------------

def _compute_loads_tapid(
    prompts: List[Dict[str, Any]],
    phase: str,
    strategy: EPLBStrategy,
    decode_step: Optional[int] = None,
    t_load_us: float = 9.0,
    t_token_us: float = 0.05,
    extra_candidates: Optional[Dict[Tuple[int, int], List[int]]] = None,
) -> Tuple[LoadResult, ExpertGpuTok]:
    """
    Variant of compute_loads that additionally returns per-expert-per-GPU token
    counts and supports injecting extra provider GPUs for helped experts.

    extra_candidates: {(layer_idx, expert_id): [provider_gpu, ...]}
      When present, these REPLACE (not extend) the original candidates — exclusive routing.
      All tokens for that expert go only to the listed provider(s).
    """
    n_layers = strategy.n_moe_layers
    n_gpus = strategy.total_gpus
    extra = extra_candidates or {}

    layer_gpu_tokens: List[List[int]] = [[0] * n_gpus for _ in range(n_layers)]
    layer_gpu_experts: List[List[set]] = [[set() for _ in range(n_gpus)] for _ in range(n_layers)]
    expert_gpu_tok: ExpertGpuTok = [{} for _ in range(n_layers)]

    for prompt in prompts:
        if phase == "prefill":
            layer_decisions = prompt["prefill_result"]
        else:
            assert decode_step is not None
            dr = prompt.get("decode_result", [])
            if decode_step >= len(dr):
                continue
            layer_decisions = dr[decode_step]

        for layer_idx, expert_ids in enumerate(layer_decisions):
            if layer_idx >= n_layers:
                break
            tok_counts = layer_gpu_tokens[layer_idx]
            for expert_id in _flatten_ints(expert_ids):
                if 0 <= expert_id < strategy.n_experts:
                    key = (layer_idx, expert_id)
                    if key in extra:
                        # Exclusive: route only to provider(s), original GPU hidden
                        candidates = list(extra[key])
                    else:
                        candidates = list(strategy.gpus_for_expert(layer_idx, expert_id))
                    gpu_id = min(candidates, key=lambda g: (tok_counts[g], g))
                    tok_counts[gpu_id] += 1
                    layer_gpu_experts[layer_idx][gpu_id].add(expert_id)
                    exp_tok = expert_gpu_tok[layer_idx]
                    if expert_id not in exp_tok:
                        exp_tok[expert_id] = {}
                    exp_tok[expert_id][gpu_id] = exp_tok[expert_id].get(gpu_id, 0) + 1

    layer_results: List[LayerLoadResult] = []
    gpu_loads_abs = [0] * n_gpus
    step_time_us = 0.0

    for layer_idx in range(n_layers):
        tok = layer_gpu_tokens[layer_idx]
        n_active = [len(layer_gpu_experts[layer_idx][g]) for g in range(n_gpus)]
        gpu_time = [n_active[g] * t_load_us + tok[g] * t_token_us for g in range(n_gpus)]
        layer_time = max(gpu_time) if gpu_time else 0.0
        straggler = gpu_time.index(layer_time) if gpu_time else 0
        wait = [layer_time - t for t in gpu_time]
        layer_results.append(LayerLoadResult(
            layer_idx=layer_idx,
            gpu_token_counts=list(tok),
            gpu_active_experts=n_active,
            gpu_time_us=gpu_time,
            layer_time_us=layer_time,
            straggler_gpu=straggler,
            wait_us=wait,
        ))
        for g in range(n_gpus):
            gpu_loads_abs[g] += tok[g]
        step_time_us += layer_time

    total = sum(gpu_loads_abs)
    if total == 0:
        norm = [1.0 / n_gpus] * n_gpus
        return (
            LoadResult(gpu_loads_abs, norm, 1.0, 0.0, 0.0, layer_results, step_time_us),
            expert_gpu_tok,
        )
    perfect = total / n_gpus
    imbalance = max(gpu_loads_abs) / perfect
    norm = [c / total for c in gpu_loads_abs]
    return (
        LoadResult(gpu_loads_abs, norm, imbalance, perfect, imbalance - 1.0, layer_results, step_time_us),
        expert_gpu_tok,
    )


# ---------------------------------------------------------------------------
# HelpManager
# ---------------------------------------------------------------------------

class HelpManager:
    """
    Tracks TAPID help sessions: pending (waiting 7 ms) and active (in effect).

    Pool slots are reserved at grant time and released on retraction.
    A single provider GPU can serve multiple (layer, expert) pairs up to
    pool_capacity total.
    """

    def __init__(
        self,
        n_gpus: int,
        pool_capacity: List[int],
        help_delay_ms: float,
        alpha_request: float = 1.5,
        alpha_retract: float = 0.8,
        request_ttl_ms: float = 50.0,
    ):
        self.n_gpus = n_gpus
        self.pool_capacity = list(pool_capacity)
        self.help_delay_ms = help_delay_ms
        self.alpha_request = alpha_request
        self.alpha_retract = alpha_retract
        self.request_ttl_ms = request_ttl_ms
        self.pool_used: List[int] = [0] * n_gpus
        self.pending: List[HelpSession] = []
        self.active: List[HelpSession] = []

    def _has_pool_slot(self, layer_idx: int, gpu_id: int) -> bool:
        return self.pool_used[gpu_id] < self.pool_capacity[gpu_id]

    def _reserve_pool_slot(self, layer_idx: int, gpu_id: int) -> None:
        self.pool_used[gpu_id] += 1

    def _release_pool_slot(self, layer_idx: int, gpu_id: int) -> None:
        self.pool_used[gpu_id] -= 1

    def pool_used_summary(self) -> List[int]:
        return list(self.pool_used)

    # ------------------------------------------------------------------ #

    def step(
        self,
        current_time_ms: float,
        expert_gpu_tok: ExpertGpuTok,
        strategy: EPLBStrategy,
        layer_total_tokens: List[int],
    ) -> Tuple[List[HelpSession], List[HelpSession]]:
        """
        Process one compute step.  Updates pending/active session lists and
        the shared pool counters.

        Trigger/retraction are GPU-level (total load across all layers vs mean).
        Expert selection: least-busy (layer, expert) on the overloaded GPU.
        Routing: exclusive — helped expert's tokens go ONLY to provider.

        Returns (newly_activated, newly_retracted).
        """
        n_gpus = self.n_gpus
        n_layers = strategy.n_moe_layers

        # ── GPU-level load scalars (host CPU broadcasts mean_total) ──────────
        total_tokens_all_layers = sum(layer_total_tokens)
        mean_total = total_tokens_all_layers / n_gpus if n_gpus else 0.0

        # Raw per-GPU total load from this step's routing observations
        gpu_raw_load = [0] * n_gpus
        for l in range(n_layers):
            for gpu_tok in expert_gpu_tok[l].values():
                for gid, cnt in gpu_tok.items():
                    gpu_raw_load[gid] += cnt

        # Effective load = raw minus tokens redirected away by active sessions.
        # With exclusive routing, tokens for (l, e) go entirely to provider;
        # raw_expert_tok still shows them on the requester (pre-help routing).
        def _effective_load(active_sessions: List[HelpSession]) -> List[int]:
            redirected: Dict[int, Set[Tuple[int, int]]] = {}
            for s in active_sessions:
                redirected.setdefault(s.requester_gpu, set()).add(
                    (s.layer_idx, s.expert_id)
                )
            eff = list(gpu_raw_load)
            for l in range(n_layers):
                for eid, gpu_tok in expert_gpu_tok[l].items():
                    for gid, cnt in gpu_tok.items():
                        if (l, eid) in redirected.get(gid, set()):
                            eff[gid] -= cnt
            return eff

        # ── 1. Retraction: GPU A effective load < alpha_retract * mean ───────
        # Entire GPU's sessions retract together — GPU A no longer needs relief.
        gpu_eff = _effective_load(self.active)
        ret_thr = self.alpha_retract * mean_total

        retracted: List[HelpSession] = []
        still_active: List[HelpSession] = []
        for sess in self.active:
            if gpu_eff[sess.requester_gpu] < ret_thr:
                retracted.append(sess)
                self._release_pool_slot(sess.layer_idx, sess.provider_gpu)
            else:
                still_active.append(sess)
        self.active = still_active

        # ── 2. Expire stale pending (TTL) then activate elapsed ones ─────────
        newly_activated: List[HelpSession] = []
        still_pending: List[HelpSession] = []
        for sess in self.pending:
            age = current_time_ms - sess.requested_at_ms
            if age > self.request_ttl_ms:
                self._release_pool_slot(sess.layer_idx, sess.provider_gpu)
            elif current_time_ms >= sess.grant_time_ms:
                sess.active = True
                self.active.append(sess)
                newly_activated.append(sess)
            else:
                still_pending.append(sess)
        self.pending = still_pending

        # ── 3. Post new help requests ─────────────────────────────────────────
        # Recompute effective load after retraction + activation changes
        gpu_eff = _effective_load(self.active)
        req_thr = self.alpha_request * mean_total

        # Volunteer GPUs: effective load <= mean (underloaded, has HBM headroom)
        volunteer_gpus = [g for g in range(n_gpus) if gpu_eff[g] <= mean_total]

        pending_keys: Set[Tuple[int, int, int]] = {
            (s.layer_idx, s.expert_id, s.requester_gpu) for s in self.pending
        }
        active_keys: Set[Tuple[int, int, int]] = {
            (s.layer_idx, s.expert_id, s.requester_gpu) for s in self.active
        }

        # For each overloaded GPU, post help for its LEAST-BUSY unhelped expert.
        # Least-busy = fewest tokens this step → lowest probability of triggering
        # next batch → minimises burden on the receiving GPU.
        for gpu_id in range(n_gpus):
            if gpu_eff[gpu_id] <= req_thr:
                continue

            # Collect all (layer, expert) pairs this GPU served, not yet helped
            candidates: List[Tuple[int, int, int]] = []  # (tok_count, layer, expert)
            for l in range(n_layers):
                for eid, gpu_tok in expert_gpu_tok[l].items():
                    cnt = gpu_tok.get(gpu_id, 0)
                    if cnt == 0:
                        continue
                    if (l, eid, gpu_id) in pending_keys or (l, eid, gpu_id) in active_keys:
                        continue
                    candidates.append((cnt, l, eid))

            if not candidates:
                continue
            candidates.sort()  # ascending: least-busy first

            # Post one help request per overloaded GPU per step
            for cnt, layer_idx, expert_id in candidates:
                for prov in volunteer_gpus:
                    if prov == gpu_id:
                        continue
                    if not self._has_pool_slot(layer_idx, prov):
                        continue
                    already = any(
                        s.layer_idx == layer_idx
                        and s.expert_id == expert_id
                        and s.provider_gpu == prov
                        for s in self.pending + self.active
                    )
                    if already:
                        continue
                    sess = HelpSession(
                        layer_idx=layer_idx,
                        expert_id=expert_id,
                        requester_gpu=gpu_id,
                        provider_gpu=prov,
                        requested_at_ms=current_time_ms,
                        grant_time_ms=current_time_ms + self.help_delay_ms,
                    )
                    self.pending.append(sess)
                    self._reserve_pool_slot(layer_idx, prov)
                    pending_keys.add((layer_idx, expert_id, gpu_id))
                    break
                else:
                    continue
                break  # one request per overloaded GPU per step

        return newly_activated, retracted

    def exclusive_routing(self) -> Dict[Tuple[int, int], List[int]]:
        """
        Routing map for active help sessions.
        Keys: (layer_idx, expert_id) being helped.
        Values: [provider_gpu] — ONLY valid destination; original GPU is hidden.
        """
        result: Dict[Tuple[int, int], List[int]] = {}
        for sess in self.active:
            key = (sess.layer_idx, sess.expert_id)
            result.setdefault(key, []).append(sess.provider_gpu)
        return result


# ---------------------------------------------------------------------------
# Output types
# ---------------------------------------------------------------------------

@dataclass
class TapidSimEvent:
    timestamp_ms: float
    duration_ms: float
    batch_id: int
    phase: str
    decode_step: Optional[int]
    alive_prompts: int
    strategy_version: int
    active_topic: Optional[str]

    # Raw (EPLB assignment, no tapid help yet applied)
    raw_imbalance_ratio: float
    raw_gap_from_perfect: float
    raw_step_time_us: float
    raw_total_wait_us: float

    # With tapid help (provider GPUs added to routing for active sessions)
    tapid_imbalance_ratio: float
    tapid_gap_from_perfect: float
    tapid_step_time_us: float
    tapid_total_wait_us: float

    # Help system state at end of this step
    n_active_sessions: int
    n_pending_sessions: int
    pool_used: List[int]            # per-GPU slots in use


@dataclass
class TapidRun:
    config: Dict[str, Any]
    tapid_config: Dict[str, Any]
    scenario_desc: str
    events: List[TapidSimEvent] = field(default_factory=list)

    total_batches: int = 0
    total_time_ms: float = 0.0
    mean_raw_gap: float = 0.0
    mean_tapid_gap: float = 0.0
    max_raw_gap: float = 0.0
    max_tapid_gap: float = 0.0

    def compute_stats(self) -> None:
        if not self.events:
            return
        raw = [e.raw_gap_from_perfect for e in self.events]
        tap = [e.tapid_gap_from_perfect for e in self.events]
        self.mean_raw_gap = sum(raw) / len(raw)
        self.mean_tapid_gap = sum(tap) / len(tap)
        self.max_raw_gap = max(raw)
        self.max_tapid_gap = max(tap)

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        data = {
            "config": self.config,
            "tapid_config": self.tapid_config,
            "scenario": self.scenario_desc,
            "total_batches": self.total_batches,
            "total_time_ms": self.total_time_ms,
            "mean_raw_gap": self.mean_raw_gap,
            "mean_tapid_gap": self.mean_tapid_gap,
            "max_raw_gap": self.max_raw_gap,
            "max_tapid_gap": self.max_tapid_gap,
            "events": [asdict(e) for e in self.events],
        }
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        os.replace(tmp, path)
        logger.info("Saved TAPID run → %s  (%d events)", path, len(self.events))


# ---------------------------------------------------------------------------
# TapidSimulator
# ---------------------------------------------------------------------------

class TapidSimulator:
    """
    Runs the TAPID help-mechanism simulation.

    The EP assignment is fixed at startup (no periodic rebalancing).  Each
    compute step produces both a raw LoadResult (EPLB assignment only) and a
    tapid-helped LoadResult (active provider GPUs added to routing candidates).
    """

    def __init__(
        self,
        cfg: SimConfig,
        tapid_cfg: TapidConfig,
        scenario: BaseScenario,
        sampled_records: Optional[List[Dict[str, Any]]] = None,
    ):
        self.cfg = cfg
        self.tapid_cfg = tapid_cfg
        self.scenario = scenario

        self.strategy = self._init_primary_only_strategy(sampled_records)
        self._dynamic_pool_cap = self._dynamic_pool_capacity(self.strategy)
        if tapid_cfg.pool_capacity is not None:
            self._dynamic_pool_cap = [tapid_cfg.pool_capacity] * cfg.total_gpus

        self.help_mgr = HelpManager(
            n_gpus=cfg.total_gpus,
            pool_capacity=self._dynamic_pool_cap,
            help_delay_ms=tapid_cfg.help_delay_ms,
            alpha_request=tapid_cfg.alpha_request,
            alpha_retract=tapid_cfg.alpha_retract,
            request_ttl_ms=tapid_cfg.request_ttl_ms,
        )

    def _init_primary_only_strategy(
        self,
        sampled_records: Optional[List[Dict[str, Any]]],
    ) -> EPLBStrategy:
        """Initial TAPID placement: one primary GPU per expert, no fixed replicas."""
        cfg = self.cfg
        total_gpus = cfg.total_gpus

        if cfg.initial_strategy == "sampled_average" and sampled_records:
            mgr = EPLBManager(
                n_experts=cfg.n_experts,
                n_gpus=cfg.n_gpus,
                n_moe_layers=cfg.n_moe_layers,
                eplb_interval=10 ** 9,
                redundancy_gpus=cfg.redundancy_gpus,
            )
            freq = mgr._zero_freq()
            for record in sampled_records:
                mgr._accumulate_record(record, freq)
            base_assignment = [
                _greedy_assign(freq[layer_idx], total_gpus)[0]
                for layer_idx in range(cfg.n_moe_layers)
            ]
        else:
            if cfg.initial_strategy == "sampled_average":
                logger.warning(
                    "initial_strategy='sampled_average' but no sampled_records — "
                    "falling back to uniform primary-only placement."
                )
            base_assignment = [
                [expert_id % total_gpus for expert_id in range(cfg.n_experts)]
                for _ in range(cfg.n_moe_layers)
            ]

        expert_to_gpus = [[[gpu_id] for gpu_id in layer] for layer in base_assignment]
        gpu_to_experts = [[[] for _ in range(total_gpus)] for _ in range(cfg.n_moe_layers)]
        for layer_idx, layer in enumerate(base_assignment):
            for expert_id, gpu_id in enumerate(layer):
                gpu_to_experts[layer_idx][gpu_id].append(expert_id)

        return EPLBStrategy(
            expert_to_gpus=expert_to_gpus,
            gpu_to_experts=gpu_to_experts,
            n_moe_layers=cfg.n_moe_layers,
            n_experts=cfg.n_experts,
            n_gpus=cfg.n_gpus,
            redundancy_gpus=cfg.redundancy_gpus,
            version=0,
            batch_origin=0,
        )

    def _dynamic_pool_capacity(self, strategy: EPLBStrategy) -> List[int]:
        slots_per_gpu = self.cfg.n_experts // self.cfg.n_gpus if self.cfg.n_gpus else 0
        total_slots_per_gpu = slots_per_gpu * (self.cfg.n_moe_layers + 1)
        primary_counts = [
            sum(
                len(strategy.gpu_to_experts[layer_idx][gpu_id])
                for layer_idx in range(strategy.n_moe_layers)
            )
            for gpu_id in range(strategy.total_gpus)
        ]
        return [
            max(0, total_slots_per_gpu - primary_counts[gpu_id])
            for gpu_id in range(strategy.total_gpus)
        ]

    @staticmethod
    def _spread_slots(total_slots: int, n_gpus: int) -> List[int]:
        base = total_slots // n_gpus if n_gpus else 0
        extra = total_slots % n_gpus if n_gpus else 0
        return [base + (1 if gpu_id < extra else 0) for gpu_id in range(n_gpus)]

    # ------------------------------------------------------------------ #

    def run(self, n_batches: int, log_every: int = 500) -> TapidRun:
        cfg = self.cfg
        tcfg = self.tapid_cfg
        strategy = self.strategy

        run = TapidRun(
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
                "initial_strategy": cfg.initial_strategy,
                "tapid_primary_only": True,
                "n_batches": n_batches,
            },
            tapid_config={
                "help_delay_ms": tcfg.help_delay_ms,
                "alpha_request": tcfg.alpha_request,
                "alpha_retract": tcfg.alpha_retract,
                "request_ttl_ms": tcfg.request_ttl_ms,
                "pool_capacity": self._dynamic_pool_cap,
                "pool_capacity_total": sum(self._dynamic_pool_cap),
            },
            scenario_desc=repr(self.scenario),
        )

        current_time_ms: float = 0.0
        batch_gen = islice(self.scenario.batches(cfg.batch_size), n_batches)

        for batch_idx, batch in enumerate(batch_gen):
            active_topic: Optional[str] = None
            if batch:
                active_topic = batch[0].get("_batch_mix") or batch[0].get("_active_topic")

            # Prefill
            self._process_step(
                run, batch, "prefill", None,
                batch_idx, current_time_ms, active_topic,
            )
            current_time_ms += run.events[-1].duration_ms

            # Decode steps
            max_decode = max((p.get("n_decoding", 0) for p in batch), default=0)
            for step in range(max_decode):
                alive = [p for p in batch if p.get("n_decoding", 0) > step]
                if not alive:
                    break
                self._process_step(
                    run, alive, "decode", step,
                    batch_idx, current_time_ms, active_topic,
                )
                current_time_ms += run.events[-1].duration_ms

            if (batch_idx + 1) % log_every == 0:
                last = run.events[-1]
                logger.info(
                    "Batch %5d/%d  t=%.1f ms  raw_gap=%.3f  tapid_gap=%.3f"
                    "  active=%d  pending=%d  topic=%s",
                    batch_idx + 1, n_batches, current_time_ms,
                    last.raw_gap_from_perfect, last.tapid_gap_from_perfect,
                    last.n_active_sessions, last.n_pending_sessions,
                    active_topic or "—",
                )

        run.total_batches = n_batches
        run.total_time_ms = current_time_ms
        run.compute_stats()
        logger.info(
            "TAPID done: %d batches  %.1f ms  "
            "mean_raw_gap=%.4f  mean_tapid_gap=%.4f",
            run.total_batches, run.total_time_ms,
            run.mean_raw_gap, run.mean_tapid_gap,
        )
        return run

    def _process_step(
        self,
        run: TapidRun,
        prompts: List[Dict[str, Any]],
        phase: str,
        decode_step: Optional[int],
        batch_id: int,
        current_time_ms: float,
        active_topic: Optional[str],
    ) -> None:
        cfg = self.cfg
        strategy = self.strategy
        help_mgr = self.help_mgr

        # Raw load: EPLB routing only, no tapid help
        raw_load, raw_expert_tok = _compute_loads_tapid(
            prompts, phase, strategy, decode_step,
            cfg.t_load_us, cfg.t_token_us,
        )

        # Update help sessions from this step's observed load
        layer_total_tokens = [sum(lr.gpu_token_counts) for lr in raw_load.layer_results]
        help_mgr.step(current_time_ms, raw_expert_tok, strategy, layer_total_tokens)

        # Tapid-helped load: active sessions exclusively redirect helped experts
        extra = help_mgr.exclusive_routing()
        if extra:
            tapid_load, _ = _compute_loads_tapid(
                prompts, phase, strategy, decode_step,
                cfg.t_load_us, cfg.t_token_us,
                extra_candidates=extra,
            )
        else:
            tapid_load = raw_load

        raw_ms = raw_load.step_time_us / 1000.0
        run.events.append(TapidSimEvent(
            timestamp_ms=current_time_ms,
            duration_ms=raw_ms,
            batch_id=batch_id,
            phase=phase,
            decode_step=decode_step,
            alive_prompts=len(prompts),
            strategy_version=strategy.version,
            active_topic=active_topic,
            raw_imbalance_ratio=raw_load.imbalance_ratio,
            raw_gap_from_perfect=raw_load.gap_from_perfect,
            raw_step_time_us=raw_load.step_time_us,
            raw_total_wait_us=_total_wait_us(raw_load),
            tapid_imbalance_ratio=tapid_load.imbalance_ratio,
            tapid_gap_from_perfect=tapid_load.gap_from_perfect,
            tapid_step_time_us=tapid_load.step_time_us,
            tapid_total_wait_us=_total_wait_us(tapid_load),
            n_active_sessions=len(help_mgr.active),
            n_pending_sessions=len(help_mgr.pending),
            pool_used=help_mgr.pool_used_summary(),
        ))
