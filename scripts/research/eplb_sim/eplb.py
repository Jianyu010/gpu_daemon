"""Expert Parallel Load Balancing strategy with redundant expert replicas."""

from __future__ import annotations

import heapq
import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


@dataclass
class EPLBStrategy:
    expert_to_gpus: List[List[List[int]]]
    gpu_to_experts: List[List[List[int]]]
    n_moe_layers: int
    n_experts: int
    n_gpus: int
    redundancy_gpus: int = 0
    version: int = 0
    batch_origin: int = 0

    @property
    def total_gpus(self) -> int:
        return self.n_gpus + self.redundancy_gpus

    @classmethod
    def uniform(cls, n_experts: int, n_gpus: int, n_moe_layers: int, redundancy_gpus: int = 0,
                version: int = 0, batch_origin: int = 0) -> "EPLBStrategy":
        total_gpus = n_gpus + redundancy_gpus
        base = [[e % total_gpus for e in range(n_experts)] for _ in range(n_moe_layers)]
        return cls.from_base_assignment(base, [[0] * n_experts for _ in range(n_moe_layers)],
                                        n_gpus, redundancy_gpus, version, batch_origin)

    @classmethod
    def from_frequencies(cls, expert_freq: List[List[int]], n_experts: int, n_gpus: int,
                         n_moe_layers: int, redundancy_gpus: int = 0,
                         version: int = 0, batch_origin: int = 0) -> "EPLBStrategy":
        total_gpus = n_gpus + redundancy_gpus
        base_assignment = []
        for layer_idx in range(n_moe_layers):
            freq = expert_freq[layer_idx] if layer_idx < len(expert_freq) else [0] * n_experts
            freq = (list(freq) + [0] * n_experts)[:n_experts]
            layer_e2g, _ = _greedy_assign(freq, total_gpus)
            base_assignment.append(layer_e2g)
        return cls.from_base_assignment(base_assignment, expert_freq, n_gpus, redundancy_gpus,
                                        version, batch_origin)

    @classmethod
    def from_base_assignment(cls, base_assignment: List[List[int]], expert_freq: List[List[int]],
                             n_gpus: int, redundancy_gpus: int, version: int = 0,
                             batch_origin: int = 0) -> "EPLBStrategy":
        n_moe_layers = len(base_assignment)
        n_experts = len(base_assignment[0]) if base_assignment else 0
        total_gpus = n_gpus + redundancy_gpus
        slots_per_gpu = n_experts // n_gpus if n_gpus else 0
        expert_to_gpus = [[[gpu] for gpu in layer] for layer in base_assignment]
        gpu_to_experts = [[[] for _ in range(total_gpus)] for _ in range(n_moe_layers)]

        for layer_idx, layer in enumerate(base_assignment):
            for expert_id, gpu_id in enumerate(layer):
                gpu_to_experts[layer_idx][gpu_id].append(expert_id)

        for layer_idx in range(n_moe_layers):
            freq = expert_freq[layer_idx] if layer_idx < len(expert_freq) else [0] * n_experts
            ranked = sorted(range(n_experts), key=lambda eid: (-freq[eid], eid))
            for gpu_id in range(total_gpus):
                slots = slots_per_gpu - len(gpu_to_experts[layer_idx][gpu_id])
                cursor = 0
                while slots > 0 and cursor < len(ranked):
                    expert_id = ranked[cursor]
                    cursor += 1
                    if gpu_id in expert_to_gpus[layer_idx][expert_id]:
                        continue
                    expert_to_gpus[layer_idx][expert_id].append(gpu_id)
                    gpu_to_experts[layer_idx][gpu_id].append(expert_id)
                    slots -= 1

        # Every expert must be on at least one GPU — base assignment guarantees this.
        assert all(
            len(expert_to_gpus[li][e]) >= 1
            for li in range(n_moe_layers)
            for e in range(n_experts)
        ), "BUG: expert evicted from all GPUs"

        return cls(expert_to_gpus, gpu_to_experts, n_moe_layers, n_experts, n_gpus,
                   redundancy_gpus, version, batch_origin)

    def gpus_for_expert(self, layer: int, expert: int) -> List[int]:
        return self.expert_to_gpus[layer][expert]


def _greedy_assign(freq: List[int], n_gpus: int) -> Tuple[List[int], List[List[int]]]:
    n_experts = len(freq)
    max_per_gpu = (n_experts + n_gpus - 1) // n_gpus  # ceil — hard cap per GPU
    sorted_experts = sorted(range(n_experts), key=lambda e: (-freq[e], e))
    heap: List[Tuple[int, int]] = [(0, g) for g in range(n_gpus)]
    heapq.heapify(heap)
    gpu_counts = [0] * n_gpus
    expert_to_gpu = [0] * n_experts
    gpu_to_experts: List[List[int]] = [[] for _ in range(n_gpus)]
    for expert_id in sorted_experts:
        skipped: List[Tuple[int, int]] = []
        while True:
            load, gpu_id = heapq.heappop(heap)
            if gpu_counts[gpu_id] < max_per_gpu:
                break
            skipped.append((load, gpu_id))
        for item in skipped:
            heapq.heappush(heap, item)
        expert_to_gpu[expert_id] = gpu_id
        gpu_to_experts[gpu_id].append(expert_id)
        gpu_counts[gpu_id] += 1
        heapq.heappush(heap, (load + freq[expert_id], gpu_id))
    return expert_to_gpu, gpu_to_experts


@dataclass
class LayerLoadResult:
    """Per-MoE-layer load breakdown across GPUs."""
    layer_idx: int
    gpu_token_counts: List[int]    # tokens routed to each GPU for this layer
    gpu_active_experts: List[int]  # distinct activated experts per GPU
    gpu_time_us: List[float]       # t_load * n_active + t_token * n_tokens per GPU
    layer_time_us: float           # max(gpu_time_us) — straggler determines sync point
    straggler_gpu: int             # index of the slowest GPU
    wait_us: List[float]           # per-GPU idle wait = layer_time_us - gpu_time_us


@dataclass
class LoadResult:
    # Aggregate stats (summed across all MoE layers)
    gpu_loads_abs: List[int]
    gpu_loads_norm: List[float]
    imbalance_ratio: float
    perfect_load_per_gpu: float
    gap_from_perfect: float
    # Per-layer breakdown
    layer_results: List[LayerLoadResult]
    step_time_us: float            # sum(layer_time_us) = total compute time for this step


def compute_loads(
    prompts: List[Dict[str, Any]],
    phase: str,
    strategy: EPLBStrategy,
    decode_step: Optional[int] = None,
    t_load_us: float = 9.0,
    t_token_us: float = 0.05,
) -> LoadResult:
    n_layers = strategy.n_moe_layers
    n_gpus = strategy.total_gpus

    # Per-layer, per-GPU accumulators
    layer_gpu_tokens: List[List[int]] = [[0] * n_gpus for _ in range(n_layers)]
    layer_gpu_experts: List[List[set]] = [[set() for _ in range(n_gpus)] for _ in range(n_layers)]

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
                    candidates = strategy.gpus_for_expert(layer_idx, expert_id)
                    # Route to least-loaded GPU replica for this layer
                    gpu_id = min(candidates, key=lambda g: (tok_counts[g], g))
                    tok_counts[gpu_id] += 1
                    layer_gpu_experts[layer_idx][gpu_id].add(expert_id)

    # Build per-layer results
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
        return LoadResult(gpu_loads_abs, norm, 1.0, 0.0, 0.0, layer_results, step_time_us)
    perfect = total / n_gpus
    imbalance = max(gpu_loads_abs) / perfect
    norm = [c / total for c in gpu_loads_abs]
    return LoadResult(gpu_loads_abs, norm, imbalance, perfect, imbalance - 1.0, layer_results, step_time_us)


class EPLBManager:
    def __init__(self, n_experts: int, n_gpus: int, n_moe_layers: int,
                 eplb_interval: int, redundancy_gpus: int = 0):
        self.n_experts = n_experts
        self.n_gpus = n_gpus
        self.n_moe_layers = n_moe_layers
        self.eplb_interval = eplb_interval
        self.redundancy_gpus = redundancy_gpus
        self.strategy: Optional[EPLBStrategy] = None
        self._version = 0
        self._window_freq = self._zero_freq()
        self._window_batches = 0
        self.strategy_history: List[Tuple[int, EPLBStrategy]] = []

    def init_from_sampled(self, sampled_records: List[Dict[str, Any]]) -> EPLBStrategy:
        freq = self._zero_freq()
        for record in sampled_records:
            self._accumulate_record(record, freq)
        self.strategy = EPLBStrategy.from_frequencies(
            freq, self.n_experts, self.n_gpus, self.n_moe_layers,
            self.redundancy_gpus, version=0, batch_origin=0)
        self.strategy_history.append((0, self.strategy))
        return self.strategy

    def init_uniform(self) -> EPLBStrategy:
        self.strategy = EPLBStrategy.uniform(
            self.n_experts, self.n_gpus, self.n_moe_layers,
            self.redundancy_gpus, version=0, batch_origin=0)
        self.strategy_history.append((0, self.strategy))
        return self.strategy

    def observe_batch(self, batch: List[Dict[str, Any]], batch_idx: int) -> Optional[EPLBStrategy]:
        for record in batch:
            self._accumulate_record(record, self._window_freq)
        self._window_batches += 1
        if self._window_batches >= self.eplb_interval:
            return self._rebalance(batch_idx)
        return None

    def _rebalance(self, batch_idx: int) -> EPLBStrategy:
        self._version += 1
        self.strategy = EPLBStrategy.from_frequencies(
            self._window_freq, self.n_experts, self.n_gpus, self.n_moe_layers,
            self.redundancy_gpus, version=self._version, batch_origin=batch_idx)
        self.strategy_history.append((batch_idx, self.strategy))
        self._window_freq = self._zero_freq()
        self._window_batches = 0
        return self.strategy

    def _accumulate_record(self, record: Dict[str, Any], freq: List[List[int]]) -> None:
        for layer_idx, expert_ids in enumerate(record.get("prefill_result", [])):
            if layer_idx >= self.n_moe_layers:
                break
            for eid in _flatten_ints(expert_ids):
                if 0 <= eid < self.n_experts:
                    freq[layer_idx][eid] += 1
        for step_decisions in record.get("decode_result", []):
            for layer_idx, expert_ids in enumerate(step_decisions):
                if layer_idx >= self.n_moe_layers:
                    break
                for eid in _flatten_ints(expert_ids):
                    if 0 <= eid < self.n_experts:
                        freq[layer_idx][eid] += 1

    def _zero_freq(self) -> List[List[int]]:
        return [[0] * self.n_experts for _ in range(self.n_moe_layers)]


def _flatten_ints(obj: Any) -> List[int]:
    if isinstance(obj, int):
        return [obj]
    if isinstance(obj, list):
        out: List[int] = []
        for item in obj:
            out.extend(_flatten_ints(item))
        return out
    return []
