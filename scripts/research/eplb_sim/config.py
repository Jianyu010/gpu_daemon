"""
config.py — All tunable parameters in one place.
Modify this file to change model, GPU layout, timing, batch size, etc.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Optional


# ---------------------------------------------------------------------------
# Sampler config
# ---------------------------------------------------------------------------

@dataclass
class SamplerConfig:
    """Configuration for the inference data sampler (Stage 1)."""

    # ── Model ────────────────────────────────────────────────────────────────
    model_name: str = "/home/models/DeepSeek-V2-Lite/"
    device: str = "cuda"           # "cuda" | "cpu" | "mps"
    load_in_8bit: bool = False     # bitsandbytes 8-bit quant
    load_in_4bit: bool = False     # bitsandbytes 4-bit quant
    trust_remote_code: bool = True  # required for DeepSeek V2 Lite custom code

    # ── Routing ──────────────────────────────────────────────────────────────
    n_experts: Optional[int] = None  # inferred from model config/module tree
    top_k: Optional[int] = None      # inferred from model config/router module

    # Absolute transformer-layer indices that contain MoE routing.
    # DeepSeek V2 Lite: 27 layers total; layer 0 is dense (first_k_dense_replace=1),
    # layers 1–26 are MoE (64 routed experts, top_k=6).
    moe_layer_indices: List[int] = field(default_factory=lambda: list(range(1, 27)))

    # Dotted path from the model root to the gate module in each MoE layer.
    # Use {i} as a placeholder for the absolute layer index.
    # DeepSeek V2 Lite: "model.layers.{i}.mlp.gate"
    router_module_template: str = "model.layers.{i}.mlp.gate"

    # ── Generation ───────────────────────────────────────────────────────────
    max_new_tokens: int = 128      # cap on decode steps per prompt
    max_prompts: Optional[int] = None  # optional cap per topic for smoke/debug runs
    greedy_decode: bool = True     # use argmax (deterministic)

    # ── I/O ──────────────────────────────────────────────────────────────────
    data_dir: str = "scripts/research/eplb_sim/data"      # where prompt JSON files live
    output_dir: str = "scripts/research/eplb_sim/sampled" # where sampled results are written

    # ── Derived (read-only) ───────────────────────────────────────────────────
    @property
    def n_moe_layers(self) -> int:
        return len(self.moe_layer_indices)


# ---------------------------------------------------------------------------
# Simulation config
# ---------------------------------------------------------------------------

@dataclass
class SimConfig:
    """Configuration for the simulation engine (Stage 2)."""

    # ── Expert / model layout ────────────────────────────────────────────────
    n_experts: Optional[int] = None  # inferred from sampled data
    n_moe_layers: Optional[int] = None  # inferred from sampled data
    top_k: Optional[int] = None     # router TopK (informational)

    # ── EP / GPU layout ──────────────────────────────────────────────────────
    n_gpus: int = 8                # M: GPUs used for Expert Parallelism
    redundancy_gpus: int = 1       # R: extra cards used for replicated experts
    # Constraint: n_experts % n_gpus == 0  (checked in __post_init__)

    # ── Batch config ─────────────────────────────────────────────────────────
    batch_size: int = 10           # N: prompts per batch

    # ── Timing (microseconds, calibrated for DeepSeek V2 Lite on A100) ───────
    # T_gpu = n_active_experts × t_load_us + n_tokens × t_token_us
    # T_step = sum over MoE layers of max(T_gpu across GPUs)
    t_load_us: float = 9.0    # HBM weight load per activated expert (17.3 MB @ 2 TB/s)
    t_token_us: float = 0.05  # per-token GEMM compute per expert (~17.3 MFLOPs)

    # ── EPLB ─────────────────────────────────────────────────────────────────
    eplb_interval: int = 3000      # recompute strategy every N batches
    # Initial strategy source: "uniform" | "sampled_average"
    #   "uniform"         → round-robin expert → GPU assignment
    #   "sampled_average" → greedy bin-packing from aggregate sampled frequencies
    initial_strategy: str = "sampled_average"
    initial_strategy_topic: Optional[str] = None

    # ── I/O ──────────────────────────────────────────────────────────────────
    sampled_dir: str = "sampled"   # path to Stage-1 output
    output_dir: str = "results"    # where simulation results are written

    # ── Derived (read-only) ───────────────────────────────────────────────────
    @property
    def experts_per_gpu(self) -> int:
        if self.n_experts is None:
            raise ValueError("n_experts has not been inferred yet")
        return self.n_experts // self.n_gpus

    @property
    def total_gpus(self) -> int:
        return self.n_gpus + self.redundancy_gpus

    def __post_init__(self) -> None:
        if self.n_experts is not None and self.n_experts % self.n_gpus != 0:
            raise ValueError(
                f"n_experts ({self.n_experts}) must be divisible by "
                f"n_gpus ({self.n_gpus})"
            )
        if self.initial_strategy not in ("uniform", "sampled_average"):
            raise ValueError(
                f"initial_strategy must be 'uniform' or 'sampled_average', "
                f"got '{self.initial_strategy}'"
            )


# ---------------------------------------------------------------------------
# Scenario config
# ---------------------------------------------------------------------------

@dataclass
class StaticTopicConfig:
    """Scenario: a single topic is fed in repeatedly."""
    topic: str = "default"         # topic key in the sampled data

@dataclass
class DynamicTopicConfig:
    """Scenario: two or more topics alternate at a fixed cadence."""
    topics: List[str] = field(default_factory=lambda: ["topic_a", "topic_b"])
    # Swap topics every `swap_interval` batches (constant frequency)
    swap_interval: int = 500
