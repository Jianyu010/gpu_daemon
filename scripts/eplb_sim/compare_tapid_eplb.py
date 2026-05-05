"""
compare_tapid_eplb.py — EPLB vs TAPID comparison simulation.

Schedule: coding(150) → gossip(150) → math(150) → relationship(50)
n_batches=500, batch_size=16, eplb_interval=400

Both simulators initialised from global-average sampled routing.
EPLB rebalances once at batch 400 (averages coding+gossip+math window).
TAPID runs with fixed EP assignment + reactive help pool (7 ms latency).

Output
------
results/compare_eplb.json
results/compare_tapid.json
results/compare_plot.png
"""
from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(name)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("compare")

# Make local imports work when run from repo root or this directory
_here = Path(__file__).parent
if str(_here) not in sys.path:
    sys.path.insert(0, str(_here))

from config import SimConfig
from data_loader import infer_sample_shape, load_sampled_results
from scenarios import PhaseScheduleScenario
from simulator import Simulator
from tapid_sim import TapidConfig, TapidSimulator

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

SAMPLED_DIR = _here / "sampled"
RESULTS_DIR = _here / "results"

N_BATCHES = 500
BATCH_SIZE = 16
EPLB_INTERVAL = 400
N_GPUS = 8
REDUNDANCY_GPUS = 1

# Topic schedule: (topic, n_batches)
SCHEDULE = [
    ("coding",       150),
    ("gossip",       150),
    ("math",         150),
    ("relationship",  50),
]

TOPIC_CHANGE_BATCHES = [150, 300, 450]  # for plot annotations
EPLB_REBALANCE_BATCH = 400

TAPID_CFG = TapidConfig(
    help_delay_ms=7.0,
    alpha_request=1.5,
    alpha_retract=0.8,
    request_ttl_ms=50.0,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_data() -> Dict[str, List[Dict[str, Any]]]:
    logger.info("Loading sampled data from %s", SAMPLED_DIR)
    data = load_sampled_results(str(SAMPLED_DIR))
    required = {topic for topic, _ in SCHEDULE}
    missing = required - set(data.keys())
    if missing:
        raise ValueError(f"Missing topics in sampled data: {missing}. Available: {list(data.keys())}")
    logger.info("Topics loaded: %s", list(data.keys()))
    return data


def build_sim_config(all_records: List[Dict[str, Any]]) -> SimConfig:
    n_experts, n_moe_layers, top_k = infer_sample_shape(all_records)
    logger.info("Inferred: n_experts=%d  n_moe_layers=%d  top_k=%d", n_experts, n_moe_layers, top_k)
    return SimConfig(
        n_experts=n_experts,
        n_moe_layers=n_moe_layers,
        top_k=top_k,
        n_gpus=N_GPUS,
        redundancy_gpus=REDUNDANCY_GPUS,
        batch_size=BATCH_SIZE,
        eplb_interval=EPLB_INTERVAL,
        initial_strategy="sampled_average",
    )


def make_scenario(data: Dict[str, List[Dict[str, Any]]]) -> PhaseScheduleScenario:
    subset = {topic: data[topic] for topic, _ in SCHEDULE}
    return PhaseScheduleScenario(topic_records=subset, schedule=SCHEDULE, seed=42)


# ---------------------------------------------------------------------------
# Run simulations
# ---------------------------------------------------------------------------

def run_eplb(cfg: SimConfig, scenario: PhaseScheduleScenario,
             global_records: List[Dict[str, Any]]) -> str:
    logger.info("=== Running EPLB simulation ===")
    sim = Simulator(cfg, scenario, sampled_records=global_records)
    result = sim.run(n_batches=N_BATCHES, log_every=100)
    out = str(RESULTS_DIR / "compare_eplb.json")
    result.save(out)
    logger.info("EPLB  mean_gap=%.4f  max_gap=%.4f", result.mean_gap_from_perfect, result.max_imbalance - 1.0)
    return out


def run_tapid(cfg: SimConfig, scenario: PhaseScheduleScenario,
              global_records: List[Dict[str, Any]]) -> str:
    logger.info("=== Running TAPID simulation ===")
    sim = TapidSimulator(cfg, TAPID_CFG, scenario, sampled_records=global_records)
    result = sim.run(n_batches=N_BATCHES, log_every=100)
    out = str(RESULTS_DIR / "compare_tapid.json")
    result.save(out)
    logger.info("TAPID mean_raw_gap=%.4f  mean_tapid_gap=%.4f", result.mean_raw_gap, result.mean_tapid_gap)
    return out


# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------

def _prefill_gap(events: List[Dict[str, Any]], gap_key: str, n_batches: int) -> List[float]:
    """One value per batch: the prefill step gap (first event, no within-batch help yet)."""
    seen: Dict[int, float] = {}
    for e in events:
        bid = e["batch_id"]
        if bid not in seen and e["phase"] == "prefill":
            seen[bid] = e[gap_key]
    return [seen.get(b, float("nan")) for b in range(n_batches)]


def _rolling(vals: List[float], w: int = 10) -> List[float]:
    out = []
    for i in range(len(vals)):
        window = [v for v in vals[max(0, i - w + 1):i + 1] if v == v]  # skip nan
        out.append(sum(window) / len(window) if window else float("nan"))
    return out


def plot_comparison(eplb_path: str, tapid_path: str) -> str:
    try:
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches
        import json
    except ImportError:
        logger.warning("matplotlib not installed — skipping plot")
        return ""

    with open(eplb_path) as f:
        eplb_run = json.load(f)
    with open(tapid_path) as f:
        tapid_run = json.load(f)

    n = N_BATCHES
    w = 10  # rolling window

    # Use prefill-step gap per batch: captures state at batch entry before within-batch help
    eplb_gaps      = _rolling(_prefill_gap(eplb_run["events"],  "gap_from_perfect",      n), w)
    tapid_raw_gaps = _rolling(_prefill_gap(tapid_run["events"], "raw_gap_from_perfect",  n), w)
    tapid_help_gaps= _rolling(_prefill_gap(tapid_run["events"], "tapid_gap_from_perfect",n), w)

    batches = list(range(n))

    fig, ax = plt.subplots(figsize=(14, 5))

    ax.plot(batches, eplb_gaps, color="#e05a2b", linewidth=1.5, label="EPLB (periodic rebalance)")
    ax.plot(batches, tapid_raw_gaps, color="#a0a0a0", linewidth=1.0,
            linestyle="--", label="TAPID baseline (no help)")
    ax.plot(batches, tapid_help_gaps, color="#2b7de0", linewidth=1.5, label="TAPID (with help)")

    # Clip y-axis to 95th-percentile range so topic-change spikes don't crush the view.
    # Spikes go off-screen (clip_on=True by default); annotate with arrows if clipped.
    all_vals = sorted(v for v in eplb_gaps + tapid_raw_gaps + tapid_help_gaps if v == v)
    n_vals = len(all_vals)
    y_min = all_vals[int(n_vals * 0.02)] if n_vals else 0.0
    y_max = all_vals[int(n_vals * 0.95)] if n_vals else 1.0
    y_pad = (y_max - y_min) * 0.12 or 0.005
    ax.set_ylim(y_min - y_pad, y_max + y_pad)

    # Topic change annotations (positioned after ylim is set)
    y_top = y_max + y_pad * 0.4
    y_reb = y_min + (y_max - y_min) * 0.55
    labels = ["→gossip", "→math", "→relationship"]
    for x, lbl in zip(TOPIC_CHANGE_BATCHES, labels):
        ax.axvline(x, color="#555555", linewidth=1.0, linestyle=":", alpha=0.7)
        ax.text(x + 1, y_top, lbl, fontsize=7, color="#555555", va="top")

    # EPLB rebalance annotation
    ax.axvline(EPLB_REBALANCE_BATCH, color="#e05a2b", linewidth=1.2, linestyle="-.", alpha=0.8)
    ax.text(EPLB_REBALANCE_BATCH + 1, y_reb, "EPLB\nrebalance", fontsize=7,
            color="#e05a2b", va="top")

    # Topic phase background shading
    phase_colors = ["#f0f8e8", "#e8f0f8", "#f8f0e8", "#f0e8f8"]
    phase_labels = ["coding", "gossip", "math", "relationship"]
    boundaries = [0] + TOPIC_CHANGE_BATCHES + [N_BATCHES]
    for i, (x0, x1) in enumerate(zip(boundaries, boundaries[1:])):
        ax.axvspan(x0, x1, alpha=0.25, color=phase_colors[i])
        ax.text((x0 + x1) / 2, 0.02, phase_labels[i], fontsize=8, ha="center",
                color="#666666", transform=ax.get_xaxis_transform())

    ax.set_xlabel("Batch index")
    ax.set_ylabel("Gap from perfect (imbalance − 1)")
    ax.set_title(f"EPLB vs TAPID  |  batch_size={BATCH_SIZE}  eplb_interval={EPLB_INTERVAL}  "
                 f"(rolling w={w})")
    ax.legend(loc="upper right", fontsize=9)
    ax.set_xlim(0, n)
    ax.grid(True, alpha=0.3)

    out = str(RESULTS_DIR / "compare_plot.png")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    logger.info("Plot saved → %s", out)
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)

    data = load_data()
    global_records: List[Dict[str, Any]] = []
    for records in data.values():
        global_records.extend(records)

    cfg = build_sim_config(global_records)

    # EPLB run
    eplb_scenario = make_scenario(data)
    eplb_path = run_eplb(cfg, eplb_scenario, global_records)

    # TAPID run (fresh scenario iterator — same seed so same random draws)
    tapid_scenario = make_scenario(data)
    tapid_path = run_tapid(cfg, tapid_scenario, global_records)

    # Plot
    plot_comparison(eplb_path, tapid_path)

    logger.info("Done.  Results in %s", RESULTS_DIR)


if __name__ == "__main__":
    main()
