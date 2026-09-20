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
results/compare_imbalance_timeseries.csv
results/compare_imbalance_plot.png
results/compare_imbalance_plot.html
"""
from __future__ import annotations

import csv
import json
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
    alpha_request=1.03,
    alpha_retract=0.97,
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

def _batch_average(
    events: List[Dict[str, Any]],
    value_key: str,
    n_batches: int,
) -> List[float]:
    """One value per batch: average across prefill and all decode steps."""
    totals = [0.0] * n_batches
    counts = [0] * n_batches
    for e in events:
        bid = e["batch_id"]
        if 0 <= bid < n_batches:
            totals[bid] += float(e[value_key])
            counts[bid] += 1
    return [
        totals[i] / counts[i] if counts[i] else float("nan")
        for i in range(n_batches)
    ]


def _batch_prefill(
    events: List[Dict[str, Any]],
    value_key: str,
    n_batches: int,
) -> List[float]:
    """One value per batch: the prefill step, before decode-time TAPID help."""
    vals = [float("nan")] * n_batches
    for e in events:
        bid = e["batch_id"]
        if 0 <= bid < n_batches and e["phase"] == "prefill":
            vals[bid] = float(e[value_key])
    return vals


def _batch_decode_average(
    events: List[Dict[str, Any]],
    value_key: str,
    n_batches: int,
) -> List[float]:
    """One value per batch: average across decode steps only."""
    totals = [0.0] * n_batches
    counts = [0] * n_batches
    for e in events:
        bid = e["batch_id"]
        if 0 <= bid < n_batches and e["phase"] == "decode":
            totals[bid] += float(e[value_key])
            counts[bid] += 1
    return [
        totals[i] / counts[i] if counts[i] else float("nan")
        for i in range(n_batches)
    ]


def _eplb_decode_wait(events: List[Dict[str, Any]], n_batches: int) -> List[float]:
    totals = [0.0] * n_batches
    counts = [0] * n_batches
    for e in events:
        bid = e["batch_id"]
        if 0 <= bid < n_batches and e["phase"] == "decode":
            totals[bid] += sum(sum(layer_wait) for layer_wait in e["gpu_wait_us"])
            counts[bid] += 1
    return [
        totals[i] / counts[i] if counts[i] else float("nan")
        for i in range(n_batches)
    ]


def _eplb_prefill_wait(events: List[Dict[str, Any]], n_batches: int) -> List[float]:
    vals = [float("nan")] * n_batches
    for e in events:
        bid = e["batch_id"]
        if 0 <= bid < n_batches and e["phase"] == "prefill":
            vals[bid] = sum(sum(layer_wait) for layer_wait in e["gpu_wait_us"])
    return vals


def _rolling(vals: List[float], w: int = 10) -> List[float]:
    out = []
    for i in range(len(vals)):
        window = [v for v in vals[max(0, i - w + 1):i + 1] if v == v]  # skip nan
        out.append(sum(window) / len(window) if window else float("nan"))
    return out


def _topic_for_batch(batch_idx: int) -> str:
    cursor = 0
    for topic, n_batches in SCHEDULE:
        cursor += n_batches
        if batch_idx < cursor:
            return topic
    return SCHEDULE[-1][0]


def build_timeseries(eplb_path: str, tapid_path: str) -> List[Dict[str, Any]]:
    with open(eplb_path) as f:
        eplb_run = json.load(f)
    with open(tapid_path) as f:
        tapid_run = json.load(f)

    w = 10
    eplb = _batch_average(eplb_run["events"], "imbalance_ratio", N_BATCHES)
    tapid_raw = _batch_average(tapid_run["events"], "raw_imbalance_ratio", N_BATCHES)
    tapid = _batch_average(tapid_run["events"], "tapid_imbalance_ratio", N_BATCHES)
    eplb_prefill = _batch_prefill(eplb_run["events"], "imbalance_ratio", N_BATCHES)
    tapid_raw_prefill = _batch_prefill(
        tapid_run["events"], "raw_imbalance_ratio", N_BATCHES
    )
    tapid_prefill = _batch_prefill(
        tapid_run["events"], "tapid_imbalance_ratio", N_BATCHES
    )
    eplb_decode = _batch_decode_average(eplb_run["events"], "imbalance_ratio", N_BATCHES)
    tapid_raw_decode = _batch_decode_average(
        tapid_run["events"], "raw_imbalance_ratio", N_BATCHES
    )
    tapid_decode = _batch_decode_average(
        tapid_run["events"], "tapid_imbalance_ratio", N_BATCHES
    )
    eplb_decode_step_ms = [
        v / 1000.0
        for v in _batch_decode_average(eplb_run["events"], "step_time_us", N_BATCHES)
    ]
    tapid_raw_decode_step_ms = [
        v / 1000.0
        for v in _batch_decode_average(tapid_run["events"], "raw_step_time_us", N_BATCHES)
    ]
    tapid_decode_step_ms = [
        v / 1000.0
        for v in _batch_decode_average(tapid_run["events"], "tapid_step_time_us", N_BATCHES)
    ]
    eplb_decode_wait_ms = [
        v / 1000.0 for v in _eplb_decode_wait(eplb_run["events"], N_BATCHES)
    ]
    tapid_raw_decode_wait_ms = [
        v / 1000.0
        for v in _batch_decode_average(tapid_run["events"], "raw_total_wait_us", N_BATCHES)
    ]
    tapid_decode_wait_ms = [
        v / 1000.0
        for v in _batch_decode_average(tapid_run["events"], "tapid_total_wait_us", N_BATCHES)
    ]
    eplb_prefill_wait_ms = [
        v / 1000.0 for v in _eplb_prefill_wait(eplb_run["events"], N_BATCHES)
    ]
    tapid_raw_prefill_wait_ms = [
        v / 1000.0 for v in _batch_prefill(tapid_run["events"], "raw_total_wait_us", N_BATCHES)
    ]
    tapid_prefill_wait_ms = [
        v / 1000.0 for v in _batch_prefill(tapid_run["events"], "tapid_total_wait_us", N_BATCHES)
    ]
    eplb_roll = _rolling(eplb, w)
    tapid_raw_roll = _rolling(tapid_raw, w)
    tapid_roll = _rolling(tapid, w)
    eplb_prefill_roll = _rolling(eplb_prefill, w)
    tapid_raw_prefill_roll = _rolling(tapid_raw_prefill, w)
    tapid_prefill_roll = _rolling(tapid_prefill, w)
    eplb_decode_roll = _rolling(eplb_decode, w)
    tapid_raw_decode_roll = _rolling(tapid_raw_decode, w)
    tapid_decode_roll = _rolling(tapid_decode, w)
    eplb_decode_step_ms_roll = _rolling(eplb_decode_step_ms, w)
    tapid_raw_decode_step_ms_roll = _rolling(tapid_raw_decode_step_ms, w)
    tapid_decode_step_ms_roll = _rolling(tapid_decode_step_ms, w)
    eplb_decode_wait_ms_roll = _rolling(eplb_decode_wait_ms, w)
    tapid_raw_decode_wait_ms_roll = _rolling(tapid_raw_decode_wait_ms, w)
    tapid_decode_wait_ms_roll = _rolling(tapid_decode_wait_ms, w)
    eplb_prefill_wait_ms_roll = _rolling(eplb_prefill_wait_ms, w)
    tapid_raw_prefill_wait_ms_roll = _rolling(tapid_raw_prefill_wait_ms, w)
    tapid_prefill_wait_ms_roll = _rolling(tapid_prefill_wait_ms, w)

    rows: List[Dict[str, Any]] = []
    for batch_idx in range(N_BATCHES):
        rows.append({
            "batch_idx": batch_idx,
            "topic": _topic_for_batch(batch_idx),
            "eplb_imbalance": eplb[batch_idx],
            "tapid_raw_imbalance": tapid_raw[batch_idx],
            "tapid_imbalance": tapid[batch_idx],
            "eplb_prefill_imbalance": eplb_prefill[batch_idx],
            "tapid_raw_prefill_imbalance": tapid_raw_prefill[batch_idx],
            "tapid_prefill_imbalance": tapid_prefill[batch_idx],
            "eplb_decode_imbalance": eplb_decode[batch_idx],
            "tapid_raw_decode_imbalance": tapid_raw_decode[batch_idx],
            "tapid_decode_imbalance": tapid_decode[batch_idx],
            "eplb_decode_step_ms": eplb_decode_step_ms[batch_idx],
            "tapid_raw_decode_step_ms": tapid_raw_decode_step_ms[batch_idx],
            "tapid_decode_step_ms": tapid_decode_step_ms[batch_idx],
            "eplb_decode_wait_ms": eplb_decode_wait_ms[batch_idx],
            "tapid_raw_decode_wait_ms": tapid_raw_decode_wait_ms[batch_idx],
            "tapid_decode_wait_ms": tapid_decode_wait_ms[batch_idx],
            "eplb_prefill_wait_ms": eplb_prefill_wait_ms[batch_idx],
            "tapid_raw_prefill_wait_ms": tapid_raw_prefill_wait_ms[batch_idx],
            "tapid_prefill_wait_ms": tapid_prefill_wait_ms[batch_idx],
            "eplb_imbalance_roll10": eplb_roll[batch_idx],
            "tapid_raw_imbalance_roll10": tapid_raw_roll[batch_idx],
            "tapid_imbalance_roll10": tapid_roll[batch_idx],
            "eplb_prefill_imbalance_roll10": eplb_prefill_roll[batch_idx],
            "tapid_raw_prefill_imbalance_roll10": tapid_raw_prefill_roll[batch_idx],
            "tapid_prefill_imbalance_roll10": tapid_prefill_roll[batch_idx],
            "eplb_decode_imbalance_roll10": eplb_decode_roll[batch_idx],
            "tapid_raw_decode_imbalance_roll10": tapid_raw_decode_roll[batch_idx],
            "tapid_decode_imbalance_roll10": tapid_decode_roll[batch_idx],
            "eplb_decode_step_ms_roll10": eplb_decode_step_ms_roll[batch_idx],
            "tapid_raw_decode_step_ms_roll10": tapid_raw_decode_step_ms_roll[batch_idx],
            "tapid_decode_step_ms_roll10": tapid_decode_step_ms_roll[batch_idx],
            "eplb_decode_wait_ms_roll10": eplb_decode_wait_ms_roll[batch_idx],
            "tapid_raw_decode_wait_ms_roll10": tapid_raw_decode_wait_ms_roll[batch_idx],
            "tapid_decode_wait_ms_roll10": tapid_decode_wait_ms_roll[batch_idx],
            "eplb_prefill_wait_ms_roll10": eplb_prefill_wait_ms_roll[batch_idx],
            "tapid_raw_prefill_wait_ms_roll10": tapid_raw_prefill_wait_ms_roll[batch_idx],
            "tapid_prefill_wait_ms_roll10": tapid_prefill_wait_ms_roll[batch_idx],
        })
    return rows


def save_timeseries_csv(rows: List[Dict[str, Any]]) -> str:
    out = str(RESULTS_DIR / "compare_imbalance_timeseries.csv")
    fieldnames = [
        "batch_idx",
        "topic",
        "eplb_imbalance",
        "tapid_raw_imbalance",
        "tapid_imbalance",
        "eplb_prefill_imbalance",
        "tapid_raw_prefill_imbalance",
        "tapid_prefill_imbalance",
        "eplb_decode_imbalance",
        "tapid_raw_decode_imbalance",
        "tapid_decode_imbalance",
        "eplb_decode_step_ms",
        "tapid_raw_decode_step_ms",
        "tapid_decode_step_ms",
        "eplb_decode_wait_ms",
        "tapid_raw_decode_wait_ms",
        "tapid_decode_wait_ms",
        "eplb_prefill_wait_ms",
        "tapid_raw_prefill_wait_ms",
        "tapid_prefill_wait_ms",
        "eplb_imbalance_roll10",
        "tapid_raw_imbalance_roll10",
        "tapid_imbalance_roll10",
        "eplb_prefill_imbalance_roll10",
        "tapid_raw_prefill_imbalance_roll10",
        "tapid_prefill_imbalance_roll10",
        "eplb_decode_imbalance_roll10",
        "tapid_raw_decode_imbalance_roll10",
        "tapid_decode_imbalance_roll10",
        "eplb_decode_step_ms_roll10",
        "tapid_raw_decode_step_ms_roll10",
        "tapid_decode_step_ms_roll10",
        "eplb_decode_wait_ms_roll10",
        "tapid_raw_decode_wait_ms_roll10",
        "tapid_decode_wait_ms_roll10",
        "eplb_prefill_wait_ms_roll10",
        "tapid_raw_prefill_wait_ms_roll10",
        "tapid_prefill_wait_ms_roll10",
    ]
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    logger.info("Timeseries saved → %s", out)
    return out


def _series(rows: List[Dict[str, Any]], mode: str) -> Dict[str, List[float]]:
    if mode == "decode_step_time":
        return {
            "eplb": [row["eplb_decode_step_ms_roll10"] for row in rows],
            "tapid_raw": [row["tapid_raw_decode_step_ms_roll10"] for row in rows],
            "tapid": [row["tapid_decode_step_ms_roll10"] for row in rows],
        }
    if mode == "decode_wait":
        return {
            "eplb": [row["eplb_decode_wait_ms_roll10"] for row in rows],
            "tapid_raw": [row["tapid_raw_decode_wait_ms_roll10"] for row in rows],
            "tapid": [row["tapid_decode_wait_ms_roll10"] for row in rows],
        }
    if mode == "prefill_wait":
        return {
            "eplb": [row["eplb_prefill_wait_ms_roll10"] for row in rows],
            "tapid_raw": [row["tapid_raw_prefill_wait_ms_roll10"] for row in rows],
            "tapid": [row["tapid_prefill_wait_ms_roll10"] for row in rows],
        }
    if mode == "prefill":
        return {
            "eplb": [row["eplb_prefill_imbalance_roll10"] for row in rows],
            "tapid_raw": [row["tapid_raw_prefill_imbalance_roll10"] for row in rows],
            "tapid": [row["tapid_prefill_imbalance_roll10"] for row in rows],
        }
    if mode == "decode":
        return {
            "eplb": [row["eplb_decode_imbalance_roll10"] for row in rows],
            "tapid_raw": [row["tapid_raw_decode_imbalance_roll10"] for row in rows],
            "tapid": [row["tapid_decode_imbalance_roll10"] for row in rows],
        }
    return {
        "eplb": [row["eplb_imbalance_roll10"] for row in rows],
        "tapid_raw": [row["tapid_raw_imbalance_roll10"] for row in rows],
        "tapid": [row["tapid_imbalance_roll10"] for row in rows],
    }


def _mode_title(mode: str) -> str:
    if mode == "decode_step_time":
        return "decode-only step time"
    if mode == "decode_wait":
        return "decode-only straggler wait"
    if mode == "prefill_wait":
        return "prefill straggler wait"
    if mode == "prefill":
        return "batch-entry prefill only"
    if mode == "decode":
        return "decode only"
    return "per-batch average"


def _mode_suffix(mode: str) -> str:
    if mode == "decode_step_time":
        return "decode_step_time"
    if mode == "decode_wait":
        return "decode_wait"
    if mode == "prefill_wait":
        return "prefill_wait"
    if mode in {"prefill", "decode"}:
        return mode
    return "average"


def _mode_y_label(mode: str) -> str:
    if mode == "decode_step_time":
        return "Average decode step time (ms)"
    if mode == "decode_wait":
        return "Average decode straggler wait (ms)"
    if mode == "prefill_wait":
        return "Prefill straggler wait (ms)"
    return "Average imbalance ratio"


def _decorate_matplotlib(ax: Any, y_values: List[float]) -> None:
    # Clip y-axis to 95th-percentile range so topic-change spikes don't crush the view.
    all_vals = sorted(v for v in y_values if v == v)
    n_vals = len(all_vals)
    y_min = all_vals[int(n_vals * 0.02)] if n_vals else 0.0
    y_max = all_vals[int(n_vals * 0.95)] if n_vals else 1.0
    y_pad = (y_max - y_min) * 0.12 or 0.005
    ax.set_ylim(y_min - y_pad, y_max + y_pad)

    y_top = y_max + y_pad * 0.4
    y_reb = y_min + (y_max - y_min) * 0.55
    labels = ["-> gossip", "-> math", "-> relationship"]
    for x, lbl in zip(TOPIC_CHANGE_BATCHES, labels):
        ax.axvline(x, color="#555555", linewidth=1.0, linestyle=":", alpha=0.7)
        ax.text(x + 1, y_top, lbl, fontsize=7, color="#555555", va="top")

    ax.axvline(EPLB_REBALANCE_BATCH, color="#e05a2b", linewidth=1.2, linestyle="-.", alpha=0.8)
    ax.text(EPLB_REBALANCE_BATCH + 1, y_reb, "EPLB\nrebalance", fontsize=7,
            color="#e05a2b", va="top")

    phase_colors = ["#f0f8e8", "#e8f0f8", "#f8f0e8", "#f0e8f8"]
    phase_labels = [topic for topic, _ in SCHEDULE]
    boundaries = [0] + TOPIC_CHANGE_BATCHES + [N_BATCHES]
    for i, (x0, x1) in enumerate(zip(boundaries, boundaries[1:])):
        ax.axvspan(x0, x1, alpha=0.25, color=phase_colors[i])
        ax.text((x0 + x1) / 2, 0.02, phase_labels[i], fontsize=8, ha="center",
                color="#666666", transform=ax.get_xaxis_transform())


def plot_static(rows: List[Dict[str, Any]], mode: str) -> str:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("matplotlib not installed — skipping %s static plot", mode)
        return ""

    batches = [row["batch_idx"] for row in rows]
    vals = _series(rows, mode)

    fig, ax = plt.subplots(figsize=(14, 5))

    ax.plot(batches, vals["eplb"], color="#e05a2b", linewidth=1.5, label="EPLB fixed replicas")
    ax.plot(batches, vals["tapid_raw"], color="#a0a0a0", linewidth=1.0,
            linestyle="--", label="TAPID primary-only (no dynamic help)")
    ax.plot(batches, vals["tapid"], color="#2b7de0", linewidth=1.5, label="TAPID primary-only + dynamic help")
    _decorate_matplotlib(ax, vals["eplb"] + vals["tapid_raw"] + vals["tapid"])

    ax.set_xlabel("Batch index")
    ax.set_ylabel(_mode_y_label(mode))
    ax.set_title(f"EPLB vs TAPID  |  batch_size={BATCH_SIZE}  eplb_interval={EPLB_INTERVAL}  "
                 f"({_mode_title(mode)}, rolling w=10)")
    ax.legend(loc="upper right", fontsize=9)
    ax.set_xlim(0, N_BATCHES)
    ax.grid(True, alpha=0.3)

    out = str(RESULTS_DIR / f"compare_imbalance_{_mode_suffix(mode)}.png")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    logger.info("Plot saved → %s", out)
    return out


def plot_interactive(rows: List[Dict[str, Any]], mode: str) -> str:
    try:
        import plotly.graph_objects as go
    except ImportError:
        logger.warning("plotly not installed — skipping %s interactive plot", mode)
        return ""

    x = [row["batch_idx"] for row in rows]
    vals = _series(rows, mode)
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=x,
        y=vals["eplb"],
        mode="lines",
        name="EPLB fixed replicas",
        line=dict(color="#e05a2b", width=2),
    ))
    fig.add_trace(go.Scatter(
        x=x,
        y=vals["tapid_raw"],
        mode="lines",
        name="TAPID primary-only (no dynamic help)",
        line=dict(color="#a0a0a0", width=1.5, dash="dash"),
    ))
    fig.add_trace(go.Scatter(
        x=x,
        y=vals["tapid"],
        mode="lines",
        name="TAPID primary-only + dynamic help",
        line=dict(color="#2b7de0", width=2),
    ))

    phase_colors = [
        "rgba(163, 214, 122, 0.18)",
        "rgba(123, 173, 220, 0.18)",
        "rgba(231, 174, 102, 0.18)",
        "rgba(184, 139, 214, 0.18)",
    ]
    boundaries = [0] + TOPIC_CHANGE_BATCHES + [N_BATCHES]
    for i, (x0, x1) in enumerate(zip(boundaries, boundaries[1:])):
        fig.add_vrect(x0=x0, x1=x1, fillcolor=phase_colors[i], line_width=0, layer="below")
        fig.add_annotation(
            x=(x0 + x1) / 2,
            y=1.0,
            yref="paper",
            text=SCHEDULE[i][0],
            showarrow=False,
            font=dict(size=11, color="#666666"),
            yanchor="bottom",
        )

    for x0, label in zip(TOPIC_CHANGE_BATCHES, ["gossip", "math", "relationship"]):
        fig.add_vline(x=x0, line=dict(color="#555555", width=1, dash="dot"))
        fig.add_annotation(
            x=x0,
            y=0.96,
            yref="paper",
            text=f"topic -> {label}",
            showarrow=False,
            xanchor="left",
            font=dict(size=10, color="#555555"),
        )
    fig.add_vline(x=EPLB_REBALANCE_BATCH, line=dict(color="#e05a2b", width=1.5, dash="dash"))
    fig.add_annotation(
        x=EPLB_REBALANCE_BATCH,
        y=0.82,
        yref="paper",
        text="EPLB rebalance",
        showarrow=False,
        xanchor="left",
        font=dict(size=10, color="#e05a2b"),
    )

    fig.update_layout(
        title=(
            f"EPLB vs TAPID {_mode_title(mode)} | batch_size={BATCH_SIZE}, "
            f"eplb_interval={EPLB_INTERVAL}, {_mode_title(mode)}, rolling w=10"
        ),
        xaxis_title="Batch index",
        yaxis_title=_mode_y_label(mode),
        hovermode="x unified",
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
    )
    out = str(RESULTS_DIR / f"compare_imbalance_{_mode_suffix(mode)}.html")
    fig.write_html(out, include_plotlyjs="cdn")
    logger.info("Interactive plot saved → %s", out)
    return out


def plot_comparison(eplb_path: str, tapid_path: str) -> str:
    rows = build_timeseries(eplb_path, tapid_path)
    save_timeseries_csv(rows)
    plot_static(rows, "average")
    plot_interactive(rows, "average")
    plot_static(rows, "prefill")
    plot_interactive(rows, "prefill")
    plot_static(rows, "decode")
    plot_interactive(rows, "decode")
    plot_static(rows, "decode_step_time")
    plot_interactive(rows, "decode_step_time")
    plot_static(rows, "decode_wait")
    plot_interactive(rows, "decode_wait")
    plot_static(rows, "prefill_wait")
    plot_interactive(rows, "prefill_wait")
    return str(RESULTS_DIR / "compare_imbalance_average.png")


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
