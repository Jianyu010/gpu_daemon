"""
analysis.py — Post-hoc analysis and visualisation helpers.

Given one or more SimRun objects (or their saved JSON files), this module
provides:
  - Pandas DataFrame conversion
  - Imbalance-over-time plots
  - GPU load heatmaps
  - Gap-from-perfect summary tables
  - Alive-prompts timeline
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

logger = logging.getLogger(__name__)

# ── Optional heavy imports ────────────────────────────────────────────────────
try:
    import pandas as pd
    _PANDAS = True
except ImportError:
    _PANDAS = False
    logger.warning("pandas not available — DataFrame helpers disabled")

try:
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker
    _MATPLOTLIB = True
except ImportError:
    _MATPLOTLIB = False
    logger.warning("matplotlib not available — plotting disabled")

try:
    import plotly.graph_objects as go
    _PLOTLY = True
except ImportError:
    _PLOTLY = False


# ---------------------------------------------------------------------------
# Load a saved SimRun JSON
# ---------------------------------------------------------------------------

def load_run(path: str) -> Dict[str, Any]:
    """Load a saved simulation result JSON from disk."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# DataFrame conversion
# ---------------------------------------------------------------------------

def events_to_dataframe(run: Dict[str, Any]):  # → pd.DataFrame
    """
    Convert the events list of a loaded SimRun dict into a pandas DataFrame.

    Columns include: timestamp_ms, duration_ms, step_time_us, batch_id, phase,
    decode_step, imbalance_ratio, gap_from_perfect, alive_prompts,
    strategy_version, active_topic, and per GPU:
      gpu_abs_{i}        — aggregate activation count (across all MoE layers)
      gpu_norm_{i}       — normalised fraction of total activations
      gpu_compute_ms_{i} — total compute time this step (sum across layers)
      gpu_wait_ms_{i}    — total straggler wait time this step (sum across layers)
    """
    if not _PANDAS:
        raise ImportError("pandas is required for DataFrame conversion")

    import pandas as pd

    events = run["events"]
    if not events:
        return pd.DataFrame()

    rows = []
    for e in events:
        row: Dict[str, Any] = {
            "timestamp_ms": e["timestamp_ms"],
            "duration_ms": e.get("duration_ms", 0.0),
            "step_time_us": e.get("step_time_us", 0.0),
            "batch_id": e["batch_id"],
            "phase": e["phase"],
            "decode_step": e["decode_step"],
            "imbalance_ratio": e["imbalance_ratio"],
            "gap_from_perfect": e["gap_from_perfect"],
            "perfect_load_per_gpu": e["perfect_load_per_gpu"],
            "alive_prompts": e["alive_prompts"],
            "strategy_version": e["strategy_version"],
            "active_topic": e.get("active_topic"),
        }
        for i, v in enumerate(e["gpu_loads_abs"]):
            row[f"gpu_abs_{i}"] = v
        for i, v in enumerate(e["gpu_loads_norm"]):
            row[f"gpu_norm_{i}"] = v

        # Per-GPU aggregate timing from physics model
        gpu_time_layers = e.get("gpu_time_us", [])   # [layer][gpu]
        gpu_wait_layers = e.get("gpu_wait_us", [])   # [layer][gpu]
        n_g = len(e["gpu_loads_abs"])
        for g in range(n_g):
            row[f"gpu_compute_ms_{g}"] = sum(
                gpu_time_layers[l][g]
                for l in range(len(gpu_time_layers))
                if g < len(gpu_time_layers[l])
            ) / 1000.0
            row[f"gpu_wait_ms_{g}"] = sum(
                gpu_wait_layers[l][g]
                for l in range(len(gpu_wait_layers))
                if g < len(gpu_wait_layers[l])
            ) / 1000.0
        rows.append(row)

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Summary statistics per strategy version
# ---------------------------------------------------------------------------

def per_strategy_summary(df) -> None:  # df: pd.DataFrame
    """Print a summary table grouped by strategy version."""
    if not _PANDAS:
        raise ImportError("pandas required")

    summary = (
        df.groupby("strategy_version")["imbalance_ratio"]
        .agg(["mean", "max", "std", "count"])
        .rename(columns={"mean": "mean_imbalance", "max": "max_imbalance",
                         "std": "std_imbalance", "count": "n_steps"})
    )
    print(summary.to_string())
    return summary


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_imbalance_over_time(
    runs: Sequence[Dict[str, Any]],
    labels: Optional[Sequence[str]] = None,
    rolling_window: int = 50,
    save_path: Optional[str] = None,
) -> None:
    """
    Line plot of imbalance_ratio over simulation time for one or more runs.
    """
    if not _MATPLOTLIB:
        raise ImportError("matplotlib required for plotting")
    if not _PANDAS:
        raise ImportError("pandas required for plotting")

    labels = list(labels) if labels else [f"Run {i}" for i in range(len(runs))]
    fig, ax = plt.subplots(figsize=(14, 5))

    for run, label in zip(runs, labels):
        df = events_to_dataframe(run)
        smoothed = df["imbalance_ratio"].rolling(rolling_window, min_periods=1).mean()
        ax.plot(df["timestamp_ms"], smoothed, label=label, linewidth=1.2)

        # Mark strategy changes
        for change in run.get("strategy_changes", []):
            ax.axvline(
                x=change["timestamp_ms"],
                color="gray",
                linestyle="--",
                linewidth=0.8,
                alpha=0.6,
            )

    ax.axhline(y=1.0, color="green", linestyle=":", linewidth=1.5, label="Perfect balance")
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel(f"Imbalance ratio (rolling={rolling_window})")
    ax.set_title("GPU Load Imbalance Over Simulation Time")
    ax.legend()
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.3f"))
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150)
        logger.info("Saved imbalance plot → %s", save_path)
    else:
        plt.show()
    plt.close(fig)


def plot_gpu_load_heatmap(
    run: Dict[str, Any],
    batch_range: Optional[tuple] = None,
    save_path: Optional[str] = None,
) -> None:
    """
    Heatmap of per-GPU normalised load over a batch range.
    Rows = GPUs, columns = compute steps.
    """
    if not _MATPLOTLIB or not _PANDAS:
        raise ImportError("matplotlib and pandas required")

    import numpy as np

    df = events_to_dataframe(run)
    n_gpus = run["config"]["n_gpus"]

    if batch_range:
        df = df[df["batch_id"].between(*batch_range)]

    gpu_cols = [f"gpu_norm_{i}" for i in range(n_gpus)]
    matrix = df[gpu_cols].values.T  # shape: (n_gpus, n_steps)

    fig, ax = plt.subplots(figsize=(16, max(2, n_gpus * 0.6)))
    im = ax.imshow(matrix, aspect="auto", cmap="hot_r", vmin=0, vmax=1.0 / n_gpus * 2)
    plt.colorbar(im, ax=ax, label="Normalised load (fraction of total activations)")
    ax.set_yticks(range(n_gpus))
    ax.set_yticklabels([f"GPU {i}" for i in range(n_gpus)])
    ax.set_xlabel("Compute step index")
    ax.set_title("Per-GPU Load Heatmap")

    if save_path:
        plt.savefig(save_path, dpi=150)
        logger.info("Saved heatmap → %s", save_path)
    else:
        plt.show()
    plt.close(fig)


def plot_alive_prompts(
    run: Dict[str, Any],
    save_path: Optional[str] = None,
) -> None:
    """Plot alive prompt count over time."""
    if not _MATPLOTLIB or not _PANDAS:
        raise ImportError("matplotlib and pandas required")

    df = events_to_dataframe(run)
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.fill_between(df["timestamp_ms"], df["alive_prompts"], alpha=0.4, label="Alive prompts")
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Alive prompts in current batch")
    ax.set_title("Alive Prompt Count Over Time")
    ax.legend()
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150)
    else:
        plt.show()
    plt.close(fig)


def plot_gap_comparison(
    runs: Sequence[Dict[str, Any]],
    labels: Optional[Sequence[str]] = None,
    save_path: Optional[str] = None,
) -> None:
    """
    Bar chart comparing mean gap-from-perfect across runs.
    Useful for static vs dynamic topic comparison.
    """
    if not _MATPLOTLIB:
        raise ImportError("matplotlib required")

    labels = list(labels) if labels else [f"Run {i}" for i in range(len(runs))]
    means = [r.get("mean_gap_from_perfect", 0.0) for r in runs]
    maxes = [r.get("max_imbalance", 1.0) - 1.0 for r in runs]

    x = range(len(runs))
    fig, ax = plt.subplots(figsize=(max(6, len(runs) * 2), 5))
    bars = ax.bar(x, means, color="steelblue", label="Mean gap")
    ax.bar(x, maxes, bottom=[0]*len(runs), color="salmon", alpha=0.5, label="Max − 1.0")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("Gap from perfect balance (imbalance − 1.0)")
    ax.set_title("EPLB Gap from Perfect Balance — Scenario Comparison")
    ax.legend()
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150)
    else:
        plt.show()
    plt.close(fig)


# ---------------------------------------------------------------------------
# Quick text summary
# ---------------------------------------------------------------------------

def print_summary(run: Dict[str, Any], label: str = "") -> None:
    """Print a compact summary of a simulation run."""
    cfg = run.get("config", {})
    print(f"\n{'='*60}")
    if label:
        print(f"  {label}")
    print(f"  Scenario  : {run.get('scenario', '—')}")
    print(f"  Batches   : {run.get('total_batches', '?')}")
    print(f"  Total time: {run.get('total_time_ms', 0):.1f} ms")
    if "perfect_balance_time_ms" in run:
        print(f"  Perfect   : {run.get('perfect_balance_time_ms', 0):.1f} ms")
        print(f"  Time gap  : {run.get('gap_time_ms', 0):.1f} ms")
    print(f"  Events    : {len(run.get('events', []))}")
    print(f"  Strategy Δ: {len(run.get('strategy_changes', []))} rebalances")
    print(f"  Mean imbalance   : {run.get('mean_imbalance', 0):.4f}  (1.0 = perfect)")
    print(f"  Max  imbalance   : {run.get('max_imbalance', 0):.4f}")
    print(f"  Mean gap/perfect : {run.get('mean_gap_from_perfect', 0):.4f}")
    print(f"  Config: N={cfg.get('batch_size')} prompts/batch, "
          f"M={cfg.get('n_gpus')} EP GPUs, "
          f"R={cfg.get('redundancy_gpus', 0)} redundant, "
          f"E={cfg.get('n_experts')} experts, "
          f"T_load={cfg.get('t_load_us')}us, "
          f"t_tok={cfg.get('t_token_us')}us")
    print(f"{'='*60}\n")


# ---------------------------------------------------------------------------
# Per-layer DataFrame
# ---------------------------------------------------------------------------

def events_to_layer_dataframe(run: Dict[str, Any]):  # → pd.DataFrame
    """
    Convert events to long-format DataFrame with one row per (event, MoE layer).

    Columns: event_idx, timestamp_ms, step_duration_ms, phase, batch_id,
             decode_step, layer_idx, layer_abs_start_ms, layer_duration_ms,
             straggler_gpu, and per GPU:
               gpu_{g}_time_us  — compute time for this GPU in this layer
               gpu_{g}_wait_us  — idle wait (straggler_time - gpu_time)
    """
    if not _PANDAS:
        raise ImportError("pandas required")

    import pandas as pd

    rows = []
    for event_idx, e in enumerate(run["events"]):
        layer_time_us = e.get("layer_time_us", [])
        gpu_time_us   = e.get("gpu_time_us", [])   # [layer][gpu]
        gpu_wait_us   = e.get("gpu_wait_us", [])   # [layer][gpu]
        straggler_gpu = e.get("straggler_gpu", [])

        layer_cursor_us = 0.0
        for l, l_time_us in enumerate(layer_time_us):
            if l >= len(gpu_time_us):
                break
            row: Dict[str, Any] = {
                "event_idx":        event_idx,
                "timestamp_ms":     e["timestamp_ms"],
                "step_duration_ms": e.get("duration_ms", 0.0),
                "phase":            e["phase"],
                "batch_id":         e["batch_id"],
                "decode_step":      e["decode_step"],
                "layer_idx":        l,
                "layer_abs_start_ms": e["timestamp_ms"] + layer_cursor_us / 1000.0,
                "layer_duration_ms":  l_time_us / 1000.0,
                "straggler_gpu":    straggler_gpu[l] if l < len(straggler_gpu) else -1,
            }
            for g, t in enumerate(gpu_time_us[l]):
                row[f"gpu_{g}_time_us"] = t
                row[f"gpu_{g}_wait_us"] = (
                    gpu_wait_us[l][g] if l < len(gpu_wait_us) and g < len(gpu_wait_us[l]) else 0.0
                )
            rows.append(row)
            layer_cursor_us += l_time_us

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Wastage metric
# ---------------------------------------------------------------------------

def compute_wastage(run: Dict[str, Any]) -> Dict[str, float]:
    """
    Compute the straggler idle-time fraction across the entire run.

    Wastage = total GPU-idle-us / (total GPU-active-us + total GPU-idle-us)

    A value of 0.20 means 20 % of all GPU-seconds were spent waiting for
    the slowest card to finish each MoE layer.
    """
    total_compute_us = 0.0
    total_wait_us    = 0.0

    for e in run["events"]:
        for layer_gpu_times in e.get("gpu_time_us", []):
            total_compute_us += sum(layer_gpu_times)
        for layer_gpu_waits in e.get("gpu_wait_us", []):
            total_wait_us += sum(layer_gpu_waits)

    total_us  = total_compute_us + total_wait_us
    wastage   = total_wait_us / total_us if total_us > 0 else 0.0
    return {
        "wastage_fraction":  wastage,
        "wastage_pct":       wastage * 100.0,
        "total_compute_us":  total_compute_us,
        "total_wait_us":     total_wait_us,
        "total_gpu_time_us": total_us,
    }


# ---------------------------------------------------------------------------
# GPU timeline — aggregate (one bar per GPU per step)
# ---------------------------------------------------------------------------

def plot_gpu_timeline(
    run: Dict[str, Any],
    start_ms: float,
    end_ms: float,
    n_gpus: Optional[int] = None,
    bar_height: float = 0.6,
    show_wait: bool = True,
    imbalance_clip: float = 20.0,
) -> Any:
    """
    Bar-chart timeline of per-GPU active compute time, colored by imbalance %.

    Active bars: filled, RdYlGn_r — green = below average load, red = above.
    Wait bars (straggler idle): narrow faded blue strip above active bar.
    Alternating step backgrounds mark step boundaries.

    Returns (fig, ax).
    """
    if not _MATPLOTLIB:
        raise ImportError("matplotlib required")

    import matplotlib.pyplot as plt
    import matplotlib.colors as mcolors
    import matplotlib.patches as mpatches
    import numpy as np

    cfg    = run["config"]
    n_gpus = n_gpus or cfg["n_gpus"] + cfg.get("redundancy_gpus", 0)

    fig, ax = plt.subplots(dpi=150, figsize=(14, max(3, n_gpus * 0.45 + 1)))
    ax.set_facecolor("#e8e8e8")

    norm = mcolors.Normalize(vmin=-imbalance_clip, vmax=imbalance_clip)
    cmap = plt.cm.RdYlGn_r

    shade = False
    for e in run["events"]:
        t0  = e["timestamp_ms"]
        dur = e.get("duration_ms", 0.0)
        t1  = t0 + dur
        if t1 <= start_ms:
            continue
        if t0 >= end_ms:
            break

        # Alternating step background
        xlo = max(t0, start_ms)
        xhi = min(t1, end_ms)
        ax.axvspan(xlo, xhi, color="white" if shade else "#e8e8e8", alpha=0.35, zorder=0)
        shade = not shade

        gpu_time_layers = e.get("gpu_time_us", [])
        gpu_wait_layers = e.get("gpu_wait_us", [])

        gpu_compute_ms = [
            sum(
                gpu_time_layers[l][g]
                for l in range(len(gpu_time_layers))
                if g < len(gpu_time_layers[l])
            ) / 1000.0
            for g in range(n_gpus)
        ]
        avg_compute = sum(gpu_compute_ms) / n_gpus if n_gpus else 1.0

        for g in range(n_gpus):
            c_ms = gpu_compute_ms[g]
            imb  = (c_ms / avg_compute - 1.0) * 100.0 if avg_compute > 0 else 0.0
            color = cmap(norm(imb))

            # Active bar
            xl = max(t0, start_ms)
            xr = min(t0 + c_ms, end_ms)
            if xr > xl:
                ax.add_patch(mpatches.Rectangle(
                    (xl, g - bar_height / 2), xr - xl, bar_height,
                    linewidth=0, facecolor=color, alpha=0.85, zorder=2,
                ))

            # Wait bar (straggler idle)
            if show_wait:
                wx_l = max(t0 + c_ms, start_ms)
                wx_r = min(t1, end_ms)
                if wx_r > wx_l:
                    ax.add_patch(mpatches.Rectangle(
                        (wx_l, g - bar_height / 4), wx_r - wx_l, bar_height / 2,
                        linewidth=0, facecolor="steelblue", alpha=0.25, zorder=1,
                    ))

    ax.set_xlim(start_ms, end_ms)
    ax.set_ylim(-0.5, n_gpus - 0.5)
    ax.set_yticks(range(n_gpus))
    ax.set_yticklabels([f"GPU {g}" for g in range(n_gpus)])
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("GPU")
    ax.set_title(f"GPU Timeline  [{start_ms:.2f} – {end_ms:.2f} ms]  |  active=colored  wait=blue")
    ax.grid(True, axis="x", alpha=0.3, linestyle="--", linewidth=0.5)

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, orientation="vertical", pad=0.01, shrink=0.8)
    cbar.set_label("GPU imbalance  [%  vs step avg]")

    plt.tight_layout()
    return fig, ax


# ---------------------------------------------------------------------------
# GPU timeline — per MoE layer (zoom in to see layer-level straggler detail)
# ---------------------------------------------------------------------------

def plot_gpu_timeline_per_layer(
    run: Dict[str, Any],
    start_ms: float,
    end_ms: float,
    n_gpus: Optional[int] = None,
    bar_height: float = 0.6,
    show_wait: bool = True,
    imbalance_clip: float = 20.0,
    max_events: int = 30,
) -> Any:
    """
    Per-MoE-layer GPU timeline.

    Within each compute step's time window, layers run sequentially.
    Each layer's slot is divided per GPU into:
      • active bar  — colored by per-layer imbalance %
      • wait bar    — faded blue, straggler-idle time

    Thin vertical lines mark layer boundaries inside each step.
    Shaded bands mark step boundaries.

    max_events caps the number of steps rendered (per-layer detail is dense).

    Returns (fig, ax).
    """
    if not _MATPLOTLIB:
        raise ImportError("matplotlib required")

    import matplotlib.pyplot as plt
    import matplotlib.colors as mcolors
    import matplotlib.patches as mpatches
    import numpy as np

    cfg    = run["config"]
    n_gpus = n_gpus or cfg["n_gpus"] + cfg.get("redundancy_gpus", 0)

    fig, ax = plt.subplots(dpi=150, figsize=(14, max(3, n_gpus * 0.45 + 1)))
    ax.set_facecolor("#e8e8e8")

    norm = mcolors.Normalize(vmin=-imbalance_clip, vmax=imbalance_clip)
    cmap = plt.cm.RdYlGn_r

    shade      = False
    n_rendered = 0

    for e in run["events"]:
        t0  = e["timestamp_ms"]
        dur = e.get("duration_ms", 0.0)
        t1  = t0 + dur
        if t1 <= start_ms:
            continue
        if t0 >= end_ms or n_rendered >= max_events:
            break

        # Step shading
        xlo = max(t0, start_ms)
        xhi = min(t1, end_ms)
        ax.axvspan(xlo, xhi, color="white" if shade else "#e8e8e8", alpha=0.30, zorder=0)
        shade = not shade
        n_rendered += 1

        layer_time_us = e.get("layer_time_us", [])
        gpu_time_us   = e.get("gpu_time_us", [])
        gpu_wait_us   = e.get("gpu_wait_us", [])

        layer_cursor_ms = 0.0
        for l, l_us in enumerate(layer_time_us):
            if l >= len(gpu_time_us):
                break

            l_ms       = l_us / 1000.0
            layer_t0   = t0 + layer_cursor_ms
            layer_t1   = layer_t0 + l_ms

            # Skip layers entirely outside the view window
            if layer_t1 <= start_ms or layer_t0 >= end_ms:
                layer_cursor_ms += l_ms
                continue

            g_times = gpu_time_us[l]
            avg_t   = sum(g_times) / len(g_times) if g_times else 1.0

            for g in range(min(n_gpus, len(g_times))):
                g_ms  = g_times[g] / 1000.0
                imb   = (g_times[g] / avg_t - 1.0) * 100.0 if avg_t > 0 else 0.0
                color = cmap(norm(imb))

                # Active bar
                xl = max(layer_t0, start_ms)
                xr = min(layer_t0 + g_ms, end_ms)
                if xr > xl:
                    ax.add_patch(mpatches.Rectangle(
                        (xl, g - bar_height / 2), xr - xl, bar_height,
                        linewidth=0, facecolor=color, alpha=0.85, zorder=2,
                    ))

                # Wait bar
                if show_wait:
                    wx_l = max(layer_t0 + g_ms, start_ms)
                    wx_r = min(layer_t1, end_ms)
                    if wx_r > wx_l:
                        ax.add_patch(mpatches.Rectangle(
                            (wx_l, g - bar_height / 4), wx_r - wx_l, bar_height / 2,
                            linewidth=0, facecolor="steelblue", alpha=0.20, zorder=1,
                        ))

            # Layer boundary marker
            if start_ms < layer_t0 < end_ms:
                ax.axvline(layer_t0, color="gray", linewidth=0.3, alpha=0.5, zorder=3)

            layer_cursor_ms += l_ms

        # Step boundary marker (slightly thicker)
        if start_ms < t0 < end_ms:
            ax.axvline(t0, color="black", linewidth=0.6, alpha=0.6, zorder=4)

    ax.set_xlim(start_ms, end_ms)
    ax.set_ylim(-0.5, n_gpus - 0.5)
    ax.set_yticks(range(n_gpus))
    ax.set_yticklabels([f"GPU {g}" for g in range(n_gpus)])
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("GPU")
    ax.set_title(
        f"GPU Timeline per MoE Layer  [{start_ms:.3f} – {end_ms:.3f} ms]  "
        f"|  active=colored  wait=blue  │=layer  ║=step"
    )
    ax.grid(True, axis="x", alpha=0.2, linestyle=":", linewidth=0.4)

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, orientation="vertical", pad=0.01, shrink=0.8)
    cbar.set_label("GPU imbalance  [%  vs layer avg]")

    plt.tight_layout()
    return fig, ax


def plot_gpu_timeline_per_layer_interactive(
    run: Dict[str, Any],
    start_ms: float,
    end_ms: float,
    n_gpus: Optional[int] = None,
    show_wait: bool = True,
    imbalance_clip: float = 20.0,
    max_events: int = 30,
) -> Any:
    """
    Interactive Plotly per-MoE-layer GPU timeline.

    This has the same layer-barrier semantics as ``plot_gpu_timeline_per_layer``,
    but supports notebook zoom/pan and hover metadata for event, phase, layer,
    GPU, compute time, wait time, and straggler GPU.

    Returns a plotly.graph_objects.Figure.
    """
    if not _PLOTLY:
        raise ImportError("plotly required; install with `python -m pip install plotly`")

    import plotly.graph_objects as go

    cfg = run["config"]
    n_gpus = n_gpus or cfg["n_gpus"] + cfg.get("redundancy_gpus", 0)

    active_x = []
    active_y = []
    active_base = []
    active_color = []
    active_hover = []
    wait_x = []
    wait_y = []
    wait_base = []
    wait_hover = []
    shapes = []
    n_rendered = 0
    shade = False

    for event_idx, e in enumerate(run["events"]):
        t0 = e["timestamp_ms"]
        dur = e.get("duration_ms", 0.0)
        t1 = t0 + dur
        if t1 <= start_ms:
            continue
        if t0 >= end_ms or n_rendered >= max_events:
            break

        xlo = max(t0, start_ms)
        xhi = min(t1, end_ms)
        shapes.append({
            "type": "rect",
            "xref": "x",
            "yref": "paper",
            "x0": xlo,
            "x1": xhi,
            "y0": 0,
            "y1": 1,
            "fillcolor": "rgba(255,255,255,0.22)" if shade else "rgba(232,232,232,0.22)",
            "line": {"width": 0},
            "layer": "below",
        })
        shade = not shade
        n_rendered += 1

        layer_time_us = e.get("layer_time_us", [])
        gpu_time_us = e.get("gpu_time_us", [])
        gpu_wait_us = e.get("gpu_wait_us", [])
        straggler_gpu = e.get("straggler_gpu", [])

        layer_cursor_ms = 0.0
        for layer_idx, layer_us in enumerate(layer_time_us):
            if layer_idx >= len(gpu_time_us):
                break

            layer_ms = layer_us / 1000.0
            layer_t0 = t0 + layer_cursor_ms
            layer_t1 = layer_t0 + layer_ms
            if layer_t1 <= start_ms or layer_t0 >= end_ms:
                layer_cursor_ms += layer_ms
                continue

            if start_ms < layer_t0 < end_ms:
                shapes.append({
                    "type": "line",
                    "xref": "x",
                    "yref": "paper",
                    "x0": layer_t0,
                    "x1": layer_t0,
                    "y0": 0,
                    "y1": 1,
                    "line": {"color": "rgba(90,90,90,0.35)", "width": 1},
                    "layer": "above",
                })

            g_times = gpu_time_us[layer_idx]
            avg_t = sum(g_times) / len(g_times) if g_times else 1.0

            for gpu in range(min(n_gpus, len(g_times))):
                compute_us = g_times[gpu]
                compute_ms = compute_us / 1000.0
                wait_us = (
                    gpu_wait_us[layer_idx][gpu]
                    if layer_idx < len(gpu_wait_us) and gpu < len(gpu_wait_us[layer_idx])
                    else max(layer_us - compute_us, 0.0)
                )
                wait_ms = wait_us / 1000.0
                imbalance = (
                    (compute_us / avg_t - 1.0) * 100.0
                    if avg_t > 0 else 0.0
                )
                clipped = max(-imbalance_clip, min(imbalance_clip, imbalance))

                xl = max(layer_t0, start_ms)
                xr = min(layer_t0 + compute_ms, end_ms)
                if xr > xl:
                    active_base.append(xl)
                    active_x.append(xr - xl)
                    active_y.append(f"GPU {gpu}")
                    active_color.append(clipped)
                    active_hover.append(
                        "active compute<br>"
                        f"event={event_idx} phase={e['phase']} batch={e['batch_id']} "
                        f"decode={e['decode_step']}<br>"
                        f"layer={layer_idx} gpu={gpu} straggler={straggler_gpu[layer_idx] if layer_idx < len(straggler_gpu) else -1}<br>"
                        f"compute={compute_us:.3f} us wait={wait_us:.3f} us layer={layer_us:.3f} us<br>"
                        f"imbalance={imbalance:.2f}%<br>"
                        f"{xl:.6f} ms - {xr:.6f} ms"
                    )

                if show_wait:
                    wx_l = max(layer_t0 + compute_ms, start_ms)
                    wx_r = min(layer_t1, end_ms)
                    if wx_r > wx_l:
                        wait_base.append(wx_l)
                        wait_x.append(wx_r - wx_l)
                        wait_y.append(f"GPU {gpu}")
                        wait_hover.append(
                            "idle wait<br>"
                            f"event={event_idx} phase={e['phase']} batch={e['batch_id']} "
                            f"decode={e['decode_step']}<br>"
                            f"layer={layer_idx} gpu={gpu} straggler={straggler_gpu[layer_idx] if layer_idx < len(straggler_gpu) else -1}<br>"
                            f"compute={compute_us:.3f} us wait={wait_us:.3f} us layer={layer_us:.3f} us<br>"
                            f"{wx_l:.6f} ms - {wx_r:.6f} ms"
                        )

            layer_cursor_ms += layer_ms

        if start_ms < t0 < end_ms:
            shapes.append({
                "type": "line",
                "xref": "x",
                "yref": "paper",
                "x0": t0,
                "x1": t0,
                "y0": 0,
                "y1": 1,
                "line": {"color": "rgba(0,0,0,0.65)", "width": 1.5},
                "layer": "above",
            })

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=active_x,
        y=active_y,
        base=active_base,
        orientation="h",
        marker={
            "color": active_color,
            "colorscale": "RdYlGn_r",
            "cmin": -imbalance_clip,
            "cmax": imbalance_clip,
            "colorbar": {"title": "imbalance<br>% vs layer avg"},
        },
        width=0.72,
        name="active",
        hovertext=active_hover,
        hoverinfo="text",
    ))
    if show_wait:
        fig.add_trace(go.Bar(
            x=wait_x,
            y=wait_y,
            base=wait_base,
            orientation="h",
            marker={"color": "rgba(70,130,180,0.35)"},
            width=0.36,
            name="wait",
            hovertext=wait_hover,
            hoverinfo="text",
        ))

    fig.update_layout(
        title=(
            f"Interactive GPU Timeline per MoE Layer [{start_ms:.3f} - {end_ms:.3f} ms] "
            "| active=colored wait=blue"
        ),
        xaxis_title="Time (ms)",
        yaxis_title="GPU",
        barmode="overlay",
        bargap=0,
        height=max(360, 70 * n_gpus),
        plot_bgcolor="#e8e8e8",
        shapes=shapes,
        hovermode="closest",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0},
    )
    fig.update_xaxes(range=[start_ms, end_ms], showgrid=True, gridcolor="rgba(0,0,0,0.12)")
    fig.update_yaxes(
        categoryorder="array",
        categoryarray=[f"GPU {g}" for g in range(n_gpus)],
        autorange=False,
    )
    return fig
