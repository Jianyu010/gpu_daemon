"""Worker load graph: Gantt PNG + busy-percentage table from worker intervals.

Consumes the interval dicts Session.read_worker_intervals() produces (job
bars = WorkerStart/WorkerEnd pairs, "CleanupTail" bars = the WorkerCleanup
pair) and renders:

  * one coloured rectangle per interval, x = ms, y = worker id — the whole
    flow (prefill and decode steps alike) lands on one shared %globaltimer
    axis, so the prefill burst and the per-step decode activity are both
    visible;
  * per-worker busy percentage: busy ns (sum of all bars) / observed span,
    printed as a table AND embedded under the chart;
  * a per-op time total, so "who ate the device" is one glance away.

Bar gaps are true idle: the job bar spans acquire->retire and the scan wait
before the acquire stays outside it, so nothing unrelated inflates a bar.
"""

from __future__ import annotations

import statistics

# Op tag -> FIXED color, keyed to the registered WorkerOp names so every chart
# colors the same op identically no matter which subset a run produced.
# Assignments follow SOP execution order (models/sop/qwen3_6_27b_dense/:
# gdn_sop rmsnorm -> gdn_input_proj -> gdn_conv_silu -> gdn_scan_prep ->
# gdn_scan -> gdn_gate_norm -> out_proj_accum; fa_sop rmsnorm -> qkv_proj ->
# qk_norm_rope -> full_attn_prefill -> fa_out_proj_accum; mlp_sop rmsnorm ->
# dense_gemm -> down_accum), so time-adjacent ops always contrast. Chosen for
# normal-vision distinctness only, NOT CVD-validated. Unknown names fold into
# neutral "Other".
_WORKER_GANTT_OP_COLORS = {
    "qwen27b_rmsnorm":           "#2a78d6",  # blue
    "qwen27b_gdn_input_proj":    "#eb6834",  # orange
    "qwen27b_gdn_conv_silu":     "#008300",  # dark green
    "qwen27b_gdn_scan_prep":     "#e87ba4",  # pink
    "qwen27b_gdn_scan":          "#4a3aa7",  # indigo
    "qwen27b_gdn_gate_norm":     "#eda100",  # amber
    "qwen27b_out_proj_accum":    "#e34948",  # red
    "qwen27b_dense_gemm":        "#1baf7a",  # green
    "qwen27b_down_accum":        "#d81e8f",  # deep pink
    "qwen27b_qkv_proj":          "#8d5b2c",  # brown
    "qwen27b_qk_norm_rope":      "#7cb518",  # lime
    "qwen27b_full_attn_prefill": "#283593",  # navy
    "qwen27b_fa_out_proj_accum": "#9467bd",  # purple
    "qwen27b_attn_out_gate":     "#00bcd4",  # cyan
    "qwen27b_embed":             "#a1887f",  # light brown
    "qwen27b_lm_head":           "#5d4037",  # dark brown
    "qwen27b_argmax_reduce":     "#f4a742",  # light orange
    "CleanupTail":               "#555555",  # dark grey (batch-owned, not an op)
}
_WORKER_GANTT_OTHER = "#898781"

# Above this many intervals the exact one-rect-per-interval render is replaced
# by a grid merge (see _grid_merge_bars). The cutoff is about readability as
# much as render cost: at 9.5M intervals a ~1500px-wide chart would stack
# ~6000 bars per pixel, and matplotlib would burn minutes building quads that
# overdraw to a solid block anyway.
_GANTT_GRID_MERGE_LIMIT = 2_000_000
_GANTT_MERGE_BINS = 1200  # horizontal resolution of the merged render
_LANE_H = 0.92            # bar height inside one worker row (exact AND stacked)


def worker_busy_stats(intervals: list[dict]) -> dict:
    """Per-worker busy percentage + per-op totals over the observed span.

    Span is max(end) - min(start) across ALL intervals — the device was
    running the workload for that window, so busy/span is the worker's load.
    CleanupTail bars count toward busy: they are real worker time.
    """
    if not intervals:
        return {"n_workers": 0, "span_ms": 0.0, "workers": [],
                "per_op_ms": {}, "overall_busy_pct": 0.0}
    span_ns = (max(iv["end_ns"] for iv in intervals)
               - min(iv["start_ns"] for iv in intervals))
    busy: dict[int, int] = {}
    per_op: dict[str, int] = {}
    for iv in intervals:
        busy[iv["worker"]] = busy.get(iv["worker"], 0) + max(iv["ns"], 0)
        per_op[iv["func_name"]] = per_op.get(iv["func_name"], 0) + max(iv["ns"], 0)
    n_workers = max(busy) + 1
    denom = span_ns * n_workers
    return {
        "n_workers": n_workers,
        "span_ms": span_ns / 1e6,
        "workers": [
            {"worker": w,
             "busy_ms": busy.get(w, 0) / 1e6,
             "busy_pct": 100.0 * busy.get(w, 0) / span_ns if span_ns else 0.0}
            for w in range(n_workers)
        ],
        "per_op_ms": {k: v / 1e6 for k, v in
                      sorted(per_op.items(), key=lambda kv: -kv[1])},
        "overall_busy_pct": 100.0 * sum(busy.values()) / denom if denom else 0.0,
    }


def format_busy_table(stats: dict) -> str:
    """One line per worker: `worker 3: 57.3% busy (12.4 ms / 21.6 ms)`."""
    lines = [
        f"worker load over {stats['span_ms']:.2f} ms "
        f"({stats['n_workers']} workers):",
        f"  overall: {stats['overall_busy_pct']:.1f}% busy "
        "(sum of worker busy / (span x workers))",
    ]
    for w in stats["workers"]:
        lines.append(
            f"  worker {w['worker']:>3}: {w['busy_pct']:5.1f}% busy "
            f"({w['busy_ms']:.2f} ms)"
        )
    if stats["per_op_ms"]:
        lines.append("  per-op totals (ms):")
        for name, ms in stats["per_op_ms"].items():
            lines.append(f"    {name:<28} {ms:9.3f}")
    return "\n".join(lines)


def _grid_merge_bars(intervals: list[dict], t0_ns: int, span_ns: int) -> dict:
    """Downsample intervals into (worker x time-bin) segments, width-faithful.

    Each interval's busy ns is spread uniformly over the bins it touches; every
    non-empty (worker, bin) is then laid out HORIZONTALLY: one full-lane
    segment per op, in first-appearance order (records arrive roughly
    chronologically per worker, so dict insertion order approximates the
    in-bin time order), each segment's WIDTH = its op's true ns share of the
    bin, and the bin's remaining width stays blank. Colored width per bin is
    therefore the bin's TRUE busy fraction — a bin holding one 10 us job in a
    9 ms window renders as a thin bar plus blank, NOT a full-width block —
    and the colored area reconciles against the busy% table. Per-worker
    intervals never overlap and per_cell floors the spread, so segments always
    fit the bin. At most _GANTT_MERGE_BINS x n_workers x few-ops quads come
    out (vs one per interval), so a fully-captured worst cell renders in
    seconds. Stats tables are computed from the FULL interval list elsewhere —
    this only shapes the picture.
    """
    bin_ns = max(span_ns // _GANTT_MERGE_BINS, 1)
    acc: dict[tuple[int, int], dict[str, int]] = {}
    for iv in intervals:
        s = iv["start_ns"] - t0_ns
        e = max(iv["end_ns"] - t0_ns, s + 1)
        name = iv["func_name"]
        w = iv["worker"]
        b0 = int(s // bin_ns)
        # half-open [s, e): the last OCCUPIED ns is e-1, so an interval ending
        # exactly on a bin boundary never claims the next bin.
        b1 = int((e - 1) // bin_ns)
        per_cell = (e - s) // (b1 - b0 + 1)  # bins TOUCHED, not span/bin_ns
        for b in range(b0, b1 + 1):
            ops = acc.get((w, b))
            if ops is None:
                acc[(w, b)] = {name: per_cell}
            else:
                ops[name] = ops.get(name, 0) + per_cell
    by_op: dict[str, list[tuple[float, float, float, float]]] = {}
    for (w, b), ops in acc.items():
        # Lay segments left-to-right inside the bin; idle = the uncolored
        # tail. ns->ms conversion folded into the width (ns / bin_ns gives
        # the bin-width fraction; bin width in ms is bin_ns / 1e6).
        x = b * bin_ns
        for name, ns in ops.items():
            if ns <= 0:
                continue
            by_op.setdefault(name, []).append(
                (x / 1e6, ns / 1e6, float(w), _LANE_H))
            x += ns
    return by_op


def try_render_worker_gantt(intervals: list[dict], t0_ns: int, path, title: str):
    """One coloured rectangle per interval; x = ms, y = worker.

    Returns the output Path, or None when matplotlib is unavailable (callers
    should still write the JSON intervals section).

    Rendering cost note (matplotlib is single-threaded CPU work and cloud
    CPUs are slow): bars are batched into ONE PolyCollection per op color
    instead of one Rectangle artist per interval (a cell carries thousands of
    intervals), and savefig deliberately does NOT use bbox_inches="tight" —
    that flag renders the whole figure a second time. The legend's margin is
    reserved up front with subplots_adjust instead, so the figure renders
    exactly once. Captions above _GANTT_GRID_MERGE_LIMIT intervals switch to
    the grid-merged render (per worker x time-bin, ops laid out at full lane
    height with colored width = the bin's true busy time, blank = real idle)
    — stats tables still see the full interval list.
    """
    if not intervals:
        return None
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.collections import PolyCollection
        from matplotlib.patches import Patch
    except ImportError:
        return None

    color = dict(_WORKER_GANTT_OP_COLORS)
    total_ns: dict[str, int] = {}
    for iv in intervals:
        name = iv["func_name"]
        color.setdefault(name, _WORKER_GANTT_OTHER)
        total_ns[name] = total_ns.get(name, 0) + max(iv["ns"], 0)
    funcs = sorted(total_ns, key=lambda n: -total_ns[n])

    # %globaltimer is time-since-boot: the axis must be baselined exactly like
    # the bars (x0 below), so span is max end minus t0, never a raw timestamp.
    span_ms = (max(iv["end_ns"] for iv in intervals) - t0_ns) / 1e6
    n_workers = max(iv["worker"] for iv in intervals) + 1

    # Group bars by color: one PolyCollection per op — the draw cost becomes
    # ~len(funcs) artists instead of ~len(intervals). Huge captures take the
    # grid-merge path instead: one bin-sized rect per (worker, bin), colored by
    # the dominant op in that cell.
    if len(intervals) > _GANTT_GRID_MERGE_LIMIT:
        by_op = _grid_merge_bars(intervals, t0_ns,
                                 max(iv["end_ns"] for iv in intervals) - t0_ns)
        title += (f" (grid-merged {len(intervals):,} intervals, "
                  f"colored width = busy time)")
    else:
        by_op = {}
        for iv in intervals:
            x0 = (iv["start_ns"] - t0_ns) / 1e6
            w = max((iv["end_ns"] - iv["start_ns"]) / 1e6, 0.005)
            by_op.setdefault(iv["func_name"], []).append(
                (x0, w, iv["worker"], _LANE_H))

    fig, ax = plt.subplots(figsize=(14, 10))
    for name in funcs:
        if name not in by_op:
            # Merged stacks drop ops whose every segment rounds to zero
            # height; exact renders always carry every op. The legend (built
            # from full-data totals below) lists them regardless.
            continue
        verts = []
        for x0, w, y0, h in by_op[name]:
            verts.append(((x0, y0), (x0 + w, y0),
                          (x0 + w, y0 + h), (x0, y0 + h)))
        ax.add_collection(PolyCollection(
            verts, facecolors=color[name], edgecolors="none"))
    ax.set_xlim(0, span_ms)
    ax.set_ylim(-0.5, n_workers - 0.5)  # y=0 at the bottom, id increases upward
    ax.set_yticks(range(0, n_workers, max(n_workers // 10, 1)))
    ax.set_xlabel("ms (baseline = first worker start)")
    ax.set_ylabel("worker")
    # Mean per-worker busy % in the title — one glance at "how loaded were the
    # 100 workers", without cross-referencing the table/JSON.
    stats = worker_busy_stats(intervals)
    mean_busy = (statistics.fmean(w["busy_pct"] for w in stats["workers"])
                 if stats["workers"] else 0.0)
    ax.set_title(f"{title}  (mean worker busy {mean_busy:.1f}%)")
    ax.grid(axis="x", linestyle=":", linewidth=0.6, color="#e1e0d9")
    ax.set_axisbelow(True)
    if funcs:
        # Legend outside the plot (right side), biggest total first; the
        # margin it lives in is reserved below — no second render pass.
        ax.legend(
            handles=[Patch(facecolor=color[name], label=name) for name in funcs],
            loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False,
            ncol=1, fontsize=9,
        )
    fig.subplots_adjust(left=0.06, right=0.78, top=0.92, bottom=0.08)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
