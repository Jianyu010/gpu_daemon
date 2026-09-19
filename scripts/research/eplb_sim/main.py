"""
main.py — Command-line entry point for the EPLB simulation study.

Usage examples
--------------

# Stage 1: sample routing decisions from a model
python main.py sample \\
    --model /home/models/DeepSeek-V2-Lite/ \\
    --data-dir data \\
    --output-dir sampled \\
    --max-new-tokens 128

# Stage 2a: simulate with a static topic
python main.py simulate \\
    --scenario static \\
    --topic "science" \\
    --n-batches 9000 \\
    --output results/static_science.json

# Stage 2b: simulate with two topics switching every 500 batches
python main.py simulate \\
    --scenario dynamic \\
    --topics "science,sports" \\
    --swap-interval 500 \\
    --n-batches 9000 \\
    --output results/dynamic.json

# Stage 3: compare runs
python main.py compare \\
    results/static_science.json results/dynamic.json \\
    --labels "Static: Science" "Dynamic: Sci+Sports" \\
    --save-plots results/plots
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path
from typing import List

# ---------------------------------------------------------------------------
# Logging setup (before any local imports so all modules get the handler)
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(name)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("main")

# ---------------------------------------------------------------------------
# Local imports
# ---------------------------------------------------------------------------
from config import SamplerConfig, SimConfig, StaticTopicConfig, DynamicTopicConfig
from data_loader import infer_sample_shape, load_sampled_results


# ---------------------------------------------------------------------------
# Sub-command: sample
# ---------------------------------------------------------------------------

def cmd_sample(args: argparse.Namespace) -> None:
    from sampler import InferenceSampler

    cfg = SamplerConfig(
        model_name=args.model,
        device=args.device,
        load_in_8bit=args.load_in_8bit,
        load_in_4bit=args.load_in_4bit,
        trust_remote_code=args.trust_remote_code,
        max_new_tokens=args.max_new_tokens,
        max_prompts=args.max_prompts,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        router_module_template=args.router_template,
        moe_layer_indices=_parse_layers(args.moe_layers),
    )

    sampler = InferenceSampler(cfg)
    sampler.run_all()
    logger.info("Sampling complete.")


# ---------------------------------------------------------------------------
# Sub-command: simulate
# ---------------------------------------------------------------------------

def cmd_simulate(args: argparse.Namespace) -> None:
    from scenarios import (
        make_dynamic_scenario,
        make_mixed_scenario,
        make_phase_schedule_scenario,
        make_static_scenario,
    )
    from simulator import Simulator

    # ── Load sampled data ─────────────────────────────────────────────────
    sampled = load_sampled_results(args.sampled_dir)
    if not sampled:
        logger.error("No sampled data found in %s — run 'sample' stage first.", args.sampled_dir)
        sys.exit(1)

    all_records = [rec for recs in sampled.values() for rec in recs]
    logger.info(
        "Loaded %d sampled records across %d topic(s)",
        len(all_records), len(sampled),
    )

    # ── Build scenario ────────────────────────────────────────────────────
    try:
        if args.scenario == "static":
            scenario = make_static_scenario(sampled, topic=args.topic, seed=args.seed)
        elif args.scenario == "dynamic":
            if not args.topics:
                raise ValueError("--topics is required for dynamic scenario")
            topics = [t.strip() for t in args.topics.split(",")]
            scenario = make_dynamic_scenario(
                sampled,
                topics=topics,
                swap_interval=args.swap_interval,
                seed=args.seed,
            )
        elif args.scenario == "phase_schedule":
            scenario = make_phase_schedule_scenario(
                sampled,
                schedule_spec=args.phase_schedule,
                seed=args.seed,
            )
        elif args.scenario == "mix":
            scenario = make_mixed_scenario(
                sampled,
                mix_ratio_spec=args.mix_ratio,
                seed=args.seed,
            )
        else:
            raise ValueError(f"Unknown scenario '{args.scenario}'")
    except (KeyError, ValueError) as exc:
        logger.error("%s", exc)
        sys.exit(1)

    initial_strategy_records = _select_initial_strategy_records(
        sampled,
        all_records,
        args.initial_strategy,
        args.initial_strategy_topic,
    )

    # ── Build SimConfig ───────────────────────────────────────────────────
    sample = all_records[0]
    inferred_n_experts, inferred_n_moe_layers, inferred_top_k = infer_sample_shape(all_records)
    n_moe_layers = args.n_moe_layers or inferred_n_moe_layers or len(sample.get("prefill_result", []))
    n_experts = args.n_experts or inferred_n_experts
    top_k = args.top_k or inferred_top_k

    cfg = SimConfig(
        n_experts=n_experts,
        n_moe_layers=n_moe_layers,
        top_k=top_k,
        n_gpus=args.n_gpus,
        redundancy_gpus=args.redundancy_gpus,
        batch_size=args.batch_size,
        t_load_us=args.t_load_us,
        t_token_us=args.t_token_us,
        eplb_interval=args.eplb_interval,
        initial_strategy=args.initial_strategy,
        initial_strategy_topic=args.initial_strategy_topic,
        sampled_dir=args.sampled_dir,
        output_dir=os.path.dirname(args.output) or "results",
    )

    # ── Run simulation ────────────────────────────────────────────────────
    sim = Simulator(cfg, scenario, sampled_records=initial_strategy_records)
    run = sim.run(n_batches=args.n_batches, log_every=args.log_every)

    # ── Save results ──────────────────────────────────────────────────────
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    run.save(args.output)
    from analysis import print_summary
    print_summary(
        {"config": cfg.__dict__, **run.__dict__},
        label=repr(scenario),
    )


# ---------------------------------------------------------------------------
# Sub-command: compare
# ---------------------------------------------------------------------------

def cmd_compare(args: argparse.Namespace) -> None:
    from analysis import (
        load_run,
        plot_imbalance_over_time,
        plot_gap_comparison,
        print_summary,
    )

    runs = [load_run(p) for p in args.run_files]
    labels = args.labels if args.labels else [Path(p).stem for p in args.run_files]

    for run, label in zip(runs, labels):
        print_summary(run, label=label)

    if args.save_plots:
        os.makedirs(args.save_plots, exist_ok=True)
        plot_imbalance_over_time(
            runs, labels,
            rolling_window=args.rolling,
            save_path=os.path.join(args.save_plots, "imbalance_over_time.png"),
        )
        plot_gap_comparison(
            runs, labels,
            save_path=os.path.join(args.save_plots, "gap_comparison.png"),
        )
        logger.info("Plots saved to %s", args.save_plots)
    else:
        plot_imbalance_over_time(runs, labels, rolling_window=args.rolling)
        plot_gap_comparison(runs, labels)


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="eplb_study",
        description="EPLB imbalance simulation study for vLLM MoE inference.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # ── sample ───────────────────────────────────────────────────────────────
    p_sample = sub.add_parser("sample", help="Stage 1: sample router decisions from model")
    p_sample.add_argument("--model", default="/home/models/DeepSeek-V2-Lite/")
    p_sample.add_argument("--device", default="cuda")
    p_sample.add_argument("--load-in-8bit", action="store_true")
    p_sample.add_argument("--load-in-4bit", action="store_true")
    p_sample.add_argument("--trust-remote-code", action="store_true", default=True)
    p_sample.add_argument("--max-new-tokens", type=int, default=128)
    p_sample.add_argument(
        "--max-prompts",
        type=int,
        default=None,
        help="Optional cap on prompts sampled per topic, useful for smoke/debug runs",
    )
    p_sample.add_argument("--data-dir", default="scripts/research/eplb_sim/data")
    p_sample.add_argument("--output-dir", default="scripts/research/eplb_sim/sampled")
    p_sample.add_argument(
        "--router-template",
        default="model.layers.{i}.mlp.gate",
        help="Dotted path template to the gate module (use {i} for layer index)",
    )
    p_sample.add_argument("--moe-layers", default="1-26",
                          help="Comma/range list of MoE layer indices (DSV2 Lite: layers 1-26)")

    # ── simulate ─────────────────────────────────────────────────────────────
    p_sim = sub.add_parser("simulate", help="Stage 2: run simulation on sampled data")
    p_sim.add_argument("--sampled-dir", default="sampled")
    p_sim.add_argument("--output", default="results/run.json")

    # Scenario
    p_sim.add_argument("--scenario", choices=["static", "dynamic", "phase_schedule", "mix"], default="static")
    p_sim.add_argument("--topic", default=None, help="Topic name for static scenario")
    p_sim.add_argument("--topics", default=None, help="Comma-separated topics for dynamic scenario")
    p_sim.add_argument("--swap-interval", type=int, default=500, help="Dynamic: batches per topic")
    p_sim.add_argument(
        "--phase-schedule",
        default=None,
        help="Phase schedule for phase_schedule scenario, e.g. 'coding:3000,math:3000'",
    )
    p_sim.add_argument(
        "--mix-ratio",
        default=None,
        help="Topic mix for mix scenario, e.g. 'coding:0.2,math:0.8'",
    )

    # Model / expert config
    p_sim.add_argument("--n-experts", type=int, default=None,
                       help="Optional override; inferred from sampled data by default")
    p_sim.add_argument("--n-moe-layers", type=int, default=None,
                       help="Inferred from sampled data if omitted")
    p_sim.add_argument("--top-k", type=int, default=None)

    # GPU / EP config
    p_sim.add_argument("--n-gpus", type=int, default=8)
    p_sim.add_argument("--redundancy-gpus", type=int, default=1)

    # Batch & timing
    p_sim.add_argument("--batch-size", type=int, default=10)
    p_sim.add_argument("--t-load-us", type=float, default=9.0,
                       help="HBM weight load time per activated expert (us)")
    p_sim.add_argument("--t-token-us", type=float, default=0.05,
                       help="Per-token GEMM compute time per expert (us)")

    # EPLB
    p_sim.add_argument("--eplb-interval", type=int, default=3000)
    p_sim.add_argument(
        "--initial-strategy",
        choices=["uniform", "sampled_average"],
        default="sampled_average",
    )
    p_sim.add_argument(
        "--initial-strategy-topic",
        default=None,
        help="Optional sampled-data topic used to build the initial sampled_average strategy",
    )

    # Misc
    p_sim.add_argument("--n-batches", type=int, default=9000)
    p_sim.add_argument("--seed", type=int, default=42)
    p_sim.add_argument("--log-every", type=int, default=500)

    # ── compare ──────────────────────────────────────────────────────────────
    p_cmp = sub.add_parser("compare", help="Stage 3: compare saved simulation runs")
    p_cmp.add_argument("run_files", nargs="+", help="Paths to saved run JSON files")
    p_cmp.add_argument("--labels", nargs="*", help="Labels for each run")
    p_cmp.add_argument("--rolling", type=int, default=50, help="Rolling average window")
    p_cmp.add_argument("--save-plots", default=None, help="Directory to save plot images")

    return parser


def _parse_layers(spec: str) -> List[int]:
    layers: List[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start, end = part.split("-", 1)
            layers.extend(range(int(start), int(end) + 1))
        else:
            layers.append(int(part))
    return layers


def _select_initial_strategy_records(
    sampled: dict,
    all_records: List[dict],
    initial_strategy: str,
    initial_strategy_topic: str | None,
) -> List[dict]:
    if initial_strategy_topic is None:
        return all_records

    if initial_strategy != "sampled_average":
        logger.warning(
            "--initial-strategy-topic is ignored when --initial-strategy is '%s'",
            initial_strategy,
        )
        return all_records

    if initial_strategy_topic not in sampled:
        available = list(sampled.keys())
        logger.error(
            "Initial strategy topic '%s' not found. Available topics: %s",
            initial_strategy_topic,
            available,
        )
        sys.exit(1)

    records = sampled[initial_strategy_topic]
    logger.info(
        "Initial sampled_average strategy will use topic '%s' (%d records)",
        initial_strategy_topic,
        len(records),
    )
    return records


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = build_parser()
    args = parser.parse_args()

    dispatch = {
        "sample": cmd_sample,
        "simulate": cmd_simulate,
        "compare": cmd_compare,
    }
    dispatch[args.command](args)
