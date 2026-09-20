# EPLB Simulation Study

A two-stage pipeline for studying the gap between **theoretically perfect load balance**
and the **actual async-EPLB strategy** in vLLM MoE expert-parallel inference.

---

## Architecture

```
eplb_study/
├── config.py        ← All tunable parameters (start here)
├── data_loader.py   ← Load prompt JSONs and sampled results
├── sampler.py       ← Stage 1: hook-based router capture via HuggingFace
├── eplb.py          ← EPLB strategy: greedy algorithm + load computation
├── scenarios.py     ← Batch generators: StaticTopic / DynamicTopic
├── simulator.py     ← Stage 2: core simulation loop
├── analysis.py      ← Plotting and summary statistics
├── main.py          ← CLI entry point
└── explore.ipynb    ← Interactive notebook with synthetic demo
```

---

## Two-stage flow

### Stage 1 — Sample routing decisions

```bash
python main.py sample \
    --model deepseek-ai/DeepSeek-V2-Lite \
    --data-dir data \
    --output-dir sampled \
    --max-new-tokens 128 \
    --router-template "model.layers.{i}.mlp.gate" \
    --moe-layers 1-27 \
    --trust-remote-code
```

**Input** (`data/*.json`):
```json
{
  "topic":    "science",
  "topic_en": "Science",
  "count":    50,
  "prompts":  ["What is dark matter?", ...]
}
```

**Output** (`sampled/*.json`) — one file per topic, array of records:
```json
[
  {
    "topic":          "science",
    "prompt":         "What is dark matter?",
    "prefill_result": [[0,1,2,3], [7,6,5,4], ...],
    "n_decoding":     102,
    "decode_result":  [[[0,2], [3,4], ...], ...]
  }
]
```

> **Note**: `prefill_result[layer]` is the flat list of all expert IDs chosen
> across all tokens in that layer (length = n_tokens × top_k).  
> `decode_result[step][layer]` is the list of chosen expert IDs at one decode
> step for that layer (length = top_k for single-token decode).

### Stage 2 — Simulate

```bash
# Static topic: always feed prompts from "science"
python main.py simulate \
    --scenario static --topic science \
    --n-batches 9000 --output results/static_science.json

# Dynamic topic: switch between science and sports every 500 batches
python main.py simulate \
    --scenario dynamic --topics "science,sports" \
    --swap-interval 500 \
    --n-batches 9000 --output results/dynamic.json
```

### Stage 3 — Compare

```bash
python main.py compare \
    results/static_science.json results/dynamic.json \
    --labels "Static: Science" "Dynamic: Sci+Sports" \
    --save-plots results/plots
```

---

## Key parameters (`config.py`)

| Parameter | Default | Meaning |
|-----------|---------|---------|
| `batch_size` (N) | 10 | Prompts per batch |
| `n_gpus` (M) | 8 | GPUs for expert parallelism |
| `n_experts` (E) | 8 | Total experts per MoE layer |
| `prefill_time_ms` (x) | 1.0 | Duration of one prefill step (ms) |
| `decode_time_ms` (y) | 1.0 | Duration of one decode step (ms) |
| `eplb_interval` | 3000 | Rebalance every N batches |
| `initial_strategy` | `sampled_average` | `uniform` or `sampled_average` |

**Constraint**: `n_experts % n_gpus == 0`

---

## EPLB algorithm

For each MoE layer independently:

1. Compute `expert_freq[expert]` = total activation count in the observation window.
2. Sort experts by frequency **descending**.
3. Assign each expert to the **GPU with current minimum load** (greedy min-heap).

This is equivalent to the LPT (Longest Processing Time) bin-packing heuristic,
which achieves ≤ 4/3 − 1/(3m) of optimal for m machines.

**No redundancy** (pure partition) in this implementation.  Replication can be
added by increasing total slots: `total_slots = n_gpus × experts_per_gpu_with_redundancy`.

---

## Output format

Each simulation produces a JSON file:

```json
{
  "config": { ... },
  "scenario": "StaticTopicScenario(topic='science', ...)",
  "total_batches": 9000,
  "total_time_ms": 461000.0,
  "mean_imbalance": 1.0234,
  "max_imbalance": 1.891,
  "mean_gap_from_perfect": 0.0234,
  "strategy_changes": [
    {"batch_idx": 3000, "timestamp_ms": 154000.0, "strategy_version": 1},
    ...
  ],
  "events": [
    {
      "timestamp_ms": 0.0,
      "duration_ms": 1.0,
      "batch_id": 0,
      "phase": "prefill",
      "decode_step": null,
      "gpu_loads_abs": [412, 398, 401, 410, 395, 408, 403, 400],
      "gpu_loads_norm": [0.128, 0.124, 0.125, 0.128, 0.123, 0.127, 0.126, 0.125],
      "imbalance_ratio": 1.042,
      "perfect_load_per_gpu": 395.875,
      "gap_from_perfect": 0.042,
      "alive_prompts": 10,
      "strategy_version": 0,
      "active_topic": null
    },
    ...
  ]
}
```

**`imbalance_ratio`** = max_gpu_load / mean_gpu_load.  
- 1.0 = perfectly balanced  
- > 1.0 = some GPU is overloaded  

**`gap_from_perfect`** = imbalance_ratio − 1.0 (the quantity we study).

---

## Extending to other models

For DeepSeek-V2-Lite, use:

- router gate template: `model.layers.{i}.mlp.gate`
- MoE parent modules: `model.layers.{i}.mlp`
- exact router method when present: `model.layers.{i}.mlp.route_tokens_to_experts`
- expert modules: `model.layers.{i}.mlp.experts.{expert_id}`
- shared expert module: `model.layers.{i}.mlp.shared_experts`
- MoE layer range: normally `1-27`; layer `0` is dense MLP.

The sampler is intentionally configured for this DeepSeek-V2-Lite naming and
does not include Mixtral-specific fallback hook discovery.
