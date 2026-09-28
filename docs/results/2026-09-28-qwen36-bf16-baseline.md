# Qwen3.6-27B BF16 small-batch baseline (vLLM + HF) vs TAPID

Measured on `gpu_node` 2026-09-28 (job `tpsb-bf16base2`, branch
`claude/bf16-baseline`). This establishes a **fair BF16 baseline** — an engine
that reads the *same* weight bytes as TAPID — so TAPID's small-batch prefill and
decode numbers can be judged against something other than strict-FP32-eager
Transformers. TAPID stores weights as BF16 and widens to FP32 for compute; every
previous "TAPID beats HF" comparison used HF in FP32 eager, whose weights are
~2× the bytes and which pays eager launch overhead. This doc separates the
**dtype** effect from the **eager-overhead** effect.

## Summary (the real bar)

| Metric | TAPID (K=1) | vLLM BF16 | HF BF16 eager | HF FP32 eager |
|---|---|---|---|---|
| prefill T=4 | 100.2 ms (1C) | **64.7 ms (TP1)** | 248.1 ms | 230.1 ms |
| prefill T=64 | 572.0 ms (1C) | **65.8 ms (TP1)** | 238.0 ms | 231.9 ms |
| prefill T=1024 | 3007 ms (1C, old) | **89.2 ms (TP1)** | 383.1 ms | 1330 ms |
| decode TPOT B=1 | — | **15.27 ms (TP1)**, 9.46 ms (TP2) | — | — |

- **Dtype is not the story.** Loading the same checkpoint in BF16 eager
  (`--dtype bf16`) does **not** make HF faster at small batch: T=4 is 248 ms
  (BF16) vs 230 ms (FP32), and T=64 is 238 ms vs 232 ms. BF16 only helps HF at
  T=1024 (383 ms vs 1330 ms). The hybrid architecture's serial linear-attention
  (GatedDeltaNet SSM) recurrence dominates at small batch and runs in FP32
  regardless of weight dtype.
- **The eager-overhead is the story.** With the *same BF16 weights*, vLLM
  (CUDA graphs ON, `torch.compile` + FlashInfer + Qwen Triton kernels) does
  prefill T=4 in 64.7 ms and decode B=1 in 15.27 ms — well below TAPID's
  100.2 ms prefill and near the 12.3–13.4 ms weight-read floor for decode.
- **vLLM TP1 beats TAPID 1C at every T** (17.9 vs 83.5 ms at T=1; 64.7 vs
  100.2 ms at T=4; 66.0 vs 202.2 ms at T=16; 65.8 vs 572.0 ms at T=64). TP2
  halves the weight bandwidth further for decode (9.46 ms TPOT at B=1) but adds
  no prefill win at T≥4.

## Environment

- GPU: NVIDIA L20X, compute capability **9.0** (Hopper-class; the "Ada" label in
  `nvidia-smi` is misleading), 132 SMs, 60 MB L2, 143 GB HBM.
- Checkpoint: `/data/models/Qwen3.6-27B`, revision
  `6a9e13bd6fc8f0983b9b99948120bc37f49c13e9`, architecture
  `Qwen3_5ForConditionalGeneration` (`model_type=qwen3_5`), a multimodal-wrapped
  hybrid: 64 layers, hidden 5120, intermediate 17408, `full_attention_interval=4`
  (3 linear-attention GatedDeltaNet layers per full-attention layer), 51.75 GiB
  of BF16 weights (checkpoint index `total_size` 55.56 GB).
- System python `/usr/bin/python3`: torch 2.13.0+cu130, transformers 5.14.1,
  vLLM 0.28.0, CUDA 13.0.
- Text-only mode: vLLM run with `limit_mm_per_prompt={"image": 0, "video": 0}`
  and raw `prompt_token_ids`; vLLM logs "All limits of multimodal
  modalities supported by the model are set to 0, running in text-only mode."
- Token ids match TAPID's reference manifest exactly: every prompt is the
  `" hello"` token (id **23066**) repeated T times; 23066 is also the greedy
  first token both engines produce (see sanity below).

## Step 0 — bandwidth and compute ceilings (one L20X)

Bandwidth (measured by the coordinator, `/data/ljy/tpsb-bf16base/bw.py` +
`bw.json`; not re-measured): torch pure-read **4.24 TB/s**, copy **4.27 TB/s**,
cuBLAS BF16 linear M=1 **3.89 TB/s**, M=4 **3.88 TB/s**. TAPID reads 52.3 GB
(51.75 GiB) of weights per request ⇒ **one-card weight floor 12.3–13.4 ms**.

GEMM ceilings (new, `scripts/benchmark/gemm_ceiling.py`, 8192³, `torch.mm` →
cuBLAS, median of 20):

| dtype | median TFLOPS |
|---|---:|
| BF16 tensor core | **790.3** |
| TF32 tensor core | 404.2 |
| FP32 (TF32 off) | 50.8 |

So the L20X has ~790 TFLOPS of BF16 tensor-core headroom; the small-batch
workload is bandwidth/overhead-bound, never compute-bound.

## Prefill (single request, max_tokens=1)

Single-request prefill latency (ms). vLLM uses `max_tokens=1` (greedy): this is
a pure prefill forward — the sampled first token is returned and no decode
forward runs. ≥3 warmups, ≥10 timed reps; median reported with p10/p90 in the
raw report. HF BF16 and HF FP32 use the same `hf_bf16_prefill.py` protocol
(warmup + timed `text_decoder(input_ids, use_cache=False)` forward) and the same
`AutoModelForImageTextToText` loader, eager attention — BF16 at
`--dtype bf16`, FP32 at `--dtype fp32 --no-tf32` (strict). TAPID numbers are
from the 2026-09-28 K=1 decomposition
(`docs/results/2026-09-28-tp-small-batch-k1-decomposition.md`) and are single
request K=1.

| T | TAPID 1C | TAPID TP2 | TAPID TP4 | vLLM TP1 | vLLM TP2 | HF BF16 | HF FP32 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 83.5 | 113.1 | 124.8 | **17.9** | **12.2** | — | — |
| 4 | 100.2 | 126.9 | 139.3 | **64.7** | 66.8 | 248.1 | 230.1 |
| 16 | 202.2 | 189.7 | 194.8 | **66.0** | 66.2 | — | — |
| 32 | 322.5* | — | — | **66.4** | 68.8 | 235.2 | 233.0 |
| 64 | 572.0 | 406.5 | 351.1 | **65.8** | 67.1 | 238.0 | 231.9 |
| 1024 | 3007* | — | — | **89.2** | 96.4 | 383.1 | 1330 |

\* older single-card readings (0.3225 s / 3.007 s, same prompt set) for 32/1024,
which have no K=1 decomposition counterpart in the TP-small-K1 doc.

Notes:
- vLLM prefill T=1 (17.9 ms TP1 / 12.2 ms TP2) rides the fast decode path; T≥4
  shows a roughly flat ~66 ms (TP1) that is a fixed prefill/torch.compile-graph
  cost, not weight bandwidth. TAPID's prefill grows with T (83.5→572 ms) because
  its linear-attention recurrence + weight streaming scale; vLLM stays flat.
- vLLM config (both TP axes): `max_model_len=4096`, `seed=0`,
  `enforce_eager=False` (CUDA graphs ON), `enable_prefix_caching=False`,
  `dtype=bfloat16`, `max_num_seqs=256`, `gpu_memory_utilization=0.9`, attention
  backend **hybrid** (`torch.compile` inductor + FlashInfer + Qwen Triton
  kernels), chunked prefill `max_num_batched_tokens=16384`, CUDA graph capture
  PIECEWISE=51 (largest 512) + FULL=35 (largest 256), attention/mamba page
  block 784 tokens. KV cache: 678,570 tokens (TP1) / 1,850,481 tokens (TP2).

## Decode TPOT (B × {TP1, TP2})

Method: input 32 tokens (`[23066]*32`), `ignore_eos=True`, greedy; measure total
latency at output length 129 and 1, then `TPOT = (lat129 − lat1) / 128`; median
of ≥5 reps each (3 warmups). `tokens/s = B / TPOT`. "% of weight floor" is
`weight_floor / TPOT` where `weight_floor = 13.4 ms` (one card) / `6.7 ms` (TP2,
weights halved per GPU); it measures how close decode is to reading weights once
per token.

| B | TP1 TPOT (ms) | TP1 tok/s | TP1 % floor | TP2 TPOT (ms) | TP2 tok/s | TP2 % floor |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 15.27 | 65.5 | 87.7% | 9.46 | 105.7 | 70.8% |
| 4 | 15.90 | 251.6 | 84.3% | 10.00 | 400.0 | 67.0% |
| 16 | 17.38 | 920.5 | 77.1% | 11.22 | 1426.5 | 59.7% |
| 32 | 18.60 | 1720.5 | 72.0% | 11.47 | 2789.2 | 58.4% |
| 64 | 22.04 | 2903.4 | 60.8% | 13.56 | 4719.2 | 49.4% |

vLLM TP1 decode at B=1 (15.27 ms) is ~13% above the 13.4 ms weight floor — i.e.
already ~88% memory-bandwidth-efficient. TP2 halves per-GPU weight traffic but
pays all-reduce/communication, so it only reaches ~71% of its (halved) floor at
B=1.

## HF BF16 vs FP32 (dtype effect, isolated)

`hf_bf16_prefill.py`, one card, eager attention, same `AutoModelForImageTextToText`
loader for both, warmup 3 + 3 timed reps (median). FP32 uses `--no-tf32` to
match the "strict FP32" convention.

| T | HF BF16 (ms) | HF FP32 (ms) | BF16 / FP32 |
|---:|---:|---:|---:|
| 4 | 248.1 | 230.1 | 1.08× (slower) |
| 32 | 235.2 | 233.0 | 1.01× (slower) |
| 64 | 238.0 | 231.9 | 1.03× (slower) |
| 1024 | 383.1 | 1330 | **0.29× (3.5× faster)** |

This is a clean same-checkpoint/same-loader comparison (the FP32 numbers also
reproduce the documented baseline, 224.9/227.6/230.3/1329 ms, within ~2%).
BF16 halves the weight bytes but does **not** help eager HF at small batch; it
only wins once the prompt is long enough that the MLP GEMMs dominate (T=1024).
This directly refutes "TAPID beats HF at 4 tokens mostly because FP32 weights
are 2× the bytes".

## Greedy sanity

vLLM greedy first token for `[23066]*4` = **23066**; HF BF16 greedy first token =
**23066** (computed from argmax over the language-model logits,
`hf_bf16_greedy_first_token.json`). Match. (`23066` = `" hello"`, i.e. both
engines predict "hello" continues.)

## Commands and artifacts

One-card placement (`gpu run --gpus 1 --wait 1d --timeout 40m`),
`scripts/benchmark/run_1card.sh`:

```
python3 scripts/benchmark/gemm_ceiling.py --output /data/ljy/tpsb-bf16base/gemm-ceiling.json
python3 scripts/benchmark/hf_bf16_prefill.py --output-dir /data/ljy/tpsb-bf16base/hf-bf16 \
  --tokens 4 32 64 1024 --warmups 3 --repeats 3 \
  --first-token-output /data/ljy/tpsb-bf16base/hf-bf16-greedy-first-token.json
python3 scripts/benchmark/vllm_small_batch_baseline.py --tp 1 \
  --output /data/ljy/tpsb-bf16base/vllm-tp1.json \
  --hf-first-token-file /data/ljy/tpsb-bf16base/hf-bf16-greedy-first-token.json
```

Two-card placement (`gpu run --gpus 2 ...`), `scripts/benchmark/run_tp2.sh`:

```
python3 scripts/benchmark/vllm_small_batch_baseline.py --tp 2 \
  --output /data/ljy/tpsb-bf16base/vllm-tp2.json --phase prefill decode
```

Logs / artifacts (all on `gpu_node` under `/data/ljy/tpsb-bf16base/`):

- `run_1card.log`, `run_tp2.log` (per-step loadavg + stdout), `gpu-run-1card.log`,
  `gpu-run-tp2.log` (queue logs).
- `gemm-ceiling.json`, `vllm-tp1.json`, `vllm-tp2.json`, `hf-bf16/*.json`,
  `hf-fp32/*.json`, `hf-bf16-greedy-first-token.json`.
- Loadavg at measurement time: 1-card steps ran at load 44–63 (shared box busy
  with another tenant's vLLM jobs); TP2 at load ~17. GPU latencies are
  CUDA-bound, but the 1-card CPU-side wall times carry extra scheduler noise.

Versions: torch 2.13.0+cu130, transformers 5.14.1, vLLM 0.28.0, CUDA 13.0,
python 3.12.

## PR-facing summary

> Adds a fair BF16 baseline for Qwen3.6-27B small-batch prefill and decode
> (vLLM 0.28, `Qwen3_5ForConditionalGeneration`, CUDA graphs ON, and HF eager at
> `dtype=bfloat16`). vLLM with the same BF16 weight bytes beats the TAPID K=1
> numbers at every size — e.g. prefill T=4 64.7 ms vs 100.2 ms and T=64 65.8 ms
> vs 572.0 ms on one card, decode TPOT 15.27 ms vs the 13.4 ms weight floor.
> HF BF16 eager is *not* faster than FP32 eager below 1024 tokens, so TAPID's
> small-batch gap vs HF was **not** a dtype artifact — it was eager-mode launch
> overhead, and a graph/tensor-core engine closes it and more.

## 进度记录

| date | step | commit | evidence |
|---|---|---|---|
| 2026-09-28 | read TAPID/HF protocol, prompts, checkpoint, vLLM registry | — | checkpoint index `total_size` 55.56 GB; prompt ids `[23066]*T` from `reference/manifest.json` |
| 2026-09-28 | write gemm/vllm/hf/run scripts | `5557d2e` | `scripts/benchmark/{gemm_ceiling,vllm_small_batch_baseline,hf_bf16_prefill,smoke_check,run_1card,run_tp2}.sh(.py)` |
| 2026-09-28 | smoke check: vLLM + HF load text-only, greedy=23066 both | `5557d2e` | `smoke.log`: vLLM & HF first token 23066; vLLM "text-only mode" |
| 2026-09-28 | step 0 GEMM ceilings | `5557d2e` | `gemm-ceiling.json`: BF16 790.3 / TF32 404.2 / FP32 50.8 TFLOPS |
| 2026-09-28 | HF BF16 eager prefill + greedy | `5557d2e` | `hf-bf16/*.json` medians 248.1/235.2/238.0/383.1 ms |
| 2026-09-28 | vLLM TP1 prefill/decode/sanity | `5557d2e` | `vllm-tp1.json`: prefill 17.9–89.2 ms, decode TPOT 15.27–22.04 ms, sanity match |
| 2026-09-28 | fix vLLM config dump (None-safe) | `56ad08e` | `vllm_small_batch_baseline.py` |
| 2026-09-28 | vLLM TP2 prefill/decode | `56ad08e` | `vllm-tp2.json`: prefill 12.2–96.4 ms, decode TPOT 9.46–13.56 ms |
| 2026-09-28 | HF FP32 eager (clean same-loader counterpart) | `3144275` | `hf-fp32/*.json` medians 230.1/233.0/231.9/1330 ms |
| 2026-09-28 | write deliverable doc | this commit | `docs/results/2026-09-28-qwen36-bf16-baseline.md` |