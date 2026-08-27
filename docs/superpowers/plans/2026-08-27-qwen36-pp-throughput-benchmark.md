# Qwen3.6 PP Throughput Benchmark Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Produce reproducible serial-latency and concurrent-throughput results for 64- and 1024-token real-weight Qwen3.6-27B 32+32 PP.

**Architecture:** Add a focused Python runner beside the existing real-weight PP runner. Reuse its canonical checkpoint validation and per-device weight binding helpers, keep one Session alive, and emit one auditable JSON artifact.

**Tech Stack:** Python, PyTorch, safetensors, TAPID pyshim, CUDA on two L20 GPUs.

---

### Task 1: Benchmark contracts

**Files:**
- Create: `tests/tools/qwen36_real_weights/test_qwen36_pp_benchmark.py`
- Create: `tests/tools/qwen36_real_weights/qwen36_pp_2card_benchmark.py`

- [ ] Add unit tests for percentile calculation, serial summary, concurrent-wave summary, distinct request IDs, and rejection of batch counts outside `1..N_TOKEN_BUFFER`.
- [ ] Run the new test and confirm it fails because the benchmark module is absent.
- [ ] Implement pure summary helpers and argument validation, then rerun until green.

### Task 2: Single-session runner

**Files:**
- Create: `tests/tools/qwen36_real_weights/qwen36_pp_2card_benchmark.py`
- Reuse: `tests/tools/qwen36_real_weights/qwen36_pp_2card_full.py`

- [ ] Load 64/1024 reference tensors and validate their shapes.
- [ ] Open `Session([gpu0, gpu1], synthetic_experts=False)`, bind the two weight halves once, launch, and install `production_pp_2card_pipeline` once.
- [ ] For each token length, execute one warmup and three serial measurements.
- [ ] Execute concurrent waves for batch counts 2, 4, 8, and 15; timestamp each submit and fetch and retain the first output for correctness comparison.
- [ ] Serialize raw timings, summaries, checkpoint hash, and placement to the requested output JSON.

### Task 3: Node execution and verification

**Files:**
- Create: `/home/jylong/qwen36-pp-benchmark/results.json` on `gpu_l20`

- [ ] Copy the pinned 64- and 1024-token reference artifacts from `gpu_node` to `/home/jylong/qwen36-reference`.
- [ ] Build the pyshim and run the unit tests.
- [ ] Run the benchmark in the existing NVIDIA PyTorch container with `/models` mounted read-only.
- [ ] Confirm every configuration passes shape and reference checks, then report serial mean latency, concurrent tokens/s, per-batch latency, and latency ratio.
