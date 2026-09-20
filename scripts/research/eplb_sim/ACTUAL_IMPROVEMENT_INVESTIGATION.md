# Measuring the *actual* improvement of TAPID-dedicated EPLB vs vLLM async EPLB (prefill)

**Status:** investigation + recommended plan. No code changed yet.
**Scope question (from the ask):** what is the *fastest credible way* to measure the real
(wall-clock) advantage of TAPID's device-initiated expert sharing over vLLM's async EPLB,
focusing on **prefill**, where redundant (replicated) experts are known to pay off.

---

## TL;DR

1. **What we have today is a simulator, not a measurement.** `eplb_sim/` replays *real*
   DeepSeek-V2-Lite routing traces through an **analytic** cost model
   (`T_gpu = n_active_experts·t_load_us + n_tokens·t_token_us`) and reports an
   `imbalance_ratio`. It already shows TAPID beating EPLB on imbalance — but that is a
   modeled number, and the TAPID help mechanism in `tapid_sim.py` is idealized and tuned.

2. **The fastest credible upgrade is NOT a full engine.** Building TAPID into a real
   inference engine (attention, KV cache, weight loader, decode loop) to race vLLM
   end-to-end is months of Phase-5 work and invites unfair-kernel objections. Instead build
   a **controlled MoE-layer prefill microbenchmark**: hold the FFN kernel and the GPUs
   constant, drive both policies from the *same* real traces, and **measure wall-clock MoE
   time**. This isolates exactly the thing under test — the load-balancing decision — and is
   the honest analogue of the current `step_time_us`.

3. **The win is real but regime-specific.** TAPID wins in **non-stationary / bursty prefill**
   (distribution shift, intra-window hotspots) because it reacts *this step* via P2P, while
   vLLM async EPLB only repartitions every `step_interval` (default **3000** steps) from a
   *past* window. In steady state EPLB ties or beats TAPID. Claim the win only where it
   holds, and say so.

4. **Four concrete deliverables** (detailed below): (A) run the existing sampler to produce
   real prefill traces; (B) a real expert-FFN grouped-GEMM kernel to replace `MatrixSum`;
   (C) a vLLM MoE-only measurement via `benchmarks/kernels/benchmark_moe.py` (+ optional
   engine instrumentation); (D) a measured policy-vs-policy harness reusing the trace and
   placement code we already have.

---

## 1. Where the comparison stands today

### 1.1 The simulator path (`scripts/research/eplb_sim/`)
- **Stage 1 — `sampler.py`**: hooks DeepSeek-V2-Lite's router (`model.layers.{i}.mlp.gate`)
  and records, per prompt, the experts chosen per token per layer for prefill and decode.
  Output is `sampled/*.json`. **This has not been run in-tree** — only the raw prompt sets
  (`data/{coding,gossip,math,history,relationship}.json`, 100 prompts each) are committed;
  `sampled/` is empty.
- **Stage 2 — `simulator.py` (EPLB) and `tapid_sim.py` (TAPID)**: replay traces and emit
  per-step `imbalance_ratio` and a modeled `step_time_us`.
- **Stage 3 — `compare_tapid_eplb.py`**: schedule `coding(150)→gossip(150)→math(150)→
  relationship(50)`, `eplb_interval=400`, `8+1` GPUs, and plot EPLB vs TAPID.

### 1.2 The cost model is already DeepSeek-calibrated
`config.py`: `t_load_us=9.0` ("17.3 MB @ 2 TB/s") and `t_token_us=0.05`
("~17.3 MFLOPs/token"). A DeepSeek-V2-Lite expert FFN is gate `[2048×1408]` + up
`[2048×1408]` + down `[1408×2048]` = `2048·1408·3 ≈ 8.65 M` params = **17.3 MB BF16**, and
one token's FFN is `2·3·2048·1408 ≈ 17.3 MFLOP`. So the model's *units* are real; what is
missing is that `max(gpu_time)` is **computed, not measured**. The whole upgrade is:
**replace that one analytic line with a real kernel time.**

### 1.3 What the current TAPID model gets right and wrong
`tapid_sim.py::HelpManager` is the "help mechanism." Strengths: hysteresis
(`alpha_request`/`alpha_retract`), pending TTL, a finite shared pool, provider idle
retraction — structurally it mirrors `coordinate_daemons.cu`. But it diverges from both
reality and the CUDA daemon in ways that matter for a defensible claim:

| Aspect | `tapid_sim.py` today | CUDA daemon (`coordinate_daemons.cu`) | Realistic prefill |
|---|---|---|---|
| Trigger signal | **GPU total load** vs mean, `alpha_request=1.03` (≈ any GPU above mean) | **per-expert scoreboard occupancy** ≥ `hotspot_sb_threshold` | per-expert token share in *this* batch — known from router output before FFN |
| Helped-expert routing | **exclusive** — *all* tokens go to provider | replica added to `ExpertRouterMap`; DataFeeder splits least-loaded | **split** across {home, provider} replicas |
| Help latency | fixed `help_delay_ms=7.0` | detect + P2P CAS + `cudaMemcpyPeerAsync` + drain | 17.3 MB over NVLink ≈ **40–90 µs**, not 7 ms |
| Tuning | `alpha≈1.0` is tuned to win | threshold-based | must be defensible, not fitted |

Three honest problems: (a) the GPU-total trigger + exclusive routing can **over-help**
(redirect a whole expert when splitting would do), which can flatter *or* hurt TAPID
unpredictably; (b) `alpha_request=1.03` is essentially "help whenever above average" — a
reviewer will read it as tuned; (c) `help_delay=7 ms` is ~100× **pessimistic** vs the actual
P2P copy — good for honesty (TAPID wins despite a handicap) but it should be *stated as*
a deliberate conservative bound, not left unexplained.

**Key prefill insight the model under-uses:** in prefill the entire batch is routed *before*
the experts run, so the per-expert token counts are fully known at the start of the step.
Help can therefore be decided *per step from the router output* — this is the natural,
defensible trigger and it is exactly the device-initiated-channel story (`grand_roadmap.md`:
"all-to-all sizing known before the collective"). The trigger should be **per-(layer,expert)
token share in the current step**, not a tuned GPU-total threshold.

---

## 2. How vLLM async EPLB actually behaves (the thing we must beat)

From vLLM's EPLB ([PR #18343](https://github.com/vllm-project/vllm/pull/18343),
[parallel config](https://docs.vllm.ai/en/latest/api/vllm/config/parallel/),
[EP deployment](https://docs.vllm.ai/en/latest/serving/expert_parallel_deployment/)):

- Collects per-expert load **every forward pass**; rearranges experts every
  `eplb_step_interval` (**default 3000 steps**), using the last `lb_window_size` steps.
- Rearrange = recompute placement (redundant + balanced replicas) and **physically move
  expert weights** across EP ranks over a comms backend (`torch_nccl`/`torch_gloo`/`nixl`/
  `pynccl`); the "async" path stages the shuffle so it does not stall inference.
- It supports **redundant experts** (replicate hot experts onto extra slots) — the same
  lever TAPID uses, but applied **periodically from past statistics**.

**The structural gap we exploit:** vLLM's adaptation granularity is the *rebalance interval*
and its information is a *past window*. A prefill workload that shifts faster than the
interval (topic change; a single skewed large batch) is served by a **stale** placement until
the next rearrange. TAPID reassigns the *current* hot expert within the step via P2P.
Conversely, in a stationary workload vLLM's global LPT placement is excellent and TAPID's
per-step reaction earns little — so **the comparison must be run on non-stationary prefill**
(the existing `PhaseScheduleScenario` already does this).

---

## 3. Recommended approach — a controlled MoE-prefill microbenchmark

**Principle: change one variable.** Same expert-FFN kernel, same GPUs, same real traces;
vary only the placement/rebalancing policy. Report **measured** MoE wall-clock per prefill
step (and its straggler), which is the real version of `step_time_us`.

```
            real DeepSeek-V2-Lite prefill traces  (sampler.py, §4-A)
                                  │
              per-(layer,expert) token counts for each prefill step
                                  │
        ┌─────────────────────────┴──────────────────────────┐
   policy = vLLM-async-EPLB                          policy = TAPID-dynamic-redundancy
   (periodic LPT repartition,                        (fixed primary + per-step replica of
    redundant experts, every                          hot expert via P2P; help_delay added
    eplb_interval; eplb.py)                            as latency; tapid_sim.py logic)
        └─────────────────────────┬──────────────────────────┘
                                  │  per GPU, per layer: list of (expert, n_tokens)
                                  ▼
        REAL grouped-expert-FFN kernel on the GPU  (§4-B)  ──►  measured µs
                                  ▼
        MoE step time = Σ_layers max_gpu( grouped-FFN time )   ◄── replaces the analytic max()
```

Why this is the right call:

- **Fast.** No attention, KV cache, tokenizer, decode loop, or weight-format plumbing. It
  needs one real kernel and the trace/placement code that already exists.
- **Fair.** Identical kernel on both sides ⇒ removes the "vLLM's fused kernel is just better"
  confound and isolates the *load-balancing* contribution — which is the actual claim.
- **Credible.** Validate the kernel's per-expert throughput against vLLM's own
  `benchmark_moe.py` at matched shapes (§4-C) so the measuring instrument is trusted.
- **Continuous with prior work.** It upgrades `step_time_us` from modeled to measured; all
  the scenario/plot tooling in `compare_tapid_eplb.py` is reused unchanged.

What it does **not** prove (state this up front): it does not measure the **dispatch/combine
all-to-all** or vLLM's rearrange comms. That is deliberate — both engines pay all-to-all, so
excluding it isolates balance. A second, optional tier (§4-D) adds the all-to-all and the
TAPID P2P-migration cost to show the *net* effect including comms.

---

## 4. The four missing components (concrete)

### 4-A. Real prefill traces — *smallest lift, do first*
Run the sampler that already exists:
```bash
cd scripts/research/eplb_sim
python main.py sample --model deepseek-ai/DeepSeek-V2-Lite --trust-remote-code \
    --data-dir data --output-dir sampled --max-new-tokens 0   # prefill-only
```
- Needs the model weights + a GPU for the HF forward pass (one-time, offline).
- For the comparison we only need `prefill_result` (per-layer flat expert lists), so decode
  sampling can be skipped to save time.
- Output is reusable forever; the measured harness then needs **no model**, only the JSON.

### 4-B. A real expert FFN to replace `MatrixSum` — *the core kernel work*
Today `models/workerop/common/matrix_sum.cu` is `output = input + expert_head` — a placeholder. The real
DeepSeek expert FFN per token batch `X∈[T,2048]` is:
```
G = X · Wgate        # [T,2048]·[2048,1408] -> [T,1408]
U = X · Wup          # [T,2048]·[2048,1408] -> [T,1408]
H = SiLU(G) ⊙ U      # SwiGLU, elementwise         -> [T,1408]
Y = H · Wdown        # [T,1408]·[1408,2048]        -> [T,2048]
```
Two implementation routes — **pick the route by goal**:

- **Route 1 (recommended for the comparison): standalone grouped-GEMM bench.** A small CUDA
  or PyTorch/CUTLASS harness that, given a GPU's assigned `[(expert, n_tokens), ...]` for a
  layer, runs the three GEMMs + SwiGLU per expert (a *grouped* / batched GEMM) and times it
  with CUDA events. This is exactly what vLLM's fused MoE does internally and is all the
  measured harness needs. ~1 file; no daemon, no `WeightPool`, no `ModelConfig`. Reuse
  `models/workerop/common/gemm.cu` + a new `swiglu` kernel, or call cuBLAS/CUTLASS grouped GEMM for a
  stronger (and fairer) baseline.
- **Route 2 (for the real engine, later): wire FFN into the daemon.** Needs Phase 5.0-C
  (`Job.secondary_input` for the up/gate pair), 5.1-B (`FuncType::SwiGLU`), and the
  `WeightPool`/`ModelConfig` so experts aren't forced into the `8192×8192` `MATRIX_BYTES`
  mold (current `config.cuh` is square-8192, *not* DeepSeek shape). This is the right
  long-term path (GOVERNANCE Phase 5.1) but is **not on the critical path** for the
  comparison.

> Recommendation: **Route 1** for the win measurement now; Route 2 as the Phase-5 follow-up.
> Implement the SwiGLU FFN once and share it between the bench harness and the eventual
> daemon kernel so the numbers stay comparable.

### 4-C. MoE-only measurement from vLLM — *the trust anchor*
Three options, in increasing realism/effort:
1. **`benchmarks/kernels/benchmark_moe.py`**
   ([source](https://github.com/vllm-project/vllm/blob/main/benchmarks/kernels/benchmark_moe.py)):
   times vLLM's fused MoE kernel directly for `--model deepseek-ai/DeepSeek-V2-Lite` across
   batch sizes. **Use this to validate 4-B** — our per-expert grouped-GEMM µs should land
   within a sane factor of vLLM's fused kernel; if it is wildly faster, our kernel is unfair
   and the win is an artifact.
2. **Engine instrumentation (headline realism):** run the real engine with EP + EPLB enabled
   and wrap the MoE module forward in CUDA-event timers (or `torch.profiler` filtered to
   `fused_moe` / all-to-all ops) on a prefill-heavy
   [`vllm bench latency`](https://docs.vllm.ai/en/latest/cli/bench/latency/) run. Gives MoE
   layer time *including* dispatch/combine and EPLB effects on a real deployment.
3. **Nsight Systems** trace of the same run, summing MoE/all-to-all kernel durations — the
   ground-truth cross-check for option 2.

> Recommendation: **(1) is mandatory** (cheap, validates our instrument). **(2) is the
> credibility headline** if we have a multi-GPU box with vLLM EP; if not, the controlled
> harness (§3) + (1) still stands as a fair isolated claim.

### 4-D. Measured policy-vs-policy harness — *ties it together*
Extend `compare_tapid_eplb.py` so that, instead of (or alongside) the analytic
`step_time_us`, each prefill step emits a **measured** MoE time:
- Reuse `EPLBStrategy` + `EPLBManager` (vLLM-style periodic LPT + redundancy) for the EPLB
  policy and `HelpManager` for the TAPID policy — both already produce, per layer per GPU,
  the set of `(expert, n_tokens)`.
- Feed that to the 4-B kernel, time it, and record measured straggler/step time.
- **Optional tier-2:** add all-to-all dispatch/combine time (same for both) and TAPID's
  one-off P2P migration cost (17.3 MB ≈ 40–90 µs amortized over the help's active window) to
  report the *net* delta including comms.

Headline metric: **prefill MoE wall-clock speedup = EPLB_step_ms / TAPID_step_ms**, per
batch, across the non-stationary schedule, with the topic-shift region called out.

---

## 5. Improving the TAPID help mechanism for realism (the §1.3 fixes)

To make the TAPID side both more realistic *and* more defensible:

1. **Trigger on per-(layer,expert) token share in the current step**, not GPU-total load.
   Replace `alpha_request·mean_total` (GPU level) with: expert is "hot" if its token count on
   its busiest GPU exceeds the per-expert fair share by a factor `> τ` (e.g. τ=2). This
   matches the CUDA `hotspot_sb_threshold` semantics and is justified by the router output
   being known pre-FFN in prefill.
2. **Split, don't seize.** Helped expert gets a *replica*; route its tokens least-loaded
   across {home, provider(s)} (the `compute_loads` redundancy path) instead of exclusive
   redirect. This is what the `ExpertRouterMap` + DataFeeder actually do and avoids the
   over-help artifact.
3. **Ground `help_delay` in physics, keep it conservative.** Use the real P2P copy
   (≈40–90 µs for a 17.3 MB expert over NVLink) as the optimistic bound and keep a larger
   value (e.g. 1 ms) as the *stated conservative* bound covering detect+negotiate+drain; show
   the result is robust across that range (sensitivity sweep), so the win does not hinge on a
   tuned 7 ms.
4. **Reconcile sim ↔ CUDA daemon.** Document that `tapid_sim.py` models the *steady-state
   routing effect* of the daemon's `CoordRequester/Provider` loop; the daemon's state machine
   (CR_PENDING→…→CR_FULFILLED) is the latency `help_delay` stands in for. Keeping the trigger
   semantics aligned (per-expert hotspot) makes the sim a faithful proxy rather than a
   separate, tuned heuristic.

These changes make TAPID *less* aggressive than today's `alpha=1.03` exclusive model, which
is the point: a win that survives a conservative, physically-grounded help model is the one
worth publishing.

---

## 6. Where we win, where we don't (threats to validity)

**We win when:**
- Prefill batches are large (the `t_token` term dominates `t_load`, so splitting a hot expert
  across replicas gives near-linear straggler relief).
- The workload is **non-stationary faster than `eplb_interval`** (topic shift, bursty
  hotspots) → vLLM serves stale placement; TAPID reacts this step.
- A few experts carry a disproportionate token share (real MoE routing is skewed — confirm
  from the §4-A traces; if traces are near-uniform there is little to win and we must say so).

**We do not win (be honest):**
- Stationary prefill where vLLM's periodic global LPT + redundancy is already near-optimal.
- Decode (tiny per-step token counts → `t_load` dominates → an extra replica *adds* a weight
  load without splitting enough tokens to pay for it). This is **why the ask scopes to
  prefill**, and the harness should hard-exclude decode from the headline.
- If our FFN kernel is faster than vLLM's fused kernel, the "win" is a kernel artifact, not a
  balance win — §4-C guards against this.
- TAPID also pays migration comms; tier-2 (§4-D) must show the win survives including it.

**Strongest single experiment:** measured prefill MoE step time, controlled kernel, on the
non-stationary `PhaseScheduleScenario`, EPLB(`interval=3000`, redundancy=1) vs TAPID(per-step
hotspot replica, `help_delay` swept 90 µs→1 ms), with the kernel validated against
`benchmark_moe.py`. Report the per-batch speedup curve and the topic-shift transient where
EPLB lags.

---

## 7. Suggested execution order (fastest path to a number)

1. **4-A** run sampler → real prefill traces committed to `sampled/` *(hours; needs a GPU +
   the checkpoint once)*.
2. **4-B Route 1** SwiGLU expert FFN grouped-GEMM bench (CUTLASS/cuBLAS grouped GEMM is the
   fairest, fastest-to-correct option) *(1–2 days)*.
3. **4-C option 1** run `benchmark_moe.py` for DeepSeek-V2-Lite, validate 4-B per-expert µs
   *(hours)*.
4. **5** tighten the TAPID help model (per-expert trigger, split routing, physical
   `help_delay`) in `tapid_sim.py` *(1 day)*.
5. **4-D** wire measured kernel times into `compare_tapid_eplb.py`; produce the prefill
   speedup curve over the non-stationary schedule *(1–2 days)*.
6. *(optional)* **4-C option 2** real-engine EPLB instrumentation for the headline realism
   number; **4-D tier-2** add comms costs.

Phase-5 Route-2 (FFN in the daemon, `WeightPool`/`ModelConfig`/`secondary_input`) follows the
existing GOVERNANCE plan and is the path to a *full* engine comparison later — not required
for the isolated prefill MoE win.

---

## Sources
- vLLM EPLB: [PR #18343](https://github.com/vllm-project/vllm/pull/18343),
  [parallel config](https://docs.vllm.ai/en/latest/api/vllm/config/parallel/),
  [Expert Parallel Deployment](https://docs.vllm.ai/en/latest/serving/expert_parallel_deployment/)
- vLLM MoE benchmarking:
  [`benchmark_moe.py`](https://github.com/vllm-project/vllm/blob/main/benchmarks/kernels/benchmark_moe.py),
  [`vllm bench latency`](https://docs.vllm.ai/en/latest/cli/bench/latency/),
  [Fused MoE kernel features](https://docs.vllm.ai/en/latest/design/moe_kernel_features/)
- DeepSeek-V2-Lite config:
  [HF model card](https://huggingface.co/deepseek-ai/DeepSeek-V2-Lite)
  (hidden 2048, moe_intermediate 1408, 64 routed experts, top_k 6, 2 shared, 27 layers)
- In-tree: `scripts/research/eplb_sim/{config,eplb,simulator,tapid_sim,compare_tapid_eplb}.py`,
  `models/workerop/common/matrix_sum.cu`, `src/core/device_side/daemon/coordinate_daemons.cu`, `include/core/shared/config.cuh`,
  `doc/phase5_engine/GOVERNANCE.md`, `doc/grand_roadmap.md`.
</content>
</invoke>
