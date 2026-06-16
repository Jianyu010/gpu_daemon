# Direct TAPID vs vLLM MoE-prefill comparison — execution plan

**Decisions (2026-06-16):** scope = **MoE layer now**, full-model later · vLLM side = **full
engine with EP+EPLB, instrumented** · weights = **real DeepSeek-V2-Lite** · runs execute on the
**Node_H200/L20X box** (I build here, you run there). Simulator (`eplb_sim/`) is retained for
**strategy design only** (e.g. the decode finding: decode is HBM-bandwidth-bound, so balance the
*count* of activated experts by replicating **cold** experts; splitting **hot** experts only pays
in prefill where `t_token·n_tok` dominates). It is **not** the headline number anymore.

---

## 0. The claim and the fair scope

> On real GPUs, TAPID's device-initiated dynamic expert replication reduces **prefill MoE-layer
> wall-clock** under non-stationary load versus vLLM's async EPLB (periodic repartition).

Common denominator both systems can be measured on = **the MoE layer**, given an identical
token→expert routing on the same GPUs with the same expert shapes/dtype/weights.

- **vLLM**: runs full DeepSeek-V2-Lite (EP + async EPLB). We time only its MoE module and
  capture its routings.
- **TAPID**: runs only the MoE layer (it has no attention/KV yet — that's full-model, later).
  It replays the *exact same routings* vLLM produced.

This is a direct measurement of both real systems, not a simulation. The traces are the *input
workload* (recorded once), not a model of execution.

---

## 1. Fairness protocol (the part that makes or breaks credibility)

1. **Single source of routings.** Capture per-(layer, step) token→expert assignments from the
   *same* instrumented vLLM prefill run that we time. Both systems then consume identical
   routings → any time difference is the balancing policy + execution, nothing else.
2. **Identical expert shapes & dtype.** DeepSeek-V2-Lite: `d_model=2048`, `d_ffn=1408`,
   `n_routed_experts=64`, `top_k=6`, 2 shared experts, MoE layers 1–26. Match dtype (BF16) on
   both sides; if TAPID's first kernel is F32, run vLLM F32 too (or convert and state it).
3. **Same GPUs / same EP width.** Same physical cards, same number of EP ranks. Record NVLink
   topology (P2P matters for TAPID migration and vLLM all-to-all).
4. **Same redundancy budget.** vLLM EPLB `redundancy` (extra replica slots) = TAPID shared-pool
   capacity. Neither side gets free HBM the other lacks.
5. **What's included in "MoE-layer time".** Define explicitly and apply to both:
   - **Tier 1 (compute-only):** grouped expert GEMMs + SwiGLU. Isolates pure balance.
   - **Tier 2 (realistic):** + dispatch/combine all-to-all (vLLM) ≈ TAPID's token routing, and
     TAPID's one-off P2P migration cost amortized over the help's active window. Report both.
6. **Non-stationary workload.** Use the topic schedule (`coding→gossip→math→relationship`) so
   the distribution shifts faster than vLLM's `eplb_step_interval`. Also report a stationary
   control (single topic) where we expect a **tie** — reporting the tie is what makes the win
   believable.

---

## 2. vLLM side — measurement + routing capture (`vllm_moe_probe.py`)

One script, runnable on the node, produces three artifacts:

- `sampled/<topic>.json` — per-prompt prefill routings (`prefill_result[layer] = [expert ids]`),
  format-compatible with the existing `eplb_sim` loaders and with TAPID's replay driver.
- `results/vllm_moe_times.json` — per-layer MoE-module wall-clock (CUDA events) per prefill step,
  with EP/EPLB config and the active topic.
- `results/vllm_run_meta.json` — model/config/topology/dtype/EPLB settings for reproducibility.

**How:** load DeepSeek-V2-Lite with expert parallel + EPLB enabled; register forward
pre/post hooks (CUDA events) on each `model.layers.{i}.mlp` to time the MoE module, and capture
the router output (`mlp.gate`) for routings; drive prefill over the prompt sets per topic.
Limitations to validate on-node: multi-process EP hooking, and that fused-MoE timing via module
hooks matches an Nsight cross-check. Fallback: `torch.profiler` filtered to `fused_moe`/all-to-all
ops, and `benchmarks/kernels/benchmark_moe.py` to sanity-check kernel cost. (Profiler/Nsight are
the ground-truth cross-check; module-hook CUDA events are the convenient primary.)

---

## 3. TAPID side — minimal real MoE-prefill path

Build a scoped slice of Phase 5 (not the full WeightPool refactor):

- **3-A. Expert FFN kernel** (`FuncType::ExpertFFN` or composed Gemm+SwiGLU): per token tile and
  one expert's `{Wgate[2048,1408], Wup[2048,1408], Wdown[1408,2048]}`, compute
  `Y = (SiLU(X·Wgate) ⊙ (X·Wup)) · Wdown`. Replaces the `MatrixSum` placeholder. Ship with a
  numpy/CPU reference test (`tests/test_expert_ffn_ref.py`) so correctness is checkable on-node.
- **3-B. DeepSeek MoE dims**: a scoped `ModelConfig`-style header (d_model, d_ffn, n_experts,
  top_k) instead of square-`8192` `config.cuh`. Expert weight slot = gate‖up‖down concatenated
  so the existing per-expert lookup (`ExpertMapLocal`) still works, with non-square strides.
- **3-C. Expert weight loader**: scoped safetensors reader for the routed-expert tensors of the
  chosen MoE layer(s) (BF16→F32 on load if needed). Host-side; fills the expert weight region.
- **3-D. MoE-step replay driver**: read `sampled/` routings; per prefill step, group tokens by
  expert and submit one `TokenInBuffer` per (expert, owning GPU) via the existing
  DataFeeder/`ExpertRouterMap`; the **real** `CoordRequester/Provider` help system reacts to
  hotspots; time the step with on-device/host CUDA events. Emits `results/tapid_moe_times.json`.
- **3-E. TAPID placement = primary + dynamic redundancy**, help triggered per-expert on the
  current step's token share (matches `coordinate_daemons.cu` hotspot semantics), replica routing
  = split least-loaded across {home, provider} (not exclusive). `help_delay` is *real* here (P2P
  copy), not a parameter.

> The help mechanism itself already exists and is real (`coordinate_daemons.cu`); 3-A/3-B/3-C/3-D
> are what's needed to make it execute a real MoE FFN.

---

## 4. Comparison + reporting (`compare_direct.py`)

- Align `vllm_moe_times.json` and `tapid_moe_times.json` by (batch, step, layer) over the same
  routings; compute per-step **prefill MoE speedup = vLLM_ms / TAPID_ms**.
- Plots: speedup vs batch over the non-stationary schedule, with the topic-shift transients and
  vLLM's `eplb_step_interval` rebalance points annotated; stationary control alongside.
- Report Tier-1 and Tier-2 separately; report the stationary tie honestly.

---

## 5. Build order (each step independently runnable on the node)

1. **`vllm_moe_probe.py`** — vLLM MoE times + matched routings. *(pure Python; first, de-risks
   fairness and yields the vLLM headline immediately)*
2. **3-A expert FFN kernel + CPU reference test** — the one unavoidable kernel. *(compile+test on
   node)*
3. **3-B/3-C dims + expert weight loader** — real DeepSeek experts resident in TAPID.
4. **3-D/3-E MoE replay driver + dynamic-redundancy placement** — run the real daemon over the
   captured routings, timed.
5. **`compare_direct.py`** — align, speedup curves, Tier-1/Tier-2, stationary control.
6. *(stretch)* full-model end-to-end once TAPID attention/KV exist (Phase 5.3/5.5).

---

## Sources
- vLLM EPLB: [PR #18343](https://github.com/vllm-project/vllm/pull/18343),
  [parallel config](https://docs.vllm.ai/en/latest/api/vllm/config/parallel/),
  [EP deployment](https://docs.vllm.ai/en/latest/serving/expert_parallel_deployment/)
- vLLM MoE bench: [`benchmark_moe.py`](https://github.com/vllm-project/vllm/blob/main/benchmarks/kernels/benchmark_moe.py),
  [`vllm bench latency`](https://docs.vllm.ai/en/latest/cli/bench/latency/)
- DeepSeek-V2-Lite: [HF model card](https://huggingface.co/deepseek-ai/DeepSeek-V2-Lite)
</content>
