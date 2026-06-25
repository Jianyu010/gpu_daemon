# vLLM Comparison Plan Outline

## Goal

Prepare the vLLM side of the TAPID vs vLLM EPLB comparison. After the milestone reset, this is
carry-forward benchmark scaffolding, not the July 31 acceptance target.

The target evidence remains a reproducible GPU-side baseline for MoE-heavy prefill under skewed routing
load, with enough metadata and traces for TAPID replay or TAPID-native MoE comparison. The serious
comparison should resume after the TAPID-native MoE layer exists on the Phase 5a registry spine.

This milestone is about EPLB mechanism evidence, not a claim that TAPID full serving already beats vLLM full serving.

DeepSeek-V2-Lite is no longer an active comparison target. Any existing DeepSeek-based EPLB scripts are scaffolding/reference only; new probes, traces, and evidence should target the newer Qwen MoE models below.

## Server Convention

- Prefer host `L20X-4` for GPU tests. Use host `Node_H200` only as the fallback server.
- Build and run project work under `/home/jylong`, not `/root/jylong` or any `/root/...` project path.
- Treat older MnemonicOS notes that point to `/root/jylong` as stale unless re-confirmed by the user.
- Before any remote run, check GPU availability and avoid killing other users' processes.
- Record the actual GPU model and topology at run time; previous memory says the `Node_H200` alias may report L20X GPUs.

## Scope

### Primary target

- Model: `Qwen/Qwen3.5-122B-A10B`
- Workload: prefill-heavy MoE routing with balanced, mild-skew, and heavy-skew cases
- Baseline: vLLM with expert parallelism and EPLB enabled where supported
- Metrics: MoE-layer wall time, prefill latency, throughput, GPU utilization, EPLB configuration, routing distribution

### Debug target

- Model: `Qwen/Qwen3.6-35B-A3B`
- Purpose: faster environment validation, hook validation, trace format validation, and early comparison dry runs

## Artifacts

- `environment_probe_2026-06-16.md`: first light probe of `L20X-4` and `Node_H200`, including raw log locations and blockers.
- `vllm_run_meta.json`: vLLM version, model, dtype, EP/EPLB flags, GPU names, topology, CUDA version, command line
- `vllm_moe_times.json`: per-layer MoE timing records classified as prefill or decode
- routing trace files: per request or per batch token-to-expert assignments
- raw logs: stdout/stderr, profiler excerpts, and failed flag attempts
- comparison notes: what is full vLLM serving, what is MoE-module timing, and what is replay-level comparison

## Work Plan

1. Environment inventory
   - Start with `L20X-4`; fall back to `Node_H200` only if needed.
   - Confirm project path under `/home/jylong`, CUDA path, vLLM install location, and model cache.
   - Capture `nvidia-smi`, GPU topology, CUDA version, Python version, and vLLM version.
   - Confirm the current vLLM EPLB flag names for the installed version.

2. Probe hardening
   - Adapt `scripts/eplb_sim/vllm_moe_probe.py` for Qwen MoE module discovery.
   - Emit a hook coverage report listing matched layer names and module classes.
   - Keep defensive fallback paths for changed vLLM internals.

3. Routing capture
   - Prefer same-run router capture from vLLM if the installed internals allow it safely.
   - Fall back to an HF-side sampler using the same checkpoint and prompt sets.
   - Normalize traces into a TAPID-consumable schema.

4. Benchmark matrix
   - Run Qwen3.6 first for a low-cost smoke test.
   - Run Qwen3.5 once the probe and trace format are validated.
   - Cover stationary control plus non-stationary topic shifts.
   - Sweep batch sizes conservatively, starting with small batches before scaling.

5. Cross-checks
   - Compare CUDA-event module hook times with `torch.profiler` or Nsight on a small run.
   - Check whether EPLB is actually active by inspecting config, logs, and any exposed rebalance counters.
   - Confirm stationary-control results do not fabricate a TAPID win where EPLB should be stable.

6. Handoff to TAPID comparison
   - Provide routing traces and timing metadata to the TAPID replay/native MoE side.
   - Align comparison by model, dtype, GPU count, redundancy budget, prompt schedule, and batch shape.
   - Report mechanism-level speedup separately from full-engine serving numbers.

## Open Questions

- Which vLLM commit/version should be frozen for the evidence pack?
- Should the first serious Qwen3.5 run use the exact production dtype, or should we keep an F32/BF16 pair for TAPID kernel parity?
