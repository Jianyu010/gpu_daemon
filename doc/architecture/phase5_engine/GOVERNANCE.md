# Phase 5 — Engine (governance)

**Goal:** TAPID runs **full transformer inference, multiple layers**, prefill-first — not a single
MoE layer. Target models (model-neutral core; differences absorbed by adapter/manifest, never
hardcoded into runtime):

- **Qwen3.6-35B-A3B** — early bring-up / debug / HF oracle.
- **Qwen3.5-122B-A10B** — main EP/EPLB evidence model.

Phase 5 is the engine; the name does not change. We build it **block by block**, each block fully
testable on its own before the next.

## Sub-phases

| Sub-phase | Scope | State |
|-----------|-------|-------|
| **5a** | **Runtime spine** — the abstractions that let many SOPs + a layer loop run over one scheduler core: unified DataBlock pool, Pipeline (program), SOP (per-class procedure), WorkerOp ABI, Channel (device↔device comms), Dispatch/Combine batching. | active |
| **5b** | **Attention layer** — RMSNorm, RoPE, attention, KV (prefill). Built as SOPs + WorkerOps on the 5a spine. | not started |
| **5c** | **Precision** — FP32 → BF16/FP16 correctness matrix and tolerance policy. | not started |

The existing MoE-layer compute design ([DESIGN_moe_layer.md](DESIGN_moe_layer.md)) and the standalone
`ExpertFFN` kernels (`src/kernels/expert_ffn.cu`) are inputs to 5a step 4 (WorkerOp ABI) — the FFN is
the ABI's first client.

## Governing principle

The proven scheduler core — `JobIssuer → JobQueue → WaitList → ScoreBoardWatcher`, and the
invariant **one Job = one independent tile** — is **not rewritten**. 5a generalizes the structures
*around* it (buffers, program, op registry, comms) so that building a new model = registering SOPs +
a Pipeline graph, never editing the scheduler. This is the "develop **around** TAPID, not inside it"
SDK boundary.

## Scope control

- 5a is prefill-first. Decode / KV-cache lifetime / continuous batching are **deferred** (the
  DataBlock `BackRoute` sidecar reserves the field for KV location; not wired in 5a).
- Pipeline-parallel buffer accounting is **out of scope for 5a**; EP (expert parallel) only.
- Core stays model-neutral. Qwen3.6 vs Qwen3.5 differences go to adapter/manifest.

See [phase5a/OVERVIEW.md](phase5a/OVERVIEW.md) for the spine architecture and the step DAG.
Progress: [PROGRESS.md](PROGRESS.md).
