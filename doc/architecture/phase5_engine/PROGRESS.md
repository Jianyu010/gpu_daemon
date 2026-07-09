# Phase 5 — Engine (progress)

Full multi-layer transformer inference, prefill-first. Targets: Qwen3.6-35B-A3B (debug),
Qwen3.5-122B-A10B (main). Block-by-block; each block testable before the next.

## Sub-phase status

| Sub-phase | Scope | State |
|-----------|-------|-------|
| 5a | Runtime spine (DataBlock, Pipeline, SOP, WorkerOp ABI, RequestOP/GrantOP, SDK/API) plus close-out test/docs | **runtime spine complete; Step 6.5 local-flavor source/build/GPU verified on L20X-4 (30/30 PASS)** |
| 5b | Attention / MoE realization work on top of the 5a substrate | not started |
| 5c | Precision (FP32→BF16/FP16) | not started |

## 5a step status

Steps are ordered so each depends at most on previous steps and is fully testable when done.
Detail per step in `phase5a/PROGRESS_step<N>_*.md`.

| Step | Name | Depends on | State |
|------|------|-----------|-------|
| 1 | Data substrate | — | landed; see `phase5a/PROGRESS_step1_data_substrate.md` |
| 2 | Pipeline (program) | 1 | landed; see `phase5a/PROGRESS_step2_pipeline.md` |
| 3 | SOP (per-node-kind procedure) | 1, 2 | landed; see `phase5a/PROGRESS_step3_sop.md` |
| 4 | WorkerOp ABI (FFN first client) | 1, 3 | landed; see `phase5a/PROGRESS_step4_workerop_abi.md` |
| 4.5 | Two-wheel E2E + movement gate-zero | 4 | GPU-verified; see `phase5a/PROGRESS_step4p5_two_wheel_e2e.md` |
| 5 | RequestOP + GrantOP (control-plane registries) | 4 | landed; see `phase5a/PROGRESS_step5_coordop.md` |
| 6 | SDKs and APIs | 3, 4, 5 | source-landed in current checkout; see `phase5a/PROGRESS_step6_sdk_n_apis.md` |
| 6.5 | Thorough SDK + runtime test procedure | 1-6 | local-flavor first slice landed and GPU-verified (30/30 PASS); T4 cross-device flavor remains deferred follow-up |
| ~~7~~ | ~~Channel~~ → **dissolved** (2026-06-26) | — | `PeerWrite` primitive → Step-5 revision (substrate-owned); demo → 5a freeze gate. See [phase5a/DESIGN_step7_channel.md](phase5a/DESIGN_step7_channel.md) |
| ~~8~~ | ~~Dispatch / Aggregate / Combine~~ → **moved to 5b** (2026-06-26) | frozen 5a | [phase5b/DESIGN_moe_dispatch_combine.md](phase5b/DESIGN_moe_dispatch_combine.md) |

(**Reorg 2026-06-26:** phase 5a = core substrate only = **Steps 1–6** (three wheels + SDK/API). The old
channel branch dissolved — its `PeerWrite` substrate primitive folds into the Step-5 coordination
revision, its demo into the 5a freeze gate. The old dispatch/aggregate/combine branch moved to **5b**
as an LLM-inference component. Earlier taxonomy (2026-06-25) called this an 8-step tree; superseded.
The authoritative evidence lives in the step-local `PROGRESS_step*.md` files; this file is the parent
status index only.)

## Done before 5a (inputs)

- `ExpertFFN` cores `GateUpSwiGLUTile` + `DownTile` (F32, runtime dims) — verified vs numpy golden
  (max err 1.7e-16). `make expert-ffn-test`.
- numpy golden for the full MoE layer (`scripts/eplb_sim/ffn_reference.py`).
- MoE-layer compute design ([DESIGN_moe_layer.md](DESIGN_moe_layer.md)).

## Next action

**5a is closed. Enter 5b real-model-first** — see
[phase5b/ENTRY_CHECKLIST.md](phase5b/ENTRY_CHECKLIST.md). Rather than polish hypothetical substrate,
build against real Qwen3.6-35B-A3B weights and let the model expose gaps. The three Step-6.5
carry-forwards are front-loaded onto the 5b critical path (not deferred indefinitely):

- **C1 real weights** (WeightPool/`DenseWeight`) → 5b.0 bootstrap (hard prerequisite);
- **C2 cross-device via facade** (Step-6.5 T4) → 5b.2 first TP/EP shard through `load_model`;
- **C3 fence stress test** (Step-7 design law) → 5b.4 under real MoE all-to-all.

Deferred `SOP_PINNED_MULTI_FIRING` and the official TAPID tutorial backlog ride their first real 5b
clients (5b.3 / post-5b.5).
