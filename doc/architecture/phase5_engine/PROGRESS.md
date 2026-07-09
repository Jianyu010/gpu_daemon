# Phase 5 — Engine (progress)

Full multi-layer transformer inference, prefill-first. Targets: Qwen3.6-35B-A3B (debug),
Qwen3.5-122B-A10B (main). Block-by-block; each block testable before the next.

## Sub-phase status

| Sub-phase | Scope | State |
|-----------|-------|-------|
| 5a | Runtime spine (DataBlock, Pipeline, SOP, WorkerOp ABI, RequestOP/GrantOP, SDK/API) plus close-out test/docs | **runtime spine complete; Step 6.5 local-flavor source/build verified; GPU run pending a free L20X-4 window** |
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
| 6.5 | Thorough SDK + runtime test procedure | 1-6 | implementation landed for local-flavor first slice; source/docker/remote build verified; GPU T3/T5/T6 pending L20X-4 memory window |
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

Run the Step 6.5 GPU procedure when L20X-4 has a free 3-GPU memory window, then close the remaining follow-up slices:

- T3 local inference, T5 coordination+inference, and T6 stream/perf GPU assertions;
- T4 cross-device `load_model` / `feed` / `gather` flavor;
- deferred `WeightedProject` / `WeightPool` and `SOP_PINNED_MULTI_FIRING` coverage;
- official TAPID tutorial/reference backlog fed by verified Step-6.5 workflow evidence.
