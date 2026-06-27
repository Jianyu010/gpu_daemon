# Phase 5 — Engine (progress)

Full multi-layer transformer inference, prefill-first. Targets: Qwen3.6-35B-A3B (debug),
Qwen3.5-122B-A10B (main). Block-by-block; each block testable before the next.

## Sub-phase status

| Sub-phase | Scope | State |
|-----------|-------|-------|
| 5a | Runtime spine (DataBlock, Pipeline, SOP, WorkerOp ABI, CoordOp, SDK, Channel, Dispatch/Combine) | **in progress** |
| 5b | Attention layer | not started |
| 5c | Precision (FP32→BF16/FP16) | not started |

## 5a step status

Steps are ordered so each depends at most on previous steps and is fully testable when done.
Detail per step in `phase5a/PROGRESS_step<N>_*.md`.

| Step | Name | Depends on | State |
|------|------|-----------|-------|
| 1 | Data substrate | — | **unfinished** (ContribCount ABI pending — see Next action) |
| 2 | Pipeline (program) | 1 | design in progress |
| 3 | SOP (per-node-kind procedure) | 1, 2 | design captured |
| 4 | WorkerOp ABI (FFN first client) | 1, 3 | design captured |
| 5 | CoordOp (control-plane registry) | 4 | design captured |
| 6 | SDK (macro-registered drop-in registries) | 3, 4, 5 | design captured |
| ~~7~~ | ~~Channel~~ → **dissolved** (2026-06-26) | — | `PeerWrite` primitive → Step-5 revision (substrate-owned); demo → 5a freeze gate. See [phase5a/DESIGN_step7_channel.md](phase5a/DESIGN_step7_channel.md) |
| ~~8~~ | ~~Dispatch / Aggregate / Combine~~ → **moved to 5b** (2026-06-26) | frozen 5a | [phase5b/DESIGN_moe_dispatch_combine.md](phase5b/DESIGN_moe_dispatch_combine.md) |

(**Reorg 2026-06-26:** phase 5a = core substrate only = **Steps 1–6** (three wheels + SDK). The old
Step 7 *Channel* dissolved — its `PeerWrite` substrate primitive folds into the Step-5 coordination
revision, its demo into the 5a freeze gate. The old Step 8 *Dispatch/Aggregate/Combine* moved to **5b**
as an LLM-inference component. Earlier taxonomy (2026-06-25) called this an 8-step tree; superseded.
"design captured" = a DESIGN doc exists; **no step is coded yet** — coding is paused docs-first.)

## Done before 5a (inputs)

- `ExpertFFN` cores `GateUpSwiGLUTile` + `DownTile` (F32, runtime dims) — verified vs numpy golden
  (max err 1.7e-16). `make expert-ffn-test`.
- numpy golden for the full MoE layer (`scripts/eplb_sim/ffn_reference.py`).
- MoE-layer compute design ([DESIGN_moe_layer.md](DESIGN_moe_layer.md)).

## Next action

**Docs-first (decided 2026-06-25):** finish the **Steps 1–6 design/implement docs** to satisfaction
**before any further coding** (doc patches are cheaper than coded-path patches). Step 1 is **unfinished**
until the reserved `ContribCount` ABI (D1.15) lands inert in code. Once the Step 1–6 doc layer is frozen,
the first code is the bring-up vertical slice (pipeline + identity SOP + identity WorkerOp), per
[phase5a/DESIGN_step2_pipeline.md](phase5a/DESIGN_step2_pipeline.md) D2.16.
