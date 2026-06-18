# Phase 5 — Engine (progress)

Full multi-layer transformer inference, prefill-first. Targets: Qwen3.6-35B-A3B (debug),
Qwen3.5-122B-A10B (main). Block-by-block; each block testable before the next.

## Sub-phase status

| Sub-phase | Scope | State |
|-----------|-------|-------|
| 5a | Runtime spine (DataBlock, Pipeline, SOP, WorkerOp ABI, Channel, Dispatch/Combine) | **in progress** |
| 5b | Attention layer | not started |
| 5c | Precision (FP32→BF16/FP16) | not started |

## 5a step status

Steps are ordered so each depends at most on previous steps and is fully testable when done.
Detail per step in `phase5a/PROGRESS_step<N>_*.md`.

| Step | Name | Depends on | State |
|------|------|-----------|-------|
| 1 | Data substrate | — | **not started** |
| 2 | Pipeline (program) | 1 | not started |
| 3 | SOP (per-class procedure) | 1, 2 | not started |
| 4 | WorkerOp ABI (FFN first client) | 1, 3 | not started |
| 5 | Channel (worker-direct-write comms) | 1, 4 | not started |
| 6 | Dispatch / Aggregate / Combine | 1, 3, 5 | not started |

## Done before 5a (inputs)

- `ExpertFFN` cores `GateUpSwiGLUTile` + `DownTile` (F32, runtime dims) — verified vs numpy golden
  (max err 1.7e-16). `make expert-ffn-test`.
- numpy golden for the full MoE layer (`scripts/eplb_sim/ffn_reference.py`).
- MoE-layer compute design ([DESIGN_moe_layer.md](DESIGN_moe_layer.md)).

## Next action

Step 1 — implement the data substrate foundation: unified DataBlock pool + CAS FetchBuffer, with
reserved weight/map substrate interfaces. See
[phase5a/PROGRESS_step1_data_substrate.md](phase5a/PROGRESS_step1_data_substrate.md) and
[phase5a/IMPLEMENT_step1_data_substrate.md](phase5a/IMPLEMENT_step1_data_substrate.md).
