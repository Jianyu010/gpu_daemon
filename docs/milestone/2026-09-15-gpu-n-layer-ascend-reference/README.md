# 2026-09-15 — GPU N-Layer Loop + Ascend Reference Cases

## Goal

Reach the mid-September integration gate: GPU layer-loop execution is observable, and Ascend migration
has started running reference cases.

## Success Criteria

- GPU N-layer loop can run with per-layer dump points.
- Attention/MoE/residual/norm/output-head stage organization is explicit.
- HF oracle can compare intermediate outputs, not only final logits.
- Ascend skeleton runs 2-3 shared reference cases from the GPU path.
- Remaining full-loop blockers are listed before the September 30 gate.

## Non-Goals

- No requirement for final performance.
- No requirement for Qwen3.5 full migration.
