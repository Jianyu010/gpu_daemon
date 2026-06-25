# TAPID Per-Person Parallel Work Plan

This is a draft work allocation view for the revised 2026-07 to 2026-11 milestone plan.

![Per-person TAPID work plan](person_parallel_workplan.png)

## Month-End Milestones

| Date | Milestone |
|---|---|
| 2026-07-31 | Finish registry-driven E2E smoke path abstracted from the existing demo. |
| 2026-08-31 | Based on TAPID SDK, realize a real Qwen3.6-weight MoE layer; finish Ascend C NPU mechanism tests. |
| 2026-09-30 | Based on TAPID SDK, realize Qwen3.6 full-loop LLM inference; finish TAPID migration to Ascend NPU. |
| 2026-10-31 | Finish Ascend C full-loop inference accuracy tests for Qwen3.5-122B and Qwen3.6, with GPU as reference. |
| 2026-11-30 | Finish Ascend C NPU optimization and benchmarking. |

## Allocation Assumptions

- Before 2026-07-31, P1 works on the main TAPID architecture/E2E path.
- Before 2026-07-31, P2/P3/P4 mostly learn the design.
- P2 and P3 slowly start MoE/kernel/realization work during July.
- P4 starts Ascend C platform exploration during July.
- In August, P1 and P2 stitch TAPID SDK and Qwen3.6 MoE kernels together.
- In August, P3 and P4 shift toward Ascend-specific work, with P3 keeping model/oracle context.
