# 2026-08-31 — Ascend C NPU Mechanism Tests

## Goal

Complete Ascend C mechanism validation for the pieces TAPID needs, and leave behind a runnable skeleton
that future NPU port work can continue from.

## Success Criteria

- Host-device signaling or an equivalent mechanism is tested.
- AICPU/AICore daemon-worker feasibility is recorded.
- Device-side queue/state-machine feasibility is recorded.
- P2P or peer signaling alternatives are tested or classified.
- Coordination lifecycle and host action / DMA trigger alternatives are tested or classified.
- A minimal Ascend runtime skeleton can compile and run at least one mechanism test.

## Output

- Mechanism matrix: directly mappable / needs adaptation / high-risk or unavailable.
- Build and run convention for the skeleton.
- Known blockers for September migration.
