# Phase 5b - Entry Checklist

Phase 5a is treated as frozen TAPID substrate. Phase 5b builds the first
TAPID-native, prefill-only inference engine around Qwen3.6-35B-A3B, then keeps
Qwen3.5-122B as the larger follow-on target.

Read [OVERVIEW.md](OVERVIEW.md) first. Step-local `DESIGN`, `IMPLEMENT`, and
`PROGRESS` files are the authority for each slice.

## Entry Rules

- Build inference components through public TAPID SDKs and APIs:
  `REGISTER_SOP`, `REGISTER_WORKER_OP`, `REGISTER_LAYER_SHAPE`,
  coordination registration, `TapidRuntime::load_model`, `feed`, `gather`, and
  `dump_config`.
- Do not edit TAPID core while implementing an inference client. If a core bug
  blocks the client, open a GitHub issue, branch for the core fix, merge it by
  PR, then return to the Phase 5b client branch.
- Keep model-format adaptation branched and explicit. A Hugging Face Qwen
  adapter may be implemented, but unsupported formats must fail with a visible
  unsupported result, never silent fallback or hardcoded acceptance.
- Scope is prefill/text-first. KV-cache decode, multi-turn cache management,
  vision encoder execution, MTP, and production quantization are follow-on
  work unless a step says otherwise.
- Runtime deployment switch must be a `load_model`/manifest/placement reload.
  Restarting the TAPID service is undesirable; recompiling for DP-attn+EP-FFN
  versus AFD is not acceptable once the required vocabulary is linked.
- The launch command selects an immutable active device pool. The binary owns
  compile-time `MAX_DEVICES` capacity; launch supplies
  `active_device_count <= MAX_DEVICES`. Model manifests assign roles inside
  that pool and do not select or activate devices.
- Pipeline arrangement is runtime data over compiler-baked OP registries. The
  compiler owns executable vocabulary and ABI capacities, not a model's SOP
  ordering, repetition, dimensions, row-availability semantics, or live
  constants.

## Milestone Alignment

| Date | Gate | Primary steps |
| --- | --- | --- |
| 2026-08-10 | Inference ABI freeze: model manifest, Hugging Face adapter, weight placement, Qwen layer-shape loading, and unsupported-format errors are stable. | Steps 0-2 |
| 2026-08-31 | Qwen3.6 MoE layer GPU correctness: routed experts, shared expert, regroup, FFN, and recombine match a reference for the prefill text path. | Steps 3-5 |
| 2026-09-15 | GPU N-layer loop: per-layer dump covers norm, token mixer, MoE, residual, and head under `load_model`/`feed`/`gather`. | Steps 6-9 |

## Step Order and Milestone Binding

| Step | Primary milestone | Task |
| --- | --- | --- |
| 0 | 2026-08-10 | [Preflight contracts: launch-time device pool plus reference harness](DESIGN_step0_preflight_contracts.md), tracked in [PROGRESS](PROGRESS_step0_reference_harness.md) |
| 1 | 2026-08-10 | [Weight loading and placement](DESIGN_step1_weights_placement.md) |
| 2 | 2026-08-10 | [Pipeline loading](DESIGN_step2_pipeline_loading.md) |
| 3 | 2026-08-31 | [Token mixer plus dispatch, simple conserved-batch path](DESIGN_step3_token_mixer_dispatch_simple.md) |
| 4 | 2026-08-31 | [Expert regroup plus FFN plus contribution dispatch, simple path](DESIGN_step4_expert_regroup_ffn_simple.md) |
| 5 | 2026-08-31 | [Recombine plus regroup before the next token mixer, simple path](DESIGN_step5_recombine_next_mixer_simple.md) |
| 6 | 2026-09-15 | [Coordination OPs and hot-expert help](DESIGN_step6_coord_hot_expert.md) |
| 7 | 2026-09-15 | [Token-level ready fire and pre-FFN re-batching](DESIGN_step7_token_ready_rebatch.md) |
| 8 | 2026-09-15 | [Sequence-level ready fire and pre-attention re-batching](DESIGN_step8_sequence_ready_rebatch.md) |
| 9 | 2026-09-15 | [Final runtime-switch E2E](DESIGN_step9_runtime_switch_e2e.md) |

## Carry-Forwards From 5a

- Real model weights: current `ModelManifest::checkpoint` and `tensor_map` are
  accepted by the API but not used by the loader. Step 1 makes them real.
- Cross-device through the facade: raw movement tests exist; Phase 5b must prove
  the same behavior behind `load_model`/`feed`/`gather`.
- Fence stress: existing tests functionally exercise fenced peer stores; Phase
  5b must stress them under real all-to-all MoE traffic.
- Client seams now belong to Phase 5b: `ContribCount.expected` population,
  Recombine consumers, `valid`-driven sparse reception writers, and ready-fire
  policies. The substrate fields and helper primitives already exist in 5a.

## Open Issue Map

Open GitHub issues carried into Phase 5b, bound to the step that owns them.
Issues tagged `[core]` are TAPID-core work: land them by the formal
issue/branch/PR path before the dependent client step claims status.

| Issue | Summary | Owning step | Kind | Notes |
| --- | --- | --- | --- | --- |
| #63 | Separate compile-time `MAX_DEVICES` capacity from launch-time `active_device_count` | Step 0 (blocks 1-2) | core, blocking | Fixed ABI tables keep `MAX_DEVICES` capacity; only `[0, active_device_count)` is initialized and usable. Model load/reload cannot change the launch-fixed pool. |
| #30 | `emit_row` transport port: WriteLocal materialization + WriteRemote inline/staged branches | Step 3 (feeds 4, 9) | core, blocking | Gate-zero prerequisite. `emit_row` is sidecar-mark only today; no payload row is written. Step 3 dispatch cannot fill reception blocks without WriteLocal; the WriteRemote branches enable cross-device dispatch (Step 4) and the fence stress (Step 9). |
| #46 | Dynamic per-destination row counts + declared zero-row destinations (M3) | Step 7 (zero-row → Step 8) | core, enhancement | The dynamic-count behavior Steps 3-5 intentionally avoid with the simple conserved-batch path. Zero-row/declared-destination support is the Step 8 sequence-ready case. |
| #32 | Trace ABI: boundary/ready-emit lineage events + cross-device fields | Steps 7-8 (aids 9) | core, test-infra | Adds BoundaryLeave/BoundaryArrive/RemoteTerminal/ReadyEmit events + lineage fields. Backs the Mode T/P and ReadyEmit trace checks in Steps 7-8 and boundary diffing in Step 9. |
| #57 | Coord-control facade should allocate `CoordSlot` at runtime | Step 6 | facade | Runtime-owned coord-slot allocator over the working caller-supplied-slot path. Ergonomic follow-up, not a correctness blocker. |
| #40 | Shutdown hangs joining idle-device threads (ActionMonitor never exits) | Watch-only | core, latent | Teardown-robustness fix merged (two-phase Stop-before-join fan-out + MoveIn CV wake, locked by `tests/phase4b_shutdown_contracts.sh`). Kept on watch, NOT closed: the intermittent hang was never reproduced RED on old code, so causation is inferred, not confirmed. Keep wrapping multi-device runs in a `timeout` + log-parse; if a hang recurs under Step 9 multi-device traffic, reopen with the live repro. Do not gate a correctness step on it. |
