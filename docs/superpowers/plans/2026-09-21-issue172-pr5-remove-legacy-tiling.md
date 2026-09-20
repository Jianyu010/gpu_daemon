# Issue #172 PR5: remove the legacy tile-strategy plane

> Execute on `codex/issue-172-remove-legacy-tiling`, stacked on PR4.

## Goal

Delete the `REGISTER_TILE_STRATEGY` registry plane and migrate every active
consumer to `SopTiling`/`StageTilingFn`. The dynamic graph remains the runtime
authority; the compatibility `set_pipeline` path uses the same default
SopTiling policy as the registered path. This PR makes no performance claim.

## Tasks

1. Add and run the failing source contract for the legacy registration plane.
2. Remove legacy registrations and model-side plan/decode hooks from GDN, MLP,
   FA, and SDK/graph fixtures.
3. Remove the `TileStrategy` types, lookup, registry table, `Plane` value,
   registrar upload branch, and host registry mirror.
4. Migrate host graph construction and compatibility tests to the dynamic
   `BuildNodeGroups`/`BuildDynamicGraphProgram` path; keep registry dumps and
   `set_pipeline` working through `SopTiling`.
5. Update source contracts, Python mirrors, and current API documentation.

## Verification

- focused source contract fails before migration and passes after it;
- local Python/source tests and `git diff --check` pass;
- GPU graph-builder/runtime, kernel, core-profile, and reduced GDN gates pass;
- final active-source scan contains no legacy tile-strategy plane symbols.

## Completion record

- Local: `183 passed, 7 skipped`, `phase5a step3 source contracts: OK`, and
  `git diff --check` clean.
- GPU node, CUDA 13.0 / `sm_80` build: `graph_builder_test`,
  `runtime_shape_test`, `core_profile_test`, and `graph_runtime_test` passed;
  graph runtime reported `8 passed, 0 failed`.
- GPU kernel/SDK gates: Qwen kernel `15 passed, 0 failed, 0 skipped`,
  `sop_test` `43 passed, 0 failed`, SDK drop-ins `9 + 6 + 9 + 14 passed`,
  ABI shim tests `7 passed`, and the dynamic `sop_gate_test --dump-graph gdn`
  completed successfully.
- The active-source scan found no `REGISTER_TILE_STRATEGY`, `TileStrategy`,
  `HostTileStrategyFor`, old plane, or device table references. No performance
  claim is made by this PR.
