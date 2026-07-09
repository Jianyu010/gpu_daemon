# Phase 5b Step 6 PROGRESS - Coordination OPs and Hot-Expert Help

**Status:** not started.
**Primary milestone:** 2026-09-15 GPU N-layer loop.

## Checklist

- [ ] Define Qwen ExpertShare payloads and params.
- [ ] Register ExpertShare trigger.
- [ ] Register ExpertShare request leaves.
- [ ] Register ExpertShare grant leaves.
- [ ] Register ExpertShare protocol metadata.
- [ ] Register optional host-signal DMA handler.
- [ ] Enable/disable/update ExpertShare through `TapidRuntime`.
- [ ] Publish helper availability into expert-location map.
- [ ] Revoke helper availability before slot reclaim.
- [ ] Add helper diagnostics to dumps/logs.
- [ ] Add synthetic hotspot test.
- [ ] Add Qwen dispatch helper-observation test.
- [ ] Add drain/reclaim test.

## Source Truth

- `include/tapid/coordination.cuh`
- `src/coordinate_daemons.cu`
- `tests/coord_registry_test.cu`
- `tests/sdk_dropin_coord_test.cu`
