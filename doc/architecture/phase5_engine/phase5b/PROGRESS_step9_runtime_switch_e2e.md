# Phase 5b Step 9 PROGRESS - Final Runtime-Switch E2E

**Status:** not started.
**Primary milestone:** 2026-09-15 GPU N-layer loop.

## Checklist

- [ ] Add Qwen E2E test runner using one `TapidRuntime` lifetime.
- [ ] Run one-layer DP-attn+EP-FFN E2E.
- [ ] Run one-layer AFD E2E.
- [ ] Run multi-layer DP-attn+EP-FFN E2E.
- [ ] Run multi-layer AFD E2E.
- [ ] Prove DP/EP -> AFD reload without service restart.
- [ ] Prove AFD -> DP/EP reload without service restart.
- [ ] Add per-layer dump artifacts.
- [ ] Gather all-position hidden states/logits and last-token logits.
- [ ] Compare final logits/head output against reference.
- [ ] Run real MoE all-to-all fence stress.
- [ ] Add source-contract check forbidding raw `set_program` in Qwen E2E.
- [ ] Record commit, GPU model, model snapshot, placement configs, and tolerance
      summary.

## Source Truth

- `include/tapid/runtime_api.cuh`
- `src/tapid/tapid_runtime.cu`
- `tests/phase5a_step6p5_full_procedure_test.cu`
- `tests/movement_e2e_test.cu`
