# Phase 5b Step 9 IMPLEMENT - Final Runtime-Switch E2E

## Current Code Facts

- `TapidRuntime` has the required facade methods.
- Phase 5a Step 6.5 tests already exercise user-style `load_model`, `feed`,
  `gather`, coordination control, and `dump_config` on test vocabularies.
- Cross-device movement has raw tests; Phase 5b must prove it through the
  runtime facade and Qwen vocabulary.
- Fence stress under real MoE traffic is not yet a closed gate.
- Issue #40 (core, latent) is a watch-only hazard, not a Step 9 deliverable.
  A teardown-robustness fix merged (two-phase Stop-before-join fan-out + MoveIn
  CV wake, regression-guarded by `tests/phase4b_shutdown_contracts.sh`), but the
  original intermittent hang was never reproduced RED on old code, so the fix is
  plausible-cause, not confirmed-root-cause. Keep wrapping every multi-device
  E2E run in a `timeout` and parse logs rather than trusting exit codes. If a
  shutdown hang recurs under real multi-device MoE traffic here, capture the live
  repro and reopen #40; do not gate Step 9 closure on it.

## Coding Strategy

1. Add a Qwen E2E test runner that starts one `HostScheduler`, constructs one
   `TapidRuntime`, and does not relaunch between placements.
2. Load DP-attn+EP-FFN manifest; run a small pre-tokenized text-prefill prompt
   batch; gather all-position logits, last-token logits, and per-layer dumps.
3. Reload AFD manifest through `load_model`; assert the reload drains/quiesces
   before accepting the next feed.
4. Run the same token-id batch; gather all-position logits, last-token logits,
   and per-layer dumps.
5. Compare outputs and dumps to reference with stage-specific tolerances.
6. Run the final fence stress profile using the real dispatch/recombine path.
7. Record GPU model, commit, model snapshot, placement config, and tolerance
   summary in the progress doc.

## Failure Handling

- Reload failure must leave old/new model state explicit. If the old model
  remains active, `dump_config` must say so; if no model is active, `feed` must
  reject.
- Correctness failure must identify the first mismatching layer and dump type.
- Fence stress failure blocks final Step 9 closure even if numeric output passes.
- Any need to restart TAPID service for placement switch is a design failure for
  this step.

## Tests

- One-layer DP/EP E2E.
- One-layer AFD E2E.
- Multi-layer DP/EP E2E.
- Multi-layer AFD E2E.
- DP/EP -> AFD reload in one runtime lifetime.
- AFD -> DP/EP reload in one runtime lifetime.
- Real all-to-all fence stress.
- Source-contract test forbidding raw `set_program` in Qwen E2E code.
