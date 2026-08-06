# Phase 5b Step 0 PROGRESS - Preflight Contracts

**Status:** partial. Generic PyTorch forward-hook capture is landed. Qwen3.6
golden-artifact work remains open, and core issue #63 now owns the
`MAX_DEVICES` / launch-time `active_device_count` split required before
deployment planning.
**Primary milestone:** 2026-08-10 Inference ABI freeze.

**Scope note (2026-07-10):** the Phase 5b engine is tokenizer-free. The
harness feeds authored token-ID tensors directly and anchors both endpoints
(`embed_out` for input, `head_logits` for output), so no tokenizer is needed
anywhere in Step 0-9 verification.

## Checklist

### Device-pool ABI

- [x] Freeze `MAX_DEVICES` as compile-time capacity and
      `active_device_count` as launch-time realized cardinality.
- [x] Freeze dense active-prefix semantics and null/zero inactive-tail
      semantics.
- [x] Freeze the service-lifetime rule: device pool changes require restart;
      model reload assigns roles only inside the active pool.
- [x] Open core issue #63 with file/symbol coding plan and tests.
- [ ] Land #63 through the core branch/PR path.
- [ ] Verify one compiled binary with active counts smaller than
      `MAX_DEVICES`, including inactive-tail and route-rejection checks.

### Reference harness

- [x] Freeze the Step 0 dump-name schema from `OVERVIEW.md` in code.
- [x] Add a PyTorch forward-hook harness that captures named module outputs as
      CPU tensors.
- [x] Support tuple/list module outputs for router logits, top-k ids, and top-k
      weights.
- [x] Validate the expanded `layer.N.*` schema for a configured layer count.
- [x] Add host tests for schema stability, hook capture, tuple-output capture,
      dtype preservation, and missing-dump errors.
- [ ] S0.1: Qwen3.6 text-prefill hook-map builder over real Transformers
      module names (introspective, fail-loud on unmatched names).
- [ ] S0.2: capture real Hugging Face/PyTorch golden vectors for `embed_out`,
      per-layer internals, `final_norm_out`, and `head_logits` from authored
      token-ID inputs.
- [ ] S0.3: persist dump artifacts plus metadata (model revision, dtype
      policy, input ids, Transformers version) for later Step 3-9 comparisons.
- [ ] S0.4: record per-layer and cumulative tolerance defaults beside the dump
      artifacts.
- [ ] S0.5: truncated 2-4 layer Qwen3.6-config fixture so host tests never
      need the 35B checkpoint.

## Device-Pool ABI (issue #63) — coded 2026-07-10, verification status

Core conversion landed per `IMPLEMENT_step0_reference_harness.md` §6 (D0.1-D0.9):
`MAX_DEVICES` capacity rename; `HostScheduler::Initialize(ids, count)` with
zero/excess/duplicate/out-of-range rejection and prefix-teardown atomicity;
`DeviceConfig.active_device_count`; active-prefix create/launch/command/stop/
join/peer-access; active-sized work-arena + sidecar + recv-ring allocation
(descriptor tables stay capacity-sized, null tails); device semantic loops and
route bounds on `d_config.active_device_count`; masked fan-out and `emit_row`
reject inactive destinations explicitly; `dump_config` reports `max_devices`,
`active_device_count`, and the logical-to-physical map.

Verified on L20X-4 (3-GPU launch, sm_89, clean build + docker compile gate):

- GREEN: datablock 16/0, pipeline 33/0, workerop 4/0, coord-registry ALL PASS
  (12/12), phase5b model-format 4/0; launch validation smokes (duplicate id,
  out-of-range id, >MAX ids, usage) all reject explicitly; 1-GPU launch begins
  initialization correctly.
- PRE-EXISTING failures, reproduced IDENTICALLY on unmodified git HEAD
  (7c93d0f) on the same node — NOT #63 regressions: sop_test 20/3 (C0/F1/D0
  program installs), phase4_e2e round-trip + hotspot-threshold (update_config
  result=4 timeouts), wheel 22/1 (T1.3d), movement 23/2/1 (T3.2d/e). All are
  timing/command-ack-sensitive cases; suspect node/environment drift on the
  current pod vs the 2026-07-05 green runs. Track separately before Step 3
  claims correctness on this node.

D0.10 remaining: dedicated active-count-1 and subset runtime gates, inactive-
tail null/zero assertions, out-of-active-range route-rejection test, and the
source-contract check against semantic `MAX_DEVICES` loops.

## Source Truth

- `python/tapid/phase5b/reference_harness.py` owns `REQUIRED_DUMP_NAMES`,
  `HookSpec`, `collect_reference_dumps`, and `validate_dump_schema`.
- `python/tests/test_phase5b_reference_harness.py` is the focused Step 0 host
  gate.
- `IMPLEMENT_step0_reference_harness.md` details the remaining slice and the
  interface with Steps 1-9.
- `DESIGN_step0_preflight_contracts.md` freezes the Step 0 architecture.
- GitHub issue #63 owns the TAPID-core device-count migration.
