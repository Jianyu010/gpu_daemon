# 2026-07-31 — Registry-Driven E2E Smoke Path

## Goal

Prove that TAPID can be extended through registered Pipeline/SOP/WorkerOP/RequestOP/GrantOP entries,
without editing core scheduler or coordination daemon logic.

This replaces the older July 31 target of a full TAPID-vs-vLLM EPLB evidence pack. The vLLM probe
files in this directory are retained as benchmark preparation and should feed the later EPLB evidence
path after the TAPID-native MoE layer exists.

## Success Criteria

- A simple Pipeline graph can be loaded or injected.
- A simple SOP claims DataBlocks, issues a job, and stamps the successor.
- A simple WorkerOP is invoked through the registry by `PersistentCore`.
- A simple RequestOP/GrantOP pair plus CoordTrigger completes the request/grant lifecycle.
- The E2E path requires no edits to core daemons beyond the 5a registry substrate itself.
- HF oracle and vLLM baseline skeletons are present as carry-forward benchmark scaffolding.

## Status — ACHIEVED + EXCEEDED (2026-07-09, ahead of the 07-31 date)

Proven by **Phase 5a Step 6.5** — the thorough SDK + runtime test procedure, which is a strict
superset of this smoke path (it chains a real multi-stage pipeline, not a minimal toy). Merged to
`main` via [PR #60](https://github.com/Jianyu010/gpu_daemon/pull/60). Step 4.5 (`wheel_e2e_test`,
`movement_e2e_test`) supplied the earlier movement/JobHandling evidence.

### Success criteria — evidence

- **A simple Pipeline graph can be loaded or injected.** Step 6.5 loads a layer-shape-derived program
  through the public facade `TapidRuntime::load_model` (no `set_program` in operator code) —
  `phase5a_step6p5_full_procedure_test.cu` T2; boundary lint enforces the no-`set_program` rule.
- **A simple SOP claims DataBlocks, issues a job, and stamps the successor.** The SDK-only SOP set
  (`tests/phase5a_step6p5_kernels/step6p5_sops.cu`: straight/multi-stage/route/weighted/combine/terminal)
  runs the full chain; T3 payload matches the exact CPU oracle (`27*in+1015`).
- **A simple WorkerOP is invoked through the registry by `PersistentCore`.** SDK-only WorkerOPs
  (`step6p5_workerops.cu`: AffineExact/RouteBySeq/DeviceWeightedTag/CombineBySeq/TerminalPass)
  registered via `REGISTER_WORKER_OP` and dispatched by the core — T1 registration visibility PASS.
- **A simple RequestOP/GrantOP pair plus CoordTrigger completes the request/grant lifecycle.**
  SDK-only coordination (`step6p5_coord.cu`: one persistent + one one-shot protocol) enabled/retuned/
  disabled through the runtime facade; T5 witnesses `DirectWriteIntent` (direct counter + requester-CRQ
  cookie `0x00D12EC7`), generation changes, and host-signal completion.
- **The E2E path requires no edits to core daemons beyond the 5a registry substrate itself.**
  Machine-enforced: `tests/sdk_boundary_lint.sh --extra-dropin-dir tests/phase5a_step6p5_kernels`
  passes — no developer TU names a private scheduler/coordination/device-agent header. No daemon source
  was touched to add the Step-6.5 kernels/protocols.
- **HF oracle and vLLM baseline skeletons present as carry-forward scaffolding.** `vllm_comparison_plan.md`,
  `dependency_inventory_2026-06-16.md`, `environment_probe_2026-06-16.md`, `probe_logs/` retained below;
  `scripts/eplb_sim/ffn_reference.py` is the numpy golden for the later MoE path.

### GPU evidence

`phase5a_step6p5_full_procedure_test 0 1 2` on **L20X-4 (4× L20X, sm_89, CUDA 13.0)** → **30 passed,
0 failed**. Perf envelope recorded: 6 requests, 150 rows/req, wall 1298.3 ms, p50 160.32 ms,
p95 390.40 ms, 693 rows/s (guards against host-serialized / per-request-reload behavior). Commits
`31df9f8` + `9c67e5f`.

### Note on scope

This milestone superseded the older TAPID-vs-vLLM EPLB target (already recorded below). Step 6.5 proves
the registry-extension convention ("develop around TAPID, not inside it"); the EPLB/vLLM evidence path
resumes after the real Qwen3.6 MoE layer exists (5b, see `phase5b/ENTRY_CHECKLIST.md`).

## Carry-Forward Artifacts

- `environment_probe_2026-06-16.md`
- `dependency_inventory_2026-06-16.md`
- `vllm_comparison_plan.md`
- `probe_logs/`

These are no longer the July 31 acceptance criteria. They become supporting inputs for the September
EPLB/vLLM evidence path and the November Ascend benchmark.

## Non-Goals

- No claim that TAPID full serving beats vLLM.
- No Qwen3.5-122B-A10B full evidence pack by this date.
- No production-level SDK packaging.
