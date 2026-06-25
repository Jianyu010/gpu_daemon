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
