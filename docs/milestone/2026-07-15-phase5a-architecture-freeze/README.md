# 2026-07-15 — Phase 5a Architecture Freeze

## Goal

Freeze the TAPID Phase 5a architecture so implementation can proceed by convention instead of
continued conceptual reshaping.

This milestone allows implementation bugs. It does not allow further ownership drift between core
daemons and registered policy leaves.

## Success Criteria

- `docs/architecture/phase5_engine/phase5a/OVERVIEW.md` is the source of truth for runtime ownership.
- DataBlock/Pipeline/SOP/WorkerOP/RequestOP/GrantOP/SDK boundaries are fixed.
- The four coordination daemons continue to own all `CR_*`/`CG_*` lifecycle.
- RequestOP/GrantOP hooks are state-aware but not state-owning.
- Remaining unresolved D-decisions are either closed or explicitly demoted to implementation details.
- The July 31 registry E2E milestone can be implemented without another architecture rewrite.

## Non-Goals

- No full LLM inference.
- No Qwen3.5 EPLB/vLLM comparison claim.
- No production hardening.

## Status — ACHIEVED (2026-07-09, ahead of the 07-15 date)

Phase 5a is frozen. The runtime spine (Steps 1–6) is landed and GPU-verified; the extension
contracts and ownership boundaries are fixed and enforced by lints. Merged to `main` via
[PR #60](https://github.com/Jianyu010/gpu_daemon/pull/60) (merge commit `43a45eb`).

### Success criteria — evidence

- **OVERVIEW.md is the source of truth for runtime ownership.**
  `docs/architecture/phase5_engine/phase5a/OVERVIEW.md` + per-step `PROGRESS_step*.md` reconciled;
  parent `docs/architecture/phase5_engine/PROGRESS.md` marks Steps 1–6 landed.
- **DataBlock/Pipeline/SOP/WorkerOP/RequestOP/GrantOP/SDK boundaries fixed.**
  All six extension contracts implemented, registered, and exercised:
  - Step 1 DataBlock substrate (incl. `ContribCount` atomic-arrive/threshold-read primitive `228dc14`,
    PINNED held-source lease `c8d4c2a`).
  - Step 2 Pipeline, Step 3 SOP (`LocalScatter` + out_mode wrapper `82dfadc`, ReadyEmit scope `e1c8722`).
  - Step 4 WorkerOP ABI; Step 5 RequestOP/GrantOP registries; Step 6 SDK/facade.
  - The SDK boundary is machine-enforced: `tests/sdk_boundary_lint.sh` rejects any developer TU that
    names a private core header; the Step 6.5 dedicated developer directory passes it.
- **The four coordination daemons own all `CR_*`/`CG_*` lifecycle.**
  `CoordRequester`/`CoordRequestTracker`/`CoordProvider`/`CoordGrantTracker` retain lifecycle;
  registered leaves are policy-only (nonblocking Grant daemon `52c8f78`, registration-time
  lifecycle-hook validation `c441bcc`, `GrantOP.propose_transport`/`DirectWriteIntent` over
  `FencedPeerStore` `d8ce10e`). `coord_registry_test --all` = ALL PASS on L20X-4.
- **RequestOP/GrantOP hooks are state-aware but not state-owning.** Enforced by the macro dogfood
  (`9cbb882` drops `grant.type==` fallbacks) — leaves cannot mutate lifecycle state.
- **Remaining D-decisions closed or demoted.** Recorded in the per-step `PROGRESS_step*.md`
  Decisions Logs; residual items are explicit implementation-detail follow-ups, not architecture reshapes.
- **July 31 registry E2E implementable without rewrite.** Proven a fortiori: Step 6.5 already built
  the thorough registry-driven E2E pipeline with zero daemon edits — see the 07-31 milestone.

### GPU evidence

Step 6.5 integrated binary `phase5a_step6p5_full_procedure_test 0 1 2` on **L20X-4 (4× L20X, sm_89,
CUDA 13.0)** → **30 passed, 0 failed**. Regression bundle (`coord_registry_test --all` PASS;
`wheel_e2e_test`/`movement_e2e_test` = only the documented pre-existing timing-sensitive failures).
Commits `31df9f8` (land) + `9c67e5f` (GPU reconcile) + `4900a5e` (close).

### Accepted implementation bugs / known follow-ups (not architecture drift)

- `wheel_e2e_test T1.3d`, `movement_e2e_test T3.2d/T3.2e` — known timing-sensitive (documented in
  `PROGRESS_step3_sop.md`), `T3.3b` blocked; not architecture issues.
- Step 6.5 recorded deferrals carried to 5b: cross-device-via-facade (T4), real WeightPool/`DenseWeight`
  matvec, `SOP_PINNED_MULTI_FIRING`, one-shot host-signal DMA path — see
  `../../architecture/phase5_engine/phase5b/ENTRY_CHECKLIST.md`.

### Non-goals held

No full LLM inference, no Qwen3.5 EPLB/vLLM comparison claim, no production hardening — all correctly
out of scope and untouched.
