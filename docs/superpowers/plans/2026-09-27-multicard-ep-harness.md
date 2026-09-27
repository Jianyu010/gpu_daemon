# Multi-card EP verification harness

HP-laptop prepared the initial placement and runner in its isolated
`/home/jump/wt/ep188-multicard-0927` worktree. Primary reviewed and corrected the
runner before executing acceptance. Current results, including failures and
unexecuted cases, are in `docs/results/issue188-primary-0927/README.md`.

- EP2 and EP4 distribute routed experts evenly and replicate the mixer path.
  Completed sequential requests rotate origins; actual `[feed]` records must be
  audited against the report's expected origins.
- EP2-skew places every routed expert on device 0 while retaining both mixers.
- AFD separates mixer and routed-expert devices. Shared experts stay on mixers.
- K2 uses Mode T, quota two and one mixer origin. Each cohort submits two unique
  IDs exactly once and fetches both. Compare each slot against its own golden
  and repeated raw-byte hashes. BudgetAdmit/Terminal timestamps must demonstrate
  overlap; pending host submissions alone are insufficient.
- Redeploy drains requests before transitioning single → EP2 → AFD 1A+1F.
  Empty expert bundles explicitly clear obsolete bindings/router columns.
- Full48 uses the separate streamed loader/reference runner and four GPUs.
  Each rank has 3120 expert entries; EP2 cannot fit the current table limit.
- Every numerical check rejects nonfinite values and requires every element to
  meet the unchanged atol=0.01/rtol=0.01 comparison. Every repeat must be byte
  identical. Relative RMS is diagnostic only.
- The shell wrapper queues only through `gpu run`, validates GPU counts and
  propagates the child exit status. CPU checks and skipped device tests are
  reported separately from GPU acceptance.
