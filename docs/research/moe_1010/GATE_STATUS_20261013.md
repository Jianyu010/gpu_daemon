# Online gates and four-GPU execution handoff

Updated October 13, 2026. The user assigned the final four-GPU smoke to Jianyu.
The implementation stack #210–#226 still targets `codex/issue188-ep`; #227 and
#229 depend on #226, and #228 targets current dense development. CI prerequisite
[#232](https://github.com/Jianyu010/gpu_daemon/pull/232) independently targets the
repository's default branch, `vllm_qwen3-6-27B_dev`.

## Progress and actual blockers

| Requirement | Progress | State and evidence |
|---|---|---|
| Review repairs and runnable English reproduction docs | `██████████` | 🟢 Pushed; Python benchmarks under `python/benchmarks/`, shell launchers under `scripts/benchmark/` |
| Full CPU suites on implementation heads #210–#228 | `██████████` 19/19 | 🟢 Pass; recorded hashes and skips in `pr_review_fixes_20261013/head_checks.json` |
| Evidence branch #229 CPU suite | `██████████` | 🟢 441 passed, 10 skipped on its recorded test head |
| Proposed trusted contracts against all #210–#229 heads | `██████████` 20/20 | 🟢 Local validation using #232's trusted scripts with no ripgrep in PATH |
| #232 current-dev full CPU suite | `██████████` | 🟢 301 passed, 8 skipped; 20 dedicated positive/negative/isolation cases pass |
| #232 online architecture job | `██████████` 1/1 | 🟢 Passed at `0cec6e5a766306f29259b4ba16edbfdc72c55d4c` |
| Existing online architecture with trusted `b88f89b` | `███░░░░░░░` 6/20 | 🔴 #215–#227 and #229 are blocked by the old trace-capacity parser |
| Install the trusted CI repair | `░░░░░░░░░░` 0/1 | 🟡 Jianyu must review and merge #232 into the default branch |
| Independent current-head reviews | `░░░░░░░░░░` | 🟡 `TAPID_CODEX_REVIEWER=Jianyu010`; changed heads need new reviews |
| Current-head four-GPU smoke and result | `░░░░░░░░░░` | 🟡 Jianyu executes the exact automatically generated request after review passes |
| New compiled-library Python ABI tests | `░░░░░░░░░░` | 🟡 Skipped on macOS; Linux library execution remains pending |

This table distinguishes local results from actual GitHub gate statuses.
The shared source-contract fix has been implemented and tested, but online
checks continue to use the old trusted revision until #232 is merged and new
PR events start new runs. The first four mandatory feature heads plus the
baseline and independent #228 can pass the old architecture contract. Their
review and GPU requirements remain separate.

## Why the architecture gate failed

[The #223 Actions run](https://github.com/Jianyu010/gpu_daemon/actions/runs/38385289355)
checks out `b88f89b4f9591839348fd3a6f7659e7e436ad6ed` as **trusted** tools.
Its old shell contract greps the first native `N_TRACE` and a hardcoded Python
`ring_capacity`. Current profilers obtain capacity from the compiled ABI, so
that grep finds no literal and exits silently. An updated contract in a stacked
PR's own branch does not update the workflow's default-branch trusted tools.

#232 parses Python as AST data, checks the native/Python ABI index agreement,
the capacity accessor's guards and the actual `read_trace` argument. Legacy
mirrors still must agree with every native ring definition. Wrong indices,
missing exports, stale constants and invalid guards all fail. It also corrects
the grep fallback's handling of ripgrep-specific `--glob`, so forbidden
Phase 3C dependencies are rejected on runners without ripgrep.

## ABI test correction

The native-library test still expected 25 ABI entries after new fields were
appended. #211 now expects 26 through `N_ROWS_BUFFER`; #215 expects 27 through
`N_TRACE` and tests the compiled `trace_capacity` accessor. Successors inherit
these changes through fast-forward predecessor merges. Native source remains
byte-identical to the newly measured A800 tree; the comparison is recorded in
`pr_review_fixes_20261013/native_tree_identity.json`.

CPU skips include tests that need a Linux CUDA shared library. They cannot
establish the execution result of the new native-library assertion. The A800
server's SSH timed out during this follow-up, so this pending test is reported
explicitly rather than inferred from earlier GPU measurements.

## Execution sequence for Jianyu

1. Review #232 at its actual current head and merge it into
   `vllm_qwen3-6-27B_dev` after its required gates pass. Review #228 independently.
2. Start fresh PR-review workflow runs after the merge. Old workflow reruns
   retain their original trusted revision. The author will propagate the merged
   source-contract update with additive commits to the submitted branches,
   preserving the implementation stack, to generate fresh PR events.
3. Review each exact new PR head. Old `COMMENTED` or `CHANGES_REQUESTED` reviews
   do not satisfy a changed head. Check that the online architecture job and
   `TAPID Architecture + Codex` both pass for that same SHA.
4. Use each PR's automatically posted GPU prompt. It pins the head SHA and
   requests the existing `gpu run` reservation wrapper, four GPUs, `ARCH=sm_89`,
   and the Phase 3, Phase 4 and IPC suites. Preserve outputs and exit statuses.
5. Post the exact `TAPID_GPU_RESULT` command supplied by the request only after
   all requested tests execute. The workflow validates maintainer permission,
   SHA and prerequisites, then publishes `TAPID GPU smoke` and adds `ready` on
   an actual pass.

No repository reviewer setting, status policy, workflow permission or GPU
requirement is changed by this repair. No PR has been merged by the author.

For the repaired MoE head on Linux, also validate the ABI assertions with an
existing library built from that native tree. This touches host-side ABI data
only and can use either the ordinary or timeline build:

```sh
PYTHONPATH=python TAPID_PY_LIB=/absolute/path/to/libtapid_py.so \
  python3 -m pytest -q tests/ut/python/test_bench_abi.py -k 'not registry'
```

The excluded registry tests expect the dense model's registrations; use the
full test file when validating a dense library. The mandatory GPU prompt
remains the authoritative smoke command for its PR and current head.

[Repair results and source-pinned A800 evidence](PR_REVIEW_20261013.md) ·
[Complete feature-table reproduction](precision_pr_validation_20261013/README.md) ·
[CI policy](../../CI.md)
