# Issue 153 `n_pingpong` removal results

## Exact inputs

- Base: `substrate_refactor` at
  `3846b2979f27aab7281883a0190cde1971720650`.
- Candidate code: `005da2a883ef28b37023dade466cfee11face2ce`.
- Build: `make tapid-pyshim ARCH=sm_89 -j8` on `gpu_node`.
- Base library SHA-256:
  `b4f04978201d10190f211d4a9bfcb88b68b0758a95558a72c699c9447e89c53f`.
- Candidate library SHA-256:
  `0b6cac30cd69fd41de358bb1bd694b37015ddcc14d89475385585cab6eeb827e`.

The candidate removes all 44 active-code `n_pingpong` references. Byte 2 is
reserved so the public 340-byte descriptor retains every live ABI offset:
`n_pinned` remains at byte 3, `combine_rule` at byte 12, and `stage` at byte 20.
Compile-time and GPU H7 contracts enforce those offsets.

## Acceptance gates

The exact candidate was rebuilt from clean inside a four-card `gpu run`
reservation and exercised with
`scripts/run_gates.sh --arch sm_89 --gpus "0 1 2 3"`. Relevant results include:

- `sop 37/0`, `sop_unsupported 37/0`, `sop_gate 8/0`.
- `graph_runtime 7/0`, `pipeline 40/0`, `runtime_api 23/0`.
- `sdk_sop 8/0`, `sdk_coord 9/0`, `sdk_layer_shape 14/0`,
  `sdk_workerop 6/0`.
- `datablock 18/0`, `workerop 5/0`, `model_format 4/0`,
  `denseweight 19/0`, `step6p5 31/0`.
- `wheel 23/0/0`; `movement 25/0/1`, with the movement case expected blocked.
- All 14 source-contract gates passed.

The full sweep's `coord` urgency-order case failed once while the runner warned
of load average 27-34. An immediate four-card `--only coord --no-build` rerun at
even higher load passed all 15 cases in 6 seconds. No SOP/ABI/runtime gate failed.

Gate logs are retained on `gpu_node` under
`/data/ljy/worktrees/build-issue153-candidate/build/gate_logs/`.

Focused local verification passed:

- `make test-phase5a-step3-source-contracts sdk-boundary-lint`.
- `python3 -m pytest -q python/tests/test_sop_abi_source.py python/tests/test_gdn_sop_source.py`
  (`7 passed`).

The complete local Python suite produced identical base and candidate outcomes:
`115 passed, 7 skipped, 5 failed`. The five failures are pre-existing stale
source/golden contracts (three core-profile source checks, one dense-weight role
string check, and one missing `transformers_version` golden field), not candidate
regressions.

## Interleaved production A/B

The production pyshim libraries were exercised with the same candidate harness,
one GPU reservation per workload, alternating arm order, one warmup plus one
measured repeat, and three planned rounds per arm. All completed reports matched
the reference output exactly at the reported `rel_rms` value.

| Tokens | Base wall seconds | Candidate wall seconds | Median delta | Correctness |
| ---: | --- | --- | ---: | --- |
| 4 | 3.1841, 2.7299, 2.6637 | 3.1432, timeout, 2.9134 | +10.9% for completed runs | base 3/3, candidate 2/3, `rel_rms=0.003905663` |
| 64 | 3.2636, 4.0800, 3.1808 | 3.5412, 3.1480, 3.7642 | +8.5% | both 3/3, `rel_rms=0.004228761` |
| 1024 | 11.2146, 12.3861, 10.9298 | 12.0731, 11.2281, 11.4489 | +2.1% | both 3/3, `rel_rms=0.019233005` |

Raw artifacts are retained under
`/data/ljy/issue153-sop-abi-bench/issue153-abi-{4,64}/` and
`/data/ljy/issue153-sop-abi-bench/issue153-abi2-1024/`.
The 64- and 1024-token median deltas are smaller than their within-arm spreads;
they do not prove a runtime change. At 4 tokens, however, candidate round 1
emitted `watchdog: stalled_sb=0x00000001 list=3089 worst=2025ms`, made no further
progress, and was killed by the 420-second arm timeout (`rc=137`). The immediately
following base arm completed normally in 2.7299 seconds despite higher host load.

One earlier corrected 1024-token group was discarded after the reservation
manager lost the GPU lease and terminated an arm with `rc=143`; it is retained
under `issue153-abi-1024/` but is not included in the table. The fresh replacement
group completed 3/3 for both arms.

## Superseded candidate

Independent review rejected code commit `c4d478c` because it moved the live SOP
prefix fields while preserving the descriptor size, allowing old 340-byte SDK
objects to be silently misdecoded. Its hashes and A/B are retained under the
`issue153-final-*` artifact paths but are not evidence for the corrected branch.
Commit `005da2a` reserves the removed byte and resolves that Important finding.

## Verdict

The source/API cleanup and acceptance gates are proven, but the corrected
production A/B is not fully green: the candidate completed only two of three
4-token rounds while the base completed all three. Under the conditional rule this
branch must be proposed for review but **must not be merged** into
`substrate_refactor` until the timeout is explained or disproved with a clean
rerun.
