# Issue 153 `n_pingpong` removal results

## Exact inputs

- Base: `substrate_refactor` at
  `3846b2979f27aab7281883a0190cde1971720650`.
- Candidate code: `c4d478c064fdfd3b98c3af6c8fe9f1a45bfb7fc8`.
- Build: `make tapid-pyshim ARCH=sm_89 -j8` on `gpu_node`.
- Base library SHA-256:
  `b4f04978201d10190f211d4a9bfcb88b68b0758a95558a72c699c9447e89c53f`.
- Candidate library SHA-256:
  `4a1bfe3945bb3eccd8f28ca0d25c67273c3b34b5d0375267a12fa8c96d2a3968`.

This section records the first candidate, which was superseded after independent
review found that it moved `n_pinned` and the other live prefix fields despite
retaining the total descriptor size. The corrected candidate reserves the old
byte 2 and keeps `n_pinned` at byte 3, `combine_rule` at byte 12, and `stage` at
byte 20. Its exact commit, hashes, and replacement verification are recorded
below after rerunning the evidence.

## Acceptance gates

The exact candidate passed the full gate sweep inside one four-card `gpu run`
allocation (`scripts/run_gates.sh --arch sm_89 --gpus "0 1 2 3"`). The allocation
mapped to physical cards 1, 2, 6, and 7. Relevant results include:

- `sop 37/0`, `sop_unsupported 37/0`, `sop_gate 8/0`.
- `graph_runtime 7/0`, `pipeline 40/0`, `runtime_api 23/0`.
- `sdk_sop 8/0`, `sdk_coord 9/0`, `sdk_layer_shape 14/0`,
  `sdk_workerop 6/0`.
- `datablock 18/0`, `workerop 5/0`, `model_format 4/0`,
  `denseweight 19/0`, `step6p5 31/0`.
- All 14 source-contract gates passed. The wheel gate's blocked cases and the
  movement gate's one blocked case were the suite's expected blocked outcomes.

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
| 4 | 2.7740, 2.6388, 2.5978 | 2.8186, 2.9977, 3.0907 | +13.6% | both 3/3, `rel_rms=0.003905663` |
| 64 | 3.8132, 3.6073, 3.8575 | 3.6276, 3.3678, 3.5626 | -6.6% | both 3/3, `rel_rms=0.004228761` |
| 1024 | 11.4776, 11.4816, 10.7872 | 11.4516, timeout, 11.4192 | -0.4% for completed runs | base 3/3, candidate 2/3, `rel_rms=0.019233005` |

Raw artifacts are retained under
`/data/ljy/issue153-sop-abi-bench/issue153-final-{4,64,1024}/`.
The short-workload medians disagree in direction under substantial host-load
variation, while successful 1024-token runs are neutral. More importantly,
candidate round 1 at 1024 tokens emitted
`watchdog: stalled_sb=0x00000001 list=825 worst=2089ms`, made no further progress,
and was killed by the 900-second arm timeout (`rc=137`). The immediately following
base arm completed normally in 11.4816 seconds.

## Verdict

The source/API cleanup and acceptance gates are proven, but the production A/B
is not fully green: the candidate completed only two of three 1024-token rounds
while the base completed all three. Under the conditional integration rule this
branch must be proposed for review but **must not be merged** into
`substrate_refactor` until the timeout is explained or disproved with a clean
rerun.
