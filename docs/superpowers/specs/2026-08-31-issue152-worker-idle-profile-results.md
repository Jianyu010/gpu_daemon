# Issue 152 Worker-idle Profiler Results

## Verdict

The candidate restores both missing observations: every real capture reports
non-zero all-worker-idle intervals, and the active scoreboard reports a peak of
80 workers before returning to zero. Correctness is unchanged at all three token
counts.

The performance result is mixed rather than a proven improvement. The candidate
median is faster at 4 and 1024 tokens, but slower by 2.33% at 64 tokens. The
4-token baseline also has 23.3% spread. Because issue #152 requires no measurable
wall change at every workload, this candidate must remain **open and unmerged**.

## Exact inputs

Both profile libraries were built with the same profile target and flags on
`gpu_node`.

| Arm | Git commit | Library SHA-256 |
| --- | --- | --- |
| Base | `3846b2979f27aab7281883a0190cde1971720650` | `388a1656edf48878c776cace38492fbeadb924d03e239238d5e917477df0dee4` |
| Candidate | `009269107b1ecace07390218345f836cef99da92` | `a24c0015e11ac69c2b41df509f0edb9b2fe54d50d2bfabfc66174c44e5573861` |

Libraries and raw reports are retained under
`/data/ljy/issue152-idle-profile-bench`. The final report groups are
`profint-issue152-final2-4`, `profint-issue152-final2-64`, and
`profint-issue152-final2-1024`.

Each comparison used one warmup and one measured aggregate-profile build per
arm, three interleaved rounds, with arm order reversed on alternating rounds.
All CUDA execution went through `gpu run` on `gpu_node`.

## Wall-clock A/B

| Tokens | Base rounds (s) | Candidate rounds (s) | Base median (s) | Candidate median (s) | Candidate delta |
| ---: | --- | --- | ---: | ---: | ---: |
| 4 | 2.536725, 3.252955, 3.293988 | 2.808385, 2.947937, 3.083170 | 3.252955 | 2.947937 | -9.38% |
| 64 | 3.377767, 3.262825, 3.570815 | 3.456529, 3.421995, 3.517776 | 3.377767 | 3.456529 | +2.33% |
| 1024 | 11.565541, 11.002660, 11.832788 | 10.994969, 11.710826, 11.078409 | 11.565541 | 11.078409 | -4.21% |

The base/candidate `rel_rms` values are identical within each token count:
`0.003905663000` at 4, `0.004228760812` at 64, and `0.019233004853` at 1024.
Every report has `correctness.ok = true`.

## Restored observations

All nine candidate captures ended with 80 workers in the idle fleet, zero active
workers, and a peak of 80 active workers on the used scoreboard. The interval
writer recorded the following values:

| Tokens | Round | Total all-idle (ns) | Longest interval (ns) | Entries | Final idle / peak / active |
| ---: | ---: | ---: | ---: | ---: | --- |
| 4 | 0 | 264507840 | 4380864 | 132 | 80 / 80 / 0 |
| 4 | 1 | 262999168 | 4518848 | 131 | 80 / 80 / 0 |
| 4 | 2 | 286711584 | 5479328 | 132 | 80 / 80 / 0 |
| 64 | 0 | 296997152 | 5389856 | 130 | 80 / 80 / 0 |
| 64 | 1 | 393563936 | 5239936 | 132 | 80 / 80 / 0 |
| 64 | 2 | 311429696 | 4757344 | 130 | 80 / 80 / 0 |
| 1024 | 0 | 660103072 | 7661504 | 130 | 80 / 80 / 0 |
| 1024 | 1 | 708672992 | 8106880 | 130 | 80 / 80 / 0 |
| 1024 | 2 | 673758240 | 7410048 | 130 | 80 / 80 / 0 |

The base is the schema-v4 behavior reported by the issue: its idle and peak
fields remain zero. The schema-v5 Python decoder retains explicit schema-v4
compatibility so the base and candidate can be compared with the same harness.

## Verification

Final candidate verification:

```text
gpu_node, inside gpu run:
  make core-profile-test -j8 && ./build/core_profile_test
  core_profile_test: PASS

local:
  python3 -m pytest -q python/tests/test_core_profile.py \
    python/tests/test_core_profile_source.py
  15 passed in 0.02s
```

The CUDA test includes a deterministic 600 ns known-idle window with a 500 ns
longest interval, concurrent enter/leave by all 80 workers, capture-boundary
activity, duplicate-close behavior, and a scoreboard peak/current assertion.
