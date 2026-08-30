# Issue 152 Worker-idle Profiler Results

## Verdict

The worker-owned probe restores the missing observations in real captures:
`all_workers_idle_ns`, longest/entry counts, and per-scoreboard peak workers all
become non-zero while final active workers returns to zero. Correctness also
matches the base at 4, 64, and 1024 tokens.

The candidate does **not** pass the lifecycle acceptance and must remain open and
unmerged. Independent review found that acknowledging only the workers could
race a delayed JobIssuer write during whole-sidecar reset. The corrected protocol
publishes mode Off, drains all 80 workers, and requires a separately tagged
JobIssuer acknowledgement before replacement. In a real warmup-to-measurement
transition the workers reach `80/80`, but JobIssuer does not reach its safe reset
point within 10 seconds. The protocol fails closed with:

```text
ERROR: core-profile reset could not quiesce all device writers
       (workers 80/80, issuer missing)
```

Weakening that barrier would restore benchmark completion by reintroducing the
sidecar race. Therefore no final-revision wall result can prove acceptance.

## Exact inputs and artifacts

| Build | Git commit | Library SHA-256 |
| --- | --- | --- |
| Base | `3846b2979f27aab7281883a0190cde1971720650` | `388a1656edf48878c776cace38492fbeadb924d03e239238d5e917477df0dee4` |
| Exploratory candidate before reset review | `009269107b1ecace07390218345f836cef99da92` | `a24c0015e11ac69c2b41df509f0edb9b2fe54d50d2bfabfc66174c44e5573861` |
| Reviewed, fail-closed candidate | `57ddc17b9` | `d1735b39ca0c086d57aba59abb4a5eb9b53fec29cf62a8c9e47ed331609d8bce` |

Libraries and raw reports are retained under
`/data/ljy/issue152-idle-profile-bench`. All CUDA execution went through
`gpu run` on `gpu_node`.

The exact final-revision lifecycle reproduction is
`profint-issue152-resetdiag3`. The aborted `profint-issue152-final3-4` group is
from an earlier fail-closed reset iteration. Both complete warmup, then reject
reset before the measured candidate run. Earlier `final2` groups are retained
only to show the probe's functional signal and preliminary performance; they
predate the reviewed reset barrier and are not merge evidence.

## Exploratory A/B before reset review

Each comparison used one warmup and one measured aggregate-profile build per
arm, three interleaved rounds, with alternating arm order.

| Tokens | Base rounds (s) | Candidate rounds (s) | Base median (s) | Candidate median (s) | Candidate delta |
| ---: | --- | --- | ---: | ---: | ---: |
| 4 | 2.536725, 3.252955, 3.293988 | 2.808385, 2.947937, 3.083170 | 3.252955 | 2.947937 | -9.38% |
| 64 | 3.377767, 3.262825, 3.570815 | 3.456529, 3.421995, 3.517776 | 3.377767 | 3.456529 | +2.33% |
| 1024 | 11.565541, 11.002660, 11.832788 | 10.994969, 11.710826, 11.078409 | 11.565541 | 11.078409 | -4.21% |

The base/candidate `rel_rms` values are identical within each token count:
`0.003905663000` at 4, `0.004228760812` at 64, and `0.019233004853` at 1024.
Every exploratory report has `correctness.ok = true`. The mixed wall direction
and 23.3% 4-token base spread were already insufficient to prove a repeatable
performance improvement even before the lifecycle defect was found.

## Restored observations

All nine exploratory candidate captures ended with 80 workers in the idle fleet,
zero active workers, and a peak of 80 active workers on the used scoreboard.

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

The base is schema v4 and retains the zero idle/peak behavior from the issue.
The schema-v5 Python decoder explicitly supports v4 so both layouts can be read
by the same harness.

## Verification

Final fail-closed candidate verification:

```text
gpu_node, inside gpu run:
  make core-profile-test -j8 && ./build/core_profile_test
  core_profile_test: PASS

local:
  python3 -m pytest -q python/tests/test_core_profile.py \
    python/tests/test_core_profile_source.py
  15 passed in 0.03s

real warmup -> measurement reset:
  workers 80/80, issuer missing
  measured run rejected before capture
```

The CUDA gate covers a deterministic 600 ns known-idle window with a 500 ns
longest interval, concurrent fleet boundaries, idempotent close, balanced
scoreboard activity, and a delayed-writer/reset race. These focused contracts
pass; the real persistent JobIssuer lifecycle is the blocking acceptance failure.
The reset success path is therefore logic-reviewed rather than integration-tested
and must gain a real persistent-kernel success case before any future merge.
