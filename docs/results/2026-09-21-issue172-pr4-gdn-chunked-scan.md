# Issue #172 PR4: chunked GDN scan evidence

Date: 2026-09-21

Branch: `codex/issue-172-gdn-chunked-scan`

Preceding branch/PR: `codex/issue-172-issuer-handoff` / PR #181

## Scope

PR4 changes only the GDN sequence-scan decomposition and its state handoff.
The scan remains numerically ordered: each row chunk runs the original
recurrence in increasing row order, writes its final `[NV,DV,DK]` state to the
unused physical tail of the output slab, fences it, and publishes a
generation-tagged per-head epoch. The dynamic graph gives each later chunk an
additional same-stage dependency, so a worker cannot park on a later chunk
before the first chunk has run.

The logical output extent is unchanged. The `Job` ABI is unchanged; the
scoreboard generation is copied into `TileCtx` as body-visible protocol
metadata. A full-row fallback remains available when the sidecar contract is
not present.

## Verification

Local gates:

```text
182 passed, 7 skipped                         tests/ut/python
core_model_boundary: OK
git diff --check: clean
```

GPU-node gates (`sm_89`, CUDA 13.0) passed:

```text
runtime-shape-test
graph-builder-test
graph-runtime-test: 8 passed, 0 failed
qwen27b-kernel-test: 15 passed, 0 failed, 0 skipped
core-profile-test: PASS
scripts/sdev.sh gdn: 1 passed, 0 failed; FP32 max|err|=2.980e-08
scripts/pdev.sh gdn: 1 passed, 0 failed; FP32 max|err|=2.980e-08
scripts/pdev.sh --dtype bf16 gdn: 1 passed, 0 failed; max|err|=1.186e-03
```

The profile shim used for the fresh PR4 captures was built with:

```text
sha256: a16da28be375d49c9179966298dfcbade799643fd78a4c8aa3af5f752fa5a0e2
```

Fresh full-model profile reports on `gpu_node` are retained under:

```text
/data/ljy/issue172-profile/e2e/pr4-debug-tmux
/data/ljy/issue172-profile/e2e/pr4-timeout
```

The 4-token capture produced four correctness-passing reports (two off and
two aggregate). Aggregate captures contained 781 trace records, zero dropped
records, and no wrap; `qwen27b_gdn_scan` reported 4,608 jobs. The 64-token
capture produced one off and one aggregate correctness-passing report; its
aggregate capture also had 781 records, zero drops, no wrap, and 9,216 GDN
scan jobs. The reduced 257-row F32/BF16 fixtures exercise the multi-chunk
boundary path directly.

These measurements establish correctness and trace integrity only. They are
not presented as a causal speedup claim, and the raw reports are kept for a
later interleaved throughput comparison.
