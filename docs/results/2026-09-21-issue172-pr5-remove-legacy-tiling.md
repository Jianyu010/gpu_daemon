# Issue #172 PR5: remove legacy tiling-plane evidence

Date: 2026-09-21

Branch: `codex/issue-172-remove-legacy-tiling`

Preceding branch/PR: `codex/issue-172-gdn-chunked-scan` / PR #182

## Scope

PR5 removes the retired standalone tile-geometry registration plane and its
host/device mirrors. Model and SDK fixtures now describe tiling through the
SOP-owned `REGISTER_SOP_TILING` callbacks. The dynamic graph remains the
runtime authority; the compatibility graph test path derives its default
geometry locally and the dump gate now exercises `BuildDynamicGraphProgram`.

## Verification

Local gates:

```text
183 passed, 7 skipped                         tests/ut/python
phase5a step3 source contracts: OK
legacy tiling-plane source contract: PASS
git diff --check: clean
```

GPU-node gates (CUDA 13.0, build arch `sm_80`) passed:

```text
graph_builder_test: PASS
runtime_shape_test: 0 failure(s)
core_profile_test: PASS
graph_runtime_test: 8 passed, 0 failed
qwen27b_kernel_test: 15 passed, 0 failed, 0 skipped
sop_test: 43 passed, 0 failed
sdk_dropin_sop_test: 9 passed, 0 failed
sdk_dropin_workerop_test: 6 passed, 0 failed
sdk_dropin_coord_test: 9 passed, 0 failed
sdk_dropin_layer_shape_test: 14 passed, 0 failed
test_bench_abi.py: 7 passed
sop_gate_test --dump-graph gdn: PASS
tapid-profile-pyshim: built successfully
```

The final active-source scan is clean for the retired registration macro,
types, host lookup, plane, and device-table names. This PR establishes the
registry/API migration only; it makes no throughput or speedup claim.
