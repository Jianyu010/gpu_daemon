# PR #90 Review Hardening Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Fix all three unresolved PR #90 review findings without expanding the pipeline scaffold's public API.

**Architecture:** Keep validation at the boundary that owns each invariant: physical CUDA device selection in the FFN case, numerical validity in the shared comparison helper, and expert-id bounds in the C shim. Add focused CPU-only Python regression tests plus a source-order contract for the shim, then rebuild the shared library.

**Tech Stack:** Python 3, pytest, ctypes, PyTorch-compatible test doubles, CUDA C++, GNU Make

---

### Task 1: Honor the selected physical GPU during FFN staging

**Files:**
- Modify: `python/tapid/bench/cases/ffn.py`
- Create: `python/tests/test_bench_ffn.py`

- [ ] **Step 1: Write the failing test**

Create a fake torch module that records the `device` passed to `torch.zeros`, records the device passed to `torch.cuda.synchronize`, and supplies a lightweight fake tensor. Call `_stage_weights` with `session.gpu_ids == [3]` and assert allocation and synchronization both target physical GPU 3 while `bind_expert_pool` still receives logical id 0.

- [ ] **Step 2: Run the test to verify it fails**

Run: `PYTHONPATH=python python3 -m pytest python/tests/test_bench_ffn.py -q`

Expected: FAIL because `_stage_weights` requests `cuda:0` and synchronizes without the selected physical device.

- [ ] **Step 3: Write the minimal implementation**

Use the session mapping directly:

```python
physical_gpu = session.gpu_ids[0]
pool = torch.zeros(
    n_local * expert_elems,
    dtype=torch.float32,
    device=f"cuda:{physical_gpu}",
)
# stage the three regions
torch.cuda.synchronize(device=physical_gpu)
```

Keep `session.bind_expert_pool(0, ...)` unchanged because its argument is a logical device id.

- [ ] **Step 4: Run the test to verify it passes**

Run: `PYTHONPATH=python python3 -m pytest python/tests/test_bench_ffn.py -q`

Expected: PASS.

### Task 2: Reject non-finite comparison inputs and errors

**Files:**
- Modify: `python/tapid/bench/case.py`
- Create: `python/tests/test_bench_case.py`

- [ ] **Step 1: Write the failing tests**

Construct a minimal `Case` and assert `compare` fails for NaN in `got`, infinity in `want`, and subtraction overflow from two finite operands. Assert the reported worst index and values identify the first invalid comparison.

- [ ] **Step 2: Run the tests to verify they fail**

Run: `PYTHONPATH=python python3 -m pytest python/tests/test_bench_case.py -q`

Expected: the NaN case incorrectly passes with `max_err == 0`, proving the regression.

- [ ] **Step 3: Write the minimal implementation**

Import `math`, convert both operands once, and return a failed `Result` immediately when either operand or the derived absolute error is not finite:

```python
got_i = float(got[i])
want_i = float(want[i])
if not math.isfinite(got_i) or not math.isfinite(want_i):
    return Result(case.name, False, math.inf, i, got_i, want_i,
                  detail=f"non-finite comparison at index {i}: got {got_i}, want {want_i}")
err = abs(got_i - want_i)
if not math.isfinite(err):
    return Result(case.name, False, math.inf, i, got_i, want_i,
                  detail=f"non-finite error at index {i}: got {got_i}, want {want_i}")
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `PYTHONPATH=python python3 -m pytest python/tests/test_bench_case.py -q`

Expected: PASS.

### Task 3: Validate expert hints at the C boundary

**Files:**
- Modify: `src/tapid/pyshim.cu`
- Create: `python/tests/test_pyshim_source.py`

- [ ] **Step 1: Write the failing source-boundary test**

Read `src/tapid/pyshim.cu`, isolate the `tapid_submit` function, and assert it contains an `expert_hint >= MAX_EXPERT_ID` rejection before the `HostScheduler::SubmitToken` call. This mirrors the repository's existing source-contract tests while avoiding a GPU requirement.

- [ ] **Step 2: Run the test to verify it fails**

Run: `PYTHONPATH=python python3 -m pytest python/tests/test_pyshim_source.py -q`

Expected: FAIL because no expert-hint bounds check exists.

- [ ] **Step 3: Write the minimal implementation**

Before `SubmitToken`, add:

```cpp
if (expert_hint >= (uint32_t)MAX_EXPERT_ID) {
    SetError("tapid_submit: expert_hint must be less than MAX_EXPERT_ID");
    return TAPID_ERR_ARG;
}
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `PYTHONPATH=python python3 -m pytest python/tests/test_pyshim_source.py -q`

Expected: PASS.

### Task 4: Verify the integrated changes

**Files:**
- Verify: `python/tapid/bench/cases/ffn.py`
- Verify: `python/tapid/bench/case.py`
- Verify: `src/tapid/pyshim.cu`
- Verify: `python/tests/test_bench_ffn.py`
- Verify: `python/tests/test_bench_case.py`
- Verify: `python/tests/test_pyshim_source.py`

- [ ] **Step 1: Run all focused regressions together**

Run: `PYTHONPATH=python python3 -m pytest python/tests/test_bench_ffn.py python/tests/test_bench_case.py python/tests/test_pyshim_source.py -q`

Expected: all tests PASS.

- [ ] **Step 2: Run the existing Python test suite**

Run: `PYTHONPATH=python python3 -m pytest python/tests -q`

Expected: all runnable tests PASS; GPU- or artifact-gated tests may report documented skips.

- [ ] **Step 3: Rebuild the C shim**

Run: `make tapid-pyshim`

Expected: `build/libtapid_py.so` links successfully.

- [ ] **Step 4: Re-run ABI tests against the rebuilt library**

Run: `PYTHONPATH=python python3 -m pytest python/tests/test_bench_abi.py -q`

Expected: all ABI tests PASS.

- [ ] **Step 5: Review the final diff**

Run: `git diff --check && git diff --stat && git status --short`

Expected: no whitespace errors; only the approved documentation, implementation, and tests are changed.
