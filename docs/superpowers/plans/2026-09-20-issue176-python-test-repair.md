# Issue 176 Python Test Repair Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace or remove all eight stale Python-unit tests from issue #176 and remove their Makefile deselections.

**Architecture:** Keep production code unchanged. Replace source-spelling checks with tests of current profiler topology, ABI word separation, parsed build flags, deterministic analytic goldens, and sigmoid-gate semantics; delete only the rejected capacity experiment assertion.

**Tech Stack:** Python 3, pytest, C++/CUDA source-contract inspection, GNU Make.

---

### Task 1: Repair graph-era core-profile contracts

**Files:**
- Modify: `tests/ut/python/test_core_profile_source.py`

- [ ] Replace queue/promoter/SBW assertions with current issuer phase, graph acquisition, worker lifecycle, and retired-symbol absence assertions.
- [ ] Run the three profile tests and verify they pass.

### Task 2: Repair model and build source contracts

**Files:**
- Modify: `tests/ut/python/test_fa_denseweight_case.py`
- Modify: `tests/ut/python/test_gdn_sop_source.py`
- Modify: `tests/ut/python/real_weights/test_qwen36_prefill.py`

- [ ] Verify DenseWeight metadata and role words by ABI position and decoder behavior.
- [ ] Parse Makefile flag sets and assert required tokens independently.
- [ ] Match the attention gate operation semantically and retain its numerical oracle.
- [ ] Run the focused tests and verify they pass.

### Task 3: Repair golden and capacity expectations

**Files:**
- Modify: `tests/ut/python/test_phase5b_golden.py`
- Modify: `tests/ut/python/real_weights/test_qwen36_pp_benchmark.py`

- [ ] Reframe GDN scan reproducibility around the shipped analytic artifact and its current shape.
- [ ] Delete the test requiring the rejected 60/15 build configuration.
- [ ] Run the focused tests and verify they pass.

### Task 4: Remove deselections and verify the suite

**Files:**
- Modify: `Makefile`

- [ ] Remove `PYTEST_PYTHON_UNIT_DESELECT` and run the repaired targets.
- [ ] Run `make test-python-unit` and require zero failures and zero deselections.
- [ ] Run `git diff --check`, inspect the diff, and commit the completed repair.

