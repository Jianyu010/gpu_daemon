# tests/

Everything that exercises the runtime, organized by how much of the stack it stands up.
`tests/` is the one tree with no dependency restriction — it is what exercises everything
else, and may include `core`, `models`, `tools`, and the SDK freely.

## Layout

```text
common/                    shared harness (golden_loader.cuh — host-side .tapidgold reader)
golden/                    checked-in golden inputs/outputs (tiny/ and real/)
ut/                        single-component unit tests — no daemon, no GPU launch
  core/                    core data structures and contracts
  core/sdk/                SDK drop-in compilation tests
  models/                  model-format and kernel unit tests
  python/                  ABI guards and live client tests
  source_contracts/        source-level boundary checks (shell + python lints)
st/                        full-runtime end-to-end tests — real daemon / IPC
  core/                    pipeline, sop, wheel, movement, coord E2E runners
  core/step6p5/            Phase 5a step 6.5 full-procedure test
  models/                  sop_gate_test.cu and pipeline_cases/
  models/pipeline_cases/   Python pipeline cases driven by scripts/pdev.sh
  real_weights/            real-weight comparison scripts (Qwen3.6-27B)
```

`tests/ut/` and `tests/st/` are the split that matters: `ut/` compiles one component at a
time and never stands up a daemon; `st/` boots the real runtime (or the IPC path) and
drives it end to end. `tests/common/` holds the shared golden loader used by both.

## Adding a test

* Single component, no daemon: put it under `tests/ut/` in the matching `core/`,
  `core/sdk/`, `models/`, or `python/` subdirectory.
* Full runtime / IPC / pipeline: put it under `tests/st/`.
* A Python pipeline case for the Qwen model: add it under
  `tests/st/models/pipeline_cases/` and run it through `scripts/pdev.sh`.
* Golden data: new `.tapidgold` files go in `tests/golden/tiny/` (synthetic) or
  `tests/golden/real/` (real weights); read them with `tests/common/golden_loader.cuh`.

The broader CPU+GPU gate sweep is `scripts/run_gates.sh`; the kernel/SOP/pipeline loops
are `scripts/kdev.sh`, `scripts/sdev.sh`, and `scripts/pdev.sh`.