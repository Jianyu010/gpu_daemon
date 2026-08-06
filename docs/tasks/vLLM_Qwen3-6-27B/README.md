# vLLM / Qwen3.6-27B integration task

Engineering task tracking for running **Qwen3.6-27B (dense)** on TAPID and
standing it up as a vLLM backend. Distinct from `docs/architecture/phase5_engine/`,
which is the substrate's own design record — this directory is delivery work.

| Doc | For |
| --- | --- |
| [WORKPACKAGE_week1_qwen27b.md](WORKPACKAGE_week1_qwen27b.md) | Who does what, week 1. Read first. |
| [HOWTO_run_kernels.md](HOWTO_run_kernels.md) | Write a kernel, run it, compare to PyTorch. |

## Code this task owns

| Path | What |
| --- | --- |
| `include/models/qwen27b_contract.cuh` | frozen op ids, `KernelDescriptor`s, dims, residual convention |
| `include/models/golden_loader.cuh` | C++ `.tapidgold` reader + comparator |
| `tests/qwen27b_ops/` | kernel-developer TUs (public SDK headers only) |
| `tests/qwen27b_kernel_test.cu` | golden-driven runner |
| `scripts/kdev.sh` | one-line build + run + compare |
| `scripts/gen_golden.py` | golden generator |
| `python/tapid/phase5b/golden.py`, `golden_cases.py` | container + PyTorch reference implementations |
| `python/tapid/phase5b/qwen27b.py` | HF config/hook bindings, fixtures |

## Open core issues

- [#68](https://github.com/Jianyu010/gpu_daemon/issues/68) — expose the SOP source as `in[1]` at stages > 0 (residual carrier). **Blocks `OutProjAccum` / `DownAccum`.**
- [#69](https://github.com/Jianyu010/gpu_daemon/issues/69) — in-process device-pointer API for the vLLM datapath.

## Status

Nothing here has been compiled or run on a GPU. The Python side (49 tests) and
the golden format round-trip are verified on CPU. First task on the node is
`./scripts/kdev.sh example_scale`.
