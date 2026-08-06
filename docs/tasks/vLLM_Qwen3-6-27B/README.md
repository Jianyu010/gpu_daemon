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

**Compilation verified** 2026-08-06 with nvcc 12.3 in
`nvidia/cuda:12.3.1-devel-ubuntu22.04` (linux/amd64 under emulation on macOS):

- `tests/qwen27b_ops/example_workerop.cu` and `tests/qwen27b_kernel_test.cu`
  compile clean (`-arch=sm_80 -rdc=true`).
- `make qwen27b-kernel-test` builds and links the full target.
- `./build/qwen27b_kernel_test --list` works without a GPU; running without one
  exits 2 with `FATAL: tapid::InitRegistries() failed (no GPU?)` rather than
  crashing.
- The contract header's `static_assert` tripwire fires with the exact intended
  message while `TOKEN_COL_CAP` is still 8192.

Both required preconditions were applied temporarily for that build and are
**not** committed: the `config.cuh` change (task L1) and the one-line fix for
[#70](https://github.com/Jianyu010/gpu_daemon/issues/70).

Still unverified: **nothing has run on a GPU.** Python side is 49 tests green.
First task on the node is `./scripts/kdev.sh example_scale`.

Pull the CUDA image via a mirror if Docker Hub times out:

```bash
docker pull --platform linux/amd64 docker.m.daocloud.io/nvidia/cuda:12.3.1-devel-ubuntu22.04
```
