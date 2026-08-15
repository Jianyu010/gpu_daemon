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

### Continuation status (2026-08-14)

The week-1 snapshot below is historical. The current single-GPU path has moved
past it:

- DenseWeight runtime, GDN DenseWeight, and the one-layer `GDN -> MLP` Python
  pipeline have landed through PRs #100, #103, and #101.
- PR #105 supplies the reduced-width FullAttention WorkerOps/SOP baseline;
  PR #106 adapts all seven FA weights to the layer-scoped DenseWeight path.
- PR #107 composes `FullAttention -> MLP` as one transformer layer at the same
  `layer_idx`.
- This continuation adds the next acceptance gate as eight SOP steps:
  `3 x (GDN -> MLP) -> 1 x (FullAttention -> MLP)`, with an independent final
  output oracle and separate DenseWeight bindings for layers 0 through 3.
- The full 64-layer gate folds that same cadence into ONE REPEAT section.
  Direction 1 (issue #111) adds a per-step `layer_delta` to `Step` so an 8-step
  body `[GDN, MLP, GDN, MLP, GDN, MLP, FA, MLP]` with delta `{0,0,1,1,2,2,3,3}`,
  `count=16`, `stride=4` unrolls to all 128 steps with distinct `layer_idx` 0..63.
  That required `MAX_SECTION_STEPS` 7->8 and `CMD_PAYLOAD_BYTES` 328->336 in
  `include/config.cuh`. The case is `python/tapid/bench/cases/qwen27b_sixty_four_layer.py`
  (15 folded groups + an explicit flat tail so the terminal lands on layer 63's
  MLP); its test is `python/tests/test_qwen27b_sixty_four_layer_case.py`.

This is still reduced-width FP32 prefill validation. Production 5120/17408
widths, checkpoint loading, BF16, decode/KV cache, multi-GPU, and vLLM serving
remain outside the evidence above.

### Real-weight BF16 continuation (2026-08-14)

- Runtime DenseWeight and Qwen WorkerOps now select F32/BF16 from tensor and
  activation metadata instead of assuming F32.
- Production and reduced GDN/FullAttention/MLP SOPs have explicit F32/BF16
  registrations; the Python pipeline chooses the matching registration from
  the case or `--dtype` policy.
- `tests/tools/qwen36_real_weights/qwen36_mlp_gate.py` is the repository-owned
  checkpoint correctness tool. It validates one real Qwen3.6-27B dense MLP at
  production 5120/17408 dimensions against a PyTorch oracle and emits a
  provenance-complete JSON report.
- The tool is intentionally test-only. Production checkpoint conversion and
  vLLM integration remain outside this task's maintained boundary.

GPU evidence (A800, physical GPU 5 mapped to container logical GPU 0): official
`Qwen/Qwen3.6-27B` revision
`6a9e13bd6fc8f0983b9b99948120bc37f49c13e9`, layer 0, checkpoint BF16,
production `5120 -> 17408 -> 5120` MLP passed against the PyTorch oracle with
four input rows, `atol=rtol=1e-2`, and `max|err| = 9.765625e-04`. The committed
tool regenerates the ignored JSON provenance report under `golden/real/`.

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
