# RMSNorm — B1 deliverable (Qwen3.6-27B Week 1)

> Track: Intern B. Kernel id `qwen27b::op::RmsNorm = 64`.
> Contract: [`include/models/qwen27b_contract.cuh`](../../../include/models/qwen27b_contract.cuh) §3.
> Authority for "how to run": [`HOWTO_run_kernels.md`](HOWTO_run_kernels.md).

## 1. What this is

The RMSNorm WorkerOP is the normalization primitive every Qwen3.6-27B layer
uses twice (once before the token mixer, once before the MLP). It is **B1** in
the Week-1 work package and is the day-1 dependency for Track A's mixer stage 0.

This document records: the math, the WorkerOP descriptor, the golden test
mechanism, the verification I actually ran, and the honest boundary of what is
and is not proven.

## 2. The math

```
y[i] = x[i] * rsqrt(mean(x²) + eps) * weight[i]
```

- `mean(x²)` is over the last dim (the hidden width), per row.
- accumulation is **FP32** for the whole week-1 slice (Qwen3.6-27B sets
  `mamba_ssm_dtype: float32` for the GDN scan; the same FP32 discipline applies
  to norms this week).
- `eps = 1e-6` (Qwen3.6 `rms_norm_eps`).

The PyTorch reference in [`golden_cases.py::ref_rms_norm`](../../../python/tapid/phase5b/golden_cases.py):
```python
def ref_rms_norm(x, weight, eps):
    v = x.float()
    var = v.pow(2).mean(-1, keepdim=True)
    return v * torch.rsqrt(var + eps) * weight.float()
```

## 3. The WorkerOP (frozen contract)

```cpp
// include/models/qwen27b_contract.cuh
namespace qwen27b::op {
inline constexpr FuncType RmsNorm = (FuncType)64;
}
```

Descriptor (contract §4, frozen — do not change):
```cpp
constexpr KernelDescriptor RMSNORM_DESC{
    /*n_inputs=*/1u, /*n_weights=*/1u,
    StageDependency::RowStripe,        // next stage waits for all columns of the row
    KernelDimRule::Identity};          // cols = inner_K = tile_k (in/out same width)
```

The body is a warp-per-row reduction:
- one warp owns a complete row (full-mask shfl reduction),
- `square_sum` accumulated per lane, then a 5-level `__shfl_down_sync` reduces
  across the 32 lanes, `__shfl_sync(...,0)` broadcasts `rsqrtf(mean + eps)`,
- each lane writes `x * inv_rms * scale`.
- guards refuse partial-column jobs (`K != N`, `col_beg != 0`, `col_end != N`),
  null pointers, zero width, and non-warp-multiple thread layout.

(This body already exists on the `main` branch as `clients/qwen36/rmsnorm_workerop.cu`
under op id 64; the vllm branch reuses the same id. The math is identical to the
golden reference above.)

## 4. The golden test — how a kernel is declared done

No kernel is done without a `.tapidgold` diff. The loop is one command on a GPU
node:

```bash
python scripts/gen_golden.py --case rmsnorm --out golden   # generate tiny tier
./scripts/kdev.sh rmsnorm                                    # build + run on GPU + diff vs PyTorch
```

Expected output (per upstream HOWTO §9):
```
[PASS] rmsnorm   [golden] max_abs=4.8e-7 max_rel=... at idx ...; nonfinite=0
```

The `.tapidgold` format is self-describing (magic `TPGD`, version, then
`{name, dtype, shape, nbytes, raw}` per tensor). The C++ reader is
[`include/models/golden_loader.cuh`](../../../include/models/golden_loader.cuh);
the runner is [`tests/qwen27b_kernel_test.cu`](../../../tests/qwen27b_kernel_test.cu).
The runner binds golden tensors by name: `"x"→ctx.in(0)`, `"weight"→ctx.weight(0)`,
`"expected"→` what your output is compared against at `atol=rtol=1e-4`.

## 5. What I actually verified (this machine)

This machine has **no nvcc and no GPU**, and `git push` to the fork is blocked
(`github.com:443` unreachable; only `gh api` works). So I could not run the C++
`.tapidgold` runner on a GPU. What I *could* and did run — a three-way numerical
cross-check on the **golden data itself**:

| Check | A vs B | max_abs | verdict |
| --- | --- | ---: | --- |
| PyTorch native `rms_norm` | golden `expected` | 0.000e+00 | identical (same formula) |
| main-branch CPU oracle (float64 accum, NumPy) | golden `expected` | 4.768e-7 | PASS (FP32 rounding) |
| PyTorch native | main-branch CPU oracle | 4.768e-7 | PASS (cross-check) |

Commands, reproducible here:
```bash
python scripts/gen_golden.py --case rmsnorm --out "$TEMP/qwen_golden"
python scripts/verify_rmsnorm_golden.py   # prints the table above
```

Interpretation:
- The **PyTorch golden is internally consistent** (generator's `ref_rms_norm`
  equals native `rms_norm` to 0).
- The **main-branch F32 warp RMSNorm math is correct** — its CPU oracle
  (float64-accumulated, the strictest reference) matches the PyTorch golden to
  4.768e-7, exactly the `~4.8e-7` the upstream HOWTO predicts. This is FP32
  reduction-order noise, not a formula error.

## 6. What is NOT yet proven (honest boundary)

- ❌ **GPU golden PASS** — `tests/qwen27b_kernel_test` has not run on a GPU
  here. The body-to-golden comparison at `atol=1e-4` on-device is the
  authoritative gate and must run on the L20X node via `./scripts/kdev.sh rmsnorm`.
- ❌ **Compilation on this branch** — `qwen27b_contract.cuh`'s `static_assert`s
  fire until the Lead's `config.cuh` change (L1: `TOKEN_COL_CAP 8192→17408`,
  `N_ROWS_BUFFER 8192→1024`) lands. The upstream README reports compile-verified
  in Docker nvcc 12.3, but I have not reproduced it.
- ❌ **issue #70** — `tapid/worker_op.cuh` needs `#include <cstdio>` for a
  minimal SDK-only TU to compile; not yet fixed.

So B1's correct status is: **dev-done, GPU-test blocked** (🟧), not done-done (🟩).

## 7. Files this deliverable touches / adds

| Path | Status | Purpose |
| --- | --- | --- |
| `include/models/qwen27b_contract.cuh` | from branch | frozen op id 64 + descriptor |
| `include/models/golden_loader.cuh` | from branch | C++ `.tapidgold` reader |
| `python/tapid/phase5b/golden.py` | added (from branch) | golden container read/write |
| `python/tapid/phase5b/golden_cases.py` | added (from branch) | PyTorch reference impls |
| `python/tapid/phase5b/reference_harness.py` | added (from branch) | week-2 harness (dep of `__init__`) |
| `python/tapid/phase5b/qwen27b.py` | added (from branch) | HF config bindings |
| `scripts/gen_golden.py` | added (from branch) | golden generator |
| `scripts/verify_rmsnorm_golden.py` | **new (mine)** | three-way RMSNorm cross-check |
| `golden/tiny/rmsnorm.tapidgold` | generated | the golden dataset |
| `docs/tasks/vLLM_Qwen3-6-27B/TASK_TRACKER.md` | **new (mine)** | progress tracker |
| `docs/tasks/vLLM_Qwen3-6-27B/RMSNorm_README.md` | **new (mine)** | this file |

## 8. Next step for B1 → done

On the L20X node (after Lead's L1 config + #70 land):
```bash
./scripts/kdev.sh rmsnorm
```
Green `[PASS]` ⇒ flip B1 to 🟩 in `TASK_TRACKER.md`, then start B2 (weight stub).
