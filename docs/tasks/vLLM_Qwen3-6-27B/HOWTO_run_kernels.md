# HOW-TO — write a kernel, run it, compare it to PyTorch

Audience: kernel developers on the Qwen3.6-27B port.
Companion to `WORKPACKAGE_week1_qwen27b.md` (who does what) — this doc is *how*.

**The whole loop is one command:**

```bash
./scripts/kdev.sh rmsnorm
```

That generates goldens if missing, builds, runs on the GPU, diffs your kernel
against PyTorch, and prints a per-kernel PASS/FAIL with the max absolute and
relative error. Nothing else to remember.

---

## 0. First run (do this once, verify your setup)

```bash
./scripts/kdev.sh example_scale
```

`example_scale` is a template kernel that already exists and already passes. If
it is green, your toolchain, goldens, GPU, and harness are all working, and any
later failure is your kernel. If it is *not* green, stop and fix that first —
do not start writing a real kernel on a broken setup.

Expected output:

```
== generating goldens (tiny)
== building qwen27b-kernel-test (ARCH=sm_89)
== running (GPU=0, timeout=300s)
qwen27b_kernel_test  (goldens: golden/tiny)
  [PASS] example_scale      [golden] max_abs=0.000e+00 max_rel=0.000e+00 ...

ALL PASS  1 passed, 0 failed, 0 skipped
```

---

## 1. The mental model

You write exactly two things and one registration line:

| You write | What it is |
| --- | --- |
| A `__device__` body | `bool Body(tapid::TileCtx&)` — pure math |
| A `KernelDescriptor` | arity + dependency + dim rule |
| `REGISTER_WORKER_OP(...)` | one line |

You do **not** write: a kernel launch, a scheduler hook, a queue interaction, a
weight lookup, a memory allocation, or anything in `src/`. The core wrapper
stamps every pointer onto `TileCtx` before your body runs.

Everything arrives pre-stamped:

```cpp
ctx.in(0), ctx.in(1)              // inputs           (const float*)
ctx.weight(0..2)                  // weights          (const float*)
ctx.out()                         // output           (float*)
ctx.row_beg, ctx.row_end          // your tile's rows
ctx.col_beg, ctx.col_end          // your tile's cols
ctx.K, ctx.N                      // runtime inner / output dims
ctx.in_stride, ctx.out_stride, ctx.weight_stride
ctx.tl.linear_id, ctx.tl.stride   // block-parallel loop coordinates
```

---

## 2. Add a kernel — three edits

### Edit 1: write the body

Copy `tests/qwen27b_ops/example_workerop.cu` to a new file in the same
directory. The Makefile globs `tests/qwen27b_ops/*.cu`, so a new file is
picked up with no build-system change.

```cpp
#include "tapid/worker_op.cuh"
#include "models/qwen27b_contract.cuh"

namespace {

__device__ bool MyKernelBody(tapid::TileCtx& ctx)
{
    if (ctx.in(0) == nullptr || ctx.out() == nullptr) return false;

    const uint32_t n_rows = ctx.row_end - ctx.row_beg;
    const uint32_t n_cols = ctx.col_end - ctx.col_beg;
    for (uint32_t k = ctx.tl.linear_id; k < n_rows * n_cols; k += ctx.tl.stride) {
        const uint32_t r = ctx.row_beg + k / n_cols;
        const uint32_t c = ctx.col_beg + k % n_cols;
        ctx.out()[(uint64_t)r * ctx.out_stride + c] = /* ... */;
    }
    return true;
}

constexpr tapid::KernelDescriptor MY_DESC{
    /*n_inputs=*/1u, /*n_weights=*/1u,
    StageDependency::RowStripe,
    tapid::KernelDimRule::Identity};

}  // namespace

REGISTER_WORKER_OP(qwen27b_my_kernel, qwen27b::op::MyKernel, MyKernelBody, MY_DESC);
```

**The op id (`qwen27b::op::MyKernel`) and the descriptor are already frozen** in
`include/models/qwen27b_contract.cuh` §3–§4. Use them as written. If you believe
one is wrong, that is a conversation with the Lead, not an edit.

### Edit 2: wire it into the runner

`tests/qwen27b_kernel_test.cu`, `kKernels[]` — one row. Most are already there,
commented out; uncomment yours.

```cpp
{"rmsnorm", qwen27b::op::RmsNorm, /*n_in=*/1, /*n_wt=*/1,
 {"x", nullptr}, {"weight", nullptr, nullptr}, "expected", 1e-4f, 1e-4f},
```

The strings are **golden tensor names**. `"x"` binds to `ctx.in(0)`, `"weight"`
to `ctx.weight(0)`, `"expected"` is what you are compared against. Shapes are
derived from the golden — nothing to keep in sync by hand.

### Edit 3: run it

```bash
./scripts/kdev.sh rmsnorm
```

---

## 3. Where the goldens come from

`python/tapid/phase5b/golden_cases.py` holds a PyTorch reference implementation
for every kernel. **Those functions are the executable spec.** If your kernel
disagrees with one, one of the two is wrong, and the argument is settled by
reading that file — not by reading your kernel.

Regenerate any time:

```bash
python scripts/gen_golden.py --out golden          # tiny tier
python scripts/gen_golden.py --tier real --out golden   # real 27B widths
```

Two tiers:

- **tiny** — committed. Deliberately awkward shapes (37 rows, not a multiple of
  any block dim) so tiling edge cases surface immediately.
- **real** — true 27B widths. Not committed (one gate weight is 356 MiB).
  Generate on the node, run with `./scripts/kdev.sh --real <kernel>`.

**Get green on tiny first.** A kernel that fails on tiny will fail on real, more
slowly and less legibly.

---

## 4. Reading the output

```
[PASS] rmsnorm   [golden] max_abs=4.768372e-07 max_rel=9.484e-08 at idx 641
                 (got 5.02784395, want 5.02784443); nonfinite=0 of 4736
```

| Symptom | Almost always means |
| --- | --- |
| `max_abs` ~1e-7 | Correct. FP32 rounding. |
| `max_abs` huge, `nonfinite=0` | Wrong formula, or wrong stride. |
| `nonfinite != 0` | Read past the end of a buffer, or divide by zero. |
| `SHAPE MISMATCH` | Your `n_in`/`n_wt` row disagrees with the golden. |
| `[FAIL] ... NOT REGISTERED` | `REGISTER_WORKER_OP` missing, or wrong op id. |
| Error at `idx 0` only | Off-by-one at the tile origin. |
| Error only in the last rows/cols | Tile-boundary clamp — check `row_end`/`col_end`. |
| `TIMED OUT` | Infinite loop, or a wrong `StageDependency`. |

### The special one

```
>>> DIAGNOSIS: output matches the OVERWRITE BUG. This body assigns where it
>>> must ACCUMULATE. See qwen27b_contract.cuh §5 (residual convention).
```

`DownAccum` and `OutProjAccum` must **add the residual**, which arrives as
`ctx.in(1)` (the SOP source):

```cpp
out[i] = computed + ctx.in(1)[i];
```

A body that omits the add silently drops the residual — the model still runs and
produces plausible-but-wrong output. The golden carries the dropped-residual
result as a separate tensor so the runner names this failure directly instead of
leaving it to review.

**These two kernels are BLOCKED** until the core change in
issue #68 (https://github.com/Jianyu010/gpu_daemon/issues/68) lands: today `ctx.in(1)` is `nullptr` at any
stage > 0. Every other kernel is unblocked. Do not build a workaround.

---

## 5. Choosing the descriptor — not free parameters

Both fields are already decided for your kernel in the contract header. This is
why they are what they are.

**`produces_dep`** — what the *next* stage must wait for. Weakest legal value:

| Value | Next stage waits for | Use for |
| --- | --- | --- |
| `TileLocal` | my same tile only | elementwise (SiLU, gate, add) |
| `RowStripe` | all columns of its row | row reductions, GEMM, norms, softmax |
| `CrossStripe` | row and column | rare |
| `FullBarrier` | all of my jobs | before a sequential scan |

Too strong serializes; too weak races silently.

`GdnConvSiLU` declares `FullBarrier` and that is **not** conservatism: the GDN
scan is sequential over sequence positions, and `StageDependency` has no "all
previous rows" value — `RowStripe` only gates on all *columns* of the consumer's
own row. FullBarrier is the only value that gives the scan a fully materialized
input.

**`dim_rule`** — how `params.gemm.{tile_m,tile_n,tile_k}` become your strides:

| Value | Gives | Use for |
| --- | --- | --- |
| `Identity` | `cols = inner_K = tile_k` | same in/out width (norms, elementwise) |
| `GemmLike` | `cols = tile_n`, `K = tile_k` | distinct in/out width (all projections) |
| `LegacySquare` | hardcoded 8192 | never — legacy |

Get `dim_rule` wrong and every load lands at the wrong offset. No crash, just
garbage.

---

## 6. Weight layout — read before your first GEMM

Hugging Face stores projections as `[out_features, in_features]`. The TAPID GEMM
bodies index B **k-major**, `[in, out]` — see `Wg[global_k * N + global_col]` in
`src/kernels/expert_ffn.cu`.

Every golden ships both, so the transpose is explicit and testable:

- `w_hf` — `[out, in]`, the HF layout
- `w_kmajor` — `[in, out]`, what TAPID indexes

**Bind `w_kmajor` in your `kKernels[]` row.** Transpose happens at load; do not
add a transposed-B path this week. `ctx.transpose_b` exists but is hardwired to 0
and ignored by the FFN bodies — do not rely on it.

---

## 7. Rules that will get your PR bounced

1. **Public headers only.** Kernel TUs include `tapid/*.cuh` and
   `models/qwen27b_contract.cuh`. Never `host_scheduler.cuh`,
   `scheduler_daemons.cuh`, `device_agent.cuh`, `workers.cuh`,
   `data_substrate.cuh`, or `kernels/...`. Check with `make sdk-boundary-lint`.
2. **Do not edit TAPID core.** Anything in `src/` or the non-`tapid/` headers is
   off limits. Blocked? Tell the Lead; core goes issue → branch → PR.
3. **Do not edit the contract header.** Op ids and descriptors are frozen and
   the other track depends on them.
4. **No kernel is done without a golden diff.** "It looks right" is not a
   result. If your golden does not exist yet, say so and say why.
5. **FP32 only this week.** No BF16 anywhere.

---

## 8. Running on the node

The build machine has no GPU; L20X-4 does. Node facts (from the project memory
note, confirmed 2026-07-10):

- Path: `/home/jylong/GPU_Daemon`
- `nvcc` lives in `/tmp/rtp_cuda_wrap/bin` — put it on `PATH` first
- `ARCH=sm_89`
- **`make clean` first** when a `.cuh` changed: header deps are not tracked
- **One GPU test at a time.** Concurrent runs produce confusing failures.
- **Never trust a piped exit code.** `kdev.sh` deliberately never pipes the
  test's exit status.
- Sync is tar-based; there is no rsync or docker on the node.

```bash
export PATH=/tmp/rtp_cuda_wrap/bin:$PATH
cd /home/jylong/GPU_Daemon
./scripts/kdev.sh --clean rmsnorm
```

If a GPU test times out, check `/proc/loadavg` before debugging your kernel —
this is a shared node, and tenant CPU load has produced spurious timeouts before
(issue #65).

---

## 9. Beyond one kernel — running a whole layer

Kernel-level goldens are the day-to-day loop. Once your kernels are green, the
layer gets assembled through the TAPID facade. That path is Intern A's A6–A8 and
follows `tests/phase5a_step6p5_full_procedure_test.cu`, which is the worked
example of the full sequence:

```cpp
HostScheduler scheduler;
scheduler.Initialize(gpu_ids, n);
scheduler.LaunchAll();

tapid::TapidRuntime rt(scheduler);
rt.dump_config();                     // confirm your SOP/WorkerOP registered
rt.load_model(manifest, timeout);     // installs the layer-shape program
auto h = rt.feed(batch);              // push rows in
auto out = rt.gather(h, timeout);     // pull rows out
```

`rt.dump_config()` is the first thing to check when a layer misbehaves: if your
SOP or WorkerOP is not in `registered`, it never got linked in, and nothing
downstream will make sense.

The developer-TU layout to copy is `tests/phase5a_step6p5_kernels/` — separate
TUs for WorkerOPs, SOPs, and the layer-shape template, plus a shared vocabulary
header. Its `README.md` documents the same persona boundary this doc describes.

---

## 10. Status of this document

**Compilation is verified** (nvcc 12.3, `-arch=sm_80 -rdc=true`, in
`nvidia/cuda:12.3.1-devel-ubuntu22.04`): both kernel TUs compile, the full
`qwen27b-kernel-test` target builds and links, `--list` works without a GPU, and
a GPU-less run exits 2 with a clean FATAL rather than crashing. Golden generation
is verified too — the C++ loader parses what Python writes, and a C++ RMSNorm
matches the PyTorch golden to 4.8e-7.

**Nothing has run on a GPU.** That is still the open item.

Note issue [#70](https://github.com/Jianyu010/gpu_daemon/issues/70): a minimal
SDK-only TU currently fails to compile because `tapid/worker_op.cuh` uses
`printf` without including `<cstdio>`. Until that lands, add `#include <cstdio>`
at the top of your kernel TU.

**First task on the node: run `./scripts/kdev.sh example_scale` and fix whatever
breaks.** Until that is green, this doc is a proposal, not a procedure.

Also note: the contract header's `static_assert`s fail until the Lead's
`config.cuh` change lands (`TOKEN_COL_CAP` 8192 → 17408, `N_ROWS_BUFFER` 8192 →
1024). That is an intentional tripwire, not breakage.
