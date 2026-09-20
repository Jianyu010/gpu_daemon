# `scripts/` — the three development loops, and what each one actually does

`kdev.sh`, `sdev.sh` and `pdev.sh` are the three gates a Qwen3.6-27B kernel or SOP
passes through. Their own header comments and the PR descriptions tell you *how to
run them*. This document tells you *what they are* — which files get compiled into
which binary, what happens at static-init, what the runtime does with your
registration, and which part of TAPID each gate exercises.

If you only want to get a kernel green, read
[`docs/tasks/vLLM_Qwen3-6-27B/HOWTO_run_kernels.md`](../docs/tasks/vLLM_Qwen3-6-27B/HOWTO_run_kernels.md)
instead — it is the task-oriented companion to this file. Come back here when a
gate behaves in a way the HOWTO does not explain, or when you need to reason about
*why* a pass in one loop does not imply a pass in the next.

**Snapshot.** Written against branch `doc_update`, based on `gdn_prefill_e2e`
(`b132dbb`). Two facts below changed recently and are worth naming because older
notes and PR text still say otherwise:

* `sop_gate_test` (i.e. `sdev.sh`) **now links `models/workerop/qwen3_6_27b_dense/*.cu`**. It did
  not until commit `9937076` ("feat: register reduced GDN prefill SOP"), because
  the GDN SOP's stage-0 body (`RmsNorm`) lives in `models/workerop/qwen3_6_27b_dense/`, not in the
  SOP TU. The same commit moved `sop_gate_test` from the `trace` object set to a
  new `sopdev` set.
* The stale comment above `PYSHIM_SRCS` in the `Makefile` still claims those bodies
  are "linked ONLY into `qwen27b_kernel_test` today". That is no longer true.

### Currency audit

Verified 2026-08-12 across **every** local and remote-tracking ref (after
`git fetch --all`). For each file this document describes, the newest commit
touching it anywhere, and whether the base contains it:

| File | Newest commit anywhere | In this base? |
|---|---|:--:|
| `scripts/kdev.sh` | `f97c180` (2026-08-11, `origin/pr-86`) | ❌ **no — see below** |
| `scripts/sdev.sh` | `f5f1d5f` (2026-08-07) | ✅ |
| `scripts/pdev.sh` | `6327ccf` (2026-08-12, PR #90) | ✅ |
| `tests/st/models/sop_gate_test.cu` | `d8b71e0` (2026-08-12) | ✅ |
| `tests/ut/models/qwen27b_kernel_test.cu` | `d4cac9d` (2026-08-12) | ✅ |
| `src/core/host_side/pyshim.cu` | `7c668c3` (2026-08-12, PR #93) | ✅ |
| `Makefile` | `9937076` (2026-08-12) | ✅ |

Two things this rules out, because both come up:

* **The `sdev.sh` wrapper has not changed since 2026-08-07.** What *was* debugged
  recently is the binary it runs: `tests/st/models/sop_gate_test.cu` moved twice on
  2026-08-12 — `7c668c3` (runtime shape consistency + SOP-owned tiling, PR #93)
  and `d8b71e0` (the golden-driven `gdn` case, `FindResidentExpert` extracted from
  `PokePackedWeights`, `StageGdnWeights`). Both are in this base and are what §6.2
  and §9.4 describe.
* **`pipeline_scaffold` (`81d0231`) and `codex/issue-91-runtime-shapes`
  (`5a8b0d2`) are behind, not ahead.** `codex/issue-91-runtime-shapes` has
  byte-identical `src/core/host_side/pyshim.cu` and `python/tapid/bench/session.py` (its
  work landed as PR #93); `pipeline_scaffold` still carries the *pre*-#93 shim —
  `tapid_submit(..., expert_hint, n_rows)` with a `Case.n_rows_submit` legacy flag
  and a `tapid_fetch` with no `out_rows`/`out_cols`. §8 documents the post-#93 API.
  `pr87-source/gdn-prefill-fixes` (`4bb572a`) adds only `rmsnorm_workerop.cu`,
  which this base already has.

**The one real gap: `origin/pr-86` carries unmerged `kdev.sh` changes.** Not in
this base, not in any other branch, and §5.1 does not describe them:

* an environment preflight before anything else — `nvcc`, `python3`, and
  `python3 -c 'import torch'` must all resolve, else it prints
  `PREFLIGHT FAIL: …` and exits **3** (a new exit code; today the script has only
  0 / 2 / 124 / the test's own status);
* `--list` no longer fails when the binary is missing — it sets `DO_LIST=1`,
  builds, then `exec "$BIN" --list` after the build step and stops before the run,
  so listing needs no GPU.

If PR #86 lands, update §5.1's trace and the `--list` row in §3.3.
`multi-dtype-support` also holds a different `kdev.sh`, but that one is *older*
(`49e82a1`, 2026-08-06) — pre-`f5f1d5f`, not a divergence to track.

---

## 0. What lives in `scripts/`

```text
scripts/run_gates.sh      the whole gate sweep (build + GPU gates + source contracts + python unit tests)
scripts/kdev.sh           one WorkerOP body vs a golden
scripts/sdev.sh           one SOP's stage plan through the real daemons
scripts/pdev.sh           the same daemons driven from Python (cases in tests/st/models/pipeline_cases/)
scripts/gen_golden.py     (re)generate golden vectors into tests/golden/
scripts/benchmark/        latency / throughput / profiling; not part of any gate
scripts/research/eplb_sim/  MoE EPLB simulation, archival
scripts/migrate/          relayout tool + per-phase path maps (temporary; see docs/PATH_MIGRATION.md)
```

`scripts/benchmark/` was `scripts/bench/` before the project relayout, and the
real-weight benchmark tools moved there from `tests/tools/qwen36_real_weights/`
without their `qwen36_` prefix:

| Before | Now |
|---|---|
| `scripts/bench/*` (`ceilab.sh`, `profint.sh`, `runint.sh`, `profall.sh`, `buildlib.sh`, the two report scripts) | `scripts/benchmark/` (same names) |
| `tests/tools/qwen36_real_weights/qwen36_prefill_latency.py` | `scripts/benchmark/prefill_latency.py` |
| `tests/tools/qwen36_real_weights/qwen36_pp_2card_benchmark.py` | `scripts/benchmark/pp_2card_benchmark.py` |
| `tests/tools/qwen36_real_weights/qwen36_backoff_ceiling_sweep.py` | `scripts/benchmark/backoff_ceiling_sweep.py` |
| `tests/tools/qwen36_real_weights/qwen36_prefill_core_profile.py` | `scripts/benchmark/prefill_core_profile.py` |
| `tests/tools/qwen36_real_weights/qwen36_per_sop_profile.py` | `scripts/benchmark/prefill_per_sop_profile.py` (the plain `per_sop_profile.py` beside it is the pdev-case profiler, formerly `tests/tools/per_sop_profile.py`) |
| `tests/tools/qwen36_real_weights/*` (correctness gates) | `tests/st/real_weights/` (names unchanged) |

Every Python tool under `scripts/benchmark/` and `tests/st/real_weights/` puts the repo
root and `python/` on `sys.path` itself, so it runs from any working directory with no
`PYTHONPATH` set; the shell harnesses beside them (`ceilab.sh`, `profint.sh`, `runint.sh`,
`profall.sh`) export `PYTHONPATH=python:tests/st/real_weights:.` for the tree they drive.

## 1. The three loops at a glance

| | **`kdev.sh`** | **`sdev.sh`** | **`pdev.sh`** |
|---|---|---|---|
| **Question it answers** | Does one WorkerOP body compute the right numbers? | Does my SOP's *stage plan* run correctly through the real engine? | Same as `sdev`, but can the case own its own weights and oracle in Python? |
| **What a pass proves** | The body's math matches PyTorch for one tile decomposition, given perfectly-formed inputs | `SopFor` resolution, per-stage extents via the tile strategy, scratch claim/release, `WaitList`/`PromotionQueue` dependency edges, weight stamping, terminal publication, host fetch | Everything `sdev` proves, **plus** the `BindExpertPool` ingest door that vLLM/torch will use, and a torch-computed oracle |
| **Deliberately bypassed** | The entire scheduler. No daemons, no `omni_entry`, no queues, no `SOP`, no weight resolution — the `TileCtx` is hand-built | Nothing in the engine. But the case data/oracle must be a C++ lambda compiled into the binary, and weights are poked into the *resident synthetic pool* with `cudaMemcpy`, reaching around the ingest door | Nothing in the engine. It is not a substitute for `sdev` — the shared cases exist so the two can be cross-checked |
| **Build artifact** | `build/qwen27b_kernel_test` (executable) | `build/sop_gate_test` (executable) | `build/libtapid_py.so` (shared library, `-fPIC`) |
| **Make target** | `make qwen27b-kernel-test` | `make sop-gate-test` | `make tapid-pyshim` |
| **Object set / flags** | `none` → `build/*.o`, no `-D` | `sopdev` → `build/o-sopdev/*.o`, `-DTAPID_TEST_PIPELINE_TRACE -DTAPID_TEST_WORK_SLABS=4` | `pyshim` → `build/o-pyshim/*.o`, `sopdev`'s `-D` set + `-DTAPID_TEST_TOKEN_BUFFERS=2`, **plus** `-Xcompiler -fPIC` |
| **Case table lives in** | `kKernels[]` in `tests/ut/models/qwen27b_kernel_test.cu` (C++ row) | `kCases[]` in `tests/st/models/sop_gate_test.cu` (C++ row) | any `tests/st/models/pipeline_cases/*.py` exporting `build(abi)` (no recompile) |
| **Oracle source** | `.tapidgold` file under `tests/golden/<tier>/`, generated by `scripts/gen_golden.py` from PyTorch | a C++ lambda in the case row, or a `.tapidgold` read via `tests/common/golden_loader.cuh` | arbitrary Python: a torch expression, a `.tapidgold` read through `tapid.phase5b.golden`, or a closed form |
| **GPUs required** | 1 (`CUDA_VISIBLE_DEVICES=$GPU`) | `MAX_DEVICES` = **4**; fewer and the runner prints `[SKIP]` and exits 0 | 1..`MAX_DEVICES`, your choice (`--gpus`) |
| **Boundary lint** | **not run** (see §11) | run, over `models/sop/qwen3_6_27b_dense/` | not run |
| **Default `ARCH`** | `sm_80` | `sm_80` | `sm_89` |
| **Default timeout** | 300 s | 900 s | 900 s |
| **Per-case cost** | milliseconds | one shared session for all cases | ~20 s *per case* — one session each (see §8.4) |

---

## 2. Nothing is copied: the source-to-binary matrix

There is no "test copy" of anything. Every gate compiles the **original** `.cu`
files in place; the differences are entirely in which file lists each link rule is
handed. `vpath` (Makefile line 138) lets a single pattern rule reach into
`src/core/{shared,host_side,device_side/daemon,device_side/worker}/`,
`models/workerop/common/`, `models/sop/common/`, `tests/st/core/`,
`tests/st/core/step6p5/`, `tests/st/core/step6p5/phase5a_step6p5_kernels/`,
`tests/st/models/`, `models/workerop/qwen3_6_27b_dense/`,
`models/sop/qwen3_6_27b_dense/` and `scripts/benchmark/` (the line also lists
`src` and `src/tapid` for pattern-rule compatibility; neither directory holds
any `.cu` files post-relayout).

| Source | `qwen27b_kernel_test` | `sop_gate_test` | `libtapid_py.so` |
|---|:--:|:--:|:--:|
| `src/core/{shared,host_side,device_side/daemon,device_side/worker}/*.cu` (`CORE_SRCS`) except `pyshim.cu`/`tapid_runtime.cu`/`tapid_layer_shape.cu`/entrypoints | ✅ | ✅ | ✅ |
| &nbsp;&nbsp;↳ `src/core/apps/tapid_main.cu` | ❌ | ❌ | ❌ |
| `tests/st/core/tapid_test_main.cu` (self-test entrypoint) | ❌ | ❌ | ❌ |
| &nbsp;&nbsp;↳ `models/sop/common/builtin_sops.cu` | ✅ | ❌ | ❌ |
| `models/workerop/common/*.cu` | ✅ | ✅ | ✅ |
| `src/*.cpp` (`CPP_SRCS`) | ✅ | ✅ | ✅ |
| `src/core/host_side/tapid_runtime.cu`, `tapid_layer_shape.cu` | ✅ | ❌ | ❌ |
| `src/core/host_side/pyshim.cu` | ❌ | ❌ | ✅ |
| `models/workerop/qwen3_6_27b_dense/*.cu` (WorkerOP bodies) | ✅ | ✅ *(since `9937076`)* | ✅ |
| `models/sop/qwen3_6_27b_dense/*.cu` (SOP descriptors) | ❌ | ✅ | ✅ |
| `tests/st/core/sop_test_sops.cu` (Step-3 gate SOPs) | ❌ | ✅ | ✅ |
| `tests/ut/models/qwen27b_kernel_test.cu` (runner + `kKernels[]`) | ✅ | ❌ | ❌ |
| `tests/st/models/sop_gate_test.cu` (runner + `kCases[]`) | ❌ | ✅ | ❌ |

`CPP_SRCS` is in all three lists but **currently expands to nothing** — there are no
`src/*.cpp` files today. It is carried so a future host-only C++ TU is picked up
without a rule change.

Read the last three rows together: **`sop_gate_test` and `libtapid_py.so` now
differ by exactly one translation unit and two compiler flags.** The `.so` swaps
`tests/st/models/sop_gate_test.cu` (which owns `main()` and a C++ case table) for
`src/core/host_side/pyshim.cu` (which owns a flat C ABI and no `main()`), and adds `-fPIC`
plus `-DTAPID_TEST_TOKEN_BUFFERS=2` (a shallower token ring — the `.so` never runs the
full token-buffer stress cases). Everything else — every daemon, every registered SOP, every WorkerOP body — is
byte-identical source compiled with an otherwise-identical `-D` set. That is deliberate: it
is what makes "`pdev.sh example` and `sdev.sh example` must agree" a real check
rather than a comparison of two different engines.

### 2.1 Why the object sets cannot be shared

`build/`, `build/o-sopdev/` and `build/o-pyshim/` hold the *same sources compiled
with different `-D` flags*, and objects from different sets can never be linked
together. `-DTAPID_TEST_PIPELINE_TRACE` adds a field to `DeviceConfig`, so a mixed
link fails at device-link time with

```
nvlink error : Size doesn't match for 'd_config' in 'build/<x>.o'
```

because each TU saw a different `sizeof(DeviceConfig)`. The `SETS` mechanism in the
Makefile exists precisely to keep those worlds apart while still letting `make -j`
parallelise inside each one.

`-DTAPID_TEST_WORK_SLABS=4` matters for a second reason: it sets `N_WORK_SLABS`,
which is the budget a program's declared scratch demand is charged against. A SOP
that over-declares `n_pingpong` gets its program **rejected by `set_program`** —
under `sdev`/`pdev` that budget is 4, not the production default.

### 2.2 The basename trap

`setobj` maps a source list to objects by **basename only**:

```make
setobj = $(patsubst %,$(BUILD_DIR)/o-$(1)/%.o,$(basename $(notdir $(2))))
```

Two files with the same basename in two `vpath` directories silently collapse to
one object, and `vpath` picks whichever directory comes first. `models/workerop/qwen3_6_27b_dense/`
and `models/sop/qwen3_6_27b_dense/` are both on that path, so **`gdn_sop.cu` in the ops
directory and `gdn_sop.cu` in the sops directory would not both build**. Basenames
must be unique across every directory in the `vpath` line.

---

## 3. Three things that are easy to conflate

These are three genuinely different kinds of artifact with three different
lifecycles. Mixing them up is the single most common source of "why did my change
not take effect".

### 3.1 Implementation and registration translation units — *compiled in*

`.cu` files under `models/workerop/qwen3_6_27b_dense/` and `models/sop/qwen3_6_27b_dense/`. They contain
`__device__` bodies, `KernelDescriptor`s, `SOP` descriptors, tile strategies, and
the `REGISTER_*` macro lines that publish them.

* They are **device code**. Adding one requires a rebuild.
* They are picked up by **wildcard** (`$(wildcard models/workerop/qwen3_6_27b_dense/*.cu)`), so
  adding a file needs no Makefile edit — but it does need a rebuild, and the
  binaries that link that directory are exactly the ones in the §2 matrix.
* They may include **only** public `tapid/*.cuh` headers, the precise public
  `models/workerop/common/op_ids.cuh` common-op vocabulary, plus `models/*.cuh` and a companion
  header of their own. Private core headers remain forbidden.
  The boundary lint greps *raw file content*, so
  naming a private header inside a comment fails the gate.

### 3.2 Test case descriptions and numerical oracles — *what "expected" means*

A **case** is: which node kinds to run, what shape of input, what expert hint, what
tolerance, and what the answer should be. It is not device code and it never runs
on the GPU.

| Gate | Case description | Oracle |
|---|---|---|
| `kdev` | one row of `kKernels[]` — golden name, `FuncType`, which golden tensors bind to `ctx.in(i)` / `ctx.weight(i)`, tolerances | the `expected` tensor inside `tests/golden/<tier>/<name>.tapidgold`, produced by `scripts/gen_golden.py` from PyTorch |
| `sdev` | one `SopCase{}` row of `kCases[]` — node-kind list, rows/cols, `expert_hint`, `tol`, `setup`/`make_input`/`expect` callables | a C++ lambda (`ElementwiseOracle(...)`, a closed form) **or** a `.tapidgold` loaded with `tests/common/golden_loader.cuh` |
| `pdev` | a `Case(...)` dataclass returned from `build(abi)` in any module under `tests/st/models/pipeline_cases/` | any Python: torch, a `.tapidgold` via `tapid.phase5b.golden.read_case`, or a closed form |

Note the asymmetry that motivates `pdev`: a `kdev` or `sdev` oracle has to be
compiled into the binary. A `pdev` oracle is a Python function discovered at
import time — dropping the file in *is* the registration, and no rebuild happens.

Goldens themselves are a third, separate drop-in: a new `.py` under
`python/tapid/phase5b/cases_dev/` is auto-discovered by `resolve_cases()` and
becomes a `--case` name for `scripts/gen_golden.py`.

### 3.3 Runtime arguments, tensor data, weights, environment — *never compiled*

| Thing | `kdev` | `sdev` | `pdev` |
|---|---|---|---|
| Which cases to run | positional args → matched against `kKernels[].golden` | positional non-numeric args → matched against `kCases[].name` | positional args → matched against `Case.name` |
| Which GPUs | `GPU=0` → `CUDA_VISIBLE_DEVICES` | bare integer args → `gpu_ids[]`; `GPUS="0 1 2 3"` | `--gpus 0,1` (`GPUS` accepts spaces or commas) |
| Activations | uploaded from the golden's `x` tensor by the runner | built host-side by `make_input`, handed to `SubmitToken` | built in Python by `make_input`, handed to `Session.submit` |
| Weights | uploaded from the golden's weight tensors straight into fresh `cudaMalloc` buffers | `setup(gpu0)` pokes the **resident synthetic pool** via `cudaMemcpyFromSymbol(d_config)` + `cudaMemcpy` | `setup(session)` allocates in torch and calls `bind_expert_pool` — the real ingest door |
| Golden tier | `--real` → `tests/golden/real` (else `tests/golden/tiny`) | fixed paths inside the case row | fixed paths inside the case module |
| Arch | `ARCH=sm_80` | `ARCH=sm_80` | `ARCH=sm_89` |
| Library location | n/a | n/a | `TAPID_PY_LIB` overrides `build/libtapid_py.so` |
| Timeout | `TIMEOUT=300` (`timeout` exit 124 = hang) | `TIMEOUT=900` | `TIMEOUT=900` |

None of these require a rebuild. All of them are read at runtime.

---

## 4. Worked example: one `dummy_workerop.cu` through all three gates

This is the concrete path the rest of the document abstracts over. Nothing here is
copied, moved, or generated — one file is written once and three binaries pick it
up.

### 4.1 The file

```
models/workerop/qwen3_6_27b_dense/dummy_workerop.cu
```

```cuda
#include "tapid/worker_op.cuh"
#include "models/model_assembly/qwen3_6_27b_dense/model_spec.cuh"

namespace {

__device__ bool DummyBody(tapid::TileCtx& ctx)
{
    if (ctx.in(0) == nullptr || ctx.weight(0) == nullptr || ctx.out() == nullptr) {
        return false;
    }
    const uint32_t n_rows = ctx.row_end - ctx.row_beg;
    const uint32_t n_cols = ctx.col_end - ctx.col_beg;
    for (uint32_t k = ctx.tl.linear_id; k < n_rows * n_cols; k += ctx.tl.stride) {
        const uint32_t r = ctx.row_beg + k / n_cols;
        const uint32_t c = ctx.col_beg + k % n_cols;
        ctx.out()[(uint64_t)r * ctx.out_stride + c] =
            ctx.in(0)[(uint64_t)r * ctx.in_stride + c] * ctx.weight(0)[c];
    }
    return true;
}

constexpr tapid::KernelDescriptor DUMMY_DESC{
    1u, 1u, StageDependency::TileLocal, tapid::KernelDimRule::Identity};

}  // namespace

REGISTER_WORKER_OP(qwen27b_dummy, (FuncType)112, DummyBody, DUMMY_DESC);
```

(`models/workerop/qwen3_6_27b_dense/example_workerop.cu` is this file, already written and already
green. Copy it rather than retyping.)

### 4.2 What the build does with it

1. `$(wildcard models/workerop/qwen3_6_27b_dense/*.cu)` now includes it. `QWEN27B_KERNEL_SRCS`
   grows by one entry — **no Makefile edit**.
2. Three different objects get compiled from this one source, because three flag
   sets need it:
   * `build/dummy_workerop.o` — flagless, for `qwen27b_kernel_test`
   * `build/o-sopdev/dummy_workerop.o` — `-DTAPID_TEST_PIPELINE_TRACE -DTAPID_TEST_WORK_SLABS=4`
   * `build/o-pyshim/dummy_workerop.o` — same, `+ -fPIC`
3. Each object is device-linked (`nvcc -dlink`) into its target and then host-linked.

### 4.3 What `REGISTER_WORKER_OP` expands to

```cuda
__device__ ::tapid::WorkerBodyFn _tapid_wfn_qwen27b_dummy = (DummyBody);
static bool _tapid_wfetch_qwen27b_dummy(void* out, size_t bytes) {
    return cudaMemcpyFromSymbol(out, _tapid_wfn_qwen27b_dummy, bytes) == cudaSuccess;
}
static ::tapid::Registrar _tapid_wop_reg_qwen27b_dummy{
    ::tapid::Plane::WorkerOp, (uint16_t)112, &DUMMY_DESC,
    sizeof(::tapid::KernelDescriptor), &_tapid_wfetch_qwen27b_dummy, "qwen27b_dummy"};
```

Three things to notice:

* The `Registrar` is a **static object**, so its constructor runs at **program
  static-init** — before `main()`, on the host, with no GPU involved. It appends
  one `Registration` to the single process-wide `tapid::RegistryList()`
  (`src/core/shared/registries.cu`, cap 256).
* The `__device__` function pointer cannot be taken on the host. That is why the
  macro emits a `fetch_dev_fn` thunk: `InitRegistries()` calls it later, from host
  code, and it does the `cudaMemcpyFromSymbol` in the right context.
* This is why `libtapid_py.so` can answer `tapid_registry_list()` **without a GPU
  and without `InitRegistries()`** — the list is filled by C++ static init at
  `dlopen` time.

### 4.4 What `tapid::InitRegistries()` does with it

Called once per device, after `cudaSetDevice`, after pool allocation, **before**
daemon launch. It walks `RegistryList()` and for a `Plane::WorkerOp` entry:

* validates the id and payload size,
* `cudaMemcpyToSymbol`s the `KernelDescriptor` into the device descriptor table,
* calls `fetch_dev_fn` to pull the body pointer and installs it in the body
  function table that `WorkerBodyFor(op)` reads.

`WorkerDispatch` runs every op id through that table — the in-tree builtins
(`MatrixSum`, `Gemm`, ... in `models/workerop/common/`) register exactly like a new id
(e.g. `112`). **No core file changes to add an op.**

Where `InitRegistries()` is called from:

| Binary | Call site |
|---|---|
| `qwen27b_kernel_test` | `main()` directly (`tests/ut/models/qwen27b_kernel_test.cu:346`) |
| `sop_gate_test` | inside `HostScheduler::Initialize`, per device (`src/core/host_side/host_scheduler.cu:78`) |
| `libtapid_py.so` | same — `tapid_open()` → `HostScheduler::Initialize` |

### 4.5 Reaching it from each gate

**`kdev`** — add one row to `kKernels[]` and a golden named `dummy`:

```cpp
{"dummy", (FuncType)112, 1, 1,
 {"x", nullptr}, {"weight", nullptr, nullptr}, "expected", 1e-4f, 1e-4f},
```

`./scripts/kdev.sh dummy` loads `tests/golden/tiny/dummy.tapidgold`, uploads `x` and
`weight`, hand-builds a `TileCtx`, and calls `WorkerBodyFor((FuncType)112)`.

**`sdev` / `pdev`** — a WorkerOP alone is not reachable from the engine. It becomes
reachable when a registered `SOP` names it as a stage:

```
models/sop/qwen3_6_27b_dense/dummy_sop.cu   → REGISTER_SOP(dummy_sop, (BlockClass)51, DUMMY_SOP)
models/sop/qwen3_6_27b_dense/dummy_sop.cuh  → the node kind + op ids as named constants
```

with `s.stage[0].func = (FuncType)112;`. Because `sop_gate_test` and
`libtapid_py.so` both link `models/workerop/qwen3_6_27b_dense/` **and** `models/sop/qwen3_6_27b_dense/`, the
body resolves in both. This is exactly the shape the GDN SOP uses: `gdn_sop.cu`
declares seven stages whose bodies (`RmsNorm`, `GdnInputProj`, `GdnConvSiLU`,
`GdnScanPrep`, `GdnScan`, `GdnGateNorm`, `OutProjAccum`) all live in
`models/workerop/qwen3_6_27b_dense/`.

Then either add a `kCases[]` row (`sdev`) or drop a
`tests/st/models/pipeline_cases/dummy.py` (`pdev`, no recompile).

---

## 5. Build traces

### 5.1 `kdev.sh`

```
./scripts/kdev.sh [--clean] [--real] [--goldens] [--list] [kernel...]
  │
  ├─ 1. goldens: if tests/golden/<tier>/ is missing (or --goldens)
  │     python3 scripts/gen_golden.py --tier <tier> --out tests/golden
  │       → tapid.phase5b.golden_cases.generate()  (torch, deterministic)
  │       → tests/golden/<tier>/<case>.tapidgold
  │
  ├─ 2. make qwen27b-kernel-test ARCH=$ARCH
  │     → $(QWEN27B_KERNEL_TEST_TARGET) = build/qwen27b_kernel_test
  │       objects, flagless set, one nvcc -c each (parallelisable with -j):
  │         build/%.o : src/%.cu                       (all of src/)
  │         build/%.o : models/sop/common/%.cu          (builtin_sops.cu — folded
  │                                                       into CU_SRCS, same automatic
  │                                                       membership it had at src/sops_builtin.cu)
  │         build/%.o : models/workerop/common/%.cu
  │         build/%.o : src/core/host_side/%.cu  (tapid_runtime, tapid_layer_shape only)
  │         build/%.o : models/workerop/$(MODEL)/%.cu
  │         build/%.o : tests/%.cu          (qwen27b_kernel_test.o)
  │       device link:  nvcc -rdc=true -dlink <objs> -o build/qwen27b_kernel_test_dlink.o
  │       host link:    nvcc <objs> build/qwen27b_kernel_test_dlink.o -o build/qwen27b_kernel_test
  │
  └─ 3. CUDA_VISIBLE_DEVICES=$GPU timeout $TIMEOUT \
          ./build/qwen27b_kernel_test --golden-dir tests/golden/<tier> [kernel...]
```

`NONE_LIB_OBJS` pulls in the whole daemon library even though the runner never
starts a daemon. That is not waste — `registries.cu`, `func_registry`, and
`models/workerop/common/expert_ffn.cu` are needed for `InitRegistries()` and for the in-tree
ops (`GateUpSwiGLU` is tested through `kdev` without any developer TU at all). It
does mean a compile error anywhere in the scheduler breaks `kdev` too.

### 5.2 `sdev.sh`

```
./scripts/sdev.sh [--clean] [--list] [case...]
  │
  ├─ 1. bash tests/ut/source_contracts/sdk_boundary_lint.sh --extra-dropin-dir models/sop/$MODEL
  │       reject PRIVATE_CORE regex over models/sop/$MODEL/*.{cu,cuh}
  │       reject tapid/runtime_api.cuh | tapid/pipeline.cuh
  │       (+ the Step-6 drop-in checks, + public-header self-containment if nvcc exists)
  │
  ├─ 2. make sop-gate-test ARCH=$ARCH MODEL=$MODEL
  │     → build/sop_gate_test, object set `sopdev`
  │       nvcc -DTAPID_TEST_PIPELINE_TRACE -DTAPID_TEST_WORK_SLABS=4 -c → build/o-sopdev/*.o
  │       sources: SOP_TEST_LIB_CU_SRCS (CU_SRCS = CORE_SRCS + SOP_COMMON_SRCS,
  │                minus main/tapid_main, minus models/sop/common/builtin_sops.cu)
  │              + models/workerop/common/*.cu + src/*.cpp
  │              + tests/st/models/sop_gate_test.cu + tests/st/core/sop_test_sops.cu
  │              + models/sop/$(MODEL)/*.cu + models/workerop/$(MODEL)/*.cu
  │       device link + host link, same two-step LINK_SET recipe
  │
  └─ 3. timeout $TIMEOUT ./build/sop_gate_test $GPUS [case...]
```

`models/sop/common/builtin_sops.cu` is excluded on purpose: it registers
`Legacy`/`TestA`/`TestB`, which `tests/st/core/sop_test_sops.cu` also registers. With the
builtins out, the registrar path is the *only* source of SOPs in this binary, and
a duplicate id is a hard failure at `InitRegistries()` rather than a silent shadow.

### 5.3 `pdev.sh`

```
./scripts/pdev.sh [--clean] [--list] [--registry] [case...]
  │
  ├─ 1. make tapid-pyshim ARCH=$ARCH
  │     → build/libtapid_py.so, object set `pyshim`
  │       nvcc -DTAPID_TEST_PIPELINE_TRACE -DTAPID_TEST_WORK_SLABS=4 \
  │            -Xcompiler -fPIC -c → build/o-pyshim/*.o
  │       sources: identical to sop_gate_test's, MINUS tests/st/models/sop_gate_test.cu,
  │                PLUS src/core/host_side/pyshim.cu
  │       device link (NOT optional under -rdc=true — without it every cross-TU
  │         __device__ reference is unresolved at dlopen and ctypes reports a
  │         bare OSError with no hint):
  │           nvcc -dlink <objs> -o build/libtapid_py.so_dlink.o
  │       shared link:
  │           nvcc -shared <objs> build/libtapid_py.so_dlink.o -o build/libtapid_py.so
  │
  └─ 2. cd python && PYTHONPATH=$PWD \
          timeout $TIMEOUT python3 -u -m tapid.bench --gpus <csv> [case...]
```

`src/core/host_side/pyshim.cu` is filtered out of `CORE_HOST_SIDE_SRCS` by name
(alongside `tapid_runtime.cu` and `tapid_layer_shape.cu`), so it never lands in
`CU_SRCS` / `CORE_SRCS`. It therefore cannot leak into any other target — only
`PYSHIM_SRCS` names it explicitly.

---

## 6. Runtime traces

### 6.1 `kdev` — no scheduler at all

```
main()
 ├─ parse --list / --golden-dir / kernel selectors
 ├─ tapid::InitRegistries()          ← uploads descriptors + Tier-2 body table
 └─ for each selected kKernels[] row:
      LoadGoldenCase("tests/golden/<tier>/<name>.tapidgold")
      M = in[0].rows,  K = in[0].cols,  N = expected.cols     ← shapes from the golden
      cudaMalloc + H2D for each in_names[i] / wt_names[i]
      output seeded from `sink_initial` if present, else memset 0
      witness[2] = {ok=1, blocks_ran=0}                       ← H2D
      grid  = ceil(N/COL_DIM_PER_BLOCK) * ceil(M/ROW_DIM_PER_BLOCK)
      block = (ROW_DIM_PER_BLOCK/ROW_DIM_PER_THREAD, COL_DIM_PER_BLOCK/COL_DIM_PER_THREAD)
      smem  = spec.smem_bytes ?: EXPERT_FFN_MAX_SMEM_BYTES    ← what omni_entry reserves
      RunBodyKernel<<<grid, block, smem>>>(...)
        └─ per block: build TileCtx BY HAND
             row_beg/row_end/col_beg/col_end from blockIdx
             K, N, in_stride=K, out_stride=N, weight_stride=N
             in_[0..1], wt_[0..2], out_, n_in, n_wt, stage_idx=0, tl=LinearThreadLayout()
           body = WorkerBodyFor(op);  if (!body(ctx)) witness[OK] = 0
      cudaGetLastError()   ← BEFORE the sync; launch-config errors never reach
                             cudaDeviceSynchronize, and a kernel that never ran
                             would silently compare memset-zero against the golden
      cudaDeviceSynchronize(); D2H witness; D2H output
      witness[BLOCKS_RAN] != grid.x → coverage hole, reported as its own failure
      CompareToGolden(got, expected).Passes(atol, rtol)
```

Everything the engine would normally compute — which tile, which stride, which
weight pointer — is a literal in this file. That is the entire value of the gate
and also its entire limitation.

### 6.2 `sdev` — the real daemons

```
main()
 ├─ parse: bare integers → gpu_ids[]; anything else → case selector
 ├─ cudaGetDeviceCount() < MAX_DEVICES(4)  → [SKIP], exit 0
 ├─ HostScheduler scheduler;
 │  scheduler.Initialize(gpu_ids, MAX_DEVICES, synthetic_experts=true)
 │    for each logical device i:
 │      DeviceAgent(gpu_ids[i], i, n).Initialize()   ← pools, queues, scoreboards,
 │                                                     work slabs, DeviceConfig
 │      cudaSetDevice(gpu_ids[i]); tapid::InitRegistries()
 │    EnablePeerAccess()
 │    AllocateSharedRouterMap()                      ← seeds the legacy home layout
 │    SyntheticExpertPool::Create() per device
 │      → BindExpertPoolUnquiesced(...)              ← the SAME door BindExpertPool uses
 ├─ scheduler.LaunchAll()
 │    omni_entry<<<N_WORKERS_PER_DEVICE + N_DAEMON_BLOCKS, ...>>>   ← PERSISTENT grid
 │    StartFeederThread()
 ├─ sleep 300 ms                                     ← let the daemons reach first poll
 └─ for each selected kCases[] row:
      c.setup(gpu0)                                  ← optional weight staging, see below
      BuildProgram(c.steps)  → SetProgramPayload
        one Step per node kind, layer_idx = position, next_pc = i+1 (last → itself),
        last step flags = STEP_FLAG_TERMINAL | STEP_FLAG_TERMINAL_META
      scheduler.set_program(payload, 10 s)
        ├─ ValidateAndUnrollProgram()                ← host fail-fast, same validator
        ├─ BlockInputAdmission() + WaitAcceptedInputDrained()
        ├─ per device: SendCommand(SetProgram)  → device HostCommandDecoder (role 6)
        ├─ on FULL ack: publish entry_pc on every agent   ← order is load-bearing
        └─ UnblockInputAdmission()
      c.make_input(c, in)
      scheduler.SubmitToken(req_id, in.data(), n, rows, cols, expert_hint)
        → FeedRequest queue → DataFeeder thread → FeedToken
        → device DrainTokenQueue → TokenInBuffer, block stamped with entry_pc
      ── on device, inside the resident omni_entry ──
        JobIssuer (role 0)
          reads the frontier Step, SopFor(step.node_kind) → SOP descriptor
          claims n_pingpong scratch blocks against N_WORK_SLABS
          per stage: the registered tile strategy plans/decodes tiles
                     (Uniform, or a REGISTER_TILE_STRATEGY directive)
                     extents from KernelDimRule / stage params
                     weight pointer stamped when weight_src == RoutedExpert
          enqueues ready tiles to JobQueue, not-yet-ready tiles to the WaitList
        PersistentCore workers (roles >= 7)
          drain PromotionQueue first, then JobQueue; run WorkerBodyFor(stage.func)
          MarkJobFinished → ScoreBoard tile bits
        ScoreBoardWatcher (role 1)
          IsWaitingJobReady() against stage[i].dep
            TileLocal / RowStripe / FullBarrier
          PromoteReadyWaitingJobs() → PromotionQueue
        terminal step: sink claimed from the host-output (pinned-DRAM) pool
      ── back on the host ──
        MonitorAndMoveDataToHost → MoveDataToHost → ResultStore
      scheduler.FetchResult(req_id, 120 s)  → TensorResult
      c.expect(c, in, want); max|err| <= c.tol
 └─ scheduler.Shutdown()
```

**Weight staging in `sdev` reaches around the ingest door.** `PokePackedWeights`
reads `d_config` back with `cudaMemcpyFromSymbol`, walks `ExpertMapLocal.ids[]` to
find the resident expert, and `cudaMemcpy`s constants into its packed region. It
works *after* `LaunchAll` only because a `cudaMemcpy` is a copy-engine DMA, which
proceeds alongside a resident kernel. See §8.4 — this is exactly what `pdev` cannot
do.

### 6.3 `pdev` — the same daemons, driven from Python

```
python -m tapid.bench --gpus 0 [case...]
 ├─ Abi()
 │    find_library()            ← $TAPID_PY_LIB, else <repo>/build/libtapid_py.so
 │    ctypes.CDLL(...)          ← C++ static init runs here: every Registrar ctor
 │                                fires, RegistryList() is now populated
 │    _declare(lib)             ← argtypes/restype; without this ctypes truncates
 │                                64-bit pointers and a session handle becomes garbage
 │    tapid_abi_sizes(NULL,0) → count; then fill                ← no CUDA touched
 │    build Step / ProgramSection / SetProgramPayload ctypes types FROM those caps
 │    validate() → sizeof mismatch raises at import, not at set_program
 ├─ discover(abi, cases_dir)
 │    load cases_dir as the pipeline_cases package (default tests/st/models/pipeline_cases/),
 │    import every module in it, call build(abi), collect Case[]
 │    duplicate case names across modules → TapidError
 └─ for each selected Case:                       ← ONE SESSION PER CASE
      open_session_for(case, gpus, abi, synthetic)
        Session(gpu_ids, synthetic_experts=...)
          tapid_open(ids, n, synthetic) → HostScheduler::Initialize (as in §6.2)
        case.setup(session)                       ← BEFORE launch. torch allocations,
                                                    bind_expert_pool, torch.zeros(...)
        session.launch() → tapid_launch → HostScheduler::LaunchAll()
        time.sleep(0.3)
      run_case(session, case, abi)
        Pipeline(case.nodes, abi)
          each node: int → used as-is; str → resolved against tapid_registry_list()
                     ("no SOP named X in this binary … check PYSHIM_SRCS")
          payload(): flat sections, next_pc absolute, last step TERMINAL|TERMINAL_META
                     — byte-for-byte the program BuildProgram() makes in C++
        session.set_program(payload) → tapid_set_program
          rejects if ctypes.sizeof(payload) != sizeof(SetProgramPayload)
        data = case.make_input(case); length must equal rows*cols
        session.submit(id, data, rows, cols, expert_hint) → tapid_submit
          refuses if not launched, or if the expert pool is UNBOUND
        session.fetch(id, rows*cols) → tapid_fetch → FetchResult
          also returns (rows, cols); the runner asserts the shape round-trips
        compare(case, got, case.expect(case, data))
      session.close() → tapid_close → Shutdown + drop the keepalive list
```

---

## 7. Which TAPID wheels each gate turns

```
                       ┌──────────────────────── host process ────────────────────────┐
                       │  HostScheduler                                               │
   kdev ──────────────▶│    (never constructed)                                       │
                       │                                                              │
   sdev ──┐            │  Initialize → DeviceAgent×N → InitRegistries → EnablePeer    │
          ├───────────▶│  AllocateSharedRouterMap → [Synthetic]BindExpertPool         │
   pdev ──┘  (ctypes)  │  LaunchAll → StartFeederThread                               │
                       │  set_program ─┐        SubmitToken ─┐      FetchResult ◀─┐   │
                       └───────────────┼───────────────────┬─┼──────────────────┼─┘
                                       │                   │ │                  │
                                       ▼                   ▼ │                  │
  ┌────────────────────── device: ONE persistent omni_entry grid ──────────────────────┐
  │ role 0  JobIssuer ............ SopFor, stage extents, tile plan, scratch claim,     │
  │                                weight stamping, JobQueue / WaitList enqueue         │
  │ role 1  ScoreBoardWatcher .... dependency predicates, PromotionQueue promotion      │
  │ role 2  CoordRequester ....... expert-share request side          ─┐                │
  │ role 3  CoordRequestTracker .. request lifecycle                   │ not exercised  │
  │ role 4  CoordProvider ........ grant side                          │ by any of the  │
  │ role 5  CoordGrantTracker .... grant lifecycle, transport signals ─┘ three gates    │
  │ role 6  HostCommandDecoder ... SetProgram / config commands                         │
  │ role 7+ PersistentCore ....... WorkerDispatch → WorkerBodyFor(stage.func) → TileCtx  │
  └────────────────────────────────────────────────────────────────────────────────────┘
```

| Mechanism | `kdev` | `sdev` | `pdev` |
|---|:--:|:--:|:--:|
| `REGISTER_*` static-init → `RegistryList()` | ✅ | ✅ | ✅ |
| `InitRegistries()` device table upload | ✅ | ✅ (per device) | ✅ (per device) |
| `WorkerBodyFor()` / registered body table | ✅ | ✅ | ✅ |
| `TileCtx` construction | hand-built literal | `BuildTileCtx` in the worker | `BuildTileCtx` in the worker |
| `SopFor(node_kind)` | ❌ | ✅ | ✅ |
| Tile strategy (`Uniform` / `REGISTER_TILE_STRATEGY`) | ❌ | ✅ | ✅ |
| `KernelDimRule` per-stage extents | ❌ | ✅ | ✅ |
| Scratch claim/release vs `N_WORK_SLABS` | ❌ | ✅ | ✅ |
| `StageDependency` edges, `WaitList` → `PromotionQueue` | ❌ | ✅ | ✅ |
| Weight resolution / `RoutedExpert` stamping | ❌ (pointers passed in) | ✅ | ✅ |
| `ValidateAndUnrollProgram` + `set_program` admission quiesce | ❌ | ✅ | ✅ |
| `HostCommandDecoder` install + ack | ❌ | ✅ | ✅ |
| Feeder → `TokenInBuffer` → terminal → `ResultStore` | ❌ | ✅ | ✅ |
| `BindExpertPool` ingest door with a **caller-owned** allocation | ❌ | synthetic only | ✅ **real torch pool** |
| Multi-device peer access | ❌ | ✅ (4 GPUs) | ✅ if `--gpus` names >1 |
| Coordination / expert-share daemons | ❌ | ❌ | ❌ |

---

## 8. The Python API, precisely

Two layers: a flat C ABI in `src/core/host_side/pyshim.cu`, and a thin typed wrapper in
`python/tapid/bench/`. The shim is a **boundary, not a second runtime** — every
entry forwards to `HostScheduler` and adds only what ctypes cannot express (error
strings instead of exceptions, integer status instead of `bool`/`optional`).

This is **not** the tapid IPC service (`src/core/host_side/ipc_server.cu`). A client that only
needs submit/fetch over a socket should use `python/tapid/client.py` against
`tapid start`. The in-process shim exists because **a socket cannot carry a device
pointer**, and `BindExpertPool` takes one.

### 8.1 Surface

| C entry | Python | Notes |
|---|---|---|
| `tapid_abi_sizes(u32*, n)` | `Abi.values` | pure constants; **touches no CUDA**, works with no GPU |
| `tapid_registry_list(char*, cap)` | `Abi.registry()` | reads the static-init list; no GPU, no `InitRegistries` |
| `tapid_open(ids, n, synthetic)` | `Session(...)` | → `HostScheduler::Initialize` |
| `tapid_launch` | `Session.launch()` | idempotent; → `LaunchAll()` |
| `tapid_close` | `Session.close()` / `with` | `Shutdown()` if launched, then `delete` |
| `tapid_active_device_count` | `Session.active_device_count` | realized topology, not `MAX_DEVICES` |
| `tapid_bind_expert_pool(...)` | `Session.bind_expert_pool(...)` | see §8.2 |
| `tapid_expert_pool_bound` | `Session.expert_pool_bound` | |
| `tapid_set_program(bytes, n)` | `Session.set_program(payload)` | size-checked against `sizeof(SetProgramPayload)` |
| `tapid_submit(...)` | `Session.submit(...)` | see §8.3 |
| `tapid_fetch(...)` | `Session.fetch(...)` | one-shot; returns `(list, rows, cols)` |
| `tapid_last_error()` | `Abi.last_error()` | thread-local string; read only after non-zero status |

Status codes: `0` ok, `-1` bad arg, `-2` bad state, `-3` engine refused, `-4`
timeout, `-5` exception. The Python layer turns every non-zero into `TapidError`
carrying `tapid_last_error()`.

### 8.2 Weights: CUDA torch tensors are the supported input

```python
pool = torch.zeros(n_local * expert_elems, dtype=torch.float32, device=f"cuda:{gpu}")
pool[beg:beg + stride] = W_GATE
torch.cuda.synchronize(device=gpu)
session.bind_expert_pool(0, pool, ids, offsets_elems, dtype=DTYPE_F32)
```

* `base` may be a **torch CUDA tensor** (its `data_ptr()` is taken) or a raw `int`
  address. A **CPU** tensor is rejected: `"bind_expert_pool needs a CUDA tensor;
  this one is on CPU"`.
* **Ownership: TAPID borrows.** `take_ownership` is deliberately not exposed
  through the shim — handing a torch allocation to `cudaFree` is a double-free
  waiting to happen. `Session` appends the tensor to `self._bound_keepalive`, which
  is what stops torch from freeing memory the daemons still dereference. The list
  is cleared in `close()`; the tensor must outlive every submit.
* **`offsets_elems` are ELEMENTS, not bytes.** Passing bytes yields addresses 4×
  too far out, with no error. The field is `uint32` in `ExpertMapLocal`, so a large
  layout can wrap — `cases/ffn.py` asserts `(n_local-1) * expert_elems <= 0xFFFFFFFF`
  rather than discovering a wrapped offset as a wrong answer.
* A bind rewrites one **logical device's** column of the shared `ExpertRouterMap`.
  Mirroring `SyntheticExpertPool`'s layout (ids `0..n_local-1`, offsets
  `i * EXPERT_DIM_0 * EXPERT_DIM_1`) keeps `expert_hint` routing unchanged.
* `synthetic_experts=True` (the `pdev` default, disable with `--no-synthetic`) binds
  a stand-in pool through the *same* door during `Initialize`. A later
  `bind_expert_pool` on the same logical id replaces that column.

### 8.3 Activations: CPU `float32` only

`Session.submit` accepts a numpy array, a torch **CPU** tensor, or any Python
sequence:

| Input | Behaviour |
|---|---|
| contiguous `float32` numpy array | zero-copy — `flat.ctypes.data_as(POINTER(c_float))` |
| non-contiguous numpy array | `TapidError("submit needs a C-contiguous array")` |
| numpy array of any other dtype | `TapidError("submit needs float32, got <dtype>")` — refused, **not** silently cast, because a `float64` case has a bug the oracle would otherwise absorb |
| torch **CPU** tensor | `.detach().cpu().numpy()` then the numpy path |
| torch **CUDA** tensor | **rejected**: `"submit takes HOST data; move the tensor to CPU first"` |
| list / tuple | copied once into a `c_float` array |

**A CUDA activation tensor is not accepted today.** `tapid_submit` takes a
`const float*` and forwards it to `HostScheduler::SubmitToken`, which pushes onto
the host feeder queue — that is a host pointer path end to end. Weights get a
device-pointer door (`BindExpertPool`); activations do not. If you have a CUDA
tensor, call `.cpu()` yourself; doing it implicitly would hide a real H2D copy
inside what looks like a pointer hand-off.

`fetch` is **one-shot**. Size `n_expect` correctly up front (from
`abi[N_TOKEN_BUFFER] * abi[EXPERT_DIM_0]`, or `rows*cols` for an active
rectangle): if the result holds more than you asked for, the entry is already
consumed and the error tells you so.

### 8.4 Ordering: bind and stage **before** `launch()`

This is the trap that costs an afternoon, and it is why `pdev` opens **one session
per case** (~20 s of pool allocation each):

> `omni_entry` is a **persistent grid**. Once resident it occupies the device and
> never yields, so a CUDA kernel launched afterwards is never scheduled.
> `torch.zeros(..., device='cuda')` is a fill **kernel**. Staging weights with
> torch after `LaunchAll` hangs forever — no error, no timeout from the engine,
> just a wedged process.

`sop_gate_test` stages *after* launch and is fine only because its poke is a
`cudaMemcpy`: a copy-engine DMA proceeds alongside a resident kernel; a kernel does
not. Any staging that runs torch ops must happen in `Case.setup`, which
`open_session_for` calls **before** `session.launch()`. That is also the first of
the two safe windows `BindExpertPool` documents (the other is a full quiesce with
no work in flight).

The canonical order is therefore:

```
Session(...)  →  setup(): torch alloc + fill + bind_expert_pool  →  launch()
              →  set_program()  →  submit()  →  fetch()  →  close()
```

---

## 9. Recipes

### 9.1 A standalone WorkerOP test (`kdev`)

1. `models/workerop/qwen3_6_27b_dense/<your>.cu` — copy `example_workerop.cu`. Public
   `tapid/*.cuh` + `models/model_assembly/qwen3_6_27b_dense/model_spec.cuh` only.
2. Pick a free `FuncType` under `MAX_WORKER_OP` (256). IDs `0..63` are the
   common/test range: `common_op` in `models/workerop/common/op_ids.cuh` owns `0..6`, `8`, `9`;
   the SOP fixture owns `StageTag=7` and `ResidualAdd=24`. Model IDs start at
   `64`; add their named constants to `models/model_assembly/qwen3_6_27b_dense/model_spec.cuh`. Avoid its
   allocations and other linked test IDs; keep private test names in a companion header.
3. Golden: add `python/tapid/phase5b/cases_dev/<your>.py` (auto-discovered), then
   `./scripts/kdev.sh --goldens` — or hand-write the `.tapidgold`.
4. One row in `kKernels[]` (`tests/ut/models/qwen27b_kernel_test.cu`), binding golden tensor
   names to `ctx.in(i)` / `ctx.weight(i)` and naming the expected tensor.
5. `./scripts/kdev.sh <name>`.

Shapes are derived from the golden (`M = in[0].rows`, `K = in[0].cols`,
`N = expected.cols`), so there is nothing to keep in sync by hand. Leave
`smem_bytes` at `0` unless your body genuinely needs more than the persistent
launch reserves — `0` means exactly what `omni_entry` will give you.

### 9.2 An SOP whose bodies live in the SOP TU (`sdev`)

Use this when the stages are specific to this SOP and nothing else will call them.
`models/sop/qwen3_6_27b_dense/example_sop.cu` is the template.

1. `models/sop/qwen3_6_27b_dense/<your>.cu` — the bodies, their `KernelDescriptor`s, the
   `SOP`, and `REGISTER_WORKER_OP` × n + `REGISTER_SOP`.
2. `models/sop/qwen3_6_27b_dense/<your>.cuh` — the node kind and op ids as named constants,
   so the case row references a symbol instead of a magic number. Keyspace: node
   kind `< MAX_BLOCK_CLASS` (64), avoiding `1..8` (`sop_test_sops.cu`), `33..40`
   (contract nodes), `41` (`gdn_prefill_e2e`), `50` (`example_sop`).
3. `#include "models/sop/qwen3_6_27b_dense/<your>.cuh"` at the top of `tests/st/models/sop_gate_test.cu`.
4. One `SopCase{}` row in `kCases[]`.
5. `./scripts/sdev.sh <case>`.

Getting `n_pingpong` right matters: a 2-stage chain where stage 1 reads stage 0's
output needs `1`. Declared demand is charged against `N_WORK_SLABS` (=4 here) at
load time; over-declaring makes `set_program` reject the program, which is the
intended failure mode rather than a silent one.

### 9.3 An SOP whose bodies live under `models/workerop/qwen3_6_27b_dense/` (`sdev` **and** `pdev`)

Use this when a body is a real model kernel that `kdev` also benches in isolation —
the GDN SOP is exactly this shape.

1. Write each body as in §9.1, under `models/workerop/qwen3_6_27b_dense/`, registered against a
   contract op id.
2. `models/sop/qwen3_6_27b_dense/<your>_sop.cu` includes `models/model_assembly/qwen3_6_27b_dense/model_spec.cuh` and
   names those op ids in `stage[i].func`. It registers only the `SOP` (and any
   `REGISTER_TILE_STRATEGY` it needs) — the bodies are already registered by their
   own TUs.
3. Both directories are linked into `sop_gate_test` and `libtapid_py.so`, so the
   ids resolve in both. **This is the arrangement that required commit `9937076`;
   before it, such a SOP resolved its stages to nothing under `sdev`.**
4. Each body now has two independent gates: `kdev` proves its math, `sdev`/`pdev`
   prove the stage plan around it.

A non-`Uniform` tiling needs `REGISTER_TILE_STRATEGY(tag, directive_id, plan,
decode)` and a `StageShape` id (GDN uses `202` and `203`); the strategy is
registered independently and `JobIssuer` is never edited.

### 9.4 A C++ `sdev` oracle

The row's `expect` is `void(const SopCase&, const std::vector<float>& in,
std::vector<float>& want)`. Three usable shapes:

```cpp
// (a) elementwise closed form
ElementwiseOracle([](double x) { return 2.0 * x + 5.0; }),

// (b) hand-written closed form, when the reduction collapses
[](const SopCase& c, const std::vector<float>& in, std::vector<float>& want) {
    for (uint32_t m = 0; m < c.rows; m++) {
        const double x = (double)in[(size_t)m * c.cols];
        /* ... */
    }
},

// (c) a PyTorch-generated golden, read host-side
[](const SopCase&, const std::vector<float>&, std::vector<float>& want) {
    const auto& expected = LoadGdnGolden().at("expected");
    std::copy(expected.f32(), expected.f32() + expected.numel(), want.begin());
},
```

For (c), load the case through a function-local `static` so the file is read once,
and use `tests/common/golden_loader.cuh` — it is header-only, host-only, and makes no
CUDA calls. Pair it with a `setup` that stages the *same* golden's weights, so
input, weights and expectation all come from one PyTorch run.

Keep `kCases[]` inside a function-local `static` (`AllCases()`): the lambdas then
run at first call rather than at static init, which cannot race the `REGISTER_*`
registrars.

### 9.5 A Python / PyTorch `pdev` oracle

Drop one file under `tests/st/models/pipeline_cases/` exporting `build(abi) ->
list[Case]`. **No Makefile edit and no recompile**, as long as the SOP TU is
already linked into `libtapid_py.so`.

```python
from ..abi import DTYPE_F32
from ..case import Case

def _setup(session) -> bool:
    import torch
    gpu = session.gpu_ids[0]
    pool = torch.zeros(n_elems, dtype=torch.float32, device=f"cuda:{gpu}")
    pool[...] = ...                       # fill with torch — this is a KERNEL, and
    torch.cuda.synchronize(device=gpu)    # setup runs BEFORE launch, so it is safe
    session.bind_expert_pool(0, pool, ids, offsets_elems, dtype=DTYPE_F32)
    return True

def _make_input(case):  return golden["x"].reshape(-1).tolist()
def _expect(case, submitted):  return golden["expected"].reshape(-1).tolist()

def build(_abi):
    return [Case(
        name="mycase",
        blurb="what a pass actually proves",
        nodes=["qwen27b_my_sop"],          # REGISTER_SOP tag, resolved from the .so
        rows=..., cols=...,
        expert_hint=1, tol=3e-4,
        setup=_setup, make_input=_make_input, expect=_expect,
        ports_from="mycase",               # optional: the sdev row this mirrors
    )]
```

Points that are easy to get wrong:

* `nodes` entries are **`REGISTER_SOP` tag strings** (`"qwen27b_gdn_e2e"`,
  `"sop_ffn"`), not `BlockClass` numbers — though raw ints are still accepted. Run
  `./scripts/pdev.sh --registry` to see every registration in the `.so`.
* `make_input` must return exactly `rows * cols` elements; the runner checks.
* Take shapes from `abi[...]` (`N_TOKEN_BUFFER`, `EXPERT_DIM_0`, …) rather than
  duplicating constants — `abi` reflects what the `.so` was actually compiled with.
* Set `ports_from` when the case mirrors an `sdev` row. On failure the runner
  prints "compare with `./scripts/sdev.sh <that case>`", which is the fastest way
  to tell a scaffold bug from a SOP bug.
* Import `torch` *inside* `setup`, not at module scope, so the module still imports
  (and `--list` still works) on a machine without torch.

---

## 10. Failure localization

The gates are nested: `kdev` ⊂ `sdev` ≈ `pdev`. Read a result set as a bisection.

| `kdev` | `sdev` | `pdev` | What it narrows to |
|:--:|:--:|:--:|---|
| ❌ | — | — | Body math, or the golden. Nothing about your SOP is implicated. Check `atol/rtol`, the `sink_initial` convention for accumulating bodies, and the `expected_if_overwrite_bug` diagnosis line. |
| ✅ | ❌ | ❌ | **The stage plan, not the math.** The body computes correctly given a well-formed `TileCtx`; something between `SopFor` and the body is wrong. Candidates, in order: `stage[i].dep` too weak (race) or too strong (hang), `n_pingpong` under-declared, `KernelDimRule`/tile strategy producing wrong extents, `weight_src`/weight offsets, a body that assumes a tiling `kdev` happened to give it. |
| ✅ | ✅ | ❌ | **The Python scaffold or the case's own weight staging** — the engine is identical between the two. Look at: `bind_expert_pool` layout (offsets in elements, ids matching the router map), whether `setup` ran before `launch`, and the `Pipeline` node names. |
| ✅ | ❌ | ✅ | Almost always the **C++ case row**, not the SOP: the `sdev` oracle, its `setup` poke, or a stale constant that drifted from the Python case. |
| ✅ | ✅ | ✅ | Green. Note what is still unproven: multi-layer programs, coordination/expert-share, real 27B widths (`--real`), and BF16. |
| — | ⏱ 124 | ⏱ 124 | A timeout is a **dependency edge that never clears**: a `stage[i].dep` too weak to gate the next stage leaves the `WaitList` holding tiles forever. Re-run with `TIMEOUT=1800` to confirm it is a hang and not a slow case. |
| ⏱ 124 | — | — | Infinite loop in the body, or a wrong `StageDependency` in the descriptor. |

Some failures are not localizations at all:

* `[SKIP] … no golden at tests/golden/tiny/<name>.tapidgold` — run
  `./scripts/kdev.sh --goldens`.
* `body returned false or is NOT REGISTERED` — the `REGISTER_WORKER_OP` id and the
  `kKernels[]` row disagree, or your body's precondition guard rejected the tile.
* `only N of M blocks reached the body` — a coverage hole, reported separately so
  it does not arrive disguised as a value mismatch.
* `set_program rejected the program` — a node kind is not `REGISTER_SOP`'d **in
  this binary**, or its declared demand exceeds `N_WORK_SLABS` (=4).
* `no SOP named 'x' in this binary` (pdev) — the SOP's TU is not in `PYSHIM_SRCS`,
  or the tag string is wrong. `--registry` lists the truth.
* `ABI mismatch on SetProgramPayload` (pdev) — `config.cuh` moved under
  `python/tapid/bench/abi.py`. That check exists so the failure is at import rather
  than a `set_program` that is garbage past the first section.
* `[SKIP] needs 4 CUDA devices` (sdev) — exit code is **0**. A skipped gate is not
  a passed gate; check the output, not just `$?`.

---

## 11. Gotchas worth knowing before you hit them

* **Piped exit codes.** All three scripts take the test's exit status directly,
  never through a pipe. `./scripts/sdev.sh | tee log` reports `tee`'s status. This
  has burned the project before.
* **`--clean`.** Header dependencies *are* tracked (`-MMD -MP`, consumed `.d`
  files), so editing a `.cuh` rebuilds what depends on it. `--clean` is for a
  `build/` directory created before that landed: those objects have no `.d` beside
  them, so nothing knows they are stale.
* **The boundary lint runs only under `sdev.sh`, and only over
  `models/sop/qwen3_6_27b_dense/`.** `models/workerop/qwen3_6_27b_dense/` claims the same boundary in its
  file headers, and `make sdk-boundary-lint` also only covers the sops directory.
  Lint the ops directory by hand:
  ```bash
  bash tests/ut/source_contracts/sdk_boundary_lint.sh --extra-dropin-dir models/workerop/qwen3_6_27b_dense
  ```
* **The lint greps raw content**, not `#include` lines. Spelling a private header's
  filename inside a comment fails the gate.
* **Issue #70 is CLOSED — do not copy the `<cstdio>` workaround.**
  `tapid/worker_op.cuh` now includes `<cstdio>` itself (line 21), and the lint's
  step-8 self-containment check compiles every public header as a lone TU to keep
  it that way. The stale `#include <cstdio>` and its "remove it once #70 is
  merged" comment have been deleted from `models/workerop/qwen3_6_27b_dense/rmsnorm_workerop.cu`,
  so a copied WorkerOP TU needs no `<cstdio>` of its own.
* **`kdev` shared memory.** The default reservation is
  `EXPERT_FFN_MAX_SMEM_BYTES` — what `omni_entry` reserves, not the device maximum.
  Asking for the whole per-block cap leaves zero room for the static `__shared__`
  that other linked kernels carry, the launch fails with
  `cudaErrorInvalidValue`, and every case reports "got 0, want …". The runner
  checks `cudaGetLastError()` before the sync specifically to name this.
* **`sdev` needs `MAX_DEVICES` GPUs and pads the id list itself.** Passing `1 2 3`
  fills the fourth slot with an unused id, not a repeat — a device cannot peer with
  itself.
* **One `pdev` session per case** costs ~20 s of pool allocation. That is the price
  of letting a case own its weights (§8.4), not an accident.
* **`N_WORK_SLABS` is 4** under `sdev`/`pdev`, not the production default.
* **Basenames must be unique** across every `vpath` directory (§2.2).

---

## 12. File index

| Path | Role |
|---|---|
| `scripts/kdev.sh` / `sdev.sh` / `pdev.sh` | the three loops |
| `scripts/gen_golden.py` | PyTorch → `tests/golden/<tier>/*.tapidgold` |
| `scripts/run_gates.sh` | the broader gate sweep, not one of the three loops |
| `models/workerop/qwen3_6_27b_dense/*.cu` | WorkerOP bodies + descriptors (developer surface) |
| `models/sop/qwen3_6_27b_dense/*.{cu,cuh}` | SOP descriptors, tile strategies, node-kind ids |
| `tests/ut/models/qwen27b_kernel_test.cu` | `kdev` runner + `kKernels[]` |
| `tests/st/models/sop_gate_test.cu` | `sdev` runner + `kCases[]` |
| `tests/st/core/sop_test_sops.cu` | Step-3 gate SOPs (`sop_a/b/fullbar/ffn/residual`, …) |
| `tests/ut/source_contracts/sdk_boundary_lint.sh` | public-header-only boundary gate |
| `src/core/host_side/pyshim.cu` | the flat C ABI `libtapid_py.so` exposes |
| `python/tapid/bench/abi.py` | ctypes mirror, validated against the `.so` at import |
| `python/tapid/bench/session.py` | `Session`: lifecycle, bind, submit, fetch |
| `python/tapid/bench/pipeline.py` | node list → `SetProgramPayload` |
| `python/tapid/bench/case.py` | `Case` dataclass + `compare()` |
| `python/tapid/bench/runner.py` | discovery, session-per-case, reporting |
| `tests/st/models/pipeline_cases/*.py` | `pdev` cases (drop-in, no rebuild) |
| `python/tapid/phase5b/cases_dev/*.py` | golden generators (drop-in) |
| `include/tapid/worker_op.cuh` | `TileCtx`, `KernelDescriptor`, `REGISTER_WORKER_OP` |
| `include/tapid/sop.cuh` | `SOP`, `REGISTER_SOP`, `REGISTER_TILE_STRATEGY` |
| `include/tapid/registry.cuh` | `Registrar`, `RegistryList()`, `InitRegistries()` |
| `models/model_assembly/qwen3_6_27b_dense/model_spec.cuh` | frozen op/node ids, dims, descriptors |
| `tests/common/golden_loader.cuh` | host-only `.tapidgold` reader |
| `docs/tasks/vLLM_Qwen3-6-27B/HOWTO_run_kernels.md` | the task-oriented companion |
| `docs/superpowers/specs/2026-08-11-python-pipeline-scaffold-design.md` | why the shim exists |
