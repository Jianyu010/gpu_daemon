# HOW-TO — write a kernel, run it, compare it to PyTorch

Audience: kernel and SOP developers on the Qwen3.6-27B port.
Companion to `WORKPACKAGE_week1_qwen27b.md` (who does what) — this doc is *how*.

**Three commands. That is the whole scaffold.**

```bash
./scripts/kdev.sh rmsnorm      # does ONE WorkerOP body's math match PyTorch?
./scripts/sdev.sh gdn          # does my SOP actually run through TAPID?
./scripts/pdev.sh gdn          # same, with weights and oracle owned by Python
```

Each generates what it needs, builds, runs on the GPU, and prints PASS/FAIL.
They answer different questions and none substitutes for another — see
[§10](#10-which-test-answers-which-question) if you only read one section.

Everything you add is a **drop-in**. A kernel is a new `.cu` in
`tests/qwen27b_ops/`; a SOP is a new `.cu` in `tests/qwen27b_sops/`; a golden is
a new `.py` in `python/tapid/phase5b/cases_dev/`; a Python pipeline case is a new
`.py` in `python/tapid/bench/cases/`. All four are picked up by glob. You never
edit a shared registry, and you never edit TAPID core.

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
== building qwen27b-kernel-test (ARCH=sm_80)
== running (GPU=0, timeout=300s)
qwen27b_kernel_test  (goldens: golden/tiny)
  [PASS] example_scale      [golden] max_abs=0.000e+00 max_rel=0.000e+00 ...

ALL PASS  1 passed, 0 failed, 0 skipped
```

If you will be writing SOPs too, do the same for the other loop (needs 4 GPUs):

```bash
./scripts/sdev.sh example
```

Both templates are deliberately trivial and already green. Getting them green
first means every later failure is yours, which is the whole point of having
them.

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

A golden is a fixed dataset: **seeded random inputs + weights, and the output
PyTorch computed from them**, all in one self-describing binary. The GPU never
computes the expected value — it only runs your kernel over the stored inputs,
and the runner diffs the result against the stored `expected`. That is why a
golden diff is a real result and "it looks right" is not.

```
golden_cases.py            .tapidgold                    kdev.sh
  ref_rmsnorm(x, w)   ->   x, weight, expected      ->   upload x/weight
  (the executable spec)    (seeded, committed)           run YOUR body
                                                         download, diff expected
```

`python/tapid/phase5b/golden_cases.py` holds the PyTorch reference for every
kernel the model port needs. **Those functions are the executable spec.** If
your kernel disagrees with one, one of the two is wrong, and the argument is
settled by reading that file — not by reading your kernel.

Every draw is seeded, so regenerating on any machine must produce byte-identical
files. If it does not, the goldens have stopped being a fixed dataset and any
pass is meaningless. `test_generation_is_deterministic` guards this.

Regenerate any time:

```bash
python scripts/gen_golden.py --out golden          # tiny tier
python scripts/gen_golden.py --tier real --out golden   # real 27B widths
python scripts/gen_golden.py --list                # what exists
```

### 3.1 Adding a golden for YOUR kernel

You do **not** edit `golden_cases.py`. That file is the model port's own set,
not a registry everyone touches. Drop a module in
`python/tapid/phase5b/cases_dev/` and it is discovered:

```python
# python/tapid/phase5b/cases_dev/my_kernel.py
import torch
from ..golden import randn

def ref_my_kernel(x, weight):
    """THE EXECUTABLE SPEC. Clearest, not fastest."""
    return x.float() * weight.float()

def case_my_kernel(d):
    x = randn((d["rows"], d["hidden"]), seed=4242)   # seeded, ALWAYS
    w = randn((d["hidden"],), seed=4243)
    return {"x": x, "weight": w, "expected": ref_my_kernel(x, w)}

CASES = {"my_kernel": case_my_kernel}
```

```bash
python scripts/gen_golden.py --case my_kernel
./scripts/kdev.sh my_kernel
```

Copy `cases_dev/example_dev_case.py` — it documents the full module contract.
Three rules the discovery enforces for you, loudly:

- **Derive every shape from `d`.** Hardcode a size and your case only works on
  one tier. Need a dimension the tiers do not carry? Declare `EXTRA_DIMS`.
  *Adding* a dim is supported; *changing* one is an error — other cases depend
  on it.
- **Seed every draw** via `golden.randn` / `golden.seeded`.
- **Names are owned.** A dev case that collides with a shipped case, or with
  another dev module, is a hard error naming both sides. Nobody silently
  shadows `rmsnorm`.

An out-of-tree module works too: `--module my.dotted.path`.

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

These two were blocked on issue
[#68](https://github.com/Jianyu010/gpu_daemon/issues/68) — `ctx.in(1)` used to
be `nullptr` at any stage > 0. **That landed** (348e688): `JobIssuer` stamps the
SOP source as `in[1]` for any body declaring `n_inputs = 2`, and `sop_test`
Gate R covers it. Both kernels are unblocked; they just need bodies written.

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

1. **Public headers only.** Kernel TUs (`tests/qwen27b_ops/`) and SOP TUs
   (`tests/qwen27b_sops/`) include `tapid/*.cuh`, `models/qwen27b_contract.cuh`,
   and their own companion header. Never `host_scheduler.cuh`,
   `scheduler_daemons.cuh`, `device_agent.cuh`, `workers.cuh`,
   `data_substrate.cuh`, or `kernels/...`. Check with `make sdk-boundary-lint`
   (`sdev.sh` runs it for you before every build). The lint greps raw file
   content, so naming a private header **in a comment** trips it too.
2. **Do not edit TAPID core.** Anything in `src/` or the non-`tapid/` headers is
   off limits. Blocked? Tell the Lead; core goes issue → branch → PR.
3. **Do not edit the contract header.** Op ids and descriptors are frozen and
   the other track depends on them.
4. **No kernel is done without a golden diff.** "It looks right" is not a
   result. If your golden does not exist yet, say so and say why.
5. **FP32 only this week.** No BF16 anywhere.

---

## 8. SOPs — `./scripts/sdev.sh`

A WorkerOP is one tile of math. A **SOP is the stage plan** that gets tiles of
math executed in the right order against the right buffers: how many stages,
what each runs, what the next stage waits for, how much scratch the whole thing
needs. `JobIssuer` reads it. You never edit `JobIssuer`.

`kdev.sh` cannot test any of that. It hand-builds a `TileCtx` and calls your body
directly — deliberately, so a kernel test fails for kernel reasons only. `sdev.sh`
is the other half: **real daemons, real scheduler, real scratch**.

### 8.1 Add a SOP — three edits

**Edit 1** — copy `tests/qwen27b_sops/example_sop.cu` and its `.cuh`. Glob-built,
no Makefile change. Public `tapid/*.cuh` headers only; the boundary lint enforces
it and `sdev.sh` runs the lint before it builds.

```cpp
SOP MakeGdnSop()
{
    SOP s{};
    s.n_stages   = 3u;
    s.n_pingpong = 1u;                      // scratch between stages
    s.n_pinned   = 0u;                      // reserved in 5a; must stay 0
    s.fetch      = FetchRule::Single;
    s.fanout     = FanoutRule::SingleSink;
    s.weight_src = WeightSource::RoutedExpert;
    s.handler    = JobHandlerMode::WORKER;
    s.out_pc     = OutputPcPolicy::DefaultNext;

    s.stage[0].func = qwen27b::op::GdnConvSiLU;
    s.stage[0].dep  = StageDependency::FullBarrier;   // the scan needs ALL rows
    s.stage[1].func = qwen27b::op::GdnScan;
    s.stage[1].dep  = StageDependency::RowStripe;
    s.stage[2].func = qwen27b::op::GdnGateNorm;
    s.stage[2].dep  = StageDependency::TileLocal;
    return s;
}
```

The five fields that decide behaviour:

| Field | Gets wrong how |
| --- | --- |
| `n_stages` | live entries of `stage[]` |
| `n_pingpong` | scratch blocks claimed. Declared demand is charged against `N_WORK_SLABS` at load; over-declare and `set_program` **rejects the program** — that is the intended failure, not a bug |
| `stage[i].dep` | what the NEXT stage waits for. Weakest legal value (§5 table). Too strong serializes; too weak races silently |
| `fetch` / `fanout` | `Single` / `SingleSink` for a plain local chain |
| `weight_src` | `RoutedExpert` if any stage reads expert weights, else `None` |

**Edit 2** — one row in `kCases[]`, `tests/sop_gate_test.cu`:

```cpp
SopCase{
    "gdn", "GDN layer: conv+SiLU -> scan -> gated norm",
    {qwen27b_sopdev::kGdnNodeKind},          // the pc-program
    rows, cols, /*expert_hint=*/1u, /*tol=*/1e-4,
    /*setup=*/nullptr,                        // or a weight-staging lambda
    UniformInput(TEST_INPUT_VALUE),
    ElementwiseOracle([](double x){ return /* closed form */; }),
},
```

> The field order above is the current `SopCase`. An earlier draft of this doc
> showed an `/*n_rows_submit=*/0u` argument between `expert_hint` and `tol`; that
> field was removed by PR #93 (runtime shape consistency — rows/cols are now
> explicit end to end) and a row copied from the old example will not compile.

`UniformInput` / `ElementwiseOracle` cover the common shape in one line. A case
that needs more — row-varying input, a column-reducing oracle — writes its own
lambdas; see the shipped `ffn` row.

**Edit 3** — `./scripts/sdev.sh gdn`

### 8.2 Testing a SEQUENCE of kernels

Two ways to compose, and they are not the same thing:

**Stages inside one SOP** (`s.n_stages = 3`, one node kind). One scratch set, one
block claim, stages gated by `stage[i].dep`. **This is what a GDN layer should
be.**

**SOPs chained in a program** — the case's step list takes several node kinds:

```cpp
{kGdnConvNode, kGdnScanNode, kGdnGateNode},   // three SOPs, one program
```

Each publishes a block the next re-fetches. Heavier: use it when the boundary is
a genuine pipeline stage, not just a stage edge. The shipped `chain` case
demonstrates this over three SOPs including a `FullBarrier` edge.

### 8.3 First run

```bash
./scripts/sdev.sh example
```

`example` is a template SOP that already passes: two stages over a ping-pong
scratch, `out = 2*in + 5`. Green means daemons, registration, scratch and
oracle plumbing all work, and any later failure is yours. To watch it catch a
real error, change the `5.0f` in `example_sop.cu` and re-run.

`sdev.sh` needs `MAX_DEVICES` (4) GPUs — it brings up the real scheduler. Fewer and
it prints `[SKIP]` and **exits 0**, so check the output, not just `$?`.

---

## 8.5 The third loop — `./scripts/pdev.sh`

`sdev.sh` costs you a C++ case row and a C++ oracle lambda, both compiled in. When
your oracle wants torch — a captured golden, a reference module, anything you would
rather write in Python — use `pdev.sh` instead.

```bash
./scripts/pdev.sh              # every wired case
./scripts/pdev.sh gdn          # one case
./scripts/pdev.sh --registry   # every REGISTER_* in the .so
```

**Same daemons.** `pdev.sh` builds `build/libtapid_py.so` from the same sources as
`build/sop_gate_test`, differing by one translation unit (`src/tapid/pyshim.cu`
instead of `tests/sop_gate_test.cu`) and `-fPIC`. Python drives it with ctypes.
`Pipeline` builds byte-identical programs to `BuildProgram()`, which is why the
ported cases must agree with `sdev.sh` — divergence means the scaffold is wrong,
not your SOP.

**A case is one file**, `python/tapid/bench/cases/<your>.py`, exporting
`build(abi) -> [Case(...)]`. No Makefile edit and **no recompile** — as long as your
SOP TU is already in `tests/qwen27b_sops/` and its bodies in `tests/qwen27b_ops/`,
both of which the shim links.

```python
def _setup(session) -> bool:
    import torch                      # import INSIDE setup, so --list works without torch
    pool = torch.zeros(n, dtype=torch.float32, device=f"cuda:{session.gpu_ids[0]}")
    pool[...] = ...
    torch.cuda.synchronize(device=session.gpu_ids[0])
    session.bind_expert_pool(0, pool, slot_ids, offsets_elems, dtype=DTYPE_F32)
    return True
```

Three rules that are not style:

1. **Stage weights in `setup`, which runs BEFORE launch.** `omni_entry` is a
   persistent grid: once resident it holds the device and never yields, so a CUDA
   kernel launched afterwards is never scheduled. `torch.zeros(..., device='cuda')`
   is a fill **kernel** — staging with torch after launch hangs forever with no
   error from either side. (`sop_gate_test` stages after launch and gets away with
   it only because its poke is a `cudaMemcpy`: a copy-engine DMA runs alongside a
   resident kernel; a kernel does not.)
2. **`offsets_elems` are ELEMENTS, not bytes.** Bytes give you addresses 4× too far
   out, silently.
3. **Activations are CPU float32.** `submit` rejects a CUDA tensor
   (`"submit takes HOST data; move the tensor to CPU first"`) and refuses a
   non-float32 dtype rather than casting. Weights get a device-pointer door;
   activations do not.

`pdev.sh` runs on **one** GPU (`--gpus 0`), unlike `sdev.sh`. Set `ports_from="<case>"`
when your case mirrors an `sdev` row — on failure the runner tells you which
`sdev.sh` case to compare against, which is the fastest way to separate a scaffold
bug from a SOP bug.

Full mechanism — what gets linked where, what the registration does at startup, the
whole Python API — is in [`scripts/README.md`](../../../scripts/README.md).

---

## 9. Running a whole layer

Once your SOPs are green, the layer gets assembled through the TAPID facade.
That path is Intern A's A6–A8 and follows
`tests/phase5a_step6p5_full_procedure_test.cu`, the worked example:

```cpp
HostScheduler scheduler;
scheduler.Initialize(gpu_ids, n, /*synthetic_experts=*/true);   // see note below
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

**The third `Initialize` argument is not optional in practice.** Since PR #81 a
scheduler boots with an **unbound** weight pool by design — the daemon no longer
synthesizes weights, and their real owner is expected to bind them. `synthetic_experts`
defaults to `false`, so `Initialize(gpu_ids, n)` followed by `feed` gives you a batch
that fails weight resolution. Either pass `true` (test stand-in, what every gate does),
set `TAPID_SYNTHETIC_EXPERTS=1`, or bind a real pool with `HostScheduler::BindExpertPool`
before feeding. See the weight row of the API matrix in the root
[`README.md`](../../../README.md#3-control-api--the-capability-matrix) — that entry
point is slated to be renamed `bind_weights` and lifted onto `TapidRuntime`.

The developer-TU layout to copy is `tests/phase5a_step6p5_kernels/` — separate
TUs for WorkerOPs, SOPs, and the layer-shape template, plus a shared vocabulary
header. Its `README.md` documents the same persona boundary this doc describes.

---

## 10. Which test answers which question

Five levels. Each catches what the one below cannot. Green at one level says
nothing about the level above it.

| Level | Command | Proves | Blind to |
| --- | --- | --- | --- |
| Body math | `kdev.sh <kernel>` | your tile math vs PyTorch | everything scheduler-side |
| One SOP | `sdev.sh <case>` | `SopFor`, per-stage extents, scratch claim/release, stage dep edges, weight stamping, terminal publish | multi-SOP handoff; the real weight-ingest door |
| SOP sequence | `sdev.sh <case>`, multi-kind step list | pc-program advance, block handoff between SOPs | model assembly |
| Same, torch-owned weights + torch oracle | `pdev.sh <case>` | everything `sdev` proves, **plus** `BindExpertPool` with a caller-owned allocation — the door vLLM will use | model assembly |
| Whole layer | `phase5a_step6p5_full_procedure_test` | `load_model` / `feed` / `gather` through the facade | — |

**What `kdev.sh` does NOT cover, concretely.** It crosses exactly one real seam —
the `WorkerBodyFor` registry lookup — and hand-builds everything else. So it
never exercises `WorkerDescFor` (**your `KernelDescriptor` is never read**),
`BuildTileCtx`, `ApplyDimRule` (K/N come from the golden's shapes, not from your
`dim_rule`), the dtype tags, or `emit_row`. A kernel can be green in `kdev.sh`
and wrong in the engine because its `dim_rule` is wrong. `sdev.sh` is what
catches that.

---

## 11. GDN — known gaps

**Status update (2026-08-12).** This section was written when the GDN bodies were
unwritten. They now exist. `tests/qwen27b_ops/` carries `gdn_input_proj`,
`gdn_conv_silu`, `gdn_scan_prep`, `gdn_scan`, `gdn_gate_norm` and
`gdn_out_proj_accum`, all wired into `kKernels[]`; `tests/qwen27b_sops/gdn_sop.cu`
registers them as a **seven-stage** SOP twice — once at production width
(`qwen27b::node::LinearMixer`) and once at reduced width
(`qwen27b::gdn_e2e::kNodeKind`) for numerical acceptance. Both `sdev.sh gdn` and
`pdev.sh gdn` run that reduced-width SOP against one shared PyTorch golden
(`golden/tiny/gdn_prefill_e2e.tapidgold`) at `tol=3e-4`. The arity and capture
notes below still apply and are why the golden is shaped the way it is.

`gdn_conv_silu` and `gdn_gate_norm` have working analytic goldens. The scan is
the one with history:

**`gdn_scan` has no analytic reference and never will.** The recurrence's decay
parameterization, beta/delta-rule form, and chunking boundaries are specific to
this Qwen release; a plausible-but-wrong reimplementation would *certify a wrong
kernel*. The golden is therefore **captured** from the real
`Qwen3_5GatedDeltaNet` — `python/tapid/phase5b/golden_gdn.py` constructs the
module at fixture widths, drives it with a seeded input, and records what the
module's own scan function was handed and what it returned.

```bash
python scripts/gen_golden.py --tier tiny --gdn-from-transformers
```

It is opt-in (`HF_BACKED`) so the default sweep still runs with only torch
installed. The emitted case carries `transformers_version` so a golden whose
reference moved is identifiable without re-running the capture. The capture
refuses to run through flash-linear-attention's fused kernel — that path is
GPU-only and not byte-reproducible.

Two things to know before writing the scan body:

- **Arity.** The scan consumes five operands (q, k, v, g, beta) but
  `MAX_JOB_INPUTS` is **2**. The golden ships both raw tensors and packed forms
  (`qkv_packed`, `g_beta`) so the kernel is writable today; a cleaner binding is
  a core ABI question for the Lead, not a workaround to invent.
- **q/k are captured post-`repeat_interleave`**, so all of q/k/v are `v_heads`
  wide. That is what the scan actually consumes, and it is *not* the conv
  stage's narrower `mixed_qkv`.

- **`GdnConvSiLU` declares `FullBarrier`** and that is not conservatism: the scan
  is sequential over sequence positions and `StageDependency` has no "all
  previous rows" value. `RowStripe` only gates on all *columns* of the consumer's
  own row.

---

## 12. Status of this document

**Verified on the node.** `kdev.sh` passes every wired kernel and `sdev.sh` passes
its SOP cases. This doc is a procedure, not a proposal.

**Refreshed 2026-08-12** against `gdn_prefill_e2e` (`b132dbb`). What changed since
the "both loops are green" run: a **third** loop (`pdev.sh`, §8.5) landed; the
`SopCase` field list lost `n_rows_submit` (PR #93); `sdev.sh` now has **five** cases
(`chain`, `ffn`, `residual`, `example`, `gdn`); `sop_gate_test` now links
`tests/qwen27b_ops/*.cu` as well, which is what lets a SOP name a body that lives
there; and a scheduler now boots with an **unbound** weight pool (§9).

Also verified off-node: golden generation and the full Python suite (55 tests),
including byte-reproducibility of every case and of the GDN capture; both CUDA
targets compile clean in `nvidia/cuda:12.3.1-devel-ubuntu22.04` (nvcc 12.3,
`-arch=sm_80 -rdc=true`).

Resolved since the first draft:

- The `config.cuh` tripwire has **landed** (`TOKEN_COL_CAP` 17408,
  `N_ROWS_BUFFER` 1024). The contract header's `static_assert`s pass.
- Issue [#70](https://github.com/Jianyu010/gpu_daemon/issues/70) (missing
  `<cstdio>` in `tapid/worker_op.cuh`) is **fixed**. No workaround needed.
- `kdev.sh` used to report **every** kernel as `got 0, want <golden>`. It
  reserved the whole 48 KB shared-memory cap, so the launch was rejected and the
  kernel never ran — and nothing checked `cudaGetLastError()`, so the zeroed
  output went straight to the diff. Fixed and **confirmed green on GPU**: the
  runner now reserves what the persistent launch reserves, checks the launch,
  and counts blocks that reached the body. If you see all-zero output again, it
  will say why.
- `down_accum`'s committed golden was missing the `residual` tensor its own
  `kKernels[]` row binds. Regenerated. (`GoldenCase::at` **aborts** on a missing
  tensor, so that would have been a hard crash the day #68 landed.)

- Issue [#68](https://github.com/Jianyu010/gpu_daemon/issues/68) (the residual
  carrier — `ctx.in(1)` was `nullptr` at any stage > 0) is **fixed** (348e688):
  `JobIssuer` now stamps the SOP source as `in[1]` for bodies that declare
  `n_inputs = 2`. `sop_test` Gate R covers it. `DownAccum` / `OutProjAccum` are
  unblocked — they are waiting on a body being written, not on core.

Still open: nothing in the scaffold. The remaining work is kernels and SOPs.
