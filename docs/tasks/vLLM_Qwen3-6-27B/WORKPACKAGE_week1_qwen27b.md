# Work Package — Week 1: one Qwen3.6-27B layer end-to-end

**Window:** 2026-08-06 → 2026-08-12
**Branch:** `vllm_qwen3-6-27B_dev`
**Node:** L20X-4 (see memory note: `make clean` first, sm_89, one GPU test at a time)

---

## 1. Goal

> **One linear-attention (Gated DeltaNet) layer of Qwen3.6-27B runs end-to-end
> through the TAPID pipeline on one GPU and matches a PyTorch golden.**

Definition of done, all four required:

1. Every kernel below passes its `.tapidgold` unit test at `atol=1e-4, rtol=1e-4`.
2. The layer runs as a registered SOP through `load_model` / `feed` / `gather`.
3. The layer's output matches the PyTorch golden for the same input.
4. Every number above was produced by a command someone else can re-run.

**Explicitly NOT in week 1:** full attention, LM head, embedding, the 64-layer
repeater, multi-GPU, BF16, decode/KV cache, vLLM integration.

---

## 2. Model facts (frozen — do not re-derive)

Qwen3.6-27B is **DENSE**. `model_type: qwen3_5`, not `qwen3_5_moe`. There is no
router, no experts, no MoE anything.

| Property | Value |
| --- | --- |
| Layers | 64 = `(3 linear_attention + 1 full_attention) × 16` |
| Hidden | 5120 |
| MLP intermediate | 17408 (dense) |
| Linear attn | 16 key heads × 128, 48 value heads × 128, conv width 4 |
| Fused `in_proj_qkv` | 2048 + 2048 + 6144 = 10240 |
| Scan dtype | **fp32 mandatory** (`mamba_ssm_dtype: float32`) |
| Weights this week | FP32, one card |

Authoritative copies: `include/models/qwen27b_contract.cuh` (device side),
`python/tapid/phase5b/qwen27b.py::QWEN27B_TEXT_DEFAULTS` (host side).

---

## 3. Ground rules

**The contract header is frozen.** `include/models/qwen27b_contract.cuh` holds
op ids, `KernelDescriptor`s, and dims. Both interns include it. Changing an id
or a descriptor silently invalidates the other person's work — treat any edit as
a renegotiation that goes through the Lead.

**Client code only.** Kernel TUs include `tapid/*.cuh` and the contract header,
nothing else. No `scheduler_daemons.cuh`, no `func_registry.cuh`, no
`device_config.cuh`. `tests/sdk_boundary_lint.sh` enforces this.

**Do not edit TAPID core.** If core blocks you, stop and tell the Lead. Core
changes go issue → branch → PR (Phase 5b entry rule). The one pre-authorized
exception is §6.1 below, which the Lead performs.

**No kernel is "done" without a golden.** A kernel that has been eyeballed is
not done. A kernel whose golden does not exist yet is not done; say so.

**Everything runs in FP32 this week.** No BF16 conversion anywhere.

---

## 4. Shared artifacts (already in the repo)

| Artifact | What it is |
| --- | --- |
| `include/models/qwen27b_contract.cuh` | op ids, descriptors, dims, residual convention |
| `include/models/golden_loader.cuh` | C++ `.tapidgold` reader + comparator |
| `python/tapid/phase5b/golden_cases.py` | reference implementations = executable kernel spec |
| `scripts/gen_golden.py` | golden generator |
| `python/tapid/phase5b/reference_harness.py` | whole-model hook capture (week 2) |

Generate goldens: `python scripts/gen_golden.py --out golden` → `golden/tiny/*.tapidgold`

Use from a CUDA test:

```cpp
#include "models/golden_loader.cuh"
using namespace tapid_golden;

GoldenCase c = LoadGoldenCase("golden/tiny/rmsnorm.tapidgold");
// upload c.at("x"), c.at("weight"); run body; download `got`
GoldenDiff d = CompareToGolden(got.data(), c.at("expected"));
if (!d.Passes(1e-4f, 1e-4f)) { printf("%s\n", d.Describe().c_str()); return 1; }
```

---

## 5. The residual convention — read this before writing any kernel

Qwen layer dataflow:

```
h = x + Mixer(RMSNorm(x))
y = h + MLP(RMSNorm(h))
```

`x` must survive while the branch is computed. TAPID keeps the **entire fork-join
inside ONE multi-stage SOP**: the SOP's source block is held `B_INUSE` for the
whole SOP, so the last stage can add it back.

GDN branch = one SOP, five stages (`MAX_PIPELINE_STAGES` is 16):

```
stage 0  RMSNorm          in: SOP source (x)   -> scratch
stage 1  conv1d + SiLU                         -> scratch
stage 2  GDN scan                              -> scratch
stage 3  gate norm                             -> scratch
stage 4  out_proj + residual                   -> SOP sink
```

A body reaches `x` by declaring `n_inputs = 2` and reading `ctx.in(1)`:

```cpp
out[i] = computed + ctx.in(1)[i];      // ctx.in(1) == x
```

### This is BLOCKED on a core change (L0)

Today a multi-stage SOP is a strict linear chain through the ping-pong scratch
ring, and multi-input operands are stamped **only at stage 0**. So at stage 4,
`ctx.in(0)` is the previous scratch and `ctx.in(1)` is `nullptr` — the source is
alive but unreachable.

issue #68 (https://github.com/Jianyu010/gpu_daemon/issues/68) is the ~3-line fix. **Do not write
`OutProjAccum` or `DownAccum` against a workaround** — wait for it. Everything
else (the mixer stages, the MLP, RMSNorm) is unblocked.

### Two things that are NOT the convention

An earlier draft of this plan said the sink arrives pre-seeded with `x` and
bodies should `+=` into it. **That was wrong** — `ClaimReservedSink` picks the
first eligible block, so a later step's sink cannot be pinned to the block
holding `x`. Bodies **add `ctx.in(1)`**; they do not accumulate into `ctx.out()`.

`SOP.n_pinned` is also not it. That mechanism is fully landed and holds a block
*across* SOPs; the Qwen residual lives inside one SOP and does not need it.

### The failure mode

A last-stage body that forgets the `ctx.in(1)` add drops the residual, and the
model still runs, producing plausible-but-wrong output. The `down_accum` golden
carries `expected_if_overwrite_bug` so the runner names this failure directly
instead of leaving it to review.

## 6. Assignments

### 6.0 Lead — golden vectors, then unblock

Your week-1 output is the thing neither intern can produce. IO/pybind is handed
to the vLLM team (issue #69 (https://github.com/Jianyu010/gpu_daemon/issues/69) is filed).

| # | Task | Done when |
| --- | --- | --- |
| **L0** | **Residual source operand** — issue #68 (https://github.com/Jianyu010/gpu_daemon/issues/68), core issue → branch → PR. **Blocks A5 and B5.** | A 2-stage SOP body reads the SOP source through `ctx.in(1)`; all existing gates unchanged |
| L1 | **Config change** (§6.1) — you own it, not the interns | Contract header's `static_assert`s compile |
| L2 | **GDN scan golden** from pinned Transformers | `golden/tiny/gdn_scan.tapidgold` exists; version recorded |
| L3 | Golden for `out_proj + residual` (A's analogue of `down_accum`) | Case exists with both expectations |
| L4 | Daily numerical gate (§8) | — |
| L5 | Hand issue #69 (https://github.com/Jianyu010/gpu_daemon/issues/69) to the vLLM team | Issue filed |

**L2 is the single highest-value thing you do this week.** Without it Intern A
cannot distinguish "my kernel is wrong" from "my understanding of the recurrence
is wrong", which is the failure mode that eats a week. `scripts/gen_golden.py::
build_gdn_scan_case` is a scaffold that deliberately refuses to fabricate the
recurrence; complete it against the installed Transformers module. Do it Monday.

#### 6.1 The config change (Lead only)

The stock config cannot carry this model. One commit, three edits in
`include/config.cuh`:

```
TOKEN_COL_CAP   8192 -> 17408   // MLP intermediate must fit one block row
N_ROWS_BUFFER   8192 -> 1024    // else every block becomes 544 MiB
MAX_PROGRAM_SECTIONS  3 -> 68   // week 2 (layer repeater); harmless now
```

Whole-system blast radius and a full rebuild — that is why it is not an intern
task. Do it first so neither intern is blocked on the other's rebuild. The
contract header's `static_assert`s fail until this lands; that is intentional.

---

### 6.1 Intern A — Gated DeltaNet mixer + integration

**Owns:** the linear-attention branch (48 of 64 layers in the real model) and
assembling the layer end-to-end.

This is the harder track. The scan has no shortcut version that produces correct
output. **Correct and slow is the week-1 bar** — a materialized or chunked
reference implementation is explicitly acceptable before any fused kernel
(OVERVIEW §9).

| Step | Task | Done when |
| --- | --- | --- |
| A1 | Read contract header §5 + this doc §5 | — (A5 is gated on the Lead's L0) |
| A2 | `GdnConvSiLU` — causal depthwise conv1d w=4 + SiLU | `gdn_conv_silu` golden passes |
| A3 | `GdnGateNorm` — RMSNorm-gated output | `gdn_gate_norm` golden passes |
| A4 | `GdnScan` — chunked recurrent scan, **fp32** | `gdn_scan` golden passes (needs L2) |
| A5 | `OutProjAccum` — out_proj + residual per §5 | golden from L4 passes, incl. the overwrite-bug case |
| A6 | SOP descriptor for the 5-stage `LinearMixer` | registers; `dump_config` lists it |
| A7 | Layer-shape template via `REGISTER_LAYER_SHAPE` | `load_model` installs a 1-layer program |
| A8 | **Integration**: feed → run → gather, diff vs golden | layer output matches PyTorch |

**Start A2 and A3 on day 1.** Their goldens already exist, so you are not
blocked waiting for L2. Do not sit idle waiting for the scan golden.

**Start A6/A7 by Wednesday, not Friday.** Integration is half the week-1 goal;
if it starts on day 6 it does not finish.

Two things that will bite:

- **`GdnConvSiLU` declares `produces_dep = FullBarrier`, and that is not
  conservatism.** The scan is sequential over sequence positions and
  `StageDependency` has no "all previous rows" value — `RowStripe` only gates on
  all *columns* of the consumer's own row. FullBarrier is the only value that
  gives the scan a fully materialized input. Weakening it races silently.
- **Causality direction.** A conv or scan that reads the future is invisible in
  aggregate statistics and destroys the model. The goldens test this directly
  (impulse-response tests in `test_phase5b_golden.py`).

---

### 6.2 Intern B — RMSNorm + dense MLP

**Owns:** the normalization and feed-forward path. Every layer uses both.

| Step | Task | Done when |
| --- | --- | --- |
| B1 | `RmsNorm` — **day 1, blocks Intern A** | `rmsnorm` golden passes |
| B2 | Hard-coded weight stub (§6.3) | A tensor reaches `ctx.weight(0)` on device |
| B3 | `DenseGemm` — descriptor-driven, generalize `expert_ffn.cu` | `dense_gemm` golden passes |
| B4 | Dense SwiGLU: reuse existing `GateUpSwiGLUBody` | `gateup_swiglu` golden passes |
| B5 | `DownAccum` — down_proj + residual per §5 | `down_accum` golden passes, **including the overwrite-bug case** |
| B6 | SOP descriptor for the `Mlp` branch (norm + gate/up + down, one SOP) | registers; hand to A for A8 |

**B1 is day 1 and non-negotiable** — Intern A's stage 0 is your RMSNorm. Ship it
before anything else.

Good news on B4: `GateUpSwiGLUBody` and `DownBody` already exist in
`src/kernels/expert_ffn.cu` and drop onto the dense MLP unchanged. Gate
`[17408,5120]`, up `[17408,5120]`, down `[5120,17408]` each hold exactly
17408 × 5120 = 89,128,960 elements, so the existing uniform weight-stride
addressing already works and `MAX_JOB_WEIGHTS=3` fits exactly. Verify against the
golden rather than assuming.

**Weight layout trap:** HF stores projections `[out, in]`; the TAPID GEMM bodies
index B k-major `[in, out]`. Every golden ships both — `w_hf` and `w_kmajor` —
so the transpose is explicit. Transpose at load; do not add a transposed-B path
this week.

#### 6.3 The weight stub (Intern B, then shared)

`ResolveWeight` returns a zero struct and there is no WeightPool. **We are not
building the real loader this week.** Write ~100 lines that memcpy a handful of
FP32 tensors into the weight arena at known offsets so `ctx.weight(i)` returns
something real.

Constraints:
- Mark it loudly test-only. It must be obvious in review that this is scaffolding.
- Do not make it look like a loader; do not name it `load_weights`.
- Layout must match what `WorkerWeightStrideElements` computes so the real
  loader can replace it without touching kernels.

---

## 7. Timeline

| Day | Lead | Intern A | Intern B |
| --- | --- | --- | --- |
| Mon | **L0 core fix**, L1 config | A1 read, start A2 | B1 RMSNorm |
| Tue | L0 PR lands, start L2 | A2 conv done, A3 | B2 weight stub, B3 |
| Wed | L2 GDN golden, L3 | **A6/A7 start** + A4 | B4 SwiGLU |
| Thu | L4 gate, L5 handoff | A4 scan | B5 DownAccum, B6 SOP |
| Fri | L4 gate | A5 + A8 integration | B6 done, support A8 |
| Sat | **Go/no-go review** | A8 close | — |

**Wednesday is the decision point.** If A4 has no correct scan by Wednesday
evening, descope: run the layer with a stub mixer, prove the pipeline and the
MLP path end-to-end, and move the scan to week 2. Making that call late is what
turns a slipped week into a slipped month.

---

## 8. Daily gate — 30 minutes, Lead runs it

Not a status meeting. One numerical check per track:

> "Show me this kernel's output diffed against its golden, and the tolerance."

Anything without a golden diff is not done, regardless of how it looks. Report
one of exactly three states: **green** (golden passes), **red** (golden fails,
here is the diff), **blocked** (naming the blocker and its owner).

---

## 9. Risks

| Risk | Owner | Mitigation |
| --- | --- | --- |
| GDN scan not correct in a week | A | Slow/materialized version is acceptable; Wed descope point |
| GDN golden slips → A flies blind | **Lead** | L2 is Monday's top priority |
| L0 slips → A5/B5 blocked all week | **Lead** | L0 is Monday; it is ~3 lines, but it is a core PR |
| Residual silently dropped (missing `ctx.in(1)` add) | A + B | §5; both goldens carry the overwrite-bug case; Lead verifies both |
| Integration bunches at Friday | A | A6/A7 start Wednesday |
| Config change blocks everyone | Lead | L1 lands Monday morning |
| Contract header not compile-verified | Lead | It has never been through nvcc — build it on L20X on Monday |

---

## 10. Open items — resolve day 1

1. ~~C1 vs C2 for the residual~~ — **resolved**: neither. The SOP source is
   exposed as `ctx.in(1)`, pending L0 (issue #68 (https://github.com/Jianyu010/gpu_daemon/issues/68)).
2. **Contract header has never compiled.** Written on a machine without nvcc.
   Build it on L20X before anyone depends on it.
3. **`config.cuh` change is uncommitted** on this branch along with earlier
   MoE-era caps (`MAX_EXPERTS_PER_LAYER=256` etc.). Those are harmless for a
   dense model but should be reviewed rather than inherited silently.

---

## 11. Week 2 preview (not this week)

1. Full-attention layer: QK norm + **partial** RoPE (only 64 of 256 dims),
   causal 24:4 GQA, swish output gate. Goldens already exist.
2. **Layer repeater.** The mechanism already exists — `SECTION_REPEAT` with
   `base_layer` / `layer_stride` / `count`, expanded by
   `ValidateAndUnrollProgram`. The only work is that a repeat section repeats
   *one* body while Qwen alternates `3 linear + 1 full`, so week 2 gives each
   layer its own section (hence `MAX_PROGRAM_SECTIONS` in §6.1).
3. Real weight loader replacing the §6.3 stub.
4. Whole-model comparison via `reference_harness.py`.
