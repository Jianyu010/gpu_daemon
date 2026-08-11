# Task Tracker — Qwen3.6-27B Week 1 (dense, one linear-attention layer)

> **Owner:** Intern B (RMSNorm + dense MLP) — this tracker is my own view.
> **Upstream contract:** [`WORKPACKAGE_week1_qwen27b.md`](WORKPACKAGE_week1_qwen27b.md) is the
> authority for who-does-what; this file tracks *my* progress against it and the
> Lead/Track-A dependencies that gate me.
> **Branch:** fork `BESTTOOLBOX/gpu_daemon` `vllm_qwen3-6-27B_dev` @ `776a264`
> (B1 GPU-PASS on A100 + upstream PR #83 opened; synced from upstream `cc72351` = PR #67 +
> fork's rmsnorm/dense_gemm/down_accum + DenseWeight v1 + N_DEVICES fix + .gitattributes)
> **Window:** 2026-08-06 → 2026-08-12

## 0. Change log

- **2026-08-10 (2nd)** — **B1 RMSNorm GPU-validated PASS on A100** + opened upstream PR.
  Jumpbox run (server `10.90.67.82`, container `g50056859`, A100-SXM4-80GB ×8,
  CUDA 13.1 / torch 2.10.0a0 nv, `sm_80`, GPU 0):
  `[PASS] rmsnorm  max_abs=7.152557e-07 max_rel=2.782866e-07` (tol 1e-4), exit 0.
  The jumpbox run surfaced **four fork-branch defects** (none were B1 kernel-logic
  bugs); all fixed and pushed to fork `6d85d1c`:
  (1) `N_DEVICES` undefined — `src/host_scheduler.cu` (3 sites) + `src/tapid/
  tapid_runtime.cu` (1 site) referenced `N_DEVICES` but `config.cuh` only
  defines `MAX_DEVICES` (issue #63 migration left these behind) → replaced with
  `MAX_DEVICES`; (2) `golden/tiny/rmsnorm.tapidgold` byte-corrupted (desync at
  tensor[1] under `read_case`) → regenerated via `gen_golden.py --case rmsnorm`
  (38552→38554 B, `x/weight/eps/expected` parse clean); (3) `.sh` CRLF on Windows
  checkout broke `#!/usr/bin/env bash` in-container → added `.gitattributes`
  pinning LF for `.sh/.py/.cu/.cuh/.cpp/.h/.hpp/Makefile` + `*.tapidgold binary`;
  (4) the B1 TU `qwen27b::RmsNorm` (bare, undefined) → `qwen27b::desc::RmsNorm`
  was already fixed in `63c2029`. Upstream **PR #83** opened
  (`Jianyu010/gpu_daemon#83`, `BESTTOOLBOX:rmsnorm-gpu-validation` → `main`,
  61 files / +4419/-330): the self-contained compilable slice of the phase5 ABI
  migration needed to build+run `qwen27b-kernel-test` — 16 headers (worker_op
  TileCtx `void*`+DType, buffer_types DType/DenseWeightTable, config TOKEN_COL_CAP
  raise), 14 src/*.cu (matching void*/DType casts), Makefile `LINK_SET` macro,
  4 kernel TUs + runner, 12 goldens, golden-gen python. Scope note: B3/B5 GPU
  validation deferred — PR #83 carries them as wired-but-not-yet-A100-verified.

- **2026-08-10** — completed **B3 (`DenseGemm`)** and **B5 (`DownAccum`)** kernel bodies.
  Both are drop-in TUs under `tests/qwen27b_ops/` (`dense_gemm_workerop.cu`,
  `down_accum_workerop.cu`) that include only public `tapid/*.cuh` headers + the frozen
  contract header — verified by `bash tests/sdk_boundary_lint.sh --extra-dropin-dir
  tests/qwen27b_ops` (OK). The `qwen27b_kernel_test.cu` `kKernels[]` rows for both are
  uncommented (binding `x`/`w_kmajor`/`expected` for B3; `h`/`residual`/`wd_kmajor`/
  `expected` for B5). Both bodies are the standard 128×128-block / 8×8-per-thread /
  BK=16 shared-memory K-blocking GEMM (mirroring the in-tree GEMM and the shipped FFN
  Down body, which cannot be `#include`d from a drop-in TU).
  **B5 residual stride subtlety:** the residual `ctx.in(1)` is indexed with stride
  `ctx.N` (output width = residual's row width), **NOT** `ctx.in_stride` (which is `K`,
  the inner dim of `in(0)=h`). This is the first 2-input body in the port, so it is the
  first place the two strides diverge. Verified by a numpy tiling simulation: correct
  stride → `max_abs 2.4e-7` vs golden (PASS); wrong stride (K) → `max_abs 5.1` (would
  FAIL, and is a *distinct* failure from the overwrite-bug the runner diagnoses, so it
  would be silent). B5 epilogue ASSIGNS `out = acc + in(1)` (never `+=`, per contract §5);
  the runner's `sink_initial` preseed of `d_out` is a no-op under an assigning body.
  **Goldens:** regenerated the stale `dense_gemm.tapidgold` (committed size 169693 vs
  fresh 169137 — it was unreadable) and `down_accum.tapidgold`; both parse and the embedded
  `expected` matches torch's `x@w_kmajor` (B3, 0e+0) and `residual + h@wd_kmajor` (B5, 0e+0).
  **B3/B5 are dev-done-untested** — no nvcc/GPU locally; GPU verification deferred to the
  server (`./scripts/kdev.sh dense_gemm` / `./scripts/kdev.sh down_accum`). Also noted:
  `rmsnorm_workerop.cu` (B1) references `qwen27b::RmsNorm` in its `REGISTER_WORKER_OP` 4th
  arg, but the contract header defines it as `qwen27b::desc::RmsNorm` — B1's TU will not
  compile as-is (separate B1 fix needed before its GPU run).
- **2026-08-07 (3rd)** — synced **PR #77** (upstream `f5f1d5fd`) into the fork: kdev.sh
  all-zeros-bug fix (dynamic smem > sm_80 49152B limit → launch fail → memset-zero
  output → false FAIL; now `kDefaultSmemBytes = EXPERT_FFN_MAX_SMEM_BYTES` + preflight +
  witness `blocks_ran`), **issue #68 FIXED** (`348e688` — JobIssuer stamps the SOP source
  as `in[1]` for bodies declaring `n_inputs=2`, unblocking B5's golden path), `sdev.sh` +
  `sop_gate_test.cu` (SOP acceptance runner), and the goldens drop-in mechanism
  (`resolve_cases` + `cases_dev/`). Fork now carries B1's `kKernels` rmsnorm row (restored)
  and the qwen36 client Makefile block; 46/46 python + 6/6 ABI contracts verified locally.
- **2026-08-07 (2nd)** — merged the **DenseWeight v1 vertical slice** (local main-branch
  work) into this fork branch. New in-tree: `WeightRef` → direct-indexed
  `DenseWeightSlotIndex` slot table → `BuildDenseWeightPlan` (256B-aligned, F32
  shape/nbytes/duplicate checks, slot-conflict detection) → HBM arena upload on a
  dedicated stream → per-Job weight-pointer stamping (`j.wt[0] = pool.base + offset`).
  `StageDirective` byte 4 stays **`dtype_code`** (PR #75); the dense weight role rides
  in `KernelParams::norm.reserved0` (NormLike path). `NormLike` dimension rule ported
  onto PR #75's void*/DType `TileCtx`. New: `clients/qwen36/*`, `include/tapid/weights.cuh`,
  `python/tapid/qwen36.py`, qwen36 client/gpu tests, phase5b python. PR #75 content
  (multi-dtype, BF16 FFN, L1 config, gateup golden wiring) fully preserved. **B2 is
  now dev-done-untested** (CPU registration/plan gate passed; GPU path unverified).
- **2026-08-07** — synced **PR #75** (multi-dtype: runtime `DType` tag replaces the FP32
  assumption in `TileCtx`) into the fork. `TileCtx` operands are now `void*` + dtype tags
  + guarded FP32 accessors (`in()/weight()/out()` return `float*` only when dtype==F32,
  else `nullptr`). The runner's `TileCtx{}` zero-inits to F32, so the B1 rmsnorm body
  (which uses those accessors) works unchanged under the new ABI. PR #75 **also landed**:
  the L1 config change, `#70` (`<cstdio>`), WorkerOP table cap 32→128, Makefile header-dep
  tracking, per-flag-set shared objects (build 142s→76s), and the BF16 expert FFN
  (`F32/F32`, `FP32-act/BF16-wt`, all-BF16). Critically, PR #75 **already wired the
  `gateup_swiglu` golden** to the shipped `GateUpSwiGLUBody` — so **B4 is essentially
  free** (just run `./scripts/kdev.sh gateup_swiglu`).

## 1. Goal

> One **linear-attention (Gated DeltaNet) layer** of Qwen3.6-27B runs
> end-to-end on one GPU and matches a PyTorch golden. Qwen3.6-27B is **dense**
> (`model_type: qwen3_5`, NOT moe): no router, no experts.

Done = all four: every kernel passes its `.tapidgold` unit test (atol=rtol=1e-4);
the layer runs as a registered SOP through `load_model`/`feed`/`gather`; layer
output matches the PyTorch golden for the same input; every number is
reproducible by a command someone else can re-run.

**Out of week 1:** full attention, LM head, embedding, 64-layer repeater,
multi-GPU, BF16, decode/KV cache, vLLM integration.

## 2. Model facts (frozen)

| Property | Value | Source |
| --- | --- | --- |
| Layers | 64 = `(3 linear + 1 full) × 16` | config |
| Hidden | 5120 | `qwen27b_contract.cuh` |
| MLP intermediate | 17408 (dense) | `qwen27b_contract.cuh` |
| Linear attn | 16 key × 128, 48 value × 128, conv w=4 | contract |
| Fused `in_proj_qkv` | 10240 (2048+2048+6144) | contract |
| Scan dtype | **fp32 mandatory** | `mamba_ssm_dtype: float32` |
| Week-1 weights | FP32, one card | workpackage |

## 3. My scope (Intern B) and the residual convention

Qwen layer dataflow:
```
h = x + Mixer(RMSNorm(x))     # Track A owns the mixer; I own RMSNorm here
y = h + MLP(RMSNorm(h))       # I own the whole MLP branch
```

**Residual convention (contract §5):** the SOP source `x` is read via
`ctx.in(1)` at the LAST stage of a multi-stage SOP and ADDED — bodies do
`out[i] = computed + ctx.in(1)[i]`, they do NOT accumulate into `ctx.out()`.
**Issue #68 is FIXED** (upstream `348e688`, landed in PR #77: JobIssuer stamps
the SOP source as `in[1]` for bodies declaring `n_inputs=2`) — B5 is no longer
blocked on it. The golden harness row for `down_accum` binds `{"h", "residual"}`
and the golden carries the `residual` tensor.

## 4. Task table — Intern B + gating dependencies

Status legend: 🟥 not started · 🟧 dev-done untested · 🟩 done · ⏸️ waiting-on-prereq

| ID | Task | Status | Depends on | Done when |
| --- | --- | :---: | --- | --- |
| **B1** | `RmsNorm` body + golden diff vs PyTorch | 🟩 **GPU PASS 2026-08-10** | — (day 1, blocks A) | `rmsnorm.tapidgold` passes on GPU at atol=rtol=1e-4 — **A100 `max_abs=7.15e-7`, exit 0** (PR #83) |
| **B3** | `DenseGemm` — descriptor-driven runtime-dim GEMM | 🟧 | — (golden harness only) | `dense_gemm.tapidgold` passes (body in `tests/qwen27b_ops/dense_gemm_workerop.cu`; kKernels row uncommented; GPU run pending) |
| **B4** | dense SwiGLU — reuse `GateUpSwiGLUBody`; **PR #75 wired the golden** | 🟧 | — (golden harness only) | `gateup_swiglu.tapidgold` passes (golden already wired; just run `kdev.sh gateup_swiglu`) |
| **B5** | `DownAccum` — down_proj + residual (`ctx.in(1)` add, stride `ctx.N`) | 🟧 | — (golden harness only; #68 FIXED in PR #77) | `down_accum.tapidgold` passes, incl. overwrite-bug case (body in `tests/qwen27b_ops/down_accum_workerop.cu`; kKernels row uncommented; GPU run pending) |
| **B6** | `Mlp` branch SOP (norm + gate/up + down, one SOP) | ⏸️ | B3,B4,B5; **B2 validation rides here** | registers; `dump_config` lists it; hand to A for A8 |
| **B2** | **DenseWeight v1** — real tensor upload path (supersedes "hard-coded stub"): WeightRef → slot table → plan (256B-align/F32 checks) → HBM arena → Job stamp | 🟧 | **B6** (validation rides here; golden path independent) | `ctx.weight(0)` returns a real tensor on device (CPU reg/plan gate green; GPU upload unverified) |

Gating dependencies I do NOT own but must track:

| ID | Owner | Task | Status | Gates |
| --- | --- | --- | :---: | --- |
| **L0** | Lead | issue #68 — SOP source as `ctx.in(1)` at stage>0 (~3-line core PR) | 🟩 **landed (PR #77)** | B5, A5 |
| **L1** | Lead | `config.cuh`: `TOKEN_COL_CAP` 8192→17408, `N_ROWS_BUFFER` 8192→1024 | 🟩 **landed (PR #75)** | contract `static_assert`s now pass |
| **L2** | Lead | GDN scan golden from pinned Transformers | ⏸️ | A4 (not mine, but A8 integration needs A) |
| **#70** | Lead | `tapid/worker_op.cuh` missing `<cstdio>` (compile fix) | 🟩 **landed (PR #75)** | every kernel TU compiles |
| **PR75** | upstream | multi-dtype: `TileCtx` void* + DType tags + BF16 FFN + gateup golden | 🟩 **merged into fork** | unblocks B4; B1 body compatible (uses guarded accessors) |
| **A*** | Track A | GDN mixer kernels + layer-shape + integration (A1-A8) | ⏸️ | A8 needs B6 |

## 5. Overall progress

```
Intern B (mine):   B1 ▓▓▓▓▓▓▓▓▓░  ~72%  (B1 GPU-PASS on A100 2026-08-10; B3/B5 wired in PR #83 but GPU run deferred; B2/B6 pending)
                   Kernel-first strategy: B1/B3/B4/B5 golden PASS are INDEPENDENT of B2
                   (kernel TUs compile on upstream core only; verified 2026-08-07).
                   B2 GPU validation is deferred to ride with B6 (scheduler integration).
Gating (Lead/upstream):  L0/L1/#70/PR75  100% landed  (#68 FIXED in PR #77)
Week-1 goal:       1 layer E2E    ~15%  (needs B6 + A6-A8; all kernels now dev-done)
```

**My-track status after DenseWeight v1 merge + kernel-first strategy (2026-08-07):**
- **B1** (RmsNorm): body written + fork-synced; PyTorch golden cross-checked (max_abs 4.768e-7); **GPU run blocked** (no nvcc/GPU locally).
- **B2** (DenseWeight v1): vertical slice merged into fork — `WeightRef`→`DenseWeightSlotIndex`→`BuildDenseWeightPlan`→HBM arena→Job stamp; role rides `KernelParams::norm.reserved0` (byte 4 stays `dtype_code`). CPU registration/plan gate + python ABI tests green; **GPU upload/launch unverified — validation deferred to ride with B6 (scheduler integration)**. Kernel TUs (B1/B3/B4/B5) do NOT depend on it (verified against upstream core 2026-08-07).
- **B4** (GateUpSwiGLU): **PR #75 already wired the golden** to the shipped `GateUpSwiGLUBody` (now BF16-capable). Just run `./scripts/kdev.sh gateup_swiglu` on the node. Body exists, golden exists — dev-done-untested.
- **B3** (DenseGemm): **body written** (`tests/qwen27b_ops/dense_gemm_workerop.cu`) — 128×128/8×8/BK=16 shared-mem K-blocking GEMM, K-major weight, pure-assign epilogue. `kKernels` row uncommented. Boundary lint OK. Golden regenerated (was stale/unreadable). numpy tiling sim → `max_abs 4.5e-8` vs golden (PASS). **GPU run pending** (no nvcc locally).
- **B5** (DownAccum): **body written** (`tests/qwen27b_ops/down_accum_workerop.cu`) — same GEMM + residual-add epilogue reading `ctx.in(1)` with stride `ctx.N` (NOT `ctx.in_stride=K` — the first 2-input body, so the first place the strides diverge; wrong stride → silent `max_abs 5.1` failure distinct from the overwrite-bug). `kKernels` row uncommented. Boundary lint OK. Golden current. numpy tiling sim → `max_abs 2.4e-7` vs golden (PASS). **GPU run pending**.
- **B6**: blocked on B3/B4/B5; **B2 GPU validation rides here** (first scheduler-integrated path that exercises the upload stream / slot table / job stamp).

**PR strategy (revised 2026-08-10):** The original "kernel-first, no core-header
changes" plan assumed each kernel TU would compile against the upstream core alone.
The dependency-closure analysis for the rmsnorm golden-gate **disproved this**: the
`qwen27b-kernel-test` target links `NONE_LIB_OBJS` (every `src/*.cu` as one `-rdc=true`
relocatable group), so the kernel TUs + runner inherit the phase5 `TileCtx`/`DType`
ABI, which is **tightly coupled** to matching changes in 16 headers + 14 `src/*.cu`
+ the `Makefile` `LINK_SET` framework — these cannot be split off without breaking
compilation. **PR #83** (`Jianyu010/gpu_daemon#83`, `BESTTOOLBOX:rmsnorm-gpu-validation`
→ `main`, 61 files, +4419/-330) is therefore the self-contained phase5 ABI slice
needed to build+run the rmsnorm (+ `dense_gemm`/`down_accum`/`example_scale`) golden
gate: it carries the void*/DType `TileCtx` + `DenseWeightTable` + `config` cap raise
+ `LINK_SET` Makefile + 4 kernel TUs + runner + 12 goldens + golden-gen python.
Excluded from PR #83 (deferred): qwen36 client + tests, phase5b model-format test,
qwen36 python, docs, `Dockerfile`, and the other phase5 Makefile targets.

Caveat — honest boundary:
- **B1 is GPU-verified** on A100 (2026-08-10, `max_abs=7.15e-7`, exit 0).
- B3/B4/B5 GPU golden PASS are **not** verified on this machine (no nvcc, no GPU).
  They are wired into PR #83 but their GPU run is **deferred** — PR #83 carries
  them as dev-done-untested. B3/B5 are numpy-simulated PASS (see below).
- What IS verified locally for B3/B5 (2026-08-10): goldens regenerate + parse;
  embedded `expected` matches torch reference (`x@w_kmajor` B3, `residual+h@wd_kmajor`
  B5, both max_abs 0); a numpy tiling simulation of the exact kernel logic (128×128
  blocks, 8×8/thread, BK=16, K-major W, row/col guards, residual stride N) produces
  `max_abs 4.5e-8` (B3) / `2.4e-7` (B5) vs the golden — both PASS at atol=1e-4; the
  wrong-residual-stride variant produces `max_abs 5.1` (would FAIL, silently).
  Boundary lint passes (TUs are public-header-only).
- **B1 caveat (found 2026-08-10):** `rmsnorm_workerop.cu`'s `REGISTER_WORKER_OP` 4th
  arg references `qwen27b::RmsNorm`, but the contract header defines the descriptor as
  `qwen27b::desc::RmsNorm`. B1's TU will not compile until fixed (same one-line change
  pattern B3/B5 use). Separate B1 fix needed before its GPU run.
- What IS verified locally for B1: PyTorch golden generation works; `ref_rms_norm` ==
  `torch.nn.functional.rms_norm` (max_abs 0) and == main CPU oracle (max_abs 4.768e-7).
- PR #75's changes (including the L1 config, WorkerOP table cap, BF16 FFN) are
  reported GPU-verified green on an A100 by the upstream PR, but I have not
  reproduced that here.

## 6. Dependency graph (mermaid) with status

```mermaid
flowchart LR
    classDef done fill:#b6e3b6,stroke:#2e7d32,color:#1b5e20
    classDef dev fill:#ffd6a5,stroke:#e65100,color:#bf360c
    classDef wait fill:#cfd8dc,stroke:#546e7a,color:#37474f
    classDef todo fill:#ffcdd2,stroke:#c62828,color:#b71c1c
    classDef lead fill:#fff59d,stroke:#f9a825,color:#e65100

    L0["L0 issue #68<br/>ctx.in(1) at stage>0<br/>DONE (PR#77)"]:::done
    L1["L1 config.cuh<br/>TOKEN_COL_CAP→17408 etc<br/>DONE (PR#75)"]:::done
    I70["#70 worker_op.cuh<br/>+&lt;cstdio&gt;<br/>DONE (PR#75)"]:::done
    PR75["PR#75 multi-dtype<br/>void* TileCtx + BF16 FFN<br/>+ gateup golden DONE"]:::done

    B1["B1 RmsNorm<br/>GPU PASS A100 2026-08-10<br/>max_abs=7.15e-7 (PR#83)"]:::done
    B2["B2 DenseWeight v1<br/>slot table + HBM arena<br/>merged, GPU-unverified"]:::dev
    B3["B3 DenseGemm<br/>body+golden, GPU-pending"]:::dev
    B4["B4 GateUpSwiGLU<br/>golden wired by PR#75<br/>run kdev.sh"]:::dev
    B5["B5 DownAccum<br/>body+golden, GPU-pending"]:::dev
    B6["B6 Mlp SOP<br/>norm+gate/up+down"]:::wait

    A8["A8 layer integration<br/>feed→run→gather<br/>(Track A)"]:::wait
    GOAL["Week-1 goal<br/>1 layer matches PyTorch"]:::todo

    L1 -.compiles.-> B1
    I70 -.compiles.-> B1
    PR75 -.unblocks.-> B4

    B1 --> B6
    L0 ==> B5
    B3 --> B6
    B4 --> B6
    B5 --> B6
    B6 -.validates.-> B2
    B6 --> A8
    A8 --> GOAL
```

Legend: solid arrow = hard data/compile dependency; dashed = compile-time gate (now satisfied);
`==>` = hard block (now satisfied — L0 landed in PR #77). **Revised 2026-08-10: B1 is GPU-PASS
(A100, max_abs=7.15e-7) and landed in PR #83. B3/B4/B5 golden paths are independent of B2 (kernel
TUs compile on the core only), but the golden-gate harness itself is NOT header-clean — PR #83
carries the phase5 void*/DType ABI slice (16 headers + 14 src + Makefile) because qwen27b-kernel-test
links NONE_LIB_OBJS under -rdc=true. B2's GPU validation is deferred to ride with B6.** Green = done;
orange = dev-done-untested; grey = waiting-on-prereq; red = not started.

## 7. Honest local execution boundary (this machine)

| Gate | Result here | Why |
| --- | --- | --- |
| PyTorch golden **generation** for `rmsnorm` | ✅ can run (torch 2.12 cpu) | pure python |
| C++ kernel `.tapidgold` **run on GPU** | ✅ **B1 PASS on A100** (2026-08-10, `max_abs=7.15e-7`) | jumpbox run on server `10.90.67.82` / container `g50056859` |
| `git push` to fork | ✅ works now (was intermittently blocked) | github.com:443 reachable from this sandbox |
| `gh api` to fork (BESTTOOLBOX) | ✅ works | different endpoint |

So: B1 RMSNorm is GPU-verified PASS on A100 (via jumpbox). B3/B5 are
numpy-simulated PASS and wired into PR #83 but their GPU run is still
deferred to the server (`./scripts/kdev.sh dense_gemm` / `down_accum`).

## 8. Reproduction commands (for whoever re-runs)

On a node with nvcc 12.3+ and a GPU (after Lead's L1 + #70 land):
```bash
git checkout vllm_qwen3-6-27B_dev
python scripts/gen_golden.py --out golden          # tiny tier
./scripts/kdev.sh example_scale                    # sanity: toolchain green
./scripts/kdev.sh rmsnorm                          # B1
```

Expected (per upstream HOWTO §9): `[PASS] rmsnorm [golden] max_abs~4.8e-7`.

> **Kernel-first PR note:** these commands run the **golden harness**
> (`tests/qwen27b_kernel_test.cu` + `scripts/kdev.sh`), which bypasses the
> scheduler and the DenseWeight path entirely — inputs/weights come straight
> from the `.tapidgold` files. B2's GPU path (upload stream / slot table / job
> stamp) is exercised only from B6 onward (scheduler integration).

## 9. Pointer to detailed RMSNorm write-up

See [`RMSNorm_README.md`](RMSNorm_README.md) for what B1 actually is, the
math, the descriptor, the golden comparison, and the current verification state.
