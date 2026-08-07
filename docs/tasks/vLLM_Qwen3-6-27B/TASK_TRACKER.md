# Task Tracker — Qwen3.6-27B Week 1 (dense, one linear-attention layer)

> **Owner:** Intern B (RMSNorm + dense MLP) — this tracker is my own view.
> **Upstream contract:** [`WORKPACKAGE_week1_qwen27b.md`](WORKPACKAGE_week1_qwen27b.md) is the
> authority for who-does-what; this file tracks *my* progress against it and the
> Lead/Track-A dependencies that gate me.
> **Branch:** fork `BESTTOOLBOX/gpu_daemon` `vllm_qwen3-6-27B_dev` @ `12ea44b`
> (synced from upstream `ccdcfe7` = PR #75 multi-dtype merged + fork's B1 rmsnorm work preserved)
> **Window:** 2026-08-06 → 2026-08-12

## 0. Change log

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
| **B1** | `RmsNorm` body + golden diff vs PyTorch | 🟧 | — (day 1, blocks A) | `rmsnorm.tapidgold` passes on GPU at atol=rtol=1e-4 |
| **B3** | `DenseGemm` — descriptor-driven, generalize `expert_ffn.cu` | 🟥 | **golden path: — (independent of B2)**; real-model path: B2 | `dense_gemm.tapidgold` passes |
| **B4** | dense SwiGLU — reuse `GateUpSwiGLUBody`; **PR #75 wired the golden** | 🟧 | **golden path: — (independent of B2)**; real-model path: B2 | `gateup_swiglu.tapidgold` passes (golden already wired; just run `kdev.sh gateup_swiglu`) |
| **B5** | `DownAccum` — down_proj + residual (`ctx.in(1)` add) | 🟥 | **golden path: — (#68 FIXED in PR #77)**; real-model path: B2 | `down_accum.tapidgold` passes, incl. overwrite-bug case |
| **B6** | `Mlp` branch SOP (norm + gate/up + down, one SOP) | ⏸️ | B3,B4,B5; **B2 validation rides here** | registers; `dump_config` lists it; hand to A for A8 |
| **B2** | **DenseWeight v1** — real tensor upload path (supersedes "hard-coded stub"): WeightRef → slot table → plan (256B-align/F32 checks) → HBM arena → Job stamp | 🟧 | **B6** (golden path: independent; real-model path: B2) | `ctx.weight(0)` returns a real tensor on device (CPU reg/plan gate green; GPU upload unverified) |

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
Intern B (mine):   B1 ▓▓▓▓▓▓░░░░  ~45%  (B1/B2/B4 dev-done-untested; B3/B6 pending; B5 unblocked)
                   Kernel-first strategy: B1/B3/B4/B5 golden PASS are INDEPENDENT of B2
                   (kernel TUs compile on upstream core only; verified 2026-08-07).
                   B2 GPU validation is deferred to ride with B6 (scheduler integration).
Gating (Lead/upstream):  L0/L1/#70/PR75  100% landed  (#68 FIXED in PR #77)
Week-1 goal:       1 layer E2E    ~10%  (needs B2/B3/B5/B6 + A6-A8)
```

**My-track status after DenseWeight v1 merge + kernel-first strategy (2026-08-07):**
- **B1** (RmsNorm): body written + fork-synced; PyTorch golden cross-checked (max_abs 4.768e-7); **GPU run blocked** (no nvcc/GPU locally).
- **B2** (DenseWeight v1): vertical slice merged into fork — `WeightRef`→`DenseWeightSlotIndex`→`BuildDenseWeightPlan`→HBM arena→Job stamp; role rides `KernelParams::norm.reserved0` (byte 4 stays `dtype_code`). CPU registration/plan gate + python ABI tests green; **GPU upload/launch unverified — validation deferred to ride with B6 (scheduler integration)**. Kernel TUs (B1/B3/B4/B5) do NOT depend on it (verified against upstream core 2026-08-07).
- **B4** (GateUpSwiGLU): **PR #75 already wired the golden** to the shipped `GateUpSwiGLUBody` (now BF16-capable). Just run `./scripts/kdev.sh gateup_swiglu` on the node. Body exists, golden exists — dev-done-untested.
- **B3**: not started. `DenseGemm` may be partly covered by reusing the expert FFN's descriptor-driven GEMM, but the op id (65) golden is still unwired. Golden path independent of B2.
- **B5**: golden path no longer blocked — issue #68 is FIXED (upstream `348e688`, in PR #77; JobIssuer stamps the SOP source as `in[1]` for bodies declaring `n_inputs=2`). Real-model path still on B2.
- **B6**: blocked on B3/B4/B5; **B2 GPU validation rides here** (first scheduler-integrated path that exercises the upload stream / slot table / job stamp).

**PR strategy (kernel-first):** I will PR the kernels (B1 → B3 → B4 → B5) to `Jianyu010/gpu_daemon` **without any core-header changes** — each kernel TU compiles on the upstream core only (`tapid/worker_op.cuh` + `models/qwen27b_contract.cuh`, both present upstream). The core DenseWeight modifications stay on my fork and are PRed **separately, only after all kernels land** — keeping the kernel PRs clean of ABI/dependency churn for reviewers (Lead / Track A). The golden harness `tests/qwen27b_kernel_test.cu` + `scripts/kdev.sh` + golden files ride with the kernel PRs (they are fork-new, upstream does not have them, and they depend only on the public SDK surface).

Caveat — honest boundary:
- B1/B4 GPU golden PASS are **not** verified on this machine (no nvcc, no GPU).
- What IS verified locally: PyTorch golden generation works; `ref_rms_norm` ==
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

    B1["B1 RmsNorm<br/>body+golden, GPU-blocked"]:::dev
    B2["B2 DenseWeight v1<br/>slot table + HBM arena<br/>merged, GPU-unverified"]:::dev
    B3["B3 DenseGemm<br/>descriptor-driven"]:::todo
    B4["B4 GateUpSwiGLU<br/>golden wired by PR#75<br/>run kdev.sh"]:::dev
    B5["B5 DownAccum<br/>down+residual"]:::wait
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
`==>` = hard block (now satisfied — L0 landed in PR #77). **Kernel-first strategy (2026-08-07): B3/B4/B5
golden paths are independent of B2 — kernel TUs compile on upstream core only. B2's GPU
validation is deferred to ride with B6 (first scheduler-integrated path).** Green = done; orange = dev-done-untested; grey = waiting-on-prereq; red = not started.

## 7. Honest local execution boundary (this machine)

| Gate | Result here | Why |
| --- | --- | --- |
| PyTorch golden **generation** for `rmsnorm` | ✅ can run (torch 2.12 cpu) | pure python |
| C++ kernel `.tapidgold` **run on GPU** | ⛔ BLOCKED | no nvcc, no GPU |
| `git push` to fork | ⛔ BLOCKED | github.com:443 unreachable from this sandbox; use `gh api` |
| `gh api` to fork (BESTTOOLBOX) | ✅ works | different endpoint |

So: I can generate and inspect the PyTorch golden, and I can write the C++
body, but the authoritative "RMSNorm passes its golden on GPU" check must run
on the L20X node via `./scripts/kdev.sh rmsnorm`. I will not write GPU PASS
without GPU evidence.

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
