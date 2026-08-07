# Task Tracker — Qwen3.6-27B Week 1 (dense, one linear-attention layer)

> **Owner:** Intern B (RMSNorm + dense MLP) — this tracker is my own view.
> **Upstream contract:** [`WORKPACKAGE_week1_qwen27b.md`](WORKPACKAGE_week1_qwen27b.md) is the
> authority for who-does-what; this file tracks *my* progress against it and the
> Lead/Track-A dependencies that gate me.
> **Branch:** `vllm_qwen3-6-27B_dev` @ `df2d82e` (synced to fork `BESTTOOLBOX/gpu_daemon`)
> **Window:** 2026-08-06 → 2026-08-12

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
This is **blocked on issue #68** (core: expose SOP source as `in[1]` at
stage > 0). Until #68 lands, `DownAccum` (B5) cannot work — do not build a
workaround.

## 4. Task table — Intern B + gating dependencies

Status legend: 🟥 not started · 🟧 dev-done untested · 🟩 done · ⏸️ waiting-on-prereq

| ID | Task | Status | Depends on | Done when |
| --- | --- | :---: | --- | --- |
| **B1** | `RmsNorm` body + golden diff vs PyTorch | 🟧 | — (day 1, blocks A) | `rmsnorm.tapidgold` passes on GPU at atol=rtol=1e-4 |
| **B2** | Hard-coded FP32 weight stub (test-only, ~100 lines) | 🟥 | — | `ctx.weight(0)` returns a real tensor on device |
| **B3** | `DenseGemm` — descriptor-driven, generalize `expert_ffn.cu` | 🟥 | B2 | `dense_gemm.tapidgold` passes |
| **B4** | dense SwiGLU — reuse existing `GateUpSwiGLUBody` (id 8) | 🟥 | B2 | `gateup_swiglu.tapidgold` passes |
| **B5** | `DownAccum` — down_proj + residual (`ctx.in(1)` add) | ⏸️ | B2, **issue #68 (Lead L0)** | `down_accum.tapidgold` passes, incl. overwrite-bug case |
| **B6** | `Mlp` branch SOP (norm + gate/up + down, one SOP) | ⏸️ | B3,B4,B5 | registers; `dump_config` lists it; hand to A for A8 |

Gating dependencies I do NOT own but must track:

| ID | Owner | Task | Status | Gates |
| --- | --- | --- | :---: | --- |
| **L0** | Lead | issue #68 — SOP source as `ctx.in(1)` at stage>0 (~3-line core PR) | ⏸️ | B5, A5 |
| **L1** | Lead | `config.cuh`: `TOKEN_COL_CAP` 8192→17408, `N_ROWS_BUFFER` 8192→1024, `MAX_PROGRAM_SECTIONS` 3→68 | ⏸️ | contract `static_assert`s (hence B1-B6 compile) |
| **L2** | Lead | GDN scan golden from pinned Transformers | ⏸️ | A4 (not mine, but A8 integration needs A) |
| **#70** | Lead | `tapid/worker_op.cuh` missing `<cstdio>` (compile fix) | ⏸️ | every kernel TU compiling |
| **A*** | Track A | GDN mixer kernels + layer-shape + integration (A1-A8) | ⏸️ | A8 needs B6 |

## 5. Overall progress

```
Intern B (mine):   B1 ▓▓▓▓▓░░░░░  50%  (B1 dev-done-untested; B2-B6 pending/blocked)
Gating (Lead/A):   L0/L1/#70      0%   (none landed yet)
Week-1 goal:       1 layer E2E    0%   (needs B1-B6 + A6-A8 + L0/L1)
```

**My-track estimate: ~20% of my week-1 scope is demonstrably done (B1 body +
PyTorch golden verified numerically); ~80% is blocked on Lead's L1/#70 (so my
code can compile) and L0 (so B5 works) and on Track-A integration.**

Caveat — honest boundary:
- B1's GPU golden PASS is **not** verified on this machine (no nvcc, no GPU).
- What IS verified: the PyTorch reference (`ref_rms_norm`) matches the
  hand-written F32 warp RMSNorm body to ~5e-7 in CPU/oracle cross-checks done
  in the earlier RMSNorm slice (main branch `clients/qwen36/`).
- The C++ `.tapidgold` runner (`tests/qwen27b_kernel_test.cu`) is reported
  compile-verified by the upstream README (nvcc 12.3 in Docker), but I have not
  reproduced that here.

## 6. Dependency graph (mermaid) with status

```mermaid
flowchart LR
    classDef done fill:#b6e3b6,stroke:#2e7d32,color:#1b5e20
    classDef dev fill:#ffd6a5,stroke:#e65100,color:#bf360c
    classDef wait fill:#cfd8dc,stroke:#546e7a,color:#37474f
    classDef todo fill:#ffcdd2,stroke:#c62828,color:#b71c1c
    classDef lead fill:#fff59d,stroke:#f9a825,color:#e65100

    L0["L0 issue #68<br/>ctx.in(1) at stage>0<br/>(Lead)"]:::lead
    L1["L1 config.cuh<br/>TOKEN_COL_CAP→17408 etc<br/>(Lead)"]:::lead
    I70["#70 worker_op.cuh<br/>+&lt;cstdio&gt;<br/>(Lead)"]:::lead

    B1["B1 RmsNorm<br/>body + golden diff"]:::dev
    B2["B2 weight stub<br/>~100 lines test-only"]:::todo
    B3["B3 DenseGemm<br/>descriptor-driven"]:::todo
    B4["B4 GateUpSwiGLU<br/>reuse expert_ffn body"]:::todo
    B5["B5 DownAccum<br/>down + residual"]:::wait
    B6["B6 Mlp SOP<br/>norm+gate/up+down"]:::wait

    A8["A8 layer integration<br/>feed→run→gather<br/>(Track A)"]:::wait
    GOAL["Week-1 goal<br/>1 layer matches PyTorch"]:::todo

    L1 -.compiles.-> B1
    L1 -.compiles.-> B2
    L1 -.compiles.-> B3
    L1 -.compiles.-> B4
    L1 -.compiles.-> B5
    L1 -.compiles.-> B6
    I70 -.compiles.-> B1

    B1 --> B6
    B2 --> B3
    B2 --> B4
    L0 ==> B5
    B3 --> B6
    B4 --> B6
    B5 --> B6
    B6 --> A8
    A8 --> GOAL
```

Legend: solid arrow = hard data/compile dependency; dashed = compile-time gate;
`==>` = hard block (B5 cannot work without L0).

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

## 9. Pointer to detailed RMSNorm write-up

See [`RMSNorm_README.md`](RMSNorm_README.md) for what B1 actually is, the
math, the descriptor, the golden comparison, and the current verification state.
