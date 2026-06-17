# TAPID MoE layer — design plan (prefill-first)

**Branch:** `ffn_real_test`. **Goal:** a complete, TAPID-native MoE transformer-block layer that
takes the post-attention residual stream `h1` and produces `out = h1 + MoE(RMSNorm(h1))` — the
tensor that feeds the **next** layer's attention. Covers routing, communication, expert MLP,
shared expert, combine, and residual. **Plan only — no code yet.**

> **Model note (2026-06-16): DeepSeek-V2-Lite is dropped as a target** (too old) — see
> [vllm_comparison_plan.md](../../milestone/2026-07-31-eplb-comparison-evidence-pack/vllm_comparison_plan.md).
> Active targets: **Qwen3.6-35B-A3B** (debug) / **Qwen3.5-122B-A10B** (main). The DeepSeek dims below
> and any DeepSeek loader/golden references are **scaffolding / reference only**; the TAPID core is
> dim-agnostic (dims flow via `ModelConfig`/`dim_rule`), so they do not bind the runtime. Re-parameterize
> the golden to the Qwen config at the 5b loader.

Original scaffolding dims (DeepSeek-V2-Lite, reference only): `d_model=2048`, `d_ffn=1408`,
`n_routed=64`, `top_k=6`, `n_shared=2`, MoE layers 1–26.

---

## 1. Readiness verdict — can the existing chain do the FFN?

**Question asked:** is the `JobIssuer → JobQueue → WaitList → ScoreBoardWatcher` dependency
machinery ready for the FFN layer (where tokens are independent, so it should be streamlined)?

**Verdict: the chain is ready for the *easy half* and structurally blocked on the *MoE half*.**

### What already works (Phase 3, verified in code)
A **linear chain of single-input, tile-independent stages** is fully implemented:
- `JobIssuer` emits all stages' tiles up front; stage 0 → worker `jq`, stage ≥1 → the
  scoreboard `waiting_list` (`scheduler_daemons.cu:383–420`).
- `ScoreBoardWatcher::PromoteReadyWaitingJobs` releases a parked stage-N tile the moment its
  dependency is met (`IsWaitingJobReady`, deps `TileLocal/RowStripe/CrossStripe/FullBarrier`,
  `:550–616`); workers drain the `PromotionQueue` with priority (`workers.cu:131`).
- Inter-stage data flows through `d_config.ibuf[]` (ring of `MAX_BARRIER_FREE_DEPTH+1 = 3`).

Because FFN tokens are independent, the per-tile, tile-independent model is a **perfect fit** for
the *compute* — this is exactly the regime the scheduler was built for. So the skeleton is good.

### What blocks a real MoE FFN on the current chain
| # | Blocker | Evidence | Why FFN needs it |
|---|---------|----------|------------------|
| B1 | **One `input` per Job; deps are strictly `prev_stage = stage_idx-1`** | `Job` has single `input`/`output` (`buffer_types.cuh:239-241`); `IsWaitingJobReady` hardcodes `stage_idx-1` (`:556`) | SwiGLU needs **two** producers (gate ⊙ up); residual add needs sublayer-out + `h1` |
| B2 | **One weight per expert** | `FindExpertById(expert)` returns a single matrix (`workers.cu:90-112`); `Job.expert` is constant across stages (`scheduler_daemons.cu:399`) | An expert FFN has **three** matrices (gate/up/down), selected per stage |
| B3 | **No fan-out** | stage input is implicitly `ibuf[prev]` (`:408`) | gate and up both read the *same* layer input, not each other |
| B4 | **Hardcoded square dims** | `Gemm` `K=N=EXPERT_DIM` (`gemm.cu:23-24`); `to->token_col_n=EXPERT_DIM_1` (`:201`); scoreboard `stage_col_finished[...][EXPERT_DIM_1/COL]` (`:276`) | FFN stages are non-square and stage-varying (2048→1408→2048) |
| B5 | **No layer orchestration** | one submit = one expert's token matrix, `ti->expert=expert_hint` (`io_interface.cu:139`); no gate/top-k/combine/shared/residual anywhere | a MoE layer = route → dispatch → FFN(+shared) → combine → residual |

**Conclusion:** trying to express the *expert FFN itself* as a 4-stage pipeline chain forces us to
build B1+B2+B3+B4 into the scheduler (multi-input deps, per-stage weight identity, fan-out,
runtime dims) — a large, invasive change to the proven core. There is a more TAPID-native path
(§3) that sidesteps B1–B3 entirely and keeps "one Job = one independent tile."

---

## 2. Target dataflow of a TAPID MoE layer

```
h1 [T, d_model]                                  (post-attention residual stream; input)
  │
  ├─(residual save: keep h1)
  ▼
RMSNorm(h1) = x [T, d_model]
  │
  ▼
Router: logits = x · W_router [d_model, n_routed]; DeepSeek sigmoid + group-limited top-k + bias
  → per token: expert_ids[top_k], gate_weights[top_k]            ← SCHEDULING (not an MLP kernel)
  │
  ▼
Dispatch / grouping: build per-expert token-row lists + offsets  ← SCHEDULING FUNCTION #1
  (counting sort by expert; cross-device send for non-local experts = communication)
  │
  ├──────────────► Routed expert FFN, per expert e over its n_tok_e rows:
  │                   Ye = (SiLU(Xe·Wg) ⊙ (Xe·Wu)) · Wd          ← fused ExpertFFN worker (MLP)
  │
  └──────────────► Shared expert FFN over ALL T rows (no routing): Ys = FFN_shared(x)
  │
  ▼
Combine: out_row = h1_row + Σ_{k} gate_w · Ye[token,k] + Ys      ← SCHEDULING FUNCTION #2
  (weighted scatter-add over top_k + shared + residual; cross-device return = communication)
  │
  ▼
out [T, d_model]  → next layer's attention
```

The two **scheduling functions** the ask calls for — distinct from the MLP kernels — are
**Dispatch** (build the per-expert permutation/groups) and **Combine** (weighted scatter-add back
to token rows). Routing (the gate) is a thin GEMM+top-k; the expert/shared MLP is the fused FFN.

---

## 3. Recommended TAPID-native design

### 3.1 Expert MLP = one **fused `FuncType::ExpertFFN` worker** (not a 4-stage chain)

A single worker kernel computes the whole expert FFN for one **tile of rows** of one expert:
given a `[tile_rows, d_model]` input tile and the expert's `{Wg, Wu, Wd}`, it computes
`Y_tile = (SiLU(tile·Wg) ⊙ (tile·Wu)) · Wd` internally, tiling over `d_ffn` so the
`[tile_rows, d_ffn]` intermediate never materializes in HBM.

Why this is the right call:
- **Keeps "one Job = one independent tile."** No B1 (multi-input dep), no B3 (fan-out) — the
  SwiGLU fan-in lives *inside* the kernel, invisible to the scheduler. This is the streamlined,
  token-independent property the ask highlights.
- **B2 shrinks to a weight-triple lookup.** Store each expert's three matrices contiguously
  (`Wg‖Wu‖Wd`) in the expert region; `FindExpertById` returns the base, kernel offsets by dims
  from `ModelConfig`. The existing help/migration path (`SwapExpertMap`, P2P copy) moves the
  whole triple as one blob — **no coordination-layer change**.
- **B4 handled once, in this kernel + `ModelConfig`** (runtime `d_model`/`d_ffn`), instead of
  threading non-square, stage-varying dims through the scoreboard col arrays.
- Matches the comparison plan: this same fused FFN is the measured kernel vs vLLM's fused MoE.

Cost: a bigger kernel (three GEMMs + activation, register/shared pressure) — but it is the same
work vLLM fuses, and it is independently unit-testable against a numpy reference.

### 3.2 Layer orchestration = a **layer scheduler over three scoreboard passes**

The MoE layer is sequenced as three passes, each a normal scoreboard batch (FullBarrier between
passes). This *reuses* the existing JobIssuer/ScoreBoard machinery at the layer granularity
instead of forcing the FFN internals into it:

1. **Norm+Route pass:** RMSNorm (`FuncType::RMSNorm`) + Router (`FuncType::Router`: gate GEMM +
   group top-k) → routing table {expert_ids, weights} + dispatch plan.
2. **Expert pass:** fused `ExpertFFN` over each expert's grouped rows + shared-expert FFN over all
   rows. Pure tile-independent jobs — the help/replication system operates here (the EPLB win).
3. **Combine pass:** `FuncType::Combine` weighted scatter-add + residual `h1` → `out`.

The chain's multi-stage dependency machinery *is* used — but only for the simple
**FullBarrier between passes** (Pass 2 waits for Pass 1's dispatch plan, etc.), which the current
`IsWaitingJobReady`/`FullBarrier` path already supports. We do **not** rely on it for multi-input
intra-FFN deps (those are inside the fused worker).

### 3.3 Dispatch (scheduling function #1)

Builds, from the router output, per-expert contiguous token groups so each `ExpertFFN` job sees a
dense `[n_tok_e, d_model]` matrix:
- Count tokens per expert (histogram over `expert_ids`), prefix-sum → per-expert offsets
  (`BatchContext.n_tokens_per_expert` already exists, `buffer_types.cuh:321`).
- Gather token rows into per-expert buffers (or pass a gather-index to the FFN worker —
  **open decision D3**).
- **Communication:** for an expert owned by another device, its group is sent there. Today this
  rides the host `DataFeeder` per-expert routing (`io_interface.cu:RouteToDevice`); the TAPID win
  is that the CoordSystem can **replicate a hot expert** to a second device and split its group
  (`router_map` flip in `SwapStateActivator`, `coordinate_daemons.cu:860`).

### 3.4 Combine (scheduling function #2)

Inverts the dispatch: for each original token row, sum its `top_k` expert outputs weighted by the
gate weights, add the shared-expert output, add the residual `h1`. Implemented as
`FuncType::Combine` reading the inverse permutation + weights. Cross-device expert outputs return
via the same per-expert buffer path (combine all-to-all). Atomics or per-token gather —
**open decision D4**.

### 3.5 Shared expert & residual

Shared expert = the fused `ExpertFFN` worker run over **all** rows with the shared weights (no
routing), accumulated in Combine. Residual = `h1` (saved before RMSNorm) added in Combine. Both
fall out of the design with no new primitive.

### 3.6 New pieces summary
| Piece | Kind | New? | Notes |
|-------|------|------|-------|
| `ModelConfig` (d_model,d_ffn,n_experts,top_k) | struct | new (scoped 5.0-A) | runtime dims for non-square FFN |
| Expert weight triple `Wg‖Wu‖Wd` layout + loader | host | new (scoped 5.0-D/5.2-B) | safetensors → expert region; migration moves the blob |
| `FuncType::RMSNorm` | kernel | new (5.1-A) | pre-MoE norm |
| `FuncType::Router` (gate GEMM + group top-k) | kernel | new | produces routing table |
| Dispatch planner (histogram + prefix-sum + gather) | scheduling | new | scheduling function #1 |
| `FuncType::ExpertFFN` (fused SwiGLU FFN per tile) | kernel | new | the MLP; replaces `MatrixSum` placeholder |
| `FuncType::Combine` (weighted scatter-add + residual) | kernel + scheduling | new | scheduling function #2 |
| Layer scheduler (3-pass sequencing) | host/device | new | reuses scoreboard FullBarrier |
| Multi-device dispatch/combine + replication | comms | mostly exists | DataFeeder + CoordSystem |

---

## 4. Staged build order (each step testable; prefill, single-device first)

1. **`ExpertFFN` fused kernel + numpy reference test** — the one unavoidable kernel; correctness
   provable on-node without the daemon. *(start here)*
2. **`ModelConfig` + expert weight-triple layout + real DeepSeek expert loader** — real weights
   resident, non-square dims.
3. **Single-device MoE layer, routings from captured traces** — RMSNorm + Router + Dispatch +
   ExpertFFN + shared + Combine + residual, one device, no help. Validate `out` vs a PyTorch
   reference layer (golden test).
4. **Multi-device EP** — distribute experts across devices via `router_map`; dispatch/combine over
   the host path; measure prefill MoE time.
5. **Dynamic replication (the EPLB win)** — enable CoordSystem hot-expert replication in Pass 2;
   measure vs vLLM async EPLB on the non-stationary schedule (ties into `DIRECT_COMPARISON_PLAN`).
6. *(later)* on-device gate end-to-end (drop trace dependency); attention/KV for full-model.

---

## 4b. Confirmed decisions (2026-06-16)

- **D1 Router:** trace-first; on-device gate kernel added later.
- **D2 FFN granularity:** fused — SwiGLU fused into one kernel (not a 4-stage pipeline).
- **D2′ Integration:** **2-stage fused chain** — `GateUpSwiGLU` (X→H) then `Down` (H→Y), wired
  as two scoreboard stages with a `RowStripe` dep (stage-1 down-tile needs the full H row from
  stage-0). The down projection sums over all of `d_ffn`, so a single all-in-one kernel would
  force H-recompute (~10× slow) or large H scratch; the 2-stage split is the natural-perf form and
  the existing chain already supports the `RowStripe` dependency + `ibuf` intermediate.
- **D3 Dispatch:** gather tokens into per-expert dense `[n_tok_e, d_model]` buffers.
- **D5 dtype:** F32 prototype first (run vLLM in F32 to match); BF16 native as a follow-up.

Integration work this implies (B2/B4): per-stage weight selection (`Wg‖Wu` for stage 0, `Wd` for
stage 1) and runtime `k_dim`/`n_dim` + per-stage `tile_cols` in the scoreboard.

## 5. Open decisions (resolve before coding)

- **D1 — Router location:** on-device `Router` kernel now, or consume captured trace routings
  first and add the gate later? (Trace-first unblocks the FFN + comparison fastest.)
- **D2 — FFN granularity:** fused `ExpertFFN` worker (recommended, §3.1) vs 4-stage pipeline
  (needs B1–B3 scheduler work). Confirm fused.
- **D3 — Dispatch materialization:** gather rows into per-expert dense buffers (simple tiling,
  extra HBM traffic) vs pass a gather-index to the FFN worker (no copy, trickier tiling).
- **D4 — Combine:** atomic scatter-add vs per-token gather over the inverse permutation.
- **D5 — dtype:** F32 prototype (matches existing kernels; run vLLM F32 too) vs native BF16
  (closer to production, more kernel work). Affects the ExpertFFN kernel from step 1.
- **D6 — shared-expert placement:** replicated on every device vs owned + broadcast.
```
</content>
