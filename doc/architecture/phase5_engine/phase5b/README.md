# Phase 5b — Attention layer (placeholder)

**Entry sequencing:** [ENTRY_CHECKLIST.md](ENTRY_CHECKLIST.md) — real-model-first execution order
(5b.0 weights → 5b.1 attention → 5b.2 cross-device facade → 5b.3 MoE → 5b.4 fence stress → 5b.5 block/stack)
plus the three Step-6.5 carry-forwards front-loaded.

Scope: RMSNorm, RoPE, attention, KV (prefill), built as SOPs + WorkerOps on the phase 5a spine.

**Coordination realizations:** [DESIGN_coord_realizations.md](DESIGN_coord_realizations.md) — concrete
dev-authored protocols (ExpertShare persistent; KVMigrate one-shot, urgent-vs-bulk) over the Step-5
substrate, plus the rule for which KV moves are coordination vs data-plane (negotiated vs scheduled).

---

## Deferred from 5a — systematic fail-mode analysis (carry list)

5a is **fail-stop** (any fault → abort run; OVERVIEW §1.5). Systematic fail-mode design happens here in
5b, anchored on the future **HealthMonitor** (coordination-plane liveness daemon). Carried items:

- **Dispatch completion assumes sender liveness.** The locked model uses **sender-local** completion:
  the sending device's SBW flips the `recv_blocks[]` remote statuses `B_READY` once its local
  `n_jobs_finished == expected` (zero remote atomics; see [DESIGN_moe_dispatch_combine.md](DESIGN_moe_dispatch_combine.md)).
  If a sender dies mid-dispatch the flip never fires → receiver waits forever. Fine under 5a fail-stop.
  **Fallback if receiver-independent liveness is ever needed:** receiver-side completion (uniform
  `expected = J` shipped to the receiver + per-block arrival counter) — correct but costs `J×|dests|`
  remote atomics; adopt only when the fault model demands it, not as the baseline.
- **Never-arriving contribution / straggler** (Recombine window close, D8.4) — already noted; the
  window-close abort + `slot_epoch` bump-on-Release is the bound.
- HealthMonitor liveness granularity + timeout policy (OVERVIEW §9 #11).

**Test debts carried from the Step-3 scrutiny pass (2026-07-03; PROGRESS_step3 §"Scrutiny pass") — each
unlocks with its first 5b client, do not lose them:**

- **`ReadyEmitSelector` execution.** Step 3 reserved the hook + the "not a FetchRule" boundary; no runtime
  selector exists until the first Recombine client registers here. Its gate: a combine SOP publishes on
  scoreboard completion and the reserved emit path is exercised, not just declared.
- **PINNED (`n_pinned > 0`) lifetime.** The 5a slice REJECTS `n_pinned > 0` at registration
  (`ValidateSopEnvelope`, unit-tested in sop_test H8). The residual-carrying layer client here unlocks it:
  relax the envelope, then test held-source lifetime (source unreleased until the consuming stage; release
  via `SubstrateReleaseToCleaned` + `slot_epoch` bump).
- **Mode-T highest-`pc` drain-priority ORDER + concurrent-batch scratch isolation.** Both need ≥2
  concurrently-ready frontiers, which the 5a 3-slab budget serializes away. The first multi-frontier
  workload here (bigger `N_WORK_SLABS` profile / real MoE batches) must assert from the issue trace that a
  ready higher-`pc` frontier issues before a lower one, and that two in-flight batches' claimed scratch
  never collides (consider a readiness-snapshot field on `IssueTraceRecord`).

## Captured design — Attention re-batch SOP (per-sequence re-gather)

**Status: design captured 2026-06-25, builds in 5b. Not a 5a step.** Rationale for 5b placement: the MoE
layer (phase 5a) is verified by injecting **independent post-attention token vectors** (raw matrices, e.g.
from `transformers`) and checking the **per-token** combined output — no sequence reassembly. Restoring
original sequences from the token-shuffled MoE returns is only needed once a **real attention layer**
consumes the combined output, which is 5b. (Cross-ref: phase5a `DESIGN_step3_sop.md` D3.6,
`DESIGN_step8_dispatch_combine.md` §2c, `DESIGN_step1_data_substrate.md` D1.15.)

### Problem

Across the MoE round-trip the original batch is destroyed: topK replicates token `t` to k expert
destinations (overlapping subsets to different devices); each FFN device regroups **by expert** into fresh
slabs; the k outputs for `t` return from **different devices at different times in different ContribBlocks**.
So a sequence's tokens almost never arrive together. Before the next attention can run, the substrate must:
1. **Recombine** each token's topK (+ shared/residual) contributions into one vector (phase 5a already does
   this: sum into a `seq_id`/`DestRoute`-keyed accumulator);
2. **re-form attention batches** in proper per-sequence order — a sequence fires into attention only when
   **all its tokens** are complete. Firing on a per-`DataBlock` "all rows ready" signal is **wrong**: a
   recombine output block holds partial/mixed sequences.

### Mechanism — reuse the MoE regroup pattern, sort by completion (movement, not retention)

The pre-MoE dispatch already has a regroup SOP: one `B_READY` block triggers JobIssuer to wait+gather all
same-`pc` `B_READY` blocks and **scatter tokens into multiple output blocks** (by expert). The return-side
Attention re-batch SOP is **almost identical**, with the sort key = **completion status** instead of expert
id, and it uses **PC recirculation** instead of a retained anchor:

```
trigger: a B_READY return/contribution block (highest pc) → Attn re-batch SOP
gather window: start a countdown; collect more B_READY contribution blocks
               + last round's recirculate block (carries partial sums + ContribCount)
accumulate:    sum each arriving contribution into its key's row; bump per-token ContribCount.arrived;
               when arrived == expected for a token, decrement its sequence's `remaining`
sort at window close (by ACTUAL completion, not prediction):
   block-1  = sequences with remaining == 0  → mark B_READY, pc++  → next round JobIssuer fires Attn on it
   block-2  = sequences with remaining  > 0  → mark B_READY, pc UNCHANGED → re-enters as the next
              window's recirculate block (its partial sums + counters travel with it)
```

- **No retained/reserved status.** "Advance vs recirculate" is expressed by **pc-incremented vs
  pc-unchanged**, riding the existing `B_READY`-pull machinery. No `B_RESERVED`/`B_JOINING`, no
  `RetainPolicy`, no `BlockRole::Join` (those were dropped in 5a, D1.15).
- **Per-sequence re-batch without per-sequence retained state.** Per-sequence outcome emerges from the
  **sort over a moving window** using per-token counters — not from a per-sequence join object.
- **Window = latency cap**, not a prediction horizon: at close, sort by the *fact* `remaining == 0`.
- **block-2 is not self-contained**: its incomplete sequences' missing branches arrive in later
  ContribBlocks, so block-2 carries its **partial-sum rows + per-token `ContribCount`** and the next window
  merges new arrivals into it.
- **Proximity grouping (optional):** block-1 may further group ready sequences by proximity (length /
  next-stage destination) for GEMM-efficient attention batches.
- **Never-complete safeguard:** a sequence whose branch never arrives recirculates forever → a window-close
  abort/timeout policy (cf. phase5a D8.4) must bound it and release its credit. Concretely: at the deadline the
  Recombine SOP **force-publishes the partial accumulator** (`B_FILLING → B_READY`) and releases the credit so
  the stuck block cannot block the per-sequence attention boundary (under Mode L this would otherwise stall the
  whole pipeline). **Prerequisite:** the Step-1 `slot_epoch` **bump-on-Release** (currently pending in code) —
  so a late contribution returning to the recycled accumulator slot is rejected by the stale-`slot_epoch` guard
  rather than corrupting a reused block.

### Substrate + capability (RESERVED in 5a; 5b only wires + runs)

Per the substrate-vs-realization split, the **structs and SOP-capability hooks are reserved inert in
phase 5a** so 5b adds **no** core/Step-1 fields — 5b writes only the running SOP body.

- **`ContribCount{expected, arrived}` — per-token, row-parallel sidecar** — **reserved by the Step-1 ABI;
  to land inert before 5a freeze (NOT in code yet — the one open Step-1 item)**
  (phase5a `DESIGN_step1` §2/§3, D1.15): sibling to `DestRoute`/`TokenId`, length = `n_rows_meta`,
  `block.contrib_count` field (`nullptr` until 5b wires it). `expected` = the token's branch count (topK +
  shared/residual), stamped at dispatch from routing; `arrived` bumped per contribution summed. Token done
  ⟺ `arrived == expected`. Must travel on the recirculating block. *(Optional `mask` only if branches are
  non-fungible, e.g. TP slices.)* Owner-local in the correctness-first transport; wire-visible only if the
  deferred remote-atomic-add transport is adopted.
- **`valid` occupancy marker + `MoveRow` permutation primitive — specified by the Step-1 ABI design,
  pending inert field/arena wiring** (phase5a `DESIGN_step1` §"Permutation", §3a): `DataBlock.valid`
  (`uint8_t*`, byte-per-row, `nullptr` until 5b) marks occupied rows of a **sparse** `Reception` block; the
  dispatch writer sets it contention-free (one writer per static slot, no CAS), the regroup consumes it
  (does **not** travel). `MoveRow` + the substrate sidecar registry are the **core** sidecar-complete carry
  the regroup calls. 5b wires `valid` and builds the SDK regroup
  (`LocalScatter`/`RegroupByExpert`/`RegroupBySeq`) on top — see
  [`DESIGN_moe_dispatch_combine` §3b](DESIGN_moe_dispatch_combine.md).
- **SOP-capability hooks — reserved in 5a** (phase5a `DESIGN_step3`, D3.6): `CombineRule`,
  `ReadyEmitSelector`, and gather-scatter + per-output-block PC stamp (advance vs recirculate). 5b composes
  these into the running re-batch SOP.
- **Per-sequence `remaining`** — keyed by `seq_id`, derived from the routing histogram; transient per-batch.
  Lives in `BatchContext` / SOP working state, **not** a `DataBlock` slot field (`done = seq_len − remaining`).
  This one is 5b SOP state (transient), not a reserved substrate field.

The Step-1 substrate carries `seq_id` per row (`TokenId`, travelling) and reserves the `ContribCount` field
+ the hooks, so 5b's only new work is the SOP body — **once the open Step-1 items land**: the `ContribCount`
struct/arena and the feeder `token_id` stamping are still **unchecked in code** (see
[../phase5a/PROGRESS_step1_data_substrate.md](../phase5a/PROGRESS_step1_data_substrate.md)). Until 5b, 5a
combine is batch-cohesive (aggregate scoreboard `expected`).

---

## Attention SOP (prefill) — stages, deps, hooks, and the SOP/WorkerOP split (mock)

**Status: design mock captured 2026-06-25 (phase-5a Step-3 review). Builds in 5b.** Worked example that
grounds the Step-3 SOP layer (phase5a `DESIGN_step3` §9: (A) data descriptor + (B) compiled hooks) against a
concrete attention layer. **WorkerOP = one generic tiled GEMM, reused across the matmul stages** (+ a Softmax
body). This is the *naive, S-materialized* baseline; the fused FlashAttn path is below.

### Stages (non-fused, S → HBM scratch)

| stage | op | shape | dep on prev | WorkerOP arity |
|---|---|---|---|---|
| 0 QKV-proj | GEMM | `X[M,D] @ Wqkv[D,3D] → QKV[M,3D]` | entry | 1 input + 1 weight |
| 1 scores | GEMM | `Q[M,D] @ Kᵀ[D,M] → S[M,M]` | **FullBarrier** (needs all Q,K) | 2 inputs, `transpose_b` |
| 1.5 softmax | Softmax | rowwise `softmax(S·scale + mask)` | **RowStripe** (each S row independent) | 1 input (2nd WorkerOP) |
| 2 context | GEMM | `S[M,M] @ V[M,D] → O[M,D]` | **RowStripe** (O row r ← S row r) | 2 inputs |

- **Block-set:** `source=X`, `pinned[0]=QKV` (holds Q\|K\|V col-ranges), `scratch[0]=S`, `sink=O` →
  **credit −= 3** (per Step-3 M2 per-block budget).
- **Pipelining:** rowwise softmax is per-row independent → stages **1 → 1.5 → 2 pipeline by RowStripe**
  (`S row r → softmax row r → O row r`). Only the 0→1 edge is FullBarrier (`QKᵀ` needs all of K).

### (A) Descriptor — DATA (host-loadable `SopFor` entry)

```cpp
static const SOP kAttnSOP = {
  .n_stages = 4,                                  // QKV, scores, softmax, context
  .stage = {
    { .func=FuncType::Gemm,    .dep=StageDependency::TileLocal   /*entry*/   },
    { .func=FuncType::Gemm,    .dep=StageDependency::FullBarrier  /*all Q,K*/ },
    { .func=FuncType::Softmax, .dep=StageDependency::RowStripe    /*per row*/ },
    { .func=FuncType::Gemm,    .dep=StageDependency::RowStripe    /*O r ← S r*/ },
  },
  .n_pinned   = 1,    // QKV pinned across stages 1,2,3
  .n_pingpong = 1,    // S scratch
  .fetch  = FetchRule::Single,
  .fanout = FanoutRule::SingleSink,
  // weight binding is PER-STAGE (stage 0 = DenseWeight Wqkv; others = None) —
  // resolved by JobDecoder, not a single SOP.weight_src (see "exposes" below).
};
```

### (B) Compiled hooks — `ComputeTotalTile` + `JobDecoder`

```cpp
struct GemmShape { uint32_t M, N, K; };
__device__ GemmShape AttnShape(uint32_t stage, const BatchContext& ctx) {
  const uint32_t M = ctx.batch_size, D = ATTN_HEAD_DIM;
  switch (stage) {
    case 0: return { M, 3*D, D };   // QKV-proj
    case 1: return { M, M,   D };   // scores  S = QKᵀ
    case 2: return { M, M,   1 };   // softmax (rowwise; N = key dim = M)
    case 3: return { M, D,   M };   // context O = S·V
  }
  return {0,0,0};
}

// HOOK B-1 — tile count per stage
__device__ uint32_t AttnComputeTotalTile(uint32_t stage, const BatchContext& ctx) {
  GemmShape s = AttnShape(stage, ctx);
  return ((s.M + BM-1)/BM) * ((s.N + BN-1)/BN);
}

// HOOK B-2 — per-tile recipe. JobDecoder RESOLVES operand pointers (multi-input + weight) and
// stamps them; the worker body only consumes them (it never knows weight-vs-activation).
//   cb.source=X  cb.pinned[0]=QKV  cb.scratch[0]=S  cb.sink=O
__device__ Job AttnJobDecoder(uint32_t stage, uint32_t t,
                              const BatchContext& ctx, const ClaimedBlocks& cb) {
  GemmShape sh = AttnShape(stage, ctx);
  uint32_t tn = (sh.N + BN-1)/BN, ti = t/tn, tj = t%tn;
  const uint32_t D = ATTN_HEAD_DIM;
  Job j{};
  j.stage_idx = (uint8_t)stage; j.func_type = kAttnSOP.stage[stage].func;
  j.output_row_beg=ti*BM; j.output_row_end=min(ti*BM+BM, sh.M);
  j.output_col_beg=tj*BN; j.output_col_end=min(tj*BN+BN, sh.N);
  j.k_dim = sh.K; j.sb = cb.sb;
  switch (stage) {
    case 0: // X @ Wqkv      (1 input + 1 weight)
      j.in[0]=cb.source->matrix; j.wt[0]=ResolveWeight({ctx.layer,WeightRole::AttnQ}).ptr;
      j.out=cb.pinned[0]->matrix; break;
    case 1: // Q @ Kᵀ        (2 inputs, no weight)
      j.in[0]=cb.pinned[0]->matrix+Q_OFF; j.in[1]=cb.pinned[0]->matrix+K_OFF;
      j.transpose_b=1; j.out=cb.scratch[0]->matrix; break;
    case 2: // softmax(S)    (1 input)
      j.in[0]=cb.scratch[0]->matrix; j.out=cb.scratch[0]->matrix; break;  // in place
    case 3: // S @ V         (2 inputs)
      j.in[0]=cb.scratch[0]->matrix; j.in[1]=cb.pinned[0]->matrix+V_OFF;
      j.out=cb.sink->matrix; break;
  }
  return j;
}
```

### Generic driver (unchanged JobIssuer body — never names "attention")

```cpp
const SOP* sop = SopFor(program[pc].node_kind);   // -> &kAttnSOP
claim_block_set(sop, &cb);                          // pinned+scratch+sink, all-or-nothing, credit-=3
InitScoreboard(sb, sop, ctx);                       // per-stage expected from B-1
for (uint32_t s=0; s<sop->n_stages; ++s)
  for (uint32_t t=0; t<sop->compute_total_tile(s,ctx); ++t)
    enqueue( sop->job_decoder(s,t,ctx,cb), sop->stage[s].dep );  // stage>0 parks on dep (M1/M4)
```

### What this exposes (the Step-3/4 ABI deltas — decided for phase 5a)

1. **Multi-input Job.** GEMM stages 1,3 are **activation@activation** → the Job carries `in[0..n]` (+ `wt[]`).
   **JobDecoder (Step 3) RESOLVES + stamps the operand pointers; the worker only consumes them** — it never
   knows weight-vs-activation. (phase5a `DESIGN_step3` §5/§9, `DESIGN_step4` §1/§3.)
2. **Per-stage weight binding.** Stage 0 = `DenseWeight` (`Wqkv`), stages 1–3 = `None`. Weight role is
   per-STAGE; `JobDecoder` calls `ResolveWeight(role, layer)` per stage. A single `SOP.weight_src` is too
   coarse for a multi-stage SOP.
3. **`transpose_b`** option on the generic GEMM body (`QKᵀ`).
4. **Softmax is a 2nd WorkerOP** (not GEMM); rowwise → RowStripe-compatible (the 1→1.5→2 pipeline win).

### Fused (FlashAttn) — the performance path

The naive SOP above **materializes `S[M,M]` to HBM** (`cb.scratch[0]`) — the O(M²) round-trip phase5a §2.0/§10
warns about. The fused path collapses **stages 1+1.5+2 into ONE compiled WorkerOP** (`FA-core`) that streams
`K,V` and never writes `S` to HBM (online softmax in registers/SRAM). The SOP becomes **3 stages:
`QKV-proj | FA-core | O-proj`**; the hook just names `FA-core` as stage 1. The fused inner iteration lives
**inside the kernel** (compiled) — the "heavy process = compiled code" point (phase5a D3.1) made concrete.
WorkerOP count for fused attention = **GEMM (proj, reused) + FA-core (1 fused kernel)**.
