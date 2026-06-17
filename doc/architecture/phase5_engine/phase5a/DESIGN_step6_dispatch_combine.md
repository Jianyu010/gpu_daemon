# Phase 5a · Step 6 — Dispatch / Aggregate / Combine

**Depends on:** Steps 1 (DataBlock + back-route), 3 (SOP), 5 (Channel). **Status:** not started.

## 1. Scope

The MoE data-reorg layer: turn router output into per-expert dense batches across devices, run the
expert FFN, and scatter results home. The key architectural facts:

- **Routing is a barrier that produces data.** Everything up to top-k is statically issued; past it
  a **second issue round** reads the routing table (now plain data) and issues with known
  destinations. **No worker-side dynamic dispatch.**
- **Per-sender-block dispatch.** Each source CAS-claims its *own* DataBlock on the owner device,
  fills it (worker-direct-write, Step 5), flips it `B_READY` — self-completing, no multi-writer
  coordination, no counter daemon.
- **Receiver gather-by-expert.** A time-window **Aggregator** packs same-`expert_id` blocks into one
  dense FFN batch → amortizes the 34 MB expert weight load (the EPLB lever). Sparse rows pack into
  full tiles (gather, not segment-index).
- **Combine** scatters each output row home via the **back-route map** (`request_id, src_device,
  src_row`), again worker-direct-write.
- **Backpressure** falls out of the bounded pool + CAS claim (Step 1/5): claim fails → defer.

### In scope
- **Dispatch-plan** (round 2): histogram tokens by expert (parallel WorkerOp) → per-expert offsets;
  planner claims remote blocks + issues gather+send with concrete dsts.
- **Gather-by-expert WorkerOp** (= unified Dispatch): pack sparse same-expert rows into a dense
  `[n_tok_e, d_model]` block; build the back-route map for those rows.
- **Aggregator**: window/`max_rows` policy collecting `B_READY` ingress blocks tagged expert `e`.
- **Combine WorkerOp**: weighted scatter-add (top_k gates + shared expert + residual) → out rows;
  return cross-device via back-route.
- `dispatch_remaining` counter on the source block → defer `B_STALED` until all rows placed.

### Out of scope
- On-device router/top-k kernel (trace-first per [../DESIGN_moe_layer.md](../DESIGN_moe_layer.md) D1;
  5b/later). Here the routing table may be fed from trace.
- Dynamic replication / EPLB win measurement (uses this, but is a later milestone — ties to
  `scripts/eplb_sim/DIRECT_COMPARISON_PLAN.md`).

## 2. Flow

```
Round 1 (static): X → RMSNorm → Router GEMM → top-k         → routing table (+ X kept)
  ── BARRIER (buffer-status handshake; table is data) ──
Round 2a: histogram-by-expert WorkerOp                       → per-expert offsets
Round 2b: planner reads offsets; CAS-claims remote ingress blocks; issues gather+send
Round 2c: gather-by-expert WorkerOp packs rows → peer ingress (worker-direct-write); builds back-route
  ── each ingress block self-completes: sender flips its own B_READY ──
Receiver: Aggregator (window) gathers same-expert blocks → dense FFN batch (BlockClass::ExpertIngress)
          → ExpertFFN SOP (Step 4) → output
Combine: weighted scatter-add + shared + residual → scatter home via back-route (worker-direct-write)
```

The Pipeline edges (Step 2) are single (`route→dispatch→ffn→combine`); the N-way fan-out lives
inside the dispatch SOP via the **`DispatchByHistogram` fanout strategy** (Step 3 §3) — issued as **N
independent 1-sink send-jobs**, not one job with N outputs. The gather side uses the
**`GatherByExpertWindow` fetch strategy** (Step 3 §3); its `n_in` = the pool scan count.

## 2b. Round-1 → Round-2 data contract (reviewer gap — the critical boundary)

**Routing-table DataBlock** (`BlockClass::RoutingTable`). Round-1's sink. Its `matrix` region holds
two fixed-shape arrays (sizes known from `ModelConfig` `T`, `top_k`):
```
expert_ids   : int32[T][top_k]     // which experts each token routes to
gate_weights : float[T][top_k]     // softmax/top-k weights for Combine
```
plus the normalized token stream `X : float[T][d_model]` kept in a **separate PINNED block** (it is
also the residual source — Step 1 PINNED role). Trace-first: the host writes `expert_ids`/`gate_weights`
directly (the on-device router/top-k kernel that produces them is 5b). The int arrays live in the
`float* matrix` region by reinterpretation (or a small typed side struct — **D6.6**).

**Barrier mechanism (reviewer gap).** It is the **ordinary buffer-status handshake**, not a special
`FullBarrier` dep: Round-1's SBW flips the RoutingTable block `B_READY`; Round-2's JobIssuer cannot
claim it until then (CAS `B_READY→B_INUSE`). So "barrier" = Round-2 simply has no source to fetch
until the table is ready. No new primitive.

## 3. Structures

- **Back-route map** (Step 1 `BackRoute`): populated here by the gather; consumed by Combine.
- **Aggregator window policy**: `(T_window, max_rows)` tunable on the SOP (prefill → large; decode →
  small, ties to the cold-replicate insight). Logged, not a constant.
- **`dispatch_remaining`**: per source DataBlock; decremented as groups place; recycle at 0.
- Reuse `BatchContext.n_tokens_per_expert` ([buffer_types.cuh:321](../../../../include/buffer_types.cuh))
  for the histogram output (HBM-resident `d_config.batch_ctx`, unchanged by Step 1 — see Step 1 §7).

**Shared-expert placement (reviewer gap).** The shared expert FFN over **all T rows** is issued as a
**separate ExpertFFN batch** (own source block, `weight_src = SharedExpert` per Step 3 §5) that runs
alongside the routed-expert batches; Combine adds its output. D6.3 still decides *where the shared
weights live* (replicated per device vs owned+broadcast); the **issue mechanism** is fixed: a normal
ExpertFFN SOP instance with `WeightSource::SharedExpert`, no routing/gather. It does not need the
`GatherByExpertWindow` fetch (it is dense over all T already).

## 4. Files touched

| File | Change |
|------|--------|
| `include/buffer_types.cuh` | Aggregator policy fields; `dispatch_remaining`; ExpertIngress class |
| `src/kernels/` | histogram-by-expert, gather-by-expert, combine WorkerOps (Step-4 ABI bodies) |
| `src/scheduler_daemons.cu` | round-2 planner (offsets→claims→issue); Aggregator window gather in JobIssuer fetch for ExpertIngress class |
| trace path | feed routing table (trace-first) |
| `tests/` | multi-source gather + back-route round-trip |

## 5. Test gate

- **Gather correctness** — multiple sparse same-expert blocks pack into one dense batch; FFN output
  matches a single-batch reference; no row lost/duplicated.
- **Back-route round-trip** — each output row returns to its `(src_device, src_row)`; full
  layer `out` matches the numpy golden (`scripts/eplb_sim/ffn_reference.py`, run with the **active
  target's** routing config — Qwen3.6 debug target per the milestone plan; parameterized,
  DeepSeek-V2-Lite dropped — OVERVIEW Decision D0) including top_k weights + shared + residual.
- **Window/backpressure** — under saturation, claims defer (not drop); late arrivals fall into the
  next window; `dispatch_remaining` recycles the source correctly.
- **Multi-device** — experts spread across ≥2 GPUs; all-to-all via independent P2P deposits; correct
  `out`.

`make moe-layer-test ARCH=sm_89` (multi-GPU) → PASS (= the full single MoE layer, TAPID-native).

## 6. Open questions

- **D6.1 — histogram location.** On-issuer metadata pass (small T) vs a parallel WorkerOp (large T).
  *Lean: WorkerOp for prefill T.*
- **D6.2 — Combine accumulation.** atomic scatter-add vs per-token gather over the inverse
  permutation (from [../DESIGN_moe_layer.md](../DESIGN_moe_layer.md) D4). *Decide with the round-trip test.*
- **D6.3 — shared-expert placement.** replicated per device vs owned+broadcast
  ([../DESIGN_moe_layer.md](../DESIGN_moe_layer.md) D6).
- **D6.4 — window policy default.** starting `(T_window, max_rows)` for prefill; must be logged when
  it truncates. *No silent caps.*
- **D6.5 — Aggregator as JobIssuer-fetch vs separate.** Keep the window-gather inside JobIssuer's
  fetch for the ExpertIngress class (no extra daemon) vs a small Aggregator daemon. *Lean:
  fetch-side, gather-pack op does the work; no new daemon.*
- **D6.6 — routing-table layout.** `int32` `expert_ids` reinterpreted in the `float* matrix` region
  vs a small typed side struct alongside the block. *Lean: typed side struct (avoids int/float
  aliasing); the gate_weights stay in `matrix`.*
