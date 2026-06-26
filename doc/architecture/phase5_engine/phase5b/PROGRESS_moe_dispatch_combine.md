# Phase 5b — MoE Dispatch / Aggregate / Combine (progress)

**Moved from phase-5a Step 8 → 5b on 2026-06-26.** Design: [DESIGN_moe_dispatch_combine.md](DESIGN_moe_dispatch_combine.md).
**Builds on frozen 5a:** Step 1 (DataBlock + back-route), Step 3 (SOP) + the `PeerWrite` primitive
(Step-5 revision) or host-staged DMA. **Needs:** ≥2 GPUs; trace-fed routing table. **Status:** NOT STARTED.

## Task checklist

### A. Routing+dispatch fused job (no second issue round — D4)
- [ ] Routing compute body (trace-fed `expert_ids`/`gate_weights` until 5b on-device router).
- [ ] Logical barrier resolved in-wrapper at output time (NOT a planner round).

### B. Dispatch = bulk send to reception block (bulk-send/local-regroup dispatch)
- [ ] Wrapper groups source rows by **dest device** (`ExpertRouterMap`, `N_DEVICES` buckets, coarse).
- [ ] Per dest device: remote **CAS-claim a `Reception` block** (Step 7, bucketed) → bulk `WriteRemote`
      rows + per-row `{expert_id, gate, back-route}` → `__threadfence_system()` → flip `B_READY`.
- [ ] `dispatch_remaining` counter; defer source `B_STALED` until all rows sent.
- [ ] No per-token remote atomic; clean per-block flip (the bulk-send/local-regroup win).

### C. Gather-and-group + Aggregate (receiver, local)
- [ ] Window/`max_rows` + routing-epoch watermark on the gather SOP. (D8.4/D8.8, log truncation)
- [ ] `LocalScatter` regroup: read each reception row's `expert_id` → lazy `Claim` a `max_batch`
      `ExpertGrouped` slab → `atomicAdd(slab.count)` (local) → copy row; spill > `max_batch` to next window.
- [ ] ExpertFFN SOP (Step 4) runs **in-place** on each slab `[0, count)`; free slab after. (D8.5)

### D. Combine
- [ ] Wire `CombineRule` for MoE and TP examples: key rule, expected source
      (`expected_static` vs dynamic metadata), combine op, and emit rule.
- [ ] Recombine fetch path: find arrived `ContribBlock`s, validate `slot_epoch`, and resolve each
      contribution to its accumulator entry by key (`seq_id`/`BackRoute` or tile key).
- [ ] Recombine WorkerOp/wrapper emits contribution carrier blocks (`value`, `scale`, `branch_id`,
      key, slice) for destination-side sum. (D8.2, D8.3)
- [ ] Destination-side Recombine SOP sums `ContribBlock`s into an ordinary `B_FILLING` accumulator
      (scoreboard `expected` = the key's contribution count, M3) — no retained Join / `JoinMeta` (D1.15).
- [ ] Publish the accumulator `B_READY` on scoreboard completion (`finished == expected` or window-close);
      ordinary `B_FILLING` is already invisible to source/sink claims, so no `B_RESERVED`/`B_JOINING`.
- [ ] Re-gather/emit: the completed accumulator output is a normal stamped `B_READY` block. **Per-sequence**
      fire signal + ready-sequence packing are deferred (D3.6); 5a fires on scoreboard completion.

### E. Tests (multi-GPU)
- [ ] `tests/moe_layer_test.cu` — regroup correctness (pack mixed reception → dense, no loss/dup; spill→next window).
- [ ] Back-route round-trip: full `out` vs `ffn_reference.py` (gates+shared+residual).
- [ ] Skew robustness: one hot expert, no cross-device atomic hot spot (the per-expert-bump failure mode).
- [ ] Window/backpressure under saturation; `dispatch_remaining` recycle.
- [ ] Multi-device all-to-all via bulk P2P sends; correct `out`.
- [ ] `Makefile` target `moe-layer-test`.

### F. Verify on node
- [ ] `make moe-layer-test ARCH=sm_89` on ≥2 GPUs → PASS (full TAPID-native MoE layer).
- [ ] Prefer `L20X-4`; `Node_H200` fallback; build under `/home/jylong`. Record commit + GPU model + result.

## Decisions log
- (settled 2026-06-17) **D4** — dispatch resolved in the routing job's wrapper at output time, NOT a
  planner/second issue round (the write-local/re-read/write-remote round-trip has no gain).
- (settled 2026-06-16) **D8.1 → bulk-send/local-regroup dispatch** — per-sender **bulk send to reception block** + **local
  regroup** into `ExpertGrouped` slabs. Skew-robust (no per-token remote atomic), uniform-slab
  allocator (Step 1), clean per-block `B_READY` flip. per-expert-bump dispatch (per-expert remote bump + paged region)
  dropped.
- (pending) D8.2, D8.3, D8.4, D8.6, D8.7, D8.8, D8.9.

## Notes
- This step completes the single MoE layer on the 5a spine — the gate to 5b (attention) and to the
  EPLB-win measurement (`scripts/eplb_sim/DIRECT_COMPARISON_PLAN.md`).
- **bulk-send/local-regroup dispatch:** dispatch = bulk `WriteRemote` to a reception block (cross-device); regroup =
  `LocalScatter` into per-expert slabs (local). No per-token *remote* atomic. If a per-expert remote
  bump / paged-region path reappears, that is the dropped per-expert-bump dispatch — re-read §1b.
