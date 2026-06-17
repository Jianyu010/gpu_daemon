# Phase 5a · Step 6 — Dispatch / Aggregate / Combine (progress)

**Status: NOT STARTED.** Design: [DESIGN_step6_dispatch_combine.md](DESIGN_step6_dispatch_combine.md).
**Blocked on:** Steps 1, 3, 5. **Needs:** ≥2 GPUs; trace-fed routing table.

## Task checklist

### A. Routing+dispatch fused job (no second issue round — D4)
- [ ] Routing compute body (trace-fed `expert_ids`/`gate_weights` until 5b on-device router).
- [ ] Logical barrier resolved in-wrapper at output time (NOT a planner round).

### B. Dispatch = bulk send to reception block (bulk-send/local-regroup dispatch)
- [ ] Wrapper groups source rows by **dest device** (`ExpertRouterMap`, `N_DEVICES` buckets, coarse).
- [ ] Per dest device: remote **CAS-claim a `Reception` block** (Step 5, bucketed) → bulk `WriteRemote`
      rows + per-row `{expert_id, gate, back-route}` → `__threadfence_system()` → flip `B_READY`.
- [ ] `dispatch_remaining` counter; defer source `B_STALED` until all rows sent.
- [ ] No per-token remote atomic; clean per-block flip (the bulk-send/local-regroup win).

### C. Gather-and-group + Aggregate (receiver, local)
- [ ] Window/`max_rows` + routing-epoch watermark on the gather SOP. (D6.4/D6.8, log truncation)
- [ ] `LocalScatter` regroup: read each reception row's `expert_id` → lazy `Claim` a `max_batch`
      `ExpertGrouped` slab → `atomicAdd(slab.count)` (local) → copy row; spill > `max_batch` to next window.
- [ ] ExpertFFN SOP (Step 4) runs **in-place** on each slab `[0, count)`; free slab after. (D6.5)

### D. Combine
- [ ] Combine WorkerOp: weighted scatter-add (top_k gates) + shared expert + residual. (D6.2, D6.3)
- [ ] Scatter home via back-route (`WriteRemote`).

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
- (settled 2026-06-16) **D6.1 → bulk-send/local-regroup dispatch** — per-sender **bulk send to reception block** + **local
  regroup** into `ExpertGrouped` slabs. Skew-robust (no per-token remote atomic), uniform-slab
  allocator (Step 1), clean per-block `B_READY` flip. per-expert-bump dispatch (per-expert remote bump + paged region)
  dropped.
- (pending) D6.2, D6.3, D6.4, D6.6, D6.7, D6.8, D6.9.

## Notes
- This step completes the single MoE layer on the 5a spine — the gate to 5b (attention) and to the
  EPLB-win measurement (`scripts/eplb_sim/DIRECT_COMPARISON_PLAN.md`).
- **bulk-send/local-regroup dispatch:** dispatch = bulk `WriteRemote` to a reception block (cross-device); regroup =
  `LocalScatter` into per-expert slabs (local). No per-token *remote* atomic. If a per-expert remote
  bump / paged-region path reappears, that is the dropped per-expert-bump dispatch — re-read §1b.
