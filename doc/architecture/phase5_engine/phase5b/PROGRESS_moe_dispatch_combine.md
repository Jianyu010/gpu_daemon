# Phase 5b — MoE Dispatch / Aggregate / Combine (progress)

**Moved from the old phase-5a dispatch/aggregate/combine branch → 5b on 2026-06-26.** Design: [DESIGN_moe_dispatch_combine.md](DESIGN_moe_dispatch_combine.md).
**Builds on frozen 5a:** Step 1 (DataBlock + dest-route), Step 3 (SOP) + the `PeerWrite` primitive
(Step-5 revision) or host-staged DMA. **Needs:** ≥2 GPUs; trace-fed routing table. **Status:** NOT STARTED.

## Task checklist

### 0. Client halves of 5a substrate seams (reclassified 2026-07-07)

Three substrate seams were split so the **mechanism** lands in 5a and only the **client policy/kernel**
stays here. 5a owns the primitive; 5b owns the routing-dependent half below.

- [ ] **`ContribCount.expected` population + Recombine consumer** — set per-token `expected` = routing
      fan-in count; the Recombine SOP consumes `{expected, arrived}` for per-token re-batch. *(5a owns the
      arena + atomic-arrive + threshold-read primitive — Step 1 [PROGRESS_step1_data_substrate.md](../phase5a/PROGRESS_step1_data_substrate.md).)*
- [ ] **Per-sequence `ReadyEmit` combine client** — the client that actually needs partial / per-sequence
      emit. *(5a owns the selector hook + `TokenId.seq_rows` cohort tracking, landed via #34 —
      doc-reconciled 2026-07-07 in Step 3 [PROGRESS_step3_sop.md](../phase5a/PROGRESS_step3_sop.md).
      Only this per-sequence combine client stays 5b.)*
- [ ] **Cross-device dispatch: `BulkByDevice` transport + destination-claim protocol** — pre-claim peer
      `Reception` blocks, per-device bulk send, `dispatch_remaining` accounting (detailed in §A–B below).
      *(5a owns `out_mode` wrapper stamping + the `LocalScatter` local per-key path over `FencedPeerStore`
      — Step 3.)*

### A. Routing+dispatch fused job (no second issue round — D4)
- [ ] Routing compute body (trace-fed `expert_ids`/`gate_weights` until 5b on-device router).
- [ ] Logical barrier resolved by JobIssuer-stamped destination refs plus worker-direct writes (NOT a
      planner/second issue round).

### B. Dispatch = bulk send to reception block (bulk-send/local-regroup dispatch)
- [ ] JobIssuer creates the SOP-declared destination table, claims used peer `Reception` blocks, stamps
      `ScoreBoard.recv_blocks[]`, and leaves unused destinations as explicit null/unused refs.
- [ ] Workers resolve `expert_id -> device`, `WriteRemote` rows to static offsets in the stamped
      `Reception` block, write per-row `{expert_id, gate, dest-route}`, and set `valid[offset]=1`
      (byte-per-row, no CAS).
- [ ] Sender SBW performs the completion fence and flips each used `Reception` block to `B_READY` when
      sender-local dispatch jobs complete.
- [ ] `dispatch_remaining` counter; defer source `B_STALED` until all rows sent.
- [ ] No per-token remote atomic; clean per-block flip (the bulk-send/local-regroup win).

### C. Gather-and-group + Aggregate (receiver, local)
- [ ] Window/`max_rows` + routing-epoch watermark on the gather SOP. (D8.4/D8.8, log truncation)
- [ ] `LocalScatter` regroup: skip `!valid[r]`, read each occupied reception row's `expert_id` → lazy
      `Claim` a `max_batch` `ExpertGrouped` slab → `atomicAdd(slab.count)` (local) → core `MoveRow`
      (valid is consumed, not carried); spill > `max_batch` to next window.
- [ ] ExpertFFN SOP (Step 4) runs **in-place** on each slab `[0, count)`; free slab after. (D8.5)

### D. Combine
- [ ] Wire `CombineRule` for MoE and TP examples: key rule, expected source
      (`expected_static` vs dynamic metadata), combine op, and emit rule.
- [ ] Recombine fetch path: find arrived `ContribBlock`s, validate `slot_epoch`, and resolve each
      contribution to its accumulator entry by key (`seq_id`/`DestRoute` or tile key).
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
- [ ] Dest-route round-trip: full `out` vs `ffn_reference.py` (gates+shared+residual).
- [ ] Skew robustness: one hot expert, no cross-device atomic hot spot (the per-expert-bump failure mode).
- [ ] Window/backpressure under saturation; `dispatch_remaining` recycle.
- [ ] Multi-device all-to-all via bulk P2P sends; correct `out`.
- [ ] `Makefile` target `moe-layer-test`.

### F. Verify on node
- [ ] `make moe-layer-test ARCH=sm_89` on ≥2 GPUs → PASS (full TAPID-native MoE layer).
- [ ] Prefer `L20X-4`; `Node_H200` fallback; build under `/home/jylong`. Record commit + GPU model + result.

## Decisions log
- (settled 2026-06-17, refined 2026-06-27) **D4** — dispatch resolved by JobIssuer-stamped destination
  refs plus worker-direct writes, NOT a planner/second issue round (the write-local/re-read/write-remote
  round-trip has no gain).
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
