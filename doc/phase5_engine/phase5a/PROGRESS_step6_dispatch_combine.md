# Phase 5a · Step 6 — Dispatch / Aggregate / Combine (progress)

**Status: NOT STARTED.** Design: [DESIGN_step6_dispatch_combine.md](DESIGN_step6_dispatch_combine.md).
**Blocked on:** Steps 1, 3, 5. **Needs:** ≥2 GPUs; trace-fed routing table.

## Task checklist

### A. Routing barrier → round 2
- [ ] Round-1 (norm+route) emits a routing table to a DataBlock (trace-fed source ok).
- [ ] Barrier via buffer-status handshake (no worker-side dynamic dispatch).

### B. Dispatch
- [ ] Histogram-by-expert WorkerOp → per-expert offsets (`BatchContext.n_tokens_per_expert`). (D6.1)
- [ ] Round-2 planner: read offsets, CAS-claim remote ingress blocks, issue gather+send w/ concrete dsts.
- [ ] Gather-by-expert WorkerOp: pack sparse rows → dense peer block (worker-direct-write); build back-route.
- [ ] `dispatch_remaining` counter; defer source `B_STALED` until placed.

### C. Aggregate (receiver)
- [ ] Window/`max_rows` policy fields on the ExpertIngress SOP. (D6.4, log truncation)
- [ ] JobIssuer fetch for ExpertIngress gathers same-`expert_id` `B_READY` blocks → dense FFN batch. (D6.5)
- [ ] ExpertFFN SOP (Step 4) runs on the dense batch.

### D. Combine
- [ ] Combine WorkerOp: weighted scatter-add (top_k gates) + shared expert + residual. (D6.2, D6.3)
- [ ] Scatter home via back-route (worker-direct-write).

### E. Tests (multi-GPU)
- [ ] `tests/moe_layer_test.cu` — gather correctness (pack, no loss/dup).
- [ ] Back-route round-trip: full `out` vs `ffn_reference.py` (gates+shared+residual).
- [ ] Window/backpressure under saturation; `dispatch_remaining` recycle.
- [ ] Multi-device all-to-all; correct `out`.
- [ ] `Makefile` target `moe-layer-test`.

### F. Verify on node
- [ ] `make moe-layer-test ARCH=sm_89` on ≥2 GPUs → PASS (full TAPID-native MoE layer).
- [ ] Record commit + node result.

## Decisions log
- (pending) D6.1, D6.2, D6.3, D6.4, D6.5.

## Notes
- This step completes the single MoE layer on the 5a spine — the gate to 5b (attention) and to the
  EPLB-win measurement (`scripts/eplb_sim/DIRECT_COMPARISON_PLAN.md`).
- Per-sender-block + receiver gather: senders never co-write a slot. If a counter/offset daemon
  appears, re-read the design — it's the rejected path.
