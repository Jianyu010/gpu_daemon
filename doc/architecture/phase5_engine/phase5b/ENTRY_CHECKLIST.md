# Phase 5b — Entry Checklist (real-model-first)

**Created 2026-07-09** at the 5a → 5b handoff. Companion to the existing 5b design set:
[README.md](README.md), [DESIGN_moe_dispatch_combine.md](DESIGN_moe_dispatch_combine.md),
[PROGRESS_moe_dispatch_combine.md](PROGRESS_moe_dispatch_combine.md),
[DESIGN_coord_realizations.md](DESIGN_coord_realizations.md),
[../DESIGN_moe_layer.md](../DESIGN_moe_layer.md).

## Guiding principle

**Build against a real Qwen model as early as possible. Let the real model expose substrate gaps
instead of pre-polishing hypothetical substrate.** 5a runtime spine is complete and GPU-verified
(Step 6.5, 30/30 on L20X-4). We do NOT spend another cycle on speculative substrate fine-tuning.
Each deferred substrate seam unlocks with its **first real client**, not speculatively.

Target: **Qwen3.6-35B-A3B** (debug) → Qwen3.5-122B-A10B (main). Prefill-first. Dims flow via
`ModelConfig`/`dim_rule` (core is dim-agnostic); DeepSeek scaffolding dims are reference-only.

## Carry-forwards from Phase 5a (front-loaded, not "someday")

These three were deferred at 5a close. Each is on the critical path for real inference and lands
**early** in 5b where its first real client appears — see the "unlocks at" column.

| # | Carry-forward | 5a evidence today | Unlocks at |
|---|---|---|---|
| C1 | **Real loaded weights** (WeightPool / `WeightSource::DenseWeight` matvec; production checkpoint loader) — Step 6.5 oracle was scalar `27*in+1015`, no real weights anywhere | none (deferred to "5.2") | **5b.0** — hard prerequisite for any real kernel |
| C2 | **Cross-device via the facade** (Step 6.5 T4) — `movement_e2e_test` proves cross-device only via raw `set_program`/`PipelineBuilder`, never `load_model` | `movement_e2e_test` (raw path) | **5b.2** — first TP/EP shard through `load_model` |
| C3 | **Fence stress test** — Step-7 design law "do not ship without the fence stress test" is unmet; `FencedPeerStore` + system fence only functionally exercised (T5 counter, coord_registry) | functional only | **5b.4** — under real MoE all-to-all traffic |

## Open Step-1 substrate items (must land inert before their client)

Flagged still-unchecked in code by [PROGRESS_moe_dispatch_combine.md](PROGRESS_moe_dispatch_combine.md)
§0 and [../phase5a/PROGRESS_step1_data_substrate.md](../phase5a/PROGRESS_step1_data_substrate.md):

- [ ] `ContribCount{expected, arrived}` struct + arena + `block.contrib_count` field (inert, `nullptr`
      until wired) — the one open Step-1 ABI item. Prerequisite for MoE combine (5b.3).
- [ ] Feeder `token_id` stamping in code.
- [ ] `valid` occupancy marker + `MoveRow` permutation sidecar wiring (Step-1 design, pending inert).
- [ ] `slot_epoch` bump-on-Release (Step-1) — prerequisite for the never-complete window-close abort.

Land these as **inert core fields** as they are needed, one client at a time — not a big-bang substrate pass.

## Execution order

### 5b.0 — Bootstrap: real weights + golden (closes C1)
- [ ] Qwen3.6-35B-A3B checkpoint → `WeightPool` load; bind `WeightSource::DenseWeight`.
- [ ] Re-parameterize the golden reference (`scripts/eplb_sim/ffn_reference.py`) to the Qwen config.
- [ ] Prove one `DenseWeight` matvec WorkerOP end-to-end vs a single-op golden (tolerance-bounded f32).
- [ ] Decide 5.2-vs-5b boundary for the checkpoint parser; if a minimal tensor-map adapter is enough for
      Qwen, keep it in 5b — do not gold-plate a general loader.

### 5b.1 — First vertical slice: one attention layer, prefill, single-device (through the facade)
Naive S-materialized attention (SOP mock in [PROGRESS_moe_dispatch_combine.md](PROGRESS_moe_dispatch_combine.md)
§"Attention SOP").
- [ ] `QKV-proj | scores | softmax | context` SOP via `REGISTER_SOP` + generic tiled-GEMM WorkerOP + Softmax WorkerOP.
- [ ] Exercises: multi-input `Job` (`in[0..n]`+`wt[]`), per-stage weight binding, `transpose_b`, RowStripe pipeline.
- [ ] Loaded through `load_model` / `feed` / `gather` (operator facade, no `set_program`).
- [ ] Golden vs `transformers` attention output (per-token, tolerance-bounded).
- [ ] Capture every substrate gap this exposes — this is the point of going real early.

### 5b.2 — Cross-device via the facade (closes C2 / Step 6.5 T4)
- [ ] TP- or EP-shard 5b.1 (or the MoE half) across ≥2 GPUs, driven by `load_model` route mask = all devices.
- [ ] Multi-contributor combine / route-back hop through the facade (not raw `set_program`).
- [ ] Assert `feed`/`gather` payload + `TokenId` vs oracle across the boundary.
- [ ] This is the first real client of `FencedPeerStore` P2P under `load_model`.

### 5b.3 — MoE layer: dispatch / aggregate / combine (the hard half)
Follow the existing checklist in [PROGRESS_moe_dispatch_combine.md](PROGRESS_moe_dispatch_combine.md)
§A–F. Unlocks the reserved 5a seams:
- [ ] `ContribCount.expected` population + Recombine consumer (needs the inert Step-1 item above).
- [ ] Per-sequence `ReadyEmit` combine client + attention re-batch SOP (per-seq re-gather).
- [ ] `BulkByDevice` dispatch + destination-claim + `LocalScatter` regroup + ExpertFFN in-place.
- [ ] PINNED (`n_pinned > 0`) held-source lifetime — relax `ValidateSopEnvelope`, test held-source release.
- [ ] Mode-T drain-priority ORDER + concurrent-batch scratch isolation (needs ≥2 ready frontiers / real batches).
- [ ] `tests/moe_layer_test.cu` vs `ffn_reference.py`; skew robustness; window/backpressure.

### 5b.4 — Fence stress gate (closes C3)
- [ ] Dedicated adversarial multi-writer fence stress test over `FencedPeerStore` under real MoE all-to-all.
- [ ] Prove system-scope completion fence holds before trusting the data-path fence at scale.

### 5b.5 — Full decoder block + stack
- [ ] `out = h1 + MoE(RMSNorm(h1))` full block (RMSNorm + RoPE + attention + MoE + residual + shared expert).
- [ ] Multi-layer stack; full-model prefill for Qwen3.6-35B-A3B; end-to-end vs golden.
- [ ] EPLB-win measurement hook (`scripts/eplb_sim/DIRECT_COMPARISON_PLAN.md`).

## Fail-mode note (deferred to 5b HealthMonitor)

5a is fail-stop. Sender-liveness, straggler/never-arriving contribution, and HealthMonitor liveness
policy are carried in [README.md](README.md) §"Deferred from 5a" — design them here anchored on the
HealthMonitor coordination-plane daemon, not before a real workload needs them.
