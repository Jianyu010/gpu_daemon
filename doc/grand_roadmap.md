# TAPID — Grand Roadmap

**tapid** — Topology-flexible Asynchronous Programming Infrastructure on Devices

Single-node multi-GPU dispatch infrastructure targeting MoE LLM inference, built from first
principles: persistent GPU service, device-initiated coordination, registry-driven dispatch.

---

## Vision

A user submits a typed pipeline of computation stages to a running GPU service. Workers
execute tiles of each stage in parallel across devices, with automatic load rebalancing
via device-initiated cross-GPU expert sharing. No recompilation per model, no host in the
scheduling hot path.

---

## Device-Initiated Channel — Future Use Cases (Motivation)

> **Status: postponed.** This section records *why* the device-initiated channel
> (Phase 4B `CoordSystem`) matters beyond MoE expert sharing. None of these are built
> yet. They are deliberately deferred until TAPID's minimal closed loop is stable
> (Phase 5 engine + the existing `ExpertShare` port). Listed here so the architecture
> keeps room for them, not as committed work.

TAPID's core differentiator is letting a device push asynchronous, data-dependent
signals to the host mid-kernel **without** interrupting the compute pipeline or routing
through a host sync barrier. A use case fits this channel only when the signal is:

1. **Data-dependent** — host cannot predict it statically ahead of time.
2. **Actionable before the next sync point** — host must react *this* iteration, not next.
3. **Fast-decaying in value** — one-iteration lag destroys most of the benefit.

MoE expert load passes all three (unpredictable, varies per token, host must rebalance
before the next layer). Predictable workloads do not benefit: e.g. KV-cache *size growth*
is fully predictable (one row per decode step per prompt), so it gains nothing from a
device-initiated channel. The general principle: **TAPID wins on data-dependent control
flow and the resource/collective decisions that depend on it.**

Candidate use cases, roughly by leverage:

| Use case | Device-only signal | Host reaction (must be timely) |
|----------|--------------------|--------------------------------|
| **MoE all-to-all sizing + expert prefetch** | Per-expert dispatch token counts, known before the collective | Size transfers exactly (skip worst-case padding); prefetch hot expert weights from CPU/NVMe. Superset of plain rebalance. |
| **Continuous-batching slot reclaim** | EOS token generated for a sequence | Admit a new request into the freed slot *this* step, not next scheduler tick. Directly raises serving slot utilization. |
| **Speculative decoding adaptation** | Accept length per step (highly variable) | Tune draft length γ, swap draft model, rebalance batch composition for the next step. |
| **Training numerical-health interrupt** | NaN/Inf, fp8/fp16 overflow, loss/grad spike seen inside the kernel | Adjust loss-scale mid-step, skip batch, checkpoint, or abort before corruption propagates through all-reduce. |
| **Early-exit / mixture-of-depths** | Sample/token exits at layer N (data-dependent) | Reclaim its slot, dynamic-batch new work into the freed compute. |
| **KV-cache eviction (not growth)** | Attention-score-based block importance (H2O / SnapKV style) | Offload/evict the right blocks. Size growth is predictable; *importance* is not — only the importance part fits TAPID. |

The unifying bet: modern model architectures are increasingly **conditional** (MoE,
speculative decoding, early-exit, MoD, variable-length generation). Every conditional
branch creates information only the device knows mid-flight, while the resource decision
(memory, collective sizing, scheduling, prefetch) lives on the host. That gap is exactly
the slot TAPID's device-initiated channel fills.

---

## Phase Status Summary

| Phase | Name | Status |
|-------|------|--------|
| 0 | Single-card kernel dispatch | ✓ Complete |
| 1 | Multi-card coordination (help system) | ✓ Complete |
| 2 | Func + Control registries | ✓ Complete |
| 2.5 | IO interface (DataFeeder, ResultStore) | ✓ Complete |
| 3 | Pipeline descriptor + HostCommandDecoder | ✓ Complete |
| 4A | RuntimeConfig (host→device reactive) | ✓ Complete |
| 4.5 | IPC socket service + Python DaemonClient | ✓ Complete |
| 4B | CoordSystem (device-initiated reactive) | ✓ Complete (in-tree scope) |
| 5 | Engine building (LLM inference substrate) | ◐ In progress (planning) |
| 6 | Distributed transport (RDMA / NVSHMEM) | — Deferred |

---

## Phase 0 — Single-Card Kernel Dispatch

**Docs:** [phase0_single_card/](phase0_single_card/OVERVIEW.html)

Persistent GPU kernel (`omni_entry`) with a fixed block layout:
`JobIssuer → ScoreBoardWatcher → HelpRequester/Provider/Tracker × 4 → Workers × N`.
Initial implementation: single hardcoded GEMM pipeline on one device.

**Key decisions made:**
- All device state via `__constant__ DeviceConfig d_config` — no kernel arguments.
- Pinned-mapped buffers for all host↔GPU shared state.
- `thread_scope_system` atomics for cross-device / host-visible flags.
- `thread_scope_device` atomics for block-local state.

---

## Phase 1 — Multi-Card Coordination

**Docs:** [phase1_coordination/](phase1_coordination/OVERVIEW.html)

Cross-device expert weight migration and tile sharing. HelpRequester detects hotspot →
posts `HelpRequest` → HelpProvider on another device claims via P2P CAS → host
`MemcpyMonitor` executes `cudaMemcpyPeerAsync` → provider starts stealing tiles.

**Key decisions made:**
- Help system uses P2P atomics for CAS (not host relay) — sub-microsecond claim latency.
- Bulk data (expert weights) moves via host DMA engine: GPU writes `HostMemcpyInstruction`,
  host executes, SM threads do not call CUDA APIs directly.
- `ExpertRouterMap` tracks which experts are live on which devices; providers update it
  after migration completes.

---

## Phase 2 — Registries

**Docs:** [phase2_registries/](phase2_registries/OVERVIEW.html)

`FuncType` dispatch table replaces hardcoded GEMM call in workers. `DirectiveType` dispatch
replaces hardcoded 2D tiling in `JobIssuer`. Adding a new kernel = `REGISTER_WORKER` macro.

---

## Phase 2.5 — IO Interface

**Docs:** [phase2p5_io_interface/](phase2p5_io_interface/OVERVIEW.html)

`DataFeeder` thread feeds `TokenInBuffer` ring; `MoveOut` thread drains `TokenOutBuffer`
ring into `ResultStore`. `ResultStore` maps `request_id → result` with condvar blocking
for `FetchResult`.

---

## Phase 3 — Pipeline Descriptor

**Docs:** [phase3_pipeline/](phase3_pipeline/OVERVIEW.html)

`PipelineDescriptor` (pinned-mapped, version-stamped) carries N `StageDirective` entries.
`HostCommandDecoder` (block 6) applies `SET_PIPELINE` / `UPDATE_DIRECTIVE` / `UPDATE_CONFIG`
commands from `HostCommandQueue`. `ScoreBoard` tracks per-stage completion with dependency
semantics: TileLocal / RowStripe / CrossStripe / FullBarrier.

**Key constraint:** contiguous non-`FullBarrier` run ≤ `MAX_BARRIER_FREE_DEPTH` (= 2).

---

## Phase 4 — Reactive Infrastructure

**Docs:** [phase4/GOVERNANCE.md](phase4/GOVERNANCE.html)

Bidirectional reactive system. Both directions are non-blocking to ongoing compute.

### Phase 4A — RuntimeConfig (Complete)

**Docs:** [phase4/phase4a/](phase4/phase4a/OVERVIEW.html)

Host→device direction. `RuntimeConfig` struct in HBM; `UPDATE_CONFIG` command flows through
`HostCommandQueue` → `HostCommandDecoder` writes field → `__threadfence_device()`. All
tunable GPU parameters (`hotspot_sb_threshold`, `nanosleep_*`, `omni_retry_limit`, etc.)
live here. `config.cuh` constants become default initializers only.

### Phase 4.5 — IPC Socket Service (Complete)

**Docs:** [phase4p5_ipc_socket/](phase4p5_ipc_socket/OVERVIEW.html)

TAPID as persistent service. `tapid start/stop/status/ping`. `IpcServer` accepts Unix Domain
Socket connections; dispatches to `HostScheduler`. Python `DaemonClient` (pure stdlib).
Verified: 9/9 E2E PASS on Node_H200 (2026-05-29).

### Phase 4B — CoordSystem (Complete — in-tree scope)

**Docs:** [phase4/phase4b/](phase4/phase4b/OVERVIEW.html)

Device→host/peer direction. Generalizes the `CoordRequester`/`CoordProvider` daemons
(formerly `HelpRequester`/`HelpProvider`) into dispatch-driven coordination. `ConditionDispatch`
keys what the requester detects; `FulfillPreClaimCheck`/`FulfillResourceAlloc` key the provider's
type-specific initiate; `ActionMonitor` executes host-side heavy actions (DMA etc.) delegated by
GPU instruction. All dispatch is explicit `switch` by `CoordType`/`ConditionType`.

Existing MoE expert sharing is ported onto `CoordType::ExpertShare` with identical
behavior. Future in-tree use cases (KV page migration, token reroute) can be added
without touching daemon structure. The developer-facing extension API for adding out-of-tree
registry entries is deferred to post-Phase 6; Phase 4B only establishes the compiled
dispatch surface and ports the existing behavior onto it.

---

## Phase 5 — Engine Building

**Docs:** [phase5_engine/GOVERNANCE.md](phase5_engine/GOVERNANCE.html)

Turn TAPID from dispatch infrastructure into a minimal single-node LLM inference engine.
Target: one transformer layer, one forward pass, real weights, stable output contract.

### Sub-phases

| Sub-phase | Name | Status |
|-----------|------|--------|
| 5.0 | Structural foundations (ModelConfig, WeightPool, runtime dims, secondary_input) | ◐ Not started |
| 5.1 | Func registry expansion (RMSNorm, SiLU/SwiGLU, RoPE, Gather) | ◐ Not started |
| 5.2 | Weight system (safetensors loader, adapter manifest, MoE placement) | ◐ Not started |
| 5.3 | Attention — FlashAttn kernel | ◐ Not started |
| 5.4 | End-to-end integration (smoke test + Python Model API) | ◐ Not started |
| 5.5 | Production extensions (KV cache, layer loop, residuals, decode loop) | — Deferred |
| 5.6 | Correctness + benchmark harness | — Deferred |

**Memory model:** compile-time constants in `config.cuh` are HBM capacity caps. `ModelConfig`
is the runtime partition map applied at model load. `WeightPool` is a bump allocator carving
the fixed weight HBM region into heterogeneous-shaped slots.

**Prototype scope:** `PROTO-SKIP` items (KV cache, layer loop, continuous batching, tokenizer,
quantization) are deferred but their extension paths are designed into prototype interfaces
(FlashAttn accepts `KVPageTable* pgt = nullptr`; `Job.secondary_input = nullptr`; etc.).

**Testbed:** DeepSeek-v2-lite (local, lightweight, MoE-shaped). TAPID core stays
architecture-neutral; DeepSeek adapter owns checkpoint-specific tensor names.

---

## Phase 6 — Distributed Transport (Deferred)

**Docs:** [phase6_distributed/](phase6_distributed/OVERVIEW.html)

Cross-node extension of the coordination system. NVSHMEM for control-plane signals;
GPUDirect RDMA for large weight migration; `NetworkProxyDaemon` block bridges SM threads
to UCX/RDMA host relay. HeartBeat + `ClusterRegistry` for node liveness.

Dependency: Phase 4B CoordSystem should be complete first — Phase 6 adds a new transport
strategy to the same coordination framework.

---

## Post-Phase 6 Continuation — Developer Extension APIs

After the core runtime, engine substrate, and distributed transport are stable, TAPID should
expose a build-time extension surface so developers can add modules without probing through
internal daemon code.

This is **not** runtime registration. GPUs cannot `dlopen`, and TAPID cannot insert new
kernel logic into a running persistent kernel. Extensions are source-level modules compiled
into a TAPID build, then selected at runtime through pre-compiled dispatch tables.

Planned extension surfaces:

| Surface | Purpose |
|---------|---------|
| `REGISTER_WORKER` | Add a compiled worker kernel selected by `FuncType` |
| `REGISTER_CONTROL` | Add a compiled JobIssuer tiling/scheduling directive selected by `DirectiveType` |
| `REGISTER_CONDITION` | Add a compiled device-side condition detector selected by `ConditionType` |
| `REGISTER_FULFILLMENT` | Add a compiled device-side coordination response selected by `CoordType` |
| `REGISTER_HOST_ACTION` | Add a compiled host-side action executor selected by `CoordType` |

The goal is packaging and boundaries: stable headers, registration macros, payload contracts,
examples, and tests that let an extension author add a module, rebuild TAPID, and use it
through existing runtime descriptors. It is deferred because the current demo only needs the
in-tree registries and `ExpertShare` port, not a polished third-party module system.

---

## Key Invariants (All Phases)

- Device state via `__constant__ DeviceConfig d_config` — no kernel arguments.
- Pinned-mapped buffers for host↔GPU shared state.
- `thread_scope_system` atomics on cross-device / host-visible flags.
- `thread_scope_device` atomics on block-local state.
- `__threadfence_system()` before any publish visible to host or peer GPUs.
- GPU code writes instructions; host executes DMA and CUDA API calls.
- `config.cuh` constants are capacity caps and defaults, never hot-path reads after init.
- All tunable GPU parameters via `RuntimeConfig`; all coordination via `CoordRequestQueue`.
- `ModelConfig` is sole source of runtime model dimensions; `WeightPool` is sole weight allocator.

---

## Node_H200 Build Reference

```
Node:    Node_H200 (misnamed; L20X sm_89, CUDA 13.0, 3× GPU used by N_DEVICES=3)
Path:    /root/jylong/GPU_Daemon
Build:   make <target> ARCH=sm_89
Targets: tapid  ipc-e2e  phase4-e2e  tapid_test  (default: tapid_test)
Devices: N_DEVICES=3; poll for 3 free GPUs before running
PATH:    /usr/local/cuda-13.0/bin first; /usr/local/cuda/bin if that symlink is present
```
