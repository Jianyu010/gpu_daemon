# TAPID — Statement of Work (4 persons × 6 months)

**Date:** 2026-06-08
**Audience:** technical reviewers (architects / senior engineers)
**Status:** design for review

> **tapid** — Topology-flexible Asynchronous Programming Infrastructure on Devices.
> This document defines the goal, architectural positioning, scope boundaries, API surface,
> and workload decomposition for the funded 6-month engagement. It treats the current TAPID
> (phases 0–4.5 complete, phase 5 planned) as the core and an unfinished demo.

---

## 0. Executive thesis (one paragraph)

TAPID is a **host–XPU co-execution runtime**: a persistent, device-resident inference service
that the host *coordinates with* rather than *drives*. The funded work turns the existing TAPID
demo into a **minimal full-depth inference engine** capable of running one real MoE model
(DeepSeek-V2-Lite) single-node, end-to-end, with output **verified against HuggingFace** and
**benchmarked against vLLM**. The headline result is a concrete demonstration of TAPID's
architectural differentiator — the device-initiated coordination channel — on **dynamic
expert-parallel load balancing (EPLB)** under skewed routing, a regime where the conventional
host-centric EPLB strategy degrades and TAPID's fast device→host reaction does not. The
deliverable is therefore **a validated architecture + frozen public API + reproducible
benchmark**, not a product and not a PyTorch/vLLM replacement.

---

## 1. The general problem

### 1.1 The host-centric control model

In the conventional accelerator programming model, the **host owns the control loop**. It
launches each kernel (or CUDA graph), owns every scheduling decision, manages memory, sizes
collectives, and admits/evicts work. The XPU is a **passive responder**: it executes what it is
told and goes *blind* between launches. All cross-device coordination and all reaction to
runtime conditions route back through a host synchronization point.

This model was adequate when workloads were **static and predictable** — a fixed dataflow graph,
known shapes, uniform per-step cost. It is increasingly a poor fit because modern model
architectures are **conditional**:

- **MoE** — which experts fire, and how many tokens each receives, is data-dependent per step.
- **Speculative decoding** — accept length varies per step.
- **Early-exit / mixture-of-depths** — tokens exit at different layers.
- **Variable-length generation + continuous batching** — the active set mutates every step.

Every conditional branch creates information **only the device knows mid-flight**, while the
resource that must react to it — memory management, DMA, collective sizing, queue admission,
expert placement — lives **on the host**. In the host-centric model that gap is bridged only by
a synchronization barrier: copy device state out, stall the pipeline, let the host decide, relaunch.

### 1.2 Why this is unbridgeable in the persistent-kernel regime

The gap becomes *structural* in the regime TAPID targets — **whole-loop-on-device** execution
(a persistent megakernel, or a CUDA-graph conditional `WHILE`-node loop launched once for an
entire multi-second generation). There, the host is genuinely locked out for the duration; it
cannot intervene within the launch. (Note: this argument applies specifically to
whole-loop-on-device; under graph-per-step the host re-enters between launches and TAPID adds
less — see `doc/grand_roadmap.md` §"The regime that makes the claim strong" for the honest
boundary.)

In this regime, recovering host-side coordination **without** reintroducing the per-step sync
the persistent kernel existed to remove requires a **device-initiated channel**: the device
pushes asynchronous, data-dependent signals to the host (or a peer) mid-kernel, with no barrier,
so compute keeps running while the host acts. This channel is the architectural primitive the
conventional model lacks. It is exactly what TAPID's `CoordSystem` (Phase 4B) provides.

### 1.3 What the channel buys (and what it does not)

The defensible value is three things, **none requiring same-iteration action** (per-kernel
runtime is sub-millisecond; host actions take tens of µs to ms — the reaction does not complete
within the iteration that produced the signal):

1. **Observe without a sync barrier.** The signal leaves the device with no copy+sync stall.
2. **Start slow actions early to overlap.** Detection-time signaling overlaps the action with
   subsequent compute instead of deferring it to the next host sync point.
3. **Compound over a long loop.** Decode is thousands of sequential steps; removing a per-step
   bubble compounds across the whole generation.

A use case fits only when the signal is **data-dependent** *and* the reaction needs a **host
resource**. EPLB under skewed routing satisfies both: the per-expert token counts are
data-dependent and known only on device; the reaction (migrate/replicate expert weights, resize
the all-to-all) needs host DMA and placement control.

---

## 2. TAPID's architectural positioning

### 2.1 It is not "a simplified PyTorch"

This framing must be avoided. PyTorch is a **tensor-algebra + autograd + eager op-dispatch
library** — a thing you write models *in*. TAPID has no autograd, no general tensor algebra, and
no user-defined dynamic graph. Positioning TAPID as "simplified PyTorch" invites the question
"why build a worse PyTorch?" and loses the argument.

### 2.2 Where TAPID actually sits

The inference stack, and what each layer owns:

| Layer | Owns | Representative systems |
|---|---|---|
| **Serving / scheduler** | request queue, continuous batching, KV block management, sampling policy | vLLM, TGI, TensorRT-LLM server |
| **Model definition / execution** | the op graph, `forward()`, dispatch to kernels | PyTorch (eager/compiled), JAX |
| **Kernel + launch + collective runtime** | kernel launches, streams, CUDA graphs, NCCL, the per-step host→device control loop | CUDA runtime, cuBLAS/cuDNN, FlashAttention, NCCL |
| Hardware / driver | | |

TAPID is **not any single row**. It cuts a vertical slice:

- It **replaces the bottom row's execution model** — one persistent `omni_entry` megakernel with
  on-device block dispatch, instead of launch-per-op / CUDA-graph-per-step / host-driven NCCL.
- It **ships its own op kernels** (GEMM, FlashAttn, RMSNorm, …) — overlapping PyTorch only at
  "where the kernels come from," not at "where the model is defined."
- Critically, it **annexes scheduling/coordination that conventionally lives in the serving
  scheduler** — continuous-batching admission, expert routing, EP load-balance and weight
  migration — pulling them **into the device or into a tight device↔host reactive loop**.

That third point is the whole thesis. **TAPID is lower than PyTorch and annexes responsibilities
that today live above PyTorch in the serving scheduler.** It is a *different cut through the
stack*, not a thinner version of any existing layer.

### 2.3 Canonical one-liner

> TAPID is a host–XPU **co-execution runtime**: it dissolves the host-centric, XPU-responding
> control model into a persistent device-resident service that the host coordinates with rather
> than drives.

### 2.4 What TAPID replaces, concretely

If one imagined swapping a stack to TAPID, it replaces: **the CUDA-graph/launch execution
machinery + the per-step host scheduling loop + the EP collective/coordination plane**, and
supplies its own kernels. It does **not** replace: the model-definition ergonomics of PyTorch
(TAPID's "model" is a declared pipeline of registered kernels + a weight manifest, not Python
`nn.Module` code), nor the request-level serving API (out of scope here).

---

## 3. Scope stance: *comparable*, not *pluggable*

A central scoping decision. "Verify TAPID against vLLM on a full model" can mean two different
things that pull in opposite directions.

### 3.1 What "pluggable into vLLM" would require

vLLM (V1) is structurally: `EngineCore` (scheduler + KV-cache block manager) → `Worker` /
`ModelRunner` (builds input tensors, runs `model.forward`, samples) → an `nn.Module` model using
PagedAttention custom ops, with KV tensors allocated *by vLLM* and passed via `attn_metadata`
(block tables + slot mapping).

Inserting TAPID means writing a custom `Worker`/`ModelRunner` whose `execute_model`:
1. receives vLLM's scheduled step (token ids, positions, **block tables, slot mapping**),
2. marshals it into TAPID's pinned-mapped input buffers + pipeline submission,
3. runs TAPID's attention **against vLLM's paged-KV layout** (requires a vLLM-block-table-compatible
   attention kernel inside TAPID; TAPID's own KV manager becomes redundant),
4. returns logits to vLLM's sampler.

### 3.2 Why pluggable suppresses the thesis

- **KV ownership conflict** — vLLM owns the KV blocks; TAPID's attention must adopt their layout.
- **Scheduling ownership conflict (decisive)** — vLLM's scheduler decides admission, preemption,
  and batch composition *every step* and tells TAPID exactly what to run. That places TAPID back
  in the **host-in-loop, graph-per-step regime** — precisely the regime where TAPID's own
  analysis says the device-initiated channel adds little, because the host is already in the loop
  every token. TAPID degrades to "a faster executor under someone else's scheduler."
- **The two target scenarios are scheduler-layer redesigns.** Aggressive layer-level re-batching
  and dynamic EPLB both require TAPID to *own* admission and routing. vLLM's scheduler owns
  exactly those. **You cannot demonstrate the thesis from inside vLLM's scheduler.**

**Conclusion: do not target pluggable-into-vLLM in this engagement.** It carries high integration
cost *and* suppresses the differentiator. It is named as **future interoperability work**, not
built.

### 3.3 The correct stance: comparable

"Verify against vLLM" decomposes into two separable needs, neither requiring plugging in:

| Need | Tool | Rationale |
|---|---|---|
| **Correctness** (output is *right*) | **HuggingFace `transformers` as an FP32 golden oracle**, compared per-layer | More diagnostic than final-text comparison; isolates kernel/routing bugs (= Phase 5.6-A). |
| **Performance** (output is *better/faster under the scenario*) | **vLLM as an external baseline** | Same model, same prompts; measure throughput/tail-latency on the EPLB scenario (= Phase 5.6-E). vLLM is the thing to beat, not embed in. |

This satisfies the "full inference, not a single layer, verifiable output" requirement: the demo
is a **full-depth forward + short decode on one real model**, validated against HF, benchmarked
against vLLM — while TAPID keeps its scheduler and the thesis stays intact.

---

## 4. Public API / ABI surface to freeze

A funded deliverable is a **stable, documented public contract**, so the architecture can be
evaluated and extended without reading internal daemon code. The engagement freezes the following
surfaces (extension authoring polish — third-party out-of-tree modules — remains post-engagement;
see `doc/grand_roadmap.md` §"Developer Extension APIs").

### 4.1 Model description surface (new in Phase 5)

The contract by which a model is expressed to TAPID, replacing ad-hoc constants:

- **`ModelConfig`** — runtime dimension partition map (`d_model`, `n_heads`, `d_head`, `d_ffn`,
  `n_layers`, `vocab_size`, `seq_len_max`, `norm_eps`). Sole source of runtime dims.
- **`WeightRole` / `WeightId` / `WeightSlot`** — generic weight identity (`QProj`, `Router`,
  `ExpertUp`, …) decoupled from EP placement identity; `{role, layer_idx, expert_id, shape,
  dtype, owner_device}`.
- **`TensorDesc`** + activation arena — named intermediate tensors `{slot, dtype, rows, cols,
  stride, role}`.
- **`DType`** — explicit source + resident dtype metadata (prototype may resident-convert to F32
  without erasing source).
- **Model adapter manifest** — checkpoint-name → generic-role mapping. The architecture-neutrality
  boundary: TAPID core never knows DeepSeek/LLaMA tensor names; adapters do.

### 4.2 Pipeline / dispatch surface (exists, extended)

- **`PipelineDescriptor` / `StageDirective`** — declared kernel order + per-stage tiling +
  `EmitOrder` + dependency class. Runtime-mutable without recompilation.
- **`FuncType` worker registry** (`REGISTER_WORKER`) and **`DirectiveType` control registry**
  (`REGISTER_CONTROL`) — compiled dispatch tables.
- **Multi-producer dependency encoding** (5.0-I.2) — generalizes the linear stage chain to a
  small *static* host-declared DAG (two source stages per two-input op). Frozen as ABI even
  though the predicate extension lands with the first real consumer.

### 4.3 Coordination surface (exists, the differentiator)

- **`CoordSystem` registry** — `CoordType` / `ConditionType` dispatch with
  `ConditionDispatch`, `FulfillPreClaimCheck`, `FulfillResourceAlloc`, and host-side
  `ActionMonitor`. The device-initiated channel's public extension points. Adding a new
  device-detected condition = one `ConditionType` case + one condition leaf (proven by the
  existing `ExpertShare` and `TestEcho` entries).

### 4.4 Host control + reactive surface (exists, extended)

- **`DaemonClient`** (IPC over UDS) — `set_pipeline`, `update_directive`, `update_config`,
  submit/fetch; and the planned `tapid.Model(checkpoint)` / `model.forward(token_ids)` wrapper.
- **`on_metric`** host-side observe-and-react callbacks (host-only logic; no GPU change).

**ABI invariant preserved:** `KernelParams` stays `uint32_t raw[4]`;
`static_assert(sizeof(StageDirective) == 20)` holds; new metadata uses reserved bytes or new
pinned-mapped structs, not hot-path ABI growth.

---

## 5. Workload decomposition

### 5.1 Two findings that set the cost structure

1. **The EPLB measurement harness already exists** as a simulator: `scripts/eplb_sim/` captures
   real DeepSeek-V2-Lite router traces (`sampler.py`), implements the greedy EPLB baseline
   (`eplb.py`), generates static/dynamic-topic batches (`scenarios.py`), and already simulates
   TAPID vs vLLM async-EPLB (`compare_tapid_eplb.py`, `tapid_sim.py`). The work is to swap the
   simulator for the real runtime, not to build the comparison.
2. **The device-side EPLB coordination is already built and extensible**:
   `coordinate_daemons.cu` (1120 LoC) contains the complete `CoordSystem`; adding a skew-aware
   trigger is one `ConditionType` case + one leaf.

**Therefore ~80% of the engagement is "finish the Phase 5 engine substrate so the existing EPLB
study becomes real and vLLM-verifiable."** The scenario itself is cheap; the engine is the cost.

### 5.2 Calibration

Anchors from the current codebase (phases 0–4.5 ≈ 6,100 LoC CUDA/C++ + 1,640 test):
real tiled GEMM kernel = 82 LoC; elementwise kernels 31–48 LoC; a daemon subsystem 600–1100 LoC.

### 5.3 Work packages (gap → LoC → difficulty)

| # | Work package | Gaps | New LoC (est.) | Difficulty / risk |
|---|---|---|---:|---|
| WP1 | **Structural substrate** | A,B,C,I,J,K,L,M,N | ~1,700 | **HIGH** — touches every kernel + `Job`/`StageDirective` + readiness predicate. 5.0-I.2 (multi-producer dep) is the structural risk. Front-loaded; blocks others. |
| WP2 | **Func kernels** | RMSNorm, SwiGLU, RoPE, Gather | ~300 | LOW–MED |
| WP3 | **Weight system (host)** | config parser, safetensors, adapter, MoE placement | ~800 | MED (BF16→F32 conversion) |
| WP4 | **FlashAttn** | D | ~500 | **HIGH** — research-grade kernel; online softmax + causal mask + runtime dims. Only real prototype blocker. |
| WP5 | **Integration + Python API** | 5.4-A/B/C | ~500 + debug | MED — DeepSeek adapter, smoke test, `tapid.Model`. |
| WP6 | **Full-depth decode (subset of 5.5)** | KV cache (A), layer loop (B), residual (C), decode loop (D), argmax | ~630 | MED–HIGH — KV VMM allocator (~300) is the chunk. Continuous batching (5.5-E) **excluded** → stretch. |
| WP7 | **Correctness + benchmark** | HF golden oracle, vLLM baseline, EPLB bench | ~600 | MED — adapts existing `eplb_sim`. |
| WP8 | **EPLB demo wiring** | new `ConditionType` + skew trigger + real-router → CoordSystem | ~200 | LOW — reuses built CoordSystem. |

**Total: ~5,200 LoC new** — comparable in magnitude to the entire existing runtime, but a larger
fraction is correctness-critical and HIGH-refactor-risk.

### 5.4 Person-month verdict

24 person-months is **aggressive but feasible** under strict scope: one model (DeepSeek-V2-Lite),
FP32-first, one scenario (EPLB), no continuous batching, single-node. Risk concentrates in three
places:
1. **WP1 multi-producer dependency + the refactor spine** — month-1 serial bottleneck.
2. **FlashAttn numerical correctness** (WP4).
3. **Full-depth numerical parity vs HF** — drift compounds over 27 layers.

### 5.5 Four-person workstream split

- **P1 — Substrate (WP1).** Lands the ABI-shaping items (5.0-A/B/C) in weeks 1–3 to unblock the
  others; then the descriptor/weight-pool/dependency-model spine.
- **P2 — Kernels (WP2 + WP4).** Func kernels early; FlashAttn as the long pole.
- **P3 — Weight system + integration (WP3 + WP5).** Safetensors loader, DeepSeek adapter, Python
  `Model` API.
- **P4 — Demo + evidence (WP7 + WP8).** Starts immediately against the existing simulator;
  migrates to the real runtime as WP1/WP5 land; owns the HF oracle and vLLM baseline.

### 5.6 Milestone timeline (indicative)

| Month | Milestone |
|---|---|
| 1 | WP1 ABI items frozen (5.0-A/B/C); kernels + weight loader + harness scaffolding start in parallel. |
| 2 | WP1 substrate complete; RMSNorm/SwiGLU/RoPE/Gather pass unit + HF-oracle checks; safetensors loads layer-0 weights. |
| 3 | FlashAttn passes correctness vs HF on one layer; single-layer forward pass E2E (5.4-A). |
| 4 | Layer loop + residual + KV cache; full-depth forward; `tapid.Model` API. |
| 5 | Short autoregressive decode on DeepSeek-V2-Lite; full-depth output matches HF within FP32 tolerance. |
| 6 | EPLB trigger wired to CoordSystem; EPLB benchmark vs vLLM baseline on real runtime; positioning whitepaper + reproducible results. |

### 5.7 Risk register

| Risk | Mitigation |
|---|---|
| WP1 slips → blocks all | Freeze ABI items (5.0-A/B/C) in weeks 1–3; keep 5.0-I.2 predicate extension deferrable behind a backward-compatible default. |
| FlashAttn correctness | Prototype against random weights before real weights; per-block reference checks; fall back to "chained + disable-help-on-softmax" (Gap D option 2) if fused FA2 slips. |
| Numerical drift over depth | HF per-layer oracle (5.6-A) from day one; FP32-first; lock tolerances before any lower-precision work. |
| EPLB demo under-impresses | De-risked by reuse: coordination built, simulator + baseline exist. Drive with synthetic skewed routing (5.6-D balanced/single-hotspot/multi-hotspot) so the regime is controllable. |
| Scope creep toward vLLM/continuous batching | Explicitly out of scope (§3, §6); named as next-phase. |

---

## 6. Two-scenario adaptations

The engagement builds a **general** runtime; the scenarios are downstream *adaptations* that the
general architecture makes easy. This ordering is deliberate — the value is the architecture, not
the point solutions.

### 6.1 Funded headline — dynamic EPLB under skewed routing

**Premise.** Under aggressive small/dynamic batching, the expert-trigger distribution is
dynamic and skewed; the conventional host-driven EPLB strategy (precomputed, periodic
rebalance) reacts too slowly and mis-places experts.

**TAPID adaptation.** The hotspot is a **data-dependent device-only signal** (per-expert token
counts); the reaction (migrate/replicate the hot expert's weights, resize the collective) needs a
**host resource** (DMA, placement). This is the canonical fit for the device-initiated channel —
and the mechanism already exists (`CoordType::ExpertShare`, Phase 1 + 4B). New work:
1. a skew-aware `ConditionType` (or reuse `ExpertHotspot`) driven by real router counts;
2. wire the existing `CoordSystem` migration to the real weight pool (WP8);
3. benchmark on the real runtime against vLLM's async-EPLB, reusing `eplb_sim` baselines (WP7).

**Demonstrable claim.** TAPID holds expert-load balance / utilization under skewed routing where
static EPLB degrades, *without* a per-step host sync — quantified as throughput / tail-latency /
helper-activation latency vs the vLLM baseline.

**Why de-risked.** Coordination machinery: built. Measurement harness + baseline: built (as
simulator). Skewed regime: controllable via synthetic routing without building continuous
batching.

### 6.2 Stretch / next-phase — layer-level continuous re-batching

**Premise (collaborating group's work).** Instead of static batches, form batches in a fixed
time window, send to the XPU, and **re-batch after every step** — sequences that finish a step
proceed without waiting for their original batch-mates.

**TAPID adaptation.** A natural manifestation of the device-initiated channel
(continuous-batching admission: EOS/step-boundary signal → host pops finished sequences, admits
queued prompts, edits the active set + page table — no CUDA-graph recapture, no shape-bucket
padding). **Requires continuous batching (5.5-E), built from scratch, plus integration with the
collaborating group's batcher** — hence stretch/next-phase, not funded headline. The engagement's
substrate (KV page table interface, secondary-input/dependency model, active-set descriptors)
is designed to leave this door open (see §4 and the 5.5-A/E architecture notes).

**Relationship to 6.1.** The re-batching regime is *what produces* the small skewed batches that
make 6.1 hard. Funding 6.1 with synthetic skew first means TAPID's EPLB answer is ready when the
re-batching work lands — the two compose.

---

## 7. Explicit non-goals (scope boundaries)

- **Not** a PyTorch replacement (no autograd, no general tensor algebra, no Python model authoring).
- **Not** a vLLM backend / not pluggable into vLLM's scheduler (§3) — vLLM is a *baseline*, named
  as future interop only.
- **Not** multi-node / distributed (Phase 6 deferred).
- **Not** quantization / GGUF / BF16 kernels (FP32-first; metadata kept, kernels deferred).
- **Not** continuous batching (5.5-E) — stretch with §6.2.
- **Not** multi-model / general HF auto-detection — one hand-written DeepSeek-V2-Lite adapter.
- **Not** a third-party out-of-tree extension SDK (post-engagement; in-tree registries only).

---

## 8. Definition of done

1. TAPID runs **DeepSeek-V2-Lite full-depth, single-node, end-to-end** (prefill + short decode).
2. Output **matches HuggingFace** per-layer within FP32 tolerance (golden oracle harness).
3. **Public API/ABI frozen and documented** (§4).
4. **Dynamic-EPLB benchmark vs vLLM** on the real runtime, reproducible, reusing `eplb_sim`.
5. **Positioning whitepaper** articulating §1–§3 with the benchmark as evidence.
