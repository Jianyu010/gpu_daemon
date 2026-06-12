# TAPID — Full-Project Work Breakdown (from zero)

**Purpose:** the canonical decomposition of the entire TAPID project as if built clean from
nothing — every work package, in true dependency order. **Tier order = dependency order, not a
serial execution schedule.** Execution runs as **four parallel lanes (G1–G4, §0.5) behind
dependency gates**: the ABI-freeze gate (WP1.1 + Tier 2, including WP2.8) unblocks all lanes;
each tier's demonstrable is a lane checkpoint, not a global barrier; Tier 15 is cross-cutting and
explicitly unordered; deliberate overlaps are marked in place (T1's "host-first, device-activate"
staging with T3; G4 starting day 1 against the simulator). A lane may not *integrate* against
another tier's contract before that contract's gate passes — that is the only ordering rule.
The closing section
("Clean order vs actual exploration") maps this ideal order onto the exploratory order TAPID was
actually built in, and states the lesson. Auditing which packages are already closed by existing
code is a **separate later job**; each WP carries a `built@` tag (actual TAPID phase where it
landed; `—` = not yet) to pre-stage that audit.

**Scope = the full vision:** single-node multi-GPU MoE LLM inference engine with a device-initiated
coordination channel, extensible to multi-node. Modules M0–M11 are defined in **Appendix A**
(architectural positioning + module map).

**Altitude rule (management note):** this document specifies, per WP, the **why, the what, the
goal/acceptance, and the frozen contracts** — and deliberately stops there. Implementation
strategy inside a WP boundary belongs to the owning engineer, reviewed at gate milestones
(contract tests + tier demonstrables), not pre-specified. **Tier 1 is the single full-depth
exemplar chapter** — it is the foundation that sets the no-refactor limit of the whole project,
and it shows the depth standard other WP owners should reach *within their own boundary*.
Recommendations inside WPs are labeled as such — defaults an engineer may overturn with a reason.

---

---

# PART 0 — PROJECT SCOPE (SOW digest)

*This part is the project's SOW — the standalone SOW document has been merged here and retired.
It reflects the locked decisions of this document (prefill-only demo, PagedHBM foundation,
attention family). Read this part to understand the whole before the piece-wise work packages.*

## 0.1 Thesis and funded outcome

TAPID is a **host–XPU co-execution runtime**: a persistent, device-resident inference service the
host *coordinates with* rather than *drives*. The funded engagement (4 persons × 6 months) turns
the existing TAPID demo into a **minimal full-depth inference engine** running one real MoE model
(DeepSeek-V2-Lite) single-node — **full-depth prefill** with logits **verified against HuggingFace**
and throughput **benchmarked against vLLM** — and demonstrates the architectural differentiator
(the device-initiated coordination channel) on **dynamic EPLB under skewed routing**. Deliverable:
a validated architecture + frozen public API + reproducible benchmark — not a product, not a
PyTorch/vLLM replacement.

## 0.2 The problem (why this architecture)

Conventionally the **host owns the control loop**: it launches every kernel/graph, makes every
scheduling decision; the XPU is a passive responder, blind between launches. Modern model
architectures are increasingly **conditional** (MoE routing, speculative decoding, early-exit,
variable-length generation): every conditional branch creates information **only the device knows
mid-flight**, while the reacting resource (memory, DMA, collective sizing, admission, placement)
lives on the host. In the whole-loop-on-device regime TAPID targets (persistent megakernel), that
gap is unbridgeable without a **device-initiated channel** — the device pushes data-dependent
signals mid-kernel with no sync barrier. The channel buys three things: observe without stalling,
start slow actions early to overlap, and compound the savings over thousands of decode steps. A
use case fits when the signal is data-dependent *and* the reaction needs a host resource — EPLB
under skewed routing is the canonical fit.

## 0.3 Positioning (one paragraph + pointer)

TAPID is **lower than PyTorch and annexes responsibilities that today live above PyTorch in the
serving scheduler** — admission, expert routing, EP load-balance — pulling them into the device or
a tight device↔host reactive loop. It is a deep-and-narrow vertical slice, not a thinner version
of any layer: owns the execution runtime (persistent `omni_entry` replaces launch/stream/
graph-replay/host-NCCL), ships its own kernels under a worker contract (block-scoped,
tile-independent — stock FlashAttention/cuBLAS are unlinkable), and replaces model-definition code
with a declarative spec (PipelineDescriptor + weight manifest; no autograd, no compiler). Nearest
neighbor: auto-megakernel compilers (Mirage/MPK) — they compile a *static* fused kernel; TAPID
stays *dynamically schedulable and reactively coordinated*, which is exactly what makes the EPLB
demo expressible. Full layer-by-layer table: Appendix A.1.

## 0.4 Scope stance: comparable, not pluggable

Plugging TAPID under vLLM's scheduler would hand admission/batching/KV ownership back to a
per-step host loop — the regime where the device-initiated channel adds least — and both target
scenarios are scheduler-layer redesigns vLLM's scheduler already owns. **You cannot demonstrate
the thesis from inside vLLM's scheduler.** Instead: **HuggingFace = correctness oracle**
(per-layer FP32 comparison), **vLLM = external performance baseline** (same model, same prompts).
vLLM interop is named future work, not built.

## 0.5 Per-functional-group scope (4 workstreams × tiers)

| Group | Owns (tiers) | Core deliverables | Long pole / risk |
|---|---|---|---|
| **G1 Foundation** (likely the architect) | T1 PagedHBM + T2 descriptors | page pool, region sliders, ABI freeze gate (WP1.1), ModelConfig/WeightPool/TensorDesc | epoch/shrink protocol (deferred to grow-only v1); blocks everyone until WP1.1 passes |
| **G2 Kernels** | T10 | runtime-dim GEMM, norms, SwiGLU, RoPE, **attention family** (MLA via decompression first), **MoE routing kernels** | attention correctness — research-grade; MoE kernels touch scheduling |
| **G3 Host & lifecycle** | T11 + T5/T8 deltas + T12 client | config/safetensors/adapter, PlanBuilder, **LoadModel** (made real by T1), tokenizer boundary, Python API | full-depth integration debug |
| **G4 Demo & evidence** | T13 + T9 deltas + WP15.6 | HF oracle, benchmarks, vLLM baseline, **BufferLease** + EPLB wiring, CI | starts day 1 against eplb_sim; migrates to real runtime as G1–G3 land |

Cost structure (two findings): the EPLB measurement harness already exists as a trustworthy
simulator (`scripts/eplb_sim/`), and the device-side coordination (CoordSystem) is already built
and extensible — so **~80% of the engagement is finishing the engine substrate**; the headline
scenario itself is cheap (one `ConditionType` + wiring). Total new code ≈ 5,000–5,500 LoC
(calibrated against the existing ~6,100-LoC runtime); **24 PM is aggressive but feasible** under
strict scope. Dropping decode/KV (prefill-only demo) and adding PagedHBM v1 is roughly
effort-neutral. Risk concentrates in: T1 freeze gate slipping (blocks all), attention numerical
correctness, and full-depth drift vs HF (~27 layers).

**Indicative milestones:** M1 ABI gate passes, T1 host-side + kernel scaffolding parallel ·
M2 T1 E2E (paged GEMM, reload without relaunch); basic kernels green vs oracle · M3 attention
path-1 green; single-layer prefill E2E · M4 MoE routing + layer loop; full-depth prefill ·
M5 full-depth logits match HF; LoadModel cycle; BufferLease measured · M6 EPLB benchmark vs vLLM;
whitepaper + reproducible evidence pack.

## 0.6 Two scenario adaptations (the value story)

The engagement builds a **general** runtime; the scenarios are downstream adaptations the
architecture makes cheap. **Funded headline — dynamic EPLB under skewed routing:** per-expert
token counts are a device-only signal; the reaction (weight migration/replication) needs host
DMA + placement — canonical channel fit, mechanism already built (`ExpertShare`), demo =
skew-aware trigger + real router counts + benchmark vs vLLM async-EPLB. **Stretch / next phase —
layer-level continuous re-batching** (collaborating group): requires continuous batching +
cross-group integration; the substrate (KV page-table interface, dependency model, BatchContext)
deliberately leaves this door open. The re-batching regime is what *produces* the small skewed
batches that make EPLB hard — the two compose.

## 0.7 Definition of done (reconciled)

1. DeepSeek-V2-Lite **full-depth prefill**, single-node, end-to-end on the real runtime.
2. Logits **match HuggingFace** per-layer within FP32 tolerance (golden-oracle harness).
3. **Public API/ABI frozen and documented** (model description, pipeline/dispatch, coordination,
   host control surfaces).
4. **Dynamic-EPLB benchmark vs vLLM**, reproducible from a pinned environment, reusing eplb_sim.
5. **Positioning whitepaper** with the benchmark as evidence.

## 0.8 Non-goals

Not a PyTorch replacement (no autograd/tensor algebra/Python authoring) · not pluggable into
vLLM (baseline only) · no multi-node (Phase 6 headroom only — transport tier under CoordSystem,
see Tier 14) · no quantization/GGUF/BF16 kernels (FP32-first, metadata kept) · no decode /
KV cache / continuous batching in the funded demo (prefill-only; "always-prefill" fallback noted)
· one hand-written DSv2-Lite adapter (no HF auto-detection) · no out-of-tree extension SDK.

---

---

# FOUNDATION BLOCK (Tiers 0–2)

*Everything here is either a convention, a memory substrate, or a frozen struct signature.
The ABI-freeze gate = WP1.1 + Tier 2 jointly reviewed. After this block, four engineers can
work in parallel behind stable contracts.*

---

## Tier 0 — Platform Foundations

**WP0.1 Build system & target** `[infra · @Phase0]`
- **Why:** nothing can be verified until `make` produces a runnable binary; the build is the
  harness for every later task. A skeleton, not a frozen artifact — it grows a line per new file.
- **What:** Makefile, `ARCH=sm_89`, CUDA toolchain selection, `tapid` + test targets, multi-GPU
  availability poll.
- **Goal:** day-1 compile→run→test loop; adding a source file is a one-line change.

**WP0.2 Device state model** `[M0/core · @Phase0]`
- **Why:** TAPID's entire host↔device communication rests on three conventions; if they are not
  uniform from the first line, every later module invents its own and they cannot interoperate.
- **What:** (a) all device state via `__constant__ DeviceConfig d_config` — no kernel arguments
  for shared pointers; (b) pinned-mapped buffer primitive (`cudaHostAllocMapped`, UVA device-pointer
  identity); (c) atomic/fence rules — `thread_scope_system` cross-boundary, `thread_scope_device`
  block-local, `__threadfence_system()` before any publish visible outside the device.
- **Goal:** the three rules documented + a minimal compiled example exercising each.

**WP0.3 State-machine buffer pattern** `[M0/core · @Phase0]`
- **Why:** TAPID has exactly one communication mechanism — a shared struct whose `status` field
  is a state machine. Queues, scoreboards, command channels, coordination slots are all instances.
  One pattern to verify once, reuse everywhere.
- **What:** producer writes fields → fence → release-store status; consumer acquire-loads status →
  reads fields. Template + reference implementation.
- **Goal:** pattern proven by a host↔device ping-pong test; all later structs cite it.

**WP0.4 Test infrastructure** `[infra · @Phase0–4 organically]`
- **Why:** device daemons cannot be unit-tested like host code; testability must be *designed*
  (injectable state, dedicated contract runners), or the only test becomes "run the whole system."
- **What:** standalone-workload convention — each tier ships device-side contract tests compiled
  into dedicated runners (the `phase3_contracts.cu` style) plus an E2E runner; daemons drivable by
  injected state (the `CoordType::TestEcho` pattern).
- **Goal:** every tier's demonstrable is an executable target, not a manual procedure.

**Tier demonstrable:** host writes a pinned-mapped flag; a trivial kernel observes it post-fence;
contract-runner skeleton builds and passes.

---

## Tier 1 — Memory Foundation: PagedHBM  ★ full-depth chapter

> **Mission:** every byte of HBM-scale memory in TAPID is a page in one per-device pool, grouped
> into logical regions whose sizes are **runtime sliders**. No HBM-scale compile-time constants.
> This is the tier that sets the flexibility ceiling of the entire project: relaunch-free
> `LoadModel`, runtime-dialable batch/buffer sizes, and device-speed buffer leasing all become
> *mechanically possible here* — or nowhere. One engineer owns this tier end-to-end (~2 PM).

### Settled design decisions (rationale recorded; these are decisions, not recommendations)

1. **Software paging over a startup slab — not CUDA VMM.** One mega-`cudaMalloc` per device at
   `tapid start` (≈ all usable HBM, never freed), carved arithmetically into pages. Rationale:
   the page table must be **device-manipulable** (a table entry is plain memory; a device CAS is
   a remap, ns–µs). CUDA VMM's translation table is the hardware MMU page table — invisible and
   untouchable from device code; remapping is a host driver call (µs–ms). VMM therefore cannot
   serve the fast loop at all. A slab + software table delivers all required flexibility with
   fewer moving parts. **VMM is kept open as a v2 backing option** (physical defrag, lazy commit,
   per-region peer-access grants) by one discipline: the table stores **page indices, not raw
   pointers** — what an index resolves to may change without touching consumers.
2. **Two-loop control split.** *Slow loop (host, epochs):* total pool carve, region
   re-proportioning at safe points, model load/unload. *Fast loop (device, per-step):* exact-fit
   page **assignment** from already-provisioned regions (leases, ring cursors) — pure device-side
   bookkeeping, no driver calls. The device can never map/unmap physical memory; it can only
   re-assign what the slow loop has provisioned. This split is the honest answer to "in-flight
   elasticity": capacity moves at epoch speed, assignment moves at device speed.
3. **`PAGE_SIZE` is a launch-time constant** (set at `tapid start`), not compile-time.
   *Recommendation:* default 2 MB (matches VMM granularity for v2 compatibility; table stays
   small — ~70k entries on a 140 GB device); revisit only if eplb_sim traces show routed blocks
   ≪ 2 MB.
4. **Authoritative table + region metadata live in HBM**, not pinned DRAM. GPU reads of
   pinned-mapped memory cross PCIe uncached on every access — lethal on a hot path. Host edits
   flow through `HostCommandQueue` → decoder daemon → fence (the established `RuntimeConfig`
   pattern). A pinned-mapped *mirror* exists for host observability only.
5. **Workers never walk tables.** JobIssuer (device daemon) resolves logical refs → physical
   pointers **at job-build time**; `Job` carries raw pointers. Per-job translation cost, zero
   per-element cost. (Same pattern JobIssuer already uses for weight slots.)
6. **Rule of constants:** compile-time = kernel tile geometry + meta-struct capacities
   (`MAX_REGIONS`, queue slots). Launch-time = `PAGE_SIZE`, slab size. Runtime = everything
   HBM-scale (region sizes, batch capacity, model dimensions).

### Work packages (build order)

**WP1.1 ABI structs — the freeze gate** `[M0 · —]`
- **Why:** these signatures are read by every module forever; a field change after Tier 3 is a
  cross-cutting refactor. This is the single highest-leverage review in the project.
- **What:** `RegionDesc{region_id, policy, extents[], cursor, epoch, version}`; page-table layout
  (index-based); region-id enum (weights | arena | routed | swap | reserved); meta-capacities;
  ABI version stamp. Reserved bytes in every struct (additive-change insurance).
- **Contract with Tier 2:** `WeightSlot`/`TensorDesc` reference `(region_id, region_offset)` from
  day one — **joint signature review with the Tier 2 owner is the gate**; nothing else in Tier 1
  or 2 is coded before it passes.
- **Goal/acceptance:** signed-off header, version-stamped, with `static_assert` size locks.

**WP1.2 Page pool core** `[M0 · —]`
- **Why:** the physical substrate everything above assumes.
- **What:** per-device slab allocation at `tapid start`; page math (`phys = slab_base + idx ×
  PAGE_SIZE`); free-page accounting; startup carve into default regions from launch config.
- **Goal/acceptance:** host unit tests — carve arithmetic, accounting exactness, full-slab
  coverage (no page unaccounted).

**WP1.3 Per-region logical allocators** `[M0 · —]`
- **Why:** different lifetimes need different allocator semantics; choosing per-region policies
  *here* is what keeps fragmentation impossible by construction.
- **What:** **bump** (weights — contiguous extents, reset only at model unload); **ring** (arena —
  reset per step; routed buffers — reset per layer, uniform lease lifetimes make a free-list
  unnecessary); **slot** (swap region). Device-side atomic implementations + host-side views.
  `AllocContiguous(n_pages)` guarantee for tensors needing plain strides.
- *Recommendation:* regions = **extent lists**, not single contiguous runs (a single-run design
  recreates fragmentation one level up: growing region A would need pages *adjacent* to it).
  Weights allocator places each tensor within one extent; extents are large, tensors fit.
- **Goal/acceptance:** device contract tests — allocator atomics under multi-block contention;
  ring reset O(1); bump never splits a tensor across extents.

**WP1.4 Resolution layer** `[M0/M1 · —]`
- **Why:** keeps paging invisible to kernels — the property that lets all of Tier 10's kernels be
  written page-unaware.
- **What:** JobIssuer-side helpers: `(region_id, offset)` → physical pointer at job build;
  integration points for `WeightSlot`/`TensorDesc` lookups.
- **Goal/acceptance:** a job built from paged references executes a kernel reading/writing the
  right physical pages (contract test with poisoned neighbors).

**WP1.5 Slider protocol (region re-proportioning)** `[M0/M3 · —]`
- **Why:** this is what makes region sizes *runtime sliders* rather than a startup carve — and
  what makes `LoadModel` (Tier 11) real rather than a relaunch in disguise.
- **What:** new `HostCommandType::UpdateRegion` (command set grows 3→4); **grow** = claim free
  pages, allowed anytime; **shrink** = only at region-specific safe points (arena: step boundary;
  routed: layer boundary; weights: model unload), enforced by epoch fencing on the device side.
- **Staging note:** v1 ships **grow-anytime + shrink-at-model-unload only**; mid-serving shrink
  arrives once the epoch protocol is hardened (the only genuinely risky item in this tier —
  see risk register).
- **Goal/acceptance:** re-proportion weights↔arena between two fake-model loads without process
  restart; epoch fence contract test (no in-flight job touches a shrinking region).

**WP1.6 Lease primitive** `[M0/M4 · —]`
- **Why:** the device-speed allocation hook that Tier 9's `BufferLease` rendezvous (exact-fit MoE
  routed buffers) will call. Providing the *primitive* here keeps the *protocol* (handshake,
  backpressure) cleanly in the coordination tier.
- **What:** per-layer ring alloc/reset over the routed region, callable from device daemons;
  returns page extents ("VA book" entries).
- **Goal/acceptance:** contract test — concurrent leases from n requesters, bulk reset at layer
  boundary, zero leakage across layers.

**WP1.7 Observability + invariants** `[M0 · —]`
- **Why:** machine-checked invariants are what replace supervision — they make violations loud at
  test time instead of silently corrupting HBM.
- **What:** page-accounting counters host-visible via the pinned mirror; **leak invariant: every
  page ∈ free ∪ exactly-one-region** as a checkable predicate; debug poison on reset; version
  stamps on every published struct.
- **Goal/acceptance:** leak detector runs green after every contract/E2E test in CI.

**WP1.8 Tier tests** `[infra · —]`
- **What:** host unit (carve/slider arithmetic), device contract (atomics, fences, epochs), and
  the tier E2E.
- **Tier demonstrable (= WP1.8 E2E):** load weights into the weights region → run a GEMM from
  paged memory → re-proportion regions → load a *bigger* fake model — **no relaunch, no
  recompile.**

### Execution staging (resolves the apparent circularity)

Device-side pieces (atomic allocators, `UpdateRegion` decode, JobIssuer resolution) cannot
*execute* before Tier 3's kernel skeleton exists. No circular dependency: this tier delivers in
two stages — **(a)** frozen ABI structs + host-side implementations, fully host-unit-testable with
zero kernels; **(b)** device-side libraries that activate the moment Tier 3's skeleton runs. One
owner throughout ("host-first, device-activate"). Realistic staffing: the Tier 1 engineer codes
host-side while a second engineer stands up Tier 3 in parallel behind the frozen WP1.1 ABI.

### Risk register (tier-local)

| Risk | Mitigation |
|---|---|
| Shrink/quiesce correctness (the one scary item) | v1 grow-only + shrink-at-unload; epoch protocol hardened before mid-serving shrink |
| ABI churn if WP1.1 designed solo | joint WP1.1 + Tier 2 review is a hard gate; nothing coded before it |
| Allocator contention | bounded by design — requesters ≈ n_GPUs; ring resets are bulk O(1) |
| Pinned-mirror misuse on hot path | rule 4 above + contract test asserting no device hot-path read of mirror |

### Effort

~1,700 LoC (structs+pool+allocators ~600 · sliders+decoder ~300 · resolution ~300 · tests ~500)
≈ **2 PM** one engineer, calibrated against existing daemon subsystems (600–1100 LoC each).
Partially self-funding: the old fixed-region WeightPool plan shrinks to a thin Tier 2 client.

---

## Tier 2 — Model Memory Descriptors

*The naming/description layer over Tier 1: what data exists, where it lives, what shape it has.
All structs here freeze at the WP1.1 joint gate. In the actual build this tier was deferred to
Phase 5 — the single most expensive sequencing mistake (see closing lesson).*

**WP2.1 ModelConfig (runtime dims)** `[M0 · @Phase5]`
- **Why:** kernels hardcoding `EXPERT_DIM_*` means recompiling per model — the antithesis of a
  persistent service. One struct must be the sole source of runtime dimensions.
- **What:** `d_model, n_heads, d_head, d_ffn, n_layers, vocab_size, seq_len_max, norm_eps` + MoE
  metadata (n_experts, top-k, shared experts) + **attention-variant descriptor** (`n_kv_heads`,
  `kv_lora_rank`, `qk_rope_dim`, `qk_nope_dim`) so MHA/GQA/MLA are model data, not kernel forks.
- **Goal:** no dimension literal in any kernel after Tier 10; model load rejects configs exceeding
  capacity caps.

**WP2.2 WeightPool** `[M0 · @Phase5]`
- **Why:** real model weights are heterogeneous (176 MB FFN matrices to 16 KB norm vectors);
  uniform-slot storage cannot represent them.
- **What:** bump allocator **as a client of Tier 1's weights region**; `WeightSlot{region_offset,
  rows, cols, dtype}`; no mid-inference free; reset at model unload.
- **Goal:** heterogeneous shapes load + resolve; routing identity (`expert`) and memory placement
  (`weight_slot_id`) are distinct concepts.

**WP2.3 TensorDesc + activation arena** `[M0 · @Phase5]`
- **Why:** a transformer graph has many named intermediates (hidden, Q/K/V, gate/up, logits);
  without descriptors every op smuggles meaning through buffer order and implicit shapes.
- **What:** `TensorDesc{slot, dtype, rows, cols, stride, role}` over the arena region (ring,
  per-step reset). Static graph description — not a dynamic graph runtime.
- **Goal:** the prototype graph is explicit; adding an op = adding a descriptor, not re-deriving
  conventions.

**WP2.4 WeightRole / WeightId + stage binding** `[M0 · @Phase5]`
- **Why:** `expert` id is a placement/coordination concept, too narrow for model identity
  (embeddings, projections, norms, router weights).
- **What:** `WeightRole` enum (TokEmbed, Q/K/V/OProj, Router, ExpertGate/Up/Down, DenseGate/Up/Down,
  RmsNorm, LmHead) + `WeightMeta{role, layer_idx, expert_id, shape, dtype, owner_device}`; stages
  bind weights by explicit reference, not by `job->expert` convention.
- **Goal:** math identity and EP placement identity fully decoupled; adapters map checkpoint names
  to roles, core never sees names.

**WP2.5 DType policy** `[M0 · @Phase5]`
- **Why:** checkpoints ship BF16/FP16; quantized formats need metadata. Erasing source dtype at
  load forecloses future kernels.
- **What:** `DType` enum on model/tensor/weight metadata; prototype may resident-convert BF16→F32
  but records both source and resident dtype.
- **Goal:** dtype always recoverable from metadata; conversion is policy, not information loss.

**WP2.6 BatchContext (static batching metadata)** `[M0 · @Phase4-partial: struct+plumbing exist, kept zeroed]`
- **Why:** shape ABI assuming a single `[seq, hidden]` matrix forever makes batching an ABI
  rewrite later. (Restored after review — was Gap 5.0-H.)
- **What:** `batch_size`, `seq_lens[]`, per-sequence row offsets + status. Implement `batch=1`
  first; with Tier 1, batch capacity is a runtime slider over arena backing.
- **Goal:** batch>1 later = filling fields that already exist, not changing signatures.

**WP2.7 Connector struct freeze (token buffers)** `[M0↔M6 ABI · @Phase2.5]`
- **Why:** token buffers are the host↔device data ABI — both sides build against them; they
  belong to the foundation, not to either side's tier.
- **What:** `TokenInBuffer`/`TokenOutBuffer` ring struct definitions (state-machine pattern,
  WP0.3); the threads that *use* them live in Tier 5.
- **Goal:** Tier 3 (device) and Tier 5 (host) develop against the same frozen header in parallel.

**WP2.8 Remaining connector signature freeze** `[all-module ABI · —]`
- **Why:** per the module map's one sequencing rule, *every* shared connector must freeze before
  lanes parallelize — not only the memory structs (WP1.1) and token buffers (WP2.7). Without this
  WP, `Job`/queue/command/coordination signatures would implicitly freeze in their home tiers,
  recreating the exact cross-cutting refactor risk this foundation block exists to remove.
- **What:** signatures (not implementations) for `Job`/`JobQueue`, `ScoreBoard`,
  `HostCommandQueue` + command payloads, `CoordRequestQueue`/grant structs,
  `PipelineDescriptor`/`StageDirective`, `RuntimeConfig`, and the IPC message header. Reserved
  bytes + version stamp in each. Implementations land in their home tiers (T3/T6/T7/T8/T9)
  against these frozen headers.
- **Goal/acceptance:** one signed-off connector header set at the foundation gate; `static_assert`
  size locks; any later field addition must use reserved space or bump the ABI version.

**Tier demonstrable:** a GEMM on a non-square, runtime-dimensioned weight slot in paged memory
matches a CPU reference; descriptor round-trip (host writes, device reads) verified.

---

---

# EXECUTION BLOCK (Tiers 3–15)

---

## Tier 3 — Single-Device Compute Core

**WP3.1 Persistent megakernel + block dispatch** `[M1 · @Phase0]`
- **Why:** the execution form replacing launch-per-op: one launch, blocks permanently specialized,
  scheduling becomes memory writes instead of kernel launches.
- **What:** `omni_entry` persistent kernel (plain launch — no grid-wide sync used, cooperative
  launch unnecessary); `blockIdx.x` → permanent role; daemon vs worker partition; never exits.
- **Goal:** kernel up, all roles entered, clean shutdown path proven.

**WP3.2 Worker loop** `[M1 · @Phase0]`
- **Why:** the compute primitive; its simplicity (no inter-worker comms) is what makes tiles
  migratable later.
- **What:** one worker = one block; dequeue → compute → atomic complete; per-worker `JobQueue`.
- **Goal:** worker-occupancy on saturated synthetic load ≥ threshold locked at first
  `pipeline_bench` baseline (T13 rule); zero cross-worker dependencies by construction.

**WP3.3 JobIssuer + Job/JobQueue** `[M1 · @Phase0]`
- **Why:** the on-device scheduler — the first half of the "annexed scheduler" thesis.
- **What:** tile decomposition → per-tile `Job`s → enqueue round-robin; consumes WP1.4 resolution.
- **Goal:** issue rate ≥ aggregate worker dequeue rate on saturated load (no worker starved by
  the issuer — `pipeline_bench` measures both); job-build resolution adds no measurable issue-rate
  regression vs raw-pointer jobs (A/B in the same bench).

**WP3.4 ScoreBoard + ScoreBoardWatcher** `[M1 · @Phase0]`
- **Why:** completion must be observable without host polling compute state — the scoreboard is
  the single source of batch-done truth.
- **What:** per-batch counters; watcher recycles buffers, zeros inputs, publishes completion.
- **Goal:** completion detected exactly once per batch; buffers recycled without races.

**WP3.5 First compute kernel (GEMM)** `[M2 · @Phase0]`
- **Why:** proves the worker contract (block-scoped, tile-independent) with a real kernel.
- **What:** tiled shared-memory GEMM under the contract.
- **Goal:** correct vs CPU reference; tile-independence verified (any worker, any tile).

**Tier demonstrable:** one GEMM runs persistently end-to-end; host observes completion via
scoreboard. *(Activates Tier 1's device-side stage (b).)*

---

## Tier 4 — Dispatch Generality

**WP4.1 FuncType worker registry** `[M2 · @Phase2]`
- **Why:** new kernels must be registry entries, not daemon edits — this is what makes Tier 10 a
  parallel per-kernel workstream.
- **What:** `FuncType` enum + `WorkerDispatch` switch; workers select by `job.func_type`.
  (`REGISTER_WORKER` is today a documentation macro over the switch; a real macro is WP15.5.)
- **Goal:** adding a kernel touches only the dispatch table + its own file.

**WP4.2 DirectiveType control registry** `[M1 · @Phase2]`
- **Why:** tiling strategy is scheduling policy, selectable per stage — not hardcoded geometry.
- **What:** `ControlDispatch` switch in JobIssuer; strategy chosen by `DirectiveType`.
- **Goal:** swap tiling without touching issuer logic.

**Tier demonstrable:** swap GEMM → second kernel via job metadata only; no daemon change.

---

## Tier 5 — Host Data Plane & IO

**WP5.1 DataFeeder thread** `[M6 · @Phase2.5]`
- **Why:** the host half of the token pipeline; later the EP-routing consumer (`ExpertRouterMap`).
- **What:** feeds `TokenInBuffer` rings (structs frozen in WP2.7); device-pick by router map later.
- **Goal:** sustained feed without starving JobIssuer.

**WP5.2 ResultStore + collector** `[M6 · @Phase2.5]`
- **Why:** callers need blocking fetch-by-id semantics over an async pipeline.
- **What:** `request_id → result` map, condvar-blocking `FetchResult`; MoveOut drains
  `TokenOutBuffer`.
- **Goal:** correct result per request id under concurrent submission.

**Tier demonstrable:** host submits input, blocks, receives correct result by request id.

---

## Tier 6 — Multi-Stage Pipeline

**WP6.1 PipelineDescriptor + StageDirective** `[M3 · @Phase3]`
- **Why:** the declarative "model" — the structure that replaces model-definition code.
- **What:** pinned-mapped, version-stamped N-stage descriptor; per-stage tiling + dependency class.
- **Goal:** pipeline shape changes at runtime, no recompile.

**WP6.2 Stripe scoreboard + dependency classes** `[M1 · @Phase3]`
- **Why:** chained stages must overlap at stripe granularity, not serialize at full barriers.
- **What:** `StageDependency{TileLocal, RowStripe, CrossStripe, FullBarrier}`; per-stage row/col
  counters; parked-job promotion on producer-stripe completion.
- **Goal:** cross-stage overlap measured > full-barrier baseline.

**WP6.3 Emission-order policy** `[M1 · @Phase5-plan]`
- **Why:** producer tile *order* biases how soon downstream stripes unblock — free critical-path
  shortening.
- **What:** `EmitOrder` tag per stage (row-major if output is a left operand downstream; col-major
  if right).
- **Goal:** measurable cross-stage latency reduction on chained GEMMs.

**WP6.4 Multi-producer dependency** `[M1 · @Phase5-plan]`
- **Why:** two-input ops (`S=Q·Kᵀ`, SwiGLU, residual) have operands from *two different* producer
  stages; a linear `stage_idx−1` chain cannot express that.
- **What:** second source-stage index per job; readiness ANDs both producers, each on its own
  axis; `UINT8_MAX` = linear default (backward compatible).
- **Goal:** two-input stage runs correctly with no over-synchronization (no FullBarrier fallback).

**Tier demonstrable:** GEMM→GEMM→GEMM chain + one two-input stage, correct, no deadlock.

---

## Tier 7 — Dynamic Reconfiguration (host→device reactive)

**WP7.1 HostCommandQueue + HostCommandDecoder** `[M3 · @Phase3]`
- **Why:** the single host→device control channel; everything the host changes at runtime flows
  through it (including Tier 1's `UpdateRegion`).
- **What:** one decoder daemon; command types `SetPipeline`, `UpdateDirective`, `UpdateConfig`
  (+ `UpdateRegion` from WP1.5 = 4 total). Atomic apply + fence.
- **Goal:** commands apply without pausing compute.

**WP7.2 RuntimeConfig** `[M3 · @Phase4A]`
- **Why:** tunables (thresholds, poll delays, retry limits) must be runtime knobs; compile-time
  constants become defaults only.
- **What:** HBM-resident struct; hot path reads HBM only (no PCIe crossing).
- **Goal:** change a threshold live; behavior shifts without relaunch.

**Tier demonstrable:** reorder pipeline + retune a threshold at runtime; effects observed live.

---

## Tier 8 — Service Layer

**WP8.1 IPC server (UDS)** `[M7 · @Phase4.5]`
- **Why:** TAPID is a service; users connect to a running daemon, not link a library.
- **What:** `IpcServer` over Unix domain sockets → `HostScheduler` dispatch.
- **Goal:** concurrent clients served; protocol version-checked (WP15.1).

**WP8.2 HostScheduler + service lifecycle** `[M7 · @Phase4.5]`
- **Why:** one owner for command serialization and `tapid start/stop/status/ping`.
- **What:** command marshaling to `HostCommandQueue`; clean start/stop (no leaked HBM, no zombie
  kernel).
- **Goal:** stop→start cycle leaves the device clean (WP15.4 hooks).

**WP8.3 Python DaemonClient** `[M8 · @Phase4.5]`
- **Why:** the user-facing surface; pure stdlib so adoption has zero dependency cost.
- **What:** connect, submit/fetch, `set_pipeline`, `update_config`, `update_region`, `on_metric`.
- **Goal:** remote Python session drives a full job round-trip.

**Tier demonstrable:** `tapid start`; Python client submits and fetches across the socket.

---

## Tier 9 — Multi-Device & Device-Initiated Coordination  ★ the thesis

**WP9.1 DeviceAgent (per-GPU runtime owner)** `[M5 · @Phase1]`
- **Why:** every per-device resource (context, streams, allocations, kernel launch, shutdown)
  needs exactly one owner, or lifecycle bugs multiply by GPU count.
- **What:** `DeviceAgent[i]`: device selection, slab + buffer allocation (hosts Tier 1's pool),
  MoveIn/MoveOut, command queues, `ActionMonitor`, clean shutdown.
- **Goal:** N-GPU bring-up/teardown symmetric and leak-free.

**WP9.2 P2P direct control plane** `[M4 · @Phase1]`
- **Why:** sub-µs cross-GPU control without host round-trips — the transport of the thesis.
- **What:** cross-GPU CAS on peer pinned-mapped slots (UVA); control O(bytes) GPU-direct;
  data O(GB) escalates to host DMA.
- **Goal:** peer CAS latency benchmarked; control/data split enforced.

**WP9.3 CoordSystem — the device-initiated channel** `[M4 · @Phase1→4B]`
- **Why:** the architectural differentiator: device pushes data-dependent signals mid-kernel, no
  sync barrier; host/peer reacts while compute continues.
- **What:** `CoordRequester/Provider/Trackers`; `ConditionDispatch` (what the device detects);
  `FulfillPreClaimCheck`/`FulfillResourceAlloc` (typed response); generic CAS request lifecycle.
  First condition: `ExpertHotspot → CoordType::ExpertShare`.
- **Goal:** a new use case = one `ConditionType` + one fulfillment case (proven by `TestEcho`).

**WP9.4 Host heavy-action plane** `[M5 · @Phase1]`
- **Why:** SM threads cannot call CUDA APIs; O(GB) actions must delegate to host execution.
- **What:** `HostActionQueue` → `ActionMonitor` executes DMA (`cudaMemcpyPeerAsync`).
- **Goal:** device-requested host DMA completes + acks while kernel keeps computing.

**WP9.5 Expert weight migration + ExpertRouterMap** `[M4/M5 · @Phase1]`
- **Why:** the first end-to-end thesis demo: hotspot → borrow compute → rebalance, no host
  scheduling in the loop.
- **What:** demand-driven migration; router map written by provider only after weights land;
  DataFeeder routes by it; revoke/drain path.
- **Goal:** induced hotspot migrates an expert; post-migration throughput recovery ratio +
  helper-activation latency meet thresholds locked at first `eplb_bench` baseline (T13 rule);
  revocation leaves zero residual state (leak detector green).

**WP9.6 BufferLease rendezvous (exact-fit routed buffers)** `[M4 · — · NEW]`
- **Why:** MoE routed-block sizes are unpredictable; conventional EP preallocates worst-case
  (capacity-factor waste) or drops tokens. Exact-fit assignment reclaims that HBM — the
  quantifiable "more users per device / bigger model per chip" claim.
- **What:** the rendezvous protocol on CoordSystem machinery — sender posts RTS (per-receiver page
  counts, known post-routing); receiver's fulfillment assigns extents from its **pre-provisioned**
  routed region via WP1.6 (device-side bookkeeping only — never page mapping, which is host-only);
  CTS carries the extent book; sender writes exactly. Release = ring reset at layer boundary.
  Backpressure: partial/denied CTS → top-k reroute to alternative expert; persistent exhaustion
  signals the host slow loop to grow the region (WP1.5).
- **Honesty:** budget 10–30 µs per handshake on polling daemons (not raw 3 µs CAS visibility);
  overlap under sender-side permute/packing is mandatory, not optional. Quantify the HBM saving
  from eplb_sim's real router traces *before* building (WP13.1 methodology).
- **Goal:** routed-buffer footprint ≈ actual demand (mod page size) on real traces; zero token
  drops; handshake latency hidden under overlap in prefill.

**Tier demonstrable:** hotspot-induced expert migration across GPUs with throughput recovery;
exact-fit lease round-trip measured.

---

## Tier 10 — Transformer Kernels

*All under the worker contract (block-scoped, tile-independent), all page-unaware (WP1.4), all
runtime-dimensioned (WP2.1). Fully parallel per-kernel workstream behind WP4.1.*

**WP10.1 Runtime-dim GEMM** `[M2 · @Phase5-plan]`
- **Why/What:** strip `EXPERT_DIM_*` from kernels; `k_dim`/`n_dim` via params from `ModelConfig`.
- **Goal:** one GEMM serves every projection shape in the model.

**WP10.2 RMSNorm / LayerNorm** `[M2 · @Phase5-plan]`
- **What:** row-reduce + scale; gamma/beta via `secondary_input`. **Goal:** matches HF per-layer.

**WP10.3 SiLU / SwiGLU** `[M2 · @Phase5-plan]`
- **What:** elementwise; SwiGLU two-input (gate, up) — first consumer of WP6.4. **Goal:** ditto.

**WP10.4 RoPE** `[M2 · @Phase5-plan]`
- **What:** rotation pairs; host-precomputed cos/sin table via `secondary_input`; `pos_id` in Job.
- **Goal:** matches HF including position offsets.

**WP10.5 Embedding Gather** `[M2 · OPTIONAL for demo]`
- **Why optional:** demo feeds embedding matrices computed host-side (Python ids→rows) and
  de-tokenizes after prefill; the kernel lands later for self-contained serving.

**WP10.6 Attention — designed as a family** `[M2 · RESEARCH · second full-depth card when staffed]`
- **Why:** softmax's row-wide reduction breaks tile-independence; and stock FlashAttention assumes
  whole-GPU occupancy — unlinkable under the worker contract. Must be TAPID-native.
- **What (core contract, covers MHA + GQA):** one Job per `(seq, head, query-block)`; the worker
  owns one query tile, loops K/V tiles, maintains local online-softmax `(m, l, O)`; GQA = head-group
  index map (a kernel param).
- **MLA (DeepSeek-V2), two paths:** *path 1 (demo):* adapter declares a **decompression stage** —
  latent → full K/V via existing GEMM kernels — then the standard attention kernel runs (correct
  first, memory-hungrier, zero new attention code). *Path 2 (later):* native `FuncType::AttnMLA`
  consuming the latent directly — a registry entry, not a redesign.
- **Generality rule:** variant parameters live in `ModelConfig` + adapter manifest (WP2.1/WP11.3);
  PlanBuilder composes the stage sequence. No model-specific math in kernels.
- **Stretch:** split-KV decode merge; heterogeneous attention-worker pool.
- **Goal:** prefill attention matches HF within F32 tolerance on DSv2-Lite shapes.

**WP10.7 MoE routing path — split by owner (kernel math vs scheduling)** `[M2/M1 · —]`
*Originally one WP; split because it spanned two owners — the structural defect, not just size.*

- **WP10.7a Router/gating kernel** `[M2]` — softmax over router logits + top-k per token;
  emits per-token expert assignments + `n_tokens_per_expert` counters (the load-bearing signal:
  feeds 10.7c emission *and* the EPLB trigger WP13.6). Pure worker-contract kernel.
  **Goal:** assignments + counts match HF router token-for-token on real router weights.
- **WP10.7b Dispatch/combine kernels** `[M2]` — token permute into per-expert contiguous blocks
  (target extents supplied externally — from WP9.6 leases or static fallback); combine/unpermute
  with routing-weight merge back to token order. Pure data-movement kernels.
  **Goal:** permute∘combine = identity on payload; merged output matches HF.
- **WP10.7c Scheduling integration** `[M1]` — JobIssuer consumes `n_tokens_per_expert` to size
  expert-GEMM emission; consumes lease extents (WP9.6) for target buffers; shared + routed expert
  stage wiring composed by PlanBuilder (WP11.4). The cross-module glue — owned by the M1 engineer,
  not the kernel author.
  **Goal:** full MoE layer (route → dispatch → expert FFN → combine) matches HF end-to-end.

**Tier demonstrable:** every kernel green against the `oracle` protocol (WP13.2) at its locked
per-kernel F32 tolerances.

---

## Tier 11 — Model Lifecycle (ModelManager / PlanBuilder)

**WP11.1 config.json parser** `[M7 · @Phase5-plan]`
- **What:** HF metadata → `ModelConfig` (incl. MoE + attention-variant fields). **Goal:** DSv2-Lite
  config parses; capacity violations rejected at load.

**WP11.2 safetensors loader** `[M7 · @Phase5-plan]`
- **What:** header parse → `WeightPool::Alloc` → BF16→F32 convert → copy → name→`WeightSlot` table.
- **Goal:** layer-0 weights resident and resolvable.

**WP11.3 Model adapter manifest + expert placement** `[M7 · @Phase5-plan]`
- **Why:** architecture neutrality — core knows roles, never checkpoint names; placement is
  *runtime policy*, not load-time hardcoding.
- **What:** `{name, role, layer_idx, expert_id, shape}` manifest (DSv2-Lite handwritten first);
  expert placement = which device's pool holds which expert's pages, replication optional,
  migratable by CoordSystem; with Tier 1 the swap capacity is a slider too.
- **Goal:** swapping checkpoints = swapping manifests; core untouched.

**WP11.4 PlanBuilder** `[M7 · @Phase5-plan]`
- **Why:** something must translate "a model" into TAPID's declarative runtime objects — this is
  the compile-step-without-a-compiler.
- **What:** roles + dims + attention-variant → `PipelineDescriptor` (incl. MLA decompression
  stages, MoE dispatch/combine stages) + per-layer weight binding + arena sizing.
- **Goal:** full-depth DSv2-Lite plan builds and validates statically.

**WP11.5 LoadModel lifecycle + IPC op** `[M7/M8 · @Phase5-plan]`
- **Why:** the API that Tier 1 makes honest — load/unload/swap without relaunch or recompile.
- **What:** new `LoadModel` IPC op (distinct from `SetPipeline`): drain → reset weights region →
  re-proportion (WP1.5) → load → publish ModelConfig/descriptors → resume.
- **Goal:** model A → model B swap on a running service; the Tier 1 E2E made real with actual
  checkpoints.

**Tier demonstrable:** `tapid` loads DeepSeek-V2-Lite and reports ready; reload cycle clean.

---

## Tier 12 — Sequence Runtime  *(funded-demo rescope: prefill-only)*

*Demo = full-depth **prefill** of real sentences; verify logits vs HF; benchmark **accuracy +
throughput** (TAPID's expected win is throughput via persistent execution + on-device scheduling;
latency not claimed). Decode and everything downstream moves to LATER.*

**WP12.1 Tokenizer boundary (thin, host-side)** `[M8 · demo-scope]`
- **What:** model-provided HF tokenizer in the Python client; feed embedding matrices directly
  (WP10.5 deferred); de-tokenize after prefill. No GPU tokenizer work, ever.

**WP12.2 Layer loop** `[M1 · @Phase5-plan]`
- **Why:** full-depth = n_layers; the flat descriptor holds one layer.
- **What:** JobIssuer outer loop over `n_layers`; per-layer weight binding table.
- **Goal:** 27-layer DSv2-Lite prefill completes.

**WP12.3 Residual add** `[M2 · @Phase5-plan]`
- **What:** `FuncType::Add`, two-input (WP6.4 consumer). Mathematically mandatory for real output.

**WP12.4 Paged KV cache** `[M0/M4 · LATER]`
- per-sequence paging over Tier 1's pool; attention takes `KVPageTable*` (nullptr = dense).
  *Deferred with decode; budget reallocated to Tier 1.*

**WP12.5 Decode loop + sampling** `[M6/M8 · LATER]`
- host autoregressive loop; argmax/top-k host-side. Demo fallback if ever pressed: "always-prefill"
  pseudo-decode (append + recompute) — wasteful, correct, one step from the full pipeline.

**WP12.6 Continuous batching** `[M6/M1 · LATER]`
- the device-initiated *admission* use case lives here; out of funded scope.

**Tier demonstrable (demo scope):** full-depth prefill logits match HF within the per-layer
tolerance locked by the `oracle` protocol (WP13.2 — locked before any kernel gate cites it);
prefill throughput vs vLLM measured under `pipeline_bench` conditions. *(Full scope, LATER:
short generation matches HF greedy.)*

---

## Tier 13 — Correctness & Benchmark Harness

**Acceptance-threshold rule (applies doc-wide):** where a criterion states a number, it binds.
Where it names a test protocol (`oracle` = WP13.2, `kernel_bench` = WP13.3, `pipeline_bench` =
WP13.4, `eplb_bench` = WP13.5), the numeric threshold is **locked at that protocol's first
baseline run and recorded here** — qualitative words ("sustained", "recovers") are placeholders
for those locked numbers, never the final criterion. Inventing thresholds before baselines exist
would be pseudo-precision; this rule is the honest middle.

**WP13.1 Simulation-first scenario studies** `[M-X · @pre-Phase5, eplb_sim]`
- **Why (methodology, not tooling):** before building runtime features for a scenario, build a
  trustworthy simulator of it — real traces, baseline strategy, candidate strategy.
  `scripts/eplb_sim/` is the exemplar; it de-risked the EPLB demo before any runtime code, and
  its traces now quantify WP9.6's HBM-saving claim in advance.

**WP13.2 Golden-reference oracle** `[M-X · @Phase5.6-plan]`
- **What:** HF per-layer + final-logit comparison, max-abs/relative error by dtype, FP32 first.
- **Goal:** silent math drift impossible; every kernel/integration gate cites oracle numbers.

**WP13.3 Kernel microbenchmarks** `[M-X · @Phase5.6-plan]`
- GEMM/attention vs cuBLASLt/FA references — know where raw kernels stand before claiming
  system-level wins.

**WP13.4 Pipeline benchmarks** `[M-X · @Phase5.6-plan]`
- help on/off, barrier placement, prefill lengths; separate transfer time from GPU-resident time.

**WP13.5 EP/EPLB benchmarks** `[M-X · @Phase5.6-plan]`
- balanced/skewed routing (synthetic then real traces); migration cost, helper activation, tail
  latency. Reuses eplb_sim scenarios.

**WP13.6 EPLB demo wiring** `[M4/M-X · —]`
- **What:** real `n_tokens_per_expert` (WP10.7) → skew-aware `ConditionType` trigger → existing
  CoordSystem migration; reaction capacity = free pages (Tier 1). The thin WP turning the
  simulator's claim into a runtime demonstration.

**WP13.7 vLLM baseline** `[M-X · @Phase5.6-plan]`
- comparable-not-pluggable; same model, same prompts, pinned environment (WP15.6).

**Tier demonstrable:** reproducible correctness report + EPLB-vs-vLLM evidence pack.

---

## Tier 14 — Distributed (Phase 6, deferred)

**WP14.1 Transport Abstraction Layer (TAL)** `[M9 · LATER]` — selector under CoordSystem:
{P2P | NVSHMEM | NetworkProxy} chosen by `NodeTopology` (host-only-mutable).
**WP14.2 NVSHMEM control transport** `[M9 · LATER]` — cross-node GPU↔GPU symmetric-memory atomics;
symmetric-address-only; never mixed with `thread_scope_system` CAS on the same address.
**WP14.3 NetworkProxyDaemon** `[M10 · LATER]` — device block bridging SM threads → host network
relay (cross-node twin of `ActionMonitor` delegation).
**WP14.4 Host NetworkDaemon + cluster management** `[M11 · LATER]` — UCX/RDMA endpoints, GPUDirect
data plane, HeartBeat + ClusterRegistry, topology publication, bootstrap/rendezvous,
partition/restart recovery.
**WP14.5 Distributed execution / collectives** `[M11+ · LATER · distinct from transport]` — TP/PP
execution plan, activation transfer, result aggregation, distributed placement. *Phase 6 as
documented is cross-node coordination **transport** only; true multi-node **inference** is this
separate module — do not conflate.*

**Tier demonstrable:** cross-node expert migration via NVSHMEM/RDMA; (separately, WP14.5) a
sharded model produces correct output.

---

## Tier 15 — Cross-Cutting (spans all tiers)

**WP15.1 ABI/schema versioning** `[M-X]` — version stamps + handshake rejection on mismatch;
class-C breaks fail loud instead of corrupting silently.
**WP15.2 Error / cancellation / backpressure** `[M-X]` — result error codes, queue-full policy,
request cancel; async pipelines without these fail by hanging.
**WP15.3 Observability** `[M-X]` — counters + `on_metric` host callbacks; includes Tier 1's page
accounting.
**WP15.4 Lifecycle & fault recovery** `[M-X]` — clean start/stop/restart, no HBM leak, no zombie
kernel; drain semantics for a persistent kernel are nontrivial and owned here.
**WP15.5 Extension SDK** `[M-X · POST-Phase6]` — `REGISTER_*` become real macros; out-of-tree
worker/control/condition/fulfillment modules against stable headers + payload contracts.
**WP15.6 CI + reproducible environment** `[infra · partial: Dockerfile exists]`
- **Why:** solo, you *are* the integration; at 4 people, a broken `main` silently blocks everyone,
  and CUDA breakage is often runtime-only (visible on the GPU node, not at compile). Benchmark
  numbers (WP13.7) are only defensible from a pinned environment.
- **What:** `make ci` (build + contract tests + 3-GPU smoke E2E) auto-run on push/merge via
  self-hosted runner or post-merge script on the GPU node; container pins CUDA/driver/Python.
**WP15.7 Documentation deliverables** `[M-X]` — positioning whitepaper, public API reference,
per-module architecture docs. SOW-promised artifacts; budgeted, not assumed.

---

---

## Clean order vs actual exploration (the lesson)

**Ideal order = this document top-to-bottom: T0 → T15** — as *dependency* order (execution runs
parallel lanes behind gates; see Purpose). That is the cleanest statement of the lesson — the
restructure that placed memory (T1–T2) immediately after platform conventions (T0) *is* the
lesson applied.

**Actual TAPID order** (by tier numbers above): Phase 0 (T3) → **Phase 1 (T9 coordination)** →
Phase 2 (T4) → 2.5 (T5 + WP2.7) → 3 (T6, T7.1) → 4A (T7.2) → 4.5 (T8) → 4B (T9 generalized) →
**Phase 5 plan (T1, T2, T10, T11, T12 — the entire memory foundation and engine, last)**.

**Two divergences and what they cost:**
1. **Memory foundation (T1–T2) came last, not first.** Early phases used synthetic uniform
   `EXPERT_DIM_0×EXPERT_DIM_1` matrices, so the weight/dimension/tensor model stayed implicit.
   Real models have heterogeneous shapes and runtime dims → Phase 5 must retrofit
   ModelConfig/WeightPool/TensorDesc into every kernel and job-creation site — the documented
   HIGH-refactor-risk items. In this clean order, kernels are written model-agnostic and
   page-unaware from day one, because T1/T2 contracts exist before any kernel does.
2. **Coordination (T9) came at Phase 1, before an engine existed.** The *right research bet* —
   it surfaced the thesis and forced the pinned-mapped/P2P discipline early — but the machinery
   was validated on synthetic tile-stealing rather than real expert routing, so Phase 5/6 must
   re-ground it on real weights and real router signals (WP13.6).

**Why this is not a failure:** exploration-first surfaced an architecture (persistent megakernel +
device-initiated channel) that a top-down plan might never have risked. The price is the Phase-5
retrofit. The rule for the *next* clean build: **freeze the connector ABI and the memory
foundation before writing any compute kernel; run coordination as an early research spike if
needed — but on top of a substrate that already knows real shapes.**

---

## Next job (separate): closed-package audit

Map each WP to actual code state — `done / partial / not-started` — with file evidence. User
estimate to verify: Tiers 3–9 mostly done (M1, M3, M4, M5, M6, M7 of the module map); Tier 0
done organically; Tiers 1–2 partially designed, not built; Tiers 10–13 open (Phase 5);
Tiers 14–15 deferred/partial. That audit is its own pass.

---

---

# Appendix A — Architectural positioning & module map

*Merged from `doc/tapid_module_decomposition.md` (retired). The stable architecture axis: where
TAPID sits in the stack, and the module/connector map every WP tag `[Mx · …]` refers to.*

## A.1 Where TAPID sits — the vertical slice

TAPID is not a thinner version of any one layer. It cuts a **deep-and-narrow vertical slice**:
owns the bottom-middle (scheduler moved on-device + own kernels + execution runtime + driver),
collapses model-definition/compiler into a declarative spec, and leaves kernel authoring manual
under a contract.

```
   CONVENTIONAL LLM-INFERENCE STACK            WHAT TAPID DOES AT THIS LAYER
┌────────────────────────────────┐        ┌──────────────────────────────────────────────┐
│ L1  Serving / API              │        │ THIN. DaemonClient submit/fetch + planned      │
│     HTTP, req lifecycle,       │   ~     │ tapid.Model(); tokenize + sampling host-side.  │
│     tokenize, sampling policy  │        │ Not a full server.                             │
├────────────────────────────────┤        ├──────────────────────────────────────────────┤
│ L2  Request scheduler          │        │ OWNS — and MOVES IT ONTO THE DEVICE.           │
│     batching, admission,       │  ███   │ JobIssuer/ScoreBoard schedule on-GPU;          │
│     KV-block mgmt, preemption  │  OWN   │ CoordSystem does EP coordination device-side.  │
│     (vLLM lives here)          │        │ ← the annexation. This is the thesis.          │
├────────────────────────────────┤        ├──────────────────────────────────────────────┤
│ L3  Model definition           │        │ REPLACED by a DECLARATIVE SPEC, not code.      │
│     Python nn.Module + autograd│   ✗    │ "Model" = PipelineDescriptor (ordered          │
│                                │        │ FuncTypes) + weight manifest. No autograd,     │
│                                │        │ no Python graph, inference-only.               │
├────────────────────────────────┤        ├──────────────────────────────────────────────┤
│ L4  Compiler / graph capture   │        │ ABSENT. No fusion, no autotune, no codegen.    │
│     torch.compile→Inductor,    │   ✗    │ Pipeline is hand-declared. The persistent      │
│     XLA, TRT builder, CUDAGraph│        │ megakernel is the runtime FORM, not a          │
│                                │        │ compiler OUTPUT.                               │
├────────────────────────────────┤        ├──────────────────────────────────────────────┤
│ L5  Kernel authoring / codegen │        │ NOT AUTOMATED — but IMPOSES A CONTRACT.        │
│     Triton, CUTLASS templates, │  ▓▓▓   │ TAPID neither generates kernels NOR accepts    │
│     hand CUDA → kernel src/PTX │  CTRCT │ arbitrary ones. Every op = a hand-authored,    │
│                                │        │ TAPID-conformant kernel (block-scoped, tile-   │
│                                │        │ independent). ← why stock FlashAttn won't link.│
├────────────────────────────────┤        ├──────────────────────────────────────────────┤
│ L6  Kernel library             │        │ SHIPS ITS OWN small library, under the L5      │
│     cuBLAS, cuDNN, FlashAttn,  │  ███   │ contract. Cannot link stock cuBLAS/FA —        │
│     CUTLASS instances          │  OWN   │ they assume whole-GPU occupancy.               │
├────────────────────────────────┤        ├──────────────────────────────────────────────┤
│ L7  Execution runtime          │        │ OWNS — the core replacement. ONE persistent    │
│     launch, stream, CUDAGraph  │  ███   │ omni_entry kernel + on-device block dispatch   │
│     replay, NCCL               │  OWN   │ replaces launch/stream/graph-replay/host-NCCL. │
├────────────────────────────────┤        ├──────────────────────────────────────────────┤
│ L8  CUDA driver / hardware     │  ███   │ DIRECT. P2P atomics, pinned-mapped UVA, VMM.   │
└────────────────────────────────┘        └──────────────────────────────────────────────┘

   ███ = TAPID owns deeply   ▓▓▓ = imposes a contract (manual)   ✗ = absent / replaced-by-spec   ~ = thin
```

**Module ↔ layer map:** L2 → M1(scheduling) + M4(coordination); L6 → M2(kernels); L7 → M1
megakernel dispatch; L1 → M8 + thin M6/M7; the model-description spec (replacing L3/L4) → M0 + M7
loader/adapter.

## A.2 Module map (ownership view, inside-out: device → host)

The tiers (T0–T15) are the *work* axis; modules are the *ownership/connector* axis — what each
engineer owns, its connectors, and whether it parallelizes.

| # | Module | Side | Owns | Connector(s) | Ownable? |
|---|--------|------|------|-------------|----------|
| **M0** | **Model memory substrate** *(innermost; freeze first)* | device | PagedHBM (T1), `ModelConfig`, `WeightPool`/`WeightSlot`, arena + `TensorDesc`, `WeightRole`/`WeightId` | pure HBM/pinned structs read by all = **the ABI** | yes, but BLOCKS everyone → land first |
| **M1** | **On-device compute pipeline** | device | token bufs (=ABI), `Job`/`JobQueue`, JobIssuer, Worker wrapper, ScoreBoard + Watcher (+ cross-stage dependency model) | reads M0; FuncType registry → M2; token bufs ↔ M6 | yes |
| **M2** | **Kernel library** | device | contract-conformant kernels (GEMM, attention family, RMSNorm, SwiGLU, RoPE, MoE routing…) + `REGISTER_WORKER`/`REGISTER_CONTROL` tables | FuncType dispatch table (thinnest connector) | **yes — fully parallel, one engineer per kernel** |
| **M3** | **On-device dynamic reconfig** | device | `HostCommandDecoder` daemon + `PipelineDescriptor` + `RuntimeConfig` | `HostCommandQueue` (pinned) from M7; writes structs M1 reads | partly — write-side of M1's reads (couples to M1) |
| **M4** | **★ CoordSystem (THESIS)** | device | `CoordRequester`/`CoordProvider`/Trackers, condition + fulfillment registries, BufferLease | P2P CAS (↔ peer GPU); HostActionQueue (↔ host M5) | yes (daemon cluster) |
| **M5** | **Multi-device agents** *(needed for EPLB)* | host | `DeviceAgent[i]` (MoveIn/Out, ActionMonitor), `ExpertRouterMap` | per-device pinned bufs; executes M4's heavy DMA | yes; needs ≥2 GPUs for EPLB demo |
| **M6** | **On-host data plane** | host | input queue, DataFeeder (consults ExpertRouterMap), ResultStore, collector | token bufs (= ABI ↔ M1); ExpertRouterMap (← M4/M5) | yes |
| **M7** | **On-host control plane** | host | HostScheduler, IpcServer (UDS), safetensors loader + model adapter + PlanBuilder (fills M0) | IPC protocol (↔ M8); HostCommandQueue (→ M3); weight files → M0 | yes (loader is substantial) |
| **M8** | **User interface** | API | `DaemonClient`: submit/fetch, `LoadModel`, `update_config`/`update_region`, `on_metric` | IPC protocol (→ M7) | yes |

**Phase 6 extension (deferred):** inter-node is a **transport tier UNDER M4**, not a second
coordination system — M4 logic unchanged, dispatching through a selector.

| # | Module | Side | Role |
|---|--------|------|------|
| **M9** | Transport Abstraction Layer (TAL) | device | selector under M4; reads `NodeTopology`; routes each coord op to P2P / NVSHMEM / NetworkProxy |
| **M10** | NetworkProxyDaemon | device (new block) | bridges SM threads → host network relay (cross-node twin of ActionMonitor delegation) |
| **M11** | Host NetworkDaemon + cluster mgmt | host | UCX/RDMA endpoints, GPUDirect data plane, HeartBeat + ClusterRegistry, publishes `NodeTopology` |

## A.3 Factoring corrections (historical note)

Three corrections made against the first-pass decomposition, preserved as teaching points:
(1) "dynamic runtime" is not a peer module — it is M3, the *write-side* of structs M1 reads
(pipeline-vs-config = command types on one decoder, not separate modules); (2) kernels are their
own module (M2) — separate skill, recurring, fully parallel per-kernel; (3) token/intermediate
buffers are the shared host↔device ABI bridge, defined once as named tensors (M0's
`TensorDesc`/arena), never anonymous device scratch.

---

---

# Appendix B — Project directory skeleton (NPU port)

*The backbone layout for the clean build. Mirrors GPU_Daemon's structure with one structural
shift: there is no single megakernel covering all roles. On the NPU, **daemons (M1 scheduling,
M3 decode, M4 coordination) run as persistent AICPU kernels**, the **worker wrapper runs as a
persistent AICORE kernel**, and compute kernels are AICORE code dispatched inside it. The
execution-side split therefore lives in `src/`, not `include/`. Backbone-level: file lists
inside `src/`, `demos/`, `tests/` will grow; the header set and TU rule below are the frozen
part.*

## B.1 The TU rule (build convention)

Three compile languages; headers are plain `.h`, includable from all three. **Extension ≠
hardware side**: `.asc` is the heterogeneous Ascend C TU type (the launch boundary), not "the
AICORE file" — it is where AICORE kernels are *defined* and where every `<<<>>>` launch
(AICORE *and* AICPU) lives. *(Verified against the asc-devkit official compile docs.)*

| TU | CMake language | Contains |
|---|---|---|
| `.cpp` | CXX | pure host: device pool/manager, paged-HBM carve + sliders, data plane, IPC, main — never `<<<>>>`; calls `extern "C"` wrappers from `.asc` |
| `.aicpu` | AICPU | `__global__ __aicpu__` kernel **definitions only**: daemon loops + AICPU-side paged-HBM allocators |
| `.asc` | ASC (bisheng heterogeneous) | `__global__ __aicore__` kernel definitions; `extern` declarations of `.aicpu` kernels; all `<<<grid, …, stream>>>` launches; `extern "C"` entry points exported to host |

The pairing rule: **every AICPU daemon needs a `.aicpu` definition TU + an `.asc` glue TU**
(extern declaration + launch wrapper) — bisheng rejects an AICPU kernel *definition* in an
`.asc` TU ("can only be extern declaration"). AICORE kernels need no pair: definition and
launch wrapper coexist in one `.asc` TU. Device code spanning multiple `.asc` TUs requires
`-dc` (separate compilation); default is whole-program per TU.

CMake: `find_package(ASC)`/`find_package(AICPU)` before `project(... LANGUAGES ASC AICPU CXX)`;
extensions auto-map (`asc`→ASC, `aicpu`→AICPU); `LINKER_LANGUAGE ASC` pulls the AICPU dep libs
automatically. `Makefile` is a thin wrapper over CMake.

## B.2 Skeleton

```
tapid/
├── include/                  # plain .h — frozen ABI + per-side interfaces
│   ├── auxiliary.h           # detached helpers: FlagsToString, timers, logging — never crucial
│   ├── config.h              # compile-time meta-capacities + launch-time constants (PAGE_SIZE)
│   ├── buffers.h             # the connector ABI (WP1.1+WP2.7+WP2.8): Job/JobQueue, WaitQueue,
│   │                         #   ScoreBoard, TokenIn/OutBuffer, HostCommandQueue, CoordRequestQueue
│   │                         #   — version-stamped, static_assert size locks, reserved bytes
│   ├── descriptors.h         # T2: ModelConfig, WeightPool/WeightSlot, TensorDesc, BatchContext,
│   │                         #   PipelineDescriptor, RuntimeConfig
│   ├── paged_hbm.h           # T1: RegionDesc, page table (index-based), allocator API — plain .h;
│   │                         #   host impl in src/host/, device impl in src/aicpu/; AICORE never sees it
│   ├── device_pool.h         # host: owns DeviceManager[i]            (was host_scheduler.cuh)
│   ├── device_manager.h      # host: per-NPU owner — slab, streams, MoveIn/Out, ActionMonitor,
│   │                         #   launch + shutdown                    (was device_agent.cuh)
│   ├── daemons.h             # AICPU daemons, one header: JobIssuer, ScoreBoardWatcher,
│   │                         #   HostCommandDecoder; HelpRequester/Provider, trackers,
│   │                         #   condition+fulfillment dispatch (split lives in src/, not here)
│   ├── worker_wrapper.h      # AICORE: PersistentCore wrapper + FuncType dispatch table
│   └── kernels/              # per-kernel params/decls (gemm.h, rmsnorm.h, …)
├── src/
│   ├── host/                                 # .cpp (CXX)
│   │   ├── main.cpp                          #   tapid start/stop/status entry; service lifecycle (T8)
│   │   ├── device_pool.cpp                   #   DeviceManager[i] bring-up/teardown, N-NPU symmetry (T9)
│   │   ├── device_manager.cpp                #   slab+streams, MoveIn/Out, ActionMonitor, launch+shutdown
│   │   ├── paged_hbm.cpp                     #   slab carve, region accounting, slider protocol (WP1.2/1.5)
│   │   ├── data_plane.cpp                    #   DataFeeder, ResultStore, collector (T5)
│   │   ├── ipc_server.cpp                    #   UDS server + marshaling (T8)
│   │   └── auxiliary.cpp
│   ├── aicpu/                                # .aicpu — definitions only, launched via launch/
│   │   ├── scheduler_daemon.aicpu            #   JobIssuer + ScoreBoardWatcher + HostCommandDecoder loops
│   │   ├── coordinator_daemon.aicpu          #   HelpRequester/Provider, trackers, fulfillment
│   │   └── paged_hbm.aicpu                   #   device allocators bump/ring/slot + lease (WP1.3/1.6)
│   ├── aicore/                               # .asc — definition + launch wrapper same TU
│   │   ├── worker_wrapper.asc                #   persistent worker kernel + FuncType dispatch
│   │   └── kernels/                          #   gemm.asc, rmsnorm.asc, swiglu.asc, rope.asc,
│   │                                         #   attention.asc, moe_route.asc, …
│   └── launch/                               # .asc — glue for .aicpu daemons: extern decls +
│       ├── scheduler_daemon.asc              #   <<<>>> wrappers + extern "C" host entries
│       └── coordinator_daemon.asc            #   (one per daemon TU)
├── demos/                    # tier demonstrables, one runner each
├── tests/                    # contract runners (phaseN_contracts style) + E2E
├── scripts/                  # eplb_sim, bench harness
├── python/                   # DaemonClient (stdlib-only)
├── CMakeLists.txt
└── Makefile                  # thin wrapper: make / make test / make ci
```

## B.3 GPU_Daemon → tapid mapping

| GPU_Daemon | tapid | Side |
|---|---|---|
| `auxiliary.cuh` (helpers) | `auxiliary.h` | shared |
| `auxiliary.cuh` (structs) + `buffer_types.cuh` | `buffers.h` | shared ABI |
| `config.cuh` + `device_config.cuh` | `config.h` | shared |
| — (Phase 5 plan) | `descriptors.h`, `paged_hbm.h` | shared ABI |
| `host_scheduler.cuh` | `device_pool.h` | host |
| `device_agent.cuh` | `device_manager.h` | host |
| `scheduler_daemons.cuh` + `coordinate_daemons.cuh` | `daemons.h` (impl split in `src/aicpu/`) | **AICPU** |
| `workers.cuh` | `worker_wrapper.h` | **AICORE** |
| `kernels/` | `include/kernels/` + `src/aicore/kernels/` | AICORE |
| `func_registry.cuh` / `control_registry.cuh` | dispatch tables in `worker_wrapper.h` / `daemons.h` (split out at WP15.5) | per side |
| `ipc_protocol.h` / `ipc_server.cuh` / `result_store.cuh` / `io_interface.cu` | `src/host/` (headers added at T5/T8) | host |

Two notes. (1) `paged_hbm.h` needs no device-language extension: the header is structs + index
math; the AICPU-side atomic allocators are an implementation TU. (2) GPU `omni_entry` becomes
two persistent launches — daemon kernels on an AICPU stream, the worker kernel on an AICORE
stream — both issued from `src/launch/` / `src/aicore/` `.asc` wrappers, synchronized only
through the `buffers.h` state machines, never streams.

**Deferred optimization (not architecture):** the worker wrapper's `FuncType` dispatch ladder is
the same shape as tiling-key dispatch moved on-device, which cost ~5% in icache misses in CANN's
AICPU-tiling work; `AscendC::ICachePreLoad` flipped it to +15%. Revisit at the first
`pipeline_bench` baseline (T13), not before.
