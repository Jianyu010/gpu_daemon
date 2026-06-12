# Closed-Package Audit — GPU_Daemon code vs `tapid_full_project_breakdown.md`

**Date:** 2026-06-10 · **Method:** file/symbol evidence pass over this repo (6,066 LoC src+include,
plus tests/, python/, scripts/). Every WP from the breakdown mapped to
`done / partial / not-started`, with evidence and a **migration disposition** for the
clean-slate rebuild (decision: *migration with minor adaptation*).

**Disposition vocabulary:**
- **transplant** — move byte-faithful; allowed changes: renames, include paths.
- **adapt** — transplant + scoped contract change (listed in Notes); logic preserved.
- **replace** — existing code is a synthetic placeholder; rewrite per breakdown WP.
- **build-new** — nothing exists; build in new repo per WP card.

**Merge gate (all transplant/adapt rows):** the module's existing contract test passes in the
new repo on Node_H200 before merge.

**Headline counts:** 27 done · 11 partial · 37 not-started (funded scope) · 8 deferred (LATER/Phase 6).
Total 83 WPs.

**Divergences from the breakdown doc found during audit:**
1. `omni_entry` uses a **plain `<<<>>>` launch**, not `cudaLaunchCooperativeKernel`
   (device_agent.cu:154). WP3.1's "What" overstates; no grid-sync is used, so plain launch is
   correct as-built. Carry as-is; fix the doc, not the code.
2. **`BatchContext` exists** (buffer_types.cuh:317) — allocated, zeroed, plumbed into
   `DeviceConfig` (device_agent.cu:565–570, host_scheduler.cu:61). WP2.6's `built@ —` tag is
   wrong; it is `partial`.
3. `CoordRequest.payload` already carries a **`kv_xfer` demonstrator arm** (buffer_types.cuh:362)
   — union extensibility proven, no consumer.

---

## Tier 0 — Platform Foundations

| WP | Status | Evidence | Disposition | Notes |
|---|---|---|---|---|
| 0.1 Build system | **done** | Makefile (`tapid`, 8+ test targets, sm_89), Dockerfile, run_docker.sh | transplant | grows organically; new repo re-derives structure |
| 0.2 Device state model | **done** | `__constant__ DeviceConfig` device_config.cuh:22; `cudaHostAllocMapped` throughout device_agent.cu; scope/fence discipline pervasive in buffer_types.cuh | transplant | the three conventions ARE the asset; document as T0 conventions doc in new repo |
| 0.3 State-machine buffer pattern | **done** | `BufferStatus` + atomic status on TokenIn/OutBuffer (buffer_types.cuh:169–200); `HostCommand.ready` 3-state (:162); `CoordStatus` machine (:326) | transplant | pattern reference impl = TokenInBuffer |
| 0.4 Test infrastructure | **done** | tests/: phase3_contracts.cu, phase3_decoder/device_agent/host_command_contracts.cu, coord_registry_runner.cu, ipc_e2e_runner.cu, phase4_contracts/e2e, shutdown contracts; `TAPID_TEST_COORD`/TestEcho injection | **transplant FIRST** | tests migrate before their modules — they are the merge gate |

## Tier 1 — PagedHBM ★

| WP | Status | Evidence | Disposition | Notes |
|---|---|---|---|---|
| 1.1 ABI structs (freeze gate) | **not-started** | zero hits: page/region/slab/RegionDesc | build-new | first coded artifact of new repo |
| 1.2 Page pool core | **not-started** | 21× per-buffer `cudaMalloc` in device_agent.cu instead | build-new | replaces device_agent's ad-hoc allocation; single owner already — clean swap |
| 1.3 Per-region allocators | **not-started** | slot-policy ancestor: `SwapExpertMap` fixed slots (buffer_types.cuh:306, N_MAX_SWAP_EXPERT=8) | build-new | swap-slot state machine (SE_*) transplants as the slot policy's lifecycle model |
| 1.4 Resolution layer | **not-started** | JobIssuer resolves expert→ptr via `ExpertMapLocal` offsets (precedent pattern) | build-new | same pattern, generalized to (region_id, offset) |
| 1.5 Slider protocol | **not-started** | `HostCommandType` has 3 commands (buffer_types.cuh:125) — `UpdateRegion` is the 4th | build-new | decoder daemon to extend is done (T7) |
| 1.6 Lease primitive | **not-started** | — | build-new | |
| 1.7 Observability+invariants | **not-started** | — | build-new | |
| 1.8 Tier tests | **not-started** | — | build-new | |

## Tier 2 — Model Memory Descriptors

| WP | Status | Evidence | Disposition | Notes |
|---|---|---|---|---|
| 2.1 ModelConfig | **not-started** | compile-time `EXPERT_DIM_0/1=8192` (config.cuh:14) | build-new | |
| 2.2 WeightPool | **not-started** | uniform slots only: `ExpertMapLocal`, fixed `MATRIX_BYTES` | build-new | |
| 2.3 TensorDesc + arena | **not-started** | anonymous intermediate pool (`MAX_BARRIER_FREE_DEPTH+1` buffers) | build-new | |
| 2.4 WeightRole/WeightId | **not-started** | only `expert` id exists | build-new | |
| 2.5 DType policy | **not-started** | `float` everywhere | build-new | |
| 2.6 BatchContext | **partial** | struct buffer_types.cuh:317 (`seq_len, batch_size, n_tokens_per_expert[]`); allocated+plumbed device_agent.cu:565–570; **kept zeroed, no producer/consumer** | adapt | doc tag `—` wrong; new repo re-freezes fields at WP1.1 gate, wiring lands with WP10.7 |
| 2.7 Token-buffer freeze | **done** | TokenIn/OutBuffer (buffer_types.cuh:178–200), state machine, `request_id` correlation | adapt | matrix ptr → arena TensorDesc ref at re-freeze; status machine unchanged |
| 2.8 Connector freeze | **partial** | all connector structs exist with size `static_assert`s (StageDirective==20 :80, SetPipelinePayload==324 :150, IpcRequestHeader==12); some reserved fields | adapt | signatures carry compile-time dims (ScoreBoard arrays sized by `EXPERT_DIM_1` :276) → re-freeze against runtime caps + add ABI version stamps; **this is the main "minor adaptation"** |

## Tier 3 — Single-Device Compute Core

| WP | Status | Evidence | Disposition | Notes |
|---|---|---|---|---|
| 3.1 Persistent megakernel | **done** | `omni_entry` device_agent.cu:823, role if-chain (0–6 daemons, 7+ workers), launch :154 | transplant | plain launch, not cooperative (divergence #1) |
| 3.2 Worker loop | **done** | `PersistentCore` workers.cu:114, per-worker JobQueue, `MarkJobFinished` :73 | transplant | flat-index math uses `EXPERT_DIM_1` → reads dims from Job after adapt |
| 3.3 JobIssuer + Job/JobQueue | **done** | JobIssuer scheduler_daemons.cu:306; Job/JobQueue/Slot buffer_types.cuh:223–255 | **adapt** | gains WP1.4 paging resolution + runtime dims in Job; enqueue/retry logic byte-faithful |
| 3.4 ScoreBoard + Watcher | **done** | ScoreBoard buffer_types.cuh:264; ScoreBoardWatcher :618; `PromoteReadyWaitingJobs` :579 — **carries the hardware-debugged PQ_ENQUEUE retry + continue-not-return fix** | **adapt, logic frozen** | array bounds become meta-capacities; promotion/retry logic must move byte-faithful — highest-value transplant in the repo |
| 3.5 First GEMM | **done** | kernels/gemm.cu, tiled shared-mem | replace | superseded by WP10.1 runtime-dim GEMM; keep tiling as reference |

## Tier 4 — Dispatch Generality

| WP | Status | Evidence | Disposition | Notes |
|---|---|---|---|---|
| 4.1 FuncType registry | **done** | FuncType (7 kernels) buffer_types.cuh:14; WorkerDispatch workers.cu:160; func_registry.cuh | transplant | |
| 4.2 DirectiveType registry | **done** | DirectiveType :24 (SplitK reserved, unimplemented); ControlDispatch scheduler_daemons.cu:415; control_registry.cuh | transplant | |

## Tier 5 — Host Data Plane & IO

| WP | Status | Evidence | Disposition | Notes |
|---|---|---|---|---|
| 5.1 DataFeeder | **done** | io_interface.cu:4 pipeline (SubmitToken→FeedRequest→DataFeeder→FeedToken→DrainTokenQueue) | transplant | ExpertRouterMap consult already in (T9) |
| 5.2 ResultStore + collector | **done** | ResultStore Put/Fetch io_interface.cu:26–35; MonitorAndMoveDataToHost; FetchResult :288 | transplant | |

## Tier 6 — Multi-Stage Pipeline

| WP | Status | Evidence | Disposition | Notes |
|---|---|---|---|---|
| 6.1 PipelineDescriptor | **done** | buffer_types.cuh:83, version-stamped, MAX_PIPELINE_STAGES=16 | adapt | re-freeze at WP2.8 (runtime caps) |
| 6.2 Stripe scoreboard + deps | **done** | StageDependency 4 classes :29; stage_row/col_finished arrays :275; waiting list + PromotionQueue :261; all 4 dep types hardware-E2E-validated (2026-05-26 session) | **adapt, logic frozen** | same caveat as WP3.4 |
| 6.3 EmitOrder | **not-started** | no symbol | build-new | small |
| 6.4 Multi-producer dependency | **not-started** | Job has single `stage_idx`, no second source; no `secondary_input` | build-new | blocks SwiGLU/residual/attention two-input ops — early item |

## Tier 7 — Dynamic Reconfiguration

| WP | Status | Evidence | Disposition | Notes |
|---|---|---|---|---|
| 7.1 HostCommandQueue + Decoder | **done** | queue/command structs buffer_types.cuh:125–167; `HostCommandDecoder` coordinate_daemons.cu:129 (block 6); contract tests ×2 | transplant | +`UpdateRegion` decode case lands with WP1.5 |
| 7.2 RuntimeConfig | **done** | buffer_types.cuh:90 (5 fields), ConfigField enum, UpdateConfig path, HBM-resident | transplant | |

## Tier 8 — Service Layer

| WP | Status | Evidence | Disposition | Notes |
|---|---|---|---|---|
| 8.1 IPC server (UDS) | **done** | ipc_server.cu; ipc_protocol.h 12-byte magic-framed header, 7 request types, pack(1) + Python-ABI tests | transplant | add protocol version field at re-freeze (WP15.1) |
| 8.2 HostScheduler + lifecycle | **done** | host_scheduler.cu; tapid_main.cu `start/ping/status/stop`, SIGTERM, PID file; phase4b_shutdown_contracts.sh | transplant | |
| 8.3 Python DaemonClient | **done** (current scope) | client.py: connect/ping/submit/fetch/update_config/set_pipeline/update_directive/shutdown; protocol ABI tests | transplant | future ops (`update_region`, `load_model`, `on_metric`) land with their tiers |

## Tier 9 — Multi-Device & Coordination ★

| WP | Status | Evidence | Disposition | Notes |
|---|---|---|---|---|
| 9.1 DeviceAgent | **done** | device_agent.cu (851 LoC): per-GPU alloc, MoveIn/MoveOut, ActionMonitor :703, shutdown joins | **adapt** | the 21 `cudaMalloc` sites collapse to slab carve (WP1.2); everything else transplants |
| 9.2 P2P control plane | **done** | EnablePeerAccess host_scheduler.cu:98; `thread_scope_system` CAS on peer slots throughout coordinate_daemons.cu; data via `cudaMemcpyPeerAsync` | transplant | |
| 9.3 CoordSystem | **done** | coordinate_daemons.cu (1,120 LoC — largest file): Requester/RequestTracker/Provider/GrantTracker (blocks 2–5); CoordType/ConditionType registries; CR/CG state machines; payload union incl. kv_xfer arm; TestEcho + coord_registry_runner.cu | **transplant, logic frozen** | hardware-validated concurrency; byte-faithful |
| 9.4 Host heavy-action plane | **done** | HostActionQueue/Instruction buffer_types.cuh:404–420; ActionMonitor dispatch + done-ack device_agent.cu:703–756 | transplant | |
| 9.5 Expert migration + RouterMap | **done** | SwapExpertMap SE_* lifecycle :288–309; ExpertRouterMap :311 (alloc host_scheduler.cu:30); HostDrainSignal :425 + DrainTokenQueue io_interface.cu:84; revoke path (CG_REVOKED→CR_CANCELED) | transplant | validated on synthetic uniform experts; re-grounding on real router signals = WP13.6, not a rewrite |
| 9.6 BufferLease rendezvous | **not-started** | kv_xfer union arm is a no-consumer placeholder | build-new | on top of transplanted CoordSystem + WP1.6 |

## Tier 10 — Transformer Kernels

| WP | Status | Evidence | Disposition | Notes |
|---|---|---|---|---|
| 10.1 Runtime-dim GEMM | **not-started** | gemm.cu compile-time dims; `GemmParams{tile_m,n,k,split_k}` already in ABI | replace | |
| 10.2 RMSNorm/LayerNorm | **not-started** | `NormParams` reserved in ABI; no kernel, no FuncType | build-new | |
| 10.3 SiLU/SwiGLU | **partial** | SiLU/ReLU/GELU elementwise in activations.cu + FuncType; SwiGLU two-input missing (needs WP6.4) | adapt + build-new | |
| 10.4 RoPE | **not-started** | — | build-new | |
| 10.5 Embedding gather | **not-started** | optional for demo | build-new (LATER ok) | |
| 10.6 Attention family | **not-started** | softmax.cu is row-wise softmax building block, not online-softmax attention | build-new | research-grade; the schedule wildcard |
| 10.7a Router/gating kernel | **not-started** | seeds: softmax.cu; `BatchContext.n_tokens_per_expert[]` landing site already in ABI | build-new | |
| 10.7b Dispatch/combine | **not-started** | — | build-new | |
| 10.7c Scheduling integration | **not-started** | — | build-new | M1-owner glue |

## Tier 11 — Model Lifecycle

All five WPs (11.1 config parser · 11.2 safetensors loader · 11.3 adapter manifest + placement ·
11.4 PlanBuilder · 11.5 LoadModel IPC) — **not-started**, no evidence (IpcRequestType has no
LoadModel). **Disposition: build-new.** Host-side, agent-friendly work.

## Tier 12 — Sequence Runtime (prefill-only demo scope)

| WP | Status | Evidence | Disposition |
|---|---|---|---|
| 12.1 Tokenizer boundary | **not-started** | — | build-new (thin, Python) |
| 12.2 Layer loop | **not-started** | single pipeline pass only | build-new |
| 12.3 Residual add | **partial** | `FuncType::MatrixSum` exists; two-operand wiring needs WP6.4 | adapt |
| 12.4 Paged KV cache | deferred (LATER) | kv_xfer ABI arm only | — |
| 12.5 Decode + sampling | deferred (LATER) | — | — |
| 12.6 Continuous batching | deferred (LATER) | — | — |

## Tier 13 — Correctness & Benchmark Harness

| WP | Status | Evidence | Disposition |
|---|---|---|---|
| 13.1 Simulation-first studies | **done** | scripts/eplb_sim/ (eplb.py, data_loader.py, compare_tapid_eplb.py, analysis.py, data/) | transplant |
| 13.2 Golden HF oracle | **not-started** | data/*.bin are tiny synthetic CPU refs (pattern seed only) | build-new — **first G4 item** |
| 13.3 Kernel microbench | **not-started** | — | build-new |
| 13.4 Pipeline bench | **not-started** | — | build-new |
| 13.5 EPLB bench | **partial** | sim-side compare exists (compare_tapid_eplb.py); runtime-side missing | build-new |
| 13.6 EPLB demo wiring | **not-started** | trigger today = `HOTSPOT_SB_THRESHOLD` buffer occupancy, not real router counts | build-new (thin) |
| 13.7 vLLM baseline | **not-started** | — | build-new |

## Tier 14 — Distributed

All five WPs deferred (Phase 6). No evidence, by design. No action in funded scope.

## Tier 15 — Cross-Cutting

| WP | Status | Evidence | Disposition |
|---|---|---|---|
| 15.1 ABI/schema versioning | **partial** | IPC magic + pack(1) + size asserts + Python ABI tests; PipelineDescriptor publish-version; **no ABI version stamps/handshake** | adapt at re-freeze |
| 15.2 Error/cancel/backpressure | **partial** | IpcStatus, HostCommandResult, fetch timeout, B_ERROR; no request cancel, ad-hoc queue-full | build-new (policy layer) |
| 15.3 Observability | **partial (printf only)** | logs + scoreboard debug strings; no counters/`on_metric` | build-new |
| 15.4 Lifecycle/fault recovery | **partial** | clean shutdown + phase4b_shutdown_contracts.sh + nvidia-smi-clean verified; restart/fault paths unproven | adapt |
| 15.5 Extension SDK | **not-started** | REGISTER_* are doc macros (func_registry.cuh:38) | deferred (POST-Phase6) |
| 15.6 CI + reproducible env | **partial** | Dockerfile + docker-test target; no auto-run, no pinned env | build-new |
| 15.7 Documentation | **partial** | architecture.md, grand_roadmap.md, breakdown doc; whitepaper + API ref missing | build-new (end-phase) |

---

## Migration order (consequence of the table)

1. **New repo T0** — conventions doc + build skeleton (cheap; transplant Makefile patterns).
2. **WP1.1 + Tier 2 re-freeze** — the gate. Inputs: existing connector structs (this repo's
   buffer_types.cuh is the draft), corrected for runtime dims + ABI stamps + reserved bytes.
   BatchContext/TokenBuffer/Job/ScoreBoard adapted signatures land here, once.
3. **Tests transplant** — contract runners compile in new repo (initially against stubs).
4. **T3→T9 module transplants** behind frozen ABI, each gated on its contract test green on
   H200: workers → scheduler_daemons (logic frozen) → io_interface → host command path →
   IPC+python → device_agent (adapt: slab) → coordinate_daemons (logic frozen).
5. **T1 device-side activation** (allocators, UpdateRegion, resolution) once T3 skeleton runs.
6. From there the breakdown doc's lanes take over (G2 kernels, G3 lifecycle, G4 harness).

**Logic-frozen list (byte-faithful, rename-only):** `PromoteReadyWaitingJobs` + ScoreBoardWatcher
loop, JobQueue enqueue/retry, all of coordinate_daemons.cu state machines, drain/revoke paths.
