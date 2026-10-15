# TAPID / gpu_daemon

## MoE prefill precision and review repairs — 2026-10-13

The repaired combined native tree passes all 48 streamed layers and final norm
for T4/32/64/1024 twice, including router set/order equality and byte-identical
repeats at every endpoint. This is single-card prefill arithmetic validation.
Eight-card EP/help and resident MoE prompt-to-token inference remain pending.

- [PR review repairs, progress and new real-GPU results](docs/research/moe_1010/PR_REVIEW_20261013.md)
- [Qwen3.5 MoE / Qwen3.6 dense WorkerOP isolation and regression results](docs/research/moe_1010/QWEN_WORKEROP_ISOLATION_20261015.md)
- [Complete per-PR purpose, changes, precision/performance and verification list](docs/research/moe_1010/PR_VERIFICATION_LIST_20261013.md)
- [Online gate status and Jianyu's four-GPU handoff](docs/research/moe_1010/GATE_STATUS_20261013.md)
- [Detailed per-fix accuracy and prefill performance tables](docs/research/moe_1010/precision_pr_validation_20261013/PRECISION_PR_DETAILS.md)
- [Complete reproduction instructions](docs/research/moe_1010/precision_pr_validation_20261013/README.md)
- [Stack order and target branches](docs/research/moe_1010/PR_DELIVERY_20261013.md)

Runnable model Python scripts live in `python/benchmarks/qwen35/`; shell
launchers live in `scripts/benchmark/`. To regenerate every published numerical
table and figure **without a GPU**, use a fresh output directory:

```bash
python3 -m venv .venv-report
. .venv-report/bin/activate
python -m pip install -r python/benchmarks/qwen35/precision/requirements-report.txt
TAPID_PYTHON=python bash scripts/benchmark/run_precision_pr_ablation.sh \
  from-evidence --work-dir /absolute/path/new-precision-report
```

The command checks both raw-report archives and requires exact agreement with
14 accuracy configurations, 3,778 endpoint rows and 72 native timing cases.
For GPU reruns, the reproduction README gives the pinned software/checkpoint,
reference generation, explicit GPU selection, build flags, full stage order
and commands for the repaired implementation. The historical cost table
remains tied to its frozen source and is not a new-head or eight-card timing.


## Latest baseline — dev `d77242d` (2026-09-23)

Qwen3.6-27B prefill on 1 × NVIDIA L20X (sm_89): TAPID uses BF16 weights, FP32 compute and
120 workers; Transformers runs strict FP32 (`eager`, TF32 off). TAPID's `rel_rms` is
bit-identical to the recorded reference values at every size. Protocol, raw artifacts and
the per-PR decomposition are in
[`docs/results/2026-09-23-baseline-d77242d.md`](docs/results/2026-09-23-baseline-d77242d.md).

**Single-batch prefill latency** (median, seconds)

| tokens | TAPID | Transformers FP32 | TAPID vs HF |
|---:|---:|---:|---|
| 4 | 0.0998 | 0.2249 | **2.25× faster** |
| 32 | 0.3225 | 0.2276 | 1.42× slower |
| 64 | 0.5699 | 0.2303 | 2.47× slower |
| 1024 | 3.007 | 1.329 | 2.26× slower |
| 10000 | 33.14 | 12.24 | 2.71× slower |

**Streamed throughput**: TAPID with K = 4 concurrent batches (MPMD) vs. a single
Transformers forward, in prefill tokens/s

| tokens | TAPID (K=4) | Transformers | TAPID vs HF |
|---:|---:|---:|---|
| 4 | 74.8 | 17.8 | **4.20× faster** |
| 32 | 151.3 | 140.6 | **1.08× faster** |
| 64 | 139.0 | 277.9 | 0.50× |
| 1024 | 405.9 | 770.4 | 0.53× |
| 10000 | 313.6 | 816.8 | 0.38× |

The MPMD numbers use a pyshim built with `TAPID_TEST_WORK_SLABS=16` (the default of 4
admits one batch at a time). The 120-worker setting is specific to the L20X's 132 SMs; a
92-SM L20 must use 80 (see [#184](https://github.com/Jianyu010/gpu_daemon/issues/184)).

---

TAPID is a **registry-driven persistent inference runtime**, not a compiler. It is a
model-neutral runtime spine for distributed LLM inference: a host-loaded Pipeline graph
over registered SOPs is lowered at issue time into tile jobs, those jobs execute through
registered WorkerOP bodies, and coordination protocols move resources or rebalance work
without editing the core scheduler.

TAPID is easiest to understand along two orthogonal axes:

1. **Program / extension contracts** — how a model becomes execution:
   `Pipeline -> SOP -> WorkerOP`, with coordination hooks expressed as
   `RequestOP / GrantOP`.
   - **Pipeline** is the program graph and control-flow skeleton: it answers which
     pipeline node comes next.
   - **SOP** is the per-node issuing procedure: it claims sources/sinks/scratch,
     instantiates jobs and dependencies, stamps scoreboard expectations, and handles
     issue-time fetch/fanout policy.
   - **WorkerOP** is the compute contract: a pure tile body plus descriptor, executed
     by the persistent worker core.
   - **RequestOP / GrantOP** are coordination policy leaves: they describe how the
     runtime requests, grants, retracts, drains, or moves resources while the daemons
     retain ownership of the state machines.
2. **Runtime ownership / wheels** — who owns state and progress:
   **Job Handling** (`JobIssuer`, `ScoreBoardWatcher`, queues, Pipeline/SOP registry),
   **Computation** (`PersistentCore`, WorkerOP registry, completion signaling), and
   **Coordination** (`CoordRequester`/`CoordProvider` trackers, RequestOP/GrantOP
   registries, transport service), all operating on a shared DataBlock substrate.

In Phase 5a, steps 1-6 build the reusable runtime spine and SDK boundary, step 7 adds
device-to-device channel mechanics, and step 8 realizes the first TAPID-native MoE
dataflow: route, dispatch, gather/regroup, ExpertFFN, and combine. The host feeds work,
loads programs/registries, and executes managed transport actions on demand; scheduling,
execution, routing, and coordination progress originate inside the runtime.

---

## Usage — Service + Python Client

tapid runs as a **persistent background service** and is driven from Python — the same
split as MongoDB (`mongod` daemon + `pymongo` client). The daemon owns all GPU state and
stays warm across client sessions; the Python library is a thin client that speaks the
daemon's Unix Domain Socket protocol. **Python never touches GPU memory.**

### 1. Start the service (terminal, once)

```bash
make tapid ARCH=sm_80                              # build the daemon (build/tapid)
./build/tapid start 0 1 2 --socket /tmp/tapid.sock  # launch on N_DEVICES GPUs (config.cuh)
```

`tapid start` initializes the GPUs, launches the persistent kernels, binds the socket, and
**runs in the foreground** until stopped (use `nohup … &` or systemd to background it).

It comes up **armed with an unbound weight pool**: the daemon never synthesizes weights.
The owner of the HBM — vLLM, a user PyTorch script, an HF loader — supplies them via
`HostScheduler::BindExpertPool(logical_id, base, ids, offsets_elems, n, dtype)`, where
`offsets_elems` is in *elements*, not bytes. Binding is legal after launch and costs one
`cudaMemcpy`; the pool stays client-owned unless `take_ownership=true`. Until something
binds, jobs fail weight resolution.

It also comes up with **nothing to run**: no program is loaded and the pipeline
descriptor is empty, so a `submit` is refused (an explicit error, nothing queued) until
the client installs something — `set_pipeline(...)` over the socket, or a pc-program
(`set_program` / the `load_model` facade) in-process.

For a run with no model, `build/tapid_test 0 1 2` is the self-test binary
(`tests/st/core/tapid_test_main.cu`): it stands up a `SyntheticExpertPool`, installs a one-stage
MatrixSum pipeline, and feeds itself. `TAPID_SYNTHETIC_EXPERTS=1` forces synthetic
weights on any entrypoint without a rebuild.

Other subcommands:

```bash
./build/tapid status     # PONG + round-trip latency (readiness check)
./build/tapid ping       # PONG, exit 0/1 for scripting
./build/tapid stop       # SIGTERM via PID file → graceful shutdown
```

### 2. Use it (Python, any number of scripts)

```bash
pip install -e python/         # installs the `tapid` client library (pure stdlib, no CUDA)
```

```python
from tapid import DaemonClient, ConfigField, StageDirective, FuncType

with DaemonClient("/tmp/tapid.sock") as rt:
    # Required before any submit: the daemon ships no default pipeline and refuses a
    # submit while nothing is installed. One MatrixSum stage = out = in + expert matrix.
    rt.set_pipeline([StageDirective(FuncType.MatrixSum)])
    rt.update_config(ConfigField.HotspotSbThreshold, 2)   # tune a runtime parameter

    rt.submit(request_id=1, data=[1.0] * (15 * 8192), rows=15, cols=8192, expert_hint=1)
    result, rows, cols = rt.fetch(request_id=1, timeout_ms=15000)  # blocks until done
    print(rows, cols, result[0])
```

The script exits; the daemon keeps running. The next script connects to the same warm
daemon — that is the point of the service model. `request_id` is the correlation key:
`fetch` finds the matching result, and concurrent clients stay isolated by it.

### Command propagation

Two planes, both ending at pinned-mapped buffers the GPU polls. Python serializes a call
into a framed socket request; `IpcServer` (host-side adapter) dispatches it to an existing
`HostScheduler` method — no GPU/runtime change.

**Data plane** (`submit` → GPU → `fetch`):

```text
rt.submit(id,data,expert) → SUBMIT_TOKEN frame → IpcServer → HostScheduler::SubmitToken
   → feeder_queue_ → DataFeeder thread → TokenInBuffer → GPU pipeline
   → TokenOutBuffer (B_READY) → MoveOut thread → ResultStore.Put(id, floats)

rt.fetch(id,timeout) → FETCH_RESULT frame → IpcServer → HostScheduler::FetchResult
   → ResultStore.Fetch(id)  [blocks on condvar until Put(id)] → floats → socket → Python
```

**Control plane** (`set_pipeline` / `update_config` / `update_directive`):

```text
rt.set_pipeline(...) → SET_PIPELINE frame → IpcServer → HostScheduler::set_pipeline
   → per-device SendCommand → HostCommandQueue (pinned-mapped)
   → GPU HostCommandDecoder (block 6) → ApplySetPipeline → PipelineDescriptor (version bump)
   → ack → socket → Python
```

See [`docs/architecture/phase4p5_ipc_socket/`](docs/architecture/phase4p5_ipc_socket/OVERVIEW.md) for the wire protocol
and design, and [`docs/grand_roadmap.html`](docs/grand_roadmap.html) for the phase roadmap.
The ordered architecture, Codex review, and maintainer GPU PR gates are documented in
[`docs/CI.md`](docs/CI.md).

---

## Public API and SDK surface

Everything TAPID exposes, in one place, across all four channels. Two audiences and
two very different stability stories:

* **The registration SDK** — what an *op developer* writes. Compile-time, device-side,
  linked into the binary. Ten macros, no more.
* **The control API** — what a *client* calls. In-process C++, in-process Python, or
  out-of-process over a Unix socket.

> **Naming status.** §5 is the freeze table. Entries marked **KEEP** are final.
> Entries marked **RENAME** and **NEW** are proposals awaiting sign-off — nothing has
> been renamed in code yet.

### 1. Registration SDK — the ten `REGISTER_*` macros

These are the complete set. A developer TU includes the listed public header, writes
bodies/descriptors, and emits one macro line. `tapid::InitRegistries()` uploads
everything to the device tables at startup. No core file is edited, ever.

| Macro | Public header | Plane | You register | Id keyspace |
|---|---|---|---|---|
| `REGISTER_WORKER_OP` | `tapid/worker_op.cuh` | `WorkerOp` | a `__device__ bool Body(TileCtx&)` + `KernelDescriptor` | `FuncType`, `< MAX_WORKER_OP` (256) |
| `REGISTER_SOP` | `tapid/sop.cuh` | `Sop` | a `SOP` stage-plan descriptor (pure data) | `BlockClass`, `< MAX_BLOCK_CLASS` (64) |
| `REGISTER_TILE_STRATEGY` | `tapid/sop.cuh` | `TileStrategy` | a `PlanTilesFn` + `DecodeTileFn` pair for a non-`Uniform` tiling | `StageShape` |
| `REGISTER_SOP_TILING` | `tapid/sop.cuh` | `SopTiling` | one `StageTilingFn` per SOP stage: realized `{shape, dep, rows, cols, inner_k, n_workers}` → job rectangle `{tile_rows, tile_cols}`. A SOP without one gets the SDK default (Uniform 128×128, RowReduce 128 rows × full width, Sequence all rows × 128) | `BlockClass` (the SOP's node kind) |
| `REGISTER_LAYER_SHAPE` | `tapid/layer_shape.cuh` | `LayerShape` | host-only composition logic: hyperparameters → one layer's `steps[]` + boundary demand | `LayerShapeId`, `< MAX_LAYER_SHAPE` (32) |
| `REGISTER_COORD_TRIGGER` | `tapid/coordination.cuh` | `CoordTrigger` | the condition that raises a coordination type | `ConditionType` |
| `REGISTER_REQUEST_OP` | `tapid/coordination.cuh` | `RequestOp` | requester-side leaves: `build` / `retract` / `finalize` | `CoordType`, `< MAX_COORD_TYPE` |
| `REGISTER_GRANT_OP` | `tapid/coordination.cuh` | `GrantOp` | provider-side leaves: `can_take` / `claim` / `propose_transport` / `finalize` / `retract_drain` | `CoordType` |
| `REGISTER_COORD_PROTOCOL` | `tapid/coordination.cuh` | `CoordProtocol` | the state machine + lifecycle + segment budgets tying a `CoordType` together | `CoordType` |
| `REGISTER_HOST_SIGNAL` | `tapid/coordination.cuh` | `HostSignal` | a host-side handler the device can raise (managed transport actions) | `< MAX_HOST_SIGNAL` |

**Registration-time validation is part of the contract.** `InitRegistries()` rejects a
duplicate id, an out-of-range id, a wrong payload size, an SOP failing the descriptor
envelope, a `Persistent` `CoordProtocol` that registers no `GrantOP.retract_drain`, and
a `REGISTER_SOP_TILING` whose strategy count differs from its SOP's `n_stages` or whose
node kind has no SOP. Loading a program additionally sweeps every stage strategy over
rows `0..kMaxTokens` and refuses the program if any answer breaks a mode invariant, the
80-list cap, the stage job cap, or the WorkerOP's `max_job_rows/cols/elems`.
Failures name the registration and abort startup rather than surfacing at run time.

### 2. Supporting SDK surface (not macros, but part of the boundary)

An op developer legitimately uses these. Everything else in `include/` is private core
and is rejected by `tests/ut/source_contracts/sdk_boundary_lint.sh`.

| Surface | Header | For |
|---|---|---|
| `TileCtx` + `.in(i)` / `.weight(i)` / `.out()` / `.tl` | `tapid/worker_op.cuh` | the operands a body reads; nothing is resolved by hand |
| `KernelDescriptor`, `KernelDimRule`, `WeightLayoutRule`, `KernelExtent` | `tapid/worker_op.cuh` | declaring arity, dependency and dim rule, and the largest job rectangle the body computes in one on-chip pass (`max_job_rows` / `max_job_cols` / `max_job_elems`, 0 = unbounded) |
| `ApplyDimRule`, `StageExtentFits`, `BuildTileCtx` | `tapid/worker_op.cuh` | the extent contract (host-testable) |
| `emit_row` | `tapid/worker_op.cuh` | in-body row emission (`WriteLocal` / `WriteRemote`) |
| `SOP`, `StageDependency`, `FetchRule`, `FanoutRule`, `WeightSource`, `OutputPcPolicy` | `tapid/sop.cuh` | the stage plan |
| `StageTilePlan`, `DecodedTile`, `TileStrategyInput` | `tapid/sop.cuh` | tile-strategy inputs/outputs |
| `TileQuery`, `TileChoice`, `StageTilingFn`, `DefaultStageTiling` | `tapid/tiling.cuh` (via `tapid/sop.cuh`) | SOP tiling strategy inputs/outputs and the SDK default |
| `PlanRect2D`, `DecodeRect2D`, `ResolveRectDependencies`, `DependencyKeysInPlan` | `tapid/sop.cuh` | rectangular tiling, the common case |
| `BeginRectTopologyValidation` / `AddRectTopologyTile` / `FinishRectTopologyValidation` | `tapid/sop.cuh` | proving a custom strategy covers its extent exactly once |
| `CoordUserView<T>`, `HostSignalView<T>` | `tapid/coordination.cuh` | typed views over the raw ABI user words |
| `LayerShapeId`, `Placement`, `BoundaryBudget` | `tapid/layer_shape.cuh` | layer-shape template authoring |
| `tapid::InitRegistries()`, `tapid::RegistryList()` | `tapid/registry.cuh` | startup upload; introspection |
| `tapid::PipelineBuilder` | `tapid/pipeline.cuh` | **internal mechanism.** `load_model` uses it. Not an op-authoring surface — the boundary lint rejects it in a drop-in TU |

### 2b. Python-side surface

`python/tapid/` is the Python face of core. It never imports model code — the boundary
is enforced by the Python half of `tests/ut/source_contracts/core_model_boundary.sh`.

| Surface | Where | For |
|---|---|---|
| `DaemonClient` and the wire types | `tapid/` (pure stdlib) | talking to a running `build/tapid` over the socket |
| `Abi`, `Session`, `DenseWeight`, `Pipeline`, `Node` | `tapid.bench.*` | driving `libtapid_py.so` in-process with ctypes (this is what `pdev.sh` runs) |
| `Case` | `tapid.bench.case` | one pipeline case: input, weights and oracle in one file |
| `discover(abi, cases_dir=DEFAULT_CASES_DIR)`, `load_cases_package(cases_dir)`, `run_case` | `tapid.bench.runner` | case discovery by **directory**: the directory is loaded as the package `pipeline_cases`, and every module in it exporting `build(abi) -> [Case]` contributes |
| `QWEN27B_ROLE_*`, `QWEN27B_WEIGHT_ROLES` | `models.model_assembly.qwen3_6_27b_dense.qwen27b` | model weight-role ids. They are **not** in `tapid.bench.abi`: the role vocabulary belongs to the model, not to core |

Cases live in `tests/st/models/pipeline_cases/` (the default `--cases-dir`), not inside
the `tapid` package, so adding one never touches the SDK:

```bash
scripts/pdev.sh example                                  # default cases directory
python3 -m tapid.bench --gpus 0 --cases-dir <other-dir>  # any other directory
```

A case module imports the SDK absolutely (`from tapid.bench.case import Case`) and its
neighbours relatively (`from . import fa`). Running the bench by hand needs both the
repo root and `python/` on `PYTHONPATH` — the repo root because cases import
`models.model_assembly.…`; `pdev.sh` sets both.

### 3. Control API — the capability matrix

Columns: the public C++ facade (`tapid::TapidRuntime`), the private-core host wrapper
it delegates to (`HostScheduler`), the in-process Python shim
(`libtapid_py.so` + `tapid.bench.Session`), the socket client
(`tapid.client.DaemonClient`), and the wire verb (`IpcRequestType`).

| Capability | `TapidRuntime` | `HostScheduler` | Python in-process | Python socket | IPC verb |
|---|---|---|---|---|---|
| **1. Token batch in** | `feed(InputBatch)` → `RequestHandle` | `SubmitToken(id, data, n, rows, cols, expert_hint)` | `Session.submit(...)` / `tapid_submit` | `DaemonClient.submit(...)` | `SubmitToken` `0x01` |
| &nbsp;&nbsp;↳ typed elements | ❌ | ❌ (F32 host path) | ❌ | `submit_typed(..., dtype)` | `SubmitTokenTyped` `0x09` |
| &nbsp;&nbsp;↳ device pointer in | ❌ **#69** | ❌ | ❌ (CPU f32 only) | ❌ | ❌ |
| **2. Compute result out** | `gather(handle)` → `OutputBatch` | `FetchResult(id, timeout)` | `Session.fetch(...)` / `tapid_fetch` | `DaemonClient.fetch(...)` | `FetchResult` `0x05` |
| &nbsp;&nbsp;↳ + TokenId sidecar | ✅ (in `OutputBatch`) | `FetchResultWithTokenIds(...)` | ❌ | ❌ (server-side only) | ❌ |
| &nbsp;&nbsp;↳ device pointer out | ❌ **#69** | ❌ | ❌ | ❌ | ❌ |
| **3. Coordination wheels** | `enable_coord` / `disable_coord` / `update_coord_params` | same three | ❌ | ❌ | ❌ |
| **4. Weights** | ❌ **gap** | `BindExpertPool(...)`, `IsExpertPoolBound()` | `Session.bind_expert_pool(...)` / `tapid_bind_expert_pool`, `expert_pool_bound` | ❌ **#89** | ❌ **#89** |
| **Program / model** | `load_model(ModelManifest)` | `set_program(SetProgramPayload)` | `Session.set_program(payload)` (+ `Pipeline`) | `set_pipeline(stages)` | `SetProgram` `0x08`, `SetPipeline` `0x02` |
| **Runtime config** | `update_config(field, value)` | `update_config(...)`, `update_directive(...)` | ❌ | `update_config(...)`, `update_directive(...)` | `UpdateConfig` `0x04`, `UpdateDirective` `0x03` |
| **Introspection** | `dump_config()` → `TapidConfigDump` | `ReadEnabledCoordSnapshot`, `ReadAgentRtCfg`, `ReadAgent*` debug readbacks | `Abi.registry()` / `tapid_registry_list`, `tapid_abi_sizes`, `active_device_count` | `ping()` | `Ping` `0x06` |
| **Lifecycle** | — (takes a launched `HostScheduler`) | `Initialize`, `LaunchAll`, `Shutdown`, `WaitForStop`, `IsAllStopped` | `tapid_open` / `tapid_launch` / `tapid_close` | `shutdown()` | `Shutdown` `0x07` |
| **Errors** | `HostCommandResult`, `ok` flags | `HostCommandResult`, `TensorShapeStatus`, `bool` | int status + `tapid_last_error()` → `TapidError` | `IpcStatus` + error string | `IpcStatus` |

CLI (`build/tapid`): `start`, `ping`, `status`, `stop`. That is the whole verb set.

### 4. What the matrix makes visible

Five holes, all real, four already tracked:

1. **The weight door is missing from the public facade** —
   [#95](https://github.com/Jianyu010/gpu_daemon/issues/95). `TapidRuntime` — the
   surface this README calls the runtime-facing control plane — has no weight entry
   point at all. A client must reach past it to `HostScheduler::BindExpertPool`, which
   `sdk_boundary_lint.sh` lists in `PRIVATE_CORE`. The supported path for the one
   action a real integration cannot skip is therefore "include a header the boundary
   lint forbids".
2. **The weight door is missing from IPC** — [#89](https://github.com/Jianyu010/gpu_daemon/issues/89).
   A device pointer is meaningless across processes, so this needs `cudaIpcGetMemHandle`
   on the exporter and `cudaIpcOpenMemHandle` on the server. Service mode therefore
   cannot be fed real weights today.
3. **Coordination is in-process only** —
   [#96](https://github.com/Jianyu010/gpu_daemon/issues/96). No socket verb, no Python
   binding. One of the three headline runtime wheels is reachable from C++ and nowhere
   else, so a `tapid start` daemon keeps whatever coordination state it booted with for
   its entire lifetime. Unlike #89 nothing here is a device pointer — these payloads are
   plain integer PODs, so it is framing plus a dispatch arm, not new mechanism.
4. **Every datapath copies through host memory** —
   [#69](https://github.com/Jianyu010/gpu_daemon/issues/69). Both `feed`/`gather` and
   the socket take host `const float*`. Weights get a device-pointer door; activations
   do not.
5. **The weight *payload* cannot describe a dense model, and the device half of the
   contract is missing entirely.** Holes 1–4 are about *reachability* — which surface
   can call the verb. This one is about *expressiveness*, and it was invisible until a
   dense model showed up. `ExpertMapLocal` (and the first cut of `WeightPoolDesc`
   below) is one allocation plus a flat `slot_id → element offset` table with **one
   dtype for the whole pool and no shape or stride**. That is sufficient for MoE only
   because experts are **uniform-shaped**: every expert's gate/up/down is the same
   size, which is exactly why the legacy uniform-stride addressing works and why the
   `ffn` gate case can pack three matrices into a single expert slot. Dense tensors are
   **not** uniform — `q_norm[256]`, `Wg[5120, 17408]`, `embed[248320, 5120]`,
   `lm_head[5120, 248320]` differ in rank, shape, stride and (in a real checkpoint)
   dtype. No flat offset table can address them.
   Symmetrically, the matrix above describes only the *host-side door*. The device-side
   half of the same contract — `WeightRef` → `TensorDesc` via
   `data_substrate.cuh::ResolveWeight` — is specified in
   `docs/architecture/phase5_engine/phase5b/IMPLEMENT_step1_weights_placement.md` §B3
   and is nowhere in this README. Binding and resolution are one contract and must be
   frozen together; freezing only the door is how two parallel weight paths get built.
   §5 below is amended accordingly.

There is also a **cosmetic inconsistency worth fixing while names are being frozen**:
`HostScheduler` mixes `PascalCase` (`SubmitToken`, `FetchResult`, `BindExpertPool`,
`LaunchAll`) with `snake_case` (`set_program`, `update_config`, `enable_coord`) on the
same class. `TapidRuntime` is uniformly `snake_case`.

### 5. Frozen names

**Convention, frozen:** `TapidRuntime` and every Python surface are `snake_case`.
`HostScheduler` is private core and keeps its historical spelling — it is not a public
API and does not need to churn.

| Concept | Current | Frozen name | Status |
|---|---|---|---|
| Token batch in | `feed` / `SubmitToken` / `submit` | **`feed`** (facade), `submit` (Python/IPC) | KEEP |
| Result out | `gather` / `FetchResult` / `fetch` | **`gather`** (facade), `fetch` (Python/IPC) | KEEP |
| Install a model | `load_model` | **`load_model`** | KEEP |
| Install a raw program | `set_program` | **`set_program`** — internal mechanism, stays off the facade (D6.7) | KEEP |
| Arm a coordination policy | `enable_coord` / `disable_coord` / `update_coord_params` | **unchanged** | KEEP |
| Tune a live field | `update_config` | **`update_config`** | KEEP |
| Introspect | `dump_config` | **`dump_config`** | KEEP |
| **Bind model weights** | `BindExpertPool` / `bind_expert_pool` | **`bind_weights`** / `BindWeights` | **RENAME** |
| Weight-bound predicate | `IsExpertPoolBound` / `expert_pool_bound` | **`weights_bound`** / `WeightsBound` | **RENAME** |
| Weight argument struct | *(6 loose args)* | **`WeightPoolDesc { base, capacity_bytes, bindings, n, device_mask }`** over **`WeightBinding { WeightRef ref; TensorDesc desc; }`** — see "Why the payload is a descriptor table" | **NEW** *(amended)* |
| Weight verb on the facade | *(absent, #95)* | **`TapidRuntime::bind_weights(logical_id, WeightPoolDesc)`** | **NEW** |
| Weight verb over IPC | *(absent, #89)* | **`IpcRequestType::BindWeights = 0x0A`** | **NEW** |
| Release a binding | *(absent)* | **`unbind_weights(logical_id)`** / `UnbindWeights` — same safe window as bind | **NEW** |
| Device-side resolution | `ResolveWeight(WeightRef) -> TensorDesc` (zero stub), `ResolveExpertWeightById` | **`ResolveWeight(WeightRef) -> TensorDesc`, one table, expert lookup is a keyed fast path over it** | **NEW** |
| Coordination over IPC | *(absent, #96)* | **`EnableCoord` / `DisableCoord` / `UpdateCoordParams`** | **NEW** |
| Device-pointer datapath | *(absent, #69)* | **`feed_device` / `gather_device`** | **NEW** |

**Why `bind_weights`, not `BindExpertPool`.** Three problems with the current name, and
the first is the one that forces the change:

* **"Expert" is MoE-specific.** Qwen3.6-27B is *dense*. A dense model still needs to
  hand TAPID a weight allocation, and calling that entry point `BindExpertPool` makes
  the API read as unavailable to exactly the model currently being ported. The
  mechanism is not expert-specific: it is *one allocation plus a table describing the
  regions inside it*. MoE keys those regions by expert id; a dense model keys them by
  layer and role. Nothing in the transport, the router-map rewrite, or the lifetime
  rules depends on which.
  *(Amended: the first cut of this section said the region **description** was also
  shared. It is not — see "Why the payload is a descriptor table" below. The keying is
  interchangeable; the per-region shape is not.)*
* **"Pool" is an implementation detail** of `ExpertMapLocal`, not a client concept.
  The client's mental model is "here are my weights, borrow them".
* **"Bind" is right and should stay.** It carries the ownership semantics exactly:
  TAPID *borrows*, `take_ownership` is not exposed, and the caller must keep the
  allocation alive. `load`, `upload`, or `set` would all imply a copy or a transfer of
  ownership that does not happen.

**Why the payload is a descriptor table, not a flat offset list.** The first cut of this
section froze `WeightPoolDesc { base, slot_ids, offsets_elems, n, dtype }` — a rename of
`ExpertMapLocal`. Hole 5 in §4 is why that shape does not survive contact with a dense
model. The frozen payload is therefore:

```cpp
// One logical tensor inside the bound allocation.
struct WeightBinding {
    WeightRef  ref;     // (layer_idx, role, expert_id, shard_id)
                        //   dense: expert_id == WEIGHT_EXPERT_NONE
                        //   MoE:   expert_id is the routed id — the "slot_id" reading
    TensorDesc desc;    // offset_bytes (FROM base), nbytes, dtype, shape, stride
};

struct WeightPoolDesc {
    void*                base;            // CALLER-OWNED device pointer — TAPID borrows
    uint64_t             capacity_bytes;  // extent of `base`; every binding must fit
    const WeightBinding* bindings;
    uint32_t             n;
    uint64_t             device_mask;     // logical devices this description applies to
};
```

Four consequences, each of which fixes something the flat form got wrong:

* **`dtype` moves from the pool to the tensor.** Real checkpoints are mixed — BF16
  projections beside FP32 norm scales. One pool-wide dtype cannot express that, and
  `ExpertMapLocal.dtype` is already in tension with the multi-dtype work (#71).
* **The offset unit becomes BYTES, not ELEMENTS.** The old freeze said "ELEMENTS, never
  bytes", which was right *while* one dtype covered the pool; once dtype is per tensor,
  "elements" is ambiguous about which one. `TensorDesc::offset_bytes` is already the ABI
  spelling, and it is `uint64_t` — which also retires the `uint32_t` element-offset
  overflow trap (a 96 GiB pool wraps a 32-bit element count).
* **Ownership becomes a documented property of `base`, not only prose.** `base` is a
  *caller-owned device pointer*. TAPID never allocates it, never frees it, and never
  copies through it. A convenience path that *does* allocate and copy from host memory
  is a separate, explicitly-named verb (`bind_weights_from_host`) for tests and the CLI
  — it is not the default and must not be the only path, because both real weight
  producers (vLLM and the in-process Python loop) already hold their tensors **on the
  device**.
* **MoE and dense stop being two mechanisms.** MoE = every binding carries a real
  `expert_id` and the shapes happen to be uniform; dense = `expert_id ==
  WEIGHT_EXPERT_NONE` and the shapes differ per role. One `ResolveWeight` serves both;
  `ResolveExpertWeightById` becomes a keyed fast path over the same table rather than a
  parallel universe. Any new `WeightSource` that needs its own loader, its own resolver
  and its own ownership rule is a sign this contract was bypassed, not extended.

`WeightRef.shard_id` stays reserved for TP; `device_mask` is what a pipeline/TP adapter
uses to say "this tensor only exists on these logical devices", so the caller does not
have to loop `bind_weights` per device with hand-sliced arguments.

**Reserved IPC verb ids** (so the next verb is not invented ad hoc):

| Id | Verb | Status |
|---|---|---|
| `0x01`–`0x09` | `SubmitToken` … `SubmitTokenTyped` | in use |
| `0x0A` | `BindWeights` | reserved — #89 |
| `0x0B` | `WeightsBound` | reserved — query |
| `0x0C` | `EnableCoord` | reserved |
| `0x0D` | `DisableCoord` | reserved |
| `0x0E` | `UpdateCoordParams` | reserved |
| `0x0F` | `DumpConfig` | reserved |

Whoever implements #89 takes `0x0A`/`0x0B` and nothing else.

### 6. Where to read further

* [`scripts/README.md`](scripts/README.md) — how the three development loops build and
  run what you register, and which mechanism each one exercises.
* [`docs/tasks/vLLM_Qwen3-6-27B/HOWTO_run_kernels.md`](docs/tasks/vLLM_Qwen3-6-27B/HOWTO_run_kernels.md)
  — the task-oriented guide to writing a WorkerOP or SOP.
* `include/tapid/*.cuh` — the eight public headers. If it is not in one of them, it is
  not API.

---

## File Structure

```text
include/tapid/                        public SDK headers — the only headers models/ may include
  worker_op.cuh sop.cuh coordination.cuh registry.cuh pipeline.cuh layer_shape.cuh
  runtime_api.cuh runtime_tensor.cuh tiling.cuh stage_tiling.cuh weights.cuh weights_host.cuh
include/core/                         core internals — models/ and tests/ must not include these
  shared/config.cuh                   compile-time constants (N_DEVICES, expert dims, buffer sizes)
  shared/buffer_types.cuh             all shared structs: TokenInBuffer, JobQueue, ExpertRouterMap, …
  shared/auxiliary.cuh                status enums (thread-layout / staging templates moved to tools/)
  shared/device_config.cuh            DeviceConfig __constant__ struct — per-device state bundle
  shared/ipc_protocol.h               Unix Domain Socket wire protocol (framing + payload structs)
  host_side/device_agent.cuh          host-side per-GPU manager (alloc, launch, host threads)
  host_side/host_scheduler.cuh        multi-GPU coordinator (peer access, routing, data feeder)
  host_side/ipc_server.cuh            IpcServer — host-side socket adapter over HostScheduler APIs
  device_side/daemon/scheduler_daemons.cuh    JobIssuer, ScoreBoardWatcher
  device_side/daemon/coordinate_daemons.cuh   CoordRequester/Tracker, CoordProvider/GrantTracker
  device_side/worker/workers.cuh              PersistentCore
src/core/                             mirrors include/core/ (shared/host_side/device_side), plus:
  apps/tapid_main.cu                  tapid service CLI: start | ping | status | stop (build/tapid)
tools/                                leaf helpers core and models both depend on (std/CUDA only)
  thread_layout.cuh tile_staging.cuh device_clock.cuh
models/                                model-specific code — depends only on tapid/, tools/, models/
  workerop/common/                    Tier-1 built-in WorkerOPs (MatrixSum, Gemm, Softmax, …)
  workerop/qwen3_6_27b_dense/         Qwen3.6-27B WorkerOP bodies (one .cu per op)
  sop/common/                         built-in SOPs (Legacy/TestA/TestB)
  sop/qwen3_6_27b_dense/              Qwen3.6-27B SOP descriptors + tiling
  model_assembly/qwen3_6_27b_dense/   model_spec.cuh, hf_format.{cuh,cu}, prefill.py, qwen27b.py
tests/st/core/tapid_test_main.cu      self-test app entry point (build/tapid_test)
tests/ut/python/                      ABI guard + live client tests
python/tapid/                         Python client library (DaemonClient, types, protocol) — pure stdlib
  bench/                              ctypes harness over libtapid_py.so (pdev.sh drives this)
tests/st/models/pipeline_cases/       pdev.sh cases — the default --cases-dir
scripts/                              one-shot entry points: run_gates.sh kdev.sh sdev.sh pdev.sh gen_golden.py
  benchmark/                          latency / throughput / profiling tooling and op_body_bench.cu
  research/eplb_sim/                  MoE EPLB simulation (archival; unrelated to the dense path)
  migrate/                            relayout tool + per-phase path maps; deleted once in-flight branches land
```

See [`models/README.md`](models/README.md), [`tests/README.md`](tests/README.md) and
[`docs/PATH_MIGRATION.md`](docs/PATH_MIGRATION.md) for the full old→new path map from
the pre-relayout tree.

---

## On-Device Architecture

All state is accessed via `extern __constant__ DeviceConfig d_config` — zero kernel arguments.

### 1. Job Scheduling — Daemon-Worker Layer

```text
Block 0   JobIssuer           fetches B_READY input → tiles into Jobs → enqueues onto per-worker JobQueues
Block 1   ScoreBoardWatcher   polls ScoreBoards → recycles input/output buffers when all jobs finish
Block 6   HostCommandDecoder consumes runtime pipeline commands
Blocks N_DAEMON_BLOCKS…N_DAEMON_BLOCKS+N-1
          Worker × 100 each dequeues its own JobQueue → FindExpertById → GEMMCompute
```

**Per-worker dedicated queues:** each of the 100 workers owns one `JobQueue` (capacity 128). The JobIssuer distributes tiles round-robin (`tile_idx % N_WORKERS`), so every worker dequeues from its private queue with no contention. There is no shared dequeue lock.

**Job lifecycle:**

```text
JobIssuer                        Worker[k]               ScoreBoardWatcher
    │                                │                           │
    ├─ FetchBuffer(B_READY) ─► B_INUSE                          │
    ├─ alloc ScoreBoard (n_jobs_expected = T)                    │
    ├─ alloc TokenOutBuffer                                      │
    ├─ tile & enqueue ──────────────►│                          │
    │   (round-robin to jq[k])       │                          │
    │                           dequeue Job                      │
    │                           GEMMCompute                      │
    │                           sb->n_jobs_finished++            │
    │                                │         CheckJobDone(sb) == true
    │                                │         out → B_READY
    │                                │         in  → B_CLEANED
```

### 2. CoordRequester–CoordProvider Coordination — Non-Host Orchestration

```text
Block 2   CoordRequester       hotspot detection (ScoreBoard occupancy ≥ threshold) → posts CR_PENDING
Block 3   CoordRequestTracker  drives the requester side of the CoordRequest state machine
Block 4   CoordProvider        idle detection → scans peer CoordRequestQueues → posts CoordGrant
Block 5   CoordGrantTracker    drives the provider side; triggers host action; updates router map
```

**GPU-initiated host action:** when Block 5 confirms a grant (CG_GRANTED), it writes a `HostActionInstruction` into a pinned-mapped `HostActionQueue` and spin-waits until the host's `ActionMonitor` thread sets `instr.done = 1` after `cudaStreamSynchronize`. Only then does Block 5 call `SwapStateActivator()` to mark the swap slot active and update the `ExpertRouterMap`. This ensures the DataFeeder never routes tokens to a provider before its weights have arrived.

#### CoordRequest state machine (one slot per active request, lives on requester's device)

```text
CR_EMPTY
  │  [Block 2 – hotspot detected, home device only]
  ▼
CR_PENDING ──[Block 4 peer CAS]──► CR_CLAIMED
  │                                    │
  │                          [Block 3 CAS CG_PENDING→CG_GRANTED]
  │                                    ▼
  │                               CR_GRANTED
  │                                    │
  │                          [Block 5 host action done → SwapStateActivator]
  │                                    ▼
  │                               CR_FULFILLED
  │                                    │
  │         [Block 3: hotspot persists?]│[hotspot gone → CAS CG_ACTIVE→CG_REVOKED]
  │                                    ▼
  │                               CR_STALED
  │                                    │
  │                    [Block 5 P2P-writes CR_CANCELED after drain]
  │                                    ▼
  │                               CR_CANCELED
  │                                    │
  │                          [Block 3 cleans slot]
  └────────────────────────────────────▼
                                   CR_EMPTY
```

#### CoordGrant state machine (one slot per active grant, lives on provider's device)

```text
CG_EMPTY
  │  [Block 4 – idle, claim succeeded]
  ▼
CG_PENDING ──[provider busy?]──► CG_ABORTED ──[Block 5 cleanup]──► CG_EMPTY
  │
  │  [Block 3 CAS → CG_GRANTED]
  ▼
CG_GRANTED ──[provider busy?]──► CG_ABORTED
  │
  │  [Block 5: TriggerHostAction → spin-wait → SwapStateActivator]
  ▼
CG_ACTIVE
  │  [provider idle too long → self-revoke]    [requester revokes]
  ├──────────────────────────────────────────► CG_REVOKED
  │                                                │
  │                             [Block 5: clear router map]
  │                             [Block 5: JobDrainer – wait n_act_job==0]
  │                             [Block 5: P2P-write CR_CANCELED to requester]
  │                             [Block 5: free swap slot, clean grant]
  └──────────────────────────────────────────────► CG_EMPTY
```

#### Coordination sequence (Device A overloaded, Device B idle)

```text
Device A (overloaded)                              Device B (idle)
─────────────────────                              ───────────────
Block 2: pending ≥ HOTSPOT_SB_THRESHOLD
Block 2: post CR_PENDING ─────────────────────────►
                                                   Block 4: scan peer CRQ, find CR_PENDING
                                                   Block 4: CAS CR_PENDING → CR_CLAIMED
                                                   Block 4: alloc swap slot (SE_MIGRATING)
                                                   Block 4: post CG_PENDING
Block 3: CAS CG_PENDING → CG_GRANTED, CR_GRANTED ◄─
                                                   Block 5: sees CG_GRANTED
                                                   Block 5: write HostActionInstruction → HostActionQueue
                                                   Block 5: spin-wait done == 1
                                                       │
                                          ┌────────────┘
                                          │ [Host ActionMonitor thread]
                                          │ cudaMemcpyPeerAsync(weights A→B)
                                          │ cudaStreamSynchronize
                                          │ instr.done = 1
                                          └───────────────────────────────────────────►
                                                   Block 5: SwapStateActivator
                                                     router_map[expert][B] = 1  (SE_ACTIVE)
                                                     CR_FULFILLED
──────────────────────────────────────────────────────────────────────────────────────────
DataFeeder: eligible = {A, B} → shortest-queue round-robin to both devices
```

---

## Host Threads (per GPU unless noted)

| Thread                     | Role                                                                                   |
| -------------------------- | -------------------------------------------------------------------------------------- |
| `DrainTokenQueue`          | FIFO dequeue → `cudaMemcpy` into next clean `TokenInBuffer`                            |
| `MonitorAndMoveDataToHost` | reads finished `TokenOutBuffer` (B_READY), validates results, zeroes and recycles      |
| `ActionMonitor`            | polls `HostActionQueue`; executes `cudaMemcpyPeerAsync`; signals `done=1` to GPU       |
| `DataFeeder` *(shared)*    | phase-driven token feeder; routes each expert to eligible devices via `ExpertRouterMap`|

---

## Buffer Lifecycle

```text
TokenInBuffer

  B_CLEANED ──[DrainTokenQueue]──► B_FILLING ──► B_READY
      ▲                                               │
      │                                     [JobIssuer claims] → B_INUSE → B_STALED
      │                                                                         │
      └──────────────────────[ScoreBoardWatcher zeroes matrix]──────────────────┘


TokenOutBuffer

  B_CLEANED ──[JobIssuer allocates]──► B_FILLING ──► B_READY
      ▲                                                   │
      └──[MonitorAndMoveDataToHost reads + zeroes]────────┘
```

---

## Build

```bash
make            ARCH=sm_80      # default test binary  → build/tapid_test
make tapid      ARCH=sm_80      # service daemon CLI    → build/tapid
make ipc-e2e    ARCH=sm_80      # IPC end-to-end runner → build/ipc_e2e_runner
make phase4-e2e ARCH=sm_80      # RuntimeConfig E2E     → build/phase4_e2e_runner

./build/tapid_test <gpu0> <gpu1> <gpu2>          # standalone self-test (no socket)
./build/tapid start <gpu0> <gpu1> <gpu2>          # the service (see Usage above)
```

`ARCH` defaults to `sm_80` (A100); set it to your GPU (Ada / L20X = `sm_89`, Hopper =
`sm_90`). All binaries take exactly `N_DEVICES` (`include/core/shared/config.cuh`,
default 3) physical GPU indices. `MODEL` (default `qwen3_6_27b_dense`) selects which
`models/workerop/$(MODEL)/` and `models/sop/$(MODEL)/` directory gets linked in
alongside the always-linked `models/*/common/`. Run `make clean && make` when
switching build environments (e.g., macOS → Docker).

### Tests

```bash
./build/ipc_e2e_runner 0 1 2 --all          # full IPC coverage (10 cases)
python3 tests/ut/python/test_protocol_abi.py   # wire-ABI guard (no GPU needed)
TAPID_SOCKET=/tmp/tapid.sock python3 tests/ut/python/test_daemon_client.py   # live client (daemon must be running)

python3 -m pytest -q tests/ut/python        # the same python unit tree, run as a whole
make test-python-unit                       # equivalent, via the Makefile wrapper
scripts/run_gates.sh                        # the broader CPU+GPU gate sweep (core + SDK + source contracts)
```

A Qwen3.6-27B WorkerOP / SOP / pipeline change goes through the three development
loops instead — `scripts/kdev.sh` (one WorkerOP body vs. a golden), `scripts/sdev.sh`
(a SOP's stage plan through the real daemons), `scripts/pdev.sh` (the same engine,
driven and weight-bound from Python). See [`scripts/README.md`](scripts/README.md)
for what each one actually builds and runs, and
[`scripts/benchmark/`](scripts/benchmark/) for latency/throughput/profiling tooling
once a kernel is green.
