# TAPID / gpu_daemon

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

For a run with no model, `build/tapid_test 0 1 2` is the self-test binary: it stands up a
`SyntheticExpertPool` and feeds itself. `TAPID_SYNTHETIC_EXPERTS=1` forces synthetic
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
    rt.set_pipeline([StageDirective(FuncType.Gemm)])      # shape the pipeline (optional)
    rt.update_config(ConfigField.HotspotSbThreshold, 2)   # tune a runtime parameter

    rt.submit(request_id=1, data=[1.0] * (8192 * 8192), expert_hint=1)
    result = rt.fetch(request_id=1, timeout_ms=15000)     # blocks until the GPU is done
    print(len(result), result[0])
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

See [`doc/phase4p5_ipc_socket/`](doc/phase4p5_ipc_socket/OVERVIEW.md) for the wire protocol
and design, and [`doc/grand_roadmap.html`](doc/grand_roadmap.html) for the phase roadmap.

---

## File Structure

```text
include/
  config.cuh                  compile-time constants (N_DEVICES, expert dims, buffer sizes)
  buffer_types.cuh             all shared structs: TokenInBuffer, JobQueue, ExpertRouterMap, …
  auxiliary.cuh                thread layout helpers, status enums
  device_config.cuh            DeviceConfig __constant__ struct — per-device state bundle
  device_agent.cuh / .cu       host-side per-GPU manager (alloc, launch, host threads)
  host_scheduler.cuh / .cu     multi-GPU coordinator (peer access, routing, data feeder)
  scheduler_daemons.cuh / .cu  JobIssuer, ScoreBoardWatcher
  coordinate_daemons.cuh / .cu CoordRequester, CoordRequestTracker, CoordProvider, CoordGrantTracker
  workers.cuh / .cu            PersistentCore
  ipc_protocol.h               Unix Domain Socket wire protocol (framing + payload structs)
  ipc_server.cuh / .cu         IpcServer — host-side socket adapter over HostScheduler APIs
src/main.cu                    default test entry point (build/tapid_test)
src/tapid_main.cu              tapid service CLI: start | ping | status | stop (build/tapid)
python/tapid/                  Python client library (DaemonClient, types, protocol) — pure stdlib
python/tests/                  ABI guard + live client tests
```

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
`sm_90`). All binaries take exactly `N_DEVICES` (config.cuh, default 3) physical GPU
indices. Run `make clean && make` when switching build environments (e.g., macOS → Docker).

### Tests

```bash
./build/ipc_e2e_runner 0 1 2 --all          # full IPC coverage (9 cases)
python3 python/tests/test_protocol_abi.py   # wire-ABI guard (no GPU needed)
TAPID_SOCKET=/tmp/tapid.sock python3 python/tests/test_daemon_client.py   # live client (daemon must be running)
```
