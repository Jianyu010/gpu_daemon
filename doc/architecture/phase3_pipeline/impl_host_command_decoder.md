# Phase 3 — HostCommandDecoder Daemon

## Role

`HostCommandDecoder` is a new daemon block (Block 6, shifting workers to Block 7+) that
is the sole on-device consumer of the `HostCommandQueue`. It owns the `PipelineDescriptor`
write path (Phase 3) and the HBM `RuntimeConfig` write path (Phase 4).

The host-side command serialization thread is the sole producer. This is a SPSC queue —
no CAS needed on the producer side; `ready` flags provide the handshake.

---

## HostCommandQueue Structure

```cpp
struct HostCommand {
    enum Result : uint32_t {
        OK,
        ERR_INVALID_TYPE,
        ERR_INVALID_PAYLOAD,
        ERR_INVALID_STAGE,
        ERR_TIMEOUT,
    };

    enum Type : uint8_t {
        SET_PIPELINE,
        UPDATE_DIRECTIVE,
        UPDATE_EVENT,      // Phase 4
        REGISTER_EVENT,    // Phase 4
    } type;
    uint8_t  payload[CMD_PAYLOAD_BYTES];   // type-specific serialized params
    cuda::atomic<uint32_t, cuda::thread_scope_system> result;
    cuda::atomic<uint32_t, cuda::thread_scope_system> ready;
    // ready: 0 = empty slot, 1 = pending (host wrote), 2 = complete (result valid)
};

struct HostCommandQueue {
    HostCommand slots[CMD_QUEUE_DEPTH];
};
```

`ready` and `result` use `thread_scope_system` because both host CPU and device GPU read
them. There is no ring buffer head/tail because the queue is SPSC and CMD_QUEUE_DEPTH is
small (32). The decoder scans all slots each iteration.
`CMD_PAYLOAD_BYTES` = 328; see SET_PIPELINE Payload section for sizing rationale.

---

## HostCommandDecoder Loop

```cpp
__device__ void HostCommandDecoder()
{
    while (ShouldRun()) {
        for (int i = 0; i < CMD_QUEUE_DEPTH; i++) {
            HostCommand& cmd = d_config.hcq->slots[i];
            if (cmd.ready.load(cuda::memory_order_acquire) != 1) continue;

            uint32_t result = HostCommand::OK;
            switch (cmd.type) {
                case HostCommand::SET_PIPELINE:
                    result = ApplySetPipeline(cmd.payload);
                    break;
                case HostCommand::UPDATE_DIRECTIVE:
                    result = ApplyUpdateDirective(cmd.payload);
                    break;
                case HostCommand::UPDATE_EVENT:
                    result = HostCommand::ERR_INVALID_TYPE; // Phase 4
                    break;
                case HostCommand::REGISTER_EVENT:
                    result = HostCommand::ERR_INVALID_TYPE; // Phase 4
                    break;
                default:
                    result = HostCommand::ERR_INVALID_TYPE;
                    break;
            }

            cmd.result.store(result, cuda::memory_order_release);
            cmd.ready.store(2, cuda::memory_order_release);  // completion visible to host
        }
        __nanosleep(NANOSLEEP_POLL_DELAY_NS);
    }
}
```

`ApplySetPipeline` and `ApplyUpdateDirective` use the seqlock write protocol described
in [impl_pipeline_descriptor.md](impl_pipeline_descriptor.md):
fetch_add(version, 1) → write fields → `__threadfence_system()` → fetch_add(version, 1).

---

## Host-Side Command Serialization Thread

A new thread in `DeviceAgent` (or `HostScheduler`) exposes a command API:

```cpp
HostCommand::Result DeviceAgent::SendCommand(
    HostCommand::Type type, const void* payload, size_t size, uint64_t timeout_ns) {
    // SPSC: host is sole producer. Find a slot that is empty (0) or consumed (2).
    // Write payload BEFORE storing ready=1; the release store is the visibility signal.
    for (int i = 0; i < CMD_QUEUE_DEPTH; i++) {
        auto& cmd = h_hcq_->slots[i];
        uint32_t state = cmd.ready.load(std::memory_order_acquire);
        if (state != 0 && state != 2) continue;   // slot still pending or mid-write
        cmd.type = type;
        memcpy(cmd.payload, payload, size);
        cmd.result.store(HostCommand::OK, std::memory_order_relaxed);
        // release: ensures type/payload writes are visible before decoder sees ready==1
        cmd.ready.store(1, std::memory_order_release);
        while (cmd.ready.load(std::memory_order_acquire) != 2) {
            if (TimedOut(timeout_ns)) return HostCommand::ERR_TIMEOUT;
        }
        return static_cast<HostCommand::Result>(
            cmd.result.load(std::memory_order_acquire));
    }
    return HostCommand::ERR_TIMEOUT;  // queue remained full until caller's timeout policy fired
}
```

**Correctness notes:**
- SPSC guarantee means only one thread ever writes to a slot, so a plain load + store
  (not CAS) is safe. A CAS(0→1) placed *before* the payload write would expose the slot
  to the decoder before the payload is ready — do not use that pattern here.
- `ready==2` slots are safe to reuse: the decoder already stored 2 with release ordering,
  and our acquire load of `state` synchronizes with that store. `ready==2` also means
  `result` is valid.
- The redundant `std::atomic_thread_fence(release)` before `store(1, release)` that
  appeared in an earlier draft is unnecessary; the release store is sufficient.
- Status-bearing completion is part of D7: unknown command types, invalid payloads, and
  invalid stage indices return explicit result codes instead of being silently consumed.

Pipeline and directive update methods on `HostScheduler` (or eventually `DaemonClient`)
serialize their parameters into `payload` bytes and call `SendCommand`.

---

## SET_PIPELINE Payload

```cpp
struct SetPipelinePayload {
    uint32_t     n_stages;
    StageDirective stages[MAX_PIPELINE_STAGES];
};
```

`sizeof(StageDirective)` = **20 bytes**:
  FuncType:1 + DirectiveType:1 + StageDependency:1 + _pad:1 + KernelParams union:16
  (KernelParams union width = GemmParams = 3×uint32 + 4×uint8 = 16 bytes).

Per-stage output shapes are **not** in the static payload (G2 resolution). The host
cannot know token-count-dependent extents (e.g., tokens routed to a specific expert)
at `SET_PIPELINE` time. Runtime shapes live in `ScoreBoard`/`BatchContext` records and
are filled by `JobIssuer` and workers per batch.

`sizeof(SetPipelinePayload)` = 4 + 16×20 = 324 bytes; rounded to **328** bytes.
`CMD_PAYLOAD_BYTES` must be ≥ 324; set to **328** (next multiple of 8).
(History: 128 → 264 → 456 [rejected: included static StageShapeInfo] → 328.)

---

## UPDATE_DIRECTIVE Payload

```cpp
struct UpdateDirectivePayload {
    uint32_t      stage_idx;
    DirectiveType tiling;
    StageDependency dep;
    KernelParams  params;   // union; host fills only the branch matching stage func
};
```

`HostCommandDecoder` validates `stage_idx`, patches `tiling`, `dep`, and `params` only,
then bumps the descriptor version using the seqlock writer protocol. The stage function
itself is changed by `SET_PIPELINE`, not by `UPDATE_DIRECTIVE`.

---

## Block Renumbering

Adding Block 6 (HostCommandDecoder) shifts all workers:

```
Before Phase 3:
  Block 0: JobIssuer
  Block 1: ScoreBoardWatcher
  Block 2: HelpRequester
  Block 3: HelpRequestTracker
  Block 4: HelpProvider
  Block 5: HelpGrantTracker
  Blocks 6+: Workers

After Phase 3:
  Block 0: JobIssuer
  Block 1: ScoreBoardWatcher
  Block 2: HelpRequester
  Block 3: HelpRequestTracker
  Block 4: HelpProvider
  Block 5: HelpGrantTracker
  Block 6: HostCommandDecoder  ← NEW
  Blocks 7+: Workers           ← shifted
```

Change `N_DAEMON_BLOCKS` from 6 to 7 in `config.cuh`. The `omni_entry` switch
and `PersistentCore` worker index calculation (`blockIdx.x - N_DAEMON_BLOCKS`)
update automatically.
