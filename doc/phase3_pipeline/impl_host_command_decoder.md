# Phase 3 — HostCommandDecoder Daemon

## Role

`HostCommandDecoder` is a new daemon block (Block 6, shifting workers to Block 7+) that
is the sole on-device consumer of the `HostCommandQueue`. It owns the `PipelineDescriptor`
write path and (in Phase 4) the `EventRegistry` write path.

The host-side command serialization thread is the sole producer. This is a SPSC queue —
no CAS needed on the producer side; `ready` flags provide the handshake.

---

## HostCommandQueue Structure

```cpp
struct HostCommand {
    enum Type : uint8_t {
        SET_PIPELINE,
        UPDATE_DIRECTIVE,
        UPDATE_EVENT,      // Phase 4
        REGISTER_EVENT,    // Phase 4
    } type;
    uint8_t  payload[CMD_PAYLOAD_BYTES];   // type-specific serialized params
    cuda::atomic<uint32_t, cuda::thread_scope_system> ready;
    // 0 = empty slot, 1 = pending (host wrote), 2 = consumed (decoder acked)
};

struct HostCommandQueue {
    HostCommand slots[CMD_QUEUE_DEPTH];
};
```

`ready` field uses `thread_scope_system` because both host CPU and device GPU read it.
There is no ring buffer head/tail because the queue is SPSC and CMD_QUEUE_DEPTH is small
(32). The decoder scans all slots each iteration.

---

## HostCommandDecoder Loop

```cpp
__device__ void HostCommandDecoder()
{
    while (ShouldRun()) {
        for (int i = 0; i < CMD_QUEUE_DEPTH; i++) {
            HostCommand& cmd = d_config.hcq->slots[i];
            if (cmd.ready.load(cuda::memory_order_acquire) != 1) continue;

            switch (cmd.type) {
                case HostCommand::SET_PIPELINE:
                    ApplySetPipeline(cmd.payload);
                    break;
                case HostCommand::UPDATE_DIRECTIVE:
                    ApplyUpdateDirective(cmd.payload);
                    break;
                case HostCommand::UPDATE_EVENT:
                    ApplyUpdateEvent(cmd.payload);   // Phase 4
                    break;
                case HostCommand::REGISTER_EVENT:
                    ApplyRegisterEvent(cmd.payload); // Phase 4
                    break;
            }

            cmd.ready.store(2, cuda::memory_order_release);  // ack to host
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
void DeviceAgent::SendCommand(HostCommand::Type type, const void* payload, size_t size) {
    // Find a slot with ready == 0 or ready == 2 (consumed)
    for (int i = 0; i < CMD_QUEUE_DEPTH; i++) {
        auto& cmd = h_hcq_->slots[i];
        uint32_t expected = 0;
        if (cmd.ready.compare_exchange_strong(expected, 0,
                std::memory_order_acquire, std::memory_order_acquire)) {
            cmd.type = type;
            memcpy(cmd.payload, payload, size);
            std::atomic_thread_fence(std::memory_order_release);
            cmd.ready.store(1, std::memory_order_release);
            return;
        }
    }
    // Queue full: caller must retry or handle backpressure
}
```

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

Packed into `CMD_PAYLOAD_BYTES` (128 bytes). With `MAX_PIPELINE_STAGES=16` and
`StageDirective` at ~20 bytes each, this fits in 8 stages. Increase `CMD_PAYLOAD_BYTES`
if more stages are needed.

---

## UPDATE_DIRECTIVE Payload

```cpp
struct UpdateDirectivePayload {
    uint32_t      stage_idx;
    DirectiveType tiling;
    uint32_t      tile_mb;
    uint32_t      tile_nb;
    uint32_t      tile_kb;
};
```

`HostCommandDecoder` patches only `stages[stage_idx]`, bumps version.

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
