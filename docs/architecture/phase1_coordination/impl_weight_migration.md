# Phase 1 — Weight Migration & Drain Handshake

## Why Host-Relay for Weight Transfer

Expert weight tensors are O(GB) per expert. Streaming them through SM shared memory
pipes (GPU-to-GPU direct copy through compute cores) would:
1. Occupy SM resources needed for inference compute.
2. Saturate PCIe/NVLink bandwidth in a way that competes with job data.

Instead, the GPU writes a `HostMemcpyInstruction` into a pinned-mapped queue and blocks
waiting for the host to execute `cudaMemcpyPeerAsync` on a dedicated stream. The GPU's
blocking wait is in a daemon block (HelpGrantTracker, Block 5) — it does not block
worker blocks or other daemons.

---

## HostMemcpyQueue Protocol

```
GPU (HelpGrantTracker)                Host (MemcpyMonitor thread)
─────────────────────                 ────────────────────────────

TriggerHostMemcpy():
  CAS hmq.tail → reserve slot
  write instr fields:
    src, dst, size
    src_gpu, dst_gpu
    swap_slot_idx
    done.store(0)
  __threadfence_system()
  hmq.count.fetch_add(1)
                                      polls hmq.count > 0
                                      reads instr (all fields stable after count++)
                                      cudaMemcpyPeerAsync(dst, dst_gpu, src, src_gpu, size, stream)
                                      cudaStreamSynchronize(stream)
                                      instr.done.store(1)
                                      __threadfence_system()

  spin: while done.load() == 0
  hmq.head.fetch_add(1)
  hmq.count.fetch_sub(1)
  SwapStateActivator(grant, req, swap_slot)
```

`HostMemcpyInstruction.done` uses `thread_scope_system` so both GPU and CPU can
observe the transition atomically.

---

## SwapStateActivator

Called immediately after `TriggerHostMemcpy` returns (weight copy confirmed):

```cpp
__device__ void SwapStateActivator(HelpGrant& grant, HelpRequest& req, uint32_t swap_slot)
{
    // 1. Mark swap slot active (workers can now use this weight)
    d_config.local_sem->slots[swap_slot].status.store(SE_ACTIVE, release);

    // 2. Advertise in router map (DataFeeder now routes tokens here)
    d_config.router_map->expert_to_devices[grant.expert_id][d_config.self_device_id] = 1u;
    __threadfence_system();

    // 3. Signal requester that provider is now serving
    req.status.store(HR_FULFILLED, release);

    // 4. Transition grant to HG_ACTIVE (slot stays alive until retraction)
    grant.status.store(HG_ACTIVE, release);
}
```

**Critical ordering**: router map is updated BEFORE `HR_FULFILLED` is set. This ensures
`DataFeeder` only routes tokens here after `FindExpertById` on this device will succeed.
If reversed, tokens could arrive before weights are addressable.

---

## Drain Handshake (HostDrainSignal)

When a provider retracts (HG_REVOKED path), it must guarantee no new tokens for the
swap expert will arrive after it releases the swap weight buffer. The problem:

- Tokens already in the host-side `TokenQueue` (not yet memcpy'd to `TokenInBuffer`)
  can still arrive after the GPU clears the router map.
- `JobDrainer` only waits for GPU-side in-flight jobs, not host-queued ones.

The drain handshake solves this:

```
GPU (HelpGrantTracker, HG_REVOKED path):

  1. clear router map entry (DataFeeder stops routing NEW tokens here)
  2. __threadfence_system()
  3. drain_sig->expert_drain[expert].store(1)   ← signal host to flush
  4. __threadfence_system()
  5. spin: while drain_sig->expert_drain[expert].load() != 2  ← wait host ACK
  6. JobDrainer(swap_slot)                       ← wait GPU jobs drain
  7. req.status.store(HR_CANCELED)               ← notify requester
  8. free swap slot (SE_STALE → SE_EMPTY)
  9. drain_sig->expert_drain[expert].store(0)    ← reset for next use
```

```
Host (DrainTokenQueue thread):

  polls drain_sig->expert_drain[expert] == 1
  flushes all queued tokens for this expert from TokenQueue (drops or reroutes)
  drain_sig->expert_drain[expert].store(2)   ← ACK
```

After step 5 returns, no new tokens for this expert will enter `TokenInBuffer` (host
has flushed its queue and stopped routing to this device). After step 6, no GPU jobs
for this expert are in-flight. The swap weights are now safe to release.

**Reset in step 9 must happen before grant slot is cleared**, so a future swap of the
same expert starts with `drain_sig == 0` and doesn't interpret a stale signal.

---

## MemcpyMonitor Thread

One thread per DeviceAgent. Runs a polling loop:

```cpp
while (!stopped) {
    if (local_hmq->count.load() == 0) { sleep_briefly; continue; }

    uint32_t head = local_hmq->head.load();
    auto& instr = local_hmq->slots[head % capacity];

    if (instr.done.load() != 0) { sleep_briefly; continue; }  // already processed

    cudaSetDevice(instr.dst_gpu);
    cudaMemcpyPeerAsync(instr.dst, instr.dst_gpu,
                        instr.src, instr.src_gpu,
                        instr.size, memcpy_stream_);
    cudaStreamSynchronize(memcpy_stream_);

    instr.done.store(1, release);
    __threadfence_system();   // (via std::atomic_thread_fence with seq_cst)
}
```

The `cudaMemcpyPeerAsync` + `cudaStreamSynchronize` pair on a dedicated non-blocking
stream avoids interfering with the main inference stream.

---

## ExpertRouterMap

```cpp
struct ExpertRouterMap {
    uint32_t expert_to_devices[MAX_EXPERT_ID][N_DEVICES];
};
```

- Allocated by `HostScheduler` as a pinned-mapped buffer.
- Initialized at startup: `expert_to_devices[e][e / N_LOCAL_EXPERT_PER_DEVICE] = 1` (home mapping).
- Provider writes its column (`expert_to_devices[expert][self_device_id]`) only after
  `SwapStateActivator` confirms weight copy is done.
- Provider clears its column (`= 0`) at the start of the `HG_REVOKED` drain path.
- `DataFeeder` reads the map to find eligible devices for each incoming token.
- Under UVA, both host and all GPUs address the same pinned-mapped buffer.

No lock is needed on the router map because:
- Each device only writes its own column.
- DataFeeder reads are advisory (a stale `=1` entry causes a wasted send; a stale `=0`
  entry causes a missed routing opportunity — both are transient and self-correcting).
