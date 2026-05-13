# Phase 6 — NetworkProxyDaemon & NetworkDaemon

## Role

`NetworkProxyDaemon` (Block 7) is the on-device bridge for operations that SM cannot
reach via P2P or NVSHMEM. It mirrors the `HostMemcpyQueue` pattern from Phase 1:
GPU writes a command, host executes the operation, GPU polls done.

`NetworkDaemon` is a host thread (one per node, not per device) that processes
`CrossNodeCommandQueue` entries using UCX/RDMA.

---

## CrossNodeCommandQueue

```cpp
#define XNODE_CMD_QUEUE_DEPTH   16
#define XNODE_CMD_PAYLOAD_BYTES 256

struct CrossNodeCommand {
    enum Type : uint8_t {
        FETCH_HRQ,       // read remote HelpRequestQueue into local buffer
        POST_HELPGRANT,  // write HelpGrant back-pointers + CAS status on remote
        MIGRATE_WEIGHT,  // inter-node weight DMA (GPUDirect RDMA or host-bounce)
        CLUSTER_UPDATE,  // join/leave — apply topology change
    } type;
    uint32_t target_rank;
    uint8_t  payload[XNODE_CMD_PAYLOAD_BYTES];
    cuda::atomic<uint32_t, cuda::thread_scope_system> state;
    // EMPTY(0) → PENDING(1) → DONE(2)
};

struct CrossNodeResponseSlot {
    uint8_t  data[XNODE_CMD_PAYLOAD_BYTES];   // result data (e.g., fetched HRQ)
    cuda::atomic<uint32_t, cuda::thread_scope_system> ready;
};

struct CrossNodeCommandQueue {
    CrossNodeCommand     cmds[XNODE_CMD_QUEUE_DEPTH];
    CrossNodeResponseSlot responses[XNODE_CMD_QUEUE_DEPTH];
};
```

Both queues are pinned-mapped (accessible by GPU and host). Add to `DeviceConfig`:
```cpp
CrossNodeCommandQueue* xncq;
```

---

## NetworkProxyDaemon (Block 7)

```cpp
__device__ void NetworkProxyDaemon() {
    while (ShouldRun()) {
        for (int i = 0; i < XNODE_CMD_QUEUE_DEPTH; i++) {
            CrossNodeCommand& cmd = d_config.xncq->cmds[i];
            if (cmd.state.load(cuda::memory_order_acquire) != 1) continue;
            // Response slot [i] will be written by NetworkDaemon when cmd is done
            // GPU reads response in cmd.state == DONE path
            // cmd.state transitions: GPU writes PENDING(1), host writes DONE(2), GPU resets EMPTY(0)
        }
        __nanosleep(NANOSLEEP_POLL_DELAY_NS);
    }
}
```

GPU helper to post a command and block until DONE:
```cpp
__device__ void CrossNodeCmd_PostFetch(int peer_id, CrossNodeCommand::Type type,
                                        void* response_buf, size_t response_size) {
    // find empty slot
    for (int i = 0; i < XNODE_CMD_QUEUE_DEPTH; i++) {
        CrossNodeCommand& cmd = d_config.xncq->cmds[i];
        uint32_t expected = 0;
        if (!cmd.state.compare_exchange_strong(expected, 1, acq_rel, acquire)) continue;

        cmd.type        = type;
        cmd.target_rank = peer_id;
        __threadfence_system();

        // wait for NetworkDaemon to complete
        while (cmd.state.load(cuda::memory_order_acquire) != 2) {
            __nanosleep(NANOSLEEP_POLL_DELAY_NS);
        }

        // copy response data
        memcpy(response_buf, d_config.xncq->responses[i].data, response_size);
        cmd.state.store(0, cuda::memory_order_release);  // release slot
        return;
    }
    // queue full — caller must handle
}
```

---

## NetworkDaemon (Host Thread)

One thread per node (not per device). Owns UCX context + endpoint table.

```cpp
void HostScheduler::NetworkDaemon() {
    while (!stopped_) {
        for (int i = 0; i < XNODE_CMD_QUEUE_DEPTH; i++) {
            auto& cmd = h_xncq_->cmds[i];
            if (cmd.state.load() != 1) continue;

            switch (cmd.type) {
                case CrossNodeCommand::FETCH_HRQ: {
                    // UCX get: read remote node's HelpRequestQueue
                    // Write result into responses[i].data
                    ucx_get_remote_hrq(cmd.target_rank,
                                       h_xncq_->responses[i].data,
                                       sizeof(HelpRequestQueue));
                    break;
                }
                case CrossNodeCommand::POST_HELPGRANT: {
                    // UCX put: write back-pointers + CAS on remote HelpRequest slot
                    PostHelpGrantPayload* p = (PostHelpGrantPayload*)cmd.payload;
                    ucx_put_help_grant(cmd.target_rank, p);
                    break;
                }
                case CrossNodeCommand::MIGRATE_WEIGHT: {
                    MigrateWeightPayload* p = (MigrateWeightPayload*)cmd.payload;
                    if (rdma_available_) {
                        // GPUDirect RDMA via nvidia_peermem + UCX
                        ucx_rdma_put(cmd.target_rank, p->src, p->dst, p->size_bytes);
                    } else {
                        // Host-bounce: cudaMemcpy to host buffer, UCX send, remote cudaMemcpy
                        bounce_transfer(cmd.target_rank, p);
                    }
                    break;
                }
                case CrossNodeCommand::CLUSTER_UPDATE: {
                    ClusterUpdatePayload* p = (ClusterUpdatePayload*)cmd.payload;
                    ApplyTopologyChange(p);
                    break;
                }
            }
            std::atomic_thread_fence(std::memory_order_release);
            cmd.state.store(2);  // DONE — GPU polling loop will see this
        }
        std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
}
```

---

## CLUSTER_UPDATE Path

When `NetworkDaemon` detects a peer heartbeat timeout or receives a join notification:
1. Writes a `CLUSTER_UPDATE` command into `CrossNodeCommandQueue`.
2. `NetworkProxyDaemon` processes it: updates `topology->peers[i].alive`, changes strategy.
3. `HelpProvider` checks `alive` before scanning; `HelpGrantTracker` checks `alive` before
   calling `SwapStateActivator`.

Join events (new node comes online):
1. New node broadcasts its PE number via UCX AM.
2. `NetworkDaemon` receives, adds entry to topology, sets `alive=true`.
3. Posts `CLUSTER_UPDATE` for `NetworkProxyDaemon` to apply.
