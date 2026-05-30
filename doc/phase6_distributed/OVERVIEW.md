# Phase 6 — Distributed Transport (RDMA / NVSHMEM)

## Goal

Extend the coordination system across node boundaries. The current P2P atomic model only
works for GPUs within the same NVLink domain. Phase 6 introduces a **Transport
Abstraction Layer (TAL)** that selects the cheapest reachable transport per operation:
P2P atomic (intra-node) → NVSHMEM (cross-node GPU-initiated) → NetworkProxy host relay.

## Status: NOT STARTED

---

## The Escalation Ladder

```
Intra-node NVLink  →  P2P atomic reads/writes          (current behavior)
Cross-node GPU     →  NVSHMEM symmetric memory          (control plane only)
Cross-node data    →  Host NetworkDaemon + UCX/RDMA     (data plane: weight tensors)
```

Adding a new transport = adding a case to `TransportStrategy`. No daemon logic changes.

---

## What This Phase Unlocks

- Run tapid across multiple physical nodes (multi-node MoE inference).
- Serverless/elastic deployment: nodes can join and leave dynamically.
- Cross-node expert rebalancing: idle GPU on node B helps overloaded GPU on node A.

---

## Sub-Phases

### 6a — Transport Abstraction Layer (TAL)

New file: `include/transport.cuh`

```cpp
enum class TransportStrategy : uint8_t {
    P2P_ATOMIC,   // intra-node NVLink — current behavior
    NVSHMEM,      // cross-node GPU-initiated symmetric memory
    HOST_RELAY,   // cross-node host-mediated (UCX/RDMA)
};

struct NodePeerInfo {
    uint32_t          global_rank;    // NVSHMEM PE or UCX endpoint index
    TransportStrategy strategy;
    bool              alive;          // updated by HeartBeat
};

struct NodeTopology {
    uint32_t    local_device_id;
    uint32_t    n_peers;
    NodePeerInfo peers[MAX_CLUSTER_NODES];
};
```

`HelpProvider` and `HelpRequester` (legacy names — renamed to `CoordProvider`/`CoordRequester` after Phase 4B) call TAL wrappers instead of direct pointer reads:

```cpp
__device__ void TAL_ScanHelpRequestQueue(int peer_id, HelpRequestQueue* out) {
    NodePeerInfo& p = d_config.topology->peers[peer_id];
    switch (p.strategy) {
        case TransportStrategy::P2P_ATOMIC:
            *out = *d_config.peer_hrq[peer_id];
            break;
        case TransportStrategy::NVSHMEM:
            nvshmem_getmem(out, sym_hrq_addr, sizeof(HelpRequestQueue), p.global_rank);
            break;
        case TransportStrategy::HOST_RELAY:
            CrossNodeCmd_PostFetch(peer_id, CMD_FETCH_HRQ);
            // spin-wait on CrossNodeResponseQueue slot
            break;
    }
}
```

### 6b — NVSHMEM Integration

Control-plane only (HRQ, HeartBeat, small metadata). Weight tensors still go via
host-relay (`cudaMemcpyPeerAsync` or GPUDirect RDMA).

Symmetric memory allocated via `nvshmem_malloc`:
```cpp
sym_hrq = (HelpRequestQueue*)nvshmem_malloc(sizeof(HelpRequestQueue));
sym_hb  = (HeartBeatSlot*)nvshmem_malloc(sizeof(HeartBeatSlot));
```

Cross-PE CAS:
```cpp
// HelpProvider (cross-node):
nvshmem_uint32_atomic_compare_swap(&req.status, HR_PENDING, HR_CLAIMED, target_pe);
```

**Critical**: do NOT mix NVSHMEM atomics with CUDA `thread_scope_system` CAS on the
same address across nodes. Symmetric NVSHMEM addresses must be accessed exclusively
through NVSHMEM primitives for cross-PE operations.

### 6c — NetworkProxyDaemon (Block 7)

New daemon block (workers shift to Block 8+). Proxies "SM cannot reach this" operations
to the host `NetworkDaemon` thread. Mirrors the `HostMemcpyQueue` pattern.

```cpp
struct CrossNodeCommand {
    enum Type : uint8_t {
        FETCH_HRQ,       // fetch remote HelpRequestQueue state
        POST_HELPGRANT,  // CAS HelpGrant on remote node
        MIGRATE_WEIGHT,  // inter-node weight DMA (GPUDirect RDMA)
        CLUSTER_UPDATE,  // join/leave — update NodeTopology
    } type;
    uint32_t  target_rank;
    uint8_t   payload[XNODE_CMD_PAYLOAD_BYTES];
    cuda::atomic<uint32_t, cuda::thread_scope_system> state;
    // EMPTY → PENDING → DONE
};
```

Host `NetworkDaemon` thread executes UCX/RDMA operations, sets `state=DONE`.

### 6d — HeartBeat + ClusterRegistry

`ScoreBoardWatcher` (or dedicated block) writes heartbeat via `nvshmem_put` to all PEs.
`HelpProvider` checks `topology->peers[i].alive` before scanning any peer HRQ.

On heartbeat timeout, `NetworkDaemon` posts `CLUSTER_UPDATE` command →
`NetworkProxyDaemon` marks peer `alive=false`, removes from routing.

**Abort path**: `HelpGrantTracker` must check `alive` before calling `SwapStateActivator`.
A migration fulfilled to a dead node leaves a stale router map entry routing tokens to void.

---

## Block Layout After Phase 6

```
Block 0  — JobIssuer
Block 1  — ScoreBoardWatcher / HeartBeatDaemon
Block 2  — HelpRequester          (TAL-aware)
Block 3  — HelpRequestTracker     (TAL-aware)
Block 4  — HelpProvider           (TAL-aware)
Block 5  — HelpGrantTracker       (TAL-aware + alive check)
Block 6  — HostCommandDecoder     (Phase 3)
Block 7  — NetworkProxyDaemon     (Phase 6, NEW)
Block 8+ — PersistentCore workers
```

---

## Key Risks

| Risk | Mitigation |
|------|-----------|
| NVSHMEM/CUDA atomic mixing on same address | Use NVSHMEM atomics exclusively on symmetric addresses; separate symmetric from pinned-mapped allocations |
| Serverless node churn during active weight migration | Check `alive` in HelpGrantTracker before SwapStateActivator; if target dead, abort and re-request |
| Host wall-clock vs GPU clock64 for heartbeat | Use host wall-clock for inter-node heartbeats; `clock64()` is not synchronized across nodes |
| NVSHMEM PE numbering vs CUDA device IDs | Keep `global_rank → local_device_id` mapping in NodeTopology; never conflate |
| GPUDirect RDMA availability | Fall back to host-bounce buffer if `nvidia_peermem` driver or RDMA NIC not present |
| UCX vs MPI for host-relay | UCX — lower latency, no collective overhead, integrates with RDMA stacks |
