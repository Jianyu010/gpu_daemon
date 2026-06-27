# Phase 6 — Transport Abstraction Layer (TAL)

## Design Goal

Isolate all cross-device state access behind TAL wrappers so that daemons don't need
to know whether a peer is on the same node or a different one. Transport selection is
resolved at runtime from `NodeTopology`; daemons always call the same API.

---

## Core Structures (`include/transport.cuh`)

```cpp
#define MAX_CLUSTER_NODES 256

enum class TransportStrategy : uint8_t {
    P2P_ATOMIC,   // intra-node NVLink: direct pointer r/w (current behavior)
    NVSHMEM,      // cross-node GPU-initiated: nvshmem_get/put + atomics
    HOST_RELAY,   // cross-node: escalate to NetworkProxyDaemon → NetworkDaemon
};

struct NodePeerInfo {
    uint32_t          global_rank;     // NVSHMEM PE index (also used as UCX endpoint key)
    TransportStrategy strategy;
    bool              alive;           // false = heartbeat timed out, skip this peer
};

struct NodeTopology {
    uint32_t    local_device_id;
    uint32_t    local_global_rank;     // this device's NVSHMEM PE
    uint32_t    n_peers;
    NodePeerInfo peers[MAX_CLUSTER_NODES];
};
```

Add to `DeviceConfig`:
```cpp
NodeTopology* topology;               // pinned-mapped, host-mutable via NetworkProxyDaemon
HelpRequestQueue* sym_hrq;            // nvshmem_malloc'd (symmetric address)
HeartBeatSlot*    sym_hb;             // nvshmem_malloc'd
```

---

## TAL API (`include/transport.cuh`)

All TAL functions are `__device__` and called from daemon blocks:

```cpp
// Read a peer's HelpRequestQueue (full copy or partial scan)
__device__ void TAL_ScanHelpRequestQueue(int peer_id, HelpRequestQueue* out);

// CAS a status field on a peer's HelpRequest slot
__device__ bool TAL_CASHelpRequestStatus(int peer_id, uint32_t slot,
                                          HelpRequestStatus expected,
                                          HelpRequestStatus desired);

// Write back-pointers into a peer's HelpRequest slot (provider_device_id, grant_slot_idx)
__device__ void TAL_WriteHelpRequestBackPointers(int peer_id, uint32_t slot,
                                                  uint32_t prov_dev, uint32_t grant_slot,
                                                  uint32_t swap_slot);

// P2P write HR_CANCELED to requester (HelpGrantTracker retraction path)
__device__ void TAL_WriteHRCanceled(int peer_id, uint32_t slot);
```

Each TAL function dispatches based on `topology->peers[peer_id].strategy`:

```cpp
__device__ void TAL_ScanHelpRequestQueue(int peer_id, HelpRequestQueue* out) {
    NodePeerInfo& p = d_config.topology->peers[peer_id];
    if (!p.alive) { /* zero out output and return */ return; }

    switch (p.strategy) {
        case TransportStrategy::P2P_ATOMIC:
            *out = *d_config.peer_hrq[peer_id];    // existing P2P pointer dereference
            break;

        case TransportStrategy::NVSHMEM:
            nvshmem_getmem(out, d_config.sym_hrq,
                           sizeof(HelpRequestQueue), p.global_rank);
            nvshmem_quiet();                        // wait for get completion
            break;

        case TransportStrategy::HOST_RELAY:
            CrossNodeCmd_PostFetch(peer_id, CMD_FETCH_HRQ, out);
            // blocks until NetworkProxyDaemon receives response from NetworkDaemon
            break;
    }
}
```

---

## Topology Initialization

At startup, `HostScheduler` (or a separate cluster manager) fills `NodeTopology` based
on node discovery:

```cpp
NodeTopology topo;
topo.local_device_id   = logical_id;
topo.local_global_rank = nvshmem_my_pe();
topo.n_peers           = nvshmem_n_pes() - 1;

for (int pe = 0, idx = 0; pe < nvshmem_n_pes(); pe++) {
    if (pe == nvshmem_my_pe()) continue;
    topo.peers[idx] = {
        .global_rank = (uint32_t)pe,
        .strategy    = same_node(pe) ? TransportStrategy::P2P_ATOMIC
                                     : TransportStrategy::NVSHMEM,
        .alive       = true,
    };
    idx++;
}
```

For peers without NVSHMEM connectivity (heterogeneous clusters), strategy defaults to
`HOST_RELAY`.

---

## TAL Transport Selection Is Host-Only-Mutable

GPU daemons read `topology->peers[i].strategy` but never write it. Only `NetworkProxyDaemon`
processes `CLUSTER_UPDATE` commands from `NetworkDaemon` and applies topology changes
(alive flags, strategy changes). This invariant prevents races where two daemons
simultaneously try to update topology for the same peer.
