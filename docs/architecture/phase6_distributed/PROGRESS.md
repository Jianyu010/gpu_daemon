# Phase 6 Progress

**Status: NOT STARTED**

---

## Prerequisite Decisions

- [ ] **UCX vs MPI for host-relay transport** → Recommendation: UCX (lower latency, no collective overhead)
- [ ] **GPUDirect RDMA for weight migration** — requires `nvidia_peermem` driver + RDMA NIC;
      fallback to host-bounce buffer must work without GPUDirect
- [ ] **nvshmem_init bootstrapping** — MPI-based or UCX-based? Depends on cluster setup
- [ ] **RuntimeConfig cross-node** — each device applies UPDATE_CONFIG independently via its own HostCommandQueue; no symmetric sharing needed unless global threshold sync is required (defer)
- [ ] **Heartbeat clock source** — confirm host wall-clock approach; define `host_clock` mechanism (pinned-mapped updated by host thread)

---

## Implementation Checklist

### 6a — Transport Abstraction Layer

- [ ] `include/transport.cuh` — TransportStrategy, NodePeerInfo, NodeTopology
- [ ] `TAL_ScanHelpRequestQueue(peer_id, out*)` device function
- [ ] `TAL_CASHelpRequestStatus(peer_id, slot, expected, desired)` device function
- [ ] `TAL_WriteHelpRequestBackPointers(peer_id, slot, ...)` device function
- [ ] `TAL_WriteHRCanceled(peer_id, slot)` device function
- [ ] Update `HelpProvider::HelpRequestSeeker` to call TAL instead of direct P2P pointer
- [ ] Update `HelpGrantPoster` to call TAL for cross-device CAS
- [ ] Update `HelpGrantTracker` to call TAL for P2P-write of HR_CANCELED
- [ ] Add `NodeTopology* topology` to `DeviceConfig`
- [ ] Host: `HostScheduler::BuildNodeTopology()` — fill topology from cluster discovery

### 6b — NVSHMEM Integration

- [ ] `nvshmem_init` in `HostScheduler::Initialize()` (before DeviceAgent init)
- [ ] `DeviceAgent::Initialize`: `nvshmem_malloc(HelpRequestQueue)` → `sym_hrq`
- [ ] `DeviceAgent::Initialize`: `nvshmem_malloc(HeartBeatSlot)` → `sym_hb`
- [ ] Wire `sym_hrq`, `sym_hb` into `DeviceConfig`
- [ ] `TAL_ScanHelpRequestQueue` NVSHMEM path: `nvshmem_getmem` + `nvshmem_quiet`
- [ ] `TAL_CASHelpRequestStatus` NVSHMEM path: `nvshmem_uint32_atomic_compare_swap`
- [ ] `nvshmem_finalize()` in `HostScheduler::Shutdown()`
- [ ] Verify: NVSHMEM atomics never mixed with CUDA `thread_scope_system` CAS on same address

### 6c — NetworkProxyDaemon

- [ ] `CrossNodeCommand` + `CrossNodeCommandQueue` structs (buffer_types.cuh)
- [ ] `CrossNodeResponseSlot` struct
- [ ] `NetworkProxyDaemon()` daemon loop (coordinate_daemons.cu)
- [ ] `CrossNodeCmd_PostFetch()` device helper
- [ ] Block 7 case in `omni_entry` switch; workers shift to Block 8+
- [ ] `N_DAEMON_BLOCKS` 7 → 8 in config.cuh
- [ ] `NetworkDaemon` host thread: UCX init, FETCH_HRQ, POST_HELPGRANT, MIGRATE_WEIGHT, CLUSTER_UPDATE
- [ ] GPUDirect RDMA path for MIGRATE_WEIGHT (conditioned on `nvidia_peermem` availability)
- [ ] Host-bounce fallback for MIGRATE_WEIGHT
- [ ] Add `xncq*` to `DeviceConfig`

### 6d — HeartBeat + ClusterRegistry

- [ ] `HeartBeatSlot` + `ClusterRegistry` structs (buffer_types.cuh)
- [ ] Allocate pinned `ClusterRegistry` in `HostScheduler`
- [ ] `host_clock` mechanism: host thread writes wall-clock ms to pinned-mapped atomic
- [ ] ScoreBoardWatcher: periodic heartbeat send via `nvshmem_put64` to all live PEs
- [ ] `NetworkDaemon` heartbeat monitor: poll ClusterRegistry for stale entries
- [ ] On timeout: post `CLUSTER_UPDATE` command → `NetworkProxyDaemon` applies alive=false
- [ ] `HelpGrantTracker`: check `alive` before `SwapStateActivator` (abort path)
- [ ] `HelpGrantTracker`: check `alive` before P2P-write HR_CANCELED
- [ ] `HelpProvider`: skip dead peers in `HelpRequestSeeker`
- [ ] `n_live` counter maintenance

### Integration Tests
- [ ] Single-node multi-GPU: verify TAL P2P_ATOMIC path unchanged from Phase 1 behavior
- [ ] Two-node NVSHMEM: verify HR_PENDING visible across nodes, CAS succeeds
- [ ] Node failure simulation: kill one node, verify alive=false propagates, grants abort cleanly
- [ ] Node join: new node comes online, heartbeat detected, topology updated, starts providing help
