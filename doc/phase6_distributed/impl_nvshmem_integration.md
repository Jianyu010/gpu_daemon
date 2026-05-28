# Phase 6 — NVSHMEM Integration

## Scope: Control Plane Only

NVSHMEM is used exclusively for control-plane operations (O(bytes)):
- `HelpRequestQueue` reads/CAS across nodes
- `HeartBeatSlot` writes
- Small metadata pushes (grant back-pointers)

Expert weight tensors (O(GB)) continue to use host-relay: `NetworkDaemon` executes
`cudaMemcpyPeerAsync` with GPUDirect RDMA if available, otherwise host-bounce buffer.

Mixing NVSHMEM and host-relay on the same data path is safe only when they operate on
different memory regions. NVSHMEM symmetric addresses and CUDA pinned-mapped addresses
are separate allocations.

---

## Symmetric Memory Allocation

```cpp
// In DeviceAgent::Initialize() — called after nvshmem_init()

// HelpRequestQueue: symmetric so any PE can read/CAS it directly
HelpRequestQueue* sym_hrq = (HelpRequestQueue*)nvshmem_malloc(sizeof(HelpRequestQueue));
memset(sym_hrq, 0, sizeof(HelpRequestQueue));

// HeartBeat: one slot per device, symmetric
HeartBeatSlot* sym_hb = (HeartBeatSlot*)nvshmem_malloc(sizeof(HeartBeatSlot));
sym_hb->node_id = local_global_rank;
sym_hb->last_tick.store(now_ms(), release);
```

Symmetric pointers are stored in `DeviceConfig`:
```cpp
cfg.sym_hrq = sym_hrq;
cfg.sym_hb  = sym_hb;
```

NVSHMEM symmetric addresses are valid on all PEs. `d_config.sym_hrq` on PE 0 points
to PE 0's `HelpRequestQueue`. To read PE 1's queue, pass `global_rank=1` to
`nvshmem_getmem`.

---

## Cross-PE CAS

Replace direct P2P CAS in `HelpGrantPoster` for cross-node peers:

```cpp
// P2P path (intra-node, existing):
HelpRequestStatus expected = HR_PENDING;
req.status.compare_exchange_strong(expected, HR_CLAIMED, acq_rel, acquire);

// NVSHMEM path (cross-node):
uint32_t prev = nvshmem_uint32_atomic_compare_swap(
    (uint32_t*)&sym_req.status,   // symmetric address
    (uint32_t)HR_PENDING,
    (uint32_t)HR_CLAIMED,
    target_pe
);
bool won = (prev == (uint32_t)HR_PENDING);
```

**Critical invariant**: never use CUDA `thread_scope_system` atomic on the same address
that NVSHMEM will also atomic-access cross-PE. These use different memory consistency
models and will produce undefined behavior if mixed on the same address.

Enforcement: symmetric NVSHMEM buffers (`sym_hrq`, `sym_hb`) are separate from
intra-node pinned-mapped buffers (`peer_hrq`). Intra-node paths use the pinned-mapped
addresses; cross-node paths use the symmetric addresses.

---

## NVSHMEM Get for HRQ Scan

```cpp
// HelpRequestSeeker (TAL_NVSHMEM path):
HelpRequestQueue remote_hrq;
nvshmem_getmem(&remote_hrq, d_config.sym_hrq,
               sizeof(HelpRequestQueue), target_pe);
nvshmem_quiet();  // wait for get to complete before reading remote_hrq

// Scan remote_hrq for HR_PENDING (now in local memory, safe to read normally)
```

`nvshmem_quiet()` ensures the get completes before the local scan. Without it,
`remote_hrq` may contain stale data.

---

## NVSHMEM Put for Small Metadata

After writing back-pointers into a requester's `HelpRequest` slot (cross-node path):

```cpp
// Write provider_device_id, grant_slot_idx into remote slot
nvshmemx_putmem_on_stream(
    &peer_hrq->slots[slot],   // symmetric address on target PE
    &local_copy,              // source in local memory
    sizeof(HelpRequest),
    target_pe,
    stream
);
nvshmemx_quiet_on_stream(stream);  // ensure put is visible before status CAS
```

After the put is complete, CAS the status field on the remote PE to `HR_CLAIMED`.

---

## RuntimeConfig Cross-Node (deferred)

Each device's `RuntimeConfig` lives in its own HBM. UPDATE_CONFIG commands are sent
independently to each device's `HostCommandQueue`. No symmetric sharing is required
unless global threshold synchronization across nodes becomes a use case — defer.

---

## nvshmem_init Placement

```cpp
// In HostScheduler::Initialize(), before DeviceAgent initialization:
nvshmemx_init_attr_t attr;
attr.mpi_comm = MPI_COMM_WORLD;   // or UCX-based init
nvshmemx_init_attr(NVSHMEMX_INIT_WITH_MPI_COMM, &attr);
```

Each `DeviceAgent` then calls `cudaSetDevice(gpu_)` and operates on that device's
NVSHMEM symmetric memory via the PE assigned to that GPU.

`nvshmem_finalize()` is called in `HostScheduler::Shutdown()` after all agents have
stopped.
