# Phase 6 — HeartBeat & ClusterRegistry

## Purpose

HeartBeat allows nodes to detect peer failures and stop routing coordination requests
to dead peers. Without it, a dead peer's `HelpRequestQueue` looks like a valid target,
and migration grants to it leave the router map in a permanently wrong state.

---

## HeartBeatSlot

```cpp
struct HeartBeatSlot {
    cuda::atomic<uint64_t, cuda::thread_scope_system> last_tick;  // host wall-clock ms
    uint32_t node_id;   // global rank of this slot's owner
};

struct ClusterRegistry {
    HeartBeatSlot slots[MAX_CLUSTER_NODES];
    cuda::atomic<uint32_t, cuda::thread_scope_system> n_live;
};
```

`HeartBeatSlot` uses **host wall-clock** (`last_tick`), not `clock64()`.
`clock64()` is not synchronized across nodes — two GPUs on different nodes with
the same `clock64()` value can represent different wall-clock times. Host wall-clock
is set by the host thread that writes the heartbeat.

`ClusterRegistry` is pinned-mapped (all GPUs and hosts can read it). Each device writes
only its own slot (`slots[local_global_rank]`).

---

## Heartbeat Send (ScoreBoardWatcher Extension)

Every `HEARTBEAT_INTERVAL_MS`, the ScoreBoardWatcher thread-0 path (or a dedicated
heartbeat daemon if added) updates its local slot and broadcasts to all PEs:

```cpp
// Thread-0 only, inside ScoreBoardWatcher loop:
static uint64_t last_hb_tick = 0;
uint64_t now = d_config.host_clock->load(cuda::memory_order_acquire);  // pinned host-written clock
if (now - last_hb_tick >= HEARTBEAT_INTERVAL_TICKS) {
    last_hb_tick = now;

    // Update own slot (local write)
    d_config.cluster_registry->slots[d_config.local_global_rank]
        .last_tick.store(now, cuda::memory_order_release);

    // Broadcast to all live peers via NVSHMEM
    for (uint32_t pe = 0; pe < n_peers; pe++) {
        if (!d_config.topology->peers[pe].alive) continue;
        nvshmem_put64(
            (uint64_t*)&d_config.sym_hb->last_tick,
            &now,
            1,
            d_config.topology->peers[pe].global_rank
        );
    }
}
```

---

## Heartbeat Monitoring (NetworkDaemon)

`NetworkDaemon` polls `ClusterRegistry` for stale entries:

```cpp
while (!stopped_) {
    uint64_t now = now_ms();
    for (int i = 0; i < n_live_peers; i++) {
        uint64_t last = h_cluster_registry_->slots[i].last_tick.load();
        if (now - last > HEARTBEAT_TIMEOUT_MS) {
            // Peer i has gone silent
            ClusterUpdatePayload payload;
            payload.global_rank = i;
            payload.new_alive   = false;
            PostClusterUpdate(&payload);   // write CLUSTER_UPDATE to CrossNodeCommandQueue
        }
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(HEARTBEAT_CHECK_INTERVAL_MS));
}
```

---

## Alive Check in HelpGrantTracker (Abort Path)

The most critical invariant: `SwapStateActivator` must not run if the requester is dead.

```cpp
// In HelpGrantTracker, HG_GRANTED path, before TriggerHostMemcpy:
NodePeerInfo& peer = d_config.topology->peers[req_dev];
if (!peer.alive) {
    // Requester is dead; abort without notifying (it can't receive)
    // Just free local resources
    d_config.local_sem->slots[swap_slot].status.store(SE_EMPTY, release);
    grant.status.store(HG_EMPTY, release);
    d_config.local_hgl->count.fetch_sub(1, release);
    return;
}
// ... proceed with TriggerHostMemcpy
```

Similarly in `HelpGrantTracker`, `HG_REVOKED` path — before P2P-writing `HR_CANCELED`:

```cpp
if (!d_config.topology->peers[req_dev].alive) {
    // Skip HR_CANCELED write (peer is dead, its HRQ is irrelevant)
    // Proceed directly to slot cleanup
}
```

---

## n_live Counter

```cpp
cluster_registry->n_live
```

Decremented by `NetworkProxyDaemon` when `CLUSTER_UPDATE` marks a peer dead.
Incremented when a new node joins (alive=true).

`HelpProvider::SelfIdleChecker` can optionally skip checking dead peers' HRQs by
consulting `topology->peers[i].alive` before each scan — avoids timeout delays when
many peers are down.

---

## Configuration Constants (add to `config.cuh`)

```cpp
#define HEARTBEAT_INTERVAL_MS        500    // ms between heartbeat sends
#define HEARTBEAT_TIMEOUT_MS         2000   // ms without heartbeat → peer declared dead
#define HEARTBEAT_CHECK_INTERVAL_MS  200    // NetworkDaemon polling interval
```

Tune `HEARTBEAT_TIMEOUT_MS` based on expected network jitter. Setting it too low causes
false positives during transient network hiccups; too high delays failure detection and
leaves stale router map entries.
