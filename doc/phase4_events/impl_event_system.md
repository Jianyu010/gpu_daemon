# Phase 4 — Event System Implementation

## EventRegistry Lifecycle

```
Host                         HostCommandDecoder (Block 6)      EventMonitor (SBWatcher)
────                         ────────────────────────────      ────────────────────────

rt.register_event(...)
  → REGISTER_EVENT command
  → HostCommandQueue                                           
                             reads command (ready==1)
                             ApplyRegisterEvent:
                               find slot where active==false
                               write EventEntry fields
                               entry.active = true
                               n_events.fetch_add(1)
                               __threadfence_system()
                             ack (ready=2)
                                                              after each batch complete:
                                                              for each active EventEntry:
                                                                evaluate trigger condition
                                                                if fires: dispatch action
                                                                apply reset_policy

rt.update_event(name, ...)
  → UPDATE_EVENT command
                             find entry by name
                             write new EventSpec fields
                             __threadfence_system()
                             ack
```

---

## Trigger Condition Evaluation

All conditions are evaluated on thread-0 (no `__syncthreads` in post-batch check since
ScoreBoardWatcher is already thread-0 for the cleanup steps):

```cpp
__device__ void CheckEvents(EventRegistry* er) {
    uint32_t n = er->n_events.load(cuda::memory_order_acquire);
    for (uint32_t i = 0; i < n; i++) {
        EventEntry& e = er->entries[i];
        if (!e.active) continue;

        bool fired = false;
        switch (e.trigger.flag_type) {
            case EventSpec::Threshold: {
                // count active scoreboards / total
                uint32_t active = 0;
                for (size_t j = 0; j < d_config.sb_size; j++)
                    if (d_config.sb[j]->in_use.load(cuda::memory_order_relaxed))
                        active++;
                float ratio = (float)active / d_config.sb_size;
                fired = (ratio >= e.trigger.threshold);
                break;
            }
            case EventSpec::Absolute: {
                // sum of all JobQueue lengths
                uint32_t total = 0;
                for (int j = 0; j < (int)N_WORKERS_PER_DEVICE; j++)
                    total += d_config.jq[j]->count.load(cuda::memory_order_relaxed);
                fired = (total >= (uint32_t)e.trigger.threshold);
                break;
            }
            // RateLimit: requires heartbeat delta; deferred
        }

        if (fired) {
            DispatchAction(e.action);
            ApplyResetPolicy(e.trigger.reset_policy, i);
        }
    }
}
```

---

## Action Dispatch

```cpp
__device__ void DispatchAction(const ActionSpec& action) {
    if (action.func == FuncType::Rebalance) {
        // Synthetic hotspot: wake HelpRequester without waiting for HotSpotIdentifier
        // Write a flag in shared pinned memory that HelpRequester polls
        d_config.synthetic_hotspot->expert_id.store(
            /* current hot expert */ last_hot_expert,
            cuda::memory_order_release);
        d_config.synthetic_hotspot->trigger.store(1, cuda::memory_order_release);
    } else {
        // Issue a job with this FuncType to target device's JobQueue
        uint32_t target = (action.rank == UINT32_MAX)
            ? GetHotspotDevice()
            : action.rank;
        // Construct a Job and enqueue it to target device's jq
        // (target device queue accessible via DeviceConfig if within same node)
    }
}
```

`GetHotspotDevice()` returns the device with maximum pending scoreboard occupancy,
computable from the same data as `HotSpotIdentifier`.

---

## Reset Policy

After an event fires, the reset policy determines when it can fire again:

| Policy | Behavior |
|--------|----------|
| `"zero"` | Reset trigger state immediately; can fire next iteration if condition persists |
| `"retain"` | Stay fired until condition drops below threshold (hysteresis) |
| `"once"` | Fire once, then `entry.active = false` |

Default for new events: `"zero"`.

---

## Concurrency Considerations

**EventRegistry write-read safety**:
`HostCommandDecoder` writes `EventEntry` fields then calls `__threadfence_system()`.
`EventMonitor`/SBWatcher reads `n_events` with `acquire`. The `n_events` increment
serves as the publication barrier — readers that observe `n_events = k` are guaranteed
to see all fields of entries `[0..k-1]`.

**Partial update via UPDATE_EVENT**:
Only patches `EventSpec` fields. If `HostCommandDecoder` writes while `EventMonitor` reads,
the worst case is: EventMonitor sees old threshold on one check, new threshold on the
next. For threshold-type events this is acceptable (one extra false-positive or false-negative
check). If strict atomicity is needed, use the same seqlock pattern as `PipelineDescriptor`.

---

## Integration with Phase 3

`UPDATE_EVENT` and `REGISTER_EVENT` reuse the `HostCommandQueue` and `HostCommandDecoder`
infrastructure from Phase 3. Only `ApplyUpdateEvent` and `ApplyRegisterEvent` functions
need to be added to `HostCommandDecoder`'s dispatch.

`EventRegistry*` is added to `DeviceConfig` alongside `pipeline*` and `hcq*`.
