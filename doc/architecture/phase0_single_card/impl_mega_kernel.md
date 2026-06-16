# Phase 0 — Mega-Kernel Design

## The Persistent Kernel Model

`omni_entry` is a single CUDA cooperative kernel launched once at startup:

```cpp
cudaLaunchCooperativeKernel(
    omni_entry,
    N_DAEMON_BLOCKS + N_WORKERS_PER_DEVICE,  // gridDim
    THREADS_PER_BLOCK,                        // blockDim
    args
);
```

It never returns. Internal block dispatch at the top of the kernel:

```cpp
__global__ void omni_entry(...) {
    switch (blockIdx.x) {
        case 0: JobIssuer();          return;
        case 1: ScoreBoardWatcher();  return;
        case 2: HelpRequester();      return;
        case 3: HelpRequestTracker(); return;
        case 4: HelpProvider();       return;
        case 5: HelpGrantTracker();   return;
        default:
            // blockIdx.x >= 6 → worker index = blockIdx.x - 6
            PersistentCore(blockIdx.x - N_DAEMON_BLOCKS);
            return;
    }
}
```

Each block runs an infinite `while (ShouldRun())` loop. `ShouldRun()` reads
`d_config.stop_flag` — a pinned-mapped atomic that the host sets to 1 at shutdown.

---

## Block Specialization

### Block 0 — JobIssuer

The on-device scheduler. Runs the full issue cycle for one token batch per iteration:

```
1. FetchBuffer(ti, B_READY → B_INUSE)         — claim an input buffer
2. FetchBuffer(to, B_CLEANED → B_FILLING)      — claim an output buffer
3. FetchScoreBoard()                           — claim a free scoreboard (in_use 0→1)
4. InitOutBuffer()                             — copy metadata (expert, dims, func_type)
5. ComputeTotalTile()                          — how many tiles does this matrix produce?
6. InitScoreboard()                            — set n_expected, bind input/output
7. for each tile (striped across threads):
     JobDecoder(tile_idx) → tile bounds
     ControlDispatch(directive_type, tile, job) → fill tile fields
     try_enqueue(job, sb, jq[tile_idx % N_WORKERS])
8. input.status → B_STALED
```

All threads in Block 0 participate in step 7 (striped loop over tiles). Steps 1-6 and 8
run on thread 0 only, protected by `__syncthreads()`.

### Block 1 — ScoreBoardWatcher

Continuously scans all `N_SCORE_BOARD` slots. When it finds one where
`n_finished == n_expected && in_use == 1 && n_expected > 0 && active_workers == 0`:

```
1. output.status → B_READY              (host MoveOut can now read)
2. BufferCleaner(input.matrix, t)       — parallel zeroing (all threads participate)
3. input.status → B_CLEANED             (host MoveIn can reuse)
4. ScoreBoardResetter(sb)               — zero all fields, in_use → 0
```

`BufferCleaner` is a parallel loop:
```cpp
for (uint32_t i = t.linear_id; i < N_ROWS_BUFFER * EXPERT_DIM_0; i += t.stride)
    ref[i] = 0.f;
```

### Blocks 6+ — PersistentCore Workers

Each block owns worker index `w = blockIdx.x - N_DAEMON_BLOCKS` and dequeues from
`d_config.jq[w]` exclusively.

```
while (ShouldRun()):
    spin until jq[w]->slots[head % cap].ready == 1
    copy job to shared memory
    mark slot ready = 0, advance head
    sb->active_workers[w] |= 1
    WorkerDispatch(job.func_type, &job, expert_head, thread_layout)
    sb->active_workers[w] = 0
    sb->n_jobs_finished.fetch_add(1)
```

The `active_workers` bitmask lets `ScoreBoardWatcher` confirm all workers have exited
the job before marking the batch complete. Without it, a worker could still be running
after `n_finished == n_expected` if it incremented the counter but hadn't cleared the
active flag.

---

## DeviceConfig — The Single Source of Truth

All device-side pointers live in `__constant__ DeviceConfig d_config`. No kernel
arguments pass buffer pointers. This avoids register pressure from pointer arguments
and ensures a single update path (host writes via `cudaMemcpyToSymbol`).

Key fields for Phase 0:

```cpp
struct DeviceConfig {
    // Buffers
    TokenInBuffer**   ti;         size_t ti_size;
    TokenOutBuffer**  to;         size_t to_size;
    JobQueue**        jq;         // [N_WORKERS_PER_DEVICE]
    ScoreBoard**      sb;         size_t sb_size;

    // Status / control
    DaemonStatus*     ds;
    SBWatcherStatus*  sbws;
    WorkerStatusBoard* wsb;
    cuda::atomic<uint32_t, cuda::thread_scope_system>* stop_flag;

    // Expert data (Phase 0: home experts only)
    ExpertMapLocal*   local_eml;
    float*            local_expert_matrices;

    // Identity
    uint32_t          self_device_id;
    uint32_t          self_physical_gpu_id;
};
```

---

## Thread Layout Utility

All blocks use `LinearThreadLayout` for a consistent stripe pattern:

```cpp
struct ThreadLayout {
    uint32_t linear_id;   // threadIdx.x (within block)
    uint32_t stride;      // blockDim.x
};

__device__ ThreadLayout LinearThreadLayout() {
    return { threadIdx.x, blockDim.x };
}
```

Single-threaded operations (state transitions, queue head/tail CAS) always guard with
`if (t.linear_id == 0)` followed by `__syncthreads()`.

---

## Shutdown Protocol

Host sets `stop_flag = 1` (pinned-mapped). All daemons and workers exit their
`while (ShouldRun())` loop on the next poll. The host then calls
`cudaStreamSynchronize` to wait for the kernel to return.

If a daemon calls `Termination(sb, status, code)` due to an error, it additionally
writes `ds->status` and `ds->return_code` so the host can read the failure reason.
